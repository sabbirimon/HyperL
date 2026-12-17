// SPDX-License-Identifier: LicenseRef-HyperL-Community-1.0
//! Native, bounded CPU projections over immutable mapped model artifacts.
use memmap2::{Mmap, MmapOptions};
use safetensors::tensor::{Dtype, Metadata, SafeTensors, TensorInfo};
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io,
    path::Path,
    sync::atomic::{AtomicBool, Ordering},
    thread,
};

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn checkpoint(stop: &AtomicBool) -> io::Result<()> {
    if stop.load(Ordering::Relaxed) {
        Err(io::Error::new(
            io::ErrorKind::Interrupted,
            "execution cancelled",
        ))
    } else {
        Ok(())
    }
}

pub struct Weights {
    file: Mmap,
    metadata: Metadata,
    base: usize,
}

impl Weights {
    /// Map an owner-controlled, immutable, local regular file. Hash the mapped
    /// bytes before interpreting the header or exposing any tensor.
    ///
    /// # Safety
    /// All writers must be excluded from changing or truncating the underlying
    /// file until this object and its borrowed views have been dropped.
    pub unsafe fn open(
        path: &Path,
        digest: &[u8; 32],
        limit: usize,
        stop: &AtomicBool,
    ) -> io::Result<Self> {
        let file = File::open(path)?;
        let stat = file.metadata()?;
        let size =
            usize::try_from(stat.len()).map_err(|_| invalid("file exceeds address space"))?;
        if !stat.is_file() || !(10..=limit.min(isize::MAX as usize)).contains(&size) {
            return Err(invalid("expected regular file within mapping budget"));
        }
        hyperl_memory::check(16 * hyperl_memory::MIB)?;
        let map = unsafe { MmapOptions::new().len(size).map(&file)? };
        let mut sha = Sha256::new();
        for (index, chunk) in map.chunks(1024 * 1024).enumerate() {
            if index % 64 == 0 {
                hyperl_memory::check(16 * hyperl_memory::MIB)?;
            }
            checkpoint(stop)?;
            sha.update(chunk);
        }
        if &sha.finalize()[..] != digest {
            return Err(invalid("artifact SHA-256 mismatch"));
        }
        let header_len = u64::from_le_bytes(map[..8].try_into().unwrap());
        if header_len > 4 * 1024 * 1024 {
            return Err(invalid("header exceeds 4 MiB"));
        }
        let (header_len, metadata) = SafeTensors::read_metadata(&map)
            .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err))?;
        Ok(Self {
            file: map,
            metadata,
            base: 8 + header_len,
        })
    }

    pub fn mapped_bytes(&self) -> usize {
        self.file.len()
    }

    /// Byte slices borrow the original mapping, including unaligned tensors.
    pub fn tensor(&self, name: &str) -> io::Result<(&TensorInfo, &[u8])> {
        let info = self
            .metadata
            .info(name)
            .ok_or_else(|| invalid("unknown tensor name"))?;
        let (start, end) = info.data_offsets;
        Ok((info, &self.file[self.base + start..self.base + end]))
    }
}

/// Workers own disjoint output cells, including batch-one decode. Output elements are always f32.
/// mapped_bytes includes every tensor in the backing file exactly once.
#[derive(Debug, PartialEq)]
pub struct Plan {
    pub workers: usize,
    pub output_bytes: usize,
    pub tensor_bytes: usize,
}

impl Plan {
    pub fn for_projection(
        rows: usize,
        outputs: usize,
        mapped: usize,
        budget: usize,
        available: usize,
        requested: Option<usize>,
    ) -> io::Result<Self> {
        if rows == 0 || outputs == 0 || available == 0 {
            return Err(invalid(
                "positive dimensions and processor capacity required",
            ));
        }
        let cells = rows
            .checked_mul(outputs)
            .ok_or_else(|| invalid("output size overflow"))?;
        let capacity = available.min(64);
        let workers = match requested {
            Some(0) => return Err(invalid("worker count must be positive")),
            Some(n) if n > capacity => {
                return Err(invalid("requested workers exceed local capacity"))
            }
            Some(n) => n.min(cells),
            None => capacity.min(cells),
        };
        let output_bytes = rows
            .checked_mul(outputs)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| invalid("output size overflow"))?;
        let tensor_bytes = mapped
            .checked_add(output_bytes)
            .ok_or_else(|| invalid("tensor budget overflow"))?;
        if tensor_bytes > budget || output_bytes > isize::MAX as usize {
            return Err(invalid("projection exceeds tensor byte budget"));
        }
        Ok(Self {
            workers,
            output_bytes,
            tensor_bytes,
        })
    }
}

#[derive(Clone, Copy)]
enum Encoding {
    F32,
    Bf16,
    E4m3,
    E5m2,
    Int4(f32),
}

struct Matrix<'a> {
    encoding: Encoding,
    data: &'a [u8],
    rows: usize,
    cols: usize,
}

impl<'a> Matrix<'a> {
    fn load(file: &'a Weights, name: &str, int4_scale: Option<f32>) -> io::Result<Self> {
        let (info, data) = file.tensor(name)?;
        let &[rows, mut cols] = info.shape.as_slice() else {
            return Err(invalid("expected a matrix"));
        };
        if rows == 0 || cols == 0 {
            return Err(invalid("empty matrix"));
        }
        let encoding = match (info.dtype, int4_scale) {
            (Dtype::F32, None) => Encoding::F32,
            (Dtype::BF16, None) => Encoding::Bf16,
            (Dtype::F8_E4M3, None) => Encoding::E4m3,
            (Dtype::F8_E5M2, None) => Encoding::E5m2,
            (Dtype::U8, Some(s)) if s.is_finite() && s > 0.0 => {
                cols = cols
                    .checked_mul(2)
                    .ok_or_else(|| invalid("packed width overflow"))?;
                Encoding::Int4(s)
            }
            _ => return Err(invalid("unsupported dtype or packed INT4 scale")),
        };
        rows.checked_mul(cols)
            .ok_or_else(|| invalid("matrix dimensions overflow"))?;
        Ok(Self {
            encoding,
            data,
            rows,
            cols,
        })
    }

    fn value(&self, index: usize) -> f32 {
        match self.encoding {
            Encoding::F32 => {
                f32::from_le_bytes(self.data[index * 4..index * 4 + 4].try_into().unwrap())
            }
            Encoding::Bf16 => {
                let bits =
                    u16::from_le_bytes(self.data[index * 2..index * 2 + 2].try_into().unwrap());
                f32::from_bits(u32::from(bits) << 16)
            }
            Encoding::E4m3 => fp8(self.data[index], 3, 7, true),
            Encoding::E5m2 => fp8(self.data[index], 2, 15, false),
            Encoding::Int4(scale) => {
                let nibble = (self.data[index / 2] >> ((index % 2) * 4)) & 15;
                f32::from(((nibble << 4) as i8) >> 4) * scale
            }
        }
    }
}

fn fp8(bits: u8, fraction_bits: u8, bias: i32, finite_format: bool) -> f32 {
    let exponent = (bits & 127) >> fraction_bits;
    let fraction = bits & ((1 << fraction_bits) - 1);
    let sign = if bits & 128 == 0 { 1.0 } else { -1.0 };
    if !finite_format && exponent == 31 {
        return if fraction == 0 {
            sign * f32::INFINITY
        } else {
            f32::NAN
        };
    }
    if finite_format && bits & 127 == 127 {
        return f32::NAN;
    }
    let significand = f32::from(fraction) / ((1u32 << fraction_bits) as f32);
    if exponent == 0 {
        sign * significand * 2f32.powi(1 - bias)
    } else {
        sign * (1.0 + significand) * 2f32.powi(i32::from(exponent) - bias)
    }
}

pub struct Projection<'a> {
    x: Matrix<'a>,
    w: Matrix<'a>,
    plan: Plan,
    automatic: bool,
}

impl<'a> Projection<'a> {
    pub fn prepare(
        file: &'a Weights,
        input: &str,
        weights: &str,
        scale: Option<f32>,
        budget: usize,
        workers: Option<usize>,
    ) -> io::Result<Self> {
        let x = Matrix::load(file, input, None)?;
        let w = Matrix::load(file, weights, scale)?;
        if x.cols != w.cols {
            return Err(invalid("projection widths differ"));
        }
        let available = thread::available_parallelism()?.get();
        let mut plan = Plan::for_projection(
            x.rows,
            w.rows,
            file.mapped_bytes(),
            budget,
            available,
            workers,
        )?;
        if workers.is_none() {
            let products = x.rows.saturating_mul(w.rows).saturating_mul(x.cols);
            plan.workers = plan.workers.min(products.div_ceil(32768));
        }
        let safe = hyperl_memory::snapshot()?.workers(plan.workers, hyperl_memory::MIB);
        if safe == 0 || (workers.is_some() && safe < plan.workers) {
            return Err(invalid("requested workers exceed safe memory capacity"));
        }
        plan.workers = safe;
        Ok(Self {
            x,
            w,
            plan,
            automatic: workers.is_none(),
        })
    }
    pub fn plan(&self) -> &Plan {
        &self.plan
    }
    pub fn shape(&self) -> [usize; 2] {
        [self.x.rows, self.w.rows]
    }

    fn compute_cells(&self, first: usize, chunk: &mut [u8], stop: &AtomicBool) -> io::Result<()> {
        for (i, cell) in chunk.chunks_exact_mut(4).enumerate() {
            let linear = first + i;
            let x_start = (linear / self.w.rows) * self.x.cols;
            let w_start = (linear % self.w.rows) * self.w.cols;
            let mut sum = 0f32;
            if matches!(
                (self.x.encoding, self.w.encoding),
                (Encoding::F32, Encoding::F32)
            ) {
                let x = &self.x.data[x_start * 4..(x_start + self.x.cols) * 4];
                let w = &self.w.data[w_start * 4..(w_start + self.w.cols) * 4];
                for (xs, ws) in x.chunks(4096).zip(w.chunks(4096)) {
                    checkpoint(stop)?;
                    for (a, b) in xs.chunks_exact(4).zip(ws.chunks_exact(4)) {
                        sum += f32::from_le_bytes(a.try_into().unwrap())
                            * f32::from_le_bytes(b.try_into().unwrap());
                    }
                }
            } else {
                for k in 0..self.x.cols {
                    if k % 1024 == 0 {
                        checkpoint(stop)?;
                    }
                    sum += self.x.value(x_start + k) * self.w.value(w_start + k);
                }
            }
            if !sum.is_finite() {
                return Err(invalid("nonfinite projection"));
            }
            cell.copy_from_slice(&sum.to_le_bytes());
        }
        Ok(())
    }

    /// Returns little-endian F32 bytes ready for SafeTensors output. No
    /// intermediate dequantized matrix, output conversion or input clone.
    pub fn execute(&self, stop: &AtomicBool) -> io::Result<Vec<u8>> {
        checkpoint(stop)?;
        let _reservation = hyperl_memory::reserve(
            self.plan.output_bytes as u64 + self.plan.workers as u64 * 4 * hyperl_memory::MIB,
        )?;
        let mut result = Vec::new();
        result
            .try_reserve_exact(self.plan.output_bytes)
            .map_err(io::Error::other)?;
        result.resize(self.plan.output_bytes, 0);
        self.compute_range(0, &mut result, self.plan.workers, stop)?;
        Ok(result)
    }

    /// Stream complete FP32 cells in row-major order into the caller's staging
    /// file. Each tile shares the mapped inputs and uses the same arithmetic.
    pub fn write_tiled(
        &self,
        output: &mut impl io::Write,
        max_bytes: usize,
        stop: &AtomicBool,
    ) -> io::Result<()> {
        if max_bytes < 4 {
            return Err(invalid("tile must hold at least one F32"));
        }
        let mut offset = 0usize;
        while offset < self.plan.output_bytes {
            checkpoint(stop)?;
            let snapshot = hyperl_memory::snapshot()?;
            let workers = snapshot.workers(self.plan.workers, hyperl_memory::MIB);
            if workers == 0 || (!self.automatic && workers < self.plan.workers) {
                return Err(invalid("insufficient memory for projection workers"));
            }
            let cap = (snapshot.headroom() / 8).min(if cfg!(target_os = "android") {
                2 << 20
            } else {
                16 << 20
            }) as usize;
            let len = (self.plan.output_bytes - offset).min(max_bytes).min(cap) & !3usize;
            if len == 0 {
                return Err(invalid("insufficient memory for a projection tile"));
            }
            let _tile =
                hyperl_memory::reserve(len as u64 + workers as u64 * 4 * hyperl_memory::MIB)?;
            let mut buffer = Vec::new();
            buffer.try_reserve_exact(len).map_err(io::Error::other)?;
            buffer.resize(len, 0);
            self.compute_range(offset / 4, &mut buffer, workers, stop)?;
            output.write_all(&buffer)?;
            offset += len;
        }
        checkpoint(stop)
    }

    fn compute_range(
        &self,
        base: usize,
        result: &mut [u8],
        workers: usize,
        stop: &AtomicBool,
    ) -> io::Result<()> {
        if workers == 1 {
            self.compute_cells(base, result, stop)?;
            checkpoint(stop)?;
            return Ok(());
        }
        let chunk_cells = (result.len() / 4).div_ceil(workers);
        let projected = thread::scope(|scope| {
            let mut chunks = result.chunks_mut(chunk_cells * 4);
            let Some(local) = chunks.next() else {
                return Ok(());
            };
            let mut jobs = Vec::new();
            let mut spawn_error = None;
            for (group, chunk) in chunks.enumerate() {
                match thread::Builder::new().spawn_scoped(scope, move || {
                    self.compute_cells(base + (group + 1) * chunk_cells, chunk, stop)
                }) {
                    Ok(job) => jobs.push(job),
                    Err(error) => {
                        spawn_error = Some(error);
                        break;
                    }
                }
            }
            let computed = self.compute_cells(base, local, stop);
            for job in jobs {
                job.join()
                    .map_err(|_| io::Error::other("worker panicked"))??;
            }
            computed?;
            if let Some(error) = spawn_error {
                return Err(error);
            }
            checkpoint(stop)
        });
        match projected {
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                checkpoint(stop)?;
                self.compute_cells(base, result, stop)?;
            }
            status => status?,
        }
        checkpoint(stop)
    }
}

pub mod archive;

#[cfg(feature = "gpu")]
pub mod gpu;
