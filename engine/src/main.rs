// SPDX-License-Identifier: LicenseRef-HyperL-Community-1.0
mod cache;
mod shader;
use hyperl_engine::{
    archive::{transcode, Codec},
    Projection, Weights,
};
use sha2::{Digest, Sha256};
use std::time::Instant;
use std::{
    env,
    error::Error,
    io::{self, Write},
    path::Path,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    thread,
};
use tempfile::NamedTempFile;

const USAGE: &str = "hyperl-engine memory\nhyperl-engine cache MODEL SHA256 DIRECTORY QUOTA_BYTES\nhyperl-engine processors\nhyperl-engine {plan|project} FILE SHA256 INPUT WEIGHT BYTE_BUDGET {auto|WORKERS|gpu:ADAPTER|hbm:ADAPTER} [OUTPUT for project] [--int4-scale SCALE]\nhyperl-engine bench FILE SHA256 INPUT WEIGHT BYTE_BUDGET {auto|WORKERS|gpu:ADAPTER|hbm:ADAPTER} REPETITIONS [--int4-scale SCALE]\nhyperl-engine pack {auto|arithmetic|huffman|ans|raw} INPUT OUTPUT MAX_PLAIN_BYTES\nhyperl-engine unpack INPUT OUTPUT MAX_PLAIN_BYTES\nhyperl-engine translate-shader INPUT.wgsl {wgsl|spirv|metal|hlsl} NEW_OUTPUT";

fn publish(
    path: &Path,
    shape: [usize; 2],
    len: usize,
    stop: &AtomicBool,
    write: impl FnOnce(&mut NamedTempFile) -> io::Result<()>,
) -> io::Result<()> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    if path.try_exists()? {
        return Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            "output already exists",
        ));
    }
    hyperl_memory::disk_check(parent, len as u64 + 4096)?;
    let mut tmp = NamedTempFile::new_in(parent)?;
    // Fixed schema with integer-only fields. Eight-byte padding follows SafeTensors.
    let mut header = format!(
        r#"{{"output":{{"dtype":"F32","shape":[{},{}],"data_offsets":[0,{}]}}}}"#,
        shape[0], shape[1], len
    );
    header.extend(std::iter::repeat_n(' ', (8 - header.len() % 8) % 8));
    tmp.write_all(&(header.len() as u64).to_le_bytes())?;
    tmp.write_all(header.as_bytes())?;
    write(&mut tmp)?;
    if tmp.as_file().metadata()?.len() != 8 + header.len() as u64 + len as u64 {
        return Err(io::Error::other("incomplete projection"));
    }
    hyperl_memory::disk_check(parent, 0)?;
    tmp.as_file().sync_all()?;
    if stop.load(Ordering::Relaxed) {
        return Err(io::Error::new(io::ErrorKind::Interrupted, "cancelled"));
    }
    tmp.persist_noclobber(path)?;
    Ok(())
}

fn run() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = env::args().skip(1).collect();
    if args.as_slice() == ["memory"] {
        let s = hyperl_memory::snapshot()?;
        println!("{}", s.report());
        return Ok(());
    }
    if args.as_slice() == ["processors"] {
        println!(
            "backend=cpu logical_processors={} worker_cap=64",
            thread::available_parallelism()?
        );
        println!("architecture={} os={}", env::consts::ARCH, env::consts::OS);
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        println!(
            "cpu_features avx2={} fma={} f16c={}",
            std::is_x86_feature_detected!("avx2"),
            std::is_x86_feature_detected!("fma"),
            std::is_x86_feature_detected!("f16c")
        );
        #[cfg(target_arch = "aarch64")]
        println!(
            "cpu_features neon={} dotprod={}",
            std::arch::is_aarch64_feature_detected!("neon"),
            std::arch::is_aarch64_feature_detected!("dotprod")
        );
        #[cfg(feature = "gpu")]
        for name in hyperl_engine::gpu::devices() {
            println!("gpu:{name}");
        }
        return Ok(());
    }
    if args.as_slice() == ["--version"] {
        println!("hyperl-engine {}", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }
    if args.as_slice() == ["--help"] {
        println!("{USAGE}");
        return Ok(());
    }
    let stop = Arc::new(AtomicBool::new(false));
    hyperl_memory::check(16 * hyperl_memory::MIB)?;
    // Sample outside hot kernels. Reuse the existing cancellation checkpoints.
    let watcher = Arc::downgrade(&stop);
    thread::Builder::new()
        .name("memory-watch".into())
        .spawn(move || loop {
            thread::sleep(std::time::Duration::from_millis(250));
            let Some(token) = watcher.upgrade() else {
                break;
            };
            if let Err(err) = hyperl_memory::check(8 * hyperl_memory::MIB) {
                token.store(true, Ordering::Release);
                eprintln!("Memory watchdog: {err}");
                break;
            }
        })?;
    let signal = Arc::clone(&stop);
    ctrlc::set_handler(move || signal.store(true, Ordering::Relaxed))?;
    if let [cmd, input, target, output] = args.as_slice() {
        if cmd == "translate-shader" {
            return shader::translate(Path::new(input), target, Path::new(output), &stop);
        }
    }
    if let [cmd, model, hash, folder, quota] = args.as_slice() {
        if cmd == "cache" {
            let path = cache::stage(
                Path::new(model),
                hash,
                Path::new(folder),
                quota.parse()?,
                &stop,
            )?;
            println!("{}", path.display());
            return Ok(());
        }
    }
    let archive = match args.as_slice() {
        [cmd, mode, src, dst, max] if cmd == "pack" => {
            let codec = match mode.as_str() {
                "auto" => Codec::Auto,
                "arithmetic" => Codec::Arithmetic,
                "huffman" => Codec::Huffman,
                "ans" => Codec::Ans,
                "raw" => Codec::Raw,
                _ => return Err(USAGE.into()),
            };
            Some((src, dst, max, Some(codec)))
        }
        [cmd, src, dst, max] if cmd == "unpack" => Some((src, dst, max, None)),
        _ => None,
    };
    if let Some((src, dst, max, codec)) = archive {
        transcode(Path::new(src), Path::new(dst), codec, max.parse()?, &stop)?;
        return Ok(());
    }
    let action = args.first().map(String::as_str);
    let positional = match action {
        Some("plan") => 7,
        Some("bench" | "project") => 8,
        _ => return Err(USAGE.into()),
    };
    let project = action == Some("project");
    if args.len() != positional && args.len() != positional + 2 {
        return Err(USAGE.into());
    }
    let scale = match &args[positional..] {
        [] => None,
        [flag, value] if flag == "--int4-scale" => Some(value.parse()?),
        _ => return Err(USAGE.into()),
    };
    let mut digest = [0u8; 32];
    let hex = &args[2];
    if hex.len() != 64 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err("expected hexadecimal SHA-256".into());
    }
    for (i, byte) in digest.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&hex[2 * i..2 * i + 2], 16)?;
    }
    let budget = args[5].parse()?;
    let gpu = if args[6].starts_with("hbm:") {
        Some(args[6].as_str())
    } else {
        args[6].strip_prefix("gpu:")
    };
    let workers = if args[6] == "auto" || gpu.is_some() {
        None
    } else {
        Some(args[6].parse()?)
    };
    let repetitions = if action == Some("bench") {
        let count: usize = args[7].parse()?;
        if !(1..=100).contains(&count) {
            return Err("benchmark repetitions must be between 1 and 100".into());
        }
        Some(count)
    } else {
        None
    };
    let preparation = Instant::now();
    // CLI contract: the operator supplies an immutable, read-only artifact.
    let file = unsafe { Weights::open(Path::new(&args[1]), &digest, budget, &stop)? };
    let projection = Projection::prepare(&file, &args[3], &args[4], scale, budget, workers)?;
    if let Some(count) = repetitions {
        #[cfg(not(feature = "gpu"))]
        if gpu.is_some() {
            return Err("GPU feature required for GPU benchmark".into());
        }
        #[cfg(feature = "gpu")]
        let mut resident = gpu
            .map(|name| {
                hyperl_engine::gpu::ResidentProjection::prepare(&projection, name, budget, &stop)
            })
            .transpose()?;
        #[allow(unused_mut)]
        let mut execute = || {
            #[cfg(feature = "gpu")]
            if let Some(session) = resident.as_mut() {
                return session.execute(&stop);
            }
            projection.execute(&stop)
        };
        let setup_ms = preparation.elapsed().as_secs_f64() * 1000.0;
        let expected = Sha256::digest(execute()?);
        let mut timings = Vec::with_capacity(count);
        for _ in 0..count {
            let start = Instant::now();
            let output = execute()?;
            timings.push(start.elapsed());
            if Sha256::digest(&output) != expected {
                return Err("output digest changed between repeated projections".into());
            }
        }
        timings.sort_unstable();
        let millis = |i: usize| timings[i].as_secs_f64() * 1000.0;
        let median_ms = (millis((count - 1) / 2) + millis(count / 2)) / 2.0;
        let p95_ms = millis((95 * count).div_ceil(100) - 1);
        let plan = projection.plan();
        let [rows, columns] = projection.shape();
        let backend = if gpu.is_some() { "gpu" } else { "cpu" };
        let workers = if gpu.is_some() { 0 } else { plan.workers };
        println!("backend={backend} workers={workers} rows={rows} columns={columns} repetitions={count} setup_ms={setup_ms:.6} median_ms={median_ms:.6} p95_ms={p95_ms:.6} output_bytes={} output_sha256={expected:x}", plan.output_bytes);
        return Ok(());
    }
    if let Some(adapter) = gpu {
        if !project {
            return Err("GPU admission requires project and a device".into());
        }
        #[cfg(feature = "gpu")]
        {
            let data = hyperl_engine::gpu::project(&projection, adapter, budget, &stop)?;
            publish(
                Path::new(&args[7]),
                projection.shape(),
                data.len(),
                &stop,
                |file| {
                    for chunk in data.chunks(1024 * 1024) {
                        if stop.load(Ordering::Relaxed) {
                            return Err(io::Error::new(io::ErrorKind::Interrupted, "cancelled"));
                        }
                        file.write_all(chunk)?;
                    }
                    Ok(())
                },
            )?;
            println!("backend={adapter} output_bytes={}", data.len());
            return Ok(());
        }
        #[cfg(not(feature = "gpu"))]
        return Err(format!("GPU feature required for {adapter}").into());
    }
    let plan = projection.plan();
    println!(
        "backend=cpu workers={} tensor_bytes={} output_bytes={}",
        plan.workers, plan.tensor_bytes, plan.output_bytes
    );
    if project {
        let output = Path::new(&args[7]);
        publish(
            output,
            projection.shape(),
            plan.output_bytes,
            &stop,
            |file| projection.write_tiled(file, 16 * 1024 * 1024, &stop),
        )?;
    }
    Ok(())
}

fn main() {
    if let Err(err) = run() {
        eprintln!("{err}");
        std::process::exit(1);
    }
}
