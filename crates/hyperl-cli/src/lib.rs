//! HyperL command line library.
//!
//! The CLI is being ported from Kotlin to Rust. This crate holds the ported
//! modules; the binary crate wires them to the command surface.

pub mod cluster;
pub mod cluster_planner;
pub mod hyperl_types;
pub mod large_data;
pub mod portable_emitter;
pub mod shard_protocol;
pub mod sharding_planner;
pub mod source_emitter;
pub mod telecom;
pub mod token_files;

#[cfg(test)]
mod test_heap;

/// Cap reads on the open file as well as checking its metadata. This also
/// handles files replaced or extended between the size check and read.
pub fn read_bounded(path: &std::path::Path, limit: usize) -> anyhow::Result<Vec<u8>> {
    use anyhow::{ensure, Context};
    use std::io::Read;
    let file = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    let info = file.metadata()?;
    ensure!(
        info.is_file() && info.len() <= limit as u64,
        "expected regular file within {limit} bytes"
    );
    let mut data = Vec::new();
    let max = (limit as u64)
        .checked_add(1)
        .context("read limit overflow")?;
    data.try_reserve_exact(info.len() as usize)?;
    file.take(max).read_to_end(&mut data)?;
    ensure!(data.len() <= limit, "file exceeds {limit} bytes");
    Ok(data)
}
