// SPDX-License-Identifier: LicenseRef-HyperL-Community-1.0
//! Optional, user-chosen staging for immutable model files on local storage.
//! Never cache prompts, tokens, keys, activations or outputs here.
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{self, Read, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
};
use tempfile::NamedTempFile;

fn fail(reason: &str) -> io::Error {
    io::Error::other(reason)
}
fn regular(path: &Path) -> io::Result<File> {
    if !path.symlink_metadata()?.is_file() {
        return Err(fail("cache expects regular files"));
    }
    File::open(path)
}

pub fn stage(
    source: &Path,
    hash: &str,
    folder: &Path,
    quota: u64,
    stop: &AtomicBool,
) -> io::Result<PathBuf> {
    if hash.len() != 64 || !hash.bytes().all(|c| c.is_ascii_hexdigit()) || quota == 0 {
        return Err(fail("expected a SHA-256 and positive cache quota"));
    }
    let hash = hash.to_ascii_lowercase();
    let folder = folder.canonicalize()?;
    let dir = folder.join("hyperl-cache-v1");
    #[allow(unused_mut)]
    let mut builder = fs::DirBuilder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    match builder.create(&dir) {
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists && dir.symlink_metadata()?.is_dir() => {}
        other => other?,
    }
    let lock = dir.join(".lock");
    if lock.try_exists()? && !lock.symlink_metadata()?.is_file() {
        return Err(fail("invalid cache lock"));
    }
    let guard = File::options()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(lock)?;
    guard
        .try_lock()
        .map_err(|_| fail("cache is busy or storage does not support locking"))?;
    let dest = dir.join(format!("{hash}.safetensors"));
    let hit = dest.try_exists()?;
    let input = regular(if hit { &dest } else { source })?;
    let size = input.metadata()?.len();
    if size == 0 || size > quota {
        return Err(fail("model exceeds cache quota or is empty"));
    }
    let mut total = if hit { 0 } else { size };
    for item in fs::read_dir(&dir)? {
        let item = item?;
        if !item.file_type()?.is_file() {
            return Err(fail("unexpected entry in model cache"));
        }
        total = total
            .checked_add(item.metadata()?.len())
            .ok_or_else(|| fail("cache size overflow"))?;
        if total > quota {
            return Err(fail("cache quota reached, remove unused cached models"));
        }
    }
    let _memory = hyperl_memory::reserve(4 * hyperl_memory::MIB)?;
    let mut stage = if hit {
        None
    } else {
        hyperl_memory::disk_check(&dir, size)?;
        Some(NamedTempFile::new_in(&dir)?)
    };
    let mut sha = Sha256::new();
    let mut buf = vec![0u8; hyperl_memory::MIB as usize];
    let mut bytes = 0u64;
    let mut input = input.take(size.saturating_add(1));
    loop {
        if stop.load(Ordering::Relaxed) {
            return Err(io::Error::new(io::ErrorKind::Interrupted, "cancelled"));
        }
        if bytes % (32 * hyperl_memory::MIB) == 0 {
            hyperl_memory::check(4 * hyperl_memory::MIB)?;
            if !hit {
                hyperl_memory::disk_check(&dir, size - bytes)?;
            }
        }
        let n = input.read(&mut buf)?;
        if n == 0 {
            break;
        }
        bytes += n as u64;
        if bytes > size {
            return Err(fail("model changed while reading"));
        }
        sha.update(&buf[..n]);
        if let Some(f) = stage.as_mut() {
            f.write_all(&buf[..n])?;
        }
    }
    if bytes != size || format!("{:x}", sha.finalize()) != hash {
        return Err(fail("cache SHA-256 mismatch, refusing to use or publish"));
    }
    if let Some(tmp) = stage {
        tmp.as_file().sync_all()?;
        if stop.load(Ordering::Relaxed) {
            return Err(io::Error::new(io::ErrorKind::Interrupted, "cancelled"));
        }
        tmp.persist_noclobber(&dest)?;
    }
    Ok(dest)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cache_quota_verify_hit_and_cleanup() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("model");
        fs::write(&p, b"model").unwrap();
        let hash = format!("{:x}", Sha256::digest(b"model"));
        let stop = AtomicBool::new(false);
        let run = |quota| stage(&p, &hash, d.path(), quota, &stop);
        assert!(run(4).is_err());
        stop.store(true, Ordering::Relaxed);
        assert!(run(5).is_err());
        stop.store(false, Ordering::Relaxed);
        assert!(stage(&p, &"0".repeat(64), d.path(), 5, &stop).is_err());
        let dest = run(5).unwrap();
        fs::remove_file(&p).unwrap();
        assert_eq!(run(5).unwrap(), dest);
        assert_eq!(fs::read(&dest).unwrap(), b"model");
        fs::write(&dest, b"other").unwrap();
        assert!(run(5).is_err());
        assert_eq!(fs::read_dir(dest.parent().unwrap()).unwrap().count(), 2);
    }
}
