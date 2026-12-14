// SPDX-License-Identifier: LicenseRef-HyperL-Community-1.0
// Copyright 2026 Sabbir Hassan Imon and respective contributors.

//! Port of `src/main/kotlin/org/hyperl/distributed/TokenFiles.kt`.
//!
//! Creates the private bearer-token file a shard worker authenticates with.
//! The file holds 32 random bytes encoded as URL-safe Base64 without padding,
//! followed by a single newline. It is created exclusively with POSIX mode
//! 0600 so a second attempt never silently replaces a live credential.

use anyhow::{ensure, Context, Result};
use rand::TryRngCore;
use rand::rngs::OsRng;
use std::fs;
use std::io::Write;
use std::path::Path;

/// Length of the raw secret in bytes.
const SECRET_BYTES: usize = 32;

/// Base64 encoding of the secret, URL-safe and without padding.
const BASE64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";

/// `TokenFiles` module entry points.
pub struct TokenFiles;

impl TokenFiles {
    /// Create a private worker token file at `path`.
    ///
    /// The parent directory must already exist and the destination must be
    /// absolute. The file is created exclusively, so an existing token file
    /// causes an error instead of being overwritten.
    pub fn create(path: &Path) -> Result<()> {
        let parent = path.parent().with_context(|| {
            format!(
                "Existing private parent and absolute destination required: {}",
                path.display()
            )
        })?;
        ensure!(
            path.is_absolute() && parent.is_dir(),
            "Existing private parent and absolute destination required"
        );
        let mut secret = [0u8; SECRET_BYTES];
        OsRng
            .try_fill_bytes(&mut secret)
            .map_err(|error| anyhow::Error::new(error).context("Cannot generate token secret"))?;
        let mut bytes = {
            let mut encoded = base64_url_no_pad(&secret).into_bytes();
            encoded.push(b'\n');
            encoded
        };
        secret.fill(0);
        let mut options = fs::OpenOptions::new();
        options.write(true).create_new(true);
        apply_private_file_mode(&mut options);
        let result = options
            .open(path)
            .and_then(|mut file| file.write_all(&bytes));
        bytes.fill(0);
        result.with_context(|| format!("Cannot create token file {}", path.display()))
    }
}

/// URL-safe Base64 without padding, matching
/// `Base64.getUrlEncoder().withoutPadding()`.
fn base64_url_no_pad(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = *chunk.get(1).unwrap_or(&0) as u32;
        let b2 = *chunk.get(2).unwrap_or(&0) as u32;
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(BASE64[((triple >> 18) & 0x3f) as usize] as char);
        out.push(BASE64[((triple >> 12) & 0x3f) as usize] as char);
        if chunk.len() > 1 {
            out.push(BASE64[((triple >> 6) & 0x3f) as usize] as char);
        }
        if chunk.len() > 2 {
            out.push(BASE64[(triple & 0x3f) as usize] as char);
        }
    }
    out
}

/// POSIX 0600 on the token file. A no-op on non-unix platforms.
fn apply_private_file_mode(options: &mut fs::OpenOptions) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    #[cfg(not(unix))]
    {
        let _ = options;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;

    fn temp_dir(prefix: &str) -> std::path::PathBuf {
        let unique = format!(
            "{}{}",
            prefix,
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("clock")
                .as_nanos()
        );
        let base = std::env::temp_dir().join(unique);
        fs::create_dir_all(&base).expect("create temp dir");
        base
    }

    #[test]
    fn creates_a_private_url_safe_token_file() {
        let dir = temp_dir("hyperl-token-");
        let token = dir.join("token");
        TokenFiles::create(&token).expect("create token");
        let bytes = fs::read(&token).expect("read token");
        assert_eq!(bytes.last(), Some(&b'\n'));
        assert_eq!(bytes.len(), 44, "32 bytes base64 without padding plus newline");
        let text = String::from_utf8(bytes[..bytes.len() - 1].to_vec()).expect("utf8");
        assert_eq!(text.len(), 43);
        assert!(
            text.bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-' || byte == b'_')
        );
        assert!(!text.contains('='));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&token).expect("stat token").permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn refuses_to_overwrite_an_existing_token() {
        let dir = temp_dir("hyperl-token-exists-");
        let token = dir.join("token");
        TokenFiles::create(&token).expect("create token");
        let error = TokenFiles::create(&token).expect_err("second create must fail");
        let kind = error
            .downcast_ref::<std::io::Error>()
            .map(|source| source.kind());
        assert_eq!(
            kind,
            Some(std::io::ErrorKind::AlreadyExists),
            "unexpected error: {error}"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn requires_an_absolute_path_inside_an_existing_directory() {
        let dir = temp_dir("hyperl-token-parent-");
        let relative = Path::new("relative-token");
        assert!(TokenFiles::create(relative).is_err());
        let missing = dir.join("missing").join("token");
        let error = TokenFiles::create(&missing).expect_err("missing parent must fail");
        assert!(
            error
                .to_string()
                .contains("Existing private parent and absolute destination required"),
            "unexpected error: {error}"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn base64_matches_the_java_url_encoder() {
        // 32 bytes encode to 43 unpadded characters.
        assert_eq!(base64_url_no_pad(&[0u8; 32]).len(), 43);
        assert_eq!(base64_url_no_pad(&[0u8; 3]), "AAAA");
        assert_eq!(base64_url_no_pad(&[0u8; 2]), "AAA");
        assert_eq!(base64_url_no_pad(&[0u8; 1]), "AA");
        assert_eq!(base64_url_no_pad(&[0xffu8; 3]), "____");
        assert_eq!(base64_url_no_pad(&[0xfbu8; 3]), "-_v7");
    }

    #[test]
    fn tokens_are_unique() {
        let dir = temp_dir("hyperl-token-unique-");
        let mut seen = std::collections::HashSet::new();
        for index in 0..8 {
            let token = dir.join(format!("token-{index}"));
            TokenFiles::create(&token).expect("create token");
            let mut text = String::new();
            fs::File::open(&token)
                .expect("open token")
                .read_to_string(&mut text)
                .expect("read token");
            assert!(seen.insert(text), "tokens must not repeat");
        }
        let _ = fs::remove_dir_all(&dir);
    }
}
