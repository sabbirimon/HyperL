// SPDX-License-Identifier: LicenseRef-HyperL-Community-1.0
// Copyright 2026 Sabbir Hassan Imon and respective contributors.

//! Port of `src/main/kotlin/org/hyperl/LargeData.kt`.
//!
//! Explicit local encrypted storage. HLM2 writes; authenticated HLM1 reads remain supported.
//!
//! # On-disk format (HLM2)
//!
//! A dataset is a directory holding four entries:
//!
//! * `id` — a 36-byte lowercase UUID string (the dataset identity).
//! * `key-id` — the 64-character lowercase hex SHA-256 of the raw 32-byte AES key.
//! * `chunks/<gggg>/chunk_<index>.aesgcm` — the encrypted payload chunks.
//! * `manifest.aesgcm` — the encrypted, authenticated manifest.
//!
//! Chunk file layout (`plaintext_len + 28` bytes on disk):
//!
//! ```text
//! iv (12 bytes) || ciphertext (plaintext_len bytes) || GCM tag (16 bytes)
//! ```
//!
//! Manifest file layout:
//!
//! ```text
//! "HLM2" (4 ASCII bytes) || record*
//! ```
//!
//! where each record is:
//!
//! ```text
//! u16 big-endian length || iv (12 bytes) || ciphertext || GCM tag (16 bytes)
//! ```
//!
//! The u16 length counts the IV, ciphertext and tag together, exactly like
//! `DataOutputStream.writeShort` in the Kotlin writer.
//!
//! The legacy HLM1 layout differs in three ways: the magic is `"HLM1"`, chunks
//! live directly in the dataset root as `chunk_<index>.aesgcm`, and there is no
//! `key-id` file. The associated data strings differ too (see [`aad_chunk`] and
//! [`aad_manifest`]).
//!
//! There is no key derivation function. The key file *is* the AES-256 key.

use aes_gcm::aead::{Aead, KeyInit, Payload};
use aes_gcm::{Aes256Gcm, Nonce};
use anyhow::{bail, ensure, Context, Result};
use rand::TryRngCore;
use rand::rngs::OsRng;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

/// Chunk payload size. Matches `LargeData.CHUNK_BYTES`.
pub const CHUNK_BYTES: usize = 4 * 1024 * 1024;

/// Largest dataset accepted by import/export/rekey. Matches `LargeData.MAX_BYTES`.
pub const MAX_BYTES: i64 = 4i64 * 1024 * 1024 * 1024 * 1024;

/// Largest number of chunks in a dataset. Matches `LargeData.MAX_CHUNKS`.
pub const MAX_CHUNKS: i32 = 1_048_576;

/// AES-256 key length in bytes.
const KEY_BYTES: usize = 32;

/// GCM nonce length in bytes.
const IV_BYTES: usize = 12;

/// GCM authentication tag length in bytes.
const TAG_BYTES: usize = 16;

/// Overhead added to every encrypted chunk: nonce plus tag.
const CHUNK_OVERHEAD: usize = IV_BYTES + TAG_BYTES;

/// Number of chunks per group directory.
const CHUNK_GROUP: i32 = 1024;

/// Minimum accepted encrypted manifest record length (iv + minimum tag).
const MIN_RECORD_LEN: usize = IV_BYTES + TAG_BYTES;

/// Maximum accepted encrypted manifest record length.
const MAX_RECORD_LEN: usize = 540;

/// Minimum accepted manifest file size (magic plus one record).
const MIN_MANIFEST_BYTES: u64 = 32;

/// Maximum accepted manifest file size.
const MAX_MANIFEST_BYTES: u64 = 600_000_000;

/// Prefix of the private staging directories created during import/export/rekey.
const STAGE_PREFIX: &str = ".hyperl-data-";

/// One manifest chunk record. Mirrors the private Kotlin `DataRow`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DataRow {
    /// Index of the chunk inside the dataset.
    pub index: i32,
    /// Plaintext length of the chunk.
    pub bytes: i32,
    /// Lowercase hex SHA-256 of the chunk plaintext.
    pub sha256: String,
    /// Record discriminator. Always `"chunk"`.
    #[serde(default = "chunk_type")]
    pub r#type: String,
}

/// One manifest footer record. Mirrors the private Kotlin `DataFooter`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DataFooter {
    /// Total plaintext bytes across every chunk.
    #[serde(rename = "totalBytes")]
    pub total_bytes: i64,
    /// Total number of chunks.
    pub chunks: i32,
    /// Lowercase hex SHA-256 of the whole plaintext.
    pub sha256: String,
    /// Record discriminator. Always `"footer"`.
    #[serde(default = "footer_type")]
    pub r#type: String,
}

fn chunk_type() -> String {
    "chunk".to_string()
}

fn footer_type() -> String {
    "footer".to_string()
}

/// Summary of a dataset produced by import, export and rekey.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DatasetSummary {
    /// Total plaintext bytes.
    pub bytes: i64,
    /// Number of chunks.
    pub chunks: i32,
    /// Lowercase hex SHA-256 of the whole plaintext.
    pub sha256: String,
}

/// The `Json { encodeDefaults = true; prettyPrint = false }` instance used to
/// write manifest records. Field order follows the Kotlin declaration order.
fn encode_manifest_row(row: &DataRow) -> String {
    serde_json::to_string(row).expect("DataRow is always serializable")
}

fn encode_manifest_footer(footer: &DataFooter) -> String {
    serde_json::to_string(footer).expect("DataFooter is always serializable")
}

/// `large_data` module entry points.
pub struct LargeData;

impl LargeData {
    /// Create a new 32-byte AES-256 key file with POSIX mode 0600.
    ///
    /// The file is created exclusively; it is deleted again if the write fails.
    pub fn keygen(file: &Path) -> Result<()> {
        let parent = file
            .absolute_parent()
            .with_context(|| format!("Cannot resolve parent of {}", file.display()))?;
        let mut options = fs::OpenOptions::new();
        options.write(true).create_new(true);
        apply_private_file_mode(&mut options);
        let mut handle = match options.open(file) {
            Ok(handle) => handle,
            Err(error) => {
                // Kotlin's `Files.createFile` throws FileAlreadyExistsException here;
                // the failed file is not removed because it was never created by us.
                return Err(error).with_context(|| format!("Cannot create key file {}", file.display()));
            }
        };
        let _ = parent;
        let mut secret = [0u8; KEY_BYTES];
        if let Err(error) = OsRng.try_fill_bytes(&mut secret) {
            let _ = fs::remove_file(file);
            return Err(anyhow::Error::new(error).context("Cannot generate key material"));
        }
        if let Err(error) = handle.write_all(&secret) {
            let _ = fs::remove_file(file);
            return Err(anyhow::Error::new(error).context("Cannot write key file"));
        }
        secret.fill(0);
        Ok(())
    }

    /// Encrypt `source` into a new dataset directory at `destination`.
    pub fn import(
        source: &Path,
        destination: &Path,
        key_file: &Path,
        max_bytes: i64,
    ) -> Result<DatasetSummary> {
        ensure!(
            (1..=MAX_BYTES).contains(&max_bytes),
            "maxBytes in 1..MAX_BYTES required"
        );
        ensure!(
            is_regular_file_no_follow(source),
            "Source must be an existing regular file"
        );
        ensure!(
            !path_exists_no_follow(destination),
            "Destination exists; import never overwrites"
        );
        require_streaming_headroom()?;
        let key = read_key(key_file)?;
        let parent = destination
            .absolute_parent()
            .with_context(|| format!("Cannot resolve parent of {}", destination.display()))?;
        let stage = private_directory(&parent)?;
        let result = (|| -> Result<DatasetSummary> {
            let mut bytes: i64 = 0;
            let mut chunks: i32 = 0;
            let mut digest = Sha256::new();
            let summary;
            {
                let mut writer = DatasetWriter::create(&stage, &key)?;
                let mut input = fs::File::open(source)
                    .with_context(|| format!("Cannot open source {}", source.display()))?;
                let mut buffer = vec![0u8; CHUNK_BYTES];
                loop {
                    let read = input
                        .read(&mut buffer)
                        .with_context(|| format!("Cannot read source {}", source.display()))?;
                    if read == 0 {
                        break;
                    }
                    let data = &buffer[..read];
                    bytes += read as i64;
                    ensure!(
                        bytes <= max_bytes && chunks < MAX_CHUNKS,
                        "Dataset limit exceeded"
                    );
                    digest.update(data);
                    writer.append(data, chunks)?;
                    chunks += 1;
                }
                summary = DatasetSummary {
                    bytes,
                    chunks,
                    sha256: hex::encode(digest.finalize()),
                };
                writer.finish(&summary)?;
                writer.close()?;
            }
            publish_dataset(&stage, destination)?;
            Ok(summary)
        })();
        cleanup(&stage);
        result
    }

    /// Decrypt the dataset at `directory` into the plaintext file `destination`.
    pub fn export(
        directory: &Path,
        destination: &Path,
        key_file: &Path,
        max_bytes: i64,
    ) -> Result<DatasetSummary> {
        ensure!(
            (1..=MAX_BYTES).contains(&max_bytes),
            "maxBytes in 1..MAX_BYTES required"
        );
        ensure!(
            is_directory_no_follow(directory),
            "Dataset directory must exist"
        );
        ensure!(
            !path_exists_no_follow(destination),
            "Destination exists; export never overwrites"
        );
        require_streaming_headroom()?;
        let key = read_key(key_file)?;
        let parent = destination
            .absolute_parent()
            .with_context(|| format!("Cannot resolve parent of {}", destination.display()))?;
        let stage_dir = private_directory(&parent)?;
        let stage = stage_dir.join("output");
        let result = (|| -> Result<DatasetSummary> {
            let mut options = fs::OpenOptions::new();
            options.write(true).create_new(true);
            apply_private_file_mode(&mut options);
            let mut output = BufWriter::new(options.open(&stage).with_context(|| {
                format!("Cannot create staging file {}", stage.display())
            })?);
            let summary = {
                let mut sink = |data: &[u8], _index: i32| -> Result<()> {
                    output
                        .write_all(data)
                        .with_context(|| "Cannot write decrypted chunk")
                };
                verified(directory, &key, max_bytes, &mut sink)?
            };
            output.flush().context("Cannot flush decrypted output")?;
            output
                .get_ref()
                .sync_all()
                .context("Cannot sync decrypted output")?;
            // Same-filesystem hard-link creation fails atomically if the destination
            // already exists. Unsupported filesystems fail instead of overwriting.
            fs::hard_link(&stage, destination).with_context(|| {
                format!("Cannot publish {}", destination.display())
            })?;
            Ok(summary)
        })();
        cleanup(&stage_dir);
        result
    }

    /// Rewrite the dataset at `directory` under a new key into `destination`.
    pub fn rekey(
        directory: &Path,
        destination: &Path,
        old_key_file: &Path,
        new_key_file: &Path,
        max_bytes: i64,
    ) -> Result<DatasetSummary> {
        ensure!(
            (1..=MAX_BYTES).contains(&max_bytes),
            "maxBytes in 1..MAX_BYTES required"
        );
        ensure!(
            is_directory_no_follow(directory),
            "Dataset directory must exist"
        );
        ensure!(
            !path_exists_no_follow(destination),
            "Destination exists; rekey never overwrites"
        );
        require_streaming_headroom()?;
        let old_key = read_key(old_key_file)?;
        let new_key = read_key(new_key_file)?;
        ensure!(
            key_id(&old_key) != key_id(&new_key),
            "Choose a different new key"
        );
        let parent = destination
            .absolute_parent()
            .with_context(|| format!("Cannot resolve parent of {}", destination.display()))?;
        let stage = private_directory(&parent)?;
        let result = (|| -> Result<DatasetSummary> {
            let summary = {
                let mut writer = DatasetWriter::create(&stage, &new_key)?;
                let verified_summary = {
                    let mut sink = |data: &[u8], index: i32| -> Result<()> {
                        writer.append(data, index)
                    };
                    verified(directory, &old_key, max_bytes, &mut sink)?
                };
                writer.finish(&verified_summary)?;
                writer.close()?;
                verified_summary
            };
            publish_dataset(&stage, destination)?;
            Ok(summary)
        })();
        cleanup(&stage);
        result
    }
}

/// Lowercase hex SHA-256 of the key bytes. This is the dataset `key-id`.
fn key_id(key: &[u8; KEY_BYTES]) -> String {
    let mut digest = Sha256::new();
    digest.update(key);
    hex::encode(digest.finalize())
}

/// Lowercase hex SHA-256 of arbitrary bytes.
fn sha256_hex(bytes: &[u8]) -> String {
    let mut digest = Sha256::new();
    digest.update(bytes);
    hex::encode(digest.finalize())
}

/// Associated data for a chunk payload.
fn aad_chunk(version: i32, id: &str, key_id: Option<&str>, index: i32, bytes: i32) -> String {
    if version == 1 {
        format!("hyperl-dataset/1:{id}:{index}:{bytes}")
    } else {
        format!(
            "hyperl-dataset/2:{id}:{}:{index}:{bytes}",
            key_id.unwrap_or_default()
        )
    }
}

/// Associated data for a manifest record.
fn aad_manifest(version: i32, id: &str, key_id: Option<&str>, index: i32) -> String {
    if version == 1 {
        format!("hyperl-dataset/1:{id}:manifest:{index}")
    } else {
        format!(
            "hyperl-dataset/2:{id}:{}:manifest:{index}",
            key_id.unwrap_or_default()
        )
    }
}

/// Read and validate a 32-byte AES key file.
fn read_key(file: &Path) -> Result<[u8; KEY_BYTES]> {
    ensure!(
        is_regular_file_no_follow(file),
        "Expected an existing 32-byte AES key file"
    );
    let bytes = fs::read(file).with_context(|| format!("Cannot read key file {}", file.display()))?;
    ensure!(
        bytes.len() == KEY_BYTES,
        "Expected an existing 32-byte AES key file"
    );
    let mut key = [0u8; KEY_BYTES];
    key.copy_from_slice(&bytes);
    Ok(key)
}

/// Read and validate the dataset identity file.
fn read_id(dir: &Path) -> Result<String> {
    let file = dir.join("id");
    ensure!(
        is_regular_file_no_follow(&file) && file_size(&file) == Some(36),
        "Expected an existing 36-byte dataset identity"
    );
    let text = fs::read_to_string(&file).with_context(|| "Cannot read dataset identity")?;
    ensure!(
        is_uuid(&text),
        "Expected an existing 36-byte dataset identity"
    );
    Ok(text)
}

/// `UUID.fromString(text).toString() == text` — the canonical lowercase form.
fn is_uuid(text: &str) -> bool {
    if text.len() != 36 {
        return false;
    }
    let bytes = text.as_bytes();
    for (index, byte) in bytes.iter().enumerate() {
        let ok = match index {
            8 | 13 | 18 | 23 => *byte == b'-',
            _ => byte.is_ascii_digit() || (b'a'..=b'f').contains(byte),
        };
        if !ok {
            return false;
        }
    }
    true
}

/// Lowercase hex SHA-256 of an arbitrary byte slice, lowercase 64 chars.
fn is_digest(text: &str) -> bool {
    text.len() == 64
        && text
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

/// Path of the encrypted chunk with the given index.
fn chunk_path(dir: &Path, index: i32, version: i32) -> Result<PathBuf> {
    if version == 1 {
        return Ok(dir.join(format!("chunk_{index}.aesgcm")));
    }
    let root = dir.join("chunks");
    let group = root.join(format!("{:04x}", index / CHUNK_GROUP));
    ensure!(
        is_directory_no_follow(&root) && is_directory_no_follow(&group),
        "Invalid chunk directory"
    );
    Ok(group.join(format!("chunk_{index}.aesgcm")))
}

/// Encrypt `data` with AES-256-GCM, returning `iv || ciphertext || tag`.
fn seal(key: &[u8; KEY_BYTES], iv: &[u8; IV_BYTES], aad: &str, data: &[u8]) -> Result<Vec<u8>> {
    let cipher = Aes256Gcm::new_from_slice(key).map_err(|_| anyhow::anyhow!("Invalid AES key"))?;
    let nonce = Nonce::from_slice(iv);
    let payload = Payload {
        msg: data,
        aad: aad.as_bytes(),
    };
    cipher
        .encrypt(nonce, payload)
        .map_err(|_| anyhow::anyhow!("Encryption failed"))
}

/// Decrypt `iv || ciphertext || tag` with AES-256-GCM.
fn open(key: &[u8; KEY_BYTES], iv: &[u8; IV_BYTES], aad: &str, data: &[u8]) -> Result<Vec<u8>> {
    let cipher = Aes256Gcm::new_from_slice(key).map_err(|_| anyhow::anyhow!("Invalid AES key"))?;
    let nonce = Nonce::from_slice(iv);
    let payload = Payload {
        msg: data,
        aad: aad.as_bytes(),
    };
    cipher
        .decrypt(nonce, payload)
        .map_err(|_| anyhow::anyhow!("Authentication failed"))
}

/// A decoded manifest record: either a chunk row or the footer.
enum Record {
    Row(DataRow),
    Footer(DataFooter),
}

/// Parse one decrypted manifest record.
fn parse_record(text: &str, version: i32) -> Result<Record> {
    let mut value: serde_json::Value =
        serde_json::from_str(text).with_context(|| "Malformed manifest record")?;
    let fields = match value.as_object_mut() {
        Some(object) => object,
        None => bail!("Malformed manifest record"),
    };
    // Early Rust v2 writers used the field name from the struct.
    if version == 2 && fields.get("type").and_then(|kind| kind.as_str()) == Some("footer")
        && !fields.contains_key("totalBytes")
    {
        if let Some(total) = fields.remove("total_bytes") {
            fields.insert("totalBytes".into(), total);
        }
    }
    let row_keys = ["index", "bytes", "sha256"];
    let footer_keys = ["totalBytes", "chunks", "sha256"];
    let kind: String = if version == 1 {
        match fields.keys().map(|key| key.as_str()).collect::<Vec<_>>() {
            keys if keys.len() == 3 && keys.contains(&"index") && keys.contains(&"bytes") && keys.contains(&"sha256") => "chunk".to_string(),
            keys if keys.len() == 3 && keys.contains(&"totalBytes") && keys.contains(&"chunks") && keys.contains(&"sha256") => "footer".to_string(),
            _ => bail!("Unknown legacy manifest record"),
        }
    } else {
        fields
            .get("type")
            .and_then(|value| value.as_str())
            .with_context(|| "Unknown manifest record type")?
            .to_string()
    };
    let required: &[&str] = match kind.as_str() {
        "chunk" => &row_keys,
        "footer" => &footer_keys,
        _ => bail!("Unknown manifest record type"),
    };
    let expected_len = if version == 1 { required.len() } else { required.len() + 1 };
    ensure!(
        fields.len() == expected_len
            && required.iter().all(|name| fields.contains_key(*name))
            && (version == 1 || fields.contains_key("type")),
        "Unknown manifest record field"
    );
    let sha = fields
        .get("sha256")
        .and_then(|value| value.as_str())
        .with_context(|| "Unknown manifest record field")?;
    ensure!(is_digest(sha), "Unknown manifest record field");
    for name in required.iter().filter(|name| **name != "sha256") {
        let number = fields
            .get(*name)
            .with_context(|| "Unknown manifest record field")?;
        ensure!(
            number.is_i64() || number.is_u64(),
            "Invalid manifest integer"
        );
    }
    if kind == "chunk" {
        let row: DataRow =
            serde_json::from_value(value.clone()).with_context(|| "Unknown manifest record field")?;
        Ok(Record::Row(row))
    } else {
        let footer: DataFooter =
            serde_json::from_value(value.clone()).with_context(|| "Unknown manifest record field")?;
        Ok(Record::Footer(footer))
    }
}

/// Streaming reader over an encrypted manifest.
struct ManifestReader<'a> {
    input: BufReader<fs::File>,
    key: &'a [u8; KEY_BYTES],
    id: String,
    version: i32,
    key_id: Option<String>,
    index: i32,
}

impl<'a> ManifestReader<'a> {
    /// Read and decrypt the next record, or `None` at end of file.
    fn next(&mut self) -> Result<Option<String>> {
        let mut length_bytes = [0u8; 2];
        let mut read = 0usize;
        while read < 2 {
            let count = self.input.read(&mut length_bytes[read..])?;
            if count == 0 {
                if read == 0 {
                    return Ok(None);
                }
                bail!("Truncated/oversized manifest");
            }
            read += count;
        }
        ensure!(
            self.index <= MAX_CHUNKS,
            "Truncated/oversized manifest"
        );
        let length = ((length_bytes[0] as usize) << 8) | length_bytes[1] as usize;
        ensure!(
            (MIN_RECORD_LEN..=MAX_RECORD_LEN).contains(&length),
            "Truncated/oversized manifest"
        );
        let mut encrypted = vec![0u8; length];
        let mut read = 0usize;
        while read < length {
            let count = self.input.read(&mut encrypted[read..])?;
            if count == 0 {
                bail!("Truncated manifest record");
            }
            read += count;
        }
        let mut iv = [0u8; IV_BYTES];
        iv.copy_from_slice(&encrypted[..IV_BYTES]);
        let aad = aad_manifest(self.version, &self.id, self.key_id.as_deref(), self.index);
        self.index += 1;
        let plaintext = open(self.key, &iv, &aad, &encrypted[IV_BYTES..])?;
        String::from_utf8(plaintext).map(Some).context("Malformed manifest record")
    }
}

/// Open the encrypted manifest of a dataset.
fn open_manifest<'a>(
    dir: &Path,
    key: &'a [u8; KEY_BYTES],
) -> Result<ManifestReader<'a>> {
    let file = dir.join("manifest.aesgcm");
    ensure!(
        is_regular_file_no_follow(&file),
        "Expected an existing manifest"
    );
    let size = file_size(&file).unwrap_or(0);
    ensure!(
        (MIN_MANIFEST_BYTES..=MAX_MANIFEST_BYTES).contains(&size),
        "Expected an existing manifest"
    );
    let mut input = BufReader::new(fs::File::open(&file).context("Cannot open manifest")?);
    let mut magic = [0u8; 4];
    input.read_exact(&mut magic).context("Truncated manifest")?;
    let version = match &magic {
        b"HLM1" => 1,
        b"HLM2" => 2,
        _ => bail!("Unknown manifest format"),
    };
    let key_id = if version == 2 {
        let key_file = dir.join("key-id");
        ensure!(
            is_regular_file_no_follow(&key_file) && file_size(&key_file) == Some(64),
            "Dataset key ID mismatch"
        );
        let text = fs::read_to_string(&key_file).context("Cannot read dataset key ID")?;
        ensure!(
            is_digest(&text) && text == key_id(key),
            "Dataset key ID mismatch"
        );
        Some(text)
    } else {
        None
    };
    let id = read_id(dir)?;
    Ok(ManifestReader {
        input,
        key,
        id,
        version,
        key_id,
        index: 0,
    })
}

/// Verify every chunk of the dataset and feed the plaintext to `consume`.
fn verified(
    directory: &Path,
    key: &[u8; KEY_BYTES],
    max_bytes: i64,
    consume: &mut dyn FnMut(&[u8], i32) -> Result<()>,
) -> Result<DatasetSummary> {
    let mut bytes: i64 = 0;
    let mut chunks: i32 = 0;
    let mut footer: Option<DataFooter> = None;
    let mut digest = Sha256::new();
    let mut reader = open_manifest(directory, key)?;
    loop {
        let text = match reader.next()? {
            Some(text) => text,
            None => break,
        };
        ensure!(footer.is_none(), "Trailing manifest rows");
        match parse_record(&text, reader.version)? {
            Record::Footer(end) => {
                footer = Some(end);
                continue;
            }
            Record::Row(row) => {
                ensure!(
                    row.index == chunks && chunks < MAX_CHUNKS && (1..=CHUNK_BYTES as i32).contains(&row.bytes),
                    "Invalid chunk manifest row"
                );
                bytes += row.bytes as i64;
                ensure!(bytes <= max_bytes, "Dataset limit exceeded");
                let file = chunk_path(directory, chunks, reader.version)?;
                ensure!(
                    is_regular_file_no_follow(&file)
                        && file_size(&file) == Some(row.bytes as u64 + CHUNK_OVERHEAD as u64),
                    "Chunk length mismatch"
                );
                let encrypted = fs::read(&file).context("Cannot read chunk")?;
                let mut iv = [0u8; IV_BYTES];
                iv.copy_from_slice(&encrypted[..IV_BYTES]);
                let aad = aad_chunk(
                    reader.version,
                    &reader.id,
                    reader.key_id.as_deref(),
                    chunks,
                    row.bytes,
                );
                let mut data = open(key, &iv, &aad, &encrypted[IV_BYTES..])?;
                let outcome = (|| -> Result<()> {
                    ensure!(
                        sha256_hex(&data) == row.sha256,
                        "Chunk integrity mismatch"
                    );
                    digest.update(&data);
                    consume(&data, chunks)
                })();
                data.fill(0);
                outcome?;
                chunks += 1;
            }
        }
    }
    let expected = footer.context("Missing authenticated footer")?;
    let sha = hex::encode(digest.finalize());
    ensure!(
        expected.total_bytes == bytes && expected.chunks == chunks && expected.sha256 == sha,
        "Dataset integrity mismatch"
    );
    Ok(DatasetSummary {
        bytes,
        chunks,
        sha256: sha,
    })
}

/// Writer for a staged dataset directory.
struct DatasetWriter {
    stage: PathBuf,
    key: [u8; KEY_BYTES],
    id: String,
    key_id: String,
    rows: BufWriter<fs::File>,
}

impl DatasetWriter {
    /// Create the staged dataset skeleton and the manifest header.
    fn create(stage: &Path, key: &[u8; KEY_BYTES]) -> Result<Self> {
        let id = random_uuid_v4();
        let key_id = key_id(key);
        write_new_file(&stage.join("id"), id.as_bytes())?;
        write_new_file(&stage.join("key-id"), key_id.as_bytes())?;
        fs::create_dir(stage.join("chunks")).context("Cannot create chunk directory")?;
        let mut options = fs::OpenOptions::new();
        options.write(true).create_new(true);
        let file = options
            .open(stage.join("manifest.aesgcm"))
            .context("Cannot create manifest")?;
        let mut rows = BufWriter::new(file);
        rows.write_all(b"HLM2").context("Cannot write manifest header")?;
        Ok(Self {
            stage: stage.to_path_buf(),
            key: *key,
            id,
            key_id,
            rows,
        })
    }

    /// Encrypt and store one chunk, then append its manifest row.
    fn append(&mut self, data: &[u8], index: i32) -> Result<()> {
        let group = self
            .stage
            .join("chunks")
            .join(format!("{:04x}", index / CHUNK_GROUP));
        if !path_exists_no_follow(&group) {
            fs::create_dir(&group).context("Cannot create chunk group")?;
        }
        let mut iv = [0u8; IV_BYTES];
        OsRng
            .try_fill_bytes(&mut iv)
            .map_err(|error| anyhow::Error::new(error).context("Cannot generate nonce"))?;
        let aad = aad_chunk(2, &self.id, Some(&self.key_id), index, data.len() as i32);
        let encrypted = seal(&self.key, &iv, &aad, data)?;
        let mut options = fs::OpenOptions::new();
        options.write(true).create_new(true);
        let mut output = options
            .open(chunk_path(&self.stage, index, 2)?)
            .context("Cannot create chunk")?;
        output.write_all(&iv).context("Cannot write chunk")?;
        output
            .write_all(&encrypted)
            .context("Cannot write chunk")?;
        let row = DataRow {
            index,
            bytes: data.len() as i32,
            sha256: sha256_hex(data),
            r#type: chunk_type(),
        };
        let text = encode_manifest_row(&row);
        self.frame(index, &text)
    }

    /// Append the authenticated footer record.
    fn finish(&mut self, summary: &DatasetSummary) -> Result<()> {
        let footer = DataFooter {
            total_bytes: summary.bytes,
            chunks: summary.chunks,
            sha256: summary.sha256.clone(),
            r#type: footer_type(),
        };
        let text = encode_manifest_footer(&footer);
        let index = summary.chunks;
        self.frame(index, &text)
    }

    /// Encrypt and append one manifest frame.
    fn frame(&mut self, index: i32, text: &str) -> Result<()> {
        let data = text.as_bytes();
        ensure!(data.len() <= 512, "Manifest record too large");
        let mut iv = [0u8; IV_BYTES];
        OsRng
            .try_fill_bytes(&mut iv)
            .map_err(|error| anyhow::Error::new(error).context("Cannot generate nonce"))?;
        let aad = aad_manifest(2, &self.id, Some(&self.key_id), index);
        let encrypted = seal(&self.key, &iv, &aad, data)?;
        let total = (IV_BYTES + encrypted.len()) as u16;
        self.rows
            .write_all(&total.to_be_bytes())
            .context("Cannot write manifest")?;
        self.rows.write_all(&iv).context("Cannot write manifest")?;
        self.rows
            .write_all(&encrypted)
            .context("Cannot write manifest")?;
        Ok(())
    }

    /// Flush and close the manifest file.
    fn close(&mut self) -> Result<()> {
        self.rows.flush().context("Cannot flush manifest")?;
        self.rows
            .get_ref()
            .sync_all()
            .context("Cannot sync manifest")?;
        Ok(())
    }
}

/// Reserve without overwrite, publish the authenticated manifest last.
fn publish_dataset(stage: &Path, destination: &Path) -> Result<()> {
    create_private_dir(destination)
        .with_context(|| format!("Cannot create dataset directory {}", destination.display()))?;
    let mut published = false;
    let result = (|| -> Result<()> {
        for name in ["id", "key-id", "chunks", "manifest.aesgcm"] {
            fs::rename(stage.join(name), destination.join(name))
                .with_context(|| format!("Cannot publish {name}"))?;
        }
        published = true;
        Ok(())
    })();
    if !published {
        cleanup(destination);
    }
    result
}

/// Create a private staging directory next to the destination.
fn private_directory(parent: &Path) -> Result<PathBuf> {
    let dir = create_private_temp_dir(parent)?;
    Ok(dir)
}

/// `Files.createTempDirectory(parent, ".hyperl-data-")` plus POSIX 0700.
fn create_private_temp_dir(parent: &Path) -> Result<PathBuf> {
    for _ in 0..64 {
        let suffix = random_uuid_v4().replace('-', "");
        let candidate = parent.join(format!("{STAGE_PREFIX}{suffix}"));
        match create_private_dir(&candidate) {
            Ok(()) => {
                set_private_dir_mode(&candidate);
                return Ok(candidate);
            }
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => {
                return Err(anyhow::Error::new(error).context("Cannot create staging directory"))
            }
        }
    }
    bail!("Cannot create staging directory")
}

/// Delete a directory tree, deepest entries first. Missing entries are ignored.
fn cleanup(dir: &Path) {
    if !path_exists_no_follow(dir) {
        return;
    }
    let mut entries: Vec<PathBuf> = Vec::new();
    collect_paths(dir, &mut entries);
    entries.sort_by(|left, right| right.components().count().cmp(&left.components().count()));
    for entry in entries {
        let _ = fs::remove_file(&entry);
        let _ = fs::remove_dir(&entry);
    }
}

fn collect_paths(dir: &Path, out: &mut Vec<PathBuf>) {
    out.push(dir.to_path_buf());
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                collect_paths(&path, out);
            } else {
                out.push(path);
            }
        }
    }
}

/// Write a new file with exclusive creation.
fn write_new_file(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut options = fs::OpenOptions::new();
    options.write(true).create_new(true);
    options
        .open(path)
        .with_context(|| format!("Cannot create {}", path.display()))?
        .write_all(bytes)
        .with_context(|| format!("Cannot write {}", path.display()))
}

/// `true` when the path exists and is a regular file, without following symlinks.
fn is_regular_file_no_follow(path: &Path) -> bool {
    fs::symlink_metadata(path)
        .map(|meta| meta.is_file())
        .unwrap_or(false)
}

/// `true` when the path exists and is a directory, without following symlinks.
fn is_directory_no_follow(path: &Path) -> bool {
    fs::symlink_metadata(path)
        .map(|meta| meta.is_dir())
        .unwrap_or(false)
}

/// `true` when the path exists at all, without following symlinks.
fn path_exists_no_follow(path: &Path) -> bool {
    fs::symlink_metadata(path).is_ok()
}

/// Size of a path in bytes, or `None` when it cannot be read.
fn file_size(path: &Path) -> Option<u64> {
    fs::symlink_metadata(path).ok().map(|meta| meta.len())
}

/// Absolute parent directory of a path.
trait AbsoluteParent {
    fn absolute_parent(&self) -> Option<PathBuf>;
}

impl AbsoluteParent for Path {
    fn absolute_parent(&self) -> Option<PathBuf> {
        if self.is_absolute() {
            self.parent().map(Path::to_path_buf)
        } else {
            let absolute = std::env::current_dir().ok()?.join(self);
            absolute.parent().map(Path::to_path_buf)
        }
    }
}

/// POSIX 0600 on the key and token files. A no-op on non-unix platforms.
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

/// POSIX 0700 on private directories. A no-op on non-unix platforms.
fn create_private_dir(path: &Path) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        let mut builder = fs::DirBuilder::new();
        builder.recursive(false).mode(0o700);
        builder.create(path)
    }
    #[cfg(not(unix))]
    {
        fs::DirBuilder::new().recursive(false).create(path)
    }
}

/// Set POSIX 0700 on an existing directory. A no-op on non-unix platforms.
fn set_private_dir_mode(path: &Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o700));
    }
    #[cfg(not(unix))]
    {
        let _ = path;
    }
}

/// Random version-4 UUID in the canonical lowercase hyphenated form.
pub fn random_uuid_v4() -> String {
    let mut bytes = [0u8; 16];
    OsRng
        .try_fill_bytes(&mut bytes)
        .expect("the operating system random source is available");
    bytes[6] = (bytes[6] & 0x0f) | 0x40;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    let hex = hex::encode(bytes);
    format!(
        "{}-{}-{}-{}-{}",
        &hex[0..8],
        &hex[8..12],
        &hex[12..16],
        &hex[16..20],
        &hex[20..32]
    )
}

/// Bounded streaming headroom check. Mirrors
/// `MemoryPlanner.requireStreamingHeadroom`, which requires 32 MiB of
/// observed headroom before any encrypted dataset buffer is allocated.
fn require_streaming_headroom() -> Result<()> {
    const REQUIRED: u64 = 32 * 1024 * 1024;
    let available = available_memory_bytes();
    ensure!(
        available >= REQUIRED,
        "Insufficient observed memory headroom for bounded encrypted dataset buffers"
    );
    Ok(())
}

/// Observed free memory in bytes, or `u64::MAX` when it cannot be determined.
fn available_memory_bytes() -> u64 {
    #[cfg(target_os = "macos")]
    {
        if let Ok(text) = std::fs::read_to_string("/proc/meminfo") {
            if let Some(value) = parse_meminfo_available(&text) {
                return value;
            }
        }
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(text) = std::fs::read_to_string("/proc/meminfo") {
            if let Some(value) = parse_meminfo_available(&text) {
                return value;
            }
        }
    }
    u64::MAX
}

/// Parse `MemAvailable:` from a Linux-style `/proc/meminfo`.
#[cfg(any(target_os = "linux", target_os = "macos"))]
fn parse_meminfo_available(text: &str) -> Option<u64> {
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let value: u64 = rest.trim().trim_end_matches(" kB").trim().parse().ok()?;
            return Some(value * 1024);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn temp_dir(prefix: &str) -> PathBuf {
        let base = std::env::temp_dir().join(format!("{prefix}{}", random_uuid_v4()));
        fs::create_dir_all(&base).expect("create temp dir");
        base
    }

    fn remove_tree(root: &Path) {
        cleanup(root);
    }

    #[test]
    fn canonical_and_early_rust_footers_decode_to_the_same_total() {
        let footer = DataFooter { total_bytes: 17, chunks: 1, sha256: "a".repeat(64), r#type: footer_type() };
        let canonical = serde_json::to_string(&footer).unwrap();
        assert!(canonical.contains("totalBytes"));
        let early = canonical.replace("totalBytes", "total_bytes");
        for text in [canonical, early] {
            assert!(matches!(parse_record(&text, 2), Ok(Record::Footer(row)) if row == footer));
        }
    }

    #[test]
    fn keygen_creates_a_32_byte_private_key() {
        let dir = temp_dir("hyperl-keygen-");
        let key = dir.join("key");
        LargeData::keygen(&key).expect("keygen");
        let bytes = fs::read(&key).expect("read key");
        assert_eq!(bytes.len(), 32);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&key).expect("stat key").permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }
        remove_tree(&dir);
    }

    #[test]
    fn keygen_refuses_to_overwrite() {
        let dir = temp_dir("hyperl-keygen-exists-");
        let key = dir.join("key");
        LargeData::keygen(&key).expect("keygen");
        assert!(LargeData::keygen(&key).is_err());
        remove_tree(&dir);
    }

    #[test]
    fn empty_file_imports_and_exports_to_zero_bytes() {
        let dir = temp_dir("hyperl-empty-");
        let key = dir.join("key");
        LargeData::keygen(&key).expect("keygen");
        let source = dir.join("source");
        fs::write(&source, []).expect("write source");
        let dataset = dir.join("dataset");
        let summary = LargeData::import(&source, &dataset, &key, 1).expect("import");
        assert_eq!(summary.bytes, 0);
        assert_eq!(summary.chunks, 0);
        let restored = dir.join("restored");
        let exported = LargeData::export(&dataset, &restored, &key, 1).expect("export");
        assert_eq!(exported, summary);
        assert_eq!(fs::read(&restored).expect("read restored").len(), 0);
        remove_tree(&dir);
    }

    #[test]
    fn multi_chunk_file_encrypts_and_restores() {
        let dir = temp_dir("hyperl-multichunk-");
        let data: Vec<u8> = (0..(CHUNK_BYTES + 512))
            .map(|index| (index % 251) as u8)
            .collect();
        let source = dir.join("source");
        fs::write(&source, &data).expect("write source");
        let key = dir.join("key");
        LargeData::keygen(&key).expect("keygen");
        let dataset = dir.join("dataset");
        let summary = LargeData::import(&source, &dataset, &key, data.len() as i64).expect("import");
        assert_eq!(summary.chunks, 2);
        assert_eq!(summary.bytes, data.len() as i64);
        let restored = dir.join("restored");
        let exported = LargeData::export(&dataset, &restored, &key, data.len() as i64).expect("export");
        assert_eq!(exported, summary);
        assert_eq!(fs::read(&restored).expect("read restored"), data);
        // The ciphertext must not contain the plaintext prefix.
        let chunk = fs::read(dataset.join("chunks/0000/chunk_0.aesgcm")).expect("read chunk");
        assert_ne!(&chunk[12..24], &data[0..12]);
        remove_tree(&dir);
    }

    #[test]
    fn truncated_or_tampered_manifest_never_publishes() {
        let dir = temp_dir("hyperl-tamper-");
        let key = dir.join("key");
        LargeData::keygen(&key).expect("keygen");
        let source = dir.join("source");
        fs::write(&source, []).expect("write source");
        let dataset = dir.join("dataset");
        LargeData::import(&source, &dataset, &key, 1).expect("import");
        let restored = dir.join("empty");
        assert_eq!(
            LargeData::export(&dataset, &restored, &key, 1)
                .expect("export")
                .bytes,
            0
        );
        let manifest = dataset.join("manifest.aesgcm");
        let original = fs::read(&manifest).expect("read manifest");
        let mut flipped = original.clone();
        let last = flipped.len() - 1;
        flipped[last] ^= 1;
        for broken in [original[..original.len() - 1].to_vec(), flipped] {
            fs::write(&manifest, &broken).expect("write manifest");
            let output = dir.join("unverified");
            assert!(LargeData::export(&dataset, &output, &key, 1).is_err());
            assert!(!path_exists_no_follow(&output));
        }
        remove_tree(&dir);
    }

    #[test]
    fn wrong_key_quota_and_tamper_never_publish_output() {
        let dir = temp_dir("hyperl-fail-");
        let source = dir.join("source");
        fs::write(&source, [1u8, 2, 3]).expect("write source");
        let key = dir.join("key");
        let wrong = dir.join("wrong");
        LargeData::keygen(&key).expect("keygen");
        LargeData::keygen(&wrong).expect("keygen");
        assert!(LargeData::import(&source, &dir.join("overquota"), &key, 2).is_err());
        assert!(!path_exists_no_follow(&dir.join("overquota")));
        let dataset = dir.join("dataset");
        LargeData::import(&source, &dataset, &key, 3).expect("import");
        let output = dir.join("output");
        assert!(LargeData::export(&dataset, &output, &wrong, 3).is_err());
        assert!(!path_exists_no_follow(&output));
        let chunk_path = dataset.join("chunks/0000/chunk_0.aesgcm");
        let mut bytes = fs::read(&chunk_path).expect("read chunk");
        let last = bytes.len() - 1;
        bytes[last] ^= 1;
        fs::write(&chunk_path, &bytes).expect("write chunk");
        assert!(LargeData::export(&dataset, &output, &key, 3).is_err());
        assert!(!path_exists_no_follow(&output));
        let staged = fs::read_dir(&dir)
            .expect("read dir")
            .flatten()
            .filter(|entry| {
                entry
                    .file_name()
                    .to_string_lossy()
                    .starts_with(STAGE_PREFIX)
            })
            .count();
        assert_eq!(staged, 0);
        remove_tree(&dir);
    }

    #[test]
    fn rekey_rotates_the_key_and_keeps_the_source() {
        let dir = temp_dir("hyperl-rekey-");
        let old_key = dir.join("old-key");
        let new_key = dir.join("new-key");
        LargeData::keygen(&old_key).expect("keygen");
        LargeData::keygen(&new_key).expect("keygen");
        let data = [1u8, 2, 3];
        let source = dir.join("source");
        fs::write(&source, data).expect("write source");
        let dataset = dir.join("dataset");
        let summary = LargeData::import(&source, &dataset, &old_key, 3).expect("import");
        let original_manifest = fs::read(dataset.join("manifest.aesgcm")).expect("read manifest");
        let rotated = dir.join("rotated");
        assert_eq!(
            LargeData::rekey(&dataset, &rotated, &old_key, &new_key, 3).expect("rekey"),
            summary
        );
        assert_ne!(
            fs::read_to_string(dataset.join("key-id")).expect("read key id"),
            fs::read_to_string(rotated.join("key-id")).expect("read key id")
        );
        assert_eq!(
            fs::read(dataset.join("manifest.aesgcm")).expect("read manifest"),
            original_manifest
        );
        let output = dir.join("output");
        assert_eq!(
            LargeData::export(&rotated, &output, &new_key, 3)
                .expect("export")
                .bytes,
            3
        );
        assert_eq!(fs::read(&output).expect("read output"), data);
        // The old key must not decrypt the rotated dataset.
        assert!(LargeData::export(&rotated, &dir.join("wrong"), &old_key, 3).is_err());
        assert!(!path_exists_no_follow(&dir.join("wrong")));
        // Rekey and export never overwrite.
        assert!(LargeData::rekey(&dataset, &rotated, &old_key, &new_key, 3).is_err());
        assert!(LargeData::export(&rotated, &source, &new_key, 3).is_err());
        assert_eq!(fs::read(&source).expect("read source"), data);
        remove_tree(&dir);
    }

    #[test]
    fn rekey_rejects_the_same_key() {
        let dir = temp_dir("hyperl-samekey-");
        let key = dir.join("key");
        LargeData::keygen(&key).expect("keygen");
        let source = dir.join("source");
        fs::write(&source, [1u8, 2, 3]).expect("write source");
        let dataset = dir.join("dataset");
        LargeData::import(&source, &dataset, &key, 3).expect("import");
        let error = LargeData::rekey(&dataset, &dir.join("rotated"), &key, &key, 3)
            .expect_err("same key must be rejected");
        assert!(
            error.to_string().contains("Choose a different new key"),
            "unexpected error: {error}"
        );
        remove_tree(&dir);
    }

    /// Independently authored fixture writer, mirroring the Kotlin
    /// `DatasetFormatTest`: it builds the encrypted dataset by hand so the Rust
    /// reader is checked against an outside description of the format.
    fn fixture(
        root: &Path,
        key: &[u8; KEY_BYTES],
        version: i32,
        records: &[String],
        payload: &[u8],
    ) -> PathBuf {
        fs::create_dir_all(root).expect("create fixture root");
        let dataset = root.join("dataset");
        fs::create_dir(&dataset).expect("create dataset");
        let id = random_uuid_v4();
        let id_value = key_id(key);
        fs::write(dataset.join("id"), &id).expect("write id");
        let prefix = if version == 2 {
            fs::write(dataset.join("key-id"), &id_value).expect("write key id");
            fs::create_dir_all(dataset.join("chunks/0000")).expect("create chunks");
            format!("hyperl-dataset/{version}:{id}:{id_value}")
        } else {
            format!("hyperl-dataset/{version}:{id}")
        };
        let chunk_path = if version == 1 {
            dataset.join("chunk_0.aesgcm")
        } else {
            dataset.join("chunks/0000/chunk_0.aesgcm")
        };
        let mut iv = [0u8; IV_BYTES];
        OsRng.try_fill_bytes(&mut iv).expect("nonce");
        let sealed = seal(
            key,
            &iv,
            &format!("{prefix}:0:{}", payload.len()),
            payload,
        )
        .expect("seal");
        let mut chunk = Vec::with_capacity(IV_BYTES + sealed.len());
        chunk.extend_from_slice(&iv);
        chunk.extend_from_slice(&sealed);
        fs::write(&chunk_path, &chunk).expect("write chunk");

        let mut manifest: Vec<u8> = Vec::new();
        manifest.extend_from_slice(format!("HLM{version}").as_bytes());
        for (index, text) in records.iter().enumerate() {
            let mut iv = [0u8; IV_BYTES];
            OsRng.try_fill_bytes(&mut iv).expect("nonce");
            let sealed = seal(
                key,
                &iv,
                &format!("{prefix}:manifest:{index}"),
                text.as_bytes(),
            )
            .expect("seal");
            let total = (IV_BYTES + sealed.len()) as u16;
            manifest.extend_from_slice(&total.to_be_bytes());
            manifest.extend_from_slice(&iv);
            manifest.extend_from_slice(&sealed);
        }
        fs::write(dataset.join("manifest.aesgcm"), &manifest).expect("write manifest");
        dataset
    }

    #[test]
    fn legacy_manifest_exports_and_rotates_into_the_typed_format() {
        let dir = temp_dir("hyperl-legacy-");
        let old_key = dir.join("old-key");
        let new_key = dir.join("new-key");
        LargeData::keygen(&old_key).expect("keygen");
        LargeData::keygen(&new_key).expect("keygen");
        let old_bytes = fs::read(&old_key).expect("read old key");
        let mut old_array = [0u8; KEY_BYTES];
        old_array.copy_from_slice(&old_bytes);
        let digest = sha256_hex(&[1, 2, 3]);
        let legacy = fixture(
            &dir.join("legacy"),
            &old_array,
            1,
            &[
                format!("{{\"index\":0,\"bytes\":3,\"sha256\":\"{digest}\"}}"),
                format!("{{\"totalBytes\":3,\"chunks\":1,\"sha256\":\"{digest}\"}}"),
            ],
            &[1, 2, 3],
        );
        let original = fs::read(legacy.join("manifest.aesgcm")).expect("read manifest");
        let summary = LargeData::export(&legacy, &dir.join("restored"), &old_key, 3).expect("export");
        let rotated = dir.join("rotated");
        assert_eq!(
            LargeData::rekey(&legacy, &rotated, &old_key, &new_key, 3).expect("rekey"),
            summary
        );
        assert_eq!(
            &fs::read(rotated.join("manifest.aesgcm")).expect("read manifest")[..4],
            b"HLM2"
        );
        let new_output = dir.join("new-output");
        assert_eq!(
            LargeData::export(&rotated, &new_output, &new_key, 3)
                .expect("export")
                .bytes,
            3
        );
        assert_eq!(fs::read(&new_output).expect("read output"), vec![1, 2, 3]);
        assert_eq!(
            fs::read(legacy.join("manifest.aesgcm")).expect("read manifest"),
            original
        );
        remove_tree(&dir);
    }

    #[test]
    fn authenticated_malformed_records_never_publish_output() {
        let dir = temp_dir("hyperl-schema-");
        let key = dir.join("key");
        let new_key = dir.join("new-key");
        LargeData::keygen(&key).expect("keygen");
        LargeData::keygen(&new_key).expect("keygen");
        let key_bytes = fs::read(&key).expect("read key");
        let mut key_array = [0u8; KEY_BYTES];
        key_array.copy_from_slice(&key_bytes);
        let digest = sha256_hex(&[1, 2, 3]);
        let cases = vec![
            format!("{{\"type\":\"unknown\",\"index\":0,\"bytes\":3,\"sha256\":\"{digest}\"}}"),
            format!("{{\"type\":\"chunk\",\"index\":0,\"bytes\":\"3\",\"sha256\":\"{digest}\"}}"),
            format!("{{\"type\":\"chunk\",\"index\":0,\"bytes\":3,\"sha256\":\"{digest}\",\"totalBytes\":3}}"),
            format!("{{\"type\":\"chunk\",\"index\":0,\"bytes\":3,\"sha256\":\"totalBytes\"}}"),
            format!("{{\"index\":0,\"bytes\":3,\"sha256\":\"{digest}\"}}"),
        ];
        for (index, row) in cases.iter().enumerate() {
            let dataset = fixture(
                &dir.join(format!("case-{index}")),
                &key_array,
                2,
                &[
                    row.clone(),
                    format!(
                        "{{\"type\":\"footer\",\"totalBytes\":3,\"chunks\":1,\"sha256\":\"{digest}\"}}"
                    ),
                ],
                &[1, 2, 3],
            );
            let output = dir.join(format!("output-{index}"));
            assert!(
                LargeData::export(&dataset, &output, &key, 3).is_err(),
                "case {index} must be rejected"
            );
            let rotated = dir.join(format!("rotated-{index}"));
            assert!(
                LargeData::rekey(&dataset, &rotated, &key, &new_key, 3).is_err(),
                "case {index} must not be rotated"
            );
            assert!(!path_exists_no_follow(&output));
            assert!(!path_exists_no_follow(&rotated));
        }
        remove_tree(&dir);
    }

    #[test]
    fn manifest_records_use_the_documented_field_set() {
        let dir = temp_dir("hyperl-record-");
        let key = dir.join("key");
        LargeData::keygen(&key).expect("keygen");
        let source = dir.join("source");
        fs::write(&source, [1u8, 2, 3]).expect("write source");
        let dataset = dir.join("dataset");
        LargeData::import(&source, &dataset, &key, 3).expect("import");
        // The manifest is encrypted, so check the record shape through the writer
        // helpers instead of the wire bytes.
        let row = DataRow {
            index: 0,
            bytes: 3,
            sha256: sha256_hex(&[1, 2, 3]),
            r#type: chunk_type(),
        };
        assert_eq!(
            encode_manifest_row(&row),
            format!(
                "{{\"index\":0,\"bytes\":3,\"sha256\":\"{}\",\"type\":\"chunk\"}}",
                sha256_hex(&[1, 2, 3])
            )
        );
        let footer = DataFooter {
            total_bytes: 3,
            chunks: 1,
            sha256: sha256_hex(&[1, 2, 3]),
            r#type: footer_type(),
        };
        assert_eq!(
            encode_manifest_footer(&footer),
            format!(
                "{{\"totalBytes\":3,\"chunks\":1,\"sha256\":\"{}\",\"type\":\"footer\"}}",
                sha256_hex(&[1, 2, 3])
            )
        );
        remove_tree(&dir);
    }

    #[test]
    fn manifest_file_starts_with_the_hlm2_magic() {
        let dir = temp_dir("hyperl-magic-");
        let key = dir.join("key");
        LargeData::keygen(&key).expect("keygen");
        let source = dir.join("source");
        fs::write(&source, [1u8, 2, 3]).expect("write source");
        let dataset = dir.join("dataset");
        LargeData::import(&source, &dataset, &key, 3).expect("import");
        let manifest = fs::read(dataset.join("manifest.aesgcm")).expect("read manifest");
        assert_eq!(&manifest[..4], b"HLM2");
        remove_tree(&dir);
    }

    #[test]
    fn chunk_files_carry_a_twelve_byte_nonce_and_a_sixteen_byte_tag() {
        let dir = temp_dir("hyperl-layout-");
        let key = dir.join("key");
        LargeData::keygen(&key).expect("keygen");
        let source = dir.join("source");
        let payload = [7u8; 100];
        fs::write(&source, payload).expect("write source");
        let dataset = dir.join("dataset");
        LargeData::import(&source, &dataset, &key, 100).expect("import");
        let chunk = fs::read(dataset.join("chunks/0000/chunk_0.aesgcm")).expect("read chunk");
        assert_eq!(chunk.len(), payload.len() + CHUNK_OVERHEAD);
        let mut file = fs::File::create(dir.join("copy")).expect("create copy");
        file.write_all(&chunk).expect("write copy");
        remove_tree(&dir);
    }
}
