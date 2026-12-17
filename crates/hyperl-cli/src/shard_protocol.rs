// SPDX-License-Identifier: LicenseRef-HyperL-Community-1.0
// Copyright 2026 Sabbir Hassan Imon and respective contributors.

//! Port of `src/main/kotlin/org/hyperl/distributed/ShardProtocol.kt`.
//!
//! Versioned, bounded control metadata and network-order IEEE f32 buffers. No
//! executable input.
//!
//! # Wire format
//!
//! Every frame is:
//!
//! ```text
//! magic (4 bytes, big endian, 0x484c5331) | metadata length (4 bytes, big endian)
//! | metadata (UTF-8 JSON) | body (network-order IEEE f32 values)
//! ```
//!
//! The metadata is produced by the compact JSON configuration
//! `Json { encodeDefaults = true; ignoreUnknownKeys = false }`, so it differs
//! from the pretty-printed `Workspace.json` configuration used elsewhere.
//!
//! # HyperL language types
//!
//! The wire protocol embeds a HyperL program, so this module uses the shared
//! types from `crate::hyperl_types`: [`HyperLProgram`], [`HyperLInstruction`]
//! and [`HyperLTarget`], plus the contract constants from `HyperLContract.kt`.
//! They are re-exported here so callers of this module need only one import.

use crate::hyperl_types::contract;
use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::fmt;
use std::path::Path;

pub use crate::hyperl_types::{HyperLInstruction, HyperLProgram, HyperLTarget};

/// Wire format identifier.
pub const FORMAT: &str = "hyperl-shard/1";

/// Content type used on the wire.
pub const CONTENT_TYPE: &str = "application/vnd.hyperl.shard-v1";

/// Largest whole frame, in bytes.
pub const MAX_FRAME: usize = 8 * 1024 * 1024;

/// Largest metadata block, in bytes.
pub const MAX_METADATA: usize = 96 * 1024;

/// Largest number of workers in one distributed configuration.
pub const MAX_WORKERS: usize = 16;

/// Largest number of shards in one plan.
pub const MAX_SHARDS: usize = 256;

/// Frame magic. `"HLS1"` in ASCII.
pub const FRAME_MAGIC: u32 = 0x484c_5331;

/// Elementwise worker operators. Mirrors `ShardProtocol.operations`.
pub const OPERATIONS: [&str; 3] = ["add", "multiply", "relu"];

/// Maximum number of elements in a single vector.
pub const MAX_VECTOR_ELEMENTS: i32 = contract::MAX_VECTOR_ELEMENTS;

/// Maximum number of retained elements across a program.
pub const MAX_RETAINED_ELEMENTS: i64 = contract::MAX_RETAINED_ELEMENTS;

/// HyperL language format identifier.
pub const LANGUAGE_FORMAT: &str = contract::LANGUAGE_FORMAT;

/// Identifier pattern for program inputs, outputs and instruction names.
pub const IDENTIFIER_PATTERN: &str = contract::IDENTIFIER_PATTERN;

/// A shard request sent to a worker.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct ShardRequest {
    /// Wire format identifier.
    #[serde(default = "shard_format")]
    pub format: String,
    /// Job identity, a canonical UUID.
    #[serde(alias = "job_id")]
    pub job_id: String,
    /// First element index of the shard.
    pub start: i32,
    /// One past the last element index of the shard.
    pub end: i32,
    /// Program to evaluate.
    pub program: HyperLProgram,
    /// Worker instance identity, a canonical UUID.
    #[serde(alias = "worker_instance_id")]
    pub worker_instance_id: String,
    /// Per-request timeout in milliseconds.
    #[serde(default = "default_timeout_ms")]
    #[serde(alias = "timeout_ms")]
    pub timeout_ms: i64,
}

fn shard_format() -> String {
    FORMAT.to_string()
}

fn default_timeout_ms() -> i64 {
    10_000
}

/// A shard response returned by a worker.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct ShardResponse {
    /// Wire format identifier.
    #[serde(default = "shard_format")]
    pub format: String,
    /// Job identity, a canonical UUID.
    #[serde(alias = "job_id")]
    pub job_id: String,
    /// First element index of the shard.
    pub start: i32,
    /// One past the last element index of the shard.
    pub end: i32,
    /// SHA-256 of the request frame this response answers.
    #[serde(alias = "request_sha256")]
    pub request_sha256: String,
    /// Backend that produced the values.
    pub backend: HyperLTarget,
    /// Compute time in milliseconds.
    #[serde(alias = "compute_ms")]
    pub compute_ms: f64,
}

/// One worker endpoint in a distributed configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct WorkerEndpoint {
    /// Worker identity, matching `[A-Za-z][A-Za-z0-9_-]{0,63}`.
    pub id: String,
    /// Worker origin URL.
    pub origin: String,
    /// Absolute path of the worker's bearer token file.
    #[serde(alias = "token_file")]
    pub token_file: String,
}

/// Distributed execution configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct DistributedSettings {
    /// Configuration format identifier.
    #[serde(default = "distributed_format")]
    pub format: String,
    /// Worker endpoints.
    pub workers: Vec<WorkerEndpoint>,
    /// Maximum number of workers used at once.
    #[serde(default = "default_max_parallelism")]
    #[serde(alias = "max_parallelism")]
    pub max_parallelism: i32,
    /// Optional shard size in elements.
    #[serde(default)]
    #[serde(alias = "shard_elements")]
    pub shard_elements: Option<i32>,
    /// Coordinator memory budget in bytes.
    #[serde(default = "default_coordinator_budget")]
    #[serde(alias = "coordinator_budget_bytes")]
    pub coordinator_budget_bytes: i64,
    /// Per-request timeout in milliseconds.
    #[serde(default = "default_request_timeout_ms")]
    #[serde(alias = "request_timeout_ms")]
    pub request_timeout_ms: i64,
    /// Whole-job timeout in milliseconds.
    #[serde(default = "default_job_timeout_ms")]
    #[serde(alias = "job_timeout_ms")]
    pub job_timeout_ms: i64,
}

fn distributed_format() -> String {
    "hyperl-distributed/1".to_string()
}

fn default_max_parallelism() -> i32 {
    4
}

fn default_coordinator_budget() -> i64 {
    128 * 1024 * 1024
}

fn default_request_timeout_ms() -> i64 {
    10_000
}

fn default_job_timeout_ms() -> i64 {
    60_000
}

impl DistributedSettings {
    /// Validate the configuration the way `DistributedSettings.validate` does.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.format == "hyperl-distributed/1"
                && (1..=MAX_WORKERS).contains(&self.workers.len()),
            "Unsupported distributed configuration"
        );
        let mut ids = BTreeSet::new();
        let mut origins = BTreeSet::new();
        for worker in &self.workers {
            ensure!(
                ids.insert(worker.id.as_str()),
                "Duplicate worker identity"
            );
            let uri = parse_origin(&worker.origin)?;
            ensure!(
                origins.insert(uri.to_string().trim_end_matches('/').to_string()),
                "Duplicate worker origin"
            );
        }
        for worker in &self.workers {
            ensure!(
                is_worker_id(&worker.id) && Path::new(&worker.token_file).is_absolute(),
                "Invalid worker endpoint"
            );
            parse_origin(&worker.origin)?;
        }
        ensure!(
            (1..=MAX_WORKERS as i32).contains(&self.max_parallelism)
                && self
                    .shard_elements
                    .map(|value| (1..=MAX_VECTOR_ELEMENTS).contains(&value))
                    .unwrap_or(true),
            "Invalid distributed parallelism or shard size"
        );
        ensure!(
            (4 * 1024 * 1024..=1024 * 1024 * 1024).contains(&self.coordinator_budget_bytes),
            "Invalid coordinator budget"
        );
        ensure!(
            (100..=30_000).contains(&self.request_timeout_ms)
                && (self.request_timeout_ms..=300_000).contains(&self.job_timeout_ms),
            "Invalid distributed timeout"
        );
        Ok(())
    }
}

/// Full-string match of `[A-Za-z][A-Za-z0-9_-]{0,63}`.
fn is_worker_id(id: &str) -> bool {
    let bytes = id.as_bytes();
    if bytes.is_empty() || bytes.len() > 64 {
        return false;
    }
    if !bytes[0].is_ascii_alphabetic() {
        return false;
    }
    bytes[1..]
        .iter()
        .all(|byte| byte.is_ascii_alphanumeric() || *byte == b'_' || *byte == b'-')
}

/// `ShardProtocol` module entry points.
pub struct ShardProtocol;

impl ShardProtocol {
    /// Lowercase hex SHA-256 of the given bytes.
    pub fn digest(bytes: &[u8]) -> String {
        let mut digest = Sha256::new();
        digest.update(bytes);
        hex::encode(digest.finalize())
    }

    /// Validate a canonical UUID string.
    pub fn uuid(value: &str) -> Result<()> {
        ensure!(
            utf16_len(value) == 36 && is_canonical_uuid(value),
            "Invalid job identity"
        );
        Ok(())
    }

    /// Validate a worker origin URL.
    pub fn origin(value: &str) -> Result<Uri> {
        parse_origin(value)
    }

    /// Read a bearer token from a private absolute token file.
    pub fn token(path: &Path) -> Result<String> {
        ensure!(
            path.is_absolute()
                && is_regular_file_no_follow(path)
                && file_size(path).map(|size| (32..=1024).contains(&size)).unwrap_or(false),
            "Private absolute token file required"
        );
        let text = String::from_utf8(crate::read_bounded(path, 1024)?)
            .with_context(|| format!("Cannot read token file {}", path.display()))?;
        let value = trim_whitespace(&text);
        ensure!(
            (32..=512).contains(&utf16_len(value))
                && value.chars().all(|character| {
                    let code = character as u32;
                    (33..=126).contains(&code)
                }),
            "Invalid bearer token"
        );
        Ok(value.to_string())
    }

    /// Estimated bytes needed for one shard of `elements` elements.
    pub fn shard_bytes(program: &HyperLProgram, elements: i32) -> Result<i64> {
        ensure!(
            (1..=MAX_VECTOR_ELEMENTS).contains(&elements),
            "Invalid shard element count"
        );
        // Request/response buffers, decoded arrays, CPU copies/intermediates, GPU staging and verification.
        Ok(512 * 1024 + 4 * elements as i64 * (5 * program.inputs.len() + 3 * program.instructions.len() + 8) as i64)
    }

    /// Largest shard size that fits inside `credit` bytes.
    pub fn max_elements(program: &HyperLProgram, credit: i64) -> i32 {
        let per_element =
            4i64 * (5 * program.inputs.len() + 3 * program.instructions.len() + 8) as i64;
        let retained_per_element = program.inputs.len() + program.instructions.len();
        let by_credit = ((credit - 512 * 1024).max(0) / per_element).min(i32::MAX as i64) as i32;
        let by_retention = if retained_per_element == 0 {
            MAX_VECTOR_ELEMENTS
        } else {
            (MAX_RETAINED_ELEMENTS / retained_per_element as i64).min(MAX_VECTOR_ELEMENTS as i64)
                as i32
        };
        by_credit.min(by_retention).min(MAX_VECTOR_ELEMENTS)
    }

    /// Encode a shard request and its input vectors into one frame.
    pub fn encode_request(
        meta: &ShardRequest,
        inputs: &std::collections::BTreeMap<String, Vec<f32>>,
    ) -> Result<Vec<u8>> {
        validate_request(meta)?;
        let count = (meta.end - meta.start) as usize;
        ensure!(
            inputs.len() == meta.program.inputs.len()
                && meta
                    .program
                    .inputs
                    .iter()
                    .all(|name| inputs.contains_key(name))
                && inputs.values().all(|values| values.len() == count),
            "Shard input shape mismatch"
        );
        let metadata = serde_json::to_string(meta).context("Cannot encode shard request")?;
        let mut body: Vec<u8> = Vec::with_capacity(count * meta.program.inputs.len() * 4);
        for name in sorted_names(meta) {
            let values = inputs
                .get(&name)
                .with_context(|| format!("Missing shard input {name}"))?;
            for value in values {
                ensure!(value.is_finite(), "Non-finite shard input");
                body.extend_from_slice(&value.to_be_bytes());
            }
        }
        frame(&metadata, &body)
    }

    /// Decode a shard request frame.
    pub fn decode_request(bytes: &[u8]) -> Result<(ShardRequest, std::collections::BTreeMap<String, Vec<f32>>)> {
        let (metadata, body) = unframe(bytes)?;
        let meta: ShardRequest =
            serde_json::from_str(&metadata).context("Cannot decode shard request")?;
        validate_request(&meta)?;
        let count = (meta.end - meta.start) as usize;
        ensure!(
            body.len() as i64 == 4 * count as i64 * meta.program.inputs.len() as i64,
            "Shard input length mismatch"
        );
        let mut inputs = std::collections::BTreeMap::new();
        let mut offset = 0;
        for name in sorted_names(&meta) {
            let mut values = Vec::with_capacity(count);
            for _ in 0..count {
                let value = read_f32(&body, &mut offset)?;
                ensure!(value.is_finite(), "Non-finite shard input");
                values.push(value);
            }
            inputs.insert(name, values);
        }
        Ok((meta, inputs))
    }

    /// Encode a shard response and its output values into one frame.
    pub fn encode_response(meta: &ShardResponse, output: &[f32]) -> Result<Vec<u8>> {
        ensure!(
            output.len() == (meta.end - meta.start) as usize
                && output.iter().all(|value| value.is_finite()),
            "Shard output shape mismatch"
        );
        let metadata = serde_json::to_string(meta).context("Cannot encode shard response")?;
        let mut body: Vec<u8> = Vec::with_capacity(output.len() * 4);
        for value in output {
            body.extend_from_slice(&value.to_be_bytes());
        }
        frame(&metadata, &body)
    }

    /// Decode a shard response frame.
    pub fn decode_response(bytes: &[u8]) -> Result<(ShardResponse, Vec<f32>)> {
        let (metadata, body) = unframe(bytes)?;
        let meta: ShardResponse =
            serde_json::from_str(&metadata).context("Cannot decode shard response")?;
        ensure!(
            meta.format == FORMAT
                && meta.end > meta.start
                && meta.start >= 0
                && meta.end <= MAX_VECTOR_ELEMENTS,
            "Invalid shard response"
        );
        ensure!(
            body.len() == 4 * (meta.end - meta.start) as usize,
            "Shard output length mismatch"
        );
        let mut output = Vec::with_capacity((meta.end - meta.start) as usize);
        let mut offset = 0usize;
        for _ in 0..(meta.end - meta.start) {
            let value = read_f32(&body, &mut offset)?;
            ensure!(value.is_finite(), "Non-finite shard output");
            output.push(value);
        }
        Ok((meta, output))
    }

    /// Reject JSON text that is too long, too deeply nested or malformed.
    pub fn check_json(text: &str, bound: usize) -> Result<()> {
        check_json(text, bound)
    }
}

/// Validate a shard request exactly as `ShardProtocol.validate` does.
fn validate_request(meta: &ShardRequest) -> Result<()> {
    ensure!(meta.format == FORMAT, "Invalid shard format");
    ShardProtocol::uuid(&meta.job_id)?;
    ensure!(
        meta.start >= 0 && meta.end > meta.start && meta.end <= MAX_VECTOR_ELEMENTS,
        "Invalid shard range"
    );
    ensure!(
        (100..=30_000).contains(&meta.timeout_ms),
        "Invalid shard timeout"
    );
    ShardProtocol::uuid(&meta.worker_instance_id)?;
    meta.program.validate()?;
    ensure!(
        meta.program
            .instructions
            .iter()
            .all(|step| OPERATIONS.contains(&step.operation.as_str())),
        "Only elementwise worker operators are supported"
    );
    ensure!(
        (meta.program.inputs.len() + meta.program.instructions.len()) as i64
            * (meta.end - meta.start) as i64
            <= MAX_RETAINED_ELEMENTS,
        "Shard retains too many elements"
    );
    Ok(())
}

/// Program input names in sorted order.
fn sorted_names(meta: &ShardRequest) -> Vec<String> {
    let mut names: Vec<String> = meta.program.inputs.iter().cloned().collect();
    names.sort();
    names
}

/// Read one big-endian IEEE f32 value from `body` at `offset`.
fn read_f32(body: &[u8], offset: &mut usize) -> Result<f32> {
    ensure!(
        body.len() >= *offset + 4,
        "Truncated shard data"
    );
    let mut bytes = [0u8; 4];
    bytes.copy_from_slice(&body[*offset..*offset + 4]);
    *offset += 4;
    Ok(f32::from_be_bytes(bytes))
}

/// Build a frame around the metadata JSON and the already-encoded body.
fn frame(metadata: &str, body: &[u8]) -> Result<Vec<u8>> {
    let metadata_bytes = metadata.as_bytes();
    ensure!(
        metadata_bytes.len() <= MAX_METADATA,
        "Shard metadata exceeds the size limit"
    );
    let mut buffer = Vec::with_capacity(8 + metadata_bytes.len() + body.len());
    buffer.extend_from_slice(&FRAME_MAGIC.to_be_bytes());
    buffer.extend_from_slice(&(metadata_bytes.len() as u32).to_be_bytes());
    buffer.extend_from_slice(metadata_bytes);
    buffer.extend_from_slice(body);
    ensure!(buffer.len() <= MAX_FRAME, "Shard frame exceeds the size limit");
    Ok(buffer)
}

/// Split a frame into its metadata JSON and body bytes.
fn unframe(bytes: &[u8]) -> Result<(String, Vec<u8>)> {
    ensure!(
        (8..=MAX_FRAME).contains(&bytes.len()),
        "Invalid shard frame size"
    );
    let mut magic = [0u8; 4];
    magic.copy_from_slice(&bytes[..4]);
    ensure!(
        u32::from_be_bytes(magic) == FRAME_MAGIC,
        "Invalid shard frame magic"
    );
    let mut length = [0u8; 4];
    length.copy_from_slice(&bytes[4..8]);
    let count = u32::from_be_bytes(length) as i64;
    ensure!(
        (1..=MAX_METADATA as i64).contains(&count) && count <= bytes.len() as i64 - 8,
        "Invalid shard metadata length"
    );
    let count = count as usize;
    let metadata = std::str::from_utf8(&bytes[8..8 + count])
        .context("Shard metadata is not valid UTF-8")?
        .to_string();
    check_json(&metadata, MAX_METADATA)?;
    Ok((metadata, bytes[8 + count..].to_vec()))
}

/// Reject JSON text that is too long, too deeply nested or malformed.
///
/// This is a faithful port of `ShardProtocol.checkJson`.
pub fn check_json(text: &str, bound: usize) -> Result<()> {
    ensure!(utf16_len(text) <= bound, "JSON text exceeds the size limit");
    let mut depth: i64 = 0;
    let mut string = false;
    let mut escaped = false;
    for character in text.chars() {
        if string {
            if escaped {
                escaped = false;
            } else if character == '\\' {
                escaped = true;
            } else if character == '"' {
                string = false;
            }
        } else {
            match character {
                '"' => string = true,
                '{' | '[' => {
                    depth += 1;
                    ensure!(depth <= 16, "JSON text is nested too deeply");
                }
                '}' | ']' => {
                    depth -= 1;
                    ensure!(depth >= 0, "JSON text has unbalanced brackets");
                }
                _ => {}
            }
        }
    }
    ensure!(depth == 0 && !string, "JSON text has unbalanced brackets");
    Ok(())
}

/// Kotlin's `String.length`, which counts UTF-16 code units.
fn utf16_len(text: &str) -> usize {
    text.encode_utf16().count()
}

/// Kotlin's `String.trim()`, which removes whitespace from both ends.
fn trim_whitespace(text: &str) -> &str {
    text.trim_matches(char::is_whitespace)
}

/// `true` when the path exists and is a regular file, without following symlinks.
fn is_regular_file_no_follow(path: &Path) -> bool {
    std::fs::symlink_metadata(path)
        .map(|metadata| metadata.is_file())
        .unwrap_or(false)
}

/// Size of a path in bytes, or `None` when it cannot be read.
fn file_size(path: &Path) -> Option<u64> {
    std::fs::symlink_metadata(path)
        .ok()
        .map(|metadata| metadata.len())
}

/// A parsed URI, keeping the original text the way `java.net.URI` does.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Uri {
    text: String,
    scheme: Option<String>,
    host: Option<String>,
    port: i32,
    path: Option<String>,
    raw_user_info: Option<String>,
    raw_query: Option<String>,
    raw_fragment: Option<String>,
}

impl fmt::Display for Uri {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.text)
    }
}

impl Uri {
    /// The scheme, in the case it was written.
    pub fn scheme(&self) -> Option<&str> {
        self.scheme.as_deref()
    }

    /// The host, in the case it is a server-based authority.
    pub fn host(&self) -> Option<&str> {
        self.host.as_deref()
    }

    /// The port, or `-1` when it is not defined.
    pub fn port(&self) -> i32 {
        self.port
    }

    /// The decoded path, or `None` for an opaque URI.
    pub fn path(&self) -> Option<&str> {
        self.path.as_deref()
    }

    /// The raw user information, or `None` when it is absent.
    pub fn raw_user_info(&self) -> Option<&str> {
        self.raw_user_info.as_deref()
    }

    /// The raw query, or `None` when it is absent.
    pub fn raw_query(&self) -> Option<&str> {
        self.raw_query.as_deref()
    }

    /// The raw fragment, or `None` when it is absent.
    pub fn raw_fragment(&self) -> Option<&str> {
        self.raw_fragment.as_deref()
    }
}

/// Validate a worker origin URL exactly as `ShardProtocol.origin` does.
fn parse_origin(value: &str) -> Result<Uri> {
    ensure!(
        (1..=2048).contains(&utf16_len(value)),
        "Invalid worker origin length"
    );
    let uri = parse_uri(value)?;
    ensure!(
        uri.host.is_some()
            && uri.raw_user_info.is_none()
            && uri.raw_query.is_none()
            && uri.raw_fragment.is_none()
            && matches!(uri.path.as_deref(), Some("") | Some("/")),
        "Invalid worker origin"
    );
    let host = uri
        .host
        .as_deref()
        .unwrap_or_default()
        .trim_start_matches('[')
        .trim_end_matches(']');
    ensure!(
        !host.contains('%') && (uri.port == -1 || (1..=65_535).contains(&uri.port)),
        "Invalid worker origin host or port"
    );
    ensure!(
        uri.scheme.as_deref() == Some("https")
            || (uri.scheme.as_deref() == Some("http")
                && (host == "127.0.0.1" || host == "::1")),
        "Remote workers require trusted HTTPS; plaintext is numeric loopback only"
    );
    Ok(uri)
}

/// Parse a URI the way `java.net.URI` does for the fields this crate needs.
///
/// The parser keeps the original text, treats an authority that is not
/// server-based (for example a name containing `_`) as having no host, and
/// decodes the path the way `java.net.URI.getPath` does.
fn parse_uri(value: &str) -> Result<Uri> {
    let mut uri = Uri {
        text: value.to_string(),
        scheme: None,
        host: None,
        port: -1,
        path: None,
        raw_user_info: None,
        raw_query: None,
        raw_fragment: None,
    };
    let colon = value.find(':');
    let scheme = match colon {
        Some(index) => {
            let candidate = &value[..index];
            if candidate.is_empty() || !is_scheme(candidate) {
                None
            } else {
                uri.scheme = Some(candidate.to_string());
                Some(index + 1)
            }
        }
        None => None,
    };
    let rest = match scheme {
        Some(start) => &value[start..],
        None => value,
    };
    // Split off the fragment, then the query, then the path.
    let (rest, raw_fragment) = match rest.find('#') {
        Some(index) => (&rest[..index], Some(rest[index + 1..].to_string())),
        None => (rest, None),
    };
    let (rest, raw_query) = match rest.find('?') {
        Some(index) => (&rest[..index], Some(rest[index + 1..].to_string())),
        None => (rest, None),
    };
    uri.raw_fragment = raw_fragment;
    uri.raw_query = raw_query;
    if !rest.starts_with("//") {
        // Opaque URI: no authority, so no host.
        uri.path = Some(rest.to_string());
        return Ok(uri);
    }
    let after_slashes = &rest[2..];
    let authority_end = after_slashes
        .find(['/', '?', '#'])
        .unwrap_or(after_slashes.len());
    let authority = &after_slashes[..authority_end];
    let remainder = &after_slashes[authority_end..];
    let (raw_path, _) = match remainder.find('#') {
        Some(index) => (&remainder[..index], Some(remainder[index + 1..].to_string())),
        None => (remainder, None),
    };
    let (raw_path, raw_query) = match raw_path.find('?') {
        Some(index) => (&raw_path[..index], Some(raw_path[index + 1..].to_string())),
        None => (raw_path, None),
    };
    if uri.raw_query.is_none() {
        uri.raw_query = raw_query;
    }
    uri.path = Some(percent_decode(raw_path)?);

    // Split the authority into user information and the host and port.
    let (raw_user_info, host_port) = match authority.rfind('@') {
        Some(index) => (Some(authority[..index].to_string()), &authority[index + 1..]),
        None => (None, authority),
    };
    uri.raw_user_info = raw_user_info;
    if host_port.starts_with('[') {
        let close = host_port
            .find(']')
            .with_context(|| "Malformed IPv6 authority")?;
        let address = &host_port[1..close];
        ensure!(is_ipv6_address(address), "Malformed IPv6 authority");
        uri.host = Some(format!("[{address}]"));
        let tail = &host_port[close + 1..];
        if !tail.is_empty() {
            ensure!(tail.starts_with(':'), "Malformed authority");
            let port_text = &tail[1..];
            if !port_text.is_empty() {
                uri.port = parse_port(port_text)?;
            }
        }
    } else {
        let (host, port_text) = match host_port.find(':') {
            Some(index) => (&host_port[..index], Some(&host_port[index + 1..])),
            None => (host_port, None),
        };
        ensure!(!host.is_empty(), "Malformed authority");
        ensure!(!host.contains('%'), "Illegal character in hostname");
        ensure!(
            host.chars()
                .all(|character| character.is_ascii_alphanumeric()
                    || character == '-'
                    || character == '.'
                    || character == '_'),
            "Illegal character in hostname"
        );
        // A registry-based authority has no host, exactly like java.net.URI.
        if !host.contains('_') {
            uri.host = Some(host.to_string());
        }
        if let Some(port_text) = port_text {
            if !port_text.is_empty() {
                uri.port = parse_port(port_text)?;
            }
        }
    }
    Ok(uri)
}

/// Whether the text is a valid URI scheme.
fn is_scheme(text: &str) -> bool {
    let bytes = text.as_bytes();
    if bytes.is_empty() || !bytes[0].is_ascii_alphabetic() {
        return false;
    }
    bytes[1..]
        .iter()
        .all(|byte| byte.is_ascii_alphanumeric() || *byte == b'+' || *byte == b'-' || *byte == b'.')
}

/// Parse a port number, rejecting anything that does not fit a signed int.
fn parse_port(text: &str) -> Result<i32> {
    ensure!(
        !text.is_empty() && text.bytes().all(|byte| byte.is_ascii_digit()),
        "Malformed port number"
    );
    text.parse::<i32>()
        .context("Malformed port number")
        .and_then(|value| {
            ensure!(value >= 0, "Malformed port number");
            Ok(value)
        })
}

/// Whether the text is a valid IPv6 address literal.
fn is_ipv6_address(text: &str) -> bool {
    if text.is_empty() {
        return false;
    }
    let mut groups = 0usize;
    let mut compressed = false;
    let mut current = 0usize;
    let mut digits = 0usize;
    let mut chars = text.chars().peekable();
    while let Some(character) = chars.next() {
        match character {
            ':' => {
                if digits == 0 && current == 0 && chars.peek() == Some(&':') {
                    if compressed {
                        return false;
                    }
                    compressed = true;
                    chars.next();
                    if chars.peek() == Some(&':') {
                        return false;
                    }
                    continue;
                }
                if digits == 0 {
                    return false;
                }
                current += 1;
                groups += 1;
                digits = 0;
                if current > 8 {
                    return false;
                }
            }
            '.' => {
                // IPv4-mapped form.
                return is_ipv4_tail(text);
            }
            character if character.is_ascii_hexdigit() => {
                digits += 1;
                if digits > 4 {
                    return false;
                }
            }
            '%' => {
                // Zone identifier: the rest of the literal is the zone.
                return true;
            }
            _ => return false,
        }
    }
    if digits > 0 {
        groups += 1;
    }
    if compressed {
        groups <= 8
    } else {
        groups == 8
    }
}

/// Whether the tail of an IPv6 literal is a dotted IPv4 address.
fn is_ipv4_tail(text: &str) -> bool {
    let parts: Vec<&str> = text.split('.').collect();
    if parts.len() != 4 {
        return false;
    }
    parts.iter().all(|part| {
        !part.is_empty()
            && part.len() <= 3
            && part.bytes().all(|byte| byte.is_ascii_digit())
            && part.parse::<u32>().map(|value| value <= 255).unwrap_or(false)
    })
}

/// Decode percent escapes the way `java.net.URI.getPath` does.
fn percent_decode(text: &str) -> Result<String> {
    if !text.contains('%') {
        return Ok(text.to_string());
    }
    let bytes = text.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut index = 0usize;
    while index < bytes.len() {
        if bytes[index] == b'%' {
            ensure!(index + 2 < bytes.len(), "Malformed percent escape");
            let high = (bytes[index + 1] as char).to_digit(16);
            let low = (bytes[index + 2] as char).to_digit(16);
            let (high, low) = match (high, low) {
                (Some(high), Some(low)) => (high, low),
                _ => bail!("Malformed percent escape"),
            };
            out.push((high * 16 + low) as u8);
            index += 3;
        } else {
            out.push(bytes[index]);
            index += 1;
        }
    }
    String::from_utf8(out).context("Malformed percent escape")
}

/// Whether the text is the canonical lowercase form of a UUID.
fn is_canonical_uuid(text: &str) -> bool {
    let bytes = text.as_bytes();
    if bytes.len() != 36 {
        return false;
    }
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    fn example_program() -> HyperLProgram {
        HyperLProgram {
            format: LANGUAGE_FORMAT.to_string(),
            inputs: ["x".to_string(), "w".to_string()].into_iter().collect(),
            instructions: vec![
                HyperLInstruction {
                    output: "value".to_string(),
                    operation: "multiply".to_string(),
                    inputs: vec!["x".to_string(), "w".to_string()],
                },
                HyperLInstruction {
                    output: "positive".to_string(),
                    operation: "relu".to_string(),
                    inputs: vec!["value".to_string()],
                },
            ],
            output: "positive".to_string(),
        }
    }

    fn example_request() -> ShardRequest {
        ShardRequest {
            format: FORMAT.to_string(),
            job_id: "6f1c2a54-8b3d-4f1e-9c77-1b2a3c4d5e6f".to_string(),
            start: 0,
            end: 3,
            program: example_program(),
            worker_instance_id: "11111111-2222-3333-4444-555555555555".to_string(),
            timeout_ms: 10_000,
        }
    }

    fn example_inputs() -> BTreeMap<String, Vec<f32>> {
        let mut inputs = BTreeMap::new();
        inputs.insert("x".to_string(), vec![-1.0, 2.0, 3.0]);
        inputs.insert("w".to_string(), vec![2.0, 3.0, 4.0]);
        inputs
    }

    #[test]
    fn digest_is_lowercase_hex_sha256() {
        assert_eq!(
            ShardProtocol::digest(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(ShardProtocol::digest(b"abc").len(), 64);
    }

    #[test]
    fn uuid_accepts_only_the_canonical_form() {
        assert!(ShardProtocol::uuid("6f1c2a54-8b3d-4f1e-9c77-1b2a3c4d5e6f").is_ok());
        assert!(ShardProtocol::uuid("6F1C2A54-8B3D-4F1E-9C77-1B2A3C4D5E6F").is_err());
        assert!(ShardProtocol::uuid("not-a-uuid").is_err());
        let error = ShardProtocol::uuid("not-a-uuid").expect_err("must reject");
        assert!(error.to_string().contains("Invalid job identity"));
    }

    #[test]
    fn origin_accepts_https_and_numeric_loopback_only() {
        assert!(ShardProtocol::origin("https://example.com").is_ok());
        assert!(ShardProtocol::origin("http://127.0.0.1:8091").is_ok());
        assert!(ShardProtocol::origin("http://[::1]:8091").is_ok());
        assert!(ShardProtocol::origin("http://127.0.0.1").is_ok());
        assert!(ShardProtocol::origin("http://localhost:8091").is_err());
        assert!(ShardProtocol::origin("http://192.168.1.2:8091").is_err());
        assert!(ShardProtocol::origin("http://example.com").is_err());
        assert!(ShardProtocol::origin("http://user@127.0.0.1:8091").is_err());
        assert!(ShardProtocol::origin("http://127.0.0.1:8091?x=1").is_err());
        assert!(ShardProtocol::origin("http://127.0.0.1:8091#frag").is_err());
        assert!(ShardProtocol::origin("http://127.0.0.1:8091/path").is_err());
        assert!(ShardProtocol::origin("http://127.0.0.1:0").is_err());
        assert!(ShardProtocol::origin("http://127.0.0.1:99999").is_err());
        assert!(ShardProtocol::origin("http://my_host:8091").is_err());
        let error = ShardProtocol::origin("http://192.168.1.2:8091").expect_err("must reject");
        assert!(
            error
                .to_string()
                .contains("Remote workers require trusted HTTPS; plaintext is numeric loopback only"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn origin_keeps_the_original_text() {
        let uri = ShardProtocol::origin("https://example.com/").expect("origin");
        assert_eq!(uri.to_string(), "https://example.com/");
        assert_eq!(uri.scheme(), Some("https"));
        assert_eq!(uri.host(), Some("example.com"));
        assert_eq!(uri.port(), -1);
    }

    #[test]
    fn token_requires_a_private_absolute_file() {
        let dir = std::env::temp_dir().join(format!(
            "hyperl-shard-token-{}",
            crate::large_data::random_uuid_v4()
        ));
        std::fs::create_dir_all(&dir).expect("create dir");
        let path = dir.join("token");
        std::fs::write(&path, "a".repeat(43)).expect("write token");
        assert!(ShardProtocol::token(&path).is_ok());
        std::fs::write(&path, "a".repeat(10)).expect("write token");
        assert!(ShardProtocol::token(&path).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn request_round_trips_through_the_wire() {
        let meta = example_request();
        let inputs = example_inputs();
        let frame = ShardProtocol::encode_request(&meta, &inputs).expect("encode");
        assert_eq!(&frame[..4], b"HLS1");
        let (decoded, decoded_inputs) = ShardProtocol::decode_request(&frame).expect("decode");
        assert_eq!(decoded, meta);
        assert_eq!(decoded_inputs, inputs);
    }

    #[test]
    fn request_payload_follows_the_sorted_input_names() {
        let meta = example_request();
        let frame = ShardProtocol::encode_request(&meta, &example_inputs()).expect("encode");
        let metadata_length = u32::from_be_bytes([frame[4], frame[5], frame[6], frame[7]]) as usize;
        let body = &frame[8 + metadata_length..];
        // "w" sorts before "x", so the first three floats belong to "w".
        let first = f32::from_be_bytes([body[0], body[1], body[2], body[3]]);
        let second = f32::from_be_bytes([body[4], body[5], body[6], body[7]]);
        assert_eq!(first, 2.0);
        assert_eq!(second, 3.0);
    }

    #[test]
    fn response_round_trips_through_the_wire() {
        let meta = ShardResponse {
            format: FORMAT.to_string(),
            job_id: "6f1c2a54-8b3d-4f1e-9c77-1b2a3c4d5e6f".to_string(),
            start: 0,
            end: 3,
            request_sha256: "0".repeat(64),
            backend: HyperLTarget::CpuReference,
            compute_ms: 1.5,
        };
        let output = vec![1.0f32, -2.0, 3.5];
        let frame = ShardProtocol::encode_response(&meta, &output).expect("encode");
        let (decoded, decoded_output) = ShardProtocol::decode_response(&frame).expect("decode");
        assert_eq!(decoded, meta);
        assert_eq!(decoded_output, output);
    }

    #[test]
    fn a_short_frame_is_rejected() {
        assert!(ShardProtocol::decode_request(&[1, 2, 3]).is_err());
        assert!(ShardProtocol::decode_response(&[1, 2, 3]).is_err());
    }

    #[test]
    fn trailing_shard_data_is_rejected() {
        let meta = example_request();
        let mut frame = ShardProtocol::encode_request(&meta, &example_inputs()).expect("encode");
        frame.push(0);
        assert!(ShardProtocol::decode_request(&frame).is_err());
    }

    #[test]
    fn check_json_enforces_the_size_and_depth_limits() {
        assert!(ShardProtocol::check_json("{}", 96 * 1024).is_ok());
        assert!(ShardProtocol::check_json(&"[".repeat(17), 96 * 1024).is_err());
        let nested = format!("{}0{}", "[".repeat(16), "]".repeat(16));
        assert!(ShardProtocol::check_json(&nested, 96 * 1024).is_ok());
        assert!(ShardProtocol::check_json(&"[".repeat(16), 96 * 1024).is_err());
        assert!(ShardProtocol::check_json("]", 96 * 1024).is_err());
        assert!(ShardProtocol::check_json("\"unterminated", 96 * 1024).is_err());
        assert!(ShardProtocol::check_json("\"escaped\\\" quote\"", 96 * 1024).is_ok());
        assert!(ShardProtocol::check_json("{}", 1).is_err());
    }

    #[test]
    fn shard_bytes_and_max_elements_follow_the_formula() {
        let program = example_program();
        // 512 KiB + 4 * elements * (5 * 2 inputs + 3 * 2 instructions + 8)
        assert_eq!(ShardProtocol::shard_bytes(&program, 3).unwrap(), 524_288 + 4 * 3 * 24);
        let credit = 1024i64 * 1024;
        let expected = ((credit - 512 * 1024) / (4 * 24)).min(MAX_VECTOR_ELEMENTS as i64);
        assert_eq!(ShardProtocol::max_elements(&program, credit), expected as i32);
        assert_eq!(ShardProtocol::max_elements(&program, 0), 0);
    }

    #[test]
    fn request_validation_rejects_bad_metadata() {
        let mut meta = example_request();
        meta.format = "other".to_string();
        assert!(ShardProtocol::encode_request(&meta, &example_inputs()).is_err());

        let mut meta = example_request();
        meta.timeout_ms = 10;
        assert!(ShardProtocol::encode_request(&meta, &example_inputs()).is_err());

        let mut meta = example_request();
        meta.end = 0;
        assert!(ShardProtocol::encode_request(&meta, &example_inputs()).is_err());

        let mut meta = example_request();
        meta.program.instructions[0].operation = "sum".to_string();
        meta.program.instructions[0].inputs.truncate(1);
        let error = ShardProtocol::encode_request(&meta, &example_inputs()).expect_err("must reject");
        assert!(
            error
                .to_string()
                .contains("Only elementwise worker operators are supported"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn request_validation_rejects_unknown_json_fields() {
        let meta = example_request();
        let metadata = serde_json::to_string(&meta).expect("encode");
        let text = metadata.replace("\"jobId\":", "\"unknown\":1,\"jobId\":");
        let mut body = Vec::new();
        body.extend_from_slice(&FRAME_MAGIC.to_be_bytes());
        body.extend_from_slice(&(text.len() as u32).to_be_bytes());
        body.extend_from_slice(text.as_bytes());
        assert!(ShardProtocol::decode_request(&body).is_err());
    }

    #[test]
    fn distributed_settings_validate_the_worker_list() {
        let settings = DistributedSettings {
            format: "hyperl-distributed/1".to_string(),
            workers: vec![WorkerEndpoint {
                id: "a".to_string(),
                origin: "http://127.0.0.1:8091".to_string(),
                token_file: std::env::temp_dir().join("token").to_string_lossy().into_owned(),
            }],
            max_parallelism: 1,
            shard_elements: Some(3),
            coordinator_budget_bytes: 128 * 1024 * 1024,
            request_timeout_ms: 10_000,
            job_timeout_ms: 60_000,
        };
        assert!(settings.validate().is_ok());

        let mut duplicate = settings.clone();
        duplicate.workers.push(duplicate.workers[0].clone());
        assert!(duplicate.validate().is_err());

        let mut relative_token = settings.clone();
        relative_token.workers[0].token_file = "token".to_string();
        assert!(relative_token.validate().is_err());

        let mut bad_origin = settings.clone();
        bad_origin.workers[0].origin = "http://192.168.1.2:8091".to_string();
        assert!(bad_origin.validate().is_err());

        let mut trailing_slash = settings.clone();
        trailing_slash.workers.push(WorkerEndpoint {
            id: "b".to_string(),
            origin: "http://127.0.0.1:8091/".to_string(),
            token_file: std::env::temp_dir().join("token2").to_string_lossy().into_owned(),
        });
        assert!(trailing_slash.validate().is_err());
    }

    #[test]
    fn distributed_settings_json_uses_the_compact_configuration() {
        let settings = DistributedSettings {
            format: "hyperl-distributed/1".to_string(),
            workers: vec![WorkerEndpoint {
                id: "a".to_string(),
                origin: "http://127.0.0.1:8091".to_string(),
                token_file: std::env::temp_dir().join("token").to_string_lossy().into_owned(),
            }],
            max_parallelism: 1,
            shard_elements: None,
            coordinator_budget_bytes: 128 * 1024 * 1024,
            request_timeout_ms: 10_000,
            job_timeout_ms: 60_000,
        };
        let text = serde_json::to_string(&settings).expect("encode");
        assert!(!text.contains('\n'), "the shard JSON configuration is compact");
        // `encodeDefaults = true` writes the null default, matching Kotlin.
        assert!(text.contains("\"shardElements\":null"), "{text}");
        assert!(text.contains("\"maxParallelism\":1"), "{text}");
        assert!(text.contains("\"format\":\"hyperl-distributed/1\""), "{text}");
    }

    #[test]
    fn program_inputs_are_encoded_as_a_json_array() {
        // Kotlin's `Set<String>` serialises to a JSON array. The shared
        // `HyperLProgram` uses a `BTreeSet`, so the array is sorted.
        let text = serde_json::to_string(&example_program()).expect("encode");
        assert!(text.contains("\"inputs\":[\"w\",\"x\"]"), "{text}");
    }

    #[test]
    fn program_validation_mirrors_the_kotlin_rules() {
        assert!(example_program().validate().is_ok());
        let mut broken = example_program();
        broken.format = "hyperl/2".to_string();
        assert!(broken.validate().is_err());
        let mut broken = example_program();
        broken.instructions[0].inputs = vec!["missing".to_string()];
        let error = broken.validate().expect_err("must reject");
        assert!(
            error
                .to_string()
                .contains("Invalid HyperL dependency or duplicate output"),
            "unexpected error: {error}"
        );
        let mut broken = example_program();
        broken.instructions[0].operation = "unknown".to_string();
        assert!(broken.validate().is_err());
    }

    #[test]
    fn hyperl_target_uses_the_kotlin_names() {
        let text = serde_json::to_string(&HyperLTarget::CpuReference).expect("encode");
        assert_eq!(text, "\"CPU_REFERENCE\"");
        let text = serde_json::to_string(&HyperLTarget::NpuStableHlo).expect("encode");
        assert_eq!(text, "\"NPU_STABLEHLO\"");
        let text = serde_json::to_string(&HyperLTarget::OpenclSpirv).expect("encode");
        assert_eq!(text, "\"OPENCL_SPIRV\"");
    }
}
