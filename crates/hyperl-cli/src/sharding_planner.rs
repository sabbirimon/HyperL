//! Port of `org.hyperl.HyperLShardingPlanner.kt`.
//!
//! H0: pure bounded placement/admission. No IO, remote dispatch, reservation
//! or trust enrollment. Only independent f32 elementwise graphs qualify.
//! Ordered sum must never be reassociated. At most 8 workers (255 subsets),
//! 262144 elements and 16 physical memory domains.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashMap};

use serde::{Deserialize, Serialize};

use crate::hyperl_types::{contract, regex_lite::Regex, HyperLProgram, HyperLTarget};

/// `org.hyperl.ShardObjective`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum ShardObjective {
    #[serde(rename = "CAPACITY")]
    Capacity,
    /// The Kotlin default for `ShardingRequest.objective`.
    #[default]
    #[serde(rename = "LATENCY")]
    Latency,
}

/// `org.hyperl.ShardDecision`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ShardDecision {
    #[serde(rename = "SHARDED_CANDIDATE")]
    ShardedCandidate,
    #[serde(rename = "SINGLE_DEVICE_PREFERRED")]
    SingleDevicePreferred,
    #[serde(rename = "NO_ADMISSIBLE_PLAN")]
    NoAdmissiblePlan,
    #[serde(rename = "INSUFFICIENT_EVIDENCE")]
    InsufficientEvidence,
}

/// Observed free bytes before the listed reservations. Aliases of physical UMA
/// must use one ID.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct ShardMemoryDomain {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[serde(alias = "available_bytes")]
    pub available_bytes: Option<i64>,
    #[serde(default)]
    #[serde(alias = "reserved_bytes")]
    pub reserved_bytes: i64,
    #[serde(alias = "observed_at_ms")]
    pub observed_at_ms: i64,
}

/// A trusted caller supplies observations. These fields are not identity or
/// enrollment proof.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct ShardWorkerObservation {
    #[serde(alias = "device_id")]
    pub device_id: String,
    #[serde(alias = "memory_domain_id")]
    pub memory_domain_id: String,
    pub target: HyperLTarget,
    #[serde(alias = "runtime_revision")]
    pub runtime_revision: String,
    #[serde(alias = "numerical_contract")]
    pub numerical_contract: String,
    #[serde(alias = "supported_operations")]
    pub supported_operations: BTreeSet<String>,
    #[serde(alias = "program_sha256")]
    pub program_sha256: String,
    #[serde(alias = "benchmark_elements")]
    pub benchmark_elements: i32,
    #[serde(alias = "measured_elements_per_second")]
    pub measured_elements_per_second: f64,
    #[serde(alias = "copy_bytes_per_second")]
    pub copy_bytes_per_second: f64,
    #[serde(alias = "queue_ms")]
    pub queue_ms: f64,
    #[serde(alias = "overhead_bytes")]
    pub overhead_bytes: i64,
    #[serde(alias = "observed_at_ms")]
    pub observed_at_ms: i64,
    #[serde(default)]
    pub qualified: bool,
    #[serde(default)]
    #[serde(alias = "owner_enabled")]
    pub owner_enabled: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct ShardLink {
    pub from: String,
    pub to: String,
    #[serde(alias = "goodput_bytes_per_second")]
    pub goodput_bytes_per_second: f64,
    #[serde(alias = "round_trip_ms")]
    pub round_trip_ms: f64,
    #[serde(alias = "sample_bytes")]
    pub sample_bytes: i64,
    #[serde(alias = "observed_at_ms")]
    pub observed_at_ms: i64,
    #[serde(default)]
    pub authenticated: bool,
}

/// Aggregate measured source ingress/egress ceilings account for shared network
/// contention.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct ShardSource {
    #[serde(alias = "device_id")]
    pub device_id: String,
    #[serde(alias = "memory_domain_id")]
    pub memory_domain_id: String,
    #[serde(alias = "copy_bytes_per_second")]
    pub copy_bytes_per_second: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[serde(alias = "egress_bytes_per_second")]
    pub egress_bytes_per_second: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[serde(alias = "ingress_bytes_per_second")]
    pub ingress_bytes_per_second: Option<f64>,
    #[serde(alias = "observed_at_ms")]
    pub observed_at_ms: i64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct ShardingRequest {
    #[serde(default = "default_format")]
    pub format: String,
    pub program: HyperLProgram,
    pub elements: i32,
    pub source: ShardSource,
    pub workers: Vec<ShardWorkerObservation>,
    #[serde(alias = "memory_domains")]
    pub memory_domains: Vec<ShardMemoryDomain>,
    pub links: Vec<ShardLink>,
    #[serde(default)]
    pub objective: ShardObjective,
    #[serde(default = "default_max_workers")]
    #[serde(alias = "max_workers")]
    pub max_workers: i32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[serde(alias = "deadline_ms")]
    pub deadline_ms: Option<f64>,
}

fn default_format() -> String {
    "hyperl-sharding/1".to_string()
}

fn default_max_workers() -> i32 {
    8
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct ShardRange {
    #[serde(alias = "device_id")]
    pub device_id: String,
    #[serde(alias = "memory_domain_id")]
    pub memory_domain_id: String,
    #[serde(alias = "start_inclusive")]
    pub start_inclusive: i32,
    #[serde(alias = "end_exclusive")]
    pub end_exclusive: i32,
    #[serde(alias = "estimated_working_bytes")]
    pub estimated_working_bytes: i64,
    #[serde(alias = "estimated_branch_ms")]
    pub estimated_branch_ms: f64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct ShardDomainUse {
    pub id: String,
    #[serde(alias = "required_bytes")]
    pub required_bytes: i64,
    #[serde(alias = "available_after_reservations")]
    pub available_after_reservations: i64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct ShardingPlan {
    pub format: String,
    #[serde(alias = "program_sha256")]
    pub program_sha256: String,
    pub decision: ShardDecision,
    #[serde(alias = "candidate_shards")]
    pub candidate_shards: Vec<ShardRange>,
    pub memory: Vec<ShardDomainUse>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[serde(alias = "estimated_sharded_ms")]
    pub estimated_sharded_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[serde(alias = "estimated_single_device_ms")]
    pub estimated_single_device_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[serde(alias = "single_device_id")]
    pub single_device_id: Option<String>,
    #[serde(alias = "capacity_required")]
    pub capacity_required: bool,
    #[serde(alias = "excluded_workers")]
    pub excluded_workers: BTreeMap<String, String>,
    pub reason: String,
    // Required wire fields: serializers must not omit these crucial boundaries
    // as defaults.
    #[serde(alias = "execution_activated")]
    pub execution_activated: bool,
    #[serde(alias = "reservation_guaranteed")]
    pub reservation_guaranteed: bool,
    #[serde(alias = "timings_are_estimates")]
    pub timings_are_estimates: bool,
}

/// `org.hyperl.HyperLShardingPlanner`.
pub struct HyperLShardingPlanner;

impl HyperLShardingPlanner {
    /// `HyperLShardingPlanner.NUMERICAL_CONTRACT`.
    pub const NUMERICAL_CONTRACT: &'static str = "hyperl-f32-strict/1";
    /// `HyperLShardingPlanner.MAX_AGE_MS`.
    pub const MAX_AGE_MS: i64 = 30_000;

    /// Identifier pattern used for device, memory domain and link names.
    pub const ID_PATTERN: &'static str = "[A-Za-z0-9][A-Za-z0-9_.:-]{0,95}";
    /// Lowercase hex SHA-256 pattern.
    pub const HASH_PATTERN: &'static str = "[a-f0-9]{64}";

    /// Canonical, length-prefixed graph identity, independent of Set insertion
    /// order.
    pub fn program_sha256(program: &HyperLProgram) -> anyhow::Result<String> {
        use sha2::{Digest, Sha256};

        program.validate()?;

        let mut bytes: Vec<u8> = Vec::new();
        write_utf(&mut bytes, "hyperl-program-digest/1")?;
        write_utf(&mut bytes, &program.format)?;
        write_int(&mut bytes, program.inputs.len() as i32);
        let mut sorted_inputs: Vec<&String> = program.inputs.iter().collect();
        sorted_inputs.sort();
        for name in sorted_inputs {
            write_utf(&mut bytes, name)?;
        }
        write_int(&mut bytes, program.instructions.len() as i32);
        for step in &program.instructions {
            write_utf(&mut bytes, &step.output)?;
            write_utf(&mut bytes, &step.operation)?;
            write_int(&mut bytes, step.inputs.len() as i32);
            for input in &step.inputs {
                write_utf(&mut bytes, input)?;
            }
        }
        write_utf(&mut bytes, &program.output)?;

        Ok(hex::encode(Sha256::digest(&bytes)))
    }

    /// Port of `HyperLShardingPlanner.plan`.
    pub fn plan(request: &ShardingRequest, now_ms: i64) -> anyhow::Result<ShardingPlan> {
        use anyhow::ensure;

        request.program.validate()?;

        ensure!(
            request.format == "hyperl-sharding/1",
            "Unsupported sharding contract"
        );

        let operations: BTreeSet<&str> = ["add", "multiply", "relu"].into_iter().collect();
        ensure!(
            request
                .program
                .instructions
                .iter()
                .all(|step| operations.contains(step.operation.as_str())),
            "Only independent add/multiply/relu graphs can be sharded; ordered sum is not reassociated"
        );

        ensure!(
            now_ms > 0
                && (2..=contract::MAX_VECTOR_ELEMENTS).contains(&request.elements)
                && (2..=8).contains(&request.max_workers),
            "Failed requirement."
        );
        ensure!(
            (1..=8).contains(&request.workers.len())
                && (1..=16).contains(&request.memory_domains.len())
                && request.links.len() <= 64,
            "Failed requirement."
        );
        ensure!(
            request.deadline_ms.map_or(true, positive),
            "Failed requirement."
        );
        ensure!(
            distinct(request.workers.iter().map(|worker| &worker.device_id))
                == request.workers.len(),
            "Duplicate device identity"
        );
        ensure!(
            distinct(request.memory_domains.iter().map(|domain| &domain.id))
                == request.memory_domains.len(),
            "Duplicate physical memory domain"
        );
        ensure!(
            distinct_links(request.links.iter()) == request.links.len(),
            "Duplicate directed link"
        );

        let id_pattern = Regex::new(Self::ID_PATTERN)?;
        let hash_pattern = Regex::new(Self::HASH_PATTERN)?;

        let source = &request.source;
        ensure!(
            id_pattern.is_match_full(&source.device_id)
                && id_pattern.is_match_full(&source.memory_domain_id),
            "Failed requirement."
        );

        for domain in &request.memory_domains {
            ensure!(
                id_pattern.is_match_full(&domain.id)
                    && domain.reserved_bytes >= 0
                    && domain.available_bytes.map_or(true, |value| value >= 0),
                "Failed requirement."
            );
        }

        for worker in &request.workers {
            ensure!(
                id_pattern.is_match_full(&worker.device_id)
                    && id_pattern.is_match_full(&worker.memory_domain_id),
                "Failed requirement."
            );
            ensure!(
                (1..=128).contains(&worker.runtime_revision.chars().count())
                    && (1..=128).contains(&worker.numerical_contract.chars().count()),
                "Failed requirement."
            );
            ensure!(
                hash_pattern.is_match_full(&worker.program_sha256)
                    && worker.supported_operations.len() <= 64
                    && worker
                        .supported_operations
                        .iter()
                        .all(|op| (1..=32).contains(&op.chars().count())),
                "Failed requirement."
            );
            ensure!(worker.overhead_bytes >= 0, "Failed requirement.");
        }

        for link in &request.links {
            ensure!(
                id_pattern.is_match_full(&link.from)
                    && id_pattern.is_match_full(&link.to)
                    && link.from != link.to,
                "Failed requirement."
            );
        }

        let digest = Self::program_sha256(&request.program)?;

        let mut excluded: BTreeMap<String, String> = BTreeMap::new();

        let build_result = |decision: ShardDecision,
                            reason: &str,
                            candidate: Option<&Candidate>,
                            single: Option<&Candidate>,
                            excluded: &BTreeMap<String, String>|
         -> ShardingPlan {
            ShardingPlan {
                format: "hyperl-sharding-plan/1".to_string(),
                program_sha256: digest.clone(),
                decision,
                candidate_shards: candidate
                    .map(|c| c.ranges.clone())
                    .unwrap_or_default(),
                memory: candidate.map(|c| c.memory.clone()).unwrap_or_default(),
                estimated_sharded_ms: candidate.map(|c| c.time_ms),
                estimated_single_device_ms: single.map(|c| c.time_ms),
                single_device_id: single
                    .and_then(|c| c.ranges.first())
                    .map(|range| range.device_id.clone()),
                capacity_required: candidate.is_some() && single.is_none(),
                excluded_workers: excluded.clone(),
                reason: reason.to_string(),
                execution_activated: false,
                reservation_guaranteed: false,
                timings_are_estimates: true,
            }
        };

        // Available bytes per memory domain after the listed reservations.
        let mut available: HashMap<String, i64> = HashMap::new();
        for domain in &request.memory_domains {
            if let Some(bytes) = domain.available_bytes {
                if fresh(domain.observed_at_ms, now_ms) && bytes >= domain.reserved_bytes {
                    available.insert(domain.id.clone(), bytes - domain.reserved_bytes);
                }
            }
        }

        if !fresh(source.observed_at_ms, now_ms)
            || !positive(source.copy_bytes_per_second)
            || !available.contains_key(&source.memory_domain_id)
        {
            return Ok(build_result(
                ShardDecision::InsufficientEvidence,
                "Source memory/copy observations are unknown, stale or invalid",
                None,
                None,
                &excluded,
            ));
        }

        let input_count = request.program.inputs.len();
        // Full input + assembled output resident at source. All worker arrays
        // and bounded transfer buffers are counted separately, including when a
        // worker shares source UMA.
        let source_bytes = (input_count as i64 + 1)
            .checked_mul(4)
            .and_then(|value| value.checked_mul(request.elements as i64))
            .and_then(|value| value.checked_add(65_536))
            .ok_or_else(|| anyhow::anyhow!("long overflow"))?;
        let bytes_per_element = (3i64 * input_count as i64
            + request.program.instructions.len() as i64
            + 2)
            * 4;
        let fixed_arrays = 65_536i64
            + 32i64 * (input_count as i64 * 2 + request.program.instructions.len() as i64 + 1);
        let retained_limit =
            (contract::MAX_RETAINED_ELEMENTS / (input_count as i64 + request.program.instructions.len() as i64))
                as i32;

        let mut link_map: HashMap<(String, String), &ShardLink> = HashMap::new();
        for link in &request.links {
            link_map.insert((link.from.clone(), link.to.clone()), link);
        }

        let mut workers = request.workers.iter().collect::<Vec<_>>();
        workers.sort_by(|a, b| a.device_id.cmp(&b.device_id));

        let mut nodes: Vec<Node> = Vec::new();
        for worker in workers {
            let outbound = link_map.get(&(source.device_id.clone(), worker.device_id.clone()));
            let inbound = link_map.get(&(worker.device_id.clone(), source.device_id.clone()));
            let remote = worker.device_id != source.device_id;

            let reason: Option<&str> = if !worker.owner_enabled {
                Some("Owner permission disabled")
            } else if !worker.qualified {
                Some("Backend unqualified")
            } else if !fresh(worker.observed_at_ms, now_ms) {
                Some("Worker observation stale or from the future")
            } else if worker.program_sha256 != digest
                || worker.benchmark_elements != request.elements
            {
                Some("Benchmark workload mismatch")
            } else if worker.numerical_contract != Self::NUMERICAL_CONTRACT
                || !request.program.instructions.iter().all(|step| {
                    worker.supported_operations.contains(&step.operation)
                })
            {
                Some("Incompatible operator or numerical contract")
            } else if !positive(worker.measured_elements_per_second)
                || !positive(worker.copy_bytes_per_second)
                || !nonnegative(worker.queue_ms)
            {
                Some("Invalid measured compute/copy/queue rate")
            } else if !available.contains_key(&worker.memory_domain_id) {
                Some("Unknown or stale physical memory budget")
            } else if worker.overhead_bytes > i64::MAX - fixed_arrays {
                Some("Working memory arithmetic overflow")
            } else if remote && (!valid_link(outbound, now_ms) || !valid_link(inbound, now_ms)) {
                Some("Missing fresh authenticated bidirectional link evidence")
            } else if remote
                && (!source
                    .egress_bytes_per_second
                    .map_or(false, positive)
                    || !source
                        .ingress_bytes_per_second
                        .map_or(false, positive))
            {
                Some("Missing measured shared source network ceilings")
            } else {
                None
            };

            if let Some(reason) = reason {
                excluded.insert(worker.device_id.clone(), reason.to_string());
                continue;
            }

            let base = worker.queue_ms
                + if remote {
                    outbound.map(|link| link.round_trip_ms).unwrap_or(0.0)
                        + inbound.map(|link| link.round_trip_ms).unwrap_or(0.0)
                } else {
                    0.0
                };
            let per_element = 1000.0 / worker.measured_elements_per_second
                + bytes_per_element as f64 * 1000.0 / worker.copy_bytes_per_second
                + if remote {
                    (input_count as f64 * 4.0
                        / outbound.map(|link| link.goodput_bytes_per_second).unwrap_or(f64::NAN)
                        + 4.0 / inbound.map(|link| link.goodput_bytes_per_second).unwrap_or(f64::NAN))
                        * 1000.0
                } else {
                    0.0
                };

            if !base.is_finite() || !positive(per_element) {
                excluded.insert(
                    worker.device_id.clone(),
                    "Timing arithmetic overflow".to_string(),
                );
                continue;
            }

            let fixed_bytes = fixed_arrays
                .checked_add(worker.overhead_bytes)
                .ok_or_else(|| anyhow::anyhow!("long overflow"))?;
            nodes.push(Node {
                worker: worker.clone(),
                base_ms: base,
                ms_per_element: per_element,
                fixed_bytes,
                remote,
            });
        }

        if nodes.is_empty() {
            return Ok(build_result(
                ShardDecision::InsufficientEvidence,
                "No eligible measured workers",
                None,
                None,
                &excluded,
            ));
        }

        let mut candidates: Vec<Candidate> = Vec::new();
        for mask in 1u32..(1u32 << nodes.len()) {
            let selected: Vec<Node> = nodes
                .iter()
                .enumerate()
                .filter(|(index, _)| mask & (1u32 << index) != 0)
                .map(|(_, node)| node.clone())
                .collect();
            if selected.len() > request.max_workers as usize
                || selected.len() > request.elements as usize
            {
                continue;
            }
            if let Some(candidate) = candidate(
                &selected,
                request,
                &available,
                source_bytes,
                bytes_per_element,
                retained_limit,
            )? {
                candidates.push(candidate);
            }
        }

        let single = min_candidate(
            candidates
                .iter()
                .filter(|c| c.ranges.len() == 1)
                .collect(),
        );
        let sharded = min_candidate(
            candidates
                .iter()
                .filter(|c| {
                    c.ranges.len() >= 2
                        && request
                            .deadline_ms
                            .map_or(true, |deadline| c.time_ms <= deadline)
                })
                .collect(),
        );

        let Some(sharded) = sharded else {
            let decision = if single.is_some()
                && request.deadline_ms.map_or(true, |deadline| {
                    single.expect("checked above").time_ms <= deadline
                })
            {
                ShardDecision::SingleDevicePreferred
            } else {
                ShardDecision::NoAdmissiblePlan
            };
            return Ok(build_result(
                decision,
                "No evaluated multi-device candidate fits the measured memory, deadline and format limits",
                None,
                single,
                &excluded,
            ));
        };

        if request.objective == ShardObjective::Latency
            && single.is_some()
            && single.expect("checked above").time_ms <= sharded.time_ms
        {
            return Ok(build_result(
                ShardDecision::SingleDevicePreferred,
                "Transfer-inclusive estimate favors one device",
                Some(&sharded),
                single,
                &excluded,
            ));
        }

        let reason = if single.is_none() {
            "Sharding fits; no single worker fits these bounds. Dispatch and reservation still required"
        } else {
            "Sharding candidate fits measured evidence; estimated benefit must be tested on actual hosts"
        };

        Ok(build_result(
            ShardDecision::ShardedCandidate,
            reason,
            Some(&sharded),
            single,
            &excluded,
        ))
    }
}

/// Internal per-worker timing record.
#[derive(Debug, Clone)]
struct Node {
    worker: ShardWorkerObservation,
    base_ms: f64,
    ms_per_element: f64,
    fixed_bytes: i64,
    remote: bool,
}

/// Internal candidate placement.
#[derive(Debug, Clone)]
struct Candidate {
    ranges: Vec<ShardRange>,
    memory: Vec<ShardDomainUse>,
    time_ms: f64,
}

/// Port of the private `candidate` helper.
fn candidate(
    nodes: &[Node],
    request: &ShardingRequest,
    available: &HashMap<String, i64>,
    source_bytes: i64,
    bytes_per_element: i64,
    retained_limit: i32,
) -> anyhow::Result<Option<Candidate>> {
    // Insertion-ordered fixed byte usage per memory domain.
    let mut fixed: Vec<(String, i64)> = vec![(request.source.memory_domain_id.clone(), source_bytes)];
    for node in nodes {
        let domain = node.worker.memory_domain_id.clone();
        let previous = fixed
            .iter()
            .find(|(name, _)| *name == domain)
            .map(|(_, bytes)| *bytes)
            .unwrap_or(0);
        if node.fixed_bytes > i64::MAX - previous {
            return Ok(None);
        }
        match fixed.iter_mut().find(|(name, _)| *name == domain) {
            Some(entry) => entry.1 = previous + node.fixed_bytes,
            None => fixed.push((domain, previous + node.fixed_bytes)),
        }
    }

    for (domain, bytes) in &fixed {
        let Some(limit) = available.get(domain) else {
            return Err(anyhow::anyhow!("Missing memory domain {domain}"));
        };
        if *bytes > *limit {
            return Ok(None);
        }
    }

    // Group node indices by memory domain, preserving first-appearance order.
    let mut groups: Vec<(String, Vec<usize>)> = Vec::new();
    for (index, node) in nodes.iter().enumerate() {
        match groups
            .iter_mut()
            .find(|(name, _)| *name == node.worker.memory_domain_id)
        {
            Some((_, members)) => members.push(index),
            None => groups.push((node.worker.memory_domain_id.clone(), vec![index])),
        }
    }

    let mut capacity: Vec<(String, i32)> = Vec::with_capacity(groups.len());
    for (domain, _) in &groups {
        let available_bytes = *available
            .get(domain)
            .ok_or_else(|| anyhow::anyhow!("Missing memory domain {domain}"))?;
        let fixed_bytes = fixed
            .iter()
            .find(|(name, _)| name == domain)
            .map(|(_, bytes)| *bytes)
            .ok_or_else(|| anyhow::anyhow!("Missing memory domain {domain}"))?;
        let raw = (available_bytes - fixed_bytes) / bytes_per_element;
        let capped = raw.min(request.elements as i64);
        capacity.push((domain.clone(), capped as i32));
    }

    for ((_, members), (_, cap)) in groups.iter().zip(capacity.iter()) {
        if *cap < members.len() as i32 {
            return Ok(None);
        }
    }

    let limits_of = |time: f64| -> Vec<i32> {
        nodes
            .iter()
            .map(|node| {
                let raw = ((time - node.base_ms) / node.ms_per_element)
                    .coerce_in(0.0, request.elements as f64);
                let truncated = raw as i32;
                truncated.min(retained_limit)
            })
            .collect()
    };

    let fits = |limits: &[i32]| -> bool {
        if !limits.iter().all(|value| *value >= 1) {
            return false;
        }
        let total: i64 = groups
            .iter()
            .zip(capacity.iter())
            .map(|((_, members), (_, cap))| {
                let member_sum: i64 = members
                    .iter()
                    .map(|index| limits[*index] as i64)
                    .sum::<i64>();
                (*cap as i64).min(member_sum)
            })
            .sum();
        total >= request.elements as i64
    };

    let max_branch = nodes
        .iter()
        .map(|node| node.base_ms + node.ms_per_element * request.elements as f64)
        .fold(f64::NEG_INFINITY, f64::max);
    let mut high = next_up(max_branch);
    if !high.is_finite() || !fits(&limits_of(high)) {
        return Ok(None);
    }
    let mut low = 0.0f64;
    for _ in 0..80 {
        let midpoint = low + (high - low) / 2.0;
        if fits(&limits_of(midpoint)) {
            high = midpoint;
        } else {
            low = midpoint;
        }
    }
    let limits = limits_of(high);
    if !fits(&limits) {
        return Ok(None);
    }

    let mut counts: Vec<i32> = vec![1; nodes.len()];
    let mut left_in_domain: Vec<(String, i32)> = groups
        .iter()
        .zip(capacity.iter())
        .map(|((domain, members), (_, cap))| (domain.clone(), *cap - members.len() as i32))
        .collect();
    let mut remaining = request.elements - nodes.len() as i32;

    let mut order: Vec<usize> = (0..nodes.len()).collect();
    order.sort_by(|a, b| {
        java_double_cmp(nodes[*a].ms_per_element, nodes[*b].ms_per_element)
            .then_with(|| nodes[*a].worker.device_id.cmp(&nodes[*b].worker.device_id))
    });

    for index in order {
        let domain = nodes[index].worker.memory_domain_id.clone();
        let slot = left_in_domain
            .iter_mut()
            .find(|(name, _)| *name == domain)
            .map(|(_, value)| value)
            .ok_or_else(|| anyhow::anyhow!("Missing memory domain {domain}"))?;
        let add = remaining.min(limits[index] - 1).min(*slot);
        counts[index] += add;
        remaining -= add;
        *slot -= add;
    }

    if remaining != 0 {
        return Ok(None);
    }

    let mut start = 0i32;
    let mut ranges: Vec<ShardRange> = Vec::with_capacity(nodes.len());
    for (index, node) in nodes.iter().enumerate() {
        let end = start + counts[index];
        let working_bytes = node
            .fixed_bytes
            .checked_add(
                bytes_per_element
                    .checked_mul(counts[index] as i64)
                    .ok_or_else(|| anyhow::anyhow!("long overflow"))?,
            )
            .ok_or_else(|| anyhow::anyhow!("long overflow"))?;
        ranges.push(ShardRange {
            device_id: node.worker.device_id.clone(),
            memory_domain_id: node.worker.memory_domain_id.clone(),
            start_inclusive: start,
            end_exclusive: end,
            estimated_working_bytes: working_bytes,
            estimated_branch_ms: node.base_ms + counts[index] as f64 * node.ms_per_element,
        });
        start = end;
    }

    let mut memory: Vec<ShardDomainUse> = Vec::with_capacity(fixed.len());
    for (domain, bytes) in &fixed {
        let elements: i64 = groups
            .iter()
            .find(|(name, _)| name == domain)
            .map(|(_, members)| {
                members
                    .iter()
                    .map(|index| counts[*index] as i64)
                    .sum::<i64>()
            })
            .unwrap_or(0);
        let required = bytes
            .checked_add(
                bytes_per_element
                    .checked_mul(elements)
                    .ok_or_else(|| anyhow::anyhow!("long overflow"))?,
            )
            .ok_or_else(|| anyhow::anyhow!("long overflow"))?;
        let available_after = *available
            .get(domain)
            .ok_or_else(|| anyhow::anyhow!("Missing memory domain {domain}"))?;
        memory.push(ShardDomainUse {
            id: domain.clone(),
            required_bytes: required,
            available_after_reservations: available_after,
        });
    }
    memory.sort_by(|a, b| a.id.cmp(&b.id));

    let remote_elements: i64 = nodes
        .iter()
        .enumerate()
        .filter(|(_, node)| node.remote)
        .map(|(index, _)| counts[index] as i64)
        .sum();

    // Conservative shared-bottleneck surcharge, on top of each branch's
    // directed link cost. No overlap or shared-NIC speedup is presumed
    // without a future executor measurement.
    let shared_network_ms = if remote_elements == 0 {
        0.0
    } else {
        let egress = request
            .source
            .egress_bytes_per_second
            .ok_or_else(|| anyhow::anyhow!("Missing source egress ceiling"))?;
        let ingress = request
            .source
            .ingress_bytes_per_second
            .ok_or_else(|| anyhow::anyhow!("Missing source ingress ceiling"))?;
        remote_elements as f64 * 4.0 * 1000.0
            * (request.program.inputs.len() as f64 / egress + 1.0 / ingress)
    };
    let source_copy_ms = request.elements as f64
        * (request.program.inputs.len() as f64 + 1.0)
        * 4.0
        * 1000.0
        / request.source.copy_bytes_per_second;
    let time = ranges
        .iter()
        .map(|range| range.estimated_branch_ms)
        .fold(f64::NEG_INFINITY, f64::max)
        + shared_network_ms
        + source_copy_ms;
    if !time.is_finite() {
        return Ok(None);
    }

    Ok(Some(Candidate {
        ranges,
        memory,
        time_ms: time,
    }))
}

/// `java.util.Collections.min` style reduction that keeps the first minimum.
fn min_candidate(candidates: Vec<&Candidate>) -> Option<&Candidate> {
    let mut iter = candidates.into_iter();
    let mut best = iter.next()?;
    for candidate in iter {
        if compare_candidates(candidate, best) == Ordering::Less {
            best = candidate;
        }
    }
    Some(best)
}

/// `compareBy { timeMs }.thenBy { ranges.size }.thenBy { device ids }`.
fn compare_candidates(a: &Candidate, b: &Candidate) -> Ordering {
    java_double_cmp(a.time_ms, b.time_ms)
        .then_with(|| a.ranges.len().cmp(&b.ranges.len()))
        .then_with(|| {
            let left: Vec<&str> = a.ranges.iter().map(|range| range.device_id.as_str()).collect();
            let right: Vec<&str> = b.ranges.iter().map(|range| range.device_id.as_str()).collect();
            left.join(",").cmp(&right.join(","))
        })
}

/// `java.lang.Double.compare` semantics.
fn java_double_cmp(a: f64, b: f64) -> Ordering {
    if a.is_nan() || b.is_nan() {
        return match (a.is_nan(), b.is_nan()) {
            (true, true) => Ordering::Equal,
            (true, false) => Ordering::Greater,
            (false, true) => Ordering::Less,
            (false, false) => unreachable!(),
        };
    }
    if a == b {
        let sa = u8::from(!a.is_sign_negative());
        let sb = u8::from(!b.is_sign_negative());
        return sa.cmp(&sb);
    }
    a.partial_cmp(&b).unwrap_or(Ordering::Equal)
}

/// `kotlin.Double.coerceIn(minimum, maximum)`.
trait CoerceIn {
    fn coerce_in(self, minimum: f64, maximum: f64) -> f64;
}

impl CoerceIn for f64 {
    fn coerce_in(self, minimum: f64, maximum: f64) -> f64 {
        if self < minimum {
            minimum
        } else if self > maximum {
            maximum
        } else {
            self
        }
    }
}

/// `java.lang.Math.nextUp`.
fn next_up(value: f64) -> f64 {
    if value.is_nan() || value == f64::INFINITY {
        return value;
    }
    if value == 0.0 {
        // Covers both +0.0 and -0.0.
        return f64::from_bits(1);
    }
    let bits = value.to_bits();
    let next = if value > 0.0 { bits + 1 } else { bits - 1 };
    f64::from_bits(next)
}

fn positive(value: f64) -> bool {
    value.is_finite() && value > 0.0
}

fn nonnegative(value: f64) -> bool {
    value.is_finite() && value >= 0.0
}

fn fresh(time: i64, now: i64) -> bool {
    time > 0 && time <= now && now - time <= HyperLShardingPlanner::MAX_AGE_MS
}

fn valid_link(link: Option<&&ShardLink>, now: i64) -> bool {
    match link {
        None => false,
        Some(link) => {
            link.authenticated
                && fresh(link.observed_at_ms, now)
                && positive(link.goodput_bytes_per_second)
                && nonnegative(link.round_trip_ms)
                && link.sample_bytes > 0
        }
    }
}

/// Kotlin `List.distinct().size` over borrowed items.
fn distinct<'a, T: std::hash::Hash + Eq + 'a>(items: impl Iterator<Item = &'a T>) -> usize {
    let mut seen = std::collections::HashSet::with_capacity(8);
    for item in items {
        seen.insert(item);
    }
    seen.len()
}

/// Kotlin `links.map { it.from to it.to }.distinct().size`.
fn distinct_links<'a>(links: impl Iterator<Item = &'a ShardLink>) -> usize {
    let mut seen = std::collections::HashSet::with_capacity(8);
    for link in links {
        seen.insert((link.from.as_str(), link.to.as_str()));
    }
    seen.len()
}

/// `java.io.DataOutputStream.writeUTF` (modified UTF-8 with a two-byte length).
fn write_utf(out: &mut Vec<u8>, text: &str) -> anyhow::Result<()> {
    let mut encoded: Vec<u8> = Vec::with_capacity(text.len());
    for unit in text.encode_utf16() {
        if unit != 0 && unit <= 0x7F {
            encoded.push(unit as u8);
        } else if unit <= 0x07FF {
            encoded.push(0xC0 | ((unit >> 6) as u8));
            encoded.push(0x80 | ((unit & 0x3F) as u8));
        } else {
            encoded.push(0xE0 | ((unit >> 12) as u8));
            encoded.push(0x80 | (((unit >> 6) & 0x3F) as u8));
            encoded.push(0x80 | ((unit & 0x3F) as u8));
        }
    }
    if encoded.len() > u16::MAX as usize {
        anyhow::bail!("encoded string too long");
    }
    out.extend_from_slice(&(encoded.len() as u16).to_be_bytes());
    out.extend_from_slice(&encoded);
    Ok(())
}

/// `java.io.DataOutputStream.writeInt`.
fn write_int(out: &mut Vec<u8>, value: i32) {
    out.extend_from_slice(&value.to_be_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hyperl_types::HyperLInstruction;

    const NOW: i64 = 50_000;

    fn program() -> HyperLProgram {
        HyperLProgram {
            format: "hyperl/1".to_string(),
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

    fn digest() -> String {
        HyperLShardingPlanner::program_sha256(&program()).unwrap()
    }

    fn worker(name: &str) -> ShardWorkerObservation {
        ShardWorkerObservation {
            device_id: name.to_string(),
            memory_domain_id: name.to_string(),
            target: HyperLTarget::CpuReference,
            runtime_revision: "hyperl-cpu/1".to_string(),
            numerical_contract: HyperLShardingPlanner::NUMERICAL_CONTRACT.to_string(),
            supported_operations: ["multiply".to_string(), "relu".to_string()]
                .into_iter()
                .collect(),
            program_sha256: digest(),
            benchmark_elements: 1024,
            measured_elements_per_second: 1000.0,
            copy_bytes_per_second: 100_000_000.0,
            queue_ms: 0.0,
            overhead_bytes: 0,
            observed_at_ms: NOW,
            qualified: true,
            owner_enabled: true,
        }
    }

    fn fixture() -> ShardingRequest {
        let workers = vec![worker("arm"), worker("x86")];
        let links = workers
            .iter()
            .flat_map(|worker| {
                vec![
                    ShardLink {
                        from: "source".to_string(),
                        to: worker.device_id.clone(),
                        goodput_bytes_per_second: 100_000_000.0,
                        round_trip_ms: 1.0,
                        sample_bytes: 65_536,
                        observed_at_ms: NOW,
                        authenticated: true,
                    },
                    ShardLink {
                        from: worker.device_id.clone(),
                        to: "source".to_string(),
                        goodput_bytes_per_second: 100_000_000.0,
                        round_trip_ms: 1.0,
                        sample_bytes: 65_536,
                        observed_at_ms: NOW,
                        authenticated: true,
                    },
                ]
            })
            .collect();
        ShardingRequest {
            format: "hyperl-sharding/1".to_string(),
            program: program(),
            elements: 1024,
            source: ShardSource {
                device_id: "source".to_string(),
                memory_domain_id: "source".to_string(),
                copy_bytes_per_second: 100_000_000.0,
                egress_bytes_per_second: Some(100_000_000.0),
                ingress_bytes_per_second: Some(100_000_000.0),
                observed_at_ms: NOW,
            },
            workers,
            memory_domains: vec![
                ShardMemoryDomain {
                    id: "source".to_string(),
                    available_bytes: Some(8 * 1024 * 1024),
                    reserved_bytes: 0,
                    observed_at_ms: NOW,
                },
                ShardMemoryDomain {
                    id: "arm".to_string(),
                    available_bytes: Some(8 * 1024 * 1024),
                    reserved_bytes: 0,
                    observed_at_ms: NOW,
                },
                ShardMemoryDomain {
                    id: "x86".to_string(),
                    available_bytes: Some(8 * 1024 * 1024),
                    reserved_bytes: 0,
                    observed_at_ms: NOW,
                },
            ],
            links,
            objective: ShardObjective::Latency,
            max_workers: 8,
            deadline_ms: None,
        }
    }

    #[test]
    fn exact_partitions_reassemble_the_real_reference_output() {
        let request = fixture();
        let plan = HyperLShardingPlanner::plan(&request, NOW).unwrap();
        assert_eq!(plan.decision, ShardDecision::ShardedCandidate);
        assert!(!plan.execution_activated);
        assert!(!plan.reservation_guaranteed);
        assert!(plan.timings_are_estimates);
        assert_eq!(plan.candidate_shards.len(), 2);

        let sharded = plan.estimated_sharded_ms.unwrap();
        let single = plan.estimated_single_device_ms.unwrap();
        assert!(sharded < single);

        let mut offset = 0;
        for shard in &plan.candidate_shards {
            assert_eq!(shard.start_inclusive, offset);
            assert!(shard.end_exclusive > shard.start_inclusive);
            offset = shard.end_exclusive;
        }
        assert_eq!(1024, offset);

        let json = serde_json::to_value(&plan).unwrap();
        assert_eq!(json["executionActivated"].as_bool(), Some(false));
    }

    #[test]
    fn ordering_is_deterministic_and_program_digest_binds_dependencies() {
        let request = fixture();
        let original = HyperLShardingPlanner::plan(&request, NOW).unwrap();

        let mut reordered = fixture();
        reordered.workers.reverse();
        reordered.memory_domains.reverse();
        reordered.links.reverse();
        assert_eq!(
            original,
            HyperLShardingPlanner::plan(&reordered, NOW).unwrap()
        );

        let mut changed = program();
        changed.instructions[0].operation = "add".to_string();
        assert_ne!(
            HyperLShardingPlanner::program_sha256(&program()).unwrap(),
            HyperLShardingPlanner::program_sha256(&changed).unwrap()
        );
    }

    #[test]
    fn slower_links_favor_one_device_and_loaded_workers_receive_less_work() {
        let request = fixture();
        let mut slow = fixture();
        slow.source.device_id = "arm".to_string();
        slow.source.memory_domain_id = "arm".to_string();
        slow.links = vec![
            ShardLink {
                from: "arm".to_string(),
                to: "x86".to_string(),
                goodput_bytes_per_second: 0.01,
                round_trip_ms: 1.0,
                sample_bytes: 65_536,
                observed_at_ms: NOW,
                authenticated: true,
            },
            ShardLink {
                from: "x86".to_string(),
                to: "arm".to_string(),
                goodput_bytes_per_second: 0.01,
                round_trip_ms: 1.0,
                sample_bytes: 65_536,
                observed_at_ms: NOW,
                authenticated: true,
            },
        ];
        assert_eq!(
            HyperLShardingPlanner::plan(&slow, NOW).unwrap().decision,
            ShardDecision::SingleDevicePreferred
        );

        let unloaded = HyperLShardingPlanner::plan(&request, NOW).unwrap();
        let mut loaded_request = fixture();
        loaded_request.objective = ShardObjective::Capacity;
        for worker in &mut loaded_request.workers {
            if worker.device_id == "x86" {
                worker.queue_ms = 500.0;
            }
        }
        let loaded = HyperLShardingPlanner::plan(&loaded_request, NOW).unwrap();

        let count = |plan: &ShardingPlan| -> i32 {
            let shard = plan
                .candidate_shards
                .iter()
                .find(|shard| shard.device_id == "x86")
                .unwrap();
            shard.end_exclusive - shard.start_inclusive
        };
        assert!(count(&loaded) < count(&unloaded));
    }

    #[test]
    fn capacity_admission_and_shared_memory_never_double_count_ram() {
        let request = fixture();
        let mut bounded = fixture();
        for domain in &mut bounded.memory_domains {
            if domain.id != "source" {
                domain.available_bytes = Some(88_000);
            }
        }
        let plan = HyperLShardingPlanner::plan(&bounded, NOW).unwrap();
        assert_eq!(plan.decision, ShardDecision::ShardedCandidate);
        assert!(plan.capacity_required);
        assert!(plan.estimated_single_device_ms.is_none());
        assert!(plan
            .memory
            .iter()
            .all(|use_| use_.required_bytes <= use_.available_after_reservations));

        let mut shared = fixture();
        for worker in &mut shared.workers {
            worker.memory_domain_id = "shared".to_string();
        }
        shared.memory_domains = vec![
            request.memory_domains[0].clone(),
            ShardMemoryDomain {
                id: "shared".to_string(),
                available_bytes: Some(170_000),
                reserved_bytes: 0,
                observed_at_ms: NOW,
            },
        ];
        let shared_plan = HyperLShardingPlanner::plan(&shared, NOW).unwrap();
        assert_eq!(shared_plan.decision, ShardDecision::SingleDevicePreferred);
        assert!(shared_plan.candidate_shards.is_empty());

        let mut source_shared = bounded.clone();
        source_shared.source.memory_domain_id = "arm".to_string();
        assert_eq!(
            HyperLShardingPlanner::plan(&source_shared, NOW).unwrap().decision,
            ShardDecision::NoAdmissiblePlan
        );

        let mut deadline_only = fixture();
        deadline_only.deadline_ms = Some(700.0);
        let deadline_only = HyperLShardingPlanner::plan(&deadline_only, NOW).unwrap();
        assert_eq!(deadline_only.decision, ShardDecision::ShardedCandidate);
        assert!(!deadline_only.capacity_required);
        assert!(deadline_only.estimated_single_device_ms.unwrap() > 700.0);
    }

    #[test]
    fn stale_unapproved_incompatible_and_unknown_evidence_is_excluded() {
        let invalid: Vec<fn(&mut ShardWorkerObservation)> = vec![
            |worker| worker.owner_enabled = false,
            |worker| worker.qualified = false,
            |worker| worker.observed_at_ms = NOW - 30_001,
            |worker| worker.observed_at_ms = NOW + 1,
            |worker| worker.program_sha256 = "a".repeat(64),
            |worker| worker.benchmark_elements = 32,
            |worker| worker.numerical_contract = "fast-math".to_string(),
            |worker| worker.supported_operations = ["relu".to_string()].into_iter().collect(),
            |worker| worker.measured_elements_per_second = f64::NAN,
            |worker| worker.copy_bytes_per_second = 0.0,
            |worker| worker.queue_ms = f64::INFINITY,
            |worker| worker.overhead_bytes = i64::MAX,
        ];
        for change in invalid {
            let mut changed = fixture();
            for worker in &mut changed.workers {
                change(worker);
            }
            let result = HyperLShardingPlanner::plan(&changed, NOW).unwrap();
            assert_eq!(result.decision, ShardDecision::InsufficientEvidence);
            assert_eq!(result.excluded_workers.len(), 2);
        }

        let mut no_bytes = fixture();
        for domain in &mut no_bytes.memory_domains {
            domain.available_bytes = None;
        }
        assert_eq!(
            HyperLShardingPlanner::plan(&no_bytes, NOW).unwrap().decision,
            ShardDecision::InsufficientEvidence
        );

        let mut stale_source = fixture();
        stale_source.source.observed_at_ms = NOW - 30_001;
        assert_eq!(
            HyperLShardingPlanner::plan(&stale_source, NOW).unwrap().decision,
            ShardDecision::InsufficientEvidence
        );
    }

    #[test]
    fn no_missing_one_way_unauthenticated_or_invalid_links_become_zero_cost() {
        let request = fixture();
        let mut variants: Vec<Vec<ShardLink>> = Vec::new();
        variants.push(Vec::new());
        variants.push(
            request
                .links
                .iter()
                .filter(|link| link.from == "source")
                .cloned()
                .collect(),
        );
        let mut unauthenticated = request.links.clone();
        for link in &mut unauthenticated {
            link.authenticated = false;
        }
        variants.push(unauthenticated);
        let mut future = request.links.clone();
        for link in &mut future {
            link.observed_at_ms = NOW + 1;
        }
        variants.push(future);
        let mut infinite = request.links.clone();
        for link in &mut infinite {
            link.goodput_bytes_per_second = f64::INFINITY;
        }
        variants.push(infinite);
        let mut negative = request.links.clone();
        for link in &mut negative {
            link.round_trip_ms = -1.0;
        }
        variants.push(negative);
        let mut zero_sample = request.links.clone();
        for link in &mut zero_sample {
            link.sample_bytes = 0;
        }
        variants.push(zero_sample);

        for links in variants {
            let mut changed = fixture();
            changed.links = links;
            assert_eq!(
                HyperLShardingPlanner::plan(&changed, NOW).unwrap().decision,
                ShardDecision::InsufficientEvidence
            );
        }

        let mut no_ingress = fixture();
        no_ingress.source.ingress_bytes_per_second = None;
        assert_eq!(
            HyperLShardingPlanner::plan(&no_ingress, NOW).unwrap().decision,
            ShardDecision::InsufficientEvidence
        );
    }

    #[test]
    fn boundaries_duplicates_unknown_version_and_reduction_are_rejected() {
        let request = fixture();

        let mut zero_elements = fixture();
        zero_elements.elements = 0;
        assert!(HyperLShardingPlanner::plan(&zero_elements, NOW).is_err());

        let mut huge_elements = fixture();
        huge_elements.elements = i32::MAX;
        assert!(HyperLShardingPlanner::plan(&huge_elements, NOW).is_err());

        let mut bad_format = fixture();
        bad_format.format = "hyperl-sharding/999".to_string();
        assert_eq!(
            HyperLShardingPlanner::plan(&bad_format, NOW)
                .unwrap_err()
                .to_string(),
            "Unsupported sharding contract"
        );

        let mut too_many_workers = fixture();
        too_many_workers.max_workers = 9;
        assert!(HyperLShardingPlanner::plan(&too_many_workers, NOW).is_err());

        let mut duplicate_worker = fixture();
        duplicate_worker.workers = vec![request.workers[0].clone(), request.workers[0].clone()];
        assert_eq!(
            HyperLShardingPlanner::plan(&duplicate_worker, NOW)
                .unwrap_err()
                .to_string(),
            "Duplicate device identity"
        );

        let mut duplicate_domain = fixture();
        duplicate_domain
            .memory_domains
            .push(request.memory_domains[0].clone());
        assert_eq!(
            HyperLShardingPlanner::plan(&duplicate_domain, NOW)
                .unwrap_err()
                .to_string(),
            "Duplicate physical memory domain"
        );

        let mut duplicate_link = fixture();
        duplicate_link.links.push(request.links[0].clone());
        assert_eq!(
            HyperLShardingPlanner::plan(&duplicate_link, NOW)
                .unwrap_err()
                .to_string(),
            "Duplicate directed link"
        );

        let mut reduction = fixture();
        reduction.program = HyperLProgram {
            format: "hyperl/1".to_string(),
            inputs: ["x".to_string()].into_iter().collect(),
            instructions: vec![HyperLInstruction {
                output: "sum".to_string(),
                operation: "sum".to_string(),
                inputs: vec!["x".to_string()],
            }],
            output: "sum".to_string(),
        };
        assert_eq!(
            HyperLShardingPlanner::plan(&reduction, NOW)
                .unwrap_err()
                .to_string(),
            "Only independent add/multiply/relu graphs can be sharded; ordered sum is not reassociated"
        );

        let mut deadline = fixture();
        deadline.deadline_ms = Some(0.1);
        assert_eq!(
            HyperLShardingPlanner::plan(&deadline, NOW).unwrap().decision,
            ShardDecision::NoAdmissiblePlan
        );
    }

    #[test]
    fn future_source_and_reserved_budgets_cannot_authorize_work() {
        let mut future_source = fixture();
        future_source.source.observed_at_ms = NOW + 1;
        assert_eq!(
            HyperLShardingPlanner::plan(&future_source, NOW).unwrap().decision,
            ShardDecision::InsufficientEvidence
        );

        let mut reserved = fixture();
        for domain in &mut reserved.memory_domains {
            domain.reserved_bytes = i64::MAX;
        }
        assert_eq!(
            HyperLShardingPlanner::plan(&reserved, NOW).unwrap().decision,
            ShardDecision::InsufficientEvidence
        );

        let mut min_rate = fixture();
        for worker in &mut min_rate.workers {
            worker.measured_elements_per_second = f64::MIN_POSITIVE;
        }
        assert_eq!(
            HyperLShardingPlanner::plan(&min_rate, NOW).unwrap().decision,
            ShardDecision::InsufficientEvidence
        );
    }

    #[test]
    fn digest_is_stable_and_hex_formatted() {
        let digest = digest();
        assert_eq!(digest.len(), 64);
        assert!(digest.chars().all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()));
        assert_eq!(digest, HyperLShardingPlanner::program_sha256(&program()).unwrap());
    }

    #[test]
    fn write_utf_uses_java_modified_utf8() {
        let mut bytes = Vec::new();
        write_utf(&mut bytes, "abc").unwrap();
        assert_eq!(bytes, vec![0x00, 0x03, b'a', b'b', b'c']);
    }
}
