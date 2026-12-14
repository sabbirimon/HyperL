//! Port of `org.hyperl.HyperLClusterPlanner.kt`.
//!
//! Scheduling evidence only; no clock/voltage modification, root, vendor
//! benchmark guess, native activation or remote job dispatch. A cluster
//! executor must independently admit it.

use serde::{Deserialize, Serialize};

use crate::hyperl_types::{regex_lite::Regex, HyperLTarget};

/// `org.hyperl.HyperLClusterMode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum HyperLClusterMode {
    #[serde(rename = "STABILITY")]
    Stability,
    #[serde(rename = "TURBO_CANDIDATE")]
    TurboCandidate,
}

/// `org.hyperl.HyperLNodeExecutionProfile`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct HyperLNodeExecutionProfile {
    pub id: String,
    #[serde(alias = "os_abi")]
    pub os_abi: String,
    #[serde(alias = "instruction_set")]
    pub instruction_set: String,
    pub target: HyperLTarget,
    #[serde(alias = "runtime_revision")]
    pub runtime_revision: String,
    #[serde(alias = "driver_revision")]
    pub driver_revision: String,
    #[serde(alias = "kernel_sha256")]
    pub kernel_sha256: String,
    pub precision: String,
    #[serde(alias = "observed_at_ms")]
    pub observed_at_ms: i64,
    #[serde(default)]
    pub qualified: bool,
    #[serde(default)]
    #[serde(alias = "owner_enabled")]
    pub owner_enabled: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[serde(alias = "thermal_healthy")]
    pub thermal_healthy: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[serde(alias = "power_healthy")]
    pub power_healthy: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[serde(alias = "measured_speedup")]
    pub measured_speedup: Option<f64>,
    #[serde(default)]
    #[serde(alias = "turbo_adapter_implemented")]
    pub turbo_adapter_implemented: bool,
}

impl HyperLNodeExecutionProfile {
    /// Port of `HyperLNodeExecutionProfile.compatibilityKey()`.
    pub fn compatibility_key(&self) -> Vec<String> {
        vec![
            self.os_abi.clone(),
            self.instruction_set.clone(),
            self.target.name().to_string(),
            self.runtime_revision.clone(),
            self.driver_revision.clone(),
            self.kernel_sha256.clone(),
            self.precision.clone(),
        ]
    }

    /// Port of `HyperLNodeExecutionProfile.fresh(now)`.
    pub fn fresh(&self, now: i64) -> bool {
        self.observed_at_ms > 0 && now >= self.observed_at_ms && now - self.observed_at_ms <= 30_000
    }
}

/// `org.hyperl.HyperLClusterPlan`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct HyperLClusterPlan {
    pub mode: HyperLClusterMode,
    #[serde(alias = "compatible_islands")]
    pub compatible_islands: Vec<Vec<String>>,
    pub reason: String,
    #[serde(default)]
    #[serde(alias = "execution_activated")]
    pub execution_activated: bool,
}

/// `org.hyperl.HyperLClusterPlanner`.
pub struct HyperLClusterPlanner;

impl HyperLClusterPlanner {
    /// Port of `HyperLClusterPlanner.plan`.
    pub fn plan(
        nodes: &[HyperLNodeExecutionProfile],
        turbo_owner_opt_in: bool,
        now_ms: i64,
    ) -> anyhow::Result<HyperLClusterPlan> {
        use anyhow::ensure;

        ensure!(
            (1..=10_000).contains(&nodes.len())
                && distinct(nodes.iter().map(|node| &node.id)) == nodes.len(),
            "Failed requirement."
        );

        let kernel_pattern = Regex::new("[a-f0-9]{64}")?;
        ensure!(
            nodes.iter().all(|node| {
                !node.id.trim().is_empty()
                    && !node.os_abi.trim().is_empty()
                    && !node.instruction_set.trim().is_empty()
                    && !node.runtime_revision.trim().is_empty()
                    && !node.driver_revision.trim().is_empty()
                    && !node.precision.trim().is_empty()
                    && kernel_pattern.is_match_full(&node.kernel_sha256)
            }),
            "Failed requirement."
        );

        let admitted: Vec<&HyperLNodeExecutionProfile> = nodes
            .iter()
            .filter(|node| node.owner_enabled && node.qualified && node.fresh(now_ms))
            .collect();

        // groupBy{compatibilityKey}.values preserves the encounter order of the
        // groups; each group keeps its nodes' encounter order.
        let mut island_keys: Vec<Vec<String>> = Vec::new();
        let mut island_members: Vec<Vec<String>> = Vec::new();
        for node in &admitted {
            let key = node.compatibility_key();
            match island_keys.iter().position(|existing| *existing == key) {
                Some(index) => island_members[index].push(node.id.clone()),
                None => {
                    island_keys.push(key);
                    island_members.push(vec![node.id.clone()]);
                }
            }
        }
        let islands = island_members;

        let turbo = turbo_owner_opt_in
            && admitted.len() == nodes.len()
            && islands.len() == 1
            && admitted.iter().all(|node| {
                node.turbo_adapter_implemented
                    && node.thermal_healthy == Some(true)
                    && node.power_healthy == Some(true)
                    && node
                        .measured_speedup
                        .map_or(false, |speed| speed.is_finite() && speed > 1.0)
            });

        Ok(HyperLClusterPlan {
            mode: if turbo {
                HyperLClusterMode::TurboCandidate
            } else {
                HyperLClusterMode::Stability
            },
            compatible_islands: islands,
            reason: if turbo {
                "Compatible qualified island with current measured benefit; executor admission still required"
                    .to_string()
            } else {
                "Mixed, stale, unqualified or unmeasured devices use stability planning; no turbo activation"
                    .to_string()
            },
            execution_activated: false,
        })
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

#[cfg(test)]
mod tests {
    use super::*;

    fn node(id: &str) -> HyperLNodeExecutionProfile {
        HyperLNodeExecutionProfile {
            id: id.to_string(),
            os_abi: "Linux:aarch64".to_string(),
            instruction_set: "NEON".to_string(),
            target: HyperLTarget::LlvmCpu,
            runtime_revision: "1".to_string(),
            driver_revision: "1".to_string(),
            kernel_sha256: "a".repeat(64),
            precision: "f32".to_string(),
            observed_at_ms: 100,
            qualified: true,
            owner_enabled: true,
            thermal_healthy: Some(true),
            power_healthy: Some(true),
            measured_speedup: Some(1.2),
            turbo_adapter_implemented: true,
        }
    }

    #[test]
    fn compatible_qualified_nodes_are_only_turbo_candidates() {
        let result = HyperLClusterPlanner::plan(&[node("one"), node("two")], true, 200).unwrap();
        assert_eq!(result.mode, HyperLClusterMode::TurboCandidate);
        assert!(!result.execution_activated);
        assert_eq!(
            HyperLClusterPlanner::plan(&[node("one")], false, 200).unwrap().mode,
            HyperLClusterMode::Stability
        );
    }

    #[test]
    fn mixed_unknown_thermal_no_benchmark_or_stale_always_use_stability() {
        let mut mixed_isa = node("two");
        mixed_isa.instruction_set = "SVE".to_string();
        let mut no_thermal = node("two");
        no_thermal.thermal_healthy = None;
        let mut no_benchmark = node("two");
        no_benchmark.measured_speedup = None;
        let mut no_adapter = node("two");
        no_adapter.turbo_adapter_implemented = false;
        let mut unqualified = node("two");
        unqualified.qualified = false;

        for candidate in [
            mixed_isa,
            no_thermal,
            no_benchmark,
            no_adapter,
            unqualified,
        ] {
            assert_eq!(
                HyperLClusterPlanner::plan(&[node("one"), candidate], true, 200)
                    .unwrap()
                    .mode,
                HyperLClusterMode::Stability
            );
        }

        assert_eq!(
            HyperLClusterPlanner::plan(&[node("one"), node("two")], true, 40_000)
                .unwrap()
                .mode,
            HyperLClusterMode::Stability
        );
    }

    #[test]
    fn islands_group_by_compatibility_key() {
        let plan = HyperLClusterPlanner::plan(&[node("one"), node("two")], true, 200).unwrap();
        assert_eq!(plan.compatible_islands.len(), 1);
        assert_eq!(plan.compatible_islands[0], vec!["one", "two"]);
    }

    #[test]
    fn stale_and_unqualified_nodes_are_excluded_from_islands() {
        let plan = HyperLClusterPlanner::plan(&[node("one"), node("two")], true, 40_000).unwrap();
        assert!(plan.compatible_islands.is_empty());
    }

    #[test]
    fn duplicate_ids_and_bad_hashes_are_rejected() {
        let duplicate = HyperLClusterPlanner::plan(&[node("one"), node("one")], true, 200);
        assert!(duplicate.is_err());

        let mut bad_hash = node("one");
        bad_hash.kernel_sha256 = "A".repeat(64);
        assert!(HyperLClusterPlanner::plan(&[bad_hash], true, 200).is_err());

        assert!(HyperLClusterPlanner::plan(&[], true, 200).is_err());
    }

    #[test]
    fn serde_round_trip_uses_kotlin_field_names() {
        let json = serde_json::to_string(&node("one")).unwrap();
        assert!(json.contains("\"osAbi\":\"Linux:aarch64\""));
        assert!(json.contains("\"instructionSet\":\"NEON\""));
        assert!(json.contains("\"runtimeRevision\":\"1\""));
        assert!(json.contains("\"driverRevision\":\"1\""));
        assert!(json.contains("\"kernelSha256\""));
        assert!(json.contains("\"precision\":\"f32\""));
        assert!(json.contains("\"observedAtMs\":100"));
        assert!(json.contains("\"qualified\":true"));
        assert!(json.contains("\"ownerEnabled\":true"));
        assert!(json.contains("\"thermalHealthy\":true"));
        assert!(json.contains("\"powerHealthy\":true"));
        assert!(json.contains("\"measuredSpeedup\":1.2"));
        assert!(json.contains("\"turboAdapterImplemented\":true"));
        assert!(json.contains("\"target\":\"LLVM_CPU\""));

        let decoded: HyperLNodeExecutionProfile = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, node("one"));
    }
}
