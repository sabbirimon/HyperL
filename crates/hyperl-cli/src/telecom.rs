//! Port of `org.hyperl.Telecom.kt`.
//!
//! Telecom planning is evidence bookkeeping only. A profile and an unverified
//! hash grant no access, certification or transmitter capability.

use serde::{Deserialize, Serialize};

use crate::hyperl_types::regex_lite::Regex;

/// `org.hyperl.TelecomGeneration`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TelecomGeneration {
    #[serde(rename = "LTE_4G")]
    Lte4g,
    #[serde(rename = "NR_5G")]
    Nr5g,
    #[serde(rename = "RESEARCH_6G")]
    Research6g,
}

/// `org.hyperl.TelecomProfile`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct TelecomProfile {
    #[serde(default = "default_format")]
    pub format: String,
    pub generation: TelecomGeneration,
    #[serde(alias = "standard_references")]
    pub standard_references: Vec<String>,
    #[serde(default = "default_true")]
    #[serde(alias = "lab_only")]
    pub lab_only: bool,
    #[serde(default)]
    #[serde(alias = "owner_approved")]
    pub owner_approved: bool,
    #[serde(default)]
    #[serde(alias = "isolated_lab_ready")]
    pub isolated_lab_ready: bool,
    #[serde(default)]
    #[serde(alias = "adapter_installed")]
    pub adapter_installed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[serde(alias = "conformance_evidence_sha256")]
    pub conformance_evidence_sha256: Option<String>,
}

fn default_format() -> String {
    "hyperl-telecom/1".to_string()
}

fn default_true() -> bool {
    true
}

/// `org.hyperl.TelecomPlanner`.
pub struct TelecomPlanner;

impl TelecomPlanner {
    /// Port of `TelecomPlanner.plan`.
    ///
    /// Kotlin `require` without a message produces `"Failed requirement."`;
    /// that exact text is reproduced here.
    pub fn plan(profile: &TelecomProfile) -> anyhow::Result<String> {
        use anyhow::ensure;

        ensure!(
            profile.format == "hyperl-telecom/1",
            "Failed requirement."
        );

        ensure!(
            (1..=32).contains(&profile.standard_references.len())
                && profile
                    .standard_references
                    .iter()
                    .all(|it| (1..=256).contains(&it.chars().count())),
            "Failed requirement."
        );

        if let Some(hash) = &profile.conformance_evidence_sha256 {
            let pattern = Regex::new("[a-f0-9]{64}")?;
            ensure!(
                pattern.is_match_full(hash),
                "Failed requirement."
            );
        }

        // A profile and an unverified hash grant no access, certification or transmitter capability.
        Ok(format!(
            "{}: research plan only; network stack and radio adapter unavailable. \
Execution disabled, certified=false. Requires independently verified standard editions, \
owner scope, isolated lab, adapter, authentication, conformance and radio authorization.",
            telecom_generation_name(profile.generation)
        ))
    }
}

/// The Kotlin `enum` constant name, e.g. `NR_5G`.
fn telecom_generation_name(generation: TelecomGeneration) -> &'static str {
    match generation {
        TelecomGeneration::Lte4g => "LTE_4G",
        TelecomGeneration::Nr5g => "NR_5G",
        TelecomGeneration::Research6g => "RESEARCH_6G",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn profile() -> TelecomProfile {
        TelecomProfile {
            format: "hyperl-telecom/1".to_string(),
            generation: TelecomGeneration::Nr5g,
            standard_references: vec!["3GPP TS 23.501".to_string()],
            lab_only: true,
            owner_approved: true,
            isolated_lab_ready: true,
            adapter_installed: true,
            conformance_evidence_sha256: Some("a".repeat(64)),
        }
    }

    #[test]
    fn evidence_does_not_activate_or_certify_anything() {
        let plan = TelecomPlanner::plan(&profile()).unwrap();
        assert!(plan.contains("Execution disabled, certified=false"));
        assert!(plan.starts_with("NR_5G: research plan only;"));
    }

    #[test]
    fn unknown_format_is_rejected() {
        let bad = TelecomProfile {
            format: "unknown".to_string(),
            ..profile()
        };
        let err = TelecomPlanner::plan(&bad).unwrap_err().to_string();
        assert_eq!(err, "Failed requirement.");
    }

    #[test]
    fn reference_count_and_length_are_bounded() {
        let empty = TelecomProfile {
            standard_references: vec![],
            ..profile()
        };
        assert!(TelecomPlanner::plan(&empty).is_err());

        let too_many = TelecomProfile {
            standard_references: (0..33).map(|i| format!("ref{i}")).collect(),
            ..profile()
        };
        assert!(TelecomPlanner::plan(&too_many).is_err());

        let too_long = TelecomProfile {
            standard_references: vec!["x".repeat(257)],
            ..profile()
        };
        assert!(TelecomPlanner::plan(&too_long).is_err());
    }

    #[test]
    fn conformance_hash_must_be_lowercase_hex_64() {
        let upper = TelecomProfile {
            conformance_evidence_sha256: Some("A".repeat(64)),
            ..profile()
        };
        assert!(TelecomPlanner::plan(&upper).is_err());

        let short = TelecomProfile {
            conformance_evidence_sha256: Some("a".repeat(63)),
            ..profile()
        };
        assert!(TelecomPlanner::plan(&short).is_err());

        let absent = TelecomProfile {
            conformance_evidence_sha256: None,
            ..profile()
        };
        assert!(TelecomPlanner::plan(&absent).is_ok());
    }

    #[test]
    fn serde_round_trip_uses_kotlin_field_names() {
        let json = serde_json::to_string(&profile()).unwrap();
        assert!(json.contains("\"standardReferences\""));
        assert!(json.contains("\"generation\":\"NR_5G\""));
        assert!(json.contains("\"labOnly\":true"));
        assert!(json.contains("\"ownerApproved\":true"));
        assert!(json.contains("\"isolatedLabReady\":true"));
        assert!(json.contains("\"adapterInstalled\":true"));
        assert!(json.contains("\"conformanceEvidenceSha256\""));

        let decoded: TelecomProfile = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, profile());
    }

    #[test]
    fn defaults_match_kotlin_constructor_defaults() {
        let decoded: TelecomProfile = serde_json::from_str(
            r#"{"generation":"LTE_4G","standardReferences":["x"]}"#,
        )
        .unwrap();
        assert_eq!(decoded.format, "hyperl-telecom/1");
        assert!(decoded.lab_only);
        assert!(!decoded.owner_approved);
        assert!(!decoded.isolated_lab_ready);
        assert!(!decoded.adapter_installed);
        assert!(decoded.conformance_evidence_sha256.is_none());
    }
}
