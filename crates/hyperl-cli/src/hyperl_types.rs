//! Shared HyperL language types used by the ported planner/emitter modules.
//!
//! These mirror `org.hyperl.HyperL` (`HyperLProgram`, `HyperLInstruction`,
//! `HyperLTarget`) and `org.hyperl.HyperLContract` from the Kotlin sources.
//! The owner's JVM-removal work owns the canonical copies of these types; this
//! module exists so the pure-computation modules in this crate compile and are
//! testable standalone. Re-export or merge as needed.

use serde::{Deserialize, Serialize};

/// `org.hyperl.HyperLContract` constants.
pub mod contract {
    pub const MAX_INPUTS: usize = 8;
    pub const MAX_STEPS: usize = 64;
    pub const MAX_VECTOR_ELEMENTS: i32 = 262_144;
    pub const MAX_RETAINED_ELEMENTS: i64 = 1_048_576;
    pub const CANCELLATION_INTERVAL: usize = 1024;
    pub const MAX_PROGRAM_CHARS: usize = 65_536;
    pub const MAX_INPUT_CHARS: usize = 16_777_216;
    pub const LANGUAGE_FORMAT: &str = "hyperl/1";
    pub const RUNTIME_REVISION: &str = "hyperl-cpu/1";
    pub const IDENTIFIER_PATTERN: &str = "[A-Za-z][A-Za-z0-9_]{0,31}";

    /// `operandCounts` map from `HyperLContract`.
    pub fn operand_count(operation: &str) -> Option<usize> {
        match operation {
            "add" => Some(2),
            "multiply" => Some(2),
            "relu" => Some(1),
            "sum" => Some(1),
            _ => None,
        }
    }
}

/// One graph step.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HyperLInstruction {
    pub output: String,
    pub operation: String,
    pub inputs: Vec<String>,
}

/// A bounded declarative f32 vector kernel.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HyperLProgram {
    #[serde(default = "default_format")]
    pub format: String,
    pub inputs: std::collections::BTreeSet<String>,
    pub instructions: Vec<HyperLInstruction>,
    pub output: String,
}

fn default_format() -> String {
    contract::LANGUAGE_FORMAT.to_string()
}

impl Default for HyperLProgram {
    fn default() -> Self {
        Self {
            format: default_format(),
            inputs: std::collections::BTreeSet::new(),
            instructions: Vec::new(),
            output: String::new(),
        }
    }
}

impl HyperLProgram {
    /// Port of `HyperLProgram.validate()`. Kotlin `require` messages are
    /// preserved exactly; the failure mode is `Err` instead of
    /// `IllegalArgumentException`.
    pub fn validate(&self) -> anyhow::Result<()> {
        use anyhow::ensure;

        ensure!(
            self.format == contract::LANGUAGE_FORMAT,
            "Unsupported HyperL language version"
        );
        ensure!(
            self.inputs.len() >= 1
                && self.inputs.len() <= contract::MAX_INPUTS
                && self.instructions.len() >= 1
                && self.instructions.len() <= contract::MAX_STEPS,
            "Failed requirement."
        );

        let name = regex_lite::Regex::new(contract::IDENTIFIER_PATTERN)?;
        let mut defined: std::collections::BTreeSet<String> = self.inputs.clone();
        ensure!(
            defined.iter().all(|it| name.is_match_full(it)),
            "Failed requirement."
        );

        for step in &self.instructions {
            ensure!(
                name.is_match_full(&step.output)
                    && !defined.contains(&step.output)
                    && step.inputs.iter().all(|i| defined.contains(i)),
                "Invalid HyperL dependency or duplicate output"
            );
            let expected = contract::operand_count(&step.operation)
                .ok_or_else(|| anyhow::anyhow!("Unsupported HyperL operation"))?;
            ensure!(step.inputs.len() == expected, "Failed requirement.");
            defined.insert(step.output.clone());
        }

        ensure!(defined.contains(&self.output), "Failed requirement.");
        Ok(())
    }
}

/// Bounded set of acceleration targets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum HyperLTarget {
    #[serde(rename = "CPU_REFERENCE")]
    CpuReference,
    #[serde(rename = "LLVM_CPU")]
    LlvmCpu,
    #[serde(rename = "METAL")]
    Metal,
    #[serde(rename = "CUDA")]
    Cuda,
    #[serde(rename = "ROCM_HIP")]
    RocmHip,
    #[serde(rename = "VULKAN_SPIRV")]
    VulkanSpirv,
    #[serde(rename = "OPENCL_SPIRV")]
    OpenclSpirv,
    #[serde(rename = "SYCL")]
    Sycl,
    #[serde(rename = "NPU_STABLEHLO")]
    NpuStableHlo,
    #[serde(rename = "FPGA_VENDOR")]
    FpgaVendor,
}

impl HyperLTarget {
    /// The Kotlin `enum` constant name, e.g. `LLVM_CPU`. Used inside error
    /// messages.
    pub fn name(&self) -> &'static str {
        match self {
            HyperLTarget::CpuReference => "CPU_REFERENCE",
            HyperLTarget::LlvmCpu => "LLVM_CPU",
            HyperLTarget::Metal => "METAL",
            HyperLTarget::Cuda => "CUDA",
            HyperLTarget::RocmHip => "ROCM_HIP",
            HyperLTarget::VulkanSpirv => "VULKAN_SPIRV",
            HyperLTarget::OpenclSpirv => "OPENCL_SPIRV",
            HyperLTarget::Sycl => "SYCL",
            HyperLTarget::NpuStableHlo => "NPU_STABLEHLO",
            HyperLTarget::FpgaVendor => "FPGA_VENDOR",
        }
    }
}

impl std::fmt::Display for HyperLTarget {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// A tiny anchored-pattern matcher for the identifier and hex patterns used by
/// the ported modules.
///
/// The supported syntax is deliberately narrow: a sequence of character
/// classes (`[a-z0-9_]`) or literal characters, each optionally followed by a
/// repetition bound (`{n}`, `{n,m}` or `{n,}`). `matches` semantics in Kotlin
/// require the whole input to match, which is what `is_match_full` provides.
///
/// This avoids pulling a regex engine into the dependency tree.
pub mod regex_lite {
    /// One compiled element: a set of allowed characters plus a repetition
    /// bound.
    #[derive(Debug, Clone)]
    struct Item {
        set: Vec<char>,
        min: usize,
        max: usize,
    }

    /// A compiled pattern.
    #[derive(Debug, Clone)]
    pub struct Regex {
        items: Vec<Item>,
    }

    impl Regex {
        /// Compile one of the supported narrow patterns.
        pub fn new(pattern: &str) -> anyhow::Result<Self> {
            anyhow::ensure!(pattern.len() <= 256 && pattern.is_ascii(), "pattern exceeds ASCII grammar");
            let chars: Vec<char> = pattern.chars().collect();
            let mut index = 0usize;
            let mut items: Vec<Item> = Vec::new();

            while index < chars.len() {
                let start = index;
                let set = if chars[index] == '[' {
                    let (set, next) = parse_class(&chars, index)?;
                    index = next;
                    set
                } else {
                    let c = chars[index];
                    if !(c.is_ascii_alphanumeric() || c == '_' || c == '.') {
                        anyhow::bail!("unsupported pattern");
                    }
                    index += 1;
                    vec![c]
                };

                let ((min, max), next) = parse_bound(&chars, index)?;
                anyhow::ensure!(next > start && min <= max, "invalid pattern bounds");
                index = next;
                items.push(Item { set, min, max });
            }

            Ok(Self { items })
        }

        /// True when the whole input matches.
        pub fn is_match_full(&self, text: &str) -> bool {
            // All HyperL identifiers and hashes are ASCII and at most 96 bytes.
            // Track reachable offsets instead of recursively enumerating splits.
            if text.len() > 1024 || !text.is_ascii() { return false; }
            let bytes=text.as_bytes();
            let mut current=[false;1025];
            current[0]=true;
            for item in &self.items {
                let mut next=[false;1025];
                let mut start=0;
                let mut reachable=0usize;
                for end in 0..=bytes.len() {
                    if end>0 && !item.set.contains(&(bytes[end-1] as char)) {
                        start=end;
                        reachable=0;
                    }
                    if end-start>=item.min && current[end-item.min] {reachable+=1;}
                    if end-start>item.max && current[end-item.max-1] {reachable-=1;}
                    next[end]=reachable!=0;
                }
                current=next;
            }
            current[bytes.len()]
        }
    }

    /// Parse a `[...]` character class. Returns the set and the index just
    /// past the closing bracket.
    fn parse_class(chars: &[char], start: usize) -> anyhow::Result<(Vec<char>, usize)> {
        let mut index = start + 1;
        let mut set: Vec<char> = Vec::new();
        let mut first = true;
        loop {
            let Some(&c) = chars.get(index) else {
                anyhow::bail!("unsupported pattern");
            };
            if c == ']' && !first {
                return Ok((set, index + 1));
            }
            first = false;
            index += 1;
            let literal = if c == '\\' {
                let Some(&escaped) = chars.get(index) else {
                    anyhow::bail!("unsupported pattern");
                };
                index += 1;
                escaped
            } else {
                c
            };
            // A '-' introduces a range only when it is not the final character
            // of the class.
            if chars.get(index) == Some(&'-') && chars.get(index + 1).is_some_and(|&n| n != ']') {
                let end = chars[index + 1];
                set.extend(range(literal, end));
                index += 2;
            } else {
                set.push(literal);
            }
        }
    }

    /// Parse an optional `{n}`, `{n,m}` or `{n,}` bound. Returns the bounds and
    /// the index just past the bound.
    fn parse_bound(chars: &[char], index: usize) -> anyhow::Result<((usize, usize), usize)> {
        if chars.get(index) != Some(&'{') {
            return Ok(((1, 1), index));
        }
        let close = chars[index..]
            .iter()
            .position(|c| *c == '}')
            .map(|offset| index + offset)
            .ok_or_else(|| anyhow::anyhow!("unsupported pattern"))?;
        let body: String = chars[index + 1..close].iter().collect();
        let (min, max) = if let Some((low, high)) = body.split_once(',') {
            let low: usize = low.trim().parse()?;
            let high: usize = if high.trim().is_empty() {
                usize::MAX
            } else {
                high.trim().parse()?
            };
            (low, high)
        } else {
            let exact: usize = body.trim().parse()?;
            (exact, exact)
        };
        Ok(((min, max), close + 1))
    }

    /// Inclusive character range.
    fn range(low: char, high: char) -> Vec<char> {
        let mut out = Vec::new();
        let mut code = low as u32;
        while code <= high as u32 {
            if let Some(c) = char::from_u32(code) {
                out.push(c);
            }
            code += 1;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matcher_rejects_unbounded_work() {
        use regex_lite::Regex;
        for bad in ["[", "[a-","[a]{5,1}", "[a-🦀]"] {assert!(Regex::new(bad).is_err());}
        assert!(Regex::new(&"a".repeat(257)).is_err());
        let p=Regex::new(&("[a]{0,}".repeat(24)+"b")).unwrap();
        assert!(!p.is_match_full(&"a".repeat(1025)));
        assert!(!p.is_match_full(&"a".repeat(1024)));
        assert!(p.is_match_full("aaaab"));
    }

    #[test]
    fn identifier_pattern_matches_like_kotlin() {
        let name = regex_lite::Regex::new(contract::IDENTIFIER_PATTERN).unwrap();
        assert!(name.is_match_full("x"));
        assert!(name.is_match_full("value"));
        assert!(name.is_match_full("X_1"));
        assert!(!name.is_match_full(""));
        assert!(!name.is_match_full("1x"));
        assert!(!name.is_match_full("x-y"));
        assert!(!name.is_match_full(&"a".repeat(33)));
        assert!(name.is_match_full(&"a".repeat(32)));
    }

    #[test]
    fn hash_pattern_matches_like_kotlin() {
        let hash = regex_lite::Regex::new("[a-f0-9]{64}").unwrap();
        assert!(hash.is_match_full(&"a".repeat(64)));
        assert!(!hash.is_match_full(&"a".repeat(63)));
        assert!(!hash.is_match_full(&"A".repeat(64)));
        assert!(!hash.is_match_full(&"g".repeat(64)));
    }

    #[test]
    fn identifier_pattern_with_trailing_dash_class() {
        let id = regex_lite::Regex::new("[A-Za-z0-9][A-Za-z0-9_.:-]{0,95}").unwrap();
        assert!(id.is_match_full("a"));
        assert!(id.is_match_full("a.b:c-d_e"));
        assert!(!id.is_match_full(""));
        assert!(!id.is_match_full("-a"));
        assert!(id.is_match_full(&"a".repeat(96)));
        assert!(!id.is_match_full(&"a".repeat(97)));
    }

    #[test]
    fn program_validate_matches_kotlin_rules() {
        let program = HyperLProgram {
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
        };
        assert!(program.validate().is_ok());

        let bad_format = HyperLProgram {
            format: "hyperl/2".to_string(),
            ..program.clone()
        };
        let err = bad_format.validate().unwrap_err().to_string();
        assert_eq!(err, "Unsupported HyperL language version");

        let duplicate = HyperLProgram {
            instructions: vec![
                HyperLInstruction {
                    output: "value".to_string(),
                    operation: "multiply".to_string(),
                    inputs: vec!["x".to_string(), "w".to_string()],
                },
                HyperLInstruction {
                    output: "value".to_string(),
                    operation: "relu".to_string(),
                    inputs: vec!["value".to_string()],
                },
            ],
            ..program.clone()
        };
        assert_eq!(
            duplicate.validate().unwrap_err().to_string(),
            "Invalid HyperL dependency or duplicate output"
        );

        let unsupported = HyperLProgram {
            instructions: vec![HyperLInstruction {
                output: "value".to_string(),
                operation: "nope".to_string(),
                inputs: vec!["x".to_string()],
            }],
            ..program
        };
        assert_eq!(
            unsupported.validate().unwrap_err().to_string(),
            "Unsupported HyperL operation"
        );
    }
}
