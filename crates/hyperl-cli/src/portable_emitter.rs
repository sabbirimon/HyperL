//! Port of `org.hyperl.PortableEmitter.kt`.
//!
//! Mobile target source only; no vendor SDK, bytecode compilation or device
//! dispatch.

use std::collections::HashMap;

use crate::hyperl_types::{HyperLProgram, HyperLTarget};
use crate::source_emitter::{HyperLGeneratedSource, HyperLSourceEmitter};

/// `org.hyperl.PortableEmitter`.
pub struct PortableEmitter;

impl PortableEmitter {
    /// Port of `PortableEmitter.emit`.
    pub fn emit(
        program: &HyperLProgram,
        target: HyperLTarget,
    ) -> anyhow::Result<HyperLGeneratedSource> {
        use anyhow::{bail, ensure};

        if target != HyperLTarget::Metal && target != HyperLTarget::VulkanSpirv {
            return HyperLSourceEmitter::emit(program, target);
        }

        program.validate()?;
        ensure!(
            !program
                .instructions
                .iter()
                .any(|step| step.operation == "sum"),
            "Reduction lowering unavailable"
        );

        let inputs: Vec<String> = program.inputs.iter().cloned().collect();
        let mut names: HashMap<&str, String> = HashMap::new();
        for name in &inputs {
            names.insert(name.as_str(), format!("v_{name}"));
        }
        for step in &program.instructions {
            names.insert(step.output.as_str(), format!("v_{}", step.output));
        }

        let mut source = String::new();

        if target == HyperLTarget::Metal {
            source.push_str("#include <metal_stdlib>\nusing namespace metal;\n");
            let mut args: Vec<String> = inputs
                .iter()
                .enumerate()
                .map(|(i, _)| format!("device const float* input_{i} [[buffer({i})]]"))
                .collect();
            args.push(format!(
                "device float* result [[buffer({})]]",
                inputs.len()
            ));
            args.push(format!(
                "constant uint& n [[buffer({})]]",
                inputs.len() + 1
            ));
            args.push("uint i [[thread_position_in_grid]]".to_string());
            source.push_str(&format!(
                "kernel void hyperl_kernel({}) {{\n  if(i < n) {{\n",
                args.join(", ")
            ));
        } else {
            source.push_str("#version 450\nlayout(local_size_x=64) in;\n");
            for (i, _) in inputs.iter().enumerate() {
                source.push_str(&format!(
                    "layout(std430,binding={i}) readonly buffer In{i} {{ float input_{i}[]; }};\n"
                ));
            }
            source.push_str(&format!(
                "layout(std430,binding={}) writeonly buffer Out {{ float result[]; }};\n",
                inputs.len()
            ));
            source.push_str(
                "layout(push_constant) uniform Size { uint n; };\nvoid main() { uint i=gl_GlobalInvocationID.x; if(i<n) {\n",
            );
        }

        for (i, name) in inputs.iter().enumerate() {
            source.push_str(&format!(
                "float {}=input_{i}[i];\n",
                symbol_of(&names, name)
            ));
        }

        for step in &program.instructions {
            let a = symbol_of(&names, &step.inputs[0]);
            let v = symbol_of(&names, &step.output);
            let expression = match step.operation.as_str() {
                "add" => format!("{a} + {}", symbol_of(&names, &step.inputs[1])),
                "multiply" => format!("{a} * {}", symbol_of(&names, &step.inputs[1])),
                "relu" => format!("({a}>0.0f ? {a} : 0.0f)"),
                _ => bail!("Unsupported operation"),
            };
            source.push_str(&format!(
                "float {v}={expression};\nif(!({v}<=3.402823466e+38f && {v}>=-3.402823466e+38f)){{result[i]={v};return;}}\n"
            ));
        }

        source.push_str(&format!(
            "result[i]={};\n}}}}\n",
            symbol_of(&names, &program.output)
        ));

        let language = if target == HyperLTarget::Metal {
            "Metal Shading Language source"
        } else {
            "Vulkan GLSL compute source (not SPIR-V binary)"
        };

        Ok(HyperLGeneratedSource {
            target,
            language: language.to_string(),
            source,
            device_qualified: false,
        })
    }
}

/// `Map.getValue` — the program is validated, so every name is defined.
fn symbol_of(names: &HashMap<&str, String>, name: &str) -> String {
    names
        .get(name)
        .cloned()
        .unwrap_or_else(|| format!("v_{name}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hyperl_types::HyperLInstruction;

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

    fn reduced() -> HyperLProgram {
        let mut program = program();
        program.instructions.push(HyperLInstruction {
            output: "total".to_string(),
            operation: "sum".to_string(),
            inputs: vec!["positive".to_string()],
        });
        program.output = "total".to_string();
        program
    }

    #[test]
    fn mobile_emission_uses_explicit_bindings_and_never_claims_qualification() {
        let metal = PortableEmitter::emit(&program(), HyperLTarget::Metal).unwrap();
        assert!(metal.source.contains("[[buffer(0)]]"));
        assert!(metal.source.contains("thread_position_in_grid"));
        assert!(!metal.device_qualified);
        assert_eq!(metal.language, "Metal Shading Language source");

        let vulkan = PortableEmitter::emit(&program(), HyperLTarget::VulkanSpirv).unwrap();
        assert!(vulkan.source.contains("#version 450"));
        assert!(vulkan.source.contains("push_constant"));
        assert!(!vulkan.device_qualified);
        assert_eq!(
            vulkan.language,
            "Vulkan GLSL compute source (not SPIR-V binary)"
        );

        for target in [HyperLTarget::Metal, HyperLTarget::VulkanSpirv] {
            let err = PortableEmitter::emit(&reduced(), target)
                .unwrap_err()
                .to_string();
            assert_eq!(err, "Reduction lowering unavailable");
        }
    }

    #[test]
    fn non_mobile_targets_delegate_to_the_source_emitter() {
        let cuda = PortableEmitter::emit(&program(), HyperLTarget::Cuda).unwrap();
        assert_eq!(cuda.language, "CUDA C++");
        assert!(cuda.source.contains("__global__ void hyperl_kernel("));

        let err = PortableEmitter::emit(&program(), HyperLTarget::CpuReference)
            .unwrap_err()
            .to_string();
        assert_eq!(err, "HyperL source emitter unavailable for CPU_REFERENCE");

        let err = PortableEmitter::emit(&reduced(), HyperLTarget::Cuda)
            .unwrap_err()
            .to_string();
        assert_eq!(
            err,
            "HyperL reduction lowering unavailable for this target"
        );
    }

    #[test]
    fn metal_source_is_byte_exact() {
        let source = PortableEmitter::emit(&program(), HyperLTarget::Metal)
            .unwrap()
            .source;
        let expected = concat!(
            "#include <metal_stdlib>\n",
            "using namespace metal;\n",
            "kernel void hyperl_kernel(device const float* input_0 [[buffer(0)]], device const float* input_1 [[buffer(1)]], device float* result [[buffer(2)]], constant uint& n [[buffer(3)]], uint i [[thread_position_in_grid]]) {\n",
            "  if(i < n) {\n",
            "float v_w=input_0[i];\n",
            "float v_x=input_1[i];\n",
            "float v_value=v_x * v_w;\n",
            "if(!(v_value<=3.402823466e+38f && v_value>=-3.402823466e+38f)){result[i]=v_value;return;}\n",
            "float v_positive=(v_value>0.0f ? v_value : 0.0f);\n",
            "if(!(v_positive<=3.402823466e+38f && v_positive>=-3.402823466e+38f)){result[i]=v_positive;return;}\n",
            "result[i]=v_positive;\n",
            "}}\n",
        );
        assert_eq!(source, expected);
    }

    #[test]
    fn vulkan_source_is_byte_exact() {
        let source = PortableEmitter::emit(&program(), HyperLTarget::VulkanSpirv)
            .unwrap()
            .source;
        let expected = concat!(
            "#version 450\n",
            "layout(local_size_x=64) in;\n",
            "layout(std430,binding=0) readonly buffer In0 { float input_0[]; };\n",
            "layout(std430,binding=1) readonly buffer In1 { float input_1[]; };\n",
            "layout(std430,binding=2) writeonly buffer Out { float result[]; };\n",
            "layout(push_constant) uniform Size { uint n; };\n",
            "void main() { uint i=gl_GlobalInvocationID.x; if(i<n) {\n",
            "float v_w=input_0[i];\n",
            "float v_x=input_1[i];\n",
            "float v_value=v_x * v_w;\n",
            "if(!(v_value<=3.402823466e+38f && v_value>=-3.402823466e+38f)){result[i]=v_value;return;}\n",
            "float v_positive=(v_value>0.0f ? v_value : 0.0f);\n",
            "if(!(v_positive<=3.402823466e+38f && v_positive>=-3.402823466e+38f)){result[i]=v_positive;return;}\n",
            "result[i]=v_positive;\n",
            "}}\n",
        );
        assert_eq!(source, expected);
    }
}
