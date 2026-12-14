// SPDX-License-Identifier: LicenseRef-HyperL-Community-1.0
use anyhow::{bail, ensure, Context, Result};
use hyperl_cli::{
    hyperl_types::{contract, HyperLProgram, HyperLTarget},
    portable_emitter::PortableEmitter,
};
use std::{
    env,
    fs::File,
    io::{self, Read, Write},
    path::Path,
};

const USAGE: &str = "hyperl-cli validate PROGRAM.json\nhyperl-cli emit {c99|cuda|hip|metal|opencl|vulkan-glsl} PROGRAM.json\nhyperl-cli run-metal DEVICE PROGRAM.json INPUTS.json";

fn read_bounded(path: &Path, limit: usize) -> Result<Vec<u8>> {
    let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    ensure!(file.metadata()?.is_file(), "choose a regular file");
    let mut data = Vec::new();
    file.take(limit as u64 + 1).read_to_end(&mut data)?;
    ensure!(data.len() <= limit, "file exceeds {limit} bytes");
    Ok(data)
}

fn program(path: &Path) -> Result<HyperLProgram> {
    let program: HyperLProgram =
        serde_json::from_slice(&read_bounded(path, contract::MAX_PROGRAM_CHARS)?)?;
    program.validate()?;
    Ok(program)
}

fn run_metal(device: &str, graph: &HyperLProgram, path: &Path) -> Result<()> {
    use std::{collections::BTreeMap, fs, process::Command};
    let kernel = PortableEmitter::emit(graph, HyperLTarget::Metal)?;
    let inputs: BTreeMap<String, Vec<f32>> =
        serde_json::from_slice(&read_bounded(path, contract::MAX_INPUT_CHARS)?)?;
    ensure!(
        inputs.keys().eq(graph.inputs.iter()),
        "input names must match the program"
    );
    let count = inputs.values().next().context("missing inputs")?.len();
    ensure!(
        (1..=contract::MAX_VECTOR_ELEMENTS as usize).contains(&count),
        "invalid vector length"
    );
    ensure!(
        count * (inputs.len() + graph.instructions.len())
            <= contract::MAX_RETAINED_ELEMENTS as usize,
        "graph exceeds retained-element budget"
    );
    let job = tempfile::tempdir()?;
    fs::write(job.path().join("kernel.metal"), kernel.source)?;
    for (index, values) in inputs.values().enumerate() {
        ensure!(
            values.len() == count && values.iter().all(|v| v.is_finite()),
            "inputs must be equal-length finite FP32 vectors"
        );
        let bytes: Vec<_> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        fs::write(job.path().join(format!("input_{index}.bin")), bytes)?;
    }
    let runner = env::current_exe()?.with_file_name("hyperl-metal");
    let output = Command::new(runner)
        .arg("--run")
        .arg(device)
        .arg(count.to_string())
        .arg(inputs.len().to_string())
        .arg(job.path())
        .output()
        .context("start the installed macOS hyperl-metal runner")?;
    ensure!(
        output.status.success(),
        "Metal runner: {}",
        String::from_utf8_lossy(&output.stderr).trim()
    );
    let receipt: serde_json::Value = serde_json::from_slice(&output.stdout)?;
    ensure!(
        receipt["gpuCompletionConfirmed"] == true && receipt["device"] == device,
        "GPU completion was not confirmed on the selected device"
    );
    let bytes = read_bounded(&job.path().join("result.bin"), count * 4)?;
    ensure!(bytes.len() == count * 4, "incomplete GPU output");
    let values: Vec<_> = bytes
        .chunks_exact(4)
        .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
        .collect();
    ensure!(values.iter().all(|v| v.is_finite()), "nonfinite GPU output");
    println!(
        "{}",
        serde_json::json!({"execution": receipt, "values": values})
    );
    Ok(())
}

fn run() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    match args.as_slice() {
        [help] if help == "--help" => println!("{USAGE}"),
        [op, path] if op == "validate" => {
            let p = program(Path::new(path))?;
            println!(
                "valid {} inputs={} steps={}",
                p.format,
                p.inputs.len(),
                p.instructions.len()
            );
        }
        [op, device, graph, inputs] if op == "run-metal" => {
            run_metal(device, &program(Path::new(graph))?, Path::new(inputs))?;
        }
        [op, target, path] if op == "emit" => {
            let target = match target.as_str() {
                "c99" => HyperLTarget::LlvmCpu,
                "metal" => HyperLTarget::Metal,
                "cuda" => HyperLTarget::Cuda,
                "hip" => HyperLTarget::RocmHip,
                "opencl" => HyperLTarget::OpenclSpirv,
                "vulkan-glsl" => HyperLTarget::VulkanSpirv,
                _ => bail!("{USAGE}"),
            };
            let generated = PortableEmitter::emit(&program(Path::new(path))?, target)?;
            io::stdout().lock().write_all(generated.source.as_bytes())?;
        }
        _ => bail!("{USAGE}"),
    }
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("{error:#}");
        std::process::exit(1);
    }
}
