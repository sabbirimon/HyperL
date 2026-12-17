// SPDX-License-Identifier: LicenseRef-HyperL-Community-1.0
use anyhow::{bail, ensure, Context, Result};
use hyperl_cli::{
    hyperl_types::{contract, HyperLProgram, HyperLTarget},
    portable_emitter::PortableEmitter,
    read_bounded,
};
use std::{
    env,
    io::{self, Write},
    path::Path,
};

const USAGE: &str = "hyperl-cli memory\nhyperl-cli validate PROGRAM.json\nhyperl-cli emit {c99|cuda|hip|metal|opencl|vulkan-glsl} PROGRAM.json\nhyperl-cli run-metal DEVICE PROGRAM.json INPUTS.json";

fn program(path: &Path) -> Result<HyperLProgram> {
    let program: HyperLProgram =
        serde_json::from_slice(&read_bounded(path, contract::MAX_PROGRAM_CHARS)?)?;
    program.validate()?;
    Ok(program)
}

fn run_metal(device: &str, graph: &HyperLProgram, path: &Path) -> Result<()> {
    use std::{collections::BTreeMap, fs, process::Command};
    let _buffers = hyperl_memory::reserve(96 * hyperl_memory::MIB)?;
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
    hyperl_memory::disk_check(job.path(), 16 * hyperl_memory::MIB)?;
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
    // The helper cannot make the parent collect unbounded output in RAM.
    let receipt_file = tempfile::tempfile()?;
    let errors = tempfile::tempfile()?;
    let mut child = Command::new(runner)
        .arg("--run")
        .arg(device)
        .arg(count.to_string())
        .arg(inputs.len().to_string())
        .arg(job.path())
        .stdout(receipt_file.try_clone()?)
        .stderr(errors.try_clone()?)
        .spawn()
        .context("start the installed macOS hyperl-metal runner")?;
    let start = std::time::Instant::now();
    let status = loop {
        if let Some(status) = child.try_wait()? {
            break status;
        }
        let check = || -> Result<()> {
            hyperl_memory::check(16 * hyperl_memory::MIB)?;
            ensure!(start.elapsed().as_secs() < 60, "Metal helper timed out");
            ensure!(
                receipt_file.metadata()?.len() <= 65536 && errors.metadata()?.len() <= 65536,
                "Metal runner output exceeded 64 KiB"
            );
            Ok(())
        };
        if let Err(error) = check() {
            let _ = child.kill();
            let _ = child.wait();
            return Err(error);
        }
        std::thread::sleep(std::time::Duration::from_millis(100));
    };
    fn bounded_output(mut file: std::fs::File) -> Result<Vec<u8>> {
        use std::io::{Read, Seek};
        file.rewind()?;
        let mut bytes = Vec::new();
        file.take(65537).read_to_end(&mut bytes)?;
        ensure!(bytes.len() <= 65536, "Metal runner output exceeded 64 KiB");
        Ok(bytes)
    }
    ensure!(
        status.success(),
        "Metal runner: {}",
        String::from_utf8_lossy(&bounded_output(errors)?).trim()
    );
    let receipt: serde_json::Value = serde_json::from_slice(&bounded_output(receipt_file)?)?;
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
    if args.as_slice() == ["memory"] {
        let s = hyperl_memory::snapshot()?;
        println!("{}", s.report());
        return Ok(());
    }
    if args.as_slice() != ["--help"] {
        hyperl_memory::check(8 * hyperl_memory::MIB)?;
    }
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
