<h1><img src="docs/assets/hyperl-logo.svg" alt="" width="58" height="58" align="absmiddle"> HyperL™ · Native CPU and GPU compute SDK</h1>

HyperL is a native compute engine and SDK for tensor workloads. Its Rust engine runs CPU matrix projections from local SafeTensors files, with configurable memory and worker limits. HyperL Studio also supports CUDA source migration. Apple Metal execution has been tested on Intel and AMD GPUs, and AMD ROCm hardware qualification is planned for Linux.

## Download HyperL Studio · 16 December 2026

**[Windows x64](https://github.com/sabbirimon/HyperL/releases/download/studio-2026.12.16/HyperL-Studio-Windows-X64.zip) · [Linux x64 (glibc 2.43+)](https://github.com/sabbirimon/HyperL/releases/download/studio-2026.12.16/HyperL-Studio-Linux-X64.zip) · [Mac · Apple silicon (macOS 26+)](https://github.com/sabbirimon/HyperL/releases/download/studio-2026.12.16/HyperL-Studio-macOS-ARM64.zip) · [Mac · Intel](https://github.com/sabbirimon/HyperL/releases/download/studio-2026.12.16/HyperL-Studio-macOS-Intel.zip)**

Extract the entire ZIP. Start **HyperL-Studio.exe** on Windows or **./HyperL-Studio** on Linux and macOS. The native engine, Qwen model and CPU inference server work offline. Run `--local-check` to test generation. The [separate C/C++ SDK archive for Intel macOS](https://github.com/sabbirimon/HyperL/releases/download/studio-2026.12.16/HyperL-native-SDK-macOS-Intel.tar.gz) includes C and C++ examples and a Metal test.

[Release notes and other platforms](https://github.com/sabbirimon/HyperL/releases/tag/studio-2026.12.16) · [SHA-256 checksums](https://github.com/sabbirimon/HyperL/releases/download/studio-2026.12.16/SHA256SUMS.txt)  
These portable desktop builds have no publisher signature or Apple notarization. Earlier preview and extension instructions below apply to their listed versions.

## HyperL GPU benchmarks on macOS and Android

[Read the CPU, Metal and Vulkan results](https://github.com/sabbirimon/HyperL/blob/a79acab846fa7ecee97a66c3090bf355ba28e5b5/docs/R7_MAC_QUALIFICATION.md). The development engine reuses GPU resources and measures the setup cost before recommending a device. All five Mac and SHARP AQUOS R7 split projections matched the reference. The Mac alone finished this small workload sooner. These results cover preview source after the downloads above.

## GPU test results and CUDA migration status · 14 December 2026

| Capability | Verified result |
| --- | --- |
| **Native SDK and offline Studio** | The extracted Intel Mac SDK ran C, C++20 and Goose examples. Studio generated a reply offline using its bundled CPU model. [SDK and Studio downloads](https://github.com/sabbirimon/HyperL/releases/tag/studio-2026.12.16) · [SDK guide](https://github.com/sabbirimon/HyperL/blob/feature/native-mlir-engine/docs/NATIVE_SDK.md) |
| **CUDA sample translated to Metal** | The generated addition kernel produced all 137 expected sums and preserved 55 guard values on both an Intel UHD Graphics 630 and an AMD Radeon Pro 560X. [Packaged Studio audit](https://github.com/sabbirimon/HyperL/blob/feature/native-mlir-engine/docs/VALIDATION.md#packaged-studio-audit--14-december-2026) |
| **AMD ROCm / HIP** | HyperL translated the same CUDA sample to HIP source. Compiling and running it on a supported AMD Linux GPU is the next ROCm milestone. [ROCm qualification plan](https://github.com/sabbirimon/HyperL/blob/feature/native-mlir-engine/docs/ARCHITECTURE_AND_ROADMAP.md#amd-rocm-qualification) |

**What comes next.** Reproduce the 16, 64 and 256 square projection benchmarks before implementing a persistent worker. Record output hashes and cold and warm timings so the worker can be compared on the same inputs. [Implementation roadmap](https://github.com/sabbirimon/HyperL/blob/feature/native-mlir-engine/docs/ARCHITECTURE_AND_ROADMAP.md#start-here-next-session) · [Product guide](https://imon.com.bd/hyperl/)


[Native CPU downloads](https://github.com/sabbirimon/HyperL/releases/tag/engine-v0.2.1) · [Illustrated guide and benchmarks](https://imon.com.bd/hyperl/) · [Studio downloads](https://github.com/sabbirimon/HyperL/releases/tag/studio-2026.12.16) · [Validation](docs/VALIDATION.md)

## Run your first CPU projection

1. Download the **0.2.1** ZIP for macOS Apple Silicon, macOS Intel, Windows x64 or Linux x64. Compare its SHA-256 with the matching filename in the release’s `SHA256SUMS.txt`. Use `shasum -a 256 FILE` on macOS, `sha256sum FILE` on Linux or `Get-FileHash FILE -Algorithm SHA256` in PowerShell. Extract the archive into a writable directory.
2. Save the [184-byte example fixture](https://imon.com.bd/hyperl/projection-example.safetensors) beside the executable. It contains the FP32 input matrix `x = [[1,2],[3,4]]` and BF16 weights `w = [[2,-1],[0.5,1]]`.
3. Run the commands below from that directory. The planner and executor receive the same input digest, tensor names, 64 MiB byte budget and one CPU worker.

```sh
./hyperl-engine --version
./hyperl-engine processors
SHA=2b4d4e37035caf306489f019b32f75d6fbaf54bca816258a207336fc65a429d4
./hyperl-engine plan projection-example.safetensors "$SHA" x w 67108864 1
./hyperl-engine project projection-example.safetensors "$SHA" x w 67108864 1 result.safetensors
```

On Windows, use `.\hyperl-engine.exe` and assign the quoted digest to `$SHA`. The first command reports `hyperl-engine 0.2.1`. The plan reports 16 output bytes. Each input row is multiplied by each weight row, so the output matrix is `[[0,2.5],[2,5.5]]`. Use a new output filename for a repeat run. The binary needs no Python installation. [Windows commands and fixture](https://imon.com.bd/hyperl/#start) · [Release contract](docs/PUBLIC_NATIVE_ENGINE.md)

## When to use the native engine

| Application | What to do | Trade-off |
| --- | --- | --- |
| Check an export | Pin the input digest and compare a small layer projection with a reference matrix. | This checks that layer and fixture. Overall model quality needs a representative evaluation set. |
| Fit a memory budget | Run `plan` on the real file and selected tensors before writing a result. | Memory admission and elapsed time answer different questions. Measure both on your target machine. |
| Reproduce a CPU calculation | Give collaborators the same archive version, weights, tensor names and worker count. | The 0.2.1 archives target four OS/architecture combinations and execute projections on CPU. |

**Performance on one host.** On an Intel Core i9-9880H running macOS 15.8.3, median complete CLI times for square projections of width 16, 64 and 256 were **34.7, 35.4 and 58.2 ms**. The test ran 20 measured calls per size after two warm-ups, with one worker and BF16 identity weights. Timing includes process launch, reading inputs and writing output. Every result matched its FP32 reference byte for byte. [Latency chart and method](https://imon.com.bd/hyperl/#benchmarks) · [Raw samples](https://imon.com.bd/hyperl/benchmark.json) · [Repeat the benchmark](https://imon.com.bd/hyperl/benchmark.py)

### Future applications

- **Model publishing.** An exporter could run reference projections on each converted checkpoint before releasing it. A useful gate would include representative real layers, precision tolerances and test cases for each architecture.
- **Device placement.** A scheduler could choose between keeping a projection local and splitting it across available processors. It would need measured transfer, execution and recovery costs for each device pair.
- **Training diagnostics.** A training system could replay selected forward projections to locate where a low-precision export diverges. Full training also needs backward passes, an optimizer and checkpoint management.

## Studio and the classic CLI

**Desktop Studio** uses portable archives. [Download Studio and its checksums](https://github.com/sabbirimon/HyperL/releases/tag/studio-2026.12.16). Verify the matching SHA-256 before extracting to a new folder. Keep your previous folder until the new build passes the [offline and SDK checks](docs/USER_GUIDE.md#check-studio-and-the-intel-mac-sdk).

**Classic CLI.** To run the vector example below, use the alpha.5 CLI distribution and Java 17 or later. From the extracted directory, run these commands on Linux or macOS. [CLI archives](https://github.com/sabbirimon/HyperL/releases/tag/v0.1.0-alpha.5)

```sh
bin/hyperl capabilities
bin/hyperl run examples/elementwise.json examples/inputs.json
```

On Windows, run `bin\hyperl.bat` in place of `bin/hyperl`. The sample multiplies two vectors and applies ReLU. Its expected output is `[0, 6, 12]`. [Installation and programming guide](docs/USER_GUIDE.md)

## Choose an execution path

| If you want to… | Start here |
| --- | --- |
| Write and check a bounded program | Run the CPU reference, inspect memory admission and compare outputs against a known example. [Programming guide](docs/PROGRAMMING_GUIDE.md) |
| Use HyperL from Python or C | Load the C ABI preview or pass supported arrays through the NumPy and PyTorch bridges. [Library interoperability](docs/LIBRARY_INTEROPERABILITY.md) |
| Work with model weights | Use the released CPU engine for bounded projections. The experimental native branch also documents selected wgpu paths. [Native engine contracts](https://github.com/sabbirimon/HyperL/blob/feature/native-mlir-engine/docs/NATIVE_ENGINE.md) |
| Split a vector workload | Inspect candidate ranges with `shard-plan`. Use `distributed-run` for authenticated dispatch and checked results. [Distributed execution](docs/DISTRIBUTED_EXECUTION.md) |
| Evaluate a GPU | Check the exact workload, driver, precision and device already exercised. [Platform qualifications](docs/PLATFORMS.md) |
| Protect local data | Stream bounded encrypted chunks and verify artifact signatures using your own trusted keys. [Dataset format](docs/DATASET_FORMAT.md) · [Cryptography](docs/CRYPTOGRAPHY.md) |

## Hardware support and potential targets

| Hardware | Status | What you can rely on |
| --- | --- | --- |
| CPU on macOS, Windows and Linux | Released in 0.2.1 | CPU projection archives for macOS ARM64 and x64, Windows x64 and Linux x64. Each archive has its own executable smoke-test receipt. |
| Intel UHD 630 + AMD Radeon Pro 560X + Qualcomm Adreno 730 | Measured experiment | Two Metal GPUs and one Android Vulkan GPU computed 86, 85 and 85 rows of one attention projection. Peak absolute error was 1.90 × 10⁻⁶. |
| Galaxy A20s / Adreno 506 | Measured Android probe | A separate Vulkan qualification runner passed 11 outputs and two expected rejections. The public Android probe has its own build and workload. |
| NVIDIA CUDA / Tensor Cores, AMD ROCm, Apple GPU / ANE and mobile NPUs | Potential backend work | Each path needs a vendor runtime, operation and precision coverage, a real device run, and measurements that include data movement. |
| Cloud TPUs, FPGAs, RISC-V and embedded targets | Potential ports | A TPU or FPGA needs a compiler or device bridge. A CPU port needs ABI and numerical checks. No release archive above targets these platforms. |

### Productivity compared with mainstream runtimes

**Where HyperL saves work.** For a reproducible CPU projection, distribute one executable, one digest and the tensor names. A colleague can plan memory and check the same output on another supported OS without writing a kernel or setting up a GPU toolchain.

**When CUDA or a vendor runtime fits.** For sustained dense matrix multiplication on NVIDIA GPUs, cuBLAS provides tuned routines and configurable GEMM algorithms. Apple MLX offers array operations and automatic differentiation for model development. HyperL’s released CPU CLI covers a narrower, file-based projection workflow.

**How to compare fairly.** For developer effort, record clean-install time, steps to the first verified result and code changed for a second platform. For runtime, match matrix sizes, dtypes and numerical tolerances. Report cold end-to-end latency, warmed compute time and transfer costs separately. The published CPU timings contain no matched CUDA run.

[Platform qualification matrix](https://github.com/sabbirimon/HyperL/blob/engine-v0.2.1/docs/PLATFORMS.md) · [Three-GPU experiment](https://github.com/sabbirimon/HyperL/blob/engine-v0.2.1/docs/evidence/intel-amd-adreno-projection-2026-11-24.json) · [NVIDIA cuBLAS](https://docs.nvidia.com/cuda/cublas/) · [Apple MLX](https://ml-explore.github.io/mlx/build/html/index.html)

## Hardware results

![256 attention-weight rows distributed across Intel UHD 630, AMD Radeon Pro 560X and Adreno 730 GPUs](docs/assets/projection-row-split.png)

Two GPUs in an Intel Mac and one GPU in an Android phone computed different rows of the same Qwen2.5 1.5B attention projection. The Intel UHD 630 handled 86 rows, the Radeon Pro 560X handled 85 and the Adreno 730 handled 85. Each row used 1,536 FP32 inputs. The maximum absolute error against the reference was 1.90 × 10⁻⁶. This experiment measured one projection. End-to-end token generation across these GPUs is still unverified. [Measurement record](docs/evidence/intel-amd-adreno-projection-2026-11-24.json)

In a separate CPU experiment, a Samsung phone and a Mac each computed half of a 32,768-element vector. The complete verified run took a median of 180.842 ms over USB and 235.587 ms over Wi-Fi. The local Android reference finished sooner on this workload. [Reproducer and timings](docs/ANDROID_CROSS_PLATFORM_PROBE.md)

## Build, test and contribute

For the released native engine, use the Rust toolchain from the repository root.

```sh
cargo build --release --locked --manifest-path engine/Cargo.toml
cargo test --release --locked --manifest-path engine/Cargo.toml
```

For the classic workbench on this branch, use the Gradle wrapper. Build and test the C runtime separately with CMake.

```sh
./gradlew --no-daemon test installDist
cmake -S . -B build/native -DCMAKE_BUILD_TYPE=Release
cmake --build build/native --config Release
ctest --test-dir build/native -C Release --output-on-failure
```

On Windows use `gradlew.bat`. For a hardware report, include the source revision, workload, device and driver, expected and observed results, and elapsed time including transfers. Failed runs also help maintainers establish support boundaries. [Build and test](docs/BUILD_AND_TEST.md) · [Report a result](docs/TEST_REPORTING.md) · [Troubleshooting](docs/TROUBLESHOOTING.md)

## About HyperL™ and commercial licensing

Created by **Sabbir Hassan Imon (IMON)**. HyperL is an independent project. Meshlit is a separate client project. [Meshlit](https://github.com/sabbirimon/meshlit) · [Documentation index](docs/README.md)

Newly covered work uses the HyperL Community and Enterprise License 1.0. Personal, developer and research use is free, as is qualifying small-business production. Enterprise production terms include a six-calendar-month trial for groups meeting the revenue, budget or employee threshold. Published releases through alpha.5 and earlier Apache-covered code retain their Apache 2.0 grants. [License](LICENSE) · [Eligibility and examples](docs/LICENSING.md) · [License history](docs/LICENSE_HISTORY.md) · [Third-party notices](NOTICE)

For commercial licensing inquiries, including proposed royalty arrangements, contact the maintainer. Any payment terms require a separate written agreement. [Commercial terms and contact](docs/LICENSING.md)
