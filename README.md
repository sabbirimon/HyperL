<h1><img src="docs/assets/hyperl-logo.svg" alt="" width="58" height="58" align="absmiddle"> HyperL™</h1>

HyperL is a standalone compute engine and workbench. Its public native CPU release runs a matrix projection from a local SafeTensors file. The planner accepts a byte budget and worker count. Meshlit is a separate chat application that can use HyperL as a client.

[Native CPU downloads](https://github.com/sabbirimon/HyperL/releases/tag/engine-v0.2.1) · [Illustrated guide and benchmarks](https://imon.com.bd/hyperl/) · [Studio downloads](https://github.com/sabbirimon/HyperL/releases/tag/v0.1.0-alpha.6) · [Validation](docs/VALIDATION.md)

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

**Desktop Studio.** The alpha.6 release includes Linux x64, macOS ARM64 and Windows x64 archives. Download the archive for your system and compare its SHA-256 with the published checksums before extracting it. [Studio downloads and checksums](https://github.com/sabbirimon/HyperL/releases/tag/v0.1.0-alpha.6)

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
