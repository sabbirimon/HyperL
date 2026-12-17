# Build, test and package HyperL

## Guarded Rust tests

Use a virtual environment with Python 3.12 and psutil 7.2.2. Run these from the checkout root.

```sh
python -m pip install psutil==7.2.2
python scripts/test_guard_memory.py
python scripts/guard_memory.py -- cargo test --locked --manifest-path crates/hyperl-memory/Cargo.toml
python scripts/guard_memory.py -- cargo test --locked --manifest-path crates/hyperl-cli/Cargo.toml
```

The supervisor samples the process tree every 150 ms. Its default ceiling is the smallest of 2 GiB, one quarter of detected memory and half of available headroom above the device reserve. It limits parallel builds and tests, warns at 80% of the job limit, and stops the launched job on excessive growth, system pressure, lost observations or timeout. Use `--seconds 600`, `--mib 1024` or `--log report.jsonl` before the separator. Exit 125 signals a guard error or stop. Each supervisor covers its own job tree. Avoid starting multiple independent builds on a low-memory host. The Rust CLI unit-test binary also caps its own live Rust allocations at 512 MiB. Direct Cargo runs bypass the external supervisor, including its swap and timeout checks.

Run the native engine with `python scripts/guard_memory.py -- cargo test --locked --features gpu --manifest-path engine/Cargo.toml`. See [device policy](MEMORY.md) for margins and storage options.

## Four portable desktop builds · 16 December 2026

[Studio downloads and runtime requirements](STUDIO_RELEASE.md) cover Windows x64, Linux x64, Apple silicon and Intel Mac. Both GitHub release inventories have seven identical files, including checksums. The Studio archives contain the pinned CPU server, GGUF and both optional Python imports. A fresh Intel Mac extraction returned a CPU reply and loaded the two imports. Check the [release pipeline](https://github.com/sabbirimon/HyperL/actions/runs/49679321616) for assembly evidence.

For the next release, rebuild the Linux runtime on the oldest supported glibc, set a deliberate minimum Apple deployment target, test both minimum OS versions, sign with trusted publisher identities and qualify the SDK on non-Intel hosts. No change to ROCm validation status.

See the [native SDK guide](NATIVE_SDK.md) for the installable developer kit, compiler targets and optional Goose example.

## Native engine and desktop baseline · 14 December 2026

From the repository root, build the executable that the desktop application launches.

```sh
cargo build --release --locked --features gpu --manifest-path engine/Cargo.toml
cargo test --locked --features gpu --manifest-path engine/Cargo.toml
HYPERL_ENGINE="$PWD/engine/target/release/hyperl-engine" python3 -m unittest discover -s studio -p 'test_*.py'
python3 studio/hyperl_studio.py
```

The Tk integration test needs Tk and a desktop session. GPU adapter enumeration and physical projection execution are distinct checks. See the [measurement plan](NATIVE_PERFORMANCE_ARCHITECTURE.md).

[CUDA migration and accelerator support](CUDA_MIGRATION.md) includes target-specific qualification commands. Run `python scripts/test_cuda_migrate.py` for translator regression tests.


For the full desktop preview, CI builds the pinned llama.cpp CPU server and packages Studio with its UI runtime and verified Qwen2.5 0.5B weights. Each host runs the extracted launcher with `--local-check`. For Android, run `python3 scripts/package_android_cpu.py "$ANDROID_HOME" HyperL-unsigned.apk` with Android 36, build-tools 37.0.0 and NDK 28.2.13676358. Sign a development copy with apksigner. The APK includes native CPU libraries for ARM64, ARMv7 with NEON, x86, x86-64 and experimental RISC-V 64. The first four target Android API 26 and RISC-V uses the NDK API 35 sysroot. The diagnostic checks 32 native matrix-vector products. The native engine test executable passed all 92 checks on ARM64 and ARMv7 on a Samsung phone and on ARM64 on the Sharp A202SH. The RISC-V library has been cross-compiled only. An ARM64 A202SH running Android API 34 passed the check with eight CPUs visible to the process.

## Native redesign build

Use the standalone Rust and C build commands below for this branch. Sections about Gradle or the desktop installer describe earlier releases.

```sh
cargo test --locked --features gpu --manifest-path engine/Cargo.toml
cargo test --manifest-path crates/hyperl/Cargo.toml
cmake -S . -B build/native -DCMAKE_BUILD_TYPE=Release
cmake --build build/native --config Release
ctest --test-dir build/native -C Release --output-on-failure
python3 scripts/generate_contract.py --check
XLA_FLAGS=--xla_force_host_platform_device_count=4 python3 -m unittest discover -s scripts -p 'test_*.py' -v
```

With the pinned compiler dependencies on Linux, set `HYPERL_TEST_IREE=1` for the IREE CPU execution test. Use an exact `HYPERL_GPU_ADAPTER` and filter the Rust tests with `physical_gpu_projection -- --ignored --nocapture` for actual GPU qualification.


Updated 2026-10-24. Work from the standalone HyperL checkout. This runbook does not
build Meshlit. Maintained JDK 17+ (locally 21), CMake 3.20+, C99 compiler and Python
3.10+ are the base prerequisites. First dependency resolution needs network access.

## Standard validation

```sh
./gradlew --no-daemon test installDist distZip distTar
cmake -S . -B build/native -DCMAKE_BUILD_TYPE=Release
cmake --build build/native --config Release
ctest --test-dir build/native -C Release --output-on-failure
python3 -m unittest discover -s scripts -p 'test_*.py' -v
git diff --check
```

Use `gradlew.bat` on Windows. Record passes, skips and actual hardware separately.
CTest's Metal discovery case is not GPU execution. Quantum SDK doubles are not live
provider acceptance. Optional OpenCL/Metal targets may be unavailable on a CI host.
Do not edit compiled source while a validation run is in flight.

## Focused loops

```sh
./gradlew test --tests '*HyperLHashesTest' --stacktrace
python3 -m unittest discover -s scripts -p 'test_quantum*.py' -v
build/install/hyperl/bin/hyperl run examples/elementwise.json examples/inputs.json
build/install/hyperl/bin/hyperl shard-plan examples/sharding-request.json 50000
```

See [troubleshooting](TROUBLESHOOTING.md) for failure triage. Run changed contracts,
then the standard gate before shipping; repeating unrelated hardware tests does
not improve evidence for a documentation-only change.

## Outputs and platform qualification

| Output | Location / procedure |
|---|---|
| CLI/workbench | `build/install/hyperl/` |
| Portable ZIP/TAR | `build/distributions/` |
| Native libraries | `build/native/`, or configuration subdirectory on Windows |
| Python source | `python/hyperl/`; explicit native loading, no automatic binary download |
| Desktop installers | [Installer workflow](DESKTOP_INSTALLERS.md), per-platform bundled runtime |
| Android CPU probe | `./gradlew -p android/probe assembleDebug lintDebug`; [guide](ANDROID_CROSS_PLATFORM_PROBE.md) |
| Android GPU runner | Separate [Vulkan build/test](ANDROID_VULKAN.md) |

Check free disk space before packaging. Generated outputs, models, private tokens,
keys and raw private device reports do not belong in commits. Preserve prior release
assets; a GitHub push is not a release, installer signature or deployed service.

## Shipping checklist

1. Freeze source and record `git rev-parse HEAD` plus the pending diff.
2. Run required checks and document failure fixes and unavailable targets.
3. Verify doc links, examples, version labels, licensing/provenance and secret exclusion.
4. Commit explicit intended paths and push the working branch without rewriting history.
5. Check CI for that exact commit; old green runs do not qualify new source.
6. Tag/publish only as an explicit release action after its gates. Do not claim alpha.6
   installers published while the release remains alpha.5.

See progress (archived), [validation](VALIDATION.md) and
agent backlog (archived) for current state.

## November 24 native runtime and candidate editing

For a sharded SafeTensors model, pass the model.safetensors.index.json file or the package directory to model-adapter inspect. Keep every referenced shard, the config and the tokenizer together. Native CPU execution uses the caller as one worker and retries a temporarily unavailable worker allocation with a single-thread pass.
