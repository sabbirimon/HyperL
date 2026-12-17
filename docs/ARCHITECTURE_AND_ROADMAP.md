# HyperL native compute SDK roadmap and next-agent handoff

## Vector programming and pairing · 17 December 2026

Start with the [current delivery review](STATUS_AND_GAPS.md) for updated acceptance criteria. The CPU reference replay now covers all three square fixtures. A [Python kernel](PROGRAMMING_AND_DIAGNOSTICS.md) can run on one target or be divided between two local backends. Next qualify physical accelerator pairs, explicit buffer lifetimes, cancellation and recovery under pressure. Keep the measured single-device path available when transfer costs dominate.

## Memory safeguards · 17 December 2026

[Device margins, bounded projection storage and HBM admission](MEMORY.md) are in the local native source. [Validation](VALIDATION.md) includes the small Mac and Android pair test. Next steps include testing the HBM policy on known HBM hardware, validating Windows at runtime, and coordinating reservations between independent supervisors.

[Mac and AQUOS R7 results](R7_MAC_QUALIFICATION.md) cover reusable Metal and Vulkan projections, CPU comparisons and five verified USB split jobs. The 256-square job finished sooner on the Mac alone. These changes are in source after Studio 2026.12.16.



## Execution plan · 16 December 2026

1. Capture repeatable 16, 64 and 256 square F32 fixtures on the current binary with an independent reference digest. Include cold startup and warm trials. Record compiler, worker count and exact named devices.
2. The current Metal path requests a device, uploads weights and compiles a pipeline per projection. Add bounded reuse for repeated dispatch of the same immutable inputs, with cancellation before submission and after readback. Exercise both local GPUs and verify every result. Keep CPU auto and explicit GPU contracts.
3. Remove Studio’s CPU-only benchmark restriction when the native benchmark supports explicit adapters. Recommend a target using measured costs for the actual shape and repetition count. Keep model generation separate.
4. Follow with a versioned reconnectable worker and real model parity evidence. No GPU inference claim follows from a projection result.

## Four portable desktop builds · 16 December 2026

[Studio downloads and runtime requirements](STUDIO_RELEASE.md) cover Windows x64, Linux x64, Apple silicon and Intel Mac. Both GitHub release inventories have seven identical files, including checksums. The Studio archives contain the pinned CPU server, GGUF and both optional Python imports. A fresh Intel Mac extraction returned a CPU reply and loaded the two imports. Check the [release pipeline](https://github.com/sabbirimon/HyperL/actions/runs/49679321616) for assembly evidence.

For the next release, rebuild the Linux runtime on the oldest supported glibc, set a deliberate minimum Apple deployment target, test both minimum OS versions, sign with trusted publisher identities and qualify the SDK on non-Intel hosts. No change to ROCm validation status.

Updated 14 December 2026 against the [native SDK preview](https://github.com/sabbirimon/HyperL/releases/tag/native-sdk-2026.12.14). HyperL owns the compute runtime, graph compiler, SDK and numerical evidence. MeshLit owns chat, consent, enrollment and user-facing orchestration.

## Progress in the published preview

The extracted Intel Mac kit ran its C, C++20 and optional Goose consumer examples. The Rust SDK port passed 81 library tests. A Metal multiply/ReLU graph returned 0, 6 and 12 on Intel UHD Graphics 630 and AMD Radeon Pro 560X. The Android artifact exercises CPU compute. The compiler can emit source for additional GPU targets. Each target needs its own execution receipt. [SDK guide](NATIVE_SDK.md) · [Measured CPU and GPU evidence](evidence/native-sdk-intel-macos-2026-12-14.json)

## Future work and acceptance queue

| Priority | Task | Evidence required to close it |
| --- | --- | --- |
| 1 | Establish a reproducible reference before changing execution. | Replay the pinned 16, 64 and 256 square SafeTensors fixtures. Record weights and input hashes, worker count, device, compiler, setup, warm median/p95, cold process latency and output digest. |
| 2 | Add a resident worker with cancel, reconnect, buffer reuse and bounded memory. Compare pipes or sockets before adding shared-memory transport. | Compare resident and fresh-process runs on identical fixtures. Interrupt a job, restart the worker and reject a stale request. Record peak memory, transfer cost and reference error. |
| 3 | Qualify numerical parity on real models and packed formats. | Compare tensors and logits to an FP32 reference. Publish maximum error, cosine distance, KL divergence and top-token agreement across several sequences. Separately test LittleBit and LittleBit‑2 in the appropriate licensed tree. |
| 4 | Qualify compute targets and SDK consumers. | Run the same reference workload on named CUDA, Vulkan, DX12, ARM and Metal devices as available. Collect driver/compiler versions, synchronization and transfer times. Test C/C++ ABI compatibility from a clean external project. |
| 5 | Evaluate Goose for a real extension workload. | Build with pinned Goose and native C/Rust alternatives on x86 and ARM. Compare correctness, p50/p95 end-to-end latency, peak memory and distribution size. Keep the normal SDK usable without Goose. |
| 6 | Integrate MeshLit with a versioned worker protocol and staged model placement. | Start with one desktop and one phone, first a routed job and then a split decode. Record memory admission, layer assignment, transport latency and failure recovery. Repeat on three devices before qualifying distributed or speculative decoding. |
| 7 | Expand release qualification. | Rebuild on clean target hosts, run extracted consumers, compare archive checksums, verify unsupported adapters surface actionable errors and attach physical Android evidence. |

## AMD ROCm qualification

ROCm is the planned AMD Linux execution path under priority 4. It gives HyperL a way to run migrated CUDA kernels and evaluate AMD’s optimized math libraries while keeping the existing SDK interface. On 14 December 2026, HyperL’s bundled HIPIFY translated `examples/cuda/add.cu` using `--for-stack rocm`. Its report recorded `compiledForDevice: false` and `hardwareExecuted: false`. The Radeon Pro 560X results in the Studio audit used Metal. [Migration guide](CUDA_MIGRATION.md) · [AMD ROCm compatibility matrix](https://rocm.docs.amd.com/en/latest/compatibility/compatibility-matrix.html)

1. **First hardware run.** Select one available AMD Linux machine from the compatibility matrix. MI300X or MI355X are candidates. Pin the supported GPU, OS, driver and ROCm toolchain. Translate the add fixture, compile it with `hipcc` and a small host runner, then dispatch it through HIP. Check 137 results against the CPU and verify the 55 trailing guard values. Record the device target, compiler version, fixture digest and results.
2. **HyperL SDK integration.** Once that run passes, implement an optional HIP execution backend for the same add operation through the public SDK. Exercise device selection, allocation, copies, dispatch, synchronization and cleanup from a clean C/C++ client. With no compatible device, an explicit ROCm request should report the backend as unavailable. Then qualify one FP32 matrix multiplication through rocBLAS against the CPU reference.
3. **Performance and coverage.** Measure cold startup, transfers, warm kernel time and end-to-end median/p95 on the pinned workloads. A CUDA comparison needs the same shapes, precision, correctness tolerance, warm-up and transfer accounting on named NVIDIA hardware. Record each GPU and workload separately. Framework integration and additional AMD devices have their own acceptance tests.

## Start here next session

The [packaged Studio audit](VALIDATION.md#packaged-studio-audit--14-december-2026) covers offline CPU generation, desktop projection and the translated add kernel on two Mac GPUs. Keep these as release regression checks. Physical Android GPU execution, other GPU backends, multi-host recovery and matched model-level accuracy or speed comparisons remain open.

Reproduce priority 1 using the [native engine guide](NATIVE_ENGINE.md) and the committed evidence file. Save a fresh results file with toolchain, host and fixture identifiers. If the baseline matches, implement the smallest resident-worker request and compare it with the same CLI operation. Keep process startup, projection latency and end-to-end model decoding as separate measurements. The blueprint's microsecond IPC and projected speedup are research targets.

When a gate passes, add a dated result to [Validation](VALIDATION.md) and update this queue with the source revision, artifact and remaining hardware gaps. [Build and test](BUILD_AND_TEST.md) · [CUDA migration](CUDA_MIGRATION.md) · [Product guide](https://imon.com.bd/hyperl/)
