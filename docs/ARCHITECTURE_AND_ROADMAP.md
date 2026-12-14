# HyperL native compute SDK roadmap and next-agent handoff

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

## Start here next session

The [packaged Studio audit](VALIDATION.md#packaged-studio-audit--14-december-2026) covers offline CPU generation, desktop projection and the translated add kernel on two Mac GPUs. Keep these as release regression checks. Physical Android GPU execution, other GPU backends, multi-host recovery and matched model-level accuracy or speed comparisons remain open.

Reproduce priority 1 using the [native engine guide](NATIVE_ENGINE.md) and the committed evidence file. Save a fresh results file with toolchain, host and fixture identifiers. If the baseline matches, implement the smallest resident-worker request and compare it with the same CLI operation. Keep process startup, projection latency and end-to-end model decoding as separate measurements. The blueprint's microsecond IPC and projected speedup are research targets.

When a gate passes, add a dated result to [Validation](VALIDATION.md) and update this queue with the source revision, artifact and remaining hardware gaps. [Build and test](BUILD_AND_TEST.md) · [CUDA migration](CUDA_MIGRATION.md) · [Product guide](https://imon.com.bd/hyperl/)
