# HyperL delivery review · 17 December 2026

**Goal** — Let a developer write a small kernel, test it on CPU, choose one or two compute backends and understand the cost and result. Use familiar concepts from accelerator programming. Preserve explicit device selection, failure reporting and numerical checks across vendors. A CUDA source emitter, a framework adapter and a native GPU runtime provide different levels of support.

This review reconciles earlier native-core, portable GPU, quantization, edge, security and workbench milestones with the current source. It separates proof from plans. A release containing these source changes still requires build and platform qualification.

## What changed and what remains

| Area | Demonstrated scope | Next evidence needed |
| --- | --- | --- |
| Native core | Installed C/C++ consumers, bounded vector ABI, CPU projection, Rust graph validation and source emission. | Freeze compatibility tests across two SDK versions, clean consumer builds, numerical errors and cancellation for every supported operation. |
| Kernel authoring | [Python expressions and launch](PROGRAMMING_AND_DIAGNOSTICS.md) use one program for native CPU and optional framework targets. An odd split and failure recovery passed on two CPU implementations. | Real CPU–GPU and dual-GPU results, compiler diagnostics with source locations, reusable device buffers, kernel cache, streams, completion events and profiling. |
| Accelerator coverage | Existing [Metal evidence](A1990_METAL_VALIDATION.md) and [Android Vulkan projections](R7_MAC_QUALIFICATION.md). CUDA migration can emit code for selected kernels. | Qualify compiled code and guard regions on CUDA, HIP, Vulkan, DX12 and ARM devices. Capture exact driver and compiler versions. Track WGSL, SPIR-V and vendor library coverage separately. |
| Memory and caching | [Admission, tiling, cache and reserves](MEMORY.md). Simulated HBM checks. | Physical HBM pressure, concurrent supervisors sharing reservations, cache interruption, low disk and thermal tests on phones. Disk capacity cannot be added to GPU memory. |
| Performance | [Reference replay](evidence/cpu-reference-2026-12-17.json) covers 16, 64 and 256 F32 fixtures with cold and warm CPU runs. | Compare a reconnectable long-running worker with a new process per request. Measure queue, transfer, compile, dispatch, synchronization and readback. Reject stale work after reconnect. |
| Models | Small projections and selected packed formats, plus separate local model providers. | FP32 oracle against representative Q4, Q8 and INT8 workloads. Measure logits, KV-cache growth, attention accuracy, layer assignment, decode latency and quality on real models. |
| Pair and cluster | Six small 64-square CPU/CPU and CPU/Vulkan row splits verified over USB with an AQUOS R7. | Loss during transfer and execution, retry fencing, bounded resumption, independent host tests, two-device split decoding followed by three-device recovery. See [sharding work](https://github.com/sabbirimon/HyperL/issues/5). |
| Applications | MeshLit consumes a reviewed subset of the native core. The Python database adapter supports [numeric batches and confirmed changes](DATABASES.md). | Test the shipped pin and each app independently. Add staged data recovery, cancellation and schema migration tests. |
| Developer experience | CLI examples and a Studio memory check. | One-screen example, Run and Stop, current backend and reason for denial, measured activity, keyboard focus, high contrast and reduced motion. Test first launch and an interrupted job with a new user. |
| Distributions | Previous Studio builds and an Intel Mac SDK preview. | [Hardware matrix](https://github.com/sabbirimon/HyperL/issues/9), minimum OS tests, clean wheel installs, trusted signing, notarization, mobile packages, update verification and rollback. |

## Release order

1. **Protect data and devices.** Block unexpected writes, stale work, unbounded allocation and sensitive logs. Verify the installed build, its dependency inventory and recovery paths. Keep the last known-good artifacts for rollback.
2. **Make the common path easy.** Keep the three-line example working. Show placement before launch and exact capability errors. Develop an opt-in resident worker with bounded buffers and a versioned handshake. Reject expired request IDs. Keep the existing CPU reference as a comparison.
3. **Earn accelerator claims.** Run on named hardware with a verified oracle. Record whole-task time as well as kernel time. Use measured transfer costs to decide if a second device helps. Present the proposed device split and allow a single-device override.
4. **Expand reach after verification.** Prioritize model parity and recoverable multi-device operation before speculative execution. Keep optional compiler extensions, enterprise fabrics, managed services and quantum hardware as independent qualifications. A simulator or SDK double cannot qualify a physical device.

## Security review and migration

The 17 December OSV check compared 200 unique package/version pairs after updating the engine lockfile. It covered registry packages in the Rust engine, CLI and memory lockfiles, exact Python pins in the JAX and MLIR requirements and the optional DuckDB version. The engine now locks `serde_json` 1.0.157. See RustSec [0649](https://rustsec.org/advisories/RUSTSEC-2026-0649.html), [0650](https://rustsec.org/advisories/RUSTSEC-2026-0650.html) and [0659](https://rustsec.org/advisories/RUSTSEC-2026-0659.html). A version match does not establish that a vulnerable code path was exercised.

One maintenance advisory remained for [paste 1.0.15](https://rustsec.org/advisories/RUSTSEC-2024-0436.html), a transitive Metal dependency. The release build also warned about future Rust compatibility of `block` 0.1.6. Qualify the upstream graphics dependency chain and replay Metal tests before changing that stack. Do not treat this scan as coverage for unpinned packages, PyTorch, model parsers, llama.cpp, OS drivers, firmware or earlier binaries.

Before release, generate an inventory from each actual artifact, check upstream advisories for native model parsers and device libraries, pin patched builds, run malformed-input and cancellation tests and publish signed checksums. Record affected versions, reachability and remaining exceptions. Recheck each release and when upstream advisories change.

### Post-quantum readiness

The historical [dataset guide](CRYPTOGRAPHY.md) describes specific encryption and signing paths. It says nothing about the encryption of arbitrary SQLite, DuckDB or cached model files. HyperL has no verified end-to-end post-quantum profile.

- Inventory transport, enrollment, release signing, recovery keys, backups and records with long confidentiality lifetimes. Assign a version to every protocol and encrypted format.
- For transport, evaluate maintained TLS libraries negotiating hybrid X25519MLKEM768 where supported. Record the negotiated group and test rejection of forced downgrade when a hybrid policy is required. [Cloudflare's deployment](https://developers.cloudflare.com/ssl/post-quantum-cryptography/) is a transport reference.
- For signatures, evaluate [NIST ML-DSA](https://csrc.nist.gov/pubs/fips/204/final) with maintained implementations and a versioned migration policy. Test key rotation, revocation, tampered manifests and old clients. Preserve a recoverable backup before rewrapping any key.
- Test the entire path on each platform, including restore and rollback. Do not label a release quantum-proof or imply a TLS change encrypts files at rest.
