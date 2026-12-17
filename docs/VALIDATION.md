# Standalone alpha validation

## SDK and database checks · 17 December 2026

On Intel macOS 15.8.3, both source branches passed five vector tests and seven database tests, including odd partitions, unavailable target rejection, failure propagation, stale review, uniqueness conflicts and numeric SQLite and DuckDB batches. Nine earlier Python preview checks passed per branch. The CUDA rejection passed and physical dispatch was skipped. Pairing used native CPU and PyTorch CPU on one Mac. No CUDA, ROCm or Intel XPU device was qualified.

After the serde_json update, eight engine checks passed and one physical GPU test was skipped. Six CTest checks and both installed SDK consumers passed. The scripts suite ran 138 checks with nine skips. The Intel wheel loaded in an isolated Python 3.12 environment. The [CPU reference](evidence/cpu-reference-2026-12-17.json) records three cold and 20 warm runs per shape and worker selection. The test interpreter reported the legacy macOS compatibility label 10.16. The system version was verified independently with sw_vers. See [remaining risks](STATUS_AND_GAPS.md).

## Local memory checks · 17 December 2026

The 16 GiB Intel Mac passed 84 Rust CLI tests under the process-tree supervisor. The CLI tests include oversized input, bounded pattern matching and an allocation refusal. Four memory tests and five supervisor tests covered margins, invalid readings, overflow, shared limits, timeout and exit handling. The exact cause of prior growth in older test binaries remains unconfirmed.

The native engine passed eight tests including simulated HBM admission, output tiling, cache integrity and cleanup. Two Studio tests, four Rust library tests and six CTest checks passed. Windows was cross-checked with Cargo. Android ARM64 ran [paired CPU and Vulkan jobs](R7_MAC_QUALIFICATION.md). No high-load Mac GPU or physical HBM test was run.

[Mac and AQUOS R7 results](R7_MAC_QUALIFICATION.md) cover reusable Metal and Vulkan projections, CPU comparisons and five verified USB split jobs. The 256-square job finished sooner on the Mac alone. These changes are in source after Studio 2026.12.16.



## Packaged Studio audit · 14 December 2026

The extracted `HyperL-Studio-macOS-Intel.zip` ran `./HyperL-Studio --local-check` and generated “Four” using two CPU tokens. The Tk integration test exercised the bundled engine through processor discovery, planning, benchmarking and projection. It checked output 31.0, saved settings and refusal to overwrite an existing result. The tested GUI source matched the copy inside the archive.

The packaged launcher migrated `examples/cuda/add.cu` with `--migrate-cuda INPUT OUTPUT --target metal`. The [Swift verification program](../scripts/qualify_translated_metal.swift) compiled and ran the generated kernel on Intel UHD Graphics 630 and AMD Radeon Pro 560X. Each GPU produced all 137 expected sums and preserved 55 guard elements. This qualifies one translated addition kernel on those two devices. Additional operators, devices and end-to-end model workloads remain open. [Preview release](https://github.com/sabbirimon/HyperL/releases/tag/native-sdk-2026.12.14)

## December SDK evidence

The [HyperL roadmap and next-agent handoff](ARCHITECTURE_AND_ROADMAP.md) tracks measured CPU and Metal execution, the resident-worker milestone, model accuracy, Goose evaluation and remaining accelerator qualification.


[CUDA migration and accelerator support](CUDA_MIGRATION.md) records the translated pointwise add test on physical Intel and AMD GPUs, and the independently profiled ONNX CPU run.


## Desktop projection benchmark

On an Intel Core i9 MacBook Pro, the 0.1 baseline took 76.17 ms and the 0.2 candidate took 44.59 ms for an F32 projection of 64 × 512 inputs by 256 × 512 weights. Both release executables used one CPU worker. These medians cover 11 alternating runs per binary after warm-up and include process startup, file verification, computation and output publication. Both produced the same output SHA-256. Reproduce with `python3 benchmarks/compare_projection.py BASELINE CANDIDATE`. Other shapes, machines and GPU workloads require their own measurements.

## Native redesign, 2026-11-23

Six Rust integration tests passed across CPU projections and HLZ1 archives. Separate physical runs on the AMD Radeon Pro 560X and Intel UHD Graphics 630 each computed an [11,17] by [13,17] transposed projection via Metal. All 143 results matched an independently accumulated f64 oracle within 1e-5. Release and ASan/UBSan CTest each passed six cases. Existing Rust binding tests passed. The pinned JAX suite ran 124 Python tests with one IREE skip on Intel macOS. Verified StableHLO matmul/GEMV and attention executed on CPU through XLA. The Intel host could not execute the ARM-only IREE command embedded in the wheel. Linux CI compiled and executed an F32 matmul through IREE local-task and compiled a BF16-input variant. All five native, sanitizer and compiler jobs passed on the [implementation commit](https://github.com/sabbirimon/HyperL/actions/runs/45163599185). No NVIDIA hardware was available for a matched CUDA comparison.



## Optional Mesh-LLM adapter — 2026-11-14

15 new HTTP/TLS/CLI contract checks pass, including bounded input and response,
redirect/proxy rejection, authenticated TLS, timeout, cancellation and malformed
provider envelopes. The complete Python suite passes **121/121**, zero skips,
with pinned JAX and four logical CPU devices. Gradle test/installDist/distZip
succeeded; unchanged JVM tests were up-to-date. No native kernel changed, so
native hardware qualification was not rerun. These fixtures are not a running
Mesh/Skippy model or physical peer deployment. See [adapter guide](MESH_LLM.md).

Intel Mac live qualification on 14 November: the reviewed release contains no
x86_64 macOS host/runtime asset, and the required native build toolchain was not
available at the probe. The real local catalog request failed explicitly because
no Mesh daemon was running. No fake catalog or alternate engine was substituted.
No Samsung was connected for a new host test. [Recorded host/probe evidence](evidence/mesh-llm-intel-host-20261114.json).
Next live gate: an independently configured supported remote host or a qualified
Intel native source build, followed by actual generation and placement checks.

## Native model sharding, fleet and resilience follow-up — 2026-11-02

The optional native model builder passes with clean independently installed
llama.cpp revision `4df29be4f4c3673f428170fda944a5b19f743bb8`, recording executable/
library hashes. It builds the selected CPU/RPC backends without a UI/network model
download. Local GGUF weights were already present; no model or engine binary is
redistributed. [Provenance](LLM_BACKEND_PROVENANCE.json).

**Actual pretrained model:** SmolLM2 135M Q4_K_M, 105,454,432 bytes, SHA-256
`2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d`.
The final native fixture produces the same **16 greedy tokens and text** on the
single local CPU reference, two independent native CPU workers, two mTLS-wrapped
worker routes, and two actual jobs submitted through the authenticated pull service.
Observed assignments give both workers distinct model layers and nonzero KV buffers
(12.0 and 10.5 MiB). Both workers execute native graphs/recomputations. Killing one
worker after generation dispatch rejects the result. Profiles and result publication
bind an owner-registered model digest/adapter. No uncertain generation is replayed.
[Sanitized evidence](evidence/model-sharding-2026-11-02.json).

An initial automatic-kernel 135M comparison diverged at token 16. The adapter now
fixes f32 KV, flash attention off and repacking off; the final comparisons above
pass. RPC route inventory names/log punctuation and strict Python 3.15 certificate
extensions were also corrected before the passing fixture. These tests cover one
prompt/seed and a short output, not every model/context, all numerical outputs,
physical mixed-host/GPU execution or a speedup. Reported 3.557 s startup and 0.333 s
request time are diagnostic single-run scopes, not a comparative benchmark.

**JAX:** six actual tests pass in the isolated pinned JAX/JAXlib 0.4.38 environment,
using four **logical CPU devices on one physical host**. They compare generated
tokens/logits to an independent full-prefix NumPy reference; compare one/four-device
weights/KV; execute the trusted on-disk model loader; save/restore token-boundary
KV/logits and continue generation; reject tamper, invalid shapes/budgets, context
exhaustion, cancellation and unavailable TPU selection. Dot products request
`Precision.HIGHEST`; dtype is f32. No physical TPU is available. The owner explicitly
selected adapter/tests without hardware; GPU/TPU/multi-controller qualification is
unrun. Checkpoint recovery is same-backend and single-controller only.

**General checks:** 101 JVM cases retain 99 passes and two unavailable-GPU skips.
The standard Python script suite has **85 methods: 80 pass and five optional JAX
execution cases skip** in the default interpreter; all six JAX methods separately
pass in the pinned interpreter (the basic contract case overlaps). No failed/error
case remains. Strict Release native CTest passes five cases, including the new
Cauchy erasure contract and a Metal discovery case. Debug ASan/UBSan also passes
five cases: four C cases are instrumented; Metal discovery is not. Local leak
detection is disabled because this macOS sanitizer runtime does not support it;
Ubuntu CI retains its own leak checks. Discovery is not GPU execution.

Erasure tests use an independent polynomial-arithmetic parity oracle, exhaustive
small two-fragment loss sets, larger seeded loss patterns, alias/bounds/cancel checks,
actual corrupted/missing model blobs, trusted-manifest rejection and full-artifact
recovery. HMAC audit tests cover key/algorithm downgrade, tampering, external heads,
quota exhaustion and transaction rollback. Fleet tests exercise real mTLS role
separation, cancellation/result fencing, duplicate keys, restart/epoch/profile
revocation, concurrent claims and bounded pagination. Original independent JVM
vector/tensor/TLS qualification also passes again with two CPU processes/eight
shards/4,096 elements, trusted TLS and rejection of wrong-host/untrusted certificates.

**Scale:** the final authenticated synthetic queue run stores 1,000,000 jobs in
1,000-record batches, with 1,000 claim/start/finish cycles and 4,001 verified HMAC
records. Insert time is 256.48 s; the transitions take 2.38 s. Database size is
534,609,920 bytes and peak process RSS is 24,461,312 bytes. No live devices are
connected by this benchmark. Earlier inventory/storage diagnostics remain below.
[Sanitized queue evidence](evidence/fleet-queue-2026-11-02.json).

Remaining gates: physical multi-host/architecture and GPU/TPU tests, broader model
numerics/load, PKI/revocation/ingress operations, database replication, coordinated
multi-controller checkpoint recovery and million-device live deployment. No formal
NIST/FIPS/defence certification or hardware ECC is implied by software integrity,
erasure repair or the [control mapping](HIGH_ASSURANCE_BASELINE.md). Rust is not
installed on this host; native C/C++/XLA and native SQLite handle the new compute/
storage work. No Meshlit tracked source, cloud resource, driver, release or installer
publication was changed. Current-head remote CI is separate from these local results.


## Logical devices, model storage and fleet directory — 2026-11-02

The current local `test installDist distZip distTar` run passes in 41 seconds:
**101 JVM cases: 99 passed, two unavailable-GPU skips, zero failures/errors**.
Ten new tensor tests use actual loopback HTTP workers for resident chained compute,
no repeated input uploads, named pools and cross-pool replication, exact outputs,
immutable/CAS versions, ownership snapshots, shapes, bounded no-cache execution,
incorrect-output rejection, cancellation/dependencies, directory-instance fences,
worker loss, lease/credit cleanup and frame/digest rejection. GPU adapters are the
existing checked paths; no new hardware execution is inferred from CPU fixtures.

**65 Python script tests pass**. Twelve new cases cover streamed/deduplicated
artifact import/export, reopen, quota/cancellation/tamper/order checks, bounded RAM
cache, automatic/manual residency, state/staging/transfer accounting, GQA/quantized
size estimates, incompatible backends/physical aliases, persistent fleet pages,
pools, expiry, revocation, restart epochs and remote-origin rejection. Generated
contract files match. Strict Release CMake/CTest passes **four cases**: three CPU
checks and Metal discovery. The discovery check is not GPU execution.

A synthetic **one-million-device inventory** inserts bounded 1,000-record batches
in 46.24 s and pages all records in 16.16 s. Database size is 199,344,128 bytes;
peak process RSS is 23,355,392 bytes. A 16-node cell and lease expiry are checked.
There are **zero live device connections**. Separately, a **256 MiB synthetic
artifact** streams through 64 checked chunks, importing in 6.94 s and exporting in
9.62 s, with 30,044,160-byte peak process RSS and an independently checked complete
SHA-256. These single-host diagnostics are not throughput comparisons or model
inference evidence. [Sanitized measurements](evidence/logical-device-scale-2026-11-02.json).

The installed CLI qualification runs two independent JVM CPU workers, eight shards,
4,096 elements, original distributed execution and resident tensor execution with
exact local-reference agreement. The tensor path uploads exactly 32,768 input
payload bytes. Trusted TLS passes; untrusted certificates and wrong hostnames are
rejected for both paths. All fixture workers/credentials are temporary and cleaned
up. This remains one-host loopback HTTP/TLS evidence, not physical mixed-device
qualification. The CI workflow now requests the tensor fixture; remote current-head
CI has not been run from this workspace.

Review found that caller-mutated returned shape lists could alter internal tensor
metadata. The allocator now stores independent shape snapshots, job observations
copy descriptors, and a regression case proves directory isolation. The final code
suite and CLI qualification include this fix.

Current implementation limits: the coordinator ledger is in-memory; worker chunks
are in host RAM with expiring leases; model residency is advisory and cannot run
LLMs. TPU/CUDA/NPU model backends, persistent VRAM buffers, collectives, hierarchical
live fleet scheduling and durable cross-cell recovery remain open. Rust was not
installed, so no Rust service is claimed. No physical phone/GPU, model checkpoint,
live Internet fleet, installer publication or new release was exercised.
[Usage and contracts](LOGICAL_DEVICES_AND_MODEL_STORAGE.md).


## Native buffer lifetime improvement — 2026-10-29

The C99 executor now frees a private snapshot/intermediate after its last use.
The selected output survives until every instruction has completed validation.
No dead instruction is skipped; unused nonfinite values/overflow still reject the
request. The ordered f32/precise-sum contracts, ABI and conservative total-retention
admission cap are unchanged. This is a native implementation improvement; the
Kotlin reference and distributed workers do not automatically become this C path.

Validation: four Release CTest cases pass (three CPU cases plus Metal discovery);
all three CPU cases also pass ASan/UBSan. The new allocator fixture covers fanout,
input-as-output, duplicate operands, allocation failures, cancellation and output
aliasing. Its 12-step, 4096-element chain peaks at 32,768 live native payload bytes,
versus 212,992 bytes required when all 13 buffers are retained (84.6% lower). Stack,
allocator metadata, caller buffers and process RSS are outside that count.

The explicit two-library comparison passes 500 generated DAG/error/cancellation
cases with matching status codes and bitwise outputs. Nine 65,536-element timing
samples had median 36.21 ms before and 36.43 ms after, including Python/ctypes
setup/copies. A separate native build was active on the host; these are diagnostic
timings, not a speedup claim. See `scripts/compare_cpu_liveness.py`.

JVM `test installDist distZip` passes: 91 cases, 89 passed and two unavailable-GPU
skips. All 53 Python script tests pass. Existing distributed qualification again
passes two independent JVM workers/eight shards/4096 elements, trusted TLS and
rejection of untrusted certificates/wrong hostnames on this Mac. That fixture uses
the Kotlin CPU reference, not the optimized native library. No physical phone or
new multi-host/GPU benchmark was run. No release or installer publication.



## Exact reduction oracle — 2026-10-26

[Research assessment](MATH_RESEARCH_2026_10_26.md) records 200 seeded exact-arithmetic comparison fixtures and three boundary cases. JVM 91 tests (two skipped), native 3 and Python 53 pass; installDist/distZip pass. No numerical/wire/backend change or new hardware proof.

## Quantum, hashing and documentation increment — 2026-10-24

Final local `test installDist distZip distTar` passes in **25 seconds**:
**89 JVM cases, 87 passed, two unavailable-GPU skips, zero failures/errors**.
Five new file-hashing tests exercise SHA-256/384/512 against independent known
answers (including million-byte input), exact algorithm selection, empty files,
mutation, quotas, missing/nonregular/symlink paths and cancellation. Existing
HLAS v1 signature and HLM2 dataset formats are unchanged.

**53 Python script tests pass**: 18 existing harness/installer cases plus 35 quantum
cases (14 stdlib simulator/permission, 10 provider bridge and 11 OriginQ contracts).
The simulator tests execute actual local complex arithmetic. Provider tests use
SDK doubles; optional SDK installation, live cloud jobs and physical QPUs are unrun.
OriginQ explicitly configures HTTPS rather than the SDK's HTTP default. Internal
SDK certificate/redirect/retry behavior still needs separate qualification.

Release CMake/CTest passes **three cases** (CPU contract, seeded stress, Metal
probe); the probe is discovery, not a GPU execution claim. The programming guide's
Python native recipe/custom graph/precise sum, C ABI program and local Bell circuit
were executed successfully. Bell probabilities are 0.5 for each of `00` and `11`;
seed-7 sampling produced 537/463 over 1,000 shots. All local Markdown file links
resolve and `git diff --check` passes. Documentation-only result updates were
packaged again after the source test run.

The preceding `07b8d51` source passed all five
[PR check jobs](https://github.com/sabbirimon/HyperL/actions/runs/40046536261) and all
four [installer build/smoke jobs](https://github.com/sabbirimon/HyperL/actions/runs/40046536114).
Publication was skipped. Those remote runs do not qualify the later quantum/hash
commit; consult CI for its exact head. No alpha.6 release or QPU/hyperscale performance
claim is made. See progress and fixes (archived) and
remaining feature gates (archived).

## Enterprise capability negotiation — 2026-10-24

Final local `test installDist distZip distTar` passes in **27 seconds**:
**84 JVM cases, 82 passed, two unavailable-GPU skips, zero failures/errors**.
Nine new negotiation cases check exact workload/protocol/operator intersections,
freshness, identity/owner/adapter approval, bidirectional lane evidence, FPGA/ASIC
configuration/target rules, bounded malformed inputs and immutable snapshots of
caller-owned collections. Fabric examples are fixtures, not hardware execution.
The function returns candidates with execution and reservation flags false.
The existing target vocabulary and generated contracts remain unchanged.

Three native CTest cases and eighteen Python harness/script cases pass. Android
assembly/lint and physical CPU tests below remain separate from JVM fixtures.
Source changes are frozen for this validation; current-head remote CI and
installer results must be checked independently before publication.

## Standalone Android and desktop CPU probe — 2026-10-24

A separate foreground-only Android probe compiles six unchanged portable HyperL
CPU sources and uses the bounded worker protocol. It is independent of Meshlit,
model weights and GPU/NPU adapters. The final 1,830,571-byte debug APK passes
assembly/lint in seven seconds; its SHA-256 is
`7e850367855b8bd5d3479768b80ec5f2454b7e7395cfa89de4fa4ec8d2aa0c56`.
The selected physical Samsung passes local weighted ReLU `[0,6,12]` and compensated
sum `1` with this APK, recording a 3.048073 ms combined check and zero remote shards.
An earlier APK also passed locally in 3.97901 ms. These are local correctness
checks, not repeated speed benchmarks.

The first wired split attempt was rejected by host evidence validation: two phone
runs reused one prepared run ID, producing a host completed-shard delta other than
six. Exact arithmetic did not override the failed session correlation; those
timings are not qualified. The app now consumes IDs atomically and preserves prior
reports on missing setup or reused-session preflight. The host harness preserves
rejected diagnostics with `crossDeviceVerified=false`. USB mode also requires the
same observed `usb:` ADB device path before/after; Wi-Fi mode requires an observed
bound Wi-Fi network. Four harness cases and eighteen total script cases pass.
Duplicate-session/setup UI checks used the earlier 1,830,099-byte guarded APK
`12529a00100e2f51cec7c6a7d2802347a31444746930188f3151079d7fc5af64`; a physical
missing-configuration check confirmed prior-report preservation. Its guard code
is unchanged in the final APK, but those UI checks were not repeated there.

A subsequent Wi-Fi collection attempt failed because a local check overwrote the
single latest report. Final code stores each split under its consumed UUID and
the harness collects that prepared path. The final wired split report stayed
byte-for-byte unchanged after a later local check. No timing from either rejected
attempt is used as qualified evidence.

The final APK passes **wired and direct Wi-Fi TLS** splits: Samsung SM-A207F/API 30
`aarch64`, 64-bit process, and Darwin `x86_64` each compute an independent
16,384-element range of one 32,768-element multiply/ReLU workload. Each transport
has six remote completions: one warm-up and five measured runs. Host instance/job
correlation and all independent output hashes pass. Wired mode preserves the same
USB ADB path; direct Wi-Fi uses the observed `wlan0` network. Both modes use the same
desktop worker process/instance. Harness shutdown and credential/mapping cleanup
passed. Concurrent branch launch does not measure overlapping physical kernel
intervals.

| Final five-sample statistic | Wired TLS | Direct Wi-Fi TLS |
|---|---:|---:|
| Median split ms | 146.831562 | 205.884427 |
| Median complete verified ms | 180.842344 | 235.587395 |
| Median execute round-trip ms | 94.955365 | 137.330885 |
| Nearest-rank p95 / maximum split ms | 162.256042 | 536.524479 |
| Nearest-rank p95 / maximum complete verified ms | 198.552083 | 565.332083 |
| Nearest-rank p95 / maximum execute round-trip ms | 98.742448 | 486.456615 |

The full Android reference after each split has median 19.758959 ms wired and
16.725729 ms Wi-Fi. Both split paths are slower for this small workload and provide
no speedup evidence. Stage scopes differ and these sequential observations are
not a randomized benchmark. Five-sample p95 is the maximum, not a production tail
estimate. Full-model sharding, mixed accelerators, general planner dispatch and
durable recovery remain open. See the [sanitized reports](evidence/android-desktop-2026-10-24.json)
and [reproducer and measurement boundaries](ANDROID_CROSS_PLATFORM_PROBE.md) for
all samples, excluded warm-ups and failed-attempt history. Current source CI and
installer qualification remain separate from these probe results.

## Integrated placement and signature foundation — 2026-10-24

This branch incorporates `dev` at `a57e09f`, preserving distributed execution,
installer, numerical/storage hardening and licence history. New `shard-plan`
estimation is separate from authenticated `distributed-run` execution.

Local `test installDist distZip` passes in **47 seconds**: **75 JVM cases, 73 passed,
two unavailable-GPU skips, zero failures/errors**. New tests run real CPU pieces
and reassemble exact output; check stale/revoked/missing evidence, shared RAM,
network cost, queue changes, numerical/format rejection, deadlines and capacity;
and sign/verify actual files with JCA Ed25519. Cryptographic cases cover wrong
keys/context, mutation, malformed frames, limits and cancellation. An initial
signature test returned a value instead of JUnit's required void; it was corrected
before the passing run. Missing declared UI dependencies were resolved first.

CMake Release build and **three CTest cases pass** (CPU contract, seeded admission
stress, Metal discovery). **Fourteen Python script cases pass**; generated
language/native/schema contracts match. Discovery is not GPU execution.

Installed CLI fixture `shard-plan examples/sharding-request.json 50000` produces
contiguous `[0,99811)` and `[99811,131072)` ranges, bounded domain usage and
`executionActivated=false`. Its approximately 55.96 ms value is a fixture-based
estimate, not measured speed. The planner is a bounded heuristic; it does not
optimize every shared-fabric bottleneck or dispatch recommendations automatically.

Independent-process qualification passes again: two local JVM workers compute
eight shards over 4096 elements and match the reference. A third TLS worker accepts
a trusted certificate; untrusted certificates and wrong hostnames fail. Temporary
workers and credentials are cleaned up. This is one-host loopback evidence, not
physical multi-host, Internet/NAT, mixed accelerator, full-model or speedup evidence.
See [sanitized report](evidence/distributed-2026-10-24.json).

Artifact verification establishes integrity against an external trusted key, not
replay prevention, job authorization or plugin safety. Full model sharding remains
mandatory in the [execution contract](SHARDING_EXECUTION_CONTRACT.md). Matrix/complex
math, qualified NPUs, collectives, durable recovery and production performance remain
separate gates. New-head CI/installer qualification is separate from these local tests.

## Distributed vector execution — 2026-10-09, unreleased alpha.6

Current `test installDist distZip` passes: **61 JVM cases, 59 passed, two
unavailable-GPU skips, zero failures/errors**. Twelve distributed cases use actual
HTTP workers for split/gather, overlapping bounded dispatch, graphs exceeding
single-reference retention, exact ordered terminal reduction, shape rejection,
bad authentication, altered/replayed frames, false output, deadlines and credit
cleanup, stale worker identity, effective concurrency and rejection of approximate
GPU shards for exact ordered reduction and genuine busy-worker rejection without
replay. Strict native CMake/CTest passes three existing cases; fourteen Python
installer/qualification contract tests pass. The updated OpenCL probe compiles
with strict warnings and reports no available GPU here; that is no new GPU pass.

The installed CLI starts **two independent JVM processes on this Mac**. They
compute eight 512-element shards covering 4,096 elements, use both actual workers
and return the exact local reference output. A third independent worker passes
trusted TLS; clients reject both an untrusted certificate and a trusted
certificate with the wrong hostname. Tokens, private key and input fixtures stay
in a temporary private directory; cleanup stops all workers.
`scripts/qualify_distributed.py` reproduces this explicit local qualification.

A freshly built macOS native launcher with a bundled JDK repeats the same
two-worker computation and TLS checks with `JAVA_HOME` removed and `PATH` empty
for every HyperL process. The fixture's certificate-generation tool alone uses
the explicitly installed JDK. Both launcher checks use the final tested application
JAR. The launcher check is not a signed installer or native
compute-engine migration; the workers still use the stated JVM CPU reference.

These are same-host processes and loopback HTTP/TLS, not physical multi-device,
Internet/NAT, Linux NUMA hardware, mixed GPU/NPU, production tenancy, durable
recovery or low-latency fabric evidence. No speedup or VRAM/storage pooling is
claimed. Reported total includes control, transfer, verification and execution.
The Windows/Linux/macOS CI step is added; new-head remote CI is separate.
The initial CI identified a Unix-only missing-key test path and a response/slot
cleanup race causing HTTP 429 on consecutive shards. The test uses the current
platform's absolute path; worker admission now waits at most 100 ms for cleanup
and still rejects genuine concurrent overload. The corrected local full suite
passes; the corrected remote head needs its own result.
The corrected Windows computation/TLS checks subsequently pass but expose a
fixture cleanup failure: stopping the batch wrapper left its JVM holding stderr
open. The helper now stops only each exact live fixture process tree on Windows.
Windows cleanup qualification remains tied to its new CI result.
At runtime/source `88b0405`, [Windows, Ubuntu, macOS, Android and sanitizer CI](https://github.com/sabbirimon/HyperL/actions/runs/37947439442)
all pass, including independent workers, trusted/untrusted TLS, hostname checks
and Windows process-tree cleanup. [All four native installer build/smoke jobs](https://github.com/sabbirimon/HyperL/actions/runs/37947439511)
also pass. Publication is intentionally skipped. These runner checks do not
establish physical mixed-device/GPU execution or installed GUI lifecycle.
See [implementation and ownership limits](DISTRIBUTED_EXECUTION.md).

## Cross-language/native/data hardening — unreleased alpha.6

The actual local `test installDist distZip distTar` check passes in **30 seconds**:
**49 JVM cases, 47 passed, two unavailable OpenCL/Metal execution skips, zero
failures/errors**. New tests cover separate precise reduction, independently
encrypted legacy HLM1 export/rotation, HLM2 multi-chunk rotation, authenticated
invalid record types/fields/numbers, retained source, wrong-key and no-overwrite
publication. An initial HLM2 writer omitted default-valued types; its two failing
tests were retained and the corrected writer explicitly serializes record types
before this passing run.

Strict AppleClang 17 Release CMake/CTest: **three passes** (CPU contract, 4,096
seeded stress cases covering all sixteen declared categories, Metal availability
probe). Debug ASan/UBSan CTest also reports three passes; only the C targets are
instrumented. Local macOS leak detection is off because this sanitizer runtime
does not support it. The separate Ubuntu CI sanitizer job enables leak detection;
its new-head result is separate from the local run. The deterministic corpus is
not exhaustive or a claim of coverage-guided fuzzing.

Actual Python/native preview: **ten cases, eight passed, two uninstalled
PyTorch/CUDA skips**. Cross-language conformance: three test methods pass,
covering sixteen same-JSON cases through actual JVM/Python/C, 120 seeded DAGs
against NumPy 2.3.3 ordered-f32 arithmetic, and precise reduction/cancellation/
overflow cases. Fourteen existing installer/GPU-harness script tests pass.
Generated contract/schema consistency passes. [Measured CPU baseline](CPU_BENCHMARK.md)
records real overhead and the distinct cost scopes rather than claiming a speedup.

A local macOS 15/x86-64 native platform wheel builds and installs in a clean
virtual environment: **three installed-package checks pass**, including actual
native execution/cancellation and rejection of corrupt binary/path/target metadata.
An older-SDK Python's initial pip attempt rejected the macOS 15 wheel because it
reported compatibility version 10.16; the retry with `SYSTEM_VERSION_COMPAT=0`
uses the actual host OS and passes without retagging the artifact. Wheel metadata
retains the development licence and prior Apache notices. No index/release upload
or other architecture claim follows from this local installation.

The formatted/current Android Vulkan host compiles under NDK 28.2.13676358 with
strict warnings; all thirteen generated shaders compile and validate. **No phone
is visible in this fresh ADB inventory**, so there is no new physical-device pass.
Historical exact Samsung/Radeon evidence below remains distinct. New-head OS CI,
installer signing and fresh hardware execution require their own results.

[Implemented review fixes and next gates](FOUNDATION_HARDENING.md) ·
[Encrypted format and publication semantics](DATASET_FORMAT.md).

## Community/enterprise licence transition — unreleased alpha.6

The affected JVM/package check passes in **39 seconds**: 44 JVM cases, 42 passed,
two unavailable-GPU skips, zero failures/errors; installDist, ZIP and TAR build.
The actual installed CLI reports `0.1.0-alpha.6` and retains `hyperl/1`. Native
CMake build/CTest passes two checks (CPU contract and Metal probe); fourteen
packaging/qualification script checks pass. The Metal probe is availability
evidence, not a newly qualified GPU.

Actual ZIP/TAR inspection confirms ten licence/history/Python metadata files
match current source. A Python wheel builds as `hyperl-experimental 0.1.0a6`, with
`License-Expression: LicenseRef-HyperL-Community-1.0` and four accompanying files:
LICENSE, NOTICE, Apache-2.0.txt and LICENSE_HISTORY.md. Each matches its package
source; the original Apache text is byte-identical to pre-transition commit
`67b30e09741f4bba1672a891644fc73abb1f9855`. No release/tag, historical alpha.5 asset,
Meshlit grant or dependency licence is replaced. These local packages are not
published installers, signing evidence or proof of legal enforceability.

[Licence scope and legal-review limits](LICENSING.md) explain the free uses,
group thresholds, six-calendar-month production trial and prior Apache rights.
Qualified counsel review remains required before commercial enforcement. No
automated check establishes patent clearance or every contributor's authority.

The owner-authorized main ruleset is Active, targets only `main`, blocks deletion
and force pushes, requires pull requests/resolved review conversations and eight
strict GitHub Actions checks. No bypass actor or second-person approval is set;
the single owner can merge their own checked PR. `dev` remains unprotected.
The configuration does not merge a PR or change release/licence history.

## Workbench themes and editor focus

The actual `test installDist distZip` run succeeds in 1m41s: **44 JVM cases,
42 passed, two unavailable-GPU skips, zero failures/errors**. The new GUI check
switches the real component tree to Paper, verifies saved preferences, retains
edited code/input, toggles editor Focus, and executes the real CPU result `[12]`.
Actual Swing panel renders at 1360×840 were visually inspected in Graphite, Aurora,
Paper and Focus. These are offscreen component renders, not native OS-window or
GPU execution evidence. The current installers/release screenshots predate this UI
increment; source packaging and installer publication are separate.

## Physical Samsung GPU qualification

The owner resumed single-phone GPU testing. The original ARM64 C++17 Vulkan host
compiles with NDK 28.2.13676358/API 24 and `-Wall -Wextra -Werror`; all thirteen
generated shaders compile and pass SPIR-V validation. On Samsung Galaxy A20s
SM-A207F, Android 11/API 30, **Adreno 506 / Vulkan 1.1.128**, eleven finite-output
cases pass CPU comparison and two explicitly dispatched overflow cases reject
without publishing results. Completion and temporary-device cleanup are confirmed.
[Full scope, hashes, commands and observations](ANDROID_VULKAN.md).

Local required JVM/package check succeeds in 15s (`test` reuses the previously
passing unchanged JVM suite; installDist/distZip execute). CMake/CTest: two pass.
Script checks: fourteen pass, including eight new fail-closed metadata/integrity
checks; these unit fixtures do not replace the actual phone evidence above.
Initial ADB enumeration was empty because the session-started macOS daemon could
not use USB interfaces. After the owner started ADB in normal Terminal and
authorized the Samsung, the existing loopback client reached the real device.
No permissions or root authorization were bypassed. No APK/JNI adapter, full
model, sustained-load/thermal, CPU speedup or other mobile GPU is qualified.
The published alpha.5 installers predate this test-runner increment.

## Alpha.5 production-hardening candidate

Local JVM/package checks pass in 48 seconds: **43 tests, 41 pass, two unavailable
GPU tests skip, zero failures/errors**. Native C/Metal-probe CTest: **two pass**;
the probe detects no GPU in the restricted agent shell. Script checks: **six pass**.
Python/native preview: **ten tests, eight pass, two optional Torch checks skip**;
the real shared C library and NumPy execute locally. The twelve-recipe test checks
actual outputs, including dot/sum/energy, and ordered intermediate-overflow rejection.
An initial Python test imported a library inventory under the existing binary-path
variable name; this test-name collision was repaired before the passing rerun.

New JVM checks cover full-graph admission before copies, actual recipe values,
strict malformed-input rejection, capacity/deadline/cancellation and overflow.
Coordination fixtures are explicitly identified; they do not qualify a backend.
The C contract additionally rejects a nonfinite ordered partial sum without
publishing a changed caller output. Language and native ABI remain version 1.

The Intel macOS jpackage app image builds and its bundled-runtime CLI checks pass:
capabilities/version, twelve library entries and weighted ReLU `[0,6,12]` with
JAVA_HOME removed and PATH empty. Native DMG creation fails at `hdiutil create`
in this restricted session. Earlier packaging attempts exposed macOS's positive
version constraint and case-insensitive launcher collisions; both are fixed.
OS-specific installer CI is separate evidence, recorded in release packaging
reports. No native GUI, interactive install/uninstall, signing/notarization or new
GPU qualification is inferred from the app image. Historical alpha.4 Radeon
Terminal results remain exactly scoped in [their hardware report](A1990_METAL_VALIDATION.md).

See [native installers](DESKTOP_INSTALLERS.md), [twelve-library use cases](USE_CASES.md)
and production/Meshlit gates (archived). The Meshlit source
port is reviewed and tested separately in its own repository; phones remain paused.

Alpha.5 native installers are now published. The immutable tag source is
`d330d2bc46c427421c9d3dc04aec9ec2e9170b76`. All four
[target package jobs](https://github.com/sabbirimon/HyperL/actions/runs/37721587473)
pass; their initial publication step failed because it assumed flat artifact
directories. The corrected collector reused the exact tagged artifacts and
[publication recovery passes](https://github.com/sabbirimon/HyperL/actions/runs/37722682361).
No tag or older release was replaced. All five published installer sizes/digests
match their target-build reports. Windows/Linux/macOS source checks also pass at
`fda4d92`, `d330d2b` and `415d7de`; workflow-only cleanup is separate from runtime
qualification. The published `desktop-validation.json` and `SHA256SUMS` retain
the complete per-target evidence. Interactive lifecycle/signing gates remain open.

## Historical foundation evidence

Actual local host: macOS/x86-64, Homebrew OpenJDK 21.0.12, Apple Clang 17,
Gradle 9.4.1, Kotlin 2.4.10. No Android SDK is required by this standalone build.
This evidence concerns HyperL standalone, not the separate Meshlit Android app.

```sh
./gradlew --offline --no-daemon --max-workers=1 test installDist distZip distTar
cmake --build build/native --config Release
ctest --test-dir build/native -C Release --output-on-failure
python3 -m unittest discover -s scripts -p 'test_*.py' -v
```

Final JVM/package command: **BUILD SUCCESSFUL in 57s**. **25 cases: 24 pass,
1 skipped, 0 failures/errors**. Portable C CTest: **1 pass**. Python installer:
**2 pass**. The C library was previously configured with CMake Release and compiled
on this actual host; the final C command reused that unchanged compilation.

JVM coverage includes numerical/version/DAG/shape/cancellation/bounds behavior,
generated C99 compilation and actual `[0,6,12]` execution with overflow rejection,
source-only boundaries, adapter predicates, compatible-island planning, real Swing
panel CPU/source buttons in headless mode, strict JSON, encrypted multi-chunk data
round-trip and wrong-key/quota/chunk/manifest corruption, empty datasets, policy
memory estimates/low heap/budget rejection and actual heap observation.

A real local IPv6 `::1` HTTP fixture verifies authenticated read-only node metadata,
redirect rejection, oversized body rejection and complete-response timeout. This is
loopback/in-process evidence; remote HTTPS endpoints and distributed compute are
unrun. Snapshot fixtures exercise memory policy; they do not qualify HBM, bus widths,
VRAM, RSS limits or large-scale performance.

The optional original OpenCL bridge compiled against the installed macOS framework
and probed actual devices: **no available OpenCL GPU**. The real GPU execution test
is therefore the one skipped case; it never substitutes CPU hardware. Other bridge
tests exercise real bounded host subprocess/failure contracts. Emitted CUDA/HIP/
Metal/Vulkan/OpenCL sources do not establish those backend executions.

One earlier combined check hit the 5-second generated-C host-process deadline while
other large builds were active. The isolated compiler/kernel recheck passed, and
the final combined JVM check also passed without extending the deadline. An earlier
memory policy treated free OS pages as allocatable memory and rejected dataset
checks. That policy was corrected: environment free pages are advisory, while CPU
admission enforces the selected byte budget and observed JVM headroom. Failed
attempts are not counted as successful validation.

The desktop preview is an actual Swing panel rendered headlessly, not proof of a
native visible window/session. [OS matrix CI run 37697211217](https://github.com/sabbirimon/HyperL/actions/runs/37697211217)
completed successfully for Ubuntu, Windows and macOS at source `0203267`. Every
job built/tested the JVM distribution, compiled/ran the portable C CPU contract
and ran the Python installer checks. This establishes those runner build paths;
it does not qualify native GUI sessions, OEM mobile devices or vendor accelerators.
C ABI/IEEE semantics and source compatibility still need ARM/RISC-V/mobile target
builds and hardware checks. Full SDK, tensor/model engine, native mobile packages,
qualified GPU/NPU/FPGA runtimes, distributed scheduler, automatic spill, large-node
capacity, kernel/fabric performance, telecom stack and certification remain later.

See [memory boundaries](MEMORY.md), [platform matrix](PLATFORMS.md),
[programming/install guide](USER_GUIDE.md) and ordered roadmap (archived).

## Developer workbench increment — alpha.2

Local JVM/package validation after the polished UI/editor tools passes in **2m16s**:
**28 cases, 27 pass, one GPU hardware skip, zero failures/errors**. This includes
actual new workspace round-trip/no-overwrite/example/unsafe-hook and shape
rejection checks, and real panel Validate, Format JSON, Memory plan and Find next
actions in addition to CPU execution and Metal source emission. FlatLaf 3.7.2
no-natives and RSyntaxTextArea 4.0.1 are pinned; component licenses are retained.
The initial API integration compile failure was repaired before this passing run.

The UI design/developer tooling plans and local IDE schema/workspace are included.
Native desktop file dialogs/focus/accessibility and actual VS Code/JetBrains UI
interaction remain unrun. An IDE task/configuration is not a shipped language
server, debugger or complete SDK. The earlier alpha.1 OS CI result above is
historical; the UI increment needs its own OS matrix run before claiming it passed.

## Final alpha.2 diagnostics and polished-layout check

After the final editor-layout and diagnostic changes, the combined JVM/package
command passes in **24s**: **33 cases, 32 pass, one unavailable GPU hardware skip,
zero failures/errors**. New diagnostics checks cover real CPU sample verification,
context completions, operation/reference repairs, exact-text hash/stale-edit
rejection, input/shape/memory/backend errors and actual overflow localization
before ReLU. The real GUI Analyze action is exercised as well.

Visual QA uses the actual Swing panel and CPU button result rendered to a buffered
image. RSyntaxTextArea font metrics are initialized against that actual image in
the headless preview helper; native window interaction is still separate.

OS CI [37700269194](https://github.com/sabbirimon/HyperL/actions/runs/37700269194)
passes all Ubuntu, Windows and macOS jobs for the workbench/diagnostics source
`12a991f`. The subsequent bounded-report refinement also passes locally in
**22s**, retaining **33 cases, 32 pass, one GPU skip, zero failures/errors**. It
caps issues/paths and rejects excessive root fields/input declarations before
expanding diagnostic output. A malformed-field fixture verifies bounded rejection.
The refinement receives its own source CI run; local results do not imply a
GPU, native GUI session or general-language bug detector.

## Reference-driven polish and Python preview — alpha.3

Final UI source/packaging check passes locally in **29s** with **33 JVM cases:
32 pass, one unavailable OpenCL GPU skip, zero failures/errors**. Real GUI checks
now verify actual bundled Inter/JetBrains Mono font families and select Source
emission/Execution tabs before exercising the existing CPU/Metal source actions.
The visual layout uses static vector gradients; no timer, browser engine or runtime
font download is added. Native GUI/window/accessibility remains separate acceptance.

The unchanged C99 core now builds both static and shared artifacts. Actual macOS
shared-library build and CTest pass (**one C contract case**). The bundled Python
3.12 runtime with NumPy 2.3.5 validates the explicit shared-library bridge and recipes:
**nine cases, seven pass, two skip, zero failures/errors**. PyTorch is not installed
locally, so Torch CPU/CUDA tests skip rather than emulate that framework. NumPy
conversion uses actual installed NumPy. Cancellation callback failures/interrupts
complete C cleanup; overflow before ReLU, shapes/budgets, retained graph bounds,
existing program import, copy ownership and real recipes are checked. An initial
recipe fixture incorrectly expected ReLU(-1+2) to be zero; its expected value was
corrected to one before the passing run. Installer checks still pass (**two cases**).

CI [37705354983](https://github.com/sabbirimon/HyperL/actions/runs/37705354983)
passes all Windows, Ubuntu and macOS jobs for source `2d58892`. It uses pinned NumPy
2.3.3 across all three OS jobs and PyTorch 2.9.1 CPU on Linux. Actual Python native
and tensor tests report **eight pass, one unavailable CUDA skip on Linux** and
**seven pass, two uninstalled PyTorch/CUDA skips on Windows/macOS**, with no failures.
The C contract case and JVM/distribution checks pass on each OS. The subsequent
darker, wider and glass-inspired UI pass requires its own source checks and renders.
That final local pass succeeds in **29s**, retaining **33 JVM cases: 32 pass, one
unavailable OpenCL GPU skip, zero failures/errors**. ZIP/TAR and installed distribution
build successfully. Actual CPU-result renders are checked at 1280x820 and 1000x700,
including Source emission and GPU setup tabs at the smaller size; the wider code
pane, reduced spacing, darker surfaces and restrained glass chrome remain readable.
No actual CUDA GPU, vendor-specific
Intel/AMD/Ascend libraries, phone package, enterprise service or full SDK is qualified.
The source archive includes Python preview and native source, not precompiled
universal native libraries or vendor runtimes. Enterprise/mobile/performance/SDK
interoperability documents record plans; they are not successful deployments.

## Thin-strip workbench and Metal host preview — alpha.4

The final local JVM command succeeds in **38s**: **38 cases, 36 pass, two GPU
execution skips, zero failures/errors**. OpenCL and Metal actual GPU tests skip
because neither API sees a device in this session. The Metal bridge compiles
with AppleClang 17; CTest reports **two passes** (C CPU contract and Metal discovery).
An explicit fault-injection host leaves a submission marker; the real frontend
rejects it and blocks further Metal requests when completion is uncertain. This
fixture never invokes a GPU or fabricates successful hardware output. One new test
initially had a non-void JUnit signature; it was corrected before this passing run.

Python installer checks: **two pass**. Actual shared C/NumPy/recipe checks: **nine
cases, seven pass, two uninstalled PyTorch/CUDA skips**, zero failures/errors.
The earlier Linux CI Torch CPU result remains historical until alpha.4 CI completes.
The source release includes an original Objective-C++ Metal host and a bounded
exact-device Terminal harness; compiled vendor runtimes/drivers are not bundled.

The owner identifies A1990; macOS lists Radeon Pro 560X and Intel UHD 630 with
Metal support. Actual Metal and OpenCL process probes expose no GPU; the cause is
not established. The local Radeon harness returns **unrun (exit 3)** with no GPU
cases executed, no fallback and no performance claim. The owner authorized this
Mac's GPU test; phone/two-phone hardware acceptance stays paused. See
[Metal guide](MACOS_METAL.md) for a concrete normal-Terminal qualification command.

The actual Swing CPU panel renders correctly at 1280x820 and 1000x700 with thin
header/status strips, retaining approximately 75 additional pixels of editor
height versus alpha.3. Headless rendering does not qualify native GUI interaction.
The [platform overview](SOFTWARE_STACK.md), [AMD matrix](AMD_COMPATIBILITY.md),
[NVIDIA matrix](NVIDIA_COMPATIBILITY.md) and AI Services plan (archived)
record implementation status separately from proposed enterprise/model services.

## Post-alpha.4 Metal JSON contract fix — 2026-10-08

The owner's normal Terminal reports the exact Radeon and Intel devices. Its first
qualification attempt fails with `Device or completion mismatch` and no recorded
passed cases. The report is preserved; it is not counted as successful qualification.
The CLI's default JSON serializer omitted the default-valued `backend` and
`cpuVerified` properties. A new wire-format fixture reproduces the missing backend
assertion before the fix (**one failing test**); that fixture uses no physical GPU.
Making those fields required restores explicit verification metadata after the
existing completion and CPU checks. The harness still rejects absent/false flags,
wrong devices and incomplete commands, and retains bounded metadata for diagnosis.

After the source fix, `./gradlew --offline --no-daemon --max-workers=1 test installDist
distZip` succeeds in **28s**: **39 JVM cases, 37 pass, two unavailable GPU skips,
zero failures/errors**. Native build/CTest: **two passes**. Python script checks:
**six passes**, including four metadata-contract cases; these are fixtures, not GPU
qualification. No native kernel, numerical tolerance or device fallback was changed.

An initial Gradle invocation could not create its local socket under the current
sandbox (`Operation not permitted`); it ran after the specific network permission
was granted. This permission does not demonstrate GPU access. The Radeon
Terminal rerun was pending at this build; its subsequent result is recorded below.
This fix's new OS CI results were also pending at this build. Published alpha.4
archives are unchanged; the corrected working-source distribution must be rebuilt.

The subsequent [OS CI run 37714848101](https://github.com/sabbirimon/HyperL/actions/runs/37714848101)
passes all Windows, Ubuntu and macOS jobs at source `37a8081`, including the JSON
regression and script contract checks. CI runner tests remain separate from the
owner's physical Radeon execution below.

## Owner-Terminal Radeon Metal execution — 2026-10-08

The saved retry report records **`passed-listed-cases` on AMD Radeon Pro 560X** at
07:54:17 Bangladesh time. Inspection confirms four passed GPU cases (3, 257 and
65,536-element multiply/ReLU; 5-element multiply/add/ReLU), exact Radeon metadata,
managed storage and confirmed completion. The strict harness verifies CPU results.
Overflow before ReLU is the fifth case: expected rejection with no GPU dispatch.
The [hardware record](A1990_METAL_VALIDATION.md) preserves the report's hash,
provenance and observed timings. The initial failed report remains unchanged.

At 65,536 elements, the report observes approximately **0.094 ms GPU interval**,
**2.160 ms submit/wait** and **462.787 ms full CLI wall time**. Startup, IO,
compilation, transfers and CPU verification are included in the CLI measurement;
one run does not establish throughput or a CPU speedup. The restricted agent/JVM
test context's two GPU skips remain separate from this owner's hardware run.
This qualifies these workloads on this exact Radeon, not all AMD devices, Intel
UHD 630 execution, full models, ROCm/HIP or cluster capacity. Phone tests stay paused.

## Model format support — 2026-11-06 development

Read [format support and commands](MODEL_FORMATS_2026-11-06.md) for the new bounded inspector and standard-Llama SafeTensors importer into the existing JAX decoder. 106 Python tests passed with JAX enabled, including synthetic conversion/logit/token equivalence. Other format candidates remain adapter-required; this is not universal model or hardware qualification.

On 2026-11-24 the protected store repaired a corrupted Flax checkpoint fragment, exported the original digest and decoded the original four tokens. In a separate SafeTensors trial, a human chose an edit that restored one known reply from a damaged GPT-2 fixture. The Python suite ran 131 cases with two skips. All six CTest cases passed. The GPU-feature Rust suite passed with the physical GPU projection case ignored. Experiment and limits (archived)
