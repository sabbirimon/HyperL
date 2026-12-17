# Memory-aware HyperL

## Rust memory checks · 17 December 2026

Run `hyperl-cli memory` for total and estimated available bytes, the working budget, minimum reserve and pressure. The ceiling applies to estimated use by the entire system. Hardware and other processes can change between samples. These checks provide admission and cancellation, without an OS guarantee.

| Physical memory visible to the process | Desktop maximum | Android maximum |
| --- | ---: | ---: |
| Up to 4 GiB | 80% | 75% |
| Over 4 through 8 GiB | 85% | 80% |
| Over 8 through 16 GiB | 90% | 85% |
| Over 16 GiB | 95% | 85% |

`HYPERL_MAX_USAGE_PERCENT` accepts 50–95 and can only lower the device ceiling. Desktop jobs get at most half of the available space above the reserve. Android jobs get at most one third, limited further to one eighth of total memory or 512 MiB, whichever is smaller. Unknown RAM blocks new work. Under pressure the working budget falls to zero.

The Mac estimate uses free and inactive pages together with the kernel pressure signal. Linux uses MemAvailable and visible cgroup memory limits. Windows checks physical and commit headroom. Android reads the phone's own MemAvailable. Encrypted dataset operations share in-process reservations, check RAM and storage at chunk boundaries, and cap reads of keys, metadata and chunks. See [guarded testing](BUILD_AND_TEST.md) before running large suites.

### Native engine and Studio

Use **Check memory** before a run. **RAM usage ceiling** affects this Studio session. The tensor byte budget remains a separate upper bound. The engine checks memory during input verification and every 250 ms during long CLI jobs. CPU projections use mapped input and a private staging file, producing at most 16 MiB per tile on desktop or 2 MiB on Android. Auto worker count can decrease with headroom. Explicit counts that exceed capacity are refused. A failed or cancelled job does not publish a partial output. Forced termination can leave temporary files behind.

**Cache model** is opt-in. Select a trusted local folder that supports private files, locks and atomic publication. The model stays there unencrypted until you remove its SHA-256-named copy in `hyperl-cache-v1`. Each reuse verifies the digest. The quota covers the entire cache. Free space checks retain at least 5% of the volume on desktops and 10% on phones, with minimum reserves of 256 and 512 MiB. A cache hit is allowed without space for another copy. Do not use cloud-synced or shared folders for private models. Inputs must stay immutable while mapped. File-backed data still consumes page cache and can incur I/O latency.

```sh
hyperl-engine memory
hyperl-engine cache MODEL.safetensors SHA256 PRIVATE_DIRECTORY QUOTA_BYTES
```

For dedicated high-bandwidth memory, use **Selected GPU has HBM** only after verifying the physical adapter. Alternatively change the `gpu:` prefix to `hbm:` on an exact adapter name for project or bench. The driver does not identify the memory technology here. This setting requires a discrete adapter plus a usable Metal working-set estimate or a Vulkan device-local heap with EXT_memory_budget. It rejects ambiguous heaps, missing telemetry and shared-memory adapters. Leave at least 20% of the reported GPU budget free. Metal counters are per device in this process and cannot describe all other clients. Ordinary GPU jobs without telemetry have a 32 MiB compatibility ceiling. No GPU memory is added to host RAM. The same user tensor budget still applies. Physical HBM execution remains unverified.

## Historical JVM memory policy

[CUDA migration and accelerator support](CUDA_MIGRATION.md)


The standalone alpha observes its JVM heap limit/usage and, when exposed by the
JDK management interface, operating-environment total/free memory. These values
can describe a container rather than a physical host. They are a timestamp-free
point-in-time snapshot, not a reservation, RSS measurement or available accelerator
memory. Missing provider information stays null.

## Working feature

```sh
bin/hyperl capabilities
bin/hyperl memory-plan examples/elementwise.json examples/inputs.json
bin/hyperl run examples/elementwise.json examples/inputs.json 1048576
```

The optional final argument selects a CPU memory budget in bytes (1 byte–1 GiB,
default 16 MiB). It cannot lift the `hyperl/1` format's 1,048,576 retained-float
limit. The GUI's **Memory plan** button displays the same report; Run uses the
default policy. No native GPU memory capacity is inferred from this CPU report.

Planning validates every DAG shape before execution, counts input and retained
vectors, caller input storage, copied inputs and returned output, then adds a
32-byte estimate per array and 64 KiB workspace allowance. This is an estimate,
not a universal JVM layout formula or a bound on total process RSS. Parsed JSON,
UI, native drivers, crypto and unrelated tasks consume additional memory.

CPU execution rejects before copying its input arrays if the estimate exceeds
either the selected budget or observed JVM heap headroom. Headroom is half the remaining
JVM heap after a 32 MiB reserve. Environment free memory is a separate
pressure advisory: free pages do not account for all OS-reclaimable memory, so
that value alone cannot safely determine admission. It also rejects a graph exceeding the retained-vector
format limit. A valid plan is not a promise of future allocation success: other
processes/threads can consume memory immediately afterward. JVM allocation
failure and OS memory pressure still need operational handling; the CLI does not
pretend that it reserved memory or disabled the OS's paging policy.

Encrypted local dataset import/export keeps 4 MiB chunks and independently
bounded authenticated manifest records. Before starting, it checks at least
32 MiB of the same conservative observed headroom for array/crypto work. It
requires explicit destinations and quotas; it never silently spills a kernel,
creates a swapfile, evicts another process, installs a driver or changes clocks.
Disk IO may still fail if storage runs out or permissions change.

## Memory tiers and later SDK

Reports distinguish JVM_HEAP, SYSTEM_RAM, HBM, GDDR, DDR_LPDDR, UNIFIED_GPU, SRAM,
CXL_NUMA and SSD_NVME. Only the actually observed heap/environment has capacity.
Published alpha.5 cannot identify those provider domains. Alpha.6's separate
[distributed worker](DISTRIBUTED_EXECUTION.md) additionally observes bounded Linux
NUMA subsets, owner-selected filesystem capacity and selected OpenCL/Metal
memory metadata. Heap/NUMA/unified sharing is explicit. Metal working-set advice
is not capacity; unknown free VRAM, HBM/DDR technology, bus width/rate and SSD/NVMe
identity remain unknown. Observations do not reserve physical allocations.

Later qualified native adapters will expose separate capacity/availability,
allocation domains, shared-pool identities, alignment, locality, coherency,
bandwidth/latency observations and source/time/driver evidence. Shared CPU/GPU
memory must be counted once, and capacity must never be derived from a vendor
name. Native admission must include weights, activations, KV caches, staging,
workspace, pinned transfers and competing reservations.

The full SDK remains a later milestone: caller-controlled arenas, versioned
allocation/buffer ownership, pressure callbacks, release/cancellation, bounded
pools, lifetime-based reuse, out-of-core partitioning, encrypted owner-selected
SSD/NVMe spill and transfer-cost routing. HBM/local GPU memory gets priority only
when actual measurements show benefit and the numerical/ownership contracts hold.
Cluster memory is per allocation domain and node; remote memory is not a free
extension of local RAM. Recompute, quantization and precision changes need explicit
semantics rather than automatic output changes.

## Evidence and references

Memory tests exercise real heap observation and deterministic policy cases for
caller/copy accounting, low budget, low observed free memory, whole-graph limits,
shape mismatch and rejection before input copying. Deterministic snapshots test
policy; they are not hardware observations. Native C ABI retains its existing
fixed vector limit; this JVM policy does not govern arbitrary C callers or GPU VRAM.
See [validation](VALIDATION.md) for the actual run outcome.

Quantum state-vector simulation has a separate Python qubit/amplitude-work budget;
it does not use this JVM admission report or add qubits to cluster RAM capacity.
Provider job shots, result bounds and simulation costs remain distinct from f32
buffer bytes. See quantum scope (archived) and the
precision/HPC plan (archived) for future typed allocation contracts.

Primary interfaces: [JDK Runtime heap methods](https://docs.oracle.com/en/java/javase/21/docs/api/java.base/java/lang/Runtime.html),
[JDK OperatingSystemMXBean environment observations](https://docs.oracle.com/en/java/javase/21/docs/api/jdk.management/com/sun/management/OperatingSystemMXBean.html),
and [Linux cgroup v2 memory controls](https://docs.kernel.org/admin-guide/cgroup-v2.html).
No cgroup, kernel or memory-controller settings are modified by this alpha.
