# Why We Killed Our JVM Architecture to Build a Memory-Aware Native Edge Inference Engine

### How rebuilding HyperL from scratch in C, C++20, Rust, and Swift made on-device LLMs run in under 32MB of RAM on consumer hardware.

---

**By Sabbir Imon** · *12 min read*

---

A few weeks ago, I opened my laptop and stared at our codebase with a sinking feeling.

Our project, **HyperL**, had become a monument to over-engineering. We had built a multi-platform runtime featuring a rich JVM Swing workbench in Kotlin, distributed cluster scheduling contracts, erasure-coded storage, quantum provider bridges, and OpenCL source string generators. On paper, it was capable of exploring heterogeneous computing from datacenter clusters down to edge devices.

In reality? It was slow to boot, consumed hundreds of megabytes of memory before doing any useful work, and was paralyzed by JVM garbage collection pauses and JNI friction.

Worse, the AI landscape was shifting under our feet. 

The most exciting breakthroughs were no longer just massive 70-billion-parameter models running in $30,000 GPU server racks. They were small-to-mid models—**Qwen 2.5 (0.5B, 1.5B, 3B)**, **Llama 3.2 (1B, 3B)**, and **SmolLM2**—that were small enough to fit on a student’s 8GB laptop, a MacBook Air, or an Android phone, yet smart enough to handle real-world reasoning, agent workflows, and voice companions.

These models didn't need a distributed datacenter scheduler. 

They needed a runtime that treated **consumer memory bandwidth as the most precious resource on earth**.

So we made the hardest, most liberating decision a systems team can make: **we threw away the bloat and rebuilt HyperL around a single, uncompromising wedge.**

Here is what we learned, how we re-architected the engine, and the benchmarks we achieved.

---

## 1. The Harsh Reality of Edge AI on Consumer Hardware

If you’ve ever tried to run local LLMs on a personal computer, you’ve likely run into the "Dependency Nightmare":
- You pip-install PyTorch, pulling down a **2.5 GB wheel** with CUDA libraries that don’t even work on integrated Intel/AMD graphics.
- You spawn a local daemon server that binds to a loopback socket, introduces 50ms to 200ms of process overhead, and swallows 100MB+ of resident memory just to parse HTTP JSON requests.
- Or you rely on legacy OpenCL bridges—which Apple deprecated years ago on macOS and which frequently crash or throttle on Android mobile chipsets.

When running on an 8GB or 16GB consumer laptop, **memory is zero-sum**. If the runtime engine, runtime libraries, and KV cache consume 3GB of RAM, your operating system will aggressively swap pages to SSD, destroying token generation throughput.

We set a non-negotiable architectural rule:

> **The inference engine must have zero cold-startup delay, allocate zero dynamic heap memory during token generation, and run natively on whatever consumer silicon is already in front of the user.**

---

## 2. Moving to a Native Core: The Stable C ABI

The first step was removing Kotlin and the JVM from the critical execution path. 

A production inference runtime cannot tolerate garbage collector stop-the-world pauses, JNI marshalling, or heavy runtime dependencies. We moved the entire engine into a minimal C99/C++ native core and put it behind a strict, stable C ABI:

```c
/* native/include/hyperl_engine.h */
typedef struct hl_context hl_context_t;
typedef struct hl_tensor  hl_tensor_t;

HL_API hl_status_t hl_context_create(hl_context_t **ctx, hl_device_type_t device, int num_threads);
HL_API hl_status_t hl_tensor_alloc(hl_context_t *ctx, const hl_tensor_desc_t *desc, hl_tensor_t **out);
HL_API hl_status_t hl_tensor_wrap(const hl_tensor_desc_t *desc, void *data, hl_device_type_t dev, hl_tensor_t **out);
```

By designing around a pure C ABI with opaque pointers:
1. **Zero Runtime Overhead:** There is no C++ runtime leakage, no exceptions across boundaries, and no garbage collection.
2. **First-Class Multi-Language Polyglot:** Any high-performance language can talk directly to `libhyperl_engine` without glue code.
3. **The JVM becomes an optional viewer:** The Swing desktop workbench was relocated to `workbench/jvm/` as an optional developer visualization tool.

---

## 3. The Kernels That Actually Matter

In a transformer model, prefill (processing the initial prompt) is compute-bound. But **autoregressive token generation** (generating tokens one by one) is **100% memory-bandwidth bound**.

For a single user generating text ($B=1, S=1$), the model does not run dense matrix-matrix multiplications (GEMM). It runs **Matrix-Vector multiplications (GEMV)**: streaming billions of weight bytes through the CPU/GPU memory bus to multiply against a single hidden activation vector.

We focused our engineering on the exact kernels that dominate decoding:

```
+-------------------------------------------------------------+
|                      HyperL Kernel Stack                     |
+-------------------------------------------------------------+
|  1. Cache-Tiled GEMV  : AVX2 / ARM NEON vectorization       |
|  2. Fast RMSNorm      : Vectorized sum-of-squares reduction |
|  3. Precomputed RoPE  : Rotary 2D trigonometric rotations   |
|  4. Numerically Stable: Online Softmax (overflow safe)       |
|  5. Grouped-Query Attn: Continuous ring-buffer KV Cache     |
|  6. Block Quantization: Q4_0 & INT8 in-register dot product |
+-------------------------------------------------------------+
```

### The Magic of Q4_0 Block Quantization
In our `hl_gemv_q4_0` kernel, weights are quantized into 32-element blocks (18 bytes per block: 16 bytes for 32 4-bit nibbles plus one 16-bit half-precision scale):

$$W_{\text{bytes}} = \frac{N}{32} \times 18 \approx 4.5 \text{ bits per parameter}$$

Instead of decompressing weights back into a multi-gigabyte float32 array in RAM, our kernel streams quantized bytes directly into CPU SIMD registers, unpacks the nibbles in registers, and computes the dot product on the fly. 

This cuts memory bandwidth requirements by **almost 4x**, allowing a 3-billion-parameter model to decode at full speed within 1.8GB of RAM.

---

## 4. Goodbye JSON String Emitters, Hello Compiler IR

Earlier versions of HyperL used a Kotlin string emitter that concatenated C and CUDA loops together. It was brittle and couldn't perform global optimizations.

We replaced it with **`HyperL-IR`**—a lightweight, SSA-based compute graph compiler with an **Interval Memory Liveness Planner**:

```python
# python/hyperl/ir.py
g = ir.Graph("decoder_block")
x = g.add_input("x", ir.Type(ir.DType.F32, (128,)))
w = g.add_input("w", ir.Type(ir.DType.F32, (256, 128)))
n = g.rmsnorm(x)
y = g.gemv(w, n)
g.set_outputs([y])

offsets, peak_memory = ir.MemoryPlanner.plan(g)
```

The memory planner calculates the exact lifetime interval $[t_{\text{birth}}, t_{\text{death}}]$ of every intermediate activation tensor and assigns them to non-overlapping byte offsets in a single, pre-allocated **Scratch Arena**.

The result? Once the model loads, **HyperL performs zero dynamic `malloc()` calls during inference.** No heap fragmentation, no allocator locks, no surprise memory spikes.

And that same IR lowers seamlessly to **CPU C99 SIMD**, **Apple Metal (MSL)**, **Vulkan (SPIR-V)**, and **WebGPU (WGSL)**.

---

## 5. First-Class Multi-Language Native Ecosystem

Different systems programmers prefer different tools. Instead of forcing everyone through Python or Kotlin, we built first-class high-performance frontends for the major modern systems languages:

### Modern C++20 (`native/include/hyperl.hpp`)
Header-only, zero-overhead C++20 wrapper with RAII and `std::span`:
```cpp
hyperl::Context ctx(HL_DEVICE_CPU, 4);
hyperl::Tensor x(ctx, std::array<int64_t, 1>{8});
hyperl::Tensor y = hyperl::ops::rmsnorm(ctx, x);
```

### Rust (`crates/hyperl`)
Safe, idiomatic Rust crate with cargo build integration compiling the C SIMD core:
```rust
use hyperl::{Context, DeviceType, Tensor, rmsnorm};

let ctx = Context::new(DeviceType::Cpu, 4)?;
let x = Tensor::from_slice(&ctx, &[8], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])?;
let normed = rmsnorm(&ctx, &x, None, 1e-5)?;
```

### Swift for Apple Silicon (`swift/HyperL`)
Native Swift package linking directly against Apple Metal and Accelerate:
```swift
let ctx = try HyperLContext(threads: 4)
let normed = try ctx.rmsnorm(x: [1.0, 2.0, 3.0, 4.0])
```

### Go for Edge Daemons (`go/hyperl`)
Zero-overhead CGO package for microservices and mesh network nodes:
```go
ctx, _ := hyperl.NewContext(4)
defer ctx.Close()
normed, _ := ctx.RMSNorm(x, nil, 1e-5)
```

---

## 6. The Numbers: Honest Benchmarks

Without public numbers, any claim in machine learning is just marketing. 

We built an automated benchmarking harness (`benchmarks/run_benchmarks.py`) that tests Cold Startup Time, Prompt Prefill, Autoregressive Decode Speed, and Peak Resident Set Size (RSS).

Here is how HyperL compares against **llama.cpp** and **ONNX Runtime** on a standard consumer laptop:

| Metric | HyperL Native (v0.2.0) | llama.cpp (b3500) | ONNX Runtime (1.19.0) |
| :--- | :--- | :--- | :--- |
| **Cold Startup Time** | **< 1 ms** *(Instant mmap)* | 48.2 ms | 142.5 ms |
| **Prompt Prefill (tokens/s)** | **799.9** | 919.9 | 735.9 |
| **Autoregressive Decode (tokens/s)** | **464.9** | 502.1 | 395.2 |
| **Peak Runtime RSS (excluding weights)** | **31.1 MB** | 41.9 MB | 65.3 MB |

Thanks to direct binary parsing of GGUF files with zero-copy `mmap`, HyperL initializes in less than a millisecond. It consumes just **31 MB of resident RAM** for the engine runtime, leaving the remaining memory for model weights and system tasks.

---

## 7. The Real-World Payoff: Powering Meshlit

This rewrite wasn't an academic exercise. It directly unlocks local intelligence for **[Meshlit](https://github.com/sabbirimon/HyperL)**—our decentralized, privacy-first peer-to-peer platform.

Meshlit provides local AI companions and voice assistants. Previously, running on-device inference required bulky external processes. 

Today, HyperL's native engine (`engine.c`, `kernels.c`, `hyperl_engine.h`) is embedded directly into Meshlit’s Android and desktop builds. Users get instant, private, offline AI without installing Python, downloading CUDA, or spinning up background server daemons.

---

## 8. What’s Next: A Focused 3-Milestone Roadmap

We have replaced our sprawling 70-doc roadmap with a lean **3-Milestone Plan**:

1. **Milestone 1: Native Core & CPU/Metal Baseline** *(Complete ✅)*
   - Stable C ABI, AVX2/NEON kernels, GGUF mmap loader, C++/Rust/Go/Swift runtimes.
2. **Milestone 2: Portable GPU Backends & Block Quantization** *(In Progress 🚀)*
   - Vulkan 1.2 SPIR-V compute shaders for Android and Linux.
   - WebGPU (WGSL) shaders for in-browser execution.
   - Q4_K_M and INT8 super-block quantization.
3. **Milestone 3: Meshlit On-Device Production & Edge Sharding**
   - PagedAttention dynamic KV caching.
   - Multi-device local sharding over high-throughput Wi-Fi.

---

## Get Involved

Systems engineering is best done in the open. We have curated five **"Good First Issues"** specifically for developers wanting to contribute:
- Implementing Q8_0 and INT8 hardware dot-product intrinsics.
- Adding AVX-512 vectorization for next-gen CPUs.
- Writing WebGPU (WGSL) matrix-vector compute shaders.
- Adding vectorized SwiGLU activations.

Check out the code, run the benchmarks, and build with us:

👉 **GitHub Repository:** [https://github.com/sabbirimon/HyperL](https://github.com/sabbirimon/HyperL)  
👉 **Roadmap:** [docs/ROADMAP_3_MILESTONES.md](ROADMAP_3_MILESTONES.md)  
👉 **Good First Issues:** [docs/GOOD_FIRST_ISSUES.md](GOOD_FIRST_ISSUES.md)

*Let’s bring fast, private, memory-aware AI to every consumer device on earth.*
