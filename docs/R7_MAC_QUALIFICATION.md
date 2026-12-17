# HyperL on a Mac and SHARP AQUOS R7

## Guarded pair check · 17 December 2026

The Intel Mac and A202SH split a 64 × 64 F32 projection at row 32. Each endpoint admitted its own half independently. All three CPU/CPU and three CPU/Adreno 730 Vulkan runs matched the independent integer reference. Both temporary phone directories were removed. The host selected 90% and the phone 85%, with a 512 MiB cap for the mobile job. These small fixtures check correctness and admission only.

```sh
python3 benchmarks/paired_android.py --pair-only --host engine/target/release/hyperl-engine --phone engine/target/aarch64-linux-android/release/hyperl-engine --model A202SH --transport TRANSPORT_ID --gpu auto
```

Use the exact Vulkan adapter from the target in place of `auto` for GPU pairing. Both binaries must implement the memory report. Use the ADB installation that owns the active server.

Measured on 16 December 2026 with native Rust release builds, an Intel Mac on macOS 15.8.3 and an A202SH on Android 14. The Mac was the coordinator. No phone files or private model prompts were used.

## Which processor to use

For ten identical 256-square projections on this Mac, the measured setup plus ten warm medians estimates **19.5 ms on CPU** and **36.1 ms on AMD Metal**. The AMD median would cover its extra setup cost around run 72. It had a worse p95. This is an extrapolation from 20 warm samples with the same immutable inputs. It is not an LLM throughput estimate.

| Device for 256 × 256 F32 | Setup ms | Warm median ms | Warm p95 ms |
|---|---:|---:|---:|
| Mac CPU · 1 worker | 2.72 | 15.47 | 17.71 |
| Mac CPU · 16 workers | 3.15 | 1.63 | 2.33 |
| Radeon Pro 560X · Metal | 22.47 | 1.36 | 5.07 |
| Intel UHD 630 · Metal | 21.24 | 9.71 | 13.52 |
| R7 CPU · 7 workers | 1.75 | 8.62 | 11.72 |
| R7 Adreno 730 · Vulkan | 51.24 | 8.43 | 29.10 |

The earlier Mac auto CPU warm median was 1.57 ms. Cold auto CPU changed from 38.16 to 36.45 ms, AMD from 61.25 to 61.67 ms. Three cold launches per case do not establish a general speedup. Earlier GPU runs lacked a resident benchmark. The new engine keeps the selected adapter, pipeline, buffers and readback resources for repeated projections. Studio offers an explicit comparison and checks matching result hashes before advising.

## Two-device checks

The host split X by row, retained rows 0–127, sent rows 128–255 plus all weights over USB ADB, ran both halves concurrently and reassembled the result. **5/5** outputs matched the independent integer oracle byte for byte. Elapsed times including transfer and process start were 836.698, 655.757, 614.798, 672.814 and 599.212 ms. Median **655.757 ms** versus **36.455 ms** for one Mac auto CPU launch. Keep this job local. The hardware check removed its temporary phone files.

[MeshLit wireless checks](https://github.com/sabbirimon/meshlit/blob/feature/native-rust-c-goose-2026-12-11/docs/MAC_R7_LINK.md) separately use the MeshLit embedded HyperL sum API and small random vectors. They do not run these GPU projections over Wi-Fi.

## Reproduce

Use the [earlier Mac report](evidence/hl-reference.json), [resident Mac report](evidence/hl-new.json) and [R7 and USB report](evidence/hl-r7-evidence.json) for binary hashes, shapes 16, 64 and 256, and per-device timing. Each output is checked against integer sums representable exactly in F32. Replace the transport ID and exact adapter names with those reported by the connected devices.

```sh
cargo build --locked --release --features gpu --manifest-path engine/Cargo.toml
(cd engine && cargo ndk -t arm64-v8a -P 28 build --locked --release --features gpu)
python3 benchmarks/resident_projection.py engine/target/release/hyperl-engine \
  --adapter 'Metal/AMD Radeon Pro 560X' --adapter 'Metal/Intel(R) UHD Graphics 630'
python3 benchmarks/paired_android.py --host engine/target/release/hyperl-engine \
  --phone engine/target/aarch64-linux-android/release/hyperl-engine \
  --transport 1 --model A202SH --gpu 'gpu:Vulkan/Adreno (TM) 730'
```

The Mac run used Rust 1.100.0 and Android NDK 28.2.13676358. Rust CPU and GPU suites, both physical Metal paths and Tk comparison tests passed. Six CTests passed. The scripts suite ran 132 tests with one optional IREE skip.

## Next experiment

[CubeCL autotuning](https://github.com/tracel-ai/cubecl#autotuning) informed the measured selection approach. [exo](https://github.com/exo-explore/exo) considers topology and link performance. Before distributing a job, measure a warm retained worker, account for transferred bytes, link jitter and setup, and compare a full verified result against a local control. Repeat with different inputs, model weights and a thermal soak. Keep automatic switching off until that evidence exists.
