# HyperL programming and diagnostics

**Developer preview · 17 December 2026**
Start with the CPU, verify a known answer, then choose a second backend. This guide targets the Python source preview and the separately packaged native engine. Older Studio releases have their own feature sets.

## 1. Run a vector in three lines

If you installed the matching wheel with a bundled CPU library, run this outside the checkout.

```python
from hyperl.vectors import Vectors
cpu = Vectors.bundled()
print(list(cpu.run("weighted_relu", x=[-1, 2, 3], w=[2, 3, 4])))
```

Expect `[0.0, 6.0, 12.0]`. Each pair of input elements is multiplied. ReLU replaces negative results with zero. No model, account, GPU or network is required. The bundled loader checks the library against its manifest. Verify the archive separately against a trusted checksum before installing it.

### Build from source instead

From the root of a reviewed checkout, with CMake, a C/C++ compiler and Python 3.12 available, run the following in a POSIX shell. Keep the virtual environment separate from the system interpreter.

```sh
python3 -m venv .venv
. .venv/bin/activate
cmake -S . -B build/native -DCMAKE_BUILD_TYPE=Release
cmake --build build/native --config Release --target hyperl_cpu_runtime --parallel 2
export PYTHONPATH="$PWD/python"
export HYPERL_TEST_CPU="$PWD/build/native/libhyperl_cpu_runtime.dylib"
python examples/vector_demo.py
```

On Linux select `libhyperl_cpu_runtime.so`. In Windows PowerShell use `$env:PYTHONPATH="$PWD\python"` and point `$env:HYPERL_TEST_CPU` at the absolute path to the built `hyperl_cpu_runtime.dll`, often under `build\native\Release`. The variable supplies the reviewed library path to the example. The runtime does not search for native libraries automatically. Use `Vectors(os.environ["HYPERL_TEST_CPU"])` in a source checkout. A pure Python install alone contains no native binary.

## 2. Write a kernel

```python
import os
from hyperl.vectors import Vectors, kernel

@kernel
def score(x, w, bias):
    return (x * w + bias).relu()

runtime = Vectors(os.environ["HYPERL_TEST_CPU"])
values = dict(x=[-1, 2, 3, 4, 5], w=[2, 3, 4, 5, 6], bias=[1]*5)
print(runtime.placement(5))
print(list(runtime.run(score, **values)))
```

Expect one range from 0 through 4 and `[0.0, 7.0, 13.0, 21.0, 31.0]`. The decorator calls trusted Python once to construct a validated `Program`. Each expression produces a named graph step. Do not load untrusted Python. For a data-only graph, use `Program.from_dict` on bounded JSON.

| Contract | Practical rule |
| --- | --- |
| Input | 1–8 named, equally sized, finite f32 vectors. Use letters first, then letters, digits or underscores, up to 32 characters. Reserve `cancelled` for the launch callback. |
| Expression | Use `+`, `*` and `.relu()` on symbolic inputs. Supply full vectors for constants. Avoid scalar broadcasting, comparisons and data-dependent Python branches. |
| Limits | Up to 64 steps, 262,144 elements per vector and 1,048,576 retained graph elements. Start with small batches. |
| Reduction | Run `cpu.run("sum", x=[1,2,3])` on a single native CPU. Changing the summation order can change the result. |
| Output | A host `array('f')`. Convert to a list only for small displays. The preview makes copies for validation. |

## 3. Pair two backends

Keep the kernel and the input unchanged. For the optional framework adapter install a reviewed PyTorch distribution compatible with your device in the same environment.

```sh
python examples/vector_demo.py cpu torch:cpu
python examples/vector_demo.py cpu cuda:0
```

The first command uses two implementations on one CPU. The second requires a CUDA-enabled build and an accessible GPU. Other explicit selectors include `rocm:0` and `xpu:0` with matching runtimes. No accelerators are selected automatically. The vector launcher accepts one or two distinct targets. A pair consumes at least two elements. The first gets the extra element in an odd split.

```python
from threading import Event

cancel = Event()
pair = Vectors(os.environ["HYPERL_TEST_CPU"], devices=("cpu", "torch:cpu"))
print(pair.placement(5))  # (('cpu', 0, 3), ('torch:cpu', 3, 5))
result = pair.run(score, cancelled=cancel.is_set, **values)
assert list(result) == [0, 7, 13, 21, 31]
```

Connect Stop to `cancel.set()` from another thread. Each backend receives its own slice. The PyTorch path checks its result against the native reference. A failure cancels outstanding work at the next checkpoint and suppresses partial output. A submitted device command may still finish. Use a new event on retry. The launch budget covers an estimate of vector buffers. Framework startup, Python objects and drivers have separate costs.

This is single-host, equal-range scheduling. It does not pool RAM or VRAM. For real phone pairing, use the native branch's `docs/R7_MAC_QUALIFICATION.md` and select the exact ADB transport. The phone benchmark uses synthetic tensor fixtures and a separate native projection path. Check both budgets before dispatch and test recovery with disposable data.

## 4. Move between Python, the CLI and C++

```python
import json
from pathlib import Path
from hyperl import Program
program = Program.from_dict(json.loads(Path("examples/elementwise.json").read_text()))
inputs = json.loads(Path("examples/inputs.json").read_text())
print(list(runtime.run(program, **inputs)))
```

This produces the same three numbers as the first recipe. In an extracted native kit, validate the graph and inspect generated code. Run these from the folder containing `bin` and `examples`.

```sh
./bin/hyperl-cli validate examples/elementwise.json
./bin/hyperl-cli emit c99 examples/elementwise.json
./bin/hyperl-cli emit cuda examples/elementwise.json
./bin/hyperl-example
./bin/hyperl-tensor-example
cmake -S examples/sdk-cmake -B consumer-build -DCMAKE_PREFIX_PATH="$PWD"
cmake --build consumer-build --config Release --parallel 2
ctest --test-dir consumer-build -C Release --output-on-failure
```

The first command should report `valid hyperl/1 inputs=2 steps=2`. Emission generates source only. The CMake example shows installed include paths, link targets and result checks. Inspect the ABI version, status and output length on each call. Keep buffers alive until completion. Run the CPU oracle before compiling for a physical device. CUDA binary compatibility and vendor libraries are separate projects.

## 5. Monitor and analyze a slow job

1. Record the source revision, OS, runtime version, exact device, worker count, shape, data type and input digest. Keep paths, prompts, raw rows, keys and model contents out of shared logs.
2. Run `./bin/hyperl-cli memory` and `./bin/hyperl-engine memory`. Check `pressure`, `available_bytes`, `reserve_bytes` and `budget_bytes`. Zero budget means wait, reduce competing work or shrink the job. A maximum of 95% applies only on eligible large desktops. The 16 GiB Intel Mac used 90% and the tested phone 85%. These ceilings apply to whole-system use.
3. Run `./bin/hyperl-engine processors` to enumerate adapters. Record the one actually used and verify numerical output. Discovery alone cannot establish acceleration.
4. In the native source checkout, use the guarded benchmark below. Install the supervisor dependency in the virtual environment. The benchmark requires Rust on PATH. Replace the executable path if using a kit. Keep the JSON and supervisor stderr separate.

```sh
python -m pip install psutil==7.2.2
python scripts/guard_memory.py --mib 2048 --seconds 600 -- python benchmarks/resident_projection.py engine/target/release/hyperl-engine > reference.json
```

Compare the same input, weight and output hashes across runs. Start with the cold median for short-lived commands, the warm median for repeated work and p95 for slow responses. Report setup, transfers and end-to-end latency separately. Compare one change at a time. Reject speedups that alter the output outside the agreed tolerance.

| Intel Mac CPU fixture | One worker warm median | Auto warm median | Auto cold median |
| --- | ---: | ---: | ---: |
| 16 × 16 | 0.014 ms | 0.016 ms | 31.715 ms |
| 64 × 64 | 0.241 ms | 0.250 ms | 34.025 ms |
| 256 × 256 | 15.975 ms | 1.626 ms | 35.642 ms |

These are three fresh process runs and 20 warm repetitions per configuration on one Intel Mac. The tiny workloads show why launch overhead matters. These measurements concern F32 projection, with no chat latency, language model generation or GPU throughput measured. For streaming data see [Database batches and editing](DATABASES.md).

## 6. Troubleshoot by symptom

| Symptom | Inspect | Recovery |
| --- | --- | --- |
| Wheel rejected on a compatible Intel Mac | Compare `sw_vers` and Python's `platform.mac_ver()`. Older builds can report 10.16. | On a verified macOS 15+ Intel host try `SYSTEM_VERSION_COMPAT=0 python -m pip install ./FILE.whl`. Never rename a wheel to bypass architecture checks. |
| Library missing or ABI mismatch | Check the absolute path, architecture and matching revision. | Rebuild the runtime or use a matching platform wheel. Remove an accidental source checkout from PYTHONPATH when testing an installed wheel. |
| Shape or finite-value error | Check all lengths, missing columns, nulls, and whether multiplication overflows f32. | Reproduce with three rows. Correct the data explicitly. Avoid silent row drops. |
| Memory refusal or system lag | Compare budget before and during work. Check OS memory pressure, swap and disk space. | Stop new launches. Reduce batch size, worker count or context. A disk cache still consumes space and page cache. Keep private models out of shared caches. |
| Device unavailable | Check the exact selector, framework build, driver, runtime and hardware. | Choose a verified target explicitly. Do not count a CPU run as a GPU result. |
| Pair stalls or disconnects | Record the last completed range and endpoint state. | Cancel, wait for both sides to quiesce, discard partial output, reconnect and replay only idempotent work using a fresh request. |
| Crash or unexpected restart | Preserve the OS diagnostic report and timestamps. Separate pressure, GPU, thermal and power evidence. | Avoid repeating the high-load job on an unstable machine. Start with the smallest CPU fixture after recovery. A memory guard does not diagnose a kernel panic. |

## 7. Regression checks

```sh
python python/tests/test_preview.py --library "$HYPERL_TEST_CPU" -v
python -m unittest discover -s python/tests -p test_vectors.py -v
python -m unittest discover -s python/tests -p test_database.py -v
```

Run from the source root with the environment in section 1. Install DuckDB for its tests and PyTorch for the paired CPU test. Keep skipped, simulated, device and packaged results separate in the test report.
