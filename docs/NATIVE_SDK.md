# HyperL native developer kit

## Upcoming SDK work

The [HyperL roadmap and next-agent handoff](ARCHITECTURE_AND_ROADMAP.md) tracks measured CPU and Metal execution, the resident-worker milestone, model accuracy, Goose evaluation and remaining accelerator qualification.


The SDK lets a C or C++ application run bounded compute graphs and tensor kernels locally. The Rust engine can run a projection on a named physical adapter. The optional graph compiler emits source for a subset of CUDA C++, HIP C++, OpenCL C, Metal, Vulkan GLSL and C99. Each backend needs a target compiler and device qualification. Existing CUDA applications, PTX, cuBLAS and cuDNN require separate integrations.

## Run an installed kit

From the extracted directory, run the example and discover accelerators.

```sh
./bin/hyperl-example
./bin/hyperl-engine processors
cmake -S examples/sdk-cmake -B consumer-build -DCMAKE_PREFIX_PATH="$PWD"
cmake --build consumer-build
ctest --test-dir consumer-build --output-on-failure
```

CMake applications can use `find_package(HyperL CONFIG REQUIRED)` and link `HyperL::hyperl_cpu` for bounded vector graphs or `HyperL::hyperl_engine_static` for the C tensor interface and C++20 wrapper. Inspect the return code and output size on every C call. The C tensor API currently executes on CPU. Select GPU projection through the Rust engine, or compile the graph to Metal and launch it with the accompanying Metal runner on macOS.

```sh
./bin/hyperl-cli validate examples/elementwise.json
./bin/hyperl-cli emit metal examples/elementwise.json
./bin/hyperl-cli emit cuda examples/elementwise.json
./bin/hyperl-metal --probe
./bin/hyperl-cli run-metal "AMD Radeon Pro 560X" examples/elementwise.json examples/inputs.json
```

Choose an exact device reported on your Mac. The run-metal command validates the graph, binds inputs by name, compiles it, dispatches it and returns the values with a completion receipt.

For low-level launches, input buffers follow alphabetical input-name order in this graph format. For the example, bind w before x, then the output and element count. The operations are FP32 multiply followed by ReLU. The Metal runner accepts an explicitly selected device, exact-length little-endian FP32 files named input_0.bin and input_1.bin, and emitted source named kernel.metal in a fresh directory. Run `bin/hyperl-metal --probe`, then `bin/hyperl-metal --run "DEVICE NAME" N 2 DIRECTORY`. On success the result is in result.bin. A fresh directory is needed for each publication.

## Optional Goose extension

Build the installed example with `-DHYPERL_EXAMPLE_GOOSE=ON` to compile the sample confidence-margin kernel with the aardappel Goose language compiler. The host passes the result of an actual HyperL graph to Goose. The generated ABI header stays inside the example. Building requires Goose with standalone C and header emission, CMake and a C compiler. The built executable runs independently of the Goose compiler. The normal SDK does not load the Goose runtime.

## Development priorities

Qualify the compiler-to-device path with the same input and a CPU oracle on every target. Measure compile time, upload, dispatch and readback separately. Next add reusable device contexts and buffers, kernel caching keyed by backend and compiler, asynchronous streams with completion events, and a profiler. Introduce each capability behind a public example and a driver-specific test. CUDA binary compatibility and vendor library coverage are separate engineering programs.

## Rebuild this host kit

Build the engine with the GPU feature and CMake libraries in Release mode. Build the Rust graph compiler from this checkout with its locked dependencies. Pass the resulting binaries and native build tree to the packaging tool. It builds and runs all enabled consumer examples against the staged installation before creating the archive. Use a new output filename for each build.

```sh
cargo build --release --locked --manifest-path crates/hyperl-cli/Cargo.toml
cargo build --release --locked --features gpu --manifest-path engine/Cargo.toml
cmake -S . -B build/native -DCMAKE_BUILD_TYPE=Release
cmake --build build/native --config Release
python3 scripts/package_native_sdk.py --native-build build/native \
  --engine engine/target/release/hyperl-engine --compiler crates/hyperl-cli/target/release/hyperl-cli \
  --output build/hyperl-sdk.tar.gz
```

To include the precompiled Goose sample, pass `--goose-license /path/to/goose/LICENSE` with Goose 2026.5 on PATH. The SDK manifest records host architecture and SHA-256 for each payload. Build a separate archive for each target.
