# HyperL native CPU engine 0.2.1

Extract the archive for your operating system and chip. Run `./hyperl-engine --version` and `./hyperl-engine processors` from the extracted directory. In PowerShell use `.\hyperl-engine.exe`. The released executable runs CPU projections and requires no Python installation.

For a SafeTensors file containing two matrices named `x` and `w`, compute its SHA-256, then run the following commands. Each row of `x` is projected against the rows of `w`. The last two numeric arguments set the byte budget and worker count. Choose an unused output filename.

```sh
./hyperl-engine plan weights.safetensors SHA256 x w 67108864 1
./hyperl-engine project weights.safetensors SHA256 x w 67108864 1 result.safetensors
```

A mixed FP32 input and BF16 weight projection preserves the ordered FP32 accumulation. The public smoke fixture uses input rows [1, 2] and [3, 4] and weight rows [2, −1] and [0.5, 1]. The expected output is [0, 2.5, 2, 5.5]. The JSON alongside each archive records the actual executable check and the archive digest.

To build the CPU executable from the public source, run `cargo build --release --locked --manifest-path engine/Cargo.toml`. Run `cargo test --release --locked --manifest-path engine/Cargo.toml` for contract checks. This release is distributed separately from HyperL Studio and from Meshlit's portable runtime channel.
