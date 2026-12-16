## HyperL Studio · 16 December 2026

Pick one desktop ZIP. Extract the entire archive into its own folder. Run **HyperL-Studio.exe** on Windows x64 or **./HyperL-Studio** on Linux x64 and macOS. Choose **macOS-ARM64** for Apple silicon or **macOS-Intel** for Intel Macs. These portable builds include the local Qwen model, CPU inference server and native compute engine. Use `--local-check` for a short offline generation test. The optional Python launcher now includes its local inference imports.

Use Linux with glibc 2.43 or newer (Ubuntu 26.04) and macOS 26 or newer on Apple silicon. The Intel Mac build was checked separately on macOS 15.

The separate SDK archive targets Intel macOS. The Android APK is a CPU diagnostic. Verify downloads against **SHA256SUMS.txt**. Desktop builds are publisher-unsigned and macOS archives are unnotarized. The sampled Metal results cover two Mac GPUs. ROCm hardware testing remains pending.
