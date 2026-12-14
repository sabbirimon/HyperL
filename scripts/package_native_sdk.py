"""Package a host-native HyperL SDK from tested Release builds."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-build", type=Path, required=True)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--compiler", type=Path, required=True)
    parser.add_argument("--goose-license", type=Path, help="Build the optional Goose example and include its runtime license")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    suffix = ".exe" if os.name == "nt" else ""
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / "HyperL-SDK"
        subprocess.run(["cmake", "--install", args.native_build, "--config", "Release", "--prefix", stage], check=True)
        for binary, name in [(args.engine, "hyperl-engine"), (args.compiler, "hyperl-cli")]:
            copy(binary, stage / "bin" / (name + suffix))
        shutil.copytree(ROOT / "examples/sdk-cmake", stage / "examples/sdk-cmake")
        for name in ("elementwise.json", "inputs.json"):
            copy(ROOT / "examples" / name, stage / "examples" / name)
        for name in ["LICENSE", "NOTICE"]:
            copy(ROOT / name, stage / name)
        copy(ROOT / "docs/NATIVE_SDK.md", stage / "README.md")
        copy(ROOT / "docs/CUDA_MIGRATION.md", stage / "docs/CUDA_MIGRATION.md")
        build = Path(tmp) / "consumer"
        subprocess.run(["cmake", "-S", stage / "examples/sdk-cmake", "-B", build,
                        "-DCMAKE_BUILD_TYPE=Release", f"-DCMAKE_PREFIX_PATH={stage}",
                        "-DHYPERL_EXAMPLE_GOOSE=" + ("ON" if args.goose_license else "OFF")], check=True)
        subprocess.run(["cmake", "--build", build, "--config", "Release"], check=True)
        subprocess.run(["ctest", "--test-dir", build, "-C", "Release", "--output-on-failure"], check=True)
        for name, dest in [("hyperl_example", "hyperl-example"), ("hyperl-tensor-example", "hyperl-tensor-example")]:
            built = next(build.rglob(name + suffix))
            copy(built, stage / "bin" / (dest + suffix))
        if args.goose_license:
            copy(args.goose_license, stage / "licenses/Goose.txt")
            libname = "libhyperl_margin" + (".dylib" if platform.system() == "Darwin" else ".so")
            for name in ["hyperl-goose-example", libname]:
                copy(build / name, stage / "bin" / name)
            subprocess.run([stage / "bin/hyperl-goose-example"], check=True)
        checksums = {p.relative_to(stage).as_posix(): digest(p)
                     for p in sorted(stage.rglob("*")) if p.is_file()}
        (stage / "manifest.json").write_text(json.dumps({"system": platform.system(),
            "architecture": platform.machine(), "files_sha256": checksums}, indent=2) + "\n")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=args.output.parent) as f:
            with tarfile.open(fileobj=f, mode="w:gz") as archive:
                archive.add(stage, arcname=stage.name)
            f.flush()
            os.link(f.name, args.output)


if __name__ == "__main__":
    main()
