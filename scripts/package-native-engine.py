"""Package a release-mode public CPU engine and smoke-test its actual executable."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import struct
import subprocess
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def qualify(binary):
    with tempfile.TemporaryDirectory() as directory:
        directory = Path(directory)
        header = json.dumps({
            "x": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 16]},
            "w": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [16, 24]},
        }).encode()
        header += b" " * (-len(header) % 8)
        data = struct.pack("<Q", len(header)) + header + struct.pack("<4f4H", 1, 2, 3, 4, 0x4000, 0xbf80, 0x3f00, 0x3f80)
        source = directory / "fixture.safetensors"
        source.write_bytes(data)
        output = directory / "output.safetensors"
        subprocess.run([binary, "project", source, hashlib.sha256(data).hexdigest(), "x", "w", "1048576", "1", output], check=True)
        result = output.read_bytes()
        offset = 8 + struct.unpack_from("<Q", result)[0]
        expected = (0, 2.5, 2, 5.5)
        if struct.unpack("<4f", result[offset:]) != expected:
            raise ValueError("FP32 × BF16 projection disagrees with the fixture")
        return list(expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    binary = args.binary.resolve()
    output = args.destination.resolve()
    output.mkdir(parents=True, exist_ok=True)
    triple = next(line.split(": ", 1)[1] for line in subprocess.check_output(["rustc", "-vV"], text=True).splitlines() if line.startswith("host:"))
    cargo = json.loads(subprocess.check_output(["cargo", "metadata", "--locked", "--format-version", "1", "--filter-platform", triple, "--manifest-path", ROOT / "engine/Cargo.toml"]))
    version = subprocess.check_output([binary, "--version"], text=True).strip().split()[-1]
    name = f"HyperL-engine-{version}-{triple}.zip"
    result = qualify(binary)
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        shutil.copy2(binary, stage / binary.name)
        for f in ("LICENSE", "NOTICE"):
            shutil.copyfile(ROOT / f, stage / f)
        shutil.copyfile(ROOT / "docs/PUBLIC_NATIVE_ENGINE.md", stage / "START.md")
        sysroot = Path(subprocess.check_output(["rustc", "--print", "sysroot"],text=True).strip())
        copyright_file = sysroot / "share/doc/rust/COPYRIGHT-library.html"
        if not copyright_file.exists():
            copyright_file = sysroot / "share/doc/rust/COPYRIGHT.html"
        shutil.copyfile(copyright_file, stage / "RUST-COPYRIGHT.html")
        notices = stage / "licenses"
        notices.mkdir()
        index = []
        for dep in cargo["packages"]:
            if dep["source"] is None:
                continue
            archive_id = dep["name"] + "-" + dep["version"]
            base = Path(dep["manifest_path"]).parent
            originals = [f for f in base.iterdir() if f.is_file() and f.name.lower().startswith(("licen", "copying", "unlicense", "copyright", "notice"))]
            if not originals:
                originals = list((ROOT / "engine/licenses" / archive_id).glob("*"))
            if not originals:
                raise ValueError("Missing redistribution notices for " + archive_id)
            dest = notices / archive_id
            dest.mkdir()
            for f in originals:
                shutil.copyfile(f, dest / f.name)
            index.append({"crate":archive_id, "license":dep["license"], "repository":dep["repository"]})
        (notices / "index.json").write_text(json.dumps(index, indent=2))
        with zipfile.ZipFile(output / name, "w", zipfile.ZIP_DEFLATED) as bundle:
            for f in sorted(stage.rglob("*")):
                if f.is_file():
                    bundle.write(f, f.relative_to(stage))
    receipt = {"version":version, "host":triple, "artifact":name, "sha256":hashlib.sha256((output / name).read_bytes()).hexdigest(), "mixedPrecisionFixtureOutput": result}
    (output / (name + ".json")).write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
