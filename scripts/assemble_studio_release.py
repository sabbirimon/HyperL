"""Validate previously tested Studio archives before promoting them to a release."""
from pathlib import Path
import hashlib
import json
import sys
import zipfile

MODEL = "qwen2.5-0.5b-instruct-q4_k_m.gguf"
MODEL_SHA = "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db"


def digest(stream):
    return hashlib.file_digest(stream, "sha256").hexdigest()


def check(archive):
    suffix = ".exe" if "Windows" in archive.name else ""
    with zipfile.ZipFile(archive) as bundle:
        if bundle.testzip() or len(set(bundle.namelist())) != len(bundle.namelist()):
            raise ValueError(f"Invalid archive {archive}")
        for item in ("HyperL-Studio", "hyperl-engine", "llama-server"):
            entry = bundle.getinfo(item + suffix)
            if not entry.file_size or (not suffix and not (entry.external_attr >> 16 & 0o111)):
                raise ValueError(f"Invalid executable {item}")
        with bundle.open(MODEL) as model:
            if digest(model) != MODEL_SHA:
                raise ValueError("Unexpected starter model")
        manifest = json.loads(bundle.read("local-runtime.json"))
        with bundle.open("llama-server" + suffix) as runtime:
            if digest(runtime) != manifest["server_sha256"]:
                raise ValueError("Unexpected runtime")
        for name in ("LICENSE", "NOTICE", "Qwen-LICENSE", "llama.cpp-LICENSE", "START.txt"):
            bundle.getinfo(name)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    for platform in ("Windows-X64", "Linux-X64", "macOS-ARM64", "macOS-Intel"):
        archive = folder / f"HyperL-Studio-{platform}.zip"
        check(archive)
        # Include the sibling imports needed by the optional Python/Tk launcher.
        with zipfile.ZipFile(archive, "a", zipfile.ZIP_DEFLATED) as bundle:
            for source in (Path("studio/local_inference.py"), Path("python/hyperl/llm.py")):
                if source.name not in bundle.namelist():
                    bundle.write(source, source.name)
        check(archive)
    manifest = folder / "SHA256SUMS.txt"
    with manifest.open("w") as output:
        for path in sorted(folder.iterdir()):
            if path != manifest:
                with path.open("rb") as stream:
                    print(digest(stream), path.name, sep="  ", file=output)
