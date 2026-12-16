# SPDX-License-Identifier: LicenseRef-HyperL-Community-1.0
"""Run fixed synthetic F32 fixtures over one selected USB transport, no app data."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import shlex
import struct
import subprocess
import tempfile
import time
from resident_projection import digest, fixture, run


def half(n, xs, weights):
    header = json.dumps(
        {
            "x": {"dtype": "F32", "shape": [n // 2, n], "data_offsets": [0, len(xs)]},
            "w": {
                "dtype": "F32",
                "shape": [n, n],
                "data_offsets": [len(xs), len(xs) + len(weights)],
            },
        }
    ).encode()
    header += b" " * (-len(header) % 8)
    return struct.pack("<Q", len(header)) + header + xs + weights


def payload(path):
    data = path.read_bytes()
    return data[8 + struct.unpack("<Q", data[:8])[0] :]


def qualify(args, folder):
    def adb(*cmd):
        return run("adb", "-t", str(args.transport), *cmd)

    def shell(*cmd):
        return adb("shell", shlex.join(cmd))

    def prop(key):
        return shell("getprop", key)

    if prop("ro.product.model") != args.model or "arm64-v8a" not in prop(
        "ro.product.cpu.abilist"
    ).split(","):
        raise ValueError("Wrong target or ABI")
    info = dict(
        model=args.model,
        android=prop("ro.build.version.release"),
        soc=prop("ro.soc.model"),
        host_engine=digest(args.host.read_bytes()),
        phone_engine=digest(args.phone.read_bytes()),
        transport="USB ADB",
        runs=20,
        fixtures=[],
    )
    base = shell("mktemp", "-d", "/data/local/tmp/hyperl.XXXXXXXX")
    if not re.fullmatch(r"/data/local/tmp/hyperl\.[a-zA-Z0-9]{8}", base):
        raise RuntimeError("Unexpected scratch directory")
    exe = base + "/engine"
    src = base + "/input"
    out = base + "/output"

    def push(raw):
        local = folder / "phone-input"
        local.write_bytes(raw)
        adb("push", str(local), src)

    def phone_half(raw):
        push(raw)
        shell(
            "timeout",
            "35",
            exe,
            "project",
            src,
            digest(raw),
            "x",
            "w",
            "16777216",
            args.gpu,
            out,
        )
        result = folder / "phone-output"
        adb("pull", out, str(result))
        shell("unlink", out)
        return payload(result)

    def host_half(raw):
        local = folder / "host-input"
        local.write_bytes(raw)
        dest = folder / "host-output"
        run(
            args.host, "project", local, digest(raw), "x", "w", "16777216", "auto", dest
        )
        result = payload(dest)
        dest.unlink()
        return result

    try:
        adb("push", str(args.phone), exe)
        if shell("sha256sum", exe).split()[0] != info["phone_engine"]:
            raise ValueError("Phone engine digest mismatch")
        shell("chmod", "700", exe)
        processors = shell(exe, "processors").splitlines()
        if args.gpu not in processors or not args.gpu.startswith("gpu:Vulkan/"):
            raise ValueError("Exact selected Vulkan adapter unavailable")
        info["processors"] = processors
        for n in (16, 64, 256):
            raw, (x, w), reference = fixture(n)
            push(raw)
            case = dict(
                size=n,
                file_sha256=digest(raw),
                output_sha256=digest(reference),
                results=[],
            )
            for device in ("auto", args.gpu):
                start = time.perf_counter()
                report = shell(
                    "timeout",
                    "35",
                    exe,
                    "bench",
                    src,
                    digest(raw),
                    "x",
                    "w",
                    "16777216",
                    device,
                    "20",
                )
                fields = dict(field.split("=", 1) for field in report.split())
                if fields["output_sha256"] != digest(reference) or fields[
                    "backend"
                ] != ("cpu" if device == "auto" else "gpu"):
                    raise ValueError("Incorrect backend or projection")
                case["results"].append(
                    dict(
                        device=device,
                        workers=int(fields["workers"]),
                        setup_ms=float(fields["setup_ms"]),
                        median_ms=float(fields["median_ms"]),
                        p95_ms=float(fields["p95_ms"]),
                        adb_bench_ms=round((time.perf_counter() - start) * 1000, 3),
                    )
                )
            info["fixtures"].append(case)
        # Split rows of X. Both devices get all weights. Time includes copies and process startup.
        left = half(n, x[: len(x) // 2], w)
        right = half(n, x[len(x) // 2 :], w)
        times = []
        with ThreadPoolExecutor(max_workers=2) as pool:
            for _ in range(5):
                start = time.perf_counter()
                phone = pool.submit(phone_half, right)
                host = pool.submit(host_half, left)
                actual = host.result() + phone.result()
                times.append(round((time.perf_counter() - start) * 1000, 3))
                if actual != reference:
                    raise ValueError("Paired output mismatch")
        info["paired"] = dict(
            host="CPU auto, rows 0–127",
            phone=args.gpu + " rows 128–255",
            output_sha256=digest(actual),
            host_input_sha256=digest(left),
            phone_input_sha256=digest(right),
            end_to_end_ms=times,
        )
    finally:
        for path in (exe, src, out):
            if (
                shell("sh", "-c", 'if [ -f "$1" ]; then echo exists; fi', "check", path)
                == "exists"
            ):
                shell("unlink", path)
        shell("rmdir", base)
    info["temporary_files_removed"] = True
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("host", "phone"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--transport", type=int, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--gpu", required=True)
    with tempfile.TemporaryDirectory() as tmp:
        print(json.dumps(qualify(parser.parse_args(), Path(tmp)), indent=2))
