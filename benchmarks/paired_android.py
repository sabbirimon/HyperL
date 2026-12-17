# SPDX-License-Identifier: LicenseRef-HyperL-Community-1.0
"""Run fixed synthetic F32 fixtures over one selected USB transport, no app data."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import hashlib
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


def binary_digest(path):
    with path.open("rb") as f:
        sha = hashlib.sha256()
        for part in iter(lambda: f.read(1 << 20), b""):
            sha.update(part)
        return sha.hexdigest()


def require_capacity(fields, name):
    try:
        total, avail, limit, reserve, budget = [int(fields[key]) for key in
            ("total_bytes", "available_bytes", "max_usage_percent", "reserve_bytes", "budget_bytes")]
        if (fields["pressure"] == "false" and total >= avail > 0 and 50 <= limit <= 95
                and reserve * 100 >= total * (100 - limit)
                and 64 * 1048576 <= budget <= avail - reserve):
            return
    except (ValueError, KeyError, TypeError):
        pass
    raise RuntimeError("Insufficient or unknown memory on " + name)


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

    def check_memory(phone=False):
        report = shell("timeout", "5", exe, "memory") if phone else run(args.host, "memory")
        fields = dict(item.split("=", 1) for item in report.split())
        require_capacity(fields, "phone" if phone else "host")
        return fields

    def check_phone():
        # Avoid launching another worker when Android is already throttling.
        status = re.search(r"Thermal Status:\s*(\d+)", shell("dumpsys", "thermalservice"))
        if status and int(status[1]) >= 2:
            raise RuntimeError("Phone reports thermal throttling")
        return check_memory(True)

    host_memory = check_memory()
    info = dict(
        host_memory=host_memory,
        model=args.model,
        android=prop("ro.build.version.release"),
        soc=prop("ro.soc.model"),
        host_engine=binary_digest(args.host),
        phone_engine=binary_digest(args.phone),
        transport="USB ADB",
        runs=0 if args.pair_only else 20,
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
        info["phone_memory"] = check_phone()
        if args.gpu != "auto":
            processors = shell("timeout", "10", exe, "processors").splitlines()
            if args.gpu not in processors or not args.gpu.startswith("gpu:Vulkan/"):
                raise ValueError("Exact selected Vulkan adapter unavailable")
            info["processors"] = processors
        elif not args.pair_only:
            raise ValueError("CPU pairing requires --pair-only")
        for n in ((64,) if args.pair_only else (16, 64, 256)):
            raw, (x, w), reference = fixture(n)
            if args.pair_only:
                break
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
            for _ in range(3 if args.pair_only else 5):
                check_memory()
                check_phone()
                start = time.perf_counter()
                phone = pool.submit(phone_half, right)
                host = pool.submit(host_half, left)
                actual = host.result() + phone.result()
                times.append(round((time.perf_counter() - start) * 1000, 3))
                if actual != reference:
                    raise ValueError("Paired output mismatch")
        info["paired"] = dict(
            host=f"CPU auto, rows 0–{n//2-1}",
            phone=f"{args.gpu} rows {n//2}–{n-1}",
            reference_sha256=digest(reference),
            output_sha256=digest(actual),
            host_input_sha256=digest(left),
            phone_input_sha256=digest(right),
            end_to_end_ms=times,
        )
        info["phone_after"] = check_phone()
        info["host_after"] = check_memory()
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
    parser.add_argument("--pair-only", action="store_true", help="Three small checked splits, no warm benchmark. Use --gpu auto for a CPU phone worker.")
    with tempfile.TemporaryDirectory() as tmp:
        print(json.dumps(qualify(parser.parse_args(), Path(tmp)), indent=2))
