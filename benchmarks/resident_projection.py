# SPDX-License-Identifier: LicenseRef-HyperL-Community-1.0
"""Check square F32 projections against an integer oracle and compare named devices."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import statistics
import struct
import subprocess
import tempfile
import time


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fixture(n):
    # Products and sums are exact in f32 for all three sizes.
    x = [[(i * 3 + j * 5) % 13 - 6 for j in range(n)] for i in range(n)]
    w = [[(i * 7 + j * 3) % 11 - 5 for j in range(n)] for i in range(n)]
    pack = struct.Struct(f"<{n}f").pack
    arrays = [b"".join(pack(*row) for row in rows) for rows in (x, w)]
    length = n * n * 4
    header = json.dumps(
        {
            key: dict(
                dtype="F32", shape=[n, n], data_offsets=[i * length, (i + 1) * length]
            )
            for i, key in enumerate(("x", "w"))
        },
        separators=(",", ":"),
    ).encode()
    header += b" " * (-len(header) % 8)
    reference = b"".join(
        pack(*(sum(a * b for a, b in zip(row, col)) for col in w)) for row in x
    )
    return struct.pack("<Q", len(header)) + header + b"".join(arrays), arrays, reference


def run(*args):
    return subprocess.check_output(args, text=True, timeout=60).strip()


def measure(engine, folder, n, devices, baseline):
    data, arrays, expected = fixture(n)
    model = folder / "weights.safetensors"
    model.write_bytes(data)
    case = dict(
        size=n,
        file_sha256=digest(data),
        input_sha256=digest(arrays[0]),
        weights_sha256=digest(arrays[1]),
        output_sha256=digest(expected),
        results=[],
    )
    for device in devices:
        args = [str(model), digest(data), "x", "w", "16777216", device]
        cold = []
        for i in range(3):
            dest = folder / "out.safetensors"
            start = time.perf_counter()
            run(engine, "project", *args, str(dest))
            cold.append((time.perf_counter() - start) * 1000)
            output = dest.read_bytes()
            dest.unlink()
            offset = struct.unpack("<Q", output[:8])[0] + 8
            if output[offset:] != expected:
                raise ValueError(f"{n} on {device} failed reference")
        row = dict(device=device, cold_median_ms=round(statistics.median(cold), 4))
        if not baseline or not device.startswith("gpu:"):
            fields = dict(
                field.split("=", 1)
                for field in run(engine, "bench", *args, "20").split()
            )
            if fields["output_sha256"] != digest(expected):
                raise ValueError(f"{device} benchmark result differs")
            for field in ("workers", "setup_ms", "median_ms", "p95_ms"):
                row[field] = (
                    float(fields[field]) if field.endswith("ms") else int(fields[field])
                )
        case["results"].append(row)
    return case


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("engine", type=Path)
    cli.add_argument(
        "--adapter",
        action="append",
        default=[],
        help="Exact identifier from processors, without gpu:",
    )
    cli.add_argument(
        "--baseline", action="store_true", help="Earlier engine without a GPU benchmark"
    )
    args = cli.parse_args()
    exe = args.engine.resolve()
    with tempfile.TemporaryDirectory() as tmp:
        devices = ["1", "auto"] + ["gpu:" + a for a in args.adapter]
        report = dict(
            engine_sha256=digest(exe.read_bytes()),
            host=platform.platform(),
            rustc=run("rustc", "--version"),
            cold_runs=3,
            warm_runs=20,
            fixtures=[
                measure(exe, Path(tmp), n, devices, args.baseline)
                for n in (16, 64, 256)
            ],
        )
    print(json.dumps(report, indent=2))
