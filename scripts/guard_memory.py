# SPDX-License-Identifier: LicenseRef-HyperL-Community-1.0
"""Supervise one command and its children. Requires psutil. No shell."""
import argparse
import ctypes
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import psutil

MIB = 1 << 20
DARWIN = sys.platform == "darwin"
if DARWIN:
    LIB = ctypes.CDLL("/usr/lib/libSystem.B.dylib")


def pressure():
    if not DARWIN:
        return False
    value = ctypes.c_int()
    size = ctypes.c_size_t(ctypes.sizeof(value))
    if LIB.sysctlbyname(b"kern.memorystatus_vm_pressure_level",
                       ctypes.byref(value), ctypes.byref(size), None, 0):
        raise OSError("macOS pressure unavailable")
    return value.value != 1


def footprint(process):
    info = process.memory_info()
    if DARWIN:
        # rusage_info_v0: UUID followed by ten uint64_t values. phys_footprint
        # includes compressed private pages which an RSS-only check misses.
        data = (ctypes.c_uint64 * 12)()
        if LIB.proc_pid_rusage(process.pid, 0, ctypes.byref(data)):
            if not process.is_running():
                return 0
            raise OSError("process footprint unavailable")
        return max(info.rss, data[9])
    if sys.platform == "linux":
        try:
            for line in Path(f"/proc/{process.pid}/status").read_text().splitlines():
                if line.startswith("VmSwap:"):
                    return info.rss + int(line.split()[1]) * 1024
        except (FileNotFoundError, ProcessLookupError):
            return 0
    return max(info.rss, getattr(info, "private", 0))


def available():
    vm = psutil.virtual_memory()
    total, free = vm.total, vm.available
    if sys.platform == "linux":
        base = Path("/sys/fs/cgroup")
        for limit, used in (("memory.max", "memory.current"),
                            ("memory/memory.limit_in_bytes", "memory/memory.usage_in_bytes")):
            if (base / limit).exists():
                value = (base / limit).read_text().strip()
                if value != "max":
                    total = min(total, int(value))
                    free = min(free, int(value) - int((base / used).read_text()))
    if total <= 0 or free <= 0 or pressure():
        raise RuntimeError("host memory pressure or missing measurements")
    return total, free


def policy(total, free, requested):
    device_cap = 80 if total <= 4096*MIB else 85 if total <= 8192*MIB else 90 if total <= 16384*MIB else 95
    ceiling = int(os.environ.get("HYPERL_MAX_USAGE_PERCENT", "95"))
    if not 50 <= ceiling <= 95:
        raise ValueError("HYPERL_MAX_USAGE_PERCENT must be 50 through 95")
    reserve = max(128*MIB, total - total*min(device_cap, ceiling)//100)
    limit = min(requested, total // 4, (free - reserve) // 2)
    if limit < 16 * MIB:
        raise RuntimeError("insufficient memory to start safely")
    jobs = max(1, min(2, limit // (768 * MIB), os.cpu_count() or 1))
    return limit, reserve, jobs


def supervise(args):
    limit, reserve, jobs = policy(*available(), args.mib * MIB)
    env = dict(os.environ)
    for key in ("CARGO_BUILD_JOBS", "RUST_TEST_THREADS", "RAYON_NUM_THREADS", "OMP_NUM_THREADS"):
        env[key] = str(max(1, min(jobs, int(env.get(key, jobs)))))
    start = time.monotonic()
    peak = 0
    swap = psutil.swap_memory().used
    def log(event, **more):
        row = dict(event=event, time=int(time.time()), limit_mib=limit//MIB,
                   peak_mib=peak//MIB, reserve_mib=reserve//MIB, jobs=jobs, **more)
        print("HyperL", json.dumps(row), file=sys.stderr, flush=True)
        if args.log:
            with open(args.log, "a", encoding="utf8") as dest:
                print(json.dumps(row), file=dest)

    log("start")
    child = subprocess.Popen(args.command, env=env, start_new_session=os.name=="posix")
    known = set()
    complete = False
    try:
        try:
            root = psutil.Process(child.pid)
        except psutil.NoSuchProcess:
            complete = True
            return child.wait()
        known.add(root)
        warned = False
        last = start
        while child.poll() is None:
            now = time.monotonic()
            if now-start > args.seconds:
                raise RuntimeError("time limit exceeded")
            _, free = available()
            if free < reserve:
                raise RuntimeError("host reserve reached")
            if psutil.swap_memory().used - swap > min(limit//2, 512*MIB):
                raise RuntimeError("system swap growing too quickly")
            try:
                known.update(root.children(recursive=True))
            except psutil.NoSuchProcess:
                break
            used = 0
            for process in list(known):
                try:
                    if process.is_running():
                        used += footprint(process)
                    else:
                        known.discard(process)
                except psutil.NoSuchProcess:
                    known.discard(process)
            peak = max(peak, used)
            if used > limit:
                raise RuntimeError("combined memory limit exceeded")
            if not warned and used >= 0.8*limit:
                log("warning", used_mib=used//MIB)
                warned = True
            if args.log and now-last >= 2:
                log("sample", used_mib=used//MIB, available_mib=free//MIB)
                last = now
            time.sleep(0.15)
        code = child.wait()
        complete = True
        log("finished", code=code)
        return code
    except (RuntimeError, OSError, ValueError, psutil.Error, KeyboardInterrupt) as exc:
        log("warning", reason=str(exc))
        raise
    finally:
        if not complete:
            # Only signal the newly launched group and its observed descendants.
            if os.name == "posix":
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            for p in known:
                try:
                    if p.is_running():
                        p.kill()
                except psutil.NoSuchProcess:
                    pass
            if child.poll() is None:
                child.kill()
            child.wait()
            log("stopped")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mib", type=int, default=2048)
    p.add_argument("--seconds", type=int, default=900)
    p.add_argument("--log", type=Path)
    p.add_argument("command", nargs=argparse.REMAINDER)
    args = p.parse_args()
    if args.command[:1] == ["--"]:
        args.command.pop(0)
    if not args.command or args.seconds < 1:
        p.error("supply a positive timeout and a command after --")
    try:
        return supervise(args)
    except (RuntimeError, OSError, ValueError, psutil.Error, KeyboardInterrupt) as exc:
        print("HyperL guard stopped:", exc, file=sys.stderr)
        return 125


if __name__ == "__main__":
    sys.exit(main())
