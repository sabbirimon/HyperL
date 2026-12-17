# SPDX-License-Identifier: LicenseRef-HyperL-Community-1.0
import importlib.util
from pathlib import Path
import subprocess
import sys
import unittest


@unittest.skipUnless(importlib.util.find_spec("psutil"), "guard tests need psutil")
class GuardTests(unittest.TestCase):
    def run_guard(self, program, *args):
        return subprocess.run([sys.executable, str(Path(__file__).with_name("guard_memory.py")),
            *args, "--", sys.executable, "-c", program], capture_output=True, text=True, timeout=15)

    def test_device_reserve(self):
        from guard_memory import policy, MIB
        from unittest.mock import patch
        import os
        for gib, percent in [(4, 80), (8, 85), (16, 90), (32, 95)]:
            total = gib * 1024 * MIB
            with patch.dict(os.environ, {"HYPERL_MAX_USAGE_PERCENT": "95"}):
                limit, reserve, _ = policy(total, total, total)
                self.assertGreaterEqual(100 * reserve, total * (100 - percent))
                self.assertLessEqual(limit + reserve, total)
    def test_propagates_exit(self):
        self.assertEqual(self.run_guard("raise SystemExit(7)").returncode, 7)

    def test_does_not_launch_without_room(self):
        r = self.run_guard("print('unexpected')", "--mib", "1")
        self.assertEqual(r.returncode, 125)
        self.assertNotIn("unexpected", r.stdout)

    def test_aggregate_includes_child(self):
        program = ("import sys,subprocess; a=bytearray(16<<20); "
                   "subprocess.run([sys.executable,'-c','import time; b=bytearray(36<<20); time.sleep(6)'])")
        r = self.run_guard(program, "--mib", "48")
        self.assertEqual(r.returncode, 125, r.stderr)
        self.assertIn("combined memory limit", r.stderr)

    def test_stalled_command(self):
        r = self.run_guard("import time; time.sleep(5)", "--seconds", "1")
        self.assertEqual(r.returncode, 125)
        self.assertIn("time limit", r.stderr)


if __name__ == "__main__":
    unittest.main()
