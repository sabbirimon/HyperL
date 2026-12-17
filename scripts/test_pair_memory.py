# SPDX-License-Identifier: LicenseRef-HyperL-Community-1.0
import unittest
from pathlib import Path
import sys
from unittest.mock import patch


class PairMemoryTests(unittest.TestCase):
    def test_independent_admission(self):
        with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "benchmarks"), *sys.path]):
            from paired_android import require_capacity
        mib = 1 << 20
        good = dict(total_bytes=8192*mib, available_bytes=3000*mib, budget_bytes=256*mib,
                    max_usage_percent=80, reserve_bytes=1700*mib, pressure="false")
        require_capacity(good, "host")
        for fields in [{}, dict(good, pressure="true"), dict(good, available_bytes=1800*mib),
                       dict(good, max_usage_percent=96), dict(good, budget_bytes=0),
                       dict(good, reserve_bytes=1), dict(good, total_bytes="unknown")]:
            with self.assertRaisesRegex(RuntimeError, "phone"):
                require_capacity(fields, "phone")
