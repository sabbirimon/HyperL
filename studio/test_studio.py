# SPDX-License-Identifier: LicenseRef-HyperL-Community-1.0
"""Exercise native discovery, preferences, admission and publication via Tk."""
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile
import time
import tkinter as tk
import unittest
from unittest.mock import patch

import hyperl_studio as studio


class StudioTest(unittest.TestCase):
    def test_recommendation(self):
        cpu = "backend=cpu rows=2 columns=1 repetitions=10 setup_ms=1 median_ms=3 p95_ms=4 output_sha256="+"0"*64
        gpu = cpu.replace("cpu","gpu").replace("median_ms=3","median_ms=1")
        self.assertIn("try gpu:metal",studio.recommendation(cpu,gpu,"gpu:metal"))
        self.assertIn("try CPU",studio.recommendation(cpu,gpu.replace("setup_ms=1","setup_ms=50"),"gpu:metal"))
        delay = gpu.replace("setup_ms=1","setup_ms=5").replace("p95_ms=4","p95_ms=7")
        self.assertIn("from 3 identical runs",studio.recommendation(cpu, delay, "gpu:metal"))
        self.assertIn("higher p95",studio.recommendation(cpu, delay, "gpu:metal"))
        for invalid in ["", gpu[:-1]+"a",gpu.replace("=1 ","=nan "),cpu]:
            with self.assertRaises(ValueError):
                studio.recommendation(cpu,invalid,"gpu:metal")

    def test_desktop_projection(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            file = directory / "local weights.safetensors"
            header = json.dumps({"x": {"dtype": "F32", "shape": [1, 2], "data_offsets": [0, 8]},
                                 "w": {"dtype": "F32", "shape": [1, 2], "data_offsets": [8, 16]}}).encode()
            header += b" " * (-len(header) % 8)
            raw = struct.pack("<Q", len(header)) + header + struct.pack("<4f", 2, 3, 5, 7)
            file.write_bytes(raw)
            output = directory / "out.safetensors"
            prefs = directory / "studio.json"
            root = tk.Tk()
            root.withdraw()
            self.addCleanup(root.destroy)
            with patch.object(studio, "preferences_path", return_value=prefs):
                panel = studio.Studio(root)
            for key, val in dict(engine=os.environ.get("HYPERL_ENGINE", studio.engine_path()),
                                 model=str(file), output=str(output), budget="1",
                                 digest=hashlib.sha256(raw).hexdigest()).items():
                panel.fields[key].set(val)

            def run(action):
                panel.start(action)
                deadline = time.monotonic() + 30
                while panel.process and time.monotonic() < deadline:
                    root.update()
                    time.sleep(0.01)
                self.assertIsNone(panel.process)
                return panel.status.get()

            self.assertIn("working budget", run("memory"))
            panel.ceiling.set("70")
            self.assertIn("70% usage ceiling", run("memory"))
            panel.ceiling.set("Auto")
            with patch.object(studio.filedialog, "askdirectory", return_value=tmp), patch("tkinter.simpledialog.askinteger", return_value=1):
                self.assertIn("verified cached model", run("cache"))
            self.assertEqual(Path(panel.fields["model"].get()).read_bytes(), raw)
            panel.hbm.set(True)
            self.assertIn("dedicated GPU", run("project"))
            panel.hbm.set(False)
            self.assertIn("logical_processors=", run("processors"))
            self.assertIn("workers=1", run("plan"))
            metrics = dict(field.split("=", 1) for field in run("bench").split())
            self.assertEqual(metrics["repetitions"], "10")
            self.assertGreaterEqual(float(metrics["p95_ms"]), float(metrics["median_ms"]))
            self.assertEqual(metrics["output_sha256"], hashlib.sha256(struct.pack("<f", 31)).hexdigest())
            if os.environ.get("HYPERL_GPU_ADAPTER"):
                panel.fields["device"].set("gpu:"+os.environ["HYPERL_GPU_ADAPTER"])
                self.assertIn("Matching output hashes", run("compare"))
            self.assertFalse(output.exists())
            panel.fields["device"].set("invalid")
            self.assertNotIn("workers=", run("plan"))
            self.assertEqual(studio.read_settings(prefs)["device"], "auto")
            panel.fields["device"].set("auto")
            self.assertIn("output_bytes=4", run("project"))
            self.assertEqual(struct.unpack("<f", output.read_bytes()[-4:]), (31.0,))
            self.assertEqual(studio.read_settings(prefs), {"device": "auto", "budget": "1"})
            self.assertEqual(run("project"), "Choose a new output file.")


if __name__ == "__main__":
    unittest.main()
