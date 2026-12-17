# SPDX-License-Identifier: LicenseRef-HyperL-Community-1.0
import importlib.util
import os
from threading import Event
import unittest
from unittest.mock import patch

from hyperl import Program, Step
from hyperl.vectors import Vectors, kernel


@kernel
def score(x, w, bias):
    return (x * w + bias).relu()


LIB = os.environ.get("HYPERL_TEST_CPU")
TORCH = importlib.util.find_spec("torch") is not None
INPUT = dict(x=[-1, 2, 3, 4, 5], w=[2, 3, 4, 5, 6], bias=[1] * 5)


class Builder(unittest.TestCase):
    def test_trace(self):
        self.assertEqual(score, Program(("x", "w", "bias"), (
            Step("v0", "multiply", ("x", "w")),
            Step("v1", "add", ("v0", "bias")),
            Step("v2", "relu", ("v1",))), "v2"))
        self.assertEqual(kernel(lambda v0: v0.relu()).output, "v1")

    def test_invalid(self):
        for function in (lambda x: x * 2, lambda x: 2, lambda x: x if x else x.relu(),
                         lambda x: x == x, lambda x=0: x.relu(), lambda *x: x[0]):
            with self.assertRaises(TypeError):
                kernel(function)
        for devices in ((), ("cpu", "cpu"), "cpu", ("cuda:00",), ("cpu", "cuda:0", "xpu:0")):
            with self.assertRaises(ValueError):
                Vectors(None, devices=devices)


@unittest.skipUnless(LIB, "set HYPERL_TEST_CPU")
class Launch(unittest.TestCase):
    def test_single(self):
        cpu = Vectors(LIB)
        self.assertEqual(list(cpu.run(score, **INPUT)), [0, 7, 13, 21, 31])
        self.assertEqual(list(cpu.run("sum", x=[1, 2, 3])), [6])
        self.assertEqual(cpu.placement(5), (("cpu", 0, 5),))
        cancel = Event()
        cancel.set()
        with self.assertRaises(InterruptedError):
            cpu.run(score, cancelled=cancel.is_set, **INPUT)
        with self.assertRaises(MemoryError):
            Vectors(LIB, budget_bytes=5).run(score, **INPUT)
        for inputs in ({"x": [1]}, dict(INPUT, w=[1]), dict(INPUT, x=[float("inf")] * 5)):
            with self.assertRaises(ValueError):
                cpu.run(score, **inputs)

    def test_no_substitution(self):
        with self.assertRaises(RuntimeError):
            Vectors(LIB, devices=("cpu", "cuda:999"))

    @unittest.skipUnless(TORCH, "optional torch runtime")
    def test_pair(self):
        pair = Vectors(LIB, devices=("cpu", "torch:cpu"))
        self.assertEqual(pair.placement(5), (("cpu", 0, 3), ("torch:cpu", 3, 5)))
        self.assertEqual(list(pair.run(score, **INPUT)), [0, 7, 13, 21, 31])
        self.assertEqual(list(pair.run("add", x=[1, 2], y=[4, 7])), [5, 9])
        with self.assertRaises(ValueError):
            pair.run("sum", x=[1, 2])
        with self.assertRaises(ValueError):
            pair.run("relu", x=[1])
        with patch("hyperl.vectors.TorchBackend.execute", side_effect=RuntimeError("lost worker")):
            with self.assertRaisesRegex(RuntimeError, "lost worker"):
                pair.run(score, **INPUT)
        self.assertEqual(list(pair.run(score, **INPUT)), [0, 7, 13, 21, 31])
