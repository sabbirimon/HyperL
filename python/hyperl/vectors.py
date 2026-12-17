# SPDX-License-Identifier: LicenseRef-HyperL-Community-1.0
"""Small expression builder and explicit, verified local vector launches."""
from array import array
from concurrent.futures import ThreadPoolExecutor, as_completed
from inspect import Parameter, signature
import re
from threading import Event

from .contract import MAX_INPUTS, MAX_STEPS
from .interop import from_torch, to_torch
from .native import NativeCpu, Program, Step, f32
from .recipes import recipe_program
from .torch_backend import TorchBackend


def kernel(function):
    """Build a Program once from a trusted Python function of symbolic vectors."""
    params = signature(function).parameters
    if "cancelled" in params or not 1 <= len(params) <= MAX_INPUTS or any(
        p.kind != Parameter.POSITIONAL_OR_KEYWORD or p.default is not Parameter.empty
        for p in params.values()
    ):
        raise TypeError("Use 1 to 8 named arguments without defaults. The name cancelled is reserved")
    steps = []
    names = set(params)

    class Vector:
        def __init__(self, name):
            self.name = name

        def emit(self, op, *others):
            if not all(isinstance(item, Vector) for item in others):
                raise TypeError("Use vectors from this kernel, with equal lengths")
            if len(steps) >= MAX_STEPS:
                raise ValueError("A kernel may have at most 64 operations")
            index = len(steps)
            while f"v{index}" in names:
                index += 1
            output = f"v{index}"
            names.add(output)
            steps.append(Step(output, op, tuple(v.name for v in (self, *others))))
            return Vector(output)

        def __add__(self, other):
            return self.emit("add", other)

        def __mul__(self, other):
            return self.emit("multiply", other)

        def relu(self):
            return self.emit("relu")

        def __bool__(self):
            raise TypeError("Vector conditions are unsupported")

        def __eq__(self, other):
            raise TypeError("Vector comparisons are unsupported")

    output = function(*(Vector(name) for name in params))
    if not isinstance(output, Vector):
        raise TypeError("Return one vector expression")
    return Program(tuple(params), tuple(steps), output.name)


class Vectors:
    """One or two named backends. Input and output live on the host."""
    def __init__(self, library, *, devices=("cpu",), budget_bytes=16 * 1024 * 1024):
        if (not isinstance(devices, (tuple, list)) or not 1 <= len(devices) <= 2
                or any(not isinstance(d, str) or not re.fullmatch(
                    r"cpu|torch:cpu|(?:cuda|rocm|xpu):(?:0|[1-9][0-9]{0,2})", d) for d in devices)
                or len(set(devices)) != len(devices)):
            raise ValueError("Choose one or two distinct targets such as ('cpu', 'cuda:0')")
        self._cpu = NativeCpu(library, budget_bytes=budget_bytes)
        self._devices = tuple(devices)
        self._backends = tuple(
            self._cpu if d == "cpu" else TorchBackend(self._cpu, "cpu" if d == "torch:cpu" else d)
            for d in self._devices
        )

    @classmethod
    def bundled(cls, **options):
        """Use the installed platform wheel's checked CPU library."""
        from .bundled import bundled_native_path
        return cls(bundled_native_path(), **options)

    def placement(self, count):
        """Return (name, start, stop) in input order. Stop is exclusive."""
        if type(count) is not int or count < len(self._devices):
            raise ValueError("Provide at least one element per selected target")
        split = (count + 1) // 2
        if len(self._devices) == 1:
            return ((self._devices[0], 0, count),)
        return ((self._devices[0], 0, split), (self._devices[1], split, count))

    def run(self, program, /, *, cancelled=None, **inputs):
        """Launch a named recipe or Program. Cancellation probes must be thread-safe."""
        if isinstance(program, str):
            program = recipe_program(program)
        if not isinstance(program, Program) or set(inputs) != set(program.inputs):
            raise ValueError("Supply every named input of a recipe or kernel exactly once")
        if cancelled is not None and not callable(cancelled):
            raise TypeError("cancelled must be callable")
        stop = Event()

        def stopping():
            if cancelled is not None and cancelled():
                stop.set()
            return stop.is_set()

        if stopping():
            raise InterruptedError("Cancelled before launch")
        if self._devices != ("cpu",) and any(s.operation == "sum" for s in program.steps):
            raise ValueError("Use a single native CPU for ordered reductions")
        values = {key: f32(value) for key, value in inputs.items()}
        lengths, retained = program.lengths(values)
        size = lengths[program.inputs[0]]
        if any(len(x) != size for x in values.values()):
            raise ValueError("Vector inputs must have equal lengths")
        # Conservative allowance for snapshots, verification and gather buffers.
        # Device drivers and framework initialization have separate overhead.
        if 16 * retained + len(self._devices) * 65536 > self._cpu.budget_bytes:
            raise MemoryError("Reduce the batch size or increase the vector budget")
        ranges = self.placement(size)

        def launch(index):
            backend = self._backends[index]
            _, start, end = ranges[index]
            shard = {k: v[start:end] for k, v in values.items()}
            if stopping():
                raise InterruptedError("Launch cancelled")
            if backend is self._cpu:
                return backend.execute(program, shard, cancelled=stopping)
            tensors = {k: to_torch(v).to(backend.device) for k, v in shard.items()}
            result = backend.execute(program, tensors, cancelled=stopping)
            return from_torch(result.detach().to("cpu"))

        if len(ranges) == 1:
            output = launch(0)
        else:
            output = array("f", [0]) * size
            with ThreadPoolExecutor(max_workers=2) as pool:
                jobs = {pool.submit(launch, i): i for i in range(2)}
                try:
                    for job in as_completed(jobs):
                        name, start, end = ranges[jobs[job]]
                        part = job.result()
                        if len(part) != end - start:
                            raise RuntimeError(f"Wrong result size from {name}")
                        output[start:end] = part
                except BaseException:
                    stop.set()
                    raise
        if stopping():
            raise InterruptedError("Cancelled before return")
        return output
