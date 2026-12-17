# SPDX-License-Identifier: LicenseRef-HyperL-Community-1.0
"""Local desktop front end for the native HyperL engine. Requires Python 3.9+ and Tk."""
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import tkinter as tk
from tkinter import filedialog, ttk, simpledialog


def engine_path():
    name = "hyperl-engine.exe" if os.name == "nt" else "hyperl-engine"
    here = Path(sys.executable if getattr(sys, "frozen", False) else __file__).resolve().parent
    for directory in (here, here.parent / "engine" / "target" / "release"):
        if (directory / name).is_file():
            return str(directory / name)
    return shutil.which(name) or ""


def preferences_path():
    if os.name == "nt":
        root = Path(os.environ.get("APPDATA") or Path.home() / "AppData/Roaming")
    elif sys.platform == "darwin":
        root = Path.home() / "Library/Application Support"
    else:
        root = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return root / "HyperL" / "studio.json"


def read_settings(path):
    defaults = {"budget": "512", "device": "auto"}
    try:
        settings = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(settings, dict):
            defaults.update({k: settings[k] for k in defaults if isinstance(settings.get(k), str)})
    except (OSError, ValueError):
        pass
    return defaults


def save_settings(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8") as tmp:
        name = tmp.name
        try:
            json.dump({k: values[k] for k in ("budget", "device")}, tmp)
            tmp.flush()
        except BaseException:
            tmp.close()
            os.unlink(name)
            raise
    try:
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def command(values, action):
    exe = Path(values["engine"])
    if not exe.is_file():
        raise ValueError("Choose the HyperL engine executable.")
    if action in ("processors", "memory"):
        return [str(exe.resolve()), action]
    if action not in ("plan", "project", "bench", "cache"):
        raise ValueError("Unknown operation.")
    if not Path(values["model"]).is_file():
        raise ValueError("Choose an immutable SafeTensors file.")
    if not re.fullmatch(r"[A-Fa-f0-9]{64}", values["digest"]):
        raise ValueError("Enter the expected 64-character SHA-256.")
    if action == "cache":
        return [str(exe.resolve()), "cache", values["model"], values["digest"],
                values["cache_dir"], str(values["quota"] * 1048576)]
    if not all(values[k] for k in ("input", "weight")):
        raise ValueError("Enter both tensor names.")
    budget = int(values["budget"])
    if budget <= 0:
        raise ValueError("Enter a positive memory budget in MiB.")
    device = values["device"]
    if action == "plan" and device.startswith(("gpu:", "hbm:")):
        raise ValueError("GPU admission runs on the selected adapter during projection.")
    args = [str(exe.resolve()), action, values["model"], values["digest"], values["input"],
            values["weight"], str(budget * 1048576), device]
    if action == "project":
        if not values["output"] or Path(values["output"]).exists():
            raise ValueError("Choose a new output file.")
        args.append(values["output"])
    if action == "bench":
        args.append("10")
    if values["scale"]:
        args.extend(["--int4-scale", values["scale"]])
    return args


def recommendation(cpu_text, gpu_text, gpu, count=10):
    """Require complete, finite and identical output evidence from the two runs."""
    def metrics(text, expected):
        try:
            fields = dict(item.split("=", 1) for item in text.split())
            if fields["backend"] != expected or int(fields["repetitions"]) != count:
                raise ValueError
            signature = (int(fields["rows"]), int(fields["columns"]), fields["output_sha256"])
            if min(signature[:2]) < 1 or not re.fullmatch("[0-9a-f]{64}", signature[2]):
                raise ValueError
            setup, warm, tail = (float(fields[k]) for k in ("setup_ms", "median_ms", "p95_ms"))
            total = setup + count * warm
            if not all(math.isfinite(x) and x >= 0 for x in (setup, warm, tail, total)) or tail < warm:
                raise ValueError
            return signature, total, warm, tail, setup
        except (KeyError, ValueError, OverflowError) as error:
            raise ValueError("Incomplete benchmark results. Rebuild the native engine.") from error

    a, b = metrics(cpu_text, "cpu"), metrics(gpu_text, "gpu")
    if a[0] != b[0]:
        raise ValueError("Outputs differ. Keep the current setting and check numerical precision.")
    best = "CPU (auto)" if a[1] <= b[1] else gpu
    # Projection reuse has a fixed setup cost. Estimate when a faster warm
    # target starts to pay for itself without changing the user's selection.
    note = ""
    if a[2] != b[2]:
        fast, slow, label = (b, a, "GPU") if b[2] < a[2] else (a, b, "CPU")
        if fast[4] > slow[4]:
            crossover = (fast[4] - slow[4]) / (slow[2] - fast[2])
            if crossover < 100:
                note = f"\nEstimated {label} advantage from {int(crossover) + 1} identical runs."
            else:
                note = f"\n{label} setup may need over 100 runs to pay off."
        if fast[3] > slow[3]:
            note += " Lower median, higher p95 on " + label + "."
    return (f"For {count} identical projections, try {best}. Matching output hashes.\n"
            f"Estimated setup + {count} runs · CPU {a[1]:.3f} ms · GPU {b[1]:.3f} ms\n"
            f"Warm median / p95 · CPU {a[2]:.3f} / {a[3]:.3f} ms · GPU {b[2]:.3f} / {b[3]:.3f} ms{note.rstrip()}")


class Studio:
    def __init__(self, root):
        self.root = root
        if getattr(sys, "frozen", False) or (Path(__file__).parent / "local-runtime.json").is_file():
            from local_inference import local_window
            self.inference_window = None
            def open_inference():
                if self.inference_window is not None and self.inference_window.winfo_exists():
                    self.inference_window.lift()
                else:
                    self.inference_window = local_window(root)
            ttk.Button(root, text="Local text generation", command=open_inference).pack(anchor="w", padx=18, pady=4)

        root.title("HyperL Studio")
        pane = ttk.Frame(root, padding=18)
        pane.pack(fill="both", expand=True)
        pane.columnconfigure(1, weight=1)
        self.settings = preferences_path()
        data = dict(engine=engine_path(), model="", digest="", input="x", weight="w",
                    output="", scale="", **read_settings(self.settings))
        self.fields = {k: tk.StringVar(value=v) for k, v in data.items()}
        ttk.Label(pane, text="Tensor projection", font=("TkDefaultFont", 18)).grid(
            row=0, column=0, columnspan=3, sticky="w", pady=(0, 12))
        rows = [("engine", "Engine executable"), ("model", "Immutable SafeTensors file"),
                ("digest", "Expected SHA-256"), ("input", "Input tensor"), ("weight", "Weight tensor"),
                ("device", "Processor or worker count"), ("budget", "Tensor budget (MiB)"),
                ("scale", "Packed INT4 scale (optional)"), ("output", "New output file")]
        for row, (key, label) in enumerate(rows, 1):
            ttk.Label(pane, text=label).grid(row=row, column=0, sticky="w", padx=(0, 12))
            if key == "device":
                self.devices = ttk.Combobox(pane, textvariable=self.fields[key], values=["auto"])
                widget = self.devices
            else:
                widget = ttk.Entry(pane, textvariable=self.fields[key], width=48)
            widget.grid(row=row, column=1, sticky="ew", pady=3)
            if key in ("engine", "model", "output"):
                ttk.Button(pane, text="Browse…", command=lambda k=key: self.browse(k)).grid(row=row, column=2)
        tools = ttk.Frame(pane)
        tools.grid(row=10, columnspan=3, sticky="w", pady=12)
        migration = ttk.Frame(pane)
        migration.grid(row=12, columnspan=3, sticky="w", pady=8)
        from cuda_migrate import TARGETS
        self.target = ttk.Combobox(migration, values=TARGETS, state="readonly", width=8)
        self.target.current(0)
        self.target.pack(side="left")
        ttk.Button(migration, text="Migrate CUDA file…", command=self.migrate).pack(side="left", padx=4)
        ttk.Button(migration, text="Migrate source folder…", command=lambda: self.migrate(True)).pack(side="left")
        self.actions = []
        for action, label in [("processors", "Find processors"), ("plan", "Preview plan"), ("project", "Run projection"),
                              ("bench", "Benchmark")]:
            button = ttk.Button(tools, text=label, command=lambda a=action: self.start(a))
            button.pack(side="left", padx=(0, 4))
            self.actions.append(button)
        compare = ttk.Button(pane, text="Compare selected GPU with CPU", command=lambda: self.start("compare"))
        compare.grid(row=13, columnspan=3, sticky="w", pady=4)
        self.actions.append(compare)
        resources = ttk.Frame(pane)
        resources.grid(row=14, columnspan=3, sticky="w", pady=4)
        for text, action in [("Check memory", "memory"), ("Cache model…", "cache")]:
            button = ttk.Button(resources, text=text, command=lambda a=action: self.start(a))
            button.pack(side="left", padx=(0, 6))
            self.actions.append(button)
        self.hbm = tk.BooleanVar(value=False)
        ttk.Checkbutton(resources, text="Selected GPU has HBM · require live budget", variable=self.hbm).pack(side="left")
        safety = ttk.Frame(pane)
        safety.grid(row=15,columnspan=3,sticky="w",pady=4)
        ttk.Label(safety, text="RAM usage ceiling").pack(side="left")
        self.ceiling = tk.StringVar(value="Auto")
        ttk.Combobox(safety, textvariable=self.ceiling, values=["Auto","95","90","85","80","75","70","60","50"],
                     state="readonly", width=6).pack(side="left",padx=6)
        ttk.Label(safety, text="Device limits still apply · 95% maximum").pack(side="left")
        self.comparison = None
        self.stop = ttk.Button(tools, text="Cancel", command=self.cancel, state="disabled")
        self.stop.pack(side="left")
        self.status = tk.StringVar(value="Choose a model and enter its verified digest.")
        ttk.Label(pane, textvariable=self.status, wraplength=580, justify="left").grid(
            row=11, columnspan=3, sticky="w")
        self.process = None
        self.closing = False
        root.protocol("WM_DELETE_WINDOW", self.close)

    def browse(self, key):
        path = filedialog.asksaveasfilename(defaultextension=".safetensors") if key == "output" else filedialog.askopenfilename()
        if path:
            self.fields[key].set(path)

    def migrate(self, folder=False):
        if self.process is not None:
            return
        source = filedialog.askdirectory() if folder else filedialog.askopenfilename()
        if not source:
            return
        dest = filedialog.askdirectory(title="Parent directory for the new translated folder")
        if not dest:
            return
        dest = str(Path(dest) / (Path(source).stem + "-" + self.target.get()))
        launcher = [sys.executable] if getattr(sys, "frozen", False) else [sys.executable, __file__]
        args = launcher + ["--migrate-cuda", source, dest, "--target", self.target.get(), "--engine", self.fields["engine"].get()]
        self.spawn("migrate", {}, args)

    def start(self, action):
        if self.process is not None:
            return
        values = {k: v.get() for k, v in self.fields.items()}
        try:
            if action == "cache":
                directory = filedialog.askdirectory(title="Choose private storage for an unencrypted model copy")
                if not directory:
                    return
                usage = shutil.disk_usage(directory)
                reserve = max(256 * 1048576, (usage.total + 19) // 20)
                room = max(0, usage.free - reserve) // 1048576
                quota = simpledialog.askinteger("Model cache",
                    f"{room:,} MiB available for new data after reserving {reserve / 1048576:,.0f} MiB.\n"
                    "Set the total cache limit in MiB. Copies stay on this drive until you delete them.",
                    minvalue=1, initialvalue=max(1, min(4096, room)))
                if not quota:
                    return
                values.update(cache_dir=directory, quota=quota)
            if self.hbm.get() and action in ("bench", "project", "compare", "plan"):
                if not values["device"].startswith(("gpu:", "hbm:")):
                    raise ValueError("Select a dedicated GPU whose HBM technology you have verified.")
                values["device"] = "hbm:" + values["device"].split(":", 1)[1]
            if action == "compare":
                if not values["device"].startswith(("gpu:", "hbm:")):
                    raise ValueError("Find processors and select a GPU to compare.")
                args = command(dict(values, device="auto"), "bench")
                self.comparison = None
            else:
                args = command(values, action)
        except (ValueError, OSError) as err:
            self.status.set(str(err))
            return
        self.spawn(action, values, args)

    def spawn(self, action, values, args):
        try:
            # File-backed output keeps device discovery from blocking on full pipes.
            self.log = tempfile.TemporaryFile()
            try:
                env = os.environ.copy()
                if self.ceiling.get() != "Auto":
                    env["HYPERL_MAX_USAGE_PERCENT"] = str(min(int(self.ceiling.get()),
                        int(env.get("HYPERL_MAX_USAGE_PERCENT", "95"))))
                self.process = subprocess.Popen(args, env=env, stdin=subprocess.DEVNULL, stdout=self.log,
                                                stderr=subprocess.STDOUT, creationflags=(
                                                    subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0))
            except (OSError,ValueError):
                self.log.close()
                raise
        except (ValueError, OSError) as err:
            self.status.set(str(err))
            return
        self.cancelled = False
        self.status.set({"memory": "Checking available memory…", "cache": "Verifying the model cache…", "compare":"Measuring CPU and the selected GPU…", "migrate": "Translating CUDA source…", "processors": "Discovering processors…", "plan": "Verifying model and planning…",
                         "project": "Running projection…", "bench": "Measuring 10 warm projections on the selected processor…"}[action])
        for button in self.actions:
            button.state(["disabled"])
        self.stop.state(["!disabled"])
        self.poll(action, values)

    def poll(self, action, values):
        if self.process.poll() is None:
            self.root.after(80, self.poll, action, values)
            return
        code = self.process.returncode
        self.process = None
        self.log.seek(0)
        result = self.log.read(32768).decode("utf-8", errors="replace").strip()
        self.log.close()
        if self.closing:
            self.root.destroy()
            return
        if self.cancelled:
            self.comparison = None
            result, code = "Cancelled", 1
        if code == 0 and action == "compare":
            try:
                if self.comparison is None:
                    self.comparison = result
                    self.spawn(action, values, command(values,"bench"))
                    if self.process is not None:
                        return
                    result = self.status.get()
                else:
                    result = recommendation(self.comparison, result, values["device"])
            except (ValueError, OSError) as err:
                result = str(err)
        if code == 0 and action == "memory":
            try:
                info = dict(item.split("=", 1) for item in result.split())
                total, available, budget = [int(info[k]) / 1048576 for k in
                                            ("total_bytes", "available_bytes", "budget_bytes")]
                result = (f"{total:,.0f} MiB total  ·  {available:,.0f} MiB available  ·  "
                          f"{budget:,.0f} MiB working budget\n"
                          f"{info['max_usage_percent']}% usage ceiling  ·  "
                          f"{int(info['reserve_bytes'])/1048576:,.0f} MiB minimum reserve  ·  "
                          f"{int(info['protected_bytes'])/1048576:,.0f} MiB left for other apps")
                if not budget:
                    result += "\nLow memory. New work is paused."
            except (KeyError, ValueError):
                result = "Memory report unavailable. Check the engine version."
        if code == 0 and action == "cache":
            if Path(result).is_file():
                self.fields["model"].set(result)
                result = "Using verified cached model at " + result
            else:
                result = "Cache path unavailable."
        if code == 0 and action == "processors":
            self.devices["values"] = ["auto"] + [s for s in result.splitlines() if s.startswith(("gpu:", "hbm:"))]
        if code == 0 and action in ("plan", "project"):
            try:
                save_settings(self.settings, dict(values, device=self.fields["device"].get()))
            except OSError as err:
                result += f"\nSettings could not be saved: {err}"
        self.status.set(result or ("Finished" if code == 0 else f"Engine exited with code {code}"))
        self.stop.state(["disabled"])
        for button in self.actions:
            button.state(["!disabled"])

    def cancel(self):
        process = self.process
        if process is not None:
            self.cancelled = True
        if process is not None and process.poll() is None:
            try:
                process.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGINT)
            except OSError:
                process.terminate()
            self.root.after(3000, lambda: process.kill() if process.poll() is None else None)

    def close(self):
        if self.process is None:
            self.root.destroy()
        else:
            self.closing = True
            self.cancel()


if __name__ == "__main__":
    if sys.argv[1:] == ["--accelerators"]:
        from accelerators import STACKS
        for stack, (label, route, step, _) in STACKS.items():
            print(f"{stack:18} {label}: {route or 'SDK port required'}. {step}")
        sys.exit(0)
    if sys.argv[1:2] == ["--migrate-cuda"]:
        from cuda_migrate import main
        main(sys.argv[2:], engine_path())
        sys.exit(0)
    if len(sys.argv) == 2 and sys.argv[1] == "--local-check":
        from local_inference import generate, bundle_dir
        proof = generate(bundle_dir(), "What is two plus two? Answer briefly.")
        if not proof["tokens"] or not proof["text"].strip():
            raise SystemExit("The model produced no text")
        print(json.dumps({"backend": proof["backend"], "tokens": len(proof["tokens"]), "text": proof["text"]}))
        sys.exit(0)
    window = tk.Tk()
    Studio(window)
    window.mainloop()
