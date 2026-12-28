"""Profile the exact embedded test programs, separately from the unmodified pytest run."""

import ast
import json
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from textwrap import dedent

GUARD = Path("tests/ut/observability/runtime_guard/test_import_order.py")
LORA = Path("tests/ut/lora/test_lora.py")
CASES = (
    ("guard", GUARD, "test_detector_first_import_and_lazy_config_exports"),
    ("real", LORA, "test_lora_modules_import_without_preloading_ops_real_torch_npu"),
    ("deferred", LORA, "test_lora_deferred_imports_usable_after_standalone_import_and_ops_init"),
)


def extract(path, name):
    source = ast.parse(path.read_text(encoding="utf8"))
    test = next(n for n in source.body if isinstance(n, ast.FunctionDef) and n.name == name)
    code = next(n.value for n in test.body if isinstance(n, ast.Assign) and n.targets[0].id == "code")
    args = ()
    if name.endswith("real_torch_npu"):
        args = ast.literal_eval(
            next(n.value for n in source.body if isinstance(n, ast.Assign) and n.targets[0].id == "_LORA_MODULES")
        )
        assert len(args) == 5
    return dedent(ast.literal_eval(code)), args


def instrument(code):
    lines = code.splitlines()
    markers = {
        "import vllm_ascend.observability.runtime_guard.detector.token_repeat": "detector",
        "exported = runtime_config.RuntimeConfig": "lazy_config",
        "import torch": "torch",
        "import vllm_ascend.ops  # noqa: F401": "ops",
        "import vllm_ascend.lora.fused_moe as lora_fused_moe": "lora",
        "ctx = SimpleNamespace(permuted_lora_indices=torch.tensor([1, 2], dtype=torch.int32))": "assertions",
        "assert exported is RuntimeConfig": "assertions",
    }
    body = [
        "import time as _t",
        "def _mark(label): print('@@T',label,_t.perf_counter_ns(),_t.process_time_ns(),flush=True)",
        "_mark('prepare')",
    ]
    for line in lines:
        if line in markers:
            body.append(f"_mark({markers[line]!r})")
        if line.strip() == "importlib.import_module(module)":
            body.append("    _mark(module)")
        body.append(line)
    body.append("_mark('exit')")
    return "\n".join(body)


def profile_imports(stderr):
    totals = Counter()
    largest = []
    for line in stderr.splitlines():
        if not line.startswith("import time:"):
            continue
        parts = line.removeprefix("import time:").split("|")
        if len(parts) != 3 or not parts[0].strip().isdigit() or not parts[1].strip().isdigit():
            continue
        name = parts[2].strip()
        totals[name.split(".")[0]] += int(parts[0])
        largest.append((int(parts[1]), name))
    return {"self_us": totals.most_common(15), "inclusive_us": sorted(largest, reverse=True)[:16]}


def run(label, path, name, mode):
    code, args = extract(path, name)
    env = os.environ.copy()
    if path == LORA:
        env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
        env.setdefault("OMP_NUM_THREADS", "1")
        env.setdefault("OPENBLAS_NUM_THREADS", "1")
    flags = []
    if mode == "trace":
        flags = ["-X", "importtime"]
    if mode == "stages":
        code = instrument(code)
    if mode in ("gc", "both"):
        code = "import gc\ngc.set_threshold(50000, 10, 10)\n" + code
    if mode == "lower":
        code = "import gc\ngc.set_threshold(10000, 10, 10)\n" + code
    if mode in ("threads", "both", "lower"):
        env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    start = time.perf_counter_ns()
    p = subprocess.run(
        ["/usr/bin/time", "-f", "PEAK_RSS_KIB %M", sys.executable, *flags, "-c", code, *args],
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )
    end = time.perf_counter_ns()
    if p.returncode:
        print(label, mode, p.stderr[-2300:])
        raise RuntimeError(label)
    result = {"case": label, "mode": mode, "elapsed": round((end - start) / 1e9, 4)}
    result["peak_kib"] = int(p.stderr.rsplit("PEAK_RSS_KIB ", 1)[1].strip())
    assert result["peak_kib"] > 0
    if mode == "stages":
        stamps = [("start", start, 0)]
        for line in p.stdout.splitlines():
            if line.startswith("@@T "):
                _, part, wall, cpu = line.split()
                stamps.append((part, int(wall), int(cpu)))
        assert stamps[-1][0] == "exit"
        stamps.append(("end", end, 0))
        result["wall"] = {a: round((w2 - w) / 1e9, 5) for (a, w, _), (_, w2, _) in zip(stamps, stamps[1:])}
        result["cpu"] = {a: round((c2 - c) / 1e9, 5) for (a, _, c), (_, _, c2) in zip(stamps[1:], stamps[2:-1])}
    if mode == "trace":
        result.update(profile_imports(p.stderr))
    print("PROFILE", json.dumps(result), flush=True)


if __name__ == "__main__":
    modes = ["plain", "threads", "gc", "both", "lower"]
    for case in CASES:
        run(*case, "warmup")
    for i in range(len(modes)):
        for mode in modes[i:] + modes[:i]:
            for case in CASES:
                run(*case, mode)
