#!/usr/bin/env python3
"""Examine the GPU engines immediately below and above each number of atoms at which they use different code.

The script first finds these numbers in the source files. A new number without a test in `TESTED` is an error, also if there is no GPU. Then it
operates `rattle` with each number. `rattle` compares the forces of the first and the last step with `cpu-f64`.

Command: `ci_size_limits.py [RATTLE cuda,vulkan]`.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ("gpu/src/vulkan_md.rs", "cuda/src/cuda_md.rs")
# A limit, and the systems that examine it. `lanes_log2` is different from each of 2048, 4096, ... up to its limit.
TESTED = {
    16_000: "the PME charges have a separate pass (atoms)",
    16_384: "the sequence of the values in the list (atoms)",
    65_535: "the list of water has 16 bits (molecules)",
    65_536: "the number of threads for each row, `1 << 16`",
    131_072: "the number of threads for each row, `1 << 17`",
    200_000: "the drift of LJ is a separate pass (atoms)",
}
# The numbers of atoms: one at a limit, and one above it.
ATOMS = sorted({n + d for n in (2048, 4096, 8192, *TESTED) for d in (0, 1)})
MOLECULES = [16_000 // 3, 16_000 // 3 + 1, 8192, 8193, 16_384, 16_385, 32_768, 32_769, 65_535, 65_536]
LJ = "[ atomtypes ]\nA 1.0 0.0 A 1.0 1.0\nB 1.0 0.0 A 0.95 0.8\n[ moleculetype ]\nA 1\n[ atoms ]\n1 A 1 A A 1 0.0 1.0\n[ moleculetype ]\nB 1\n[ atoms ]\n1 B 1 B B 1 0.0 1.5\n"


def limits_in(text: str) -> dict[int, str]:
    """All numbers from 1,000 that the code compares with the number of atoms or items."""
    found = {}
    for line in text.splitlines():
        code = line.split("//")[0]
        if not re.search(r"n_items|n_atoms|ATOMS|lanes_log2", code) or not re.search(r"[<>]|const |lanes_log2\(", code):
            continue
        for a, b in re.findall(r"\b(\d[\d_]{3,})\b(?!\.)|\b1 << (\d+)\b", code):
            value = int(a.replace("_", "")) if a else 1 << int(b)
            if value >= 1000:
                found[value] = line.strip()
    return found


def check_sources() -> None:
    """Each limit in the source files must be in `TESTED`."""
    found = {}
    for name in SOURCES:
        for value, line in limits_in((ROOT / name).read_text(encoding="utf-8")).items():
            found.setdefault(value, f"{name}: {line}")
    new = {v: line for v, line in found.items() if v not in TESTED}
    if new:
        raise AssertionError(f"these limits have no test in `ci_size_limits.py`: {new}")
    if missing := set(TESTED) - set(found):
        raise AssertionError(f"these limits are not in the source files now: {missing}. Remove them from `TESTED`")
    print(f"[PASS] {len(found)} limits for the number of atoms in the GPU engines, and each has a test")


def run(binary: Path, folder: Path, backend: str, kind: str, n: int) -> str:
    """Empty if the engine agrees with `cpu-f64` at the first and the last step."""
    here = folder / f"{backend}_{kind}_{n}"
    here.mkdir()
    spec: dict = {"engine": {"backend": backend, "threads": 2}, "integrator": {"dt": 0.002, "steps": 60}, "output": {"print_every": 60}}
    if kind == "water":
        (here / "top.itp").write_text((ROOT / "models" / "spce.itp").read_text(encoding="utf-8"), encoding="utf-8")
        spec |= {"units": "real", "forcefield": {"potential": "lj-cut", "cutoff": 0.8, "include": ["top.itp"]}, "electrostatics": {"method": "pme", "fourier_spacing": 0.15}}
        spec["system"] = {"density": 0.95, "temperature": 300.0, "seed": 1, "components": [{"molecule": "SOL", "count": n}]}
    else:
        (here / "top.itp").write_text(LJ, encoding="utf-8")
        spec |= {"units": "lj", "forcefield": {"potential": "lj-cut", "cutoff": 2.5, "include": ["top.itp"]}}
        parts = [("A", n)] if kind == "atoms" else [("A", n - n // 4), ("B", n // 4)]
        spec["system"] = {"density": 0.6, "temperature": 1.2, "seed": 1, "components": [{"molecule": a, "count": b} for a, b in parts]}
    (here / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
    proc = subprocess.run([str(binary), "run", "spec.json", "--json"], cwd=here, capture_output=True, text=True, timeout=600)
    try:
        out = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return f"no JSON: {proc.stderr[-200:]}"
    if not out.get("ok"):
        return out["diagnostics"][0]["message"][:300]
    return "" if "start_check" in out and "end_check" in out else "`rattle` did not compare the forces"


def check_sizes(binary: Path, backends: list[str], threads: int = 3) -> None:
    """Operate all numbers of atoms on all GPU engines."""
    work = [(b, kind, n) for b in backends for kind, sizes in (("atoms", ATOMS), ("mixture", ATOMS), ("water", MOLECULES)) for n in sizes]
    with tempfile.TemporaryDirectory(prefix="rattle_sizes_") as tmp, ThreadPoolExecutor(threads) as pool:
        results = list(pool.map(lambda w: run(binary, Path(tmp), *w), work))
    failed = [f"{b}, {n} {kind}: {text}" for (b, kind, n), text in zip(work, results) if text]
    for text in failed:
        print(f"  {text}")
    if failed:
        raise AssertionError(f"{len(failed)} of {len(work)} sizes failed")
    print(f"[PASS] {len(work)} sizes near the limits on {', '.join(backends)}: the forces of the first and the last step agree with cpu-f64")


if __name__ == "__main__":
    check_sources()
    if len(sys.argv) > 2:
        os.environ.setdefault("RATTLE_MODELS_DIR", str(ROOT / "models"))
        check_sizes(Path(sys.argv[1]).resolve(), sys.argv[2].split(","))
