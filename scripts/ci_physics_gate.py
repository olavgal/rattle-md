#!/usr/bin/env python3
"""Examine the forces, the energies and the time step of all engines, without a different engine (see `physics_gate.rs`).

Usage: `ci_physics_gate.py [--skip-gpu]`.
"""

from __future__ import annotations

import argparse
import ctypes
import os
import re
import shutil
import subprocess
import sys
import tempfile

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import ci_analysis_gate
import ci_check

F64 = ("nlist", "cluster-f64")
BASE_ENGINES = (*F64, "cluster-f32", "cluster-f32-mixed")
RULES = {"lj-spline": {"shift", "order", "axes", "sum", "turn", "step"}}
for _name in ("spce", "spcfw", "tip4p2005-nacl"):
    RULES[_name] = {"alpha", "shift", "order", "axes", "sum", "step"}


# The systems for the pair list check: atoms, a box for more than 65,536 cells, molecules, and molecules with ions.
LISTS = {
    "lj": ["--cells", "8", "--density", "0.8", "--temp", "1.5"],
    "lj-large-box": ["--cells", "17", "--density", "0.157", "--temp", "1.5"],
    "spce": ["--water", "spce", "--molecules-side", "8", "--cutoff", "0.9"],
    "tip4p2005-nacl": ["--water", "tip4p2005", "--nacl", "20", "--molecules-side", "8", "--density", "1.05", "--cutoff", "0.9"],
}


def has_cuda_gpu() -> bool:
    """Give `True` when `libcuda.so.1` and a minimum of one CUDA device are available."""
    try:
        lib = ctypes.CDLL("libcuda.so.1")
        if lib.cuInit(0) != 0:
            return False
        count = ctypes.c_int(0)
        if lib.cuDeviceGetCount(ctypes.byref(count)) != 0:
            return False
        return count.value > 0
    except OSError:
        return False


def limits(case: str, engine: str, rule: str) -> tuple[float, float]:
    """Give the smallest and the largest permitted value.

    The grid of PME causes the values of `alpha`, `shift` and `sum` for water. They are the same in `f64` and `f32`.
    """
    water, exact = case != "lj-spline", engine in F64
    if rule == "step":
        return 3.4, 4.5
    if rule in ("rotation", "ions"):
        # The standard error is approximately 0.01.
        return (-0.05, 0.05) if rule == "rotation" else (-0.08, 0.08)
    if rule == "reverse":
        return 0.0, 1.0e-8
    if rule == "alpha":
        return 0.0, 2.0e-3 if case == "spcfw" else 4.0e-4
    if water and rule in ("shift", "sum"):
        return 0.0, 1.2e-4 if case == "spcfw" else 4.0e-5
    if exact:
        return 0.0, 1.0e-9 if water else 1.0e-12
    return 0.0, 1.0e-4 if rule in ("turn", "shift") else 1.0e-5


def check_lists(cmds: dict[str, list[str]], names: list[str]) -> bool:
    """Compare the pair lists of `md_gpu` and `md_cuda` with all pairs, for 40 steps. Give `True` if all lists are correct."""
    good_all = True
    for name in names:
        for case, args in LISTS.items():
            res = subprocess.run([*cmds[name], *args, "--equil", "0", "--check-list", "40"], capture_output=True, text=True)
            found = re.search(r"(\d+) site pairs .* (\d+) missed, (\d+) double, .* (\d+) new lists", res.stdout)
            pairs, missed, double, lists = map(int, found.groups()) if found else (0, -1, -1, 0)
            good = res.returncode == 0 and pairs > 0 and missed == double == 0 and lists > 0
            good_all &= good
            print(f"  {case:<15} {name:<18} {'list':<8} {pairs} pairs, {missed} missed, {double} double, {lists} new lists  {'PASS' if good else 'FAIL'}")
            if not good:
                print(res.stderr.strip())
    return good_all


def main() -> None:
    """Compile the tool and compare each value with its limits."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-gpu", action="store_true")
    skip_gpu = parser.parse_args().skip_gpu
    gpu = not skip_gpu and shutil.which("glslc") is not None
    cuda = not skip_gpu and has_cuda_gpu()
    with tempfile.TemporaryDirectory(prefix="rattle_physics_") as tmp:
        cmds = ci_analysis_gate.compile_all(tmp, gpu=gpu, cuda=cuda)
        tool = os.path.join(tmp, "physics_gate")
        flags = ["--edition=2024", "-C", "opt-level=3", "-C", "codegen-units=1", *ci_check.rustc_target_flags(), "-A", "warnings"]
        flags += ["--extern", f"md={tmp}/libmd.rlib"]
        if gpu:
            flags += ["--cfg", "gpu", "--extern", f"md_gpu={tmp}/libmd_gpu.rlib", "-l", "vulkan"]
        if cuda:
            flags += ["--cfg", "cuda", "--extern", f"md_cuda={tmp}/libmd_cuda.rlib"]
        subprocess.run(["rustc", *flags, os.path.join(SCRIPTS_DIR, "physics_gate.rs"), "-o", tool], check=True)
        res = subprocess.run([tool, os.path.join(tmp, "spv")], capture_output=True, text=True)
        lists_good = check_lists(cmds, [name for name in ("md_gpu", "md_cuda") if name in cmds])
    if res.returncode != 0:
        raise SystemExit(f"the tool stopped: {res.stderr}")
    failed, found = not lists_good, set()
    for line in sorted(res.stdout.splitlines()):
        case, engine, rule, value = line.split()
        found.add((case, engine, rule))
        low, high = limits(case, engine, rule)
        good = low <= float(value) <= high
        failed |= not good
        print(f"  {case:<15} {engine:<18} {rule:<8} {float(value):.2e} (limit {f'{low} to {high}' if low else f'{high:.0e}'})  {'PASS' if good else 'FAIL'}")
    # A test without a result is also an error.
    active = list(BASE_ENGINES) + (["md_gpu"] if gpu else []) + (["md_cuda"] if cuda else [])
    for case, rules in RULES.items():
        for engine in active:
            more = {"reverse"} if engine in F64 else set()
            if case == "spce" and engine == "cluster-f64":
                more |= {"rotation"}
            if case == "tip4p2005-nacl" and engine in ("cluster-f32", "md_gpu", "md_cuda"):
                more |= {"rotation", "ions"}
            for rule in rules | more:
                skipped = engine == "nlist" and rule == "step" and case != "lj-spline"
                if not skipped and (case, engine, rule) not in found:
                    failed = True
                    print(f"  {case:<15} {engine:<18} {rule:<8} no result  FAIL")
    if failed:
        raise SystemExit("physics gate failed")
    print("  Physics gate: OK")


if __name__ == "__main__":
    main()
