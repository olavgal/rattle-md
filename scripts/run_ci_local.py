#!/usr/bin/env python3
"""The script operates the full GitHub CI suite locally before you push the code.

The runner does nine stages in sequence:
1. The script operates standard checks (`style`, `antt`, `typecheck`, `consistency`, `trust`, `test`, `energy`, `memory`, `proof`) with `python3 -S`.
2. The script operates ASD-STE100 validation on all prose with `ste_check.py`.
3. The script compares Lennard-Jones forces of all CPU engines with LAMMPS with `ci_lammps_gate.py`.
4. The script examines the analysis, the thermostat and `infretis` with `ci_analysis_gate.py`.
5. The script examines the forces and the time step of all engines, without a different engine, with `ci_physics_gate.py`.
6. The script examines the memory access of the threads with `ci_threads.py`.
7. The script compares energies with the values of NIST with `ci_nist_gate.py`.
8. The script examines the `rattle` CLI, file formats, models, GPU pair tables and Python package with `ci_generalize_test.py`.
   It also examines incorrect inputs, each value of an input, random systems, the limits for the number of atoms, and topologies against GROMACS.
9. The script operates energy drift and speed checks against GROMACS with `ci_gromacs_gate.py`.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.join(ROOT, ".tools")


def find_ste_python() -> str:
    """The function finds a Python binary with the `ste100` module.

    The function examines these locations in sequence: `STE_PYTHON`, `.tools/ste-env` (from `setup_env.py`),
    the GitHub CI location and the Python binary of this script.
    """
    candidates = [
        os.environ.get("STE_PYTHON"),
        os.path.join(TOOLS, "ste-env", "bin", "python"),
        "/tmp/ste-venv/bin/python",
        sys.executable,
    ]
    for cand in candidates:
        if not cand or not os.path.exists(cand):
            continue
        res = subprocess.run([cand, "-c", "import ste100"], capture_output=True)
        if res.returncode == 0:
            return cand
    raise RuntimeError("Python environment with ste100 not found; run scripts/setup_env.py or set STE_PYTHON")


def find_gmx_bin() -> str:
    """The function finds a local GROMACS binary.

    The function examines these locations in sequence: `GMX_BIN`, `.tools/md-env` (from `setup_env.py`), `PATH`
    and the GitHub CI location.
    """
    candidates = [
        os.environ.get("GMX_BIN"),
        os.path.join(TOOLS, "md-env", "bin", "gmx"),
        shutil.which("gmx"),
        "/tmp/gmx-env/bin/gmx",
    ]
    for cand in candidates:
        if cand and os.path.exists(cand):
            return cand
    raise RuntimeError("GROMACS binary not found; run scripts/setup_env.py or set GMX_BIN")


# The parts that a stage cannot examine on this system, for example because there is no GPU.
MISSING: list[str] = []


def operate(command: list[str], env: dict[str, str] | None = None) -> None:
    """Operate one stage, and keep each line of its output about a part without a test."""
    env = {**(env or os.environ), "PYTHONUNBUFFERED": "1"}
    with subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as process:
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            if "NOT EXAMINED" in line or "[SKIP]" in line:
                MISSING.append(line.strip())
    if process.returncode != 0:
        raise subprocess.CalledProcessError(process.returncode, command)


def main() -> None:
    """The function operates all local CI stages before you push the code."""
    parser = argparse.ArgumentParser(description="Operate the full CI suite locally.")
    parser.add_argument("--reps", type=int, default=3, help="GROMACS speed repetitions")
    parser.add_argument("--threads", type=int, default=0, help="Thread count for GROMACS checks")
    parser.add_argument("--skip-gromacs", action="store_true", help="Omit the GROMACS benchmark stage")
    parser.add_argument("--skip-lammps", action="store_true", help="Omit the LAMMPS force stage")
    parser.add_argument("--skip-analysis", action="store_true", help="Omit the analysis stage")
    parser.add_argument("--skip-infretis", action="store_true", help="Omit infretis in the analysis stage")
    args = parser.parse_args()

    print("=== [1/9] ci_check.py --check all (stdlib-only python3 -S) ===", flush=True)
    operate([sys.executable, "-S", os.path.join(SCRIPTS, "ci_check.py"), "--check", "all"])

    print("\n=== [2/9] ASD-STE100 prose validation ===", flush=True)
    ste_py = find_ste_python()
    operate([ste_py, os.path.join(SCRIPTS, "ste_check.py"), "--fail-on", "error", "--summary-only"])

    if not args.skip_lammps:
        print("\n=== [3/9] LAMMPS force gate ===", flush=True)
        operate([sys.executable, "-S", os.path.join(SCRIPTS, "ci_lammps_gate.py")])

    if not args.skip_analysis:
        print("\n=== [4/9] Analysis, thermostat and infretis gate ===", flush=True)
        extra = ["--skip-infretis"] if args.skip_infretis else []
        operate([sys.executable, "-S", os.path.join(SCRIPTS, "ci_analysis_gate.py"), *extra])

    print("\n=== [5/9] Physics gate ===", flush=True)
    operate([sys.executable, "-S", os.path.join(SCRIPTS, "ci_physics_gate.py")])

    print("\n=== [6/9] Thread check ===", flush=True)
    operate([sys.executable, "-S", os.path.join(SCRIPTS, "ci_threads.py")])

    print("\n=== [7/9] NIST gate ===", flush=True)
    operate([sys.executable, "-S", os.path.join(SCRIPTS, "ci_nist_gate.py")])

    print("\n=== [8/9] Generalized CLI, formats and Python gate ===", flush=True)
    try:
        gmx_env = dict(os.environ, GMX_BIN=find_gmx_bin())
    except RuntimeError:
        gmx_env = dict(os.environ)
    operate([sys.executable, "-S", os.path.join(SCRIPTS, "ci_generalize_test.py")], gmx_env)

    if not args.skip_gromacs:
        print("\n=== [9/9] GROMACS energy-drift and speed gate ===", flush=True)
        env = dict(os.environ, GMX_BIN=find_gmx_bin())
        cmd = [
            sys.executable,
            "-S",
            os.path.join(SCRIPTS, "ci_gromacs_gate.py"),
            "--reps",
            str(args.reps),
        ]
        if args.threads > 0:
            cmd.extend(["--threads", str(args.threads)])
        operate(cmd, env)

    for name in ("gromacs", "lammps", "analysis", "infretis"):
        if getattr(args, f"skip_{name}"):
            MISSING.append(f"{name}: NOT EXAMINED (--skip-{name})")
    print("\nALL LOCAL CI CHECKS PASSED!", flush=True)
    if MISSING:
        print(f"But {len(MISSING)} parts were not examined:\n  " + "\n  ".join(MISSING), flush=True)


if __name__ == "__main__":
    main()
