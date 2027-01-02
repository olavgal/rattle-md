#!/usr/bin/env python3
"""Compare the potential energy of random systems with GROMACS, for the same topology files.

`ci_random_systems.py` compares the engines of this simulator. But `rattle` makes the system for all of them. Thus that test cannot find an
error in the topology, for example an incorrect `comb-rule`. GROMACS has different code for all of this.

Command: `ci_gromacs_topologies.py RATTLE [--first N] [--count N]`. `GMX_BIN` or `PATH` gives GROMACS.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from ci_gromacs_gate import find_gromacs  # noqa: E402
from ci_random_systems import make  # noqa: E402

# The largest difference, relative to the sum of all parts of the energy without their sign. GROMACS adds them in `f32`.
LIMIT = 2e-5
MDP = """integrator = md
nsteps = 0
nstenergy = 1
nstcalcenergy = 1
cutoff-scheme = Verlet
verlet-buffer-tolerance = -1
nstlist = 1
rlist = {rc}
coulombtype = {coulomb}
coulomb-modifier = None
rcoulomb = {rc}
ewald-rtol = {rtol}
pme-order = 4
fourier-nx = {grid[0]}
fourier-ny = {grid[1]}
fourier-nz = {grid[2]}
vdwtype = Cut-off
vdw-modifier = Potential-shift
rvdw = {rc}
DispCorr = no
continuation = yes
comm-mode = None
"""


def smooth(n: int) -> int:
    """The smallest multiple of 2 from `n` that is a product of 2, 3 and 5."""
    while True:
        m = n
        for f in (2, 3, 5):
            while m % f == 0:
                m //= f
        if m == 1 and n % 2 == 0:
            return n
        n += 1


def merge(files: list[str]) -> list[str]:
    """The lines of all files. In GROMACS, all atom types must come before the first molecule."""
    first = ("defaults", "atomtypes", "nonbond_params")
    parts: dict[str, list[str]] = {name: [] for name in (*first, "molecules")}
    for text in files:
        section = "molecules"
        for line in text.splitlines():
            words = line.split(";")[0].split()
            if words and words[0] == "[":
                section = words[1] if words[1] in first else "molecules"
            if words:
                parts[section].append(line)
    if not parts["defaults"]:
        parts["defaults"] = ["[ defaults ]", "1 2 no 1.0 1.0"]
    return [line for name in parts for line in parts[name]]


def command(words: list[str], folder: Path) -> str:
    env = {**os.environ, "OMP_NUM_THREADS": "1", "GMX_MAXBACKUP": "-1"}
    done = subprocess.run(words, cwd=folder, capture_output=True, text=True, env=env, timeout=300)
    if done.returncode != 0:
        raise AssertionError(f"`{' '.join(words[:2])}` stopped: {done.stderr[-700:] or done.stdout[-700:]}")
    return done.stdout


def rattle(binary: Path, folder: Path, spec: dict) -> dict:
    (folder / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
    done = subprocess.run([str(binary), "run", "spec.json", "--json"], cwd=folder, capture_output=True, text=True, timeout=300)
    return json.loads(done.stdout)


def compare(binary: Path, gmx: str, number: int) -> tuple[str, str]:
    """The type of the system, and the difference if it is too large. `-` means that the system is not possible in GROMACS."""
    with tempfile.TemporaryDirectory(prefix="rattle_gmx_") as tmp:
        folder = Path(tmp)
        spec, words = make(number, folder)
        # GROMACS does not have the spline potential, and `coulomb_const` is always that of its units.
        if spec["units"] == "lj" and ("charges" in words or "spline" in words):
            return words, "-"
        spec["engine"] = {"backend": "nlist", "threads": 1}
        spec["integrator"].pop("thermostat", None)
        spec["integrator"]["steps"] = 0
        spec["output"] = {"write_final": "start.state"}
        spec.get("electrostatics", {}).pop("pme_every", None)
        first = rattle(binary, folder, spec)
        if not first["ok"]:
            return words, "-"
        box, rc = first["box"], spec["forcefield"]["cutoff"]
        grid = [smooth(math.ceil(side / 0.1)) for side in box]
        charged = "electrostatics" in spec
        if charged:
            spec["electrostatics"].update(grid=grid)
            spec["electrostatics"].pop("fourier_spacing", None)
        for key in ("density", "box", "mc_sweeps"):
            spec["system"].pop(key, None)
        spec["system"]["structure"] = "start.state"
        spec["integrator"]["equil_steps"] = 0
        spec["output"] = {}
        ours = rattle(binary, folder, spec)
        if not ours["ok"]:
            return words, f"rattle: {ours['diagnostics']}"
        atoms = [line.split()[:3] for line in (folder / "start.state").read_text(encoding="utf-8").splitlines()[1:]]
        rows = [" ".join(f"{float(x):.9f}" for x in atom) for atom in atoms]
        text = ["TITLE", "random system", "END", "POSITIONRED", *rows, "END", "BOX", " ".join(f"{x:.9f}" for x in box), "END"]
        (folder / "conf.g96").write_text("\n".join(text) + "\n", encoding="utf-8")
        top = merge([(folder / name).read_text(encoding="utf-8") for name in spec["forcefield"]["include"]])
        top += ["[ system ]", "random system", "[ molecules ]"]
        top += [f"{c['molecule']} {c['count']}" for c in spec["system"]["components"]]
        (folder / "topol.top").write_text("\n".join(top) + "\n", encoding="utf-8")
        rtol = spec.get("electrostatics", {}).get("rtol", 1e-5)
        (folder / "run.mdp").write_text(MDP.format(rc=rc, rtol=rtol, grid=grid, coulomb="PME" if charged else "Cut-off"), encoding="utf-8")
        command([gmx, "grompp", "-f", "run.mdp", "-c", "conf.g96", "-p", "topol.top", "-o", "run.tpr", "-maxwarn", "10"], folder)
        command([gmx, "mdrun", "-s", "run.tpr", "-deffnm", "run", "-ntmpi", "1", "-ntomp", "1", "-nb", "cpu", "-pme", "cpu", "-pin", "off", "-noconfout"], folder)
        log = (folder / "run.log").read_text(encoding="utf-8")
    block = log[log.index("   Energies (") :].split("\n\n")[0].splitlines()[1:]
    energies = {}
    for names, values in zip(block[::2], block[1::2]):
        for k, value in enumerate(re.findall(r"[-+]?\d\.\d+e[-+]\d+", values)):
            energies[names[15 * k : 15 * k + 15].strip()] = float(value)
    parts = [v for k, v in energies.items() if k not in ("Potential", "Kinetic En.", "Total Energy", "Conserved En.", "Temperature", "Pressure (bar)", "Constr. rmsd", "Pres. DC (bar)")]
    want, size = energies["Potential"], sum(map(abs, parts))
    error = abs(ours["final_pe"] - want) / size
    if "-v" in sys.argv:
        print(f"  system {number} ({words}): rattle {ours['final_pe']:.4f}, GROMACS {want:.4f}, relative to all parts {error:.1e}", flush=True)
    return words, "" if error < LIMIT else f"rattle {ours['final_pe']:.5f}, GROMACS {want:.5f} {energies}"


def check_topologies(binary: Path, numbers: range, threads: int = 4) -> None:
    """Compare all systems, and stop with an error if one of them is different."""
    gmx, failed, compared = find_gromacs(), 0, 0
    with ThreadPoolExecutor(threads) as pool:
        for number, (words, text) in zip(numbers, pool.map(lambda k: compare(binary, gmx, k), numbers)):
            compared += text != "-"
            if text not in ("", "-"):
                failed += 1
                print(f"  system {number} ({words}): FAIL: {text}", flush=True)
    if failed or compared < len(numbers) // 2:
        raise AssertionError(f"{failed} of {compared} random systems have a different energy in GROMACS")
    print(f"[PASS] {compared} random systems have the same potential energy in GROMACS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("-v", action="store_true")
    args = parser.parse_args()
    os.environ.setdefault("RATTLE_MODELS_DIR", str(ROOT / "models"))
    check_topologies(args.binary.resolve(), range(args.first, args.first + args.count), args.threads)
