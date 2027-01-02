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
from ci_random_systems import make, with_constraints  # noqa: E402

# The largest difference, relative to the sum of all parts of the energy without their sign. GROMACS adds them in `f32`.
LIMIT = 4e-5
# With a smaller `ewald-rtol`, the kernels of GROMACS do not agree with each other: for 1e-9, the difference is up to 0.9 kJ/mol.
SMALLEST_RTOL = 1e-6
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
constraints = {constraints}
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
            if words and words[0] == "#include":
                # The file of a force field. It contains `[ defaults ]`.
                parts["defaults"].append(line)
            elif words:
                parts[section].append(line)
    if not parts["defaults"]:
        parts["defaults"] = ["[ defaults ]", "1 2 no 1.0 1.0"]
    return [line for name in parts for line in parts[name]]


def command(words: list[str], folder: Path) -> str:
    env = {**os.environ, "OMP_NUM_THREADS": "1", "GMX_MAXBACKUP": "-1"}
    done = subprocess.run(words, cwd=folder, capture_output=True, text=True, env=env, timeout=300)
    if done.returncode != 0:
        # GROMACS writes the cause first, and then general information.
        causes = re.findall(r"ERROR \d+ \[.*?\n\n", done.stderr, re.S)
        raise AssertionError(f"`{' '.join(words[:2])}` stopped: {''.join(causes)[:700] or done.stderr[-700:] or done.stdout[-700:]}")
    return done.stdout


def rattle(binary: Path, folder: Path, spec: dict) -> dict:
    (folder / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
    done = subprocess.run([str(binary), "run", "spec.json", "--json"], cwd=folder, capture_output=True, text=True, timeout=300)
    return json.loads(done.stdout)


def molecule(name: str, atoms: list[tuple[str, float]], bonds: list[tuple[int, int]], kind: int, more: tuple[str, ...] = (), angle: int = 1) -> str:
    """A molecule without parameters. All angles, dihedral angles and pairs come from its bonds."""
    near = {k: [b if a == k else a for a, b in bonds if k in (a, b)] for k in range(1, len(atoms) + 1)}
    turns = [(a, b, c, d) for b in near for c in near[b] if b < c for a in near[b] if a != c for d in near[c] if d not in (a, b)]
    lines = ["[ moleculetype ]", f"{name} 3", "[ atoms ]", *(f"{k} {t} 1 {name} A{k} {k} {q}" for k, (t, q) in enumerate(atoms, 1))]
    lines += ["[ bonds ]", *(f"{a} {b} 1" for a, b in bonds)]
    lines += ["[ angles ]", *(f"{a} {b} {c} {angle}" for b in near for a in near[b] for c in near[b] if a < c)]
    lines += ["[ dihedrals ]", *(" ".join(map(str, turn)) + f" {kind}" for turn in turns), *more]
    lines += ["[ pairs ]", *(f"{a} {b} 1" for a, b in sorted({(min(t[0], t[3]), max(t[0], t[3])) for t in turns}))]
    return "\n".join(lines) + "\n"


METHYL = [("HC", 0.1123)] * 3
PEPTIDE = [("CT", -0.3662), *METHYL, ("C", 0.5972), ("O", -0.5679), ("N", -0.4157), ("H", 0.2719), ("CT", 0.0337), ("H1", 0.0823), ("CT", -0.1825)]
PEPTIDE += [*[("HC", 0.0603)] * 3, ("C", 0.5973), ("O", -0.5679), ("N", -0.4157), ("H", 0.2719), ("CT", -0.149), *[("H1", 0.0976)] * 3]
BONDS = [(1, 2), (1, 3), (1, 4), (1, 5), (5, 6), (5, 7), (7, 8), (7, 9), (9, 10), (9, 11), (11, 12), (11, 13), (11, 14), (9, 15), (15, 16), (15, 17)]
BONDS += [(17, 18), (17, 19), (19, 20), (19, 21), (19, 22)]
ALANINE = molecule("ALA", PEPTIDE, BONDS, 9, ("1 7 5 6 4", "5 9 7 8 4", "9 17 15 16 4", "15 19 17 18 4"))
ETHANOL = molecule(
    "ETH",
    [("opls_135", -0.18), ("opls_157", 0.145), ("opls_154", -0.683), ("opls_155", 0.418), *[("opls_140", 0.06)] * 5],
    [(1, 2), (2, 3), (3, 4), (1, 5), (1, 6), (1, 7), (2, 8), (2, 9)],
    3,
)
BUTANE = molecule(
    "BUT",
    [("CT3", -0.27), ("CT2", -0.18), ("CT2", -0.18), ("CT3", -0.27), *[("HA", 0.09)] * 10],
    [(1, 2), (2, 3), (3, 4), (1, 5), (1, 6), (1, 7), (2, 8), (2, 9), (3, 10), (3, 11), (4, 12), (4, 13), (4, 14)],
    9,
    angle=5,
)
# The force fields that come with GROMACS, and a molecule for each of them.
# `FF/FILE`: the molecule comes from `FILE.itp` of the force field.
FORCE_FIELDS = {"oplsaa/tip5p": ("SOL", "", 216), "charmm27": ("BUT", BUTANE, 30), "oplsaa": ("ETH", ETHANOL, 40), "amber03": ("ALA", ALANINE, 20), "amber99sb-ildn": ("ALA", ALANINE, 20)}


def force_field(name: str, folder: Path, data: Path) -> tuple[dict, str]:
    """A liquid with the parameters of a force field. All values come from its files."""
    molecule, text, count = FORCE_FIELDS[name]
    name, _, file = name.partition("/")
    place = data / f"{name}.ff"
    text = f'#include "{place / (file + ".itp")}"\n' if file else text
    (folder / "ff.itp").write_text(f'#include "{place / "forcefield.itp"}"\n{text}', encoding="utf-8")
    spec = {
        "units": "real",
        "forcefield": {"potential": "lj-cut", "cutoff": 1.0, "include": ["ff.itp"]},
        "electrostatics": {"method": "pme", "rtol": 1e-5},
        "system": {"box": [3.6, 3.6, 3.6], "temperature": 300.0, "seed": 3, "components": [{"molecule": molecule, "count": count}]},
        "integrator": {"dt": 0.0005, "equil_steps": 300},
    }
    return spec, f"{molecule} with {name}"


def compare(binary: Path, gmx: str, number: int | str, data: Path = Path()) -> tuple[str, str]:
    """The type of the system, and the difference if it is too large. `-` means that the system is not possible in GROMACS."""
    with tempfile.TemporaryDirectory(prefix="rattle_gmx_") as tmp:
        folder = Path(tmp)
        spec, words = make(number, folder) if isinstance(number, int) else force_field(number, folder, data)
        # GROMACS does not have the spline potential, and `coulomb_const` is always that of its units.
        if spec["units"] == "lj" and ("charges" in words or "spline" in words):
            return words, "-"
        spec["engine"] = {"backend": "nlist", "threads": 1}
        for key in ("thermostat", "barostat"):
            spec["integrator"].pop(key, None)
        spec["integrator"]["steps"] = 0
        spec["output"] = {"write_final": "start.state"}
        spec.get("electrostatics", {}).pop("pme_every", None)
        if "electrostatics" in spec:
            spec["electrostatics"]["rtol"] = max(spec["electrostatics"].get("rtol", 1e-5), SMALLEST_RTOL)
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
        texts = [(folder / name).read_text(encoding="utf-8") for name in spec["forcefield"]["include"]]
        if "two water models" in words:
            # In GROMACS, only one molecule type can have [ settles ].
            texts[-1] = with_constraints(texts[-1])
        top = merge(texts)
        top += ["[ system ]", "random system", "[ molecules ]"]
        top += [f"{c['molecule']} {c['count']}" for c in spec["system"]["components"]]
        (folder / "topol.top").write_text("\n".join(top) + "\n", encoding="utf-8")
        rtol = spec.get("electrostatics", {}).get("rtol", 1e-5)
        (folder / "run.mdp").write_text(MDP.format(constraints=spec["forcefield"].get("constraints", "none"), rc=rc, rtol=rtol, grid=grid, coulomb="PME" if charged else "Cut-off"), encoding="utf-8")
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
    found = re.search(r"Data prefix:\s+(\S+)", command([gmx, "--version"], ROOT))
    data = Path(found[1]) / "share" / "gromacs" / "top" if found else Path()
    names = [name for name in FORCE_FIELDS if (data / f"{name.partition('/')[0]}.ff").is_dir()]
    for name in names:
        words, text = compare(binary, gmx, name, data)
        if text:
            raise AssertionError(f"{words}: {text}")
    print(f"[PASS] {compared} random systems and {len(names)} force fields ({', '.join(names)}) have the same potential energy in GROMACS")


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
