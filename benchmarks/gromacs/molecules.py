#!/usr/bin/env python3
"""Make the inputs of `rattle` and GROMACS for a liquid of molecules, for `compare.py`. The two programs get the same start state.

Usage: molecules.py RATTLE FOLDER

FOLDER then has the start state, `spec.json` for `rattle`, and `conf.g96`, `topol.top` and `run.mdp` for GROMACS. The liquid has 1000 molecules of
ethanol (`models/ethanol_opls.itp`) at 300 K. The bonds of hydrogen have a constant length, and the time step is 2 fs.
"""
import json
import math
import subprocess
import sys
from pathlib import Path

MODEL = Path(__file__).resolve().parents[2] / "models" / "ethanol_opls.itp"
COUNT, CUTOFF, SPACING = 1000, 1.0, 0.12
MDP = """integrator = md
dt = 0.002
cutoff-scheme = Verlet
rcoulomb = {rc}
rvdw = {rc}
vdw-modifier = Potential-shift
coulombtype = PME
pme-order = 4
ewald-rtol = 1e-5
fourier-nx = {nx}
fourier-ny = {ny}
fourier-nz = {nz}
DispCorr = no
constraints = h-bonds
constraint-algorithm = lincs
continuation = yes
comm-mode = Linear
nstcomm = 100
"""


def smooth(n: int) -> int:
    """The smallest even number that is not smaller than `n` and has only the factors 2, 3 and 5."""
    while True:
        m = n
        for p in (2, 3, 5):
            while m % p == 0:
                m //= p
        if m == 1 and n % 2 == 0:
            return n
        n += 1


def rattle(binary: str, folder: Path, spec: dict) -> dict:
    (folder / "spec.json").write_text(json.dumps(spec, indent=1), encoding="utf-8")
    out = json.loads(subprocess.run([binary, "run", "spec.json", "--json"], cwd=folder, capture_output=True, text=True, check=False).stdout)
    if not out["ok"]:
        raise SystemExit(out["diagnostics"])
    return out


def main() -> None:
    binary, folder = str(Path(sys.argv[1]).resolve()), Path(sys.argv[2])
    folder.mkdir(parents=True, exist_ok=True)
    spec = {
        "units": "real",
        "engine": {"backend": "cpu-f32", "threads": 4},
        "forcefield": {"potential": "lj-cut", "cutoff": CUTOFF, "include": [str(MODEL)], "constraints": "h-bonds"},
        "electrostatics": {"method": "pme", "rtol": 1e-5, "fourier_spacing": SPACING},
        "system": {"density": 0.785, "temperature": 300.0, "seed": 1, "components": [{"molecule": "ETH", "count": COUNT}]},
        "integrator": {"dt": 0.002, "steps": 20000, "equil_steps": 5000, "thermostat": {"type": "csvr", "tau": 0.5}},
        "output": {"print_every": 20000, "write_final": "start.state"},
    }
    box = rattle(binary, folder, spec)["box"]
    grid = [smooth(math.ceil(side / SPACING)) for side in box]
    spec["system"] = {"structure": "start.state", "temperature": 300.0, "seed": 1, "components": spec["system"]["components"]}
    spec["electrostatics"] = {"method": "pme", "rtol": 1e-5, "grid": grid}
    spec["integrator"] = {"dt": 0.002, "steps": 0}
    spec["output"] = {}
    print("box", box, "grid", grid, "energy", rattle(binary, folder, spec)["final_pe"])
    rows = [line.split() for line in (folder / "start.state").read_text(encoding="utf-8").splitlines()[1:]]
    part = lambda a: [" ".join(f"{float(x):.9f}" for x in row[a : a + 3]) for row in rows]  # noqa: E731
    text = ["TITLE", "ethanol", "END", "POSITIONRED", *part(0), "END", "VELOCITYRED", *part(3), "END", "BOX", " ".join(f"{x:.9f}" for x in box), "END"]
    (folder / "conf.g96").write_text("\n".join(text) + "\n", encoding="utf-8")
    top = MODEL.read_text(encoding="utf-8") + f"\n[ system ]\nethanol\n\n[ molecules ]\nETH {COUNT}\n"
    (folder / "topol.top").write_text(top, encoding="utf-8")
    (folder / "run.mdp").write_text(MDP.format(rc=CUTOFF, nx=grid[0], ny=grid[1], nz=grid[2]), encoding="utf-8")


if __name__ == "__main__":
    main()
