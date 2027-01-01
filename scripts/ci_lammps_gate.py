#!/usr/bin/env python3
"""Compare Lennard-Jones forces and energies of all CPU engines with LAMMPS in double precision.

The script makes two systems for each pair potential (`lj-cut` and `lj-spline`). One box is a cube. The other box contains
a slab and has three different sides. LAMMPS (`lj/cut` and `lj/cubic`)
and the engines of Rattle then calculate the forces at the same positions. `engine_forces.rs` measures the difference.
"""

from __future__ import annotations

import itertools
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import ci_check

CASES = {"lj-cut": "lj/cut", "lj-spline": "lj/cubic"}
# The lattice is a cube with the side 17.88. In the `slab` box, a large part along `Z` has no atoms.
BOXES = {"cube": [], "slab": ["--box", "18.5,0,53.7"]}

# The largest relative error of the forces of the `f64` engines, of the forces of the `f32` engine, and of the energy.
# The rounding of the `f32` positions causes an error of `8e-6` for the two potentials.
TOL_F64 = 1.0e-14
TOL_F32 = 2.0e-5
TOL_ENERGY = 1.0e-13


def lammps_forces(lmp: str, work: str, state: str, style: str) -> tuple[str, float]:
    """Calculate the forces of a state file with LAMMPS. The result is the path of the force file and the energy."""
    with open(state, encoding="utf-8") as fh:
        rows = [line.split() for line in fh if line.strip()]
    head = rows[0]
    # A box that is not a cube has three lengths, thus 12 columns.
    sides = head[1:4] if len(head) >= 12 else [head[1]] * 3
    n, (cutoff, _, sigma, epsilon, mass) = head[0], head[4 if len(head) >= 12 else 2 :][:5]
    with open(os.path.join(work, "init.data"), "w", encoding="utf-8") as fh:
        fh.write(f"LJ\n\n{n} atoms\n1 atom types\n\n")
        for axis, side in zip("xyz", sides):
            fh.write(f"0.0 {side} {axis}lo {axis}hi\n")
        fh.write(f"\nMasses\n\n1 {mass}\n\nAtoms # atomic\n\n")
        for i, row in enumerate(rows[1:]):
            fh.write(f"{i + 1} 1 {row[0]} {row[1]} {row[2]}\n")
    pair = [f"pair_style {style}", f"pair_coeff 1 1 {epsilon} {sigma}"]
    if style == "lj/cut":
        pair = [f"pair_style {style} {cutoff}", f"pair_coeff 1 1 {epsilon} {sigma}", "pair_modify shift yes tail no"]
    lines = [
        "units lj",
        "atom_style atomic",
        "atom_modify map yes sort 0 0.0",
        "read_data init.data",
        *pair,
        "neighbor 0.3 bin",
        "thermo_style custom step pe",
        "thermo_modify norm no format float %.17g",
        "dump d0 all custom 1 forces.dump id fx fy fz",
        "dump_modify d0 sort id format float %.17e",
        "run 0",
    ]
    with open(os.path.join(work, "in.lmp"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    subprocess.run([lmp, "-in", "in.lmp", "-log", "log.lammps", "-screen", "none"], cwd=work, check=True)
    with open(os.path.join(work, "log.lammps"), encoding="utf-8") as fh:
        log = [line.split() for line in fh]
    energy = float(log[next(i for i, row in enumerate(log) if row[:2] == ["Step", "PotEng"]) + 1][1])
    path = os.path.join(work, "forces.txt")
    with open(os.path.join(work, "forces.dump"), encoding="utf-8") as src, open(path, "w", encoding="utf-8") as out:
        for line in src.readlines()[9:]:
            out.write(" ".join(line.split()[1:]) + "\n")
    return path, energy


def main() -> None:
    """Compile the tool, make the states and compare the forces."""
    lmp = os.environ.get("LMP_BIN") or os.path.join(ROOT, ".tools", "md-env", "bin", "lmp")
    if not os.path.exists(lmp):
        raise RuntimeError("LAMMPS binary not found; run scripts/setup_env.py or set LMP_BIN")
    failed = False
    with tempfile.TemporaryDirectory(prefix="rattle_lammps_") as tmp:
        md_rs, sim_rs = ci_check.stage_rust_sources(os.path.join(tmp, "src"), use_real_simd=False)
        flags = ["--edition=2024", "-C", "opt-level=3", "-C", "target-feature=+avx2,+fma", "-C", "force-frame-pointers=yes", "-A", "warnings"]
        lib = os.path.join(tmp, "libmd.rlib")
        subprocess.run(["rustc", *flags, "--crate-type=lib", "--crate-name=md", md_rs, "-o", lib], check=True)
        sim, tool = os.path.join(tmp, "md_sim"), os.path.join(tmp, "engine_forces")
        source = os.path.join(SCRIPTS_DIR, "engine_forces.rs")
        jobs = [subprocess.Popen(["rustc", *flags, "--extern", f"md={lib}", src, "-o", out]) for src, out in ((sim_rs, sim), (source, tool))]
        if any([job.wait() for job in jobs]):
            raise RuntimeError("rustc failed")
        for (name, style), (shape, box) in itertools.product(CASES.items(), BOXES.items()):
            work = os.path.join(tmp, f"{name}-{shape}")
            os.mkdir(work)
            state = os.path.join(work, "liquid.state")
            cmd = [sim, "--potential", name, "--cells", "10", "--density", "0.7", "--temp", "2.0", "--equil", "300", *box]
            subprocess.run([*cmd, "--steps", "0", "--threads", "1", "--dump-state", state], check=True, stdout=subprocess.DEVNULL)
            forces, energy = lammps_forces(lmp, work, state, style)
            res = subprocess.run([tool, name, state, forces], check=True, capture_output=True, text=True).stdout
            for key, value in (line.split() for line in res.splitlines()):
                if key == "energy":
                    error, limit = abs(float(value) / energy - 1.0), TOL_ENERGY
                else:
                    error, limit = float(value), TOL_F32 if "f32" in key else TOL_F64
                good = error < limit
                failed |= not good
                print(f"  {name:<10} {shape:<5} {key:<14} relative error {error:.2e} (limit {limit:.0e})  {'PASS' if good else 'FAIL'}")
    if failed:
        raise SystemExit("LAMMPS force gate failed")
    print("  LAMMPS force gate: OK")


if __name__ == "__main__":
    main()
