#!/usr/bin/env python3
"""Examine incorrect inputs of `rattle`. Each of them must give the same physics as a correct input, or an error.

Each test compares the energy with that of a correct input, or finds the code of an error. `ci_generalize_test.py` uses `check_inputs`.

Usage: `ci_cli_inputs.py RATTLE [cuda,vulkan]`.
"""

from __future__ import annotations

import json
import math
import random
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REAL = 'units = "real"\n[engine]\nbackend = "{backend}"\nthreads = 1\n[forcefield]\npotential = "lj-cut"\ncutoff = 0.9\ninclude = ["{itp}"]\n{ff}\n'
REAL += '[electrostatics]\nmethod = "pme"\n{pme}\n[system]\n{start}\ntemperature = 300.0\nseed = 42\n{system}\n[[system.components]]\nmolecule = "SOL"\ncount = 216\n'
REAL += '[integrator]\ndt = {dt}\nsteps = {steps}\n{integrator}\n[output]\nprint_every = {every}\n{output}\n'
LJ = 'units = "lj"\n[engine]\nbackend = "{backend}"\nthreads = 1\n[forcefield]\npotential = "{potential}"\ncutoff = {cutoff}\ninclude = ["{itp}"]\n{ff}\n'
LJ += '[system]\n{start}\ntemperature = 1.0\nseed = 42\n[[system.components]]\nmolecule = "A"\ncount = {count}\n[integrator]\ndt = 0.002\nsteps = {steps}\n'
ARGON = "[ atomtypes ]\nA 1.0 0.0 A 1.0 1.0\n[ moleculetype ]\nA 1\n[ atoms ]\n1 A 1 A A 1 0.0 1.0\n"


class Cases:
    """Writes the inputs, operates `rattle`, and keeps the names of the tests with a different result."""

    def __init__(self, binary: Path, folder: Path) -> None:
        self.binary, self.folder, self.failed, self.n = binary, folder, [], 0
        folder.mkdir(parents=True, exist_ok=True)
        self.spce = (ROOT / "models" / "spce.itp").read_text(encoding="utf-8")
        self.file("spce.itp", self.spce)
        self.file("lj.itp", ARGON)

    def file(self, name: str, text: str) -> str:
        (self.folder / name).write_text(text, encoding="utf-8")
        return name

    def water(self, **change: object) -> str:
        values = {"backend": "cpu-f64", "itp": "spce.itp", "ff": "", "pme": "", "start": "density = 0.997", "system": "", "dt": 0.002, "steps": 0, "integrator": "", "every": 1, "output": ""}
        return self.file("spec.toml", REAL.format(**{**values, **change}))

    def atoms(self, **change: object) -> str:
        values = {"backend": "cpu-f64", "itp": "lj.itp", "ff": "", "potential": "lj-cut", "cutoff": 2.5, "start": "density = 0.6", "count": 500, "steps": 0}
        return self.file("spec.toml", LJ.format(**{**values, **change}))

    def run(self, name: str, *options: str, command: str = "run") -> tuple[int, dict]:
        proc = subprocess.run([str(self.binary), command, name, "--json", *options], cwd=self.folder, capture_output=True, text=True, timeout=120)
        try:
            return proc.returncode, json.loads(proc.stdout, parse_constant=lambda c: f"not JSON: {c}")
        except json.JSONDecodeError:
            return proc.returncode, {"ok": False, "diagnostics": [{"code": f"no JSON: {proc.stderr.strip()[-200:]}"}]}

    def note(self, title: str, good: bool, text: str) -> None:
        self.n += 1
        if not good:
            self.failed.append(title)
        print(f"  {title:<62} {text[:90]:<30} {'PASS' if good else 'FAIL'}")

    def energy(self, title: str, spec: str, wanted: float, tol: float = 1e-9, key: str = "final_pe") -> dict:
        code, out = self.run(spec)
        value = out.get(key, out.get("diagnostics"))
        self.note(title, code == 0 and isinstance(value, (int, float)) and abs(value - wanted) <= tol * max(1.0, abs(wanted)), str(value))
        return out

    def error(self, title: str, spec: str, wanted: str, *options: str, check: bool = True) -> None:
        """`rattle check` must also find the error, if `check` is `True`."""
        code, out = self.run(spec, *options)
        codes = [d["code"] for d in out.get("diagnostics", [])]
        good = code == 1 and wanted in codes
        if good and check and not options:
            code, out = self.run(spec, command="check")
            good = code == 1 and wanted in [d["code"] for d in out.get("diagnostics", [])]
            codes = codes if good else ["not found by `rattle check`"]
        self.note(title, good, ", ".join(codes) or "no error")


def topologies(c: Cases) -> None:
    pe = c.run(c.water())[1]["final_pe"]
    line = next(x for x in c.spce.splitlines() if x.startswith("OW"))
    for name, text in {
        "[ cmap ]": "1 2 3 1 1 1",
        "[ virtual_sites4 ]": "4 1 2 3 1 2 0.5 0.5 0.1",
    }.items():
        c.file("more.itp", f"{c.spce}\n{name}\n{text}\n")
        c.error(f"a molecule with {name}", c.water(itp="more.itp"), "unsupported_interaction")
    c.file("more.itp", c.spce.replace("[ settles ]", "[ setles ]"))
    c.error("a section with a typing error", c.water(itp="more.itp"), "itp_parse_error")
    c.file("more.itp", c.spce.replace(line, f"{line}\n#ifdef WRONG\nOW 15.9994 0.0 A 0.40 2.0\n#else\n#define MASS 1\n#endif\n#ifndef MASS\n#error\n#endif"))
    c.energy("#ifdef, #else and #define", c.water(itp="more.itp"), pe)
    c.file("more.itp", f"#ifdef A\n{c.spce}")
    c.error("#ifdef without #endif", c.water(itp="more.itp"), "itp_parse_error")
    c.file("self.itp", '#include "self.itp"\n')
    c.error("a file that includes itself", c.water(itp="self.itp"), "itp_parse_error")
    zero = re.sub(r"(?m)^(OW\s+)15\.9994", r"\g<1>0.000", re.sub(r"(?m)^(HW\s+)1\.0080?", r"\g<1>0.000", c.spce))
    c.file("more.itp", zero)
    assert zero != c.spce
    out = c.energy("masses only in [ atoms ]", c.water(itp="more.itp"), pe)
    c.note("  the degrees of freedom", out.get("n_dof") == 6 * 216 - 3, str(out.get("n_dof")))
    flexible = (ROOT / "models" / "spcfw.itp").read_text(encoding="utf-8")
    first = re.search(r"\[ angles \]\s*(?:;[^\n]*\n)*\s*(\d+\s+\d+\s+\d+)\s+1\s", flexible)
    c.file("more.itp", flexible.replace(first[0], first[0][:-2] + "5 "))
    c.error("an angle with a different function type", c.water(itp="more.itp"), "itp_parse_error")
    c.file("more.itp", flexible.replace(first[1], first[1][:-1] + "9"))
    c.error("an angle with an atom that does not exist", c.water(itp="more.itp"), "itp_parse_error")
    c.file("more.itp", c.spce + "\n[ moleculetype ]\nSOL 1\n[ atoms ]\n1 OW 1 SOL OW 1 0.0\n")
    c.error("a molecule with two definitions", c.water(itp="more.itp"), "itp_parse_error")
    # `comb-rule` of the file. With the value 1, the file contains C6 and C12.
    two = "[ atomtypes ]\nA 1.0 0.0 A {} {}\nB 1.0 0.0 A {} {}\n[ moleculetype ]\nA 1\n[ atoms ]\n1 A 1 A A 1 0.0 1.0\n2 B 1 A B 1 0.0 1.0\n[ bonds ]\n1 2 1 1.0 0.0\n"
    sigma = (1.0, 1.0, 1.44, 0.64)
    c6 = [x for s, e in ((1.0, 1.0), (1.44, 0.64)) for x in (4 * e * s**6, 4 * e * s**12)]
    c.file("rule2.itp", "[ defaults ]\n1 2 no 1.0 1.0\n" + two.format(*sigma))
    c.file("rule3.itp", "[ defaults ]\n1 3 no 1.0 1.0\n" + two.format(*sigma))
    c.file("rule1.itp", "[ defaults ]\n1 1 no 1.0 1.0\n" + two.format(*c6))
    c.file("none.itp", two.format(*sigma))
    at = {"start": "density = 0.2", "count": 300}
    berthelot = c.run(c.atoms(itp="none.itp", **at))[1]["final_pe"]
    geometric = c.run(c.atoms(itp="none.itp", ff='combining = "geometric"', **at))[1]["final_pe"]
    c.note("  the two combination rules are different", abs(berthelot - geometric) > 1.0, f"{berthelot} {geometric}")
    c.energy("[ defaults ] with comb-rule 2", c.atoms(itp="rule2.itp", **at), berthelot)
    c.energy("[ defaults ] with comb-rule 3", c.atoms(itp="rule3.itp", **at), geometric)
    c.energy("[ defaults ] with comb-rule 1 (C6 and C12)", c.atoms(itp="rule1.itp", **at), geometric, 1e-8)
    c.error("two different combination rules", c.atoms(itp="rule3.itp", ff='combining = "lorentz-berthelot"', **at), "combining_rule_conflict")


def structures(c: Cases) -> None:
    code, out = c.run(c.water(output='write_final = "w.gro"'))
    assert code == 0, out
    pe = out["final_pe"]
    c.energy("enlarge_box keeps the molecules", c.water(system="enlarge_box = [0.0, 0.0, 4.0]"), 3.0 * 216, 0.05, "n_atoms")
    wide = c.run(c.water(system="enlarge_box = [0.0, 0.0, 4.0]"))[1]
    c.note("  the energy in the large box", abs(wide["final_pe"]) < 3.0 * abs(pe) + 1000.0, str(wide["final_pe"]))
    gro = (c.folder / "w.gro").read_text(encoding="utf-8").splitlines()
    start = 'structure = "{}"'.format
    rounded = c.run(c.water(start=start("w.gro")))[1]["final_pe"]
    c.note("a .gro file with 3 decimals", abs(rounded - pe) < 50.0, str(rounded))
    n, atoms, side = int(gro[1]), gro[2:-1], float(gro[-1].split()[0])
    swapped = [atoms[i + k] for i in range(0, n, 3) for k in (1, 0, 2)]
    c.file("hoh.gro", "\n".join([*gro[:2], *swapped, gro[-1]]) + "\n")
    c.error("atoms in the sequence H O H", c.water(start=start("hoh.gro")), "atom_sequence_mismatch")
    pos = [[float(a[k : k + 8]) for k in (20, 28, 36)] for a in atoms]
    high = [f"{a[:20]}" + "".join(f"{x:11.6f}" for x in p) for a, p in zip(atoms, pos)]
    c.file("high.gro", "\n".join([*gro[:2], *high, gro[-1]]) + "\n")
    c.energy("a .gro file with 6 decimals", c.water(start=start("high.gro")), rounded, 1e-9)
    bad = atoms[0][:20] + "     nan" + atoms[0][28:]
    c.file("nan.gro", "\n".join([*gro[:2], bad, *atoms[1:], gro[-1]]) + "\n")
    c.error("a coordinate that is not a number", c.water(start=start("nan.gro")), "structure_parse_error")
    a = 10.0 * side
    names = [x[10:15].strip()[0] for x in atoms]
    rows = lambda more: "".join(f"{e} " + " ".join(f"{10 * x:.5f}" for x in p) + f"{more}\n" for e, p in zip(names, pos))
    xyz = '{}\nLattice="{} 0 0 {} {} 0 0 0 {}" Properties=species:S:1:pos:R:3{}\n{}'.format
    c.file("f.extxyz", xyz(n, a, 0, a, a, ":forces:R:3", rows(" 30.0 -20.0 10.0")))
    out = c.energy("extended XYZ with forces", c.water(start=start("f.extxyz")), rounded, 1e-6)
    c.note("  the forces are not velocities", abs(out.get("mean_temperature", 0.0) - 300.0) < 15.0, str(out.get("mean_temperature")))
    c.file("t.extxyz", xyz(n, a, 1.5, a, a, "", rows("")))
    c.error("extended XYZ with a triclinic box", c.water(start=start("t.extxyz")), "structure_parse_error")
    c.file("m.xyz", f"{n}\nwater\n{rows(' 1 2 3')}")
    c.error("XYZ with columns that have no names", c.water(start=start("m.xyz") + f"\nbox = [{side}, {side}, {side}]"), "structure_parse_error")
    pdb = "".join("ATOM  {:5d} {:<4} SOL A{:4d}    {:8.3f}{:8.3f}{:8.3f}  1.00  0.00\n".format(i + 1, x[10:15].strip(), i // 3 + 1, *(10 * q for q in p)) for i, (x, p) in enumerate(zip(atoms, pos)))
    # A PDB file contains the box with a lower precision. Thus the energy must agree with that of the same box in `box.gro`.
    c.file("box.gro", "\n".join([*gro[:-1], " ".join([f"{float(f'{a:.3f}') / 10:.5f}"] * 3)]) + "\n")
    boxed = c.run(c.water(start=start("box.gro")))[1]["final_pe"]
    for title, angle in (("a PDB file", 90.0), ("a PDB file with a triclinic box", 60.0)):
        c.file("w.pdb", f"CRYST1{a:9.3f}{a:9.3f}{a:9.3f}{angle:7.2f}{angle:7.2f}{90.0:7.2f} P 1           1\n{pdb}END\n")
        if angle == 90.0:
            c.energy(title, c.water(start=start("w.pdb")), boxed, 1e-9)
        else:
            c.error(title, c.water(start=start("w.pdb")), "structure_parse_error")
    for name in ("w.pdb", "w.state", "w.extxyz"):
        subprocess.run([str(c.binary), "convert", "w.gro", name], cwd=c.folder, check=True, capture_output=True)
        c.energy(f"`rattle convert` to {name}", c.water(start=start(name)), boxed if name == "w.pdb" else rounded, 1e-6)
    near = [*atoms[:3], *(x[:20] + "".join(f"{float(x[k : k + 8]) + 0.03:8.3f}" for k in (20, 28, 36)) for x in atoms[:3]), *atoms[6:]]
    c.file("near.gro", "\n".join([*gro[:2], *near, gro[-1]]) + "\n")
    c.error("two molecules at almost the same place", c.water(start=start("near.gro")), "overlapping_atoms")
    c.error("density together with a structure", c.water(start=start("w.gro") + "\ndensity = 1.0"), "unexpected_density")
    slab = c.run(c.atoms(start="box = [6.0, 6.0, 60.0]", count=1296))[1]
    c.note("atoms in a long box", isinstance(slab.get("final_pe"), float) and slab["final_pe"] < 0.0, str(slab.get("final_pe")))


# A chain of four atoms. In most tests, its lines have no parameters.
BUTANE = """[ defaults ]
1 2 yes 0.5 0.8333
[ atomtypes ]
ta CA 6 15.0 0.0 A 0.375 0.8
tb CB 6 14.0 0.0 A 0.39 0.4
tc CC 6 14.0 0.0 A 0.35 0.3
[ bondtypes ]
CB CA 1 0.153 200000.0
CB CB 1 0.153 220000.0
CC CB 1 0.152 210000.0
{types}[ angletypes ]
CB CB CA 1 112.0 500.0
CB CB CC 1 113.0 480.0
[ moleculetype ]
SOL 3
[ atoms ]
1 ta 1 SOL C1 1 0.1 15.0
2 tb 1 SOL C2 2 -0.1 14.0
3 tb 1 SOL C3 3 0.1 14.0
4 tc 1 SOL C4 4 -0.1 15.0
[ bonds ]
1 2 1{bond}
2 3 1
3 4 1
[ angles ]
1 2 3 1
2 3 4 1
[ dihedrals ]
{dihedrals}"""


def parameter_tables(c: Cases) -> None:
    """Parameters from `[ bondtypes ]`, `[ angletypes ]` and `[ dihedraltypes ]`. GROMACS gives the same results for all these inputs."""

    def chain(dihedrals: str, table: str = "", types: str = "", bond: str = "") -> str:
        c.file("chain.itp", BUTANE.format(types=types + ("[ dihedraltypes ]\n" + table if table else ""), dihedrals=dihedrals, bond=bond))
        return c.water(itp="chain.itp", start="box = [5.0, 5.0, 5.0]", integrator="equil_steps = 20", dt=0.0005)

    for title, kind, table, values in (
        ("type 1", 1, "CA CB CB CC 1 0.0 5.0 3", ["0.0 5.0 3"]),
        ("the opposite sequence", 1, "CC CB CB CA 1 0.0 5.0 3", ["0.0 5.0 3"]),
        ("type 9 with two lines", 9, "CA CB CB CC 9 0.0 5.0 3\nCA CB CB CC 9 180.0 3.0 2", ["0.0 5.0 3", "180.0 3.0 2"]),
        ("the entry with the smallest number of X", 9, "X CB CB X 9 0.0 7.0 3\nCA CB CB X 9 0.0 5.0 1\nX CB CB CC 9 0.0 2.0 2", ["0.0 5.0 1"]),
        ("two names with type 1", 1, "CB CB 1 0.0 5.0 3", ["0.0 5.0 3"]),
        ("two names with type 2", 2, "CA CC 2 170.0 20.0", ["170.0 20.0"]),
        ("type 3", 3, "X CB CB X 3 1.0 2.0 3.0 1.0 0.5 0.2", ["1.0 2.0 3.0 1.0 0.5 0.2"]),
        ("type 4 and not type 9", 4, "CA CB CB CC 9 0.0 5.0 3\nX CB CB X 4 180.0 5.0 2", ["180.0 5.0 2"]),
        ("type 5", 5, "CA CB CB CC 5 1.0 2.0 3.0 1.0", ["1.0 2.0 3.0 1.0"]),
    ):
        wanted = c.run(chain("".join(f"1 2 3 4 {kind} {v}\n" for v in values)))[1].get("final_pe", 0.0)
        c.energy(f"[ dihedraltypes ]: {title}", chain(f"1 2 3 4 {kind}\n", table + "\n"), wanted, 1e-12)
    for title, kind, table in (
        ("no entry", 9, "CA CB CB CA 9 0.0 5.0 3"),
        ("X with type 5", 5, "X CB CB X 5 1.0 2.0 3.0 1.0"),
        ("two lines with type 1", 1, "CA CB CB CC 1 0.0 5.0 3\nCA CB CB CC 1 180.0 3.0 2"),
        ("lines that do not follow each other", 9, "CA CB CB CC 9 0.0 5.0 3\nX CB CB X 9 0.0 1.0 1\nCC CB CB CA 9 180.0 3.0 2"),
    ):
        c.error(f"[ dihedraltypes ]: {title}", chain(f"1 2 3 4 {kind}\n", table + "\n"), "itp_parse_error")
    one = "1 2 3 4 1 0.0 5.0 3\n"
    wanted = c.run(chain(one))[1].get("final_pe", 0.0)
    c.energy("a bond with its parameters on the line", chain(one, bond=" 0.153 200000.0"), wanted, 1e-12)
    c.energy("[ bondtypes ] with the same entry two times", chain(one, types="CA CB 1 0.153 200000.0\n"), wanted, 1e-12)
    c.error("[ bondtypes ] with two different entries", chain(one, types="CA CB 1 0.154 200000.0\n"), "itp_parse_error")
    # An angle with function type 5 is an angle with function type 1 and one more force, which makes no exclusions.
    ends = lambda text: text.replace("CB CB CA 1 112.0 500.0", "CB CB CA 5 112.0 500.0 0.25 9000.0").replace("1 2 3 1\n", "1 2 3 5\n")  # noqa: E731
    five = c.run(c.water(itp=c.file("five.itp", ends(BUTANE.format(types="", dihedrals=one, bond=""))), start="box = [5.0, 5.0, 5.0]", integrator="equil_steps = 20", dt=0.0005))[1].get("final_pe", 0.0)
    c.note("an angle with function type 5 changes the energy", abs(five - wanted) > 1.0, f"{five} {wanted}")
    text = BUTANE.format(types="", dihedrals=one, bond="").replace("1 2 3 1\n", "1 2 3 5 112.0 500.0 0.25 9000.0\n")
    c.energy("  the same with the parameters on the line", c.water(itp=c.file("line.itp", text), start="box = [5.0, 5.0, 5.0]", integrator="equil_steps = 20", dt=0.0005), five, 1e-12)
    c.file("line.itp", text.replace(" 0.25 9000.0", " 0.25"))
    c.error("an angle with function type 5 and three parameters", c.water(itp="line.itp", start="box = [5.0, 5.0, 5.0]"), "itp_parse_error")
    c.file("line.itp", ends(BUTANE.format(types="", dihedrals=one, bond="")).replace(" 0.25 9000.0", " 0.25"))
    c.error("  the same in [ angletypes ]", c.water(itp="line.itp", start="box = [5.0, 5.0, 5.0]"), "itp_parse_error")
    c.file("chain.itp", BUTANE.format(types="", dihedrals=one, bond="").replace("CB CB CC 1 113.0 480.0\n", ""))
    c.error("an angle without an entry in [ angletypes ]", c.water(itp="chain.itp", start="box = [5.0, 5.0, 5.0]"), "itp_parse_error")
    c.file("chain.itp", BUTANE.format(types="CA CC 1 0.153 200000.0\n", dihedrals=one, bond="\n1 4 1"))
    c.error("a ring without a structure file", c.water(itp="chain.itp", start="box = [5.0, 5.0, 5.0]"), "no_start_shape")


def constraints(c: Cases) -> None:
    """Bonds with a constant length. All engines must give the same path as the simple one, and rigid water the same path as SETTLE."""
    # The start has velocities that agree with the rigid molecules.
    assert c.run(c.water(steps=50, every=50, output='write_final = "rigid.state"'))[1].get("ok")
    start = 'structure = "rigid.state"'
    wanted = c.run(c.water(start=start, steps=20, every=20))[1]
    text = re.sub(r"(?s)\[ settles \].*?\n\n", "[ constraints ]\n1 2 1 0.1\n1 3 1 0.1\n2 3 1 0.1633\n\n", c.spce)
    assert "settles" not in text
    c.file("three.itp", text)
    for backend, tol in (("nlist", 1e-7), ("cpu-f64", 1e-7), ("cpu-f32", 3e-5)):
        out = c.energy(f"water with three constraints, {backend}", c.water(itp="three.itp", start=start, steps=20, every=20, backend=backend), wanted["final_pe"], tol)
        for key in ("n_dof", "final_virial", "final_temperature"):
            c.note(f"  the same {key} as with SETTLE", abs(out.get(key, 0.0) - wanted[key]) <= 10.0 * tol * abs(wanted[key]), str(out.get(key)))

    def chain(types: str = "", bonds: str = "1 2 1\n2 3 1\n3 4 1", more: str = "", ff: str = "", **change: object) -> str:
        text = BUTANE.format(types=types, dihedrals="1 2 3 4 1 0.0 5.0 3\n", bond="").replace("1 2 1\n2 3 1\n3 4 1", bonds)
        c.file("chain.itp", text + more)
        return c.water(itp="chain.itp", start="box = [5.0, 5.0, 5.0]", integrator="equil_steps = 20", ff=ff, **{"dt": 0.002, "steps": 20, "every": 20, **change})

    lines = "[ constraints ]\n1 2 1 0.153\n2 3 1 0.153\n3 4 1 0.152\n"
    wanted = c.run(chain(bonds="", more=lines))[1]
    c.note("[ constraints ] removes degrees of freedom", wanted.get("n_dof") == 3 * 864 - 3 - 3 * 216, str(wanted.get("n_dof", wanted)))
    wanted = wanted.get("final_pe", 0.0)
    c.energy('constraints = "all-bonds"', chain(ff='constraints = "all-bonds"'), wanted, 1e-12)
    c.energy("lengths from [ constrainttypes ]", chain("[ constrainttypes ]\nCB CA 1 0.153\nCB CB 1 0.153\nCB CC 1 0.152\n", "", "[ constraints ]\n1 2 1\n2 3 1\n3 4 1\n"), wanted, 1e-12)
    # Function type 2 makes no exclusions. Here the lines of `[ exclusions ]` contain all of them.
    c.energy("function type 2 with [ exclusions ]", chain(bonds="", more=lines.replace(" 1 0.15", " 2 0.15") + "[ exclusions ]\n1 2 3 4\n2 3 4\n3 4\n"), wanted, 1e-12)
    c.error("a different function type in [ constraints ]", chain(bonds="", more=lines.replace(" 1 0.152", " 3 0.152")), "itp_parse_error")
    c.error("a constraint without a length", chain(bonds="", more="[ constraints ]\n1 2 1\n2 3 1\n3 4 1\n"), "itp_parse_error")
    c.energy("the same constraint two times", chain(bonds="", more=lines + "2 1 1 0.153\n"), wanted, 1e-12)
    c.energy("the same pair in [ bonds ] and [ constraints ]", chain(bonds="1 2 1 0.153 1000.0", more=lines, ff='constraints = "all-bonds"'), wanted, 1e-12)
    c.error("two different lengths of one constraint", chain(bonds="", more=lines + "2 1 1 0.154\n"), "invalid_constraint")
    # Three atoms on one line: the lengths of two bonds also give the distance between the ends.
    places = [(0.9 * (m % 6) + 0.15 * k, 0.9 * (m // 6 % 6), 0.9 * (m // 36)) for m in range(216) for k in range(3)]
    rows = [f"{i // 3 + 1:5d}SOL  {'ABC'[i % 3]:>5s}{i + 1:5d}" + "".join(f"{x:8.3f}" for x in r) for i, r in enumerate(places)]
    c.file("line.gro", "\n".join(["line", "648", *rows, "5.4 5.4 5.4"]) + "\n")
    atoms = "[ atomtypes ]\nCB 6 14.0 0.0 A 0.3 0.4\n[ moleculetype ]\nSOL 3\n[ atoms ]\n" + "".join(f"{k} CB 1 SOL {'ABC'[k - 1]} {k} 0.0 14.0\n" for k in (1, 2, 3))
    for title, more, code in (("two constraints", "", ""), ("a constraint that the others make unnecessary", "1 3 1 0.3\n", "invalid_constraint")):
        c.file("line.itp", f"{atoms}[ constraints ]\n1 2 1 0.15\n2 3 1 0.15\n{more}")
        spec = c.water(itp="line.itp", start='structure = "line.gro"')
        if code:
            c.error(title, spec, code)
        else:
            c.note(title, c.run(spec)[1].get("n_dof") == 3 * 648 - 3 - 2 * 216, "atoms on one line")
    for name, mass, constant in (("HC1", 1.008, True), ("hc", 1.008, True), ("1HB", 4.0, True), ("HG", 200.6, False), ("CH", 13.0, False)):
        spec = chain(ff='constraints = "h-bonds"', steps=0)
        text = (c.folder / "chain.itp").read_text(encoding="utf-8").replace("1 ta 1 SOL C1 1 0.1 15.0", f"1 ta 1 SOL {name} 1 0.1 {mass}")
        c.file("chain.itp", text)
        free = 3 * 864 - 3 - 216 * constant
        out = c.run(spec)[1]
        c.note(f"h-bonds and an atom with the name {name} and the mass {mass}", out.get("n_dof") == free, str(out.get("n_dof", out)))
    c.error("a different value of constraints", chain(ff='constraints = "h-angles"'), "invalid_enum")
    c.file("more.itp", f"{c.spce}\n[ constraints ]\n1 2 1 0.1\n")
    c.error("a constraint in rigid water", c.water(itp="more.itp"), "invalid_constraint")
    # The positions in a `.gro` file are not fully accurate. `rattle` must correct the lengths before the start.
    assert c.run(chain(bonds="", more=lines, output='write_final = "c.gro"'))[1].get("ok")
    spec = chain(bonds="", more=lines, steps=0, every=1, output='write_final = "c.state"')
    text = (c.folder / spec).read_text(encoding="utf-8").replace("box = [5.0, 5.0, 5.0]", 'structure = "c.gro"').replace("equil_steps = 20", "")
    code, out = c.run(c.file("spec.toml", text))
    r = [[float(x) for x in line.split()[:3]] for line in (c.folder / "c.state").read_text(encoding="utf-8").splitlines()[1:]]
    way = lambda a, b: math.sqrt(sum((x - y - 5.0 * round((x - y) / 5.0)) ** 2 for x, y in zip(r[a], r[b])))  # noqa: E731
    worst = max(abs(way(k, k + 1) - d) for m in range(0, 864, 4) for k, d in ((m, 0.153), (m + 1, 0.153), (m + 2, 0.152)))
    c.note("the start of a file with three decimals", code == 0 and worst < 1e-10, f"{worst:.1e}")
    # The constraints move the atoms at the start. The virtual sites must follow them.
    model = (ROOT / "models" / "tip4p2005.itp").read_text(encoding="utf-8")
    c.file("four.itp", re.sub(r"(?s)\[ settles \].*?\n\n", "[ constraints ]\n1 2 1 0.09572\n1 3 1 0.09572\n2 3 1 0.15139\n\n", model))
    assert c.run(c.water(itp="four.itp", output='write_final = "f.gro"'))[1].get("ok")
    code, out = c.run(c.water(itp="four.itp", start='structure = "f.gro"', output='write_final = "f.state"'))
    side = out.get("box", [1.0])[0]
    r = [[float(x) for x in line.split()[:3]] for line in (c.folder / "f.state").read_text(encoding="utf-8").splitlines()[1:]]
    near = lambda x: x - side * round(x / side)  # noqa: E731
    worst = max(abs(near(r[m + 3][k] - r[m][k]) - 0.131937672974871 * (near(r[m + 1][k] - r[m][k]) + near(r[m + 2][k] - r[m][k]))) for m in range(0, 864, 4) for k in range(3))
    c.note("the virtual sites after the constraints of the start", code == 0 and worst < 1e-10, f"{worst:.1e}")
    two = model.replace("-1.1128     0.0000", "-0.8128     0.0000\n5     MW    1      SOL      MX    1    -0.3000     0.0000")
    two = two.replace("[ exclusions ]", "5       4 2 3    1      0.1   0.1\n\n[ exclusions ]\n5 1 2 3 4")
    assert two.count("MX") == 1 and "5       4 2 3" in two
    plane = "4       1 2 3    1      0.131937672974871   0.131937672974871"
    assert plane in model
    for title, line, more in (("without c", "4 1 2 3 4 0.13 0.13", ""), ("with a constant distance", "4 1 2 3 2 0.13 0.13", ""), ("with two atoms and a constant distance", "", "[ virtual_sites2 ]\n4 1 2 2 0.03\n")):
        text = model.replace(plane, line) if line else model.replace("[ virtual_sites3 ]", "").replace(plane, more)
        c.error(f"a virtual site {title}", c.water(itp=c.file("site.itp", text)), "itp_parse_error")
    # GROMACS makes no exclusions for a virtual site. Without them, its charge has very large forces with the atoms of the molecule.
    c.error("a virtual site without exclusions", c.water(itp=c.file("site.itp", re.sub(r"(?s)\[ exclusions \].*", "", model))), "virtual_site_without_exclusion")
    wanted = c.run(c.water(itp=c.file("site.itp", model)))[1].get("final_pe", 0.0)
    c.energy("the same site out of the plane with c = 0", c.water(itp=c.file("site.itp", model.replace(plane, plane.replace("    1      ", "    4      ") + " 0.0"))), wanted, 1e-12)
    c.error("a virtual site of a virtual site", c.water(itp=c.file("five.itp", two)), "virtual_site_of_a_virtual_site")


def long_chain(order: list[int]) -> str:
    """A chain of atoms. Atom `order[k]` of the chain has the number `k + 1`."""
    n, number = len(order), {a: k + 1 for k, a in enumerate(order)}
    joined = lambda m: [" ".join(str(number[a + d]) for d in range(m)) for a in range(n + 1 - m)]  # noqa: E731
    parts = {
        "moleculetype": ["SOL 3"],
        "atoms": [f"{k + 1} CB 1 SOL C{k + 1} {k + 1} 0.0 14.0" for k in range(n)],
        "bonds": [f"{line} 1 0.153 200000.0" for line in joined(2)],
        "angles": [f"{line} 1 112.0 500.0" for line in joined(3)],
    }
    return "[ atomtypes ]\nCB 6 14.0 0.0 A 0.39 0.4\n" + "".join(f"[ {name} ]\n" + "\n".join(lines) + "\n" for name, lines in parts.items())


def accurate_ewald(c: Cases) -> None:
    """A very small `rtol`. The polynomials of the energy steps are then not sufficiently accurate, and `cpu-f64` must use the full function."""
    for rtol in ("1e-9", "1e-11"):
        pme = f"rtol = {rtol}\nfourier_spacing = 0.06"
        wanted = c.run(c.water(pme=pme, backend="nlist", steps=5, every=5))[1]
        out = c.energy(f"cpu-f64 with rtol = {rtol}", c.water(pme=pme, steps=5, every=5), wanted.get("final_pe", 0.0), 1e-10)
        c.note("  the same virial", abs(out.get("final_virial", 0.0) / wanted.get("final_virial", 1.0) - 1.0) < 1e-9, str(out.get("final_virial")))


def barostat(c: Cases) -> None:
    """The Monte Carlo barostat. The physics is in `ci_thermodynamics.py`."""
    bath = '[integrator.thermostat]\ntype = "csvr"\n'
    wall = '[integrator.barostat]\ntype = "monte-carlo"\npressure = {}\nevery = {}\n{}'.format
    usual = {"steps": 60, "every": 20, "backend": "nlist", "integrator": "equil_steps = 40\n" + bath + wall(500.0, 5, "")}
    want = c.run(c.water(**usual))[1]
    c.note("water with a barostat", want.get("volume_accepted", 0.0) > 0.0 and want["max_rel_energy_drift"] < 0.01, str(want.get("box", want)))
    for backend, tol in (("cpu-f64", 1e-7), ("cpu-f32", 1e-3)):
        out = c.energy(f"  the same path with {backend}", c.water(**{**usual, "backend": backend}), want["final_pe"], tol)
        c.note("  and the same box", abs(out.get("box", [0.0])[0] / want["box"][0] - 1.0) < tol, str(out.get("box")))
    out = c.run(c.water(**{**usual, "integrator": bath + wall(500.0, 5, 'scaling = "z"\n'), "output": 'write_final = "npt.state"'}))[1]
    x, y, z = out.get("box", [0.0, 1.0, 1.0])
    side = c.run(c.water())[1]["box"][0]
    c.note('scaling = "z" changes only one side', x == y == side and abs(z - side) > 1e-5, str(out.get("box", out)))
    # The PME grid can be different for the new box.
    again = c.run(c.water(start='structure = "npt.state"'))[1]
    c.note("  a start from the last state has the same box and energy", again.get("box") == out.get("box") and abs(again["final_pe"] - out["final_pe"]) < 3e-4 * abs(out["final_pe"]), str(again.get("box")))
    # The numbers of the atoms have no effect on the physics. These straight chains are longer than the box. Thus two atoms with adjacent numbers can
    # be farther apart than one half of the box.
    n, results = 24, []
    other = [*range(0, n, 2), *range(1, n, 2)]
    four = lambda spec: c.file(spec, (c.folder / spec).read_text(encoding="utf-8").replace("count = 216", "count = 4"))  # noqa: E731
    c.file("usual.itp", long_chain(list(range(n))))
    c.file("other.itp", long_chain(other))
    places = [(0.123 * k, 0.031 * k, 0.6 * m + 0.086 * (k % 2)) for m in range(4) for k in range(n)]
    rows = [f"{i // n + 1:5d}SOL  {'C':>5s}{i + 1:5d}" + "".join(f"{x % 2.4:8.3f}" for x in r) for i, r in enumerate(places)]
    c.file("chains.gro", "\n".join(["chains", str(4 * n), *rows, "2.4 2.4 2.4"]) + "\n")
    assert c.run(four(c.water(itp="usual.itp", start='structure = "chains.gro"', steps=10, every=10, integrator=bath, output='write_final = "usual.state"')))[1].get("ok")
    first, *lines = (c.folder / "usual.state").read_text(encoding="utf-8").splitlines()
    c.file("other.state", "\n".join([first, *(lines[m * n + k] for m in range(4) for k in other)]) + "\n")
    for name in ("usual", "other"):
        results.append(c.run(four(c.water(itp=f"{name}.itp", start=f'structure = "{name}.state"', steps=60, every=20, integrator=bath + wall(200.0, 2, ""))))[1])
    one, two = results
    good = one.get("volume_accepted", 0.0) > 0.2 and abs(one["final_pe"] - two.get("final_pe", 0.0)) < 1e-6 * abs(one["final_pe"]) and abs(one["box"][0] - two["box"][0]) < 1e-9
    c.note("chains that are longer than the box, with other numbers of the atoms", good, str([(r.get("volume_accepted"), r.get("final_pe", r), r.get("box")) for r in results]))
    # The thermostat of the simulation has no effect on the equilibration, which has the temperature of the start.
    hot = [c.run(c.water(steps=0, integrator="equil_steps = 200\n" + bath + t + wall(500.0, 5, "")))[1] for t in ("", "temperature = 900.0\n")]
    c.note("the barostat uses the temperature of the equilibration", hot[0].get("box") == hot[1].get("box") and hot[0]["box"][0] != side, str([h.get("box", h) for h in hot]))
    # Hot water becomes a gas. In a box that becomes much larger, PME must have a grid with more lines. Only the equilibration can make a different grid.
    hot = lambda spec: c.file(spec, (c.folder / spec).read_text(encoding="utf-8").replace("temperature = 300.0", "temperature = 3000.0"))  # noqa: E731
    gas = {"dt": 0.0005, "backend": "cpu-f64", "output": 'write_final = "gas.state"'}
    out = c.run(hot(c.water(**gas, integrator="equil_steps = 400\n" + bath + wall(1.0, 2, ""))))[1]
    again = c.run(c.water(start='structure = "gas.state"'))[1].get("final_pe", 0.0)
    c.note("the PME grid of a box that becomes larger", out.get("box", [0.0])[0] > 1.3 * side and abs(again - out["final_pe"]) < 1e-6 * abs(again), f"{out.get('box', out)} {out.get('final_pe')} {again}")
    code, out = c.run(hot(c.water(**gas, steps=1500, every=1500, integrator=bath + wall(1.0, 2, ""))))
    c.note("a box that becomes too large for the PME grid", code != 0 and "PME grid" in str(out), str(out.get("diagnostics", out.get("box"))))
    c.error("a barostat without a thermostat", c.water(integrator=wall(1.0, 25, "")), "barostat_without_thermostat")
    c.error("a barostat with a different type", c.water(integrator=bath + wall(1.0, 25, "").replace("monte-carlo", "berendsen")), "invalid_enum")
    c.error("a barostat with a different scaling", c.water(integrator=bath + wall(1.0, 25, 'scaling = "x"\n')), "invalid_enum")
    c.error("a barostat without a pressure", c.water(integrator=bath + wall(1.0, 25, "").replace("pressure = 1.0\n", "")), "missing_field")
    c.error("a barostat that does not agree with pme_every", c.water(pme="pme_every = 2", integrator=bath + wall(1.0, 25, "")), "invalid_range")
    c.error("a barostat with an analysis", c.water(integrator=bath + wall(1.0, 25, ""), output='[analysis]\nsample_every = 10\nout = "a.json"'), "barostat_with_analysis")


def monte_carlo(c: Cases) -> None:
    """The Monte Carlo moves of `mc_sweeps` give good start positions, and keep the molecules and the kinetic energy."""
    pe = c.run(c.water())[1]["final_pe"]
    c.energy("water without Monte Carlo moves", c.water(system="mc_sweeps = 0"), pe)
    better = c.run(c.water(system="mc_sweeps = 30"))[1]
    c.note("  30 moves of each molecule decrease the energy", better.get("final_pe", pe) < pe - 15.0 * 216, f"{pe} {better.get('final_pe')}")
    c.energy("  the same seed gives the same positions", c.water(system="mc_sweeps = 30"), better.get("final_pe", 0.0), 1e-15)
    c.error("a negative number of moves", c.water(system="mc_sweeps = -1"), "invalid_type")
    # Without the option, the positions of a structure file stay the same.
    near = 'structure = "near.gro"'
    out = c.run(c.water(start=near, system="mc_sweeps = 1"))[1]
    moves = out.get("mc_start", {})
    c.note("two molecules at almost the same place, with the option", moves.get("overlaps") == 1 and moves.get("overlaps_after") == 0, str(moves or out))
    # Each rod is longer than the distance between two positions on the lattice.
    rod = ["[ atomtypes ]", "B 1.0 0.0 A 1.0 1.0", "[ moleculetype ]", "A 7", "[ atoms ]", *(f"{k} B 1 A B{k} {k} 0.0 1.0" for k in range(1, 8))]
    rod += ["[ bonds ]", *(f"{k} {k + 1} 1 0.9 2000.0" for k in range(1, 7)), "[ angles ]", *(f"{k} {k + 1} {k + 2} 1 180.0 100.0" for k in range(1, 6))]
    c.file("rod.itp", "\n".join(rod) + "\n")
    c.error("long molecules that overlap", c.atoms(itp="rod.itp", count=100, start="density = 0.5\nmc_sweeps = 0"), "overlapping_atoms")
    out = c.run(c.atoms(itp="rod.itp", count=100, start="density = 0.5", steps=200))[1]
    c.note("  the program removes the overlaps", bool(out.get("ok")) and out["mc_start"]["overlaps"] > 5 and out["mean_temperature"] < 2.0, f"temperature {out.get('mean_temperature')}")
    # Water with velocities. Each molecule gets a new direction, and its velocities must agree with it.
    assert c.run(c.water(steps=100, every=100, output='write_final = "moving.state"'))[1].get("ok")
    moving = 'structure = "moving.state"'
    old, new = (c.run(c.water(start=moving, system=f"mc_sweeps = {k}"))[1] for k in (0, 5))
    kinetic = [x["e0"] - x["final_pe"] for x in (old, new)]
    c.note("the moves keep the kinetic energy", abs(kinetic[0] - kinetic[1]) < 1e-9 * kinetic[0] and new["final_pe"] != old["final_pe"], str(kinetic))
    old, new = (c.run(c.water(start=moving, system=f"mc_sweeps = {k}", dt=0.0005, steps=40))[1]["max_rel_energy_drift"] for k in (0, 5))
    c.note("  the constraints agree with the new velocities", new < 5.0 * old + 1e-5, f"{old} {new}")


def engines(c: Cases) -> None:
    c.file("zero.itp", ARGON.replace("A 1.0 0.0 A 1.0 1.0", "A 1.0 0.0 A 1.0 0.0"))
    for backend in ("cpu-f32", "cpu-f64", "nlist"):
        out = c.energy(f"epsilon = 0 with {backend}", c.atoms(itp="zero.itp", backend=backend, steps=20), 0.0, 1e-12)
        c.note("  the atoms have no forces", out.get("max_rel_energy_drift", 1.0) < 1e-6, str(out.get("max_rel_energy_drift")))
    c.file("heavy.itp", ARGON.replace("A 1 0.0 1.0", "A 1 0.0 4.0"))
    light = c.run(c.atoms(steps=100))[1]
    heavy = c.run(c.atoms(itp="heavy.itp", steps=200))[1]
    c.note("a mass of 4 in [ atoms ] is the same as half the time step", abs(heavy["final_pe"] - light["final_pe"]) < 0.02 * abs(light["final_pe"]), f"{heavy['final_pe']} {light['final_pe']}")
    c.error("lj-spline with a different cutoff", c.atoms(potential="lj-spline", cutoff=3.0), "lj_spline_cutoff")
    c.error("a pair with an unknown atom type", c.atoms(ff='[[forcefield.pairs]]\na = "A"\nb = "Bx"\nsigma = 1.0\nepsilon = 1.0'), "unknown_atom_type")
    two_stage = 'type = "two-stage"'
    wanted = c.run(c.water(backend="all-pairs", integrator=two_stage, dt=0.004, steps=10))[1].get("final_pe", 0.0)
    c.energy("two-stage with the precision f64", c.water(backend="auto\"\nprecision = \"f64", integrator=two_stage, dt=0.004, steps=10), wanted, 1e-8)
    c.energy("two-stage with nlist", c.water(backend="nlist", integrator=two_stage, dt=0.004, steps=10), wanted, 1e-8)
    wanted = c.run(c.water(backend="cpu-f64", pme="pme_every = 2", steps=10, every=2))[1].get("final_pe", 0.0)
    c.energy("pme_every with nlist", c.water(backend="nlist", pme="pme_every = 2", steps=10, every=2), wanted, 1e-8)
    c.error("list_move with the option --backend nlist", c.water(backend="cpu-f64\"\nlist_move = 1.5\nskin_outer = 0.3 #"), "invalid_list_move_backend", "--backend", "nlist")
    c.error("cpu-f32 with the precision f64", c.water(backend="cpu-f32\"\nprecision = \"f64"), "invalid_precision_backend")
    c.error("print_every is not a multiple of pme_every", c.water(pme="pme_every = 2", steps=10, every=5), "invalid_pme_every_interval")
    c.error("PME each 12 fs", c.water(pme="pme_every = 6", steps=12, every=6), "unstable_pme_every")
    c.error("an unstable equilibration", c.water(dt=0.03, integrator="equil_steps = 300"), "runtime_error", check=False)


def files(c: Cases) -> None:
    """Each incorrect specification file must give an error, also if it uses too much memory."""
    for name, text in {"deep.json": "[" * 100_000 + "]" * 100_000, "deep.toml": "a = " + "[" * 100_000 + "]" * 100_000 + "\n"}.items():
        c.error(f"100,000 levels of lists in {name}", c.file(name, text), "syntax_error")
    c.error("too many atoms", c.atoms(count=99_999_999_999_999), "invalid_range")
    start = {"units": "lj", "engine": {"backend": "cpu-f64", "threads": 1}, "forcefield": {"cutoff": 2.5, "include": ["lj.itp"]}}
    start["system"] = {"density": 0.6, "temperature": 1.0, "seed": 42, "components": [{"molecule": "A", "count": 500.0}]}
    wanted = c.run(c.atoms(steps=10))[1]["final_pe"]
    for steps in (10, 10.0, 10.5):
        spec = c.file("number.json", json.dumps({**start, "integrator": {"dt": 0.002, "steps": steps}}))
        if steps == 10.5:
            c.error("steps = 10.5", spec, "invalid_type")
        else:
            c.energy(f"steps = {steps} in JSON", spec, wanted)


def limits(c: Cases) -> None:
    """Values that are not possible, and large or unusual values that are correct."""
    pe = c.run(c.water())[1]["final_pe"]
    settle = next(x for x in c.spce.splitlines() if re.match(r"\s*1\s+1\s+0\.1", x))
    first, second = settle.split()[2:4]
    for title, line in (("a negative distance", f"1 1 -{first} {second}"), ("an H-H distance that is too large", f"1 1 {first} 0.21"), ("a very large atom number", f"18446744073709551615 1 {first} {second}")):
        c.file("more.itp", c.spce.replace(settle, line))
        c.error(f"[ settles ] with {title}", c.water(itp="more.itp"), "itp_parse_error")
    c.file("more.itp", f"#define DOH {first}\n#define HH DOH2\n#define DOH2 {second}\n" + c.spce.replace(settle, "1 1 DOH HH"))
    c.energy("#define in all columns, and in a different #define", c.water(itp="more.itp"), pe)
    c.file("more.itp", "#define OW OW\n" + c.spce)
    c.error("a #define that contains itself", c.water(itp="more.itp"), "itp_parse_error")
    c.file("more.itp", c.spce + "\n#ifdef A\n#else\n#else\n#endif\n")
    c.error("#ifdef with two #else", c.water(itp="more.itp"), "itp_parse_error")
    c.file("more.itp", c.spce + "\n[ moleculetype ]\nEMPTY 1\n")
    c.error("a molecule without atoms", c.water(itp="more.itp"), "itp_parse_error")
    four = (ROOT / "models" / "tip4p2005.itp").read_text(encoding="utf-8")
    site = next(x for x in four.splitlines() if re.match(r"\s*4\s+MW\s", x))
    c.file("more.itp", four.replace(site, " ".join([*site.split()[:7], "1.0"])))
    c.error("a virtual site with a mass", c.water(itp="more.itp"), "virtual_site_with_mass")
    c.file("more.itp", "[ nonbond_params ]\nOW OW 1 0.3 0.6\n[ defaults ]\n1 1 no 1 1\n")
    c.error("[ nonbond_params ] before [ defaults ]", c.water(itp='more.itp", "spce.itp'), "itp_parse_error")
    c.error("a PME grid that is too large", c.water(pme="fourier_spacing = 0.0005"), "pme_grid_too_large")
    c.error("trajectory_every is not a multiple of pme_every", c.water(pme="pme_every = 4", steps=8, every=4, output='trajectory = "t.extxyz"\ntrajectory_every = 3'), "invalid_pme_every_interval")
    c.error("engine.skin with cpu-f64", c.water(backend='cpu-f64"\nskin = 0.3\nprecision = "f64'), "invalid_skin_backend")
    c.error("a .state file as a trajectory", c.water(steps=2, output='trajectory = "t.state"'), "unsupported_format")
    code, out = c.run(c.water(pme="pme_every = 4", steps=6, every=4), "--steps", "8")
    c.note("an option of the command line corrects the file", code == 0 and out["steps"] == 8, str(out.get("steps", out.get("diagnostics"))))
    code, out = c.run(c.atoms(start="box = [5.1, 5.1, 5e9]", count=10), command="check")
    c.note("a very long box", code == 0, str(code))
    # With a smaller `sigma` for the pair, the same distance is not an overlap.
    c.file("pair.itp", "[ atomtypes ]\nA 1.0 0.0 A 1.0 1.0\nB 1.0 0.0 A 1.0 1.0\n[ nonbond_params ]\nA B 1 0.5 1.0\n[ moleculetype ]\nA 1\n[ atoms ]\n1 A 1 A A 1 0.0 1.0\n[ moleculetype ]\nB 1\n[ atoms ]\n1 B 1 B B 1 0.0 1.0\n")
    c.file("two.xyz", '2\nLattice="9 0 0 0 9 0 0 0 9" Properties=species:S:1:pos:R:3\nA 1 1 1\nB 1 1 1.45\n')
    spec = (c.folder / c.atoms(itp="pair.itp", start='structure = "two.xyz"', count=1)).read_text(encoding="utf-8")
    code, out = c.run(c.file("spec.toml", spec.replace("[integrator]", '[[system.components]]\nmolecule = "B"\ncount = 1\n[integrator]')))
    c.note("two atoms near each other with a small sigma of the pair", code == 0, str(out.get("final_pe", out.get("diagnostics"))))
    c.error("a key two times in JSON", c.file("two.json", '{"units": "lj", "units": "real"}'), "syntax_error")
    c.file("angle.pdb", "CRYST1   50.000   50.000   50.000    nan  90.00  90.00 P 1           1\nATOM      1 A    A   A   1       1.000   1.000   1.000  1.00  0.00\nEND\n")
    c.error("a PDB box with an angle that is not a number", c.atoms(start='structure = "angle.pdb"', count=1), "structure_parse_error")
    c.file("far.xyz", '1\nLattice="90000 0 0 0 90000 0 0 0 90000" Properties=species:S:1:pos:R:3\nA 80000 1 1\n')
    done = subprocess.run([str(c.binary), "convert", "far.xyz", "far.gro", "--units", "lj"], cwd=c.folder, capture_output=True, text=True)
    c.note("a position that is too large for a .gro file", done.returncode != 0 and "too large" in done.stderr, done.stderr.strip()[:60])


def atom_types(c: Cases) -> None:
    """`rattle` uses one type for all atom types with the same LJ values. The energies must stay the same."""

    def spec(sigma: list[float], epsilon: list[float], mass: list[float], pairs: list[dict], steps: int = 0) -> str:
        n = len(sigma)
        species = [{"name": f"T{i}", "mass": mass[i], "sigma": sigma[i], "epsilon": epsilon[i]} for i in range(n)]
        system = {"density": 0.6, "temperature": 1.0, "seed": 42, "components": [{"molecule": f"T{i}", "count": 600 // n} for i in range(n)]}
        field = {"potential": "lj-cut", "cutoff": 2.5, "species": species, "pairs": pairs}
        engine = {"backend": "cpu-f64", "threads": 1}
        return c.file("types.json", json.dumps({"units": "lj", "engine": engine, "forcefield": field, "system": system, "integrator": {"dt": 0.002, "steps": steps}}))

    sigma, epsilon = [1.0, 1.0, 0.9, 0.9], [1.0, 1.0, 1.2, 1.2]
    # With these very small differences, each type keeps its number. The energy is the same.
    other = [s * (1.0 + k * 1e-13) for k, s in enumerate(sigma)]
    pair = [{"a": "T0", "b": "T2", "sigma": 0.8, "epsilon": 1.5}]
    for title, mass, pairs, steps in (
        ("types with the same LJ values", [1.0] * 4, [], 0),
        ("the same, and one pair with its values", [1.0] * 4, pair, 0),
        ("the same, and different masses, 20 steps", [1.0, 3.0, 2.0, 0.5], pair, 20),
    ):
        wanted = c.run(spec(other, epsilon, mass, pairs, steps))[1].get("final_pe", 0.0)
        c.energy(title, spec(sigma, epsilon, mass, pairs, steps), wanted, 1e-9)
    one = c.run(spec([1.0], [1.0], [1.0], []))[1].get("final_pe", 0.0)
    c.energy("300 types with the same LJ values", spec([1.0] * 300, [1.0] * 300, [1.0] * 300, []), one, 1e-12)
    # Above 256 types, there are no pair tables. These types are almost the same, thus the energy is also the same.
    c.energy("300 types with different LJ values", spec([1.0 + 1e-13 * k for k in range(300)], [1.0] * 300, [1.0] * 300, []), one, 1e-9)


def damaged(c: Cases) -> None:
    """Random errors in a topology and in a specification. `rattle check` must always give JSON, and must not stop or operate for a long time."""
    r = random.Random(5)
    words = ["0", "-1", "1", "2", "9", "1e15", "1e-30", "-0.1", "nan", "inf", "18446744073709551615", "x", "", "[", "]", "\"", "#else", "#ifdef A", "[ atoms ]", "SOL", "\\"]
    itp = (ROOT / "models" / "tip4p2005.itp").read_text(encoding="utf-8") + "\n#define K 1\n[ moleculetype ]\nDIM 1\n[ atoms ]\n1 OW 1 DIM A 1 0.0 1.0\n2 OW 1 DIM B 1 0.0 K\n[ bonds ]\n1 2 1 0.1 1000.0\n"
    lines = [line for line in itp.splitlines() if line.split(";")[0].strip()]
    spec = (c.folder / c.water(itp="damaged.itp", integrator="equil_steps = 2")).read_text(encoding="utf-8").splitlines()
    worst, failed = 0.0, []
    for k in range(400):
        text, toml = list(lines), list(spec)
        for _ in range(r.randint(1, 2)):
            part = text if r.random() < 0.6 else toml
            i = r.randrange(len(part))
            tokens = re.split(r"(\s+)", part[i])
            tokens[r.randrange(len(tokens))] = r.choice(words)
            part[i] = r.choice(["".join(tokens), "".join(tokens), "", part[r.randrange(len(part))]])
        c.file("damaged.itp", "\n".join(text) + "\n")
        c.file("damaged.toml", "\n".join(toml) + "\n")
        start = time.time()
        try:
            code, out = c.run("damaged.toml", command="check")
        except subprocess.TimeoutExpired:
            code, out = -1, {"diagnostics": [{"code": "no JSON: too slow"}]}
        worst = max(worst, time.time() - start)
        if code not in (0, 1) or any(d["code"].startswith("no JSON") for d in out.get("diagnostics", [])):
            failed.append(k)
            for name in ("damaged.itp", "damaged.toml"):
                (c.folder / f"{k}_{name}").write_text((c.folder / name).read_text(encoding="utf-8"), encoding="utf-8")
            print(f"    damaged input {k}: exit {code}, {out['diagnostics'][0]['code'][:200]}")
    c.note("400 damaged inputs give JSON in less than 10 s", not failed and worst < 10.0, f"{len(failed)} errors, {worst:.1f} s")


def outputs(c: Cases) -> None:
    size = (c.folder / "w.gro").stat().st_size
    c.error("the trajectory replaces the start structure", c.water(start='structure = "w.gro"', steps=2, output='trajectory = "w.gro"'), "output_replaces_file")
    c.note("  the start structure is still complete", (c.folder / "w.gro").stat().st_size == size, str(size))
    c.error("the final structure replaces the topology", c.water(output='write_final = "./spce.itp"'), "output_replaces_file")
    c.error("an unknown output format", c.water(output='write_final = "final.trr"'), "unsupported_format")
    c.error("an output in a folder that does not exist", c.water(output='trajectory = "no/such.gro"'), "io_error")
    c.error("an analysis without sample_every", c.water(output='[analysis]\nmode = "slab"'), "missing_sample_every")
    code, out = c.run(c.water(steps=4, output='trajectory = "t.pdb"\ntrajectory_every = 2'))
    models = (c.folder / "t.pdb").read_text(encoding="utf-8")
    c.note("a PDB trajectory has one model for each frame", code == 0 and models.count("MODEL ") == models.count("ENDMDL") == 2, str(models.count("MODEL ")))
    # `rattle` must use the file adjacent to the specification first.
    (c.folder / "sub").mkdir(exist_ok=True)
    c.file("sub/ff.itp", ARGON)
    c.file("ff.itp", ARGON.replace("1.0 1.0\n[", "1.0 0.5\n["))
    c.file("sub/spec.toml", (c.folder / c.atoms(itp="ff.itp")).read_text(encoding="utf-8"))
    c.energy("files next to the specification come first", "sub/spec.toml", c.run(c.atoms())[1]["final_pe"])


def gpu_engines(c: Cases, backend: str) -> None:
    """Compare a GPU engine with the CPU, and examine that it does not accept a system that it cannot calculate."""
    c.file("madrid2019_nacl.itp", (ROOT / "models" / "madrid2019_nacl.itp").read_text(encoding="utf-8"))
    ions = "".join(f'[[system.components]]\nmolecule = "{name}"\ncount = 8\n' for name in ("NA", "CL"))

    def salt(engine: str, start: str, steps: int, more: str = "", output: str = "") -> dict:
        text = (c.folder / c.water(backend=engine, itp="spce.itp", start=start, steps=steps, every=max(steps, 1), dt=0.001, integrator=more, output=output)).read_text(encoding="utf-8")
        text = text.replace('"spce.itp"', '"spce.itp", "madrid2019_nacl.itp"').replace("count = 216\n", f"count = 500\n{ions}").replace("temperature = 300.0\n", "" if "structure" in start else "temperature = 300.0\n")
        return c.run(c.file("salt.toml", text))[1]

    first = salt("cpu-f64", "density = 1.02", 0, "equil_steps = 1000", 'write_final = "salt.state"')
    cpu, gpu = (salt(engine, 'structure = "salt.state"', 200) for engine in ("cpu-f32", backend))
    both = f"{cpu.get('final_pe')} {gpu.get('final_pe', gpu.get('diagnostics'))}"
    good = first["ok"] and cpu["ok"] and gpu["ok"] and abs(cpu["final_pe"] - gpu["final_pe"]) < 2e-3 * abs(cpu["final_pe"])
    c.note(f"water with 3 sites and ions on {backend}", good and gpu["max_rel_energy_drift"] < 1e-3, both)
    # An ion with the LJ values of the oxygen atom. The GPU engines find the ions from their type.
    oxygen = re.search(r"(?m)^OW\s.*\sA\s+(\S+)\s+(\S+)", c.spce)
    types = "".join(f"{k} 30.0 0.0 A {oxygen[1]} {oxygen[2]}\n" for k in "PM")
    ions = "".join(f"[ moleculetype ]\n{k} 1\n[ atoms ]\n1 {k} 1 {k} {k} 1 {q} 30.0\n" for k, q in (("P", 1.0), ("M", -1.0)))
    c.file("same.itp", f"[ atomtypes ]\n{types}{ions}")
    more = "count = 1000\n" + "".join(f'[[system.components]]\nmolecule = "{k}"\ncount = 4\n' for k in "PM")
    energy = []
    for engine in ("cpu-f64", backend):
        text = (c.folder / c.water(backend=engine, itp='spce.itp", "same.itp')).read_text(encoding="utf-8").replace("count = 216\n", more)
        out = c.run(c.file("same.toml", text))[1]
        energy.append(out.get("final_pe", out.get("diagnostics")))
    good = all(isinstance(e, float) for e in energy) and abs(energy[0] - energy[1]) < 1e-5 * abs(energy[0])
    c.note(f"ions with the LJ values of oxygen on {backend}", good, " ".join(map(str, energy)))
    # With `pme_every`, the temperature contains the forces that change the velocities, with 4 times the PME force.
    temperature = []
    for engine in ("cpu-f64", backend):
        text = (c.folder / c.water(backend=engine, pme="pme_every = 4", steps=4, every=4)).read_text(encoding="utf-8")
        out = c.run(c.file("respa.toml", text.replace("count = 216\n", "count = 1000\n")))[1]
        temperature.append(out.get("mean_temperature", out.get("diagnostics")))
    good = all(isinstance(t, float) for t in temperature) and abs(temperature[0] - temperature[1]) < 1e-4 * temperature[0]
    c.note(f"the temperature with pme_every = 4 on {backend}", good, " ".join(map(str, temperature)))
    # LJ on hydrogen, and water with a molecule that is not water.
    c.file("hydrogen.itp", re.sub(r"(?m)^(HW\s.*\sA\s+)\S+\s+\S+", r"\g<1>0.040001 0.192464", c.spce))
    c.file("solute.itp", "[ atomtypes ]\nC3 15.0 0.0 A 0.375 0.815\n[ moleculetype ]\nDIM 1\n[ atoms ]\n1 C3 1 DIM C1 1 0.0 15.0\n2 C3 1 DIM C2 1 0.0 15.0\n[ bonds ]\n1 2 1 0.154 200000.0\n")
    for title, itp, more in (("LJ on hydrogen", "hydrogen.itp", ""), ("water and a molecule with a bond", 'spce.itp", "solute.itp', '[[system.components]]\nmolecule = "DIM"\ncount = 4\n')):
        for engine in (backend, "auto"):
            text = (c.folder / c.water(backend=engine, itp=itp)).read_text(encoding="utf-8").replace("count = 216\n", f"count = 216\n{more}")
            spec = c.file("refuse.toml", text)
            if engine == backend:
                c.error(f"{title}: {backend} gives an error", spec, "unsupported_gpu_topology")
            else:
                name = str(c.run(spec)[1].get("backend"))
                c.note(f"{title}: auto uses the CPU", name.startswith("cpu"), name)
    # Above 200,000 atoms, the engines sort the atoms less frequently.
    large = c.run(c.atoms(backend=backend, count=202_612, steps=60))[1]
    c.note(f"202,612 atoms on {backend}", large["ok"] and large["max_rel_energy_drift"] < 1e-3, str(large.get("final_pe", large.get("diagnostics"))))


def check_inputs(binary: Path, folder: Path, gpus: list[str]) -> None:
    c = Cases(Path(binary).resolve(), folder)
    for part in (topologies, parameter_tables, constraints, structures, accurate_ewald, barostat, monte_carlo, engines, files, limits, atom_types, damaged, outputs):
        part(c)
    for backend in gpus:
        gpu_engines(c, backend)
    if c.failed:
        raise AssertionError(f"{len(c.failed)} of {c.n} input cases failed: {'; '.join(c.failed)}")
    print(f"[PASS] {c.n} inputs give the correct physics or an error message")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="rattle_inputs_") as tmp:
        check_inputs(Path(sys.argv[1]).resolve(), Path(tmp), sys.argv[2].split(",") if len(sys.argv) > 2 else [])
