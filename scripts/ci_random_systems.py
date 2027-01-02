#!/usr/bin/env python3
"""Compare all engines with `nlist` for random systems.

Each system has a random model, ions, other molecules, atom types, box, cutoff and options. A test with a small number of systems does not
find an error that occurs only for one set of these. For each system and each engine, there are two correct results:

- The engine gives the same energies, positions and velocities as `nlist` after some steps.
- `rattle` gives an error with a code from `REFUSED`. Then `auto` must operate on a CPU.

Command: `ci_random_systems.py RATTLE [--first N] [--count N] [--engines cpu-f32,cuda]`. The number of a system gives its input again.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# If an engine cannot calculate a system, the error must have one of these codes.
REFUSED = {"unsupported_gpu_topology", "invalid_precision_backend"}
# These systems found errors: flexible water, an atom type without a radius, a pair at the cutoff, and atoms without LJ near
# molecules. In the last one, some atoms are in a different periodic image.
KNOWN = (65, 292, 1371, 1873, 10350)
CPU = ("cpu-f64", "cpu-f32", "mixed")
# The largest permitted differences of the energies (relative), and of the positions and velocities relative to the movement in the steps.
LIMITS = {"cpu-f64": (1e-9, 1e-7), "other": (3e-5, 2e-3)}


def water(r: random.Random, folder: Path) -> tuple[dict, list[str]]:
    """Water, possibly with ions, with a molecule that is not water, or with LJ on hydrogen."""
    model = r.choice(["spce", "spce", "spcfw", "tip4p2005"])
    text = (ROOT / "models" / f"{model}.itp").read_text(encoding="utf-8")
    words = [model]
    include = ["water.itp"]
    parts = [("SOL", r.randint(230, 420))]
    if r.random() < 0.5:
        include.append("ions.itp")
        (folder / "ions.itp").write_text((ROOT / "models" / "madrid2019_nacl.itp").read_text(encoding="utf-8"), encoding="utf-8")
        n = r.randint(1, 8)
        parts += [("NA", n), ("CL", n)]
        words.append(f"{2 * n} ions")
    if r.random() < 0.15:
        charge = r.choice([0.0, 0.25])
        (folder / "solute.itp").write_text(
            "[ atomtypes ]\nCA 12.0 0.0 A 0.34 0.36\nCB 15.0 0.0 A 0.375 0.815\n[ moleculetype ]\nSLT 3\n[ atoms ]\n"
            f"1 CA 1 SLT C1 1 {charge} 13.0\n2 CB 1 SLT C2 1 {-charge} 15.0\n3 CB 1 SLT C3 1 0.0 15.0\n"
            "[ bonds ]\n1 2 1 0.153 200000.0\n1 3 1 0.153 150000.0\n[ angles ]\n2 1 3 1 114.0 500.0\n[ exclusions ]\n1 2 3\n2 3\n",
            encoding="utf-8",
        )
        include.append("solute.itp")
        parts.append(("SLT", r.randint(1, 5)))
        words.append("solute")
    if r.random() < 0.1:
        lines = text.splitlines()
        k = next(i for i, x in enumerate(lines) if x.startswith("HW"))
        lines[k] = " ".join([*lines[k].split()[:4], "0.040001", "0.192464"])
        text = "\n".join(lines) + "\n"
        words.append("LJ on H")
    if r.random() < 0.1:
        parts.reverse()
        words.append("water last")
    (folder / "water.itp").write_text(text, encoding="utf-8")
    flexible = model == "spcfw" or "solute" in words
    dt = 0.0005 if flexible else r.choice([0.001, 0.002])
    spec = {
        "units": "real",
        "forcefield": {"potential": "lj-cut", "cutoff": round(r.uniform(0.7, 0.85), 3), "include": include},
        "electrostatics": {"method": "pme", "rtol": r.choice([1e-4, 1e-5, 1e-6]), "fourier_spacing": r.choice([0.1, 0.12, 0.15])},
        "system": {"density": round(r.uniform(0.85, 1.02), 3), "temperature": r.choice([280.0, 300.0, 350.0])},
        "integrator": {"dt": dt},
    }
    spec["system"]["components"] = [{"molecule": a, "count": b} for a, b in parts]
    return spec, words


def atoms(r: random.Random, folder: Path) -> tuple[dict, list[str]]:
    """Atoms with 1 to 4 types in LJ units, possibly with charges, with a type without LJ, or with bonds."""
    n_types = r.choice([1, 1, 2, 3, 4])
    spline = n_types == 1 and r.random() < 0.3
    charged = not spline and r.random() < 0.3
    bonds = not spline and not charged and r.random() < 0.2
    rule = r.choice([None, 2, 3])
    lines, words = [], [f"{n_types} types"]
    if rule:
        lines += ["[ defaults ]", f"1 {rule} no 1.0 1.0"]
    lines.append("[ atomtypes ]")
    for k in range(n_types):
        ghost = n_types > 1 and k == n_types - 1 and r.random() < 0.25
        sigma, eps = (1.0, 1.0) if k == 0 else (round(r.uniform(0.8, 1.15), 3), 0.0 if ghost else round(r.uniform(0.3, 1.6), 3))
        lines.append(f"T{k} 1.0 0.0 A {sigma} {eps}")
        words += ["type without LJ"] if ghost else []
    if n_types > 1 and r.random() < 0.4:
        lines += ["[ nonbond_params ]", f"T0 T1 1 {round(r.uniform(0.8, 1.1), 3)} {round(r.uniform(0.3, 1.5), 3)}"]
        words.append("pair values")
    parts, n = [], r.randint(700, 2200)
    # Charges without LJ come too near to each other.
    charged &= "type without LJ" not in words
    for k in range(n_types):
        q = (0.0 if not charged else 0.4 * (-1) ** k) if n_types % 2 == 0 else 0.0
        lines += ["[ moleculetype ]", f"M{k} 3", "[ atoms ]", f"1 T{k} 1 M{k} A 1 {q} {round(r.uniform(0.5, 3.0), 2)}"]
        if bonds and k == 0:
            lines += ["2 T0 1 M0 A 1 0.0 1.0", "[ bonds ]", "1 2 1 1.05 400.0", "[ exclusions ]", "1 2"]
            words.append("bonds")
        parts.append((f"M{k}", max(1, n // n_types)))
    charged &= n_types % 2 == 0
    (folder / "atoms.itp").write_text("\n".join(lines) + "\n", encoding="utf-8")
    density = round(r.uniform(0.15, 0.3) if bonds else r.uniform(0.3, 0.8), 3)
    total = sum(b * (2 if bonds and a == "M0" else 1) for a, b in parts)
    volume = total / density
    # Sides with different lengths. Each must be longer than two times the cutoff and the skin.
    ratio = [1.0, r.uniform(1.0, 1.3), r.choice([1.0, 1.2, 2.5])]
    side = (volume / (ratio[0] * ratio[1] * ratio[2])) ** (1.0 / 3.0)
    box = [round(max(7.4, side * x), 4) for x in ratio]
    spec = {
        "units": "lj",
        "forcefield": {"potential": "lj-spline" if spline else "lj-cut", "include": ["atoms.itp"]},
        "system": {"box": box, "temperature": round(r.uniform(0.7, 1.5), 2)},
        "integrator": {"dt": r.choice([0.002, 0.004])},
    }
    spec["forcefield"]["cutoff"] = 2.5 if not spline else (26.0 / 7.0) ** (1.0 / 6.0) * 67.0 / 48.0
    if charged:
        spec["electrostatics"] = {"method": "pme", "coulomb_const": r.choice([1.0, 5.0])}
        words.append("charges")
    if spline:
        words.append("spline")
    spec["system"]["components"] = [{"molecule": a, "count": b} for a, b in parts]
    return spec, words


def many_types(r: random.Random, folder: Path) -> tuple[dict, list[str]]:
    """Atoms with 9 to 600 types. Above 8 types, the CPU engines use different kernels, and above 256 types there are no pair tables."""
    n_types = r.choice([r.randint(9, 40), r.randint(41, 255), r.randint(257, 600)])
    charged, bonds, rule = r.random() < 0.3, r.random() < 0.3, r.choice([2, 2, 3])
    words = [f"{n_types} types"]
    lines = ["[ defaults ]", f"1 {rule} no 1.0 1.0", "[ atomtypes ]"]
    for k in range(n_types):
        # Charges without LJ come too near to each other.
        ghost = not charged and k > 1 and r.random() < 0.05
        lines.append(f"T{k} 1.0 0.0 A {round(r.uniform(0.8, 1.1), 4)} {0.0 if ghost else round(r.uniform(0.4, 1.5), 4)}")
    pairs = {tuple(sorted(r.sample(range(n_types), 2))) for _ in range(r.choice([0, 1, 4]))}
    if pairs:
        lines += ["[ nonbond_params ]", *(f"T{a} T{b} 1 {round(r.uniform(0.8, 1.1), 3)} {round(r.uniform(0.3, 1.5), 3)}" for a, b in sorted(pairs))]
        words.append(f"{len(pairs)} pair values")
    count = max(1, r.randint(900, 1800) // n_types)
    parts = []
    for k in range(n_types):
        # The sum of all charges must be zero. Thus the last type possibly has no charge.
        q = 0.3 * (-1) ** k if charged and (k < n_types - 1 or n_types % 2 == 0) else 0.0
        lines += ["[ moleculetype ]", f"M{k} 3", "[ atoms ]", f"1 T{k} 1 M{k} A 1 {q} {round(r.uniform(0.5, 3.0), 2)}"]
        parts.append((f"M{k}", count))
    if bonds:
        a, b = r.sample(range(n_types), 2)
        lines += ["[ moleculetype ]", "D 3", "[ atoms ]", f"1 T{a} 1 D A 1 0.0 1.0", f"2 T{b} 1 D B 1 0.0 1.5", "[ bonds ]", "1 2 1 1.05 400.0", "[ exclusions ]", "1 2"]
        parts.append(("D", r.randint(1, 60)))
        words.append("bonds")
    (folder / "atoms.itp").write_text("\n".join(lines) + "\n", encoding="utf-8")
    total = sum(c * (2 if a == "D" else 1) for a, c in parts)
    side = (total / r.uniform(0.3, 0.5)) ** (1.0 / 3.0)
    spec = {
        "units": "lj",
        "forcefield": {"potential": "lj-cut", "cutoff": 2.5, "include": ["atoms.itp"]},
        "system": {"box": [round(max(7.4, side * x), 4) for x in (1.0, r.uniform(1.0, 1.2), 1.0)], "temperature": round(r.uniform(0.9, 1.5), 2)},
        "integrator": {"dt": r.choice([0.002, 0.004])},
    }
    if charged:
        spec["electrostatics"] = {"method": "pme", "coulomb_const": r.choice([1.0, 5.0])}
        words.append("charges")
    spec["system"]["components"] = [{"molecule": a, "count": b} for a, b in parts]
    return spec, words


def chains(r: random.Random, folder: Path) -> tuple[dict, list[str]]:
    """Chain molecules with dihedral angles of all types and `[ pairs ]`, possibly in water."""
    rule, kinds = r.choice([2, 3]), ("CA", "CB", "OC")
    fudge = r.choice([(0.5, 0.5), (0.5, 0.8333), (1.0, 1.0)])
    source = r.choice(["gen-pairs", "pairtypes", "explicit"])
    lines = ["[ defaults ]", f"1 {rule} {'yes' if source == 'gen-pairs' else 'no'} {fudge[0]} {fudge[1]}", "[ atomtypes ]"]
    # With tables, the lines of a molecule have no parameters. Then an atom type can also have a different name for its bonds.
    tables = r.random() < 0.5
    title = "op_" if tables and r.random() < 0.5 else ""
    lines += [f"{title}{k} {k + ' 6 ' if title else ''}{v}" for k, v in (("CA", "14.0 0.0 A 0.39 0.45"), ("CB", "15.0 0.0 A 0.375 0.8"), ("OC", "16.0 0.0 A 0.3 0.7"))]
    entries: dict[str, dict[tuple, list[str]]] = {"bondtypes": {}, "constrainttypes": {}, "angletypes": {}, "dihedraltypes": {}}
    # Bonds with a constant length: an option for all of them or for those of hydrogen, or lines of `[ constraints ]`.
    constant = r.choice(["", "", "h-bonds", "all-bonds", "lines"])
    ends_of_angles = r.random() < 0.3

    def value(section: str, names: list[str], kind: int, values: list[str]) -> list[str]:
        """The parameters for each line of the molecule. With tables, the lines have no parameters."""
        if not tables:
            return values
        names = names[:: r.choice([1, -1])]
        # GROMACS does not use `X` for function type 5.
        if section == "dihedraltypes" and kind != 5:
            names = [r.choice(["X", names[0]]), *names[1:3], r.choice(["X", names[3]])]
        # Two entries with the same names are not permitted.
        key = (kind, *min(names, names[::-1]))
        if key not in entries[section]:
            entries[section][key] = [f"{' '.join(names)} {kind} {v}" for v in values]
        return [""]

    if source == "pairtypes":
        lines += ["[ pairtypes ]", *(f"{title}{a} {title}{b} 1 {round(r.uniform(0.28, 0.33), 4)} {round(r.uniform(0.1, 0.5), 4)}" for k, a in enumerate(kinds) for b in kinds[k:])]
    parts, words, head, lines = [], [], lines, []
    for name in ("CHN", "TWO")[: r.choice([1, 2])]:
        n = r.randint(4, 8)
        charge = [round(r.uniform(-0.4, 0.4), 3) for _ in range(n - 1)]
        charge.append(round(-sum(charge), 3))
        # Each atom after the first has a bond to an atom before it. Some atoms thus have three bonds.
        above = [0, *(k - 1 if k < 4 or r.random() < 0.75 else r.randint(1, k - 2) for k in range(1, n))]
        near = [[j for j in range(n) if j != k and (above[k] == j and k > 0 or above[j] == k and j > 0)] for k in range(n)]
        lines += ["[ moleculetype ]", f"{name} {r.choice([2, 3, 3, 3])}", "[ atoms ]"]
        types = [r.choice(kinds) for _ in range(n)]
        # Some atoms with one bond are hydrogen, with a name such as `H3` and a small mass.
        light = [len(near[k]) == 1 and r.random() < 0.5 for k in range(n)]
        lines += [f"{k + 1} {title}{types[k]} 1 {name} {'H' if light[k] else 'C'}{k + 1} {k + 1} {charge[k]}{' 1.008' if light[k] else ''}" for k in range(n)]
        lines.append("[ bonds ]")
        fixed = ["[ constraints ]"]
        for k in range(1, n):
            length, pair = round(r.uniform(0.14, 0.155), 4), [types[above[k]], types[k]]
            if constant == "lines" and r.random() < 0.6:
                fixed.append(f"{above[k] + 1} {k + 1} 1 {value('constrainttypes', pair, 1, [str(length)])[0]}")
                continue
            lines.append(f"{above[k] + 1} {k + 1} 1 {value('bondtypes', pair, 1, [f'{length} {r.choice([150000.0, 250000.0])}'])[0]}")
        lines += fixed if len(fixed) > 1 else []
        lines.append("[ angles ]")
        for a, b, c in [(a, b, c) for b in range(n) for a in near[b] for c in near[b] if a < c]:
            kind, text = 1, f"{round(r.uniform(107.0, 115.0), 1)} {r.choice([400.0, 520.0])}"
            if ends_of_angles:
                # Function type 5 (Urey-Bradley) also has a force between the two ends.
                kind, text = 5, f"{text} {round(r.uniform(0.235, 0.26), 4)} {r.choice([5000.0, 15000.0])}"
            lines.append(f"{a + 1} {b + 1} {c + 1} {kind} {value('angletypes', [types[a], types[b], types[c]], kind, [text])[0]}")
        turns = [(a, b, c, d) for b in range(n) for c in near[b] if b < c for a in near[b] if a != c for d in near[c] if d != b]
        lines.append("[ dihedrals ]")
        used = set()
        for turn in turns:
            # In a table, the function types 1 and 9 have the same entries. Only function type 9 can have two lines.
            kind = r.choice([2, 3, 4, 5, 9] if tables else [1, 2, 3, 4, 5, 9])
            used.add(kind)
            if kind == 2:
                # The phase is near 180, as in the start structure.
                values = [f"{round(r.uniform(150.0, 210.0), 1)} {round(r.uniform(5.0, 20.0), 2)}"]
            elif kind == 3:
                values = [" ".join(str(round(r.uniform(-8.0, 8.0), 3)) for _ in range(6))]
            elif kind == 5:
                values = [" ".join(str(round(r.uniform(-4.0, 6.0), 3)) for _ in range(4))]
            else:
                values = [f"{r.choice([0.0, 180.0, 35.0])} {round(r.uniform(-2.0, 6.0), 3)} {m}" for m in r.sample([1, 2, 3, 4, 6], 2 if kind == 9 else 1)]
            first = " ".join(str(x + 1) for x in turn)
            lines += [f"{first} {kind} {v}" for v in value("dihedraltypes", [types[x] for x in turn], kind, values)]
        ends = sorted({(min(t[0], t[3]), max(t[0], t[3])) for t in turns})
        pair = lambda: f" {round(r.uniform(0.28, 0.33), 4)} {round(r.uniform(0.1, 0.5), 4)}" if source == "explicit" else ""  # noqa: E731
        lines += ["[ pairs ]", *(f"{a + 1} {b + 1} 1{pair()}" for a, b in ends)]
        parts.append((name, r.randint(20, 40)))
        words.append(f"chain of {n}, dihedrals {'/'.join(map(str, sorted(used)))}")
    words += [source, *(["tables"] if tables else []), *([f"constraints {constant}"] if constant else []), *(["angles of type 5"] if ends_of_angles else [])]
    include = ["chains.itp"]
    for section, found in entries.items():
        head += [f"[ {section} ]", *(line for values in found.values() for line in values)] if found else []
    lines = head + lines
    (folder / "chains.itp").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if r.random() < 0.5:
        include.append("water.itp")
        (folder / "water.itp").write_text((ROOT / "models" / f"{r.choice(['spce', 'tip4p2005'])}.itp").read_text(encoding="utf-8"), encoding="utf-8")
        parts.insert(0, ("SOL", r.randint(80, 120)))
        words.append("water")
    spec = {
        "units": "real",
        "forcefield": {"potential": "lj-cut", "cutoff": round(r.uniform(0.8, 1.0), 3), "include": include},
        "electrostatics": {"method": "pme", "rtol": r.choice([1e-4, 1e-5]), "fourier_spacing": r.choice([0.1, 0.12])},
        "system": {"box": [round(r.uniform(3.9, 5.4), 3) for _ in range(3)], "temperature": r.choice([250.0, 300.0])},
        "integrator": {"dt": r.choice([0.0005, 0.001])},
    }
    spec["system"]["components"] = [{"molecule": a, "count": b} for a, b in parts]
    if constant in ("h-bonds", "all-bonds"):
        spec["forcefield"]["constraints"] = constant
    return spec, words


def with_sites(r: random.Random, path: Path) -> str:
    """Adds one or two virtual sites to each chain molecule: on a bond, in the plane of three atoms, or out of it."""
    out, used = [], set()
    head, *molecules = path.read_text(encoding="utf-8").split("[ moleculetype ]\n")
    names = " XS 0" if re.search(r"(?m)^op_", head) else ""
    head = head.replace("[ atomtypes ]\n", f"[ atomtypes ]\nXS{names} 0.0 0.0 D 0.0 0.0\nXL{names} 0.0 0.0 D 0.25 0.15\n", 1)
    for text in molecules:
        part = lambda name, text=text: re.search(rf"\[ {name} \]\n((?:\d.*\n)+)", text)  # noqa: E731
        atoms, angles = part("atoms")[1].splitlines(), [line.split()[:3] for line in part("angles")[1].splitlines()]
        n, sites, exclusions = len(atoms), {2: [], 3: []}, []
        for k in range(n + 1, n + 1 + r.choice([1, 2])):
            # Two sites with charges must not be at the same position. Thus each one has its type and its atoms.
            a, b, c = angles[(k * 7) % len(angles)]
            kind = r.choice(["line", "plane", "out"])
            used.add(kind)
            weights = [round(r.uniform(0.15, 0.45) * sign, 3) for sign in (1, r.choice([1, -1]))]
            if kind == "line":
                sites[2].append(f"{k} {b} {a} 1 {weights[0]}")
            else:
                more = f" {round(r.choice([1, -1]) * r.uniform(2.0, 6.0), 3)}" if kind == "out" else ""
                sites[3].append(f"{k} {b} {a} {c} {4 if kind == 'out' else 1} {weights[0]} {weights[1]}{more}")
            # The charge of the site comes from atom `b`.
            q, row = round(r.uniform(-0.3, 0.3), 3), atoms[int(b) - 1].split()
            row[6] = str(round(float(row[6]) - q, 3))
            atoms[int(b) - 1] = " ".join(row)
            atoms.append(f"{k} {r.choice(['XS', 'XL'])} 1 {row[3]} X{k} {k} {q} 0.0")
            # GROMACS makes no exclusions for a site. All atoms of the molecule, or only those near the site, have no forces with it.
            exclusions.append(f"{k} " + " ".join(str(j) for j in range(1, k) if j > n or r.random() < 0.5 or str(j) in (a, b, c)))
        text = text.replace(part("atoms")[1], "\n".join(atoms) + "\n", 1)
        more = [f"[ virtual_sites{m} ]\n" + "\n".join(lines) + "\n" for m, lines in sites.items() if lines]
        out.append(text.rstrip("\n") + "\n" + "".join(more) + "[ exclusions ]\n" + "\n".join(exclusions) + "\n")
    path.write_text("[ moleculetype ]\n".join([head, *out]), encoding="utf-8")
    return f"sites {'/'.join(sorted(used))}"


SETTLES = r"(?s)\[ settles \].*?\n\s*1\s+1\s+(\S+)\s+(\S+).*?\n(?=\n|\[|$)"


def with_constraints(text: str) -> str:
    """The same water model with three lines of `[ constraints ]` and without `[ settles ]`."""
    rigid = re.search(SETTLES, text)
    return text.replace(rigid[0], f"[ constraints ]\n1 2 1 {rigid[1]}\n1 3 1 {rigid[1]}\n2 3 1 {rigid[2]}\n") if rigid else text


def different_water(r: random.Random, folder: Path, spec: dict) -> str:
    """Changes the water of a system: two models together, three constraints for SETTLE, or flexible molecules with a virtual site."""
    path = folder / "water.itp"
    text = path.read_text(encoding="utf-8")
    rigid = re.search(SETTLES, text)
    kind = r.choice(["two models", "constraints", "flexible"])
    if kind == "two models" or rigid is None:
        # One model has three sites for each molecule, and the other one has four. Each of them can come first.
        name = r.choice(["spce", "tip3p"]) if re.search(r"\bMW\b", text) else r.choice(["tip4p2005", "opc"])
        other = (ROOT / "models" / f"{name}.itp").read_text(encoding="utf-8")
        for name, new in (("SOL", "WAT"), ("OW", "OX"), ("HW", "HX"), ("MW", "MX"), ("HW1", "HX1"), ("HW2", "HX2")):
            other = re.sub(rf"\b{name}\b", new, other)
        (folder / "other.itp").write_text(other, encoding="utf-8")
        spec["forcefield"]["include"].append("other.itp")
        parts = spec["system"]["components"]
        water = next(p for p in parts if p["molecule"] == "SOL")
        count = water["count"] // 2
        water["count"] -= count
        parts.insert(r.randint(0, len(parts)), {"molecule": "WAT", "count": count})
        return "two water models"
    if kind == "constraints":
        path.write_text(with_constraints(text), encoding="utf-8")
        return "water with constraints"
    d, side = float(rigid[1]), float(rigid[2])
    angle = math.degrees(2.0 * math.asin(0.5 * side / d))
    new = f"[ bonds ]\n1 2 1 {d} 400000.0\n1 3 1 {d} 400000.0\n[ angles ]\n2 1 3 1 {angle:.6f} 400.0\n"
    path.write_text(text.replace(rigid[0], new), encoding="utf-8")
    spec["integrator"]["dt"] = 0.0005
    return "flexible water"


def make(number: int, folder: Path) -> tuple[dict, str]:
    """The input of the system with this number. It is the same each time."""
    r = random.Random(number)
    kind = {9: many_types, 4: chains}.get(number % 10) or (water if r.random() < 0.6 else atoms)
    spec, words = kind(r, folder)
    integrator = spec["integrator"]
    charged = "electrostatics" in spec
    # Unusual values. They have different random numbers, thus the systems in `KNOWN` stay the same.
    more = random.Random(number + 1_000_000)
    if charged and more.random() < 0.15:
        spec["electrostatics"]["rtol"] = 1e-9
        words.append("rtol 1e-9")
    path = folder / "atoms.itp"
    if path.exists() and "type without LJ" in words and more.random() < 0.5:
        # An atom type with an energy but without a radius has forces only with the other types.
        text = path.read_text(encoding="utf-8")
        path.write_text(re.sub(r"(?m)^(T\d 1\.0 0\.0 A) \S+ 0\.0$", r"\1 0.0 0.5", text), encoding="utf-8")
        words.append("radius 0")
    path = folder / "water.itp"
    if path.exists() and number % 10 != 4 and more.random() < 0.15:
        # A different geometry of the molecule.
        text = path.read_text(encoding="utf-8")
        d = round(more.uniform(0.085, 0.13), 4)
        text = re.sub(r"(?m)^(\s*1\s+1\s+)0\.\d+\s+0\.\d+", rf"\g<1>{d} {round(d * more.uniform(1.45, 1.75), 4)}", text)
        text = re.sub(r"(?m)^(\s*1\s+[23]\s+1\s+)0\.\d+", rf"\g<1>{d}", text)
        path.write_text(text, encoding="utf-8")
        words.append(f"O-H {d}")
    steps = 24
    if charged and r.random() < 0.35:
        every = r.choice([2, 4]) if integrator["dt"] * 4 <= 0.0085 or spec["units"] == "lj" else 2
        spec["electrostatics"]["pme_every"] = every
        words.append(f"PME each {every} steps")
    every = spec.get("electrostatics", {}).get("pme_every", 1)
    if r.random() < 0.4:
        integrator["thermostat"] = {"type": "csvr", "every": 4, "tau": r.choice([0.02, 0.2])}
        words.append("csvr")
    integrator["comm_every"] = r.choice([0, 10, 100])
    last = random.Random(number + 2_000_000)
    if number not in KNOWN and last.random() < 0.2:
        # This integrator calculates the forces two times in each step.
        integrator.update(type="two-stage", dt=2 * integrator["dt"], **{"lambda": last.choice([0.1931833275037836, 0.25, 0.21])})
        words.append("two-stage")
    path = folder / "water.itp"
    if path.exists() and number not in KNOWN and number % 10 != 4 and last.random() < 0.3:
        words.append(different_water(last, folder, spec))
    parts = spec["system"]["components"]
    # In LJ units, only molecules without charges can have different numbers.
    possible = spec["units"] == "real" or (not charged and any(p["molecule"] == "D" for p in parts))
    if number not in KNOWN and possible and (number % 10 in (1, 7) or number % 20 == 4):
        # A gas in a small box. The clusters are long there, and can be near periodic images of the same cluster.
        side = round(2.0 * spec["forcefield"]["cutoff"] * last.uniform(1.3, 1.6), 3)
        spec["system"].pop("density", None)
        spec["system"]["box"] = [side, side, round(side * last.uniform(1.0, 1.3), 3)]
        less = last.choice([6, 10, 15])
        if spec["units"] == "lj":
            less = max(1, sum(p["count"] for p in parts) // (0.1 * side**3))
        for part in parts:
            if spec["units"] == "lj" or part["molecule"] not in ("NA", "CL"):
                part["count"] = max(2, int(part["count"] // less))
        words.append("gas")
    if number not in KNOWN and last.random() < 0.2:
        spec["system"]["mc_sweeps"] = last.choice([1, 4])
        words.append("Monte Carlo moves")
    if number not in KNOWN and "csvr" in words and last.random() < 0.4:
        # The barostat uses the energy. Thus a difference between two engines gives a different box.
        real, gas = spec["units"] == "real", "gas" in words
        pressure = last.choice([1.0, 300.0] if real else [0.05, 0.3]) if gas else last.choice([-200.0, 1.0, 1500.0] if real else [-0.1, 0.5, 3.0])
        scaling = last.choice(["isotropic", "semi-isotropic", "anisotropic", "z"])
        integrator["barostat"] = {"type": "monte-carlo", "pressure": pressure, "every": last.choice([4, 8]), "scaling": scaling}
        words.append(f"barostat {scaling}")
    if number not in KNOWN and number % 10 == 4 and last.random() < 0.5:
        words.append(with_sites(last, folder / "chains.itp"))
    spec["system"]["seed"] = number
    # A short equilibration. In a lattice, many errors of the forces cancel.
    integrator["equil_steps"] = 200
    integrator["steps"] = steps
    spec["output"] = {"print_every": steps if steps % every == 0 else every, "write_final": "final.state"}
    return spec, ", ".join(words)


def run(binary: Path, folder: Path, spec: dict, engine: str) -> dict:
    """The JSON output of `rattle` for one engine, with the last state."""
    here = folder / engine
    here.mkdir(exist_ok=True)
    for file in folder.glob("*.itp"):
        (here / file.name).write_text(file.read_text(encoding="utf-8"), encoding="utf-8")
    spec = json.loads(json.dumps(spec))
    # Two threads use different code for the steps. One of three systems examines it. All engines then have the same equilibration.
    threads = 2 if spec["system"]["seed"] % 3 == 0 else 1
    spec["engine"] = {"backend": "cpu-f32" if engine == "mixed" else engine, "threads": threads}
    # With two threads, the sequence of a sum is not always the same. The limits for `cpu-f64` are smaller than this effect.
    spec["engine"]["deterministic"] = threads > 1 and engine in (*CPU, "nlist")
    if engine == "mixed":
        spec["engine"]["precision"] = "mixed"
    (here / "spec.json").write_text(json.dumps(spec, indent=1), encoding="utf-8")
    proc = subprocess.run([str(binary), "run", "spec.json", "--json"], cwd=here, capture_output=True, text=True, timeout=300)
    try:
        out = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return {"ok": False, "diagnostics": [{"code": "no JSON", "message": proc.stderr[-300:]}]}
    if out.get("ok"):
        lines = (here / "final.state").read_text(encoding="utf-8").splitlines()
        out["state"] = [[float(x) for x in line.split()[:6]] for line in lines[1 : 1 + out["n_atoms"]]]
    return out


def difference(a: dict, b: dict, k: int, box: list[float], scale: float) -> float:
    """The root mean square difference of the positions (`k` = 0) or velocities (`k` = 3), relative to `scale`."""
    total = 0.0
    for p, q in zip(a["state"], b["state"]):
        for i in range(3):
            d = p[k + i] - q[k + i]
            if k == 0:
                d -= box[i] * round(d / box[i])
            total += d * d
    return math.sqrt(total / len(a["state"])) / scale


def start_forces(binary: Path, folder: Path, spec: dict, engines: list[str]) -> list[str]:
    """The errors in the first steps, without an equilibration. If the equilibration is not stable, an incorrect force can be the cause."""
    spec = json.loads(json.dumps(spec))
    every = spec.get("electrostatics", {}).get("pme_every", 1)
    steps = every * math.ceil(3 / every)
    spec["integrator"].update(equil_steps=0, steps=steps)
    spec["output"]["print_every"] = steps
    failures, want = [], None
    for engine in dict.fromkeys(["cpu-f64" if every > 1 else "nlist", *engines]):
        out = run(binary, folder, spec, engine)
        failures += [f"{engine}: {d['message'][:300]}" for d in out.get("diagnostics", []) if d["code"] == "engine_check_failed"]
        want = want or out
        if not want.get("ok"):
            # The atoms are too near each other at the start.
            break
        codes = {d["code"] for d in out.get("diagnostics", [])}
        if not out.get("ok"):
            if engine in CPU or not codes <= REFUSED:
                failures.append(f"{engine}: {codes} in the first steps, but the reference has no error")
            continue
        speed = math.sqrt(sum(v * v for s in want["state"] for v in s[3:]) / len(want["state"]))
        error = difference(out, want, 3, want["box"], speed)
        if not error <= 10.0 * LIMITS.get(engine, LIMITS["other"])[1]:
            failures.append(f"{engine}: the velocities after the first steps have an error of {error:.1e}")
    return failures


def rounds(numbers: list[int], engines: list[str], done: Counter) -> Iterator[list[tuple[int, list[str]]]]:
    """The systems and their engines. An engine does not accept all systems. Then it gets more systems, and `done` has the results of each."""
    yield [(k, engines) for k in numbers]
    first = numbers[-1] + 1
    last = first + 3 * len(numbers)
    while first < last and (missing := max(len(numbers) - done[e] for e in engines)) > 0:
        yield [(first + i, [e for e in engines if len(numbers) - done[e] > i]) for i in range(missing)]
        first += missing


def examine(binary: Path, number: int, engines: list[str]) -> tuple[list[str], str, list[str] | None]:
    """The errors of one system, its type, and the engines that accept it. `None` if the start structure is not possible."""
    failures, compared = [], []
    with tempfile.TemporaryDirectory(prefix="rattle_random_") as tmp:
        folder = Path(tmp)
        spec, words = make(number, folder)
        # `nlist` calculates PME each step. Thus the test compares a system with `pme_every` with `cpu-f64`.
        slow = spec.get("electrostatics", {}).get("pme_every", 1) > 1
        want = run(binary, folder, spec, "cpu-f64" if slow else "nlist")
        if not want.get("ok"):
            # The random start structure is not always possible. But the systems in `KNOWN` are.
            if number not in KNOWN:
                if {d["code"] for d in want["diagnostics"]} <= {"overlapping_atoms"}:
                    return [], words, None
                if "too small for the cutoff" in str(want) or "too large for the PME grid" in str(want):
                    return [], words, None
                if "equilibration became unstable" in str(want):
                    return start_forces(binary, folder, spec, engines), words, None
            return [f"the reference gives {want['diagnostics']}"], words, []
        dt = spec["integrator"]["dt"] * spec["integrator"]["steps"]
        speed = math.sqrt(sum(v * v for s in want["state"] for v in s[3:]) / len(want["state"]))
        energy = abs(want["final_pe"]) + want["mean_ke"]
        # The bonds of chains have large forces with opposite signs. Thus the virial is small, but the rounding errors of `f32` are not.
        sizes = [int(k) - 1 for k in re.findall(r"chain of (\d+)", words)]
        counts = [c["count"] for c in spec["system"]["components"] if c["molecule"] != "SOL"]
        bonds = sum(a * b for a, b in zip(sizes, counts)) if sizes else 0
        virial = energy + 0.15 * math.sqrt(2e5 * 0.0083145 * spec["system"]["temperature"] * bonds)
        refused = False
        for engine in [e for e in engines if not (slow and e == "cpu-f64")]:
            out = run(binary, folder, spec, engine)
            if not out.get("ok"):
                codes = {d["code"] for d in out["diagnostics"]}
                refused |= codes <= REFUSED and engine not in CPU
                if engine in CPU or not codes <= REFUSED:
                    failures.append(f"{engine}: {out['diagnostics'][0]['code']}: {out['diagnostics'][0].get('message', '')[:300]}")
                continue
            compared.append(engine)
            low, move = LIMITS.get(engine, LIMITS["other"])
            # The energy of a gas is small, but the rounding errors are those of its molecules.
            low *= 3 if ", gas" in words else 1
            values = {
                "energy": (abs(out["final_pe"] - want["final_pe"]) / energy, low),
                "virial": (abs(out["final_virial"] - want["final_virial"]) / virial, 10 * low),
                "temperature": (abs(out["final_temperature"] / want["final_temperature"] - 1.0), 10 * low),
                "pressure": (abs(out["final_pressure"] - want["final_pressure"]) / (abs(want["final_pressure"]) + 1e3 * (spec["units"] == "real") + 1.0), 30 * low),
                "positions": (difference(out, want, 0, want["box"], speed * dt), move),
                "velocities": (difference(out, want, 3, want["box"], speed), move),
                "box": (max(abs(a / b - 1.0) for a, b in zip(out["box"], want["box"])), 1e-7),
            }
            bad = [f"{k} {v:.1e} (limit {limit:.0e})" for k, (v, limit) in values.items() if not v <= limit]
            if bad:
                failures.append(f"{engine}: {', '.join(bad)}")
        if refused and "auto" not in engines:
            out = run(binary, folder, spec, "auto")
            if not out.get("ok") or not out["backend"].startswith("cpu"):
                failures.append(f"auto: {out.get('backend', out.get('diagnostics'))}")
    return failures, words, compared


def check_systems(binary: Path, numbers: list[int], engines: list[str], threads: int = 4) -> None:
    """Examine all systems and stop with an error if one of them is incorrect."""
    failed = skipped = total = 0
    done = Counter()
    with ThreadPoolExecutor(threads) as pool:
        for work in rounds(numbers, engines, done):
            for (number, _), (failures, words, names) in zip(work, pool.map(lambda w: examine(binary, *w), work)):
                total += 1
                skipped += names is None
                done.update(names or [])
                failed += bool(failures)
                if failures or "-v" in sys.argv:
                    print(f"  system {number} ({words}): {'FAIL' if failures else 'PASS'}", flush=True)
                for text in failures:
                    print(f"    {text}", flush=True)
    if failed:
        raise AssertionError(f"{failed} of {total} random systems failed")
    if skipped > max(2, 0.12 * total):
        raise AssertionError(f"{skipped} of {total} random systems have a start structure that is not possible")
    few = [e for e in engines if done[e] < 0.9 * len(numbers) and len(numbers) > 9]
    if few:
        raise AssertionError(f"{', '.join(few)} did not accept sufficient systems: {dict(done)}")
    counts = ", ".join(f"{done[e]} with {e}" for e in engines)
    print(f"[PASS] {total} random systems ({skipped} not possible): {counts}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--engines", default=",".join(CPU))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("-v", action="store_true")
    args = parser.parse_args()
    os.environ.setdefault("RATTLE_MODELS_DIR", str(ROOT / "models"))
    check_systems(args.binary.resolve(), [*(KNOWN if args.first == 0 else ()), *range(args.first, args.first + args.count)], args.engines.split(","), args.threads)


if __name__ == "__main__":
    main()
