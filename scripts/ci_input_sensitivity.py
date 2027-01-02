#!/usr/bin/env python3
"""Use a different value for each part of some inputs of `rattle`, and remove each line. Each time, the result must be different, or an error.

If the result is the same, `rattle` does not use this part of the input. Then a simulation can be incorrect, and there is no error. `NO_EFFECT`
has the only values without an effect on the physics, with the cause. With the options for the speed, the results must stay the same.

Command: `ci_input_sensitivity.py RATTLE`.
"""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# The values without an effect: the part of the topology, the column (from 0), and the cause.
NO_EFFECT = {
    ("atoms", 2): "number of the residue: only a name",
    ("atoms", 3): "name of the residue: only a name",
    ("atoms", 4): "name of the atom: only a name",
    ("atoms", 5): "number of the charge group: GROMACS also does not use it",
    ("atomtypes", 1): "mass: the value in [ atoms ] replaces it",
    ("atomtypes", 2): "charge: the value in [ atoms ] replaces it",
}
# A small change of these values gives the same grid.
LARGE = {"electrostatics.fourier_spacing": 0.2}
# Options that change only the speed or the output. The results must stay the same.
SAME = {
    "engine.threads": 3,
    "engine.deterministic": True,
    "engine.self_check": False,
    "engine.skin_outer": 0.3,
    "engine.skin_inner": 0.07,
    "output.print_every": 2,
    "analysis.sample_every": 2,
    "analysis.pressure_tensor": True,
}
# The sum of the PME forces is not fully zero. Thus the removal of the total momentum has a small effect.
SMALL = {"integrator.comm_every": 6}
LJ = """[ defaults ]
1 3
[ atomtypes ]
A 1.0 0.0 A 1.0 1.0
B 2.0 0.0 A 0.9 0.7
C 1.0 0.0 A 1.1 0.5
[ nonbond_params ]
A B 1 1.02 0.6
[ moleculetype ]
ABB 3
[ atoms ]
1 A 1 ABB A1 1 0.0 1.5
2 B 1 ABB B1 1 0.0 2.5
3 B 1 ABB B2 1 0.0 2.0
[ bonds ]
1 2 1 1.05 300.0
1 3 1 1.07 320.0
[ angles ]
2 1 3 1 105.0 50.0
[ exclusions ]
1 2 3
2 3
[ moleculetype ]
C 1
[ atoms ]
1 C 1 C C 1 0.0 1.0
"""
# A chain of 5 atoms with each type of a dihedral angle. The pair 1 4 comes from `gen-pairs`, the pair 2 5 from `[ pairtypes ]`, and the pair 1 5 has its values.
CHAIN = """[ defaults ]
1 2 yes 0.5 0.8333
[ atomtypes ]
CA 15.0 0.0 A 0.375 0.8
CB 14.0 0.0 A 0.39 0.4
OC 16.0 0.0 A 0.30 0.7
[ pairtypes ]
CB OC 1 0.31 0.25
[ moleculetype ]
CHN 3
[ atoms ]
1 CA 1 CHN C1 1 0.15 15.0
2 CB 1 CHN C2 1 -0.05 14.0
3 CB 1 CHN C3 1 0.10 14.0
4 CB 1 CHN C4 1 0.20 14.0
5 OC 1 CHN O5 1 -0.40 16.0
[ bonds ]
1 2 1 0.153 200000.0
2 3 1 0.153 220000.0
3 4 1 0.154 210000.0
[ constraints ]
4 5 1 0.143
[ angles ]
1 2 3 1 112.0 500.0
2 3 4 1 113.0 510.0
3 4 5 1 109.0 420.0
[ dihedrals ]
1 2 3 4 9 10.0 3.5 3
1 2 3 4 9 180.0 -1.2 2
1 2 3 4 3 1.0 2.0 -1.5 -2.0 0.7 0.4
2 3 4 5 5 2.0 -1.0 1.5 0.5
2 3 4 5 2 170.0 9.0
2 3 4 5 1 0.0 1.5 1
[ pairs ]
1 4 1
2 5 1
1 5 1 0.33 0.3
"""
WATER = {
    "units": "real",
    "engine": {"backend": "cpu-f64", "threads": 1},
    "forcefield": {"potential": "lj-cut", "cutoff": 0.85, "include": ["top.itp"]},
    "electrostatics": {"method": "pme", "rtol": 1e-5, "fourier_spacing": 0.12, "coulomb_const": 138.935458},
    "system": {"density": 0.99, "temperature": 300.0, "seed": 7, "components": [{"molecule": "SOL", "count": 220}]},
    "integrator": {"dt": 0.001, "steps": 12, "equil_steps": 20, "equil_tau": 0.1, "comm_every": 4},
    "output": {"print_every": 12},
}


def cases() -> dict[str, tuple[dict, str]]:
    """The inputs. Together they use all parts of a topology and all options for the physics."""
    model = lambda name: (ROOT / "models" / f"{name}.itp").read_text(encoding="utf-8")  # noqa: E731
    salt = copy.deepcopy(WATER)
    salt["system"]["components"] = [{"molecule": "SOL", "count": 220}, {"molecule": "NA", "count": 6}, {"molecule": "CL", "count": 6}]
    salt["integrator"]["thermostat"] = {"type": "csvr", "temperature": 310.0, "tau": 0.05, "every": 4}
    flexible = copy.deepcopy(WATER)
    flexible["integrator"]["dt"] = 0.0005
    flexible["electrostatics"]["pme_every"] = 2
    two = copy.deepcopy(WATER)
    two["engine"]["backend"] = "cpu-f32"
    two["integrator"].update(type="two-stage", **{"lambda": 0.2})
    atoms = {
        "units": "lj",
        "engine": {"backend": "cpu-f64", "threads": 1},
        "forcefield": {"potential": "lj-cut", "cutoff": 2.5, "include": ["top.itp"], "pairs": [{"a": "B", "b": "C", "sigma": 0.97, "epsilon": 0.9}]},
        "system": {"box": [14.0, 15.0, 16.0], "temperature": 1.0, "seed": 7, "components": [{"molecule": "ABB", "count": 120}, {"molecule": "C", "count": 150}]},
        "integrator": {"dt": 0.002, "steps": 12, "comm_every": 4},
        "output": {"print_every": 12},
    }
    chain = copy.deepcopy(WATER)
    chain["system"] = {"box": [4.2, 4.3, 4.4], "temperature": 300.0, "seed": 7, "components": [{"molecule": "CHN", "count": 60}]}
    chain["system"]["mc_sweeps"] = 2
    chain["forcefield"]["constraints"] = "none"
    chain["integrator"]["dt"] = 0.0005
    return {
        "chain molecules": (chain, CHAIN),
        "salt water": (salt, model("tip4p2005") + model("madrid2019_nacl")),
        "flexible water": (flexible, model("spcfw")),
        "two-stage water": (two, model("spce")),
        "molecules in LJ units": (atoms, LJ),
    }


def run(binary: Path, folder: Path, spec: dict, topology: str) -> tuple | str:
    """The values that show the physics of a simulation, or the code of the error."""
    with tempfile.TemporaryDirectory(dir=folder) as here:
        (Path(here) / "top.itp").write_text(topology, encoding="utf-8")
        (Path(here) / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
        proc = subprocess.run([str(binary), "run", "spec.json", "--json"], cwd=here, capture_output=True, text=True, timeout=120)
    try:
        out = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return f"no JSON: {proc.stderr[-200:]}"
    if not out.get("ok"):
        return "error: " + ", ".join(d["code"] for d in out["diagnostics"])
    return tuple(out[k] for k in ("n_dof", "e0", "final_pe", "final_virial", "final_temperature", "final_pressure"))


def same(a: tuple | str, b: tuple | str, tol: float) -> bool:
    if isinstance(a, str) or isinstance(b, str):
        return a == b
    return all(abs(x - y) <= tol * (abs(x) + abs(y)) for x, y in zip(a, b))


def other(word: str) -> str:
    """A different value of the same type."""
    try:
        return str(int(word) + 1)
    except ValueError:
        pass
    try:
        x = float(word)
        return repr(x * 1.05 if x else 0.05)
    except ValueError:
        return word + "x"


def topology_changes(text: str) -> list[tuple[str, str, bool]]:
    """All topologies with one difference: its name, the topology, and `True` if it must have an effect."""
    lines, section, changes = text.splitlines(), "", []
    for i, line in enumerate(lines):
        words = line.split(";")[0].split()
        if not words:
            continue
        before, after = lines[:i], lines[i + 1 :]
        # Two lines have each pair, and `nrexcl` also removes it. `without_exclusions` examines them together.
        effect = section != "exclusions"
        if words[0] == "[":
            section = words[1]
            changes.append((f"section name [ {section} ] in line {i + 1}", "\n".join([*before, f"[ {section}x ]", *after]), True))
            continue
        changes.append((f"[ {section} ] without line {i + 1}", "\n".join([*before, *after]), effect))
        for k, word in enumerate(words):
            new = " ".join([*words[:k], other(word), *words[k + 1 :]])
            # Without an energy, the radius of an atom type has no effect.
            no_radius = section == "atomtypes" and k == 4 and float(words[5]) == 0.0
            if section == "moleculetype" and k == 1 or section == "exclusions" or no_radius:
                continue
            changes.append((f"[ {section} ] line {i + 1}: {word} -> {other(word)} in `{' '.join(words)}`", "\n".join([*before, new, *after]), (section, k) not in NO_EFFECT))
    # Rigid water has no forces between its atoms, thus [ exclusions ] has no effect there.
    if "[ settles ]" not in text:
        changes.append(("no exclusions", without_exclusions(text), True))
    return changes


def without_exclusions(text: str) -> str:
    """The topology without [ exclusions ], and with `nrexcl` = 0."""
    out, section = [], ""
    for line in text.splitlines():
        words = line.split(";")[0].split()
        if words and words[0] == "[":
            section = words[1]
        elif words and section == "exclusions":
            continue
        elif words and section == "moleculetype":
            line = f"{words[0]} 0"
        out.append(line)
    return "\n".join(out)


def spec_changes(spec: dict) -> list[tuple[str, dict, bool]]:
    """All specifications with one change."""
    changes = []

    def visit(node: object, path: list) -> None:
        if isinstance(node, dict):
            for key in node:
                visit(node[key], [*path, key])
            return
        if isinstance(node, list):
            for k, item in enumerate(node):
                visit(item, [*path, k])
            return
        name = ".".join(map(str, path))
        if name in ("engine.backend", *SAME, *SMALL):
            return
        value: object = LARGE[name] if name in LARGE else (not node) if isinstance(node, bool) else json.loads(other(json.dumps(node))) if isinstance(node, (int, float)) else f"{node}x"
        new = copy.deepcopy(spec)
        place = new
        for key in path[:-1]:
            place = place[key]
        place[path[-1]] = value
        changes.append((f"{name}: {node} -> {value}", new, True))

    visit(spec, [])
    for name, value in {**SAME, **SMALL}.items():
        section, key = name.split(".")
        new = copy.deepcopy(spec)
        new.setdefault(section, {})[key] = value
        if name == "analysis.pressure_tensor":
            new["analysis"]["sample_every"] = 2
        changes.append((f"{name} = {value}", new, False))
    return changes


def check_sensitivity(binary: Path, threads: int = 4) -> None:
    """Examine all differences of all inputs, and stop with an error if one of them has an incorrect effect."""
    failed, n = [], 0
    with tempfile.TemporaryDirectory(prefix="rattle_input_") as tmp, ThreadPoolExecutor(threads) as pool:
        for title, (spec, topology) in cases().items():
            want = run(binary, Path(tmp), spec, topology)
            if isinstance(want, str):
                raise AssertionError(f"{title}: {want}")
            tol = 1e-4 if spec["engine"]["backend"] == "cpu-f32" else 1e-9
            work = [(text, spec, top, effect) for text, top, effect in topology_changes(topology)]
            work += [(text, new, topology, effect) for text, new, effect in spec_changes(spec)]
            for (text, _, _, effect), got in zip(work, pool.map(lambda w: run(binary, Path(tmp), w[1], w[2]), work)):
                n += 1
                # A different value must have an effect or give an error. An option for the speed must not have an effect.
                limit = max(tol, 1e-5) if text.startswith(tuple(SMALL)) else tol
                good = not same(want, got, 1e-12) if effect else same(want, got, limit)
                good &= not str(got).startswith("no JSON")
                if not good:
                    failed.append(f"{title}: {text}: {'no effect' if effect else got}")
    for text in failed:
        print(f"  {text}")
    if failed:
        raise AssertionError(f"{len(failed)} of {n} changes of an input have an incorrect effect")
    print(f"[PASS] {n} changes of an input: each one changes the result or gives an error, and the options for the speed change nothing")


if __name__ == "__main__":
    os.environ.setdefault("RATTLE_MODELS_DIR", str(ROOT / "models"))
    check_sensitivity(Path(sys.argv[1]).resolve(), 8)
