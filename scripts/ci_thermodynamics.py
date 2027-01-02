#!/usr/bin/env python3
"""Examine the laws of thermodynamics for each engine, and some systems with a known result.

- `ideal gas`: without forces, `P V` is 2/3 of the kinetic energy in each step.
- `barostat`: the volume of a gas without forces has its known distribution, and the pressure from the forces is that of the barostat.
- `rigid gas`: the same for the centers of molecules with a constant bond.
- `lattice energy`: the energy of a NaCl lattice agrees with the Madelung number.
- `zeroth law`: after some time, atoms with different masses have the same temperature.
- `first law`: the change of the energy is the heat from the thermostat.
- `second law`: the heat goes from the hot atoms to the cold atoms, and the entropy source has the correct value.
- `cycle`: the balance of the entropy (Clausius). A system becomes hot and then cold again. The sum of `Q / T` is below zero.
- `droplet`: the momentum, the angular momentum and the number of atoms of a free droplet are constant.
- `velocities`: the velocities have the distribution of Maxwell and Boltzmann.
- `virial gas`: the energy and the pressure of a gas with a low density agree with the integrals for two atoms.
- `heat capacity`: the fluctuations of the energy agree with its change with the temperature.
- `Boltzmann`: the distribution of the energy at one temperature, divided by that at a different temperature, is
  `exp(-E (1 / T_1 - 1 / T_2))`. The potential energy has no effect on the kinetic energy.
- `energy and pressure`: `dU/dV = T dP/dT - P` at a constant temperature.
- `Gibbs-Duhem`: the theorem of Euler for a large system. The chemical potential from test insertions agrees with the pressure.
- `stability`: the energy increases with the temperature, and the pressure decreases with the volume.
- `Monte Carlo`: the start positions of `mc_sweeps` have the same mean energy as molecular dynamics, for atoms and for rigid molecules.
- `solid`: at a low temperature, each movement of an atom in a lattice has the potential energy `T / 2`.

Each test uses only energies, pressures and velocities. No different engine is necessary.

Command: `ci_thermodynamics.py RATTLE [cpu-f32,cuda]`.
"""

from __future__ import annotations

import json
import math
import random
import statistics
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CUTOFF = 2.5
# The largest permitted difference of a mean value, in standard errors. If it is larger, a new simulation must agree.
SIGMAS = 3.5


def topology(atoms: dict[str, tuple[float, float, float, float]]) -> str:
    """One molecule type for each atom: its mass, charge, sigma and epsilon."""
    text = "[ atomtypes ]\n" + "".join(f"{a} 1.0 0.0 A {s} {e}\n" for a, (_, _, s, e) in atoms.items())
    return text + "".join(f"[ moleculetype ]\n{a} 1\n[ atoms ]\n1 {a} 1 {a} {a} 1 {q} {m}\n" for a, (m, q, _, _) in atoms.items())


def structure(box: list[float], names: list[str], r: list[list[float]], v: list[list[float]] | None = None) -> str:
    """An extended XYZ file."""
    kind = "species:S:1:pos:R:3" + (":vel:R:3" if v else "")
    lines = [str(len(r)), f'Lattice="{box[0]} 0 0 0 {box[1]} 0 0 0 {box[2]}" Properties={kind}']
    for i, a in enumerate(r):
        lines.append(" ".join([names[i], *(f"{x:.9f}" for x in a), *(f"{x:.9f}" for x in (v[i] if v else ()))]))
    return "\n".join(lines) + "\n"


class Engine:
    """One engine of `rattle`, and the directory for its files."""

    def __init__(self, binary: Path, name: str, folder: Path) -> None:
        self.binary, self.name, self.folder = binary, name, folder

    def run(self, title: str, top: str, parts: list[tuple[str, int]], steps: int, every: int, dt: float = 0.004, start: str = "", **more: object) -> tuple[dict, list[list[float]], Path]:
        """The output, the rows of the log (step, t, KE, PE, E, T, P), and the directory with the files."""
        here = self.folder / title.replace(" ", "_")
        here.mkdir(exist_ok=True)
        (here / "top.itp").write_text(top, encoding="utf-8")
        system: dict = {"temperature": more.get("temperature", 1.0), "seed": more.get("seed", 1), "components": [{"molecule": a, "count": n} for a, n in parts]}
        if start:
            (here / "start.extxyz").write_text(start, encoding="utf-8")
            system["structure"] = "start.extxyz"
        else:
            system["density"] = more["density"]
        if "sweeps" in more:
            system["mc_sweeps"] = more["sweeps"]
        spec = {
            "units": "lj",
            "engine": {"backend": self.name, "threads": 1},
            "forcefield": {"potential": "lj-cut", "cutoff": more.get("cutoff", CUTOFF), "include": ["top.itp"]},
            "system": system,
            "integrator": {"dt": dt, "steps": steps, "equil_steps": more.get("equil", 0), "comm_every": more.get("comm", 100)},
            "output": {"print_every": every, **({"write_final": "final.state"} if more.get("final") else {}), **({"trajectory": "path.extxyz", "trajectory_every": more["frames"]} if "frames" in more else {})},
        }
        if "bath" in more:
            spec["integrator"]["thermostat"] = {"type": "csvr", "temperature": more["bath"], "tau": more.get("tau", 0.2), "every": 10}
        if "pressure" in more:
            spec["integrator"]["barostat"] = {"type": "monte-carlo", "pressure": more["pressure"], "every": more["moves"]}
        if "widom" in more:
            spec["analysis"] = {"widom": more["widom"], "sample_every": 100, "out": "analysis.json"}
        if "electrostatics" in more:
            spec["electrostatics"] = more["electrostatics"]
        (here / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
        words = [str(self.binary), "run", "spec.json"]
        done = subprocess.run(words, cwd=here, capture_output=True, text=True, timeout=900)
        if done.returncode != 0:
            raise AssertionError(f"{self.name}, {title}: {(done.stderr or done.stdout)[-400:]}")
        rows = [[float(x) for x in line.split()] for line in done.stdout.splitlines() if line.split() and line.split()[0].isdigit()]
        line = next((x for x in done.stdout.splitlines() if x.startswith("# heat")), ": 0")
        out = {"text": done.stdout, "heat": float(line.split(":")[1])}
        return out, rows, here


def mean(values: list[float], blocks: int = 20) -> tuple[float, float]:
    """The mean and its standard error from the means of blocks."""
    k = len(values) // blocks
    means = [statistics.fmean(values[i * k : (i + 1) * k]) for i in range(blocks)]
    return statistics.fmean(means), statistics.stdev(means) / math.sqrt(blocks)


def frames(path: Path) -> list[tuple[list[list[float]], list[list[float]]]]:
    """The positions and velocities of all frames."""
    lines, out, i = path.read_text(encoding="utf-8").splitlines(), [], 0
    while i < len(lines):
        n = int(lines[i])
        rows = [[float(x) for x in line.split()[1:7]] for line in lines[i + 2 : i + 2 + n]]
        out.append(([a[:3] for a in rows], [a[3:] for a in rows]))
        i += n + 2
    return out


def pair_integral(f, temperature: float) -> float:
    """The integral of `f(u, r u', exp(-u / T))` along all distances of two LJ atoms, with the potential of the engines."""
    shift = 4.0 * (CUTOFF**-12 - CUTOFF**-6)
    n, total = 200_000, 0.0
    for k in range(n):
        r = (k + 0.5) * CUTOFF / n
        if r < 0.3:
            continue
        s6 = r**-6
        u, w = 4.0 * (s6 * s6 - s6) - shift, -24.0 * (2.0 * s6 * s6 - s6)
        total += f(u, w, math.exp(-min(u / temperature, 700.0))) * 4.0 * math.pi * r * r * CUTOFF / n
    return total


ARGON = topology({"A": (1.0, 0.0, 1.0, 1.0)})


def ideal_gas(e: Engine, seed: int) -> list[tuple]:
    n, density = 500, 0.3
    _, rows, _ = e.run("ideal gas", topology({"A": (1.0, 0.0, 1.0, 0.0)}), [("A", n)], 200, 50, density=density, seed=seed)
    # A system with a topology uses the kinetic energy for the pressure, as GROMACS. This is `N - 1` times the temperature, not `N` times.
    ratio = [x[6] * n / density / (2.0 / 3.0 * x[2]) for x in rows]
    return [("ideal gas", "P V / (2/3 kinetic energy)", max(ratio, key=lambda y: abs(y - 1.0)), 1.0, 1e-5)]


def rigid_gas(e: Engine, seed: int) -> list[tuple]:
    density = 0.3
    # Molecules of two atoms with a constant distance and no forces. Each one keeps the velocity of its center. Thus `P V` is 2/3 of the
    # kinetic energy of the centers in each step, also for a large time step. The constraint forces in the half steps must be correct for
    # this result. The temperature is high because the log shows only four numbers after the point.
    lines = ["[ atomtypes ]", "A 1.0 0.0 A 1.0 0.0", "[ moleculetype ]", "M 3", "[ atoms ]", "1 A 1 M A1 1 0.0 1.0", "2 A 1 M A2 2 0.0 3.0", "[ constraints ]", "1 2 1 0.9"]
    _, rows, here = e.run("rigid gas", "\n".join(lines) + "\n", [("M", 200)], 300, 25, dt=2e-4, density=density, temperature=1e4, seed=seed, final=True)
    v = [[float(x) for x in line.split()[3:6]] for line in (here / "final.state").read_text(encoding="utf-8").splitlines()[1:]]
    centers = sum((v[k][d] + 3.0 * v[k + 1][d]) ** 2 / 8.0 for k in range(0, 400, 2) for d in range(3))
    ratio = [x[6] * 400 / density / (2.0 / 3.0 * centers) for x in rows]
    return [("ideal gas", "P V of rigid molecules / (2/3 kinetic energy)", max(ratio, key=lambda y: abs(y - 1.0)), 1.0, 1e-5)]


def lattice_energy(e: Engine, seed: int) -> list[tuple]:
    k, a = 8, 1.5
    places = [(x, y, z) for x in range(k) for y in range(k) for z in range(k)]
    first = [p for p in places if sum(p) % 2 == 0]
    second = [p for p in places if sum(p) % 2 == 1]
    r = [[a * (x + 0.25) for x in p] for p in first + second]
    names = ["A"] * len(first) + ["B"] * len(second)
    top = topology({"A": (1.0, 1.0, 1.0, 0.0), "B": (1.0, -1.0, 1.0, 0.0)})
    pme = {"method": "pme", "coulomb_const": 1.0, "rtol": 1e-6, "fourier_spacing": 0.3}
    _, rows, _ = e.run("lattice", top, [("A", len(first)), ("B", len(second))], 0, 1, start=structure([k * a] * 3, names, r), cutoff=5.0, electrostatics=pme, seed=seed)
    # The energy of one ion is the Madelung number divided by two times the distance.
    return [("lattice energy", "Madelung constant", -2.0 * rows[0][3] * a / len(r), 1.747564594633, 3e-4)]


def heat_flow(e: Engine, seed: int) -> list[tuple]:
    """Light and hot atoms together with heavy and cold atoms."""
    r = random.Random(seed)
    masses = {"A": 1.0, "B": 20.0}
    top = topology({k: (m, 0.0, 1.0, 1.0) for k, m in masses.items()})
    half, hot, cold = 700, 2.2, 0.8
    parts = [("A", half), ("B", half)]
    _, _, here = e.run("mixing", top, parts, 3000, 3000, density=0.6, bath=1.5, equil=300, frames=3000, temperature=1.5, seed=seed)
    place = frames(here / "path.extxyz")[-1][0]
    side = (2 * half / 0.6) ** (1.0 / 3.0)
    names = ["A"] * half + ["B"] * half
    v = [[r.gauss(0.0, math.sqrt((hot if k == "A" else cold) / masses[k])) for _ in range(3)] for k in names]
    momentum = [sum(masses[k] * u[x] for k, u in zip(names, v)) / sum(masses[k] for k in names) for x in range(3)]
    v = [[u[x] - momentum[x] for x in range(3)] for u in v]
    _, rows, here = e.run("heat flow", top, parts, 20000, 100, start=structure([side] * 3, names, place, v), frames=100, seed=seed)
    temperature = lambda u, k: masses[k] * statistics.fmean(x * x for a, b in zip(names, u) if a == k for x in b)  # noqa: E731
    path = [(temperature(u, "A"), temperature(u, "B")) for _, u in frames(here / "path.extxyz")]
    # The heat goes from the hot atoms to the cold atoms. This is clear only while the difference is much larger than its fluctuations.
    large = [(a, b) for a, b in zip(path, path[1:]) if a[0] - a[1] > 0.35]
    wrong = sum(b[1] < a[1] - 0.06 for a, b in large)
    entropy = lambda p: 1.5 * half * (math.log(p[0]) + math.log(p[1]))  # noqa: E731
    a, b = (mean([p[k] for p in path[60:]], 10) for k in (0, 1))
    speeds = [x * math.sqrt(masses[k]) for _, u in frames(here / "path.extxyz")[60::20] for k, w in zip(names, u) for x in w]
    square = statistics.fmean(x * x for x in speeds)
    fourth = statistics.fmean(x**4 for x in speeds) / (3.0 * square * square)
    drift = max(abs(x[4] - rows[0][4]) for x in rows) / (3.0 * half)
    # The positions are those of the mean temperature. Thus the last temperature is approximately the mean of the two first temperatures.
    # The heat between the atoms gives the entropy source: the integral of `dQ (1 / T_cold - 1 / T_hot)`. A small part of the heat goes
    # to the potential energy, and `dU / T` is the entropy of this part.
    first = (temperature(v, "A"), temperature(v, "B"))
    middle = 0.5 * (first[0] + first[1])
    potential = statistics.fmean(x[3] for x in rows[len(rows) // 3 :]) - rows[0][3]
    source = 0.75 * math.log(a[0] * b[0] / (first[0] * first[1])) + potential / (2 * half * middle)
    exact = 0.75 * math.log(middle * middle / (first[0] * first[1]))
    return [
        ("second law", "parts of the path with heat from cold to hot", float(wrong), 0.0, 0.5 if large else -1.0),
        ("second law", "change of the entropy for each atom (above 0)", min(0.0, entropy(path[-1]) - entropy((hot, cold))), 0.0, 1e-9),
        ("second law", "entropy source for each atom", source, exact, 0.01),
        ("zeroth law", "T(light) - T(heavy)", a[0] - b[0], 0.0, SIGMAS * math.hypot(a[1], b[1])),
        ("first law", "change of the total energy without heat", drift, 0.0, 2e-3),
        ("velocities", "<v^4> / (3 <v^2>^2)", fourth, 1.0, SIGMAS * math.sqrt(24.0 / len(speeds)) + 1e-3),
    ]


def heating(e: Engine, seed: int) -> list[tuple]:
    """A thermostat with a higher temperature. The last line of the log has the energy without the heat."""
    n = 800
    out, rows, _ = e.run("heating", ARGON, [("A", n)], 5000, 100, density=0.7, equil=500, bath=2.0, seed=seed)
    heat = (rows[-1][4] - rows[0][4]) / n
    error = float(out["text"].split("max|dE/E0|=")[1].split()[0]) * max(1.0, abs(rows[0][4])) / n
    return [("first law", "energy minus heat, relative to the heat", error / heat, 0.0, 5e-3)]


def cycle(e: Engine, seed: int) -> list[tuple]:
    """Increase the temperature with the thermostat, and decrease it again. The thermostat gives the value of the heat."""
    n, cold, hot = 800, 0.9, 1.7
    heat, rows, steps = [], [], 25_000
    _, first, here = e.run("cycle 0", ARGON, [("A", n)], steps, 50, density=0.7, equil=1000, bath=cold, temperature=cold, seed=seed, frames=steps)
    rows.append(first)
    for k, bath in enumerate((hot, cold)):
        place, speed = frames(here / "path.extxyz")[-1]
        side = (n / 0.7) ** (1.0 / 3.0)
        start = structure([side] * 3, ["A"] * n, place, speed)
        out, log, here = e.run(f"cycle {k + 1}", ARGON, [("A", n)], steps, 50, start=start, bath=bath, seed=seed + k, frames=steps)
        heat.append(out["heat"])
        rows.append(log)
    energy = [mean([x[4] / n for x in log[len(log) // 3 :]], 10) for log in rows]
    total = (heat[0] / hot + heat[1] / cold) / n
    # Without work, the heat is the change of the energy.
    want = ((rows[1][-1][4] - rows[1][0][4]) / hot + (rows[2][-1][4] - rows[2][0][4]) / cold) / n
    back = energy[2][0] - energy[0][0]
    return [
        ("cycle", "sum of Q / T for each atom", total, want, 1e-2),
        ("cycle", "positive part of this sum (Clausius)", max(0.0, total), 0.0, 1e-9),
        ("cycle", "energy for each atom after the cycle", back, 0.0, SIGMAS * math.hypot(energy[2][1], energy[0][1]) + 2e-3),
    ]


def droplet(e: Engine, seed: int) -> list[tuple]:
    """A cold droplet that turns and moves in a large empty box."""
    r = random.Random(seed)
    k, a, side, turn, wind = 6, 1.6, 30.0, 0.15, (0.2, -0.1, 0.05)
    basis = ((0.0, 0.0, 0.0), (0.5, 0.5, 0.0), (0.5, 0.0, 0.5), (0.0, 0.5, 0.5))
    place = [[a * (c + b - 0.5 * k) for c, b in zip((x, y, z), s)] for x in range(k) for y in range(k) for z in range(k) for s in basis]
    place = [q for q in place if sum(x * x for x in q) < 16.0]
    n = len(place)
    v = [[r.gauss(0.0, 0.45) + w for w in wind] for _ in place]
    v = [[u[0] - turn * q[1], u[1] + turn * q[0], u[2]] for u, q in zip(v, place)]
    start = structure([side] * 3, ["A"] * n, [[x + 0.5 * side for x in q] for q in place], v)
    _, _, here = e.run("droplet", ARGON, [("A", n)], 6000, 6000, start=start, frames=500, comm=0, seed=seed)
    path = [(place, v)]
    for q, u in frames(here / "path.extxyz"):
        # The periodic image that is nearest to the last position.
        old = path[-1][0]
        path.append(([[b + (x - 0.5 * side - b) - side * round((x - 0.5 * side - b) / side) for x, b in zip(c, d)] for c, d in zip(q, old)], u))

    def amounts(state: tuple) -> tuple[list[float], list[float]]:
        q, u = state
        linear = [sum(w[x] for w in u) / n for x in range(3)]
        spin = [sum(c[x - 2] * w[x - 1] - c[x - 1] * w[x - 2] for c, w in zip(q, u)) / n for x in range(3)]
        return linear, spin

    base = amounts(path[0])
    far = lambda a, b: math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)) / sum(y * y for y in b))  # noqa: E731
    linear = max(far(amounts(p)[0], base[0]) for p in path[1:])
    spin = max(far(amounts(p)[1], base[1]) for p in path[1:])
    atoms = max(abs(len(p[0]) - n) for p in path[1:])
    return [
        ("droplet", "change of the number of atoms", float(atoms), 0.0, 0.5),
        ("droplet", "change of the momentum (relative)", linear, 0.0, 1e-4),
        ("droplet", "change of the angular momentum (relative)", spin, 0.0, 1e-3),
    ]


def virial_gas(e: Engine, seed: int) -> list[tuple]:
    n, density, t = 1500, 0.02, 1.6
    _, rows, _ = e.run("gas", ARGON, [("A", n)], 150_000, 50, density=density, equil=3000, bath=t, temperature=t, seed=seed, dt=0.005)
    rows = rows[200:]
    # The integrals are for a very low density. At this density, the difference is approximately 2 %.
    u, du = mean([x[3] / n for x in rows])
    w, dw = mean([(x[6] / (density * x[5]) - 1.0) / density for x in rows])
    want_u = 0.5 * density * pair_integral(lambda u, _, b: u * b, t)
    want_b = -pair_integral(lambda _, w, b: w * b, t) / (6.0 * t)
    return [
        ("virial gas", "energy for each atom", u, want_u, SIGMAS * du + 0.03 * abs(want_u)),
        ("virial gas", "second virial coefficient", w, want_b, SIGMAS * dw + 0.05 * abs(want_b)),
    ]


def gibbs_duhem(e: Engine, seed: int) -> list[tuple]:
    """`d mu = v dP`: the pressure at all densities below gives the chemical potential, and test insertions give it without the pressure."""
    n, t, step = 1000, 2.0, 0.075
    # `(P / (rho T) - 1) / rho`. At zero density, this is the integral for two atoms.
    terms = [(-pair_integral(lambda _, w, b: w * b, t) / (6.0 * t), 0.0)]
    for k in range(1, 5):
        rho = k * step
        more = {"widom": 2000} if k == 4 else {}
        out, rows, here = e.run(f"density {k}", ARGON, [("A", n)], 60_000, 50, density=rho, equil=1000, bath=t, temperature=t, seed=seed, **more)
        terms.append(mean([(x[6] / (rho * x[5]) - 1.0) / rho for x in rows[200:]]))
    weights = (1.0, 4.0, 2.0, 4.0, 1.0)
    integral = step / 3.0 * sum(w * x[0] for w, x in zip(weights, terms))
    noise = step / 3.0 * math.sqrt(sum((w * x[1]) ** 2 for w, x in zip(weights, terms)))
    want = terms[4][0] * 4 * step + integral
    boltzmann, error = json.loads((here / "analysis.json").read_text(encoding="utf-8"))["widom"]["boltzmann"]
    limit = SIGMAS * math.hypot(error / boltzmann, noise + 4 * step * terms[4][1]) + 5e-3
    return [("Gibbs-Duhem", "excess chemical potential / T", -math.log(boltzmann), want, limit)]


def log_ratio(hot: list[float], cold: list[float]) -> float:
    """The slope of `ln(p_hot(u) / p_cold(u))`: the value that agrees best with these energies."""
    middle, width = statistics.fmean([*hot, *cold]), statistics.pstdev([*hot, *cold])
    points = [((u - middle) / width, 1.0) for u in hot] + [((u - middle) / width, 0.0) for u in cold]
    a = b = 0.0
    for _ in range(12):
        g0 = g1 = h00 = h01 = h11 = 0.0
        for x, y in points:
            p = 1.0 / (1.0 + math.exp(-(a + b * x)))
            q = p * (1.0 - p)
            g0, g1, h00, h01, h11 = g0 + y - p, g1 + (y - p) * x, h00 + q, h01 + q * x, h11 + q * x * x
        d = h00 * h11 - h01 * h01
        a, b = a + (h11 * g0 - h01 * g1) / d, b + (h00 * g1 - h01 * g0) / d
    return b / width


def without_blocks(f, parts: list[list], blocks: int = 10) -> tuple[float, float]:
    """`f` of all values, and its standard error from the results without one of the blocks."""
    cut = lambda p, j: p[: j * len(p) // blocks] + p[(j + 1) * len(p) // blocks :]  # noqa: E731
    values = [f(*(cut(p, j) for p in parts)) for j in range(blocks)]
    return f(*parts), math.sqrt((blocks - 1) * statistics.pvariance(values))


def response(e: Engine, seed: int) -> list[tuple]:
    """Five states near one state of the liquid."""
    n, t, dt, density, dv = 500, 1.4, 0.1, 0.7, 0.04
    states = {"middle": (t, density), "hot": (t + dt, density), "cold": (t - dt, density), "large": (t, density / (1 + dv)), "small": (t, density / (1 - dv))}
    u, p, rows, path = {}, {}, [], {}
    for name, (temperature, rho) in states.items():
        _, r, _ = e.run(f"state {name}", ARGON, [("A", n)], 120_000, 20, density=rho, equil=1000, bath=temperature, temperature=temperature, seed=seed)
        r = r[300:]
        rows = r if name == "middle" else rows
        u[name], p[name] = mean([x[3] for x in r]), mean([x[6] for x in r])
        path[name] = [(x[2], x[3]) for x in r[::4]]
    middle = statistics.fmean(x[3] for x in rows)
    c, dc = mean([(x[3] - middle) ** 2 / (t * t * n) for x in rows])
    slope = (u["hot"][0] - u["cold"][0]) / (2 * dt * n)
    dslope = math.hypot(u["hot"][1], u["cold"][1]) / (2 * dt * n)
    volume = n / density
    left = (u["large"][0] - u["small"][0]) / (2 * dv * volume)
    right = t * (p["hot"][0] - p["cold"][0]) / (2 * dt) - p["middle"][0]
    error = math.sqrt((u["large"][1] ** 2 + u["small"][1] ** 2) / (2 * dv * volume) ** 2 + (t / (2 * dt)) ** 2 * (p["hot"][1] ** 2 + p["cold"][1] ** 2) + p["middle"][1] ** 2)
    # The slopes for the two pairs of temperatures, each divided by its correct value.
    pairs = (("middle", "cold"), ("hot", "middle"))
    slopes = [without_blocks(log_ratio, [[x[1] for x in path[k]] for k in pair]) for pair in pairs]
    exact = [1.0 / states[b][0] - 1.0 / states[a][0] for a, b in pairs]
    ratio = statistics.fmean(s[0] / w for s, w in zip(slopes, exact))
    dratio = 0.5 * math.hypot(*(s[1] / w for s, w in zip(slopes, exact)))
    together, dtogether = without_blocks(lambda x: statistics.correlation(*zip(*x)), [path["middle"]])
    return [
        ("heat capacity", "var(U) / T^2 and dU/dT", c, slope, SIGMAS * math.hypot(dc, dslope) + 0.03 * slope),
        ("Boltzmann", "slope of ln(p_hot / p_cold) / (1/T_1 - 1/T_2)", ratio, 1.0, SIGMAS * dratio + 0.02),
        ("Boltzmann", "correlation of kinetic and potential energy", together, 0.0, SIGMAS * dtogether + 0.02),
        ("stability", "negative part of dU/dT and -dP/dV", min(0.0, slope, p["small"][0] - p["large"][0]), 0.0, 1e-9),
        ("energy and pressure", "dU/dV and T dP/dT - P", left, right, SIGMAS * error + 0.03 * abs(right)),
    ]


def solid(e: Engine, seed: int) -> list[tuple]:
    k, density, t = 5, 1.05, 0.02
    side = k * (4.0 / density) ** (1.0 / 3.0)
    basis = ((0.25, 0.25, 0.25), (0.75, 0.75, 0.25), (0.75, 0.25, 0.75), (0.25, 0.75, 0.75))
    r = [[(c + b) * side / k for c, b in zip((x, y, z), s)] for x in range(k) for y in range(k) for z in range(k) for s in basis]
    n = len(r)
    start = structure([side] * 3, ["A"] * n, r)
    _, rows, _ = e.run("solid", ARGON, [("A", n)], 60_000, 20, start=start, temperature=t, bath=t, seed=seed)
    u, du = mean([x[3] for x in rows[300:]])
    return [("solid", "potential energy / (3/2 (N - 1) T)", (u - rows[0][3]) / (1.5 * (n - 1) * t), 1.0, SIGMAS * du / (1.5 * n * t) + 0.03)]


RIGID = """[ atomtypes ]
O 2.0 0.0 A 1.0 1.0
H 1.0 0.0 A 0.8 0.6
[ moleculetype ]
A 2
[ atoms ]
1 O 1 A O 1 0.0 2.0
2 H 1 A H1 1 0.0 1.0
3 H 1 A H2 1 0.0 1.0
[ settles ]
1 1 0.5 0.8
[ exclusions ]
1 2 3
2 1 3
3 1 2
"""


def monte_carlo(e: Engine, seed: int) -> list[tuple]:
    out = []
    for name, top, n, density, t, dt in (("atoms", ARGON, 100, 0.5, 1.3, 0.004), ("molecules", RIGID, 40, 0.25, 5.0, 0.002)):
        starts = [e.run(f"start of {name}", top, [("A", n)], 0, 1, density=density, temperature=t, sweeps=100, seed=1000 * seed + k)[1][0][3] / n for k in range(200)]
        _, rows, _ = e.run(f"path of {name}", top, [("A", n)], 60_000, 20, dt=dt, density=density, temperature=t, bath=t, equil=2000, seed=seed)
        u, du = mean([x[3] / n for x in rows])
        error = math.hypot(du, statistics.stdev(starts) / math.sqrt(len(starts)))
        out.append(("Monte Carlo", f"mean potential energy of {name}", statistics.fmean(starts), u, SIGMAS * error + 0.005 * abs(u)))
    return out


DUMBBELL = """[ atomtypes ]
A 1.0 0.0 A 1.0 {0}
B 1.0 0.0 A 0.9 {1}
[ moleculetype ]
M 3
[ atoms ]
1 A 1 M A1 1 0.0 1.0
2 B 1 M A2 2 0.0 3.0
[ constraints ]
1 2 1 0.6
"""


def barostat(e: Engine, seed: int) -> list[tuple]:
    # Molecules without forces: `V` has a gamma distribution with the mean `(N + 1) T / P` and the variance `(N + 1) (T / P)^2`.
    n, t, p = 60, 1.2, 0.1
    gas = DUMBBELL.format(0.0, 0.0)
    _, rows, _ = e.run("gas", gas, [("M", n)], 80_000, 20, density=2 * p / t, temperature=t, bath=t, tau=0.1, cutoff=1.0, equil=4000, pressure=p, moves=2, seed=seed)
    volume = [x[7] for x in rows]
    v, dv = mean(volume)
    w, dw = mean([(x - v) ** 2 for x in volume])
    want = (n + 1) * t / p
    out = [("barostat", "mean volume of an ideal gas", v, want, SIGMAS * dv + 1e-3 * want)]
    out.append(("barostat", "variance of the volume of an ideal gas", w, want**2 / (n + 1), SIGMAS * dw + 0.02 * w))
    # A liquid of molecules: the barostat uses only the energy. Thus the pressure from the forces is a test of the two. The total momentum
    # is zero, thus the pressure of the movement contains one molecule less.
    n, t, p = 120, 1.8, 1.0
    _, rows, _ = e.run("liquid", DUMBBELL.format(1.0, 0.5), [("M", n)], 60_000, 10, density=1.0, temperature=t, bath=t, equil=8000, pressure=p, moves=10, seed=seed, dt=0.003)
    found, df = mean([x[6] + t / x[7] for x in rows])
    return [*out, ("barostat", "pressure from the forces", found, p, SIGMAS * df + 0.01)]


PARTS = (ideal_gas, lattice_energy, heat_flow, heating, cycle, droplet, virial_gas, gibbs_duhem, response, solid)


def check_thermodynamics(binary: Path, engines: list[str], threads: int = 4) -> None:
    """Examine all laws with all engines. If a result is not correct, a simulation with a different `seed` must be correct."""

    def one(work: tuple[str, object]) -> list[str]:
        name, part = work
        lines = []
        for seed in (1, 2):
            with tempfile.TemporaryDirectory(prefix="rattle_thermo_") as tmp:
                try:
                    results = part(Engine(binary, name, Path(tmp)), seed)
                except AssertionError as error:
                    return [f"  {name:<8} {part.__name__}: FAIL: {error}"]
            good = all(abs(value - want) <= limit for _, _, value, want, limit in results)
            if good or seed == 2:
                for law, text, value, want, limit in results:
                    ok = abs(value - want) <= limit
                    lines.append(f"  {name:<8} {law:<20} {text:<46} {value:>10.5f} (expected {want:.5f} +- {limit:.1g})  {'PASS' if ok else 'FAIL'}")
                break
        return lines

    with ThreadPoolExecutor(threads) as pool:
        lines = [line for out in pool.map(one, [*((e, p) for e in engines for p in PARTS), (engines[0], monte_carlo), ("cpu-f64", rigid_gas), ("cpu-f64", barostat), ("cpu-f32", barostat)]) for line in out]
    print("\n".join(lines))
    if failed := sum("FAIL" in line for line in lines):
        raise AssertionError(f"{failed} results do not agree with the laws of thermodynamics")
    print(f"[PASS] {', '.join(engines)}: {len(lines)} results agree with the laws of thermodynamics")


if __name__ == "__main__":
    check_thermodynamics(Path(sys.argv[1]).resolve(), sys.argv[2].split(",") if len(sys.argv) > 2 else ["cpu-f32"])
