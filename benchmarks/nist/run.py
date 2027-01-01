#!/usr/bin/env python3
"""Compare simulations with the published results of the NIST Standard Reference Simulation Website.

Usage: `run.py MD_GPU SPV_DIR OUT [JOBS]`. It writes `OUT/results.json`. A second start continues with the states that have no results.
With `KINETIC=full`, the thermostat of the water simulations uses the velocities at the full step, as LAMMPS does.

- LJ: Monte Carlo at T = 0.85 and 0.90, 500 atoms, cutoff 3, https://mmlapps.nist.gov/srs/LJ_PURE/mc.htm
- SPC/E: molecular dynamics (LAMMPS) at 300, 400 and 500 K, cutoff 1 nm, https://www.nist.gov/node/1233736
"""

import concurrent.futures
import json
import math
import os
import subprocess
import sys

import numpy as np

MD, SPV, OUT = sys.argv[1:4]
JOBS = int(sys.argv[4]) if len(sys.argv) > 4 else 4
ATM = 1.01325  # bar
KCAL = 4.184  # kJ/mol
# Density, temperature, energy for each atom and its error, pressure and its error.
LJ = [
    (0.776, 0.85, -5.5121, 4.55e-4, 6.7714e-3, 1.77e-3),
    (0.780, 0.85, -5.5386, 7.26e-4, 4.7924e-2, 3.18e-3),
    (0.820, 0.85, -5.7947, 6.03e-4, 5.5355e-1, 4.13e-3),
    (0.860, 0.85, -6.0305, 2.38e-3, 1.2660, 1.36e-2),
    (0.900, 0.85, -6.2391, 5.27e-3, 2.2314, 2.72e-2),
    (0.776, 0.90, -5.4689, 4.20e-4, 2.4056e-1, 2.74e-3),
    (0.780, 0.90, -5.4956, 7.86e-4, 2.7851e-1, 2.97e-3),
    (0.820, 0.90, -5.7456, 7.51e-4, 8.2386e-1, 2.85e-3),
    (0.860, 0.90, -5.9753, 5.53e-4, 1.5781, 3.29e-3),
    (0.900, 0.90, -6.1773, 1.57e-3, 2.5848, 9.54e-3),
]
# Density (kg/m^3), temperature (K), pressure (atm) and its error, energy for each molecule (kcal/mol) and its error.
SPCE = [
    # The NIST page gives -16.74 for the energy of the first state. This is the total energy of the 1500 molecules, divided by 1000.
    (1000, 300, 43.21, 5.118, -16.74 / 1.5, 0.00177 / 1.5),
    (1005, 300, 151.9, 5.504, -11.17, 0.00174),
    (950, 400, 510.9, 2.341, -9.847, 0.000375),
    (990, 400, 1358.0, 4.215, -9.957, 0.000889),
    (995, 400, 1479.0, 2.378, -9.969, 0.000759),
    (1000, 400, 1599.0, 2.865, -9.984, 0.00105),
    (1005, 400, 1732.0, 3.865, -9.994, 0.000776),
    (800, 500, 57.90, 2.938, -8.362, 0.000682),
    (850, 500, 552.1, 2.535, -8.565, 0.000853),
    (900, 500, 1277.0, 2.659, -8.758, 0.000949),
    (950, 500, 2270.0, 2.550, -8.934, 0.000480),
    (990, 500, 3290.0, 2.992, -9.064, 0.000460),
    (995, 500, 3432.0, 3.951, -9.078, 0.00104),
    (1000, 500, 3586.0, 2.888, -9.095, 0.000793),
    (1005, 500, 3728.0, 2.868, -9.108, 0.000751),
]


def mean(values):
    """Give the mean and its standard error from blocks: the largest error for 10 to 100 blocks."""
    n, m = len(values), sum(values) / len(values)
    errors = []
    for blocks in (10, 20, 50, 100):
        size = n // blocks
        b = [sum(values[i * size : (i + 1) * size]) / size for i in range(blocks)]
        a = sum(b) / blocks
        errors.append(math.sqrt(sum((x - a) ** 2 for x in b) / (blocks - 1) / blocks))
    return m, max(errors)


def pairs_in_cutoff(path, sites, cutoff):
    """Count the pairs of LJ atoms within the cutoff in a state file."""
    with open(path, encoding="utf-8") as fh:
        head, *rows = [line.split() for line in fh if line.strip()]
    side = float(head[1])
    r = [[float(x) for x in row[:3]] for row in rows[:: sites]]
    count = 0
    for i, a in enumerate(r):
        for b in r[:i]:
            d = 0.0
            for p, q in zip(a, b):
                x = p - q
                x -= side * round(x / side)
                d += x * x
            count += d < cutoff * cutoff
    return count


def simulate(name, args, steps):
    """Start one simulation, and give the rows of its log."""
    log, state = os.path.join(OUT, name + ".log"), os.path.join(OUT, name + ".state")
    if not os.path.exists(state):
        with open(log, "w", encoding="utf-8") as fh:
            subprocess.run([MD, "--spv-dir", SPV, *args, "--steps", str(steps), "--print-every", "200", "--comm-every", "100", "--dump-final", state], stdout=fh, check=True)
    with open(log, encoding="utf-8") as fh:
        rows = [[float(x) for x in line.split()[1:]] for line in fh if line.startswith("NVE ")]
    return rows[len(rows) // 10 :], state


def tail(rho, sigma, eps, cutoff):
    """The corrections of NIST for LJ pairs with a longer distance: the energy for each LJ atom, and the pressure."""
    s3 = (sigma / cutoff) ** 3
    return 8 / 3 * math.pi * rho * eps * sigma**3 * (s3**3 / 3 - s3), 16 / 3 * math.pi * rho**2 * eps * sigma**3 * (2 / 3 * s3**3 - s3)


def cut_potential(path, n, side, temp, cutoff):
    """The change of the pressure and of the energy for each atom from the potential of `md_gpu` to that of the Monte Carlo runs.

    The forces of `md_gpu` are those of a potential that is zero at the cutoff. In the Monte Carlo runs, the potential is not zero there,
    thus each pair in the cutoff has the additional energy `u_c`. The weight of a frame with `c` pairs is then `exp(-u_c c / T)`. The
    result is the change of the pressure and of the energy with their errors, and the mean of `u_c c / n`.
    """
    frames = np.memmap(path, dtype=np.float32, mode="r")
    frames = frames[: len(frames) // (3 * n) * 3 * n].reshape(-1, n, 3)
    u_c = 4.0 * (cutoff**-12 - cutoff**-6)
    i, j = np.triu_indices(n, 1)
    rows = []
    for x in frames[len(frames) // 10 :]:
        x = np.asarray(x, dtype=np.float64)
        d = x[i] - x[j]
        d -= side * np.round(d / side)
        r2 = np.einsum("ij,ij->i", d, d)
        s = r2[r2 < cutoff * cutoff] ** -3
        rows.append((np.sum(48 * s * s - 24 * s) / (3 * side**3), np.sum(4 * s * s - 4 * s) / n, len(s)))
    p, u, c = np.array(rows).T
    parts = [[-u_c / temp * np.cov(v, k)[0, 1] for v, k in zip(np.array_split(q, 20), np.array_split(c, 20))] for q in (p, u)]
    return [(np.mean(v), np.std(v, ddof=1) / 20**0.5) for v in parts] + [u_c * c.mean() / n]


def lj(point):
    """One state of the LJ fluid."""
    rho, temp, *want = point
    # The lattice first melts at T = 3. At the density 0.9 and T = 0.85, a crystal would not become a liquid.
    args = ["--cutoff", "3", "--dt", "0.0025", "--thermostat", "csvr", "--tau-t", "0.5"]
    _, hot = simulate(f"lj_{temp}_{rho}_hot", ["--cells", "5", "--density", str(rho), "--equil", "200", "--temp", "3", *args], 40_000)
    traj = os.path.join(OUT, f"lj_{temp}_{rho}.traj")
    rows, _ = simulate(f"lj_{temp}_{rho}", ["--load-state", hot, "--equil", "0", "--temp", str(temp), "--traj", traj, "--traj-every", "400", *args], 4_000_000)
    n = 500
    du, dp = tail(rho, 1.0, 1.0, 3.0)
    (cut_p, cut_pe), (cut_u, cut_ue), shift = cut_potential(traj, n, (n / rho) ** (1 / 3), temp, 3.0)
    # The total momentum of the simulation is zero, thus the kinetic part of the pressure is `rho T (1 - 1 / n)`.
    dp += cut_p + rho * temp / n
    du += cut_u
    u, ue = mean([r[3] / n for r in rows])
    p, pe = mean([r[6] for r in rows])
    ue, pe = math.hypot(ue, cut_ue), math.hypot(pe, cut_pe)
    return {"fluid": "LJ", "density": rho, "T": temp, "U": [u + shift + du, ue], "p": [p + dp, pe], "cut_potential": {"p": cut_p, "U": cut_u}, "nist": {"U": want[:2], "p": want[2:]}}


def spce(point):
    """One state of SPC/E water."""
    rho, temp, *want = point
    n, sigma, eps, cutoff = 12**3, 0.316557, 0.650, 1.0
    args = ["--water", "spce", "--molecules-side", "12", "--density", str(rho / 1000), "--cutoff", "1.0", "--dt", "0.001", "--equil", "200", "--temp", str(temp), "--thermostat", "csvr", "--tau-t", "0.5"]
    kinetic = os.environ.get("KINETIC", "half")
    rows, state = simulate(f"spce_{temp}_{rho}_{kinetic}", [*args, "--kinetic", kinetic], 1_100_000)
    with open(state, encoding="utf-8") as fh:
        side = float(fh.readline().split()[1])
    number, s6 = n / side**3, (sigma / cutoff) ** 6
    du, dp = tail(number, sigma, eps, cutoff)
    shift = pairs_in_cutoff(state, 3, cutoff) * 4.0 * eps * (s6 * s6 - s6) / n
    u, ue = mean([r[3] / n for r in rows])
    p, pe = mean([r[6] for r in rows])
    bar = 16.6053906717
    return {"fluid": "SPC/E", "density": rho, "T": temp, "U": [(u + shift + du) / KCAL, ue / KCAL], "p": [(p + dp * bar) / ATM, pe / ATM], "nist": {"p": want[:2], "U": want[2:]}}


def main():
    """Do all simulations and compare them with NIST."""
    os.makedirs(OUT, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(JOBS) as pool:
        only = os.environ.get("ONLY", "lj spce")
        results = (list(pool.map(lj, LJ)) if "lj" in only else []) + (list(pool.map(spce, SPCE)) if "spce" in only else [])
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=1)
    for r in results:
        d = {k: (r[k][0] - r["nist"][k][0]) / math.hypot(r[k][1], r["nist"][k][1]) for k in ("p", "U")}
        print(f"{r['fluid']:<6} T {r['T']:<6} rho {r['density']:<6}", *(f"{k} {r[k][0]:.4f} ± {r[k][1]:.4f} (NIST {r['nist'][k][0]} ± {r['nist'][k][1]}) {d[k]:+.1f} SE " for k in ("p", "U")))


if __name__ == "__main__":
    main()
