#!/usr/bin/env python3
"""Diffusion coefficients and viscosity from `md_gpu --traj` files.

transport.py run LOG TRAJ N_WATER N_PAIRS L SITES DT_FRAME   one run: D of water, Na and Cl, the temperature and the pressure (JSON line)
transport.py fit RUNS.jsonl T_REF T_SHIFT                    all runs: D at T_REF for each box, then D for an infinite box and the viscosity
transport.py density N_WATER N_PAIRS RC T_SHIFT LOG:L [LOG:L ...]     density of the solution at 1 bar and 298.15 K, from NVE runs at different densities

GROMACS `md` calculates the temperature from the mean kinetic energy of the two half steps. The last column of a rattle log (`T_half`) has
the same definition, and this tool uses it. Use T_SHIFT = 0 for these logs. Older logs have only the temperature of the full steps, which
is lower at a time step of 2 fs. For them, T_SHIFT (K) is the difference of the two temperatures. The tool adds T_SHIFT to all temperatures.
"""
import json, math, sys
import numpy as np

KB = 1.380649e-23
XI = 2.837297


def nve_rows(log):
    """The NVE rows without row 0: step, time, KE, PE, E, T, P. T is the temperature of the half steps, if the log has it.

    New logs have this temperature in the column `T`. Older logs have it in the last column, with the name `T_half`.
    """
    text = open(log).read()
    rows = [[float(v) for v in l.split()[1:]] for l in text.splitlines() if l.startswith("NVE")][1:]
    old = "T_half" in text
    return np.array([r[:5] + [r[8] if old and len(r) > 8 else r[5], r[6]] for r in rows])


def msd(x):
    """Mean square displacement with all time origins (FFT method). x: frames, particles, 3."""
    n = x.shape[0]
    d = np.square(x).sum(2)
    f = np.fft.rfft(x, 2 * n, axis=0)
    s2 = np.fft.irfft((f * f.conj()).real.sum(2), 2 * n, axis=0)[:n]
    c = np.cumsum(np.vstack([np.zeros(d.shape[1]), d]), axis=0)
    m = np.arange(n)
    s1 = (c[n - m] + c[n] - c[m])
    return ((s1 - 2 * s2) / (n - m)[:, None]).mean(1)


def one(log, traj, nw, npairs, box, sites, dt):
    natoms = sites * nw + 2 * npairs
    raw = np.memmap(traj, dtype="<f4", mode="r")
    x = raw[: raw.size // (3 * natoms) * 3 * natoms].reshape(-1, natoms, 3)
    rows = nve_rows(log)
    res = dict(n_water=nw, n_pairs=npairs, box=box, frames=len(x), ps=len(x) * dt, T=rows[:, 5].mean(), P=rows[:, 6].mean(),
               E_slope=float(np.polyfit(rows[:, 1], rows[:, 4], 1)[0]))
    groups = {"water": slice(0, sites * nw, sites)}
    if npairs:
        groups |= {"Na": slice(sites * nw, sites * nw + npairs), "Cl": slice(sites * nw + npairs, natoms)}
    lo, hi = int(round(5 / dt)), int(round(50 / dt))
    t = np.arange(hi + 1) * dt
    for name, sel in groups.items():
        y = np.asarray(x[:, sel], dtype=np.float64)
        step = np.diff(y, axis=0)
        step -= box * np.round(step / box)
        y = np.concatenate([np.zeros((1,) + y.shape[1:]), np.cumsum(step, axis=0)])
        # Error: 5 parts of the trajectory. Unit: 1e-9 m^2/s (1 nm^2/ps = 1e-6 m^2/s).
        parts = np.array_split(y, 5)
        d = [np.polyfit(t[lo:], msd(p)[lo : hi + 1], 1)[0] / 6 * 1e3 for p in parts]
        res["D_" + name] = float(np.mean(d))
        res["err_" + name] = float(np.std(d, ddof=1) / np.sqrt(len(d)))
    return res


def fit(path, tref, shift):
    runs = [json.loads(l) for l in open(path)]
    for r in runs:
        r["T"] += shift
    out = {}
    for key in sorted({k for r in runs for k in r if k.startswith("D_")}):
        rr = [r for r in runs if key in r]
        # ln D = a_box + b (1/T - 1/T_ref): one slope for all boxes.
        boxes = sorted({r["n_water"] for r in rr})
        A = np.array([[float(r["n_water"] == b) for b in boxes] + [1 / r["T"] - 1 / tref] for r in rr])
        y = np.log([r[key] for r in rr])
        w = np.array([r[key] / r[key.replace("D_", "err_")] for r in rr])
        fixed = None
        if len(rr) <= len(boxes) + 1 or key != "D_water":
            fixed = -2200.0  # The slope of water, for the small temperature corrections of the ions.
            y = y - A[:, -1] * fixed
            A = A[:, :-1]
        cov = np.linalg.inv((A * w[:, None] ** 2).T @ A)
        sol = cov @ ((A * w[:, None] ** 2).T @ y)
        d = {b: (float(np.exp(sol[i])), float(np.exp(sol[i]) * np.sqrt(cov[i, i]))) for i, b in enumerate(boxes)}
        res = dict(D_box={str(b): d[b] for b in boxes}, slope=fixed or float(sol[-1]))
        if len(boxes) > 1:
            inv = {b: 1 / next(r["box"] for r in rr if r["n_water"] == b) for b in boxes}
            a, b = boxes[0], boxes[-1]
            k = (d[b][0] - d[a][0]) / (inv[a] - inv[b])
            ek = np.hypot(d[a][1], d[b][1]) / (inv[a] - inv[b])
            res["D_inf"] = (d[b][0] + k * inv[b], float(np.hypot(d[b][1], ek * inv[b])))
            eta = KB * tref * XI / (6 * np.pi * k * 1e-9 * 1e-9) * 1e3
            res["eta_mPa_s"] = (eta, eta * ek / k)
        out[key] = res
    return out


# TIP4P/2005 and Madrid-2019: sigma (nm) and epsilon (kJ/mol) of each pair of LJ sites.
LJ = {("O", "O"): (0.31589, 0.7749), ("Na", "Na"): (0.221737, 1.472356), ("Cl", "Cl"): (0.469906, 0.076923),
      ("O", "Na"): (0.260838, 0.793388), ("O", "Cl"): (0.423867, 0.061983), ("Na", "Cl"): (0.300512, 1.438894)}


def tail_pressure(n, vol, rc):
    """The pressure of the LJ pairs at distances larger than rc (bar), with g(r) = 1."""
    p = 0.0
    for a in n:
        for b in n:
            sig, eps = LJ.get((a, b)) or LJ[(b, a)]
            c6, c12 = 4 * eps * sig**6, 4 * eps * sig**12
            p += n[a] * n[b] / vol**2 * 2 * math.pi / 3 * (12 * c12 / (9 * rc**9) - 2 * c6 / rc**3)
    return p * 16.6054


def density(nw, npairs, rc, shift, runs):
    """Fit P = a + b (rho - rho_0) + c (T - 298.15) to the runs. Then find P + tail = 1 bar."""
    mass = nw * 18.01528 + npairs * (22.9898 + 35.453)
    pts = []
    for run in runs:
        log, box = run.rsplit(":", 1)
        r = nve_rows(log)
        err = np.std([b.mean() for b in np.array_split(r[:, 6], 20)], ddof=1) / 20**0.5
        pts.append((mass / 602.214 / float(box) ** 3, r[:, 5].mean() + shift, r[:, 6].mean(), err))
        print("rho %.5f  T %.2f  P %.1f +- %.1f" % pts[-1], file=sys.stderr)
    pts = np.array(pts)
    rho0 = pts[:, 0].mean()
    x = np.column_stack([np.ones(len(pts)), pts[:, 0] - rho0, pts[:, 1] - 298.15]) / pts[:, 3:]
    cov = np.linalg.inv(x.T @ x)
    c = cov @ (x.T @ (pts[:, 2] / pts[:, 3]))
    chi2 = float((((pts[:, 2] / pts[:, 3]) - x @ c) ** 2).sum() / max(1, len(pts) - 3))
    n = {"O": nw, "Na": npairs, "Cl": npairs} if npairs else {"O": nw}
    tail = lambda rho: tail_pressure(n, mass / 602.214 / rho, rc)
    rho = rho0
    for _ in range(50):
        rho -= (c[0] + c[1] * (rho - rho0) + tail(rho) - 1.0) / c[1]
    return dict(rho=float(rho), err=float(math.sqrt(cov[0, 0] * max(1.0, chi2)) / c[1]), chi2_per_dof=chi2, tail_bar=tail(rho),
                dP_dT=float(c[2]), compressibility_per_bar=float(1 / (rho * c[1])))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "run":
        print(json.dumps(one(a[1], a[2], int(a[3]), int(a[4]), float(a[5]), int(a[6]), float(a[7]))))
    elif a and a[0] == "fit":
        print(json.dumps(fit(a[1], float(a[2]), float(a[3])), indent=1))
    elif a and a[0] == "density":
        print(json.dumps(density(int(a[1]), int(a[2]), float(a[3]), float(a[4]), a[5:]), indent=1))
    else:
        sys.exit(__doc__)
