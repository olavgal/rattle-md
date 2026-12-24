#!/usr/bin/env python3
"""Statistics of the thermostat `csvr` from the log files of `md_sim` and `md_gpu`.

`dist` logs give the mean temperature, the variance of the kinetic energy, the pressure and the potential energy.
`nve` and `csvr` logs give the slope of the constant energy (`E_tot - Q_bath`, or `E_tot` without a thermostat).

Example: `csvr_stats.py LOG_DIR --temp 2.0 --atoms 4000`
"""
import argparse
import glob
import math
import os
import re
import statistics as st


def rows(path):
    out = []
    for line in open(path, encoding="utf-8"):
        if line.startswith("NVE "):
            out.append([float(x) for x in line.split()[1:]])
    return out


def block_error(x, n_blocks=40):
    """Mean and standard error from the means of `n_blocks` blocks."""
    m = len(x) // n_blocks
    b = [sum(x[i * m:(i + 1) * m]) / m for i in range(n_blocks)]
    return st.fmean(b), st.stdev(b) / math.sqrt(n_blocks)


def slope(t, y):
    tm, ym = st.fmean(t), st.fmean(y)
    return sum((a - tm) * (b - ym) for a, b in zip(t, y)) / sum((a - tm) ** 2 for a in t)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("log_dir")
    ap.add_argument("--temp", type=float, default=2.0)
    ap.add_argument("--atoms", type=int, default=4000)
    ap.add_argument("--skip", type=float, default=50.0, help="time at the start that the statistics do not use")
    a = ap.parse_args()
    n_dof = 3 * a.atoms - 3
    print("run      samples  <T>        SE        (T-T0)/SE  Var(K)/<K>^2*Nf/2  SE      P         SE       U/NkT     SE")
    for p in sorted(glob.glob(os.path.join(a.log_dir, "dist_*.log"))):
        r = [x for x in rows(p) if x[1] >= a.skip]
        if len(r) < 400:
            continue
        t, te = block_error([x[5] for x in r])
        ke = [x[2] for x in r]
        km = st.fmean(ke)
        v, ve = block_error([(k - km) ** 2 / km ** 2 * n_dof / 2 for k in ke])
        pr, pe = block_error([x[6] for x in r])
        u, ue = block_error([x[3] / (a.atoms * a.temp) for x in r])
        name = os.path.basename(p)[5:-4]
        print(f"{name:8} {len(r):7d}  {t:.6f}  {te:.6f}  {(t - a.temp) / te:+6.2f}     {v:.4f}             {ve:.4f}  "
              f"{pr:.5f}  {pe:.5f}  {u:.6f}  {ue:.6f}")
    res = {}
    for p in sorted(glob.glob(os.path.join(a.log_dir, "nve_*.log")) + glob.glob(os.path.join(a.log_dir, "csvr_*.log"))):
        kind, eng, _ = re.match(r"(nve|csvr)_(\w+)_(\d+)\.log", os.path.basename(p)).groups()
        r = [x for x in rows(p) if x[1] >= a.skip]
        if len(r) < 100:
            continue
        col = 10 if kind == "csvr" else 4
        t, y = [x[1] for x in r], [x[col] / a.atoms for x in r]
        res.setdefault((eng, kind), []).append((slope(t, y), y[-1] - y[0]))
    print("\nengine  run    n  slope per atom (1/tau)      total change per atom: mean, root mean square")
    for (eng, kind), v in sorted(res.items()):
        s = [x[0] for x in v]
        d = [x[1] for x in v]
        se = st.stdev(s) / math.sqrt(len(s)) if len(s) > 1 else float("nan")
        print(f"{eng:7} {kind:5} {len(s):2d}  {st.fmean(s):+.2e} +- {se:.1e}      {st.fmean(d):+.2e}  {math.sqrt(st.fmean([x * x for x in d])):.2e}")


if __name__ == "__main__":
    main()
