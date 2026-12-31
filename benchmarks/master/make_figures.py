#!/usr/bin/env python3
"""Make the figures of the master benchmark comparison from data.json.

Usage: python3 make_figures.py   (needs matplotlib)

Writes figures/<name>.png (300 dpi) and figures/<name>.pdf (vector, fonts embedded).
The figures have no titles. The captions are in README.md.
"""
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator

HERE = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(HERE, "data.json")))
OUT = os.path.join(HERE, "figures")
os.makedirs(OUT, exist_ok=True)
COMMIT = D["meta"]["rattle_commit"]
STAMP = f"rattle-md {COMMIT}, data of {D['meta']['date']}"

W = 7.0  # figure width in inches: two journal columns (178 mm)
INK, INK2, GRID = "#1a1a1a", "#5c5c5c", "#e4e4e4"
# One fixed colour for each engine. The colour follows the engine in all figures.
VIOLET, RED = "#6a4ce2", "#ec4647"  # categorical slots 7 and 8
C = {"rattle f32": "#257de0", "rattle f64": "#f47230", "rattle GPU": "#00b894",
     "GROMACS": "#f2a600", "LAMMPS": "#ee7fac", "OpenMM": "#008a17", "HOOMD-blue": VIOLET, "ESPResSo": RED}

_have = {f.name for f in font_manager.fontManager.ttflist}
SANS = next((f for f in ("Arial", "Helvetica", "Liberation Sans", "Nimbus Sans") if f in _have), "DejaVu Sans")
MATH = ({"mathtext.fontset": "custom", "mathtext.rm": SANS, "mathtext.sf": SANS, "mathtext.it": f"{SANS}:italic",
         "mathtext.bf": f"{SANS}:bold", "mathtext.cal": SANS, "mathtext.fallback": "stixsans"}
        if SANS != "DejaVu Sans" else {"mathtext.fontset": "dejavusans"})
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": [SANS, "DejaVu Sans"], **MATH,
    "font.size": 7.5, "axes.labelsize": 7.5, "axes.titlesize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK, "xtick.color": INK,
    "ytick.color": INK, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.minor.width": 0.45, "ytick.minor.width": 0.45, "xtick.major.size": 3, "ytick.major.size": 3,
    "xtick.minor.size": 1.8, "ytick.minor.size": 1.8, "xtick.direction": "out", "ytick.direction": "out",
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left", "axes.titlepad": 5,
    "axes.labelpad": 3, "lines.linewidth": 1.0, "lines.markersize": 4.5, "errorbar.capsize": 2,
    "legend.frameon": False, "legend.handlelength": 1.8, "legend.handletextpad": 0.5, "legend.borderaxespad": 0.3,
    "legend.columnspacing": 1.2, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.04,
    "pdf.fonttype": 42, "ps.fonttype": 42, "figure.facecolor": "white", "axes.facecolor": "white",
})
PER_PS = r"kJ mol$^{-1}$ ps$^{-1}$"
PER_NS = r"kJ mol$^{-1}$ ns$^{-1}$"
# The labels of the axes have the form `Name, symbol (unit)`.
US = r"Time per step, $t_{\mathrm{step}}$ (µs)"
ATOMS = "Number of atoms, $N$ (–)"
MEMORY = "Peak resident memory, $M$ (MB)"
DRIFT = rf"Energy drift, $\mathrm{{d}}E/\mathrm{{d}}t$ ({PER_NS})"
DRIFT_ATOM = rf"Energy drift per atom, $(\mathrm{{d}}E/\mathrm{{d}}t)/N$ (10$^{{-6}}$ {PER_PS})"
SYSTEMS = (("LJ", "LJ, 4000 atoms"), ("SPC/E", "SPC/E, 1000 molecules"), ("SPC/Fw", "SPC/Fw, 1000 molecules"))


def key_of(label):
    low = label.lower()
    for word, key in (("hoomd", "HOOMD-blue"), ("espresso", "ESPResSo"), ("gromacs", "GROMACS"), ("lammps", "LAMMPS"),
                      ("openmm", "OpenMM")):
        if word in low:
            return key
    if "gpu" in low or "vulkan" in low: return "rattle GPU"
    if "f64" in low: return "rattle f64"
    return "rattle f32"


def tidy(text):
    """Label text for the figures. 'repo' and 'repository' mean commit e981d1c. Box lengths are italic."""
    return (text.replace("repository", COMMIT).replace(", repo", ", " + COMMIT).replace(" x ", " × ")
            .replace("L$_{32}$", "$L_{32}$").replace("L$_{64}$", "$L_{64}$"))


def minus(text):
    return text.replace("-", "\u2212")


def title(ax, letter, text):
    ax.set_title((rf"$\mathbf{{{letter}}}$   " if letter else "") + text)


def ink_on(fill):
    r, g, b = (int(fill[i:i + 2], 16) / 255 for i in (1, 3, 5))
    return "white" if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.5 else INK


def sci(v):
    e = math.floor(math.log10(v))
    return rf"${v / 10 ** e:.1f}\times10^{{{e}}}$"


def save(fig, name, what):
    fig.savefig(os.path.join(OUT, name + ".png"), metadata={"Title": what, "Description": STAMP})
    fig.savefig(os.path.join(OUT, name + ".pdf"),
                metadata={"Title": what, "Subject": STAMP, "Creator": "make_figures.py", "CreationDate": None})
    plt.close(fig)
    print("wrote", name)


def rows_axis(ax):
    """Category axis on the left: no spine, no ticks."""
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)


def dots(ax, y, vals, errs, colors, zero=True):
    for yi, v, e, c in zip(y, vals, errs, colors):
        ax.errorbar([v], [yi], xerr=None if e is None else [e], fmt="o", color=c, mec="white", mew=0.6,
                    ecolor=c, elinewidth=0.9, capthick=0.9, zorder=3)
    if zero:
        ax.axvline(0, color=INK2, lw=0.6, zorder=1)
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.set_ylim(min(y) - 0.7, max(y) + 0.7)
    rows_axis(ax)


def bars(ax, y, vals, colors, pad=1.2):
    ax.barh(y, vals, height=0.64, color=colors, lw=0, zorder=2)
    xmax = max(vals) * pad
    ax.set_xlim(0, xmax)
    for yi, v in zip(y, vals):
        ax.text(v + xmax * 0.015, yi, f"{v:.0f}", va="center", ha="left", fontsize=6.5)
    ax.set_ylim(min(y) - 0.6, max(y) + 0.6)
    ax.tick_params(axis="y", length=0)


def off_scale(ax, y, v, lim, color):
    """A triangle at the edge of the axis for a value outside the axis range."""
    right = v > lim[1]
    ax.plot([lim[1] if right else lim[0]], [y], marker=">" if right else "<", color=color, ms=4.5, mec="white",
            mew=0.5, clip_on=False, zorder=4)


# ---- speed of the engines: one CPU figure and one GPU figure per machine, the same rows in each ------------------------
SPD = D["speed"]
ROW_COLOR = {"rattle cluster-f32": "rattle f32", "rattle cluster-f32 mixed": "rattle f32", "rattle cluster-f64": "rattle f64", "rattle Vulkan": "rattle GPU",
             "GROMACS mixed": "GROMACS", "GROMACS double": "GROMACS", "LAMMPS": "LAMMPS", "OpenMM CPU": "OpenMM",
             "OpenMM Reference": "OpenMM", "OpenMM GPU single": "OpenMM", "OpenMM GPU mixed": "OpenMM",
             "OpenMM GPU double": "OpenMM", "HOOMD-blue CPU": "HOOMD-blue", "HOOMD-blue GPU": "HOOMD-blue",
             "ESPResSo": "ESPResSo"}
THREADS = "4"  # the CPU bar: 4 threads on each machine; other thread counts are marked at the number


def thin(v):
    return f"{v:,.0f}".replace(",", "\u2009")


def speed_value(entry, bench):
    """(time, note) for one row and one system: the 4-thread time, or else the nearest thread count."""
    v = entry.get(bench)
    if v is None:
        return None, ""
    if not isinstance(v, dict):
        return v, ""
    if THREADS in v:
        return v[THREADS], ""
    t = min(v, key=lambda k: abs(int(k) - int(THREADS)))
    return v[t], f" ({t} thread{'s' if t != '1' else ''})"


def speed_figure(machine, kind):
    m = SPD["machines"][machine]
    rows = SPD[f"{kind}_rows"]
    data = m[f"{kind}_rows"]
    fig, axes = plt.subplots(1, 3, figsize=(W, 0.62 + 0.25 * len(rows)), sharey=True, layout="constrained")
    y = list(range(len(rows)))[::-1]
    for ax, letter, (bench, name), bk in zip(axes, "abc", SYSTEMS, ("lj", "spce", "spcfw")):
        vals = [speed_value(data.get(k, {}), bk) for k, _ in rows]
        have = sorted(v for v, _ in vals if v is not None)
        # axis limit: 1.25 times the largest time within 15 times the smallest; longer bars are cut
        lim = 1.25 * max(v for v in have if v <= 15 * have[0]) if have else 1.0
        for yi, (k, _), (v, note) in zip(y, rows, vals):
            col = C[ROW_COLOR[k]]
            if v is None:
                ax.text(lim * 0.012, yi, m.get("failed_rows", {}).get(k, "not measured"), va="center", ha="left",
                        fontsize=6.5, color=INK2)
                continue
            if v <= lim / 1.2:
                ax.barh(yi, v, height=0.64, color=col, lw=0, zorder=2)
                ax.text(v + lim * 0.015, yi, thin(v) + note, va="center", ha="left", fontsize=6.5)
            else:  # cut bar: two white strokes near the end, the time in the bar
                ax.barh(yi, lim, height=0.64, color=col, lw=0, zorder=2)
                for dx in (0.555, 0.575):
                    ax.plot([lim * dx - lim * 0.006, lim * dx + lim * 0.006], [yi - 0.36, yi + 0.36], color="white",
                            lw=1.4, zorder=3, solid_capstyle="butt")
                ax.text(lim * 0.985, yi, thin(v) + note, va="center", ha="right", fontsize=6.5, color=ink_on(col),
                        zorder=4)
        ax.set_xlim(0, lim)
        ax.set_ylim(min(y) - 0.6, max(y) + 0.6)
        ax.tick_params(axis="y", length=0)
        title(ax, letter, name)
        ax.set_xlabel(US)
    axes[0].set_yticks(y, [lab for _, lab in rows])
    hw = m["cpu"] if kind == "cpu" else m["gpu"]
    save(fig, f"speed_{machine.lower()}_{kind}", f"Time per MD step of the engines, {hw}")


for _machine in SPD["machines"]:
    for _kind in ("cpu", "gpu"):
        speed_figure(_machine, _kind)

# ---- thread scaling on the Core Ultra 9 275HX -------------------------------------------------------------------------
T = D["thread_scaling_core_ultra_9_275hx"]["rows"]
fig, axes = plt.subplots(1, 2, figsize=(W, 2.3), sharey=True, layout="constrained")
y = list(range(len(T)))[::-1]
for ax, letter, idx, name in zip(axes, "ab", (1, 2), ("LJ, 4000 atoms", "SPC/E, 1000 molecules")):
    bars(ax, y, [r[idx] for r in T], [C["rattle f32"]] * len(T))
    title(ax, letter, name)
    ax.set_xlabel(US)
axes[0].set_yticks(y, [r[0] for r in T])
save(fig, "thread_scaling", "Thread scaling of rattle cluster-f32, Core Ultra 9 275HX")

# ---- where the time goes (profile, 1 thread) ------------------------------------------------------------------------------
PR = D["profile_core_ultra_9_275hx_1thread"]
PCOL = [C["rattle f32"], C["rattle f64"], C["rattle GPU"], C["GROMACS"], C["LAMMPS"], C["OpenMM"]]
fig, ax = plt.subplots(figsize=(W, 1.55), layout="constrained")
y = [2, 1, 0]
for yi, (bench, _) in zip(y, SYSTEMS):
    tot, left = sum(PR[bench]), 0.0
    for v, c in zip(PR[bench], PCOL):
        if v <= 0:
            continue
        w = 100 * v / tot
        ax.barh(yi, w, left=left, height=0.62, color=c, edgecolor="white", lw=0.8, zorder=2)
        if w >= 5:
            ax.text(left + w / 2, yi, f"{w:.0f}", ha="center", va="center", fontsize=6.5, color=ink_on(c))
        left += w
ax.set_yticks(y, [f"{b} ({PR['total_us'][b]:.0f} µs)" for b, _ in SYSTEMS])
ax.set_xlim(0, 100)
ax.set_xlabel(r"Part of the step time, $t/t_{\mathrm{step}}$ (%)")
rows_axis(ax)
fig.legend(handles=[Patch(color=c, label=p[0].upper() + p[1:]) for c, p in zip(PCOL, PR["parts"])], loc="outside lower center",
           ncols=3, handlelength=1.0)
save(fig, "profile", "Profile of one step of rattle cluster-f32, 1 thread, Core Ultra 9 275HX")

# ---- SPC/E drift, short runs of all engines ------------------------------------------------------------------------------
rows = D["drift_spce"]["rows"]
items = [(f"{r[0]}, {r[1]} × {r[2]} ps", r[3], r[4]) for r in rows]
ad = D["lammps_pppm_ad"]
at = next(i for i, r in enumerate(rows) if "LAMMPS" in r[0]) + 1
items.insert(at, ("LAMMPS double, SHAKE 1e-8, PPPM ad, 1 × 50 ps", ad["slope_per_atom"], ad["block_fit_slope_per_atom"][1]))
fig, ax = plt.subplots(figsize=(W, 2.15), layout="constrained")
y = list(range(len(items)))[::-1]
dots(ax, y, [v * 1e6 for _, v, _ in items], [e * 1e6 for _, _, e in items], [C[key_of(l)] for l, _, _ in items])
ax.set_yticks(y, [l for l, _, _ in items])
ax.set_xlim(-60, 210)
ax.set_xlabel(DRIFT_ATOM)
save(fig, "drift_spce", "SPC/E energy drift in short NVE runs, all engines")

# ---- SPC/E long runs: every engine and the rattle variants -------------------------------------------------------------
L = D["long_drift"]["spce"]
fig, axes = plt.subplots(1, 2, figsize=(W, 3.35), sharey=True, layout="constrained", gridspec_kw={"width_ratios": [1, 1.15]})
y = list(range(len(L)))[::-1]
for ax, letter, lim, name in zip(axes, "ab", ((-50, 85), (-1.6, 4.8)), ("All engines", "Same data, zoomed in")):
    for yi, r in zip(y, L):
        v, e, c = r[3] * 1e6, r[4] * 1e6, C[r[1]]
        if lim[0] <= v <= lim[1]:
            dots(ax, [yi], [v], [e], [c])
        else:
            off_scale(ax, yi, v, lim, c)
    ax.set_xlim(*lim)
    ax.set_ylim(-0.7, len(L) - 0.3)
    title(ax, letter, name)
fig.supxlabel(DRIFT_ATOM, fontsize=7.5)
axes[0].set_yticks(y, [f"{tidy(r[0])}, {tidy(r[2])}" for r in L])
save(fig, "drift_long_spce", "SPC/E energy drift in long NVE runs, before and after the patches")

# ---- SPC/E drift against the time step ------------------------------------------------------------------------------------
V = D["drift_vs_dt"]
dts = V["dt_fs"]
BOTH = ("rattle f32 CPU + time-step + box-length patches", "+ time-step and box-length patches", C["rattle f32"], "--", "D")
PANELS = (("CPU, cluster-f32 and cluster-f64", [
              ("rattle f32 CPU, repo", f"cluster-f32, {COMMIT}", C["rattle f32"], "-", "o"),
              ("rattle f32 CPU + time-step patch", "+ time-step patch", VIOLET, "-", "^"), BOTH,
              ("rattle f32 CPU + patch + f64 positions (test)", "+ time-step patch, positions in f64 (test)", RED, "-", "s"),
              ("rattle f32 CPU, --precision mixed", "cluster-f32 --precision mixed", C["rattle f32"], ":", "v"),
              ("rattle f64 CPU", "cluster-f64", C["rattle f64"], "none", "o")]),
          ("GPU (wrap and time-step patches) and patched CPU", [
              ("rattle GPU RTX 5090 + wrap + time-step patch", "Vulkan, RTX 5090", C["rattle GPU"], "-", "s"),
              ("rattle GPU RTX 3060 Ti + wrap + time-step patch", "Vulkan, RTX 3060 Ti", C["rattle GPU"], "--", "D"),
              (BOTH[0], "cluster-f32 + both patches", *BOTH[2:])]))
fig, axes = plt.subplots(1, 2, figsize=(W, 2.6), sharey=True, layout="constrained")
for ax, letter, (name, series) in zip(axes, "ab", PANELS):
    for k, (key, lab, col, ls, mk) in enumerate(series):
        shift = (k - (len(series) - 1) / 2) * 0.035
        pts = [(dt + shift, p[0], p[1] or 0.0) for dt, p in zip(dts, V["series"][key]) if p is not None]
        ax.errorbar([p[0] for p in pts], [p[1] for p in pts], yerr=[p[2] for p in pts], color=col, ls=ls, marker=mk,
                    ms=4, mec="white", mew=0.5, elinewidth=0.8, capsize=1.8, label=lab, zorder=3)
    ax.axhline(0, color=INK2, lw=0.6, zorder=1)
    ax.set_xticks(dts, [f"{d:g}" for d in dts])
    ax.set_xlim(0.3, 3.2)
    ax.yaxis.set_major_locator(MultipleLocator(2))
    ax.set_xlabel(r"Time step, $\delta t$ (fs)")
    ax.legend(loc="upper right", fontsize=6.5)
    title(ax, letter, name)
axes[0].set_ylabel(DRIFT)
save(fig, "drift_vs_dt", "SPC/E energy drift against the time step")

# ---- SPC/E at 2 fs: where the drift of the CPU f32 engine comes from -------------------------------------------------
BI = D["bisection_2fs"]
fig = plt.figure(figsize=(W, 4.3), layout="constrained")
top, bottom = fig.subfigures(2, 1, height_ratios=[1.25, 1], hspace=0.05)
ax1, ax2 = top.subplots(), bottom.subplots()
rows = BI["variants"]
y = list(range(len(rows)))[::-1]
dots(ax1, y, [r[3] for r in rows], [r[4] for r in rows], [C[r[1]] for r in rows])
ax1.set_yticks(y, [f"{tidy(r[0])}, {tidy(r[2])}" for r in rows])
ax1.set_xlim(*BI["variants_xlim"])
ax1.set_xlabel(DRIFT)
title(ax1, "a", f"rattle at 2 fs: commit {COMMIT}, patches and tests")
pts = BI["settle_box_k"]
ks = [p[0] for p in pts]
kk = [min(ks) - 2, max(ks) + 2]
fit = BI["fit"]
ax2.plot(kk, [fit["intercept"] + fit["slope_per_k"] * k for k in kk], color=INK2, lw=0.8, ls=(0, (4, 2)), zorder=2)
ax2.errorbar(ks, [p[1] for p in pts], yerr=[p[2] for p in pts], fmt="o", color=C["rattle f32"], mec="white", mew=0.6,
             elinewidth=0.9, capthick=0.9, zorder=3)
for k, txt, off, ha, va in ((1, f"$k$ = 1: SETTLE uses $L_{{64}}$ ({COMMIT})", (7, 9), "left", "bottom"),
                            (0, "$k$ = 0: SETTLE uses $L_{32}$", (-7, -9), "right", "top")):
    p = next(q for q in pts if q[0] == k)
    ax2.annotate(txt, (k, p[1]), xytext=off, textcoords="offset points", ha=ha, va=va, fontsize=6.5,
                 arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.5, "shrinkA": 0, "shrinkB": 3})
ax2.text(0.98, 0.94, minus(f"weighted fit: {fit['slope_per_k']:.2f}") + rf" $\pm$ {fit['slope_se']:.2f} {PER_NS} for each unit of $k$",
         transform=ax2.transAxes, ha="right", va="top", fontsize=6.5, color=INK2)
ax2.axhline(0, color=INK2, lw=0.6, zorder=1)
ax2.set_xticks([-19, -10, 0, 10, 21])
ax2.set_xlim(-22, 24)
ax2.set_xlabel(r"Mismatch factor, $k$ (–). SETTLE uses the box length $L_{32} + k\,(L_{64} - L_{32})$.")
ax2.set_ylabel(DRIFT.replace("Energy drift, ", "Energy drift,\n"))
title(ax2, "b", "Drift against the box-length mismatch in SETTLE (time-step patch applied)")
save(fig, "drift_bisection_2fs", "SPC/E at 2 fs: the two causes of the drift of the CPU f32 engine")

# ---- LJ random-walk coefficient ------------------------------------------------------------------------------------------
rows = D["drift_lj"]["rows"]
cut = [r for r in rows if r[0] != "LJ/spline"]
spl = [r for r in rows if r[0] == "LJ/spline"]
y = list(range(len(cut) + len(spl) + 1))[::-1]
ycut, yspl = y[:len(cut)], y[len(cut) + 1:]
fig, ax = plt.subplots(figsize=(W, 1.95), layout="constrained")
dots(ax, ycut + yspl, [r[4] * 1e3 for r in cut + spl], [r[5] * 1e3 for r in cut + spl], [C[key_of(r[1])] for r in cut + spl], zero=False)
ax.set_yticks(ycut + yspl, [f"{r[1].replace(' (lj/cubic)', '')}, {r[2]} × {r[3]} τ" for r in cut + spl])
ax.axhline(y[len(cut)], color=GRID, lw=0.6)
ax.text(0.995, ycut[0], "LJ/cut (2.5 σ, shifted)", transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=6.5, color=INK2)
ax.text(0.995, yspl[0], "LJ/spline (LAMMPS lj/cubic)", transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=6.5, color=INK2)
ax.set_xlim(0, 9.5)
ax.set_xlabel(r"Random-walk coefficient of the total energy, $D$ (10$^{-3}$ ε$^{2}$ τ$^{-1}$)")
save(fig, "drift_lj_random_walk", "Random walk of the total energy, Lennard-Jones")

# ---- LJ force agreement ------------------------------------------------------------------------------------------------------
F = sorted(D["forces_lj"]["rows"], key=lambda r: r[1])
fig, ax = plt.subplots(figsize=(W, 1.75), layout="constrained")
y = list(range(len(F)))[::-1]
for yi, (lab, v) in zip(y, F):
    ax.plot([v], [yi], "o", color=C[key_of(lab)], mec="white", mew=0.6, zorder=3)
    ax.text(v * 2.2, yi, sci(v), va="center", ha="left", fontsize=6.5)
for u, name in ((2.0 ** -53, r"f64 unit round-off, $2^{-53}$"), (2.0 ** -24, r"f32 unit round-off, $2^{-24}$")):
    ax.axvline(u, color=INK2, lw=0.6, ls=(0, (3, 2)), zorder=1)
    ax.text(u * 1.6, max(y) + 0.85, name, ha="left", va="center", fontsize=6.5, color=INK2,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6})
ax.set_xscale("log")
ax.set_xlim(1e-17, 1e-3)
ax.set_ylim(-0.7, max(y) + 1.2)
ax.set_yticks(y, [lab for lab, _ in F])
ax.grid(axis="x", which="major", color=GRID, lw=0.5)
ax.set_axisbelow(True)
rows_axis(ax)
ax.set_xlabel(r"Relative rms difference of the forces to LAMMPS (double precision), $\Delta F/F$ (–)")
save(fig, "forces_lj", "Lennard-Jones forces against LAMMPS double precision")

# ---- peak memory ------------------------------------------------------------------------------------------------------------
M = D["memory_core_ultra_7_258v"]["rows"]
fig, axes = plt.subplots(1, 2, figsize=(W, 1.9), sharey=True, layout="constrained")
y = list(range(len(M)))[::-1]
for ax, letter, idx, name in zip(axes, "ab", (1, 2), ("LJ, 4000 atoms", "SPC/E, 1000 molecules")):
    bars(ax, y, [r[idx] for r in M], [C[key_of(r[0])] for r in M])
    title(ax, letter, name)
    ax.set_xlabel(MEMORY)
axes[0].set_yticks(y, [r[0] for r in M])
save(fig, "memory", "Peak memory of the process, Core Ultra 7 258V")

# ---- memory against system size -------------------------------------------------------------------------------------------
M2 = D["memory_scaling"]
NAMES = {"rattle f32": "rattle cluster-f32", "rattle f32 e981d1c": "rattle, e981d1c", "GROMACS": "GROMACS", "LAMMPS": "LAMMPS",
         "OpenMM": "OpenMM"}
fig, axes = plt.subplots(1, 2, figsize=(W, 2.35), layout="constrained")
for ax, letter, bench, name in zip(axes, "ab", ("LJ", "SPC/E"), ("Lennard-Jones", "SPC/E water")):
    xs, ends = M2["atoms"][bench], []
    for _, key, lj, w in M2["rows"]:
        if key.startswith("rattle f64"):
            continue  # within 40 % of cluster-f32; the README table gives the numbers
        ys = lj if bench == "LJ" else w
        old = key.endswith("e981d1c")  # the old set-up of rattle: dashed line, open markers
        ax.plot(xs, ys, color=C["rattle f32" if old else key], marker="o", ms=4, mec=C["rattle f32"] if old else "white",
                mfc="white" if old else C[key], mew=0.8 if old else 0.6, lw=1.0 if old else 1.2, ls=(0, (3, 1.6)) if old else "-",
                zorder=3)
        ends.append([math.log10(ys[-1]), NAMES[key]])
    ends.sort()
    for i in range(1, len(ends)):  # keep the end labels apart (log10 units)
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 0.1)
    for ly, txt in ends:
        ax.text(xs[-1] * 1.18, 10 ** ly, txt, va="center", ha="left", fontsize=6.5)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(xs, [f"{x:,}" for x in xs])
    ax.set_yticks([10, 20, 50, 100, 200, 500], ["10", "20", "50", "100", "200", "500"])
    ax.minorticks_off()
    ax.set_xlim(xs[0] / 1.35, xs[-1] * 1.12)
    ax.set_ylim(8, 800)
    ax.grid(color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.set_xlabel(ATOMS)
    ax.set_ylabel(MEMORY)
    title(ax, letter, name)
save(fig, "memory_scaling", "Peak memory against system size")

# ---- integrators for water at equal cost ------------------------------------------------------------------------------------
IW = D["integrators_water"]["data"]
SCHEMES = (("vv", "Velocity Verlet (1 force evaluation per step)", C["rattle f32"], "o"),
           ("omf2", r"Two-stage minimum-error scheme, $\lambda$ = 0.1932 (2 force evaluations per step)", C["rattle f64"], "s"),
           ("vvp", "Processed velocity Verlet (1 force evaluation per step)", VIOLET, "D"),
           ("losask", "Processed 3-stage LoSaSk (3 force evaluations per step)", C["LAMMPS"], "^"))
fig, axes = plt.subplots(2, 2, figsize=(W, 4.1), sharex="col", layout="constrained")
for col, (sysk, name) in enumerate((("spce", "SPC/E (rigid, SETTLE)"), ("spcfw", "SPC/Fw (flexible)"))):
    for key, lab, c, m in SCHEMES:
        rows = [r for r in IW[f"{sysk}:{key}"] if r.get("fluct", 99) < 12 and r.get("processor", 7) == 7]
        xs = [r["evals_per_ps"] for r in rows]
        a = axes[0, col]
        a.plot(xs, [r["fluct"] for r in rows], color=c, marker=m, ms=4, mec="white", mew=0.5, label=lab, zorder=3)
        for r in rows:
            # Labels that touch another label or line go below the marker.
            low = key == "vvp" or (sysk, key, r["dt_fs"]) in (("spcfw", "vv", 1.0), ("spcfw", "losask", 2.0))
            a.annotate(f"{r['dt_fs']:g} fs", (r["evals_per_ps"], r["fluct"]), xytext=((-5, 3) if (sysk, key) == ("spcfw", "vvp") else (-3, -9)) if low else (4, 2),
                       textcoords="offset points", ha="right" if low and key != "vv" else "left", fontsize=6, color=INK2)
        axes[1, col].errorbar(xs, [r["u_bias_per_molecule"] * 1000 for r in rows], yerr=[r["u_bias_se"] * 1000 for r in rows],
                              color=c, marker=m, ms=4, mec="white", mew=0.5, elinewidth=0.8, capsize=1.8, zorder=3)
    xt = [200, 300, 500, 1000, 2000] if sysk == "spce" else [1000, 2000, 4000]
    for a in axes[:, col]:
        a.set_xscale("log")
        a.set_xticks(xt, [str(v) for v in xt])
        a.minorticks_off()
    axes[0, col].set_yscale("log")
    axes[0, col].set_yticks([0.1, 0.3, 1, 3, 10], ["0.1", "0.3", "1", "3", "10"])
    axes[0, col].minorticks_off()
    axes[1, col].axhline(0, color=INK2, lw=0.6, zorder=1)
    axes[1, col].set_xlabel(r"Force evaluations per time, $n_F$ (ps$^{-1}$)")
    title(axes[0, col], "ab"[col], f"{name}: fluctuation of the total energy")
    title(axes[1, col], "cd"[col], f"{name}: time-step bias of the potential energy")
axes[0, 0].set_ylabel(r"Energy fluctuation, $\sigma_E$ (kJ mol$^{-1}$)")
axes[1, 0].set_ylabel(r"Bias per molecule, $\Delta U/N_{\mathrm{mol}}$ (J mol$^{-1}$)")
fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncols=2)
save(fig, "integrators_water", "Integrators for water at equal cost")

# ---- two-stage integrator in the f32 engine ---------------------------------------------------------------------------------
TS = D.get("two_stage_f32")
if TS:
    TSCH = (("vv", "Velocity Verlet, step h (1 force calculation per step)", C["rattle f32"], "-"),
            ("ts", r"Two-stage, $\lambda$ = 0.1932, step 2h (2 force calculations per step)", C["rattle f64"], "-"),
            ("ts6", r"Two-stage, $\lambda$ = 0.1932, step 3h (SPC/E only)", C["rattle f64"], (0, (3, 1.6))))
    MODEL = (("spce", "SPC/E", "h = 2 fs"), ("fw", "SPC/Fw", "h = 0.5 fs"))
    fig, axes = plt.subplots(2, 2, figsize=(W, 4.5), layout="constrained")
    for col, (mk, name, steps) in enumerate(MODEL):
        blk, zl = TS["trace_block_ps"][name], TS["zoom_ps"][name]
        a, b = axes[0, col], axes[1, col]
        common = set.intersection(*[set(TS["zoom"][f"{mk}:{k}"]) for k, _, _, _ in TSCH if f"{mk}:{k}" in TS["zoom"]])
        st = sorted(common)[0]
        for key, lab, c, ls in TSCH:
            if f"{mk}:{key}" not in TS["traces"]:
                continue
            for i, (state, tr) in enumerate(sorted(TS["traces"][f"{mk}:{key}"].items())):
                a.plot([t / 1000 for t in tr["t_ps"]], tr["dE"], color=c, lw=0.7, ls=ls, label=lab if i == 0 else None, zorder=3)
            z = TS["zoom"][f"{mk}:{key}"][st]
            b.plot(z["t_ps"], z["dE"], color=c, lw=0.8, ls=ls, zorder=3)
        for x in (a, b):
            x.axhline(0, color=INK2, lw=0.6, zorder=1)
            x.grid(color=GRID, lw=0.5)
            x.set_axisbelow(True)
        a.set_xlabel("Time, $t$ (ns)")
        b.set_xlabel("Time, $t$ (ps)")
        title(a, "ab"[col], f"{name}, {steps}: means of {blk:g} ps, all runs")
        title(b, "cd"[col], f"{name}, {steps}: first {zl:g} ps of one run, all outputs")
    for x in axes[:, 0]:
        x.set_ylabel(r"Energy change, $E(t) - E(0)$ (kJ mol$^{-1}$)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncols=1)
    save(fig, "two_stage_f32", "Two-stage integrator against velocity Verlet in the f32 engine")

# ---- LJ/cut with potential shift against LJ/spline -------------------------------------------------------------------
LS = D.get("lj_spline")
if LS:
    cv, pot = LS["curves"], LS["potential"]
    STY = (("LJ/cut", "u_cut", "f_cut", INK2, (0, (4, 2)), "LJ/cut, 2.5 σ, potential shift"),
           ("LJ/spline", "u_spline", "f_spline", INK, "-", "LJ/spline (Hafskjold et al. 2019), 1.737 σ"))
    fig, axes = plt.subplots(2, 2, figsize=(W, 3.7), layout="constrained")
    (a, b), (c, d) = axes
    r = cv["r"]
    for key, uk, fk, col, ls, lab in STY:
        a.plot(r, cv[uk], color=col, ls=ls, lw=1.0, label=lab, zorder=3)
        b.plot(r, cv[fk], color=col, ls=ls, lw=1.0, zorder=3)
        c.plot(r, cv[fk], color=col, ls=ls, lw=1.0, zorder=3)
    rc_cut, rc_spl, rs = pot["LJ/cut"]["r_c"], pot["LJ/spline"]["r_c"], pot["LJ/spline"]["r_s"]
    for x in (a, b, c):
        for v in (rs, rc_spl, rc_cut):
            x.axvline(v, color=GRID, lw=0.6, zorder=1)
        x.axhline(0, color=INK2, lw=0.6, zorder=1)
    for v, txt in ((rs, "$r_s$"), (rc_spl, "$r_c$ (spline)"), (rc_cut, "$r_c$ (cut)")):
        a.text(v, 0.5, txt, ha="center", va="top", fontsize=6.5, color=INK2,
               bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8})
    a.set_xlim(0.95, 2.8)
    a.set_ylim(-1.15, 0.55)
    a.set_ylabel(r"Pair potential, $u$ ($\varepsilon$)")
    b.set_xlim(0.95, 2.8)
    b.set_ylim(-2.7, 1.0)
    b.set_ylabel(r"Pair force, $F$ ($\varepsilon/\sigma$)")
    c.set_xlim(2.2, 2.7)
    c.set_ylim(-0.085, 0.012)
    c.set_ylabel(r"Pair force, $F$ ($\varepsilon/\sigma$)")
    jump = pot["LJ/cut"]["force_at_r_c"]
    c.annotate(f"LJ/cut: $F$ jumps by {abs(jump):.3f} ε/σ", (rc_cut, jump / 2), xytext=(-8, 0), textcoords="offset points",
               ha="right", va="center", fontsize=6.5, color=INK2)
    b.annotate(f"LJ/spline: $F$ continuous,\nslope of $F$ jumps by {pot['LJ/spline']['slope_jump_at_r_c']:.2f} ε/σ$^2$", (rc_spl, 0.0),
               xytext=(7, 4), textcoords="offset points", ha="left", va="bottom", fontsize=6.5, color=INK2,
               arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.5, "shrinkA": 0, "shrinkB": 2})
    gc, gs = LS["gr"]["LJ/cut"], LS["gr"]["LJ/spline"]
    assert gc["r"] == gs["r"]
    d.plot(gc["r"], [b_ - a_ for a_, b_ in zip(gc["g"], gs["g"])], color=INK, lw=1.0, zorder=3)
    d.axhline(0, color=INK2, lw=0.6, zorder=1)
    d.set_xlim(0.85, 3.6)
    d.set_ylabel(r"Difference, $g_{\mathrm{spline}} - g_{\mathrm{cut}}$ (–)")
    for x in (a, b, c, d):
        x.set_xlabel(r"Distance, $r$ ($\sigma$)")
    title(a, "a", "Pair potential")
    title(b, "b", "Pair force")
    title(c, "c", "Pair force near 2.5 σ")
    title(d, "d", r"Difference of $g(r)$, $\rho^*$ = 0.7, NVE from the same state (LAMMPS)")
    fig.legend(*a.get_legend_handles_labels(), loc="outside upper center", ncols=2)
    save(fig, "lj_cut_vs_spline", "LJ/cut with potential shift against LJ/spline")

# ---- speed and energy drift against system size -------------------------------------------------------------------------
if "scaling" in D:
    S = D["scaling"]
    ENG = [("rattle-f32", "rattle cluster-f32", "rattle f32"), ("rattle-f64", "rattle cluster-f64", "rattle f64"),
           ("rattle-gpu", "rattle Vulkan, Arc 140V", "rattle GPU"), ("gromacs", "GROMACS mixed", "GROMACS"),
           ("gromacs-double", "GROMACS double", "GROMACS"), ("lammps", "LAMMPS", "LAMMPS"),
           ("openmm", "OpenMM CPU", "OpenMM"), ("openmm-ref", "OpenMM Reference (1 thread)", "OpenMM"),
           ("hoomd-cpu", "HOOMD-blue CPU (1 thread)", "HOOMD-blue"), ("espresso", "ESPResSo", "ESPResSo")]
    # the second version of a program: the colour of the program, dashed line and open markers
    SECOND = {"gromacs-double", "openmm-ref"}

    def look(eng, ck):
        return dict(color=C[ck], marker="^" if eng == "rattle-gpu" else "o", mec=C[ck] if eng in SECOND else "white",
                    mfc="white" if eng in SECOND else C[ck], ls="--" if eng in SECOND else "-")
    SYS = (("lj", "LJ/cut"), ("spce", "SPC/E"))

    # speed: time per step for each 1000 atoms; rows: 4 threads (GPU: host thread on 1 core) and 1 thread
    fig, axes = plt.subplots(2, 2, figsize=(W, 4.6), layout="constrained")
    for row, threads in enumerate((4, 1)):
        for col, (sysname, sysl) in enumerate(SYS):
            ax = axes[row, col]
            for eng, lab, ck in ENG:
                t = 1 if eng == "rattle-gpu" else threads
                if eng == "rattle-gpu" and threads == 1:
                    continue
                pts = sorted((r["atoms"], r["us_per_step"] * 1000.0 / r["atoms"]) for r in S["speed"]
                             if r["system"] == sysname and r["engine"] == eng and r["threads"] == t)
                if not pts:
                    continue
                xs, ys = zip(*pts)
                ax.plot(xs, ys, ms=4, mew=0.6, lw=1.2, label=lab, zorder=3, **look(eng, ck))
            ax.set_xscale("log")
            ax.set_yscale("log")
            xs = sorted({r["atoms"] for r in S["speed"] if r["system"] == sysname})
            ax.set_xticks(xs, [f"{x:,}" for x in xs])
            ax.minorticks_off()
            ax.grid(color=GRID, lw=0.5)
            ax.set_axisbelow(True)
            ax.set_xlabel(ATOMS)
            ax.set_ylabel("Time per step and 1000 atoms,\n" + r"$1000\,t_{\mathrm{step}}/N$ (µs)")
            title(ax, "abcd"[2 * row + col], f"{sysl}, {'4 threads (GPU: 1 host thread)' if threads == 4 else '1 thread'}")
    got = {}
    for ax in axes.flat:  # all panels: the 1-thread engines are only in (c, d)
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            got.setdefault(ll, hh)
    l = [lab for _, lab, _ in ENG if lab in got]
    fig.legend([got[x] for x in l], l, loc="outside upper center", ncols=4)
    save(fig, "speed_scaling", "Time per step against system size, Core Ultra 7 258V")

    # drift: slope per atom (a, b) and random-walk coefficient per atom (c, d)
    fig, axes = plt.subplots(2, 2, figsize=(W, 4.8), layout="constrained")
    unit = {"lj": ("ε/τ", "ε²/τ"), "spce": ("kJ/mol/ps", "(kJ/mol)²/ps")}
    for col, (sysname, sysl) in enumerate(SYS):
        rows = [r for r in S["drift"] if r["system"] == sysname]
        xs = sorted({r["atoms"] for r in rows})
        for k, (eng, lab, ck) in enumerate(ENG):
            pts = sorted((r["atoms"], r) for r in rows if r["engine"] == eng)
            if not pts:
                continue
            shift = 1.0 + 0.03 * (k - 4.5)  # move the points a little to the side
            x = [a * shift for a, _ in pts]
            ax = axes[0, col]
            ax.errorbar(x, [r["slope_per_atom"] for _, r in pts], yerr=[r["slope_se_per_atom"] for _, r in pts],
                        ms=3.5, mew=0.6, lw=0.9, elinewidth=0.9, capsize=0, label=lab, zorder=3, **look(eng, ck))
            ax = axes[1, col]
            pos = [r["D_per_atom"] > 0 for _, r in pts]  # the log axis cannot show D <= 0: no point, no error bar
            ax.errorbar(x, [r["D_per_atom"] if ok else float("nan") for ok, (_, r) in zip(pos, pts)],
                        yerr=[r["D_se_per_atom"] if ok else float("nan") for ok, (_, r) in zip(pos, pts)],
                        ms=3.5, mew=0.6, lw=0.9, elinewidth=0.9, capsize=0, zorder=3, **look(eng, ck))
        for row in (0, 1):
            ax = axes[row, col]
            ax.set_xscale("log")
            ax.set_xticks(xs, [f"{x:,}" for x in xs])
            ax.minorticks_off()
            ax.grid(color=GRID, lw=0.5)
            ax.set_axisbelow(True)
            ax.set_xlabel(ATOMS)
        axes[0, col].axhline(0.0, color="#555555", lw=0.6, zorder=1)
        axes[1, col].set_yscale("log")
        axes[0, col].set_ylabel(rf"Drift per atom, $(\mathrm{{d}}E/\mathrm{{d}}t)/N$ ({unit[sysname][0]})")
        axes[1, col].set_ylabel(f"Random walk per atom, $D/N$ ({unit[sysname][1]})")
        title(axes[0, col], "ab"[col], f"{sysl}: slope of the total energy")
        title(axes[1, col], "cd"[col], f"{sysl}: random-walk coefficient")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncols=4)
    save(fig, "drift_scaling", "Energy drift against system size, Core Ultra 7 258V")

# ---- GPU engines against system size, one row per GPU ------------------------------------------------------------------------
if "gpu_compare" in D:
    GC = D["gpu_compare"]
    GSER = (("rattle-vulkan", "rattle Vulkan", C["rattle GPU"], "-", "o"),
            ("gromacs-lf", "GROMACS md, update on GPU", C["GROMACS"], "-", "o"),
            ("gromacs-vv", "GROMACS md-vv", C["GROMACS"], (0, (3, 1.6)), "s"),
            ("openmm-single", "OpenMM single", C["OpenMM"], "-", "o"),
            ("openmm-mixed", "OpenMM mixed", C["OpenMM"], (0, (3, 1.6)), "s"),
            ("lammps-kokkos", "LAMMPS KOKKOS", C["LAMMPS"], "-", "o"),
            ("lammps-gpu", "LAMMPS GPU package", C["LAMMPS"], (0, (3, 1.6)), "s"))
    order = [k for k in ("275HX", "285", "12600K") if k in GC["machines"]]
    fig, axes = plt.subplots(len(order), 2, figsize=(W, 0.4 + 2.0 * len(order)), layout="constrained", squeeze=False)
    for row, mk in enumerate(order):
        m = GC["machines"][mk]
        for col, (bench, name) in enumerate((("lj", "Lennard-Jones"), ("spce", "SPC/E water"))):
            ax = axes[row][col]
            xs = [GC["atoms_1x"][bench] * s ** 3 for s in (1, 2, 3)]
            for key, lab, colr, ls, mkr in GSER:
                v = m["speed"].get(key, {})
                pts = [(x, v.get(f"{bench}_{s}x")) for x, s in zip(xs, (1, 2, 3))]
                pts = [p for p in pts if p[1] is not None]
                if pts:
                    ax.plot([p[0] for p in pts], [p[1] for p in pts], color=colr, ls=ls, marker=mkr, ms=3.8,
                            mec="white", mew=0.5, lw=1.1, label=lab, zorder=3)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xticks(xs, [f"{x:,}".replace(",", "\u2009") for x in xs])
            ax.minorticks_off()
            ax.set_xlim(xs[0] / 1.25, xs[-1] * 1.25)
            ax.set_ylim(8, 1.2e5)
            ax.set_yticks([10, 100, 1000, 10000, 100000], ["10", "100", "1\u2009000", "10\u2009000", "100\u2009000"])
            ax.grid(color=GRID, lw=0.5)
            ax.set_axisbelow(True)
            if row == len(order) - 1:
                ax.set_xlabel(ATOMS)
            if col == 0:
                ax.set_ylabel(US)
            title(ax, "abcdefgh"[2 * row + col], f"{name}, {m['gpu']}")
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside lower center", ncol=4, fontsize=6.5)
    save(fig, "gpu_compare", "Time per MD step of the GPU engines against system size")

# ---- GPU step profile: before and after ---------------------------------------------------------------------------------
if "gpu_profile" in D:
    GPR = D["gpu_profile"]
    GCOL = [C["rattle f32"], C["rattle f64"], C["rattle GPU"], C["GROMACS"], C["LAMMPS"], C["OpenMM"], VIOLET, "#a3a3a3"]
    for mach, M in GPR["machines"].items():
        # The newest pair of versions: 7690cc1 (in `r2`) and b70326f (in `r3`) when they are there.
        split, names = (({"h": M["r2"]["split"]["h"], "q": M["r3"]["split"]["q"]}, {"h": "before", "q": "after"}) if "r3" in M
                        else (M["split"], {"before": "before", "after": "after"}))
        vers = [v for v in names if v in split]
        fig, axes = plt.subplots(3, 1, figsize=(W, 1.0 + 0.62 * 2 * len(vers) * 3 / 2), layout="constrained")
        for pi, (ax, mult) in enumerate(zip(axes, (1, 2, 3))):
            rows = [(s, v) for s in ("spce", "spcfw") for v in vers]
            y = list(range(len(rows) - 1, -1, -1))
            labels, top = [], 0.0
            for yi, (sysn, ver) in zip(y, rows):
                r = split[ver][f"{sysn}_{mult}x"]
                left = 0.0
                for g, c in zip(GPR["groups"], GCOL):
                    w = max(r["groups"][g], 0.0)
                    if w <= 0:
                        continue
                    ax.barh(yi, w, left=left, height=0.66, color=c, edgecolor="white", lw=0.8, zorder=2)
                    left += w
                top = max(top, left)
                ax.text(left, yi, f"  {left:.0f}", ha="left", va="center", fontsize=6.5, color=INK)
                labels.append(f"{'SPC/E' if sysn == 'spce' else 'SPC/Fw'}, {names[ver]}")
            ax.set_yticks(y, labels)
            ax.set_xlim(0, top * 1.12)
            ax.grid(axis="x", color=GRID, lw=0.5)
            ax.set_axisbelow(True)
            rows_axis(ax)
            n_at = split[vers[0]][f"spce_{mult}x"]["atoms"]
            n_txt = f"{n_at:,}".replace(",", "\u2009")
            title(ax, "abc"[pi], f"{n_txt} atoms, PME grid {32 * mult}$^3$")
            if pi == 2:
                ax.set_xlabel(US.replace("Time per step,", "Time per step, sum of the GPU passes and the host time,"))
        fig.legend(handles=[Patch(color=c, label=g) for c, g in zip(GCOL, GPR["groups"])], loc="outside lower center",
                   ncols=4, handlelength=1.0)
        save(fig, f"gpu_profile_{mach}", f"Step profile of rattle Vulkan, {M['gpu'].split(',')[0]}")
