#!/usr/bin/env python3
"""cmplib: shared helpers for the cross-engine comparisons of the master benchmark.

State I/O, engine input writers / runners (LAMMPS, GROMACS, OpenMM, rattle-md driver), readers
(TRR, LAMMPS dump, rattle .frc) and the force-comparison metrics.  Everything is in rattle-md units:
LJ reduced units, or nm / ps / u / kJ/mol for water.
"""
import math
import os
import re
import struct
import subprocess
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
ENV = os.environ.get("MD_ENV", os.path.join(ROOT, ".tools", "md-env"))
GMX = ENV + "/bin/gmx"
LMP = ENV + "/bin/lmp"
ENVPY = ENV + "/bin/python"
NICE = [] if os.nice(0) >= 10 else ["nice", "-n", "10"]

KCAL = 4.184                      # kJ per kcal
F_REAL = KCAL * 10.0              # kcal/mol/A -> kJ/mol/nm
KB = 0.00831446261815324          # kJ/mol/K (rattle-md topology.rt)
KE_RATTLE = 138.93545764438198    # kJ nm / (mol e^2)  (rattle-md topology.rt)
KE_LAMMPS = 332.06371 * KCAL / 10.0   # qqr2e (real units) converted
KE_OPENMM = 138.935456            # ONE_4PI_EPS0 (SimTKOpenMMRealType.h)
# The numbers are the rattle-md WaterSpec values (md/src/topology.rt).
WATER = {
    "spce": dict(rigid=True, m_o=15.9994, m_h=1.008, sig_o=0.316557, eps_o=0.650194, q_o=-0.8476, q_h=0.4238,
                 r_oh=0.1000, d_hh=0.16330, theta_deg=2.0 * math.degrees(math.asin(0.16330 / 0.2000)),
                 kb=0.0, ktheta=0.0, dt=0.002),
    "spcfw": dict(rigid=False, m_o=15.9994, m_h=1.008, sig_o=0.3165492, eps_o=0.6502994552, q_o=-0.8200, q_h=0.4100,
                  r_oh=0.1012, d_hh=2.0 * 0.1012 * math.sin(math.radians(113.24) * 0.5), theta_deg=113.24,
                  kb=443153.3808, ktheta=317.5656, dt=0.0005),
}
SPCE = WATER["spce"]
# LJ/spline (Hafskjold et al. 2019): rs = (26/7)^(1/6) sigma, rc = (67/48) rs
LJS_RS = (26.0 / 7.0) ** (1.0 / 6.0)
LJS_RC = 67.0 / 48.0 * LJS_RS
LJS_A = -24192.0 / 3211.0 / LJS_RS ** 2
LJS_B = -387072.0 / 61009.0 / LJS_RS ** 3


def env_threads(n):
    e = dict(os.environ)
    e["OMP_NUM_THREADS"] = str(n)
    e["GMX_MAXBACKUP"] = "-1"
    e["PYTHONDONTWRITEBYTECODE"] = "1"
    return e


# ----------------------------------------------------------------------------- state files
def load_state(path):
    with open(path) as f:
        h = f.readline().split()
        arr = np.loadtxt(f)
    meta = dict(N=int(h[0]), L=float(h[1]), rc=float(h[2]), dt=float(h[3]), sigma=float(h[4]),
                epsilon=float(h[5]), mass=float(h[6]), ke=float(h[7]), pe=float(h[8]), virial=float(h[9]),
                header=h)
    assert arr.shape[0] == meta["N"]
    return meta, arr[:, 0:3].copy(), arr[:, 3:6].copy(), arr


def write_state(path, meta, pos, vel, q=None):
    """Write a rattle state file with new positions (forces are written as 0; rattle recomputes them)."""
    h = meta["header"]
    with open(path, "w") as f:
        f.write(" ".join(h) + "\n")
        for i in range(len(pos)):
            row = [pos[i, 0], pos[i, 1], pos[i, 2], vel[i, 0], vel[i, 1], vel[i, 2], 0.0, 0.0, 0.0]
            if q is not None:
                row.append(q[i])
            f.write(" ".join(f"{v:.17e}" for v in row) + "\n")


def solve_alpha(rc, rtol=1e-5):
    """The same bisection as PmeParams::auto (erfc(alpha*rc) = rtol)."""
    lo, hi = 0.0, 6.0 / rc
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if math.erfc(mid * rc) > rtol:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def whole(pos, L):
    """Put H1 and H2 of every molecule in the periodic image nearest to their oxygen."""
    out = pos.copy()
    o = out[0::3]
    for k in (1, 2):
        d = out[k::3] - o
        d -= L * np.round(d / L)
        out[k::3] = o + d
    return out


def minimg(d, L):
    return d - L * np.round(d / L)


def water_masses(model, n):
    w = WATER[model]
    return np.tile([w["m_o"], w["m_h"], w["m_h"]], n // 3)


# ----------------------------------------------------------------------------- rattle-md
def read_frc(path):
    with open(path) as f:
        hdr = f.readline()
        arr = np.loadtxt(f)
    kv = dict(re.findall(r"(\w+)=([^\s]+)", hdr))
    return arr, kv


def parse_lammps_dump_frames(path, n, ncol):
    """Frames of a sorted 'dump custom' text file -> array (nframes, n, ncol) without the id column."""
    frames = []
    per = n + 9
    with open(path) as f:
        while True:
            blk = [f.readline() for _ in range(per)]
            if not blk[-1]:
                break
            a = np.array(" ".join(blk[9:]).split(), dtype=np.float64).reshape(n, ncol + 1)
            assert int(a[0, 0]) == 1 and int(a[-1, 0]) == n, "dump not sorted by id"
            frames.append(a[:, 1:])
    return np.array(frames)


def parse_lammps_thermo(text):
    """All thermo rows (list of float lists) of the LAST run, plus the header names."""
    rows, names, on = [], [], False
    for line in text.splitlines():
        s = line.split()
        if s and s[0] == "Step":
            on, names, rows = True, s, []
            continue
        if line.startswith("Loop time"):
            on = False
            continue
        if on and len(s) == len(names):
            try:
                rows.append([float(x) for x in s])
            except ValueError:
                pass
    return names, np.array(rows)


# Extra command-line options of LAMMPS for an accelerator package, for example ["-k", "on", "g", "1", "-sf", "kk"]
# (KOKKOS on one GPU) or ["-sf", "gpu", "-pk", "gpu", "1"] (GPU package). Empty: CPU (OPENMP with more than 1 thread).
LMP_ACCEL = []


def _run_lammps(workdir, threads, timeout):
    omp = ["-sf", "omp", "-pk", "omp", str(threads)] if threads > 1 else []
    if LMP_ACCEL:
        omp = list(LMP_ACCEL)
    r = subprocess.run(NICE + ["timeout", str(timeout), LMP, *omp, "-in", "in.lmp", "-log", "log.lammps", "-screen", "none"],
                       cwd=workdir, env=env_threads(threads), capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"lammps failed in {workdir}: rc={r.returncode} {r.stderr[-400:]}")
    return open(os.path.join(workdir, "log.lammps")).read()


def lammps_lj(workdir, meta, pos, vel, steps, every, threads=1, timeout=3000, th_every=None, pair="cut"):
    """pair='cut'  : LJ cut + potential shift, no tail (pair_style lj/cut, pair_modify shift yes tail no)
    pair='cubic': LJ/spline (pair_style lj/cubic, no argument in this LAMMPS version).
    steps=0: single point with a force dump."""
    os.makedirs(workdir, exist_ok=True)
    N, L = meta["N"], meta["L"]
    with open(os.path.join(workdir, "init.data"), "w") as f:
        f.write("LJ from rattle state\n\n%d atoms\n1 atom types\n\n" % N)
        for ax in "xyz":
            f.write(f"0.0 {L:.17e} {ax}lo {ax}hi\n")
        f.write(f"\nMasses\n\n1 {meta['mass']:.17e}\n\nAtoms # atomic\n\n")
        for i in range(N):
            f.write(f"{i+1} 1 {pos[i,0]:.17e} {pos[i,1]:.17e} {pos[i,2]:.17e}\n")
        f.write("\nVelocities\n\n")
        for i in range(N):
            f.write(f"{i+1} {vel[i,0]:.17e} {vel[i,1]:.17e} {vel[i,2]:.17e}\n")
    s = ["units lj", "atom_style atomic", "boundary p p p", "atom_modify map yes sort 0 0.0",
         "read_data init.data"]
    if pair == "cut":
        s += [f"pair_style lj/cut {meta['rc']:.17g}",
              f"pair_coeff 1 1 {meta['epsilon']:.17g} {meta['sigma']:.17g} {meta['rc']:.17g}",
              "pair_modify shift yes tail no"]
    else:
        s += ["pair_style lj/cubic", f"pair_coeff 1 1 {meta['epsilon']:.17g} {meta['sigma']:.17g}"]
    s += ["neighbor 0.3 bin", "neigh_modify delay 0 every 1 check yes",
          "fix 1 all nve", f"timestep {meta['dt']:.17g}",
          "thermo_style custom step ke pe etotal", "thermo_modify norm no format float %.17g"]
    if steps == 0:
        s += ["thermo 1", "dump d0 all custom 1 forces.dump id x y z fx fy fz",
              "dump_modify d0 sort id format float %.17e", "run 0"]
    else:
        s += [f"thermo {th_every or every}", f"dump d1 all custom {every} traj.dump id x y z",
              "dump_modify d1 sort id format float %.12g", f"run {steps}"]
    with open(os.path.join(workdir, "in.lmp"), "w") as f:
        f.write("\n".join(s) + "\n")
    log = _run_lammps(workdir, threads, timeout)
    names, rows = parse_lammps_thermo(log)
    out = dict(thermo_names=names, thermo=rows, log=log)
    if steps == 0:
        fr = parse_lammps_dump_frames(os.path.join(workdir, "forces.dump"), N, 6)[0]
        out.update(x=fr[:, 0:3], F=fr[:, 3:6], pe=rows[0][names.index("PotEng")])
    return out


def lammps_water(workdir, meta, pos_whole, vel, steps, every, kspace, table=None, threads=1,
                 timeout=3000, shake_tol="1e-8", model="spce", th_every=None):
    """3-site water in LAMMPS real units.
    rigid model, steps=0 : single point, NO constraint fix, zero-force bond/angle styles (exclusions kept).
    rigid model, steps>0 : fix nve + fix shake, thermo every th_every, position dump every `every` steps.
    flexible model       : harmonic bonds and angles, no constraint fix.
    kspace  : list of LAMMPS lines for the kspace set-up.
    """
    os.makedirs(workdir, exist_ok=True)
    w = WATER[model]
    N = meta["N"]
    nm = N // 3
    La = meta["L"] * 10.0
    rca = meta["rc"] * 10.0
    d = [f"{model} from rattle state", "", f"{N} atoms", f"{2*nm} bonds", f"{nm} angles", "",
         "2 atom types", "1 bond types", "1 angle types", "",
         f"0.0 {La:.17e} xlo xhi", f"0.0 {La:.17e} ylo yhi", f"0.0 {La:.17e} zlo zhi", "",
         "Masses", "", f"1 {w['m_o']:.10f}", f"2 {w['m_h']:.10f}", "", "Atoms # full", ""]
    xa = pos_whole * 10.0
    img = np.floor(xa / La).astype(int)
    xw = xa - img * La
    for i in range(N):
        t = 1 if i % 3 == 0 else 2
        q = w["q_o"] if t == 1 else w["q_h"]
        d.append(f"{i+1} {i//3+1} {t} {q:.10f} {xw[i,0]:.17e} {xw[i,1]:.17e} {xw[i,2]:.17e} {img[i,0]} {img[i,1]} {img[i,2]}")
    d += ["", "Velocities", ""]
    for i in range(N):
        d.append(f"{i+1} {vel[i,0]*0.01:.17e} {vel[i,1]*0.01:.17e} {vel[i,2]*0.01:.17e}")
    d += ["", "Bonds", ""]
    b = 1
    for m in range(nm):
        o = 3 * m + 1
        d.append(f"{b} 1 {o} {o+1}"); b += 1
        d.append(f"{b} 1 {o} {o+2}"); b += 1
    d += ["", "Angles", ""]
    for m in range(nm):
        o = 3 * m + 1
        d.append(f"{m+1} 1 {o+1} {o} {o+2}")
    with open(os.path.join(workdir, "water.data"), "w") as f:
        f.write("\n".join(d) + "\n")
    zero_bonded = w["rigid"] and steps == 0
    s = ["units real", "atom_style full", "boundary p p p",
         f"pair_style lj/cut/coul/long {rca:.12f}"]
    s += ["bond_style zero", "angle_style zero"] if zero_bonded else ["bond_style harmonic", "angle_style harmonic"]
    s += ["special_bonds lj/coul 0.0 0.0 0.0", "read_data water.data",
          f"pair_coeff 1 1 {w['eps_o']/KCAL:.15f} {w['sig_o']*10.0:.12f}",
          "pair_coeff 1 2 0.0 1.0", "pair_coeff 2 2 0.0 1.0"]
    pm = "pair_modify shift yes"
    if table is not None:
        pm += f" table {table}"
        if int(table) > 0:
            pm += " tabinner 0.8"
    s.append(pm)
    if zero_bonded:
        s += ["bond_coeff 1 1.0", f"angle_coeff 1 {w['theta_deg']:.10f}"]
    elif w["rigid"]:
        s += [f"bond_coeff 1 1000.0 {w['r_oh']*10.0:.12f}", f"angle_coeff 1 100.0 {w['theta_deg']:.12f}"]
    else:
        # LAMMPS harmonic styles are K (x - x0)^2: K = k/2, converted to kcal/mol/A^2 and kcal/mol/rad^2
        s += [f"bond_coeff 1 {0.5*w['kb']/KCAL/100.0:.15f} {w['r_oh']*10.0:.12f}",
              f"angle_coeff 1 {0.5*w['ktheta']/KCAL:.15f} {w['theta_deg']:.12f}"]
    s += list(kspace)
    s += ["neighbor 1.0 bin", "neigh_modify delay 0 every 1 check yes",
          f"timestep {meta['dt']*1000.0:.10f}", "fix 1 all nve",
          "thermo_style custom step ke pe etotal evdwl ecoul elong ebond eangle",
          "thermo_modify norm no format float %.17g"]
    if steps == 0:
        s += ["thermo 1", "dump d0 all custom 1 forces.dump id xu yu zu fx fy fz",
              "dump_modify d0 sort id format float %.17e", "run 0"]
    else:
        if w["rigid"]:
            s += [f"fix 2 all shake {shake_tol} 100 0 b 1 a 1"]
        s += [f"thermo {th_every or every}",
              f"dump d1 all custom {every} traj.dump id x y z",
              "dump_modify d1 sort id format float %.12g", f"run {steps}"]
    with open(os.path.join(workdir, "in.lmp"), "w") as f:
        f.write("\n".join(s) + "\n")
    log = _run_lammps(workdir, threads, timeout)
    names, rows = parse_lammps_thermo(log)
    out = dict(thermo_names=names, thermo=rows, log=log)
    if steps == 0:
        fr = parse_lammps_dump_frames(os.path.join(workdir, "forces.dump"), N, 6)[0]
        g = lambda k: rows[0][names.index(k)] * KCAL
        out.update(x=fr[:, 0:3] / 10.0, F=fr[:, 3:6] * F_REAL, pe=g("PotEng"), evdwl=g("E_vdwl"),
                   ecoul=g("E_coul"), elong=g("E_long"), ebond=g("E_bond"), eangle=g("E_angle"))
    return out


# ----------------------------------------------------------------------------- GROMACS
def read_trr(path):
    """Minimal XDR reader for GROMACS .trr: list of dict(step, t, box, x, v, f) (arrays float64 copies
    of the stored reals; `prec` tells 4 or 8 byte reals)."""
    data = open(path, "rb").read()
    frames = []
    off = 0
    n_data = len(data)

    def header(off, step64):
        magic, slen, sl2 = struct.unpack_from(">iii", data, off)
        assert magic == 1993, f"bad magic {magic} at {off}"
        o = off + 12 + ((sl2 + 3) // 4) * 4
        sizes = struct.unpack_from(">11i", data, o)
        o += 44
        ir, e, box, vir, pres, top, sym, xs, vs, fs, natoms = sizes
        if box:
            prec = box // 9
        else:
            prec = (xs or vs or fs) // (3 * natoms)
        if step64:
            step, nre = struct.unpack_from(">qi", data, o); o += 12
        else:
            step, nre = struct.unpack_from(">ii", data, o); o += 8
        fmt = ">d" if prec == 8 else ">f"
        t = struct.unpack_from(fmt, data, o)[0]; o += prec
        lam = struct.unpack_from(fmt, data, o)[0]; o += prec
        body = ir + e + box + vir + pres + top + sym + xs + vs + fs
        return dict(step=step, t=t, natoms=natoms, prec=prec, box=box, vir=vir, pres=pres, xs=xs, vs=vs, fs=fs,
                    o=o, end=o + body)

    # detect the width of the step field from the first frame
    step64 = False
    h = header(0, False)
    if not (h["end"] == n_data or struct.unpack_from(">i", data, h["end"])[0] == 1993):
        step64 = True
        h = header(0, True)
        assert h["end"] == n_data or struct.unpack_from(">i", data, h["end"])[0] == 1993, "cannot parse trr"
    while off < n_data:
        h = header(off, step64)
        o = h["o"]
        dt = ">f8" if h["prec"] == 8 else ">f4"
        fr = dict(step=h["step"], t=h["t"], prec=h["prec"])
        for key, size, shape in (("box", h["box"], (3, 3)), ("vir", h["vir"], (3, 3)), ("pres", h["pres"], (3, 3)),
                                 ("x", h["xs"], (h["natoms"], 3)), ("v", h["vs"], (h["natoms"], 3)),
                                 ("f", h["fs"], (h["natoms"], 3))):
            if size:
                fr[key] = np.frombuffer(data, dtype=dt, count=size // h["prec"], offset=o).reshape(shape).astype(np.float64)
                o += size
        frames.append(fr)
        off = h["end"]
    return frames


def gmx_energy(workdir, edr="run.edr", terms=("Potential", "Kinetic-En.", "Total-Energy")):
    """Energy terms with -dp: dict name -> array, plus 't'."""
    sel = "\n".join(terms) + "\n\n"
    out = os.path.join(workdir, "energy.xvg")
    if os.path.exists(out):
        os.remove(out)
    r = subprocess.run([GMX, "energy", "-f", edr, "-o", "energy.xvg", "-dp"], cwd=workdir, input=sel,
                       capture_output=True, text=True, env=env_threads(1))
    if r.returncode != 0 or not os.path.exists(out):
        raise RuntimeError("gmx energy failed: " + r.stderr[-600:])
    names, rows = [], []
    for line in open(out):
        m = re.match(r'@ s(\d+) legend "(.*)"', line)
        if m:
            names.append(m.group(2))
        elif line[:1] not in "#@" and line.strip():
            rows.append([float(x) for x in line.split()])
    a = np.array(rows)
    res = {"t": a[:, 0]}
    for k, nme in enumerate(names):
        res[nme] = a[:, k + 1]
    return res


def gmx_run(workdir, threads=2, timeout=3000, pme=True):
    env = env_threads(threads)
    r = subprocess.run(NICE + [GMX, "grompp", "-f", "run.mdp", "-c", "conf.g96", "-p", "topol.top", "-o", "run.tpr",
                               "-maxwarn", "5"], cwd=workdir, env=env, capture_output=True, text=True)
    open(os.path.join(workdir, "grompp.out"), "w").write(r.stdout + r.stderr)
    if r.returncode != 0:
        raise RuntimeError("grompp failed: " + r.stderr[-1500:])
    cmd = NICE + ["timeout", str(timeout), GMX, "mdrun", "-s", "run.tpr", "-deffnm", "run", "-ntmpi", "1",
                  "-ntomp", str(threads), "-nb", "cpu", "-pin", "off", "-noconfout"]
    if pme:
        cmd += ["-pme", "cpu"]
    r = subprocess.run(cmd, cwd=workdir, env=env, capture_output=True, text=True)
    open(os.path.join(workdir, "mdrun.out"), "w").write(r.stdout + r.stderr)
    if r.returncode != 0:
        raise RuntimeError("mdrun failed: " + r.stderr[-1500:])


def _g96(path, title, names_fn, pos, vel, L):
    """Full-precision .g96 (15.11f keeps the f64 text far below the f32 rounding of GROMACS).
    The residue and atom numbers wrap at 5 and 7 digits, as in GROMACS: the columns are fixed."""
    g = ["TITLE", title, "END", "POSITION"]
    for i in range(len(pos)):
        res, rn, an = names_fn(i)
        g.append(f"{res % 100000:5d} {rn:<5s} {an:<5s}{(i + 1) % 10000000:7d}{pos[i,0]:15.11f}{pos[i,1]:15.11f}{pos[i,2]:15.11f}")
    g += ["END", "VELOCITY"]
    for i in range(len(pos)):
        res, rn, an = names_fn(i)
        g.append(f"{res % 100000:5d} {rn:<5s} {an:<5s}{(i + 1) % 10000000:7d}{vel[i,0]:15.11f}{vel[i,1]:15.11f}{vel[i,2]:15.11f}")
    g += ["END", "BOX", f"{L:15.11f}{L:15.11f}{L:15.11f}", "END"]
    open(path, "w").write("\n".join(g) + "\n")


def gmx_lj_files(workdir, meta, pos, vel, steps, every, nstlist=5, xout=0, fout=0, th_every=None):
    os.makedirs(workdir, exist_ok=True)
    n, L, rc, dt = meta["N"], meta["L"], meta["rc"], meta["dt"]
    rlist = min(rc + 0.3, 0.49 * L)
    ne = th_every or every
    top = f"""[ defaults ]
1 2 no 1.0 1.0

[ atomtypes ]
AR {meta['mass']:.10f} 0.0 A {meta['sigma']:.10f} {meta['epsilon']:.10f}

[ moleculetype ]
AR 0

[ atoms ]
1 AR 1 AR AR 1 0.0 {meta['mass']:.10f}

[ system ]
LJ Fluid

[ molecules ]
AR {n}
"""
    open(os.path.join(workdir, "topol.top"), "w").write(top)
    _g96(os.path.join(workdir, "conf.g96"), "LJ fluid", lambda i: (i + 1, "AR", "AR"), pos, vel, L)
    mdp = f"""integrator               = md-vv
dt                       = {dt:.10f}
nsteps                   = {steps}
nstlog                   = {every}
nstenergy                = {ne}
nstcalcenergy            = {ne}
nstxout                  = {xout}
nstvout                  = 0
nstfout                  = {fout}
cutoff-scheme            = Verlet
verlet-buffer-tolerance  = -1
rlist                    = {rlist:.6f}
nstlist                  = {nstlist}
coulombtype              = Cut-off
rcoulomb                 = {rc:.10f}
vdwtype                  = Cut-off
vdw-modifier             = Potential-shift-Verlet
rvdw                     = {rc:.10f}
DispCorr                 = no
tcoupl                   = no
pcoupl                   = no
comm-mode                = None
pbc                      = xyz
constraints              = none
continuation             = yes
"""
    open(os.path.join(workdir, "run.mdp"), "w").write(mdp)


def gmx_water_files(workdir, meta, pos_whole, vel, steps, every, pme_grid=32, nstlist=5, xout=0, fout=0,
                    extra_mdp="", model="spce", th_every=None):
    os.makedirs(workdir, exist_ok=True)
    w = WATER[model]
    n, L, rc, dt = meta["N"], meta["L"], meta["rc"], meta["dt"]
    rlist = min(rc + 0.15, 0.49 * L)
    ne = th_every or every
    if w["rigid"]:
        bonded = f"[ settles ]\n1 1 {w['r_oh']:.6f} {w['d_hh']:.6f}\n"
    else:
        bonded = (f"[ bonds ]\n1 2 1 {w['r_oh']:.6f} {w['kb']:.4f}\n1 3 1 {w['r_oh']:.6f} {w['kb']:.4f}\n\n"
                  f"[ angles ]\n2 1 3 1 {w['theta_deg']:.4f} {w['ktheta']:.4f}\n")
    top = f"""[ defaults ]
1 2 no 1.0 1.0

[ atomtypes ]
OW {w['m_o']:.4f} 0.0 A {w['sig_o']:.10f} {w['eps_o']:.10f}
HW {w['m_h']:.4f} 0.0 A 0.0 0.0

[ moleculetype ]
SOL 2

[ atoms ]
1 OW 1 SOL OW 1 {w['q_o']:.8f} {w['m_o']:.4f}
2 HW 1 SOL HW1 1 {w['q_h']:.8f} {w['m_h']:.4f}
3 HW 1 SOL HW2 1 {w['q_h']:.8f} {w['m_h']:.4f}

{bonded}
[ exclusions ]
1 2 3
2 1 3
3 1 2

[ system ]
Water

[ molecules ]
SOL {n//3}
"""
    open(os.path.join(workdir, "topol.top"), "w").write(top)
    nm = ["OW", "HW1", "HW2"]
    _g96(os.path.join(workdir, "conf.g96"), model, lambda i: (i // 3 + 1, "SOL", nm[i % 3]), pos_whole, vel, L)
    mdp = f"""integrator               = md-vv
dt                       = {dt:.10f}
nsteps                   = {steps}
nstlog                   = {every}
nstenergy                = {ne}
nstcalcenergy            = {ne}
nstxout                  = {xout}
nstvout                  = 0
nstfout                  = {fout}
cutoff-scheme            = Verlet
verlet-buffer-tolerance  = -1
rlist                    = {rlist:.6f}
nstlist                  = {nstlist}
coulombtype              = PME
rcoulomb                 = {rc:.10f}
ewald-rtol               = 1e-5
pme-order                = 4
fourier-nx               = {pme_grid}
fourier-ny               = {pme_grid}
fourier-nz               = {pme_grid}
vdwtype                  = Cut-off
vdw-modifier             = Potential-shift-Verlet
rvdw                     = {rc:.10f}
DispCorr                 = no
tcoupl                   = no
pcoupl                   = no
comm-mode                = None
pbc                      = xyz
constraints              = none
continuation             = yes
{extra_mdp}"""
    open(os.path.join(workdir, "run.mdp"), "w").write(mdp)


# ----------------------------------------------------------------------------- metrics
def fstats(F, Fref, pe=None, pe_ref=None, exclude=None):
    """Per-atom force deviation statistics.  `exclude`: boolean mask of atoms left out of the bulk
    statistics (reported separately by the caller)."""
    d = F - Fref
    dn = np.sqrt((d * d).sum(1))
    fn2 = (Fref * Fref).sum(1)
    keep = np.ones(len(F), bool) if exclude is None else ~exclude
    rms_d = math.sqrt((dn[keep] ** 2).mean())
    rms_f = math.sqrt(fn2[keep].mean())
    worst = np.argsort(-dn)[:5]
    return dict(rms=rms_d, max=float(dn[keep].max()), rel=rms_d / rms_f, rms_f=rms_f,
                net=float(np.linalg.norm(F.sum(0))), net_ref=float(np.linalg.norm(Fref.sum(0))),
                dpe=None if pe is None or pe_ref is None else pe - pe_ref,
                worst=[(int(i), float(dn[i])) for i in worst], dn=dn)


def fmt_stats(name, s, with_pe=True):
    w = " ".join(f"{i}:{v:.2e}" for i, v in s["worst"])
    dpe = "      n/a" if s["dpe"] is None else f"{s['dpe']:+.3e}"
    return f"{name:<34s} {s['rms']:.3e} {s['max']:.3e} {s['rel']:.3e} {s['net']:.3e} {dpe}  [{w}]"


def pick(s, keys=("rms", "max", "rel", "net", "dpe", "worst")):
    return {k: s[k] for k in keys if k in s}


# ----------------------------------------------------------------------------- OpenMM
def omm_lj_system(meta, spline=False):
    """spline=False: LJ cut at rc with potential shift.  spline=True: LJ/spline (Hafskjold et al. 2019)."""
    import openmm as mm
    N, L, rc = meta["N"], meta["L"], meta["rc"]
    sig, eps = meta["sigma"], meta["epsilon"]
    system = mm.System()
    system.setDefaultPeriodicBoxVectors(mm.Vec3(L, 0, 0), mm.Vec3(0, L, 0), mm.Vec3(0, 0, L))
    for _ in range(N):
        system.addParticle(meta["mass"])
    if spline:
        rs, rcs = LJS_RS * sig, LJS_RC * sig
        a, b = LJS_A * eps / sig ** 2, LJS_B * eps / sig ** 3
        expr = (f"select(step(r-{rs:.17e}), ({a:.17e})*(r-{rcs:.17e})^2 + ({b:.17e})*(r-{rcs:.17e})^3, "
                f"4*{eps:.17e}*(({sig:.17e}/r)^12 - ({sig:.17e}/r)^6))")
        nb = mm.CustomNonbondedForce(expr)
        nb.setCutoffDistance(rcs)
    else:
        s6 = (sig / rc) ** 6
        vshift = 4.0 * eps * (s6 * s6 - s6)
        nb = mm.CustomNonbondedForce(f"4*{eps:.17e}*(({sig:.17e}/r)^12 - ({sig:.17e}/r)^6) - ({vshift:.17e})")
        nb.setCutoffDistance(rc)
    nb.setNonbondedMethod(mm.CustomNonbondedForce.CutoffPeriodic)
    nb.setUseLongRangeCorrection(False)
    nb.setUseSwitchingFunction(False)
    for _ in range(N):
        nb.addParticle([])
    system.addForce(nb)
    return system


def omm_water_system(meta, method="pme", alpha=None, grid=32, tol=None, rigid=False, model="spce"):
    """3-site water NonbondedForce.  method 'pme' (alpha, grid given) or 'ewald' / 'pme_tol' (tolerance given).
    Flexible models get HarmonicBondForce + HarmonicAngleForce; `rigid=True` adds the 3 constraints."""
    import openmm as mm
    w = WATER[model]
    N, L, rc = meta["N"], meta["L"], meta["rc"]
    system = mm.System()
    system.setDefaultPeriodicBoxVectors(mm.Vec3(L, 0, 0), mm.Vec3(0, L, 0), mm.Vec3(0, 0, L))
    nb = mm.NonbondedForce()
    nb.setCutoffDistance(rc)
    nb.setUseDispersionCorrection(False)
    nb.setUseSwitchingFunction(False)
    if method == "pme":
        nb.setNonbondedMethod(mm.NonbondedForce.PME)
        nb.setPMEParameters(alpha, grid, grid, grid)
    elif method == "pme_tol":
        nb.setNonbondedMethod(mm.NonbondedForce.PME)
        nb.setEwaldErrorTolerance(tol)
    elif method == "ewald":
        nb.setNonbondedMethod(mm.NonbondedForce.Ewald)
        nb.setEwaldErrorTolerance(tol)
    else:
        raise ValueError(method)
    bf = af = None
    if not w["rigid"]:
        bf, af = mm.HarmonicBondForce(), mm.HarmonicAngleForce()
    for m in range(N // 3):
        o, h1, h2 = 3 * m, 3 * m + 1, 3 * m + 2
        system.addParticle(w["m_o"]); system.addParticle(w["m_h"]); system.addParticle(w["m_h"])
        nb.addParticle(w["q_o"], w["sig_o"], w["eps_o"])
        nb.addParticle(w["q_h"], 1.0, 0.0)
        nb.addParticle(w["q_h"], 1.0, 0.0)
        nb.addException(o, h1, 0.0, 1.0, 0.0)
        nb.addException(o, h2, 0.0, 1.0, 0.0)
        nb.addException(h1, h2, 0.0, 1.0, 0.0)
        if not w["rigid"]:
            bf.addBond(o, h1, w["r_oh"], w["kb"])
            bf.addBond(o, h2, w["r_oh"], w["kb"])
            af.addAngle(h1, o, h2, math.radians(w["theta_deg"]), w["ktheta"])
        elif rigid:
            system.addConstraint(o, h1, w["r_oh"])
            system.addConstraint(o, h2, w["r_oh"])
            system.addConstraint(h1, h2, w["d_hh"])
    system.addForce(nb)
    if bf is not None:
        system.addForce(bf)
        system.addForce(af)
    return system, nb


def omm_single_point(system, pos, platform="Reference", threads=1, nb=None):
    import openmm as mm
    from openmm import unit
    integ = mm.VerletIntegrator(0.001)
    plat = mm.Platform.getPlatformByName(platform)
    props = {"Threads": str(threads)} if platform == "CPU" else {}
    ctx = mm.Context(system, integ, plat, props)
    ctx.setPositions(pos)
    st = ctx.getState(getEnergy=True, getForces=True)
    F = np.array(st.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer), dtype=np.float64)
    pe = st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    out = dict(F=F, pe=pe)
    if nb is not None:
        try:
            out["pme"] = nb.getPMEParametersInContext(ctx)
        except Exception as exc:  # the Ewald method has no PME parameters
            out["pme"] = str(exc)[:80]
    del ctx, integ
    return out


def omm_traj(system, pos, vel, dt, steps, every, out_path, platform="CPU", threads=2, constrained=False,
             log=None, th_every=None):
    """Leap-frog Verlet NVE.  The start velocities v(0) are converted to the leap-frog start
    v(-dt/2) = v(0) - (dt/2) F(0)/m (then projected on the velocity constraints) so that the
    trajectory starts from the same phase-space point as the velocity-Verlet engines.
    The kinetic energy that OpenMM reports for this integrator is the time-centred one."""
    import openmm as mm
    from openmm import unit
    chunk = th_every or every
    assert every % chunk == 0
    integ = mm.VerletIntegrator(dt)
    if constrained:
        integ.setConstraintTolerance(1e-8)
    plat = mm.Platform.getPlatformByName(platform)
    props = {"Threads": str(threads)} if platform == "CPU" else {}
    ctx = mm.Context(system, integ, plat, props)
    ctx.setPositions(pos)
    st = ctx.getState(getForces=True, getEnergy=True)
    F = np.array(st.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer), dtype=np.float64)
    masses = np.array([system.getParticleMass(i).value_in_unit(unit.dalton) for i in range(system.getNumParticles())])
    vhalf = vel - 0.5 * dt * F / masses[:, None]
    ctx.setVelocities(vhalf)
    if constrained:
        ctx.applyVelocityConstraints(1e-10)
    rows = []
    with open(out_path, "wb") as fh:
        def sample(step, with_frame):
            s = ctx.getState(getPositions=with_frame, getEnergy=True)
            if with_frame:
                x = np.array(s.getPositions(asNumpy=True).value_in_unit(unit.nanometer), dtype=np.float32)
                fh.write(x.astype("<f4").tobytes())
            ke = s.getKineticEnergy().value_in_unit(unit.kilojoule_per_mole)
            pe = s.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
            rows.append((step, ke, pe, ke + pe))
            if log is not None:
                log.write(f"TH {step} {ke:.10e} {pe:.10e} {ke+pe:.10e}\n")
                if with_frame:
                    log.flush()
        sample(0, True)
        done = 0
        while done < steps:
            integ.step(chunk)
            done += chunk
            sample(done, done % every == 0)
    return np.array(rows)
