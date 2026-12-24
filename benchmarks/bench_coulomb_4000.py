#!/usr/bin/env python3
"""
Single-core validation and benchmark script for 4,000 charged Lennard-Jones particles with PME.

The workload uses `taskset -c 0` on one CPU core for 1,000 NVE steps.
Parameters: `N = 4000` (`+1/-1` charges, `k_e = 1.0`), `rho* = 0.7`, `T* = 2.0`,
`L = 17.8781`, `rc = 2.5`, `dt* = 0.005`, 4-point PME, `40x40x40` grid, and `alpha = 1.24936`.

This benchmark compares five engines:
  - Rattle MD `cluster-f32` (two-stage NBNxM `4x8` with SIMD 3D R2C/C2R PME).
  - Rattle MD `cluster-f64` (two-stage NBNxM `4x4` with f64 3D R2C/C2R PME).
  - GROMACS 2026.3 (`f32` `AVX2_256` NBNxM with `40x40x40` PME on 1 thread).
  - LAMMPS 2025 (`f64` `lj/cut/coul/long` with `40x40x40` `pppm` on 1 thread).
  - OpenMM 8.6.1 CPU (`f32` SIMD `NonbondedForce` with `40x40x40` PME on 1 thread).
"""

import math
import os
import re
import statistics
import subprocess
import sys
import time
import numpy as np

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
if BENCH_DIR not in sys.path:
    sys.path.insert(0, BENCH_DIR)
import compare_engines as ce
import bench_supercritical_4000 as b4k

GMX_KE = 138.93545764438198
OMM_KE = 138.935456
PME_GRID = 40
PME_ALPHA = 1.249360341391378  # Accurate root of `erfc(alpha * 2.5) = 1e-5`.


def load_charged_state(path: str):
    with open(path) as f:
        lines = [l.strip() for l in f if l.strip()]
    h = lines[0].split()
    meta = {
        "N": int(h[0]), "L": float(h[1]), "rc": float(h[2]), "dt": float(h[3]),
        "sigma": float(h[4]), "epsilon": float(h[5]), "mass": float(h[6]),
        "ke": float(h[7]), "pe": float(h[8]), "virial": float(h[9]),
    }
    arr = np.array([[float(x) for x in line.split()] for line in lines[1:]], dtype=np.float64)
    return meta, arr[:, 0:3], arr[:, 3:6], arr[:, 6:9], arr[:, 9]


def bench_rattle_coulomb(md_sim, state_path, engine, steps, extra_args=None, reps=3):
    times = []
    last_out = ""
    pe0 = 0.0
    de = 0.0
    for _ in range(reps):
        cmd = [
            md_sim, "--comm-every", "0", "--engine", "nlist", "--threads", "1", "--load-state", state_path, "--equil", "0", "--steps", str(steps),
            "--print-every", str(steps), "--engine", engine,
            "--pme-grid", str(PME_GRID), "--pme-alpha", f"{PME_ALPHA:.12f}",
        ] + (extra_args or [])
        res = b4k.pinned_run(cmd)
        last_out = res.stdout
        m = re.search(r"wall_s=([0-9.eE+-]+)", last_out)
        times.append(float(m.group(1)) * 1000.0)
    for line in last_out.splitlines():
        if line.startswith("NVE "):
            cols = line.split()
            if int(cols[1]) == 0:
                pe0 = float(cols[4])
    dm = re.search(r"max\|dE/E0\|=([0-9.eE+-]+)", last_out)
    if dm:
        de = float(dm.group(1))
    return statistics.median(times), pe0, de, last_out


def bench_lammps_coulomb(meta, pos, vel, chg, steps, reps=3):
    lmp_dir = os.path.join(ce.WORKDIR, "lammps_coul4000")
    os.makedirs(lmp_dir, exist_ok=True)
    data_path = os.path.join(lmp_dir, "init.data")
    L = meta["L"]
    with open(data_path, "w") as f:
        f.write("Charged LJ molten salt\n\n")
        f.write(f"{meta['N']} atoms\n1 atom types\n\n")
        f.write(f"0.0 {L:.17e} xlo xhi\n0.0 {L:.17e} ylo yhi\n0.0 {L:.17e} zlo zhi\n\n")
        f.write(f"Masses\n\n1 {meta['mass']:.17e}\n\n")
        f.write("Atoms # charge\n\n")
        for i in range(meta["N"]):
            f.write(f"{i+1} 1 {chg[i]:.17e} {pos[i,0]:.17e} {pos[i,1]:.17e} {pos[i,2]:.17e}\n")
        f.write("\nVelocities\n\n")
        for i in range(meta["N"]):
            f.write(f"{i+1} {vel[i,0]:.17e} {vel[i,1]:.17e} {vel[i,2]:.17e}\n")

    in_path = os.path.join(lmp_dir, "in.coul")
    with open(in_path, "w") as f:
        f.write("\n".join([
            "units lj", "atom_style charge", "boundary p p p",
            "atom_modify map yes sort 0 0.0",
            f"read_data {data_path}",
            f"pair_style lj/cut/coul/long {meta['rc']:.17e}",
            f"pair_coeff 1 1 {meta['epsilon']:.17e} {meta['sigma']:.17e} {meta['rc']:.17e}",
            "pair_modify shift yes tail no",
            "kspace_style pppm 1.0e-5",
            f"kspace_modify mesh {PME_GRID} {PME_GRID} {PME_GRID} order 4 gewald {PME_ALPHA:.12f}",
            "neighbor 0.3 bin", "neigh_modify delay 0 every 1 check yes",
            "fix 1 all nve", f"timestep {meta['dt']:.17e}",
            f"thermo {steps}", "thermo_style custom step ke pe etotal temp press",
            "thermo_modify norm no format float %.17g",
            f"run {steps}",
        ]) + "\n")

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    times = []
    pe0 = 0.0
    de = 0.0
    for _ in range(reps):
        res = b4k.pinned_run([ce.LMP_BIN, "-in", in_path, "-log", "none"], cwd=lmp_dir, env=env)
        m = re.search(r"Loop time of ([0-9.eE+-]+) on", res.stdout)
        times.append(float(m.group(1)) * 1000.0)
        es = []
        pes = []
        in_t = False
        for line in res.stdout.splitlines():
            s = line.strip()
            if s.startswith("Step "): in_t = True; continue
            if s.startswith("Loop time"): in_t = False; continue
            if in_t:
                cols = s.split()
                if len(cols) >= 4:
                    pes.append(float(cols[2]))
                    es.append(float(cols[3]))
        if pes:
            pe0 = pes[0]
        if len(es) >= 2:
            de = abs(es[-1] - es[0]) / abs(es[0])
    return statistics.median(times), pe0, de


def bench_gromacs_coulomb(meta, pos, vel, chg, steps, reps=3):
    gmx_dir = os.path.join(ce.WORKDIR, "gromacs_coul4000")
    os.makedirs(gmx_dir, exist_ok=True)
    N = meta["N"]
    L = meta["L"]
    q_scale = 1.0 / math.sqrt(GMX_KE)

    top_path = os.path.join(gmx_dir, "topol.top")
    with open(top_path, "w") as f:
        f.write("[ defaults ]\n1 2 no 1.0 1.0\n\n")
        f.write("[ atomtypes ]\n")
        f.write(f"POS  {meta['mass']:.12f}  {q_scale:.15e}  A  {meta['sigma']:.12f}  {meta['epsilon']:.12f}\n")
        f.write(f"NEG  {meta['mass']:.12f}  {-q_scale:.15e}  A  {meta['sigma']:.12f}  {meta['epsilon']:.12f}\n\n")
        f.write("[ moleculetype ]\nSALT 0\n\n[ atoms ]\n")
        for i in range(N):
            atype = "POS" if chg[i] > 0 else "NEG"
            qval = chg[i] * q_scale
            f.write(f"{i+1} {atype} 1 SALT {atype} {i+1} {qval:.15e} {meta['mass']:.12f}\n")
        f.write("\n[ system ]\nCharged LJ Fluid\n\n[ molecules ]\nSALT 1\n")

    g96_path = os.path.join(gmx_dir, "conf.g96")
    with open(g96_path, "w") as f:
        f.write("TITLE\nCharged LJ\nEND\nPOSITION\n")
        for i in range(N):
            aname = "POS" if chg[i] > 0 else "NEG"
            f.write(f"{1:5d} {'SALT':<5s} {aname:<5s}{i+1:6d}{pos[i,0]:15.9f}{pos[i,1]:15.9f}{pos[i,2]:15.9f}\n")
        f.write("END\nVELOCITY\n")
        for i in range(N):
            aname = "POS" if chg[i] > 0 else "NEG"
            f.write(f"{1:5d} {'SALT':<5s} {aname:<5s}{i+1:6d}{vel[i,0]:15.9f}{vel[i,1]:15.9f}{vel[i,2]:15.9f}\n")
        f.write(f"END\nBOX\n{L:15.9f}{L:15.9f}{L:15.9f}\nEND\n")

    mdp_path = os.path.join(gmx_dir, "md.mdp")
    with open(mdp_path, "w") as f:
        f.write("\n".join([
            "integrator = md-vv",
            f"dt = {meta['dt']:.12f}",
            f"nsteps = {steps}",
            "comm-mode = None",
            "cutoff-scheme = Verlet",
            "nstlist = 10",
            "verlet-buffer-tolerance = -1",
            f"rlist = {meta['rc'] + 0.25:.6f}",
            "coulombtype = PME",
            "coulomb-modifier = None",
            f"rcoulomb = {meta['rc']:.12f}",
            "ewald-rtol = 1e-5",
            "pme-order = 4",
            f"fourier-nx = {PME_GRID}",
            f"fourier-ny = {PME_GRID}",
            f"fourier-nz = {PME_GRID}",
            "vdwtype = Cut-off",
            "vdw-modifier = Potential-shift-Verlet",
            f"rvdw = {meta['rc']:.12f}",
            "DispCorr = no",
            "tcoupl = no",
            "pcoupl = no",
            "nstxout = 0", "nstvout = 0", "nstfout = 0",
            f"nstenergy = {steps}",
            f"nstcalcenergy = {steps}",
            f"nstlog = {steps}",
        ]) + "\n")

    tpr = os.path.join(gmx_dir, "topol.tpr")
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    subprocess.run([ce.GMX_BIN, "grompp", "-f", mdp_path, "-c", g96_path, "-p", top_path, "-o", tpr, "-maxwarn", "5"],
                   capture_output=True, text=True, check=True, cwd=gmx_dir, env=env)
    times = []
    for _ in range(reps):
        b4k.pinned_run([ce.GMX_BIN, "mdrun", "-s", tpr, "-deffnm", "run", "-nt", "1", "-nb", "cpu", "-pme", "cpu", "-pin", "off"],
                       cwd=gmx_dir, env=env)
        with open(os.path.join(gmx_dir, "run.log")) as f:
            txt = f.read()
        m = re.search(r"Time:\s+[0-9.]+\s+([0-9.]+)", txt)
        times.append(float(m.group(1)) * 1000.0)
    pe_xvg = os.path.join(gmx_dir, "pe.xvg")
    et_xvg = os.path.join(gmx_dir, "etot.xvg")
    subprocess.run([ce.GMX_BIN, "energy", "-f", os.path.join(gmx_dir, "run.edr"), "-o", pe_xvg],
                   input="Potential\n0\n", capture_output=True, text=True, check=True, cwd=gmx_dir, env=env)
    subprocess.run([ce.GMX_BIN, "energy", "-f", os.path.join(gmx_dir, "run.edr"), "-o", et_xvg],
                   input="Total-Energy\n0\n", capture_output=True, text=True, check=True, cwd=gmx_dir, env=env)
    pes = [float(l.split()[1]) for l in open(pe_xvg) if l.strip() and not l.startswith(("#", "@"))]
    es = [float(l.split()[1]) for l in open(et_xvg) if l.strip() and not l.startswith(("#", "@"))]
    pe0 = pes[0] if pes else 0.0
    de = abs(es[-1] - es[0]) / abs(es[0]) if len(es) >= 2 else 0.0
    return statistics.median(times), pe0, de


def bench_openmm_coulomb(state_path, steps, reps=3):
    code = f"""
import math, sys, time
import numpy as np
import openmm as mm
from openmm import unit
sys.path.insert(0, {repr(BENCH_DIR)})
import bench_coulomb_4000 as bc

meta, pos, vel, _, chg = bc.load_charged_state({repr(state_path)})
N = meta['N']; L = meta['L']
q_scale = 1.0 / math.sqrt({OMM_KE})
system = mm.System()
system.setDefaultPeriodicBoxVectors(mm.Vec3(L,0,0), mm.Vec3(0,L,0), mm.Vec3(0,0,L))
nb = mm.NonbondedForce()
nb.setNonbondedMethod(mm.NonbondedForce.PME)
nb.setCutoffDistance(meta['rc'])
nb.setUseDispersionCorrection(False)
nb.setPMEParameters({PME_ALPHA:.12f}, {PME_GRID}, {PME_GRID}, {PME_GRID})
for i in range(N):
    system.addParticle(meta['mass'])
    nb.addParticle(float(chg[i] * q_scale), meta['sigma'], meta['epsilon'])
system.addForce(nb)
integrator = mm.VerletIntegrator(meta['dt'])
platform = mm.Platform.getPlatformByName('CPU')
ctx = mm.Context(system, integrator, platform, {{'Threads': '1'}})
ctx.setPositions([mm.Vec3(float(p[0]), float(p[1]), float(p[2])) for p in pos])
ctx.setVelocities([mm.Vec3(float(v[0]), float(v[1]), float(v[2])) for v in vel])
st0 = ctx.getState(getEnergy=True)
pe0 = st0.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
e0 = pe0 + st0.getKineticEnergy().value_in_unit(unit.kilojoule_per_mole)
t0 = time.perf_counter()
integrator.step({steps})
st1 = ctx.getState(getEnergy=True)
t1 = time.perf_counter()
e1 = st1.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole) + st1.getKineticEnergy().value_in_unit(unit.kilojoule_per_mole)
print(f"{{(t1-t0)*1000.0:.6f}} {{pe0:.6f}} {{abs(e1-e0)/abs(e0):.6e}}")
"""
    times = []
    pe0 = 0.0
    de = 0.0
    for _ in range(reps):
        res = b4k.pinned_run([sys.executable, "-c", code])
        parts = res.stdout.strip().split()
        times.append(float(parts[0]))
        pe0 = float(parts[1])
        de = float(parts[2])
    return statistics.median(times), pe0, de


def main():
    os.makedirs(ce.WORKDIR, exist_ok=True)
    print("=== 1. Building Rattle MD (with PME + SIMD clusters) & Running Unit Tests ===")
    test_bin, md_sim = b4k.build_with_simd()
    res = subprocess.run([test_bin, "--test-threads=4"], capture_output=True, text=True, check=True)
    print(res.stdout.strip())

    st_path = os.path.join(ce.WORKDIR, "coulomb_4000.state")
    if not os.path.exists(st_path):
        print("\nEquilibrating 4,000-atom charged LJ molten salt (q=+/-1.0, rho*=0.7, T*=2.0)...")
        subprocess.run([
            md_sim, "--comm-every", "0", "--engine", "nlist", "--threads", "1", "--cells", "10", "--density", "0.7", "--temp", "2.0", "--dt", "0.005",
            "--charge", "1.0", "--pme-grid", str(PME_GRID), "--pme-alpha", f"{PME_ALPHA:.12f}",
            "--equil", "200", "--steps", "0", "--seed", "42", "--dump-state", st_path,
        ], capture_output=True, text=True, check=True)
    meta, pos0, vel0, _, chg0 = load_charged_state(st_path)

    steps = 1000
    print(f"\n=== 2. Single P-Core (taskset -c 0, median of 3 runs) Charged LJ + PME Benchmark ===")
    print(f"System: N={meta['N']} (+/-1.0 charges, k_e=1.0), rho*=0.7, T*=2.0, L={meta['L']:.4f}, rc={meta['rc']}, PME K={PME_GRID}, alpha={PME_ALPHA:.5f}, {steps} NVE steps\n")

    t_c32, pe_c32, de_c32, _ = bench_rattle_coulomb(md_sim, st_path, "cluster-f32", steps, ["--skin-outer", "1.15", "--skin-inner", "0.25"])
    t_c64, pe_c64, de_c64, _ = bench_rattle_coulomb(md_sim, st_path, "cluster-f64", steps, ["--skin-outer", "1.15", "--skin-inner", "0.30"])
    t_gmx, pe_gmx, de_gmx    = bench_gromacs_coulomb(meta, pos0, vel0, chg0, steps)
    t_lmp, pe_lmp, de_lmp    = bench_lammps_coulomb(meta, pos0, vel0, chg0, steps)
    t_omm, pe_omm, de_omm    = bench_openmm_coulomb(st_path, steps)

    print("Initial Potential Energy Validation (PE0):")
    print(f"  Rattle cluster-f64 (PME 40^3) : {pe_c64:14.6f}")
    print(f"  Rattle cluster-f32 (PME 40^3) : {pe_c32:14.6f}  (diff vs f64: {pe_c32 - pe_c64:+.6f})")
    print(f"  GROMACS 2026.3     (PME 40^3) : {pe_gmx:14.6f}  (diff vs f64: {pe_gmx - pe_c64:+.6f})")
    print(f"  LAMMPS 2025       (PPPM 40^3) : {pe_lmp:14.6f}  (diff vs f64: {pe_lmp - pe_c64:+.6f})")
    print(f"  OpenMM 8.6 CPU     (PME 40^3) : {pe_omm:14.6f}  (unshifted LJ; constant shift diff)")

    rows = [
        ("Rattle cluster-f32 (4x8+PME)*", t_c32, de_c32),
        ("GROMACS 2026.3 (4x8+PME)",      t_gmx, de_gmx),
        ("Rattle cluster-f64 (4x4+PME)*", t_c64, de_c64),
        ("LAMMPS 2025 (f64+PPPM)",        t_lmp, de_lmp),
        ("OpenMM 8.6 CPU (f32+PME)",      t_omm, de_omm),
    ]
    rows.sort(key=lambda r: r[1])

    print(f"\n{'Engine':<34} {'Time (ms)':>10} {'steps/s':>10} {'Matom-st/s':>11} {'vs GROMACS':>11} {'|dE/E0|':>10}")
    print("-" * 92)
    for name, ms, de in rows:
        sps = steps / (ms / 1000.0)
        mas = (meta["N"] * sps) / 1e6
        vs = t_gmx / ms
        print(f"{name:<34} {ms:10.2f} {sps:10.1f} {mas:11.2f} {vs:10.2f}x {de:10.2e}")
    print("\n* Compiled with rustc -O3 -C target-cpu=native + AVX2 simd_ops shim (contracts removed; there is no proof of this program).")


if __name__ == "__main__":
    main()
