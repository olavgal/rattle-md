#!/usr/bin/env python3
"""
CPU thread-scaling benchmark for four molecular dynamics engines:
  - Rattle MD (`cluster-f32` `4x8` AVX2 with safe `std::thread::scope` and dynamic work queues).
  - GROMACS 2026.3 (`-ntmpi 1 -ntomp N -nb cpu -pme cpu`).
  - OpenMM 8.6.1 CPU (`Threads = N`).
  - LAMMPS 2025 (`-sf omp -pk omp N`).

Each benchmark operates on 1 core (`taskset -c 0`), 4 cores (`taskset -c 0-3`),
and all 8 hybrid cores (`taskset -c 0-7`). The test CPU has 4 Lion Cove cores and 4 Skymont cores.
"""

import os
import re
import statistics
import subprocess
import sys
import time

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
if BENCH_DIR not in sys.path:
    sys.path.insert(0, BENCH_DIR)

import compare_engines as ce
import bench_supercritical_4000 as b4k
import bench_water as bw

THREAD_CONFIGS = [
    (1, "0"),
    (4, "0-3"),
    (8, "0-7"),
]


def run_pinned(cmd, cpus, env=None, cwd=None):
    full_cmd = ["taskset", "-c", cpus, *cmd]
    r = subprocess.run(full_cmd, capture_output=True, text=True, check=True, env=env, cwd=cwd)
    return r.stdout + "\n" + r.stderr


def parse_rattle_wall_ms(out):
    m = re.search(r"wall_s=([0-9.eE+-]+)", out)
    if not m:
        raise RuntimeError(f"missing wall_s in:\n{out[-500:]}")
    return float(m.group(1)) * 1000.0


def parse_gmx_wall_ms(out):
    m = re.search(r"Time:\s+[0-9.]+\s+([0-9.]+)", out)
    if not m:
        raise RuntimeError(f"missing GROMACS Time in:\n{out[-500:]}")
    return float(m.group(1)) * 1000.0


def parse_lmp_wall_ms(out):
    m = re.search(r"Loop time of\s+([0-9.eE+-]+)\s+on", out)
    if not m:
        raise RuntimeError(f"missing LAMMPS Loop time in:\n{out[-500:]}")
    return float(m.group(1)) * 1000.0


def bench_rattle(sim_bin, args, n_threads, cpus, reps=3):
    times = []
    for _ in range(reps):
        out = run_pinned([sim_bin, *args, "--threads", str(n_threads)], cpus)
        times.append(parse_rattle_wall_ms(out))
    return statistics.median(times)


def bench_gmx(tpr_dir, n_threads, cpus, reps=3):
    gmx = ce.GMX_BIN
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(n_threads)
    times = []
    for _ in range(reps):
        out = run_pinned(
            [gmx, "mdrun", "-s", "topol.tpr", "-ntmpi", "1", "-ntomp", str(n_threads),
             "-nb", "cpu", "-pme", "cpu", "-pin", "off", "-noconfout", "-deffnm", f"mc_t{n_threads}"],
            cpus, env=env, cwd=tpr_dir,
        )
        times.append(parse_gmx_wall_ms(out))
    return statistics.median(times)


def bench_lmp(lmp_dir, script_name, n_threads, cpus, reps=3):
    lmp = ce.LMP_BIN
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(n_threads)
    cmd = [lmp, "-in", script_name, "-log", "none"]
    if n_threads > 1:
        cmd += ["-sf", "omp", "-pk", "omp", str(n_threads)]
    times = []
    for _ in range(reps):
        out = run_pinned(cmd, cpus, env=env, cwd=lmp_dir)
        times.append(parse_lmp_wall_ms(out))
    return statistics.median(times)


def bench_openmm_water(model, state_path, steps, alpha, grid_k, n_threads, cpus, reps=3):
    py = sys.executable
    code = f"""
import sys, time
sys.path.insert(0, {BENCH_DIR!r})
import bench_water as bw
import openmm, openmm.unit as u

meta, pos, vel, _, _ = bw.load_water_state({state_path!r})
pos_w = bw.make_molecules_whole(pos, meta['L'])
spec = bw.WATER_SPECS[{model!r}]
L = meta['L']
N = meta['N']
n_mol = N // 3

system = openmm.System()
system.setDefaultPeriodicBoxVectors(
    openmm.Vec3(L, 0, 0), openmm.Vec3(0, L, 0), openmm.Vec3(0, 0, L)
)
for m in range(n_mol):
    system.addParticle(spec['m_o'])
    system.addParticle(spec['m_h'])
    system.addParticle(spec['m_h'])
    if spec['rigid']:
        system.addConstraint(3*m, 3*m+1, spec['r_oh'])
        system.addConstraint(3*m, 3*m+2, spec['r_oh'])
        system.addConstraint(3*m+1, 3*m+2, spec['d_hh'])

if not spec['rigid']:
    bf = openmm.HarmonicBondForce()
    af = openmm.HarmonicAngleForce()
    th0 = spec['theta_deg'] * 3.141592653589793 / 180.0
    for m in range(n_mol):
        bf.addBond(3*m, 3*m+1, spec['r_oh'], spec['kb'])
        bf.addBond(3*m, 3*m+2, spec['r_oh'], spec['kb'])
        af.addAngle(3*m+1, 3*m, 3*m+2, th0, spec['ktheta'])
    system.addForce(bf)
    system.addForce(af)

nb = openmm.NonbondedForce()
nb.setNonbondedMethod(openmm.NonbondedForce.PME)
nb.setCutoffDistance(meta['rc'])
nb.setPMEParameters({alpha}, {grid_k}, {grid_k}, {grid_k})
nb.setUseDispersionCorrection(False)
for m in range(n_mol):
    nb.addParticle(spec['q_o'], spec['sig_o'], spec['eps_o'])
    nb.addParticle(spec['q_h'], 0.1, 0.0)
    nb.addParticle(spec['q_h'], 0.1, 0.0)
    nb.addException(3*m, 3*m+1, 0.0, 0.1, 0.0)
    nb.addException(3*m, 3*m+2, 0.0, 0.1, 0.0)
    nb.addException(3*m+1, 3*m+2, 0.0, 0.1, 0.0)
system.addForce(nb)

integ = openmm.VerletIntegrator(meta['dt'])
plat = openmm.Platform.getPlatformByName('CPU')
ctx = openmm.Context(system, integ, plat, {{'Threads': str({n_threads})}})
ctx.setPositions([openmm.Vec3(*p) for p in pos_w])
ctx.setVelocities([openmm.Vec3(*v) for v in vel])
integ.step(5)  # warmup
t0 = time.perf_counter()
integ.step({steps})
t1 = time.perf_counter()
print(f"OPENMM_MS={{(t1 - t0) * 1000.0:.4f}}")
"""
    times = []
    for _ in range(reps):
        out = run_pinned([py, "-c", code], cpus)
        m = re.search(r"OPENMM_MS=([0-9.]+)", out)
        times.append(float(m.group(1)))
    return statistics.median(times)


def bench_openmm_lj(state_path, steps, n_threads, cpus, reps=3):
    py = sys.executable
    code = f"""
import sys, time
sys.path.insert(0, {BENCH_DIR!r})
import compare_engines as ce
import openmm

meta, pos, vel, _ = ce.load_state({state_path!r})
L = meta['L']
N = meta['N']
system = openmm.System()
system.setDefaultPeriodicBoxVectors(
    openmm.Vec3(L, 0, 0), openmm.Vec3(0, L, 0), openmm.Vec3(0, 0, L)
)
for _ in range(N):
    system.addParticle(1.0)
nb = openmm.NonbondedForce()
nb.setNonbondedMethod(openmm.NonbondedForce.CutoffPeriodic)
nb.setCutoffDistance(meta['rc'])
nb.setUseDispersionCorrection(False)
for _ in range(N):
    nb.addParticle(0.0, 1.0, 1.0)
system.addForce(nb)
integ = openmm.VerletIntegrator(meta['dt'])
plat = openmm.Platform.getPlatformByName('CPU')
ctx = openmm.Context(system, integ, plat, {{'Threads': str({n_threads})}})
ctx.setPositions([openmm.Vec3(*p) for p in pos])
ctx.setVelocities([openmm.Vec3(*v) for v in vel])
integ.step(5)
t0 = time.perf_counter()
integ.step({steps})
t1 = time.perf_counter()
print(f"OPENMM_MS={{(t1 - t0) * 1000.0:.4f}}")
"""
    times = []
    for _ in range(reps):
        out = run_pinned([py, "-c", code], cpus)
        m = re.search(r"OPENMM_MS=([0-9.]+)", out)
        times.append(float(m.group(1)))
    return statistics.median(times)


def print_table(title, rows, dt_ps=None, steps=1000):
    print(f"\n{'=' * 96}")
    print(f"  {title}")
    print(f"{'=' * 96}")
    hdr = f"{'Engine':<24} | {'1 core (ms)':>11} | {'4 P-cores':>11} {'Spd':>6} | {'8 cores':>11} {'Spd':>6}"
    if dt_ps is not None:
        hdr += f" | {'Best ns/day':>11}"
    print(hdr)
    print("-" * len(hdr))
    for name, t1, t4, t8 in rows:
        best = min(t1, t4, t8)
        line = f"{name:<24} | {t1:>11.1f} | {t4:>11.1f} {t1/t4:>5.2f}x | {t8:>11.1f} {t1/t8:>5.2f}x"
        if dt_ps is not None:
            ns_day = (steps * dt_ps / 1000.0) / (best / 1000.0) * 86400.0
            line += f" | {ns_day:>11.1f}"
        print(line, flush=True)


def main():
    _, sim_bin = b4k.build_with_simd()
    work = "/tmp/rattle-md-bench"
    os.makedirs(work, exist_ok=True)

    # 1. Make sure the 4,000-atom Lennard-Jones state and GROMACS and LAMMPS inputs are available.
    lj_state = os.path.join(work, "mc_lj4000.state")
    if not os.path.exists(lj_state):
        run_pinned(
            [sim_bin, "--cells", "10", "--density", "0.7", "--temp", "2.0", "--dt", "0.005",
             "--equil", "100", "--steps", "0", "--engine", "nlist", "--dump-state", lj_state],
            "0",
        )
    lj_meta, lj_pos, lj_vel, _ = ce.load_state(lj_state)

    # Make GROMACS and LAMMPS input directories for 4,000 Lennard-Jones atoms.
    gmx_lj_dir = os.path.join(work, "mc_gmx_lj4000")
    os.makedirs(gmx_lj_dir, exist_ok=True)
    if not os.path.exists(os.path.join(gmx_lj_dir, "topol.tpr")):
        top, g96, mdp = ce.write_gromacs_inputs(
            gmx_lj_dir, lj_meta, lj_pos, lj_vel, 1000, print_every=1000, save_trr=False, fast_nlist=True
        )
        subprocess.run(
            [ce.GMX_BIN, "grompp", "-f", mdp, "-c", g96, "-p", top, "-o", "topol.tpr", "-maxwarn", "5"],
            capture_output=True, text=True, check=True, cwd=gmx_lj_dir,
        )

    lmp_lj_dir = os.path.join(work, "mc_lmp_lj4000")
    os.makedirs(lmp_lj_dir, exist_ok=True)
    if not os.path.exists(os.path.join(lmp_lj_dir, "in.lj")):
        data_path = os.path.join(lmp_lj_dir, "init.data")
        ce.write_lammps_data(data_path, lj_meta, lj_pos, lj_vel)
        with open(os.path.join(lmp_lj_dir, "in.lj"), "w") as f:
            f.write("\n".join([
                "units lj", "atom_style atomic", "boundary p p p",
                "atom_modify map yes sort 0 0.0",
                f"read_data {data_path}",
                f"pair_style lj/cut {lj_meta['rc']:.17e}",
                f"pair_coeff 1 1 {lj_meta['epsilon']:.17e} {lj_meta['sigma']:.17e} {lj_meta['rc']:.17e}",
                "pair_modify shift yes tail no",
                "neighbor 0.3 bin", "neigh_modify delay 0 every 1 check yes",
                "fix 1 all nve", f"timestep {lj_meta['dt']:.17e}",
                "thermo 1000", "thermo_style custom step ke pe etotal temp press",
                "thermo_modify norm no format float %.17g",
                "run 1000",
            ]) + "\n")

    # Benchmark 4,000 neutral Lennard-Jones atoms.
    lj_rows = []
    for label, fn in [
        ("Rattle cluster-f32", lambda nt, c: bench_rattle(sim_bin, ["--load-state", lj_state, "--equil", "0", "--steps", "1000", "--print-every", "1000", "--engine", "cluster-f32"], nt, c)),
        ("GROMACS 2026.3", lambda nt, c: bench_gmx(gmx_lj_dir, nt, c)),
        ("OpenMM 8.6.1 CPU", lambda nt, c: bench_openmm_lj(lj_state, 1000, nt, c)),
        ("LAMMPS 2025 (OMP)", lambda nt, c: bench_lmp(lmp_lj_dir, "in.lj", nt, c)),
    ]:
        res = [fn(nt, c) for nt, c in THREAD_CONFIGS]
        lj_rows.append((label, *res))
    print_table("1. 4,000 Supercritical LJ (rho*=0.7, T*=2.0, rc=2.5, 1,000 NVE steps)", lj_rows)

    # 2. Benchmark 1,000 rigid `SPC/E` water molecules (3,000 atoms, `dt = 2 fs`, PME `K = 32`, 1,000 steps).
    spce_state = os.path.join(work, "water_spce_1000.state")
    gmx_spce_dir = os.path.join(work, "gmx_water_spce")
    lmp_spce_dir = os.path.join(work, "lmp_water_spce")
    alpha = 3.4705050445
    spce_rows = []
    for label, fn in [
        ("Rattle cluster-f32", lambda nt, c: bench_rattle(sim_bin, ["--water", "spce", "--load-state", spce_state, "--equil", "0", "--steps", "1000", "--print-every", "1000", "--pme-grid", "32", "--engine", "cluster-f32"], nt, c)),
        ("GROMACS 2026.3", lambda nt, c: bench_gmx(gmx_spce_dir, nt, c)),
        ("OpenMM 8.6.1 CPU", lambda nt, c: bench_openmm_water("spce", spce_state, 1000, alpha, 32, nt, c)),
        ("LAMMPS 2025 (OMP)", lambda nt, c: bench_lmp(lmp_spce_dir, "in.lmp", nt, c)),
    ]:
        res = [fn(nt, c) for nt, c in THREAD_CONFIGS]
        spce_rows.append((label, *res))
    print_table("2. 1,000 Rigid SPC/E Water (3,000 atoms, SETTLE, PME K=32, dt=2 fs, 1,000 steps)", spce_rows, dt_ps=0.002, steps=1000)

    # 3. Benchmark 1,000 flexible `SPC/Fw` water molecules (3,000 atoms, `dt = 0.5 fs`, PME `K = 32`, 1,000 steps).
    spcfw_state = os.path.join(work, "water_spcfw_1000.state")
    gmx_spcfw_dir = os.path.join(work, "gmx_water_spcfw")
    lmp_spcfw_dir = os.path.join(work, "lmp_water_spcfw")
    spcfw_rows = []
    for label, fn in [
        ("Rattle cluster-f32", lambda nt, c: bench_rattle(sim_bin, ["--water", "spcfw", "--load-state", spcfw_state, "--equil", "0", "--steps", "1000", "--print-every", "1000", "--pme-grid", "32", "--engine", "cluster-f32"], nt, c)),
        ("GROMACS 2026.3", lambda nt, c: bench_gmx(gmx_spcfw_dir, nt, c)),
        ("OpenMM 8.6.1 CPU", lambda nt, c: bench_openmm_water("spcfw", spcfw_state, 1000, alpha, 32, nt, c)),
        ("LAMMPS 2025 (OMP)", lambda nt, c: bench_lmp(lmp_spcfw_dir, "in.lmp", nt, c)),
    ]:
        res = [fn(nt, c) for nt, c in THREAD_CONFIGS]
        spcfw_rows.append((label, *res))
    print_table("3. 1,000 Flexible SPC/Fw Water (3,000 atoms, Bonds+Angles, PME K=32, dt=0.5 fs, 1,000 steps)", spcfw_rows, dt_ps=0.0005, steps=1000)


if __name__ == "__main__":
    main()
