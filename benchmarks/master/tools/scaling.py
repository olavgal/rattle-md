#!/usr/bin/env python3
"""Speed and energy drift against system size (master benchmark, Core Ultra 7 258V).

usage (run with .tools/md-env/bin/python):
  scaling.py build                 build md_sim and md_gpu (bench_gpu.build_gpu)
  scaling.py states                equilibrated start states, 1x, 2x and 3x boxes
  scaling.py speed                 time per step, 1 and 4 threads, best of 3
  scaling.py drift [SYS...] [ENG...]  NVE runs with the same atom-time for each size
  scaling.py analyse               write ../scaling/summary.json

Systems: LJ/cut (4000 atoms, rho* = 0.7, T* = 2, step 0.005) and SPC/E (1000 molecules, 300 K, step 2 fs)
in boxes of 1, 2 and 3 times the side. PME grid 32, 64 and 96 (the same grid spacing), alpha of the
master benchmark. States: the 1x box is equilibrated from the lattice (Berendsen, scalar engine,
LJ 100 tau, water 100 ps); the 2x and 3x boxes are copies of the 1x state with velocity noise
(5 % of the thermal speed), then NVE with cluster-f64 (LJ 20 tau, water 10 ps).

Work files: $SCALING_WORK (default /tmp/rattle-md-scaling). Results: ../scaling/ (runs.jsonl, series/*.npz).
All runs: CPUs 0-3 (os.sched_setaffinity), nice 5.
"""
import json
import math
import os
import re
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "benchmarks"))
import cmplib as C  # noqa: E402

WORK = os.environ.get("SCALING_WORK", "/tmp/rattle-md-scaling")
OUT = os.path.join(HERE, "..", "scaling")
SERIES = os.path.join(OUT, "series")
CPUS4 = {0, 1, 2, 3}
MULT = (1, 2, 3)
ALPHA = C.solve_alpha(0.9)
BIN = os.path.join(WORK, "bin.json")

# atom-time of each drift run (atoms x tau for LJ, atoms x ps for water), and the fraction for slow engines
BUDGET = {"lj": 1.0e7, "spce": 3.0e6}
FRACTION = {"lammps": {"lj": 1.0, "spce": 0.25}, "openmm": {"lj": 1.0, "spce": 0.25},
            "rattle-f64": {"lj": 1.0, "spce": 0.5}, "gromacs-double": {"lj": 1.0, "spce": 0.5},
            "openmm-gpu-double": {"lj": 0.25, "spce": 0.25}, "hoomd-cpu": {"lj": 0.25, "spce": 0.02},
            "espresso": {"lj": 0.25, "spce": 0.03}, "openmm-ref": {"lj": 0.05, "spce": 0.01}}
ENGINES = ["rattle-f32", "rattle-f64", "rattle-gpu", "gromacs", "gromacs-double", "lammps", "openmm", "openmm-ref",
           "openmm-gpu-single", "openmm-gpu-mixed", "openmm-gpu-double", "hoomd-cpu", "hoomd-gpu", "espresso"]
GPU_ENGINES = {"rattle-gpu", "openmm-gpu-single", "openmm-gpu-mixed", "openmm-gpu-double", "hoomd-gpu"}
ONE_THREAD = GPU_ENGINES | {"openmm-ref", "hoomd-cpu"}
# programs of the engines that are not in the md environment (environment variables, else the .tools/ default)
GMX_D = os.environ.get("GMX_D", os.path.join(C.ROOT, ".tools", "gmxd-env", "bin", "gmx_d"))
HOOMD_PY = os.environ.get("HOOMD_PY", os.path.join(C.ROOT, ".tools", "hoomd-env", "bin", "python"))
ESPRESSO = os.environ.get("ESPRESSO", os.path.join(C.ROOT, ".tools", "build-espresso-rattlefix", "pypresso"))
ESP_PATH = os.environ.get("ESP_PATH", os.path.join(C.ROOT, ".tools", "envs", "espbuild", "bin"))
OMM_GPU = os.environ.get("OMM_GPU_PLATFORM", "OpenCL")
ESP_RANKS = {"lj": 4, "spce": 1}  # the faster choice on each system (speed table: 4 ranks are slower for SPC/E)

os.sched_setaffinity(0, CPUS4)
if os.nice(0) < 5:
    os.nice(5 - os.nice(0))
os.makedirs(WORK, exist_ok=True)
os.makedirs(SERIES, exist_ok=True)


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(os.path.join(WORK, "scaling.log"), "a") as f:
        f.write(line + "\n")


def sh(cmd, cpus=None, **kw):
    pre = ["taskset", "-c", ",".join(str(c) for c in sorted(cpus))] if cpus else []
    r = subprocess.run(pre + cmd, capture_output=True, text=True, **kw)
    if r.returncode != 0:
        raise RuntimeError(f"{cmd[0]} rc={r.returncode}: {(r.stdout + r.stderr)[-800:]}")
    return r.stdout + r.stderr


def bins():
    return json.load(open(BIN))


def state_path(sysname, m):
    return os.path.join(WORK, "states", f"{sysname}_{m}x.state")


def grid(m):
    return 32 * m


def natoms(sysname, m):
    return (4000 if sysname == "lj" else 3000) * m ** 3


def dt_of(sysname):
    return 0.005 if sysname == "lj" else 0.002


# ----------------------------------------------------------------------------- build
def build():
    import bench_gpu
    md_sim, md_gpu = bench_gpu.build_gpu()
    json.dump({"md_sim": md_sim, "md_gpu": md_gpu, "spv": bench_gpu.SPV_DIR}, open(BIN, "w"))
    log(f"built {md_sim} {md_gpu}")


# ----------------------------------------------------------------------------- states
def tile(src, dst, m, sysname, seed):
    meta, pos, vel, arr = C.load_state(src)
    L, n = meta["L"], meta["N"]
    if sysname == "spce":
        pos = C.whole(pos, L)
    rng = np.random.default_rng(seed)
    P, V, Q = [], [], []
    q = arr[:, 9] if arr.shape[1] >= 10 else None
    for i in range(m):
        for j in range(m):
            for k in range(m):
                P.append(pos + L * np.array([i, j, k]))
                V.append(vel.copy())
                if q is not None:
                    Q.append(q)
    P, V = np.vstack(P), np.vstack(V)
    if sysname == "lj":
        sv = np.sqrt(2.0 / meta["mass"]) * np.ones(len(P))
    else:
        mass = np.tile(C.water_masses("spce", n), m ** 3)
        sv = np.sqrt(C.KB * 300.0 / mass)
    V = V + 0.05 * sv[:, None] * rng.standard_normal(V.shape)
    h = list(meta["header"])
    h[0] = str(n * m ** 3)
    h[1] = repr(L * m)
    for c in (7, 8, 9):
        h[c] = repr(float(h[c]) * m ** 3)
    meta2 = dict(meta, header=h)
    C.write_state(dst, meta2, P, V, np.concatenate(Q) if Q else None)


def states():
    b = bins()
    os.makedirs(os.path.join(WORK, "states"), exist_ok=True)
    s1 = state_path("lj", 1)
    if not os.path.exists(s1):
        sh([b["md_sim"], "--comm-every", "0", "--engine", "nlist", "--threads", "1", "--cells", "10", "--density", "0.7", "--temp", "2.0", "--dt", "0.005", "--equil", "20000",
            "--steps", "0", "--engine", "nlist", "--seed", "11", "--print-every", "5000", "--dump-state", s1], cpus={0})
        log("state lj 1x")
    w1 = state_path("spce", 1)
    if not os.path.exists(w1):
        sh([b["md_sim"], "--comm-every", "0", "--engine", "nlist", "--threads", "1", "--water", "spce", "--molecules-side", "10", "--cutoff", "0.9", "--dt", "0.002", "--equil", "50000",
            "--steps", "0", "--engine", "nlist", "--seed", "11", "--print-every", "10000", "--dump-state", w1], cpus={0})
        log("state spce 1x")
    for m in (2, 3):
        for sysname, extra, nsteps in (("lj", ["--dt", "0.005"], "4000"),
                                       ("spce", ["--water", "spce", "--dt", "0.002", "--pme-grid", str(grid(m)),
                                                 "--pme-alpha", repr(ALPHA)], "5000")):
            dst = state_path(sysname, m)
            if os.path.exists(dst):
                continue
            raw = dst + ".raw"
            tile(state_path(sysname, 1), raw, m, sysname, seed=100 + m)
            # NVE with cluster-f64 (LJ 20 tau, water 10 ps): the copies lose their correlation
            out = sh([b["md_sim"], "--comm-every", "0", "--engine", "nlist", "--threads", "1", *extra, "--load-state", raw, "--equil", "0", "--steps", nsteps, "--engine", "cluster-f64",
                      "--threads", "4", "--print-every", "500", "--dump-final", dst], cpus=CPUS4)
            open(dst + ".log", "w").write(out)
            log(f"state {sysname} {m}x: " + [l for l in out.splitlines() if l.startswith("# NVE summary")][0][:150])


# ----------------------------------------------------------------------------- engines
def rattle_args(sysname, m, engine, steps, every, threads):
    a = ["--load-state", state_path(sysname, m), "--equil", "0", "--steps", str(steps), "--print-every", str(every)]
    if sysname == "spce":
        a = ["--water", "spce", "--pme-grid", str(grid(m)), "--pme-alpha", repr(ALPHA)] + a
    if engine == "rattle-gpu":
        return a
    return a + ["--engine", "cluster-f32" if engine == "rattle-f32" else "cluster-f64", "--threads", str(threads)]


def parse_rows(out):
    rows = []
    for line in out.splitlines():
        if line.startswith("NVE"):
            f = line.split()
            rows.append((int(f[1]), float(f[3]), float(f[4]), float(f[5])))
    return np.array(rows)


def available():
    """The engines that this machine has."""
    have = set(ENGINES) - {"gromacs-double", "hoomd-cpu", "hoomd-gpu", "espresso"}
    if OMM_GPU == "none":  # OpenMM GPU platform does not work on this GPU
        have -= {"openmm-gpu-single", "openmm-gpu-mixed", "openmm-gpu-double"}
    if os.path.exists(GMX_D):
        have.add("gromacs-double")
    if os.path.exists(HOOMD_PY):
        have.add("hoomd-cpu")
        if subprocess.run([HOOMD_PY, "-c", "import hoomd, sys; sys.exit(0 if hoomd.version.gpu_enabled else 1)"],
                          capture_output=True).returncode == 0:
            have.add("hoomd-gpu")
    if os.path.exists(ESPRESSO):
        have.add("espresso")
    return have


def run_script(sysname, m, engine, steps, every, threads, wd):
    """HOOMD-blue and ESPResSo: their scripts in speed mode (every >= steps) or run mode (energy every `every`)."""
    env = dict(os.environ, PME_GRID=str(grid(m)), WARM_STEPS=str(max(steps // 10, 5)),
               PATH=ESP_PATH + os.pathsep + os.environ["PATH"])
    st = state_path(sysname, m)
    if engine == "espresso":
        cmd = [ESPRESSO, os.path.join(HERE, "espresso_bench.py")]
        ranks = threads
        pre = ["mpiexec", "--bind-to", "none", "-n", str(ranks)] if ranks > 1 else []
    else:
        cmd, pre = [HOOMD_PY, os.path.join(HERE, "hoomd_bench.py")], []
    dev = [] if engine == "espresso" else ["gpu" if engine == "hoomd-gpu" else "cpu"]
    cpus = set(range(threads)) if threads > 1 else {0}
    if every >= steps:
        out = sh(pre + cmd + ["speed", sysname, st, str(steps)] + dev, cpus=cpus, env=env, cwd=wd)
        us = float(re.search(r"SPEED .*?([0-9.]+) us/step", out).group(1))
        return np.zeros((0, 4)), us * steps * 1e-6
    log_path = os.path.join(wd, "energy.log")
    t0 = time.time()
    sh(pre + cmd + ["run", sysname, st, str(steps), str(every), log_path] + dev, cpus=cpus, env=env, cwd=wd)
    rows = np.array([[float(x) for x in l.split()[1:5]] for l in open(log_path) if l.startswith("ENG ")])
    return rows, time.time() - t0


def run_engine(sysname, m, engine, steps, every, threads, tag):
    """Returns (rows [step, ke, pe, etot] in the units of rattle, loop wall seconds)."""
    b = bins()
    wd = os.path.join(WORK, "runs", tag)
    os.makedirs(wd, exist_ok=True)
    dt = dt_of(sysname)
    cpus = set(range(threads)) if threads > 1 else {0}
    if engine in ("rattle-f32", "rattle-f64", "rattle-gpu"):
        exe = b["md_gpu"] if engine == "rattle-gpu" else b["md_sim"]
        pre = ["--spv-dir", b["spv"]] if engine == "rattle-gpu" else []
        out = sh([exe, "--comm-every", "0", *pre, *rattle_args(sysname, m, engine, steps, every, threads)], cpus=cpus)
        open(os.path.join(wd, "out.log"), "w").write(out)
        wall = float(re.search(r"wall_s=([0-9.eE+-]+)", out).group(1))
        return parse_rows(out), wall
    if engine in ("hoomd-cpu", "hoomd-gpu", "espresso"):
        return run_script(sysname, m, engine, steps, every, threads, wd)
    meta, pos, vel, arr = C.load_state(state_path(sysname, m))
    L = meta["L"]
    if engine in ("gromacs", "gromacs-double"):
        C.GMX = GMX_D if engine == "gromacs-double" else os.path.join(C.ENV, "bin", "gmx")
        if sysname == "lj":
            C.gmx_lj_files(wd, meta, pos, vel, steps, every, nstlist=5)
        else:
            C.gmx_water_files(wd, meta, C.whole(pos, L), vel, steps, every, pme_grid=grid(m), nstlist=5,
)
        os.sched_setaffinity(0, cpus)
        try:
            C.gmx_run(wd, threads=threads, timeout=40000, pme=(sysname == "spce"))
        finally:
            os.sched_setaffinity(0, CPUS4)
        e = C.gmx_energy(wd)
        stepn = np.rint(e["t"] / dt).astype(int)
        g = lambda *names: next(e[k] for k in names if k in e)
        rows = np.column_stack([stepn, g("Kinetic-En.", "Kinetic En."), g("Potential"), g("Total-Energy", "Total Energy")])
        logtxt = open(os.path.join(wd, "run.log")).read()
        perf = re.search(r"Performance:\s+([0-9.]+)", logtxt)
        wall = steps * dt * 1e-3 * 86400.0 / float(perf.group(1))
        return rows, wall
    if engine == "lammps":
        os.sched_setaffinity(0, cpus)
        try:
            if sysname == "lj":
                r = C.lammps_lj(wd, meta, pos, vel, steps, steps, threads=threads, timeout=40000, th_every=every)
                k = 1.0
            else:
                ks = ["kspace_style pppm 1e-5",
                      f"kspace_modify order 4 mesh {grid(m)} {grid(m)} {grid(m)} gewald {ALPHA / 10.0:.15f} diff ad"]
                r = C.lammps_water(wd, meta, C.whole(pos, L), vel, steps, steps, ks, threads=threads, timeout=40000,
                                   th_every=every)
                k = C.KCAL
        finally:
            os.sched_setaffinity(0, CPUS4)
        names, th = r["thermo_names"], np.array(r["thermo"])
        rows = np.column_stack([th[:, names.index("Step")], th[:, names.index("KinEng")] * k,
                                th[:, names.index("PotEng")] * k, th[:, names.index("TotEng")] * k])
        loop = re.findall(r"Loop time of ([0-9.eE+-]+)", r["log"])
        return rows, float(loop[-1])
    if engine.startswith("openmm"):
        import openmm as mm
        from openmm import unit
        if sysname == "lj" and every >= steps:
            # speed only: NonbondedForce, the fast kernel. It has no potential shift, but the forces are the same.
            system = mm.System()
            system.setDefaultPeriodicBoxVectors(mm.Vec3(L, 0, 0), mm.Vec3(0, L, 0), mm.Vec3(0, 0, L))
            nb = mm.NonbondedForce()
            nb.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic)
            nb.setCutoffDistance(meta["rc"])
            nb.setUseDispersionCorrection(False)
            for _ in range(meta["N"]):
                system.addParticle(meta["mass"])
                nb.addParticle(0.0, meta["sigma"], meta["epsilon"])
            system.addForce(nb)
            x, constrained = pos, False
        elif sysname == "lj":
            system = C.omm_lj_system(meta)
            x, constrained = pos, False
        else:
            system, _ = C.omm_water_system(meta, "pme", alpha=ALPHA, grid=grid(m), rigid=True)
            x, constrained = C.whole(pos, L), True
        os.sched_setaffinity(0, cpus)
        try:
            # leap-frog start v(-dt/2) = v(0) - (dt/2) F(0)/m, as cmplib.omm_traj
            integ = mm.VerletIntegrator(dt)
            if constrained:
                integ.setConstraintTolerance(1e-8)
            if engine == "openmm":
                plat, props = "CPU", {"Threads": str(threads)}
            elif engine == "openmm-ref":
                plat, props = "Reference", {}
            else:
                plat, props = OMM_GPU, {"Precision": engine.rsplit("-", 1)[1]}
            ctx = mm.Context(system, integ, mm.Platform.getPlatformByName(plat), props)
            ctx.setPositions(x)
            F = np.array(ctx.getState(getForces=True).getForces(asNumpy=True).value_in_unit(
                unit.kilojoule_per_mole / unit.nanometer))
            masses = np.array([system.getParticleMass(i).value_in_unit(unit.dalton) for i in range(system.getNumParticles())])
            ctx.setVelocities(vel - 0.5 * dt * F / masses[:, None])
            if constrained:
                ctx.applyVelocityConstraints(1e-10)
            rows, wall, done = [], 0.0, 0
            while True:
                st = ctx.getState(getEnergy=True)
                ke = st.getKineticEnergy().value_in_unit(unit.kilojoule_per_mole)
                pe = st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
                rows.append((done, ke, pe, ke + pe))
                if done >= steps:
                    break
                t0 = time.perf_counter()
                integ.step(every)
                wall += time.perf_counter() - t0
                done += every
            del ctx, integ
        finally:
            os.sched_setaffinity(0, CPUS4)
        return np.array(rows), wall
    raise ValueError(engine)


# ----------------------------------------------------------------------------- speed
def speed():
    path = os.path.join(OUT, "speed.jsonl")
    done = set()
    if os.path.exists(path):
        for line in open(path):
            d = json.loads(line)
            done.add((d["system"], d["mult"], d["engine"], d["threads"]))
    for sysname in ("lj", "spce"):
        for m in MULT:
            n = natoms(sysname, m)
            for engine in ENGINES:
                if engine not in available():
                    continue
                for threads in ((1,) if engine in ONE_THREAD else (1, 4)):
                    if (sysname, m, engine, threads) in done:
                        continue
                    # about 3 s of MD for each repeat (estimate from the 1x speed table, linear in N)
                    us_1x = {"rattle-f32": (250, 1300), "rattle-f64": (400, 3500), "rattle-gpu": (60, 280),
                             "gromacs": (300, 1250), "gromacs-double": (550, 3200), "lammps": (1300, 8000),
                             "openmm": (1400, 5600), "openmm-ref": (30000, 90000), "openmm-gpu-single": (70, 100),
                             "openmm-gpu-mixed": (70, 100), "openmm-gpu-double": (900, 5700),
                             "hoomd-cpu": (2200, 71000), "hoomd-gpu": (230, 5800), "espresso": (5100, 39000)}[engine]
                    us = us_1x[0 if sysname == "lj" else 1] * m ** 3 / (1 if threads == 1 else 2.5)
                    steps = int(max(20, min(20000, 3.0e6 / us)))
                    steps = max(steps // 10 * 10, 20)
                    walls = []
                    for rep in range(3):
                        _, wall = run_engine(sysname, m, engine, steps, steps, threads, f"speed_{sysname}_{m}_{engine}_{threads}")
                        walls.append(wall)
                    rec = dict(system=sysname, mult=m, atoms=n, engine=engine, threads=threads, steps=steps,
                               us_per_step=[1e6 * w / steps for w in walls])
                    open(path, "a").write(json.dumps(rec) + "\n")
                    log(f"speed {sysname} {m}x {engine} t{threads}: {min(rec['us_per_step']):.1f} us/step")


# ----------------------------------------------------------------------------- drift
def drift(systems, engines):
    path = os.path.join(OUT, "runs.jsonl")
    done = set()
    if os.path.exists(path):
        for line in open(path):
            d = json.loads(line)
            done.add((d["system"], d["mult"], d["engine"]))
    for sysname in systems:
        dt = dt_of(sysname)
        for m in MULT:
            n = natoms(sysname, m)
            for engine in engines:
                if (sysname, m, engine) in done:
                    continue
                frac = FRACTION.get(engine, {}).get(sysname, 1.0)
                steps = int(round(BUDGET[sysname] * frac / (n * dt)))
                every = max(10, steps // 4000 // 10 * 10)
                steps = steps // every * every
                threads = 1 if engine in ONE_THREAD else 4
                t0 = time.time()
                rows, wall = run_engine(sysname, m, engine, steps, every, threads, f"drift_{sysname}_{m}_{engine}")
                np.savez_compressed(os.path.join(SERIES, f"{sysname}_{m}x_{engine}.npz"), rows=rows, dt=dt, atoms=n)
                rec = dict(system=sysname, mult=m, atoms=n, engine=engine, steps=steps, every=every, dt=dt,
                           threads=threads, wall_s=wall, elapsed_s=time.time() - t0, samples=len(rows))
                open(path, "a").write(json.dumps(rec) + "\n")
                e = rows[:, 3]
                log(f"drift {sysname} {m}x {engine}: {steps} steps, {len(rows)} samples, "
                    f"E {e[0]:.4f} -> {e[-1]:.4f}, wall {wall:.0f} s")


# ----------------------------------------------------------------------------- analysis
def d_coefficient(t, e):
    """Random-walk coefficient: least-squares fit of c + D tau to the mean square of E(t + tau) - E(t),
    tau = T/64, T/32, T/16, T/8. Returns D."""
    T = t[-1] - t[0]
    h = t[1] - t[0]
    taus, msq = [], []
    for frac in (64, 32, 16, 8):
        k = max(1, int(round(T / frac / h)))
        d = e[k:] - e[:-k]
        taus.append(k * h)
        msq.append(np.mean(d * d))
    A = np.column_stack([np.ones(len(taus)), taus])
    c, D = np.linalg.lstsq(A, np.array(msq), rcond=None)[0]
    return D


def analyse():
    res = []
    for line in open(os.path.join(OUT, "runs.jsonl")):
        d = json.loads(line)
        z = np.load(os.path.join(SERIES, f"{d['system']}_{d['mult']}x_{d['engine']}.npz"))
        rows, n = z["rows"], int(z["atoms"])
        t = rows[:, 0] * d["dt"]
        e = rows[:, 3]
        T = t[-1] - t[0]
        slope = np.polyfit(t, e, 1)[0]
        D = d_coefficient(t, e)
        # D of each quarter of the run, for a standard error
        q = len(t) // 4
        Dq = [d_coefficient(t[i * q:(i + 1) * q], e[i * q:(i + 1) * q]) for i in range(4)]
        se_slope = math.sqrt(6.0 * max(D, 0.0) / (5.0 * T))
        res.append(dict(system=d["system"], mult=d["mult"], atoms=n, engine=d["engine"], length=T,
                        slope_per_atom=slope / n, slope_se_per_atom=se_slope / n,
                        D_per_atom=D / n, D_se_per_atom=float(np.std(Dq, ddof=1) / 2.0) / n,
                        fluct_per_sqrt_atom=float(np.std(e - np.polyval(np.polyfit(t, e, 1), t)) / math.sqrt(n))))
    sp = [json.loads(l) for l in open(os.path.join(OUT, "speed.jsonl"))] if os.path.exists(os.path.join(OUT, "speed.jsonl")) else []
    json.dump(dict(drift=res, speed=sp), open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    # the master data file gets the same numbers (best of 3 for speed)
    dpath = os.path.join(HERE, "..", "data.json")
    D = json.load(open(dpath))
    D["scaling"] = dict(
        note=("Core Ultra 7 258V. LJ/cut 4000, 32000, 108000 atoms; SPC/E 3000, 24000, 81000 atoms (1x, 2x, 3x box side), "
              "PME grid 32, 64, 96, alpha 3.47046/nm. Speed: MD loop only, best of 3, 1 thread (CPU 0) and 4 threads "
              "(CPUs 0-3); GPU: Arc 140V. Drift: one NVE run per engine and size from the same state, atoms x length "
              "1e7 atom tau (LJ) and 3e6 atom ps (SPC/E); LAMMPS and OpenMM SPC/E 1/4, rattle cluster-f64 SPC/E 1/2. "
              "Slope: least squares; s.e. sqrt(6D/(5T)). D: fit of c + D tau to the mean square of E(t+tau) - E(t), "
              "tau = T/64 to T/8; s.e. from the 4 quarters of the run. LAMMPS SPC/E: PPPM, diff ad, SHAKE 1e-8. "
              "Tools: tools/scaling.py."),
        speed=[dict(system=r["system"], atoms=r["atoms"], engine=r["engine"], threads=r["threads"],
                    us_per_step=round(min(r["us_per_step"]), 2)) for r in sp],
        drift=[{k: (round(v, 6) if k == "length" else v) for k, v in r.items()} for r in res])
    raw = open(dpath).read()
    indent = 1 if raw.startswith('{\n "') else 2
    open(dpath, "w").write(json.dumps(D, indent=indent, ensure_ascii=False) + "\n")
    for r in res:
        print(f"{r['system']:5s} {r['atoms']:7d} {r['engine']:11s} T={r['length']:9.1f} slope/N={r['slope_per_atom']:+.2e} "
              f"± {r['slope_se_per_atom']:.1e}  D/N={r['D_per_atom']:.2e} ± {r['D_se_per_atom']:.1e}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "build":
        build()
    elif cmd == "states":
        states()
    elif cmd == "speed":
        speed()
    elif cmd == "drift":
        sysl = [a for a in sys.argv[2:] if a in ("lj", "spce")] or ["lj", "spce"]
        engl = [a for a in sys.argv[2:] if a in ENGINES] or ENGINES
        drift(sysl, engl)
    elif cmd == "analyse":
        analyse()
    else:
        raise SystemExit(__doc__)
