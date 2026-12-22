#!/usr/bin/env python3
"""GPU speed, memory and drift of rattle Vulkan, GROMACS (CUDA or SYCL), OpenMM CUDA and LAMMPS (KOKKOS, GPU package).

usage: gpu_bench.py CONFIG.json speed [ENGINE ...]   time per step, best of 3, one pinned host thread
       gpu_bench.py CONFIG.json memory [ENGINE ...]  peak host memory (RSS) and peak GPU memory, SPC/E 1x, 2x, 3x
       gpu_bench.py CONFIG.json drift                GROMACS md-vv on the GPU, SPC/E 3000 atoms, 199 ps NVE

CONFIG (JSON): "machine", "gpu", "cpu" (the host CPU, for example "0"), "work", "out" (JSON lines),
"scaling_states" (the 2x and 3x states of scaling.py), and the programs that the machine has:
"md_gpu" + "spv" (rattle Vulkan), "gmx_gpu" (GROMACS mixed precision with CUDA or SYCL), "gmx_env" (extra
environment of GROMACS, for example {"ONEAPI_DEVICE_SELECTOR": "level_zero:gpu"}), "omm_py" (Python with
OpenMM CUDA), "lmp_kk" (LAMMPS with KOKKOS CUDA), "lmp_gpu" (LAMMPS with the GPU package, mixed precision).

Systems: LJ 4000 atoms, SPC/E and SPC/Fw 1000 molecules (states/), and LJ and SPC/E boxes of 2 and 3 times the
side (scaling.py states). The same cut-offs, LJ potential shift, PME order 4, alpha 3.4705 nm^-1 and grids
32^3, 64^3 and 96^3 in all engines. Engines:
  rattle-vulkan       md_gpu
  gromacs-vv          GROMACS md-vv: -nb gpu -pme gpu (-bonded gpu with bonds); the CPU does the integration
  gromacs-lf          GROMACS md (leap-frog): -nb gpu -pme gpu -update gpu (-bonded gpu with bonds), GMX_CUDA_GRAPH=1
  gromacs-*           the GROMACS pair list of GPU runs: nstlist 100, verlet-buffer-tolerance 0.005, dynamic pruning
  gromacs-*-nstlist10 the pair list of the CPU runs: nstlist 10, fixed buffer (verlet-buffer-tolerance -1)
  openmm-single       OpenMM CUDA, single precision
  openmm-mixed        OpenMM CUDA, mixed precision
  lammps-kokkos       LAMMPS KOKKOS (CUDA, double precision): -k on g 1 -sf kk
  lammps-gpu          LAMMPS GPU package (mixed precision): -sf gpu -pk gpu 1
GROMACS: -notunepme (fixed PME grid and cut-off). LAMMPS on the GPU: PPPM with ik differentiation (pppm/gpu
has no analytic differentiation; the CPU runs use ad).
GROMACS has no double-precision GPU build. Time: MD loop only (GROMACS -resethway, LAMMPS "Loop time",
OpenMM and rattle: timed steps after a warm-up), microseconds per step.
"""
import json
import os
import re
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cmplib as C  # noqa: E402

ALPHA = 3.470459193712083  # nm^-1: erfc(alpha rc) = 1e-5 at rc = 0.9 nm, as all engines
STATES = os.path.join(HERE, "..", "states")
BASE = {"lj": "lj4000_s1.state", "spce": "spce1000_s1.state", "spcfw": "spcfw1000_e1.state"}
SYSTEMS = [("lj", 1), ("spce", 1), ("spcfw", 1), ("lj", 2), ("lj", 3), ("spce", 2), ("spce", 3)]
ENGINES = ["rattle-vulkan", "gromacs-vv", "gromacs-lf", "gromacs-vv-nstlist10", "gromacs-lf-nstlist10", "openmm-single",
           "openmm-mixed", "lammps-kokkos", "lammps-gpu"]
NEEDS = {"rattle-vulkan": "md_gpu", "gromacs-vv": "gmx_gpu", "gromacs-lf": "gmx_gpu", "gromacs-vv-nstlist10": "gmx_gpu",
         "gromacs-lf-nstlist10": "gmx_gpu", "openmm-single": "omm_py",
         "openmm-mixed": "omm_py", "lammps-kokkos": "lmp_kk", "lammps-gpu": "lmp_gpu"}
STEPS = {"lj": {1: 10000, 2: 3000, 3: 1500}, "spce": {1: 4000, 2: 1500, 3: 600}, "spcfw": {1: 4000}}
SLOW = {"lammps-kokkos": 0.25, "lammps-gpu": 0.25}  # fewer steps for the slower engines
REPS = 3
CFG = {}


def log(msg):
    print(f"[{time.strftime('%T')}] {msg}", flush=True)


def state(sysname, m):
    if m == 1:
        return os.path.join(STATES, BASE[sysname])
    return os.path.join(CFG["scaling_states"], f"{sysname}_{m}x.state")


def nsteps(engine, sysname, m):
    return max(100, int(STEPS[sysname][m] * SLOW.get(engine, 1.0)))


def run_rss(cmd, env=None, cwd=None, timeout=7200):
    """Runs cmd on the host CPU. Gives (stdout + stderr, peak RSS in MB from os.wait4, peak GPU memory of the
    process in MB from nvidia-smi, or None)."""
    full = ["taskset", "-c", CFG["cpu"]] + cmd
    r_fd, w_fd = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(r_fd)
        os.dup2(w_fd, 1)
        os.dup2(w_fd, 2)
        if cwd:
            os.chdir(cwd)
        os.execvpe(full[0], full, env or os.environ)
    os.close(w_fd)
    peak = {"gpu": None}
    done = threading.Event()

    def tree():  # the child and its descendants
        parent = {}
        for d in os.listdir("/proc"):
            if d.isdigit():
                try:
                    parent[int(d)] = int(open(f"/proc/{d}/stat").read().rsplit(")", 1)[1].split()[1])
                except (OSError, IndexError, ValueError):
                    pass
        out, grow = {pid}, True
        while grow:
            new = {p for p, pp in parent.items() if pp in out} - out
            grow = bool(new)
            out |= new
        return out

    def watch():
        while not done.is_set():
            try:
                q = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                                   capture_output=True, text=True, timeout=10).stdout
                pids, total = tree(), 0.0
                for line in q.splitlines():
                    p2, mb = [x.strip() for x in line.split(",")]
                    if int(p2) in pids:
                        total += float(mb)
                if total:
                    peak["gpu"] = max(peak["gpu"] or 0.0, total)
            except (OSError, ValueError, subprocess.TimeoutExpired):
                return
            time.sleep(0.2)
    if CFG.get("nvidia"):
        threading.Thread(target=watch, daemon=True).start()
    chunks = []
    with os.fdopen(r_fd) as f:
        for line in f:
            chunks.append(line)
    _, status, ru = os.wait4(pid, 0)
    done.set()
    out = "".join(chunks)
    if os.waitstatus_to_exitcode(status):
        raise RuntimeError(f"{cmd[0]} exit {status}: " + out[-1500:])
    return out, ru.ru_maxrss / 1024.0, peak["gpu"]


def water_args(sysname, m):
    if sysname == "lj":
        return []
    return ["--water", sysname, "--cutoff", "0.9", "--pme-grid", str(32 * m), "--pme-alpha", repr(ALPHA)]


# ----------------------------------------------------------------------------- engines: (us per step, rss, gpu MB)
def rattle_vulkan(sysname, m, n):
    out, rss, gpu = run_rss([CFG["md_gpu"], "--comm-every", "0", "--spv-dir", CFG["spv"], "--load-state",
                             state(sysname, m), *water_args(sysname, m), "--equil", "0", "--steps", str(n),
                             "--print-every", str(n)])
    return 1e6 * float(re.search(r"wall_s=([0-9.eE+-]+)", out).group(1)) / n, rss, gpu


def gromacs_files(sysname, m, n, mode, fixed):
    wd = os.path.join(CFG["work"], f"gmx_{mode}_{'fixed' if fixed else 'auto'}_{sysname}_{m}x_{n}")
    if os.path.exists(os.path.join(wd, "run.tpr")):
        return wd
    meta, pos, vel, _ = C.load_state(state(sysname, m))
    if sysname == "lj":
        C.gmx_lj_files(wd, meta, pos, vel, n, n, nstlist=10)
    else:
        C.gmx_water_files(wd, meta, C.whole(pos, meta["L"]), vel, n, n, pme_grid=32 * m, nstlist=10, model=sysname)
    mdp = open(os.path.join(wd, "run.mdp")).read()
    if mode == "lf":
        mdp = re.sub(r"(?m)^integrator\s*=\s*md-vv\s*$", "integrator               = md", mdp)
        assert "= md\n" in mdp
    if not fixed:
        # The GROMACS pair list of GPU runs: nstlist 100 (mdrun sets this value with a GPU, but not in NVE, thus the
        # input gives it), buffer from verlet-buffer-tolerance 0.005 (default), dynamic pruning.
        mdp = re.sub(r"(?m)^verlet-buffer-tolerance\s*=.*$", "verlet-buffer-tolerance  = 0.005", mdp)
        mdp = re.sub(r"(?m)^rlist\s*=.*\n", "", mdp)
        mdp = re.sub(r"(?m)^nstlist\s*=.*$", "nstlist                  = 100", mdp)
    open(os.path.join(wd, "run.mdp"), "w").write(mdp)
    run_rss([CFG["gmx_gpu"], "grompp", "-f", "run.mdp", "-c", "conf.g96", "-p", "topol.top", "-o",
                         "run.tpr", "-maxwarn", "5"], cwd=wd, env=gmx_env())
    return wd


def gmx_env():
    env = dict(os.environ, OMP_NUM_THREADS="1")
    env.update(CFG.get("gmx_env", {}))
    return env


def gromacs(sysname, m, n, mode, fixed=False, deffnm="speed"):
    wd = gromacs_files(sysname, m, n, mode, fixed)
    cmd = [CFG["gmx_gpu"], "mdrun", "-s", "run.tpr", "-deffnm", deffnm, "-ntmpi", "1", "-ntomp", "1", "-pin", "off",
           "-noconfout", "-notunepme", "-nb", "gpu"]
    if deffnm == "speed":
        cmd += ["-resethway"]
    if sysname != "lj":
        cmd += ["-pme", "gpu"]
    if sysname == "spcfw":  # LJ and SPC/E have no bonded interactions (SPC/E: SETTLE only)
        cmd += ["-bonded", "gpu"]
    env = gmx_env()
    if mode == "lf":
        cmd += ["-update", "gpu"]
        env["GMX_CUDA_GRAPH"] = "1"
    out, rss, gpu = run_rss(cmd, env=env, cwd=wd)
    logtxt = open(os.path.join(wd, f"{deffnm}.log")).read()
    perf = float(re.search(r"Performance:\s+([0-9.]+)", logtxt).group(1))
    dt = C.load_state(state(sysname, m))[0]["dt"]
    nst = re.findall(r"(?m)^\s*nstlist\s*=\s*(\d+)", logtxt)
    rl = re.findall(r"rlist ([0-9.]+) nm", logtxt)
    note = f"nstlist {nst[0] if nst else '?'}, rlist {rl[-1] if rl else '?'} nm"
    return dt * 1e-3 * 86400.0 / perf * 1e6, rss, gpu, note


def openmm(sysname, m, n, precision):
    out, rss, gpu = run_rss([CFG["omm_py"], os.path.abspath(__file__), "--openmm-child", sysname, str(m), precision,
                             str(n), CFG["scaling_states"]])
    mm = re.search(r"OPENMM_US=([0-9.eE+-]+) PLATFORM=(\S+) VERSION=(\S+)", out)
    return float(mm.group(1)), rss, gpu, f"OpenMM {mm.group(3)} {mm.group(2)}"


def openmm_child(sysname, m, precision, n):
    import openmm as mmlib
    meta, pos, vel, _ = C.load_state(state(sysname, m))
    L = meta["L"]
    if sysname == "lj":
        system = mmlib.System()
        system.setDefaultPeriodicBoxVectors(mmlib.Vec3(L, 0, 0), mmlib.Vec3(0, L, 0), mmlib.Vec3(0, 0, L))
        nb = mmlib.NonbondedForce()
        nb.setNonbondedMethod(mmlib.NonbondedForce.CutoffPeriodic)
        nb.setCutoffDistance(meta["rc"])
        nb.setUseDispersionCorrection(False)
        for _ in range(meta["N"]):
            system.addParticle(meta["mass"])
            nb.addParticle(0.0, meta["sigma"], meta["epsilon"])
        system.addForce(nb)
    else:
        system, _ = C.omm_water_system(meta, "pme", alpha=ALPHA, grid=32 * m, rigid=(sysname == "spce"),
                                       model=sysname)
        pos = C.whole(pos, L)
    integ = mmlib.VerletIntegrator(meta["dt"])
    ctx = mmlib.Context(system, integ, mmlib.Platform.getPlatformByName("CUDA"), {"Precision": precision})
    ctx.setPositions(pos)
    ctx.setVelocities(vel)
    integ.step(max(5, n // 20))
    ctx.getState(getEnergy=True)
    t0 = time.perf_counter()
    integ.step(n)
    ctx.getState(getEnergy=True)
    t = time.perf_counter() - t0
    print(f"OPENMM_US={1e6 * t / n:.4f} PLATFORM={ctx.getPlatform().getName()} VERSION={mmlib.__version__}")


def lammps(sysname, m, n, kind):
    """LAMMPS in a child process of this script (cmplib makes the input; os.wait4 gives the peak RSS)."""
    out, rss, gpu = run_rss([sys.executable, os.path.abspath(__file__), "--lammps-child", sysname, str(m), kind, str(n),
                             CFG["scaling_states"], CFG["lmp_kk" if kind == "kokkos" else "lmp_gpu"], CFG["work"]])
    return float(re.search(r"LAMMPS_US=([0-9.eE+-]+)", out).group(1)), rss, gpu, ""


def lammps_child(sysname, m, kind, n, lmp, work):
    C.LMP = lmp
    C.NICE = []
    if kind == "kokkos":
        C.LMP_ACCEL = ["-k", "on", "g", "1", "-sf", "kk", "-pk", "kokkos", "neigh", "half", "newton", "on"]
    else:
        C.LMP_ACCEL = ["-sf", "gpu", "-pk", "gpu", "1"]
    meta, pos, vel, _ = C.load_state(state(sysname, m))
    wd = os.path.join(work, f"lmp_{kind}_{sysname}_{m}x")
    if sysname == "lj":
        r = C.lammps_lj(wd, meta, pos, vel, n, n, threads=1, timeout=7200)
    else:
        ks = ["kspace_style pppm 1e-5",
              f"kspace_modify order 4 mesh {32 * m} {32 * m} {32 * m} gewald {ALPHA / 10.0:.15f} diff ik"]
        r = C.lammps_water(wd, meta, C.whole(pos, meta["L"]), vel, n, n, ks, threads=1, timeout=7200, model=sysname)
    print(f"LAMMPS_US={1e6 * float(re.findall(r'Loop time of ([0-9.eE+-]+)', r['log'])[-1]) / n:.4f}")


def measure(engine, sysname, m, n):
    if engine == "rattle-vulkan":
        us, rss, gpu = rattle_vulkan(sysname, m, n)
        return us, rss, gpu, ""
    if engine.startswith("gromacs"):
        return gromacs(sysname, m, n, engine.split("-")[1], fixed=engine.endswith("nstlist10"))
    if engine.startswith("openmm"):
        return openmm(sysname, m, n, engine.split("-")[1])
    return lammps(sysname, m, n, engine.split("-")[1])


def record(rec):
    rec.update(machine=CFG["machine"], gpu=CFG["gpu"], host_cpu=CFG["cpu"], time=time.strftime("%Y-%m-%dT%H:%M:%S"))
    with open(CFG["out"], "a") as f:
        f.write(json.dumps(rec) + "\n")


def done_keys(kind):
    keys = set()
    if os.path.exists(CFG["out"]):
        for line in open(CFG["out"]):
            r = json.loads(line)
            if r.get("kind") == kind and "error" not in r:
                keys.add((r["engine"], r["system"], r["m"]))
    return keys


def speed(engines):
    done = done_keys("speed")
    for sysname, m in SYSTEMS:
        for eng in engines:
            if (eng, sysname, m) in done:
                continue
            n = nsteps(eng, sysname, m)
            vals, note = [], ""
            try:
                measure(eng, sysname, m, max(100, n // 10))  # warm-up run: clocks up, kernels compiled and cached
                for _ in range(REPS):
                    us, rss, gpu, note = measure(eng, sysname, m, n)
                    vals.append(us)
            except Exception as e:  # noqa: BLE001  (a failed engine is a result: it is logged, the others go on)
                record({"kind": "speed", "engine": eng, "system": sysname, "m": m, "error": str(e)[-800:]})
                log(f"{eng} {sysname} {m}x FAILED: {str(e)[-300:]}")
                continue
            record({"kind": "speed", "engine": eng, "system": sysname, "m": m, "steps": n, "us_per_step": min(vals),
                    "all": vals, "note": note})
            log(f"{eng} {sysname} {m}x: {min(vals):.2f} us/step {[round(v, 2) for v in vals]}")


def memory(engines):
    done = done_keys("memory")
    for m in (1, 2, 3):
        for eng in engines:
            if (eng, "spce", m) in done:
                continue
            try:
                us, rss, gpu, note = measure(eng, "spce", m, 3000 // m)  # long enough for nvidia-smi
            except Exception as e:  # noqa: BLE001
                record({"kind": "memory", "engine": eng, "system": "spce", "m": m, "error": str(e)[-800:]})
                continue
            record({"kind": "memory", "engine": eng, "system": "spce", "m": m, "rss_MB": round(rss, 1),
                    "gpu_MB": gpu})
            log(f"memory {eng} spce {m}x: RSS {rss:.1f} MB, GPU {gpu} MB")


def drift():
    """GROMACS md-vv on the GPU, SPC/E 3000 atoms, 2 fs, 99500 steps (199 ps), energies every 50 steps."""
    n, every = 99500, 50
    wd = os.path.join(CFG["work"], "gmx_drift_spce")
    meta, pos, vel, _ = C.load_state(state("spce", 1))
    if not os.path.exists(os.path.join(wd, "run.tpr")):
        C.gmx_water_files(wd, meta, C.whole(pos, meta["L"]), vel, n, every, pme_grid=32, nstlist=10, model="spce")
        run_rss([CFG["gmx_gpu"], "grompp", "-f", "run.mdp", "-c", "conf.g96", "-p", "topol.top", "-o", "run.tpr",
                 "-maxwarn", "5"], cwd=wd, env=gmx_env())
    cmd = [CFG["gmx_gpu"], "mdrun", "-s", "run.tpr", "-deffnm", "run", "-ntmpi", "1", "-ntomp", "1", "-pin", "off",
           "-noconfout", "-notunepme", "-nb", "gpu", "-pme", "gpu"]
    run_rss(cmd, env=gmx_env(), cwd=wd, timeout=40000)
    C.GMX = CFG["gmx_gpu"]
    e = C.gmx_energy(wd)
    t = e["t"]
    g = lambda *names: next(e[k] for k in names if k in e)  # noqa: E731
    etot = g("Total-Energy", "Total Energy")
    json.dump({"t_ps": list(map(float, t)), "etot": list(map(float, etot))},
              open(os.path.join(wd, "energy.json"), "w"))
    record({"kind": "drift", "engine": "gromacs-vv", "system": "spce", "m": 1, "steps": n, "every": every,
            "energy_file": os.path.join(wd, "energy.json")})
    log(f"drift done: {len(t)} energies, E0 {etot[0]:.3f}, E_end {etot[-1]:.3f}")


def main():
    if sys.argv[1] == "--openmm-child":
        CFG["scaling_states"] = sys.argv[6]
        openmm_child(sys.argv[2], int(sys.argv[3]), sys.argv[4], int(sys.argv[5]))
        return
    if sys.argv[1] == "--lammps-child":
        CFG["scaling_states"] = sys.argv[6]
        lammps_child(sys.argv[2], int(sys.argv[3]), sys.argv[4], int(sys.argv[5]), sys.argv[7], sys.argv[8])
        return
    CFG.update(json.load(open(sys.argv[1])))
    for k in ("md_gpu", "spv", "gmx_gpu", "omm_py", "lmp_kk", "lmp_gpu", "work", "out", "scaling_states"):
        if k in CFG:
            CFG[k] = os.path.expanduser(CFG[k])
    os.makedirs(CFG["work"], exist_ok=True)
    what = sys.argv[2]
    engines = [e for e in (sys.argv[3:] or ENGINES) if CFG.get(NEEDS[e])]
    if what == "speed":
        speed(engines)
    elif what == "memory":
        memory(engines)
    elif what == "drift":
        drift()


if __name__ == "__main__":
    main()
