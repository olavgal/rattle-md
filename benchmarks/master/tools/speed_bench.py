#!/usr/bin/env python3
"""Speed of all engine versions on one machine: the same states, steps and protocol on each machine.

usage: speed_bench.py CONFIG.json [ROW ...]

CONFIG gives the machine name, the paths of the programs and the CPU sets (see machines/*.json).
Rows (the keys of data.json "speed"): rattle cluster-f32, rattle cluster-f32 mixed, rattle cluster-f64, GROMACS mixed,
GROMACS double, LAMMPS, OpenMM CPU, OpenMM Reference, HOOMD-blue CPU, ESPResSo (CPU, 1 and 4
threads; ESPResSo: MPI ranks) and rattle Vulkan, OpenMM GPU single/mixed/double, HOOMD-blue GPU
(GPU, one host thread on the first CPU). Time: the MD loop only (no set-up), best of 3, in
microseconds per step. Results are added to CONFIG["out"] (JSON lines); a done result is not run again.
States: benchmarks/master/states (LJ 4000 atoms, SPC/E and SPC/Fw 1000 molecules).
"""
import json
import os
import re
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cmplib as C  # noqa: E402

ALPHA = 3.470459193712083  # nm^-1: erfc(alpha rc) = 1e-5 at rc = 0.9 nm, as all engines
STATES = os.path.join(HERE, "..", "states")
STATE = {"lj": "lj4000_s1.state", "spce": "spce1000_s1.state", "spcfw": "spcfw1000_e1.state"}
REPS = 3
STEPS = {  # steps of one timed run: about 0.5 to 2 s on the fastest engine
    "rattle": {"lj": 5000, "spce": 2000, "spcfw": 2000},
    "rattle-gpu": {"lj": 20000, "spce": 5000, "spcfw": 5000},
    "gromacs": {"lj": 5000, "spce": 2000, "spcfw": 2000},
    "lammps": {"lj": 2000, "spce": 500, "spcfw": 500},
    "openmm-cpu": {"lj": 2000, "spce": 500, "spcfw": 500},
    "openmm-ref": {"lj": 50, "spce": 10, "spcfw": 10},
    "openmm-gpu": {"lj": 10000, "spce": 2000, "spcfw": 2000},
    "hoomd-cpu": {"lj": 1000, "spce": 100, "spcfw": 100},
    "hoomd-gpu": {"lj": 5000, "spce": 1000, "spcfw": 1000},
    "espresso": {"lj": 2000, "spce": 200, "spcfw": 200},
}
CPU_ROWS = ["rattle cluster-f32", "rattle cluster-f32 mixed", "rattle cluster-f64", "GROMACS mixed", "GROMACS double", "LAMMPS", "OpenMM CPU",
            "OpenMM Reference", "HOOMD-blue CPU", "ESPResSo"]
GPU_ROWS = ["rattle Vulkan", "OpenMM GPU single", "OpenMM GPU mixed", "OpenMM GPU double", "HOOMD-blue GPU"]

CFG = {}


def log(msg):
    print(f"[{time.strftime('%T')}] {msg}", flush=True)


def state(bench):
    return os.path.join(STATES, STATE[bench])


def run(cmd, cpus, env=None, cwd=None, timeout=7200):
    r = subprocess.run(["taskset", "-c", cpus] + cmd, capture_output=True, text=True, env=env, cwd=cwd,
                       timeout=timeout)
    if r.returncode:
        raise RuntimeError(f"{cmd[0]} exit {r.returncode}: " + (r.stdout + r.stderr)[-800:])
    return r.stdout + "\n" + r.stderr


def pinned(cpus):
    """Context: this process (and its children) on the CPU set."""
    class P:
        def __enter__(self):
            self.old = os.sched_getaffinity(0)
            os.sched_setaffinity(0, {int(c) for c in cpus.split(",")})

        def __exit__(self, *a):
            os.sched_setaffinity(0, self.old)
    return P()


def water(bench):
    return ["--water", bench, "--cutoff", "0.9", "--pme-grid", "32", "--pme-alpha", repr(ALPHA)] if bench != "lj" else []


# ----------------------------------------------------------------------------- engines (return us per step)
def rattle(bench, engine, threads, cpus, extra=()):
    n = STEPS["rattle"][bench]
    out = run([CFG["md_sim"], "--comm-every", "0", "--engine", "nlist", "--threads", "1", "--load-state", state(bench), *water(bench), "--equil", "0", "--steps", str(n),
               "--print-every", str(n), "--engine", engine, "--threads", str(threads), *extra], cpus)
    return 1e6 * float(re.search(r"wall_s=([0-9.eE+-]+)", out).group(1)) / n


def rattle_gpu(bench, cpus):
    n = STEPS["rattle-gpu"][bench]
    out = run([CFG["md_gpu"], "--comm-every", "0", "--spv-dir", CFG["spv"], "--load-state", state(bench), *water(bench), "--equil", "0",
               "--steps", str(n), "--print-every", str(n)], cpus)
    return 1e6 * float(re.search(r"wall_s=([0-9.eE+-]+)", out).group(1)) / n


def gromacs(bench, gmx, threads, cpus):
    n = STEPS["gromacs"][bench]
    wd = os.path.join(CFG["work"], f"gmx_{os.path.basename(gmx)}_{bench}")
    if not os.path.exists(os.path.join(wd, "run.tpr")):
        meta, pos, vel, _ = C.load_state(state(bench))
        if bench == "lj":
            C.gmx_lj_files(wd, meta, pos, vel, n, n, nstlist=10)
        else:
            C.gmx_water_files(wd, meta, C.whole(pos, meta["L"]), vel, n, n, nstlist=10, model=bench)
        run([gmx, "grompp", "-f", "run.mdp", "-c", "conf.g96", "-p", "topol.top", "-o", "run.tpr", "-maxwarn", "5"],
            cpus, cwd=wd)
    cmd = [gmx, "mdrun", "-s", "run.tpr", "-deffnm", "speed", "-ntmpi", "1", "-ntomp", str(threads), "-nb", "cpu",
           "-pin", "off", "-noconfout", "-resethway"]
    if bench != "lj":
        cmd += ["-pme", "cpu"]
    run(cmd, cpus, env=dict(os.environ, OMP_NUM_THREADS=str(threads)), cwd=wd)
    perf = float(re.search(r"Performance:\s+([0-9.]+)", open(os.path.join(wd, "speed.log")).read()).group(1))
    meta = C.load_state(state(bench))[0]
    return meta["dt"] * 1e-3 * 86400.0 / perf * 1e6  # ns/day -> us per step


def lammps(bench, threads, cpus):
    n = STEPS["lammps"][bench]
    meta, pos, vel, _ = C.load_state(state(bench))
    wd = os.path.join(CFG["work"], f"lmp_{bench}_{threads}")
    with pinned(cpus):
        if bench == "lj":
            r = C.lammps_lj(wd, meta, pos, vel, n, n, threads=threads, timeout=7200)
        else:
            ks = ["kspace_style pppm 1e-5", f"kspace_modify order 4 mesh 32 32 32 gewald {ALPHA / 10.0:.15f} diff ad"]
            r = C.lammps_water(wd, meta, C.whole(pos, meta["L"]), vel, n, n, ks, threads=threads, timeout=7200,
                               model=bench)
    return 1e6 * float(re.findall(r"Loop time of ([0-9.eE+-]+)", r["log"])[-1]) / n


def openmm_system(bench):
    """LJ: NonbondedForce (no potential shift, the same forces as LJ/cut with shift: the fast kernel).
    Water: PME 32^3, the same alpha; SPC/E rigid (SETTLE), SPC/Fw flexible."""
    import openmm as mm
    meta, pos, vel, _ = C.load_state(state(bench))
    L = meta["L"]
    if bench == "lj":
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
        return system, pos, vel, meta["dt"]
    system, _ = C.omm_water_system(meta, "pme", alpha=ALPHA, grid=32, rigid=(bench == "spce"), model=bench)
    return system, C.whole(pos, L), vel, meta["dt"]


def openmm(bench, platform, props, n, cpus):
    """In a child process: the Python of CONFIG openmm_gpu_py (an OpenMM build for the GPU driver) for the GPU
    platforms, else this Python."""
    py = CFG.get("openmm_gpu_py", sys.executable) if platform in ("CUDA", "OpenCL") else sys.executable
    out = run([py, os.path.abspath(__file__), "--openmm-child", bench, platform, json.dumps(props), str(n)], cpus,
              env=dict(os.environ, MD_ENV=os.environ.get("MD_ENV", "")) if os.environ.get("MD_ENV") else None)
    m = re.search(r"OPENMM_US=([0-9.eE+-]+) PLATFORM=(\S+)", out)
    return float(m.group(1)), m.group(2)


def openmm_child(bench, platform, props, n):
    import openmm as mm
    cpus = ",".join(str(c) for c in sorted(os.sched_getaffinity(0)))
    with pinned(cpus):
        system, pos, vel, dt = openmm_system(bench)
        integ = mm.VerletIntegrator(dt)
        ctx = mm.Context(system, integ, mm.Platform.getPlatformByName(platform), props)
        ctx.setPositions(pos)
        ctx.setVelocities(vel)
        integ.step(max(5, n // 20))  # warm-up: kernels compiled, list built
        ctx.getState(getEnergy=True)
        t0 = time.perf_counter()
        integ.step(n)
        ctx.getState(getEnergy=True)  # waits for the device
        t = time.perf_counter() - t0
        name = ctx.getPlatform().getName()
        del ctx, integ
    print(f"OPENMM_US={1e6 * t / n:.4f} PLATFORM={name}")


def hoomd(bench, dev, cpus):
    n = STEPS[f"hoomd-{dev}"][bench]
    out = run([CFG["hoomd_py"], os.path.join(HERE, "hoomd_bench.py"), "speed", bench, state(bench), str(n), dev], cpus,
              cwd=CFG["work"])
    return float(re.search(r"SPEED \S+ \S+ ([0-9.]+) us/step", out).group(1))


def espresso(bench, ranks, cpus):
    n = STEPS["espresso"][bench]
    cmd = [CFG["espresso"], os.path.join(HERE, "espresso_bench.py"), "speed", bench, state(bench), str(n)]
    if ranks > 1:
        cmd = ["mpiexec", "--bind-to", "none", "-n", str(ranks)] + cmd
    out = run(cmd, cpus, cwd=CFG["work"])
    return float(re.search(r"SPEED \S+ ([0-9.]+) us/step", out).group(1))


# ----------------------------------------------------------------------------- jobs
def jobs():
    cp = CFG["cpus"]
    gpu_cpu = cp["1"]
    out = []
    for bench in ("lj", "spce", "spcfw"):
        for t in (1, 4):
            c = cp[str(t)]
            out += [("rattle cluster-f32", bench, t, lambda b=bench, t=t, c=c: rattle(b, "cluster-f32", t, c)),
                    ("rattle cluster-f32 mixed", bench, t, lambda b=bench, t=t, c=c: rattle(
                        b, "cluster-f32", t, c, ("--precision", "mixed"))),
                    ("rattle cluster-f64", bench, t, lambda b=bench, t=t, c=c: rattle(b, "cluster-f64", t, c)),
                    ("GROMACS mixed", bench, t, lambda b=bench, t=t, c=c: gromacs(b, CFG["gmx"], t, c)),
                    ("GROMACS double", bench, t, lambda b=bench, t=t, c=c: gromacs(b, CFG["gmx_d"], t, c)),
                    ("LAMMPS", bench, t, lambda b=bench, t=t, c=c: lammps(b, t, c)),
                    ("OpenMM CPU", bench, t, lambda b=bench, t=t, c=c: openmm(
                        b, "CPU", {"Threads": str(t)}, STEPS["openmm-cpu"][b], c)),
                    ("ESPResSo", bench, t, lambda b=bench, t=t, c=c: espresso(b, t, c))]
        out += [("OpenMM Reference", bench, 1, lambda b=bench: openmm(b, "Reference", {}, STEPS["openmm-ref"][b],
                                                                      cp["1"])),
                ("HOOMD-blue CPU", bench, 1, lambda b=bench: hoomd(b, "cpu", cp["1"]))]
        out += [("rattle Vulkan", bench, 0, lambda b=bench: rattle_gpu(b, gpu_cpu))]
        for prec in ("single", "mixed", "double") if CFG.get("openmm_gpu_platform") else ():
            out.append((f"OpenMM GPU {prec}", bench, 0, lambda b=bench, p=prec: openmm(
                b, CFG["openmm_gpu_platform"], {"Precision": p}, STEPS["openmm-gpu"][b], gpu_cpu)))
        if CFG.get("hoomd_gpu"):
            out.append(("HOOMD-blue GPU", bench, 0, lambda b=bench: hoomd(b, "gpu", gpu_cpu)))
    return out


def main():
    CFG.update(json.load(open(sys.argv[1])))
    for k in ("md_sim", "md_gpu", "spv", "work", "out", "gmx", "gmx_d", "lmp", "hoomd_py", "espresso", "openmm_gpu_py"):
        if k in CFG:
            CFG[k] = os.path.expanduser(CFG[k])  # "~/..." in the machine files
        if k in CFG and not os.path.isabs(CFG[k]):
            CFG[k] = os.path.normpath(os.path.join(HERE, CFG[k]))
    for k in ("gmx_d", "espresso", "hoomd_py"):  # an engine that is not installed: no rows, not an error
        if k in CFG and not os.path.exists(CFG[k]):
            log(f"{k}: {CFG[k]} not found, its rows are not measured")
            del CFG[k]
    want = sys.argv[2:]
    os.makedirs(CFG["work"], exist_ok=True)
    done = set()
    if os.path.exists(CFG["out"]):
        for line in open(CFG["out"]):
            r = json.loads(line)
            if "us_per_step" in r:
                done.add((r["row"], r["bench"], r["threads"]))
    C.GMX = CFG.get("gmx", C.GMX)
    C.LMP = CFG.get("lmp", C.LMP)
    for row, bench, t, fn in jobs():
        if (want and row not in want) or (row, bench, t) in done:
            continue
        if row in ("GROMACS double",) and not CFG.get("gmx_d") or row == "ESPResSo" and not CFG.get("espresso") \
                or row.startswith("HOOMD") and not CFG.get("hoomd_py"):
            continue
        vals, note = [], ""
        try:
            if t == 0:
                fn()  # GPU: one run that is not timed, so the clocks are up
            for _ in range(REPS):
                v = fn()
                if isinstance(v, tuple):
                    v, note = v
                vals.append(v)
            rec = dict(machine=CFG["machine"], row=row, bench=bench, threads=t, us_per_step=round(min(vals), 2),
                       all=[round(v, 2) for v in vals])
            if note:
                rec["platform"] = note
        except Exception as e:  # keep going; the error is in the results
            rec = dict(machine=CFG["machine"], row=row, bench=bench, threads=t, error=str(e)[-400:])
        with open(CFG["out"], "a") as f:
            f.write(json.dumps(rec) + "\n")
        log(" ".join(f"{k}={v}" for k, v in rec.items() if k != "all"))


if __name__ == "__main__":
    if sys.argv[1] == "--openmm-child":
        openmm_child(sys.argv[2], sys.argv[3], json.loads(sys.argv[4]), int(sys.argv[5]))
    else:
        main()
