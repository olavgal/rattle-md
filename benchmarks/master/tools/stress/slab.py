#!/usr/bin/env python3
"""Speed of all engines for two liquid-vapor slabs of SPC/E water in a box of 1 x 1 x 3, and for the liquid without a surface.

usage: slab.py CONFIG.json [quick]

CONFIG has the programs of the machine: "md_sim", "md_gpu", "spv", "gmx" and "gmx_d" (CPU), "gmx_gpu" (CUDA), "omm_py" (Python with
OpenMM CUDA), "cpus" (the CPU set for each number of threads), "states" (folder of s3k.state and s24k.state), "work" and "out".
With "systems": ["b3k", "b24k"], it measures cubes of the liquid (b3k.state and b24k.state) with the same number of atoms.
The protocol is that of speed_bench.py and gpu_bench.py: the MD loop only, best of 3, NVE, 2 fs, a cut-off of 0.9 nm, PME of order 4 with
alpha = 3.4705 nm^-1 and the same grid in all engines. A second start continues with the rows that have no result.
"""
import json
import os
import re
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import cmplib as C  # noqa: E402

ALPHA = 3.470459193712083
GRID = {"s3k": (32, 32, 96), "s24k": (64, 64, 192), "b3k": (32, 32, 32), "b24k": (64, 64, 64)}
# Steps of one timed run for each number of atoms.
STEPS = {"rattle": 2000, "gromacs": 2000, "openmm-cpu": 500, "rattle-gpu": 20000, "gromacs-gpu": 20000, "openmm-gpu": 10000}
CFG = {}


def load(name):
    """Give the state with all three sides of the box and with whole molecules."""
    path = os.path.join(CFG["states"], name + ".state")
    with open(path, encoding="utf-8") as fh:
        head = [float(x) for x in fh.readline().split()]
        rows = np.loadtxt(fh)
    # The state of a cube has one side in its first line, and that of a slab has three.
    box = np.array(head[1:4] if name.startswith("s") else [head[1]] * 3)
    pos = rows[:, :3].copy()
    for k in (1, 2):
        d = pos[k::3] - pos[0::3]
        pos[k::3] = pos[0::3] + d - box * np.round(d / box)
    return {"N": len(pos), "L": box[0], "rc": 0.9, "dt": 0.002, "box": box}, pos, rows[:, 3:6]


def steps(kind, name):
    # rattle calculates the energy at the last step. This time must be a small part of the total time, also for 24000 atoms.
    n = STEPS[kind] // (1 if name.endswith("3k") or kind == "rattle" else 8)
    return max(50, n // 20) if CFG.get("quick") else n


def run(cmd, cpus, cwd=None, env=None):
    r = subprocess.run(["taskset", "-c", cpus, *cmd], capture_output=True, text=True, cwd=cwd, env=dict(os.environ, **(env or {})), check=False)
    if r.returncode:
        raise RuntimeError(f"{cmd[0]} exit {r.returncode}: " + (r.stdout + r.stderr)[-600:])
    return r.stdout + "\n" + r.stderr


def rattle(name, gpu, cpus, *extra):
    n = steps("rattle-gpu" if gpu else "rattle", name)
    program = [CFG["md_gpu"], "--spv-dir", CFG["spv"]] if gpu else [CFG["md_sim"]]
    out = run([*program, "--load-state", os.path.join(CFG["states"], name + ".state"), "--water", "spce", "--cutoff", "0.9", "--pme-alpha", repr(ALPHA),
               "--pme-grid", ",".join(map(str, GRID[name])), "--comm-every", "0", "--equil", "0", "--steps", str(n), "--print-every", str(n), *extra], cpus)
    lines = [x for x in out.splitlines() if x.startswith("#") or "ist" in x]
    return 1e6 * float(re.search(r"wall_s=([0-9.eE+-]+)", out).group(1)) / n, "\n".join(lines)


def gromacs(name, program, cpus, threads, mode, own):
    """`mode`: cpu, vv (md-vv with the forces on the GPU) or lf (md with all on the GPU). `own`: the buffer of GROMACS for a tolerance of 0.005."""
    gpu = mode != "cpu"
    n = steps("gromacs-gpu" if gpu else "gromacs", name)
    wd = os.path.join(CFG["work"], f"{os.path.basename(program)}_{name}_{mode}_{own}_{n}")
    if not os.path.exists(os.path.join(wd, "run.tpr")):
        meta, pos, vel = load(name)
        C.gmx_water_files(wd, meta, pos, vel, n, n, nstlist=100 if gpu and own else 10)
        path = os.path.join(wd, "conf.g96")
        text = open(path, encoding="utf-8").read()
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text[:text.index("BOX\n")] + "BOX\n" + "".join(f"{x:15.11f}" for x in meta["box"]) + "\nEND\n")
        path = os.path.join(wd, "run.mdp")
        text = open(path, encoding="utf-8").read()
        for axis, k in zip("xyz", GRID[name]):
            text = re.sub(rf"(?m)^fourier-n{axis} .*", f"fourier-n{axis} = {k}", text)
        if mode == "lf":
            text = re.sub(r"(?m)^integrator .*", "integrator = md", text)
        if own:
            text = re.sub(r"(?m)^verlet-buffer-tolerance .*", "verlet-buffer-tolerance = 0.005", text)
            text = re.sub(r"(?m)^rlist .*\n", "", text)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
        run([program, "grompp", "-f", "run.mdp", "-c", "conf.g96", "-p", "topol.top", "-o", "run.tpr", "-maxwarn", "5"], cpus, cwd=wd)
    cmd = [program, "mdrun", "-s", "run.tpr", "-deffnm", "speed", "-ntmpi", "1", "-ntomp", str(threads), "-pin", "off", "-noconfout", "-notunepme",
           "-resethway", "-nb", "gpu" if gpu else "cpu", "-pme", "gpu" if gpu else "cpu"]
    env = {"OMP_NUM_THREADS": str(threads), "GMX_MAXBACKUP": "-1"}
    if mode == "lf":
        cmd += ["-update", "gpu"]
        env["GMX_CUDA_GRAPH"] = "1"
    run(cmd, cpus, cwd=wd, env=env)
    with open(os.path.join(wd, "speed.log"), encoding="utf-8") as fh:
        log = fh.read()
    note = f"nstlist {(re.findall(r'(?m)^ *nstlist *= *([0-9]+)', log) or ['?'])[0]}, rlist {(re.findall(r'rlist ([0-9.]+) nm', log) or ['?'])[-1]} nm"
    return 0.002e-3 * 86400.0 / float(re.search(r"Performance:\s+([0-9.]+)", log).group(1)) * 1e6, note


def openmm(name, platform, props, cpus):
    n = steps("openmm-cpu" if platform == "CPU" else "openmm-gpu", name)
    python = sys.executable if platform == "CPU" else CFG["omm_py"]
    out = run([python, os.path.abspath(__file__), "--openmm", CFG["states"], name, platform, json.dumps(props), str(n)], cpus)
    return float(re.search(r"OPENMM_US=([0-9.eE+-]+)", out).group(1)), ""


def openmm_child(states, name, platform, props, n):
    import openmm as mm
    CFG["states"] = states
    meta, pos, vel = load(name)
    system, force = C.omm_water_system(meta, "pme", alpha=ALPHA, grid=32, rigid=True)
    x, y, z = (float(v) for v in meta["box"])
    system.setDefaultPeriodicBoxVectors(mm.Vec3(x, 0, 0), mm.Vec3(0, y, 0), mm.Vec3(0, 0, z))
    force.setPMEParameters(ALPHA, *GRID[name])
    integrator = mm.VerletIntegrator(meta["dt"])
    context = mm.Context(system, integrator, mm.Platform.getPlatformByName(platform), json.loads(props))
    context.setPositions(pos)
    context.setVelocities(vel)
    integrator.step(max(5, n // 20))
    context.getState(getEnergy=True)
    t = time.perf_counter()
    integrator.step(n)
    context.getState(getEnergy=True)
    print(f"OPENMM_US={1e6 * (time.perf_counter() - t) / n:.4f}")


def jobs(name):
    """Give (row, threads, function). For the GPU rows, `threads` is 0, with one thread of the host."""
    one = CFG["cpus"]["1"]
    for row, extra in (("rattle GPU", ()), ("rattle GPU, profile", ("--profile-split",))):
        yield row, 0, lambda e=extra: rattle(name, True, one, *e)
    for mode in ("lf", "vv"):
        for own in (True, False):
            yield f"GROMACS GPU {mode}" + (", own buffer" if own else ""), 0, lambda m=mode, o=own: gromacs(name, CFG["gmx_gpu"], one, 1, m, o)
    for precision in ("single", "mixed"):
        yield f"OpenMM GPU {precision}", 0, lambda p=precision: openmm(name, "CUDA", {"Precision": p}, one)
    for t, cpus in ((int(k), v) for k, v in CFG["cpus"].items()):
        engines = [("rattle cluster-f32", ("cluster-f32",)), ("rattle cluster-f32 mixed", ("cluster-f32", "--precision", "mixed")),
                   ("rattle cluster-f64", ("cluster-f64",))]
        for row, e in engines:
            for d in ("yes", "no") if t > 1 else ("",):
                more = ("--deterministic", d) if d else ()
                yield row + (f", deterministic {d}" if d else ""), t, lambda e=e, m=more, t=t, c=cpus: rattle(
                    name, False, c, "--engine", *e, "--threads", str(t), *m)
        yield "GROMACS mixed", t, lambda t=t, c=cpus: gromacs(name, CFG["gmx"], c, t, "cpu", False)
        yield "GROMACS mixed, own buffer", t, lambda t=t, c=cpus: gromacs(name, CFG["gmx"], c, t, "cpu", True)
        yield "GROMACS double", t, lambda t=t, c=cpus: gromacs(name, CFG["gmx_d"], c, t, "cpu", False)
        yield "OpenMM CPU", t, lambda t=t, c=cpus: openmm(name, "CPU", {"Threads": str(t)}, c)


def main():
    with open(sys.argv[1], encoding="utf-8") as fh:
        CFG.update(json.load(fh))
    if "quick" in sys.argv:
        CFG.update(quick=True, out=CFG["out"] + ".quick")
    os.makedirs(CFG["work"], exist_ok=True)
    done = set()
    if os.path.exists(CFG["out"]):
        with open(CFG["out"], encoding="utf-8") as fh:
            done = {(r["system"], r["row"], r["threads"]) for r in map(json.loads, fh) if "us_per_step" in r}
    for name in CFG.get("systems", ["s3k", "s24k"]):
        for row, threads, function in jobs(name):
            if (name, row, threads) in done:
                continue
            record = {"system": name, "row": row, "threads": threads}
            try:
                if not threads:
                    function()  # One run without a time, for the clock of the GPU.
                runs = [function() for _ in range(1 if CFG.get("quick") else 3)]
                record.update(us_per_step=round(min(r[0] for r in runs), 2), all=[round(r[0], 2) for r in runs], note=runs[-1][1])
            except (RuntimeError, AttributeError) as e:
                record["error"] = str(e)[-600:]
            with open(CFG["out"], "a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")
            print(time.strftime("%T"), name, row, threads, record.get("us_per_step", record.get("error")), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--openmm":
        openmm_child(*sys.argv[2:6], int(sys.argv[6]))
    else:
        main()
