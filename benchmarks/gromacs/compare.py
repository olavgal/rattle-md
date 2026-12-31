#!/usr/bin/env python3
"""Time each step of Rattle and GROMACS on one computer, on the CPU and on the GPU, with the same start states and PME grids.

Usage: compare.py CONFIG gpu|cpu [SYSTEM ...] >> RESULTS
       compare.py table RESULTS ...

CONFIG is a JSON file. It gives the paths `md_gpu`, `md_sim`, `spv` (the shaders), `gmx` (for the CPU) and `gmx_gpu`. For each system in
`systems`, it gives these values:

- `lj`: `true` for a system without charges.
- `state`: the start state of Rattle. `options`: the options of `md_sim` and `md_gpu` for this system.
- `list_move`: the value of `--list-move` for the second column, and `gpu_move`: more options of `md_gpu` for this column.
- `gmx_gpu`: the folder with `run.tpr` for the GPU. `gmx_cpu`: a list of folders with `run.tpr` for the CPU.
- `gmx_update`: `cpu` for molecules with virtual sites, because GROMACS cannot move them on the GPU (default: `gpu`).
- `gpu_steps` and `cpu_steps`: the number of steps on the GPU, and with 8 threads.

The value is the shortest time of `REPS` runs (default: 3). GROMACS uses its fastest setup: with or without `GMX_CUDA_GRAPH=1` on the GPU, and on the CPU
the best number of ranks and the faster one of the folders in `gmx_cpu` (a fixed pair-list buffer, and the default buffer). Use an empty
computer: another program on one CPU makes the steps of the two engines much slower.
"""
import json, os, re, subprocess, sys

NAMES = {"lj4k": "LJ, 4,000 atoms", "lj32k": "LJ, 32,000 atoms", "lj108k": "LJ, 108,000 atoms", "hot4k": "Hot LJ, 4,000 atoms",
         "hot32k": "Hot LJ, 32,000 atoms", "b3k": "Water, 3,000 atoms", "b24k": "Water, 24,000 atoms", "b81k": "Water, 81,000 atoms",
         "cold": "Cold water, 3,000 atoms", "salt": "Salt water, 5,054 sites", "s3k": "Water slab, 3,000 atoms", "s24k": "Water slab, 24,000 atoms"}


def table(files):
    """Prints the tables in Markdown. For a measurement that is in the files more than once, the last one is the correct one."""
    rows = {}
    for f in files:
        for line in open(f):
            if line.startswith("FAIR {"):
                v = json.loads(line[5:])
                rows[v["mode"], v["system"], v.get("threads")] = v
    for mode, head in (("gpu", "System"), ("cpu", "System | Threads")):
        print(f"\n| {head} | Rattle | Rattle, `--list-move` | GROMACS | GROMACS / Rattle |\n|{'---|' * (1 + head.count('|'))}---:|---:|---:|---:|")
        for s, name in NAMES.items():
            for threads in sorted(k[2] or 0 for k in rows if k[:2] == (mode, s)):
                v = rows[mode, s, threads or None]
                times = v["rattle"], v["rattle_list_move"], v.get("gromacs") or v["gromacs_best"]
                text = [f"{x:,.0f}" if x >= 1000 else f"{x:.0f}" if x >= 100 else f"{x:.1f}" for x in times]
                fast = times.index(min(times))
                text[fast] = f"**{text[fast]}**"
                print("| " + " | ".join([name, *([str(threads)] if threads else []), *text, f"{times[2] / times[0]:.2f}"]) + " |")


if sys.argv[1] == "table":
    table(sys.argv[2:])
    raise SystemExit
CFG = json.load(open(sys.argv[1]))
MODE, ONLY = sys.argv[2], sys.argv[3:]
REPS = int(os.environ.get("REPS", 3))
THREADS = [int(t) for t in os.environ.get("THREADS", "8 24").split()]


def rattle(cmd, steps):
    r = subprocess.run([*cmd, "--steps", str(steps), "--print-every", str(steps), "--comm-every", "0"], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"{cmd}: {r.stderr[-500:]}")
    return 1e6 * float(re.search(r"wall_s=([0-9.]+)", r.stdout)[1]) / steps


def gromacs(gmx, folder, args, steps, graph="0"):
    cmd = [*args[0], gmx, "mdrun", "-s", "run.tpr", "-deffnm", "fair", "-noconfout", "-resethway", "-notunepme", "-nsteps", str(steps), *args[1]]
    env = {k: v for k, v in os.environ.items() if k != "GMX_CUDA_GRAPH"} | {"GMX_MAXBACKUP": "-1"} | ({"GMX_CUDA_GRAPH": "1"} if graph == "1" else {})
    r = subprocess.run(cmd, cwd=folder, capture_output=True, text=True, env=env)
    if r.returncode:
        return None
    log = open(os.path.join(folder, "fair.log")).read()
    return 1e6 * float(re.search(r"(?m)^\s+Time:\s+[0-9.]+\s+([0-9.]+)", log)[1]) / (steps / 2)


def best(f):
    v = [x for x in (f() for _ in range(REPS)) if x]
    return round(min(v), 1) if v else None


for name, s in CFG["systems"].items():
    if ONLY and name not in ONLY:
        continue
    move = ["--list-move", str(s["list_move"])]
    if MODE == "gpu":
        n = s["gpu_steps"]
        base = [CFG["md_gpu"], "--spv-dir", CFG["spv"], "--load-state", s["state"], "--equil", "0", *s["options"]]
        out = {"rattle": best(lambda: rattle(base, n)), "rattle_list_move": best(lambda: rattle([*base, *move, *s.get("gpu_move", [])], n))}
        args = [], ["-ntmpi", "1", "-ntomp", "1", "-pin", "off", "-nb", "gpu", "-update", s.get("gmx_update", "gpu"), *([] if s["lj"] else ["-pme", "gpu"])]
        times = {k: best(lambda: gromacs(CFG["gmx_gpu"], s["gmx_gpu"], args, 2 * n, k)) for k in "01"}
        k = min((k for k in times if times[k]), key=times.get)
        out.update(gromacs=times[k], gromacs_cuda_graph=k == "1")
        print("FAIR", json.dumps({"mode": "gpu", "system": name, **out}), flush=True)
        continue
    for t in THREADS:
        n = max(200, int(s["cpu_steps"] * t / 8))
        pin = ["taskset", "-c", f"0-{t - 1}"]
        base = [*pin, CFG["md_sim"], "--engine", "cluster-f32", "--threads", str(t), "--load-state", s["state"], "--equil", "0", *s["options"]]
        out = {"rattle": best(lambda: rattle(base, n)), "rattle_list_move": best(lambda: rattle([*base, *move], n))}
        ranks = [(t, -1), (t // 2, -1), (1, -1)] + ([] if s["lj"] else [(t, 0), (t, max(1, t // 4))])
        times = {}
        for k, folder in enumerate(s["gmx_cpu"]):
            for mpi, npme in ranks:
                args = pin, ["-ntmpi", str(mpi), "-ntomp", str(t // mpi), "-pin", "on", "-nb", "cpu", *([] if s["lj"] else ["-pme", "cpu"]), *(["-npme", str(npme)] if npme >= 0 else [])]
                v = best(lambda: gromacs(CFG["gmx"], folder, args, 2 * n))
                if v:
                    times[f"{mpi}x{t // mpi},{npme} input {k}"] = v
        out.update(gromacs_best=min(times.values()), ranks=min(times, key=times.get), gromacs_one_rank=min((v for k, v in times.items() if k.startswith("1x")), default=None))
        print("FAIR", json.dumps({"mode": "cpu", "threads": t, "system": name, **out}), flush=True)
