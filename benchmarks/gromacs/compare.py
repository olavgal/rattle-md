#!/usr/bin/env python3
"""Time each step of Rattle and GROMACS on one computer, on the CPU and on the GPU, with the same start states, cutoffs and PME grids.

Usage: compare.py CONFIG gpu|cpu [SYSTEM ...] >> RESULTS
       compare.py table RESULTS ...

CONFIG is a JSON file. It gives the paths `md_gpu` (Vulkan), `md_cuda`, `md_sim`, `spv` (the shaders), `gmx` (for the CPU), `gmx_gpu`, and `work` (a folder
for the inputs of GROMACS). For each system in `systems`, it gives these values:

- `lj`: `true` for a system without charges.
- `state`: the start state of Rattle. `options`: the options of `md_sim` and `md_gpu` for this system.
- `list_move`: the value of `--list-move` for the second column, and `gpu_move`: more options of `md_gpu` for this column.
- `mdp`, `conf` and `top`: the input files of GROMACS. This script changes the integrator, the interval of the pair list and its buffer.
- `rlist`: the radius of the pair list with a fixed buffer.
- `gmx_update`: `cpu` for molecules with virtual sites, because GROMACS cannot move them on the GPU (default: `gpu`).
- `gpu_steps` and `cpu_steps`: the number of steps on the GPU, and with 8 threads.
- `spec`: an input of the program `rattle`, with its start state, for a system that `md_sim` does not have. CONFIG then has the path `rattle`, and
  `state` and `options` are not necessary. `molecules.py` makes the inputs of the two programs.

CONFIG can also have `cpus`, the CPUs for each number of threads, and `pin`, the options of GROMACS for the same CPUs. Without them, the
threads are on the first CPUs. Use them if two CPUs are one core.

GROMACS has many options with an effect on its speed. The script first tries them with one run each, and then measures the fastest ones
again. The value is the shortest time of `REPS` runs (default: 3). With `TRIALS=RESULTS`, the script uses the first runs in the file RESULTS
and measures only the fastest options. Use it only for the same version of GROMACS on the same computer.

- GPU: 1, 4, 8 or 24 threads for the search of the pairs, a new list each 20, 40, 100 or 200 steps, with or without `GMX_CUDA_GRAPH=1`.
- CPU: a new list each 10, 20, 40 or 80 steps with the default buffer, or each 10 steps with a fixed buffer. One rank for each core, or
  fewer ranks with threads, with and without ranks for PME only. The integrator is `md` (leap-frog). `md-vv` is slower, and the results
  also contain its time.

Use an empty computer: another program on one CPU makes the steps of the two engines much slower.
"""
import json, os, re, subprocess, sys

NAMES = {"lj4k": "LJ, 4,000 atoms", "lj32k": "LJ, 32,000 atoms", "lj108k": "LJ, 108,000 atoms", "hot4k": "Hot LJ, 4,000 atoms",
         "hot32k": "Hot LJ, 32,000 atoms", "b3k": "Water, 3,000 atoms", "b24k": "Water, 24,000 atoms", "b81k": "Water, 81,000 atoms",
         "ethanol": "Ethanol, 9,000 atoms", "cold": "Cold water, 3,000 atoms", "salt": "Salt water, 5,054 sites", "s3k": "Water slab, 3,000 atoms", "s24k": "Water slab, 24,000 atoms"}


def table(files):
    """Prints the tables in Markdown. For a measurement that is in the files more than once, the last one is the correct one."""
    rows = {}
    for f in files:
        for line in open(f):
            if line.startswith("FAIR {"):
                v = json.loads(line[5:])
                rows[v["mode"], v["system"], v.get("threads")] = v
    show = lambda x: f"{x:,.0f}" if x >= 1000 else f"{x:.0f}" if x >= 100 else f"{x:.1f}"
    print("\n| System | Rattle CUDA | Rattle Vulkan | CUDA, `--list-move` | Vulkan, `--list-move` | GROMACS, best number of threads | GROMACS, 1 thread | GROMACS / CUDA | GROMACS / Vulkan | Options of GROMACS |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for s, name in NAMES.items():
        v = rows.get(("gpu", s, None))
        if v:
            print(f"| {name} | " + " | ".join(show(v[k]) for k in ("rattle_cuda", "rattle", "rattle_cuda_list_move", "rattle_list_move", "gromacs", "gromacs_one_thread")) + f" | {v['gromacs'] / v['rattle_cuda']:.2f} | {v['gromacs'] / v['rattle']:.2f} | {re.sub('^1 threads', '1 thread', v['options'])} |")
    print("\n| System | Threads | Rattle | Rattle, `--list-move` | GROMACS `md` | GROMACS `md-vv` | GROMACS / Rattle | Options of GROMACS |\n|---|---:|---:|---:|---:|---:|---:|---|")
    for s, name in NAMES.items():
        for threads in sorted(k[2] for k in rows if k[:2] == ("cpu", s)):
            v = rows["cpu", s, threads]
            print(f"| {name} | {threads} | " + " | ".join(show(v[k]) for k in ("rattle", "rattle_list_move", "gromacs", "gromacs_vv")) + f" | {min(v['gromacs'], v['gromacs_vv'] or 1e9) / v['rattle']:.2f} | {re.sub(', 1 ranks$', ', 1 rank', v['options'])} |")


if sys.argv[1] == "table":
    table(sys.argv[2:])
    raise SystemExit
CFG = json.load(open(sys.argv[1]))
MODE, ONLY = sys.argv[2], sys.argv[3:]
REPS = int(os.environ.get("REPS", 3))
THREADS = [int(t) for t in os.environ.get("THREADS", "8 24").split()]
KNOWN = {}
if os.environ.get("TRIALS"):
    for row in map(json.loads, (x[5:] for x in open(os.environ["TRIALS"]) if x.startswith("FAIR {"))):
        KNOWN[row["mode"], row["system"], row.get("threads")] = row["trials"]


def rattle(cmd, steps):
    r = subprocess.run([*cmd, "--steps", str(steps), "--print-every", str(steps), "--comm-every", "0"], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"{cmd}: {r.stderr[-500:]}")
    return 1e6 * float(re.search(r"wall_s=([0-9.]+)", r.stdout)[1]) / steps


def cpus(t):
    """The CPUs for `t` threads."""
    return CFG.get("cpus", {}).get(str(t), f"0-{t - 1}")


def rattle_input(s, t, steps, list_move=1.0):
    """The time of `rattle` for one step, with the engine `cpu-f32`."""
    spec = json.load(open(s["spec"]))
    spec["engine"] = {"backend": "cpu-f32", "threads": t, "self_check": False, "list_move": list_move}
    spec["integrator"].update(steps=steps, equil_steps=0)
    spec["output"] = {"print_every": steps}
    path = os.path.join(os.path.dirname(s["spec"]), "compare.json")
    with open(path, "w") as fh:
        json.dump(spec, fh)
    r = subprocess.run(["taskset", "-c", cpus(t), CFG["rattle"], "run", path, "--json"], capture_output=True, text=True, cwd=os.path.dirname(path))
    out = json.loads(r.stdout or "{}")
    if not out.get("ok"):
        raise SystemExit(f"{path}: {out.get('diagnostics', r.stderr[-500:])}")
    return 1e6 * out["wall_s"] / steps


def inputs(name, s, integrator, nstlist, fixed):
    """The folder with `run.tpr` for these options. With `fixed`, the list has the radius `rlist`. If not, GROMACS calculates it."""
    folder = os.path.join(CFG["work"], name, f"{integrator}_{nstlist}{'_fixed' if fixed else ''}")
    if not os.path.exists(os.path.join(folder, "run.tpr")):
        os.makedirs(folder, exist_ok=True)
        new = {"integrator": integrator, "nstlist": nstlist, "nsteps": 10**6, "nstlog": 10**6, "nstenergy": 10**6, "nstcalcenergy": 10**6, "verlet-buffer-tolerance": -1 if fixed else 0.005}
        if fixed:
            new["rlist"] = s["rlist"]
        lines = [x for x in open(s["mdp"]) if x.split("=")[0].strip() not in (*new, "rlist")]
        with open(os.path.join(folder, "run.mdp"), "w") as fh:
            fh.write("".join(lines) + "\n" + "".join(f"{k} = {v}\n" for k, v in new.items()))
        cmd = [CFG["gmx_gpu"], "grompp", "-f", "run.mdp", "-c", s["conf"], "-p", s["top"], "-o", "run.tpr", "-maxwarn", "5"]
        r = subprocess.run(cmd, cwd=folder, capture_output=True, text=True, env=dict(os.environ, GMX_MAXBACKUP="-1"))
        if r.returncode:
            print(f"grompp {folder}: {r.stderr[-300:]}", file=sys.stderr)
    return folder


def gromacs(gmx, folder, threads, args, steps, graph=False):
    env = {k: v for k, v in os.environ.items() if k != "GMX_CUDA_GRAPH"} | {"GMX_MAXBACKUP": "-1"} | ({"GMX_CUDA_GRAPH": "1"} if graph else {})
    cmd = ["taskset", "-c", cpus(threads), gmx, "mdrun", "-s", "run.tpr", "-deffnm", "fair", "-noconfout", "-resethway", "-notunepme", "-pin", "on", *CFG.get("pin", []), "-nsteps", str(steps), *args]
    r = subprocess.run(cmd, cwd=folder, capture_output=True, text=True, env=env)
    if r.returncode:
        return None
    log = open(os.path.join(folder, "fair.log")).read()
    return 1e6 * float(re.search(r"(?m)^\s+Time:\s+[0-9.]+\s+([0-9.]+)", log)[1]) / (steps / 2)


def best(f, n=REPS):
    v = [x for x in (f() for _ in range(n)) if x]
    return round(min(v), 1) if v else None


def fastest(trials, n):
    """The `n` options with the shortest times."""
    return sorted((k for k in trials if trials[k]), key=trials.get)[:n]


def gpu(name, s):
    n = s["gpu_steps"]
    out = {}
    for key, cmd in (("rattle", [CFG["md_gpu"], "--spv-dir", CFG["spv"]]), ("rattle_cuda", [CFG["md_cuda"]])):
        base = [*cmd, "--load-state", s["state"], "--equil", "0", *s["options"]]
        out[key] = best(lambda: rattle(base, n))
        out[key + "_list_move"] = best(lambda: rattle([*base, "--list-move", str(s["list_move"]), *s.get("gpu_move", [])], n))
    update = s.get("gmx_update", "gpu")

    def run(o, reps):
        nstlist, t, graph = o
        args = ["-ntmpi", "1", "-ntomp", str(t), "-nb", "gpu", "-update", update, *([] if s["lj"] else ["-pme", "gpu"])]
        return best(lambda: gromacs(CFG["gmx_gpu"], inputs(name, s, "md", nstlist, False), t, args, max(2 * n, 4000), graph), reps)

    graph = update == "gpu"
    text = lambda o: f"{o[1]} threads, `nstlist` {o[0]}" + (", CUDA graph" if o[2] else "")
    known = KNOWN.get(("gpu", name, None))
    trials = {o: known[text(o)] if known else run(o, 1) for o in ((k, t, graph) for k in (20, 40, 100, 200) for t in (1, 4, 8, 24))}
    first = fastest(trials, 3)
    single = fastest({o: v for o, v in trials.items() if o[1] == 1}, 2)
    final = {o: run(o, REPS) for o in dict.fromkeys([*first, *single, *([(*first[0][:2], False), (*single[0][:2], False)] if graph else [])])}
    top, one = fastest(final, 1)[0], fastest({o: v for o, v in final.items() if o[1] == 1}, 1)[0]
    out.update(gromacs=final[top], options=text(top), gromacs_one_thread=final[one], options_one_thread=text(one).replace("1 threads", "1 thread"))
    out["trials"] = {text(o): v for o, v in trials.items()}
    print("FAIR", json.dumps({"mode": "gpu", "system": name, **out}), flush=True)


def cpu(name, s, t):
    n = max(200, int(s["cpu_steps"] * t / 8))
    if "spec" in s:
        out = {"rattle": best(lambda: rattle_input(s, t, n)), "rattle_list_move": best(lambda: rattle_input(s, t, n, s["list_move"]))}
    else:
        base = ["taskset", "-c", cpus(t), CFG["md_sim"], "--engine", "cluster-f32", "--threads", str(t), "--load-state", s["state"], "--equil", "0", *s["options"]]
        out = {"rattle": best(lambda: rattle(base, n)), "rattle_list_move": best(lambda: rattle([*base, "--list-move", str(s["list_move"])], n))}

    def run(o, reps, integrator="md"):
        (nstlist, fixed), (mpi, npme) = o
        args = ["-ntmpi", str(mpi), "-ntomp", str(t // mpi), "-nb", "cpu", *([] if s["lj"] else ["-pme", "cpu"]), *(["-npme", str(npme)] if npme >= 0 else [])]
        return best(lambda: gromacs(CFG["gmx"], inputs(name, s, integrator, nstlist, fixed), t, args, 2 * n), reps)

    text = lambda o: f"`nstlist` {o[0][0]}{' with a fixed buffer' if o[0][1] else ''}, {o[1][0]} ranks" + (f" with {o[1][1]} for PME" if o[1][1] > 0 else " without PME ranks" if o[1][1] == 0 else "")
    known = KNOWN.get(("cpu", name, t))
    first = lambda o: known.get(text(o)) if known else run(o, 1)
    trials = {(k, (t, -1)): first((k, (t, -1))) for k in ((10, False), (20, False), (40, False), (80, False), (10, True))}
    lists = [o[0] for o in fastest(trials, 2)] or [(10, False)]
    ranks = [(r, -1) for r in (t // 2, 1) if 0 < r < t] + ([] if s["lj"] or t == 1 else [(t, 0), (t, max(1, t // 4)), (t, max(1, t // 3))])
    trials.update({(k, r): first((k, r)) for k in lists for r in ranks})
    final = {o: run(o, REPS) for o in fastest(trials, 3)}
    top = fastest(final, 1)[0]
    out.update(gromacs=final[top], options=text(top), gromacs_vv=run(top, REPS, "md-vv"), gromacs_one_rank=min((v for o, v in trials.items() if v and o[1][0] == 1), default=None))
    out["trials"] = {text(o): v for o, v in trials.items()}
    print("FAIR", json.dumps({"mode": "cpu", "threads": t, "system": name, **out}), flush=True)


for name, s in CFG["systems"].items():
    if not ONLY or name in ONLY:
        if MODE == "gpu":
            gpu(name, s)
        else:
            for t in THREADS:
                cpu(name, s, t)
