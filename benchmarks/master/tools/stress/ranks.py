"""GROMACS on the CPU with one rank and with the best number of ranks. Usage: ranks.py GPU_BENCH_WORK SLAB_WORK GMX GMX_D, with the work folders of `gpu_bench.py` and `slab.py`."""
import json, os, re, subprocess, sys
M, E = sys.argv[1:3]
G, D = sys.argv[3:5]
J = [(f"{b}{s} {k}", G, f"{M}gmx_vv_{k}_{b}_{s}x_{n}") for b, s, n in (("lj", 1, 10000), ("lj", 2, 3000), ("lj", 3, 1500), ("spce", 1, 4000), ("spce", 2, 1500), ("spce", 3, 600), ("spcfw", 1, 4000)) for k in ("fixed", "auto")]
J += [(f"slab {s} {'auto' if o == 'True' else 'fixed'}", G, f"{E}gmx_{s}_cpu_{o}_{n}") for s, n in (("s3k", 2000), ("s24k", 250)) for o in ("False", "True")]
J += [(f"double {s}", D, f"{E}gmx_d_{s}_cpu_False_{n}") for s, n in (("b3k", 2000), ("b24k", 250), ("s3k", 2000), ("s24k", 250))]
def one(prog, wd, t, mpi, npme):
    cmd = ["taskset", "-c", f"0-{t - 1}", prog, "mdrun", "-s", "run.tpr", "-deffnm", "fair", "-ntmpi", str(mpi), "-ntomp", str(t // mpi), "-pin", "on", "-noconfout", "-resethway", "-nb", "cpu", "-notunepme"]
    if not os.path.basename(wd).startswith("gmx_vv") or "_lj_" not in wd: cmd += ["-pme", "cpu"]
    if npme >= 0: cmd += ["-npme", str(npme)]
    r = subprocess.run(cmd, cwd=wd, capture_output=True, text=True, env=dict(os.environ, GMX_MAXBACKUP="-1"))
    if r.returncode: return None
    log = open(os.path.join(wd, "fair.log")).read()
    m = re.search(r"(?m)^\s+Time:\s+([0-9.]+)\s+([0-9.]+)", log); n = int(re.search(r"(?m)^ *nsteps *= *([0-9]+)", log)[1])
    return 1e6 * float(m[2]) / (n / 2)
for name, prog, wd in J:
    lj = " lj" in " " + name or name.startswith("lj")
    for t in (4, 8, 24):
        opts = [(1, -1), (t // 2, -1), (t, -1)] + ([] if lj else [(t, 0), (t, max(1, t // 4))])
        out = {}
        for mpi, npme in opts:
            v = [x for x in (one(prog, wd, t, mpi, npme) for _ in range(2)) if x]
            if v: out[f"{mpi}x{t // mpi},{npme}"] = round(min(v), 1)
        if out: print("FAIR", json.dumps({"system": name, "threads": t, "one_rank": out.get(f"1x{t},-1"), "best": min(out.values()), "options": min(out, key=out.get), "all": out}), flush=True)
        else: print("FAIR", name, t, "error", flush=True)
