#!/usr/bin/env python3
"""Measure where the time of a step goes in rattle and in GROMACS. Usage: `run.py CONFIG.json OUT.json`.

CONFIG is that of `../master/tools/stress/slab.py`, with "timers": `md_sim` with the marks of `timers.py`. The systems are SPC/E with
3000 and 24000 atoms: cubes of the liquid (b3k, b24k) and slabs (s3k, s24k).

- CPU: the marks of thread 0 in `cluster-f32`, and the table "R E A L  C Y C L E" of GROMACS, with 1, 4 and 8 threads.
- GPU: `md_gpu --profile-split`, and the kernel times of GROMACS with `GMX_ENABLE_GPU_TIMING`.
"""

import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "master", "tools", "stress"))
import slab as S  # noqa: E402

SYSTEMS = ("b3k", "s3k", "b24k", "s24k")


def timers(name, cpus, threads):
    """Give the parts of the step of rattle in microseconds, from the fastest of 3 runs."""
    best = None
    program, S.CFG["md_sim"] = S.CFG["md_sim"], S.CFG["timers"]
    for _ in range(3):
        n = S.steps("rattle", name)
        grid = ",".join(map(str, S.GRID[name]))
        out = S.run([S.CFG["md_sim"], "--load-state", os.path.join(S.CFG["states"], name + ".state"), "--water", "spce", "--cutoff", "0.9", "--pme-alpha", repr(S.ALPHA),
                     "--pme-grid", grid, "--comm-every", "0", "--equil", "0", "--steps", str(n), "--print-every", str(n), "--engine", "cluster-f32", "--threads", str(threads)], cpus)
        parts = {k: float(v) for k, v in re.findall(r"(\w+)=([0-9.]+)", re.search(r"TIMERS \d+ (.*)", out)[1])}
        if best is None or sum(parts.values()) < sum(best.values()):
            best = parts
    S.CFG["md_sim"] = program
    return best


def cycles(log, steps):
    """Give the rows of the GROMACS table in microseconds for each step. Its counters start at half the steps."""
    text = log[log.index("R E A L   C Y C L E"):]
    rows = re.findall(r"(?m)^ ([A-Z][\w /.+-]*?) {2,}\d+ +\d+ +\d+ +([0-9.]+) +[0-9.]+ +[0-9.]+$", text)
    rest = re.search(r"(?m)^ Rest +([0-9.]+)", text)
    return {**{k: round(1e6 * float(v) / (steps / 2), 1) for k, v in rows}, "Rest": round(1e6 * float(rest[1]) / (steps / 2), 1)}


def gromacs(name, cpus, threads, own):
    """Give the parts of the CPU step of GROMACS, and the calculated pairs in units of 10^6."""
    us, note = min(S.gromacs(name, S.CFG["gmx"], cpus, threads, "cpu", own) for _ in range(3))
    n = S.steps("gromacs", name)
    with open(os.path.join(S.CFG["work"], f"{os.path.basename(S.CFG['gmx'])}_{name}_cpu_{own}_{n}", "speed.log"), encoding="utf-8") as fh:
        log = fh.read()
    pairs = sum(float(x) for x in re.findall(r"(?m)^ NxN Ewald[^\]]*\] +([0-9.]+)", log))
    return {"us": round(us, 1), "note": note, "parts": cycles(log, n), "pairs_per_step": round(1e6 * pairs / (n / 2 + 1))}


def gromacs_gpu(name):
    """Give the kernel times of GROMACS on the GPU. The timers need events, thus the step is slower with them."""
    os.environ["GMX_ENABLE_GPU_TIMING"] = "1"
    n = S.steps("gromacs-gpu", name)
    try:
        us, note = S.gromacs(name, S.CFG["gmx_gpu"], S.CFG["cpus"]["1"], 1, "vv", True)
    except RuntimeError as e:
        # The timers of GROMACS 2026.3 can stop with "GPU timing update failure".
        return {"error": str(e)[-300:]}
    finally:
        del os.environ["GMX_ENABLE_GPU_TIMING"]
    with open(os.path.join(S.CFG["work"], f"{os.path.basename(S.CFG['gmx_gpu'])}_{name}_vv_True_{n}", "speed.log"), encoding="utf-8") as fh:
        log = fh.read()
    i = log.find("GPU timings")
    return {"us": round(us, 1), "note": note, "table": log[i:i + 2500].splitlines() if i >= 0 else []}


def main():
    """Measure all systems, and write the results after each one."""
    with open(sys.argv[1], encoding="utf-8") as fh:
        S.CFG.update(json.load(fh))
    os.makedirs(S.CFG["work"], exist_ok=True)
    out = {}
    for name in SYSTEMS:
        out[name] = {"rattle": {}, "gromacs": {}, "gromacs, default buffer": {}}
        for threads, cpus in S.CFG["cpus"].items():
            out[name]["rattle"][threads] = timers(name, cpus, int(threads))
            out[name]["gromacs"][threads] = gromacs(name, cpus, int(threads), False)
            out[name]["gromacs, default buffer"][threads] = gromacs(name, cpus, int(threads), True)
        us, note = min(S.rattle(name, True, S.CFG["cpus"]["1"], "--profile-split") for _ in range(3))
        out[name]["rattle GPU"] = {"us": round(us, 1), "parts": {k.strip(): float(v) for k, v in re.findall(r"(?m)^# (.+?)  +([0-9.]+) +[0-9.]+% ", note)}}
        out[name]["gromacs GPU"] = gromacs_gpu(name)
        with open(sys.argv[2], "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1)
        print(name, "done", flush=True)


if __name__ == "__main__":
    main()
