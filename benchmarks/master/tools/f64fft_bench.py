#!/usr/bin/env python3
"""Speed of cluster-f64 before and after the 4-lane f64 FFTs, and GROMACS double, on the same machine.

usage: f64fft_bench.py CONFIG.json

CONFIG keys: machine, md_sim_old, md_sim_new, gmx_d, states (directory with spce_1x.state ... spcfw_3x.state),
work, out (jsonl), cpus ({"1": "0", "4": "0,1,2,3"}).
Systems: SPC/E (2 fs) and SPC/Fw (0.5 fs), 1x, 2x and 3x box side (3000, 24000, 81000 atoms), PME grid 32, 64, 96,
cut-off 0.9 nm, alpha 3.47046/nm. MD loop time only, best of 3. The old and new rattle binaries run one after the other.
"""
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cmplib as C  # noqa: E402

ALPHA = 3.470459193712083
CFG = json.load(open(sys.argv[1]))
REPS = 3


def run(cmd, cpus, cwd=None, env=None):
    r = subprocess.run(["taskset", "-c", cpus, *cmd], capture_output=True, text=True, cwd=cwd, env=env, timeout=7200)
    if r.returncode:
        raise RuntimeError(f"{cmd[0]} exit {r.returncode}: " + (r.stdout + r.stderr)[-800:])
    return r.stdout + r.stderr


def state(sysname, m):
    return os.path.join(CFG["states"], f"{sysname}_{m}x.state")


def steps_for(m, threads):
    us = 3000.0 * m ** 3 / (1 if threads == 1 else 3)  # estimate of the f64 time per step, SPC/E 1x: 3 ms
    return max(20, int(3.0e6 / us) // 10 * 10)


def rattle(exe, sysname, m, threads, n):
    out = run([exe, "--comm-every", "0", "--water", sysname, "--cutoff", "0.9", "--pme-grid", str(32 * m),
               "--pme-alpha", repr(ALPHA), "--load-state", state(sysname, m), "--equil", "0", "--steps", str(n),
               "--print-every", str(n), "--engine", "cluster-f64", "--threads", str(threads)], CFG["cpus"][str(threads)])
    return 1e6 * float(re.search(r"wall_s=([0-9.eE+-]+)", out).group(1)) / n


def gromacs(sysname, m, threads, n):
    wd = os.path.join(CFG["work"], f"gmxd_{sysname}_{m}x_{n}")
    meta, pos, vel, _ = C.load_state(state(sysname, m))
    if not os.path.exists(os.path.join(wd, "run.tpr")):
        C.gmx_water_files(wd, meta, C.whole(pos, meta["L"]), vel, n, n, pme_grid=32 * m, nstlist=10, model=sysname)
        run([CFG["gmx_d"], "grompp", "-f", "run.mdp", "-c", "conf.g96", "-p", "topol.top", "-o", "run.tpr",
             "-maxwarn", "5"], CFG["cpus"]["1"], cwd=wd)
    run([CFG["gmx_d"], "mdrun", "-s", "run.tpr", "-deffnm", "speed", "-ntmpi", "1", "-ntomp", str(threads), "-nb", "cpu",
         "-pme", "cpu", "-pin", "off", "-noconfout", "-resethway"], CFG["cpus"][str(threads)], cwd=wd,
        env=dict(os.environ, OMP_NUM_THREADS=str(threads)))
    perf = float(re.search(r"Performance:\s+([0-9.]+)", open(os.path.join(wd, "speed.log")).read()).group(1))
    return meta["dt"] * 1e-3 * 86400.0 / perf * 1e6


def main():
    os.makedirs(CFG["work"], exist_ok=True)
    for sysname in ("spce", "spcfw"):
        for m in (1, 2, 3):
            for threads in (1, 4):
                n = steps_for(m, threads)
                t = {"rattle cluster-f64 old FFT": [], "rattle cluster-f64 4-lane FFT": [], "GROMACS double": []}
                for _ in range(REPS):
                    t["rattle cluster-f64 old FFT"].append(rattle(CFG["md_sim_old"], sysname, m, threads, n))
                    t["rattle cluster-f64 4-lane FFT"].append(rattle(CFG["md_sim_new"], sysname, m, threads, n))
                    t["GROMACS double"].append(gromacs(sysname, m, threads, n))
                for row, v in t.items():
                    rec = dict(machine=CFG["machine"], row=row, system=sysname, atoms=3000 * m ** 3, mult=m,
                               threads=threads, steps=n, us_per_step=round(min(v), 2), all=[round(x, 2) for x in v])
                    open(CFG["out"], "a").write(json.dumps(rec) + "\n")
                    print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
