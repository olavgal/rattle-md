#!/usr/bin/env python3
"""GPU benchmark and NVE check: rattle Vulkan (`md_gpu`) vs `gamdpy` CUDA on LJ/cut and LJ/spline.

Tests 4,000, 32,000, and 108,000 atoms at rho* = 0.7, T* = 2.0, dt = 0.005 (NVE) for both:
  - LJ/cut (rc = 2.5, potential shift)
  - LJ/spline (Hafskjold et al. 2019, rs = (26/7)^(1/6), rc = (67/48)*rs ~ 1.7371)

Both engines start from the exact same equilibrated state file. Reports alternating best/median us/step,
step-0 potential energy parity, NVE energy conservation (4,000 atoms), peak RSS, and peak GPU VRAM.

Usage:
  gamdpy_bench.py speed --md-sim PATH --md-gpu PATH --spv-dir PATH --gamdpy-py PATH --out JSONL [--reps 3] [--cpu 0]
"""

import argparse
import json
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cmplib as C  # noqa: E402

CASES = [
    ("lj_cut_4k", "lj-cut", 10, 10000),
    ("lj_cut_32k", "lj-cut", 20, 3000),
    ("lj_cut_108k", "lj-cut", 30, 1500),
    ("lj_spline_4k", "lj-spline", 10, 10000),
    ("lj_spline_32k", "lj-spline", 20, 3000),
    ("lj_spline_108k", "lj-spline", 30, 1500),
]


def run_measured(cmd, cpu="0"):
    full = ["taskset", "-c", cpu, *cmd]
    r_fd, w_fd = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(r_fd)
        os.dup2(w_fd, 1)
        os.dup2(w_fd, 2)
        os.execvpe(full[0], full, os.environ)
    os.close(w_fd)
    peak_gpu = {"mb": None}
    done = threading.Event()

    def watch():
        while not done.is_set():
            try:
                q = subprocess.run(
                    ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=5,
                ).stdout
                for line in q.splitlines():
                    parts = [x.strip() for x in line.split(",")]
                    if len(parts) == 2 and int(parts[0]) == pid:
                        peak_gpu["mb"] = max(peak_gpu["mb"] or 0.0, float(parts[1]))
            except Exception:
                return
            time.sleep(0.15)

    t = threading.Thread(target=watch, daemon=True)
    t.start()
    chunks = []
    with os.fdopen(r_fd) as f:
        for line in f:
            chunks.append(line)
    _, status, ru = os.wait4(pid, 0)
    done.set()
    t.join(timeout=1.0)
    out = "".join(chunks)
    if os.waitstatus_to_exitcode(status):
        raise RuntimeError(f"{cmd[0]} exit {status}:\n{out[-1200:]}")
    return out, ru.ru_maxrss / 1024.0, peak_gpu["mb"]


def gamdpy_child(state_path, potential, steps, warmup_steps):
    import gamdpy as gp
    import numba

    meta, pos, vel, _ = C.load_state(state_path)
    N, L = meta["N"], meta["L"]

    cfg = gp.Configuration(D=3, N=N)
    cfg.simbox = gp.Orthorhombic(3, [L, L, L])
    cfg["r"] = np.asarray(pos, dtype=np.float32) - 0.5 * L
    cfg["v"] = np.asarray(vel, dtype=np.float32)
    cfg["m"] = np.ones(N, dtype=np.float32)
    cfg.ptype = np.zeros(N, dtype=np.int32)
    cfg.copy_to_device()

    if potential == "lj-cut":
        pair_func = gp.apply_shifted_potential_cutoff(gp.LJ_12_6_sigma_epsilon)
        pair_pot = gp.PairPotential(pair_func, params=[1.0, 1.0, 2.5], max_num_nbs=1000)
    else:
        rs = (26.0 / 7.0) ** (1.0 / 6.0)
        rc = (67.0 / 48.0) * rs
        a_coef = -24192.0 / 3211.0 / (rs * rs)
        b_coef = -387072.0 / 61009.0 / (rs * rs * rs)

        def lj_spline_func(dist, params):
            zero = numba.float32(0.0)
            one = numba.float32(1.0)
            rs_p = params[0]
            rc_p = params[1]
            a_p = params[2]
            b_p = params[3]
            if dist >= rc_p:
                return zero, zero, zero
            if dist < rs_p:
                inv_r = one / dist
                inv_r2 = inv_r * inv_r
                inv_r6 = inv_r2 * inv_r2 * inv_r2
                u = numba.float32(4.0) * inv_r6 * (inv_r6 - one)
                s = numba.float32(24.0) * inv_r6 * (numba.float32(2.0) * inv_r6 - one) * inv_r2
                umm = numba.float32(24.0) * inv_r6 * (numba.float32(26.0) * inv_r6 - numba.float32(7.0)) * inv_r2
            else:
                d = dist - rc_p
                u = d * d * (a_p + b_p * d)
                du_dr = d * (numba.float32(2.0) * a_p + numba.float32(3.0) * b_p * d)
                s = -du_dr / dist
                umm = numba.float32(2.0) * a_p + numba.float32(6.0) * b_p * d
            return u, s, umm

        pair_pot = gp.PairPotential(
            lj_spline_func,
            params=[np.float32(rs), np.float32(rc), np.float32(a_coef), np.float32(b_coef), np.float32(rc)],
            max_num_nbs=256,
        )

    integrator = gp.integrators.NVE(dt=0.005)

    # Warm-up (JIT + GPU sync)
    sim_w = gp.Simulation(cfg, [pair_pot], integrator, [], num_timeblocks=1, steps_per_timeblock=warmup_steps, storage="memory")
    for _ in sim_w.run_timeblocks():
        pass
    numba.cuda.synchronize()

    # Reset coordinates/velocities to exact start state for timed run
    cfg["r"] = np.asarray(pos, dtype=np.float32) - 0.5 * L
    cfg["v"] = np.asarray(vel, dtype=np.float32)
    cfg.copy_to_device()
    numba.cuda.synchronize()

    sim0 = gp.Simulation(cfg, [pair_pot], gp.integrators.NVE(dt=0.0), [], num_timeblocks=1, steps_per_timeblock=1, storage="memory")
    for _ in sim0.run_timeblocks():
        pass
    numba.cuda.synchronize()
    cfg.copy_to_host()
    u_start = float(np.sum(cfg["U"]))

    sim = gp.Simulation(cfg, [pair_pot], integrator, [], num_timeblocks=1, steps_per_timeblock=steps, storage="memory")
    t0 = time.perf_counter()
    for _ in sim.run_timeblocks():
        pass
    numba.cuda.synchronize()
    dt_s = time.perf_counter() - t0
    cfg.copy_to_host()
    u_end = float(np.sum(cfg["U"]))
    k_end = float(np.sum(cfg["K"]))
    print(f"GAMDPY_US={1e6 * dt_s / steps:.4f} U0={u_start:.6f} U_END={u_end:.6f} K_END={k_end:.6f} VERSION={getattr(gp, '__version__', 'unknown')}")


def run_speed(args):
    gpu_name = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"], text=True
    ).strip()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="gamdpy_bench_") as work:
        for key, pot, cells, steps in CASES:
            st_path = os.path.join(work, f"{key}.state")
            pot_flag = ["--potential", pot]
            print(f"[{time.strftime('%T')}] Preparing state: {key} ({4 * cells**3} atoms, {pot})", flush=True)
            subprocess.run(
                [
                    args.md_sim, *pot_flag, "--cells", str(cells), "--density", "0.7", "--temp", "2.0",
                    "--dt", "0.005", "--equil", "200", "--steps", "0", "--engine", "cluster-f32",
                    "--threads", "4", "--dump-state", st_path,
                ],
                stdout=subprocess.DEVNULL, check=True,
            )

            engines = ["rattle-vulkan", "gamdpy-cuda"]

            def one_run(eng, nsteps):
                if eng == "rattle-vulkan":
                    cmd = [
                        args.md_gpu, "--comm-every", "0", "--spv-dir", args.spv_dir,
                        *pot_flag, "--load-state", st_path, "--equil", "0",
                        "--steps", str(nsteps), "--print-every", str(nsteps),
                    ]
                    out, rss, vram = run_measured(cmd, cpu=args.cpu)
                    us = 1e6 * float(re.search(r"wall_s=([0-9.eE+-]+)", out).group(1)) / nsteps
                    m_pe = re.search(r"^NVE\s+0\s+\S+\s+\S+\s+([0-9.eE+-]+)", out, re.M)
                    u0 = float(m_pe.group(1)) if m_pe else None
                    return us, rss, vram, u0
                cmd = [
                    args.gamdpy_py, os.path.abspath(__file__), "child",
                    st_path, pot, str(nsteps), str(max(200, nsteps // 10)),
                ]
                out, rss, vram = run_measured(cmd, cpu=args.cpu)
                us = float(re.search(r"GAMDPY_US=([0-9.eE+-]+)", out).group(1))
                m_u0 = re.search(r"U0=([0-9.eE+-]+)", out)
                u0 = float(m_u0.group(1)) if m_u0 else None
                return us, rss, vram, u0

            # Warm-up rattle-vulkan (gamdpy warms up inside child)
            one_run("rattle-vulkan", max(200, steps // 10))

            results = {eng: {"us": [], "rss": [], "vram": [], "u0": None} for eng in engines}
            for rep in range(args.reps):
                for eng in engines:
                    us, rss, vram, u0 = one_run(eng, steps)
                    results[eng]["us"].append(us)
                    results[eng]["rss"].append(rss)
                    if u0 is not None:
                        results[eng]["u0"] = u0
                    if vram is not None:
                        results[eng]["vram"].append(vram)
                    print(f"  [{key}] rep {rep + 1} {eng:14s}: {us:7.2f} us/step  U0={u0 or 0:11.3f}  RSS={rss:6.1f} MiB  VRAM={vram or 0:5.0f} MiB", flush=True)

            for eng in engines:
                us_list = results[eng]["us"]
                rec = {
                    "kind": "gamdpy_lj_speed",
                    "case": key,
                    "potential": pot,
                    "atoms": 4 * cells**3,
                    "engine": eng,
                    "steps": steps,
                    "best_us": min(us_list),
                    "median_us": statistics.median(us_list),
                    "runs_us": [round(x, 3) for x in us_list],
                    "u0": results[eng]["u0"],
                    "peak_rss_mib": round(max(results[eng]["rss"]), 1),
                    "peak_vram_mib": round(max(results[eng]["vram"]), 1) if results[eng]["vram"] else None,
                    "gpu": gpu_name,
                    "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                }
                with open(args.out, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    ps = sub.add_parser("speed")
    ps.add_argument("--md-sim", required=True)
    ps.add_argument("--md-gpu", required=True)
    ps.add_argument("--spv-dir", required=True)
    ps.add_argument("--gamdpy-py", required=True)
    ps.add_argument("--out", required=True)
    ps.add_argument("--reps", type=int, default=3)
    ps.add_argument("--cpu", default="0")

    pc = sub.add_parser("child")
    pc.add_argument("state")
    pc.add_argument("potential")
    pc.add_argument("steps", type=int)
    pc.add_argument("warmup", type=int)

    args = p.parse_args()
    if args.cmd == "speed":
        run_speed(args)
    elif args.cmd == "child":
        gamdpy_child(args.state, args.potential, args.steps, args.warmup)


if __name__ == "__main__":
    main()
