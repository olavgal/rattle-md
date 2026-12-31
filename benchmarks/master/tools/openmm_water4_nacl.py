#!/usr/bin/env python3
"""GPU benchmark and CPU force validation: rattle Vulkan vs OpenMM CUDA on TIP4P/2005 and Madrid-2019 2 M NaCl.

Unlike GROMACS (which disables `-update gpu` with 4-site virtual sites), OpenMM runs virtual-site updates
and SETTLE constraints fully on the GPU. For Madrid-2019 NaCl, NonbondedForce handles all PME electrostatics
and O-O LJ, while a compact CustomNonbondedForce interaction group handles only the ion-involved NBFIX LJ pairs.

Usage:
  openmm_water4_nacl.py speed --md-sim PATH --md-gpu PATH --spv-dir PATH --omm-py PATH --out JSONL [--reps 3] [--cpu 0]
  openmm_water4_nacl.py validate --md-sim PATH --lib-md PATH --omm-py PATH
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

ALPHA = 3.470459193712083  # nm^-1: erfc(alpha * 0.9) = 1e-5
RC = 0.9

# Exact TIP4P/2005 + Madrid-2019 parameters from md/src/topology.rt
M_O = 15.9994
M_H = 1.008
SIG_O = 0.31589
EPS_O = 0.7749
Q_H = 0.5564
Q_M = -2.0 * Q_H
R_OH = 0.09572
D_HH = 0.15139
R_OM = 0.01546
H_TRI = math.sqrt(R_OH * R_OH - (0.5 * D_HH) ** 2)
VSITE_A = R_OM / (2.0 * H_TRI)

M_NA = 22.9898
M_CL = 35.453
Q_NA = 0.85
Q_CL = -0.85
LJ_PAIRS = {
    (0, 0): (SIG_O, EPS_O),
    (1, 1): (0.221737, 1.472356),
    (2, 2): (0.469906, 0.076923),
    (1, 2): (0.300512, 1.438894),
    (1, 0): (0.260838, 0.793388),
    (2, 0): (0.423867, 0.061983),
}

CASES = [
    ("tip4p2005_1k", "TIP4P/2005, 1000 molecules (4000 sites)", ["--water", "tip4p2005", "--molecules-side", "10"], 0, 32, 4000),
    ("tip4p2005_8k", "TIP4P/2005, 8000 molecules (32000 sites)", ["--water", "tip4p2005", "--molecules-side", "20"], 0, 64, 1500),
    ("nacl_5k", "2 M NaCl, 5054 sites (Madrid-2019 + TIP4P/2005)", ["--water", "tip4p2005", "--nacl", "45", "--molecules-side", "11", "--density", "1.072"], 45, 36, 4000),
    ("nacl_40k", "2 M NaCl, 40432 sites (Madrid-2019 + TIP4P/2005)", ["--water", "tip4p2005", "--nacl", "360", "--molecules-side", "22", "--density", "1.072"], 360, 72, 1000),
]


def build_openmm_system(L, n_mol, n_pairs, grid, alpha=ALPHA, rc=RC):
    import openmm as mm

    system = mm.System()
    system.setDefaultPeriodicBoxVectors(mm.Vec3(L, 0, 0), mm.Vec3(0, L, 0), mm.Vec3(0, 0, L))
    nb = mm.NonbondedForce()
    nb.setNonbondedMethod(mm.NonbondedForce.PME)
    nb.setCutoffDistance(rc)
    nb.setPMEParameters(alpha, grid, grid, grid)
    nb.setUseDispersionCorrection(False)
    nb.setUseSwitchingFunction(False)

    oxygens, ions = [], []
    for m in range(n_mol):
        o = 4 * m
        h1, h2, site = o + 1, o + 2, o + 3
        oxygens.append(o)
        system.addParticle(M_O)
        system.addParticle(M_H)
        system.addParticle(M_H)
        system.addParticle(0.0)
        system.setVirtualSite(site, mm.ThreeParticleAverageSite(o, h1, h2, 1.0 - 2.0 * VSITE_A, VSITE_A, VSITE_A))
        system.addConstraint(o, h1, R_OH)
        system.addConstraint(o, h2, R_OH)
        system.addConstraint(h1, h2, D_HH)
        nb.addParticle(0.0, SIG_O, EPS_O)
        nb.addParticle(Q_H, 1.0, 0.0)
        nb.addParticle(Q_H, 1.0, 0.0)
        nb.addParticle(Q_M, 1.0, 0.0)
        for i, j in ((o, h1), (o, h2), (h1, h2), (o, site), (h1, site), (h2, site)):
            nb.addException(i, j, 0.0, 1.0, 0.0)

    if n_pairs > 0:
        for _ in range(n_pairs):
            ions.append(system.getNumParticles())
            system.addParticle(M_NA)
            nb.addParticle(Q_NA, 1.0, 0.0)
        for _ in range(n_pairs):
            ions.append(system.getNumParticles())
            system.addParticle(M_CL)
            nb.addParticle(Q_CL, 1.0, 0.0)

    system.addForce(nb)

    if n_pairs > 0:
        c6, c12 = [0.0] * 9, [0.0] * 9
        for (a, b), (sig, eps) in LJ_PAIRS.items():
            if a == 0 and b == 0:
                continue
            s6 = sig**6
            e6 = 4.0 * eps * s6
            c6[a * 3 + b] = c6[b * 3 + a] = e6
            c12[a * 3 + b] = c12[b * 3 + a] = e6 * s6
        custom = mm.CustomNonbondedForce("C12(t1,t2)/r^12 - C6(t1,t2)/r^6")
        custom.addTabulatedFunction("C12", mm.Discrete2DFunction(3, 3, c12))
        custom.addTabulatedFunction("C6", mm.Discrete2DFunction(3, 3, c6))
        custom.addPerParticleParameter("t")
        custom.setNonbondedMethod(mm.CustomNonbondedForce.CutoffPeriodic)
        custom.setCutoffDistance(rc)
        custom.setUseLongRangeCorrection(False)
        custom.setUseSwitchingFunction(False)
        for _ in range(4 * n_mol):
            custom.addParticle([0])
        for _ in range(n_pairs):
            custom.addParticle([1])
        for _ in range(n_pairs):
            custom.addParticle([2])
        custom.addInteractionGroup(ions, oxygens + ions)
        system.addForce(custom)

    return system, nb


def whole_4site(pos, n_mol, L):
    p = pos.copy()
    for m in range(n_mol):
        o = 4 * m
        ro = p[o]
        for k in (1, 2, 3):
            dr = p[o + k] - ro
            dr -= L * np.round(dr / L)
            p[o + k] = ro + dr
    return p


def run_measured(cmd, cpu="0"):
    """Run cmd pinned to `cpu`, returning (stdout+stderr, peak RSS MiB, peak GPU VRAM MiB)."""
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


def openmm_child(state_path, n_pairs, grid, precision, steps, platform_name):
    import openmm as mm

    meta, pos, vel, _ = C.load_state(state_path)
    L = meta["L"]
    n_mol = (meta["N"] - 2 * n_pairs) // 4
    pos_w = whole_4site(pos, n_mol, L)
    system, _ = build_openmm_system(L, n_mol, n_pairs, grid)
    integ = mm.VerletIntegrator(0.002)
    props = {"Precision": precision} if platform_name == "CUDA" else {}
    ctx = mm.Context(system, integ, mm.Platform.getPlatformByName(platform_name), props)
    ctx.setPositions(pos_w)
    ctx.setVelocities(vel)
    integ.step(max(100, steps // 10))
    ctx.getState(getEnergy=True)
    t0 = time.perf_counter()
    integ.step(steps)
    ctx.getState(getEnergy=True)
    dt_s = time.perf_counter() - t0
    print(f"OPENMM_US={1e6 * dt_s / steps:.4f} PLATFORM={ctx.getPlatform().getName()} VERSION={mm.__version__}")


def run_speed(args):
    gpu_name = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"], text=True
    ).strip()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="omm_water4_") as work:
        for key, label, extra, n_pairs, grid, steps in CASES:
            st_path = os.path.join(work, f"{key}.state")
            print(f"[{time.strftime('%T')}] Preparing equilibrated state: {label}", flush=True)
            subprocess.run(
                [
                    args.md_sim, *extra, "--cutoff", str(RC), "--pme-grid", str(grid),
                    "--pme-alpha", repr(ALPHA), "--equil", "200", "--steps", "0",
                    "--engine", "cluster-f32", "--threads", "4", "--dump-state", st_path,
                ],
                stdout=subprocess.DEVNULL, check=True,
            )

            engines = ["rattle-vulkan", "openmm-single", "openmm-mixed"]

            def one_run(eng, nsteps):
                if eng == "rattle-vulkan":
                    cmd = [
                        args.md_gpu, "--comm-every", "0", "--spv-dir", args.spv_dir,
                        "--water", "tip4p2005", *(("--nacl", str(n_pairs)) if n_pairs else ()),
                        "--load-state", st_path, "--cutoff", str(RC),
                        "--pme-grid", str(grid), "--pme-alpha", repr(ALPHA),
                        "--equil", "0", "--steps", str(nsteps), "--print-every", str(nsteps),
                    ]
                    out, rss, vram = run_measured(cmd, cpu=args.cpu)
                    us = 1e6 * float(re.search(r"wall_s=([0-9.eE+-]+)", out).group(1)) / nsteps
                    return us, rss, vram
                prec = eng.split("-")[1]
                cmd = [
                    args.omm_py, os.path.abspath(__file__), "child",
                    st_path, str(n_pairs), str(grid), prec, str(nsteps), args.platform,
                ]
                out, rss, vram = run_measured(cmd, cpu=args.cpu)
                us = float(re.search(r"OPENMM_US=([0-9.eE+-]+)", out).group(1))
                return us, rss, vram

            # Warm up each engine once
            for eng in engines:
                one_run(eng, max(100, steps // 10))

            # Alternate engines across repetitions
            results = {eng: {"us": [], "rss": [], "vram": []} for eng in engines}
            for rep in range(args.reps):
                for eng in engines:
                    us, rss, vram = one_run(eng, steps)
                    results[eng]["us"].append(us)
                    results[eng]["rss"].append(rss)
                    if vram is not None:
                        results[eng]["vram"].append(vram)
                    print(f"  [{key}] rep {rep + 1} {eng:14s}: {us:7.2f} us/step  RSS={rss:6.1f} MiB  VRAM={vram or 0:5.0f} MiB", flush=True)

            for eng in engines:
                us_list = results[eng]["us"]
                rec = {
                    "kind": "water4_nacl_speed",
                    "case": key,
                    "label": label,
                    "engine": eng,
                    "steps": steps,
                    "n_pairs": n_pairs,
                    "grid": grid,
                    "best_us": min(us_list),
                    "median_us": statistics.median(us_list),
                    "runs_us": [round(x, 3) for x in us_list],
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
    ps.add_argument("--omm-py", required=True)
    ps.add_argument("--out", required=True)
    ps.add_argument("--reps", type=int, default=3)
    ps.add_argument("--cpu", default="0")
    ps.add_argument("--platform", default="CUDA")

    pc = sub.add_parser("child")
    pc.add_argument("state")
    pc.add_argument("n_pairs", type=int)
    pc.add_argument("grid", type=int)
    pc.add_argument("precision")
    pc.add_argument("steps", type=int)
    pc.add_argument("platform")

    args = p.parse_args()
    if args.cmd == "speed":
        run_speed(args)
    elif args.cmd == "child":
        openmm_child(args.state, args.n_pairs, args.grid, args.precision, args.steps, args.platform)


if __name__ == "__main__":
    main()
