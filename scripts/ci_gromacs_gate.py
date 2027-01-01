#!/usr/bin/env python3
"""Compare energy drift and speed of Rattle against GROMACS in CI.

The script compiles `md_sim` and makes canonical equilibrated states. It then
operates Rattle `cluster-f32` and GROMACS `md-vv` on the same initial positions
and velocities. Three tests apply to each workload:
1. Energy drift of Rattle stays below the time limit.
2. Energy drift rate of Rattle is not more than GROMACS.
3. Median wall-clock time of Rattle stays less than GROMACS.
"""

from __future__ import annotations

import argparse
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import ci_check


def find_gromacs() -> str:
    """Find the GROMACS binary from `GMX_BIN` or `PATH`."""
    for cand in (os.environ.get("GMX_BIN"), shutil.which("gmx"), shutil.which("gmx_mpi")):
        if cand and os.path.exists(cand):
            return cand
    raise RuntimeError("GROMACS binary not found; install gromacs or set GMX_BIN")


def load_state_plain(path: str) -> tuple[dict[str, float | int], list[list[float]], list[list[float]]]:
    """Read a Rattle state file into header data, position lists, and velocity lists."""
    with open(path, encoding="utf-8") as fh:
        lines = [line.strip() for line in fh if line.strip()]
    h = lines[0].split()
    meta: dict[str, float | int] = {
        "N": int(h[0]),
        "L": float(h[1]),
        "rc": float(h[2]),
        "dt": float(h[3]),
        "sigma": float(h[4]),
        "epsilon": float(h[5]),
        "mass": float(h[6]),
    }
    pos: list[list[float]] = []
    vel: list[list[float]] = []
    for line in lines[1:]:
        cols = [float(x) for x in line.split()]
        pos.append(cols[0:3])
        vel.append(cols[3:6])
    return meta, pos, vel


def unwrap_water_molecules(pos: list[list[float]], box_len: float) -> list[list[float]]:
    """Put oxygen and hydrogen atoms of each water molecule in one periodic image."""
    out = [row[:] for row in pos]
    n_mol = len(out) // 3
    for m in range(n_mol):
        ox, oy, oz = out[3 * m]
        for h_idx in (3 * m + 1, 3 * m + 2):
            hx, hy, hz = out[h_idx]
            dx = hx - ox
            dy = hy - oy
            dz = hz - oz
            out[h_idx][0] = ox + dx - box_len * round(dx / box_len)
            out[h_idx][1] = oy + dy - box_len * round(dy / box_len)
            out[h_idx][2] = oz + dz - box_len * round(dz / box_len)
    return out


def parse_gromacs_log(log_text: str) -> tuple[float, list[float], list[float]]:
    """Parse wall-clock time and NVE energy values from a GROMACS output file."""
    m_time = re.search(r"Time:\s+[0-9.]+\s+([0-9.]+)", log_text)
    if not m_time:
        raise RuntimeError("Missing Time line in GROMACS log")
    wall_ms = float(m_time.group(1)) * 1000.0

    times: list[float] = []
    energies: list[float] = []
    lines = log_text.splitlines()
    cur_time = 0.0
    in_energies = False
    for idx, line in enumerate(lines):
        if "A V E R A G E S" in line:
            break
        if "Step" in line and "Time" in line and idx + 1 < len(lines):
            nxt = lines[idx + 1].split()
            if len(nxt) >= 2:
                try:
                    int(nxt[0])
                    cur_time = float(nxt[1])
                except ValueError:
                    pass
        if "Energies (kJ/mol)" in line:
            in_energies = True
            continue
        if in_energies and not line.strip():
            in_energies = False
            continue
        if in_energies and "Total Energy" in line and idx + 1 < len(lines):
            val_line = lines[idx + 1]
            hdrs = [line[j : j + 15].strip() for j in range(0, len(line), 15) if line[j : j + 15].strip()]
            vals = val_line.split()
            if len(hdrs) == len(vals):
                row = dict(zip(hdrs, [float(x) for x in vals]))
                if "Total Energy" in row:
                    times.append(cur_time)
                    energies.append(row["Total Energy"])
    return wall_ms, times, energies


def parse_rattle_log(stdout: str) -> tuple[float, list[float], list[float], float]:
    """Parse wall-clock time, NVE energy values, and maximum relative drift from Rattle output."""
    m_time = re.search(r"wall_s=([0-9.eE+-]+)", stdout)
    if not m_time:
        raise RuntimeError(f"Missing wall_s in Rattle output:\n{stdout[-600:]}")
    wall_ms = float(m_time.group(1)) * 1000.0
    times, energies, max_rel, _ = ci_check.parse_nve_series(stdout)
    return wall_ms, times, energies, max_rel


def drift_metrics(times: list[float], energies: list[float], n_atoms: int) -> tuple[float, float]:
    """Calculate maximum relative energy change and OLS drift slope for each atom."""
    e0 = energies[0]
    denom = max(abs(e0), 1.0)
    max_rel = max(abs(e - e0) / denom for e in energies)
    slope = abs(ci_check.ols_slope(times, energies)) / n_atoms
    return max_rel, slope


def write_gmx_lj_files(
    work_dir: str,
    meta: dict[str, float | int],
    pos: list[list[float]],
    vel: list[list[float]],
    steps: int,
    log_every: int,
) -> None:
    """The function writes GROMACS topology, coordinates, and `run.mdp` for dimensionless `LJ` fluid."""
    n = int(meta["N"])
    box_len = float(meta["L"])
    rc = float(meta["rc"])
    dt = float(meta["dt"])
    rlist = min(rc + 0.3, 0.49 * box_len)

    top = f"""[ defaults ]
1 2 no 1.0 1.0

[ atomtypes ]
AR 1.0 0.0 A 1.0 1.0

[ moleculetype ]
AR 0

[ atoms ]
1 AR 1 AR AR 1 0.0 1.0

[ system ]
LJ Fluid

[ molecules ]
AR {n}
"""
    with open(os.path.join(work_dir, "topol.top"), "w", encoding="utf-8") as fh:
        fh.write(top)

    g96 = ["TITLE", "LJ fluid", "END", "POSITION"]
    for i, p in enumerate(pos, 1):
        g96.append(f"{i:5d} {'AR':<5s} {'AR':<5s}{i:7d}{p[0]:15.9f}{p[1]:15.9f}{p[2]:15.9f}")
    g96.extend(["END", "VELOCITY"])
    for i, v in enumerate(vel, 1):
        g96.append(f"{i:5d} {'AR':<5s} {'AR':<5s}{i:7d}{v[0]:15.9f}{v[1]:15.9f}{v[2]:15.9f}")
    g96.extend(["END", "BOX", f"{box_len:15.9f}{box_len:15.9f}{box_len:15.9f}", "END"])
    with open(os.path.join(work_dir, "conf.g96"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(g96) + "\n")

    mdp = f"""integrator               = md-vv
dt                       = {dt:.10f}
nsteps                   = {steps}
nstlog                   = {log_every}
nstenergy                = {log_every}
nstxout                  = 0
nstvout                  = 0
nstcalcenergy            = {log_every}
cutoff-scheme            = Verlet
verlet-buffer-tolerance  = -1
rlist                    = {rlist:.6f}
nstlist                  = 10
coulombtype              = Cut-off
rcoulomb                 = {rc:.10f}
vdwtype                  = Cut-off
vdw-modifier             = Potential-shift-Verlet
rvdw                     = {rc:.10f}
DispCorr                 = no
tcoupl                   = no
pcoupl                   = no
comm-mode                = None
pbc                      = xyz
constraints              = none
continuation             = yes
"""
    with open(os.path.join(work_dir, "run.mdp"), "w", encoding="utf-8") as fh:
        fh.write(mdp)


def write_gmx_water_files(
    work_dir: str,
    model: str,
    meta: dict[str, float | int],
    pos: list[list[float]],
    vel: list[list[float]],
    steps: int,
    log_every: int,
    pme_grid: int,
) -> None:
    """The function writes GROMACS topology, coordinates, and `run.mdp` for `spce` or `spcfw` water."""
    n = int(meta["N"])
    n_mol = n // 3
    box_len = float(meta["L"])
    rc = float(meta["rc"])
    dt = float(meta["dt"])
    rlist = min(rc + 0.15, 0.49 * box_len)
    pos_w = unwrap_water_molecules(pos, box_len)

    if model == "spce":
        sig_o, eps_o, q_o, q_h = 0.316557, 0.650194, -0.8476, 0.4238
        mol_extra = "[ settles ]\n1 1 0.100000 0.163300\n\n[ exclusions ]\n1 2 3\n2 1 3\n3 1 2\n"
    elif model == "spcfw":
        sig_o, eps_o, q_o, q_h = 0.3165492, 0.6502994552, -0.8200, 0.4100
        mol_extra = (
            "[ bonds ]\n1 2 1 0.101200 443153.3808\n1 3 1 0.101200 443153.3808\n\n"
            "[ angles ]\n2 1 3 1 113.2400 317.5656\n\n"
            "[ exclusions ]\n1 2 3\n2 1 3\n3 1 2\n"
        )
    else:
        raise ValueError(f"Unsupported water model: {model}")

    top = f"""[ defaults ]
1 2 no 1.0 1.0

[ atomtypes ]
OW 15.9994 0.0 A {sig_o:.10f} {eps_o:.10f}
HW 1.0080 0.0 A 0.0 0.0

[ moleculetype ]
SOL 2

[ atoms ]
1 OW 1 SOL OW 1 {q_o:.8f} 15.9994
2 HW 1 SOL HW1 1 {q_h:.8f} 1.0080
3 HW 1 SOL HW2 1 {q_h:.8f} 1.0080
{mol_extra}
[ system ]
Water

[ molecules ]
SOL {n_mol}
"""
    with open(os.path.join(work_dir, "topol.top"), "w", encoding="utf-8") as fh:
        fh.write(top)

    names = ["OW", "HW1", "HW2"]
    g96 = ["TITLE", f"Water {model}", "END", "POSITION"]
    for i, p in enumerate(pos_w):
        mol = i // 3 + 1
        atom = names[i % 3]
        g96.append(f"{mol:5d} {'SOL':<5s} {atom:<5s}{i + 1:7d}{p[0]:15.9f}{p[1]:15.9f}{p[2]:15.9f}")
    g96.extend(["END", "VELOCITY"])
    for i, v in enumerate(vel):
        mol = i // 3 + 1
        atom = names[i % 3]
        g96.append(f"{mol:5d} {'SOL':<5s} {atom:<5s}{i + 1:7d}{v[0]:15.9f}{v[1]:15.9f}{v[2]:15.9f}")
    g96.extend(["END", "BOX", f"{box_len:15.9f}{box_len:15.9f}{box_len:15.9f}", "END"])
    with open(os.path.join(work_dir, "conf.g96"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(g96) + "\n")

    mdp = f"""integrator               = md-vv
dt                       = {dt:.10f}
nsteps                   = {steps}
nstlog                   = {log_every}
nstenergy                = {log_every}
nstxout                  = 0
nstvout                  = 0
nstcalcenergy            = {log_every}
cutoff-scheme            = Verlet
verlet-buffer-tolerance  = -1
rlist                    = {rlist:.6f}
nstlist                  = 10
coulombtype              = PME
rcoulomb                 = {rc:.10f}
ewald-rtol               = 1e-5
pme-order                = 4
fourier-nx               = {pme_grid}
fourier-ny               = {pme_grid}
fourier-nz               = {pme_grid}
vdwtype                  = Cut-off
vdw-modifier             = Potential-shift-Verlet
rvdw                     = {rc:.10f}
DispCorr                 = no
tcoupl                   = no
pcoupl                   = no
comm-mode                = None
pbc                      = xyz
constraints              = none
continuation             = yes
"""
    with open(os.path.join(work_dir, "run.mdp"), "w", encoding="utf-8") as fh:
        fh.write(mdp)


def run_gmx(gmx_bin: str, work_dir: str, threads: int, tag: str) -> tuple[float, list[float], list[float]]:
    """The function operates GROMACS `grompp` and `mdrun` in `work_dir` and parses wall-clock time."""
    env = dict(os.environ, OMP_NUM_THREADS=str(threads))
    tpr = f"{tag}.tpr"
    subprocess.run(
        [gmx_bin, "grompp", "-f", "run.mdp", "-c", "conf.g96", "-p", "topol.top", "-o", tpr, "-maxwarn", "5"],
        cwd=work_dir,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    subprocess.run(
        [
            gmx_bin, "mdrun", "-s", tpr, "-deffnm", tag,
            "-ntmpi", "1", "-ntomp", str(threads),
            "-nb", "cpu", "-pme", "cpu", "-pin", "off", "-noconfout", "-quiet",
        ],
        cwd=work_dir,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    log_text = open(os.path.join(work_dir, f"{tag}.log"), encoding="utf-8").read()
    return parse_gromacs_log(log_text)


def build_native_md_sim(build_dir: str) -> str:
    """The function compiles `md` and `md_sim` with native CPU flags for CI benchmarks."""
    md_lib, sim_main = ci_check.stage_rust_sources(build_dir, use_real_simd=False)
    lib_md = os.path.join(build_dir, "libmd.rlib")
    bin_sim = os.path.join(build_dir, "md_sim")
    flags = ["--edition=2024", "-C", "opt-level=3", "-C", "target-cpu=native", "-C", "force-frame-pointers=yes", "-A", "warnings"]
    subprocess.run(["rustc", *flags, "--crate-type=lib", "--crate-name=md", md_lib, "-o", lib_md], check=True)
    subprocess.run(["rustc", *flags, "--extern", f"md={lib_md}", sim_main, "-o", bin_sim], check=True)
    return bin_sim


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate Rattle MD energy drift and speed against GROMACS.")
    parser.add_argument("--threads", type=int, default=0, help="Thread count (0 uses min(nproc, 4))")
    parser.add_argument("--reps", type=int, default=3, help="Interleaved speed repetitions")
    parser.add_argument("--speed-margin", type=float, default=1.0, help="Require rattle_ms <= gmx_ms * margin")
    args = parser.parse_args()

    gmx_bin = find_gromacs()
    threads = args.threads if args.threads > 0 else min(os.cpu_count() or 1, 4)
    print(f"GROMACS gate: gmx={gmx_bin}, threads={threads}, reps={args.reps}", flush=True)

    work = tempfile.mkdtemp(prefix="rattle_gmx_gate_")
    try:
        md_sim = build_native_md_sim(os.path.join(work, "build"))

        # (label, kind, gen_args, extra_rattle_args, drift_steps, drift_every, speed_steps,
        #  lim_rel_de, lim_slope_per_atom, slope_floor, pme_grid)
        workloads = [
            (
                "LJ 4000 (T=10.0)",
                "lj",
                ["--cells", "10", "--density", "0.7", "--temp", "2.0", "--dt", "0.005", "--equil", "200", "--seed", "42"],
                [],
                2000, 100, 1000,
                1.0e-3, 5.0e-4, 2.0e-4, 0,
            ),
            (
                "SPC/E 1000 H2O (T=2.0 ps)",
                "spce",
                ["--water", "spce", "--molecules-side", "10", "--cutoff", "0.9", "--pme-grid", "32", "--equil", "150", "--tau", "0.02", "--seed", "42"],
                ["--water", "spce", "--cutoff", "0.9", "--pme-grid", "32"],
                1000, 50, 1000,
                5.0e-4, 5.0e-3, 1.0e-3, 32,
            ),
            (
                "SPC/Fw 1000 H2O (T=0.5 ps)",
                "spcfw",
                ["--water", "spcfw", "--molecules-side", "10", "--cutoff", "0.9", "--pme-grid", "32", "--equil", "200", "--tau", "0.02", "--seed", "42"],
                ["--water", "spcfw", "--cutoff", "0.9", "--pme-grid", "32"],
                1000, 50, 1000,
                5.0e-4, 1.0e-2, 2.0e-3, 32,
            ),
        ]

        print(
            f"\n  {'Workload':<27} {'Rattle ms':>10} {'GMX ms':>10} {'Speedup':>8} "
            f"{'Rat dE/E0':>10} {'GMX dE/E0':>10} {'Rat |dE/dt|/N':>14} {'GMX |dE/dt|/N':>14}  Status"
        )
        print("  " + "-" * 119)

        failures: list[str] = []
        for (
            label, kind, gen_args, extra_rt, d_steps, d_every, s_steps,
            lim_de, lim_slope, slope_floor, pme_grid,
        ) in workloads:
            wdir = os.path.join(work, kind)
            os.makedirs(wdir, exist_ok=True)
            st_path = os.path.join(wdir, "init.state")
            subprocess.run(
                [md_sim, "--comm-every", "0", "--engine", "nlist", "--threads", "1", *gen_args, "--steps", "0", "--engine", "nlist", "--dump-state", st_path],
                capture_output=True, text=True, check=True,
            )
            meta, pos, vel = load_state_plain(st_path)
            n_atoms = int(meta["N"])

            # Measure energy drift for Rattle and GROMACS during the same time interval.
            r_drift_res = subprocess.run(
                [
                    md_sim, "--comm-every", "0", "--engine", "nlist", "--threads", "1", "--load-state", st_path, "--equil", "0",
                    "--steps", str(d_steps), "--print-every", str(d_every),
                    "--engine", "cluster-f32", "--threads", str(threads), *extra_rt,
                ],
                capture_output=True, text=True, check=True,
            )
            _, rt_t, rt_e, _ = parse_rattle_log(r_drift_res.stdout)
            rt_de, rt_slope = drift_metrics(rt_t, rt_e, n_atoms)

            if kind == "lj":
                write_gmx_lj_files(wdir, meta, pos, vel, d_steps, d_every)
            else:
                write_gmx_water_files(wdir, kind, meta, pos, vel, d_steps, d_every, pme_grid)
            _, gmx_t, gmx_e = run_gmx(gmx_bin, wdir, threads, "drift")
            gmx_de, gmx_slope = drift_metrics(gmx_t, gmx_e, n_atoms)

            # The loop measures median speed with energy output at the last step only.
            if kind == "lj":
                write_gmx_lj_files(wdir, meta, pos, vel, s_steps, s_steps)
            else:
                write_gmx_water_files(wdir, kind, meta, pos, vel, s_steps, s_steps, pme_grid)

            # Compile `speed.tpr` before the speed loop starts.
            env = dict(os.environ, OMP_NUM_THREADS=str(threads))
            subprocess.run(
                [gmx_bin, "grompp", "-f", "run.mdp", "-c", "conf.g96", "-p", "topol.top", "-o", "speed.tpr", "-maxwarn", "5"],
                cwd=wdir, env=env, capture_output=True, text=True, check=True,
            )

            rt_times: list[float] = []
            gmx_times: list[float] = []
            for rep in range(args.reps):
                r_res = subprocess.run(
                    [
                        md_sim, "--comm-every", "0", "--engine", "nlist", "--threads", "1", "--load-state", st_path, "--equil", "0",
                        "--steps", str(s_steps), "--print-every", str(s_steps),
                        "--engine", "cluster-f32", "--threads", str(threads), *extra_rt,
                    ],
                    capture_output=True, text=True, check=True,
                )
                rt_ms, _, _, _ = parse_rattle_log(r_res.stdout)
                rt_times.append(rt_ms)

                tag = f"spd_{rep}"
                subprocess.run(
                    [
                        gmx_bin, "mdrun", "-s", "speed.tpr", "-deffnm", tag,
                        "-ntmpi", "1", "-ntomp", str(threads),
                        "-nb", "cpu", "-pme", "cpu", "-pin", "off", "-noconfout", "-quiet",
                    ],
                    cwd=wdir, env=env, capture_output=True, text=True, check=True,
                )
                g_ms, _, _ = parse_gromacs_log(open(os.path.join(wdir, f"{tag}.log"), encoding="utf-8").read())
                gmx_times.append(g_ms)

            rt_med = statistics.median(rt_times)
            gmx_med = statistics.median(gmx_times)
            speedup = gmx_med / rt_med

            # Compare Rattle energy drift and speed against limits and GROMACS.
            drift_abs_ok = (rt_de <= lim_de) and (rt_slope <= lim_slope)
            drift_rel_ok = rt_slope <= max(gmx_slope * 1.15, slope_floor)
            speed_ok = rt_med <= gmx_med * args.speed_margin
            ok = drift_abs_ok and drift_rel_ok and speed_ok
            status = "PASS" if ok else "FAIL"
            print(
                f"  {label:<27} {rt_med:10.1f} {gmx_med:10.1f} {speedup:7.2f}x "
                f"{rt_de:10.2e} {gmx_de:10.2e} {rt_slope:14.2e} {gmx_slope:14.2e}  {status}",
                flush=True,
            )
            if not ok:
                reasons = []
                if not drift_abs_ok:
                    reasons.append(f"abs drift (dE/E0={rt_de:.2e} lim {lim_de:.1e}, slope={rt_slope:.2e} lim {lim_slope:.1e})")
                if not drift_rel_ok:
                    reasons.append(f"secular drift > GROMACS ({rt_slope:.2e} vs {gmx_slope:.2e})")
                if not speed_ok:
                    reasons.append(f"slower than GROMACS ({rt_med:.1f} ms vs {gmx_med:.1f} ms)")
                failures.append(f"{label}: " + "; ".join(reasons))

        if failures:
            print("\nGROMACS GATE FAILURES:", file=sys.stderr)
            for msg in failures:
                print(f"  - {msg}", file=sys.stderr)
            sys.exit(1)
        print("\nAll GROMACS energy-drift and speed gates passed!")
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
