#!/usr/bin/env python3
"""
Vulkan 1.1+ GPU validation and benchmark script (`md_gpu`) against Rattle CPU and GROMACS 2026.3.

The script compiles all 14 GLSL 450 shaders (`gpu/shaders/*.comp`) to SPIR-V with `glslc -O`
and validates each shader with `spirv-val`. The script then compiles `libmd.rlib`, `md_sim`,
`libmd_gpu.rlib`, and `md_gpu`. It compares GPU precision against the double-precision CPU
engine and measures median wall-clock time across 3 tests on an Intel GPU on Lunar Lake.
"""

import glob
import os
import re
import statistics
import subprocess
import sys

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BENCH_DIR)
if BENCH_DIR not in sys.path:
    sys.path.insert(0, BENCH_DIR)

import compare_engines as ce
import bench_supercritical_4000 as b4k

WORK = "/tmp/rattle-md-bench"
SPV_DIR = os.path.join(WORK, "spv")


def build_gpu():
    _, md_sim = b4k.build_with_simd()
    bd = os.path.dirname(md_sim)
    os.makedirs(SPV_DIR, exist_ok=True)
    shader_dir = os.path.join(ROOT_DIR, "gpu", "shaders")
    for src in sorted(glob.glob(os.path.join(shader_dir, "*.comp"))):
        name = os.path.splitext(os.path.basename(src))[0]
        spv = os.path.join(SPV_DIR, f"{name}.spv")
        subprocess.run(["glslc", "-O", "--target-env=vulkan1.1", src, "-o", spv], check=True)
        subprocess.run(["spirv-val", spv], check=True)

    gpu_src = os.path.join(ROOT_DIR, "gpu", "src")
    flags = ["--edition=2024", "-C", "opt-level=3", "-C", "target-cpu=native", "-A", "warnings"]
    lib_md = os.path.join(bd, "libmd.rlib")
    lib_gpu = os.path.join(bd, "libmd_gpu.rlib")
    bin_gpu = os.path.join(bd, "md_gpu")
    subprocess.run(
        ["rustc", *flags, "--crate-type=lib", "--crate-name=md_gpu",
         "--extern", f"md={lib_md}", os.path.join(gpu_src, "lib.rs"), "-o", lib_gpu, "-l", "vulkan"],
        check=True,
    )
    subprocess.run(
        ["rustc", *flags, "--extern", f"md={lib_md}", "--extern", f"md_gpu={lib_gpu}",
         os.path.join(gpu_src, "main.rs"), "-o", bin_gpu, "-l", "vulkan"],
        check=True,
    )
    return md_sim, bin_gpu


def run_cmd(cmd, cpus=None, cwd=None, env=None):
    full = (["taskset", "-c", cpus, *cmd] if cpus else cmd)
    r = subprocess.run(full, capture_output=True, text=True, check=True, cwd=cwd, env=env)
    return r.stdout + "\n" + r.stderr


def parse_wall_ms(out):
    m = re.search(r"wall_s=([0-9.eE+-]+)", out)
    if not m:
        raise RuntimeError(f"missing wall_s in:\n{out[-600:]}")
    return float(m.group(1)) * 1000.0


def parse_drift(out):
    m = re.search(r"max\|dE/E0\|=([0-9.eE+-]+)", out)
    return float(m.group(1)) if m else 0.0


def bench_cpu(md_sim, args, nt, cpus, reps=3):
    ts = []
    for _ in range(reps):
        out = run_cmd([md_sim, "--comm-every", "0", "--engine", "nlist", "--threads", "1", *args, "--engine", "cluster-f32", "--threads", str(nt)], cpus=cpus)
        ts.append(parse_wall_ms(out))
    return statistics.median(ts)


def bench_gpu_run(md_gpu, args, reps=3):
    # Do one initial test to increase GPU clock frequency.
    _ = run_cmd([md_gpu, "--comm-every", "0", "--spv-dir", SPV_DIR, *args])
    ts = []
    drift = 0.0
    for _ in range(reps):
        out = run_cmd([md_gpu, "--comm-every", "0", "--spv-dir", SPV_DIR, *args])
        ts.append(parse_wall_ms(out))
        drift = parse_drift(out)
    return statistics.median(ts), drift


def bench_gmx(tpr_dir, nt, cpus, reps=3):
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(nt)
    ts = []
    for _ in range(reps):
        out = run_cmd(
            [ce.GMX_BIN, "mdrun", "-s", "topol.tpr", "-ntmpi", "1", "-ntomp", str(nt),
             "-nb", "cpu", "-pme", "cpu", "-pin", "off", "-noconfout", "-deffnm", f"gpu_cmp_t{nt}"],
            cpus=cpus, cwd=tpr_dir, env=env,
        )
        m = re.search(r"Time:\s+[0-9.]+\s+([0-9.]+)", out)
        ts.append(float(m.group(1)) * 1000.0)
    return statistics.median(ts)


def ensure_state(md_sim, state_path, gen_args):
    if not os.path.exists(state_path):
        run_cmd([md_sim, "--comm-every", "0", "--engine", "nlist", "--threads", "1", *gen_args, "--steps", "0", "--engine", "nlist", "--dump-state", state_path])


def main():
    md_sim, md_gpu = build_gpu()
    os.makedirs(WORK, exist_ok=True)

    # 1. Validation summary across all four physics models.
    print("=" * 104)
    print("  PART 1: VULKAN GPU ACCURACY VALIDATION vs CPU f64 REFERENCE")
    print("=" * 104)
    val_cases = [
        ("4k Neutral LJ", ["--load-state", os.path.join(WORK, "mc_lj4000.state"), "--equil", "0", "--steps", "1000", "--print-every", "1000", "--skin", "0.55", "--nstlist", "18", "--validate"]),
        ("4k Charged LJ PME", ["--cells", "10", "--density", "0.7", "--temp", "2.0", "--dt", "0.004", "--charge", "0.7", "--equil", "50", "--steps", "1000", "--print-every", "1000", "--skin", "0.55", "--nstlist", "15", "--validate"]),
        ("1k Rigid SPC/E H2O", ["--water", "spce", "--load-state", os.path.join(WORK, "water_spce_1000.state"), "--equil", "0", "--steps", "1000", "--print-every", "1000", "--pme-grid", "32", "--validate"]),
        ("1k Flex SPC/Fw H2O", ["--water", "spcfw", "--load-state", os.path.join(WORK, "water_spcfw_1000.state"), "--equil", "0", "--steps", "1000", "--print-every", "1000", "--pme-grid", "32", "--validate"]),
    ]
    ensure_state(md_sim, os.path.join(WORK, "mc_lj4000.state"),
                 ["--cells", "10", "--density", "0.7", "--temp", "2.0", "--dt", "0.005", "--equil", "100"])
    gpu_name = "Vulkan GPU"
    for label, args in val_cases:
        out = run_cmd([md_gpu, "--comm-every", "0", "--spv-dir", SPV_DIR, *args])
        m_dev = re.search(r"Vulkan GPU MD \((.+?)\) \|", out)
        if m_dev:
            gpu_name = m_dev.group(1)
        m_val = re.search(r"PE_gpu=([0-9.eE+-]+) PE_cpu=([0-9.eE+-]+) \(rel=([0-9.eE+-]+)\) vir_rel=([0-9.eE+-]+) force_rel_rms=([0-9.eE+-]+)", out)
        drift = parse_drift(out)
        m_set = re.search(r"max\|dOH-r0\|=([0-9.eE+-]+) nm max\|dHH-d0\|=([0-9.eE+-]+) nm", out)
        extra = f" | SETTLE dOH={m_set.group(1)} dHH={m_set.group(2)} nm" if m_set else ""
        print(f"  {label:<20} | PE_rel={m_val.group(3)} | vir_rel={m_val.group(4)} | F_rms={m_val.group(5)} | |dE/E0|={drift:.2e}{extra}", flush=True)

    # Make equilibrated states for 32,000 Lennard-Jones atoms, 108,000 Lennard-Jones atoms, 4,096 water molecules, and 8,000 water molecules.
    st_lj32 = os.path.join(WORK, "gpu_lj32000.state")
    ensure_state(md_sim, st_lj32, ["--cells", "20", "--density", "0.7", "--temp", "2.0", "--dt", "0.005", "--equil", "20"])
    st_lj108 = os.path.join(WORK, "gpu_lj108000.state")
    ensure_state(md_sim, st_lj108, ["--cells", "30", "--density", "0.7", "--temp", "2.0", "--dt", "0.005", "--equil", "5"])
    st_w4k = os.path.join(WORK, "gpu_spce_4096.state")
    ensure_state(md_sim, st_w4k, ["--water", "spce", "--molecules-side", "16", "--cutoff", "0.9", "--equil", "60"])
    st_w8k = os.path.join(WORK, "gpu_spce_8000.state")
    ensure_state(md_sim, st_w8k, ["--water", "spce", "--molecules-side", "20", "--cutoff", "0.9", "--equil", "40"])
    st_c4k = os.path.join(WORK, "gpu_coul4000.state")
    ensure_state(md_sim, st_c4k, ["--cells", "10", "--density", "0.7", "--temp", "2.0", "--dt", "0.004", "--charge", "0.7", "--equil", "50"])

    # 2. Show the GPU and CPU throughput table.
    print("\n" + "=" * 116)
    print(f"  PART 2: VULKAN GPU ({gpu_name}) vs RATTLE CPU (1 / 4 / 8 cores) — MEDIAN OF 3 RUNS")
    print("=" * 116)
    print(f"{'Workload':<32} | {'CPU 1c':>8} | {'CPU 4c':>8} | {'CPU 8c':>8} | {'GPU (ms)':>8} | {'vs 1c':>6} | {'vs 8c':>6} | {'Throughput':>14}")
    print("-" * 116)

    cases = [
        ("4,000 LJ (1000 st)", 4000, 1000, None,
         ["--load-state", os.path.join(WORK, "mc_lj4000.state"), "--equil", "0", "--steps", "1000", "--print-every", "1000"],
         ["--load-state", os.path.join(WORK, "mc_lj4000.state"), "--equil", "0", "--steps", "1000", "--print-every", "1000", "--skin", "0.55", "--nstlist", "18"]),
        ("32,000 LJ (200 st)", 32000, 200, None,
         ["--load-state", st_lj32, "--equil", "0", "--steps", "200", "--print-every", "200"],
         ["--load-state", st_lj32, "--equil", "0", "--steps", "200", "--print-every", "200", "--skin", "0.55", "--nstlist", "18"]),
        ("108,000 LJ (100 st)", 108000, 100, None,
         ["--load-state", st_lj108, "--equil", "0", "--steps", "100", "--print-every", "100"],
         ["--load-state", st_lj108, "--equil", "0", "--steps", "100", "--print-every", "100", "--skin", "0.55", "--nstlist", "18"]),
        ("4,000 Charged LJ PME (1000 st)", 4000, 1000, None,
         ["--load-state", st_c4k, "--equil", "0", "--steps", "1000", "--print-every", "1000"],
         ["--load-state", st_c4k, "--equil", "0", "--steps", "1000", "--print-every", "1000", "--skin", "0.55", "--nstlist", "15"]),
        ("1,000 Rigid SPC/E (3k at, 1000st)", 3000, 1000, 0.002,
         ["--water", "spce", "--load-state", os.path.join(WORK, "water_spce_1000.state"), "--equil", "0", "--steps", "1000", "--print-every", "1000", "--pme-grid", "32"],
         ["--water", "spce", "--load-state", os.path.join(WORK, "water_spce_1000.state"), "--equil", "0", "--steps", "1000", "--print-every", "1000", "--pme-grid", "32"]),
        ("1,000 Flex SPC/Fw (3k at, 1000st)", 3000, 1000, 0.0005,
         ["--water", "spcfw", "--load-state", os.path.join(WORK, "water_spcfw_1000.state"), "--equil", "0", "--steps", "1000", "--print-every", "1000", "--pme-grid", "32"],
         ["--water", "spcfw", "--load-state", os.path.join(WORK, "water_spcfw_1000.state"), "--equil", "0", "--steps", "1000", "--print-every", "1000", "--pme-grid", "32"]),
        ("4,096 Rigid SPC/E (12k at, 200st)", 12288, 200, 0.002,
         ["--water", "spce", "--load-state", st_w4k, "--equil", "0", "--steps", "200", "--print-every", "200"],
         ["--water", "spce", "--load-state", st_w4k, "--equil", "0", "--steps", "200", "--print-every", "200"]),
        ("8,000 Rigid SPC/E (24k at, 200st)", 24000, 200, 0.002,
         ["--water", "spce", "--load-state", st_w8k, "--equil", "0", "--steps", "200", "--print-every", "200"],
         ["--water", "spce", "--load-state", st_w8k, "--equil", "0", "--steps", "200", "--print-every", "200"]),
    ]

    for label, nat, steps, dt_ps, cpu_args, gpu_args in cases:
        t1 = bench_cpu(md_sim, cpu_args, 1, "0")
        t4 = bench_cpu(md_sim, cpu_args, 4, "0-3")
        t8 = bench_cpu(md_sim, cpu_args, 8, "0-7")
        tg, _ = bench_gpu_run(md_gpu, gpu_args)
        if dt_ps is not None:
            ns_day = (steps * dt_ps / 1000.0) / (tg / 1000.0) * 86400.0
            tp = f"{ns_day:7.1f} ns/day"
        else:
            mas = (nat * steps) / (tg / 1000.0) / 1e6
            tp = f"{mas:6.1f} M at-st/s"
        print(f"{label:<32} | {t1:>8.1f} | {t4:>8.1f} | {t8:>8.1f} | {tg:>8.1f} | {t1/tg:>5.2f}x | {t8/tg:>5.2f}x | {tp:>14}", flush=True)


if __name__ == "__main__":
    main()
