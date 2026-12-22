#!/usr/bin/env python3
"""Put the GPU step profiles (gpu_profile/<machine>/) and the f64 FFT speed (f64fft/<machine>.jsonl) into data.json.

Input files (the output of md_gpu --profile / --profile-split and of tools/f64fft_bench.py):
  gpu_profile/<machine>/before/profile-split_<sys>_<m>x.txt   the GPU code before the changes (5669120 + profile code)
  gpu_profile/<machine>/after/profile-split_<sys>_<m>x.txt    the GPU code of this commit
  gpu_profile/<machine>/ab/ab_<variant>_<sys>_<m>x.txt         --profile of each variant (see VARIANTS)
  gpu_profile/<machine>/{ab/,}speed_default.txt               time per step without the profile: "sys mx variant rep us"
  gpu_profile/<machine>/{ab/,}validate_<variant>_<sys>.txt    md_gpu --validate
  f64fft/<machine>.jsonl                                       tools/f64fft_bench.py
"""
import glob
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
MASTER = os.path.join(HERE, "..")
ATOMS = {"lj": 4000, "spce": 3000, "spcfw": 3000}
# The parts of the md_gpu profile in groups. The labels of the default mode (passes at the same time) are not in the
# split mode files, which this tool reads.
GROUPS = [
    ("Pair forces", ("pair forces",)),
    ("Pair list", ("cell list", "cell sort", "neighbor list build")),
    ("Water pack and PME spread", ("water pack", "position sync", "PME spread")),
    ("FFT", ("FFT pass 0", "FFT pass 1", "FFT pass 2", "FFT pass 3", "FFT pass 4")),
    ("PME gather", ("PME gather",)),
    ("Bonds and exclusions", ("bonds and exclusions",)),
    ("Integration and SETTLE", ("kick + drift", "SETTLE positions", "SETTLE velocities", "kick + drift + SETTLE positions",
                                "final half kick")),
]
VARIANTS = {"v0": "before (5669120)", "v1": "v0 + f32 SETTLE, and one pass for the half step, the drift and SETTLE",
            "v2": "v1 + spread sequence: the same site of adjacent molecules",
            "v3": "v2 + water pair list: cut-off + 2 d_OH + 0.005 nm (was cut-off + 0.25 nm)",
            "v4p1": "v3 + pair forces in parts at the same time as the FFT passes, 1 part",
            "v4p2": "v4 with 2 parts", "v4p4": "v4 with 4 parts",
            "f": "this commit: v0 + the v3 water pair list (SETTLE in f64 as v0; v1 fails the drift test)"}


def parse_profile(path):
    parts, sums = {}, {}
    for line in open(path):
        m = re.match(r"# (.+?)\s{2,}(-?[0-9.]+)\s+[0-9.]+%\s+(\d+)\s*$", line)
        if m:
            parts[m.group(1).strip()] = float(m.group(2))
            continue
        m = re.match(r"# (sum of the GPU parts|wall time per step \(with host\)|host and gaps \(wall minus GPU\))\s+(-?[0-9.]+)",
                     line)
        if m:
            sums[m.group(1)] = float(m.group(2))
    known = {p for _, ps in GROUPS for p in ps}
    unknown = set(parts) - known
    assert not unknown, (path, unknown)
    g = {name: round(sum(parts.get(p, 0.0) for p in ps), 2) for name, ps in GROUPS}
    g["Host and gaps"] = round(sums["host and gaps (wall minus GPU)"], 2)
    return {"parts": {k: round(v, 2) for k, v in parts.items()}, "groups": g,
            "gpu_us": sums["sum of the GPU parts"], "wall_us": sums["wall time per step (with host)"]}


def name_of(path):
    m = re.search(r"_(lj|spce|spcfw)_(\d)x\.txt$", path)
    return m.group(1), int(m.group(2))


def main():
    path = os.path.join(MASTER, "data.json")
    D = json.load(open(path))
    gp = {"note": ("md_gpu --profile-split: a Vulkan timestamp after each pass, and a barrier between the passes that "
                   "otherwise operate at the same time (these barriers add about 4 us each). Mean over 1000 steps; the "
                   "pair-list parts are the time of the rebuilds (each 10 steps) divided by the steps. 'Host and gaps': "
                   "wall time minus the sum of the GPU parts. SPC/E 2 fs and SPC/Fw 0.5 fs, cut-off 0.9 nm, PME grid "
                   "32/64/96 for 1x/2x/3x boxes; LJ 4000 and 108000 atoms. One host thread (CPU 0)."),
          "groups": [g for g, _ in GROUPS] + ["Host and gaps"], "variants": VARIANTS, "machines": {}}
    for mdir in sorted(glob.glob(os.path.join(MASTER, "gpu_profile", "*"))):
        mach = os.path.basename(mdir)
        meta = json.load(open(os.path.join(mdir, "meta.json")))
        M = dict(meta, split={}, ab={}, speed_default={}, validate={})
        for ver in ("before", "after"):
            for f in sorted(glob.glob(os.path.join(mdir, ver, "profile-split_*.txt"))):
                sysname, m = name_of(f)
                M["split"].setdefault(ver, {})[f"{sysname}_{m}x"] = dict(parse_profile(f), atoms=ATOMS[sysname] * m ** 3)
        for f in sorted(glob.glob(os.path.join(mdir, "ab", "ab_*.txt"))):
            sysname, m = name_of(f)
            v = re.search(r"ab_(v\w+?)_(?:lj|spce|spcfw)_", f).group(1)
            txt = open(f).read()
            gpu = float(re.search(r"sum of the GPU parts\s+([0-9.]+)", txt).group(1))
            wall = float(re.search(r"wall time per step \(with host\)\s+([0-9.]+)", txt).group(1))
            M["ab"].setdefault(f"{sysname}_{m}x", {})[v] = {"gpu_us": gpu, "wall_us": wall}
        for key, sd in (("speed_default", "speed_default.txt"), ("ab_speed_default", "ab/speed_default.txt")):
            M[key] = {}
            if not os.path.exists(os.path.join(mdir, sd)):
                continue
            for line in open(os.path.join(mdir, sd)):
                sysname, mx, v, _, us = line.split()
                e = M[key].setdefault(f"{sysname}_{mx}", {})
                e[v] = round(min(e.get(v, 1e30), float(us)), 2)
        for f in sorted(glob.glob(os.path.join(mdir, "validate_*.txt")) + glob.glob(os.path.join(mdir, "ab", "validate_*.txt"))):
            v, sysname = re.search(r"validate_(\w+?)_(spce|spcfw)\.txt$", f).groups()
            txt = open(f).read()
            r = {k: float(x) for k, x in re.findall(r"(force_rel_rms|vir_rel)=([0-9.eE+-]+)", txt)}
            g = re.search(r"max\|dOH-r0\|=([0-9.eE+-]+) nm max\|dHH-d0\|=([0-9.eE+-]+)", txt)
            if g:
                r.update(settle_max_doh_nm=float(g.group(1)), settle_max_dhh_nm=float(g.group(2)))
            M["validate"].setdefault(sysname, {})[v] = r
        dj = os.path.join(mdir, "drift.json")
        if os.path.exists(dj):
            M["drift"] = json.load(open(dj))
        gp["machines"][mach] = M
    D["gpu_profile"] = gp

    ff = {"note": ("rattle cluster-f64 before and after the 4-lane (AVX2) FFT lines in PmeGridF64, and GROMACS double "
                   "(CPU, -nb cpu -pme cpu), the same machine and start states. MD loop time per step in us, best of 3; "
                   "the old and new rattle binaries run one after the other. The forces and trajectories of the two "
                   "rattle builds are bit-identical (300-step runs, 1 and 2 threads, grids 30 to 40)."), "machines": {}}
    for f in sorted(glob.glob(os.path.join(MASTER, "f64fft", "*.jsonl"))):
        for line in open(f):
            r = json.loads(line)
            ff["machines"].setdefault(r["machine"], []).append(
                {k: r[k] for k in ("row", "system", "atoms", "threads", "us_per_step", "all")})
    D["f64_fft"] = ff
    json.dump(D, open(path, "w"), indent=1, ensure_ascii=False)
    for mach, M in gp["machines"].items():
        for ver, rows in M["split"].items():
            for k, r in rows.items():
                print(mach, ver, k, r["gpu_us"], r["groups"])


if __name__ == "__main__":
    main()
