#!/usr/bin/env python3
"""Measure the cost of each feature. Usage: `run.py CONFIG.json NAME [FEATURE...]`.

Each folder has a `feature.json` with its cases. A case has a start state, the arguments `base`, the arguments `feature`, and the
engines. The runs with and without the feature alternate, thus a slow change of the clock has the same effect on the two. The
result is the best of `REPEATS` runs, in microseconds for each step. The time contains the samples of the analysis.

CONFIG has "md_sim", "md_gpu", "spv", "cpus" (the CPU set for each number of threads) and "work". The start states come from
`states.json`. The results go to `<feature>/results/NAME.json`. `report.py` writes the tables.
"""

import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPEATS = 5
# The time of one run in seconds.
SECONDS = 0.6


def read(path):
    """Give the contents of a JSON file."""
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def run(cfg, engine, args, steps):
    """Give the time for each step, and the time for each sample of the analysis, in microseconds."""
    name, _, threads = engine.partition("@")
    threads = threads or "1"
    program = [cfg["md_gpu"], "--spv-dir", cfg["spv"]] if name == "gpu" else [cfg["md_sim"], "--engine", name, "--threads", threads]
    cmd = ["taskset", "-c", cfg["cpus"][threads], *program, *args, "--equil", "0", "--steps", str(steps), "--print-every", str(steps)]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=cfg["work"], check=False)
    if r.returncode:
        raise RuntimeError((r.stdout + r.stderr)[-300:])
    sample = re.search(r"([0-9.]+) us per sample", r.stdout)
    return 1e6 * float(re.search(r"wall_s=([0-9.eE+-]+)", r.stdout).group(1)) / steps, float(sample.group(1)) if sample else None


def make_state(cfg, name):
    """Make a start state one time, and give its arguments."""
    state = read(os.path.join(HERE, "states.json"))[name]
    path = os.path.join(cfg["work"], name + ".state")
    if not os.path.exists(path):
        cmd = [cfg["md_sim"], "--engine", "cluster-f64", "--threads", "4", "--print-every", "100000", "--dump-final", path + ".new", *state["make"].split()]
        subprocess.run(["taskset", "-c", cfg["cpus"]["4"], *cmd], check=True, capture_output=True, cwd=cfg["work"])
        os.rename(path + ".new", path)
    return ["--load-state", path, *state["run"].split()]


def measure(cfg, case):
    """Give the rows of one case: the times without and with the feature for each engine."""
    rows = []
    for engine in case["engines"]:
        sides = [make_state(cfg, case[k]) + case.get(a, "").split() for k, a in (("state", "base"), ("feature_state" if "feature_state" in case else "state", "feature"))]
        try:
            count = [max(200, int(1e6 * SECONDS / run(cfg, engine, s, 200)[0]) // 100 * 100) for s in sides]
            runs = [[run(cfg, engine, s, n) for s, n in zip(sides, count)] for _ in range(REPEATS)]
        except RuntimeError as e:
            rows.append({"engine": engine, "error": str(e)})
            continue
        base, feature = (min(r[k][0] for r in runs) for k in (0, 1))
        ratios = sorted(r[1][0] / r[0][0] for r in runs)
        row = {"engine": engine, "base_us": round(base, 2), "feature_us": round(feature, 2), "median_ratio": round(ratios[len(ratios) // 2], 4)}
        if runs[0][1][1] is not None:
            row["sample_us"] = round(min(r[1][1] for r in runs), 1)
        rows.append(row)
        print(f"  {engine:<16} {base:10.2f} {feature:10.2f}  {row['median_ratio']:.3f}  {row.get('sample_us', '')}", flush=True)
    return {"name": case["name"], "rows": rows}


def main():
    """Measure all features, or only those in the arguments."""
    cfg = read(sys.argv[1])
    os.makedirs(cfg["work"], exist_ok=True)
    names = sys.argv[3:] or sorted(d for d in os.listdir(HERE) if os.path.exists(os.path.join(HERE, d, "feature.json")))
    for name in names:
        out = []
        for case in read(os.path.join(HERE, name, "feature.json"))["cases"]:
            print(name, case["name"], flush=True)
            out.append(measure(cfg, case))
        os.makedirs(os.path.join(HERE, name, "results"), exist_ok=True)
        with open(os.path.join(HERE, name, "results", sys.argv[2] + ".json"), "w", encoding="utf-8") as fh:
            json.dump({"hardware": cfg["hardware"], "commit": cfg["commit"], "cases": out}, fh, indent=1)
            fh.write("\n")


if __name__ == "__main__":
    main()
