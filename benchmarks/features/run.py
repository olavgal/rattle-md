#!/usr/bin/env python3
"""Measure the cost of each feature. Usage: `run.py CONFIG.json NAME [FEATURE...]`.

Each folder has a `feature.json` with its cases. A case has a start state, the arguments `base`, the arguments `feature`, and the
engines. The runs with and without the feature alternate, thus a slow change of the clock has the same effect on the two. The
result is the best of `REPEATS` runs, in microseconds for each step. The time contains the samples of the analysis.

CONFIG has "md_sim", "md_gpu", "spv", "cpus" (the CPU set for each number of threads) and "work". The start states come from
`states.json`. The results go to `<feature>/results/NAME.json`. `report.py` writes the tables.

Some features are only in the program `rattle` ("rattle" in CONFIG). Their cases have `spec` and `feature_spec`: changes of the input in
`inputs.json` with the name `input`. `base_without` removes sections of the molecule from the first side, and `feature_types` is the number of
atom types of the other side. Each side first makes its start state.
"""

import copy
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


def merge(a, b):
    """Give the input `a` with the changes `b`. The value `null` removes an entry."""
    out = copy.deepcopy(a)
    for key, value in b.items():
        if value is None:
            out.pop(key, None)
        else:
            out[key] = merge(out.get(key, {}), value) if isinstance(value, dict) else value
    return out


def without(text, sections):
    """Give the text of a molecule without some sections."""
    parts = re.split(r"(?m)^(?=\[ )", text)
    return "".join(p for p in parts if not (p.startswith("[ ") and p.split()[1] in sections))


def many_types(spec, n):
    """Give an LJ input with `n` atom types. Each type has different values of `sigma` and `epsilon`, and the same number of atoms."""
    count = spec["system"]["components"][0]["count"]
    lines = ["[ atomtypes ]", *(f"T{k} 1.0 0.0 A {1 + 0.05 * (k / n - 0.5):.5f} {1 + 0.2 * (k / n - 0.5):.5f}" for k in range(n))]
    lines += [f"[ moleculetype ]\nT{k} 1\n[ atoms ]\n1 T{k} 1 T{k} T{k} 1 0.0 1.0" for k in range(n)]
    return "\n".join(lines) + "\n", [{"molecule": f"T{k}", "count": count // n} for k in range(n)]


def rattle(cfg, spec, threads, backend, **change):
    """Give the result of `rattle` for one input."""
    spec = merge(spec, {"engine": {"backend": backend, "threads": int(threads), "self_check": False}, **change})
    with open(os.path.join(cfg["work"], "spec.json"), "w", encoding="utf-8") as fh:
        json.dump(spec, fh)
    cmd = ["taskset", "-c", cfg["cpus"][threads], cfg["rattle"], "run", "spec.json", "--json"]
    out = json.loads(subprocess.run(cmd, capture_output=True, text=True, cwd=cfg["work"], check=False).stdout)
    if not out["ok"]:
        raise RuntimeError(out["diagnostics"][0]["message"])
    return out


def sides_of(cfg, case):
    """Give the two inputs of a case, each with its start state after an equilibration with `cpu-f64`."""
    inputs, out = read(os.path.join(HERE, "inputs.json")), []
    for name, text in inputs["itp"].items():
        with open(os.path.join(cfg["work"], name), "w", encoding="utf-8") as fh:
            fh.write("\n".join(text) + "\n")
    for key in ("spec", "feature_spec"):
        spec = merge(inputs[case["input"]], merge(case.get("spec", {}), case.get(key, {})))
        include = [f if f in inputs["itp"] else os.path.join(HERE, "..", "..", "models", f) for f in spec["forcefield"]["include"]]
        spec["forcefield"]["include"] = include
        text = None
        if key == "spec" and "base_without" in case:
            with open(include[0], encoding="utf-8") as fh:
                text = without(fh.read(), case["base_without"])
        if key == "feature_spec" and "feature_types" in case:
            text, spec["system"]["components"] = many_types(spec, case["feature_types"])
        if text:
            spec["forcefield"]["include"] = [f"{key}.itp"]
            with open(os.path.join(cfg["work"], f"{key}.itp"), "w", encoding="utf-8") as fh:
                fh.write(text)
        state = f"{case['input']}_{key}.state"
        start = {"steps": 0, "equil_steps": 5000, "barostat": None}
        rattle(cfg, spec, "4", "cpu-f64", integrator=start, output={"write_final": state})
        for entry in ("density", "box", "mc_sweeps"):
            spec["system"].pop(entry, None)
        spec["system"]["structure"] = state
        out.append(spec)
    return out


def measure_inputs(cfg, case):
    """Give the rows of one case with inputs of `rattle`."""
    rows, specs = [], sides_of(cfg, case)
    for engine in case["engines"]:
        name, _, threads = engine.partition("@")
        threads, backend = threads or "1", name.replace("cluster", "cpu")
        time = lambda s, n: 1e6 * rattle(cfg, s, threads, backend, integrator={"steps": n, "equil_steps": 0}, output={"print_every": n})["wall_s"] / n  # noqa: E731
        count = [max(200, int(1e6 * SECONDS / time(s, 200)) // 200 * 200) for s in specs]
        runs = [[time(s, n) for s, n in zip(specs, count)] for _ in range(REPEATS)]
        base, feature = (min(r[k] for r in runs) for k in (0, 1))
        ratios = sorted(r[1] / r[0] for r in runs)
        rows.append({"engine": engine, "base_us": round(base, 2), "feature_us": round(feature, 2), "median_ratio": round(ratios[len(ratios) // 2], 4)})
        print(f"  {engine:<16} {base:10.2f} {feature:10.2f}  {rows[-1]['median_ratio']:.3f}", flush=True)
    return {"name": case["name"], "rows": rows}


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
            out.append((measure_inputs if "input" in case else measure)(cfg, case))
        os.makedirs(os.path.join(HERE, name, "results"), exist_ok=True)
        with open(os.path.join(HERE, name, "results", sys.argv[2] + ".json"), "w", encoding="utf-8") as fh:
            json.dump({"hardware": cfg["hardware"], "commit": cfg["commit"], "cases": out}, fh, indent=1)
            fh.write("\n")


if __name__ == "__main__":
    main()
