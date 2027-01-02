#!/usr/bin/env python3
"""Write the README of each feature, and the README of this folder, from `<feature>/results/NAME.json`. Usage: `report.py NAME...`.

Each name is a computer. If a feature has results from two of them, the last name is the correct one."""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINES = {"cluster-f32": "`cluster-f32`", "cluster-f64": "`cluster-f64`", "gpu": "`md_gpu`"}


def read(*path):
    """Give the contents of a JSON file."""
    with open(os.path.join(HERE, *path), encoding="utf-8") as fh:
        return json.load(fh)


def number(x):
    """Give a time in microseconds with 3 or 4 digits."""
    return f"{x:.1f}" if x < 1000 else f"{x:.0f}"


def change(ratio):
    """Give the change of the time in percent."""
    p = 100 * (ratio - 1)
    return f"{p:+.1f} %".replace("-", "−") if abs(p) < 10 else f"{p:+.0f} %".replace("-", "−")


def engine(name):
    """Give the name of the engine and the number of threads."""
    kind, _, threads = name.partition("@")
    if kind == "gpu":
        return ENGINES[kind] + f", {threads or 1} CPU thread{'s' if threads else ''}"
    return ENGINES[kind] + (f", {threads} thread{'s' if threads != '1' else ''}" if threads else "")


def table(case):
    """Give the table of one case."""
    sample = any("sample_us" in r for r in case["rows"])
    out = ["| Engine | Without (µs) | With (µs) | Change |" + (" One sample (µs) |" if sample else ""), "|---|---:|---:|---:|" + ("---:|" if sample else "")]
    for r in case["rows"]:
        if "error" in r:
            out.append(f"| {engine(r['engine'])} | – | – | – |" + (" – |" if sample else ""))
            continue
        out.append(f"| {engine(r['engine'])} | {number(r['base_us'])} | {number(r['feature_us'])} | {change(r['feature_us'] / r['base_us'])} |" + (f" {r['sample_us']:.0f} |" if sample else ""))
    return "\n".join(out)


def main():
    """Write all files."""
    index = {}
    for folder in sorted(d for d in os.listdir(HERE) if os.path.exists(os.path.join(HERE, d, "feature.json"))):
        name = [n for n in sys.argv[1:] if os.path.exists(os.path.join(HERE, folder, "results", n + ".json"))][-1]
        feature, result = read(folder, "feature.json"), read(folder, "results", name + ".json")
        text = f"# {feature['title']}\n\n{feature['text']}\n\nTime for each step on {result['hardware']}, best of 5 runs (commit `{result['commit']}`).\n"
        for case in result["cases"]:
            text += f"\n## {case['name']}\n\n{table(case)}\n"
        text += feature.get("notes", "") and "\n" + "\n".join(f"- {n}" for n in feature["notes"]) + "\n"
        text += f"\nCases: [`feature.json`](feature.json). Results: [`results/{name}.json`](results/{name}.json).\n"
        with open(os.path.join(HERE, folder, "README.md"), "w", encoding="utf-8") as fh:
            fh.write(text)
        cells = {}
        for case in result["cases"]:
            for r in case["rows"]:
                if "error" not in r:
                    cells.setdefault(r["engine"], []).append(r["feature_us"] / r["base_us"])
        def span(key):
            v = cells.get(key)
            return "–" if not v else change(v[0]) if len(v) == 1 else f"{change(min(v))} to {change(max(v))}"
        where = f"{result['hardware']} (commit `{result['commit']}`)"
        index.setdefault(where, []).append(f"| [{feature['title']}]({folder}/) | {span('cluster-f32@4')} | {span('cluster-f64@4')} | {span('gpu@4' if 'gpu@4' in cells else 'gpu')} |")
    text = """# Cost of each feature

Each folder has one feature, its cases, its results and a table. The tables below give the change of the time for each step. Two values are the smallest and the largest change of the cases.
"""
    for where, lines in index.items():
        text += f"\n## {where}\n\n| Feature | `cluster-f32`, 4 threads | `cluster-f64`, 4 threads | `md_gpu` |\n|---|---:|---:|---:|\n" + "\n".join(lines) + "\n"
    text += """
## Method

- **Method**: the runs with and without the feature alternate, and each time is the best of 5 runs. All other options have their default values.
- **Analysis**: the features with samples use one sample every 100 steps. `md_gpu` calculates the samples on the CPU, here with 4 threads, while the GPU continues with the subsequent steps. Thus the time for each step increases only by a part of the time of one sample.\n- **Stops**: `md_gpu` stops for each sample and each frame, to copy the state. This takes approximately 0.3 ms, or 3 µs for each step here.
- **Inputs of `rattle`**: some features are only in the program `rattle`. Their cases use `inputs.json`, and the engines `cpu-f32` and `cpu-f64` are `cluster-f32` and `cluster-f64`.
- **Reproduction**: `run.py CONFIG.json NAME` measures, and `report.py NAME...` writes all README files here.
"""
    with open(os.path.join(HERE, "README.md"), "w", encoding="utf-8") as fh:
        fh.write(text)


if __name__ == "__main__":
    main()
