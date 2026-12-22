#!/usr/bin/env python3
"""Put the results of speed_bench.py (speed/*.jsonl) into data.json "speed" (the input of make_figures.py)."""
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
MASTER = os.path.join(HERE, "..")
HW = {"258V": ("Core Ultra 7 258V", "Arc 140V"), "12600K": ("Core i5-12600K", "RTX 3060 Ti"),
      "275HX": ("Core Ultra 9 275HX", "RTX 5090 Laptop GPU"), "285": ("Core Ultra 9 285", "RTX 5070")}
GPU_ROWS = {"rattle Vulkan", "OpenMM GPU single", "OpenMM GPU mixed", "OpenMM GPU double", "HOOMD-blue GPU"}


def main():
    path = os.path.join(MASTER, "data.json")
    D = json.load(open(path))
    sp = D["speed"]
    sp["note"] = ("benchmarks/master/tools/speed_bench.py on each machine: the same start states (states/), steps and "
                  "settings. MD loop time only (no set-up), best of 3, microseconds per step. CPU rows: 1 and 4 "
                  "threads, one thread on each P-core (ESPResSo: MPI ranks); GPU rows: one host thread. "
                  "Keys: row -> system -> threads -> time.")
    sp["machines"] = {}
    for f in sorted(glob.glob(os.path.join(MASTER, "speed", "*.jsonl"))):
        for line in open(f):
            r = json.loads(line)
            if "us_per_step" not in r:
                continue
            m = sp["machines"].setdefault(r["machine"], {"cpu": HW[r["machine"]][0], "gpu": HW[r["machine"]][1],
                                                         "cpu_rows": {}, "gpu_rows": {}, "platform": {}})
            kind = "gpu_rows" if r["row"] in GPU_ROWS else "cpu_rows"
            if kind == "gpu_rows":
                m[kind].setdefault(r["row"], {})[r["bench"]] = r["us_per_step"]  # the last result counts
            else:
                m[kind].setdefault(r["row"], {}).setdefault(r["bench"], {})[str(r["threads"])] = r["us_per_step"]
            if "note" in r:
                m.setdefault("row_notes", {})[r["row"]] = {"note": r["note"]}
            if "paired_f32_us_per_step" in r:
                m["row_notes"][r["row"]].setdefault("paired_f32", {}).setdefault(r["bench"], {})[str(r["threads"])] = \
                    r["paired_f32_us_per_step"]
            if "platform" in r and r["row"].startswith("OpenMM GPU"):
                m["platform"]["OpenMM GPU"] = r["platform"]
    for f in sorted(glob.glob(os.path.join(HERE, "machines", "*.json"))):
        c = json.load(open(f))
        if c.get("failed_rows") and c["machine"] in sp["machines"]:
            sp["machines"][c["machine"]]["failed_rows"] = c["failed_rows"]
    json.dump(D, open(path, "w"), indent=1, ensure_ascii=False)
    for k, m in sp["machines"].items():
        print(k, {kk: len(v) for kk, v in m.items() if kk.endswith("rows")})


if __name__ == "__main__":
    main()
