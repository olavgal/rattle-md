#!/usr/bin/env python3
"""Put the stress tests (stress/<machine>/, from tools/stress/*.sh) into data.json "stress_tests".

Input files: cpu_<case>.jsonl and gpu_<case>.jsonl (speed_bench.py and gpu_bench.py), lists.txt (steps for each list),
skins.txt and hotskins.txt (time against the list buffer), narrow.txt (steps for each list), list_check.txt, slab_speed.jsonl, slab_gamma.json, drift.json ({run: {"t_ps", "etot"}}).
"""
import collections
import glob
import json
import os
import re

from gpu_import import drift_fit

HERE = os.path.dirname(os.path.abspath(__file__))
MASTER = os.path.join(HERE, "..")
CASES = {"cold": "SPC/E, 238 K, 0.985 g/cm3, 3000 atoms", "ctrl_spce": "SPC/E, 299 K, 0.997 g/cm3, 3000 atoms",
         "hot4k": "LJ, T* = 3.98, rho* = 0.85, 4000 atoms", "ctrl_lj4k": "LJ, T* = 2.0, rho* = 0.7, 4000 atoms",
         "hot32k": "LJ, T* = 4.00, rho* = 0.85, 32000 atoms", "ctrl_lj32k": "LJ, T* = 2.0, rho* = 0.7, 32000 atoms"}


def read_speed(d):
    out = {c: {"cpu": {}, "gpu": {}} for c in CASES}
    for f in sorted(glob.glob(os.path.join(d, "?pu_*.jsonl"))):
        kind, case = re.search(r"([cg]pu)_(.+)\.jsonl$", f).groups()
        auto = case.endswith("_auto")
        case = case.removesuffix("_auto")
        for line in open(f):
            r = json.loads(line)
            assert "us_per_step" in r, (f, r)
            if kind == "gpu":
                out[case]["gpu"][r["engine"]] = {"us_per_step": round(r["us_per_step"], 2), "note": r.get("note", "")}
            else:
                row = r["row"] + (", own buffer" if auto else "")
                e = out[case]["cpu"].setdefault(row, {})
                e[str(r["threads"])] = r["us_per_step"]
                e.setdefault("spread_percent", {})[str(r["threads"])] = round(100 * (max(r["all"]) / min(r["all"]) - 1), 1)
    return out


def read_lists(d):
    out = {}
    for line in open(os.path.join(d, "lists.txt")):
        w = line.split()
        if w[0] == "cpu":
            n, outer, prune = [int(x) for x in re.search(r"steps=(\d+) .*outer_rebuilds=(\d+) inner_prunes=(\d+)", line).groups()]
            e = {"steps_per_outer_list": round(n / outer, 1), "steps_per_prune": round(n / prune, 1)}
            out.setdefault(w[1], {})[w[2]] = e
        else:
            skin, check, n, lists, err = re.search(
                r"skin=([0-9.]+) nstlist=(\d+) .*: (\d+) steps, (\d+) new lists, (\d+) errors", line).groups()
            out.setdefault(w[1], {})["gpu"] = {"skin": float(skin), "steps_between_checks": int(check),
                                               "steps_per_list": round(int(n) / int(lists), 1), "errors": int(err)}
    return out


def read_skins(d):
    best = collections.defaultdict(list)
    for line in open(os.path.join(d, "skins.txt")):
        w = line.split()
        if len(w) == 5:  # No time: md_gpu stopped, because an atom moved more than the buffer permits.
            best[f"{w[0]} {w[1]}", f"{w[2]} {w[3]}"] = []
            continue
        dev, case, a, b, _, wall = w
        n = 2000 if dev == "cpu" else 5000 if case.endswith("_1") else 10000
        best[f"{dev} {case}", f"{a} {b}"].append(1e6 * float(wall) / n)
    hot = os.path.join(d, "hotskins.txt")  # Optional: from tools/stress/extra.sh.
    for line in open(hot) if os.path.exists(hot) else []:
        w = line.split()
        wall = float(re.search(r"wall_s=([0-9.]+)", line).group(1))
        assert " 0 errors" in line, line
        best[f"gpu {w[1]}, more steps", f"{w[2]} {w[3]}"].append(1e6 * wall / 10000)
    out = {}
    for (k, v), t in best.items():
        out.setdefault(k, {})[v] = round(min(t), 2) if t else "stopped: the buffer is too small"
    return out


def read_narrow(d):
    """Steps for each list against the buffer: cpu (outer buffer, inner buffer: outer list, prune), gpu (buffer, check: list)."""
    out = {}
    for line in open(os.path.join(d, "narrow.txt")):
        dev, case, a, b, *n = line.split()
        out.setdefault(f"{dev} {case}", {})[f"{a} {b}"] = [float(x) for x in n]
    return out


def read_checks(d):
    out = []
    for line in open(os.path.join(d, "list_check.txt")):
        if line.startswith("CPU"):
            w = line.split()
            kv = dict(x.split("=") for x in w if "=" in x)
            out.append({"system": w[3], "engine": f"cluster-{w[4]}", **{k: int(v) for k, v in kv.items()}})
        else:
            n = re.search(r"CHECK (\d+) .*?(\d+) items: (\d+) .*?(\d+) list entries, (\d+) missed, (\d+) double, .*?(\d+) new", line)
            keys = ("states", "items", "pairs", "entries", "missed", "double", "new_lists")
            out.append({"system": line.split()[1], "engine": "md_gpu", "list_too_small": 0,
                        **dict(zip(keys, map(int, n.groups())))})
    assert all(c["missed"] == 0 and c["double"] == 0 and not c.get("not_a_pair") for c in out)
    return out


def read_drift(d):
    runs = json.load(open(os.path.join(d, "drift.json")))
    fits = {k: dict(v["fit"], mean_T=v["mean_T"]) for k, v in runs.items()}
    mean = {}
    for eng in ("f32", "mixed", "gpu"):
        for case in ("cold", "ctrl"):
            r = [fits[f"{eng}_{case}_{i}"] for i in (1, 2, 3)]
            s = [x["slope_atom_per_ps"] for x in r]
            m = sum(s) / 3
            scatter = (sum((x - m) ** 2 for x in s) / 2 / 3) ** 0.5
            walk = sum(x["se_atom_per_ps"] ** 2 for x in r) ** 0.5 / 3
            mean[f"{eng}_{case}"] = {"slope": float(f"{m:.3g}"), "se": float(f"{max(scatter, walk):.2g}"),
                                     "D": float(f"{sum(x['D'] for x in r) / 3:.3g}"),
                                     "mean_T": round(sum(x["mean_T"] for x in r) / 3, 1)}
    return {"runs": fits, "mean_of_3": mean}


def read_slab(d):
    """Water slabs: the speed (tools/stress/slab.py), the parts of the GPU step, and the surface tension against GROMACS."""
    out = {"speed": {}, "gpu_parts": {}}
    for line in open(os.path.join(d, "slab_speed.jsonl")):
        r = json.loads(line)
        assert "us_per_step" in r, r
        e = out["speed"].setdefault(r["system"], {}).setdefault(r["row"], {})
        e[str(r["threads"]) if r["threads"] else "gpu"] = r["us_per_step"]
        if r["row"] == "rattle GPU":
            n, lists, errors = re.search(r": (\d+) steps, (\d+) new lists, (\d+) errors", r["note"]).groups()
            e.update(steps_per_list=round(int(n) / int(lists), 1), errors=int(errors))
        if r["row"] == "rattle GPU, profile":
            out["gpu_parts"][r["system"]] = {k.strip(): float(v) for k, v in re.findall(r"(?m)^# (.+?)  +([0-9.]+) +[0-9.]+% ", r["note"])}
    g = json.load(open(os.path.join(d, "slab_gamma.json")))
    out["tension"] = {"note": g["note"]}
    for k in ("rattle", "gromacs"):
        for q in ("Pxx", "Pyy", "Pzz", "gamma"):
            x = [r[q][0] for r in g[k]]
            m = sum(x) / len(x)
            se = (sum((v - m) ** 2 for v in x) / (len(x) - 1) / len(x)) ** 0.5
            out["tension"].setdefault(k, {})[q] = [round(m, 2), round(se, 2)]
        out["tension"][k]["T_half"] = round(sum(r["T_half"] for r in g[k]) / len(g[k]), 2)
    return out


def pack_drift(src, dst):
    """The text output of the 2 ns runs -> drift.json: the fit to all energies, and one energy each 10 ps."""
    out = {}
    for f in sorted(glob.glob(os.path.join(src, "*_*_?.txt"))):
        t, e, temp = [], [], []
        for line in open(f):
            if line.startswith("NVE "):
                w = line.split()
                t.append(float(w[2]))
                e.append(float(w[5]))
                temp.append(float(w[6]))
        assert abs(t[-1] - 2000.0) < 1e-6, (f, t[-1])
        out[os.path.basename(f)[:-4]] = {"fit": drift_fit({"t_ps": t, "etot": e}), "mean_T": round(sum(temp) / len(temp), 2),
                                         "t_ps": t[::10], "etot": e[::10]}
    json.dump(out, open(dst, "w"))


def main():
    path = os.path.join(MASTER, "data.json")
    D = json.load(open(path))
    R = {"note": ("tools/stress/*.sh on the 285 (RTX 5070): the settings of the main benchmark at other state points. Speed: "
                  "microseconds per step, MD loop only, best of 3. 'own buffer': GROMACS nstlist 10 with "
                  "verlet-buffer-tolerance 0.005 (the default, not an exact list); without it: the fixed buffer of the main "
                  "benchmark. ctrl: the state points of the main benchmark with the same programs. Drift: 3 runs of 2 ns, "
                  "2 fs, kJ/mol/ps per atom."),
         "cases": CASES, "slab": "SPC/E in a box of 1 x 1 x 3 with 3000 (s3k) and 24000 atoms (s24k), 300 K",
         "salt_water_2M_NaCl_madrid2019_tip4p2005": None, "machines": {}}
    for d in sorted(glob.glob(os.path.join(MASTER, "stress", "*"))):
        R["machines"][os.path.basename(d)] = {"speed": read_speed(d), "lists": read_lists(d), "buffers": read_skins(d),
                                              "steps_per_list_against_buffer": read_narrow(d),
                                              "list_check": read_checks(d), "drift": read_drift(d), "slab": read_slab(d)}
    D["stress_tests"] = R
    text = json.dumps(D, indent=1, ensure_ascii=False)
    open(path, "w").write(text + "\n")
    print(json.dumps(R["machines"]["285"]["drift"]["mean_of_3"], indent=1))


if __name__ == "__main__":
    main()
