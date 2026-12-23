#!/usr/bin/env python3
"""Put the results of gpu_bench.py (gpu/*.jsonl) into data.json "gpu_compare" (the input of make_figures.py)."""
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
MASTER = os.path.join(HERE, "..")
# Per machine: CPU, GPU, GPU driver, CUDA of the GROMACS and LAMMPS builds (258V: SYCL, no CUDA).
HW = {"258V": ("Core Ultra 7 258V", "Arc 140V", "Mesa 26.3.1 (Vulkan), compute-runtime 26.44.40734.8 (SYCL)", None),
      "12600K": ("Core i5-12600K", "RTX 3060 Ti", "620.85.02", "13.5"),
      "275HX": ("Core Ultra 9 275HX", "RTX 5090 Laptop GPU", "620.85.02", "13.5"),
      "285": ("Core Ultra 9 285", "RTX 5070", "580.196.07", "13.0")}
ATOMS = {"lj": 4000, "spce": 3000, "spcfw": 3000}
ROWS = [["rattle-vulkan", "rattle Vulkan, f32"],
        ["gromacs-vv", "GROMACS mixed, md-vv"],
        ["gromacs-lf", "GROMACS mixed, md, update on GPU"],
        ["gromacs-vv-nstlist10", "GROMACS mixed, md-vv, nstlist 10"],
        ["gromacs-lf-nstlist10", "GROMACS mixed, md, update on GPU, nstlist 10"],
        ["openmm-single", "OpenMM single"],
        ["openmm-mixed", "OpenMM mixed"],
        ["lammps-kokkos", "LAMMPS KOKKOS, double"],
        ["lammps-gpu", "LAMMPS GPU package, mixed"]]


def drift_fit(d, natoms=3000):
    """Slope (least squares) and random-walk coefficient D: fit of c + D tau to the mean square of E(t + tau) - E(t)
    at tau = T/64, T/32, T/16, T/8. Standard error of the slope: sqrt(6 D / (5 T))."""
    t, e = d["t_ps"], d["etot"]
    n, T, h = len(t), t[-1] - t[0], t[1] - t[0]
    tm, em = sum(t) / n, sum(e) / n
    slope = sum((a - tm) * (b - em) for a, b in zip(t, e)) / sum((a - tm) ** 2 for a in t)
    xs, ys = [], []
    for tau in (T / 64, T / 32, T / 16, T / 8):
        k = max(1, round(tau / h))
        xs.append(k * h)
        ys.append(sum((e[i + k] - e[i]) ** 2 for i in range(n - k)) / (n - k))
    xm, ym = sum(xs) / 4, sum(ys) / 4
    D = sum((a - xm) * (b - ym) for a, b in zip(xs, ys)) / sum((a - xm) ** 2 for a in xs)
    se = (6 * max(D, 0.0) / (5 * T)) ** 0.5
    return {"T_ps": round(T, 1), "slope_box_per_ns": round(slope * 1000, 1), "se_box_per_ns": round(se * 1000, 1),
            "slope_atom_per_ps": float(f"{slope / natoms:.3g}"), "se_atom_per_ps": float(f"{se / natoms:.2g}"),
            "D": float(f"{D:.3g}")}


def main():
    path = os.path.join(MASTER, "data.json")
    D = json.load(open(path))
    G = {"note": ("benchmarks/master/tools/gpu_bench.py: NVE, the same states, cut-offs, PME grid (32, 64, 96 for 1x, 2x, "
                  "3x) and alpha for all engines; one host thread on one P-core; MD loop time only, best of 3, "
                  "microseconds per step. Keys of speed: engine -> system_size -> time, size 1x, 2x or 3x (atoms: "
                  "size^3 times 4000 LJ or 3000 SPC/E). GROMACS 2026.3 (CUDA build, mixed precision; GROMACS has no "
                  "double precision on GPUs), OpenMM 8.6.1 CUDA, LAMMPS 22Jul2025 (KOKKOS with Kokkos 4.7.02 and "
                  "cuFFT; GPU package with FFTW3 and PPPM 'diff ik', because pppm/gpu has no 'diff ad'). GROMACS "
                  "md-vv: the update stays on the CPU; md: leap-frog with -update gpu and CUDA graphs. GROMACS "
                  "nstlist 100 with dynamic pruning is the GPU default of mdrun; nstlist 10 is the pair list of the "
                  "CPU runs. memory: peak host RSS (MB) and peak GPU memory of the process (nvidia-smi, MB, with "
                  "the CUDA or Vulkan context). 258V: GROMACS SYCL build (oneAPI 2026.3, MKL FFT, cluster size 8, no graphs); "
                  "SPC/E 2x and 3x with tools/gromacs-sycl-pme.patch, because the usual build stops with a lost device; "
                  "'pairs': rattle and GROMACS md one after the other, 5 times."),
         "rows": ROWS, "atoms_1x": ATOMS, "machines": {}}
    for f in sorted(glob.glob(os.path.join(MASTER, "gpu", "*.jsonl"))):
        for line in open(f):
            r = json.loads(line)
            m = G["machines"].setdefault(r["machine"], {"cpu": HW[r["machine"]][0], "gpu": HW[r["machine"]][1],
                                                         "driver": HW[r["machine"]][2], "cuda": HW[r["machine"]][3],
                                                         "speed": {}, "memory": {}, "notes": {}, "drift": {}})
            key = f"{r.get('system')}_{r.get('m')}x"
            if r["kind"] == "speed" and "us_per_step" in r:
                m["speed"].setdefault(r["engine"], {})[key] = round(r["us_per_step"], 2)
                if r.get("note") and r["engine"].startswith("gromacs"):
                    m["notes"].setdefault(r["engine"], {})[key] = r["note"]
            elif r["kind"] == "memory" and "rss_MB" in r:
                m["memory"].setdefault(r["engine"], {})[key] = [r["rss_MB"], r.get("gpu_MB")]
            elif r["kind"] == "drift":
                ef = os.path.join(MASTER, "gpu", f"{r['machine'].lower()}_gromacs_vv_spce_energy.json")
                if os.path.exists(ef):
                    m["drift"] = {"engine": "GROMACS mixed, md-vv, -nb gpu -pme gpu", "dt_fs": 2, "steps": r["steps"],
                                  "every": r["every"], **drift_fit(json.load(open(ef)))}
    G["machines"]["258V"]["pairs"] = json.load(open(os.path.join(MASTER, "gpu", "258v_pairs.json")))
    D["gpu_compare"] = G
    json.dump(D, open(path, "w"), indent=1, ensure_ascii=False)
    for k, m in G["machines"].items():
        print(k, {kk: len(v) for kk, v in m.items() if isinstance(v, dict)})


if __name__ == "__main__":
    main()
