#!/usr/bin/env python3
"""Examine the analysis during a simulation, the thermostat `csvr` and the `infretis` engine with all engines.

1. `tensor`: the pressure tensor of a slab against the energy at different box lengths, and its sum against the scalar pressure.
2. `bulk` and `rings`: if there is no surface, the pressures in all shells, rings and bins must be equal to the pressure of the box.
3. `slab`, `droplet` and `cylinder`: the integrals of the profiles, and the equations `dp_N/dr = 2 (p_T - p_N) / r` and `d(r p_R)/dr = p_phi`.
4. `csvr`: the mean and the variance of the kinetic energy.
5. `widom`: the mean of `exp(-dU / T)` from test insertions in a vapor against the virial coefficients.
6. `infretis`: simulations in the two directions of time (`tools/infretis/smoke_test.py`).
"""

import argparse
import concurrent.futures
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import tempfile

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPTS_DIR)
sys.path.insert(0, SCRIPTS_DIR)

import ci_check

ENGINES = {
    "nlist": ["--engine", "nlist"],
    "cluster-f64": ["--engine", "cluster-f64", "--threads", "1"],
    "cluster-f32": ["--engine", "cluster-f32", "--threads", "1"],
    "mixed": ["--engine", "cluster-f32", "--precision", "mixed", "--threads", "1"],
    "md_gpu": [],
    "md_gpu-pairs": ["--analysis-pairs", "gpu"],
}
TOL_EXACT, TOL_F64 = 1.0e-9, 5.0e-7
# The limit for the pair sums in `f32`. Each part has a rounding error.
TOL_PAIRS_F32 = 1.0e-6
# The limit for the engines with `f32` energies is relative to the energy, because the error is that of the `f32` energy.
# `W` is small near zero pressure. Thus the error relative to `W` is larger: approximately 1.3e-5 (CPU) and 2.6e-5 (GPU).
TOL_F32_ENERGY = 1.0e-7
# The largest `ln(L / L0)` and the number of intervals for the integral of the virial.
STRAIN, NODES = 0.02, 192
SPLINE = ["--potential", "lj-spline", "--equil", "0"]


def compile_all(tmp: str, gpu: bool, cuda: bool = False) -> dict[str, list[str]]:
    """Compile `md_sim`, `md_gpu`, and `md_cuda`. The result is the command for each engine."""
    md_rs, sim_rs = ci_check.stage_rust_sources(os.path.join(tmp, "src"), use_real_simd=False)
    flags = ["--edition=2024", "-C", "opt-level=3", "-C", "codegen-units=1", *ci_check.rustc_target_flags(), "-A", "warnings"]
    lib, sim, gpu_bin = (os.path.join(tmp, name) for name in ("libmd.rlib", "md_sim", "md_gpu"))
    subprocess.run(["rustc", *flags, "--crate-type=lib", "--crate-name=md", md_rs, "-o", lib], check=True)
    subprocess.run(["rustc", *flags, "--extern", f"md={lib}", sim_rs, "-o", sim], check=True)
    cmds = {name: [sim, *args] for name, args in ENGINES.items() if not name.startswith("md_gpu")}
    if gpu:
        spv, lib_gpu = os.path.join(tmp, "spv"), os.path.join(tmp, "libmd_gpu.rlib")
        os.mkdir(spv)
        shaders = os.path.join(ROOT, "gpu", "shaders")
        for name in sorted(os.listdir(shaders)):
            if name.endswith(".comp"):
                out = os.path.join(spv, name[:-5] + ".spv")
                subprocess.run(["glslc", "-O", "--target-env=vulkan1.1", os.path.join(shaders, name), "-o", out], check=True)
        src = os.path.join(ROOT, "gpu", "src")
        base = ["rustc", *flags, "--extern", f"md={lib}"]
        subprocess.run([*base, "--crate-type=lib", "--crate-name=md_gpu", os.path.join(src, "lib.rs"), "-o", lib_gpu, "-l", "vulkan"], check=True)
        subprocess.run([*base, "--extern", f"md_gpu={lib_gpu}", os.path.join(src, "main.rs"), "-o", gpu_bin, "-l", "vulkan"], check=True)
        cmds.update({name: [gpu_bin, "--spv-dir", spv, *args] for name, args in ENGINES.items() if name.startswith("md_gpu")})
    if cuda:
        lib_cuda, cuda_bin = os.path.join(tmp, "libmd_cuda.rlib"), os.path.join(tmp, "md_cuda")
        src = os.path.join(ROOT, "cuda", "src")
        base = ["rustc", *flags, "--extern", f"md={lib}"]
        subprocess.run([*base, "--crate-type=lib", "--crate-name=md_cuda", os.path.join(src, "lib.rs"), "-o", lib_cuda], check=True)
        subprocess.run([*base, "--extern", f"md_cuda={lib_cuda}", os.path.join(src, "main.rs"), "-o", cuda_bin], check=True)
        cmds["md_cuda"] = [cuda_bin]
    return cmds


def rows(cmd: list[str], args: list[str]) -> list[list[float]]:
    """Give the log rows of one simulation: step, time, KE, PE, E, T, P, and the subsequent columns."""
    res = subprocess.run([*cmd, *SPLINE, *args], capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"{cmd} {args}: {res.stderr}")
    return [[float(x) for x in line.split()[1:]] for line in res.stdout.splitlines() if line.startswith("NVE ")]


def analysis(cmd: list[str], args: list[str], out: str) -> dict:
    """Give the JSON file of the analysis of one simulation."""
    rows(cmd, [*args, "--analysis-out", out])
    with open(out, encoding="utf-8") as fh:
        return json.load(fh)


def scaled(state: str, out: str, factors: list[float]) -> None:
    """Write the state again with other box lengths, and with zero velocities. The positions move with the box."""
    with open(state, encoding="utf-8") as fh:
        head, *atoms = [line.split() for line in fh if line.strip()]
    sides, rest = ([float(x) for x in head[1:4]], head[4:]) if len(head) >= 12 else ([float(head[1])] * 3, head[2:])
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(" ".join([head[0], *(repr(s * f) for s, f in zip(sides, factors)), *rest]) + "\n")
        for a in atoms:
            fh.write(" ".join(repr(float(x) * f) for x, f in zip(a, factors)) + " 0 0 0 0 0 0\n")


def virial_integrals(cmd: list[str], tmp: str, state: str) -> list[float]:
    """Give the integral of `W_aa d ln(L_a)` from `-STRAIN` to `STRAIN` for each axis (`Simpson`).

    The integral is equal to the energy difference, also for a large value of `STRAIN`. A usual finite difference has an error
    of 1e-5, because `u''` has steps.
    """

    def value(axis: int, k: int) -> float:
        path = os.path.join(tmp, f"w{axis}-{k}")
        x = STRAIN * (2.0 * k / NODES - 1.0)
        scaled(state, path, [math.exp(x) if a == axis else 1.0 for a in range(3)])
        d = analysis(cmd, ["--load-state", path, "--steps", "0", "--sample-every", "1", "--pressure-tensor", "--kinetic", "full"], path + ".json")
        return d["pressure_tensor"]["P" + 2 * "xyz"[axis]][0] * math.prod(d["box"])

    weights = [1.0 if k in (0, NODES) else 4.0 if k % 2 == 1 else 2.0 for k in range(NODES + 1)]
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        w = [list(pool.map(lambda k, a=axis: value(a, k), range(NODES + 1))) for axis in range(3)]
    return [sum(a * b for a, b in zip(weights, v)) * 2.0 * STRAIN / NODES / 3.0 for v in w]


def check_tensor(name: str, cmd: list[str], tmp: str, state: str, work: list[float]) -> tuple[bool, str]:
    """Compare the energy differences of one engine with the integrals of `W_aa`, and the sum of the tensor with the scalar pressure."""
    error, energy, scale = 0.0, 1.0, max(abs(w) for w in work)
    for axis in range(3):
        u = []
        for x in (-STRAIN, STRAIN):
            path = os.path.join(tmp, f"u-{name}-{axis}-{x}")
            scaled(state, path, [math.exp(x) if a == axis else 1.0 for a in range(3)])
            u.append(rows(cmd, ["--load-state", path, "--steps", "0"])[0][3])
        error, energy = max(error, abs(u[1] - u[0] + work[axis])), abs(u[0])
    # The scalar pressure uses `T` with `3N - 3`. The tensor uses the sum of `m v^2`. The difference is `rho T / N`.
    row = rows(cmd, ["--load-state", state, "--steps", "0", "--pressure-tensor"])[0]
    with open(state, encoding="utf-8") as fh:
        head = fh.readline().split()
    volume = math.prod(float(x) for x in (head[1:4] if len(head) >= 12 else [head[1]] * 3))
    trace = abs(sum(row[-3:]) / 3.0 + row[5] / volume - row[6])
    good = trace < 1.0e-5 and (error / scale < TOL_F64 if name in ("nlist", "cluster-f64") else error / energy < TOL_F32_ENERGY)
    return good, f"energy against the integral of W: {error / scale:.1e} of W, {error / energy:.1e} of U, sum of the tensor {trace:.1e}"


def chi2(values: list[float], errors: list[float], want: float) -> tuple[float, float]:
    """The mean and the maximum of `((value - want) / error)^2`."""
    d = [((v - want) / e) ** 2 for v, e in zip(values, errors) if e > 0.0]
    return sum(d) / len(d), max(d)


def twice(check, name: str, cmd: list[str], tmp: str, seed: int) -> tuple[bool, str]:
    """Do a check again after an incorrect result, with a different seed and three times more steps.

    For correct code, approximately 1 of 50 simulations is more than the limit of chi2. Incorrect code gives an incorrect result the two times.
    """
    good, text = check(name, cmd, tmp, seed)
    if good:
        return good, text
    good, second = check(name, cmd, tmp, seed + 1000, 60000)
    return good, f"{second} (first seed: {text})"


def check_bulk(name: str, cmd: list[str], tmp: str, seed: int, steps: int = 20000) -> tuple[bool, str]:
    """Compare all profiles with the pressure of the box, for a box without a surface."""
    args = ["--cells", "7", "--density", "0.7", "--temp", "2.0", "--dt", "0.004", "--thermostat", "csvr", "--tau-t", "0.2", "--equil", "1000"]
    args += ["--seed", str(seed), "--steps", str(steps), "--print-every", str(steps), "--sample-every", "40", "--center", "box", "--pressure-tensor"]
    d = analysis(cmd, [*args, "--analyze-slab", "--dz", "0.5", "--analyze-sphere", "droplet", "--dr", "0.5"], os.path.join(tmp, f"bulk-{name}.json"))
    p, slab, shells = d["pressure_tensor"]["P"][0], d["slab"], d["sphere"]
    res = [chi2(t[k], t[k + "_se"], p) for t in (slab, shells) for k in ("pN", "pT")]
    volumes = [(i + 1) ** 3 - i**3 for i in range(len(shells["r"]))]
    mean = sum(v * (a + 2.0 * b) / 3.0 for v, a, b in zip(volumes, shells["pN"], shells["pT"])) / sum(volumes)
    exact = max(
        abs(statistics.fmean(slab["pN"]) - d["pressure_tensor"]["Pzz"][0]),
        abs(statistics.fmean(slab["pT"]) - 0.5 * (d["pressure_tensor"]["Pxx"][0] + d["pressure_tensor"]["Pyy"][0])),
    )
    good = max(r[0] for r in res) < 2.5 and max(r[1] for r in res) < 30.0 and abs(mean / p - 1.0) < 0.01 and exact < (TOL_PAIRS_F32 if name == "md_gpu-pairs" else TOL_EXACT)
    return good, f"P = {p:.3f}, shells {mean:.3f}, max chi2/n {max(r[0] for r in res):.2f}, slab integrals {exact:.1e}"


def check_rings(name: str, cmd: list[str], tmp: str, seed: int, steps: int = 20000) -> tuple[bool, str]:
    """Compare the profiles around an axis with the pressure of the box, for a box without a surface."""
    args = ["--cells", "7", "--density", "0.7", "--temp", "2.0", "--dt", "0.004", "--thermostat", "csvr", "--tau-t", "0.2", "--equil", "1000"]
    args += ["--seed", str(seed), "--steps", str(steps), "--print-every", str(steps), "--sample-every", "40", "--center", "box", "--pressure-tensor"]
    d = analysis(cmd, [*args, "--analyze-cylinder", "liquid", "--dr", "0.5"], os.path.join(tmp, f"rings-{name}.json"))
    p, rings = d["pressure_tensor"]["P"][0], d["cylinder"]
    res = [chi2(rings[k], rings[k + "_se"], p) for k in ("pR", "pPhi", "pZ")]
    mean = sum((2 * i + 1) * sum(rings[k][i] for k in ("pR", "pPhi", "pZ")) / 3.0 for i in range(len(rings["r"]))) / len(rings["r"]) ** 2
    good = max(r[0] for r in res) < 2.5 and max(r[1] for r in res) < 30.0 and abs(mean / p - 1.0) < 0.01
    return good, f"P = {p:.3f}, rings {mean:.3f}, max chi2/n {max(r[0] for r in res):.2f}"


def check_cylinder(tmp: str, cmd: list[str], steps: int = 100000) -> tuple[bool, str]:
    """Compare `d(r p_R)/dr` with `p_phi` in a cylinder, and its tension from the pressures with that from the integral.

    With a result out of the limits, a longer simulation starts one time.
    """
    args = ["--cells", "8", "--density", "0.75", "--box", "28,28,0", "--temp", "0.7", "--dt", "0.005", "--thermostat", "csvr", "--threads", "4"]
    state = os.path.join(tmp, "cylinder.state")
    rows(cmd, [*args, "--steps", "30000", "--print-every", "30000", "--dump-final", state])
    args = ["--load-state", state, *args[6:], "--steps", str(steps), "--print-every", str(steps), "--sample-every", "50"]
    s = analysis(cmd, [*args, "--analyze-cylinder", "liquid", "--dr", "0.25"], os.path.join(tmp, "cylinder.json"))["cylinder"]
    # The errors of adjacent edges have a correlation. Thus the limit is not that of a usual chi2.
    balance = chi2(s["balance"][4:], s["balance_se"][4:], 0.0)[0]
    pressures, integral = s["gamma_dp"][0], s["gamma_integral"]
    good = balance < 2.5 and 0.15 < pressures < 0.33 and abs(integral[0] - pressures) < 0.05 + 4.0 * integral[1]
    text = f"balance chi2/n {balance:.2f}, R_e = {s['R_e'][0]:.2f}, delta_p R_e = {pressures:.3f}, integral {integral[0]:.3f}"
    if not good and steps == 100000:
        good, new = check_cylinder(tmp, cmd, 3 * steps)
        return good, f"{new} (first simulation: {text})"
    return good, text


def check_widom(tmp: str, cmd: list[str]) -> tuple[bool, str]:
    """Compare `-ln <exp(-dU / T)>` in a vapor at T* = 1 with `2 B2 rho + 3/2 B3 rho^2`."""
    # The coefficients of the Lennard-Jones/spline potential at T* = 1, from numerical integrals.
    b2, b3 = -2.93261, 3.4064
    args = ["--cells", "6", "--density", "0.02", "--temp", "1.0", "--dt", "0.004", "--thermostat", "csvr", "--tau-t", "0.5", "--steps", "40000"]
    args += ["--print-every", "40000", "--sample-every", "40", "--widom", "2000", "--widom-temp", "1.0"]
    d = analysis(cmd, args, os.path.join(tmp, "widom.json"))
    rho = d["atoms"] / math.prod(d["box"])
    value, error = d["widom"]["boltzmann"]
    got, error, want = -math.log(value), error / value, 2.0 * b2 * rho + 1.5 * b3 * rho**2
    # The error of this equation is approximately `4/3 B4 rho^3`, and `B4` is approximately 10.
    return abs(got - want) < 4.0 * error + 2.0e-4 and error < 2.0e-3, f"-ln W = {got:.5f} +- {error:.5f}, virial equation {want:.5f}"


def check_droplet(tmp: str, cmd: list[str], steps: int = 100000) -> tuple[bool, str]:
    """Compare `dp_N/dr` with `2 (p_T - p_N) / r` in a droplet, and examine the pressure difference.

    The standard error of `delta_p R_e / 2` in one simulation is 0.03. Thus approximately 1 of 100 correct simulations is out of the
    limits. With such a result, a longer simulation starts one time.
    """
    args = ["--cells", "8", "--density", "0.75", "--box", "26,26,26", "--temp", "0.7", "--dt", "0.005", "--thermostat", "csvr", "--threads", "4"]
    state = os.path.join(tmp, "droplet.state")
    rows(cmd, [*args, "--steps", "30000", "--print-every", "30000", "--dump-final", state])
    args = ["--load-state", state, *args[6:], "--steps", str(steps), "--print-every", str(steps), "--sample-every", "50"]
    s = analysis(cmd, [*args, "--analyze-sphere", "droplet", "--dr", "0.25"], os.path.join(tmp, "droplet.json"))["sphere"]
    r, n, t, en, et = (s[k] for k in ("r", "pN", "pT", "pN_se", "pT_se"))
    h, d = r[1] - r[0], []
    for i in range(4, len(r) - 1):
        error = ((en[i + 1] ** 2 + en[i - 1] ** 2) / (4 * h * h) + (2.0 / r[i]) ** 2 * (en[i] ** 2 + et[i] ** 2)) ** 0.5
        d.append((((n[i + 1] - n[i - 1]) / (2 * h) - 2.0 / r[i] * (t[i] - n[i])) / error) ** 2)
    laplace = 0.5 * s["delta_p"][0] * s["R_e"][0]
    good = sum(d) / len(d) < 2.0 and 0.15 < laplace < 0.33
    text = f"balance chi2/n {sum(d) / len(d):.2f}, R_e = {s['R_e'][0]:.2f}, delta_p R_e / 2 = {laplace:.3f}"
    if not good and steps == 100000:
        good, new = check_droplet(tmp, cmd, 3 * steps)
        return good, f"{new} (first simulation: {text})"
    return good, text


def check_csvr(name: str, cmd: list[str], seed: int) -> tuple[bool, str]:
    """Compare the distribution of the kinetic energy with the canonical distribution."""
    args = ["--cells", "5", "--density", "0.7", "--temp", "2.0", "--dt", "0.004", "--thermostat", "csvr", "--tau-t", "0.05", "--equil", "1000"]
    log = rows(cmd, [*args, "--seed", str(seed), "--steps", "120000", "--print-every", "20"])[100:]
    ke, blocks = [r[2] for r in log], 25
    n_dof, size = 3 * 500 - 3, len(ke) // blocks
    means = [statistics.fmean(ke[i * size : (i + 1) * size]) for i in range(blocks)]
    dev = (statistics.fmean(ke) / n_dof - 1.0) / (statistics.stdev(means) / blocks**0.5 / n_dof)
    ratio = statistics.pvariance(ke) / statistics.fmean(ke) ** 2 * n_dof / 2.0
    drift = abs(log[-1][-1] / log[0][-1] - 1.0)
    return abs(dev) < 4.0 and abs(ratio - 1.0) < 0.1, f"<T> {dev:+.1f} SE from 2.0, variance ratio {ratio:.3f}, change of E - Q {drift:.1e}"


def main() -> None:
    """Compile, and do all checks with 4 simulations at the same time."""
    parser = argparse.ArgumentParser(description="Examine the analysis, the thermostat and the infretis engine.")
    parser.add_argument("--skip-gpu", action="store_true", help="Omit md_gpu")
    parser.add_argument("--skip-infretis", action="store_true", help="Omit the infretis stage")
    args = parser.parse_args()
    python = os.environ.get("INFRETIS_PYTHON") or os.path.join(ROOT, ".tools", "infretis-env", "bin", "python")
    if not args.skip_infretis and not os.path.exists(python):
        raise RuntimeError("infretis not found; run scripts/setup_env.py or use --skip-infretis")
    failed = False
    with tempfile.TemporaryDirectory(prefix="rattle_analysis_") as tmp:
        cmds = compile_all(tmp, gpu=not args.skip_gpu and shutil.which("glslc") is not None)
        if "md_gpu" not in cmds:
            print("  NOTE: md_gpu is not in this check")
        sim = cmds["cluster-f64"][0]
        state = os.path.join(tmp, "slab.state")
        start = ["--potential", "lj-spline", "--cells", "8", "--density", "0.9", "--temp", "1.0", "--box", "0,0,40", "--equil", "300"]
        subprocess.run([sim, *start, "--steps", "0", "--dump-state", state], check=True, stdout=subprocess.DEVNULL)
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            work = virial_integrals(cmds["cluster-f64"], tmp, state)
            jobs = {}
            for i, (name, cmd) in enumerate(cmds.items()):
                jobs[f"tensor {name}"] = pool.submit(check_tensor, name, cmd, tmp, state, work)
                jobs[f"bulk {name}"] = pool.submit(twice, check_bulk, name, cmd, tmp, 11 + i)
                if name in ("cluster-f64", "md_gpu", "md_gpu-pairs"):
                    jobs[f"rings {name}"] = pool.submit(twice, check_rings, name, cmd, tmp, 31 + i)
                if name not in ("nlist", "md_gpu-pairs"):
                    jobs[f"csvr {name}"] = pool.submit(check_csvr, name, cmd, 21 + i)
            results = {key: job.result() for key, job in jobs.items()}
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            jobs = {name: pool.submit(check, tmp, [sim, "--engine", "cluster-f32"]) for name, check in (("droplet", check_droplet), ("cylinder", check_cylinder), ("widom", check_widom))}
            results.update({f"{name} cluster-f32": job.result() for name, job in jobs.items()})
        for key in sorted(results):
            good, text = results[key]
            failed |= not good
            print(f"  {key:<21} {text}: {'PASS' if good else 'FAIL'}")
        if args.skip_infretis:
            print("  NOTE: infretis is not in this check")
        else:
            subprocess.run([python, os.path.join(ROOT, "tools", "infretis", "smoke_test.py"), sim], check=True)
    if failed:
        raise SystemExit("Analysis gate failed")
    print("  Analysis gate: OK")


if __name__ == "__main__":
    main()
