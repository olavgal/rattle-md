#!/usr/bin/env python3
"""Examine the `rattle` CLI, standard file formats, `.itp` models, GPU `TYPED_LJ`, and Python package."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))

from ci_cli_inputs import check_inputs  # noqa: E402
from ci_gromacs_topologies import check_topologies  # noqa: E402
from ci_input_sensitivity import check_sensitivity  # noqa: E402
from ci_laws import check_laws  # noqa: E402
from ci_random_systems import CPU, KNOWN, check_systems  # noqa: E402
from ci_size_limits import check_sizes, check_sources  # noqa: E402
from ci_thermodynamics import check_thermodynamics  # noqa: E402
from gpu_devices import has_cuda_gpu, has_vulkan_gpu  # noqa: E402

from rattle_md import (  # noqa: E402
    CSVR,
    Electrostatics,
    PairOverride,
    Simulation,
    Species,
    available_models,
    build_rattle,
    convert_structure,
    read_gro,
    read_pdb,
    read_xyz,
    schema,
)


def rel_err(a: float, b: float) -> float:
    return abs(a - b) / max(abs(b), 1.0)


def parse_md_sim_step0(stdout: str) -> tuple[float, float, float]:
    """Read step-0 `(KE, PE, Etot)` values from `md_sim` output."""
    for line in stdout.splitlines():
        cols = line.split()
        if len(cols) >= 7 and cols[0] == "NVE" and cols[1] == "0":
            return float(cols[3]), float(cols[4]), float(cols[5])
    raise RuntimeError(f"could not find step-0 NVE row in md_sim output:\n{stdout[:600]}")


def direct_lj_pe_virial(
    positions: list[tuple[float, float, float]],
    types: list[int],
    box: tuple[float, float, float],
    pair_params: dict[tuple[int, int], tuple[float, float]],
    cutoff: float,
) -> tuple[float, float]:
    """Calculate `O(N^2)` Lennard-Jones energy and virial with cutoff offset."""
    n = len(positions)
    rc2 = cutoff * cutoff
    pe = 0.0
    vir = 0.0
    for i in range(n):
        xi, yi, zi = positions[i]
        ti = types[i]
        for j in range(i + 1, n):
            dx = xi - positions[j][0]
            dy = yi - positions[j][1]
            dz = zi - positions[j][2]
            dx -= box[0] * round(dx / box[0])
            dy -= box[1] * round(dy / box[1])
            dz -= box[2] * round(dz / box[2])
            r2 = dx * dx + dy * dy + dz * dz
            if r2 < rc2:
                tj = types[j]
                sig, eps = pair_params[(min(ti, tj), max(ti, tj))]
                if eps <= 0.0 or sig <= 0.0:
                    continue
                s2 = sig * sig
                inv_r2 = 1.0 / r2
                sr2 = s2 * inv_r2
                sr6 = sr2 * sr2 * sr2
                sr12 = sr6 * sr6
                sc2 = s2 / rc2
                sc6 = sc2 * sc2 * sc2
                vshift = 4.0 * eps * (sc6 * sc6 - sc6)
                pe += 4.0 * eps * (sr12 - sr6) - vshift
                vir += 24.0 * eps * (2.0 * sr12 - sr6)
    return pe, vir


def read_state_coords(path: Path) -> tuple[tuple[float, float, float], list[tuple[float, float, float]]]:
    lines = [l.strip() for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    hdr = lines[0].split()
    n = int(hdr[0])
    box_tok = hdr[1]
    if "x" in box_tok:
        bx, by, bz = (float(x) for x in box_tok.split("x"))
    else:
        b = float(box_tok)
        bx, by, bz = b, b, b
    pos = []
    for line in lines[1 : 1 + n]:
        c = line.split()
        pos.append((float(c[0]), float(c[1]), float(c[2])))
    return (bx, by, bz), pos


def build_md_sim(build_dir: Path) -> Path:
    libmd = build_dir / "libmd.rlib"
    sim_rs = build_dir / "stage_md" / "sim" / "src" / "main.rs"
    md_sim = build_dir / "md_sim"
    subprocess.run(
        [
            "rustc",
            "--edition=2024",
            "-C",
            "opt-level=3",
            "-A",
            "unused_labels",
            "--extern",
            f"md={libmd}",
            str(sim_rs),
            "-o",
            str(md_sim),
        ],
        check=True,
    )
    return md_sim


def main() -> int:
    tmp_dir = Path(tempfile.mkdtemp(prefix="rattle_gen_test_"))
    try:
        gpu_compiled = False
        try:
            rattle_bin = build_rattle(tmp_dir, gpu=True)
            gpu_compiled = True
            print(f"[BUILD] Built rattle with Vulkan GPU support: {rattle_bin}")
        except Exception as exc:
            # Without `glslc`, the shaders cannot compile. Each other cause is an error.
            if shutil.which("glslc") is not None and has_vulkan_gpu():
                raise
            print(f"[BUILD] Vulkan GPU build unavailable ({exc}); building CPU-only rattle")
            rattle_bin = build_rattle(tmp_dir, gpu=False)
        md_sim = build_md_sim(tmp_dir)
        env = os.environ.copy()
        env["RATTLE_MODELS_DIR"] = str(ROOT / "models")
        if (tmp_dir / "spv").is_dir():
            env["RATTLE_SPV_DIR"] = str(tmp_dir / "spv")

        # 1. Examine the JSON format file and model files.
        sc = schema()
        assert sc["title"].startswith("Rattle"), "unexpected schema title"
        cli_schema = subprocess.run(
            [str(rattle_bin), "schema"], check=True, capture_output=True, text=True, env=env
        ).stdout
        assert json.loads(cli_schema) == sc, "embedded schema differs from schema/simulation.schema.json"
        models = available_models()
        for req in ("spce.itp", "spcfw.itp", "tip4p2005.itp", "madrid2019_nacl.itp", "kob_andersen.itp", "lj.itp"):
            assert req in models, f"missing bundled model {req}"
        print(f"[PASS] Schema parity and {len(models)} bundled .itp models verified")

        # 2. Example specs check (`rattle check --json`).
        for spec_file in sorted((ROOT / "examples" / "specs").glob("*.toml")):
            res = subprocess.run(
                [str(rattle_bin), "check", str(spec_file), "--json"],
                capture_output=True,
                text=True,
                env=env,
            )
            data = json.loads(res.stdout)
            assert res.returncode == 0 and data["ok"], f"example spec failed: {spec_file}: {data}"
        print("[PASS] All 4 example TOML specs pass `rattle check --json`")

        # 3. Examine diagnostics on incorrect specifications.
        invalid_cases = [
            (
                "cutoff_exceeds_half_box",
                Simulation(units="lj", cutoff=5.0, dt=0.005, steps=10, include=["lj.itp"], components={"LJ": 32}, box=[4.0, 4.0, 4.0]),
            ),
            (
                "non_neutral_charge",
                Simulation(
                    units="real",
                    cutoff=0.8,
                    dt=0.002,
                    steps=10,
                    include=["tip4p2005.itp", "madrid2019_nacl.itp"],
                    components={"SOL": 64, "NA": 2, "CL": 1},
                    density=1.0,
                ),
            ),
            (
                "unknown_molecule",
                Simulation(units="lj", cutoff=2.0, dt=0.005, steps=10, include=["lj.itp"], components={"BOGUS": 32}, density=0.5),
            ),
            (
                "lj_spline_incompatible",
                Simulation(
                    units="lj",
                    potential="lj-spline",
                    cutoff=1.737,
                    dt=0.005,
                    steps=10,
                    include=["kob_andersen.itp"],
                    components={"A": 80, "B": 20},
                    density=1.0,
                ),
            ),
        ]
        for expected_code, bad_sim in invalid_cases:
            chk = bad_sim.check(binary=rattle_bin)
            codes = [d.code for d in chk.diagnostics]
            assert not chk.ok and expected_code in codes, f"expected {expected_code}, got {chk}"
        # Examine an unknown property in a JSON specification.
        bad_json = tmp_dir / "bad_unknown.json"
        doc = Simulation(units="lj", cutoff=2.0, dt=0.005, steps=10, include=["lj.itp"], components={"LJ": 32}, density=0.5).to_dict()
        doc["hallucinated_key"] = 123
        bad_json.write_text(json.dumps(doc), encoding="utf-8")
        proc = subprocess.run([str(rattle_bin), "check", str(bad_json), "--json"], capture_output=True, text=True, env=env)
        data = json.loads(proc.stdout)
        assert not data["ok"] and any(d["code"] == "unknown_field" for d in data["diagnostics"])
        print("[PASS] Structured diagnostics verified for 5 invalid spec classes")

        # 4. Examine coordinate format changes (`.gro`, `.pdb`, `.xyz`, `.extxyz`, `.state`).
        spce_gro = tmp_dir / "spce.gro"
        spce_pdb = tmp_dir / "spce.pdb"
        spce_xyz = tmp_dir / "spce.extxyz"
        spce_state = tmp_dir / "spce.state"
        spce_sim = Simulation(
            units="real",
            cutoff=0.6,
            dt=0.002,
            equil_steps=5,
            steps=5,
            include=["spce.itp"],
            components={"SOL": 64},
            density=0.997,
            temperature=300.0,
            backend="cpu-f64",
            threads=1,
            write_final=spce_gro,
        )
        r_spce = spce_sim.run(binary=rattle_bin)
        assert r_spce.ok and spce_gro.is_file()
        convert_structure(spce_gro, spce_pdb, units="real", binary=rattle_bin)
        convert_structure(spce_pdb, spce_xyz, units="real", binary=rattle_bin)
        convert_structure(spce_xyz, spce_state, units="real", binary=rattle_bin)
        st_gro = read_gro(spce_gro)
        st_pdb = read_pdb(spce_pdb, real_units=True)
        st_xyz = read_xyz(spce_xyz, real_units=True)
        assert len(st_gro.atoms) == len(st_pdb.atoms) == len(st_xyz.atoms) == 192
        assert st_gro.box and st_pdb.box and st_xyz.box
        for a, b, c in zip(st_gro.box, st_pdb.box, st_xyz.box):
            assert abs(a - b) < 1e-3 and abs(b - c) < 1e-4, f"box mismatch: {st_gro.box} {st_pdb.box} {st_xyz.box}"
        for ag, ap, ax in zip(st_gro.atoms, st_pdb.atoms, st_xyz.atoms):
            for k in range(3):
                assert abs(ag.pos[k] - ap.pos[k]) < 2e-3 and abs(ap.pos[k] - ax.pos[k]) < 1e-4
        # Read `.gro` and `.pdb` files in `rattle` and compare potential energy values.
        r_from_gro = Simulation(
            units="real",
            cutoff=0.6,
            dt=0.002,
            steps=0,
            include=["spce.itp"],
            structure=spce_gro,
            backend="cpu-f64",
            threads=1,
        ).run(binary=rattle_bin)
        r_from_pdb = Simulation(
            units="real",
            cutoff=0.6,
            dt=0.002,
            steps=0,
            include=["spce.itp"],
            structure=spce_pdb,
            backend="cpu-f64",
            threads=1,
        ).run(binary=rattle_bin)
        assert rel_err(r_from_gro.final_pe, r_from_pdb.final_pe) < 2e-3
        print(
            f"[PASS] .gro <-> .pdb <-> .extxyz <-> .state round-trip "
            f"(PE_gro={r_from_gro.final_pe:.2f}, PE_pdb={r_from_pdb.final_pe:.2f} kJ/mol)"
        )

        # 5. Compare `rattle` with `md_sim` for `SPC/E`, `SPC/Fw`, `TIP4P/2005` with salt, and `LJ/spline`.
        parity_cases = [
            (
                "SPC/E rigid",
                ["--water", "spce", "--molecules-side", "4", "--cutoff", "0.6", "--pme-grid", "16", "--equil", "20", "--steps", "0", "--seed", "7"],
                ["spce.itp"],
                {"SOL": 64},
                0.6,
                [16, 16, 16],
                "real",
                "lj-cut",
            ),
            (
                "SPC/Fw flexible",
                ["--water", "spcfw", "--molecules-side", "4", "--cutoff", "0.6", "--pme-grid", "16", "--equil", "20", "--steps", "0", "--seed", "7"],
                ["spcfw.itp"],
                {"SOL": 64},
                0.6,
                [16, 16, 16],
                "real",
                "lj-cut",
            ),
            (
                "TIP4P/2005 + Madrid-2019 NaCl",
                ["--water", "tip4p2005", "--nacl", "4", "--molecules-side", "4", "--cutoff", "0.6", "--pme-grid", "16", "--equil", "20", "--steps", "0", "--seed", "7"],
                ["tip4p2005.itp", "madrid2019_nacl.itp"],
                {"SOL": 56, "NA": 4, "CL": 4},
                0.6,
                [16, 16, 16],
                "real",
                "lj-cut",
            ),
            (
                "LJ/spline neutral",
                ["--cells", "4", "--density", "0.7", "--temp", "1.0", "--potential", "lj-spline", "--equil", "20", "--steps", "0", "--seed", "7"],
                ["lj.itp"],
                {"LJ": 256},
                1.737059,
                None,
                "lj",
                "lj-spline",
            ),
        ]
        for label, flags, incs, comps, rc, grid, units, pot in parity_cases:
            st_file = tmp_dir / f"parity_{label.replace(' ', '_').replace('/', '_')}.state"
            out_ref = subprocess.run(
                [str(md_sim), *flags, "--engine", "cluster-f64", "--threads", "1", "--dump-final", str(st_file)],
                check=True,
                capture_output=True,
                text=True,
            ).stdout
            # Calculate step-0 energy on the state file with `md_sim` `cluster-f64`.
            eval_flags = [f for f in flags if f not in ("--equil", "20")]
            out_eval = subprocess.run(
                [str(md_sim), *eval_flags, "--equil", "0", "--load-state", str(st_file), "--engine", "cluster-f64", "--threads", "1"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout
            _, pe_ref, _ = parse_md_sim_step0(out_eval)
            sim = Simulation(
                units=units,
                potential=pot,
                cutoff=rc,
                dt=0.002 if units == "real" else 0.005,
                steps=0,
                include=incs,
                structure=st_file,
                components=comps,
                electrostatics=Electrostatics(method="pme", grid=grid) if grid else Electrostatics(method="none"),
                backend="cpu-f64",
                threads=1,
            )
            r_gen = sim.run(binary=rattle_bin)
            abs_err = abs(r_gen.final_pe - pe_ref)
            err = rel_err(r_gen.final_pe, pe_ref)
            # `md_sim` writes energy with 6 numbers after the point (`5e-7` error).
            assert abs_err < 1e-6 or err < 1e-9, (
                f"{label} PE mismatch: rattle={r_gen.final_pe} vs md_sim={pe_ref} (abs={abs_err:.3e}, rel={err:.3e})"
            )
            print(f"[PASS] Parity {label:<30}: PE_rattle={r_gen.final_pe:12.4f} PE_md_sim={pe_ref:12.4f} (rel={err:.2e})")

        # 6. Compare binary LJ mixture (`Kob-Andersen`) against `O(N^2)` sums on CPU and GPU.
        ka_state = tmp_dir / "ka_256.state"
        ka_init = Simulation(
            units="lj",
            cutoff=2.5,
            dt=0.005,
            equil_steps=20,
            steps=0,
            include=["kob_andersen.itp"],
            components={"A": 205, "B": 51},
            density=1.1,
            temperature=0.8,
            seed=19,
            backend="nlist",
            write_final=ka_state,
        ).run(binary=rattle_bin)
        assert ka_init.ok and ka_state.is_file()
        ka_box, ka_pos = read_state_coords(ka_state)
        ka_types = [0] * 205 + [1] * 51
        ka_pairs = {(0, 0): (1.0, 1.0), (0, 1): (0.8, 1.5), (1, 1): (0.88, 0.5)}
        pe_py, vir_py = direct_lj_pe_virial(ka_pos, ka_types, ka_box, ka_pairs, 2.5)

        r_ka_ap = Simulation(
            units="lj", cutoff=2.5, dt=0.005, steps=50, include=["kob_andersen.itp"],
            structure=ka_state, components={"A": 205, "B": 51}, backend="all-pairs", comm_every=0,
        ).run(binary=rattle_bin)
        r_ka_nl = Simulation(
            units="lj", cutoff=2.5, dt=0.005, steps=50, include=["kob_andersen.itp"],
            structure=ka_state, components={"A": 205, "B": 51}, backend="nlist", comm_every=0,
        ).run(binary=rattle_bin)
        # Compare step-0 potential energy against the Python `O(N^2)` sum.
        r_ka_0 = Simulation(
            units="lj", cutoff=2.5, dt=0.005, steps=0, include=["kob_andersen.itp"],
            structure=ka_state, components={"A": 205, "B": 51}, backend="all-pairs",
        ).run(binary=rattle_bin)
        err_pe = rel_err(r_ka_0.final_pe, pe_py)
        err_vir = rel_err(r_ka_0.final_virial, vir_py)
        assert err_pe < 1e-12 and err_vir < 1e-12, f"KA Python ref mismatch: pe={err_pe:.2e}, vir={err_vir:.2e}"
        assert rel_err(r_ka_ap.final_pe, r_ka_nl.final_pe) < 1e-12
        assert r_ka_nl.max_rel_energy_drift < 5e-3, f"KA NVE drift too high: {r_ka_nl.max_rel_energy_drift}"
        print(
            f"[PASS] Kob-Andersen 80:20 binary LJ: PE={r_ka_0.final_pe:.6f} vs Python ref {pe_py:.6f} "
            f"(rel={err_pe:.2e}), NVE drift={r_ka_nl.max_rel_energy_drift:.2e}"
        )

        # Compare CPU cluster engines (`cpu-f32` and `cpu-f64`) on neutral binary LJ mixture.
        for cpu_bk, tol in [("cpu-f64", 1e-10), ("cpu-f32", 2e-4)]:
            r_ka_cl = Simulation(
                units="lj", cutoff=2.5, dt=0.005, steps=50, include=["kob_andersen.itp"],
                structure=ka_state, components={"A": 205, "B": 51},
                backend=cpu_bk, threads=2, comm_every=0,
            ).run(binary=rattle_bin)
            assert rel_err(r_ka_cl.final_pe, r_ka_nl.final_pe) < tol, (
                f"{cpu_bk} KA mismatch vs nlist: {r_ka_cl.final_pe} vs {r_ka_nl.final_pe}"
            )
            assert r_ka_cl.max_rel_energy_drift < 5e-3
            print(f"[PASS] {cpu_bk} TYPED_LJ Kob-Andersen: PE_rel={rel_err(r_ka_cl.final_pe, r_ka_nl.final_pe):.2e}")

        # Equilibrate a 512-molecule SPC/E box at dt=0.002 ps for Two-Stage + RESPA PME checks across CPU, Vulkan, and CUDA.
        spce_ts_state = tmp_dir / "spce512_eq.state"
        Simulation(
            units="real", cutoff=0.75, dt=0.002, equil_steps=50, steps=0,
            include=["spce.itp"], components={"SOL": 512}, density=0.997, temperature=300.0,
            backend="cpu-f32", threads=2, write_final=spce_ts_state,
        ).run(binary=rattle_bin)
        r_w_cpu = Simulation(
            units="real", cutoff=0.75, dt=0.004, steps=20,
            include=["spce.itp"], structure=spce_ts_state, components={"SOL": 512},
            integrator="two-stage", electrostatics=Electrostatics(method="pme", pme_every=2),
            backend="cpu-f32", threads=2, comm_every=0,
        ).run(binary=rattle_bin)
        assert r_w_cpu.ok and r_w_cpu.max_rel_energy_drift < 1e-3, (
            f"cpu-f32 two-stage + pme_every=2 drift too high: {r_w_cpu.max_rel_energy_drift}"
        )
        print(f"[PASS] CPU-F32 TwoStage + pme_every=2: SPC/E drift={r_w_cpu.max_rel_energy_drift:.2e}")

        gpus = [name for name, found in (("vulkan", has_vulkan_gpu()), ("cuda", has_cuda_gpu())) if found]
        # Test Vulkan AND CUDA GPU `TYPED_LJ`, `two-stage`, and `pme_every=2` when available.
        for gpu_bk, extra_kw in [
            ("vulkan", {"spv_dir": tmp_dir / "spv"} if gpu_compiled else None),
            ("cuda", {}),
        ]:
            if extra_kw is None:
                continue
            try:
                r_ka_gpu0 = Simulation(
                    units="lj", cutoff=2.5, dt=0.005, steps=0, include=["kob_andersen.itp"],
                    structure=ka_state, components={"A": 205, "B": 51},
                    backend=gpu_bk, **extra_kw,
                ).run(binary=rattle_bin)
                r_ka_gpu50 = Simulation(
                    units="lj", cutoff=2.5, dt=0.005, steps=50, include=["kob_andersen.itp"],
                    structure=ka_state, components={"A": 205, "B": 51},
                    backend=gpu_bk, comm_every=0, **extra_kw,
                ).run(binary=rattle_bin)
                gpu_pe_err = rel_err(r_ka_gpu0.final_pe, pe_py)
                gpu_vir_err = rel_err(r_ka_gpu0.final_virial, vir_py)
                assert gpu_pe_err < 1e-5 and gpu_vir_err < 1e-5, (
                    f"{gpu_bk} TYPED_LJ mismatch: pe_err={gpu_pe_err:.3e}, vir_err={gpu_vir_err:.3e}"
                )
                assert r_ka_gpu50.max_rel_energy_drift < 5e-3
                # Also examine Two-Stage + RESPA PME (`pme_every=2`) through `rattle` on rigid SPC/E.
                r_w_gpu = Simulation(
                    units="real", cutoff=0.75, dt=0.004, steps=20,
                    include=["spce.itp"], structure=spce_ts_state, components={"SOL": 512},
                    integrator="two-stage", electrostatics=Electrostatics(method="pme", pme_every=2),
                    backend=gpu_bk, comm_every=0, **extra_kw,
                ).run(binary=rattle_bin)
                assert r_w_gpu.ok and r_w_gpu.max_rel_energy_drift < 1e-3, (
                    f"{gpu_bk} two-stage + pme_every=2 drift too high: {r_w_gpu.max_rel_energy_drift}"
                )
                assert rel_err(r_w_gpu.e0, r_w_cpu.e0) < 1e-4, (
                    f"{gpu_bk} vs cpu-f32 e0 mismatch: {r_w_gpu.e0} vs {r_w_cpu.e0}"
                )
                print(
                    f"[PASS] {gpu_bk.upper()} TYPED_LJ + TwoStage + pme_every=2 ({r_ka_gpu0.backend}): "
                    f"KA PE_rel={gpu_pe_err:.2e}, SPC/E TS+RESPA drift={r_w_gpu.max_rel_energy_drift:.2e}"
                )
            except RuntimeError as exc:
                # Without this GPU, the test is not possible. With this GPU, each error is an error of the engine.
                if gpu_bk in gpus:
                    raise
                print(f"[SKIP] This computer has no {gpu_bk} device ({exc})")

        # 7. Examine `geometric` pair values, `Species`, `PairOverride`, and `CSVR` through Python.
        geo_state = tmp_dir / "geo.state"
        geo_sim = Simulation(
            units="lj",
            cutoff=2.4,
            combining="geometric",
            dt=0.004,
            equil_steps=10,
            steps=30,
            species=[
                Species("X", mass=1.0, sigma=1.0, epsilon=1.0),
                Species("Y", mass=2.0, sigma=1.44, epsilon=0.64),
            ],
            components={"X": 60, "Y": 40},
            density=0.5,
            temperature=1.2,
            thermostat=CSVR(temperature=1.2, tau=0.5, every=5),
            backend="nlist",
            write_final=geo_state,
        ).run(binary=rattle_bin)
        assert geo_sim.ok
        geo_box, geo_pos = read_state_coords(geo_state)
        geo_types = [0] * 60 + [1] * 40
        # Use `sigma_XY = sqrt(1.0 * 1.44) = 1.2` and `eps_XY = sqrt(1.0 * 0.64) = 0.8`.
        geo_pairs = {(0, 0): (1.0, 1.0), (0, 1): (1.2, 0.8), (1, 1): (1.44, 0.64)}
        geo_pe_ref, _ = direct_lj_pe_virial(geo_pos, geo_types, geo_box, geo_pairs, 2.4)
        r_geo0 = Simulation(
            units="lj",
            cutoff=2.4,
            combining="geometric",
            dt=0.004,
            steps=0,
            species=[
                Species("X", mass=1.0, sigma=1.0, epsilon=1.0),
                Species("Y", mass=2.0, sigma=1.44, epsilon=0.64),
            ],
            structure=geo_state,
            components={"X": 60, "Y": 40},
            backend="all-pairs",
        ).run(binary=rattle_bin)
        geo_err = rel_err(r_geo0.final_pe, geo_pe_ref)
        assert geo_err < 1e-12, f"Geometric combining mismatch: rel={geo_err:.3e}"
        # Replace the `X`-`Y` pair with `PairOverride` and compare the energy.
        r_ov0 = Simulation(
            units="lj",
            cutoff=2.4,
            combining="geometric",
            dt=0.004,
            steps=0,
            species=[
                Species("X", mass=1.0, sigma=1.0, epsilon=1.0),
                Species("Y", mass=2.0, sigma=1.44, epsilon=0.64),
            ],
            pairs=[PairOverride("X", "Y", sigma=1.05, epsilon=1.25)],
            structure=geo_state,
            components={"X": 60, "Y": 40},
            backend="all-pairs",
        ).run(binary=rattle_bin)
        ov_pairs = {(0, 0): (1.0, 1.0), (0, 1): (1.05, 1.25), (1, 1): (1.44, 0.64)}
        ov_pe_ref, _ = direct_lj_pe_virial(geo_pos, geo_types, geo_box, ov_pairs, 2.4)
        ov_err = rel_err(r_ov0.final_pe, ov_pe_ref)
        assert ov_err < 1e-12, f"Inline pair override mismatch: rel={ov_err:.3e}"
        print(f"[PASS] Geometric combining (rel={geo_err:.2e}) & inline PairOverride (rel={ov_err:.2e}) verified")

        # 8. Examine inputs that must give the correct physics or an error.
        active = [name for name in gpus if name == "cuda" or gpu_compiled]
        check_inputs(rattle_bin, tmp_dir / "inputs", active)

        # 9. Each value of an input must have an effect, or there must be an error.
        os.environ.update(env)
        check_sensitivity(rattle_bin)

        # 10. Random systems on all engines, and numbers of atoms near each limit in the GPU engines.
        check_systems(rattle_bin, [*KNOWN, *range(24)], [*CPU, *active])
        # 11. Each engine obeys the laws of mechanics and of thermodynamics, without a different engine.
        check_laws(rattle_bin, [*KNOWN, *range(16)], ["nlist", *CPU, *active])
        check_thermodynamics(rattle_bin, ["cpu-f32", *active])
        if os.environ.get("GMX_BIN") or shutil.which("gmx"):
            check_topologies(rattle_bin, range(24))
        else:
            print("Topologies against GROMACS: NOT EXAMINED (set GMX_BIN)")
        check_sources()
        if active:
            check_sizes(rattle_bin, active)
        for name in ("vulkan", "cuda"):
            if name not in active:
                print(f"{name}: NOT EXAMINED with random systems and sizes (no GPU)")

        print("\nALL GENERALIZATION TESTS PASSED!")
        return 0
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
