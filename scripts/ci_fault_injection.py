#!/usr/bin/env python3
"""Put known errors back into a copy of the code, and make sure that the tests find each of them.

Each item of `FAULTS` was an error in this code, or is a small difference that gives the same type of error. If you correct an error, add it
here. If a test does not find it, make the test better first.

Command: `ci_fault_injection.py [NAME ...] [--jobs N]`. Without a GPU, the script does not examine the errors of the GPU engines.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from gpu_devices import has_cuda_gpu, has_vulkan_gpu  # noqa: E402

FOLDERS = ("benchmarks", "cli", "cuda", "gpu", "md", "models", "python", "schema", "scripts", "sim")
# The command of each test. `{rattle}` is the binary with the error. All commands are the same as in the usual checks.
TESTS = {
    "random": "ci_random_systems.py {rattle} --count 60 --engines {engines}",
    "laws": "ci_laws.py {rattle} --engines {engines}",
    "thermodynamics": "ci_thermodynamics.py {rattle} {engines}",
    "sensitivity": "ci_input_sensitivity.py {rattle}",
    "inputs": "ci_cli_inputs.py {rattle}",
    "sizes": "ci_size_limits.py {rattle} {engines}",
    "limits": "ci_size_limits.py",
    "topologies": "ci_gromacs_topologies.py {rattle}",
    "sequences": "ci_physics_gate.py --only-sequences",
}


@dataclass
class Fault:
    name: str
    test: str
    # The file, the correct code, the code with the error, and how many times the correct code occurs.
    changes: list[tuple[str, str, str, int]]
    gpu: str = ""
    engines: str = "cpu-f64,cpu-f32,mixed"


CLUSTER, TOPOLOGY, KERNELS, CUDA = "md/src/cluster.rt", "md/src/topology.rt", "cuda/src/kernels.cu", "cuda/src/cuda_md.rs"
MOVES, FORMATS, CONSTRAINTS = "cli/src/monte_carlo.rs", "cli/src/formats.rs", "md/src/constraints.rt"
OLD = "`cache_pme_forces` calculates them again when necessary.\n        self.pme_fx.clear();\n"
WAIT = "        // `cuMemcpyDtoH` does not wait for the kernels in the stream.\n        self.sync_stream()?;\n"
FAULTS = [
    Fault("atoms-without-lj", "random", [(CLUSTER, "if !(has_lj_i || has_coul) {", "if false {", 3)]),
    # The laws must find these errors without a different engine.
    Fault("laws-atoms-without-lj", "laws", [(CLUSTER, "if !(has_lj_i || has_coul) {", "if false {", 3)], engines="cpu-f64"),
    # The total force stays correct, but the movement around the center of the molecule is incorrect.
    Fault("torque-of-the-virtual-site", "laws", [(CLUSTER, "[(v.o, f_o), (v.h1, f_h), (v.h2, f_h)]", "[(v.o, f_o), (v.h1, f_h), (v.h1, f_h)]", 2)], engines="cpu-f64"),
    # All engines use the same table. Thus they agree with each other, and only the energy along a path shows this error.
    Fault("energy-without-a-shift", "laws", [(TOPOLOGY, "shift: inv_rc6 * (e12 * inv_rc6 - e6) }", "shift: 0.0 * inv_rc6 }", 1)], engines="cpu-f32"),
    Fault("geometry-of-one-model", "laws", [("gpu/src/vulkan_md.rs", "} else if flex && !t.angles.is_empty() {", "} else if false {", 1)], "vulkan", "vulkan"),
    Fault("heat-of-the-thermostat", "thermodynamics", [(CLUSTER, "bath.add_heat(ke, self.kinetic_energy());", "", 2)], engines="cpu-f32"),
    Fault("thermostat-without-noise", "thermodynamics", [("md/src/csvr.rt", "let r = self.rng.next_normal();", "let r = 0.0 * self.rng.next_normal();", 1)], engines="cpu-f32"),
    Fault("laws-atoms-outside-the-box", "laws", [("md/src/neighbor.rt", "cell_of(positions[i].wrap_box(box_len), ", "cell_of(positions[i], ", 1)], engines="nlist"),
    Fault(
        "old-pme-forces",
        "sequences",
        [(CLUSTER, "            self.pme_fx.clear();\n            self.force_pme_scale", "            self.force_pme_scale", 2), (CLUSTER, OLD, "\n", 2)],
    ),
    Fault("log-without-all-of-pme", "sequences", [(CLUSTER, "let more = self.pme_scale() - self.force_pme_scale;", "let more = 0.0;", 1)]),
    Fault("atoms-outside-the-box", "random", [("md/src/neighbor.rt", "cell_of(positions[i].wrap_box(box_len), ", "cell_of(positions[i], ", 1)]),
    Fault("masses-of-the-types", "sensitivity", [("cli/src/builder.rs", "topo.set_masses(masses);", "let _ = masses;", 1)]),
    Fault("types-with-their-own-pairs", "inputs", [("cli/src/builder.rs", "let id = if special.contains(name.as_str()) {", "let id = if special.contains(name.as_str()) && false {", 1)]),
    Fault("combination-rule", "topologies", [("cli/src/formats.rs", '"3" => 3,', '"3" => 2,', 1)]),
    Fault("cluster-near-its-own-image", "random", [(CLUSTER, "out_fx[jc_i].0[off + a] += own[0][a];", "if jc_i != jc { out_fx[jc_i].0[off + a] += own[0][a]; }", 1)], engines="cpu-f32"),
    # All engines use the same function. Only GROMACS has different code for it.
    Fault("sign-of-the-dihedral-angle", "topologies", [(TOPOLOGY, "let phi = (length * ij.dot(n)).atan2(m.dot(n));", "let phi = (-length * ij.dot(n)).atan2(m.dot(n));", 1)]),
    Fault("charges-of-the-pairs", "sensitivity", [("cli/src/builder.rs", "let charge_scale = defaults.map_or(1.0, |d| d.fudge_qq);", "let charge_scale = 1.0;", 1)]),
    Fault("monte-carlo-at-a-different-temperature", "thermodynamics", [(MOVES, "<= (-change / self.rule.kt).exp()", "<= (-0.9 * change / self.rule.kt).exp()", 1)], engines="cpu-f32"),
    Fault("monte-carlo-velocities", "inputs", [(MOVES, "*v = momentum + turn.apply(*v - momentum);", "", 1)]),
    Fault("first-entry-of-the-dihedral-types", "inputs", [(FORMATS, "&& best.is_none_or(|b| n > b.0)", "&& best.is_none()", 1)]),
    Fault("name-of-the-type-for-bonds", "topologies", [(FORMATS, "bonded: cols[usize::from(own_name)].to_string(),", "bonded: cols[0].to_string(),", 1)]),
    Fault("virial-of-the-constraints", "laws", [(CONSTRAINTS, "add_squares(&mut w, *bond, -q);", "add_squares(&mut w, *bond, -0.997 * q);", 1)], engines="cpu-f64"),
    Fault("half-steps-of-the-constraints", "thermodynamics", [(CONSTRAINTS, "add_squares(&mut out.virial, *bond, -q * scale);", "add_squares(&mut out.virial, *bond, *q);", 1)], engines="cpu-f32"),
    Fault("constraints-of-other-threads", "random", [(CLUSTER, "self.groups.push((m - n_water) as u32);", "if self.lo == 0 { self.groups.push((m - n_water) as u32); }", 2)], engines="cpu-f64"),
    Fault("site-of-a-different-molecule", "random", [(CLUSTER, "topo.sites.of_water.get(m).and_then(|&k| topo.vsites.get(k as usize))", "topo.vsites.get(m)", 1)], engines="cpu-f64"),
    Fault("atoms-of-a-long-molecule-in-different-images", "inputs", [("cli/src/builder.rs", "for &(a, b) in &joined[1..] {", "for &(a, _) in &joined[1..] { let b = a - 1;", 1), ("cli/src/builder.rs", "let base = joined[0].0;", "let base = joined[0].0; let mut joined = joined.to_vec(); joined.sort_unstable();", 1)]),
    Fault("pme-grid-of-a-larger-box", "inputs", [("cli/src/barostat.rs", "if self.adapt && most > 1.1 {", "if self.adapt && most > 99.0 {", 1), ("cli/src/barostat.rs", "if most > 1.25 {", "if most > 99.0 {", 1)]),
    Fault("dependent-constraints", "inputs", [("cli/src/builder.rs", ".find(|&g| !all.independent(g, box_len, |a| positions[a]));", ".find(|_| false);", 1)]),
    Fault("rejected-move-keeps-the-new-forces", "random", [(CLUSTER, "(&mut self.fx, &mut self.fy, &mut self.fz, &mut other.f),", "", 2)], engines="cpu-f64"),
    Fault("atoms-of-a-molecule-in-different-images-of-a-new-box", "random", [("cli/src/barostat.rs", "images(place.x, a.x, old.x) * new.x,", "images(place.x, a.x, old.x) * old.x,", 1)], engines="cpu-f64"),
    Fault("barostat-with-the-number-of-atoms", "thermodynamics", [("cli/src/barostat.rs", "let molecules = self.molecules.len() as f64;", "let molecules = system.len() as f64;", 1)], engines="cpu-f32"),
    Fault("barostat-moves-atoms-and-not-molecules", "thermodynamics", [("cli/src/barostat.rs", "*a = *place + (to - center) - n;", "let _ = to; *a = Vec3::new(place.x * new.x / old.x, place.y * new.y / old.y, place.z * new.z / old.z) - n;", 1)], engines="cpu-f32"),
    Fault("urey-bradley-force-as-a-bond", "topologies", [("cli/src/builder.rs", "let excluded = b.connects() && b.kind", "let excluded = b.kind", 1)]),
    Fault("virial-of-a-site-out-of-the-plane", "laws", [(TOPOLOGY, "        ([f - f1 - f2, f1, f2], change)", "        let _ = change;\n        ([f - f1 - f2, f1, f2], [0.0; 3])", 1)], engines="cpu-f64"),
    Fault("force-of-a-site-out-of-the-plane", "laws", [(TOPOLOGY, "let f1 = f * self.a + d2.cross(f) * self.c;", "let f1 = f * self.a + f.cross(d2) * self.c;", 1)], engines="cpu-f64"),
    Fault("exclusions-of-a-virtual-site", "inputs", [("cli/src/builder.rs", "near.iter().find(|&&p| !local_excl.contains(&pair(p)))", "near.iter().find(|&&p| !local_excl.contains(&pair(p)) && false)", 1)]),
    Fault("unknown-sections", "sensitivity", [("cli/src/formats.rs", 'return Err(format!("{at}: unknown section [ {section} ]"))', "return Ok(())", 2)]),
    Fault("option-without-effect", "inputs", [("cli/src/spec.rs", "e.list_move != 1.0 && scalar,", "false,", 1)]),
    Fault("two-stage-velocities", "random", [(CLUSTER, "mid: ((1.0 - 2.0 * lambda) * h) as $t,", "mid: (0.5 * h) as $t,", 1)]),
    Fault("new-limit", "limits", [(CUDA, "use_water_mol || n_items <= 16_384;", "use_water_mol || n_items <= 50_000;", 1)]),
    Fault("cuda-ions-and-3-sites", "random", [(KERNELS, "if (ion_i || SITES == 3u) {", "if (ion_i) {", 1)], "cuda", "cuda"),
    Fault("ewald-above-4", "random", [("md/src/pme.rt", "    if v_in.gt(one).any() {\n        let a = v_in.to_array();\n        let r = res.to_array();\n        return V4::from_array([\n            ewald_fcorr_tail(", "    if false {\n        let a = v_in.to_array();\n        let r = res.to_array();\n        return V4::from_array([\n            ewald_fcorr_tail(", 1)]),
    Fault("type-without-radius", "random", [(TOPOLOGY, "return (0..nt).map(|i| (0..nt).any(|j| has(i, j))).collect();", "return (0..nt).map(|i| self.atom_types[i].sigma > 0.0 && (0..nt).any(|j| has(i, j))).collect();", 1)]),
    Fault("pair-values-with-many-types", "random", [("md/src/lj_pairs.rt", "} else if self.any_own && ti.iter().any(|&t| self.has_own(t)) {", "} else if false {", 1)]),
    Fault("laws-cuda-ions-and-3-sites", "laws", [(KERNELS, "if (ion_i || SITES == 3u) {", "if (ion_i) {", 1)], "cuda", "cuda"),
    Fault("vulkan-ions-and-3-sites", "random", [("gpu/shaders/water_nb_u16.comp", "if (SITES == 3u || is_ion(", "if (is_ion(", 1)], "vulkan", "vulkan"),
    Fault("gpu-accepts-all-molecules", "random", [(TOPOLOGY, "        let rigid = !self.settles.is_empty();\n        let n_atoms", "        if !charges.is_empty() {\n            return Ok(());\n        }\n        let rigid = !self.settles.is_empty();\n        let n_atoms", 1)], "cuda", "cuda"),
    Fault("cuda-200000-atoms", "sizes", [(KERNELS, "float4 last = (drift_dt > 0.0f) ? pq : sorted_pos_q[s];", "float4 last = pq;", 1)], "cuda", "cuda"),
    Fault("cuda-old-host-copy", "sequences", [(CUDA, "let valid = self.state_valid.replace(false);", "let valid = self.state_valid.get();", 1)], "cuda"),
    Fault("cuda-read-too-early", "sequences", [(CUDA, WAIT, "", 1)], "cuda"),
]


def examine(fault: Fault, folder: Path) -> str:
    """Empty if the test finds the error. If not, the cause."""
    here = folder / fault.name
    here.mkdir()
    for name in FOLDERS:
        shutil.copytree(ROOT / name, here / name, ignore=shutil.ignore_patterns("__pycache__", "*.png", "results"))
    for file, good, bad, count in fault.changes:
        path = here / file
        text = path.read_text(encoding="utf-8")
        if text.count(good) != count:
            return f"the correct text occurs {text.count(good)} times in {file}, and {count} times are necessary. Correct `FAULTS`"
        path.write_text(text.replace(good, bad), encoding="utf-8")
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "RATTLE_MODELS_DIR": str(here / "models"), "PYTHONPATH": str(here / "python")}
    command = TESTS[fault.test]
    if "{rattle}" in command:
        gpu = fault.gpu == "vulkan"
        code = f"from rattle_md.runner import build_rattle; build_rattle({str(here / 'build')!r}, gpu={gpu}, cuda={fault.gpu == 'cuda'})"
        built = subprocess.run([sys.executable, "-c", code], cwd=here, env=env, capture_output=True, text=True)
        if built.returncode != 0:
            return f"the code with the fault does not compile: {built.stderr[-600:]}"
        env["RATTLE_SPV_DIR"] = str(here / "build" / "spv")
    words = command.format(rattle=here / "build" / "rattle", engines=fault.engines).split()
    done = subprocess.run([sys.executable, str(here / "scripts" / words[0]), *words[1:]], cwd=here, env=env, capture_output=True, text=True)
    output = done.stdout + done.stderr
    (folder / f"{fault.name}.log").write_text(output, encoding="utf-8")
    shutil.rmtree(here)
    if done.returncode == 0:
        return "the test passes with this fault"
    if "AssertionError" not in output and "gate failed" not in output:
        return f"the test stopped for a different reason: {output[-400:]}"
    return ""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*")
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    found = {"cuda": has_cuda_gpu(), "vulkan": has_vulkan_gpu() and shutil.which("glslc") is not None}
    chosen = [f for f in FAULTS if not args.names or f.name in args.names]
    work = [f for f in chosen if not f.gpu or found[f.gpu]]
    for fault in chosen:
        if fault not in work:
            print(f"  {fault.name:<28} NOT EXAMINED (no {fault.gpu} GPU)")
    missed = 0
    with tempfile.TemporaryDirectory(prefix="rattle_faults_") as tmp, ThreadPoolExecutor(args.jobs) as pool:
        for fault, reason in zip(work, pool.map(lambda f: examine(f, Path(tmp)), work)):
            missed += bool(reason)
            print(f"  {fault.name:<28} {'NOT FOUND: ' + reason if reason else f'found by `{TESTS[fault.test].split()[0]}`'}", flush=True)
    if missed:
        raise SystemExit(f"the tests do not find {missed} of {len(work)} faults")
    print(f"[PASS] The tests find all {len(work)} faults")


if __name__ == "__main__":
    main()
