#!/usr/bin/env python3
"""
Continuous Integration verification suite for `rattle-md`.

Checks:
  1. style     - rustfmt (`gpu/src/*.rs`), clippy (`-D warnings` on correctness/suspicious + rustc
                 warnings across `md`, `sim`, `gpu`), AnTT spec/proof static consistency, Python
                 syntax (`py_compile`), and source hygiene (UTF-8, LF endings, no tabs/trailing WS).
  2. typecheck - Full static type-checking & compilation:
                 * Nightly `rustc` with `#![feature(portable_simd)]` directly on real `md/src/simd_ops.rt`
                 * Stable `rustc` release build of `md`, `sim` (`md_sim`), `md_gpu` lib, and `md_gpu` bin
                 * GLSL -> SPIR-V compilation (`glslc -O --target-env=vulkan1.1`) + `spirv-val` on all 14 shaders
  3. test      - Runs the full `md` Rust/Rattle unit test suite (19 tests).
  4. energy    - Deterministic NVE energy & momentum conservation suite across:
                 * Neutral LJ fluid (`nlist`, `cluster-f64`, `cluster-f32`, 1 & 2 threads)
                 * Charged LJ + Smooth PME (`nlist`, `cluster-f64`, `cluster-f32`)
                 * Rigid SPC/E Water + SETTLE + PME (`cluster-f64`, `cluster-f32`, 1 & 2 threads)
                 * Flexible SPC/Fw Water + Harmonic Bonds/Angles + PME (`cluster-f64`, `cluster-f32`, 1 & 2 threads)
"""

import argparse
import glob
import math
import os
import py_compile
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH_DIR = os.path.join(ROOT, "benchmarks")
if BENCH_DIR not in sys.path:
    sys.path.insert(0, BENCH_DIR)


def strip_rattle(code: str) -> str:
    """Strips Rattle-only proof annotations so `.rt` modules compile with standard `rustc`."""
    code = re.sub(r"#!?\[(targets\([^)]*\)|total(?:\([^)]*\))?|dialect\([^)]*\)|partial)\]\s*\n?", "", code)
    code = re.sub(r"ghost\s*\{[^}]*\}\s*;\s*\n?", "", code)
    code = re.sub(r"ghost\s+[a-zA-Z0-9_]+\s*:\s*\{[^}]*\}\s*,?\s*\n?", "", code)
    code = re.sub(r"ghost\s+gives\s*=\s*\{[^}]*\}\s*;\s*\n?", "", code)
    code = re.sub(r"ensures(?:\s+[a-zA-Z0-9_]+)?\s*\{[^}]*\}\s*\n?", "", code)
    code = re.sub(r"requires(?:\s+[a-zA-Z0-9_]+)?\s*\{[^}]*\}\s*\n?", "", code)
    return code


def run(cmd, *, cwd=None, check=True, capture=False):
    print(f"  $ {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, cwd=cwd, check=check, capture_output=capture, text=True)


def stage_rust_sources(build_dir: str, *, use_real_simd: bool) -> tuple[str, str]:
    """Stages stripped `.rt` -> `.rs` sources into `build_dir`."""
    md_src = os.path.join(build_dir, "md", "src")
    sim_src = os.path.join(build_dir, "sim", "src")
    os.makedirs(md_src, exist_ok=True)
    os.makedirs(sim_src, exist_ok=True)

    for path in sorted(glob.glob(os.path.join(ROOT, "md", "src", "*.rt"))):
        name = os.path.basename(path)
        if name == "simd_ops.rt" and not use_real_simd:
            continue
        with open(path, encoding="utf-8") as f:
            code = strip_rattle(f.read())
        if name == "lib.rt" and use_real_simd:
            code = "#![feature(portable_simd)]\n" + code
        with open(os.path.join(md_src, name[:-3] + ".rs"), "w", encoding="utf-8") as f:
            f.write(code)

    if not use_real_simd:
        from bench_supercritical_4000 import AVX2_SIMD_OPS_SHIM

        with open(os.path.join(md_src, "simd_ops.rs"), "w", encoding="utf-8") as f:
            f.write(AVX2_SIMD_OPS_SHIM)

    with open(os.path.join(ROOT, "sim", "src", "main.rt"), encoding="utf-8") as f:
        code = strip_rattle(f.read())
    with open(os.path.join(sim_src, "main.rs"), "w", encoding="utf-8") as f:
        f.write(code)

    return os.path.join(md_src, "lib.rs"), os.path.join(sim_src, "main.rs")


def find_clippy_driver() -> str:
    """Finds the `clippy-driver` matching the active `rustc` sysroot (works locally & on GH Actions)."""
    res = subprocess.run(["rustc", "--print", "sysroot"], capture_output=True, text=True)
    if res.returncode == 0:
        cand = os.path.join(res.stdout.strip(), "bin", "clippy-driver")
        if os.path.exists(cand):
            return cand
    found = shutil.which("clippy-driver")
    if found:
        return found
    raise RuntimeError("clippy-driver not found; install the `clippy` rustup component")


def find_nightly_toolchain() -> str | None:
    """Returns a `+<toolchain>` arg for an installed nightly rustc, or None."""
    env_tc = os.environ.get("RATTLE_CI_NIGHTLY")
    if env_tc:
        return env_tc if env_tc.startswith("+") else f"+{env_tc}"
    res = subprocess.run(["rustup", "toolchain", "list"], capture_output=True, text=True)
    if res.returncode != 0:
        return None
    for line in res.stdout.splitlines():
        tc = line.split()[0]
        if tc.startswith("nightly"):
            return f"+{tc}"
    return None


def cpu_has_avx2() -> bool:
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            text = f.read()
        return "avx2" in text and "fma" in text
    except OSError:
        return False


def rustc_target_flags() -> list[str]:
    if cpu_has_avx2():
        return ["-C", "target-feature=+avx2,+fma"]
    return []


def check_antt_static() -> list[str]:
    """Static consistency & hygiene audit of `.antt`, `BUILD.bazel`, and `system.rt` invariants."""
    errors: list[str] = []

    # 1. Check Bazel files never disable proofs
    for bzl in [os.path.join(ROOT, "md", "BUILD.bazel"), os.path.join(ROOT, "sim", "BUILD.bazel")]:
        with open(bzl, encoding="utf-8") as f:
            txt = f.read()
        if re.search(r"proved\s*=\s*False", txt):
            errors.append(f"{bzl}: contains forbidden `proved = False`")
        if re.search(r"\bunproved\s*=", txt):
            errors.append(f"{bzl}: contains forbidden `unproved =`")

    # 2. Check all .antt files for balanced delimiters, no holes/axioms
    antt_files = sorted(glob.glob(os.path.join(ROOT, "md", "**", "*.antt"), recursive=True))
    if not antt_files:
        errors.append("No .antt files found under md/")
    for path in antt_files:
        with open(path, encoding="utf-8") as f:
            raw = f.read()
        # Strip `--` line comments
        stripped = "\n".join(line.split("--", 1)[0] for line in raw.splitlines())
        if re.search(r"\?[a-zA-Z_][a-zA-Z0-9_]*", stripped):
            errors.append(f"{path}: contains unfinished AnTT proof hole `?name`")
        if re.search(r"\baxiom\b", stripped):
            errors.append(f"{path}: contains forbidden `axiom` declaration")

        pairs = {"(": ")", "{": "}", "[": "]"}
        closing = {v: k for k, v in pairs.items()}
        stack: list[tuple[str, int]] = []
        for lineno, line in enumerate(stripped.splitlines(), 1):
            for ch in line:
                if ch in pairs:
                    stack.append((ch, lineno))
                elif ch in closing:
                    if not stack or stack[-1][0] != closing[ch]:
                        errors.append(f"{path}:{lineno}: unmatched `{ch}`")
                        break
                    stack.pop()
        for ch, lineno in stack:
            errors.append(f"{path}:{lineno}: unclosed `{ch}`")

    # 3. Cross-check Invariants.antt loop names against labels in md/src/system.rt
    with open(os.path.join(ROOT, "md", "src", "system.rt"), encoding="utf-8") as f:
        sys_src = f.read()
    with open(os.path.join(ROOT, "md", "proofs", "Invariants.antt"), encoding="utf-8") as f:
        inv_src = f.read()

    sys_labels = set(re.findall(r"'([a-zA-Z_][a-zA-Z0-9_]*)\s*:\s*(?:while|for|loop)\b", sys_src))
    inv_fields = set(re.findall(r"^\s{2}([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*λ\s+now\.", inv_src, re.MULTILINE))
    missing_in_inv = sys_labels - inv_fields
    stale_in_inv = inv_fields - sys_labels
    if missing_in_inv:
        errors.append(f"Invariants.antt missing loop invariants for system.rt labels: {sorted(missing_in_inv)}")
    if stale_in_inv:
        errors.append(f"Invariants.antt references nonexistent system.rt loop labels: {sorted(stale_in_inv)}")

    # 4. Verify all 5 System ghost length fields are preserved in &mut self loop invariants
    ghost_vecs = ["velocities", "forces", "charges", "atom_energy", "atom_virial"]
    mut_blocks = re.findall(
        r"abbrev pub (system-impl-System-(?:zero_momentum|rescale_temperature|compute_forces_\w+|step_velocity_verlet|apply_berendsen_thermostat))[\s\S]*?^}",
        inv_src,
        re.MULTILINE,
    )
    if len(mut_blocks) < 6:
        errors.append(f"Expected >= 6 &mut self System invariant blocks in Invariants.antt, found {len(mut_blocks)}")
    for block_match in re.finditer(
        r"abbrev pub (system-impl-System-(?:zero_momentum|rescale_temperature|compute_forces_\w+|step_velocity_verlet|apply_berendsen_thermostat))[\s\S]*?^}",
        inv_src,
        re.MULTILINE,
    ):
        name = block_match.group(1)
        body = block_match.group(0)
        for field in ghost_vecs:
            if f"self.old.{field}" not in body:
                errors.append(f"Invariants.antt `{name}` does not preserve `self.old.{field}` length invariant")

    return errors


def check_file_hygiene() -> list[str]:
    """Checks UTF-8, LF line endings, no tabs, no trailing whitespace, and EOF newline."""
    errors: list[str] = []
    patterns = [
        "md/src/*.rt",
        "sim/src/*.rt",
        "md/specs/*.antt",
        "md/proofs/*.antt",
        "md/BUILD.bazel",
        "sim/BUILD.bazel",
        "gpu/src/*.rs",
        "gpu/shaders/*.comp",
        "scripts/*.py",
        "benchmarks/*.py",
        ".github/workflows/*.yml",
    ]
    files = sorted({p for pat in patterns for p in glob.glob(os.path.join(ROOT, pat))})
    for path in files:
        rel = os.path.relpath(path, ROOT)
        with open(path, "rb") as f:
            raw = f.read()
        if b"\r\n" in raw:
            errors.append(f"{rel}: contains CRLF line endings")
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as e:
            errors.append(f"{rel}: invalid UTF-8 ({e})")
            continue
        if text and not text.endswith("\n"):
            errors.append(f"{rel}: missing trailing newline at EOF")
        for lineno, line in enumerate(text.splitlines(), 1):
            if "\t" in line:
                errors.append(f"{rel}:{lineno}: contains tab character")
                break
            if line.endswith(" "):
                errors.append(f"{rel}:{lineno}: trailing whitespace")
                break
    return errors


def do_style(build_dir: str) -> None:
    print("\n=== [STYLE] rustfmt + clippy + AnTT static audit + Python & file hygiene ===", flush=True)

    # 1. File hygiene
    hygiene_errs = check_file_hygiene()
    if hygiene_errs:
        for e in hygiene_errs:
            print(f"  ERROR: {e}", file=sys.stderr)
        sys.exit(1)
    print("  File hygiene (UTF-8, LF, no tabs/trailing WS): OK")

    # 2. Python syntax check
    py_files = sorted(glob.glob(os.path.join(ROOT, "benchmarks", "*.py")) + glob.glob(os.path.join(ROOT, "scripts", "*.py")))
    for idx, pf in enumerate(py_files):
        py_compile.compile(pf, cfile=os.path.join(build_dir, f"check_{idx}.pyc"), doraise=True)
    print(f"  Python syntax check ({len(py_files)} files): OK")

    # 3. rustfmt --check on gpu/src/*.rs
    gpu_rs = sorted(glob.glob(os.path.join(ROOT, "gpu", "src", "*.rs")))
    run(["rustfmt", "--edition", "2024", "--check", *gpu_rs])
    print("  rustfmt --check (gpu/src/*.rs): OK")

    # 4. AnTT spec/proof static consistency
    antt_errs = check_antt_static()
    if antt_errs:
        for e in antt_errs:
            print(f"  ERROR: {e}", file=sys.stderr)
        sys.exit(1)
    print("  AnTT specs/proofs static consistency: OK")

    # 5. clippy-driver (-D warnings on rustc warnings + correctness + suspicious)
    md_lib, sim_main = stage_rust_sources(build_dir, use_real_simd=False)
    lib_md = os.path.join(build_dir, "libmd_clippy.rlib")
    bin_sim = os.path.join(build_dir, "md_sim_clippy")
    lib_gpu = os.path.join(build_dir, "libmd_gpu_clippy.rlib")
    bin_gpu = os.path.join(build_dir, "md_gpu_clippy")

    clippy_flags = [
        "--edition=2024",
        *rustc_target_flags(),
        "-D", "warnings",
        "-W", "clippy::correctness",
        "-W", "clippy::suspicious",
        "-A", "unused_labels",
        "-A", "clippy::approx_constant",
        "-A", "clippy::style",
        "-A", "clippy::complexity",
        "-A", "clippy::perf",
    ]
    clippy = find_clippy_driver()
    run([clippy, *clippy_flags, "--crate-type=lib", "--crate-name=md", md_lib, "-o", lib_md])
    run([clippy, *clippy_flags, "--extern", f"md={lib_md}", sim_main, "-o", bin_sim])
    if shutil.which("glslc") or os.path.exists("/usr/lib/libvulkan.so") or os.path.exists("/usr/lib/x86_64-linux-gnu/libvulkan.so"):
        run([
            clippy, *clippy_flags, "--crate-type=lib", "--crate-name=md_gpu",
            "--extern", f"md={lib_md}", os.path.join(ROOT, "gpu", "src", "lib.rs"),
            "-o", lib_gpu, "-l", "vulkan",
        ])
        run([
            clippy, *clippy_flags,
            "--extern", f"md={lib_md}", "--extern", f"md_gpu={lib_gpu}",
            os.path.join(ROOT, "gpu", "src", "main.rs"),
            "-o", bin_gpu, "-l", "vulkan",
        ])
    print("  clippy-driver (-D warnings, correctness + suspicious): OK")


def do_typecheck(build_dir: str) -> tuple[str, str]:
    print("\n=== [TYPECHECK] Nightly portable_simd + Stable release + Vulkan SPIR-V ===", flush=True)

    # 1. Nightly portable_simd check on REAL md/src/simd_ops.rt (no shim!)
    nightly = find_nightly_toolchain()
    if nightly:
        n_dir = os.path.join(build_dir, "nightly")
        n_md_lib, n_sim_main = stage_rust_sources(n_dir, use_real_simd=True)
        n_rlib = os.path.join(n_dir, "libmd.rlib")
        n_bin = os.path.join(n_dir, "md_sim")
        n_flags = ["--edition=2024", "-D", "warnings", "-A", "unused_labels"]
        run(["rustc", nightly, *n_flags, "--crate-type=lib", "--crate-name=md", n_md_lib, "-o", n_rlib])
        run(["rustc", nightly, *n_flags, "--extern", f"md={n_rlib}", n_sim_main, "-o", n_bin])
        print(f"  Nightly portable_simd static typecheck ({nightly}, real simd_ops.rt): OK")
    else:
        print("  WARNING: No nightly rustc installed; skipping real simd_ops.rt portable_simd check")

    # 2. Stable release build of md + md_sim
    ver = subprocess.run(["rustc", "--version"], capture_output=True, text=True, check=True).stdout.strip()
    print(f"  Default toolchain: {ver}")
    s_dir = os.path.join(build_dir, "stable")
    md_lib, sim_main = stage_rust_sources(s_dir, use_real_simd=False)
    lib_md = os.path.join(s_dir, "libmd.rlib")
    bin_sim = os.path.join(s_dir, "md_sim")
    flags = ["--edition=2024", "-C", "opt-level=3", *rustc_target_flags(), "-D", "warnings", "-A", "unused_labels"]
    run(["rustc", *flags, "--crate-type=lib", "--crate-name=md", md_lib, "-o", lib_md])
    run(["rustc", *flags, "--extern", f"md={lib_md}", sim_main, "-o", bin_sim])
    print("  Stable release build (md + md_sim): OK")

    # 3. Compile & validate all 14 GLSL compute shaders -> SPIR-V
    spv_dir = os.path.join(build_dir, "spv")
    os.makedirs(spv_dir, exist_ok=True)
    shaders = sorted(glob.glob(os.path.join(ROOT, "gpu", "shaders", "*.comp")))
    if not shaders:
        raise RuntimeError("No GLSL compute shaders found under gpu/shaders/")
    for src in shaders:
        name = os.path.splitext(os.path.basename(src))[0]
        spv = os.path.join(spv_dir, f"{name}.spv")
        run(["glslc", "-O", "--target-env=vulkan1.1", src, "-o", spv])
        run(["spirv-val", spv])
    print(f"  Vulkan GLSL -> SPIR-V compile + spirv-val ({len(shaders)} shaders): OK")

    # 4. Build Vulkan GPU Rust crate & binary (`md_gpu`)
    lib_gpu = os.path.join(s_dir, "libmd_gpu.rlib")
    bin_gpu = os.path.join(s_dir, "md_gpu")
    run([
        "rustc", *flags, "--crate-type=lib", "--crate-name=md_gpu",
        "--extern", f"md={lib_md}", os.path.join(ROOT, "gpu", "src", "lib.rs"),
        "-o", lib_gpu, "-l", "vulkan",
    ])
    run([
        "rustc", *flags, "--extern", f"md={lib_md}", "--extern", f"md_gpu={lib_gpu}",
        os.path.join(ROOT, "gpu", "src", "main.rs"),
        "-o", bin_gpu, "-l", "vulkan",
    ])
    print("  Vulkan GPU crate build (libmd_gpu + md_gpu): OK")
    return lib_md, bin_sim


def do_unit_tests(build_dir: str) -> None:
    print("\n=== [UNIT TESTS] Building and running all `md` tests ===", flush=True)
    t_dir = os.path.join(build_dir, "tests")
    md_lib, _ = stage_rust_sources(t_dir, use_real_simd=False)
    test_bin = os.path.join(t_dir, "md_test")
    flags = ["--edition=2024", "-C", "opt-level=3", *rustc_target_flags(), "-A", "warnings"]
    run(["rustc", *flags, "--test", "--crate-name=md", md_lib, "-o", test_bin])
    run([test_bin, "--test-threads=2"])
    print("  Unit tests: OK")


def ols_slope(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den > 0.0 else 0.0


def parse_nve_series(stdout: str) -> tuple[list[float], list[float], float, float]:
    times: list[float] = []
    energies: list[float] = []
    max_rel = None
    p_cm = None
    for line in stdout.splitlines():
        if line.startswith("NVE "):
            cols = line.split()
            times.append(float(cols[2]))
            energies.append(float(cols[5]))
        elif line.startswith("# NVE summary"):
            m_de = re.search(r"max\|dE/E0\|=([0-9.eE+-]+)", line)
            m_p = re.search(r"\|P_cm\|=([0-9.eE+-]+)", line)
            if m_de:
                max_rel = float(m_de.group(1))
            if m_p:
                p_cm = float(m_p.group(1))
    if not energies or max_rel is None or p_cm is None:
        raise RuntimeError(f"Failed to parse NVE output:\n{stdout[-800:]}")
    return times, energies, max_rel, p_cm


def do_energy_tests(build_dir: str, md_sim: str | None = None) -> None:
    print("\n=== [ENERGY CONSERVATION] Deterministic NVE Energy & Momentum Tests ===", flush=True)
    if md_sim is None or not os.path.exists(md_sim):
        s_dir = os.path.join(build_dir, "stable")
        md_lib, sim_main = stage_rust_sources(s_dir, use_real_simd=False)
        lib_md = os.path.join(s_dir, "libmd.rlib")
        md_sim = os.path.join(s_dir, "md_sim")
        flags = ["--edition=2024", "-C", "opt-level=3", *rustc_target_flags(), "-A", "warnings"]
        run(["rustc", *flags, "--crate-type=lib", "--crate-name=md", md_lib, "-o", lib_md])
        run(["rustc", *flags, "--extern", f"md={lib_md}", sim_main, "-o", md_sim])

    st_dir = os.path.join(build_dir, "states")
    os.makedirs(st_dir, exist_ok=True)

    # Pre-equilibrate 4 canonical states once so every engine starts identically
    states = {
        "lj": (
            os.path.join(st_dir, "lj_256.state"),
            ["--cells", "4", "--density", "0.7", "--temp", "2.0", "--dt", "0.005", "--equil", "150", "--seed", "42"],
            256,
        ),
        "coul": (
            os.path.join(st_dir, "coul_256.state"),
            ["--cells", "4", "--density", "0.7", "--temp", "2.0", "--dt", "0.004", "--charge", "0.7", "--pme-grid", "24", "--equil", "100", "--seed", "42"],
            256,
        ),
        "spce": (
            os.path.join(st_dir, "spce_216.state"),
            ["--water", "spce", "--molecules-side", "6", "--cutoff", "0.75", "--pme-grid", "24", "--equil", "200", "--tau", "0.02", "--seed", "42"],
            648,
        ),
        "spcfw": (
            os.path.join(st_dir, "spcfw_216.state"),
            ["--water", "spcfw", "--molecules-side", "6", "--cutoff", "0.75", "--pme-grid", "24", "--equil", "300", "--tau", "0.02", "--seed", "42"],
            648,
        ),
    }

    for key, (path, args, _) in states.items():
        run([md_sim, *args, "--steps", "0", "--engine", "nlist", "--dump-state", path], capture=True)

    # Notes on thresholds:
    # - Pairwise LJ forces satisfy Newton's 3rd law exactly, so f64 engines preserve |P_cm| < 1e-10
    #   and f32 engines < 1e-3.
    # - Smooth PME uses exact analytical B-spline differentiation (preserving energy to ~1e-5..1e-4,
    #   just like GROMACS/OpenMM analytical PME), which has a small O(h^4) grid-aliasing net force
    #   (|v_cm| = |P_cm|/M_tot ~ 1e-4 nm/ps for water at K=24, i.e. < 0.03% of thermal velocity).
    # - Cross-engine E0 agreement is also checked against the first (reference f64) engine per state.
    #
    # (label, state_key, extra_args, steps, print_every, max_rel_dE_lim, max_slope_per_atom, max_pcm, e0_rel_lim)
    cases = [
        ("LJ 256 nlist (f64)",           "lj",    ["--engine", "nlist"],                                                          1000, 100, 2.0e-3, 3.0e-4, 1.0e-10, 0.0),
        ("LJ 256 cluster-f64 (1t)",      "lj",    ["--engine", "cluster-f64", "--threads", "1"],                                  1000, 100, 2.0e-3, 3.0e-4, 1.0e-10, 1.0e-9),
        ("LJ 256 cluster-f64 (2t)",      "lj",    ["--engine", "cluster-f64", "--threads", "2"],                                  1000, 100, 2.0e-3, 3.0e-4, 1.0e-10, 1.0e-9),
        ("LJ 256 cluster-f32 (1t)",      "lj",    ["--engine", "cluster-f32", "--threads", "1"],                                  1000, 100, 2.0e-3, 5.0e-4, 1.0e-3,  1.0e-4),
        ("LJ 256 cluster-f32 (2t)",      "lj",    ["--engine", "cluster-f32", "--threads", "2"],                                  1000, 100, 2.0e-3, 5.0e-4, 1.0e-3,  1.0e-4),
        ("LJ 256 cl-f64 (dt/2=0.0025)",  "lj",    ["--engine", "cluster-f64", "--threads", "1", "--dt", "0.0025"],                2000, 200, 5.0e-4, 1.0e-4, 1.0e-10, 1.0e-9),
        ("Coulomb+PME 256 nlist (f64)",  "coul",  ["--engine", "nlist", "--pme-grid", "24"],                                       500,  50, 1.0e-3, 5.0e-4, 1.0e-1,  0.0),
        ("Coulomb+PME 256 cl-f64 (1t)",  "coul",  ["--engine", "cluster-f64", "--pme-grid", "24"],                                 500,  50, 1.0e-3, 5.0e-4, 1.0e-1,  1.0e-9),
        ("Coulomb+PME 256 cl-f32 (2t)",  "coul",  ["--engine", "cluster-f32", "--pme-grid", "24", "--threads", "2"],               500,  50, 2.0e-3, 1.0e-3, 1.0e-1,  1.0e-4),
        ("SPC/E 216 H2O cl-f64 (1t)",    "spce",  ["--water", "spce", "--cutoff", "0.75", "--pme-grid", "24", "--engine", "cluster-f64"], 500, 50, 5.0e-4, 5.0e-3, 2.0, 0.0),
        ("SPC/E 216 H2O cl-f32 (2t)",    "spce",  ["--water", "spce", "--cutoff", "0.75", "--pme-grid", "24", "--engine", "cluster-f32", "--threads", "2"], 500, 50, 1.0e-3, 1.0e-2, 2.0, 1.0e-4),
        ("SPC/Fw 216 H2O cl-f64 (1t)",   "spcfw", ["--water", "spcfw", "--cutoff", "0.75", "--pme-grid", "24", "--engine", "cluster-f64"], 500, 50, 5.0e-4, 1.0e-2, 2.0, 0.0),
        ("SPC/Fw 216 H2O cl-f32 (2t)",   "spcfw", ["--water", "spcfw", "--cutoff", "0.75", "--pme-grid", "24", "--engine", "cluster-f32", "--threads", "2"], 500, 50, 1.0e-3, 2.0e-2, 2.0, 1.0e-4),
    ]

    print(f"  {'Case':<30} {'E0':>12} {'max|dE/E0|':>11} {'|dE/dt|/N':>11} {'|P_cm|':>10} {'|dE0/E0|':>9}  Status")
    print("  " + "-" * 97)
    ref_e0: dict[str, float] = {}
    failures: list[str] = []
    for label, key, extra, steps, pevery, lim_de, lim_slope, lim_p, lim_e0 in cases:
        state_path, _, n_atoms = states[key]
        cmd = [
            md_sim, "--load-state", state_path, "--equil", "0",
            "--steps", str(steps), "--print-every", str(pevery), *extra,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        times, energies, max_rel, p_cm = parse_nve_series(res.stdout)
        slope_per_atom = abs(ols_slope(times, energies)) / n_atoms
        e0 = energies[0]
        if key not in ref_e0:
            ref_e0[key] = e0
        e0_rel = abs(e0 - ref_e0[key]) / max(abs(ref_e0[key]), 1.0)
        e0_ok = True if lim_e0 == 0.0 else (e0_rel <= lim_e0)
        ok = (
            math.isfinite(max_rel)
            and math.isfinite(slope_per_atom)
            and math.isfinite(p_cm)
            and max_rel <= lim_de
            and slope_per_atom <= lim_slope
            and p_cm <= lim_p
            and e0_ok
        )
        status = "PASS" if ok else "FAIL"
        print(f"  {label:<30} {e0:12.3f} {max_rel:11.3e} {slope_per_atom:11.3e} {p_cm:10.2e} {e0_rel:9.2e}  {status}")
        if not ok:
            failures.append(
                f"{label}: max|dE/E0|={max_rel:.3e} (lim {lim_de:.1e}), "
                f"|dE/dt|/N={slope_per_atom:.3e} (lim {lim_slope:.1e}), "
                f"|P_cm|={p_cm:.2e} (lim {lim_p:.1e}), "
                f"|dE0/E0|={e0_rel:.2e} (lim {lim_e0:.1e})"
            )

    if failures:
        print("\nENERGY CONSERVATION FAILURES:", file=sys.stderr)
        for f in failures:
            print(f"  - {f}", file=sys.stderr)
        sys.exit(1)
    print(f"  All {len(cases)} NVE energy, momentum & cross-engine consistency tests passed!")


def main() -> None:
    parser = argparse.ArgumentParser(description="CI checks for rattle-md")
    parser.add_argument(
        "--check",
        choices=["style", "typecheck", "test", "energy", "all"],
        default="all",
    )
    args = parser.parse_args()

    build_dir = tempfile.mkdtemp(prefix="rattle_md_ci_")
    try:
        md_sim = None
        if args.check in ("style", "all"):
            do_style(build_dir)
        if args.check in ("typecheck", "all"):
            _, md_sim = do_typecheck(build_dir)
        if args.check in ("test", "all"):
            do_unit_tests(build_dir)
        if args.check in ("energy", "all"):
            do_energy_tests(build_dir, md_sim=md_sim)
    finally:
        shutil.rmtree(build_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
