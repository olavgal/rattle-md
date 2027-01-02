#!/usr/bin/env python3
"""The `rattle-md` CI script does static checks, compiles all binaries, and validates physics.

The script does nine checks:

1. `style`: Examine `rustfmt` alignment (`gpu/src/*.rs`, `cuda/src/*.rs`, and `cli/src/*.rs`), Clippy warnings, AnTT static parity, Python syntax (`py_compile`), and UTF-8 file lines.
2. `antt`: Examine `md/specs` and `md/proofs` with the `antt` binary. The script does not do this check when the `antt` binary or the Rattle toolchain source is not available.
3. `typecheck`: Compile `md/src/simd_ops.rt` with nightly `rustc`, compile stable `md`, `md_gpu`, `md_cuda`, and `rattle` binaries, and validate all SPIR-V shaders.
4. `consistency`: Examine the `unsafe` boundary, Vulkan ABI, SIMD shim parity, `README.md` links, CLI flags, water model parameters, and deterministic output.
5. `trust`: Make sure that `strip_rattle` only removes annotations. Compare each operation of the AVX2 and FMA shim with scalar code (`scripts/simd_parity.rs`).
6. `test`: Operate all unit tests in the `md` crate.
7. `energy`: Validate deterministic NVE energy and momentum for neutral LJ, charged LJ with PME, rigid `SPC/E` water, and flexible `SPC/Fw` water.
8. `memory`: Measure maximum `RAM` of `md_sim` for large LJ and `SPC/E` systems against set limits.
9. `proof`: Prove `md`, its tests and `md_sim` with the Rattle compiler and `bazel`. The script does not do this check when `bazel` or the compiler is not available.
"""

import argparse
import glob
import ast
import json
import math
import os
import py_compile
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH_DIR = os.path.join(ROOT, "benchmarks")
if BENCH_DIR not in sys.path:
    sys.path.insert(0, BENCH_DIR)


def strip_rattle(code: str) -> str:
    """Remove Rattle proof annotations to compile `.rt` modules with standard `rustc`."""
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


def load_avx2_simd_shim() -> str:
    """The function reads `AVX2_SIMD_OPS_SHIM` from `benchmarks/bench_supercritical_4000.py` with standard Python only."""
    shim_path = os.path.join(BENCH_DIR, "bench_supercritical_4000.py")
    tree = ast.parse(open(shim_path, encoding="utf-8").read(), filename=shim_path)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "AVX2_SIMD_OPS_SHIM":
                    if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                        return node.value.value
    raise RuntimeError(f"AVX2_SIMD_OPS_SHIM not found in {shim_path}")


def stage_rust_sources(build_dir: str, *, use_real_simd: bool, checked: bool = False) -> tuple[str, str]:
    """Write clean `.rs` files from `.rt` sources into `build_dir`.

    With `checked`, the threads use locks, and a simulation stops if two threads use one value at the same time (`shared.rt`).
    """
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

    if not checked:
        shutil.copy(os.path.join(ROOT, "md", "shim", "shared.rs"), os.path.join(md_src, "shared.rs"))

    if not use_real_simd:
        with open(os.path.join(md_src, "simd_ops.rs"), "w", encoding="utf-8") as f:
            f.write(load_avx2_simd_shim())

    with open(os.path.join(ROOT, "sim", "src", "main.rt"), encoding="utf-8") as f:
        code = strip_rattle(f.read())
    with open(os.path.join(sim_src, "main.rs"), "w", encoding="utf-8") as f:
        f.write(code)

    return os.path.join(md_src, "lib.rs"), os.path.join(sim_src, "main.rs")


def find_clippy_driver() -> str:
    """Find the `clippy-driver` binary for the active `rustc` toolchain."""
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
    """Give a `+<toolchain>` argument for an installed nightly `rustc`, or `None`."""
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
    """Give the options for the fast binaries.

    Without `force-frame-pointers`, `rustc` does not align the stack of the SIMD kernels. In some binaries, many `V8` and `V4`
    values are then in two cache lines. This makes water up to 15 % slower.
    """
    if cpu_has_avx2():
        return ["-C", "target-feature=+avx2,+fma", "-C", "force-frame-pointers=yes"]
    return []


def check_antt_static() -> list[str]:
    """The function examines `.antt`, `BUILD.bazel`, and `system.rt` files for static invariant parity."""
    errors: list[str] = []

    # 1. Make sure Bazel files do not contain `proved = False` or `unproved`.
    for bzl in [os.path.join(ROOT, "md", "BUILD.bazel"), os.path.join(ROOT, "sim", "BUILD.bazel")]:
        with open(bzl, encoding="utf-8") as f:
            txt = f.read()
        if re.search(r"proved\s*=\s*False", txt):
            errors.append(f"{bzl}: contains forbidden `proved = False`")
        if re.search(r"\bunproved\s*=", txt):
            errors.append(f"{bzl}: contains forbidden `unproved =`")

    # 2. Examine all `.antt` files for balanced delimiters and no holes or axioms.
    antt_files = sorted(glob.glob(os.path.join(ROOT, "md", "**", "*.antt"), recursive=True))
    if not antt_files:
        errors.append("No .antt files found under md/")
    for path in antt_files:
        with open(path, encoding="utf-8") as f:
            raw = f.read()
        # The parser removes `--` comments from each line.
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

    # 3. Compare loop names in `Invariants.antt` with loop names in `md/src`. Each loop with a name in `system.rt` must have an invariant.
    # Most loops in the other modules have no invariant. Thus the script examines only that its names in the file are correct.
    with open(os.path.join(ROOT, "md", "src", "system.rt"), encoding="utf-8") as f:
        sys_src = f.read()
    all_src = ""
    for path in sorted(glob.glob(os.path.join(ROOT, "md", "src", "*.rt"))):
        with open(path, encoding="utf-8") as f:
            all_src += f.read()
    with open(os.path.join(ROOT, "md", "proofs", "Invariants.antt"), encoding="utf-8") as f:
        inv_src = f.read()

    sys_labels = set(re.findall(r"'([a-zA-Z_][a-zA-Z0-9_]*)\s*:\s*(?:while|for|loop)\b", sys_src))
    all_labels = set(re.findall(r"'([a-zA-Z_][a-zA-Z0-9_]*)\s*:\s*(?:while|for|loop)\b", all_src))
    inv_fields = set(re.findall(r"^\s{2}([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*λ\s+now\.", inv_src, re.MULTILINE))
    missing_in_inv = sys_labels - inv_fields
    stale_in_inv = inv_fields - all_labels
    if missing_in_inv:
        errors.append(f"Invariants.antt missing loop invariants for system.rt labels: {sorted(missing_in_inv)}")
    if stale_in_inv:
        errors.append(f"Invariants.antt references nonexistent loop labels: {sorted(stale_in_inv)}")

    # 4. Make sure `&mut self` loop invariants keep all 5 ghost length fields.
    ghost_vecs = ["velocities", "forces", "charges", "atom_energy", "atom_virial"]
    mut_blocks = re.findall(
        r"abbrev pub (system-impl-System-(?:zero_momentum|rescale_temperature|compute_forces_\w+|kick_and_drift|end_step|scale_velocities))[\s\S]*?^}",
        inv_src,
        re.MULTILINE,
    )
    if len(mut_blocks) < 7:
        errors.append(f"Expected >= 7 &mut self System invariant blocks in Invariants.antt, found {len(mut_blocks)}")
    for block_match in re.finditer(
        r"abbrev pub (system-impl-System-(?:zero_momentum|rescale_temperature|compute_forces_\w+|kick_and_drift|end_step|scale_velocities))[\s\S]*?^}",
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
    """Examine files for UTF-8, `LF` lines, no tabs, no end whitespace, and last newline."""
    errors: list[str] = []
    patterns = [
        "md/src/*.rt",
        "sim/src/*.rt",
        "md/specs/*.antt",
        "md/proofs/*.antt",
        "scripts/antt_models/*.antt",
        "md/BUILD.bazel",
        "sim/BUILD.bazel",
        "gpu/src/*.rs",
        "gpu/shaders/*.comp",
        "cuda/src/*.rs",
        "cuda/src/*.cu",
        "cli/src/*.rs",
        "python/rattle_md/*.py",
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

    # 1. Examine file bytes and lines.
    hygiene_errs = check_file_hygiene()
    if hygiene_errs:
        for e in hygiene_errs:
            print(f"  ERROR: {e}", file=sys.stderr)
        sys.exit(1)
    print("  File hygiene (UTF-8, LF, no tabs/trailing WS): OK")

    # 2. Examine Python syntax.
    py_files = sorted(
        glob.glob(os.path.join(ROOT, "benchmarks", "*.py"))
        + glob.glob(os.path.join(ROOT, "scripts", "*.py"))
        + glob.glob(os.path.join(ROOT, "python", "rattle_md", "*.py"))
    )
    for idx, pf in enumerate(py_files):
        py_compile.compile(pf, cfile=os.path.join(build_dir, f"check_{idx}.pyc"), doraise=True)
    print(f"  Python syntax check ({len(py_files)} files): OK")

    # Step 3: The script validates `rustfmt` output on `gpu/src/*.rs`, `cuda/src/*.rs`, and `cli/src/*.rs`.
    gpu_rs = sorted(glob.glob(os.path.join(ROOT, "gpu", "src", "*.rs")))
    cuda_rs = sorted(glob.glob(os.path.join(ROOT, "cuda", "src", "*.rs")))
    cli_rs = sorted(glob.glob(os.path.join(ROOT, "cli", "src", "*.rs")))
    run(["rustfmt", "--edition", "2024", "--check", *gpu_rs, *cuda_rs, *cli_rs])
    print("  rustfmt --check (gpu/src/*.rs + cuda/src/*.rs + cli/src/*.rs): OK")

    # Step 4: The script examines static parity of AnTT specs and proofs.
    antt_errs = check_antt_static()
    if antt_errs:
        for e in antt_errs:
            print(f"  ERROR: {e}", file=sys.stderr)
        sys.exit(1)
    print("  AnTT specs/proofs static consistency: OK")

    # Step 5: The script operates `clippy-driver` with `-D warnings` on all crates.
    md_lib, sim_main = stage_rust_sources(build_dir, use_real_simd=False)
    lib_md = os.path.join(build_dir, "libmd_clippy.rlib")
    bin_sim = os.path.join(build_dir, "md_sim_clippy")
    lib_gpu = os.path.join(build_dir, "libmd_gpu_clippy.rlib")
    bin_gpu = os.path.join(build_dir, "md_gpu_clippy")
    lib_cuda = os.path.join(build_dir, "libmd_cuda_clippy.rlib")
    bin_cuda = os.path.join(build_dir, "md_cuda_clippy")
    bin_cli = os.path.join(build_dir, "rattle_clippy")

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
    run([
        clippy, *clippy_flags, "--crate-type=lib", "--crate-name=md_cuda",
        "--extern", f"md={lib_md}", os.path.join(ROOT, "cuda", "src", "lib.rs"),
        "-o", lib_cuda,
    ])
    run([
        clippy, *clippy_flags,
        "--extern", f"md={lib_md}", "--extern", f"md_cuda={lib_cuda}",
        os.path.join(ROOT, "cuda", "src", "main.rs"),
        "-o", bin_cuda,
    ])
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
        run([
            clippy, *clippy_flags, "--cfg", "gpu", "--cfg", "cuda",
            "--extern", f"md={lib_md}", "--extern", f"md_gpu={lib_gpu}", "--extern", f"md_cuda={lib_cuda}",
            os.path.join(ROOT, "cli", "src", "main.rs"),
            "-o", bin_cli, "-l", "vulkan",
        ])
    else:
        run([
            clippy, *clippy_flags, "--cfg", "cuda",
            "--extern", f"md={lib_md}", "--extern", f"md_cuda={lib_cuda}",
            os.path.join(ROOT, "cli", "src", "main.rs"),
            "-o", bin_cli,
        ])
    print("  clippy-driver (-D warnings, correctness + suspicious): OK")


# The map gives the directory of each AnTT library in the Rattle toolchain source.
ANTT_MOUNTS = {
    "RattleAssertions": "rattle/logic/assertions",
    "RattleDescriptions": "rattle/logic/descriptions",
    "RattleGenerated": "rattle/logic/generated",
    "RattleIeee": "rattle/logic/semantics/ieee",
    "RattleIntegers": "rattle/logic/semantics/integers",
    "RattleLanguage": "rattle/logic/semantics/language",
    "RattleOwnership": "rattle/logic/ownership",
    "RattleSpecs": "rattle/logic/specs",
    "RattleTriples": "rattle/logic/triples",
    "RattleTypes": "rattle/logic/types",
    "native": "antt/lib/native",
    "std": "antt/lib",
}

# The Rattle compiler makes these two modules. The `antt` check uses the model files as replacements.
ANTT_TYPES_MODEL = "scripts/antt_models/types.antt"
ANTT_GIVEN_MODEL = "scripts/antt_models/given.antt"


def find_antt(rattle_src: str | None = None) -> str | None:
    """Give the `antt` binary from `ANTT_BIN`, from `PATH` or from the toolchain source directory, or `None`.

    The toolchain script `rattle/bootstrap.sh` puts the binary in `rattle/build/cargo/release/antt`
    in the toolchain source directory.
    """
    env_bin = os.environ.get("ANTT_BIN")
    if env_bin:
        if not (os.path.isfile(env_bin) and os.access(env_bin, os.X_OK)):
            raise RuntimeError(f"ANTT_BIN={env_bin} is not an executable file")
        return os.path.abspath(env_bin)
    on_path = shutil.which("antt")
    if on_path or rattle_src is None:
        return on_path
    built = os.path.join(rattle_src, "rattle", "build", "cargo", "release", "antt")
    if os.path.isfile(built) and os.access(built, os.X_OK):
        return built
    return None


def find_rattle_source() -> str | None:
    """Give the directory of the Rattle toolchain source from `RATTLE_SRC` or from `../rattle`, or `None`."""
    env_src = os.environ.get("RATTLE_SRC")
    cand = env_src or os.path.join(os.path.dirname(ROOT), "rattle")
    needed = [os.path.join(cand, "rattle", "library", "core", "specs", "Lib.antt")]
    needed += [os.path.join(cand, rel, "antt-project.json") for rel in ANTT_MOUNTS.values()]
    if all(os.path.isfile(p) for p in needed):
        return os.path.abspath(cand)
    if env_src:
        raise RuntimeError(f"RATTLE_SRC={env_src} is not a Rattle toolchain source directory")
    return None


def stage_antt_library(lib_dir: str, rattle_src: str) -> dict[str, str]:
    """Write a scratch AnTT library with the name `Rattle`.

    The function gives a map from each scratch path to the path of the source file in the
    code tree. The module paths agree with the paths that the Rattle compiler uses:
    `md/specs` is `Rattle.md.specs`, `md/proofs/Lib.antt` is `Rattle.md.crate.proofs`, and
    `md/proofs/Invariants.antt` is `Rattle.md.crate.invariants`. The loop invariants use the
    `Rattle.md.crate.given` module. When the model of this module is not available, the function
    does not include the loop invariants.
    """
    has_given = os.path.isfile(os.path.join(ROOT, ANTT_GIVEN_MODEL))
    src = os.path.join(lib_dir, "src")
    os.makedirs(os.path.join(src, "core"))

    project = {
        "name": "Rattle",
        "mounts": {name: os.path.join(rattle_src, rel) for name, rel in ANTT_MOUNTS.items()},
        "native-extensions": ["nat", "char", "string"],
    }
    with open(os.path.join(lib_dir, "antt-project.json"), "w", encoding="utf-8") as f:
        json.dump(project, f, indent=2)

    # The `Rattle.core.specs` modules come from the Rattle toolchain source.
    shutil.copytree(
        os.path.join(rattle_src, "rattle", "library", "core", "specs"),
        os.path.join(src, "core", "specs"),
    )

    path_map: dict[str, str] = {}

    def place(repo_rel: str, scratch_rel: str) -> None:
        dst = os.path.join(src, scratch_rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(os.path.join(ROOT, repo_rel), dst)
        path_map[os.path.join("src", scratch_rel)] = repo_rel

    specs_dir = os.path.join(ROOT, "md", "specs")
    for path in sorted(glob.glob(os.path.join(specs_dir, "**", "*.antt"), recursive=True)):
        rel = os.path.relpath(path, specs_dir)
        place(os.path.join("md", "specs", rel), os.path.join("md", "specs", rel))

    proofs_dir = os.path.join(ROOT, "md", "proofs")
    for path in sorted(glob.glob(os.path.join(proofs_dir, "**", "*.antt"), recursive=True)):
        rel = os.path.relpath(path, proofs_dir)
        if rel != "Invariants.antt":
            place(os.path.join("md", "proofs", rel), os.path.join("md", "crate", "proofs", rel))
        elif has_given:
            place(os.path.join("md", "proofs", rel), os.path.join("md", "crate", "invariants.antt"))

    place(ANTT_TYPES_MODEL, os.path.join("md", "types.antt"))
    if has_given:
        place(ANTT_GIVEN_MODEL, os.path.join("md", "crate", "given.antt"))

    # The `Lib.antt` file of a directory is the module of that directory.
    glue = {
        "Lib.antt": "pub mod core\npub mod md\n",
        os.path.join("core", "Lib.antt"): "pub mod specs\n",
        os.path.join("md", "Lib.antt"): "pub mod specs\npub mod types\npub mod crate\n",
        os.path.join("md", "crate", "Lib.antt"): "pub mod proofs\n" + ("pub mod invariants\npub mod given\n" if has_given else ""),
    }
    for rel, text in glue.items():
        with open(os.path.join(src, rel), "w", encoding="utf-8") as f:
            f.write(text)
    return path_map


def do_antt(build_dir: str) -> None:
    print("\n=== [ANTT] antt check of md/specs and md/proofs with models of the compiler modules ===", flush=True)
    rattle_src = find_rattle_source()
    if rattle_src is None:
        print("  SKIPPED: Rattle toolchain source not found. Set `RATTLE_SRC` (default: `../rattle`).")
        return
    antt = find_antt(rattle_src)
    if antt is None:
        print("  SKIPPED: `antt` binary not found. Set `ANTT_BIN`, add `antt` to `PATH`, or run `rattle/bootstrap.sh` of the toolchain.")
        return
    print(f"  antt: {antt}", flush=True)

    lib_dir = os.path.join(build_dir, "antt_library")
    path_map = stage_antt_library(lib_dir, rattle_src)
    if ANTT_GIVEN_MODEL not in path_map.values():
        print(f"  NOTE: `{ANTT_GIVEN_MODEL}` not found. The check does not include `md/proofs/Invariants.antt`.")

    # The `--no-cache` flag makes `antt` examine all modules again. The result does not use a cache.
    cmd = [antt, "check", "--no-cache", "-j", "2", os.path.join("src", "md")]
    print(f"  $ {' '.join(cmd)}", flush=True)
    res = subprocess.run(
        cmd,
        cwd=lib_dir,
        env=dict(os.environ, TERM="dumb"),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    out = res.stdout
    for scratch in sorted(path_map, key=len, reverse=True):
        out = out.replace(scratch, path_map[scratch])
    repo_paths = tuple(path_map.values())
    # The regex finds the lines for scratch files and toolchain files that have no error.
    no_error = re.compile(r"src/\S+: (\d+ declaration\(s\) admitted, 0 rejected, 0 with holes$|warning: )")
    for line in out.splitlines():
        # When `antt` finds no error, the script shows only the lines for the files of the code tree.
        if line.startswith(repo_paths) or line.startswith("antt-project.json:"):
            print(f"    {line}")
        elif res.returncode != 0 and not no_error.match(line):
            print(f"    {line}")
    sys.stdout.flush()
    if res.returncode != 0:
        print(f"  ERROR: `antt check` gave exit status {res.returncode}", file=sys.stderr)
        sys.exit(1)
    print("  antt check of specs and proofs with models of the compiler modules: OK")
    print("  NOTE: This check does not prove the contracts. The `proof` check does that.")


def do_typecheck(build_dir: str) -> tuple[str, str]:
    print("\n=== [TYPECHECK] Nightly portable_simd + Stable release + Vulkan SPIR-V ===", flush=True)

    # Step 1: Nightly `rustc` compiles `md/src/simd_ops.rt` directly with `portable_simd` and no shim.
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

    # 2. Stable `rustc` compiles binaries for `md` and `md_sim`.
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

    # 3. Compile and validate all 14 GLSL shaders to SPIR-V.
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

    # 4. Stable `rustc` compiles the `md_gpu` Vulkan crate, the `md_cuda` CUDA crate, and `rattle`.
    lib_gpu = os.path.join(s_dir, "libmd_gpu.rlib")
    bin_gpu = os.path.join(s_dir, "md_gpu")
    lib_cuda = os.path.join(s_dir, "libmd_cuda.rlib")
    bin_cuda = os.path.join(s_dir, "md_cuda")
    bin_cli = os.path.join(s_dir, "rattle")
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
    run([
        "rustc", *flags, "--crate-type=lib", "--crate-name=md_cuda",
        "--extern", f"md={lib_md}", os.path.join(ROOT, "cuda", "src", "lib.rs"),
        "-o", lib_cuda,
    ])
    run([
        "rustc", *flags, "--extern", f"md={lib_md}", "--extern", f"md_cuda={lib_cuda}",
        os.path.join(ROOT, "cuda", "src", "main.rs"),
        "-o", bin_cuda,
    ])
    run([
        "rustc", *flags, "--cfg", "gpu", "--cfg", "cuda",
        "--extern", f"md={lib_md}", "--extern", f"md_gpu={lib_gpu}", "--extern", f"md_cuda={lib_cuda}",
        os.path.join(ROOT, "cli", "src", "main.rs"),
        "-o", bin_cli, "-l", "vulkan",
    ])
    print("  GPU crates build (libmd_gpu + md_gpu + libmd_cuda + md_cuda + rattle): OK")
    return lib_md, bin_sim


def do_unit_tests(build_dir: str) -> None:
    print("\n=== [UNIT TESTS] Building and running all `md` tests ===", flush=True)
    t_dir = os.path.join(build_dir, "tests")
    # With the locks of `shared.rt`, a test stops if two threads use one value at the same time.
    md_lib, _ = stage_rust_sources(t_dir, use_real_simd=False, checked=True)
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

    # Equilibrate 4 canonical states first to give each engine the same start state.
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
        run([md_sim, "--comm-every", "0", "--engine", "nlist", "--threads", "1", *args, "--steps", "0", "--engine", "nlist", "--dump-state", path], capture=True)

    # Limit notes for NVE energy and momentum tests:
    # The LJ force between two atoms is equal and opposite.
    # The `f64` engines keep `|P_cm| < 1e-10`, and `f32` engines keep `|P_cm| < 1e-3`.
    # Smooth PME uses analytical B-spline derivatives and keeps energy drift near `1e-5` to `1e-4`.
    # The PME grid causes a small `O(h^4)` residual force (`|v_cm| ~ 1e-4 nm/ps` at `K=24`).
    # This residual velocity is less than `0.03%` of thermal velocity.
    # Each engine must also agree on `E0` with the first `f64` engine for each state.
    #
    # Row fields: `(label, state_key, extra_args, steps, print_every, max_rel_dE_lim, max_slope_per_atom, max_pcm, e0_rel_lim)`.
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
        ("SPC/E 216 cl-f32 TS+pme2 (2t)", "spce", ["--water", "spce", "--cutoff", "0.75", "--pme-grid", "24", "--dt", "0.004", "--integrator", "two-stage", "--pme-every", "2", "--engine", "cluster-f32", "--threads", "2"], 250, 25, 1.5e-3, 1.5e-2, 2.0, 1.0e-4),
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
            md_sim, "--comm-every", "0", "--engine", "nlist", "--threads", "1", "--load-state", state_path, "--equil", "0",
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


def measure_max_rss_mib(cmd: list[str]) -> float:
    """Operate a command and give its maximum `RAM` in `MiB`."""
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    _, status, usage = os.wait4(proc.pid, 0)
    err = proc.stderr.read() if proc.stderr else ""
    if proc.stderr:
        proc.stderr.close()
    if not os.WIFEXITED(status) or os.WEXITSTATUS(status) != 0:
        raise RuntimeError(f"command failed ({status}): {' '.join(cmd)}\n{err[-800:]}")
    return usage.ru_maxrss / 1024.0


def do_memory_tests(build_dir: str, md_sim: str | None = None) -> None:
    """Examine maximum `RAM` of `md_sim` on large systems to prevent memory regressions."""
    print("\n=== [MEMORY] Maximum RAM limits for cluster engines ===", flush=True)
    if md_sim is None or not os.path.exists(md_sim):
        s_dir = os.path.join(build_dir, "stable")
        md_lib, sim_main = stage_rust_sources(s_dir, use_real_simd=False)
        lib_md = os.path.join(s_dir, "libmd.rlib")
        md_sim = os.path.join(s_dir, "md_sim")
        flags = ["--edition=2024", "-C", "opt-level=3", *rustc_target_flags(), "-A", "warnings"]
        run(["rustc", *flags, "--crate-type=lib", "--crate-name=md", md_lib, "-o", lib_md])
        run(["rustc", *flags, "--extern", f"md={lib_md}", sim_main, "-o", md_sim])

    st_dir = os.path.join(build_dir, "mem_states")
    os.makedirs(st_dir, exist_ok=True)
    st_lj = os.path.join(st_dir, "lj_32k.state")
    st_spce = os.path.join(st_dir, "spce_24k.state")
    run(
        [md_sim, "--cells", "20", "--density", "0.7", "--temp", "2.0", "--equil", "0", "--steps", "0", "--engine", "cluster-f32", "--dump-state", st_lj],
        capture=True,
    )
    run(
        [md_sim, "--water", "spce", "--molecules-side", "20", "--equil", "0", "--steps", "0", "--engine", "cluster-f32", "--dump-state", st_spce],
        capture=True,
    )

    # The cluster engines read each state file without scalar forces, thus the scalar pair list stays empty.
    cases = [
        ("LJ 32k cluster-f32 (1t)",   [md_sim, "--load-state", st_lj, "--equil", "0", "--steps", "10", "--engine", "cluster-f32", "--threads", "1"], 32000, 40.0),
        ("LJ 32k cluster-f64 (1t)",   [md_sim, "--load-state", st_lj, "--equil", "0", "--steps", "10", "--engine", "cluster-f64", "--threads", "1"], 32000, 50.0),
        ("SPC/E 24k cluster-f32 (1t)", [md_sim, "--water", "spce", "--load-state", st_spce, "--equil", "0", "--steps", "5", "--engine", "cluster-f32", "--threads", "1"], 24000, 65.0),
        ("SPC/E 24k cluster-f32 (4t)", [md_sim, "--water", "spce", "--load-state", st_spce, "--equil", "0", "--steps", "5", "--engine", "cluster-f32", "--threads", "4"], 24000, 100.0),
        ("SPC/E 24k cluster-f64 (1t)", [md_sim, "--water", "spce", "--load-state", st_spce, "--equil", "0", "--steps", "5", "--engine", "cluster-f64", "--threads", "1"], 24000, 100.0),
    ]

    print(f"  {'Case':<28} {'Max RAM (MiB)':>14} {'Limit (MiB)':>12} {'Bytes/atom':>11}  Status")
    print("  " + "-" * 76)
    failures: list[str] = []
    for label, cmd, n_atoms, limit_mib in cases:
        rss_mib = measure_max_rss_mib(cmd)
        bytes_per_atom = (rss_mib * 1024.0 * 1024.0) / n_atoms
        ok = rss_mib <= limit_mib
        print(f"  {label:<28} {rss_mib:14.1f} {limit_mib:12.1f} {bytes_per_atom:11.0f}  {'PASS' if ok else 'FAIL'}")
        if not ok:
            failures.append(f"{label}: {rss_mib:.1f} MiB > limit {limit_mib:.1f} MiB")

    if failures:
        print("\nMEMORY LIMIT FAILURES:", file=sys.stderr)
        for f in failures:
            print(f"  - {f}", file=sys.stderr)
        sys.exit(1)
    print(f"  All {len(cases)} memory limit tests passed!")


def strip_rust_comments_and_strings(src: str) -> str:
    """Remove comments and strings from Rust or Rattle source code."""
    out: list[str] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
            continue
        if ch == "/" and nxt == "*":
            i += 2
            depth = 1
            while i + 1 < n and depth > 0:
                if src[i] == "/" and src[i + 1] == "*":
                    depth += 1
                    i += 2
                elif src[i] == "*" and src[i + 1] == "/":
                    depth -= 1
                    i += 2
                else:
                    i += 1
            continue
        if ch == '"':
            i += 1
            while i < n:
                if src[i] == "\\":
                    i += 2
                elif src[i] == '"':
                    i += 1
                    break
                else:
                    i += 1
            out.append('""')
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def check_zero_unsafe_boundary() -> list[str]:
    """Make sure `md/src`, `sim/src`, and `cli/src` files do not contain `unsafe`."""
    errors: list[str] = []
    files = sorted(
        glob.glob(os.path.join(ROOT, "md", "src", "*.rt"))
        + glob.glob(os.path.join(ROOT, "sim", "src", "*.rt"))
        + glob.glob(os.path.join(ROOT, "cli", "src", "*.rs"))
    )
    for path in files:
        cleaned = strip_rust_comments_and_strings(open(path, encoding="utf-8").read())
        if re.search(r"\bunsafe\b", cleaned):
            errors.append(f"{os.path.relpath(path, ROOT)}: forbidden unsafe block outside gpu/ and cuda/")
    return errors


def check_vulkan_shader_abi() -> list[str]:
    """Make sure GLSL push-constant structs and buffer bindings agree with `gpu/src/vulkan_md.rs`."""
    errors: list[str] = []
    glsl_to_rust = {"uint": "u32", "int": "i32", "float": "f32", "double": "f64"}
    type_size = {"u32": 4, "i32": 4, "f32": 4, "f64": 8}

    vmd_path = os.path.join(ROOT, "gpu", "src", "vulkan_md.rs")
    vmd = open(vmd_path, encoding="utf-8").read()
    rust_structs: dict[str, list[tuple[str, str]]] = {}
    for m in re.finditer(r"#\[repr\(C\)\]\s*(?:#\[derive\([^)]*\)\]\s*)?struct\s+(Pc\w+)\s*\{([^}]*)\}", vmd, re.S):
        sname = m.group(1)
        fields: list[tuple[str, str]] = []
        for line in m.group(2).splitlines():
            line = line.split("//", 1)[0].strip().rstrip(",")
            if not line:
                continue
            mf = re.match(r"(\w+)\s*:\s*(\w+)$", line)
            if mf:
                fields.append((mf.group(2), mf.group(1)))
        rust_structs[sname] = fields

    m_bufs = re.search(r"const N_BUFS: usize = (\d+);", vmd)
    if not m_bufs:
        return ["gpu/src/vulkan_md.rs: missing `const N_BUFS`"]
    n_bufs = int(m_bufs.group(1))

    binding_names: dict[int, tuple[str, str]] = {}
    # The host gives one `spec_data` table to all shaders. Thus each `constant_id` must have one name and type.
    m_spec = re.search(r"let spec_data = \[(.*?)\n\s*\];", vmd, re.S)
    n_spec = len(re.findall(r",\s*(?=\n|$)", m_spec.group(1))) if m_spec else 0
    spec_names: dict[int, tuple[str, str]] = {}
    shaders = sorted(glob.glob(os.path.join(ROOT, "gpu", "shaders", "*.comp")))
    for sp in shaders:
        base = os.path.basename(sp)
        stem = os.path.splitext(base)[0]
        txt = open(sp, encoding="utf-8").read()

        # Make sure all SSBO bindings stay in range `0..N_BUFS` and keep one name for each index.
        for bm in re.finditer(
            r"layout\s*\([^)]*binding\s*=\s*(\d+)[^)]*\)\s*(?:readonly\s+|writeonly\s+)?buffer\s+(\w+)",
            txt,
        ):
            idx = int(bm.group(1))
            bname = bm.group(2)
            if not (0 <= idx < n_bufs):
                errors.append(f"gpu/shaders/{base}: binding {idx} outside 0..{n_bufs}")
            elif idx in binding_names and binding_names[idx][0] != bname:
                prev_name, prev_file = binding_names[idx]
                errors.append(
                    f"gpu/shaders/{base}: binding {idx} is {bname}, but {prev_file} uses {prev_name}"
                )
            else:
                binding_names[idx] = (bname, base)

        for cm in re.finditer(r"constant_id\s*=\s*(\d+)\s*\)\s*const\s+(\w+\s+\w+)", txt):
            idx, name = int(cm.group(1)), " ".join(cm.group(2).split())
            if idx >= n_spec:
                errors.append(f"gpu/shaders/{base}: constant_id {idx} is not in `spec_data` ({n_spec} values)")
            elif spec_names.setdefault(idx, (name, base))[0] != name:
                errors.append(f"gpu/shaders/{base}: constant_id {idx} is `{name}`, but {spec_names[idx][1]} uses `{spec_names[idx][0]}`")

        # Compare push-constant layout with the `#[repr(C)]` Rust struct.
        pc_match = re.search(r"layout\s*\(\s*push_constant\s*\)\s*uniform\s+\w+\s*\{([^}]*)\}", txt, re.S)
        if not pc_match:
            errors.append(f"gpu/shaders/{base}: missing push_constant block")
            continue
        glsl_fields: list[tuple[str, str]] = []
        for line in pc_match.group(1).splitlines():
            line = line.split("//", 1)[0].strip().rstrip(";")
            if not line:
                continue
            mf = re.match(r"(\w+)\s+(\w+)$", line)
            if not mf:
                errors.append(f"gpu/shaders/{base}: cannot parse push-constant field `{line}`")
                continue
            gtype, gname = mf.group(1), mf.group(2)
            if gtype not in glsl_to_rust:
                errors.append(f"gpu/shaders/{base}: unknown GLSL push-constant type `{gtype}`")
                continue
            glsl_fields.append((glsl_to_rust[gtype], gname))

        stem_base = stem[:-4] if stem.endswith("_u16") else stem
        if stem_base == "sync_sorted_pos":
            rust_name = "PcSyncPos"
        else:
            rust_name = "Pc" + "".join(part.capitalize() for part in stem_base.split("_"))

        if rust_name not in rust_structs:
            errors.append(f"gpu/shaders/{base}: missing Rust struct `{rust_name}` in gpu/src/vulkan_md.rs")
            continue
        rfields = rust_structs[rust_name]
        if glsl_fields != rfields:
            errors.append(
                f"gpu/shaders/{base} push_constant != {rust_name}: glsl={glsl_fields} rust={rfields}"
            )
        byte_size = sum(type_size[t] for t, _ in rfields)
        if byte_size > 128:
            errors.append(f"{rust_name}: size {byte_size} bytes is more than Vulkan 128-byte limit")

    return errors


def parse_simd_api(src: str) -> tuple[set[str], dict[str, dict[str, int]]]:
    """Parse public structs and method parameter counts from `simd_ops` source."""
    cleaned = strip_rust_comments_and_strings(src)
    structs = set(re.findall(r"\bpub\s+struct\s+(\w+)", cleaned))
    methods: dict[str, dict[str, int]] = {}
    for m in re.finditer(r"\bimpl\s+(\w+)\s*\{", cleaned):
        sname = m.group(1)
        pos = m.end()
        depth = 1
        while pos < len(cleaned) and depth > 0:
            if cleaned[pos] == "{":
                depth += 1
            elif cleaned[pos] == "}":
                depth -= 1
            pos += 1
        body = cleaned[m.end() : pos - 1]
        bucket = methods.setdefault(sname, {})
        for fm in re.finditer(r"\bpub\s+fn\s+(\w+)\s*\(([^)]*)\)", body, re.S):
            fname = fm.group(1)
            params = [p.strip() for p in fm.group(2).split(",") if p.strip()]
            bucket[fname] = len(params)
    return structs, methods


def check_shared_parity() -> list[str]:
    """Make sure `md/src/shared.rt` and `md/shim/shared.rs` have the same public functions."""

    def functions(path: str) -> dict[str, int]:
        with open(os.path.join(ROOT, *path.split("/")), encoding="utf-8") as fh:
            found = re.findall(r"pub fn (\w+)\(([^{;]*?)\)(?: ->[^{]*)? \{", fh.read())
        return {name: args.count(":") for name, args in found}

    checked, fast = functions("md/src/shared.rt"), functions("md/shim/shared.rs")
    return [] if checked == fast and checked else [f"shared.rt has {checked}, but the shim has {fast}"]


def check_timers() -> list[str]:
    """Make sure `benchmarks/deep_dive/timers.py` finds all parts of the step in `cluster.rt`."""
    sys.path.insert(0, os.path.join(ROOT, "benchmarks", "deep_dive"))
    import timers

    with open(os.path.join(ROOT, "md", "src", "cluster.rt"), encoding="utf-8") as fh:
        source = fh.read()
    try:
        timers.patch(source)
    except (ValueError, AssertionError) as error:
        return [f"timers.py does not agree with cluster.rt: {error}"]
    return []


def check_simd_shim_parity() -> list[str]:
    """Make sure `md/src/simd_ops.rt` and `AVX2_SIMD_OPS_SHIM` have the same public API."""
    errors: list[str] = []
    real_src = open(os.path.join(ROOT, "md", "src", "simd_ops.rt"), encoding="utf-8").read()
    shim_src = load_avx2_simd_shim()

    s_real, m_real = parse_simd_api(real_src)
    s_shim, m_shim = parse_simd_api(shim_src)
    if s_real != s_shim:
        errors.append(f"SIMD struct mismatch: simd_ops.rt={sorted(s_real)} vs shim={sorted(s_shim)}")
    for sname in sorted(s_real | s_shim):
        mr = m_real.get(sname, {})
        ms = m_shim.get(sname, {})
        if mr != ms:
            only_r = sorted(set(mr) - set(ms))
            only_s = sorted(set(ms) - set(mr))
            arity_diff = sorted(k for k in (set(mr) & set(ms)) if mr[k] != ms[k])
            errors.append(
                f"SIMD `{sname}` API mismatch: only_real={only_r}, only_shim={only_s}, arity_diff={arity_diff}"
            )
    return errors


def check_modules_docs_and_cli() -> list[str]:
    """Make sure `md/src` modules, `README.md` links, CLI flags, and `strip_rattle` regexes agree."""
    errors: list[str] = []

    # 1. Make sure `md/src/*.rt` files agree with `md/src/lib.rt` and contain `#![dialect(Rust)]`.
    lib_rt = open(os.path.join(ROOT, "md", "src", "lib.rt"), encoding="utf-8").read()
    declared = set(re.findall(r"^\s*pub\s+mod\s+(\w+)\s*;", lib_rt, re.M))
    on_disk = {
        os.path.splitext(os.path.basename(p))[0]
        for p in glob.glob(os.path.join(ROOT, "md", "src", "*.rt"))
        if os.path.basename(p) != "lib.rt"
    }
    if declared != on_disk:
        errors.append(f"md/src/lib.rt modules {sorted(declared)} != files on disk {sorted(on_disk)}")

    for p in sorted(glob.glob(os.path.join(ROOT, "md", "src", "*.rt")) + glob.glob(os.path.join(ROOT, "sim", "src", "*.rt"))):
        txt = open(p, encoding="utf-8").read()
        if "#![dialect(Rust)]" not in txt:
            errors.append(f"{os.path.relpath(p, ROOT)}: missing `#![dialect(Rust)]`")

    # 2. Examine relative links and CLI flags in `README.md`.
    readme_path = os.path.join(ROOT, "README.md")
    readme = open(readme_path, encoding="utf-8").read()
    for m in re.finditer(r"\[[^\]]+\]\(([^)]+)\)", readme):
        target = m.group(1).strip()
        if target.startswith(("http://", "https://", "#", "mailto:")):
            continue
        target_path = target.split("#", 1)[0]
        if not os.path.exists(os.path.join(ROOT, target_path)):
            errors.append(f"README.md: broken relative link `{target}`")

    sim_src = open(os.path.join(ROOT, "sim", "src", "main.rt"), encoding="utf-8").read()
    gpu_src = open(os.path.join(ROOT, "gpu", "src", "main.rs"), encoding="utf-8").read()
    cuda_src = open(os.path.join(ROOT, "cuda", "src", "main.rs"), encoding="utf-8").read()
    # `md_sim`, `md_gpu`, and `md_cuda` use the same parser for the flags of the analysis.
    ana_src = open(os.path.join(ROOT, "md", "src", "analysis.rt"), encoding="utf-8").read()
    sim_flags = set(re.findall(r'"(--[a-z][a-z0-9-]*)"', sim_src + ana_src))
    gpu_flags = set(re.findall(r'"(--[a-z][a-z0-9-]*)"', gpu_src + ana_src))
    cuda_flags = set(re.findall(r'"(--[a-z][a-z0-9-]*)"', cuda_src + ana_src))
    for line in readme.splitlines():
        s = line.strip()
        if s.startswith("md_sim "):
            for flag in re.findall(r"--[a-z][a-z0-9-]*", s):
                if flag not in sim_flags:
                    errors.append(f"README.md: `md_sim` uses unknown flag `{flag}`")
        elif s.startswith("md_gpu "):
            for flag in re.findall(r"--[a-z][a-z0-9-]*", s):
                if flag not in gpu_flags:
                    errors.append(f"README.md: `md_gpu` uses unknown flag `{flag}`")
        elif s.startswith("md_cuda "):
            for flag in re.findall(r"--[a-z][a-z0-9-]*", s):
                if flag not in cuda_flags:
                    errors.append(f"README.md: `md_cuda` uses unknown flag `{flag}`")

    # Step 3: The checker examines regex parity for `strip_rattle` across benchmark scripts.
    sample = (
        '#![' + 'targets("x86_64-linux")]\n'
        '#![' + 'total(derives)]\n'
        '#![' + 'dialect(Rust)]\n'
        '#[' + 'total]\n'
        '#[' + 'partial]\n'
        'pub fn f() -> usize\n'
        '    requires { 1 ≡ 1 }\n'
        '    ensures ok { result ≡ 0 }\n'
        '{\n    0\n}\n'
    )
    expected = strip_rattle(sample)
    for rel_py in ["benchmarks/compare_engines.py", "benchmarks/bench_supercritical_4000.py"]:
        src = open(os.path.join(ROOT, rel_py), encoding="utf-8").read()
        if r"total(?:\([^)]*\))?" not in src:
            errors.append(f"{rel_py}: `strip_rattle` does not handle `#![total(derives)]`")
    if "total" in expected or "dialect" in expected or "ensures" in expected or "requires" in expected:
        errors.append("scripts/ci_check.py: `strip_rattle` failed to remove all Rattle annotations")

    return errors


def check_water_model_parity() -> list[str]:
    """Make sure water model parameters in `md/src/topology.rt` agree with `benchmarks/bench_water.py`."""
    errors: list[str] = []
    topo_src = open(os.path.join(ROOT, "md", "src", "topology.rt"), encoding="utf-8").read()
    bw_src = open(os.path.join(ROOT, "benchmarks", "bench_water.py"), encoding="utf-8").read()

    # The checker compares the Coulomb parameter in each file.
    m_ke_rt = re.search(r"pub const KE_KJ_NM_MOL_E2:\s*f64\s*=\s*([0-9.]+);", topo_src)
    m_ke_py = re.search(r"KE_GMX\s*=\s*([0-9.]+)", bw_src)
    if not m_ke_rt or not m_ke_py:
        errors.append("Cannot parse Coulomb constant in topology.rt or bench_water.py")
    elif abs(float(m_ke_rt.group(1)) - float(m_ke_py.group(1))) > 1e-10:
        errors.append(f"Coulomb constant mismatch: topology.rt={m_ke_rt.group(1)} vs bench_water.py={m_ke_py.group(1)}")

    # The parser reads `WaterModel::spec` variants from `topology.rt`.
    rt_specs: dict[str, dict[str, float | bool]] = {}
    arms = topo_src.split("WaterModel::")[1:]
    for arm in arms:
        m_ws = re.search(r"WaterSpec\s*\{([^}]*)\}", arm, re.S)
        if not m_ws:
            continue
        arm_head = arm[: m_ws.start()]
        body = m_ws.group(1)
        m_name = re.search(r'name:\s*"([^"]+)"', body)
        if not m_name:
            continue
        name = m_name.group(1)
        locals_map = {
            lm.group(1): float(lm.group(2))
            for lm in re.finditer(r"let\s+(\w+)\s*=\s*(-?[0-9]+(?:\.[0-9]+)?);", arm_head)
        }
        rec: dict[str, float | bool] = {}
        m_rig = re.search(r"rigid:\s*(true|false)", body)
        if m_rig:
            rec["rigid"] = m_rig.group(1) == "true"
        for k in ["m_o", "m_h", "sigma_o", "epsilon_o", "q_o", "q_h", "r_oh", "d_hh", "kb", "ktheta"]:
            mk = re.search(rf"\b{k}:\s*(-?[0-9]+(?:\.[0-9]+)?)", body)
            if mk:
                rec[k] = float(mk.group(1))
            elif k in locals_map:
                rec[k] = locals_map[k]
        rt_specs[name] = rec

    # The checker evaluates the `WATER_SPECS` map from `benchmarks/bench_water.py` without `numpy`.
    m_ws = re.search(r"WATER_SPECS\s*=\s*\{(.*?)^\}", bw_src, re.S | re.M)
    if not m_ws:
        errors.append("Cannot find WATER_SPECS in benchmarks/bench_water.py")
        return errors
    ns = {"math": math}
    exec("WATER_SPECS = {" + m_ws.group(1) + "}", ns)
    py_specs = ns["WATER_SPECS"]

    if set(rt_specs) != set(py_specs):
        errors.append(f"Water model keys mismatch: topology.rt={sorted(rt_specs)} vs bench_water.py={sorted(py_specs)}")
        return errors

    key_map = {
        "rigid": "rigid",
        "m_o": "m_o",
        "m_h": "m_h",
        "sigma_o": "sig_o",
        "epsilon_o": "eps_o",
        "q_o": "q_o",
        "q_h": "q_h",
        "r_oh": "r_oh",
        "kb": "kb",
        "ktheta": "ktheta",
    }
    for model in sorted(rt_specs):
        for rt_k, py_k in key_map.items():
            rv = rt_specs[model][rt_k]
            pv = py_specs[model][py_k]
            if isinstance(rv, bool):
                if rv != pv:
                    errors.append(f"Water `{model}` `{rt_k}` mismatch: topology.rt={rv} vs bench_water.py={pv}")
            else:
                denom = max(abs(rv), 1.0)
                if abs(rv - pv) / denom > 1e-6:
                    errors.append(f"Water `{model}` `{rt_k}` mismatch: topology.rt={rv} vs bench_water.py={pv}")
    return errors


def do_consistency(build_dir: str, md_sim: str | None = None) -> None:
    """Do static and simulation parity checks across files."""
    print("\n=== [CONSISTENCY] Zero-unsafe, Vulkan ABI, SIMD shim, water models, docs & determinism ===", flush=True)

    checks = [
        ("Zero-unsafe boundary (md/src + sim/src + cli/src)", check_zero_unsafe_boundary),
        ("Vulkan shader <-> Rust ABI parity (16 shaders)", check_vulkan_shader_abi),
        ("simd_ops.rt <-> AVX2 shim API parity", check_simd_shim_parity),
        ("shared.rt <-> lock-free shim API parity", check_shared_parity),
        ("timers.py <-> parts of the step in cluster.rt", check_timers),
        ("Modules, README links, CLI flags & strip_rattle", check_modules_docs_and_cli),
        ("Water model constants parity (6 models)", check_water_model_parity),
    ]
    all_errs: list[str] = []
    for title, fn in checks:
        errs = fn()
        if errs:
            all_errs.extend(errs)
            print(f"  {title}: FAIL ({len(errs)} issues)")
        else:
            print(f"  {title}: OK")

    # Examine deterministic bit parity across two simulations with the same seed.
    if md_sim is None or not os.path.exists(md_sim):
        s_dir = os.path.join(build_dir, "stable")
        md_lib, sim_main = stage_rust_sources(s_dir, use_real_simd=False)
        lib_md = os.path.join(s_dir, "libmd.rlib")
        md_sim = os.path.join(s_dir, "md_sim")
        flags = ["--edition=2024", "-C", "opt-level=3", *rustc_target_flags(), "-A", "warnings"]
        run(["rustc", *flags, "--crate-type=lib", "--crate-name=md", md_lib, "-o", lib_md])
        run(["rustc", *flags, "--extern", f"md={lib_md}", sim_main, "-o", md_sim])

    for eng_args in [["--engine", "nlist"], ["--engine", "cluster-f64", "--threads", "1"]]:
        base_cmd = [
            md_sim, "--comm-every", "0", "--engine", "nlist", "--threads", "1", "--cells", "4", "--density", "0.7", "--temp", "2.0", "--dt", "0.005",
            "--equil", "50", "--steps", "200", "--print-every", "50", "--seed", "42", *eng_args,
        ]
        r1 = subprocess.run(base_cmd, capture_output=True, text=True, check=True)
        r2 = subprocess.run(base_cmd, capture_output=True, text=True, check=True)
        nve1 = [l for l in r1.stdout.splitlines() if l.startswith("NVE ")]
        nve2 = [l for l in r2.stdout.splitlines() if l.startswith("NVE ")]
        if not nve1 or nve1 != nve2:
            all_errs.append(f"Non-deterministic output for {' '.join(eng_args)}")
    if not all_errs:
        print("  Deterministic seed bit-identity (nlist + cluster-f64): OK")

    if all_errs:
        print("\nCONSISTENCY FAILURES:", file=sys.stderr)
        for e in all_errs:
            print(f"  - {e}", file=sys.stderr)
        sys.exit(1)


TOKEN = re.compile(
    r"""\s+|//[^\n]*|(?P<block>/\*)|(?P<token>b?r(?P<hash>\#*)".*?"(?P=hash)|b?"(?:\\.|[^"\\])*"
    |b?'(?:\\[^\n]+?|[^\\'\n])'|'\w+|\w+|.)""",
    re.S | re.X,
)
CLOSE = {"{": "}", "[": "]", "(": ")"}


def rust_tokens(src: str) -> list[str]:
    """Give the tokens of Rust or Rattle code without comments and spaces. A string is one token."""
    out: list[str] = []
    pos = 0
    while pos < len(src):
        m = TOKEN.match(src, pos)
        pos = m.end()
        if m.group("block"):
            depth = 1
            while depth:
                n = re.compile(r"/\*|\*/").search(src, pos)
                depth += 1 if n.group() == "/*" else -1
                pos = n.end()
        elif m.group("token"):
            out.append(m.group("token"))
    return out


def annotation_end(t: list[str], i: int) -> int | None:
    """If a Rattle annotation starts at token `i`, give the index after it. If not, give `None`."""

    def group(j: int) -> int:
        """Give the index after the group of brackets that starts at `j`."""
        stack = [CLOSE[t[j]]]
        while stack:
            j += 1
            if t[j] in CLOSE:
                stack.append(CLOSE[t[j]])
            elif t[j] == stack[-1]:
                stack.pop()
            elif t[j] in "}])":
                raise ValueError(f"brackets do not agree near `{' '.join(t[max(0, j - 8) : j + 1])}`")
        return j + 1

    if t[i] == "#":
        j = i + 2 if t[i + 1] == "!" else i + 1
        if t[j] == "[" and t[j + 1] in ("targets", "total", "dialect", "partial"):
            end = group(j)
            inner = t[j + 2 : end - 1]
            return end if not inner or (inner[0] == "(" and group(j + 2) == end - 1) else None
        return None
    if t[i] in ("ensures", "requires"):
        j = i + 1 if t[i + 1] == "{" else i + 2
        return group(j) if t[j] == "{" else None
    if t[i] == "ghost":
        if t[i + 1] == "{" or (t[i + 1 : i + 3] == ["gives", "="] and t[i + 3] == "{"):
            end = group(i + 1 if t[i + 1] == "{" else i + 3)
            return end + 1 if t[end] == ";" else None
        if t[i + 2 : i + 4] == [":", "{"]:
            end = group(i + 3)
            return end + 1 if t[end] == "," else end
    return None


def check_removed_tokens(source: str, stripped: str) -> tuple[str | None, int]:
    """Make sure that `stripped` is `source` without its annotations, and that all other tokens are the same.

    This function does not use `strip_rattle`. The result is an error or `None`, and the number of annotations.
    """
    a, b = rust_tokens(source) + [""] * 4, rust_tokens(stripped) + [""] * 4
    i = j = count = 0
    while a[i]:
        end = annotation_end(a, i)
        if end is not None:
            i, count = end, count + 1
        elif a[i] == b[j]:
            i, j = i + 1, j + 1
        else:
            return f"`{' '.join(a[max(0, i - 6) : i + 6])}` became `{' '.join(b[max(0, j - 6) : j + 6])}`", count
    return (None if not b[j] else f"unexpected code at the end: `{' '.join(b[j : j + 8])}`"), count


def strip_functions() -> dict[str, Callable[[str], str]]:
    """Give each copy of `strip_rattle`. The function reads the copies from the source files and does not operate the scripts."""
    out: dict[str, Callable[[str], str]] = {"scripts/ci_check.py": strip_rattle}
    for rel in ("benchmarks/compare_engines.py", "benchmarks/bench_supercritical_4000.py"):
        with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
            nodes = [n for n in ast.walk(ast.parse(f.read())) if isinstance(n, ast.FunctionDef) and n.name == "strip_rattle"]
        if len(nodes) != 1:
            raise RuntimeError(f"{rel}: the script must have one `strip_rattle`, but it has {len(nodes)}")
        space: dict = {"re": re}
        exec(compile(ast.Module(body=nodes, type_ignores=[]), rel, "exec"), space)
        out[rel] = space["strip_rattle"]
    return out


def check_strip() -> list[str]:
    """Make sure that each `strip_rattle` removes all annotations and does not change the code."""
    errors: list[str] = []
    paths = sorted(glob.glob(os.path.join(ROOT, "md", "src", "*.rt"))) + [os.path.join(ROOT, "sim", "src", "main.rt")]
    total = 0
    for path in paths:
        with open(path, encoding="utf-8") as f:
            source = f.read()
        for script, strip in strip_functions().items():
            try:
                error, count = check_removed_tokens(source, strip(source))
            except ValueError as e:
                error, count = str(e), 0
            if error:
                errors.append(f"{os.path.relpath(path, ROOT)}, `strip_rattle` of {script}: {error}")
        total += count
    if total == 0:
        errors.append("the check found no annotations in md/src and sim/src")

    # Make sure that the check finds errors: each line of incorrect code must give an error.
    source = "#[total]\nfn f(x: f64) -> f64\n    ensures { a ≡ b }\n{\n    if x < 1.0 { x * 2.0 } else { -x }\n}\n"
    good = strip_rattle(source)
    faults = [("< 1.0", "<= 1.0"), ("x * 2.0", "x + 2.0"), ("-x", "x"), ("2.0", "2.5"), ("else { -x }", ""), ("fn f", "#[total] fn f")]
    if check_removed_tokens(source, good)[0]:
        errors.append("the check gives an error for correct code")
    errors += [f"the check does not find the fault `{a}` -> `{b}`" for a, b in faults if not check_removed_tokens(source, good.replace(a, b, 1))[0]]
    print(f"  strip_rattle: {len(paths)} files, {total} annotations, 3 copies of the function")
    return errors


def do_trust(build_dir: str) -> None:
    """Do the checks of the `rustc` path, which the proofs do not include: `strip_rattle` and the AVX2 and FMA shim."""
    print("\n=== [TRUST] strip_rattle and SIMD shim parity ===", flush=True)
    errors = check_strip()

    test = os.path.join(ROOT, "scripts", "simd_parity.rs")
    with open(test, encoding="utf-8") as f:
        test_src = f.read()
    shim = load_avx2_simd_shim()
    with open(os.path.join(ROOT, "md", "src", "simd_ops.rt"), encoding="utf-8") as f:
        portable = strip_rattle(f.read())
    methods = parse_simd_api(shim)[1]
    names = {f"{t}::{name}" for t, fns in methods.items() for name in fns}
    # `parse_simd_api` does not find the methods with a `const` parameter.
    names |= {f"V8::{name}" for name in re.findall(r"pub fn (\w+)<const", shim)}
    called = set(re.findall(r"\b([VMF][48]::\w+)(?=\(|::<)", test_src))
    errors += [f"scripts/simd_parity.rs does not call `{name}`" for name in sorted(names - called)]
    print(f"  scripts/simd_parity.rs calls {len(names & called)} of the {len(names)} public methods")
    if errors:
        print("\nTRUST FAILURES:", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        sys.exit(1)

    def parity(name: str, ops: str, toolchain: list[str], cfg: list[str]) -> None:
        folder = os.path.join(build_dir, "parity_" + name)
        os.makedirs(folder)
        shutil.copy(test, folder)
        with open(os.path.join(folder, "simd_ops.rs"), "w", encoding="utf-8") as f:
            f.write(ops)
        binary = os.path.join(folder, "simd_parity")
        flags = ["--edition=2024", "-C", "opt-level=3", *rustc_target_flags(), *cfg]
        run(["rustc", *toolchain, *flags, os.path.join(folder, "simd_parity.rs"), "-o", binary])
        run([binary])

    if cpu_has_avx2():
        parity("shim", shim, [], [])
        print("  AVX2 and FMA shim against the scalar reference: OK")
    else:
        print("  WARNING: This CPU has no AVX2 and FMA; the script omits the shim parity test")
    nightly = find_nightly_toolchain()
    if nightly:
        parity("portable", portable, [nightly], ["--cfg", "portable"])
        print("  Portable md/src/simd_ops.rt against the scalar reference: OK")
    else:
        print("  WARNING: No nightly rustc installed; the script omits the parity test of simd_ops.rt")


def do_proof() -> None:
    """Prove the `md` crate, its tests and `md_sim`. The proofs stay in a cache, thus only the first check is slow."""
    print("\n=== [PROOF] Proofs of md, its tests and md_sim with the Rattle compiler ===", flush=True)
    with open(os.path.join(ROOT, "MODULE.bazel"), encoding="utf-8") as f:
        toolchain = os.path.join(ROOT, re.search(r'^\s*path = "([^"]+)"', f.read(), re.M).group(1))
    if not os.path.exists(os.path.join(toolchain, "build", "rattle")):
        print("  SKIPPED: The Rattle compiler `build/rattle` not found in the toolchain path of `MODULE.bazel`.")
        return
    bazel = shutil.which("bazel") or os.path.expanduser("~/.local/bin/bazel")
    if not os.path.exists(bazel):
        print("  SKIPPED: `bazel` not found. Add `bazel` to `PATH`.")
        return
    cache = os.environ.get("PROOF_CACHE", os.path.expanduser("~/.cache/rattle-md-bazel"))
    jobs = str(max(1, min(4, len(os.sched_getaffinity(0)))))
    startup = [bazel, f"--output_base={cache}", "--host_jvm_args=-Xmx1g"]
    # `bazel` makes no links in the code tree. `MODULE.bazel.lock` keeps the versions, thus the check does not download data again.
    flags = [
        "--lockfile_mode=update", "--symlink_prefix=/", "--color=no", "--curses=no", "--show_progress_rate_limit=60",
        "--verbose_failures=false", f"--jobs={jobs}", f"--local_resources=cpu={jobs}", "--local_resources=memory=12000",
    ]
    try:
        res = subprocess.run([*startup, "build", *flags, "//md", "//md:md.tests", "//sim:md_sim"], cwd=ROOT)
    finally:
        subprocess.run([*startup, "shutdown"], cwd=ROOT, check=False)
    if res.returncode != 0:
        print(f"  ERROR: The proofs failed. `bazel` gave exit status {res.returncode}", file=sys.stderr)
        sys.exit(1)
    print("  Proofs of md, its tests and md_sim: OK")


def main() -> None:
    parser = argparse.ArgumentParser(description="CI checks for rattle-md")
    parser.add_argument(
        "--check",
        choices=["style", "antt", "typecheck", "consistency", "trust", "test", "energy", "memory", "proof", "all"],
        default="all",
    )
    args = parser.parse_args()

    build_dir = tempfile.mkdtemp(prefix="rattle_md_ci_")
    try:
        md_sim = None
        if args.check in ("style", "all"):
            do_style(build_dir)
        if args.check in ("antt", "all"):
            do_antt(build_dir)
        if args.check in ("typecheck", "all"):
            _, md_sim = do_typecheck(build_dir)
        if args.check in ("consistency", "all"):
            do_consistency(build_dir, md_sim=md_sim)
        if args.check in ("trust", "all"):
            do_trust(build_dir)
        if args.check in ("test", "all"):
            do_unit_tests(build_dir)
        if args.check in ("energy", "all"):
            do_energy_tests(build_dir, md_sim=md_sim)
        if args.check in ("memory", "all"):
            do_memory_tests(build_dir, md_sim=md_sim)
        if args.check in ("proof", "all"):
            do_proof()
    finally:
        shutil.rmtree(build_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
