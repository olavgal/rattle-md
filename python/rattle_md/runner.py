"""Subprocess driver and build helper for the `rattle` executable."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .spec import Simulation, _repo_root


@dataclass
class Diagnostic:
    """One structured validation or runtime diagnostic returned by `rattle`."""

    code: str
    path: str
    message: str
    hint: str | None = None


@dataclass
class CheckResult:
    """Result returned by `rattle check --json`."""

    ok: bool
    raw: dict[str, Any]
    diagnostics: list[Diagnostic]


@dataclass
class RunResult:
    """Structured summary returned by `rattle run --json`."""

    ok: bool
    backend: str
    units: str
    model: str
    n_atoms: int
    n_dof: int
    box: list[float]
    steps: int
    dt: float
    e0: float
    mean_ke: float
    mean_pe: float
    mean_temperature: float
    mean_pressure: float
    mean_t_full: float
    final_pe: float
    final_virial: float
    max_rel_energy_drift: float
    momentum_norm: float
    wall_s: float
    steps_per_sec: float
    ns_per_day: float | None
    raw: dict[str, Any]


def find_rattle(binary: str | Path | None = None) -> Path | None:
    """Locate an existing `rattle` binary on disk or in `PATH`."""
    if binary is not None:
        p = Path(binary)
        if not p.is_file():
            raise FileNotFoundError(f"the rattle program '{binary}' does not exist")
        return p
    env_bin = os.environ.get("RATTLE_BIN")
    if env_bin and Path(env_bin).is_file():
        return Path(env_bin)
    root = _repo_root()
    for cand in (root / "build" / "rattle", root / "rattle"):
        if cand.is_file():
            return cand
    found = shutil.which("rattle")
    return Path(found) if found else None


def build_rattle(out_dir: str | Path | None = None, gpu: bool = False, cuda: bool = True) -> Path:
    """Compile `libmd.rlib` (plus zero-dependency `libmd_cuda.rlib` if `cuda=True`, and `libmd_gpu.rlib` + SPIR-V shaders if `gpu=True`) and `rattle`."""
    root = _repo_root()
    build_dir = Path(out_dir) if out_dir is not None else (root / "build")
    build_dir.mkdir(parents=True, exist_ok=True)
    # Import strip_rattle directly from scripts/ci_check.py to compile .rt sources cleanly.
    import importlib.util

    ci_spec = importlib.util.spec_from_file_location("rattle_ci_check", root / "scripts" / "ci_check.py")
    assert ci_spec and ci_spec.loader
    ci_mod = importlib.util.module_from_spec(ci_spec)
    ci_spec.loader.exec_module(ci_mod)

    stage = build_dir / "stage_md"
    if stage.exists():
        shutil.rmtree(stage)
    lib_rs, _ = ci_mod.stage_rust_sources(str(stage), use_real_simd=False)

    flags = ["--edition=2024", "-C", "opt-level=3", *ci_mod.rustc_target_flags(), "-A", "unused_labels"]
    libmd = build_dir / "libmd.rlib"
    subprocess.run(
        ["rustc", *flags, "--crate-type=lib", "--crate-name=md", lib_rs, "-o", str(libmd)],
        check=True,
    )

    rattle_bin = build_dir / "rattle"
    cmd = [
        "rustc",
        *flags,
        "--extern",
        f"md={libmd}",
        str(root / "cli" / "src" / "main.rs"),
        "-o",
        str(rattle_bin),
    ]
    if cuda and (root / "cuda" / "src" / "lib.rs").is_file():
        libcuda = build_dir / "libmd_cuda.rlib"
        subprocess.run(
            [
                "rustc",
                *flags,
                "--crate-type=lib",
                "--crate-name=md_cuda",
                "--extern",
                f"md={libmd}",
                str(root / "cuda" / "src" / "lib.rs"),
                "-o",
                str(libcuda),
            ],
            check=True,
        )
        cmd.extend(["--cfg", "cuda", "--extern", f"md_cuda={libcuda}"])
    if gpu:
        libgpu = build_dir / "libmd_gpu.rlib"
        subprocess.run(
            [
                "rustc",
                *flags,
                "--crate-type=lib",
                "--crate-name=md_gpu",
                "--extern",
                f"md={libmd}",
                str(root / "gpu" / "src" / "lib.rs"),
                "-o",
                str(libgpu),
                "-l",
                "vulkan",
            ],
            check=True,
        )
        spv_dir = build_dir / "spv"
        spv_dir.mkdir(parents=True, exist_ok=True)
        for comp in sorted((root / "gpu" / "shaders").glob("*.comp")):
            subprocess.run(
                ["glslc", "-O", "--target-env=vulkan1.1", str(comp), "-o", str(spv_dir / f"{comp.stem}.spv")],
                check=True,
            )
        cmd.extend(["--cfg", "gpu", "--extern", f"md_gpu={libgpu}", "-l", "vulkan"])

    subprocess.run(cmd, check=True)
    return rattle_bin


def _ensure_rattle(binary: str | Path | None = None, gpu: bool = False) -> Path:
    found = find_rattle(binary)
    if found is not None and gpu:
        # A program without Vulkan would use a CPU and give no message.
        lines = subprocess.run([str(found), "features"], capture_output=True, text=True).stdout.splitlines()
        names = " ".join(line for line in lines if line.startswith("available:")).split()
        if "vulkan" not in names and "cuda" not in names:
            if binary is not None:
                raise RuntimeError(f"the rattle program '{binary}' has no GPU engine for this computer")
            found = None
    if found is not None:
        return found
    return build_rattle(gpu=gpu)


def _absolute_paths(payload: dict[str, Any]) -> dict[str, Any]:
    """Replace the names of the input files that exist by full paths, because the specification goes to a temporary folder."""
    out = json.loads(json.dumps(payload))
    full = lambda name: str(Path(name).resolve()) if Path(name).is_file() else name  # noqa: E731
    ff, system = out.get("forcefield", {}), out.get("system", {})
    if isinstance(ff, dict) and isinstance(ff.get("include"), list):
        ff["include"] = [full(p) if isinstance(p, str) else p for p in ff["include"]]
    if isinstance(system, dict) and isinstance(system.get("structure"), str):
        system["structure"] = full(system["structure"])
    return out


def _read_json(proc: subprocess.CompletedProcess[str]) -> dict[str, Any]:
    """Give the JSON output of the program. If there is none, the error contains its messages."""
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError:
        text = (proc.stderr or proc.stdout).strip()[-2000:]
        raise RuntimeError(f"rattle stopped with exit code {proc.returncode}: {text}") from None


def _env_with_models() -> dict[str, str]:
    env = os.environ.copy()
    root = _repo_root()
    env.setdefault("RATTLE_MODELS_DIR", str(root / "models"))
    spv_cand = root / "build" / "spv"
    if spv_cand.is_dir():
        env.setdefault("RATTLE_SPV_DIR", str(spv_cand))
    return env


def _parse_diagnostics(payload: dict[str, Any]) -> list[Diagnostic]:
    return [
        Diagnostic(
            code=d.get("code", "error"),
            path=d.get("path", "$"),
            message=d.get("message", ""),
            hint=d.get("hint"),
        )
        for d in payload.get("diagnostics", [])
    ]


def check_spec(
    spec: Simulation | dict[str, Any] | str | Path,
    binary: str | Path | None = None,
) -> CheckResult:
    """Run `rattle check --json` on a Simulation, dictionary, or spec file path."""
    exe = _ensure_rattle(binary)
    cleanup = None
    if isinstance(spec, (str, Path)):
        spec_path = Path(spec)
    else:
        payload = _absolute_paths(spec.to_dict() if isinstance(spec, Simulation) else spec)
        tmp = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8")
        json.dump(payload, tmp, indent=2)
        tmp.close()
        spec_path = Path(tmp.name)
        cleanup = spec_path
    try:
        proc = subprocess.run(
            [str(exe), "check", str(spec_path), "--json"],
            capture_output=True,
            text=True,
            env=_env_with_models(),
        )
        data = _read_json(proc)
        return CheckResult(
            ok=bool(data.get("ok")),
            raw=data,
            diagnostics=_parse_diagnostics(data),
        )
    finally:
        if cleanup is not None and cleanup.exists():
            cleanup.unlink()


def run_spec(
    spec: Simulation | dict[str, Any] | str | Path,
    binary: str | Path | None = None,
    gpu: bool = False,
) -> RunResult:
    """Run `rattle run --json` and return a parsed `RunResult`."""
    exe = _ensure_rattle(binary, gpu=gpu)
    cleanup = None
    if isinstance(spec, (str, Path)):
        spec_path = Path(spec)
    else:
        payload = _absolute_paths(spec.to_dict() if isinstance(spec, Simulation) else spec)
        tmp = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8")
        json.dump(payload, tmp, indent=2)
        tmp.close()
        spec_path = Path(tmp.name)
        cleanup = spec_path
    try:
        proc = subprocess.run(
            [str(exe), "run", str(spec_path), "--json"],
            capture_output=True,
            text=True,
            env=_env_with_models(),
        )
        data = _read_json(proc)
        if not data.get("ok"):
            diags = _parse_diagnostics(data)
            msgs = "; ".join(f"[{d.code}] {d.path}: {d.message}" for d in diags)
            raise RuntimeError(f"rattle run failed: {msgs or proc.stderr.strip()}")
        # `null` is a value that is not finite.
        number = lambda x: float("nan") if x is None else float(x)  # noqa: E731
        return RunResult(
            ok=True,
            backend=data["backend"],
            units=data["units"],
            model=data["model"],
            n_atoms=int(data["n_atoms"]),
            n_dof=int(data["n_dof"]),
            box=[float(x) for x in data["box"]],
            steps=int(data["steps"]),
            dt=float(data["dt"]),
            e0=number(data["e0"]),
            mean_ke=number(data["mean_ke"]),
            mean_pe=number(data["mean_pe"]),
            mean_temperature=number(data["mean_temperature"]),
            mean_pressure=number(data["mean_pressure"]),
            mean_t_full=number(data["mean_t_full"]),
            final_pe=number(data["final_pe"]),
            final_virial=number(data["final_virial"]),
            max_rel_energy_drift=number(data["max_rel_energy_drift"]),
            momentum_norm=number(data["momentum_norm"]),
            wall_s=number(data["wall_s"]),
            steps_per_sec=number(data["steps_per_sec"]),
            ns_per_day=float(data["ns_per_day"]) if data.get("ns_per_day") is not None else None,
            raw=data,
        )
    finally:
        if cleanup is not None and cleanup.exists():
            cleanup.unlink()


def convert_structure(
    src: str | Path,
    dst: str | Path,
    units: str = "real",
    box: tuple[float, float, float] | None = None,
    binary: str | Path | None = None,
) -> None:
    """Convert coordinate formats via `rattle convert`."""
    exe = _ensure_rattle(binary)
    cmd = [str(exe), "convert", str(src), str(dst), "--units", units]
    if box is not None:
        cmd.extend(["--box", f"{box[0]},{box[1]},{box[2]}"])
    subprocess.run(cmd, check=True, env=_env_with_models())
