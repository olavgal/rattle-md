#!/usr/bin/env python3
"""The script makes the tool environments for the checks and the benchmarks in `.tools/`.

The files in `env/` give the version of each package:
- `env/ste-env-requirements.txt`: the ASD-STE100 checker (Python 3.12).
- `env/md-env-linux-64.txt`: GROMACS, LAMMPS and OpenMM (`conda` packages for `linux-64`).
- `env/infretis-env-requirements.txt`: `infretis` for `tools/infretis` (Python 3.12).

Usage:
- `python3 scripts/setup_env.py [--only ste|md|infretis] [--force]` makes the environments.
- `python3 scripts/setup_env.py --write-lock` writes the files in `env/` again from the environments in `.tools/`.
  Do this step after you install a different version in `.tools/`.

For the checker environment, the script uses `uv`, or `python3.12 -m venv` if `PATH` does not have `uv`.
For the engine environment, the script uses `MAMBA_EXE`, `micromamba`, `mamba` or `conda`.
If the script does not find one of these tools, the script downloads `micromamba` into `.tools/bin/`.
The `.tools/` directory is in `.gitignore` and `.bazelignore`. `scripts/run_ci_local.py` finds the tools there.
For the benchmark scripts, use `.tools/md-env/bin/python`.
The benchmark scripts find `gmx` and `lmp` in the same directory as this Python binary.
"""
import argparse
import os
import platform
import shutil
import subprocess
import tarfile
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS = os.path.join(ROOT, ".tools")
STE_PREFIX = os.path.join(TOOLS, "ste-env")
MD_PREFIX = os.path.join(TOOLS, "md-env")
STE_REQ = os.path.join(ROOT, "env", "ste-env-requirements.txt")
MD_LOCK = os.path.join(ROOT, "env", "md-env-linux-64.txt")
INFRETIS_PREFIX = os.path.join(TOOLS, "infretis-env")
INFRETIS_REQ = os.path.join(ROOT, "env", "infretis-env-requirements.txt")
MICROMAMBA_URL = "https://micro.mamba.pm/api/micromamba/linux-64/latest"
STE_HEADER = (
    "# Exact versions of the ASD-STE100 checker environment (Python 3.12).\n"
    "# scripts/setup_env.py installs this file into .tools/ste-env.\n"
    "# To change a version, install it into .tools/ste-env and run: python3 scripts/setup_env.py --write-lock\n"
)
MD_HEADER = (
    "# Exact conda packages (linux-64) of the comparison engines: GROMACS (mixed precision), LAMMPS and OpenMM, with Python.\n"
    "# scripts/setup_env.py makes .tools/md-env from this file.\n"
    "# To change a version, install it into .tools/md-env and run: python3 scripts/setup_env.py --write-lock\n"
    "@EXPLICIT\n"
)


def run(cmd: list[str]) -> None:
    """The function shows a command and starts the command. The script stops if the command gives an error."""
    print("  $ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def output(cmd: list[str]) -> str:
    """The function starts a command and gives its standard output."""
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout


def make_ste_env(prefix: str) -> str:
    """The function makes the checker environment and gives the path of its Python binary."""
    python = os.path.join(prefix, "bin", "python")
    uv = shutil.which("uv")
    if uv:
        run([uv, "venv", "--python", "3.12", prefix])
        run([uv, "pip", "install", "--python", python, "-r", STE_REQ])
    else:
        base = shutil.which("python3.12")
        if base is None:
            raise SystemExit("Python 3.12 is necessary: install uv or python3.12.")
        run([base, "-m", "venv", prefix])
        run([python, "-m", "pip", "install", "-r", STE_REQ])
    run([python, "-c", "import ste100, spacy; spacy.load('en_core_web_sm'); print('ste100 and en_core_web_sm: OK')"])
    return python


def make_infretis_env(prefix: str) -> str:
    """The function makes the environment for `tools/infretis`. `infretis` operates only with a Python version before 3.14."""
    python = os.path.join(prefix, "bin", "python")
    uv = shutil.which("uv")
    if uv:
        run([uv, "venv", "--python", "3.12", prefix])
        run([uv, "pip", "install", "--python", python, "-r", INFRETIS_REQ])
    else:
        run(["python3.12", "-m", "venv", prefix])
        run([python, "-m", "pip", "install", "-r", INFRETIS_REQ])
    return python


def download_micromamba() -> str:
    """The function downloads `micromamba` into `.tools/bin/` and gives its path."""
    dest = os.path.join(TOOLS, "bin", "micromamba")
    print(f"  download {MICROMAMBA_URL}", flush=True)
    with urllib.request.urlopen(MICROMAMBA_URL, timeout=120) as resp, tarfile.open(fileobj=resp, mode="r|bz2") as tar:
        for member in tar:
            if member.name == "bin/micromamba" and member.isfile():
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                with tar.extractfile(member) as src, open(dest, "wb") as out:
                    shutil.copyfileobj(src, out)
                os.chmod(dest, 0o755)
                return dest
    raise SystemExit("The micromamba archive has no bin/micromamba.")


def find_mamba() -> str:
    """The function finds `micromamba`, `mamba` or `conda`.

    If the function does not find one of these tools, the function downloads `micromamba`.
    """
    local = os.path.join(TOOLS, "bin", "micromamba")
    for cand in (os.environ.get("MAMBA_EXE"), shutil.which("micromamba"), shutil.which("mamba"), shutil.which("conda"), local):
        if cand and os.path.exists(cand):
            return cand
    return download_micromamba()


def make_md_env(prefix: str) -> str:
    """The function makes the engine environment and gives the path of its GROMACS binary."""
    if (platform.system(), platform.machine()) != ("Linux", "x86_64"):
        raise SystemExit("The engine lock file is for linux-64 (Linux on x86_64) only.")
    run([find_mamba(), "create", "--yes", "--prefix", prefix, "--file", MD_LOCK])
    gmx = os.path.join(prefix, "bin", "gmx")
    res = subprocess.run([gmx, "--version"], capture_output=True, text=True, check=True)
    version = [line.strip() for line in (res.stdout + res.stderr).splitlines() if line.startswith("GROMACS version")]
    print("  " + (version[0] if version else "gmx: OK"))
    if not os.path.exists(os.path.join(prefix, "bin", "lmp")):
        raise SystemExit("The engine environment has no lmp binary.")
    run([os.path.join(prefix, "bin", "python"), "-c", "import openmm; print('OpenMM', openmm.__version__)"])
    return gmx


def write_lock() -> None:
    """The function writes the version files in `env/` again from the environments in `.tools/`."""
    python = os.path.join(STE_PREFIX, "bin", "python")
    for path in (python, MD_PREFIX):
        if not os.path.exists(path):
            raise SystemExit(f"{path} does not exist: make the environments first.")
    uv = shutil.which("uv")
    freeze = output([uv, "pip", "freeze", "--python", python] if uv else [python, "-m", "pip", "freeze"])
    pins = [line.strip() for line in freeze.splitlines() if line.strip()]
    local = [pin for pin in pins if pin.startswith("-e") or "file:" in pin]
    if local:
        raise SystemExit(f"These packages come from local folders, which other computers do not have: {local}")
    listing = output([find_mamba(), "list", "--prefix", MD_PREFIX, "--explicit", "--md5"])
    urls = [line.strip() for line in listing.splitlines() if line.startswith("https://")]
    with open(STE_REQ, "w") as f:
        f.write(STE_HEADER + "\n".join(pins) + "\n")
    with open(MD_LOCK, "w") as f:
        f.write(MD_HEADER + "\n".join(urls) + "\n")
    print(f"{STE_REQ}: {len(pins)} packages\n{MD_LOCK}: {len(urls)} packages")


def main() -> None:
    """The function makes the environments that the arguments select."""
    parser = argparse.ArgumentParser(description="Make the tool environments in .tools/.")
    parser.add_argument("--only", choices=("ste", "md", "infretis"), help="make only this environment")
    parser.add_argument("--force", action="store_true", help="remove an environment that exists and make it again")
    parser.add_argument("--write-lock", action="store_true", help="write the files in env/ again from .tools/")
    args = parser.parse_args()
    if args.write_lock:
        write_lock()
        return
    for name, make, prefix in (("ste", make_ste_env, STE_PREFIX), ("md", make_md_env, MD_PREFIX), ("infretis", make_infretis_env, INFRETIS_PREFIX)):
        if args.only and args.only != name:
            continue
        if os.path.exists(prefix):
            if not args.force:
                print(f"{prefix} exists (use --force to make it again).")
                continue
            shutil.rmtree(prefix)
        print(f"Making {prefix}", flush=True)
        print(f"  ready: {make(prefix)}")


if __name__ == "__main__":
    main()
