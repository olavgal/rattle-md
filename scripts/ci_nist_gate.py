#!/usr/bin/env python3
"""Compare the energy and the virial of all engines with the values from `NIST`.

`NIST` gives four files with positions for the Lennard-Jones fluid, and four files for SPC/E water. This project does not include them.
The script downloads them into `.tools/nist` and makes sure that they are correct. If it cannot get the files, it stops with a warning.

- https://www.nist.gov/mml/csd/chemical-informatics-group/lennard-jones-fluid-reference-calculations-cuboid-cell
- https://www.nist.gov/mml/csd/chemical-informatics-group/spce-water-reference-calculations-cuboid-cell-10a-cutoff

Usage: `ci_nist_gate.py [--skip-gpu]`.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import ci_analysis_gate
import ci_check

FOLDER = os.path.join(ROOT, ".tools", "nist")
ARCHIVES = {
    "lj": ("ljsampleconfigurations-targz", "3082426689d384196295709961056c7b833c6e525fd890b8eb3933cb1ea100ba"),
    "spce": ("spcesampleconfigurations-targz", "f9e969b45299b8c20c657fefef63f08f445c683781ad1a0f4b63470337e42b42"),
}
# The energy and the virial of the pairs with the cutoffs 3 and 4, without the correction for a longer distance.
LJ = {
    1: {3: (-4.3515e3, -5.6867e2), 4: (-4.4675e3, -1.2639e3)},
    2: {3: (-6.9000e2, -5.6846e2), 4: (-7.0460e2, -6.5599e2)},
    3: {3: (-1.1467e3, -1.1649e3), 4: (-1.1754e3, -1.3371e3)},
    4: {3: (-1.6790e1, -4.6249e1), 4: (-1.7060e1, -4.7869e1)},
}
# `(E_total - E_LRC) / k_B` in K.
SPCE = {1: -4.88604e5 + 8.23715e2, 2: -1.06590e6 + 3.29486e3, 3: -1.71488e6 + 7.41343e3, 4: -3.20501e6 + 1.37286e4}
# The error of the values from `NIST` is 4e-5 or less. For water, their Ewald sum also stops at a small `k`. This changes the energy by 2e-5.
LIMIT = 6.0e-5


def files() -> bool:
    """Download the files if necessary. The result is `False` if this is not possible."""
    for name, (page, digest) in ARCHIVES.items():
        folder = os.path.join(FOLDER, name)
        if os.path.isdir(folder):
            continue
        request = urllib.request.Request(f"https://www.nist.gov/document/{page}", headers={"User-Agent": "reference-check/1.0"})
        try:
            with urllib.request.urlopen(request, timeout=60) as reply:
                data = reply.read()
        except OSError as error:
            print(f"  WARNING: no access to the files of NIST ({error})")
            return False
        if hashlib.sha256(data).hexdigest() != digest:
            raise SystemExit(f"the archive {page} is not the expected file")
        with tarfile.open(fileobj=io.BytesIO(data)) as tar:
            tar.extractall(folder, filter="data")
    return True


def main() -> None:
    """Compile the tool and compare each value with that of NIST."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-gpu", action="store_true")
    gpu = not parser.parse_args().skip_gpu and shutil.which("glslc") is not None
    if not files():
        return
    failed, count = False, 0
    with tempfile.TemporaryDirectory(prefix="rattle_nist_") as tmp:
        ci_analysis_gate.compile_all(tmp, gpu=gpu)
        tool = os.path.join(tmp, "nist_gate")
        flags = ["--edition=2024", "-C", "opt-level=3", "-C", "codegen-units=1", *ci_check.rustc_target_flags(), "-A", "warnings"]
        flags += ["--extern", f"md={tmp}/libmd.rlib"]
        if gpu:
            flags += ["--cfg", "gpu", "--extern", f"md_gpu={tmp}/libmd_gpu.rlib", "-l", "vulkan"]
        subprocess.run(["rustc", *flags, os.path.join(SCRIPTS_DIR, "nist_gate.rs"), "-o", tool], check=True)
        cases = [("lj", c, cut, want) for c, by_cut in LJ.items() for cut, want in by_cut.items()]
        cases += [("spce", c, 1.0, (want, None)) for c, want in SPCE.items()]
        for kind, c, cut, want in cases:
            path = os.path.join(FOLDER, kind, f"{kind}_sample_config_periodic{c}.txt")
            res = subprocess.run([tool, os.path.join(tmp, "spv"), kind, str(cut), path], capture_output=True, text=True)
            if res.returncode != 0:
                raise SystemExit(f"the tool stopped: {res.stderr}")
            for line in res.stdout.splitlines():
                engine, *values = line.split()
                errors = [abs(float(v) / w - 1.0) for v, w in zip(values, want) if w is not None]
                good = max(errors) < LIMIT
                failed, count = failed or not good, count + 1
                text = ", ".join(f"{name} {e:.1e}" for name, e in zip(("energy", "virial"), errors))
                print(f"  {kind:<5} {c}  cutoff {cut:<4} {engine:<12} {text} (limit {LIMIT:.0e})  {'PASS' if good else 'FAIL'}")
    # The three CPU engines operate on all 12 files and cutoffs. Some boxes are too small for the GPU engine.
    if failed or count < 36 + 7 * gpu:
        raise SystemExit("NIST gate failed")
    print("  NIST gate: OK")


if __name__ == "__main__":
    main()
