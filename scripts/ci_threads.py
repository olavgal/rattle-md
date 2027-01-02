#!/usr/bin/env python3
"""Examine the memory access of the threads in the parallel steps with `ThreadSanitizer`.

`md/shim/shared.rs` has no locks. Thus a barrier must be between a change of a value and its use by a different thread. This test
examines each memory access of some unit tests. It also removes one barrier, to make sure that it finds such an error.
"""

from __future__ import annotations

import concurrent.futures
import os
import re
import subprocess
import sys
import tempfile

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import ci_check

# LJ, neutral mixtures, rigid and flexible water, water with four sites, ions, the thermostat, r-RESPA PME, and two stages in each step.
# The last one has molecules with constraints and with virtual sites that are not in rigid water.
TESTS = [
    "cluster_f32_and_f64_parallel_match",
    "cluster_engines_match_scalar_on_neutral_binary_lj_mixture",
    "respa_pme_every_2_conserves_energy_and_matches_serial_parallel",
    "two_stage_parallel",
    "all_engines_are_equal",
    "salt_water",
    "mixed_precision",
    "sites_and_constraints_with_threads",
]
# The FFT reads the charges of all threads after this barrier.
NECESSARY = "// Phase 2a"


def races(report: str) -> int:
    """Count the reports in which the two accesses are from threads of a parallel step.

    `ThreadSanitizer` does not examine the standard library. Thus there are also reports for the memory of threads that are at their
    end. In these reports, only one access is from a thread of a step.
    """
    count = 0
    for part in report.split("WARNING: ThreadSanitizer: data race")[1:]:
        now, *before = re.split(r"\n\s*Previous ", part, maxsplit=1)
        count += bool(before) and "run_thread" in now and "run_thread" in before[0].split("Location is")[0]
    return count


def run(name: str, tmp: str, remove: str | None, tests: list[str]) -> int:
    """Compile the tests with `ThreadSanitizer`, and give the number of errors."""
    folder = os.path.join(tmp, name)
    lib, _ = ci_check.stage_rust_sources(folder, use_real_simd=False)
    if remove:
        path = os.path.join(os.path.dirname(lib), "cluster.rs")
        with open(path, encoding="utf-8") as fh:
            text = fh.read()
        end = text.index(remove)
        start = text.rindex("\n", 0, text.rindex("barrier.wait(tid);", 0, end))
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text[:start] + text[text.index("\n", start + 1) :])
    tool = os.path.join(folder, "md_test")
    flags = ["--edition=2024", "-C", "opt-level=2", *ci_check.rustc_target_flags(), "-Zsanitizer=thread", "-C", "unsafe-allow-abi-mismatch=sanitizer"]
    env = dict(os.environ, RUSTC_BOOTSTRAP="1", TSAN_OPTIONS="halt_on_error=0 exitcode=0")
    subprocess.run(["rustc", *flags, "-A", "warnings", "--test", "--crate-name=md", lib, "-o", tool], check=True, env=env)
    res = subprocess.run([tool, "--test-threads", "1", *tests], capture_output=True, text=True, env=env)
    if "test result: ok" not in res.stdout and not remove:
        raise SystemExit(f"the unit tests failed:\n{res.stdout[-2000:]}")
    return races(res.stdout + res.stderr)


def main() -> None:
    """Examine the correct code, and the code without one barrier."""
    with tempfile.TemporaryDirectory(prefix="rattle_threads_") as tmp, concurrent.futures.ThreadPoolExecutor(2) as pool:
        correct = pool.submit(run, "correct", tmp, None, TESTS)
        error = pool.submit(run, "error", tmp, NECESSARY, TESTS[:2])
        found, control = correct.result(), error.result()
    print(f"  races between the threads: {found}, without one barrier: {control}")
    if found or not control:
        raise SystemExit("thread check failed")
    print("  Thread check: OK")


if __name__ == "__main__":
    main()
