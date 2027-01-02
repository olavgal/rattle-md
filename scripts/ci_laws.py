#!/usr/bin/env python3
"""Examine the laws of mechanics with `rattle verify` for random systems and all engines.

`ci_random_systems.py` compares the engines with each other. Here, each engine must obey the laws without a different engine. Thus this test
also finds an error that all engines have. The laws are in `cli/src/laws.rs`, for example those of Newton and the conservation of energy.

Command: `ci_laws.py RATTLE [--first N] [--count N] [--engines cpu-f32,cuda] [-v]`.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ci_random_systems import CPU, KNOWN, REFUSED, ROOT, make, rounds, start_forces


def verify(binary: Path, number: int, engines: list[str]) -> tuple[list[str], str, dict[tuple[str, str], float]]:
    """The errors of one system, its type, and the value of each law."""
    errors, values = [], {}
    with tempfile.TemporaryDirectory(prefix="rattle_laws_") as tmp:
        folder = Path(tmp)
        spec, words = make(number, folder)
        spec["output"] = {}
        spec.get("electrostatics", {}).pop("pme_every", None)
        for engine in engines:
            spec["engine"] = {"backend": "cpu-f32" if engine == "mixed" else engine, "threads": 1}
            if engine == "mixed":
                spec["engine"]["precision"] = "mixed"
            (folder / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
            done = subprocess.run([str(binary), "verify", "spec.json", "--json"], cwd=folder, capture_output=True, text=True, timeout=600)
            try:
                out = json.loads(done.stdout)
            except json.JSONDecodeError:
                errors.append(f"{engine}: no JSON: {done.stderr[-300:]}")
                continue
            if "laws" not in out:
                codes = {d["code"] for d in out["diagnostics"]}
                if "equilibration became unstable" in str(out) and number not in KNOWN:
                    errors += start_forces(binary, folder, spec, [engine])
                elif (codes != {"overlapping_atoms"} or number in KNOWN) and (engine in CPU or not codes <= REFUSED):
                    errors.append(f"{engine}: {out['diagnostics'][0]}"[:400])
                continue
            for law in out["laws"]:
                value = float("inf") if law["value"] is None else law["value"]
                values[engine, law["law"]] = value / law["limit"]
                if not law["ok"]:
                    errors.append(f"{engine} does not obey `{law['law']}`: {value:.1e} (limit {law['limit']:.0e})")
    return errors, words, values


def check_laws(binary: Path, numbers: list[int], engines: list[str], threads: int = 4, show: bool = False) -> None:
    """Examine all systems, and stop with an error if an engine does not obey a law."""
    failed, count, worst, done = 0, 0, {}, Counter()
    with ThreadPoolExecutor(threads) as pool:
        for work in rounds(numbers, engines, done):
            for (number, _), (errors, words, values) in zip(work, pool.map(lambda w: verify(binary, *w), work)):
                failed += bool(errors)
                count += len(values)
                done.update({engine for engine, _ in values})
                for key, value in values.items():
                    worst[key] = max(worst.get(key, 0.0), value)
                if errors:
                    print(f"  system {number} ({words}): FAIL", flush=True)
                for text in errors:
                    print(f"    {text}", flush=True)
    if show:
        for (engine, law), value in sorted(worst.items()):
            print(f"  {engine:<8} {law:<20} largest value: {100 * value:.2g} % of the limit")
    if failed or count == 0:
        raise AssertionError(f"{failed} random systems do not obey the laws of mechanics")
    few = [e for e in engines if done[e] < 0.9 * len(numbers) and len(numbers) > 9]
    if few:
        raise AssertionError(f"{', '.join(few)} did not accept sufficient systems: {dict(done)}")
    counts = ", ".join(f"{done[e]} with {e}" for e in engines)
    print(f"[PASS] The random systems obey the laws of mechanics: {counts}, {count} values")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--engines", default=",".join(CPU))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("-v", action="store_true")
    args = parser.parse_args()
    os.environ.setdefault("RATTLE_MODELS_DIR", str(ROOT / "models"))
    chosen = [*(KNOWN if args.first == 0 else ()), *range(args.first, args.first + args.count)]
    check_laws(args.binary.resolve(), chosen, args.engines.split(","), args.threads, args.v)
