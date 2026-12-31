## Summary

<!-- Briefly describe what changed and why. -->

**Type of change** (check all that apply):
- [ ] CPU engine / physics (`md/`, `sim/`)
- [ ] GPU engine / shaders (`gpu/`)
- [ ] Analysis / tools / CI (`scripts/`, `tools/`, `.github/`)
- [ ] Documentation / examples (`README.md`, `benchmarks/`, `examples/`)

---

## 1. Correctness

- [ ] `python3 scripts/ci_check.py --check all` passes (style, typecheck, consistency, trust, unit tests, energy, memory)
- [ ] `scripts/ste_check.py --fail-on error` passes (if covered prose/comments changed)
- [ ] `python3 scripts/ci_physics_gate.py` passes (or `--skip-gpu` if no local Vulkan GPU)
- [ ] `python3 scripts/ci_threads.py` passes (`ThreadSanitizer`)
- [ ] New unit / reference tests added for new physics, options, or bug fixes (e.g., finite differences, `all-pairs` / `cluster-f64` parity, `1` vs `4` threads)
- [ ] For potentials / integrators / thermostats / pair lists: NVE drift and exact pair-list check (0 missed, 0 double) verified
- [ ] For GPU changes: `md_gpu --validate` and `md_gpu --check-list` pass (or note below if no local Vulkan GPU is available)
- [ ] Zero `unsafe` added to `md/src/*.rt` or `sim/src/main.rt`; existing Rattle/AnTT contracts preserved

<!-- Paste test summary or notes on physics validation / NVE drift / GPU availability here. -->

---

## 2. Speed (before vs after)

<!-- Required for engine, kernel, shader, or hot-path changes. Alternate base vs PR runs on the same machine (median or best of >= 3 runs). Write N/A for docs-only PRs. -->

- **Hardware:** (CPU / GPU model)
- **Base commit:**
- **Command(s):**

| Workload | Engine & Threads | Before (µs/step) | After (µs/step) | Change |
|---|---|---:|---:|---:|
| LJ 4,000 | | | | |
| LJ 32,000 | | | | |
| SPC/E 3,000 | | | | |
| SPC/E 24,000 | | | | |

---

## 3. Memory (before vs after)

<!-- Required for engine, data-structure, or GPU changes. Report peak RSS (e.g. `/usr/bin/time -v`) and GPU VRAM if applicable. Write N/A for docs-only PRs. -->

| Workload | Engine & Threads | Before Peak RSS (MiB) | After Peak RSS (MiB) | GPU VRAM (MiB, if applicable) |
|---|---|---:|---:|---:|
| SPC/E 3,000 | | | | |
| SPC/E 24,000 | | | | |
| LJ 32,000 | | | | |

---

## 4. Provenance

- [ ] If an LLM assisted with code, tests, or prose, this is disclosed below and recorded with `Assisted-by: <model> (<tool>)` commit trailers, and all reported test/benchmark numbers were executed directly.
