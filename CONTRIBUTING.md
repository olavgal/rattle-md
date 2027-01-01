# Conditions for new code and files

This file gives the conditions for a `PR` to `rattle-md`. All code must show correct results, speed values, and memory values.

## Conditions by type of file

- **Prose and example files**: Pass the format checks, link checks, and `ASD-STE100` checks (where `scripts/ste_check.py` examines the file). Example results must come from scripts and data in the tree.
- **Engine, physics, shader, kernel, and analysis code (`md/`, `sim/`, `gpu/`, `cuda/`)**: Pass all `CI` checks and add tests for new functions. Give speed and memory values before and after the change.
- **Vulkan primary backend**: `Vulkan` (`gpu/`) stays a primary portable backend for all GPU devices. Each new GPU function or speed increase that you add to `cuda/` must also operate in `gpu/`.

## 1. Correct results

Operate the local checks before you open a `PR`:

```sh
python3 scripts/ci_check.py --check all
python3 scripts/ci_physics_gate.py
python3 scripts/ci_threads.py
```

If you have the environments in `.tools/` (`python3 scripts/setup_env.py`), operate `python3 scripts/run_ci_local.py`.

For new physics, options, or analysis:

- Add unit tests in `md/src/` that compare results with a known value: finite-difference forces, virials against the energy derivative, or `all-pairs` and `cluster-f64` parity.
- Compare `1` thread with `4` threads for parallel code.
- For new potentials, integrators, thermostats, or pair lists, show that the `NVE` energy has no drift above the random-walk error. Make sure that default pair lists have zero pairs that are not in the list and zero double pairs.
- For `gpu/` or `cuda/` code, operate `md_gpu --validate`, `md_gpu --check-list`, `md_cuda --validate`, and `md_cuda --check-list`. If you have no `Vulkan` or `CUDA` `GPU`, state this condition in the `PR`.

### Tests for all types of systems

On 2027-01-01, an inspection found 30 errors, and all tests passed. The tests had only a small number of systems. An error occurred only if two or more functions operated together. Thus each change must obey these conditions:

- **New function or option**: Add it to the random systems in `scripts/ci_random_systems.py`. All engines must give the same result as `nlist`, or an error.
- **New input**: Each part must have an effect, or give an error. For each part, `scripts/ci_input_sensitivity.py` uses a different number or name. It also removes each line.
- **New limit**: If an engine uses different code from a number of atoms, `scripts/ci_size_limits.py` must examine the numbers below and above it. The script finds such limits in the source files.
- **New method of an engine**: Add it to the random sequences in `scripts/sequence_gate.rs`.
- **Laws of physics**: Each engine must obey the laws in `cli/src/laws.rs` (`rattle verify`) and in `scripts/ci_thermodynamics.py`, without a different engine. If you know a law that no test examines, add it.
- **Correction of an error**: Find the type of test that was missing, and add it for all engines and systems. Add the error to `scripts/ci_fault_injection.py`. The script puts it back into a copy of the code, and a test must find it. Operate the script if a test is different.
- **Large changes**: Operate `python3 scripts/ci_random_systems.py RATTLE --first 1000 --count 2000` with new numbers.
- **Parts without a test**: If a script cannot examine something, its output must contain `NOT EXAMINED`. `run_ci_local.py` shows a list of these lines at the end.

## 2. Speed

For `md/`, `sim/`, `gpu/`, or `cuda/` code, measure the previous version and the new version on the same host:

- Operate 3 or more tests of the previous version and the new version one after the other. Give the median or shortest time.
- State the `CPU` or `GPU` model, the thread count, the previous version, and the full commands.
- Standard workloads (`LJ 4k/32k`, `SPC/E 3k/24k`, and `TIP4P/2005` or salt water when used) must not become slower by more than the usual noise. Only make a step slower if a correction makes it necessary.

## 3. Memory

For `md/`, `sim/`, `gpu/`, or `cuda/` code, measure the maximum `RAM` of the previous version and the new version:

- Measure one small system and one large system (for example, 3,000 and 24,000 `SPC/E` atoms, or 4,000 and 32,000 `LJ` atoms) with `/usr/bin/time -v` or `python3 scripts/ci_check.py --check memory`.
- For `gpu/` or `cuda/` code, also give the maximum `VRAM`.
- `python3 scripts/ci_check.py --check memory` examines maximum `RAM` automatically in `CI`.

## 4. Safety, proofs, and prose

- **Safe `Rattle` and `CLI` source files**: Keep `md/src/*.rt`, `sim/src/main.rt`, and `cli/src/*.rs` without `unsafe` code. Put `unsafe` blocks only in `gpu/`, `cuda/`, or `md/shim/`.
- **Thread safety**: Code that changes [`md/shim/shared.rs`](md/shim/shared.rs) or thread barriers must pass `python3 scripts/ci_threads.py` (`ThreadSanitizer`).
- **Rattle and AnTT contracts**: Do not remove contracts in `.rt` files or specifications in `md/specs/`. If you have no local `Rattle` compiler, we operate `scripts/ci_check.py --check antt` and `scripts/ci_check.py --check proof` before we accept the `PR`.
- **`ASD-STE100` prose**: Root `*.md` files, `.rt`, `.rs`, `.comp`, `.py`, and `.antt` comments and docstrings must pass `scripts/ste_check.py --fail-on error`.
- **`LLM` information**: If an `LLM` wrote code, tests, or prose in the `PR`, state this fact clearly. Add an `Assisted-by: <model> (<effort>, <tool>)` line to each `git commit` (for example, `Assisted-by: Gemini Neon (XHigh, Antigravity)` or `Assisted-by: Claude Opus 5.6 (high, Claude Code)`). Make sure that all results come from tests and scripts that you operated.
