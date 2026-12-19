# Rattle 3D Lennard-Jones Molecular Dynamics Simulator

A 3D molecular dynamics simulator written in [Rattle](https://github.com/anthropics/rattle) (Anthropic's dependently-typed, Rust-like systems language with AnTT formal specifications and proofs).

## Physics Model

- **Interaction potential**: Truncated-and-shifted Lennard-Jones 12-6 potential in reduced units ($\sigma = 1$, $\varepsilon = 1$, $m = 1$, $k_B = 1$) with energy shift $V_{\text{shift}} = V(r_c)$ for continuity at $r_c$.
- **Boundary conditions**: Cubic periodic boundary conditions (PBC) with minimum-image convention ($r_c \le L/2$ enforced at parameter validation).
- **Time integration**: Symplectic **Velocity-Verlet** integrator.
- **Initialization**: Face-centered cubic (FCC) crystal lattice ($N = 4 n_c^3$) with deterministic SplitMix64 + Box-Muller Maxwell-Boltzmann velocities, zeroed center-of-mass drift, and exact initial temperature scaling.
- **Thermostat**: Optional Berendsen weak-coupling NVT equilibration followed by microcanonical (NVE) production.
- **Observables**: Kinetic energy, potential energy, total energy, instantaneous temperature, virial pressure, center-of-mass momentum, and optional `.xyz` trajectory export.

## Force Engines

Select the force engine via `--engine <name>`:

| Engine | Module | Precision | Algorithm |
|---|---|---|---|
| `cluster-f32` | [`md/src/cluster.rt`](md/src/cluster.rt) | `f32` SIMD (`V8` / 8-wide) | Two-level fused prune-and-force **NBN 4x8** cluster engine (2D X-Y columns + Z-sorted 8-atom clusters, 27 periodic shift slabs, 4-rotation self-cluster kernel, fast `rcp` + 1 Newton-Raphson FMA, fused SIMD Verlet + top-2 displacement trigger). |
| `cluster-f64` | [`md/src/cluster.rt`](md/src/cluster.rt) | `f64` SIMD (`V4` / 4-wide) | Two-level fused prune-and-force **NBN 4x4** cluster engine in pure double precision. |
| `nlist` (default) | [`md/src/neighbor.rt`](md/src/neighbor.rt), [`md/src/system.rt`](md/src/system.rt) | `f64` scalar | Full Verlet neighbor list rebuilt from a cell list, designed for lock-free atom-parallel execution. |
| `all-pairs` | [`md/src/system.rt`](md/src/system.rt) | `f64` scalar | Reference $O(N^2)$ loop with Newton's 3rd law. |

Portable SIMD operations (`V8`, `M8`, `V4`, `M4`) live behind [`md/src/simd_ops.rt`](md/src/simd_ops.rt) using Rattle's `core::simd` (`f32x8`, `f64x4`), keeping [`md/src/cluster.rt`](md/src/cluster.rt) free of `unsafe` and architecture-specific intrinsics.

## Electrostatics (Smooth PME)

Per-atom charges with Smooth Particle Mesh Ewald are available in every engine ([`md/src/pme.rt`](md/src/pme.rt)):

- **Real space**: exact `erfc` (Cody rational approximation) for `all-pairs`/`nlist`; branchless SIMD rational fits of the Ewald force correction (`P5/Q5` Estrin form in `f32`, `P8/Q8` in `f64`) inside the cluster kernels.
- **Reciprocal space**: 8-wide SIMD order-4 B-spline spreading/gathering (`V8` splines + `F4` factorized grid-row updates) on a halo-padded grid, and a dependency-free L1-fused mixed-radix (8, 4, 2, 3, 5) 3D R2C/C2R FFT using `V8::transpose8`.
- `alpha` is chosen from `erfc(alpha * rc) = rtol` (default `1e-5`); the grid size is picked automatically as an even 5-smooth number.
- Tests check `erfc` against reference values, the FFT against a naive DFT, PME against a direct Ewald sum and finite differences, and the cluster engines against the all-pairs reference across 9 grid sizes.

```sh
# 4,000-ion +/-1 molten salt with PME, f32 cluster engine
md_sim --cells 10 --density 0.7 --temp 2.0 --charge 1.0 --engine cluster-f32
# Options: --coulomb-const K  --pme-alpha A  --pme-grid K  --pme-rtol TOL
```

Single P-core benchmark ([`benchmarks/bench_coulomb_4000.py`](benchmarks/bench_coulomb_4000.py); N=4000, q=±1, ρ\*=0.7, T\*=2.0, rc=2.5, PME 40³, matched 0.25 pair buffer, 1,000 NVE steps):

| Engine | Time (ms) | steps/s | Matom-steps/s | vs GROMACS | `\|dE/E0\|` |
|---|---:|---:|---:|---:|---:|
| **Rattle `cluster-f32` (4x8+PME)\*** | **661.33** | **1512.1** | **6.05** | **1.17x** | `1.14e-04` |
| GROMACS 2026.3 (4x8+PME) | 773.00 | 1293.7 | 5.17 | 1.00x | `1.59e-04` |
| Rattle `cluster-f64` (4x4+PME)\* | 2442.98 | 409.3 | 1.64 | 0.32x | `1.71e-04` |
| OpenMM 8.6 CPU (`f32`+PME) | 2488.68 | 401.8 | 1.61 | 0.31x | `2.19e-04` |
| LAMMPS 2025 (`f64`+PPPM) | 4334.35 | 230.7 | 0.92 | 0.18x | `1.21e-04` |

Initial potential energy agrees with GROMACS to 3.2e-6 relative (and `cluster-f32` matches `cluster-f64` to 1.5e-8 relative). LAMMPS uses PPPM (different discretization error); OpenMM uses unshifted LJ.

## Single-Core Benchmark (4,000 Supercritical LJ Atoms)

Pinned to a single P-core (`taskset -c 0`, median of 3 runs) on Intel Core Ultra 7 258V (Lunar Lake, AVX2+FMA) for $N = 4000$, $\rho^* = 0.7$, $T^* = 2.0$, $r_c = 2.5$, $\Delta t^* = 0.005$, 1,000 NVE steps via [`benchmarks/bench_supercritical_4000.py`](benchmarks/bench_supercritical_4000.py):

| Engine | Time (ms) | steps/s | Matom-steps/s | vs GROMACS | `\|dE/E0\|` |
|---|---:|---:|---:|---:|---:|
| **Rattle `cluster-f32` (4x8 AVX2)\*** | **274.53** | **3642.6** | **14.57** | **1.15x** | `6.65e-05` |
| GROMACS 2026.3 (4x8 `f32` AVX2) | 317.00 | 3154.6 | 12.62 | 1.00x | `3.77e-04` |
| **Rattle `cluster-f64` (4x4 AVX2)\*** | **376.66** | **2654.9** | **10.62** | **0.84x** | `3.00e-04` |
| LAMMPS 2025 (`f64` half Verlet) | 1643.56 | 608.4 | 2.43 | 0.19x | `3.00e-04` |
| OpenMM 8.6 CPU (`f32` SIMD NB) | 1708.39 | 585.3 | 2.34 | 0.19x | `9.13e-04` |
| Rattle `nlist` (`f64` scalar full)\* | 3626.74 | 275.7 | 1.10 | 0.09x | `4.68e-04` |

> \* **Compiler caveat**: Because the `rattle` compiler is not bootstrapped locally, all tests and benchmarks above were compiled with `rustc --edition=2024 -C opt-level=3 -C target-cpu=native` after stripping Rattle proof annotations and substituting `md/src/simd_ops.rt` (`core::simd`) with an equivalent AVX2+FMA shim (`benchmarks/bench_supercritical_4000.py`).

## Designed for Parallel CPUs and GPUs

- **Full neighbor list (`nlist`)**: Each pair is stored under both atoms in fixed-size slots (`neighbors[i*stride .. i*stride + counts[i]]`), so atoms compute forces and build entries independently with no atomics. [`forces_for_atoms`](md/src/system.rt) processes any atom range with bit-identical reduction order regardless of partition.
- **Cluster engines (`cluster-f32`, `cluster-f64`)**: Spatially sorted fixed-width clusters (4x8 / 4x4) with 27 periodic shift slabs match the layout used by GROMACS NBNxM for both multi-core CPU threading (thread-local force reduction or full-list cluster dispatch) and GPU warp/wavefront kernels.
- **Not built yet**: Multi-threaded CPU execution (`std::thread::scope`), GPU kernels (Rattle currently targets x86-64 Linux, so GPU kernels would live outside Rattle's proof boundary), and a planned local-LLM frontend that translates natural-language system descriptions into run files.

## Rattle Verification Design

> [!WARNING]
> No Rattle compiler is bootstrapped here, so none of the contracts, ghost invariants, or `Invariants.antt` entries have been checked by AnTT. They follow `anthropics/rattle`'s conventions but may not prove as written. `neighbor.rt`, `simd_ops.rt`, `cluster.rt`, and `pme.rt` do not have formal contracts yet.

Following the architecture of Rattle's verified ray tracer (`examples/ray_tracer/plain`):

- `md/src/lib.rt` sets `#![targets("x86_64-linux")]` and `#![total]` across the core physics library.
- `md/src/vec3.rt` attaches exact IEEE-754 `binary64` operator contracts (`md/specs/Operators.antt`) to `Vec3` arithmetic.
- `md/src/system.rt` attaches `ghost` struct invariants to `System` stating `length velocities ≡ length positions` and `length forces ≡ length positions`, plus `ensures` clauses for particle count preservation and exact FCC lattice sizing `4 * cells^3`.
- `md/proofs/Invariants.antt` and `md/proofs/Lib.antt` provide loop invariants, termination measures, and `default_tactic` rules for AnTT.
- `sim/src/main.rt` is the CLI driver (`rattle_binary` with `o3 = True`).

## Building & Running

Prerequisites for a native Rattle build: x86-64 Linux with AVX2, Bazelisk (`bazel`), and a bootstrapped checkout of `anthropics/rattle`. Update `local_path_override` in `MODULE.bazel` to point to your `rattle/rattle` directory.

```sh
# Incremental verification of the core MD library
bazel run //md:md.dev

# Full verified build + unit tests
bazel build //md //sim:md_sim
bazel test //md:md_test

# Run a 4,000-atom supercritical LJ simulation with the AVX2 NBN 4x8 cluster engine
bazel run //sim:md_sim -- --cells 10 --density 0.7 --temp 2.0 --dt 0.005 \
  --equil 200 --steps 1000 --engine cluster-f32 --skin-outer 1.15 --skin-inner 0.25
```
