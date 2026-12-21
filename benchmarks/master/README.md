# Master benchmark

rattle-md commit `57545ce`, unless a row names a patch or the two-stage integrator. Commit `35eff7b` applies the five patches of the defects table. All numbers are in [`data.json`](data.json). `python3 make_figures.py` (matplotlib) makes the figures in [`figures/`](figures/) (PNG, 300 dpi, and PDF).

## Systems

| Benchmark | System | Settings (all engines) |
|---|---|---|
| LJ/cut | 4000 atoms, ρ\* = 0.7, T\* ≈ 2.0 | cut-off 2.5 σ, potential shift, step 0.005 τ, NVE |
| LJ/spline | 4000 atoms, ρ\* = 0.7, T\* ≈ 2.0 | Hafskjold spline (LAMMPS `lj/cubic`), cut-off 1.737 σ, step 0.005 τ, NVE |
| SPC/E | 1000 rigid molecules, 300 K, 0.997 g/cm³ | cut-off 0.9 nm, potential shift, PME 32³, order 4, α = 3.4705 nm⁻¹, step 2 fs, NVE |
| SPC/Fw | 1000 flexible molecules, 300 K | as SPC/E, step 0.5 fs, NVE |

Drift runs: all engines start from the same state files. Pair lists are exact (no missed pairs) unless a row gives the list settings.

## Hardware and engines

| Short name | CPU | GPU |
|---|---|---|
| 258V | Intel Core Ultra 7 258V, 4 P + 4 E cores | Intel Arc 140V |
| 275HX | Intel Core Ultra 9 275HX, 8 P + 16 E cores | NVIDIA GeForce RTX 5090 Laptop GPU, 24 GB |
| 12600K | Intel Core i5-12600K, 6 P + 4 E cores | NVIDIA GeForce RTX 3060 Ti, 8 GB |

| Engine | Version and build | Precision | Hardware |
|---|---|---|---|
| rattle-md | cluster-f32, cluster-f64, Vulkan GPU | `f32` (cluster-f32, GPU), `f64` (cluster-f64) | all |
| GROMACS | 2026.3 | mixed | 258V |
| GROMACS | 2026.3, conda-forge `nompi_dblprec` (`gmx_d`) | double | 12600K |
| LAMMPS | 2025 | double | 258V |
| OpenMM | 8.6.1, CPU and Reference platforms | CPU: single; Reference: double | 258V |
| HOOMD-blue | 7.2.2, conda-forge, CUDA 12.9 | double (also on the GPU) | 12600K, RTX 3060 Ti |
| ESPResSo | 5.0.2, from source: release, `-march=native`, FFTW | double | 12600K |

Engine settings:

- GROMACS: `md-vv`, potential shift, PME 32³, order 4, `ewald-rtol` 1e-5 (α = 3.4705 nm⁻¹). The double build uses the same `.mdp` files as the mixed build. With `continuation = yes`, `md-vv` starts from v(0) + (Δt/2) F(0)/m: for LJ s1 the kinetic energy at t = 0 is 12000.9966 (state file: 11983.1554), and the total energy of the GROMACS double LJ runs is 0.0045 ε per atom above that of the other engines.
- HOOMD-blue: LJ with `mode="shift"`. Water: PPPM 32³, order 4, Ewald splitting κ = 3.20 nm⁻¹ (HOOMD-blue's choice). SPC/E: rigid bodies (`hoomd.md.constrain.Rigid`). SPC/Fw: harmonic bonds and angles, exclusions `bond` and `1-3`. Pair list buffer 0.3 σ (LJ) and 0.15 nm (water), displacement check at each step.
- ESPResSo: LJ with `shift="auto"`. P3M 32³, order 4, α as rattle and GROMACS. SPC/E: `RigidBond` (SHAKE and RATTLE), tolerances 1e-10, with the RATTLE patch below. A bonded Coulomb term (prefactor −138.935) on the 3 pairs of each molecule removes the Coulomb interaction in the molecule. Regular decomposition with Verlet lists, skin 0.3 σ (LJ) and 0.15 nm (water).
- ESPResSo 5.0.2 RATTLE fault: `apply_positional_correction` (`src/core/rattle.cpp`) adds the position correction Δx to the velocity; the correct velocity change is Δx/Δt. One rigid SPC/E molecule that turns in vacuum, no forces, Δt = 0.002: the kinetic energy falls to 0.61 of the start value in 1000 steps (Δt = 1: 1.000000). SPC/E benchmark at 2 fs: the total energy falls by 13000 kJ/mol in 750 steps. Patched build (3 files, Δx/Δt): kinetic energy of the molecule 1.000000 (Δt = 0.002 and 0.0005); SPC/E total energy −38730 ± 2 kJ/mol over 1000 steps. The development branch has the same line (2026-12-21). The ESPResSo SPC/E rows use the patched build.

## Speed

Time per MD step in microseconds (ms where marked), lower is better.

### Core Ultra 7 258V and Arc 140V

![Speed of the engines, Core Ultra 7 258V](figures/speed_core_ultra_7_258v.png)

**Figure 1.** Core Ultra 7 258V and Arc 140V: (a) LJ, 4000 atoms; (b) SPC/E, 1000 molecules, 2 fs; (c) SPC/Fw, 1000 molecules, 0.5 fs. CPU engines: best of 1, 4 and 8 threads.

1 thread / 4 P-cores / 8 cores (`benchmarks/bench_multicore.py`: 1000 steps, median of 3):

| Benchmark | rattle cluster-f32 | rattle Vulkan GPU | GROMACS mixed | LAMMPS | OpenMM CPU |
|---|---|---|---|---|---|
| LJ | 249 / 101 / 109 | 59 | 305 / 139 / 274 | 1316 / 503 / 546 | 1414 / 688 / 740 |
| SPC/E | 1282 / 490 / 494 | 274 | 1249 / 535 / 793 | 7990 / 4969 / 5123 | 5568 / 2390 / 2033 |
| SPC/Fw | 1175 / 411 / 373 | 259 | 1262 / 533 / 744 | 6543 / 4673 / 4554 | 5252 / 2252 / 1799 |

OpenMM Reference platform (double): 41 ms (LJ) and 115 ms (SPC/E) per step.

### Core i5-12600K and RTX 3060 Ti

![Speed of the engines, Core i5-12600K](figures/speed_core_i5_12600k.png)

**Figure 2.** Core i5-12600K and RTX 3060 Ti, log scale: (a) LJ; (b) SPC/E; (c) SPC/Fw. Markers: 1 thread (CPU 0), 4 and 6 threads (one thread on each P-core), GPU.

Time of the MD loop (no set-up), best of 3, µs. 1 / 4 / 6 threads; ESPResSo: MPI ranks. rattle CPU: velocity Verlet of the two-stage build; rattle GPU: `57545ce` with patches 1 and 2 (the GPU code of `35eff7b`), pinned to CPU 0; `57545ce` without the patches: the same times within 1 %. HOOMD-blue GPU: LJ timed after the kernel autotuning; water: the best long drift run (5 × 10⁵ to 10⁶ steps, energy output every 100 steps).

| Engine | LJ | SPC/E | SPC/Fw |
|---|---|---|---|
| rattle cluster-f32 | 262 / 92 / 73 | 1 337 / 435 / 331 | 1 211 / 365 / 268 |
| rattle cluster-f64 | 399 / 204 / 176 | 3 548 / 2 154 / 2 048 | 3 269 / 1 952 / 1 812 |
| GROMACS 2026.3, double | 568 / 196 / 154 | 3 229 / 1 002 / 1 164 | 3 259 / 970 / 720 |
| ESPResSo 5.0.2 (MPI ranks) | 5 384 / 1 796 / 1 315 | 39 286 / 128 432 / – | 25 450 / 9 853 / – |
| HOOMD-blue 7.2.2, CPU (1 thread) | 2 791 | 81 102 | 66 044 |
| rattle Vulkan, RTX 3060 Ti | 23 | 181 | 147 |
| HOOMD-blue 7.2.2, RTX 3060 Ti | 227 | 5 868 | 3 949 |

### Core Ultra 9 275HX and RTX 5090 Laptop GPU

rattle `57545ce`, best of 3:

| Benchmark | 1 thread | 4 threads | 8 P-cores | Vulkan GPU | ns/day on the GPU |
|---|---|---|---|---|---|
| LJ | 226 | 110 | 88 | 22 | – |
| SPC/E | 1196 | 497 | 360 | 166 | 1042 |
| SPC/Fw | 1165 | 411 | 284 | 147 | 294 |

- cluster-f64, 1 and 8 threads: LJ 419 and 228, SPC/E 3437 and 2129, SPC/Fw 3145 and 1865.
- Vulkan GPU, 4096 and 8000 SPC/E molecules: RTX 5090 286 and 352; RTX 3060 Ti 364 and 537.
- Fit of t(n) = s + p/n to 1, 4 and 8 threads: s = 65 µs (LJ) and 226 µs (SPC/E); at 8 threads s is 74 % (LJ) and 63 % (SPC/E) of the step.
- LJ: 24 threads on the 24 cores take 2.6 times longer than 8 threads; 23 threads do not. 16 threads on the 8 P-cores take 4.7 times longer than 8 threads.
- SPC/E, 16 threads on 8 P + 8 E cores: 319 against 359 for 8 threads in the same series. LJ: no gain from the E-cores.

![Thread scaling, Core Ultra 9 275HX](figures/thread_scaling.png)

**Figure 3.** Thread scaling of rattle cluster-f32, Core Ultra 9 275HX (8 P-cores and 16 E-cores): (a) LJ, 4000 atoms; (b) SPC/E, 1000 molecules.

![Profile of one step](figures/profile.png)

**Figure 4.** Parts of one step of rattle cluster-f32 in percent of the step time (timer build, 1 thread on a P-core, Core Ultra 9 275HX). The row label gives the time per step. Parts below 5 % have no number.

Timer build, 1 thread on a P-core, µs per step:

| Part | LJ | SPC/E | SPC/Fw |
|---|---|---|---|
| Pair kernel, list not changed (with the exclusion tiles) | 111.1 | 650.4 | 745.3 |
| Pair kernel together with the prune of the inner list | 91.3 | 260.0 | 70.8 |
| Build of the outer pair list | 25.5 | 81.7 | 16.7 |
| PME reciprocal part, exclusion correction and bonds | – | 172.8 | 210.1 |
| SETTLE (positions and velocities) | – | 37.4 | – |
| Kick, drift, other | 3.2 | 3.9 | 1.7 |
| **Total, 1 thread** | **231** | **1207** | **1045** |
| Total, 8 threads on the P-cores (same timer runs) | 67 | 272 | 258 |

- Outer list built every 18.3 steps (LJ, SPC/E) and every 71 steps (SPC/Fw). Inner list pruned every 4.6, 5.1 and 18 steps, in the same pass as the forces.
- PME for SPC/E: charge spread 31 µs, FFT and influence function 88 µs, force gather 37 µs.
- 8 threads: the parts on thread 0 only are 30 % (LJ) and 16 % (SPC/E) of the step. Speed-up on 8 cores: 3.5 (LJ) and 4.4 (SPC/E).

## Energy drift

### SPC/E, short runs, all engines

![SPC/E drift, short runs](figures/drift_spce.png)

**Figure 5.** SPC/E, short NVE runs from the same start states: slope of the total energy per atom, 1 standard error.

Slope of the total energy per atom (kJ/mol/ps):

| Engine and setting | Runs × length | Slope per atom | Standard error |
|---|---|---|---|
| rattle cluster-f32 (CPU) | 3 × 199 ps | −1.4e-7 | 7.0e-7 |
| rattle cluster-f64 (CPU) | 1 × 99 ps | −7.6e-7 | 1.5e-6 |
| rattle Vulkan GPU (Arc 140V) | 2 × 99 ps | +5.6e-7 | 7.6e-7 |
| rattle Vulkan GPU (RTX 5090) | 2 × 199 ps | +1.9e-6 | 1.5e-6 |
| OpenMM CPU single | 1 × 99 ps | −3.6e-7 | 1.1e-6 |
| GROMACS mixed, md-vv | 3 × 199 ps | −3.99e-5 | 2.4e-7 |
| LAMMPS double, SHAKE 1e-8, PPPM `ik` | 1 × 99 ps | +4.8e-5 | 2.8e-5 |
| LAMMPS double, SHAKE 1e-8, PPPM `ad` | 1 × 50 ps | −0.6e-8 | 1.3e-6 |
| GROMACS mixed, leap-frog, default buffer | 1 × 199 ps | +1.49e-4 | 4.4e-5 |
| ESPResSo 5.0.2, RATTLE patch, P3M | 3 × 199 ps | +2.44e-5 | 5.2e-6 |

- GROMACS mixed, energy change per step: −2.4e-4 kJ/mol (2 fs) and −2.6e-4 kJ/mol (1 fs).

### SPC/E, long runs

![SPC/E drift, long runs](figures/drift_long_spce.png)

**Figure 6.** SPC/E at 2 fs, long NVE runs: slope of the total energy per atom, 1 standard error. (a) All runs (GROMACS mixed, LAMMPS and OpenMM: the short runs of Figure 5). (b) The same data on a narrower axis; a triangle marks a value outside the axis. "patch": the patches of `35eff7b`; "test": test builds that are not in the repository.

Slope per atom (kJ/mol/ps). Standard error: the larger of the scatter between the runs and the random-walk value.

| Engine and setting | Hardware | Runs × length | Slope per atom | Standard error |
|---|---|---|---|---|
| GROMACS double, md-vv | 12600K | 3 × 2 ns | −0.10e-6 | 0.27e-6 |
| HOOMD-blue GPU (double), rigid bodies | RTX 3060 Ti | 1 × 2 ns + 2 × 1 ns | +6.0e-6 | 1.9e-6 |
| rattle f64 CPU | 275HX | 3 × 2 ns | +0.02e-6 | 0.23e-6 |
| rattle f64 CPU | 12600K | 3 × 1 ns | +0.11e-6 | 0.24e-6 |
| rattle f32 CPU, `57545ce` | 275HX | 3 × 2 ns | +0.51e-6 | 0.18e-6 |
| rattle f32 CPU, `57545ce` | 12600K | 3 × 1 ns | +0.49e-6 | 0.25e-6 |
| rattle f32 CPU + SETTLE time-step patch | 12600K | 3 × 2 ns | −0.65e-6 | 0.11e-6 |
| rattle f32 CPU + time-step patch + box-length patch | 275HX, 12600K | 3 × 2 ns | +0.06e-6 | 0.35e-6 |
| rattle f32 CPU + patches + positions in `f64` (test) | 12600K | 3 × 2 ns | +0.17e-6 | 0.19e-6 |
| rattle GPU, `57545ce` | RTX 5090 | 1 × 10 ns | +3.65e-6 | 0.74e-6 |
| rattle GPU + wrap patch | RTX 5090 | 1 × 10 ns | +1.22e-6 | 0.19e-6 |
| rattle GPU + wrap patch + time-step patch | RTX 5090 | 1 × 10 ns | −0.03e-6 | 0.18e-6 |
| rattle GPU, `57545ce` | RTX 3060 Ti | 1 × 5 ns | +2.05e-6 | 0.45e-6 |
| rattle GPU + wrap patch | RTX 3060 Ti | 1 × 5 ns | +1.02e-6 | 0.28e-6 |
| rattle GPU + wrap patch + time-step patch | RTX 3060 Ti | 1 × 5 ns | +0.26e-6 | 0.21e-6 |

- rattle GPU on the RTX 5090, total energy change in 10 ns: `57545ce` +116 kJ/mol (the rate increases with time); + wrap patch +36 kJ/mol (linear); + wrap and time-step patches: within 4 kJ/mol of the start.
- Random-walk coefficient D of the total energy ((kJ/mol)²/ps, lags of 2, 4 and 8 ps): rattle f32 1.1e-3; GROMACS double 3.4e-3 ± 0.6e-3; HOOMD-blue GPU 0.107 ± 0.008; ESPResSo (short runs) 0.42 ± 0.09.

### SPC/E, drift against the time step

![Drift against the time step](figures/drift_vs_dt.png)

**Figure 7.** SPC/E (3000 atoms): drift of the total energy of the box against the time step. (a) CPU cluster engines. (b) GPU engine with the wrap and time-step patches, and the CPU engine with both patches. 1 standard error; a point without a whisker is one run. The points are moved a little to the side.

Slope of the total energy of the box (kJ/mol per ns):

| Engine and setting | 0.5 fs | 1 fs | 2 fs | 2.5 fs | 3 fs |
|---|---|---|---|---|---|
| rattle f32 CPU, `57545ce` | +7.0 ± 1.6 | +2.9 ± 0.9 | +1.5 ± 0.5 | −4.3 ± 0.9 | −0.6 ± 1.1 |
| rattle f32 CPU + time-step patch | +6.2 ± 1.6 | +0.9 ± 0.8 | −1.9 ± 0.3 | −3.5 (1 run) | – |
| rattle f32 CPU + time-step patch + box-length patch | +4.0 ± 3.1 (1 run of 0.5 ns) | +0.2 ± 1.0 | +0.2 ± 1.0 | −1.6 ± 1.1 | +0.9 ± 1.1 |
| rattle f32 CPU + patches + positions in `f64` (test) | +0.8 ± 0.2 | +0.7 ± 0.3 | +0.5 ± 0.6 | +1.3 ± 1.2 | +0.2 ± 5.1 |
| rattle GPU RTX 5090 + wrap and time-step patches | +9.9 ± 1.7 | +1.1 ± 0.7 | −0.1 ± 0.5 | −1.3 ± 1.2 | +1.2 ± 1.3 |
| rattle GPU RTX 3060 Ti + wrap and time-step patches | +7.6 ± 1.5 | +2.5 ± 0.8 | +0.8 ± 0.6 | −1.5 ± 1.0 | +1.8 ± 1.7 |
| rattle f64 CPU | −0.1 ± 0.3 | – | +0.1 ± 0.7 | – | – |

- SETTLE time step: the position update uses the time step as `f32`, SETTLE (`57545ce`) as `f64`; ratio 1 + 4.75e-8 at 0.5, 1, 2 and 4 fs. Drift from this mismatch at 2 fs: +3.4 kJ/mol per ns (measured with a scaled mismatch; the drift is linear in the mismatch).
- Position rounding, 0.5 fs: `f32` engines +6 to +10 kJ/mol per ns. `f64` engine that rounds its state to `f32` after each part of the step: +9.2 ± 3.0. Positions kept in `f64`, forces from `f32` copies (test): +0.8, and the random walk of the energy 100 times smaller. From 0.5 to 1 fs the heating per ns falls by a factor of 3 to 9.
- 2.5 fs, patched `f32` engines: CPU −1.6, RTX 5090 −1.3, RTX 3060 Ti −1.5; weighted mean −1.5 ± 0.6. Positions in `f64` (test): +1.3 ± 1.2.

![Bisection of the CPU drift at 2 fs](figures/drift_bisection_2fs.png)

**Figure 8.** SPC/E at 2 fs, CPU `f32` engine. (a) rattle cluster-f32 with each patch and test variant; cluster-f64 and the patched GPU engine for comparison. (b) Drift against the box-length mismatch in SETTLE, scaled by the factor k ($L_{64} - L_{32}$ = −2.0e-8 nm; time-step patch applied). Dashed line: weighted linear fit. 1 standard error.

- Box lengths: `f32` wrap $L_{32}$ = 3.10741520 nm; SETTLE and PME (`57545ce`) $L_{64}$ = 3.10741518 nm. Error of the bond vector in SETTLE for a molecule across the box boundary: $L_{64} - L_{32}$ = −2.0e-8 nm. For boxes near 3 nm, $L_{64} - L_{32}$ is up to ±1.2e-7 nm.
- Scaled mismatch: k = 21: −36.6 kJ/mol per ns; k = −19: +34.9 (2 runs of 2 ns each, on the 275HX and the 12600K). Weighted fit: −1.78 ± 0.17 kJ/mol per ns for each unit of k; −0.2 ± 0.4 at k = 0.
- Time-step patch + box-length patch: +0.2 ± 1.0 kJ/mol per ns (3 runs of 2 ns; slopes per atom −0.29e-6, +0.29e-6, +0.19e-6).
- Positions in `f64`, rounded to `f32` after each drift and each SETTLE (test): +0.8 ± 1.2 with the `f64` box period, −1.0 ± 0.5 with the `f32` wrap.

### SPC/Fw

Slope per atom at 0.5 fs (kJ/mol/ps):

| Engine | Hardware | Runs × length | Slope per atom | Standard error |
|---|---|---|---|---|
| rattle f32 CPU | 275HX | 2 × 1 ns | +0.05e-6 | 3.1e-6 |
| rattle f32 CPU | 12600K | 2 × 0.5 ns | −0.74e-6 | 1.9e-6 |
| rattle GPU + wrap patch | RTX 5090 | 2 × 1 ns | +2.6e-6 | 2.6e-6 |
| rattle GPU + wrap patch | RTX 3060 Ti | 2 × 0.5 ns | +3.4e-6 | 1.7e-6 |
| GROMACS mixed | 258V | 2 × 1 ns | +7.4e-6 | 2.0e-6 |
| GROMACS double | 12600K | 2 × 1 ns | +0.03e-6 | 0.67e-6 |
| HOOMD-blue GPU (double) | RTX 3060 Ti | 2 × 0.25 ns | +5.3e-6 | 5.6e-6 |
| ESPResSo | 12600K | 2 × 0.1 ns | +1.1e-6 | 14e-6 |

- Random-walk coefficient D ((kJ/mol)²/ps): rattle f32 0.027 (SPC/E at 2 fs: 0.0011); GROMACS double 0.0068 ± 0.0017; HOOMD-blue GPU 0.12 ± 0.03; ESPResSo 0.29 ± 0.07.
- GROMACS mixed: +20 and +24 kJ/mol in its two runs of 1 ns.

### Lennard-Jones

![LJ random walk](figures/drift_lj_random_walk.png)

**Figure 9.** LJ, 4000 atoms, ρ\* = 0.7, T\* = 2.0, step 0.005 τ: random-walk coefficient D of the total energy (Var[E(t)] = D t), 1 standard error. Top: LJ/cut, 2.5 σ, potential shift. Bottom: LJ/spline (LAMMPS `lj/cubic`).

D in ε²/τ, slope per atom in ε/τ:

| Potential | Engine | Runs × length | D | Standard error | Slope per atom | Standard error |
|---|---|---|---|---|---|---|
| LJ/cut | rattle cluster-f64 | 6 × 998 τ | 4.58e-3 | 0.28e-3 | +0.9e-7 | 1.1e-7 |
| LJ/cut | rattle cluster-f32 | 7 × 998 τ | 4.44e-3 | 0.53e-3 | +4.4e-7 | 2.3e-7 |
| LJ/cut | rattle Vulkan GPU (Arc 140V) | 2 × 998 τ | 4.69e-3 | 1.2e-3 | +1.6e-7 | 4.2e-7 |
| LJ/cut | rattle Vulkan GPU (RTX 5090) | 2 × 995 τ | 6.5e-3 | 2.2e-3 | +7.4e-7 | 5.0e-7 |
| LJ/cut | GROMACS mixed | 2 × 998 τ | 3.37e-3 | 0.83e-3 | −2.6e-7 | 3.6e-7 |
| LJ/cut | GROMACS double, `nstlist` 10, `rlist` 2.8 | 2 × 1998 τ | 4.41e-3 | 1.1e-3 | −7.3e-7 | 2.9e-7 |
| LJ/cut | GROMACS double, `nstlist` 1, `rlist` 2.8 | 2 × 1998 τ | 4.19e-3 | 1.0e-3 | −2.8e-7 | 2.8e-7 |
| LJ/cut | LAMMPS double | 5 × 998 τ | 4.83e-3 | 0.21e-3 | +6.1e-7 | 4.7e-7 |
| LJ/cut | OpenMM CPU single | 1 × 498 τ | 6.4e-3 | 2.2e-3 | +1.6e-6 | 1.0e-6 |
| LJ/cut | HOOMD-blue GPU (double) | 2 × 1998 τ | 3.32e-3 | 0.82e-3 | +1.1e-7 | 2.5e-7 |
| LJ/cut | ESPResSo | 2 × 1998 τ | 3.79e-3 | 0.94e-3 | −0.1e-7 | 2.7e-7 |
| LJ/spline | LAMMPS double (`lj/cubic`) | 5 × 998 τ | 0.667e-3 | 0.068e-3 | +1.2e-7 | 0.8e-7 |
| LJ/spline | OpenMM CPU single | 1 × 500 τ | – | – | −1.1e-7 | 0.4e-7 |

Long runs, rattle, LJ/cut:

| Engine | Hardware | Runs × length | D | Slope per atom | Standard error |
|---|---|---|---|---|---|
| rattle f64 CPU | 275HX | 2 × 10000 τ | 4.7e-3 | +3.98e-7 | 1.8e-7 |
| rattle f32 CPU | 275HX | 2 × 10000 τ | 5.9e-3 | +3.92e-7 | 1.5e-7 |
| rattle f64 CPU | 12600K | 2 × 5000 τ | 4.2e-3 | +0.64e-7 | 1.8e-7 |
| rattle f32 CPU | 12600K | 2 × 5000 τ | 4.0e-3 | +0.59e-7 | 1.8e-7 |
| rattle GPU + wrap patch | RTX 5090 | 4 × 10000 τ | 3.8e-3 | +0.60e-7 | 0.89e-7 |
| rattle GPU + wrap patch | RTX 3060 Ti | 4 × 5000 τ | 4.0e-3 | +2.58e-7 | 1.2e-7 |

- Heating rate of a random walk D of the energy, D/(2kT) per atom: 2.5e-7 to 3.7e-7 ε/τ for D = 4e-3 to 6e-3.

## Two-stage integrator in rattle cluster-f32

![Two-stage integrator in the f32 engine](figures/two_stage_f32.png)

**Figure 10.** rattle cluster-f32, `--integrator two-stage` (λ = 0.1932) against velocity Verlet: total energy minus its start value. (a, b) Block means of all runs. (c, d) All outputs of the first part of one run (the same start state for each integrator).

Settings: `--integrator two-stage --lambda 0.1932` (the default λ), SETTLE after each drift and after the last kick. Core Ultra 7 258V, 2 threads on 2 P-cores for each run; the two-stage 6 fs runs: Core i5-12600K, same binary. Velocity Verlet runs: the same binary with `--integrator vv`. Build: `35eff7b` and the commit that adds `--integrator`.

Total energy of the box. Bounded fluctuation: standard deviation in blocks of 1 ps. D: least-squares fit of c + D τ to the mean square of E(t + τ) − E(t), τ = 10 to 160 ps. Slope: mean of the least-squares slopes of the runs, 1 standard error (the larger of the scatter of the runs and the random-walk value √(6D/(5T)), T the total length).

| System | Integrator | Step | Force calculations per ps | Runs, total | Bounded fluctuation (kJ/mol) | D (10⁻³ (kJ/mol)²/ps) | Slope (kJ/mol per ns) |
|---|---|---|---|---|---|---|---|
| SPC/E | velocity Verlet | 2 fs | 500 | 3, 6 ns | 1.138 | 0.759 | +0.03 ± 0.39 |
| SPC/E | two-stage, λ = 0.1932 | 4 fs | 500 | 3, 6 ns | 0.391 | 1.11 | −0.56 ± 0.77 |
| SPC/E | two-stage, λ = 0.1932 | 6 fs | 333 | 2, 4 ns | 0.885 | 146 | +17.7 ± 6.6 |
| SPC/Fw | velocity Verlet | 0.5 fs | 2000 | 2, 2 ns | 1.511 | 27.0 | +8.5 ± 4.0 |
| SPC/Fw | two-stage, λ = 0.1932 | 1 fs | 2000 | 2, 2 ns | 0.137 | 27.1 | +6.3 ± 4.0 |

Two-stage minus velocity Verlet, same start state (means over each run, 1 standard error):

| System | State | Two-stage step | ΔPE per molecule (kJ/mol) | ΔT (K) | ΔP (bar) |
|---|---|---|---|---|---|
| SPC/E | s0 | 4 fs | −0.0279 ± 0.0026 | +1.02 ± 0.10 | +1 ± 10 |
| SPC/E | s0 | 6 fs | +0.0002 ± 0.0029 | +1.10 ± 0.11 | −29 ± 10 |
| SPC/E | s1 | 4 fs | −0.0200 ± 0.0028 | +0.81 ± 0.11 | −8.4 ± 8.5 |
| SPC/E | s1 | 6 fs | −0.0043 ± 0.0028 | +0.78 ± 0.11 | −28.0 ± 9.0 |
| SPC/E | s2 | 4 fs | −0.0200 ± 0.0027 | +0.77 ± 0.11 | −11.0 ± 9.0 |
| SPC/Fw | e1 | 1 fs | −0.0414 ± 0.0048 | +1.07 ± 0.12 | +32.8 ± 9.5 |
| SPC/Fw | e2 | 1 fs | −0.0465 ± 0.0052 | +1.25 ± 0.14 | +38 ± 10 |

Cost, Core Ultra 7 258V: time of the MD loop per simulated ns (runs of 18 to 20 ps for SPC/E and 5 ps for SPC/Fw, mean of 3, the integrators alternate):

| System | Integrator, step | Threads | Wall time per ns (s) | ns/day | Speed against velocity Verlet |
|---|---|---|---|---|---|
| SPC/E | velocity Verlet, 2 fs | 1 | 748 | 115.5 | 1.00 |
| SPC/E | velocity Verlet, 2 fs | 2 | 410 | 210.8 | 1.00 |
| SPC/E | velocity Verlet, 2 fs | 4 | 301 | 287.0 | 1.00 |
| SPC/E | two-stage, 4 fs | 1 | 731 | 118.2 | 1.02 |
| SPC/E | two-stage, 4 fs | 2 | 410 | 210.7 | 1.00 |
| SPC/E | two-stage, 4 fs | 4 | 298 | 290.0 | 1.01 |
| SPC/E | two-stage, 6 fs | 1 | 528 | 163.5 | 1.42 |
| SPC/E | two-stage, 6 fs | 2 | 296 | 292.0 | 1.39 |
| SPC/E | two-stage, 6 fs | 4 | 209 | 412.6 | 1.44 |
| SPC/Fw | velocity Verlet, 0.5 fs | 1 | 2542 | 34.0 | 1.00 |
| SPC/Fw | velocity Verlet, 0.5 fs | 2 | 1416 | 61.0 | 1.00 |
| SPC/Fw | velocity Verlet, 0.5 fs | 4 | 988 | 87.4 | 1.00 |
| SPC/Fw | two-stage, 1 fs | 1 | 2544 | 34.0 | 1.00 |
| SPC/Fw | two-stage, 1 fs | 2 | 1421 | 60.8 | 1.00 |
| SPC/Fw | two-stage, 1 fs | 4 | 1017 | 85.0 | 0.97 |

## LJ/cut and LJ/spline

![LJ/cut and LJ/spline](figures/lj_cut_vs_spline.png)

**Figure 11.** LJ/cut with potential shift (2.5 σ) and LJ/spline (Hafskjold et al. 2019, LAMMPS `lj/cubic`, 1.737 σ). (a) Pair potential. (b) Pair force. (c) Pair force near 2.5 σ. (d) g(r) of LJ/spline minus g(r) of LJ/cut, LAMMPS double, NVE, 1000 frames, same start state.

LJ/spline:

```math
u(r) = \begin{cases} u_\mathrm{LJ}(r), & r < r_s = (26/7)^{1/6}\,\sigma \\ a\,(r - r_c)^2 + b\,(r - r_c)^3, & r_s \le r < r_c = \tfrac{67}{48}\,r_s \\ 0, & r \ge r_c \end{cases}
\qquad a = -\frac{24192}{3211}\,\frac{\varepsilon}{r_s^2}, \quad b = -\frac{387072}{61009}\,\frac{\varepsilon}{r_s^3}
```

| Quantity | LJ/cut | LJ/spline |
|---|---|---|
| Cut-off $r_c$ | 2.5 σ | 1.7371 σ ($r_s$ = 1.2445 σ) |
| Energy shift | +0.016317 ε | – |
| Continuous at $r_c$ | u | u, F |
| Jump at $r_c$ | F: 0.039 ε/σ; slope of F: 0.108 ε/σ² | slope of F: 9.73 ε/σ² |
| At $r_s$ | – | u, F and the slope of F continuous (inflection point of LJ) |
| Neighbours within $r_c$ ($\rho^{\ast}$ = 0.7) | 45.8 | 15.4 |
| $g(r_c)$; ratio of the crossings of $r_c$ per unit time, $r_c^2\,g(r_c)$ | 0.960; 2.42 | 0.823; 1 |
| D of the total energy, LAMMPS double, 5 × 998 τ (ε²/τ) | 4.83e-3 ± 0.21e-3 | 0.667e-3 ± 0.068e-3 |
| Slope per atom, LAMMPS double (ε/τ) | +6.1e-7 ± 4.7e-7 | +1.2e-7 ± 0.8e-7 |
| ⟨T\*⟩, NVE from state s1, LAMMPS double | 2.00077 ± 0.00035 | 1.98973 ± 0.00025 |
| ⟨PE⟩/N (ε) | −3.55538 ± 0.00052 | −2.87333 ± 0.00037 |
| g(r), first peak: position (σ), height | 1.0706, 2.081 | 1.0732, 2.070 |
| LAMMPS double, µs per step: 1 thread, Core Ultra 7 258V, 5000 steps from state s1, best of 3 | 1751 | 998 |

- LJ/spline against Hafskjold et al. 2019 (Table 4, T\* = 2, n\* = 0.7), LAMMPS `lj/cubic`, NVT, 2 seeds × 300000 steps: P\* 4.0276 ± 0.0009 (paper: 4.028 ± 0.003); U/NkT −1.43459 ± 0.00011 (paper: −1.4345 ± 0.0004).
- LJ/spline, OpenMM CPU single against LAMMPS double, same start state: g(r) χ²/bin 1.37 (p = 0.27); T\* 1.9902 and 1.9897; PE/N −2.8740 and −2.8733.

## Correctness

![LJ forces](figures/forces_lj.png)

**Figure 12.** LJ forces on the same 4000-atom configuration: relative rms difference to LAMMPS double. Dashed lines: unit round-off of `f64` (2⁻⁵³) and `f32` (2⁻²⁴).

Forces at step 0, relative rms difference:

| System | Engine | Reference | Difference |
|---|---|---|---|
| LJ/cut | rattle cluster-f64 | LAMMPS double | 2.0e-15 |
| LJ/cut | rattle scalar f64 | LAMMPS double | 2.9e-15 |
| LJ/cut | OpenMM Reference (double) | LAMMPS double | 3.3e-15 |
| LJ/cut | ESPResSo | LAMMPS double | 3.4e-15 |
| LJ/cut | HOOMD-blue GPU (double) | LAMMPS double | 9.1e-15 |
| LJ/cut | GROMACS double | LAMMPS double | 8.2e-11 (5.0e-12 against an `f64` sum at the positions of the `.g96` file) |
| LJ/cut | GROMACS mixed | LAMMPS double | 7.2e-6 (1.2e-6 at its `f32` positions) |
| LJ/cut | rattle cluster-f32 | LAMMPS double | 7.4e-6 (1.9e-6 at its `f32` positions) |
| LJ/cut | OpenMM CPU single | LAMMPS double | 7.4e-6 (1.8e-6 at its `f32` positions) |
| LJ/cut | rattle Vulkan GPU (RTX 5090, RTX 3060 Ti) | rattle cluster-f64 | 1.1e-5 |
| SPC/E | rattle Vulkan GPU (RTX 5090, RTX 3060 Ti) | rattle cluster-f64 | 3.5e-6 |
| SPC/Fw | rattle Vulkan GPU (RTX 5090) | rattle cluster-f64 | 4.6e-5 |
| SPC/E | GROMACS double, default kernel (Ewald table) | rattle cluster-f64 | 7.4e-7 |
| SPC/E | GROMACS double, analytical Ewald kernel | rattle cluster-f64 | 1.7e-10 |
| SPC/Fw | GROMACS double, default kernel | rattle cluster-f64 | 5.4e-7 |
| SPC/Fw | GROMACS double, analytical Ewald kernel | rattle cluster-f64 | 1.7e-9 |
| SPC/E | rattle cluster-f64 (smooth PME) | Ewald sum (LAMMPS `ewald` 1e-12) | 3.0e-4 |
| SPC/E | ESPResSo P3M | Ewald sum | 2.7e-4 |
| SPC/E | HOOMD-blue PPPM: force and torque on each rigid molecule | Ewald sum | 8.2e-4 and 6.1e-4 (rattle cluster-f64: 7.8e-4 and 7.1e-4) |
| SPC/Fw | rattle cluster-f64 (smooth PME) | Ewald sum | 2.5e-4 |
| SPC/Fw | ESPResSo P3M | Ewald sum | 2.2e-4 |
| SPC/Fw | HOOMD-blue PPPM | Ewald sum | 2.0e-4 |

- GROMACS default kernel: real-space Ewald term from a table (interval 8.85e-4 nm); analytical kernel: `GMX_NBNXN_EWALD_ANALYTICAL=1`.
- rattle cluster-f32 pair list: 5.9e9 pair evaluations against a brute-force list: 0 missed, 0 double.

Structure and mean values, NVE from the same start state:

| Quantity | Range over the engines | Engines |
|---|---|---|
| LJ g(r), first peak | position 1.0704 to 1.0713 σ, height 2.080 to 2.081 (standard error 0.002) | rattle f32, rattle f64, GROMACS mixed, LAMMPS, OpenMM CPU |
| SPC/E g(r), first O–O peak | position 0.27625 to 0.27629 nm, height 3.020 to 3.024 (standard error 0.003) | same |
| LJ ⟨T\*⟩ | 2.0008 to 2.0025 (standard error 0.0004) | same; HOOMD-blue 2.0020, ESPResSo 2.0018 (standard error 0.0002) |
| LJ ⟨PE⟩/N (ε) | −3.5554 to −3.5578 (standard error 0.0006) | same; HOOMD-blue −3.5571, ESPResSo −3.5566 (standard error 0.0003) |
| SPC/E ⟨T⟩ | 298.2 to 299.1 K (standard error 0.25) | rattle f32, rattle f64, GROMACS mixed, LAMMPS, OpenMM CPU |
| SPC/E ⟨PE⟩ per molecule | −46.16 to −46.19 kJ/mol (standard error 0.006) | same |

LJ: 1000 frames (500 τ) for rattle, GROMACS, LAMMPS and OpenMM; HOOMD-blue and ESPResSo: the 2000 τ drift runs from the same state.

SPC/Fw, start state e1, 100 ps each, differences to LAMMPS double (⟨T⟩ = 298.55 ± 0.12 K):

| Engine | ΔT (K) | ΔPE per molecule (kJ/mol) | g(r) against LAMMPS: χ²/bin (p) |
|---|---|---|---|
| rattle cluster-f32 | +0.49 ± 0.22 | −0.019 ± 0.008 | 1.22 (0.62) |
| rattle cluster-f64 | +0.49 ± 0.24 | −0.021 ± 0.009 | 1.52 (0.15) |
| OpenMM CPU single | +0.57 ± 0.25 | −0.023 ± 0.009 | 1.63 (0.012) |
| GROMACS mixed | +1.21 ± 0.25 | −0.050 ± 0.009 | 2.44 (0.002) |

## Memory

![Peak memory, Core Ultra 7 258V](figures/memory.png)

**Figure 13.** Peak resident memory of the process, Core Ultra 7 258V, 1 thread unless stated, no GPU memory: (a) LJ, 4000 atoms; (b) SPC/E, 1000 molecules.

Peak resident memory of the process (MB), Core Ultra 7 258V, 1 thread, short runs. rattle cluster engines: set-up without scalar forces (`57545ce`: LJ 12.4, SPC/E 25.0, SPC/Fw 24.9; 8 threads: 12.4, 28.5, 28.2):

| Engine | LJ | SPC/E | SPC/Fw |
|---|---|---|---|
| rattle cluster-f32 | 11.8 | 11.9 | 11.8 |
| rattle cluster-f64 | 11.8 | 11.9 | 11.9 |
| rattle cluster-f32, 8 threads | 11.8 | 13.7 | 13.1 |
| rattle Vulkan GPU (host) | 18.4 | 38.2 | 38.3 |
| LAMMPS | 32.3 | 48.1 | 46.9 |
| GROMACS mixed | 113.1 | 116.2 | 117.0 |
| OpenMM CPU (Python process) | 143.4 | 144.6 | – |

A Python process that only imports OpenMM: 137 MB.

Peak resident memory (MB), Core i5-12600K, 1 thread, short runs; GPU: increase of the used GPU memory (`nvidia-smi`) during the run. rattle: set-up of `35eff7b` (with scalar forces):

| Engine | LJ | SPC/E | SPC/Fw |
|---|---|---|---|
| rattle cluster-f32 | 11.9 | 25.2 | 25.2 |
| rattle cluster-f64 | 11.9 | 25.2 | 25.1 |
| rattle Vulkan GPU | 129.8 + 16 GPU | 150.8 + 30 GPU | 150.9 + 30 GPU |
| GROMACS double | 18.6 | 23.4 | 23.6 |
| HOOMD-blue GPU | 658.0 + 339 GPU | 701.3 + 363 GPU | 694.7 + 357 GPU |
| HOOMD-blue CPU | 494.5 | 510.0 | 505.6 |
| ESPResSo | 114.0 | 130.8 | 131.2 |

![Memory against system size](figures/memory_scaling.png)

**Figure 14.** Peak resident memory against system size (1×, 2× and 3× the box in each direction), Core Ultra 7 258V, 1 thread: (a) LJ, (b) SPC/E. Solid line: rattle cluster-f32 with the set-up without scalar forces. Dashed line: rattle `57545ce`. rattle cluster-f64: see the table.

Peak MB, Core Ultra 7 258V, 1 thread:

| Engine | LJ 4000 | LJ 32000 | LJ 108000 | SPC/E 3000 | SPC/E 24000 | SPC/E 81000 |
|---|---|---|---|---|---|---|
| rattle cluster-f32 | 11.8 | 14.7 | 43.7 | 11.8 | 30.4 | 96.3 |
| rattle cluster-f64 | 11.9 | 20.2 | 60.8 | 11.8 | 48.8 | 142.6 |
| rattle cluster-f32, `57545ce` | 12.4 | 41.1 | 131.1 | 24.8 | 178.5 | 596.0 |
| rattle cluster-f64, `57545ce` | 12.4 | 45.2 | 150.9 | 24.8 | 178.7 | 595.9 |
| GROMACS mixed | 109.9 | 113.2 | 134.2 | 113.7 | 125.7 | 165.8 |
| LAMMPS | 32.5 | 45.7 | 82.9 | 48.0 | 136.4 | 336.9 |
| OpenMM CPU | 139.2 | 158.6 | 226.3 | 142.6 | 185.6 | 324.6 |

- Memory for each added atom (kB): LJ: rattle 0.31 (`57545ce`: 1.14), GROMACS 0.23, LAMMPS 0.48, OpenMM 0.84. SPC/E: rattle 1.11 (`57545ce`: 7.3), GROMACS 0.67, LAMMPS 3.7, OpenMM 2.3.
- rattle keeps the pair list of the scalar `System` of the set-up (`Vec<usize>`, fixed row length) for the full run; the cluster engines do not use it. Patch 4 (`35eff7b`), resident memory during the run: SPC/E 81000 atoms `f32` 491 → 140 MB, `f64` 542 → 186 MB; LJ 108000 atoms `f32` 130 → 57 MB, `f64` 148 → 76 MB; results bit-identical. Peak for water with the patch: 595 MB (one force calculation of the set-up with the scalar engine).
- Set-up without scalar forces (`md_sim` with a cluster engine, no `--equil`, no `--dump-state`): the scalar `System` does not calculate forces and does not assemble its pair list. Same binary and start state, peak MB, old set-up → new set-up: SPC/E 81000 atoms `f32` 596.5 → 95.6, `f64` 596.6 → 141.9; LJ 108000 atoms `f32` 120.6 → 43.6, `f64` 140.7 → 60.5. Energy output identical.

## Defects and patches (rattle-md)

| # | Defect | Effect | Evidence | Patch in `35eff7b` |
|---|---|---|---|---|
| 1 | GPU engine: the master copy of the positions is not put back into the box | Coordinates grow when atoms leave the box; the `f32` rounding grows with the coordinate | SPC/E 10 ns, RTX 5090: +116 kJ/mol, with the patch +36 kJ/mol (linear). LJ state moved by 64 box lengths: energy +20 % in 1000 τ; with the patch the same as the original state | wrap patch |
| 2 | CPU and GPU: SETTLE uses the time step as `f64`, the position update as `f32` | +3.4 kJ/mol per ns at 2 fs for the box (sign and size change with the time step) | GPU with patches 1 and 2: −0.03e-6 ± 0.18e-6 per atom in 10 ns | time-step patch |
| 3 | CPU cluster engines: wrong forces for a start state with atoms well outside the box | Atoms one box length outside: LJ goes to NaN, SPC/E heats to 400 K, no error message (scalar engine correct) | With the patch the results are correct; states in the box: bit-identical | wrap on load |
| 4 | The scalar pair list of the set-up stays in memory; the set-up calculates forces with the scalar engine | 7.3 kB for each water atom; 491 MB for 81000 atoms, peak 596 MB | With the patch 140 MB during the run; with the set-up without scalar forces, peak 96 MB; bit-identical results | release of the scalar pair list; set-up without scalar forces: a later commit (`System::from_state_without_forces`) |
| 5 | `md_gpu` takes the charges from the state file, `md_sim` from the water model | A state file with other charges gives a different system on the GPU, no warning | First SPC/Fw start states | – |
| 6 | Cluster engines: the summary line prints the values of the last sample with the labels of averages (`<KE*>`, `<T*>`) | The "mean" values in the log are wrong | Energy log of the same run | – |
| 7 | Runs with 2 or more threads are not bitwise reproducible | Two runs with the same input give different trajectories | Repeated runs | – |
| 8 | CPU `f32` engine: the wrap uses the `f32` box length, SETTLE and PME the `f64` box length | −1.8 kJ/mol per ns at 2 fs for this box; up to 6 times larger, either sign, for other boxes | Mismatch × 21: −36.6 kJ/mol per ns; × −19: +34.9; with patches 2 and 8: +0.2 ± 1.0 | box-length patch |

Total momentum, water systems: $\lvert P_\mathrm{cm} \rvert$ grows from 3e-6 to about 50 amu nm/ps in 2 ns (also `f64`); kinetic energy of this motion below 0.1 kJ/mol. GROMACS default: `comm-mode = Linear`.

## Integrators (`f64` test-bed)

![Integrators for water](figures/integrators_water.png)

**Figure 15.** Integrators for water at equal cost (`f64` test-bed with the force code, pair lists and SETTLE of rattle; 1000 molecules, PME). (a, b) Fluctuation of the total energy. (c, d) Bias of the potential energy against velocity Verlet at 0.5 fs (SPC/E) or 0.25 fs (SPC/Fw), 1 standard error. Labels: time step.

Equal cost: the same number of force evaluations per unit of time.

- LJ/cut and LJ/spline: velocity Verlet has the smallest random walk of the energy of all splitting schemes with the same number of force evaluations. A model without free parameters gives the measured D of 12 schemes within a factor of 0.73 to 1.53. Fourth-order schemes are stable to 0.25 times the velocity Verlet step per force evaluation.
- LJ, bias of the averages: two-stage scheme, λ = 0.2189, dt = 0.01: no measurable bias of U, P and T, random walk about 2 times larger. Velocity Verlet at the same cost (dt = 0.005): U/N +0.0014, P +0.0036, T −0.0010.
- SPC/E, two-stage minimum-error scheme (λ = 0.1932) at 4 fs against velocity Verlet at 2 fs: energy fluctuation 0.34 and 1.11 kJ/mol; bias of U +0.005 ± 0.007 and +0.033 ± 0.007 kJ/mol per molecule; $T_\mathrm{rot} - T$ −0.1 ± 0.3 and −1.1 ± 0.3 K.
- SPC/Fw, the same scheme at 1 fs against velocity Verlet at 0.5 fs: fluctuation 0.11 and 1.72 kJ/mol; bias of U −0.003 and +0.023 kJ/mol per molecule. At 2 fs: fluctuation 1.2 kJ/mol, random walk 16 times larger, energy rise +0.06 kJ/mol/ps.
- Multiple time steps, PME in an outer loop (rigid water, 4 fs outer, 2 fs inner): half the PME work, errors near velocity Verlet at 2 fs. SPC/Fw: pressure bias +900 to +4600 bar.
- Arrays: no splitting scheme needs more arrays than velocity Verlet; r-RESPA and the force-gradient schemes need 1 or 2 more arrays per atom.

## Neighbour lists

- rattle: two-stage cluster pair list. Outer list with a large buffer (built every 18 steps for LJ and SPC/E); inner list pruned by the force kernel every 4.6 to 5.1 steps.
- Pair slots computed for each pair inside the cut-off: 4.95 (LJ), 2.97 (SPC/E).
- Upper limits of the gain from the profile and the slot counts: a third list stage 8 % (LJ); a list without empty or out-of-range slots 35 % (LJ) and 23 % (water).
