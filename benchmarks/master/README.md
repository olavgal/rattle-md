# Master benchmark comparison

Status: 2026-12-21, rattle-md commit `57545ce`. The numbers on this page come from the source code of this commit, unless a row names a patch. The commit after `57545ce` adds the five engine patches of this page and the `antt` stage to the source code. With them, `scripts/run_ci_local.py` passes. On this page, "repository" (or "repo") means commit `57545ce`, before the patches. The last section lists the work that is not complete.

All numbers are in [`data.json`](data.json). To make the figures again: `python3 make_figures.py` (needs matplotlib). The figures are in [`figures/`](figures/) as PNG (300 dpi) and PDF (vector, fonts embedded). The figures have no titles; the caption under each figure gives the details.

## Results in short

1. **Correctness.** rattle-md gives the same physics as GROMACS, LAMMPS and OpenMM. In double precision the LJ forces agree with LAMMPS to 2e-15 (rounding). All single-precision engines (rattle, GROMACS, OpenMM) agree with LAMMPS to 7e-6, and most of this difference comes from the rounding of the positions to `f32`. For LJ and SPC/E the g(r), the temperature and the potential energy of all engines agree within the statistical error. For SPC/Fw (runs of 100 ps), rattle (`f32` and `f64`) and OpenMM agree with each other within 0.1 K, LAMMPS is 0.5 K lower and GROMACS is 0.7 K higher.
2. **Speed.** On laptop 1, rattle cluster-f32 is the fastest CPU engine for LJ (249 µs per step on 1 thread, GROMACS 305 µs). For water it has the same speed as GROMACS on 1 thread (1282 and 1249 µs) and is faster on 4 threads (490 and 535 µs). It is 4 to 12 times faster than LAMMPS and the OpenMM CPU platform. The pair kernels and the pair list use 80 to 99 % of the step time.
3. **Energy drift.**
   - rattle `f64` has no measurable drift for SPC/E: +0.02e-6 ± 0.23e-6 kJ/mol/ps per atom in 3 runs of 2 ns.
   - rattle `f32` at 2 fs: +0.5e-6 per atom (+1.5 kJ/mol per ns for the box of 3000 atoms). This is 80 times smaller than GROMACS mixed precision (−40e-6, from its single-precision constraint solver) and 100 times smaller than LAMMPS with the default PPPM `ik` (+48e-6). GROMACS in double precision has no measurable drift (−0.10e-6 ± 0.08e-6 in 3 runs of 2 ns).
   - This small value is the sum of two defects of the CPU `f32` engine with opposite signs. SETTLE uses a time step (+3.4 kJ/mol per ns) and a box length (−1.8 kJ/mol per ns) that are different from those of the rest of the step. With the two patches the drift is +0.06e-6 ± 0.35e-6 per atom (3 runs of 2 ns), the same as the `f64` engine.
   - The GPU engine had a real drift that grows with time (+3.7e-6 per atom in 10 ns). Two defects cause it. With the wrap and time-step patches the drift is −0.03e-6 ± 0.18e-6 per atom (RTX 5090, 10 ns).
   - At small time steps (0.5 fs) the `f32` engines of rattle heat with +6 to +10 kJ/mol per ns. The cause is the rounding of the positions to `f32` in each step. A test that keeps the positions in `f64` removes 90 % of this heating and 99 % of the energy random walk.
   - LJ: the energy makes a random walk that comes from the jump of the force at the cut-off. The walk is the same in all engines and in `f32` and `f64`. LJ/spline makes it 7 times smaller.
4. **Memory.** At the benchmark size rattle uses the least memory of all engines (12 MB for LJ, 25 MB for SPC/E). For large water boxes it uses the most (596 MB for 81000 atoms), because the set-up keeps a scalar pair list that the run does not use. A patch releases it (491 to 140 MB during the run).
5. **Integrators.** For LJ, velocity Verlet stays the best scheme. For water, a two-stage scheme at two times the step gives 2.5 to 15 times smaller energy fluctuation at the same cost.
6. **Neighbour lists.** The cluster kernel computes 3 to 5 pair slots for each pair inside the cut-off. A third list stage can give at most 8 % (LJ). A more compact list can give at most 35 % (LJ) and 23 % (water).
7. **Defects.** This work found 8 defects. 5 of them have a tested patch (section "Defects and patches").

## Benchmarks and settings

| Benchmark | System | Settings (the same in all engines) |
|---|---|---|
| LJ/cut | 4000 atoms, ρ\* = 0.7, T\* ≈ 2.0 | cut-off 2.5 σ with potential shift, step 0.005 τ, NVE |
| LJ/spline | 4000 atoms, ρ\* = 0.7, T\* ≈ 2.0 | Hafskjold spline (LAMMPS `lj/cubic`), step 0.005 τ, NVE |
| SPC/E | 1000 rigid molecules, 300 K, 0.997 g/cm³ | cut-off 0.9 nm with potential shift, PME 32³, order 4, α = 3.4705 nm⁻¹, step 2 fs, NVE |
| SPC/Fw | 1000 flexible molecules, 300 K | same as SPC/E, step 0.5 fs, NVE |

For energy drift, all engines start from the same state file and use exact pair lists (no missed pairs), unless the row says a different thing.

## Machines and engines

| Name | CPU | GPU | Engines there |
|---|---|---|---|
| Laptop 1 | Core Ultra 7 258V, 4 P + 4 E cores | Intel Arc 140V | rattle, GROMACS 2026.3 (mixed), LAMMPS 2025 (double), OpenMM 8.6.1 |
| Laptop 2 | Core Ultra 9 275HX, 8 P + 16 E cores | RTX 5090 Laptop, 24 GB | rattle only |
| Desktop | Core i5-12600K, 6 P + 4 E cores | RTX 3060 Ti, 8 GB | rattle, GROMACS 2026.3 (double), HOOMD-blue 7.2.2 (CUDA), ESPResSo 5.0.2 |

GROMACS double precision, HOOMD-blue and ESPResSo run on the desktop. Their results are in the section "GROMACS double, HOOMD-blue and ESPResSo (desktop)". The runs continue.

## What has numbers

| Benchmark | rattle f32 | rattle f64 | rattle GPU | GROMACS mixed | LAMMPS double | OpenMM single | OpenMM double |
|---|---|---|---|---|---|---|---|
| LJ/cut | done, long runs | done, long runs | done, long runs, 2 GPUs | done | done | done | forces done; the run (100 τ) is too short for a drift |
| LJ/spline | not in rattle | only in the integrator test-bed | not in rattle | not possible (no tables with the Verlet scheme) | done | done | no |
| SPC/E | done, long runs | done, long runs | done, long runs, 2 GPUs | done | done (`ik` and `ad`) | done | the run (20 ps) is too short for a drift |
| SPC/Fw | done | done | done | done | done | done | no |

## Speed

Time for one MD step in microseconds. Lower is better.

![Speed of the engines on laptop 1](figures/speed_engines_laptop.png)

**Figure 1.** Time for one MD step on laptop 1, lower is better: (a) LJ, 4000 atoms; (b) SPC/E, 1000 molecules, 2 fs; (c) SPC/Fw, 1000 molecules, 0.5 fs. For the CPU engines the bar shows the best of 1, 4 and 8 threads (the table gives all values). The numbers come from the repository README.

Laptop 1, from the repository README (not measured again for this page), 1 thread / 4 P-cores / 8 cores:

| Benchmark | rattle cluster-f32 | rattle Vulkan GPU | GROMACS | LAMMPS | OpenMM CPU |
|---|---|---|---|---|---|
| LJ | 249 / 101 / 109 | 59 | 305 / 139 / 274 | 1316 / 503 / 546 | 1414 / 688 / 740 |
| SPC/E | 1282 / 490 / 494 | 274 | 1249 / 535 / 793 | 7990 / 4969 / 5123 | 5568 / 2390 / 2033 |
| SPC/Fw | 1175 / 411 / 373 | 259 | 1262 / 533 / 744 | 6543 / 4673 / 4554 | 5252 / 2252 / 1799 |

The OpenMM Reference platform (double precision) takes 41 ms (LJ) and 115 ms (SPC/E) for each step on laptop 1. This is 20 to 30 times slower than the OpenMM CPU platform on 1 thread.

![rattle speed on laptop 2 and the desktop](figures/speed_rattle_machines.png)

**Figure 2.** Time for one MD step of rattle on laptop 2 and on the desktop (best of 3 runs, commit `57545ce`), lower is better: (a) LJ, (b) SPC/E, (c) SPC/Fw. "8 P-cores" and "6 P-cores": one thread on each P-core.

rattle on the two other machines (measured for this page, best of 3):

| Benchmark | Machine | 1 thread | 4 threads | all P-cores | Vulkan GPU | ns/day on GPU |
|---|---|---|---|---|---|---|
| LJ | laptop 2 | 226 | 110 | 88 (8) | 22 | – |
| LJ | desktop | 261 | 91 | 74 (6) | 23 | – |
| SPC/E | laptop 2 | 1196 | 497 | 360 (8) | 166 | 1042 |
| SPC/E | desktop | 1352 | 427 | 335 (6) | 180 | 959 |
| SPC/Fw | laptop 2 | 1165 | 411 | 284 (8) | 147 | 294 |
| SPC/Fw | desktop | 1212 | 355 | 264 (6) | 161 | 269 |

Other rattle numbers on laptop 2: `cluster-f64` at 1 and 8 threads: LJ 419 and 228, SPC/E 3437 and 2129, SPC/Fw 3145 and 1865. GPU with larger systems (4096 and 8000 SPC/E molecules): RTX 5090 286 and 352, RTX 3060 Ti 364 and 537.

![Thread scaling on laptop 2](figures/thread_scaling.png)

**Figure 3.** Thread scaling of rattle cluster-f32 on laptop 2 (8 P-cores and 16 E-cores): (a) LJ, 4000 atoms; (b) SPC/E, 1000 molecules.

Findings for speed:

- The time per step follows `t(n) = s + p/n` with a part `s` that does not get faster with threads: 65 µs for LJ and 226 µs for SPC/E on laptop 2 (fit to 1, 4 and 8 threads). At 8 threads this part is 74 % (LJ) and 63 % (SPC/E) of the step. It includes the serial parts (next section), the waits at the barriers and the memory traffic.
- With all 24 threads the step is 2.6 times slower than with 8 threads (LJ). With 23 threads on 24 cores it is not. The spin barrier needs one free core. 16 threads on the 8 P-cores are 4.7 times slower than 8 threads.
- The RTX 3060 Ti is almost as fast as the RTX 5090 for these system sizes. The GPU engine is limited by a fixed cost for each step, not by the GPU: on the RTX 5090, 8 times more water molecules (8000) take only 2.1 times more time. The difference between the two cards shows only at 8000 molecules (352 and 537 µs).

## Where the time goes

![Profile of one step](figures/profile.png)

**Figure 4.** Parts of one step of rattle cluster-f32 in percent of the step time (timer build, 1 thread on a P-core of laptop 2). The row label gives the time for each step. Parts below 5 % have no number.

Timer build of rattle cluster-f32 on laptop 2, 1 thread on a P-core, microseconds for each step:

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

- The outer list is built every 18 steps (LJ, SPC/E) and every 71 steps (SPC/Fw at 0.5 fs). The inner list is pruned every 4.6, 5.1 and 18 steps. The prune runs in the same pass as the forces.
- PME for SPC/E: charge spread 31 µs, FFT and influence function 88 µs, force gather 37 µs.
- At 8 threads, some parts run on thread 0 only. They are 30 % of the LJ step and 16 % of the SPC/E step. The measured speed-up on 8 cores is 3.5 (LJ) and 4.4 (SPC/E).

## Energy drift

### Short runs, all engines (0.1 to 0.2 ns)

![SPC/E drift](figures/drift_spce.png)

**Figure 5.** SPC/E, short NVE runs of all engines from the same start states: slope of the total energy per atom. Whiskers: 1 standard error (some are smaller than the dot). 1000 molecules, cut-off 0.9 nm, PME 32³, 2 fs.

SPC/E, slope of the total energy for each atom (kJ/mol/ps):

| Engine and setting | Runs × length | Slope per atom | Standard error |
|---|---|---|---|
| rattle cluster-f32 (CPU) | 3 × 199 ps | −1.4e-7 | 7.0e-7 |
| rattle cluster-f64 (CPU) | 1 × 99 ps | −7.6e-7 | 1.5e-6 |
| rattle Vulkan GPU (Arc 140V) | 2 × 99 ps | +5.6e-7 | 7.6e-7 |
| rattle Vulkan GPU (RTX 5090) | 2 × 199 ps | +1.9e-6 | 1.5e-6 |
| OpenMM CPU single | 1 × 99 ps | −3.6e-7 | 1.1e-6 |
| GROMACS mixed, md-vv, exact pair list | 3 × 199 ps | −3.99e-5 | 2.4e-7 |
| LAMMPS double, SHAKE 1e-8, PPPM `ik` | 1 × 99 ps | +4.8e-5 | 2.8e-5 |
| LAMMPS double, SHAKE 1e-8, PPPM `ad` | 1 × 50 ps | −0.6e-8 | 1.3e-6 |
| GROMACS mixed, leap-frog, default buffer | 1 × 199 ps | +1.49e-4 | 4.4e-5 |

- The GROMACS loss is the same for each step at 2 fs and at 1 fs (−2.4e-4 and −2.6e-4 kJ/mol for each step). It comes from the constraint solver in single precision, not from the time step. rattle solves SETTLE in double precision also in the `f32` engine.
- LAMMPS: the drift comes from the PPPM `ik` force. The `ik` force is not the gradient of the PPPM energy. With `kspace_modify diff ad` the drift is not measurable.
- These runs are too short for the small drifts of rattle. The next section has the long runs.

### Long runs, rattle (1 to 10 ns)

![SPC/E long runs](figures/drift_long_spce.png)

**Figure 6.** SPC/E at 2 fs, long NVE runs: slope of the total energy per atom, with 1 standard error. (a) All engines. (b) The same data on a narrower axis; a triangle marks a value outside the axis. A = laptop 2, B = desktop. Rows with "patch" use the patches that the commit after `57545ce` adds; rows with "test" are test builds that are not in the repository.

SPC/E at 2 fs, slope per atom in kJ/mol/ps, 1 standard error. A = laptop 2, B = desktop. The standard error is the larger of the scatter between the runs and the value that the random walk of the energy gives.

| Engine and setting | Runs × length | Slope per atom | Standard error |
|---|---|---|---|
| rattle f64 CPU (A) | 3 × 2 ns | +0.02e-6 | 0.23e-6 |
| rattle f64 CPU (B) | 3 × 1 ns | +0.11e-6 | 0.24e-6 |
| rattle f32 CPU, repository (A) | 3 × 2 ns | +0.51e-6 | 0.18e-6 |
| rattle f32 CPU, repository (B) | 3 × 1 ns | +0.49e-6 | 0.25e-6 |
| rattle f32 CPU + SETTLE time-step patch (B) | 3 × 2 ns | −0.65e-6 | 0.11e-6 |
| rattle f32 CPU + time-step patch + box-length patch (A, B) | 3 × 2 ns | +0.06e-6 | 0.35e-6 |
| rattle f32 CPU + patch + positions in `f64` (test) (B) | 3 × 2 ns | +0.17e-6 | 0.19e-6 |
| rattle GPU RTX 5090, repository | 1 × 10 ns | +3.65e-6 | 0.74e-6 |
| rattle GPU RTX 5090 + wrap patch | 1 × 10 ns | +1.22e-6 | 0.19e-6 |
| rattle GPU RTX 5090 + wrap patch + time-step patch | 1 × 10 ns | −0.03e-6 | 0.18e-6 |
| rattle GPU RTX 3060 Ti, repository | 1 × 5 ns | +2.05e-6 | 0.45e-6 |
| rattle GPU RTX 3060 Ti + wrap patch | 1 × 5 ns | +1.02e-6 | 0.28e-6 |
| rattle GPU RTX 3060 Ti + wrap patch + time-step patch | 1 × 5 ns | +0.26e-6 | 0.21e-6 |

- GPU, repository: the energy rises faster and faster. The net change in 10 ns on the RTX 5090 is +116 kJ/mol. With the wrap patch it is +36 kJ/mol and linear. With the wrap and time-step patches the energy stays within 4 kJ/mol of the start for 10 ns, with no trend.
- The two GPU defects are in the "Defects and patches" section. The time-step defect is also in the CPU engines. The box-length defect is only in the CPU `f32` engine.

### Drift against the time step, and the cause of the `f32` drift

![Drift against the time step](figures/drift_vs_dt.png)

**Figure 7.** SPC/E (3000 atoms): drift of the total energy of the box against the time step. (a) CPU cluster engines. (b) GPU engine with the wrap and time-step patches, and the CPU engine with both patches. Whiskers: 1 standard error; a point with no whisker is one run. The points are moved a little to the side so that the whiskers do not overlap.

SPC/E, slope of the total energy of the box (3000 atoms) in kJ/mol per ns:

| Engine and setting | 0.5 fs | 1 fs | 2 fs | 2.5 fs | 3 fs |
|---|---|---|---|---|---|
| rattle f32 CPU, repository | +7.0 ± 1.6 | +2.9 ± 0.9 | +1.5 ± 0.5 | −4.3 ± 0.9 | −0.6 ± 1.1 |
| rattle f32 CPU + time-step patch | +6.2 ± 1.6 | +0.9 ± 0.8 | −1.9 ± 0.3 | −3.5 (1 run) | – |
| rattle f32 CPU + time-step patch + box-length patch | +4.0 ± 3.1 (1 run of 0.5 ns) | +0.2 ± 1.0 | +0.2 ± 1.0 | −1.6 ± 1.1 | +0.9 ± 1.1 |
| rattle f32 CPU + patch + positions in `f64` (test) | +0.8 ± 0.2 | +0.7 ± 0.3 | +0.5 ± 0.6 | +1.3 ± 1.2 | +0.2 ± 5.1 |
| rattle GPU RTX 5090 + wrap and time-step patches | +9.9 ± 1.7 | +1.1 ± 0.7 | −0.1 ± 0.5 | −1.3 ± 1.2 | +1.2 ± 1.3 |
| rattle GPU RTX 3060 Ti + wrap and time-step patches | +7.6 ± 1.5 | +2.5 ± 0.8 | +0.8 ± 0.6 | −1.5 ± 1.0 | +1.8 ± 1.7 |
| rattle f64 CPU | −0.1 ± 0.3 | – | +0.1 ± 0.7 | – | – |

What the runs show:

1. **SETTLE time step.** The position update uses the time step as `f32`. SETTLE used the time step as `f64`. The two values are different by the factor 1 + 4.75e-8 at 0.5, 1, 2 and 4 fs. This mismatch gives a linear drift of +3.4 kJ/mol per ns at 2 fs (measured with a scaled mismatch: the slope is linear in the mismatch). The patch `settle-time-step.patch` gives SETTLE the `f32` value. With the patch the results are bit-identical to a test variant that does the same with an environment variable.
2. **Position rounding.** At 0.5 fs all `f32` engines heat with +6 to +10 kJ/mol per ns, also with the patches. An `f64` engine that rounds its state to `f32` after each part of the step gives the same heating (+9.2 ± 3.0). When the positions stay in `f64` (test variant, forces still from `f32` copies of the positions), the heating falls to +0.8 and the random walk of the energy falls by a factor of 100. When the time step changes from 0.5 to 1 fs, the heating for each nanosecond decreases by a factor of 3 to 9. Independent random errors in the positions would give a factor of 2. Such errors, projected on the rigid-body motions of the molecules, also give only 0.5 kJ/mol per ns at 0.5 fs (calculated from the forces of the start states). Thus the size of the effect is not explained yet. The strong dependence on the time step agrees better with velocity errors of the size (rounding step)/dt than with position errors. The source of such velocity errors is not found yet. (Both SETTLE codes calculate the velocity correction in `f64` from the `f32` positions, so that calculation adds no rounding error.)
3. **Box length in SETTLE (CPU `f32` engine only).** The `f32` engine puts each atom back into the box with the `f32` value of the box length (L32 = 3.10741520 nm). SETTLE finds the minimum image with the `f64` value (L64 = 3.10741518 nm). Thus, for each molecule that crosses the box boundary, SETTLE uses a bond vector with an error of L64 − L32 = −2.0e-8 nm. This gives a linear drift of −1.8 kJ/mol per ns at 2 fs. The evidence (figure below):
   - Runs with the mismatch in SETTLE made larger by a factor k (k = 1 is the repository): k = 21 gives −36.6 kJ/mol per ns and k = −19 gives +34.9 kJ/mol per ns (2 runs of 2 ns each, on both machines). The drift is linear in k: −1.78 ± 0.17 kJ/mol per ns for each unit of k. At k = 0 the fit gives −0.2 ± 0.4.
   - The patch `f32-engine-box-length.patch` makes all parts of the engine use L32. With the time-step patch and this patch, the drift is +0.2 ± 1.0 kJ/mol per ns (3 runs of 2 ns; slopes per atom −0.29e-6, +0.29e-6 and +0.19e-6). The patch gives the same results as the test switch that was used for these runs (checked with 1 thread, because runs with more threads are not bitwise reproducible).
   - Test variants that keep the positions in `f64` and round them to `f32` after each drift and each SETTLE: +0.8 ± 1.2 with the `f64` box period, −1.0 ± 0.5 with the `f32` wrap. Thus the rounding of the positions does not cause this drift, but the wrap with L32 does.
   - The GPU engine does not have this defect, because it never puts the atoms of one molecule back into the box one by one.
   - The size and the sign of the drift depend on the box length. For a box of about 3 nm, L64 − L32 can be up to ±1.2e-7 nm. Thus another box can drift up to 6 times faster, with either sign.
   - In the repository, the time-step term (+3.4) and the box-length term (−1.8) cancel in part. Thus the repository result (+1.5) looks better than each term.
   - With both CPU patches, the drift at 1, 2, 2.5 and 3 fs is between −1.6 and +0.9 kJ/mol per ns. Each value is within 1.6 standard errors of zero and agrees with the patched GPU engines. At 0.5 fs the heating from the position rounding stays (+4.0 ± 3.1, one run of 0.5 ns).
4. **2.5 fs.** The three patched `f32` engines (CPU, RTX 5090, RTX 3060 Ti) give −1.6, −1.3 and −1.5 kJ/mol per ns. Each value is within 1.6 standard errors of zero, but their weighted mean (−1.5 ± 0.6) is not. The test variant with the positions in `f64` gives +1.3 ± 1.2. The cause is not known. More runs at 2.5 fs are necessary.

![Bisection of the CPU drift at 2 fs](figures/drift_bisection_2fs.png)

**Figure 8.** SPC/E at 2 fs: the two causes of the drift of the CPU `f32` engine. (a) rattle cluster-f32 with each patch and test variant; cluster-f64 and the patched GPU engine for comparison. (b) Drift against the box-length mismatch in SETTLE, made larger on purpose by the factor k (L64 − L32 = −2.0e-8 nm, time-step patch applied). Dashed line: weighted linear fit. Whiskers: 1 standard error.

Recommendation: apply `settle-time-step.patch` and `f32-engine-box-length.patch` together. The time-step patch alone makes the CPU result at 2 fs worse (−1.9 instead of +1.5 kJ/mol per ns). For the long term, keep the positions in `f64` (or as `f32` offsets from cell origins) and give the kernels `f32` copies. This also removes most of the heating at small time steps. It costs 24 bytes for each atom.

### Lennard-Jones

![LJ random walk](figures/drift_lj_random_walk.png)

**Figure 9.** LJ, 4000 atoms, ρ\* = 0.7, T\* = 2.0, step 0.005 τ: random-walk coefficient D of the total energy (`Var[E(t)] = D t`), with 1 standard error. Top: cut-off 2.5 σ with potential shift. Bottom: LJ/spline (LAMMPS `lj/cubic`).

LJ: the total energy makes a random walk, `Var[E(t)] = D t`. D in ε²/τ, slope per atom in ε/τ. Short runs, all engines:

| Potential | Engine | Runs × length | D | Standard error | Slope per atom | Standard error |
|---|---|---|---|---|---|---|
| LJ/cut | rattle cluster-f64 | 6 × 998 τ | 4.58e-3 | 0.28e-3 | +0.9e-7 | 1.1e-7 |
| LJ/cut | rattle cluster-f32 | 7 × 998 τ | 4.44e-3 | 0.53e-3 | +4.4e-7 | 2.3e-7 |
| LJ/cut | rattle Vulkan GPU (Arc 140V) | 2 × 998 τ | 4.69e-3 | 1.2e-3 | +1.6e-7 | 4.2e-7 |
| LJ/cut | rattle Vulkan GPU (RTX 5090) | 2 × 995 τ | 6.5e-3 | 2.2e-3 | +7.4e-7 | 5.0e-7 |
| LJ/cut | GROMACS mixed | 2 × 998 τ | 3.37e-3 | 0.83e-3 | −2.6e-7 | 3.6e-7 |
| LJ/cut | LAMMPS double | 5 × 998 τ | 4.83e-3 | 0.21e-3 | +6.1e-7 | 4.7e-7 |
| LJ/cut | OpenMM CPU single | 1 × 498 τ | 6.4e-3 | 2.2e-3 | +1.6e-6 | 1.0e-6 |
| LJ/spline | LAMMPS double (`lj/cubic`) | 5 × 998 τ | 0.667e-3 | 0.068e-3 | +1.2e-7 | 0.8e-7 |
| LJ/spline | OpenMM CPU single | 1 × 500 τ | – | – | −1.1e-7 | 0.4e-7 |

Long runs, rattle, LJ/cut:

| Engine | Runs × length | D | Slope per atom | Standard error |
|---|---|---|---|---|
| rattle f64 CPU (A) | 2 × 10000 τ | 4.7e-3 | +3.98e-7 | 1.8e-7 |
| rattle f32 CPU (A) | 2 × 10000 τ | 5.9e-3 | +3.92e-7 | 1.5e-7 |
| rattle f64 CPU (B) | 2 × 5000 τ | 4.2e-3 | +0.64e-7 | 1.8e-7 |
| rattle f32 CPU (B) | 2 × 5000 τ | 4.0e-3 | +0.59e-7 | 1.8e-7 |
| rattle GPU RTX 5090 + wrap patch | 4 × 10000 τ | 3.8e-3 | +0.60e-7 | 0.89e-7 |
| rattle GPU RTX 3060 Ti + wrap patch | 4 × 5000 τ | 4.0e-3 | +2.58e-7 | 1.2e-7 |

- The random walk comes from the force jump at the cut-off (0.039 ε/σ at 2.5 σ). It has the same size in all engines and in both precisions. LJ/spline has no force jump, and D is 7 times smaller.
- `f32` and `f64` give the same slope on the same machine. Thus the slope does not come from the precision. A random walk of the energy that comes from random velocity errors heats the system with the rate D/(2kT) (integrator report, section 4.3). For D = 4e-3 to 6e-3 this is 2.5e-7 to 3.7e-7 per atom. All long-run slopes agree with this value within 2 standard errors.

### SPC/Fw

SPC/Fw at 0.5 fs, long runs, slope per atom in kJ/mol/ps:

| Engine | Runs × length | Slope per atom | Standard error |
|---|---|---|---|
| rattle f32 CPU (A) | 2 × 1 ns | +0.05e-6 | 3.1e-6 |
| rattle f32 CPU (B) | 2 × 0.5 ns | −0.74e-6 | 1.9e-6 |
| rattle GPU RTX 5090 + wrap patch | 2 × 1 ns | +2.6e-6 | 2.6e-6 |
| rattle GPU RTX 3060 Ti + wrap patch | 2 × 0.5 ns | +3.4e-6 | 1.7e-6 |
| GROMACS mixed (laptop 1) | 2 × 1 ns | +7.4e-6 | 2.0e-6 |

The energy random walk of SPC/Fw at 0.5 fs is about 25 times larger than that of SPC/E at 2 fs (D = 0.027 against 0.0011 (kJ/mol)²/ps for rattle `f32`). Runs of 1 ns therefore give a standard error near 2e-6. GROMACS heats (+20 and +24 kJ/mol in its two 1 ns runs); rattle on the CPU does not.

## Correctness

![LJ forces](figures/forces_lj.png)

**Figure 10.** LJ forces on the same 4000-atom configuration: relative rms difference to LAMMPS in double precision. Dashed lines: the unit round-off of `f64` (2⁻⁵³) and `f32` (2⁻²⁴).

| Check | Result |
|---|---|
| LJ forces against LAMMPS double (relative rms) | rattle cluster-f64 2.0e-15, rattle scalar f64 2.9e-15, OpenMM Reference 3.3e-15, GROMACS mixed 7.2e-6, rattle cluster-f32 7.4e-6, OpenMM CPU 7.4e-6 |
| The same at the `f32` positions of each engine | GROMACS 1.2e-6, OpenMM 1.8e-6, rattle 1.9e-6. Most of the 7e-6 comes from the rounding of the positions to `f32`, which all three engines do. |
| rattle GPU forces against rattle CPU f64 | LJ 1.1e-5 and SPC/E 3.5e-6 (the same on both NVIDIA cards), SPC/Fw 4.6e-5 (RTX 5090) |
| Pair list of rattle cluster-f32 | 5.9e9 pair evaluations compared with a brute-force list: 0 missed, 0 double |
| LJ g(r), first peak | position 1.0704 to 1.0713 σ, height 2.080 to 2.081 in all engines (standard error 0.002) |
| SPC/E g(r), first O–O peak | position 0.27625 to 0.27629 nm, height 3.020 to 3.024 in all engines (standard error 0.003) |
| LJ mean values | T\* 2.0008 to 2.0025, PE/N −3.5554 to −3.5578 in all engines |
| SPC/E mean values | T 298.2 to 299.1 K, PE −46.16 to −46.19 kJ/mol for each molecule in all engines |
| LJ/spline against literature (Hafskjold et al. 2019, Table 4; T\* = 2, n\* = 0.7) | P\* 4.0276 ± 0.0009 against 4.028 ± 0.003; U/NkT −1.43459 ± 0.00011 against −1.4345 ± 0.0004 (LAMMPS `lj/cubic`) |
| LJ/spline, OpenMM against LAMMPS | g(r): χ²/bin 1.37 (p = 0.27); T 1.9902 against 1.9897; PE/N −2.8740 against −2.8733 |

SPC/Fw, all engines from the same start state (e1), 100 ps each. Differences to LAMMPS double (T = 298.55 ± 0.12 K):

| Engine | ΔT (K) | ΔPE (kJ/mol for each molecule) | g(r) against LAMMPS: χ²/bin (p) |
|---|---|---|---|
| rattle cluster-f32 | +0.49 ± 0.22 | −0.019 ± 0.008 | 1.22 (0.62) |
| rattle cluster-f64 | +0.49 ± 0.24 | −0.021 ± 0.009 | 1.52 (0.15) |
| OpenMM CPU single | +0.57 ± 0.25 | −0.023 ± 0.009 | 1.63 (0.012) |
| GROMACS mixed | +1.21 ± 0.25 | −0.050 ± 0.009 | 2.44 (0.002) |

rattle `f32`, rattle `f64` and OpenMM agree with each other within 0.1 K. LAMMPS (PPPM, not smooth PME) is about 0.5 K lower. GROMACS is about 0.7 K higher than rattle and OpenMM, and its g(r) is different from LAMMPS with p = 0.002. The cause of the GROMACS difference is not known.

## Memory

![Peak memory](figures/memory.png)

**Figure 11.** Peak resident memory of the process on laptop 1, 1 thread unless stated; GPU memory is not included: (a) LJ, 4000 atoms; (b) SPC/E, 1000 molecules.

Peak resident memory of the process in MB (laptop 1, 1 thread, short runs). GPU memory is not included.

| Engine | LJ | SPC/E | SPC/Fw |
|---|---|---|---|
| rattle cluster-f32 | 12.4 | 25.0 | 24.9 |
| rattle cluster-f64 | 12.4 | 25.1 | 25.1 |
| rattle cluster-f32, 8 threads | 12.4 | 28.5 | 28.2 |
| rattle Vulkan GPU (host side) | 18.4 | 38.2 | 38.3 |
| LAMMPS | 32.3 | 48.1 | 46.9 |
| GROMACS | 113.1 | 116.2 | 117.0 |
| OpenMM CPU (Python process) | 143.4 | 144.6 | not measured |

A Python process that only imports OpenMM uses 137 MB. For these small systems the memory is mostly the fixed size of each program.

![Memory against system size](figures/memory_scaling.png)

**Figure 12.** Peak resident memory against system size (1×, 2× and 3× the box in each direction), laptop 1, 1 thread: (a) LJ, (b) SPC/E. rattle cluster-f64 is within 15 % of cluster-f32 (table below).

Larger systems (1×, 2× and 3× the box in each direction), peak MB:

| Engine | LJ 4000 | LJ 32000 | LJ 108000 | SPC/E 3000 | SPC/E 24000 | SPC/E 81000 |
|---|---|---|---|---|---|---|
| rattle cluster-f32 | 12.4 | 41.1 | 131.1 | 24.8 | 178.5 | 596.0 |
| rattle cluster-f64 | 12.4 | 45.2 | 150.9 | 24.8 | 178.7 | 595.9 |
| GROMACS mixed | 109.9 | 113.2 | 134.2 | 113.7 | 125.7 | 165.8 |
| LAMMPS | 32.5 | 45.7 | 82.9 | 48.0 | 136.4 | 336.9 |
| OpenMM CPU | 139.2 | 158.6 | 226.3 | 142.6 | 185.6 | 324.6 |

Memory for each added atom (kB): LJ: rattle 1.14, GROMACS 0.23, LAMMPS 0.48, OpenMM 0.84. SPC/E: rattle 7.3, GROMACS 0.67, LAMMPS 3.7, OpenMM 2.3.

- Cause: the set-up of the cluster engines makes a scalar `System` with its own pair list (`Vec<usize>` with a fixed row length). The cluster engine has its own pair lists and does not use it, but the list stays in memory for the full run.
- `release-scalar-pair-list.patch` releases this list after the set-up. Resident memory during the run: SPC/E 81000 atoms `f32` 491 to 140 MB, `f64` 542 to 186 MB; LJ 108000 atoms `f32` 130 to 57 MB, `f64` 148 to 76 MB. The results are bit-identical. The peak for water stays at 595 MB, because the set-up calculates the forces once with the scalar engine. To remove the peak, the set-up must not build the scalar pair list.

## Defects and patches

| # | Defect | Effect | Evidence | Patch |
|---|---|---|---|---|
| 1 | GPU engine: the master copy of the positions is not put back into the box | Coordinates grow when atoms leave the box. The `f32` rounding grows with the coordinate, so the energy rises faster and faster. | SPC/E 10 ns, RTX 5090: +116 kJ/mol, with the patch +36 kJ/mol (linear). An LJ state moved by 64 box lengths (the same physical state) changes the energy by 20 % in 1000 τ; with the patch it behaves like the original state. | `gpu-wrap-master-positions.patch` |
| 2 | CPU and GPU: SETTLE uses the time step as `f64`, the position update uses it as `f32` | Linear drift of +3.4 kJ/mol per ns at 2 fs for the box (the sign and size change with the time step) | GPU with patches 1 and 2: −0.03e-6 ± 0.18e-6 per atom in 10 ns | `settle-time-step.patch` |
| 3 | CPU cluster engines: a start state with atoms well outside the box gives wrong forces | Atoms one box length outside: LJ goes to NaN, SPC/E heats to 400 K, with no error message. The scalar engine is correct. | With the patch the results for such states are correct. For states in the box the patch changes nothing (bit-identical). | `cluster-wrap-on-load.patch` |
| 4 | The scalar pair list of the set-up stays in memory | 7.3 kB for each water atom; 491 MB for 81000 atoms | Patch: 140 MB, bit-identical results | `release-scalar-pair-list.patch` |
| 5 | `md_gpu` takes the charges from the state file; `md_sim` takes them from the water model | A state file with other charges gives a different system on the GPU, with no warning | Found with the first SPC/Fw start states | no patch |
| 6 | Cluster engines: the summary line at the end of a run prints the values of the last sample with the labels of averages (`<KE*>`, `<T*>`) | The "mean" values in the log are wrong | Comparison with the energy log of the same run | no patch |
| 7 | Runs with 2 or more threads are not bitwise reproducible | Two runs with the same input give different trajectories | Repeated runs | no patch |
| 8 | CPU `f32` engine: the wrap uses the `f32` box length; SETTLE and PME use the `f64` box length | Linear drift of −1.8 kJ/mol per ns at 2 fs for this box. The sign and the size depend on the box length (up to 6 times larger). | Mismatch × 21: −36.6 kJ/mol per ns; × −19: +34.9. With patches 2 and 8: +0.2 ± 1.0 | `f32-engine-box-length.patch` |

The commit after `57545ce` applies the five patches (defects 1, 2, 3, 4 and 8) to the source code.

Observation (not a defect): the total momentum of the water systems is not constant (|P_cm| grows from 3e-6 to about 50 amu nm/ps in 2 ns, also in `f64`). Smooth PME does not conserve momentum exactly. The kinetic energy of this motion is less than 0.1 kJ/mol. GROMACS removes the centre-of-mass motion by default (`comm-mode = Linear`).

## Integrators

![Integrators for water](figures/integrators_water.png)

**Figure 13.** Integrators for water at equal cost (`f64` test-bed, 1000 molecules, PME). (a, b) Fluctuation of the total energy. (c, d) Bias of the potential energy against velocity Verlet at 0.5 fs (SPC/E) or 0.25 fs (SPC/Fw), with 1 standard error. The labels give the time step.

Study with an `f64` test-bed that uses the same force code, pair lists and SETTLE as rattle. Equal cost means the same number of force evaluations for each unit of time.

- **LJ/cut and LJ/spline: velocity Verlet stays the best scheme.** The energy random walk comes from the jump of the pair force at the cut-off (a kink of the potential). A theory with no free parameter gives the measured D of 12 schemes within a factor 0.73 to 1.53. It says that n velocity Verlet steps have the smallest walk of all splitting schemes with n force evaluations. Fourth-order schemes are stable only to 0.25 times the velocity Verlet step for each force evaluation.
- **Bias of the averages.** A two-stage scheme with λ = 0.2189 at dt = 0.01 has no measurable bias of U, P and T. Velocity Verlet at the same cost (dt = 0.005) has U/N +0.0014, P +0.0036 and T −0.0010. The random walk of the two-stage scheme is about 2 times larger.
- **Water: the two-stage minimum-error scheme (λ = 0.1932) at two times the step is better at the same cost.**
  - SPC/E, 4 fs against velocity Verlet at 2 fs: energy fluctuation 0.34 against 1.11 kJ/mol; bias of U +0.005 ± 0.007 against +0.033 ± 0.007 kJ/mol for each molecule; T_rot − T −0.1 ± 0.3 against −1.1 ± 0.3 K.
  - SPC/Fw, 1 fs against velocity Verlet at 0.5 fs: fluctuation 0.11 against 1.72 kJ/mol (15 times smaller); bias of U −0.003 against +0.023.
  - SPC/Fw at 2 fs (half the cost): fluctuation 1.2 kJ/mol, but the random walk is 16 times larger and the energy rises with +0.06 kJ/mol/ps. Use it only with a thermostat.
- **Multiple time steps.** PME in an outer loop (rigid water, 4 fs outer, 2 fs inner) halves the PME work with errors near velocity Verlet at 2 fs. For SPC/Fw the pressure has a bias of +900 to +4600 bar.
- **Memory.** No splitting scheme needs more arrays than velocity Verlet. r-RESPA and the force-gradient schemes need 1 or 2 more arrays for each atom.
- **Recommendation.** Keep velocity Verlet for LJ. Add the two-stage scheme as an option for water (rigid: 4 fs; flexible: 1 fs). The next step is to put it into the `f32` parallel engine (two force evaluations for each step, a SETTLE after each drift) and repeat the water runs there.

## Neighbour lists

- rattle uses a two-stage cluster pair list: an outer list with a large skin (built every 18 steps for LJ and SPC/E) and an inner list that the force kernel prunes every 4.6 to 5.1 steps. This is the same design as the dynamic pruning of GROMACS.
- The kernel computes all pairs of a cluster tile. For each pair inside the cut-off it computes 4.95 pair slots (LJ) and 2.97 pair slots (SPC/E). The mask removes the others.
- A third list stage can give at most 8 % for LJ (upper limit from the profile and the slot counts).
- A more compact list (fewer empty or out-of-range slots in each row) can give at most 35 % for LJ and 23 % for water, if it removes all extra slots.
- Memory is not a problem of the cluster lists. The memory problem is the scalar list of the set-up (section "Memory").

## Other parts

- **Serial part of a step.** At 8 threads, the parts that only thread 0 does are 30 % (LJ) and 16 % (SPC/E) of the step. Parallel list build and parallel reductions are the next step for more speed on many cores.
- **Hybrid CPUs.** Do not use more threads than free cores. With 24 threads on the 24 cores of laptop 2, the step is 2.6 times slower (LJ) than with 8 threads. With 23 threads it is not, because the spin barrier needs one free core. 16 threads on the 8 P-cores are 4.7 times slower. E-cores in addition to the P-cores give a small gain for water (16 threads on 8 P + 8 E cores: 319 against 359 µs) and no gain for LJ.
- **GPU fixed cost.** For 1000 to 8000 water molecules the GPU time for each step changes only from 166 to 352 µs. Fewer dispatches and fewer synchronisations for each step (for example, more steps for each submission) are the way to make small systems faster.
- **Mixed precision.** Keep positions in `f64` (or as `f32` offsets from the cell origin) and compute forces in `f32`. The test shows that this removes 90 % of the heating at 0.5 fs and 99 % of the energy random walk of water.

## AnTT checker

- The real `antt` checker is built from the source code of the Rattle toolchain (commit `3237c14`, the same as the `main` branch on GitHub on 2026-12-21) and runs.
- The four `.antt` files of rattle-md are not a stand-alone library. They import modules that only the Rattle compiler makes. Three files pass with the real modules only.
- `md/proofs/Invariants.antt` imports `Rattle.md.crate.given`. The compiler makes this module from `md/src/system.rt`, and no file contains it. For this file, this work wrote a model of the module (`scripts/antt_models/given.antt`, 387 lines, and `types.antt` for `Vec3`) from the documents and the source code of the toolchain. With the model the file passes (0 errors, 1 warning for an unused import). The model is new. After the compiler bootstrap, the output of the compiler replaces it.
- The 48 contract clauses (`requires`, `ensures`, `ghost`) of `md/src/vec3.rt` and `md/src/system.rt` are also well typed against the value types of the model.
- The check can fail: it rejects all 8 faults that were put into the `.antt` files on purpose, and all 6 faults in the clauses.
- Proof obligations (loop invariants, `ensures`, measures, bounds) need the Rattle compiler. They are not checked. The compiler comes from a bootstrap of 4 to 6 hours.
- `scripts/ci_check.py` has an optional `antt` stage. It finds the `antt` binary from `ANTT_BIN`, from `PATH` or in `rattle/build/cargo/release/antt` of the toolchain. The GitHub workflow has no `antt` binary, thus it skips the stage.

## GROMACS double, HOOMD-blue and ESPResSo (desktop)

Engines on the desktop: GROMACS 2026.3 double precision (conda-forge `nompi_dblprec`, `gmx_d`), HOOMD-blue 7.2.2 (conda-forge, CUDA 12.9) and ESPResSo 5.0.2 (from the source code: release, `-march=native`, FFTW, no waLBerla). The run scripts are not in this repository. All runs start from the same state files as the other engines.

Settings:

- GROMACS double: the same `.mdp` files as GROMACS mixed (`md-vv`, potential shift, PME 32³ order 4, `ewald-rtol` 1e-5, thus α = 3.4705 nm⁻¹).
- HOOMD-blue: LJ with `mode="shift"`. Water with PPPM 32³, order 4. HOOMD-blue selects the Ewald splitting itself (κ = 3.20 nm⁻¹). SPC/E uses rigid bodies (`hoomd.md.constrain.Rigid`), not SETTLE. SPC/Fw uses harmonic bonds and angles with the exclusions `bond` and `1-3`. The pair list examines the displacements at each step.
- ESPResSo: LJ with `shift="auto"`. P3M 32³, order 4, the same α as rattle and GROMACS. SPC/E uses `RigidBond` (SHAKE and RATTLE) with the tolerances 1e-10. A bonded Coulomb term with the prefactor −138.935 on the 3 pairs of each molecule removes the Coulomb interaction in the molecule. This is the same correction as the exclusions of GROMACS and rattle.

Forces at step 0:

| System | Engine | Reference | Relative rms difference |
|---|---|---|---|
| LJ/cut | GROMACS double | `f64` sum at the positions that GROMACS read | 5.0e-12 (8.2e-11 against LAMMPS, from the rounding of the positions in the `.g96` file) |
| LJ/cut | HOOMD-blue GPU | LAMMPS double | 9.1e-15 |
| LJ/cut | ESPResSo | LAMMPS double | 3.4e-15 |
| SPC/E | GROMACS double, default kernel (Ewald table) | rattle cluster-f64 (the same smooth PME) | 7.4e-7 |
| SPC/E | GROMACS double, analytical Ewald kernel | rattle cluster-f64 | 1.7e-10 |
| SPC/Fw | GROMACS double, default kernel | rattle cluster-f64 | 5.4e-7 |
| SPC/Fw | GROMACS double, analytical Ewald kernel | rattle cluster-f64 | 1.7e-9 |
| SPC/E | ESPResSo P3M | Ewald sum (LAMMPS `ewald` 1e-12) | 2.7e-4 |
| SPC/E | rattle cluster-f64 (smooth PME) | Ewald sum | 3.0e-4 |
| SPC/E | HOOMD-blue PPPM, rigid bodies: force and torque on each molecule | Ewald sum | 8.2e-4 and 6.1e-4 (rattle f64: 7.8e-4 and 7.1e-4) |
| SPC/Fw | HOOMD-blue PPPM | Ewald sum | 2.0e-4 |
| SPC/Fw | ESPResSo P3M | Ewald sum | 2.2e-4 |
| SPC/Fw | rattle cluster-f64 (smooth PME) | Ewald sum | 2.5e-4 |

- The default GROMACS kernel uses a table for the real-space Ewald term (interval 8.85e-4 nm). In double precision the table error (7e-7) is 4000 times larger than the difference with the analytical kernel (`GMX_NBNXN_EWALD_ANALYTICAL=1`). In mixed precision the `f32` rounding is larger than the table error.
- The forces on the single atoms of a HOOMD-blue rigid body include the forces in the body. These forces have no effect on a rigid body. Thus the table compares the force and the torque on each molecule.
- The conda-forge HOOMD-blue build is double precision (`DOUBLE[SINGLE]`): the GPU calculates the forces in `f64`. The RTX 3060 Ti calculates `f64` at 1/64 of the `f32` speed. A water step takes about 6 ms (LJ: 0.23 ms). A mixed-precision build must be compiled from the source code.
- ESPResSo is slow for water on one core: 48 ms for each SPC/E step on the desktop under load. With 2 and 4 MPI processes the step was slower (209 and 255 ms) on the full machine.
- GROMACS `md-vv` with `continuation = yes` starts from v(0) + (Δt/2) F(0)/m. For LJ s1 the kinetic energy at t = 0 is 12000.9966 (state file: 11983.1554). This is ½ Σ m (v + 0.0025 F)² to 4 decimals. The total energy has a constant offset (+17.8 for LJ s1). The drift does not change.

ESPResSo RATTLE fault:

- In ESPResSo 5.0.2, `apply_positional_correction` in `src/core/rattle.cpp` adds the position correction Δx to the velocity (`p.v() += p.rattle_params().correction;`). The correct velocity change is Δx/Δt. The result is correct only for Δt = 1.
- Test: one rigid SPC/E molecule turns in vacuum, with no forces. With Δt = 0.002 the kinetic energy decreases to 0.61 of the start value in 1000 steps. With Δt = 1 and the same angle for each step, it stays at 1.000000.
- In the SPC/E benchmark (Δt = 2 fs) the total energy decreases by 13000 kJ/mol in 750 steps.
- The development branch on GitHub has the same line (2026-12-21). The ESPResSo test `testsuite/python/rigid_bond.py` uses a Langevin thermostat and examines only the bond lengths. Thus it cannot find this fault.
- A patch of 3 files (not in this repository) gives the time step to the function and divides by it. With the patch, the molecule keeps its kinetic energy (1.000000 for Δt = 0.002 and 0.0005), and the SPC/E total energy stays at −38730 ± 2 kJ/mol in 1000 steps. The ESPResSo SPC/E drift runs use the patched build.

Drift, first results (more runs continue):

| System | Engine | Runs | Slope per atom (1 standard error) |
|---|---|---|---|
| LJ/cut | HOOMD-blue GPU (double) | 2 × 2000 τ | +1.1e-7 ± 2.8e-7 ε/τ |
| LJ/cut | GROMACS double, `nstlist` 10, `rlist` 2.8 | 2 × 2000 τ | −7.3e-7 ± 3.0e-7 ε/τ |
| LJ/cut | GROMACS double, `nstlist` 1, `rlist` 2.8 | 2 × 2000 τ | −2.8e-7 ± 3.4e-7 ε/τ |
| SPC/E | GROMACS double, `md-vv`, `nstlist` 10, `rlist` 1.05 nm | 3 × 2 ns | −0.10e-6 ± 0.08e-6 kJ/mol/ps |

- SPC/E: GROMACS in double precision has no measurable drift. GROMACS mixed precision with the same settings gives −40e-6 (section "Short runs, all engines"). This confirms that the mixed-precision drift comes from the single-precision constraint solver.
- LJ: with `nstlist` 10 the slope is negative in both runs (z = −2.4). GROMACS mixed also gave a negative value (−2.6e-7 ± 3.6e-7). A possible cause is pairs that come into the cut-off between two list updates (fixed list, no displacement check). With `nstlist` 1 (a new list at each step) the slope is −2.8e-7 ± 3.4e-7, which agrees with zero. But the difference between the two settings is only 1 standard error. Thus the test does not show that missed pairs cause the negative slope. More runs are necessary to decide.

## Not complete

- GROMACS double precision, HOOMD-blue, ESPResSo (desktop): the drift runs continue. Speed and memory on a machine with no other load are not measured. The figures and `data.json` do not include these engines.
- GROMACS mixed, LAMMPS and OpenMM on laptop 2 and the desktop: not installed. Speed of these engines exists only for laptop 1.
- This README is not in the file list of `scripts/ste_check.py`. With the same rules it has errors (675 on 2026-12-21).
- OpenMM double precision: the runs are too short for a drift (the Reference platform is slow). The OpenCL runs on the Arc 140V stopped at step 0.
- The size of the heating from the position rounding at small time steps is not explained (section "Drift against the time step").
- The box-length patch is tested for SPC/E only (0.5 to 3 fs; at 0.5 fs only one run of 0.5 ns).
- The small negative drift of the patched `f32` engines at 2.5 fs (−1.5 ± 0.6 kJ/mol per ns for the three engines together) is not explained.
- GPU memory.
- LJ/spline in rattle (it exists only in the integrator test-bed).
- The two-stage integrator in the `f32` production engine.
