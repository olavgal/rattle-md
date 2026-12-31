# Master benchmark

rattle-md commit `e981d1c`, unless a section or a row names a different commit, a patch or the two-stage integrator. Commit `eba3adf` applies the five patches of the defects table. All numbers are in [`data.json`](data.json). `python3 make_figures.py` (matplotlib) makes the figures in [`figures/`](figures/) (PNG, 300 dpi, and PDF).

## Systems

<div align="center">

| Benchmark | System | Settings (all engines) |
|---|---|---|
| LJ/cut | 4000 atoms, ρ\* = 0.7, T\* ≈ 2.0 | cut-off 2.5 σ, potential shift, step 0.005 τ, NVE |
| LJ/spline | 4000 atoms, ρ\* = 0.7, T\* ≈ 2.0 | Hafskjold spline (LAMMPS `lj/cubic`), cut-off 1.737 σ, step 0.005 τ, NVE |
| SPC/E | 1000 rigid molecules, 300 K, 0.997 g/cm³ | cut-off 0.9 nm, potential shift, PME 32³, order 4, α = 3.4705 nm⁻¹, step 2 fs, NVE |
| SPC/Fw | 1000 flexible molecules, 300 K | as SPC/E, step 0.5 fs, NVE |

</div>

Drift runs: all engines start from the same state files. Pair lists are exact (no missed pairs) unless a row gives the list settings.

## Hardware and engines

<div align="center">

| Short name | CPU | GPU |
|---|---|---|
| 258V | Intel Core Ultra 7 258V, 4 P + 4 E cores | Intel Arc 140V |
| 275HX | Intel Core Ultra 9 275HX, 8 P + 16 E cores | NVIDIA GeForce RTX 5090 Laptop GPU, 24 GB |
| 12600K | Intel Core i5-12600K, 6 P + 4 E cores | NVIDIA GeForce RTX 3060 Ti, 8 GB |
| 285 | Intel Core Ultra 9 285, 8 P + 16 E cores | NVIDIA GeForce RTX 5070, 12 GB |

</div>

<div align="center">

| Engine | Version and build | Precision | Hardware |
|---|---|---|---|
| rattle-md | cluster-f32, cluster-f64, Vulkan GPU | `f32` (cluster-f32, GPU), `f32` forces with `f64` positions (cluster-f32 `--precision mixed`), `f64` (cluster-f64) | all |
| GROMACS | 2026.3 | mixed | 258V, 12600K, 275HX, 285 |
| GROMACS | 2026.3, conda-forge `nompi_dblprec` (`gmx_d`) | double | 258V, 12600K, 275HX, 285 |
| LAMMPS | 2025 | double | 258V, 12600K, 275HX, 285 |
| OpenMM | 8.6.1, CPU and Reference platforms | CPU: single; Reference: double | 258V, 12600K, 275HX, 285 |
| HOOMD-blue | 7.2.2, conda-forge, CUDA 12.9 | double (also on the GPU) | 258V, 12600K, 275HX, 285; RTX 3060 Ti, RTX 5090, RTX 5070 |
| ESPResSo | 5.0.2, from source: release, `-march=native`, FFTW | double | 258V, 12600K, 275HX, 285 |
| GROMACS | 2026.3, CUDA build (CUDA 13.0 or 13.5) | mixed | RTX 5070, RTX 3060 Ti, RTX 5090 |
| OpenMM | 8.6.1, CUDA platform | single, mixed, double | RTX 5070, RTX 3060 Ti, RTX 5090 |
| LAMMPS | 22Jul2025, KOKKOS (CUDA) and GPU package (CUDA) | KOKKOS: double; GPU package: mixed | RTX 5070, RTX 3060 Ti, RTX 5090 |

</div>

Engine settings:

- GROMACS: `md-vv`, potential shift, PME 32³, order 4, `ewald-rtol` 1e-5 (α = 3.4705 nm⁻¹). The double build uses the same `.mdp` files as the mixed build. With `continuation = yes`, `md-vv` starts from v(0) + (Δt/2) F(0)/m: for LJ s1 the kinetic energy at t = 0 is 12000.9966 (state file: 11983.1554), and the total energy of the GROMACS double LJ runs is 0.0045 ε per atom above that of the other engines.
- HOOMD-blue: LJ with `mode="shift"`. Water: PPPM 32³, order 4, Ewald splitting κ = 3.20 nm⁻¹ (HOOMD-blue's choice). SPC/E: rigid bodies (`hoomd.md.constrain.Rigid`). SPC/Fw: harmonic bonds and angles, exclusions `bond` and `1-3`. Pair list buffer 0.3 σ (LJ) and 0.15 nm (water), displacement check at each step.
- ESPResSo: LJ with `shift="auto"`. P3M 32³, order 4, α as rattle and GROMACS. SPC/E: `RigidBond` (SHAKE and RATTLE), tolerances 1e-10, with the RATTLE patch below. A bonded Coulomb term (prefactor −138.935) on the 3 pairs of each molecule removes the Coulomb interaction in the molecule. Regular decomposition with Verlet lists, skin 0.3 σ (LJ) and 0.15 nm (water).
- ESPResSo 5.0.2 RATTLE fault: `apply_positional_correction` (`src/core/rattle.cpp`) adds the position correction Δx to the velocity; the correct velocity change is Δx/Δt. One rigid SPC/E molecule that turns in vacuum, no forces, Δt = 0.002: the kinetic energy falls to 0.61 of the start value in 1000 steps (Δt = 1: 1.000000). SPC/E benchmark at 2 fs: the total energy falls by 13000 kJ/mol in 750 steps. Patched build (3 files, Δx/Δt): kinetic energy of the molecule 1.000000 (Δt = 0.002 and 0.0005); SPC/E total energy −38730 ± 2 kJ/mol over 1000 steps. The development branch has the same line (2026-12-21). The ESPResSo SPC/E rows use the patched build.

## Speed

Time per MD step in µs, lower is better. Tool: [`tools/speed_bench.py`](tools/speed_bench.py) on each computer, the same start states, steps and settings. Time of the MD loop only (no set-up), best of 3. CPU engines: 1 and 4 threads, one thread on each P-core (ESPResSo: MPI ranks). The figures show the 4-thread time. GPU engines: one host thread. Bars longer than the axis have a cut and the time in the bar. rattle CPU rows: velocity Verlet, code of `28b2128` or later; `cluster-f64`: the step on all threads (see [cluster-f64 on all threads](#cluster-f64-on-all-threads)). rattle Vulkan rows: the GPU code of `b23936f` (RTX 5070: see [GPU engines on NVIDIA GPUs](#gpu-engines-on-nvidia-gpus-gromacs-openmm-and-lammps)). The times of `cluster-f32` for the same system are slightly different in different tables, because the tables are from different commits and runs, and the clock speed and the temperature of the CPU change between runs.

### GROMACS with more than one rank

> Newer results with a later version of rattle are in [`../gromacs`](../gromacs/README.md).

**The CPU tables in this document use GROMACS with one rank and many threads (`-ntmpi 1`). This is not its fastest setup.** With one rank for each core, GROMACS divides the box between the ranks, and it is up to 1.7 times faster on 8 cores of the Core Ultra 9 285. Thus the results for 4 threads or more in the other sections show GROMACS too slow. The results for 1 thread and those for the GPU do not change. LAMMPS also uses one rank with threads in all tables. Its CPU build has no MPI, thus its best speed is not known here.

The table gives the time for each step in µs: rattle / GROMACS with one rank / GROMACS with the best number of ranks. The GROMACS values are for the faster of the two pair-list buffers. Script: [`tools/stress/ranks.py`](tools/stress/ranks.py). Data: [`gromacs_ranks.json`](stress/285/gromacs_ranks.json).

| System | 4 cores | 8 cores | 24 cores |
|---|---:|---:|---:|
| LJ, 4000 atoms | 92.1 / 135 / **86.8** | 66.1 / 88.2 / **51.8** | – / 167 / 42.2 |
| LJ, 32 000 atoms | 648 / 649 / **585** | 438 / 386 / **303** | – / 345 / 345 |
| SPC/E, 3000 atoms | 402 / 445 / **362** | 264 / 285 / **169** | 244 / 529 / **114** |
| SPC/E, 24 000 atoms | 2944 / 2306 / **2306** (\*) | 1741 / 1363 / **1104** | 1393 / 1561 / **697** |
| SPC/Fw, 3000 atoms | 330 / 436 / **315** | – / 282 / 168 | – / 478 / 109 |
| Slab, SPC/E, 3000 atoms | **413** / 565 / 419 | **276** / 377 / 286 | – / 572 / 178 |
| Slab, SPC/E, 24 000 atoms | 3265 / 3280 / **2832** | 2003 / 2120 / **1776** | – / 6424 / 1016 |
| `f64`: SPC/E, 3000 atoms | 785 / 821 / **719** | 521 / 511 / **389** | – / 571 / 227 |
| `f64`: SPC/E, 24 000 atoms | 6125 / 5632 / **5320** | 3580 / 3640 / **2768** | – / 6280 / 1496 |
| `f64`: slab, 3000 atoms | **793** / 926 / 926 | **523** / 592 / 592 | – / 699 / 286 |
| `f64`: slab, 24 000 atoms | 7236 / 7504 / **6416** | 4469 / 4856 / **4032** | – / 10824 / 2088 |

- **`f32`**: GROMACS is the fastest for LJ and for the liquids, by 1.05 to 1.3 times on 4 cores, 1.3 to 1.6 times on 8 cores, and 2.0 to 2.1 times on 24 cores. For the slab with 3000 atoms, rattle and GROMACS have almost the same speed.
- (\*) With this pair list, we measured only one rank on 4 cores.
- **`f64`**: rattle is 1.1 to 1.2 times faster for the slab with 3000 atoms. GROMACS is faster for the other systems, by 1.1 to 1.3 times.
- **Cause**: in this version, rattle has no division of the box. One thread sorts the atoms, sums the lists and changes the positions, and this work does not become faster with more threads (later changes in the [deep dive](../deep_dive/) move most of this work to all threads).
- **Not measured with more ranks**: the other computers, cold water, hot LJ, 4-site water and salt water.

### Core Ultra 7 258V and Arc 140V

<div align="center">

![Speed of the engines, Core Ultra 7 258V](figures/speed_258v_cpu.png)

</div>

**Figure 1.** CPU engines, Core Ultra 7 258V: (a) LJ, 4000 atoms; (b) SPC/E, 1000 molecules, 2 fs; (c) SPC/Fw, 1000 molecules, 0.5 fs. Rows with only a 1-thread time give the thread count. The `cluster-f64` row is from the code before the 4-lane FFT of `7690cc1`; that FFT makes the step 11 % to 20 % faster (see [cluster-f64: FFT lines in 4 lanes](#cluster-f64-fft-lines-in-4-lanes)).

<div align="center">

| Engine | LJ, 1 / 4 threads | SPC/E, 1 / 4 threads | SPC/Fw, 1 / 4 threads |
|---|---|---|---|
| rattle cluster-f32, f32 | 257 / 99.2 | 1 326 / 465 | 1 149 / 383 |
| rattle cluster-f32, --precision mixed | 288 / 122 | 1 370 / 534 | 1 253 / 433 |
| rattle cluster-f64, f64 | 426 / 183 | 3 116 / 1 215 | 2 798 / 1 061 |
| GROMACS 2026.3, mixed | 308 / 137 | 1 391 / 585 | 1 384 / 577 |
| GROMACS 2026.3, double | 548 / 217 | 2 830 / 1 085 | 2 820 / 1 084 |
| LAMMPS 2025, double | 1 614 / 533 | 7 556 / 3 485 | 6 154 / 2 903 |
| OpenMM 8.6.1 CPU, single | 1 481 / 676 | 5 636 / 2 325 | 5 219 / 2 156 |
| OpenMM 8.6.1 Reference, double | 27 828 (1 thread) | 99 157 (1 thread) | 99 248 (1 thread) |
| HOOMD-blue 7.2.2, double | 2 536 (1 thread) | 79 949 (1 thread) | 67 150 (1 thread) |
| ESPResSo 5.0.2, double | 5 637 / 2 165 | 36 334 / 140 556 | 25 033 / 11 478 |

</div>

The row `--precision mixed`: a later run (22 December 2026, commit `36a400a`). `cluster-f32` in the same run, one after the other: 296 / 114, 1 370 / 513, 1 278 / 428. Overhead of `--precision mixed` in pairs: see [Positions in `f64`](#positions-in-f64---precision-mixed).

<div align="center">

![Speed of the engines, Arc 140V](figures/speed_258v_gpu.png)

</div>

**Figure 2.** GPU engines, Arc 140V: (a) LJ, 4000 atoms; (b) SPC/E, 1000 molecules, 2 fs; (c) SPC/Fw, 1000 molecules, 0.5 fs.

<div align="center">

| Engine | LJ | SPC/E | SPC/Fw |
|---|---|---|---|
| rattle Vulkan, f32 | 48.2 | 190 | 179 |
| GROMACS 2026.3 SYCL, mixed | see [GROMACS SYCL on the Arc 140V](#gromacs-sycl-on-the-arc-140v) | see there | see there |
| OpenMM 8.6.1, single | fails: GPU job time-outs (OpenCL, xe driver) | fails: GPU job time-outs (OpenCL, xe driver) | fails: GPU job time-outs (OpenCL, xe driver) |
| OpenMM 8.6.1, mixed | fails: GPU job time-outs (OpenCL, xe driver) | fails: GPU job time-outs (OpenCL, xe driver) | fails: GPU job time-outs (OpenCL, xe driver) |
| OpenMM 8.6.1, double | fails: GPU job time-outs (OpenCL, xe driver) | fails: GPU job time-outs (OpenCL, xe driver) | fails: GPU job time-outs (OpenCL, xe driver) |
| HOOMD-blue 7.2.2, double | no Intel GPU support | no Intel GPU support | no Intel GPU support |

</div>

#### Droplets and slabs on the CPU

The threads share the clusters, not the volume of the box. Each cluster has 8 atoms (`f32`) or 4 atoms (`f64`), and a thread that is ready takes the next clusters. Thus empty space gets almost no thread time, and the threads work where the liquid is.

- **Scaling**: From 1 to 4 threads, a droplet of 16,726 atoms becomes 2.4 times faster, and the uniform liquid 2.6 times.
- **Problem**: The width of the columns came from the mean density of the box. With much vapor, the columns were too wide for the liquid. The list then had more pairs of clusters than necessary.
- **Change**: A coarse grid gives the density that a typical atom has around it. If this density is more than 1.3 times the mean density, it sets the width. A uniform system keeps the same pair list.

Time for each step in microseconds, LJ/spline, T\* = 0.7 (uniform liquid: 0.75), Core Ultra 7 258V, best of 2 to 4:

| System | Atoms | `f32`, 1 thread | `f32`, 4 threads | `f64`, 4 threads |
|---|---:|---:|---:|---:|
| Droplet | 16,726 | 711 → **637** (−10 %) | 286 → **261** (−9 %) | 490 → **467** (−5 %) |
| Droplet | 61,169 | 2846 → **2477** (−13 %) | 1194 → **1078** (−10 %) | 2117 → **2043** (−3 %) |
| Slab | 4,000 | 191 → **182** (−5 %) | 78 → **76** (−3 %) | 118 → **112** (−5 %) |
| Bubble | 25,413 | 1236 → 1238 | 488 → 484 | 823 → 817 |
| Uniform liquid | 16,384 | 819 → 826 | 311 → 318 | 513 → 515 |

The changes for the bubble and the uniform liquid are noise. For SPC/E slabs of 3,000 and 24,000 atoms, the change is also less than 3 %. In `f64`, all energies after 100 steps are the same as before in all printed digits.

### Core i5-12600K and RTX 3060 Ti

<div align="center">

![Speed of the engines, Core i5-12600K](figures/speed_12600k_cpu.png)

</div>

**Figure 3.** CPU engines, Core i5-12600K: (a) LJ, 4000 atoms; (b) SPC/E, 1000 molecules, 2 fs; (c) SPC/Fw, 1000 molecules, 0.5 fs. Rows with only a 1-thread time give the thread count. The `cluster-f64` row is from the code before the 4-lane FFT of `7690cc1`; that FFT makes the step 11 % to 20 % faster (see [cluster-f64: FFT lines in 4 lanes](#cluster-f64-fft-lines-in-4-lanes)).

<div align="center">

| Engine | LJ, 1 / 4 threads | SPC/E, 1 / 4 threads | SPC/Fw, 1 / 4 threads |
|---|---|---|---|
| rattle cluster-f32, f32 | 261 / 89.2 | 1 361 / 427 | 1 190 / 352 |
| rattle cluster-f32, --precision mixed | 296 / 111 | 1 504 / 497 | 1 328 / 397 |
| rattle cluster-f64, f64 | 451 / 166 | 3 648 / 1 222 | 3 346 / 1 168 |
| GROMACS 2026.3, mixed | 328 / 124 | 1 419 / 477 | 1 423 / 484 |
| GROMACS 2026.3, double | 565 / 194 | 3 208 / 961 | 3 230 / 968 |
| LAMMPS 2025, double | 1 644 / 482 | 7 964 / 2 827 | 6 468 / 2 259 |
| OpenMM 8.6.1 CPU, single | 1 582 / 593 | 6 489 / 2 349 | 6 068 / 2 203 |
| OpenMM 8.6.1 Reference, double | 33 383 (1 thread) | 102 166 (1 thread) | 105 252 (1 thread) |
| HOOMD-blue 7.2.2, double | 2 752 (1 thread) | 79 238 (1 thread) | 65 667 (1 thread) |
| ESPResSo 5.0.2, double | 5 300 / 1 766 | 38 936 / 123 411 | 24 977 / 9 652 |

</div>

The row `--precision mixed`: a later run (22 December 2026, commit `36a400a`). `cluster-f32` in the same run, one after the other: 291 / 99.3, 1 464 / 477, 1 315 / 390. Overhead of `--precision mixed` in pairs: see [Positions in `f64`](#positions-in-f64---precision-mixed).

<div align="center">

![Speed of the engines, RTX 3060 Ti](figures/speed_12600k_gpu.png)

</div>

**Figure 4.** GPU engines, RTX 3060 Ti: (a) LJ, 4000 atoms; (b) SPC/E, 1000 molecules, 2 fs; (c) SPC/Fw, 1000 molecules, 0.5 fs. OpenMM GPU platform: CUDA.

<div align="center">

| Engine | LJ | SPC/E | SPC/Fw |
|---|---|---|---|
| rattle Vulkan, f32 | 16.3 | 94.0 | 61.3 |
| OpenMM 8.6.1, single | 69.2 | 90.6 | 90.5 |
| OpenMM 8.6.1, mixed | 70.2 | 102 | 92.2 |
| OpenMM 8.6.1, double | 904 | 5 687 | 5 733 |
| HOOMD-blue 7.2.2, double | 226 | 5 796 | 3 904 |

</div>

### Core Ultra 9 275HX and RTX 5090 Laptop GPU

<div align="center">

![Speed of the engines, Core Ultra 9 275HX](figures/speed_275hx_cpu.png)

</div>

**Figure 5.** CPU engines, Core Ultra 9 275HX: (a) LJ, 4000 atoms; (b) SPC/E, 1000 molecules, 2 fs; (c) SPC/Fw, 1000 molecules, 0.5 fs. Rows with only a 1-thread time give the thread count. The `cluster-f64` row is from the code before the 4-lane FFT of `7690cc1`; that FFT makes the step 11 % to 20 % faster (see [cluster-f64: FFT lines in 4 lanes](#cluster-f64-fft-lines-in-4-lanes)).

<div align="center">

| Engine | LJ, 1 / 4 threads | SPC/E, 1 / 4 threads | SPC/Fw, 1 / 4 threads |
|---|---|---|---|
| rattle cluster-f32, f32 | 227 / 88.0 | 1 191 / 393 | 1 080 / 331 |
| rattle cluster-f32, --precision mixed | 271 / 96.8 | 1 301 / 440 | 1 148 / 352 |
| rattle cluster-f64, f64 | 389 / 157 | 2 957 / 992 | 2 702 / 871 |
| GROMACS 2026.3, mixed | 276 / 116 | 1 264 / 524 | 1 296 / 519 |
| GROMACS 2026.3, double | 497 / 198 | 2 580 / 912 | 2 584 / 942 |
| LAMMPS 2025, double | 1 422 / 445 | 6 763 / 2 616 | 5 541 / 2 188 |
| OpenMM 8.6.1 CPU, single | 1 315 / 510 | 5 449 / 1 990 | 5 102 / 1 849 |
| OpenMM 8.6.1 Reference, double | 25 383 (1 thread) | 88 750 (1 thread) | 90 703 (1 thread) |
| HOOMD-blue 7.2.2, double | 2 178 (1 thread) | 71 183 (1 thread) | 60 802 (1 thread) |
| ESPResSo 5.0.2, double | 5 090 / 1 630 | 32 552 / 71 560 | 22 591 / 8 322 |

</div>

The row `--precision mixed`: a later run (22 December 2026, commit `36a400a`). `cluster-f32` in the same run, one after the other: 259 / 94.6, 1 294 / 430, 1 140 / 351. Overhead of `--precision mixed` in pairs: see [Positions in `f64`](#positions-in-f64---precision-mixed).

<div align="center">

![Speed of the engines, RTX 5090 Laptop GPU](figures/speed_275hx_gpu.png)

</div>

**Figure 6.** GPU engines, RTX 5090 Laptop GPU: (a) LJ, 4000 atoms; (b) SPC/E, 1000 molecules, 2 fs; (c) SPC/Fw, 1000 molecules, 0.5 fs. OpenMM GPU platform: CUDA.

<div align="center">

| Engine | LJ | SPC/E | SPC/Fw |
|---|---|---|---|
| rattle Vulkan, f32 | 13.5 | 72.3 | 48.3 |
| OpenMM 8.6.1, single | 47.6 | 54.0 | 54.0 |
| OpenMM 8.6.1, mixed | 48.2 | 62.6 | 52.1 |
| OpenMM 8.6.1, double | 501 | 1 574 | 1 573 |
| HOOMD-blue 7.2.2, double | 90.8 | 2 012 | 1 336 |

</div>

Thread scaling of rattle cluster-f32 on this computer (Figure 7 and the table below it):

- Fit of t(n) = s + p/n to 1, 4 and 8 threads: s = 65 µs (LJ) and 226 µs (SPC/E); at 8 threads s is 74 % (LJ) and 63 % (SPC/E) of the step.
- LJ: 24 threads on the 24 cores take 2.6 times longer than 8 threads; 23 threads do not. 16 threads on the 8 P-cores take 4.7 times longer than 8 threads. The time of 24 threads on the 24 cores is different in each test: 230 µs in Figure 7, 89 µs (best of 3) in the barrier test below.
- SPC/E, 16 threads on 8 P + 8 E cores: 319 against 359 for 8 threads in the same series. LJ: no gain from the E-cores.

<div align="center">

![Thread scaling, Core Ultra 9 275HX](figures/thread_scaling.png)

</div>

**Figure 7.** Thread scaling of rattle cluster-f32, Core Ultra 9 275HX (8 P-cores and 16 E-cores): (a) LJ, 4000 atoms; (b) SPC/E, 1000 molecules.

<div align="center">

| Threads and cores | LJ (µs/step) | SPC/E (µs/step) |
|---|---|---|
| 1 thread, P-core | 250.0 | 1299.4 |
| 4 threads, P-cores | 111.1 | 495.7 |
| 8 threads, P-cores | 88.0 | 358.9 |
| 12 threads, 8 P + 4 E | 89.5 | 330.6 |
| 16 threads, 8 P + 8 E | 86.9 | 318.5 |
| 23 threads on 24 cores | 95.3 | 339.5 |
| 24 threads on 24 cores | 230.4 | 506.9 |
| 8 threads, E-cores only | 106.8 | 413.3 |
| 16 threads, E-cores only | 99.3 | 321.4 |
| 16 threads on 8 P-cores | 417.2 | 1008.7 |

</div>

Barrier test, Core Ultra 9 275HX, time for each step in µs, best of 3. The test adds a last stage to the barrier: after the spins, a waiting thread stops on a `Condvar`. The stage helps only when there are more threads than cores. With all cores in use, the time to start the stopped threads adds to each step. Thus the barrier keeps the spin and `yield_now` stages only, and `md_sim` gives a warning when `--threads` is more than the available CPUs.

<div align="center">

| System | Threads and cores | Spin only | Condvar after 4000 spins | after 500 | after 100 | after 20 |
|---|---|---|---|---|---|---|
| LJ | 16 threads on 8 P-cores | 328.4 | 311.2 | 126.8 | 128.8 | 131.5 |
| LJ | 8 threads, P-cores | 70.3 | 77.6 | 72.2 | 75.0 | 75.3 |
| LJ | 16 threads, 8 P + 8 E | 84.5 | 115.2 | 79.6 | 87.2 | 103.9 |
| LJ | 24 threads on 24 cores | 89.1 | 549.6 | 273.2 | 152.1 | 389.3 |
| SPC/E | 16 threads on 8 P-cores | 906.5 | 1124.2 | 476.7 | 503.8 | 531.1 |
| SPC/E | 8 threads, P-cores | 282.4 | 290.6 | 322.3 | 298.7 | 305.5 |
| SPC/E | 16 threads, 8 P + 8 E | 269.8 | 317.9 | 345.0 | 376.9 | 407.0 |
| SPC/E | 24 threads on 24 cores | 318.6 | 349.7 | 374.4 | 439.7 | 465.5 |

</div>

<div align="center">

![Profile of one step](figures/profile.png)

</div>

**Figure 8.** Parts of one step of rattle cluster-f32 in percent of the step time (timer build, 1 thread on a P-core, Core Ultra 9 275HX). The row label gives the time per step. Parts below 5 % have no number.

Timer build, 1 thread on a P-core, µs per step:

<div align="center">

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

</div>

- Outer list built every 18.3 steps (LJ, SPC/E) and every 71 steps (SPC/Fw). Inner list pruned every 4.6, 5.1 and 18 steps, in the same pass as the forces.
- PME for SPC/E: charge spread 31 µs, FFT and influence function 88 µs, force gather 37 µs.
- 8 threads: the parts on thread 0 only are 30 % (LJ) and 16 % (SPC/E) of the step. Speed-up on 8 cores: 3.5 (LJ) and 4.4 (SPC/E).

#### cluster-f64 and water

In `cluster-f64`, water is 2.3 to 2.5 times slower than in `cluster-f32`; LJ is 1.6 times slower. Core Ultra 9 275HX, 1 thread, best of 3, time for each step in µs:

<div align="center">

| System | P-core, f32 | P-core, f64 | P-core, f64 / f32 | E-core, f32 | E-core, f64 | E-core, f64 / f32 |
|---|---|---|---|---|---|---|
| LJ | 269.9 | 422.9 | 1.57 | 443.3 | 719.0 | 1.62 |
| SPC/E | 1361.5 | 3150.7 | 2.31 | 2403.9 | 5911.8 | 2.46 |
| SPC/Fw | 1163.3 | 2889.2 | 2.48 | 2240.3 | 5638.8 | 2.52 |

</div>

Parts of the SPC/E step, P-core, 1 thread (timer builds; f32 from the table above):

<div align="center">

| Part | f32 (µs) | f64 (µs) | f64 / f32 |
|---|---|---|---|
| Pair kernels (with the exclusion tiles and the prune) | 910 | 2039 | 2.2 |
| PME reciprocal part, exclusion correction and bonds | 173 | 846 | 4.9 |
| Build of the outer pair list | 82 | 128 | 1.6 |
| SETTLE | 37 | 120 | 3.2 |
| Pair slots for each step (inner tiles × tile size) | 1.33 M (4×8) | 1.15 M (4×4) | 0.87 |

</div>

- The pair list is not the cause: the 4×4 list of `cluster-f64` has fewer pair slots than the 4×8 list of `cluster-f32`.
- Pair kernels: 2.2 times slower. With AVX2, a `V4` (`f64`) has half the lanes of a `V8` (`f32`). Thus the f64 kernel is 2 times slower or more.
- PME: 4.9 times slower. `cluster-f64` uses `PmeGridF64`, the scalar solver of the scalar engines. `cluster-f32` uses `PmeGridF32`: 8-wide FFTs, a spread and gather for clusters, and X-slabs on all threads.
- Before the change in the next section, thread 0 did PME, the bonds, the exclusion tiles and the SETTLE of the velocities. The other threads waited. Core Ultra 7 258V, SPC/E, 4 threads against 1 thread: `cluster-f64` 1.56 times faster, `cluster-f32` 2.85 times faster.

Test of the hardware units for `sqrt` and `div`, SPC/E pair kernels of `cluster-f64` (µs for each step). The variants replace `sqrt` and `div` in the Coulomb kernel with an `f32` estimate and Newton steps.

<div align="center">

| Variant | Relative error | P-core | E-core |
|---|---|---|---|
| `vsqrtpd` and `vdivpd` (now) | 1e-16 | 2039 | 4555 |
| `f32` `sqrt` and `div`, 2 Newton steps | 1e-16 | 2744 | 5236 |
| `vrsqrtps` and `vrcpps` estimate, 3 Newton steps | 1e-16 | 2833 | 5432 |
| Estimate, 2 Newton steps | 1e-13 | 2561 | 4754 |
| Estimate, no Newton step (time only) | 3e-4 | 2081 | 3574 |

</div>

- With the accuracy of `f64`, all variants are slower.
- Without Newton steps, the time on the P-core is the same. Thus the units for `sqrt` and `div` are not the cause on the P-core. On the E-core, approximately 22 % of the time is in these units.
- PME was 27 % of the `f64` SPC/E step on one thread, and the threads did not divide it.

#### cluster-f64 on all threads

Changes in `run_nve_parallel` of `cluster-f64`:

- PME on all threads, as in `cluster-f32`: spread into a grid for each thread, three FFT passes in slabs along `X` and `Y`, then the gather of the forces for each cluster. The FFTs are scalar `f64` FFTs, not 4-wide.
- Also on all threads: the pairs in each cluster, the exclusion tiles, the bonds, the angles and the PME exclusion corrections. SETTLE of the positions and velocities, and the outer pair list, are also on all threads.
- Thread 0 only: the kick and drift, the sum of the forces of the threads, and the sort of the atoms into clusters. With 4 threads, these parts are 6 % of the SPC/E step (Core Ultra 7 258V, version with timers).

Same results:

- 1 thread: bit-identical to `0dcc1a9` (LJ, SPC/E and SPC/Fw, 200 steps).
- 2, 3 and 4 threads: the same energies as 1 thread in the output (200 steps). After 200 steps, the difference of the positions is 1e-7 nm, as with `0dcc1a9` on 4 threads. The threads add the forces in a different order.

4 threads, time for each step in µs, best of 3 (protocol of [`tools/speed_bench.py`](tools/speed_bench.py)):

<div align="center">

| CPU | System | f64, before | f64, after | Before / after | f64, after, 1 thread / 4 threads | GROMACS double | f64, after / GROMACS double | Control: f32, after / before |
|---|---|---|---|---|---|---|---|---|
| Core Ultra 7 258V | LJ | 228 | 183 | 1.24 | 2.33 | 217 | 0.84 | 1.09 |
| Core Ultra 7 258V | SPC/E | 2 143 | 1 215 | 1.76 | 2.57 | 1 085 | 1.12 | 1.03 |
| Core Ultra 7 258V | SPC/Fw | 1 900 | 1 061 | 1.79 | 2.64 | 1 084 | 0.98 | 1.04 |
| Core Ultra 9 275HX | LJ | 195 | 157 | 1.24 | 2.47 | 198 | 0.80 | 1.06 |
| Core Ultra 9 275HX | SPC/E | 1 690 | 992 | 1.70 | 2.98 | 912 | 1.09 | 1.06 |
| Core Ultra 9 275HX | SPC/Fw | 1 526 | 871 | 1.75 | 3.10 | 942 | 0.92 | 1.05 |
| Core i5-12600K | LJ | 193 | 166 | 1.16 | 2.72 | 194 | 0.86 | 1.15 |
| Core i5-12600K | SPC/E | 2 116 | 1 222 | 1.73 | 2.99 | 961 | 1.27 | 1.13 |
| Core i5-12600K | SPC/Fw | 1 892 | 1 168 | 1.62 | 2.87 | 968 | 1.21 | 1.17 |

</div>

- Before: the values of the speed tables before this change. After the change: the same computers and states, measured in one series. The speed tables above give these values.
- Control: `cluster-f32` has no change, but it is 3 % to 9 % slower in this series (Core i5-12600K: 13 % to 17 %, a load of approximately 10 from other users). Thus the values "after" can be a little slow.
- With 4 threads, `cluster-f64` is 1.6 to 1.8 times faster for water and 1.2 times faster for LJ. For water, it is within 0.92 to 1.12 times the time of GROMACS double on the Core Ultra CPUs.

#### cluster-f64: FFT lines in 4 lanes

The PME FFTs of `cluster-f64` (`PmeGridF64` in [`md/src/pme.rt`](../../md/src/pme.rt)) transform 4 grid lines at the same time, one line in each `f64` lane of an AVX2 vector. The steps of each lane are the same multiplications, additions and subtractions as in the scalar FFT, with no fused multiply-add. Thus the forces do not change:

- A unit test compares the 4-lane FFT with the scalar FFT, bit for bit, for 20 grid sizes from 2 to 100, in the two directions.
- `md_sim` before and after the change, `--deterministic yes`: the same final states and energy rows, bit for bit (SPC/E and SPC/Fw, 300 steps, 1 and 2 threads; grids 30, 36 and 40, 100 steps). Thus the force and drift results of `cluster-f64` in this README are also the results of the new code.

Core Ultra 9 285, time for each step in µs, best of 3 ([`tools/f64fft_bench.py`](tools/f64fft_bench.py); cut-off 1.0 nm, grid spacing 0.12 nm; the two binaries one after the other, with the same states):

<div align="center">

| System | Atoms | Threads | f64, before | f64, 4-lane FFT | Before / after | GROMACS double | f64, 4-lane FFT / GROMACS double |
|---|---|---|---|---|---|---|---|
| SPC/E | 3 000 | 1 | 2 729 | 2 350 | 1.16 | 2 414 | 0.97 |
| SPC/E | 3 000 | 4 | 984 | 786 | 1.25 | 882 | 0.89 |
| SPC/E | 24 000 | 1 | 22 874 | 19 670 | 1.16 | 18 817 | 1.05 |
| SPC/E | 24 000 | 4 | 7 428 | 6 412 | 1.16 | 5 638 | 1.14 |
| SPC/E | 81 000 | 1 | 85 099 | 74 527 | 1.14 | 65 257 | 1.14 |
| SPC/E | 81 000 | 4 | 28 517 | 25 429 | 1.12 | 19 731 | 1.29 |
| SPC/Fw | 3 000 | 1 | 2 480 | 2 092 | 1.19 | 2 422 | 0.86 |
| SPC/Fw | 3 000 | 4 | 805 | 647 | 1.24 | 894 | 0.72 |
| SPC/Fw | 24 000 | 1 | 20 269 | 17 001 | 1.19 | 18 799 | 0.90 |
| SPC/Fw | 24 000 | 4 | 6 095 | 5 140 | 1.19 | 5 651 | 0.91 |
| SPC/Fw | 81 000 | 1 | 74 772 | 64 252 | 1.16 | 64 962 | 0.99 |
| SPC/Fw | 81 000 | 4 | 23 813 | 20 625 | 1.15 | 19 726 | 1.05 |

</div>

- The 4-lane FFT makes the step 11 % to 20 % faster.
- SPC/Fw: `cluster-f64` is faster than GROMACS double at 3 000 and 24 000 atoms, and at most 5 % slower at 81 000 atoms.
- SPC/E with 24 000 atoms and more: GROMACS double is faster, by up to 1.29 times (81 000 atoms, 4 threads). At 81 000 atoms and 4 threads, `cluster-f64` needs 4 804 µs more for SPC/E than for SPC/Fw, but GROMACS double needs the same time for the two models. The grids are the same, thus this difference is not in the FFT. A test with 300 steps gives the cause: SPC/E at 0.5 fs takes away 63 % of the difference. A step of 2 fs needs more pair-list work than a step of 0.5 fs (25 against 7 new outer lists, 74 against 20 new inner lists). The other 37 % comes from the model, for example SETTLE in `f64`. GROMACS double makes a new list every 10 steps for the two models.

### Core Ultra 9 285 and RTX 5070

The tests on this computer ran as SLURM jobs with the full computer (`--exclusive`). CPU sets: one thread on each P-core (cores 0 to 7).

<div align="center">

![Speed of the engines, Core Ultra 9 285](figures/speed_285_cpu.png)

</div>

**Figure 9.** CPU engines, Core Ultra 9 285: (a) LJ, 4000 atoms; (b) SPC/E, 1000 molecules, 2 fs; (c) SPC/Fw, 1000 molecules, 0.5 fs. Rows with only a 1-thread time give the thread count. The `cluster-f64` row is from the code before the 4-lane FFT of `7690cc1`; that FFT makes the step 11 % to 20 % faster (see [cluster-f64: FFT lines in 4 lanes](#cluster-f64-fft-lines-in-4-lanes)).

<div align="center">

| Engine | LJ, 1 / 4 threads | SPC/E, 1 / 4 threads | SPC/Fw, 1 / 4 threads |
|---|---|---|---|
| rattle cluster-f32, f32 | 213 / 86.5 | 1 099 / 385 | 983 / 312 |
| rattle cluster-f32, --precision mixed | 218 / 87.6 | 1 116 / 395 | 982 / 311 |
| rattle cluster-f64, f64 | 334 / 154 | 2 706 / 924 | 2 473 / 802 |
| GROMACS 2026.3, mixed | 258 / 127 | 1 186 / 538 | 1 196 / 548 |
| GROMACS 2026.3, double | 465 / 193 | 2 419 / 890 | 2 421 / 883 |
| LAMMPS 2025, double | 1 329 / 441 | 6 358 / 2 976 | 5 209 / 2 376 |
| OpenMM 8.6.1 CPU, single | 1 236 / 523 | 5 154 / 2 092 | 4 826 / 1 948 |
| OpenMM 8.6.1 Reference, double | 23 664 (1 thread) | 60 010 (1 thread) | 61 447 (1 thread) |
| HOOMD-blue 7.2.2, double | 2 006 (1 thread) | 37 959 (1 thread) | 27 841 (1 thread) |
| ESPResSo 5.0.2, double | 4 742 / 1 596 | 30 579 / 69 083 | 21 359 / 7 932 |

</div>

<div align="center">

![Speed of the engines, RTX 5070](figures/speed_285_gpu.png)

</div>

**Figure 10.** GPU engines, RTX 5070: (a) LJ, 4000 atoms; (b) SPC/E, 1000 molecules, 2 fs; (c) SPC/Fw, 1000 molecules, 0.5 fs. OpenMM GPU platform: CUDA (OpenMM for CUDA 13.0, because of the driver).

<div align="center">

| Engine | LJ | SPC/E | SPC/Fw |
|---|---|---|---|
| rattle Vulkan, f32 | 24.7 | 50.2 | 47.9 |
| OpenMM 8.6.1, single | 55.9 | 74.1 | 72.4 |
| OpenMM 8.6.1, mixed | 57.0 | 86.8 | 74.7 |
| OpenMM 8.6.1, double | 573 | 2 554 | 2 551 |
| HOOMD-blue 7.2.2, double | 132 | 3 144 | 2 113 |

</div>

- HOOMD-blue GPU: the set-up of each run takes about 20 minutes on this GPU (compilation of the CUDA kernels by the driver). The table gives the time of the MD loop only.
- ESPResSo, SPC/E: 4 MPI ranks are slower than 1 rank on all computers (P3M).

### Scaling with system size

Core Ultra 7 258V and Arc 140V. LJ/cut: 4000, 32000 and 108000 atoms; SPC/E: 3000, 24000 and 81000 atoms (box side 1, 2 and 3 times; PME grid 32³, 64³ and 96³). Time of the MD loop only, best of 3. Tool: [`tools/scaling.py`](tools/scaling.py).

<div align="center">

![Time per step against system size](figures/speed_scaling.png)

</div>

**Figure 11.** Time per step for each 1000 atoms against the number of atoms, log scales: (a, b) 4 threads, GPU with 1 host thread; (c, d) 1 thread. Dashed lines and open markers: the second version of a program (GROMACS double, OpenMM Reference). The `cluster-f64` rows are from the code before the 4-lane FFT of `7690cc1`; that FFT makes the step 11 % to 20 % faster (see [cluster-f64: FFT lines in 4 lanes](#cluster-f64-fft-lines-in-4-lanes)).

Time per step in µs (not for each 1000 atoms):

<div align="center">

| Engine | Threads | LJ 4000 | LJ 32000 | LJ 108000 | SPC/E 3000 | SPC/E 24000 | SPC/E 81000 |
|---|---|---|---|---|---|---|---|
| rattle cluster-f32 | 1 | 290 | 2 254 | 7 654 | 1 428 | 13 265 | 49 391 |
| rattle cluster-f32 | 4 | 109 | 800 | 2 856 | 482 | 4 328 | 17 565 |
| rattle cluster-f64 | 1 | 458 | 3 822 | 13 233 | 3 418 | 28 849 | 105 684 |
| rattle cluster-f64 | 4 | 189 | 1 626 | 5 988 | 1 232 | 9 993 | 39 028 |
| rattle Vulkan, Arc 140V | GPU, 1 host thread | 48.0 | 239 | 751 | 190 | 1 345 | 4 070 |
| GROMACS mixed | 1 | 428 | 3 502 | 11 428 | 1 743 | 15 097 | 55 172 |
| GROMACS mixed | 4 | 176 | 1 148 | 3 553 | 656 | 5 684 | 20 416 |
| GROMACS double | 1 | 677 | 5 541 | 19 622 | 3 191 | 26 857 | 90 995 |
| GROMACS double | 4 | 264 | 1 804 | 6 351 | 1 196 | 8 752 | 29 839 |
| LAMMPS | 1 | 1 798 | 15 744 | 52 927 | 8 913 | 80 708 | 301 950 |
| LAMMPS | 4 | 541 | 4 405 | 14 850 | 3 983 | 36 130 | 124 586 |
| OpenMM CPU | 1 | 1 441 | 12 124 | 42 582 | 6 563 | 52 247 | 167 258 |
| OpenMM CPU | 4 | 626 | 4 700 | 16 282 | 2 712 | 19 019 | 57 870 |
| OpenMM Reference | 1 | 29 458 | 269 939 | 912 287 | 89 999 | 742 816 | 2 367 945 |
| HOOMD-blue CPU | 1 | 2 427 | 19 740 | 61 103 | 79 148 | 711 346 | 2 361 043 |
| ESPResSo | 1 | 5 645 | 47 227 | 158 451 | 36 592 | 368 832 | 1 602 705 |
| ESPResSo | 4 | 2 085 | 16 507 | 53 675 | 119 281 | 515 826 | 1 120 450 |

</div>

- rattle cluster-f64: the step on all threads (see [cluster-f64 on all threads](#cluster-f64-on-all-threads)), measured again with new start states from the same protocol. Control: cluster-f32 in the same series took 0.89 to 1.08 times the time in the table.

### GPU engines on NVIDIA GPUs: GROMACS, OpenMM and LAMMPS

> The rattle times in this section are from an earlier version. For a later version, and for GROMACS with more CPU threads, see [`../gromacs`](../gromacs/README.md).

Tool: [`tools/gpu_bench.py`](tools/gpu_bench.py). All engines use the same start states (1×, 2× and 3× the box in each direction) and the same cut-offs: LJ 2.5 σ with potential shift; water 0.9 nm. PME grids are 32³, 64³ and 96³, with α = 3.4705 nm⁻¹. All runs are NVE, with one host thread on one P-core. The time is for the MD loop only, best of 3.

<div align="center">

| Engine | Version and build | Precision | Settings |
|---|---|---|---|
| rattle-md | Vulkan GPU engine | `f32` (SPC/E on the RTX 5090 Laptop GPU and the RTX 3060 Ti: SETTLE in `f64`) | as in the speed tables |
| GROMACS, md-vv | 2026.3, CUDA build, `GMX_SIMD=AVX2_256` | mixed (GROMACS has no double precision on GPUs) | `-nb gpu -pme gpu` (SPC/Fw also `-bonded gpu`), `-notunepme`; the update and the constraints stay on the CPU, because md-vv has no GPU update |
| GROMACS, md | 2026.3, CUDA build | mixed | leap-frog, `-update gpu`, CUDA graphs (`GMX_CUDA_GRAPH=1`) |
| OpenMM | 8.6.1, CUDA platform | single and mixed | – |
| LAMMPS KOKKOS | 22Jul2025, Kokkos 4.7.02, CUDA, cuFFT | double | `-k on g 1 -sf kk -pk kokkos neigh half newton on` |
| LAMMPS GPU package | 22Jul2025, CUDA, FFTW3 | mixed | `-sf gpu -pk gpu 1`; PPPM `diff ik` (`pppm/gpu` has no `diff ad`) |

</div>

- GROMACS pair list: `nstlist` 100 with `verlet-buffer-tolerance` 0.005 and dynamic pruning. This is the value that mdrun sets with a GPU, but not in NVE runs, thus the tool sets it. Rows "nstlist 10": the fixed 0.15 nm buffer of the CPU runs.
- GPU memory: the peak of the process tree, from `nvidia-smi` each 0.2 s. It includes the CUDA or Vulkan context.

<div align="center">

| Hardware | GPU | NVIDIA driver | CUDA of the GROMACS and LAMMPS builds | Status |
|---|---|---|---|---|
| 285 | RTX 5070, 12 GB | 580.196.07 | 13.0 | measured |
| 12600K | RTX 3060 Ti, 8 GB | 620.85.02 | 13.5 | measured |
| 275HX | RTX 5090 Laptop GPU, 24 GB | 620.85.02 | 13.5 | measured |

</div>

<div align="center">

![GPU engines against system size](figures/gpu_compare.png)

</div>

**Figure 12.** Time per MD step of the GPU engines against the number of atoms, log scales: (a, b) RTX 5090 Laptop GPU; (c, d) RTX 5070; (e, f) RTX 3060 Ti. (a, c, e) LJ; (b, d, f) SPC/E. Solid and dashed lines of one colour: two versions of one program. GROMACS rows with nstlist 10: see the tables.

rattle Vulkan rows: RTX 5070, LJ and SPC/Fw at `b70326f` and SPC/E at `d45bca0` (Figure 12 shows `b70326f` for the three systems); RTX 5090 Laptop GPU and RTX 3060 Ti at `36a400a`. All other rows: the same programs on each GPU.

Time per step (µs), RTX 5090 Laptop GPU (host: Core Ultra 9 275HX):

<div align="center">

| Engine | LJ 4 000 | LJ 32 000 | LJ 108 000 | SPC/E 3 000 | SPC/E 24 000 | SPC/E 81 000 | SPC/Fw 3 000 |
|---|---|---|---|---|---|---|---|
| rattle Vulkan, f32 | 14.5 | 42.8 | 121 | 73.0 | 230 | 628 | 49.6 |
| GROMACS mixed, md-vv | 90.2 | 399 | 815 | 304 | 704 | 1 554 | 109 |
| GROMACS mixed, md, update on GPU | 30.2 | 119 | 360 | 48.8 | 237 | 957 | 41.4 |
| GROMACS mixed, md-vv, nstlist 10 | 87.3 | 942 | 4 177 | 241 | 2 772 | 7 605 | 155 |
| GROMACS mixed, md, update on GPU, nstlist 10 | 52.3 | 656 | 3 392 | 164 | 1 052 | 1 548 | 98.2 |
| OpenMM single | 50.9 | 99.1 | 306 | 68.0 | 143 | 381 | 54.8 |
| OpenMM mixed | 54.1 | 103 | 312 | 69.2 | 313 | 420 | 53.1 |
| LAMMPS KOKKOS, double | 249 | 623 | 1 111 | 2 120 | 4 477 | 8 557 | 2 023 |
| LAMMPS GPU package, mixed | 200 | 1 522 | 2 774 | 6 038 | 30 797 | 84 382 | 3 573 |

</div>

Time per step (µs), RTX 5070:

<div align="center">

| Engine | LJ 4 000 | LJ 32 000 | LJ 108 000 | SPC/E 3 000 | SPC/E 24 000 | SPC/E 81 000 | SPC/Fw 3 000 |
|---|---|---|---|---|---|---|---|
| rattle Vulkan, f32 | 24.7 | 56.5 | 155 | 50.2 | 182 | 549 | 47.9 |
| GROMACS mixed, md-vv | 56.8 | 222 | 713 | 127 | 409 | 1 304 | 85.7 |
| GROMACS mixed, md, update on GPU | 24.6 | 93.7 | 268 | 40.3 | 150 | 588 | 37.6 |
| GROMACS mixed, md-vv, nstlist 10 | 81.0 | 413 | 1 390 | 174 | 756 | 2 347 | 137 |
| GROMACS mixed, md, update on GPU, nstlist 10 | 50.7 | 286 | 976 | 91.6 | 489 | 1 555 | 90.8 |
| OpenMM single | 55.8 | 90.5 | 224 | 74.1 | 166 | 442 | 72.5 |
| OpenMM mixed | 57.1 | 99.2 | 244 | 86.7 | 185 | 505 | 74.7 |
| LAMMPS KOKKOS, double | 198 | 495 | 1 380 | 1 724 | 4 093 | 12 033 | 1 374 |
| LAMMPS GPU package, mixed | 114 | 634 | 2 212 | 1 618 | 16 894 | 65 536 | 1 462 |

</div>

Time per step (µs), RTX 3060 Ti:

<div align="center">

| Engine | LJ 4 000 | LJ 32 000 | LJ 108 000 | SPC/E 3 000 | SPC/E 24 000 | SPC/E 81 000 | SPC/Fw 3 000 |
|---|---|---|---|---|---|---|---|
| rattle Vulkan, f32 | 17.0 | 79.2 | 229 | 96.0 | 440 | 1 535 | 63.4 |
| GROMACS mixed, md-vv | 67.2 | 310 | 1 020 | 115 | 551 | 1 879 | 88.9 |
| GROMACS mixed, md, update on GPU | 30.3 | 156 | 485 | 55.9 | 269 | 1 167 | 51.6 |
| GROMACS mixed, md-vv, nstlist 10 | 95.2 | 545 | 1 891 | 176 | 979 | 3 263 | 157 |
| GROMACS mixed, md, update on GPU, nstlist 10 | 63.7 | 387 | 1 349 | 120 | 707 | 2 252 | 118 |
| OpenMM single | 70.7 | 142 | 475 | 92.5 | 288 | 1 066 | 90.5 |
| OpenMM mixed | 71.9 | 160 | 515 | 103 | 326 | 1 175 | 92.7 |
| LAMMPS KOKKOS, double | 263 | 887 | 2 670 | 2 162 | 8 176 | 28 979 | 1 776 |
| LAMMPS GPU package, mixed | 132 | 806 | 2 815 | 2 206 | 22 200 | 88 133 | 1 969 |

</div>

- LJ: rattle Vulkan is the fastest engine on the three GPUs, but on the RTX 5070 at 4000 atoms GROMACS md with the update on the GPU has the same time. In the other cases, rattle is 1.7 to 3.0 times faster than GROMACS md. At 108 000 atoms it is 1.4 to 2.5 times faster than OpenMM single.
- The LJ rows of rattle on the RTX 5090 Laptop GPU and the RTX 3060 Ti are from `36a400a`. That code makes a new pair list every 10 steps, and the list is not always complete (see [Exact pair list from the displacements](#exact-pair-list-from-the-displacements)). The LJ row on the RTX 5070 has the exact list, which needs more time.
- SPC/E, 3000 atoms: GROMACS md with the update on the GPU is the fastest engine: 49 µs (RTX 5090 Laptop), 40 µs (RTX 5070) and 56 µs (RTX 3060 Ti). rattle Vulkan: 73, 50 and 96 µs.
- SPC/E, 81 000 atoms: OpenMM single is the fastest engine: 381 µs (RTX 5090 Laptop), 442 µs (RTX 5070) and 1066 µs (RTX 3060 Ti). GROMACS md: 957, 588 and 1167 µs. rattle Vulkan: 628, 549 and 1535 µs. The SPC/E times of rattle on the RTX 5070 are with the [constraints in `f32`](#constraints-of-rigid-water-in-f32). The figures and the other two GPUs show the code before this change.
- GROMACS md-vv is 1.6 to 6.2 times slower than GROMACS md with the update on the GPU. With md-vv, the CPU does the update and the constraints in each step.
- GROMACS with `nstlist` 10 (the fixed buffer of the CPU runs) is up to 9.4 times slower than with `nstlist` 100 (md with the update on the GPU: 1.6 to 9.4 times).
- RTX 5090 Laptop GPU: the GROMACS times are less regular than on the two desktop GPUs (for example md-vv with `nstlist` 10 is faster than with `nstlist` 100 for LJ, 4 000 atoms). A possible cause: the clock of a laptop GPU can be different from run to run.
- LAMMPS: water is 8.9 to 130 times slower than GROMACS md. We did not profile the LAMMPS GPU runs.

Peak memory (MB) of the process, SPC/E: host memory / GPU memory. RTX 5090 Laptop GPU:

<div align="center">

| Engine | 3 000 atoms: host / GPU | 24 000 atoms: host / GPU | 81 000 atoms: host / GPU |
|---|---|---|---|
| rattle Vulkan, f32 | 86 / 18 | 97 / 40 | 127 / 100 |
| GROMACS mixed, md-vv | 242 / 272 | 254 / 282 | 282 / 312 |
| GROMACS mixed, md, update on GPU | 243 / 276 | 254 / 286 | 286 / 318 |
| OpenMM single | 537 / 468 | 527 / 290 | 544 / 312 |
| OpenMM mixed | 541 / 290 | 525 / 280 | 547 / 478 |
| LAMMPS KOKKOS, double | 380 / 348 | 430 / 480 | 508 / 716 |
| LAMMPS GPU package, mixed | 208 / 280 | 286 / 430 | 478 / 824 |

</div>

RTX 5070:

<div align="center">

| Engine | 3 000 atoms: host / GPU | 24 000 atoms: host / GPU | 81 000 atoms: host / GPU |
|---|---|---|---|
| rattle Vulkan, f32 | 157 / 20 | 182 / 41 | 240 / 99 |
| GROMACS mixed, md-vv | 172 / 180 | 184 / 190 | 219 / 220 |
| GROMACS mixed, md, update on GPU | 173 / 172 | 184 / 194 | 212 / 226 |
| OpenMM single | 282 / 198 | 290 / 188 | 318 / 230 |
| OpenMM mixed | 282 / 176 | 290 / 192 | 322 / 232 |
| LAMMPS KOKKOS, double | 254 / 222 | 313 / 352 | 401 / 584 |
| LAMMPS GPU package, mixed | 135 / 188 | 213 / 338 | 401 / 732 |

</div>

RTX 3060 Ti:

<div align="center">

| Engine | 3 000 atoms: host / GPU | 24 000 atoms: host / GPU | 81 000 atoms: host / GPU |
|---|---|---|---|
| rattle Vulkan, f32 | 124 / 10 | 134 / 32 | 165 / 92 |
| GROMACS mixed, md-vv | 253 / 148 | 266 / 158 | 294 / 188 |
| GROMACS mixed, md, update on GPU | 254 / 150 | 266 / 160 | 291 / 192 |
| OpenMM single | 532 / 144 | 540 / 158 | 570 / 246 |
| OpenMM mixed | 532 / 146 | 540 / 248 | 573 / 200 |
| LAMMPS KOKKOS, double | 366 / 184 | 416 / 312 | 495 / 552 |
| LAMMPS GPU package, mixed | 214 / 158 | 291 / 308 | 486 / 702 |

</div>

- rattle Vulkan uses the smallest host memory and the smallest GPU memory at all sizes. The other engines use 140 to 470 MB of GPU memory at 3000 atoms, most of it for the CUDA context.
- The GPU value comes from samples. A short peak can fall between two samples (for example OpenMM mixed on the RTX 3060 Ti: 248 MB at 24 000 atoms, 200 MB at 81 000 atoms).

Drift of GROMACS on the GPU: md-vv, `-nb gpu -pme gpu`, SPC/E, 2 fs, 199 ps, the `.mdp` file of the CPU runs, RTX 5070. The slope is −3.9e-5 ± 1.6e-5 kJ/mol/ps per atom, with D = 0.39 (kJ/mol)²/ps. GROMACS mixed on the CPU gives −3.99e-5 ± 0.02e-5 (Figure 14). Thus GROMACS on the GPU has the same drift as GROMACS on the CPU.

### gamdpy CUDA on LJ/cut and LJ/spline (RTX 5070)

Time per step in µs (best of 3) and peak GPU memory on the RTX 5070 (`Core Ultra 9 285`, one host thread), from the same equilibrated states ($\rho^{\ast} = 0.7$, $T^{\ast} = 2.0$, $\Delta t^{\ast} = 0.005$, NVE). Step-0 potential energies agree to `< 1e-7` relative across all six systems. Tool: [`tools/gamdpy_bench.py`](tools/gamdpy_bench.py). Data: [`gpu/285_gamdpy_lj.jsonl`](gpu/285_gamdpy_lj.jsonl).

<div align="center">

| System | rattle `md_gpu` (µs) | `gamdpy` CUDA (µs) | `gamdpy` / rattle | GPU memory: rattle / `gamdpy` (MiB) |
|---|---:|---:|---:|---|
| LJ/cut ($r_c = 2.5$), 4 000 atoms | **22.7** | 53.3 | 2.35 | 22 / 218 |
| LJ/cut ($r_c = 2.5$), 32 000 atoms | **56.8** | 190.9 | 3.36 | 55 / 546 |
| LJ/cut ($r_c = 2.5$), 108 000 atoms | **157.5** | 512.8 | 3.26 | 139 / 1438 |
| LJ/spline, 4 000 atoms | **17.2** | 43.1 | 2.50 | 21 / 182 |
| LJ/spline, 32 000 atoms | **37.7** | 135.6 | 3.59 | 47 / 270 |
| LJ/spline, 108 000 atoms | **83.2** | 272.0 | 3.27 | 103 / 514 |

</div>

- On the RTX 5070, rattle `md_gpu` (Vulkan) is 2.35 to 3.59 times faster than `gamdpy` (Numba-CUDA) and uses 5.0 to 10.3 times less GPU memory (and 2.0 to 3.6 times less host RAM).

### GROMACS SYCL on the Arc 140V

Core Ultra 7 258V, one host thread, `tools/gpu_bench.py` with the same settings as above. GROMACS 2026.3, SYCL build: oneAPI 2026.3, MKL FFT, `GMX_GPU_NB_CLUSTER_SIZE=8` and `GMX_GPU_NB_NUM_CLUSTER_PER_CELL_X=1` (the values of the GROMACS manual for this GPU), Intel compute-runtime 26.44.40734.8. Forces at step 0 or 200 against the GROMACS CPU build: relative RMS difference 1.6e-6 to 3.1e-6.

Time per step (µs), best of 3:

<div align="center">

| Engine | LJ 4 000 | LJ 32 000 | LJ 108 000 | SPC/E 3 000 | SPC/E 24 000 (\*) | SPC/E 81 000 (\*) | SPC/Fw 3 000 |
|---|---|---|---|---|---|---|---|
| rattle Vulkan, f32 | 50.4 | 325 | 1 120 | 210 | 1 189 | 3 783 | 186 |
| GROMACS mixed, md-vv | 123 | 471 | 1 508 | 435 | 1 509 | 3 898 | 384 |
| GROMACS mixed, md, update on GPU | 92.6 | 393 | 1 222 | 237 | 928 | 3 615 | 214 |
| GROMACS mixed, md-vv, nstlist 10 | 132 | 648 | 2 155 | 566 | – | – | 488 |
| GROMACS mixed, md, update on GPU, nstlist 10 | 114 | 592 | 1 876 | 296 | – | – | 300 |

</div>

(\*) GROMACS with [`tools/gromacs-sycl-pme.patch`](tools/gromacs-sycl-pme.patch). The usual build stops there with `UR_RESULT_ERROR_DEVICE_LOST`. GROMACS uses other PME spread and gather kernels for more than 23 000 atoms, and these kernels fail on this GPU and driver. The patch changes only this limit. The rows with `nstlist` 10 were not measured with the patch.

rattle and GROMACS md one after the other, 5 times, median (µs):

<div align="center">

| System | rattle Vulkan | GROMACS md | GROMACS / rattle |
|---|---|---|---|
| SPC/E 3 000 | 206 | 242 | 1.18 |
| SPC/Fw 3 000 | 193 | 221 | 1.15 |
| SPC/E 81 000 | 3 941 | 3 626 | 0.92 |

</div>

- rattle is the fastest engine for LJ at the three sizes, and for the two small water systems. For LJ, GROMACS md needs 1.8, 1.2 and 1.1 times the time of rattle.
- GROMACS md is faster for large water systems: 22 % less time at 24 000 atoms, and 8 % less at 81 000 atoms.
- GROMACS md-vv is slower than rattle in all systems except SPC/E with 81 000 atoms, where the two are almost equal.
- The rattle times for LJ are longer than in [Scaling with system size](#scaling-with-system-size). Those times are from before the exact pair list.
- CUDA graphs have no equivalent in this build. OpenMM fails on this GPU (see Figure 2).

### GPU step profile, RTX 5070

Tool: `md_gpu --profile` and `--profile-split` ([`gpu/src/main.rs`](../../gpu/src/main.rs)). A Vulkan timestamp goes after each pass of the step. With `--profile-split`, a barrier also goes between two passes that can run concurrently, thus each pass has a time. These barriers add about 4 µs each. The values are means of 1000 steps after the start state. The pair-list parts are the time of each rebuild (every 10 steps), divided by 10. "Host, gaps": the wall time minus the sum of the GPU parts. Systems: as in the GPU comparison above (cut-off 0.9 nm, PME grids 32³, 64³ and 96³). Files: [`gpu_profile/285/`](gpu_profile/285/), [`tools/gpu_profile_import.py`](tools/gpu_profile_import.py).

The profile has no cost when it is off. The binary of `36a400a` and the binary with the profile code, without `--profile`, best of 3: LJ 4 000 atoms 17.95 and 17.88 µs per step; SPC/E 3 000 atoms 80.39 and 80.37 µs per step.

<div align="center">

![GPU step profile, RTX 5070](figures/gpu_profile_285.png)

</div>

**Figure 13.** Time of each part of one MD step of rattle Vulkan, RTX 5070, with `--profile-split`: `7690cc1` ("before") and `b70326f` ("after"). (a) 3 000 atoms; (b) 24 000 atoms; (c) 81 000 atoms. The number at the end of each bar is the wall time per step.

Time of each part (µs per step):

<div align="center">

| System | Atoms | Code | Pair forces | Pair list | Water pack, PME spread | FFT | PME gather | Bonds, exclusions | Integration, SETTLE | Host, gaps | Sum |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SPC/E | 3 000 | `36a400a` | 18.4 | 3.3 | 11.9 | 22.5 | 4.5 | 4.1 | 28.5 | 1.4 | 94.7 |
| SPC/E | 3 000 | `7690cc1` | 16.4 | 3.3 | 11.8 | 22.5 | 4.5 | 4.1 | 28.5 | 1.3 | 92.5 |
| SPC/E | 3 000 | `b70326f` | 16.4 | 3.4 | 12.3 | 20.5 | 4.1 | 4.1 | 18.4 | 1.4 | 80.5 |
| SPC/Fw | 3 000 | `36a400a` | 18.0 | 3.3 | 10.4 | 22.5 | 4.4 | 4.1 | 2.3 | 1.2 | 66.2 |
| SPC/Fw | 3 000 | `7690cc1` | 18.2 | 3.3 | 10.4 | 22.4 | 4.4 | 4.1 | 2.3 | 1.2 | 66.3 |
| SPC/Fw | 3 000 | `b70326f` | 16.4 | 1.9 | 12.3 | 20.2 | 4.2 | 4.5 | 2.1 | 1.0 | 62.7 |
| SPC/E | 24 000 | `36a400a` | 92.0 | 21.0 | 34.2 | 47.5 | 13.1 | 4.1 | 49.3 | 4.9 | 266 |
| SPC/E | 24 000 | `7690cc1` | 84.1 | 14.4 | 34.2 | 47.6 | 12.9 | 4.1 | 49.3 | 2.5 | 249 |
| SPC/E | 24 000 | `b70326f` | 78.3 | 25.8 | 34.8 | 41.2 | 12.5 | 4.1 | 30.7 | 2.6 | 230 |
| SPC/Fw | 24 000 | `36a400a` | 90.9 | 21.2 | 34.1 | 45.0 | 12.3 | 4.1 | 3.1 | 2.3 | 213 |
| SPC/Fw | 24 000 | `7690cc1` | 91.6 | 21.1 | 34.1 | 45.2 | 12.3 | 4.1 | 4.1 | 2.3 | 215 |
| SPC/Fw | 24 000 | `b70326f` | 79.9 | 12.8 | 34.8 | 40.9 | 12.3 | 5.1 | 3.9 | 2.3 | 192 |
| SPC/E | 81 000 | `36a400a` | 292 | 56.0 | 104 | 113 | 40.9 | 8.2 | 112 | 5.4 | 732 |
| SPC/E | 81 000 | `7690cc1` | 264 | 52.2 | 104 | 112 | 40.8 | 8.2 | 112 | 5.0 | 697 |
| SPC/E | 81 000 | `b70326f` | 242 | 54.0 | 106 | 107 | 39.1 | 6.2 | 73.7 | 5.1 | 633 |
| SPC/Fw | 81 000 | `36a400a` | 290 | 55.7 | 103 | 107 | 38.9 | 6.3 | 5.1 | 4.8 | 611 |
| SPC/Fw | 81 000 | `7690cc1` | 290 | 55.9 | 103 | 107 | 38.9 | 6.3 | 6.1 | 5.0 | 613 |
| SPC/Fw | 81 000 | `b70326f` | 247 | 26.2 | 104 | 106 | 38.9 | 7.2 | 4.6 | 5.3 | 538 |

</div>

- SPC/E, 81 000 atoms, `36a400a`: the pair forces are 40 % of the step. The PME parts (spread, 5 FFT passes, gather) are 35 %. SETTLE and the integration are 15 %.
- At 3 000 atoms, each pass needs at least about 4 µs, also with little work. Thus the 5 FFT passes of `7690cc1` need 22 µs at 3 000 atoms.
- Cost of the pair forces for each pair in the cut-off: LJ (108 000 atoms) about 10 ps; water (81 000 atoms) about 12 ps for each site pair. Thus the Coulomb term is not the largest cost, and a faster `erfc` does not help much. Of the site pairs that the kernel of `36a400a` calculates, only 48 % are in the cut-off.

Changes that we tested. GPU sum of the profile, `--profile` (not split), µs per step:

<div align="center">

| Code | SPC/E, 3 000 | SPC/E, 81 000 | SPC/Fw, 3 000 | SPC/Fw, 81 000 | Result |
|---|---|---|---|---|---|
| v0 | 81.8 | 711 | 54.9 | 596 | start: `36a400a` |
| v1: `f32` SETTLE, one pass for the half-step velocity integration, the drift and SETTLE | 61.0 | 615 | 54.8 | 596 | drift test fails (see below) |
| v2: v1 + spread order: one site of adjacent molecules in each warp | 61.0 | 623 | 54.8 | 605 | slower: not used |
| v3: v2 + water pair list: cut-off + 2 d_OH + 0.005 nm (was cut-off + 0.25 nm) | 58.9 | 590 | 54.8 | 605 | the shorter pair-list distance: used, with the `f64` SETTLE of v0 |
| v4: v3 + pair forces in 4 parts, each part at the same time as one FFT pass | 86.2 | 617 | 80.5 | 632 | slower: not used |

</div>

Pair forces in parts (v4): the time per step without the profile, best of 3 (µs):

<div align="center">

| System | Atoms | v3 | v4, 1 part | v4, 2 parts | v4, 4 parts |
|---|---|---|---|---|---|
| SPC/E | 3 000 | 58.8 | 58.7 | 66.9 | 82.3 |
| SPC/E | 24 000 | 191 | 191 | 192 | 200 |
| SPC/E | 81 000 | 592 | 593 | 600 | 618 |
| SPC/Fw | 3 000 | 54.5 | 54.5 | 60.8 | 79.2 |
| SPC/Fw | 24 000 | 197 | 197 | 199 | 207 |
| SPC/Fw | 81 000 | 607 | 608 | 616 | 635 |

</div>

- v1 makes SPC/E 13 % to 25 % faster, but the energy is not conserved. SPC/E, 10 ns, 2 fs, RTX 5070: slope +4.37e-5 ± 1.8e-5 kJ/mol/ps per atom (v3), against -1.19e-7 ± 8.7e-8 (v0). Tests of 200 ps on the Arc 140V show the cause: the `f32` values of the masses in the center of mass of SETTLE. Small changes to this formula give slopes from −6e-5 to +4e-5 kJ/mol/ps per atom. Only SETTLE in `f64` gives no drift. Thus SETTLE stayed in `f64`. A later version uses [different formulas in `f32`](#constraints-of-rigid-water-in-f32) and has no drift.
- v2: the spread is 8 µs slower at 81 000 atoms.
- v3: for rigid water, a site pair in the cut-off has an oxygen-oxygen distance less than cut-off + 2 d_OH. Thus the list does not need cut-off + 0.25 nm, and the kernel calculates fewer molecule pairs.
- v4: each barrier also synchronizes the parts of the pair forces. Thus more parts are slower.

`7690cc1` (v0 with the pair list of v3): the time per step without the profile, best of 3 (µs):

<div align="center">

| System | Atoms | `36a400a` | `7690cc1` | `7690cc1` / `36a400a` |
|---|---|---|---|---|
| LJ | 4 000 | 18.3 | 18.2 | 0.995 |
| LJ | 108 000 | 112 | 113 | 1.006 |
| SPC/E | 3 000 | 80.3 | 78.3 | 0.975 |
| SPC/E | 24 000 | 243 | 230 | 0.943 |
| SPC/E | 81 000 | 716 | 681 | 0.950 |
| SPC/Fw | 3 000 | 54.5 | 54.5 | 1.000 |
| SPC/Fw | 24 000 | 195 | 195 | 1.000 |
| SPC/Fw | 81 000 | 599 | 600 | 1.000 |

</div>

- SPC/E is 2.5 % to 5.7 % faster. SPC/Fw and LJ do not use the new pair-list distance (flexible water keeps cut-off + 0.25 nm), and their times are the same.
- Forces at step 0 (`--validate`, against the CPU `f64` engine): relative RMS error 3.51e-6 (SPC/E) and 5.03e-6 (SPC/Fw), the same as `36a400a`.
- Drift, SPC/E, 10 ns, 2 fs: +4.67e-8 ± 9.9e-8 kJ/mol/ps per atom (`36a400a`: -1.19e-7 ± 8.7e-8). SPC/Fw does the same operations as `36a400a`: 2 ns, 0.5 fs, +1.67e-6 ± 1.5e-6.

#### SETTLE in one pass and FFT in 3 passes

Three changes after `7690cc1`. Time per step without the profile, best of 3 (µs), RTX 5070:

<div align="center">

| System | Atoms | `7690cc1` | + one SETTLE pass | + 3 FFT passes | + SETTLE values from the host | Last / `7690cc1` |
|---|---|---|---|---|---|---|
| SPC/E | 3 000 | 78.3 | 73.3 | 71.2 | 67.0 | 0.856 |
| SPC/E | 24 000 | 231 | 223 | 220 | 210 | 0.908 |
| SPC/E | 81 000 | 683 | 667 | 667 | 640 | 0.936 |
| SPC/Fw | 3 000 | 54.5 | 54.5 | 50.6 | 50.6 | 0.928 |
| SPC/Fw | 24 000 | 195 | 195 | 191 | 191 | 0.979 |
| SPC/Fw | 81 000 | 600 | 600 | 600 | 601 | 1.005 |
| LJ | 4 000 | 18.2 | 18.1 | 18.2 | 18.2 | 0.997 |
| LJ | 108 000 | 112 | 113 | 113 | 113 | 1.001 |

</div>

- One SETTLE pass: one compute pass does the SETTLE velocities of the step before, the half-step velocity integration, the drift and the SETTLE positions. Before, these were 3 passes. All SETTLE operations stay in `f64`. The last step of a run has one more pass for its velocities.
- 3 FFT passes: the FFT was already real-to-complex along the first axis, and the middle pass already had the influence function. The new shader [`pme_fft_plane.comp`](../../gpu/shaders/pme_fft_plane.comp) does the 3 middle passes in one pass, with one plane of the grid in shared memory. A plane of 64 × 64 values needs 32 KiB. A plane of 96 × 96 values needs 72 KiB, but the limit of the NVIDIA driver is 48 KiB. Thus the grid of 96³ (81 000 atoms) keeps 5 passes, and its time does not change.
- SETTLE values from the host: the inverse masses, the distances of the canonical triangle and the inverse determinant are the same for all molecules. Before, the shader calculated them for each molecule, with about 20 divisions in `f64`. `f64` operations are slow on this GPU. The SETTLE and integration part is 74 µs at 81 000 atoms, against 112 µs in `7690cc1`.
- Forces at step 0 (`--validate`, against the CPU `f64` engine): relative RMS error 3.51e-6 (SPC/E) and 5.03e-6 (SPC/Fw), the same as `7690cc1`.
- Drift: SPC/E, 10 ns, 2 fs: +9.4e-8 ± 1.2e-7 kJ/mol/ps per atom (`7690cc1`: +4.7e-8 ± 9.9e-8). SPC/Fw, 2 ns, 0.5 fs, with the 3 FFT passes: -4.8e-8 ± 1.5e-6 (before: +1.7e-6 ± 1.5e-6).
- RTX 3060 Ti and RTX 5090 Laptop GPU: not measured with these changes, because the GPUs had other jobs.

#### Constraints of rigid water in `f32`

SETTLE in `f64` needed 18.4 µs of the 66.5 µs of a step at 3 000 atoms. This time stays almost the same (16.4 µs) with 8 molecules in each workgroup. Thus the number of molecules is not the cause. The probable cause is the sequence of approximately 750 slow `f64` operations. The new pass needs 4.1 µs, the shortest time of all passes.

[`settle.comp`](../../gpu/shaders/settle.comp) now calculates the three constraint forces along the bonds with the Newton method (4 times for the positions, 1 time for the velocities):

- The equations contain only the bond vectors and their displacements in one step. These values are small. The largest error of a bond length is 1.4e-8 nm, but the rounding of the `f32` positions is 1.2e-7 nm.
- The formulas do not use the center of mass, which caused the drift of the first `f32` version.
- The two forces of a constraint are opposite, and the new position is always `r + dt v` with the new velocity.
- The GPU engine does not use `f64`. Thus it also operates on a GPU without `shaderFloat64`.

RTX 5070, time per step without the profile, best of 3 (µs):

<div align="center">

| System | Sites | `f64` SETTLE | `f32` constraints | Ratio |
|---|---|---|---|---|
| SPC/E, 299 K | 3 000 | 66.5 | 50.2 | 0.755 |
| SPC/E, 238 K | 3 000 | 66.4 | 50.1 | 0.754 |
| SPC/E | 24 000 | 205 | 182 | 0.886 |
| SPC/E | 81 000 | 604 | 549 | 0.909 |
| TIP4P/2005 | 4 000 | 66.9 | 51.0 | 0.761 |
| TIP4P/2005 | 32 000 | 207 | 183 | 0.885 |
| 2 mol/kg NaCl | 5 054 | 84.6 | 70.7 | 0.837 |
| 2 mol/kg NaCl | 40 432 | 383 | 361 | 0.943 |

</div>

Drift: NVE at 2 fs on the RTX 5070, 1 run for each row. The unit is 1e-7 kJ/mol/ps per atom with mass. The error is the random walk of the energy.

<div align="center">

| System | Constraints | Length | Slope |
|---|---|---|---|
| SPC/E | `f32` | 10 ns | +1.5 ± 1.0 |
| SPC/E | `f64` | 6 ns | +1.3 ± 1.1 |
| TIP4P/2005 | `f32` | 6 ns | +0.7 ± 1.4 |
| 2 mol/kg NaCl | `f32` | 4 ns | −0.7 ± 0.9 |

</div>

- No slope is larger than 1.6 times its error. The first `f32` version had a slope of +437 ± 180 in this unit.
- On the Arc 140V, the time does not change (SPC/E, 3 000 atoms: 203 µs before, 201 µs after).
- Smaller workgroups for SETTLE, the charge spread, the force gather and the exclusions: 3 % less time with the `f64` SETTLE, and no clear gain with the `f32` constraints. Not used.
- The queue for graphics and the queue for compute only give the same time.

#### Exact pair list from the displacements

Before, the GPU made a new pair list every 10 steps. Since `b70326f`, the GPU measures the displacement of each molecule (LJ: each atom) at each step. It makes a new list before an item moves more than half of the skin. Thus the list always contains all pairs in the cut-off. The host does not wait for the GPU. RTX 5070, time per step without the profile, best of 3 (µs):

<div align="center">

| System | Atoms | Before | `b70326f` | Ratio | Steps for each list | Pair list, before → `b70326f` | Pair forces, before → `b70326f` | Site pairs in the cut-off | OpenMM single |
|---|---|---|---|---|---|---|---|---|---|
| SPC/E | 3 000 | 67.0 | 66.6 | 0.994 | 14.9 | 3.4 → 3.4 | 16.4 → 16.4 | 53.8 → 57.9 % | 74.1 |
| SPC/E | 24 000 | 209 | 204 | 0.976 | 8.3 | 14.5 → 25.8 | 84.2 → 78.3 | 53.8 → 57.9 % | 166 |
| SPC/E | 81 000 | 639 | 600 | 0.939 | 7.6 | 52.3 → 54.0 | 262 → 242 | 53.8 → 57.9 % | 442 |
| SPC/Fw | 3 000 | 50.7 | 47.9 | 0.945 | 28.1 | 3.3 → 1.9 | 18.4 → 16.4 | 47.7 → 51.9 % | 72.5 |
| SPC/Fw | 24 000 | 191 | 172 | 0.900 | 16.8 | 21.2 → 12.8 | 92.1 → 79.9 | 47.7 → 51.9 % | – |
| SPC/Fw | 81 000 | 601 | 522 | 0.867 | 15.9 | 56.1 → 26.2 | 292 → 247 | 47.7 → 51.9 % | – |
| LJ | 4 000 | 18.2 | 24.8 | 1.361 | 8.0 | 5.2 → 8.7 | 10.1 → 10.2 | – | 55.8 |
| LJ | 32 000 | 44.9 | 56.6 | 1.261 | 5.9 | 18.7 → 28.8 | 18.4 → 20.3 | – | 90.5 |
| LJ | 108 000 | 112 | 159 | 1.419 | 5.8 | 47.2 → 79.2 | 51.2 → 57.2 | – | 224 |

</div>

"Before" is the last column of the table above. The times of the pair list and the pair forces come from `--profile-split`. "Site pairs in the cut-off": the part of the calculated site pairs that is in the cut-off.

- Test of the list: `md_gpu --check-list` compares the list with all pairs of the system. Result for LJ, SPC/E and SPC/Fw at the three sizes (40 to 200 steps, with boundary crossings): 0 missed pairs, 0 double pairs.
- LJ: the list of the code before was not exact. With 108 000 atoms, it missed 1 pair in 40 steps. The LJ atoms at T = 2 are fast, thus an exact list is necessary every 5 to 8 steps. This makes the step slower. The code before, with a new list every 5 steps, needs 159 µs at 108 000 atoms, the same as `b70326f`.
- The passes that make the list run concurrently with the PME passes and SETTLE. Thus a list check adds almost no time for water. LJ has no PME passes. There, the check and the new list come before the pair forces of the same step.
- The list center of a molecule is halfway between the oxygen atom and the midpoint of the hydrogen atoms. The distance from the center to the atoms is then 0.087 nm (oxygen atom as the center: 0.1 nm). Thus the list is shorter. The part of the site pairs in the cut-off depends on this distance, not on the order of the molecules.
- The GPU counts the steps in which an item moved too far, and the lists that are too small. If a count is not 0, the run stops with an error.
- Forces at step 0: relative RMS error 1.16e-5 (LJ), 3.51e-6 (SPC/E) and 5.03e-6 (SPC/Fw), the same as before.
- Drift: SPC/E, 10 ns, 2 fs: +8.1e-10 ± 1.4e-7 kJ/mol/ps per atom. SPC/Fw, 2 ns, 0.5 fs: +1.1e-6 ± 1.3e-6.
- Angle force of SPC/Fw: the function `acos` has a large error on the Arc 140V. The force error was 9.8e-5 there. The new code calculates the angle difference without `acos`, and the error is 5.0e-6.

Changes that we tested and did not use (81 000 atoms, LJ 108 000 atoms; µs per step for SPC/E, SPC/Fw and LJ):

- Two lists, with a pass that makes a short inner list from a long outer list: 643, 541 and 233. The prune pass needs about the same time as a new list.
- Cells along a Morton curve: 702, 582 and 355, against 692, 573 and 347 with cells by row in the same test. With cells by row, the build reads each row of cells as one block.
- A buffer for each item that depends on its speed: 627, 539 and 155. The items change their speed too fast, thus the number of new lists increases.
- An early test of the O–O distance was already in the water kernel. It now uses the list center.
- RTX 3060 Ti and RTX 5090 Laptop GPU: not measured with `b70326f`.

## Energy drift

### SPC/E, short runs, all engines

<div align="center">

![SPC/E drift, short runs](figures/drift_spce.png)

</div>

**Figure 14.** SPC/E, short NVE runs from the same start states: slope of the total energy per atom, 1 standard error.

Slope of the total energy per atom (kJ/mol/ps):

<div align="center">

| Engine and setting | Runs × length | Slope per atom | Standard error |
|---|---|---|---|
| rattle cluster-f32 (CPU) | 3 × 199 ps | −1.4e-7 | 7.0e-7 |
| rattle cluster-f64 (CPU) | 1 × 99 ps | −7.6e-7 | 1.5e-6 |
| rattle Vulkan GPU (Arc 140V) | 2 × 99 ps | +5.6e-7 | 7.6e-7 |
| rattle Vulkan GPU (RTX 5090) | 2 × 199 ps | +1.9e-6 | 1.5e-6 |
| OpenMM CPU single | 1 × 99 ps | −3.6e-7 | 1.1e-6 |
| GROMACS mixed, md-vv | 3 × 199 ps | −3.99e-5 | 2.4e-7 |
| GROMACS mixed, md-vv, GPU (`-nb gpu -pme gpu`, RTX 5070) | 1 × 199 ps | −3.9e-5 | 1.6e-5 |
| LAMMPS double, SHAKE 1e-8, PPPM `ik` | 1 × 99 ps | +4.8e-5 | 2.8e-5 |
| LAMMPS double, SHAKE 1e-8, PPPM `ad` | 1 × 50 ps | −0.6e-8 | 1.3e-6 |
| GROMACS mixed, leap-frog, default buffer | 1 × 199 ps | +1.49e-4 | 4.4e-5 |
| ESPResSo 5.0.2, RATTLE patch, P3M | 3 × 199 ps | +2.44e-5 | 5.2e-6 |

</div>

- GROMACS mixed, energy change per step: −2.4e-4 kJ/mol (2 fs) and −2.6e-4 kJ/mol (1 fs).

### SPC/E, long runs

<div align="center">

![SPC/E drift, long runs](figures/drift_long_spce.png)

</div>

**Figure 15.** SPC/E at 2 fs, long NVE runs: slope of the total energy per atom, 1 standard error. (a) All runs (GROMACS mixed, LAMMPS and OpenMM: the short runs of Figure 14). (b) The same data on a narrower axis; a triangle marks a value outside the axis. "patch": the patches of `eba3adf`; "test": test builds that are not in the repository.

Slope per atom (kJ/mol/ps). Standard error: the larger of the scatter between the runs and the random-walk value.

<div align="center">

| Engine and setting | Hardware | Runs × length | Slope per atom | Standard error |
|---|---|---|---|---|
| GROMACS double, md-vv | 12600K | 3 × 2 ns | −0.10e-6 | 0.27e-6 |
| HOOMD-blue GPU (double), rigid bodies | RTX 3060 Ti | 1 × 2 ns + 2 × 1 ns | +6.0e-6 | 1.9e-6 |
| rattle f64 CPU | 275HX | 3 × 2 ns | +0.02e-6 | 0.23e-6 |
| rattle f64 CPU | 12600K | 3 × 1 ns | +0.11e-6 | 0.24e-6 |
| rattle f64 CPU, step on all threads (4 threads) | 275HX | 3 × 2 ns | −0.02e-6 | 0.10e-6 |
| rattle f32 CPU, `e981d1c` | 275HX | 3 × 2 ns | +0.51e-6 | 0.18e-6 |
| rattle f32 CPU, `e981d1c` | 12600K | 3 × 1 ns | +0.49e-6 | 0.25e-6 |
| rattle f32 CPU + SETTLE time-step patch | 12600K | 3 × 2 ns | −0.65e-6 | 0.11e-6 |
| rattle f32 CPU + time-step patch + box-length patch | 275HX, 12600K | 3 × 2 ns | +0.06e-6 | 0.35e-6 |
| rattle f32 CPU + patches + positions in `f64` (test) | 12600K | 3 × 2 ns | +0.17e-6 | 0.19e-6 |
| rattle f32 CPU, `--precision mixed` | 275HX | 3 × 2 ns | +0.05e-6 | 0.12e-6 |
| rattle GPU, `e981d1c` | RTX 5090 | 1 × 10 ns | +3.65e-6 | 0.74e-6 |
| rattle GPU + wrap patch | RTX 5090 | 1 × 10 ns | +1.22e-6 | 0.19e-6 |
| rattle GPU + wrap patch + time-step patch | RTX 5090 | 1 × 10 ns | −0.03e-6 | 0.18e-6 |
| rattle GPU, `e981d1c` | RTX 3060 Ti | 1 × 5 ns | +2.05e-6 | 0.45e-6 |
| rattle GPU + wrap patch | RTX 3060 Ti | 1 × 5 ns | +1.02e-6 | 0.28e-6 |
| rattle GPU + wrap patch + time-step patch | RTX 3060 Ti | 1 × 5 ns | +0.26e-6 | 0.21e-6 |
| rattle GPU, `b23936f` | RTX 5090 | 1 × 10 ns | −0.09e-6 | 0.09e-6 |
| rattle GPU, `b23936f` | RTX 3060 Ti | 1 × 10 ns | −0.16e-6 | 0.10e-6 |

</div>

- rattle GPU on the RTX 5090, total energy change in 10 ns: `e981d1c` +116 kJ/mol (the rate increases with time); + wrap patch +36 kJ/mol (linear); + wrap and time-step patches: within 4 kJ/mol of the start.
- Random-walk coefficient D of the total energy ((kJ/mol)²/ps, lags of 2, 4 and 8 ps): rattle f32 1.1e-3; GROMACS double 3.4e-3 ± 0.6e-3; HOOMD-blue GPU 0.107 ± 0.008; ESPResSo (short runs) 0.42 ± 0.09.

### SPC/E, drift against the time step

<div align="center">

![Drift against the time step](figures/drift_vs_dt.png)

</div>

**Figure 16.** SPC/E (3000 atoms): drift of the total energy of the box against the time step. (a) CPU cluster engines. (b) GPU engine with the wrap and time-step patches, and the CPU engine with both patches. 1 standard error; a point without a whisker is one run. The points are moved a little to the side.

Slope of the total energy of the box (kJ/mol per ns):

<div align="center">

| Engine and setting | 0.5 fs | 1 fs | 2 fs | 2.5 fs | 3 fs |
|---|---|---|---|---|---|
| rattle f32 CPU, `e981d1c` | +7.0 ± 1.6 | +2.9 ± 0.9 | +1.5 ± 0.5 | −4.3 ± 0.9 | −0.6 ± 1.1 |
| rattle f32 CPU + time-step patch | +6.2 ± 1.6 | +0.9 ± 0.8 | −1.9 ± 0.3 | −3.5 (1 run) | – |
| rattle f32 CPU + time-step patch + box-length patch | +4.0 ± 3.1 (1 run of 0.5 ns) | +0.2 ± 1.0 | +0.2 ± 1.0 | −1.6 ± 1.1 | +0.9 ± 1.1 |
| rattle f32 CPU + patches + positions in `f64` (test) | +0.8 ± 0.2 | +0.7 ± 0.3 | +0.5 ± 0.6 | +1.3 ± 1.2 | +0.2 ± 5.1 |
| rattle f32 CPU, `--precision mixed` | +0.15 ± 0.13 | +0.14 ± 0.23 | +0.16 ± 0.35 | +0.04 ± 0.34 | – |
| rattle GPU RTX 5090 + wrap and time-step patches | +9.9 ± 1.7 | +1.1 ± 0.7 | −0.1 ± 0.5 | −1.3 ± 1.2 | +1.2 ± 1.3 |
| rattle GPU RTX 3060 Ti + wrap and time-step patches | +7.6 ± 1.5 | +2.5 ± 0.8 | +0.8 ± 0.6 | −1.5 ± 1.0 | +1.8 ± 1.7 |
| rattle f64 CPU | −0.1 ± 0.3 | – | +0.1 ± 0.7 | – | – |

</div>

- SETTLE time step: the position update uses the time step as `f32`, SETTLE (`e981d1c`) as `f64`; ratio 1 + 4.75e-8 at 0.5, 1, 2 and 4 fs. Drift from this mismatch at 2 fs: +3.4 kJ/mol per ns (measured with a scaled mismatch; the drift is linear in the mismatch).
- Position rounding, 0.5 fs: `f32` engines +6 to +10 kJ/mol per ns. `f64` engine that rounds its state to `f32` after each part of the step: +9.2 ± 3.0. Positions kept in `f64`, forces from `f32` copies (test): +0.8, and the random walk of the energy 100 times smaller. From 0.5 to 1 fs the heating per ns falls by a factor of 3 to 9.
- 2.5 fs, patched `f32` engines: CPU −1.6, RTX 5090 −1.3, RTX 3060 Ti −1.5; weighted mean −1.5 ± 0.6. Positions in `f64` (test): +1.3 ± 1.2.

<div align="center">

![Bisection of the CPU drift at 2 fs](figures/drift_bisection_2fs.png)

</div>

**Figure 17.** SPC/E at 2 fs, CPU `f32` engine. (a) rattle cluster-f32 with each patch and test variant; cluster-f64 and the patched GPU engine for comparison. (b) Drift against the box-length mismatch in SETTLE, scaled by the factor k ($L_{64} - L_{32}$ = −2.0e-8 nm; time-step patch applied). Dashed line: weighted linear fit. 1 standard error.

- Box lengths: `f32` wrap $L_{32}$ = 3.10741520 nm; SETTLE and PME (`e981d1c`) $L_{64}$ = 3.10741518 nm. Error of the bond vector in SETTLE for a molecule across the box boundary: $L_{64} - L_{32}$ = −2.0e-8 nm. For boxes near 3 nm, $L_{64} - L_{32}$ is up to ±1.2e-7 nm.
- Scaled mismatch: k = 21: −36.6 kJ/mol per ns; k = −19: +34.9 (2 runs of 2 ns each, on the 275HX and the 12600K). Weighted fit: −1.78 ± 0.17 kJ/mol per ns for each unit of k; −0.2 ± 0.4 at k = 0.
- Time-step patch + box-length patch: +0.2 ± 1.0 kJ/mol per ns (3 runs of 2 ns; slopes per atom −0.29e-6, +0.29e-6, +0.19e-6).
- Positions in `f64`, rounded to `f32` after each drift and each SETTLE (test): +0.8 ± 1.2 with the `f64` box period, −1.0 ± 0.5 with the `f32` wrap.

### Positions in `f64` (`--precision mixed`)

`md_sim --engine cluster-f32 --precision mixed`:

- The engine keeps the positions in `f64`, in the slot order of the clusters. The drift and SETTLE of the positions use these `f64` values and the `f64` time step.
- The force kernels and PME use `f32` copies of the positions. The velocities and the forces stay `f32`.
- The wrap and SETTLE of the `f64` positions use $L_{32}$, the box length of the kernels. The image shifts of the kernels are $L_{32}$.
- Output (`--dump-final`, `positions_by_original_id`): the `f64` positions.

Drift of the total energy of the box (kJ/mol per ns), SPC/E 3000 atoms, 275HX, 4 threads. 1 standard error: the larger of the scatter between the runs and the random-walk value.

<div align="center">

| Time step | `--precision mixed` | Runs × length | D ((kJ/mol)²/ps) | `f32` + both patches | Positions in `f64` (test) |
|---|---|---|---|---|---|
| 0.5 fs | +0.15 ± 0.13 | 2 × 1 ns | 3.7e-6, 3.3e-5 | +4.0 ± 3.1 | +0.8 ± 0.2 |
| 1 fs | +0.14 ± 0.23 | 2 × 1 ns | 3.5e-5, 3.9e-5 | +0.2 ± 1.0 | +0.7 ± 0.3 |
| 2 fs | +0.16 ± 0.35 | 3 × 2 ns | 3.2e-4 to 6.5e-4 | +0.2 ± 1.0 | +0.5 ± 0.6 |
| 2.5 fs | +0.04 ± 0.34 | 2 × 2 ns | 7.5e-4 (other run: fit < 0) | −1.6 ± 1.1 | +1.3 ± 1.2 |

</div>

- D: fit of c + D τ to the mean square of E(t + τ) − E(t) at τ = T/64, T/32, T/16 and T/8 (the estimator of `tools/scaling.py`). The same estimator on the old runs: `f32` engine at 0.5 fs 8.5e-3; state rounded to `f32` after each part of the step 1.3e-2; positions in `f64` (test) 1.3e-4 at 0.5 fs, 2.2e-4 and 2.7e-4 at 2 fs.
- At 0.5 fs, D of `--precision mixed` is 250 to 2300 times smaller than D of the `f32` engine.
- First version, with the wrap and SETTLE of the `f64` positions at $L_{64}$: 0.5 fs +1.7 ± 0.7, D 4.4e-4; 2 fs +2.0 ± 1.0, D 1.8e-3. The mismatch to the kernels ($L_{64} - L_{32}$ = −2.0e-8 nm) increases D by 3 to 100 times.
- SPC/Fw, 0.5 fs, 2 × 1 ns: −0.3e-6 ± 0.6e-6 kJ/mol/ps per atom (`f32`: +0.05e-6 ± 3.1e-6).
- The unit test `mixed_precision_keeps_f64_constraints_and_matches_f32`: the bond lengths after SETTLE are correct to 1e-12 nm; the energy is the same as `f32` to 1e-4 (relative) after 50 steps; 1 and 4 threads agree.

Time per step (µs), `cluster-f32` and `cluster-f32 --precision mixed`, the same binary. Best of 5 runs; the two modes run one after the other.

<div align="center">

| Hardware | Threads | LJ, `f32` → mixed | SPC/E, `f32` → mixed | SPC/Fw, `f32` → mixed |
|---|---|---|---|---|
| 258V | 1 | 284 → 287 (+1.1 %) | 1 356 → 1 376 (+1.4 %) | 1 198 → 1 203 (+0.4 %) |
| 258V | 4 | 108 → 114 (+5.4 %) | 513 → 524 (+2.1 %) | 426 → 430 (+0.9 %) |
| 12600K | 1 | 294 → 304 (+3.7 %) | 1 484 → 1 522 (+2.6 %) | 1 339 → 1 349 (+0.8 %) |
| 12600K | 4 | 102 → 109 (+7.0 %) | 482 → 496 (+2.8 %) | 394 → 403 (+2.2 %) |
| 285 | 1 | 213 → 218 (+2.4 %) | 1 092 → 1 117 (+2.4 %) | 976 → 983 (+0.7 %) |
| 285 | 4 | 87.5 → 87.9 (+0.5 %) | 386 → 395 (+2.3 %) | 312 → 313 (+0.3 %) |

</div>

- The largest cost is LJ at 4 threads on the 258V and the 12600K (+6 to +7 µs). Thread 0 does the drift of all atoms in both modes; the `f64` drift is slower than the `f32` drift.
- SETTLE in mixed precision uses the same 4-wide `f64` SIMD code as `f32`; it reads the `f64` positions.

Peak resident memory (MB), 1 thread, 100 steps, 258V:

<div align="center">

| System | Atoms | `f32` | mixed |
|---|---|---|---|
| LJ | 4 000 | 8.3 | 8.3 |
| LJ | 32 000 | 17.1 | 19.1 |
| LJ | 108 000 | 51.9 | 53.9 |
| SPC/E | 3 000 | 8.3 | 8.3 |
| SPC/E | 24 000 | 32.8 | 31.8 |
| SPC/E | 81 000 | 104.5 | 109.0 |

</div>

- Mixed precision adds 6 `f64` values for each slot (positions, positions before the drift) and 3 for each atom (positions by atom during a rebuild): about 70 bytes for each atom.

#### Positions in `f64` on the GPU: design note

No shader change in this task.

<div align="center">

| GPU | Vulkan `shaderFloat64` | `f64` in `settle.comp` (since `d45bca0`) | Memory bandwidth (GB/s) | Extra time per step at 81 000 atoms (estimate) |
|---|---|---|---|---|
| Arc 140V | yes (Mesa 26.3.2) | no | about 136 (shared LPDDR5X) | about 60 µs |
| RTX 3060 Ti | yes | no | 448 | about 17 µs |
| RTX 5090 Laptop | yes | no | 896 | about 9 µs |

</div>

- Native `f64`: one `dvec4` buffer for the positions and one for the positions before the drift. The drift kernel adds `dt v` in `f64` and writes the `vec4` copy for the force kernels. SETTLE reads the `f64` positions; it calculated in `f64` when we made this plan. Now the constraints use `f32` (see [Constraints of rigid water in `f32`](#constraints-of-rigid-water-in-f32)).
- Cost: about 3 `f64` FMA and 96 bytes of memory traffic for each atom in each step. GeForce GPUs do `f64` at 1/64 of the `f32` rate, but this kernel is limited by memory. Estimate: bytes ÷ bandwidth. At 3000 atoms the extra time is less than 3 µs.
- Double-single (two `f32` values, high and low part): about 48 bits; an addition is 4 to 6 `f32` operations. It needs no `f64` hardware.
- Choice: native `f64` on all three GPUs. Double-single only for a GPU without `shaderFloat64`.
- The GPU engine must also use one box length for the `f64` positions, SETTLE and the kernels (see the $L_{64}$ result above).

### SPC/Fw

Slope per atom at 0.5 fs (kJ/mol/ps):

<div align="center">

| Engine | Hardware | Runs × length | Slope per atom | Standard error |
|---|---|---|---|---|
| rattle f32 CPU | 275HX | 2 × 1 ns | +0.05e-6 | 3.1e-6 |
| rattle f32 CPU | 12600K | 2 × 0.5 ns | −0.74e-6 | 1.9e-6 |
| rattle f32 CPU, `--precision mixed` | 275HX | 2 × 1 ns | −0.29e-6 | 0.58e-6 |
| rattle GPU + wrap patch | RTX 5090 | 2 × 1 ns | +2.6e-6 | 2.6e-6 |
| rattle GPU + wrap patch | RTX 3060 Ti | 2 × 0.5 ns | +3.4e-6 | 1.7e-6 |
| rattle GPU, `b23936f` | RTX 5090 | 1 × 2 ns | +0.13e-6 | 0.52e-6 |
| rattle GPU, `b23936f` | RTX 3060 Ti | 1 × 2 ns | +2.1e-6 | 1.1e-6 |
| GROMACS mixed | 258V | 2 × 1 ns | +7.4e-6 | 2.0e-6 |
| GROMACS double | 12600K | 2 × 1 ns | +0.03e-6 | 0.67e-6 |
| HOOMD-blue GPU (double) | RTX 3060 Ti | 2 × 0.25 ns | +5.3e-6 | 5.6e-6 |
| ESPResSo | 12600K | 2 × 0.1 ns | +1.1e-6 | 14e-6 |

</div>

- Random-walk coefficient D ((kJ/mol)²/ps): rattle f32 0.027 (SPC/E at 2 fs: 0.0011); GROMACS double 0.0068 ± 0.0017; HOOMD-blue GPU 0.12 ± 0.03; ESPResSo 0.29 ± 0.07.
- GROMACS mixed: +20 and +24 kJ/mol in its two runs of 1 ns.
- rattle GPU, `b23936f`: D 0.0040 (RTX 5090) and 0.017 (RTX 3060 Ti), the same start state and code. SPC/E at 2 fs: D 0.00065 and 0.00081.

### Lennard-Jones

<div align="center">

![LJ random walk](figures/drift_lj_random_walk.png)

</div>

**Figure 18.** LJ, 4000 atoms, ρ\* = 0.7, T\* = 2.0, step 0.005 τ: random-walk coefficient D of the total energy (Var[E(t)] = D t), 1 standard error. Top: LJ/cut, 2.5 σ, potential shift. Bottom: LJ/spline (LAMMPS `lj/cubic`).

D in ε²/τ, slope per atom in ε/τ:

<div align="center">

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

</div>

Long runs, rattle, LJ/cut:

<div align="center">

| Engine | Hardware | Runs × length | D | Slope per atom | Standard error |
|---|---|---|---|---|---|
| rattle f64 CPU | 275HX | 2 × 10000 τ | 4.7e-3 | +3.98e-7 | 1.8e-7 |
| rattle f32 CPU | 275HX | 2 × 10000 τ | 5.9e-3 | +3.92e-7 | 1.5e-7 |
| rattle f64 CPU | 12600K | 2 × 5000 τ | 4.2e-3 | +0.64e-7 | 1.8e-7 |
| rattle f32 CPU | 12600K | 2 × 5000 τ | 4.0e-3 | +0.59e-7 | 1.8e-7 |
| rattle GPU + wrap patch | RTX 5090 | 4 × 10000 τ | 3.8e-3 | +0.60e-7 | 0.89e-7 |
| rattle GPU + wrap patch | RTX 3060 Ti | 4 × 5000 τ | 4.0e-3 | +2.58e-7 | 1.2e-7 |

</div>

- Heating rate of a random walk D of the energy, D/(2kT) per atom: 2.5e-7 to 3.7e-7 ε/τ for D = 4e-3 to 6e-3.

### Scaling with system size

The same systems and computer as the speed scaling. One NVE simulation for each engine and size, from the same start state. The product of atoms and length is the same for each size: 1e7 atom τ (LJ) and 3e6 atom ps (SPC/E). Slow engines have a shorter length (the column "Length"). Slope: least squares, standard error √(6D/(5T)). D: fit of c + Dτ to the mean square of E(t + τ) − E(t), τ = T/64 to T/8, standard error from the 4 quarters of the simulation. Units: slope ε/τ (LJ) and kJ/mol/ps (SPC/E); D ε²/τ (LJ) and (kJ/mol)²/ps (SPC/E).

<div align="center">

![Energy drift against system size](figures/drift_scaling.png)

</div>

**Figure 19.** Energy drift against the number of atoms: (a, b) slope of the total energy for each atom, 1 standard error; (c, d) random-walk coefficient D for each atom, log scale. Dashed lines and open markers: the second version of a program. Panels (c, d) do not show D ≤ 0.

D ≤ 0: the mean square change of the energy does not increase with the time interval in the simulation length. Then the table gives no standard error for the slope.

<div align="center">

| System | Atoms | Engine | Length | Slope per atom | D per atom |
|---|---|---|---|---|---|
| LJ/cut | 4000 | rattle cluster-f32 | 2499.6 τ | 2.60e−7 ± 3.24e−7 | 8.73e−7 ± 2.99e−7 |
| LJ/cut | 4000 | rattle cluster-f64 | 2499.6 τ | 1.95e−7 ± 2.36e−7 | 4.65e−7 ± 3.07e−7 |
| LJ/cut | 4000 | rattle Vulkan, Arc 140V | 2499.6 τ | −9.24e−9 ± 3.22e−7 | 8.65e−7 ± 2.16e−7 |
| LJ/cut | 4000 | GROMACS mixed | 2499.6 τ | −1.37e−7 ± 4.33e−7 | 1.57e−6 ± 1.13e−7 |
| LJ/cut | 4000 | GROMACS double | 2499.6 τ | 2.89e−7 ± 4.87e−7 | 1.98e−6 ± 2.65e−7 |
| LJ/cut | 4000 | LAMMPS | 2499.6 τ | −1.57e−8 ± 4.03e−7 | 1.36e−6 ± 1.63e−7 |
| LJ/cut | 4000 | OpenMM CPU | 2499.6 τ | 2.35e−7 ± 1.82e−7 | 2.77e−7 ± 1.48e−7 |
| LJ/cut | 4000 | OpenMM Reference | 125.0 τ | 6.68e−8 ± 1.51e−6 | 9.52e−7 ± 8.57e−7 |
| LJ/cut | 4000 | HOOMD-blue CPU | 624.8 τ | 5.85e−7 ± 5.53e−7 | 6.37e−7 ± 2.97e−7 |
| LJ/cut | 4000 | ESPResSo | 624.9 τ | −7.71e−8 ± 6.07e−7 | 7.67e−7 ± 1.45e−7 |
| LJ/cut | 32000 | rattle cluster-f32 | 312.5 τ | 6.95e−7 ± 3.61e−7 | 1.09e−6 ± 3.12e−7 |
| LJ/cut | 32000 | rattle cluster-f64 | 312.5 τ | 3.76e−7 ± 2.12e−7 | 3.74e−7 ± 4.40e−7 |
| LJ/cut | 32000 | rattle Vulkan, Arc 140V | 312.5 τ | 2.31e−7 ± 3.75e−7 | 1.17e−6 ± 4.95e−7 |
| LJ/cut | 32000 | GROMACS mixed | 312.5 τ | 7.48e−7 ± 5.88e−7 | 2.88e−6 ± 7.89e−7 |
| LJ/cut | 32000 | GROMACS double | 312.5 τ | −1.94e−7 ± 3.36e−7 | 9.39e−7 ± 6.52e−7 |
| LJ/cut | 32000 | LAMMPS | 312.5 τ | 6.57e−8 ± 3.24e−7 | 8.72e−7 ± 1.97e−7 |
| LJ/cut | 32000 | OpenMM CPU | 312.5 τ | 4.06e−8 ± 3.27e−7 | 8.94e−7 ± 5.33e−7 |
| LJ/cut | 32000 | OpenMM Reference | 15.6 τ | 1.02e−6 ± – | −2.11e−5 ± 4.54e−5 |
| LJ/cut | 32000 | HOOMD-blue CPU | 78.0 τ | 5.35e−7 ± 4.87e−7 | 4.93e−7 ± 1.41e−6 |
| LJ/cut | 32000 | ESPResSo | 78.1 τ | −1.59e−7 ± 5.86e−7 | 7.15e−7 ± 1.89e−6 |
| LJ/cut | 108000 | rattle cluster-f32 | 92.5 τ | 2.58e−7 ± 3.54e−7 | 1.05e−6 ± 1.59e−6 |
| LJ/cut | 108000 | rattle cluster-f64 | 92.5 τ | 6.21e−7 ± 2.94e−7 | 7.21e−7 ± 2.05e−6 |
| LJ/cut | 108000 | rattle Vulkan, Arc 140V | 92.5 τ | 1.73e−8 ± 3.53e−7 | 1.04e−6 ± 1.73e−6 |
| LJ/cut | 108000 | GROMACS mixed | 92.5 τ | −2.73e−7 ± 9.02e−8 | 6.77e−8 ± 1.50e−7 |
| LJ/cut | 108000 | GROMACS double | 92.5 τ | −3.38e−8 ± 5.78e−7 | 2.78e−6 ± 9.01e−7 |
| LJ/cut | 108000 | LAMMPS | 92.5 τ | −5.72e−8 ± – | −5.17e−7 ± 1.86e−6 |
| LJ/cut | 108000 | OpenMM CPU | 92.5 τ | 8.54e−7 ± 4.40e−7 | 1.61e−6 ± 1.35e−6 |
| LJ/cut | 108000 | OpenMM Reference | 4.6 τ | 3.11e−6 ± 5.71e−6 | 1.35e−5 ± 3.17e−4 |
| LJ/cut | 108000 | HOOMD-blue CPU | 23.1 τ | 7.10e−7 ± 1.57e−6 | 5.14e−6 ± 1.30e−5 |
| LJ/cut | 108000 | ESPResSo | 23.1 τ | 4.25e−7 ± 1.28e−6 | 3.40e−6 ± 4.36e−6 |
| SPC/E | 3000 | rattle cluster-f32 | 999.8 ps | −3.53e−7 ± 1.57e−7 | 6.15e−8 ± 1.21e−6 |
| SPC/E | 3000 | rattle cluster-f64 | 499.9 ps | 4.05e−7 ± – | −3.34e−7 ± 1.55e−6 |
| SPC/E | 3000 | rattle Vulkan, Arc 140V | 999.8 ps | −4.62e−7 ± 2.70e−7 | 1.82e−7 ± 1.47e−6 |
| SPC/E | 3000 | GROMACS mixed | 999.8 ps | −3.95e−5 ± 1.65e−5 | 6.82e−4 ± 2.60e−6 |
| SPC/E | 3000 | GROMACS double | 499.9 ps | 3.54e−7 ± 4.27e−7 | 2.28e−7 ± 1.48e−6 |
| SPC/E | 3000 | LAMMPS | 250.0 ps | −5.80e−7 ± – | −6.97e−7 ± 3.23e−6 |
| SPC/E | 3000 | OpenMM CPU | 250.0 ps | −4.35e−7 ± 1.39e−6 | 1.20e−6 ± 3.69e−6 |
| SPC/E | 3000 | OpenMM Reference | 10.0 ps | 2.56e−5 ± – | −1.92e−5 ± 3.96e−4 |
| SPC/E | 3000 | HOOMD-blue CPU | 20.0 ps | 2.12e−5 ± 4.84e−5 | 1.17e−4 ± 1.03e−4 |
| SPC/E | 3000 | ESPResSo | 30.0 ps | 9.41e−6 ± 2.19e−5 | 3.60e−5 ± 6.69e−5 |
| SPC/E | 24000 | rattle cluster-f32 | 125.0 ps | 5.71e−7 ± 6.88e−7 | 1.18e−6 ± 4.28e−6 |
| SPC/E | 24000 | rattle cluster-f64 | 62.5 ps | −2.33e−7 ± – | −2.21e−6 ± 1.06e−5 |
| SPC/E | 24000 | rattle Vulkan, Arc 140V | 125.0 ps | 4.41e−7 ± – | −1.01e−6 ± 5.39e−6 |
| SPC/E | 24000 | GROMACS mixed | 125.0 ps | −3.57e−5 ± 1.50e−5 | 5.60e−4 ± 6.53e−6 |
| SPC/E | 24000 | GROMACS double | 62.5 ps | −1.17e−7 ± 2.27e−6 | 6.42e−6 ± 1.27e−5 |
| SPC/E | 24000 | LAMMPS | 31.2 ps | −6.04e−8 ± – | −1.39e−5 ± 1.26e−4 |
| SPC/E | 24000 | OpenMM CPU | 31.2 ps | 4.82e−7 ± 4.05e−6 | 1.03e−5 ± 1.16e−5 |
| SPC/E | 24000 | OpenMM Reference | 1.2 ps | 4.53e−5 ± – | −4.23e−4 ± 1.06e−2 |
| SPC/E | 24000 | HOOMD-blue CPU | 2.5 ps | −1.80e−5 ± 1.54e−4 | 1.17e−3 ± 6.70e−3 |
| SPC/E | 24000 | ESPResSo | 3.7 ps | 6.41e−5 ± 3.36e−5 | 8.43e−5 ± 1.01e−3 |
| SPC/E | 81000 | rattle cluster-f32 | 37.0 ps | −3.04e−7 ± 1.03e−6 | 2.63e−6 ± 2.33e−5 |
| SPC/E | 81000 | rattle cluster-f64 | 18.5 ps | −9.14e−7 ± – | −3.09e−5 ± 4.74e−5 |
| SPC/E | 81000 | rattle Vulkan, Arc 140V | 37.0 ps | −1.29e−6 ± – | −5.40e−6 ± 2.96e−5 |
| SPC/E | 81000 | GROMACS mixed | 37.0 ps | −3.14e−5 ± 1.28e−5 | 4.12e−4 ± 5.15e−5 |
| SPC/E | 81000 | GROMACS double | 18.5 ps | −1.28e−6 ± 4.23e−6 | 2.24e−5 ± 1.95e−4 |
| SPC/E | 81000 | LAMMPS | 9.3 ps | 4.21e−6 ± 1.35e−5 | 1.15e−4 ± 4.69e−4 |
| SPC/E | 81000 | OpenMM CPU | 9.3 ps | −4.42e−6 ± – | −3.96e−5 ± 1.29e−4 |
| SPC/E | 81000 | OpenMM Reference | 0.4 ps | −5.27e−5 ± 5.42e−4 | 7.15e−3 ± 4.34e−6 |
| SPC/E | 81000 | HOOMD-blue CPU | 0.7 ps | 1.67e−4 ± 5.26e−4 | 1.35e−2 ± 3.22e−6 |
| SPC/E | 81000 | ESPResSo | 1.1 ps | 5.77e−6 ± 2.53e−4 | 4.75e−3 ± 1.02e−2 |

</div>

## Two-stage integrator in rattle cluster-f32

<div align="center">

![Two-stage integrator in the f32 engine](figures/two_stage_f32.png)

</div>

**Figure 20.** rattle cluster-f32, `--integrator two-stage` (λ = 0.1932) against velocity Verlet: total energy minus its start value. (a, b) Block means of all runs. (c, d) All outputs of the first part of one run (the same start state for each integrator).

Settings: `--integrator two-stage --lambda 0.1932` (the default λ), SETTLE after each drift and after the last kick. Core Ultra 7 258V, 2 threads on 2 P-cores for each run; the two-stage 6 fs runs: Core i5-12600K, same binary. Velocity Verlet runs: the same binary with `--integrator vv`. Build: `eba3adf` and the commit that adds `--integrator`.

Total energy of the box. Bounded fluctuation: standard deviation in blocks of 1 ps. D: least-squares fit of c + D τ to the mean square of E(t + τ) − E(t), τ = 10 to 160 ps. Slope: mean of the least-squares slopes of the runs, 1 standard error (the larger of the scatter of the runs and the random-walk value √(6D/(5T)), T the total length).

<div align="center">

| System | Integrator | Step | Force calculations per ps | Runs, total | Bounded fluctuation (kJ/mol) | D (10⁻³ (kJ/mol)²/ps) | Slope (kJ/mol per ns) |
|---|---|---|---|---|---|---|---|
| SPC/E | velocity Verlet | 2 fs | 500 | 3, 6 ns | 1.138 | 0.759 | +0.03 ± 0.39 |
| SPC/E | two-stage, λ = 0.1932 | 4 fs | 500 | 3, 6 ns | 0.391 | 1.11 | −0.56 ± 0.77 |
| SPC/E | two-stage, λ = 0.1932 | 6 fs | 333 | 2, 4 ns | 0.885 | 146 | +17.7 ± 6.6 |
| SPC/Fw | velocity Verlet | 0.5 fs | 2000 | 2, 2 ns | 1.511 | 27.0 | +8.5 ± 4.0 |
| SPC/Fw | two-stage, λ = 0.1932 | 1 fs | 2000 | 2, 2 ns | 0.137 | 27.1 | +6.3 ± 4.0 |

</div>

Two-stage minus velocity Verlet, same start state (means over each run, 1 standard error):

<div align="center">

| System | State | Two-stage step | ΔPE per molecule (kJ/mol) | ΔT (K) | ΔP (bar) |
|---|---|---|---|---|---|
| SPC/E | s0 | 4 fs | −0.0279 ± 0.0026 | +1.02 ± 0.10 | +1 ± 10 |
| SPC/E | s0 | 6 fs | +0.0002 ± 0.0029 | +1.10 ± 0.11 | −29 ± 10 |
| SPC/E | s1 | 4 fs | −0.0200 ± 0.0028 | +0.81 ± 0.11 | −8.4 ± 8.5 |
| SPC/E | s1 | 6 fs | −0.0043 ± 0.0028 | +0.78 ± 0.11 | −28.0 ± 9.0 |
| SPC/E | s2 | 4 fs | −0.0200 ± 0.0027 | +0.77 ± 0.11 | −11.0 ± 9.0 |
| SPC/Fw | e1 | 1 fs | −0.0414 ± 0.0048 | +1.07 ± 0.12 | +32.8 ± 9.5 |
| SPC/Fw | e2 | 1 fs | −0.0465 ± 0.0052 | +1.25 ± 0.14 | +38 ± 10 |

</div>

Cost, Core Ultra 7 258V: time of the MD loop per simulated ns (runs of 18 to 20 ps for SPC/E and 5 ps for SPC/Fw, mean of 3, the integrators alternate):

<div align="center">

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

</div>

## LJ/cut and LJ/spline

<div align="center">

![LJ/cut and LJ/spline](figures/lj_cut_vs_spline.png)

</div>

**Figure 21.** LJ/cut with potential shift (2.5 σ) and LJ/spline (Hafskjold et al. 2019, LAMMPS `lj/cubic`, 1.737 σ). (a) Pair potential. (b) Pair force. (c) Pair force near 2.5 σ. (d) g(r) of LJ/spline minus g(r) of LJ/cut, LAMMPS double, NVE, 1000 frames, same start state.

LJ/spline:

```math
u(r) = \begin{cases} u_\mathrm{LJ}(r), & r < r_s = (26/7)^{1/6}\,\sigma \\ a\,(r - r_c)^2 + b\,(r - r_c)^3, & r_s \le r < r_c = \tfrac{67}{48}\,r_s \\ 0, & r \ge r_c \end{cases}
\qquad a = -\frac{24192}{3211}\,\frac{\varepsilon}{r_s^2}, \quad b = -\frac{387072}{61009}\,\frac{\varepsilon}{r_s^3}
```

<div align="center">

| Quantity | LJ/cut | LJ/spline |
|---|---|---|
| Cut-off $r_c$ | 2.5 σ | 1.7371 σ ($r_s$ = 1.2445 σ) |
| Energy shift | +0.016317 ε | – |
| Continuous at $r_c$ | u | u, F |
| Jump at $r_c$ | F: 0.039 ε/σ; slope of F: 0.108 ε/σ² | slope of F: 9.73 ε/σ² |
| At $r_s$ | – | u, F and the slope of F continuous (inflection point of LJ) |
| Neighbours within $r_c$ ($\rho^{\ast}$ = 0.7) | 45.8 | 15.4 |
| $g(r_c)$; ratio of the crossings of $r_c$ per unit time, $r_c^2\thinspace g(r_c)$ | 0.960; 2.42 | 0.823; 1 |
| D of the total energy, LAMMPS double, 5 × 998 τ (ε²/τ) | 4.83e-3 ± 0.21e-3 | 0.667e-3 ± 0.068e-3 |
| Slope per atom, LAMMPS double (ε/τ) | +6.1e-7 ± 4.7e-7 | +1.2e-7 ± 0.8e-7 |
| ⟨T\*⟩, NVE from state s1, LAMMPS double | 2.00077 ± 0.00035 | 1.98973 ± 0.00025 |
| ⟨PE⟩/N (ε) | −3.55538 ± 0.00052 | −2.87333 ± 0.00037 |
| g(r), first peak: position (σ), height | 1.0706, 2.081 | 1.0732, 2.070 |
| LAMMPS double, µs per step: 1 thread, Core Ultra 7 258V, 5000 steps from state s1, best of 3 | 1751 | 998 |

</div>

- LJ/spline against Hafskjold et al. 2019 (Table 4, T\* = 2, n\* = 0.7), LAMMPS `lj/cubic`, NVT, 2 seeds × 300000 steps: P\* 4.0276 ± 0.0009 (paper: 4.028 ± 0.003); U/NkT −1.43459 ± 0.00011 (paper: −1.4345 ± 0.0004).
- LJ/spline, OpenMM CPU single against LAMMPS double, same start state: g(r) χ²/bin 1.37 (p = 0.27); T\* 1.9902 and 1.9897; PE/N −2.8740 and −2.8733.
- All engines of rattle have the LJ/spline potential (`--potential lj-spline`). The forces agree with LAMMPS double: relative difference 2.0e-15 (`cluster-f64`), 7.8e-6 (`cluster-f32`) and 1.1e-5 (`md_gpu` against `cluster-f64`).

### Energy of LJ/spline in long NVE simulations

5 simulations of 1000 τ for each engine (4000 atoms, T\* = 2.0, ρ\* = 0.7). `D` is the coefficient of the random walk of the total energy. The slopes are zero in approximately 2 standard errors.

<div align="center">

| Engine | D (1e-3) |
|---|---:|
| cluster-f32 | 0.98 ± 0.29 |
| cluster-f32, mixed | 0.48 ± 0.09 |
| cluster-f64 | 0.54 ± 0.10 |
| `md_gpu` | 1.11 ± 0.25 |
| LAMMPS `lj/cubic` | 0.77 ± 0.23 |

</div>

### Thermostat `csvr` with LJ/spline

4000 atoms, T\* = 2.0, ρ\* = 0.7, time constant 0.5 τ, one scaling every 10 steps. The engines use the mean kinetic energy of the two adjacent half steps for the thermostat, the temperature and the pressure (`--kinetic half`, the default). `md_gpu`: one simulation of 10000 τ for each row (the first 50 τ are not used), RTX 3060 Ti. Tool: [`tools/spline/csvr_stats.py`](tools/spline/csvr_stats.py). The errors are 1 standard error from 40 blocks.

<div align="center">

| `md_gpu` | ⟨T\*⟩ | Var(K)/⟨K⟩² × N_dof/2 | P\* | U/NkT |
|---|---:|---:|---:|---:|
| step 0.005 τ | 1.99983 ± 0.00028 | 0.997 ± 0.012 | 4.0256 ± 0.0009 | −1.43480 ± 0.00010 |
| step 0.0025 τ | 2.00006 ± 0.00027 | 1.001 ± 0.011 | 4.0255 ± 0.0009 | −1.43486 ± 0.00011 |
| step 0.00125 τ | 2.00040 ± 0.00028 | 0.987 ± 0.009 | 4.0269 ± 0.0009 | −1.43478 ± 0.00011 |
| step 0.005 τ, `--kinetic full` | 1.99984 ± 0.00028 | 1.003 ± 0.012 | 4.0332 ± 0.0008 | −1.43375 ± 0.00010 |
| Hafskjold et al. 2019, Table 4 | 2 | – | 4.028 ± 0.003 | −1.4345 ± 0.0004 |

</div>

- **Time step**: With the velocities at full steps, the pressure at 0.005 τ is 0.007 too high (0.2 %). The thermostat sets the temperature of the full steps to 2.0, and the liquid is then too warm. With the half steps, the pressure and the energy do not change with the time step within the errors.
- **Distribution**: The mean temperature is less than 1.5 standard errors from 2.0. The variance of K agrees with 2/N_dof (the limit was 5 %).
- **Scaling**: The kinetic energy of the half steps is K + δt²/(8m) F² for each atom. The thermostat selects the new value of this energy. Then it scales the velocities at the full step, and the part with F² stays the same. Thus the heat is the accurate change of the energy at the full step.
- **GPU**: The last pass of a step puts δt²/(8m) F² into a part of a buffer that was free. Thus the GPU uses no more memory, and it does not wait for the host. For rigid water, this value includes the constraint forces.

Slope of the constant energy (E − Q_bath, or E for NVE) per atom, 5 simulations of 2000 τ for each row, in 1e-7 ε/τ:

<div align="center">

| Engine | NVE | `csvr` |
|---|---:|---:|
| cluster-f32 | −0.6 ± 0.5 | +0.4 ± 0.4 (20 simulations) |
| cluster-f32, mixed | +1.1 ± 0.5 | +0.6 ± 0.8 |
| cluster-f64 | +0.3 ± 0.4 | +0.4 ± 0.7 |
| `md_gpu` | −1.1 ± 0.7 | −1.0 ± 0.6 |

</div>

- These values are for the thermostat with the kinetic energy at full steps. With the half steps, 5 simulations of 2000 τ for each engine give +0.6 ± 0.7 (`cluster-f32`), +0.4 ± 0.9 (mixed), −0.3 ± 0.6 (`cluster-f64`) and −1.3 ± 0.6 (`md_gpu`, RTX 3060 Ti).
- The first 5 simulations of `cluster-f32` with `csvr` gave +2.4 ± 0.8. Thus 20 more simulations with different random numbers followed, and the table shows these. The simulation of 10000 τ gave +0.01 ± 0.7.
- The thermostat increases the time per step by 1 to 3 % (Core Ultra 7 258V, 4 threads, and Arc 140V). Without the thermostat, the digits on the CPU are the same as before.
- The host draws the random numbers in `f64` when it records the commands. They do not depend on the kinetic energy. Thus the GPU calculates the sum of K and the factor without a wait for the host, and CPU and GPU use the same random numbers.
- With `--comm-every 0`, the thermostat uses 3N degrees of freedom. The printed temperature always uses 3N − 3.

### Analysis during the simulation (LJ/spline)

The analysis is one pass in `f64` on the host for all engines. It operates only on the sample steps, and all pressures use the straight contour of `Irving and Kirkwood`. `md_gpu` copies the positions and velocities to the host for each sample. Test in the CI: [`scripts/ci_analysis_gate.py`](../../scripts/ci_analysis_gate.py). All values are in LJ units, and all errors are 1 standard error.

**Speed**: Steps without a sample have the same speed as before the analysis was added. The table shows the median of 12 pairs of simulations with 4000 atoms (Core Ultra 9 285 with 4 threads, and RTX 5070).

<div align="center">

| Engine | Before (µs/step) | After (µs/step) | Difference |
|---|---:|---:|---:|
| cluster-f32 | 80.43 | 79.31 | −1.5 % |
| cluster-f32, mixed | 80.66 | 80.81 | +0.2 % |
| cluster-f64 | 130.00 | 125.04 | −3.3 % |
| `md_gpu` | 19.10 | 19.10 | +0.0 % |
| `md_gpu`, slab | 17.83 | 17.87 | +0.2 % |

</div>

Time for one sample in `md_gpu`, with the copy from the GPU (4000 atoms, but 10976 atoms for the bubble and the cavity). The times of the bubble and the cavity are from before the change of the center of a bubble, and they are now longer:

<div align="center">

| Sample | Time (ms) | Time for one step, with `--sample-every 100` |
|---|---:|---:|
| Pressure tensor | 0.68 | +7 µs |
| Slab and surface waves | 1.21 | +12 µs |
| Droplet | 2.64 | +26 µs |
| Bubble | 1.94 | +19 µs |
| Largest cluster | 1.74 | +17 µs |
| Largest cavity | 3.10 | +31 µs |

</div>

**Tensor against the energy**: The integral of the virial `W` along each side of a slab must be equal to the energy difference.

- `f64` engines: 1.0e-7 of `W`. The unit test with a small strain gives less than 1e-10.
- `f32` engines: 1.4e-5 of `W` (`cluster-f32`) and 2.6e-5 (`md_gpu`). The limit of 1e-5 was thus not possible in this test. This is the error of the `f32` energy (less than 1e-7 of `U`), because `W` is small near zero pressure. The tensor does not use the `f32` forces.
- The mean of `P_xx`, `P_yy` and `P_zz` is lower than the scalar pressure by exactly ρT/N. The scalar pressure uses `T` with 3N − 3 degrees of freedom, and the tensor uses the sum of `m v²`.

**Liquid without a surface** (T\* = 2.0, ρ\* = 0.7, 4000 atoms, 1000 τ, 17 shells with a width of 0.5): `P_N` and `P_T` must be equal to the pressure of the box in all shells.

<div align="center">

| Engine | P\* of the box | Mean of `P_N` | Mean of `P_T` | χ²/n of `P_N` | χ²/n of `P_T` |
|---|---:|---:|---:|---:|---:|
| cluster-f32 | 4.0273 ± 0.0023 | 4.0216 | 4.0283 | 0.98 | 1.30 |
| cluster-f32, mixed | 4.0243 ± 0.0025 | 4.0239 | 4.0265 | 0.95 | 0.90 |
| cluster-f64 | 4.0275 ± 0.0028 | 4.0267 | 4.0247 | 0.52 | 1.20 |
| `md_gpu` | 4.0284 ± 0.0027 | 4.0263 | 4.0262 | 0.57 | 0.69 |

</div>

- **Use `--center box` for a liquid without a surface.** The usual center is a mean position of the atoms, thus it selects the part with the highest density. In our first test, this gave a density that was 2 % too high near the center, and a pressure that was 0.3 too high. The profile was correct for this density, but it was not the profile of the bulk liquid.

**Slab** (T\* = 0.7, 4000 atoms, 17.47 × 17.47 × 52.4, 4 simulations of 3000 τ, the same start and thermostat in LAMMPS `lj/cubic`):

<div align="center">

| Quantity | `md_gpu` | LAMMPS |
|---|---:|---:|
| γ from the pressure tensor | 0.2460 ± 0.0034 | 0.2503 ± 0.0031 |
| Mean of `P_zz` | 0.0156 | 0.0156 |
| γ from the surface waves, q = 0.43 | 0.244 ± 0.008 | – |

</div>

- The difference is 0.9 standard errors. The mean of `P_N(z)` is equal to `P_zz`, and the integral of `P_T(z)` agrees with `P_xx` and `P_yy` (less than 1e-9).
- For larger `q`, the waves give a lower tension (0.22 at q = 0.78). Thus use only the smallest `q`.

**Cylinders** (`--analyze-cylinder`): the pressures along `r`, `phi` and `Z` in rings around an axis parallel to `Z`.

- For the same 41 frames of a liquid cylinder with 1364 atoms and the same axis, all profiles agree with an independent program within 4e-8. The shells within one cutoff of the side of the box are different, because the independent program misses pairs there.
- The sums of the rings agree with the pressure tensor of the box within 1e-12.
- In a liquid without a surface, the three pressures agree with that of the box (χ²/n ≤ 1.1, `cluster-f64` and `md_gpu`).

**Chemical potential** (`--widom N --widom-temp T`): the mean of exp(−ΔU/T) for `N` insertions in each sample (Widom 1963, [doi:10.1063/1.1734110](https://doi.org/10.1063/1.1734110)). At equilibrium, the chemical potential is the same at all positions, also in an interface (Widom 1982, [doi:10.1021/j100395a005](https://doi.org/10.1021/j100395a005)).

- For atoms at random positions, all bins and shells agree with the known value (unit test).
- In a vapor at T\* = 1, −ln⟨exp(−ΔU/T)⟩ is −0.0582 ± 0.0003 at ρ\* = 0.01 and −0.1711 ± 0.0004 at 0.03. The virial equation gives −0.0581 and −0.1714.
- The method converges slowly in a dense liquid at a low temperature, because almost all insertions overlap with an atom.

**Path sampling**: The `infretis` engine does shooting forward and backward with 200 steps. The atoms go back to their start positions (error less than 1e-13), and `lambda` has the same values in reverse order.

### Diagonal pressure tensor of water

`--pressure-tensor` gives `P_xx`, `P_yy` and `P_zz` of water in `bar` on the log rows and on the sample steps, for all engines. The calculation is one pass in `f64` on the host from the positions and velocities of the engine. The force loops and the shaders have no change. The virial has three parts:

- **Pairs, bonds, angles and exclusions**: the straight contour of `Irving and Kirkwood`.
- **Reciprocal space**: the derivative of the PME energy along each axis, with the same `G(k)` as the energy.
- **Rigid molecules**: `-sum [m_a (v_a - V)² + (r_a - R) f_a]` for each axis.

The kinetic part uses the mean of the two adjacent half steps (see [Thermostat `csvr`](#thermostat-csvr-with-ljspline)). For a rigid molecule, only the center of mass adds δt² F²/(4M). In the sum with the virial of the constraints, the movement of the atoms around the center of mass has no effect. The tests below use `--kinetic full` or a system without velocities, because the virial is the same for the two definitions.

The Hamiltonian is that of the simulation: LJ with a potential shift at 0.9 nm, and PME. There is no correction for the tail.

**Time step.** The table gives the mean pressure (bar) and temperature (K) of bulk water at 300 K for three time steps, with half-step velocities in all engines. Each value comes from 10 ns, after 0.2 ns without samples, with the thermostat `csvr` (`v-rescale` in GROMACS) and a time constant of 0.5 ps. The errors are standard errors from blocks.

<div align="center">

| System | Engine | 0.5 fs | 1 fs | 2 fs |
|---|---|---:|---:|---:|
| SPC/E, 1000 molecules, pressure | `md_gpu` | 260.2 ± 2.1 | 253.2 ± 2.7 | 251.9 ± 2.2 |
| SPC/E, 1000 molecules, pressure | GROMACS `md` | 263.0 ± 2.4 | 258.2 ± 2.2 | 252.2 ± 2.2 |
| TIP4P/2005, 1000 molecules, pressure | `md_gpu` | 339.8 ± 2.5 | 340.0 ± 3.7 | 335.9 ± 3.4 |
| TIP4P/2005 with NaCl, pressure | `md_gpu` | 329.1 ± 3.2 | 320.5 ± 2.4 | 323.5 ± 2.6 |
| SPC/E, 1000 molecules, temperature | `md_gpu` | 299.98 ± 0.06 | 299.93 ± 0.06 | 299.92 ± 0.06 |
| SPC/E, 1000 molecules, temperature | GROMACS `md` | 300.08 ± 0.05 | 300.06 ± 0.06 | 300.13 ± 0.06 |
| SPC/E, temperature of the full steps | `md_gpu` | 299.85 ± 0.06 | 299.38 ± 0.06 | 297.73 ± 0.06 |

</div>

- **Agreement**: the pressures of `md_gpu` and GROMACS agree at each time step. The mean difference is −2.7 ± 1.9 bar.
- **Effect of the time step**: from 0.5 to 2 fs, the pressure of SPC/E decreases by 8 ± 3 bar in `md_gpu` and by 11 ± 3 bar in GROMACS. The pressures of TIP4P/2005, with and without salt, change by less than 1.5 standard errors.
- **Full steps**: the temperature of the full steps is 2.2 K lower at 2 fs, and the difference is proportional to δt². Thus a thermostat for the full steps makes the liquid 2.2 K too warm.

<div align="center">

| Test | Result | Limit |
|---|---:|---:|
| Mean of the three axes against the scalar pressure, relative to the kinetic term (SPC/E, TIP4P/2005, SPC/Fw) | < 1e-13 | 1e-13 |
| Virial of each axis against `-dU / d ln L`, SPC/E | 6.3e-9 | 5e-6 |
| Virial of each axis against `-dU / d ln L`, TIP4P/2005 | 2.1e-6 | 5e-6 |

</div>

One configuration of a slab with 1000 SPC/E molecules (3.107 × 3.107 × 9.322 nm, PME 32 × 32 × 96, order 4, α = 3.4705 nm⁻¹), in `bar`:

<div align="center">

| Engine | P_xx | P_yy | P_zz | Mean | Scalar pressure in the log |
|---|---:|---:|---:|---:|---:|
| cluster-f64 | −472.346 | −216.344 | −152.544 | −280.411 | −280.411 |
| cluster-f32 | −472.346 | −216.344 | −152.544 | −280.411 | −280.412 |
| cluster-f64, with the term `D` | −445.1 | −250.6 | −145.6 | −280.4 | – |
| GROMACS double, `md-vv`, time step to zero | −442.5 | −252.1 | −146.4 | −280.3 | – |

</div>

- **This is the molecular pressure tensor, and GROMACS gives the atomic one.** For rigid molecules, the tensor contains only the velocities of the centers of mass and the total force on each molecule. This is an accurate definition, not an approximation. The atomic tensor also has the term `D = d/dt sum m_a s_a (ds_a/dt)`, where `s_a` is the position of an atom from the center of mass. `D` comes from the rotation of the molecules. It is zero for the sum of the three axes, and its time mean is zero for each axis. Thus the two tensors have the same time means and the same surface tension, but different values for one configuration. In this configuration it is +27, −34 and +7 bar. The third row of the table includes it, from the accurate constraint forces.
- GROMACS calculates the constraint virial from the movement in one step. The values in the table are from steps of 1 and 0.5 fs, with an error proportional to the square of the step.
- **`md_gpu`** gives the same tensor as `cluster-f64` for the same configuration, with a difference of 0.003 bar or less for each axis.

**Surface tension against GROMACS**: the slab with 1000 molecules, 300 K, 4 × 10 ns for each program, 2 fs, no correction for the tail. `md_gpu` uses the `csvr` thermostat, and GROMACS `md` uses `v-rescale` on the GPU. The errors come from the scatter of the four simulations.

<div align="center">

| Quantity | `md_gpu` | GROMACS |
|---|---:|---:|
| P_xx (bar) | −117.7 ± 0.4 | −117.7 ± 0.6 |
| P_yy (bar) | −116.8 ± 0.4 | −118.0 ± 0.7 |
| P_zz (bar) | −0.4 ± 0.6 | 0.3 ± 0.3 |
| Surface tension γ (mN/m) | 54.5 ± 0.2 | 55.0 ± 0.4 |

</div>

- The difference of γ is 1.3 standard errors.
- This `md_gpu` simulation is from before the half steps became the default. Its thermostat sets the temperature of the full steps to 300 K, and that of GROMACS `md` sets the mean of the half steps. Thus the mean of the half steps is 302.2 K in `md_gpu` and 300.0 K in GROMACS. The surface tension of water decreases with the temperature, thus a part of the difference can come from this.
- Raw data: [`stress/285/slab_gamma.json`](stress/285/slab_gamma.json).

## Correctness

<div align="center">

![LJ forces](figures/forces_lj.png)

</div>

**Figure 22.** LJ forces on the same 4000-atom configuration: relative rms difference to LAMMPS double. Dashed lines: unit round-off of `f64` (2⁻⁵³) and `f32` (2⁻²⁴).

Forces at step 0, relative rms difference:

<div align="center">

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
| SPC/Fw | rattle Vulkan GPU (RTX 5090, RTX 3060 Ti) | rattle cluster-f64 | 5.0e-6 (4.6e-5 with the code of `9c867e0`) |
| SPC/E | rattle cluster-f32 | rattle cluster-f64 | 2.7e-6 |
| SPC/Fw | rattle cluster-f32 | rattle cluster-f64 | 4.5e-6 |
| LJ/cut | rattle cluster-f64 at the positions rounded to `f32` | rattle cluster-f64 | 7.1e-6 |
| SPC/E | rattle cluster-f64 at the positions rounded to `f32` | rattle cluster-f64 | 2.6e-6 |
| SPC/Fw | rattle cluster-f64 at the positions rounded to `f32` | rattle cluster-f64 | 5.1e-7 |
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

</div>

- GROMACS default kernel: real-space Ewald term from a table (interval 8.85e-4 nm); analytical kernel: `GMX_NBNXN_EWALD_ANALYTICAL=1`.
- rattle cluster-f32 pair list: 5.9e9 pair evaluations against a brute-force list: 0 missed, 0 double.
- GPU rows: `b23936f` and later; `md_gpu --validate` on the same start states, the same values within 1 % on the two cards.
- Rows "at the positions rounded to `f32`": the difference that comes only from the rounding of the positions. For LJ and SPC/E, the `f32` engines are at this value. For SPC/Fw, the start state is already near the `f32` values; thus this row is smaller.

Structure and mean values, NVE from the same start state:

<div align="center">

| Quantity | Range over the engines | Engines |
|---|---|---|
| LJ g(r), first peak | position 1.0704 to 1.0713 σ, height 2.080 to 2.081 (standard error 0.002) | rattle f32, rattle f64, GROMACS mixed, LAMMPS, OpenMM CPU |
| SPC/E g(r), first O–O peak | position 0.27625 to 0.27629 nm, height 3.020 to 3.024 (standard error 0.003) | same |
| LJ ⟨T\*⟩ | 2.0008 to 2.0025 (standard error 0.0004) | same; HOOMD-blue 2.0020, ESPResSo 2.0018 (standard error 0.0002) |
| LJ ⟨PE⟩/N (ε) | −3.5554 to −3.5578 (standard error 0.0006) | same; HOOMD-blue −3.5571, ESPResSo −3.5566 (standard error 0.0003) |
| SPC/E ⟨T⟩ | 298.2 to 299.1 K (standard error 0.25) | rattle f32, rattle f64, GROMACS mixed, LAMMPS, OpenMM CPU |
| SPC/E ⟨PE⟩ per molecule | −46.16 to −46.19 kJ/mol (standard error 0.006) | same |

</div>

LJ: 1000 frames (500 τ) for rattle, GROMACS, LAMMPS and OpenMM; HOOMD-blue and ESPResSo: the 2000 τ drift runs from the same state.

SPC/Fw, start state e1, 100 ps each, differences to LAMMPS double (⟨T⟩ = 298.55 ± 0.12 K):

<div align="center">

| Engine | ΔT (K) | ΔPE per molecule (kJ/mol) | g(r) against LAMMPS: χ²/bin (p) |
|---|---|---|---|
| rattle cluster-f32 | +0.49 ± 0.22 | −0.019 ± 0.008 | 1.22 (0.62) |
| rattle cluster-f64 | +0.49 ± 0.24 | −0.021 ± 0.009 | 1.52 (0.15) |
| OpenMM CPU single | +0.57 ± 0.25 | −0.023 ± 0.009 | 1.63 (0.012) |
| GROMACS mixed | +1.21 ± 0.25 | −0.050 ± 0.009 | 2.44 (0.002) |

</div>

### Water with 4 sites (TIP4P/2005, TIP4P/Ice, OPC)

All engines of rattle simulate rigid water with 4 sites. The site `M` has a charge and no mass. After SETTLE, the engine calculates the position of `M` from the positions of O, H1 and H2. After the force calculation, it moves the force on `M` to these three atoms.

Differences between `cluster-f64` and GROMACS double (analytical Ewald kernel, `md-vv`, 2 fs, the same start state, 1000 molecules, r_c = 0.9 nm, PME 32³):

<div align="center">

| Model | Forces, relative rms | Potential energy, step 0 (kJ/mol) | Potential energy, step 10 (kJ/mol) |
|---|---|---|---|
| TIP4P/2005 | 1.2e-10 | 1.5e-5 | 1.6e-5 |
| TIP4P/Ice | 1.2e-10 | 2.0e-5 | 2.1e-5 |
| OPC | 1.3e-10 | 2.9e-5 | 3.0e-5 |
| SPC/E (control) | 8.2e-11 | 1.3e-5 | 1.3e-5 |

</div>

The GPU forces at step 0 differ from the `f64` forces by 3.9e-6 to 4.8e-6 (relative rms, 3 models, RTX 5070 and Arc 140V).

Drift of TIP4P/2005: NVE at 2 fs, mean temperature 313 K, 1000 molecules. The unit is 1e-7 kJ/mol/ps per atom with mass. The error is the larger of the scatter of the runs and the random walk of the energy.

<div align="center">

| Engine | Length | Slope |
|---|---|---|
| cluster-f64, before the clusters with one type of site | 1 × 1 ns | −1.2 ± 2.4 |
| cluster-f64 | 1 × 1 ns | −1.9 ± 6.5 |
| cluster-f32, before the clusters with one type of site | 3 × 2 ns | +2.2 ± 1.9 |
| cluster-f32 | 1 × 2 ns | +2.3 ± 2.0 |
| cluster-f32, `--precision mixed`, before the clusters with one type of site | 3 × 2 ns | +0.6 ± 1.2 |
| md_gpu (RTX 5070) | 3 × 2 ns | 0.0 ± 1.8 |

</div>

Time per step on the CPU in µs, best of 3, Core Ultra 9 285, 1000 molecules, r_c = 0.9 nm, PME 32³. "Fixed" is a pair list with a fixed buffer. "Default" is the automatic buffer of GROMACS.

<div align="center">

| System | Threads | rattle `f32` | rattle `mixed` | GROMACS mixed, fixed | GROMACS mixed, default | rattle `f64` | GROMACS double, fixed | GROMACS double, default |
|---|---|---|---|---|---|---|---|---|
| TIP4P/2005 | 1 | 1310 | 1336 | 1637 | **1225** | 2448 | 3060 | **2247** |
| TIP4P/2005 | 4 | **461** | 472 | 695 | 579 | **853** | 1098 | 861 |
| TIP4P/2005 | 8 | **298** | 311 | 443 | 369 | 524 | 688 | **511** |

</div>

**Clusters with one type of site.** In these models, the oxygen atom has only LJ forces, and H1, H2 and M have only Coulomb forces. Thus 6 of the 16 site pairs of two molecules have no force. Each cluster now contains only oxygen atoms or only other sites. The pair list omits two clusters that have no forces between them, and the kernel for oxygen clusters calculates only LJ. The ions of a solution have the two forces, and they are in the clusters with the charges. The time before and after this change, in µs:

<div align="center">

| System | Threads | `f32`, before | `f32`, after | `f64`, before | `f64`, after |
|---|---|---|---|---|---|
| TIP4P/2005 | 1 | 1733 | 1310 | 3245 | 2448 |
| TIP4P/2005 | 4 | 623 | 461 | 1065 | 853 |
| TIP4P/2005 | 8 | 385 | 298 | 630 | 524 |
| 2 mol/kg NaCl | 1 | 2210 | 1812 | 4202 | 3212 |
| 2 mol/kg NaCl | 4 | 774 | 625 | 1359 | 1107 |
| 2 mol/kg NaCl | 8 | 480 | 399 | 798 | 676 |

</div>

- `tools/stress/list_check.py` compared the lists with all pairs that have a force (150 states, 1 to 4 threads, `f32`, `mixed` and `f64`): 0 pairs were not in the list, and there were 0 double pairs.
- Clusters that contain only ions give no more speed. One division for the Coulomb term and 1/r also gives no more speed.
- With `--skin-outer 0.45 --skin-inner 0.08`, the `f32` times are 2 to 4 % shorter. The default values stay the same.

TIP4P/2005 on the RTX 5070 with a Core Ultra 9 285 (µs per step, best of 3, `-nb gpu -pme gpu`):

<div align="center">

| Molecules | rattle md_gpu | GROMACS `md`, 1 thread | GROMACS `md`, 4 threads | GROMACS `md-vv`, 1 thread |
|---|---|---|---|---|
| 1000 | **51.0** | 103.2 | 106.0 | 172.5 |
| 8000 | **183** | 444.7 | 327.5 | 814.6 |

</div>

GROMACS cannot use `-update gpu` with virtual sites. Thus it moves the atoms on the CPU, and each step copies data between the CPU and the GPU.

The constraint virial of rigid molecules has an exact value for each state: −Σ [2 K_rot + Σ (r_a − R) · f_a]. All engines of rattle calculate the pressure from this value, also at step 0. The unit tests compare the total virial with the derivative of the energy with respect to the box. The relative difference is 5e-6 or less for SPC/E and TIP4P/2005.

One SPC/E state after 1 step at 2 fs, in all engines: −88.75 bar (CPU) and −88.79 bar (Vulkan).

The code before used the SETTLE displacements of the last step. This gives an error from the time step. The table gives the pressure with the SETTLE virial minus the exact pressure (60 states, 1.2 ps):

<div align="center">

| Model | Time step (fs) | Difference (bar) |
|---|---|---|
| TIP4P/2005 | 2 | −21.0 ± 1.9 |
| TIP4P/2005 | 1 | −6.2 ± 1.0 |
| TIP4P/2005 | 0.5 | −1.4 ± 0.5 |
| SPC/E | 2 | −17.5 ± 1.9 |

</div>

The difference decreases approximately with the square of the time step. The 3-site and 4-site models have the same error. In a comparison of 5 states for each of 2 models, the pressure of GROMACS was also less than the exact value.

### Salt water (Madrid-2019 NaCl and TIP4P/2005)

`--water tip4p2005 --nacl N` adds `N` pairs of Na⁺ and Cl⁻ ions to TIP4P/2005 water. The ions have the Madrid-2019 parameters: charges of ±0.85 e, and a table of σ and ε for each pair of atom types. The solution has 45 pairs of ions and 1241 water molecules (2.01 mol/kg, 5054 sites, 1.072 g/cm³), r_c = 0.9 nm and PME 36³.

The first check is one state at step 0. The reference for `cluster-f64` is GROMACS double. The reference for the GPU is `f64` code.

- `cluster-f64`: forces, relative rms 1.1e-10 with the analytic Ewald kernel of GROMACS (1.1e-6 with its table). The potential energy differs by 2e-5 kJ/mol.
- `md_gpu`: forces, relative rms 3.5e-6. The potential energy differs by 0.006 kJ/mol of −85 046.

Time per step in µs, best of 3, Core Ultra 9 285 and RTX 5070. "Fixed" is a pair list with a fixed buffer. "Default" is the automatic buffer of GROMACS.

<div align="center">

| System | Threads | rattle `f32` | rattle `mixed` | GROMACS mixed, fixed | GROMACS mixed, default | rattle `f64` | GROMACS double, fixed | GROMACS double, default |
|---|---|---|---|---|---|---|---|---|
| 2 mol/kg NaCl | 1 | 1812 | 1861 | 2277 | **1696** | 3212 | 4342 | **3205** |
| 2 mol/kg NaCl | 4 | **625** | 643 | 889 | 710 | **1107** | 1458 | 1142 |
| 2 mol/kg NaCl | 8 | **399** | 413 | 559 | 464 | **676** | 936 | 716 |

</div>

<div align="center">

| Sites | rattle md_gpu | GROMACS `md`, GPU | GROMACS `md-vv`, GPU |
|---|---|---|---|
| 5054 | **70.7** | 116.7 | 205.9 |
| 40 432 | **361** | 565 | 1026 |

</div>

On the CPU, rattle `f32` is 1.14× and 1.16× faster than GROMACS with its default buffer and one rank on 4 and 8 threads. We did not measure [more ranks](#gromacs-with-more-than-one-rank). On 1 thread, GROMACS is 1.07× faster. In `f64`, the two programs have the same speed on 1 thread, and rattle is 1.03× and 1.06× faster on 4 and 8 threads. On the GPU, rattle is 1.65× and 1.56× faster than GROMACS `md`. GROMACS uses `-nb gpu -pme gpu` and 1 CPU thread. It cannot use `-update gpu` with virtual sites.

#### OpenMM CUDA on TIP4P/2005 and salt water (RTX 5070)

Time per step in µs (best of 3) and peak GPU memory on the RTX 5070 (`Core Ultra 9 285`, one host thread), with the same start states, cutoff (`0.9 nm`), Ewald parameter, and PME grids (`32³`, `64³`, `36³`, and `72³`). Tool: [`tools/openmm_water4_nacl.py`](tools/openmm_water4_nacl.py). Data: [`gpu/285_openmm_water4.jsonl`](gpu/285_openmm_water4.jsonl).

<div align="center">

| System | rattle `md_gpu` (µs) | OpenMM single (µs) | OpenMM mixed (µs) | OpenMM single / rattle | GPU memory: rattle / OpenMM single (MiB) |
|---|---:|---:|---:|---:|---|
| TIP4P/2005, 1000 molecules (4000 sites) | **33.0** | 107.0 | 121.7 | 3.24 | 22 / 186 |
| TIP4P/2005, 8000 molecules (32 000 sites) | **144.0** | 217.2 | 242.7 | 1.51 | 42 / 192 |
| 2 M NaCl, 5054 sites (Madrid-2019 + TIP4P/2005) | **48.9** | 130.4 | 145.9 | 2.66 | 24 / 310 |
| 2 M NaCl, 40 432 sites (Madrid-2019 + TIP4P/2005) | **257.1** | 317.1 | 350.6 | 1.23 | 52 / 206 |

</div>

- OpenMM uses `ThreeParticleAverageSite` for the virtual site `M`, `CustomNonbondedForce` for the Madrid-2019 pair table, and `VerletIntegrator` at 2 fs.
- On the RTX 5070, rattle `md_gpu` is 1.23 to 3.24 times faster than OpenMM single and 1.36 to 3.68 times faster than OpenMM mixed, with 4 to 13 times less GPU memory.

Drift: NVE at 2 fs, mean temperature 295 to 300 K, slope in 1e-7 kJ/mol/ps per atom with mass. The error is the larger of the scatter of the runs and the random walk of the energy.

<div align="center">

| Engine | Length | Slope |
|---|---|---|
| cluster-f32 | 2 × 2 ns | +0.4 ± 2.0 |
| cluster-f32, `--precision mixed` | 1 × 2 ns | +0.8 ± 1.1 |
| cluster-f64 | 1 × 1 ns | −0.5 (no random walk) |
| md_gpu | 3 × 3 ns | −2.5 ± 1.8 |

</div>

#### Density, diffusion and viscosity

`md_gpu` on the RTX 5070, NVE at 2 fs. There are 3 × 4 ns for the small box and 3 × 2 ns for a box with 8 times more molecules. `tools/transport.py` calculates the values at 298.15 K. D∞ comes from a linear fit of D against 1/L (two boxes), and its slope gives the viscosity (Yeh and Hummer).

<div align="center">

| 2 mol/kg NaCl | rattle, small box | rattle, large box | rattle, D∞ | Published, Madrid-2019 |
|---|---|---|---|---|
| D of water (1e-9 m²/s) | 1.598 | 1.672 | 1.746 ± 0.010 | 1.72 |
| D of Na⁺ (1e-9 m²/s) | 0.839 | 0.910 | 0.980 ± 0.009 | 0.96 |
| D of Cl⁻ (1e-9 m²/s) | 1.082 | 1.161 | 1.241 ± 0.012 | 1.21 |
| Viscosity (mPa·s) | – | – | 1.24 ± 0.05 | 1.27 |

</div>

The published values are from arXiv 2512.22571 (r_c = 1.0 nm, 4440 molecules, Green–Kubo viscosity). Pure TIP4P/2005 gives D∞ = 2.31 ± 0.02 and a viscosity of 0.85 ± 0.05 mPa·s. The values in arXiv 1204.2501 are 2.49 ± 0.06 and 0.83 ± 0.07 mPa·s.

**Density at 1 bar:** 1.0725 ± 0.0002 g/cm³, from 10 NVE runs at 3 densities and an analytic tail correction of −321 bar. Constant-pressure MD with GROMACS gives 1.0727 ± 0.0005 g/cm³ (4 ns).

**The temperature scale is important.** For the simulations in this section, rattle calculated the temperature from the velocities at full steps. GROMACS `md` uses the mean kinetic energy of the two half steps. For the same mean potential energy at 2 fs, the first temperature is 2.3 K lower for the solution and 2.5 K lower for pure water. Rattle now has the definition of GROMACS as its default, and the last column of the log (`T_full`) gives the other temperature. All values in this section use the scale of GROMACS. Without this correction, D is 5 % too large in comparison with GROMACS. With it, the two programs agree for the same small box:

<div align="center">

| D of water, small box (1e-9 m²/s) | rattle | GROMACS `md`, 2 × 4 ns |
|---|---|---|
| 2 mol/kg NaCl | 1.598 ± 0.009 | 1.597 ± 0.010 |
| Pure TIP4P/2005 | 2.078 ± 0.011 | 2.087 ± 0.010 |

</div>

## Stress tests

These tests use the settings of the main benchmark at other state points: cold water, and a hot dense LJ fluid. Core Ultra 9 285 and RTX 5070. The reference columns are new measurements with the same programs at the usual state points. Scripts: [`tools/stress/`](tools/stress/). Raw data: [`stress/285/`](stress/285/). Results: `stress_tests` in [`data.json`](data.json).

- Cold water: SPC/E, 1000 molecules, 0.985 g/cm³, 5 ns at 240 K in GROMACS, then NVE. The mean temperature of the NVE runs is 238 K.
- Hot LJ: T\* = 4.0, ρ\* = 0.85, 4000 and 32 000 atoms, dt = 0.005 τ.

### Speed at the stress points

Time per step in µs, best of 3, MD loop only. In each cell: reference → stress point.

<div align="center">

| Engine | SPC/E, 299 K → 238 K | LJ 4000, T\* 2 → 4 | LJ 32 000, T\* 2 → 4 |
|---|---|---|---|
| **RTX 5070, 1 host thread** | | | |
| rattle Vulkan | 50.2 → 50.1 | 24.7 → 31.4 | 55.7 → 92.8 |
| GROMACS md (leap-frog) | 41.0 → 40.5 | 24.6 → 32.4 | 88.7 → 153 |
| GROMACS md-vv | 123 → 122 | 56.7 → 67.8 | 231 → 297 |
| OpenMM single | 78.1 → 78.0 | 55.6 → 62.5 | 90.3 → 98.1 |
| OpenMM mixed | 90.6 → 90.4 | 57.1 → 64.2 | 100 → 108 |
| **CPU, 1 thread** | | | |
| rattle cluster-f32 | 1164 → 1121 | 238 → 320 | 1926 → 2444 |
| rattle cluster-f32 mixed | 1176 → 1146 | 243 → 315 | 1907 → 2411 |
| rattle cluster-f64 | 2351 → 2273 | 363 → 483 | 3008 → 3878 |
| GROMACS mixed | 1182 → 1168 | 258 → 291 | 2034 → 2276 |
| GROMACS mixed, default buffer | 903 → 895 | 216 → 253 | 1708 → 2003 |
| GROMACS double | 2413 → 2392 | 468 → 546 | 3748 → 4322 |
| OpenMM CPU | 5201 → 5004 | 1240 → 1501 | 9960 → 12 162 |
| **CPU, 4 threads** | | | |
| rattle cluster-f32 | 409 → 397 | 93.5 → 117 | 689 → 862 |
| rattle cluster-f32 mixed | 422 → 410 | 95.4 → 120 | 702 → 881 |
| rattle cluster-f64 | 777 → 749 | 159 → 200 | 1251 → 1573 |
| GROMACS mixed | 544 → 544 | 135 → 135 | 683 → 745 |
| GROMACS mixed, default buffer | 429 → 415 | 125 → 128 | 576 → 677 |
| GROMACS double | 879 → 891 | 193 → 220 | 1182 → 1310 |
| OpenMM CPU | 2105 → 2026 | 546 → 647 | 4336 → 5503 |

</div>

- The usual GROMACS CPU rows have a fixed buffer (LJ: 0.3 σ) and a new list every 10 steps. "Default buffer": the list radius comes from `verlet-buffer-tolerance = 0.005`. At T\* = 4 this buffer is only 0.095 σ.
- The GROMACS lists permit a small number of missed pairs. The rattle lists are exact. Thus the two programs do not do the same work, and the difference increases with the temperature.
- The spread of the three runs is 5 % or less in most CPU rows. It is up to 17 % for rattle with 1 thread and 32 000 atoms, and up to 9 % for GROMACS with 4 threads and 4000 atoms.

### Steps for each pair list

Steps between two new lists. For the CPU: outer list / prune of the inner list, `cluster-f32`, 4 threads.

<div align="center">

| System | CPU, reference | CPU, stress point | GPU, reference | GPU, stress point |
|---|---|---|---|---|
| SPC/E 3000 | 18.5 / 5.1 | 26.1 / 5.8 | 15.0 | 18.9 |
| LJ 4000 | 18.2 / 4.6 | 12.6 / 3.2 | 8.0 | 4.1 |
| LJ 32 000 | 15.9 / 4.0 | 11.8 / 3.0 | 6.0 | 3.0 |

</div>

- Hot LJ, 32 000 atoms: the GPU examines the list every 3 steps, and each check makes a new list. This is the primary cause of the longer step.
- The default GPU buffers are best at T\* = 2, but not at T\* = 4. The best list settings for hot LJ (10 000 steps, best of 3, 0 list errors):

<div align="center">

| Atoms | Default (buffer, steps between checks) | Best | Gain |
|---|---|---|---|
| 4000 | 31.4 µs (0.63 σ, 4) | 29.1 µs (0.45 σ, 4) | 7 % |
| 32 000 | 92.9 µs (0.45 σ, 3) | 76.5 µs (0.63 σ, 3) | 18 % |

</div>

- With a buffer of 0.3 σ and a check every 4 steps, hot atoms move too far. `md_gpu` then stops with an error, as specified.
- Cold water: an outer buffer of 0.31 nm gives the same interval as 0.35 nm at 299 K (18.4 and 18.3 steps). This is 11 % less, the same as the ratio of the thermal speeds.
- On the GPU, 0.10 nm at 238 K gives 15.7 steps, and 0.112 nm at 299 K gives 14.9 steps.
- A smaller buffer gives almost no speed: 1 % on the GPU. On the CPU, a larger outer buffer (0.45 nm, inner 0.08 nm) is 3 % faster at the two temperatures. The default values stay the same.

### Pair-list check

Each examined state compares the list with all pairs of the system. The CPU check uses a test copy of the engine source ([`tools/stress/list_check.py`](tools/stress/list_check.py)). As a control, one removed pair and one double pair in each state were found.

<div align="center">

| System | Engine | States | Pairs in the cut-off | Missed | Double |
|---|---|---|---|---|---|
| LJ 4000, T\* = 4 | md_gpu | 200 | 43 782 368 | 0 | 0 |
| LJ 32 000, T\* = 4 | md_gpu | 200 | 350 397 380 | 0 | 0 |
| SPC/E, 238 K | md_gpu | 200 | 179 402 350 | 0 | 0 |
| LJ 4000, T\* = 4 | cluster-f32 | 400 | 43 782 656 | 0 | 0 |
| LJ 4000, T\* = 4 | cluster-f64 | 400 | 43 779 010 | 0 | 0 |
| Slab, SPC/E, 3000 atoms | md_gpu | 200 | 157 629 824 | 0 | 0 |
| Slab, SPC/E, 24 000 atoms | md_gpu | 200 | 1 354 009 692 | 0 | 0 |
| LJ 32 000, T\* = 4 | cluster-f32 | 300 | 262 795 090 | 0 | 0 |
| LJ 32 000, T\* = 4 | cluster-f64 | 60 | 52 565 043 | 0 | 0 |
| SPC/E, 238 K | cluster-f32 | 200 | 89 733 384 | 0 | 0 |
| SPC/E, 238 K | cluster-f32 mixed | 200 | 89 733 266 | 0 | 0 |
| SPC/E, 238 K | cluster-f64 | 200 | 89 728 210 | 0 | 0 |

</div>

- No GPU list was too small. The CPU lists have no fixed size.
- In `f32`, some pairs are at the cut-off to within the rounding of the positions (r² ± 3e-5). There, the engine and the check can disagree. These pairs are not in the table: 311 (LJ 4000), 1829 (LJ 32 000) and about 5070 (SPC/E). The potential is zero at the cut-off.

### Drift of cold water

3 × 2 ns NVE for each engine and temperature, 2 fs. Slope in 1e-7 kJ/mol/ps per atom. The error is the larger of the scatter of the runs and the random walk of the energy.

<div align="center">

| Engine | 238 K | 299 K |
|---|---|---|
| cluster-f32 | −0.5 ± 1.1 | +1.2 ± 1.6 |
| cluster-f32, `--precision mixed` | −0.5 ± 0.7 | −1.0 ± 0.9 |
| md_gpu | −1.7 ± 1.3 | +0.4 ± 2.2 |

</div>

No slope is different from zero by more than 1.3 errors. Thus the lower thermal speed does not make the `f32` rounding drift larger at this resolution. The random walk of the energy is smaller at 238 K for all three engines.

### Water slabs

SPC/E liquid between two layers of vapor, 300 K, in a box of 1 × 1 × 3: 3000 atoms (3.107 × 3.107 × 9.322 nm, PME 32 × 32 × 96) and 24 000 atoms (6.215 × 6.215 × 18.644 nm, PME 64 × 64 × 192). The tables also give the liquid without a surface, with the same number of atoms in a cube. Script: [`tools/stress/slab.py`](tools/stress/slab.py). Time per step in µs, best of 3, MD loop only, for commit `dfec42e`. [`deep_dive`](../deep_dive/) gives the reasons for the differences between rattle and GROMACS.

<div align="center">

| RTX 5070, 1 host thread | Slab, 3000 atoms | Slab, 24 000 atoms | Liquid, 3000 atoms | Liquid, 24 000 atoms |
|---|---:|---:|---:|---:|
| rattle Vulkan | 60.0 | 241 | 50.2 | 178 |
| GROMACS md (leap-frog) | 42.4 | 163 | 40.6 | 148 |
| GROMACS md-vv | 120 | 432 | 123 | 410 |
| OpenMM single | 85.1 | 181 | 78.2 | 165 |
| OpenMM mixed | 97.8 | 198 | 90.7 | 183 |

</div>

The two GROMACS rows use the default buffer.

<div align="center">

| Core Ultra 9 285, 1 / 4 / 8 threads | Slab, 3000 atoms | Slab, 24 000 atoms | Liquid, 3000 atoms | Liquid, 24 000 atoms |
|---|---:|---:|---:|---:|
| rattle cluster-f32 | 1162 / 413 / 276 | 10 114 / 3265 / 2003 | 1167 / 402 / 264 | 9315 / 2944 / 1741 |
| rattle cluster-f32 mixed | 1178 / 424 / 289 | 10 303 / 3383 / 2134 | 1190 / 416 / 279 | 9577 / 3058 / 1847 |
| rattle cluster-f64 | 2360 / 793 / 523 | 20 999 / 7236 / 4469 | 2298 / 785 / 521 | 18 612 / 6125 / 3580 |
| GROMACS mixed | 1193 / 616 / 424 | 10 442 / 3993 / 2232 | 1181 / 540 / 337 | 9079 / 2889 / 1703 |
| GROMACS mixed, default buffer | 957 / 548 / 383 | 8366 / 3301 / 1887 | 902 / 422 / 299 | 6980 / 2306 / 1384 |
| GROMACS double | 2299 / 952 / 589 | 21 187 / 7585 / 4247 | 2406 / 891 / 532 | 18 985 / 5693 / 3107 |
| OpenMM CPU | 4978 / 2050 / 1239 | 41 210 / 14 812 / 8905 | 5184 / 2106 / 1215 | 37 693 / 12 780 / 7078 |

</div>

- **GPU**: GROMACS `md` is the fastest, 1.4 times faster than rattle for the slab with 3000 atoms and 1.5 times for 24 000 atoms. For the liquid, it is 1.2 times faster. OpenMM (single) is slower than rattle for 3000 atoms. For 24 000 atoms, it is faster: 1.3 times for the slab and 1.1 times for the liquid.
- **CPU**: GROMACS uses one rank here. With more ranks, it is faster than rattle, except for the small slab: see [GROMACS with more than one rank](#gromacs-with-more-than-one-rank).
- **CPU, `f32`, one rank**: rattle is the fastest with 4 and 8 threads for 3000 atoms. For the slab with 24 000 atoms, rattle and GROMACS with its default buffer have the same speed with 4 threads, and GROMACS is 1.06 times faster with 8. For the liquid with 24 000 atoms, GROMACS with its default buffer is 1.3 times faster with 1, 4 and 8 threads, and with the equal buffer the two have almost the same speed (2 % difference). With 1 thread, GROMACS with its default buffer is the fastest for all systems.
- **CPU, `f64`, one rank**: rattle and GROMACS double have almost the same speed with 1 thread. With 4 threads, rattle is 1.2 times faster for the slab with 3000 atoms and 1.05 times for 24 000 atoms. With 8 threads, rattle is 1.1 times faster for 3000 atoms, and GROMACS is 1.05 times faster for 24 000 atoms. For the liquid with 24 000 atoms, GROMACS is 1.1 times faster with 4 threads and 1.2 times with 8.
- **Threads**: with 4 threads, `cluster-f32` is 2.8 times faster than with 1 thread, and with 8 threads 4.2 times (slab, 3000 atoms). For the slab with 24 000 atoms, the values are 3.1 and 5.0 times. The liquid gives 2.9 and 4.4 times (3000 atoms), and 3.2 and 5.4 times (24 000 atoms). Thus the vapor does not decrease the scaling.
- **Pair list on the GPU**: a new list every 14.3 steps for 3000 atoms (15.0 in the liquid without a surface), and every 8.4 steps for 24 000 atoms, which has a smaller buffer (0.080 and not 0.112 nm). No list was too small. In 200 examined steps of each slab, the list had 0 missed and 0 double pairs.

**The FFT is the largest part of the step, and the empty cells are only a small part.** In one configuration, 55 % (3000 atoms) and 65 % (24 000 atoms) of the cells of the GPU cell grid contain no molecule. `--profile-split` gives the parts of a step. Its barriers add some time:

<div align="center">

| Part of the step (µs) | 3000 atoms | 24 000 atoms |
|---|---:|---:|
| FFT, 5 passes | 28.8 (38 %) | 100.4 (39 %) |
| Pair forces | 14.4 (19 %) | 74.4 (29 %) |
| PME spread and gather | 12.3 (16 %) | 44.9 (17 %) |
| Pair list, with all cells | 6.5 (8 %) | 22.7 (9 %) |
| Other parts | 14.6 (19 %) | 16.9 (7 %) |

</div>

The PME grid also fills the vapor, thus it has three times more points than the grid of the liquid without a surface. An earlier profile of that liquid ([data](gpu_profile/)) gives 22.5 µs (3000 atoms) and 47.6 µs (24 000 atoms) for the FFT. Thus the FFT of the slab takes 1.3 and 2.1 times longer. The empty cells are only in the pair list, which is 9 % of the step.

### Three box lengths: no cost for a cube

Each engine has three box lengths and three PME grid sizes. A cube gives the same digits as before (24 test cases on the CPU). The table gives the time per step on the Core Ultra 9 285 (4 threads) and the RTX 5070, before (`3d7ae34`) and after. The change also includes the LJ/spline potential. These builds have one codegen unit for the CPU engines.

| System | Engine | Before (µs) | After (µs) | Median of the pairs (%) |
|---|---|---:|---:|---:|
| LJ/cut, 4000 atoms | cluster-f32 | 94.0 | 94.4 | −0.31 |
| LJ/cut, 4000 atoms | cluster-f64 | 152.1 | 153.7 | +0.51 |
| SPC/E, 3000 atoms | cluster-f32 | 399.0 | 401.4 | +0.46 |
| SPC/E, 3000 atoms | cluster-f64 | 766.9 | 765.4 | +0.07 |
| LJ/cut, 4000 atoms | `md_gpu` | 29.3 | 29.3 | +0.11 |
| SPC/E, 3000 atoms | `md_gpu` | 57.3 | 57.1 | +0.03 |

**The compiler option is important.** With the default number of codegen units, SPC/E on 4 threads (`cluster-f32`) became 7 % slower on the 285, but 4 % faster on the Core Ultra 7 258V. The two versions do the same work: timers in each phase showed no difference. With `-C codegen-units=1`, the two versions have the same speed. Thus the build scripts now use this option.

## Memory

<div align="center">

![Peak memory, Core Ultra 7 258V](figures/memory.png)

</div>

**Figure 23.** Peak resident memory of the process, Core Ultra 7 258V, 1 thread unless stated, no GPU memory: (a) LJ, 4000 atoms; (b) SPC/E, 1000 molecules.

Peak resident memory of the process (MB), Core Ultra 7 258V, 1 thread, short runs. rattle cluster engines: set-up without scalar forces (`e981d1c`: LJ 12.4, SPC/E 25.0, SPC/Fw 24.9; 8 threads: 12.4, 28.5, 28.2):

<div align="center">

| Engine | LJ | SPC/E | SPC/Fw |
|---|---|---|---|
| rattle cluster-f32 | 11.8 | 11.9 | 11.8 |
| rattle cluster-f64 | 11.8 | 11.9 | 11.9 |
| rattle cluster-f32, 8 threads | 11.8 | 13.7 | 13.1 |
| rattle Vulkan GPU (host) | 15.7 | 15.7 | 15.9 |
| LAMMPS | 32.3 | 48.1 | 46.9 |
| GROMACS mixed | 113.1 | 116.2 | 117.0 |
| OpenMM CPU (Python process) | 143.4 | 144.6 | – |

</div>

A Python process that only imports OpenMM: 137 MB.

Peak resident memory (MB), Core i5-12600K, 1 thread, short runs; GPU: increase of the used GPU memory (`nvidia-smi`) during the run. rattle: set-up without scalar forces, also in `md_gpu` (set-up of `eba3adf`, with scalar forces: cluster engines 11.9 / 25.2 / 25.2, `md_gpu` 129.8 / 150.8 / 150.9 MB):

<div align="center">

| Engine | LJ | SPC/E | SPC/Fw |
|---|---|---|---|
| rattle cluster-f32 | 12.4 | 12.4 | 12.4 |
| rattle cluster-f64 | 12.4 | 12.5 | 12.4 |
| rattle Vulkan GPU | 127.2 + 40 GPU | 129.9 + 39 GPU | 130.0 + 39 GPU |
| GROMACS double | 18.6 | 23.4 | 23.6 |
| HOOMD-blue GPU | 658.0 + 339 GPU | 701.3 + 363 GPU | 694.7 + 357 GPU |
| HOOMD-blue CPU | 494.5 | 510.0 | 505.6 |
| ESPResSo | 114.0 | 130.8 | 131.2 |

</div>

GPU memory of `md_gpu`, SPC/E: 39 MB for the GPU code before and after the change of 2026-12-21, with the same measurement. The earlier values (16 and 30 MB) came from a different measurement. The host memory of `md_gpu` on the 12600K is mostly the NVIDIA driver (258V, Intel driver: 15.7 MB).

<div align="center">

![Memory against system size](figures/memory_scaling.png)

</div>

**Figure 24.** Peak resident memory against system size (1×, 2× and 3× the box in each direction), Core Ultra 7 258V, 1 thread: (a) LJ, (b) SPC/E. Solid line: rattle cluster-f32 with the set-up without scalar forces. Dashed line: rattle `e981d1c`. rattle cluster-f64: see the table.

Peak MB, Core Ultra 7 258V, 1 thread:

<div align="center">

| Engine | LJ 4000 | LJ 32000 | LJ 108000 | SPC/E 3000 | SPC/E 24000 | SPC/E 81000 |
|---|---|---|---|---|---|---|
| rattle cluster-f32 | 11.8 | 14.7 | 43.7 | 11.8 | 30.4 | 96.3 |
| rattle cluster-f64 | 11.9 | 20.2 | 60.8 | 11.8 | 48.8 | 142.6 |
| rattle cluster-f32, `e981d1c` | 12.4 | 41.1 | 131.1 | 24.8 | 178.5 | 596.0 |
| rattle cluster-f64, `e981d1c` | 12.4 | 45.2 | 150.9 | 24.8 | 178.7 | 595.9 |
| GROMACS mixed | 109.9 | 113.2 | 134.2 | 113.7 | 125.7 | 165.8 |
| LAMMPS | 32.5 | 45.7 | 82.9 | 48.0 | 136.4 | 336.9 |
| OpenMM CPU | 139.2 | 158.6 | 226.3 | 142.6 | 185.6 | 324.6 |

</div>

- Memory for each added atom (kB): LJ: rattle 0.31 (`e981d1c`: 1.14), GROMACS 0.23, LAMMPS 0.48, OpenMM 0.84. SPC/E: rattle 1.11 (`e981d1c`: 7.3), GROMACS 0.67, LAMMPS 3.7, OpenMM 2.3.
- rattle keeps the pair list of the scalar `System` of the set-up (`Vec<usize>`, fixed row length) for the full run; the cluster engines do not use it. Patch 4 (`eba3adf`), resident memory during the run: SPC/E 81000 atoms `f32` 491 → 140 MB, `f64` 542 → 186 MB; LJ 108000 atoms `f32` 130 → 57 MB, `f64` 148 → 76 MB; results bit-identical. Peak for water with the patch: 595 MB (one force calculation of the set-up with the scalar engine).
- Set-up without scalar forces (`md_sim` with a cluster engine, no `--equil`, no `--dump-state`): the scalar `System` does not calculate forces and does not assemble its pair list. Same binary and start state, peak MB, old set-up → new set-up: SPC/E 81000 atoms `f32` 596.5 → 95.6, `f64` 596.6 → 141.9; LJ 108000 atoms `f32` 120.6 → 43.6, `f64` 140.7 → 60.5. Energy output identical.

## Defects and patches (rattle-md)

<div align="center">

| # | Defect | Effect | Evidence | Patch / status |
|---|---|---|---|---|
| 1 | GPU engine: the master copy of the positions is not put back into the box | Coordinates grow when atoms leave the box; the `f32` rounding grows with the coordinate | SPC/E 10 ns, RTX 5090: +116 kJ/mol, with the patch +36 kJ/mol (linear). LJ state moved by 64 box lengths: energy +20 % in 1000 τ; with the patch the same as the original state | wrap patch |
| 2 | CPU and GPU: SETTLE uses the time step as `f64`, the position update as `f32` | +3.4 kJ/mol per ns at 2 fs for the box (sign and size change with the time step) | GPU with patches 1 and 2: −0.03e-6 ± 0.18e-6 per atom in 10 ns | time-step patch |
| 3 | CPU cluster engines: wrong forces for a start state with atoms well outside the box | Atoms one box length outside: LJ goes to NaN, SPC/E heats to 400 K, no error message (scalar engine correct) | With the patch the results are correct; states in the box: bit-identical | wrap on load |
| 4 | The scalar pair list of the set-up stays in memory; the set-up calculates forces with the scalar engine | 7.3 kB for each water atom; 491 MB for 81000 atoms, peak 596 MB | With the patch 140 MB during the run; with the set-up without scalar forces, peak 96 MB; bit-identical results | release of the scalar pair list; set-up without scalar forces: a later commit (`System::from_state_without_forces`) |
| 5 | `md_gpu` takes the charges from the state file, `md_sim` from the water model | A state file with other charges gives a different system on the GPU, no warning | First SPC/Fw start states | later commit: `md_sim` and `md_gpu` use the charges of the model; other charges in the state file give an error (`--state-charges`: the charges of the file, CPU only) |
| 6 | Cluster engines: the summary line prints the values of the last sample with the labels of averages (`<KE*>`, `<T*>`) | The "mean" values in the log are wrong | Energy log of the same run | later commit: means of the log samples, also in `md_gpu` |
| 7 | Runs with 2 or more threads are not bitwise reproducible | Two runs with the same input give different trajectories | 5 runs of 1000 steps: 5 different final states; with the patch: 1 (4 and 8 threads, all engines and systems) | later commit: `--deterministic yes`, not the default (cost: 0 to 5 % with equal cores, up to 2 times with P- and E-cores); see the next section |
| 8 | CPU `f32` engine: the wrap uses the `f32` box length, SETTLE and PME the `f64` box length | −1.8 kJ/mol per ns at 2 fs for this box; up to 6 times larger, either sign, for other boxes | Mismatch × 21: −36.6 kJ/mol per ns; × −19: +34.9; with patches 2 and 8: +0.2 ± 1.0 | box-length patch |
| 9 | CPU cluster engines: in a very small box, the pair list does not include the pairs between a cluster and its `Z` image | 108 LJ atoms (the default of `md_sim`), `cluster-f32`: PE 1.9 ε too high; jumps of the total energy, max\|dE/E0\| = 9e-2 to 1.2 | All-pairs, `nlist` and `cluster-f64` on the same state: PE −513.157; `cluster-f32` −511.229, with the patch −513.157. The benchmark systems of this README do not have this defect | later commit: the list includes the `+L` `Z` image of each cluster |

</div>

### Bitwise reproducible runs (defect 7)

- Cause: in `run_nve_parallel` the threads take chunks of work from shared counters. Thus each thread does different chunks in each run.
- Each thread adds its forces and PME charges into a separate buffer. A different set of chunks gives a different summation order, thus a different rounding.
- Parts with this effect, both cluster engines: the tiles in one cluster, the pair tiles, the exclusion tiles and the PME spread. `cluster-f32` also: the outer pair list, because the lists of the threads are joined in thread order.
- Parts without this effect: SETTLE and the FFT lines (each atom or grid line is written one time), and the reductions (thread buffers in thread order).
- Patch: `--deterministic yes` (`set_deterministic`). Thread t does the chunks t, t + n, t + 2n, … (n threads) in each run. The chunk size is not changed.
- Runs with the same number of threads then give the same bits. Runs with a different number of threads do not.

Test: 5 runs of 1000 steps for each engine, system and setting. Numbers: different final states (`--dump-final`) and different energy logs in the 5 runs; 1 = all runs the same.

<div align="center">

| Engine | Threads | Hardware | `--deterministic no`: states, logs (LJ, SPC/E, SPC/Fw) | `--deterministic yes`: states, logs (LJ, SPC/E, SPC/Fw) |
|---|---|---|---|---|
| cluster-f32 | 4 | 258V | 5, 5; 5, 5; 5, 5 | 1, 1; 1, 1; 1, 1 |
| cluster-f64 | 4 | 258V | 5, 5; 5, 5; 5, 1 | 1, 1; 1, 1; 1, 1 |
| cluster-f32, mixed | 4 | 258V | 5, 5; 5, 5; 5, 5 | 1, 1; 1, 1; 1, 1 |
| cluster-f32 | 8 | 12600K (6 P + 2 E) | 5, 5; 5, 5; 5, 5 | 1, 1; 1, 1; 1, 1 |
| cluster-f64 | 8 | 12600K (6 P + 2 E) | 5, 5; 5, 5; 5, 1 | 1, 1; 1, 1; 1, 1 |
| cluster-f32, mixed | 8 | 12600K (6 P + 2 E) | 5, 5; 5, 5; 5, 5 | 1, 1; 1, 1; 1, 1 |
| cluster-f32 | 8 | 285 (8 P) | 5, 5; 5, 5; 5, 5 | 1, 1; 1, 1; 1, 1 |
| cluster-f64 | 8 | 285 (8 P) | 5, 5; 5, 5; 5, 1 | 1, 1; 1, 1; 1, 1 |
| cluster-f32, mixed | 8 | 285 (8 P) | 5, 5; 5, 5; 5, 5 | 1, 1; 1, 1; 1, 1 |

</div>

- `cluster-f64`, SPC/Fw, `no`: the 5 energy logs are the same in the output, but the final states are different.

Cost of `--deterministic yes`: time per step, best of 5 runs; the two settings run one after the other.

<div align="center">

| Hardware | Threads (cores) | LJ 4 000 | LJ 32 000 | SPC/E 3 000 | SPC/E 24 000 |
|---|---|---|---|---|---|
| 258V | 4 (4 P) | +1.6 % | +5.4 % | +4.4 % | +3.8 % |
| 12600K | 4 (4 P) | +0.2 % | −0.2 % | −0.1 % | −0.5 % |
| 12600K | 8 (6 P + 2 E) | +82 % | +85 % | +118 % | +98 % |
| 285 | 4 (4 P) | −1.6 % | −2.1 % | +1.4 % | −0.2 % |
| 285 | 8 (8 P) | +0.5 % | +0.2 % | +1.9 % | +0.0 % |

</div>

- With P-cores and E-cores, the fixed chunks give the slow cores the same work as the fast cores. The fast threads then wait at each barrier. Shared counters give more chunks to the fast threads.
- With P-cores only, the cost is 2 % or less on the 12600K and the 285, but up to 5.4 % on the 258V. Thus the default stays `--deterministic no`.
- A schedule with the same bits and shared counters needs one buffer for each chunk, summed in chunk order. This is not tested.

### Total momentum

Without removal, the total momentum $\lvert P_\mathrm{cm} \rvert$ of the water systems increases from 3e-6 to 50–190 u nm/ps in 1–2 ns. This also occurs in `f64`. The kinetic energy of the center of mass is 0.07–0.97 kJ/mol at the end. `--comm-every N` (`md_sim` and `md_gpu`) removes the velocity of the center of mass after every N steps, as GROMACS `comm-mode = Linear`. The default is N = 100, the same as the GROMACS defaults `comm-mode = Linear` and `nstcomm = 100`. All rattle simulations of this benchmark use N = 0 (`--comm-every 0`), the same as `comm-mode = None` in the GROMACS simulations.

Table: N = 0 (no removal) against N = 100 (removal), the same start states, Core Ultra 9 275HX and RTX 5090 Laptop GPU. Units of $\lvert P_\mathrm{cm} \rvert$: u nm/ps. Drift: slope of the total energy of the box, 1 standard error from D.

<div align="center">

| Model | Engine | Time (ns) | \|P_cm\| at end, no removal (u nm/ps) | \|P_cm\| at end, removal (u nm/ps) | Drift, no removal (kJ/mol/ns) | Drift, removal (kJ/mol/ns) | D, no removal (kJ²/mol²/ps) | D, removal (kJ²/mol²/ps) |
|---|---|---|---|---|---|---|---|---|
| SPC/E | `cluster-f32`, 4 threads | 2 | 187 | 7.2e-5 | −1.21 ± 0.79 | +0.35 ± 0.45 | 0.0010 | 0.0003 |
| SPC/E | `cluster-f64`, 4 threads | 2 | 138 | 5.7e-13 | +0.02 ± 0.31 | +0.25 ± 0.57 | 0.0002 | 0.0005 |
| SPC/E | Vulkan, RTX 5090 Laptop | 2 | 140 | 1.3e-4 | −0.16 ± 1.29 | −0.36 ± 0.47 | 0.0028 | 0.0004 |
| SPC/Fw | `cluster-f32`, 4 threads | 1 | 117 | 1.2e-4 | +2.09 ± 3.53 | −0.69 ± 3.69 | 0.0104 | 0.0113 |
| SPC/Fw | `cluster-f64`, 4 threads | 1 | 49 | 5.9e-13 | +0.13 ± 1.69 | −0.87 | 0.0024 | no value |
| SPC/Fw | Vulkan, RTX 5090 Laptop | 2 | 95 | 3.1e-5 | +5.51 ± 4.86 | +3.49 ± 3.15 | 0.0394 | 0.0166 |

</div>

- With removal, $\lvert P_\mathrm{cm} \rvert$ stays at the rounding error of the engine: about 1e-4 (`f32`) and 6e-13 (`f64`).
- In the six pairs, the difference of the drift is less than 2 standard errors.
- D is smaller with removal in three pairs and not smaller in two. Each pair has only one simulation, thus this result is not sure.
- "No value": in 1 ns, the mean square change of the energy does not increase with the time interval.

## Integrators (`f64` test-bed)

<div align="center">

![Integrators for water](figures/integrators_water.png)

</div>

**Figure 25.** Integrators for water at equal cost (`f64` test-bed with the force code, pair lists and SETTLE of rattle; 1000 molecules, PME). (a, b) Fluctuation of the total energy. (c, d) Bias of the potential energy, 1 standard error: the difference from the value for a time step of zero. For SPC/E, this value comes from velocity Verlet at 0.5 fs. For SPC/Fw, it is the weighted mean of velocity Verlet at 0.25 fs and PEFRL at 1 fs (four forces in each step). Labels: time step. The two processed schemes use the 7-substep processor (see [Processed schemes at equal cost](#processed-schemes-at-equal-cost)).

<div align="center">

| System | Scheme | Time step (fs) | Force evaluations per ps | Fluctuation of E (kJ/mol) | Bias of U (J/mol per molecule) | Mode temperature − T (K) | Runs |
|---|---|---|---|---|---|---|---|
| SPC/E | velocity Verlet | 0.5 | 2000 | 0.0991 | +0.0 ± 8.4 | +0.23 | 2 |
| SPC/E | velocity Verlet | 1 | 1000 | 0.285 | +5.1 ± 7.0 | −0.57 | 2 |
| SPC/E | velocity Verlet | 2 | 500 | 1.11 | +33.3 ± 7.0 | −1.13 | 2 |
| SPC/E | velocity Verlet | 2.5 | 400 | 1.73 | +38.3 ± 12.8 | −2.03 | 1 |
| SPC/E | velocity Verlet | 3 | 333 | 2.53 | +78.9 ± 6.9 | −2.70 | 2 |
| SPC/E | velocity Verlet | 4 | 250 | 4.58 | +141.3 ± 6.9 | −4.60 | 2 |
| SPC/E | velocity Verlet | 5 | 200 | 6.98 | +229.6 ± 13.7 | −7.99 | 1 |
| SPC/E | velocity Verlet | 6 | 167 | 10.4 | +357.8 ± 12.9 | −11.19 | 1 |
| SPC/E | two-stage, λ = 0.1932 | 2 | 1000 | 0.112 | −2.5 ± 12.8 | −0.84 | 1 |
| SPC/E | two-stage, λ = 0.1932 | 4 | 500 | 0.339 | +5.0 ± 7.1 | −0.13 | 2 |
| SPC/E | two-stage, λ = 0.1932 | 5 | 400 | 0.509 | +13.5 ± 15.6 | −0.32 | 1 |
| SPC/E | two-stage, λ = 0.1932 | 6 | 333 | 0.728 | +22.9 ± 7.0 | −0.63 | 2 |
| SPC/E | two-stage, λ = 0.1932 | 8 | 250 | 1.64 | +63.5 ± 12.2 | −1.14 | 1 |
| SPC/E | two-stage, λ = 0.1932 | 10 | 200 | 13.1 | +999.0 ± 88.8 | −1.71 | 1 |
| SPC/Fw | velocity Verlet | 0.25 | 4000 | 0.414 | −4.8 ± 6.4 | +3.60 | 2 |
| SPC/Fw | velocity Verlet | 0.5 | 2000 | 1.72 | +23.2 ± 7.5 | −0.23 | 2 |
| SPC/Fw | velocity Verlet | 0.75 | 1333 | 3.89 | +70.7 ± 12.9 | −7.63 | 1 |
| SPC/Fw | velocity Verlet | 1 | 1000 | 7.02 | +170.4 ± 6.5 | −10.42 | 2 |
| SPC/Fw | velocity Verlet | 1.5 | 667 | 17.3 | +436.7 ± 10.4 | −31.90 | 1 |
| SPC/Fw | velocity Verlet | 2 | 500 | 35.4 | +1102.9 ± 11.6 | −53.16 | 1 |
| SPC/Fw | two-stage, λ = 0.1932 | 1 | 2000 | 0.112 | −3.0 ± 5.6 | −1.09 | 2 |
| SPC/Fw | two-stage, λ = 0.1932 | 2 | 1000 | 1.21 | −6.2 ± 6.0 | −0.52 | 2 |
| SPC/Fw | two-stage, λ = 0.1932 | 3 | 667 | 12.6 | −239.7 ± 10.4 | +35.24 | 1 |

</div>

Mode temperature: $T_\mathrm{rot}$ (SPC/E) or $T_\mathrm{stretch}$ (SPC/Fw). Fluctuation: standard deviation of the total energy in 0.5 ps blocks. Bias: the difference from the value for a time step of zero (see Figure 25), 1 standard error. Thus the SPC/Fw row of velocity Verlet at 0.25 fs is not zero. Figure 25 does not show the rows with a fluctuation above 12 kJ/mol.

Equal cost: the same number of force evaluations per unit of time.

- LJ/cut and LJ/spline: velocity Verlet has the smallest random walk of the energy of all splitting schemes with the same number of force evaluations. A model without free parameters gives the measured D of 12 schemes within a factor of 0.73 to 1.53. Fourth-order schemes are stable to 0.25 times the velocity Verlet step per force evaluation.
- LJ, bias of the averages: two-stage scheme, λ = 0.2189, dt = 0.01: no measurable bias of U, P and T, random walk about 2 times larger. Velocity Verlet at the same cost (dt = 0.005): U/N +0.0014, P +0.0036, T −0.0010.
- SPC/E, two-stage minimum-error scheme (λ = 0.1932) at 4 fs against velocity Verlet at 2 fs: energy fluctuation 0.34 and 1.11 kJ/mol; bias of U +0.005 ± 0.007 and +0.033 ± 0.007 kJ/mol per molecule; $T_\mathrm{rot} - T$ −0.1 ± 0.3 and −1.1 ± 0.3 K.
- SPC/Fw, the same scheme at 1 fs against velocity Verlet at 0.5 fs: fluctuation 0.11 and 1.72 kJ/mol; bias of U −0.003 and +0.023 kJ/mol per molecule. At 2 fs: fluctuation 1.2 kJ/mol, random walk 16 times larger, energy rise +0.06 kJ/mol/ps.
- Multiple time steps, PME in an outer loop (rigid water, 4 fs outer, 2 fs inner): half the PME work, errors near velocity Verlet at 2 fs. SPC/Fw: pressure bias +900 to +4600 bar.
- Arrays: no splitting scheme needs more arrays than velocity Verlet; r-RESPA and the force-gradient schemes need 1 or 2 more arrays per atom.

### Processed schemes at equal cost

A processed scheme has two parts: a kernel, which moves the system, and a processor, which changes a copy of the state only at an output. Thus the processor does not change the trajectory. Its cost is 3 force evaluations for each output.

- Processed velocity Verlet: the kernel is velocity Verlet.
- Processed LoSaSk: the kernel has 3 force evaluations and is fourth-order with its processor. The middle substep is negative.

The table compares the schemes at the same number of force evaluations: 200 per τ (LJ), 500 per ps (SPC/E) and 2000 per ps (SPC/Fw). Two-stage: λ = 0.2189 (LJ) and 0.1932 (water).

<div align="center">

| System | Scheme | Time step | Fluctuation of E | Bias of U | Random walk D | Mode temperature − T (K) |
|---|---|---|---|---|---|---|
| LJ/cut | velocity Verlet | 0.005 τ | 0.488 | +1.6 ± 0.2 | 0.0035 ± 0.0004 | – |
| LJ/cut | processed velocity Verlet | 0.005 τ | 0.197 | −1.0 ± 0.2 | 0.0046 ± 0.0008 | – |
| LJ/cut | two-stage | 0.01 τ | 0.264 | +0.0 ± 0.2 | 0.0056 ± 0.0007 | – |
| LJ/cut | processed LoSaSk | 0.015 τ | 1.41 | +18.7 ± 1.2 | 4.4 ± 0.1 | – |
| LJ/spline | velocity Verlet | 0.005 τ | 0.492 | +1.7 ± 0.1 | 0.00091 ± 4e-05 | – |
| LJ/spline | processed velocity Verlet | 0.005 τ | 0.195 | −1.1 ± 0.2 | 0.0011 ± 0.0003 | – |
| LJ/spline | two-stage | 0.01 τ | 0.257 | +0.1 ± 0.2 | 0.0018 ± 0.0002 | – |
| LJ/spline | processed LoSaSk | 0.015 τ | 1.36 | +17.1 ± 1.1 | 4.4 ± 1 | – |
| SPC/E | velocity Verlet | 2 fs | 1.11 | +34.4 ± 6.8 | 0.011 ± 0.01 | −1.1 ± 0.3 |
| SPC/E | processed velocity Verlet | 2 fs | 0.297 | +5.2 ± 6.8 | 0.011 ± 0.008 | −0.4 ± 0.4 |
| SPC/E | two-stage | 4 fs | 0.339 | +5.3 ± 7.0 | 0.0077 ± 0.003 | −0.1 ± 0.3 |
| SPC/E | processed LoSaSk | 6 fs | 2.3 | +104.8 ± 8.1 | 5.5 ± 1 | −2.6 ± 0.4 |
| SPC/Fw | velocity Verlet | 0.5 fs | 1.72 | +23.8 ± 7.5 | 0.0051 ± 0.001 | −0.2 ± 0.4 |
| SPC/Fw | processed velocity Verlet | 0.5 fs | 0.105 | +1.6 ± 5.4 | 0.0034 ± 0.001 | +2.5 ± 0.4 |
| SPC/Fw | two-stage | 1 fs | 0.112 | −4.8 ± 5.5 | 0.0065 ± 0.002 | −1.1 ± 0.4 |
| SPC/Fw | processed LoSaSk | 1.5 fs | 0.631 | +11.6 ± 7.1 | 0.00065 ± 2e-05 | +2.2 ± 0.3 |

</div>

LJ: 4000 atoms, 3 start states, 500 τ, fluctuation in ε, bias in 10⁻³ ε per atom, D in ε²/τ. Water: 2 start states, 100 ps, fluctuation in kJ/mol, bias in J/mol per molecule, D in (kJ/mol)²/ps. Errors: 1 standard error. All values, with the values for P, T and other time steps: `integrators_lj` and `integrators_water` in [`data.json`](data.json).

- Processed LoSaSk is not better than the two-stage scheme at equal cost. For SPC/E at 6 fs, its fluctuation is 2.30 kJ/mol (two-stage: 0.34) and its bias of U is +105 J/mol per molecule (two-stage: +5). For SPC/Fw at 1.5 fs, its fluctuation is 5.6 times larger.
- The random walk of LoSaSk is large: 4.4 ε²/τ for LJ/cut at 0.015 τ, against 0.0056 for the two-stage scheme and 0.0035 for velocity Verlet. The energy also increases, by about 1 ε each τ. At 0.0075 τ, with 2 times the cost, D is 0.016 ε²/τ. Thus a scheme with a negative substep needs a small time step.
- LoSaSk with SPC/E is not stable at 7.5 fs and 9 fs. The two-stage scheme has a fluctuation of 1.64 kJ/mol at 8 fs.
- Processed velocity Verlet is the best result of this test for its cost. Its fluctuation is 2.5 times smaller than that of velocity Verlet for LJ, 3.7 times for SPC/E and 16 times for SPC/Fw. For water, its fluctuation and its bias of U agree with those of the two-stage scheme or are smaller. The force loop of the MD engine does not change.
- Processed velocity Verlet does not remove all errors: for LJ, the bias of U changes from +1.6 to −1.0 (10⁻³ ε per atom). The two-stage scheme has no measurable bias there. For SPC/Fw, the stretch temperature is 2.5 ± 0.4 K too high.
- The processor with 5 substeps has an error of third order in the time step. A symmetric processor with 7 substeps removes this error, and the table uses it. In a test with a harmonic oscillator, the error of the 7-substep form decreases by 16.0 times for half the time step. The 5-substep form gives 7.6 to 7.9 times.

## Neighbour lists

- rattle: two-stage cluster pair list. Outer list with a large buffer (built every 18 steps for LJ and SPC/E); inner list pruned by the force kernel every 4.6 to 5.1 steps.
- Pair slots computed for each pair inside the cut-off: 4.95 (LJ), 2.97 (SPC/E).
- Upper limits of the gain from the profile and the slot counts: a third list stage 8 % (LJ); a list without empty or out-of-range slots 35 % (LJ) and 23 % (water).
