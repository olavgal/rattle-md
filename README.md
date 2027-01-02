# Molecular dynamics simulator in Rattle

> **LLM information**: `LLM` systems wrote the code, scripts, and `Markdown` files in this project with direction from persons. The primary systems are `Claude Opus` (`Claude Code`) and `Gemini Neon` (`Antigravity`). Each new `git commit` records the model, the `effort` option, and the tool with an `Assisted-by: <model> (<effort>, <tool>)` line. Tests, `AnTT` proofs (where noted), and tests that compare with `LAMMPS` and `GROMACS` examine the output.

The molecular dynamics simulator uses [Rattle](https://github.com/anthropics/rattle) source code with contracts and proofs. This code is not `Rust` code: see [Rattle is not Rust](#rattle-is-not-rust). The simulator operates on multiple CPU cores (`--threads N`) and on GPUs. It includes a portable backend in **Vulkan 1.1+** (`gpu/`) and a native NVIDIA backend in **CUDA** (`cuda/`). **Vulkan (`gpu/`) stays a primary backend for all new functions** on NVIDIA, AMD, and Intel Arc GPUs. `cuda/` is a different NVIDIA backend and does not replace Vulkan.

## Rattle is not Rust

The CPU code of this project is [Rattle](https://github.com/anthropics/rattle) code, not `Rust` code. The syntax of the `.rt` files is almost the same as `Rust` syntax, because the files use `#![dialect(Rust)]`. But the files also contain contracts (`requires` and `ensures`), `ghost` fields, and marks such as `#[total]`. `rustc` cannot compile them. The specifications (`md/specs/`) and proofs (`md/proofs/`, `sim/proofs/`) are `AnTT` files. Rattle uses `AnTT` for all proofs.

Two procedures compile the same source files:

| | With the Rattle compiler | With `rustc` |
|---|---|---|
| Procedure | The Rattle compiler proves the contracts and makes the binary. | A script removes the contracts and marks. Then `rustc` compiles the remaining Rust code. |
| SIMD | `md/src/simd_ops.rt` with `core::simd` | The benchmark scripts replace `simd_ops.rt` with an AVX2 and FMA shim for stable `rustc`. The stress tests in `benchmarks/master/` compile `simd_ops.rt`. |
| Threads | `md/src/shared.rt` with locks. The simulation stops if two threads use one value at the same time. | [`md/shim/shared.rs`](md/shim/shared.rs) has no locks and contains `unsafe` code. `scripts/ci_threads.py` examines it with `ThreadSanitizer`. |
| Speed | 8 to 17 % slower | All benchmarks on this page use this binary. |
| Proof | The proof applies to this binary. | **There is no proof of this binary.** The tests compare it with other engines. |

Thus the fast binary does not have a proof. Its source code has a proof, but the proof does not include `rustc`, the script, and the shims.

## Physics and force fields

- **Lennard-Jones 12-6**: The truncated LJ potential is zero at the cutoff and uses Lorentz-Berthelot pair tables for each atom type. The simulator uses dimensionless LJ units or physical GROMACS and OpenMM units (`nm, ps, u, kJ/mol, e, K, bar`).
- **Lennard-Jones/spline** (`--potential lj-spline`): The potential of `Hafskjold et al. 2019` is the LJ potential for $r < r_s = (26/7)^{1/6}\sigma$ and a cubic spline for $r_s \le r < r_c = \frac{67}{48}r_s$. The potential and the force are zero at $r_c \approx 1.737\sigma$, thus the energy has no constant part. All engines and `md_gpu` have this potential, for atoms without charges. The forces agree with LAMMPS `lj/cubic` ([`scripts/ci_lammps_gate.py`](scripts/ci_lammps_gate.py)).
- **Electrostatics (PME)**: An order-4 Cardinal B-spline spreads and gathers charges on padded grids with 8-wide SIMD. The 3D R2C and C2R FFT (`md/src/pme.rt`) uses L1-fused mixed-radix stages (`8, 4, 2, 3, 5`). The pair kernels calculate the Ewald real-space forces with a polynomial. Branchless rational minimax approximations (`P5/Q5` in `f32`, `P8/Q8` in `f64`) calculate the energy, and the forces if the polynomial is not sufficiently accurate. With `--pme-every N` (symplectic r-RESPA), CPU (`cluster-f32`, `cluster-f64`), Vulkan (`md_gpu`), and CUDA (`md_cuda`) engines evaluate the reciprocal-space FFT one time each `N` force stages. Use `N = 2` or less with the two-stage integrator at 4 fs. We did tests of 200 ps with 3,000 atoms of SPC/E. With `N = 2`, the fluctuation of the total energy is 2 times larger. With `N = 4`, it is 8 times larger.
- **Bonds and Constraints** ([`md/src/topology.rt`](md/src/topology.rt)): Topology modules calculate harmonic forces, rigid constraints, and intramolecular exclusions.
  - Harmonic bonds have potential $V_b(r) = \frac{1}{2}k_b(r - r_0)^2$, and harmonic angles have potential $V_\theta(\theta) = \frac{1}{2}k_\theta(\theta - \theta_0)^2$.
  - Analytical **SETTLE** (Miyamoto-Kollman) constraints hold bond lengths, and **RATTLE** constraints hold velocities with accurate virials. The CPU calculates 8 molecules at the same time in `f64` SIMD. The GPU calculates the three constraint forces of each molecule in `f32` with the Newton method.
  - Dihedral angles (function types 1, 2, 3, 4, 5 and 9 of GROMACS) and `[ pairs ]` operate on all CPU engines. The parameters are on the line of the molecule or in `[ bondtypes ]`, `[ angletypes ]` and `[ dihedraltypes ]`. Thus `rattle` can read the `OPLS-AA`, `Amber` and `CHARMM27` files of GROMACS. Angles can have function type 1 or 5 (`Urey-Bradley`). It does not have `[ cmap ]`.
  - Bonds with a constant length come from `[ constraints ]`, or from `forcefield.constraints = "h-bonds"` or `"all-bonds"`. They operate on all CPU engines. SHAKE and RATTLE hold them to a relative error of $10^{-13}$ in `f64`, and the pressure contains the accurate constraint forces. Thus a time step of 2 fs is possible for molecules with hydrogen.
  - Intramolecular exclusions use CSR lists, AABB checks, and 8-wide SIMD to remove PME `erf(alpha*r)/r` potentials.
- **Water Models** (`--water <model>`): The simulator includes 6 canonical 3-site water models and 3 rigid 4-site models. `rattle` also has a 5-site model.
  - Rigid models use SETTLE ($\Delta t = 2\text{ fs}$): `spce`, `spc`, and `tip3p`.
  - Flexible models use harmonic bonds and angles ($\Delta t = 0.5\text{ fs}$): `spcfw`, `spce-flex`, and `tip3p-flex`.
  - Rigid 4-site models have a virtual site `M` without mass: `tip4p2005`, `tip4pice`, and `opc`. All engines simulate these models. Each molecule has 4 rows in a state file (`O`, `H1`, `H2`, `M`).
  - The 5-site model `tip5p` ([`models/tip5p.itp`](models/tip5p.itp)) has two virtual sites out of the plane of the atoms. It operates on all CPU engines.
  - On the CPU engines, a box can contain different water models together. In GROMACS, only one molecule type can have `[ settles ]`.
- **Virtual sites**: On the CPU engines, all molecules can have sites without mass, also flexible molecules and molecules with constraints. The position is $r_m = r_i + a\thinspace r_{ij} + b\thinspace r_{ik} + c\thinspace (r_{ij} \times r_{ik})$.
  - `[ virtual_sites2 ]` with function type 1 gives a site on the line through two atoms.
  - `[ virtual_sites3 ]` gives a site in the plane of three atoms (function type 1), or out of this plane (function type 4).
  - If all lengths in the molecule become two times larger, the distance from the plane becomes four times larger. The pressure contains the correction for this.
  - As in GROMACS, `[ exclusions ]` must contain the pairs of a site and its atoms.
- **Salt Water** (`--water tip4p2005 --nacl N`): `N` pairs of sodium and chloride ions with the `Madrid-2019` parameters and TIP4P/2005 water. A table gives the Lennard-Jones parameters of each pair of atom types. In a state file, the ions come after the water molecules (all `Na`, then all `Cl`).
- **Boundary conditions and integration**: The periodic box has a different length along each axis if necessary. The simulator uses the minimum-image convention. The default integrator is the symplectic **Velocity-Verlet** method (NVE), with optional Berendsen NVT equilibration. The symplectic **two-stage** integrator (`--integrator two-stage`, two force stages in each step, $\Delta t = 4\text{ fs}$ for rigid water) operates on all engines. The thermostat `--thermostat csvr` (`Bussi, Donadio and Parrinello 2007`) gives the canonical distribution, and the energy minus the heat stays constant. With `--box Lx,Ly,Lz`, the atoms go into the center of a larger box, for example for a liquid slab. Deterministic SplitMix64 and Box-Muller functions initialize velocities, and the CLI reads or writes full-precision states and `.xyz` trajectories.
- **Analysis during the simulation**: For Lennard-Jones atoms, `--sample-every M` measures the pressure tensor, surface waves, and the largest cluster or cavity. It also measures the profiles of slabs, spheres and cylinders. With `--widom N`, test insertions give the chemical potential of the box, and of each part of the profiles of slabs and spheres. All pressures use the straight contour of `Irving and Kirkwood`. Steps without a sample do no analysis. For molecules, only the pressure tensor (`--pressure-tensor`, in `bar`) is available. [`tools/infretis`](tools/infretis/rattle_engine.py) connects `md_sim` with `infretis`.
- **Analysis on GPU (`md_gpu` and `md_cuda`)**: The CPU does the analysis in `f64` while the GPU calculates the subsequent steps. Thus the analysis increases the time of a simulation only if the CPU is slower than the GPU. With `--analysis-pairs gpu`, the GPU calculates the pressure of the pairs in `f32`, and the CPU has less work. `--validate` gives the difference between the GPU and CPU `f64` engines.

## Simulation backends

| Backend | Files | Precision | Highlights |
|---|---|---|---|
| `cluster-f32` (CPU 1–N cores) | [`md/src/cluster.rt`](md/src/cluster.rt), [`md/src/pme.rt`](md/src/pme.rt) | `f32` SIMD (`V8`) | Two-level fused **NBN 4x8** cluster engine, neutral multi-species pair tables, O-first water lane packing, SETTLE in `f64` SIMD, two-stage integrator, symplectic r-RESPA PME (`--pme-every`), persistent `std::thread::scope` + `SpinBarrier` dynamic `AtomicUsize` work-stealing across hybrid P/E cores, parallel outer rebuilds, parallel SETTLE, and sparse X-slab parallel 3D PME FFT. |
| `cluster-f64` (CPU 1–N cores) | [`md/src/cluster.rt`](md/src/cluster.rt) | `f64` SIMD (`V4`) | Two-level fused **NBN 4x4** cluster engine in pure double precision with multi-core worker pool, neutral multi-species pair tables, two-stage integrator, and symplectic r-RESPA PME. |
| `nlist` / `all-pairs` (CPU) | [`md/src/system.rt`](md/src/system.rt), [`md/src/neighbor.rt`](md/src/neighbor.rt) | `f64` scalar | Full Verlet neighbor list and $O(N^2)$ reference solver, with the two-stage integrator and r-RESPA PME. |
| **Vulkan 1.1+ GPU** (`md_gpu`, first-class portable backend) | [`gpu/src/`](gpu/src/), [`gpu/shaders/`](gpu/shaders/) | `f32` | First-class portable GPU backend for NVIDIA, AMD, and Intel Arc (all new GPU features go here). 100% GPU-resident NVE loop with multi-step command-buffer batching: GPU cell-list + row-major/SoA Verlet neighbor list, subgroup-split `nb_forces` & 3x3 molecule-level `water_nb`, half-complex Z coalesced tiled mixed-radix Stockham 3D PME FFT, two-stage integrator, symplectic r-RESPA PME, and `f32` constraints of rigid water. Zero external Rust crates (thin `libvulkan.so.1` FFI isolated in `gpu/`). |
| **CUDA GPU** (`md_cuda`, native NVIDIA backend) | [`cuda/src/`](cuda/src/) | `f32` | Native zero-dependency NVIDIA backend (`dlopen` of `libcuda.so.1` and `libnvrtc.so`, compiles without a CUDA SDK). Runtime NVRTC JIT for the active GPU architecture, warp-ballot cell neighbor lists, warp-shuffle `water_nb`, dynamic shared-memory fused plane PME FFT up to `96x96`, CUDA Graph `WHILE`/`IF` step loops, two-stage integrator, and symplectic r-RESPA PME. Zero external Rust crates (FFI isolated in `cuda/`). |

Portable CPU SIMD operations (`V8`, `M8`, `V4`, `M4`, `F4`) are in [`md/src/simd_ops.rt`](md/src/simd_ops.rt). All `md/src/*.rt`, `sim/src/main.rt`, and `cli/src/*.rs` files contain zero `unsafe` code. The two shims for `rustc`, `gpu/`, and `cuda/` contain `unsafe` code.

## Input files, standard formats, and Python

The `rattle` binary ([`cli/src/`](cli/src/main.rs)) operates simulations from `TOML` or `JSON` input files. The [`schema/simulation.schema.json`](schema/simulation.schema.json) file gives each correct property and range for local `LLM` tools and tests.

- **Standard structure formats**: Read and write GROMACS `.gro`, `PDB` `.pdb`, `.xyz`, Extended `XYZ` `.extxyz`, and full-precision `.state` files. `rattle convert` changes files between these formats.
- **Standard force-field files**: Read GROMACS `.itp` and `.top` files. The parameters come from `[ atomtypes ]`, `[ nonbond_params ]`, `[ pairtypes ]`, `[ bondtypes ]`, `[ constrainttypes ]`, `[ angletypes ]` and `[ dihedraltypes ]`. A molecule can have `[ moleculetype ]`, `[ atoms ]`, `[ bonds ]`, `[ constraints ]`, `[ angles ]`, `[ dihedrals ]`, `[ pairs ]`, `[ settles ]`, `[ virtual_sites2 ]`, `[ virtual_sites3 ]`, `[ exclusions ]` and `[ molecules ]`. `#include`, `#define`, and `#ifdef` operate as in GROMACS, and `comb-rule` comes from `[ defaults ]`. Standard models are in [`models/`](models/README.md), and example files are in [`examples/specs/`](examples/specs/spce.toml).
- **Mixtures on GPU and CPU**: Set atom types, `lorentz-berthelot` or `geometric` pair values, and pair overrides. The `cluster-f32`, `cluster-f64`, Vulkan (`gpu/`), and CUDA (`cuda/`) engines calculate neutral pair forces for multiple atom types. The CPU engines have no limit for the number of atom types, and the GPU engines can use 8 types with different LJ values.
- **Backends and integrators**: Select `engine.backend` as `auto`, `cpu-f32`, `cpu-f64`, `nlist`, `all-pairs`, `gpu`, `vulkan`, or `cuda`. Select `integrator.type` as `velocity-verlet` or `two-stage`, and select `electrostatics.pme_every` for symplectic r-RESPA PME. With `auto`, a system that cannot operate on a GPU engine uses a CPU engine.
- **Constant pressure**: `integrator.barostat` with `type = "monte-carlo"` tries a different volume after each 25 steps, and moves the molecules with the box. The result is the correct distribution for a constant pressure. The option `scaling` selects the sides of the box: `isotropic`, `semi-isotropic` (`X` with `Y`, and `Z`), `anisotropic`, or only `z`. The thermostat is necessary. The barostat operates on the CPU engines. Usually, it keeps the pair lists. With one CPU core, a simulation of 3,000 atoms of water with the barostat is 26 % slower than without it, and with four cores 44 %. With a different volume after each 100 steps, the values are 7 % and 11 % ([`barostat`](benchmarks/features/barostat/)).
- **Start positions**: without a structure file, `rattle` puts the molecules on a lattice. If the distance between two molecules is too small there, a Monte Carlo procedure puts them at better positions. With `system.mc_sweeps = 50`, it tries to move each molecule 50 times at the temperature of the start. This is also possible for a structure file. Bonds, angles and the kinetic energy stay the same.
- **Checks before a simulation**: `rattle check <spec> --json` examines syntax, format limits, box and cutoff limits, total charge, the distances between molecules, and output files. It writes `JSON` diagnostics. `rattle run` does the same checks first. It stops with an error if it cannot use a part of the input, for example `[ cmap ]`.
- **Force check in each simulation**: `rattle run` calculates the forces of the first and the last step again with a different engine. In a long simulation, it also does this each 600 s. If the forces are different, the simulation stops with an error. `engine.self_check = false` stops this check.
- **Python interface**: [`python/rattle_md/`](python/rattle_md/__init__.py) uses standard Python only. The package compiles and operates `rattle`, reads and writes `.gro`, `.pdb`, and `.xyz` structures, and gives `JSON` results.

```sh
# Examine a specification and show the calculated parameters
rattle check examples/specs/spce.toml --json

# Operate a simulation from an input file (CPU, Vulkan GPU, or CUDA GPU)
rattle run examples/specs/kob_andersen.toml --json
rattle run examples/specs/spce.toml --backend vulkan --json
rattle run examples/specs/spce.toml --backend cuda --json

# Change coordinate formats
rattle convert final.gro final.pdb --units real
```

## Benchmarks

All benchmark tables give the time for each step in microseconds (`µs/step`). For water with a time step of `2 fs`, the value in `ns/day` is `172,800 / (µs/step)` (or `86,400 * dt[fs] / (µs/step)`).

> **Compiler information**: The `rattle` compiler (toolchain version `3237c14`) compiles this code and does its proofs. With `rattle`, the CPU engines use 8 to 17 % more time for each step than with `rustc`. With the same `simd_ops.rt`, the results are equal. All benchmark results here are from `rustc`, thus there is no proof of these binaries. The benchmark scripts remove Rattle proof annotations and replace `md/src/simd_ops.rt` (`core::simd`) with an AVX2 and FMA shim (`benchmarks/bench_supercritical_4000.py`). The `rustc` procedure also replaces `md/src/shared.rt` with `md/shim/shared.rs`, which has no locks. Stable `rustc` then compiles `.rt` sources with `rustc --edition=2024 -C opt-level=3 -C codegen-units=1 -C target-cpu=native -C force-frame-pointers=yes`. The last option [aligns the stack](benchmarks/deep_dive/README.md#the-stack-of-the-simd-kernels) of the SIMD kernels. The `glslc -O --target-env=vulkan1.1` compiler compiles GPU shaders, and `spirv-val` validates each shader.

### 1. Rattle and GROMACS 2026.3

These tests use a `Core Ultra 9 285` (8 `P-cores` and 16 `E-cores`) and an `RTX 5070`. No other work used the CPUs or the GPU. The start states, cutoffs, time steps, and PME grids are the same. The tables give the time for each step in microseconds, the shortest of 3 tests or more. The [`gromacs`](benchmarks/gromacs/) files contain the script, the data, and all options.

- **Rattle**: `md_sim`, `md_cuda` (CUDA) and `md_gpu` (Vulkan) use the default options. On the GPU, Rattle uses one CPU thread. The default pair lists contain all pairs. With `--list-move`, Rattle makes a new list less frequently, and a small number of pairs near the cutoff is possibly not in the list. The default buffer of GROMACS also has this small error.
- **GROMACS**: The script tries many options for each system, and the tables give the fastest time. On the GPU, the options are the number of CPU threads (1 to 24), the interval of the pair list, and `GMX_CUDA_GRAPH`. On the CPU, they are the number of ranks, the integrator (`md` or `md-vv`), and the interval and buffer of the pair list.

**GPU (`RTX 5070`, `µs/step`)**

| System | Rattle CUDA | Rattle Vulkan | CUDA, `--list-move` | GROMACS `md` | GROMACS `md`, 1 CPU thread | GROMACS / CUDA | GROMACS / Vulkan |
|---|---:|---:|---:|---:|---:|---:|---:|
| LJ, 4,000 atoms | **15.3** | 17.9 | 13.2 | 22.7 | 25.3 | `1.48x` | `1.27x` |
| LJ, 32,000 atoms | **38.3** | 46.5 | 31.8 | 68.5 | 88.8 | `1.79x` | `1.47x` |
| LJ, 108,000 atoms | **92.3** | 123 | 78.3 | 184 | 258 | `1.99x` | `1.50x` |
| Water, 3,000 atoms | **23.0** | 29.6 | 22.3 | 40.2 | 40.2 | `1.75x` | `1.36x` |
| Water, 24,000 atoms | **86.7** | 105 | 80.0 | 130 | 143 | `1.50x` | `1.24x` |
| Water, 81,000 atoms | **267** | 300 | 250 | 364 | 446 | `1.37x` | `1.21x` |
| Water slab, 3,000 atoms | **26.3** | 31.6 | 25.8 | 42.2 | 42.2 | `1.60x` | `1.34x` |
| Water slab, 24,000 atoms | **104** | 122 | 99.0 | 154 | 163 | `1.48x` | `1.26x` |

**CPU (`Core Ultra 9 285`, `µs/step`)**

| System | Rattle, 8 threads | `--list-move`, 8 threads | GROMACS, 8 cores | Rattle, 24 threads | `--list-move`, 24 threads | GROMACS, 24 cores |
|---|---:|---:|---:|---:|---:|---:|
| LJ, 4,000 atoms | **35.4** | 32.7 | 39.4 | **28.8** | 27.4 | 33.1 |
| LJ, 32,000 atoms | **231** | 214 | 242 | **170** | 156 | 184 |
| Water, 3,000 atoms | **142** | 134 | 157 | **105** | 102 | 107 |
| Water, 24,000 atoms | **1,039** | 972 | 1,072 | 698 | 657 | **693** |
| Water slab, 3,000 atoms | **155** | 147 | 275 | **125** | 120 | 165 |
| Water slab, 24,000 atoms | **1,213** | 1,127 | 1,733 | **865** | 824 | 976 |

- **GPU, CUDA**: Rattle is faster for 4,000 LJ atoms (`1.48x`), 32,000 LJ atoms (`1.79x`), and 108,000 LJ atoms (`1.99x`). It is also faster for water with 3,000 atoms (`1.75x`), water with 24,000 atoms (`1.50x`), and water with 81,000 atoms (`1.37x`). It is also faster for the small slab (`1.60x`) and the large slab (`1.48x`).
- **GPU, Vulkan**: Rattle is faster for 4,000 LJ atoms (`1.27x`), 32,000 LJ atoms (`1.47x`), and 108,000 LJ atoms (`1.50x`). It is also faster for water with 3,000 atoms (`1.36x`), water with 24,000 atoms (`1.24x`), and water with 81,000 atoms (`1.21x`). It is also faster for the small slab (`1.34x`) and the large slab (`1.26x`).
- **CPU, 8 cores**: Rattle is faster for 4,000 LJ atoms (`1.11x`), 32,000 LJ atoms (`1.05x`), and water with 3,000 atoms (`1.11x`). It is also faster for water with 24,000 atoms (`1.03x`), the small slab (`1.77x`), and the large slab (`1.43x`).
- **CPU, 24 cores**: Rattle is faster for 4,000 LJ atoms (`1.15x`), 32,000 LJ atoms (`1.09x`), and the small slab (`1.32x`). It is also faster for the large slab (`1.13x`). The two have almost the same speed for water with 3,000 atoms and water with 24,000 atoms.
- **CPU, 1, 2 and 4 cores** ([table](benchmarks/gromacs/README.md)): On 4 cores, Rattle is faster for all ten systems (`1.04x` to `1.38x`). On 2 cores, it is faster for seven of eight systems, and the speed is almost the same for water with 24,000 atoms. On 1 core, it is faster for six of eight systems (`1.06x` to `1.31x`). The speed is almost the same for water with 3,000 atoms, and GROMACS is faster for water with 24,000 atoms (`1.05x`).

**CPU, molecules (`Core i5-12600K`, `µs/step`)**

| System | Threads | Rattle | `--list-move` | GROMACS | GROMACS / Rattle |
|---|---:|---:|---:|---:|---:|
| Ethanol, 9,000 atoms | 1 | 6,850 | 6,722 | **4,198** | `0.61x` |
| Ethanol, 9,000 atoms | 2 | 3,689 | 3,629 | **2,186** | `0.59x` |
| Ethanol, 9,000 atoms | 4 | 1,913 | 1,876 | **1,187** | `0.62x` |

- **Ethanol**: the molecules have the force field `OPLS-AA`, with bonds, angles, dihedral angles and 1-4 pairs. The bonds of hydrogen have a constant length, and the time step is 2 fs. GROMACS is faster by a multiplier of 1.6. One cause is that Rattle does not use SIMD for the forces in a molecule.

### 2. CPU benchmarks against GROMACS 2026.3, OpenMM 8.6.1, and LAMMPS 2025

The tests in parts 2 and 3 used an Intel `Core Ultra 7 258V` (Lunar Lake) system with 8 physical cores. The CPU has 4 Lion Cove `P-cores` (`0-3`) and 4 Skymont `LP-E-cores` (`4-7`) with AVX2 and FMA. The integrated Intel Arc `140V` (`Xe2`) GPU uses Vulkan `1.4`, Mesa ANV `26.3.1`, and unified memory. Each table gives the median time for each step in microseconds across 3 simulations from the same equilibrated start state.

> **Correction**: GROMACS and LAMMPS use one rank (`-ntmpi 1`) in this table. These are not the fastest options of GROMACS on 4 cores or more. Part 1 gives the times with the fastest options.

The [`benchmarks/bench_multicore.py`](benchmarks/bench_multicore.py) script measures 1 `P-core` (`taskset -c 0`), 4 `P-cores` (`taskset -c 0-3`), and all 8 hybrid `P+E` cores (`taskset -c 0-7`):

| Workload (1,000 NVE steps) | Engine | 1 core (`µs/step`) | 4 P-cores (`µs/step`) | 8 cores (`µs/step`) |
|---|---|---:|---:|---:|
| **4,000 Supercritical LJ** ($\rho^{\ast}=0.7$, $T^{\ast}=2.0$, $r_c=2.5\sigma$) | **Rattle `cluster-f32`** | **249.2** | **101.3** (`2.46x`) | **108.5** (`2.30x`) |
| | GROMACS 2026.3, one rank | 305.0 | 139.0 (`2.19x`) | 274.0 (`1.11x`) |
| | LAMMPS 2025 (`-sf omp`) | 1,316 | 502.7 (`2.62x`) | 546.2 (`2.41x`) |
| | OpenMM 8.6.1 CPU | 1,414 | 688.0 (`2.05x`) | 739.8 (`1.91x`) |
| **1,000 Rigid SPC/E Water** (3,000 atoms, SETTLE, PME $32^3$, $\Delta t=2\text{ fs}$) | **Rattle `cluster-f32`** | 1,282 | **489.7** (`2.62x`) | **493.9** (`2.60x`) |
| | GROMACS 2026.3, one rank | **1,249** | 535.0 (`2.33x`) | 793.0 (`1.58x`) |
| | OpenMM 8.6.1 CPU | 5,568 | 2,390 (`2.33x`) | 2,033 (`2.74x`) |
| | LAMMPS 2025 (`-sf omp`) | 7,990 | 4,969 (`1.61x`) | 5,123 (`1.56x`) |
| **1,000 Flexible SPC/Fw Water** (3,000 atoms, Bonds+Angles, PME $32^3$, $\Delta t=0.5\text{ fs}$) | **Rattle `cluster-f32`** | **1,175** | **411.0** (`2.86x`) | **373.1** (`3.15x`) |
| | GROMACS 2026.3, one rank | 1,262 | 533.0 (`2.37x`) | 744.0 (`1.70x`) |
| | OpenMM 8.6.1 CPU | 5,252 | 2,252 (`2.33x`) | 1,799 (`2.92x`) |
| | LAMMPS 2025 (`-sf omp`) | 6,543 | 4,673 (`1.40x`) | 4,554 (`1.44x`) |

### 3. Vulkan 1.1+ GPU (`Intel Arc 140V Xe2`) against multiple CPU cores

The benchmark script ([`benchmarks/bench_gpu.py`](benchmarks/bench_gpu.py)) records these times for each step in microseconds (`µs/step`):

| Workload | CPU 1c (`µs/step`) | CPU 4c (`µs/step`) | CPU 8c (`µs/step`) | **Vulkan GPU (`µs/step`)** | GPU vs 1c | GPU vs 8c |
|---|---:|---:|---:|---:|---:|---:|
| **4,000 Neutral LJ** (1,000 st) | 275.8 | 99.4 | 105.4 | **58.9** | **4.68x** | **1.79x** |
| **32,000 Neutral LJ** (200 st) | 1,933 | 812.5 | 867.5 | **382.0** | **5.06x** | **2.27x** |
| **108,000 Neutral LJ** (100 st) | 6,414 | 3,016 | 2,973 | **1,460** | **4.39x** | **2.04x** |
| **4,000 Charged LJ + PME** (1,000 st) | 921.8 | 374.2 | 426.0 | **358.7** | **2.57x** | **1.19x** |
| **1,000 Rigid SPC/E Water** (3k at, 1,000 st) | 1,319 | 478.7 | 479.7 | **273.9** | **4.82x** | **1.75x** |
| **1,000 Flex SPC/Fw Water** (3k at, 1,000 st) | 1,169 | 402.0 | 371.1 | **259.3** | **4.51x** | **1.43x** |
| **4,096 Rigid SPC/E Water** (12k at, 200 st) | 5,945 | 2,323 | 2,095 | **803.5** | **7.40x** | **2.61x** |
| **8,000 Rigid SPC/E Water** (24k at, 200 st) | 11,870 | 4,691 | 4,089 | **1,417** | **8.38x** | **2.89x** |

GROMACS 2026.3 (SYCL) also operates on this GPU ([data](benchmarks/master/README.md#gromacs-sycl-on-the-arc-140v)). Rattle is faster for the three LJ systems (`1.1x` to `1.8x`) and for water with 3,000 atoms (`1.2x`). GROMACS `md` is faster for water with 24,000 atoms (`1.3x`) and 81,000 atoms (`1.1x`).

### 4. Precision validation

- **Water validation** ([`benchmarks/bench_water.py`](benchmarks/bench_water.py)): Step-0 potential energies agree with GROMACS 2026.3, OpenMM 8.6.1, and LAMMPS 2025 to `1.9e-5`–`5.5e-5` relative. This parity holds for rigid `SPC/E` and flexible `SPC/Fw`, and `cluster-f64` agrees with `all-pairs` to `< 1e-11`.
- **Results of `NIST`** ([`benchmarks/nist`](benchmarks/nist/)): For 10 LJ states, the pressures and energies of `md_gpu` agree with the `Monte Carlo` results of `NIST`. For 15 states of SPC/E water, the pressures agree with the `NIST` simulations. The energies are 0.04 % lower, and we do not know the full cause. The [`ci_nist_gate.py`](scripts/ci_nist_gate.py) tests compare the energies and virials of all engines with `NIST` values.
- **Vulkan GPU and CPU `f64` parity** ([`benchmarks/bench_gpu.py`](benchmarks/bench_gpu.py)): The GPU solver agrees with the CPU `f64` solver across four workloads.
  - Neutral LJ (`4k` atoms) gives `PE_rel = 5.7e-8`, `vir_rel = 9.1e-8`, `F_rms = 1.1e-5`, and `|dE/E0| = 5.4e-5`.
  - Charged LJ with PME (`4k` atoms) gives `PE_rel = 1.0e-8`, `vir_rel = 1.2e-6`, `F_rms = 1.2e-5`, and `|dE/E0| = 2.8e-5`.
  - Rigid `SPC/E` water (`1k` molecules) gives `PE_rel = 5.2e-7`, `vir_rel = 1.7e-5`, `F_rms = 3.5e-6`, SETTLE `max|dOH - r0| = 3.1e-7 nm`, and `|dE/E0| = 6.8e-5`.
  - Flexible `SPC/Fw` water (`1k` molecules) gives `PE_rel = 4.0e-9`, `vir_rel = 7.9e-6`, `F_rms = 5.0e-6`, and `|dE/E0| = 4.8e-5`. These results use the file `benchmarks/master/states/spcfw1000_e1.state`. A file with full `f64` positions gives `F_rms = 4.8e-5`. The GPU uses `f32` positions, and this small change has a large effect on the forces of the bonds.
- **Kinetic energy at half steps**: The temperature, the pressure and the thermostat use the mean kinetic energy of the two adjacent half steps (`Jung, Kobayashi and Sugita 2018`). This value is necessary for the virial theorem, and GROMACS `md` uses the same temperature. The last column `T_full` comes from the velocities at the full step. For rigid water at 2 fs, it is approximately 2.5 K lower. The column `E_tot` uses the kinetic energy at the full step, because the potential energy is from the same time. Thus `E_tot` is not `KE + PE`. `--kinetic full` gives the values at the full step. The two-stage integrator always uses them.
- **Test suite**: The `md` crate includes 81 unit tests. Many of them are for `erfc`, mixed-radix FFT, real-space Ewald forces, virials, and finite differences. Other tests validate harmonic bonds, harmonic angles, SETTLE PBC invariants, and rigid or flexible water NVE energy. Parallel tests also validate parity between `1` and `4` threads for LJ, neutral binary LJ mixtures, PME, r-RESPA PME (`pme_every = 2`), and water. One test compares the 4-site water models with `all-pairs`, and the forces with the derivative of the energy. Three tests validate the two-stage integrator. One two-stage step with `lambda = 0.25` gives the same bits as two velocity Verlet steps of half the length (LJ). For rigid water, the energy fluctuation is smaller than with velocity Verlet when the two integrators calculate the forces the same number of times. The results with 4 threads agree with the results with 1 thread. One test makes sure that the cluster engines give the same bits when the scalar system does not calculate the start forces. One test makes sure that the state of a cluster engine, in the atom sequence of the start state, is the start state. One test makes sure that the charges of a water state file agree with the water model. Other tests examine the analysis, the thermostat, the units (`md/src/units.rt`), and salt water. `scripts/ci_physics_gate.py` examines the forces, the energies, and the time step of all engines (CPU, Vulkan, and CUDA).
- **Tests for all types of systems**: These tests compare random systems on all engines, and random topologies with GROMACS. They use a different value for each part of an input, numbers of atoms near each limit, and random sequences of steps. `scripts/ci_fault_injection.py` puts known errors back into the code and makes sure that the tests find them (see [`CONTRIBUTING.md`](CONTRIBUTING.md)).
- **Laws of physics**: `rattle verify SPEC` examines if an engine obeys the laws of mechanics for your system. Examples are the laws of Newton, the balances of mass, momentum and energy, two equal systems, and the laws of Coulomb. `scripts/ci_thermodynamics.py` examines the laws of thermodynamics. For example, heat goes from hot atoms to cold atoms, and the energies have the distribution of Boltzmann.

### 5. Stress tests

The [`stress` tests](benchmarks/master/README.md#stress-tests) use SPC/E water at a low temperature (238 K) and LJ at a high temperature and density ($T^{\ast}=4$, $\rho^{\ast}=0.85$). The table gives the time for each step in microseconds, best of 3, on a `Core Ultra 9 285` (4 cores) and an `RTX 5070`. The options of GROMACS are the same as in part 1, and Rattle uses its default lists:

| System | Rattle CPU `f32` | GROMACS CPU mixed | Rattle CUDA | Rattle Vulkan | GROMACS GPU `md` | OpenMM GPU single |
|---|---:|---:|---:|---:|---:|---:|
| SPC/E, 3,000 atoms, 238 K | **230** | 274 | **23.2** | 29.4 | 40.1 | 78.1 |
| LJ, 4,000 atoms, $T^{\ast}=4$ | **73.9** | 82.5 | **20.4** | 22.0 | 25.3 | 62.5 |
| LJ, 32,000 atoms, $T^{\ast}=4$ | **531** | 555 | **54.2** | 62.9 | 81.5 | 97.8 |
| Slab, SPC/E, 3,000 atoms, $1\times1\times3$ box | **267** | 368 | **26.3** | 31.6 | 42.2 | 85.1 |
| Slab, SPC/E, 24,000 atoms, $1\times1\times3$ box | **2,301** | 2,805 | **104** | 122 | 154 | 181 |
| 2 M NaCl, 5,054 sites, Madrid-2019 + TIP4P/2005 | **374** | 513 | **30.3** | 41.0 | 107 | 130 |

- **GPU, CUDA**: Rattle is faster for cold water (`1.73x`), 4,000 hot LJ atoms (`1.24x`), and 32,000 hot LJ atoms (`1.50x`). It is also faster for the small slab (`1.60x`), the large slab (`1.48x`), and salt water (`3.53x`). OpenMM is slower than Rattle for these systems.
- **GPU, Vulkan**: Rattle is faster for cold water (`1.36x`), 4,000 hot LJ atoms (`1.15x`), and 32,000 hot LJ atoms (`1.30x`). It is also faster for the small slab (`1.34x`), the large slab (`1.26x`), and salt water (`2.61x`).
- **CPU, 4 cores**: Rattle is faster for cold water (`1.19x`), 4,000 hot LJ atoms (`1.12x`), and 32,000 hot LJ atoms (`1.04x`). It is also faster for the small slab (`1.38x`), the large slab (`1.22x`), and salt water (`1.37x`).
- **4-site water on the CPU**: Oxygen atoms and charges are in different clusters. The pair list does not contain the pairs of clusters that have no forces between them. This makes TIP4P/2005 and salt water 15 to 26 % faster.
- **Rigid water on the GPU**: The constraints of rigid water use `f32` only, and there is no energy drift.
- **Virtual sites**: For salt water on the GPU, Rattle is faster than GROMACS: `3.53x` with CUDA and `2.61x` with Vulkan. GROMACS cannot use `-update gpu` with virtual sites.
- **Properties of salt water**: For the diffusion coefficients of water and ions, the difference from the known values of the model is 3 % or less. The [density and viscosity](benchmarks/master/README.md#density-diffusion-and-viscosity) also agree.
- **The difference decreases**: Hot atoms move quickly, and thus Rattle must make a new pair list more frequently. For 32,000 LJ atoms on the GPU, the speed of Rattle with CUDA against OpenMM decreases from `2.36x` to `1.80x`.
- **LJ and water in a full box on the CPU**: On 2 to 24 cores, Rattle is faster or equal (see part 1). On 1 core, GROMACS is faster for water with 24,000 atoms.
- **Surface tension of the slabs**: Rattle and GROMACS agree: 54.5 ± 0.2 and 55.0 ± 0.4 `mN/m`.
- **Cause of the differences**: The [`deep_dive`](benchmarks/deep_dive/) tests compare the parts of a step in Rattle and GROMACS. On the CPU, GROMACS calculates a smaller number of pairs, because its default list does not contain all pairs near the cutoff. The default lists of Rattle contain all pairs. With `--list-move`, the engine makes a new list less frequently.
- **Time for each option**: The [`features`](benchmarks/features/) tests give the time of each option, for example the thermostat, the pressure tensor, and the test insertions. They also include bonds with a constant length, the barostat, dihedral angles, virtual sites, and many atom types.
- **Pair lists**: The tests compared the lists with all pairs. They found 0 pairs that were not in the list and 0 double pairs, and no GPU list was too small.
- **Energy drift**: Three simulations of 2 ns show no drift in cold water with `f32`, `--precision mixed`, or the GPU. No slope is larger than 1.3 times its error.

## Command examples

```sh
# 4,000-atom supercritical LJ on 4 CPU threads
md_sim --cells 10 --density 0.7 --temp 2.0 --dt 0.005 --engine cluster-f32 --threads 4

# The same number of atoms with the Lennard-Jones/spline potential
md_sim --potential lj-spline --cells 10 --density 0.7 --temp 2.0 --dt 0.005 --engine cluster-f32 --threads 4

# The canonical ensemble at T = 2.0. The two last columns are the heat and the constant energy
md_sim --potential lj-spline --cells 10 --density 0.7 --temp 2.0 --dt 0.0025 --thermostat csvr --tau-t 0.5 --threads 4

# A slab with the profiles of the density, the temperature and the pressure, the surface tension, and the surface waves
md_gpu --potential lj-spline --cells 10 --density 0.75 --temp 0.7 --box 0,0,52.4 --thermostat csvr --tau-t 0.5 --steps 600000 --sample-every 50 --pressure-tensor --analyze-slab --dz 0.2 --cw-grid 16,16 --analysis-out slab.json

# A droplet with the pressure in spherical shells and the number of atoms in the largest cluster
md_gpu --potential lj-spline --cells 10 --density 0.75 --temp 0.7 --box 32,32,32 --thermostat csvr --tau-t 0.5 --steps 600000 --sample-every 50 --analyze-sphere droplet --dr 0.25 --order-param stillinger --analysis-out droplet.json

# A cylinder of liquid along Z with the pressures along r, phi and Z in rings around its axis (use `vapor` for a cylinder of vapor)
md_gpu --potential lj-spline --cells 8 --density 0.75 --temp 0.7 --box 28,28,0 --thermostat csvr --tau-t 0.5 --steps 600000 --sample-every 50 --pressure-tensor --analyze-cylinder liquid --dr 0.25 --analysis-out cylinder.json

# A liquid slab of 4,000 atoms with vacuum along Z (a value of 0 keeps the side of the liquid)
md_sim --potential lj-spline --cells 10 --density 0.7 --temp 0.8 --box 0,0,54 --engine cluster-f32 --threads 4

# A slab of 1,000 SPC/E molecules with the pressure tensor in bar. The JSON file also gives the surface tension (`bar nm`)
md_sim --water spce --molecules-side 10 --box 0,0,9.3 --equil 1000 --steps 1000 --sample-every 50 --pressure-tensor --analysis-out water.json --engine cluster-f32 --threads 4

# 1,000 rigid SPC/E water molecules (3,000 atoms) on all CPU cores
md_sim --water spce --molecules-side 10 --equil 200 --steps 1000 --engine cluster-f32 --threads 0

# 2 M salt water (TIP4P/2005 and Madrid-2019): 45 pairs of ions and 1,241 water molecules
md_sim --water tip4p2005 --nacl 45 --molecules-side 11 --density 1.072 --equil 1000 --steps 1000 --engine cluster-f32 --threads 0

# 1,000 flexible SPC/Fw water molecules on all CPU cores
md_sim --water spcfw --molecules-side 10 --equil 200 --steps 1000 --engine cluster-f32 --threads 0

# 1,000 rigid SPC/E water molecules with the two-stage integrator at 4 fs and symplectic r-RESPA PME (every 2 stages)
md_sim --water spce --molecules-side 10 --equil 200 --steps 500 --dt 0.004 --integrator two-stage --pme-every 2 --engine cluster-f32 --threads 0

# 1,000 rigid SPC/E water molecules for 1 ns without removal of the velocity of the center of mass (as GROMACS comm-mode = None; the default --comm-every 100 is as GROMACS comm-mode = Linear)
md_sim --water spce --molecules-side 10 --equil 200 --steps 500000 --comm-every 0 --engine cluster-f32 --threads 0

# 1,000 rigid SPC/E water molecules with the positions in f64 (drift and SETTLE in f64; forces and PME from f32 copies)
md_sim --water spce --molecules-side 10 --equil 200 --steps 1000 --engine cluster-f32 --precision mixed --threads 0

# The same bits in each run with the same --threads: each thread does the same chunks of work (cluster engines)
md_sim --water spce --molecules-side 10 --equil 200 --steps 1000 --engine cluster-f32 --deterministic yes --threads 4

# 8,000 rigid SPC/E water molecules (24,000 atoms) on Vulkan GPU. The program compares the forces and 3 steps with the CPU f64 engine
md_gpu --water spce --molecules-side 20 --equil 50 --steps 1000 --validate

# The same on Vulkan GPU with the two-stage integrator at 4 fs and symplectic r-RESPA PME
md_gpu --water spce --molecules-side 20 --equil 50 --steps 500 --dt 0.004 --integrator two-stage --pme-every 2 --profile

# 8,000 rigid SPC/E water molecules on NVIDIA CUDA GPU (zero build-time CUDA SDK, runtime NVRTC + CUDA graphs)
md_cuda --water spce --molecules-side 20 --equil 50 --steps 1000 --validate

# The same on NVIDIA CUDA GPU with the two-stage integrator at 4 fs and symplectic r-RESPA PME
md_cuda --water spce --molecules-side 20 --equil 50 --steps 500 --dt 0.004 --integrator two-stage --pme-every 2 --profile

# Make the tool environments in .tools/ one time: STE checker, GROMACS, LAMMPS and OpenMM (versions in env/)
python3 scripts/setup_env.py

# Run the local CI checks (the pre-push hook in scripts/hooks does this)
python3 scripts/run_ci_local.py

# Run benchmark suites
.tools/md-env/bin/python benchmarks/bench_water.py
.tools/md-env/bin/python benchmarks/bench_multicore.py
.tools/md-env/bin/python benchmarks/bench_gpu.py
```

## Contracts and proofs

The Rattle compiler (toolchain version `3237c14`) proves the `md` library, its tests, and `md_sim`. This project adds no axioms.

```bash
python3 scripts/ci_check.py --check proof   # prove md, its tests and md_sim (bazel and the Rattle compiler)
python3 scripts/ci_check.py --check antt    # examine the types of the .antt files (only the antt tool; this is not a proof)
python3 scripts/ci_check.py --check trust   # examine the rustc path: the SIMD shim and the script that removes contracts
```

For the proofs, put the Rattle toolchain at the path in `MODULE.bazel`, with its compiler in `build/rattle`. The first proof also includes the standard library and uses approximately 720 s on 4 CPU cores. If a tool is not available, the script writes `SKIPPED` and does not do the check.

All modules in `md/src/` and `sim/src/main.rt` have a proof that they have no memory errors. A `#[total]` function also always stops and has no panic. Some modules have contracts for more properties:

| Property | Files | Limits of the proof |
|---|---|---|
| All atom arrays keep one length. Some operations do not change the positions or velocities. | `system.rt`, `cluster.rt` | |
| Each atom is in one and only one slot of the clusters between two steps. The engines give each atom the values of its slot. | `cluster.rt`, `md/specs/Slots.antt` | After each sort, the code examines the slots and stops if they are not correct. The proof uses this check. It does not show that the sort is correct. |
| `wrap_box` and the wrap functions of the engines give positions in `[0, L)`. `min_image` gives components in `[-L/2, L/2]`. `L` is the side of the box along each axis. | `vec3.rt`, `md/specs/Box.antt` | A `NaN` stays a `NaN`. The proof does not show that the result is the nearest image. It does not apply to the wrap and minimum-image code in the SIMD kernels. |
| The search for near columns and cells finds each periodic image in its range one time, also in small boxes. | `neighbor.rt`, `cluster.rt`, `md/specs/Columns.antt` | The proof applies to the numbers of the columns and boxes. It does not apply to the distance tests in floating point, the images along `z`, or the range. Tests compare the pairs with all pairs. |
| The atom indices of bonds, angles, water molecules and `M` sites, the rows of the exclusion list, and the pair table for salt water stay in their arrays. | `topology.rt`, `md/specs/Indices.antt` | The code examines a new topology one time and stops if an index is not correct. The kernels in `cluster.rt` have an `f32` or `f64` copy of the pair table. For this copy, the proof shows only that there are no memory errors. |
| `Vec3` operators do the correct `IEEE-754` operations. | `vec3.rt`, `md/specs/Operators.antt` | |

The `analysis.rt`, `csvr.rt`, `input.rt`, `params.rt`, `pme.rt`, `potential.rt`, `rng.rt`, `settle.rt`, `shared.rt`, `simd_ops.rt`, and `units.rt` modules have no contracts for their results.

### Limits of Rattle and AnTT

- **Physics and precision**: There is no proof of the forces, the energy, the PME error, or SETTLE. The tests and benchmarks compare these results with GROMACS, OpenMM, and LAMMPS. A proof of these results in floating point is possible with AnTT, but it is too much work for this project.
- **The GPU**: You cannot use Rattle for this part. The `gpu/src/` and `cuda/src/` files are `Rust` code with `unsafe` FFI functions, `gpu/shaders/` contains `GLSL`, and `cuda/src/kernels.cu` contains `CUDA` kernels. Rattle cannot compile code for a GPU. In Rattle, the contract of each C function is an axiom without a proof. Thus no proof can apply to a shader, a CUDA kernel, or the GPU host code. The `--validate` option compares the forces and three steps with `cluster-f64`. The `--check-list` option compares the pair list with all pairs.
- **AVX2 and FMA instructions**: Rattle does not have `core::arch`. Thus the AVX2 and FMA shim is `Rust` code with `unsafe` code, and it has no proof.
- **Threads without locks**: The `rustc` procedure replaces `md/src/shared.rt` with `md/shim/shared.rs`. This shim is `Rust` code with `unsafe` code, and it has no proof. `scripts/ci_threads.py` examines it with `ThreadSanitizer`.
- **Files and speed**: The proof does not apply to the data in files (`allows = no_claim`), the time, or the quantity of memory.
- **Other systems**: The proof is only for Linux on `x86-64` CPUs.
- **Scripts**: The benchmark and CI scripts are Python code without proofs.

### Trust boundary

The proofs do not include these parts. An error in one of these parts can give incorrect results, although all proofs are correct:

1. **The `rustc` procedure**: `rustc`, the script that removes the contracts, the AVX2 and FMA shim, and `md/shim/shared.rs`. The `trust` check compares the tokens of each source file before and after the script. It also compares each SIMD shim operation with scalar code. `scripts/ci_threads.py` examines `md/shim/shared.rs` with `ThreadSanitizer`. Most operations give the same bits. These operations are different. The `rcp` and `rsqrt` operations have a difference of at most 3 and 4 ULP, because they use an estimate from the CPU. The sums add the lanes in a different sequence. For `min` and `max`, a `NaN` or two zeros with different signs can give the other input value.
2. **The GPU code** in `gpu/` (Vulkan) and `cuda/` (CUDA): only numerical tests examine it.
3. **The tools**: the AnTT proof checker, the first stage of the Rattle compiler, and its models of the CPU and Linux. The `README` of Rattle tells you: `Research preview. Not maintained`. The Rattle [list of known problems](https://github.com/anthropics/rattle/blob/main/rattle/docs/THREAT_MODEL.md) tells you that the first stage of the compiler can compile some code incorrectly.
4. **The contracts**: a proof shows only the properties in the contract. Read the files in `md/specs/`.
