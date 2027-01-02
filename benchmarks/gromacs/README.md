# Rattle and GROMACS 2026.3

Time for each MD step on a Core Ultra 9 285 (8 P-cores and 16 E-cores) and an RTX 5070. The start states, the cutoffs, the time steps and the PME grids are the same for the two programs. The tests ran as SLURM jobs with the full computer, and no other program used the GPU or the CPUs.

GROMACS has many options with an effect on its speed. [`compare.py`](compare.py) first tries them with one run each, and then measures the three fastest ones again. The tables give the shortest time of 3 runs. For Rattle, the CPU and GPU times are from a later version and later tests on the same computer. For GROMACS, there are two to four tests with the same program and the same options, and the tables give the shortest time of all tests. In the last test, the script used the first runs of an earlier test (`TRIALS`). That test measured the two programs on the CPU one after the other. The times of GROMACS were the same as before within 1 % for 21 of 26 measurements. The other five were 1 to 4 % longer. The tests with 1, 2 and 4 cores use the fast CPUs, and all options of GROMACS.

| | Setup |
|---|---|
| Rattle, GPU | `md_cuda` (CUDA) and `md_gpu` (Vulkan), `f32`, one CPU thread, default options |
| Rattle, CPU | `md_sim --engine cluster-f32 --threads N`, default options |
| GROMACS, GPU | CUDA build, `md` (leap-frog), `-nb gpu -pme gpu -update gpu`, default buffer (0.005 kJ/mol/ps). Options: 1, 4, 8 or 24 CPU threads, a new pair list each 20, 40, 100 or 200 steps, with and without `GMX_CUDA_GRAPH=1`. For salt water, the update is on the CPU, because GROMACS cannot move virtual sites on the GPU. |
| GROMACS, CPU | mixed precision, AVX2. Options: a new pair list each 10, 20, 40 or 80 steps with the default buffer, or each 10 steps with a fixed buffer; N, N/2 or 1 ranks, with and without ranks for PME only; `md` or `md-vv` |

- **Rattle** is the default. Its pair lists contain all pairs in the cutoff.
- **Rattle, `--list-move`** makes a new list less frequently (value 1.5 for LJ and 3 for water). A small number of pairs near the cutoff is then possibly not in the list for some steps. The default buffer of GROMACS accepts such an error too. [Energy drift](#energy-drift-with---list-move) gives the effect on the energy.
- The PME grid and the cutoff stay the same (`-notunepme`). GROMACS can also change them during a simulation.
- If "GROMACS / Rattle" is larger than 1, Rattle with its default lists is faster.
- All tables give the time for each step in microseconds (`µs/step`). For water with a time step of `2 fs`, the value in `ns/day` is `172,800 / (µs/step)`.

## GPU: RTX 5070 (µs for each step)

| System | Rattle CUDA | Rattle Vulkan | CUDA, `--list-move` | Vulkan, `--list-move` | GROMACS, best number of threads | GROMACS, 1 thread | GROMACS / CUDA | GROMACS / Vulkan | Options of GROMACS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| LJ, 4,000 atoms | 15.3 | 17.9 | 13.2 | 16.4 | 22.7 | 25.3 | 1.48 | 1.27 | 4 threads, `nstlist` 40, CUDA graph |
| LJ, 32,000 atoms | 38.3 | 46.5 | 31.8 | 40.9 | 68.5 | 88.8 | 1.79 | 1.47 | 4 threads, `nstlist` 40, CUDA graph |
| LJ, 108,000 atoms | 92.3 | 123 | 78.3 | 105 | 184 | 258 | 1.99 | 1.50 | 8 threads, `nstlist` 40, CUDA graph |
| Hot LJ, 4,000 atoms | 20.4 | 22.0 | 15.3 | 17.9 | 25.3 | 29.6 | 1.24 | 1.15 | 4 threads, `nstlist` 40, CUDA graph |
| Hot LJ, 32,000 atoms | 54.2 | 62.9 | 42.7 | 52.0 | 81.5 | 116 | 1.50 | 1.30 | 4 threads, `nstlist` 40, CUDA graph |
| Water, 3,000 atoms | 23.0 | 29.6 | 22.3 | 29.1 | 40.2 | 40.2 | 1.75 | 1.36 | 1 thread, `nstlist` 100, CUDA graph |
| Water, 24,000 atoms | 86.7 | 105 | 80.0 | 96.9 | 130 | 143 | 1.50 | 1.24 | 4 threads, `nstlist` 100, CUDA graph |
| Water, 81,000 atoms | 267 | 300 | 250 | 285 | 364 | 446 | 1.37 | 1.21 | 8 threads, `nstlist` 100 |
| Cold water, 3,000 atoms | 23.2 | 29.4 | 22.5 | 29.1 | 40.1 | 40.1 | 1.73 | 1.36 | 1 thread, `nstlist` 200, CUDA graph |
| Salt water, 5,054 sites | 30.3 | 41.0 | 29.5 | 40.7 | 107 | 113 | 3.53 | 2.61 | 4 threads, `nstlist` 200 |
| Water slab, 3,000 atoms | 26.3 | 31.6 | 25.8 | 31.1 | 42.2 | 42.2 | 1.60 | 1.34 | 1 thread, `nstlist` 100, CUDA graph |
| Water slab, 24,000 atoms | 104 | 122 | 99.0 | 116 | 154 | 163 | 1.48 | 1.26 | 4 threads, `nstlist` 100, CUDA graph |

- **CUDA**: Rattle is faster for 4,000 LJ atoms (`1.48x`), 32,000 LJ atoms (`1.79x`), and 108,000 LJ atoms (`1.99x`). It is also faster for water with 3,000 atoms (`1.75x`), water with 24,000 atoms (`1.50x`), and water with 81,000 atoms (`1.37x`). It is also faster for the small slab (`1.60x`), the large slab (`1.48x`), and cold water (`1.73x`). It is also faster for 4,000 hot LJ atoms (`1.24x`), 32,000 hot LJ atoms (`1.50x`), and salt water (`3.53x`).
- **Vulkan**: Rattle is faster for 4,000 LJ atoms (`1.27x`), 32,000 LJ atoms (`1.47x`), and 108,000 LJ atoms (`1.50x`). It is also faster for water with 3,000 atoms (`1.36x`), water with 24,000 atoms (`1.24x`), and water with 81,000 atoms (`1.21x`). It is also faster for the small slab (`1.34x`), the large slab (`1.26x`), and cold water (`1.36x`). It is also faster for 4,000 hot LJ atoms (`1.15x`), 32,000 hot LJ atoms (`1.30x`), and salt water (`2.61x`).

## CPU: Core Ultra 9 285 (µs for each step)

| System | Threads | Rattle | Rattle, `--list-move` | GROMACS `md` | GROMACS `md-vv` | GROMACS / Rattle | Options of GROMACS |
|---|---:|---:|---:|---:|---:|---:|---|
| LJ, 4,000 atoms | 1 | 176 | 162 | 207 | 206 | 1.17 | `nstlist` 20, 1 rank |
| LJ, 4,000 atoms | 2 | 106 | 99.7 | 117 | 117 | 1.10 | `nstlist` 20, 2 ranks |
| LJ, 4,000 atoms | 4 | 61.4 | 55.9 | 67.7 | 69.2 | 1.10 | `nstlist` 20, 4 ranks |
| LJ, 4,000 atoms | 8 | 35.4 | 32.7 | 39.4 | 40.2 | 1.11 | `nstlist` 20, 8 ranks |
| LJ, 4,000 atoms | 24 | 28.8 | 27.4 | 33.1 | 33.8 | 1.15 | `nstlist` 20, 24 ranks |
| LJ, 32,000 atoms | 1 | 1,408 | 1,289 | 1,582 | 1,596 | 1.12 | `nstlist` 20, 1 rank |
| LJ, 32,000 atoms | 2 | 791 | 729 | 839 | 840 | 1.06 | `nstlist` 20, 2 ranks |
| LJ, 32,000 atoms | 4 | 424 | 390 | 462 | 463 | 1.09 | `nstlist` 20, 4 ranks |
| LJ, 32,000 atoms | 8 | 231 | 214 | 242 | 244 | 1.05 | `nstlist` 20, 8 ranks |
| LJ, 32,000 atoms | 24 | 170 | 156 | 184 | 186 | 1.09 | `nstlist` 10, 24 ranks |
| Hot LJ, 4,000 atoms | 1 | 222 | 196 | 257 | 254 | 1.15 | `nstlist` 10, 1 rank |
| Hot LJ, 4,000 atoms | 2 | 133 | 120 | 141 | 142 | 1.06 | `nstlist` 20, 2 ranks |
| Hot LJ, 4,000 atoms | 4 | 73.9 | 66.3 | 82.5 | 83.5 | 1.12 | `nstlist` 10, 4 ranks |
| Hot LJ, 4,000 atoms | 8 | 42.9 | 38.1 | 48.8 | 49.2 | 1.14 | `nstlist` 20, 8 ranks |
| Hot LJ, 4,000 atoms | 24 | 33.5 | 30.9 | 39.1 | 39.9 | 1.17 | `nstlist` 20, 24 ranks |
| Hot LJ, 32,000 atoms | 4 | 531 | 476 | 560 | 555 | 1.04 | `nstlist` 20, 4 ranks |
| Hot LJ, 32,000 atoms | 8 | 285 | 256 | 294 | 292 | 1.03 | `nstlist` 20, 8 ranks |
| Hot LJ, 32,000 atoms | 24 | 206 | 190 | 209 | 211 | 1.01 | `nstlist` 10, 24 ranks |
| Water, 3,000 atoms | 1 | 840 | 781 | 861 | 872 | 1.03 | `nstlist` 20, 1 rank |
| Water, 3,000 atoms | 2 | 442 | 420 | 507 | 507 | 1.15 | `nstlist` 20, 2 ranks |
| Water, 3,000 atoms | 4 | 242 | 230 | 292 | 296 | 1.20 | `nstlist` 20, 4 ranks |
| Water, 3,000 atoms | 8 | 142 | 134 | 157 | 158 | 1.11 | `nstlist` 20, 8 ranks with 2 for PME |
| Water, 3,000 atoms | 24 | 105 | 102 | 107 | 108 | 1.02 | `nstlist` 20, 24 ranks with 6 for PME |
| Water, 24,000 atoms | 1 | 7,128 | 6,648 | 6,830 | 6,820 | 0.96 | `nstlist` 20, 1 rank |
| Water, 24,000 atoms | 2 | 3,764 | 3,499 | 3,790 | 3,793 | 1.01 | `nstlist` 20, 2 ranks |
| Water, 24,000 atoms | 4 | 1,928 | 1,817 | 2,027 | 2,037 | 1.05 | `nstlist` 20, 4 ranks |
| Water, 24,000 atoms | 8 | 1,039 | 972 | 1,072 | 1,072 | 1.03 | `nstlist` 20, 8 ranks |
| Water, 24,000 atoms | 24 | 698 | 657 | 693 | 702 | 0.99 | `nstlist` 20, 24 ranks without PME ranks |
| Cold water, 3,000 atoms | 1 | 794 | 749 | 844 | 851 | 1.06 | `nstlist` 20, 1 rank |
| Cold water, 3,000 atoms | 2 | 426 | 408 | 492 | 496 | 1.16 | `nstlist` 20, 2 ranks |
| Cold water, 3,000 atoms | 4 | 230 | 220 | 274 | 280 | 1.19 | `nstlist` 20, 4 ranks with 1 for PME |
| Cold water, 3,000 atoms | 8 | 136 | 131 | 147 | 150 | 1.08 | `nstlist` 20, 8 ranks with 2 for PME |
| Cold water, 3,000 atoms | 24 | 102 | 98.6 | 103 | 106 | 1.01 | `nstlist` 20, 24 ranks with 6 for PME |
| Salt water, 5,054 sites | 1 | 1,302 | 1,190 | 1,699 | 1,728 | 1.31 | `nstlist` 20, 1 rank |
| Salt water, 5,054 sites | 2 | 702 | 660 | 918 | 936 | 1.31 | `nstlist` 20, 2 ranks |
| Salt water, 5,054 sites | 4 | 374 | 349 | 513 | 532 | 1.37 | `nstlist` 20, 4 ranks |
| Salt water, 5,054 sites | 8 | 214 | 203 | 303 | 311 | 1.42 | `nstlist` 20, 8 ranks |
| Salt water, 5,054 sites | 24 | 162 | 152 | 197 | 202 | 1.22 | `nstlist` 20, 24 ranks |
| Water slab, 3,000 atoms | 1 | 867 | 817 | 933 | 936 | 1.08 | `nstlist` 20, 1 rank |
| Water slab, 3,000 atoms | 2 | 468 | 445 | 615 | 624 | 1.31 | `nstlist` 10, 2 ranks |
| Water slab, 3,000 atoms | 4 | 267 | 258 | 368 | 368 | 1.38 | `nstlist` 20, 4 ranks with 1 for PME |
| Water slab, 3,000 atoms | 8 | 155 | 147 | 275 | 276 | 1.77 | `nstlist` 20, 8 ranks without PME ranks |
| Water slab, 3,000 atoms | 24 | 125 | 120 | 165 | 168 | 1.32 | `nstlist` 40, 24 ranks with 6 for PME |
| Water slab, 24,000 atoms | 4 | 2,301 | 2,143 | 2,805 | 2,815 | 1.22 | `nstlist` 10, 4 ranks without PME ranks |
| Water slab, 24,000 atoms | 8 | 1,213 | 1,127 | 1,753 | 1,733 | 1.43 | `nstlist` 20, 4 ranks |
| Water slab, 24,000 atoms | 24 | 865 | 824 | 976 | 986 | 1.13 | `nstlist` 20, 24 ranks without PME ranks |

- **8 cores**: Rattle is faster for 4,000 LJ atoms (`1.11x`), 32,000 LJ atoms (`1.05x`), and water with 3,000 atoms (`1.11x`). It is also faster for water with 24,000 atoms (`1.03x`), the small slab (`1.77x`), and the large slab (`1.43x`). It is also faster for cold water (`1.08x`), 4,000 hot LJ atoms (`1.14x`), and salt water (`1.42x`). The two have almost the same speed for 32,000 hot LJ atoms.
- **24 cores**: Rattle is faster for 4,000 LJ atoms (`1.15x`), 32,000 LJ atoms (`1.09x`), and the small slab (`1.32x`). It is also faster for the large slab (`1.13x`), 4,000 hot LJ atoms (`1.17x`), and salt water (`1.22x`). The two have almost the same speed for water with 3,000 atoms, water with 24,000 atoms, and cold water. They also have almost the same speed for 32,000 hot LJ atoms.
- **4 cores**: Rattle is faster for 4,000 LJ atoms (`1.10x`), 32,000 LJ atoms (`1.09x`), and water with 3,000 atoms (`1.20x`). It is also faster for water with 24,000 atoms (`1.05x`), the small slab (`1.38x`), and the large slab (`1.22x`). It is also faster for cold water (`1.19x`), 4,000 hot LJ atoms (`1.12x`), and 32,000 hot LJ atoms (`1.04x`). It is also faster for salt water (`1.37x`).
- **2 cores**: Rattle is faster for 4,000 LJ atoms (`1.10x`), 32,000 LJ atoms (`1.06x`), and water with 3,000 atoms (`1.15x`). It is also faster for the small slab (`1.31x`), cold water (`1.16x`), and 4,000 hot LJ atoms (`1.06x`). It is also faster for salt water (`1.31x`). The two have almost the same speed for water with 24,000 atoms.
- **1 core**: Rattle is faster for 4,000 LJ atoms (`1.17x`), 32,000 LJ atoms (`1.12x`), and the small slab (`1.08x`). It is also faster for cold water (`1.06x`), 4,000 hot LJ atoms (`1.15x`), and salt water (`1.31x`). GROMACS is faster for water with 24,000 atoms (`1.05x`). The two have almost the same speed for water with 3,000 atoms.

Water is SPC/E with a cutoff of 0.9 nm. The slabs are in boxes of 1 × 1 × 3 with vapor on the two sides. Cold water has a temperature of 238 K. Hot LJ has $`T^{\ast} = 4`$ and $`\rho^{\ast} = 0.85`$, and the salt water has 2 mol/kg NaCl in TIP4P/2005 (Madrid-2019).

## CPU, molecules: Core i5-12600K (µs for each step)

| System | Threads | Rattle | Rattle, `--list-move` | GROMACS `md` | GROMACS `md-vv` | GROMACS / Rattle | Options of GROMACS |
|---|---:|---:|---:|---:|---:|---:|---|
| Ethanol, 9,000 atoms | 1 | 6,850 | 6,722 | 4,198 | 4,270 | 0.61 | `nstlist` 20, 1 rank |
| Ethanol, 9,000 atoms | 2 | 3,689 | 3,629 | 2,186 | 2,244 | 0.59 | `nstlist` 20, 2 ranks without PME ranks |
| Ethanol, 9,000 atoms | 4 | 1,913 | 1,876 | 1,187 | 1,209 | 0.62 | `nstlist` 20, 4 ranks |

- **System**: 1,000 molecules of ethanol ([`models/ethanol_opls.itp`](../../models/ethanol_opls.itp)) at 300 K, with a cutoff of 1.0 nm and a PME grid of 40 × 40 × 40. The bonds of hydrogen have a constant length (`h-bonds`, LINCS in GROMACS), and the time step is 2 fs. The program is `rattle` with the engine `cpu-f32`.
- **Start state**: [`molecules.py`](molecules.py) makes the inputs of the two programs. The potential energies are equal (−15 311 kJ/mol).
- **Computer**: each thread has one P-core. A second job used up to 4 other CPUs.
- **Result**: GROMACS is faster by a multiplier of 1.6. One cause is the forces in the molecules: GROMACS calculates 8 angles or dihedral angles together, and Rattle calculates one after the other.

## Energy drift with `--list-move`

NVE runs with `md_gpu` for 15 000 time units (LJ) and 3 ns (salt water). The values are the change of the total energy for each atom and unit of time, with the error from 10 parts of the run.

| System | Default lists | `--list-move` |
|---|---:|---:|
| LJ, $`T^{\ast} = 2`$, 4000 atoms, value 1.5 | (2.0 ± 2.0) × 10⁻⁷ | (−1.3 ± 1.4) × 10⁻⁷ |
| Hot LJ, $`T^{\ast} = 4`$, 4000 atoms, value 1.5 | (3.0 ± 0.3) × 10⁻⁶ | (3.3 ± 0.3) × 10⁻⁶ |
| Salt water, 5054 sites, value 3 (kJ/mol/ps) | (−0.5 ± 1.5) × 10⁻⁷ | (6.6 ± 1.2) × 10⁻⁷ |

- **LJ**: `--list-move` has no effect on the drift. Hot LJ also has a small drift with exact lists, thus the lists are not its cause.
- **Salt water**: with `--list-move 3`, the energy increases slowly. The temperature increases by less than 0.05 K for each ns. Use a smaller value for long NVE runs.

## Options of GROMACS with a large effect

- **CPU threads with the GPU**: GROMACS makes the pair list on the CPU. With one thread, 108 000 LJ atoms need 1.4 times and 81 000 water atoms 1.2 times the time of the best number of threads.
- **Interval of the pair list**: for LJ, 40 steps are much better than 100, because the list with 100 steps has a radius of 4.65 for a cutoff of 2.5.
- **Ranks**: with one rank and 24 threads, GROMACS needs 4.8 times as much time for water with 3000 atoms as with the best number of ranks.

## Files

- [`compare.py`](compare.py): the tests, and the tables on this page (`python3 compare.py table results/285_5070.txt`).
- [`results/285_5070.txt`](results/285_5070.txt): all values, also the first run with each option.
- [`molecules.py`](molecules.py) and [`results/12600K.txt`](results/12600K.txt): the inputs and all values for ethanol.
- [`results/5070_drift.txt`](results/5070_drift.txt): the energy drift with `--list-move`.
