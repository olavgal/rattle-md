# Rattle and GROMACS 2026.3

Time for each MD step on a Core Ultra 9 285 (8 P-cores and 16 E-cores) and an RTX 5070. The start states, the cutoffs, the time steps and the PME grids are the same for the two programs. The tests ran as SLURM jobs with the full computer, and no other program used the GPU or the CPUs.

GROMACS has many options with an effect on its speed. [`compare.py`](compare.py) first tries them with one run each, and then measures the three fastest ones again. The tables give the shortest time of 3 runs. For Rattle, the GPU times are from the last test of the two programs. The CPU times are from a later version and a later test on the same computer. For GROMACS, there are two or three tests with the same program and the same options, and the tables give the shortest time of all tests. In the last test, the script used the first runs of an earlier test (`TRIALS`).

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

## GPU: RTX 5070 (µs for each step)

| System | Rattle CUDA | Rattle Vulkan | CUDA, `--list-move` | Vulkan, `--list-move` | GROMACS, best number of threads | GROMACS, 1 thread | GROMACS / CUDA | GROMACS / Vulkan | Options of GROMACS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| LJ, 4,000 atoms | 18.5 | 17.9 | 16.5 | 16.5 | 22.7 | 25.3 | 1.23 | 1.27 | 4 threads, `nstlist` 40, CUDA graph |
| LJ, 32,000 atoms | 51.4 | 48.9 | 43.5 | 43.4 | 68.5 | 88.8 | 1.33 | 1.40 | 4 threads, `nstlist` 40, CUDA graph |
| LJ, 108,000 atoms | 146 | 152 | 124 | 129 | 184 | 258 | 1.26 | 1.21 | 8 threads, `nstlist` 40, CUDA graph |
| Hot LJ, 4,000 atoms | 24.3 | 22.2 | 19.0 | 18.1 | 25.3 | 29.6 | 1.04 | 1.14 | 4 threads, `nstlist` 40, CUDA graph |
| Hot LJ, 32,000 atoms | 66.5 | 65.4 | 54.2 | 54.7 | 81.5 | 116 | 1.23 | 1.25 | 4 threads, `nstlist` 40, CUDA graph |
| Water, 3,000 atoms | 25.5 | 30.3 | 24.7 | 29.7 | 40.2 | 40.2 | 1.58 | 1.33 | 1 thread, `nstlist` 100, CUDA graph |
| Water, 24,000 atoms | 114 | 123 | 106 | 116 | 130 | 143 | 1.14 | 1.05 | 4 threads, `nstlist` 100, CUDA graph |
| Water, 81,000 atoms | 344 | 363 | 328 | 353 | 364 | 446 | 1.06 | 1.00 | 8 threads, `nstlist` 100 |
| Cold water, 3,000 atoms | 25.2 | 30.2 | 24.6 | 29.6 | 40.1 | 40.1 | 1.59 | 1.33 | 1 thread, `nstlist` 200, CUDA graph |
| Salt water, 5,054 sites | 33.8 | 42.5 | 33.0 | 41.7 | 107 | 113 | 3.17 | 2.52 | 4 threads, `nstlist` 200 |
| Water slab, 3,000 atoms | 28.7 | 35.4 | 28.2 | 34.4 | 42.2 | 42.2 | 1.47 | 1.19 | 1 thread, `nstlist` 100, CUDA graph |
| Water slab, 24,000 atoms | 130 | 144 | 125 | 136 | 154 | 163 | 1.18 | 1.07 | 4 threads, `nstlist` 100, CUDA graph |

- **CUDA**: Rattle is faster for 4,000 LJ atoms (`1.23x`), 32,000 LJ atoms (`1.33x`), and 108,000 LJ atoms (`1.26x`). It is also faster for water with 3,000 atoms (`1.58x`), water with 24,000 atoms (`1.14x`), and water with 81,000 atoms (`1.06x`). It is also faster for the small slab (`1.47x`), the large slab (`1.18x`), and cold water (`1.59x`). It is also faster for 4,000 hot LJ atoms (`1.04x`), 32,000 hot LJ atoms (`1.23x`), and salt water (`3.17x`).
- **Vulkan**: Rattle is faster for 4,000 LJ atoms (`1.27x`), 32,000 LJ atoms (`1.40x`), and 108,000 LJ atoms (`1.21x`). It is also faster for water with 3,000 atoms (`1.33x`), water with 24,000 atoms (`1.05x`), and the small slab (`1.19x`). It is also faster for the large slab (`1.07x`), cold water (`1.33x`), and 4,000 hot LJ atoms (`1.14x`). It is also faster for 32,000 hot LJ atoms (`1.25x`) and salt water (`2.52x`). The two have almost the same speed for water with 81,000 atoms.

## CPU: Core Ultra 9 285 (µs for each step)

| System | Threads | Rattle | Rattle, `--list-move` | GROMACS `md` | GROMACS `md-vv` | GROMACS / Rattle | Options of GROMACS |
|---|---:|---:|---:|---:|---:|---:|---|
| LJ, 4,000 atoms | 8 | 39.5 | 36.3 | 39.4 | 40.2 | 1.00 | `nstlist` 20, 8 ranks |
| LJ, 4,000 atoms | 24 | 39.1 | 37.0 | 33.1 | 33.8 | 0.85 | `nstlist` 20, 24 ranks |
| LJ, 32,000 atoms | 8 | 256 | 230 | 242 | 244 | 0.95 | `nstlist` 20, 8 ranks |
| LJ, 32,000 atoms | 24 | 207 | 192 | 184 | 186 | 0.89 | `nstlist` 10, 24 ranks |
| Hot LJ, 4,000 atoms | 4 | 77.9 | 69.2 | 82.5 | 84.5 | 1.06 | `nstlist` 10, 4 ranks |
| Hot LJ, 4,000 atoms | 8 | 47.6 | 41.9 | 48.8 | 49.2 | 1.03 | `nstlist` 20, 8 ranks |
| Hot LJ, 4,000 atoms | 24 | 44.6 | 41.2 | 39.2 | 39.9 | 0.88 | `nstlist` 20, 24 ranks |
| Hot LJ, 32,000 atoms | 4 | 551 | 490 | 560 | 555 | 1.01 | `nstlist` 20, 4 ranks |
| Hot LJ, 32,000 atoms | 8 | 309 | 274 | 295 | 292 | 0.95 | `nstlist` 20, 8 ranks |
| Hot LJ, 32,000 atoms | 24 | 245 | 225 | 209 | 211 | 0.85 | `nstlist` 10, 24 ranks |
| Water, 3,000 atoms | 8 | 165 | 158 | 158 | 161 | 0.96 | `nstlist` 20, 8 ranks with 2 for PME |
| Water, 3,000 atoms | 24 | 120 | 116 | 107 | 108 | 0.89 | `nstlist` 20, 24 ranks with 6 for PME |
| Water, 24,000 atoms | 8 | 1,213 | 1,129 | 1,072 | 1,075 | 0.88 | `nstlist` 20, 8 ranks |
| Water, 24,000 atoms | 24 | 774 | 736 | 693 | 702 | 0.90 | `nstlist` 20, 24 ranks without PME ranks |
| Cold water, 3,000 atoms | 4 | 277 | 259 | 274 | 285 | 0.99 | `nstlist` 20, 4 ranks with 1 for PME |
| Cold water, 3,000 atoms | 8 | 158 | 157 | 147 | 150 | 0.93 | `nstlist` 20, 8 ranks with 2 for PME |
| Cold water, 3,000 atoms | 24 | 117 | 114 | 103 | 106 | 0.88 | `nstlist` 20, 24 ranks with 6 for PME |
| Salt water, 5,054 sites | 4 | 444 | 412 | 513 | 532 | 1.15 | `nstlist` 20, 4 ranks |
| Salt water, 5,054 sites | 8 | 250 | 238 | 303 | 314 | 1.21 | `nstlist` 20, 8 ranks |
| Salt water, 5,054 sites | 24 | 180 | 171 | 197 | 202 | 1.09 | `nstlist` 20, 24 ranks |
| Water slab, 3,000 atoms | 4 | 312 | 298 | 370 | 376 | 1.19 | `nstlist` 20, 4 ranks with 1 for PME |
| Water slab, 3,000 atoms | 8 | 180 | 173 | 275 | 276 | 1.53 | `nstlist` 20, 8 ranks without PME ranks |
| Water slab, 3,000 atoms | 24 | 135 | 130 | 165 | 168 | 1.22 | `nstlist` 40, 24 ranks with 6 for PME |
| Water slab, 24,000 atoms | 4 | 2,601 | 2,438 | 2,805 | 2,815 | 1.08 | `nstlist` 10, 4 ranks without PME ranks |
| Water slab, 24,000 atoms | 8 | 1,379 | 1,281 | 1,753 | 1,743 | 1.26 | `nstlist` 20, 4 ranks |
| Water slab, 24,000 atoms | 24 | 939 | 890 | 976 | 986 | 1.04 | `nstlist` 20, 24 ranks without PME ranks |

- **8 cores**: Rattle is faster for the small slab (`1.53x`), the large slab (`1.26x`), and salt water (`1.21x`). GROMACS is faster for 32,000 LJ atoms (`1.05x`), water with 3,000 atoms (`1.05x`), and water with 24,000 atoms (`1.13x`). It is also faster for cold water (`1.07x`) and 32,000 hot LJ atoms (`1.06x`). The two have almost the same speed for 4,000 LJ atoms and 4,000 hot LJ atoms.
- **24 cores**: Rattle is faster for the small slab (`1.22x`), the large slab (`1.04x`), and salt water (`1.09x`). GROMACS is faster for 4,000 LJ atoms (`1.18x`), 32,000 LJ atoms (`1.12x`), and water with 3,000 atoms (`1.12x`). It is also faster for water with 24,000 atoms (`1.12x`), cold water (`1.14x`), and 4,000 hot LJ atoms (`1.14x`). It is also faster for 32,000 hot LJ atoms (`1.17x`).
- **4 cores**: Rattle is faster for the small slab (`1.19x`), the large slab (`1.08x`), and 4,000 hot LJ atoms (`1.06x`). It is also faster for salt water (`1.15x`). The two have almost the same speed for cold water and 32,000 hot LJ atoms.

Water is SPC/E with a cutoff of 0.9 nm. The slabs are in boxes of 1 × 1 × 3 with vapor on the two sides. Cold water has a temperature of 238 K. Hot LJ has $`T^{\ast} = 4`$ and $`\rho^{\ast} = 0.85`$, and the salt water has 2 mol/kg NaCl in TIP4P/2005 (Madrid-2019).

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
- [`results/5070_drift.txt`](results/5070_drift.txt): the energy drift with `--list-move`.
