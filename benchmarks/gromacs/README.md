# Rattle and GROMACS 2026.3

Time for each MD step on a Core Ultra 9 285 (8 P-cores and 16 E-cores) and an RTX 5070. The start states, the cutoffs, the time steps and the PME grids are the same for the two programs. The tests ran as one SLURM job with the full computer, and no other program used the GPU or the CPUs.

GROMACS has many options with an effect on its speed. [`compare.py`](compare.py) first tries them with one run each, and then measures the three fastest ones again. The tables give the shortest time of 3 runs.

| | Setup |
|---|---|
| Rattle, GPU | `md_gpu`, `f32`, one CPU thread, default options |
| Rattle, CPU | `md_sim --engine cluster-f32 --threads N`, default options |
| GROMACS, GPU | CUDA build, `md` (leap-frog), `-nb gpu -pme gpu -update gpu`, default buffer (0.005 kJ/mol/ps). Options: 1, 4, 8 or 24 CPU threads, a new pair list each 20, 40, 100 or 200 steps, with and without `GMX_CUDA_GRAPH=1`. For salt water, the update is on the CPU, because GROMACS cannot move virtual sites on the GPU. |
| GROMACS, CPU | mixed precision, AVX2. Options: a new pair list each 10, 20, 40 or 80 steps with the default buffer, or each 10 steps with a fixed buffer; N, N/2 or 1 ranks, with and without ranks for PME only; `md` or `md-vv` |

- **Rattle** is the default. Its pair lists contain all pairs in the cutoff.
- **Rattle, `--list-move`** makes a new list less frequently (value 1.5 for LJ and 3 for water). A small number of pairs near the cutoff is then possibly not in the list for some steps. The default buffer of GROMACS accepts such an error too. [Energy drift](#energy-drift-with---list-move) gives the effect on the energy.
- The PME grid and the cutoff stay the same (`-notunepme`). GROMACS can also change them during a simulation.
- If "GROMACS / Rattle" is larger than 1, Rattle with its default lists is faster.

## GPU: RTX 5070 (µs for each step)

| System | Rattle, 1 thread | Rattle, `--list-move` | GROMACS, best number of threads | GROMACS, 1 thread | GROMACS / Rattle | Options of GROMACS |
|---|---:|---:|---:|---:|---:|---|
| LJ, 4,000 atoms | 22.5 | 20.8 | 22.7 | 25.3 | 1.01 | 4 threads, `nstlist` 40, CUDA graph |
| LJ, 32,000 atoms | 57.4 | 49.0 | 69.5 | 88.8 | 1.21 | 4 threads, `nstlist` 40, CUDA graph |
| LJ, 108,000 atoms | 158 | 134 | 185 | 258 | 1.17 | 8 threads, `nstlist` 40, CUDA graph |
| Hot LJ, 4,000 atoms | 29.0 | 24.5 | 25.3 | 29.6 | 0.87 | 4 threads, `nstlist` 40, CUDA graph |
| Hot LJ, 32,000 atoms | 80.5 | 64.9 | 81.5 | 116 | 1.01 | 4 threads, `nstlist` 40, CUDA graph |
| Water, 3,000 atoms | 33.2 | 32.1 | 40.2 | 40.2 | 1.21 | 1 thread, `nstlist` 100, CUDA graph |
| Water, 24,000 atoms | 136 | 124 | 130 | 143 | 0.96 | 4 threads, `nstlist` 100, CUDA graph |
| Water, 81,000 atoms | 388 | 363 | 364 | 446 | 0.94 | 8 threads, `nstlist` 100 |
| Cold water, 3,000 atoms | 33.0 | 32.0 | 40.1 | 40.1 | 1.22 | 1 thread, `nstlist` 200, CUDA graph |
| Salt water, 5,054 sites | 48.5 | 47.6 | 107 | 114 | 2.21 | 4 threads, `nstlist` 200 |
| Water slab, 3,000 atoms | 34.1 | 32.8 | 42.2 | 42.2 | 1.24 | 1 thread, `nstlist` 100, CUDA graph |
| Water slab, 24,000 atoms | 154 | 146 | 154 | 164 | 1.00 | 4 threads, `nstlist` 100, CUDA graph |

Rattle is faster for 32,000 LJ atoms (`1.21x`), 108,000 LJ atoms (`1.17x`), and water with 3,000 atoms (`1.21x`). It is also faster for the small slab (`1.24x`), cold water (`1.22x`), and salt water (`2.21x`). GROMACS is faster for water with 24,000 atoms (`1.05x`), water with 81,000 atoms (`1.07x`), and 4,000 hot LJ atoms (`1.15x`). The two have almost the same speed for 4,000 LJ atoms, the large slab, and 32,000 hot LJ atoms.

## CPU: Core Ultra 9 285 (µs for each step)

| System | Threads | Rattle | Rattle, `--list-move` | GROMACS `md` | GROMACS `md-vv` | GROMACS / Rattle | Options of GROMACS |
|---|---:|---:|---:|---:|---:|---:|---|
| LJ, 4,000 atoms | 8 | 55.4 | 49.6 | 39.6 | 40.2 | 0.71 | `nstlist` 20, 8 ranks |
| LJ, 4,000 atoms | 24 | 47.6 | 44.1 | 33.2 | 33.8 | 0.70 | `nstlist` 20, 24 ranks |
| LJ, 32,000 atoms | 8 | 353 | 306 | 244 | 244 | 0.69 | `nstlist` 20, 8 ranks |
| LJ, 32,000 atoms | 24 | 258 | 232 | 185 | 187 | 0.72 | `nstlist` 10, 24 ranks |
| Hot LJ, 4,000 atoms | 4 | 108 | 92.0 | 82.5 | 84.5 | 0.76 | `nstlist` 10, 4 ranks |
| Hot LJ, 4,000 atoms | 8 | 70.7 | 59.6 | 48.8 | 49.2 | 0.69 | `nstlist` 20, 8 ranks |
| Hot LJ, 4,000 atoms | 24 | 56.2 | 49.8 | 39.2 | 40.0 | 0.70 | `nstlist` 20, 24 ranks |
| Hot LJ, 32,000 atoms | 4 | 750 | 646 | 560 | 555 | 0.74 | `nstlist` 20, 4 ranks |
| Hot LJ, 32,000 atoms | 8 | 436 | 373 | 295 | 293 | 0.67 | `nstlist` 20, 8 ranks |
| Hot LJ, 32,000 atoms | 24 | 312 | 276 | 209 | 211 | 0.67 | `nstlist` 10, 24 ranks |
| Water, 3,000 atoms | 8 | 216 | 181 | 158 | 164 | 0.73 | `nstlist` 20, 8 ranks with 2 for PME |
| Water, 3,000 atoms | 24 | 158 | 141 | 107 | 109 | 0.68 | `nstlist` 20, 24 ranks with 6 for PME |
| Water, 24,000 atoms | 8 | 1,464 | 1,257 | 1,072 | 1,075 | 0.73 | `nstlist` 20, 8 ranks |
| Water, 24,000 atoms | 24 | 1,026 | 894 | 695 | 702 | 0.68 | `nstlist` 20, 24 ranks with 8 for PME |
| Cold water, 3,000 atoms | 4 | 350 | 317 | 283 | 285 | 0.81 | `nstlist` 20, 4 ranks |
| Cold water, 3,000 atoms | 8 | 201 | 178 | 153 | 150 | 0.75 | `nstlist` 20, 8 ranks with 2 for PME |
| Cold water, 3,000 atoms | 24 | 153 | 141 | 104 | 106 | 0.68 | `nstlist` 20, 24 ranks with 6 for PME |
| Salt water, 5,054 sites | 4 | 588 | 495 | 517 | 535 | 0.88 | `nstlist` 20, 4 ranks without PME ranks |
| Salt water, 5,054 sites | 8 | 337 | 281 | 303 | 314 | 0.90 | `nstlist` 20, 8 ranks |
| Salt water, 5,054 sites | 24 | 251 | 214 | 197 | 203 | 0.79 | `nstlist` 20, 24 ranks |
| Water slab, 3,000 atoms | 4 | 378 | 342 | 370 | 376 | 0.98 | `nstlist` 20, 4 ranks with 1 for PME |
| Water slab, 3,000 atoms | 8 | 231 | 198 | 275 | 280 | 1.19 | `nstlist` 20, 8 ranks without PME ranks |
| Water slab, 3,000 atoms | 24 | 186 | 169 | 165 | 168 | 0.89 | `nstlist` 40, 24 ranks with 6 for PME |
| Water slab, 24,000 atoms | 4 | 3,113 | 2,798 | 2,825 | 2,825 | 0.91 | `nstlist` 10, 4 ranks |
| Water slab, 24,000 atoms | 8 | 1,704 | 1,487 | 1,753 | 1,743 | 1.02 | `nstlist` 20, 4 ranks |
| Water slab, 24,000 atoms | 24 | 1,450 | 1,373 | 976 | 991 | 0.67 | `nstlist` 20, 24 ranks without PME ranks |

- **8 cores**: Rattle is faster for the small slab (`1.19x`). GROMACS is faster for 4,000 LJ atoms (`1.40x`), 32,000 LJ atoms (`1.45x`), and water with 3,000 atoms (`1.37x`). It is also faster for water with 24,000 atoms (`1.37x`), cold water (`1.34x`), and 4,000 hot LJ atoms (`1.45x`). It is also faster for 32,000 hot LJ atoms (`1.48x`) and salt water (`1.11x`). The two have almost the same speed for the large slab.
- **24 cores**: GROMACS is faster for 4,000 LJ atoms (`1.43x`), 32,000 LJ atoms (`1.39x`), and water with 3,000 atoms (`1.47x`). It is also faster for water with 24,000 atoms (`1.48x`), the small slab (`1.12x`), and the large slab (`1.49x`). It is also faster for cold water (`1.48x`), 4,000 hot LJ atoms (`1.43x`), and 32,000 hot LJ atoms (`1.49x`). It is also faster for salt water (`1.27x`).
- **4 cores**: GROMACS is faster for the large slab (`1.10x`), cold water (`1.24x`), and 4,000 hot LJ atoms (`1.31x`). It is also faster for 32,000 hot LJ atoms (`1.35x`) and salt water (`1.14x`). The two have almost the same speed for the small slab.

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
