# Rattle and GROMACS 2026.3

Time for each MD step on a Core Ultra 9 285 (8 P-cores and 16 E-cores) and an RTX 5070. The start states, the cutoffs, the time steps and the PME grids are the same for the two programs. The tests ran as SLURM jobs with the full computer, and no other program used the GPU or the CPUs.

GROMACS has many options with an effect on its speed. [`compare.py`](compare.py) first tries them with one run each, and then measures the three fastest ones again. The tables give the shortest time of 3 runs.

| | Setup |
|---|---|
| Rattle, GPU | `md_gpu`, `f32`, one CPU thread, default options |
| Rattle, CPU | `md_sim --engine cluster-f32 --threads N`, default options. These times are from a later test than the other times, on the same computer. That version has the [new pair kernel](../deep_dive/README.md#the-pair-kernel) and the [group of PME threads](../deep_dive/README.md#pme-on-some-of-the-threads). |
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
| LJ, 4,000 atoms | 8 | 46.2 | 42.3 | 39.6 | 40.2 | 0.86 | `nstlist` 20, 8 ranks |
| LJ, 4,000 atoms | 24 | 46.8 | 43.5 | 33.2 | 33.8 | 0.71 | `nstlist` 20, 24 ranks |
| LJ, 32,000 atoms | 8 | 292 | 260 | 244 | 244 | 0.84 | `nstlist` 20, 8 ranks |
| LJ, 32,000 atoms | 24 | 237 | 218 | 185 | 187 | 0.78 | `nstlist` 10, 24 ranks |
| Hot LJ, 4,000 atoms | 4 | 85.7 | 74.7 | 82.5 | 84.5 | 0.96 | `nstlist` 10, 4 ranks |
| Hot LJ, 4,000 atoms | 8 | 55.4 | 49.1 | 48.8 | 49.2 | 0.88 | `nstlist` 20, 8 ranks |
| Hot LJ, 4,000 atoms | 24 | 52.6 | 48.3 | 39.2 | 40.0 | 0.75 | `nstlist` 20, 24 ranks |
| Hot LJ, 32,000 atoms | 4 | 585 | 522 | 560 | 555 | 0.95 | `nstlist` 20, 4 ranks |
| Hot LJ, 32,000 atoms | 8 | 350 | 309 | 295 | 293 | 0.84 | `nstlist` 20, 8 ranks |
| Hot LJ, 32,000 atoms | 24 | 275 | 249 | 209 | 211 | 0.76 | `nstlist` 10, 24 ranks |
| Water, 3,000 atoms | 8 | 183 | 165 | 158 | 164 | 0.86 | `nstlist` 20, 8 ranks with 2 for PME |
| Water, 3,000 atoms | 24 | 132 | 125 | 107 | 109 | 0.81 | `nstlist` 20, 24 ranks with 6 for PME |
| Water, 24,000 atoms | 8 | 1,277 | 1,171 | 1,072 | 1,075 | 0.84 | `nstlist` 20, 8 ranks |
| Water, 24,000 atoms | 24 | 835 | 771 | 695 | 702 | 0.83 | `nstlist` 20, 24 ranks with 8 for PME |
| Cold water, 3,000 atoms | 4 | 286 | 264 | 283 | 285 | 0.99 | `nstlist` 20, 4 ranks |
| Cold water, 3,000 atoms | 8 | 172 | 164 | 153 | 150 | 0.87 | `nstlist` 20, 8 ranks with 2 for PME |
| Cold water, 3,000 atoms | 24 | 128 | 123 | 104 | 106 | 0.81 | `nstlist` 20, 24 ranks with 6 for PME |
| Salt water, 5,054 sites | 4 | 467 | 425 | 517 | 535 | 1.11 | `nstlist` 20, 4 ranks without PME ranks |
| Salt water, 5,054 sites | 8 | 266 | 245 | 303 | 314 | 1.14 | `nstlist` 20, 8 ranks |
| Salt water, 5,054 sites | 24 | 196 | 185 | 197 | 203 | 1.01 | `nstlist` 20, 24 ranks |
| Water slab, 3,000 atoms | 4 | 331 | 312 | 370 | 376 | 1.12 | `nstlist` 20, 4 ranks with 1 for PME |
| Water slab, 3,000 atoms | 8 | 192 | 176 | 275 | 280 | 1.43 | `nstlist` 20, 8 ranks without PME ranks |
| Water slab, 3,000 atoms | 24 | 150 | 142 | 165 | 168 | 1.10 | `nstlist` 40, 24 ranks with 6 for PME |
| Water slab, 24,000 atoms | 4 | 2,715 | 2,548 | 2,825 | 2,825 | 1.04 | `nstlist` 10, 4 ranks |
| Water slab, 24,000 atoms | 8 | 1,480 | 1,362 | 1,753 | 1,743 | 1.18 | `nstlist` 20, 4 ranks |
| Water slab, 24,000 atoms | 24 | 1,001 | 939 | 976 | 991 | 0.97 | `nstlist` 20, 24 ranks without PME ranks |

- **8 cores**: Rattle is faster for the small slab (`1.43x`), the large slab (`1.18x`), and salt water (`1.14x`). GROMACS is faster for 4,000 LJ atoms (`1.17x`), 32,000 LJ atoms (`1.20x`), and water with 3,000 atoms (`1.16x`). It is also faster for water with 24,000 atoms (`1.19x`), cold water (`1.15x`), and 4,000 hot LJ atoms (`1.14x`). It is also faster for 32,000 hot LJ atoms (`1.19x`).
- **24 cores**: Rattle is faster for the small slab (`1.10x`). GROMACS is faster for 4,000 LJ atoms (`1.41x`), 32,000 LJ atoms (`1.28x`), and water with 3,000 atoms (`1.23x`). It is also faster for water with 24,000 atoms (`1.20x`), cold water (`1.24x`), and 4,000 hot LJ atoms (`1.34x`). It is also faster for 32,000 hot LJ atoms (`1.31x`). The two have almost the same speed for the large slab and salt water.
- **4 cores**: Rattle is faster for the small slab (`1.12x`), the large slab (`1.04x`), and salt water (`1.11x`). GROMACS is faster for 4,000 hot LJ atoms (`1.04x`) and 32,000 hot LJ atoms (`1.05x`). The two have almost the same speed for cold water.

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
