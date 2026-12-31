# Rattle and GROMACS 2026.3

> **Correction**: In these tests, GROMACS did not use its fastest options. On the GPU, it had only one CPU thread, and its search for pairs used 20 to 38 % of the time for the large systems. For LJ on the GPU, its pair lists were too large. On the CPU, it used the `md-vv` integrator, and `md` is faster. Thus GROMACS can be faster than the values on this page. We will replace these values with new tests.

Time for each MD step on a Core Ultra 9 285 (8 P-cores and 16 E-cores) and an RTX 5070. The start states, the cutoffs, the time steps and the PME grids are the same for the two programs. The tests ran as SLURM jobs with the full computer, and no other program used the GPU or the CPUs.

| | Setup |
|---|---|
| Rattle, GPU | `md_gpu`, `f32`, one host thread |
| Rattle, CPU | `md_sim --engine cluster-f32 --threads N` |
| GROMACS, GPU | CUDA build, `md` (leap-frog), `-nb gpu -pme gpu -update gpu`, `nstlist` 100, default buffer (0.005 kJ/mol/ps), one host thread, with or without `GMX_CUDA_GRAPH=1`. For salt water, the update is on the CPU, because GROMACS cannot move virtual sites on the GPU. |
| GROMACS, CPU | mixed precision, AVX2, `md-vv`. The best of these options: N, N/2 or 1 ranks, with and without ranks for PME only, and a fixed or the default buffer |

- **Rattle** is the default. Its pair lists contain all pairs in the cutoff.
- **Rattle, `--list-move`** makes a new list less frequently (value 1.5 for LJ and 3 for water). A small number of pairs near the cutoff is then possibly not in the list for some steps. The default buffer of GROMACS accepts such an error too. The [deep dive](../deep_dive/README.md) gives the effect on the energy.
- The values are microseconds for each step, the shortest time of 3 runs. The fastest time is bold. If the last column is larger than 1, Rattle with its default lists is faster.

## GPU: RTX 5070 (µs for each step)

| System | Rattle | Rattle, `--list-move` | GROMACS | GROMACS / Rattle |
|---|---:|---:|---:|---:|
| LJ, 4,000 atoms | 22.4 | **20.8** | 25.1 | 1.12 |
| LJ, 32,000 atoms | 57.0 | **48.5** | 88.7 | 1.56 |
| LJ, 108,000 atoms | 158 | **133** | 256 | 1.62 |
| Hot LJ, 4,000 atoms | 28.9 | **24.5** | 32.4 | 1.12 |
| Hot LJ, 32,000 atoms | 80.6 | **65.2** | 153 | 1.90 |
| Water, 3,000 atoms | 33.1 | **32.1** | 40.9 | 1.24 |
| Water, 24,000 atoms | 136 | **124** | 144 | 1.06 |
| Water, 81,000 atoms | 389 | **363** | 453 | 1.17 |
| Cold water, 3,000 atoms | 33.0 | **32.0** | 40.2 | 1.22 |
| Salt water, 5,054 sites | 48.4 | **47.5** | 116 | 2.40 |
| Water slab, 3,000 atoms | 34.0 | **32.7** | 42.5 | 1.25 |
| Water slab, 24,000 atoms | 154 | **145** | 160 | 1.04 |

## CPU: Core Ultra 9 285 (µs for each step)

| System | Threads | Rattle | Rattle, `--list-move` | GROMACS | GROMACS / Rattle |
|---|---|---:|---:|---:|---:|
| LJ, 4,000 atoms | 8 | 55.1 | **49.4** | 51.9 | 0.94 |
| LJ, 4,000 atoms | 24 | 47.5 | 43.9 | **42.0** | 0.88 |
| LJ, 32,000 atoms | 8 | 357 | 308 | **302** | 0.85 |
| LJ, 32,000 atoms | 24 | 260 | 232 | **216** | 0.83 |
| Hot LJ, 4,000 atoms | 4 | 109 | 92.1 | **84.2** | 0.77 |
| Hot LJ, 4,000 atoms | 8 | 68.8 | 59.2 | **51.2** | 0.74 |
| Hot LJ, 4,000 atoms | 24 | 55.8 | 50.0 | **41.9** | 0.75 |
| Hot LJ, 32,000 atoms | 4 | 756 | 644 | **575** | 0.76 |
| Hot LJ, 32,000 atoms | 8 | 434 | 374 | **298** | 0.69 |
| Hot LJ, 32,000 atoms | 24 | 312 | 279 | **211** | 0.67 |
| Water, 3,000 atoms | 8 | 214 | 181 | **168** | 0.79 |
| Water, 3,000 atoms | 24 | 158 | 150 | **115** | 0.73 |
| Water, 24,000 atoms | 8 | 1,473 | 1,259 | **1,100** | 0.75 |
| Water, 24,000 atoms | 24 | 1,025 | 895 | **707** | 0.69 |
| Cold water, 3,000 atoms | 4 | 351 | 316 | **295** | 0.84 |
| Cold water, 3,000 atoms | 8 | 202 | 182 | **160** | 0.79 |
| Cold water, 3,000 atoms | 24 | 154 | 143 | **115** | 0.75 |
| Salt water, 5,054 sites | 4 | 581 | **494** | 547 | 0.94 |
| Salt water, 5,054 sites | 8 | 333 | **280** | 319 | 0.96 |
| Salt water, 5,054 sites | 24 | 239 | 211 | **208** | 0.87 |
| Water slab, 3,000 atoms | 4 | 377 | **340** | 400 | 1.06 |
| Water slab, 3,000 atoms | 8 | 222 | **200** | 286 | 1.29 |
| Water slab, 3,000 atoms | 24 | 182 | **171** | 178 | 0.98 |
| Water slab, 24,000 atoms | 4 | 3,119 | **2,794** | 2,815 | 0.90 |
| Water slab, 24,000 atoms | 8 | 1,697 | **1,487** | 1,753 | 1.03 |
| Water slab, 24,000 atoms | 24 | 1,433 | 1,365 | **1,016** | 0.71 |

Water is SPC/E with a cutoff of 0.9 nm. The slabs are in boxes of 1 × 1 × 3 with vapor on the two sides. Cold water has a temperature of 238 K. Hot LJ has $`T^{\ast} = 4`$ and $`\rho^{\ast} = 0.85`$, and the salt water has 2 mol/kg NaCl in TIP4P/2005 (Madrid-2019).

## Results

- **GPU**: Rattle is faster than GROMACS with one CPU thread for all 12 systems, by 1.04 to 2.4 times. The difference is largest for salt water, because GROMACS moves the atoms on the CPU there, and for large LJ systems. It is smallest for water with 24 000 atoms.
- **CPU**: GROMACS is faster for LJ and for liquid water: by 1.06 to 1.45 times on 8 and 24 cores. For hot LJ, it is 1.3 to 1.5 times faster, and for cold water 1.2 to 1.3 times. The two have similar speeds for salt water on 4 and 8 cores.
- **CPU, slabs**: Rattle is faster on 8 cores (1.29 and 1.03 times). On 24 cores, GROMACS is 1.4 times faster for the large slab.
- **`--list-move`** makes Rattle 2 to 19 % faster on the GPU, and 5 to 16 % faster on the CPU.

## Two settings with a large effect

- **`GMX_CUDA_GRAPH=1`**: without this variable, GROMACS needs 59 to 63 µs for water with 3000 atoms, and not 41 µs. For large systems, the effect is small: 151 and 144 µs for 24 000 atoms, and 453 and 458 µs for 81 000 atoms. The table contains the shorter time. We measured cold water, hot LJ and salt water only with this variable.
- **Ranks**: with one rank and 24 threads, GROMACS needs 4.6 times as much time for water with 3000 atoms as with 24 ranks. Tables with `-ntmpi 1` show GROMACS too slow.

## Files

- [`compare.py`](compare.py): the tests, and the tables on this page (`python3 compare.py table results/285_5070.txt`).
- [`results/285_5070.txt`](results/285_5070.txt): all values, also the best ranks and the times with one rank.
