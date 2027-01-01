# Where the time goes: rattle against GROMACS

Rattle is not the fastest engine for each system. This folder measures the parts of a step in rattle and in GROMACS 2026.3, and gives the reasons. The systems are SPC/E water with 3000 and 24 000 atoms, as a liquid and as a slab between vapor (box of 1 × 1 × 3), on a Core Ultra 9 285 and an RTX 5070.

> **GROMACS uses one rank with many threads in this document (`-ntmpi 1`).** With one rank for each core, it is much faster on 4 cores or more: see [the comparison](../master/README.md#gromacs-with-more-than-one-rank). For SPC/E with 24 000 atoms on 8 cores, the time is 1104 µs, against 1384 µs with one rank and 1741 µs for rattle. Thus item 2 below is more important than the tables of Section 1 show.

## Summary

1. **The pair forces.** GROMACS calculates fewer pairs than rattle with its default lists, because it accepts a small error from pairs that are not in the list. Before the changes in [The pair kernel](#the-pair-kernel), rattle also needed more time for each pair. The core time of its pair forces was 1.4 to 1.5 times that of GROMACS.
2. **Work on one thread.** In the initial breakdown of Section 1, with 8 threads and 24 000 atoms, rattle uses 29 % of the step for the pair list, the sort and the constraints, and a part of this work uses only one thread. Later subsections of Section 1 move most of this work to all threads.
3. **GPU.** In the initial breakdown of Section 2, GROMACS `md` is 1.2 to 1.5 times faster for rigid water, and OpenMM is faster for 24 000 atoms (1.1 and 1.3 times) but slower for 3000 atoms. After the GPU changes in Section 2, see [`../gromacs`](../gromacs/README.md). The pair forces and the FFT are the largest parts of the step of rattle. The timers of GROMACS stop with an error on this GPU, thus a comparison of the parts is not available.

## 1. Parts of the step on the CPU

Time in µs for each step of the liquid. "Equal buffer" is GROMACS with a list radius of 1.05 nm, and "default" is its own buffer (0.901 nm for a cut-off of 0.9 nm). The timers of rattle are on one thread. These values use `--comm-every 0`.

| Part | 3000 atoms, 4 threads: rattle | GROMACS, equal buffer | GROMACS, default | 24 000 atoms, 8 threads: rattle | GROMACS, equal buffer | GROMACS, default |
|---|---:|---:|---:|---:|---:|---:|
| Pair forces | 248 | 262 | 187 | 954 | 888 | 632 |
| PME | 72 | 150 | 125 | 245 | 448 | 448 |
| Pair list and sort | 48 | 78 | 60 | 334 | 264 | 224 |
| Update and constraints | 31 | 35 | 28 | 171 | 72 | 72 |
| Other parts and waits | 4 | 9 | 25 | 21 | 35 | 35 |
| **Total** | 404 | 534 | 425 | 1726 | 1707 | 1411 |

- **Pairs**: for 24 000 atoms, GROMACS calculates 12.0 million pairs in each step with the equal buffer and 8.4 million with its default buffer.
- **PME**: rattle is faster in PME for all systems with 4 and 8 threads, by 1.4 to 2.3 times. This is for GROMACS with one rank.
- **Pair list and update**: rattle needs more time for these parts with 24 000 atoms. One part of this work uses only one thread: the kick (50 µs), the displacements and the sort (180 µs), the copy of the positions (54 µs) and the sum of the forces (13 µs).

### Each thread has a part of the box

After these measurements, the parallel step of `cluster-f32` changed. Each thread now has a block of the clusters, which is a part of the box. The thread changes the velocities and positions of its atoms, does SETTLE for its molecules, and adds the forces on its atoms. For the pair forces and PME, a thread first does its part of the box, then it helps the other threads.

Shortest time of three runs in µs for each step, before → after, with `--comm-every 0`:

| System | 4 threads | 8 threads | 16 threads | 24 threads |
|---|---:|---:|---:|---:|
| SPC/E water, 24 000 atoms | 3012 → 2814 | 1770 → 1555 | 1502 → 1332 | 1411 → 1198 |
| SPC/E water, 3000 atoms | 402 → 376 | 264 → 240 | 241 → 284 | 266 → 247 |
| LJ, 32 000 atoms | 631 → 562 | 435 → 367 | 394 → 343 | 369 → 349 |
| LJ, 4000 atoms | 90.3 → 93.3 | 64.7 → 60.6 | 69.4 → 65.3 | 77.4 → 77.5 |

- The large systems are faster with all numbers of threads. For the small systems with 16 or 24 threads, the differences are not larger than the noise. For 3000 water atoms with 16 threads, eight more runs gave 241 µs before and 242 µs after.
- With `--deterministic yes` and `f32`, the change of the owner of the atoms gives the same bits as before. With mixed precision, the positions are different by less than 1e-9 after 400 steps, because the molecules go to the SIMD code in other groups.
- After this change, one thread continued to do the sort of the atoms (76 µs with 8 threads, 88 µs with 24), the copy of the positions (20 and 17 µs) and the connection of the lists (24 and 29 µs). This is 134 of 1200 µs with 24 threads and 24 000 atoms. Before, it was approximately 460 of 1360 µs.
- GROMACS with one rank for each core and its default buffer continues to be faster for this liquid (see [`../master/README.md`](../master/README.md)).
- `cluster-f64` got this change later (see below).

### All threads sort the atoms

Then the sort of the atoms changed. Each thread finds the columns of its atoms, and makes the new clusters of some columns. One thread connects the results. The clusters are the same as before, and all 31 comparisons with `--deterministic yes` give the same bits, also with mixed precision.

Shortest time of three runs in µs for each step, before → after:

| System | 4 threads | 8 threads | 24 threads |
|---|---:|---:|---:|
| SPC/E water, 24 000 atoms | 2820 → 2776 | 1546 → 1499 | 1217 → 1148 |
| SPC/E water, 3000 atoms | 376 → 375 | 245 → 236 | 254 → 258 |
| LJ, 32 000 atoms | 564 → 538 | 367 → 335 | 351 → 316 |
| LJ, 4000 atoms | 84.7 → 81.1 | 60.2 → 59.7 | 77.3 → 81.9 |

With 24 threads and 24 000 water atoms, the sort uses 24 µs for each step, and before it used 88 µs. For the small systems with 24 threads, the runs do not show a gain: 3000 water atoms are 2 % slower and 4000 LJ atoms are 6 % slower.

### The sum of the forces

Each thread of `cluster-f32` has a force array for all atoms, but it has forces only for the atoms near its part of the box. Now each thread records the blocks of 64 slots that it uses. It clears only these blocks, and the sum of the forces reads only these blocks. The bonds, the angles and the PME exclusions are now also divided by the part of the box.

| System | 8 threads | 24 threads |
|---|---:|---:|
| SPC/E water, 24 000 atoms | 1481 → 1502 | 1140 → 1143 |
| SPC/E water, 3000 atoms | 230 → 232 | 254 → 237 |
| LJ, 32 000 atoms | 331 → 327 | 312 → 271 |
| LJ, 4000 atoms | 57.1 → 57.1 | 80.2 → 70.1 |

LJ has the same bits as before. Water has a different sequence of the sum, thus its last bits are different.

**Tests without a gain.** Three changes of the pair kernel for water did not decrease the time by more than the noise (3 %): one division for each row in place of two, a simpler test of the cutoff, and a loop with one row at a time. Smaller or larger pair-list buffers give 3 % or less.

### What limits the step now

With 8 threads and 24 000 water atoms, the pair forces are 65 % of the step, the FFT 10 %, the outer list 7 %, SETTLE 7 %, and the PME spread and gather 6 %. The waits for other threads are less than 1 % (6 % with 24 threads). We tested two changes of the pair kernel that need no other accuracy:

- **No bounds checks.** A kernel with `unsafe` access to the arrays was not faster. For water it was 6 % slower. The safe code thus has no cost here.
- **A polynomial for the Ewald force**, as on the GPU, gave no gain. The CPU has a fast approximate division.

### Threads without locks, and one CPU for each thread

Small systems were slower with 24 threads than with 8. SETTLE for 3000 atoms had a time of 63 µs with 24 threads, and 13 µs with 8. The cause was not the calculation. In each part of the step, each thread locked the data of all threads, thus there were many hundred operations on the same locks. But a lock is not necessary, because barriers already separate the parts.

- **`md/src/shared.rt`** has the locks. It does not wait for a lock: the simulation stops if two threads use one value at the same time. The unit tests and the Rattle compiler use this version.
- **`md/shim/shared.rs`** has no locks, and contains `unsafe` code. The builds with `rustc` use this version. `scripts/ci_threads.py` examines each memory access of the unit tests with ThreadSanitizer. It finds no error, and 54 errors if we remove one barrier.

The results have the same bits as before with `--deterministic yes`. The test also showed that one barrier for each step was necessary only for water with four sites.

Then some runs were still 1.5 to 2 times slower than others, because the system sometimes put two threads on one CPU. Now each thread stays on one CPU if there is a thread for each CPU and no other program operates at the start. `--pin on` and `--pin off` change this.

**On a computer with other programs, a thread must not stay on one CPU.** With six other busy threads on 16 logical CPUs, 8 threads that stayed on their CPUs needed 2700 to 3500 µs for a step of 864 LJ atoms. Without this, they needed 12 to 49 µs. With 16 threads, a step needed approximately 12 000 µs in the two conditions. The default number of threads thus now leaves out the CPUs that other programs use.

Median in µs for each step:

| System | 8 threads | 16 threads | 24 threads |
|---|---:|---:|---:|
| SPC/E water, 3000 atoms | 237 → 225 | 291 → 183 | 394 → 182 |
| LJ, 4000 atoms | 58.5 → 54 | 61 → 49.5 | 78 → 51.5 |
| SPC/E water, 24 000 atoms | 1670 → 1671 | 1459 → 1412 | 1495 → 1335 |
| LJ, 32 000 atoms | 344 → 344 | 312 → 303 | 318 → 295 |

These runs write four rows of the log, thus they include four calculations of the energy.

### Fewer pairs: `--list-move`

GROMACS calculates 30 % fewer pairs with its default buffer, because it permits a small number of missing pairs. The lists of rattle are exact: they become new before any two atoms can enter the cutoff without being in the list. The few fastest atoms control this. The option `--list-move F` of `md_sim` and `md_gpu` permits movements that are `F` times larger. The default is 1, which is exact.

| System | Engine | `F` = 1 (µs) | `F` | (µs) | Change |
|---|---|---:|---:|---:|---:|
| SPC/E, 24 000 atoms | `cluster-f32`, 8 threads | 1533 | 3 | 1273 | −17 % |
| SPC/E, 24 000 atoms | `cluster-f32`, 24 threads | 1209 | 3 | 1020 | −16 % |
| SPC/E, 24 000 atoms | `md_gpu`, RTX 5070 | 138.0 | 3 | 126.6 | −8 % |
| LJ, 32 000 atoms | `cluster-f32`, 8 threads | 334 | 1.5 | 300 | −10 % |
| LJ, 32 000 atoms | `md_gpu`, RTX 5070 | 52.6 | 1.5 | 47.1 | −10 % |
| LJ, 108 000 atoms | `md_gpu`, RTX 5070 | 143.3 | 1.5 | 122.8 | −14 % |

The values for water with `F` = 3 also have an inner skin of 0.06 nm on the CPU, and a check of the list after 3 steps on the GPU (`--nstlist 3`).

**The accuracy.** The drift of the total energy shows the effect of missing pairs:

| `F` | SPC/E, 3000 atoms (drift in 1 ns / kinetic energy) | LJ/spline, $T = 0.56$ (drift in 1000 time units / kinetic energy) |
|---:|---:|---:|
| 1 | (1.3 ± 0.8) × 10<sup>−4</sup> | 0.1 × 10<sup>−4</sup> |
| 1.5 | (−0.1 ± 0.7) × 10<sup>−4</sup> | −1.4 × 10<sup>−4</sup> |
| 2 | (1.8 ± 0.7) × 10<sup>−4</sup> | −160 × 10<sup>−4</sup> |
| 2.5 | (−1.6 ± 0.8) × 10<sup>−4</sup> | −2400 × 10<sup>−4</sup> |
| 3 | (−1.4 ± 0.7) × 10<sup>−4</sup> | not measured |

For water, we see no effect up to 3, because the light hydrogen atoms make the exact limit very strict. For LJ, 1.5 is the largest value that we recommend, and 2 is too large. Other systems and temperatures need a new test. All results in the papers use exact lists.

The engine `cluster-f32` now uses an inner skin of 0.06 nm for rigid water, and not 0.10 nm. The lists are exact, and 24 000 atoms are 3 to 5 % faster.

### The same for `cluster-f64`

`cluster-f64` now also divides the box between the threads. All 20 comparisons with `--deterministic yes` give the same bits, for LJ, LJ/spline, rigid and flexible water, and salt water, with 1 to 3 threads.

Shortest time of three runs in µs for each step, before → after, with `--comm-every 0`:

| System | 8 threads | 16 threads | 24 threads |
|---|---:|---:|---:|
| SPC/E water, 24 000 atoms | 3761 → 3191 | 3310 → 2693 | 3891 → 2494 |
| SPC/E water, 3000 atoms | 539 → 469 | 603 → 453 | 610 → 396 |
| LJ, 32 000 atoms | 848 → 652 | 975 → 587 | 1545 → 587 |
| LJ, 4000 atoms | 117 → 111 | 166 → 97 | 236 → 111 |

Before, the step became slower with more than 8 to 16 threads.

After this measurement, `cluster-f64` also got the sort with all threads. The 20 comparisons again give the same bits. The effect is small, because the sort is a small part of the step:

| System | 8 threads | 24 threads |
|---|---:|---:|
| SPC/E water, 24 000 atoms | 3146 → 3128 | 2431 → 2393 |
| SPC/E water, 3000 atoms | 487 → 429 | 402 → 404 |
| LJ, 32 000 atoms | 651 → 630 | 579 → 541 |
| LJ, 4000 atoms | 99 → 93 | 113 → 112 |

### The pair kernel

The pair forces are more than half of the step. The table gives their core time (time × number of CPUs, in ms for each step) for SPC/E with 24 000 atoms, before the changes of this section. For GROMACS, it is the part "Force" with one rank for each CPU.

| CPUs | rattle | GROMACS | rattle / GROMACS |
|---|---:|---:|---:|
| 4 fast | 7.6 | 5.0 | 1.5 |
| 8 fast | 7.7 | 5.0 | 1.5 |
| 4 slow, one L2 cache | 12.6 | 8.5 | 1.5 |
| 4 slow, different L2 caches | 12.6 | 8.4 | 1.5 |
| 16 slow | 13.0 | 9.0 | 1.4 |
| all 24 | 12.6 | 9.3 | 1.4 |

- **The caches are not the cause**: the time is the same with one or more L2 caches, and it does not increase with the number of CPUs of one type. The slow CPUs need 1.7 times as much time in both programs.
- **The number of pairs is not the cause**: GROMACS calculates 293 000 pairs of clusters (4 × 8 atoms) for each step. The list of rattle with `--list-move 3` has at most 300 000. Thus rattle needed more time for each pair.
- **Two causes**: a step that makes a new inner list needed approximately 2.4 times the time of a usual step (Core i5-12600K). And the kernel used 330 instructions for each pair of clusters. We estimate that the calculation needs only 190.

Three changes:

1. A step with a new inner list first makes the list, in a loop without an `if` for each cluster. Then it uses the usual force kernel. The bits of the results are the same as before.
2. The Ewald force is the polynomial of [Section 2](#a-polynomial-for-the-ewald-force), with the same maximum error (2.5e-7). One long sum (Horner) is slower on some slow CPUs, because each multiplication must wait for the one before it. Two sums, for the even and the odd powers, decrease this wait. The kernel also has no test for clusters without a pair in the cutoff, because it was wrong too frequently.
3. One thread uses the same kernels as more threads. Before, it had a copy of them (350 lines).

For the kernel alone, the time for a pair of clusters decreases from 20.4 to 15.5 ns on a fast CPU, and from 38.6 to 32.4 ns on a slow CPU. Time for each step in µs, before → after:

| System | 1 fast CPU | 1 slow CPU | 8 threads | 24 threads |
|---|---:|---:|---:|---:|
| SPC/E, 24 000 atoms | 9863 → 9172 (−7 %) | 17022 → 16730 (−2 %) | 1437 → 1364 (−5 %) | 974 → 920 (−6 %) |
| SPC/E, 3000 atoms | 1118 → 1012 (−10 %) | 1980 → 1948 (−2 %) | 206 → 200 (−3 %) | 150 → 145 (−3 %) |
| Slab, SPC/E, 24 000 atoms | 10555 → 9936 (−6 %) | 17545 → 17232 (−2 %) | 1667 → 1586 (−5 %) | 1392 → 1357 (−3 %) |
| LJ, 32 000 atoms | 1773 → 1542 (−13 %) | 3243 → 3349 (+3 %) | 331 → 309 (−7 %) | 249 → 240 (−4 %) |
| LJ, 4000 atoms | 213 → 184 (−14 %) | 406 → 410 (+1 %) | 51.8 → 47.1 (−9 %) | 45.5 → 44.3 (−3 %) |
| Salt water, 5054 sites | 1771 → 1584 (−11 %) | 3120 → 3012 (−3 %) | 325 → 300 (−8 %) | 229 → 218 (−5 %) |

For LJ, the bits are the same as before. On one slow CPU, LJ is 1 to 3 % slower: the new list needs a second calculation of the distances, and the polynomial has no effect there. Data: [`results/285_kernel.txt`](results/285_kernel.txt).

### PME on some of the threads

With 24 threads, the PME part (charge spread, FFT and gather) needed as much time as with the 8 fast CPUs: approximately 200 µs for SPC/E with 24 000 atoms. The slow CPUs had no effect there. Now a group of threads does the PME part first, while the other threads calculate the pairs. Then the group helps with the pairs. GROMACS uses the same idea with its PME ranks.

Change of the time for each step with groups of different sizes:

| System | 2 | 3 | 4 | 6 | 8 | 12 | 16 | 24 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SPC/E, 24 000 atoms, 8 threads | −3 % | −2 % | −1 % | 0 % | 0 % | – | – | – |
| SPC/E, 24 000 atoms, 16 threads | – | – | −3 % | −3 % | −2 % | +2 % | +2 % | – |
| SPC/E, 24 000 atoms, 24 threads | – | −1 % | −7 % | −8 % | −8 % | −6 % | −5 % | +2 % |
| Slab, SPC/E, 24 000 atoms, 8 threads | +25 % | 0 % | −3 % | −1 % | +1 % | – | – | – |
| Slab, SPC/E, 24 000 atoms, 16 threads | – | – | −10 % | −14 % | −13 % | −4 % | 0 % | – |
| Slab, SPC/E, 24 000 atoms, 24 threads | – | +14 % | −10 % | −27 % | −29 % | −23 % | −19 % | +1 % |

- **The best size depends on the system.** A quarter of the threads is best for the liquid. The slab has three times as many grid points, and it needs a third to a half of the threads.
- **A group that is too small is worse than no group**, because all other threads wait for it at the end.
- Thus `md_sim` calculates the size from the work: 26 ns for each atom, 3.9 ns for each grid point and 25 ns for each pair of clusters, plus 10 %. In ten tests, the result was not more than 2.7 percentage points slower than the best size. `--pme-threads K` sets a different size.

Time for each step in µs, before → after:

| System | Engine | 8 threads | 16 threads | 24 threads |
|---|---|---:|---:|---:|
| SPC/E, 24 000 atoms | `cluster-f32` | 1343 → 1310 (−2 %) | 1028 → 990 (−4 %) | 916 → 855 (−7 %) |
| SPC/E, 24 000 atoms | `cluster-f64` | 3150 → 3066 (−3 %) | 2463 → 2378 (−3 %) | 2204 → 2020 (−8 %) |
| SPC/E, 3000 atoms | `cluster-f32` | 190 → 182 (−4 %) | 156 → 148 (−5 %) | 145 → 136 (−6 %) |
| SPC/E, 3000 atoms | `cluster-f64` | 410 → 389 (−5 %) | 328 → 309 (−6 %) | 309 → 278 (−10 %) |
| Slab, SPC/E, 24 000 atoms | `cluster-f32` | 1562 → 1502 (−4 %) | 1299 → 1184 (−9 %) | 1339 → 1021 (−24 %) |
| Slab, SPC/E, 24 000 atoms | `cluster-f64` | 3997 → 3703 (−7 %) | 3472 → 3025 (−13 %) | 3798 → 2627 (−31 %) |
| Slab, SPC/E, 3000 atoms | `cluster-f32` | 210 → 194 (−8 %) | 176 → 164 (−7 %) | 178 → 152 (−15 %) |
| Slab, SPC/E, 3000 atoms | `cluster-f64` | 428 → 401 (−6 %) | 355 → 338 (−5 %) | 350 → 304 (−13 %) |
| Salt water, 5054 sites | `cluster-f32` | 293 → 272 (−7 %) | 237 → 220 (−7 %) | 218 → 202 (−7 %) |
| Salt water, 5054 sites | `cluster-f64` | 588 → 549 (−7 %) | 452 → 430 (−5 %) | 421 → 383 (−9 %) |

LJ has no PME part, and its time changes by 2 % or less.

**The margin of the outer list.** After these changes, a larger outer list is faster: 0.5 nm (before: 0.35) for water and 1.7 (before: 1.15) for LJ. This decreases the time by 2 to 5 % for the large systems and for hot LJ, and by 0 to 3 % for the small systems. The lists contain all pairs as before. Data: [`results/285_pme_threads.txt`](results/285_pme_threads.txt).

### Each thread keeps its part of the inner list

For LJ with 32 000 atoms, the pair forces become faster with more threads, but other parts do not. Time in µs for each step on thread 0:

| Part | 8 threads | 24 threads |
|---|---:|---:|
| Pair forces | 185 | 109 |
| Work on one thread: the copy of the positions, the inner list, and the new clusters | 45 | 43 |
| Force arrays to zero | 11 | 23 |
| Wait at the end of the step | 5 | 24 |

One thread copied the inner lists of all threads into one list, each time the list was new (each third to fifth step). Now each thread keeps its part, and the other threads read it. Each thread also keeps the positions at the time of the list. The engine puts the parts together only at the end of the parallel steps. Time for each step in µs, before → after:

| System | Engine | 4 threads | 8 threads | 16 threads | 24 threads |
|---|---|---:|---:|---:|---:|
| LJ, 4000 atoms | `cluster-f32` | 66.5 → 65.3 (−2 %) | 46.1 → 44.2 (−4 %) | 43.7 → 42.4 (−3 %) | 46.4 → 44.1 (−5 %) |
| LJ, 32 000 atoms | `cluster-f32` | 481 → 470 (−2 %) | 292 → 281 (−4 %) | 255 → 240 (−6 %) | 236 → 226 (−4 %) |
| Hot LJ, 4000 atoms | `cluster-f32` | 81.7 → 80.7 (−1 %) | 55.0 → 52.2 (−5 %) | 51.0 → 47.9 (−6 %) | 52.7 → 50.1 (−5 %) |
| SPC/E, 3000 atoms | `cluster-f32` | 292 → 291 (0 %) | 172 → 167 (−3 %) | 146 → 142 (−2 %) | 132 → 128 (−3 %) |
| SPC/E, 24 000 atoms | `cluster-f32` | 2421 → 2412 (0 %) | 1281 → 1246 (−3 %) | 971 → 944 (−3 %) | 821 → 809 (−2 %) |
| Slab, SPC/E, 24 000 atoms | `cluster-f32` | 2736 → 2695 (−2 %) | 1477 → 1428 (−3 %) | 1151 → 1099 (−5 %) | 991 → 957 (−4 %) |
| Salt water, 5054 sites | `cluster-f32` | 461 → 456 (−1 %) | 267 → 258 (−3 %) | 213 → 211 (−1 %) | 200 → 194 (−3 %) |
| LJ, 32 000 atoms | `cluster-f64` | 1038 → 1008 (−3 %) | 627 → 600 (−4 %) | 523 → 505 (−3 %) | 498 → 480 (−4 %) |
| SPC/E, 3000 atoms | `cluster-f64` | 680 → 673 (−1 %) | 373 → 371 (−1 %) | 296 → 293 (−1 %) | 269 → 265 (−2 %) |
| SPC/E, 24 000 atoms | `cluster-f64` | 5507 → 5448 (−1 %) | 2964 → 2909 (−2 %) | 2299 → 2262 (−2 %) | 1977 → 1947 (−2 %) |

`cluster-f64` gives the same results as before in all printed digits. The copy of the positions (20 µs for 32 000 atoms) is the largest remaining part on one thread. Data: [`results/285_lists.txt`](results/285_lists.txt).

### The sum of the forces in `cluster-f64`

In `cluster-f64`, each thread added the full force arrays of all threads, also the parts that are zero. And it got its bonds, angles and exclusions from the sequence of the molecules, thus from all parts of the box. Now the two are as in `cluster-f32`: a thread records the blocks of clusters with its forces, and it gets the bonds that start in its clusters. Time for each step in µs, before → after:

| System | 4 threads | 8 threads | 16 threads | 24 threads |
|---|---:|---:|---:|---:|
| LJ, 4000 atoms | 127 → 127 (−1 %) | 82.3 → 81.4 (−1 %) | 73.9 → 69.2 (−6 %) | 76.8 → 69.7 (−9 %) |
| LJ, 32 000 atoms | 998 → 993 (0 %) | 601 → 568 (−6 %) | 513 → 472 (−8 %) | 483 → 406 (−16 %) |
| SPC/E, 3000 atoms | 673 → 677 (+1 %) | 367 → 369 (+1 %) | 302 → 302 (0 %) | 269 → 269 (0 %) |
| SPC/E, 24 000 atoms | 5437 → 5487 (+1 %) | 2930 → 2942 (0 %) | 2261 → 2243 (−1 %) | 1948 → 1930 (−1 %) |
| Slab, SPC/E, 24 000 atoms | 6344 → 6404 (+1 %) | 3535 → 3542 (0 %) | 2964 → 2946 (−1 %) | 2574 → 2491 (−3 %) |
| Salt water, 5054 sites | 952 → 961 (+1 %) | 522 → 526 (+1 %) | 418 → 419 (0 %) | 372 → 372 (0 %) |

The results are the same as before in all printed digits. For water, the effect is small. The probable cause: the threads with the PME part have forces for all atoms.

### The Ewald force in `cluster-f64`

For 4 pairs of charges, the kernel had two divisions and one square root: two of them for $1/r$, and one for the rational function of the Ewald force (`P8/Q8`). A CPU has only one unit for these operations. We tested five kernels with fewer of them. Time for each step on the Core Ultra 9 285, relative to the kernel before:

| Kernel | SPC/E 24 000, 1 fast CPU | 1 slow CPU | 8 threads | 24 threads |
|---|---:|---:|---:|---:|
| One division for $1/r$ and `P8/Q8` | +4 % | −2 % | +4 % | −1 % |
| $1/r$ from the `f32` estimate of the CPU and one correction | +6 % | −7 % | +4 % | 0 % |
| No divisions, all from estimates | +16 % | +4 % | +15 % | +7 % |
| A polynomial for the Ewald force | −3 % | −10 % | −2 % | −4 % |
| The polynomial, and $1/r$ from the estimate | +3 % | −10 % | +2 % | −3 % |

On the fast CPUs, the multiplications are the limit, and each correction of an estimate needs 6 to 9 of them. The polynomial has the same number of multiplications as `P8/Q8`, without the division. The engine now uses it, with the function of [`ewald.rt`](../../md/src/ewald.rt) in `f64` and 18 coefficients. The decision between the two functions is before the loop over the pairs. Time for each step in µs, before → after:

| System | 1 fast CPU | 1 slow CPU | 4 threads | 8 threads | 24 threads |
|---|---:|---:|---:|---:|---:|
| SPC/E, 24 000 atoms | 20792 → 19998 (−4 %) | 43111 → 39345 (−9 %) | 6039 → 5730 (−5 %) | 3084 → 2942 (−5 %) | 2173 → 2018 (−7 %) |
| SPC/E, 3000 atoms | 2308 → 2219 (−4 %) | 5184 → 4676 (−10 %) | 682 → 641 (−6 %) | 365 → 347 (−5 %) | 268 → 251 (−6 %) |
| Salt water, 5054 sites | 3262 → 3129 (−4 %) | 7250 → 6527 (−10 %) | 974 → 933 (−4 %) | 521 → 498 (−4 %) | 382 → 357 (−6 %) |

LJ does not change. The error of the force is also smaller: 6 × 10<sup>−12</sup> for $\alpha r_c = 3.12$ (in units of $q_iq_j\alpha^2$), and 1.4 × 10<sup>−10</sup> with `P8/Q8`. If $\alpha r_c$ is larger than approximately 3.3, the error can be larger than 5 × 10<sup>−11</sup>. Then the engine uses `P8/Q8` as before. Data: [`results/285_f64_ewald.txt`](results/285_f64_ewald.txt).

### The Ewald force in `cluster-f32`

On a fast CPU, the multiplications are the limit of the water kernel: 124 to 144 of them for each pair of clusters. Two changes decrease this number to 88 to 105:

1. **Eight short polynomials.** One polynomial for all distances has 13 coefficients. With eight polynomials, one for each part of the distances, 6 coefficients give the same maximum error (2.5 × 10<sup>−7</sup>). A table with 8 values is one SIMD register, and the CPU gets the correct value for each pair with one instruction (`vpermps`). If $\alpha r_c$ is larger than 3.15, the polynomials have 7 coefficients. This is sufficient up to $\alpha r_c = 4.1$. Before, the limit of the polynomial was 3.2, and the kernel then used `P5/Q5`.
2. **$1/r^3$ in one step.** The CPU gives an estimate $y$ of $1/r$. Before, the kernel first made $1/r$ precise, and then calculated $1/r^3$. Now it calculates $1/r^3 = 1.5\thinspace y^3\thinspace (5/3 - r^2y^2)$ directly.

The first change gives most of the gain. The time for a pair of clusters decreases from 16.4 to 14.4 ns on a fast CPU, and from 33.5 to 32.8 ns on a slow CPU. Time for each step in µs, before → after:

| System | 1 fast CPU | 1 slow CPU | 8 threads | 24 threads |
|---|---:|---:|---:|---:|
| SPC/E, 24 000 atoms | 8942 → 8263 (−8 %) | 18109 → 17735 (−2 %) | 1225 → 1144 (−7 %) | 811 → 783 (−3 %) |
| SPC/E, 3000 atoms | 944 → 850 (−10 %) | 1926 → 1900 (−1 %) | 170 → 151 (−11 %) | 121 → 117 (−3 %) |
| Slab, SPC/E, 24 000 atoms | 9826 → 9194 (−6 %) | 18699 → 18421 (−2 %) | 1377 → 1311 (−5 %) | 978 → 953 (−2 %) |
| Slab, SPC/E, 3000 atoms | 971 → 888 (−8 %) | 1897 → 1875 (−1 %) | 181 → 169 (−6 %) | 138 → 136 (−2 %) |

LJ does not use this kernel. The error of the force of two charges is smaller than before: for distances from 0.6 to 0.9 nm, the rms error decreases from 5.6 × 10<sup>−7</sup> to 1.3 × 10<sup>−7</sup> of $q_iq_j/r^2$. For shorter distances, it is the same (2 × 10<sup>−7</sup>). Data: [`results/285_f32_ewald.txt`](results/285_f32_ewald.txt).

### SETTLE

For 24 000 atoms and 8 threads, SETTLE needed 87 of the 1130 µs of each step: 58 for the positions and 29 for the velocities. Three changes decrease this time:

1. **Most steps do not do SETTLE of the velocities.** It removes the velocities along the bonds. After the next position change, SETTLE of the positions removes the same velocities. Thus it is necessary only if the thermostat or the output uses the velocities. In `cluster-f64`, the positions after 100 steps differ by only 2 × 10<sup>−12</sup> nm from those with SETTLE of the velocities in each step.
2. **The threads write the results directly.** Before, each thread put its results in lists, and the threads with the atoms read these lists. But an atom is in only one molecule. Thus no other thread uses its values in this part of the step, and the lists are not necessary.
3. **Eight molecules at the same time.** The equations have a long sequence of `sqrt` and `div` operations, and the CPU must wait for each of them. With 8 molecules and not 4, one thread needs 28 ns for each molecule and not 41 (Core i5-12600K).

The time of SETTLE decreases to 37 µs. The two engines now use one module for SETTLE ([`settle.rt`](../../md/src/settle.rt)). Before, there were four copies of the equations. Time for each step of `cluster-f32` in µs, before → after:

| System | 1 fast CPU | 1 slow CPU | 8 threads | 24 threads |
|---|---:|---:|---:|---:|
| SPC/E, 24 000 atoms | 8332 → 8190 (−2 %) | 17642 → 17700 (0 %) | 1131 → 1080 (−5 %) | 798 → 786 (−1 %) |
| SPC/E, 3000 atoms | 884 → 870 (−2 %) | 1862 → 1836 (−1 %) | 155 → 149 (−4 %) | 116 → 117 (+1 %) |
| Slab, SPC/E, 24 000 atoms | 9240 → 9108 (−1 %) | 18374 → 18269 (−1 %) | 1298 → 1248 (−4 %) | 960 → 930 (−3 %) |
| Slab, SPC/E, 3000 atoms | 896 → 876 (−2 %) | 1858 → 1827 (−2 %) | 163 → 160 (−2 %) | 135 → 136 (+1 %) |
| Salt water, 5054 sites | 1366 → 1367 (0 %) | 2928 → 2895 (−1 %) | 244 → 236 (−3 %) | 174 → 176 (+1 %) |

The same for `cluster-f64`:

| System | 1 fast CPU | 1 slow CPU | 8 threads | 24 threads |
|---|---:|---:|---:|---:|
| SPC/E, 24 000 atoms | 19456 → 19055 (−2 %) | 39320 → 38779 (−1 %) | 2777 → 2718 (−2 %) | 1942 → 1895 (−2 %) |
| SPC/E, 3000 atoms | 2192 → 2119 (−3 %) | 4621 → 4519 (−2 %) | 346 → 338 (−2 %) | 249 → 242 (−3 %) |
| Slab, SPC/E, 24 000 atoms | 22304 → 21902 (−2 %) | 42079 → 41418 (−2 %) | 3469 → 3338 (−4 %) | 2502 → 2454 (−2 %) |
| Salt water, 5054 sites | 3307 → 3262 (−1 %) | 6746 → 6670 (−1 %) | 542 → 529 (−3 %) | 368 → 362 (−2 %) |

Data: [`results/285_settle.txt`](results/285_settle.txt).

### The outer list

For LJ with 32 000 atoms and 8 threads, the outer list needed 24 of the 256 µs of each step. Two changes:

1. **SIMD for all tests.** To make the list, a thread compares the box around slots 0 to 3 of a cluster, and that around slots 4 to 7, with the boxes of the near clusters. Before, one SIMD test found the clusters that are near the full cluster, and two tests without SIMD examined each of them again. Now two SIMD tests compare the two boxes directly with 8 clusters. One function makes the list for one or more threads. Before, there were two copies.
2. **Each thread keeps its part of the list.** Before, thread 0 copied the parts of all threads into one list, two times for each new list, and the other threads waited. Now only the output uses the full list, as for [the inner list](#each-thread-keeps-its-part-of-the-inner-list).

The lists contain the same pairs in the same sequence, and with one thread the results have the same bits. Time for each step in µs, before → after:

| System | 1 fast CPU | 1 slow CPU | 8 threads | 24 threads |
|---|---:|---:|---:|---:|
| LJ, 32 000 atoms | 1435 → 1419 (−1 %) | 3052 → 3089 (+1 %) | 254 → 236 (−7 %) | 204 → 188 (−8 %) |
| LJ, 4000 atoms | 178 → 174 (−2 %) | 383 → 380 (−1 %) | 40.3 → 37.0 (−8 %) | 42.2 → 34.6 (−18 %) |
| SPC/E, 24 000 atoms | 8190 → 8220 (0 %) | 17700 → 17527 (−1 %) | 1080 → 1073 (−1 %) | 786 → 764 (−3 %) |
| SPC/E, 3000 atoms | 870 → 869 (0 %) | 1836 → 1842 (0 %) | 149 → 148 (0 %) | 117 → 110 (−6 %) |
| Slab, SPC/E, 24 000 atoms | 9108 → 9152 (0 %) | 18269 → 18411 (+1 %) | 1248 → 1212 (−3 %) | 930 → 922 (−1 %) |
| Slab, SPC/E, 3000 atoms | 876 → 879 (0 %) | 1827 → 1839 (+1 %) | 160 → 157 (−2 %) | 136 → 129 (−5 %) |
| Salt water, 5054 sites | 1367 → 1343 (−2 %) | 2895 → 2952 (+2 %) | 236 → 222 (−6 %) | 176 → 161 (−8 %) |

For LJ with 4000 atoms and 24 threads, the time before (42 µs) is 8 % longer than before the change of the Ewald force (39 µs). This system has no charges, and we do not know the cause. After the changes, the time is 35 µs.

We also tested a third change: after a sort, all threads copied the new clusters into the arrays of the engine, and not only thread 0. LJ with 32 000 atoms was up to 3 % faster with 8 threads. But with 24 threads, the small systems were 2 to 10 % slower. The code does not contain this change, because [a different division of this work](#the-waits-between-24-threads) is faster for all systems.

Data: [`results/285_outer_list.txt`](results/285_outer_list.txt).

### The energy drift of water in `cluster-f32`

We measured the drift of the total energy of 3000 SPC/E atoms in simulations of 400 ps (time step 2 fs, no thermostat). The unit is kJ/mol for each ns, for all atoms:

| Version | Drift | Simulations |
|---|---:|---:|
| `cluster-f64` | 0.1 ± 0.3 | 12 |
| `cluster-f32` before the change of [the Ewald force](#the-ewald-force-in-cluster-f32) | −4.4 ± 0.4 | 12 |
| `cluster-f32` with the new Ewald force | −6.6 ± 0.4 | 12 |
| The same, with SETTLE of the velocities in each step | −6.5 ± 0.5 | 12 |
| The same, without SETTLE of the velocities in most steps | −6.5 ± 0.5 | 12 |
| The function `P5/Q5` for all pairs | −0.7 ± 0.3 | 36 |
| **The polynomials for all pairs (the engine now)** | −0.9 ± 0.4 | 36 |
| The same, with `--precision mixed` | 0.0 ± 0.15 | 36 |

- **The cause**: `cluster-f32` had two functions for the force of a pair with charges. The pairs in one cluster, and the pairs near exclusions, used `P5/Q5`. All other pairs used the polynomials. The two functions have an error below 10<sup>−6</sup>, but their errors are not the same.
- **Why this changes the energy**: two atoms are near each other when a sort puts them into one cluster, and the distance is usually larger when a subsequent sort separates them. Thus the energy of the pair changes from one function to the other at a short distance, and back at a longer distance. The mean of the two changes is not zero.
- **The correction**: all force kernels now use one function (`ChargedPair` in [`cluster.rt`](../../md/src/cluster.rt)). The same function for all pairs is more important than a small error.
- SETTLE of the velocities has no effect on the drift.
- **The value that stays**: with one function, the drift is approximately 5 times smaller, but it is not zero. It is the same for the two functions. Its cause is the `f32` positions, and not the forces: with `--precision mixed`, the positions are in `f64` and the forces in `f32`, and the drift is 0.0 ± 0.15 (36 simulations).
- The drift was small: −4.4 kJ/mol for each ns is 6 × 10<sup>−4</sup> $k_BT$ for each ns and atom. In `cluster-f64`, in `md_gpu` and in `md_cuda`, all pairs have the same function.

Time for each step in µs, before → after the correction:

| System | 1 fast CPU | 1 slow CPU | 8 threads | 24 threads |
|---|---:|---:|---:|---:|
| SPC/E, 24 000 atoms | 8220 → 8150 (−1 %) | 17527 → 17381 (−1 %) | 1073 → 1058 (−1 %) | 764 → 753 (−1 %) |
| SPC/E, 3000 atoms | 869 → 851 (−2 %) | 1842 → 1833 (0 %) | 148 → 145 (−2 %) | 110 → 110 (0 %) |
| Slab, SPC/E, 24 000 atoms | 9152 → 9073 (−1 %) | 18411 → 18162 (−1 %) | 1212 → 1225 (+1 %) | 922 → 911 (−1 %) |
| Slab, SPC/E, 3000 atoms | 879 → 868 (−1 %) | 1839 → 1823 (−1 %) | 157 → 156 (−1 %) | 129 → 129 (0 %) |
| Salt water, 5054 sites | 1343 → 1329 (−1 %) | 2952 → 2867 (−3 %) | 222 → 224 (+1 %) | 161 → 161 (0 %) |

Data: [`results/285_drift.txt`](results/285_drift.txt).

**All changes together**, from the change of the Ewald force to this correction. Time for each step of `cluster-f32` in µs, before → after:

| System | 1 fast CPU | 1 slow CPU | 8 threads | 24 threads |
|---|---:|---:|---:|---:|
| LJ, 32 000 atoms | 1455 → 1416 (−3 %) | 3358 → 3120 (−7 %) | 255 → 240 (−6 %) | 208 → 187 (−10 %) |
| LJ, 4000 atoms | 180 → 176 (−2 %) | 413 → 384 (−7 %) | 39.3 → 37.1 (−6 %) | 39.3 → 34.5 (−12 %) |
| SPC/E, 24 000 atoms | 8995 → 8150 (−9 %) | 18091 → 17381 (−4 %) | 1228 → 1058 (−14 %) | 819 → 753 (−8 %) |
| SPC/E, 3000 atoms | 979 → 851 (−13 %) | 1923 → 1833 (−5 %) | 168 → 145 (−14 %) | 120 → 110 (−8 %) |
| Slab, SPC/E, 24 000 atoms | 9871 → 9073 (−8 %) | 18672 → 18162 (−3 %) | 1379 → 1225 (−11 %) | 977 → 911 (−7 %) |
| Slab, SPC/E, 3000 atoms | 975 → 868 (−11 %) | 1899 → 1823 (−4 %) | 183 → 156 (−15 %) | 142 → 129 (−9 %) |
| Salt water, 5054 sites | 1509 → 1329 (−12 %) | 3032 → 2867 (−5 %) | 255 → 224 (−12 %) | 181 → 161 (−11 %) |

### The waits between 24 threads

With 24 threads, a step of LJ with 32 000 atoms had a time of 184 µs, but the pair forces were only 107 µs of it. The other time was for waits, for the sort, and for data that go from the cache of one CPU to that of a different CPU. Five changes decrease it:

1. **The barrier.** At a barrier, each thread waits for all other threads, and a step has 4 to 13 of them. Before, all threads changed one counter, and the value that the threads read during the wait was in the same cache line. Now a thread gets a signal from only 5 other threads, and each signal has its cache line. In a test with only barriers, the time of one barrier decreases from 2.1 to 0.4 µs with 24 threads, and from 0.8 to 0.2 µs with 8. In the engine, the gain is smaller, because the threads do not come to a barrier at the same time.
2. **The counters of the work.** A thread without more work looks for the work of other threads. Before, each of these tests changed a counter of the other thread. Now the thread only reads the counter, if there is no more work. Before, thread 0 set the counters of all threads to zero. Now each thread does this for its counters.
3. **One barrier less.** The barrier at the start of each step was necessary only when the thermostat changes the velocities.
4. **The sort.** After a sort, thread 0 copied the new clusters of all threads into the arrays of the engine. Now each thread writes its clusters, and they stay in the cache of its CPU. Thread 0 only exchanges the arrays.
5. **The force arrays.** At the start of the pair forces, each thread set its force arrays to zero. These data are in the caches of other CPUs, thus the thread waited for them: 17 to 23 µs for this system. Now a thread sets a block of 8 clusters to zero immediately before its first use, and the CPU calculates during the wait. In a step that makes a new inner list, the thread sets all blocks to zero at the start, as before. Without this exception, the thread must read the full outer list one more time, and the steps were 1 to 4 % slower with 4 threads.

With `--deterministic yes`, all results have the same bits as before. The change of the memory use is less than 2 MB. Time for each step in µs, before → after:

| System | `f32`, 8 threads | `f32`, 24 threads | `f64`, 8 threads | `f64`, 24 threads |
|---|---:|---:|---:|---:|
| LJ, 4000 atoms | 37.0 → 35.2 (−5 %) | 34.0 → 28.5 (−16 %) | 76.8 → 73.7 (−4 %) | 63.7 → 53.4 (−16 %) |
| LJ, 32 000 atoms | 232 → 229 (−1 %) | 185 → 170 (−8 %) | 522 → 529 (+1 %) | 378 → 359 (−5 %) |
| LJ, 108 000 atoms | 765 → 762 (0 %) | 573 → 550 (−4 %) | 1833 → 1859 (+1 %) | 1350 → 1340 (−1 %) |
| SPC/E, 3000 atoms | 143 → 143 (0 %) | 109 → 105 (−4 %) | 339 → 343 (+1 %) | 244 → 234 (−4 %) |
| SPC/E, 24 000 atoms | 1025 → 1012 (−1 %) | 709 → 698 (−1 %) | 2630 → 2609 (−1 %) | 1713 → 1703 (−1 %) |
| Slab, SPC/E, 3000 atoms | 155 → 155 (0 %) | 127 → 123 (−3 %) | 364 → 363 (0 %) | 275 → 265 (−3 %) |
| Slab, SPC/E, 24 000 atoms | 1163 → 1152 (−1 %) | 853 → 841 (−1 %) | 3242 → 3254 (0 %) | 2287 → 2270 (−1 %) |
| Salt water, 5054 sites | 224 → 218 (−3 %) | 160 → 155 (−3 %) | 528 → 523 (−1 %) | 358 → 344 (−4 %) |

The time does not change (−1 to +1 %) for `cluster-f32` with 4 threads, and for the two engines with 1 thread.

For LJ with 32 000 atoms and 24 threads, changes 1 to 3 give 1 to 2 % of the gain, the sort 3 %, and the force arrays 4 %. For LJ with 4000 atoms, changes 1 to 3 give most of it.

**Tests without a gain.** The code does not contain these changes:

- The sum of the forces of one thread after the other, and not of one block after the other: the small systems were 1 to 14 % slower.
- Smaller blocks of the FFT, for a better division between 5 to 7 threads: −1 to +3 %.
- Different buffers of the two pair lists for 24 threads: the defaults are the best ones.

Data: [`results/285_threads.txt`](results/285_threads.txt).

### The stack of the SIMD kernels

Two versions of the code had the same instructions in the kernels of `cluster-f32`, but one was 12 % slower for water with 8 threads. The only difference was the position of the code and the data in the memory. The water kernel writes and reads `V8` values on the stack, because a CPU has only 16 SIMD registers. In the code of the kernel, there are 1358 of these instructions. `rustc` did not align the stack for them. Thus for some binaries, each second value was in two cache lines, and this access is slower.

LLVM can align the stack only if one register is free for the frame, and it decides this too late. With the option `-C force-frame-pointers=yes`, the register is always free. Then all these values are in one cache line. The results have the same bits. Time for each step of `cluster-f32` in µs, for the two versions:

| System | Threads | Version 1 | Version 2 | Version 1, aligned | Version 2, aligned |
|---|---:|---:|---:|---:|---:|
| SPC/E, 24 000 atoms | 4 | 2511 | 2809 | 2377 | 2360 |
| SPC/E, 24 000 atoms | 8 | 1286 | 1433 | 1220 | 1218 |
| SPC/E, 24 000 atoms | 24 | 841 | 849 | 835 | 823 |
| SPC/E, 3000 atoms | 4 | 300 | 336 | 285 | 287 |
| SPC/E, 3000 atoms | 8 | 170 | 186 | 165 | 168 |
| LJ, 32 000 atoms | 8 | 257 | 256 | 256 | 257 |

LJ has fewer values on the stack, and its time does not change. All build scripts now use this option. Small differences between two versions in the older tables of this document can also come from the stack.

We also tested kernels that add the forces with separate additions, because the fast CPUs have more units for additions than for FMA. With an aligned stack, water is 0 to 3 % faster, but LJ is 16 % slower on a slow CPU. The code does not use this change. Data: [`results/285_stack.txt`](results/285_stack.txt).

### Two changes that were not faster

With 24 threads, the 16 slow CPUs need 2.7 times as much time as the fast ones to add the forces of their clusters, and the other threads wait. We tested two changes for this, but the code does not contain them. The results were correct. The table gives the change of the time for each step of `cluster-f32`.

| System | Parts from the speed: 8 threads | 16 | 24 | Compact parts: 8 threads | 16 | 24 |
|---|---:|---:|---:|---:|---:|---:|
| LJ, 4000 atoms | −3 % | −7 % | −4 % | 0 % | +1 % | −1 % |
| Hot LJ, 4000 atoms | −3 % | −6 % | −3 % | −1 % | +1 % | −6 % |
| LJ, 32 000 atoms | −1 % | −2 % | +2 % | −1 % | +2 % | 0 % |
| SPC/E, 3000 atoms | +2 % | −2 % | −1 % | +3 % | −1 % | +1 % |
| SPC/E, 24 000 atoms | +2 % | 0 % | +2 % | +1 % | +1 % | +1 % |
| Slab, SPC/E, 24 000 atoms | +3 % | +1 % | 0 % | +1 % | +5 % | +6 % |
| Salt water, 5054 sites | +1 % | −2 % | −3 % | +4 % | −2 % | −1 % |

- **Parts from the speed**: each thread measured the time for its clusters, and a fast thread got more clusters at the next sort. Water became slower. The probable cause: the pairs of a thread did not move with its clusters, thus more forces came from other threads.
- **Compact parts**: the columns of the clusters had a different sequence, thus the part of each thread was a compact block and not a thin layer of the box. Its border is shorter, but the time did not decrease, and the slab became slower. The table compares this version with the version with parts from the speed.

Data: [`results/285_parts_of_threads.txt`](results/285_parts_of_threads.txt).

## 2. GPU

| System | rattle | GROMACS `md` | GROMACS `md-vv` | OpenMM single |
|---|---:|---:|---:|---:|
| Liquid, 3000 atoms | 50.2 | 40.6 | 123.5 | 78.2 |
| Slab, 3000 atoms | 60.0 | 42.4 | 120.0 | 85.1 |
| Liquid, 24 000 atoms | 177.8 | 148.2 | 410 | 164.7 |
| Slab, 24 000 atoms | 241 | 163.1 | 432 | 180.9 |

GROMACS uses its default buffer here. With the equal buffer it is slower than rattle, but this buffer is not a good choice for its lists on a GPU.

- **Parts of rattle for 24 000 atoms**: the pair forces are 39 % of the step in the liquid and 29 % in the slab. The FFT is 19 % and 39 %.
- **Removal of the total momentum**: a shader removes the velocity of the center of mass on the GPU, with no wait for the host.

### The GPU waits after each pass

On the RTX 5070, a pass with a barrier after it has a time of approximately 2.3, 4.4, 6.4, 8.5 or 10.5 µs, thus the times are different by steps of 2.05 µs. A pass with almost no work needs 0.24 µs without a barrier, and 2.35 µs with it. Other types of barriers and the compute queue give the same times, and events are slower. Two barriers together are as fast as one. A step with a smaller number of passes is thus faster.

Now one shader (`water_step.comp`) does the PME gather, SETTLE with the integration, the positions for the pair list and the PME spread. Before, these were three passes with a barrier after each. Each molecule has four threads that use shared memory, because one thread for each molecule was slower than the three passes. For LJ with 20 000 atoms or less, one pass moves the atoms and writes the positions for the pair list.

| System | Before (µs) | After (µs) | Change |
|---|---:|---:|---:|
| SPC/E, liquid, 1536 atoms | 44.9 | 40.2 | −10 % |
| SPC/E, liquid, 3000 atoms | 50.3 | 44.3 | −12 % |
| SPC/E, liquid, 24 000 atoms | 178.6 | 173.7 | −3 % |
| SPC/E, liquid, 52 728 atoms | 364 | 342 | −6 % |
| SPC/E, slab, 3000 atoms | 50.8 | 46.7 | −8 % |
| SPC/E, slab, 24 000 atoms | 208.8 | 202.0 | −3 % |
| LJ, 864 atoms | 21.4 | 19.4 | −9 % |
| LJ, 4000 atoms | 23.6 | 21.4 | −9 % |
| LJ, 16 384 atoms | 39.6 | 37.6 | −5 % |

The pair forces in two parts, at the same time as the first two passes of the FFT, did not give a gain.

### The charges on the PME grid

In the pass of the water step, the PME spread is the largest part. For 24 000 atoms, this pass has a time of 52 µs, and 25 µs without the spread. Each charge changes 64 grid points, and each change was one atomic operation. Now one 64-bit atomic operation changes two adjacent points along `z`. Each charge then needs 32 or 48 operations. The sums are integers, thus the grid has the same values as before.

The charges are real numbers, but the FFT along `z` used complex numbers with a zero imaginary part. Now two lines of the grid go into one complex line, which is half the work.

| System | Before (µs) | After (µs) | Change |
|---|---:|---:|---:|
| SPC/E, liquid, 3000 atoms | 44.4 | 42.3 | −5 % |
| SPC/E, liquid, 8232 atoms | 79.7 | 77.0 | −3 % |
| SPC/E, liquid, 24 000 atoms | 174.1 | 161.1 | −7 % |
| SPC/E, liquid, 52 728 atoms | 342.9 | 321.8 | −6 % |
| SPC/E, slab, 3000 atoms | 46.6 | 44.4 | −5 % |
| SPC/E, slab, 24 000 atoms | 202.5 | 182.9 | −10 % |

A GPU without 64-bit atomic operations uses one pass for each part, as before. In a different test, each group had molecules that are far apart, thus fewer threads change the same point at the same time. This was slower (61 µs, not 52 µs).

### The pair forces without the energy

Most steps do not calculate the energy. But the shader had the code for the energy behind a test, and this code made all steps slower. Now the engine makes two pipelines from the same shader, one with the energy and one without it.

| System | Before (µs) | After (µs) | Change |
|---|---:|---:|---:|
| SPC/E, liquid, 3000 atoms | 42.2 | 40.7 | −4 % |
| SPC/E, liquid, 24 000 atoms | 161.7 | 154.3 | −5 % |
| SPC/E, slab, 24 000 atoms | 183.7 | 175.7 | −4 % |
| LJ, 10 976 atoms | 33.1 | 33.1 | 0 % |
| LJ, 32 000 atoms | 55.9 | 55.0 | −2 % |

For 24 000 water atoms, approximately half of the time of the pair forces is for the list and the distances between the centers of the molecules. Two changes did not give a gain: a list with 16-bit numbers, and a calculation without branches at the cutoff.

### A polynomial for the Ewald force

The pair forces are limited by arithmetic, not by memory: a separate array with only the centers of the molecules did not give a gain. The force of each pair of charges had one division, in the rational function for the correction of Ewald. At the start, the engine now fits a polynomial to the exact function, for the `alpha` and the cutoff of the simulation. It uses the smallest degree with an error below 2.5 × 10<sup>−7</sup> (in units of $q_iq_j\alpha^2$), which is 12 for the usual values. The error of the rational function is 7 × 10<sup>−7</sup>. The new force is thus faster and also more precise.

| System | Before (µs) | After (µs) | Change |
|---|---:|---:|---:|
| SPC/E, liquid, 3000 atoms | 40.6 | 40.2 | −1 % |
| SPC/E, liquid, 24 000 atoms | 154.5 | 149.2 | −3 % |
| SPC/E, slab, 3000 atoms | 44.2 | 42.2 | −5 % |
| SPC/E, slab, 24 000 atoms | 175.1 | 170.2 | −3 % |

A polynomial of degree 10 is 1 % faster, but its error is 6 times that of the rational function. The engine does not use it. Three other changes of the loop did not give a gain (`results/5070_passes.txt`).

The functions for the Ewald force are valid for $\alpha r_c \le 4$, and the GPU engine stops with an error for larger values. The usual value is 3.1.

### The FFT with constant stages

The FFT shaders read the number of stages and the radix of each stage from the host during each step. They thus had the code for all radix values, and the GPU could not remove it. Now the stages are constant when the engine makes the pipelines. Each pipeline has only the code for its grid. There is also a stage with radix 8, thus a grid with 32 or 64 points needs two stages and not three. Each stage needs a barrier.

| System | Grid | Before (µs) | After (µs) | Change |
|---|---|---:|---:|---:|
| SPC/E, liquid, 3000 atoms | 32 × 32 × 32 | 40.2 | 33.3 | −17 % |
| SPC/E, liquid, 24 000 atoms | 64 × 64 × 64 | 149.0 | 136.6 | −8 % |
| SPC/E, liquid, 52 728 atoms | automatic | 299.2 | 275.5 | −8 % |
| SPC/E, slab, 3000 atoms | 30 × 30 × 80 | 42.3 | 36.7 | −13 % |
| SPC/E, slab, 24 000 atoms | 54 × 54 × 160 | 170.5 | 139.8 | −18 % |

The code of a stage that is not used has a large effect. With radix 8 but without constant stages, the small slab became 5 % slower, although its grid does not use radix 8. A table for the sines and cosines did not give a gain. Constant values in the other shaders (the number of lanes, the type of the system, the mode of the water step) changed the time by 1 % or less, or made it longer.

For LJ systems with more than 4000 atoms, the engine now examines the list after 2 steps and not after 3. The lists are then in use for 7.5 steps and not for 6. This is 5 to 6 % faster for 32 000 to 108 000 atoms, and 2 % for 16 384.

### The new pair list of large LJ systems

For 108 000 LJ atoms, the new lists have 45 % of the time of a step, and the pair forces have 37 %. The shader examines all candidates two times: first to count the neighbors, then to write them. We tested if one scan is faster. It is not:

| Change | 32 000 atoms (µs for each list) | 108 000 atoms |
|---|---:|---:|
| Usual shader | 65 | 206 |
| Keep the neighbors in shared memory, one scan | 71 | 211 |
| The same, and adjacent atoms write adjacent values | 73 | 217 |
| Do not examine cells that are too far away | 65 | 205 |

To find the cause, we did each part one more time. For 108 000 atoms, one more scan needs 42 µs, but one more scan with the write needs 169 µs. The write is thus the largest part. This list has approximately 41 MB, which is more than the caches of the GPU can hold, and the pair forces read it in each step.

A list with 16-bit numbers relative to the atom has half the size. A step with 108 000 atoms is then 6 % faster, but with 32 000 atoms it is 5 % slower, and with 52 728 water atoms 2 % slower. We did not keep these changes. A list of clusters with 4 atoms, as in GROMACS, has six times fewer entries. But for a liquid with this density, it needs 36 % more distances, and approximately 25 additional writes of forces for each atom. We calculated this from the positions of the atoms, and did not write this engine.

## 3. Analysis during the simulation

Simulations of droplets, bubbles and slabs have a sample every 100 steps, with the profiles, the center at three times and the surface waves. The CPU now does this analysis in `f64` while the GPU continues, and its algorithms are faster. The results are the same. The table gives the time for each step (µs) for one simulation on the full machine, and for 8 simulations at the same time.

| System | One simulation, before | After | 8 simulations, before | After | Without analysis, one simulation |
|---|---:|---:|---:|---:|---:|
| Droplet, 2285 atoms | 128 | 22.4 | 224 | 110 | 18.3 |
| Slab, 6136 atoms | 90 | 23.9 | 237 | 130 | 20.5 |
| Bubble, 25 206 atoms | 586 | 155 | 819 | 251 | 32.3 |

With `--analysis-pairs gpu`, the GPU calculates the pressure of the pairs in `f32`. One simulation of the bubble is then 5 % faster, but the droplet and the slab are slower, because the GPU must wait for the center.

## Files

- `timers.py SRC` puts the timers in a copy of the source, and `run.py CONFIG.json OUT.json` measures the parts. Results: [`results/285_parts.json`](results/285_parts.json).
- [`results/285_regions.txt`](results/285_regions.txt): the times and the timers of the step in which each thread has a part of the box.
- [`results/285_sort.txt`](results/285_sort.txt): the same measurements for the sort with all threads.
- [`results/285_f64.txt`](results/285_f64.txt): the same measurements for `cluster-f64`.
- [`results/285_f64_sort.txt`](results/285_f64_sort.txt): the same measurements for the sort of `cluster-f64`.
- [`results/285_touched.txt`](results/285_touched.txt): the measurements for the sum of the forces.
- [`results/285_locks.txt`](results/285_locks.txt): the runs with and without locks.
- [`results/285_kernel.txt`](results/285_kernel.txt): the parts of the step on different CPUs, the pair kernel alone, and the time for each step before and after its changes.
- [`results/285_pme_threads.txt`](results/285_pme_threads.txt): the runs with different numbers of PME threads and different margins of the outer list.
- [`results/285_lists.txt`](results/285_lists.txt): the parts of a step for LJ, and the time before and after each thread keeps its part of the inner list.
- [`results/285_parts_of_threads.txt`](results/285_parts_of_threads.txt): the sum of the forces in `cluster-f64`, and the two changes that were not faster.
- [`results/285_f64_ewald.txt`](results/285_f64_ewald.txt): the kernels of `cluster-f64` with fewer divisions, and their accuracy.
- [`results/285_f32_ewald.txt`](results/285_f32_ewald.txt): the kernels of `cluster-f32` with short polynomials, the clocks in the kernels, and their accuracy.
- [`results/285_settle.txt`](results/285_settle.txt): the time before and after the changes of SETTLE.
- [`results/285_outer_list.txt`](results/285_outer_list.txt): the time before and after the changes of the outer list.
- [`results/285_drift.txt`](results/285_drift.txt): the energy drift of water in `cluster-f32` and `cluster-f64`.
- [`results/285_stack.txt`](results/285_stack.txt): the time of two versions with and without an aligned stack.
- [`results/285_list_move.txt`](results/285_list_move.txt): the tests of `--list-move`, the parts of the CPU step and the pair kernel.
- [`results/5070_list.txt`](results/5070_list.txt): the tests of the pair list of the GPU.
- [`results/5070_passes.txt`](results/5070_passes.txt): the times of the passes and barriers of the GPU.
- `rows.sh OLD NEW STATES` compares two builds. Results: [`results/285_rows.txt`](results/285_rows.txt).
- Times of `md_gpu` for the last two tables: [`results/285_gpu.txt`](results/285_gpu.txt), with the system, the version, the run or the number of simulations, the steps and the seconds.
- The total times come from [`slab.py`](../master/tools/stress/slab.py). Results: [`slab_speed.jsonl`](../master/stress/285/slab_speed.jsonl).
