# Two-stage integrator

`--integrator two-stage` calculates the forces two times in each step. Thus its step can be longer.

Time for each step on Core Ultra 9 285, RTX 5070, best of 5 runs (commit `d0f13ab`).

## LJ, 4000 atoms

| Engine | Without (µs) | With (µs) | Change |
|---|---:|---:|---:|
| `cluster-f32`, 1 thread | 239.1 | 393.7 | +65 % |
| `cluster-f32`, 4 threads | 93.2 | 156.1 | +67 % |

## SPC/E, 3000 atoms

| Engine | Without (µs) | With (µs) | Change |
|---|---:|---:|---:|
| `cluster-f32`, 1 thread | 1189 | 2189 | +84 % |
| `cluster-f32`, 4 threads | 399.5 | 728.5 | +82 % |

Cases: [`feature.json`](feature.json). Results: [`results/285.json`](results/285.json).
