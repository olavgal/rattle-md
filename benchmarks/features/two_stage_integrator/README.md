# Two-stage integrator

`--integrator two-stage` calculates the forces two times in each step. Thus its step can be longer.

Time for each step on Core Ultra 9 285, RTX 5070, best of 5 runs (commit `a36938d`).

## LJ, 4000 atoms

| Engine | Without (µs) | With (µs) | Change |
|---|---:|---:|---:|
| `cluster-f32`, 1 thread | 239.5 | 396.2 | +65 % |
| `cluster-f32`, 4 threads | 93.6 | 154.9 | +65 % |

## SPC/E, 3000 atoms

| Engine | Without (µs) | With (µs) | Change |
|---|---:|---:|---:|
| `cluster-f32`, 1 thread | 1184 | 2196 | +85 % |
| `cluster-f32`, 4 threads | 400.0 | 728.3 | +82 % |

Cases: [`feature.json`](feature.json). Results: [`results/285.json`](results/285.json).
