# Positions in f64

`--precision mixed` keeps the positions in `f64` and the forces in `f32`.

Time for each step on Core Ultra 9 285, RTX 5070, best of 5 runs (commit `464b6e5`).

## LJ, 4000 atoms

| Engine | Without (µs) | With (µs) | Change |
|---|---:|---:|---:|
| `cluster-f32`, 1 thread | 239.3 | 246.5 | +3.0 % |
| `cluster-f32`, 4 threads | 93.8 | 95.8 | +2.2 % |

## SPC/E, 3000 atoms

| Engine | Without (µs) | With (µs) | Change |
|---|---:|---:|---:|
| `cluster-f32`, 1 thread | 1186 | 1204 | +1.5 % |
| `cluster-f32`, 4 threads | 401.0 | 408.5 | +1.9 % |

Cases: [`feature.json`](feature.json). Results: [`results/285.json`](results/285.json).
