# Positions in f64

`--precision mixed` keeps the positions in `f64` and the forces in `f32`.

Time for each step on Core Ultra 9 285, RTX 5070, best of 5 runs (commit `d0f13ab`).

## LJ, 4000 atoms

| Engine | Without (µs) | With (µs) | Change |
|---|---:|---:|---:|
| `cluster-f32`, 1 thread | 239.4 | 244.1 | +2.0 % |
| `cluster-f32`, 4 threads | 94.3 | 94.2 | −0.1 % |

## SPC/E, 3000 atoms

| Engine | Without (µs) | With (µs) | Change |
|---|---:|---:|---:|
| `cluster-f32`, 1 thread | 1199 | 1217 | +1.5 % |
| `cluster-f32`, 4 threads | 399.6 | 414.0 | +3.6 % |

Cases: [`feature.json`](feature.json). Results: [`results/285.json`](results/285.json).
