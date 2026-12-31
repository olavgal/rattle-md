# Box with three different sides

The same liquid with vacuum along `Z`: the box is three times longer.

Time for each step on Core Ultra 9 285, RTX 5070, best of 5 runs (commit `d0f13ab`).

## SPC/E, 3000 atoms, slab

| Engine | Without (µs) | With (µs) | Change |
|---|---:|---:|---:|
| `cluster-f32`, 1 thread | 1193 | 1178 | −1.3 % |
| `cluster-f32`, 4 threads | 401.6 | 407.5 | +1.5 % |
| `cluster-f64`, 4 threads | 778.9 | 787.4 | +1.1 % |
| `md_gpu`, 1 CPU thread | 56.9 | 67.5 | +19 % |

Cases: [`feature.json`](feature.json). Results: [`results/285.json`](results/285.json).
