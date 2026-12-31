# Box with three different sides

The same liquid with vacuum along `Z`: the box is three times longer.

Time for each step on Core Ultra 9 285, RTX 5070, best of 5 runs (commit `a36938d`).

## SPC/E, 3000 atoms, slab

| Engine | Without (µs) | With (µs) | Change |
|---|---:|---:|---:|
| `cluster-f32`, 1 thread | 1193 | 1190 | −0.2 % |
| `cluster-f32`, 4 threads | 400.4 | 404.3 | +1.0 % |
| `cluster-f64`, 4 threads | 791.7 | 791.6 | −0.0 % |
| `md_gpu`, 1 CPU thread | 50.3 | 59.9 | +19 % |

Cases: [`feature.json`](feature.json). Results: [`results/285.json`](results/285.json).
