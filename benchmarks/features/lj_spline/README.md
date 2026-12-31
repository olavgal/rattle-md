# LJ/spline potential

`--potential lj-spline` replaces the usual potential with a cut-off of 2.5 sigma. Its cut-off is only 1.74 sigma, thus it has fewer pairs.

Time for each step on Core Ultra 9 285, RTX 5070, best of 5 runs (commit `d0f13ab`).

## LJ, 4000 atoms

| Engine | Without (µs) | With (µs) | Change |
|---|---:|---:|---:|
| `cluster-f32`, 1 thread | 240.1 | 200.1 | −17 % |
| `cluster-f32`, 4 threads | 93.7 | 79.8 | −15 % |
| `cluster-f64`, 4 threads | 154.0 | 121.9 | −21 % |
| `md_gpu`, 1 CPU thread | 29.5 | 23.6 | −20 % |

Cases: [`feature.json`](feature.json). Results: [`results/285.json`](results/285.json).
