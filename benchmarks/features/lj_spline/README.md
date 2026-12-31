# LJ/spline potential

`--potential lj-spline` replaces the usual potential with a cut-off of 2.5 sigma. Its cut-off is only 1.74 sigma, thus it has fewer pairs.

Time for each step on Core Ultra 9 285, RTX 5070, best of 5 runs (commit `464b6e5`).

## LJ, 4000 atoms

| Engine | Without (µs) | With (µs) | Change |
|---|---:|---:|---:|
| `cluster-f32`, 1 thread | 239.8 | 199.3 | −17 % |
| `cluster-f32`, 4 threads | 94.7 | 80.0 | −16 % |
| `cluster-f64`, 4 threads | 154.3 | 122.3 | −21 % |
| `md_gpu`, 1 CPU thread | 24.5 | 19.1 | −22 % |

Cases: [`feature.json`](feature.json). Results: [`results/285.json`](results/285.json).
