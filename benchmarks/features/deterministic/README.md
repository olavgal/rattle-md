# Reproducible parallel runs

`--deterministic yes` gives the same bits in each run with the same number of threads.

Time for each step on Core Ultra 9 285, RTX 5070, best of 5 runs (commit `d0f13ab`).

## LJ, 4000 atoms

| Engine | Without (µs) | With (µs) | Change |
|---|---:|---:|---:|
| `cluster-f32`, 4 threads | 93.6 | 92.3 | −1.3 % |
| `cluster-f32`, 8 threads | 66.0 | 66.9 | +1.4 % |
| `cluster-f64`, 4 threads | 152.7 | 155.3 | +1.7 % |
| `cluster-f64`, 8 threads | 115.7 | 129.4 | +12 % |

## SPC/E, 3000 atoms

| Engine | Without (µs) | With (µs) | Change |
|---|---:|---:|---:|
| `cluster-f32`, 4 threads | 400.7 | 405.5 | +1.2 % |
| `cluster-f32`, 8 threads | 259.7 | 262.1 | +0.9 % |
| `cluster-f64`, 4 threads | 780.2 | 795.4 | +2.0 % |
| `cluster-f64`, 8 threads | 473.5 | 518.0 | +9.4 % |

Cases: [`feature.json`](feature.json). Results: [`results/285.json`](results/285.json).
