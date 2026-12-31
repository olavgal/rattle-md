# Reproducible parallel runs

`--deterministic yes` gives the same bits in each run with the same number of threads.

Time for each step on Core Ultra 9 285, RTX 5070, best of 5 runs (commit `a36938d`).

## LJ, 4000 atoms

| Engine | Without (µs) | With (µs) | Change |
|---|---:|---:|---:|
| `cluster-f32`, 4 threads | 93.7 | 92.8 | −1.0 % |
| `cluster-f32`, 8 threads | 66.3 | 66.2 | −0.1 % |
| `cluster-f64`, 4 threads | 153.2 | 156.4 | +2.1 % |
| `cluster-f64`, 8 threads | 111.0 | 111.8 | +0.8 % |

## SPC/E, 3000 atoms

| Engine | Without (µs) | With (µs) | Change |
|---|---:|---:|---:|
| `cluster-f32`, 4 threads | 400.1 | 404.2 | +1.0 % |
| `cluster-f32`, 8 threads | 258.6 | 261.7 | +1.2 % |
| `cluster-f64`, 4 threads | 789.8 | 798.4 | +1.1 % |
| `cluster-f64`, 8 threads | 472.9 | 492.5 | +4.2 % |

Cases: [`feature.json`](feature.json). Results: [`results/285.json`](results/285.json).
