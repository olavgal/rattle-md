# Thermostat csvr

`--thermostat csvr` scales the velocities every 10 steps.

Time for each step on Core Ultra 9 285, RTX 5070, best of 5 runs (commit `a36938d`).

## LJ, 4000 atoms

| Engine | Without (µs) | With (µs) | Change |
|---|---:|---:|---:|
| `cluster-f32`, 1 thread | 239.5 | 243.9 | +1.8 % |
| `cluster-f32`, 4 threads | 94.8 | 97.0 | +2.3 % |
| `cluster-f64`, 4 threads | 153.1 | 156.2 | +2.0 % |
| `md_gpu`, 1 CPU thread | 24.6 | 26.0 | +5.8 % |

## SPC/E, 3000 atoms

| Engine | Without (µs) | With (µs) | Change |
|---|---:|---:|---:|
| `cluster-f32`, 1 thread | 1193 | 1197 | +0.4 % |
| `cluster-f32`, 4 threads | 399.0 | 409.9 | +2.7 % |
| `cluster-f64`, 4 threads | 791.8 | 786.6 | −0.7 % |
| `md_gpu`, 1 CPU thread | 50.3 | 51.7 | +2.8 % |

Cases: [`feature.json`](feature.json). Results: [`results/285.json`](results/285.json).
