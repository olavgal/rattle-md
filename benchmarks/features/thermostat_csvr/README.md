# Thermostat csvr

`--thermostat csvr` scales the velocities every 10 steps.

Time for each step on Core Ultra 9 285, RTX 5070, best of 5 runs (commit `d0f13ab`).

## LJ, 4000 atoms

| Engine | Without (µs) | With (µs) | Change |
|---|---:|---:|---:|
| `cluster-f32`, 1 thread | 238.6 | 241.5 | +1.2 % |
| `cluster-f32`, 4 threads | 93.3 | 95.7 | +2.5 % |
| `cluster-f64`, 4 threads | 152.9 | 153.9 | +0.6 % |
| `md_gpu`, 1 CPU thread | 29.5 | 30.9 | +4.9 % |

## SPC/E, 3000 atoms

| Engine | Without (µs) | With (µs) | Change |
|---|---:|---:|---:|
| `cluster-f32`, 1 thread | 1192 | 1202 | +0.9 % |
| `cluster-f32`, 4 threads | 401.5 | 410.0 | +2.1 % |
| `cluster-f64`, 4 threads | 779.7 | 791.5 | +1.5 % |
| `md_gpu`, 1 CPU thread | 57.2 | 58.4 | +2.2 % |

Cases: [`feature.json`](feature.json). Results: [`results/285.json`](results/285.json).
