# Trajectory

`--traj` writes the positions every 100 steps.

Time for each step on Core Ultra 9 285, RTX 5070, best of 5 runs (commit `d0f13ab`).

## LJ, 4000 atoms

| Engine | Without (µs) | With (µs) | Change |
|---|---:|---:|---:|
| `cluster-f32`, 1 thread | 238.9 | 239.3 | +0.1 % |
| `cluster-f32`, 4 threads | 92.0 | 93.8 | +1.9 % |
| `cluster-f64`, 4 threads | 154.2 | 158.7 | +3.0 % |
| `md_gpu`, 1 CPU thread | 29.4 | 30.2 | +2.5 % |

## LJ, 4000 atoms, with velocities in f64

| Engine | Without (µs) | With (µs) | Change |
|---|---:|---:|---:|
| `cluster-f32`, 1 thread | 238.5 | 240.0 | +0.6 % |
| `cluster-f32`, 4 threads | 93.7 | 94.9 | +1.3 % |
| `cluster-f64`, 4 threads | 153.0 | 155.2 | +1.4 % |
| `md_gpu`, 1 CPU thread | 29.4 | 30.3 | +3.1 % |

Cases: [`feature.json`](feature.json). Results: [`results/285.json`](results/285.json).
