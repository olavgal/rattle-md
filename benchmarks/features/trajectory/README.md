# Trajectory

`--traj` writes the positions every 100 steps.

Time for each step on Core Ultra 9 285, RTX 5070, best of 5 runs (commit `464b6e5`).

## LJ, 4000 atoms

| Engine | Without (µs) | With (µs) | Change |
|---|---:|---:|---:|
| `cluster-f32`, 1 thread | 239.3 | 241.3 | +0.8 % |
| `cluster-f32`, 4 threads | 94.7 | 94.8 | +0.1 % |
| `cluster-f64`, 4 threads | 155.0 | 161.0 | +3.9 % |
| `md_gpu`, 1 CPU thread | 24.6 | 27.5 | +12 % |

## LJ, 4000 atoms, with velocities in f64

| Engine | Without (µs) | With (µs) | Change |
|---|---:|---:|---:|
| `cluster-f32`, 1 thread | 239.1 | 241.7 | +1.1 % |
| `cluster-f32`, 4 threads | 94.4 | 96.1 | +1.8 % |
| `cluster-f64`, 4 threads | 155.0 | 155.8 | +0.5 % |
| `md_gpu`, 1 CPU thread | 24.6 | 27.7 | +13 % |

Cases: [`feature.json`](feature.json). Results: [`results/285.json`](results/285.json).
