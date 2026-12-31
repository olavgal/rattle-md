# Pressure tensor

`--pressure-tensor` with a sample every 100 steps.

Time for each step on Core Ultra 9 285, RTX 5070, best of 5 runs (commit `a36938d`).

## LJ, 4000 atoms

| Engine | Without (µs) | With (µs) | Change | One sample (µs) |
|---|---:|---:|---:|---:|
| `cluster-f32`, 1 thread | 238.8 | 335.6 | +40 % | 8340 |
| `cluster-f32`, 4 threads | 92.2 | 118.8 | +29 % | 2445 |
| `cluster-f64`, 4 threads | 153.4 | 185.3 | +21 % | 2476 |
| `md_gpu`, 1 CPU thread | 24.5 | 29.6 | +21 % | 1818 |
| `md_gpu`, 4 CPU threads | 24.5 | 27.9 | +14 % | 990 |

## SPC/E, 3000 atoms

| Engine | Without (µs) | With (µs) | Change | One sample (µs) |
|---|---:|---:|---:|---:|
| `cluster-f32`, 1 thread | 1193 | 1396 | +17 % | 13233 |
| `cluster-f32`, 4 threads | 400.9 | 462.1 | +15 % | 4750 |
| `cluster-f64`, 4 threads | 789.6 | 845.0 | +7.0 % | 4419 |
| `md_gpu`, 1 CPU thread | 50.3 | 151.3 | +201 % | 13374 |
| `md_gpu`, 4 CPU threads | 50.3 | 56.6 | +13 % | 5352 |

Cases: [`feature.json`](feature.json). Results: [`results/285.json`](results/285.json).
