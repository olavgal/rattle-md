# Largest cluster and largest cavity

`--order-param` with a sample every 100 steps.

Time for each step on Core Ultra 9 285, RTX 5070, best of 5 runs (commit `464b6e5`).

## Largest cluster, droplet

| Engine | Without (µs) | With (µs) | Change | One sample (µs) |
|---|---:|---:|---:|---:|
| `cluster-f32`, 1 thread | 123.6 | 140.8 | +14 % | 1714 |
| `cluster-f32`, 4 threads | 55.8 | 69.8 | +25 % | 1215 |
| `cluster-f64`, 4 threads | 97.9 | 112.3 | +15 % | 1195 |
| `md_gpu`, 1 CPU thread | 17.4 | 20.6 | +18 % | 1918 |
| `md_gpu`, 4 CPU threads | 17.5 | 20.8 | +19 % | 1173 |

## Largest cavity, droplet

| Engine | Without (µs) | With (µs) | Change | One sample (µs) |
|---|---:|---:|---:|---:|
| `cluster-f32`, 1 thread | 122.8 | 249.9 | +104 % | 11996 |
| `cluster-f32`, 4 threads | 56.0 | 172.0 | +207 % | 11139 |
| `cluster-f64`, 4 threads | 98.5 | 212.2 | +115 % | 11132 |
| `md_gpu`, 1 CPU thread | 17.4 | 122.9 | +605 % | 11565 |
| `md_gpu`, 4 CPU threads | 17.5 | 116.5 | +567 % | 11284 |

Cases: [`feature.json`](feature.json). Results: [`results/285.json`](results/285.json).
