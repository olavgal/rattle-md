# Largest cluster and largest cavity

`--order-param` with a sample every 100 steps.

Time for each step on Core Ultra 9 285, RTX 5070, best of 5 runs (commit `d0f13ab`).

## Largest cluster, droplet

| Engine | Without (µs) | With (µs) | Change | One sample (µs) |
|---|---:|---:|---:|---:|
| `cluster-f32`, 1 thread | 122.0 | 140.0 | +15 % | 1805 |
| `cluster-f32`, 4 threads | 56.8 | 75.5 | +33 % | 1824 |
| `cluster-f64`, 4 threads | 96.7 | 111.8 | +16 % | 1828 |
| `md_gpu`, 1 CPU thread | 21.8 | 40.5 | +86 % | 1847 |
| `md_gpu`, 4 CPU threads | 22.1 | 40.7 | +84 % | 1824 |

## Largest cavity, droplet

| Engine | Without (µs) | With (µs) | Change | One sample (µs) |
|---|---:|---:|---:|---:|
| `cluster-f32`, 1 thread | 121.1 | 240.3 | +98 % | 11182 |
| `cluster-f32`, 4 threads | 56.0 | 173.8 | +210 % | 11276 |
| `cluster-f64`, 4 threads | 99.3 | 211.8 | +113 % | 11410 |
| `md_gpu`, 1 CPU thread | 21.8 | 137.5 | +531 % | 11173 |
| `md_gpu`, 4 CPU threads | 22.4 | 138.8 | +521 % | 11209 |

Cases: [`feature.json`](feature.json). Results: [`results/285.json`](results/285.json).
