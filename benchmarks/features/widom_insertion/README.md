# Chemical potential from test insertions

`--widom 2000`, with a sample every 100 steps.

Time for each step on Core Ultra 9 285, RTX 5070, best of 5 runs (commit `d0f13ab`).

## Slab, 4000 atoms

| Engine | Without (µs) | With (µs) | Change | One sample (µs) |
|---|---:|---:|---:|---:|
| `cluster-f32`, 1 thread | 154.6 | 201.7 | +30 % | 4591 |
| `cluster-f32`, 4 threads | 63.5 | 80.6 | +27 % | 1525 |
| `cluster-f64`, 4 threads | 104.4 | 121.2 | +16 % | 1673 |
| `md_gpu`, 1 CPU thread | 22.4 | 69.5 | +211 % | 4677 |
| `md_gpu`, 4 CPU threads | 22.5 | 39.3 | +75 % | 1679 |

## Droplet, with a profile

| Engine | Without (µs) | With (µs) | Change | One sample (µs) |
|---|---:|---:|---:|---:|
| `cluster-f32`, 1 thread | 194.3 | 208.5 | +7.3 % | 8291 |
| `cluster-f32`, 4 threads | 94.4 | 99.9 | +5.9 % | 4239 |
| `cluster-f64`, 4 threads | 134.8 | 140.5 | +4.2 % | 4218 |
| `md_gpu`, 1 CPU thread | 94.6 | 107.9 | +14 % | 8381 |
| `md_gpu`, 4 CPU threads | 61.1 | 65.9 | +7.9 % | 4322 |

Cases: [`feature.json`](feature.json). Results: [`results/285.json`](results/285.json).
