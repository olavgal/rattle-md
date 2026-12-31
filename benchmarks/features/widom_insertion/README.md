# Chemical potential from test insertions

`--widom 2000`, with a sample every 100 steps.

Time for each step on Core Ultra 9 285, RTX 5070, best of 5 runs (commit `a36938d`).

## Slab, 4000 atoms

| Engine | Without (µs) | With (µs) | Change | One sample (µs) |
|---|---:|---:|---:|---:|
| `cluster-f32`, 1 thread | 155.0 | 198.9 | +28 % | 4213 |
| `cluster-f32`, 4 threads | 64.0 | 79.9 | +25 % | 1410 |
| `cluster-f64`, 4 threads | 103.9 | 121.9 | +17 % | 1646 |
| `md_gpu`, 1 CPU thread | 18.0 | 21.6 | +20 % | 2144 |
| `md_gpu`, 4 CPU threads | 17.9 | 20.8 | +16 % | 958 |

## Droplet, with a profile

| Engine | Without (µs) | With (µs) | Change | One sample (µs) |
|---|---:|---:|---:|---:|
| `cluster-f32`, 1 thread | 192.2 | 206.8 | +7.6 % | 8008 |
| `cluster-f32`, 4 threads | 84.2 | 88.2 | +4.7 % | 3120 |
| `cluster-f64`, 4 threads | 128.7 | 131.8 | +2.4 % | 3189 |
| `md_gpu`, 1 CPU thread | 51.0 | 64.7 | +27 % | 6080 |
| `md_gpu`, 4 CPU threads | 23.5 | 27.7 | +18 % | 2743 |

Cases: [`feature.json`](feature.json). Results: [`results/285.json`](results/285.json).
