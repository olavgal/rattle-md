# Surface waves

The spectrum of the waves, with a sample every 100 steps. The time without the feature includes the profiles.

Time for each step on Core Ultra 9 285, RTX 5070, best of 5 runs (commit `d0f13ab`).

## Slab, columns

| Engine | Without (µs) | With (µs) | Change | One sample (µs) |
|---|---:|---:|---:|---:|
| `cluster-f32`, 1 thread | 201.8 | 203.8 | +0.9 % | 4760 |
| `cluster-f32`, 4 threads | 79.9 | 81.9 | +2.5 % | 1773 |
| `cluster-f64`, 4 threads | 118.3 | 121.7 | +2.9 % | 2020 |
| `md_gpu`, 1 CPU thread | 70.6 | 71.9 | +1.8 % | 4876 |
| `md_gpu`, 4 CPU threads | 41.1 | 42.5 | +3.4 % | 1973 |

## Slab, smooth density

| Engine | Without (µs) | With (µs) | Change | One sample (µs) |
|---|---:|---:|---:|---:|
| `cluster-f32`, 1 thread | 201.5 | 331.9 | +65 % | 16538 |
| `cluster-f32`, 4 threads | 79.5 | 217.9 | +174 % | 14593 |
| `cluster-f64`, 4 threads | 119.1 | 252.6 | +112 % | 14483 |
| `md_gpu`, 1 CPU thread | 70.5 | 197.5 | +180 % | 16687 |
| `md_gpu`, 4 CPU threads | 41.2 | 171.9 | +317 % | 14223 |

## Droplet, spherical harmonics

| Engine | Without (µs) | With (µs) | Change | One sample (µs) |
|---|---:|---:|---:|---:|
| `cluster-f32`, 1 thread | 194.1 | 426.1 | +120 % | 27793 |
| `cluster-f32`, 4 threads | 94.3 | 328.4 | +248 % | 25230 |
| `cluster-f64`, 4 threads | 134.5 | 374.1 | +178 % | 25650 |
| `md_gpu`, 1 CPU thread | 94.3 | 323.9 | +243 % | 27980 |
| `md_gpu`, 4 CPU threads | 60.3 | 300.4 | +398 % | 25583 |

Cases: [`feature.json`](feature.json). Results: [`results/285.json`](results/285.json).
