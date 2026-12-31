# Surface waves

The spectrum of the waves, with a sample every 100 steps. The time without the feature includes the profiles.

Time for each step on Core Ultra 9 285, RTX 5070, best of 5 runs (commit `a36938d`).

## Slab, columns

| Engine | Without (µs) | With (µs) | Change | One sample (µs) |
|---|---:|---:|---:|---:|
| `cluster-f32`, 1 thread | 198.5 | 201.0 | +1.2 % | 4355 |
| `cluster-f32`, 4 threads | 79.6 | 81.6 | +2.5 % | 1663 |
| `cluster-f64`, 4 threads | 118.6 | 121.4 | +2.4 % | 1952 |
| `md_gpu`, 1 CPU thread | 21.6 | 23.2 | +7.2 % | 2031 |
| `md_gpu`, 4 CPU threads | 20.9 | 20.9 | +0.2 % | 1200 |

## Slab, smooth density

| Engine | Without (µs) | With (µs) | Change | One sample (µs) |
|---|---:|---:|---:|---:|
| `cluster-f32`, 1 thread | 199.3 | 287.7 | +44 % | 12424 |
| `cluster-f32`, 4 threads | 80.0 | 106.2 | +33 % | 4045 |
| `cluster-f64`, 4 threads | 120.1 | 143.8 | +20 % | 4002 |
| `md_gpu`, 1 CPU thread | 21.8 | 107.4 | +393 % | 10143 |
| `md_gpu`, 4 CPU threads | 20.8 | 37.9 | +82 % | 3739 |

## Droplet, spherical harmonics

| Engine | Without (µs) | With (µs) | Change | One sample (µs) |
|---|---:|---:|---:|---:|
| `cluster-f32`, 1 thread | 192.2 | 334.0 | +74 % | 19572 |
| `cluster-f32`, 4 threads | 84.6 | 129.0 | +52 % | 6941 |
| `cluster-f64`, 4 threads | 128.5 | 170.9 | +33 % | 6936 |
| `md_gpu`, 1 CPU thread | 51.0 | 188.9 | +271 % | 17703 |
| `md_gpu`, 4 CPU threads | 23.4 | 65.3 | +179 % | 6405 |

Cases: [`feature.json`](feature.json). Results: [`results/285.json`](results/285.json).
