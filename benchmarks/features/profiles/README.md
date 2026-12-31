# Profiles of density, temperature and pressure

The three geometries, with a sample every 100 steps.

Time for each step on Core Ultra 9 285, RTX 5070, best of 5 runs (commit `a36938d`).

## Slab, 4000 atoms

| Engine | Without (µs) | With (µs) | Change | One sample (µs) |
|---|---:|---:|---:|---:|
| `cluster-f32`, 1 thread | 155.5 | 199.6 | +28 % | 4233 |
| `cluster-f32`, 4 threads | 63.4 | 80.3 | +27 % | 1514 |
| `cluster-f64`, 4 threads | 104.0 | 120.1 | +16 % | 1738 |
| `md_gpu`, 1 CPU thread | 17.9 | 21.6 | +20 % | 1944 |
| `md_gpu`, 4 CPU threads | 17.9 | 20.9 | +17 % | 1066 |

## Droplet, 4000 atoms

| Engine | Without (µs) | With (µs) | Change | One sample (µs) |
|---|---:|---:|---:|---:|
| `cluster-f32`, 1 thread | 122.0 | 193.7 | +59 % | 6720 |
| `cluster-f32`, 4 threads | 55.9 | 84.0 | +50 % | 2732 |
| `cluster-f64`, 4 threads | 97.8 | 127.9 | +31 % | 2867 |
| `md_gpu`, 1 CPU thread | 17.5 | 50.9 | +191 % | 4701 |
| `md_gpu`, 4 CPU threads | 17.5 | 23.6 | +35 % | 2346 |

## Cylinder, 4000 atoms

| Engine | Without (µs) | With (µs) | Change | One sample (µs) |
|---|---:|---:|---:|---:|
| `cluster-f32`, 1 thread | 145.2 | 211.3 | +46 % | 6340 |
| `cluster-f32`, 4 threads | 64.4 | 90.8 | +41 % | 2453 |
| `cluster-f64`, 4 threads | 108.2 | 130.6 | +21 % | 2538 |
| `md_gpu`, 1 CPU thread | 17.9 | 45.1 | +152 % | 4140 |
| `md_gpu`, 4 CPU threads | 17.9 | 21.1 | +18 % | 2078 |

Cases: [`feature.json`](feature.json). Results: [`results/285.json`](results/285.json).
