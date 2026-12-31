# Profiles of density, temperature and pressure

The three geometries, with a sample every 100 steps.

Time for each step on Core Ultra 9 285, RTX 5070, best of 5 runs (commit `d0f13ab`).

## Slab, 4000 atoms

| Engine | Without (µs) | With (µs) | Change | One sample (µs) |
|---|---:|---:|---:|---:|
| `cluster-f32`, 1 thread | 154.6 | 202.2 | +31 % | 4613 |
| `cluster-f32`, 4 threads | 63.9 | 80.7 | +26 % | 1590 |
| `cluster-f64`, 4 threads | 103.5 | 118.3 | +14 % | 1731 |
| `md_gpu`, 1 CPU thread | 22.2 | 70.4 | +216 % | 4712 |
| `md_gpu`, 4 CPU threads | 22.4 | 40.7 | +82 % | 1786 |

## Droplet, 4000 atoms

| Engine | Without (µs) | With (µs) | Change | One sample (µs) |
|---|---:|---:|---:|---:|
| `cluster-f32`, 1 thread | 121.4 | 194.6 | +60 % | 6978 |
| `cluster-f32`, 4 threads | 56.2 | 94.6 | +68 % | 3710 |
| `cluster-f64`, 4 threads | 96.9 | 134.8 | +39 % | 3716 |
| `md_gpu`, 1 CPU thread | 21.9 | 94.5 | +332 % | 7069 |
| `md_gpu`, 4 CPU threads | 22.5 | 61.0 | +172 % | 3826 |

## Cylinder, 4000 atoms

| Engine | Without (µs) | With (µs) | Change | One sample (µs) |
|---|---:|---:|---:|---:|
| `cluster-f32`, 1 thread | 145.8 | 215.6 | +48 % | 6738 |
| `cluster-f32`, 4 threads | 65.5 | 99.0 | +51 % | 3242 |
| `cluster-f64`, 4 threads | 104.5 | 140.8 | +35 % | 3310 |
| `md_gpu`, 1 CPU thread | 22.2 | 92.1 | +315 % | 6836 |
| `md_gpu`, 4 CPU threads | 22.9 | 56.0 | +145 % | 3308 |

Cases: [`feature.json`](feature.json). Results: [`results/285.json`](results/285.json).
