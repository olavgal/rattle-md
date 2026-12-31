# Pressure tensor

`--pressure-tensor` with a sample every 100 steps.

Time for each step on Core Ultra 9 285, RTX 5070, best of 5 runs (commit `d0f13ab`).

## LJ, 4000 atoms

| Engine | Without (µs) | With (µs) | Change | One sample (µs) |
|---|---:|---:|---:|---:|
| `cluster-f32`, 1 thread | 239.3 | 353.4 | +48 % | 10092 |
| `cluster-f32`, 4 threads | 93.8 | 123.7 | +32 % | 2977 |
| `cluster-f64`, 4 threads | 156.0 | 189.4 | +21 % | 2985 |
| `md_gpu`, 1 CPU thread | 29.4 | 139.5 | +375 % | 10121 |
| `md_gpu`, 4 CPU threads | 30.3 | 63.5 | +109 % | 3252 |

## SPC/E, 3000 atoms

| Engine | Without (µs) | With (µs) | Change | One sample (µs) |
|---|---:|---:|---:|---:|
| `cluster-f32`, 1 thread | 1194 | 1640 | +37 % | 26056 |
| `cluster-f32`, 4 threads | 400.3 | 514.0 | +28 % | 8825 |
| `cluster-f64`, 4 threads | 781.9 | 924.5 | +18 % | 8089 |
| `md_gpu`, 1 CPU thread | 57.0 | 373.6 | +556 % | 26280 |
| `md_gpu`, 4 CPU threads | 58.1 | 146.0 | +151 % | 8123 |

Cases: [`feature.json`](feature.json). Results: [`results/285.json`](results/285.json).
