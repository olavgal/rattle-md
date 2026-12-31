# Water models

The time of SPC/E against a flexible model and a model with 4 sites, for 1000 molecules.

Time for each step on Core Ultra 9 285, RTX 5070, best of 5 runs (commit `d0f13ab`).

## SPC/Fw, flexible

| Engine | Without (µs) | With (µs) | Change |
|---|---:|---:|---:|
| `cluster-f32`, 1 thread | 1189 | 1056 | −11 % |
| `cluster-f32`, 4 threads | 400.1 | 329.7 | −18 % |
| `cluster-f64`, 4 threads | 783.0 | 649.7 | −17 % |
| `md_gpu`, 1 CPU thread | 57.1 | 53.8 | −5.7 % |

## TIP4P/2005, 4 sites

| Engine | Without (µs) | With (µs) | Change |
|---|---:|---:|---:|
| `cluster-f32`, 1 thread | 1193 | 1334 | +12 % |
| `cluster-f32`, 4 threads | 399.9 | 455.2 | +14 % |
| `cluster-f64`, 4 threads | 780.3 | 864.3 | +11 % |
| `md_gpu`, 1 CPU thread | 56.9 | 59.4 | +4.4 % |

Cases: [`feature.json`](feature.json). Results: [`results/285.json`](results/285.json).
