# Water models

The time of SPC/E against a flexible model and a model with 4 sites, for 1000 molecules.

Time for each step on Core Ultra 9 285, RTX 5070, best of 5 runs (commit `a36938d`).

## SPC/Fw, flexible

| Engine | Without (µs) | With (µs) | Change |
|---|---:|---:|---:|
| `cluster-f32`, 1 thread | 1189 | 1055 | −11 % |
| `cluster-f32`, 4 threads | 399.4 | 329.0 | −18 % |
| `cluster-f64`, 4 threads | 790.0 | 650.7 | −18 % |
| `md_gpu`, 1 CPU thread | 50.3 | 47.9 | −4.8 % |

## TIP4P/2005, 4 sites

| Engine | Without (µs) | With (µs) | Change |
|---|---:|---:|---:|
| `cluster-f32`, 1 thread | 1189 | 1342 | +13 % |
| `cluster-f32`, 4 threads | 399.8 | 457.4 | +14 % |
| `cluster-f64`, 4 threads | 791.5 | 855.6 | +8.1 % |
| `md_gpu`, 1 CPU thread | 50.3 | 52.3 | +4.0 % |

Cases: [`feature.json`](feature.json). Results: [`results/285.json`](results/285.json).
