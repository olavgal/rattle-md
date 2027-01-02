# Bonds with a constant length

`forcefield.constraints` or `[ constraints ]` hold the lengths of bonds with SHAKE and RATTLE.

Time for each step on Core i5-12600K, best of 5 runs (commit `92787b1`).

## Ethanol (OPLS-AA), 9000 atoms, `h-bonds`

| Engine | Without (µs) | With (µs) | Change |
|---|---:|---:|---:|
| `cluster-f32`, 1 thread | 6232 | 6750 | +8.3 % |
| `cluster-f32`, 4 threads | 1766 | 2099 | +19 % |
| `cluster-f64`, 4 threads | 3313 | 3731 | +13 % |

## Ethanol (OPLS-AA), 9000 atoms, `all-bonds`

| Engine | Without (µs) | With (µs) | Change |
|---|---:|---:|---:|
| `cluster-f32`, 1 thread | 6203 | 7308 | +18 % |
| `cluster-f32`, 4 threads | 1766 | 2555 | +45 % |
| `cluster-f64`, 4 threads | 3306 | 4145 | +25 % |

## SPC/E, 3000 atoms, three constraints and not SETTLE

| Engine | Without (µs) | With (µs) | Change |
|---|---:|---:|---:|
| `cluster-f32`, 1 thread | 1045 | 4323 | +314 % |
| `cluster-f32`, 4 threads | 309.2 | 1993 | +545 % |
| `cluster-f64`, 4 threads | 748.9 | 2372 | +217 % |

- The two sides have the same time step. But with `h-bonds`, a time step of 2 fs is possible, and flexible bonds of hydrogen need 0.5 fs. Thus a simulation of the same time has one quarter of the steps.
- `rattle` uses SETTLE for a molecule with `[ settles ]`. It is faster than three constraints.

Cases: [`feature.json`](feature.json). Results: [`results/12600K.json`](results/12600K.json).
