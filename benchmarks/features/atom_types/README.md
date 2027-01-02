# Many atom types

The time of LJ atoms with many types against one type. Each type has different LJ values, and the density stays the same.

Time for each step on Core i5-12600K, best of 5 runs (commit `92787b1`).

## LJ, 4000 atoms, 2 types

| Engine | Without (µs) | With (µs) | Change |
|---|---:|---:|---:|
| `cluster-f32`, 1 thread | 225.9 | 268.0 | +19 % |
| `cluster-f32`, 4 threads | 74.5 | 86.3 | +16 % |
| `cluster-f64`, 4 threads | 150.6 | 161.1 | +6.9 % |

## LJ, 4000 atoms, 16 types

| Engine | Without (µs) | With (µs) | Change |
|---|---:|---:|---:|
| `cluster-f32`, 1 thread | 225.8 | 317.4 | +41 % |
| `cluster-f32`, 4 threads | 74.2 | 99.9 | +35 % |
| `cluster-f64`, 4 threads | 151.6 | 163.5 | +7.9 % |

## LJ, 4000 atoms, 400 types

| Engine | Without (µs) | With (µs) | Change |
|---|---:|---:|---:|
| `cluster-f32`, 1 thread | 225.7 | 317.8 | +41 % |
| `cluster-f32`, 4 threads | 73.2 | 99.1 | +35 % |
| `cluster-f64`, 4 threads | 151.4 | 163.0 | +7.6 % |

Cases: [`feature.json`](feature.json). Results: [`results/12600K.json`](results/12600K.json).
