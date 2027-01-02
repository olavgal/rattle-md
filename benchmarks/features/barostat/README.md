# Constant pressure

`integrator.barostat` tries a different volume after each 25 or 100 steps. The two sides have the thermostat `csvr`.

Time for each step on Core i5-12600K, best of 5 runs (commit `92787b1`).

## SPC/E, 3000 atoms, each 25 steps

| Engine | Without (µs) | With (µs) | Change |
|---|---:|---:|---:|
| `cluster-f32`, 1 thread | 1046 | 1318 | +26 % |
| `cluster-f32`, 4 threads | 308.0 | 442.6 | +44 % |
| `cluster-f64`, 4 threads | 753.5 | 892.3 | +18 % |

## SPC/E, 3000 atoms, each 100 steps

| Engine | Without (µs) | With (µs) | Change |
|---|---:|---:|---:|
| `cluster-f32`, 1 thread | 1043 | 1106 | +6.1 % |
| `cluster-f32`, 4 threads | 307.4 | 340.6 | +11 % |
| `cluster-f64`, 4 threads | 740.8 | 781.6 | +5.5 % |

## SPC/E, 24 000 atoms, each 25 steps

| Engine | Without (µs) | With (µs) | Change |
|---|---:|---:|---:|
| `cluster-f32`, 1 thread | 8572 | 10685 | +25 % |
| `cluster-f32`, 4 threads | 2470 | 3400 | +38 % |
| `cluster-f64`, 4 threads | 5893 | 7553 | +28 % |

- Each move calculates the energy before and after the change of the volume. The pair lists usually stay the same.

Cases: [`feature.json`](feature.json). Results: [`results/12600K.json`](results/12600K.json).
