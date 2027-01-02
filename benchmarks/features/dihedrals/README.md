# Dihedral angles and 1-4 pairs

The time of `[ dihedrals ]` and `[ pairs ]` in a liquid of ethanol. Without them, the other forces are the same.

Time for each step on Core i5-12600K, best of 5 runs (commit `92787b1`).

## Ethanol (OPLS-AA), 9000 atoms, 12 dihedral angles and 12 pairs in each molecule

| Engine | Without (µs) | With (µs) | Change |
|---|---:|---:|---:|
| `cluster-f32`, 1 thread | 4825 | 6187 | +28 % |
| `cluster-f32`, 4 threads | 1344 | 1769 | +32 % |
| `cluster-f64`, 4 threads | 2855 | 3311 | +16 % |

Cases: [`feature.json`](feature.json). Results: [`results/12600K.json`](results/12600K.json).
