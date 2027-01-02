# Virtual sites

Sites without mass, for example the two sites of TIP5P out of the plane of the atoms. The other side is SPC/E, for 1000 molecules.

Time for each step on Core i5-12600K, best of 5 runs (commit `92787b1`).

## TIP5P, 5 sites

| Engine | Without (µs) | With (µs) | Change |
|---|---:|---:|---:|
| `cluster-f32`, 1 thread | 1051 | 1892 | +80 % |
| `cluster-f32`, 4 threads | 310.3 | 631.2 | +103 % |
| `cluster-f64`, 4 threads | 744.5 | 1388 | +86 % |

## TIP4P/2005, 4 sites

| Engine | Without (µs) | With (µs) | Change |
|---|---:|---:|---:|
| `cluster-f32`, 1 thread | 1047 | 1195 | +14 % |
| `cluster-f32`, 4 threads | 308.6 | 351.0 | +14 % |
| `cluster-f64`, 4 threads | 745.5 | 805.1 | +8.0 % |

- Site `M` of TIP4P/2005 is in the plane. SETTLE calculates its position together with the atoms.

Cases: [`feature.json`](feature.json). Results: [`results/12600K.json`](results/12600K.json).
