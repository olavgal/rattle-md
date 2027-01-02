# Cost of each feature

Each folder has one feature, its cases, its results and a table. The tables below give the change of the time for each step. Two values are the smallest and the largest change of the cases.

## Core i5-12600K (commit `92787b1`)

| Feature | `cluster-f32`, 4 threads | `cluster-f64`, 4 threads | `md_gpu` |
|---|---:|---:|---:|
| [Many atom types](atom_types/) | +16 % to +35 % | +6.9 % to +7.9 % | – |
| [Constant pressure](barostat/) | +11 % to +44 % | +5.5 % to +28 % | – |
| [Bonds with a constant length](constraints/) | +19 % to +545 % | +13 % to +217 % | – |
| [Dihedral angles and 1-4 pairs](dihedrals/) | +32 % | +16 % | – |
| [Virtual sites](virtual_sites/) | +14 % to +103 % | +8.0 % to +86 % | – |

## Core Ultra 9 285, RTX 5070 (commit `a36938d`)

| Feature | `cluster-f32`, 4 threads | `cluster-f64`, 4 threads | `md_gpu` |
|---|---:|---:|---:|
| [Box with three different sides](box_with_three_sides/) | +1.0 % | −0.0 % | +19 % |
| [Reproducible parallel runs](deterministic/) | −1.0 % to +1.0 % | +1.1 % to +2.1 % | – |
| [LJ/spline potential](lj_spline/) | −16 % | −21 % | −22 % |
| [Positions in f64](mixed_precision/) | +1.9 % to +2.2 % | – | – |
| [Largest cluster and largest cavity](order_parameter/) | +25 % to +207 % | +15 % to +115 % | +19 % to +567 % |
| [Pressure tensor](pressure_tensor/) | +15 % to +29 % | +7.0 % to +21 % | +13 % to +14 % |
| [Profiles of density, temperature and pressure](profiles/) | +27 % to +50 % | +16 % to +31 % | +17 % to +35 % |
| [Surface waves](surface_waves/) | +2.5 % to +52 % | +2.4 % to +33 % | +0.2 % to +179 % |
| [Thermostat csvr](thermostat_csvr/) | +2.3 % to +2.7 % | −0.7 % to +2.0 % | +2.8 % to +5.8 % |
| [Trajectory](trajectory/) | +0.1 % to +1.8 % | +0.5 % to +3.9 % | +12 % to +13 % |
| [Two-stage integrator](two_stage_integrator/) | +65 % to +82 % | – | – |
| [Water models](water_models/) | −18 % to +14 % | −18 % to +8.1 % | −4.8 % to +4.0 % |
| [Chemical potential from test insertions](widom_insertion/) | +4.7 % to +25 % | +2.4 % to +17 % | +16 % to +18 % |

## Method

- **Method**: the runs with and without the feature alternate, and each time is the best of 5 runs. All other options have their default values.
- **Analysis**: the features with samples use one sample every 100 steps. `md_gpu` calculates the samples on the CPU, here with 4 threads, while the GPU continues with the subsequent steps. Thus the time for each step increases only by a part of the time of one sample.
- **Stops**: `md_gpu` stops for each sample and each frame, to copy the state. This takes approximately 0.3 ms, or 3 µs for each step here.
- **Inputs of `rattle`**: some features are only in the program `rattle`. Their cases use `inputs.json`, and the engines `cpu-f32` and `cpu-f64` are `cluster-f32` and `cluster-f64`.
- **Reproduction**: `run.py CONFIG.json NAME` measures, and `report.py NAME...` writes all README files here.
