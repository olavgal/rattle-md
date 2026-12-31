# Cost of each feature

Each folder has one feature, its cases, its results and a table. The table below gives the change of the time for each step, on Core Ultra 9 285, RTX 5070 (commit `d0f13ab`). Two values are the smallest and the largest change of the cases.

| Feature | `cluster-f32`, 4 threads | `cluster-f64`, 4 threads | `md_gpu` |
|---|---:|---:|---:|
| [Box with three different sides](box_with_three_sides/) | +1.5 % | +1.1 % | +19 % |
| [Reproducible parallel runs](deterministic/) | −1.3 % to +1.2 % | +1.7 % to +2.0 % | – |
| [LJ/spline potential](lj_spline/) | −15 % | −21 % | −20 % |
| [Positions in f64](mixed_precision/) | −0.1 % to +3.6 % | – | – |
| [Largest cluster and largest cavity](order_parameter/) | +33 % to +210 % | +16 % to +113 % | +84 % to +521 % |
| [Pressure tensor](pressure_tensor/) | +28 % to +32 % | +18 % to +21 % | +109 % to +151 % |
| [Profiles of density, temperature and pressure](profiles/) | +26 % to +68 % | +14 % to +39 % | +82 % to +172 % |
| [Surface waves](surface_waves/) | +2.5 % to +248 % | +2.9 % to +178 % | +3.4 % to +398 % |
| [Thermostat csvr](thermostat_csvr/) | +2.1 % to +2.5 % | +0.6 % to +1.5 % | +2.2 % to +4.9 % |
| [Trajectory](trajectory/) | +1.3 % to +1.9 % | +1.4 % to +3.0 % | +2.5 % to +3.1 % |
| [Two-stage integrator](two_stage_integrator/) | +67 % to +82 % | – | – |
| [Water models](water_models/) | −18 % to +14 % | −17 % to +11 % | −5.7 % to +4.4 % |
| [Chemical potential from test insertions](widom_insertion/) | +5.9 % to +27 % | +4.2 % to +16 % | +7.9 % to +75 % |

- **Method**: the runs with and without the feature alternate, and each time is the best of 5 runs. All other options have their default values.
- **Analysis**: the features with samples use one sample every 100 steps. `md_gpu` calculates the samples on the CPU, here with 4 threads. For other intervals, use the time of one sample in the README of the feature.
- **Reproduction**: `run.py CONFIG.json NAME` measures, and `report.py NAME` writes all README files here.
