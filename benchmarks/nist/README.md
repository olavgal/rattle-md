# Comparison with the NIST reference simulations

The [NIST Standard Reference Simulation Website](https://www.nist.gov/node/432021) gives results of simulations with their errors. [`run.py`](run.py) repeats them with `md_gpu` (RTX 5070).

- **LJ**: the [Monte Carlo results](https://mmlapps.nist.gov/srs/LJ_PURE/mc.htm) at $`T^{\ast} = 0.85`$ and 0.90, with 500 atoms and a cutoff of 3.
- **SPC/E water**: the [molecular dynamics results](https://www.nist.gov/node/1233736) with LAMMPS at 300, 400 and 500 K, with a cutoff of 1 nm and a time step of 1 fs.

[`ci_nist_gate.py`](../../scripts/ci_nist_gate.py) also compares the energies and virials of single configurations with the [NIST values](https://www.nist.gov/node/430456) for all engines.

## LJ

All values contain the NIST corrections for pairs with a longer distance. The difference is in units of the total standard error.

| $`T^{\ast}`$ | $`\rho^{\ast}`$ | Pressure, rattle | NIST | Difference | Energy for each atom, rattle | NIST | Difference |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.85 | 0.776 | 0.0045 ± 0.0020 | 0.0068 ± 0.0018 | −0.9 | −5.5127 ± 0.0004 | −5.5121 ± 0.0005 | −1.1 |
| 0.85 | 0.780 | 0.0485 ± 0.0019 | 0.0479 ± 0.0032 | +0.2 | −5.5385 ± 0.0004 | −5.5386 ± 0.0007 | +0.1 |
| 0.85 | 0.820 | 0.5508 ± 0.0023 | 0.5535 ± 0.0041 | −0.6 | −5.7954 ± 0.0004 | −5.7947 ± 0.0006 | −0.9 |
| 0.85 | 0.860 | 1.2660 ± 0.0026 | 1.2660 ± 0.0136 | +0.0 | −6.0307 ± 0.0005 | −6.0305 ± 0.0024 | −0.1 |
| 0.85 | 0.900 | 2.2362 ± 0.0030 | 2.2314 ± 0.0272 | +0.2 | −6.2383 ± 0.0006 | −6.2391 ± 0.0053 | +0.2 |
| 0.90 | 0.776 | 0.2380 ± 0.0020 | 0.2406 ± 0.0027 | −0.7 | −5.4694 ± 0.0004 | −5.4689 ± 0.0004 | −0.9 |
| 0.90 | 0.780 | 0.2839 ± 0.0026 | 0.2785 ± 0.0030 | +1.4 | −5.4949 ± 0.0005 | −5.4956 ± 0.0008 | +0.8 |
| 0.90 | 0.820 | 0.8232 ± 0.0029 | 0.8239 ± 0.0029 | −0.2 | −5.7465 ± 0.0006 | −5.7456 ± 0.0008 | −0.9 |
| 0.90 | 0.860 | 1.5757 ± 0.0024 | 1.5781 ± 0.0033 | −0.6 | −5.9758 ± 0.0005 | −5.9753 ± 0.0006 | −0.7 |
| 0.90 | 0.900 | 2.5878 ± 0.0029 | 2.5848 ± 0.0095 | +0.3 | −6.1768 ± 0.0005 | −6.1773 ± 0.0016 | +0.3 |

For the 10 states, $`\chi^2`$ is 4 for the pressure and 5 for the energy.

**Two corrections are necessary for this comparison.** They change the pressure by up to 0.01, which is more than the errors. Without them, $`\chi^2`$ is 52 for the pressure.

1. The Monte Carlo runs use a potential that is not zero at the cutoff ($`u_c = -0.0055`$). In molecular dynamics, only the force has an effect, thus the potential is that with a shift to zero. The two give different probabilities for the configurations: each pair in the cutoff has the additional energy $`u_c`$. For a small $`u_c`$, the change of a mean value $`A`$ is $`-u_c\thinspace\mathrm{cov}(A, N_c) / k_BT`$, where $`N_c`$ is the number of pairs in the cutoff. `run.py` calculates it from the trajectory.
2. The total momentum of the simulation is zero. The kinetic part of the pressure is thus $`\rho k_BT (1 - 1/N)`$.

## SPC/E water

| T (K) | Density (kg/m³) | Pressure (atm), rattle | NIST | Difference | Energy (kcal/mol), rattle | NIST | Difference |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 300 | 1000 | 43 ± 6 | 43 ± 5 | +0.0 | −11.1643 ± 0.0024 | −11.1600 ± 0.0012 (\*) | −1.6 |
| 300 | 1005 | 162 ± 6 | 152 ± 6 | +1.2 | −11.1722 ± 0.0021 | −11.1700 ± 0.0017 | −0.8 |
| 400 | 950 | 518 ± 6 | 511 ± 2 | +1.1 | −9.8503 ± 0.0020 | −9.8470 ± 0.0004 | −1.6 |
| 400 | 990 | 1355 ± 5 | 1358 ± 4 | −0.4 | −9.9603 ± 0.0020 | −9.9570 ± 0.0009 | −1.5 |
| 400 | 995 | 1478 ± 5 | 1479 ± 2 | −0.1 | −9.9739 ± 0.0017 | −9.9690 ± 0.0008 | −2.6 |
| 400 | 1000 | 1600 ± 6 | 1599 ± 3 | +0.1 | −9.9873 ± 0.0019 | −9.9840 ± 0.0010 | −1.5 |
| 400 | 1005 | 1730 ± 6 | 1732 ± 4 | −0.4 | −9.9984 ± 0.0020 | −9.9940 ± 0.0008 | −2.1 |
| 500 | 800 | 62 ± 5 | 58 ± 3 | +0.6 | −8.3654 ± 0.0021 | −8.3620 ± 0.0007 | −1.6 |
| 500 | 850 | 549 ± 6 | 552 ± 3 | −0.4 | −8.5685 ± 0.0019 | −8.5650 ± 0.0009 | −1.7 |
| 500 | 900 | 1278 ± 5 | 1277 ± 3 | +0.2 | −8.7616 ± 0.0020 | −8.7580 ± 0.0009 | −1.6 |
| 500 | 950 | 2269 ± 6 | 2270 ± 3 | −0.1 | −8.9394 ± 0.0020 | −8.9340 ± 0.0005 | −2.7 |
| 500 | 990 | 3292 ± 6 | 3290 ± 3 | +0.3 | −9.0668 ± 0.0018 | −9.0640 ± 0.0005 | −1.5 |
| 500 | 995 | 3437 ± 7 | 3432 ± 4 | +0.7 | −9.0826 ± 0.0018 | −9.0780 ± 0.0010 | −2.2 |
| 500 | 1000 | 3576 ± 7 | 3586 ± 3 | −1.4 | −9.0972 ± 0.0020 | −9.0950 ± 0.0008 | −1.0 |
| 500 | 1005 | 3732 ± 6 | 3728 ± 3 | +0.5 | −9.1119 ± 0.0020 | −9.1080 ± 0.0008 | −1.8 |

(\*) The NIST page gives −16.74 kcal/mol for this state, and −11.17 for 1005 kg/m³. The NIST runs have 1500 molecules, and −16.74 is equal to the total energy divided by 1000. The table contains the energy divided by 1500.

- **Pressure**: all values agree ($`\chi^2`$ is 6 for 15 states).
- **Energy**: the energies of rattle are lower for all states, by 0.0037 kcal/mol in the mean (0.04 %). **We do not know the full cause.** The temperature is one part: rattle uses the mean kinetic energy of the two adjacent half steps, and LAMMPS uses the velocities at the full step. With `--kinetic full`, which is the method of LAMMPS, the energies of rattle are 0.0028 kcal/mol higher than those of NIST. But then the pressures are also higher, by 13 atm in the mean ($`\chi^2`$ is 54).

We measured other possible causes for 1728 molecules at approximately 300 and 500 K, with the settings of the [NIST input file](https://github.com/dwsideriusNIST/LAMMPS_Examples). None of them is sufficient:

| Possible cause | Effect on the energy (kcal/mol) |
|---|---:|
| The PME grid of rattle (the default and an almost exact sum) | −0.0002 and −0.0003 |
| PPPM of LAMMPS with `1.0e-4`: the error for the same configurations | 0.0000 ± 0.0001 |
| The same error changes the probability of the configurations | −0.0002 ± 0.0004 |
| SHAKE of LAMMPS with `0.0001`: the mean bond is 2 × 10<sup>−7</sup> too long | less than 0.0001 |

Near 300 K, the two programs have the same difference between the temperatures at half steps and at the full step: 0.56 K in LAMMPS, and 0.55 K in rattle.

Data: [`results/5070.json`](results/5070.json).
