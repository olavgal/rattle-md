# Standard model library (`models/`)

This directory contains force-field and molecule definitions in standard GROMACS `.itp` format.
Each file is self-contained and can be loaded directly in `forcefield.include` inside a `rattle` simulation specification, or used unchanged with GROMACS.

## Water models (`real` units: `nm`, `ps`, `u`, `kJ/mol`, `e`, `K`, `bar`)

| File | Molecule | Sites | Constraints / Bonded | Notes |
| --- | --- | --- | --- | --- |
| [spce.itp](spce.itp) | `SOL` | 3 | Rigid `SETTLE` | Berendsen, Grigera, and Straatsma (1987) |
| [spc.itp](spc.itp) | `SOL` | 3 | Rigid `SETTLE` | Berendsen et al. (1981) |
| [tip3p.itp](tip3p.itp) | `SOL` | 3 | Rigid `SETTLE` | Jorgensen et al. (1983) |
| [spcfw.itp](spcfw.itp) | `SOL` | 3 | Harmonic bonds + angle | Wu, Tepper, and Voth (2006) |
| [spce_flex.itp](spce_flex.itp) | `SOL` | 3 | Harmonic bonds + angle | Flexible SPC/E |
| [tip3p_flex.itp](tip3p_flex.itp) | `SOL` | 3 | Harmonic bonds + angle | Flexible TIP3P |
| [tip4p2005.itp](tip4p2005.itp) | `SOL` | 4 | Rigid `SETTLE` + virtual site `M` | Abascal and Vega (2005) |
| [tip4pice.itp](tip4pice.itp) | `SOL` | 4 | Rigid `SETTLE` + virtual site `M` | Abascal et al. (2005) |
| [opc.itp](opc.itp) | `SOL` | 4 | Rigid `SETTLE` + virtual site `M` | Izadi, Anandakrishnan, and Onufriev (2014) |
| [tip5p.itp](tip5p.itp) | `SOL` | 5 | Rigid `SETTLE` + 2 virtual sites out of the plane (CPU engines) | Mahoney and Jorgensen (2000) |

## Molecules

| File | Molecule | Atoms | Constraints / Bonded | Notes |
| --- | --- | --- | --- | --- |
| [ethanol_opls.itp](ethanol_opls.itp) | `ETH` | 9 | Harmonic bonds and angles, dihedral angles, 1-4 pairs | OPLS-AA, Jorgensen, Maxwell, and Tirado-Rives (1996); `constraints = "h-bonds"` for a time step of 2 fs (CPU engines) |

## Ions and mixtures

| File | Molecules | Units | Notes |
| --- | --- | --- | --- |
| [madrid2019_nacl.itp](madrid2019_nacl.itp) | `NA`, `CL` | `real` | Zeron, Abascal, and Vega (2019); explicit `[ nonbond_params ]` with `tip4p2005.itp` |
| [ar_kr.itp](ar_kr.itp) | `Ar`, `Kr` | `real` | Noble-gas binary mixture (Argon and Krypton) |
| [lj.itp](lj.itp) | `LJ` | `lj` | Single-species reduced Lennard-Jones fluid (`sigma = 1`, `epsilon = 1`, `mass = 1`) |
| [kob_andersen.itp](kob_andersen.itp) | `A`, `B` | `lj` | Kob and Andersen (1995) 80:20 binary glass-former with non-additive `[ nonbond_params ]` |
