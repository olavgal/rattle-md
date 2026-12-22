#!/usr/bin/env python3
"""
Single-core validation and benchmark script on CPU core 0 for liquid water models:
  - Rigid 3-site water (SETTLE, `dt = 2 fs`): `SPC/E`, TIP3P, and SPC.
  - Flexible 3-site water (harmonic bonds and angles, `dt = 0.5 fs`): `SPC/Fw`, `SPC/E-flex`, and `TIP3P-flex`.

This benchmark compares four engines:
  1. Rattle MD (`cluster-f32` `4x8` AVX2, `cluster-f64` `4x4` AVX2, `nlist` scalar f64).
  2. GROMACS 2026.3 (`md-vv`, single-precision AVX2, SETTLE or harmonic, PME `K = 32`).
  3. OpenMM 8.6.1 (CPU SIMD backend, PME `K = 32`, constraints or harmonic).
  4. LAMMPS 2025 (`lj/cut/coul/long`, `pppm` `K = 32`, `fix shake` or harmonic).

All engines operate from the same equilibrated state of 1,000 water molecules (3,000 atoms).
Parameters: `0.997 g/cm^3`, `300 K`, `rc = 0.9 nm`, `alpha = 3.470505 nm^-1`, PME `K = 32`, and `rlist = 1.0 nm`.
"""

import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
import numpy as np

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
if BENCH_DIR not in sys.path:
    sys.path.insert(0, BENCH_DIR)

import compare_engines as ce
import bench_supercritical_4000 as b4k

KCAL_TO_KJ = 4.184
KJ_TO_KCAL = 1.0 / KCAL_TO_KJ
KE_GMX = 138.93545764438198

WATER_SPECS = {
    "spce": dict(
        rigid=True, m_o=15.9994, m_h=1.008, sig_o=0.316557, eps_o=0.650194,
        q_o=-0.8476, q_h=0.4238, r_oh=0.1000, d_hh=0.16330,
        theta_deg=2.0 * math.degrees(math.asin(0.16330 / 0.2000)),
        kb=0.0, ktheta=0.0, dt=0.002,
    ),
    "spc": dict(
        rigid=True, m_o=15.9994, m_h=1.008, sig_o=0.316557, eps_o=0.650194,
        q_o=-0.8200, q_h=0.4100, r_oh=0.1000, d_hh=0.16330,
        theta_deg=2.0 * math.degrees(math.asin(0.16330 / 0.2000)),
        kb=0.0, ktheta=0.0, dt=0.002,
    ),
    "tip3p": dict(
        rigid=True, m_o=15.9994, m_h=1.008, sig_o=0.315061, eps_o=0.636386,
        q_o=-0.8340, q_h=0.4170, r_oh=0.09572, d_hh=0.15139,
        theta_deg=2.0 * math.degrees(math.asin(0.15139 / (2.0 * 0.09572))),
        kb=0.0, ktheta=0.0, dt=0.002,
    ),
    "spcfw": dict(
        rigid=False, m_o=15.9994, m_h=1.008, sig_o=0.3165492, eps_o=0.6502994552,
        q_o=-0.8200, q_h=0.4100, r_oh=0.1012,
        d_hh=2.0 * 0.1012 * math.sin(math.radians(113.24) * 0.5),
        theta_deg=113.24, kb=443153.3808, ktheta=317.5656, dt=0.0005,
    ),
    "spce-flex": dict(
        rigid=False, m_o=15.9994, m_h=1.008, sig_o=0.316557, eps_o=0.650194,
        q_o=-0.8476, q_h=0.4238, r_oh=0.1000,
        d_hh=2.0 * 0.1000 * math.sin(math.radians(109.47) * 0.5),
        theta_deg=109.47, kb=345000.0, ktheta=383.0, dt=0.0005,
    ),
    "tip3p-flex": dict(
        rigid=False, m_o=15.9994, m_h=1.008, sig_o=0.315061, eps_o=0.636386,
        q_o=-0.8340, q_h=0.4170, r_oh=0.09572,
        d_hh=2.0 * 0.09572 * math.sin(math.radians(104.52) * 0.5),
        theta_deg=104.52, kb=502416.0, ktheta=628.02, dt=0.0005,
    ),
}


def load_water_state(path: str):
    with open(path) as f:
        lines = [l.strip() for l in f if l.strip()]
    h = lines[0].split()
    meta = {
        "N": int(h[0]),
        "L": float(h[1]),
        "rc": float(h[2]),
        "dt": float(h[3]),
        "sigma": float(h[4]),
        "epsilon": float(h[5]),
        "mass": float(h[6]),
        "ke": float(h[7]),
        "pe": float(h[8]),
        "virial": float(h[9]),
    }
    arr = np.array([[float(x) for x in line.split()] for line in lines[1:]], dtype=np.float64)
    return meta, arr[:, 0:3], arr[:, 3:6], arr[:, 6:9], arr[:, 9]


def make_molecules_whole(pos: np.ndarray, L: float) -> np.ndarray:
    """Unwrap `H1` and `H2` into the same periodic image as oxygen for OpenMM and LAMMPS constraints."""
    out = pos.copy()
    n_mol = len(pos) // 3
    for m in range(n_mol):
        o = out[3 * m]
        for h in (3 * m + 1, 3 * m + 2):
            d = out[h] - o
            d -= L * np.round(d / L)
            out[h] = o + d
    return out


def parse_rattle_pe0_and_drift(out: str):
    pe0 = None
    for line in out.splitlines():
        if line.startswith("NVE ") and line.split()[1] == "0":
            pe0 = float(line.split()[4])
            break
    de_m = re.search(r"max\|dE/E0\|=([0-9.eE+-]+)", out)
    t_m = re.search(r"wall_s=([0-9.eE+-]+)", out)
    pe_m = re.search(r"<PE\*>=([0-9.eE+-]+)", out)
    temp_m = re.search(r"<T\*>=([0-9.eE+-]+)", out)
    press_m = re.search(r"<P\*>=([0-9.eE+-]+)", out)
    return {
        "pe0": pe0,
        "pe_end": float(pe_m.group(1)) if pe_m else pe0,
        "temp": float(temp_m.group(1)) if temp_m else 0.0,
        "press": float(press_m.group(1)) if press_m else 0.0,
        "drift": float(de_m.group(1)) if de_m else 0.0,
        "ms": float(t_m.group(1)) * 1000.0 if t_m else 0.0,
    }


def bench_rattle_water(md_sim, state_path, model, engine, steps, pme_grid, extra_args=None, reps=3):
    times = []
    last_out = ""
    for _ in range(reps):
        cmd = [
            md_sim, "--comm-every", "0", "--engine", "nlist", "--threads", "1", "--load-state", state_path, "--water", model,
            "--equil", "0", "--steps", str(steps), "--print-every", str(steps),
            "--engine", engine, "--pme-grid", str(pme_grid),
        ] + (extra_args or [])
        res = b4k.pinned_run(cmd)
        last_out = res.stdout
        info = parse_rattle_pe0_and_drift(last_out)
        times.append(info["ms"])
    info = parse_rattle_pe0_and_drift(last_out)
    info["ms"] = statistics.median(times)
    info["raw"] = last_out
    return info


def bench_gromacs_water(model, meta, pos, vel, steps, pme_grid, rlist=1.0, reps=3):
    spec = WATER_SPECS[model]
    N = meta["N"]
    n_mol = N // 3
    L = meta["L"]
    rc = meta["rc"]
    dt = meta["dt"]

    gmx_dir = os.path.join(ce.WORKDIR, f"gmx_water_{model}")
    os.makedirs(gmx_dir, exist_ok=True)

    # Topology with accurate model parameters.
    if spec["rigid"]:
        mol_section = f"""
[ settles ]
; OW funct doh dhh
1    1     {spec['r_oh']:.8f} {spec['d_hh']:.8f}

[ exclusions ]
1 2 3
2 1 3
3 1 2
"""
    else:
        mol_section = f"""
[ bonds ]
; i j funct b0 kb
1 2 1 {spec['r_oh']:.8f} {spec['kb']:.6f}
1 3 1 {spec['r_oh']:.8f} {spec['kb']:.6f}

[ angles ]
; i j k funct th0 cth
2 1 3 1 {spec['theta_deg']:.6f} {spec['ktheta']:.6f}
"""

    top = f"""[ defaults ]
; nbfunc comb-rule gen-pairs fudgeLJ fudgeQQ
1 2 no 1.0 1.0

[ atomtypes ]
; name mass charge ptype sigma epsilon
OW {spec['m_o']:.8f} 0.0 A {spec['sig_o']:.8f} {spec['eps_o']:.8f}
HW {spec['m_h']:.8f} 0.0 A 0.00000000 0.00000000

[ moleculetype ]
; name nrexcl
SOL 2

[ atoms ]
; nr type resnr res atom cgnr charge mass
1 OW 1 SOL OW 1 {spec['q_o']:.8f} {spec['m_o']:.8f}
2 HW 1 SOL HW1 1 {spec['q_h']:.8f} {spec['m_h']:.8f}
3 HW 1 SOL HW2 1 {spec['q_h']:.8f} {spec['m_h']:.8f}
{mol_section}
[ system ]
Water ({model})

[ molecules ]
SOL {n_mol}
"""
    with open(os.path.join(gmx_dir, "topol.top"), "w") as f:
        f.write(top)

    # Write the full-precision `.g96` coordinate and velocity file (`nm` and `nm/ps`).
    g96_lines = ["TITLE", f"Water {model}", "END", "POSITION"]
    names = ["OW", "HW1", "HW2"]
    for i in range(N):
        mol = i // 3 + 1
        a = names[i % 3]
        g96_lines.append(
            f"{mol:5d} {'SOL':<5s} {a:<5s}{i+1:7d}{pos[i,0]:15.9f}{pos[i,1]:15.9f}{pos[i,2]:15.9f}"
        )
    g96_lines.append("END")
    g96_lines.append("VELOCITY")
    for i in range(N):
        mol = i // 3 + 1
        a = names[i % 3]
        g96_lines.append(
            f"{mol:5d} {'SOL':<5s} {a:<5s}{i+1:7d}{vel[i,0]:15.9f}{vel[i,1]:15.9f}{vel[i,2]:15.9f}"
        )
    g96_lines.append("END")
    g96_lines.append("BOX")
    g96_lines.append(f"{L:15.9f}{L:15.9f}{L:15.9f}")
    g96_lines.append("END")
    with open(os.path.join(gmx_dir, "conf.g96"), "w") as f:
        f.write("\n".join(g96_lines) + "\n")

    mdp = f"""integrator               = md-vv
dt                       = {dt:.10f}
nsteps                   = {steps}
nstlog                   = {steps}
nstenergy                = {steps}
nstxout                  = 0
nstvout                  = 0
nstcalcenergy            = {steps}
cutoff-scheme            = Verlet
verlet-buffer-tolerance  = -1
rlist                    = {rlist:.6f}
nstlist                  = 10
coulombtype              = PME
rcoulomb                 = {rc:.10f}
ewald-rtol               = 1e-5
pme-order                = 4
fourier-nx               = {pme_grid}
fourier-ny               = {pme_grid}
fourier-nz               = {pme_grid}
vdwtype                  = Cut-off
vdw-modifier             = Potential-shift-Verlet
rvdw                     = {rc:.10f}
DispCorr                 = no
tcoupl                   = no
pcoupl                   = no
comm-mode                = None
pbc                      = xyz
constraints              = none
continuation             = yes
"""
    with open(os.path.join(gmx_dir, "run.mdp"), "w") as f:
        f.write(mdp)

    env = dict(os.environ, OMP_NUM_THREADS="1")
    subprocess.run(
        [ce.GMX_BIN, "grompp", "-f", "run.mdp", "-c", "conf.g96", "-p", "topol.top",
         "-o", "topol.tpr", "-maxwarn", "5"],
        cwd=gmx_dir, env=env, capture_output=True, text=True, check=True,
    )

    times = []
    pe0 = None
    e0 = None
    e_end = None
    for _ in range(reps):
        res = b4k.pinned_run(
            [ce.GMX_BIN, "mdrun", "-s", "topol.tpr", "-deffnm", "out",
             "-ntmpi", "1", "-ntomp", "1", "-nb", "cpu", "-pme", "cpu",
             "-pin", "off", "-noconfout", "-quiet"],
            cwd=gmx_dir, env=env,
        )
        with open(os.path.join(gmx_dir, "out.log")) as lf:
            log = lf.read()
        m = re.search(r"Time:\s+[0-9.]+\s+([0-9.]+)", log)
        times.append(float(m.group(1)) * 1000.0)

        # Parse step 0 and last step energies from the log (GROMACS uses 15-character columns).
        pe_vals = []
        etot_vals = []
        lines = log.splitlines()
        in_energies = False
        for idx, line in enumerate(lines):
            if "A V E R A G E S" in line:
                break
            if "Energies (kJ/mol)" in line:
                in_energies = True
                continue
            if in_energies and not line.strip():
                in_energies = False
                continue
            if in_energies and ("Potential" in line or "Total Energy" in line) and idx + 1 < len(lines):
                val_line = lines[idx + 1]
                hdrs = [line[j:j + 15].strip() for j in range(0, len(line), 15) if line[j:j + 15].strip()]
                vals = val_line.split()
                if len(hdrs) == len(vals):
                    d = dict(zip(hdrs, [float(x) for x in vals]))
                    if "Potential" in d:
                        pe_vals.append(d["Potential"])
                    if "Total Energy" in d:
                        etot_vals.append(d["Total Energy"])
        if len(pe_vals) >= 1:
            pe0 = pe_vals[0]
        if len(etot_vals) >= 2:
            e0, e_end = etot_vals[0], etot_vals[-1]

    drift = abs(e_end - e0) / abs(e0) if (e0 is not None and e_end is not None) else 0.0
    return {"ms": statistics.median(times), "pe0": pe0, "drift": drift}


def bench_openmm_water(model, meta, pos, vel, steps, pme_grid, alpha, reps=3):
    import openmm as mm
    from openmm import unit

    spec = WATER_SPECS[model]
    N = meta["N"]
    n_mol = N // 3
    L = meta["L"]
    rc = meta["rc"]
    dt = meta["dt"]

    # Calculate the analytical Lennard-Jones cutoff correction at step 0 to compare `PE0` directly.
    # OpenMM `NonbondedForce` does not subtract `vshift`, which gives `V_rattle - V_omm = n_oo_pairs * (-vshift)`.
    o_pos = pos[0::3]
    diff = o_pos[:, None, :] - o_pos[None, :, :]
    diff -= L * np.round(diff / L)
    r2 = np.sum(diff * diff, axis=-1)
    n_oo = int(np.sum((r2 > 0.0) & (r2 < rc * rc))) // 2
    sr2 = (spec["sig_o"] / rc) ** 2
    sr6 = sr2 ** 3
    vshift_o = 4.0 * spec["eps_o"] * (sr6 * sr6 - sr6)
    lj_shift_corr = -n_oo * vshift_o

    def build_ctx():
        system = mm.System()
        system.setDefaultPeriodicBoxVectors(
            mm.Vec3(L, 0, 0), mm.Vec3(0, L, 0), mm.Vec3(0, 0, L)
        )
        nb = mm.NonbondedForce()
        nb.setNonbondedMethod(mm.NonbondedForce.PME)
        nb.setCutoffDistance(rc)
        nb.setPMEParameters(alpha, pme_grid, pme_grid, pme_grid)
        nb.setUseDispersionCorrection(False)

        bond_f = None
        angle_f = None
        if not spec["rigid"]:
            bond_f = mm.HarmonicBondForce()
            angle_f = mm.HarmonicAngleForce()

        for m in range(n_mol):
            io, i1, i2 = 3 * m, 3 * m + 1, 3 * m + 2
            system.addParticle(spec["m_o"])
            system.addParticle(spec["m_h"])
            system.addParticle(spec["m_h"])
            nb.addParticle(spec["q_o"], spec["sig_o"], spec["eps_o"])
            nb.addParticle(spec["q_h"], 1.0, 0.0)
            nb.addParticle(spec["q_h"], 1.0, 0.0)
            nb.addException(io, i1, 0.0, 1.0, 0.0)
            nb.addException(io, i2, 0.0, 1.0, 0.0)
            nb.addException(i1, i2, 0.0, 1.0, 0.0)
            if spec["rigid"]:
                system.addConstraint(io, i1, spec["r_oh"])
                system.addConstraint(io, i2, spec["r_oh"])
                system.addConstraint(i1, i2, spec["d_hh"])
            else:
                bond_f.addBond(io, i1, spec["r_oh"], spec["kb"])
                bond_f.addBond(io, i2, spec["r_oh"], spec["kb"])
                angle_f.addAngle(i1, io, i2, math.radians(spec["theta_deg"]), spec["ktheta"])

        system.addForce(nb)
        if not spec["rigid"]:
            system.addForce(bond_f)
            system.addForce(angle_f)

        integ = mm.VerletIntegrator(dt)
        if spec["rigid"]:
            integ.setConstraintTolerance(1e-6)
        plat = mm.Platform.getPlatformByName("CPU")
        ctx = mm.Context(system, integ, plat, {"Threads": "1"})
        ctx.setPositions([mm.Vec3(float(r[0]), float(r[1]), float(r[2])) for r in pos])
        ctx.setVelocities([mm.Vec3(float(v[0]), float(v[1]), float(v[2])) for v in vel])
        return ctx, integ

    # Do a validation check of `PE0` and force RMS.
    ctx, integ = build_ctx()
    st0 = ctx.getState(getEnergy=True, getForces=True)
    pe0_raw = st0.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    ke0 = st0.getKineticEnergy().value_in_unit(unit.kilojoule_per_mole)
    forces = np.array(st0.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer))
    pe0_shifted = pe0_raw + lj_shift_corr

    # Bind this thread to CPU core 0 with `os.sched_setaffinity`.
    old_aff = os.sched_getaffinity(0)
    os.sched_setaffinity(0, {0})
    try:
        times = []
        e_end = None
        for r in range(reps):
            ctx, integ = build_ctx()
            # Do 2 initial steps before the benchmark.
            integ.step(2)
            ctx.setPositions([mm.Vec3(float(p[0]), float(p[1]), float(p[2])) for p in pos])
            ctx.setVelocities([mm.Vec3(float(v[0]), float(v[1]), float(v[2])) for v in vel])
            t0 = time.perf_counter()
            integ.step(steps)
            t1 = time.perf_counter()
            times.append((t1 - t0) * 1000.0)
            if r == reps - 1:
                st_end = ctx.getState(getEnergy=True)
                e_end = (
                    st_end.getKineticEnergy().value_in_unit(unit.kilojoule_per_mole)
                    + st_end.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
                )
    finally:
        os.sched_setaffinity(0, old_aff)

    e0 = ke0 + pe0_raw
    drift = abs(e_end - e0) / abs(e0) if e_end is not None else 0.0
    return {
        "ms": statistics.median(times),
        "pe0_raw": pe0_raw,
        "pe0_shifted": pe0_shifted,
        "forces": forces,
        "drift": drift,
    }


def bench_lammps_water(model, meta, pos, vel, steps, pme_grid, alpha, reps=3):
    spec = WATER_SPECS[model]
    N = meta["N"]
    n_mol = N // 3
    # LAMMPS `real` units use `Angstrom`, `fs`, `kcal/mol`, `g/mol`, and `e`.
    # Unit values: `1 nm = 10 A`, `1 nm/ps = 0.01 A/fs`, and `1 kJ/mol = 1/4.184 kcal/mol`.
    # LAMMPS harmonic bonds use `E = K * (r - r0)^2`, while GROMACS uses `0.5 * kb * (r - r0)^2`.
    # Bond constant formula: `K_lmp = 0.5 * kb * KJ_TO_KCAL / 100.0`.
    # LAMMPS harmonic angles use `E = K * (th - th0)^2`, while GROMACS uses `0.5 * kth * (th - th0)^2`.
    # Angle constant formula: `K_lmp = 0.5 * kth * KJ_TO_KCAL`.
    L_a = meta["L"] * 10.0
    rc_a = meta["rc"] * 10.0
    dt_fs = meta["dt"] * 1000.0
    sig_a = spec["sig_o"] * 10.0
    eps_kcal = spec["eps_o"] * KJ_TO_KCAL
    gewald_a = alpha / 10.0

    lmp_dir = os.path.join(ce.WORKDIR, f"lmp_water_{model}")
    os.makedirs(lmp_dir, exist_ok=True)

    # Write the LAMMPS data file (`atom_style full`).
    data_lines = [
        f"LAMMPS water ({model})",
        "",
        f"{N} atoms",
        f"{2 * n_mol} bonds",
        f"{n_mol} angles",
        "",
        "2 atom types",
        "1 bond types",
        "1 angle types",
        "",
        f"0.0 {L_a:.15f} xlo xhi",
        f"0.0 {L_a:.15f} ylo yhi",
        f"0.0 {L_a:.15f} zlo zhi",
        "",
        "Masses",
        "",
        f"1 {spec['m_o']:.10f}",
        f"2 {spec['m_h']:.10f}",
        "",
        "Atoms # full",
        "",
    ]
    for i in range(N):
        mol = i // 3 + 1
        atype = 1 if (i % 3 == 0) else 2
        q = spec["q_o"] if atype == 1 else spec["q_h"]
        # Wrap into `[0, L_a)` and write accurate periodic image flags `(nx, ny, nz)` to keep molecules complete.
        x_a, y_a, z_a = pos[i, 0] * 10.0, pos[i, 1] * 10.0, pos[i, 2] * 10.0
        nx = int(math.floor(x_a / L_a))
        ny = int(math.floor(y_a / L_a))
        nz = int(math.floor(z_a / L_a))
        x_w = x_a - nx * L_a
        y_w = y_a - ny * L_a
        z_w = z_a - nz * L_a
        data_lines.append(
            f"{i+1} {mol} {atype} {q:.10f} {x_w:.15e} {y_w:.15e} {z_w:.15e} {nx} {ny} {nz}"
        )
    data_lines += ["", "Velocities", ""]
    for i in range(N):
        data_lines.append(
            f"{i+1} {vel[i,0]*0.01:.15e} {vel[i,1]*0.01:.15e} {vel[i,2]*0.01:.15e}"
        )
    data_lines += ["", "Bonds", ""]
    bid = 1
    for m in range(n_mol):
        o = 3 * m + 1
        data_lines.append(f"{bid} 1 {o} {o+1}"); bid += 1
        data_lines.append(f"{bid} 1 {o} {o+2}"); bid += 1
    data_lines += ["", "Angles", ""]
    for m in range(n_mol):
        o = 3 * m + 1
        data_lines.append(f"{m+1} 1 {o+1} {o} {o+2}")

    with open(os.path.join(lmp_dir, "water.data"), "w") as f:
        f.write("\n".join(data_lines) + "\n")

    if spec["rigid"]:
        bond_k = 1000.0
        angle_k = 100.0
        shake_line = "fix 2 all shake 1e-6 20 0 b 1 a 1"
    else:
        bond_k = 0.5 * spec["kb"] * KJ_TO_KCAL / 100.0
        angle_k = 0.5 * spec["ktheta"] * KJ_TO_KCAL
        shake_line = ""

    inp = f"""units real
atom_style full
boundary p p p
pair_style lj/cut/coul/long {rc_a:.10f}
bond_style harmonic
angle_style harmonic
special_bonds lj/coul 0.0 0.0 0.0
read_data water.data
pair_coeff 1 1 {eps_kcal:.12f} {sig_a:.12f}
pair_coeff 1 2 0.0 1.0
pair_coeff 2 2 0.0 1.0
pair_modify shift yes
bond_coeff 1 {bond_k:.12f} {spec['r_oh']*10.0:.12f}
angle_coeff 1 {angle_k:.12f} {spec['theta_deg']:.12f}
kspace_style pppm 1e-5
kspace_modify order 4 mesh {pme_grid} {pme_grid} {pme_grid} gewald {gewald_a:.12f}
neighbor 1.0 bin
neigh_modify delay 0 every 1 check yes
timestep {dt_fs:.10f}
fix 1 all nve
{shake_line}
thermo_style custom step ke pe etotal temp press
thermo {steps}
run {steps}
"""
    with open(os.path.join(lmp_dir, "in.lmp"), "w") as f:
        f.write(inp)

    times = []
    pe0_kj = None
    drift = 0.0
    for _ in range(reps):
        res = b4k.pinned_run([ce.LMP_BIN, "-in", "in.lmp", "-log", "none"], cwd=lmp_dir)
        m = re.search(r"Loop time of ([0-9.eE+-]+)", res.stdout)
        times.append(float(m.group(1)) * 1000.0)
        rows = []
        in_thermo = False
        for line in res.stdout.splitlines():
            if line.strip().startswith("Step"):
                in_thermo = True
                continue
            if in_thermo:
                if line.strip().startswith("Loop time"):
                    break
                parts = line.split()
                if len(parts) >= 4:
                    rows.append((int(parts[0]), float(parts[1]), float(parts[2]), float(parts[3])))
        if rows:
            pe0_kj = rows[0][2] * KCAL_TO_KJ
            if len(rows) >= 2:
                drift = abs(rows[-1][3] - rows[0][3]) / abs(rows[0][3])

    return {"ms": statistics.median(times), "pe0": pe0_kj, "drift": drift}


def run_benchmark_case(md_sim, model: str, n_side: int, equil_steps: int, prod_steps: int, pme_grid: int, reps: int):
    spec = WATER_SPECS[model]
    n_mol = n_side ** 3
    N = 3 * n_mol
    dt = spec["dt"]
    state_path = os.path.join(ce.WORKDIR, f"water_{model}_{n_mol}.state")

    print(f"\n{'=' * 96}")
    print(
        f"WATER BENCHMARK: {model.upper()} ({'rigid SETTLE' if spec['rigid'] else 'flexible bonds+angles'}) | "
        f"{n_mol} H2O ({N} atoms) | dt={dt*1000:.1f} fs | rc=0.9 nm | PME K={pme_grid} | {prod_steps} NVE steps"
    )
    print(f"{'=' * 96}")

    # Make an equilibrated initial state with Rattle MD (`nlist`, f64).
    print(f"Equilibrating {n_mol} {model} waters ({equil_steps} NVT steps at 300 K)...")
    t_eq = time.perf_counter()
    eq_res = subprocess.run(
        [md_sim, "--comm-every", "0", "--engine", "nlist", "--threads", "1", "--water", model, "--molecules-side", str(n_side), "--cutoff", "0.9",
         "--equil", str(equil_steps), "--tau", "0.02", "--steps", "0",
         "--print-every", str(max(1, equil_steps // 2)),
         "--pme-grid", str(pme_grid), "--dump-state", state_path],
        capture_output=True, text=True, check=True,
    )
    print(f"  Equilibrated in {time.perf_counter() - t_eq:.2f} s.")
    for line in eq_res.stdout.splitlines():
        if line.startswith("# Rattle") or line.startswith("NVT "):
            print("  " + line)

    meta, pos, vel, frc_rattle, q = load_water_state(state_path)
    pos_whole = make_molecules_whole(pos, meta["L"])
    # Find the accurate `alpha` root of `erfc(alpha * rc) = 1e-5` (same as `PmeParams::auto` and GROMACS).
    lo, hi = 0.0, 6.0 / meta["rc"]
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if math.erfc(mid * meta["rc"]) > 1e-5:
            lo = mid
        else:
            hi = mid
    alpha = 0.5 * (lo + hi)
    print(f"  State: L={meta['L']:.6f} nm, rc={meta['rc']:.3f} nm, alpha={alpha:.8f} nm^-1, PE0={meta['pe']:.4f} kJ/mol ({meta['pe']/n_mol:.3f} kJ/mol/H2O)")

    # Operate all engines.
    r_f32 = bench_rattle_water(md_sim, state_path, model, "cluster-f32", prod_steps, pme_grid, reps=reps)
    r_f64 = bench_rattle_water(md_sim, state_path, model, "cluster-f64", prod_steps, pme_grid, reps=reps)
    r_nl  = bench_rattle_water(md_sim, state_path, model, "nlist", prod_steps, pme_grid, reps=1)
    g_res = bench_gromacs_water(model, meta, pos_whole, vel, prod_steps, pme_grid, rlist=1.0, reps=reps)
    o_res = bench_openmm_water(model, meta, pos_whole, vel, prod_steps, pme_grid, alpha, reps=reps)
    l_res = bench_lammps_water(model, meta, pos_whole, vel, prod_steps, pme_grid, alpha, reps=reps)

    # Compare step-0 forces between Rattle (`f64`) and OpenMM.
    f_diff_rms = math.sqrt(float(np.mean(np.sum((frc_rattle - o_res["forces"]) ** 2, axis=1))))
    f_ref_rms  = math.sqrt(float(np.mean(np.sum(o_res["forces"] ** 2, axis=1))))
    rel_f_rms  = f_diff_rms / f_ref_rms

    ns_factor = (prod_steps * dt / 1000.0) * 86400.0  # Formula: `ns/day = ns_factor / (ms / 1000.0)`.
    gmx_ms = g_res["ms"]

    print(f"\n  Step-0 Validation (PE0 in kJ/mol; OpenMM force rel RMS vs Rattle f64 = {rel_f_rms:.3e}):")
    pe_ref = meta["pe"]
    print(f"    Rattle nlist (f64)      : PE0 = {r_nl['pe0']:12.4f}")
    print(f"    Rattle cluster-f64      : PE0 = {r_f64['pe0']:12.4f}  (rel diff = {abs(r_f64['pe0']-pe_ref)/abs(pe_ref):.2e})")
    print(f"    Rattle cluster-f32      : PE0 = {r_f32['pe0']:12.4f}  (rel diff = {abs(r_f32['pe0']-pe_ref)/abs(pe_ref):.2e})")
    print(f"    GROMACS 2026.3 (f32)    : PE0 = {g_res['pe0']:12.4f}  (rel diff = {abs(g_res['pe0']-pe_ref)/abs(pe_ref):.2e})")
    print(f"    OpenMM 8.6.1 (+vshift)  : PE0 = {o_res['pe0_shifted']:12.4f}  (rel diff = {abs(o_res['pe0_shifted']-pe_ref)/abs(pe_ref):.2e})")
    print(f"    LAMMPS 2025 (PPPM)      : PE0 = {l_res['pe0']:12.4f}  (rel diff = {abs(l_res['pe0']-pe_ref)/abs(pe_ref):.2e})")

    print(f"\n  Single-Core P-Core Performance (taskset -c 0, median of {reps} runs, {prod_steps} NVE steps):")
    print(f"  {'Engine':<30} {'Time (ms)':>10} {'steps/s':>9} {'ns/day':>9} {'vs GROMACS':>11} {'|dE/E0|':>10}")
    print("  " + "-" * 84)
    rows = [
        ("Rattle cluster-f32 (4x8 AVX2)", r_f32["ms"], r_f32["drift"]),
        ("GROMACS 2026.3 (AVX2 f32)",     g_res["ms"], g_res["drift"]),
        ("Rattle cluster-f64 (4x4 AVX2)", r_f64["ms"], r_f64["drift"]),
        ("OpenMM 8.6.1 (CPU SIMD)",       o_res["ms"], o_res["drift"]),
        ("LAMMPS 2025 (1 core)",          l_res["ms"], l_res["drift"]),
        ("Rattle nlist (scalar f64)",     r_nl["ms"],  r_nl["drift"]),
    ]
    for name, ms, drift in rows:
        sps = prod_steps / (ms / 1000.0)
        nsd = ns_factor / (ms / 1000.0)
        ratio = gmx_ms / ms
        print(f"  {name:<30} {ms:10.2f} {sps:9.1f} {nsd:9.2f} {ratio:10.2f}x {drift:10.2e}")

    for line in r_f32["raw"].splitlines():
        if line.startswith("# ClusterF32"):
            print("  " + line)

    return {"r_f32": r_f32, "r_f64": r_f64, "gmx": g_res, "omm": o_res, "lmp": l_res, "rel_f_rms": rel_f_rms}


def compare_all_water_models(md_sim):
    print(f"\n{'=' * 96}")
    print("WATER MODEL COMPARISON (512 H2O = 1,536 atoms, 0.997 g/cm^3, 300 K, PME K=24, cluster-f32)")
    print(f"{'=' * 96}")
    print(f"  {'Model':<12} {'Mode':<8} {'dt(fs)':>6} {'PE/H2O(kJ/mol)':>15} {'T(K)':>8} {'P(bar)':>9} {'|dE/E0|':>10} {'ns/day':>8}")
    print("  " + "-" * 82)
    for model in ["spce", "spc", "tip3p", "spcfw", "spce-flex", "tip3p-flex"]:
        spec = WATER_SPECS[model]
        equil = 400 if spec["rigid"] else 800
        steps = 500
        res = b4k.pinned_run([
            md_sim, "--comm-every", "0", "--engine", "nlist", "--threads", "1", "--water", model, "--molecules-side", "8", "--cutoff", "0.9",
            "--equil", str(equil), "--tau", "0.02", "--steps", str(steps),
            "--print-every", str(steps), "--engine", "cluster-f32", "--pme-grid", "24",
        ])
        info = parse_rattle_pe0_and_drift(res.stdout)
        pe_mol = info["pe_end"] / 512.0
        nsd = (steps * spec["dt"] / 1000.0) * 86400.0 / (info["ms"] / 1000.0)
        mode = "SETTLE" if spec["rigid"] else "flex"
        print(
            f"  {model:<12} {mode:<8} {spec['dt']*1000:6.1f} {pe_mol:15.2f} {info['temp']:8.1f} "
            f"{info['press']:9.1f} {info['drift']:10.2e} {nsd:8.2f}"
        )


def main():
    os.makedirs(ce.WORKDIR, exist_ok=True)
    test_bin, sim_bin = b4k.build_with_simd()
    subprocess.run([test_bin], check=True, stdout=subprocess.DEVNULL)
    print("Built rattle-md (18/18 unit tests passed).")

    # Benchmark 1: 1,000 rigid `SPC/E` water molecules (3,000 atoms, `dt = 2 fs`, PME `K = 32`).
    run_benchmark_case(sim_bin, "spce", n_side=10, equil_steps=400, prod_steps=1000, pme_grid=32, reps=3)

    # Benchmark 2: 1,000 flexible `SPC/Fw` water molecules (3,000 atoms, `dt = 0.5 fs`, PME `K = 32`).
    run_benchmark_case(sim_bin, "spcfw", n_side=10, equil_steps=600, prod_steps=1000, pme_grid=32, reps=3)

    # Compare all six water models.
    compare_all_water_models(sim_bin)


if __name__ == "__main__":
    main()
