#!/usr/bin/env python3
"""
Validation and performance benchmark across four molecular dynamics engines:
  1. Rattle MD (compiled with `rustc -O` without proof annotations).
  2. LAMMPS (`units lj`, `pair_style lj/cut 2.5`, `pair_modify shift yes`, `fix nve`).
  3. GROMACS (`md-vv` Velocity-Verlet, `Potential-shift-Verlet`, single-precision AVX2).
  4. OpenMM (`Reference` double-precision and CPU SIMD backends with Lennard-Jones `CustomNonbondedForce`).

All four engines operate in dimensionless Lennard-Jones units (`sigma=1`, `epsilon=1`, `mass=1`, `rc=2.5`, `dt=0.005`).
In the native GROMACS and OpenMM unit system (`nm`, `ps`, `u`, `kJ/mol`), the relation `1 u*(nm/ps)^2 == 1 kJ/mol` is accurate.
These parameters (`sigma = 1 nm`, `epsilon = 1 kJ/mol`, `mass = 1 u`, `dt = 0.005 ps`) give equal values
for positions, velocities, forces, kinetic energy, and potential energy.
"""

import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import numpy as np

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
RATTLE_MD_ROOT = os.path.dirname(BENCH_DIR)
ENV_BIN = os.path.dirname(os.path.abspath(sys.executable))
LMP_BIN = os.environ.get("LMP_BIN") or shutil.which("lmp", path=f"{ENV_BIN}:{os.environ.get('PATH', '')}") or "lmp"
GMX_BIN = os.environ.get("GMX_BIN") or shutil.which("gmx", path=f"{ENV_BIN}:{os.environ.get('PATH', '')}") or "gmx"
WORKDIR = os.environ.get("RATTLE_MD_WORKDIR", os.path.join(tempfile.gettempdir(), "rattle-md-bench"))


def build_rattle_md():
    """Remove Rattle proof annotations into a scratch copy and compile with `rustc -O`."""
    if BENCH_DIR not in sys.path:
        sys.path.insert(0, BENCH_DIR)
    from bench_supercritical_4000 import AVX2_SIMD_OPS_SHIM

    build_dir = os.path.join(WORKDIR, "rattle_build")
    os.makedirs(os.path.join(build_dir, "md", "src"), exist_ok=True)
    os.makedirs(os.path.join(build_dir, "sim", "src"), exist_ok=True)

    def strip_rattle(code: str) -> str:
        code = re.sub(r'#!?\[(targets\([^)]*\)|total(?:\([^)]*\))?|dialect\([^)]*\)|partial)\]\s*\n?', '', code)
        code = re.sub(r'ghost\s*\{[^}]*\}\s*;\s*\n?', '', code)
        code = re.sub(r'ghost\s+[a-zA-Z0-9_]+\s*:\s*\{[^}]*\}\s*,?\s*\n?', '', code)
        code = re.sub(r'ghost\s+gives\s*=\s*\{[^}]*\}\s*;\s*\n?', '', code)
        code = re.sub(r'ensures(?:\s+[a-zA-Z0-9_]+)?\s*\{[^}]*\}\s*\n?', '', code)
        code = re.sub(r'requires(?:\s+[a-zA-Z0-9_]+)?\s*\{[^}]*\}\s*\n?', '', code)
        return code

    for fn in ["lib.rt", "cluster.rt", "neighbor.rt", "pme.rt", "topology.rt", "vec3.rt", "params.rt", "potential.rt", "rng.rt", "system.rt"]:
        with open(os.path.join(RATTLE_MD_ROOT, "md", "src", fn)) as f:
            code = strip_rattle(f.read())
        with open(os.path.join(build_dir, "md", "src", fn.replace(".rt", ".rs")), "w") as f:
            f.write(code)

    with open(os.path.join(build_dir, "md", "src", "simd_ops.rs"), "w") as f:
        f.write(AVX2_SIMD_OPS_SHIM)

    with open(os.path.join(RATTLE_MD_ROOT, "sim", "src", "main.rt")) as f:
        code = strip_rattle(f.read())
    with open(os.path.join(build_dir, "sim", "src", "main.rs"), "w") as f:
        f.write(code)

    lib_out = os.path.join(build_dir, "libmd.rlib")
    bin_out = os.path.join(build_dir, "md_sim")
    subprocess.run(
        ["rustc", "--edition=2024", "-C", "opt-level=3", "-C", "codegen-units=1", "-C", "target-cpu=native",
         "-C", "force-frame-pointers=yes", "-A", "warnings", "--crate-type=lib", "--crate-name=md",
         os.path.join(build_dir, "md/src/lib.rs"), "-o", lib_out],
        check=True,
    )
    subprocess.run(
        ["rustc", "--edition=2024", "-C", "opt-level=3", "-C", "codegen-units=1", "-C", "target-cpu=native",
         "-C", "force-frame-pointers=yes", "-A", "warnings", "--extern", f"md={lib_out}",
         os.path.join(build_dir, "sim/src/main.rs"), "-o", bin_out],
        check=True,
    )
    return bin_out


def load_state(path: str):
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
    return meta, arr[:, 0:3], arr[:, 3:6], arr[:, 6:9]


def run_rattle(md_sim_bin, state_path, steps, print_every=10, nlist=True):
    tag = "nl" if nlist else "ap"
    final_path = os.path.join(WORKDIR, f"rattle_final_{steps}_{tag}.state")
    res = subprocess.run(
        [md_sim_bin, "--comm-every", "0", "--engine", "nlist", "--threads", "1", "--load-state", state_path, "--equil", "0",
         "--steps", str(steps), "--print-every", str(print_every),
         "--dump-final", final_path] + ([] if nlist else ["--no-nlist"]),
        capture_output=True, text=True, check=True,
    )
    traj = {}
    wall_s = None
    for line in res.stdout.splitlines():
        if line.startswith("NVE "):
            cols = line.split()
            st = int(cols[1])
            traj[st] = (float(cols[3]), float(cols[4]), float(cols[5]))  # `ke`, `pe`, `etot`.
        elif line.startswith("# NVE summary"):
            m = re.search(r"wall_s=([0-9.eE+-]+)", line)
            if m:
                wall_s = float(m.group(1))
    _, pos_f, vel_f, frc_f = load_state(final_path)
    meta_f, _, _, _ = load_state(final_path)
    return {
        "traj": traj,
        "wall_s": wall_s,
        "pos_final": pos_f,
        "vel_final": vel_f,
        "frc_final": frc_f,
        "e_final_exact": meta_f["ke"] + meta_f["pe"],
    }


def write_lammps_data(path, meta, pos, vel):
    N, L = meta["N"], meta["L"]
    with open(path, "w") as f:
        f.write("LAMMPS LJ data file from Rattle MD state\n\n")
        f.write(f"{N} atoms\n1 atom types\n\n")
        f.write(f"0.0 {L:.17e} xlo xhi\n")
        f.write(f"0.0 {L:.17e} ylo yhi\n")
        f.write(f"0.0 {L:.17e} zlo zhi\n\n")
        f.write(f"Masses\n\n1 {meta['mass']:.17e}\n\n")
        f.write("Atoms # atomic\n\n")
        for i in range(N):
            f.write(f"{i+1} 1 {pos[i,0]:.17e} {pos[i,1]:.17e} {pos[i,2]:.17e}\n")
        f.write("\nVelocities\n\n")
        for i in range(N):
            f.write(f"{i+1} {vel[i,0]:.17e} {vel[i,1]:.17e} {vel[i,2]:.17e}\n")


def run_lammps(meta, pos, vel, steps, print_every=10, dump_forces0=False, dump_final=False):
    lmp_dir = os.path.join(WORKDIR, f"lammps_{meta['N']}_{steps}")
    os.makedirs(lmp_dir, exist_ok=True)
    data_path = os.path.join(lmp_dir, "init.data")
    write_lammps_data(data_path, meta, pos, vel)

    in_path = os.path.join(lmp_dir, "in.lj")
    f0_path = os.path.join(lmp_dir, "forces0.dump")
    fin_path = os.path.join(lmp_dir, "final.dump")

    script = [
        "units lj",
        "atom_style atomic",
        "boundary p p p",
        "atom_modify map yes sort 0 0.0",
        f"read_data {data_path}",
        f"pair_style lj/cut {meta['rc']:.17e}",
        f"pair_coeff 1 1 {meta['epsilon']:.17e} {meta['sigma']:.17e} {meta['rc']:.17e}",
        "pair_modify shift yes tail no",
        "neighbor 0.3 bin",
        "neigh_modify delay 0 every 1 check yes",
        "fix 1 all nve",
        f"timestep {meta['dt']:.17e}",
        f"thermo {print_every}",
        "thermo_style custom step ke pe etotal temp press",
        "thermo_modify norm no format float %.17g",
    ]
    if dump_forces0:
        script += [
            f"dump d0 all custom 1 {f0_path} id x y z vx vy vz fx fy fz",
            "dump_modify d0 sort id format float %.17e",
            "run 0",
            "undump d0",
        ]
    script += [f"run {steps}"]
    if dump_final:
        script += [
            f"dump df all custom 1 {fin_path} id x y z vx vy vz fx fy fz",
            "dump_modify df sort id format float %.17e",
            "run 0",
            "undump df",
        ]

    with open(in_path, "w") as f:
        f.write("\n".join(script) + "\n")

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    res = subprocess.run(
        [LMP_BIN, "-in", in_path, "-log", "none"],
        capture_output=True, text=True, check=True, env=env, cwd=lmp_dir,
    )

    traj = {}
    wall_s = None
    in_thermo = False
    for line in res.stdout.splitlines():
        s = line.strip()
        if s.startswith("Step "):
            in_thermo = True
            continue
        if s.startswith("Loop time of "):
            in_thermo = False
            m = re.search(r"Loop time of ([0-9.eE+-]+) on", s)
            if m and f"for {steps} steps" in s:
                wall_s = float(m.group(1))
            continue
        if in_thermo:
            cols = s.split()
            if len(cols) >= 4:
                try:
                    st = int(cols[0])
                    traj[st] = (float(cols[1]), float(cols[2]), float(cols[3]))
                except ValueError:
                    pass

    def parse_dump(p):
        with open(p) as f:
            lines = f.readlines()
        idx = next(i for i, l in enumerate(lines) if l.startswith("ITEM: ATOMS")) + 1
        arr = np.array([[float(x) for x in l.split()[1:]] for l in lines[idx:idx+meta["N"]]], dtype=np.float64)
        return arr[:, 0:3], arr[:, 3:6], arr[:, 6:9]

    out = {"traj": traj, "wall_s": wall_s}
    if dump_forces0:
        _, _, out["frc0"] = parse_dump(f0_path)
    if dump_final:
        out["pos_final"], out["vel_final"], out["frc_final"] = parse_dump(fin_path)
    return out


def write_gromacs_inputs(gmx_dir, meta, pos, vel, steps, print_every=10, save_trr=False, fast_nlist=False):
    N, L = meta["N"], meta["L"]
    top_path = os.path.join(gmx_dir, "topol.top")
    g96_path = os.path.join(gmx_dir, "init.g96")
    mdp_path = os.path.join(gmx_dir, "md.mdp")

    with open(top_path, "w") as f:
        f.write(f"""; Reduced-unit LJ topology in GROMACS coherent (nm, ps, u, kJ/mol) units
[ defaults ]
; nbfunc comb-rule gen-pairs fudgeLJ fudgeQQ
1        2         no        1.0     1.0

[ atomtypes ]
; name  mass                charge  ptype  sigma               epsilon
AR      {meta['mass']:.12f} 0.0     A      {meta['sigma']:.12f} {meta['epsilon']:.12f}

[ moleculetype ]
; name  nrexcl
Argon   0

[ atoms ]
; nr  type  resnr  residue  atom  cgnr  charge  mass
1     AR    1      AR       AR    1     0.0     {meta['mass']:.12f}

[ system ]
Reduced LJ Fluid

[ molecules ]
Argon  {N}
""")

    # The `.g96` format keeps position and velocity precision to `1e-9`.
    with open(g96_path, "w") as f:
        f.write("TITLE\nReduced LJ Fluid\nEND\nPOSITION\n")
        for i in range(N):
            f.write(f"{i+1:5d} {'AR':<5s} {'AR':<5s}{i+1:6d}{pos[i,0]:15.9f}{pos[i,1]:15.9f}{pos[i,2]:15.9f}\n")
        f.write("END\nVELOCITY\n")
        for i in range(N):
            f.write(f"{i+1:5d} {'AR':<5s} {'AR':<5s}{i+1:6d}{vel[i,0]:15.9f}{vel[i,1]:15.9f}{vel[i,2]:15.9f}\n")
        f.write("END\nBOX\n")
        f.write(f"{L:15.9f}{L:15.9f}{L:15.9f}\nEND\n")

    # `rlist` must be `>= rvdw` and `< L/2`.
    rlist = min(meta["rc"] + (0.3 if fast_nlist else 0.05), 0.499 * L)
    nstlist = 10 if fast_nlist else 1
    nstxout = steps if save_trr else 0
    nstfout = steps if save_trr else 0
    if save_trr and steps == 0:
        nstxout = 1
        nstfout = 1

    with open(mdp_path, "w") as f:
        f.write(f"""integrator              = md-vv
dt                      = {meta['dt']:.12f}
nsteps                  = {steps}
comm-mode               = None
nstxout                 = {nstxout}
nstvout                 = {nstxout}
nstfout                 = {nstfout}
nstenergy               = {print_every}
nstlog                  = {max(print_every, 100)}
cutoff-scheme           = Verlet
verlet-buffer-tolerance = -1
rlist                   = {rlist:.9f}
nstlist                 = {nstlist}
coulombtype             = Cut-off
rcoulomb                = {meta['rc']:.9f}
vdwtype                 = Cut-off
rvdw                    = {meta['rc']:.9f}
vdw-modifier            = Potential-shift-Verlet
DispCorr                = no
tcoupl                  = no
pcoupl                  = no
pbc                     = xyz
""")
    return top_path, g96_path, mdp_path


def run_gromacs(meta, pos, vel, steps, print_every=10, save_trr=False, fast_nlist=False):
    gmx_dir = os.path.join(WORKDIR, f"gromacs_{meta['N']}_{steps}_{int(save_trr)}_{int(fast_nlist)}")
    os.makedirs(gmx_dir, exist_ok=True)
    top_path, g96_path, mdp_path = write_gromacs_inputs(
        gmx_dir, meta, pos, vel, steps, print_every, save_trr, fast_nlist
    )
    tpr_path = os.path.join(gmx_dir, "topol.tpr")

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    subprocess.run(
        [GMX_BIN, "grompp", "-f", mdp_path, "-c", g96_path, "-p", top_path, "-o", tpr_path, "-maxwarn", "5"],
        capture_output=True, text=True, check=True, cwd=gmx_dir, env=env,
    )
    t0 = time.perf_counter()
    mdrun = subprocess.run(
        [GMX_BIN, "mdrun", "-s", tpr_path, "-deffnm", "run", "-nt", "1", "-nb", "cpu", "-pin", "off"],
        capture_output=True, text=True, check=True, cwd=gmx_dir, env=env,
    )
    t_wall_outer = time.perf_counter() - t0

    # Parse the internal GROMACS wall-clock time from `run.log`.
    wall_s = t_wall_outer
    with open(os.path.join(gmx_dir, "run.log")) as f:
        log_txt = f.read()
    m = re.search(r"Time:\s+[0-9.]+\s+([0-9.]+)", log_txt)
    if m:
        wall_s = float(m.group(1))

    # Read energies with `gmx energy`.
    en_xvg = os.path.join(gmx_dir, "energy.xvg")
    subprocess.run(
        [GMX_BIN, "energy", "-f", os.path.join(gmx_dir, "run.edr"), "-o", en_xvg],
        input="Potential\nKinetic-En.\nTotal-Energy\n0\n",
        capture_output=True, text=True, check=True, cwd=gmx_dir, env=env,
    )
    traj = {}
    with open(en_xvg) as f:
        for line in f:
            if line.startswith("#") or line.startswith("@") or not line.strip():
                continue
            cols = line.split()
            t_ps = float(cols[0])
            st = int(round(t_ps / meta["dt"]))
            pe, ke, etot = float(cols[1]), float(cols[2]), float(cols[3])
            traj[st] = (ke, pe, etot)

    out = {"traj": traj, "wall_s": wall_s}
    if save_trr:
        dump = subprocess.run(
            [GMX_BIN, "dump", "-f", os.path.join(gmx_dir, "run.trr")],
            capture_output=True, text=True, check=True, cwd=gmx_dir, env=env,
        )
        # Parse the first and last frame positions and forces.
        frames = []
        cur = {}
        mode = None
        for line in dump.stdout.splitlines():
            if "step=" in line and "time=" in line:
                if cur:
                    frames.append(cur)
                cur = {"x": [], "f": []}
                mode = None
            elif re.match(r"\s*x \(\d+x3\):", line):
                mode = "x"
            elif re.match(r"\s*f \(\d+x3\):", line):
                mode = "f"
            elif re.match(r"\s*(v|box) \(", line):
                mode = None
            elif mode in ("x", "f"):
                m = re.search(r"\{([^}]+)\}", line)
                if m:
                    cur[mode].append([float(v) for v in m.group(1).split(",")])
        if cur:
            frames.append(cur)
        if frames:
            if frames[0]["f"]:
                out["frc0"] = np.array(frames[0]["f"], dtype=np.float64)
            if frames[-1]["x"]:
                out["pos_final"] = np.array(frames[-1]["x"], dtype=np.float64)
    return out


def run_openmm(meta, pos, vel, steps, print_every=10, platform_name="Reference", native_nb=False):
    import openmm
    from openmm import unit

    N, L, rc = meta["N"], meta["L"], meta["rc"]
    sig, eps, mass, dt = meta["sigma"], meta["epsilon"], meta["mass"], meta["dt"]
    s2 = (sig / rc) ** 2
    s6 = s2 ** 3
    vshift = 4.0 * eps * (s6 * s6 - s6)

    system = openmm.System()
    system.setDefaultPeriodicBoxVectors(
        openmm.Vec3(L, 0, 0) * unit.nanometer,
        openmm.Vec3(0, L, 0) * unit.nanometer,
        openmm.Vec3(0, 0, L) * unit.nanometer,
    )
    for _ in range(N):
        system.addParticle(mass * unit.amu)

    if native_nb:
        nb = openmm.NonbondedForce()
        nb.setNonbondedMethod(openmm.NonbondedForce.CutoffPeriodic)
        nb.setCutoffDistance(rc * unit.nanometer)
        nb.setUseDispersionCorrection(False)
        nb.setUseSwitchingFunction(False)
        for _ in range(N):
            nb.addParticle(0.0, sig * unit.nanometer, eps * unit.kilojoule_per_mole)
        system.addForce(nb)
        integrator = openmm.VerletIntegrator(dt * unit.picosecond)
    else:
        # Accurate truncated Lennard-Jones `12-6` potential.
        nb = openmm.CustomNonbondedForce(
            f"4*{eps:.17e}*(({sig:.17e}/r)^12 - ({sig:.17e}/r)^6) - ({vshift:.17e})"
        )
        nb.setNonbondedMethod(openmm.CustomNonbondedForce.CutoffPeriodic)
        nb.setCutoffDistance(rc * unit.nanometer)
        nb.setUseLongRangeCorrection(False)
        for _ in range(N):
            nb.addParticle([])
        system.addForce(nb)

        # Accurate Velocity-Verlet through `CustomIntegrator` to make kinetic energy, potential energy, and positions agree at each step.
        integrator = openmm.CustomIntegrator(dt * unit.picosecond)
        integrator.addComputePerDof("v", "v + 0.5*dt*f/m")
        integrator.addComputePerDof("x", "x + dt*v")
        integrator.addComputePerDof("v", "v + 0.5*dt*f/m")

    platform = openmm.Platform.getPlatformByName(platform_name)
    props = {"Threads": "1"} if platform_name == "CPU" else {}
    context = openmm.Context(system, integrator, platform, props)
    context.setPositions([openmm.Vec3(*p) for p in pos] * unit.nanometer)
    context.setVelocities([openmm.Vec3(*v) for v in vel] * unit.nanometer / unit.picosecond)

    st0 = context.getState(getEnergy=True, getForces=True)
    pe0 = st0.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    ke0 = st0.getKineticEnergy().value_in_unit(unit.kilojoule_per_mole)
    frc0 = np.array([[f.x, f.y, f.z] for f in st0.getForces().value_in_unit(unit.kilojoule_per_mole / unit.nanometer)])

    traj = {0: (ke0, pe0, ke0 + pe0)}

    t_start = time.perf_counter()
    if print_every >= steps:
        integrator.step(steps)
        st = context.getState(getEnergy=True, getPositions=True, enforcePeriodicBox=True)
        pe = st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        ke = st.getKineticEnergy().value_in_unit(unit.kilojoule_per_mole)
        traj[steps] = (ke, pe, ke + pe)
        pos_final = np.array([[p.x, p.y, p.z] for p in st.getPositions().value_in_unit(unit.nanometer)])
    else:
        done = 0
        while done < steps:
            chunk = min(print_every, steps - done)
            integrator.step(chunk)
            done += chunk
            st = context.getState(getEnergy=True)
            pe = st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
            ke = st.getKineticEnergy().value_in_unit(unit.kilojoule_per_mole)
            traj[done] = (ke, pe, ke + pe)
        st = context.getState(getPositions=True, enforcePeriodicBox=True)
        pos_final = np.array([[p.x, p.y, p.z] for p in st.getPositions().value_in_unit(unit.nanometer)])
    wall_s = time.perf_counter() - t_start

    return {"traj": traj, "wall_s": wall_s, "frc0": frc0, "pos_final": pos_final}


def min_image_rmsd(pos_a, pos_b, L):
    d = pos_a - pos_b
    d -= L * np.round(d / L)
    return math.sqrt(np.mean(np.sum(d * d, axis=1)))


def main():
    if os.path.exists(WORKDIR):
        shutil.rmtree(WORKDIR)
    os.makedirs(WORKDIR, exist_ok=True)

    print("=== 1. Building Rattle MD binary ===")
    md_sim = build_rattle_md()

    # Make an equilibrated state of 108 liquid Lennard-Jones atoms (`rho* = 0.8`, `T* = 1.0`, `dt* = 0.005`).
    init_state = os.path.join(WORKDIR, "init_108.state")
    subprocess.run(
        [md_sim, "--comm-every", "0", "--engine", "nlist", "--threads", "1", "--cells", "3", "--density", "0.8", "--temp", "1.0", "--dt", "0.005",
         "--equil", "200", "--steps", "0", "--seed", "42", "--dump-state", init_state],
        capture_output=True, text=True, check=True,
    )
    meta, pos0, vel0, frc0_rattle = load_state(init_state)
    print(f"Initial state: N={meta['N']}, L={meta['L']:.6f}, rc={meta['rc']:.6f}, "
          f"KE0={meta['ke']:.10f}, PE0={meta['pe']:.10f}, E0={meta['ke']+meta['pe']:.10f}")

    # Test A: Accurate step-0 forces and energies with 50-step trajectory validation.
    print("\n=== 2. Step-0 Energy & Per-Atom Force Agreement + 50-step Trajectory (N=108) ===")
    r50 = run_rattle(md_sim, init_state, steps=50, print_every=10, nlist=False)
    r50n = run_rattle(md_sim, init_state, steps=50, print_every=10, nlist=True)
    l50 = run_lammps(meta, pos0, vel0, steps=50, print_every=10, dump_forces0=True, dump_final=True)
    g50 = run_gromacs(meta, pos0, vel0, steps=50, print_every=10, save_trr=True)
    o50_ref = run_openmm(meta, pos0, vel0, steps=50, print_every=10, platform_name="Reference")
    o50_cpu = run_openmm(meta, pos0, vel0, steps=50, print_every=10, platform_name="CPU")

    ke0_r, pe0_r, e0_r = meta["ke"], meta["pe"], meta["ke"] + meta["pe"]
    e50_r = r50["e_final_exact"]
    print(f"{'Engine':<18} {'|dPE(0)|':>12} {'|dKE(0)|':>12} {'max|dF(0)|':>12} {'RMS|dF(0)|':>12} {'|dE(50)|':>12} {'RMSD(50)':>12}")
    for name, res in [
        ("Rattle all-pairs", {"traj": {0: (ke0_r, pe0_r, e0_r), 50: (0.0, 0.0, e50_r)}, "frc0": frc0_rattle, "pos_final": r50["pos_final"]}),
        ("Rattle nlist", {"traj": {0: r50n["traj"][0], 50: (0.0, 0.0, r50n["e_final_exact"])}, "frc0": frc0_rattle, "pos_final": r50n["pos_final"]}),
        ("LAMMPS (f64)", l50),
        ("OpenMM Ref (f64)", o50_ref),
        ("OpenMM CPU (f32)", o50_cpu),
        ("GROMACS (f32)", g50),
    ]:
        ke0, pe0, e0 = res["traj"][0]
        _, _, e50 = res["traj"][50]
        df = np.linalg.norm(res["frc0"] - frc0_rattle, axis=1)
        rmsd50 = min_image_rmsd(res["pos_final"], r50["pos_final"], meta["L"])
        print(f"{name:<18} {abs(pe0 - pe0_r):>12.3e} {abs(ke0 - ke0_r):>12.3e} "
              f"{np.max(df):>12.3e} {math.sqrt(np.mean(df**2)):>12.3e} "
              f"{abs(e50 - e50_r):>12.3e} {rmsd50:>12.3e}")

    # Test B: 1000-step NVE ensemble (`N = 108`).
    print("\n=== 3. 1000-Step NVE Production Comparison (N=108, rho*=0.8, dt*=0.005) ===")
    r1000 = run_rattle(md_sim, init_state, steps=1000, print_every=10, nlist=False)
    r1000n = run_rattle(md_sim, init_state, steps=1000, print_every=10, nlist=True)
    l1000 = run_lammps(meta, pos0, vel0, steps=1000, print_every=10)
    g1000 = run_gromacs(meta, pos0, vel0, steps=1000, print_every=10)
    o1000_ref = run_openmm(meta, pos0, vel0, steps=1000, print_every=10, platform_name="Reference")
    o1000_cpu = run_openmm(meta, pos0, vel0, steps=1000, print_every=10, platform_name="CPU")

    print(f"{'Engine':<18} {'<KE*>':>11} {'<PE*>':>12} {'<E_tot*>':>12} {'<T*>':>9} {'max|dE/E0|':>12} {'std(E)':>11}")
    for name, res in [
        ("Rattle all-pairs", r1000),
        ("Rattle nlist", r1000n),
        ("LAMMPS (f64)", l1000),
        ("OpenMM Ref (f64)", o1000_ref),
        ("OpenMM CPU (f32)", o1000_cpu),
        ("GROMACS (f32)", g1000),
    ]:
        keys = sorted(k for k in res["traj"].keys() if k > 0)
        kes = np.array([res["traj"][k][0] for k in keys])
        pes = np.array([res["traj"][k][1] for k in keys])
        es = np.array([res["traj"][k][2] for k in keys])
        e0_eng = res["traj"][0][2]
        temps = 2.0 * kes / (3.0 * (meta["N"] - 1))
        rel_drift = np.max(np.abs(es - e0_eng)) / abs(e0_eng)
        print(f"{name:<18} {np.mean(kes):>11.5f} {np.mean(pes):>12.5f} {np.mean(es):>12.5f} "
              f"{np.mean(temps):>9.5f} {rel_drift:>12.3e} {np.std(es):>11.3e}")

    # Test C: Single-thread CPU scaling. Each engine with a neighbor list uses `skin = 0.3`,
    # or a smaller skin when the box is too small for `0.3`.
    print("\n=== 4. Single-Thread CPU Performance Scaling (1000 NVE steps, no trajectory I/O) ===")
    print("    (Rattle columns: rustc -O3 build of the Rattle sources, annotations stripped)")
    print(f"{'N':>5} {'Rattle all-pairs':>17} {'Rattle nlist':>13} {'LAMMPS':>9} {'GROMACS':>9} {'OMM CPU-NB':>11} {'OMM Ref':>9}  nlist: rebuilds, grid")
    for cells in [3, 4, 5, 6, 8, 10]:
        n_atoms = 4 * (cells ** 3)
        st_path = os.path.join(WORKDIR, f"init_{n_atoms}.state")
        subprocess.run(
            [md_sim, "--comm-every", "0", "--engine", "nlist", "--threads", "1", "--cells", str(cells), "--density", "0.8", "--temp", "1.0", "--dt", "0.005",
             "--equil", "100", "--steps", "0", "--seed", "42", "--dump-state", st_path],
            capture_output=True, text=True, check=True,
        )
        m_n, p_n, v_n, _ = load_state(st_path)
        steps_bench = 1000
        ta = run_rattle(md_sim, st_path, steps=steps_bench, print_every=steps_bench, nlist=False)["wall_s"] * 1000.0
        rn = subprocess.run(
            [md_sim, "--comm-every", "0", "--engine", "nlist", "--threads", "1", "--load-state", st_path, "--equil", "0", "--steps", str(steps_bench),
             "--print-every", str(steps_bench)], capture_output=True, text=True, check=True).stdout
        tn = float(re.search(r"wall_s=([0-9.eE+-]+)", rn).group(1)) * 1000.0
        nl_info = re.search(r"rebuilds=(\d+).*cells_per_side=(\d+)", rn)
        tl = run_lammps(m_n, p_n, v_n, steps=steps_bench, print_every=steps_bench)["wall_s"] * 1000.0
        tg = run_gromacs(m_n, p_n, v_n, steps=steps_bench, print_every=steps_bench, fast_nlist=True)["wall_s"] * 1000.0
        ton = run_openmm(m_n, p_n, v_n, steps=steps_bench, print_every=steps_bench, platform_name="CPU", native_nb=True)["wall_s"] * 1000.0
        tor_s = "-"
        if n_atoms <= 864:
            tor = run_openmm(m_n, p_n, v_n, steps=steps_bench, print_every=steps_bench, platform_name="Reference", native_nb=False)["wall_s"] * 1000.0
            tor_s = f"{tor:.0f}"
        print(f"{n_atoms:>5} {ta:>17.1f} {tn:>13.1f} {tl:>9.1f} {tg:>9.1f} {ton:>11.1f} {tor_s:>9}  "
              f"{nl_info.group(1)}, {nl_info.group(2)}^3", flush=True)


if __name__ == "__main__":
    main()
