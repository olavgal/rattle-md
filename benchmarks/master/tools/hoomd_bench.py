#!/usr/bin/env python3
"""HOOMD-blue benchmarks from the shared rattle start states: LJ/cut, SPC/E (rigid bodies), SPC/Fw.

usage:
  hoomd_bench.py info
  hoomd_bench.py forces BENCH STATE OUT.npz [gpu|cpu]       forces and energies at step 0
  hoomd_bench.py run    BENCH STATE STEPS EVERY OUT.log [gpu|cpu]   NVE run, energy every EVERY steps
  hoomd_bench.py speed  BENCH STATE STEPS [gpu|cpu]          time per step (no energy output)
BENCH: lj | spce | spcfw.  Units: LJ reduced; water nm, ps, u, kJ/mol (charges scaled by sqrt(ke)).
Settings as in the other engines: LJ cut-off 2.5 with potential shift, list buffer 0.3; water cut-off 0.9 nm
with potential shift for LJ, PPPM 32^3 order 4 (HOOMD picks the Ewald splitting itself), list buffer 0.15 nm.
The neighbour list checks the displacement every step (check_dist), so no pair is missed.
"""
import math
import os
import sys
import time

import numpy as np

import hoomd
import hoomd.md

PME_GRID = int(os.environ.get("PME_GRID", "32"))  # PME/P3M grid points on each side
KE = 138.93545764438198          # kJ nm / (mol e^2), as rattle-md
W = {
    "spce": dict(m_o=15.9994, m_h=1.008, sig=0.316557, eps=0.650194, q_o=-0.8476, q_h=0.4238,
                 r_oh=0.1000, d_hh=0.16330, dt=0.002),
    "spcfw": dict(m_o=15.9994, m_h=1.008, sig=0.3165492, eps=0.6502994552, q_o=-0.8200, q_h=0.4100,
                  r_oh=0.1012, theta=113.24, kb=443153.3808, kth=317.5656, dt=0.0005),
}


def load_state(path):
    with open(path) as f:
        h = f.readline().split()
        a = np.loadtxt(f)
    meta = dict(N=int(h[0]), L=float(h[1]), rc=float(h[2]), dt=float(h[3]), sigma=float(h[4]),
                eps=float(h[5]), mass=float(h[6]))
    return meta, a[:, 0:3].copy(), a[:, 3:6].copy()


def wrapc(p, L):
    """Into HOOMD's box [-L/2, L/2)."""
    q = p - L * np.floor(p / L)
    q[q >= L] -= L
    return q - 0.5 * L


def quat_from_matrix(R):
    t = np.trace(R)
    if t > 0:
        s = 0.5 / math.sqrt(t + 1.0)
        return np.array([0.25 / s, (R[2, 1] - R[1, 2]) * s, (R[0, 2] - R[2, 0]) * s, (R[1, 0] - R[0, 1]) * s])
    i = int(np.argmax(np.diag(R)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = 2.0 * math.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k])
    q = np.zeros(4)
    q[0] = (R[k, j] - R[j, k]) / s
    q[1 + i] = 0.25 * s
    q[1 + j] = (R[j, i] + R[i, j]) / s
    q[1 + k] = (R[k, i] + R[i, k]) / s
    return q


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def spce_body(w):
    """Body frame of rigid SPC/E: x along H1-H2, z along the bisector to O, origin at the centre of mass."""
    mo, mh, d = w["m_o"], w["m_h"], w["d_hh"]
    h = math.sqrt(w["r_oh"] ** 2 - (0.5 * d) ** 2)
    M = mo + 2 * mh
    zo, zh = 2 * mh * h / M, -mo * h / M
    pos = np.array([[0.0, 0.0, zo], [0.5 * d, 0.0, zh], [-0.5 * d, 0.0, zh]])
    m = np.array([mo, mh, mh])
    I = np.array([(m * (pos[:, 1] ** 2 + pos[:, 2] ** 2)).sum(), (m * (pos[:, 0] ** 2 + pos[:, 2] ** 2)).sum(),
                  (m * (pos[:, 0] ** 2 + pos[:, 1] ** 2)).sum()])
    return pos, m, M, I


def build(bench, state, devname):
    dev = hoomd.device.GPU() if devname == "gpu" else hoomd.device.CPU()
    sim = hoomd.Simulation(device=dev, seed=1)
    meta, pos, vel = load_state(state)
    L = meta["L"]
    snap = hoomd.Snapshot(dev.communicator)
    forces, rigid, filt, rot = [], None, hoomd.filter.All(), False
    if bench == "lj":
        snap.configuration.box = [L, L, L, 0, 0, 0]
        snap.particles.N = meta["N"]
        snap.particles.types = ["A"]
        snap.particles.position[:] = wrapc(pos, L)
        snap.particles.velocity[:] = vel
        snap.particles.mass[:] = meta["mass"]
        sim.create_state_from_snapshot(snap)
        nl = hoomd.md.nlist.Cell(buffer=0.3, check_dist=True, rebuild_check_delay=1)
        lj = hoomd.md.pair.LJ(nlist=nl, default_r_cut=meta["rc"], mode="shift")
        lj.params[("A", "A")] = dict(epsilon=meta["eps"], sigma=meta["sigma"])
        forces = [lj]
        dt = meta["dt"]
    else:
        w = W[bench]
        dt = w["dt"]
        nmol = meta["N"] // 3
        sq = math.sqrt(KE)
        p = pos.copy()
        for k in (1, 2):                                   # make the molecules whole
            d = p[k::3] - p[0::3]
            p[k::3] = p[0::3] + d - L * np.round(d / L)
        nl = hoomd.md.nlist.Cell(buffer=0.15, check_dist=True, rebuild_check_delay=1,
                                 exclusions=("body",) if bench == "spce" else ("bond", "1-3"))
        if bench == "spce":
            bpos, bm, M, I = spce_body(w)
            O, H1, H2 = p[0::3], p[1::3], p[2::3]
            com = (bm[0] * O + bm[1] * H1 + bm[2] * H2) / M
            vO, vH1, vH2 = vel[0::3], vel[1::3], vel[2::3]
            vcm = (bm[0] * vO + bm[1] * vH1 + bm[2] * vH2) / M
            quat = np.zeros((nmol, 4))
            angm = np.zeros((nmol, 4))
            for i in range(nmol):
                ex = H1[i] - H2[i]
                ex /= np.linalg.norm(ex)
                ez = O[i] - 0.5 * (H1[i] + H2[i])
                ez -= ex * ez.dot(ex)
                ez /= np.linalg.norm(ez)
                ey = np.cross(ez, ex)
                R = np.column_stack([ex, ey, ez])           # body -> lab
                q = quat_from_matrix(R)
                quat[i] = q / np.linalg.norm(q)
                Lab = sum(bm[k] * np.cross(r - com[i], v - vcm[i])
                          for k, (r, v) in enumerate(((O[i], vO[i]), (H1[i], vH1[i]), (H2[i], vH2[i]))))
                Lb = R.T @ Lab
                angm[i] = 2.0 * qmul(quat[i], np.array([0.0, *Lb]))   # p = 2 q (0, L_body)
            snap.configuration.box = [L, L, L, 0, 0, 0]
            snap.particles.N = nmol
            snap.particles.types = ["R", "O", "H"]
            snap.particles.typeid[:] = 0
            snap.particles.position[:] = wrapc(com, L)
            snap.particles.velocity[:] = vcm
            snap.particles.mass[:] = M
            snap.particles.moment_inertia[:] = I
            snap.particles.orientation[:] = quat
            snap.particles.angmom[:] = angm
            sim.create_state_from_snapshot(snap)
            rigid = hoomd.md.constrain.Rigid()
            rigid.body["R"] = {"constituent_types": ["O", "H", "H"], "positions": [tuple(x) for x in bpos],
                               "orientations": [(1.0, 0.0, 0.0, 0.0)] * 3}
            qs = [w["q_o"] * sq, w["q_h"] * sq, w["q_h"] * sq]
            try:
                rigid.create_bodies(sim.state, charges={"R": qs})
            except TypeError:
                rigid.create_bodies(sim.state)
                s2 = sim.state.get_snapshot()
                tid = np.asarray(s2.particles.typeid)
                s2.particles.charge[:] = np.where(tid == 1, qs[0], np.where(tid == 2, qs[1], 0.0))
                sim.state.set_snapshot(s2)
            filt, rot = hoomd.filter.Rigid(("center",)), True
            types = ["R", "O", "H"]
        else:
            th = math.radians(w["theta"])
            snap.configuration.box = [L, L, L, 0, 0, 0]
            snap.particles.N = meta["N"]
            snap.particles.types = ["O", "H"]
            snap.particles.typeid[:] = np.tile([0, 1, 1], nmol)
            snap.particles.position[:] = wrapc(p, L)
            snap.particles.velocity[:] = vel
            snap.particles.mass[:] = np.tile([w["m_o"], w["m_h"], w["m_h"]], nmol)
            snap.particles.charge[:] = np.tile([w["q_o"], w["q_h"], w["q_h"]], nmol) * sq
            snap.bonds.N = 2 * nmol
            snap.bonds.types = ["OH"]
            snap.bonds.group[:] = np.array([[3 * i, 3 * i + k] for i in range(nmol) for k in (1, 2)])
            snap.angles.N = nmol
            snap.angles.types = ["HOH"]
            snap.angles.group[:] = np.array([[3 * i + 1, 3 * i, 3 * i + 2] for i in range(nmol)])
            sim.create_state_from_snapshot(snap)
            hb = hoomd.md.bond.Harmonic()
            hb.params["OH"] = dict(k=w["kb"], r0=w["r_oh"])           # U = k/2 (r - r0)^2, as GROMACS
            ha = hoomd.md.angle.Harmonic()
            ha.params["HOH"] = dict(k=w["kth"], t0=th)
            forces += [hb, ha]
            types = ["O", "H"]
        lj = hoomd.md.pair.LJ(nlist=nl, default_r_cut=0.0, mode="shift")
        for a in types:
            for b in types:
                lj.params[(a, b)] = dict(epsilon=0.0, sigma=1.0)
                lj.r_cut[(a, b)] = 0.0
        lj.params[("O", "O")] = dict(epsilon=w["eps"], sigma=w["sig"])
        lj.r_cut[("O", "O")] = meta["rc"]
        real, recip = hoomd.md.long_range.pppm.make_pppm_coulomb_forces(
            nlist=nl, resolution=(PME_GRID, PME_GRID, PME_GRID), order=4, r_cut=meta["rc"], alpha=0.0)
        forces += [lj, real, recip]
    nve = hoomd.md.methods.ConstantVolume(filter=filt)
    integ = hoomd.md.Integrator(dt=dt, methods=[nve], forces=forces, integrate_rotational_dof=rot)
    if rigid is not None:
        integ.rigid = rigid
    sim.operations.integrator = integ
    thermo = hoomd.md.compute.ThermodynamicQuantities(filter=filt)
    sim.operations.computes.append(thermo)
    return sim, forces, thermo, meta, dev


def energies(forces, thermo):
    ke = thermo.translational_kinetic_energy + thermo.rotational_kinetic_energy
    pe = sum(f.energy for f in forces)
    return ke, pe


class ELog(hoomd.custom.Action):
    def __init__(self, forces, thermo, fh):
        super().__init__()
        self.forces, self.thermo, self.fh = forces, thermo, fh

    def act(self, timestep):
        ke, pe = energies(self.forces, self.thermo)
        self.fh.write(f"ENG {timestep} {ke!r} {pe!r} {ke + pe!r}\n")
        self.fh.flush()


def main():
    cmd = sys.argv[1]
    if cmd == "info":
        print({k: getattr(hoomd.version, k) for k in dir(hoomd.version) if not k.startswith("_")})
        return
    bench, state = sys.argv[2], sys.argv[3]
    devname = sys.argv[-1] if sys.argv[-1] in ("gpu", "cpu") else "gpu"
    sim, forces, thermo, meta, dev = build(bench, state, devname)
    sim.run(0)
    if cmd == "forces":
        ke, pe = energies(forces, thermo)
        F = sum(np.asarray(f.forces) for f in forces)
        s0 = sim.state.get_snapshot()
        np.savez(sys.argv[4], F=F, typeid=np.asarray(s0.particles.typeid), pos=np.asarray(s0.particles.position),
                 body=np.asarray(s0.particles.body), charge=np.asarray(s0.particles.charge), ke=ke, pe=pe,
                 parts=np.array([f.energy for f in forces]), names=np.array([type(f).__name__ for f in forces]))
        print(f"forces: N={len(F)} KE={ke!r} PE={pe!r} parts=" +
              ", ".join(f"{type(f).__name__}={f.energy:.6f}" for f in forces))
        for f in forces:
            if type(f).__name__ == "Ewald":
                print("Ewald real-space params (O,O):", f.params[("O", "O")])
    elif cmd == "run":
        steps, every, out = int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
        fh = open(out, "w")
        fh.write(f"# hoomd {hoomd.version.version} {devname} {bench} state={state} dt={sim.operations.integrator.dt}"
                 f" steps={steps} every={every}\n")
        sim.operations.writers.append(hoomd.write.CustomWriter(action=ELog(forces, thermo, fh),
                                                               trigger=hoomd.trigger.Periodic(every)))
        t0 = time.time()
        sim.run(steps)
        fh.write(f"# wall {time.time() - t0:.1f} s, tps {sim.tps:.1f}\n")
        fh.close()
    elif cmd == "speed":
        steps = int(sys.argv[4])
        # warm-up until the kernel autotuning is complete (GPU), at most 300 s
        warm = int(os.environ.get("WARM_STEPS", max(steps // 10, 200)))
        sim.run(warm)
        t_warm = time.time()
        while not sim.operations.is_tuning_complete and time.time() - t_warm < 300.0:
            sim.run(warm)
        t0 = time.time()
        sim.run(steps)
        dt = time.time() - t0
        print(f"SPEED {bench} {devname} {1e6 * dt / steps:.1f} us/step ({sim.tps:.1f} tps) "
              f"tuned={sim.operations.is_tuning_complete}")


if __name__ == "__main__":
    main()
