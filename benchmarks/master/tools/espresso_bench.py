#!/usr/bin/env python3
"""ESPResSo benchmarks from the shared rattle start states: LJ/cut, SPC/E (RATTLE), SPC/Fw.

usage (run with build-espresso/pypresso):
  espresso_bench.py forces BENCH STATE OUT.npz                 forces and energies at step 0
  espresso_bench.py run    BENCH STATE STEPS EVERY OUT.log     NVE run, energy every EVERY steps
  espresso_bench.py speed  BENCH STATE STEPS                   time per step (no energy output)
BENCH: lj | spce | spcfw.  Units: LJ reduced; water nm, ps, u, kJ/mol, e (Coulomb prefactor 138.935...).
Settings as in the other engines: LJ cut-off 2.5 with potential shift, skin 0.3; water cut-off 0.9 nm, LJ
shifted, P3M 32^3 with charge assignment order 4 and the same Ewald splitting as rattle-md and GROMACS
(erfc(alpha rc) = 1e-5), skin 0.15 nm, metallic boundary.
Intramolecular Coulomb: no exclusions; a bonded Coulomb term with prefactor -138.935... on the 3 pairs of each
molecule removes the full 1/r pair term, so real space (erfc) + bond (-1) leaves -erf, which cancels the
k-space part. This is the same correction that GROMACS and rattle-md apply to excluded pairs.
SPC/E: RigidBond (SHAKE/RATTLE) on O-H1, O-H2 and H1-H2, with tolerances ptol = vtol = 1e-10.
"""
import math
import os
import sys
import time

import numpy as np

import espressomd
import espressomd.electrostatics
import espressomd.interactions

PME_GRID = int(os.environ.get("PME_GRID", "32"))  # PME/P3M grid points on each side
KE = 138.93545764438198
W = {
    "spce": dict(m_o=15.9994, m_h=1.008, sig=0.316557, eps=0.650194, q_o=-0.8476, q_h=0.4238,
                 r_oh=0.1000, d_hh=0.16330, dt=0.002),
    "spcfw": dict(m_o=15.9994, m_h=1.008, sig=0.3165492, eps=0.6502994552, q_o=-0.8200, q_h=0.4100,
                  r_oh=0.1012, theta=113.24, kb=443153.3808, kth=317.5656, dt=0.0005),
}
TOL = 1e-10


def load_state(path):
    with open(path) as f:
        h = f.readline().split()
        a = np.loadtxt(f)
    meta = dict(N=int(h[0]), L=float(h[1]), rc=float(h[2]), dt=float(h[3]), sigma=float(h[4]),
                eps=float(h[5]), mass=float(h[6]))
    return meta, a[:, 0:3].copy(), a[:, 3:6].copy()


def alpha_from_rtol(rc, rtol=1e-5):
    lo, hi = 0.0, 6.0 / rc
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if math.erfc(mid * rc) > rtol:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def build(bench, state):
    meta, pos, vel = load_state(state)
    L, N = meta["L"], meta["N"]
    system = espressomd.System(box_l=[L, L, L])
    system.cell_system.set_regular_decomposition(use_verlet_lists=True)
    info = {}
    if bench == "lj":
        system.time_step = meta["dt"]
        system.cell_system.skin = 0.3
        system.part.add(pos=pos, v=vel, type=np.zeros(N, dtype=int), mass=np.full(N, meta["mass"]))
        system.non_bonded_inter[0, 0].lennard_jones.set_params(
            epsilon=meta["eps"], sigma=meta["sigma"], cutoff=meta["rc"], shift="auto")
    else:
        w = W[bench]
        system.time_step = w["dt"]
        system.cell_system.skin = 0.15
        nmol = N // 3
        p = pos.copy()
        for k in (1, 2):
            d = p[k::3] - p[0::3]
            p[k::3] = p[0::3] + d - L * np.round(d / L)
        system.part.add(pos=p, v=vel, type=np.tile([0, 1, 1], nmol),
                        mass=np.tile([w["m_o"], w["m_h"], w["m_h"]], nmol),
                        q=np.tile([w["q_o"], w["q_h"], w["q_h"]], nmol))
        system.non_bonded_inter[0, 0].lennard_jones.set_params(
            epsilon=w["eps"], sigma=w["sig"], cutoff=meta["rc"], shift="auto")
        bc = espressomd.interactions.BondedCoulomb(prefactor=-KE)
        system.bonded_inter.add(bc)
        if bench == "spce":
            b_oh = espressomd.interactions.RigidBond(r=w["r_oh"], ptol=TOL, vtol=TOL)
            b_hh = espressomd.interactions.RigidBond(r=w["d_hh"], ptol=TOL, vtol=TOL)
        else:
            b_oh = espressomd.interactions.HarmonicBond(k=w["kb"], r_0=w["r_oh"])
            b_ang = espressomd.interactions.AngleHarmonic(bend=w["kth"], phi0=math.radians(w["theta"]))
            system.bonded_inter.add(b_ang)
        system.bonded_inter.add(b_oh)
        if bench == "spce":
            system.bonded_inter.add(b_hh)
        for i in range(nmol):
            o, h1, h2 = 3 * i, 3 * i + 1, 3 * i + 2
            po, ph1 = system.part.by_id(o), system.part.by_id(h1)
            po.add_bond((bc, h1))
            po.add_bond((bc, h2))
            ph1.add_bond((bc, h2))
            po.add_bond((b_oh, h1))
            po.add_bond((b_oh, h2))
            if bench == "spce":
                ph1.add_bond((b_hh, h2))
            else:
                po.add_bond((b_ang, h1, h2))
        alpha = alpha_from_rtol(meta["rc"])
        p3m = espressomd.electrostatics.P3M(prefactor=KE, accuracy=1e-3, mesh=[PME_GRID, PME_GRID, PME_GRID], cao=4,
                                            r_cut=meta["rc"], alpha=alpha, tune=False)
        system.electrostatics.solver = p3m
        info["alpha"] = alpha
    system.integrator.set_vv()
    system.thermostat.turn_off()
    return system, meta, info


def energies(system):
    e = system.analysis.energy()
    ke = float(e["kinetic"])
    return ke, float(e["total"]) - ke, e


def main():
    cmd, bench, state = sys.argv[1], sys.argv[2], sys.argv[3]
    system, meta, info = build(bench, state)
    system.integrator.run(0, recalc_forces=True)
    if cmd == "forces":
        F = np.asarray(system.part.all().f)
        ke, pe, e = energies(system)
        np.savez(sys.argv[4], F=F, ke=ke, pe=pe)
        parts = {k: float(v) for k, v in e.items() if isinstance(k, str) and k not in ("total",)}
        print(f"forces: N={len(F)} KE={ke!r} PE={pe!r} {info} parts={parts}")
    elif cmd == "run":
        steps, every, out = int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
        with open(out, "w") as fh:
            fh.write(f"# espresso {espressomd.__version__ if hasattr(espressomd, '__version__') else ''} {bench} "
                     f"state={state} dt={system.time_step} steps={steps} every={every} {info}\n")
            ke, pe, _ = energies(system)
            fh.write(f"ENG 0 {ke!r} {pe!r} {ke + pe!r}\n")
            t0, done = time.time(), 0
            while done < steps:
                system.integrator.run(every)
                done += every
                ke, pe, _ = energies(system)
                fh.write(f"ENG {done} {ke!r} {pe!r} {ke + pe!r}\n")
                fh.flush()
            fh.write(f"# wall {time.time() - t0:.1f} s\n")
    elif cmd == "speed":
        steps = int(sys.argv[4])
        system.integrator.run(int(os.environ.get("WARM_STEPS", max(steps // 10, 100))))  # warm-up
        t0 = time.time()
        system.integrator.run(steps)
        dt = time.time() - t0
        print(f"SPEED {bench} {1e6 * dt / steps:.1f} us/step")


if __name__ == "__main__":
    main()
