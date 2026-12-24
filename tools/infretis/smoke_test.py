"""Examine `rattle_engine.py` with `infretis`: shooting forward and backward, the interfaces and the new velocities.

Usage: `python smoke_test.py MD_SIM`, in an environment with `infretis`.
"""

import importlib.util  # `infretis` uses this module, but does not import it.
import os
import subprocess
import sys
import tempfile

import numpy as np
from infretis.classes.engines.factory import create_engine
from infretis.classes.path import Path
from infretis.classes.system import System

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rattle_engine import read_frames

OPTIONS = "--engine {} --threads 1 --potential lj-spline --order-param stillinger --r-bond 1.4 --n-min 6"


def shoot(engine, config, vel_rev, reverse, interfaces, maxlen):
    """Give the path from one configuration."""
    system = System()
    system.set_pos(config)
    system.vel_rev = vel_rev
    path = Path(maxlen=maxlen)
    ok, status = engine.propagate(path, {"ens_name": "000", "interfaces": interfaces}, system, reverse=reverse)
    return path, ok, status


def main():
    """Do all checks."""
    md_sim = os.path.abspath(sys.argv[1])
    with tempfile.TemporaryDirectory(prefix="rattle_infretis_") as tmp:
        state = os.path.join(tmp, "start.state")
        cmd = [md_sim, "--potential", "lj-spline", "--cells", "6", "--density", "0.7", "--box", "18,18,18", "--temp", "0.8"]
        subprocess.run([*cmd, "--equil", "2000", "--steps", "0", "--threads", "1", "--dump-state", state], check=True, stdout=subprocess.DEVNULL)
        for kind in ("nlist", "cluster-f64"):
            section = {"class": "RattleEngine", "module": os.path.join(os.path.dirname(os.path.abspath(__file__)), "rattle_engine.py")}
            section |= {"md_sim": md_sim, "timestep": 0.004, "subcycles": 10, "temperature": 0.8, "options": OPTIONS.format(kind)}
            engine = create_engine({"engine": section})
            engine.set_mdrun({"exe_dir": tmp})
            engine.rgen = np.random.default_rng(1)
            wide = (-1.0, 0.0, 1.0e9)
            fwd, ok, status = shoot(engine, (state, 0), False, False, wide, 21)
            assert fwd.length == 21 and not ok, status
            order = [p.order[0] for p in fwd.phasepoints]
            # The time reversal from the last frame must give the same path from its end to its start.
            back, _, _ = shoot(engine, fwd.phasepoints[-1].config, False, True, wide, 21)
            assert [p.order[0] for p in back.phasepoints] == order[::-1], (order, [p.order[0] for p in back.phasepoints])
            a = read_frames(fwd.phasepoints[0].config[0])[1][0]
            b = read_frames(back.phasepoints[-1].config[0])[1][-1]
            d = a[:, :3] - b[:, :3]
            error = np.abs(d - 18.0 * np.round(d / 18.0)).max()
            assert error < 1.0e-9 and np.abs(a[:, 3:] + b[:, 3:]).max() < 1.0e-8, error
            assert all(p.vel_rev for p in back.phasepoints)
            # The path must stop at the first frame that is out of the interfaces, but not at an interface.
            low, high = min(order), max(order)
            path, ok, _ = shoot(engine, (state, 0), False, False, (low, low, high), 21)
            assert path.length == 21 and not ok
            assert len(set(order)) > 2, "the order parameter is constant"
            limit = sorted(set(order))[-2]
            path, ok, _ = shoot(engine, (state, 0), False, False, (-1.0, 0.0, limit), 21)
            want = next(i for i, x in enumerate(order) if x > limit) + 1
            assert ok and path.length == want, (path.length, want)
            system = System()
            system.set_pos(fwd.phasepoints[5].config)
            assert engine.calculate_order(system) == [order[5]]
            _, kin = engine.modify_velocities(system, {"zero_momentum": True})
            n = len(a)
            vel = read_frames(system.config[0])[1][0][:, 3:]
            assert abs(vel.sum(axis=0)).max() < 1.0e-10 and abs(kin / (1.2 * n) - 1.0) < 0.2
            print(f"  infretis {kind:<12} forward and backward: position error {error:.1e}, lambda {low:.0f} to {high:.0f}: PASS")


if __name__ == "__main__":
    main()
