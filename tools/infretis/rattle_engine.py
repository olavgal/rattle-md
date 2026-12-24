"""An `infretis` engine for `md_sim` and `md_gpu`.

`md_sim` calculates the order parameter during the NVE simulation, and stops when it is out of the interfaces.
Example of the engine section in the `infretis` input:

    [engine]
    module = "rattle_engine.py"
    class = "RattleEngine"
    engine = "external"
    md_sim = "/path/to/md_sim"
    timestep = 0.005
    subcycles = 20
    temperature = 0.7
    options = "--engine cluster-f64 --threads 4 --potential lj-spline --order-param stillinger --r-bond 1.5 --n-min 5"
"""

import math
import os
import shlex
import subprocess

import numpy as np
from infretis.classes.engines.enginebase import EngineBase

# A configuration file has a header of `HEAD` bytes: `MAGIC`, then the first row of the state file.
# Each frame has `x y z vx vy vz` for each atom as `f64` values.
MAGIC = "RATTLEMD "
HEAD = 1024


def read_frames(path):
    """Give the header and the frames of a configuration file or of a state file."""
    with open(path, "rb") as fh:
        data = fh.read()
    if data.startswith(MAGIC.encode()):
        head = data[len(MAGIC) : HEAD].decode().strip()
        return head, np.frombuffer(data[HEAD:], dtype="<f8").reshape(-1, int(head.split()[0]), 6)
    rows = data.decode().splitlines()
    return rows[0], np.array([[float(x) for x in r.split()[:6]] for r in rows[1:] if r.strip()])[None]


def write_frames(path, head, data):
    """Write a configuration file. `data` contains the bytes of the frames."""
    with open(path, "wb") as fh:
        fh.write((MAGIC + head).ljust(HEAD).encode())
        fh.write(data)


class RattleEngine(EngineBase):
    """The `infretis` engine. All velocities have the mass and the units of the state file."""

    def __init__(self, md_sim, timestep, subcycles, temperature, options="", input_path="."):
        """`md_sim` is the path of `md_sim` or `md_gpu`. `options` contains the potential, the engine and the order parameter."""
        super().__init__("rattle-md NVE", timestep, subcycles)
        self.ext = "rattle"
        self.input_path = input_path
        self.md_sim = md_sim
        self.temperature = temperature
        self.options = shlex.split(options)
        self._beta = 1.0 / temperature

    def set_mdrun(self, md_items):
        """Set the folder of this worker."""
        self.exe_dir = md_items["exe_dir"]

    def _run(self, conf, steps, extra):
        """Start `md_sim` from the first frame of `conf`. The result is the list of `lambda` values."""
        head, frames = read_frames(conf)
        base = os.path.join(self.exe_dir, "rattle_run")
        with open(base + ".state", "w", encoding="utf-8") as fh:
            fh.write(head + "\n")
            fh.writelines(" ".join(repr(float(x)) for x in row) + " 0 0 0\n" for row in frames[0])
        cmd = [self.md_sim, "--load-state", base + ".state", "--dt", repr(self.timestep), "--equil", "0", "--comm-every", "0"]
        cmd += ["--steps", str(steps), "--print-every", str(max(steps, 1)), "--sample-every", str(self.subcycles)]
        res = subprocess.run([*cmd, "--lambda-trace", base + ".lambda", *self.options, *extra], capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"{self.description}: {' '.join(cmd)}\n{res.stderr}")
        with open(base + ".lambda", encoding="utf-8") as fh:
            return head, [float(line.split()[1]) for line in fh]

    def calculate_order(self, system, xyz=None, vel=None, box=None):
        """Give `lambda` of the configuration of `system`."""
        conf = self.dump_config(system.config, deffnm="order_conf")
        return [self._run(conf, 0, [])[1][0]]

    def _propagate_from(self, name, path, system, ens_set, msg_file, reverse=False):
        left, _, right = ens_set["interfaces"]
        # `infretis` stops if `lambda < left` or `lambda > right`, and `md_sim` also stops at the limits.
        limits = f"{math.nextafter(left, -math.inf)!r}:{math.nextafter(right, math.inf)!r}"
        raw = os.path.join(self.exe_dir, name + ".raw")
        extra = ["--stop-lambda", limits]
        extra += ["--traj", raw, "--traj-every", str(self.subcycles), "--traj-format", "f64"]
        first = read_frames(system.config[0])[1][0]
        head, trace = self._run(system.config[0], (path.maxlen - 1) * self.subcycles, extra)
        with open(raw, "rb") as fh:
            data = first.astype("<f8").tobytes() + fh.read()
        self._removefile(raw)
        traj = os.path.join(self.exe_dir, f"{name}.{self.ext}")
        write_frames(traj, head, data)
        status, success = "No frames", False
        for i, value in enumerate(trace):
            msg_file.write(f"{i} {value}")
            point = self.snapshot_to_system(system, {"order": [value], "config": (traj, i), "vel_rev": reverse})
            status, success, stop = self.add_to_path(path, point, left, right)
            if stop:
                break
        return success, status

    def _extract_frame(self, traj_file, idx, out_file):
        head, frames = read_frames(traj_file)
        write_frames(out_file, head, frames[idx].astype("<f8").tobytes())

    def _read_configuration(self, filename):
        head, frames = read_frames(filename)
        w = head.split()
        # A box that is not a cube has three lengths, thus the header has 12 columns.
        box = np.array([float(x) for x in (w[1:4] if len(w) >= 12 else [w[1]] * 3)])
        return frames[0][:, :3], frames[0][:, 3:], box, None

    def _reverse_velocities(self, filename, outfile):
        head, frames = read_frames(filename)
        write_frames(outfile, head, (frames[0] * [1, 1, 1, -1, -1, -1]).astype("<f8").tobytes())

    def modify_velocities(self, system, vel_settings):
        """Give all atoms new velocities from the Maxwell distribution. The total momentum is zero."""
        head, frames = read_frames(self.dump_frame(system))
        pos, old = frames[0][:, :3], frames[0][:, 3:]
        w = head.split()
        mass = float(w[8 if len(w) >= 12 else 6])
        vel, _ = self.draw_maxwellian_velocities(old, np.full((len(old), 1), mass), self.beta)
        if vel_settings.get("zero_momentum", True):
            vel = vel - vel.mean(axis=0)
        out = os.path.join(self.exe_dir, f"genvel.{self.ext}")
        write_frames(out, head, np.hstack([pos, vel]).astype("<f8").tobytes())
        kin_old, kin_new = (0.5 * mass * float((v * v).sum()) for v in (old, vel))
        system.set_pos((out, 0))
        system.ekin = kin_new
        return (kin_new - kin_old if kin_old > 0.0 else math.inf), kin_new
