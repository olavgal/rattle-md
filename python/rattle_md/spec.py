"""Declarative specification builders for `rattle` simulations."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def schema() -> dict[str, Any]:
    """Return the JSON Schema dictionary for simulation specifications."""
    path = _repo_root() / "schema" / "simulation.schema.json"
    return json.loads(path.read_text(encoding="utf-8"))


def available_models() -> list[str]:
    """Return the sorted names of bundled `.itp` model files in `models/`."""
    models_dir = _repo_root() / "models"
    if not models_dir.is_dir():
        return []
    return sorted(p.name for p in models_dir.glob("*.itp"))


@dataclass
class Species:
    """Inline single-atom species parameters."""

    name: str
    mass: float
    sigma: float
    epsilon: float
    charge: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "mass": float(self.mass),
            "sigma": float(self.sigma),
            "epsilon": float(self.epsilon),
            "charge": float(self.charge),
        }


@dataclass
class PairOverride:
    """Explicit Lennard-Jones pair parameters between two named atom types."""

    a: str
    b: str
    sigma: float
    epsilon: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "a": self.a,
            "b": self.b,
            "sigma": float(self.sigma),
            "epsilon": float(self.epsilon),
        }


@dataclass
class CSVR:
    """Canonical sampling thermostat (Bussi, Donadio, and Parrinello 2007)."""

    temperature: float | None = None
    tau: float | None = None
    every: int = 10

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"type": "csvr", "every": int(self.every)}
        if self.temperature is not None:
            out["temperature"] = float(self.temperature)
        if self.tau is not None:
            out["tau"] = float(self.tau)
        return out


@dataclass
class MonteCarloBarostat:
    """Constant pressure with Monte Carlo moves of the volume. It needs a thermostat."""

    pressure: float
    every: int = 25
    scaling: str = "isotropic"

    def to_dict(self) -> dict[str, Any]:
        return {"type": "monte-carlo", "pressure": float(self.pressure), "every": int(self.every), "scaling": self.scaling}


@dataclass
class Electrostatics:
    """Long-range electrostatics parameters."""

    method: str = "auto"
    rtol: float = 1e-5
    alpha: float | None = None
    grid: list[int] | str = "auto"
    fourier_spacing: float | None = None
    coulomb_const: float | None = None
    pme_every: int = 1

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "method": self.method,
            "rtol": float(self.rtol),
            "grid": self.grid,
            "pme_every": int(self.pme_every),
        }
        if self.fourier_spacing is not None:
            out["fourier_spacing"] = float(self.fourier_spacing)
        if self.alpha is not None:
            out["alpha"] = float(self.alpha)
        if self.coulomb_const is not None:
            out["coulomb_const"] = float(self.coulomb_const)
        return out


@dataclass
class Analysis:
    """On-the-fly thermodynamic and interfacial analysis options."""

    sample_every: int = 0
    pressure_tensor: bool = False
    mode: str = "none"
    bin_width: float = 0.2
    widom: int = 0
    out: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "sample_every": int(self.sample_every),
            "pressure_tensor": bool(self.pressure_tensor),
            "mode": self.mode,
            "bin_width": float(self.bin_width),
            "widom": int(self.widom),
        }
        if self.out is not None:
            out["out"] = str(self.out)
        return out


@dataclass
class Simulation:
    """Declarative simulation specification matching `schema/simulation.schema.json`."""

    units: str = "real"
    cutoff: float = 0.9
    dt: float = 0.002
    steps: int = 1000
    equil_steps: int = 0
    equil_tau: float | None = None
    potential: str = "lj-cut"
    combining: str | None = None
    constraints: str | None = None
    include: list[str] = field(default_factory=list)
    species: list[Species] = field(default_factory=list)
    pairs: list[PairOverride] = field(default_factory=list)
    electrostatics: Electrostatics | None = None
    structure: str | Path | None = None
    box: list[float] | tuple[float, float, float] | None = None
    density: float | None = None
    enlarge_box: list[float] | tuple[float, float, float] | None = None
    temperature: float | None = None
    seed: int = 42
    mc_sweeps: int | None = None
    components: dict[str, int] | list[tuple[str, int]] = field(default_factory=dict)
    integrator: str = "velocity-verlet"
    comm_every: int = 100
    lambda_param: float | None = None
    thermostat: CSVR | None = None
    barostat: MonteCarloBarostat | None = None
    backend: str = "auto"
    precision: str | None = None
    threads: int = 0
    deterministic: bool = False
    self_check: bool = True
    list_move: float = 1.0
    skin: float | None = None
    skin_outer: float | None = None
    skin_inner: float | None = None
    gpu_index: int | None = None
    spv_dir: str | Path | None = None
    print_every: int = 100
    write_final: str | Path | None = None
    trajectory: str | Path | None = None
    trajectory_every: int = 100
    analysis: Analysis | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize the simulation to a schema-compliant dictionary."""
        engine: dict[str, Any] = {
            "backend": self.backend,
            "threads": int(self.threads),
            "deterministic": bool(self.deterministic),
            "self_check": bool(self.self_check),
            "list_move": float(self.list_move),
        }
        if self.precision is not None:
            engine["precision"] = self.precision
        if self.skin is not None:
            engine["skin"] = float(self.skin)
        if self.skin_outer is not None:
            engine["skin_outer"] = float(self.skin_outer)
        if self.skin_inner is not None:
            engine["skin_inner"] = float(self.skin_inner)
        if self.gpu_index is not None:
            engine["gpu_index"] = int(self.gpu_index)
        if self.spv_dir is not None:
            engine["spv_dir"] = str(self.spv_dir)

        ff: dict[str, Any] = {
            "potential": self.potential,
            "cutoff": float(self.cutoff),
            "include": [str(p) for p in self.include],
            "species": [s.to_dict() for s in self.species],
            "pairs": [p.to_dict() for p in self.pairs],
        }

        if self.combining is not None:
            ff["combining"] = self.combining
        if self.constraints is not None:
            ff["constraints"] = self.constraints

        sys_dict: dict[str, Any] = {"seed": int(self.seed)}
        if self.structure is not None:
            sys_dict["structure"] = str(self.structure)
        if self.box is not None:
            sys_dict["box"] = [float(x) for x in self.box]
        if self.density is not None:
            sys_dict["density"] = float(self.density)
        if self.enlarge_box is not None:
            sys_dict["enlarge_box"] = [float(x) for x in self.enlarge_box]
        if self.temperature is not None:
            sys_dict["temperature"] = float(self.temperature)
        if self.mc_sweeps is not None:
            sys_dict["mc_sweeps"] = int(self.mc_sweeps)
        comp_items = (
            list(self.components.items())
            if isinstance(self.components, dict)
            else list(self.components)
        )
        if comp_items:
            sys_dict["components"] = [
                {"molecule": str(mol), "count": int(cnt)} for mol, cnt in comp_items
            ]

        integ: dict[str, Any] = {
            "type": self.integrator,
            "dt": float(self.dt),
            "equil_steps": int(self.equil_steps),
            "steps": int(self.steps),
            "comm_every": int(self.comm_every),
        }
        if self.equil_tau is not None:
            integ["equil_tau"] = float(self.equil_tau)
        if self.lambda_param is not None:
            integ["lambda"] = float(self.lambda_param)
        if self.thermostat is not None:
            integ["thermostat"] = self.thermostat.to_dict()
        if self.barostat is not None:
            integ["barostat"] = self.barostat.to_dict()

        output: dict[str, Any] = {
            "print_every": int(self.print_every),
            "format": "json",
            "trajectory_every": int(self.trajectory_every),
        }
        if self.write_final is not None:
            output["write_final"] = str(self.write_final)
        if self.trajectory is not None:
            output["trajectory"] = str(self.trajectory)

        doc: dict[str, Any] = {
            "units": self.units,
            "engine": engine,
            "forcefield": ff,
            "system": sys_dict,
            "integrator": integ,
            "output": output,
        }
        if self.electrostatics is not None:
            doc["electrostatics"] = self.electrostatics.to_dict()
        if self.analysis is not None:
            doc["analysis"] = self.analysis.to_dict()
        return doc

    def to_json(self, indent: int = 2) -> str:
        """Return a JSON string representing the specification."""
        return json.dumps(self.to_dict(), indent=indent) + "\n"

    def save(self, path: str | Path) -> Path:
        """Write the specification as JSON to `path`."""
        target = Path(path)
        target.write_text(self.to_json(), encoding="utf-8")
        return target

    def check(self, binary: str | Path | None = None):
        """Validate the specification with `rattle check --json`."""
        from .runner import check_spec

        return check_spec(self, binary=binary)

    def run(self, binary: str | Path | None = None, gpu: bool = False):
        """Execute the simulation with `rattle run --json`."""
        from .runner import run_spec

        return run_spec(self, binary=binary, gpu=gpu)
