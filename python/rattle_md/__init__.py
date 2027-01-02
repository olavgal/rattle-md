"""Thin zero-dependency Python interface for the `rattle` molecular dynamics binary."""

from .io import Atom, Structure, read_gro, read_pdb, read_structure, read_xyz, write_gro, write_pdb, write_structure, write_xyz
from .runner import CheckResult, Diagnostic, RunResult, build_rattle, convert_structure, find_rattle
from .spec import Analysis, CSVR, Electrostatics, MonteCarloBarostat, PairOverride, Simulation, Species, available_models, schema

__all__ = [
    "Analysis",
    "Atom",
    "CSVR",
    "MonteCarloBarostat",
    "CheckResult",
    "Diagnostic",
    "Electrostatics",
    "PairOverride",
    "RunResult",
    "Simulation",
    "Species",
    "Structure",
    "available_models",
    "build_rattle",
    "convert_structure",
    "find_rattle",
    "read_gro",
    "read_pdb",
    "read_structure",
    "read_xyz",
    "schema",
    "write_gro",
    "write_pdb",
    "write_structure",
    "write_xyz",
]
