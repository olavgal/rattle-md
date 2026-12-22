#!/usr/bin/env python3
"""Patch an ESPResSo 5.0.2 source tree: the SHAKE step adds the position correction dx to the velocity
without the factor 1/dt (rattle.cpp, apply_positional_correction). Pass the time step and divide by it."""
import sys

root = sys.argv[1]
edits = {
    "src/core/rattle.hpp": [(
        "void correct_position_shake(CellStructure &cs, BoxGeometry const &box_geo,\n"
        "                            BondedInteractionsMap const &bonded_ias);",
        "void correct_position_shake(CellStructure &cs, BoxGeometry const &box_geo,\n"
        "                            BondedInteractionsMap const &bonded_ias,\n"
        "                            double time_step);")],
    "src/core/rattle.cpp": [(
        "static void apply_positional_correction(const ParticleRange &particles) {\n"
        "  boost::for_each(particles, [](Particle &p) {\n"
        "    p.pos() += p.rattle_params().correction;\n"
        "    p.v() += p.rattle_params().correction;",
        "static void apply_positional_correction(const ParticleRange &particles,\n"
        "                                        double time_step) {\n"
        "  boost::for_each(particles, [time_step](Particle &p) {\n"
        "    p.pos() += p.rattle_params().correction;\n"
        "    p.v() += p.rattle_params().correction / time_step;"), (
        "void correct_position_shake(CellStructure &cs, BoxGeometry const &box_geo,\n"
        "                            BondedInteractionsMap const &bonded_ias) {",
        "void correct_position_shake(CellStructure &cs, BoxGeometry const &box_geo,\n"
        "                            BondedInteractionsMap const &bonded_ias,\n"
        "                            double time_step) {"), (
        "    apply_positional_correction(particles);",
        "    apply_positional_correction(particles, time_step);")],
    "src/core/integrate.cpp": [(
        "      correct_position_shake(*cell_structure, *box_geo, *bonded_ias);",
        "      correct_position_shake(*cell_structure, *box_geo, *bonded_ias, time_step);")],
}
for rel, reps in edits.items():
    path = f"{root}/{rel}"
    s = open(path).read()
    for old, new in reps:
        if s.count(old) != 1:
            sys.exit(f"{rel}: expected 1 match, found {s.count(old)}: {old[:60]!r}")
        s = s.replace(old, new)
    open(path, "w").write(s)
    print("patched", rel)
