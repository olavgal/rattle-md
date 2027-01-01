"""Standard molecular coordinate file readers and writers (`.gro`, `.pdb`, `.xyz`)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Atom:
    """One atom entry in a molecular coordinate file."""

    name: str
    pos: tuple[float, float, float]
    vel: tuple[float, float, float] | None = None
    resnr: int = 1
    resname: str = "MOL"
    element: str = ""


@dataclass
class Structure:
    """Coordinate snapshot with optional orthorhombic box dimensions."""

    atoms: list[Atom]
    box: tuple[float, float, float] | None = None
    title: str = "rattle-md structure"


def _element(name: str) -> str:
    """Give the element from the name of an atom, as the `rattle` program does."""
    letters = ""
    for c in name.lstrip("0123456789"):
        if not (c.isascii() and c.isalpha()):
            break
        letters += c
    up = letters.upper()
    for start, element in (("OW", "O"), ("HW", "H"), ("MW", "M"), ("CL", "Cl"), ("NA", "Na"), ("AR", "Ar"), ("KR", "Kr")):
        if up.startswith(start):
            return element
    return letters[:2] or "X"


def _vector(words: list[str], scale: float = 1.0) -> tuple[float, float, float]:
    x, y, z = (float(w) * scale for w in words)
    if not all(math.isfinite(v) for v in (x, y, z)):
        raise ValueError(f"a coordinate is not finite: {words}")
    return x, y, z


def read_gro(path: str | Path) -> Structure:
    """Read a GROMACS `.gro` file (coordinates in `nm`, velocities in `nm/ps`)."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    if len(lines) < 3:
        raise ValueError("GRO file has fewer than 3 lines")
    title = lines[0].strip()
    n_atoms = int(lines[1].strip())
    if n_atoms < 0 or len(lines) < n_atoms + 3:
        raise ValueError(f"GRO file declares {n_atoms} atoms but only has {len(lines)} lines")
    # The distance between the decimal points gives the width of a number.
    dots = [k for k, c in enumerate(lines[2]) if c == "." and k >= 20] if n_atoms else []
    w = dots[1] - dots[0] if len(dots) >= 2 else 8
    atoms: list[Atom] = []
    for line in lines[2 : 2 + n_atoms]:
        words = [line[20 + k * w : 20 + (k + 1) * w] for k in range(6)]
        vel = _vector(words[3:]) if line[20 + 3 * w :].strip() else None
        atoms.append(
            Atom(
                name=line[10:15].strip(),
                pos=_vector(words[:3]),
                vel=vel,
                resnr=int(line[0:5].strip() or "1"),
                resname=line[5:10].strip(),
            )
        )
    cols = [float(c) for c in lines[2 + n_atoms].split()]
    if len(cols) < 3 or not all(math.isfinite(c) for c in cols):
        raise ValueError("the last line of a GRO file must have the sides of the box")
    if any(abs(c) > 1e-9 for c in cols[3:]):
        raise ValueError("triclinic GRO boxes are not supported")
    return Structure(atoms=atoms, box=(cols[0], cols[1], cols[2]), title=title)


def write_gro(path: str | Path, structure: Structure) -> None:
    """Write a GROMACS `.gro` file (coordinates in `nm`, optional velocities in `nm/ps`)."""
    out = [structure.title or "rattle-md structure", f"{len(structure.atoms):5d}"]
    for i, a in enumerate(structure.atoms, start=1):
        resnr = a.resnr % 100_000
        atomnr = i % 100_000
        if a.vel is not None:
            out.append(
                f"{resnr:5d}{a.resname[:5]:<5}{a.name[:5]:>5}{atomnr:5d}"
                f"{a.pos[0]:8.3f}{a.pos[1]:8.3f}{a.pos[2]:8.3f}"
                f"{a.vel[0]:8.4f}{a.vel[1]:8.4f}{a.vel[2]:8.4f}"
            )
        else:
            out.append(
                f"{resnr:5d}{a.resname[:5]:<5}{a.name[:5]:>5}{atomnr:5d}"
                f"{a.pos[0]:8.3f}{a.pos[1]:8.3f}{a.pos[2]:8.3f}"
            )
    bx, by, bz = structure.box or (0.0, 0.0, 0.0)
    out.append(f"{bx:10.5f}{by:10.5f}{bz:10.5f}")
    Path(path).write_text("\n".join(out) + "\n", encoding="utf-8")


def read_pdb(path: str | Path, real_units: bool = True) -> Structure:
    """Read a PDB file, converting Angstrom to `nm` when `real_units` is true."""
    scale = 0.1 if real_units else 1.0
    title = ""
    box = None
    atoms: list[Atom] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.startswith("TITLE") and not title:
            title = line[10:].strip()
        elif line.startswith("CRYST1") and len(line) >= 33:
            box = _vector([line[6:15], line[15:24], line[24:33]], scale)
            if not all(abs(float(line[k : k + 7]) - 90.0) <= 1e-3 for k in (33, 40, 47) if line[k : k + 7].strip()):
                raise ValueError("only PDB boxes with angles of 90 degrees are supported")
        elif line.startswith(("ATOM  ", "HETATM")):
            name = line[12:16].strip()
            resname = line[17:21].strip()
            resnr = int(line[22:26].strip() or "1")
            pos = _vector([line[30:38], line[38:46], line[46:54]], scale)
            elem = line[76:78].strip() if len(line) >= 78 else ""
            atoms.append(
                Atom(name=name, pos=pos, resnr=resnr, resname=resname, element=elem)
            )
        elif line.startswith("ENDMDL") and atoms:
            break
    return Structure(atoms=atoms, box=box, title=title)


def write_pdb(path: str | Path, structure: Structure, real_units: bool = True) -> None:
    """Write a PDB file, converting `nm` to Angstrom when `real_units` is true."""
    scale = 10.0 if real_units else 1.0
    out = [f"TITLE     {structure.title or 'rattle-md structure'}"]
    if structure.box is not None:
        bx, by, bz = structure.box
        out.append(
            f"CRYST1{bx * scale:9.3f}{by * scale:9.3f}{bz * scale:9.3f}"
            "  90.00  90.00  90.00 P 1           1"
        )
    for i, a in enumerate(structure.atoms, start=1):
        serial = i % 100_000
        resnr = a.resnr % 10_000
        elem = (a.element or _element(a.name)).rjust(2)[:2]
        out.append(
            f"ATOM  {serial:5d} {a.name[:4]:<4} {a.resname[:4]:<4}A{resnr:4d}    "
            f"{a.pos[0] * scale:8.3f}{a.pos[1] * scale:8.3f}{a.pos[2] * scale:8.3f}"
            f"  1.00  0.00          {elem:>2}"
        )
    out.append("END")
    Path(path).write_text("\n".join(out) + "\n", encoding="utf-8")


def read_xyz(path: str | Path, real_units: bool = True) -> Structure:
    """Read `.xyz` or Extended XYZ `.extxyz` coordinates."""
    scale = 0.1 if real_units else 1.0
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    if len(lines) < 2:
        raise ValueError("XYZ file has fewer than 2 lines")
    n_atoms = int(lines[0].strip())
    comment = lines[1].strip()
    box = None
    if 'Lattice="' in comment:
        raw = comment.split('Lattice="', 1)[1].split('"', 1)[0]
        nums = [float(x) for x in raw.split()]
        if len(nums) == 9 and any(abs(nums[k]) > 1e-9 for k in (1, 2, 3, 5, 6, 7)):
            raise ValueError("triclinic XYZ boxes are not supported")
        if len(nums) not in (3, 9) or not all(math.isfinite(x) for x in nums):
            raise ValueError(f"Lattice needs 3 or 9 numbers, and has {len(nums)}")
        sides = nums if len(nums) == 3 else nums[::4]
        box = (sides[0] * scale, sides[1] * scale, sides[2] * scale)
    # The columns: without `Properties`, a line has only the name and the position.
    first, total = {"species": 0, "pos": 1}, 4
    if "Properties=" in comment:
        raw = comment.split("Properties=", 1)[1]
        raw = raw[1:].split('"', 1)[0] if raw.startswith('"') else raw.split()[0]
        items = raw.split(":")
        first, total = {}, 0
        for name, count in zip(items[::3], items[2::3]):
            first[name] = total
            total += int(count)
        counts = dict(zip(items[::3], items[2::3]))
        expected = {"species": "1", "pos": "3", "vel": "3", "velo": "3", "velocities": "3"}
        if any(counts.get(name, number) != number for name, number in expected.items()):
            raise ValueError(f"Properties '{raw}' has a wrong number of columns")
        if "species" not in first or "pos" not in first:
            raise ValueError(f"Properties '{raw}' must contain species and pos")
    velocity = next((first[k] for k in ("vel", "velo", "velocities") if k in first), None)
    atoms: list[Atom] = []
    for idx, line in enumerate(lines[2 : 2 + n_atoms], start=1):
        cols = line.split()
        if len(cols) != total:
            raise ValueError(f"XYZ line {idx + 2} has {len(cols)} columns, and {total} are necessary")
        name, p = cols[first["species"]], first["pos"]
        vel = None if velocity is None else _vector(cols[velocity : velocity + 3], scale)
        atoms.append(Atom(name=name, pos=_vector(cols[p : p + 3], scale), vel=vel, resnr=idx, resname=name))
    if len(atoms) != n_atoms:
        raise ValueError(f"XYZ file declares {n_atoms} atoms, and has {len(atoms)}")
    return Structure(atoms=atoms, box=box, title=comment)


def write_xyz(path: str | Path, structure: Structure, real_units: bool = True) -> None:
    """Write Extended XYZ coordinates with optional velocities."""
    scale = 10.0 if real_units else 1.0
    has_vel = all(a.vel is not None for a in structure.atoms)
    out = [str(len(structure.atoms))]
    props = "Properties=species:S:1:pos:R:3:vel:R:3" if has_vel else "Properties=species:S:1:pos:R:3"
    if structure.box is not None:
        bx, by, bz = structure.box
        out.append(
            f'Lattice="{bx * scale:.8f} 0 0 0 {by * scale:.8f} 0 0 0 {bz * scale:.8f}" '
            f'{props} pbc="T T T"'
        )
    else:
        out.append(props)
    for a in structure.atoms:
        if has_vel and a.vel is not None:
            out.append(
                f"{a.name:<4} {a.pos[0] * scale:14.8f} {a.pos[1] * scale:14.8f} {a.pos[2] * scale:14.8f} "
                f"{a.vel[0] * scale:14.8f} {a.vel[1] * scale:14.8f} {a.vel[2] * scale:14.8f}"
            )
        else:
            out.append(
                f"{a.name:<4} {a.pos[0] * scale:14.8f} {a.pos[1] * scale:14.8f} {a.pos[2] * scale:14.8f}"
            )
    Path(path).write_text("\n".join(out) + "\n", encoding="utf-8")


def read_structure(path: str | Path, real_units: bool = True) -> Structure:
    """Dispatch structure reading by file extension."""
    ext = Path(path).suffix.lower()
    if ext == ".gro":
        return read_gro(path)
    if ext in (".pdb", ".ent"):
        return read_pdb(path, real_units=real_units)
    if ext in (".xyz", ".extxyz"):
        return read_xyz(path, real_units=real_units)
    raise ValueError(f"unsupported structure extension '{ext}'")


def write_structure(path: str | Path, structure: Structure, real_units: bool = True) -> None:
    """Dispatch structure writing by file extension."""
    ext = Path(path).suffix.lower()
    if ext == ".gro":
        write_gro(path, structure)
    elif ext in (".pdb", ".ent"):
        write_pdb(path, structure, real_units=real_units)
    elif ext in (".xyz", ".extxyz"):
        write_xyz(path, structure, real_units=real_units)
    else:
        raise ValueError(f"unsupported structure extension '{ext}'")
