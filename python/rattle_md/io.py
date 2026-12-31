"""Standard molecular coordinate file readers and writers (`.gro`, `.pdb`, `.xyz`)."""

from __future__ import annotations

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


def read_gro(path: str | Path) -> Structure:
    """Read a GROMACS `.gro` file (coordinates in `nm`, velocities in `nm/ps`)."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    if len(lines) < 3:
        raise ValueError("GRO file has fewer than 3 lines")
    title = lines[0].strip()
    n_atoms = int(lines[1].strip())
    atoms: list[Atom] = []
    for line in lines[2 : 2 + n_atoms]:
        resnr = int(line[0:5].strip() or "1")
        resname = line[5:10].strip()
        name = line[10:15].strip()
        x = float(line[20:28])
        y = float(line[28:36])
        z = float(line[36:44])
        vel = None
        if len(line) >= 68 and line[44:68].strip():
            vel = (float(line[44:52]), float(line[52:60]), float(line[60:68]))
        atoms.append(Atom(name=name, pos=(x, y, z), vel=vel, resnr=resnr, resname=resname))
    cols = [float(c) for c in lines[2 + n_atoms].split()]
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
            box = (
                float(line[6:15]) * scale,
                float(line[15:24]) * scale,
                float(line[24:33]) * scale,
            )
        elif line.startswith(("ATOM  ", "HETATM")):
            name = line[12:16].strip()
            resname = line[17:20].strip()
            resnr = int(line[22:26].strip() or "1")
            x = float(line[30:38]) * scale
            y = float(line[38:46]) * scale
            z = float(line[46:54]) * scale
            elem = line[76:78].strip() if len(line) >= 78 else ""
            atoms.append(
                Atom(name=name, pos=(x, y, z), resnr=resnr, resname=resname, element=elem)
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
        elem = (a.element or a.name[:1]).rjust(2)[:2]
        out.append(
            f"ATOM  {serial:5d} {a.name[:4]:<4} {a.resname[:3]:>3} A{resnr:4d}    "
            f"{a.pos[0] * scale:8.3f}{a.pos[1] * scale:8.3f}{a.pos[2] * scale:8.3f}"
            f"  1.00  0.00          {elem:>2}"
        )
    out.append("END")
    Path(path).write_text("\n".join(out) + "\n", encoding="utf-8")


def read_xyz(path: str | Path, real_units: bool = True) -> Structure:
    """Read `.xyz` or Extended XYZ `.extxyz` coordinates."""
    scale = 0.1 if real_units else 1.0
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    n_atoms = int(lines[0].strip())
    comment = lines[1].strip()
    box = None
    if 'Lattice="' in comment:
        raw = comment.split('Lattice="', 1)[1].split('"', 1)[0]
        nums = [float(x) for x in raw.split()]
        if len(nums) == 9:
            box = (nums[0] * scale, nums[4] * scale, nums[8] * scale)
        elif len(nums) == 3:
            box = (nums[0] * scale, nums[1] * scale, nums[2] * scale)
    atoms: list[Atom] = []
    for idx, line in enumerate(lines[2 : 2 + n_atoms], start=1):
        cols = line.split()
        vel = None
        if len(cols) >= 7:
            vel = (float(cols[4]) * scale, float(cols[5]) * scale, float(cols[6]) * scale)
        atoms.append(
            Atom(
                name=cols[0],
                pos=(float(cols[1]) * scale, float(cols[2]) * scale, float(cols[3]) * scale),
                vel=vel,
                resnr=idx,
                resname=cols[0],
            )
        )
    return Structure(atoms=atoms, box=box, title=comment)


def write_xyz(path: str | Path, structure: Structure, real_units: bool = True) -> None:
    """Write Extended XYZ coordinates with optional velocities."""
    scale = 10.0 if real_units else 1.0
    has_vel = all(a.vel is not None for a in structure.atoms)
    out = [str(len(structure.atoms))]
    if structure.box is not None:
        bx, by, bz = structure.box
        props = "Properties=species:S:1:pos:R:3:vel:R:3" if has_vel else "Properties=species:S:1:pos:R:3"
        out.append(
            f'Lattice="{bx * scale:.8f} 0 0 0 {by * scale:.8f} 0 0 0 {bz * scale:.8f}" '
            f'{props} pbc="T T T"'
        )
    else:
        out.append(structure.title or "rattle-md structure")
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
