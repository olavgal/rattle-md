//! Native readers and writers for standard molecular structure and topology formats.
//!
//! Supported coordinate formats:
//! - GROMACS `.gro` (positions in nm, optional velocities in nm/ps, orthorhombic box in nm)
//! - Protein Data Bank `.pdb` (`CRYST1` and `ATOM`/`HETATM` records, converted between Angstrom and nm)
//! - `.xyz` and Extended XYZ `.extxyz` (`Lattice="..."` and optional velocities)
//! - Full-precision `rattle-md` `.state`
//!
//! Supported topology format:
//! - GROMACS `.itp` / `.top` (`[ atomtypes ]`, `[ nonbond_params ]`, `[ moleculetype ]`,
//!   `[ atoms ]`, `[ bonds ]`, `[ angles ]`, `[ settles ]`, `[ virtual_sites3 ]`,
//!   `[ exclusions ]`, and `[ molecules ]`).

use md::Vec3;
use md::topology::Torsion;
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

/// One atom record in a coordinate file.
#[derive(Clone)]
pub struct AtomRecord {
    pub resnr: usize,
    pub resname: String,
    pub name: String,
    pub element: String,
    pub pos: Vec3,
    pub vel: Option<Vec3>,
    pub charge: Option<f64>,
}

/// Complete coordinate snapshot read from or written to a standard structure file.
#[derive(Clone)]
pub struct Structure {
    pub title: String,
    pub box_len: Option<Vec3>,
    pub atoms: Vec<AtomRecord>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoordFormat {
    Gro,
    Pdb,
    Xyz,
    State,
}

impl CoordFormat {
    pub fn from_path(path: &Path) -> Result<CoordFormat, String> {
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_default();
        match ext.as_str() {
            "gro" => Ok(CoordFormat::Gro),
            "pdb" | "ent" => Ok(CoordFormat::Pdb),
            "xyz" | "extxyz" => Ok(CoordFormat::Xyz),
            "state" => Ok(CoordFormat::State),
            other => Err(format!(
                "unsupported coordinate format '.{other}' (use .gro, .pdb, .xyz, .extxyz, or .state)"
            )),
        }
    }
}

/// Reads coordinates from `.gro`, `.pdb`, `.xyz`/`.extxyz`, or `.state`.
/// When `real_units` is true, `.pdb` and `.xyz` Angstrom coordinates are scaled to nm (`0.1`).
pub fn read_structure(path: &Path, real_units: bool) -> Result<Structure, String> {
    let text = fs::read_to_string(path)
        .map_err(|e| format!("failed to read '{}': {e}", path.display()))?;
    match CoordFormat::from_path(path)? {
        CoordFormat::Gro => parse_gro(&text),
        CoordFormat::Pdb => parse_pdb(&text, real_units),
        CoordFormat::Xyz => parse_xyz(&text, real_units),
        CoordFormat::State => parse_state(&text),
    }
}

/// Writes coordinates to `.gro`, `.pdb`, `.xyz`/`.extxyz`, or `.state`.
pub fn write_structure(path: &Path, structure: &Structure, real_units: bool) -> Result<(), String> {
    let content = match CoordFormat::from_path(path)? {
        CoordFormat::Gro => format_gro(structure)?,
        CoordFormat::Pdb => format_pdb(structure, real_units)?,
        CoordFormat::Xyz => format_xyz(structure, real_units),
        CoordFormat::State => format_state(structure)?,
    };
    fs::write(path, content).map_err(|e| format!("failed to write '{}': {e}", path.display()))
}

/// Gives the finite number in the columns `a..b` of a line. `None` if the line has no such columns, or no number there.
fn column(line: &str, a: usize, b: usize) -> Option<f64> {
    line.get(a..b)?
        .trim()
        .parse::<f64>()
        .ok()
        .filter(|x| x.is_finite())
}

fn column_text(line: &str, a: usize, b: usize) -> String {
    line.get(a..b.min(line.len()))
        .unwrap_or("")
        .trim()
        .to_string()
}

fn finite(tok: &str) -> Option<f64> {
    tok.parse::<f64>().ok().filter(|x| x.is_finite())
}

pub fn parse_gro(text: &str) -> Result<Structure, String> {
    let lines: Vec<&str> = text.lines().collect();
    if lines.len() < 3 {
        return Err("GRO file has fewer than 3 lines".to_string());
    }
    let title = lines[0].trim().to_string();
    let n_atoms: usize = lines[1]
        .trim()
        .parse()
        .map_err(|_| format!("invalid atom count in GRO line 2: '{}'", lines[1].trim()))?;
    if lines.len() - 3 < n_atoms {
        return Err(format!(
            "GRO file declares {n_atoms} atoms but only has {} lines",
            lines.len()
        ));
    }
    // The distance between the decimal points gives the width of a number: 8 for 3 decimals, and more for a file with a high precision.
    let width = lines[2..2 + n_atoms].first().map_or(8, |line| {
        let dots: Vec<usize> = (20..line.len())
            .filter(|&k| line.as_bytes()[k] == b'.')
            .collect();
        if dots.len() >= 2 {
            dots[1] - dots[0]
        } else {
            8
        }
    });
    let mut atoms = Vec::with_capacity(n_atoms);
    for (idx, line) in lines[2..2 + n_atoms].iter().enumerate() {
        let num = |k: usize| column(line, 20 + k * width, (20 + (k + 1) * width).min(line.len()));
        let axis = |k: usize| {
            num(k).ok_or_else(|| {
                format!(
                    "GRO line {}: invalid {} coordinate",
                    idx + 3,
                    ["x", "y", "z"][k]
                )
            })
        };
        let pos = Vec3::new(axis(0)?, axis(1)?, axis(2)?);
        let has_vel = line
            .get(20 + 3 * width..)
            .is_some_and(|rest| !rest.trim().is_empty());
        let vel = if has_vel {
            match (num(3), num(4), num(5)) {
                (Some(a), Some(b), Some(c)) => Some(Vec3::new(a, b, c)),
                _ => return Err(format!("GRO line {}: invalid velocity", idx + 3)),
            }
        } else {
            None
        };
        let name = column_text(line, 10, 15);
        atoms.push(AtomRecord {
            resnr: column_text(line, 0, 5).parse().unwrap_or(1),
            resname: column_text(line, 5, 10),
            element: infer_element(&name),
            name,
            pos,
            vel,
            charge: None,
        });
    }
    let box_cols: Vec<f64> = lines[2 + n_atoms]
        .split_ascii_whitespace()
        .map(|t| finite(t).ok_or_else(|| format!("invalid number '{t}' in the GRO box line")))
        .collect::<Result<_, _>>()?;
    if box_cols.len() < 3 {
        return Err("GRO box vector line must contain at least 3 numbers".to_string());
    }
    if box_cols[3..].iter().any(|&v| v.abs() > 1e-9) {
        return Err("triclinic GRO boxes are not supported; use an orthorhombic box".to_string());
    }
    let b = Vec3::new(box_cols[0], box_cols[1], box_cols[2]);
    Ok(Structure {
        title,
        // A box of zeros means that the file has no box.
        box_len: if b.norm_sq() > 0.0 { Some(b) } else { None },
        atoms,
    })
}

pub fn format_gro(structure: &Structure) -> Result<String, String> {
    fits(structure, 1.0, ".gro")?;
    use std::fmt::Write as _;
    let mut out = String::new();
    let title = if structure.title.is_empty() {
        "rattle-md structure"
    } else {
        &structure.title
    };
    let _ = writeln!(out, "{title}");
    let _ = writeln!(out, "{:>5}", structure.atoms.len());
    for (i, a) in structure.atoms.iter().enumerate() {
        let resnr = a.resnr % 100_000;
        let atomnr = (i + 1) % 100_000;
        let res: String = a.resname.chars().take(5).collect();
        let name: String = a.name.chars().take(5).collect();
        if let Some(v) = a.vel {
            let _ = writeln!(
                out,
                "{resnr:>5}{res:<5}{name:>5}{atomnr:>5}{:8.3}{:8.3}{:8.3}{:8.4}{:8.4}{:8.4}",
                a.pos.x, a.pos.y, a.pos.z, v.x, v.y, v.z
            );
        } else {
            let _ = writeln!(
                out,
                "{resnr:>5}{res:<5}{name:>5}{atomnr:>5}{:8.3}{:8.3}{:8.3}",
                a.pos.x, a.pos.y, a.pos.z
            );
        }
    }
    let b = structure.box_len.unwrap_or(Vec3::new(0.0, 0.0, 0.0));
    let _ = writeln!(out, "{:10.5}{:10.5}{:10.5}", b.x, b.y, b.z);
    Ok(out)
}

/// The columns of `.gro` and `.pdb` files have 8 characters. A longer number would move into the next column.
fn fits(structure: &Structure, scale: f64, format: &str) -> Result<(), String> {
    let wide = |v: Vec3, digits: usize| {
        [v.x, v.y, v.z]
            .iter()
            .any(|x| format!("{:.digits$}", x * scale).len() > 8)
    };
    for (i, a) in structure.atoms.iter().enumerate() {
        if wide(a.pos, 3) || (format == ".gro" && a.vel.is_some_and(|v| wide(v, 4))) {
            return Err(format!(
                "atom {} has a position or velocity that is too large for a {format} file (use .extxyz or .state)",
                i + 1
            ));
        }
    }
    Ok(())
}

pub fn parse_pdb(text: &str, real_units: bool) -> Result<Structure, String> {
    let scale = if real_units { 0.1 } else { 1.0 }; // Angstrom -> nm
    let mut title = String::new();
    let mut box_len = None;
    let mut atoms = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        if line.starts_with("TITLE") && title.is_empty() {
            title = line.get(10..).unwrap_or("").trim().to_string();
        } else if line.starts_with("CRYST1") {
            let side = |k: usize| {
                column(line, 6 + 9 * k, 15 + 9 * k)
                    .ok_or_else(|| format!("PDB line {}: invalid CRYST1 side", idx + 1))
            };
            let sides = Vec3::new(side(0)?, side(1)?, side(2)?);
            for k in 0..3 {
                let text = column_text(line, 33 + 7 * k, 40 + 7 * k);
                let angle = finite(&text);
                if !text.is_empty() && !angle.is_some_and(|a| (a - 90.0).abs() <= 1e-3) {
                    return Err(format!(
                        "PDB line {}: the box has an angle of {text} degrees; only orthorhombic boxes are supported",
                        idx + 1
                    ));
                }
            }
            box_len = Some(sides * scale);
        } else if line.starts_with("ATOM  ") || line.starts_with("HETATM") {
            let axis = |k: usize| {
                column(line, 30 + 8 * k, 38 + 8 * k)
                    .ok_or_else(|| format!("PDB line {}: invalid {}", idx + 1, ["x", "y", "z"][k]))
            };
            let pos = Vec3::new(axis(0)?, axis(1)?, axis(2)?);
            let name = column_text(line, 12, 16);
            let elem = column_text(line, 76, 78);
            atoms.push(AtomRecord {
                resnr: column_text(line, 22, 26).parse().unwrap_or(1),
                // Many programs use the column after the residue name for a fourth character.
                resname: column_text(line, 17, 21),
                element: if elem.is_empty() {
                    infer_element(&name)
                } else {
                    // The format has `CL`, and the element is `Cl`.
                    let (first, rest) = elem.split_at(elem.len().min(1));
                    first.to_ascii_uppercase() + &rest.to_ascii_lowercase()
                },
                name,
                pos: pos * scale,
                vel: None,
                charge: None,
            });
        } else if line.starts_with("ENDMDL") && !atoms.is_empty() {
            break;
        }
    }
    if atoms.is_empty() {
        return Err("PDB file contains no ATOM or HETATM records".to_string());
    }
    Ok(Structure {
        title,
        box_len,
        atoms,
    })
}

pub fn format_pdb(structure: &Structure, real_units: bool) -> Result<String, String> {
    use std::fmt::Write as _;
    let scale = if real_units { 10.0 } else { 1.0 }; // nm -> Angstrom
    fits(structure, scale, ".pdb")?;
    let mut out = String::new();
    let title = if structure.title.is_empty() {
        "rattle-md structure"
    } else {
        &structure.title
    };
    let _ = writeln!(out, "TITLE     {title}");
    if let Some(b) = structure.box_len {
        let _ = writeln!(
            out,
            "CRYST1{:9.3}{:9.3}{:9.3}  90.00  90.00  90.00 P 1           1",
            b.x * scale,
            b.y * scale,
            b.z * scale
        );
    }
    for (i, a) in structure.atoms.iter().enumerate() {
        let serial = (i + 1) % 100_000;
        let resnr = a.resnr % 10_000;
        let res: String = a.resname.chars().take(4).collect();
        let name: String = a.name.chars().take(4).collect();
        let elem: String = a.element.chars().take(2).collect();
        let _ = writeln!(
            out,
            "ATOM  {serial:>5} {name:<4} {res:<4}A{resnr:>4}    {:8.3}{:8.3}{:8.3}  1.00  0.00          {elem:>2}",
            a.pos.x * scale,
            a.pos.y * scale,
            a.pos.z * scale
        );
    }
    out.push_str("END\n");
    Ok(out)
}

pub fn parse_xyz(text: &str, real_units: bool) -> Result<Structure, String> {
    let scale = if real_units { 0.1 } else { 1.0 }; // Angstrom -> nm for real units
    let lines: Vec<&str> = text.lines().collect();
    if lines.len() < 3 {
        return Err("XYZ file has fewer than 3 lines".to_string());
    }
    let n_atoms: usize = lines[0]
        .trim()
        .parse()
        .map_err(|_| format!("invalid atom count in XYZ line 1: '{}'", lines[0].trim()))?;
    if lines.len() < n_atoms + 2 {
        return Err(format!(
            "XYZ file declares {n_atoms} atoms but only has {} lines",
            lines.len()
        ));
    }
    let comment = lines[1].trim().to_string();
    let box_len = parse_extxyz_lattice(&comment, scale)?;
    let columns = XyzColumns::new(&comment)?;
    let mut atoms = Vec::with_capacity(n_atoms);
    for (idx, line) in lines[2..2 + n_atoms].iter().enumerate() {
        let cols: Vec<&str> = line.split_ascii_whitespace().collect();
        if cols.len() != columns.total {
            return Err(format!(
                "XYZ line {} has {} columns, and {} are necessary (more columns need `Properties=` in line 2)",
                idx + 3,
                cols.len(),
                columns.total
            ));
        }
        let vector = |first: usize, what: &str| -> Result<Vec3, String> {
            match (
                finite(cols[first]),
                finite(cols[first + 1]),
                finite(cols[first + 2]),
            ) {
                (Some(x), Some(y), Some(z)) => Ok(Vec3::new(x, y, z) * scale),
                _ => Err(format!("XYZ line {}: invalid {what}", idx + 3)),
            }
        };
        let name = cols[columns.species].to_string();
        atoms.push(AtomRecord {
            resnr: idx + 1,
            resname: String::new(),
            element: infer_element(&name),
            name,
            pos: vector(columns.pos, "position")?,
            vel: match columns.vel {
                Some(first) => Some(vector(first, "velocity")?),
                None => None,
            },
            charge: None,
        });
    }
    Ok(Structure {
        title: comment,
        box_len,
        atoms,
    })
}

/// The columns of an XYZ file. Extended XYZ gives them in line 2, for example `Properties=species:S:1:pos:R:3:vel:R:3`.
struct XyzColumns {
    species: usize,
    pos: usize,
    vel: Option<usize>,
    total: usize,
}

impl XyzColumns {
    fn new(comment: &str) -> Result<XyzColumns, String> {
        let Some((_, rest)) = comment.split_once("Properties=") else {
            return Ok(XyzColumns {
                species: 0,
                pos: 1,
                vel: None,
                total: 4,
            });
        };
        let text = match rest.strip_prefix('"') {
            Some(quoted) => quoted.split('"').next().unwrap_or(""),
            None => rest.split_ascii_whitespace().next().unwrap_or(""),
        };
        let items: Vec<&str> = text.split(':').collect();
        let (mut species, mut pos, mut vel, mut total) = (None, None, None, 0usize);
        for item in items.chunks(3) {
            let n = item
                .get(2)
                .and_then(|t| t.parse::<usize>().ok())
                .filter(|&n| (1..=1000).contains(&n))
                .ok_or_else(|| format!("invalid Properties '{text}' in XYZ line 2"))?;
            match (item[0], n) {
                ("species", 1) => species = Some(total),
                ("pos", 3) => pos = Some(total),
                ("vel" | "velo" | "velocities", 3) => vel = Some(total),
                _ => {}
            }
            total += n;
        }
        match (species, pos) {
            (Some(species), Some(pos)) => Ok(XyzColumns {
                species,
                pos,
                vel,
                total,
            }),
            _ => Err(format!(
                "Properties '{text}' in XYZ line 2 must contain species:S:1 and pos:R:3"
            )),
        }
    }
}

fn parse_extxyz_lattice(comment: &str, scale: f64) -> Result<Option<Vec3>, String> {
    let Some((_, rest)) = comment.split_once("Lattice=\"") else {
        return Ok(None);
    };
    let text = rest.split('"').next().unwrap_or("");
    let nums: Vec<f64> = text
        .split_ascii_whitespace()
        .map(|t| finite(t).ok_or_else(|| format!("invalid number '{t}' in Lattice")))
        .collect::<Result<_, _>>()?;
    match nums[..] {
        [x, y, z] => Ok(Some(Vec3::new(x, y, z) * scale)),
        [x, a, b, c, y, d, e, f, z] => {
            if [a, b, c, d, e, f].iter().any(|v| v.abs() > 1e-9) {
                return Err(
                    "triclinic XYZ boxes are not supported; use an orthorhombic box".to_string(),
                );
            }
            Ok(Some(Vec3::new(x, y, z) * scale))
        }
        _ => Err(format!(
            "Lattice needs 3 or 9 numbers, and has {}",
            nums.len()
        )),
    }
}

pub fn format_xyz(structure: &Structure, real_units: bool) -> String {
    use std::fmt::Write as _;
    let scale = if real_units { 10.0 } else { 1.0 };
    let has_vel = structure.atoms.iter().all(|a| a.vel.is_some());
    let mut out = String::new();
    let _ = writeln!(out, "{}", structure.atoms.len());
    let props = if has_vel {
        "Properties=species:S:1:pos:R:3:vel:R:3"
    } else {
        "Properties=species:S:1:pos:R:3"
    };
    if let Some(b) = structure.box_len {
        let _ = writeln!(
            out,
            "Lattice=\"{:.8} 0 0 0 {:.8} 0 0 0 {:.8}\" {props} pbc=\"T T T\"",
            b.x * scale,
            b.y * scale,
            b.z * scale
        );
    } else {
        let _ = writeln!(out, "{props}");
    }
    for a in &structure.atoms {
        let sym = if a.name.is_empty() {
            &a.element
        } else {
            &a.name
        };
        if has_vel {
            let v = a.vel.unwrap();
            let _ = writeln!(
                out,
                "{sym:<4} {:14.8} {:14.8} {:14.8} {:14.8} {:14.8} {:14.8}",
                a.pos.x * scale,
                a.pos.y * scale,
                a.pos.z * scale,
                v.x * scale,
                v.y * scale,
                v.z * scale
            );
        } else {
            let _ = writeln!(
                out,
                "{sym:<4} {:14.8} {:14.8} {:14.8}",
                a.pos.x * scale,
                a.pos.y * scale,
                a.pos.z * scale
            );
        }
    }
    out
}

pub fn parse_state(text: &str) -> Result<Structure, String> {
    let mut lines = text.lines().filter(|l| !l.trim().is_empty());
    let header = lines.next().ok_or("empty state file")?;
    let (n, params) = md::parse_state_header(header, None)?;
    let mut atoms = Vec::with_capacity(n);
    for (idx, line) in lines.enumerate() {
        let cols: Vec<f64> = line
            .split_ascii_whitespace()
            .map(|c| finite(c).ok_or_else(|| format!("bad state float '{c}'")))
            .collect::<Result<_, _>>()?;
        if cols.len() < 6 {
            return Err(format!("state row {} has fewer than 6 columns", idx + 1));
        }
        let charge = if cols.len() >= 10 {
            Some(cols[9])
        } else {
            None
        };
        atoms.push(AtomRecord {
            resnr: idx + 1,
            resname: "ATM".to_string(),
            name: "X".to_string(),
            element: "X".to_string(),
            pos: Vec3::new(cols[0], cols[1], cols[2]),
            vel: Some(Vec3::new(cols[3], cols[4], cols[5])),
            charge,
        });
    }
    if atoms.len() != n {
        return Err(format!(
            "state file header declares {n} atoms, found {}",
            atoms.len()
        ));
    }
    Ok(Structure {
        title: "rattle-md state".to_string(),
        box_len: Some(params.box_len),
        atoms,
    })
}

/// The header of a `.state` file has a cutoff, which must fit into the box. `rattle run` and `md_sim --cutoff` replace it.
/// Atoms without velocities get zeros, and `rattle run` then makes new velocities.
pub fn format_state(structure: &Structure) -> Result<String, String> {
    use std::fmt::Write as _;
    let b = structure
        .box_len
        .filter(|b| b.smallest() > 0.0)
        .ok_or("a .state file needs the box: use --box Lx,Ly,Lz")?;
    let mut out = format!(
        "{} {} {} 0.001 1.0 1.0 1.0 0.0 0.0 0.0\n",
        structure.atoms.len(),
        md::state_sides(b),
        (0.5 * b.smallest()).min(1.0)
    );
    let has_q = structure.atoms.iter().any(|a| a.charge.is_some());
    for a in &structure.atoms {
        let v = a.vel.unwrap_or(Vec3::new(0.0, 0.0, 0.0));
        let _ = write!(
            out,
            "{:.17e} {:.17e} {:.17e} {:.17e} {:.17e} {:.17e} 0.0 0.0 0.0",
            a.pos.x, a.pos.y, a.pos.z, v.x, v.y, v.z
        );
        if has_q {
            let _ = write!(out, " {:.17e}", a.charge.unwrap_or(0.0));
        }
        out.push('\n');
    }
    Ok(out)
}

/// The element of an atom, from its name in a structure file or a topology.
pub fn infer_element(name: &str) -> String {
    let letters: String = name
        .chars()
        .skip_while(|c| c.is_ascii_digit())
        .take_while(|c| c.is_ascii_alphabetic())
        .collect();
    let up = letters.to_ascii_uppercase();
    let known = match up.as_str() {
        "" => "X",
        "O" => "O",
        "H" => "H",
        _ if up.starts_with("OW") => "O",
        _ if up.starts_with("HW") => "H",
        _ if up.starts_with("MW") => "M",
        _ if up.starts_with("CL") => "Cl",
        _ if up.starts_with("NA") => "Na",
        _ if up.starts_with("AR") => "Ar",
        _ if up.starts_with("KR") => "Kr",
        _ => return letters.chars().take(2).collect(),
    };
    known.to_string()
}

// ----------------------------------------------------------------------------- GROMACS .itp / .top parser

/// A system with more atoms uses more memory than a computer has. Thus a larger number is an error in the input.
pub const MAX_ATOMS: usize = 50_000_000;

#[derive(Clone, Debug, PartialEq)]
pub struct ItpAtomType {
    pub mass: f64,
    pub sigma: f64,
    pub epsilon: f64,
    /// The name for `[ bondtypes ]`, `[ angletypes ]` and `[ dihedraltypes ]`.
    pub bonded: String,
}

#[derive(Clone, Debug)]
pub struct ItpPairOverride {
    pub a: String,
    pub b: String,
    pub sigma: f64,
    pub epsilon: f64,
}

#[derive(Clone, Debug)]
pub struct ItpAtom {
    pub atom_type: String,
    pub resname: String,
    pub atom_name: String,
    pub charge: f64,
    pub mass: Option<f64>,
}

#[derive(Clone, Debug)]
pub struct ItpBond {
    pub i: usize,
    pub j: usize,
    pub r0: f64,
    pub kb: f64,
    pub kind: BondKind,
}

/// The type of a bond in a molecule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BondKind {
    /// A line of `[ bonds ]`.
    Harmonic,
    /// A line of `[ constraints ]` with function type 1: a constant length. It makes exclusions as a bond does.
    Constant,
    /// Function type 2: the same without exclusions.
    ConstantWithoutExclusions,
    /// The force between the atoms 1 and 3 of an angle with function type 5 (Urey-Bradley). It is not a bond of the molecule.
    EndsOfAngle,
}

impl ItpBond {
    /// `true` if the line connects two atoms of the molecule.
    pub fn connects(&self) -> bool {
        self.kind != BondKind::EndsOfAngle
    }
}

#[derive(Clone, Debug)]
pub struct ItpAngle {
    pub i: usize,
    pub j: usize,
    pub k: usize,
    pub theta_deg: f64,
    pub ktheta: f64,
}

#[derive(Clone, Debug)]
pub struct ItpDihedral {
    pub atoms: [usize; 4],
    pub torsion: Torsion,
}

/// A line of `[ pairs ]`. Without `sigma` and `epsilon`, they come from `[ pairtypes ]` or from `gen-pairs`.
#[derive(Clone, Debug)]
pub struct ItpPair {
    pub i: usize,
    pub j: usize,
    pub lj: Option<(f64, f64)>,
}

#[derive(Clone, Debug)]
pub struct ItpSettle {
    pub o: usize,
    pub d_oh: f64,
    pub d_hh: f64,
}

/// A virtual site (see `md::VirtualSite`). A site on the line through two atoms has `k = i`.
#[derive(Clone, Debug)]
pub struct ItpVirtualSite {
    pub site: usize,
    pub i: usize,
    pub j: usize,
    pub k: usize,
    pub a: f64,
    pub b: f64,
    pub c: f64,
}

#[derive(Clone, Debug)]
pub struct ItpMolecule {
    pub name: String,
    pub nrexcl: usize,
    pub atoms: Vec<ItpAtom>,
    pub bonds: Vec<ItpBond>,
    pub angles: Vec<ItpAngle>,
    pub dihedrals: Vec<ItpDihedral>,
    pub pairs: Vec<ItpPair>,
    pub settles: Vec<ItpSettle>,
    pub vsites: Vec<ItpVirtualSite>,
    pub exclusions: Vec<(usize, usize)>,
    /// The first section of this molecule that the engines do not support.
    pub unsupported: Option<String>,
}

impl ItpMolecule {
    /// The bonds and constraints that connect the atoms of the molecule.
    pub fn connections(&self) -> impl Iterator<Item = &ItpBond> {
        self.bonds.iter().filter(|b| b.connects())
    }

    pub fn new(name: &str, nrexcl: usize) -> ItpMolecule {
        ItpMolecule {
            name: name.to_string(),
            nrexcl,
            atoms: Vec::new(),
            bonds: Vec::new(),
            angles: Vec::new(),
            dihedrals: Vec::new(),
            pairs: Vec::new(),
            settles: Vec::new(),
            vsites: Vec::new(),
            exclusions: Vec::new(),
            unsupported: None,
        }
    }
}

/// The values of the `[ defaults ]` section.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ItpDefaults {
    /// 1: the parameters are C6 and C12. 2: Lorentz-Berthelot. 3: the geometric mean of sigma and epsilon.
    pub comb_rule: u32,
    /// `yes`: a pair of `[ pairs ]` without parameters gets them from its two atom types.
    pub gen_pairs: bool,
    /// The multipliers for the Lennard-Jones energy of these pairs, and for the Coulomb energy of all `[ pairs ]`.
    pub fudge_lj: f64,
    pub fudge_qq: f64,
}

/// Collection of atom types, pair overrides, and molecule templates parsed from `.itp` files.
#[derive(Clone, Debug, Default)]
pub struct ForceFieldLib {
    pub defaults: Option<ItpDefaults>,
    pub atom_types: HashMap<String, ItpAtomType>,
    pub pair_overrides: Vec<ItpPairOverride>,
    /// `[ pairtypes ]`: `sigma` and `epsilon` of `[ pairs ]`, for the two names in their alphabetic sequence.
    pub pair_types: HashMap<(String, String), (f64, f64)>,
    pub molecules: HashMap<String, ItpMolecule>,
    pub molecule_counts: Vec<(String, usize)>,
    /// All files of the topology. An output must not replace one of them.
    pub files: Vec<PathBuf>,
    /// The names from `#define`, with the text that replaces them.
    defines: HashMap<String, String>,
    /// `[ bondtypes ]` and `[ angletypes ]`: all different values for the names of the atoms, and the function type.
    bonded_types: HashMap<Vec<String>, Vec<(String, [f64; 4])>>,
    /// The lengths of `[ constrainttypes ]` for the names of the atoms and the function type.
    constraint_types: HashMap<(Vec<String>, String), f64>,
    /// `[ dihedraltypes ]` in the sequence of the file. Lines with the same names that follow each other are one entry.
    dihedral_types: Vec<DihedralType>,
}

/// An entry of `[ dihedraltypes ]`. The name `X` agrees with all atoms, but not for function type 5 (as in GROMACS).
#[derive(Clone, Debug)]
struct DihedralType {
    /// Function types with the same number use the same entries.
    table: u8,
    names: [String; 4],
    torsions: Vec<Torsion>,
}

/// The table for a function type of `[ dihedrals ]`. As in GROMACS, only the types 1 and 9 have the same table.
fn dihedral_table(kind: &str) -> Option<u8> {
    match kind {
        "1" | "9" => Some(0),
        "2" => Some(1),
        "3" => Some(2),
        "4" => Some(3),
        "5" => Some(4),
        _ => None,
    }
}

/// The energy function of a dihedral angle from the function type and the parameters of a line.
fn torsion_of(kind: &str, words: &[&str], at: &str, section: &str) -> Result<Torsion, String> {
    let form = match kind {
        "1" | "4" | "9" => "phi0 k n",
        "2" => "xi0 k",
        "3" => "C0 C1 C2 C3 C4 C5",
        "5" => "F1 F2 F3 F4",
        other => {
            return Err(format!(
                "{at}: function type {other} in [ {section} ] is not supported (only 1, 2, 3, 4, 5 and 9)"
            ));
        }
    };
    if words.len() != form.split(' ').count() {
        return Err(format!(
            "{at}: function type {kind} in [ {section} ] needs the parameters `{form}` (the line has {})",
            words.len()
        ));
    }
    let values = words
        .iter()
        .map(|w| parse_f64(w, at))
        .collect::<Result<Vec<f64>, String>>()?;
    match (kind, values.as_slice()) {
        ("2", &[xi0, k]) => Ok(Torsion::Harmonic {
            k,
            phi0: xi0.to_radians(),
        }),
        ("3", c) => Ok(Torsion::Powers {
            c: std::array::from_fn(|n| c[n]),
        }),
        // The sum of Fourier is the same function with other numbers.
        ("5", &[f1, f2, f3, f4]) => Ok(Torsion::Powers {
            c: [
                f2 + 0.5 * (f1 + f3),
                0.5 * (3.0 * f3 - f1),
                4.0 * f4 - f2,
                -2.0 * f3,
                -4.0 * f4,
                0.0,
            ],
        }),
        (_, &[phi0, k, n]) if n.fract() == 0.0 && n >= 0.0 => Ok(Torsion::Periodic {
            k,
            phi0: phi0.to_radians(),
            n,
        }),
        (_, v) => Err(format!(
            "{at}: the multiplicity {} of a dihedral angle is not correct (0, 1, 2, ...)",
            v[v.len() - 1]
        )),
    }
}

/// The names of atoms in the sequence or in the opposite sequence. Both have the same parameters.
fn bonded_key(names: &[&str]) -> Vec<String> {
    let mut key: Vec<String> = names.iter().map(|n| n.to_string()).collect();
    if key.last() < key.first() {
        key.reverse();
    }
    key
}

/// Sections with definitions that have an effect only if another section uses them. `rattle` does not permit these uses.
const DEFINITION_SECTIONS: &[&str] = &["system", "cmaptypes", "implicit_genborn_params"];
/// Sections with forces or constraints that the engines do not have. A molecule with one of them gives an error.
const UNSUPPORTED_SECTIONS: &[&str] = &[
    "pairs_nb",
    "position_restraints",
    "flat_bottomed_position_restraints",
    "distance_restraints",
    "orientation_restraints",
    "angle_restraints",
    "angle_restraints_z",
    "dihedral_restraints",
    "cmap",
    "polarization",
    "water_polarization",
    "thole_polarization",
    "virtual_sites1",
    "virtual_sites4",
    "virtual_sitesn",
    "dummies4",
    "dummiesn",
];
const MAX_INCLUDE_DEPTH: usize = 32;

impl ForceFieldLib {
    /// Parses a GROMACS `.itp` or `.top` file, following `#include` directives relative to `search_dirs`.
    pub fn load_itp(&mut self, path: &Path, search_dirs: &[PathBuf]) -> Result<(), String> {
        let mut state = ItpState::default();
        self.load_file(path, search_dirs, &mut state, 0)?;
        self.finish_molecule(&mut state.molecule)
    }

    fn load_file(
        &mut self,
        path: &Path,
        search_dirs: &[PathBuf],
        state: &mut ItpState,
        depth: usize,
    ) -> Result<(), String> {
        let source = path.display().to_string();
        if depth > MAX_INCLUDE_DEPTH {
            return Err(format!(
                "{source}: more than {MAX_INCLUDE_DEPTH} levels of #include (does a file include itself?)"
            ));
        }
        let text = fs::read_to_string(path)
            .map_err(|e| format!("failed to read topology '{source}': {e}"))?;
        self.files.push(path.to_path_buf());
        // The folder of the file comes first.
        let mut dirs: Vec<PathBuf> = path.parent().map(Path::to_path_buf).into_iter().collect();
        dirs.extend_from_slice(search_dirs);

        // One item for each open `#ifdef`: its lines are active, the outer lines are active, and it has an `#else`.
        let mut conditions: Vec<(bool, bool, bool)> = Vec::new();
        let mut joined = String::new();
        for (idx, raw_line) in text.lines().enumerate() {
            let at = format!("{source}:{}", idx + 1);
            let part = raw_line.split(';').next().unwrap_or("").trim();
            if let Some(more) = part.strip_suffix('\\') {
                joined.push_str(more);
                joined.push(' ');
                continue;
            }
            joined.push_str(part);
            let line = std::mem::take(&mut joined);
            let line = line.trim();
            let active = conditions
                .last()
                .is_none_or(|&(own, outer, _)| own && outer);
            if let Some(directive) = line.strip_prefix('#') {
                let directive = directive.trim_start();
                let (word, rest) = directive
                    .split_once(|c: char| c.is_ascii_whitespace())
                    .unwrap_or((directive, ""));
                let rest = rest.trim();
                let name = rest.split_ascii_whitespace().next();
                match word {
                    "ifdef" | "ifndef" => {
                        let name = name.ok_or_else(|| format!("{at}: #{word} needs a name"))?;
                        let own = self.defines.contains_key(name) == (word == "ifdef");
                        conditions.push((own, active, false));
                    }
                    "else" => {
                        let last = conditions
                            .last_mut()
                            .ok_or_else(|| format!("{at}: #else without #ifdef"))?;
                        if last.2 {
                            return Err(format!("{at}: #ifdef with two #else"));
                        }
                        (last.0, last.2) = (!last.0, true);
                    }
                    "endif" => {
                        conditions
                            .pop()
                            .ok_or_else(|| format!("{at}: #endif without #ifdef"))?;
                    }
                    "define" if active => {
                        let name = name.ok_or_else(|| format!("{at}: #define needs a name"))?;
                        let value = rest[name.len()..].trim().to_string();
                        self.defines.insert(name.to_string(), value);
                    }
                    "undef" if active => {
                        if let Some(name) = name {
                            self.defines.remove(name);
                        }
                    }
                    "include" if active => {
                        let inc = rest.trim_matches(|c| matches!(c, '"' | '\'' | '<' | '>'));
                        let found = dirs
                            .iter()
                            .map(|d| d.join(inc))
                            .find(|p| p.is_file())
                            .ok_or_else(|| format!("{at}: cannot find #include \"{inc}\""))?;
                        self.load_file(&found, search_dirs, state, depth + 1)?;
                    }
                    "define" | "undef" | "include" => {}
                    other if active => return Err(format!("{at}: unknown directive '#{other}'")),
                    _ => {}
                }
                continue;
            }
            if active && !line.is_empty() {
                self.parse_line(line, state, &at)?;
            }
        }
        if !conditions.is_empty() {
            return Err(format!("{source}: #ifdef without #endif"));
        }
        if !joined.trim().is_empty() {
            return Err(format!(
                "{source}: the last line ends with '\\', but no line follows"
            ));
        }
        Ok(())
    }

    /// Examines the indices of a complete molecule, and puts it into the library.
    fn finish_molecule(&mut self, current: &mut Option<ItpMolecule>) -> Result<(), String> {
        let Some(mol) = current.take() else {
            return Ok(());
        };
        let n = mol.atoms.len();
        if n == 0 {
            return Err(format!("molecule '{}' has no atoms", mol.name));
        }
        let used = (mol.bonds.iter().flat_map(|b| [b.i, b.j]))
            .chain(mol.angles.iter().flat_map(|a| [a.i, a.j, a.k]))
            .chain(mol.dihedrals.iter().flat_map(|d| d.atoms))
            .chain(mol.pairs.iter().flat_map(|p| [p.i, p.j]))
            .chain(mol.settles.iter().map(|s| s.o + 2))
            .chain(mol.vsites.iter().flat_map(|v| [v.site, v.i, v.j, v.k]))
            .chain(mol.exclusions.iter().flat_map(|&(i, j)| [i, j]))
            .max();
        if let Some(i) = used.filter(|&i| i >= n) {
            return Err(format!(
                "molecule '{}' uses atom {}, but it has only {n} atoms",
                mol.name,
                i + 1
            ));
        }
        let name = mol.name.clone();
        if self.molecules.insert(name.clone(), mol).is_some() {
            return Err(format!("molecule '{name}' has two definitions"));
        }
        Ok(())
    }

    /// Gives sigma and epsilon from the two parameters of the file, which are C6 and C12 for the combination rule 1.
    fn sigma_epsilon(&self, v: f64, w: f64, at: &str) -> Result<(f64, f64), String> {
        if v < 0.0 || w < 0.0 {
            return Err(format!("{at}: a Lennard-Jones parameter is negative"));
        }
        if self.defaults.is_none_or(|d| d.comb_rule != 1) || (v == 0.0 && w == 0.0) {
            return Ok((v, w));
        }
        if v == 0.0 || w == 0.0 {
            return Err(format!(
                "{at}: C6 and C12 must be zero together, because the engines use sigma and epsilon"
            ));
        }
        Ok(((w / v).powf(1.0 / 6.0), v * v / (4.0 * w)))
    }

    fn parse_line(&mut self, line: &str, state: &mut ItpState, at: &str) -> Result<(), String> {
        if line.starts_with('[') {
            let name = line
                .strip_prefix('[')
                .and_then(|s| s.strip_suffix(']'))
                .ok_or_else(|| format!("{at}: malformed section header '{line}'"))?;
            let name = name.trim().to_ascii_lowercase();
            if name == "moleculetype" {
                self.finish_molecule(&mut state.molecule)?;
            }
            state.section = name;
            return Ok(());
        }
        // As in GROMACS, each word with a `#define` is replaced by its text, which can have other such words.
        let mut expanded: Vec<String> = line.split_ascii_whitespace().map(str::to_string).collect();
        for level in 0.. {
            let is_macro = |w: &String| self.defines.get(w).is_some_and(|text| !text.is_empty());
            if !expanded.iter().any(is_macro) {
                break;
            }
            if level == MAX_INCLUDE_DEPTH {
                return Err(format!("{at}: a #define contains itself"));
            }
            expanded = expanded
                .iter()
                .flat_map(|w| match self.defines.get(w) {
                    Some(text) if !text.is_empty() => text.split_ascii_whitespace().collect(),
                    _ => vec![w.as_str()],
                })
                .map(str::to_string)
                .collect();
        }
        let cols: Vec<&str> = expanded.iter().map(String::as_str).collect();
        let num = |k: usize| parse_f64(cols[k], at);
        let index = |k: usize| parse_index1(cols[k], at);
        // The engines have only the first function type of each section.
        let simple = |k: usize, n: usize, form: &str| -> Result<(), String> {
            if cols.len() > k && cols[k] != "1" {
                return Err(format!(
                    "{at}: function type {} in [ {} ] is not supported (only type 1: `{form}`)",
                    cols[k], state.section
                ));
            }
            if cols.len() != n {
                return Err(format!(
                    "{at}: [ {} ] needs {n} columns: `{form}` (the line has {})",
                    state.section,
                    cols.len()
                ));
            }
            Ok(())
        };
        match state.section.as_str() {
            "defaults" => {
                if self.defaults.is_some() {
                    return Err(format!("{at}: [ defaults ] is there two times"));
                }
                if !(self.atom_types.is_empty() && self.pair_overrides.is_empty()) {
                    return Err(format!(
                        "{at}: [ defaults ] must be before [ atomtypes ] and [ nonbond_params ]"
                    ));
                }
                if cols.len() < 2 {
                    return Err(format!("{at}: expected `nbfunc comb-rule` in [ defaults ]"));
                }
                if cols[0] != "1" {
                    return Err(format!(
                        "{at}: nbfunc {} is not supported (only 1, Lennard-Jones)",
                        cols[0]
                    ));
                }
                if cols.get(2).is_some_and(|c| !matches!(*c, "yes" | "no")) || cols.len() > 5 {
                    return Err(format!(
                        "{at}: expected `nbfunc comb-rule gen-pairs fudgeLJ fudgeQQ`, with gen-pairs yes or no"
                    ));
                }
                let fudge = |k: usize| if cols.len() > k { num(k) } else { Ok(1.0) };
                let (fudge_lj, fudge_qq) = (fudge(3)?, fudge(4)?);
                let comb_rule = match cols[1] {
                    "1" => 1,
                    "2" => 2,
                    "3" => 3,
                    other => return Err(format!("{at}: unknown comb-rule '{other}'")),
                };
                self.defaults = Some(ItpDefaults {
                    comb_rule,
                    gen_pairs: cols.get(2) == Some(&"yes"),
                    fudge_lj,
                    fudge_qq,
                });
            }
            "atomtypes" => {
                // GROMACS supports `name [bondtype] [atnum] mass charge ptype sigma epsilon`.
                if cols.len() < 6 {
                    return Err(format!("{at}: malformed [ atomtypes ] entry"));
                }
                let ptype = cols.len() - 3;
                if !matches!(cols[ptype], "A" | "D" | "V" | "S") {
                    return Err(format!(
                        "{at}: missing ptype (A/D/V/S) in [ atomtypes ], or function parameters for a different potential"
                    ));
                }
                let mass = num(ptype - 2)?;
                num(ptype - 1)?;
                if mass < 0.0 {
                    return Err(format!("{at}: the mass is negative"));
                }
                let (sigma, epsilon) = self.sigma_epsilon(num(ptype + 1)?, num(ptype + 2)?, at)?;
                // With 7 columns, the second one is the name for bonds if it starts with a letter. If not, it is the atomic number.
                let letter = cols[1].starts_with(|c: char| c.is_ascii_alphabetic());
                let own_name = ptype == 5 || (ptype == 4 && letter);
                let new = ItpAtomType {
                    mass,
                    sigma,
                    epsilon,
                    bonded: cols[usize::from(own_name)].to_string(),
                };
                if let Some(old) = self.atom_types.insert(cols[0].to_string(), new.clone())
                    && old != new
                {
                    return Err(format!(
                        "{at}: atom type '{}' has two different definitions",
                        cols[0]
                    ));
                }
            }
            "nonbond_params" => {
                simple(2, 5, "i j 1 sigma epsilon")?;
                let (sigma, epsilon) = self.sigma_epsilon(num(3)?, num(4)?, at)?;
                self.pair_overrides.push(ItpPairOverride {
                    a: cols[0].to_string(),
                    b: cols[1].to_string(),
                    sigma,
                    epsilon,
                });
            }
            "pairtypes" => {
                simple(2, 5, "i j 1 sigma epsilon")?;
                let values = self.sigma_epsilon(num(3)?, num(4)?, at)?;
                let key = pair_key(cols[0], cols[1]);
                if self
                    .pair_types
                    .insert(key, values)
                    .is_some_and(|old| old != values)
                {
                    return Err(format!(
                        "{at}: the pair {} {} has two definitions in [ pairtypes ]",
                        cols[0], cols[1]
                    ));
                }
            }
            "bondtypes" | "angletypes" => {
                // The error for a different function type comes only if a molecule uses the line.
                let n = if state.section == "bondtypes" { 2 } else { 3 };
                if cols.len() < n + 3 {
                    return Err(format!(
                        "{at}: [ {} ] needs {n} names, the function type and the parameters",
                        state.section
                    ));
                }
                let four = n == 3 && cols[n] == "5";
                if four && cols.len() != n + 5 {
                    return Err(format!(
                        "{at}: [ angletypes ] with function type 5 (Urey-Bradley) needs 4 parameters"
                    ));
                }
                let more = |k: usize| if four { num(k) } else { Ok(0.0) };
                let values = [num(n + 1)?, num(n + 2)?, more(n + 3)?, more(n + 4)?];
                let new = (cols[n].to_string(), values);
                let all = self.bonded_types.entry(bonded_key(&cols[..n])).or_default();
                if !all.contains(&new) {
                    all.push(new);
                }
            }
            "constrainttypes" => {
                if cols.len() != 4 {
                    return Err(format!(
                        "{at}: [ constrainttypes ] needs 2 names, the function type and the length"
                    ));
                }
                let key = (bonded_key(&cols[..2]), cols[2].to_string());
                let length = num(3)?;
                if self
                    .constraint_types
                    .insert(key, length)
                    .is_some_and(|old| old != length)
                {
                    return Err(format!(
                        "{at}: '{} {}' has two different definitions in [ constrainttypes ]",
                        cols[0], cols[1]
                    ));
                }
            }
            "dihedraltypes" => {
                // With two names, they are the atoms 1 and 4 of function type 2, or the atoms 2 and 3 of the other types.
                let number = |k: usize| {
                    cols.get(k)
                        .is_some_and(|c| c.len() == 1 && c.as_bytes()[0].is_ascii_digit())
                };
                let (names, n) = if number(4) {
                    ([cols[0], cols[1], cols[2], cols[3]], 4)
                } else if number(2) && cols[2] == "2" {
                    ([cols[0], "X", "X", cols[1]], 2)
                } else if number(2) {
                    (["X", cols[0], cols[1], "X"], 2)
                } else {
                    return Err(format!(
                        "{at}: [ dihedraltypes ] needs 4 (or 2) names, the function type and the parameters"
                    ));
                };
                // Entries with a function type that the engines do not have give an error only if a molecule uses them.
                if let Some(table) = dihedral_table(cols[n]) {
                    let torsion = torsion_of(cols[n], &cols[n + 1..], at, "dihedraltypes")?;
                    let names = names.map(str::to_string);
                    match self.dihedral_types.last_mut() {
                        Some(last) if last.table == table && last.names == names => {
                            last.torsions.push(torsion)
                        }
                        _ => self.dihedral_types.push(DihedralType {
                            table,
                            names,
                            torsions: vec![torsion],
                        }),
                    }
                }
            }
            "moleculetype" => {
                if cols.len() != 2 {
                    return Err(format!("{at}: expected `name nrexcl` in [ moleculetype ]"));
                }
                let nrexcl = cols[1]
                    .parse()
                    .map_err(|_| format!("{at}: invalid nrexcl '{}'", cols[1]))?;
                self.finish_molecule(&mut state.molecule)?;
                state.molecule = Some(ItpMolecule::new(cols[0], nrexcl));
            }
            "molecules" => {
                if cols.len() != 2 {
                    return Err(format!("{at}: expected `name count` in [ molecules ]"));
                }
                let count = cols[1]
                    .parse()
                    .ok()
                    .filter(|n| *n <= MAX_ATOMS)
                    .ok_or_else(|| {
                        format!(
                            "{at}: invalid molecule count '{}' (limit {MAX_ATOMS})",
                            cols[1]
                        )
                    })?;
                if count > 0 {
                    self.molecule_counts.push((cols[0].to_string(), count));
                }
            }
            // The Amber files of GROMACS start with a title between asterisks.
            "" if cols[0].starts_with('*') => {}
            "" => return Err(format!("{at}: text before the first section")),
            s if DEFINITION_SECTIONS.contains(&s) => {}
            section => {
                let is_known = UNSUPPORTED_SECTIONS.contains(&section);
                let mol = match state.molecule.as_mut() {
                    Some(mol) => mol,
                    None if is_known || MOLECULE_SECTIONS.contains(&section) => {
                        return Err(format!("{at}: [ {section} ] outside [ moleculetype ]"));
                    }
                    None => return Err(format!("{at}: unknown section [ {section} ]")),
                };
                match section {
                    "atoms" => {
                        if !matches!(cols.len(), 7 | 8) {
                            return Err(format!(
                                "{at}: [ atoms ] needs 7 or 8 columns: `nr type resnr residue atom cgnr charge [mass]`"
                            ));
                        }
                        if index(0)? != mol.atoms.len() {
                            return Err(format!(
                                "{at}: the atom numbers must be 1, 2, 3, ... (found {})",
                                cols[0]
                            ));
                        }
                        let mass = if cols.len() == 8 { Some(num(7)?) } else { None };
                        if mass.is_some_and(|m| m < 0.0) {
                            return Err(format!("{at}: the mass is negative"));
                        }
                        mol.atoms.push(ItpAtom {
                            atom_type: cols[1].to_string(),
                            resname: cols[3].to_string(),
                            atom_name: cols[4].to_string(),
                            charge: num(6)?,
                            mass,
                        });
                    }
                    "bonds" => {
                        let (i, j) = (index(0)?, index(1)?);
                        let [r0, kb, ..] = if cols.len() == 3 {
                            let names = bonded_names(&self.atom_types, mol, &[i, j], at)?;
                            bonded_values(&self.bonded_types, &names, cols[2], at, "bondtypes")?
                        } else {
                            simple(2, 5, "ai aj 1 r0 kb")?;
                            [num(3)?, num(4)?, 0.0, 0.0]
                        };
                        if i == j || r0 < 0.0 || kb < 0.0 {
                            return Err(format!(
                                "{at}: a bond needs two atoms, r0 >= 0 and kb >= 0"
                            ));
                        }
                        mol.bonds.push(ItpBond {
                            i,
                            j,
                            r0,
                            kb,
                            kind: BondKind::Harmonic,
                        });
                    }
                    "constraints" => {
                        let (i, j) = (index(0)?, index(1)?);
                        let kind = match cols.get(2) {
                            Some(&"1") => BondKind::Constant,
                            Some(&"2") => BondKind::ConstantWithoutExclusions,
                            _ => {
                                return Err(format!(
                                    "{at}: [ constraints ] needs `ai aj type length` with the function type 1 or 2"
                                ));
                            }
                        };
                        let r0 = if cols.len() == 3 {
                            let names = bonded_names(&self.atom_types, mol, &[i, j], at)?;
                            let (key, kind) = (bonded_key(&names), cols[2]);
                            let found = self.constraint_types.get(&(key, kind.to_string()));
                            *found.ok_or_else(|| {
                                format!(
                                    "{at}: no length on the line, and '{}' with function type {kind} is not in [ constrainttypes ]",
                                    names.join(" ")
                                )
                            })?
                        } else if cols.len() == 4 {
                            num(3)?
                        } else {
                            return Err(format!("{at}: [ constraints ] needs `ai aj type length`"));
                        };
                        if i == j || !(r0 > 0.0) {
                            return Err(format!(
                                "{at}: a constraint needs two atoms and a length > 0"
                            ));
                        }
                        mol.bonds.push(ItpBond {
                            i,
                            j,
                            r0,
                            kb: 0.0,
                            kind,
                        });
                    }
                    "angles" => {
                        let (i, j, k) = (index(0)?, index(1)?, index(2)?);
                        let [theta_deg, ktheta, r13, k13] = if cols.len() == 4 {
                            let names = bonded_names(&self.atom_types, mol, &[i, j, k], at)?;
                            bonded_values(&self.bonded_types, &names, cols[3], at, "angletypes")?
                        } else if cols.get(3) == Some(&"5") {
                            if cols.len() != 8 {
                                return Err(format!(
                                    "{at}: [ angles ] with function type 5 needs `ai aj ak 5 th0 ktheta r13 kub`"
                                ));
                            }
                            [num(4)?, num(5)?, num(6)?, num(7)?]
                        } else {
                            simple(3, 6, "ai aj ak 1 th0 ktheta")?;
                            [num(4)?, num(5)?, 0.0, 0.0]
                        };
                        let in_range = (0.0..=180.0).contains(&theta_deg);
                        if i == j || j == k || i == k || !in_range || ktheta < 0.0 {
                            return Err(format!(
                                "{at}: an angle needs three atoms, 0 to 180 degrees and ktheta >= 0"
                            ));
                        }
                        if r13 < 0.0 || k13 < 0.0 {
                            return Err(format!("{at}: r13 and kub must be >= 0"));
                        }
                        if k13 > 0.0 {
                            mol.bonds.push(ItpBond {
                                i,
                                j: k,
                                r0: r13,
                                kb: k13,
                                kind: BondKind::EndsOfAngle,
                            });
                        }
                        mol.angles.push(ItpAngle {
                            i,
                            j,
                            k,
                            theta_deg,
                            ktheta,
                        });
                    }
                    "dihedrals" => {
                        if cols.len() < 5 {
                            return Err(format!(
                                "{at}: [ dihedrals ] needs `ai aj ak al type` and the parameters"
                            ));
                        }
                        let atoms = [index(0)?, index(1)?, index(2)?, index(3)?];
                        if (1..4).any(|k| atoms[..k].contains(&atoms[k])) {
                            return Err(format!(
                                "{at}: a dihedral angle needs four different atoms"
                            ));
                        }
                        if cols.len() == 5 && dihedral_table(cols[4]).is_some() {
                            let names = bonded_names(&self.atom_types, mol, &atoms, at)?;
                            let found = dihedral_values(&self.dihedral_types, &names, cols[4], at)?;
                            let new = found.iter().map(|&torsion| ItpDihedral { atoms, torsion });
                            mol.dihedrals.extend(new);
                        } else {
                            let torsion = torsion_of(cols[4], &cols[5..], at, "dihedrals")?;
                            mol.dihedrals.push(ItpDihedral { atoms, torsion });
                        }
                    }
                    "pairs" => {
                        if !matches!(cols.len(), 3 | 5) {
                            return Err(format!(
                                "{at}: [ pairs ] needs `ai aj 1` or `ai aj 1 sigma epsilon`"
                            ));
                        }
                        if cols[2] != "1" {
                            return Err(format!(
                                "{at}: function type {} in [ pairs ] is not supported (only type 1)",
                                cols[2]
                            ));
                        }
                        let (i, j) = (index(0)?, index(1)?);
                        if i == j {
                            return Err(format!("{at}: a pair needs two atoms"));
                        }
                        let lj = if cols.len() == 5 {
                            Some(self.sigma_epsilon(num(3)?, num(4)?, at)?)
                        } else {
                            None
                        };
                        mol.pairs.push(ItpPair { i, j, lj });
                    }
                    "settles" => {
                        simple(1, 4, "ow 1 doh dhh")?;
                        let (d_oh, d_hh) = (num(2)?, num(3)?);
                        if !(d_oh > 0.0 && d_hh > 0.0 && d_hh < 2.0 * d_oh) {
                            return Err(format!(
                                "{at}: a molecule with doh = {d_oh} and dhh = {d_hh} is not possible (0 < dhh < 2 doh)"
                            ));
                        }
                        mol.settles.push(ItpSettle {
                            o: index(0)?,
                            d_oh,
                            d_hh,
                        });
                    }
                    // In all these types, the position is a sum of vectors between the atoms. Types with a constant distance are different.
                    "virtual_sites2" | "dummies2" => {
                        simple(3, 5, "site i j 1 a")?;
                        mol.vsites.push(ItpVirtualSite {
                            site: index(0)?,
                            i: index(1)?,
                            j: index(2)?,
                            k: index(1)?,
                            a: num(4)?,
                            b: 0.0,
                            c: 0.0,
                        });
                    }
                    "virtual_sites3" | "dummies3" => {
                        let out_of_plane = cols.len() > 4 && cols[4] == "4";
                        if out_of_plane && cols.len() != 8 {
                            return Err(format!(
                                "{at}: [ {section} ] needs 8 columns: `site i j k 4 a b c` (the line has {})",
                                cols.len()
                            ));
                        }
                        if !out_of_plane {
                            simple(4, 7, "site i j k 1 a b")?;
                        }
                        mol.vsites.push(ItpVirtualSite {
                            site: index(0)?,
                            i: index(1)?,
                            j: index(2)?,
                            k: index(3)?,
                            a: num(5)?,
                            b: num(6)?,
                            c: if out_of_plane { num(7)? } else { 0.0 },
                        });
                    }
                    "exclusions" => {
                        let first = index(0)?;
                        for k in 1..cols.len() {
                            let j = index(k)?;
                            if first != j {
                                mol.exclusions.push((first.min(j), first.max(j)));
                            }
                        }
                    }
                    // The error comes only if a simulation uses the molecule. Large force fields have many other molecules.
                    _ if is_known => {
                        if mol.unsupported.is_none() {
                            mol.unsupported = Some(format!("[ {section} ] ({at})"));
                        }
                    }
                    _ => return Err(format!("{at}: unknown section [ {section} ]")),
                }
            }
        }
        Ok(())
    }
}

/// The names of the atoms for `[ bondtypes ]`, `[ angletypes ]` and `[ dihedraltypes ]`.
fn bonded_names<'a>(
    types: &'a HashMap<String, ItpAtomType>,
    mol: &ItpMolecule,
    atoms: &[usize],
    at: &str,
) -> Result<Vec<&'a str>, String> {
    let name = |&k: &usize| {
        let atom = mol
            .atoms
            .get(k)
            .ok_or_else(|| format!("{at}: atom {} is not in [ atoms ]", k + 1))?;
        let found = types.get(&atom.atom_type);
        found.map(|t| t.bonded.as_str()).ok_or_else(|| {
            format!(
                "{at}: atom type '{}' is not in [ atomtypes ]",
                atom.atom_type
            )
        })
    };
    atoms.iter().map(name).collect()
}

/// The parameters of a bond or an angle from `[ bondtypes ]` or `[ angletypes ]`.
fn bonded_values(
    types: &HashMap<Vec<String>, Vec<(String, [f64; 4])>>,
    names: &[&str],
    kind: &str,
    at: &str,
    section: &str,
) -> Result<[f64; 4], String> {
    let text = names.join(" ");
    if !(kind == "1" || (kind == "5" && names.len() == 3)) {
        return Err(format!(
            "{at}: function type {kind} is not supported (only type 1, and 5 for angles)"
        ));
    }
    let all = types.get(&bonded_key(names)).map_or(&[][..], Vec::as_slice);
    let mut good = all.iter().filter(|v| v.0 == kind);
    match (good.next(), good.next()) {
        (Some(v), None) => Ok(v.1),
        (Some(_), Some(_)) => Err(format!(
            "{at}: '{text}' has two different definitions in [ {section} ]"
        )),
        (None, _) => Err(format!(
            "{at}: no parameters on the line, and '{text}' with function type {kind} is not in [ {section} ]"
        )),
    }
}

/// The energy functions of a dihedral angle from `[ dihedraltypes ]`. As in GROMACS, this is the first entry with the largest number of
/// equal names.
fn dihedral_values<'a>(
    types: &'a [DihedralType],
    names: &[&str],
    kind: &str,
    at: &str,
) -> Result<&'a [Torsion], String> {
    let table = dihedral_table(kind);
    let equal = |t: &DihedralType, opposite: bool| {
        let mut n = 0;
        for (k, name) in names.iter().enumerate() {
            let other = &t.names[if opposite { 3 - k } else { k }];
            if other == name {
                n += 1;
            } else if other != "X" || kind == "5" {
                return None;
            }
        }
        Some(n)
    };
    let mut best: Option<(usize, &DihedralType)> = None;
    for t in types.iter().filter(|t| Some(t.table) == table) {
        let n = equal(t, false).max(equal(t, true));
        if let Some(n) = n
            && best.is_none_or(|b| n > b.0)
        {
            best = Some((n, t));
        }
    }
    let text = names.join(" ");
    let Some((_, found)) = best else {
        return Err(format!(
            "{at}: no parameters on the line, and '{text}' with function type {kind} is not in [ dihedraltypes ]"
        ));
    };
    let same = |t: &&DihedralType| {
        let opposite = || t.names.iter().rev().eq(found.names.iter());
        t.table == found.table && (t.names == found.names || opposite())
    };
    if types.iter().filter(same).count() > 1 {
        return Err(format!(
            "{at}: '{text}' has two definitions in [ dihedraltypes ] that do not follow each other"
        ));
    }
    if kind != "9" && found.torsions.len() > 1 {
        return Err(format!(
            "{at}: '{text}' has {} lines in [ dihedraltypes ], which is possible only for function type 9",
            found.torsions.len()
        ));
    }
    Ok(&found.torsions)
}

/// The key of two atom types in `ForceFieldLib::pair_types`.
pub fn pair_key(a: &str, b: &str) -> (String, String) {
    (a.min(b).to_string(), a.max(b).to_string())
}

/// The sections of a molecule with an effect in `rattle`.
const MOLECULE_SECTIONS: &[&str] = &[
    "atoms",
    "bonds",
    "constraints",
    "angles",
    "dihedrals",
    "pairs",
    "settles",
    "virtual_sites2",
    "virtual_sites3",
    "dummies2",
    "dummies3",
    "exclusions",
];

/// The section and the molecule at the present line. They continue after an `#include`.
#[derive(Default)]
struct ItpState {
    section: String,
    molecule: Option<ItpMolecule>,
}

fn parse_f64(tok: &str, at: &str) -> Result<f64, String> {
    tok.parse::<f64>()
        .ok()
        .filter(|x| x.is_finite())
        .ok_or_else(|| format!("{at}: invalid number '{tok}'"))
}

fn parse_index1(tok: &str, at: &str) -> Result<usize, String> {
    let v: usize = tok
        .parse()
        .map_err(|_| format!("{at}: invalid 1-based atom index '{tok}'"))?;
    v.checked_sub(1)
        .filter(|&i| i < MAX_ATOMS)
        .ok_or_else(|| format!("{at}: atom index {v} must be from 1 to {MAX_ATOMS}"))
}
