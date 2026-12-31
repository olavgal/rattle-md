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
        CoordFormat::Gro => format_gro(structure),
        CoordFormat::Pdb => format_pdb(structure, real_units),
        CoordFormat::Xyz => format_xyz(structure, real_units),
        CoordFormat::State => format_state(structure),
    };
    fs::write(path, content).map_err(|e| format!("failed to write '{}': {e}", path.display()))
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
    if lines.len() < n_atoms + 3 {
        return Err(format!(
            "GRO file declares {n_atoms} atoms but only has {} lines",
            lines.len()
        ));
    }
    let mut atoms = Vec::with_capacity(n_atoms);
    for (idx, line) in lines[2..2 + n_atoms].iter().enumerate() {
        if line.len() < 44 {
            return Err(format!("GRO atom line {} is too short", idx + 3));
        }
        let resnr = line[0..5].trim().parse::<usize>().unwrap_or(1);
        let resname = line[5..10].trim().to_string();
        let name = line[10..15].trim().to_string();
        let x: f64 = line[20..28]
            .trim()
            .parse()
            .map_err(|_| format!("GRO line {}: invalid x coordinate", idx + 3))?;
        let y: f64 = line[28..36]
            .trim()
            .parse()
            .map_err(|_| format!("GRO line {}: invalid y coordinate", idx + 3))?;
        let z: f64 = line[36..44]
            .trim()
            .parse()
            .map_err(|_| format!("GRO line {}: invalid z coordinate", idx + 3))?;
        let vel = if line.len() >= 68 {
            let vx = line[44..52].trim().parse::<f64>().ok();
            let vy = line[52..60].trim().parse::<f64>().ok();
            let vz = line[60..68].trim().parse::<f64>().ok();
            match (vx, vy, vz) {
                (Some(a), Some(b), Some(c)) => Some(Vec3::new(a, b, c)),
                _ => None,
            }
        } else {
            None
        };
        let element = infer_element(&name);
        atoms.push(AtomRecord {
            resnr,
            resname,
            name,
            element,
            pos: Vec3::new(x, y, z),
            vel,
            charge: None,
        });
    }
    let box_cols: Vec<f64> = lines[2 + n_atoms]
        .split_ascii_whitespace()
        .filter_map(|t| t.parse::<f64>().ok())
        .collect();
    if box_cols.len() < 3 {
        return Err("GRO box vector line must contain at least 3 numbers".to_string());
    }
    if box_cols.len() >= 9 && box_cols[3..9].iter().any(|&v| v.abs() > 1e-9) {
        return Err("triclinic GRO boxes are not supported; use an orthorhombic box".to_string());
    }
    Ok(Structure {
        title,
        box_len: Some(Vec3::new(box_cols[0], box_cols[1], box_cols[2])),
        atoms,
    })
}

pub fn format_gro(structure: &Structure) -> String {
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
    out
}

pub fn parse_pdb(text: &str, real_units: bool) -> Result<Structure, String> {
    let scale = if real_units { 0.1 } else { 1.0 }; // Angstrom -> nm
    let mut title = String::new();
    let mut box_len = None;
    let mut atoms = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        if line.starts_with("TITLE") && title.is_empty() {
            title = line.get(10..).unwrap_or("").trim().to_string();
        } else if line.starts_with("CRYST1") && line.len() >= 33 {
            let a: f64 = line[6..15]
                .trim()
                .parse()
                .map_err(|_| format!("PDB line {}: invalid CRYST1 a", idx + 1))?;
            let b: f64 = line[15..24]
                .trim()
                .parse()
                .map_err(|_| format!("PDB line {}: invalid CRYST1 b", idx + 1))?;
            let c: f64 = line[24..33]
                .trim()
                .parse()
                .map_err(|_| format!("PDB line {}: invalid CRYST1 c", idx + 1))?;
            box_len = Some(Vec3::new(a * scale, b * scale, c * scale));
        } else if line.starts_with("ATOM  ") || line.starts_with("HETATM") {
            if line.len() < 54 {
                return Err(format!("PDB atom line {} is too short", idx + 1));
            }
            let name = line[12..16].trim().to_string();
            let resname = line[17..20].trim().to_string();
            let resnr = line[22..26].trim().parse::<usize>().unwrap_or(1);
            let x: f64 = line[30..38]
                .trim()
                .parse()
                .map_err(|_| format!("PDB line {}: invalid x", idx + 1))?;
            let y: f64 = line[38..46]
                .trim()
                .parse()
                .map_err(|_| format!("PDB line {}: invalid y", idx + 1))?;
            let z: f64 = line[46..54]
                .trim()
                .parse()
                .map_err(|_| format!("PDB line {}: invalid z", idx + 1))?;
            let elem = line
                .get(76..78)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .unwrap_or_else(|| infer_element(&name));
            atoms.push(AtomRecord {
                resnr,
                resname,
                name,
                element: elem,
                pos: Vec3::new(x * scale, y * scale, z * scale),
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

pub fn format_pdb(structure: &Structure, real_units: bool) -> String {
    use std::fmt::Write as _;
    let scale = if real_units { 10.0 } else { 1.0 }; // nm -> Angstrom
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
        let res: String = a.resname.chars().take(3).collect();
        let name: String = a.name.chars().take(4).collect();
        let elem: String = a.element.chars().take(2).collect();
        let _ = writeln!(
            out,
            "ATOM  {serial:>5} {name:<4} {res:>3} A{resnr:>4}    {:8.3}{:8.3}{:8.3}  1.00  0.00          {elem:>2}",
            a.pos.x * scale,
            a.pos.y * scale,
            a.pos.z * scale
        );
    }
    out.push_str("END\n");
    out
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
    let box_len = parse_extxyz_lattice(&comment, scale);
    let mut atoms = Vec::with_capacity(n_atoms);
    for (idx, line) in lines[2..2 + n_atoms].iter().enumerate() {
        let cols: Vec<&str> = line.split_ascii_whitespace().collect();
        if cols.len() < 4 {
            return Err(format!("XYZ line {} has fewer than 4 columns", idx + 3));
        }
        let name = cols[0].to_string();
        let x: f64 = cols[1]
            .parse()
            .map_err(|_| format!("XYZ line {}: invalid x", idx + 3))?;
        let y: f64 = cols[2]
            .parse()
            .map_err(|_| format!("XYZ line {}: invalid y", idx + 3))?;
        let z: f64 = cols[3]
            .parse()
            .map_err(|_| format!("XYZ line {}: invalid z", idx + 3))?;
        let vel = if cols.len() >= 7 {
            match (
                cols[4].parse::<f64>().ok(),
                cols[5].parse::<f64>().ok(),
                cols[6].parse::<f64>().ok(),
            ) {
                (Some(vx), Some(vy), Some(vz)) => {
                    Some(Vec3::new(vx * scale, vy * scale, vz * scale))
                }
                _ => None,
            }
        } else {
            None
        };
        atoms.push(AtomRecord {
            resnr: idx + 1,
            resname: name.clone(),
            element: infer_element(&name),
            name,
            pos: Vec3::new(x * scale, y * scale, z * scale),
            vel,
            charge: None,
        });
    }
    Ok(Structure {
        title: comment,
        box_len,
        atoms,
    })
}

fn parse_extxyz_lattice(comment: &str, scale: f64) -> Option<Vec3> {
    let key = "Lattice=\"";
    let start = comment.find(key)? + key.len();
    let end = comment[start..].find('"')? + start;
    let nums: Vec<f64> = comment[start..end]
        .split_ascii_whitespace()
        .filter_map(|t| t.parse::<f64>().ok())
        .collect();
    if nums.len() == 9 {
        Some(Vec3::new(nums[0] * scale, nums[4] * scale, nums[8] * scale))
    } else if nums.len() == 3 {
        Some(Vec3::new(nums[0] * scale, nums[1] * scale, nums[2] * scale))
    } else {
        None
    }
}

pub fn format_xyz(structure: &Structure, real_units: bool) -> String {
    use std::fmt::Write as _;
    let scale = if real_units { 10.0 } else { 1.0 };
    let has_vel = structure.atoms.iter().all(|a| a.vel.is_some());
    let mut out = String::new();
    let _ = writeln!(out, "{}", structure.atoms.len());
    if let Some(b) = structure.box_len {
        let props = if has_vel {
            "Properties=species:S:1:pos:R:3:vel:R:3"
        } else {
            "Properties=species:S:1:pos:R:3"
        };
        let _ = writeln!(
            out,
            "Lattice=\"{:.8} 0 0 0 {:.8} 0 0 0 {:.8}\" {props} pbc=\"T T T\"",
            b.x * scale,
            b.y * scale,
            b.z * scale
        );
    } else {
        let _ = writeln!(
            out,
            "{}",
            if structure.title.is_empty() {
                "rattle-md structure"
            } else {
                &structure.title
            }
        );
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
            .map(|c| {
                c.parse::<f64>()
                    .map_err(|_| format!("bad state float '{c}'"))
            })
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

pub fn format_state(structure: &Structure) -> String {
    use std::fmt::Write as _;
    let b = structure.box_len.unwrap_or(Vec3::cube(1.0));
    let mut out = format!(
        "{} {} 1.0 0.001 1.0 1.0 1.0 0.0 0.0 0.0\n",
        structure.atoms.len(),
        md::state_sides(b)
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
    out
}

fn infer_element(name: &str) -> String {
    let letters: String = name
        .chars()
        .skip_while(|c| c.is_ascii_digit())
        .take_while(|c| c.is_ascii_alphabetic())
        .collect();
    if letters.is_empty() {
        return "X".to_string();
    }
    let up = letters.to_ascii_uppercase();
    if up.starts_with("CL") {
        "Cl".to_string()
    } else if up.starts_with("NA") {
        "Na".to_string()
    } else if up.starts_with("AR") {
        "Ar".to_string()
    } else if up.starts_with("KR") {
        "Kr".to_string()
    } else if up.starts_with("OW") || up == "O" {
        "O".to_string()
    } else if up.starts_with("HW") || up == "H" {
        "H".to_string()
    } else if up.starts_with("MW") {
        "M".to_string()
    } else {
        letters.chars().take(2).collect()
    }
}

// ----------------------------------------------------------------------------- GROMACS .itp / .top parser

#[derive(Clone, Debug)]
pub struct ItpAtomType {
    pub mass: f64,
    pub sigma: f64,
    pub epsilon: f64,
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
pub struct ItpSettle {
    pub o: usize,
    pub d_oh: f64,
    pub d_hh: f64,
}

#[derive(Clone, Debug)]
pub struct ItpVirtualSite3 {
    pub site: usize,
    pub i: usize,
    pub j: usize,
    pub k: usize,
    pub a: f64,
    pub b: f64,
}

#[derive(Clone, Debug)]
pub struct ItpMolecule {
    pub name: String,
    pub nrexcl: usize,
    pub atoms: Vec<ItpAtom>,
    pub bonds: Vec<ItpBond>,
    pub angles: Vec<ItpAngle>,
    pub settles: Vec<ItpSettle>,
    pub vsites: Vec<ItpVirtualSite3>,
    pub exclusions: Vec<(usize, usize)>,
}

/// Collection of atom types, pair overrides, and molecule templates parsed from `.itp` files.
#[derive(Clone, Debug, Default)]
pub struct ForceFieldLib {
    pub atom_types: HashMap<String, ItpAtomType>,
    pub pair_overrides: Vec<ItpPairOverride>,
    pub molecules: HashMap<String, ItpMolecule>,
    pub molecule_counts: Vec<(String, usize)>,
}

impl ForceFieldLib {
    /// Parses a GROMACS `.itp` or `.top` file, following `#include` directives relative to `search_dirs`.
    pub fn load_itp(&mut self, path: &Path, search_dirs: &[PathBuf]) -> Result<(), String> {
        let text = fs::read_to_string(path)
            .map_err(|e| format!("failed to read topology '{}': {e}", path.display()))?;
        let base_dir = path.parent().map(Path::to_path_buf);
        let mut dirs = Vec::new();
        if let Some(d) = base_dir {
            dirs.push(d);
        }
        dirs.extend_from_slice(search_dirs);
        self.parse_itp_str(&text, &dirs, &path.display().to_string())
    }

    pub fn parse_itp_str(
        &mut self,
        text: &str,
        search_dirs: &[PathBuf],
        source: &str,
    ) -> Result<(), String> {
        let mut section = String::new();
        let mut current_mol: Option<ItpMolecule> = None;

        let flush_mol = |cur: &mut Option<ItpMolecule>, map: &mut HashMap<String, ItpMolecule>| {
            if let Some(m) = cur.take() {
                map.insert(m.name.clone(), m);
            }
        };

        for (idx, raw_line) in text.lines().enumerate() {
            let line_no = idx + 1;
            let stripped = raw_line.split(';').next().unwrap_or("").trim();
            if stripped.is_empty() {
                continue;
            }
            if let Some(rest) = stripped.strip_prefix("#include") {
                let inc = rest.trim().trim_matches('"').trim_matches('\'');
                let found = search_dirs
                    .iter()
                    .map(|d| d.join(inc))
                    .find(|p| p.is_file())
                    .ok_or_else(|| format!("{source}:{line_no}: cannot find #include \"{inc}\""))?;
                flush_mol(&mut current_mol, &mut self.molecules);
                self.load_itp(&found, search_dirs)?;
                continue;
            }
            if stripped.starts_with('#') {
                // Ignore preprocessor guards such as `#ifdef` / `#endif` in simple `.itp` files.
                continue;
            }
            if stripped.starts_with('[') && stripped.ends_with(']') {
                let next_sec = stripped[1..stripped.len() - 1].trim().to_ascii_lowercase();
                if next_sec == "moleculetype" {
                    flush_mol(&mut current_mol, &mut self.molecules);
                }
                section = next_sec;
                continue;
            }

            let cols: Vec<&str> = stripped.split_ascii_whitespace().collect();
            match section.as_str() {
                "atomtypes" => {
                    // GROMACS supports `name [bondtype] [atnum] mass charge ptype sigma epsilon`.
                    if cols.len() < 6 {
                        return Err(format!("{source}:{line_no}: malformed [ atomtypes ] entry"));
                    }
                    let ptype_idx = cols.len() - 3;
                    if !matches!(cols[ptype_idx], "A" | "D" | "V" | "S") {
                        return Err(format!(
                            "{source}:{line_no}: missing ptype (A/D/V/S) in [ atomtypes ]"
                        ));
                    }
                    let name = cols[0].to_string();
                    let mass: f64 = parse_f64(cols[ptype_idx - 2], source, line_no)?;
                    let _charge: f64 = parse_f64(cols[ptype_idx - 1], source, line_no)?;
                    let sigma: f64 = parse_f64(cols[ptype_idx + 1], source, line_no)?;
                    let epsilon: f64 = parse_f64(cols[ptype_idx + 2], source, line_no)?;
                    self.atom_types.insert(
                        name,
                        ItpAtomType {
                            mass,
                            sigma,
                            epsilon,
                        },
                    );
                }
                "nonbond_params" => {
                    if cols.len() < 5 {
                        return Err(format!(
                            "{source}:{line_no}: expected `i j funct sigma epsilon` in [ nonbond_params ]"
                        ));
                    }
                    let sigma = parse_f64(cols[3], source, line_no)?;
                    let epsilon = parse_f64(cols[4], source, line_no)?;
                    self.pair_overrides.push(ItpPairOverride {
                        a: cols[0].to_string(),
                        b: cols[1].to_string(),
                        sigma,
                        epsilon,
                    });
                }
                "moleculetype" => {
                    if cols.len() < 2 {
                        return Err(format!(
                            "{source}:{line_no}: expected `name nrexcl` in [ moleculetype ]"
                        ));
                    }
                    let nrexcl: usize = cols[1]
                        .parse()
                        .map_err(|_| format!("{source}:{line_no}: invalid nrexcl '{}'", cols[1]))?;
                    current_mol = Some(ItpMolecule {
                        name: cols[0].to_string(),
                        nrexcl,
                        atoms: Vec::new(),
                        bonds: Vec::new(),
                        angles: Vec::new(),
                        settles: Vec::new(),
                        vsites: Vec::new(),
                        exclusions: Vec::new(),
                    });
                }
                "atoms" => {
                    let mol = current_mol.as_mut().ok_or_else(|| {
                        format!("{source}:{line_no}: [ atoms ] outside [ moleculetype ]")
                    })?;
                    if cols.len() < 7 {
                        return Err(format!("{source}:{line_no}: malformed [ atoms ] entry"));
                    }
                    let charge = parse_f64(cols[6], source, line_no)?;
                    let mass = if cols.len() >= 8 {
                        Some(parse_f64(cols[7], source, line_no)?)
                    } else {
                        None
                    };
                    mol.atoms.push(ItpAtom {
                        atom_type: cols[1].to_string(),
                        resname: cols[3].to_string(),
                        atom_name: cols[4].to_string(),
                        charge,
                        mass,
                    });
                }
                "bonds" => {
                    let mol = current_mol.as_mut().ok_or_else(|| {
                        format!("{source}:{line_no}: [ bonds ] outside [ moleculetype ]")
                    })?;
                    if cols.len() < 5 {
                        return Err(format!("{source}:{line_no}: expected `ai aj funct r0 kb`"));
                    }
                    let i = parse_index1(cols[0], source, line_no)?;
                    let j = parse_index1(cols[1], source, line_no)?;
                    let r0 = parse_f64(cols[3], source, line_no)?;
                    let kb = parse_f64(cols[4], source, line_no)?;
                    mol.bonds.push(ItpBond { i, j, r0, kb });
                }
                "angles" => {
                    let mol = current_mol.as_mut().ok_or_else(|| {
                        format!("{source}:{line_no}: [ angles ] outside [ moleculetype ]")
                    })?;
                    if cols.len() < 6 {
                        return Err(format!(
                            "{source}:{line_no}: expected `ai aj ak funct th0 ktheta`"
                        ));
                    }
                    let i = parse_index1(cols[0], source, line_no)?;
                    let j = parse_index1(cols[1], source, line_no)?;
                    let k = parse_index1(cols[2], source, line_no)?;
                    let theta_deg = parse_f64(cols[4], source, line_no)?;
                    let ktheta = parse_f64(cols[5], source, line_no)?;
                    mol.angles.push(ItpAngle {
                        i,
                        j,
                        k,
                        theta_deg,
                        ktheta,
                    });
                }
                "settles" => {
                    let mol = current_mol.as_mut().ok_or_else(|| {
                        format!("{source}:{line_no}: [ settles ] outside [ moleculetype ]")
                    })?;
                    if cols.len() < 4 {
                        return Err(format!("{source}:{line_no}: expected `ow funct doh dhh`"));
                    }
                    let o = parse_index1(cols[0], source, line_no)?;
                    let d_oh = parse_f64(cols[2], source, line_no)?;
                    let d_hh = parse_f64(cols[3], source, line_no)?;
                    mol.settles.push(ItpSettle { o, d_oh, d_hh });
                }
                "virtual_sites3" => {
                    let mol = current_mol.as_mut().ok_or_else(|| {
                        format!("{source}:{line_no}: [ virtual_sites3 ] outside [ moleculetype ]")
                    })?;
                    if cols.len() < 7 {
                        return Err(format!(
                            "{source}:{line_no}: expected `site i j k funct a b`"
                        ));
                    }
                    let site = parse_index1(cols[0], source, line_no)?;
                    let i = parse_index1(cols[1], source, line_no)?;
                    let j = parse_index1(cols[2], source, line_no)?;
                    let k = parse_index1(cols[3], source, line_no)?;
                    let a = parse_f64(cols[5], source, line_no)?;
                    let b = parse_f64(cols[6], source, line_no)?;
                    if (a - b).abs() > 1e-12 {
                        return Err(format!(
                            "{source}:{line_no}: asymmetric virtual_sites3 weights ({a}, {b}) are not yet supported"
                        ));
                    }
                    mol.vsites.push(ItpVirtualSite3 {
                        site,
                        i,
                        j,
                        k,
                        a,
                        b,
                    });
                }
                "exclusions" => {
                    let mol = current_mol.as_mut().ok_or_else(|| {
                        format!("{source}:{line_no}: [ exclusions ] outside [ moleculetype ]")
                    })?;
                    if cols.len() >= 2 {
                        let first = parse_index1(cols[0], source, line_no)?;
                        for &other in &cols[1..] {
                            let j = parse_index1(other, source, line_no)?;
                            if first != j {
                                mol.exclusions.push((first.min(j), first.max(j)));
                            }
                        }
                    }
                }
                "molecules" => {
                    if cols.len() >= 2 {
                        let count: usize = cols[1].parse().map_err(|_| {
                            format!("{source}:{line_no}: invalid molecule count '{}'", cols[1])
                        })?;
                        self.molecule_counts.push((cols[0].to_string(), count));
                    }
                }
                _ => {}
            }
        }
        flush_mol(&mut current_mol, &mut self.molecules);
        Ok(())
    }
}

fn parse_f64(tok: &str, source: &str, line_no: usize) -> Result<f64, String> {
    tok.parse::<f64>()
        .map_err(|_| format!("{source}:{line_no}: invalid number '{tok}'"))
}

fn parse_index1(tok: &str, source: &str, line_no: usize) -> Result<usize, String> {
    let v: usize = tok
        .parse()
        .map_err(|_| format!("{source}:{line_no}: invalid 1-based atom index '{tok}'"))?;
    if v == 0 {
        return Err(format!("{source}:{line_no}: atom index must be >= 1"));
    }
    Ok(v - 1)
}
