//! General system, topology, and electrostatics builder for `rattle`.
//!
//! Translates a validated [`SimulationSpec`] plus standard `.itp`/`.top` force-field files and
//! optional `.gro`/`.pdb`/`.xyz`/`.state` structures into an initialized [`md::System`] and
//! per-atom structural metadata.

use crate::formats::{
    AtomRecord, BondKind, ForceFieldLib, ItpAngle, ItpAtom, ItpAtomType, ItpMolecule, ItpPair,
    MAX_ATOMS, Structure, infer_element, pair_key, read_structure,
};
use crate::monte_carlo::{Mixture, PairLj, Report, Rule, Shape, improve};
use crate::spec::{
    CombiningRule, ComponentSpec, ConstantBonds, Diagnostic, ElectrostaticsMethod, Potential,
    SimulationSpec, Units,
};
use md::constraints::{Constraint, Constraints, constrain_positions, constrain_velocities};
use md::rng::Rng;
use md::topology::{Dihedral, Pair14, TypeId};
use md::units::{Energy, Length, Mass, Time};
use md::{
    Angle, AtomType, BAR_PER_KJ_MOL_NM3, Bond, KB_KJ_MOL_K, KE_KJ_NM_MOL_E2, PmeParams,
    SettleParams, SettleTriplet, SimParams, System, Topology, Vec3, VirtualSite,
};
use std::collections::{HashMap, HashSet, VecDeque};
use std::f64::consts::PI;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

/// Avogadro constant in `mol^-1` (CODATA 2018).
const AVOGADRO: f64 = 6.022_140_76e23;

/// Per-atom metadata retained for writing standard `.gro`, `.pdb`, and `.xyz` files.
#[derive(Clone, Debug)]
pub struct AtomMeta {
    pub resnr: usize,
    pub resname: String,
    pub name: String,
    pub element: String,
}

/// Complete built simulation state ready for validation reporting or execution.
pub struct BuiltSimulation {
    pub system: System,
    pub meta: Vec<AtomMeta>,
    pub net_charge: f64,
    pub has_coulomb: bool,
    pub has_topology: bool,
    pub model_summary: String,
    /// The first atom and the number of atoms of each molecule.
    pub molecules: Vec<(usize, usize)>,
    /// For each atom, in the sequence of the bonds of its molecule: the atom, and an atom before it with a bond.
    pub joined: Vec<(usize, usize)>,
    /// What the Monte Carlo moves did for the start positions.
    pub mc: Option<Report>,
    /// The files with the topology and the structure.
    pub inputs: Vec<PathBuf>,
}

/// Interns dynamic force-field labels into `&'static str` for [`md::AtomType`] and [`md::Topology`].
fn intern_label(s: &str) -> &'static str {
    static POOL: OnceLock<Mutex<HashMap<String, &'static str>>> = OnceLock::new();
    let mut map = POOL
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .unwrap();
    if let Some(&existing) = map.get(s) {
        return existing;
    }
    let leaked: &'static str = Box::leak(s.to_string().into_boxed_str());
    map.insert(s.to_string(), leaked);
    leaked
}

/// Discovers directories searched for `.itp` model files and relative paths.
pub fn model_search_dirs(spec_dir: &Path) -> Vec<PathBuf> {
    let mut dirs = vec![spec_dir.to_path_buf(), spec_dir.join("models")];
    if let Ok(env_dir) = std::env::var("RATTLE_MODELS_DIR") {
        dirs.push(PathBuf::from(env_dir));
    }
    if let Ok(cwd) = std::env::current_dir() {
        dirs.push(cwd.join("models"));
        dirs.push(cwd);
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        dirs.push(dir.join("models"));
        if let Some(parent) = dir.parent() {
            dirs.push(parent.join("models"));
        }
    }
    dirs
}

fn resolve_file(raw: &str, search_dirs: &[PathBuf]) -> Option<PathBuf> {
    // `join` gives `raw` if it is an absolute path. The folder of the specification comes first, and the current folder is one of the last.
    for d in search_dirs {
        let cand = d.join(raw);
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

/// Loads all `.itp` includes and inline species/pair definitions into one [`ForceFieldLib`].
pub fn load_forcefield(
    spec: &SimulationSpec,
    spec_dir: &Path,
) -> Result<ForceFieldLib, Vec<Diagnostic>> {
    let mut lib = ForceFieldLib::default();
    let dirs = model_search_dirs(spec_dir);
    let mut errs = Vec::new();

    for (idx, inc) in spec.forcefield.include.iter().enumerate() {
        match resolve_file(inc, &dirs) {
            Some(path) => {
                if let Err(msg) = lib.load_itp(&path, &dirs) {
                    errs.push(Diagnostic::new(
                        "itp_parse_error",
                        format!("$.forcefield.include[{idx}]"),
                        msg,
                        None,
                    ));
                }
            }
            None => errs.push(Diagnostic::new(
                "file_not_found",
                format!("$.forcefield.include[{idx}]"),
                format!("cannot locate topology file '{inc}'"),
                Some(
                    "Provide a valid path or set RATTLE_MODELS_DIR to the models/ directory."
                        .to_string(),
                ),
            )),
        }
    }

    // Inline species act as both an atomtype and a single-atom moleculetype.
    for sp in &spec.forcefield.species {
        lib.atom_types.insert(
            sp.name.clone(),
            ItpAtomType {
                mass: sp.mass,
                sigma: sp.sigma,
                epsilon: sp.epsilon,
                bonded: sp.name.clone(),
            },
        );
        let mut mol = ItpMolecule::new(&sp.name, 1);
        mol.atoms.push(ItpAtom {
            atom_type: sp.name.clone(),
            resname: sp.name.clone(),
            atom_name: sp.name.clone(),
            charge: sp.charge,
            mass: Some(sp.mass),
        });
        if lib.molecules.insert(sp.name.clone(), mol).is_some() {
            errs.push(Diagnostic::new(
                "duplicate_molecule",
                "$.forcefield.species",
                format!("molecule '{}' has two definitions", sp.name),
                None,
            ));
        }
    }

    // Inline pair overrides take precedence over `[ nonbond_params ]`.
    for (idx, pair) in spec.forcefield.pairs.iter().enumerate() {
        for name in [&pair.a, &pair.b] {
            if !lib.atom_types.contains_key(name) {
                errs.push(Diagnostic::new(
                    "unknown_atom_type",
                    format!("$.forcefield.pairs[{idx}]"),
                    format!("atom type '{name}' is not defined"),
                    Some(format!(
                        "Available atom types: {}",
                        sorted_keys(&lib.atom_types).join(", ")
                    )),
                ));
            }
        }
        lib.pair_overrides.push(crate::formats::ItpPairOverride {
            a: pair.a.clone(),
            b: pair.b.clone(),
            sigma: pair.sigma,
            epsilon: pair.epsilon,
        });
    }

    if errs.is_empty() { Ok(lib) } else { Err(errs) }
}

/// Builds and validates the full [`BuiltSimulation`] without launching integration.
pub fn build_simulation(
    spec: &SimulationSpec,
    spec_dir: &Path,
    compute_initial_forces: bool,
) -> Result<BuiltSimulation, Vec<Diagnostic>> {
    let lib = load_forcefield(spec, spec_dir)?;
    let mut inputs = lib.files.clone();
    let dirs = model_search_dirs(spec_dir);
    let combining = combining_rule(spec, &lib)?;
    let real_units = spec.units == Units::Real;

    let structure = match &spec.system.structure {
        Some(raw) => {
            let path = resolve_file(raw, &dirs).ok_or_else(|| {
                vec![Diagnostic::new(
                    "file_not_found",
                    "$.system.structure",
                    format!("cannot locate structure file '{raw}'"),
                    None,
                )]
            })?;
            inputs.push(path.clone());
            Some(read_structure(&path, real_units).map_err(|msg| {
                vec![Diagnostic::new(
                    "structure_parse_error",
                    "$.system.structure",
                    msg,
                    None,
                )]
            })?)
        }
        None => None,
    };

    // Determine ordered molecular components `(molecule_name, count)`.
    let components = resolve_components(spec, &lib, structure.as_ref())?;
    if components.is_empty() {
        return Err(vec![Diagnostic::new(
            "empty_system",
            "$.system.components",
            "system has zero molecules",
            None,
        )]);
    }

    // Verify all referenced molecules and atom types exist.
    let mut errs = Vec::new();
    let mut used_types: Vec<String> = Vec::new();
    // `true` for the types of single atoms, for example ions. The GPU engines find the ions from their type.
    let mut single_atom: Vec<bool> = Vec::new();
    let mut type_to_id: HashMap<String, usize> = HashMap::new();
    let mut total_atoms = 0usize;
    let mut total_mass = 0.0_f64;

    for (mol_name, count) in &components {
        let Some(mol) = lib.molecules.get(mol_name) else {
            errs.push(Diagnostic::new(
                "unknown_molecule",
                "$.system.components",
                format!("molecule '{mol_name}' is not defined in any included .itp or forcefield.species"),
                Some(format!(
                    "Available molecules: {}",
                    sorted_keys(&lib.molecules).join(", ")
                )),
            ));
            continue;
        };
        if mol.atoms.is_empty() {
            errs.push(Diagnostic::new(
                "empty_molecule",
                "$.system.components",
                format!("molecule '{mol_name}' has no atoms"),
                None,
            ));
            continue;
        }
        if let Some(section) = &mol.unsupported {
            errs.push(Diagnostic::new(
                "unsupported_interaction",
                "$.forcefield",
                format!("molecule '{mol_name}' has the section {section}, which rattle does not support"),
                Some("Supported: [ bonds ], [ constraints ], [ angles ], [ dihedrals ], [ pairs ], [ settles ], [ virtual_sites3 ] and [ exclusions ].".to_string()),
            ));
            continue;
        }
        // `count` and the number of atoms in a molecule have limits, thus this cannot overflow.
        total_atoms += mol.atoms.len() * (*count);
        if total_atoms > MAX_ATOMS {
            errs.push(Diagnostic::new(
                "too_many_atoms",
                "$.system.components",
                format!("the system has more than {MAX_ATOMS} atoms"),
                None,
            ));
            return Err(errs);
        }
        for a in &mol.atoms {
            let Some(at) = lib.atom_types.get(&a.atom_type) else {
                errs.push(Diagnostic::new(
                    "unknown_atom_type",
                    "$.forcefield",
                    format!(
                        "atom '{}' in molecule '{mol_name}' references undefined atomtype '{}'",
                        a.atom_name, a.atom_type
                    ),
                    None,
                ));
                continue;
            };
            let m = a.mass.unwrap_or(at.mass);
            total_mass += m * (*count as f64);
            if !type_to_id.contains_key(&a.atom_type) {
                let id = used_types.len();
                type_to_id.insert(a.atom_type.clone(), id);
                used_types.push(a.atom_type.clone());
                single_atom.push(mol.atoms.len() == 1);
            }
        }
    }
    if !errs.is_empty() {
        return Err(errs);
    }

    let (lj_id_of, lj_first) = same_lj(&used_types, &single_atom, &lib);
    for id in type_to_id.values_mut() {
        *id = lj_id_of[*id];
    }
    if let Some(st) = &structure
        && st.atoms.len() != total_atoms
    {
        return Err(vec![Diagnostic::new(
            "atom_count_mismatch",
            "$.system.structure",
            format!(
                "structure contains {} atoms, but topology components expect {total_atoms} atoms",
                st.atoms.len()
            ),
            None,
        )]);
    }

    // Determine initial box lengths.
    let mut box_len = if let Some(b) = spec.system.box_len {
        Vec3::new(b[0], b[1], b[2])
    } else if let Some(st) = &structure {
        st.box_len.ok_or_else(|| {
            vec![Diagnostic::new(
                "missing_box",
                "$.system.box",
                "structure file does not specify a periodic box; set system.box = [Lx, Ly, Lz]",
                None,
            )]
        })?
    } else {
        let density = spec.system.density.unwrap();
        let side = if real_units {
            // density [g/cm^3] -> total_mass [g/mol] / (N_A * 1e-21 cm^3/nm^3 * density)
            let vol_nm3 = total_mass / (AVOGADRO * 1.0e-21 * density);
            vol_nm3.cbrt()
        } else {
            ((total_atoms as f64) / density).cbrt()
        };
        Vec3::cube(side)
    };

    if !(box_len.smallest() > 0.0 && box_len.norm_sq().is_finite()) {
        return Err(vec![Diagnostic::new(
            "invalid_box",
            "$.system.box",
            format!(
                "the box sides must be larger than zero: {}, {}, {}",
                box_len.x, box_len.y, box_len.z
            ),
            None,
        )]);
    }

    // Build global atom arrays and molecular topology entries.
    let mut atom_types: Vec<AtomType> = Vec::with_capacity(lj_first.len());
    for &first in &lj_first {
        let name = &used_types[first];
        let at = &lib.atom_types[name];
        atom_types.push(AtomType {
            sigma: at.sigma,
            epsilon: at.epsilon,
            mass: at.mass,
            label: intern_label(name),
        });
    }

    let mut atom_type_of = Vec::with_capacity(total_atoms);
    let mut type_names: Vec<&str> = Vec::with_capacity(total_atoms);
    let mut charges = Vec::with_capacity(total_atoms);
    let mut masses = Vec::with_capacity(total_atoms);
    let mut meta = Vec::with_capacity(total_atoms);
    let mut bonds = Vec::new();
    let mut constraints: Vec<Constraint> = Vec::new();
    let mut angles = Vec::new();
    let mut dihedrals = Vec::new();
    let mut pairs14 = Vec::new();
    let mut settle_params: Vec<SettleParams> = Vec::new();
    let mut settles = Vec::new();
    let mut vsites = Vec::new();
    let mut exclusions = Vec::new();
    let mut mol_spans: Vec<(usize, usize)> = Vec::new();
    let mut joined: Vec<(usize, usize)> = Vec::new();

    let mut resnr = 0usize;
    let mut atom_offset = 0usize;
    for (mol_name, count) in &components {
        let mol = &lib.molecules[mol_name];
        let local_excl = compute_molecule_exclusions(mol);
        let local_pairs = pairs_of_molecule(mol, mol_name, &lib, combining)?;

        for v in &mol.vsites {
            if mol.vsites.iter().any(|w| [v.i, v.j, v.k].contains(&w.site)) {
                return Err(vec![Diagnostic::new(
                    "virtual_site_of_a_virtual_site",
                    "$.forcefield.include",
                    format!(
                        "the virtual site '{}' in '{mol_name}' gets its position from a different virtual site",
                        mol.atoms[v.site].atom_name
                    ),
                    Some("Use three atoms with a mass.".to_string()),
                )]);
            }
        }
        for v in &mol.vsites {
            let pair = |p: usize| (v.site.min(p), v.site.max(p));
            let near = [v.i, v.j, v.k];
            if let Some(&p) = near.iter().find(|&&p| !local_excl.contains(&pair(p))) {
                return Err(vec![Diagnostic::new(
                    "virtual_site_without_exclusion",
                    "$.forcefield.include",
                    format!(
                        "the virtual site '{}' in '{mol_name}' has forces with '{}', which gives its position",
                        mol.atoms[v.site].atom_name, mol.atoms[p].atom_name
                    ),
                    Some(format!("Add `{} {}` to [ exclusions ].", v.site + 1, p + 1)),
                )]);
            }
            let a = &mol.atoms[v.site];
            if a.mass.unwrap_or(lib.atom_types[&a.atom_type].mass) != 0.0 {
                return Err(vec![Diagnostic::new(
                    "virtual_site_with_mass",
                    "$.forcefield",
                    format!(
                        "the virtual site '{}' in '{mol_name}' has a mass, but it must be 0",
                        a.atom_name
                    ),
                    Some("Put its mass on the other atoms of the molecule.".to_string()),
                )]);
            }
        }

        // Register unique SettleParams for this molecule template.
        let mut local_settle_param_ids = Vec::with_capacity(mol.settles.len());
        for s in &mol.settles {
            if s.o + 2 >= mol.atoms.len() {
                return Err(vec![Diagnostic::new(
                    "invalid_settle",
                    "$.forcefield",
                    format!("SETTLE triplet in molecule '{mol_name}' exceeds molecule atom count"),
                    None,
                )]);
            }
            let mo = mol.atoms[s.o]
                .mass
                .unwrap_or(lib.atom_types[&mol.atoms[s.o].atom_type].mass);
            let mh1 = mol.atoms[s.o + 1]
                .mass
                .unwrap_or(lib.atom_types[&mol.atoms[s.o + 1].atom_type].mass);
            let mh2 = mol.atoms[s.o + 2]
                .mass
                .unwrap_or(lib.atom_types[&mol.atoms[s.o + 2].atom_type].mass);
            if (mh1 - mh2).abs() > 1e-9 {
                return Err(vec![Diagnostic::new(
                    "asymmetric_settle",
                    "$.forcefield",
                    format!("SETTLE requires equal H masses in '{mol_name}'"),
                    None,
                )]);
            }
            if !(mo > 0.0 && mh1 > 0.0) {
                return Err(vec![Diagnostic::new(
                    "settle_without_mass",
                    "$.forcefield",
                    format!("the atoms of [ settles ] in '{mol_name}' need a mass"),
                    None,
                )]);
            }
            let pid = settle_params.len();
            settle_params.push(SettleParams::new(s.d_oh, s.d_hh, mo, mh1));
            local_settle_param_ids.push(pid);
        }

        let (local_bonds, local_constraints) =
            bonds_of_molecule(mol, mol_name, spec.forcefield.constraints, |k| {
                let a = &mol.atoms[k];
                a.mass.unwrap_or(lib.atom_types[&a.atom_type].mass)
            })?;
        let order = order_of_atoms(mol);
        for _ in 0..*count {
            resnr += 1;
            let base = atom_offset;
            mol_spans.push((base, mol.atoms.len()));
            joined.extend(order.iter().map(|&(a, b)| (base + a, base + b)));
            for a in &mol.atoms {
                let tid = type_to_id[&a.atom_type];
                let m = a.mass.unwrap_or(lib.atom_types[&a.atom_type].mass);
                atom_type_of.push(tid as TypeId);
                charges.push(a.charge);
                masses.push(m);
                meta.push(AtomMeta {
                    resnr,
                    resname: a.resname.clone(),
                    name: a.atom_name.clone(),
                    element: infer_element(&a.atom_name),
                });
                type_names.push(&a.atom_type);
            }
            bonds.extend(local_bonds.iter().map(|b: &Bond| Bond {
                i: base + b.i,
                j: base + b.j,
                ..*b
            }));
            constraints.extend(local_constraints.iter().map(|c: &Constraint| Constraint {
                i: base + c.i,
                j: base + c.j,
                ..*c
            }));
            for a in &mol.angles {
                angles.push(Angle {
                    i: base + a.i,
                    j: base + a.j,
                    k: base + a.k,
                    theta0: a.theta_deg * PI / 180.0,
                    ktheta: a.ktheta,
                });
            }
            for d in &mol.dihedrals {
                let [i, j, k, l] = d.atoms.map(|a| base + a);
                dihedrals.push(Dihedral {
                    i,
                    j,
                    k,
                    l,
                    torsion: d.torsion,
                });
            }
            pairs14.extend(local_pairs.iter().map(|p| Pair14 {
                i: base + p.i,
                j: base + p.j,
                ..*p
            }));
            for (si, s) in mol.settles.iter().enumerate() {
                settles.push(SettleTriplet {
                    o: base + s.o,
                    h1: base + s.o + 1,
                    h2: base + s.o + 2,
                    param_idx: local_settle_param_ids[si],
                });
            }
            for v in &mol.vsites {
                vsites.push(VirtualSite {
                    m: base + v.site,
                    o: base + v.i,
                    h1: base + v.j,
                    h2: base + v.k,
                    a: v.a,
                    b: v.b,
                    c: v.c,
                });
            }
            for &(i, j) in &local_excl {
                exclusions.push((base + i, base + j));
            }
            atom_offset += mol.atoms.len();
        }
    }

    // Build initial positions and velocities (from structure or generated lattice).
    let kb = if real_units { KB_KJ_MOL_K } else { 1.0 };
    let pressure_scale = if real_units { BAR_PER_KJ_MOL_NM3 } else { 1.0 };
    let unit_coulomb = if real_units { KE_KJ_NM_MOL_E2 } else { 1.0 };
    // The engines use these values for a system without a topology. With a topology, they use its tables.
    let lj_type = atom_types.iter().find(|t| t.sigma > 0.0 && t.epsilon > 0.0);
    let (rep_sigma, rep_eps) = lj_type.map_or((1.0, 1.0), |t| (t.sigma, t.epsilon));

    let mut pairs = PairLj {
        types: atom_types
            .iter()
            .map(|t| (t.sigma, t.epsilon.max(0.0).sqrt()))
            .collect(),
        geometric: combining == CombiningRule::Geometric,
        own: HashMap::new(),
    };
    for ov in &lib.pair_overrides {
        if let (Some(&i), Some(&j)) = (type_to_id.get(&ov.a), type_to_id.get(&ov.b)) {
            pairs
                .own
                .insert((i.min(j), i.max(j)), (ov.sigma, ov.epsilon));
        }
    }
    let (mut positions, mut velocities, had_velocities) = match &structure {
        Some(st) => {
            check_sequence(st, &meta, &type_names)?;
            let mut pos = Vec::with_capacity(total_atoms);
            let mut vel = Vec::with_capacity(total_atoms);
            // A `.state` file has zeros if the velocities are not known. For a start without movement, set the temperature to zero.
            let all_vel = st.atoms.iter().all(|a| a.vel.is_some())
                && st
                    .atoms
                    .iter()
                    .any(|a| a.vel.is_some_and(|v| v.norm_sq() > 0.0));
            for (i, rec) in st.atoms.iter().enumerate() {
                pos.push(rec.pos);
                vel.push(rec.vel.unwrap_or(Vec3::new(0.0, 0.0, 0.0)));
                if !rec.resname.is_empty() && rec.resname != "ATM" {
                    meta[i].resnr = rec.resnr;
                    meta[i].resname = rec.resname.clone();
                    meta[i].name = rec.name.clone();
                    meta[i].element = rec.element.clone();
                }
            }
            (pos, vel, all_vel)
        }
        None => {
            let mut shapes = Vec::new();
            let mut base = 0;
            for (name, count) in &components {
                let mol = &lib.molecules[name];
                let atoms = base..base + mol.atoms.len();
                let mut r = molecule_template_coords(mol);
                if spec.system.mc_sweeps != Some(0) && mol.atoms.len() > 3 {
                    let inside = |a: usize| atoms.contains(&a);
                    let excluded: HashSet<(usize, usize)> = exclusions
                        .iter()
                        .filter(|e| inside(e.0))
                        .map(|e| (e.0 - base, e.1 - base))
                        .collect();
                    let types = &atom_type_of[atoms.clone()];
                    let mut terms = Vec::new();
                    for i in 0..r.len() {
                        for j in i + 1..r.len() {
                            if !excluded.contains(&(i, j)) && !excluded.contains(&(j, i)) {
                                let (s, e) = pairs.of(types[i] as usize, types[j] as usize);
                                terms.push((i, j, s, e));
                            }
                        }
                    }
                    let near = pairs14.iter().filter(|p| inside(p.i));
                    terms.extend(near.map(|p| (p.i - base, p.j - base, p.sigma, p.epsilon)));
                    let shape = Shape {
                        bonds: mol.connections().map(|b| (b.i, b.j)).collect(),
                        pairs: terms,
                        dihedrals: mol.dihedrals.iter().map(|d| (d.atoms, d.torsion)).collect(),
                        sigma: rep_sigma,
                    };
                    shape.improve(kb * spec.system.temperature, spec.system.seed, &mut r);
                }
                let wrong = mol
                    .connections()
                    .find(|b| ((r[b.i] - r[b.j]).norm() - b.r0).abs() > 0.2 * b.r0);
                if let Some(b) = wrong {
                    return Err(vec![Diagnostic::new(
                        "no_start_shape",
                        "$.system",
                        format!(
                            "`rattle` cannot make a start shape for molecule '{name}' (a ring with the bond {} {})",
                            b.i + 1,
                            b.j + 1
                        ),
                        Some("Use a structure file (system.structure).".to_string()),
                    )]);
                }
                shapes.push(r);
                base += mol.atoms.len() * count;
            }
            let (p, v) = generate_lattice_box(
                &components,
                &shapes,
                &lib,
                box_len,
                spec.system.temperature,
                kb,
                spec.system.seed,
            )?;
            (p, v, true)
        }
    };

    // Place virtual sites consistently from parent atoms.
    for v in &vsites {
        let atoms = [v.o, v.h1, v.h2].map(|a| positions[a]);
        positions[v.m] = v.place(positions[v.m], atoms, box_len).wrap_box(box_len);
        velocities[v.m] = Vec3::new(0.0, 0.0, 0.0);
    }

    // Monte Carlo moves give better positions. Without the option, they only remove the overlaps of a lattice that `rattle` made.
    let mixture = Mixture {
        box_len,
        spans: &mol_spans,
        joined: &joined,
        types: &atom_type_of,
        masses: &masses,
        charges: &charges,
        pairs: &pairs,
        sigma: rep_sigma,
    };
    let sweeps = spec.system.mc_sweeps;
    let mc = if sweeps.unwrap_or(1) > 0 && (sweeps.is_some() || structure.is_none()) {
        let spline = (spec.forcefield.potential == Potential::LjSpline)
            .then(|| md::LjSpline::new(rep_sigma, rep_eps));
        let coulomb = if spec.electrostatics.method == ElectrostaticsMethod::None {
            0.0
        } else {
            spec.electrostatics.coulomb_const.unwrap_or(unit_coulomb)
        };
        let cutoff = spline.map_or(spec.forcefield.cutoff, |s| s.r_c);
        let rule = Rule {
            kt: kb * spec.system.temperature,
            cutoff: cutoff.min(0.5 * box_len.smallest()),
            spline,
            coulomb,
        };
        let (r, v) = (&mut positions, &mut velocities);
        let report = improve(&mixture, rule, sweeps.unwrap_or(0), spec.system.seed, r, v);
        (report.tried > 0).then_some(report)
    } else {
        None
    };
    // Apply optional box enlargement (e.g. liquid slab), preserving whole molecules.
    if let Some(enlarge) = spec.system.enlarge_box {
        let new_box = Vec3::new(
            if enlarge[0] == 0.0 {
                box_len.x
            } else {
                enlarge[0]
            },
            if enlarge[1] == 0.0 {
                box_len.y
            } else {
                enlarge[1]
            },
            if enlarge[2] == 0.0 {
                box_len.z
            } else {
                enlarge[2]
            },
        );
        if new_box.x < box_len.x || new_box.y < box_len.y || new_box.z < box_len.z {
            return Err(vec![Diagnostic::new(
                "invalid_enlarge_box",
                "$.system.enlarge_box",
                "each non-zero side of enlarge_box must be >= the initial box side",
                None,
            )]);
        }
        let shift = (new_box - box_len) * 0.5;
        let mut whole = Vec::new();
        for &(base, len) in &mol_spans {
            whole_molecule(&joined[base..base + len], &positions, box_len, &mut whole);
            let to = whole[0].wrap_box(box_len) - whole[0] + shift;
            for (k, r) in whole.iter().enumerate() {
                positions[base + k] = (*r + to).wrap_box(new_box);
            }
        }
        box_len = new_box;
    }

    // Pre-flight physics checks on box, cutoff, and charges.
    let mut rc = spec.forcefield.cutoff;
    let rep_mass = masses.iter().copied().find(|&m| m > 0.0).unwrap_or(1.0);

    let any_charge = charges.iter().any(|&q| q.abs() > 0.0);
    let net_charge: f64 = charges.iter().sum();
    let has_coulomb = match spec.electrostatics.method {
        ElectrostaticsMethod::None => false,
        ElectrostaticsMethod::Auto => any_charge,
        ElectrostaticsMethod::Pme => true,
    };

    if has_coulomb && net_charge.abs() > 1e-4 {
        return Err(vec![Diagnostic::new(
            "non_neutral_charge",
            "$.electrostatics",
            format!(
                "system net charge is {net_charge:+.6} e (PME requires an electrically neutral box)"
            ),
            Some(
                "Balance counter-ions or check partial charges in the included .itp files."
                    .to_string(),
            ),
        )]);
    }

    let is_simple_lj = !real_units
        && atom_types.len() == 1
        && lj_type.is_some()
        && masses.iter().all(|&m| m == rep_mass)
        && bonds.is_empty()
        && constraints.is_empty()
        && angles.is_empty()
        && dihedrals.is_empty()
        && pairs14.is_empty()
        && settles.is_empty()
        && vsites.is_empty()
        && exclusions.is_empty()
        && lib.pair_overrides.is_empty();

    if spec.forcefield.potential == Potential::LjSpline {
        if has_coulomb || !is_simple_lj {
            return Err(vec![Diagnostic::new(
                "lj_spline_incompatible",
                "$.forcefield.potential",
                "lj-spline currently supports neutral single-species atomic fluids in lj units",
                Some(
                    "Use potential = \"lj-cut\" for charged, molecular, or multi-species systems."
                        .to_string(),
                ),
            )]);
        }
        rc = md::LjSpline::new(rep_sigma, rep_eps).r_c;
        if (spec.forcefield.cutoff - rc).abs() > 1e-3 * rc {
            return Err(vec![Diagnostic::new(
                "lj_spline_cutoff",
                "$.forcefield.cutoff",
                format!(
                    "lj-spline has a fixed cutoff of {rc:.6}, and the specification gives {}",
                    spec.forcefield.cutoff
                ),
                Some(format!("Set forcefield.cutoff = {rc:.6}.")),
            )]);
        }
    }

    if rc > 0.5 * box_len.smallest() {
        return Err(vec![Diagnostic::new(
            "cutoff_exceeds_half_box",
            "$.forcefield.cutoff",
            format!(
                "cutoff ({rc:.4}) exceeds half the smallest box side ({:.4})",
                0.5 * box_len.smallest()
            ),
            Some(
                "Decrease forcefield.cutoff or increase the box size / molecule count.".to_string(),
            ),
        )]);
    }

    let params = match spec.forcefield.potential {
        Potential::LjSpline => SimParams::lj_spline(
            Time(spec.integrator.dt),
            box_len,
            Length(rep_sigma),
            Energy(rep_eps),
            Mass(rep_mass),
        ),
        Potential::LjCut => SimParams::new(
            Time(spec.integrator.dt),
            box_len,
            Length(rc),
            Length(rep_sigma),
            Energy(rep_eps),
            Mass(rep_mass),
        ),
    }
    .map_err(|e| {
        vec![Diagnostic::new(
            "invalid_params",
            "$.forcefield",
            e.describe(),
            None,
        )]
    })?;

    // Atoms of different molecules that are much too near each other give forces that no time step can follow.
    let mixture = Mixture { box_len, ..mixture };
    if let Some((i, j, r, limit)) = mixture.first_overlap(&positions) {
        return Err(vec![Diagnostic::new(
            "overlapping_atoms",
            "$.system",
            format!(
                "atoms {} and {} of different molecules overlap (distance {r:.3e}, limit {limit:.3e})",
                i + 1,
                j + 1
            ),
            Some(
                if mc.is_none() {
                    "Set system.mc_sweeps, increase box size, decrease density, or inspect the input structure."
                } else {
                    "Increase box size or decrease density. The Monte Carlo moves did not find positions without an overlap."
                }
                .to_string(),
            ),
        )]);
    }

    // Generate velocities if the input structure had none.
    if !had_velocities {
        velocities = init_velocities_for_system(
            &positions,
            &masses,
            &settles,
            &settle_params,
            &vsites,
            box_len,
            spec.system.temperature,
            kb,
            spec.system.seed,
        );
    }

    // The positions of a file have rounding errors, and the velocities are random. Both must agree with the constraints.
    if !constraints.is_empty() {
        let mut in_water = vec![false; masses.len()];
        for t in &settles {
            (in_water[t.o], in_water[t.h1], in_water[t.h2]) = (true, true, true);
        }
        let wrong = |c: &&Constraint| {
            !(masses[c.i] > 0.0 && masses[c.j] > 0.0) || in_water[c.i] || in_water[c.j]
        };
        if let Some(c) = constraints.iter().find(wrong) {
            return Err(vec![Diagnostic::new(
                "invalid_constraint",
                "$.forcefield",
                format!(
                    "the constraint of the atoms {} and {} needs two atoms with a mass, and not in [ settles ]",
                    c.i + 1,
                    c.j + 1
                ),
                None,
            )]);
        }
        let all = Constraints::new(&constraints, &masses);
        let (old, groups) = (positions.clone(), all.groups());
        let same = |k: usize| k;
        constrain_positions(
            &all,
            box_len,
            1.0,
            groups,
            same,
            same,
            &mut positions,
            |a| old[a],
            |r, a| r[a],
            |r, a, new, _| r[a] = new.wrap_box(box_len),
        );
        constrain_velocities(
            &all,
            box_len,
            groups,
            same,
            same,
            &mut velocities,
            |a| positions[a],
            |v, a| v[a],
            |v, a, new| v[a] = new,
        );
        let finite = |v: &[Vec3]| v.iter().all(|r| r.norm_sq().is_finite());
        // One molecule of each kind is sufficient.
        let mut first = 0;
        let mut starts = Vec::new();
        for (name, count) in &components {
            let len = lib.molecules[name].atoms.len();
            starts.push(first..first + len);
            first += len * count;
        }
        let examined = |g: &usize| starts.iter().any(|s| s.contains(&all.atoms_of(*g)[0]));
        let dependent = (0..groups)
            .filter(examined)
            .find(|&g| !all.independent(g, box_len, |a| positions[a]));
        if let Some(g) = dependent.filter(|_| finite(&positions)) {
            return Err(vec![Diagnostic::new(
                "invalid_constraint",
                "$.forcefield",
                format!(
                    "the molecule with atom {} has more constraints than degrees of freedom that they can remove",
                    all.atoms_of(g)[0] + 1
                ),
                Some("Remove the constraints that the others make unnecessary.".to_string()),
            )]);
        }
        // The atoms moved, thus their virtual sites must also move.
        for v in &vsites {
            let atoms = [v.o, v.h1, v.h2].map(|a| positions[a]);
            positions[v.m] = v.place(positions[v.m], atoms, box_len).wrap_box(box_len);
        }
        if !(finite(&positions) && finite(&velocities)) {
            return Err(vec![Diagnostic::new(
                "invalid_constraint",
                "$.system",
                "the start positions do not agree with the lengths of the constraints",
                Some("Inspect the structure file and [ constraints ].".to_string()),
            )]);
        }
    }
    let generated = structure.is_none() && !constraints.is_empty();

    let mut system = System::from_state_without_forces(positions, velocities, params);

    // Build topology whenever needed (real units, multi-species, or bonded/constrained molecules).
    let need_topology = !is_simple_lj;
    let model_summary = components
        .iter()
        .map(|(m, c)| format!("{c}x {m}"))
        .collect::<Vec<_>>()
        .join(" + ");

    let topo_opt = if need_topology {
        let mut topo = Topology::new(
            atom_types,
            atom_type_of,
            bonds,
            angles,
            settle_params,
            settles,
            exclusions,
            rc,
            kb,
            pressure_scale,
            intern_label(&model_summary),
        );
        // The masses of `[ atoms ]` replace those of `[ atomtypes ]`.
        topo.set_masses(masses);
        // Apply geometric combining rule if requested before pair overrides.
        if combining == CombiningRule::Geometric {
            topo.set_geometric();
        }
        // Apply explicit `[ nonbond_params ]` and inline `forcefield.pairs`.
        for ov in &lib.pair_overrides {
            if let (Some(&ti), Some(&tj)) = (type_to_id.get(&ov.a), type_to_id.get(&ov.b)) {
                topo.set_lj_pair(ti, tj, ov.sigma, ov.epsilon);
            }
        }
        if !vsites.is_empty() {
            topo.set_vsites(vsites);
        }
        topo.set_torsions(dihedrals, pairs14);
        topo.set_constraints(&constraints);
        Some(topo)
    } else {
        None
    };

    let pme_opt = if has_coulomb {
        let ke = spec.electrostatics.coulomb_const.unwrap_or(unit_coulomb);
        let mut pme = if real_units {
            PmeParams::auto_spacing(
                box_len,
                rc,
                spec.electrostatics.rtol,
                ke,
                spec.electrostatics
                    .fourier_spacing
                    .unwrap_or(md::DEFAULT_FOURIER_SPACING_NM),
            )
        } else {
            match spec.electrostatics.fourier_spacing {
                Some(h) => PmeParams::auto_spacing(box_len, rc, spec.electrostatics.rtol, ke, h),
                None => PmeParams::auto(box_len, rc, spec.electrostatics.rtol, ke),
            }
        };
        if let Some(a) = spec.electrostatics.alpha {
            pme = PmeParams::new(a, pme.grid_n, ke);
        }
        if let Some(g) = spec.electrostatics.grid {
            pme = PmeParams::new(pme.alpha, g, ke);
        }
        let points = pme.grid_n.iter().fold(1.0, |p, &n| p * n as f64);
        if points > MAX_PME_POINTS || pme.grid_n.iter().any(|&n| n > 4096) {
            return Err(vec![Diagnostic::new(
                "pme_grid_too_large",
                "$.electrostatics",
                format!(
                    "the PME grid would have {} x {} x {} points",
                    pme.grid_n[0], pme.grid_n[1], pme.grid_n[2]
                ),
                Some("Use a larger fourier_spacing or rtol, or a smaller box.".to_string()),
            )]);
        }
        Some(pme)
    } else {
        None
    };

    match (topo_opt, pme_opt) {
        (Some(topo), Some(pme)) => {
            if compute_initial_forces {
                system.set_topology_and_pme(topo, charges, pme);
            } else {
                system.install_topology_and_pme(topo, charges, pme);
            }
        }
        (Some(topo), None) => {
            if compute_initial_forces {
                system.set_topology(topo);
            } else {
                system.install_topology(topo);
            }
        }
        (None, Some(pme)) => {
            if compute_initial_forces {
                system.set_charges_and_pme(charges, pme);
            } else {
                system.install_charges_and_pme(charges, pme);
            }
        }
        (None, None) => {
            if compute_initial_forces {
                let _ = system.compute_forces();
            }
        }
    }

    if (!had_velocities || generated) && spec.system.temperature > 0.0 {
        system.zero_momentum();
        system.rescale_temperature(spec.system.temperature);
    }

    Ok(BuiltSimulation {
        has_topology: system.topology().is_some(),
        system,
        meta,
        net_charge,
        has_coulomb,
        model_summary,
        molecules: mol_spans,
        joined,
        mc,
        inputs,
    })
}

/// The combination rule from `forcefield.combining`, or from `[ defaults ]` of the topology. Without them, it is Lorentz-Berthelot.
fn combining_rule(
    spec: &SimulationSpec,
    lib: &ForceFieldLib,
) -> Result<CombiningRule, Vec<Diagnostic>> {
    let from_file = lib.defaults.map(|d| match d.comb_rule {
        2 => CombiningRule::LorentzBerthelot,
        _ => CombiningRule::Geometric,
    });
    match (spec.forcefield.combining, from_file) {
        (Some(a), Some(b)) if a != b => Err(vec![Diagnostic::new(
            "combining_rule_conflict",
            "$.forcefield.combining",
            "forcefield.combining is different from comb-rule in [ defaults ]",
            Some("Remove forcefield.combining to use the rule of the topology.".to_string()),
        )]),
        (Some(a), _) => Ok(a),
        (None, b) => Ok(b.unwrap_or(CombiningRule::LorentzBerthelot)),
    }
}

/// For each atom of a molecule, in a sequence from atom to atom: the atom, and an atom before it in the sequence that has a bond with it. An
/// atom without such a bond has the atom with the number before it. The first atom has its own number.
fn order_of_atoms(mol: &ItpMolecule) -> Vec<(usize, usize)> {
    let n = mol.atoms.len();
    let mut near: Vec<Vec<usize>> = vec![Vec::new(); n];
    let bonds = mol.connections().map(|b| (b.i, b.j));
    let water = mol
        .settles
        .iter()
        .flat_map(|s| [(s.o, s.o + 1), (s.o, s.o + 2)]);
    let sites = mol.vsites.iter().map(|v| (v.i, v.site));
    for (a, b) in bonds.chain(water).chain(sites) {
        near[a].push(b);
        near[b].push(a);
    }
    let mut order = Vec::with_capacity(n);
    let mut found = vec![false; n];
    for first in 0..n {
        if found[first] {
            continue;
        }
        found[first] = true;
        let mut next = order.len();
        order.push((first, first.saturating_sub(1)));
        while next < order.len() {
            let a = order[next].0;
            next += 1;
            for &b in &near[a] {
                if !std::mem::replace(&mut found[b], true) {
                    order.push((b, a));
                }
            }
        }
    }
    order
}

/// Puts the atoms of one molecule in `out` without the jumps at the sides of the box. `joined` is the part of `BuiltSimulation::joined` for
/// this molecule. Only two atoms with a bond must be nearer than one half of the box. The full molecule can be longer.
pub fn whole_molecule(joined: &[(usize, usize)], r: &[Vec3], box_len: Vec3, out: &mut Vec<Vec3>) {
    out.clear();
    out.resize(joined.len(), Vec3::new(0.0, 0.0, 0.0));
    let base = joined[0].0;
    out[0] = r[base];
    for &(a, b) in &joined[1..] {
        out[a - base] = out[b - base] + (r[a] - r[b]).min_image(box_len);
    }
}

/// The harmonic bonds and the constraints of one molecule. The option `constant` of the input makes constraints from some bonds.
///
/// Hydrogen has a name that starts with `H` or `h`, as in GROMACS. Here, a name such as `1HB` is also correct. A heavy atom is not hydrogen, for
/// example `HG` for mercury. A constraint removes one degree of freedom, thus each pair of atoms can have only one.
fn bonds_of_molecule(
    mol: &ItpMolecule,
    name: &str,
    constant: ConstantBonds,
    mass: impl Fn(usize) -> f64,
) -> Result<(Vec<Bond>, Vec<Constraint>), Vec<Diagnostic>> {
    let hydrogen = |k: usize| {
        let letters = mol.atoms[k]
            .atom_name
            .trim_start_matches(|c: char| c.is_ascii_digit());
        letters.starts_with(['H', 'h']) && mass(k) < 10.0
    };
    let (mut bonds, mut constraints): (Vec<Bond>, Vec<Constraint>) = (Vec::new(), Vec::new());
    let mut lengths: HashMap<(usize, usize), f64> = HashMap::new();
    for b in &mol.bonds {
        let is_constant = match constant {
            _ if !b.connects() => false,
            _ if b.kind != BondKind::Harmonic => true,
            ConstantBonds::None => false,
            ConstantBonds::Hydrogen => hydrogen(b.i) || hydrogen(b.j),
            ConstantBonds::All => true,
        };
        if !is_constant {
            bonds.push(Bond {
                i: b.i,
                j: b.j,
                r0: b.r0,
                kb: b.kb,
            });
            continue;
        }
        match lengths.insert((b.i.min(b.j), b.i.max(b.j)), b.r0) {
            None => constraints.push(Constraint {
                i: b.i,
                j: b.j,
                d: b.r0,
            }),
            Some(old) if (old - b.r0).abs() < 1e-9 => {}
            Some(old) => {
                return Err(vec![Diagnostic::new(
                    "invalid_constraint",
                    "$.forcefield",
                    format!(
                        "the atoms {} and {} of '{name}' have two different constant lengths ({old} and {})",
                        b.i + 1,
                        b.j + 1,
                        b.r0
                    ),
                    None,
                )]);
            }
        }
    }
    Ok((bonds, constraints))
}

/// The pairs of `[ pairs ]` with all their parameters, for one molecule.
fn pairs_of_molecule(
    mol: &ItpMolecule,
    name: &str,
    lib: &ForceFieldLib,
    combining: CombiningRule,
) -> Result<Vec<Pair14>, Vec<Diagnostic>> {
    let defaults = lib.defaults;
    let charge_scale = defaults.map_or(1.0, |d| d.fudge_qq);
    let one = |p: &ItpPair| {
        let (a, b) = (&mol.atoms[p.i].atom_type, &mol.atoms[p.j].atom_type);
        let (ta, tb) = (&lib.atom_types[a], &lib.atom_types[b]);
        let (sigma, epsilon) = if let Some(lj) = p.lj {
            lj
        } else if let Some(&lj) = lib.pair_types.get(&pair_key(a, b)) {
            lj
        } else if let Some(d) = defaults.filter(|d| d.gen_pairs) {
            let sigma = match combining {
                CombiningRule::Geometric => (ta.sigma * tb.sigma).sqrt(),
                CombiningRule::LorentzBerthelot => 0.5 * (ta.sigma + tb.sigma),
            };
            (sigma, d.fudge_lj * (ta.epsilon * tb.epsilon).sqrt())
        } else {
            return Err(vec![Diagnostic::new(
                "pair_without_parameters",
                "$.forcefield",
                format!("the pair {} {} in [ pairs ] of '{name}' has no parameters", p.i + 1, p.j + 1),
                Some("Add them to the line or to [ pairtypes ], or use gen-pairs = yes in [ defaults ].".to_string()),
            )]);
        };
        Ok(Pair14 {
            i: p.i,
            j: p.j,
            sigma,
            epsilon,
            charge_scale,
        })
    };
    mol.pairs.iter().map(one).collect()
}

/// Finds the atom types with the same LJ values, because the engines need only one type for all of them. Names, masses and charges have no
/// effect on the LJ force. Gives the new number of each type, and the first type with each new number.
///
/// A type in `[ nonbond_params ]` keeps its own number, because its pairs have different values.
fn same_lj(
    names: &[String],
    single_atom: &[bool],
    lib: &ForceFieldLib,
) -> (Vec<usize>, Vec<usize>) {
    let special: HashSet<&str> = lib
        .pair_overrides
        .iter()
        .flat_map(|p| [p.a.as_str(), p.b.as_str()])
        .collect();
    let mut known: HashMap<(u64, u64, bool), usize> = HashMap::new();
    let (mut new_id, mut first) = (Vec::with_capacity(names.len()), Vec::new());
    for (i, name) in names.iter().enumerate() {
        let t = &lib.atom_types[name];
        let next = first.len();
        let id = if special.contains(name.as_str()) {
            next
        } else {
            *known
                .entry((t.sigma.to_bits(), t.epsilon.to_bits(), single_atom[i]))
                .or_insert(next)
        };
        if id == next {
            first.push(i);
        }
        new_id.push(id);
    }
    (new_id, first)
}

/// Makes sure that the atoms of the structure have the sequence of the topology. Names can be different (`OW` and `O`), but all atoms of one
/// type must have the same element, and it must not be a different chemical element than that of the topology.
fn check_sequence(
    st: &Structure,
    meta: &[AtomMeta],
    type_names: &[&str],
) -> Result<(), Vec<Diagnostic>> {
    const ELEMENTS: &[&str] = &[
        "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S",
        "Cl", "Ar", "K", "Ca", "Fe", "Cu", "Zn", "Br", "Kr", "Ag", "I", "Xe", "Cs", "Ba", "Au",
    ];
    let is_element = |e: &str| ELEMENTS.contains(&e);
    // `HA` and `HB` are names of hydrogen atoms. If a name has no known element, only its first letter is of use.
    let kind = |e: &str| {
        if is_element(e) {
            e.to_string()
        } else {
            e[..1].to_ascii_uppercase()
        }
    };
    let mut element_of: HashMap<&str, (String, usize)> = HashMap::new();
    for (i, (rec, top)) in st.atoms.iter().zip(meta).enumerate() {
        // A `.state` file has no names.
        if rec.element == "X" || rec.element.is_empty() {
            continue;
        }
        let t = type_names[i];
        let same_name = rec.name.eq_ignore_ascii_case(&top.name);
        let element = kind(&rec.element);
        let first_atom = element_of.entry(t).or_insert((element.clone(), i));
        let (first, at) = first_atom.clone();
        let wanted = kind(&top.element);
        let other = element != wanted && is_element(&element) && is_element(&wanted) && !same_name;
        if other || (first != element && !same_name) {
            return Err(vec![Diagnostic::new(
                "atom_sequence_mismatch",
                "$.system.structure",
                format!(
                    "atom {} of the structure is '{}', but the topology has '{}' (type '{}') there{}",
                    i + 1,
                    rec.name,
                    top.name,
                    t,
                    if first == element {
                        String::new()
                    } else {
                        format!("; atom {} of the same type is '{}'", at + 1, st.atoms[at].name)
                    }
                ),
                Some(
                    "The atoms of the structure must have the sequence of system.components and of [ atoms ]."
                        .to_string(),
                ),
            )]);
        }
    }
    Ok(())
}

fn resolve_components(
    spec: &SimulationSpec,
    lib: &ForceFieldLib,
    structure: Option<&Structure>,
) -> Result<Vec<(String, usize)>, Vec<Diagnostic>> {
    if !spec.system.components.is_empty() {
        return Ok(spec
            .system
            .components
            .iter()
            .map(|c: &ComponentSpec| (c.molecule.clone(), c.count))
            .collect());
    }
    if !lib.molecule_counts.is_empty() {
        return Ok(lib.molecule_counts.clone());
    }
    let Some(st) = structure else {
        return Err(vec![Diagnostic::new(
            "missing_components",
            "$.system.components",
            "no molecules specified in system.components or [ molecules ]",
            None,
        )]);
    };
    if lib.molecules.len() == 1 {
        let (name, mol) = lib.molecules.iter().next().unwrap();
        let n_per = mol.atoms.len();
        if n_per == 0 || st.atoms.len() % n_per != 0 {
            return Err(vec![Diagnostic::new(
                "atom_count_mismatch",
                "$.system.structure",
                format!(
                    "structure has {} atoms, not divisible by molecule '{name}' ({n_per} atoms)",
                    st.atoms.len()
                ),
                None,
            )]);
        }
        return Ok(vec![(name.clone(), st.atoms.len() / n_per)]);
    }
    // Infer contiguous component runs from residue names in the structure file.
    let mut out: Vec<(String, usize)> = Vec::new();
    let mut idx = 0usize;
    while idx < st.atoms.len() {
        let resname = &st.atoms[idx].resname;
        // The name of the molecule, or the residue name of only one molecule.
        let mut same = lib
            .molecules
            .values()
            .filter(|m| m.atoms.first().is_some_and(|a| a.resname == *resname));
        let by_residue = same.next().filter(|_| same.next().is_none());
        let Some(mol) = lib.molecules.get(resname).or(by_residue) else {
            return Err(vec![Diagnostic::new(
                "cannot_infer_components",
                "$.system.components",
                format!(
                    "cannot match structure residue '{resname}' at atom {} to a molecule type",
                    idx + 1
                ),
                Some("Provide system.components explicitly.".to_string()),
            )]);
        };
        let n_per = mol.atoms.len();
        if idx + n_per > st.atoms.len() {
            return Err(vec![Diagnostic::new(
                "atom_count_mismatch",
                "$.system.structure",
                format!("truncated molecule '{}' at atom {}", mol.name, idx + 1),
                None,
            )]);
        }
        if let Some(last) = out.last_mut()
            && last.0 == mol.name
        {
            last.1 += 1;
        } else {
            out.push((mol.name.clone(), 1));
        }
        idx += n_per;
    }
    Ok(out)
}

/// Computes all canonical `(i < j)` intramolecular exclusion pairs for one molecule template.
fn compute_molecule_exclusions(mol: &ItpMolecule) -> Vec<(usize, usize)> {
    let n = mol.atoms.len();
    let mut pairs: Vec<(usize, usize)> = mol.exclusions.clone();
    let mut adj = vec![Vec::<usize>::new(); n];
    for b in &mol.bonds {
        let excluded = b.connects() && b.kind != BondKind::ConstantWithoutExclusions;
        if excluded && b.i < n && b.j < n && b.i != b.j {
            adj[b.i].push(b.j);
            adj[b.j].push(b.i);
        }
    }
    for s in &mol.settles {
        for &(u, v) in &[(s.o, s.o + 1), (s.o, s.o + 2), (s.o + 1, s.o + 2)] {
            if u < n && v < n {
                adj[u].push(v);
                adj[v].push(u);
                pairs.push((u.min(v), u.max(v)));
            }
        }
    }
    // A virtual site makes no exclusions, as in GROMACS. `[ exclusions ]` must contain them.
    if mol.nrexcl > 0 {
        for src in 0..n {
            let mut dist = vec![usize::MAX; n];
            let mut q = VecDeque::new();
            dist[src] = 0;
            q.push_back(src);
            while let Some(u) = q.pop_front() {
                if dist[u] >= mol.nrexcl {
                    continue;
                }
                for &w in &adj[u] {
                    if dist[w] == usize::MAX {
                        dist[w] = dist[u] + 1;
                        pairs.push((src.min(w), src.max(w)));
                        q.push_back(w);
                    }
                }
            }
        }
    }
    pairs.sort_unstable();
    pairs.dedup();
    pairs
}

/// Computes local template coordinates for one molecule from its `.itp` geometry.
fn molecule_template_coords(mol: &ItpMolecule) -> Vec<Vec3> {
    let n = mol.atoms.len();
    let mut r = vec![Vec3::new(0.0, 0.0, 0.0); n];
    if n <= 1 {
        return r;
    }
    if let Some(s) = mol.settles.first() {
        let half_hh = 0.5 * s.d_hh;
        let y = (s.d_oh * s.d_oh - half_hh * half_hh).max(1e-12).sqrt();
        r[s.o] = Vec3::new(0.0, 0.0, 0.0);
        r[s.o + 1] = Vec3::new(half_hh, y, 0.0);
        r[s.o + 2] = Vec3::new(-half_hh, y, 0.0);
        for v in &mol.vsites {
            let (d1, d2) = (r[v.j] - r[v.i], r[v.k] - r[v.i]);
            r[v.site] = r[v.i] + d1 * v.a + d2 * v.b + d1.cross(d2) * v.c;
        }
        return r;
    }
    if n == 2 {
        let d = mol.connections().next().map_or(0.1, |b| b.r0);
        r[1] = Vec3::new(d, 0.0, 0.0);
        return r;
    }
    if n == 3
        && let Some(ang) = mol.angles.first()
    {
        let bond_len = |u: usize, v: usize| -> f64 {
            mol.bonds
                .iter()
                .find(|b| (b.i == u && b.j == v) || (b.i == v && b.j == u))
                .map_or(0.1, |b| b.r0)
        };
        let r_ji = bond_len(ang.j, ang.i);
        let r_jk = bond_len(ang.j, ang.k);
        let th = ang.theta_deg * PI / 180.0;
        r[ang.j] = Vec3::new(0.0, 0.0, 0.0);
        r[ang.i] = Vec3::new(r_ji, 0.0, 0.0);
        r[ang.k] = Vec3::new(r_jk * th.cos(), r_jk * th.sin(), 0.0);
        return r;
    }
    chain_geometry(mol)
}

/// The positions of the atoms from the bonds and angles. Each atom gets its place from the atoms near it, as in a chain in which all
/// angles of the bonds are as wide as possible. Rings are not closed, thus a molecule with a ring needs a structure file.
fn chain_geometry(mol: &ItpMolecule) -> Vec<Vec3> {
    let n = mol.atoms.len();
    let mut near: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    for b in mol.connections() {
        near[b.i].push((b.j, b.r0));
        near[b.j].push((b.i, b.r0));
    }
    let angle = |a: usize, b: usize, c: usize| {
        let same = |t: &&ItpAngle| t.j == b && ((t.i, t.k) == (a, c) || (t.i, t.k) == (c, a));
        mol.angles.iter().find(same).map_or(109.5, |t| t.theta_deg)
    };
    let unit = |v: Vec3| v * (1.0 / v.norm().max(1e-12));
    let mut r: Vec<Option<Vec3>> = vec![None; n];
    let mut end = Vec3::new(0.0, 0.0, 0.0);
    for first in 0..n {
        if r[first].is_some() {
            continue;
        }
        // An atom without a bond to the atoms before it starts a new part, next to them.
        r[first] = Some(end);
        let mut queue = VecDeque::from([(first, None)]);
        while let Some((a, above)) = queue.pop_front() {
            let center = r[a].unwrap_or(end);
            // The neighbors with a position, in their sequence. The first one gives the axis, and the second one the plane.
            let mut placed: Vec<usize> = Vec::from_iter(above);
            for &(b, length) in &near[a] {
                if r[b].is_some() {
                    continue;
                }
                let way = if let Some(&c) = placed.first() {
                    let at = r[c].unwrap_or(center);
                    let axis = unit(at - center);
                    // The direction to the atom behind `c` gives the plane. The new bond is on the other side of it.
                    let behind = near[c].iter().find(|&&(d, _)| d != a && r[d].is_some());
                    let plane = behind
                        .and_then(|&(d, _)| r[d])
                        .map_or(Vec3::new(0.3, 1.0, 0.2), |p| at - p);
                    let side = unit(plane - axis * plane.dot(axis));
                    let third = axis.cross(side);
                    let theta = angle(c, a, b).to_radians();
                    // The turn around the axis that gives the correct angle with the second neighbor. The next atom is on the other side.
                    let turn = placed.get(1).map_or(0.0, |&d| {
                        let (one, two) = (angle(c, a, d).to_radians(), angle(d, a, b).to_radians());
                        let part = (two.cos() - one.cos() * theta.cos())
                            / (one.sin() * theta.sin()).max(1e-9);
                        let sign = if placed.len() % 2 == 0 { 1.0 } else { -1.0 };
                        sign * part.clamp(-1.0, 1.0).acos()
                    });
                    let flat = side * turn.cos() + third * turn.sin();
                    axis * theta.cos() + flat * theta.sin()
                } else {
                    Vec3::new(1.0, 0.0, 0.0)
                };
                r[b] = Some(center + way * length);
                placed.push(b);
                end = center + way * length + Vec3::new(0.0, 0.0, 0.15);
                queue.push_back((b, Some(a)));
            }
        }
        end = end + Vec3::new(0.0, 0.0, 0.15);
    }
    r.into_iter().map(|p| p.unwrap_or(end)).collect()
}

/// A larger PME grid uses more than 8 GB.
const MAX_PME_POINTS: f64 = 5.0e8;

/// The number of cells along each side for `n` cells or more, with almost the same length of a cell along the three sides.
fn lattice_cells(box_len: Vec3, n: usize) -> [usize; 3] {
    let sides = [box_len.x, box_len.y, box_len.z];
    // A side that is shorter than a cell has one cell. The other sides then divide the atoms between them.
    let mut c = [0usize; 3];
    let mut spacing = 0.0;
    for _ in 0..3 {
        let open = || (0..3).filter(|&k| c[k] == 0);
        let volume: f64 = open().map(|k| sides[k]).product();
        spacing = (volume / n as f64).powf(1.0 / open().count() as f64);
        let shortest = open().min_by(|&a, &b| sides[a].total_cmp(&sides[b]));
        let Some(k) = shortest.filter(|&k| sides[k] < spacing) else {
            break;
        };
        c[k] = 1;
    }
    for k in 0..3 {
        if c[k] == 0 {
            c[k] = (sides[k] / spacing).round().max(1.0) as usize;
        }
    }
    while c[0] * c[1] * c[2] < n {
        let length = |k: usize| sides[k] / (c[k] as f64);
        let k = (0..3).fold(0, |a, b| if length(b) > length(a) { b } else { a });
        c[k] += 1;
    }
    c
}

fn generate_lattice_box(
    components: &[(String, usize)],
    shapes: &[Vec<Vec3>],
    lib: &ForceFieldLib,
    box_len: Vec3,
    temperature: f64,
    kb: f64,
    seed: u64,
) -> Result<(Vec<Vec3>, Vec<Vec3>), Vec<Diagnostic>> {
    let total_mols: usize = components.iter().map(|(_, c)| *c).sum();
    let mut rng = Rng::new(seed);

    // Single atoms start on an FCC lattice, and molecules on a simple lattice.
    let all_monoatomic = components
        .iter()
        .all(|(name, _)| lib.molecules[name].atoms.len() == 1);
    let mut sites: Vec<Vec3> = Vec::with_capacity(total_mols);
    if all_monoatomic {
        let basis = [
            Vec3::new(0.25, 0.25, 0.25),
            Vec3::new(0.75, 0.75, 0.25),
            Vec3::new(0.75, 0.25, 0.75),
            Vec3::new(0.25, 0.75, 0.75),
        ];
        let [cx, cy, cz] = lattice_cells(box_len, total_mols.div_ceil(4));
        let cell = Vec3::new(
            box_len.x / (cx as f64),
            box_len.y / (cy as f64),
            box_len.z / (cz as f64),
        );
        for ix in 0..cx {
            for iy in 0..cy {
                for iz in 0..cz {
                    for b in basis {
                        sites.push(Vec3::new(
                            ((ix as f64) + b.x) * cell.x,
                            ((iy as f64) + b.y) * cell.y,
                            ((iz as f64) + b.z) * cell.z,
                        ));
                    }
                }
            }
        }
    } else {
        let [nx, ny, nz] = lattice_cells(box_len, total_mols);
        let dx = box_len.x / (nx as f64);
        let dy = box_len.y / (ny as f64);
        let dz = box_len.z / (nz as f64);
        for ix in 0..nx {
            for iy in 0..ny {
                for iz in 0..nz {
                    sites.push(Vec3::new(
                        ((ix as f64) + 0.5) * dx,
                        ((iy as f64) + 0.5) * dy,
                        ((iz as f64) + 0.5) * dz,
                    ));
                }
            }
        }
    }

    // Fisher-Yates shuffle of lattice sites so multi-component mixtures are uniformly dispersed
    // while keeping atom indices in exact component order.
    if components.len() > 1 || sites.len() > total_mols {
        for i in (1..sites.len()).rev() {
            let j = (rng.next_u64() as usize) % (i + 1);
            sites.swap(i, j);
        }
    }

    let total_atoms: usize = components
        .iter()
        .map(|(m, c)| lib.molecules[m].atoms.len() * (*c))
        .sum();
    let mut positions = Vec::with_capacity(total_atoms);
    let mut velocities = Vec::with_capacity(total_atoms);
    let mut site_idx = 0usize;

    for ((mol_name, count), tmpl) in components.iter().zip(shapes) {
        let mol = &lib.molecules[mol_name];
        let mol_masses: Vec<f64> = mol
            .atoms
            .iter()
            .map(|a| a.mass.unwrap_or(lib.atom_types[&a.atom_type].mass))
            .collect();
        let m_tot: f64 = mol_masses.iter().sum();
        let com_local = if m_tot > 0.0 {
            tmpl.iter()
                .zip(&mol_masses)
                .fold(Vec3::new(0.0, 0.0, 0.0), |acc, (&r, &m)| acc + r * m)
                / m_tot
        } else {
            Vec3::new(0.0, 0.0, 0.0)
        };
        let is_rigid = !mol.settles.is_empty();

        for _ in 0..*count {
            let origin = sites[site_idx];
            site_idx += 1;
            let rot = random_rotation(&mut rng);
            let v_com = if temperature > 0.0 && m_tot > 0.0 {
                let s = (kb * temperature / m_tot).sqrt();
                Vec3::new(
                    rng.next_normal() * s,
                    rng.next_normal() * s,
                    rng.next_normal() * s,
                )
            } else {
                Vec3::new(0.0, 0.0, 0.0)
            };
            for (k, &rk) in tmpl.iter().enumerate() {
                let r_rot = mat_vec(rot, rk - com_local);
                positions.push((origin + r_rot).wrap_box(box_len));
                let mk = mol_masses[k];
                if mk <= 0.0 {
                    velocities.push(Vec3::new(0.0, 0.0, 0.0));
                } else if is_rigid {
                    // Pure translational velocity satisfies SETTLE velocity constraints identically.
                    velocities.push(v_com);
                } else if temperature > 0.0 {
                    let s = (kb * temperature / mk).sqrt();
                    velocities.push(Vec3::new(
                        rng.next_normal() * s,
                        rng.next_normal() * s,
                        rng.next_normal() * s,
                    ));
                } else {
                    velocities.push(Vec3::new(0.0, 0.0, 0.0));
                }
            }
        }
    }

    // Remove COM drift and rescale to exact target kinetic temperature.
    let mut sum_p = Vec3::new(0.0, 0.0, 0.0);
    let mut sum_m = 0.0_f64;
    let mut idx = 0usize;
    let mut flat_masses = Vec::with_capacity(total_atoms);
    let mut n_settles = 0usize;
    for (mol_name, count) in components {
        let mol = &lib.molecules[mol_name];
        n_settles += mol.settles.len() * (*count);
        for _ in 0..*count {
            for a in &mol.atoms {
                let m = a.mass.unwrap_or(lib.atom_types[&a.atom_type].mass);
                flat_masses.push(m);
                sum_p += velocities[idx] * m;
                sum_m += m;
                idx += 1;
            }
        }
    }
    if sum_m > 0.0 {
        let v_cm = sum_p / sum_m;
        for (i, &m) in flat_masses.iter().enumerate() {
            if m > 0.0 {
                velocities[i] -= v_cm;
            }
        }
    }
    let n_mass = flat_masses.iter().filter(|&&m| m > 0.0).count();
    let n_dof = (3 * n_mass).saturating_sub(3 + 3 * n_settles).max(1);
    let ke: f64 = velocities
        .iter()
        .zip(&flat_masses)
        .map(|(v, &m)| 0.5 * m * v.norm_sq())
        .sum();
    if temperature > 0.0 && ke > 0.0 {
        let cur_t = 2.0 * ke / (kb * (n_dof as f64));
        let scale = (temperature / cur_t).sqrt();
        for v in &mut velocities {
            *v = *v * scale;
        }
    }
    Ok((positions, velocities))
}

fn init_velocities_for_system(
    positions: &[Vec3],
    masses: &[f64],
    settles: &[SettleTriplet],
    settle_params: &[SettleParams],
    vsites: &[VirtualSite],
    box_len: Vec3,
    temperature: f64,
    kb: f64,
    seed: u64,
) -> Vec<Vec3> {
    let mut rng = Rng::new(seed);
    let n = positions.len();
    let mut vel = vec![Vec3::new(0.0, 0.0, 0.0); n];
    if temperature <= 0.0 {
        return vel;
    }
    for i in 0..n {
        if masses[i] > 0.0 {
            let s = (kb * temperature / masses[i]).sqrt();
            vel[i] = Vec3::new(
                rng.next_normal() * s,
                rng.next_normal() * s,
                rng.next_normal() * s,
            );
        }
    }
    // Enforce zero relative velocity along rigid SETTLE bonds.
    for t in settles {
        let sp = &settle_params[t.param_idx];
        let v_cm = (vel[t.o] * sp.m_o + vel[t.h1] * sp.m_h + vel[t.h2] * sp.m_h) / sp.m_tot;
        vel[t.o] = v_cm;
        vel[t.h1] = v_cm;
        vel[t.h2] = v_cm;
        let _ = box_len;
    }
    for v in vsites {
        vel[v.m] = Vec3::new(0.0, 0.0, 0.0);
    }
    vel
}

fn random_rotation(rng: &mut Rng) -> [[f64; 3]; 3] {
    // Uniform random SO(3) rotation from normalized Gaussian quaternion.
    let q0 = rng.next_normal();
    let q1 = rng.next_normal();
    let q2 = rng.next_normal();
    let q3 = rng.next_normal();
    let inv = 1.0 / (q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3).sqrt().max(1e-18);
    let (w, x, y, z) = (q0 * inv, q1 * inv, q2 * inv, q3 * inv);
    [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
        ],
        [
            2.0 * (x * y + w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - w * x),
        ],
        [
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            1.0 - 2.0 * (x * x + y * y),
        ],
    ]
}

fn mat_vec(m: [[f64; 3]; 3], v: Vec3) -> Vec3 {
    Vec3::new(
        m[0][0] * v.x + m[0][1] * v.y + m[0][2] * v.z,
        m[1][0] * v.x + m[1][1] * v.y + m[1][2] * v.z,
        m[2][0] * v.x + m[2][1] * v.y + m[2][2] * v.z,
    )
}

fn sorted_keys<V>(map: &HashMap<String, V>) -> Vec<String> {
    let mut keys: Vec<String> = map.keys().cloned().collect();
    keys.sort();
    keys
}

/// Converts live system coordinates and metadata into a [`Structure`] for standard format export.
pub fn snapshot_structure(
    title: &str,
    box_len: Vec3,
    positions: &[Vec3],
    velocities: &[Vec3],
    charges: &[f64],
    meta: &[AtomMeta],
    include_charges: bool,
) -> Structure {
    let mut atoms = Vec::with_capacity(positions.len());
    for i in 0..positions.len() {
        let m = &meta[i];
        atoms.push(AtomRecord {
            resnr: m.resnr,
            resname: m.resname.clone(),
            name: m.name.clone(),
            element: m.element.clone(),
            pos: positions[i],
            vel: Some(velocities[i]),
            charge: if include_charges {
                Some(charges[i])
            } else {
                None
            },
        });
    }
    Structure {
        title: title.to_string(),
        box_len: Some(box_len),
        atoms,
    }
}
