//! `rattle verify`: examines if an engine obeys the laws of mechanics for the system of the user.
//!
//! No other engine or program is necessary. Each law gives a number that must be zero, apart from the rounding and the grid of PME. An
//! engine that omits a force, uses an incorrect mass, or has an error for one type of molecule does not obey one of these laws.

use crate::builder::BuiltSimulation;
use crate::engines::{Engine, copy_of, force_at_cutoff, force_size};
use md::constraints::{Constraint, constrain_positions};
use md::topology::{Dihedral, Pair14, Torsion};
use md::{
    Angle, Bond, LjSpline, PmeParams, SettleParams, SettleTriplet, SimParams, System, Topology,
    Vec3, VirtualSite,
};

/// One law, its value and the largest permitted value.
pub struct Law {
    pub name: &'static str,
    pub text: &'static str,
    pub value: f64,
    pub limit: f64,
}

impl Law {
    pub fn good(&self) -> bool {
        self.value <= self.limit
    }
}

/// The energy, the virial and the forces of atoms at rest.
struct State {
    energy: f64,
    virial: f64,
    forces: Vec<Vec3>,
}

/// The result of `Laws::step`.
struct Step {
    f0: Vec<Vec3>,
    r1: Vec<Vec3>,
    v1: Vec<Vec3>,
    f1: Vec<Vec3>,
}

type Make<'a> = dyn Fn(&System) -> Result<Box<dyn Engine>, String> + 'a;

/// A random number from -0.5 to 0.5 (`SplitMix64`).
fn random(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64 - 0.5
}

fn sum(v: impl Iterator<Item = Vec3>) -> Vec3 {
    v.fold(Vec3::new(0.0, 0.0, 0.0), |a, b| a + b)
}

fn rms(v: &[Vec3]) -> f64 {
    (v.iter().map(|a| a.norm_sq()).sum::<f64>() / v.len().max(1) as f64).sqrt()
}

fn minus(a: &[Vec3], b: &[Vec3]) -> Vec<Vec3> {
    a.iter().zip(b).map(|(p, q)| *p - *q).collect()
}

/// The system and the parts of it that move together.
struct Laws<'a> {
    system: &'a System,
    /// The engine with velocity Verlet.
    make: &'a Make<'a>,
    /// The engine with the integrator of the user.
    usual: &'a Make<'a>,
    /// The atoms of each molecule.
    molecules: Vec<std::ops::Range<usize>>,
    /// The rigid molecules, and each atom of the other molecules.
    bodies: Vec<std::ops::Range<usize>>,
    /// Names of the molecules, to find those that are the same.
    kinds: Vec<String>,
}

impl Laws<'_> {
    fn at_rest(&self, r: Vec<Vec3>, params: SimParams, axes: bool) -> Result<State, String> {
        let zero = vec![Vec3::new(0.0, 0.0, 0.0); r.len()];
        self.state_of(&copy_of(self.system, r, zero, params, axes))
    }

    /// The same with other values of PME.
    fn at_rest_with(
        &self,
        r: Vec<Vec3>,
        params: SimParams,
        pme: Option<PmeParams>,
    ) -> Result<State, String> {
        let zero = vec![Vec3::new(0.0, 0.0, 0.0); r.len()];
        let (topology, charges) = (self.system.topology().cloned(), self.system.charges());
        self.state_of(&assemble(
            (r, zero),
            params,
            topology,
            charges.to_vec(),
            pme,
        ))
    }

    fn state_of(&self, system: &System) -> Result<State, String> {
        let mut engine = (self.make)(system)?;
        let m = engine.metrics()?;
        Ok(State {
            energy: m.potential_energy,
            virial: m.virial,
            forces: engine.forces(),
        })
    }

    /// Puts the virtual sites on their places. They follow the other atoms of the molecule.
    fn place_sites(&self, r: &mut [Vec3], box_len: Vec3) {
        if let Some(t) = self.system.topology() {
            for v in &t.vsites {
                r[v.m] = v.place(r[v.o], [r[v.o], r[v.h1], r[v.h2]], box_len);
            }
        }
    }

    /// The center of mass of a body, next to its first atom.
    fn center(&self, body: &std::ops::Range<usize>, r: &[Vec3], l: Vec3) -> (Vec3, f64) {
        let first = r[body.start];
        let mass: f64 = body.clone().map(|i| self.system.mass_of(i)).sum();
        let shift = sum(body
            .clone()
            .map(|i| (r[i] - first).min_image(l) * self.system.mass_of(i)));
        (first + shift * (1.0 / mass), mass)
    }

    /// One step: the forces before it, and the positions, velocities and forces after it.
    fn step(&self, r: &[Vec3], v: &[Vec3], dt: f64) -> Result<Step, String> {
        let mut params = *self.system.params();
        params.dt = dt;
        let system = copy_of(self.system, r.to_vec(), v.to_vec(), params, false);
        let mut engine = (self.make)(&system)?;
        engine.metrics()?;
        let f0 = engine.forces();
        engine.advance(1, true)?;
        Ok(Step {
            f0,
            r1: engine.positions(),
            v1: engine.velocities(),
            f1: engine.forces(),
        })
    }

    /// Positions after `steps` steps, without the periodic images.
    fn path(&self, r: &[Vec3], v: &[Vec3], steps: usize) -> Result<(Vec<Vec3>, Vec<Vec3>), String> {
        let p = *self.system.params();
        let system = copy_of(self.system, r.to_vec(), v.to_vec(), p, false);
        let mut engine = (self.usual)(&system)?;
        engine.metrics()?;
        engine.advance(steps, true)?;
        Ok((engine.positions(), engine.velocities()))
    }
}

/// The system with two times more points of the PME grid along each side.
fn refined(system: &System) -> System {
    let (r, v) = (system.positions().to_vec(), system.velocities().to_vec());
    let mut new = copy_of(system, r, v, *system.params(), false);
    if let Some(p) = system.pme_params() {
        let pme = PmeParams::new(p.alpha, p.grid_n.map(|k| 2 * k), p.coulomb_const);
        let charges = system.charges().to_vec();
        match system.topology() {
            Some(t) => new.install_topology_and_pme(t.clone(), charges, pme),
            None => new.install_charges_and_pme(charges, pme),
        }
    }
    new
}

/// The system with an `alpha` of PME that makes the energy of two charges at the cutoff very small. Then the energy has no jump there.
fn without_jumps(system: &System) -> System {
    let (r, v) = (system.positions().to_vec(), system.velocities().to_vec());
    let mut new = copy_of(system, r, v, *system.params(), false);
    if let Some(p) = system.pme_params() {
        let params = system.params();
        let small = PmeParams::auto(params.box_len, params.cutoff, 1.0e-7, p.coulomb_const);
        let grid = [0, 1, 2].map(|k| small.grid_n[k].max(p.grid_n[k]));
        let pme = PmeParams::new(small.alpha, grid, p.coulomb_const);
        let charges = system.charges().to_vec();
        match system.topology() {
            Some(t) => new.install_topology_and_pme(t.clone(), charges, pme),
            None => new.install_charges_and_pme(charges, pme),
        }
    }
    new
}

/// A system from all its parts.
fn assemble(
    (r, v): (Vec<Vec3>, Vec<Vec3>),
    params: SimParams,
    topology: Option<Topology>,
    charges: Vec<f64>,
    pme: Option<PmeParams>,
) -> System {
    let mut new = System::from_state_without_forces(r, v, params);
    match (topology, pme) {
        (Some(t), Some(pme)) => new.install_topology_and_pme(t, charges, pme),
        (Some(t), None) => new.install_topology(t),
        (None, Some(pme)) => new.install_charges_and_pme(charges, pme),
        (None, None) => {}
    }
    new
}

/// The mirror image of a system, with the positions `r` and no velocities.
fn mirror_image(system: &System, r: Vec<Vec3>) -> System {
    let topology = system.topology().map(|t| {
        let mut new = t.clone();
        for d in &mut new.dihedrals {
            d.torsion = match d.torsion {
                Torsion::Periodic { k, phi0, n } => Torsion::Periodic { k, phi0: -phi0, n },
                Torsion::Harmonic { k, phi0 } => Torsion::Harmonic { k, phi0: -phi0 },
                // This energy is the same for an angle and its opposite.
                Torsion::Powers { c } => Torsion::Powers { c },
            };
        }
        // A site that is not in the plane of its atoms goes to the other side.
        for v in &mut new.vsites {
            v.c = -v.c;
        }
        new
    });
    let zero = vec![Vec3::new(0.0, 0.0, 0.0); r.len()];
    let (charges, pme) = (system.charges().to_vec(), system.pme_params().copied());
    assemble((r, zero), *system.params(), topology, charges, pme)
}

/// Two copies of the system along `X`, in a box with two times the length. The two copies of each molecule come one after the other, and
/// the result also has the two new numbers of each atom.
fn twice(system: &System, molecules: &[std::ops::Range<usize>]) -> (System, Vec<[usize; 2]>) {
    let (n, mut params) = (system.len(), *system.params());
    let small = params.box_len;
    let shift = Vec3::new(small.x, 0.0, 0.0);
    params.box_len.x *= 2.0;
    let mut place = vec![[0usize; 2]; n];
    let mut old: Vec<usize> = Vec::with_capacity(2 * n);
    let mut r = Vec::with_capacity(2 * n);
    for m in molecules {
        for copy in 0..2 {
            for i in m.clone() {
                place[i][copy] = r.len();
                old.push(i);
                // A molecule can be at the two sides of the box. In the long box, its atoms must be together.
                let first = system.positions()[m.start];
                let whole = first + (system.positions()[i] - first).min_image(small);
                r.push(whole + shift * copy as f64);
            }
        }
    }
    let topology = system.topology().map(|t| {
        // For each molecule, the parts of the first copy come before those of the second copy.
        let mut bonds: Vec<Bond> = Vec::new();
        let mut angles: Vec<Angle> = Vec::new();
        let mut settles: Vec<SettleTriplet> = Vec::new();
        let mut vsites: Vec<VirtualSite> = Vec::new();
        for c in 0..2 {
            let at = |i: usize| place[i][c];
            bonds.extend(t.bonds.iter().map(|b| Bond {
                i: at(b.i),
                j: at(b.j),
                ..*b
            }));
            angles.extend(t.angles.iter().map(|a| Angle {
                i: at(a.i),
                j: at(a.j),
                k: at(a.k),
                ..*a
            }));
            settles.extend(t.settles.iter().map(|s| SettleTriplet {
                o: at(s.o),
                h1: at(s.h1),
                h2: at(s.h2),
                ..*s
            }));
            vsites.extend(t.vsites.iter().map(|v| VirtualSite {
                m: at(v.m),
                o: at(v.o),
                h1: at(v.h1),
                h2: at(v.h2),
                ..*v
            }));
        }
        bonds.sort_by_key(|b| b.i.min(b.j));
        angles.sort_by_key(|a| a.i.min(a.j).min(a.k));
        settles.sort_by_key(|s| s.o);
        vsites.sort_by_key(|v| v.m);
        let pairs = t.exclusions.iter();
        let exclusions = pairs
            .flat_map(|&(i, j)| [0, 1].map(|c| (place[i][c], place[j][c])))
            .collect();
        let mut new = Topology::new(
            t.atom_types.clone(),
            old.iter().map(|&i| t.atom_type_of[i]).collect(),
            bonds,
            angles,
            t.settle_params.clone(),
            settles,
            exclusions,
            params.cutoff,
            t.kb,
            t.pressure_scale,
            t.model_name,
        );
        new.set_masses(old.iter().map(|&i| t.masses[i]).collect());
        let twice = |c: &Constraint| {
            [0, 1].map(|k| Constraint {
                i: place[c.i][k],
                j: place[c.j][k],
                ..*c
            })
        };
        let constant: Vec<Constraint> = t.constraints.list.iter().flat_map(twice).collect();
        new.set_constraints(&constant);
        // The values of some pairs do not come from the two atom types.
        let (mut dihedrals, mut pairs14) = (Vec::new(), Vec::new());
        for c in 0..2 {
            let at = |i: usize| place[i][c];
            dihedrals.extend(t.dihedrals.iter().map(|d| Dihedral {
                i: at(d.i),
                j: at(d.j),
                k: at(d.k),
                l: at(d.l),
                ..*d
            }));
            pairs14.extend(t.pairs14.iter().map(|p| Pair14 {
                i: at(p.i),
                j: at(p.j),
                ..*p
            }));
        }
        new.set_torsions(dihedrals, pairs14);
        new.copy_lj(t);
        if !vsites.is_empty() {
            new.set_vsites(vsites);
        }
        new
    });
    let pme = system.pme_params().map(|p| {
        let [x, y, z] = p.grid_n;
        PmeParams::new(p.alpha, [2 * x, y, z], p.coulomb_const)
    });
    let charges = match system.pme_params() {
        Some(_) => old.iter().map(|&i| system.charges()[i]).collect(),
        None => Vec::new(),
    };
    let zero = vec![Vec3::new(0.0, 0.0, 0.0); r.len()];
    (assemble((r, zero), params, topology, charges, pme), place)
}

/// The system with four times the masses. With two times the time step and half the velocities, its path is the same.
fn heavy(system: &System, v: &[Vec3]) -> System {
    let mut params = *system.params();
    params.mass *= 4.0;
    params.dt *= 2.0;
    let topology = system.topology().map(|t| {
        let mut new = t.clone();
        for p in &mut new.settle_params {
            *p = SettleParams::new(p.d_oh, p.d_hh, 4.0 * p.m_o, 4.0 * p.m_h);
        }
        new.set_masses(t.masses.iter().map(|m| 4.0 * m).collect());
        new
    });
    let slow = v.iter().map(|a| *a * 0.5).collect();
    let (r, q) = (system.positions().to_vec(), system.charges().to_vec());
    assemble((r, slow), params, topology, q, system.pme_params().copied())
}

/// The same system in different units: all lengths, energies and charges are two times larger, and the masses are two times smaller. Then
/// the forces are the same, and the positions and velocities are two times larger at all times.
fn other_units(system: &System, v: &[Vec3]) -> System {
    let mut params = *system.params();
    params.box_len = params.box_len * 2.0;
    params.cutoff *= 2.0;
    params.cutoff_sq = params.cutoff * params.cutoff;
    params.sigma *= 2.0;
    params.sigma_sq = params.sigma * params.sigma;
    params.epsilon *= 2.0;
    params.energy_shift *= 2.0;
    params.mass *= 0.5;
    if params.spline.is_some() {
        params.spline = Some(LjSpline::new(params.sigma, params.epsilon));
    }
    let topology = system.topology().map(|t| {
        let mut new = t.clone();
        new.scale_lj(2.0, 2.0);
        for d in &mut new.dihedrals {
            d.torsion = match d.torsion {
                Torsion::Periodic { k, phi0, n } => Torsion::Periodic {
                    k: 2.0 * k,
                    phi0,
                    n,
                },
                Torsion::Powers { c } => Torsion::Powers {
                    c: c.map(|x| 2.0 * x),
                },
                Torsion::Harmonic { k, phi0 } => Torsion::Harmonic { k: 2.0 * k, phi0 },
            };
        }
        for p in &mut new.pairs14 {
            p.sigma *= 2.0;
            p.epsilon *= 2.0;
        }
        for a in &mut new.atom_types {
            a.mass *= 0.5;
        }
        for b in &mut new.bonds {
            b.r0 *= 2.0;
            b.kb *= 0.5;
        }
        // This value has the unit of 1 / length.
        for v in &mut new.vsites {
            v.c *= 0.5;
        }
        for a in &mut new.angles {
            a.ktheta *= 2.0;
        }
        for p in &mut new.settle_params {
            *p = SettleParams::new(2.0 * p.d_oh, 2.0 * p.d_hh, 0.5 * p.m_o, 0.5 * p.m_h);
        }
        new.set_masses(t.masses.iter().map(|m| 0.5 * m).collect());
        let double = |c: &Constraint| Constraint { d: 2.0 * c.d, ..*c };
        let constant: Vec<Constraint> = t.constraints.list.iter().map(double).collect();
        new.set_constraints(&constant);
        new
    });
    let pme = system
        .pme_params()
        .map(|e| PmeParams::new(0.5 * e.alpha, e.grid_n, e.coulomb_const));
    let double = |a: &[Vec3]| a.iter().map(|x| *x * 2.0).collect::<Vec<Vec3>>();
    let q = system.charges().iter().map(|q| 2.0 * q).collect();
    assemble(
        (double(system.positions()), double(v)),
        params,
        topology,
        q,
        pme,
    )
}

/// Examines all laws for one engine. `make` gives the engine for a system, with velocity Verlet and without a thermostat.
pub fn examine(
    built: &BuiltSimulation,
    make: &Make,
    usual_make: &Make,
    exact: bool,
) -> Result<Vec<Law>, String> {
    // The grid of PME changes the forces by up to 1 %, if the atoms move with respect to the grid. This would hide a small error. Thus
    // the laws use a grid with two times more points along each side, and `place on the grid` shows the error of the usual grid.
    let usual = &built.system;
    let fine = refined(usual);
    let system = &fine;
    let (n, p) = (system.len(), *system.params());
    let (r, v, l) = (
        system.positions().to_vec(),
        system.velocities().to_vec(),
        p.box_len,
    );
    let mut molecules: Vec<std::ops::Range<usize>> = Vec::new();
    for i in 0..n {
        match molecules.last_mut() {
            Some(m) if i > 0 && built.meta[i].resnr == built.meta[i - 1].resnr => m.end = i + 1,
            _ => molecules.push(i..i + 1),
        }
    }
    let rigid: std::collections::HashSet<usize> = system
        .topology()
        .map(|t| {
            let constant = (0..t.constraints.groups()).flat_map(|g| t.constraints.atoms_of(g));
            let water = t.settles.iter().map(|s| s.o);
            water.chain(constant.copied()).collect()
        })
        .unwrap_or_default();
    let bodies = molecules
        .iter()
        .flat_map(|m| {
            if m.clone().any(|i| rigid.contains(&i)) {
                vec![m.clone()]
            } else {
                m.clone().map(|i| i..i + 1).collect()
            }
        })
        .collect();
    let kinds = molecules
        .iter()
        .map(|m| format!("{} {}", built.meta[m.start].resname, m.len()))
        .collect();
    let laws = Laws {
        system,
        make,
        usual: usual_make,
        molecules,
        bodies,
        kinds,
    };
    let mut seed = 17u64;
    let mut out = Vec::new();
    // `f64` has only the errors of the PME grid and of the finite differences.
    let limit = |f64_limit: f64, f32_limit: f64| if exact { f64_limit } else { f32_limit };
    let pme = system.pme_params().is_some();
    let grid = |without: f64, with: f64| if pme { with } else { without };
    let mut add = |name, text, value: f64, limit| {
        out.push(Law {
            name,
            text,
            value: if value.is_nan() { f64::INFINITY } else { value },
            limit,
        });
    };

    let base = laws.at_rest(r.clone(), p, false)?;
    let parts = base.energy.abs() + base.virial.abs() + system.kinetic_energy();
    let size = force_size(system, &base.forces, parts);
    // In `f32`, a pair at the cutoff can be on the other side of it after a movement of all atoms. This gives the force of some pairs.
    let edge = if exact {
        0.0
    } else {
        let pairs = (n as f64 / p.volume()) * 4.0 * std::f64::consts::PI * p.cutoff * p.cutoff;
        let side = l.x.max(l.y).max(l.z);
        let share = 4.0 / (n as f64).sqrt() + 2.0 * (pairs * 3.0e-7 * side).sqrt();
        force_at_cutoff(system) * share / size
    };
    let error = |a: &State, turned: Option<&dyn Fn(Vec3) -> Vec3>| {
        let f: Vec<Vec3> = match turned {
            Some(turn) => a.forces.iter().map(|x| turn(*x)).collect(),
            None => a.forces.clone(),
        };
        let energy = (a.energy - base.energy).abs() / parts;
        let virial = (a.virial - base.virial).abs() / parts;
        energy.max(virial).max(rms(&minus(&f, &base.forces)) / size)
    };

    // Newton's third law: the forces between the atoms cancel.
    let total = sum(base.forces.iter().copied()).norm_sq().sqrt();
    add(
        "action and reaction",
        "the sum of all forces is zero (Newton 3)",
        total / (size * (n as f64).sqrt()),
        limit(grid(1e-12, 3e-3), grid(1e-6, 3e-3)) + edge,
    );

    // The work along a small movement is the change of the energy. Each atom moves approximately along its force.
    let step = 1.0e-4 * p.cutoff;
    let mut way: Vec<Vec3> = base
        .forces
        .iter()
        .enumerate()
        .map(|(i, f)| {
            let noise = Vec3::new(random(&mut seed), random(&mut seed), random(&mut seed));
            let free = if system.mass_of(i) > 0.0 { 1.0 } else { 0.0 };
            (*f * (1.0 / size) + noise) * free
        })
        .collect();
    let scale = step / rms(&way);
    way.iter_mut().for_each(|d| *d = *d * scale);
    let moved = |sign: f64| {
        let mut new: Vec<Vec3> = r.iter().zip(&way).map(|(a, d)| *a + *d * sign).collect();
        laws.place_sites(&mut new, l);
        laws.at_rest(new, p, false)
    };
    let (ahead, back) = (moved(1.0)?, moved(-1.0)?);
    let work: f64 = base.forces.iter().zip(&way).map(|(f, d)| f.dot(*d)).sum();
    add(
        "work",
        "the force is the derivative of the energy (F = -dU/dx)",
        (0.5 * (ahead.energy - back.energy) + work).abs() / (size * step * n as f64),
        limit(grid(1e-4, 3e-3), 3e-3),
    );

    // The work of the pressure: all bodies move with the walls of the box.
    let strain = 5.0e-4;
    let scaled = |sign: f64, pme: Option<PmeParams>| {
        let g = (sign * strain / 3.0_f64).exp();
        let mut params = p;
        params.box_len = l * g;
        let mut new = r.clone();
        // Rigid water moves with its center. In the other molecules, each atom moves, and then the constraints correct the bonds.
        let constant = system.topology().map(|t| &t.constraints);
        let single = constant.is_some_and(|c| !c.is_empty());
        let oxygen: std::collections::HashSet<usize> = system
            .topology()
            .map(|t| t.settles.iter().map(|s| s.o).collect())
            .unwrap_or_default();
        for body in &laws.bodies {
            let (c, mass) = laws.center(body, &r, l);
            if mass == 0.0 {
                continue;
            }
            let water = body.clone().any(|i| oxygen.contains(&i));
            for i in body.clone() {
                let from_center = (r[i] - c).min_image(l);
                new[i] = c * g + from_center * if single && !water { g } else { 1.0 };
            }
        }
        if let Some(c) = constant {
            let (old, groups) = (new.clone(), c.groups());
            let at = |k: usize| k;
            constrain_positions(
                c,
                params.box_len,
                1.0,
                groups,
                at,
                at,
                &mut new,
                |a| old[a],
                |q, a| q[a],
                |q, a, place, _| q[a] = place,
            );
        }
        laws.place_sites(&mut new, params.box_len);
        laws.at_rest_with(new, params, pme)
    };
    let slope_with = |pme: Option<PmeParams>| -> Result<f64, String> {
        Ok((scaled(1.0, pme)?.energy - scaled(-1.0, pme)?.energy) / (2.0 * strain))
    };
    let slope = slope_with(system.pme_params().copied())?;
    add(
        "pressure",
        "the virial is the work of a change of the volume (W = -3 dU/d ln V)",
        (slope + base.virial / 3.0).abs() / (parts + size * p.cutoff * n as f64),
        limit(3e-4, 3e-4),
    );

    // The forces of the constraints alone. The same change of the volume without them gives a different work, and the difference is their
    // virial. With a large `rtol`, the energy of two charges changes suddenly at the cutoff. In the difference of the two works, one pair of
    // charges is then a large error. Thus this law uses an accurate value for both.
    if let Some(t) = system.topology().filter(|t| t.has_constraints()) {
        let mut loose = t.clone();
        loose.settles.clear();
        loose.set_constraints(&[]);
        loose.set_vsites(t.vsites.clone());
        let zero = vec![Vec3::new(0.0, 0.0, 0.0); n];
        let pme = without_jumps(system).pme_params().copied();
        let charges = system.charges().to_vec();
        let free = assemble((r.clone(), zero), p, Some(loose), charges, pme);
        // A GPU engine does not accept the atoms of water without constraints.
        if let Ok(mut engine) = make(&free) {
            let with = laws.at_rest_with(r.clone(), p, pme)?;
            let forces = with.virial - engine.metrics()?.virial;
            let scaled = |sign: f64| {
                let g = (sign * strain / 3.0_f64).exp();
                let mut params = p;
                params.box_len = l * g;
                let mut new: Vec<Vec3> = r.iter().map(|a| *a * g).collect();
                laws.place_sites(&mut new, params.box_len);
                laws.at_rest_with(new, params, pme)
            };
            let without = (scaled(1.0)?.energy - scaled(-1.0)?.energy) / (2.0 * strain);
            let slope = if pme.is_some() {
                slope_with(pme)?
            } else {
                slope
            };
            add(
                "constraint forces",
                "the virial of the constraint forces is the difference of the work with and without them",
                (slope - without + forces / 3.0).abs() / (forces.abs() + 1e-2 * parts),
                limit(5e-4, 1.5e-2),
            );
        }
    }

    // Space is the same at all places, in all periodic images and along all axes.
    let c = Vec3::new(0.61 * l.x, -1.37 * l.y, 0.283 * l.z);
    let mut other = r.clone();
    for (k, m) in laws.molecules.iter().enumerate() {
        let image = Vec3::new(
            l.x * ((k % 3) as f64 - 1.0),
            l.y * ((k % 5) as f64 - 2.0),
            l.z * ((k % 2) as f64),
        );
        for i in m.clone() {
            other[i] = r[i] + c + image;
        }
    }
    add(
        "place",
        "a movement of all atoms, and other periodic images, change nothing",
        error(&laws.at_rest(other, p, false)?, None),
        limit(grid(1e-11, 2e-3), grid(1e-4, 2e-3)) + edge,
    );
    let turn = |a: Vec3| Vec3::new(a.y, a.z, a.x);
    let mut params = p;
    params.box_len = turn(l);
    let new = laws.at_rest(r.iter().map(|a| turn(*a)).collect(), params, true)?;
    let inverse = |a: Vec3| Vec3::new(a.z, a.x, a.y);
    add(
        "direction",
        "the axes of the box are equivalent",
        error(&new, Some(&inverse)),
        limit(1e-11, 1e-5) + edge,
    );

    // A mirror: the component of each force along `X` changes its sign. A dihedral angle also changes its sign, thus the force field of
    // the mirror image has the opposite phase.
    let mirror = |a: Vec3| Vec3::new(-a.x, a.y, a.z);
    let mut engine = make(&mirror_image(
        system,
        r.iter().map(|a| mirror(*a)).collect(),
    ))?;
    let m = engine.metrics()?;
    let new = State {
        energy: m.potential_energy,
        virial: m.virial,
        forces: engine.forces(),
    };
    add(
        "mirror",
        "a mirror image of the atoms has the mirror image of the forces",
        error(&new, Some(&mirror)),
        limit(grid(1e-11, 1e-10), 3e-5) + edge,
    );

    // The same system two times in a box with two times the length.
    let (double, place) = twice(system, &laws.molecules);
    let mut engine = make(&double)?;
    let m = engine.metrics()?;
    let f = engine.forces();
    for copy in 0..2 {
        let half = State {
            energy: 0.5 * m.potential_energy,
            virial: 0.5 * m.virial,
            forces: place.iter().map(|k| f[k[copy]]).collect(),
        };
        add(
            ["first copy", "second copy"][copy],
            "two equal systems have two times the energy and the same forces",
            error(&half, None),
            limit(1e-10, 1e-4) + edge,
        );
    }

    if let Some(e) = system.pme_params().copied() {
        // The laws of Coulomb: the energy is proportional to the square of the charges, and their sign has no effect.
        let charged = |factor: f64| {
            let zero = vec![Vec3::new(0.0, 0.0, 0.0); n];
            let q = system.charges().iter().map(|q| factor * q).collect();
            let t = system.topology().cloned();
            let mut engine = make(&assemble((r.clone(), zero), p, t, q, Some(e)))?;
            let m = engine.metrics()?;
            Ok::<State, String>(State {
                energy: m.potential_energy,
                virial: m.virial,
                forces: engine.forces(),
            })
        };
        add(
            "sign of the charges",
            "with opposite charges of all atoms, all forces are the same",
            error(&charged(-1.0)?, None),
            limit(1e-11, 1e-5),
        );
        let (none, large) = (charged(0.0)?, charged(2.0)?);
        let (one, four) = (base.energy - none.energy, large.energy - none.energy);
        let force =
            |i: usize| (large.forces[i] - none.forces[i]) - (base.forces[i] - none.forces[i]) * 4.0;
        let difference: Vec<Vec3> = (0..n).map(force).collect();
        add(
            "size of the charges",
            "the electrostatic energy is proportional to the square of the charges",
            ((four - 4.0 * one).abs() / (4.0 * one.abs() + parts))
                .max(rms(&difference) / (4.0 * size)),
            limit(1e-10, 2e-5),
        );
        // The theorem of Euler: the electrostatic energy is a function of degree -1 of all lengths. Thus its virial is equal to it. The
        // forces of the constraints in a rigid molecule add to the virial. The distance of a virtual site from the plane of its atoms is not a
        // function of degree 1.
        let different = |t: &Topology| t.has_constraints() || t.vsites.iter().any(|v| v.c != 0.0);
        if !system.topology().is_some_and(different) {
            let virial = base.virial - none.virial;
            add(
                "degree of the charges",
                "the electrostatic virial is equal to the electrostatic energy (Euler, degree -1)",
                (virial - one).abs() / (one.abs() + virial.abs() + 1e-3 * parts),
                limit(3e-3, 3e-3),
            );
        }
    }

    // Molecules of one kind are identical: each one gets the place of the next one.
    let mut from: Vec<usize> = (0..n).collect();
    let mut k = 0;
    while k < laws.molecules.len() {
        let end = (k..laws.molecules.len())
            .find(|&j| laws.kinds[j] != laws.kinds[k])
            .unwrap_or(laws.molecules.len());
        for j in k..end {
            let next = if j + 1 < end { j + 1 } else { k };
            for (a, b) in laws.molecules[j].clone().zip(laws.molecules[next].clone()) {
                from[a] = b;
            }
        }
        k = end;
    }
    let new = laws.at_rest(from.iter().map(|&i| r[i]).collect(), p, false)?;
    let mut f = new.forces.clone();
    from.iter().zip(&new.forces).for_each(|(&i, a)| f[i] = *a);
    add(
        "identity",
        "molecules of one kind can change their places",
        error(&State { forces: f, ..new }, None),
        limit(1e-11, 1e-5) + edge,
    );

    // The balances of mass and momentum for each body, in one step. If they are correct for each body, and the forces cancel, they are
    // also correct for each part of the space.
    let step = laws.step(&r, &v, p.dt)?;
    let (mut mass, mut momentum, mut all) = (0.0, 0.0, 0.0);
    for body in &laws.bodies {
        let (c0, m) = laws.center(body, &r, l);
        if m == 0.0 {
            continue;
        }
        let (c1, _) = laws.center(body, &step.r1, l);
        let amount = |v: &[Vec3]| sum(body.clone().map(|i| v[i] * system.mass_of(i)));
        let force = |f: &[Vec3]| sum(body.clone().map(|i| f[i]));
        let (p0, p1) = (amount(&v), amount(&step.v1));
        let (f0, f1) = (force(&step.f0), force(&step.f1));
        let way = (p0 + f0 * (0.5 * p.dt)) * (p.dt / m);
        mass += ((c1 - c0).min_image(l) - way).norm_sq();
        momentum += (p1 - p0 - (f0 + f1) * (0.5 * p.dt)).norm_sq();
        all += (p1 - p0).norm_sq() + (size * p.dt).powi(2);
    }
    let usual_way = rms(&v) * p.dt * (laws.bodies.len() as f64).sqrt();
    add(
        "mass",
        "each body moves with its momentum (the balance of mass)",
        mass.sqrt() / usual_way,
        limit(1e-10, 5e-3),
    );
    add(
        "momentum",
        "the change of the momentum is the force times the time (Newton 2)",
        (momentum / all).sqrt(),
        limit(1e-9, 3e-5),
    );

    // The balances of energy and angular momentum are correct for a small time step. The forces of the constraints do no work on a rigid
    // molecule, and do not turn it.
    let dt = p.dt / 16.0;
    let step = laws.step(&r, &v, dt)?;
    let (mut energy, mut work, mut spin, mut torque) = (0.0, 0.0, 0.0, 0.0);
    // The torques of the atoms without their signs. In a molecule with stiff bonds, the sum of the torques is much smaller.
    let mut parts_of_torque = 0.0;
    for body in &laws.bodies {
        let kinetic = |v: &[Vec3]| -> f64 {
            body.clone()
                .map(|i| 0.5 * system.mass_of(i) * v[i].norm_sq())
                .sum()
        };
        let power = |f: &[Vec3], v: &[Vec3]| -> f64 { body.clone().map(|i| f[i].dot(v[i])).sum() };
        let done = 0.5 * dt * (power(&step.f0, &v) + power(&step.f1, &step.v1));
        energy += (kinetic(&step.v1) - kinetic(&v) - done).powi(2);
        work += done * done;
        if body.len() == 1 {
            continue;
        }
        let around = |r: &[Vec3], a: &dyn Fn(usize) -> Vec3| {
            let (c, _) = laws.center(body, r, l);
            sum(body.clone().map(|i| (r[i] - c).min_image(l).cross(a(i))))
        };
        let momentum = |v: &'_ [Vec3], i: usize| v[i] * system.mass_of(i);
        let l0 = around(&r, &|i| momentum(&v, i));
        let l1 = around(&step.r1, &|i| momentum(&step.v1, i));
        let turn = (around(&r, &|i| step.f0[i]) + around(&step.r1, &|i| step.f1[i])) * (0.5 * dt);
        spin += (l1 - l0 - turn).norm_sq();
        torque += turn.norm_sq();
        let (c, _) = laws.center(body, &r, l);
        let arm = |i: usize| (r[i] - c).min_image(l).norm() * step.f0[i].norm();
        parts_of_torque += (body.clone().map(arm).sum::<f64>() * dt).powi(2);
    }
    add(
        "energy of a body",
        "the change of the kinetic energy of each body is the work on it",
        (energy / (work + f64::MIN_POSITIVE)).sqrt(),
        limit(1e-3, 1e-2),
    );
    if torque > 0.0 {
        add(
            "angular momentum",
            "the change of the angular momentum of each molecule is the torque times the time",
            (spin / (torque + 1e-2 * parts_of_torque)).sqrt(),
            limit(1e-6, 1e-2),
        );
    }

    // The theorem of Liouville: the movement keeps the volume in the space of all positions and momenta. Thus the entropy is constant
    // without heat. Two small changes of the start state have an area, and this area must stay the same.
    // The force of LJ has a small step at the cutoff. Thus the changes must not be very small.
    let small = 1.0e-3;
    let (dr, dv) = (small * 0.1 * p.cutoff, small * rms(&v));
    let mut change = || {
        let mut a = (
            vec![Vec3::new(0.0, 0.0, 0.0); n],
            vec![Vec3::new(0.0, 0.0, 0.0); n],
        );
        for body in &laws.bodies {
            let mut any = || Vec3::new(random(&mut seed), random(&mut seed), random(&mut seed));
            let (x, w) = (any() * dr, any() * dv);
            for i in body.clone() {
                (a.0[i], a.1[i]) = (x, w);
            }
        }
        a
    };
    let (a, b) = (change(), change());
    let area = |a: &(Vec<Vec3>, Vec<Vec3>), b: &(Vec<Vec3>, Vec<Vec3>)| -> f64 {
        (0..n)
            .map(|i| system.mass_of(i) * (a.0[i].dot(b.1[i]) - b.0[i].dot(a.1[i])))
            .sum()
    };
    let after = |a: &(Vec<Vec3>, Vec<Vec3>)| -> Result<(Vec<Vec3>, Vec<Vec3>), String> {
        let side = |sign: f64| {
            let add = |x: &[Vec3], d: &[Vec3]| -> Vec<Vec3> {
                x.iter().zip(d).map(|(x, d)| *x + *d * sign).collect()
            };
            laws.path(&add(&r, &a.0), &add(&v, &a.1), 10)
        };
        let ((r1, v1), (r2, v2)) = (side(1.0)?, side(-1.0)?);
        let half = |a: &[Vec3], b: &[Vec3]| -> Vec<Vec3> {
            let d = a.iter().zip(b).map(|(a, b)| (*a - *b).min_image(l) * 0.5);
            d.collect()
        };
        let velocity = v1.iter().zip(&v2).map(|(a, b)| (*a - *b) * 0.5).collect();
        Ok((half(&r1, &r2), velocity))
    };
    let (before, later) = (area(&a, &b), area(&after(&a)?, &after(&b)?));
    let mass: f64 = (0..n).map(|i| system.mass_of(i)).sum();
    add(
        "phase space",
        "the movement keeps the volume of the phase space, thus the entropy (Liouville)",
        (later - before).abs() / (mass * dr * dv / (laws.bodies.len() as f64).sqrt()),
        limit(3e-2, 3e-2),
    );

    // The laws are the same with opposite time, and for an observer who moves.
    let steps = 20;
    let (r1, v1) = laws.path(&r, &v, steps)?;
    let far = |a: &[Vec3], b: &[Vec3]| {
        let d: Vec<Vec3> = a
            .iter()
            .zip(b)
            .map(|(p, q)| (*p - *q).min_image(l))
            .collect();
        rms(&d)
    };
    let way = far(&r1, &r);
    let opposite: Vec<Vec3> = v1.iter().map(|a| *a * -1.0).collect();
    let (r2, _) = laws.path(&r1, &opposite, steps)?;
    add(
        "time",
        "with opposite velocities, the atoms go back to the start",
        far(&r2, &r) / way,
        limit(1e-8, 1e-3),
    );
    let wind = Vec3::new(1.0, -0.6, 0.3) * rms(&v);
    let (r3, _) = laws.path(&r, &v.iter().map(|a| *a + wind).collect::<Vec<_>>(), steps)?;
    let seen: Vec<Vec3> = r3
        .iter()
        .map(|a| *a - wind * (p.dt * steps as f64))
        .collect();
    add(
        "observer",
        "a constant velocity of all atoms changes nothing (Galilei)",
        far(&seen, &r1) / way,
        limit(grid(1e-10, 5e-3), 5e-3),
    );

    // With four times the masses and two times the time, each force gives the same path.
    let mut engine = usual_make(&heavy(system, &v))?;
    engine.metrics()?;
    engine.advance(steps, true)?;
    add(
        "mass and time",
        "with four times the masses and two times the time, the path is the same",
        far(&engine.positions(), &r1) / way,
        limit(1e-8, 1e-3),
    );

    // The units have no effect. A constant in the code that is correct for only one size of the system does not obey this law.
    // The velocities change the virial of the constraints, thus the first comparison is at rest.
    let mut engine = usual_make(&other_units(system, &vec![Vec3::new(0.0, 0.0, 0.0); n]))?;
    let m = engine.metrics()?;
    let new = State {
        energy: 0.5 * m.potential_energy,
        virial: 0.5 * m.virial,
        forces: engine.forces(),
    };
    add(
        "units",
        "with all lengths, energies and charges two times larger, the forces are the same",
        error(&new, None),
        limit(1e-11, 1e-5) + edge,
    );
    let mut engine = usual_make(&other_units(system, &v))?;
    engine.metrics()?;
    engine.advance(steps, true)?;
    let small: Vec<Vec3> = engine.positions().iter().map(|a| *a * 0.5).collect();
    add(
        "units of the path",
        "in these units, the path is the same",
        far(&small, &r1) / way,
        limit(1e-8, 1e-3),
    );

    // The distances in a rigid molecule are constant, and its atoms do not move along these distances.
    if let Some(t) = system.topology().filter(|t| t.has_constraints()) {
        let water = t.settles.iter().flat_map(|s| {
            let d = &t.settle_params[s.param_idx];
            [
                (s.o, s.h1, d.d_oh),
                (s.o, s.h2, d.d_oh),
                (s.h1, s.h2, d.d_hh),
            ]
        });
        let bonds = t.constraints.list.iter().map(|c| (c.i, c.j, c.d));
        let mut worst = 0.0_f64;
        for (i, j, d) in water.chain(bonds) {
            let way = (r1[i] - r1[j]).min_image(l);
            let speed = (v1[i] - v1[j]).dot(way) / (way.norm_sq().sqrt() * rms(&v));
            worst = worst
                .max((way.norm_sq().sqrt() / d - 1.0).abs())
                .max(speed.abs());
        }
        add(
            "shape",
            "all constant lengths stay the same, and the atoms do not move along them",
            worst,
            limit(1e-8, 1e-4),
        );
    }

    // An engine has different code for steps with and without energies. Both must give the same path.
    let start = copy_of(system, r.clone(), v.clone(), p, false);
    let mut engine = usual_make(&start)?;
    engine.metrics()?;
    for _ in 0..steps {
        engine.advance(1, true)?;
    }
    add(
        "observation",
        "the calculation of the energies changes nothing",
        far(&engine.positions(), &r1) / way,
        limit(1e-9, 1e-3),
    );

    // The energy is constant. With a small time step, the error of the time step is small.
    let mut params = p;
    params.dt = 0.25 * p.dt;
    let start = copy_of(system, r.clone(), v.clone(), params, false);
    let mut engine = usual_make(&start)?;
    let first = engine.metrics()?.total_energy;
    let last = engine.advance(4 * steps, true)?;
    let last = last.ok_or("the engine gave no energies")?.total_energy;
    add(
        "energy",
        "the total energy is constant",
        (last - first).abs() / (system.kinetic_energy() + parts),
        limit(4e-4, 4e-4),
    );

    // The error of the energy is proportional to the square of the time step. With half the time step, it is four times smaller. A force
    // that does not agree with the energy, or an incorrect velocity, gives an error that does not become smaller in this way.
    let exact_charges = without_jumps(system);
    let errors = |part: usize| -> Result<Vec<f64>, String> {
        let mut params = p;
        params.dt = p.dt / part as f64;
        let start = copy_of(&exact_charges, r.clone(), v.clone(), params, false);
        let mut engine = usual_make(&start)?;
        let first = engine.metrics()?.total_energy;
        (0..5)
            .map(|_| {
                let m = engine.advance(4 * part, true)?;
                Ok(m.ok_or("the engine gave no energies")?.total_energy - first)
            })
            .collect()
    };
    let (one, two) = (errors(1)?, errors(2)?);
    let norm = |a: Vec<f64>| a.iter().map(|x| x * x).sum::<f64>().sqrt();
    let difference = norm(one.iter().zip(&two).map(|(a, b)| 4.0 * b - a).collect());
    // The force of LJ has a small step at the cutoff. Each pair that crosses the cutoff gives an error that is proportional to this step
    // and to its movement in one time step. The factor 1.6 is the standard deviation for random crossings. Four times this is permitted.
    let movement = rms(&v) / 3.0_f64.sqrt() * p.dt;
    let shell = 4.0 * std::f64::consts::PI * p.cutoff * p.cutoff * movement * 20.0;
    let crossings = 0.5 * n as f64 * (n as f64 / p.volume()) * shell;
    let jumps = 1.6 * force_at_cutoff(system) * movement * crossings.sqrt();
    let rounding = limit(1.0e-7, 1.0e-5) * (system.kinetic_energy() + parts);
    add(
        "order",
        "with half the time step, the error of the energy is four times smaller",
        difference / (norm(one) + 8.0 * jumps + rounding),
        limit(0.5, 0.5),
    );

    if pme {
        let whole = Laws {
            system: usual,
            make,
            usual: usual_make,
            molecules: laws.molecules.clone(),
            bodies: Vec::new(),
            kinds: Vec::new(),
        };
        let here = whole.at_rest(r.clone(), p, false)?;
        let other = r.iter().map(|a| *a + c).collect();
        let there = whole.at_rest(other, p, false)?;
        add(
            "place on the grid",
            "the error of the usual PME grid (use a smaller fourier_spacing to decrease it)",
            rms(&minus(&there.forces, &here.forces)) / size,
            5e-2,
        );
    }
    Ok(out)
}
