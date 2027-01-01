//! `rattle verify`: examines if an engine obeys the laws of mechanics for the system of the user.
//!
//! No other engine or program is necessary. Each law gives a number that must be zero, apart from the rounding and the grid of PME. An
//! engine that omits a force, uses an incorrect mass, or has an error for one type of molecule does not obey one of these laws.

use crate::builder::BuiltSimulation;
use crate::engines::{Engine, copy_of, force_at_cutoff, force_size};
use md::topology::place_virtual_site;
use md::{PmeParams, SimParams, System, Vec3};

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
    make: &'a Make<'a>,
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
        let system = copy_of(self.system, r, zero, params, axes);
        let mut engine = (self.make)(&system)?;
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
                r[v.m] = place_virtual_site(v.a, r[v.o], r[v.o], r[v.h1], r[v.h2], box_len);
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

    /// Positions after `steps` steps, without the periodic images.
    fn path(&self, r: &[Vec3], v: &[Vec3], steps: usize) -> Result<(Vec<Vec3>, Vec<Vec3>), String> {
        let p = *self.system.params();
        let system = copy_of(self.system, r.to_vec(), v.to_vec(), p, false);
        let mut engine = (self.make)(&system)?;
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

/// Examines all laws for one engine. `make` gives the engine for a system, with velocity Verlet and without a thermostat.
pub fn examine(built: &BuiltSimulation, make: &Make, exact: bool) -> Result<Vec<Law>, String> {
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
        .map(|t| t.settles.iter().map(|s| s.o).collect())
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
    let scaled = |sign: f64| {
        let g = (sign * strain / 3.0_f64).exp();
        let mut params = p;
        params.box_len = l * g;
        let mut new = r.clone();
        for body in &laws.bodies {
            if system.mass_of(body.start) == 0.0 {
                continue;
            }
            let (c, _) = laws.center(body, &r, l);
            for i in body.clone() {
                new[i] = c * g + (r[i] - c).min_image(l);
            }
        }
        laws.at_rest(new, params, false)
    };
    let (large, small) = (scaled(1.0)?, scaled(-1.0)?);
    let slope = (large.energy - small.energy) / (2.0 * strain);
    add(
        "pressure",
        "the virial is the work of a change of the volume (W = -3 dU/d ln V)",
        (slope + base.virial / 3.0).abs() / (parts + size * p.cutoff * n as f64),
        limit(3e-4, 3e-4),
    );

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

    // Newton's second law: the change of the momentum of a body is the force on it times the time.
    let start = copy_of(system, r.clone(), v.clone(), p, false);
    let mut engine = make(&start)?;
    engine.metrics()?;
    let (f0, v0) = (engine.forces(), engine.velocities());
    engine.advance(1, true)?;
    let (f1, v1) = (engine.forces(), engine.velocities());
    let (mut wrong, mut all) = (0.0, 0.0);
    for body in &laws.bodies {
        let change = sum(body.clone().map(|i| (v1[i] - v0[i]) * system.mass_of(i)));
        let force = sum(body.clone().map(|i| (f0[i] + f1[i]) * (0.5 * p.dt)));
        wrong += (change - force).norm_sq();
        all += change.norm_sq() + (size * p.dt).powi(2);
    }
    add(
        "motion",
        "the change of the momentum is the force times the time (Newton 2)",
        (wrong / all).sqrt(),
        limit(1e-9, 3e-5),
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

    // An engine has different code for steps with and without energies. Both must give the same path.
    let start = copy_of(system, r.clone(), v.clone(), p, false);
    let mut engine = make(&start)?;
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
    let mut engine = make(&start)?;
    let first = engine.metrics()?.total_energy;
    let last = engine.advance(4 * steps, true)?;
    let last = last.ok_or("the engine gave no energies")?.total_energy;
    add(
        "energy",
        "the total energy is constant",
        (last - first).abs() / (system.kinetic_energy() + parts),
        limit(4e-4, 4e-4),
    );

    if pme {
        let whole = Laws {
            system: usual,
            make,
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
