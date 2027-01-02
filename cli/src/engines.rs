//! One interface for all engines, and the check of an engine with a different engine.
//!
//! All engines must give the same forces. Thus `rattle` calculates the forces of the first and the last step again with an engine that
//! uses different code. An error in one engine then stops the simulation, and does not give incorrect results without a message.

use md::{
    BoxChange, ClusterSystemF32, ClusterSystemF64, Csvr, Integrator, OldBoxF32, OldBoxF64,
    PmeParams, SimParams, StepMetrics, System, Vec3,
};
#[cfg(cuda)]
use md_cuda::CudaMdSystem;
#[cfg(gpu)]
use md_gpu::VulkanMdSystem;

/// What the simulation needs from an engine. All vectors have the atom sequence of the input.
pub trait Engine {
    fn name(&self) -> String;
    /// Does `steps` steps. With `energy`, the result has the energies of the last step.
    fn advance(&mut self, steps: usize, energy: bool) -> Result<Option<StepMetrics>, String>;
    /// The energies of the state at the start.
    fn metrics(&mut self) -> Result<StepMetrics, String>;
    fn positions(&self) -> Vec<Vec3>;
    fn velocities(&self) -> Vec<Vec3>;
    fn forces(&self) -> Vec<Vec3>;
    /// The forces that change the velocities at this step (see `ClusterSystemF64::step_forces_by_original_id`).
    fn step_forces(&mut self) -> Result<Vec<Vec3>, String>;
    /// The energy that the thermostat gave to the system.
    fn bath_energy(&self) -> f64;
    fn momentum(&self) -> f64;
    /// The same engine, with the box, the positions and the velocities of `system`. The thermostat and all options stay the same.
    fn with_box(&self, system: &System) -> Result<Box<dyn Engine>, String> {
        let _ = system;
        Err(format!("{} cannot change the box", self.name()))
    }
    /// Changes the box without new lists (see `ClusterSystemF32::change_box`). If the result is `false`, the engine stays the same.
    fn change_box(&mut self, _change: &BoxChange) -> bool {
        false
    }
    /// The end of a change of the box. With `back`, the engine gets the state from before `change_box`.
    fn end_change(&mut self, _back: bool) {}
    /// `true`: the engine always calculates the energies, thus the means use each step.
    fn energy_each_step(&self) -> bool {
        false
    }
}

macro_rules! cluster_engine {
    ($name:ident, $system:ty, $old:ty) => {
        pub struct $name {
            pub system: $system,
            pub threads: usize,
            pub name: &'static str,
            pub old: Option<$old>,
        }

        impl Engine for $name {
            fn name(&self) -> String {
                self.name.to_string()
            }
            fn advance(
                &mut self,
                steps: usize,
                energy: bool,
            ) -> Result<Option<StepMetrics>, String> {
                if energy {
                    return Ok(Some(self.system.run_nve_parallel(steps, self.threads)));
                }
                self.system.advance(steps, self.threads);
                Ok(None)
            }
            fn metrics(&mut self) -> Result<StepMetrics, String> {
                Ok(self.system.metrics())
            }
            fn positions(&self) -> Vec<Vec3> {
                self.system.positions_by_original_id()
            }
            fn velocities(&self) -> Vec<Vec3> {
                self.system.velocities_by_original_id()
            }
            fn forces(&self) -> Vec<Vec3> {
                self.system.forces_by_original_id()
            }
            fn step_forces(&mut self) -> Result<Vec<Vec3>, String> {
                Ok(self.system.step_forces_by_original_id())
            }
            fn bath_energy(&self) -> f64 {
                self.system.bath_energy().unwrap_or(0.0)
            }
            fn momentum(&self) -> f64 {
                self.system.total_momentum().norm()
            }
            fn with_box(&self, system: &System) -> Result<Box<dyn Engine>, String> {
                Ok(Box::new($name {
                    system: self.system.with_box(system)?,
                    threads: self.threads,
                    name: self.name,
                    old: None,
                }))
            }
            fn change_box(&mut self, change: &BoxChange) -> bool {
                self.old = self.system.change_box(change);
                self.old.is_some()
            }
            fn end_change(&mut self, back: bool) {
                if let (Some(old), true) = (self.old.take(), back) {
                    self.system.restore_box(old);
                }
            }
        }
    };
}

cluster_engine!(ClusterF32, ClusterSystemF32, OldBoxF32);
cluster_engine!(ClusterF64, ClusterSystemF64, OldBoxF64);

#[cfg(any(gpu, cuda))]
macro_rules! gpu_engine {
    ($name:ident, $system:ty, $label:literal) => {
        pub struct $name {
            pub system: $system,
            pub thermostat: bool,
        }

        impl Engine for $name {
            fn name(&self) -> String {
                format!("{} ({})", $label, self.system.device_name())
            }
            fn advance(
                &mut self,
                steps: usize,
                energy: bool,
            ) -> Result<Option<StepMetrics>, String> {
                self.system.advance(steps, energy)?;
                Ok(energy.then(|| self.system.metrics()))
            }
            fn metrics(&mut self) -> Result<StepMetrics, String> {
                Ok(self.system.metrics())
            }
            fn positions(&self) -> Vec<Vec3> {
                self.system.positions()
            }
            fn velocities(&self) -> Vec<Vec3> {
                self.system.velocities()
            }
            fn forces(&self) -> Vec<Vec3> {
                self.system.forces()
            }
            fn step_forces(&mut self) -> Result<Vec<Vec3>, String> {
                self.system.step_forces()
            }
            fn bath_energy(&self) -> f64 {
                if self.thermostat {
                    self.system.bath_energy()
                } else {
                    0.0
                }
            }
            fn momentum(&self) -> f64 {
                self.system.total_momentum().norm()
            }
        }
    };
}

#[cfg(gpu)]
gpu_engine!(Vulkan, VulkanMdSystem, "vulkan");
#[cfg(cuda)]
gpu_engine!(Cuda, CudaMdSystem, "cuda");

/// The simple engines `nlist` and `all-pairs`. The thermostat operates at the end of a step, as in the other engines.
pub struct Scalar {
    pub system: System,
    pub bath: Option<Csvr>,
    pub comm_every: usize,
    pub name: &'static str,
    integrator: Integrator,
    skin: Option<f64>,
    pme_every: usize,
    done: usize,
}

impl Scalar {
    pub fn new(
        system: &System,
        skin: Option<f64>,
        bath: Option<Csvr>,
        comm_every: usize,
        name: &'static str,
        integrator: Integrator,
        pme_every: usize,
    ) -> Self {
        let mut system = copy_of(
            system,
            system.positions().to_vec(),
            system.velocities().to_vec(),
            *system.params(),
            false,
        );
        system.set_neighbor_list(skin);
        system.set_pme_every(pme_every, integrator.pme_scale(pme_every));
        Self {
            system,
            bath,
            comm_every,
            name,
            integrator,
            skin,
            pme_every,
            done: 0,
        }
    }

    fn metrics_from(&self, potential: f64, virial: f64) -> StepMetrics {
        let s = &self.system;
        let kinetic = s.kinetic_energy();
        let temperature = s.instantaneous_temperature();
        let volume = s.params().volume();
        StepMetrics {
            kinetic_energy: kinetic,
            potential_energy: potential,
            total_energy: kinetic + potential,
            temperature,
            pressure: if s.topology().is_some() {
                ((2.0 * kinetic + virial) / (3.0 * volume)) * s.pressure_scale()
            } else {
                ((s.len() as f64) * temperature + virial / 3.0) / volume
            },
            virial,
        }
    }
}

impl Engine for Scalar {
    fn with_box(&self, system: &System) -> Result<Box<dyn Engine>, String> {
        let mut new = Scalar::new(
            system,
            self.skin,
            self.bath,
            self.comm_every,
            self.name,
            self.integrator,
            self.pme_every,
        );
        new.done = self.done;
        Ok(Box::new(new))
    }
    fn name(&self) -> String {
        self.name.to_string()
    }
    fn advance(&mut self, steps: usize, _energy: bool) -> Result<Option<StepMetrics>, String> {
        let mut last = None;
        for _ in 0..steps {
            let m = match self.integrator {
                Integrator::VelocityVerlet => self.system.step_velocity_verlet(),
                Integrator::TwoStage { lambda } => self.system.step_two_stage(lambda),
            };
            self.done += 1;
            let mut changed = false;
            // The constraint forces depend on the velocities.
            let constraints = self.system.constraint_virial();
            if let Some(bath) = self.bath.as_mut()
                && let Some(draw) = bath.tick()
            {
                let forces = self.system.step_forces();
                let s = &self.system;
                let before = s.kinetic_energy();
                let extra = s
                    .half_step_terms(bath.kick(), s.positions(), s.velocities(), &forces)
                    .0;
                self.system
                    .scale_velocities(draw.half_step_factor(before, extra));
                bath.add_heat(before, self.system.kinetic_energy());
                changed = true;
            }
            if self.comm_every > 0 && self.done.is_multiple_of(self.comm_every) {
                self.system.zero_momentum();
                changed = true;
            }
            last = Some(if changed {
                let virial = m.virial - constraints + self.system.constraint_virial();
                self.metrics_from(m.potential_energy, virial)
            } else {
                m
            });
        }
        Ok(last)
    }
    fn metrics(&mut self) -> Result<StepMetrics, String> {
        let (potential, virial) = self.system.compute_forces();
        let virial = virial + self.system.constraint_virial();
        Ok(self.metrics_from(potential, virial))
    }
    fn positions(&self) -> Vec<Vec3> {
        self.system.positions().to_vec()
    }
    fn velocities(&self) -> Vec<Vec3> {
        self.system.velocities().to_vec()
    }
    fn forces(&self) -> Vec<Vec3> {
        self.system.forces().to_vec()
    }
    fn step_forces(&mut self) -> Result<Vec<Vec3>, String> {
        Ok(self.system.step_forces())
    }
    fn bath_energy(&self) -> f64 {
        self.bath.map_or(0.0, |b| b.q_bath())
    }
    fn momentum(&self) -> f64 {
        self.system.total_momentum().norm()
    }
    fn energy_each_step(&self) -> bool {
        true
    }
}

/// The same system with other positions, velocities and parameters. With `axes`, the grid of PME has the sequence `Y`, `Z`, `X`.
pub fn copy_of(
    system: &System,
    positions: Vec<Vec3>,
    velocities: Vec<Vec3>,
    params: SimParams,
    axes: bool,
) -> System {
    let mut new = System::from_state_without_forces(positions, velocities, params);
    let pme = system.pme_params().map(|p| {
        let [x, y, z] = p.grid_n;
        let grid = if axes { [y, z, x] } else { [x, y, z] };
        PmeParams::new(p.alpha, grid, p.coulomb_const)
    });
    match (system.topology(), pme) {
        (Some(t), Some(pme)) => {
            new.install_topology_and_pme(t.clone(), system.charges().to_vec(), pme)
        }
        (Some(t), None) => new.install_topology(t.clone()),
        (None, Some(pme)) => new.install_charges_and_pme(system.charges().to_vec(), pme),
        (None, None) => {}
    }
    new
}

/// The same system with a different number of lines in the PME grid.
pub fn with_pme_grid(system: &System, grid: [usize; 3]) -> System {
    let (r, v) = (system.positions().to_vec(), system.velocities().to_vec());
    let mut new = System::from_state_without_forces(r, v, *system.params());
    let charges = system.charges().to_vec();
    if let Some(p) = system.pme_params() {
        let pme = PmeParams::new(p.alpha, grid, p.coulomb_const);
        match system.topology() {
            Some(t) => new.install_topology_and_pme(t.clone(), charges, pme),
            None => new.install_charges_and_pme(charges, pme),
        }
    }
    new
}

/// The usual size of a force. In a lattice, the forces of the pairs cancel, and the sum is only rounding. Thus this also uses the energy
/// for each atom.
pub fn force_size(system: &System, forces: &[Vec3], energies: f64) -> f64 {
    let n = system.len() as f64;
    let mean = forces.iter().map(|f| f.norm_sq()).sum::<f64>() / n;
    mean.sqrt() + energies / (n * 0.1 * system.params().cutoff)
}

/// The largest force of a pair of atoms at the cutoff. The potential is zero there, but the force is not.
pub fn force_at_cutoff(system: &System) -> f64 {
    let p = system.params();
    if p.spline.is_some() {
        return 0.0;
    }
    let (r7, r13) = (p.cutoff.powi(7), p.cutoff.powi(13));
    let force = |c6: f64, c12: f64| (c12 / r13 - c6 / r7).abs();
    match system.topology() {
        Some(t) => t
            .cutoff_pairs()
            .iter()
            .map(|p| force(p.c6, p.c12))
            .fold(0.0, f64::max),
        None => {
            let s6 = p.sigma.powi(6);
            force(24.0 * p.epsilon * s6, 48.0 * p.epsilon * s6 * s6)
        }
    }
}

/// Above this number of atoms, `nlist` is too slow to examine `cpu-f64`.
const MAX_SCALAR_ATOMS: usize = 20_000;

/// The differences between two engines for the same state.
#[derive(Clone, Copy, Debug)]
pub struct Difference {
    /// The energy and the virial, relative to the sum of the energies and the virial without their signs.
    pub energy: f64,
    pub virial: f64,
    /// The mean difference of the forces, relative to the mean force.
    pub force: f64,
    /// The atom with the largest difference of its force, and this difference relative to its force and the mean force.
    pub atom: usize,
    pub atom_force: f64,
}

/// The largest permitted differences. They are more than 10 times larger than the errors of `f32` in `ci_random_systems.py`.
#[derive(Clone, Copy)]
struct Limits {
    energy: f64,
    virial: f64,
    force: f64,
    atom_force: f64,
}

const LIMITS_F32: Limits = Limits {
    energy: 2.0e-5,
    virial: 1.0e-4,
    force: 1.0e-4,
    atom_force: 1.0e-3,
};
const LIMITS_F64: Limits = Limits {
    energy: 1.0e-10,
    virial: 1.0e-9,
    force: 1.0e-10,
    atom_force: 1.0e-9,
};

/// Calculates the forces of the present state of `engine` again, with `cpu-f64` or `nlist`, and compares them. `m` has the energies of this
/// state. `None` means that there is no engine for the comparison.
pub fn compare(
    system: &System,
    engine: &dyn Engine,
    m: &StepMetrics,
    step: usize,
) -> Result<Option<Difference>, String> {
    let name = engine.name();
    let exact = !(name.starts_with("cpu-f32") || name.contains('('));
    let same_code = name == "cpu-f64";
    if same_code && system.len() > MAX_SCALAR_ATOMS {
        return Ok(None);
    }
    let state = copy_of(
        system,
        engine.positions(),
        engine.velocities(),
        *system.params(),
        false,
    );
    let mut other: Box<dyn Engine> = if same_code {
        Box::new(Scalar::new(
            &state,
            None,
            None,
            0,
            "nlist",
            Integrator::VelocityVerlet,
            1,
        ))
    } else {
        let rc = system.params().cutoff;
        Box::new(ClusterF64 {
            system: ClusterSystemF64::from_system(&state, 0.15 * rc, 0.08 * rc),
            threads: 1,
            name: "cpu-f64",
            old: None,
        })
    };
    let want = other.metrics()?;
    let (f, g) = (engine.forces(), other.forces());
    // A virtual site has no mass, and its force is on the other atoms of the molecule.
    let atoms: Vec<usize> = (0..system.len())
        .filter(|&i| system.mass_of(i) > 0.0)
        .collect();
    let mean = |v: &dyn Fn(usize) -> f64| {
        (atoms.iter().map(|&i| v(i)).sum::<f64>() / atoms.len().max(1) as f64).sqrt()
    };
    let change = mean(&|i| (f[i] - g[i]).norm_sq());
    // In a lattice of molecules, large positive and negative energies cancel, but the virial shows their size.
    let energies =
        want.potential_energy.abs() + want.kinetic_energy + want.virial.abs() + f64::MIN_POSITIVE;
    let limits = if exact { LIMITS_F64 } else { LIMITS_F32 };
    // The rounding of an `f32` position, multiplied by the stiffness of a bond, gives an error of the force and of the virial. Three times
    // the usual error of all bonds is permitted, in addition to the limits.
    let l = system.params().box_len;
    let rounding = if exact {
        0.0
    } else {
        6.0e-8 * l.x.max(l.y).max(l.z)
    };
    let (mut stiff_force, mut stiff_virial) = (0.0_f64, 0.0_f64);
    let mut stiffness = vec![0.0_f64; system.len()];
    for b in system.topology().map_or(&[][..], |t| &t.bonds) {
        stiff_force += 2.0 * b.kb * b.kb;
        stiff_virial += 2.0 * (b.kb * b.r0).powi(2);
        stiffness[b.i] += b.kb * b.kb;
        stiffness[b.j] += b.kb * b.kb;
    }
    let stiff_force = 3.0 * rounding * (stiff_force / atoms.len().max(1) as f64).sqrt();
    let stiff_virial = 3.0 * rounding * stiff_virial.sqrt();
    let size = force_size(system, &g, energies);
    let relative = |i: usize| {
        let d = (f[i] - g[i]).norm_sq().sqrt();
        // The rounding errors of the bonds of this atom, in three directions.
        let own = 6.0 * rounding * stiffness[i].sqrt() / limits.atom_force;
        d / (size + g[i].norm_sq().sqrt() + own)
    };
    // `f64::max` ignores a value that is not a number, thus the comparison must find it.
    let (atom, atom_force) = atoms
        .iter()
        .map(|&i| (i, relative(i)))
        .fold(
            (0, 0.0),
            |a, b| if b.1 > a.1 || b.1.is_nan() { b } else { a },
        );
    let d = Difference {
        energy: (m.potential_energy - want.potential_energy).abs() / energies,
        virial: (m.virial - want.virial).abs() / (energies + stiff_virial / limits.virial),
        force: change / (size + stiff_force / limits.force),
        atom,
        atom_force,
    };
    // `f32` can put a pair at the cutoff on the other side of it. Two atoms then have the force of one pair more or less. The
    // rounding of the positions gives the number of these pairs. More of them are an error of the pair list.
    let p = system.params();
    let jump = if exact {
        0.0
    } else {
        2.0 * force_at_cutoff(system)
    };
    let l = p.box_len;
    let rounding = 3.0e-7 * l.x.max(l.y).max(l.z);
    let shell = 4.0 * std::f64::consts::PI * p.cutoff * p.cutoff * rounding;
    let n = system.len() as f64;
    let permitted = 4.0 + 4.0 * n * (n / p.volume()) * shell;
    let mut at_cutoff = 0.0;
    let mut large = false;
    for &i in &atoms {
        if relative(i) <= limits.atom_force {
            continue;
        }
        at_cutoff += 1.0;
        large |= (f[i] - g[i]).norm_sq().sqrt() > jump || relative(i).is_nan();
    }
    let good = d.energy <= limits.energy
        && d.virial <= limits.virial
        && d.force <= limits.force
        && !large
        && at_cutoff <= permitted;
    if good {
        return Ok(Some(d));
    }
    let at = |v: &[Vec3]| format!("({:.4}, {:.4}, {:.4})", v[atom].x, v[atom].y, v[atom].z);
    Err(format!(
        "the engines {name} and {} give different results at step {step}: potential energy {:.6} and {:.6}, virial {:.6} and {:.6}, forces {:.1e} (relative). Atom {}: {} and {}",
        other.name(),
        m.potential_energy,
        want.potential_energy,
        m.virial,
        want.virial,
        d.force,
        atom + 1,
        at(&f),
        at(&g),
    ))
}
