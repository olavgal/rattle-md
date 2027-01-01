//! `ci_physics_gate.py` compiles this tool with the `md` library (and `md_gpu` with `--cfg gpu`).
//!
//! It examines rules of physics that do not depend on a reference program. For each engine, it prints one line for each rule:
//! `CASE ENGINE RULE VALUE`. The script has the limits.
//!
//! - `alpha`: the sum of all parts of the Ewald energy and force does not depend on `alpha`.
//! - `shift`: the energy, the virial and the forces do not change if all atoms move by one vector.
//! - `image`: they do not change if some molecules move by a number of boxes.
//! - `order`: they do not change if the molecules have a different sequence.
//! - `axes`: with the axes in the sequence `Y`, `Z`, `X`, the forces have this sequence too.
//! - `turn`: the forces on a free droplet turn with the droplet.
//! - `sum`: the sum of all forces is zero.
//! - `reverse`: with opposite velocities, the atoms go back to the start.
//! - `step`: with half the time step, the changes of the total energy are four times smaller.
//! - `rotation` and `ions`: with a thermostat, the rotation of the water molecules and the ions have the temperature of the movement of
//!   the molecules. The value is the relative difference.

use md::topology::WaterModel;
use md::units::{Energy, Length, Mass, Time};
use md::{ClusterSystemF32, ClusterSystemF64, Csvr, PmeParams, SimParams, System, Vec3};

/// The atoms and all data to make a `System` again.
#[derive(Clone)]
struct Case {
    name: &'static str,
    pos: Vec<Vec3>,
    vel: Vec<Vec3>,
    params: SimParams,
    /// The model, the number of molecules, the number of ion pairs, and the PME values.
    water: Option<(WaterModel, usize, usize, PmeParams)>,
}

#[derive(Clone, Copy, PartialEq)]
enum Engine {
    Nlist,
    F64,
    F32,
    Mixed,
    #[cfg(gpu)]
    Gpu,
    #[cfg(cuda)]
    Cuda,
}

/// The potential energy, the virial and the forces.
struct Result3 {
    u: f64,
    w: f64,
    f: Vec<Vec3>,
}

impl Case {
    fn system(&self) -> System {
        let mut s = System::from_state_without_forces(self.pos.clone(), self.vel.clone(), self.params);
        if let Some((model, n_mol, pairs, pme)) = self.water {
            let (topo, q) = model.build_solution(n_mol, pairs, self.params.cutoff);
            s.install_topology_and_pme(topo, q, pme);
        }
        s
    }

    fn sites(&self) -> usize {
        self.water.map_or(1, |w| w.0.spec().sites())
    }

    /// The number of the first atom of each molecule or ion, and its number of atoms.
    fn items(&self) -> Vec<(usize, usize)> {
        match self.water {
            Some((_, m, _, _)) => {
                let s = self.sites();
                (0..m).map(|i| (s * i, s)).chain((s * m..self.pos.len()).map(|i| (i, 1))).collect()
            }
            None => (0..self.pos.len()).map(|i| (i, 1)).collect(),
        }
    }

    fn with_step(&self, dt: f64) -> Case {
        let mut c = self.clone();
        c.params.dt = dt;
        c
    }

    fn skins(&self) -> (f64, f64) {
        if self.water.is_some() { (0.16, 0.06) } else { (0.6, 0.2) }
    }

    fn eval(&self, engine: Engine) -> Result3 {
        let mut s = self.system();
        let (a, b) = self.skins();
        let of = |m: md::StepMetrics, f| Result3 {
            u: m.potential_energy,
            w: m.virial,
            f,
        };
        match engine {
            Engine::Nlist => {
                let (u, w) = s.compute_forces();
                let w = w + s.constraint_virial();
                Result3 {
                    u,
                    w,
                    f: s.forces().to_vec(),
                }
            }
            Engine::F64 => {
                let mut c = ClusterSystemF64::from_system(&s, a, b);
                let f = c.forces_by_original_id();
                of(c.metrics(), f)
            }
            Engine::F32 | Engine::Mixed => {
                let mut c = ClusterSystemF32::from_system(&s, a, b);
                if engine == Engine::Mixed {
                    c = c.with_mixed_precision(&s);
                }
                let f = c.forces_by_original_id();
                of(c.metrics(), f)
            }
            #[cfg(gpu)]
            Engine::Gpu => {
                let mut c = self.gpu(&s);
                // The virial of the pairs only, then that of the constraints from the forces of this engine at rest.
                let m = c.evaluate_forces_and_metrics(false).expect("the GPU engine stopped");
                let f = c.forces();
                let _ = s.compute_forces();
                Result3 {
                    u: m.potential_energy,
                    w: m.virial + s.constraint_virial(),
                    f,
                }
            }
            #[cfg(cuda)]
            Engine::Cuda => {
                let mut c = self.cuda(&s);
                let m = c.evaluate_forces_and_metrics(false).expect("the CUDA engine stopped");
                let f = c.forces();
                let _ = s.compute_forces();
                Result3 {
                    u: m.potential_energy,
                    w: m.virial + s.constraint_virial(),
                    f,
                }
            }
        }
    }

    #[cfg(gpu)]
    fn gpu(&self, s: &System) -> md_gpu::VulkanMdSystem {
        let spv = std::path::PathBuf::from(std::env::args().nth(1).expect("the folder of the shaders is necessary"));
        let skin = if self.water.is_some() { 0.08 } else { 0.45 };
        md_gpu::VulkanMdSystem::from_system_on_device(s, &spv, skin, 1, 50, None, 0).expect("the GPU engine did not start")
    }

    #[cfg(cuda)]
    fn cuda(&self, s: &System) -> md_cuda::CudaMdSystem {
        let skin = if self.water.is_some() { 0.08 } else { 0.45 };
        md_cuda::CudaMdSystem::from_system_on_device(s, skin, 1, 50, None, 0).expect("the CUDA engine did not start")
    }

    /// The positions and velocities after `steps` steps.
    fn run(&self, engine: Engine, steps: usize) -> (Vec<Vec3>, Vec<Vec3>) {
        let mut s = self.system();
        let (a, b) = self.skins();
        match engine {
            Engine::Nlist => {
                let _ = s.compute_forces();
                for _ in 0..steps {
                    let _ = s.step_velocity_verlet();
                }
                (s.positions().to_vec(), s.velocities().to_vec())
            }
            _ => {
                let mut c = ClusterSystemF64::from_system(&s, a, b);
                let _ = c.run_nve(steps);
                (c.positions_by_original_id(), c.velocities_by_original_id())
            }
        }
    }

    /// The total energy after each `every` steps, for `n` values.
    fn energies(&self, engine: Engine, every: usize, n: usize) -> Vec<f64> {
        let mut s = self.system();
        let (a, b) = self.skins();
        match engine {
            Engine::Nlist => {
                let _ = s.compute_forces();
                (0..n)
                    .map(|_| (0..every).map(|_| s.step_velocity_verlet().total_energy).last().unwrap())
                    .collect()
            }
            Engine::F64 => {
                let mut c = ClusterSystemF64::from_system(&s, a, b);
                (0..n).map(|_| c.run_nve(every).total_energy).collect()
            }
            Engine::F32 | Engine::Mixed => {
                let mut c = ClusterSystemF32::from_system(&s, a, b);
                if engine == Engine::Mixed {
                    c = c.with_mixed_precision(&s);
                }
                (0..n).map(|_| c.run_nve(every).total_energy).collect()
            }
            #[cfg(gpu)]
            Engine::Gpu => {
                let mut c = self.gpu(&s);
                (0..n)
                    .map(|_| c.run_nve(every).expect("the GPU engine stopped").total_energy)
                    .collect()
            }
            #[cfg(cuda)]
            Engine::Cuda => {
                let mut c = self.cuda(&s);
                (0..n)
                    .map(|_| c.run_nve(every).expect("the CUDA engine stopped").total_energy)
                    .collect()
            }
        }
    }
}

impl Case {
    /// The temperatures of the movement of the molecules, of their rotation, and of the ions, relative to the first one, minus 1.
    ///
    /// The velocities come from the displacements in one step. These are the velocities at half steps, for which each type of
    /// movement has the same temperature up to the fourth order of the time step.
    fn temperatures(&self, engine: Engine, samples: usize, every: usize) -> (f64, f64) {
        let s = self.system();
        let (a, b) = self.skins();
        let dt = self.params.dt;
        let kick = 0.5 * dt;
        let bath = Csvr::for_system(&s, 300.0, 0.2, 10, 100, 3).with_half_steps(kick);
        let mut state: Box<dyn FnMut(usize) -> Vec<Vec3>> = match engine {
            #[cfg(gpu)]
            Engine::Gpu => {
                let mut c = self.gpu(&s);
                c.set_thermostat(bath).expect("the GPU engine has no thermostat");
                c.set_comm_every(100);
                Box::new(move |n| {
                    if n > 0 {
                        c.advance(n, false).expect("the GPU engine stopped");
                    }
                    c.positions()
                })
            }
            #[cfg(cuda)]
            Engine::Cuda => {
                let mut c = self.cuda(&s);
                c.set_thermostat(bath).expect("the CUDA engine has no thermostat");
                c.set_comm_every(100);
                Box::new(move |n| {
                    if n > 0 {
                        c.advance(n, false).expect("the CUDA engine stopped");
                    }
                    c.positions()
                })
            }
            Engine::F64 => {
                let mut c = ClusterSystemF64::from_system(&s, a, b);
                c.set_thermostat(bath);
                c.set_comm_every(100);
                Box::new(move |n| {
                    c.advance(n, 1);
                    c.positions_by_original_id()
                })
            }
            _ => {
                let mut c = ClusterSystemF32::from_system(&s, a, b);
                c.set_thermostat(bath);
                c.set_comm_every(100);
                Box::new(move |n| {
                    c.advance(n, 1);
                    c.positions_by_original_id()
                })
            }
        };
        let (_, m, pairs, _) = self.water.expect("only for water");
        let (sites, l) = (self.sites(), self.params.box_len);
        let (mut center, mut rotation, mut ions) = (0.0, 0.0, 0.0);
        let _ = state(2000);
        for _ in 0..samples {
            let old = state(every);
            let new = state(1);
            let v: Vec<Vec3> = new.iter().zip(&old).map(|(p, q)| (*p - *q).min_image(l) * (1.0 / dt)).collect();
            for k in 0..m {
                let atoms = sites * k..sites * k + 3;
                let mass: f64 = atoms.clone().map(|i| s.mass_of(i)).sum();
                let c = atoms.clone().fold(Vec3::new(0.0, 0.0, 0.0), |sum, i| sum + v[i] * (s.mass_of(i) / mass));
                center += mass * c.norm_sq();
                rotation += atoms.map(|i| s.mass_of(i) * (v[i] - c).norm_sq()).sum::<f64>();
            }
            ions += (sites * m..v.len()).map(|i| s.mass_of(i) * v[i].norm_sq()).sum::<f64>();
        }
        let first = center / m as f64;
        (rotation / m as f64 / first - 1.0, if pairs > 0 { ions / (2 * pairs) as f64 / first - 1.0 } else { 0.0 })
    }
}

/// A random number from 0 to 1 (`SplitMix64`).
fn random(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
}

fn rms(f: &[Vec3]) -> f64 {
    (f.iter().map(|v| v.norm_sq()).sum::<f64>() / f.len() as f64).sqrt()
}

/// The largest of the relative errors of the energy, the virial (relative to the energy) and the forces.
fn error(a: &Result3, b: &Result3) -> f64 {
    let d: Vec<Vec3> = a.f.iter().zip(&b.f).map(|(p, q)| *p - *q).collect();
    ((a.u - b.u) / b.u).abs().max(((a.w - b.w) / b.u).abs()).max(rms(&d) / rms(&b.f))
}

fn turned(v: Vec3) -> Vec3 {
    Vec3::new(v.y, v.z, v.x)
}

/// Rotates `v` by the angles 0.7 and 1.1 around `Z` and `X`.
fn rotated(v: Vec3) -> Vec3 {
    let ((s, c), (t, d)) = (0.7f64.sin_cos(), 1.1f64.sin_cos());
    let u = Vec3::new(c * v.x - s * v.y, s * v.x + c * v.y, v.z);
    Vec3::new(u.x, d * u.y - t * u.z, t * u.y + d * u.z)
}

/// LJ/spline in a box with three different sides.
fn lj() -> Case {
    let mut s = System::fcc_lattice(6, 0.7, 0.8, 0.004, 11).ok().unwrap();
    let side = s.params().box_len.x;
    let p = SimParams::lj_spline(Time(0.004), Vec3::cube(side), Length(1.0), Energy(1.0), Mass(1.0))
        .ok()
        .unwrap();
    s = System::from_state(s.positions().to_vec(), s.velocities().to_vec(), p);
    for _ in 0..300 {
        let _ = s.step_velocity_verlet();
        s.apply_berendsen_thermostat(0.8, 0.1);
    }
    let _ = s.enlarge_box(Vec3::new(side + 0.7, 0.0, side + 5.3), 0, 0);
    Case {
        name: "lj-spline",
        pos: s.positions().to_vec(),
        vel: s.velocities().to_vec(),
        params: *s.params(),
        water: None,
    }
}

fn water(name: &'static str, model: WaterModel, pairs: usize, dt: f64) -> Case {
    let (n, cutoff) = (8usize, 0.9);
    let mut s = System::solution_box(model, n, pairs, 1.0, 300.0, dt, cutoff, 7).ok().unwrap();
    let _ = s.compute_forces();
    for _ in 0..200 {
        let _ = s.step_velocity_verlet();
        s.apply_berendsen_thermostat(300.0, 0.02);
    }
    let (l, m) = (s.params().box_len.x, n * n * n - 2 * pairs);
    let _ = s.enlarge_box(Vec3::new(l + 0.11, 0.0, l + 0.43), model.spec().sites(), m);
    let pme = PmeParams::new(3.4, [72, 64, 80], s.pme_params().unwrap().coulomb_const);
    Case {
        name,
        pos: s.positions().to_vec(),
        vel: s.velocities().to_vec(),
        params: *s.params(),
        water: Some((model, m, pairs, pme)),
    }
}

fn examine(case: Case, engines: &[(&str, Engine)]) {
    let mut seed = 5u64;
    let (n, l) = (case.pos.len(), case.params.box_len);
    let zero = vec![Vec3::new(0.0, 0.0, 0.0); n];
    let still = Case { vel: zero, ..case.clone() };
    let show = |engine: &str, rule: &str, value: f64| println!("{} {engine} {rule} {value:.3e}", case.name);

    let mut alpha = still.clone();
    if let Some(w) = alpha.water.as_mut() {
        w.3.alpha = 4.1;
    }
    let mut shift = still.clone();
    let c = Vec3::new(0.61 * l.x, -1.37 * l.y, 0.283 * l.z);
    shift.pos.iter_mut().for_each(|r| *r = (*r + c).wrap_box(l));

    // Start structures often have molecules outside the box, and the first molecules can be in parts.
    let mut image = still.clone();
    let boxes = |k: usize| Vec3::new(l.x * ((k % 3) as f64 - 1.0), l.y * ((k % 5) as f64 - 2.0), l.z * ((k % 2) as f64));
    for (k, (first, size)) in case.items().into_iter().enumerate() {
        for i in first..first + size {
            image.pos[i] = image.pos[i] + boxes(if k < 20 { k + i } else { k });
        }
    }

    // A different sequence of the molecules, of the first ions and of the second ions.
    let items = case.items();
    let (m, pairs) = case.water.map_or((n, 0), |w| (w.1, w.2));
    let mut from: Vec<usize> = (0..items.len()).collect();
    for (start, end) in [(0, m), (m, m + pairs), (m + pairs, m + 2 * pairs)] {
        for i in (start + 1..end).rev() {
            from.swap(i, start + ((i - start + 1) as f64 * random(&mut seed)) as usize);
        }
    }
    let atoms: Vec<usize> = from.iter().flat_map(|&k| items[k].0..items[k].0 + items[k].1).collect();
    let order = Case {
        pos: atoms.iter().map(|&i| still.pos[i]).collect(),
        ..still.clone()
    };

    let mut axes = still.clone();
    axes.pos.iter_mut().for_each(|r| *r = turned(*r));
    axes.params.box_len = turned(l);
    if let Some(w) = axes.water.as_mut() {
        let g = w.3.grid_n;
        w.3.grid_n = [g[1], g[2], g[0]];
    }

    for &(name, engine) in engines {
        let base = still.eval(engine);
        if case.water.is_some() {
            show(name, "alpha", error(&alpha.eval(engine), &base));
        }
        show(name, "shift", error(&shift.eval(engine), &base));
        show(name, "image", error(&image.eval(engine), &base));
        let mut r = order.eval(engine);
        let mut f = r.f.clone();
        atoms.iter().zip(&r.f).for_each(|(&i, v)| f[i] = *v);
        r.f = f;
        show(name, "order", error(&r, &base));
        let mut r = axes.eval(engine);
        // The inverse of `turned`.
        r.f.iter_mut().for_each(|v| *v = Vec3::new(v.z, v.x, v.y));
        show(name, "axes", error(&r, &base));
        let sum = base.f.iter().fold(Vec3::new(0.0, 0.0, 0.0), |a, b| a + *b);
        show(name, "sum", sum.norm_sq().sqrt() / (rms(&base.f) * (n as f64).sqrt()));
    }

    if case.water.is_none() {
        // A droplet in a large box: the atoms in a sphere, then rotated around the center.
        let center = l * 0.5;
        let big = Vec3::cube(30.0);
        let part: Vec<Vec3> = case.pos.iter().map(|r| *r - center).filter(|r| r.norm_sq() < 16.0).collect();
        let mut params = case.params;
        params.box_len = big;
        let make = |f: &dyn Fn(Vec3) -> Vec3| Case {
            name: case.name,
            pos: part.iter().map(|r| f(*r) + big * 0.5).collect(),
            vel: vec![Vec3::new(0.0, 0.0, 0.0); part.len()],
            params,
            water: None,
        };
        let (a, b) = (make(&|r| r), make(&rotated));
        for &(name, engine) in engines {
            let mut base = a.eval(engine);
            base.f.iter_mut().for_each(|v| *v = rotated(*v));
            show(name, "turn", error(&b.eval(engine), &base));
        }
    }

    for (name, engine) in [("nlist", Engine::Nlist), ("cluster-f64", Engine::F64)] {
        let (pos, vel) = case.run(engine, 40);
        let back = Case {
            pos,
            vel: vel.iter().map(|v| *v * -1.0).collect(),
            ..case.clone()
        };
        let (pos, _) = back.run(engine, 40);
        let far = |a: &Vec3, b: &Vec3| (*a - *b).min_image(l).norm_sq().sqrt();
        let moved = case
            .run(engine, 40)
            .0
            .iter()
            .zip(&case.pos)
            .map(|(a, b)| far(a, b))
            .fold(0.0, f64::max);
        show(
            name,
            "reverse",
            pos.iter().zip(&case.pos).map(|(a, b)| far(a, b)).fold(0.0, f64::max) / moved,
        );
    }

    if case.water.is_some_and(|w| w.0.spec().rigid) {
        for &(name, engine) in engines.iter().filter(|e| if case.name == "spce" { e.1 == Engine::F64 } else { e.1 != Engine::Nlist && e.1 != Engine::Mixed && e.1 != Engine::F64 }) {
            let (rotation, ions) = case.temperatures(engine, 250, 24);
            show(name, "rotation", rotation);
            if case.water.is_some_and(|w| w.2 > 0) {
                show(name, "ions", ions);
            }
        }
    }

    // The standard deviation of the total energy, with the step and with half the step, for the same time. For water, `cluster-f64`
    // has the same values as `nlist`, which is much slower.
    for &(name, engine) in engines {
        if engine == Engine::Nlist && case.water.is_some() {
            continue;
        }
        let sd = |dt: f64, every: usize| {
            let e = case.with_step(dt).energies(engine, every, 80);
            let mean = e.iter().sum::<f64>() / e.len() as f64;
            (e.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / e.len() as f64).sqrt()
        };
        show(name, "step", sd(case.params.dt, 1) / sd(0.5 * case.params.dt, 2));
    }
}

fn main() {
    let engines: Vec<(&str, Engine)> = vec![
        ("nlist", Engine::Nlist),
        ("cluster-f64", Engine::F64),
        ("cluster-f32", Engine::F32),
        ("cluster-f32-mixed", Engine::Mixed),
        #[cfg(gpu)]
        ("md_gpu", Engine::Gpu),
        #[cfg(cuda)]
        ("md_cuda", Engine::Cuda),
    ];
    std::thread::scope(|s| {
        for make in [
            &lj as &(dyn Fn() -> Case + Sync),
            &|| water("spce", WaterModel::Spce, 0, 0.002),
            &|| water("spcfw", WaterModel::Spcfw, 0, 0.0005),
            &|| water("tip4p2005-nacl", WaterModel::Tip4p2005, 16, 0.002),
        ] {
            let engines = &engines;
            s.spawn(move || examine(make(), engines));
        }
    });
}
