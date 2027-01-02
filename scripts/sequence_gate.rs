//! `ci_sequences.py` compiles this tool with the `md` library, and with the GPU libraries if there is a GPU.
//!
//! A program can call the functions of an engine in each sequence. This tool does random sequences of steps, energies and reads, and
//! examines these rules:
//!
//! - `path`: the positions at the end are the same as after all steps in one call. A read must not change the simulation.
//! - `twice`: two reads, one after the other, give the same values.
//! - `forces`: the forces and energies after a part with energies agree with `cpu-f64` (`compare` in `cli/src/engines.rs`).
//! - `step`: `step_forces` agrees with `cpu-f64`, also for PME each 2 and 4 steps.
//!
//! For a GPU, a second engine operates at the same time. Without this load, a read that does not wait for the GPU is often correct.

#[path = "../cli/src/engines.rs"]
#[allow(dead_code)]
mod engines;

use engines::{ClusterF32, ClusterF64, Engine, compare};
use md::topology::WaterModel;
use md::{ClusterSystemF32, ClusterSystemF64, Csvr, System, Vec3};
use std::sync::atomic::{AtomicBool, Ordering};

const STEPS: usize = 48;

/// A random number from 0 to `n` - 1.
fn random(state: &mut u64, n: u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    (*state >> 11) % n
}

/// The largest distance, or the root mean square difference relative to `a`.
fn rms(a: &[Vec3], b: &[Vec3], l: Vec3) -> f64 {
    (a.iter().zip(b).map(|(p, q)| (*p - *q).min_image(l).norm_sq()).sum::<f64>() / a.len() as f64).sqrt()
}

fn relative(a: &[Vec3], b: &[Vec3]) -> f64 {
    let d: f64 = a.iter().zip(b).map(|(p, q)| (*p - *q).norm_sq()).sum();
    (d / b.iter().map(|q| q.norm_sq()).sum::<f64>()).sqrt()
}

fn same(a: &[Vec3], b: &[Vec3]) -> bool {
    a.iter().zip(b).all(|(p, q)| p.x == q.x && p.y == q.y && p.z == q.z)
}

fn copy(s: &System, r: Vec<Vec3>, v: Vec<Vec3>) -> System {
    let mut new = System::from_state_without_forces(r, v, *s.params());
    match (s.topology(), s.pme_params()) {
        (Some(t), Some(pme)) => new.install_topology_and_pme(t.clone(), s.charges().to_vec(), *pme),
        (None, Some(pme)) => new.install_charges_and_pme(s.charges().to_vec(), *pme),
        _ => {}
    }
    new
}

/// One engine with its options.
fn make(name: &str, s: &System, every: usize, bath: bool) -> Box<dyn Engine> {
    let bath = bath.then(|| Csvr::for_system(s, 320.0, 0.05, 4, 100, 5).with_half_steps(0.5 * s.params().dt));
    match name {
        "cpu-f64" => {
            let mut c = ClusterSystemF64::from_system(s, 0.16, 0.10);
            c.set_pme_every(every).unwrap();
            c.set_comm_every(0);
            bath.into_iter().for_each(|b| c.set_thermostat(b));
            Box::new(ClusterF64 { system: c, threads: 2, name: "cpu-f64", old: None })
        }
        "cpu-f32" => {
            let mut c = ClusterSystemF32::from_system(s, 0.16, 0.06);
            c.set_pme_every(every).unwrap();
            c.set_comm_every(0);
            bath.into_iter().for_each(|b| c.set_thermostat(b));
            Box::new(ClusterF32 { system: c, threads: 2, name: "cpu-f32", old: None })
        }
        #[cfg(gpu)]
        "vulkan" => {
            let spv = std::path::PathBuf::from(std::env::args().nth(1).expect("the folder of the shaders is necessary"));
            let mut g = md_gpu::VulkanMdSystem::from_system_on_device(s, &spv, 0.14, 2, 50, None, 0).expect("the engine did not start");
            g.set_pme_every(every).unwrap();
            g.set_comm_every(0);
            bath.into_iter().for_each(|b| g.set_thermostat(b).unwrap());
            Box::new(engines::Vulkan { system: g, thermostat: bath.is_some() })
        }
        #[cfg(cuda)]
        "cuda" => {
            let mut g = md_cuda::CudaMdSystem::from_system_on_device(s, 0.14, 2, 50, None, 0).expect("the engine did not start");
            g.set_pme_every(every).unwrap();
            g.set_comm_every(0);
            bath.into_iter().for_each(|b| g.set_thermostat(b).unwrap());
            Box::new(engines::Cuda { system: g, thermostat: bath.is_some() })
        }
        _ => panic!("no engine {name}"),
    }
}

/// Examines one engine with some random sequences, and gives the number of errors.
fn examine(name: &str, case: &str, s: &System, every: usize, bath: bool) -> usize {
    let l = s.params().box_len;
    let (near, tol) = if name == "cpu-f64" { (1e-9, 1e-9) } else { (2e-5, 1e-4) };
    let title = format!("{name}, {case}, PME each {every} steps{}", if bath { ", csvr" } else { "" });
    let mut errors = Vec::new();
    let mut straight = make(name, s, every, bath);
    straight.metrics().unwrap();
    straight.advance(STEPS, true).unwrap();
    for seed in 1..=4u64 {
        let mut r = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        let mut e = make(name, s, every, bath);
        let (mut done, mut calls) = (0, Vec::new());
        let m = e.metrics().unwrap();
        let mut energies = Some(m);
        loop {
            for _ in 0..random(&mut r, 5) {
                match random(&mut r, 6) {
                    0 => {
                        calls.push("positions".to_string());
                        if !same(&e.positions(), &e.positions()) {
                            errors.push(format!("twice: positions after {calls:?}"));
                        }
                    }
                    1 => {
                        calls.push("velocities".to_string());
                        if !same(&e.velocities(), &e.velocities()) {
                            errors.push(format!("twice: velocities after {calls:?}"));
                        }
                    }
                    2 | 3 => {
                        // The steps with PME, after a part with energies. At other steps, these forces are not defined.
                        let Some(_) = energies else { continue };
                        calls.push("step_forces".to_string());
                        let a = e.step_forces().unwrap();
                        let state = copy(s, e.positions(), e.velocities());
                        let mut other = make("cpu-f64", &state, every, false);
                        other.metrics().unwrap();
                        let d = relative(&a, &other.step_forces().unwrap());
                        if !(d < tol) {
                            errors.push(format!("step: difference {d:.1e} after {calls:?}"));
                        }
                    }
                    4 if name.starts_with("cpu") => {
                        // The CPU engines can give the energies after each part.
                        calls.push("metrics".to_string());
                        energies = Some(e.metrics().unwrap());
                    }
                    _ => {
                        let Some(m) = energies else { continue };
                        calls.push("forces".to_string());
                        if let Err(text) = compare(s, &*e, &m, done) {
                            errors.push(format!("forces: {text} after {calls:?}"));
                        }
                    }
                }
            }
            if done == STEPS {
                break;
            }
            let n = (every * (1 + random(&mut r, 4) as usize)).min(STEPS - done);
            let energy = random(&mut r, 2) == 0;
            calls.push(format!("advance({n}, {energy})"));
            energies = e.advance(n, energy).unwrap();
            done += n;
        }
        let d = rms(&e.positions(), &straight.positions(), l);
        if !(d < near) {
            errors.push(format!("path: the distance is {d:.1e} after {calls:?}"));
        }
    }
    println!("  {title:<62} {}", if errors.is_empty() { "PASS" } else { "FAIL" });
    for text in errors.iter().take(4) {
        println!("    {}", &text[..text.len().min(700)]);
    }
    errors.len()
}

fn start(model: WaterModel, pairs: usize, dt: f64) -> System {
    let mut s = System::solution_box(model, 10, pairs, 1.0, 300.0, dt, 0.8, 7).ok().unwrap();
    let _ = s.compute_forces();
    let mut c = ClusterSystemF64::from_system(&s, 0.16, 0.10);
    c.set_thermostat(Csvr::for_system(&s, 300.0, 0.02, 4, 100, 1).with_half_steps(0.5 * dt));
    c.advance(400, 2);
    s.set_positions_and_velocities(c.positions_by_original_id(), c.velocities_by_original_id());
    s
}

fn main() {
    let salt = start(WaterModel::Tip4p2005, 12, 0.002);
    let spce = start(WaterModel::Spce, 0, 0.002);
    let soft = start(WaterModel::Spcfw, 0, 0.0005);
    let mut names = vec!["cpu-f64", "cpu-f32"];
    if cfg!(gpu) {
        names.push("vulkan");
    }
    if cfg!(cuda) {
        names.push("cuda");
    }
    let mut errors = 0;
    for name in names {
        let ready = AtomicBool::new(false);
        let stop = AtomicBool::new(false);
        std::thread::scope(|scope| {
            if name == "vulkan" || name == "cuda" {
                // The load for the GPU.
                scope.spawn(|| {
                    let mut load = make(name, &spce, 1, false);
                    while !stop.load(Ordering::Relaxed) {
                        load.advance(200, false).unwrap();
                        ready.store(true, Ordering::Relaxed);
                    }
                });
                while !ready.load(Ordering::Relaxed) {
                    std::thread::yield_now();
                }
            }
            for (case, s) in [("SPC/E", &spce), ("TIP4P/2005 and ions", &salt), ("SPC/Fw", &soft)] {
                for every in [1, 2, 4] {
                    errors += examine(name, case, s, every, every == 2);
                }
            }
            stop.store(true, Ordering::Relaxed);
        });
    }
    if errors > 0 {
        eprintln!("{errors} errors");
        std::process::exit(1);
    }
    println!("  Sequences of calls: OK");
}
