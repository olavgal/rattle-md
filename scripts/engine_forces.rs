//! `ci_lammps_gate.py` compiles this tool with the `md` library. It compares the forces of each engine with reference forces.
//!
//! The dump files of `md_sim` hold the forces of the scalar engine. This tool gets the forces of the SIMD kernels from
//! the velocities: the atoms start at rest, and the time step is so small that the positions keep their bits.
//! Then the velocity after `STEPS` steps is `STEPS * dt * force / mass`.

use md::{ClusterSystemF32, ClusterSystemF64, SimParams, System, Vec3};
use md::units::{Energy, Length, Mass, Time};

const STEPS: usize = 100;

fn rows(path: &str) -> Vec<Vec<f64>> {
    let text = std::fs::read_to_string(path).expect("the file is not readable");
    text.lines().map(|l| l.split_whitespace().map(|x| x.parse().expect("a value is not a number")).collect()).collect()
}

/// Relative root mean square difference.
fn rel(a: &[Vec3], b: &[Vec3]) -> f64 {
    let d: f64 = a.iter().zip(b).map(|(p, q)| (*p - *q).norm_sq()).sum();
    (d / b.iter().map(|q| q.norm_sq()).sum::<f64>()).sqrt()
}

/// Usage: `engine_forces lj-cut|lj-spline STATE FORCES`. Each row of `FORCES` has three values.
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let state = rows(&args[2]);
    let reference: Vec<Vec3> = rows(&args[3]).iter().map(|r| Vec3::new(r[0], r[1], r[2])).collect();
    let mut h = state[0].clone();
    // A box that is not a cube has three lengths, thus 12 columns.
    let side = if h.len() >= 12 { Vec3::new(h[1], h[2], h[3]) } else { Vec3::cube(h[1]) };
    if h.len() >= 12 {
        h.drain(2..4);
    }
    let pos: Vec<Vec3> = state[1..].iter().map(|r| Vec3::new(r[0], r[1], r[2])).collect();
    assert!(pos.len() == h[0] as usize && reference.len() == pos.len());
    let dt = 1.0e-12;
    let params = match args[1].as_str() {
        "lj-spline" => SimParams::lj_spline(Time(dt), side, Length(h[4]), Energy(h[5]), Mass(h[6])),
        _ => SimParams::new(Time(dt), side, Length(h[2]), Length(h[4]), Energy(h[5]), Mass(h[6])),
    }
    .ok()
    .expect("the parameters are not correct");
    let rest = vec![Vec3::new(0.0, 0.0, 0.0); pos.len()];
    let start = System::from_state_without_forces(pos.clone(), rest.clone(), params);
    let force = |v: Vec<Vec3>| -> Vec<Vec3> { v.iter().map(|v| *v * (params.mass / (dt * STEPS as f64))).collect() };

    let mut scalar = System::from_state(pos, rest, params);
    println!("nlist {:.3e}", rel(scalar.forces(), &reference));
    println!("energy {:.17e}", scalar.compute_forces().0);
    for threads in [1, 3] {
        let mut c = ClusterSystemF64::from_system(&start, 0.6, 0.2);
        let _ = if threads == 1 { c.run_nve(STEPS) } else { c.run_nve_parallel(STEPS, threads) };
        println!("cluster-f64/{threads} {:.3e}", rel(&force(c.velocities_by_original_id()), &reference));
        let mut c = ClusterSystemF32::from_system(&start, 0.6, 0.2);
        let _ = if threads == 1 { c.run_nve(STEPS) } else { c.run_nve_parallel(STEPS, threads) };
        println!("cluster-f32/{threads} {:.3e}", rel(&force(c.velocities_by_original_id()), &reference));
    }
}
