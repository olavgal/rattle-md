//! `ci_nist_gate.py` compiles this tool with the `md` library (and `md_gpu` with `--cfg gpu`).
//!
//! It calculates the energy and the virial of the sample configurations of the NIST Standard Reference Simulation Website with each engine.
//! Usage: `nist_gate SPV lj CUTOFF FILE` or `nist_gate SPV spce CUTOFF FILE`. Each output line is `ENGINE ENERGY VIRIAL`.

use md::topology::WaterModel;
use md::units::{Energy, Length, Mass, Time};
use md::{ClusterSystemF32, ClusterSystemF64, PmeParams, SimParams, StepMetrics, System, Vec3};

/// The values of NIST for SPC/E: the constants are from CODATA 2010, and the energies in kJ/mol.
const SIGMA: f64 = 0.316555789;
const EPSILON: f64 = 78.19743111 * R;
const R: f64 = 1.3806488e-23 * 6.02214129e23 / 1000.0;
/// `e^2 N_A / (4 pi epsilon_0)` in kJ nm / mol.
const COULOMB: f64 = 1.602176565e-19 * 1.602176565e-19 * 6.02214129e23 / (4.0 * std::f64::consts::PI * 8.854187817e-12) * 1.0e6;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let water = match args[2].as_str() {
        "spce" => true,
        "lj" => false,
        other => panic!("{other} is not `lj` or `spce`"),
    };
    let cutoff: f64 = args[3].parse().expect("the cutoff is not a number");
    let text = std::fs::read_to_string(&args[4]).expect("the file is not readable");
    let mut lines = text.lines();
    let numbers = |line: &str| -> Vec<f64> { line.split_whitespace().filter_map(|x| x.parse().ok()).collect() };
    // The files for water have the unit angstrom.
    let unit = if water { 0.1 } else { 1.0 };
    let side = numbers(lines.next().unwrap());
    let side = Vec3::new(side[0], side[1], side[2]) * unit;
    let count = numbers(lines.next().unwrap())[0] as usize;
    let atoms = if water { 3 * count } else { count };
    let pos: Vec<Vec3> = lines.take(atoms).map(|l| numbers(l)).map(|r| (Vec3::new(r[1], r[2], r[3]) * unit).wrap_box(side)).collect();
    assert!(pos.len() == atoms, "the file is too short");

    let (sigma, epsilon) = if water { (SIGMA, EPSILON) } else { (1.0, 1.0) };
    let params = SimParams::new(Time(0.001), side, Length(cutoff), Length(sigma), Energy(epsilon), Mass(1.0)).ok().expect("the parameters are not correct");
    let rest = vec![Vec3::new(0.0, 0.0, 0.0); atoms];
    let mut system = System::from_state_without_forces(pos.clone(), rest, params);
    if water {
        let (mut topo, q) = WaterModel::Spce.build_topology(count, cutoff);
        topo.set_lj_pair(0, 0, SIGMA, EPSILON, cutoff);
        let alpha = 5.6 / side.x.min(side.y).min(side.z);
        system.install_topology_and_pme(topo, q, PmeParams::new(alpha, [96; 3], COULOMB));
    }

    // The energy of our potential is zero at the cutoff, that of NIST is not. The difference is the same for each pair.
    let sites: Vec<Vec3> = pos.iter().step_by(if water { 3 } else { 1 }).copied().collect();
    let mut pairs = 0usize;
    for i in 0..sites.len() {
        for j in 0..i {
            pairs += ((sites[i] - sites[j]).min_image(side).norm_sq() < cutoff * cutoff) as usize;
        }
    }
    let s6 = (sigma / cutoff).powi(6);
    let shift = pairs as f64 * 4.0 * epsilon * (s6 * s6 - s6);
    let scale = if water { R } else { 1.0 };
    let show = |name: &str, u: f64, w: f64| println!("{name} {:.9e} {:.9e}", (u + shift) / scale, w / scale);
    let of = |name: &str, m: StepMetrics| show(name, m.potential_energy, m.virial);

    let (u, w) = system.compute_forces();
    show("nlist", u, w + system.constraint_virial());
    let (outer, inner) = if water { (0.16, 0.06) } else { (0.6, 0.2) };
    of("cluster-f64", ClusterSystemF64::from_system(&system, outer, inner).metrics());
    of("cluster-f32", ClusterSystemF32::from_system(&system, outer, inner).metrics());
    #[cfg(gpu)]
    {
        let spv = std::path::PathBuf::from(&args[1]);
        let skin = if water { 0.05 } else { 0.2 };
        match md_gpu::VulkanMdSystem::from_system_on_device(&system, &spv, skin, 1, 50, None, 0) {
            Ok(mut gpu) => of("md_gpu", gpu.evaluate_forces_and_metrics(false).expect("the GPU engine stopped")),
            Err(e) => eprintln!("md_gpu: {e}"),
        }
    }
}
