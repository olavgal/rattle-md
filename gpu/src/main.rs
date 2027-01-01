//! The `md_gpu` CLI executable operates the molecular dynamics engine on a Vulkan GPU.

use md::units::{Energy, Length, Mass, Time};
use md::{
    AnalysisConfig, ClusterSystemF32, ClusterSystemF64, Csvr, DEFAULT_FOURIER_SPACING_NM,
    DEFAULT_PME_RTOL, Integrator, KE_KJ_NM_MOL_E2, PairWork, PmeParams, Prepared, Recorder,
    SimParams, StepMetrics, System, TWO_STAGE_MIN_ERROR_LAMBDA, Vec3, WaterModel,
    alternating_charges, box_label, next_stop, parse_box, parse_grid, parse_state_header,
    select_water_charges, state_file,
};
use md_gpu::{GpuProfile, VulkanMdSystem};
use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::sync::{Mutex, mpsc};
use std::time::Instant;

/// The longest time between two PME steps for water. With 12 fs, the energy of rigid water increases.
const MAX_PME_INTERVAL_PS: f64 = 0.0085;

struct Config {
    water: Option<WaterModel>,
    ion_pairs: usize,
    dump_final: Option<String>,
    molecules_side: usize,
    cells: usize,
    density: f64,
    density_set: bool,
    temperature: f64,
    temp_set: bool,
    dt: f64,
    dt_set: bool,
    cutoff: f64,
    cutoff_set: bool,
    lj_spline: bool,
    equil_steps: usize,
    prod_steps: usize,
    tau: f64,
    tau_set: bool,
    print_every: usize,
    load_state: Option<String>,
    spv_dir: PathBuf,
    skin: f64,
    skin_set: bool,
    nstlist: usize,
    list_move: f64,
    check_list: usize,
    batch_steps: usize,
    seed: u64,
    charge: f64,
    coulomb_const: f64,
    coulomb_const_set: bool,
    pme_alpha: Option<f64>,
    pme_grid: Option<[usize; 3]>,
    /// The lengths of the box, or zero for a length that stays the same.
    box_len: Option<Vec3>,
    pme_rtol: f64,
    gpu_index: Option<usize>,
    validate: bool,
    profile: bool,
    profile_split: bool,
    state_charges: bool,
    comm_every: usize,
    csvr: bool,
    analysis: AnalysisConfig,
    // The pair sums of the analysis in the GPU, in `f32`.
    analysis_gpu: bool,
    reverse_velocities: bool,
    tau_t: Option<f64>,
    tcouple_every: usize,
    two_stage: bool,
    lambda: f64,
    pme_every: usize,
}

impl Config {
    fn defaults() -> Config {
        Config {
            water: None,
            ion_pairs: 0,
            dump_final: None,
            molecules_side: 8,
            cells: 10,
            density: 0.7,
            density_set: false,
            temperature: 2.0,
            temp_set: false,
            dt: 0.005,
            dt_set: false,
            cutoff: 2.5,
            cutoff_set: false,
            lj_spline: false,
            equil_steps: 50,
            prod_steps: 1000,
            tau: 0.5,
            tau_set: false,
            print_every: 1000,
            load_state: None,
            spv_dir: PathBuf::from("/tmp/rattle-md-bench/spv"),
            skin: 0.45,
            skin_set: false,
            nstlist: 0,
            list_move: 1.0,
            check_list: 0,
            batch_steps: 50,
            seed: 42,
            charge: 0.0,
            coulomb_const: 1.0,
            coulomb_const_set: false,
            pme_alpha: None,
            pme_grid: None,
            box_len: None,
            pme_rtol: DEFAULT_PME_RTOL,
            gpu_index: None,
            validate: false,
            profile: false,
            profile_split: false,
            state_charges: false,
            comm_every: 100,
            csvr: false,
            analysis: AnalysisConfig::new(),
            analysis_gpu: false,
            reverse_velocities: false,
            tau_t: None,
            tcouple_every: 10,
            two_stage: false,
            lambda: TWO_STAGE_MIN_ERROR_LAMBDA,
            pme_every: 1,
        }
    }
}

fn load_state_file(
    path: &str,
    dt_override: Option<f64>,
    scalar_forces: bool,
) -> Result<(System, Vec<f64>), String> {
    let text = fs::read_to_string(path).map_err(|e| e.to_string())?;
    let mut lines = text.lines().filter(|l| !l.trim().is_empty());
    let header = lines.next().ok_or("empty state file")?;
    let (n, params) = parse_state_header(header, dt_override)?;

    let mut pos = Vec::with_capacity(n);
    let mut vel = Vec::with_capacity(n);
    let mut charges = Vec::with_capacity(n);
    for line in lines {
        let c: Vec<&str> = line.split_whitespace().collect();
        if c.len() < 6 {
            return Err("short atom row".to_string());
        }
        let px: f64 = c[0].parse().map_err(|_| "bad px")?;
        let py: f64 = c[1].parse().map_err(|_| "bad py")?;
        let pz: f64 = c[2].parse().map_err(|_| "bad pz")?;
        let vx: f64 = c[3].parse().map_err(|_| "bad vx")?;
        let vy: f64 = c[4].parse().map_err(|_| "bad vy")?;
        let vz: f64 = c[5].parse().map_err(|_| "bad vz")?;
        let q: f64 = if c.len() >= 10 {
            c[9].parse().unwrap_or(0.0)
        } else {
            0.0
        };
        pos.push(Vec3::new(px, py, pz));
        vel.push(Vec3::new(vx, vy, vz));
        charges.push(q);
    }
    if pos.len() != n {
        return Err(format!("expected {n} atoms, got {}", pos.len()));
    }
    let sys = if scalar_forces {
        System::from_state(pos, vel, params)
    } else {
        System::from_state_without_forces(pos, vel, params)
    };
    Ok((sys, charges))
}

fn parse_args() -> Result<Config, String> {
    let args: Vec<String> = std::env::args().collect();
    let mut cfg = Config::defaults();
    let mut i = 1;
    while i < args.len() {
        let flag = args[i].as_str();
        if flag == "--validate" {
            cfg.validate = true;
            i += 1;
            continue;
        }
        if flag == "--profile" {
            cfg.profile = true;
            i += 1;
            continue;
        }
        if flag == "--profile-split" {
            cfg.profile = true;
            cfg.profile_split = true;
            i += 1;
            continue;
        }
        if flag == "--reverse-velocities" {
            cfg.reverse_velocities = true;
            i += 1;
            continue;
        }
        if cfg.analysis.set_switch(flag) {
            i += 1;
            continue;
        }
        if flag == "--state-charges" {
            cfg.state_charges = true;
            i += 1;
            continue;
        }
        if i + 1 >= args.len() {
            return Err(format!("missing value for {flag}"));
        }
        let val = args[i + 1].as_str();
        if cfg.analysis.set_option(flag, val)? {
            i += 2;
            continue;
        }
        match flag {
            "--dump-final" => cfg.dump_final = Some(val.to_string()),
            "--nacl" => cfg.ion_pairs = val.parse().map_err(|_| "bad --nacl")?,
            "--water" => {
                cfg.water = Some(
                    WaterModel::from_name(val).ok_or_else(|| format!("unknown --water: {val}"))?,
                )
            }
            "--molecules-side" => {
                cfg.molecules_side = val.parse().map_err(|_| "bad --molecules-side")?
            }
            "--cells" => cfg.cells = val.parse().map_err(|_| "bad --cells")?,
            "--density" => {
                cfg.density = val.parse().map_err(|_| "bad --density")?;
                cfg.density_set = true;
            }
            "--temp" => {
                cfg.temperature = val.parse().map_err(|_| "bad --temp")?;
                cfg.temp_set = true;
            }
            "--dt" => {
                cfg.dt = val.parse().map_err(|_| "bad --dt")?;
                cfg.dt_set = true;
            }
            "--potential" => {
                cfg.lj_spline = match val {
                    "lj-cut" => false,
                    "lj-spline" => true,
                    other => return Err(format!("unknown --potential: {other}")),
                };
            }
            "--cutoff" => {
                cfg.cutoff = val.parse().map_err(|_| "bad --cutoff")?;
                cfg.cutoff_set = true;
            }
            "--equil" => cfg.equil_steps = val.parse().map_err(|_| "bad --equil")?,
            "--steps" => cfg.prod_steps = val.parse().map_err(|_| "bad --steps")?,
            "--tau" => {
                cfg.tau = val.parse().map_err(|_| "bad --tau")?;
                cfg.tau_set = true;
            }
            "--print-every" => cfg.print_every = val.parse().map_err(|_| "bad --print-every")?,
            "--comm-every" => cfg.comm_every = val.parse().map_err(|_| "bad --comm-every")?,
            "--thermostat" => {
                cfg.csvr = match val {
                    "none" => false,
                    "csvr" => true,
                    other => return Err(format!("unknown --thermostat: {other}")),
                };
            }
            "--integrator" => {
                cfg.two_stage = match val {
                    "velocity-verlet" => false,
                    "two-stage" => true,
                    other => return Err(format!("unknown --integrator: {other}")),
                };
            }
            "--lambda" => cfg.lambda = val.parse().map_err(|_| "bad --lambda")?,
            "--pme-every" => cfg.pme_every = val.parse().map_err(|_| "bad --pme-every")?,
            "--tau-t" => cfg.tau_t = Some(val.parse().map_err(|_| "bad --tau-t".to_string())?),
            "--tcouple-every" => {
                cfg.tcouple_every = val.parse().map_err(|_| "bad --tcouple-every".to_string())?
            }
            "--load-state" => cfg.load_state = Some(val.to_string()),
            "--spv-dir" => cfg.spv_dir = PathBuf::from(val),
            "--analysis-pairs" => {
                cfg.analysis_gpu = match val {
                    "gpu" => true,
                    "cpu" => false,
                    other => return Err(format!("unknown --analysis-pairs: {other}")),
                }
            }
            "--skin" => {
                cfg.skin = val.parse().map_err(|_| "bad --skin")?;
                cfg.skin_set = true;
            }
            "--check-list" => cfg.check_list = val.parse().map_err(|_| "bad --check-list")?,
            "--list-move" => {
                cfg.list_move = val.parse().map_err(|_| "bad --list-move")?;
                if !(1.0..=10.0).contains(&cfg.list_move) {
                    return Err("--list-move must be from 1 to 10".to_string());
                }
            }
            "--nstlist" => cfg.nstlist = val.parse().map_err(|_| "bad --nstlist")?,
            "--batch" => cfg.batch_steps = val.parse().map_err(|_| "bad --batch")?,
            "--seed" => cfg.seed = val.parse().map_err(|_| "bad --seed")?,
            "--charge" => cfg.charge = val.parse().map_err(|_| "bad --charge")?,
            "--coulomb-const" => {
                cfg.coulomb_const = val.parse().map_err(|_| "bad --coulomb-const")?;
                cfg.coulomb_const_set = true;
            }
            "--pme-alpha" => cfg.pme_alpha = Some(val.parse().map_err(|_| "bad --pme-alpha")?),
            "--pme-grid" => cfg.pme_grid = Some(parse_grid(&val)?),
            "--box" => cfg.box_len = Some(parse_box(&val)?),
            "--pme-rtol" => cfg.pme_rtol = val.parse().map_err(|_| "bad --pme-rtol")?,
            "--gpu-index" => cfg.gpu_index = Some(val.parse().map_err(|_| "bad --gpu-index")?),
            other => return Err(format!("unknown option: {other}")),
        }
        i += 2;
    }
    if cfg.lj_spline && (cfg.water.is_some() || cfg.charge != 0.0 || cfg.cutoff_set) {
        return Err(
            "--potential lj-spline is not possible with --water, --charge or --cutoff".to_string(),
        );
    }
    if cfg.ion_pairs > 0 && !matches!(cfg.water, Some(WaterModel::Tip4p2005)) {
        return Err("--nacl needs --water tip4p2005".to_string());
    }
    if let Some(model) = cfg.water {
        let spec = model.spec();
        if !cfg.density_set {
            cfg.density = 0.997;
        }
        if !cfg.temp_set {
            cfg.temperature = 300.0;
        }
        if !cfg.cutoff_set {
            cfg.cutoff = 1.0;
        }
        if !cfg.dt_set {
            cfg.dt = if spec.rigid { 0.002 } else { 0.0005 };
        }
        if !cfg.tau_set {
            cfg.tau = 0.1;
        }
        if !cfg.skin_set {
            cfg.skin = if spec.rigid { 0.08 } else { 0.045 };
        }
        if !cfg.coulomb_const_set {
            cfg.coulomb_const = KE_KJ_NM_MOL_E2;
        }
    }
    if cfg.print_every == 0 {
        cfg.print_every = 1;
    }
    if cfg.pme_every == 0 {
        return Err("--pme-every must be at least 1".to_string());
    }
    if cfg.pme_every > 1 {
        if cfg.water.is_none() && cfg.charge == 0.0 && !cfg.state_charges {
            return Err("--pme-every > 1 needs --water or --charge".to_string());
        }
        if cfg.two_stage && !cfg.pme_every.is_multiple_of(2) {
            return Err(format!(
                "--integrator two-stage with --pme-every > 1 needs an even --pme-every: {}",
                cfg.pme_every
            ));
        }
        // Between two PME steps, the velocities contain the PME force for a longer time than the other forces. Thus the energies
        // are correct only at the PME steps.
        let steps = if cfg.two_stage {
            cfg.pme_every / 2
        } else {
            cfg.pme_every
        };
        let coupling = if cfg.csvr { cfg.tcouple_every } else { 0 };
        for (name, value) in [
            ("--steps", cfg.prod_steps),
            ("--print-every", cfg.print_every),
            ("--sample-every", cfg.analysis.sample_every),
            ("--tcouple-every", coupling),
        ] {
            if !value.is_multiple_of(steps) {
                return Err(format!(
                    "{name} {value} is not a multiple of {steps}, the number of steps between two calculations of PME"
                ));
            }
        }
        let interval = cfg.dt * (steps as f64);
        if cfg.water.is_some() && interval > MAX_PME_INTERVAL_PS {
            return Err(format!(
                "PME each {:.1} fs is not stable for water (limit {:.1} fs)",
                1000.0 * interval,
                1000.0 * MAX_PME_INTERVAL_PS
            ));
        }
    }
    if cfg.csvr
        && !(cfg.tcouple_every > 0
            && cfg.temperature > 0.0
            && cfg.tau_t.is_none_or(|t| t.is_finite() && t > 0.0))
    {
        return Err(
            "--thermostat csvr needs --temp, --tau-t and --tcouple-every above zero".to_string(),
        );
    }
    Ok(cfg)
}

/// Stops the simulation if the energy is not a number, or if the temperature is more than `1e7`. No usual simulation has this
/// temperature, in LJ units or in K.
fn stop_if_unstable(step: usize, m: StepMetrics) {
    if !m.total_energy.is_finite() || m.temperature > 1.0e7 {
        eprintln!(
            "step {step}: the simulation is not stable (energy {}). Use a smaller --dt, or a start state without atoms that touch",
            m.total_energy
        );
        std::process::exit(1);
    }
}

/// `t_full` is the temperature from the velocities at the full step. The values of `m` come from the two adjacent half steps, as in GROMACS `md`.
fn print_row(
    phase: &str,
    step: usize,
    time: f64,
    m: StepMetrics,
    p_norm: f64,
    t_full: f64,
    extra: &[f64],
) {
    print!(
        "{phase:<5} {step:>6} {time:>8.3} {ke:>13.6} {pe:>13.6} {etot:>13.6} {temp:>9.5} {press:>10.5} {p:>10.2e} {t_full:>10.5}",
        ke = m.kinetic_energy,
        pe = m.potential_energy,
        etot = m.total_energy,
        temp = m.temperature,
        press = m.pressure,
        p = p_norm,
    );
    for x in extra {
        print!(" {x:>13.6}");
    }
    println!();
    stop_if_unstable(step, m);
}

/// `pair_params` gives the parameters for `--potential` and, for Lennard-Jones atoms, for `--cutoff`.
/// It gives `None` when the system has the correct parameters.
fn pair_params(cfg: &Config, p: &SimParams) -> Result<Option<SimParams>, String> {
    let params = if cfg.lj_spline {
        SimParams::lj_spline(
            Time(p.dt),
            p.box_len,
            Length(p.sigma),
            Energy(p.epsilon),
            Mass(p.mass),
        )
    } else if cfg.water.is_none() && cfg.cutoff_set {
        SimParams::new(
            Time(p.dt),
            p.box_len,
            Length(cfg.cutoff),
            Length(p.sigma),
            Energy(p.epsilon),
            Mass(p.mass),
        )
    } else {
        return Ok(None);
    };
    params.map(Some).map_err(|e| e.describe().to_string())
}

/// The last columns of a log row: `Q_bath` and `E_tot - Q_bath` with a thermostat, and the pressure tensor.
fn extra_columns(e_tot: f64, q_bath: Option<f64>, tensor: Option<[f64; 3]>) -> Vec<f64> {
    let bath = q_bath.map(|q| [q, e_tot - q]);
    bath.iter()
        .flatten()
        .chain(tensor.iter().flatten())
        .copied()
        .collect()
}

/// Gives the value, or writes the error and stops `md_gpu`.
fn or_exit<T>(r: Result<T, String>) -> T {
    r.unwrap_or_else(|e| {
        eprintln!("error: {e}");
        std::process::exit(1);
    })
}

/// A copy of the state at the step `done`, for a sample or a frame of the trajectory.
struct Shot {
    done: usize,
    pos: Vec<Vec3>,
    vel: Vec<Vec3>,
    // The forces, and possibly the pair sums from the GPU.
    work: Option<PairWork>,
    // The first part of the sample, if the GPU calculated the pairs.
    first: Option<Prepared>,
}

/// Copies the state of the step `done`, if there is work. With `on_gpu`, the GPU also calculates the pair sums of a sample.
/// `every` has the intervals of the samples and of the frames. It does not use the lock, which the analysis can have at this time.
fn take_shot(
    rec: &Mutex<Recorder>,
    every: [usize; 2],
    done: usize,
    gpu: &VulkanMdSystem,
    on_gpu: bool,
) -> Option<Shot> {
    let [sample, frame] = every.map(|n| n > 0 && done % n == 0);
    let frame = frame && done > 0;
    if !sample && !frame {
        return None;
    }
    let start = Instant::now();
    let (pos, vel) = (gpu.positions(), gpu.velocities());
    let mut shot = Shot {
        done,
        pos,
        vel,
        work: None,
        first: None,
    };
    if sample && on_gpu {
        let mut rec = rec.lock().unwrap();
        shot.first = rec.prepare(&shot.pos, &shot.vel);
        let frame = shot.first.as_ref().and_then(|p| p.frame());
        shot.work = frame.map(|fr| or_exit(gpu.analysis_pairs(fr)));
        rec.add_seconds(start.elapsed().as_secs_f64());
    } else if sample {
        shot.work = Some(PairWork {
            sums: None,
            forces: gpu.forces(),
        });
    }
    Some(shot)
}

/// Writes the frame and calculates the sample. The result is `true` if the simulation must stop.
fn record(rec: &mut Recorder, shot: Shot) -> bool {
    let start = Instant::now();
    let Shot {
        done,
        pos,
        vel,
        work,
        first,
    } = shot;
    let [sample, frame] = rec.due(done);
    if let (true, Some(path)) = (frame, rec.traj()) {
        let bytes = rec.frame(&pos, &vel);
        let file = fs::OpenOptions::new().append(true).open(path);
        or_exit(
            file.and_then(|mut f| f.write_all(&bytes))
                .map_err(|e| format!("--traj '{path}': {e}")),
        );
    }
    let mut stop = false;
    if let (true, Some(first)) = (sample, first.or_else(|| rec.prepare(&pos, &vel))) {
        stop = rec.complete(done, &pos, &vel, first, work);
    }
    rec.add_seconds(start.elapsed().as_secs_f64());
    stop
}

/// The diagonal of the pressure tensor for a row of the log.
fn log_tensor(rec: &Mutex<Recorder>, gpu: &VulkanMdSystem, on_gpu: bool) -> Option<[f64; 3]> {
    let mut rec = rec.lock().unwrap();
    let work = rec
        .tensor_frame()
        .filter(|_| on_gpu)
        .map(|fr| or_exit(gpu.analysis_pairs(&fr)));
    rec.log_tensor_with(&gpu.positions(), &gpu.velocities(), work)
}

/// Makes the `Recorder` and an empty trajectory.
fn start_recorder(
    cfg: &AnalysisConfig,
    system: &System,
    threads: usize,
    print_every: usize,
) -> Recorder {
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    let rec = or_exit(Recorder::new(
        cfg,
        system,
        if threads == 0 { cores } else { threads },
        print_every,
    ));
    if let Some(path) = rec.traj() {
        or_exit(fs::write(path, []).map_err(|e| format!("--traj '{path}': {e}")));
    }
    rec
}

/// Writes the files of the analysis and the summary.
fn finish_recorder(rec: &Recorder) {
    let (summary, files) = rec.finish();
    for (path, contents) in files {
        or_exit(fs::write(&path, contents).map_err(|e| format!("write '{path}': {e}")));
    }
    print!("{summary}");
}

fn main() {
    let mut cfg = match parse_args() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(2);
        }
    };

    let dt_override = if cfg.dt_set { Some(cfg.dt) } else { None };
    // The GPU calculates all forces. The scalar system calculates forces only for the CPU equilibration
    // (`--equil`). Without equilibration, the scalar system does not calculate forces and does not
    // assemble its neighbor list. This decreases the maximum memory of `md_gpu`.
    let scalar_forces = cfg.equil_steps > 0;
    let (mut system, loaded_charges) = match &cfg.load_state {
        Some(path) => load_state_file(path, dt_override, scalar_forces).unwrap_or_else(|e| {
            eprintln!("failed to load state '{path}': {e}");
            std::process::exit(1);
        }),
        None => match cfg.water {
            Some(model) => {
                let s = System::solution_box(
                    model,
                    cfg.molecules_side,
                    cfg.ion_pairs,
                    cfg.density,
                    cfg.temperature,
                    cfg.dt,
                    cfg.cutoff,
                    cfg.seed,
                )
                .unwrap_or_else(|e| {
                    eprintln!("water_box error: {}", e.describe());
                    std::process::exit(1);
                });
                let q = s.charges().to_vec();
                (s, q)
            }
            None => {
                let s =
                    System::fcc_lattice(cfg.cells, cfg.density, cfg.temperature, cfg.dt, cfg.seed)
                        .unwrap_or_else(|e| {
                            eprintln!("fcc_lattice error: {}", e.describe());
                            std::process::exit(1);
                        });
                (s, Vec::new())
            }
        },
    };

    if let Some(l) = cfg.box_len {
        let sites = cfg.water.map_or(1, |w| w.spec().sites());
        let n_mol = system.len().saturating_sub(2 * cfg.ion_pairs) / sites;
        if system.enlarge_box(l, sites, n_mol).is_err() {
            eprintln!(
                "error: each side of --box must be zero or not less than the side of the box ({})",
                box_label(system.params().box_len)
            );
            std::process::exit(1);
        }
        if scalar_forces {
            let _ = system.compute_forces();
        }
    }

    let has_charges = loaded_charges.iter().any(|&q| q != 0.0);
    match pair_params(&cfg, system.params()) {
        Ok(Some(params)) => {
            if params.spline.is_some() && has_charges {
                eprintln!("error: --potential lj-spline is not possible with charges");
                std::process::exit(1);
            }
            system.set_pair_params(params);
            if scalar_forces {
                let _ = system.compute_forces();
            }
        }
        Ok(None) => {}
        Err(err) => {
            eprintln!("invalid pair potential: {err}");
            std::process::exit(1);
        }
    }

    if let Some(model) = cfg.water {
        let p = *system.params();
        let mut pme = PmeParams::auto_spacing(
            p.box_len,
            p.cutoff,
            cfg.pme_rtol,
            cfg.coulomb_const,
            DEFAULT_FOURIER_SPACING_NM,
        );
        if let Some(a) = cfg.pme_alpha {
            pme = PmeParams::new(a, pme.grid_n, cfg.coulomb_const);
        }
        if let Some(g) = cfg.pme_grid {
            pme = PmeParams::new(pme.alpha, g, cfg.coulomb_const);
        }
        if system.topology().is_none() {
            let sites = model.spec().sites();
            if system.len() < 2 * cfg.ion_pairs || (system.len() - 2 * cfg.ion_pairs) % sites != 0 {
                eprintln!(
                    "error: the number of atoms is not correct for this water model and number of ions"
                );
                std::process::exit(1);
            }
            let n_mol = (system.len() - 2 * cfg.ion_pairs) / sites;
            let (topo, q_def) = model.build_solution(n_mol, cfg.ion_pairs, p.cutoff);
            let q_state = if loaded_charges.iter().any(|&v| v != 0.0) {
                Some(loaded_charges)
            } else {
                None
            };
            let q = select_water_charges(q_def, q_state, cfg.state_charges).unwrap_or_else(|e| {
                eprintln!("error: {e}");
                std::process::exit(1);
            });
            if scalar_forces {
                system.set_topology_and_pme(topo, q, pme);
            } else {
                system.install_topology_and_pme(topo, q, pme);
            }
        } else if cfg.pme_alpha.is_some() || cfg.pme_grid.is_some() || cfg.box_len.is_some() {
            let q = system.charges().to_vec();
            let topo = system.topology().unwrap().clone();
            if scalar_forces {
                system.set_topology_and_pme(topo, q, pme);
            } else {
                system.install_topology_and_pme(topo, q, pme);
            }
        }
    } else {
        let has_loaded_q = loaded_charges.iter().any(|&q| q != 0.0);
        if cfg.charge != 0.0 || has_loaded_q {
            let p = *system.params();
            let q = if has_loaded_q {
                loaded_charges
            } else {
                alternating_charges(system.len(), cfg.charge)
            };
            let mut pme = PmeParams::auto(p.box_len, p.cutoff, cfg.pme_rtol, cfg.coulomb_const);
            if let Some(a) = cfg.pme_alpha {
                pme = PmeParams::new(a, pme.grid_n, cfg.coulomb_const);
            }
            if let Some(g) = cfg.pme_grid {
                pme = PmeParams::new(pme.alpha, g, cfg.coulomb_const);
            }
            if scalar_forces {
                system.set_charges_and_pme(q, pme);
            } else {
                system.install_charges_and_pme(q, pme);
            }
        }
    }

    if cfg.reverse_velocities {
        system.scale_velocities(-1.0);
    }
    for _ in 0..cfg.equil_steps {
        let _ = system.step_velocity_verlet();
        system.apply_berendsen_thermostat(cfg.temperature, cfg.tau);
    }

    let (cpu_pe0, cpu_vir0, cpu_f0) = if cfg.validate {
        let (pe, vir) = system.compute_forces();
        (
            pe,
            vir + system.constraint_virial(),
            system.forces().to_vec(),
        )
    } else {
        (0.0, 0.0, Vec::new())
    };

    // Default list values: the best times on an RTX 5070. In a small system, a list check uses a large part of the step time.
    // Thus a small system has a larger `skin` and more steps between two checks.
    let small = system.len() / cfg.water.map_or(1, |w| w.spec().sites()) <= 4000;
    if !cfg.skin_set && small {
        cfg.skin *= 1.4;
    }
    if cfg.nstlist == 0 {
        cfg.nstlist = match cfg.water {
            Some(w) if w.spec().rigid => 1 + small as usize,
            _ => 2 + 2 * small as usize,
        };
    }

    if cfg.two_stage {
        cfg.analysis.half_step = false;
    }

    let rec = start_recorder(&cfg.analysis, &system, 0, cfg.print_every);
    let sums = rec
        .bins()
        .map_or(0, |fr| VulkanMdSystem::analysis_sums(&fr));
    let mut gpu = VulkanMdSystem::from_system_on_device(
        &system,
        &cfg.spv_dir,
        cfg.skin,
        cfg.nstlist,
        cfg.batch_steps,
        cfg.gpu_index,
        sums,
    )
    .unwrap_or_else(|e| {
        eprintln!("Vulkan GPU init failed: {e}");
        std::process::exit(1);
    });
    if cfg.two_stage {
        or_exit(gpu.set_integrator(Integrator::TwoStage { lambda: cfg.lambda }));
    }
    if cfg.pme_every > 1 {
        or_exit(gpu.set_pme_every(cfg.pme_every));
    }

    let p = *system.params();
    let mem_mode = if gpu.is_discrete() {
        "discrete-VRAM"
    } else {
        "unified-zero-copy"
    };
    println!(
        "# Vulkan GPU MD ({}, {}) | N={} L={} rc={:.3} dt={} skin={:.3} nstlist={} batch={}",
        gpu.device_name(),
        mem_mode,
        system.len(),
        box_label(p.box_len),
        p.cutoff,
        p.dt,
        cfg.skin,
        cfg.nstlist,
        cfg.batch_steps
    );

    let m0 = gpu.metrics();
    if cfg.validate {
        let gf0 = gpu.forces();
        let mut sq_err = 0.0_f64;
        let mut sq_ref = 0.0_f64;
        for i in 0..system.len() {
            let d = gf0[i] - cpu_f0[i];
            sq_err += d.norm_sq();
            sq_ref += cpu_f0[i].norm_sq();
        }
        let f_rel_rms = (sq_err / sq_ref.max(1e-30)).sqrt();
        let pe_rel = (m0.potential_energy - cpu_pe0).abs() / cpu_pe0.abs().max(1.0);
        let vir_rel = (m0.virial - cpu_vir0).abs() / cpu_vir0.abs().max(1.0);
        println!(
            "# VALIDATE step-0 vs CPU f64: PE_gpu={:.6} PE_cpu={:.6} (rel={:.3e}) vir_rel={:.3e} force_rel_rms={:.3e}",
            m0.potential_energy, cpu_pe0, pe_rel, vir_rel, f_rel_rms
        );
        check_steps(&mut system, &cfg).unwrap_or_else(|e| {
            eprintln!("validation failed: {e}");
            std::process::exit(1);
        });
    }

    if cfg.check_list > 0 {
        check_list(&mut gpu, system.len(), p.box_len, p.cutoff, cfg.check_list).unwrap_or_else(
            |e| {
                eprintln!("pair list check failed: {e}");
                std::process::exit(1);
            },
        );
        return;
    }

    if cfg.validate {
        // The pair sums of the analysis in `f32` from the GPU, against those in `f64`.
        let pos = gpu.positions();
        if let Some(first) = rec.prepare(&pos, &gpu.velocities())
            && let Some(fr) = first.frame()
            && let Some(sums) = or_exit(gpu.analysis_pairs(fr)).sums
            && let Some((error, largest)) = rec.compare_pairs(&pos, fr, &sums)
        {
            println!(
                "# VALIDATE analysis pairs, GPU vs CPU f64: largest error of a sum={error:.3e}, largest sum={largest:.3e}"
            );
        }
    }

    // The kinetic energy is the mean of the two adjacent half steps.
    let kick = if cfg.analysis.half_step {
        0.5 * p.dt
    } else {
        0.0
    };
    if cfg.csvr {
        let tau_t = cfg
            .tau_t
            .unwrap_or(if cfg.water.is_some() { 0.1 } else { 0.5 });
        println!(
            "# Thermostat csvr: T={} tau={} every {} steps; the last two columns are Q_bath and E_tot - Q_bath",
            cfg.temperature, tau_t, cfg.tcouple_every
        );
        let bath = Csvr::for_system(
            &system,
            cfg.temperature,
            tau_t,
            cfg.tcouple_every,
            cfg.comm_every,
            cfg.seed,
        )
        .with_half_steps(kick);
        gpu.set_thermostat(bath).unwrap_or_else(|e| {
            eprintln!("GPU thermostat failed: {e}");
            std::process::exit(1);
        });
    }
    let [sample_every, traj_every] = rec.intervals();
    gpu.set_comm_every(cfg.comm_every);
    gpu.set_list_move(cfg.list_move);
    let rec = Mutex::new(rec);
    let half = |m: StepMetrics, gpu: &mut VulkanMdSystem| {
        let forces = or_exit(gpu.step_forces());
        system.half_step_metrics(m, kick, &gpu.positions(), &gpu.velocities(), &forces)
    };
    print_row(
        "NVE",
        0,
        0.0,
        half(m0, &mut gpu),
        gpu.total_momentum().norm(),
        m0.temperature,
        &extra_columns(
            m0.total_energy,
            cfg.csvr.then_some(0.0),
            log_tensor(&rec, &gpu, cfg.analysis_gpu),
        ),
    );
    let e0 = m0.total_energy;
    if cfg.profile {
        gpu.enable_profiling(cfg.profile_split).unwrap_or_else(|e| {
            eprintln!("GPU profile failed: {e}");
            std::process::exit(1);
        });
    }
    let t_start = Instant::now();
    let mut done = 0usize;
    let mut max_abs_de = 0.0_f64;
    // The GPU gives the metrics at the end of each chunk. The summary gives the means of these samples.
    let mut sums = [0.0_f64; 5];
    let mut n_samples = 0_usize;
    let mut last = cfg.prod_steps;
    // The GPU continues with the subsequent steps while a different thread does the analysis of a copy of the state. If this thread is
    // slower, the GPU waits for it. With `--stop-lambda`, each sample can stop the simulation, thus there is no other thread.
    let wait = cfg.analysis.stop_lambda.is_some();
    std::thread::scope(|scope| {
        let (send, receive) = mpsc::sync_channel::<Shot>(1);
        if !wait {
            let rec = &rec;
            scope.spawn(move || {
                for shot in receive {
                    record(&mut rec.lock().unwrap(), shot);
                }
            });
        }
        let give = |shot: Option<Shot>| match shot {
            Some(s) if wait => record(&mut rec.lock().unwrap(), s),
            Some(s) => {
                or_exit(send.send(s).map_err(|e| format!("analysis: {e}")));
                false
            }
            None => false,
        };
        if give(take_shot(
            &rec,
            [sample_every, traj_every],
            0,
            &gpu,
            cfg.analysis_gpu,
        )) {
            last = 0;
        }
        while done < last {
            // Stop at the next log row, the next sample, or the last step.
            let next = next_stop(done, last, &[cfg.print_every, sample_every, traj_every]);
            let row = next % cfg.print_every == 0 || next == last;
            gpu.advance(next - done, row).unwrap_or_else(|e| {
                eprintln!("Vulkan GPU advance failed: {e}");
                std::process::exit(1);
            });
            done = next;
            if give(take_shot(
                &rec,
                [sample_every, traj_every],
                done,
                &gpu,
                cfg.analysis_gpu,
            )) {
                last = done;
            }
            if !row && done != last {
                continue;
            }
            if !row {
                // `--stop-lambda` stopped the simulation at a step without a row. Its energy is not available.
                or_exit(gpu.evaluate_forces_and_metrics(false));
            }
            let m_last = gpu.metrics();
            let t_full = m_last.temperature;
            let m_last = half(m_last, &mut gpu);
            sums[0] += m_last.kinetic_energy;
            sums[1] += m_last.potential_energy;
            sums[2] += m_last.temperature;
            sums[3] += m_last.pressure;
            sums[4] += t_full;
            n_samples += 1;
            let q = cfg.csvr.then(|| gpu.bath_energy());
            let de = (m_last.total_energy - q.unwrap_or(0.0) - e0).abs();
            if de > max_abs_de {
                max_abs_de = de;
            }
            print_row(
                "NVE",
                done,
                (done as f64) * p.dt,
                m_last,
                gpu.total_momentum().norm(),
                t_full,
                &extra_columns(
                    m_last.total_energy,
                    q,
                    log_tensor(&rec, &gpu, cfg.analysis_gpu),
                ),
            );
        }
    });
    let elapsed_s = t_start.elapsed().as_secs_f64();
    finish_recorder(&rec.lock().unwrap());
    if let Some(path) = &cfg.dump_final {
        system.set_positions_and_velocities(gpu.positions(), gpu.velocities());
        or_exit(
            fs::write(path, state_file(&mut system)).map_err(|e| format!("write '{path}': {e}")),
        );
    }

    if cfg.validate {
        if let Some(model) = cfg.water {
            let spec = model.spec();
            if spec.rigid {
                let pos = gpu.positions();
                let mut max_oh = 0.0_f64;
                let mut max_hh = 0.0_f64;
                for m in 0..((system.len() - 2 * cfg.ion_pairs) / spec.sites()) {
                    let io = spec.sites() * m;
                    let (i1, i2) = (io + 1, io + 2);
                    max_oh = max_oh
                        .max(((pos[i1] - pos[io]).min_image(p.box_len).norm() - spec.r_oh).abs());
                    max_oh = max_oh
                        .max(((pos[i2] - pos[io]).min_image(p.box_len).norm() - spec.r_oh).abs());
                    max_hh = max_hh
                        .max(((pos[i2] - pos[i1]).min_image(p.box_len).norm() - spec.d_hh).abs());
                }
                println!(
                    "# VALIDATE SETTLE geometry: max|dOH-r0|={max_oh:.3e} nm max|dHH-d0|={max_hh:.3e} nm"
                );
            }
        }
    }

    if done > 0 {
        let rel_drift = max_abs_de / e0.abs().max(1.0);
        println!();
        println!(
            "# NVE summary ({} steps, means of {} samples): <KE*>={:.6} <PE*>={:.6} <T*>={:.5} <P*>={:.5} max|dE/E0|={:.3e} |P_cm|={:.3e} wall_s={:.6} <T_full*>={:.5}",
            done,
            n_samples,
            sums[0] / n_samples as f64,
            sums[1] / n_samples as f64,
            sums[2] / n_samples as f64,
            sums[3] / n_samples as f64,
            rel_drift,
            gpu.total_momentum().norm(),
            elapsed_s,
            sums[4] / n_samples as f64,
        );
    }
    if let Ok((lists, n)) = gpu.list_stats() {
        let limit = if cfg.list_move > 1.0 {
            " for the limit of --list-move, thus pairs near the cutoff can be missing"
        } else {
            ""
        };
        println!("# Pair list: {n} steps, {lists} new lists, 0 errors{limit}");
    }
    if let Some(prof) = gpu.profile() {
        print_profile(&prof, gpu.timestamp_properties(), elapsed_s, done);
    }
}

/// The same steps as in `cfg`, on the CPU. Velocity Verlet uses the `f64` engines. Two-stage uses the `f32` engine with `f64` positions.
fn cpu_steps(
    system: &mut System,
    cfg: &Config,
    steps: usize,
) -> Result<(StepMetrics, Vec<Vec3>, Vec<Vec3>), String> {
    let rc = system.params().cutoff;
    if cfg.two_stage {
        let mut cpu = ClusterSystemF32::from_system(system, 0.15 * rc, 0.06 * rc)
            .with_mixed_precision(system);
        cpu.set_integrator(Integrator::TwoStage { lambda: cfg.lambda });
        cpu.set_pme_every(cfg.pme_every)?;
        let m = cpu.run_nve(steps);
        return Ok((
            m,
            cpu.positions_by_original_id(),
            cpu.velocities_by_original_id(),
        ));
    }
    if cfg.pme_every > 1 {
        let mut cpu = ClusterSystemF64::from_system(system, 0.15 * rc, 0.08 * rc);
        cpu.set_pme_every(cfg.pme_every)?;
        let m = cpu.run_nve(steps);
        return Ok((
            m,
            cpu.positions_by_original_id(),
            cpu.velocities_by_original_id(),
        ));
    }
    let mut m = system.step_velocity_verlet();
    for _ in 1..steps {
        m = system.step_velocity_verlet();
    }
    Ok((m, system.positions().to_vec(), system.velocities().to_vec()))
}

/// Compares the first steps of the GPU engine with the CPU `f64` engine (`--validate`).
/// A different GPU system does these steps. Thus the subsequent simulation starts from the same state.
/// With 3 steps, the GPU uses each mode of the pass for rigid water: the first step, the usual steps, and the last velocities.
fn check_steps(system: &mut System, cfg: &Config) -> Result<(), String> {
    const STEPS: usize = 3;
    // The usual errors of `f32` are more than 8 times smaller than these limits.
    // The rounding of the positions increases with the box. Thus this limit is a part of the box length.
    const MAX_POSITION: f64 = 2.0e-6;
    const MAX_VELOCITY: f64 = 1.0e-3;
    const MAX_VIRIAL: f64 = 1.0e-3;

    let mut gpu = VulkanMdSystem::from_system_on_device(
        system,
        &cfg.spv_dir,
        cfg.skin,
        cfg.nstlist,
        cfg.batch_steps,
        cfg.gpu_index,
        0,
    )?;
    if cfg.two_stage {
        gpu.set_integrator(Integrator::TwoStage { lambda: cfg.lambda })?;
    }
    if cfg.pme_every > 1 {
        gpu.set_pme_every(cfg.pme_every)?;
    }
    let steps = if cfg.pme_every > 1 {
        let every = if cfg.two_stage {
            cfg.pme_every / 2
        } else {
            cfg.pme_every
        };
        STEPS.div_ceil(every) * every
    } else {
        STEPS
    };
    let m_gpu = gpu.run_nve(steps)?;
    let v0 = system.velocities().to_vec();
    let (m_cpu, cpu_r, cpu_v) = cpu_steps(system, cfg, steps)?;

    let box_len = system.params().box_len;
    let (r, v) = (gpu.positions(), gpu.velocities());
    let (mut max_dr, mut sq_dv, mut sq_change) = (0.0_f64, 0.0_f64, 0.0_f64);
    for i in 0..system.len() {
        let dr = (r[i] - cpu_r[i]).min_image(box_len).norm();
        // `f64::max` ignores a value that is not a number.
        max_dr = if dr.is_nan() {
            f64::INFINITY
        } else {
            max_dr.max(dr)
        };
        // A virtual site has no mass and no velocity.
        if system.mass_of(i) > 0.0 {
            sq_dv += (v[i] - cpu_v[i]).norm_sq();
            sq_change += (cpu_v[i] - v0[i]).norm_sq();
        }
    }
    let dv = (sq_dv / sq_change.max(1e-30)).sqrt();
    let dvir = (m_gpu.virial - m_cpu.virial).abs() / m_cpu.virial.abs().max(m_cpu.kinetic_energy);
    println!(
        "# VALIDATE step-{steps} vs CPU f64: max|dr|={max_dr:.3e} velocity_change_rel_rms={dv:.3e} vir_rel={dvir:.3e}"
    );
    // If a value is not a number, the result is also an error.
    let max_position = MAX_POSITION * box_len.x.max(box_len.y).max(box_len.z);
    if max_dr < max_position && dv < MAX_VELOCITY && dvir < MAX_VIRIAL {
        Ok(())
    } else {
        Err(format!(
            "the GPU and the CPU are different after {steps} steps (limits: position {:.1e}, velocity {MAX_VELOCITY:.0e}, virial {MAX_VIRIAL:.0e})",
            max_position
        ))
    }
}

/// Compares the list of the force kernel with all pairs, for `steps` steps (`--check-list`).
/// If the distance of a pair is less than `cutoff`, each of the two items must have the other item in its list one time.
fn check_list(
    gpu: &mut VulkanMdSystem,
    n_atoms: usize,
    box_len: Vec3,
    cutoff: f64,
    steps: usize,
) -> Result<(), String> {
    let mut list = gpu.neighbor_list()?;
    let n = list.len();
    // A water molecule has 3 or 4 atoms, and an ion has one.
    let atoms: Vec<_> = (0..n).map(|i| gpu.item_atoms(i)).collect();
    if atoms.iter().map(|a| a.len()).sum::<usize>() != n_atoms {
        return Err(format!(
            "the {n} items of the list do not have all {n_atoms} atoms"
        ));
    }
    let molecules = atoms.iter().any(|a| a.len() > 1);
    // If a site pair is nearer than `cutoff`, the first atoms of the two items are nearer than `reach`.
    let reach = cutoff + if molecules { 0.35 } else { 0.0 };
    let sides = [box_len.x, box_len.y, box_len.z];
    let nc = sides.map(|l| match (l / reach) as usize {
        nc if nc < 3 => 1,
        nc => nc,
    });
    let (center_w, r_center) = gpu.list_center();
    let mut calculated = 0u64;
    let (mut pairs, mut missed, mut double, mut entries) = (0u64, 0u64, 0u64, 0u64);
    let mut wraps = 0u64;
    let mut before = gpu.positions();
    for k in 0..steps {
        // In the last half of the test, 6 steps in one batch come before each examined step. In a batch, the passes of the list
        // operate at the same time as the passes of the next step.
        if 2 * k >= steps {
            gpu.run_nve(6)?;
            list = gpu.neighbor_list()?;
            before = gpu.positions();
        }
        // The pair forces of a step use the list from the end of the step before, or a new list from the same step.
        let lists = gpu.list_stats()?.0;
        gpu.run_nve(1)?;
        let after = gpu.neighbor_list()?;
        if gpu.list_before_forces() && gpu.list_stats()?.0 != lists {
            list = after.clone();
        }
        let pos = gpu.positions();
        for i in 0..n_atoms {
            let d = pos[i] - before[i];
            wraps += (d.norm() > 0.5 * box_len.smallest()) as u64;
        }
        let cell = |p: Vec3| {
            let r = [p.x, p.y, p.z];
            [0, 1, 2].map(|a| {
                (((r[a] / sides[a]).rem_euclid(1.0) * nc[a] as f64) as usize).min(nc[a] - 1)
            })
        };
        let mut cells = vec![Vec::new(); nc[0] * nc[1] * nc[2]];
        for i in 0..n {
            let c = cell(pos[atoms[i].start]);
            cells[(c[0] * nc[1] + c[1]) * nc[2] + c[2]].push(i);
        }
        let center = |i: usize| {
            // The position of the center comes from the two hydrogen atoms, and not from the virtual site `M`.
            let o = pos[atoms[i].start];
            (atoms[i].clone().skip(1).take(2))
                .fold(o, |c, k| c + (pos[k] - o).min_image(box_len) * center_w)
        };
        let mut seen = vec![0u32; n];
        for i in 0..n {
            for &j in &list[i] {
                seen[j as usize] += 1;
                double += (seen[j as usize] > 1 || j as usize == i) as u64;
            }
            entries += list[i].len() as u64;
            let c = cell(pos[atoms[i].start]);
            // An axis with one cell has no adjacent cells.
            let near_cells: Vec<usize> = (0..27)
                .map(|k| [k / 9, k / 3 % 3, k % 3])
                .filter(|d| (0..3).all(|x| nc[x] >= 3 || d[x] == 1))
                .map(|d| (0..3).fold(0, |a, x| a * nc[x] + (c[x] + d[x] + nc[x] - 1) % nc[x]))
                .collect();
            for j in near_cells.iter().flat_map(|&c| cells[c].iter().copied()) {
                if j == i {
                    continue;
                }
                let far = (pos[atoms[i].start] - pos[atoms[j].start])
                    .min_image(box_len)
                    .norm();
                if far > reach {
                    continue;
                }
                let near = (atoms[i].clone())
                    .flat_map(|a| atoms[j].clone().map(move |b| (a, b)))
                    .filter(|&(a, b)| {
                        (pos[a] - pos[b]).min_image(box_len).norm_sq() < cutoff * cutoff
                    })
                    .count();
                pairs += near as u64;
                let d = (center(i) - center(j)).min_image(box_len);
                calculated +=
                    (d.norm() < r_center) as u64 * (atoms[i].len() * atoms[j].len()) as u64;
                let near = near > 0;
                missed += (near && seen[j] == 0) as u64;
            }
            for &j in &list[i] {
                seen[j as usize] = 0;
            }
        }
        before = pos;
        list = after;
    }
    let lists = gpu.list_stats()?.0;
    let hit = 100.0 * pairs as f64 / calculated.max(1) as f64;
    println!(
        "# LIST CHECK {steps} examined steps, {n} items: {pairs} site pairs in the cut-off ({hit:.1} % of the calculated pairs), {entries} list entries, {missed} missed, {double} double, {wraps} boundary wraps, {lists} new lists"
    );
    if missed + double > 0 {
        return Err(format!("{missed} missed pairs, {double} double pairs"));
    }
    Ok(())
}

/// Writes the mean GPU time of each part of one step (`--profile`).
fn print_profile(
    prof: &GpuProfile,
    (period_ns, valid_bits): (f64, u32),
    wall_s: f64,
    steps: usize,
) {
    let gpu_us: f64 = prof.parts.iter().map(|p| p.1).sum();
    let wall_us = 1.0e6 * wall_s / (steps.max(1) as f64);
    println!();
    println!(
        "# GPU profile ({} steps, timestamp period {period_ns} ns, {valid_bits} valid bits)",
        prof.steps
    );
    println!(
        "# {:<36} {:>10} {:>7} {:>8}",
        "part", "us/step", "share", "times"
    );
    for &(label, us, n) in &prof.parts {
        println!(
            "# {label:<36} {us:>10.2} {:>6.1}% {n:>8}",
            100.0 * us / gpu_us.max(1e-30)
        );
    }
    println!("# {:<36} {gpu_us:>10.2}", "sum of the GPU parts");
    println!("# {:<36} {wall_us:>10.2}", "wall time per step (with host)");
    println!(
        "# {:<36} {:>10.2}",
        "host and gaps (wall minus GPU)",
        wall_us - gpu_us
    );
}
