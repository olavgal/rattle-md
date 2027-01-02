//! Unified `rattle` command-line interface for declarative molecular dynamics simulations.
//!
//! Subcommands:
//! - `rattle run <spec.toml|spec.json> [overrides]` — validate, build, and execute a simulation.
//! - `rattle check <spec.toml|spec.json> [--json]` — run schema and physics pre-flight checks.
//! - `rattle verify <spec.toml|spec.json> [--backend KIND] [--json]` — examine the laws of mechanics for the system.
//! - `rattle convert <in> <out> [--units real|lj]` — convert `.gro`, `.pdb`, `.xyz`, `.extxyz`, `.state`.
//! - `rattle schema` — print the JSON Schema (`schema/simulation.schema.json`).
//! - `rattle features` — print the engines in this program.

mod barostat;
mod builder;
mod engines;
mod formats;
mod laws;
mod monte_carlo;
mod parse;
mod spec;

use barostat::Barostat;
use builder::{BuiltSimulation, build_simulation, snapshot_structure};
use engines::{ClusterF32, ClusterF64, Difference, Engine, Scalar, compare};
use formats::{CoordFormat, read_structure, write_structure};
use md::analysis::{AnalysisConfig, Cylinder, Recorder, Sphere};
use md::{
    ClusterSystemF32, ClusterSystemF64, Csvr, DEFAULT_SKIN, DEFAULT_SKIN_INNER, DEFAULT_SKIN_OUTER,
    DEFAULT_SKIN_OUTER_NM, Integrator, StepMetrics, TWO_STAGE_MIN_ERROR_LAMBDA, Vec3, box_label,
    grid_label, next_stop, parse_box, state_file,
};
#[cfg(cuda)]
use md_cuda::{CudaMdSystem, is_cuda_available};
#[cfg(gpu)]
use md_gpu::{VulkanMdSystem, is_vulkan_available};
use parse::{parse_document, write_json_string};
use spec::{
    AnalysisMode, Backend, Diagnostic, IntegratorKind, OutputFormat, Precision, SimulationSpec,
    Units,
};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// The longest time between two calculations of PME for molecules. With 12 fs, the energy of rigid water increases.
const MAX_PME_INTERVAL_PS: f64 = 0.0085;

/// The time between two checks of the forces in a long simulation.
const CHECK_SECONDS: u64 = 600;

const EMBEDDED_SCHEMA: &str = include_str!("../../schema/simulation.schema.json");

struct RunSummary {
    backend: String,
    units: &'static str,
    n_atoms: usize,
    n_dof: usize,
    steps: usize,
    dt: f64,
    mean_ke: f64,
    mean_pe: f64,
    mean_temp: f64,
    mean_press: f64,
    mean_t_full: f64,
    e0: f64,
    max_rel_drift: f64,
    momentum_norm: f64,
    wall_s: f64,
    steps_per_sec: f64,
    ns_per_day: Option<f64>,
    final_pe: f64,
    final_virial: f64,
    final_temp: f64,
    final_press: f64,
    /// The energy that the thermostat gave to the system.
    heat: f64,
    /// The comparison with a different engine at the first and the last step. An error at the first step stops the simulation.
    start_check: Option<Difference>,
    end_check: Result<Option<Difference>, String>,
    /// With a barostat: the mean volume, its standard deviation, and the accepted part of the moves.
    volume: Option<[f64; 3]>,
}

fn usage() {
    eprintln!("usage: rattle <subcommand> [options]");
    eprintln!();
    eprintln!("Subcommands:");
    eprintln!("  run <spec.toml|spec.json>    Validate and run a declarative simulation");
    eprintln!(
        "      --backend KIND           Override engine.backend (auto|cpu-f32|cpu-f64|nlist|all-pairs|gpu|vulkan|cuda)"
    );
    eprintln!("      --steps N                Override integrator.steps");
    eprintln!("      --equil N                Override integrator.equil_steps");
    eprintln!("      --threads N              Override engine.threads");
    eprintln!("      --spv-dir DIR            Override engine.spv_dir (Vulkan SPIR-V directory)");
    eprintln!("      --json                   Emit machine-readable JSON summary");
    eprintln!(
        "  check <spec.toml|spec.json>  Validate schema, force field, structure, and physics"
    );
    eprintln!("      --json                   Emit machine-readable JSON diagnostics");
    eprintln!(
        "  convert <in> <out>           Convert between .gro, .pdb, .xyz, .extxyz, and .state"
    );
    eprintln!("      --units real|lj          Coordinate unit convention (default: real)");
    eprintln!("      --box Lx,Ly,Lz           Override periodic box lengths");
    eprintln!("  verify <spec> [--backend KIND] [--json]");
    eprintln!(
        "                               Examine if an engine obeys the laws of mechanics for this system"
    );
    eprintln!("  schema                       Print the JSON Schema for simulation specs");
    eprintln!(
        "  features                     Print the engines in this program: cpu, vulkan, cuda"
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 || matches!(args[1].as_str(), "-h" | "--help" | "help") {
        usage();
        std::process::exit(if args.len() < 2 { 2 } else { 0 });
    }
    match args[1].as_str() {
        "schema" => {
            print!("{EMBEDDED_SCHEMA}");
        }
        "verify" => {
            std::process::exit(cmd_verify(&args[2..]));
        }
        "features" => {
            let gpu = if cfg!(gpu) { " vulkan" } else { "" };
            let cuda = if cfg!(cuda) { " cuda" } else { "" };
            println!("cpu{gpu}{cuda}");
            // The engines that can operate on this computer.
            #[allow(unused_mut)]
            let mut available = String::from("available: cpu");
            #[cfg(gpu)]
            if is_vulkan_available() {
                available.push_str(" vulkan");
            }
            #[cfg(cuda)]
            if is_cuda_available() {
                available.push_str(" cuda");
            }
            println!("{available}");
        }
        "convert" => {
            if let Err(msg) = cmd_convert(&args[2..]) {
                eprintln!("error: {msg}");
                std::process::exit(1);
            }
        }
        "check" => {
            let code = cmd_check(&args[2..]);
            std::process::exit(code);
        }
        "run" => {
            let code = cmd_run(&args[2..]);
            std::process::exit(code);
        }
        other => {
            eprintln!("error: unknown subcommand '{other}'");
            usage();
            std::process::exit(2);
        }
    }
}

fn cmd_convert(args: &[String]) -> Result<(), String> {
    if args.len() < 2 {
        return Err(
            "usage: rattle convert <in> <out> [--units real|lj] [--box Lx,Ly,Lz]".to_string(),
        );
    }
    let in_path = Path::new(&args[0]);
    let out_path = Path::new(&args[1]);
    let mut real_units = true;
    let mut box_override: Option<Vec3> = None;
    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--units" => {
                let v = args.get(i + 1).ok_or("missing value for --units")?;
                real_units = match v.as_str() {
                    "real" => true,
                    "lj" => false,
                    other => return Err(format!("unknown units '{other}' (use real or lj)")),
                };
                i += 2;
            }
            "--box" => {
                let v = args.get(i + 1).ok_or("missing value for --box")?;
                box_override = Some(parse_box(v)?);
                i += 2;
            }
            other => return Err(format!("unknown option '{other}'")),
        }
    }
    let mut st = read_structure(in_path, real_units)?;
    if let Some(b) = box_override {
        st.box_len = Some(b);
    }
    write_structure(out_path, &st, real_units)?;
    eprintln!(
        "converted {} atoms: '{}' -> '{}'",
        st.atoms.len(),
        in_path.display(),
        out_path.display()
    );
    Ok(())
}

fn load_spec_file(path: &Path) -> Result<SimulationSpec, Vec<Diagnostic>> {
    let text = fs::read_to_string(path).map_err(|e| {
        vec![Diagnostic::new(
            "io_error",
            "$",
            format!("failed to read '{}': {e}", path.display()),
            None,
        )]
    })?;
    let ext = path.extension().and_then(|e| e.to_str());
    let val = parse_document(&text, ext).map_err(|e| {
        vec![Diagnostic::new(
            "syntax_error",
            "$",
            e,
            Some("Check TOML or JSON syntax.".to_string()),
        )]
    })?;
    SimulationSpec::from_value(&val)
}

fn print_diagnostics(diags: &[Diagnostic], as_json: bool) {
    if as_json {
        let mut out = String::from("{\"ok\":false,\"diagnostics\":[");
        for (i, d) in diags.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(&d.to_json());
        }
        out.push_str("]}");
        println!("{out}");
    } else {
        for d in diags {
            eprintln!("error [{}] at {}: {}", d.code, d.path, d.message);
            if let Some(h) = &d.hint {
                eprintln!("  hint: {h}");
            }
        }
    }
}

/// Examines the laws of mechanics for one engine and the system of the specification (see `laws.rs`).
fn cmd_verify(args: &[String]) -> i32 {
    let as_json = args.iter().any(|a| a == "--json");
    let fail = |diags: &[Diagnostic]| {
        print_diagnostics(diags, as_json);
        1
    };
    let mut words = args.iter().filter(|a| *a != "--json");
    let Some(path) = words.next() else {
        eprintln!("usage: rattle verify <spec.toml|spec.json> [--backend KIND] [--json]");
        return 2;
    };
    let mut spec = match load_spec_file(Path::new(path)) {
        Ok(s) => s,
        Err(diags) => return fail(&diags),
    };
    while let Some(word) = words.next() {
        let value = words.next().and_then(|v| parse_backend(v));
        let (true, Some(backend)) = (word == "--backend", value) else {
            eprintln!("error: unknown option or value '{word}'");
            return 2;
        };
        spec.engine.backend = backend;
    }
    // The laws are for the exact equations. Each of these options changes them, or is random.
    spec.integrator.comm_every = 0;
    spec.integrator.barostat = None;
    spec.electrostatics.pme_every = 1;
    spec.engine.list_move = 1.0;
    let diags = spec.validate();
    if !diags.is_empty() {
        return fail(&diags);
    }
    let dir = Path::new(path).parent().unwrap_or_else(|| Path::new("."));
    let mut built = match build_simulation(&spec, dir, false) {
        Ok(b) => b,
        Err(diags) => return fail(&diags),
    };
    let backend = match resolve_backend(&spec, &built) {
        Ok(b) => b,
        Err(diags) => return fail(&diags),
    };
    let error = |msg: String| [Diagnostic::new("runtime_error", "$", msg, None)];
    let skins = list_skins(&spec, &built, backend);
    let threads = spec.engine.threads.max(1);
    if spec.integrator.equil_steps > 0
        && let Err(msg) = equilibrate(&mut built, &spec, threads, skins[1], skins[2], &mut None)
    {
        return fail(&error(msg));
    }
    // The balances in one step are for velocity Verlet. The laws for a path use the integrator of the user.
    let mut verlet = spec.clone();
    verlet.integrator.kind = IntegratorKind::VelocityVerlet;
    verlet.integrator.lambda = None;
    let make = |system: &md::System| make_engine(backend, &verlet, system, None, threads, skins);
    let usual = |system: &md::System| make_engine(backend, &spec, system, None, threads, skins);
    let exact = matches!(
        backend,
        Backend::CpuF64 | Backend::Nlist | Backend::AllPairs
    );
    let found = match laws::examine(&built, &make, &usual, exact) {
        Ok(f) => f,
        Err(msg) => return fail(&error(msg)),
    };
    let good = found.iter().all(laws::Law::good);
    let name = backend_name(backend);
    if as_json {
        let items: Vec<String> = found
            .iter()
            .map(|l| {
                let value = if l.value.is_finite() {
                    format!("{:.3e}", l.value)
                } else {
                    "null".to_string()
                };
                format!(
                    "{{\"law\":\"{}\",\"value\":{value},\"limit\":{:.1e},\"ok\":{}}}",
                    l.name,
                    l.limit,
                    l.good()
                )
            })
            .collect();
        println!(
            "{{\"ok\":{good},\"backend\":\"{name}\",\"laws\":[{}]}}",
            items.join(",")
        );
    } else {
        println!("# {} | engine {name}", built.model_summary);
        for l in &found {
            let result = if l.good() { "yes" } else { "NO" };
            println!(
                "{:<20} {:>9.1e} (limit {:.0e})  {result:<4} {}",
                l.name, l.value, l.limit, l.text
            );
        }
    }
    if good { 0 } else { 1 }
}

/// The options of the analysis, as for `md_sim`.
fn analysis_config(spec: &SimulationSpec) -> AnalysisConfig {
    let mut acfg = AnalysisConfig::new();
    acfg.sample_every = spec.analysis.sample_every;
    acfg.tensor = spec.analysis.pressure_tensor;
    acfg.dz = spec.analysis.bin_width;
    acfg.dr = spec.analysis.bin_width;
    acfg.widom = spec.analysis.widom;
    if spec.analysis.widom > 0 {
        let bath = spec.integrator.thermostat.temperature;
        acfg.widom_temp = Some(
            bath.filter(|_| spec.integrator.thermostat.csvr)
                .unwrap_or(spec.system.temperature),
        );
    }
    acfg.out = spec.analysis.out.clone();
    match spec.analysis.mode {
        AnalysisMode::None => {}
        AnalysisMode::Slab => acfg.slab = true,
        AnalysisMode::SphereDroplet => acfg.sphere = Some(Sphere::Droplet),
        AnalysisMode::SphereBubble => acfg.sphere = Some(Sphere::Bubble),
        AnalysisMode::CylinderLiquid => acfg.cylinder = Some(Cylinder::Liquid),
        AnalysisMode::CylinderVapor => acfg.cylinder = Some(Cylinder::Vapor),
    }
    if spec.integrator.kind == IntegratorKind::TwoStage {
        acfg.half_step = false;
    }
    acfg
}

/// Examines the output files and the analysis before the simulation. A simulation must not stop at its end because of a file name, and an
/// output must not replace a file that the simulation reads.
fn check_outputs(
    spec: &SimulationSpec,
    spec_path: &Path,
    built: &BuiltSimulation,
) -> Vec<Diagnostic> {
    let mut errs = Vec::new();
    // The full path, also for a file that does not exist.
    let full = |p: &Path| -> Option<PathBuf> {
        if let Ok(c) = p.canonicalize() {
            return Some(c);
        }
        let dir = match p.parent() {
            Some(d) if !d.as_os_str().is_empty() => d,
            _ => Path::new("."),
        };
        Some(dir.canonicalize().ok()?.join(p.file_name()?))
    };
    let mut used: Vec<(PathBuf, String)> = built
        .inputs
        .iter()
        .map(PathBuf::as_path)
        .chain([spec_path])
        .filter_map(|p| Some((full(p)?, "an input file of this simulation".to_string())))
        .collect();
    for (key, file, coordinates) in [
        ("$.output.trajectory", &spec.output.trajectory, true),
        ("$.output.write_final", &spec.output.write_final, true),
        ("$.analysis.out", &spec.analysis.out, false),
    ] {
        let Some(name) = file else { continue };
        let path = Path::new(name);
        let mut add = |code: &str, message: String| {
            errs.push(Diagnostic::new(code, key, message, None));
        };
        match CoordFormat::from_path(path) {
            Err(e) if coordinates => add("unsupported_format", e),
            Ok(CoordFormat::State) if key == "$.output.trajectory" => add(
                "unsupported_format",
                "a .state file has only one state; use .gro, .pdb or .extxyz for a trajectory"
                    .to_string(),
            ),
            _ => {}
        }
        if path.is_dir() {
            add("io_error", format!("'{name}' is a folder"));
            continue;
        }
        let Some(target) = full(path) else {
            add("io_error", format!("the folder of '{name}' does not exist"));
            continue;
        };
        if let Some((_, what)) = used.iter().find(|(p, _)| *p == target) {
            add("output_replaces_file", format!("'{name}' is also {what}"));
        }
        used.push((target, format!("the file of {key}")));
    }
    let acfg = analysis_config(spec);
    let usable = acfg
        .check()
        .and_then(|()| Recorder::new(&acfg, &built.system, 1, spec.output.print_every).map(|_| ()));
    if let Err(e) = usable {
        errs.push(Diagnostic::new("analysis_error", "$.analysis", e, None));
    }
    errs
}

fn cmd_check(args: &[String]) -> i32 {
    if args.is_empty() {
        eprintln!("usage: rattle check <spec.toml|spec.json> [--json]");
        return 2;
    }
    let spec_path = Path::new(&args[0]);
    if let Some(other) = args[1..].iter().find(|a| *a != "--json") {
        eprintln!("error: unknown option '{other}'");
        return 2;
    }
    let as_json = args.len() > 1;
    let spec = match load_spec_file(spec_path) {
        Ok(s) => s,
        Err(diags) => {
            print_diagnostics(&diags, as_json);
            return 1;
        }
    };
    let diags = spec.validate();
    if !diags.is_empty() {
        print_diagnostics(&diags, as_json);
        return 1;
    }
    let spec_dir = spec_path.parent().unwrap_or_else(|| Path::new("."));
    let built = match build_simulation(&spec, spec_dir, false) {
        Ok(b) => b,
        Err(diags) => {
            print_diagnostics(&diags, as_json);
            return 1;
        }
    };
    let resolved = match resolve_backend(&spec, &built) {
        Ok(b) => b,
        Err(diags) => {
            print_diagnostics(&diags, as_json);
            return 1;
        }
    };
    let diags = check_outputs(&spec, spec_path, &built);
    if !diags.is_empty() {
        print_diagnostics(&diags, as_json);
        return 1;
    }
    let p = *built.system.params();
    let pme_grid = built.system.pme_params().map(|pm| pm.grid_n);
    if as_json {
        let mut out = String::from("{\"ok\":true,\"units\":");
        write_json_string(
            if spec.units == Units::Real {
                "real"
            } else {
                "lj"
            },
            &mut out,
        );
        out.push_str(",\"backend\":");
        write_json_string(backend_name(resolved), &mut out);
        out.push_str(&format!(
            ",\"n_atoms\":{},\"n_dof\":{},\"box\":[{},{},{}],\"cutoff\":{},\"dt\":{},\"steps\":{},\"net_charge\":{},\"has_coulomb\":{},\"has_topology\":{}",
            built.system.len(),
            built.system.n_dof(),
            p.box_len.x,
            p.box_len.y,
            p.box_len.z,
            p.cutoff,
            p.dt,
            spec.integrator.steps,
            built.net_charge,
            built.has_coulomb,
            built.has_topology,
        ));
        if let Some(g) = pme_grid {
            out.push_str(&format!(",\"pme_grid\":[{},{},{}]", g[0], g[1], g[2]));
        } else {
            out.push_str(",\"pme_grid\":null");
        }
        out.push_str(",\"model\":");
        write_json_string(&built.model_summary, &mut out);
        if let Some(mc) = &built.mc {
            out.push_str(&format!(",\"mc_start\":{}", mc.json()));
        }
        out.push('}');
        println!("{out}");
    } else {
        println!(
            "OK | model={} | N={} dof={} | box={} | rc={:.4} | dt={} | backend={}",
            built.model_summary,
            built.system.len(),
            built.system.n_dof(),
            box_label(p.box_len),
            p.cutoff,
            p.dt,
            backend_name(resolved),
        );
        if let Some(pm) = built.system.pme_params() {
            println!(
                "   | PME grid={} alpha={:.5} k_e={:.6} net_charge={:+.6}",
                grid_label(pm.grid_n),
                pm.alpha,
                pm.coulomb_const,
                built.net_charge
            );
        }
        if let Some(mc) = &built.mc {
            println!("   | {}", mc.text());
        }
    }
    0
}

fn backend_name(b: Backend) -> &'static str {
    match b {
        Backend::Auto => "auto",
        Backend::CpuF32 => "cpu-f32",
        Backend::CpuF64 => "cpu-f64",
        Backend::Nlist => "nlist",
        Backend::AllPairs => "all-pairs",
        Backend::Gpu => "gpu",
        Backend::Vulkan => "vulkan",
        Backend::Cuda => "cuda",
    }
}

/// The GPU engines have one kernel for water (one LJ site, and the same charges and constants in all molecules, then single ions) and one
/// for atoms without molecules. All other systems need a CPU engine.
fn is_gpu_compatible(spec: &SimulationSpec, built: &BuiltSimulation) -> Result<(), String> {
    if spec.integrator.barostat.is_some() {
        return Err("the barostat runs on CPU".to_string());
    }
    let p = built.system.params();
    // The pair list must have space for the movement of the atoms. In a small box, the GPU engines decrease it.
    let (skin, _) = gpu_skin(spec, &built.system);
    let room = 0.49 * p.box_len.smallest() - p.cutoff - 2.0 * gpu_site(&built.system);
    if room < 0.6 * skin {
        return Err(format!(
            "the box ({:.3}) is too small for the pair list of the GPU engines: this system must use a CPU engine",
            p.box_len.smallest()
        ));
    }
    // The shaders calculate the Ewald forces only for `alpha r <= 4`.
    if built
        .system
        .pme_params()
        .is_some_and(|e| e.alpha * p.cutoff > 4.0)
    {
        return Err(
            "alpha * cutoff is larger than 4: this system must use a CPU engine (or use a larger rtol)"
                .to_string(),
        );
    }
    let Some(t) = built.system.topology() else {
        return Ok(());
    };
    if !(t.dihedrals.is_empty() && t.pairs14.is_empty()) {
        return Err("dihedral angles and [ pairs ] run on CPU".to_string());
    }
    if !t.constraints.is_empty() {
        return Err(
            "constraints run on CPU (the GPU engines support only rigid water)".to_string(),
        );
    }
    let molecules = t.has_settle() || !t.bonds.is_empty() || !t.angles.is_empty();
    if molecules && !built.has_coulomb {
        return Err("neutral bonded/rigid molecules currently run on CPU".to_string());
    }
    if !molecules && !t.exclusions.is_empty() {
        return Err("non-water intramolecular exclusions run on CPU".to_string());
    }
    if t.n_types() > 8 {
        return Err(format!(
            "GPU pair table supports up to 8 atom types, got {}",
            t.n_types()
        ));
    }
    if !molecules && built.system.params().spline.is_some() && t.n_types() > 1 {
        return Err("GPU lj-spline supports single-species systems only".to_string());
    }
    if molecules {
        t.check_gpu_water(built.system.charges())?;
    }
    Ok(())
}

/// Finds the backend for `auto` and `gpu`, and examines the rules for the backend.
fn resolve_backend(
    spec: &SimulationSpec,
    built: &BuiltSimulation,
) -> Result<Backend, Vec<Diagnostic>> {
    let backend = select_backend(spec, built)?;
    let mut errs = spec.validate_backend(backend);
    if spec.electrostatics.pme_every > 1 && !built.has_coulomb {
        errs.push(Diagnostic::new(
            "unexpected_pme_every",
            "$.electrostatics.pme_every",
            "'pme_every' has no effect, because the system has no charges or electrostatics.method is \"none\"",
            None,
        ));
    }
    let outer = spec.integrator.dt
        * (spec.electrostatics.pme_every as f64)
        * if spec.integrator.kind == IntegratorKind::TwoStage {
            0.5
        } else {
            1.0
        };
    if spec.units == Units::Real
        && spec.electrostatics.pme_every > 1
        && outer > MAX_PME_INTERVAL_PS
        && built
            .system
            .topology()
            .is_some_and(|t| t.has_settle() || !t.bonds.is_empty())
    {
        errs.push(Diagnostic::new(
            "unstable_pme_every",
            "$.electrostatics.pme_every",
            format!(
                "PME each {:.1} fs is not stable for molecules (limit {:.1} fs)",
                1000.0 * outer,
                1000.0 * MAX_PME_INTERVAL_PS
            ),
            Some("Use a smaller pme_every or dt.".to_string()),
        ));
    }
    if errs.is_empty() {
        Ok(backend)
    } else {
        Err(errs)
    }
}

fn select_backend(
    spec: &SimulationSpec,
    built: &BuiltSimulation,
) -> Result<Backend, Vec<Diagnostic>> {
    match spec.engine.backend {
        Backend::Auto => {
            if spec.engine.precision == Precision::F32
                && !spec.engine.deterministic
                && spec.engine.skin_outer.is_none()
                && spec.engine.skin_inner.is_none()
                && is_gpu_compatible(spec, built).is_ok()
            {
                #[cfg(cuda)]
                if spec.engine.spv_dir.is_none() && is_cuda_available() {
                    return Ok(Backend::Cuda);
                }
                #[cfg(gpu)]
                if find_spv_dir(spec.engine.spv_dir.as_deref()).is_some() && is_vulkan_available() {
                    return Ok(Backend::Vulkan);
                }
            }
            if spec.engine.precision == Precision::F64 {
                Ok(Backend::CpuF64)
            } else {
                Ok(Backend::CpuF32)
            }
        }
        Backend::CpuF32 => Ok(Backend::CpuF32),
        Backend::CpuF64 => Ok(Backend::CpuF64),
        Backend::Gpu => {
            if let Err(msg) = is_gpu_compatible(spec, built) {
                return Err(vec![Diagnostic::new(
                    "unsupported_gpu_topology",
                    "$.engine.backend",
                    msg,
                    Some(
                        "Use engine.backend = \"cpu-f32\", \"cpu-f64\", or \"nlist\".".to_string(),
                    ),
                )]);
            }
            #[cfg(cuda)]
            if spec.engine.spv_dir.is_none() && is_cuda_available() {
                return Ok(Backend::Cuda);
            }
            #[cfg(gpu)]
            {
                return Ok(Backend::Vulkan);
            }
            #[cfg(not(gpu))]
            Err(vec![Diagnostic::new(
                "gpu_not_compiled",
                "$.engine.backend",
                "this `rattle` binary has no available GPU backend",
                Some(
                    "Rebuild `rattle` with `--cfg cuda` and/or `--cfg gpu -l vulkan`, or select a CPU backend."
                        .to_string(),
                ),
            )])
        }
        Backend::Vulkan => {
            #[cfg(not(gpu))]
            {
                let _ = is_gpu_compatible;
                return Err(vec![Diagnostic::new(
                    "gpu_not_compiled",
                    "$.engine.backend",
                    "this `rattle` binary was compiled without Vulkan GPU support",
                    Some(
                        "Rebuild `rattle` with `--cfg gpu -l vulkan`, or select another backend."
                            .to_string(),
                    ),
                )]);
            }
            #[cfg(gpu)]
            {
                if let Err(msg) = is_gpu_compatible(spec, built) {
                    return Err(vec![Diagnostic::new(
                        "unsupported_gpu_topology",
                        "$.engine.backend",
                        msg,
                        Some(
                            "Use engine.backend = \"cpu-f32\", \"cpu-f64\", or \"nlist\"."
                                .to_string(),
                        ),
                    )]);
                }
                Ok(Backend::Vulkan)
            }
        }
        Backend::Cuda => {
            #[cfg(not(cuda))]
            {
                return Err(vec![Diagnostic::new(
                    "cuda_not_compiled",
                    "$.engine.backend",
                    "this `rattle` binary was compiled without CUDA GPU support",
                    Some(
                        "Rebuild `rattle` with `--cfg cuda`, or select `vulkan` or a CPU backend."
                            .to_string(),
                    ),
                )]);
            }
            #[cfg(cuda)]
            {
                if let Err(msg) = is_gpu_compatible(spec, built) {
                    return Err(vec![Diagnostic::new(
                        "unsupported_gpu_topology",
                        "$.engine.backend",
                        msg,
                        Some(
                            "Use engine.backend = \"cpu-f32\", \"cpu-f64\", or \"nlist\"."
                                .to_string(),
                        ),
                    )]);
                }
                if !is_cuda_available() {
                    return Err(vec![Diagnostic::new(
                        "cuda_unavailable",
                        "$.engine.backend",
                        "no CUDA driver/NVRTC runtime or NVIDIA GPU detected on this host",
                        Some("Use engine.backend = \"vulkan\" or a CPU backend.".to_string()),
                    )]);
                }
                Ok(Backend::Cuda)
            }
        }
        other => Ok(other),
    }
}

#[cfg(gpu)]
fn find_spv_dir(explicit: Option<&str>) -> Option<PathBuf> {
    let mut cands = Vec::new();
    if let Some(d) = explicit {
        cands.push(PathBuf::from(d));
    }
    if let Ok(d) = std::env::var("RATTLE_SPV_DIR") {
        cands.push(PathBuf::from(d));
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        cands.push(dir.join("spv"));
        if let Some(parent) = dir.parent() {
            cands.push(parent.join("spv"));
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        cands.push(cwd.join("spv"));
        cands.push(cwd.join("build/spv"));
    }
    cands
        .into_iter()
        .find(|d| d.join("nb_forces.spv").is_file() && d.join("vv_step.spv").is_file())
}

fn parse_backend(name: &str) -> Option<Backend> {
    Some(match name {
        "auto" => Backend::Auto,
        "cpu-f32" => Backend::CpuF32,
        "cpu-f64" => Backend::CpuF64,
        "nlist" => Backend::Nlist,
        "all-pairs" => Backend::AllPairs,
        "gpu" => Backend::Gpu,
        "vulkan" => Backend::Vulkan,
        "cuda" => Backend::Cuda,
        _ => return None,
    })
}

/// The skins of the pair lists: that of `nlist`, and the outer and the inner one of the cluster engines.
fn list_skins(spec: &SimulationSpec, built: &BuiltSimulation, backend: Backend) -> [f64; 3] {
    let real_units = spec.units == Units::Real;
    let is_rigid = built.system.topology().is_some_and(|t| t.has_constraints());
    let skin = spec
        .engine
        .skin
        .unwrap_or(if real_units { 0.12 } else { DEFAULT_SKIN });
    let skin_outer = spec.engine.skin_outer.unwrap_or(if real_units {
        DEFAULT_SKIN_OUTER_NM
    } else {
        DEFAULT_SKIN_OUTER
    });
    let skin_inner = spec.engine.skin_inner.unwrap_or(if real_units {
        if is_rigid && backend == Backend::CpuF32 {
            0.06
        } else {
            0.10
        }
    } else {
        DEFAULT_SKIN_INNER
    });
    [skin, skin_outer, skin_inner]
}

fn cmd_run(args: &[String]) -> i32 {
    if args.is_empty() {
        eprintln!("usage: rattle run <spec.toml|spec.json> [options]");
        return 2;
    }
    let spec_path = Path::new(&args[0]);
    let mut spec = match load_spec_file(spec_path) {
        Ok(s) => s,
        Err(diags) => {
            let as_json = args[1..].iter().any(|a| a == "--json");
            print_diagnostics(&diags, as_json);
            return 1;
        }
    };
    // Parse CLI overrides.
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => {
                spec.output.format = OutputFormat::Json;
                i += 1;
            }
            "--backend" => {
                let Some(v) = args.get(i + 1) else {
                    eprintln!("error: missing value for --backend");
                    return 2;
                };
                let Some(backend) = parse_backend(v) else {
                    eprintln!("error: unknown --backend '{v}'");
                    return 2;
                };
                spec.engine.backend = backend;
                i += 2;
            }
            "--steps" => {
                let Some(v) = args.get(i + 1).and_then(|s| s.parse().ok()) else {
                    eprintln!("error: invalid --steps");
                    return 2;
                };
                spec.integrator.steps = v;
                i += 2;
            }
            "--equil" => {
                let Some(v) = args.get(i + 1).and_then(|s| s.parse().ok()) else {
                    eprintln!("error: invalid --equil");
                    return 2;
                };
                spec.integrator.equil_steps = v;
                i += 2;
            }
            "--threads" => {
                let Some(v) = args.get(i + 1).and_then(|s| s.parse().ok()) else {
                    eprintln!("error: invalid --threads");
                    return 2;
                };
                spec.engine.threads = v;
                i += 2;
            }
            "--spv-dir" => {
                let Some(v) = args.get(i + 1) else {
                    eprintln!("error: missing value for --spv-dir");
                    return 2;
                };
                spec.engine.spv_dir = Some(v.clone());
                i += 2;
            }
            other => {
                eprintln!("error: unknown option '{other}'");
                return 2;
            }
        }
    }

    let as_json = spec.output.format == OutputFormat::Json;
    let diags = spec.validate();
    if !diags.is_empty() {
        print_diagnostics(&diags, as_json);
        return 1;
    }
    let spec_dir = spec_path.parent().unwrap_or_else(|| Path::new("."));
    let need_scalar = matches!(spec.engine.backend, Backend::Nlist | Backend::AllPairs);
    let mut built = match build_simulation(&spec, spec_dir, need_scalar) {
        Ok(b) => b,
        Err(diags) => {
            print_diagnostics(&diags, as_json);
            return 1;
        }
    };
    let backend = match resolve_backend(&spec, &built) {
        Ok(b) => b,
        Err(diags) => {
            print_diagnostics(&diags, as_json);
            return 1;
        }
    };
    let diags = check_outputs(&spec, spec_path, &built);
    if !diags.is_empty() {
        print_diagnostics(&diags, as_json);
        return 1;
    }

    // Configure CPU threads and neighbor-list skins.
    let threads = if spec.engine.threads == 0 {
        std::thread::available_parallelism().map_or(1, |n| n.get())
    } else {
        spec.engine.threads
    };
    let real_units = spec.units == Units::Real;
    let [skin, skin_outer, skin_inner] = list_skins(&spec, &built, backend);

    built
        .system
        .set_neighbor_list(if backend == Backend::AllPairs {
            None
        } else {
            Some(skin)
        });

    let mut barostat = make_barostat(&spec, &built);
    if spec.integrator.equil_steps > 0
        && let Err(msg) = equilibrate(
            &mut built,
            &spec,
            threads,
            skin_outer,
            skin_inner,
            &mut barostat,
        )
    {
        print_diagnostics(
            &[Diagnostic::new(
                "runtime_error",
                "$.integrator.equil_steps",
                msg,
                None,
            )],
            as_json,
        );
        return 1;
    }

    let acfg = analysis_config(&spec);
    let mut rec = match Recorder::new(&acfg, &built.system, threads, spec.output.print_every) {
        Ok(r) => r,
        Err(e) => {
            print_diagnostics(
                &[Diagnostic::new("analysis_error", "$.analysis", e, None)],
                as_json,
            );
            return 1;
        }
    };

    // Prepare trajectory output file (truncate if exists).
    let traj_path = spec.output.trajectory.as_deref().map(PathBuf::from);
    if let Some(ref p) = traj_path
        && let Err(e) = fs::write(p, "")
    {
        print_diagnostics(
            &[Diagnostic::new(
                "io_error",
                "$.output.trajectory",
                format!("cannot create '{}': {e}", p.display()),
                None,
            )],
            as_json,
        );
        return 1;
    }

    let p = *built.system.params();
    let kick = if acfg.half_step { 0.5 * p.dt } else { 0.0 };
    let bath = if spec.integrator.thermostat.csvr {
        let t_target = spec
            .integrator
            .thermostat
            .temperature
            .unwrap_or(spec.system.temperature);
        let tau_t = spec
            .integrator
            .thermostat
            .tau
            .unwrap_or(if real_units { 0.1 } else { 0.5 });
        Some(
            Csvr::for_system(
                &built.system,
                t_target,
                tau_t,
                spec.integrator.thermostat.every,
                spec.integrator.comm_every,
                spec.system.seed,
            )
            .with_half_steps(kick),
        )
    } else {
        None
    };

    if !as_json {
        println!(
            "# rattle | {} | N={} box={} rc={:.4} dt={} backend={}",
            built.model_summary,
            built.system.len(),
            box_label(p.box_len),
            p.cutoff,
            p.dt,
            backend_name(backend)
        );
        if let Some(mc) = &built.mc {
            println!("# {}", mc.text());
        }
        let volume = match (&barostat, real_units) {
            (None, _) => String::new(),
            (Some(_), true) => format!(" {:>13}", "V(nm^3)"),
            (Some(_), false) => format!(" {:>13}", "V*"),
        };
        if real_units {
            println!(
                "{:>8} {:>9} {:>13} {:>13} {:>13} {:>9} {:>11}{volume}",
                "step", "t(ps)", "KE(kJ/mol)", "PE(kJ/mol)", "Etot(kJ/mol)", "T(K)", "P(bar)"
            );
        } else {
            println!(
                "{:>8} {:>9} {:>13} {:>13} {:>13} {:>9} {:>11}{volume}",
                "step", "t*", "KE*", "PE*", "Etot*", "T*", "P*"
            );
        }
    }

    let summary = match run_engine(
        backend,
        &spec,
        &mut built,
        &mut rec,
        bath,
        threads,
        skin,
        skin_outer,
        skin_inner,
        kick,
        traj_path.as_deref(),
        as_json,
        &mut barostat,
    ) {
        Ok(s) => s,
        Err(msg) => {
            let code = if msg.starts_with("the engines ") {
                "engine_check_failed"
            } else {
                "runtime_error"
            };
            print_diagnostics(&[Diagnostic::new(code, "$", msg, None)], as_json);
            return 1;
        }
    };

    // Write analysis outputs.
    let (analysis_text, analysis_files) = rec.finish();
    for (path, contents) in analysis_files {
        if let Err(e) = fs::write(&path, contents) {
            let msg = format!("failed to write analysis file '{path}': {e}");
            print_diagnostics(
                &[Diagnostic::new("io_error", "$.analysis.out", msg, None)],
                as_json,
            );
            return 1;
        }
    }
    if !as_json && !analysis_text.is_empty() {
        print!("{analysis_text}");
    }

    // Write optional final coordinate file in any supported standard format.
    if let Some(ref out_str) = spec.output.write_final {
        let out_path = Path::new(out_str);
        let write_res = match CoordFormat::from_path(out_path) {
            Ok(CoordFormat::State) => {
                let text = state_file(&mut built.system);
                fs::write(out_path, text).map_err(|e| format!("write '{out_str}': {e}"))
            }
            Ok(_) => {
                let st = snapshot_structure(
                    &format!("rattle final step={}", summary.steps),
                    built.system.params().box_len,
                    built.system.positions(),
                    built.system.velocities(),
                    built.system.charges(),
                    &built.meta,
                    built.has_coulomb,
                );
                write_structure(out_path, &st, real_units)
            }
            Err(e) => Err(e),
        };
        if let Err(e) = write_res {
            print_diagnostics(
                &[Diagnostic::new("io_error", "$.output.write_final", e, None)],
                as_json,
            );
            return 1;
        }
    }

    // The files have the state at the end, which helps to find the cause. But the results are not correct.
    if let Err(msg) = summary.end_check {
        let hint =
            "Do not use the results. Use the backend 'cpu-f64', and send us the input.".to_string();
        print_diagnostics(
            &[Diagnostic::new(
                "engine_check_failed",
                "$.engine.backend",
                msg,
                Some(hint),
            )],
            as_json,
        );
        return 1;
    }

    if as_json {
        print_summary_json(&summary, &built);
    } else {
        println!();
        if spec.integrator.thermostat.csvr {
            println!("# heat from the thermostat: {:.6}", summary.heat);
        }
        if let Some([mean, width, part]) = summary.volume {
            println!(
                "# volume: {mean:.6} (standard deviation {width:.6}), accepted moves {:.1} %",
                100.0 * part
            );
        }
        if let Some(nsd) = summary.ns_per_day {
            println!(
                "# summary ({} steps, {}): <KE>={:.6} <PE>={:.6} <T>={:.5} <P>={:.5} max|dE/E0|={:.3e} |P_cm|={:.3e} wall_s={:.4} ({:.2} ns/day)",
                summary.steps,
                summary.backend,
                summary.mean_ke,
                summary.mean_pe,
                summary.mean_temp,
                summary.mean_press,
                summary.max_rel_drift,
                summary.momentum_norm,
                summary.wall_s,
                nsd,
            );
        } else {
            println!(
                "# summary ({} steps, {}): <KE>={:.6} <PE>={:.6} <T>={:.5} <P>={:.5} max|dE/E0|={:.3e} |P_cm|={:.3e} wall_s={:.4} ({:.1} steps/s)",
                summary.steps,
                summary.backend,
                summary.mean_ke,
                summary.mean_pe,
                summary.mean_temp,
                summary.mean_press,
                summary.max_rel_drift,
                summary.momentum_norm,
                summary.wall_s,
                summary.steps_per_sec,
            );
        }
    }
    0
}

/// The barostat of the input. Its temperature is that of the thermostat.
fn make_barostat(spec: &SimulationSpec, built: &BuiltSimulation) -> Option<Barostat> {
    let b = spec.integrator.barostat.as_ref()?;
    let t = spec.integrator.thermostat.temperature;
    let scale = if spec.units == Units::Real {
        md::topology::BAR_PER_KJ_MOL_NM3
    } else {
        1.0
    };
    Some(Barostat::new(
        b.pressure / scale,
        built.system.kb() * t.unwrap_or(spec.system.temperature),
        b.every,
        b.scaling,
        [built.molecules.clone(), built.joined.clone()],
        spec.system.seed,
    ))
}

/// Brings the system to its temperature with the thermostat `csvr` and the engine `cpu-f64`. Each scaling comes after 5 steps, because a
/// lattice of molecules gets hot very quickly.
fn equilibrate(
    built: &mut BuiltSimulation,
    spec: &SimulationSpec,
    threads: usize,
    skin_outer: f64,
    skin_inner: f64,
    barostat: &mut Option<Barostat>,
) -> Result<(), String> {
    let real_units = spec.units == Units::Real;
    let tau = spec
        .integrator
        .equil_tau
        .unwrap_or(if real_units { 0.1 } else { 0.5 });
    // `two-stage` calculates the forces two times in a step, and this velocity Verlet only one time. Thus it needs half the step.
    let parts = if spec.integrator.kind == IntegratorKind::TwoStage {
        2
    } else {
        1
    };
    let usual = *built.system.params();
    let dt = usual.dt / parts as f64;
    let mut params = usual;
    params.dt = dt;
    built.system.set_pair_params(params);
    let mut cl = ClusterSystemF64::from_system(&built.system, skin_outer, skin_inner);
    built.system.set_pair_params(usual);
    cl.set_comm_every(100);
    cl.set_deterministic(spec.engine.deterministic);
    cl.set_thermostat(
        Csvr::for_system(
            &built.system,
            spec.system.temperature,
            tau,
            5,
            100,
            spec.system.seed.wrapping_add(1),
        )
        .with_half_steps(0.5 * dt),
    );
    cl.metrics();
    let mut engine: Box<dyn Engine> = Box::new(ClusterF64 {
        system: cl,
        threads,
        name: "cpu-f64",
        old: None,
    });
    // The equilibration has the temperature of the start, and the thermostat of the simulation can have a different one.
    let usual_kt = barostat.as_ref().map(|b| b.kt);
    if let Some(b) = barostat {
        b.adapt = true;
        b.kt = built.system.kb() * spec.system.temperature;
    }
    let mut done = 0;
    let steps = parts * spec.integrator.equil_steps;
    let most = barostat.as_ref().map_or(1000, |b| b.every);
    while done < steps {
        let n = (steps - done).min(most);
        let m = engine.advance(n, barostat.is_some())?;
        done += n;
        let n_dof = built.system.n_dof() as f64;
        let v = engine.velocities();
        let ke2 = v.iter().enumerate();
        let ke2: f64 = ke2
            .map(|(i, v)| built.system.mass_of(i) * v.norm_sq())
            .sum();
        let t = ke2 / (n_dof * built.system.kb());
        // The thermostat keeps the temperature near its value. A much higher temperature comes from atoms that are too near.
        if !t.is_finite() || t > 100.0 * spec.system.temperature {
            return Err(format!(
                "the equilibration became unstable before step {} (use a smaller dt, or inspect the start structure)",
                done / parts
            ));
        }
        if let (Some(b), Some(m)) = (barostat.as_mut(), m)
            && n == most
        {
            b.attempt(&mut built.system, &mut engine, m.potential_energy)?;
        }
    }
    if let (Some(b), Some(kt)) = (barostat.as_mut(), usual_kt) {
        b.restart();
        b.kt = kt;
    }
    built
        .system
        .set_positions_and_velocities(engine.positions(), engine.velocities());
    built.system.zero_momentum();
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_engine(
    backend: Backend,
    spec: &SimulationSpec,
    built: &mut BuiltSimulation,
    rec: &mut Recorder,
    bath: Option<Csvr>,
    threads: usize,
    skin: f64,
    skin_outer: f64,
    skin_inner: f64,
    kick: f64,
    traj_path: Option<&Path>,
    as_json: bool,
    barostat: &mut Option<Barostat>,
) -> Result<RunSummary, String> {
    let real_units = spec.units == Units::Real;
    let p = *built.system.params();
    let print_every = spec.output.print_every;
    let traj_every = if traj_path.is_some() {
        spec.output.trajectory_every
    } else {
        0
    };
    let [sample_every, _] = rec.intervals();
    let last = spec.integrator.steps;
    let charges_snapshot = built.system.charges().to_vec();
    let has_coulomb = built.has_coulomb;

    let append_traj = |step: usize,
                       box_len: Vec3,
                       pos: &[Vec3],
                       vel: &[Vec3],
                       built_meta: &[builder::AtomMeta]|
     -> Result<(), String> {
        let Some(path) = traj_path else {
            return Ok(());
        };
        let st = snapshot_structure(
            &format!("step={step}"),
            box_len,
            pos,
            vel,
            &charges_snapshot,
            built_meta,
            has_coulomb,
        );
        let text = match CoordFormat::from_path(path)? {
            CoordFormat::Gro => formats::format_gro(&st)?,
            // Each frame is one model of the file.
            CoordFormat::Pdb => {
                let text = formats::format_pdb(&st, real_units)?;
                let frame = step / traj_every.max(1);
                let atoms = text.trim_end_matches("END\n");
                format!("MODEL {frame:>8}\n{atoms}ENDMDL\n")
            }
            CoordFormat::Xyz => formats::format_xyz(&st, real_units),
            CoordFormat::State => formats::format_state(&st)?,
        };
        let mut f = OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .map_err(|e| format!("append '{}': {e}", path.display()))?;
        f.write_all(text.as_bytes())
            .map_err(|e| format!("write '{}': {e}", path.display()))
    };

    let skins = [skin, skin_outer, skin_inner];
    let mut backend = backend;
    let mut made = make_engine(backend, spec, &built.system, bath, threads, skins);
    if let Err(msg) = &made
        && spec.engine.backend == Backend::Auto
        && matches!(backend, Backend::Vulkan | Backend::Cuda)
    {
        // For example, the box is too small for the pair list of the GPU.
        eprintln!(
            "note: {} cannot calculate this system ({msg}), thus 'auto' uses cpu-f32",
            backend_name(backend)
        );
        backend = Backend::CpuF32;
        made = make_engine(backend, spec, &built.system, bath, threads, skins);
    }
    let mut engine = made?;
    if !matches!(backend, Backend::AllPairs) {
        // This system has only the start state now. Without its pair list, it uses less memory.
        built.system.set_neighbor_list(Some(skin));
    }
    let name = engine.name();
    let m0 = engine.metrics()?;
    let e0 = m0.total_energy;
    let half = |m: StepMetrics, engine: &mut dyn Engine, system: &md::System| {
        let forces = engine.step_forces()?;
        Ok::<_, String>(system.half_step_metrics(
            m,
            kick,
            &engine.positions(),
            &engine.velocities(),
            &forces,
        ))
    };
    let half0 = half(m0, &mut *engine, &built.system)?;
    if !as_json {
        let volume = barostat.as_ref().map(|_| built.system.params().volume());
        print_step(0, 0.0, half0, volume);
    }
    check_stable(0, half0)?;
    let self_check = spec.engine.self_check;
    let mut start_check = None;
    if self_check {
        start_check = compare(&built.system, &*engine, &m0, 0)?;
    }
    let mut sums = [0.0_f64; 5];
    let mut n_samples = 0usize;
    let mut max_abs_de = 0.0_f64;
    let mut last_metrics = m0;
    let mut last_half = half0;
    if sample_every > 0 {
        rec.sample(0, &engine.positions(), &engine.velocities());
    }
    let t0 = Instant::now();
    let mut last_check = Instant::now();
    let mut done = 0usize;
    // The sums of the volume and of its square, and their number.
    let mut volumes = [0.0_f64; 3];
    while done < last {
        let next = if engine.energy_each_step() {
            done + 1
        } else {
            let every = barostat.as_ref().map_or(0, |b| b.every);
            next_stop(done, last, &[print_every, sample_every, traj_every, every])
        };
        let row = next % print_every == 0 || next == last;
        let volume_move = barostat.as_ref().is_some_and(|b| next % b.every == 0);
        let metrics = engine.advance(next - done, row || volume_move)?;
        done = next;
        if sample_every > 0 && done % sample_every == 0 {
            rec.sample(done, &engine.positions(), &engine.velocities());
        }
        if traj_every > 0 && done % traj_every == 0 {
            let l = built.system.params().box_len;
            append_traj(
                done,
                l,
                &engine.positions(),
                &engine.velocities(),
                &built.meta,
            )?;
        }
        // The results of this step are for the box before the move of the barostat.
        let volume = built.system.params().volume();
        let given = engine.bath_energy() + barostat.as_ref().map_or(0.0, |b| b.work);
        let m = match metrics {
            Some(m) => Some((m, half(m, &mut *engine, &built.system)?)),
            None => None,
        };
        // A long simulation must not continue for hours after an error.
        let examine = self_check && spec.engine.list_move == 1.0;
        if let Some((m_full, _)) = &m
            && examine
            && row
            && done < last
            && last_check.elapsed().as_secs() >= CHECK_SECONDS
        {
            compare(&built.system, &*engine, m_full, done)?;
            last_check = Instant::now();
        }
        if let (true, Some(b), Some((m, _))) = (volume_move, barostat.as_mut(), &m) {
            volumes[0] += volume;
            volumes[1] += volume * volume;
            volumes[2] += 1.0;
            if done < last {
                b.attempt(&mut built.system, &mut engine, m.potential_energy)?;
            }
        }
        let Some((m_full, m)) = m else { continue };
        max_abs_de = max_abs_de.max((m_full.total_energy - given - e0).abs());
        last_metrics = m_full;
        last_half = m;
        sums[0] += m.kinetic_energy;
        sums[1] += m.potential_energy;
        sums[2] += m.temperature;
        sums[3] += m.pressure;
        sums[4] += m_full.temperature;
        n_samples += 1;
        if row && !as_json {
            print_step(
                done,
                (done as f64) * p.dt,
                m,
                barostat.as_ref().map(|_| volume),
            );
        }
        check_stable(done, m)?;
    }
    let wall_s = t0.elapsed().as_secs_f64();
    // With `list_move` above 1, the list possibly does not have all pairs. This is the decision of the user.
    let mut end_check = Ok(None);
    if self_check && done > 0 && spec.engine.list_move == 1.0 {
        end_check = compare(&built.system, &*engine, &last_metrics, done);
    }
    let momentum = engine.momentum();
    built
        .system
        .set_positions_and_velocities(engine.positions(), engine.velocities());
    let mut summary = make_summary(
        name,
        real_units,
        built.system.len(),
        built.system.n_dof(),
        done,
        p.dt,
        sums,
        n_samples,
        half0,
        e0,
        max_abs_de,
        momentum,
        wall_s,
        last_metrics.potential_energy,
        last_metrics.virial,
    );
    summary.final_temp = last_half.temperature;
    summary.final_press = last_half.pressure;
    summary.heat = engine.bath_energy();
    summary.start_check = start_check;
    summary.end_check = end_check;
    if let Some(b) = barostat.as_ref().filter(|_| volumes[2] > 0.0) {
        let mean = volumes[0] / volumes[2];
        let width = (volumes[1] / volumes[2] - mean * mean).max(0.0).sqrt();
        summary.volume = Some([mean, width, b.part()]);
    }
    Ok(summary)
}

/// The skin of the pair list of a GPU engine, and the steps between two checks of the list.
fn gpu_skin(spec: &SimulationSpec, system: &md::System) -> (f64, usize) {
    let t = system.topology();
    let molecules = t.is_some_and(|t| t.has_settle() || !t.bonds.is_empty());
    let usual = match (spec.units, molecules) {
        (Units::Real, true) => 0.14,
        (Units::Real, false) => 0.15,
        _ => 0.45,
    };
    let rigid = t.is_some_and(|t| t.has_settle());
    (spec.engine.skin.unwrap_or(usual), if rigid { 2 } else { 4 })
}

/// The largest distance from an atom of water to the point for the pair list in the GPU engines (`site_max` in `vulkan_md.rs`).
fn gpu_site(system: &md::System) -> f64 {
    let Some(t) = system.topology() else {
        return 0.0;
    };
    let (d_oh, d_hh, more) = if let Some(s) = t.settles.first() {
        let p = &t.settle_params[s.param_idx];
        (p.d_oh, p.d_hh, 0.0025)
    } else if let (Some(b), Some(a)) = (t.bonds.first(), t.angles.first()) {
        (b.r0, 2.0 * b.r0 * (0.5 * a.theta0).sin(), 0.0238)
    } else {
        return 0.0;
    };
    let height = (d_oh * d_oh - 0.25 * d_hh * d_hh).max(0.0).sqrt();
    let center = 0.5 * height;
    center.max((0.25 * d_hh * d_hh + (height - center).powi(2)).sqrt()) + more
}

/// Makes the engine for `backend` from the start state, with all options of the specification.
fn make_engine(
    backend: Backend,
    spec: &SimulationSpec,
    system: &md::System,
    bath: Option<Csvr>,
    threads: usize,
    [skin, skin_outer, skin_inner]: [f64; 3],
) -> Result<Box<dyn Engine>, String> {
    let pme_every = spec.electrostatics.pme_every;
    let comm_every = spec.integrator.comm_every;
    let two_stage = (spec.integrator.kind == IntegratorKind::TwoStage).then(|| {
        let lambda = spec.integrator.lambda.unwrap_or(TWO_STAGE_MIN_ERROR_LAMBDA);
        Integrator::TwoStage { lambda }
    });
    #[cfg(any(gpu, cuda))]
    let (gpu_skin, nstlist) = gpu_skin(spec, system);
    // The two GPU engines have the same functions, but no common type.
    #[cfg(any(gpu, cuda))]
    macro_rules! configure {
        ($gpu:ident) => {
            if let Some(i) = two_stage {
                $gpu.set_integrator(i)?;
            }
            if pme_every > 1 {
                $gpu.set_pme_every(pme_every)?;
            }
            $gpu.set_comm_every(comm_every);
            $gpu.set_list_move(spec.engine.list_move);
            if let Some(b) = bath {
                $gpu.set_thermostat(b)?;
            }
        };
    }
    match backend {
        Backend::CpuF32 => {
            let mut cl = ClusterSystemF32::from_system(system, skin_outer, skin_inner);
            let mixed = spec.engine.precision == Precision::Mixed;
            if mixed {
                cl = cl.with_mixed_precision(system);
            }
            if let Some(i) = two_stage {
                cl.set_integrator(i);
            }
            cl.set_deterministic(spec.engine.deterministic);
            cl.set_comm_every(comm_every);
            cl.set_list_move(spec.engine.list_move);
            cl.set_pme_every(pme_every)?;
            if let Some(b) = bath {
                cl.set_thermostat(b);
            }
            Ok(Box::new(ClusterF32 {
                system: cl,
                threads,
                name: if mixed { "cpu-f32-mixed" } else { "cpu-f32" },
                old: None,
            }))
        }
        Backend::CpuF64 => {
            let mut cl = ClusterSystemF64::from_system(system, skin_outer, skin_inner);
            if let Some(i) = two_stage {
                cl.set_integrator(i);
            }
            cl.set_deterministic(spec.engine.deterministic);
            cl.set_comm_every(comm_every);
            cl.set_list_move(spec.engine.list_move);
            cl.set_pme_every(pme_every)?;
            if let Some(b) = bath {
                cl.set_thermostat(b);
            }
            Ok(Box::new(ClusterF64 {
                system: cl,
                threads,
                name: "cpu-f64",
                old: None,
            }))
        }
        Backend::Nlist | Backend::AllPairs => {
            let list = (backend == Backend::Nlist).then_some(skin);
            let name = backend_name(backend);
            let integrator = two_stage.unwrap_or(Integrator::VelocityVerlet);
            Ok(Box::new(Scalar::new(
                system, list, bath, comm_every, name, integrator, pme_every,
            )))
        }
        #[cfg(gpu)]
        Backend::Vulkan | Backend::Gpu => {
            let spv_dir = find_spv_dir(spec.engine.spv_dir.as_deref()).ok_or_else(|| {
                "cannot find compiled SPIR-V shaders (set engine.spv_dir or RATTLE_SPV_DIR)"
                    .to_string()
            })?;
            let index = spec.engine.gpu_index;
            let mut gpu = VulkanMdSystem::from_system_on_device(
                system, &spv_dir, gpu_skin, nstlist, 50, index, 0,
            )?;
            configure!(gpu);
            Ok(Box::new(engines::Vulkan {
                system: gpu,
                thermostat: bath.is_some(),
            }))
        }
        #[cfg(not(gpu))]
        Backend::Vulkan | Backend::Gpu => {
            Err("Vulkan GPU support is not enabled in this binary".to_string())
        }
        #[cfg(cuda)]
        Backend::Cuda => {
            let index = spec.engine.gpu_index;
            let mut gpu =
                CudaMdSystem::from_system_on_device(system, gpu_skin, nstlist, 50, index, 0)?;
            configure!(gpu);
            Ok(Box::new(engines::Cuda {
                system: gpu,
                thermostat: bath.is_some(),
            }))
        }
        #[cfg(not(cuda))]
        Backend::Cuda => Err("CUDA GPU support is not enabled in this binary".to_string()),
        Backend::Auto => Err("internal error: unresolved auto backend".to_string()),
    }
}

#[allow(clippy::too_many_arguments)]
fn make_summary(
    backend: String,
    real_units: bool,
    n_atoms: usize,
    n_dof: usize,
    steps: usize,
    dt: f64,
    sums: [f64; 5],
    n_samples: usize,
    m0: StepMetrics,
    e0: f64,
    max_abs_de: f64,
    momentum_norm: f64,
    wall_s: f64,
    final_pe: f64,
    final_virial: f64,
) -> RunSummary {
    let (mean_ke, mean_pe, mean_temp, mean_press, mean_t_full) = if n_samples > 0 {
        let d = n_samples as f64;
        (
            sums[0] / d,
            sums[1] / d,
            sums[2] / d,
            sums[3] / d,
            sums[4] / d,
        )
    } else {
        (
            m0.kinetic_energy,
            m0.potential_energy,
            m0.temperature,
            m0.pressure,
            m0.temperature,
        )
    };
    let steps_per_sec = if wall_s > 0.0 && steps > 0 {
        (steps as f64) / wall_s
    } else {
        0.0
    };
    let ns_per_day = if real_units && steps_per_sec > 0.0 {
        Some(steps_per_sec * dt * 86.4)
    } else {
        None
    };
    RunSummary {
        backend,
        units: if real_units { "real" } else { "lj" },
        n_atoms,
        n_dof,
        steps,
        dt,
        mean_ke,
        mean_pe,
        mean_temp,
        mean_press,
        mean_t_full,
        e0,
        max_rel_drift: max_abs_de / e0.abs().max(1.0),
        momentum_norm,
        wall_s,
        steps_per_sec,
        ns_per_day,
        final_pe,
        final_virial,
        final_temp: m0.temperature,
        final_press: m0.pressure,
        heat: 0.0,
        start_check: None,
        end_check: Ok(None),
        volume: None,
    }
}

fn print_step(step: usize, time: f64, m: StepMetrics, volume: Option<f64>) {
    let volume = volume.map_or(String::new(), |v| format!(" {v:>13.6}"));
    println!(
        "{step:>8} {time:>9.3} {:>13.6} {:>13.6} {:>13.6} {:>9.4} {:>11.4}{volume}",
        m.kinetic_energy, m.potential_energy, m.total_energy, m.temperature, m.pressure
    );
}

fn check_stable(step: usize, m: StepMetrics) -> Result<(), String> {
    let finite = m.total_energy.is_finite() && m.temperature.is_finite() && m.pressure.is_finite();
    if !finite || m.temperature > 1.0e7 {
        Err(format!(
            "simulation became unstable at step {step} (Etot={}, T={})",
            m.total_energy, m.temperature
        ))
    } else {
        Ok(())
    }
}

fn print_summary_json(s: &RunSummary, built: &BuiltSimulation) {
    let b = built.system.params().box_len;
    let mut out = String::from("{\"ok\":true,\"backend\":");
    write_json_string(&s.backend, &mut out);
    out.push_str(",\"units\":");
    write_json_string(s.units, &mut out);
    out.push_str(",\"model\":");
    write_json_string(&built.model_summary, &mut out);
    out.push_str(&format!(
        ",\"n_atoms\":{},\"n_dof\":{},\"box\":[{},{},{}],\"steps\":{},\"dt\":{}",
        s.n_atoms, s.n_dof, b.x, b.y, b.z, s.steps, s.dt
    ));
    if let Some(mc) = &built.mc {
        out.push_str(&format!(",\"mc_start\":{}", mc.json()));
    }
    for (name, value) in [
        ("e0", s.e0),
        ("mean_ke", s.mean_ke),
        ("mean_pe", s.mean_pe),
        ("mean_temperature", s.mean_temp),
        ("mean_pressure", s.mean_press),
        ("mean_t_full", s.mean_t_full),
        ("final_pe", s.final_pe),
        ("final_virial", s.final_virial),
        ("final_temperature", s.final_temp),
        ("final_pressure", s.final_press),
        ("heat", s.heat),
        ("max_rel_energy_drift", s.max_rel_drift),
        ("momentum_norm", s.momentum_norm),
        ("wall_s", s.wall_s),
        ("steps_per_sec", s.steps_per_sec),
    ] {
        // JSON has no text for a value that is not finite.
        if value.is_finite() {
            out.push_str(&format!(",\"{name}\":{value:.12e}"));
        } else {
            out.push_str(&format!(",\"{name}\":null"));
        }
    }
    if let Some([mean, width, part]) = s.volume {
        out.push_str(&format!(
            ",\"mean_volume\":{mean:.12e},\"volume_deviation\":{width:.12e},\"volume_accepted\":{part:.4}"
        ));
    }
    for (name, check) in [
        ("start_check", s.start_check),
        ("end_check", s.end_check.as_ref().ok().copied().flatten()),
    ] {
        if let Some(d) = check {
            out.push_str(&format!(
                ",\"{name}\":{{\"energy\":{:.3e},\"virial\":{:.3e},\"force\":{:.3e},\"atom\":{},\"atom_force\":{:.3e}}}",
                d.energy, d.virial, d.force, d.atom + 1, d.atom_force
            ));
        }
    }
    if let Some(nsd) = s.ns_per_day {
        out.push_str(&format!(",\"ns_per_day\":{nsd:.4}"));
    } else {
        out.push_str(",\"ns_per_day\":null");
    }
    out.push('}');
    println!("{out}");
}
