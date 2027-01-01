//! Unified `rattle` command-line interface for declarative molecular dynamics simulations.
//!
//! Subcommands:
//! - `rattle run <spec.toml|spec.json> [overrides]` — validate, build, and execute a simulation.
//! - `rattle check <spec.toml|spec.json> [--json]` — run schema and physics pre-flight checks.
//! - `rattle convert <in> <out> [--units real|lj]` — convert `.gro`, `.pdb`, `.xyz`, `.extxyz`, `.state`.
//! - `rattle schema` — print the JSON Schema (`schema/simulation.schema.json`).
//! - `rattle features` — print the engines in this program.

mod builder;
mod formats;
mod parse;
mod spec;

use builder::{BuiltSimulation, build_simulation, snapshot_structure};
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
use md_gpu::VulkanMdSystem;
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
        "features" => {
            let gpu = if cfg!(gpu) { " vulkan" } else { "" };
            let cuda = if cfg!(cuda) { " cuda" } else { "" };
            println!("cpu{gpu}{cuda}");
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
        if coordinates && let Err(e) = CoordFormat::from_path(path) {
            add("unsupported_format", e);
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
    if let Err(e) = analysis_config(spec).check() {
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
fn is_gpu_compatible(built: &BuiltSimulation) -> Result<(), String> {
    let Some(t) = built.system.topology() else {
        return Ok(());
    };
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
        is_gpu_water(t, built.system.charges())?;
    }
    Ok(())
}

fn is_gpu_water(t: &md::Topology, charges: &[f64]) -> Result<(), String> {
    let no = |why: &str| Err(format!("{why}: this system runs on CPU"));
    let rigid = t.has_settle();
    if rigid && !(t.bonds.is_empty() && t.angles.is_empty()) {
        return no("the GPU engines do not support rigid water with flexible molecules");
    }
    let sites = if t.vsites.is_empty() { 3 } else { 4 };
    let n_mol = if rigid {
        t.settles.len()
    } else {
        t.angles.len()
    };
    let n_water = sites * n_mol;
    let n_atoms = t.atom_type_of.len();
    let same_molecules = (0..n_mol).all(|m| {
        let o = m * sites;
        let bonded = if rigid {
            let (s, first) = (&t.settles[m], &t.settles[0]);
            (s.o, s.h1, s.h2) == (o, o + 1, o + 2) && {
                let (a, b) = (
                    &t.settle_params[s.param_idx],
                    &t.settle_params[first.param_idx],
                );
                (a.d_oh, a.d_hh) == (b.d_oh, b.d_hh)
            }
        } else {
            let a = &t.angles[m];
            let b = t.bonds.get(2 * m..2 * m + 2);
            (a.i.min(a.k), a.j, a.i.max(a.k)) == (o + 1, o, o + 2)
                && (a.theta0, a.ktheta) == (t.angles[0].theta0, t.angles[0].ktheta)
                && b.is_some_and(|b| {
                    b.iter().zip([o + 1, o + 2]).all(|(b, h)| {
                        (b.i.min(b.j), b.i.max(b.j)) == (o, h)
                            && (b.r0, b.kb) == (t.bonds[0].r0, t.bonds[0].kb)
                    })
                })
        };
        bonded
            && o + sites <= n_atoms
            && (0..sites).all(|k| {
                t.atom_type_of[o + k] == t.atom_type_of[k]
                    && charges[o + k] == charges[k]
                    && t.masses[o + k] == t.masses[k]
            })
    });
    if n_mol == 0
        || !same_molecules
        || (!rigid && t.bonds.len() != 2 * n_mol)
        || !(t.vsites.is_empty() || t.vsites.len() == n_mol)
    {
        return no(
            "the GPU engines need water molecules with the same geometry and charges, and the oxygen first",
        );
    }
    if n_atoms > n_water && !rigid {
        return no("the GPU engines support ions only with rigid water");
    }
    if t.exclusions.iter().any(|&(_, j)| j >= n_water) {
        return no("the GPU engines support only water molecules and single ions");
    }
    let nt = t.n_types();
    let has_lj = |k: usize| {
        let a = t.atom_type_of[k] as usize;
        (0..nt).any(|b| t.c12_tab[a * nt + b] > 0.0 || t.c6_tab[a * nt + b] > 0.0)
    };
    if (1..sites).any(has_lj) || t.main_lj_type != Some(t.atom_type_of[0]) {
        return no("the GPU engines support Lennard-Jones forces only on the first site of water");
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
                && is_gpu_compatible(built).is_ok()
            {
                #[cfg(cuda)]
                if spec.engine.spv_dir.is_none() && is_cuda_available() {
                    return Ok(Backend::Cuda);
                }
                #[cfg(gpu)]
                if find_spv_dir(spec.engine.spv_dir.as_deref()).is_some() {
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
            if let Err(msg) = is_gpu_compatible(built) {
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
                if let Err(msg) = is_gpu_compatible(built) {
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
                if let Err(msg) = is_gpu_compatible(built) {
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
                spec.engine.backend = match v.as_str() {
                    "auto" => Backend::Auto,
                    "cpu-f32" => Backend::CpuF32,
                    "cpu-f64" => Backend::CpuF64,
                    "nlist" => Backend::Nlist,
                    "all-pairs" => Backend::AllPairs,
                    "gpu" => Backend::Gpu,
                    "vulkan" => Backend::Vulkan,
                    "cuda" => Backend::Cuda,
                    other => {
                        eprintln!("error: unknown --backend '{other}'");
                        return 2;
                    }
                };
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
    let is_rigid = built.system.topology().is_some_and(|t| t.has_settle());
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

    built
        .system
        .set_neighbor_list(if backend == Backend::AllPairs {
            None
        } else {
            Some(skin)
        });

    if spec.integrator.equil_steps > 0
        && let Err(msg) = equilibrate(&mut built, &spec, threads, skin_outer, skin_inner)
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
        if real_units {
            println!(
                "{:>8} {:>9} {:>13} {:>13} {:>13} {:>9} {:>11}",
                "step", "t(ps)", "KE(kJ/mol)", "PE(kJ/mol)", "Etot(kJ/mol)", "T(K)", "P(bar)"
            );
        } else {
            println!(
                "{:>8} {:>9} {:>13} {:>13} {:>13} {:>9} {:>11}",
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
    ) {
        Ok(s) => s,
        Err(msg) => {
            print_diagnostics(&[Diagnostic::new("runtime_error", "$", msg, None)], as_json);
            return 1;
        }
    };

    // Write analysis outputs.
    let (analysis_text, analysis_files) = rec.finish();
    for (path, contents) in analysis_files {
        if let Err(e) = fs::write(&path, contents) {
            eprintln!("error: failed to write analysis file '{path}': {e}");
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

    if as_json {
        print_summary_json(&summary, &built);
    } else {
        println!();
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

/// Brings the system to its temperature with the thermostat `csvr` and the engine `cpu-f64`. Each scaling comes after 5 steps, because a
/// lattice of molecules gets hot very quickly.
fn equilibrate(
    built: &mut BuiltSimulation,
    spec: &SimulationSpec,
    threads: usize,
    skin_outer: f64,
    skin_inner: f64,
) -> Result<(), String> {
    let real_units = spec.units == Units::Real;
    let tau = spec
        .integrator
        .equil_tau
        .unwrap_or(if real_units { 0.1 } else { 0.5 });
    let dt = built.system.params().dt;
    let mut cl = ClusterSystemF64::from_system(&built.system, skin_outer, skin_inner);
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
    let mut done = 0;
    while done < spec.integrator.equil_steps {
        let n = (spec.integrator.equil_steps - done).min(1000);
        cl.advance(n, threads);
        done += n;
        let t = 2.0 * cl.kinetic_energy();
        if !t.is_finite() {
            return Err(format!(
                "the equilibration became unstable before step {done} (use a smaller dt, or inspect the start structure)"
            ));
        }
    }
    built.system.set_positions_and_velocities(
        cl.positions_by_original_id(),
        cl.velocities_by_original_id(),
    );
    built.system.zero_momentum();
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_engine(
    backend: Backend,
    spec: &SimulationSpec,
    built: &mut BuiltSimulation,
    rec: &mut Recorder,
    mut bath: Option<Csvr>,
    threads: usize,
    skin: f64,
    skin_outer: f64,
    skin_inner: f64,
    kick: f64,
    traj_path: Option<&Path>,
    as_json: bool,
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
                       pos: &[Vec3],
                       vel: &[Vec3],
                       built_meta: &[builder::AtomMeta]|
     -> Result<(), String> {
        let Some(path) = traj_path else {
            return Ok(());
        };
        let st = snapshot_structure(
            &format!("step={step}"),
            p.box_len,
            pos,
            vel,
            &charges_snapshot,
            built_meta,
            has_coulomb,
        );
        let text = match CoordFormat::from_path(path)? {
            CoordFormat::Gro => formats::format_gro(&st),
            // Each frame is one model of the file.
            CoordFormat::Pdb => {
                let text = formats::format_pdb(&st, real_units);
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

    match backend {
        Backend::CpuF32 => {
            let mut cl = ClusterSystemF32::from_system(&built.system, skin_outer, skin_inner);
            if spec.engine.precision == Precision::Mixed {
                cl = cl.with_mixed_precision(&built.system);
            }
            cl.set_deterministic(spec.engine.deterministic);
            cl.set_comm_every(spec.integrator.comm_every);
            cl.set_list_move(spec.engine.list_move);
            if spec.integrator.kind == IntegratorKind::TwoStage {
                cl.set_integrator(Integrator::TwoStage {
                    lambda: spec.integrator.lambda.unwrap_or(TWO_STAGE_MIN_ERROR_LAMBDA),
                });
            }
            if spec.electrostatics.pme_every > 1 {
                cl.set_pme_every(spec.electrostatics.pme_every)?;
            }
            built.system.set_neighbor_list(Some(skin));
            if let Some(b) = bath.take() {
                cl.set_thermostat(b);
            }
            let m0 = cl.metrics();
            let e0 = m0.total_energy;
            let half0 = built.system.half_step_metrics(
                m0,
                kick,
                &cl.positions_by_original_id(),
                &cl.velocities_by_original_id(),
                &cl.step_forces_by_original_id(),
            );
            if !as_json {
                print_step(0, 0.0, half0);
            }
            check_stable(0, half0)?;
            let mut sums = [0.0_f64; 5];
            let mut n_samples = 0usize;
            let mut max_abs_de = 0.0_f64;
            let mut last_pe = m0.potential_energy;
            let mut last_vir = m0.virial;
            if sample_every > 0 {
                rec.sample(
                    0,
                    &cl.positions_by_original_id(),
                    &cl.velocities_by_original_id(),
                );
            }
            let t0 = Instant::now();
            let mut done = 0usize;
            while done < last {
                let next = next_stop(done, last, &[print_every, sample_every, traj_every]);
                let row = next % print_every == 0 || next == last;
                let metrics = if row {
                    Some(cl.run_nve_parallel(next - done, threads))
                } else {
                    cl.advance(next - done, threads);
                    None
                };
                done = next;
                if sample_every > 0 && done % sample_every == 0 {
                    rec.sample(
                        done,
                        &cl.positions_by_original_id(),
                        &cl.velocities_by_original_id(),
                    );
                }
                if traj_every > 0 && done % traj_every == 0 {
                    append_traj(
                        done,
                        &cl.positions_by_original_id(),
                        &cl.velocities_by_original_id(),
                        &built.meta,
                    )?;
                }
                if let Some(m_full) = metrics {
                    let q = cl.bath_energy().unwrap_or(0.0);
                    max_abs_de = max_abs_de.max((m_full.total_energy - q - e0).abs());
                    last_pe = m_full.potential_energy;
                    last_vir = m_full.virial;
                    let m = built.system.half_step_metrics(
                        m_full,
                        kick,
                        &cl.positions_by_original_id(),
                        &cl.velocities_by_original_id(),
                        &cl.step_forces_by_original_id(),
                    );
                    sums[0] += m.kinetic_energy;
                    sums[1] += m.potential_energy;
                    sums[2] += m.temperature;
                    sums[3] += m.pressure;
                    sums[4] += m_full.temperature;
                    n_samples += 1;
                    if !as_json {
                        print_step(done, (done as f64) * p.dt, m);
                    }
                    check_stable(done, m)?;
                }
            }
            let wall_s = t0.elapsed().as_secs_f64();
            let mom = cl.total_momentum().norm();
            built.system.set_positions_and_velocities(
                cl.positions_by_original_id(),
                cl.velocities_by_original_id(),
            );
            Ok(make_summary(
                if cl.is_mixed_precision() {
                    "cpu-f32-mixed".to_string()
                } else {
                    "cpu-f32".to_string()
                },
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
                mom,
                wall_s,
                last_pe,
                last_vir,
            ))
        }
        Backend::CpuF64 => {
            let mut cl = ClusterSystemF64::from_system(&built.system, skin_outer, skin_inner);
            cl.set_deterministic(spec.engine.deterministic);
            cl.set_comm_every(spec.integrator.comm_every);
            cl.set_list_move(spec.engine.list_move);
            if spec.electrostatics.pme_every > 1 {
                cl.set_pme_every(spec.electrostatics.pme_every)?;
            }
            built.system.set_neighbor_list(Some(skin));
            if let Some(b) = bath.take() {
                cl.set_thermostat(b);
            }
            let m0 = cl.metrics();
            let e0 = m0.total_energy;
            let half0 = built.system.half_step_metrics(
                m0,
                kick,
                &cl.positions_by_original_id(),
                &cl.velocities_by_original_id(),
                &cl.step_forces_by_original_id(),
            );
            if !as_json {
                print_step(0, 0.0, half0);
            }
            check_stable(0, half0)?;
            let mut sums = [0.0_f64; 5];
            let mut n_samples = 0usize;
            let mut max_abs_de = 0.0_f64;
            let mut last_pe = m0.potential_energy;
            let mut last_vir = m0.virial;
            if sample_every > 0 {
                rec.sample(
                    0,
                    &cl.positions_by_original_id(),
                    &cl.velocities_by_original_id(),
                );
            }
            let t0 = Instant::now();
            let mut done = 0usize;
            while done < last {
                let next = next_stop(done, last, &[print_every, sample_every, traj_every]);
                let row = next % print_every == 0 || next == last;
                let metrics = if row {
                    Some(cl.run_nve_parallel(next - done, threads))
                } else {
                    cl.advance(next - done, threads);
                    None
                };
                done = next;
                if sample_every > 0 && done % sample_every == 0 {
                    rec.sample(
                        done,
                        &cl.positions_by_original_id(),
                        &cl.velocities_by_original_id(),
                    );
                }
                if traj_every > 0 && done % traj_every == 0 {
                    append_traj(
                        done,
                        &cl.positions_by_original_id(),
                        &cl.velocities_by_original_id(),
                        &built.meta,
                    )?;
                }
                if let Some(m_full) = metrics {
                    let q = cl.bath_energy().unwrap_or(0.0);
                    max_abs_de = max_abs_de.max((m_full.total_energy - q - e0).abs());
                    last_pe = m_full.potential_energy;
                    last_vir = m_full.virial;
                    let m = built.system.half_step_metrics(
                        m_full,
                        kick,
                        &cl.positions_by_original_id(),
                        &cl.velocities_by_original_id(),
                        &cl.step_forces_by_original_id(),
                    );
                    sums[0] += m.kinetic_energy;
                    sums[1] += m.potential_energy;
                    sums[2] += m.temperature;
                    sums[3] += m.pressure;
                    sums[4] += m_full.temperature;
                    n_samples += 1;
                    if !as_json {
                        print_step(done, (done as f64) * p.dt, m);
                    }
                    check_stable(done, m)?;
                }
            }
            let wall_s = t0.elapsed().as_secs_f64();
            let mom = cl.total_momentum().norm();
            built.system.set_positions_and_velocities(
                cl.positions_by_original_id(),
                cl.velocities_by_original_id(),
            );
            Ok(make_summary(
                "cpu-f64".to_string(),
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
                mom,
                wall_s,
                last_pe,
                last_vir,
            ))
        }
        Backend::Nlist | Backend::AllPairs => {
            let (pe0, vir_pairs) = built.system.compute_forces();
            let vir0 = vir_pairs + built.system.constraint_virial();
            let ke0 = built.system.kinetic_energy();
            let t0_val = built.system.instantaneous_temperature();
            let p0 = if built.system.topology().is_some() {
                ((2.0 * ke0 + vir0) / (3.0 * p.volume())) * built.system.pressure_scale()
            } else {
                ((built.system.len() as f64) * t0_val + vir0 / 3.0) / p.volume()
            };
            let m0 = StepMetrics {
                kinetic_energy: ke0,
                potential_energy: pe0,
                total_energy: ke0 + pe0,
                temperature: t0_val,
                pressure: p0,
                virial: vir0,
            };
            let half0 = built.system.half_step_metrics(
                m0,
                kick,
                built.system.positions(),
                built.system.velocities(),
                built.system.forces(),
            );
            if !as_json {
                print_step(0, 0.0, half0);
            }
            check_stable(0, half0)?;
            let e0 = m0.total_energy;
            let mut sums = [0.0_f64; 5];
            let mut n_samples = 0usize;
            let mut max_abs_de = 0.0_f64;
            let mut last_pe = pe0;
            let mut last_vir = vir0;
            if sample_every > 0 {
                rec.sample(0, built.system.positions(), built.system.velocities());
            }
            let t_start = Instant::now();
            for step in 1..=last {
                let m_full = built.system.step_velocity_verlet();
                if spec.integrator.comm_every > 0 && step % spec.integrator.comm_every == 0 {
                    built.system.zero_momentum();
                }
                let q = bath.map_or(0.0, |b| b.q_bath());
                max_abs_de = max_abs_de.max((m_full.total_energy - q - e0).abs());
                last_pe = m_full.potential_energy;
                last_vir = m_full.virial;
                let m = built.system.half_step_metrics(
                    m_full,
                    kick,
                    built.system.positions(),
                    built.system.velocities(),
                    built.system.forces(),
                );
                sums[0] += m.kinetic_energy;
                sums[1] += m.potential_energy;
                sums[2] += m.temperature;
                sums[3] += m.pressure;
                sums[4] += m_full.temperature;
                n_samples += 1;
                if sample_every > 0 && step % sample_every == 0 {
                    rec.sample(step, built.system.positions(), built.system.velocities());
                }
                if traj_every > 0 && step % traj_every == 0 {
                    append_traj(
                        step,
                        built.system.positions(),
                        built.system.velocities(),
                        &built.meta,
                    )?;
                }
                if !as_json && (step % print_every == 0 || step == last) {
                    print_step(step, (step as f64) * p.dt, m);
                }
                check_stable(step, m)?;
                if let Some(b) = bath.as_mut()
                    && let Some(draw) = b.tick()
                {
                    let ke = built.system.kinetic_energy();
                    let extra = built
                        .system
                        .half_step_terms(
                            b.kick(),
                            built.system.positions(),
                            built.system.velocities(),
                            built.system.forces(),
                        )
                        .0;
                    built
                        .system
                        .scale_velocities(draw.half_step_factor(ke, extra));
                    b.add_heat(ke, built.system.kinetic_energy());
                }
            }
            let wall_s = t_start.elapsed().as_secs_f64();
            Ok(make_summary(
                backend_name(backend).to_string(),
                real_units,
                built.system.len(),
                built.system.n_dof(),
                last,
                p.dt,
                sums,
                n_samples,
                half0,
                e0,
                max_abs_de,
                built.system.total_momentum().norm(),
                wall_s,
                last_pe,
                last_vir,
            ))
        }
        #[cfg(gpu)]
        Backend::Vulkan | Backend::Gpu => {
            let spv_dir = find_spv_dir(spec.engine.spv_dir.as_deref()).ok_or_else(|| {
                "cannot find compiled SPIR-V shaders (set engine.spv_dir or RATTLE_SPV_DIR)"
                    .to_string()
            })?;
            let is_water = built
                .system
                .topology()
                .is_some_and(|t| t.has_settle() || !t.bonds.is_empty());
            let gpu_skin = spec.engine.skin.unwrap_or(if real_units {
                if is_water { 0.14 } else { 0.15 }
            } else {
                0.45
            });
            let is_rigid = built.system.topology().is_some_and(|t| t.has_settle());
            let nstlist = if is_rigid { 2 } else { 4 };
            let mut gpu = VulkanMdSystem::from_system_on_device(
                &built.system,
                &spv_dir,
                gpu_skin,
                nstlist,
                50,
                spec.engine.gpu_index,
                0,
            )?;
            if spec.integrator.kind == IntegratorKind::TwoStage {
                gpu.set_integrator(Integrator::TwoStage {
                    lambda: spec.integrator.lambda.unwrap_or(TWO_STAGE_MIN_ERROR_LAMBDA),
                })?;
            }
            if spec.electrostatics.pme_every > 1 {
                gpu.set_pme_every(spec.electrostatics.pme_every)?;
            }
            gpu.set_comm_every(spec.integrator.comm_every);
            gpu.set_list_move(spec.engine.list_move);
            if let Some(b) = bath.take() {
                gpu.set_thermostat(b)?;
            }
            let m0 = gpu.metrics();
            let e0 = m0.total_energy;
            let half0 = built.system.half_step_metrics(
                m0,
                kick,
                &gpu.positions(),
                &gpu.velocities(),
                &gpu.forces(),
            );
            if !as_json {
                print_step(0, 0.0, half0);
            }
            check_stable(0, half0)?;
            let mut sums = [0.0_f64; 5];
            let mut n_samples = 0usize;
            let mut max_abs_de = 0.0_f64;
            let mut last_pe = m0.potential_energy;
            let mut last_vir = m0.virial;
            if sample_every > 0 {
                rec.sample(0, &gpu.positions(), &gpu.velocities());
            }
            let t0 = Instant::now();
            let mut done = 0usize;
            while done < last {
                let next = next_stop(done, last, &[print_every, sample_every, traj_every]);
                let row = next % print_every == 0 || next == last;
                gpu.advance(next - done, row)?;
                done = next;
                if sample_every > 0 && done % sample_every == 0 {
                    rec.sample(done, &gpu.positions(), &gpu.velocities());
                }
                if traj_every > 0 && done % traj_every == 0 {
                    append_traj(done, &gpu.positions(), &gpu.velocities(), &built.meta)?;
                }
                if row {
                    let m_full = gpu.metrics();
                    let q = if spec.integrator.thermostat.csvr {
                        gpu.bath_energy()
                    } else {
                        0.0
                    };
                    max_abs_de = max_abs_de.max((m_full.total_energy - q - e0).abs());
                    last_pe = m_full.potential_energy;
                    last_vir = m_full.virial;
                    let m = built.system.half_step_metrics(
                        m_full,
                        kick,
                        &gpu.positions(),
                        &gpu.velocities(),
                        &gpu.forces(),
                    );
                    sums[0] += m.kinetic_energy;
                    sums[1] += m.potential_energy;
                    sums[2] += m.temperature;
                    sums[3] += m.pressure;
                    sums[4] += m_full.temperature;
                    n_samples += 1;
                    if !as_json {
                        print_step(done, (done as f64) * p.dt, m);
                    }
                    check_stable(done, m)?;
                }
            }
            let wall_s = t0.elapsed().as_secs_f64();
            let mom = gpu.total_momentum().norm();
            let dev = gpu.device_name().to_string();
            built
                .system
                .set_positions_and_velocities(gpu.positions(), gpu.velocities());
            Ok(make_summary(
                format!("vulkan ({dev})"),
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
                mom,
                wall_s,
                last_pe,
                last_vir,
            ))
        }
        #[cfg(not(gpu))]
        Backend::Vulkan | Backend::Gpu => {
            Err("Vulkan GPU support is not enabled in this binary".to_string())
        }
        #[cfg(cuda)]
        Backend::Cuda => {
            let is_water = built
                .system
                .topology()
                .is_some_and(|t| t.has_settle() || !t.bonds.is_empty());
            let gpu_skin = spec.engine.skin.unwrap_or(if real_units {
                if is_water { 0.14 } else { 0.15 }
            } else {
                0.45
            });
            let is_rigid = built.system.topology().is_some_and(|t| t.has_settle());
            let nstlist = if is_rigid { 2 } else { 4 };
            let mut gpu = CudaMdSystem::from_system_on_device(
                &built.system,
                gpu_skin,
                nstlist,
                50,
                spec.engine.gpu_index,
                0,
            )?;
            if spec.integrator.kind == IntegratorKind::TwoStage {
                gpu.set_integrator(Integrator::TwoStage {
                    lambda: spec.integrator.lambda.unwrap_or(TWO_STAGE_MIN_ERROR_LAMBDA),
                })?;
            }
            if spec.electrostatics.pme_every > 1 {
                gpu.set_pme_every(spec.electrostatics.pme_every)?;
            }
            gpu.set_comm_every(spec.integrator.comm_every);
            gpu.set_list_move(spec.engine.list_move);
            if let Some(b) = bath.take() {
                gpu.set_thermostat(b)?;
            }
            let m0 = gpu.metrics();
            let e0 = m0.total_energy;
            let half0 = built.system.half_step_metrics(
                m0,
                kick,
                &gpu.positions(),
                &gpu.velocities(),
                &gpu.forces(),
            );
            if !as_json {
                print_step(0, 0.0, half0);
            }
            check_stable(0, half0)?;
            let mut sums = [0.0_f64; 5];
            let mut n_samples = 0usize;
            let mut max_abs_de = 0.0_f64;
            let mut last_pe = m0.potential_energy;
            let mut last_vir = m0.virial;
            if sample_every > 0 {
                rec.sample(0, &gpu.positions(), &gpu.velocities());
            }
            let t0 = Instant::now();
            let mut done = 0usize;
            while done < last {
                let next = next_stop(done, last, &[print_every, sample_every, traj_every]);
                let row = next % print_every == 0 || next == last;
                gpu.advance(next - done, row)?;
                done = next;
                if sample_every > 0 && done % sample_every == 0 {
                    rec.sample(done, &gpu.positions(), &gpu.velocities());
                }
                if traj_every > 0 && done % traj_every == 0 {
                    append_traj(done, &gpu.positions(), &gpu.velocities(), &built.meta)?;
                }
                if row {
                    let m_full = gpu.metrics();
                    let q = if spec.integrator.thermostat.csvr {
                        gpu.bath_energy()
                    } else {
                        0.0
                    };
                    max_abs_de = max_abs_de.max((m_full.total_energy - q - e0).abs());
                    last_pe = m_full.potential_energy;
                    last_vir = m_full.virial;
                    let m = built.system.half_step_metrics(
                        m_full,
                        kick,
                        &gpu.positions(),
                        &gpu.velocities(),
                        &gpu.forces(),
                    );
                    sums[0] += m.kinetic_energy;
                    sums[1] += m.potential_energy;
                    sums[2] += m.temperature;
                    sums[3] += m.pressure;
                    sums[4] += m_full.temperature;
                    n_samples += 1;
                    if !as_json {
                        print_step(done, (done as f64) * p.dt, m);
                    }
                    check_stable(done, m)?;
                }
            }
            let wall_s = t0.elapsed().as_secs_f64();
            let mom = gpu.total_momentum().norm();
            let dev = gpu.device_name().to_string();
            built
                .system
                .set_positions_and_velocities(gpu.positions(), gpu.velocities());
            Ok(make_summary(
                format!("cuda ({dev})"),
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
                mom,
                wall_s,
                last_pe,
                last_vir,
            ))
        }
        #[cfg(not(cuda))]
        Backend::Cuda => Err("CUDA GPU support is not enabled in this binary".to_string()),
        Backend::Auto => unreachable!(),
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
    }
}

fn print_step(step: usize, time: f64, m: StepMetrics) {
    println!(
        "{step:>8} {time:>9.3} {:>13.6} {:>13.6} {:>13.6} {:>9.4} {:>11.4}",
        m.kinetic_energy, m.potential_energy, m.total_energy, m.temperature, m.pressure
    );
}

fn check_stable(step: usize, m: StepMetrics) -> Result<(), String> {
    if !m.total_energy.is_finite() || m.temperature > 1.0e7 {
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
    for (name, value) in [
        ("e0", s.e0),
        ("mean_ke", s.mean_ke),
        ("mean_pe", s.mean_pe),
        ("mean_temperature", s.mean_temp),
        ("mean_pressure", s.mean_press),
        ("mean_t_full", s.mean_t_full),
        ("final_pe", s.final_pe),
        ("final_virial", s.final_virial),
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
    if let Some(nsd) = s.ns_per_day {
        out.push_str(&format!(",\"ns_per_day\":{nsd:.4}"));
    } else {
        out.push_str(",\"ns_per_day\":null");
    }
    out.push('}');
    println!("{out}");
}
