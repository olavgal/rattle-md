//! Typed representation and strict validator for `rattle` simulation specifications.
//!
//! All field names and constraints match `schema/simulation.schema.json`. Validation returns
//! structured [`Diagnostic`] entries so both human users and local LLMs can repair invalid
//! specifications reliably.

use crate::barostat::Scaling;
use crate::parse::{Value, write_json_string};

#[derive(Clone, Debug)]
pub struct Diagnostic {
    pub code: String,
    pub path: String,
    pub message: String,
    pub hint: Option<String>,
}

impl Diagnostic {
    pub fn new(
        code: impl Into<String>,
        path: impl Into<String>,
        message: impl Into<String>,
        hint: Option<String>,
    ) -> Self {
        Self {
            code: code.into(),
            path: path.into(),
            message: message.into(),
            hint,
        }
    }

    pub fn to_json(&self) -> String {
        let mut out = String::from("{\"code\":");
        write_json_string(&self.code, &mut out);
        out.push_str(",\"path\":");
        write_json_string(&self.path, &mut out);
        out.push_str(",\"message\":");
        write_json_string(&self.message, &mut out);
        if let Some(h) = &self.hint {
            out.push_str(",\"hint\":");
            write_json_string(h, &mut out);
        }
        out.push('}');
        out
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Units {
    Real,
    Lj,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    Auto,
    CpuF32,
    CpuF64,
    Nlist,
    AllPairs,
    Gpu,
    Vulkan,
    Cuda,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    F32,
    Mixed,
    F64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Potential {
    LjCut,
    LjSpline,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CombiningRule {
    LorentzBerthelot,
    Geometric,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ElectrostaticsMethod {
    Auto,
    None,
    Pme,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IntegratorKind {
    VelocityVerlet,
    TwoStage,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputFormat {
    Text,
    Json,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AnalysisMode {
    None,
    Slab,
    SphereDroplet,
    SphereBubble,
    CylinderLiquid,
    CylinderVapor,
}

#[derive(Clone, Debug)]
pub struct EngineSpec {
    pub backend: Backend,
    pub precision: Precision,
    /// `true`: the specification gives the precision.
    pub precision_set: bool,
    pub threads: usize,
    pub deterministic: bool,
    pub list_move: f64,
    /// Compares the forces with a different engine at the first and the last step.
    pub self_check: bool,
    pub skin: Option<f64>,
    pub skin_outer: Option<f64>,
    pub skin_inner: Option<f64>,
    pub gpu_index: Option<usize>,
    pub spv_dir: Option<String>,
}

impl Default for EngineSpec {
    fn default() -> Self {
        Self {
            backend: Backend::Auto,
            precision: Precision::F32,
            precision_set: false,
            threads: 0,
            deterministic: false,
            list_move: 1.0,
            self_check: true,
            skin: None,
            skin_outer: None,
            skin_inner: None,
            gpu_index: None,
            spv_dir: None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct SpeciesSpec {
    pub name: String,
    pub mass: f64,
    pub sigma: f64,
    pub epsilon: f64,
    pub charge: f64,
}

#[derive(Clone, Debug)]
pub struct PairOverrideSpec {
    pub a: String,
    pub b: String,
    pub sigma: f64,
    pub epsilon: f64,
}

/// The bonds of `[ bonds ]` that get a constant length, as with `constraints` in GROMACS.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConstantBonds {
    None,
    /// The bonds of each atom with a name that starts with `H`.
    Hydrogen,
    All,
}

#[derive(Clone, Debug)]
pub struct ForceFieldSpec {
    pub potential: Potential,
    pub cutoff: f64,
    /// `None`: the rule of `[ defaults ]` in the topology, or Lorentz-Berthelot.
    pub combining: Option<CombiningRule>,
    /// The bonds that get a constant length, in addition to `[ constraints ]`.
    pub constraints: ConstantBonds,
    pub include: Vec<String>,
    pub species: Vec<SpeciesSpec>,
    pub pairs: Vec<PairOverrideSpec>,
}

#[derive(Clone, Debug)]
pub struct ElectrostaticsSpec {
    pub method: ElectrostaticsMethod,
    pub rtol: f64,
    pub alpha: Option<f64>,
    pub grid: Option<[usize; 3]>,
    pub fourier_spacing: Option<f64>,
    pub coulomb_const: Option<f64>,
    pub pme_every: usize,
}

impl Default for ElectrostaticsSpec {
    fn default() -> Self {
        Self {
            method: ElectrostaticsMethod::Auto,
            rtol: md::DEFAULT_PME_RTOL,
            alpha: None,
            grid: None,
            fourier_spacing: None,
            coulomb_const: None,
            pme_every: 1,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ComponentSpec {
    pub molecule: String,
    pub count: usize,
}

#[derive(Clone, Debug)]
pub struct SystemSpec {
    pub structure: Option<String>,
    pub box_len: Option<[f64; 3]>,
    pub density: Option<f64>,
    pub enlarge_box: Option<[f64; 3]>,
    pub temperature: f64,
    pub temperature_set: bool,
    pub seed: u64,
    /// The number of Monte Carlo moves of each molecule before the start. Without a value, they only remove the overlaps of a lattice.
    pub mc_sweeps: Option<usize>,
    pub components: Vec<ComponentSpec>,
}

#[derive(Clone, Debug)]
pub struct ThermostatSpec {
    pub csvr: bool,
    pub temperature: Option<f64>,
    pub tau: Option<f64>,
    pub every: usize,
}

impl Default for ThermostatSpec {
    fn default() -> Self {
        Self {
            csvr: false,
            temperature: None,
            tau: None,
            every: 10,
        }
    }
}

/// The Monte Carlo barostat (see `barostat.rs`).
#[derive(Clone, Copy, Debug)]
pub struct BarostatSpec {
    /// In `bar`, or in LJ units.
    pub pressure: f64,
    pub every: usize,
    pub scaling: Scaling,
}

#[derive(Clone, Debug)]
pub struct IntegratorSpec {
    pub kind: IntegratorKind,
    pub dt: f64,
    pub equil_steps: usize,
    pub equil_tau: Option<f64>,
    pub steps: usize,
    pub comm_every: usize,
    pub lambda: Option<f64>,
    pub thermostat: ThermostatSpec,
    pub barostat: Option<BarostatSpec>,
}

#[derive(Clone, Debug)]
pub struct OutputSpec {
    pub print_every: usize,
    pub format: OutputFormat,
    pub write_final: Option<String>,
    pub trajectory: Option<String>,
    pub trajectory_every: usize,
}

impl Default for OutputSpec {
    fn default() -> Self {
        Self {
            print_every: 100,
            format: OutputFormat::Text,
            write_final: None,
            trajectory: None,
            trajectory_every: 100,
        }
    }
}

#[derive(Clone, Debug)]
pub struct AnalysisSpec {
    pub sample_every: usize,
    pub pressure_tensor: bool,
    pub mode: AnalysisMode,
    pub bin_width: f64,
    pub widom: usize,
    pub out: Option<String>,
}

impl Default for AnalysisSpec {
    fn default() -> Self {
        Self {
            sample_every: 0,
            pressure_tensor: false,
            mode: AnalysisMode::None,
            bin_width: 0.2,
            widom: 0,
            out: None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct SimulationSpec {
    pub units: Units,
    pub engine: EngineSpec,
    pub forcefield: ForceFieldSpec,
    pub electrostatics: ElectrostaticsSpec,
    pub system: SystemSpec,
    pub integrator: IntegratorSpec,
    pub output: OutputSpec,
    pub analysis: AnalysisSpec,
}

/// A larger number is an error in the input. The system would use more memory than a computer has.
const MAX_MOLECULES: i64 = 50_000_000;

impl SimulationSpec {
    /// Parses and validates a [`Value`] against `schema/simulation.schema.json`.
    pub fn from_value(root: &Value) -> Result<Self, Vec<Diagnostic>> {
        let mut errs = Vec::new();
        let Some(entries) = root.as_table() else {
            errs.push(Diagnostic::new(
                "invalid_root",
                "$",
                "specification root must be a table or JSON object",
                None,
            ));
            return Err(errs);
        };
        reject_unknown(
            entries,
            "$",
            &[
                "units",
                "engine",
                "forcefield",
                "electrostatics",
                "system",
                "integrator",
                "output",
                "analysis",
            ],
            &mut errs,
        );

        let units = match req_str(root, "units", "$.units", &mut errs) {
            Some("real") => Units::Real,
            Some("lj") => Units::Lj,
            Some(other) => {
                errs.push(Diagnostic::new(
                    "invalid_enum",
                    "$.units",
                    format!("unknown units '{other}'"),
                    Some("Use \"real\" or \"lj\".".to_string()),
                ));
                Units::Real
            }
            None => Units::Real,
        };

        let engine = match root.get("engine") {
            Some(v) => parse_engine(v, &mut errs),
            None => EngineSpec::default(),
        };

        let forcefield = match root.get("forcefield") {
            Some(v) => parse_forcefield(v, &mut errs),
            None => {
                errs.push(Diagnostic::new(
                    "missing_field",
                    "$.forcefield",
                    "missing required section 'forcefield'",
                    None,
                ));
                ForceFieldSpec {
                    potential: Potential::LjCut,
                    cutoff: 1.0,
                    combining: None,
                    constraints: ConstantBonds::None,
                    include: Vec::new(),
                    species: Vec::new(),
                    pairs: Vec::new(),
                }
            }
        };

        let electrostatics = match root.get("electrostatics") {
            Some(v) => parse_electrostatics(v, &mut errs),
            None => ElectrostaticsSpec::default(),
        };

        let system = match root.get("system") {
            Some(v) => parse_system(v, units, &mut errs),
            None => {
                errs.push(Diagnostic::new(
                    "missing_field",
                    "$.system",
                    "missing required section 'system'",
                    None,
                ));
                SystemSpec {
                    structure: None,
                    box_len: None,
                    density: None,
                    enlarge_box: None,
                    temperature: 300.0,
                    temperature_set: false,
                    seed: 42,
                    mc_sweeps: None,
                    components: Vec::new(),
                }
            }
        };

        let integrator = match root.get("integrator") {
            Some(v) => parse_integrator(v, &mut errs),
            None => {
                errs.push(Diagnostic::new(
                    "missing_field",
                    "$.integrator",
                    "missing required section 'integrator'",
                    None,
                ));
                IntegratorSpec {
                    kind: IntegratorKind::VelocityVerlet,
                    dt: 0.002,
                    equil_steps: 0,
                    equil_tau: None,
                    steps: 0,
                    comm_every: 100,
                    lambda: None,
                    thermostat: ThermostatSpec::default(),
                    barostat: None,
                }
            }
        };

        let output = match root.get("output") {
            Some(v) => parse_output(v, &mut errs),
            None => OutputSpec::default(),
        };

        let analysis = match root.get("analysis") {
            Some(v) => parse_analysis(v, &mut errs),
            None => AnalysisSpec::default(),
        };

        let spec = Self {
            units,
            engine,
            forcefield,
            electrostatics,
            system,
            integrator,
            output,
            analysis,
        };
        // `validate` comes after the options of the command line, which can correct a value of the file.
        if errs.is_empty() { Ok(spec) } else { Err(errs) }
    }

    /// The rules that connect two or more sections. The options of the command line change the specification, thus `run` uses this also after
    /// them.
    pub fn validate(&self) -> Vec<Diagnostic> {
        let mut errs = Vec::new();
        let SimulationSpec {
            engine,
            electrostatics,
            system,
            integrator,
            output,
            analysis,
            ..
        } = self;
        // Cross-section semantic checks.
        if system.structure.is_none() && system.components.is_empty() {
            errs.push(Diagnostic::new(
                "missing_system_source",
                "$.system",
                "system must provide either 'structure' or 'components'",
                Some("Set system.structure to a .gro/.pdb/.xyz/.state file or list system.components.".to_string()),
            ));
        }
        if system.structure.is_none() && system.box_len.is_none() && system.density.is_none() {
            errs.push(Diagnostic::new(
                "missing_box_or_density",
                "$.system",
                "building a system from 'components' requires either 'box' or 'density'",
                Some("Specify system.box = [Lx, Ly, Lz] or system.density.".to_string()),
            ));
        }
        if integrator.kind == IntegratorKind::TwoStage
            && electrostatics.pme_every > 1
            && !electrostatics.pme_every.is_multiple_of(2)
        {
            errs.push(Diagnostic::new(
                "invalid_pme_every_two_stage",
                "$.electrostatics.pme_every",
                "two-stage integration with 'pme_every > 1' requires an even pme_every",
                Some("Set electrostatics.pme_every = 2 (or 4).".to_string()),
            ));
        }
        if integrator.lambda.is_some() && integrator.kind != IntegratorKind::TwoStage {
            errs.push(Diagnostic::new(
                "unexpected_lambda",
                "$.integrator.lambda",
                "'lambda' is only valid when integrator.type is 'two-stage'",
                None,
            ));
        }
        if integrator.thermostat.csvr {
            let t = integrator
                .thermostat
                .temperature
                .unwrap_or(system.temperature);
            if !(t.is_finite() && t > 0.0) {
                errs.push(Diagnostic::new(
                    "invalid_thermostat_temp",
                    "$.integrator.thermostat.temperature",
                    "CSVR thermostat requires a positive target temperature",
                    None,
                ));
            }
        }
        if let Some(b) = &integrator.barostat {
            if !integrator.thermostat.csvr {
                errs.push(Diagnostic::new(
                    "barostat_without_thermostat",
                    "$.integrator.barostat",
                    "a constant pressure needs a constant temperature",
                    Some("Add integrator.thermostat with type = \"csvr\".".to_string()),
                ));
            }
            if !b.every.is_multiple_of(electrostatics.pme_every) {
                errs.push(Diagnostic::new(
                    "invalid_range",
                    "$.integrator.barostat.every",
                    "barostat every must be a multiple of electrostatics.pme_every",
                    None,
                ));
            }
            if analysis.sample_every > 0 {
                errs.push(Diagnostic::new(
                    "barostat_with_analysis",
                    "$.analysis",
                    "the analysis needs a constant box",
                    Some(
                        "Use the barostat first, and then start from its final state without it."
                            .to_string(),
                    ),
                ));
            }
        }
        if engine.backend != Backend::Auto {
            errs.extend(self.validate_backend(engine.backend));
        } else if engine.precision == Precision::F64 {
            errs.extend(self.validate_backend(Backend::CpuF64));
        }
        if system.density.is_some() && (system.box_len.is_some() || system.structure.is_some()) {
            errs.push(Diagnostic::new(
                "unexpected_density",
                "$.system.density",
                "'density' sets the box only if there is no 'box' and no 'structure'",
                Some("Remove system.density, or the box and the structure.".to_string()),
            ));
        }
        if integrator.equil_steps > 0 && system.temperature <= 0.0 {
            errs.push(Diagnostic::new(
                "invalid_equil_temperature",
                "$.system.temperature",
                "the equilibration needs a temperature above zero",
                None,
            ));
        }
        // Between two calculations of PME, the velocities contain the force of PME for a longer time than the other forces. Thus the kinetic
        // energy, the pressure and the total energy are correct only at the steps with PME.
        let every = electrostatics.pme_every.max(1);
        let steps = match integrator.kind {
            IntegratorKind::TwoStage => every.div_ceil(2),
            IntegratorKind::VelocityVerlet => every,
        };
        for (path, value) in [
            ("$.integrator.steps", integrator.steps),
            (
                "$.integrator.thermostat.every",
                if integrator.thermostat.csvr {
                    integrator.thermostat.every
                } else {
                    0
                },
            ),
            ("$.output.print_every", output.print_every),
            (
                "$.output.trajectory_every",
                if output.trajectory.is_some() {
                    output.trajectory_every
                } else {
                    0
                },
            ),
            ("$.analysis.sample_every", analysis.sample_every),
        ] {
            if value % steps != 0 {
                errs.push(Diagnostic::new(
                    "invalid_pme_every_interval",
                    path,
                    format!("{value} is not a multiple of {steps}, the number of steps between two calculations of PME"),
                    Some(format!("Use {}.", value.next_multiple_of(steps))),
                ));
            }
        }
        let needs_samples = analysis.mode != AnalysisMode::None
            || analysis.pressure_tensor
            || analysis.widom > 0
            || analysis.out.is_some();
        if needs_samples && analysis.sample_every == 0 {
            errs.push(Diagnostic::new(
                "missing_sample_every",
                "$.analysis.sample_every",
                "the analysis needs sample_every >= 1",
                None,
            ));
        }
        errs
    }

    /// The rules for the backend that the simulation uses. `auto` is not a backend here.
    pub fn validate_backend(&self, backend: Backend) -> Vec<Diagnostic> {
        let mut errs = Vec::new();
        let e = &self.engine;
        let cluster = matches!(backend, Backend::CpuF32 | Backend::CpuF64);
        let gpu = matches!(backend, Backend::Gpu | Backend::Vulkan | Backend::Cuda);
        let scalar = matches!(backend, Backend::Nlist | Backend::AllPairs);
        let mut rule = |bad: bool, code: &str, path: &str, message: &str, hint: &str| {
            if bad {
                errs.push(Diagnostic::new(code, path, message, Some(hint.to_string())));
            }
        };
        rule(
            e.precision == Precision::Mixed && backend != Backend::CpuF32,
            "invalid_precision_backend",
            "$.engine.precision",
            "mixed precision is only supported with backend 'cpu-f32'",
            "Set engine.backend = \"cpu-f32\" or engine.precision = \"f32\".",
        );
        rule(
            e.precision == Precision::F64 && (gpu || backend == Backend::CpuF32),
            "invalid_precision_backend",
            "$.engine.precision",
            "precision 'f64' needs the backend 'cpu-f64', 'nlist' or 'all-pairs'",
            "Set engine.backend = \"cpu-f64\", or remove engine.precision.",
        );
        rule(
            e.precision_set
                && e.precision == Precision::F32
                && (scalar || backend == Backend::CpuF64),
            "invalid_precision_backend",
            "$.engine.precision",
            "this backend always uses the precision 'f64'",
            "Set engine.backend = \"cpu-f32\", or remove engine.precision.",
        );
        rule(
            e.skin.is_some() && (cluster || backend == Backend::AllPairs),
            "invalid_skin_backend",
            "$.engine.skin",
            "'cpu-f32' and 'cpu-f64' use skin_outer and skin_inner, and 'all-pairs' has no list",
            "Remove engine.skin, or use a different backend.",
        );
        rule(
            e.list_move != 1.0 && scalar,
            "invalid_list_move_backend",
            "$.engine.list_move",
            "'nlist' and 'all-pairs' do not use list_move",
            "Use a different backend, or remove engine.list_move.",
        );
        rule(
            (e.skin_outer.is_some() || e.skin_inner.is_some()) && !cluster,
            "invalid_skin_backend",
            "$.engine.skin_outer",
            "skin_outer and skin_inner are for 'cpu-f32' and 'cpu-f64'",
            "Use engine.skin for this backend.",
        );
        rule(
            e.deterministic && gpu,
            "invalid_deterministic_backend",
            "$.engine.deterministic",
            "a GPU does not give the same bits in each simulation",
            "Use a CPU backend, or remove engine.deterministic.",
        );
        errs
    }
}

fn reject_unknown(
    entries: &[(String, Value)],
    prefix: &str,
    allowed: &[&str],
    errs: &mut Vec<Diagnostic>,
) {
    for (k, _) in entries {
        if !allowed.contains(&k.as_str()) {
            errs.push(Diagnostic::new(
                "unknown_field",
                format!("{prefix}.{k}"),
                format!("unknown property '{k}'"),
                Some(format!("Allowed properties: {}", allowed.join(", "))),
            ));
        }
    }
}

fn req_str<'a>(
    node: &'a Value,
    key: &str,
    path: &str,
    errs: &mut Vec<Diagnostic>,
) -> Option<&'a str> {
    match node.get(key) {
        Some(v) => match v.as_str() {
            Some(s) if !s.is_empty() => Some(s),
            _ => {
                errs.push(Diagnostic::new(
                    "invalid_type",
                    path,
                    format!("'{key}' must be a non-empty string"),
                    None,
                ));
                None
            }
        },
        None => {
            errs.push(Diagnostic::new(
                "missing_field",
                path,
                format!("missing required property '{key}'"),
                None,
            ));
            None
        }
    }
}

fn opt_str<'a>(
    node: &'a Value,
    key: &str,
    path: &str,
    errs: &mut Vec<Diagnostic>,
) -> Option<&'a str> {
    let v = node.get(key)?;
    match v.as_str() {
        Some(s) => Some(s),
        None => {
            errs.push(Diagnostic::new(
                "invalid_type",
                path,
                format!("'{key}' must be a string"),
                None,
            ));
            None
        }
    }
}

fn opt_bool(
    node: &Value,
    key: &str,
    path: &str,
    default: bool,
    errs: &mut Vec<Diagnostic>,
) -> bool {
    match node.get(key) {
        None => default,
        Some(v) => match v.as_bool() {
            Some(b) => b,
            None => {
                errs.push(Diagnostic::new(
                    "invalid_type",
                    path,
                    format!("'{key}' must be a boolean"),
                    None,
                ));
                default
            }
        },
    }
}

fn req_f64(node: &Value, key: &str, path: &str, errs: &mut Vec<Diagnostic>) -> f64 {
    match node.get(key) {
        Some(v) => match v.as_f64() {
            Some(x) if x.is_finite() => x,
            _ => {
                errs.push(Diagnostic::new(
                    "invalid_type",
                    path,
                    format!("'{key}' must be a finite number"),
                    None,
                ));
                0.0
            }
        },
        None => {
            errs.push(Diagnostic::new(
                "missing_field",
                path,
                format!("missing required property '{key}'"),
                None,
            ));
            0.0
        }
    }
}

fn opt_f64(node: &Value, key: &str, path: &str, errs: &mut Vec<Diagnostic>) -> Option<f64> {
    let v = node.get(key)?;
    match v.as_f64() {
        Some(x) if x.is_finite() => Some(x),
        _ => {
            errs.push(Diagnostic::new(
                "invalid_type",
                path,
                format!("'{key}' must be a finite number"),
                None,
            ));
            None
        }
    }
}

fn opt_usize(
    node: &Value,
    key: &str,
    path: &str,
    default: usize,
    errs: &mut Vec<Diagnostic>,
) -> usize {
    match node.get(key) {
        None => default,
        Some(v) => match v.as_i64() {
            Some(n) if n >= 0 => n as usize,
            _ => {
                errs.push(Diagnostic::new(
                    "invalid_type",
                    path,
                    format!("'{key}' must be a non-negative integer"),
                    None,
                ));
                default
            }
        },
    }
}

fn opt_vec3(
    node: &Value,
    key: &str,
    path: &str,
    allow_zero: bool,
    errs: &mut Vec<Diagnostic>,
) -> Option<[f64; 3]> {
    let v = node.get(key)?;
    let Some(arr) = v.as_array() else {
        errs.push(Diagnostic::new(
            "invalid_type",
            path,
            format!("'{key}' must be a 3-element array [Lx, Ly, Lz]"),
            None,
        ));
        return None;
    };
    if arr.len() != 3 {
        errs.push(Diagnostic::new(
            "invalid_length",
            path,
            format!("'{key}' must have exactly 3 numbers"),
            None,
        ));
        return None;
    }
    let mut out = [0.0; 3];
    for i in 0..3 {
        match arr[i].as_f64() {
            Some(x) if x.is_finite() && (if allow_zero { x >= 0.0 } else { x > 0.0 }) => {
                out[i] = x;
            }
            _ => {
                errs.push(Diagnostic::new(
                    "invalid_range",
                    format!("{path}[{i}]"),
                    if allow_zero {
                        "box length must be >= 0"
                    } else {
                        "box length must be > 0"
                    },
                    None,
                ));
                return None;
            }
        }
    }
    Some(out)
}

fn parse_engine(v: &Value, errs: &mut Vec<Diagnostic>) -> EngineSpec {
    let mut out = EngineSpec::default();
    let Some(entries) = v.as_table() else {
        errs.push(Diagnostic::new(
            "invalid_type",
            "$.engine",
            "'engine' must be a table",
            None,
        ));
        return out;
    };
    reject_unknown(
        entries,
        "$.engine",
        &[
            "backend",
            "precision",
            "threads",
            "deterministic",
            "list_move",
            "self_check",
            "skin",
            "skin_outer",
            "skin_inner",
            "gpu_index",
            "spv_dir",
        ],
        errs,
    );
    if let Some(s) = opt_str(v, "backend", "$.engine.backend", errs) {
        out.backend = match s {
            "auto" => Backend::Auto,
            "cpu-f32" => Backend::CpuF32,
            "cpu-f64" => Backend::CpuF64,
            "nlist" => Backend::Nlist,
            "all-pairs" => Backend::AllPairs,
            "gpu" => Backend::Gpu,
            "vulkan" => Backend::Vulkan,
            "cuda" => Backend::Cuda,
            other => {
                errs.push(Diagnostic::new(
                    "invalid_enum",
                    "$.engine.backend",
                    format!("unknown backend '{other}'"),
                    Some(
                        "Use auto, cpu-f32, cpu-f64, nlist, all-pairs, gpu, vulkan, or cuda."
                            .to_string(),
                    ),
                ));
                Backend::Auto
            }
        };
    }
    if let Some(s) = opt_str(v, "precision", "$.engine.precision", errs) {
        out.precision_set = true;
        out.precision = match s {
            "f32" => Precision::F32,
            "mixed" => Precision::Mixed,
            "f64" => Precision::F64,
            other => {
                errs.push(Diagnostic::new(
                    "invalid_enum",
                    "$.engine.precision",
                    format!("unknown precision '{other}'"),
                    Some("Use f32, mixed, or f64.".to_string()),
                ));
                Precision::F32
            }
        };
    }
    out.threads = opt_usize(v, "threads", "$.engine.threads", 0, errs);
    out.deterministic = opt_bool(v, "deterministic", "$.engine.deterministic", false, errs);
    out.self_check = opt_bool(v, "self_check", "$.engine.self_check", true, errs);
    if let Some(lm) = opt_f64(v, "list_move", "$.engine.list_move", errs) {
        if (1.0..=10.0).contains(&lm) {
            out.list_move = lm;
        } else {
            errs.push(Diagnostic::new(
                "invalid_range",
                "$.engine.list_move",
                "list_move must be between 1.0 and 10.0",
                None,
            ));
        }
    }
    for (k, slot) in [
        ("skin", &mut out.skin),
        ("skin_outer", &mut out.skin_outer),
        ("skin_inner", &mut out.skin_inner),
    ] {
        if let Some(x) = opt_f64(v, k, &format!("$.engine.{k}"), errs) {
            if x > 0.0 {
                *slot = Some(x);
            } else {
                errs.push(Diagnostic::new(
                    "invalid_range",
                    format!("$.engine.{k}"),
                    format!("{k} must be > 0"),
                    None,
                ));
            }
        }
    }
    if v.get("gpu_index").is_some() {
        out.gpu_index = Some(opt_usize(v, "gpu_index", "$.engine.gpu_index", 0, errs));
    }
    out.spv_dir = opt_str(v, "spv_dir", "$.engine.spv_dir", errs).map(str::to_string);
    out
}

fn parse_forcefield(v: &Value, errs: &mut Vec<Diagnostic>) -> ForceFieldSpec {
    let mut out = ForceFieldSpec {
        potential: Potential::LjCut,
        cutoff: 1.0,
        combining: None,
        constraints: ConstantBonds::None,
        include: Vec::new(),
        species: Vec::new(),
        pairs: Vec::new(),
    };
    let Some(entries) = v.as_table() else {
        errs.push(Diagnostic::new(
            "invalid_type",
            "$.forcefield",
            "'forcefield' must be a table",
            None,
        ));
        return out;
    };
    reject_unknown(
        entries,
        "$.forcefield",
        &[
            "potential",
            "cutoff",
            "combining",
            "constraints",
            "include",
            "species",
            "pairs",
        ],
        errs,
    );
    if let Some(s) = opt_str(v, "potential", "$.forcefield.potential", errs) {
        out.potential = match s {
            "lj-cut" => Potential::LjCut,
            "lj-spline" => Potential::LjSpline,
            other => {
                errs.push(Diagnostic::new(
                    "invalid_enum",
                    "$.forcefield.potential",
                    format!("unknown potential '{other}'"),
                    Some("Use lj-cut or lj-spline.".to_string()),
                ));
                Potential::LjCut
            }
        };
    }
    out.cutoff = req_f64(v, "cutoff", "$.forcefield.cutoff", errs);
    if !(out.cutoff > 0.0) {
        errs.push(Diagnostic::new(
            "invalid_range",
            "$.forcefield.cutoff",
            "cutoff must be > 0",
            None,
        ));
    }
    if let Some(s) = opt_str(v, "combining", "$.forcefield.combining", errs) {
        out.combining = match s {
            "lorentz-berthelot" => Some(CombiningRule::LorentzBerthelot),
            "geometric" => Some(CombiningRule::Geometric),
            other => {
                errs.push(Diagnostic::new(
                    "invalid_enum",
                    "$.forcefield.combining",
                    format!("unknown combining rule '{other}'"),
                    Some("Use lorentz-berthelot or geometric.".to_string()),
                ));
                None
            }
        };
    }
    if let Some(s) = opt_str(v, "constraints", "$.forcefield.constraints", errs) {
        out.constraints = match s {
            "none" => ConstantBonds::None,
            "h-bonds" => ConstantBonds::Hydrogen,
            "all-bonds" => ConstantBonds::All,
            other => {
                errs.push(Diagnostic::new(
                    "invalid_enum",
                    "$.forcefield.constraints",
                    format!("unknown value '{other}' for constraints"),
                    Some("Use none, h-bonds or all-bonds.".to_string()),
                ));
                ConstantBonds::None
            }
        };
    }
    if let Some(inc) = v.get("include") {
        if let Some(arr) = inc.as_array() {
            for (idx, item) in arr.iter().enumerate() {
                match item.as_str() {
                    Some(s) => out.include.push(s.to_string()),
                    None => errs.push(Diagnostic::new(
                        "invalid_type",
                        format!("$.forcefield.include[{idx}]"),
                        "include entries must be strings",
                        None,
                    )),
                }
            }
        } else {
            errs.push(Diagnostic::new(
                "invalid_type",
                "$.forcefield.include",
                "'include' must be an array of paths",
                None,
            ));
        }
    }
    if let Some(sp) = v.get("species") {
        if let Some(arr) = sp.as_array() {
            for (idx, item) in arr.iter().enumerate() {
                let p = format!("$.forcefield.species[{idx}]");
                let Some(t) = item.as_table() else {
                    errs.push(Diagnostic::new(
                        "invalid_type",
                        p,
                        "species entry must be a table",
                        None,
                    ));
                    continue;
                };
                reject_unknown(t, &p, &["name", "mass", "sigma", "epsilon", "charge"], errs);
                let name = req_str(item, "name", &format!("{p}.name"), errs)
                    .unwrap_or("")
                    .to_string();
                let mass = req_f64(item, "mass", &format!("{p}.mass"), errs);
                let sigma = req_f64(item, "sigma", &format!("{p}.sigma"), errs);
                let epsilon = req_f64(item, "epsilon", &format!("{p}.epsilon"), errs);
                let charge = opt_f64(item, "charge", &format!("{p}.charge"), errs).unwrap_or(0.0);
                if mass < 0.0 || sigma < 0.0 || epsilon < 0.0 {
                    errs.push(Diagnostic::new(
                        "invalid_range",
                        p,
                        "species mass, sigma, and epsilon must be >= 0",
                        None,
                    ));
                }
                out.species.push(SpeciesSpec {
                    name,
                    mass,
                    sigma,
                    epsilon,
                    charge,
                });
            }
        } else {
            errs.push(Diagnostic::new(
                "invalid_type",
                "$.forcefield.species",
                "'species' must be an array",
                None,
            ));
        }
    }
    if let Some(ps) = v.get("pairs") {
        if let Some(arr) = ps.as_array() {
            for (idx, item) in arr.iter().enumerate() {
                let p = format!("$.forcefield.pairs[{idx}]");
                let Some(t) = item.as_table() else {
                    errs.push(Diagnostic::new(
                        "invalid_type",
                        p,
                        "pair override must be a table",
                        None,
                    ));
                    continue;
                };
                reject_unknown(t, &p, &["a", "b", "sigma", "epsilon"], errs);
                let a = req_str(item, "a", &format!("{p}.a"), errs)
                    .unwrap_or("")
                    .to_string();
                let b = req_str(item, "b", &format!("{p}.b"), errs)
                    .unwrap_or("")
                    .to_string();
                let sigma = req_f64(item, "sigma", &format!("{p}.sigma"), errs);
                let epsilon = req_f64(item, "epsilon", &format!("{p}.epsilon"), errs);
                if sigma < 0.0 || epsilon < 0.0 {
                    errs.push(Diagnostic::new(
                        "invalid_range",
                        p,
                        "pair sigma and epsilon must be >= 0",
                        None,
                    ));
                }
                out.pairs.push(PairOverrideSpec {
                    a,
                    b,
                    sigma,
                    epsilon,
                });
            }
        } else {
            errs.push(Diagnostic::new(
                "invalid_type",
                "$.forcefield.pairs",
                "'pairs' must be an array",
                None,
            ));
        }
    }
    out
}

fn parse_electrostatics(v: &Value, errs: &mut Vec<Diagnostic>) -> ElectrostaticsSpec {
    let mut out = ElectrostaticsSpec::default();
    let Some(entries) = v.as_table() else {
        errs.push(Diagnostic::new(
            "invalid_type",
            "$.electrostatics",
            "'electrostatics' must be a table",
            None,
        ));
        return out;
    };
    reject_unknown(
        entries,
        "$.electrostatics",
        &[
            "method",
            "rtol",
            "alpha",
            "grid",
            "fourier_spacing",
            "coulomb_const",
            "pme_every",
        ],
        errs,
    );
    if let Some(s) = opt_str(v, "method", "$.electrostatics.method", errs) {
        out.method = match s {
            "auto" => ElectrostaticsMethod::Auto,
            "none" => ElectrostaticsMethod::None,
            "pme" => ElectrostaticsMethod::Pme,
            other => {
                errs.push(Diagnostic::new(
                    "invalid_enum",
                    "$.electrostatics.method",
                    format!("unknown electrostatics method '{other}'"),
                    Some("Use auto, none, or pme.".to_string()),
                ));
                ElectrostaticsMethod::Auto
            }
        };
    }
    if let Some(r) = opt_f64(v, "rtol", "$.electrostatics.rtol", errs) {
        if r > 0.0 && r < 0.1 {
            out.rtol = r;
        } else {
            errs.push(Diagnostic::new(
                "invalid_range",
                "$.electrostatics.rtol",
                "rtol must be between 0 and 0.1",
                None,
            ));
        }
    }
    if let Some(a) = opt_f64(v, "alpha", "$.electrostatics.alpha", errs) {
        if a > 0.0 {
            out.alpha = Some(a);
        } else {
            errs.push(Diagnostic::new(
                "invalid_range",
                "$.electrostatics.alpha",
                "alpha must be > 0",
                None,
            ));
        }
    }
    if let Some(g) = v.get("grid") {
        if g.as_str() == Some("auto") {
            out.grid = None;
        } else if let Some(arr) = g.as_array() {
            if arr.len() != 3 {
                errs.push(Diagnostic::new(
                    "invalid_length",
                    "$.electrostatics.grid",
                    "grid must be \"auto\" or [kx, ky, kz]",
                    None,
                ));
            } else {
                let mut dims = [0usize; 3];
                let mut ok = true;
                for i in 0..3 {
                    match arr[i].as_i64() {
                        Some(n) if (8..=512).contains(&n) => dims[i] = n as usize,
                        _ => {
                            errs.push(Diagnostic::new(
                                "invalid_range",
                                format!("$.electrostatics.grid[{i}]"),
                                "PME grid dimension must be an integer between 8 and 512",
                                None,
                            ));
                            ok = false;
                        }
                    }
                }
                if ok {
                    out.grid = Some(dims);
                }
            }
        } else {
            errs.push(Diagnostic::new(
                "invalid_type",
                "$.electrostatics.grid",
                "grid must be \"auto\" or [kx, ky, kz]",
                None,
            ));
        }
    }
    if let Some(fs) = opt_f64(
        v,
        "fourier_spacing",
        "$.electrostatics.fourier_spacing",
        errs,
    ) {
        if fs > 0.0 {
            out.fourier_spacing = Some(fs);
        } else {
            errs.push(Diagnostic::new(
                "invalid_range",
                "$.electrostatics.fourier_spacing",
                "fourier_spacing must be > 0",
                None,
            ));
        }
    }
    if let Some(ke) = opt_f64(v, "coulomb_const", "$.electrostatics.coulomb_const", errs) {
        if ke > 0.0 {
            out.coulomb_const = Some(ke);
        } else {
            errs.push(Diagnostic::new(
                "invalid_range",
                "$.electrostatics.coulomb_const",
                "coulomb_const must be > 0",
                None,
            ));
        }
    }
    if v.get("pme_every").is_some() {
        let pe = opt_usize(v, "pme_every", "$.electrostatics.pme_every", 1, errs);
        if pe >= 1 {
            out.pme_every = pe;
        } else {
            errs.push(Diagnostic::new(
                "invalid_range",
                "$.electrostatics.pme_every",
                "pme_every must be >= 1",
                None,
            ));
        }
    }
    out
}

fn parse_system(v: &Value, units: Units, errs: &mut Vec<Diagnostic>) -> SystemSpec {
    let default_temp = match units {
        Units::Real => 300.0,
        Units::Lj => 1.0,
    };
    let mut out = SystemSpec {
        structure: None,
        box_len: None,
        density: None,
        enlarge_box: None,
        temperature: default_temp,
        temperature_set: false,
        seed: 42,
        mc_sweeps: None,
        components: Vec::new(),
    };
    let Some(entries) = v.as_table() else {
        errs.push(Diagnostic::new(
            "invalid_type",
            "$.system",
            "'system' must be a table",
            None,
        ));
        return out;
    };
    reject_unknown(
        entries,
        "$.system",
        &[
            "structure",
            "box",
            "density",
            "enlarge_box",
            "temperature",
            "seed",
            "mc_sweeps",
            "components",
        ],
        errs,
    );
    out.structure = opt_str(v, "structure", "$.system.structure", errs).map(str::to_string);
    out.box_len = opt_vec3(v, "box", "$.system.box", false, errs);
    out.enlarge_box = opt_vec3(v, "enlarge_box", "$.system.enlarge_box", true, errs);
    if let Some(d) = opt_f64(v, "density", "$.system.density", errs) {
        if d > 0.0 {
            out.density = Some(d);
        } else {
            errs.push(Diagnostic::new(
                "invalid_range",
                "$.system.density",
                "density must be > 0",
                None,
            ));
        }
    }
    if let Some(t) = opt_f64(v, "temperature", "$.system.temperature", errs) {
        if t >= 0.0 {
            out.temperature = t;
            out.temperature_set = true;
        } else {
            errs.push(Diagnostic::new(
                "invalid_range",
                "$.system.temperature",
                "temperature must be >= 0",
                None,
            ));
        }
    }
    out.seed = opt_usize(v, "seed", "$.system.seed", 42, errs) as u64;
    if v.get("mc_sweeps").is_some() {
        out.mc_sweeps = Some(opt_usize(v, "mc_sweeps", "$.system.mc_sweeps", 0, errs));
    }
    if let Some(comps) = v.get("components") {
        if let Some(arr) = comps.as_array() {
            for (idx, item) in arr.iter().enumerate() {
                let p = format!("$.system.components[{idx}]");
                let Some(t) = item.as_table() else {
                    errs.push(Diagnostic::new(
                        "invalid_type",
                        p,
                        "component entry must be a table",
                        None,
                    ));
                    continue;
                };
                reject_unknown(t, &p, &["molecule", "count"], errs);
                let molecule = req_str(item, "molecule", &format!("{p}.molecule"), errs)
                    .unwrap_or("")
                    .to_string();
                let count = match item.get("count").and_then(Value::as_i64) {
                    Some(c) if (1..=MAX_MOLECULES).contains(&c) => c as usize,
                    _ => {
                        errs.push(Diagnostic::new(
                            "invalid_range",
                            format!("{p}.count"),
                            format!("component count must be an integer from 1 to {MAX_MOLECULES}"),
                            None,
                        ));
                        0
                    }
                };
                if count > 0 {
                    out.components.push(ComponentSpec { molecule, count });
                }
            }
        } else {
            errs.push(Diagnostic::new(
                "invalid_type",
                "$.system.components",
                "'components' must be an array",
                None,
            ));
        }
    }
    out
}

fn parse_barostat(v: &Value, errs: &mut Vec<Diagnostic>) -> Option<BarostatSpec> {
    let path = "$.integrator.barostat";
    let Some(entries) = v.as_table() else {
        errs.push(Diagnostic::new(
            "invalid_type",
            path,
            "'barostat' must be a table",
            None,
        ));
        return None;
    };
    reject_unknown(
        entries,
        path,
        &["type", "pressure", "every", "scaling"],
        errs,
    );
    let mut choose = |name: &str, value: Option<&str>, allowed: &str| {
        errs.push(Diagnostic::new(
            "invalid_enum",
            format!("{path}.{name}"),
            format!("unknown {name} '{}' of the barostat", value.unwrap_or("")),
            Some(format!("Use {allowed}.")),
        ));
    };
    match v.get("type").and_then(Value::as_str) {
        Some("none") => return None,
        Some("monte-carlo") => {}
        other => {
            choose("type", other, "none or monte-carlo");
            return None;
        }
    }
    let scaling = match v.get("scaling").map(Value::as_str) {
        None | Some(Some("isotropic")) => Scaling::Isotropic,
        Some(Some("semi-isotropic")) => Scaling::SemiIsotropic,
        Some(Some("anisotropic")) => Scaling::Anisotropic,
        Some(Some("z")) => Scaling::Z,
        Some(other) => {
            choose(
                "scaling",
                other,
                "isotropic, semi-isotropic, anisotropic or z",
            );
            return None;
        }
    };
    let pressure = req_f64(v, "pressure", "$.integrator.barostat.pressure", errs);
    let every = opt_usize(v, "every", "$.integrator.barostat.every", 25, errs);
    if every == 0 {
        errs.push(Diagnostic::new(
            "invalid_range",
            "$.integrator.barostat.every",
            "barostat every must be >= 1",
            None,
        ));
        return None;
    }
    Some(BarostatSpec {
        pressure,
        every,
        scaling,
    })
}

fn parse_integrator(v: &Value, errs: &mut Vec<Diagnostic>) -> IntegratorSpec {
    let mut out = IntegratorSpec {
        kind: IntegratorKind::VelocityVerlet,
        dt: 0.002,
        equil_steps: 0,
        equil_tau: None,
        steps: 0,
        comm_every: 100,
        lambda: None,
        thermostat: ThermostatSpec::default(),
        barostat: None,
    };
    let Some(entries) = v.as_table() else {
        errs.push(Diagnostic::new(
            "invalid_type",
            "$.integrator",
            "'integrator' must be a table",
            None,
        ));
        return out;
    };
    reject_unknown(
        entries,
        "$.integrator",
        &[
            "type",
            "dt",
            "equil_steps",
            "equil_tau",
            "steps",
            "comm_every",
            "lambda",
            "thermostat",
            "barostat",
        ],
        errs,
    );
    if let Some(s) = opt_str(v, "type", "$.integrator.type", errs) {
        out.kind = match s {
            "velocity-verlet" => IntegratorKind::VelocityVerlet,
            "two-stage" => IntegratorKind::TwoStage,
            other => {
                errs.push(Diagnostic::new(
                    "invalid_enum",
                    "$.integrator.type",
                    format!("unknown integrator type '{other}'"),
                    Some("Use velocity-verlet or two-stage.".to_string()),
                ));
                IntegratorKind::VelocityVerlet
            }
        };
    }
    out.dt = req_f64(v, "dt", "$.integrator.dt", errs);
    if !(out.dt > 0.0) {
        errs.push(Diagnostic::new(
            "invalid_range",
            "$.integrator.dt",
            "dt must be > 0",
            None,
        ));
    }
    out.equil_steps = opt_usize(v, "equil_steps", "$.integrator.equil_steps", 0, errs);
    if let Some(tau) = opt_f64(v, "equil_tau", "$.integrator.equil_tau", errs) {
        if tau > 0.0 {
            out.equil_tau = Some(tau);
        } else {
            errs.push(Diagnostic::new(
                "invalid_range",
                "$.integrator.equil_tau",
                "equil_tau must be > 0",
                None,
            ));
        }
    }
    if v.get("steps").is_none() {
        errs.push(Diagnostic::new(
            "missing_field",
            "$.integrator.steps",
            "missing required property 'steps'",
            None,
        ));
    } else {
        out.steps = opt_usize(v, "steps", "$.integrator.steps", 0, errs);
    }
    out.comm_every = opt_usize(v, "comm_every", "$.integrator.comm_every", 100, errs);
    if let Some(lam) = opt_f64(v, "lambda", "$.integrator.lambda", errs) {
        if lam > 0.0 && lam < 0.5 {
            out.lambda = Some(lam);
        } else {
            errs.push(Diagnostic::new(
                "invalid_range",
                "$.integrator.lambda",
                "lambda must be strictly between 0.0 and 0.5",
                None,
            ));
        }
    }
    if let Some(b) = v.get("barostat") {
        out.barostat = parse_barostat(b, errs);
    }
    if let Some(th) = v.get("thermostat") {
        if let Some(t) = th.as_table() {
            reject_unknown(
                t,
                "$.integrator.thermostat",
                &["type", "temperature", "tau", "every"],
                errs,
            );
            match req_str(th, "type", "$.integrator.thermostat.type", errs) {
                Some("none") => out.thermostat.csvr = false,
                Some("csvr") => out.thermostat.csvr = true,
                Some(other) => errs.push(Diagnostic::new(
                    "invalid_enum",
                    "$.integrator.thermostat.type",
                    format!("unknown thermostat '{other}'"),
                    Some("Use none or csvr.".to_string()),
                )),
                None => {}
            }
            out.thermostat.temperature = opt_f64(
                th,
                "temperature",
                "$.integrator.thermostat.temperature",
                errs,
            );
            if let Some(tau) = opt_f64(th, "tau", "$.integrator.thermostat.tau", errs) {
                if tau > 0.0 {
                    out.thermostat.tau = Some(tau);
                } else {
                    errs.push(Diagnostic::new(
                        "invalid_range",
                        "$.integrator.thermostat.tau",
                        "thermostat tau must be > 0",
                        None,
                    ));
                }
            }
            if out.thermostat.temperature.is_some_and(|t| t <= 0.0) {
                errs.push(Diagnostic::new(
                    "invalid_range",
                    "$.integrator.thermostat.temperature",
                    "thermostat temperature must be > 0",
                    None,
                ));
            }
            let every = opt_usize(th, "every", "$.integrator.thermostat.every", 10, errs);
            if every == 0 {
                errs.push(Diagnostic::new(
                    "invalid_range",
                    "$.integrator.thermostat.every",
                    "thermostat every must be >= 1",
                    None,
                ));
            } else {
                out.thermostat.every = every;
            }
        } else {
            errs.push(Diagnostic::new(
                "invalid_type",
                "$.integrator.thermostat",
                "'thermostat' must be a table",
                None,
            ));
        }
    }
    out
}

fn parse_output(v: &Value, errs: &mut Vec<Diagnostic>) -> OutputSpec {
    let mut out = OutputSpec::default();
    let Some(entries) = v.as_table() else {
        errs.push(Diagnostic::new(
            "invalid_type",
            "$.output",
            "'output' must be a table",
            None,
        ));
        return out;
    };
    reject_unknown(
        entries,
        "$.output",
        &[
            "print_every",
            "format",
            "write_final",
            "trajectory",
            "trajectory_every",
        ],
        errs,
    );
    let pe = opt_usize(v, "print_every", "$.output.print_every", 100, errs);
    if pe == 0 {
        errs.push(Diagnostic::new(
            "invalid_range",
            "$.output.print_every",
            "print_every must be >= 1",
            None,
        ));
    } else {
        out.print_every = pe;
    }
    if let Some(s) = opt_str(v, "format", "$.output.format", errs) {
        out.format = match s {
            "text" => OutputFormat::Text,
            "json" => OutputFormat::Json,
            other => {
                errs.push(Diagnostic::new(
                    "invalid_enum",
                    "$.output.format",
                    format!("unknown output format '{other}'"),
                    Some("Use text or json.".to_string()),
                ));
                OutputFormat::Text
            }
        };
    }
    out.write_final = opt_str(v, "write_final", "$.output.write_final", errs).map(str::to_string);
    out.trajectory = opt_str(v, "trajectory", "$.output.trajectory", errs).map(str::to_string);
    let te = opt_usize(
        v,
        "trajectory_every",
        "$.output.trajectory_every",
        100,
        errs,
    );
    if te == 0 {
        errs.push(Diagnostic::new(
            "invalid_range",
            "$.output.trajectory_every",
            "trajectory_every must be >= 1",
            None,
        ));
    } else {
        out.trajectory_every = te;
    }
    out
}

fn parse_analysis(v: &Value, errs: &mut Vec<Diagnostic>) -> AnalysisSpec {
    let mut out = AnalysisSpec::default();
    let Some(entries) = v.as_table() else {
        errs.push(Diagnostic::new(
            "invalid_type",
            "$.analysis",
            "'analysis' must be a table",
            None,
        ));
        return out;
    };
    reject_unknown(
        entries,
        "$.analysis",
        &[
            "sample_every",
            "pressure_tensor",
            "mode",
            "bin_width",
            "widom",
            "out",
        ],
        errs,
    );
    out.sample_every = opt_usize(v, "sample_every", "$.analysis.sample_every", 0, errs);
    out.pressure_tensor = opt_bool(
        v,
        "pressure_tensor",
        "$.analysis.pressure_tensor",
        false,
        errs,
    );
    if let Some(s) = opt_str(v, "mode", "$.analysis.mode", errs) {
        out.mode = match s {
            "none" => AnalysisMode::None,
            "slab" => AnalysisMode::Slab,
            "sphere-droplet" => AnalysisMode::SphereDroplet,
            "sphere-bubble" => AnalysisMode::SphereBubble,
            "cylinder-liquid" => AnalysisMode::CylinderLiquid,
            "cylinder-vapor" => AnalysisMode::CylinderVapor,
            other => {
                errs.push(Diagnostic::new(
                    "invalid_enum",
                    "$.analysis.mode",
                    format!("unknown analysis mode '{other}'"),
                    None,
                ));
                AnalysisMode::None
            }
        };
    }
    if let Some(bw) = opt_f64(v, "bin_width", "$.analysis.bin_width", errs) {
        if bw > 0.0 {
            out.bin_width = bw;
        } else {
            errs.push(Diagnostic::new(
                "invalid_range",
                "$.analysis.bin_width",
                "bin_width must be > 0",
                None,
            ));
        }
    }
    out.widom = opt_usize(v, "widom", "$.analysis.widom", 0, errs);
    out.out = opt_str(v, "out", "$.analysis.out", errs).map(str::to_string);
    out
}
