//! `CudaMdSystem` is the native zero-dependency CUDA molecular dynamics engine for NVIDIA GPUs.
//!
//! This backend works alongside `VulkanMdSystem` (which remains first-class for all features and
//! all GPU vendors). It uses runtime NVRTC compilation for the active SM architecture,
//! single-pass warp-ballot 3D cell neighbor lists, coalesced row-major warp-shuffle water kernels,
//! coalesced column-major atomic pair kernels, dynamic shared-memory fused plane FFT up to
//! `96x96`, and CUDA Graph `WHILE`/`IF` loops.

use crate::cuda_sys::*;
use md::{
    Csvr, CsvrDraw, Frame, Integrator, LjSpline, PairWork, PmeParams, SettleParams, StepMetrics,
    Sums, System, Vec3, rigid_water_constraint_virial,
};
use std::cell::{Cell, RefCell};
use std::f64::consts::PI;
use std::ffi::{CStr, CString, c_void};
use std::ptr;

const KERNEL_SRC: &str = include_str!("kernels.cu");

const Q_FIXED_SCALE: f32 = 4_194_304.0;
const INV_Q_FIXED_SCALE: f32 = 1.0 / Q_FIXED_SCALE;
const INV_SQRT_PI: f64 = 0.564_189_583_547_756_3;
const ANALYSIS_SCALE: f64 = 1_048_576.0;
const EWALD_MAX_DEGREE: usize = 14;
const MERGE_ATOMS_MAX: usize = 200_000;
const LIST_STATE_LEN: usize = 40;
const N_BUFS: usize = 22;

fn lanes_log2(n_items: usize, target_threads: usize) -> u32 {
    let mut l = 2u32;
    while l < 5 && (n_items << l) < target_threads {
        l += 1;
    }
    l
}

fn bspline4_moduli_sq(k: usize) -> Vec<f64> {
    let mut b2 = vec![0.0_f64; k];
    for (j, slot) in b2.iter_mut().enumerate() {
        let theta = 2.0 * PI * (j as f64) / (k as f64);
        let denom = (2.0 / 3.0) + (1.0 / 3.0) * theta.cos();
        *slot = 1.0 / (denom * denom);
    }
    b2
}

fn factorize_fft(mut k: usize) -> Result<Vec<u8>, String> {
    if k == 0 || k > 512 {
        return Err(format!("CUDA PME FFT requires 1 <= K <= 512, got {k}"));
    }
    let mut factors = Vec::new();
    while k.is_multiple_of(8) && k.trailing_zeros() != 4 {
        factors.push(8);
        k /= 8;
    }
    while k.is_multiple_of(4) {
        factors.push(4);
        k /= 4;
    }
    while k.is_multiple_of(3) {
        factors.push(3);
        k /= 3;
    }
    while k.is_multiple_of(5) {
        factors.push(5);
        k /= 5;
    }
    while k.is_multiple_of(2) {
        factors.push(2);
        k /= 2;
    }
    if k != 1 {
        return Err(format!("CUDA PME grid K has unsupported prime factor {k}"));
    }
    if factors.len() > 8 {
        return Err("Too many FFT stages (>8)".to_string());
    }
    Ok(factors)
}

fn pack_factors(factors: &[u8]) -> (u32, u32) {
    let mut f0 = 0u32;
    let mut f1 = 0u32;
    for (i, &r) in factors.iter().enumerate() {
        if i < 4 {
            f0 |= (r as u32) << (i * 8);
        } else {
            f1 |= (r as u32) << ((i - 4) * 8);
        }
    }
    (f0, f1)
}

fn state_parts(
    n_atoms: usize,
    ev_offset: usize,
    ev_count: usize,
    sorted_lj: bool,
) -> [(usize, usize, usize); 8] {
    [
        (0, 0, 16 * n_atoms),
        (1, 0, 16 * n_atoms),
        (2, 0, 16 * n_atoms),
        (3, 0, 16 * n_atoms),
        (6, 0, if sorted_lj { 16 * n_atoms } else { 0 }),
        (14, 8 * ev_offset, 8 * ev_count),
        (16, 0, 4 * LIST_STATE_LEN),
        (19, 0, 8),
    ]
}

struct DevBuf {
    ptr: CUdeviceptr,
    size: usize,
}

struct PinnedBuf {
    ptr: *mut c_void,
}

struct CudaKernels {
    cell_count: CUfunction,
    cell_prefix: CUfunction,
    cell_scatter: CUfunction,
    water_pack: CUfunction,
    nlist_build: CUfunction,
    sync_sorted_pos: CUfunction,
    list_state_stream: CUfunction,
    list_state_graph: Option<CUfunction>,
    set_graph_ctrl: Option<CUfunction>,
    nb_forces: [CUfunction; 2],
    water_nb: [CUfunction; 2],
    bonded_excl: CUfunction,
    pme_spread: CUfunction,
    pme_fft: [CUfunction; 5],
    pme_fft_plane: Option<CUfunction>,
    pme_gather: CUfunction,
    vv_step: CUfunction,
    settle: CUfunction,
    water_step: CUfunction,
    csvr_step: CUfunction,
    com_step: CUfunction,
    analysis_pairs: CUfunction,
}

struct SteadyGraph {
    graph: CUgraph,
    exec: CUgraphExec,
    macro_steps: usize,
}

struct CudaProfiler {
    events: Vec<CUevent>,
    labels: RefCell<Vec<&'static str>>,
    next: Cell<usize>,
    totals: RefCell<Vec<(&'static str, f64, u64)>>,
    steps: Cell<u64>,
    split: bool,
}

/// The GPU profile of the steps after equilibration. For each part, it holds the name, the mean
/// time for one step in microseconds, and the number of recordings.
pub struct CudaProfile {
    pub steps: u64,
    pub parts: Vec<(&'static str, f64, u64)>,
}

/// At or above this number of atoms, `water_step` does not do 64-bit `pme_add`. The GPU uses the 16-thread 32-bit `pme_spread` pass.
const SPLIT_SPREAD_MIN_ATOMS: usize = 16_000;

#[derive(Clone, Copy, Default)]
struct Merged {
    step: Option<(f32, f32)>,
    packed: bool,
    spread_packed: bool,
    gather_later: bool,
    run_pme: bool,
    gather_scale: f32,
    skip_rigid_excl: bool,
}

pub struct CudaMdSystem {
    api: CudaApi,
    device: CUdevice,
    ctx: CUcontext,
    stream: CUstream,
    module: CUmodule,
    k: CudaKernels,
    device_name: String,
    cc: (i32, i32),

    bufs: Vec<DevBuf>,
    host_state: PinnedBuf,
    state_valid: Cell<bool>,

    steady_graph: Option<SteadyGraph>,
    use_graphs: bool,
    have_graph_cond: bool,
    profiler: Option<CudaProfiler>,

    // Simulation dimensions and 3D cell grid layout.
    n_atoms: usize,
    n_mol: usize,
    sites: usize,
    vsite_a: f32,
    n_items: usize,
    n_items_pad: usize,
    use_water_mol: bool,
    row_major_nlist: bool,
    use_u16_nlist: bool,
    sorted_lj: bool,
    n_cells: usize,
    n_prefix_blocks: usize,
    prefix_block_base: usize,
    max_nbr: usize,
    reach: [i32; 3],
    nstlist: usize,
    step_counter: usize,
    comm_every: usize,
    comm_steps: usize,
    bath: Option<Csvr>,
    integrator: Integrator,
    pme_every: usize,
    pme_sub_counter: usize,
    force_has_pme: bool,
    lanes_list: u32,
    lanes_water: u32,

    box_len: Vec3,
    dt: f64,
    cutoff: f64,
    r_list: f64,
    move_max: f64,
    r_center: f64,
    site_max: f64,
    center_w: f64,
    c6: f32,
    c12: f32,
    e6: f32,
    e12: f32,
    vshift: f32,
    spline: Option<LjSpline>,
    q_o: f32,
    q_h: f32,

    has_coul: bool,
    water_lj: bool,
    is_water: bool,
    has_topology: bool,
    typed_lj: bool,
    is_rigid: bool,
    is_flexible: bool,
    pme: Option<PmeParams>,
    pme_k: [usize; 3],
    pme_kh: usize,
    pme_ev_offset: usize,
    pme_ev_count: usize,
    fft_tile: usize,
    fft_plane_smem: usize,
    e_self_bg: f64,
    e_bg: f64,

    r0: f32,
    kb_bond: f32,
    theta0: f32,
    ktheta: f32,
    m_o: f64,
    m_h: f64,
    d_oh: f64,
    d_hh: f64,

    masses: Vec<f64>,
    kb_thermo: f64,
    pressure_scale: f64,
    rigid: Option<SettleParams>,
    n_dof: usize,
}

#[allow(clippy::too_many_arguments)]
unsafe fn launch_kernel(
    api: &CudaApi,
    func: CUfunction,
    grid: (u32, u32, u32),
    block: (u32, u32, u32),
    smem: u32,
    stream: CUstream,
    params: &mut [*mut c_void],
    name: &str,
) -> Result<(), String> {
    api.check(
        unsafe {
            (api.cuLaunchKernel)(
                func,
                grid.0,
                grid.1,
                grid.2,
                block.0,
                block.1,
                block.2,
                smem,
                stream,
                params.as_mut_ptr(),
                ptr::null_mut(),
            )
        },
        name,
    )
}

#[allow(clippy::too_many_arguments)]
unsafe fn add_kernel_node(
    api: &CudaApi,
    graph: CUgraph,
    deps: &[CUgraphNode],
    func: CUfunction,
    grid: (u32, u32, u32),
    block: (u32, u32, u32),
    smem: u32,
    params: &mut [*mut c_void],
    name: &str,
) -> Result<CUgraphNode, String> {
    let kp = CUDA_KERNEL_NODE_PARAMS {
        func,
        gridDimX: grid.0,
        gridDimY: grid.1,
        gridDimZ: grid.2,
        blockDimX: block.0,
        blockDimY: block.1,
        blockDimZ: block.2,
        sharedMemBytes: smem,
        kernelParams: params.as_mut_ptr(),
        extra: ptr::null_mut(),
        kern: ptr::null_mut(),
        ctx: ptr::null_mut(),
    };
    let mut node: CUgraphNode = ptr::null_mut();
    api.check(
        unsafe {
            (api.cuGraphAddKernelNode)(
                &mut node,
                graph,
                if deps.is_empty() {
                    ptr::null()
                } else {
                    deps.as_ptr()
                },
                deps.len(),
                &kp,
            )
        },
        name,
    )?;
    Ok(node)
}

fn compile_ptx(api: &CudaApi, source: &str, cc: (i32, i32)) -> Result<Vec<u8>, String> {
    let c_src = CString::new(source).map_err(|_| "kernel source contains NUL byte")?;
    let c_name = CString::new("rattle_cuda_kernels.cu").unwrap();
    let mut prog: nvrtcProgram = ptr::null_mut();
    let rc = unsafe {
        (api.nvrtcCreateProgram)(
            &mut prog,
            c_src.as_ptr(),
            c_name.as_ptr(),
            0,
            ptr::null(),
            ptr::null(),
        )
    };
    if rc != NVRTC_SUCCESS {
        return Err(format!("nvrtcCreateProgram failed ({rc})"));
    }

    let arch_opt = CString::new(format!("--gpu-architecture=compute_{}{}", cc.0, cc.1)).unwrap();
    let std_opt = CString::new("--std=c++17").unwrap();
    let ftz_opt = CString::new("--ftz=true").unwrap();
    let div_opt = CString::new("--prec-div=false").unwrap();
    let sqrt_opt = CString::new("--prec-sqrt=false").unwrap();
    let opts = [
        arch_opt.as_ptr(),
        std_opt.as_ptr(),
        ftz_opt.as_ptr(),
        div_opt.as_ptr(),
        sqrt_opt.as_ptr(),
    ];
    let comp_rc = unsafe { (api.nvrtcCompileProgram)(prog, opts.len() as i32, opts.as_ptr()) };

    let mut log_sz = 0usize;
    unsafe { (api.nvrtcGetProgramLogSize)(prog, &mut log_sz) };
    let mut log = String::new();
    if log_sz > 1 {
        let mut buf = vec![0u8; log_sz];
        unsafe { (api.nvrtcGetProgramLog)(prog, buf.as_mut_ptr() as *mut _) };
        log = String::from_utf8_lossy(&buf)
            .trim_end_matches('\0')
            .to_string();
    }

    if comp_rc != NVRTC_SUCCESS {
        unsafe { (api.nvrtcDestroyProgram)(&mut prog) };
        return Err(format!("NVRTC compile failed ({comp_rc}):\n{log}"));
    }

    let mut ptx_sz = 0usize;
    let sz_rc = unsafe { (api.nvrtcGetPTXSize)(prog, &mut ptx_sz) };
    if sz_rc != NVRTC_SUCCESS {
        unsafe { (api.nvrtcDestroyProgram)(&mut prog) };
        return Err(format!("nvrtcGetPTXSize failed ({sz_rc})"));
    }
    let mut ptx = vec![0u8; ptx_sz];
    let get_rc = unsafe { (api.nvrtcGetPTX)(prog, ptx.as_mut_ptr() as *mut _) };
    unsafe { (api.nvrtcDestroyProgram)(&mut prog) };
    if get_rc != NVRTC_SUCCESS {
        return Err(format!("nvrtcGetPTX failed ({get_rc})"));
    }
    Ok(ptx)
}

impl CudaMdSystem {
    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    pub fn compute_capability(&self) -> (i32, i32) {
        self.cc
    }

    pub fn uses_graphs(&self) -> bool {
        self.use_graphs && self.steady_graph.is_some()
    }

    pub fn set_use_graphs(&mut self, enable: bool) {
        self.use_graphs = enable;
    }

    pub fn from_system(
        sys: &System,
        skin: f64,
        nstlist: usize,
        batch_steps: usize,
    ) -> Result<CudaMdSystem, String> {
        Self::from_system_on_device(sys, skin, nstlist, batch_steps, None, 0)
    }

    pub fn from_system_on_device(
        sys: &System,
        skin: f64,
        nstlist: usize,
        _batch_steps: usize,
        gpu_index: Option<usize>,
        analysis_sums: usize,
    ) -> Result<CudaMdSystem, String> {
        let api = CudaApi::load()?;
        unsafe {
            api.check((api.cuInit)(0), "cuInit")?;
            let mut dev_count = 0;
            api.check((api.cuDeviceGetCount)(&mut dev_count), "cuDeviceGetCount")?;
            if dev_count <= 0 {
                return Err("No CUDA GPU found".to_string());
            }
            let dev_idx = gpu_index.unwrap_or(0);
            if dev_idx >= dev_count as usize {
                return Err(format!(
                    "Requested --gpu-index {dev_idx}, but only {dev_count} CUDA GPU(s) found"
                ));
            }
            let mut device: CUdevice = 0;
            api.check(
                (api.cuDeviceGet)(&mut device, dev_idx as i32),
                "cuDeviceGet",
            )?;
            let mut name_buf = [0i8; 256];
            api.check(
                (api.cuDeviceGetName)(name_buf.as_mut_ptr(), name_buf.len() as i32, device),
                "cuDeviceGetName",
            )?;
            let device_name = CStr::from_ptr(name_buf.as_ptr())
                .to_string_lossy()
                .into_owned();

            let mut cc_maj = 0;
            let mut cc_min = 0;
            let mut max_smem_optin = 0;
            api.check(
                (api.cuDeviceGetAttribute)(
                    &mut cc_maj,
                    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                    device,
                ),
                "cuDeviceGetAttribute(cc_major)",
            )?;
            api.check(
                (api.cuDeviceGetAttribute)(
                    &mut cc_min,
                    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                    device,
                ),
                "cuDeviceGetAttribute(cc_minor)",
            )?;
            let _ = (api.cuDeviceGetAttribute)(
                &mut max_smem_optin,
                CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
                device,
            );
            if max_smem_optin <= 0 {
                let _ = (api.cuDeviceGetAttribute)(
                    &mut max_smem_optin,
                    CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK,
                    device,
                );
            }

            let mut ctx: CUcontext = ptr::null_mut();
            api.check(
                (api.cuDevicePrimaryCtxRetain)(&mut ctx, device),
                "cuDevicePrimaryCtxRetain",
            )?;
            let mut context = ContextGuard {
                release: Some(api.cuDevicePrimaryCtxRelease),
                device,
            };
            api.check((api.cuCtxSetCurrent)(ctx), "cuCtxSetCurrent")?;

            let mut stream: CUstream = ptr::null_mut();
            api.check(
                (api.cuStreamCreate)(&mut stream, CU_STREAM_NON_BLOCKING),
                "cuStreamCreate",
            )?;

            let n_atoms = sys.len();
            if n_atoms == 0 {
                return Err("the GPU engine needs at least one atom".to_string());
            }
            let n_pad = n_atoms.div_ceil(128) * 128;
            let params = sys.params();
            let box_len = params.box_len;
            let cutoff = params.cutoff;
            let dt = params.dt;

            let topo = sys.topology();
            let has_topology = topo.is_some();
            let is_water = topo.is_some_and(|t| t.has_settle() || !t.bonds.is_empty());
            if let Some(t) = topo
                && !t.bonds.is_empty()
                && t.angles.is_empty()
            {
                return Err(
                    "general bonded molecules without water angles use the CPU engine".to_string(),
                );
            }
            let (
                is_rigid,
                is_flexible,
                water_lj,
                n_mol,
                r0,
                kb_bond,
                theta0,
                ktheta,
                m_o,
                m_h,
                d_oh,
                d_hh,
            ) = if let Some(t) = topo {
                let rigid = t.has_settle();
                let flex = !t.bonds.is_empty();
                let wlj = t.main_lj_type.is_some();
                let nm = if rigid {
                    t.settles.len()
                } else if flex {
                    t.angles.len()
                } else {
                    0
                };
                let (r0, kb) = if !t.bonds.is_empty() {
                    (t.bonds[0].r0 as f32, t.bonds[0].kb as f32)
                } else {
                    (0.0, 0.0)
                };
                let (th0, kth) = if !t.angles.is_empty() {
                    (t.angles[0].theta0 as f32, t.angles[0].ktheta as f32)
                } else {
                    (0.0, 0.0)
                };
                let (mo, mh, doh, dhh) = if rigid {
                    let sp = &t.settle_params[t.settles[0].param_idx];
                    (sp.m_o, sp.m_h, sp.d_oh, sp.d_hh)
                } else if flex && !t.angles.is_empty() {
                    let doh = t.bonds[0].r0;
                    let dhh = 2.0 * doh * (0.5 * t.angles[0].theta0).sin();
                    (t.masses[0], t.masses[1], doh, dhh)
                } else {
                    (params.mass, 1.0, 0.1, 0.16)
                };
                (rigid, flex, wlj, nm, r0, kb, th0, kth, mo, mh, doh, dhh)
            } else {
                (
                    false,
                    false,
                    false,
                    0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    params.mass,
                    1.0,
                    0.1,
                    0.16,
                )
            };

            let (c6, c12, e6, e12, vshift) = if let Some(t) = topo {
                let tid = t.main_lj_type.unwrap_or(0) as usize;
                let nt = t.atom_types.len();
                let idx = tid * nt + tid;
                (
                    t.c6_tab[idx] as f32,
                    t.c12_tab[idx] as f32,
                    t.e6_tab[idx] as f32,
                    t.e12_tab[idx] as f32,
                    t.vshift_tab[idx] as f32,
                )
            } else {
                let s6 = params.sigma.powi(6);
                let s12 = s6 * s6;
                let rc6 = cutoff.powi(6);
                let inv_rc6 = 1.0 / rc6;
                let vs = if params.spline.is_some() {
                    0.0
                } else {
                    4.0 * params.epsilon * (s12 * inv_rc6 * inv_rc6 - s6 * inv_rc6)
                };
                (
                    (24.0 * params.epsilon * s6) as f32,
                    (48.0 * params.epsilon * s12) as f32,
                    (4.0 * params.epsilon * s6) as f32,
                    (4.0 * params.epsilon * s12) as f32,
                    vs as f32,
                )
            };

            let pme_opt = sys.pme_params().copied();
            let has_coul = pme_opt.is_some();
            if params.spline.is_some()
                && (has_coul || is_water || topo.is_some_and(|t| t.n_types() > 1))
            {
                return Err(
                    "the Lennard-Jones/spline potential is not possible with charges, molecules, or mixtures"
                        .to_string(),
                );
            }
            let (pme_k, fft, fft_min_r, fft_plane_facs, e_self_bg, e_bg) = if let Some(pme) =
                pme_opt
            {
                let k = pme.grid_n;
                let mut fft = [(0u32, 0u32, 0u32); 3];
                let mut min_r = 8usize;
                let mut plane_facs = Vec::new();
                for a in 0..3 {
                    let facs = factorize_fft(k[a])?;
                    if a < 2 {
                        for &r in &facs {
                            min_r = min_r.min(r as usize);
                            if !plane_facs.contains(&(r as usize)) {
                                plane_facs.push(r as usize);
                            }
                        }
                    }
                    let (f0, f1) = pack_factors(&facs);
                    fft[a] = (facs.len() as u32, f0, f1);
                }
                let mut sum_q = 0.0_f64;
                let mut sum_q2 = 0.0_f64;
                for &q in sys.charges() {
                    sum_q += q;
                    sum_q2 += q * q;
                }
                let vol = params.volume();
                let e_self = -pme.coulomb_const * (pme.alpha * INV_SQRT_PI) * sum_q2;
                let e_bg =
                    -pme.coulomb_const * (PI / (2.0 * pme.alpha * pme.alpha * vol)) * sum_q * sum_q;
                (k, fft, min_r, plane_facs, e_self + e_bg, e_bg)
            } else {
                ([4; 3], [(1, 4, 0); 3], 4, vec![4], 0.0, 0.0)
            };

            if let Some(t) = topo
                && (t.has_settle() || !t.bonds.is_empty() || !t.angles.is_empty())
            {
                t.check_gpu_water(sys.charges())?;
            }
            let vsite = topo.and_then(|t| t.vsites.first());
            let sites = if vsite.is_some() {
                4
            } else if is_water {
                3
            } else {
                1
            };
            let vsite_a = vsite.map_or(0.0, |v| v.a as f32);
            let use_water_mol = is_water && has_coul && water_lj && n_mol > 0;
            let sorted_lj = !has_coul && !use_water_mol && !is_rigid;
            let typed_lj = !use_water_mol && topo.is_some_and(|t| t.n_types() > 1);
            if let Some(t) = topo
                && (typed_lj || (is_water && n_atoms > sites * n_mol))
                && t.n_types() > 8
            {
                return Err(format!(
                    "the GPU pair table supports up to 8 atom types, got {}",
                    t.n_types()
                ));
            }
            if !use_water_mol && topo.is_some_and(|t| !t.exclusions.is_empty()) {
                return Err("non-water intramolecular exclusions use the CPU engine".to_string());
            }
            if vsite.is_some() && !use_water_mol {
                return Err("4-site water on the GPU needs PME".to_string());
            }
            let n_ions = if is_water { n_atoms - sites * n_mol } else { 0 };
            if n_ions > 0 && !(use_water_mol && is_rigid && topo.unwrap().main_lj_type == Some(0)) {
                return Err("ions on the GPU need rigid water and PME".to_string());
            }
            let (q_o, q_h) = if use_water_mol {
                let q = sys.charges();
                let same = |i: usize| if i % sites == 2 { 1 } else { i % sites };
                if let Some(i) = (0..sites * n_mol).find(|&i| q[i] != q[same(i)]) {
                    return Err(format!(
                        "the GPU water kernel needs the same charges in all molecules: atom {i} has {} e, atom {} has {} e",
                        q[i],
                        same(i),
                        q[same(i)]
                    ));
                }
                if sites == 4 && q[0] != 0.0 {
                    return Err(
                        "the GPU kernel for 4-site water needs an oxygen atom without charge"
                            .to_string(),
                    );
                }
                (q[if sites == 4 { 3 } else { 0 }] as f32, q[1] as f32)
            } else {
                (0.0, 0.0)
            };

            let pme_kh = pme_k[2] / 2 + 1;
            let pme_gy = pme_k[1].div_ceil(8);
            let pme_ev_offset = pme_kh * pme_k[1] * pme_k[0];
            let pme_ev_count = pme_kh * pme_gy;

            let plane_smem_need = pme_k[0] * (pme_k[1] + 1) * 8;
            let fft_plane = has_coul
                && pme_k[0] <= 64
                && pme_k[1] <= 64
                && (plane_smem_need + 512 * 8) <= (max_smem_optin as usize);
            let fft_tile = (pme_k[0].max(pme_k[1]).max(pme_k[2]) + 1).max(129);
            let tile_smem_need = 16 * fft_tile * 8;
            if has_coul && (tile_smem_need + 128 * 8) > (max_smem_optin as usize) {
                return Err(format!(
                    "the PME grid {pme_k:?} needs {} bytes of shared memory, the GPU has {max_smem_optin}",
                    tile_smem_need + 128 * 8
                ));
            }

            let n_items = if use_water_mol {
                n_mol + n_ions
            } else {
                n_atoms
            };
            let n_items_pad = n_items.div_ceil(128) * 128;
            let center_w = if use_water_mol { 0.25 } else { 0.0 };
            let site_max = if !use_water_mol {
                0.0
            } else {
                let height = (d_oh * d_oh - 0.25 * d_hh * d_hh).max(0.0).sqrt();
                let c = 2.0 * center_w * height;
                let site = c.max((0.25 * d_hh * d_hh + (height - c) * (height - c)).sqrt());
                site + if is_rigid {
                    0.0025
                } else {
                    0.0238_f64.max(0.2 * d_oh)
                }
            };
            let r_center = cutoff + 2.0 * site_max;
            let r_list = (r_center + skin).min(0.49 * box_len.smallest());
            if let Some(p) = pme_opt
                && p.alpha * cutoff > 4.0
            {
                return Err(format!(
                    "alpha * cutoff is {:.2}, but the GPU engine is correct only for 4.0 or less",
                    p.alpha * cutoff
                ));
            }
            if r_list <= r_center {
                return Err(format!(
                    "the box ({:.3} nm or sigma) is too small: the pair list needs an edge of more than {:.3}",
                    box_len.smallest(),
                    r_center / 0.49
                ));
            }

            // 3D cell grid with fine Z-cells (`4x` along Z) for spherical Z-bounded scanning.
            let sides = [box_len.x, box_len.y, box_len.z];
            let cells =
                |a: usize, k: f64, max: usize| ((sides[a] / r_list * k).floor() as usize).min(max);
            let across = |a: usize| {
                let nc = if cells(a, 1.0, 64) < 3 {
                    1
                } else if use_water_mol && cells(a, 2.0, 64) > 4 {
                    cells(a, 2.0, 64)
                } else {
                    cells(a, 1.0, 64)
                };
                if nc == 1 {
                    (1, 0i32)
                } else {
                    let r = (r_list / (sides[a] / nc as f64)).ceil() as i32;
                    if 2 * r + 1 > nc as i32 {
                        (1, 0)
                    } else {
                        (nc, r)
                    }
                }
            };
            let ((ncx, reach_x), (ncy, reach_y)) = (across(0), across(1));
            let (ncz, reach_z) = if ncx * ncy == 1 {
                (1, 0i32)
            } else {
                // `cell_prefix` can use 65,536 cells or less, as in `gpu/`.
                let max = 65_536 / (ncx * ncy);
                let nc = if cells(2, 4.0, max) >= 9 {
                    cells(2, 4.0, max)
                } else if cells(2, 2.0, max) > 4 {
                    cells(2, 2.0, max)
                } else {
                    cells(2, 1.0, max).max(1)
                };
                let r = (r_list / (sides[2] / nc as f64)).ceil() as i32;
                (nc, r.min(nc as i32 / 2))
            };
            let reach = [reach_x, reach_y, reach_z];
            let n_cells = ncx * ncy * ncz;
            let n_prefix_blocks = n_cells.div_ceil(256).max(1);
            let prefix_block_base = n_cells + 2;

            let rho_items = {
                let mean = (n_items as f64) / params.volume();
                let first = |i: usize| {
                    if i < n_mol && use_water_mol {
                        sites * i
                    } else if use_water_mol {
                        sites * n_mol + (i - n_mol)
                    } else {
                        i
                    }
                };
                let bins = [0, 1, 2].map(|a| cells(a, 1.0, 64).max(1));
                let mut count = vec![0usize; bins[0] * bins[1] * bins[2]];
                for i in 0..n_items {
                    let p = sys.positions()[first(i)].wrap_box(box_len);
                    let bin = |x: f64, a: usize| {
                        ((x / sides[a] * bins[a] as f64) as usize).min(bins[a] - 1)
                    };
                    count[(bin(p.x, 0) * bins[1] + bin(p.y, 1)) * bins[2] + bin(p.z, 2)] += 1;
                }
                let bin_volume = params.volume() / count.len() as f64;
                // This uses the mean of 2 bins along each axis, as the volume of a list. Thus one bin with a high number has a small effect.
                let near = bins.map(|b| b.min(2));
                let mut most = 0usize;
                for i in 0..count.len() {
                    let at = [
                        i / (bins[1] * bins[2]),
                        (i / bins[2]) % bins[1],
                        i % bins[2],
                    ];
                    let mut sum = 0usize;
                    for k in 0..near[0] * near[1] * near[2] {
                        let d = [
                            k / (near[1] * near[2]),
                            (k / near[2]) % near[1],
                            k % near[2],
                        ];
                        let c = [0, 1, 2].map(|a| (at[a] + d[a]) % bins[a]);
                        sum += count[(c[0] * bins[1] + c[1]) * bins[2] + c[2]];
                    }
                    most = most.max(sum);
                }
                let dense = most as f64 / (bin_volume * (near[0] * near[1] * near[2]) as f64);
                if dense > 1.2 * mean { dense } else { mean }
            };
            let max_nbr = {
                let avg = rho_items * (4.0 / 3.0) * PI * r_list.powi(3);
                ((avg * 1.45) as usize + 64)
                    .div_ceil(32)
                    .saturating_mul(32)
                    .min(n_items_pad)
                    .max(64)
            };

            let masses = if let Some(t) = topo {
                t.masses.clone()
            } else {
                vec![params.mass; n_atoms]
            };
            let (kb_thermo, pressure_scale, n_dof) = if let Some(t) = topo {
                (t.kb, t.pressure_scale, t.n_dof)
            } else {
                (1.0, 1.0, if n_atoms > 1 { 3 * n_atoms - 3 } else { 1 })
            };

            // Build specialized CUDA source header for NVRTC compilation.
            let m_on_line = if use_water_mol {
                vsite_a / center_w as f32
            } else {
                0.0
            };
            let n_water = if use_water_mol { n_mol as u32 } else { 0 };
            let ewald_fit = pme_opt.and_then(|p| md::ewald::fit(p.alpha, cutoff, EWALD_MAX_DEGREE));
            let ewald_deg = ewald_fit.as_ref().map_or(0, |c| c.len() - 1);
            let ewald_scale = pme_opt.map_or(1.0, |p| 32.0 / (p.alpha * cutoff).powi(2)) as f32;
            let ewald_c = |idx: usize| -> f32 {
                ewald_fit
                    .as_ref()
                    .and_then(|c| c.get(idx))
                    .copied()
                    .unwrap_or(0.0)
            };
            let plane_max_bf = ((pme_k[0] * pme_k[1]) / fft_min_r.max(1))
                .div_ceil(512)
                .max(1);
            let plane_reg_slots = fft_plane_facs
                .iter()
                .map(|&r| ((pme_k[0] * pme_k[1]).div_ceil(r)).div_ceil(512) * r)
                .max()
                .unwrap_or(8)
                .max(8);
            let have_graph_cond = api.has_graph_conditionals();

            let mut defs = String::with_capacity(2048);
            use std::fmt::Write as _;
            let _ = writeln!(defs, "#define SITES {}u", sites);
            let _ = writeln!(defs, "#define VSITE_A {:.9e}f", vsite_a);
            let _ = writeln!(defs, "#define M_ON_LINE {:.9e}f", m_on_line);
            let use_u16_nlist = use_water_mol && n_items <= 65_535;
            let row_major_nlist = use_water_mol || n_items <= 16_384;
            let lanes_water = if use_water_mol {
                lanes_log2(n_items, 1 << 16).max(3)
            } else {
                lanes_log2(n_items, 1 << 16)
            };
            let lanes_list = if use_water_mol {
                lanes_log2(n_items, 1 << 17).max(4)
            } else if row_major_nlist {
                3
            } else if n_items >= 65_536 {
                0
            } else {
                lanes_log2(n_items, 1 << 17)
            };
            let _ = writeln!(defs, "#define N_WATER {}u", n_water);
            let _ = writeln!(defs, "#define N_IONS {}u", n_ions);
            let _ = writeln!(defs, "#define USE_U16_NLIST {}u", use_u16_nlist as u32);
            let _ = writeln!(defs, "#define ROW_MAJOR_NLIST {}u", row_major_nlist as u32);
            let _ = writeln!(defs, "#define SORTED_LJ {}u", sorted_lj as u32);
            let _ = writeln!(defs, "#define LANES_LIST {}u", lanes_list);
            let _ = writeln!(defs, "#define LANES_WATER {}u", lanes_water);
            let _ = writeln!(
                defs,
                "#define WATER_STEP_SPREAD {}u",
                (n_atoms < SPLIT_SPREAD_MIN_ATOMS) as u32
            );
            let _ = writeln!(
                defs,
                "#define WATER_STEP_GATHER {}u",
                (n_atoms < SPLIT_SPREAD_MIN_ATOMS) as u32
            );
            let _ = writeln!(defs, "#define N_ITEMS_PAD {}u", n_items_pad);
            let _ = writeln!(
                defs,
                "#define LJ_SPLINE {}u",
                params.spline.is_some() as u32
            );
            let _ = writeln!(defs, "#define TYPED_LJ {}u", typed_lj as u32);
            let _ = writeln!(defs, "#define BOX_X {:.9e}f", box_len.x as f32);
            let _ = writeln!(defs, "#define BOX_Y {:.9e}f", box_len.y as f32);
            let _ = writeln!(defs, "#define BOX_Z {:.9e}f", box_len.z as f32);
            let _ = writeln!(defs, "#define INV_X {:.9e}f", (1.0 / box_len.x) as f32);
            let _ = writeln!(defs, "#define INV_Y {:.9e}f", (1.0 / box_len.y) as f32);
            let _ = writeln!(defs, "#define INV_Z {:.9e}f", (1.0 / box_len.z) as f32);
            let _ = writeln!(defs, "#define NCX {}u", ncx);
            let _ = writeln!(defs, "#define NCY {}u", ncy);
            let _ = writeln!(defs, "#define NCZ {}u", ncz);
            let _ = writeln!(
                defs,
                "#define CELL_WX {:.9e}f",
                (box_len.x / ncx as f64) as f32
            );
            let _ = writeln!(
                defs,
                "#define CELL_WY {:.9e}f",
                (box_len.y / ncy as f64) as f32
            );
            let _ = writeln!(
                defs,
                "#define INV_CELL_WZ {:.9e}f",
                (ncz as f64 / box_len.z) as f32
            );
            let _ = writeln!(defs, "#define KX {}u", pme_k[0]);
            let _ = writeln!(defs, "#define KY {}u", pme_k[1]);
            let _ = writeln!(defs, "#define KZ {}u", pme_k[2]);
            let _ = writeln!(defs, "#define FFT_TILE {}u", fft_tile);
            let _ = writeln!(defs, "#define USE_FFT_PLANE {}", fft_plane as u32);
            let _ = writeln!(defs, "#define PLANE_MAX_BF {}u", plane_max_bf);
            let _ = writeln!(defs, "#define PLANE_REG_SLOTS {}u", plane_reg_slots);
            let _ = writeln!(defs, "#define FFT_STAGES_X {}u", fft[0].0);
            let _ = writeln!(defs, "#define FFT_F0_X {}u", fft[0].1);
            let _ = writeln!(defs, "#define FFT_F1_X {}u", fft[0].2);
            let _ = writeln!(defs, "#define FFT_STAGES_Y {}u", fft[1].0);
            let _ = writeln!(defs, "#define FFT_F0_Y {}u", fft[1].1);
            let _ = writeln!(defs, "#define FFT_F1_Y {}u", fft[1].2);
            let _ = writeln!(defs, "#define FFT_STAGES_Z {}u", fft[2].0);
            let _ = writeln!(defs, "#define FFT_F0_Z {}u", fft[2].1);
            let _ = writeln!(defs, "#define FFT_F1_Z {}u", fft[2].2);
            let _ = writeln!(defs, "#define EWALD_DEG {}", ewald_deg);
            let _ = writeln!(defs, "#define EWALD_SCALE {:.9e}f", ewald_scale);
            let _ = writeln!(
                defs,
                "#define EWALD_R2_SCALE {:.9e}f",
                (2.0 / (cutoff * cutoff)) as f32
            );
            for k in 0..=14 {
                let _ = writeln!(defs, "#define EC{k} {:.9e}f", ewald_c(k));
            }
            let _ = writeln!(defs, "#define HAVE_GRAPH_COND {}", have_graph_cond as u32);
            defs.push_str(KERNEL_SRC);

            let ptx = compile_ptx(&api, &defs, (cc_maj, cc_min))?;
            let mut module: CUmodule = ptr::null_mut();
            api.check(
                (api.cuModuleLoadData)(&mut module, ptx.as_ptr() as *const c_void),
                "cuModuleLoadData",
            )?;

            let get_fn = |name: &str| -> Result<CUfunction, String> {
                let cname = CString::new(name).unwrap();
                let mut f: CUfunction = ptr::null_mut();
                api.check(
                    (api.cuModuleGetFunction)(&mut f, module, cname.as_ptr()),
                    name,
                )?;
                Ok(f)
            };

            let pme_fft = [
                get_fn("pme_fft_0")?,
                get_fn("pme_fft_1")?,
                get_fn("pme_fft_2")?,
                get_fn("pme_fft_3")?,
                get_fn("pme_fft_4")?,
            ];
            let tile_smem_bytes = (16 * fft_tile * 8) as i32;
            if tile_smem_bytes > 48 * 1024 {
                for &f in &pme_fft {
                    api.check(
                        (api.cuFuncSetAttribute)(
                            f,
                            CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                            tile_smem_bytes,
                        ),
                        "cuFuncSetAttribute(pme_fft)",
                    )?;
                }
            }
            let pme_fft_plane = if fft_plane {
                let f = get_fn("pme_fft_plane")?;
                if plane_smem_need > 48 * 1024 {
                    api.check(
                        (api.cuFuncSetAttribute)(
                            f,
                            CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                            plane_smem_need as i32,
                        ),
                        "cuFuncSetAttribute(pme_fft_plane)",
                    )?;
                }
                // For a large grid, some GPUs do not have sufficient registers for the 512 threads of a block.
                // Then the three usual passes calculate the FFT.
                let mut threads = 0;
                api.check(
                    (api.cuFuncGetAttribute)(
                        &mut threads,
                        CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                        f,
                    ),
                    "cuFuncGetAttribute(pme_fft_plane)",
                )?;
                (threads >= 512).then_some(f)
            } else {
                None
            };

            let k = CudaKernels {
                cell_count: get_fn("cell_count")?,
                cell_prefix: get_fn("cell_prefix")?,
                cell_scatter: get_fn("cell_scatter")?,
                water_pack: get_fn("water_pack")?,
                nlist_build: get_fn("nlist_build")?,
                sync_sorted_pos: get_fn("sync_sorted_pos")?,
                list_state_stream: get_fn("list_state_stream")?,
                list_state_graph: if have_graph_cond {
                    Some(get_fn("list_state_graph")?)
                } else {
                    None
                },
                set_graph_ctrl: if have_graph_cond {
                    Some(get_fn("set_graph_ctrl")?)
                } else {
                    None
                },
                nb_forces: [get_fn("nb_forces_no_e")?, get_fn("nb_forces_e")?],
                water_nb: [get_fn("water_nb_no_e")?, get_fn("water_nb_e")?],
                bonded_excl: get_fn("bonded_excl")?,
                pme_spread: get_fn("pme_spread")?,
                pme_fft,
                pme_fft_plane,
                pme_gather: get_fn("pme_gather")?,
                vv_step: get_fn("vv_step")?,
                settle: get_fn("settle")?,
                water_step: get_fn("water_step")?,
                csvr_step: get_fn("csvr_step")?,
                com_step: get_fn("com_step")?,
                analysis_pairs: get_fn("analysis_pairs")?,
            };

            let k3 = pme_k[0] * pme_k[1] * pme_k[2];
            let k_half3 = pme_kh * pme_k[1] * pme_k[0];
            let item_stride = if use_water_mol { 4 } else { 1 };
            let buf_sizes = [
                n_pad * 16,                                                // 0: pos_q
                n_pad * 16,                                                // 1: vel_im
                n_pad * 16,                                                // 2: force_pe
                n_pad * 16,                                                // 3: old_pos_vir
                n_pad * 16,                                                // 4: atom_meta
                n_items_pad * item_stride * 16,                            // 5: sorted_pos_q
                n_items_pad * 16,                                          // 6: sorted_meta
                (n_cells + 4) * 4,                                         // 7: cell_counts
                (prefix_block_base + n_prefix_blocks + 4) * 4,             // 8: cell_offsets
                n_items_pad * 8,                                           // 9: atom_cell_slot
                n_items_pad * 4,                                           // 10: nlist_count
                n_items_pad * max_nbr * if use_u16_nlist { 2 } else { 4 }, // 11: nlist_idx
                k3 * 4,                             // 12: pme_q_i32 / pme_q64
                k3 * 8,                             // 13: pme_fft_a
                (pme_ev_offset + pme_ev_count) * 8, // 14: pme_fft_b + ev tail
                k_half3 * 8,                        // 15: pme_g_table
                LIST_STATE_LEN * 4,                 // 16: list_state
                n_items_pad * 16,                   // 17: list_ref
                1024,                               // 18: lj_table
                (n_atoms.div_ceil(128) + 2) * 8,    // 19: csvr
                analysis_sums.max(1) * 8,           // 20: analysis sums
                (n_atoms.div_ceil(128) + 1) * 24,   // 21: com
            ];

            let mut bufs = Vec::with_capacity(N_BUFS);
            for &raw_sz in &buf_sizes {
                let sz = raw_sz.max(64).div_ceil(16) * 16;
                let mut dptr: CUdeviceptr = 0;
                api.check((api.cuMemAlloc)(&mut dptr, sz), "cuMemAlloc")?;
                api.check(
                    (api.cuMemsetD8Async)(dptr, 0, sz, stream),
                    "cuMemsetD8Async",
                )?;
                bufs.push(DevBuf {
                    ptr: dptr,
                    size: sz,
                });
            }

            let state_sz: usize = state_parts(
                n_atoms,
                pme_ev_offset,
                if has_coul { pme_ev_count } else { 0 },
                sorted_lj,
            )
            .iter()
            .map(|p| p.2)
            .sum::<usize>()
            .max(64);
            let mut host_state_ptr: *mut c_void = ptr::null_mut();
            api.check(
                (api.cuMemAllocHost)(&mut host_state_ptr, state_sz),
                "cuMemAllocHost(state)",
            )?;

            let mut init_pos_q = vec![[0.0_f32; 4]; n_pad];
            let mut init_vel_im = vec![[0.0_f32; 4]; n_pad];
            let mut init_meta = vec![[0u32; 4]; n_pad];
            {
                let positions = sys.positions();
                let velocities = sys.velocities();
                let charges = sys.charges();
                for i in 0..n_atoms {
                    let p = positions[i];
                    init_pos_q[i] = [p.x as f32, p.y as f32, p.z as f32, charges[i] as f32];
                    let v = velocities[i];
                    init_vel_im[i] = [
                        v.x as f32,
                        v.y as f32,
                        v.z as f32,
                        if masses[i] > 0.0 {
                            (1.0 / masses[i]) as f32
                        } else {
                            0.0
                        },
                    ];
                    let at = topo.map_or(0u32, |t| t.atom_type_of[i] as u32);
                    let mol = if is_water && i < sites * n_mol {
                        (i / sites) as u32
                    } else {
                        i as u32
                    };
                    init_meta[i] = [at, mol, (masses[i] as f32).to_bits(), i as u32];
                }
            }

            let mut init_gtab = vec![[0.0_f32; 2]; k_half3];
            if let Some(pme) = pme_opt {
                let [kx_n, ky_n, _] = pme_k;
                let b2 = pme_k.map(bspline4_moduli_sq);
                let unit = [
                    2.0 * PI / box_len.x,
                    2.0 * PI / box_len.y,
                    2.0 * PI / box_len.z,
                ];
                let wave = |i: usize, n: usize| {
                    if i <= n / 2 {
                        i as f64
                    } else {
                        (i as isize - n as isize) as f64
                    }
                };
                let inv_4a2 = 1.0 / (4.0 * pme.alpha * pme.alpha);
                let inv_2a2 = 1.0 / (2.0 * pme.alpha * pme.alpha);
                let pre = 4.0 * PI * pme.coulomb_const / params.volume();
                for iz in 0..pme_kh {
                    let kz = unit[2] * (iz as f64);
                    let bz2 = b2[2][iz];
                    for iy in 0..ky_n {
                        let ky = unit[1] * wave(iy, ky_n);
                        let byz2 = bz2 * b2[1][iy];
                        let base = (iz * ky_n + iy) * kx_n;
                        for ix in 0..kx_n {
                            let kx = unit[0] * wave(ix, kx_n);
                            let k2 = kx * kx + ky * ky + kz * kz;
                            if k2 > 0.0 {
                                let g = pre * ((-k2 * inv_4a2).exp() / k2) * byz2 * b2[0][ix];
                                let vf = 1.0 - k2 * inv_2a2;
                                init_gtab[base + ix] = [g as f32, vf as f32];
                            }
                        }
                    }
                }
            }

            // From here, `CudaMdSystem` releases all of it.
            context.release = None;
            let mut cuda = CudaMdSystem {
                api,
                device,
                ctx,
                stream,
                module,
                k,
                device_name,
                cc: (cc_maj, cc_min),
                bufs,
                host_state: PinnedBuf {
                    ptr: host_state_ptr,
                },
                state_valid: Cell::new(false),
                steady_graph: None,
                use_graphs: have_graph_cond,
                have_graph_cond,
                profiler: None,
                n_atoms,
                n_mol,
                sites,
                vsite_a,
                n_items,
                n_items_pad,
                use_water_mol,
                row_major_nlist,
                use_u16_nlist,
                sorted_lj,
                n_cells,
                n_prefix_blocks,
                prefix_block_base,
                max_nbr,
                reach,
                nstlist: nstlist.max(1),
                step_counter: 0,
                comm_every: 0,
                comm_steps: 0,
                bath: None,
                integrator: Integrator::VelocityVerlet,
                pme_every: 1,
                pme_sub_counter: 0,
                force_has_pme: has_coul,
                lanes_list,
                lanes_water,
                box_len,
                dt,
                cutoff,
                r_list,
                move_max: 0.5 * (r_list - r_center),
                r_center,
                site_max,
                center_w,
                c6,
                c12,
                e6,
                e12,
                vshift,
                spline: params.spline,
                q_o,
                q_h,
                has_coul,
                water_lj,
                is_water,
                has_topology,
                typed_lj,
                is_rigid,
                is_flexible,
                pme: pme_opt,
                pme_k,
                pme_kh,
                pme_ev_offset,
                pme_ev_count,
                fft_tile,
                fft_plane_smem: plane_smem_need,
                e_self_bg,
                e_bg,
                r0,
                kb_bond,
                theta0,
                ktheta,
                m_o,
                m_h,
                d_oh,
                d_hh,
                masses,
                kb_thermo,
                pressure_scale,
                rigid: topo.filter(|t| t.has_settle()).map(|t| t.settle_params[0]),
                n_dof,
            };

            cuda.upload_buf(0, &init_pos_q)?;
            cuda.upload_buf(1, &init_vel_im)?;
            cuda.upload_buf(4, &init_meta)?;
            if let Some(t) = topo.filter(|_| n_ions > 0 || typed_lj) {
                let nt = t.n_types();
                let mut table = [[0.0_f32; 4]; 64];
                for i in 0..nt {
                    for j in 0..nt {
                        let idx = i * nt + j;
                        table[8 * i + j] = [
                            t.c6_tab[idx] as f32,
                            t.c12_tab[idx] as f32,
                            t.vshift_tab[idx] as f32,
                            0.0,
                        ];
                    }
                }
                cuda.upload_buf(18, &table)?;
            }
            if pme_opt.is_some() {
                cuda.upload_buf(15, &init_gtab)?;
            }
            cuda.sync_stream()?;
            let _ = cuda.evaluate_forces_and_metrics(false)?;
            Ok(cuda)
        }
    }

    fn steps_check(&self) -> f32 {
        (self.nstlist - !self.has_coul as usize) as f32
    }

    fn wg_list(&self) -> u32 {
        self.n_items.div_ceil(128 >> self.lanes_list) as u32
    }

    fn wg_items(&self) -> u32 {
        self.n_items.div_ceil(128) as u32
    }

    fn wg_water_step(&self) -> u32 {
        self.n_items.div_ceil(32) as u32
    }

    fn wg_gather(&self) -> u32 {
        self.n_atoms.div_ceil(32) as u32
    }

    fn wg_nb(&self) -> u32 {
        if self.row_major_nlist {
            self.n_atoms.div_ceil(16) as u32
        } else {
            self.n_atoms.div_ceil(32) as u32
        }
    }

    fn nb_block(&self) -> (u32, u32, u32) {
        if self.row_major_nlist {
            (128, 1, 1)
        } else {
            (32, 4, 1)
        }
    }

    fn wg_water_nb(&self) -> u32 {
        self.n_items.div_ceil(128 >> self.lanes_water) as u32
    }

    fn tile_smem(&self) -> u32 {
        (16 * self.fft_tile * 8) as u32
    }

    fn coul_params(&self) -> (f32, f32, f32, f32) {
        if let Some(pme) = self.pme {
            let a = pme.alpha as f32;
            (pme.coulomb_const as f32, a, (a * a) * 0.0625, a * a * a)
        } else {
            (0.0, 0.0, 0.0, 0.0)
        }
    }

    fn sync_stream(&self) -> Result<(), String> {
        self.api.check(
            unsafe { (self.api.cuStreamSynchronize)(self.stream) },
            "cuStreamSynchronize",
        )
    }

    fn upload_buf<T: Copy>(&self, idx: usize, data: &[T]) -> Result<(), String> {
        self.state_valid.set(false);
        let bytes = std::mem::size_of_val(data);
        if bytes == 0 {
            return Ok(());
        }
        self.api.check(
            unsafe {
                (self.api.cuMemcpyHtoDAsync)(
                    self.bufs[idx].ptr,
                    data.as_ptr() as *const c_void,
                    bytes,
                    self.stream,
                )
            },
            "cuMemcpyHtoDAsync",
        )?;
        self.sync_stream()
    }

    fn state_parts(&self) -> [(usize, usize, usize); 8] {
        let count = if self.has_coul { self.pme_ev_count } else { 0 };
        state_parts(self.n_atoms, self.pme_ev_offset, count, self.sorted_lj)
    }

    fn copy_state_async(&self) -> Result<(), String> {
        let mut off = 0usize;
        for (buf, from, len) in self.state_parts() {
            if len > 0 {
                self.api.check(
                    unsafe {
                        (self.api.cuMemcpyDtoHAsync)(
                            (self.host_state.ptr as *mut u8).add(off) as *mut c_void,
                            self.bufs[buf].ptr + from as u64,
                            len,
                            self.stream,
                        )
                    },
                    "cuMemcpyDtoHAsync(state)",
                )?;
            }
            off += len;
        }
        Ok(())
    }

    fn state_bytes(&self, buf: usize, from: usize, len: usize) -> Option<*const u8> {
        if !self.state_valid.get() {
            return None;
        }
        let mut start = 0usize;
        for (b, first, n) in self.state_parts() {
            if b == buf && from >= first && from + len <= first + n {
                return Some(unsafe {
                    (self.host_state.ptr as *const u8).add(start + from - first)
                });
            }
            start += n;
        }
        None
    }

    fn download_buf<T: Copy + Default>(
        &self,
        buf_idx: usize,
        offset_elems: usize,
        count: usize,
    ) -> Result<Vec<T>, String> {
        let mut out = vec![T::default(); count];
        if count == 0 {
            return Ok(out);
        }
        let elem_sz = std::mem::size_of::<T>();
        let byte_off = offset_elems * elem_sz;
        let byte_len = count * elem_sz;
        if let Some(from) = self.state_bytes(buf_idx, byte_off, byte_len) {
            unsafe { ptr::copy_nonoverlapping(from, out.as_mut_ptr() as *mut u8, byte_len) };
            return Ok(out);
        }
        // `cuMemcpyDtoH` does not wait for the kernels in the stream.
        self.sync_stream()?;
        self.api.check(
            unsafe {
                (self.api.cuMemcpyDtoH)(
                    out.as_mut_ptr() as *mut c_void,
                    self.bufs[buf_idx].ptr + byte_off as u64,
                    byte_len,
                )
            },
            "cuMemcpyDtoH",
        )?;
        Ok(out)
    }

    // -------------------------------------------------------------------------
    // Profiling with CUDA events
    // -------------------------------------------------------------------------

    pub fn enable_profiling(&mut self, split: bool) -> Result<(), String> {
        if self.profiler.is_some() {
            return Ok(());
        }
        let cap = 2048;
        let mut events = Vec::with_capacity(cap);
        for _ in 0..cap {
            let mut ev: CUevent = ptr::null_mut();
            self.api.check(
                unsafe { (self.api.cuEventCreate)(&mut ev, CU_EVENT_DEFAULT) },
                "cuEventCreate",
            )?;
            events.push(ev);
        }
        self.profiler = Some(CudaProfiler {
            events,
            labels: RefCell::new(Vec::with_capacity(cap)),
            next: Cell::new(0),
            totals: RefCell::new(Vec::new()),
            steps: Cell::new(0),
            split,
        });
        Ok(())
    }

    pub fn profile(&self) -> Option<CudaProfile> {
        let p = self.profiler.as_ref()?;
        let steps = p.steps.get();
        let per_step = 1.0e3 / (steps.max(1) as f64);
        let parts = p
            .totals
            .borrow()
            .iter()
            .map(|&(label, ms, n)| (label, ms * per_step, n))
            .collect();
        Some(CudaProfile { steps, parts })
    }

    fn prof_begin(&self) -> Result<(), String> {
        if let Some(p) = &self.profiler {
            p.next.set(0);
            p.labels.borrow_mut().clear();
            self.prof_mark("batch start")?;
        }
        Ok(())
    }

    fn prof_mark(&self, label: &'static str) -> Result<(), String> {
        if let Some(p) = &self.profiler {
            let i = p.next.get();
            if i < p.events.len() {
                self.api.check(
                    unsafe { (self.api.cuEventRecord)(p.events[i], self.stream) },
                    "cuEventRecord",
                )?;
                p.labels.borrow_mut().push(label);
                p.next.set(i + 1);
            }
        }
        Ok(())
    }

    fn prof_split(&self) -> bool {
        self.profiler.as_ref().is_some_and(|p| p.split)
    }

    fn prof_collect(&self, steps: usize) -> Result<(), String> {
        let Some(p) = &self.profiler else {
            return Ok(());
        };
        let n = p.next.get();
        if n < 2 {
            return Ok(());
        }
        self.sync_stream()?;
        let labels = p.labels.borrow();
        let mut totals = p.totals.borrow_mut();
        for i in 1..n {
            let mut ms = 0.0_f32;
            self.api.check(
                unsafe { (self.api.cuEventElapsedTime)(&mut ms, p.events[i - 1], p.events[i]) },
                "cuEventElapsedTime",
            )?;
            let dt_ms = ms as f64;
            match totals.iter_mut().find(|t| t.0 == labels[i]) {
                Some(t) => {
                    t.1 += dt_ms;
                    t.2 += 1;
                }
                None => totals.push((labels[i], dt_ms, 1)),
            }
        }
        p.steps.set(p.steps.get() + steps as u64);
        Ok(())
    }

    // -------------------------------------------------------------------------
    // Stream launch helpers
    // -------------------------------------------------------------------------

    fn launch_list_rebuild(&self) -> Result<(), String> {
        let wg_items = self.wg_items();
        let stride = if self.use_water_mol {
            self.sites as u32
        } else {
            1u32
        };
        let mut b0 = self.bufs[0].ptr;
        let mut b1 = self.bufs[1].ptr;
        let mut b3 = self.bufs[3].ptr;
        let mut b4 = self.bufs[4].ptr;
        let mut b5 = self.bufs[5].ptr;
        let mut b6 = self.bufs[6].ptr;
        let mut b7 = self.bufs[7].ptr;
        let mut b8 = self.bufs[8].ptr;
        let mut b9 = self.bufs[9].ptr;
        let mut b10 = self.bufs[10].ptr;
        let mut b11 = self.bufs[11].ptr;
        let mut b16 = self.bufs[16].ptr;
        let mut b17 = self.bufs[17].ptr;

        unsafe {
            let mut n_items = self.n_items as u32;
            let mut st = stride;
            let mut cw = self.center_w as f32;
            let mut a_cnt: [*mut c_void; 6] = [
                &mut b0 as *mut _ as *mut c_void,
                &mut b7 as *mut _ as *mut c_void,
                &mut b9 as *mut _ as *mut c_void,
                &mut n_items as *mut _ as *mut c_void,
                &mut st as *mut _ as *mut c_void,
                &mut cw as *mut _ as *mut c_void,
            ];
            launch_kernel(
                &self.api,
                self.k.cell_count,
                (wg_items, 1, 1),
                (128, 1, 1),
                0,
                self.stream,
                &mut a_cnt,
                "cell_count",
            )?;

            let mut n_cells = self.n_cells as u32;
            let mut n_blk = self.n_prefix_blocks as u32;
            let mut bbase = self.prefix_block_base as u32;
            for (mode, gx) in [(0u32, n_blk), (1u32, 1u32), (2u32, n_blk)] {
                let mut m = mode;
                let mut a_pre: [*mut c_void; 6] = [
                    &mut b7 as *mut _ as *mut c_void,
                    &mut b8 as *mut _ as *mut c_void,
                    &mut n_cells as *mut _ as *mut c_void,
                    &mut n_blk as *mut _ as *mut c_void,
                    &mut m as *mut _ as *mut c_void,
                    &mut bbase as *mut _ as *mut c_void,
                ];
                launch_kernel(
                    &self.api,
                    self.k.cell_prefix,
                    (gx, 1, 1),
                    (256, 1, 1),
                    0,
                    self.stream,
                    &mut a_pre,
                    "cell_prefix",
                )?;
            }

            if self.use_water_mol {
                let mut mode = 0u32;
                let mut sc = self.steps_check();
                let mut mm = self.move_max as f32;
                let mut a_wp: [*mut c_void; 13] = [
                    &mut b0 as *mut _ as *mut c_void,
                    &mut b4 as *mut _ as *mut c_void,
                    &mut b5 as *mut _ as *mut c_void,
                    &mut b6 as *mut _ as *mut c_void,
                    &mut b8 as *mut _ as *mut c_void,
                    &mut b9 as *mut _ as *mut c_void,
                    &mut b16 as *mut _ as *mut c_void,
                    &mut b17 as *mut _ as *mut c_void,
                    &mut n_items as *mut _ as *mut c_void,
                    &mut mode as *mut _ as *mut c_void,
                    &mut cw as *mut _ as *mut c_void,
                    &mut sc as *mut _ as *mut c_void,
                    &mut mm as *mut _ as *mut c_void,
                ];
                launch_kernel(
                    &self.api,
                    self.k.water_pack,
                    (wg_items, 1, 1),
                    (128, 1, 1),
                    0,
                    self.stream,
                    &mut a_wp,
                    "water_pack(0)",
                )?;
            } else {
                let mut n_atoms = self.n_atoms as u32;
                let mut mode0 = 0u32;
                let mut a_sc: [*mut c_void; 11] = [
                    &mut b0 as *mut _ as *mut c_void,
                    &mut b1 as *mut _ as *mut c_void,
                    &mut b3 as *mut _ as *mut c_void,
                    &mut b4 as *mut _ as *mut c_void,
                    &mut b5 as *mut _ as *mut c_void,
                    &mut b6 as *mut _ as *mut c_void,
                    &mut b8 as *mut _ as *mut c_void,
                    &mut b9 as *mut _ as *mut c_void,
                    &mut b17 as *mut _ as *mut c_void,
                    &mut n_atoms as *mut _ as *mut c_void,
                    &mut mode0 as *mut _ as *mut c_void,
                ];
                launch_kernel(
                    &self.api,
                    self.k.cell_scatter,
                    (wg_items, 1, 1),
                    (128, 1, 1),
                    0,
                    self.stream,
                    &mut a_sc,
                    "cell_scatter",
                )?;
                if self.sorted_lj {
                    let mut mode1 = 1u32;
                    let mut a_cm: [*mut c_void; 11] = [
                        &mut b0 as *mut _ as *mut c_void,
                        &mut b1 as *mut _ as *mut c_void,
                        &mut b3 as *mut _ as *mut c_void,
                        &mut b4 as *mut _ as *mut c_void,
                        &mut b5 as *mut _ as *mut c_void,
                        &mut b6 as *mut _ as *mut c_void,
                        &mut b8 as *mut _ as *mut c_void,
                        &mut b9 as *mut _ as *mut c_void,
                        &mut b17 as *mut _ as *mut c_void,
                        &mut n_atoms as *mut _ as *mut c_void,
                        &mut mode1 as *mut _ as *mut c_void,
                    ];
                    launch_kernel(
                        &self.api,
                        self.k.cell_scatter,
                        (wg_items, 1, 1),
                        (128, 1, 1),
                        0,
                        self.stream,
                        &mut a_cm,
                        "cell_scatter_commit",
                    )?;
                }
            }

            let mut max_nbr = self.max_nbr as u32;
            let mut rlist_sq = (self.r_list * self.r_list) as f32;
            let mut ll = self.lanes_list;
            let mut rx = self.reach[0];
            let mut ry = self.reach[1];
            let mut rz = self.reach[2];
            let mut a_nl: [*mut c_void; 13] = [
                &mut b6 as *mut _ as *mut c_void,
                &mut b8 as *mut _ as *mut c_void,
                &mut b17 as *mut _ as *mut c_void,
                &mut b10 as *mut _ as *mut c_void,
                &mut b11 as *mut _ as *mut c_void,
                &mut b16 as *mut _ as *mut c_void,
                &mut n_items as *mut _ as *mut c_void,
                &mut max_nbr as *mut _ as *mut c_void,
                &mut rlist_sq as *mut _ as *mut c_void,
                &mut ll as *mut _ as *mut c_void,
                &mut rx as *mut _ as *mut c_void,
                &mut ry as *mut _ as *mut c_void,
                &mut rz as *mut _ as *mut c_void,
            ];
            launch_kernel(
                &self.api,
                self.k.nlist_build,
                (self.wg_list(), 1, 1),
                (128, 1, 1),
                0,
                self.stream,
                &mut a_nl,
                "nlist_build",
            )?;
        }
        Ok(())
    }

    fn launch_examine_moves(&self, can_rebuild: u32) -> Result<bool, String> {
        let mut b16 = self.bufs[16].ptr;
        let mut cr = can_rebuild;
        let mut sm = self.site_max as f32 + 1.0e-6;
        let mut args: [*mut c_void; 3] = [
            &mut b16 as *mut _ as *mut c_void,
            &mut cr as *mut _ as *mut c_void,
            &mut sm as *mut _ as *mut c_void,
        ];
        unsafe {
            launch_kernel(
                &self.api,
                self.k.list_state_stream,
                (1, 1, 1),
                (1, 1, 1),
                0,
                self.stream,
                &mut args,
                "list_state_stream",
            )?;
        }
        if can_rebuild == 0 {
            return Ok(false);
        }
        let mut flag = 0u32;
        self.api.check(
            unsafe {
                (self.api.cuMemcpyDtoHAsync)(
                    &mut flag as *mut u32 as *mut c_void,
                    self.bufs[16].ptr + 30 * 4,
                    4,
                    self.stream,
                )
            },
            "cuMemcpyDtoHAsync(rebuild_flag)",
        )?;
        self.sync_stream()?;
        Ok(flag != 0)
    }

    fn launch_forces(
        &self,
        list: Option<bool>,
        compute_energy: bool,
        add_vir: bool,
        merged: Merged,
    ) -> Result<(), String> {
        let wg_mol = self.n_mol.div_ceil(128) as u32;
        let do_pme = self.has_coul && merged.run_pme;
        let (coul_ke, alpha, a2_16, a3) = self.coul_params();
        let [kx, ky, _] = self.pme_k.map(|k| k as u32);
        let kh = self.pme_kh as u32;
        let gy_modes = [
            ky.div_ceil(16),
            kx.div_ceil(8),
            ky.div_ceil(8),
            kx.div_ceil(8),
            kx.div_ceil(16),
        ];

        if list == Some(true) {
            self.launch_list_rebuild()?;
            self.prof_mark("list build")?;
        }

        let mut b0 = self.bufs[0].ptr;
        let mut b1 = self.bufs[1].ptr;
        let mut b2 = self.bufs[2].ptr;
        let mut b3 = self.bufs[3].ptr;
        let mut b4 = self.bufs[4].ptr;
        let mut b5 = self.bufs[5].ptr;
        let mut b6 = self.bufs[6].ptr;
        let mut b8 = self.bufs[8].ptr;
        let mut b9 = self.bufs[9].ptr;
        let mut b10 = self.bufs[10].ptr;
        let mut b11 = self.bufs[11].ptr;
        let mut b12 = self.bufs[12].ptr;
        let mut b13 = self.bufs[13].ptr;
        let mut b14 = self.bufs[14].ptr;
        let mut b15 = self.bufs[15].ptr;
        let mut b16 = self.bufs[16].ptr;
        let mut b17 = self.bufs[17].ptr;
        let mut b18 = self.bufs[18].ptr;

        unsafe {
            if !merged.packed {
                if self.use_water_mol {
                    if list != Some(true) {
                        let mut n_items = self.n_items as u32;
                        let mut mode = 1u32;
                        let mut cw = self.center_w as f32;
                        let mut sc = self.steps_check();
                        let mut mm = self.move_max as f32;
                        let mut args: [*mut c_void; 13] = [
                            &mut b0 as *mut _ as *mut c_void,
                            &mut b4 as *mut _ as *mut c_void,
                            &mut b5 as *mut _ as *mut c_void,
                            &mut b6 as *mut _ as *mut c_void,
                            &mut b8 as *mut _ as *mut c_void,
                            &mut b9 as *mut _ as *mut c_void,
                            &mut b16 as *mut _ as *mut c_void,
                            &mut b17 as *mut _ as *mut c_void,
                            &mut n_items as *mut _ as *mut c_void,
                            &mut mode as *mut _ as *mut c_void,
                            &mut cw as *mut _ as *mut c_void,
                            &mut sc as *mut _ as *mut c_void,
                            &mut mm as *mut _ as *mut c_void,
                        ];
                        launch_kernel(
                            &self.api,
                            self.k.water_pack,
                            (self.wg_items(), 1, 1),
                            (128, 1, 1),
                            0,
                            self.stream,
                            &mut args,
                            "water_pack(1)",
                        )?;
                    }
                } else if list != Some(true) || merged.step.is_some() {
                    let mut n_atoms = self.n_atoms as u32;
                    let mut sc = self.steps_check();
                    let mut mm = self.move_max as f32;
                    let mut kdt = merged.step.map_or(0.0, |s| s.0);
                    let mut ddt = merged.step.map_or(0.0, |s| s.1);
                    let mut args: [*mut c_void; 12] = [
                        &mut b0 as *mut _ as *mut c_void,
                        &mut b1 as *mut _ as *mut c_void,
                        &mut b2 as *mut _ as *mut c_void,
                        &mut b5 as *mut _ as *mut c_void,
                        &mut b6 as *mut _ as *mut c_void,
                        &mut b16 as *mut _ as *mut c_void,
                        &mut b17 as *mut _ as *mut c_void,
                        &mut n_atoms as *mut _ as *mut c_void,
                        &mut sc as *mut _ as *mut c_void,
                        &mut mm as *mut _ as *mut c_void,
                        &mut kdt as *mut _ as *mut c_void,
                        &mut ddt as *mut _ as *mut c_void,
                    ];
                    launch_kernel(
                        &self.api,
                        self.k.sync_sorted_pos,
                        (self.wg_items(), 1, 1),
                        (128, 1, 1),
                        0,
                        self.stream,
                        &mut args,
                        "sync_sorted_pos",
                    )?;
                }
                if do_pme {
                    if self.prof_split() {
                        self.prof_mark(if self.use_water_mol {
                            "water pack"
                        } else {
                            "position sync"
                        })?;
                    }
                    let mut n_atoms = self.n_atoms as u32;
                    let mut qfs = Q_FIXED_SCALE;
                    let mut args: [*mut c_void; 4] = [
                        &mut b0 as *mut _ as *mut c_void,
                        &mut b12 as *mut _ as *mut c_void,
                        &mut n_atoms as *mut _ as *mut c_void,
                        &mut qfs as *mut _ as *mut c_void,
                    ];
                    let wg_spread = self.n_atoms.div_ceil(8).min(65_535) as u32;
                    launch_kernel(
                        &self.api,
                        self.k.pme_spread,
                        (wg_spread, 1, 1),
                        (128, 1, 1),
                        0,
                        self.stream,
                        &mut args,
                        "pme_spread",
                    )?;
                }
                self.prof_mark(if do_pme {
                    if self.prof_split() {
                        "PME spread"
                    } else if self.use_water_mol {
                        "water pack + PME spread"
                    } else {
                        "position sync + PME spread"
                    }
                } else if merged.step.is_some() {
                    "kick + drift + position sync"
                } else {
                    "position sync"
                })?;
            } else if do_pme && !merged.spread_packed {
                let mut n_atoms = self.n_atoms as u32;
                let mut qfs = Q_FIXED_SCALE;
                let mut args: [*mut c_void; 4] = [
                    &mut b0 as *mut _ as *mut c_void,
                    &mut b12 as *mut _ as *mut c_void,
                    &mut n_atoms as *mut _ as *mut c_void,
                    &mut qfs as *mut _ as *mut c_void,
                ];
                let wg_spread = self.n_atoms.div_ceil(8).min(65_535) as u32;
                launch_kernel(
                    &self.api,
                    self.k.pme_spread,
                    (wg_spread, 1, 1),
                    (128, 1, 1),
                    0,
                    self.stream,
                    &mut args,
                    "pme_spread",
                )?;
                self.prof_mark("PME spread")?;
            }

            let early = list == Some(false) && !self.has_coul;
            if early {
                let need = self.launch_examine_moves(2)?;
                self.prof_mark("list check")?;
                if need {
                    self.launch_list_rebuild()?;
                    self.prof_mark("list rebuild")?;
                }
            }

            let mut flags = 0u32;
            if self.has_coul {
                flags |= 1;
            }
            if self.water_lj {
                flags |= 2;
            }
            if add_vir {
                flags |= 8;
            }

            if self.use_water_mol {
                let mut n_items = self.n_items as u32;
                let mut max_nbr = self.max_nbr as u32;
                let mut fl = flags;
                let mut rc2 = (self.cutoff * self.cutoff) as f32;
                let mut r2_cmax = (self.r_center * self.r_center) as f32;
                let mut c6 = self.c6;
                let mut c12 = self.c12;
                let mut e6 = self.e6;
                let mut e12 = self.e12;
                let mut vs = self.vshift;
                let mut qq_oo = coul_ke * self.q_o * self.q_o;
                let mut qq_oh = coul_ke * self.q_o * self.q_h;
                let mut qq_hh = coul_ke * self.q_h * self.q_h;
                let mut al = alpha;
                let mut a2 = a2_16;
                let mut al3 = a3;
                let mut lw = self.lanes_water;
                let mut ke = coul_ke;
                let mut args: [*mut c_void; 25] = [
                    &mut b2 as *mut _ as *mut c_void,
                    &mut b3 as *mut _ as *mut c_void,
                    &mut b5 as *mut _ as *mut c_void,
                    &mut b6 as *mut _ as *mut c_void,
                    &mut b10 as *mut _ as *mut c_void,
                    &mut b11 as *mut _ as *mut c_void,
                    &mut b18 as *mut _ as *mut c_void,
                    &mut n_items as *mut _ as *mut c_void,
                    &mut max_nbr as *mut _ as *mut c_void,
                    &mut fl as *mut _ as *mut c_void,
                    &mut rc2 as *mut _ as *mut c_void,
                    &mut r2_cmax as *mut _ as *mut c_void,
                    &mut c6 as *mut _ as *mut c_void,
                    &mut c12 as *mut _ as *mut c_void,
                    &mut e6 as *mut _ as *mut c_void,
                    &mut e12 as *mut _ as *mut c_void,
                    &mut vs as *mut _ as *mut c_void,
                    &mut qq_oo as *mut _ as *mut c_void,
                    &mut qq_oh as *mut _ as *mut c_void,
                    &mut qq_hh as *mut _ as *mut c_void,
                    &mut al as *mut _ as *mut c_void,
                    &mut a2 as *mut _ as *mut c_void,
                    &mut al3 as *mut _ as *mut c_void,
                    &mut lw as *mut _ as *mut c_void,
                    &mut ke as *mut _ as *mut c_void,
                ];
                launch_kernel(
                    &self.api,
                    self.k.water_nb[compute_energy as usize],
                    (self.wg_water_nb(), 1, 1),
                    (128, 1, 1),
                    0,
                    self.stream,
                    &mut args,
                    "water_nb",
                )?;
            } else {
                let mut n_atoms = self.n_atoms as u32;
                let mut max_nbr = self.max_nbr as u32;
                let mut fl = flags;
                let mut rc2 = (self.cutoff * self.cutoff) as f32;
                let mut c6 = self.c6;
                let mut c12 = self.c12;
                let mut e6 = self.e6;
                let mut e12 = self.e12;
                let mut vs = self.vshift;
                let mut ke = coul_ke;
                let mut al = alpha;
                let mut a2 = a2_16;
                let mut al3 = a3;
                let mut s_rs2 = self.spline.map_or(0.0, |s| s.r_s_sq as f32);
                let mut s_rc = self.spline.map_or(0.0, |s| s.r_c as f32);
                let mut s_a = self.spline.map_or(0.0, |s| s.a as f32);
                let mut s_b = self.spline.map_or(0.0, |s| s.b as f32);
                let mut args: [*mut c_void; 24] = [
                    &mut b2 as *mut _ as *mut c_void,
                    &mut b3 as *mut _ as *mut c_void,
                    &mut b5 as *mut _ as *mut c_void,
                    &mut b6 as *mut _ as *mut c_void,
                    &mut b10 as *mut _ as *mut c_void,
                    &mut b11 as *mut _ as *mut c_void,
                    &mut b18 as *mut _ as *mut c_void,
                    &mut n_atoms as *mut _ as *mut c_void,
                    &mut max_nbr as *mut _ as *mut c_void,
                    &mut fl as *mut _ as *mut c_void,
                    &mut rc2 as *mut _ as *mut c_void,
                    &mut c6 as *mut _ as *mut c_void,
                    &mut c12 as *mut _ as *mut c_void,
                    &mut e6 as *mut _ as *mut c_void,
                    &mut e12 as *mut _ as *mut c_void,
                    &mut vs as *mut _ as *mut c_void,
                    &mut ke as *mut _ as *mut c_void,
                    &mut al as *mut _ as *mut c_void,
                    &mut a2 as *mut _ as *mut c_void,
                    &mut al3 as *mut _ as *mut c_void,
                    &mut s_rs2 as *mut _ as *mut c_void,
                    &mut s_rc as *mut _ as *mut c_void,
                    &mut s_a as *mut _ as *mut c_void,
                    &mut s_b as *mut _ as *mut c_void,
                ];
                launch_kernel(
                    &self.api,
                    self.k.nb_forces[compute_energy as usize],
                    (self.wg_nb(), 1, 1),
                    self.nb_block(),
                    0,
                    self.stream,
                    &mut args,
                    "nb_forces",
                )?;
            }
            self.prof_mark("pair forces")?;

            if do_pme {
                let mut inv_qf = INV_Q_FIXED_SCALE;
                let mut pairs = merged.spread_packed as u32;
                let mut a0: [*mut c_void; 4] = [
                    &mut b12 as *mut _ as *mut c_void,
                    &mut b13 as *mut _ as *mut c_void,
                    &mut inv_qf as *mut _ as *mut c_void,
                    &mut pairs as *mut _ as *mut c_void,
                ];
                launch_kernel(
                    &self.api,
                    self.k.pme_fft[0],
                    (kx, gy_modes[0], 1),
                    (128, 1, 1),
                    self.tile_smem(),
                    self.stream,
                    &mut a0,
                    "pme_fft_0",
                )?;
                self.prof_mark("FFT pass 0")?;
            }

            let run_bonded = self.is_water
                && (self.is_flexible
                    || (self.has_coul
                        && (compute_energy || !self.is_rigid || !merged.skip_rigid_excl)));
            if run_bonded {
                let mut bflags = 0u32;
                if self.has_coul {
                    bflags |= 1;
                }
                if self.is_flexible {
                    bflags |= 2;
                }
                if compute_energy {
                    bflags |= 4;
                }
                let mut n_mol = self.n_mol as u32;
                let mut r0 = self.r0;
                let mut kb = self.kb_bond;
                let mut th0 = self.theta0;
                let mut sin0 = (self.theta0 as f64).sin() as f32;
                let mut cos0 = (self.theta0 as f64).cos() as f32;
                let mut kth = self.ktheta;
                let mut ke = coul_ke;
                let mut al = alpha;
                let mut a2 = a2_16;
                let mut al3 = a3;
                let mut args: [*mut c_void; 15] = [
                    &mut b0 as *mut _ as *mut c_void,
                    &mut b2 as *mut _ as *mut c_void,
                    &mut b3 as *mut _ as *mut c_void,
                    &mut n_mol as *mut _ as *mut c_void,
                    &mut bflags as *mut _ as *mut c_void,
                    &mut r0 as *mut _ as *mut c_void,
                    &mut kb as *mut _ as *mut c_void,
                    &mut th0 as *mut _ as *mut c_void,
                    &mut sin0 as *mut _ as *mut c_void,
                    &mut cos0 as *mut _ as *mut c_void,
                    &mut kth as *mut _ as *mut c_void,
                    &mut ke as *mut _ as *mut c_void,
                    &mut al as *mut _ as *mut c_void,
                    &mut a2 as *mut _ as *mut c_void,
                    &mut al3 as *mut _ as *mut c_void,
                ];
                launch_kernel(
                    &self.api,
                    self.k.bonded_excl,
                    (wg_mol, 1, 1),
                    (128, 1, 1),
                    0,
                    self.stream,
                    &mut args,
                    "bonded_excl",
                )?;
                self.prof_mark("bonds and exclusions")?;
            }

            if do_pme {
                if let Some(f_plane) = self.k.pme_fft_plane {
                    let mut n_ev = gy_modes[2];
                    let mut ce = compute_energy as u32;
                    let mut ev_off = self.pme_ev_offset as u32;
                    let mut args: [*mut c_void; 6] = [
                        &mut b13 as *mut _ as *mut c_void,
                        &mut b14 as *mut _ as *mut c_void,
                        &mut b15 as *mut _ as *mut c_void,
                        &mut n_ev as *mut _ as *mut c_void,
                        &mut ce as *mut _ as *mut c_void,
                        &mut ev_off as *mut _ as *mut c_void,
                    ];
                    launch_kernel(
                        &self.api,
                        f_plane,
                        (kh, 1, 1),
                        (512, 1, 1),
                        self.fft_plane_smem as u32,
                        self.stream,
                        &mut args,
                        "pme_fft_plane",
                    )?;
                    self.prof_mark("FFT passes 1, 2, 3")?;
                } else {
                    let mut a1: [*mut c_void; 2] = [
                        &mut b13 as *mut _ as *mut c_void,
                        &mut b14 as *mut _ as *mut c_void,
                    ];
                    launch_kernel(
                        &self.api,
                        self.k.pme_fft[1],
                        (kh, gy_modes[1], 1),
                        (128, 1, 1),
                        self.tile_smem(),
                        self.stream,
                        &mut a1,
                        "pme_fft_1",
                    )?;
                    self.prof_mark("FFT pass 1")?;

                    let mut ce = compute_energy as u32;
                    let mut ev_off = self.pme_ev_offset as u32;
                    let mut a2: [*mut c_void; 5] = [
                        &mut b13 as *mut _ as *mut c_void,
                        &mut b14 as *mut _ as *mut c_void,
                        &mut b15 as *mut _ as *mut c_void,
                        &mut ce as *mut _ as *mut c_void,
                        &mut ev_off as *mut _ as *mut c_void,
                    ];
                    launch_kernel(
                        &self.api,
                        self.k.pme_fft[2],
                        (kh, gy_modes[2], 1),
                        (128, 1, 1),
                        self.tile_smem(),
                        self.stream,
                        &mut a2,
                        "pme_fft_2",
                    )?;
                    self.prof_mark("FFT pass 2")?;

                    let mut a3: [*mut c_void; 2] = [
                        &mut b13 as *mut _ as *mut c_void,
                        &mut b14 as *mut _ as *mut c_void,
                    ];
                    launch_kernel(
                        &self.api,
                        self.k.pme_fft[3],
                        (kh, gy_modes[3], 1),
                        (128, 1, 1),
                        self.tile_smem(),
                        self.stream,
                        &mut a3,
                        "pme_fft_3",
                    )?;
                    self.prof_mark("FFT pass 3")?;
                }

                let mut a4: [*mut c_void; 2] = [
                    &mut b13 as *mut _ as *mut c_void,
                    &mut b14 as *mut _ as *mut c_void,
                ];
                launch_kernel(
                    &self.api,
                    self.k.pme_fft[4],
                    (ky, gy_modes[4], 1),
                    (128, 1, 1),
                    self.tile_smem(),
                    self.stream,
                    &mut a4,
                    "pme_fft_4",
                )?;
                self.prof_mark("FFT pass 4")?;

                if !merged.gather_later {
                    self.launch_pme_gather(merged.gather_scale)?;
                    self.prof_mark("PME gather")?;
                }
            }

            if !early {
                let need = self.launch_examine_moves((list == Some(false)) as u32)?;
                self.prof_mark("list check")?;
                if need {
                    self.launch_list_rebuild()?;
                    self.prof_mark("list rebuild")?;
                }
            }
        }
        Ok(())
    }

    fn launch_pme_gather(&self, scale: f32) -> Result<(), String> {
        let mut b0 = self.bufs[0].ptr;
        let mut b2 = self.bufs[2].ptr;
        let mut b13 = self.bufs[13].ptr;
        let mut n_atoms = self.n_atoms as u32;
        let mut sc = scale;
        let mut ag: [*mut c_void; 5] = [
            &mut b0 as *mut _ as *mut c_void,
            &mut b2 as *mut _ as *mut c_void,
            &mut b13 as *mut _ as *mut c_void,
            &mut n_atoms as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
        ];
        unsafe {
            launch_kernel(
                &self.api,
                self.k.pme_gather,
                (self.wg_gather(), 1, 1),
                (128, 1, 1),
                0,
                self.stream,
                &mut ag,
                "pme_gather",
            )
        }
    }

    fn launch_pme_only(&self, compute_energy: bool, gather_scale: f32) -> Result<(), String> {
        let [kx, ky, _] = self.pme_k.map(|k| k as u32);
        let kh = self.pme_kh as u32;
        let gy_modes = [
            ky.div_ceil(16),
            kx.div_ceil(8),
            ky.div_ceil(8),
            kx.div_ceil(8),
            kx.div_ceil(16),
        ];
        let mut b0 = self.bufs[0].ptr;
        let mut b12 = self.bufs[12].ptr;
        let mut b13 = self.bufs[13].ptr;
        let mut b14 = self.bufs[14].ptr;
        let mut b15 = self.bufs[15].ptr;
        unsafe {
            let mut n_atoms = self.n_atoms as u32;
            let mut qfs = Q_FIXED_SCALE;
            let mut sp: [*mut c_void; 4] = [
                &mut b0 as *mut _ as *mut c_void,
                &mut b12 as *mut _ as *mut c_void,
                &mut n_atoms as *mut _ as *mut c_void,
                &mut qfs as *mut _ as *mut c_void,
            ];
            let wg_spread = self.n_atoms.div_ceil(8).min(65_535) as u32;
            launch_kernel(
                &self.api,
                self.k.pme_spread,
                (wg_spread, 1, 1),
                (128, 1, 1),
                0,
                self.stream,
                &mut sp,
                "pme_spread",
            )?;
            let mut inv_qf = INV_Q_FIXED_SCALE;
            let mut pairs = 0u32;
            let mut a0: [*mut c_void; 4] = [
                &mut b12 as *mut _ as *mut c_void,
                &mut b13 as *mut _ as *mut c_void,
                &mut inv_qf as *mut _ as *mut c_void,
                &mut pairs as *mut _ as *mut c_void,
            ];
            launch_kernel(
                &self.api,
                self.k.pme_fft[0],
                (kx, gy_modes[0], 1),
                (128, 1, 1),
                self.tile_smem(),
                self.stream,
                &mut a0,
                "pme_fft_0",
            )?;
            if let Some(f_plane) = self.k.pme_fft_plane {
                let mut n_ev = gy_modes[2];
                let mut ce = compute_energy as u32;
                let mut ev_off = self.pme_ev_offset as u32;
                let mut args: [*mut c_void; 6] = [
                    &mut b13 as *mut _ as *mut c_void,
                    &mut b14 as *mut _ as *mut c_void,
                    &mut b15 as *mut _ as *mut c_void,
                    &mut n_ev as *mut _ as *mut c_void,
                    &mut ce as *mut _ as *mut c_void,
                    &mut ev_off as *mut _ as *mut c_void,
                ];
                launch_kernel(
                    &self.api,
                    f_plane,
                    (kh, 1, 1),
                    (512, 1, 1),
                    self.fft_plane_smem as u32,
                    self.stream,
                    &mut args,
                    "pme_fft_plane",
                )?;
            } else {
                let mut a1: [*mut c_void; 2] = [
                    &mut b13 as *mut _ as *mut c_void,
                    &mut b14 as *mut _ as *mut c_void,
                ];
                launch_kernel(
                    &self.api,
                    self.k.pme_fft[1],
                    (kh, gy_modes[1], 1),
                    (128, 1, 1),
                    self.tile_smem(),
                    self.stream,
                    &mut a1,
                    "pme_fft_1",
                )?;
                let mut ce = compute_energy as u32;
                let mut ev_off = self.pme_ev_offset as u32;
                let mut a2: [*mut c_void; 5] = [
                    &mut b13 as *mut _ as *mut c_void,
                    &mut b14 as *mut _ as *mut c_void,
                    &mut b15 as *mut _ as *mut c_void,
                    &mut ce as *mut _ as *mut c_void,
                    &mut ev_off as *mut _ as *mut c_void,
                ];
                launch_kernel(
                    &self.api,
                    self.k.pme_fft[2],
                    (kh, gy_modes[2], 1),
                    (128, 1, 1),
                    self.tile_smem(),
                    self.stream,
                    &mut a2,
                    "pme_fft_2",
                )?;
                let mut a3: [*mut c_void; 2] = [
                    &mut b13 as *mut _ as *mut c_void,
                    &mut b14 as *mut _ as *mut c_void,
                ];
                launch_kernel(
                    &self.api,
                    self.k.pme_fft[3],
                    (kh, gy_modes[3], 1),
                    (128, 1, 1),
                    self.tile_smem(),
                    self.stream,
                    &mut a3,
                    "pme_fft_3",
                )?;
            }
            let mut a4: [*mut c_void; 2] = [
                &mut b13 as *mut _ as *mut c_void,
                &mut b14 as *mut _ as *mut c_void,
            ];
            launch_kernel(
                &self.api,
                self.k.pme_fft[4],
                (ky, gy_modes[4], 1),
                (128, 1, 1),
                self.tile_smem(),
                self.stream,
                &mut a4,
                "pme_fft_4",
            )?;
        }
        if gather_scale != 0.0 {
            self.launch_pme_gather(gather_scale)?;
        }
        Ok(())
    }

    fn launch_settle(
        &self,
        mode: u32,
        compute_vir: bool,
        pre_k: f32,
        post_k: f32,
        drift: f32,
    ) -> Result<(), String> {
        let mut b0 = self.bufs[0].ptr;
        let mut b1 = self.bufs[1].ptr;
        let mut b2 = self.bufs[2].ptr;
        let mut b3 = self.bufs[3].ptr;
        let mut n_items = self.n_items as u32;
        let mut m = mode;
        let mut cv = compute_vir as u32;
        let mut pk = pre_k;
        let mut qk = post_k;
        let mut dt = drift;
        let mut imo = (1.0 / self.m_o) as f32;
        let mut imh = (1.0 / self.m_h) as f32;
        let mut doh2 = (self.d_oh * self.d_oh) as f32;
        let mut dhh2 = (self.d_hh * self.d_hh) as f32;
        let mut args: [*mut c_void; 14] = [
            &mut b0 as *mut _ as *mut c_void,
            &mut b1 as *mut _ as *mut c_void,
            &mut b2 as *mut _ as *mut c_void,
            &mut b3 as *mut _ as *mut c_void,
            &mut n_items as *mut _ as *mut c_void,
            &mut m as *mut _ as *mut c_void,
            &mut cv as *mut _ as *mut c_void,
            &mut pk as *mut _ as *mut c_void,
            &mut qk as *mut _ as *mut c_void,
            &mut dt as *mut _ as *mut c_void,
            &mut imo as *mut _ as *mut c_void,
            &mut imh as *mut _ as *mut c_void,
            &mut doh2 as *mut _ as *mut c_void,
            &mut dhh2 as *mut _ as *mut c_void,
        ];
        unsafe {
            launch_kernel(
                &self.api,
                self.k.settle,
                (self.n_items.div_ceil(128) as u32, 1, 1),
                (128, 1, 1),
                0,
                self.stream,
                &mut args,
                "settle",
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_water_step(
        &self,
        mode: u32,
        compute_vir: bool,
        pre_k: f32,
        post_k: f32,
        drift: f32,
        q_fixed_scale: f32,
        gather_scale: f32,
    ) -> Result<(), String> {
        let mut b0 = self.bufs[0].ptr;
        let mut b1 = self.bufs[1].ptr;
        let mut b2 = self.bufs[2].ptr;
        let mut b3 = self.bufs[3].ptr;
        let mut b4 = self.bufs[4].ptr;
        let mut b5 = self.bufs[5].ptr;
        let mut b6 = self.bufs[6].ptr;
        let mut b12 = self.bufs[12].ptr;
        let mut b13 = self.bufs[13].ptr;
        let mut b16 = self.bufs[16].ptr;
        let mut b17 = self.bufs[17].ptr;
        let mut n_items = self.n_items as u32;
        let mut m = mode;
        let mut cv = compute_vir as u32;
        let mut pk = pre_k;
        let mut qk = post_k;
        let mut dt = drift;
        let mut imo = (1.0 / self.m_o) as f32;
        let mut imh = (1.0 / self.m_h) as f32;
        let mut doh2 = (self.d_oh * self.d_oh) as f32;
        let mut dhh2 = (self.d_hh * self.d_hh) as f32;
        let mut cw = self.center_w as f32;
        let mut sc = self.steps_check();
        let mut mm = self.move_max as f32;
        let mut qfs = q_fixed_scale;
        let mut gs = gather_scale;
        let mut args: [*mut c_void; 26] = [
            &mut b0 as *mut _ as *mut c_void,
            &mut b1 as *mut _ as *mut c_void,
            &mut b2 as *mut _ as *mut c_void,
            &mut b3 as *mut _ as *mut c_void,
            &mut b4 as *mut _ as *mut c_void,
            &mut b5 as *mut _ as *mut c_void,
            &mut b6 as *mut _ as *mut c_void,
            &mut b12 as *mut _ as *mut c_void,
            &mut b13 as *mut _ as *mut c_void,
            &mut b16 as *mut _ as *mut c_void,
            &mut b17 as *mut _ as *mut c_void,
            &mut n_items as *mut _ as *mut c_void,
            &mut m as *mut _ as *mut c_void,
            &mut cv as *mut _ as *mut c_void,
            &mut pk as *mut _ as *mut c_void,
            &mut qk as *mut _ as *mut c_void,
            &mut dt as *mut _ as *mut c_void,
            &mut imo as *mut _ as *mut c_void,
            &mut imh as *mut _ as *mut c_void,
            &mut doh2 as *mut _ as *mut c_void,
            &mut dhh2 as *mut _ as *mut c_void,
            &mut cw as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
            &mut mm as *mut _ as *mut c_void,
            &mut qfs as *mut _ as *mut c_void,
            &mut gs as *mut _ as *mut c_void,
        ];
        unsafe {
            launch_kernel(
                &self.api,
                self.k.water_step,
                (self.wg_water_step(), 1, 1),
                (128, 1, 1),
                0,
                self.stream,
                &mut args,
                "water_step",
            )
        }
    }

    fn launch_vv_step(
        &self,
        mode: u32,
        zero_vir: bool,
        kick_dt: f32,
        drift_dt: f32,
    ) -> Result<(), String> {
        let mut b0 = self.bufs[0].ptr;
        let mut b1 = self.bufs[1].ptr;
        let mut b2 = self.bufs[2].ptr;
        let mut b3 = self.bufs[3].ptr;
        let mut n_atoms = self.n_atoms as u32;
        let mut m = mode;
        let mut zv = zero_vir as u32;
        let mut kdt = kick_dt;
        let mut ddt = drift_dt;
        let mut args: [*mut c_void; 9] = [
            &mut b0 as *mut _ as *mut c_void,
            &mut b1 as *mut _ as *mut c_void,
            &mut b2 as *mut _ as *mut c_void,
            &mut b3 as *mut _ as *mut c_void,
            &mut n_atoms as *mut _ as *mut c_void,
            &mut m as *mut _ as *mut c_void,
            &mut zv as *mut _ as *mut c_void,
            &mut kdt as *mut _ as *mut c_void,
            &mut ddt as *mut _ as *mut c_void,
        ];
        unsafe {
            launch_kernel(
                &self.api,
                self.k.vv_step,
                (self.n_atoms.div_ceil(128) as u32, 1, 1),
                (128, 1, 1),
                0,
                self.stream,
                &mut args,
                "vv_step",
            )
        }
    }

    fn launch_thermostat(&self, d: CsvrDraw) -> Result<(), String> {
        let wg_atoms = self.n_atoms.div_ceil(128) as u32;
        let mut b1 = self.bufs[1].ptr;
        let mut b3 = self.bufs[3].ptr;
        let mut b19 = self.bufs[19].ptr;
        let mut n_atoms = self.n_atoms as u32;
        let mut rc = d.root_c as f32;
        let mut g = d.g as f32;
        let mut h = d.h as f32;
        let mut hs = self.bath.map_or(0.0, |b| (b.kick() > 0.0) as u32 as f32);
        for (mode, groups) in [(0u32, wg_atoms), (1u32, 1u32), (2u32, wg_atoms)] {
            let mut m = mode;
            let mut args: [*mut c_void; 9] = [
                &mut b1 as *mut _ as *mut c_void,
                &mut b3 as *mut _ as *mut c_void,
                &mut b19 as *mut _ as *mut c_void,
                &mut n_atoms as *mut _ as *mut c_void,
                &mut m as *mut _ as *mut c_void,
                &mut rc as *mut _ as *mut c_void,
                &mut g as *mut _ as *mut c_void,
                &mut h as *mut _ as *mut c_void,
                &mut hs as *mut _ as *mut c_void,
            ];
            unsafe {
                launch_kernel(
                    &self.api,
                    self.k.csvr_step,
                    (groups, 1, 1),
                    (128, 1, 1),
                    0,
                    self.stream,
                    &mut args,
                    "csvr_step",
                )?;
            }
            self.prof_mark("thermostat")?;
        }
        Ok(())
    }

    fn launch_com(&self) -> Result<(), String> {
        let wg_atoms = self.n_atoms.div_ceil(128) as u32;
        let mass: f64 = self.masses.iter().sum();
        let mut b1 = self.bufs[1].ptr;
        let mut b21 = self.bufs[21].ptr;
        let mut n_atoms = self.n_atoms as u32;
        let mut inv_mass = if mass > 0.0 { (1.0 / mass) as f32 } else { 0.0 };
        for (mode, groups) in [(0u32, wg_atoms), (1u32, 1u32), (2u32, wg_atoms)] {
            let mut m = mode;
            let mut args: [*mut c_void; 5] = [
                &mut b1 as *mut _ as *mut c_void,
                &mut b21 as *mut _ as *mut c_void,
                &mut n_atoms as *mut _ as *mut c_void,
                &mut m as *mut _ as *mut c_void,
                &mut inv_mass as *mut _ as *mut c_void,
            ];
            unsafe {
                launch_kernel(
                    &self.api,
                    self.k.com_step,
                    (groups, 1, 1),
                    (128, 1, 1),
                    0,
                    self.stream,
                    &mut args,
                    "com_step",
                )?;
            }
            self.prof_mark("center of mass")?;
        }
        Ok(())
    }

    // -------------------------------------------------------------------------
    // CUDA Graph builder (`WHILE` steady-state loop with nested `IF` rebuild)
    // -------------------------------------------------------------------------

    fn invalidate_steady_graph(&mut self) {
        if let Some(sg) = self.steady_graph.take() {
            unsafe {
                let _ = (self.api.cuGraphExecDestroy)(sg.exec);
                let _ = (self.api.cuGraphDestroy)(sg.graph);
            }
        }
    }

    fn populate_rebuild_graph(&self, g: CUgraph) -> Result<(), String> {
        let wg_items = self.n_items.div_ceil(128) as u32;
        let stride = if self.use_water_mol {
            self.sites as u32
        } else {
            1u32
        };
        let mut b0 = self.bufs[0].ptr;
        let mut b1 = self.bufs[1].ptr;
        let mut b3 = self.bufs[3].ptr;
        let mut b4 = self.bufs[4].ptr;
        let mut b5 = self.bufs[5].ptr;
        let mut b6 = self.bufs[6].ptr;
        let mut b7 = self.bufs[7].ptr;
        let mut b8 = self.bufs[8].ptr;
        let mut b9 = self.bufs[9].ptr;
        let mut b10 = self.bufs[10].ptr;
        let mut b11 = self.bufs[11].ptr;
        let mut b16 = self.bufs[16].ptr;
        let mut b17 = self.bufs[17].ptr;

        unsafe {
            let mut n_items = self.n_items as u32;
            let mut st = stride;
            let mut cw = self.center_w as f32;
            let mut a_cnt: [*mut c_void; 6] = [
                &mut b0 as *mut _ as *mut c_void,
                &mut b7 as *mut _ as *mut c_void,
                &mut b9 as *mut _ as *mut c_void,
                &mut n_items as *mut _ as *mut c_void,
                &mut st as *mut _ as *mut c_void,
                &mut cw as *mut _ as *mut c_void,
            ];
            let n0 = add_kernel_node(
                &self.api,
                g,
                &[],
                self.k.cell_count,
                (wg_items, 1, 1),
                (128, 1, 1),
                0,
                &mut a_cnt,
                "graph:cell_count",
            )?;

            let mut n_cells = self.n_cells as u32;
            let mut n_blk = self.n_prefix_blocks as u32;
            let mut bbase = self.prefix_block_base as u32;
            let mut m0 = 0u32;
            let mut a_p0: [*mut c_void; 6] = [
                &mut b7 as *mut _ as *mut c_void,
                &mut b8 as *mut _ as *mut c_void,
                &mut n_cells as *mut _ as *mut c_void,
                &mut n_blk as *mut _ as *mut c_void,
                &mut m0 as *mut _ as *mut c_void,
                &mut bbase as *mut _ as *mut c_void,
            ];
            let n1 = add_kernel_node(
                &self.api,
                g,
                &[n0],
                self.k.cell_prefix,
                (n_blk, 1, 1),
                (256, 1, 1),
                0,
                &mut a_p0,
                "graph:cell_prefix(0)",
            )?;

            let mut m1 = 1u32;
            let mut a_p1: [*mut c_void; 6] = [
                &mut b7 as *mut _ as *mut c_void,
                &mut b8 as *mut _ as *mut c_void,
                &mut n_cells as *mut _ as *mut c_void,
                &mut n_blk as *mut _ as *mut c_void,
                &mut m1 as *mut _ as *mut c_void,
                &mut bbase as *mut _ as *mut c_void,
            ];
            let n2 = add_kernel_node(
                &self.api,
                g,
                &[n1],
                self.k.cell_prefix,
                (1, 1, 1),
                (256, 1, 1),
                0,
                &mut a_p1,
                "graph:cell_prefix(1)",
            )?;

            let mut m2 = 2u32;
            let mut a_p2: [*mut c_void; 6] = [
                &mut b7 as *mut _ as *mut c_void,
                &mut b8 as *mut _ as *mut c_void,
                &mut n_cells as *mut _ as *mut c_void,
                &mut n_blk as *mut _ as *mut c_void,
                &mut m2 as *mut _ as *mut c_void,
                &mut bbase as *mut _ as *mut c_void,
            ];
            let n3 = add_kernel_node(
                &self.api,
                g,
                &[n2],
                self.k.cell_prefix,
                (n_blk, 1, 1),
                (256, 1, 1),
                0,
                &mut a_p2,
                "graph:cell_prefix(2)",
            )?;

            let n4 = if self.use_water_mol {
                let mut mode = 0u32;
                let mut sc = self.steps_check();
                let mut mm = self.move_max as f32;
                let mut a_wp: [*mut c_void; 13] = [
                    &mut b0 as *mut _ as *mut c_void,
                    &mut b4 as *mut _ as *mut c_void,
                    &mut b5 as *mut _ as *mut c_void,
                    &mut b6 as *mut _ as *mut c_void,
                    &mut b8 as *mut _ as *mut c_void,
                    &mut b9 as *mut _ as *mut c_void,
                    &mut b16 as *mut _ as *mut c_void,
                    &mut b17 as *mut _ as *mut c_void,
                    &mut n_items as *mut _ as *mut c_void,
                    &mut mode as *mut _ as *mut c_void,
                    &mut cw as *mut _ as *mut c_void,
                    &mut sc as *mut _ as *mut c_void,
                    &mut mm as *mut _ as *mut c_void,
                ];
                add_kernel_node(
                    &self.api,
                    g,
                    &[n3],
                    self.k.water_pack,
                    (wg_items, 1, 1),
                    (128, 1, 1),
                    0,
                    &mut a_wp,
                    "graph:water_pack(0)",
                )?
            } else {
                let mut n_atoms = self.n_atoms as u32;
                let mut mode0 = 0u32;
                let mut a_sc: [*mut c_void; 11] = [
                    &mut b0 as *mut _ as *mut c_void,
                    &mut b1 as *mut _ as *mut c_void,
                    &mut b3 as *mut _ as *mut c_void,
                    &mut b4 as *mut _ as *mut c_void,
                    &mut b5 as *mut _ as *mut c_void,
                    &mut b6 as *mut _ as *mut c_void,
                    &mut b8 as *mut _ as *mut c_void,
                    &mut b9 as *mut _ as *mut c_void,
                    &mut b17 as *mut _ as *mut c_void,
                    &mut n_atoms as *mut _ as *mut c_void,
                    &mut mode0 as *mut _ as *mut c_void,
                ];
                add_kernel_node(
                    &self.api,
                    g,
                    &[n3],
                    self.k.cell_scatter,
                    (wg_items, 1, 1),
                    (128, 1, 1),
                    0,
                    &mut a_sc,
                    "graph:cell_scatter",
                )?
            };

            if self.sorted_lj {
                let mut n_atoms = self.n_atoms as u32;
                let mut mode1 = 1u32;
                let mut a_cm: [*mut c_void; 11] = [
                    &mut b0 as *mut _ as *mut c_void,
                    &mut b1 as *mut _ as *mut c_void,
                    &mut b3 as *mut _ as *mut c_void,
                    &mut b4 as *mut _ as *mut c_void,
                    &mut b5 as *mut _ as *mut c_void,
                    &mut b6 as *mut _ as *mut c_void,
                    &mut b8 as *mut _ as *mut c_void,
                    &mut b9 as *mut _ as *mut c_void,
                    &mut b17 as *mut _ as *mut c_void,
                    &mut n_atoms as *mut _ as *mut c_void,
                    &mut mode1 as *mut _ as *mut c_void,
                ];
                let _n5_commit = add_kernel_node(
                    &self.api,
                    g,
                    &[n4],
                    self.k.cell_scatter,
                    (wg_items, 1, 1),
                    (128, 1, 1),
                    0,
                    &mut a_cm,
                    "graph:cell_scatter_commit",
                )?;
            }

            let mut max_nbr = self.max_nbr as u32;
            let mut rlist_sq = (self.r_list * self.r_list) as f32;
            let mut ll = self.lanes_list;
            let mut rx = self.reach[0];
            let mut ry = self.reach[1];
            let mut rz = self.reach[2];
            let mut a_nl: [*mut c_void; 13] = [
                &mut b6 as *mut _ as *mut c_void,
                &mut b8 as *mut _ as *mut c_void,
                &mut b17 as *mut _ as *mut c_void,
                &mut b10 as *mut _ as *mut c_void,
                &mut b11 as *mut _ as *mut c_void,
                &mut b16 as *mut _ as *mut c_void,
                &mut n_items as *mut _ as *mut c_void,
                &mut max_nbr as *mut _ as *mut c_void,
                &mut rlist_sq as *mut _ as *mut c_void,
                &mut ll as *mut _ as *mut c_void,
                &mut rx as *mut _ as *mut c_void,
                &mut ry as *mut _ as *mut c_void,
                &mut rz as *mut _ as *mut c_void,
            ];
            let _n5 = add_kernel_node(
                &self.api,
                g,
                &[n4],
                self.k.nlist_build,
                (self.wg_list(), 1, 1),
                (128, 1, 1),
                0,
                &mut a_nl,
                "graph:nlist_build",
            )?;
        }
        Ok(())
    }

    fn ensure_steady_graph(&mut self) -> Result<(), String> {
        if self.steady_graph.is_some() || !self.have_graph_cond {
            return Ok(());
        }
        let cond_create = self.api.cuGraphConditionalHandleCreate.unwrap();
        let add_node = self.api.cuGraphAddNode.unwrap();
        let f_list_state_graph = self.k.list_state_graph.unwrap();

        let (stages, open, mid, drift) = self.step_plan();
        let pme_every = if self.has_coul { self.pme_every } else { 1 };
        let pme_scale = self.pme_scale();
        let gcd = {
            let (mut x, mut y) = (stages, pme_every);
            while y != 0 {
                let t = x % y;
                x = y;
                y = t;
            }
            x
        };
        let k_stages = (stages / gcd) * pme_every;
        if k_stages > 8 {
            return Ok(());
        }
        let macro_steps = k_stages / stages;

        let wg_atoms = self.n_atoms.div_ceil(128) as u32;
        let wg_mol = self.n_mol.div_ceil(128) as u32;
        let (coul_ke, alpha, a2_16, a3) = self.coul_params();
        let [kx, ky, _] = self.pme_k.map(|k| k as u32);
        let kh = self.pme_kh as u32;
        let gy_modes = [
            ky.div_ceil(16),
            kx.div_ceil(8),
            ky.div_ceil(8),
            kx.div_ceil(8),
            kx.div_ceil(16),
        ];

        let mut b0 = self.bufs[0].ptr;
        let mut b1 = self.bufs[1].ptr;
        let mut b2 = self.bufs[2].ptr;
        let mut b3 = self.bufs[3].ptr;
        let mut b4 = self.bufs[4].ptr;
        let mut b5 = self.bufs[5].ptr;
        let mut b6 = self.bufs[6].ptr;
        let mut b8 = self.bufs[8].ptr;
        let mut b9 = self.bufs[9].ptr;
        let mut b10 = self.bufs[10].ptr;
        let mut b11 = self.bufs[11].ptr;
        let mut b12 = self.bufs[12].ptr;
        let mut b13 = self.bufs[13].ptr;
        let mut b14 = self.bufs[14].ptr;
        let mut b15 = self.bufs[15].ptr;
        let mut b16 = self.bufs[16].ptr;
        let mut b17 = self.bufs[17].ptr;
        let mut b18 = self.bufs[18].ptr;

        unsafe {
            let mut root_g: CUgraph = ptr::null_mut();
            self.api
                .check((self.api.cuGraphCreate)(&mut root_g, 0), "cuGraphCreate")?;

            let mut while_h: CUgraphConditionalHandle = 0;
            self.api.check(
                cond_create(
                    &mut while_h,
                    root_g,
                    self.ctx,
                    1,
                    CU_GRAPH_COND_ASSIGN_DEFAULT,
                ),
                "cuGraphConditionalHandleCreate(while)",
            )?;

            let mut while_params = CUgraphNodeParams::conditional(CUDA_CONDITIONAL_NODE_PARAMS {
                handle: while_h,
                cond_type: CU_GRAPH_COND_TYPE_WHILE,
                size: 1,
                phGraph_out: ptr::null_mut(),
                ctx: self.ctx,
            });
            let mut while_node: CUgraphNode = ptr::null_mut();
            self.api.check(
                add_node(
                    &mut while_node,
                    root_g,
                    ptr::null(),
                    ptr::null(),
                    0,
                    &mut while_params,
                ),
                "cuGraphAddNode(while)",
            )?;
            let body_g = *while_params.read_conditional().phGraph_out;

            let add_if_rebuild = |if_h: CUgraphConditionalHandle,
                                  deps: &[CUgraphNode]|
             -> Result<CUgraphNode, String> {
                let mut if_params = CUgraphNodeParams::conditional(CUDA_CONDITIONAL_NODE_PARAMS {
                    handle: if_h,
                    cond_type: CU_GRAPH_COND_TYPE_IF,
                    size: 1,
                    phGraph_out: ptr::null_mut(),
                    ctx: self.ctx,
                });
                let mut if_node: CUgraphNode = ptr::null_mut();
                self.api.check(
                    add_node(
                        &mut if_node,
                        body_g,
                        if deps.is_empty() {
                            ptr::null()
                        } else {
                            deps.as_ptr()
                        },
                        ptr::null(),
                        deps.len(),
                        &mut if_params,
                    ),
                    "cuGraphAddNode(if)",
                )?;
                let if_g = *if_params.read_conditional().phGraph_out;
                self.populate_rebuild_graph(if_g)?;
                Ok(if_node)
            };

            let mut flags = 0u32;
            if self.has_coul {
                flags |= 1;
            }
            if self.water_lj {
                flags |= 2;
            }

            let supported = (self.is_rigid && self.has_coul && self.use_water_mol)
                || (!self.has_coul && !self.use_water_mol && !self.is_rigid)
                || (self.has_coul && !self.is_rigid);
            if !supported {
                let _ = (self.api.cuGraphDestroy)(root_g);
                return Ok(());
            }

            let mut prev_deps: Vec<CUgraphNode> = Vec::new();
            for stg in 0..k_stages {
                let st = stg % stages;
                let start_is_pme = self.has_coul && (stg.is_multiple_of(pme_every));
                let end_is_pme = self.has_coul && ((stg + 1).is_multiple_of(pme_every));
                let wh = if stg + 1 == k_stages { while_h } else { 0u64 };

                let mut if_h: CUgraphConditionalHandle = 0;
                self.api.check(
                    cond_create(&mut if_h, root_g, self.ctx, 0, CU_GRAPH_COND_ASSIGN_DEFAULT),
                    "cuGraphConditionalHandleCreate(if)",
                )?;

                if self.is_rigid && self.has_coul && self.use_water_mol {
                    let split_spread = self.n_atoms >= SPLIT_SPREAD_MIN_ATOMS;
                    let split_gather = split_spread;
                    let mut n_items = self.n_items as u32;
                    let mut mode = if st == 0 { 2u32 } else { 3u32 };
                    let mut cv = 0u32;
                    let mut pk = if st == 0 { open } else { 0.0_f32 };
                    let mut qk = if st == 0 { open } else { mid };
                    let mut dt = drift;
                    let mut imo = (1.0 / self.m_o) as f32;
                    let mut imh = (1.0 / self.m_h) as f32;
                    let mut doh2 = (self.d_oh * self.d_oh) as f32;
                    let mut dhh2 = (self.d_hh * self.d_hh) as f32;
                    let mut cw = self.center_w as f32;
                    let mut sc = self.steps_check();
                    let mut mm = self.move_max as f32;
                    let mut qfs = if end_is_pme && !split_spread {
                        Q_FIXED_SCALE
                    } else {
                        0.0
                    };
                    let mut gs = if start_is_pme && !split_gather {
                        pme_scale
                    } else {
                        0.0
                    };
                    let mut ws_args: [*mut c_void; 26] = [
                        &mut b0 as *mut _ as *mut c_void,
                        &mut b1 as *mut _ as *mut c_void,
                        &mut b2 as *mut _ as *mut c_void,
                        &mut b3 as *mut _ as *mut c_void,
                        &mut b4 as *mut _ as *mut c_void,
                        &mut b5 as *mut _ as *mut c_void,
                        &mut b6 as *mut _ as *mut c_void,
                        &mut b12 as *mut _ as *mut c_void,
                        &mut b13 as *mut _ as *mut c_void,
                        &mut b16 as *mut _ as *mut c_void,
                        &mut b17 as *mut _ as *mut c_void,
                        &mut n_items as *mut _ as *mut c_void,
                        &mut mode as *mut _ as *mut c_void,
                        &mut cv as *mut _ as *mut c_void,
                        &mut pk as *mut _ as *mut c_void,
                        &mut qk as *mut _ as *mut c_void,
                        &mut dt as *mut _ as *mut c_void,
                        &mut imo as *mut _ as *mut c_void,
                        &mut imh as *mut _ as *mut c_void,
                        &mut doh2 as *mut _ as *mut c_void,
                        &mut dhh2 as *mut _ as *mut c_void,
                        &mut cw as *mut _ as *mut c_void,
                        &mut sc as *mut _ as *mut c_void,
                        &mut mm as *mut _ as *mut c_void,
                        &mut qfs as *mut _ as *mut c_void,
                        &mut gs as *mut _ as *mut c_void,
                    ];
                    let n_ws = add_kernel_node(
                        &self.api,
                        body_g,
                        &prev_deps,
                        self.k.water_step,
                        (self.wg_water_step(), 1, 1),
                        (128, 1, 1),
                        0,
                        &mut ws_args,
                        "graph:water_step",
                    )?;

                    let mut max_nbr = self.max_nbr as u32;
                    let mut fl = flags;
                    let mut rc2 = (self.cutoff * self.cutoff) as f32;
                    let mut r2_cmax = (self.r_center * self.r_center) as f32;
                    let mut c6 = self.c6;
                    let mut c12 = self.c12;
                    let mut e6 = self.e6;
                    let mut e12 = self.e12;
                    let mut vs = self.vshift;
                    let mut qq_oo = coul_ke * self.q_o * self.q_o;
                    let mut qq_oh = coul_ke * self.q_o * self.q_h;
                    let mut qq_hh = coul_ke * self.q_h * self.q_h;
                    let mut al = alpha;
                    let mut a2 = a2_16;
                    let mut al3 = a3;
                    let mut lw = self.lanes_water;
                    let mut ke = coul_ke;
                    let mut wnb_args: [*mut c_void; 25] = [
                        &mut b2 as *mut _ as *mut c_void,
                        &mut b3 as *mut _ as *mut c_void,
                        &mut b5 as *mut _ as *mut c_void,
                        &mut b6 as *mut _ as *mut c_void,
                        &mut b10 as *mut _ as *mut c_void,
                        &mut b11 as *mut _ as *mut c_void,
                        &mut b18 as *mut _ as *mut c_void,
                        &mut n_items as *mut _ as *mut c_void,
                        &mut max_nbr as *mut _ as *mut c_void,
                        &mut fl as *mut _ as *mut c_void,
                        &mut rc2 as *mut _ as *mut c_void,
                        &mut r2_cmax as *mut _ as *mut c_void,
                        &mut c6 as *mut _ as *mut c_void,
                        &mut c12 as *mut _ as *mut c_void,
                        &mut e6 as *mut _ as *mut c_void,
                        &mut e12 as *mut _ as *mut c_void,
                        &mut vs as *mut _ as *mut c_void,
                        &mut qq_oo as *mut _ as *mut c_void,
                        &mut qq_oh as *mut _ as *mut c_void,
                        &mut qq_hh as *mut _ as *mut c_void,
                        &mut al as *mut _ as *mut c_void,
                        &mut a2 as *mut _ as *mut c_void,
                        &mut al3 as *mut _ as *mut c_void,
                        &mut lw as *mut _ as *mut c_void,
                        &mut ke as *mut _ as *mut c_void,
                    ];
                    let n_wnb = add_kernel_node(
                        &self.api,
                        body_g,
                        &[n_ws],
                        self.k.water_nb[0],
                        (self.wg_water_nb(), 1, 1),
                        (128, 1, 1),
                        0,
                        &mut wnb_args,
                        "graph:water_nb",
                    )?;

                    let mut rmode = 1u32;
                    let mut nst = self.nstlist as u32;
                    let mut sm = self.site_max as f32 + 1.0e-6;
                    let mut wh_arg = wh;
                    let mut ih = if_h;
                    let mut ls_args: [*mut c_void; 6] = [
                        &mut b16 as *mut _ as *mut c_void,
                        &mut rmode as *mut _ as *mut c_void,
                        &mut nst as *mut _ as *mut c_void,
                        &mut sm as *mut _ as *mut c_void,
                        &mut wh_arg as *mut _ as *mut c_void,
                        &mut ih as *mut _ as *mut c_void,
                    ];
                    let n_ls = add_kernel_node(
                        &self.api,
                        body_g,
                        &[n_ws],
                        f_list_state_graph,
                        (1, 1, 1),
                        (1, 1, 1),
                        0,
                        &mut ls_args,
                        "graph:list_state",
                    )?;

                    let n_f4 = if end_is_pme {
                        let f0_dep = if split_spread {
                            let mut n_atoms = self.n_atoms as u32;
                            let mut qfs_sp = Q_FIXED_SCALE;
                            let mut sp_args: [*mut c_void; 4] = [
                                &mut b0 as *mut _ as *mut c_void,
                                &mut b12 as *mut _ as *mut c_void,
                                &mut n_atoms as *mut _ as *mut c_void,
                                &mut qfs_sp as *mut _ as *mut c_void,
                            ];
                            let wg_spread = self.n_atoms.div_ceil(8).min(65_535) as u32;
                            add_kernel_node(
                                &self.api,
                                body_g,
                                &[n_ws],
                                self.k.pme_spread,
                                (wg_spread, 1, 1),
                                (128, 1, 1),
                                0,
                                &mut sp_args,
                                "graph:pme_spread",
                            )?
                        } else {
                            n_ws
                        };
                        let mut inv_qf = INV_Q_FIXED_SCALE;
                        let mut pairs = (!split_spread) as u32;
                        let mut f0_args: [*mut c_void; 4] = [
                            &mut b12 as *mut _ as *mut c_void,
                            &mut b13 as *mut _ as *mut c_void,
                            &mut inv_qf as *mut _ as *mut c_void,
                            &mut pairs as *mut _ as *mut c_void,
                        ];
                        let n_f0 = add_kernel_node(
                            &self.api,
                            body_g,
                            &[f0_dep],
                            self.k.pme_fft[0],
                            (kx, gy_modes[0], 1),
                            (128, 1, 1),
                            self.tile_smem(),
                            &mut f0_args,
                            "graph:fft0",
                        )?;

                        let n_fmid = if let Some(f_plane) = self.k.pme_fft_plane {
                            let mut n_ev = gy_modes[2];
                            let mut ce = 0u32;
                            let mut ev_off = self.pme_ev_offset as u32;
                            let mut fp_args: [*mut c_void; 6] = [
                                &mut b13 as *mut _ as *mut c_void,
                                &mut b14 as *mut _ as *mut c_void,
                                &mut b15 as *mut _ as *mut c_void,
                                &mut n_ev as *mut _ as *mut c_void,
                                &mut ce as *mut _ as *mut c_void,
                                &mut ev_off as *mut _ as *mut c_void,
                            ];
                            add_kernel_node(
                                &self.api,
                                body_g,
                                &[n_f0],
                                f_plane,
                                (kh, 1, 1),
                                (512, 1, 1),
                                self.fft_plane_smem as u32,
                                &mut fp_args,
                                "graph:fft_plane",
                            )?
                        } else {
                            let mut a1: [*mut c_void; 2] = [
                                &mut b13 as *mut _ as *mut c_void,
                                &mut b14 as *mut _ as *mut c_void,
                            ];
                            let n1 = add_kernel_node(
                                &self.api,
                                body_g,
                                &[n_f0],
                                self.k.pme_fft[1],
                                (kh, gy_modes[1], 1),
                                (128, 1, 1),
                                self.tile_smem(),
                                &mut a1,
                                "graph:fft1",
                            )?;
                            let mut ce = 0u32;
                            let mut ev_off = self.pme_ev_offset as u32;
                            let mut a2: [*mut c_void; 5] = [
                                &mut b13 as *mut _ as *mut c_void,
                                &mut b14 as *mut _ as *mut c_void,
                                &mut b15 as *mut _ as *mut c_void,
                                &mut ce as *mut _ as *mut c_void,
                                &mut ev_off as *mut _ as *mut c_void,
                            ];
                            let n2 = add_kernel_node(
                                &self.api,
                                body_g,
                                &[n1],
                                self.k.pme_fft[2],
                                (kh, gy_modes[2], 1),
                                (128, 1, 1),
                                self.tile_smem(),
                                &mut a2,
                                "graph:fft2",
                            )?;
                            let mut a3: [*mut c_void; 2] = [
                                &mut b13 as *mut _ as *mut c_void,
                                &mut b14 as *mut _ as *mut c_void,
                            ];
                            add_kernel_node(
                                &self.api,
                                body_g,
                                &[n2],
                                self.k.pme_fft[3],
                                (kh, gy_modes[3], 1),
                                (128, 1, 1),
                                self.tile_smem(),
                                &mut a3,
                                "graph:fft3",
                            )?
                        };
                        let mut f4_args: [*mut c_void; 2] = [
                            &mut b13 as *mut _ as *mut c_void,
                            &mut b14 as *mut _ as *mut c_void,
                        ];
                        Some(add_kernel_node(
                            &self.api,
                            body_g,
                            &[n_fmid],
                            self.k.pme_fft[4],
                            (ky, gy_modes[4], 1),
                            (128, 1, 1),
                            self.tile_smem(),
                            &mut f4_args,
                            "graph:fft4",
                        )?)
                    } else {
                        None
                    };

                    // Rigid-water intramolecular exclusions act purely along constrained bonds and
                    // are cancelled identically by SETTLE, so non-energy steady graph steps omit them.
                    let n_if = add_if_rebuild(if_h, &[n_wnb, n_ls])?;
                    prev_deps = match n_f4 {
                        Some(nf) if split_gather => {
                            let mut n_atoms_g = self.n_atoms as u32;
                            let mut g_scale = pme_scale;
                            let mut g_args: [*mut c_void; 5] = [
                                &mut b0 as *mut _ as *mut c_void,
                                &mut b2 as *mut _ as *mut c_void,
                                &mut b13 as *mut _ as *mut c_void,
                                &mut n_atoms_g as *mut _ as *mut c_void,
                                &mut g_scale as *mut _ as *mut c_void,
                            ];
                            let n_g = add_kernel_node(
                                &self.api,
                                body_g,
                                &[nf, n_wnb],
                                self.k.pme_gather,
                                (self.wg_gather(), 1, 1),
                                (128, 1, 1),
                                0,
                                &mut g_args,
                                "graph:pme_gather",
                            )?;
                            vec![n_if, n_g]
                        }
                        Some(nf) => vec![n_if, nf],
                        None => vec![n_if],
                    };
                } else if !self.has_coul && !self.use_water_mol && !self.is_rigid {
                    let kdt_val = if st == 0 { 2.0 * open } else { mid };
                    let merged_step = self.n_atoms <= MERGE_ATOMS_MAX;
                    let mut deps_sync: Vec<CUgraphNode> = prev_deps.clone();
                    if !merged_step {
                        let mut n_atoms = self.n_atoms as u32;
                        let mut mode = 0u32;
                        let mut zv = 0u32;
                        let mut kdt = kdt_val;
                        let mut ddt = drift;
                        let mut vv_args: [*mut c_void; 9] = [
                            &mut b0 as *mut _ as *mut c_void,
                            &mut b1 as *mut _ as *mut c_void,
                            &mut b2 as *mut _ as *mut c_void,
                            &mut b3 as *mut _ as *mut c_void,
                            &mut n_atoms as *mut _ as *mut c_void,
                            &mut mode as *mut _ as *mut c_void,
                            &mut zv as *mut _ as *mut c_void,
                            &mut kdt as *mut _ as *mut c_void,
                            &mut ddt as *mut _ as *mut c_void,
                        ];
                        let n_vv = add_kernel_node(
                            &self.api,
                            body_g,
                            &prev_deps,
                            self.k.vv_step,
                            (wg_atoms, 1, 1),
                            (128, 1, 1),
                            0,
                            &mut vv_args,
                            "graph:vv_step",
                        )?;
                        deps_sync = vec![n_vv];
                    }

                    let mut n_atoms = self.n_atoms as u32;
                    let mut sc = self.steps_check();
                    let mut mm = self.move_max as f32;
                    let mut kdt = if merged_step { kdt_val } else { 0.0 };
                    let mut ddt = if merged_step { drift } else { 0.0 };
                    let mut sp_args: [*mut c_void; 12] = [
                        &mut b0 as *mut _ as *mut c_void,
                        &mut b1 as *mut _ as *mut c_void,
                        &mut b2 as *mut _ as *mut c_void,
                        &mut b5 as *mut _ as *mut c_void,
                        &mut b6 as *mut _ as *mut c_void,
                        &mut b16 as *mut _ as *mut c_void,
                        &mut b17 as *mut _ as *mut c_void,
                        &mut n_atoms as *mut _ as *mut c_void,
                        &mut sc as *mut _ as *mut c_void,
                        &mut mm as *mut _ as *mut c_void,
                        &mut kdt as *mut _ as *mut c_void,
                        &mut ddt as *mut _ as *mut c_void,
                    ];
                    let n_sp = add_kernel_node(
                        &self.api,
                        body_g,
                        &deps_sync,
                        self.k.sync_sorted_pos,
                        (self.wg_items(), 1, 1),
                        (128, 1, 1),
                        0,
                        &mut sp_args,
                        "graph:sync_sorted_pos",
                    )?;

                    let mut rmode = 2u32;
                    let mut nst = self.nstlist as u32;
                    let mut sm = self.site_max as f32 + 1.0e-6;
                    let mut wh_arg = wh;
                    let mut ih = if_h;
                    let mut ls_args: [*mut c_void; 6] = [
                        &mut b16 as *mut _ as *mut c_void,
                        &mut rmode as *mut _ as *mut c_void,
                        &mut nst as *mut _ as *mut c_void,
                        &mut sm as *mut _ as *mut c_void,
                        &mut wh_arg as *mut _ as *mut c_void,
                        &mut ih as *mut _ as *mut c_void,
                    ];
                    let n_ls = add_kernel_node(
                        &self.api,
                        body_g,
                        &[n_sp],
                        f_list_state_graph,
                        (1, 1, 1),
                        (1, 1, 1),
                        0,
                        &mut ls_args,
                        "graph:list_state",
                    )?;
                    let n_if = add_if_rebuild(if_h, &[n_ls])?;

                    let mut max_nbr = self.max_nbr as u32;
                    let mut fl = flags;
                    let mut rc2 = (self.cutoff * self.cutoff) as f32;
                    let mut c6 = self.c6;
                    let mut c12 = self.c12;
                    let mut e6 = self.e6;
                    let mut e12 = self.e12;
                    let mut vs = self.vshift;
                    let mut ke = coul_ke;
                    let mut al = alpha;
                    let mut a2 = a2_16;
                    let mut al3 = a3;
                    let mut s_rs2 = self.spline.map_or(0.0, |s| s.r_s_sq as f32);
                    let mut s_rc = self.spline.map_or(0.0, |s| s.r_c as f32);
                    let mut s_a = self.spline.map_or(0.0, |s| s.a as f32);
                    let mut s_b = self.spline.map_or(0.0, |s| s.b as f32);
                    let mut nb_args: [*mut c_void; 24] = [
                        &mut b2 as *mut _ as *mut c_void,
                        &mut b3 as *mut _ as *mut c_void,
                        &mut b5 as *mut _ as *mut c_void,
                        &mut b6 as *mut _ as *mut c_void,
                        &mut b10 as *mut _ as *mut c_void,
                        &mut b11 as *mut _ as *mut c_void,
                        &mut b18 as *mut _ as *mut c_void,
                        &mut n_atoms as *mut _ as *mut c_void,
                        &mut max_nbr as *mut _ as *mut c_void,
                        &mut fl as *mut _ as *mut c_void,
                        &mut rc2 as *mut _ as *mut c_void,
                        &mut c6 as *mut _ as *mut c_void,
                        &mut c12 as *mut _ as *mut c_void,
                        &mut e6 as *mut _ as *mut c_void,
                        &mut e12 as *mut _ as *mut c_void,
                        &mut vs as *mut _ as *mut c_void,
                        &mut ke as *mut _ as *mut c_void,
                        &mut al as *mut _ as *mut c_void,
                        &mut a2 as *mut _ as *mut c_void,
                        &mut al3 as *mut _ as *mut c_void,
                        &mut s_rs2 as *mut _ as *mut c_void,
                        &mut s_rc as *mut _ as *mut c_void,
                        &mut s_a as *mut _ as *mut c_void,
                        &mut s_b as *mut _ as *mut c_void,
                    ];
                    let n_nb = add_kernel_node(
                        &self.api,
                        body_g,
                        &[n_if],
                        self.k.nb_forces[0],
                        (self.wg_nb(), 1, 1),
                        self.nb_block(),
                        0,
                        &mut nb_args,
                        "graph:nb_forces",
                    )?;
                    prev_deps = vec![n_nb];
                } else {
                    let mut n_atoms = self.n_atoms as u32;
                    let mut mode0 = 0u32;
                    let mut zv = 0u32;
                    let mut kdt = if st == 0 { 2.0 * open } else { mid };
                    let mut ddt = drift;
                    let mut vv_args: [*mut c_void; 9] = [
                        &mut b0 as *mut _ as *mut c_void,
                        &mut b1 as *mut _ as *mut c_void,
                        &mut b2 as *mut _ as *mut c_void,
                        &mut b3 as *mut _ as *mut c_void,
                        &mut n_atoms as *mut _ as *mut c_void,
                        &mut mode0 as *mut _ as *mut c_void,
                        &mut zv as *mut _ as *mut c_void,
                        &mut kdt as *mut _ as *mut c_void,
                        &mut ddt as *mut _ as *mut c_void,
                    ];
                    let n_vv = add_kernel_node(
                        &self.api,
                        body_g,
                        &prev_deps,
                        self.k.vv_step,
                        (wg_atoms, 1, 1),
                        (128, 1, 1),
                        0,
                        &mut vv_args,
                        "graph:vv_step",
                    )?;

                    let n_pack = if self.use_water_mol {
                        let mut n_items = self.n_items as u32;
                        let mut mode = 1u32;
                        let mut cw = self.center_w as f32;
                        let mut sc = self.steps_check();
                        let mut mm = self.move_max as f32;
                        let mut wp_args: [*mut c_void; 13] = [
                            &mut b0 as *mut _ as *mut c_void,
                            &mut b4 as *mut _ as *mut c_void,
                            &mut b5 as *mut _ as *mut c_void,
                            &mut b6 as *mut _ as *mut c_void,
                            &mut b8 as *mut _ as *mut c_void,
                            &mut b9 as *mut _ as *mut c_void,
                            &mut b16 as *mut _ as *mut c_void,
                            &mut b17 as *mut _ as *mut c_void,
                            &mut n_items as *mut _ as *mut c_void,
                            &mut mode as *mut _ as *mut c_void,
                            &mut cw as *mut _ as *mut c_void,
                            &mut sc as *mut _ as *mut c_void,
                            &mut mm as *mut _ as *mut c_void,
                        ];
                        add_kernel_node(
                            &self.api,
                            body_g,
                            &[n_vv],
                            self.k.water_pack,
                            (self.wg_items(), 1, 1),
                            (128, 1, 1),
                            0,
                            &mut wp_args,
                            "graph:water_pack(1)",
                        )?
                    } else {
                        let mut sc = self.steps_check();
                        let mut mm = self.move_max as f32;
                        let mut z0 = 0.0_f32;
                        let mut z1 = 0.0_f32;
                        let mut sp_args: [*mut c_void; 12] = [
                            &mut b0 as *mut _ as *mut c_void,
                            &mut b1 as *mut _ as *mut c_void,
                            &mut b2 as *mut _ as *mut c_void,
                            &mut b5 as *mut _ as *mut c_void,
                            &mut b6 as *mut _ as *mut c_void,
                            &mut b16 as *mut _ as *mut c_void,
                            &mut b17 as *mut _ as *mut c_void,
                            &mut n_atoms as *mut _ as *mut c_void,
                            &mut sc as *mut _ as *mut c_void,
                            &mut mm as *mut _ as *mut c_void,
                            &mut z0 as *mut _ as *mut c_void,
                            &mut z1 as *mut _ as *mut c_void,
                        ];
                        add_kernel_node(
                            &self.api,
                            body_g,
                            &[n_vv],
                            self.k.sync_sorted_pos,
                            (self.wg_items(), 1, 1),
                            (128, 1, 1),
                            0,
                            &mut sp_args,
                            "graph:sync_sorted_pos",
                        )?
                    };

                    let n_nb = if self.use_water_mol {
                        let mut n_items = self.n_items as u32;
                        let mut max_nbr = self.max_nbr as u32;
                        let mut fl = flags;
                        let mut rc2 = (self.cutoff * self.cutoff) as f32;
                        let mut r2_cmax = (self.r_center * self.r_center) as f32;
                        let mut c6 = self.c6;
                        let mut c12 = self.c12;
                        let mut e6 = self.e6;
                        let mut e12 = self.e12;
                        let mut vs = self.vshift;
                        let mut qq_oo = coul_ke * self.q_o * self.q_o;
                        let mut qq_oh = coul_ke * self.q_o * self.q_h;
                        let mut qq_hh = coul_ke * self.q_h * self.q_h;
                        let mut al = alpha;
                        let mut a2 = a2_16;
                        let mut al3 = a3;
                        let mut lw = self.lanes_water;
                        let mut ke = coul_ke;
                        let mut wnb_args: [*mut c_void; 25] = [
                            &mut b2 as *mut _ as *mut c_void,
                            &mut b3 as *mut _ as *mut c_void,
                            &mut b5 as *mut _ as *mut c_void,
                            &mut b6 as *mut _ as *mut c_void,
                            &mut b10 as *mut _ as *mut c_void,
                            &mut b11 as *mut _ as *mut c_void,
                            &mut b18 as *mut _ as *mut c_void,
                            &mut n_items as *mut _ as *mut c_void,
                            &mut max_nbr as *mut _ as *mut c_void,
                            &mut fl as *mut _ as *mut c_void,
                            &mut rc2 as *mut _ as *mut c_void,
                            &mut r2_cmax as *mut _ as *mut c_void,
                            &mut c6 as *mut _ as *mut c_void,
                            &mut c12 as *mut _ as *mut c_void,
                            &mut e6 as *mut _ as *mut c_void,
                            &mut e12 as *mut _ as *mut c_void,
                            &mut vs as *mut _ as *mut c_void,
                            &mut qq_oo as *mut _ as *mut c_void,
                            &mut qq_oh as *mut _ as *mut c_void,
                            &mut qq_hh as *mut _ as *mut c_void,
                            &mut al as *mut _ as *mut c_void,
                            &mut a2 as *mut _ as *mut c_void,
                            &mut al3 as *mut _ as *mut c_void,
                            &mut lw as *mut _ as *mut c_void,
                            &mut ke as *mut _ as *mut c_void,
                        ];
                        add_kernel_node(
                            &self.api,
                            body_g,
                            &[n_pack],
                            self.k.water_nb[0],
                            (self.wg_water_nb(), 1, 1),
                            (128, 1, 1),
                            0,
                            &mut wnb_args,
                            "graph:water_nb",
                        )?
                    } else {
                        let mut max_nbr = self.max_nbr as u32;
                        let mut fl = flags;
                        let mut rc2 = (self.cutoff * self.cutoff) as f32;
                        let mut c6 = self.c6;
                        let mut c12 = self.c12;
                        let mut e6 = self.e6;
                        let mut e12 = self.e12;
                        let mut vs = self.vshift;
                        let mut ke = coul_ke;
                        let mut al = alpha;
                        let mut a2 = a2_16;
                        let mut al3 = a3;
                        let mut s_rs2 = 0.0_f32;
                        let mut s_rc = 0.0_f32;
                        let mut s_a = 0.0_f32;
                        let mut s_b = 0.0_f32;
                        let mut nb_args: [*mut c_void; 24] = [
                            &mut b2 as *mut _ as *mut c_void,
                            &mut b3 as *mut _ as *mut c_void,
                            &mut b5 as *mut _ as *mut c_void,
                            &mut b6 as *mut _ as *mut c_void,
                            &mut b10 as *mut _ as *mut c_void,
                            &mut b11 as *mut _ as *mut c_void,
                            &mut b18 as *mut _ as *mut c_void,
                            &mut n_atoms as *mut _ as *mut c_void,
                            &mut max_nbr as *mut _ as *mut c_void,
                            &mut fl as *mut _ as *mut c_void,
                            &mut rc2 as *mut _ as *mut c_void,
                            &mut c6 as *mut _ as *mut c_void,
                            &mut c12 as *mut _ as *mut c_void,
                            &mut e6 as *mut _ as *mut c_void,
                            &mut e12 as *mut _ as *mut c_void,
                            &mut vs as *mut _ as *mut c_void,
                            &mut ke as *mut _ as *mut c_void,
                            &mut al as *mut _ as *mut c_void,
                            &mut a2 as *mut _ as *mut c_void,
                            &mut al3 as *mut _ as *mut c_void,
                            &mut s_rs2 as *mut _ as *mut c_void,
                            &mut s_rc as *mut _ as *mut c_void,
                            &mut s_a as *mut _ as *mut c_void,
                            &mut s_b as *mut _ as *mut c_void,
                        ];
                        add_kernel_node(
                            &self.api,
                            body_g,
                            &[n_pack],
                            self.k.nb_forces[0],
                            (self.wg_nb(), 1, 1),
                            self.nb_block(),
                            0,
                            &mut nb_args,
                            "graph:nb_forces",
                        )?
                    };

                    let mut rmode = 1u32;
                    let mut nst = self.nstlist as u32;
                    let mut sm = self.site_max as f32 + 1.0e-6;
                    let mut wh_arg = wh;
                    let mut ih = if_h;
                    let mut ls_args: [*mut c_void; 6] = [
                        &mut b16 as *mut _ as *mut c_void,
                        &mut rmode as *mut _ as *mut c_void,
                        &mut nst as *mut _ as *mut c_void,
                        &mut sm as *mut _ as *mut c_void,
                        &mut wh_arg as *mut _ as *mut c_void,
                        &mut ih as *mut _ as *mut c_void,
                    ];
                    let n_ls = add_kernel_node(
                        &self.api,
                        body_g,
                        &[n_pack],
                        f_list_state_graph,
                        (1, 1, 1),
                        (1, 1, 1),
                        0,
                        &mut ls_args,
                        "graph:list_state",
                    )?;

                    let n_force_done = if self.is_water && self.is_flexible {
                        let mut n_mol = self.n_mol as u32;
                        let mut bflags = 3u32;
                        let mut r0 = self.r0;
                        let mut kb = self.kb_bond;
                        let mut th0 = self.theta0;
                        let mut sin0 = (self.theta0 as f64).sin() as f32;
                        let mut cos0 = (self.theta0 as f64).cos() as f32;
                        let mut kth = self.ktheta;
                        let mut ke = coul_ke;
                        let mut al = alpha;
                        let mut a2 = a2_16;
                        let mut al3 = a3;
                        let mut be_args: [*mut c_void; 15] = [
                            &mut b0 as *mut _ as *mut c_void,
                            &mut b2 as *mut _ as *mut c_void,
                            &mut b3 as *mut _ as *mut c_void,
                            &mut n_mol as *mut _ as *mut c_void,
                            &mut bflags as *mut _ as *mut c_void,
                            &mut r0 as *mut _ as *mut c_void,
                            &mut kb as *mut _ as *mut c_void,
                            &mut th0 as *mut _ as *mut c_void,
                            &mut sin0 as *mut _ as *mut c_void,
                            &mut cos0 as *mut _ as *mut c_void,
                            &mut kth as *mut _ as *mut c_void,
                            &mut ke as *mut _ as *mut c_void,
                            &mut al as *mut _ as *mut c_void,
                            &mut a2 as *mut _ as *mut c_void,
                            &mut al3 as *mut _ as *mut c_void,
                        ];
                        add_kernel_node(
                            &self.api,
                            body_g,
                            &[n_nb],
                            self.k.bonded_excl,
                            (wg_mol, 1, 1),
                            (128, 1, 1),
                            0,
                            &mut be_args,
                            "graph:bonded_excl",
                        )?
                    } else {
                        n_nb
                    };

                    let n_if = add_if_rebuild(if_h, &[n_nb, n_ls])?;

                    if end_is_pme {
                        let mut qfs = Q_FIXED_SCALE;
                        let mut sp_pme: [*mut c_void; 4] = [
                            &mut b0 as *mut _ as *mut c_void,
                            &mut b12 as *mut _ as *mut c_void,
                            &mut n_atoms as *mut _ as *mut c_void,
                            &mut qfs as *mut _ as *mut c_void,
                        ];
                        let wg_spread = self.n_atoms.div_ceil(8).min(65_535) as u32;
                        let n_spread = add_kernel_node(
                            &self.api,
                            body_g,
                            &[n_vv],
                            self.k.pme_spread,
                            (wg_spread, 1, 1),
                            (128, 1, 1),
                            0,
                            &mut sp_pme,
                            "graph:pme_spread",
                        )?;

                        let mut inv_qf = INV_Q_FIXED_SCALE;
                        let mut pairs = 0u32;
                        let mut f0_args: [*mut c_void; 4] = [
                            &mut b12 as *mut _ as *mut c_void,
                            &mut b13 as *mut _ as *mut c_void,
                            &mut inv_qf as *mut _ as *mut c_void,
                            &mut pairs as *mut _ as *mut c_void,
                        ];
                        let n_f0 = add_kernel_node(
                            &self.api,
                            body_g,
                            &[n_spread],
                            self.k.pme_fft[0],
                            (kx, gy_modes[0], 1),
                            (128, 1, 1),
                            self.tile_smem(),
                            &mut f0_args,
                            "graph:fft0",
                        )?;

                        let n_fmid = if let Some(f_plane) = self.k.pme_fft_plane {
                            let mut n_ev = gy_modes[2];
                            let mut ce = 0u32;
                            let mut ev_off = self.pme_ev_offset as u32;
                            let mut fp_args: [*mut c_void; 6] = [
                                &mut b13 as *mut _ as *mut c_void,
                                &mut b14 as *mut _ as *mut c_void,
                                &mut b15 as *mut _ as *mut c_void,
                                &mut n_ev as *mut _ as *mut c_void,
                                &mut ce as *mut _ as *mut c_void,
                                &mut ev_off as *mut _ as *mut c_void,
                            ];
                            add_kernel_node(
                                &self.api,
                                body_g,
                                &[n_f0],
                                f_plane,
                                (kh, 1, 1),
                                (512, 1, 1),
                                self.fft_plane_smem as u32,
                                &mut fp_args,
                                "graph:fft_plane",
                            )?
                        } else {
                            let mut a1: [*mut c_void; 2] = [
                                &mut b13 as *mut _ as *mut c_void,
                                &mut b14 as *mut _ as *mut c_void,
                            ];
                            let n1 = add_kernel_node(
                                &self.api,
                                body_g,
                                &[n_f0],
                                self.k.pme_fft[1],
                                (kh, gy_modes[1], 1),
                                (128, 1, 1),
                                self.tile_smem(),
                                &mut a1,
                                "graph:fft1",
                            )?;
                            let mut ce = 0u32;
                            let mut ev_off = self.pme_ev_offset as u32;
                            let mut a2: [*mut c_void; 5] = [
                                &mut b13 as *mut _ as *mut c_void,
                                &mut b14 as *mut _ as *mut c_void,
                                &mut b15 as *mut _ as *mut c_void,
                                &mut ce as *mut _ as *mut c_void,
                                &mut ev_off as *mut _ as *mut c_void,
                            ];
                            let n2 = add_kernel_node(
                                &self.api,
                                body_g,
                                &[n1],
                                self.k.pme_fft[2],
                                (kh, gy_modes[2], 1),
                                (128, 1, 1),
                                self.tile_smem(),
                                &mut a2,
                                "graph:fft2",
                            )?;
                            let mut a3: [*mut c_void; 2] = [
                                &mut b13 as *mut _ as *mut c_void,
                                &mut b14 as *mut _ as *mut c_void,
                            ];
                            add_kernel_node(
                                &self.api,
                                body_g,
                                &[n2],
                                self.k.pme_fft[3],
                                (kh, gy_modes[3], 1),
                                (128, 1, 1),
                                self.tile_smem(),
                                &mut a3,
                                "graph:fft3",
                            )?
                        };
                        let mut f4_args: [*mut c_void; 2] = [
                            &mut b13 as *mut _ as *mut c_void,
                            &mut b14 as *mut _ as *mut c_void,
                        ];
                        let n_f4 = add_kernel_node(
                            &self.api,
                            body_g,
                            &[n_fmid],
                            self.k.pme_fft[4],
                            (ky, gy_modes[4], 1),
                            (128, 1, 1),
                            self.tile_smem(),
                            &mut f4_args,
                            "graph:fft4",
                        )?;

                        let mut g_scale = pme_scale;
                        let mut g_args: [*mut c_void; 5] = [
                            &mut b0 as *mut _ as *mut c_void,
                            &mut b2 as *mut _ as *mut c_void,
                            &mut b13 as *mut _ as *mut c_void,
                            &mut n_atoms as *mut _ as *mut c_void,
                            &mut g_scale as *mut _ as *mut c_void,
                        ];
                        let n_g = add_kernel_node(
                            &self.api,
                            body_g,
                            &[n_f4, n_force_done],
                            self.k.pme_gather,
                            (self.wg_gather(), 1, 1),
                            (128, 1, 1),
                            0,
                            &mut g_args,
                            "graph:pme_gather",
                        )?;
                        prev_deps = vec![n_g, n_if];
                    } else {
                        prev_deps = vec![n_force_done, n_if];
                    }
                }
            }

            let mut exec: CUgraphExec = ptr::null_mut();
            self.api.check(
                (self.api.cuGraphInstantiateWithFlags)(&mut exec, root_g, 0),
                "cuGraphInstantiateWithFlags",
            )?;
            self.steady_graph = Some(SteadyGraph {
                graph: root_g,
                exec,
                macro_steps,
            });
        }
        Ok(())
    }

    // -------------------------------------------------------------------------
    // Public API (full parity with `VulkanMdSystem`)
    // -------------------------------------------------------------------------

    pub fn evaluate_forces_and_metrics(&mut self, add_vir: bool) -> Result<StepMetrics, String> {
        self.state_valid.set(false);
        self.launch_forces(
            Some(true),
            true,
            add_vir,
            Merged {
                run_pme: self.has_coul,
                gather_scale: 1.0,
                ..Merged::default()
            },
        )?;
        self.copy_state_async()?;
        self.sync_stream()?;
        self.state_valid.set(true);
        self.force_has_pme = self.has_coul;
        Ok(self.read_metrics())
    }

    pub fn list_stats(&self) -> Result<(u32, u32), String> {
        let s = self.download_buf::<u32>(16, 0, LIST_STATE_LEN)?;
        if s[31] != 0 || s[32] != 0 {
            return Err(format!(
                "pair list: {} steps with a displacement that is too large, {} lists that are too small (use a larger --skin or a smaller --nstlist)",
                s[31], s[32]
            ));
        }
        Ok((s[29], s[33]))
    }

    pub fn list_center(&self) -> (f64, f64) {
        (self.center_w, self.r_center)
    }

    pub fn list_before_forces(&self) -> bool {
        !self.has_coul
    }

    /// The atoms of item `i` of the pair list: all sites of a water molecule, or one atom. The ions come after the molecules.
    pub fn item_atoms(&self, i: usize) -> std::ops::Range<usize> {
        if self.use_water_mol && i < self.n_mol {
            return self.sites * i..self.sites * (i + 1);
        }
        let first = if self.use_water_mol {
            self.sites * self.n_mol + (i - self.n_mol)
        } else {
            i
        };
        first..first + 1
    }

    /// Reconstructs the item-to-item neighbor list (`--check-list`).
    pub fn neighbor_list(&self) -> Result<Vec<Vec<u32>>, String> {
        let meta = self.download_buf::<[u32; 4]>(6, 0, self.n_items)?;
        let cnt = self.download_buf::<u32>(10, 0, self.n_items)?;
        let mut out = vec![Vec::new(); self.n_items];
        if self.row_major_nlist && self.use_u16_nlist {
            let idx = self.download_buf::<u16>(11, 0, self.n_items * self.max_nbr)?;
            for s in 0..self.n_items {
                let orig_i = meta[s][0];
                let base = s * self.max_nbr;
                for k in 0..(cnt[s] as usize) {
                    let j = idx[base + k] as usize;
                    out[orig_i as usize].push(meta[j][0]);
                }
            }
        } else if self.row_major_nlist {
            let idx = self.download_buf::<u32>(11, 0, self.n_items * self.max_nbr)?;
            for s in 0..self.n_items {
                let orig_i = meta[s][0];
                let base = s * self.max_nbr;
                for k in 0..(cnt[s] as usize) {
                    let j = idx[base + k] as usize;
                    out[orig_i as usize].push(meta[j][0]);
                }
            }
        } else {
            let max_k = cnt.iter().copied().max().unwrap_or(0) as usize;
            let idx = self.download_buf::<u32>(11, 0, max_k * self.n_items_pad)?;
            for s in 0..self.n_items {
                let orig_i = meta[s][0];
                for k in 0..(cnt[s] as usize) {
                    let j = idx[k * self.n_items_pad + s] as usize;
                    out[orig_i as usize].push(meta[j][0]);
                }
            }
        }
        Ok(out)
    }

    pub fn analysis_sums(fr: &Frame) -> usize {
        3 + 2 * (fr.n_slab + fr.n_shell) + 3 * fr.n_ring
    }

    pub fn analysis_pairs(&self, fr: &Frame) -> Result<PairWork, String> {
        let n_sums = Self::analysis_sums(fr);
        if self.is_water || self.typed_lj || self.has_coul || (n_sums * 8) > self.bufs[20].size {
            return Err("this analysis is not possible on the GPU".to_string());
        }
        let c = fr.center.wrap_box(self.box_len);
        self.api.check(
            unsafe { (self.api.cuMemsetD8Async)(self.bufs[20].ptr, 0, n_sums * 8, self.stream) },
            "cuMemsetD8Async(analysis)",
        )?;
        let mut b5 = self.bufs[5].ptr;
        let mut b10 = self.bufs[10].ptr;
        let mut b11 = self.bufs[11].ptr;
        let mut b20 = self.bufs[20].ptr;
        let mut n_atoms = self.n_atoms as u32;
        let mut max_nbr = self.max_nbr as u32;
        let mut n_slab = fr.n_slab as u32;
        let mut n_shell = fr.n_shell as u32;
        let mut n_ring = fr.n_ring as u32;
        let mut rc2 = (self.cutoff * self.cutoff) as f32;
        let mut c6 = self.c6;
        let mut c12 = self.c12;
        let mut s_rs2 = self.spline.map_or(0.0, |s| s.r_s_sq as f32);
        let mut s_rc = self.spline.map_or(0.0, |s| s.r_c as f32);
        let mut s_a = self.spline.map_or(0.0, |s| s.a as f32);
        let mut s_b = self.spline.map_or(0.0, |s| s.b as f32);
        let mut dr = fr.dr as f32;
        let mut sz = fr.shift_z as f32;
        let mut cx = c.x as f32;
        let mut cy = c.y as f32;
        let mut cz = c.z as f32;
        let mut args: [*mut c_void; 21] = [
            &mut b5 as *mut _ as *mut c_void,
            &mut b10 as *mut _ as *mut c_void,
            &mut b11 as *mut _ as *mut c_void,
            &mut b20 as *mut _ as *mut c_void,
            &mut n_atoms as *mut _ as *mut c_void,
            &mut max_nbr as *mut _ as *mut c_void,
            &mut n_slab as *mut _ as *mut c_void,
            &mut n_shell as *mut _ as *mut c_void,
            &mut n_ring as *mut _ as *mut c_void,
            &mut rc2 as *mut _ as *mut c_void,
            &mut c6 as *mut _ as *mut c_void,
            &mut c12 as *mut _ as *mut c_void,
            &mut s_rs2 as *mut _ as *mut c_void,
            &mut s_rc as *mut _ as *mut c_void,
            &mut s_a as *mut _ as *mut c_void,
            &mut s_b as *mut _ as *mut c_void,
            &mut dr as *mut _ as *mut c_void,
            &mut sz as *mut _ as *mut c_void,
            &mut cx as *mut _ as *mut c_void,
            &mut cy as *mut _ as *mut c_void,
            &mut cz as *mut _ as *mut c_void,
        ];
        unsafe {
            launch_kernel(
                &self.api,
                self.k.analysis_pairs,
                (self.n_atoms.div_ceil(32) as u32, 1, 1),
                (32, 4, 1),
                0,
                self.stream,
                &mut args,
                "analysis_pairs",
            )?;
        }
        self.sync_stream()?;
        let raw = self.download_buf::<i64>(20, 0, n_sums)?;
        let at = |k: usize| (raw[k] as f64) / ANALYSIS_SCALE;
        let mut sums = Sums::new(fr);
        for d in 0..3 {
            sums.virial[d] = at(d);
        }
        for (k, bin) in sums.slab.iter_mut().chain(&mut sums.shells).enumerate() {
            bin[3] = at(3 + 2 * k);
            bin[4] = at(4 + 2 * k);
        }
        let start = 3 + 2 * (fr.n_slab + fr.n_shell);
        for (k, bin) in sums.rings.iter_mut().enumerate() {
            for d in 0..3 {
                bin[4 + d] = at(start + 3 * k + d);
            }
        }
        Ok(PairWork {
            sums: Some(sums),
            forces: self.forces(),
        })
    }

    fn download_forces(&self) -> Vec<[f32; 4]> {
        let mut f = self
            .download_buf::<[f32; 4]>(2, 0, self.n_atoms)
            .expect("download force_pe");
        if self.sites == 4 {
            let a = self.vsite_a;
            for m in f[..4 * self.n_mol].chunks_exact_mut(4) {
                for d in 0..3 {
                    let fm = std::mem::take(&mut m[3][d]);
                    m[0][d] += (1.0 - 2.0 * a) * fm;
                    m[1][d] += a * fm;
                    m[2][d] += a * fm;
                }
            }
        }
        f
    }

    fn read_metrics(&self) -> StepMetrics {
        let vel_im = self
            .download_buf::<[f32; 4]>(1, 0, self.n_atoms)
            .expect("download vel_im");
        let force_pe = self.download_forces();
        let old_vir = self
            .download_buf::<[f32; 4]>(3, 0, self.n_atoms)
            .expect("download old_vir");
        let meta = self.sorted_lj.then(|| {
            self.download_buf::<[u32; 4]>(6, 0, self.n_atoms)
                .expect("download sorted_meta")
        });

        let mut ke2 = 0.0_f64;
        let mut pe = self.e_self_bg;
        let mut vir = 3.0 * self.e_bg;
        for i in 0..self.n_atoms {
            let vx = vel_im[i][0] as f64;
            let vy = vel_im[i][1] as f64;
            let vz = vel_im[i][2] as f64;
            let orig = meta.as_ref().map_or(i, |m| m[i][0] as usize);
            ke2 += self.masses[orig] * (vx * vx + vy * vy + vz * vz);
            pe += force_pe[i][3] as f64;
            vir += old_vir[i][3] as f64;
        }
        if self.has_coul {
            let fft_ev = self
                .download_buf::<[f32; 2]>(14, self.pme_ev_offset, self.pme_ev_count)
                .expect("download pme_ev");
            for ev in fft_ev {
                pe += ev[0] as f64;
                vir += ev[1] as f64;
            }
        }
        if let Some(sp) = self.rigid.as_ref() {
            let pos = self
                .download_buf::<[f32; 4]>(0, 0, self.n_atoms)
                .expect("download pos_q");
            let at = |a: &[[f32; 4]], i: usize| {
                [0, 1, 2]
                    .map(|k| Vec3::new(a[i + k][0] as f64, a[i + k][1] as f64, a[i + k][2] as f64))
            };
            for m in 0..self.n_mol {
                let i = self.sites * m;
                let (r, v, f) = (at(&pos, i), at(&vel_im, i), at(&force_pe, i));
                vir += rigid_water_constraint_virial(sp, r, v, f, self.box_len);
            }
        }
        let ke = 0.5 * ke2;
        let temp = (2.0 * ke) / ((self.n_dof as f64) * self.kb_thermo);
        let vol = self.box_len.x * self.box_len.y * self.box_len.z;
        let pressure = if self.has_topology {
            ((2.0 * ke + vir) / (3.0 * vol)) * self.pressure_scale
        } else {
            ((self.n_atoms as f64) * temp + vir / 3.0) / vol
        };
        StepMetrics {
            kinetic_energy: ke,
            potential_energy: pe,
            total_energy: ke + pe,
            temperature: temp,
            pressure,
            virial: vir,
        }
    }

    pub fn metrics(&self) -> StepMetrics {
        self.read_metrics()
    }

    pub fn total_momentum(&self) -> Vec3 {
        let vel_im = self
            .download_buf::<[f32; 4]>(1, 0, self.n_atoms)
            .expect("download vel_im");
        let meta = self.sorted_lj.then(|| {
            self.download_buf::<[u32; 4]>(6, 0, self.n_atoms)
                .expect("download sorted_meta")
        });
        let mut p = Vec3::new(0.0, 0.0, 0.0);
        for i in 0..self.n_atoms {
            let orig = meta.as_ref().map_or(i, |m| m[i][0] as usize);
            let m = self.masses[orig];
            p.x += m * (vel_im[i][0] as f64);
            p.y += m * (vel_im[i][1] as f64);
            p.z += m * (vel_im[i][2] as f64);
        }
        p
    }

    fn unpermute_vec3(&self, data: &[[f32; 4]]) -> Vec<Vec3> {
        if !self.sorted_lj {
            return data
                .iter()
                .map(|a| Vec3::new(a[0] as f64, a[1] as f64, a[2] as f64))
                .collect();
        }
        let meta = self
            .download_buf::<[u32; 4]>(6, 0, self.n_atoms)
            .expect("download sorted_meta");
        let mut out = vec![Vec3::new(0.0, 0.0, 0.0); self.n_atoms];
        for (s, a) in data.iter().enumerate() {
            out[meta[s][0] as usize] = Vec3::new(a[0] as f64, a[1] as f64, a[2] as f64);
        }
        out
    }

    pub fn positions(&self) -> Vec<Vec3> {
        let pq = self
            .download_buf::<[f32; 4]>(0, 0, self.n_atoms)
            .expect("download pos_q");
        self.unpermute_vec3(&pq)
    }

    pub fn velocities(&self) -> Vec<Vec3> {
        let v = self
            .download_buf::<[f32; 4]>(1, 0, self.n_atoms)
            .expect("download vel_im");
        self.unpermute_vec3(&v)
    }

    /// Adds `scale` times the last PME force to the forces.
    fn add_pme_force(&mut self, scale: f32) -> Result<(), String> {
        self.launch_pme_gather(scale)
    }

    /// The forces that change the velocities at this step. At a step with PME, r-RESPA uses `pme_scale` times the PME force, because the
    /// next steps do not use it. These forces are necessary for the kinetic energy of the two adjacent half steps.
    pub fn step_forces(&mut self) -> Result<Vec<Vec3>, String> {
        let at_pme = self.pme_sub_counter.is_multiple_of(self.pme_every);
        if !(self.has_coul && self.pme_every > 1 && at_pme && self.force_has_pme) {
            return Ok(self.forces());
        }
        let more = self.pme_scale() - 1.0;
        // The host copy of the state has the forces from before this change.
        let valid = self.state_valid.replace(false);
        self.add_pme_force(more)?;
        let f = self.forces();
        self.add_pme_force(-more)?;
        self.state_valid.set(valid);
        Ok(f)
    }

    pub fn forces(&self) -> Vec<Vec3> {
        let f = self.download_forces();
        self.unpermute_vec3(&f)
    }

    pub fn set_thermostat(&mut self, bath: Csvr) -> Result<(), String> {
        self.bath = Some(bath);
        self.upload_buf(19, &[[0.0_f32; 2]; 2])
    }

    pub fn bath_energy(&self) -> f64 {
        let q = self
            .download_buf::<[f32; 2]>(19, 0, 1)
            .expect("download csvr");
        q[0][0] as f64 + q[0][1] as f64
    }

    pub fn set_list_move(&mut self, factor: f64) {
        self.move_max *= factor.max(1.0);
        self.invalidate_steady_graph();
    }

    pub fn set_integrator(&mut self, integrator: Integrator) -> Result<(), String> {
        if let Integrator::TwoStage { lambda } = integrator {
            if !lambda.is_finite() || lambda <= 0.0 || lambda >= 0.5 {
                return Err(format!(
                    "two-stage lambda must be in (0, 0.5), got {lambda}"
                ));
            }
            if self.pme_every > 1 && !self.pme_every.is_multiple_of(2) {
                return Err(format!(
                    "two-stage with pme_every > 1 requires an even pme_every, got {}",
                    self.pme_every
                ));
            }
        }
        self.integrator = integrator;
        self.invalidate_steady_graph();
        Ok(())
    }

    pub fn set_pme_every(&mut self, every: usize) -> Result<(), String> {
        if every == 0 {
            return Err("pme_every must be at least 1".to_string());
        }
        if matches!(self.integrator, Integrator::TwoStage { .. })
            && every > 1
            && !every.is_multiple_of(2)
        {
            return Err(format!(
                "two-stage with pme_every > 1 requires an even pme_every, got {every}"
            ));
        }
        self.pme_every = every;
        self.invalidate_steady_graph();
        Ok(())
    }

    fn step_plan(&self) -> (usize, f32, f32, f32) {
        let dt_f32 = self.dt as f32;
        match self.integrator {
            Integrator::VelocityVerlet => (1, 0.5 * dt_f32, 0.0, dt_f32),
            Integrator::TwoStage { lambda } => (
                2,
                (lambda * self.dt) as f32,
                ((1.0 - 2.0 * lambda) * self.dt) as f32,
                0.5 * dt_f32,
            ),
        }
    }

    fn pme_scale(&self) -> f32 {
        if self.pme_every <= 1 {
            return 1.0;
        }
        match self.integrator {
            Integrator::VelocityVerlet => self.pme_every as f32,
            Integrator::TwoStage { lambda } => (self.pme_every as f64 / (4.0 * lambda)) as f32,
        }
    }

    pub fn set_comm_every(&mut self, every: usize) {
        (self.comm_every, self.comm_steps) = (every, 0);
    }

    pub fn run_nve(&mut self, steps: usize) -> Result<StepMetrics, String> {
        self.advance(steps, true)?;
        Ok(self.read_metrics())
    }

    pub fn advance(&mut self, steps: usize, energy: bool) -> Result<(), String> {
        if steps == 0 {
            return Ok(());
        }
        self.state_valid.set(false);
        let (stages, open, mid, drift) = self.step_plan();
        let pme_every = if self.has_coul { self.pme_every } else { 1 };
        let pme_scale = self.pme_scale();
        let can_graph = self.use_graphs && self.have_graph_cond && self.profiler.is_none();
        if can_graph {
            self.ensure_steady_graph()?;
        }

        let mut done = 0usize;
        let mut full_step = true;
        while done < steps {
            if !full_step
                && can_graph
                && self.pme_sub_counter.is_multiple_of(pme_every)
                && let Some(sg) = &self.steady_graph
            {
                let mut run_len = steps - 1 - done;
                if self.comm_every > 0 {
                    let until_comm = self
                        .comm_every
                        .saturating_sub(self.comm_steps)
                        .saturating_sub(1);
                    run_len = run_len.min(until_comm);
                }
                if let Some(ref b) = self.bath {
                    let mut probe = *b;
                    let mut until_bath = 0usize;
                    while until_bath < run_len && !probe.due() {
                        let _ = probe.tick();
                        until_bath += 1;
                    }
                    run_len = run_len.min(until_bath);
                }
                let n_macros = run_len / sg.macro_steps;
                if n_macros > 0 {
                    let steps_done = n_macros * sg.macro_steps;
                    let mut b16 = self.bufs[16].ptr;
                    let mut sc = self.step_counter as u32;
                    let mut rl = n_macros as u32;
                    let mut ctrl_args: [*mut c_void; 3] = [
                        &mut b16 as *mut _ as *mut c_void,
                        &mut sc as *mut _ as *mut c_void,
                        &mut rl as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        launch_kernel(
                            &self.api,
                            self.k.set_graph_ctrl.unwrap(),
                            (1, 1, 1),
                            (1, 1, 1),
                            0,
                            self.stream,
                            &mut ctrl_args,
                            "set_graph_ctrl",
                        )?;
                        self.api.check(
                            (self.api.cuGraphLaunch)(sg.exec, self.stream),
                            "cuGraphLaunch",
                        )?;
                    }
                    done += steps_done;
                    self.step_counter += steps_done * stages;
                    self.pme_sub_counter += steps_done * stages;
                    self.comm_steps += steps_done;
                    if let Some(ref mut b) = self.bath {
                        for _ in 0..steps_done {
                            let _ = b.tick();
                        }
                    }
                    continue;
                }
            }

            let prof_this = self.profiler.is_some();
            if prof_this {
                self.prof_begin()?;
            }
            let s_global = done + 1;
            let is_last_step = s_global == steps;
            let draw = self.bath.as_mut().and_then(|b| b.tick());
            self.comm_steps += 1;
            let comm = self.comm_every > 0 && self.comm_steps == self.comm_every;
            if comm {
                self.comm_steps = 0;
            }
            let will_close = is_last_step || draw.is_some() || comm;

            for st in 0..stages {
                let is_first = full_step;
                let is_last_stage = st + 1 == stages;
                let close_here = is_last_stage && will_close;
                let with_energy = is_last_step && is_last_stage && energy;
                let start_is_pme =
                    self.has_coul && (self.pme_sub_counter.is_multiple_of(pme_every));
                self.pme_sub_counter += 1;
                let end_is_pme = self.has_coul && (self.pme_sub_counter.is_multiple_of(pme_every));
                self.step_counter += 1;
                let check = (self.step_counter.is_multiple_of(self.nstlist)).then_some(false);

                if self.is_rigid {
                    let merged = self.has_coul && self.use_water_mol && !self.prof_split();
                    let (mode, pre_k, post_k) = if st == 0 {
                        (if is_first { 0u32 } else { 2u32 }, open, open)
                    } else {
                        (if merged { 3u32 } else { 0u32 }, 0.0_f32, mid)
                    };
                    let start_gather = if is_first {
                        if !self.has_coul || pme_every == 1 {
                            0.0_f32
                        } else {
                            let want = if start_is_pme { pme_scale } else { 0.0 };
                            let have = if self.force_has_pme { 1.0 } else { 0.0 };
                            want - have
                        }
                    } else if merged && start_is_pme {
                        pme_scale
                    } else {
                        0.0_f32
                    };

                    let split_spread = self.n_atoms >= SPLIT_SPREAD_MIN_ATOMS;
                    let split_gather = split_spread;
                    if merged {
                        if split_gather && is_first && start_gather != 0.0 {
                            self.launch_pme_gather(start_gather)?;
                        }
                        let qfs = if end_is_pme && !split_spread {
                            Q_FIXED_SCALE
                        } else {
                            0.0
                        };
                        self.launch_water_step(
                            mode,
                            with_energy,
                            pre_k,
                            post_k,
                            drift,
                            qfs,
                            if split_gather { 0.0 } else { start_gather },
                        )?;
                        self.prof_mark(if split_gather {
                            "water step: SETTLE, list positions"
                        } else if split_spread {
                            "water step: PME gather, SETTLE, list positions"
                        } else {
                            "water step: PME gather, SETTLE, list positions, PME spread"
                        })?;
                    } else {
                        if is_first && start_gather != 0.0 {
                            self.launch_pme_gather(start_gather)?;
                        }
                        self.launch_settle(mode, with_energy, pre_k, post_k, drift)?;
                        self.prof_mark(if is_first {
                            "kick, drift, SETTLE positions"
                        } else {
                            "SETTLE, kick, drift"
                        })?;
                    }
                    self.launch_forces(
                        check,
                        with_energy,
                        with_energy,
                        Merged {
                            packed: merged,
                            spread_packed: merged && !split_spread,
                            gather_later: merged && !close_here && !split_gather,
                            run_pme: end_is_pme,
                            gather_scale: if end_is_pme { pme_scale } else { 0.0 },
                            skip_rigid_excl: !with_energy && !close_here,
                            ..Merged::default()
                        },
                    )?;
                    if close_here {
                        self.launch_settle(1, with_energy, open, open, drift)?;
                        self.prof_mark("SETTLE velocities")?;
                        if self.has_coul && pme_every > 1 {
                            if end_is_pme {
                                self.launch_pme_gather(1.0 - pme_scale)?;
                                self.force_has_pme = true;
                            } else if with_energy {
                                self.launch_pme_only(true, 1.0)?;
                                self.force_has_pme = true;
                            } else {
                                self.force_has_pme = false;
                            }
                        } else {
                            self.force_has_pme = self.has_coul;
                        }
                    }
                } else {
                    let kdt = if st == 0 {
                        if is_first { open } else { 2.0 * open }
                    } else {
                        mid
                    };
                    if is_first && self.has_coul && pme_every > 1 {
                        let want = if start_is_pme { pme_scale } else { 0.0 };
                        let have = if self.force_has_pme { 1.0 } else { 0.0 };
                        let delta = want - have;
                        if delta != 0.0 {
                            self.launch_pme_gather(delta)?;
                        }
                    }
                    let merged =
                        !self.has_coul && !self.use_water_mol && self.n_atoms <= MERGE_ATOMS_MAX;
                    if !merged {
                        self.launch_vv_step(0, with_energy, kdt, drift)?;
                        self.prof_mark("kick + drift")?;
                    }
                    self.launch_forces(
                        check,
                        with_energy,
                        false,
                        Merged {
                            step: merged.then_some((kdt, drift)),
                            run_pme: end_is_pme,
                            gather_scale: if end_is_pme { pme_scale } else { 0.0 },
                            ..Merged::default()
                        },
                    )?;
                    if close_here {
                        self.launch_vv_step(1, false, open, 0.0)?;
                        self.prof_mark("final half kick")?;
                        if self.has_coul && pme_every > 1 {
                            if end_is_pme {
                                self.launch_pme_gather(1.0 - pme_scale)?;
                                self.force_has_pme = true;
                            } else if with_energy {
                                self.launch_pme_only(true, 1.0)?;
                                self.force_has_pme = true;
                            } else {
                                self.force_has_pme = false;
                            }
                        } else {
                            self.force_has_pme = self.has_coul;
                        }
                    }
                }
                full_step = close_here;
            }
            if let Some(d) = draw {
                self.launch_thermostat(d)?;
            }
            if comm {
                self.launch_com()?;
            }
            if prof_this {
                self.prof_collect(1)?;
            }
            done += 1;
        }

        self.copy_state_async()?;
        self.sync_stream()?;
        self.state_valid.set(true);
        self.list_stats()?;
        Ok(())
    }
}

/// Releases the context if the constructor stops with an error. This also frees the buffers, the kernels and the stream of the context.
struct ContextGuard {
    release: Option<unsafe extern "C" fn(CUdevice) -> CUresult>,
    device: CUdevice,
}

impl Drop for ContextGuard {
    fn drop(&mut self) {
        if let Some(release) = self.release {
            let _ = unsafe { release(self.device) };
        }
    }
}

impl Drop for CudaMdSystem {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.api.cuStreamSynchronize)(self.stream);
            self.invalidate_steady_graph();
            if let Some(p) = self.profiler.take() {
                for ev in p.events {
                    let _ = (self.api.cuEventDestroy)(ev);
                }
            }
            let _ = (self.api.cuModuleUnload)(self.module);
            for b in &self.bufs {
                let _ = (self.api.cuMemFree)(b.ptr);
            }
            let _ = (self.api.cuMemFreeHost)(self.host_state.ptr);
            let _ = (self.api.cuStreamDestroy)(self.stream);
            let _ = (self.api.cuDevicePrimaryCtxRelease)(self.device);
        }
    }
}
