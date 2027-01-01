//! `VulkanMdSystem` is the native Vulkan 1.1+ molecular dynamics engine on the GPU.
//!
//! The engine operates the full Velocity-Verlet NVE loop on the GPU with zero CPU-to-GPU copies for each step:
//!   - A GPU cell-list builder and a sorted Verlet neighbor list in transposed SoA layout.
//!   - Coalesced nonbonded forces for Lennard-Jones, charged Ewald P5/Q5, and oxygen-only water Lennard-Jones.
//!   - Smooth GPU PME with 4-point B-spline fixed-point spread, Stockham 3D FFT, and force gather.
//!   - Harmonic bonds, harmonic angles, PME exclusions, and the constraints of rigid water on the GPU.
//!   - Command buffer batches across multiple steps to remove Vulkan submission latency for each step.
//!   - Two command buffers: the host records the next batch while the GPU operates the batch before it.
//!   - 4 to 32 lanes for each molecule in the neighbor list and the water forces, for sufficient threads in small
//!     systems.

use crate::vulkan_sys::*;
use md::{
    Csvr, CsvrDraw, Frame, Integrator, LjSpline, PairWork, PmeParams, SettleParams, StepMetrics,
    Sums, System, Vec3, rigid_water_constraint_virial,
};
use std::cell::{Cell, RefCell};
use std::f64::consts::PI;
use std::ffi::{CStr, CString, c_void};
use std::path::Path;
use std::ptr;

const Q_FIXED_SCALE: f32 = 4_194_304.0; // Fixed-point value `2^22` (`~2.4e-7 e` precision, safe from overflow).
const INV_Q_FIXED_SCALE: f32 = 1.0 / Q_FIXED_SCALE;
const INV_SQRT_PI: f64 = 0.564_189_583_547_756_3;

/// The parts of the buffers in the host copy of the state: the buffer, the first byte and the number of bytes.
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

fn vk_check(res: VkResult, what: &str) -> Result<(), String> {
    if res == VK_SUCCESS {
        Ok(())
    } else {
        Err(format!("Vulkan error {res} in {what}"))
    }
}

/// The lanes for each item (molecule or atom) of the neighbor list and the water forces, as `log2`.
///
/// The number of lanes is the smallest value `2^l` from 4 up to 32 that gives `2^16` threads or more.
fn lanes_log2(n_items: usize) -> u32 {
    let mut l = 2u32;
    while l < 5 && (n_items << l) < (1 << 16) {
        l += 1;
    }
    l
}

/// The number of buffers and of the values in `list_state` (see `list_state.comp`).
const N_BUFS: usize = 22;
/// The unit of the integer sums of `analysis_pairs.comp`.
const ANALYSIS_SCALE: f64 = 1_048_576.0;
const LIST_PASSES: usize = 6;
const LIST_STATE_LEN: usize = 40;

fn bspline4_moduli_sq(k: usize) -> Vec<f64> {
    let mut b2 = vec![0.0_f64; k];
    for j in 0..k {
        let theta = 2.0 * PI * (j as f64) / (k as f64);
        let denom = (2.0 / 3.0) + (1.0 / 3.0) * theta.cos();
        b2[j] = 1.0 / (denom * denom);
    }
    b2
}

/// Factorizes a smooth grid dimension `k <= 128` into radix values from `{8, 4, 3, 5, 2}` for `pme_fft.comp`.
fn factorize_fft(mut k: usize) -> Result<Vec<u8>, String> {
    if k == 0 || k > 512 {
        return Err(format!("GPU PME FFT requires 1 <= K <= 512, got {k}"));
    }
    let mut factors = Vec::new();
    // Each stage has a barrier in shared memory, thus a smaller number of stages is faster. `16 = 4 * 4` and `4 * 8 = 32`.
    while k % 8 == 0 && k.trailing_zeros() != 4 {
        factors.push(8);
        k /= 8;
    }
    while k % 4 == 0 {
        factors.push(4);
        k /= 4;
    }
    while k % 3 == 0 {
        factors.push(3);
        k /= 3;
    }
    while k % 5 == 0 {
        factors.push(5);
        k /= 5;
    }
    while k % 2 == 0 {
        factors.push(2);
        k /= 2;
    }
    if k != 1 {
        return Err(format!("GPU PME grid K has unsupported prime factor {k}"));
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

struct GpuBuffer {
    buffer: VkBuffer,
    memory: VkDeviceMemory,
    size: VkDeviceSize,
    mapped: *mut c_void,
}

struct ComputePipe {
    module: VkShaderModule,
    layout: VkPipelineLayout,
    pipeline: VkPipeline,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PcCellCount {
    n_items: u32,
    stride: u32,
    center_w: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PcCellPrefix {
    n_cells: u32,
    n_blocks: u32,
    mode: u32,
    block_base: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PcCellScatter {
    n_atoms: u32,
    mode: u32,
    steps_check: f32,
    move_max: f32,
}

/// For neutral atomic systems, `sync_sorted_pos.comp` moves the atoms in sorted sequence if there are not more atoms than this.
const MERGE_ATOMS_MAX: usize = 200_000;

/// Gives `true` if the system has a Vulkan GPU. A CPU that operates as a GPU (`deviceType == 4`) does not count.
pub fn is_vulkan_available() -> bool {
    let inst_ci = VkInstanceCreateInfo {
        sType: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        pApplicationInfo: ptr::null(),
        enabledLayerCount: 0,
        ppEnabledLayerNames: ptr::null(),
        enabledExtensionCount: 0,
        ppEnabledExtensionNames: ptr::null(),
    };
    unsafe {
        let mut instance: VkInstance = ptr::null_mut();
        if vk_check(
            vkCreateInstance(&inst_ci, ptr::null(), &mut instance),
            "vkCreateInstance",
        )
        .is_err()
        {
            return false;
        }
        let mut count = 0u32;
        let mut ok = vkEnumeratePhysicalDevices(instance, &mut count, ptr::null_mut()) == 0;
        let mut devices = vec![ptr::null_mut(); count as usize];
        if count > 0 {
            ok &= vkEnumeratePhysicalDevices(instance, &mut count, devices.as_mut_ptr()) == 0;
        }
        let found = ok
            && devices.iter().take(count as usize).any(|&device| {
                let mut props: VkPhysicalDeviceProperties = std::mem::zeroed();
                vkGetPhysicalDeviceProperties(device, &mut props);
                props.deviceType != 4 && props.apiVersion >= vk_make_api_version(0, 1, 1, 0)
            });
        vkDestroyInstance(instance, ptr::null());
        found
    }
}

/// Finds if the GPU has 16-bit integer access in buffers (Vulkan 1.1).
unsafe fn has_storage16(phys: VkPhysicalDevice) -> bool {
    unsafe {
        let mut stor16 = VkPhysicalDevice16BitStorageFeatures {
            sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES,
            pNext: ptr::null_mut(),
            storageBuffer16BitAccess: 0,
            uniformAndStorageBuffer16BitAccess: 0,
            storagePushConstant16: 0,
            storageInputOutput16: 0,
        };
        let mut feats = VkPhysicalDeviceFeatures2 {
            sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
            pNext: &mut stor16 as *mut _ as *mut c_void,
            features: VkPhysicalDeviceFeatures::empty(),
        };
        vkGetPhysicalDeviceFeatures2(phys, &mut feats);
        stor16.storageBuffer16BitAccess != 0
    }
}

/// Finds if the GPU has 64-bit integers and 64-bit atomic operations on buffers.
unsafe fn has_atomic64(phys: VkPhysicalDevice) -> Result<bool, String> {
    unsafe {
        let mut n = 0u32;
        vk_check(
            vkEnumerateDeviceExtensionProperties(phys, ptr::null(), &mut n, ptr::null_mut()),
            "vkEnumerateDeviceExtensionProperties",
        )?;
        let mut ext: Vec<VkExtensionProperties> = vec![std::mem::zeroed(); n as usize];
        vk_check(
            vkEnumerateDeviceExtensionProperties(phys, ptr::null(), &mut n, ext.as_mut_ptr()),
            "vkEnumerateDeviceExtensionProperties",
        )?;
        let found = ext.iter().take(n as usize).any(|e| {
            std::ffi::CStr::from_ptr(e.extensionName.as_ptr()) == VK_KHR_SHADER_ATOMIC_INT64
        });
        if !found {
            return Ok(false);
        }
        let mut atomic64 = VkPhysicalDeviceShaderAtomicInt64Features {
            sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES,
            pNext: ptr::null_mut(),
            shaderBufferInt64Atomics: 0,
            shaderSharedInt64Atomics: 0,
        };
        let mut feats = VkPhysicalDeviceFeatures2 {
            sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
            pNext: &mut atomic64 as *mut _ as *mut c_void,
            features: VkPhysicalDeviceFeatures::empty(),
        };
        vkGetPhysicalDeviceFeatures2(phys, &mut feats);
        Ok(feats.features.features[FEATURE_SHADER_INT64] != 0
            && atomic64.shaderBufferInt64Atomics != 0)
    }
}

/// At or above this number of atoms, `water_step` does not do 64-bit `pme_add`. The GPU uses the 16-thread 32-bit `pme_spread` pass.
const SPLIT_SPREAD_MIN_ATOMS: usize = 16_000;

/// The parts of a step that are in the same pass as the movement of the atoms. After each pass, the GPU waits for the end of all work.
/// This time is up to 2 us. Thus a step with a smaller number of passes is faster.
#[derive(Clone, Copy, Default)]
struct Merged {
    /// `sync_sorted_pos.comp` moves the atoms with these time steps of the velocities and of the positions.
    step: Option<(f32, f32)>,
    /// `water_step.comp` wrote the positions for the pair list.
    packed: bool,
    /// `water_step.comp` wrote the 64-bit packed charges on the PME grid.
    spread_packed: bool,
    /// `water_step.comp` of the next step calculates the PME forces from the grid.
    gather_later: bool,
    /// If `true`, evaluates reciprocal PME during this stage (always `true` when `pme_every == 1`).
    run_pme: bool,
    /// Multiplier for `pme_gather` when `!gather_later` (`1.0` for standard PME, `pme_scale` for RESPA).
    gather_scale: f32,
    /// If `true`, does not do rigid-water intramolecular exclusions (SETTLE removes internal bond forces).
    skip_rigid_excl: bool,
}

/// Push constants of `sync_sorted_pos.comp`. With `drift_dt = 0`, the atoms do not move.
#[repr(C)]
struct PcSyncPos {
    n_atoms: u32,
    steps_check: f32,
    move_max: f32,
    kick_dt: f32,
    drift_dt: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PcWaterPack {
    n_items: u32,
    mode: u32,
    center_w: f32,
    steps_check: f32,
    move_max: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PcNlistBuild {
    n_items: u32,
    n_pad: u32,
    max_nbr: u32,
    rlist_sq: f32,
    lanes_log2: u32,
    reach_x: i32,
    reach_y: i32,
    reach_z: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PcListState {
    wg_items: u32,
    n_blocks: u32,
    wg_list: u32,
    can_rebuild: u32,
    site_max: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PcWaterNb {
    n_items: u32,
    max_nbr: u32,
    flags: u32,
    rc2: f32,
    r2_center_max: f32,
    c6: f32,
    c12: f32,
    e6: f32,
    e12: f32,
    vshift: f32,
    qq_oo: f32,
    qq_oh: f32,
    qq_hh: f32,
    alpha: f32,
    alpha2_div16: f32,
    alpha3: f32,
    lanes_log2: u32,
    coul_ke: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PcNbForces {
    n_atoms: u32,
    n_pad: u32,
    max_nbr: u32,
    flags: u32,
    rc2: f32,
    c6: f32,
    c12: f32,
    e6: f32,
    e12: f32,
    vshift: f32,
    coul_ke: f32,
    alpha: f32,
    alpha2_div16: f32,
    alpha3: f32,
    spline_rs2: f32,
    spline_rc: f32,
    spline_a: f32,
    spline_b: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PcAnalysisPairs {
    n_atoms: u32,
    n_pad: u32,
    max_nbr: u32,
    n_slab: u32,
    n_shell: u32,
    n_ring: u32,
    rc2: f32,
    c6: f32,
    c12: f32,
    spline_rs2: f32,
    spline_rc: f32,
    spline_a: f32,
    spline_b: f32,
    dr: f32,
    shift_z: f32,
    center_x: f32,
    center_y: f32,
    center_z: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PcBondedExcl {
    n_mol: u32,
    flags: u32,
    r0: f32,
    kb: f32,
    theta0: f32,
    sin0: f32,
    cos0: f32,
    ktheta: f32,
    coul_ke: f32,
    alpha: f32,
    alpha2_div16: f32,
    alpha3: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PcPmeSpread {
    n_atoms: u32,
    q_fixed_scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PcPmeFftPlane {
    n_ev: u32,
    compute_energy: u32,
    ev_offset: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PcPmeFft {
    compute_energy: u32,
    inv_q_fixed: f32,
    pairs: u32,
    ev_offset: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PcPmeGather {
    n_atoms: u32,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PcCsvr {
    n_atoms: u32,
    mode: u32,
    root_c: f32,
    g: f32,
    h: f32,
    half_step: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PcCom {
    n_atoms: u32,
    mode: u32,
    inv_mass: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PcVvStep {
    n_atoms: u32,
    mode: u32,
    save_old: u32,
    kick_dt: f32,
    drift_dt: f32,
}

/// GPU timestamps for the parts of a time step between two barriers (`md_gpu --profile`).
///
/// A timestamp at `BOTTOM_OF_PIPE` goes before each full barrier of the step. The GPU writes the timestamp when all
/// the commands before it are complete. The time between two timestamps is the time of the part between them.
/// This time includes the time until the GPU is empty at the barrier.
struct GpuProfiler {
    // One range of `capacity` queries for each of the two command buffers.
    pool: VkQueryPool,
    capacity: u32,
    active: Cell<bool>,
    slot: Cell<usize>,
    next: [Cell<u32>; 2],
    labels: RefCell<[Vec<&'static str>; 2]>,
    // For each part: the name, the sum of the GPU time in ns, and the number of times.
    totals: RefCell<Vec<(&'static str, f64, u64)>>,
    steps: Cell<u64>,
    // With `true`, a timestamp and a barrier also go between two passes that can operate at the same time.
    split: bool,
}

/// The GPU profile of the steps after the equilibration. For each part, it has the name, the mean time for one
/// step in microseconds, and the number of times.
pub struct GpuProfile {
    pub steps: u64,
    pub parts: Vec<(&'static str, f64, u64)>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PcSettle {
    n_items: u32,
    mode: u32,
    compute_vir: u32,
    pre_kick_dt: f32,
    post_kick_dt: f32,
    drift_dt: f32,
    inv_mo: f32,
    inv_mh: f32,
    d_oh2: f32,
    d_hh2: f32,
}

/// Push constants of `water_step.comp`: those of `settle.comp`, and those of the other parts of this pass.
#[repr(C)]
struct PcWaterStep {
    n_items: u32,
    mode: u32,
    compute_vir: u32,
    pre_kick_dt: f32,
    post_kick_dt: f32,
    drift_dt: f32,
    inv_mo: f32,
    inv_mh: f32,
    d_oh2: f32,
    d_hh2: f32,
    center_w: f32,
    steps_check: f32,
    move_max: f32,
    q_fixed_scale: f32,
    gather_scale: f32,
}

/// The largest `n` of `x^n` in the polynomial of the shaders for the Ewald force.
const EWALD_MAX_DEGREE: usize = 14;

pub struct VulkanMdSystem {
    // Core Vulkan handles.
    instance: VkInstance,
    device: VkDevice,
    queue: VkQueue,
    cmd_pool: VkCommandPool,
    // The command buffer and fence that the host records at this time: one of the two `slots`. `run_nve` records the next batch
    // in one slot while the GPU operates the batch of the other slot.
    cmd_buf: VkCommandBuffer,
    fence: VkFence,
    slots: [(VkCommandBuffer, VkFence); 2],
    desc_layout: VkDescriptorSetLayout,
    desc_pool: VkDescriptorPool,
    desc_set: VkDescriptorSet,
    device_name: String,

    // The SSBO buffers and an optional host staging buffer for `DEVICE_LOCAL` VRAM on discrete GPUs.
    bufs: Vec<GpuBuffer>,
    staging: Option<GpuBuffer>,
    // On a discrete GPU: the host copy of the state at the end of the last `advance`, and `true` if this copy is correct.
    // `download_buf` reads from it. Thus the host does not wait for one more copy of each buffer.
    state: Option<GpuBuffer>,
    state_valid: Cell<bool>,
    is_discrete: bool,

    // The GPU shader pipelines.
    p_cell_count: ComputePipe,
    p_cell_prefix: ComputePipe,
    p_cell_scatter: ComputePipe,
    p_sync_pos: ComputePipe,
    /// `None` for a GPU without 64-bit atomic operations.
    p_water_step: Option<ComputePipe>,
    p_water_pack: ComputePipe,
    p_nlist_build: ComputePipe,
    p_list_state: ComputePipe,
    /// The pair forces without and with the energy.
    p_nb_forces: [ComputePipe; 2],
    p_water_nb: [ComputePipe; 2],
    p_bonded_excl: ComputePipe,
    p_pme_spread: ComputePipe,
    /// One pipeline for each mode of `pme_fft.comp`.
    p_pme_fft: [ComputePipe; 5],
    p_pme_fft_plane: ComputePipe,
    p_pme_gather: ComputePipe,
    p_vv_step: ComputePipe,
    p_settle: ComputePipe,
    p_csvr: ComputePipe,
    p_analysis_pairs: ComputePipe,
    p_com: ComputePipe,

    // Simulation parameters
    n_atoms: usize,
    n_pad: usize,
    n_mol: usize,
    // The number of sites in each molecule: 4 with the virtual site `M`, 3 for other water, and 1 without molecules.
    sites: usize,
    // The weight of the virtual site: `M = O + vsite_a (d1 + d2)`.
    vsite_a: f32,
    n_items: usize,
    n_items_pad: usize,
    use_water_mol: bool,
    row_major_nlist: bool,
    use_u16_nlist: bool,
    sorted_lj: bool,
    n_cells: usize,
    n_blocks: usize,
    block_base: usize,
    max_nbr: usize,
    // Cells along Z. `nlist_build.comp` examines the cells from `-reach` to `+reach` (X, Y) and `-reach_z` to `+reach_z`.
    /// The cells from `-reach` to `+reach` along each axis contain all neighbors.
    reach: [i32; 3],
    // Steps between two list checks. At a check, the GPU makes a new list only if the displacements are too large.
    nstlist: usize,
    // The next pass of the list (see `list_pass`).
    list_next: Cell<usize>,
    batch_steps: usize,
    step_counter: usize,
    // The steps between two passes that remove the velocity of the center of mass, and the steps since the last one.
    comm_every: usize,
    comm_steps: usize,
    // The thermostat. The GPU keeps the energy from the heat bath.
    bath: Option<Csvr>,
    integrator: Integrator,
    pme_every: usize,
    pme_sub_counter: usize,
    force_has_pme: bool,
    // Lanes for each item in `nlist_build` and `water_nb` (`1 << lanes_log2`).
    lanes_log2: u32,
    // Lanes for each item in the passes that make the lists.
    lanes_list: u32,

    box_len: Vec3,
    dt: f64,
    cutoff: f64,
    // The list distance.
    r_list: f64,
    // The largest permitted displacement of an item: half the difference between `r_list` and `r_center`. The GPU makes a new
    // list before an item moves more. Thus the list always has all pairs with a distance less than `r_center`.
    move_max: f64,
    // `cutoff`, and for water plus two times the largest distance `site_max` from an atom to the list center.
    r_center: f64,
    site_max: f64,
    // The list center of a molecule is `O + center_w (d1 + d2)`: the point between the hydrogen atoms for 0.5.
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
    /// With `fft_plane`, `pme_fft_plane.comp` does the FFT passes 1, 2 and 3 in one pass (grids with `K <= 64`).
    fft_plane: bool,
    e_self_bg: f64,
    // The energy that makes the total charge zero. The value is zero if the sum of the charges is zero.
    e_bg: f64,

    // Water bonded / SETTLE parameters
    r0: f32,
    kb_bond: f32,
    theta0: f32,
    ktheta: f32,
    m_o: f64,
    m_h: f64,
    d_oh: f64,
    d_hh: f64,

    // Thermodynamics metadata
    masses: Vec<f64>,
    kb_thermo: f64,
    pressure_scale: f64,
    // The parameters of the rigid molecules, for the constraint virial.
    rigid: Option<SettleParams>,
    n_dof: usize,

    // The timestamp properties of the device and the queue, and the optional GPU profile.
    timestamp_period_ns: f64,
    timestamp_valid_bits: u32,
    profiler: Option<GpuProfiler>,
}

impl VulkanMdSystem {
    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    pub fn is_discrete(&self) -> bool {
        self.is_discrete
    }

    pub fn from_system(
        sys: &System,
        spv_dir: &Path,
        skin: f64,
        nstlist: usize,
        batch_steps: usize,
    ) -> Result<VulkanMdSystem, String> {
        Self::from_system_on_device(sys, spv_dir, skin, nstlist, batch_steps, None, 0)
    }

    pub fn from_system_on_device(
        sys: &System,
        spv_dir: &Path,
        skin: f64,
        nstlist: usize,
        batch_steps: usize,
        gpu_index: Option<usize>,
        analysis_sums: usize,
    ) -> Result<VulkanMdSystem, String> {
        let n_atoms = sys.len();
        if n_atoms == 0 {
            return Err("the GPU engine needs at least one atom".to_string());
        }
        let n_pad = ((n_atoms + 127) / 128) * 128;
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
        let (pme_k, fft, fft_min_r, fft_plane_facs, e_self_bg, e_bg) = if let Some(pme) = pme_opt {
            let k = pme.grid_n;
            let mut fft = [(0, 0, 0); 3];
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

        // The SETTLE molecules and the virtual sites have the same sequence. All sites have the same weight.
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
        // The ions come after the molecules. The list has one item for each molecule and one for each ion.
        let n_ions = if is_water { n_atoms - sites * n_mol } else { 0 };
        if n_ions > 0 && !(use_water_mol && is_rigid && topo.unwrap().main_lj_type == Some(0)) {
            return Err("ions on the GPU need rigid water and PME".to_string());
        }
        let (q_o, q_h) = if use_water_mol {
            // The water kernel uses one oxygen charge and one hydrogen charge for all molecules.
            // A system with other charges gives an error, not incorrect forces.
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
            // With 4 sites, the negative charge is on `M`.
            (q[if sites == 4 { 3 } else { 0 }] as f32, q[1] as f32)
        } else {
            (0.0, 0.0)
        };
        let pme_kh = pme_k[2] / 2 + 1;
        let pme_gy = (pme_k[1] + 7) / 8;
        let pme_ev_offset = pme_kh * pme_k[1] * pme_k[0];
        let pme_ev_count = pme_kh * pme_gy;

        // Calculate dimensions of the cell grid and the Verlet neighbor list (by molecule for 3-site water; if not, by atom).
        let n_items = if use_water_mol {
            n_mol + n_ions
        } else {
            n_atoms
        };
        let n_items_pad = ((n_items + 127) / 128) * 128;
        // The list center is between the oxygen atom and the point between the hydrogen atoms. With the oxygen atom as
        // the center, the list distance is larger. The point between the hydrogen atoms moves faster when the molecule turns.
        let center_w = if use_water_mol { 0.25 } else { 0.0 };
        // The largest distance from an atom to the list center. The bonds of flexible water change their length,
        // thus its value is larger. The GPU makes sure at each step that no atom is at a larger distance.
        let site_max = if !use_water_mol {
            0.0
        } else {
            // The hydrogen atoms are at `height` from the oxygen atom along the axis of the molecule.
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
        // The functions for the Ewald force and energy in the shaders are correct for `alpha r <= 4`.
        if let Some(p) = pme_opt
            && p.alpha * cutoff > 4.0
        {
            return Err(format!(
                "alpha * cutoff is {:.2}, but the GPU engine is correct only for 4.0 or less (use a smaller --pme-alpha or --cutoff)",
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
        // With thin cells, `nlist_build.comp` examines a smaller volume. Water: 2 cells along X and Y have the list distance.
        // Atoms: 1 cell, because the pair forces and new lists are faster when adjacent atoms stay in the same cell.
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
        let n_blocks = ((n_cells + 255) / 256).max(1);
        let block_base = n_cells + 1;
        // The list must have sufficient space for the part of the system with the highest density, for example the liquid of a slab.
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
                let bin =
                    |x: f64, a: usize| ((x / sides[a] * bins[a] as f64) as usize).min(bins[a] - 1);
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
        let max_of = |r: f64| {
            let avg = rho_items * (4.0 / 3.0) * PI * r.powi(3);
            ((avg * 1.45) as usize + 64)
                .div_ceil(32)
                .saturating_mul(32)
                .min(n_items_pad)
                .max(64)
        };
        let max_nbr = max_of(r_list);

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

        // Initialize the Vulkan handle, physical GPU device, device handle, and queue.
        unsafe {
            let app_name = CString::new("rattle-md-gpu").unwrap();
            let app_info = VkApplicationInfo {
                sType: VK_STRUCTURE_TYPE_APPLICATION_INFO,
                pNext: ptr::null(),
                pApplicationName: app_name.as_ptr(),
                applicationVersion: 1,
                pEngineName: app_name.as_ptr(),
                engineVersion: 1,
                apiVersion: vk_make_api_version(0, 1, 1, 0),
            };
            let inst_ci = VkInstanceCreateInfo {
                sType: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
                pNext: ptr::null(),
                flags: 0,
                pApplicationInfo: &app_info,
                enabledLayerCount: 0,
                ppEnabledLayerNames: ptr::null(),
                enabledExtensionCount: 0,
                ppEnabledExtensionNames: ptr::null(),
            };
            let mut instance: VkInstance = ptr::null_mut();
            vk_check(
                vkCreateInstance(&inst_ci, ptr::null(), &mut instance),
                "vkCreateInstance",
            )?;

            let mut dev_count = 0u32;
            vk_check(
                vkEnumeratePhysicalDevices(instance, &mut dev_count, ptr::null_mut()),
                "vkEnumeratePhysicalDevices(count)",
            )?;
            if dev_count == 0 {
                return Err("No Vulkan GPU found".to_string());
            }
            let mut phys_devs = vec![ptr::null_mut(); dev_count as usize];
            vk_check(
                vkEnumeratePhysicalDevices(instance, &mut dev_count, phys_devs.as_mut_ptr()),
                "vkEnumeratePhysicalDevices",
            )?;

            // Select the GPU: use `--gpu-index` if given, or select a discrete GPU (`deviceType == 2`).
            let mut chosen_phys = phys_devs[0];
            let mut chosen_name = String::new();
            let mut is_discrete = false;
            if let Some(idx) = gpu_index {
                if idx >= phys_devs.len() {
                    return Err(format!(
                        "Requested --gpu-index {idx}, but only {} Vulkan GPU(s) found",
                        phys_devs.len()
                    ));
                }
                let pd = phys_devs[idx];
                let mut props: VkPhysicalDeviceProperties = std::mem::zeroed();
                vkGetPhysicalDeviceProperties(pd, &mut props);
                chosen_phys = pd;
                chosen_name = CStr::from_ptr(props.deviceName.as_ptr())
                    .to_string_lossy()
                    .into_owned();
                is_discrete = props.deviceType == 2;
            } else {
                for &pd in &phys_devs {
                    let mut props: VkPhysicalDeviceProperties = std::mem::zeroed();
                    vkGetPhysicalDeviceProperties(pd, &mut props);
                    let name = CStr::from_ptr(props.deviceName.as_ptr())
                        .to_string_lossy()
                        .into_owned();
                    if chosen_name.is_empty() || props.deviceType == 2 {
                        chosen_phys = pd;
                        chosen_name = name;
                        is_discrete = props.deviceType == 2;
                        if props.deviceType == 2 {
                            break;
                        }
                    }
                }
            }

            // Select a Vulkan shader queue (select a shader-only queue if available).
            let mut qf_count = 0u32;
            vkGetPhysicalDeviceQueueFamilyProperties(chosen_phys, &mut qf_count, ptr::null_mut());
            let mut qfs = vec![std::mem::zeroed::<VkQueueFamilyProperties>(); qf_count as usize];
            vkGetPhysicalDeviceQueueFamilyProperties(chosen_phys, &mut qf_count, qfs.as_mut_ptr());
            let mut qf_idx = None;
            for (idx, qf) in qfs.iter().enumerate() {
                if (qf.queueFlags & VK_QUEUE_COMPUTE_BIT) != 0 {
                    qf_idx = Some(idx as u32);
                    // Select a queue where bit `1` (`VK_QUEUE_GRAPHICS_BIT`) is zero.
                    if (qf.queueFlags & 1) == 0 {
                        break;
                    }
                }
            }
            let qf_idx =
                qf_idx.ok_or_else(|| "No Vulkan compute queue family found".to_string())?;
            let timestamp_valid_bits = qfs[qf_idx as usize].timestampValidBits;
            let (timestamp_period_ns, max_shared) = {
                let mut props: VkPhysicalDeviceProperties = std::mem::zeroed();
                vkGetPhysicalDeviceProperties(chosen_phys, &mut props);
                (
                    props.timestamp_period() as f64,
                    props.max_compute_shared_memory_size(),
                )
            };
            let row_major_nlist = use_water_mol || n_items <= 16_384;
            let lanes_water = if use_water_mol {
                lanes_log2(n_items).max(3)
            } else {
                lanes_log2(n_items)
            };
            let lanes_list = if use_water_mol {
                lanes_water.max(4)
            } else if row_major_nlist {
                3u32
            } else if n_items >= 65_536 {
                0u32
            } else {
                lanes_water
            };
            // The shared memory of `pme_fft_plane.comp`: one `KX x (KY + 1)` plane and 512 energy entries, 8 bytes each.
            let plane_smem = pme_k[0] * (pme_k[1] + 1);
            let fft_plane = has_coul
                && pme_k[0] <= 96
                && pme_k[1] <= 96
                && (plane_smem + 512) * 8 <= max_shared as usize;
            let plane_smem_spec = if fft_plane { plane_smem } else { 1056 };
            let plane_max_bf_spec = if fft_plane {
                ((pme_k[0] * pme_k[1]) / fft_min_r.max(1))
                    .div_ceil(512)
                    .max(1)
            } else {
                1
            };
            let plane_reg_slots_spec = if fft_plane {
                fft_plane_facs
                    .iter()
                    .map(|&r| ((pme_k[0] * pme_k[1]).div_ceil(r)).div_ceil(512) * r)
                    .max()
                    .unwrap_or(8)
                    .max(8)
            } else {
                8
            };
            // The shared memory of `pme_fft.comp`: two tiles of 8 lines, and 128 energy entries.
            let fft_tile = (pme_k[0].max(pme_k[1]).max(pme_k[2]) + 1).max(129);
            if has_coul && fft_tile > 129 {
                let need = (16 * fft_tile + 128) * 8;
                if need > max_shared as usize {
                    return Err(format!(
                        "the PME grid {pme_k:?} needs {need} bytes of shared memory, the GPU has {max_shared}"
                    ));
                }
            }

            let prio = 1.0_f32;
            let q_ci = VkDeviceQueueCreateInfo {
                sType: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                pNext: ptr::null(),
                flags: 0,
                queueFamilyIndex: qf_idx,
                queueCount: 1,
                pQueuePriorities: &prio,
            };
            // `water_step.comp` adds the PME charges with 64-bit atomic operations. A GPU without them uses one pass for each part.
            let atomic64 = has_atomic64(chosen_phys)?;
            let storage16 = has_storage16(chosen_phys);
            let use_u16_nlist = use_water_mol
                && n_items <= 65_535
                && storage16
                && spv_dir.join("nlist_build_u16.spv").is_file()
                && spv_dir.join("water_nb_u16.spv").is_file();
            let mut enabled_feats = VkPhysicalDeviceFeatures::empty();
            enabled_feats.features[FEATURE_SHADER_INT64] = atomic64 as VkBool32;
            let mut stor16_feats = VkPhysicalDevice16BitStorageFeatures {
                sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES,
                pNext: ptr::null_mut(),
                storageBuffer16BitAccess: 1,
                uniformAndStorageBuffer16BitAccess: 0,
                storagePushConstant16: 0,
                storageInputOutput16: 0,
            };
            let atomic64_feats = VkPhysicalDeviceShaderAtomicInt64Features {
                sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES,
                pNext: if storage16 {
                    &mut stor16_feats as *mut _ as *mut c_void
                } else {
                    ptr::null_mut()
                },
                shaderBufferInt64Atomics: 1,
                shaderSharedInt64Atomics: 0,
            };
            let dev_pnext = if atomic64 {
                &atomic64_feats as *const _ as *const c_void
            } else if storage16 {
                &stor16_feats as *const _ as *const c_void
            } else {
                ptr::null()
            };
            let extensions = [VK_KHR_SHADER_ATOMIC_INT64.as_ptr()];
            let dev_ci = VkDeviceCreateInfo {
                sType: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
                pNext: dev_pnext,
                flags: 0,
                queueCreateInfoCount: 1,
                pQueueCreateInfos: &q_ci,
                enabledLayerCount: 0,
                ppEnabledLayerNames: ptr::null(),
                enabledExtensionCount: atomic64 as u32,
                ppEnabledExtensionNames: extensions.as_ptr(),
                pEnabledFeatures: &enabled_feats,
            };
            let mut device: VkDevice = ptr::null_mut();
            vk_check(
                vkCreateDevice(chosen_phys, &dev_ci, ptr::null(), &mut device),
                "vkCreateDevice",
            )?;

            let mut queue: VkQueue = ptr::null_mut();
            vkGetDeviceQueue(device, qf_idx, 0, &mut queue);

            let mut mem_props: VkPhysicalDeviceMemoryProperties = std::mem::zeroed();
            vkGetPhysicalDeviceMemoryProperties(chosen_phys, &mut mem_props);

            let find_mem_type =
                |type_bits: u32, required: VkFlags, preferred: VkFlags| -> Result<u32, String> {
                    if preferred != 0 {
                        for i in 0..mem_props.memoryTypeCount {
                            if (type_bits & (1 << i)) != 0
                                && (mem_props.memoryTypes[i as usize].propertyFlags
                                    & (required | preferred))
                                    == (required | preferred)
                            {
                                return Ok(i);
                            }
                        }
                    }
                    for i in 0..mem_props.memoryTypeCount {
                        if (type_bits & (1 << i)) != 0
                            && (mem_props.memoryTypes[i as usize].propertyFlags & required)
                                == required
                        {
                            return Ok(i);
                        }
                    }
                    Err(format!(
                        "No suitable Vulkan memory type (required=0x{required:x})"
                    ))
                };

            let create_buf = |byte_size: usize, device_only: bool| -> Result<GpuBuffer, String> {
                // Align up to a 4-byte multiple for `vkCmdFillBuffer`.
                let sz = (((byte_size.max(64)) + 3) & !3) as VkDeviceSize;
                let bci = VkBufferCreateInfo {
                    sType: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                    pNext: ptr::null(),
                    flags: 0,
                    size: sz,
                    usage: VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                        | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT
                        | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
                        | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                    sharingMode: VK_SHARING_MODE_EXCLUSIVE,
                    queueFamilyIndexCount: 0,
                    pQueueFamilyIndices: ptr::null(),
                };
                let mut buffer: VkBuffer = 0;
                vk_check(
                    vkCreateBuffer(device, &bci, ptr::null(), &mut buffer),
                    "vkCreateBuffer",
                )?;
                let mut reqs: VkMemoryRequirements = std::mem::zeroed();
                vkGetBufferMemoryRequirements(device, buffer, &mut reqs);
                let (mt, do_map) = if device_only {
                    // Use `DEVICE_LOCAL` VRAM on discrete GPUs for full memory throughput and to prevent 256 MB BAR limits.
                    (
                        find_mem_type(reqs.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0)?,
                        false,
                    )
                } else {
                    // Use unified memory or a host staging buffer.
                    let host_req =
                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
                    let pref = if is_discrete {
                        VK_MEMORY_PROPERTY_HOST_CACHED_BIT
                    } else {
                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
                    };
                    (find_mem_type(reqs.memoryTypeBits, host_req, pref)?, true)
                };
                let mai = VkMemoryAllocateInfo {
                    sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                    pNext: ptr::null(),
                    allocationSize: reqs.size,
                    memoryTypeIndex: mt,
                };
                let mut memory: VkDeviceMemory = 0;
                vk_check(
                    vkAllocateMemory(device, &mai, ptr::null(), &mut memory),
                    "vkAllocateMemory",
                )?;
                vk_check(
                    vkBindBufferMemory(device, buffer, memory, 0),
                    "vkBindBufferMemory",
                )?;
                let mut mapped: *mut c_void = ptr::null_mut();
                if do_map {
                    vk_check(
                        vkMapMemory(device, memory, 0, sz, 0, &mut mapped),
                        "vkMapMemory",
                    )?;
                    ptr::write_bytes(mapped as *mut u8, 0, sz as usize);
                }
                Ok(GpuBuffer {
                    buffer,
                    memory,
                    size: sz,
                    mapped,
                })
            };

            // Allocate all SSBO buffers (`DEVICE_LOCAL` VRAM on discrete GPUs, unified memory on shared-memory GPUs).
            let k3 = pme_k[0] * pme_k[1] * pme_k[2];
            let k_half3 = pme_kh * pme_k[1] * pme_k[0];
            let item_stride = if use_water_mol { 4 } else { 1 };
            let buf_sizes = [
                n_pad * 16,                                                // 0: `pos_q`.
                n_pad * 16,                                                // 1: `vel_im`.
                n_pad * 16,                                                // 2: `force_pe`.
                n_pad * 16,                                                // 3: `old_pos_vir`.
                n_pad * 16,                                                // 4: `atom_meta`.
                (n_pad * 16).max(n_items_pad * item_stride * 16),          // 5: `sorted_pos_q`.
                n_pad * 16,                                                // 6: `sorted_meta`.
                (n_cells + 4) * 4,                                         // 7: `cell_counts`.
                (block_base + n_blocks + 4) * 4, // 8: `cell_offsets` and chunk sum tail.
                n_items_pad * 8,                 // 9: `atom_cell_slot`.
                n_items_pad * 4,                 // 10: `nlist_count`.
                n_items_pad * max_nbr * if use_u16_nlist { 2 } else { 4 }, // 11: `nlist_idx`.
                k3 * 4,                          // 12: `pme_q_i32`.
                k3 * 8,                          // 13: `pme_fft_a`.
                (pme_ev_offset + pme_ev_count) * 8, // 14: `pme_fft_b` and energy-virial tail.
                k_half3 * 8,                     // 15: `pme_g_table` (half of Z-axis).
                LIST_STATE_LEN * 4, // 16: `list_state` and the number of groups for the list passes.
                n_items_pad * 16,   // 17: `list_ref`: the list center and the buffer of each item.
                1024,               // 18: `lj_table`: 8 x 8 atom types.
                (n_atoms.div_ceil(128) + 2) * 8, // 19: `csvr`: the heat, the multiplier and the sums of the groups.
                analysis_sums * 8,               // 20: the pair sums of the analysis.
                (n_atoms.div_ceil(128) + 1) * 24, // 21: `com`: the velocity of the center of mass, and the sums of the groups.
            ];
            let use_staging = is_discrete || std::env::var("RATTLE_GPU_FORCE_STAGING").is_ok();
            let mut bufs = Vec::with_capacity(N_BUFS);
            for &sz in &buf_sizes {
                bufs.push(create_buf(sz, use_staging)?);
            }
            let staging = if use_staging {
                let stage_sz = (n_pad * 16)
                    .max(buf_sizes[11])
                    .max(k_half3 * 8)
                    .max(pme_ev_count * 8)
                    .max(analysis_sums * 8)
                    .max(64);
                Some(create_buf(stage_sz, false)?)
            } else {
                None
            };
            let state = if use_staging {
                let sz = state_parts(
                    n_atoms,
                    pme_ev_offset,
                    if has_coul { pme_ev_count } else { 0 },
                    sorted_lj,
                )
                .iter()
                .map(|p| p.2)
                .sum();
                Some(create_buf(sz, false)?)
            } else {
                None
            };

            // Prepare initial host arrays for buffers 0, 1, 4, and 15.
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
                    let at = if let Some(t) = topo {
                        t.atom_type_of[i] as u32
                    } else {
                        0u32
                    };
                    let mol = if is_water && i < sites * n_mol {
                        (i / sites) as u32
                    } else {
                        i as u32
                    };
                    init_meta[i] = [at, mol, (masses[i] as f32).to_bits(), i as u32];
                }
            }

            // Calculate the PME `G(k)` and `virial_factor(k)` table in `(iz, iy, ix)` layout for `pme_fft` Mode 2.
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

            // Make a unified descriptor layout for all SSBO buffers.
            let bindings: Vec<VkDescriptorSetLayoutBinding> = (0..N_BUFS as u32)
                .map(|b| VkDescriptorSetLayoutBinding {
                    binding: b,
                    descriptorType: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    descriptorCount: 1,
                    stageFlags: VK_SHADER_STAGE_COMPUTE_BIT,
                    pImmutableSamplers: ptr::null(),
                })
                .collect();
            let dsl_ci = VkDescriptorSetLayoutCreateInfo {
                sType: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                pNext: ptr::null(),
                flags: 0,
                bindingCount: N_BUFS as u32,
                pBindings: bindings.as_ptr(),
            };
            let mut desc_layout: VkDescriptorSetLayout = 0;
            vk_check(
                vkCreateDescriptorSetLayout(device, &dsl_ci, ptr::null(), &mut desc_layout),
                "vkCreateDescriptorSetLayout",
            )?;

            let pool_size = VkDescriptorPoolSize {
                typ: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptorCount: N_BUFS as u32,
            };
            let dp_ci = VkDescriptorPoolCreateInfo {
                sType: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
                pNext: ptr::null(),
                flags: 0,
                maxSets: 1,
                poolSizeCount: 1,
                pPoolSizes: &pool_size,
            };
            let mut desc_pool: VkDescriptorPool = 0;
            vk_check(
                vkCreateDescriptorPool(device, &dp_ci, ptr::null(), &mut desc_pool),
                "vkCreateDescriptorPool",
            )?;

            let dsa_ci = VkDescriptorSetAllocateInfo {
                sType: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                pNext: ptr::null(),
                descriptorPool: desc_pool,
                descriptorSetCount: 1,
                pSetLayouts: &desc_layout,
            };
            let mut desc_set: VkDescriptorSet = 0;
            vk_check(
                vkAllocateDescriptorSets(device, &dsa_ci, &mut desc_set),
                "vkAllocateDescriptorSets",
            )?;

            let buf_infos: Vec<VkDescriptorBufferInfo> = bufs
                .iter()
                .map(|b| VkDescriptorBufferInfo {
                    buffer: b.buffer,
                    offset: 0,
                    range: b.size,
                })
                .collect();
            let writes: Vec<VkWriteDescriptorSet> = (0..N_BUFS as u32)
                .map(|i| VkWriteDescriptorSet {
                    sType: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    pNext: ptr::null(),
                    dstSet: desc_set,
                    dstBinding: i,
                    dstArrayElement: 0,
                    descriptorCount: 1,
                    descriptorType: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    pImageInfo: ptr::null(),
                    pBufferInfo: &buf_infos[i as usize],
                    pTexelBufferView: ptr::null(),
                })
                .collect();
            vkUpdateDescriptorSets(device, N_BUFS as u32, writes.as_ptr(), 0, ptr::null());

            // Read a SPIR-V shader file and make a GPU shader pipeline.
            let entry_main = CString::new("main").unwrap();
            // The values of `constant_id` 0 to 44 in the shaders. Vulkan ignores a value that a shader does not use.
            let m_on_line = if use_water_mol {
                vsite_a / center_w as f32
            } else {
                0.0
            };
            let n_water = if use_water_mol { n_mol as u32 } else { 0 };
            // The Ewald force: `EWALD_DEG`, `EWALD_SCALE` (from `v` to `x`), and the coefficients.
            let ewald_fit = pme_opt.and_then(|p| md::ewald::fit(p.alpha, cutoff, EWALD_MAX_DEGREE));
            let ewald_deg = ewald_fit.as_ref().map_or(0, |c| c.len() as u32 - 1);
            let ewald_scale = pme_opt.map_or(1.0, |p| 32.0 / (p.alpha * cutoff).powi(2)) as f32;
            let ewald_c = |k: usize| {
                let c = ewald_fit.as_ref().and_then(|c| c.get(k));
                c.copied().unwrap_or(0.0).to_bits()
            };
            let spec_data = [
                sites as u32,
                vsite_a.to_bits(),
                m_on_line.to_bits(),
                n_water,
                n_ions as u32,
                params.spline.is_some() as u32,
                (box_len.x as f32).to_bits(),
                (box_len.y as f32).to_bits(),
                (box_len.z as f32).to_bits(),
                ((1.0 / box_len.x) as f32).to_bits(),
                ((1.0 / box_len.y) as f32).to_bits(),
                ((1.0 / box_len.z) as f32).to_bits(),
                ncx as u32,
                ncy as u32,
                ncz as u32,
                pme_k[0] as u32,
                pme_k[1] as u32,
                pme_k[2] as u32,
                fft_tile as u32,
                // `ENERGY`
                1,
                ewald_deg,
                ewald_scale.to_bits(),
                ewald_c(0),
                ewald_c(1),
                ewald_c(2),
                ewald_c(3),
                ewald_c(4),
                ewald_c(5),
                ewald_c(6),
                ewald_c(7),
                ewald_c(8),
                ewald_c(9),
                ewald_c(10),
                ewald_c(11),
                ewald_c(12),
                ewald_c(13),
                ewald_c(14),
                // The FFT: the mode, then the stages along one axis or along `Y` and `X`.
                0,
                fft[1].0,
                fft[1].1,
                fft[1].2,
                fft[0].0,
                fft[0].1,
                fft[0].2,
                // `TYPED_LJ`
                typed_lj as u32,
                // Spherical Z-axis cell widths, row-layout pair list flag, and fused Ewald `r^2 -> x` scale.
                ((box_len.x / ncx as f64) as f32).to_bits(),
                ((box_len.y / ncy as f64) as f32).to_bits(),
                ((ncz as f64 / box_len.z) as f32).to_bits(),
                row_major_nlist as u32,
                ((2.0 / (cutoff * cutoff)) as f32).to_bits(),
                plane_smem_spec as u32,
                plane_max_bf_spec as u32,
                plane_reg_slots_spec as u32,
                (n_atoms < SPLIT_SPREAD_MIN_ATOMS) as u32,
                lanes_list,
                (n_atoms < SPLIT_SPREAD_MIN_ATOMS) as u32,
                sorted_lj as u32,
            ];
            let mut spec_forces = spec_data;
            spec_forces[19] = 0;
            let spec_map: Vec<VkSpecializationMapEntry> = (0..spec_data.len() as u32)
                .map(|c| VkSpecializationMapEntry {
                    constantID: c,
                    offset: 4 * c,
                    size: 4,
                })
                .collect();
            let load_pipe_with =
                |name: &str, pc_size: u32, data: &[u32]| -> Result<ComputePipe, String> {
                    let spec_info = VkSpecializationInfo {
                        mapEntryCount: data.len() as u32,
                        pMapEntries: spec_map.as_ptr(),
                        dataSize: std::mem::size_of_val(data),
                        pData: data.as_ptr() as *const c_void,
                    };
                    let path = spv_dir.join(format!("{name}.spv"));
                    let bytes = std::fs::read(&path)
                        .map_err(|e| format!("failed to read shader {}: {e}", path.display()))?;
                    if bytes.len() % 4 != 0 {
                        return Err(format!("invalid SPIR-V size for {name}"));
                    }
                    let words: Vec<u32> = bytes
                        .chunks_exact(4)
                        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect();
                    let sm_ci = VkShaderModuleCreateInfo {
                        sType: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                        pNext: ptr::null(),
                        flags: 0,
                        codeSize: bytes.len(),
                        pCode: words.as_ptr(),
                    };
                    let mut module: VkShaderModule = 0;
                    vk_check(
                        vkCreateShaderModule(device, &sm_ci, ptr::null(), &mut module),
                        name,
                    )?;

                    let pc_range = VkPushConstantRange {
                        stageFlags: VK_SHADER_STAGE_COMPUTE_BIT,
                        offset: 0,
                        size: pc_size,
                    };
                    let pl_ci = VkPipelineLayoutCreateInfo {
                        sType: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                        pNext: ptr::null(),
                        flags: 0,
                        setLayoutCount: 1,
                        pSetLayouts: &desc_layout,
                        pushConstantRangeCount: 1,
                        pPushConstantRanges: &pc_range,
                    };
                    let mut layout: VkPipelineLayout = 0;
                    vk_check(
                        vkCreatePipelineLayout(device, &pl_ci, ptr::null(), &mut layout),
                        name,
                    )?;

                    let cp_ci = VkComputePipelineCreateInfo {
                        sType: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                        pNext: ptr::null(),
                        flags: 0,
                        stage: VkPipelineShaderStageCreateInfo {
                            sType: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                            pNext: ptr::null(),
                            flags: 0,
                            stage: VK_SHADER_STAGE_COMPUTE_BIT,
                            module,
                            pName: entry_main.as_ptr(),
                            pSpecializationInfo: &spec_info,
                        },
                        layout,
                        basePipelineHandle: 0,
                        basePipelineIndex: -1,
                    };
                    let mut pipeline: VkPipeline = 0;
                    vk_check(
                        vkCreateComputePipelines(device, 0, 1, &cp_ci, ptr::null(), &mut pipeline),
                        name,
                    )?;
                    Ok(ComputePipe {
                        module,
                        layout,
                        pipeline,
                    })
                };
            let load_pipe = |name: &str, pc_size: u32| load_pipe_with(name, pc_size, &spec_data);
            // The pipelines for the forces only, and for the forces with the energy.
            let load_two = |name: &str, pc_size: u32| -> Result<[ComputePipe; 2], String> {
                Ok([
                    load_pipe_with(name, pc_size, &spec_forces)?,
                    load_pipe_with(name, pc_size, &spec_data)?,
                ])
            };

            let p_cell_count = load_pipe("cell_count", std::mem::size_of::<PcCellCount>() as u32)?;
            let p_cell_prefix =
                load_pipe("cell_prefix", std::mem::size_of::<PcCellPrefix>() as u32)?;
            let p_cell_scatter =
                load_pipe("cell_scatter", std::mem::size_of::<PcCellScatter>() as u32)?;
            let p_sync_pos = load_pipe("sync_sorted_pos", std::mem::size_of::<PcSyncPos>() as u32)?;
            let p_water_step = if atomic64 {
                Some(load_pipe(
                    "water_step",
                    std::mem::size_of::<PcWaterStep>() as u32,
                )?)
            } else {
                None
            };
            let p_water_pack = load_pipe("water_pack", std::mem::size_of::<PcWaterPack>() as u32)?;
            let p_nlist_build = load_pipe(
                if use_u16_nlist {
                    "nlist_build_u16"
                } else {
                    "nlist_build"
                },
                std::mem::size_of::<PcNlistBuild>() as u32,
            )?;
            let p_list_state = load_pipe("list_state", std::mem::size_of::<PcListState>() as u32)?;
            let p_nb_forces = load_two("nb_forces", std::mem::size_of::<PcNbForces>() as u32)?;
            let p_water_nb = load_two(
                if use_u16_nlist {
                    "water_nb_u16"
                } else {
                    "water_nb"
                },
                std::mem::size_of::<PcWaterNb>() as u32,
            )?;
            let p_bonded_excl =
                load_pipe("bonded_excl", std::mem::size_of::<PcBondedExcl>() as u32)?;
            let p_pme_spread = load_pipe("pme_spread", std::mem::size_of::<PcPmeSpread>() as u32)?;
            // One pipeline for each mode, with the stages of its axis.
            let load_fft = |mode: usize| -> Result<ComputePipe, String> {
                let axis = fft[[2, 1, 0, 1, 2][mode]];
                let mut data = spec_data;
                data[37..41].copy_from_slice(&[mode as u32, axis.0, axis.1, axis.2]);
                load_pipe_with("pme_fft", std::mem::size_of::<PcPmeFft>() as u32, &data)
            };
            let p_pme_fft = [
                load_fft(0)?,
                load_fft(1)?,
                load_fft(2)?,
                load_fft(3)?,
                load_fft(4)?,
            ];
            let p_pme_fft_plane =
                load_pipe("pme_fft_plane", std::mem::size_of::<PcPmeFftPlane>() as u32)?;
            let p_pme_gather = load_pipe("pme_gather", std::mem::size_of::<PcPmeGather>() as u32)?;
            let p_vv_step = load_pipe("vv_step", std::mem::size_of::<PcVvStep>() as u32)?;
            let p_settle = load_pipe("settle", std::mem::size_of::<PcSettle>() as u32)?;
            let p_csvr = load_pipe("csvr", std::mem::size_of::<PcCsvr>() as u32)?;
            let p_analysis_pairs = load_pipe(
                "analysis_pairs",
                std::mem::size_of::<PcAnalysisPairs>() as u32,
            )?;
            let p_com = load_pipe("com", std::mem::size_of::<PcCom>() as u32)?;

            let cp_ci = VkCommandPoolCreateInfo {
                sType: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                pNext: ptr::null(),
                flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
                queueFamilyIndex: qf_idx,
            };
            let mut cmd_pool: VkCommandPool = 0;
            vk_check(
                vkCreateCommandPool(device, &cp_ci, ptr::null(), &mut cmd_pool),
                "vkCreateCommandPool",
            )?;

            let cb_ai = VkCommandBufferAllocateInfo {
                sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                pNext: ptr::null(),
                commandPool: cmd_pool,
                level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                commandBufferCount: 2,
            };
            let mut cmd_bufs: [VkCommandBuffer; 2] = [ptr::null_mut(); 2];
            vk_check(
                vkAllocateCommandBuffers(device, &cb_ai, cmd_bufs.as_mut_ptr()),
                "vkAllocateCommandBuffers",
            )?;

            let f_ci = VkFenceCreateInfo {
                sType: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
                pNext: ptr::null(),
                flags: 0,
            };
            let mut fences: [VkFence; 2] = [0; 2];
            for f in fences.iter_mut() {
                vk_check(
                    vkCreateFence(device, &f_ci, ptr::null(), f),
                    "vkCreateFence",
                )?;
            }
            let slots = [(cmd_bufs[0], fences[0]), (cmd_bufs[1], fences[1])];

            let mut gpu = VulkanMdSystem {
                instance,
                device,
                queue,
                cmd_pool,
                cmd_buf: cmd_bufs[0],
                fence: fences[0],
                slots,
                desc_layout,
                desc_pool,
                desc_set,
                device_name: chosen_name,
                bufs,
                staging,
                state,
                state_valid: Cell::new(false),
                is_discrete,
                p_cell_count,
                p_cell_prefix,
                p_cell_scatter,
                p_sync_pos,
                p_water_step,
                p_water_pack,
                p_nlist_build,
                p_list_state,
                p_nb_forces,
                p_water_nb,
                p_bonded_excl,
                p_pme_spread,
                p_pme_fft,
                p_pme_fft_plane,
                p_pme_gather,
                p_vv_step,
                p_settle,
                p_csvr,
                p_analysis_pairs,
                p_com,
                n_atoms,
                n_pad,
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
                n_blocks,
                block_base,
                max_nbr,
                reach,
                nstlist: nstlist.max(1),
                list_next: Cell::new(LIST_PASSES),
                batch_steps: batch_steps.max(1),
                step_counter: 0,
                comm_every: 0,
                comm_steps: 0,
                bath: None,
                integrator: Integrator::VelocityVerlet,
                pme_every: 1,
                pme_sub_counter: 0,
                force_has_pme: has_coul,
                lanes_log2: lanes_water,
                lanes_list,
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
                fft_plane,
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
                timestamp_period_ns,
                timestamp_valid_bits,
                profiler: None,
            };
            // Clear all device buffers and send the initial state and PME `G` table.
            if use_staging {
                gpu.zero_all_device_bufs()?;
            }
            gpu.upload_buf(0, &init_pos_q)?;
            gpu.upload_buf(1, &init_vel_im)?;
            gpu.upload_buf(4, &init_meta)?;
            if let Some(t) = topo.filter(|_| n_ions > 0 || typed_lj) {
                // The LJ values of each pair of atom types, for mixtures and solutions.
                let nt = t.n_types();
                let mut table = [[0.0_f32; 4]; 64];
                for i in 0..nt {
                    for j in 0..nt {
                        let k = i * nt + j;
                        table[8 * i + j] = [
                            t.c6_tab[k] as f32,
                            t.c12_tab[k] as f32,
                            t.vshift_tab[k] as f32,
                            0.0,
                        ];
                    }
                }
                gpu.upload_buf(18, &table)?;
            }
            if pme_opt.is_some() {
                gpu.upload_buf(15, &init_gtab)?;
            }
            // Make the initial cell list, neighbor list, and initial forces.
            let _ = gpu.evaluate_forces_and_metrics(false)?;
            Ok(gpu)
        }
    }

    /// Starts the GPU profile: a timestamp before each full barrier of the next `run_nve` steps. With `split`, a
    /// barrier also goes between two passes that can operate at the same time. Thus each pass has a time. The
    /// barriers make the step slower; the sum of the parts is then larger than the time of a step without `split`.
    pub fn enable_profiling(&mut self, split: bool) -> Result<(), String> {
        if self.profiler.is_some() {
            return Ok(());
        }
        if self.timestamp_valid_bits == 0 || self.timestamp_period_ns <= 0.0 {
            return Err(format!(
                "the compute queue of '{}' has no timestamps (valid bits {}, period {} ns)",
                self.device_name, self.timestamp_valid_bits, self.timestamp_period_ns
            ));
        }
        // At most 16 timestamps for each stage (up to 2 stages for each step), and one at the start of each batch.
        let capacity = (self.batch_steps * 40 + 16) as u32;
        let ci = VkQueryPoolCreateInfo {
            sType: VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            queryType: VK_QUERY_TYPE_TIMESTAMP,
            queryCount: 2 * capacity,
            pipelineStatistics: 0,
        };
        let mut pool: VkQueryPool = 0;
        unsafe {
            vk_check(
                vkCreateQueryPool(self.device, &ci, ptr::null(), &mut pool),
                "vkCreateQueryPool",
            )?;
        }
        self.profiler = Some(GpuProfiler {
            pool,
            capacity,
            active: Cell::new(false),
            slot: Cell::new(0),
            next: [Cell::new(0), Cell::new(0)],
            labels: RefCell::new([Vec::new(), Vec::new()]),
            totals: RefCell::new(Vec::new()),
            steps: Cell::new(0),
            split,
        });
        Ok(())
    }

    /// The time in ns of one timestamp unit, and the number of bits of a timestamp of the queue that are correct.
    pub fn timestamp_properties(&self) -> (f64, u32) {
        (self.timestamp_period_ns, self.timestamp_valid_bits)
    }

    /// The GPU profile of all the steps after `enable_profiling` started it.
    pub fn profile(&self) -> Option<GpuProfile> {
        let p = self.profiler.as_ref()?;
        let steps = p.steps.get();
        let per_step = 1.0e-3 / (steps.max(1) as f64);
        let parts = p
            .totals
            .borrow()
            .iter()
            .map(|&(label, ns, n)| (label, ns * per_step, n))
            .collect();
        Some(GpuProfile { steps, parts })
    }

    /// Sets the queries of command buffer `slot` to zero at the start of a batch and writes the first timestamp.
    unsafe fn profile_begin(&self, slot: usize) {
        if let Some(p) = &self.profiler {
            unsafe {
                vkCmdResetQueryPool(self.cmd_buf, p.pool, slot as u32 * p.capacity, p.capacity);
            }
            p.slot.set(slot);
            p.next[slot].set(0);
            p.labels.borrow_mut()[slot].clear();
            p.active.set(true);
            unsafe {
                self.mark("batch start");
            }
        }
    }

    /// Stops the timestamps at the end of the recording of a batch.
    fn profile_end(&self) {
        if let Some(p) = &self.profiler {
            p.active.set(false);
        }
    }

    /// Writes a timestamp for the end of the part `label` of the step.
    unsafe fn mark(&self, label: &'static str) {
        if let Some(p) = &self.profiler {
            let slot = p.slot.get();
            let i = p.next[slot].get();
            if p.active.get() && i < p.capacity {
                unsafe {
                    vkCmdWriteTimestamp(
                        self.cmd_buf,
                        VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                        p.pool,
                        slot as u32 * p.capacity + i,
                    );
                }
                p.labels.borrow_mut()[slot].push(label);
                p.next[slot].set(i + 1);
            }
        }
    }

    /// Gives `true` if the profile puts a barrier between two passes that can operate at the same time.
    fn profile_split(&self) -> bool {
        self.profiler.as_ref().is_some_and(|p| p.split)
    }

    /// With the option `split`: the end of the part `label`, and a barrier. Without the option: no command.
    unsafe fn split_mark(&self, label: &'static str) {
        if self.profile_split() {
            unsafe {
                self.mark(label);
                self.barrier_compute();
            }
        }
    }

    /// Reads the timestamps of a complete batch of `steps` steps in command buffer `slot` and adds the times to the
    /// sums.
    fn profile_collect(&self, slot: usize, steps: usize) -> Result<(), String> {
        let Some(p) = &self.profiler else {
            return Ok(());
        };
        let n = p.next[slot].get() as usize;
        if n < 2 {
            return Ok(());
        }
        let mut ticks = vec![0u64; n];
        unsafe {
            vk_check(
                vkGetQueryPoolResults(
                    self.device,
                    p.pool,
                    slot as u32 * p.capacity,
                    n as u32,
                    n * 8,
                    ticks.as_mut_ptr() as *mut c_void,
                    8,
                    VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT,
                ),
                "vkGetQueryPoolResults",
            )?;
        }
        let mask = if self.timestamp_valid_bits >= 64 {
            u64::MAX
        } else {
            (1u64 << self.timestamp_valid_bits) - 1
        };
        let labels = &p.labels.borrow()[slot];
        let mut totals = p.totals.borrow_mut();
        for i in 1..n {
            let ns =
                ((ticks[i].wrapping_sub(ticks[i - 1])) & mask) as f64 * self.timestamp_period_ns;
            match totals.iter_mut().find(|t| t.0 == labels[i]) {
                Some(t) => {
                    t.1 += ns;
                    t.2 += 1;
                }
                None => totals.push((labels[i], ns, 1)),
            }
        }
        p.steps.set(p.steps.get() + steps as u64);
        Ok(())
    }

    unsafe fn barrier_compute(&self) {
        unsafe { self.barrier_to(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0) }
    }

    /// `barrier_compute`, and the dispatches after it can also read the number of groups from a buffer.
    unsafe fn barrier_indirect(&self) {
        unsafe {
            self.barrier_to(
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
                VK_ACCESS_INDIRECT_COMMAND_READ_BIT,
            )
        }
    }

    unsafe fn barrier_to(&self, dst_stage: VkFlags, dst_access: VkFlags) {
        let mb = VkMemoryBarrier {
            sType: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            pNext: ptr::null(),
            srcAccessMask: VK_ACCESS_SHADER_WRITE_BIT,
            dstAccessMask: VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | dst_access,
        };
        unsafe {
            vkCmdPipelineBarrier(
                self.cmd_buf,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                dst_stage,
                0,
                1,
                &mb,
                0,
                ptr::null(),
                0,
                ptr::null(),
            );
        }
    }

    unsafe fn barrier_transfer_to_compute(&self) {
        let mb = VkMemoryBarrier {
            sType: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            pNext: ptr::null(),
            srcAccessMask: VK_ACCESS_TRANSFER_WRITE_BIT,
            dstAccessMask: VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        };
        unsafe {
            vkCmdPipelineBarrier(
                self.cmd_buf,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0,
                1,
                &mb,
                0,
                ptr::null(),
                0,
                ptr::null(),
            );
        }
    }

    unsafe fn dispatch<T>(&self, pipe: &ComputePipe, pc: &T, gx: u32) {
        unsafe {
            self.dispatch_2d(pipe, pc, gx, 1);
        }
    }

    unsafe fn dispatch_2d<T>(&self, pipe: &ComputePipe, pc: &T, gx: u32, gy: u32) {
        unsafe {
            self.bind(pipe, pc);
            vkCmdDispatch(self.cmd_buf, gx, gy, 1);
        }
    }

    /// Dispatches `gx` groups, or with `arg` the number of groups in the arguments `arg` of `list_state`.
    unsafe fn dispatch_list<T>(&self, pipe: &ComputePipe, pc: &T, gx: u32, arg: Option<usize>) {
        unsafe {
            self.bind(pipe, pc);
            match arg {
                None => vkCmdDispatch(self.cmd_buf, gx, 1, 1),
                Some(a) => vkCmdDispatchIndirect(
                    self.cmd_buf,
                    self.bufs[16].buffer,
                    (12 * a) as VkDeviceSize,
                ),
            }
        }
    }

    unsafe fn bind<T>(&self, pipe: &ComputePipe, pc: &T) {
        unsafe {
            vkCmdBindPipeline(self.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
            vkCmdBindDescriptorSets(
                self.cmd_buf,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                pipe.layout,
                0,
                1,
                &self.desc_set,
                0,
                ptr::null(),
            );
            vkCmdPushConstants(
                self.cmd_buf,
                pipe.layout,
                VK_SHADER_STAGE_COMPUTE_BIT,
                0,
                std::mem::size_of::<T>() as u32,
                pc as *const T as *const c_void,
            );
        }
    }

    /// The number of steps that a list check includes when it examines the displacements. With PME, the check makes the list of the next
    /// step. Without PME, it makes the list of the same step.
    fn steps_check(&self) -> f32 {
        (self.nstlist - !self.has_coul as usize) as f32
    }

    /// The number of workgroups for the passes with lanes for each item.
    fn wg_list(&self) -> u32 {
        self.n_items.div_ceil(128 >> self.lanes_list) as u32
    }

    /// The number of workgroups for 4-thread `pme_gather` (32 atoms in each 128-thread workgroup).
    fn wg_gather(&self) -> u32 {
        self.n_atoms.div_ceil(32) as u32
    }

    /// Records the next pass that makes a new list. The passes are:
    /// - 0: count the items of each cell.
    /// - 1 to 3: calculate the start of each cell in memory.
    /// - 4: write the sequence of the items and their positions at this step.
    /// - 5: write the neighbors.
    ///
    /// With `always`, the pass operates. If not, `list_state.comp` gave the number of groups, which can be 0.
    /// These passes do not use the data of PME, bonds or SETTLE. Thus `record_forces` puts each pass at the same time as a
    /// pass of PME, and most of these passes do not add a barrier.
    unsafe fn list_pass(&self, always: bool) {
        let wg_items = ((self.n_items + 127) / 128) as u32;
        let stride = if self.use_water_mol {
            self.sites as u32
        } else {
            1u32
        };
        let go = |arg: usize| if always { None } else { Some(arg) };
        let pass = self.list_next.get();
        if pass >= LIST_PASSES {
            return;
        }
        self.list_next.set(if pass == 2 && self.n_blocks <= 1 {
            4
        } else {
            pass + 1
        });

        unsafe {
            match pass {
                0 => self.dispatch_list(
                    &self.p_cell_count,
                    &PcCellCount {
                        n_items: self.n_items as u32,
                        stride,
                        center_w: self.center_w as f32,
                    },
                    wg_items,
                    go(0),
                ),
                1 => self.dispatch_list(
                    &self.p_cell_prefix,
                    &PcCellPrefix {
                        n_cells: self.n_cells as u32,
                        n_blocks: self.n_blocks as u32,
                        mode: 0,
                        block_base: self.block_base as u32,
                    },
                    self.n_blocks as u32,
                    go(1),
                ),
                2 => self.dispatch_list(
                    &self.p_cell_prefix,
                    &PcCellPrefix {
                        n_cells: self.n_cells as u32,
                        n_blocks: self.n_blocks as u32,
                        mode: 1,
                        block_base: self.block_base as u32,
                    },
                    1,
                    go(2),
                ),
                3 => self.dispatch_list(
                    &self.p_cell_prefix,
                    &PcCellPrefix {
                        n_cells: self.n_cells as u32,
                        n_blocks: self.n_blocks as u32,
                        mode: 2,
                        block_base: self.block_base as u32,
                    },
                    self.n_blocks as u32,
                    go(3),
                ),
                4 => {
                    if self.use_water_mol {
                        self.dispatch_list(
                            &self.p_water_pack,
                            &PcWaterPack {
                                n_items: self.n_items as u32,
                                mode: 0,
                                center_w: self.center_w as f32,
                                steps_check: self.steps_check(),
                                move_max: self.move_max as f32,
                            },
                            wg_items,
                            go(4),
                        );
                    } else {
                        self.dispatch_list(
                            &self.p_cell_scatter,
                            &PcCellScatter {
                                n_atoms: self.n_atoms as u32,
                                mode: 0,
                                steps_check: self.steps_check(),
                                move_max: self.move_max as f32,
                            },
                            wg_items,
                            go(4),
                        );
                    }
                }
                _ => {
                    self.dispatch_list(
                        &self.p_nlist_build,
                        &PcNlistBuild {
                            n_items: self.n_items as u32,
                            n_pad: self.n_items_pad as u32,
                            max_nbr: self.max_nbr as u32,
                            rlist_sq: (self.r_list * self.r_list) as f32,
                            lanes_log2: self.lanes_list,
                            reach_x: self.reach[0],
                            reach_y: self.reach[1],
                            reach_z: self.reach[2],
                        },
                        self.wg_list(),
                        go(5),
                    );
                    if self.sorted_lj {
                        self.dispatch_list(
                            &self.p_cell_scatter,
                            &PcCellScatter {
                                n_atoms: self.n_atoms as u32,
                                mode: 1,
                                steps_check: self.steps_check(),
                                move_max: self.move_max as f32,
                            },
                            wg_items,
                            go(4),
                        );
                    }
                }
            }
            self.split_mark(match pass {
                0..=3 => "cell list",
                4 => "cell sort",
                _ => "neighbor list build",
            });
        }
    }

    /// Records `list_state.comp`. `can_rebuild`: 0 = no list check; 1 = a new list for the next step; 2 = a new list for this step.
    unsafe fn examine_moves(&self, can_rebuild: u32) {
        unsafe {
            self.dispatch(
                &self.p_list_state,
                &PcListState {
                    wg_items: self.n_items.div_ceil(128) as u32,
                    n_blocks: self.n_blocks as u32,
                    wg_list: self.wg_list(),
                    can_rebuild,
                    site_max: self.site_max as f32 + 1.0e-6,
                },
                1,
            );
        }
    }

    /// Records the passes of the list before pass `end`, with a barrier after each pass.
    unsafe fn list_passes_until(&self, end: usize, always: bool) {
        while self.list_next.get() < end {
            unsafe {
                self.list_pass(always);
                self.mark("list passes");
                self.barrier_compute();
            }
        }
    }

    /// Records the forces of one step. The values of `list`:
    /// - `Some(true)`: make a new list first.
    /// - `Some(false)`: examine the displacements of this step, and make a new list if it is necessary.
    /// - `None`: no list check.
    ///
    /// `merged` gives the parts that are in the same pass as the movement of the atoms.
    unsafe fn record_forces(
        &self,
        list: Option<bool>,
        compute_energy: bool,
        add_vir: bool,
        merged: Merged,
    ) {
        let wg_atoms = ((self.n_atoms + 127) / 128) as u32;
        let wg_mol = ((self.n_mol + 127) / 128) as u32;
        let do_pme = self.has_coul && merged.run_pme;

        unsafe {
            // Stage A: sync sorted positions while PME charge spread operates at the same time.
            // The two shaders only read `pos_q`; previous PME Mode 0 cleared `pme_q_i32`.
            if list == Some(true) {
                self.list_next.set(0);
                self.list_passes_until(LIST_PASSES, true);
            }
            if !merged.packed {
                if self.use_water_mol {
                    self.dispatch(
                        &self.p_water_pack,
                        &PcWaterPack {
                            n_items: self.n_items as u32,
                            mode: 1,
                            center_w: self.center_w as f32,
                            steps_check: self.steps_check(),
                            move_max: self.move_max as f32,
                        },
                        self.n_items.div_ceil(128) as u32,
                    );
                } else {
                    self.dispatch(
                        &self.p_sync_pos,
                        &PcSyncPos {
                            n_atoms: self.n_atoms as u32,
                            steps_check: self.steps_check(),
                            move_max: self.move_max as f32,
                            kick_dt: merged.step.map_or(0.0, |s| s.0),
                            drift_dt: merged.step.map_or(0.0, |s| s.1),
                        },
                        wg_atoms,
                    );
                }
                if do_pme {
                    self.split_mark(if self.use_water_mol {
                        "water pack"
                    } else {
                        "position sync"
                    });
                    self.dispatch(
                        &self.p_pme_spread,
                        &PcPmeSpread {
                            n_atoms: self.n_atoms as u32,
                            q_fixed_scale: Q_FIXED_SCALE,
                        },
                        self.n_atoms.div_ceil(8).min(65_535) as u32,
                    );
                }
                self.mark(match (self.use_water_mol, do_pme) {
                    _ if do_pme && self.profile_split() => "PME spread",
                    (true, true) => "water pack + PME spread",
                    (true, false) => "water pack",
                    (false, true) => "position sync + PME spread",
                    (false, false) if merged.step.is_some() => "kick + drift + position sync",
                    (false, false) => "position sync",
                });
                self.barrier_compute();
            }
            let overlap_spread = merged.packed && do_pme && !merged.spread_packed;

            // Without PME, there are no passes that can operate at the same time as the passes of the list. Then the check and the
            // new list come before the pair forces. Thus the GPU can use each list for one more step.
            let early = list == Some(false) && !self.has_coul;
            if early {
                self.examine_moves(2);
                self.barrier_indirect();
                self.list_next.set(if self.n_cells > 1 { 0 } else { 4 });
                self.list_passes_until(LIST_PASSES, false);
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

            let (coul_ke, alpha, a2_16, a3) = if let Some(pme) = self.pme {
                let a = pme.alpha as f32;
                (pme.coulomb_const as f32, a, (a * a) * 0.0625, a * a * a)
            } else {
                (0.0, 0.0, 0.0, 0.0)
            };

            let [kx, ky, _] = self.pme_k.map(|k| k as u32);
            let kh = self.pme_kh as u32;
            // For each mode of `pme_fft.comp`: the number of workgroups.
            let gx_modes = [kx, kh, kh, kh, ky];
            // Each workgroup of the passes along `Z` has 16 lines, and that of the other passes has 8.
            let gy_modes = [
                ky.div_ceil(16),
                kx.div_ceil(8),
                ky.div_ceil(8),
                kx.div_ceil(8),
                kx.div_ceil(16),
            ];

            // Stage B: calculate nonbonded forces at the same time as PME FFT Mode 0 (forward Z-axis pass and clear).
            if self.use_water_mol {
                let r_center = self.r_center as f32;
                let wg_water_nb = self.n_items.div_ceil(128 >> self.lanes_log2) as u32;
                self.dispatch(
                    &self.p_water_nb[compute_energy as usize],
                    &PcWaterNb {
                        n_items: self.n_items as u32,
                        max_nbr: self.max_nbr as u32,
                        flags,
                        rc2: (self.cutoff * self.cutoff) as f32,
                        r2_center_max: r_center * r_center,
                        c6: self.c6,
                        c12: self.c12,
                        e6: self.e6,
                        e12: self.e12,
                        vshift: self.vshift,
                        qq_oo: coul_ke * self.q_o * self.q_o,
                        qq_oh: coul_ke * self.q_o * self.q_h,
                        qq_hh: coul_ke * self.q_h * self.q_h,
                        alpha,
                        alpha2_div16: a2_16,
                        alpha3: a3,
                        lanes_log2: self.lanes_log2,
                        coul_ke,
                    },
                    wg_water_nb,
                );
            } else {
                let wg_nb = if self.row_major_nlist {
                    self.n_atoms.div_ceil(16) as u32
                } else {
                    self.n_atoms.div_ceil(32) as u32
                };
                self.dispatch(
                    &self.p_nb_forces[compute_energy as usize],
                    &PcNbForces {
                        n_atoms: self.n_atoms as u32,
                        n_pad: self.n_pad as u32,
                        max_nbr: self.max_nbr as u32,
                        flags,
                        rc2: (self.cutoff * self.cutoff) as f32,
                        c6: self.c6,
                        c12: self.c12,
                        e6: self.e6,
                        e12: self.e12,
                        vshift: self.vshift,
                        coul_ke,
                        alpha,
                        alpha2_div16: a2_16,
                        alpha3: a3,
                        spline_rs2: self.spline.map_or(0.0, |s| s.r_s_sq as f32),
                        spline_rc: self.spline.map_or(0.0, |s| s.r_c as f32),
                        spline_a: self.spline.map_or(0.0, |s| s.a as f32),
                        spline_b: self.spline.map_or(0.0, |s| s.b as f32),
                    },
                    wg_nb,
                );
            }
            // At the same time, one thread examines the displacements of this step.
            if !early {
                self.examine_moves((list == Some(false)) as u32);
            }
            if overlap_spread {
                self.split_mark("pair forces");
                self.dispatch(
                    &self.p_pme_spread,
                    &PcPmeSpread {
                        n_atoms: self.n_atoms as u32,
                        q_fixed_scale: Q_FIXED_SCALE,
                    },
                    self.n_atoms.div_ceil(8).min(65_535) as u32,
                );
            } else if do_pme {
                self.split_mark("pair forces");
                self.dispatch_2d(
                    &self.p_pme_fft[0],
                    &PcPmeFft {
                        compute_energy: 0,
                        inv_q_fixed: INV_Q_FIXED_SCALE,
                        pairs: merged.spread_packed as u32,
                        ev_offset: self.pme_ev_offset as u32,
                    },
                    gx_modes[0],
                    gy_modes[0],
                );
            }
            self.mark(if overlap_spread && self.profile_split() {
                "PME spread"
            } else if overlap_spread {
                "pair forces + PME spread"
            } else if do_pme && self.profile_split() {
                "FFT pass 0"
            } else if do_pme {
                "pair forces + FFT pass 0"
            } else {
                "pair forces"
            });
            self.barrier_indirect();
            if list == Some(false) && !early {
                // With one cell, the sequence of the items is always the same. Thus the passes that count are not necessary.
                self.list_next.set(if self.n_cells > 1 { 0 } else { 4 });
            }
            // Stage C: calculate bonds and PME exclusions at the same time as the next PME FFT pass.
            let run_bonded = self.is_water
                && (self.is_flexible
                    || (self.has_coul
                        && (compute_energy || !self.is_rigid || !merged.skip_rigid_excl)));
            // Without these passes, there is no barrier after this pass of the list. `list_passes_until` then does it.
            if self.has_coul && (do_pme || run_bonded) {
                self.list_pass(false);
            }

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
                self.dispatch(
                    &self.p_bonded_excl,
                    &PcBondedExcl {
                        n_mol: self.n_mol as u32,
                        flags: bflags,
                        r0: self.r0,
                        kb: self.kb_bond,
                        theta0: self.theta0,
                        sin0: (self.theta0 as f64).sin() as f32,
                        cos0: (self.theta0 as f64).cos() as f32,
                        ktheta: self.ktheta,
                        coul_ke,
                        alpha,
                        alpha2_div16: a2_16,
                        alpha3: a3,
                    },
                    wg_mol,
                );
            }
            if do_pme {
                if overlap_spread {
                    if run_bonded {
                        self.split_mark("bonds and exclusions");
                    }
                    self.dispatch_2d(
                        &self.p_pme_fft[0],
                        &PcPmeFft {
                            compute_energy: 0,
                            inv_q_fixed: INV_Q_FIXED_SCALE,
                            pairs: 0,
                            ev_offset: self.pme_ev_offset as u32,
                        },
                        gx_modes[0],
                        gy_modes[0],
                    );
                    self.mark(if run_bonded && !self.profile_split() {
                        "bonds and exclusions + FFT pass 0"
                    } else {
                        "FFT pass 0"
                    });
                    self.barrier_compute();
                    self.list_pass(false);
                } else if run_bonded {
                    self.split_mark("bonds and exclusions");
                }
                if self.fft_plane {
                    self.dispatch(
                        &self.p_pme_fft_plane,
                        &PcPmeFftPlane {
                            n_ev: gy_modes[2],
                            compute_energy: compute_energy as u32,
                            ev_offset: self.pme_ev_offset as u32,
                        },
                        kh,
                    );
                    self.mark(if run_bonded && !overlap_spread && !self.profile_split() {
                        "bonds and exclusions + FFT passes 1, 2, 3"
                    } else {
                        "FFT passes 1, 2, 3"
                    });
                    self.barrier_compute();
                }
                let modes: &[u32] = if self.fft_plane { &[4] } else { &[1, 2, 3, 4] };
                for &mode in modes {
                    if mode > 1 {
                        self.list_pass(false);
                    }
                    self.dispatch_2d(
                        &self.p_pme_fft[mode as usize],
                        &PcPmeFft {
                            compute_energy: if compute_energy && mode == 2 { 1 } else { 0 },
                            inv_q_fixed: INV_Q_FIXED_SCALE,
                            pairs: 0,
                            ev_offset: self.pme_ev_offset as u32,
                        },
                        gx_modes[mode as usize],
                        gy_modes[mode as usize],
                    );
                    self.mark(match mode {
                        1 if run_bonded && !overlap_spread && !self.profile_split() => {
                            "bonds and exclusions + FFT pass 1"
                        }
                        1 => "FFT pass 1",
                        2 => "FFT pass 2",
                        3 => "FFT pass 3",
                        _ => "FFT pass 4",
                    });
                    self.barrier_compute();
                }

                // The next `water_step.comp` can do this part.
                if !merged.gather_later {
                    self.list_pass(false);
                    self.dispatch(
                        &self.p_pme_gather,
                        &PcPmeGather {
                            n_atoms: self.n_atoms as u32,
                            scale: merged.gather_scale,
                        },
                        self.wg_gather(),
                    );
                    self.mark("PME gather");
                    self.barrier_compute();
                }
            } else if run_bonded {
                self.mark("bonds and exclusions");
                self.barrier_compute();
            }
            // The last pass operates at the same time as the first pass of the next step.
            self.list_passes_until(LIST_PASSES - 1, false);
        }
    }

    /// Evaluates only reciprocal PME (spread + FFT + gather) when an output step is in a RESPA macro-step.
    unsafe fn record_pme_only(&self, compute_energy: bool, gather_scale: f32) {
        let [kx, ky, _] = self.pme_k.map(|k| k as u32);
        let kh = self.pme_kh as u32;
        let gx_modes = [kx, kh, kh, kh, ky];
        let gy_modes = [
            ky.div_ceil(16),
            kx.div_ceil(8),
            ky.div_ceil(8),
            kx.div_ceil(8),
            kx.div_ceil(16),
        ];
        unsafe {
            self.dispatch(
                &self.p_pme_spread,
                &PcPmeSpread {
                    n_atoms: self.n_atoms as u32,
                    q_fixed_scale: Q_FIXED_SCALE,
                },
                self.n_atoms.div_ceil(8).min(65_535) as u32,
            );
            self.barrier_compute();
            self.dispatch_2d(
                &self.p_pme_fft[0],
                &PcPmeFft {
                    compute_energy: 0,
                    inv_q_fixed: INV_Q_FIXED_SCALE,
                    pairs: 0,
                    ev_offset: self.pme_ev_offset as u32,
                },
                gx_modes[0],
                gy_modes[0],
            );
            self.barrier_compute();
            if self.fft_plane {
                self.dispatch(
                    &self.p_pme_fft_plane,
                    &PcPmeFftPlane {
                        n_ev: gy_modes[2],
                        compute_energy: compute_energy as u32,
                        ev_offset: self.pme_ev_offset as u32,
                    },
                    kh,
                );
                self.barrier_compute();
            }
            let modes: &[u32] = if self.fft_plane { &[4] } else { &[1, 2, 3, 4] };
            for &mode in modes {
                self.dispatch_2d(
                    &self.p_pme_fft[mode as usize],
                    &PcPmeFft {
                        compute_energy: if compute_energy && mode == 2 { 1 } else { 0 },
                        inv_q_fixed: INV_Q_FIXED_SCALE,
                        pairs: 0,
                        ev_offset: self.pme_ev_offset as u32,
                    },
                    gx_modes[mode as usize],
                    gy_modes[mode as usize],
                );
                self.barrier_compute();
            }
            if gather_scale != 0.0 {
                self.dispatch(
                    &self.p_pme_gather,
                    &PcPmeGather {
                        n_atoms: self.n_atoms as u32,
                        scale: gather_scale,
                    },
                    self.wg_gather(),
                );
                self.barrier_compute();
            }
        }
    }

    /// Push constants of `settle.comp`. SETTLE must use the same time step as the drift of the `f32` positions.
    fn settle_pc(
        &self,
        mode: u32,
        compute_vir: bool,
        pre_kick_dt: f32,
        post_kick_dt: f32,
        drift_dt: f32,
    ) -> PcSettle {
        PcSettle {
            n_items: self.n_items as u32,
            mode,
            compute_vir: compute_vir as u32,
            pre_kick_dt,
            post_kick_dt,
            drift_dt,
            inv_mo: (1.0 / self.m_o) as f32,
            inv_mh: (1.0 / self.m_h) as f32,
            d_oh2: (self.d_oh * self.d_oh) as f32,
            d_hh2: (self.d_hh * self.d_hh) as f32,
        }
    }

    unsafe fn begin_cmd(&self) -> Result<(), String> {
        unsafe {
            vk_check(
                vkResetCommandBuffer(self.cmd_buf, 0),
                "vkResetCommandBuffer",
            )?;
            let bi = VkCommandBufferBeginInfo {
                sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                pNext: ptr::null(),
                flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                pInheritanceInfo: ptr::null(),
            };
            vk_check(
                vkBeginCommandBuffer(self.cmd_buf, &bi),
                "vkBeginCommandBuffer",
            )
        }
    }

    unsafe fn submit_and_wait(&self) -> Result<(), String> {
        unsafe {
            self.submit()?;
            self.wait(self.fence)
        }
    }

    /// Completes the command buffer and submits it to the queue with its fence.
    unsafe fn submit(&self) -> Result<(), String> {
        unsafe {
            vk_check(vkEndCommandBuffer(self.cmd_buf), "vkEndCommandBuffer")?;
            vk_check(vkResetFences(self.device, 1, &self.fence), "vkResetFences")?;
            let si = VkSubmitInfo {
                sType: VK_STRUCTURE_TYPE_SUBMIT_INFO,
                pNext: ptr::null(),
                waitSemaphoreCount: 0,
                pWaitSemaphores: ptr::null(),
                pWaitDstStageMask: ptr::null(),
                commandBufferCount: 1,
                pCommandBuffers: &self.cmd_buf,
                signalSemaphoreCount: 0,
                pSignalSemaphores: ptr::null(),
            };
            vk_check(
                vkQueueSubmit(self.queue, 1, &si, self.fence),
                "vkQueueSubmit",
            )
        }
    }

    /// Waits until the GPU completes the submission of `fence`.
    fn wait(&self, fence: VkFence) -> Result<(), String> {
        unsafe {
            vk_check(
                vkWaitForFences(self.device, 1, &fence, VK_TRUE, u64::MAX),
                "vkWaitForFences",
            )
        }
    }

    fn zero_all_device_bufs(&self) -> Result<(), String> {
        unsafe {
            self.begin_cmd()?;
            for b in &self.bufs {
                vkCmdFillBuffer(self.cmd_buf, b.buffer, 0, b.size, 0);
            }
            self.barrier_transfer_to_compute();
            self.submit_and_wait()
        }
    }

    /// The parts of the state that `advance` copies to the host.
    fn state_parts(&self) -> [(usize, usize, usize); 8] {
        let count = if self.has_coul { self.pme_ev_count } else { 0 };
        state_parts(self.n_atoms, self.pme_ev_offset, count, self.sorted_lj)
    }

    /// Records the copy of the state to the host.
    unsafe fn copy_state(&self) {
        let Some(state) = &self.state else { return };
        unsafe {
            self.memory_barrier(
                (
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_ACCESS_SHADER_WRITE_BIT,
                ),
                (VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT),
            );
            let mut to = 0;
            for (buf, from, len) in self.state_parts() {
                if len > 0 {
                    let region = VkBufferCopy {
                        srcOffset: from as VkDeviceSize,
                        dstOffset: to as VkDeviceSize,
                        size: len as VkDeviceSize,
                    };
                    let src = self.bufs[buf].buffer;
                    vkCmdCopyBuffer(self.cmd_buf, src, state.buffer, 1, &region);
                }
                to += len;
            }
            self.barrier_to_host();
        }
    }

    /// The host reads the results of the copies before this barrier.
    unsafe fn barrier_to_host(&self) {
        unsafe {
            self.memory_barrier(
                (VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT),
                (VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT),
            );
        }
    }

    unsafe fn memory_barrier(&self, src: (VkFlags, VkFlags), dst: (VkFlags, VkFlags)) {
        let mb = VkMemoryBarrier {
            sType: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            pNext: ptr::null(),
            srcAccessMask: src.1,
            dstAccessMask: dst.1,
        };
        unsafe {
            vkCmdPipelineBarrier(
                self.cmd_buf,
                src.0,
                dst.0,
                0,
                1,
                &mb,
                0,
                ptr::null(),
                0,
                ptr::null(),
            );
        }
    }

    /// The host copy of these bytes of a buffer, if this copy is correct.
    fn state_bytes(&self, buf: usize, from: usize, len: usize) -> Option<*const u8> {
        let state = self.state.as_ref().filter(|_| self.state_valid.get())?;
        let mut start = 0;
        for (b, first, n) in self.state_parts() {
            if b == buf && from >= first && from + len <= first + n {
                return Some(unsafe { (state.mapped as *const u8).add(start + from - first) });
            }
            start += n;
        }
        None
    }

    fn upload_buf<T: Copy>(&self, buf_idx: usize, data: &[T]) -> Result<(), String> {
        self.state_valid.set(false);
        let byte_len = std::mem::size_of_val(data);
        if byte_len == 0 {
            return Ok(());
        }
        unsafe {
            let dst = &self.bufs[buf_idx];
            if !dst.mapped.is_null() {
                ptr::copy_nonoverlapping(
                    data.as_ptr() as *const u8,
                    dst.mapped as *mut u8,
                    byte_len,
                );
                return Ok(());
            }
            let stg = self
                .staging
                .as_ref()
                .ok_or("missing staging buffer for discrete GPU")?;
            ptr::copy_nonoverlapping(data.as_ptr() as *const u8, stg.mapped as *mut u8, byte_len);
            self.begin_cmd()?;
            let region = VkBufferCopy {
                srcOffset: 0,
                dstOffset: 0,
                size: byte_len as VkDeviceSize,
            };
            vkCmdCopyBuffer(self.cmd_buf, stg.buffer, dst.buffer, 1, &region);
            self.barrier_transfer_to_compute();
            self.submit_and_wait()
        }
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
        unsafe {
            let src = &self.bufs[buf_idx];
            if !src.mapped.is_null() {
                let p = (src.mapped as *const u8).add(byte_off);
                ptr::copy_nonoverlapping(p, out.as_mut_ptr() as *mut u8, byte_len);
                return Ok(out);
            }
            let stg = self
                .staging
                .as_ref()
                .ok_or("missing staging buffer for discrete GPU")?;
            self.begin_cmd()?;
            let region = VkBufferCopy {
                srcOffset: byte_off as VkDeviceSize,
                dstOffset: 0,
                size: byte_len as VkDeviceSize,
            };
            self.memory_barrier(
                (
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_ACCESS_SHADER_WRITE_BIT,
                ),
                (VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT),
            );
            vkCmdCopyBuffer(self.cmd_buf, src.buffer, stg.buffer, 1, &region);
            self.barrier_to_host();
            self.submit_and_wait()?;
            ptr::copy_nonoverlapping(
                stg.mapped as *const u8,
                out.as_mut_ptr() as *mut u8,
                byte_len,
            );
            Ok(out)
        }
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
        // `e_bg` changes as `1 / V`. Thus its virial is three times this energy.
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
            let off = self.pme_ev_offset;
            let cnt = self.pme_ev_count;
            let fft_ev = self
                .download_buf::<[f32; 2]>(14, off, cnt)
                .expect("download pme_ev");
            for wg in 0..cnt {
                pe += fft_ev[wg][0] as f64;
                vir += fft_ev[wg][1] as f64;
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

    pub fn evaluate_forces_and_metrics(&mut self, add_vir: bool) -> Result<StepMetrics, String> {
        self.state_valid.set(false);
        unsafe {
            self.begin_cmd()?;
            self.record_forces(
                Some(true),
                true,
                add_vir,
                Merged {
                    run_pme: self.has_coul,
                    gather_scale: 1.0,
                    ..Merged::default()
                },
            );
            self.submit_and_wait()?;
        }
        self.force_has_pme = self.has_coul;
        Ok(self.read_metrics())
    }

    /// The number of lists and steps from the start. If an item moved too far for its list, or a list was
    /// too small, some pairs can be missing. Then the function gives an error, thus `run_nve` stops.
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

    /// The position of the list center in a molecule (`center_w`) and the largest center distance for a site pair in the cut-off.
    pub fn list_center(&self) -> (f64, f64) {
        (self.center_w, self.r_center)
    }

    /// `true` if a new list comes before the pair forces of the same step (see `record_forces`).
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

    /// The pair list in the numbers of the atoms or the molecules: the neighbors of each item.
    pub fn neighbor_list(&self) -> Result<Vec<Vec<u32>>, String> {
        let n = self.n_items;
        let meta = self.download_buf::<[u32; 4]>(6, 0, n)?;
        let cnt = self.download_buf::<u32>(10, 0, n)?;
        let mut out = vec![Vec::new(); n];
        if self.row_major_nlist && self.use_u16_nlist {
            let idx = self.download_buf::<u16>(11, 0, n * self.max_nbr)?;
            for s in 0..n {
                let base = s * self.max_nbr;
                out[meta[s][0] as usize] = (0..cnt[s] as usize)
                    .map(|k| meta[idx[base + k] as usize][0])
                    .collect();
            }
        } else if self.row_major_nlist {
            let idx = self.download_buf::<u32>(11, 0, n * self.max_nbr)?;
            for s in 0..n {
                let base = s * self.max_nbr;
                out[meta[s][0] as usize] = (0..cnt[s] as usize)
                    .map(|k| meta[idx[base + k] as usize][0])
                    .collect();
            }
        } else if self.lanes_list == 0 {
            let idx = self.download_buf::<u32>(11, 0, self.n_items_pad * self.max_nbr)?;
            for s in 0..n {
                let blk = (s >> 5) * self.max_nbr * 32 + (s & 31);
                out[meta[s][0] as usize] = (0..cnt[s] as usize)
                    .map(|k| meta[idx[blk + k * 32] as usize][0])
                    .collect();
            }
        } else {
            let max_k = cnt.iter().copied().max().unwrap_or(0) as usize;
            let idx = self.download_buf::<u32>(11, 0, max_k * self.n_items_pad)?;
            for s in 0..n {
                out[meta[s][0] as usize] = (0..cnt[s] as usize)
                    .map(|k| meta[idx[k * self.n_items_pad + s] as usize][0])
                    .collect();
            }
        }
        Ok(out)
    }

    /// The number of pair sums of `analysis_pairs` for the geometry `fr`.
    pub fn analysis_sums(fr: &Frame) -> usize {
        3 + 2 * (fr.n_slab + fr.n_shell) + 3 * fr.n_ring
    }

    /// The pair sums of one sample for the geometry `fr`, for Lennard-Jones atoms without charges. Use this function only between
    /// two `advance` operations. The pair list then has all pairs, and the forces are for the same positions.
    pub fn analysis_pairs(&self, fr: &Frame) -> Result<PairWork, String> {
        let n_sums = Self::analysis_sums(fr);
        if self.is_water
            || self.typed_lj
            || self.has_coul
            || (n_sums * 8) as u64 > self.bufs[20].size
        {
            return Err("this analysis is not possible on the GPU".to_string());
        }
        let c = fr.center.wrap_box(self.box_len);
        let pc = PcAnalysisPairs {
            n_atoms: self.n_atoms as u32,
            n_pad: self.n_pad as u32,
            max_nbr: self.max_nbr as u32,
            n_slab: fr.n_slab as u32,
            n_shell: fr.n_shell as u32,
            n_ring: fr.n_ring as u32,
            rc2: (self.cutoff * self.cutoff) as f32,
            c6: self.c6,
            c12: self.c12,
            spline_rs2: self.spline.map_or(0.0, |s| s.r_s_sq as f32),
            spline_rc: self.spline.map_or(0.0, |s| s.r_c as f32),
            spline_a: self.spline.map_or(0.0, |s| s.a as f32),
            spline_b: self.spline.map_or(0.0, |s| s.b as f32),
            dr: fr.dr as f32,
            shift_z: fr.shift_z as f32,
            center_x: c.x as f32,
            center_y: c.y as f32,
            center_z: c.z as f32,
        };
        unsafe {
            self.begin_cmd()?;
            vkCmdFillBuffer(self.cmd_buf, self.bufs[20].buffer, 0, self.bufs[20].size, 0);
            self.barrier_transfer_to_compute();
            self.dispatch(
                &self.p_analysis_pairs,
                &pc,
                self.n_atoms.div_ceil(32) as u32,
            );
            // The copy of the result is in the same submission.
            if let Some(stg) = &self.staging {
                self.memory_barrier(
                    (
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        VK_ACCESS_SHADER_WRITE_BIT,
                    ),
                    (VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT),
                );
                let region = VkBufferCopy {
                    srcOffset: 0,
                    dstOffset: 0,
                    size: (8 * n_sums) as VkDeviceSize,
                };
                vkCmdCopyBuffer(self.cmd_buf, self.bufs[20].buffer, stg.buffer, 1, &region);
                self.barrier_to_host();
            }
            self.submit_and_wait()?;
        }
        let mut raw = vec![[0u32; 2]; n_sums];
        let from = self.staging.as_ref().unwrap_or(&self.bufs[20]).mapped;
        unsafe { ptr::copy_nonoverlapping(from as *const [u32; 2], raw.as_mut_ptr(), n_sums) };
        let at =
            |k: usize| ((raw[k][1] as u64) << 32 | raw[k][0] as u64) as i64 as f64 / ANALYSIS_SCALE;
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
        let mut px = 0.0_f64;
        let mut py = 0.0_f64;
        let mut pz = 0.0_f64;
        for i in 0..self.n_atoms {
            let orig = meta.as_ref().map_or(i, |m| m[i][0] as usize);
            let m = self.masses[orig];
            px += m * (vel_im[i][0] as f64);
            py += m * (vel_im[i][1] as f64);
            pz += m * (vel_im[i][2] as f64);
        }
        Vec3::new(px, py, pz)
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

    /// The forces and energies of the atoms. For 4-site water, the force on each virtual site goes to its three atoms.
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

    /// Adds `scale` times the last PME force to the forces.
    fn add_pme_force(&mut self, scale: f32) -> Result<(), String> {
        unsafe {
            self.begin_cmd()?;
            self.dispatch(
                &self.p_pme_gather,
                &PcPmeGather {
                    n_atoms: self.n_atoms as u32,
                    scale,
                },
                self.wg_gather(),
            );
            self.submit_and_wait()
        }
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

    /// Starts the thermostat `bath`. `run_nve` then scales the velocities.
    pub fn set_thermostat(&mut self, bath: Csvr) -> Result<(), String> {
        self.bath = Some(bath);
        self.upload_buf(19, &[[0.0_f32; 2]; 2])
    }

    /// The energy that the heat bath gave to the system (see `Csvr::q_bath`).
    pub fn bath_energy(&self) -> f64 {
        let q = self
            .download_buf::<[f32; 2]>(19, 0, 1)
            .expect("download csvr");
        q[0][0] as f64 + q[0][1] as f64
    }

    /// The three passes of the thermostat. The velocities must be at a full step.
    unsafe fn thermostat_passes(&self, d: CsvrDraw, wg_atoms: u32) {
        for (mode, groups) in [(0, wg_atoms), (1, 1), (2, wg_atoms)] {
            let pc = PcCsvr {
                n_atoms: self.n_atoms as u32,
                mode,
                root_c: d.root_c as f32,
                g: d.g as f32,
                h: d.h as f32,
                half_step: self.bath.map_or(0.0, |b| (b.kick() > 0.0) as u32 as f32),
            };
            unsafe {
                self.dispatch(&self.p_csvr, &pc, groups);
                self.mark("thermostat");
                self.barrier_compute();
            }
        }
    }

    /// Sets how far the atoms can move before the list becomes new, relative to the correct limit, as `set_list_move` of the CPU engines.
    /// Use this function one time only, before the first step.
    pub fn set_list_move(&mut self, factor: f64) {
        self.move_max *= factor.max(1.0);
    }

    /// Sets the symplectic time integrator (`VelocityVerlet` or `TwoStage { lambda }`).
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
        Ok(())
    }

    /// Sets the symplectic r-RESPA PME reciprocal interval (`1` = each force stage; `2` = each 2 stages).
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

    /// The GPU removes the velocity of the center of mass each `every` steps. With zero, it does not remove it.
    pub fn set_comm_every(&mut self, every: usize) {
        (self.comm_every, self.comm_steps) = (every, 0);
    }

    /// The three passes that remove the velocity of the center of mass. The velocities must be at a full step.
    unsafe fn com_passes(&self, wg_atoms: u32) {
        let mass: f64 = self.masses.iter().sum();
        for (mode, groups) in [(0, wg_atoms), (1, 1), (2, wg_atoms)] {
            let pc = PcCom {
                n_atoms: self.n_atoms as u32,
                mode,
                inv_mass: if mass > 0.0 { (1.0 / mass) as f32 } else { 0.0 },
            };
            unsafe {
                self.dispatch(&self.p_com, &pc, groups);
                self.mark("center of mass");
                self.barrier_compute();
            }
        }
    }

    /// `advance` with the energy of the last step.
    pub fn run_nve(&mut self, steps: usize) -> Result<StepMetrics, String> {
        self.advance(steps, true)?;
        Ok(self.read_metrics())
    }

    /// Operates the symplectic NVE loop (Velocity-Verlet or Two-Stage, with optional r-RESPA PME) for `steps` steps.
    /// Each Vulkan submission holds `batch_steps` steps.
    pub fn advance(&mut self, steps: usize, energy: bool) -> Result<(), String> {
        if steps == 0 {
            return Ok(());
        }
        self.state_valid.set(false);
        let wg_atoms = ((self.n_atoms + 127) / 128) as u32;
        let wg_items = self.n_items.div_ceil(128) as u32;
        let (stages, open, mid, drift) = self.step_plan();
        let pme_every = if self.has_coul { self.pme_every } else { 1 };
        let pme_scale = self.pme_scale();

        // Each batch has its command buffer slot. The host records batch `k + 1` while the GPU operates batch `k`.
        let mut in_flight: [Option<usize>; 2] = [None, None];
        let mut slot = 0usize;
        let mut done = 0usize;
        // `true` if the velocities are at a full step. After the thermostat or COM removal, a step starts as the first step.
        let mut full_step = true;
        while done < steps {
            let batch = (steps - done).min(self.batch_steps);
            if let Some(n) = in_flight[slot].take() {
                self.wait(self.slots[slot].1)?;
                self.profile_collect(slot, n)?;
            }
            (self.cmd_buf, self.fence) = self.slots[slot];
            unsafe {
                self.begin_cmd()?;
                self.profile_begin(slot);
                for b in 0..batch {
                    let s_global = done + b + 1;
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
                        let end_is_pme =
                            self.has_coul && (self.pme_sub_counter.is_multiple_of(pme_every));
                        self.step_counter += 1;
                        let check = (self.step_counter % self.nstlist == 0).then_some(false);

                        self.list_pass(false);
                        if self.is_rigid {
                            let water_step = self.p_water_step.as_ref().filter(|_| {
                                self.has_coul && self.use_water_mol && !self.profile_split()
                            });
                            let merged = water_step.is_some();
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
                            if let Some(p_water_step) = water_step {
                                if split_gather && is_first && start_gather != 0.0 {
                                    self.dispatch(
                                        &self.p_pme_gather,
                                        &PcPmeGather {
                                            n_atoms: self.n_atoms as u32,
                                            scale: start_gather,
                                        },
                                        self.wg_gather(),
                                    );
                                    self.barrier_compute();
                                }
                                let s = self.settle_pc(mode, with_energy, pre_k, post_k, drift);
                                self.dispatch(
                                    p_water_step,
                                    &PcWaterStep {
                                        n_items: s.n_items,
                                        mode: s.mode,
                                        compute_vir: s.compute_vir,
                                        pre_kick_dt: s.pre_kick_dt,
                                        post_kick_dt: s.post_kick_dt,
                                        drift_dt: s.drift_dt,
                                        inv_mo: s.inv_mo,
                                        inv_mh: s.inv_mh,
                                        d_oh2: s.d_oh2,
                                        d_hh2: s.d_hh2,
                                        center_w: self.center_w as f32,
                                        steps_check: self.steps_check(),
                                        move_max: self.move_max as f32,
                                        q_fixed_scale: if end_is_pme && !split_spread {
                                            Q_FIXED_SCALE
                                        } else {
                                            0.0
                                        },
                                        gather_scale: if split_gather { 0.0 } else { start_gather },
                                    },
                                    self.n_items.div_ceil(32) as u32,
                                );
                                self.mark(if split_gather {
                                    "water step: SETTLE, list positions"
                                } else if split_spread {
                                    "water step: PME gather, SETTLE, list positions"
                                } else {
                                    "water step: PME gather, SETTLE, list positions, PME spread"
                                });
                            } else {
                                if is_first && start_gather != 0.0 {
                                    self.dispatch(
                                        &self.p_pme_gather,
                                        &PcPmeGather {
                                            n_atoms: self.n_atoms as u32,
                                            scale: start_gather,
                                        },
                                        self.wg_gather(),
                                    );
                                    self.barrier_compute();
                                }
                                self.dispatch(
                                    &self.p_settle,
                                    &self.settle_pc(mode, with_energy, pre_k, post_k, drift),
                                    wg_items,
                                );
                                self.mark(if is_first {
                                    "kick, drift, SETTLE positions"
                                } else {
                                    "SETTLE, kick, drift"
                                });
                            }
                            self.barrier_compute();

                            self.record_forces(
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
                            );
                            if is_last_step && is_last_stage {
                                self.list_passes_until(LIST_PASSES, false);
                            }

                            if close_here {
                                self.dispatch(
                                    &self.p_settle,
                                    &self.settle_pc(1, with_energy, open, open, drift),
                                    wg_items,
                                );
                                self.mark("SETTLE velocities");
                                self.barrier_compute();
                                if self.has_coul && pme_every > 1 {
                                    if end_is_pme {
                                        self.dispatch(
                                            &self.p_pme_gather,
                                            &PcPmeGather {
                                                n_atoms: self.n_atoms as u32,
                                                scale: 1.0 - pme_scale,
                                            },
                                            self.wg_gather(),
                                        );
                                        self.barrier_compute();
                                        self.force_has_pme = true;
                                    } else if with_energy {
                                        self.record_pme_only(true, 1.0);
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
                                    self.dispatch(
                                        &self.p_pme_gather,
                                        &PcPmeGather {
                                            n_atoms: self.n_atoms as u32,
                                            scale: delta,
                                        },
                                        self.wg_gather(),
                                    );
                                    self.barrier_compute();
                                }
                            }
                            // For atoms without charges, the first pass of the forces also moves the atoms.
                            let merged = !self.has_coul
                                && !self.use_water_mol
                                && self.n_atoms <= MERGE_ATOMS_MAX;
                            if !merged {
                                self.dispatch(
                                    &self.p_vv_step,
                                    &PcVvStep {
                                        n_atoms: self.n_atoms as u32,
                                        mode: 0,
                                        save_old: 0,
                                        kick_dt: kdt,
                                        drift_dt: drift,
                                    },
                                    wg_atoms,
                                );
                                self.mark("kick + drift");
                                self.barrier_compute();
                            }

                            self.record_forces(
                                check,
                                with_energy,
                                false,
                                Merged {
                                    step: merged.then_some((kdt, drift)),
                                    run_pme: end_is_pme,
                                    gather_scale: if end_is_pme { pme_scale } else { 0.0 },
                                    ..Merged::default()
                                },
                            );
                            if is_last_step && is_last_stage {
                                self.list_passes_until(LIST_PASSES, false);
                            }

                            if close_here {
                                self.dispatch(
                                    &self.p_vv_step,
                                    &PcVvStep {
                                        n_atoms: self.n_atoms as u32,
                                        mode: 1,
                                        save_old: 0,
                                        kick_dt: open,
                                        drift_dt: 0.0,
                                    },
                                    wg_atoms,
                                );
                                self.mark("final half kick");
                                self.barrier_compute();
                                if self.has_coul && pme_every > 1 {
                                    if end_is_pme {
                                        self.dispatch(
                                            &self.p_pme_gather,
                                            &PcPmeGather {
                                                n_atoms: self.n_atoms as u32,
                                                scale: 1.0 - pme_scale,
                                            },
                                            self.wg_gather(),
                                        );
                                        self.barrier_compute();
                                        self.force_has_pme = true;
                                    } else if with_energy {
                                        self.record_pme_only(true, 1.0);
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
                        self.thermostat_passes(d, wg_atoms);
                    }
                    if comm {
                        self.com_passes(wg_atoms);
                    }
                }
                self.profile_end();
                if done + batch == steps {
                    self.copy_state();
                }
                self.submit()?;
            }
            in_flight[slot] = Some(batch);
            done += batch;
            slot ^= 1;
        }
        // Wait for the first of the two batches, then for the last batch.
        for k in [slot, slot ^ 1] {
            if let Some(n) = in_flight[k].take() {
                self.wait(self.slots[k].1)?;
                self.profile_collect(k, n)?;
            }
        }
        (self.cmd_buf, self.fence) = self.slots[0];
        self.state_valid.set(self.state.is_some());
        self.list_stats()?;
        Ok(())
    }
}

impl Drop for VulkanMdSystem {
    fn drop(&mut self) {
        unsafe {
            let _ = vkQueueWaitIdle(self.queue);
            if let Some(p) = &self.profiler {
                vkDestroyQueryPool(self.device, p.pool, ptr::null());
            }
            for &(_, f) in &self.slots {
                vkDestroyFence(self.device, f, ptr::null());
            }
            vkDestroyCommandPool(self.device, self.cmd_pool, ptr::null());
            for p in [
                &self.p_cell_count,
                &self.p_cell_prefix,
                &self.p_cell_scatter,
                &self.p_sync_pos,
                &self.p_water_pack,
                &self.p_nlist_build,
                &self.p_list_state,
                &self.p_nb_forces[0],
                &self.p_nb_forces[1],
                &self.p_water_nb[0],
                &self.p_water_nb[1],
                &self.p_bonded_excl,
                &self.p_pme_spread,
                &self.p_pme_fft[0],
                &self.p_pme_fft[1],
                &self.p_pme_fft[2],
                &self.p_pme_fft[3],
                &self.p_pme_fft[4],
                &self.p_pme_fft_plane,
                &self.p_pme_gather,
                &self.p_vv_step,
                &self.p_settle,
                &self.p_csvr,
                &self.p_analysis_pairs,
                &self.p_com,
            ]
            .into_iter()
            .chain(&self.p_water_step)
            {
                vkDestroyPipeline(self.device, p.pipeline, ptr::null());
                vkDestroyPipelineLayout(self.device, p.layout, ptr::null());
                vkDestroyShaderModule(self.device, p.module, ptr::null());
            }
            vkDestroyDescriptorPool(self.device, self.desc_pool, ptr::null());
            vkDestroyDescriptorSetLayout(self.device, self.desc_layout, ptr::null());
            for b in &self.bufs {
                if !b.mapped.is_null() {
                    vkUnmapMemory(self.device, b.memory);
                }
                vkDestroyBuffer(self.device, b.buffer, ptr::null());
                vkFreeMemory(self.device, b.memory, ptr::null());
            }
            for stg in [&self.staging, &self.state].into_iter().flatten() {
                if !stg.mapped.is_null() {
                    vkUnmapMemory(self.device, stg.memory);
                }
                vkDestroyBuffer(self.device, stg.buffer, ptr::null());
                vkFreeMemory(self.device, stg.memory, ptr::null());
            }
            vkDestroyDevice(self.device, ptr::null());
            vkDestroyInstance(self.instance, ptr::null());
        }
    }
}
