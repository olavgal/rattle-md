//! Zero-dependency dynamic FFI bindings to the CUDA Driver API (`libcuda.so.1`)
//! and NVRTC (`libnvrtc.so`).
//!
//! Loading both shared libraries dynamically via `dlopen` lets `rattle` and `md_cuda`
//! compile on hosts without the CUDA toolkit installed, and probe NVIDIA GPUs cleanly at runtime.

#![allow(non_camel_case_types, non_snake_case, dead_code)]

use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::path::PathBuf;
use std::ptr;

pub type CUresult = c_int;
pub type CUdevice = c_int;
pub type CUdeviceptr = u64;
pub type CUcontext = *mut c_void;
pub type CUmodule = *mut c_void;
pub type CUfunction = *mut c_void;
pub type CUstream = *mut c_void;
pub type CUevent = *mut c_void;
pub type CUgraph = *mut c_void;
pub type CUgraphNode = *mut c_void;
pub type CUgraphExec = *mut c_void;
pub type CUgraphConditionalHandle = u64;
pub type nvrtcResult = c_int;
pub type nvrtcProgram = *mut c_void;

pub const CUDA_SUCCESS: CUresult = 0;
pub const NVRTC_SUCCESS: nvrtcResult = 0;

pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
pub const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK: c_int = 8;
pub const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN: c_int = 97;

pub const CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK: c_int = 0;
pub const CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: c_int = 8;

pub const CU_STREAM_NON_BLOCKING: c_uint = 1;
pub const CU_EVENT_DEFAULT: c_uint = 0;
pub const CU_EVENT_DISABLE_TIMING: c_uint = 2;

pub const CU_GRAPH_NODE_TYPE_CONDITIONAL: c_int = 13;
pub const CU_GRAPH_COND_TYPE_IF: c_int = 0;
pub const CU_GRAPH_COND_TYPE_WHILE: c_int = 1;
pub const CU_GRAPH_COND_ASSIGN_DEFAULT: c_uint = 1;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CUDA_KERNEL_NODE_PARAMS {
    pub func: CUfunction,
    pub gridDimX: c_uint,
    pub gridDimY: c_uint,
    pub gridDimZ: c_uint,
    pub blockDimX: c_uint,
    pub blockDimY: c_uint,
    pub blockDimZ: c_uint,
    pub sharedMemBytes: c_uint,
    pub kernelParams: *mut *mut c_void,
    pub extra: *mut *mut c_void,
    /// These two values are only in version 2 of the structure, which `cuGraphAddKernelNode_v2` reads. Zero: use `func`.
    pub kern: *mut c_void,
    pub ctx: CUcontext,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CUDA_CONDITIONAL_NODE_PARAMS {
    pub handle: CUgraphConditionalHandle,
    pub cond_type: c_int,
    pub size: c_uint,
    pub phGraph_out: *mut CUgraph,
    pub ctx: CUcontext,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CUgraphNodeParams {
    pub node_type: c_int,
    pub reserved0: [c_int; 3],
    pub body: [u8; 232],
    pub reserved2: i64,
}

impl CUgraphNodeParams {
    pub fn conditional(params: CUDA_CONDITIONAL_NODE_PARAMS) -> Self {
        let mut out = Self {
            node_type: CU_GRAPH_NODE_TYPE_CONDITIONAL,
            reserved0: [0; 3],
            body: [0u8; 232],
            reserved2: 0,
        };
        unsafe {
            ptr::copy_nonoverlapping(
                &params as *const CUDA_CONDITIONAL_NODE_PARAMS as *const u8,
                out.body.as_mut_ptr(),
                std::mem::size_of::<CUDA_CONDITIONAL_NODE_PARAMS>(),
            );
        }
        out
    }

    pub fn read_conditional(&self) -> CUDA_CONDITIONAL_NODE_PARAMS {
        let mut out = std::mem::MaybeUninit::<CUDA_CONDITIONAL_NODE_PARAMS>::uninit();
        unsafe {
            ptr::copy_nonoverlapping(
                self.body.as_ptr(),
                out.as_mut_ptr() as *mut u8,
                std::mem::size_of::<CUDA_CONDITIONAL_NODE_PARAMS>(),
            );
            out.assume_init()
        }
    }
}

const RTLD_NOW: c_int = 2;
const RTLD_LOCAL: c_int = 0;

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
    fn dlerror() -> *const c_char;
}

unsafe fn load_sym<T: Copy>(lib: *mut c_void, name: &str) -> Result<T, String> {
    let cname = CString::new(name).unwrap();
    let ptr = unsafe { dlsym(lib, cname.as_ptr()) };
    if ptr.is_null() {
        return Err(format!("missing CUDA symbol `{name}`"));
    }
    Ok(unsafe { std::mem::transmute_copy(&ptr) })
}

unsafe fn try_load_sym<T: Copy>(lib: *mut c_void, name: &str) -> Option<T> {
    let cname = CString::new(name).unwrap();
    let ptr = unsafe { dlsym(lib, cname.as_ptr()) };
    if ptr.is_null() {
        None
    } else {
        Some(unsafe { std::mem::transmute_copy(&ptr) })
    }
}

unsafe fn try_dlopen(path: &str) -> Option<*mut c_void> {
    let cpath = CString::new(path).ok()?;
    let h = unsafe { dlopen(cpath.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
    if h.is_null() { None } else { Some(h) }
}

fn find_nvrtc_candidates() -> Vec<String> {
    let mut cands = Vec::new();
    if let Ok(explicit) = std::env::var("RATTLE_NVRTC_LIB")
        && !explicit.is_empty()
    {
        cands.push(explicit);
    }
    for name in [
        "libnvrtc.so",
        "libnvrtc.so.13",
        "libnvrtc.so.12",
        "libnvrtc.so.11.2",
    ] {
        cands.push(name.to_string());
    }
    let mut dirs: Vec<PathBuf> = vec![
        PathBuf::from("/opt/cuda/lib64"),
        PathBuf::from("/usr/local/cuda/lib64"),
        PathBuf::from("/usr/lib/x86_64-linux-gnu"),
        PathBuf::from("/usr/lib64"),
    ];
    if let Ok(conda) = std::env::var("CONDA_PREFIX") {
        dirs.push(PathBuf::from(conda).join("lib"));
    }
    if let Ok(path_env) = std::env::var("PATH") {
        for p in path_env.split(':') {
            let pb = PathBuf::from(p);
            if pb.join("nvcc").is_file()
                && let Some(parent) = pb.parent()
            {
                dirs.push(parent.join("lib64"));
                dirs.push(parent.join("lib"));
            }
        }
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        dirs.push(dir.join("lib"));
    }
    for d in dirs {
        for name in ["libnvrtc.so", "libnvrtc.so.13", "libnvrtc.so.12"] {
            let p = d.join(name);
            if p.is_file() {
                cands.push(p.to_string_lossy().into_owned());
            }
        }
    }
    cands
}

pub struct CudaApi {
    cuda_lib: *mut c_void,
    nvrtc_lib: *mut c_void,

    pub cuInit: unsafe extern "C" fn(c_uint) -> CUresult,
    pub cuDriverGetVersion: unsafe extern "C" fn(*mut c_int) -> CUresult,
    pub cuDeviceGetCount: unsafe extern "C" fn(*mut c_int) -> CUresult,
    pub cuDeviceGet: unsafe extern "C" fn(*mut CUdevice, c_int) -> CUresult,
    pub cuDeviceGetName: unsafe extern "C" fn(*mut c_char, c_int, CUdevice) -> CUresult,
    pub cuDeviceGetAttribute: unsafe extern "C" fn(*mut c_int, c_int, CUdevice) -> CUresult,
    pub cuDevicePrimaryCtxRetain: unsafe extern "C" fn(*mut CUcontext, CUdevice) -> CUresult,
    pub cuDevicePrimaryCtxRelease: unsafe extern "C" fn(CUdevice) -> CUresult,
    pub cuCtxSetCurrent: unsafe extern "C" fn(CUcontext) -> CUresult,
    pub cuGetErrorString: unsafe extern "C" fn(CUresult, *mut *const c_char) -> CUresult,

    pub cuMemAlloc: unsafe extern "C" fn(*mut CUdeviceptr, usize) -> CUresult,
    pub cuMemFree: unsafe extern "C" fn(CUdeviceptr) -> CUresult,
    pub cuMemAllocHost: unsafe extern "C" fn(*mut *mut c_void, usize) -> CUresult,
    pub cuMemFreeHost: unsafe extern "C" fn(*mut c_void) -> CUresult,
    pub cuMemcpyHtoD: unsafe extern "C" fn(CUdeviceptr, *const c_void, usize) -> CUresult,
    pub cuMemcpyDtoH: unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize) -> CUresult,
    pub cuMemcpyHtoDAsync:
        unsafe extern "C" fn(CUdeviceptr, *const c_void, usize, CUstream) -> CUresult,
    pub cuMemcpyDtoHAsync:
        unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize, CUstream) -> CUresult,
    pub cuMemsetD8Async: unsafe extern "C" fn(CUdeviceptr, u8, usize, CUstream) -> CUresult,

    pub cuModuleLoadData: unsafe extern "C" fn(*mut CUmodule, *const c_void) -> CUresult,
    pub cuModuleUnload: unsafe extern "C" fn(CUmodule) -> CUresult,
    pub cuModuleGetFunction:
        unsafe extern "C" fn(*mut CUfunction, CUmodule, *const c_char) -> CUresult,
    pub cuFuncSetAttribute: unsafe extern "C" fn(CUfunction, c_int, c_int) -> CUresult,
    pub cuFuncGetAttribute: unsafe extern "C" fn(*mut c_int, c_int, CUfunction) -> CUresult,
    pub cuLaunchKernel: unsafe extern "C" fn(
        CUfunction,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        CUstream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CUresult,

    pub cuStreamCreate: unsafe extern "C" fn(*mut CUstream, c_uint) -> CUresult,
    pub cuStreamDestroy: unsafe extern "C" fn(CUstream) -> CUresult,
    pub cuStreamSynchronize: unsafe extern "C" fn(CUstream) -> CUresult,

    pub cuEventCreate: unsafe extern "C" fn(*mut CUevent, c_uint) -> CUresult,
    pub cuEventDestroy: unsafe extern "C" fn(CUevent) -> CUresult,
    pub cuEventRecord: unsafe extern "C" fn(CUevent, CUstream) -> CUresult,
    pub cuEventSynchronize: unsafe extern "C" fn(CUevent) -> CUresult,
    pub cuEventElapsedTime: unsafe extern "C" fn(*mut f32, CUevent, CUevent) -> CUresult,

    pub cuGraphCreate: unsafe extern "C" fn(*mut CUgraph, c_uint) -> CUresult,
    pub cuGraphDestroy: unsafe extern "C" fn(CUgraph) -> CUresult,
    pub cuGraphAddKernelNode: unsafe extern "C" fn(
        *mut CUgraphNode,
        CUgraph,
        *const CUgraphNode,
        usize,
        *const CUDA_KERNEL_NODE_PARAMS,
    ) -> CUresult,
    pub cuGraphAddEmptyNode:
        unsafe extern "C" fn(*mut CUgraphNode, CUgraph, *const CUgraphNode, usize) -> CUresult,
    pub cuGraphInstantiateWithFlags:
        unsafe extern "C" fn(*mut CUgraphExec, CUgraph, u64) -> CUresult,
    pub cuGraphLaunch: unsafe extern "C" fn(CUgraphExec, CUstream) -> CUresult,
    pub cuGraphExecDestroy: unsafe extern "C" fn(CUgraphExec) -> CUresult,

    // Optional CUDA 12.4+ conditional graph nodes (`WHILE` and `IF`).
    pub cuGraphConditionalHandleCreate: Option<
        unsafe extern "C" fn(
            *mut CUgraphConditionalHandle,
            CUgraph,
            CUcontext,
            c_uint,
            c_uint,
        ) -> CUresult,
    >,
    pub cuGraphAddNode: Option<
        unsafe extern "C" fn(
            *mut CUgraphNode,
            CUgraph,
            *const CUgraphNode,
            *const c_void,
            usize,
            *mut CUgraphNodeParams,
        ) -> CUresult,
    >,

    // NVRTC runtime compiler.
    pub nvrtcCreateProgram: unsafe extern "C" fn(
        *mut nvrtcProgram,
        *const c_char,
        *const c_char,
        c_int,
        *const *const c_char,
        *const *const c_char,
    ) -> nvrtcResult,
    pub nvrtcDestroyProgram: unsafe extern "C" fn(*mut nvrtcProgram) -> nvrtcResult,
    pub nvrtcCompileProgram:
        unsafe extern "C" fn(nvrtcProgram, c_int, *const *const c_char) -> nvrtcResult,
    pub nvrtcGetProgramLogSize: unsafe extern "C" fn(nvrtcProgram, *mut usize) -> nvrtcResult,
    pub nvrtcGetProgramLog: unsafe extern "C" fn(nvrtcProgram, *mut c_char) -> nvrtcResult,
    pub nvrtcGetPTXSize: unsafe extern "C" fn(nvrtcProgram, *mut usize) -> nvrtcResult,
    pub nvrtcGetPTX: unsafe extern "C" fn(nvrtcProgram, *mut c_char) -> nvrtcResult,
}

impl CudaApi {
    pub fn load() -> Result<Self, String> {
        unsafe {
            let cuda_lib = try_dlopen("libcuda.so.1")
                .or_else(|| try_dlopen("libcuda.so"))
                .ok_or_else(|| {
                    let err = dlerror();
                    let detail = if err.is_null() {
                        "library not found".to_string()
                    } else {
                        CStr::from_ptr(err).to_string_lossy().into_owned()
                    };
                    format!("failed to load libcuda.so.1: {detail}")
                })?;

            let mut nvrtc_lib = ptr::null_mut();
            for cand in find_nvrtc_candidates() {
                if let Some(h) = try_dlopen(&cand) {
                    nvrtc_lib = h;
                    break;
                }
            }
            if nvrtc_lib.is_null() {
                dlclose(cuda_lib);
                return Err(
                    "failed to load libnvrtc.so (install CUDA NVRTC or set RATTLE_NVRTC_LIB)"
                        .to_string(),
                );
            }

            let load_all = || -> Result<Self, String> {
                Ok(Self {
                    cuda_lib,
                    nvrtc_lib,
                    cuInit: load_sym(cuda_lib, "cuInit")?,
                    cuDriverGetVersion: load_sym(cuda_lib, "cuDriverGetVersion")?,
                    cuDeviceGetCount: load_sym(cuda_lib, "cuDeviceGetCount")?,
                    cuDeviceGet: load_sym(cuda_lib, "cuDeviceGet")?,
                    cuDeviceGetName: load_sym(cuda_lib, "cuDeviceGetName")?,
                    cuDeviceGetAttribute: load_sym(cuda_lib, "cuDeviceGetAttribute")?,
                    cuDevicePrimaryCtxRetain: load_sym(cuda_lib, "cuDevicePrimaryCtxRetain")?,
                    cuDevicePrimaryCtxRelease: load_sym(cuda_lib, "cuDevicePrimaryCtxRelease_v2")
                        .or_else(|_| {
                        load_sym(cuda_lib, "cuDevicePrimaryCtxRelease")
                    })?,
                    cuCtxSetCurrent: load_sym(cuda_lib, "cuCtxSetCurrent")?,
                    cuGetErrorString: load_sym(cuda_lib, "cuGetErrorString")?,

                    cuMemAlloc: load_sym(cuda_lib, "cuMemAlloc_v2")
                        .or_else(|_| load_sym(cuda_lib, "cuMemAlloc"))?,
                    cuMemFree: load_sym(cuda_lib, "cuMemFree_v2")
                        .or_else(|_| load_sym(cuda_lib, "cuMemFree"))?,
                    cuMemAllocHost: load_sym(cuda_lib, "cuMemAllocHost_v2")
                        .or_else(|_| load_sym(cuda_lib, "cuMemAllocHost"))?,
                    cuMemFreeHost: load_sym(cuda_lib, "cuMemFreeHost")?,
                    cuMemcpyHtoD: load_sym(cuda_lib, "cuMemcpyHtoD_v2")
                        .or_else(|_| load_sym(cuda_lib, "cuMemcpyHtoD"))?,
                    cuMemcpyDtoH: load_sym(cuda_lib, "cuMemcpyDtoH_v2")
                        .or_else(|_| load_sym(cuda_lib, "cuMemcpyDtoH"))?,
                    cuMemcpyHtoDAsync: load_sym(cuda_lib, "cuMemcpyHtoDAsync_v2")
                        .or_else(|_| load_sym(cuda_lib, "cuMemcpyHtoDAsync"))?,
                    cuMemcpyDtoHAsync: load_sym(cuda_lib, "cuMemcpyDtoHAsync_v2")
                        .or_else(|_| load_sym(cuda_lib, "cuMemcpyDtoHAsync"))?,
                    cuMemsetD8Async: load_sym(cuda_lib, "cuMemsetD8Async")?,

                    cuModuleLoadData: load_sym(cuda_lib, "cuModuleLoadData")?,
                    cuModuleUnload: load_sym(cuda_lib, "cuModuleUnload")?,
                    cuModuleGetFunction: load_sym(cuda_lib, "cuModuleGetFunction")?,
                    cuFuncSetAttribute: load_sym(cuda_lib, "cuFuncSetAttribute")?,
                    cuFuncGetAttribute: load_sym(cuda_lib, "cuFuncGetAttribute")?,
                    cuLaunchKernel: load_sym(cuda_lib, "cuLaunchKernel")?,

                    cuStreamCreate: load_sym(cuda_lib, "cuStreamCreate")?,
                    cuStreamDestroy: load_sym(cuda_lib, "cuStreamDestroy_v2")
                        .or_else(|_| load_sym(cuda_lib, "cuStreamDestroy"))?,
                    cuStreamSynchronize: load_sym(cuda_lib, "cuStreamSynchronize")?,

                    cuEventCreate: load_sym(cuda_lib, "cuEventCreate")?,
                    cuEventDestroy: load_sym(cuda_lib, "cuEventDestroy_v2")
                        .or_else(|_| load_sym(cuda_lib, "cuEventDestroy"))?,
                    cuEventRecord: load_sym(cuda_lib, "cuEventRecord")?,
                    cuEventSynchronize: load_sym(cuda_lib, "cuEventSynchronize")?,
                    cuEventElapsedTime: load_sym(cuda_lib, "cuEventElapsedTime")?,

                    cuGraphCreate: load_sym(cuda_lib, "cuGraphCreate")?,
                    cuGraphDestroy: load_sym(cuda_lib, "cuGraphDestroy")?,
                    cuGraphAddKernelNode: load_sym(cuda_lib, "cuGraphAddKernelNode_v2")
                        .or_else(|_| load_sym(cuda_lib, "cuGraphAddKernelNode"))?,
                    cuGraphAddEmptyNode: load_sym(cuda_lib, "cuGraphAddEmptyNode")?,
                    cuGraphInstantiateWithFlags: load_sym(cuda_lib, "cuGraphInstantiateWithFlags")?,
                    cuGraphLaunch: load_sym(cuda_lib, "cuGraphLaunch")?,
                    cuGraphExecDestroy: load_sym(cuda_lib, "cuGraphExecDestroy")?,

                    cuGraphConditionalHandleCreate: try_load_sym(
                        cuda_lib,
                        "cuGraphConditionalHandleCreate",
                    ),
                    cuGraphAddNode: try_load_sym(cuda_lib, "cuGraphAddNode_v2"),

                    nvrtcCreateProgram: load_sym(nvrtc_lib, "nvrtcCreateProgram")?,
                    nvrtcDestroyProgram: load_sym(nvrtc_lib, "nvrtcDestroyProgram")?,
                    nvrtcCompileProgram: load_sym(nvrtc_lib, "nvrtcCompileProgram")?,
                    nvrtcGetProgramLogSize: load_sym(nvrtc_lib, "nvrtcGetProgramLogSize")?,
                    nvrtcGetProgramLog: load_sym(nvrtc_lib, "nvrtcGetProgramLog")?,
                    nvrtcGetPTXSize: load_sym(nvrtc_lib, "nvrtcGetPTXSize")?,
                    nvrtcGetPTX: load_sym(nvrtc_lib, "nvrtcGetPTX")?,
                })
            };

            match load_all() {
                Ok(api) => Ok(api),
                Err(e) => {
                    dlclose(nvrtc_lib);
                    dlclose(cuda_lib);
                    Err(e)
                }
            }
        }
    }

    pub fn has_graph_conditionals(&self) -> bool {
        self.cuGraphConditionalHandleCreate.is_some() && self.cuGraphAddNode.is_some()
    }

    pub fn check(&self, res: CUresult, what: &str) -> Result<(), String> {
        if res == CUDA_SUCCESS {
            return Ok(());
        }
        let mut msg_ptr: *const c_char = ptr::null();
        let msg = unsafe {
            let _ = (self.cuGetErrorString)(res, &mut msg_ptr);
            if msg_ptr.is_null() {
                format!("error code {res}")
            } else {
                CStr::from_ptr(msg_ptr).to_string_lossy().into_owned()
            }
        };
        Err(format!("CUDA error in {what}: {msg} ({res})"))
    }
}

impl Drop for CudaApi {
    fn drop(&mut self) {
        unsafe {
            if !self.nvrtc_lib.is_null() {
                dlclose(self.nvrtc_lib);
            }
            if !self.cuda_lib.is_null() {
                dlclose(self.cuda_lib);
            }
        }
    }
}

/// Gives `true` if `libcuda.so.1`, `libnvrtc.so`, and at least one CUDA device are available.
pub fn is_cuda_available() -> bool {
    let Ok(api) = CudaApi::load() else {
        return false;
    };
    unsafe {
        if (api.cuInit)(0) != CUDA_SUCCESS {
            return false;
        }
        let mut count = 0;
        (api.cuDeviceGetCount)(&mut count) == CUDA_SUCCESS && count > 0
    }
}
