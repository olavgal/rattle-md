#!/usr/bin/env python3
"""
Single-core benchmark and precision check on CPU core 0 (`taskset -c 0`) for 4,000 supercritical Lennard-Jones atoms.

Parameters: `rho* = 0.7`, `T* = 2.0`, `rc = 2.5`, `dt* = 0.005`, and 1,000 NVE steps.

This benchmark compares six engines:
  - Rattle MD `cluster-f32` (two-stage NBNxM `4x8` SIMD).
  - Rattle MD `cluster-f64` (two-stage NBNxM `4x4` SIMD, f64).
  - Rattle MD `nlist` (scalar full Verlet neighbor list, f64).
  - GROMACS 2026.3 (`f32` `AVX2_256` NBNxM, `-nt 1`).
  - LAMMPS 2025 (`f64` half Verlet list, 1 thread).
  - OpenMM 8.6.1 CPU (`f32` SIMD native `NonbondedForce`, 1 thread).

The script removes Rattle proof annotations and replaces `simd_ops.rt` (`core::simd`) with an
AVX2 and FMA shim before `rustc -C opt-level=3 -C target-cpu=native` compiles the sources.
"""

import os
import re
import shutil
import statistics
import subprocess
import sys
import time

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
if BENCH_DIR not in sys.path:
    sys.path.insert(0, BENCH_DIR)
import compare_engines as ce

AVX2_SIMD_OPS_SHIM = r'''
use std::arch::x86_64::*;

#[derive(Clone, Copy)]
pub struct V8(__m256);

#[derive(Clone, Copy)]
pub struct M8(__m256);

impl M8 {
    #[inline(always)]
    pub fn any(self) -> bool {
        unsafe { _mm256_movemask_ps(self.0) != 0 }
    }
    #[inline(always)]
    pub fn to_bitmask(self) -> u32 {
        unsafe { _mm256_movemask_ps(self.0) as u32 }
    }
    #[inline(always)]
    pub fn select(self, t: V8, f: V8) -> V8 {
        unsafe { V8(_mm256_blendv_ps(f.0, t.0, self.0)) }
    }
    #[inline(always)]
    pub fn mask_zero(self, v: V8) -> V8 {
        unsafe { V8(_mm256_and_ps(self.0, v.0)) }
    }
    #[inline(always)]
    pub fn and(self, o: M8) -> M8 {
        unsafe { M8(_mm256_and_ps(self.0, o.0)) }
    }
    #[inline(always)]
    pub fn from_u8(bits: u8) -> M8 {
        unsafe {
            let b = _mm256_set1_epi32(bits as i32);
            let test = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
            let cmp = _mm256_cmpeq_epi32(_mm256_and_si256(b, test), test);
            M8(_mm256_castsi256_ps(cmp))
        }
    }
}

impl V8 {
    #[inline(always)]
    pub fn splat(x: f32) -> V8 { unsafe { V8(_mm256_set1_ps(x)) } }
    #[inline(always)]
    pub fn zero() -> V8 { unsafe { V8(_mm256_setzero_ps()) } }
    #[inline(always)]
    pub fn from_array(a: [f32; 8]) -> V8 { unsafe { V8(_mm256_loadu_ps(a.as_ptr())) } }
    #[inline(always)]
    pub fn to_array(self) -> [f32; 8] {
        let mut out = [0.0f32; 8];
        unsafe { _mm256_storeu_ps(out.as_mut_ptr(), self.0); }
        out
    }
    #[inline(always)]
    pub fn from_slice(s: &[f32]) -> V8 { assert!(s.len() >= 8); unsafe { V8(_mm256_loadu_ps(s.as_ptr())) } }
    #[inline(always)]
    pub fn store_slice(self, dst: &mut [f32]) { assert!(dst.len() >= 8); unsafe { _mm256_storeu_ps(dst.as_mut_ptr(), self.0); } }
    #[inline(always)]
    pub fn add(self, o: V8) -> V8 { unsafe { V8(_mm256_add_ps(self.0, o.0)) } }
    #[inline(always)]
    pub fn sub(self, o: V8) -> V8 { unsafe { V8(_mm256_sub_ps(self.0, o.0)) } }
    #[inline(always)]
    pub fn mul(self, o: V8) -> V8 { unsafe { V8(_mm256_mul_ps(self.0, o.0)) } }
    #[inline(always)]
    pub fn fmadd(self, b: V8, c: V8) -> V8 { unsafe { V8(_mm256_fmadd_ps(self.0, b.0, c.0)) } }
    #[inline(always)]
    pub fn fmsub(self, b: V8, c: V8) -> V8 { unsafe { V8(_mm256_fmsub_ps(self.0, b.0, c.0)) } }
    #[inline(always)]
    pub fn fnmadd(self, b: V8, c: V8) -> V8 { unsafe { V8(_mm256_fnmadd_ps(self.0, b.0, c.0)) } }
    /// Hardware vrcpps + 1 Newton-Raphson FMA (full 23-bit f32 precision).
    #[inline(always)]
    pub fn rcp(self) -> V8 {
        unsafe {
            let r = _mm256_rcp_ps(self.0);
            let two = _mm256_set1_ps(2.0);
            V8(_mm256_mul_ps(r, _mm256_fnmadd_ps(self.0, r, two)))
        }
    }
    /// Hardware vrsqrtps + 1 Newton-Raphson FMA (full 23-bit f32 precision).
    #[inline(always)]
    pub fn rsqrt(self) -> V8 {
        unsafe {
            let y = _mm256_rsqrt_ps(self.0);
            let half_y = _mm256_mul_ps(_mm256_set1_ps(0.5), y);
            let three = _mm256_set1_ps(3.0);
            V8(_mm256_mul_ps(half_y, _mm256_fnmadd_ps(_mm256_mul_ps(self.0, y), y, three)))
        }
    }
    /// Hardware vrsqrtps, without a Newton-Raphson step.
    #[inline(always)]
    pub fn rsqrt_estimate(self) -> V8 { unsafe { V8(_mm256_rsqrt_ps(self.0)) } }
    /// Hardware vpermps. It uses only the last 3 bits of each lane of `index`.
    #[inline(always)]
    pub fn pick(table: &[f32; 8], index: V8) -> V8 {
        unsafe { V8(_mm256_permutevar8x32_ps(_mm256_loadu_ps(table.as_ptr()), _mm256_castps_si256(index.0))) }
    }
    #[inline(always)]
    pub fn min(self, o: V8) -> V8 { unsafe { V8(_mm256_min_ps(self.0, o.0)) } }
    #[inline(always)]
    pub fn floor(self) -> V8 { unsafe { V8(_mm256_floor_ps(self.0)) } }
    #[inline(always)]
    pub fn max(self, o: V8) -> V8 { unsafe { V8(_mm256_max_ps(self.0, o.0)) } }
    #[inline(always)]
    pub fn lt(self, o: V8) -> M8 { unsafe { M8(_mm256_cmp_ps::<_CMP_LT_OQ>(self.0, o.0)) } }
    #[inline(always)]
    pub fn gt(self, o: V8) -> M8 { unsafe { M8(_mm256_cmp_ps::<_CMP_GT_OQ>(self.0, o.0)) } }
    #[inline(always)]
    pub fn rotate_left<const K: usize>(self) -> V8 {
        unsafe {
            let idx = match K & 7 {
                1 => _mm256_setr_epi32(1, 2, 3, 4, 5, 6, 7, 0),
                2 => _mm256_setr_epi32(2, 3, 4, 5, 6, 7, 0, 1),
                3 => _mm256_setr_epi32(3, 4, 5, 6, 7, 0, 1, 2),
                4 => _mm256_setr_epi32(4, 5, 6, 7, 0, 1, 2, 3),
                5 => _mm256_setr_epi32(5, 6, 7, 0, 1, 2, 3, 4),
                6 => _mm256_setr_epi32(6, 7, 0, 1, 2, 3, 4, 5),
                7 => _mm256_setr_epi32(7, 0, 1, 2, 3, 4, 5, 6),
                _ => return self,
            };
            V8(_mm256_permutevar8x32_ps(self.0, idx))
        }
    }
    #[inline(always)]
    pub fn rotate_right<const K: usize>(self) -> V8 {
        unsafe {
            let idx = match K & 7 {
                1 => _mm256_setr_epi32(7, 0, 1, 2, 3, 4, 5, 6),
                2 => _mm256_setr_epi32(6, 7, 0, 1, 2, 3, 4, 5),
                3 => _mm256_setr_epi32(5, 6, 7, 0, 1, 2, 3, 4),
                4 => _mm256_setr_epi32(4, 5, 6, 7, 0, 1, 2, 3),
                5 => _mm256_setr_epi32(3, 4, 5, 6, 7, 0, 1, 2),
                6 => _mm256_setr_epi32(2, 3, 4, 5, 6, 7, 0, 1),
                7 => _mm256_setr_epi32(1, 2, 3, 4, 5, 6, 7, 0),
                _ => return self,
            };
            V8(_mm256_permutevar8x32_ps(self.0, idx))
        }
    }
    #[inline(always)]
    pub fn reduce_sum(self) -> f32 {
        unsafe {
            let s4 = _mm_add_ps(_mm256_castps256_ps128(self.0), _mm256_extractf128_ps(self.0, 1));
            let s2 = _mm_add_ps(s4, _mm_movehdup_ps(s4));
            _mm_cvtss_f32(_mm_add_ss(s2, _mm_movehl_ps(s2, s2)))
        }
    }
    #[inline(always)]
    pub fn reduce4(v0: V8, v1: V8, v2: V8, v3: V8) -> [f32; 4] {
        unsafe {
            let t0 = _mm256_hadd_ps(v0.0, v1.0);
            let t1 = _mm256_hadd_ps(v2.0, v3.0);
            let t2 = _mm256_hadd_ps(t0, t1);
            let s4 = _mm_add_ps(_mm256_castps256_ps128(t2), _mm256_extractf128_ps(t2, 1));
            let mut out = [0.0f32; 4];
            _mm_storeu_ps(out.as_mut_ptr(), s4);
            out
        }
    }
    #[inline(always)]
    pub fn transpose8(r: [V8; 8]) -> [V8; 8] {
        unsafe {
            let t0 = _mm256_unpacklo_ps(r[0].0, r[1].0);
            let t1 = _mm256_unpackhi_ps(r[0].0, r[1].0);
            let t2 = _mm256_unpacklo_ps(r[2].0, r[3].0);
            let t3 = _mm256_unpackhi_ps(r[2].0, r[3].0);
            let t4 = _mm256_unpacklo_ps(r[4].0, r[5].0);
            let t5 = _mm256_unpackhi_ps(r[4].0, r[5].0);
            let t6 = _mm256_unpacklo_ps(r[6].0, r[7].0);
            let t7 = _mm256_unpackhi_ps(r[6].0, r[7].0);

            let s0 = _mm256_shuffle_ps::<0x44>(t0, t2);
            let s1 = _mm256_shuffle_ps::<0xEE>(t0, t2);
            let s2 = _mm256_shuffle_ps::<0x44>(t1, t3);
            let s3 = _mm256_shuffle_ps::<0xEE>(t1, t3);
            let s4 = _mm256_shuffle_ps::<0x44>(t4, t6);
            let s5 = _mm256_shuffle_ps::<0xEE>(t4, t6);
            let s6 = _mm256_shuffle_ps::<0x44>(t5, t7);
            let s7 = _mm256_shuffle_ps::<0xEE>(t5, t7);

            [
                V8(_mm256_permute2f128_ps::<0x20>(s0, s4)),
                V8(_mm256_permute2f128_ps::<0x20>(s1, s5)),
                V8(_mm256_permute2f128_ps::<0x20>(s2, s6)),
                V8(_mm256_permute2f128_ps::<0x20>(s3, s7)),
                V8(_mm256_permute2f128_ps::<0x31>(s0, s4)),
                V8(_mm256_permute2f128_ps::<0x31>(s1, s5)),
                V8(_mm256_permute2f128_ps::<0x31>(s2, s6)),
                V8(_mm256_permute2f128_ps::<0x31>(s3, s7)),
            ]
        }
    }
}

#[derive(Clone, Copy)]
pub struct F4(__m128);

impl F4 {
    #[inline(always)]
    pub fn splat(x: f32) -> F4 { unsafe { F4(_mm_set1_ps(x)) } }
    #[inline(always)]
    pub fn zero() -> F4 { unsafe { F4(_mm_setzero_ps()) } }
    #[inline(always)]
    pub fn from_array(a: [f32; 4]) -> F4 { unsafe { F4(_mm_loadu_ps(a.as_ptr())) } }
    #[inline(always)]
    pub fn from_slice(s: &[f32]) -> F4 { assert!(s.len() >= 4); unsafe { F4(_mm_loadu_ps(s.as_ptr())) } }
    #[inline(always)]
    pub fn store_slice(self, dst: &mut [f32]) { assert!(dst.len() >= 4); unsafe { _mm_storeu_ps(dst.as_mut_ptr(), self.0); } }
    #[inline(always)]
    pub fn mul(self, o: F4) -> F4 { unsafe { F4(_mm_mul_ps(self.0, o.0)) } }
    #[inline(always)]
    pub fn fmadd(self, b: F4, c: F4) -> F4 { unsafe { F4(_mm_fmadd_ps(self.0, b.0, c.0)) } }
    #[inline(always)]
    pub fn reduce_sum(self) -> f32 {
        unsafe {
            let s2 = _mm_add_ps(self.0, _mm_movehl_ps(self.0, self.0));
            _mm_cvtss_f32(_mm_add_ss(s2, _mm_movehdup_ps(s2)))
        }
    }
}

#[derive(Clone, Copy)]
pub struct V4(__m256d);

#[derive(Clone, Copy)]
pub struct M4(__m256d);

impl M4 {
    #[inline(always)]
    pub fn any(self) -> bool { unsafe { _mm256_movemask_pd(self.0) != 0 } }
    #[inline(always)]
    pub fn to_bitmask(self) -> u32 { unsafe { _mm256_movemask_pd(self.0) as u32 } }
    #[inline(always)]
    pub fn mask_zero(self, v: V4) -> V4 { unsafe { V4(_mm256_and_pd(self.0, v.0)) } }
    #[inline(always)]
    pub fn and(self, o: M4) -> M4 { unsafe { M4(_mm256_and_pd(self.0, o.0)) } }
    #[inline(always)]
    pub fn from_u8(bits: u8) -> M4 {
        unsafe {
            let b = _mm256_set1_epi64x(bits as i64);
            let test = _mm256_setr_epi64x(1, 2, 4, 8);
            let cmp = _mm256_cmpeq_epi64(_mm256_and_si256(b, test), test);
            M4(_mm256_castsi256_pd(cmp))
        }
    }
}

impl V4 {
    #[inline(always)]
    pub fn splat(x: f64) -> V4 { unsafe { V4(_mm256_set1_pd(x)) } }
    #[inline(always)]
    pub fn zero() -> V4 { unsafe { V4(_mm256_setzero_pd()) } }
    #[inline(always)]
    pub fn from_array(a: [f64; 4]) -> V4 { unsafe { V4(_mm256_loadu_pd(a.as_ptr())) } }
    #[inline(always)]
    pub fn to_array(self) -> [f64; 4] {
        let mut out = [0.0f64; 4];
        unsafe { _mm256_storeu_pd(out.as_mut_ptr(), self.0); }
        out
    }
    #[inline(always)]
    pub fn from_slice(s: &[f64]) -> V4 { assert!(s.len() >= 4); unsafe { V4(_mm256_loadu_pd(s.as_ptr())) } }
    #[inline(always)]
    pub fn store_slice(self, dst: &mut [f64]) { assert!(dst.len() >= 4); unsafe { _mm256_storeu_pd(dst.as_mut_ptr(), self.0); } }
    #[inline(always)]
    pub fn add(self, o: V4) -> V4 { unsafe { V4(_mm256_add_pd(self.0, o.0)) } }
    #[inline(always)]
    pub fn sub(self, o: V4) -> V4 { unsafe { V4(_mm256_sub_pd(self.0, o.0)) } }
    #[inline(always)]
    pub fn mul(self, o: V4) -> V4 { unsafe { V4(_mm256_mul_pd(self.0, o.0)) } }
    #[inline(always)]
    pub fn div(self, o: V4) -> V4 { unsafe { V4(_mm256_div_pd(self.0, o.0)) } }
    #[inline(always)]
    pub fn sqrt(self) -> V4 { unsafe { V4(_mm256_sqrt_pd(self.0)) } }
    #[inline(always)]
    pub fn rsqrt(self) -> V4 { unsafe { V4(_mm256_div_pd(_mm256_set1_pd(1.0), _mm256_sqrt_pd(self.0))) } }
    #[inline(always)]
    pub fn fmadd(self, b: V4, c: V4) -> V4 { unsafe { V4(_mm256_fmadd_pd(self.0, b.0, c.0)) } }
    #[inline(always)]
    pub fn fmsub(self, b: V4, c: V4) -> V4 { unsafe { V4(_mm256_fmsub_pd(self.0, b.0, c.0)) } }
    #[inline(always)]
    pub fn fnmadd(self, b: V4, c: V4) -> V4 { unsafe { V4(_mm256_fnmadd_pd(self.0, b.0, c.0)) } }
    #[inline(always)]
    pub fn min(self, o: V4) -> V4 { unsafe { V4(_mm256_min_pd(self.0, o.0)) } }
    #[inline(always)]
    pub fn max(self, o: V4) -> V4 { unsafe { V4(_mm256_max_pd(self.0, o.0)) } }
    #[inline(always)]
    pub fn lt(self, o: V4) -> M4 { unsafe { M4(_mm256_cmp_pd::<_CMP_LT_OQ>(self.0, o.0)) } }
    #[inline(always)]
    pub fn gt(self, o: V4) -> M4 { unsafe { M4(_mm256_cmp_pd::<_CMP_GT_OQ>(self.0, o.0)) } }
    #[inline(always)]
    pub fn reduce_sum(self) -> f64 {
        unsafe {
            let s2 = _mm_add_pd(_mm256_castpd256_pd128(self.0), _mm256_extractf128_pd(self.0, 1));
            _mm_cvtsd_f64(_mm_add_sd(s2, _mm_unpackhi_pd(s2, s2)))
        }
    }
    #[inline(always)]
    pub fn reduce4(v0: V4, v1: V4, v2: V4, v3: V4) -> [f64; 4] {
        unsafe {
            let t0 = _mm256_hadd_pd(v0.0, v1.0);
            let t1 = _mm256_hadd_pd(v2.0, v3.0);
            let lo = _mm256_permute2f128_pd::<0x20>(t0, t1);
            let hi = _mm256_permute2f128_pd::<0x31>(t0, t1);
            let s4 = _mm256_add_pd(lo, hi);
            let mut out = [0.0f64; 4];
            _mm256_storeu_pd(out.as_mut_ptr(), s4);
            out
        }
    }
}
'''


def build_with_simd():
    build_dir = os.path.join(ce.WORKDIR, "rattle_simd_build")
    os.makedirs(os.path.join(build_dir, "md", "src"), exist_ok=True)
    os.makedirs(os.path.join(build_dir, "sim", "src"), exist_ok=True)

    def strip_rattle(code: str) -> str:
        code = re.sub(r'#!?\[(targets\([^)]*\)|total(?:\([^)]*\))?|dialect\([^)]*\)|partial)\]\s*\n?', '', code)
        code = re.sub(r'ghost\s*\{[^}]*\}\s*;\s*\n?', '', code)
        code = re.sub(r'ghost\s+[a-zA-Z0-9_]+\s*:\s*\{[^}]*\}\s*,?\s*\n?', '', code)
        code = re.sub(r'ghost\s+gives\s*=\s*\{[^}]*\}\s*;\s*\n?', '', code)
        code = re.sub(r'ensures(?:\s+[a-zA-Z0-9_]+)?\s*\{[^}]*\}\s*\n?', '', code)
        code = re.sub(r'requires(?:\s+[a-zA-Z0-9_]+)?\s*\{[^}]*\}\s*\n?', '', code)
        return code

    # The shim replaces `simd_ops.rt`.
    for fn in sorted(set(os.listdir(os.path.join(ce.RATTLE_MD_ROOT, "md", "src"))) - {"simd_ops.rt"}):
        with open(os.path.join(ce.RATTLE_MD_ROOT, "md", "src", fn)) as f:
            code = strip_rattle(f.read())
        with open(os.path.join(build_dir, "md", "src", fn.replace(".rt", ".rs")), "w") as f:
            f.write(code)

    # The version of `shared.rs` without locks.
    shutil.copy(os.path.join(ce.RATTLE_MD_ROOT, "md", "shim", "shared.rs"), os.path.join(build_dir, "md", "src", "shared.rs"))

    # Write the AVX2 and FMA shim for `simd_ops.rs` on stable rustc.
    with open(os.path.join(build_dir, "md", "src", "simd_ops.rs"), "w") as f:
        f.write(AVX2_SIMD_OPS_SHIM)

    with open(os.path.join(ce.RATTLE_MD_ROOT, "sim", "src", "main.rt")) as f:
        code = strip_rattle(f.read())
    with open(os.path.join(build_dir, "sim", "src", "main.rs"), "w") as f:
        f.write(code)

    lib_out = os.path.join(build_dir, "libmd.rlib")
    test_out = os.path.join(build_dir, "md_test")
    bin_out = os.path.join(build_dir, "md_sim")
    flags = ["--edition=2024", "-C", "opt-level=3", "-C", "codegen-units=1", "-C", "target-cpu=native", "-C", "force-frame-pointers=yes", "-A", "warnings"]

    subprocess.run(["rustc", *flags, "--crate-type=lib", "--crate-name=md",
                    os.path.join(build_dir, "md/src/lib.rs"), "-o", lib_out], check=True)
    subprocess.run(["rustc", *flags, "--test", "--crate-name=md",
                    os.path.join(build_dir, "md/src/lib.rs"), "-o", test_out], check=True)
    subprocess.run(["rustc", *flags, "--extern", f"md={lib_out}",
                    os.path.join(build_dir, "sim/src/main.rs"), "-o", bin_out], check=True)
    return test_out, bin_out


def pinned_run(cmd, cwd=None, env=None):
    return subprocess.run(["taskset", "-c", "0", *cmd], capture_output=True, text=True, check=True, cwd=cwd, env=env)


def bench_rattle_engine(md_sim, state_path, engine, steps, extra_args=None, reps=3):
    times = []
    last_out = ""
    for _ in range(reps):
        cmd = [md_sim, "--comm-every", "0", "--engine", "nlist", "--threads", "1", "--load-state", state_path, "--equil", "0", "--steps", str(steps),
               "--print-every", str(steps), "--engine", engine] + (extra_args or [])
        res = pinned_run(cmd)
        last_out = res.stdout
        m = re.search(r"wall_s=([0-9.eE+-]+)", last_out)
        times.append(float(m.group(1)) * 1000.0)
    de = re.search(r"max\|dE/E0\|=([0-9.eE+-]+)", last_out)
    return statistics.median(times), float(de.group(1)) if de else 0.0, last_out


def bench_lammps_pinned(meta, pos, vel, steps, reps=3):
    lmp_dir = os.path.join(ce.WORKDIR, "lammps_sc4000")
    os.makedirs(lmp_dir, exist_ok=True)
    data_path = os.path.join(lmp_dir, "init.data")
    ce.write_lammps_data(data_path, meta, pos, vel)
    in_path = os.path.join(lmp_dir, "in.lj")
    with open(in_path, "w") as f:
        f.write("\n".join([
            "units lj", "atom_style atomic", "boundary p p p",
            "atom_modify map yes sort 0 0.0",
            f"read_data {data_path}",
            f"pair_style lj/cut {meta['rc']:.17e}",
            f"pair_coeff 1 1 {meta['epsilon']:.17e} {meta['sigma']:.17e} {meta['rc']:.17e}",
            "pair_modify shift yes tail no",
            "neighbor 0.3 bin", "neigh_modify delay 0 every 1 check yes",
            "fix 1 all nve", f"timestep {meta['dt']:.17e}",
            f"thermo {steps}", "thermo_style custom step ke pe etotal temp press",
            "thermo_modify norm no format float %.17g",
            f"run {steps}",
        ]) + "\n")
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    times = []
    de = 0.0
    for _ in range(reps):
        res = pinned_run([ce.LMP_BIN, "-in", in_path, "-log", "none"], cwd=lmp_dir, env=env)
        m = re.search(r"Loop time of ([0-9.eE+-]+) on", res.stdout)
        times.append(float(m.group(1)) * 1000.0)
        es = []
        in_t = False
        for line in res.stdout.splitlines():
            s = line.strip()
            if s.startswith("Step "): in_t = True; continue
            if s.startswith("Loop time"): in_t = False; continue
            if in_t:
                cols = s.split()
                if len(cols) >= 4: es.append(float(cols[3]))
        if len(es) >= 2:
            de = abs(es[-1] - es[0]) / abs(es[0])
    return statistics.median(times), de


def bench_gromacs_pinned(meta, pos, vel, steps, reps=3):
    gmx_dir = os.path.join(ce.WORKDIR, "gromacs_sc4000")
    os.makedirs(gmx_dir, exist_ok=True)
    top, g96, mdp = ce.write_gromacs_inputs(gmx_dir, meta, pos, vel, steps, print_every=steps, save_trr=False, fast_nlist=True)
    tpr = os.path.join(gmx_dir, "topol.tpr")
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    subprocess.run([ce.GMX_BIN, "grompp", "-f", mdp, "-c", g96, "-p", top, "-o", tpr, "-maxwarn", "5"],
                   capture_output=True, text=True, check=True, cwd=gmx_dir, env=env)
    times = []
    for _ in range(reps):
        pinned_run([ce.GMX_BIN, "mdrun", "-s", tpr, "-deffnm", "run", "-nt", "1", "-nb", "cpu", "-pin", "off"],
                   cwd=gmx_dir, env=env)
        with open(os.path.join(gmx_dir, "run.log")) as f:
            txt = f.read()
        m = re.search(r"Time:\s+[0-9.]+\s+([0-9.]+)", txt)
        times.append(float(m.group(1)) * 1000.0)
    en_xvg = os.path.join(gmx_dir, "energy.xvg")
    subprocess.run([ce.GMX_BIN, "energy", "-f", os.path.join(gmx_dir, "run.edr"), "-o", en_xvg],
                   input="Total-Energy\n0\n", capture_output=True, text=True, check=True, cwd=gmx_dir, env=env)
    es = [float(l.split()[1]) for l in open(en_xvg) if l.strip() and not l.startswith(("#", "@"))]
    de = abs(es[-1] - es[0]) / abs(es[0]) if len(es) >= 2 else 0.0
    return statistics.median(times), de


def bench_openmm_pinned(meta, pos, vel, steps, reps=3):
    # Spawn a Python executable on CPU core 0 with `taskset` for OpenMM.
    code = f"""
import sys, time
sys.path.insert(0, {repr(BENCH_DIR)})
import compare_engines as ce
meta, pos, vel, _ = ce.load_state({repr(os.path.join(ce.WORKDIR, 'supercrit_4000.state'))})
res = ce.run_openmm(meta, pos, vel, steps={steps}, print_every={steps}, platform_name='CPU', native_nb=True)
e0 = res['traj'][0][2]; e1 = res['traj'][{steps}][2]
print(f"{{res['wall_s']*1000.0:.6f}} {{abs(e1-e0)/abs(e0):.6e}}")
"""
    times = []
    de = 0.0
    for _ in range(reps):
        res = pinned_run([sys.executable, "-c", code])
        parts = res.stdout.strip().split()
        times.append(float(parts[0]))
        de = float(parts[1])
    return statistics.median(times), de


def main():
    os.makedirs(ce.WORKDIR, exist_ok=True)
    print("=== 1. Building Rattle MD (with SIMD cluster engines) & Running Unit Tests ===")
    test_bin, md_sim = build_with_simd()
    res = subprocess.run([test_bin, "--test-threads=4"], capture_output=True, text=True, check=True)
    print(res.stdout.strip())

    st_path = os.path.join(ce.WORKDIR, "supercrit_4000.state")
    if not os.path.exists(st_path):
        subprocess.run([
            md_sim, "--comm-every", "0", "--engine", "nlist", "--threads", "1", "--cells", "10", "--density", "0.7", "--temp", "2.0", "--dt", "0.005",
            "--equil", "200", "--steps", "0", "--seed", "42", "--dump-state", st_path,
        ], capture_output=True, text=True, check=True)
    meta, pos0, vel0, _ = ce.load_state(st_path)

    steps = 1000
    print(f"\n=== 2. Single P-Core (taskset -c 0, median of 3 runs) Benchmark ===")
    print(f"System: N={meta['N']} supercritical LJ (rho*=0.7, T*=2.0, L={meta['L']:.4f}, rc={meta['rc']}, dt*={meta['dt']}, {steps} NVE steps)\n")

    t_c32, de_c32, out_c32 = bench_rattle_engine(md_sim, st_path, "cluster-f32", steps, ["--skin-outer", "1.15", "--skin-inner", "0.25"])
    t_c64, de_c64, out_c64 = bench_rattle_engine(md_sim, st_path, "cluster-f64", steps, ["--skin-outer", "1.15", "--skin-inner", "0.30"])
    t_nl,  de_nl,  _       = bench_rattle_engine(md_sim, st_path, "nlist", steps, ["--skin", "0.30"], reps=1)
    t_gmx, de_gmx          = bench_gromacs_pinned(meta, pos0, vel0, steps)
    t_lmp, de_lmp          = bench_lammps_pinned(meta, pos0, vel0, steps)
    t_omm, de_omm          = bench_openmm_pinned(meta, pos0, vel0, steps)

    rows = [
        ("Rattle cluster-f32 (4x8 AVX2)*", t_c32, de_c32),
        ("GROMACS 2026.3 (4x8 f32 AVX2)",  t_gmx, de_gmx),
        ("Rattle cluster-f64 (4x4 AVX2)*", t_c64, de_c64),
        ("LAMMPS 2025 (f64 half Verlet)",  t_lmp, de_lmp),
        ("OpenMM 8.6 CPU (f32 SIMD NB)",   t_omm, de_omm),
        ("Rattle nlist (f64 scalar full)*", t_nl, de_nl),
    ]
    rows.sort(key=lambda r: r[1])

    print(f"{'Engine':<34} {'Time (ms)':>10} {'steps/s':>10} {'Matom-st/s':>11} {'vs GROMACS':>11} {'|dE/E0|':>10}")
    print("-" * 92)
    for name, ms, de in rows:
        sps = steps / (ms / 1000.0)
        mas = (meta["N"] * sps) / 1e6
        ratio = t_gmx / ms
        print(f"{name:<34} {ms:>10.2f} {sps:>10.1f} {mas:>11.2f} {ratio:>10.2f}x {de:>10.2e}")

    print("\nCluster stats:")
    for line in (out_c32 + "\n" + out_c64).splitlines():
        if line.startswith("# Cluster"):
            print(" ", line)
    print("\n* Compiled with rustc -O3 -C target-cpu=native + AVX2 simd_ops shim (contracts removed; there is no proof of this program).")


if __name__ == "__main__":
    main()
