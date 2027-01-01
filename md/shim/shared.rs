//! The fast version of `md/src/shared.rt`, without a lock (see there). `ci_check.py` compares the functions of the two versions.

use crate::pme::{F32x8, F64x4};
use std::cell::UnsafeCell;
use std::ops::{Deref, DerefMut};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicUsize, Ordering};

pub struct Shared<T>(UnsafeCell<T>);

// SAFETY: a barrier is between a change of the value and each use by a different thread. The barrier also makes the change visible
// to the other threads. `ci_threads.py` examines this, and the unit tests use the version with a lock.
unsafe impl<T: Send + Sync> Sync for Shared<T> {}

impl<T> Shared<T> {
    pub fn new(value: T) -> Shared<T> {
        Shared(UnsafeCell::new(value))
    }

    #[inline(always)]
    pub fn read(&self) -> &T {
        // SAFETY: no thread changes the value in this part of the step.
        unsafe { &*self.0.get() }
    }

    #[inline(always)]
    pub fn write(&self) -> Writer<'_, T> {
        // SAFETY: only this thread uses the value in this part of the step.
        Writer(unsafe { &mut *self.0.get() })
    }
}

/// A shared vector whose disjoint parts can change in parallel without locks.
pub struct SharedBuf<T> {
    vec: UnsafeCell<Vec<T>>,
    base: AtomicPtr<T>,
    len: AtomicUsize,
}

// SAFETY: a barrier separates writes from reads, and parallel `with_slice_mut` calls use disjoint ranges.
unsafe impl<T: Send + Sync> Sync for SharedBuf<T> {}
unsafe impl<T: Send> Send for SharedBuf<T> {}

impl<T> SharedBuf<T> {
    #[inline(always)]
    pub fn from_vec(mut value: Vec<T>) -> SharedBuf<T> {
        let base = value.as_mut_ptr();
        let len = value.len();
        SharedBuf {
            vec: UnsafeCell::new(value),
            base: AtomicPtr::new(base),
            len: AtomicUsize::new(len),
        }
    }

    #[inline(always)]
    pub fn swap_vec(&self, other: &mut Vec<T>) {
        self.with_vec_mut(|v| core::mem::swap(v, other));
    }

    #[inline(always)]
    pub fn with_slice(&self, work: impl FnOnce(&[T])) {
        // SAFETY: no thread changes the buffer in this part of the step.
        let slice = unsafe {
            core::slice::from_raw_parts(
                self.base.load(Ordering::Relaxed),
                self.len.load(Ordering::Relaxed),
            )
        };
        work(slice);
    }

    #[inline(always)]
    pub fn with_slice_mut(&self, lo: usize, hi: usize, work: impl FnOnce(&mut [T])) {
        assert!(lo <= hi && hi <= self.len.load(Ordering::Relaxed));
        // SAFETY: each thread writes to a disjoint range `lo..hi` of the vector.
        let slice = unsafe {
            core::slice::from_raw_parts_mut(self.base.load(Ordering::Relaxed).add(lo), hi - lo)
        };
        work(slice);
    }

    #[inline(always)]
    pub fn with_vec_mut(&self, work: impl FnOnce(&mut Vec<T>)) {
        // SAFETY: only this thread uses the buffer in this part of the step.
        let v = unsafe { &mut *self.vec.get() };
        work(v);
        self.base.store(v.as_mut_ptr(), Ordering::Relaxed);
        self.len.store(v.len(), Ordering::Relaxed);
    }
}

impl<T: Copy> SharedBuf<T> {
    #[inline(always)]
    pub fn resize_buf(&self, len: usize, value: T) {
        self.with_vec_mut(|v| v.resize(len, value));
    }
}

impl SharedBuf<F32x8> {
    #[inline(always)]
    pub fn lane(&self, s: usize) -> f32 {
        assert!(s / 8 < self.len.load(Ordering::Relaxed));
        // SAFETY: `F32x8` is `[f32; 8]` in memory, and the slot is in the vector. No thread changes the value in this part of the step, or
        // only this thread uses it. There is no reference to the vector at this time.
        unsafe { self.base.load(Ordering::Relaxed).cast::<f32>().add(s).read() }
    }

    #[inline(always)]
    pub fn set_lane(&self, s: usize, value: f32) {
        assert!(s / 8 < self.len.load(Ordering::Relaxed));
        // SAFETY: as in `lane`. Only this thread uses the value in this part of the step.
        unsafe { self.base.load(Ordering::Relaxed).cast::<f32>().add(s).write(value) }
    }
}

impl SharedBuf<F64x4> {
    #[inline(always)]
    pub fn lane(&self, s: usize) -> f64 {
        assert!(s / 4 < self.len.load(Ordering::Relaxed));
        // SAFETY: `F64x4` is `[f64; 4]` in memory, and the slot is in the vector. No thread changes the value in this part of the step, or
        // only this thread uses it. There is no reference to the vector at this time.
        unsafe { self.base.load(Ordering::Relaxed).cast::<f64>().add(s).read() }
    }

    #[inline(always)]
    pub fn set_lane(&self, s: usize, value: f64) {
        assert!(s / 4 < self.len.load(Ordering::Relaxed));
        // SAFETY: as in `lane`. Only this thread uses the value in this part of the step.
        unsafe { self.base.load(Ordering::Relaxed).cast::<f64>().add(s).write(value) }
    }
}

/// The access of the thread that changes the value.
pub struct Writer<'a, T>(&'a mut T);

impl<T> Deref for Writer<'_, T> {
    type Target = T;

    #[inline(always)]
    fn deref(&self) -> &T {
        self.0
    }
}

impl<T> DerefMut for Writer<'_, T> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut T {
        self.0
    }
}

static PIN: AtomicBool = AtomicBool::new(false);
/// The CPUs that the program can use, from its start.
static CPUS: OnceLock<Vec<usize>> = OnceLock::new();
/// The number of 64-bit values in a set of CPUs (1024 CPUs).
const WORDS: usize = 16;

unsafe extern "C" {
    fn sched_getaffinity(pid: i32, size: usize, mask: *mut u64) -> i32;
    fn sched_setaffinity(pid: i32, size: usize, mask: *const u64) -> i32;
}

/// With `true`, the thread `tid` of each parallel step stays on the CPU `tid` of those that the program can use. If two threads are
/// on one CPU, all other threads must wait for them.
pub fn pin_threads(on: bool) {
    CPUS.get_or_init(|| {
        let mut mask = [0u64; WORDS];
        // SAFETY: the function writes `8 * WORDS` bytes or less.
        let result = unsafe { sched_getaffinity(0, 8 * WORDS, mask.as_mut_ptr()) };
        let all = 0..if result < 0 { 0 } else { 64 * WORDS };
        all.filter(|&c| mask[c / 64] >> (c % 64) & 1 == 1).collect()
    });
    PIN.store(on, Ordering::Relaxed);
}

fn use_cpus(cpus: &[usize]) {
    let mut mask = [0u64; WORDS];
    cpus.iter().for_each(|c| mask[c / 64] |= 1 << (c % 64));
    // SAFETY: the function reads `8 * WORDS` bytes. If it gives an error, the thread stays on its CPUs.
    unsafe { sched_setaffinity(0, 8 * WORDS, mask.as_ptr()) };
}

/// The thread that makes this value stays on its CPU until the end of the life of this value.
pub struct Pinned(bool);

impl Pinned {
    pub fn new(tid: usize) -> Pinned {
        let cpus = CPUS.get().map_or(&[][..], |c| c);
        let on = PIN.load(Ordering::Relaxed) && tid < cpus.len();
        if on {
            use_cpus(&cpus[tid..=tid]);
        }
        Pinned(on)
    }
}

impl Drop for Pinned {
    fn drop(&mut self) {
        // New threads get the CPUs of the thread that starts them. Thus the first thread must get all CPUs again.
        if self.0 {
            use_cpus(CPUS.get().map_or(&[][..], |c| c));
        }
    }
}

/// Does the part `tid` of a parallel step. `ci_threads.py` finds the name of this function in the reports of `ThreadSanitizer`.
#[inline(never)]
pub fn run_thread(work: &(dyn Fn(usize) + Sync), tid: usize) {
    let _pin = Pinned::new(tid);
    work(tid)
}
