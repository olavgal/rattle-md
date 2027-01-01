//! This test compares each operation of a `simd_ops` module with a scalar reference.
//!
//! `scripts/ci_check.py --check trust` compiles this file two times: with the AVX2 and FMA shim, and with the
//! portable `md/src/simd_ops.rt`. The reference uses arrays and `mul_add` from the standard library.
//! Each call has the form `V8::name(...)`, because the script examines that the test calls each public method.

#![cfg_attr(portable, feature(portable_simd))]
#![allow(dead_code)]

#[path = "simd_ops.rs"]
mod simd_ops;

use simd_ops::{F4, M4, M8, V4, V8};
use std::panic::catch_unwind;

/// In the shim, `rcp` and `rsqrt` use a hardware estimate and one Newton step. They do not give the correctly rounded value.
/// The relative error of the estimate is at most `e = 1.5 * 2^-12`. After the Newton step it is `e^2` for `rcp` and
/// `1.5 * e^2` for `rsqrt`, which are 2.3 and 3.4 ULP. The rounding of the step adds a maximum of 1.5 ULP.
const RCP_ULP: u64 = 3;
const RSQRT_ULP: u64 = 4;
/// The largest relative error of `rsqrt_estimate`: `e`, and a small margin for the calculation of the error.
const ESTIMATE: f64 = 1.5001 / 4096.0;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

macro_rules! lane_tests {
    ($module:ident, $t:ident, $bits:ident, $sig:ident) => {
        mod $module {
            use super::Rng;

            pub const SPECIAL: [$t; 22] = [
                0.0,
                -0.0,
                1.0,
                -1.0,
                0.5,
                -0.5,
                1.5,
                -2.5,
                3.0,
                1.0e-3,
                -7.25e4,
                1.0 + $t::EPSILON,
                1.0 - $t::EPSILON,
                $t::MIN_POSITIVE,
                -$t::MIN_POSITIVE,
                $t::from_bits(1),
                $t::MAX,
                $t::MIN,
                $t::INFINITY,
                $t::NEG_INFINITY,
                $t::NAN,
                1.0e7,
            ];

            /// Three kinds of values: special values, values of the size that the engines use, and all bit patterns.
            pub fn value(rng: &mut Rng) -> $t {
                let r = rng.next();
                match r % 4 {
                    0 => SPECIAL[(r >> 8) as usize % SPECIAL.len()],
                    1 | 2 => normal(rng),
                    _ => $t::from_bits(rng.next() as $bits),
                }
            }

            /// A value with a sign, with a size between 2^-20 and 2^20.
            pub fn normal(rng: &mut Rng) -> $t {
                let r = rng.next();
                let e = ((r >> 8) % 41) as i32 - 20;
                let s = if r & 1 == 0 { 1.0 } else { -1.0 };
                let m = 1.0 + (rng.next() >> 12) as f64 / (1u64 << 52) as f64;
                (s * m * 2f64.powi(e)) as $t
            }

            pub fn array<const N: usize>(rng: &mut Rng, f: fn(&mut Rng) -> $t) -> [$t; N] {
                std::array::from_fn(|_| f(rng))
            }

            /// Equal bits. All NaN values are the same value here.
            pub fn same(a: $t, b: $t) -> bool {
                a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
            }

            pub fn exact<const N: usize>(op: &str, got: [$t; N], want: [$t; N]) {
                for i in 0..N {
                    assert!(same(got[i], want[i]), "{op}, lane {i}: {:e} is not {:e}", got[i], want[i]);
                }
            }

            pub fn ulp(a: $t, b: $t) -> u64 {
                if a == b {
                    return 0;
                }
                if a.is_nan() || b.is_nan() || a.is_sign_negative() != b.is_sign_negative() {
                    return u64::MAX;
                }
                a.to_bits().abs_diff(b.to_bits()) as u64
            }

            /// IEEE does not give the result for a NaN or for zeros with different signs. Then each operand is correct.
            pub fn least_or_greatest<const N: usize>(op: &str, got: [$t; N], a: [$t; N], b: [$t; N], least: bool) {
                for i in 0..N {
                    let ok = if a[i].is_nan() || b[i].is_nan() || a[i] == b[i] {
                        same(got[i], a[i]) || same(got[i], b[i])
                    } else {
                        same(got[i], if (a[i] < b[i]) == least { a[i] } else { b[i] })
                    };
                    assert!(ok, "{op}, lane {i}: {:e} from {:e} and {:e}", got[i], a[i], b[i]);
                }
            }

            /// The sequence of the additions is free. Thus the limit is the usual one for a sum of `N` values.
            pub fn sum<const N: usize>(op: &str, got: $t, v: [$t; N]) {
                let want: f64 = v.iter().map(|x| *x as f64).sum();
                let size: f64 = v.iter().map(|x| x.abs() as f64).sum();
                let limit = N as f64 * $t::EPSILON as f64 * size;
                assert!((got as f64 - want).abs() <= limit, "{op}: {got:e} is not {want:e}");
            }

            /// Small whole numbers have an accurate sum in each sequence. Each lane has a different power of two.
            pub fn whole<const N: usize>(first: usize) -> [$t; N] {
                std::array::from_fn(|i| (1u32 << ((first + i) % 20)) as $t)
            }
        }
    };
}

lane_tests!(single, f32, u32, i32);
lane_tests!(double, f64, u64, i64);

fn zip<T: Copy, const N: usize>(a: [T; N], b: [T; N], f: impl Fn(T, T) -> T) -> [T; N] {
    std::array::from_fn(|i| f(a[i], b[i]))
}

fn zip3<T: Copy, const N: usize>(a: [T; N], b: [T; N], c: [T; N], f: impl Fn(T, T, T) -> T) -> [T; N] {
    std::array::from_fn(|i| f(a[i], b[i], c[i]))
}

fn bits<T: Copy, const N: usize>(a: [T; N], b: [T; N], f: impl Fn(T, T) -> bool) -> u32 {
    (0..N).map(|i| (f(a[i], b[i]) as u32) << i).sum()
}

fn test_v8(rng: &mut Rng) {
    use single::*;
    let (a, b, c): ([f32; 8], [f32; 8], [f32; 8]) = (array(rng, value), array(rng, value), array(rng, value));
    let (va, vb, vc) = (V8::from_array(a), V8::from_array(b), V8::from_array(c));
    let out = V8::to_array;
    exact("V8::from_array", out(va), a);
    exact("V8::splat", out(V8::splat(a[0])), [a[0]; 8]);
    exact("V8::zero", out(V8::zero()), [0.0; 8]);
    exact("V8::add", out(V8::add(va, vb)), zip(a, b, |x, y| x + y));
    exact("V8::sub", out(V8::sub(va, vb)), zip(a, b, |x, y| x - y));
    exact("V8::mul", out(V8::mul(va, vb)), zip(a, b, |x, y| x * y));
    exact("V8::fmadd", out(V8::fmadd(va, vb, vc)), zip3(a, b, c, |x, y, z| x.mul_add(y, z)));
    exact("V8::fmsub", out(V8::fmsub(va, vb, vc)), zip3(a, b, c, |x, y, z| x.mul_add(y, -z)));
    exact("V8::fnmadd", out(V8::fnmadd(va, vb, vc)), zip3(a, b, c, |x, y, z| (-x).mul_add(y, z)));
    exact("V8::floor", out(V8::floor(va)), a.map(f32::floor));
    least_or_greatest("V8::min", out(V8::min(va, vb)), a, b, true);
    least_or_greatest("V8::max", out(V8::max(va, vb)), a, b, false);

    let (lt, gt) = (bits(a, b, |x, y| x < y), bits(a, b, |x, y| x > y));
    assert_eq!(M8::to_bitmask(V8::lt(va, vb)), lt, "V8::lt");
    assert_eq!(M8::to_bitmask(V8::gt(va, vb)), gt, "V8::gt");
    assert_eq!(M8::any(V8::lt(va, vb)), lt != 0, "M8::any");
    let m = rng.next() as u8;
    let mask = M8::from_u8(m);
    let on = |i: usize| m >> i & 1 == 1;
    assert_eq!(M8::to_bitmask(mask), m as u32, "M8::from_u8");
    assert_eq!(M8::to_bitmask(M8::and(mask, V8::lt(va, vb))), m as u32 & lt, "M8::and");
    exact("M8::select", out(M8::select(mask, va, vb)), std::array::from_fn(|i| if on(i) { a[i] } else { b[i] }));
    exact("M8::mask_zero", out(M8::mask_zero(mask, va)), std::array::from_fn(|i| if on(i) { a[i] } else { 0.0 }));

    macro_rules! rotate {
        ($($k:literal)*) => {$(
            exact("V8::rotate_left", out(V8::rotate_left::<$k>(va)), std::array::from_fn(|i| a[(i + $k) % 8]));
            exact("V8::rotate_right", out(V8::rotate_right::<$k>(va)), std::array::from_fn(|i| a[(i + 8 - $k) % 8]));
        )*};
    }
    rotate!(0 1 2 3 4 5 6 7);

    let rows: [[f32; 8]; 8] = std::array::from_fn(|_| array(rng, value));
    let columns = V8::transpose8(rows.map(V8::from_array));
    for (j, column) in columns.into_iter().enumerate() {
        exact("V8::transpose8", out(column), std::array::from_fn(|i| rows[i][j]));
    }

    let mut s = array::<11>(rng, value);
    exact("V8::from_slice", out(V8::from_slice(&s[2..])), std::array::from_fn(|i| s[i + 2]));
    let mut want = s;
    want[1..9].copy_from_slice(&a);
    V8::store_slice(va, &mut s[1..]);
    exact("V8::store_slice", s, want);
    // `pick` uses only the last 3 bits of the index, also if the lane is not a number.
    exact("V8::pick", out(V8::pick(&a, vb)), b.map(|x| a[(x.to_bits() & 7) as usize]));

    let n: [[f32; 8]; 4] = std::array::from_fn(|_| array(rng, normal));
    let w: [[f32; 8]; 4] = std::array::from_fn(|k| whole(3 * k));
    let sums = V8::reduce4(V8::from_array(n[0]), V8::from_array(n[1]), V8::from_array(n[2]), V8::from_array(n[3]));
    let wholes = V8::reduce4(V8::from_array(w[0]), V8::from_array(w[1]), V8::from_array(w[2]), V8::from_array(w[3]));
    for k in 0..4 {
        sum("V8::reduce_sum", V8::reduce_sum(V8::from_array(n[k])), n[k]);
        sum("V8::reduce4", sums[k], n[k]);
        assert_eq!(V8::reduce_sum(V8::from_array(w[k])), w[k].iter().sum::<f32>(), "V8::reduce_sum");
        assert_eq!(wholes[k], w[k].iter().sum::<f32>(), "V8::reduce4");
    }
}

/// `rcp` and `rsqrt` for all values from 1 to 4: all significands, with an even and with an odd exponent.
/// Other exponents only change the scale of the result. Some values with other exponents are also in the test.
fn test_estimates(rng: &mut Rng) -> [u64; 2] {
    use single::*;
    let mut worst = [0; 2];
    let mut examine = |x: [f32; 8]| {
        let r = V8::to_array(V8::rcp(V8::from_array(x)));
        let q = V8::to_array(V8::rsqrt(V8::from_array(x)));
        let estimate = V8::to_array(V8::rsqrt_estimate(V8::from_array(x)));
        for i in 0..8 {
            let e = [ulp(r[i], 1.0 / x[i]), ulp(q[i], (1.0 / (x[i] as f64).sqrt()) as f32)];
            assert!(e[0] <= RCP_ULP, "V8::rcp({:e}): {:e}, {} ULP", x[i], r[i], e[0]);
            assert!(e[1] <= RSQRT_ULP, "V8::rsqrt({:e}): {:e}, {} ULP", x[i], q[i], e[1]);
            assert!((estimate[i] as f64 * (x[i] as f64).sqrt() - 1.0).abs() <= ESTIMATE, "V8::rsqrt_estimate({:e}): {:e}", x[i], estimate[i]);
            worst = [worst[0].max(e[0]), worst[1].max(e[1])];
        }
    };
    for first in (1f32.to_bits()..4f32.to_bits()).step_by(8) {
        examine(std::array::from_fn(|i| f32::from_bits(first + i as u32)));
    }
    for _ in 0..200_000 {
        examine(array(rng, normal).map(f32::abs));
    }
    // At zero, the shim gives a NaN and the portable module gives an infinite value. The engines remove these lanes with a mask.
    assert!(V8::to_array(V8::rcp(V8::zero())).iter().all(|x| !x.is_finite()), "V8::rcp(0)");
    assert!(V8::to_array(V8::rsqrt(V8::zero())).iter().all(|x| !x.is_finite()), "V8::rsqrt(0)");
    worst
}

fn test_f4(rng: &mut Rng) {
    use single::*;
    let (a, b, c): ([f32; 4], [f32; 4], [f32; 4]) = (array(rng, value), array(rng, value), array(rng, value));
    let (va, vb, vc) = (F4::from_array(a), F4::from_array(b), F4::from_array(c));
    let out = |v: F4| {
        let mut r = [0.0; 4];
        F4::store_slice(v, &mut r);
        r
    };
    exact("F4::from_array", out(va), a);
    exact("F4::splat", out(F4::splat(a[0])), [a[0]; 4]);
    exact("F4::zero", out(F4::zero()), [0.0; 4]);
    exact("F4::mul", out(F4::mul(va, vb)), zip(a, b, |x, y| x * y));
    exact("F4::fmadd", out(F4::fmadd(va, vb, vc)), zip3(a, b, c, |x, y, z| x.mul_add(y, z)));
    let mut s = array::<7>(rng, value);
    exact("F4::from_slice", out(F4::from_slice(&s[2..])), std::array::from_fn(|i| s[i + 2]));
    let mut want = s;
    want[1..5].copy_from_slice(&a);
    F4::store_slice(va, &mut s[1..]);
    exact("F4::store_slice", s, want);
    let n: [f32; 4] = array(rng, normal);
    sum("F4::reduce_sum", F4::reduce_sum(F4::from_array(n)), n);
    assert_eq!(F4::reduce_sum(F4::from_array(whole(2))), whole::<4>(2).iter().sum::<f32>(), "F4::reduce_sum");
}

fn test_v4(rng: &mut Rng) {
    use double::*;
    let (a, b, c): ([f64; 4], [f64; 4], [f64; 4]) = (array(rng, value), array(rng, value), array(rng, value));
    let (va, vb, vc) = (V4::from_array(a), V4::from_array(b), V4::from_array(c));
    let out = V4::to_array;
    exact("V4::from_array", out(va), a);
    exact("V4::splat", out(V4::splat(a[0])), [a[0]; 4]);
    exact("V4::zero", out(V4::zero()), [0.0; 4]);
    exact("V4::add", out(V4::add(va, vb)), zip(a, b, |x, y| x + y));
    exact("V4::sub", out(V4::sub(va, vb)), zip(a, b, |x, y| x - y));
    exact("V4::mul", out(V4::mul(va, vb)), zip(a, b, |x, y| x * y));
    exact("V4::div", out(V4::div(va, vb)), zip(a, b, |x, y| x / y));
    exact("V4::sqrt", out(V4::sqrt(va)), a.map(f64::sqrt));
    exact("V4::rsqrt", out(V4::rsqrt(va)), a.map(|x| 1.0 / x.sqrt()));
    exact("V4::fmadd", out(V4::fmadd(va, vb, vc)), zip3(a, b, c, |x, y, z| x.mul_add(y, z)));
    exact("V4::fmsub", out(V4::fmsub(va, vb, vc)), zip3(a, b, c, |x, y, z| x.mul_add(y, -z)));
    exact("V4::fnmadd", out(V4::fnmadd(va, vb, vc)), zip3(a, b, c, |x, y, z| (-x).mul_add(y, z)));
    least_or_greatest("V4::min", out(V4::min(va, vb)), a, b, true);
    least_or_greatest("V4::max", out(V4::max(va, vb)), a, b, false);

    let (lt, gt) = (bits(a, b, |x, y| x < y), bits(a, b, |x, y| x > y));
    assert_eq!(M4::to_bitmask(V4::lt(va, vb)), lt, "V4::lt");
    assert_eq!(M4::to_bitmask(V4::gt(va, vb)), gt, "V4::gt");
    assert_eq!(M4::any(V4::lt(va, vb)), lt != 0, "M4::any");
    let m = rng.next() as u8;
    let mask = M4::from_u8(m);
    assert_eq!(M4::to_bitmask(mask), m as u32 & 15, "M4::from_u8");
    assert_eq!(M4::to_bitmask(M4::and(mask, V4::lt(va, vb))), m as u32 & lt, "M4::and");
    let kept = std::array::from_fn(|i| if m >> i & 1 == 1 { a[i] } else { 0.0 });
    exact("M4::mask_zero", out(M4::mask_zero(mask, va)), kept);

    let mut s = array::<7>(rng, value);
    exact("V4::from_slice", out(V4::from_slice(&s[2..])), std::array::from_fn(|i| s[i + 2]));
    let mut want = s;
    want[1..5].copy_from_slice(&a);
    V4::store_slice(va, &mut s[1..]);
    exact("V4::store_slice", s, want);

    let n: [[f64; 4]; 4] = std::array::from_fn(|_| array(rng, normal));
    let w: [[f64; 4]; 4] = std::array::from_fn(|k| whole(3 * k));
    let sums = V4::reduce4(V4::from_array(n[0]), V4::from_array(n[1]), V4::from_array(n[2]), V4::from_array(n[3]));
    let wholes = V4::reduce4(V4::from_array(w[0]), V4::from_array(w[1]), V4::from_array(w[2]), V4::from_array(w[3]));
    for k in 0..4 {
        sum("V4::reduce_sum", V4::reduce_sum(V4::from_array(n[k])), n[k]);
        sum("V4::reduce4", sums[k], n[k]);
        assert_eq!(V4::reduce_sum(V4::from_array(w[k])), w[k].iter().sum::<f64>(), "V4::reduce_sum");
        assert_eq!(wholes[k], w[k].iter().sum::<f64>(), "V4::reduce4");
    }
}

/// A slice that is too short must stop the program. Without this check, the shim reads or writes other memory.
fn test_short_slices() {
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let stopped = [
        ("V8::from_slice", catch_unwind(|| V8::to_array(V8::from_slice(&[1.0; 7]))).is_err()),
        ("V8::store_slice", catch_unwind(|| V8::store_slice(V8::zero(), &mut [1.0; 7])).is_err()),
        ("V4::from_slice", catch_unwind(|| V4::to_array(V4::from_slice(&[1.0; 3]))).is_err()),
        ("V4::store_slice", catch_unwind(|| V4::store_slice(V4::zero(), &mut [1.0; 3])).is_err()),
        ("F4::from_slice", catch_unwind(|| F4::reduce_sum(F4::from_slice(&[1.0; 3]))).is_err()),
        ("F4::store_slice", catch_unwind(|| F4::store_slice(F4::zero(), &mut [1.0; 3])).is_err()),
    ];
    std::panic::set_hook(hook);
    for (op, stopped) in stopped {
        assert!(stopped, "{op} accepts a slice that is too short");
    }
}

fn main() {
    let mut rng = Rng(7);
    test_short_slices();
    for _ in 0..200_000 {
        test_v8(&mut rng);
        test_f4(&mut rng);
        test_v4(&mut rng);
    }
    let worst = test_estimates(&mut rng);
    println!("200000 rounds; largest difference: rcp {} ULP, rsqrt {} ULP", worst[0], worst[1]);
}
