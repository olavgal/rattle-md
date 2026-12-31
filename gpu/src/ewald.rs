//! A polynomial for the short-range part of the Ewald force on the GPU.
//!
//! The force between two charges is `q q (1 / r^3 - alpha^3 f(z)) dr`, with `z = (alpha r)^2`. The shaders
//! calculate a polynomial for `f(z)`, which is faster than the function `P5 / Q5` of `md/src/pme.rt`.

/// The largest `n` of `x^n` in the polynomial of the shaders.
pub const MAX_DEGREE: usize = 14;
/// The largest permitted error of the force, in units of `q q alpha^2`. That of `P5 / Q5` is `7e-7`.
const MAX_ERROR: f64 = 2.5e-7;

/// The function `f(z) = (erf(s) - 2 s exp(-z) / sqrt(pi)) / s^3` with `s = sqrt(z)`. It is the sum of `z^k / (1.5 * 2.5 * ... (k + 1.5))` for all `k`, multiplied by `2 exp(-z) / sqrt(pi)`.
pub fn exact(z: f64) -> f64 {
    let mut term = 1.0 / 1.5;
    let mut sum = term;
    let mut k = 1.5;
    while term > 1e-17 * sum {
        k += 1.0;
        term *= z / k;
        sum += term;
    }
    std::f64::consts::FRAC_2_SQRT_PI * (-z).exp() * sum
}

/// Calculates the polynomial with `f32` values, as the shaders do.
fn value(c: &[f32], x: f32) -> f32 {
    c.iter().rev().fold(0.0, |y, &a| y.mul_add(x, a))
}

/// The coefficients of `f(z)` as a polynomial in `x = 2 z / z_max - 1` for `z` from 0 to `z_max = (alpha r_c)^2`. `c.len()` is as
/// small as possible for `MAX_ERROR`. The result is `None` if `MAX_DEGREE` is too small. The shaders then use `P5 / Q5`.
pub fn fit(alpha: f64, cutoff: f64) -> Option<Vec<f32>> {
    const NODES: usize = 64;
    let z_max = (alpha * cutoff).powi(2);
    let angle = |j: usize| std::f64::consts::PI * (j as f64 + 0.5) / NODES as f64;
    // The coefficients of `T_k(x)`.
    let cheb: Vec<f64> = (0..=MAX_DEGREE)
        .map(|k| {
            let sum: f64 = (0..NODES)
                .map(|j| exact(0.5 * z_max * (angle(j).cos() + 1.0)) * (k as f64 * angle(j)).cos())
                .sum();
            sum * if k == 0 { 1.0 } else { 2.0 } / NODES as f64
        })
        .collect();
    (6..=MAX_DEGREE).find_map(|degree| {
        // The sum of `cheb[k] * T_k(x)` as a polynomial in `x`, with `T_(k + 1) = 2 x T_k - T_(k - 1)`.
        let mut c = vec![0.0; degree + 1];
        let (mut now, mut next) = (vec![0.0; degree + 2], vec![0.0; degree + 2]);
        now[0] = 1.0;
        next[1] = 1.0;
        for &a in &cheb[..=degree] {
            c.iter_mut().zip(&now).for_each(|(s, t)| *s += a * t);
            let mut after: Vec<f64> = now.iter().map(|t| -t).collect();
            (1..degree + 2).for_each(|n| after[n] += 2.0 * next[n - 1]);
            now = std::mem::replace(&mut next, after);
        }
        let c: Vec<f32> = c.iter().map(|&a| a as f32).collect();
        // The error at 4000 distances. The distance between two atoms is always larger than `0.1 r_c`.
        let precise = (0..=4000).all(|i| {
            let r = 0.1 + 0.9 * i as f64 / 4000.0;
            let x = (2.0 * r * r - 1.0) as f32;
            let error = value(&c, x) as f64 - exact(r * r * z_max);
            (error * r * z_max.sqrt()).abs() < MAX_ERROR
        });
        precise.then_some(c)
    })
}
