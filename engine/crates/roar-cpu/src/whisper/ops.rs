//! Whisper-specific CPU kernels: exact-erf GELU, LayerNorm (`eps=1e-5`), and Conv1d stem.

use std::f64::consts::FRAC_1_SQRT_2;

use crate::kernels;
use crate::pool::CpuPool;

/// Whisper LayerNorm epsilon (matches `conformer::kLayerNormEps`).
pub const LAYER_NORM_EPS: f32 = 1.0e-5;

/// Pure-Rust `erf(x)` accurate to `< 1.5e-7` (Abramowitz & Stegun 7.1.26 in f64).
#[inline]
pub fn erf_f64(x: f64) -> f64 {
    if !x.is_finite() {
        return if x.is_nan() {
            f64::NAN
        } else if x.is_sign_positive() {
            1.0
        } else {
            -1.0
        };
    }
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    if ax > 6.0 {
        return sign;
    }
    // A&S 7.1.26: |err| <= 1.5e-7 across all real x
    const A1: f64 = 0.254_829_592;
    const A2: f64 = -0.284_496_736;
    const A3: f64 = 1.421_413_741;
    const A4: f64 = -1.453_152_027;
    const A5: f64 = 1.061_405_429;
    const P: f64 = 0.327_591_1;
    let t = 1.0 / (1.0 + P * ax);
    let poly = ((((A5 * t + A4) * t + A3) * t + A2) * t + A1) * t;
    let y = 1.0 - poly * (-ax * ax).exp();
    sign * y
}

/// Exact-erf GELU: `0.5 * x * (1 + erf(x / sqrt(2)))`.
/// Matches HF Whisper and `ggml_gelu_erf`.
#[inline]
pub fn gelu_erf_f32(x: f32) -> f32 {
    let xd = f64::from(x);
    (0.5 * xd * (1.0 + erf_f64(xd * FRAC_1_SQRT_2))) as f32
}

/// Apply exact-erf GELU in place over `x`.
#[inline]
pub fn gelu_erf_inplace(pool: &CpuPool, x: &mut [f32]) {
    kernels::gelu_erf_inplace_par(pool, x);
}

/// Row-wise LayerNorm with affine weight & bias (`eps = 1e-5` for Whisper).
/// `x` and `out` are `[rows, dim]` row-major. Accumulates mean/var in `f64`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn layer_norm_rows(
    pool: &CpuPool,
    x: &[f32],
    weight: &[f32],
    bias: &[f32],
    eps: f32,
    rows: usize,
    dim: usize,
    out: &mut [f32],
) {
    kernels::layer_norm_rows_par(pool, x, weight, bias, eps, rows, dim, out);
}

/// Fused residual add + row-wise LayerNorm: updates `x[i] += residual[i]` and writes
/// `out = LN(x) * weight + bias`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn add_layer_norm_rows(
    pool: &CpuPool,
    x: &mut [f32],
    residual: &[f32],
    weight: &[f32],
    bias: &[f32],
    eps: f32,
    rows: usize,
    dim: usize,
    out: &mut [f32],
) {
    kernels::add_scaled_layer_norm_rows_par(pool, x, residual, 1.0, weight, bias, eps, rows, dim, out);
}

/// Element-wise residual addition: `dst[i] += src[i]`.
#[inline]
pub fn add_inplace(dst: &mut [f32], src: &[f32]) {
    let n = dst.len().min(src.len());
    kernels::add_scaled_inplace(&mut dst[..n], &src[..n], 1.0);
}

/// Add a `[dim]` bias to each row of a `[rows, dim]` matrix in place.
#[inline]
pub fn add_bias_rows_inplace(x: &mut [f32], bias: &[f32], rows: usize, dim: usize) {
    for r in 0..rows {
        let row = &mut x[r * dim..(r + 1) * dim];
        for (dst, &b) in row.iter_mut().zip(bias.iter()) {
            *dst += b;
        }
    }
}

/// Conv1d via tiled `im2col` + `kernels::linear_f32` (reuses AVX2+FMA+threads).
///
/// - `input`: channel-first `[c_in, t_in]` row-major.
/// - `weight`: GGML `[k, c_in, c_out]` stored flat as `[c_out, c_in, k]`.
/// - `bias`: `[c_out]`.
/// - `out`: time-first `[t_out, c_out]` row-major, where
///   `t_out = (t_in + 2 * pad - k) / stride + 1`.
#[allow(clippy::too_many_arguments)]
pub fn conv1d_cf_to_tf(
    pool: &CpuPool,
    input: &[f32],
    c_in: usize,
    t_in: usize,
    weight: &[f32],
    bias: &[f32],
    c_out: usize,
    k: usize,
    stride: usize,
    pad: usize,
    im2col_buf: &mut Vec<f32>,
    out: &mut [f32],
) {
    let t_out = (t_in + 2 * pad - k) / stride + 1;
    let k_in = c_in * k;
    assert!(input.len() >= c_in * t_in);
    assert!(weight.len() >= c_out * k_in);
    assert!(bias.len() >= c_out);
    assert!(out.len() >= t_out * c_out);

    // Tile across time so the im2col scratch stays cache-friendly.
    let tile_t = (4 * 1024 * 1024 / (k_in.max(1) * 4)).min(t_out).max(1);
    im2col_buf.resize(tile_t * k_in, 0.0);

    let mut t0 = 0usize;
    while t0 < t_out {
        let tb = (t_out - t0).min(tile_t);
        let col = &mut im2col_buf[..tb * k_in];
        let col_ptr = col.as_mut_ptr() as usize;
        let inp_ptr = input.as_ptr() as usize;

        pool.parallel_for(tb, 8, |s, e| {
            let inp = unsafe { std::slice::from_raw_parts(inp_ptr as *const f32, c_in * t_in) };
            for ti_local in s..e {
                let to = t0 + ti_local;
                let base_t = (to * stride) as isize - pad as isize;
                let dst = unsafe {
                    std::slice::from_raw_parts_mut((col_ptr as *mut f32).add(ti_local * k_in), k_in)
                };
                if base_t >= 0 && (base_t as usize) + k <= t_in {
                    let bt = base_t as usize;
                    for ic in 0..c_in {
                        let src_row = &inp[ic * t_in + bt..ic * t_in + bt + k];
                        let dst_off = ic * k;
                        dst[dst_off..dst_off + k].copy_from_slice(src_row);
                    }
                } else {
                    for ic in 0..c_in {
                        let src_base = ic * t_in;
                        let dst_off = ic * k;
                        for ki in 0..k {
                            let ti = base_t + ki as isize;
                            dst[dst_off + ki] = if ti >= 0 && (ti as usize) < t_in {
                                inp[src_base + ti as usize]
                            } else {
                                0.0
                            };
                        }
                    }
                }
            }
        });

        let out_slice = &mut out[t0 * c_out..(t0 + tb) * c_out];
        kernels::linear_f32(pool, col, weight, Some(bias), tb, k_in, c_out, out_slice);
        t0 += tb;
    }
}

/// Zero-transpose stride-2, kernel-3, pad-1 Conv1d from padded time-first input.
///
/// - `padded_tf`: shape `[t_in + 2, c_in]` row-major; frame `0` and frame `t_in + 1`
///   are zeros and frames `1..=t_in` hold the time-first input `[t_in, c_in]`.
/// - `weight_tci`: shape `[c_out, 3, c_in]` (`weight_tci[(oc * 3 + ki) * c_in + ic]`).
/// - `bias`: `[c_out]`.
/// - `out`: time-first `[t_out, c_out]` row-major, where `t_out = (t_in + 2 - 3) / 2 + 1`.
#[allow(clippy::too_many_arguments)]
pub fn conv1d_tf_stride2_pad1(
    pool: &CpuPool,
    padded_tf: &[f32],
    c_in: usize,
    t_in: usize,
    weight_tci: &[f32],
    bias: &[f32],
    c_out: usize,
    out: &mut [f32],
) {
    if t_in == 0 || c_out == 0 {
        return;
    }
    let t_out = (t_in + 2 - 3) / 2 + 1;
    let k_in = 3 * c_in;
    assert!(padded_tf.len() >= (t_in + 2) * c_in);
    assert!(weight_tci.len() >= c_out * k_in);
    assert!(bias.len() >= c_out);
    assert!(out.len() >= t_out * c_out);
    kernels::linear_f32_strided_x(
        pool,
        padded_tf,
        2 * c_in,
        weight_tci,
        Some(bias),
        t_out,
        k_in,
        c_out,
        out,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn erf_and_gelu_match_reference_values() {
        let cases: &[(f64, f64)] = &[
            (0.0, 0.0),
            (0.5, 0.520_499_877_8),
            (1.0, 0.842_700_792_9),
            (1.5, 0.966_105_146_5),
            (2.0, 0.995_322_265_0),
            (3.0, 0.999_977_909_5),
            (-1.0, -0.842_700_792_9),
            (-2.0, -0.995_322_265_0),
        ];
        for &(x, expected) in cases {
            let got = erf_f64(x);
            assert!(
                (got - expected).abs() < 2.0e-7,
                "erf({x}) = {got}, expected {expected}"
            );
        }

        assert!((gelu_erf_f32(0.0) - 0.0).abs() < 1e-7);
        assert!((gelu_erf_f32(1.0) - 0.841_344_7).abs() < 1e-6);
        assert!((gelu_erf_f32(-1.0) - (-0.158_655_26)).abs() < 1e-6);
        assert!((gelu_erf_f32(3.0) - 2.995_95).abs() < 1e-5);
        assert!((gelu_erf_f32(-5.0) - 0.0).abs() < 1e-5);
    }

    #[test]
    fn layer_norm_exact_with_affine() {
        let pool = CpuPool::new(2);
        let x = [1.0f32, 2.0, 3.0, 4.0, -2.0, 0.0, 2.0, 4.0];
        let w = [1.0f32, 2.0, 0.5, -1.0];
        let b = [0.1f32, -0.2, 0.3, 0.4];
        let mut out = vec![0.0f32; 8];
        layer_norm_rows(&pool, &x, &w, &b, LAYER_NORM_EPS, 2, 4, &mut out);

        // Row 0: mean=2.5, var=1.25
        let inv0 = 1.0 / (1.25f64 + 1e-5).sqrt();
        for i in 0..4 {
            let exp = ((f64::from(x[i]) - 2.5) * inv0) as f32 * w[i] + b[i];
            assert!((out[i] - exp).abs() < 1e-6, "row 0 idx {i}: {} vs {exp}", out[i]);
        }
        // Row 1: mean=1.0, var=5.0
        let inv1 = 1.0 / (5.0f64 + 1e-5).sqrt();
        for i in 0..4 {
            let exp = ((f64::from(x[4 + i]) - 1.0) * inv1) as f32 * w[i] + b[i];
            assert!((out[4 + i] - exp).abs() < 1e-6, "row 1 idx {i}");
        }
    }

    #[test]
    fn conv1d_stride1_and_stride2() {
        let pool = CpuPool::new(2);
        // c_in=2, t_in=4, c_out=2, k=3, pad=1
        let inp = [
            1.0f32, 2.0, 3.0, 4.0, // ch0
            5.0, 6.0, 7.0, 8.0, // ch1
        ];
        // w[oc, ic, ki]
        let w = [
            1.0f32, 0.0, -1.0, 0.5, 0.5, 0.0, // oc0
            0.0, 1.0, 0.0, 0.0, 0.0, 1.0, // oc1
        ];
        let b = [0.25f32, -0.5];
        let mut im2col = Vec::new();

        // stride = 1 -> t_out = 4
        let mut out1 = vec![0.0f32; 4 * 2];
        conv1d_cf_to_tf(&pool, &inp, 2, 4, &w, &b, 2, 3, 1, 1, &mut im2col, &mut out1);
        for to in 0..4 {
            for oc in 0..2 {
                let mut acc = b[oc];
                for ic in 0..2 {
                    for ki in 0..3 {
                        let ti = to as isize + ki as isize - 1;
                        if (0..4).contains(&ti) {
                            acc += w[(oc * 2 + ic) * 3 + ki] * inp[ic * 4 + ti as usize];
                        }
                    }
                }
                assert!(
                    (out1[to * 2 + oc] - acc).abs() < 1e-5,
                    "s=1 t={to} c={oc}: {} vs {acc}",
                    out1[to * 2 + oc]
                );
            }
        }

        // stride = 2 -> t_out = 2
        let mut out2 = vec![0.0f32; 2 * 2];
        conv1d_cf_to_tf(&pool, &inp, 2, 4, &w, &b, 2, 3, 2, 1, &mut im2col, &mut out2);
        for to in 0..2 {
            for oc in 0..2 {
                let mut acc = b[oc];
                for ic in 0..2 {
                    for ki in 0..3 {
                        let ti = (to * 2) as isize + ki as isize - 1;
                        if (0..4).contains(&ti) {
                            acc += w[(oc * 2 + ic) * 3 + ki] * inp[ic * 4 + ti as usize];
                        }
                    }
                }
                assert!(
                    (out2[to * 2 + oc] - acc).abs() < 1e-5,
                    "s=2 t={to} c={oc}: {} vs {acc}",
                    out2[to * 2 + oc]
                );
            }
        }
    }

    #[test]
    fn conv1d_tf_stride2_pad1_matches_cf_to_tf() {
        let pool = CpuPool::new(2);
        let c_in = 13usize;
        let c_out = 19usize;
        let mut im2col = Vec::new();

        let weight_cf: Vec<f32> = (0..c_out * c_in * 3)
            .map(|i| (((i * 37 + 11) % 97) as f32 - 48.0) * 0.03)
            .collect();
        let mut weight_tci = vec![0.0f32; c_out * 3 * c_in];
        for oc in 0..c_out {
            for ic in 0..c_in {
                let src = (oc * c_in + ic) * 3;
                weight_tci[(oc * 3) * c_in + ic] = weight_cf[src];
                weight_tci[(oc * 3 + 1) * c_in + ic] = weight_cf[src + 1];
                weight_tci[(oc * 3 + 2) * c_in + ic] = weight_cf[src + 2];
            }
        }
        let bias: Vec<f32> = (0..c_out)
            .map(|i| ((i as f32) - 9.0) * 0.05)
            .collect();

        for &t_in in &[1usize, 2, 3, 4, 5, 16, 17, 32] {
            let t_out = (t_in + 2 - 3) / 2 + 1;
            let inp_cf: Vec<f32> = (0..c_in * t_in)
                .map(|i| (((i * 23 + 7) % 89) as f32 - 44.0) * 0.04)
                .collect();
            let mut padded_tf = vec![0.0f32; (t_in + 2) * c_in];
            for t in 0..t_in {
                for c in 0..c_in {
                    padded_tf[(t + 1) * c_in + c] = inp_cf[c * t_in + t];
                }
            }

            let mut out_ref = vec![0.0f32; t_out * c_out];
            conv1d_cf_to_tf(
                &pool,
                &inp_cf,
                c_in,
                t_in,
                &weight_cf,
                &bias,
                c_out,
                3,
                2,
                1,
                &mut im2col,
                &mut out_ref,
            );

            let mut out_got = vec![0.0f32; t_out * c_out];
            conv1d_tf_stride2_pad1(
                &pool,
                &padded_tf,
                c_in,
                t_in,
                &weight_tci,
                &bias,
                c_out,
                &mut out_got,
            );

            let max_diff = out_ref
                .iter()
                .zip(out_got.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-5,
                "t_in={t_in}: max_diff={max_diff}"
            );
        }
    }
}
