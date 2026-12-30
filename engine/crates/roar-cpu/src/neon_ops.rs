//! ARM64 NEON fast math, norms, activations, convolutions, and attention kernels.
#![cfg(target_arch = "aarch64")]

use std::arch::aarch64::*;

use roar_core::gguf::quant::{f16_to_f32, f32_to_f16};

// ============================================================================
// 1. Fast Accurate NEON Math
// ============================================================================

/// Fast accurate NEON `exp(x)` using Cody-Waite range reduction and degree-6
/// polynomial on `[-ln(2)/2, ln(2)/2]`, with split `2^n = 2^n1 * 2^n2` scaling
/// so values across `[-88.37626, 88.37626]` avoid premature overflow/underflow.
#[inline]
#[target_feature(enable = "neon")]
pub(crate) unsafe fn exp_ps_neon(x: float32x4_t) -> float32x4_t {
    // Clamp to [-88.37626, 88.37626] (safe finite range for f32 exp).
    let lo = vdupq_n_f32(-88.376_26);
    let hi = vdupq_n_f32(88.376_26);
    let xc = vminq_f32(vmaxq_f32(x, lo), hi);

    let log2e = vdupq_n_f32(std::f32::consts::LOG2_E);
    // Cody-Waite constants: ln2_hi has trailing mantissa bits zeroed so fx * ln2_hi is exact.
    let ln2_hi = vdupq_n_f32(0.693_145_75);
    let ln2_lo = vdupq_n_f32(1.428_606_8e-6);

    let fx = vrndnq_f32(vmulq_f32(xc, log2e));
    // r = xc - fx * ln2_hi - fx * ln2_lo
    let r = vfmsq_f32(vfmsq_f32(xc, fx, ln2_hi), fx, ln2_lo);

    // Degree-6 Horner polynomial for exp(r) on [-ln(2)/2, ln(2)/2] (max rel err < 2e-7).
    let c6 = vdupq_n_f32(1.0 / 720.0);
    let c5 = vdupq_n_f32(1.0 / 120.0);
    let c4 = vdupq_n_f32(1.0 / 24.0);
    let c3 = vdupq_n_f32(1.0 / 6.0);
    let c2 = vdupq_n_f32(0.5);
    let one = vdupq_n_f32(1.0);

    let mut p = vfmaq_f32(c5, c6, r);
    p = vfmaq_f32(c4, p, r);
    p = vfmaq_f32(c3, p, r);
    p = vfmaq_f32(c2, p, r);
    p = vfmaq_f32(one, p, r);
    p = vfmaq_f32(one, p, r);

    // Reconstruct 2^n via split exponent scaling so n in [-128, 128] stays exact
    // (including subnormals near -88 and values in (2^127, f32::MAX] near +88).
    let n = vcvtnq_s32_f32(fx);
    let n1 = vshrq_n_s32::<1>(n);
    let n2 = vsubq_s32(n, n1);
    let bias = vdupq_n_s32(127);
    let pow2a = vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(n1, bias)));
    let pow2b = vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(n2, bias)));
    let res = vmulq_f32(vmulq_f32(p, pow2a), pow2b);
    // Flush underflow / -inf lanes (< lo) to exact 0.0 and preserve NaN lanes.
    let res = vbslq_f32(vcltq_f32(x, lo), vdupq_n_f32(0.0), res);
    vbslq_f32(vceqq_f32(x, x), res, x)
}

/// Fast accurate NEON `sigmoid(x) = 1 / (1 + exp(-x))`.
#[inline]
#[target_feature(enable = "neon")]
pub(crate) unsafe fn sigmoid_ps_neon(x: float32x4_t) -> float32x4_t {
    let one = vdupq_n_f32(1.0);
    let e = unsafe { exp_ps_neon(vnegq_f32(x)) };
    vdivq_f32(one, vaddq_f32(one, e))
}

/// Fast accurate NEON `silu(x) = x / (1 + exp(-x))`.
#[inline]
#[target_feature(enable = "neon")]
pub(crate) unsafe fn silu_ps_neon(x: float32x4_t) -> float32x4_t {
    let one = vdupq_n_f32(1.0);
    let e = unsafe { exp_ps_neon(vnegq_f32(x)) };
    vdivq_f32(x, vaddq_f32(one, e))
}

/// Fast accurate NEON exact-erf GELU: `0.5 * x * (1 + erf(x / sqrt(2)))`.
/// Uses FP32 Abramowitz & Stegun 7.1.26 (max abs error `< 3.5e-7`).
#[inline]
#[target_feature(enable = "neon")]
pub(crate) unsafe fn gelu_erf_ps_neon(x: float32x4_t) -> float32x4_t {
    const A1: f32 = 0.254_829_6;
    const A2: f32 = -0.284_496_72;
    const A3: f32 = 1.421_413_8;
    const A4: f32 = -1.453_152_1;
    const A5: f32 = 1.061_405_4;
    const P: f32 = 0.327_591_1;

    let one = vdupq_n_f32(1.0);
    let half = vdupq_n_f32(0.5);
    let six = vdupq_n_f32(6.0);
    let ax = vmulq_f32(vabsq_f32(x), vdupq_n_f32(std::f32::consts::FRAC_1_SQRT_2));
    let t = vdivq_f32(one, vfmaq_f32(one, vdupq_n_f32(P), ax));

    let mut poly = vfmaq_f32(vdupq_n_f32(A4), vdupq_n_f32(A5), t);
    poly = vfmaq_f32(vdupq_n_f32(A3), poly, t);
    poly = vfmaq_f32(vdupq_n_f32(A2), poly, t);
    poly = vfmaq_f32(vdupq_n_f32(A1), poly, t);
    poly = vmulq_f32(poly, t);

    let e = unsafe { exp_ps_neon(vnegq_f32(vmulq_f32(ax, ax))) };
    let erf_abs = vbslq_f32(vcgtq_f32(ax, six), one, vfmsq_f32(one, poly, e));
    let sign_mask = vdupq_n_u32(0x8000_0000);
    let erf = vbslq_f32(sign_mask, x, erf_abs);
    let res = vmulq_f32(vmulq_f32(half, x), vaddq_f32(one, erf));
    let neg_inf = vceqq_f32(x, vdupq_n_f32(f32::NEG_INFINITY));
    vbslq_f32(neg_inf, vdupq_n_f32(0.0), res)
}

// ============================================================================
// Internal F16 <-> F32 NEON Helpers
// ============================================================================

/// Convert 8 FP16 lanes in `uint16x8_t` to 2x `float32x4_t` using hardware `fcvtl`/`fcvtl2`.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn f16x8_to_f32x4x2_neon(h: uint16x8_t) -> (float32x4_t, float32x4_t) {
    let lo: float32x4_t;
    let hi: float32x4_t;
    unsafe {
        core::arch::asm!(
            "fcvtl {lo:v}.4s, {h:v}.4h",
            "fcvtl2 {hi:v}.4s, {h:v}.8h",
            lo = out(vreg) lo,
            hi = lateout(vreg) hi,
            h = in(vreg) h,
            options(pure, nomem, nostack),
        );
    }
    (lo, hi)
}

/// Convert 2x `float32x4_t` to 8 FP16 lanes in `uint16x8_t` using hardware `fcvtn`/`fcvtn2`.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn f32x4x2_to_f16x8_neon(a: float32x4_t, b: float32x4_t) -> uint16x8_t {
    let h: uint16x8_t;
    unsafe {
        core::arch::asm!(
            "fcvtn {h:v}.4h, {a:v}.4s",
            "fcvtn2 {h:v}.8h, {b:v}.4s",
            h = out(vreg) h,
            a = in(vreg) a,
            b = in(vreg) b,
            options(pure, nomem, nostack),
        );
    }
    h
}

/// Scalar `gelu_erf` helper matching `gelu_erf_ps_neon` (maps `-inf -> 0.0`, `+inf -> +inf`, `NaN -> NaN`).
#[inline]
fn gelu_erf_scalar(x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    if x == f32::NEG_INFINITY {
        return 0.0;
    }
    if x == f32::INFINITY {
        return f32::INFINITY;
    }
    let xd = f64::from(x);
    let ax = (xd * std::f64::consts::FRAC_1_SQRT_2).abs();
    let erf = if ax > 6.0 {
        if xd < 0.0 { -1.0 } else { 1.0 }
    } else {
        const A1: f64 = 0.254_829_592;
        const A2: f64 = -0.284_496_736;
        const A3: f64 = 1.421_413_741;
        const A4: f64 = -1.453_152_027;
        const A5: f64 = 1.061_405_429;
        const P: f64 = 0.327_591_1;
        let t = 1.0 / (1.0 + P * ax);
        let poly = ((((A5 * t + A4) * t + A3) * t + A2) * t + A1) * t;
        let y = 1.0 - poly * (-ax * ax).exp();
        if xd < 0.0 { -y } else { y }
    };
    (0.5 * xd * (1.0 + erf)) as f32
}

#[inline]
fn silu_scalar(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn sigmoid_scalar(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

// ============================================================================
// 2. Norms, Activations & Helpers
// ============================================================================

/// Row-wise RMSNorm accumulating sum-of-squares in `f64` NEON for precision
/// with tiny `eps` values such as Cohere's `2.44140625e-10`. Safe when `src == dst`.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn rms_norm_row_neon(
    src: *const f32,
    weight: *const f32,
    dst: *mut f32,
    inv_dim: f64,
    eps64: f64,
    dim: usize,
) {
    let mut sum0 = vdupq_n_f64(0.0);
    let mut sum1 = vdupq_n_f64(0.0);
    let mut i = 0usize;
    while i + 4 <= dim {
        let v = unsafe { vld1q_f32(src.add(i)) };
        let lo = vcvt_f64_f32(vget_low_f32(v));
        let hi = vcvt_high_f64_f32(v);
        sum0 = vfmaq_f64(sum0, lo, lo);
        sum1 = vfmaq_f64(sum1, hi, hi);
        i += 4;
    }
    let mut sum_sq = vaddvq_f64(vaddq_f64(sum0, sum1));
    while i < dim {
        let vf = f64::from(unsafe { *src.add(i) });
        sum_sq += vf * vf;
        i += 1;
    }

    let inv_rms = (1.0f64 / (sum_sq * inv_dim + eps64).sqrt()) as f32;
    let v_inv = vdupq_n_f32(inv_rms);
    let mut j = 0usize;
    while j + 8 <= dim {
        let x0 = unsafe { vld1q_f32(src.add(j)) };
        let x1 = unsafe { vld1q_f32(src.add(j + 4)) };
        let w0 = unsafe { vld1q_f32(weight.add(j)) };
        let w1 = unsafe { vld1q_f32(weight.add(j + 4)) };
        let o0 = vmulq_f32(vmulq_f32(x0, v_inv), w0);
        let o1 = vmulq_f32(vmulq_f32(x1, v_inv), w1);
        unsafe {
            vst1q_f32(dst.add(j), o0);
            vst1q_f32(dst.add(j + 4), o1);
        }
        j += 8;
    }
    while j + 4 <= dim {
        let x0 = unsafe { vld1q_f32(src.add(j)) };
        let w0 = unsafe { vld1q_f32(weight.add(j)) };
        unsafe { vst1q_f32(dst.add(j), vmulq_f32(vmulq_f32(x0, v_inv), w0)) };
        j += 4;
    }
    while j < dim {
        unsafe { *dst.add(j) = *src.add(j) * inv_rms * *weight.add(j) };
        j += 1;
    }
}

/// Row-wise LayerNorm with affine weight & bias accumulating `mean` and `var`
/// in `f64` NEON. Safe when `src == dst`.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn layer_norm_row_neon(
    src: *const f32,
    weight: *const f32,
    bias: *const f32,
    dst: *mut f32,
    inv_dim: f64,
    eps64: f64,
    dim: usize,
) {
    let mut sum0 = vdupq_n_f64(0.0);
    let mut sum1 = vdupq_n_f64(0.0);
    let mut i = 0usize;
    while i + 4 <= dim {
        let v = unsafe { vld1q_f32(src.add(i)) };
        sum0 = vaddq_f64(sum0, vcvt_f64_f32(vget_low_f32(v)));
        sum1 = vaddq_f64(sum1, vcvt_high_f64_f32(v));
        i += 4;
    }
    let mut sum = vaddvq_f64(vaddq_f64(sum0, sum1));
    while i < dim {
        sum += f64::from(unsafe { *src.add(i) });
        i += 1;
    }
    let mean = sum * inv_dim;

    let vmean_d = vdupq_n_f64(mean);
    let mut var0 = vdupq_n_f64(0.0);
    let mut var1 = vdupq_n_f64(0.0);
    let mut k = 0usize;
    while k + 4 <= dim {
        let v = unsafe { vld1q_f32(src.add(k)) };
        let d0 = vsubq_f64(vcvt_f64_f32(vget_low_f32(v)), vmean_d);
        let d1 = vsubq_f64(vcvt_high_f64_f32(v), vmean_d);
        var0 = vfmaq_f64(var0, d0, d0);
        var1 = vfmaq_f64(var1, d1, d1);
        k += 4;
    }
    let mut var_sum = vaddvq_f64(vaddq_f64(var0, var1));
    while k < dim {
        let d = f64::from(unsafe { *src.add(k) }) - mean;
        var_sum += d * d;
        k += 1;
    }

    let inv_std = (1.0f64 / (var_sum * inv_dim + eps64).sqrt()) as f32;
    let mean_f = mean as f32;
    let vmean = vdupq_n_f32(mean_f);
    let vinv = vdupq_n_f32(inv_std);
    let mut j = 0usize;
    while j + 8 <= dim {
        let x0 = unsafe { vld1q_f32(src.add(j)) };
        let x1 = unsafe { vld1q_f32(src.add(j + 4)) };
        let w0 = unsafe { vld1q_f32(weight.add(j)) };
        let w1 = unsafe { vld1q_f32(weight.add(j + 4)) };
        let b0 = unsafe { vld1q_f32(bias.add(j)) };
        let b1 = unsafe { vld1q_f32(bias.add(j + 4)) };
        let o0 = vfmaq_f32(b0, vmulq_f32(vsubq_f32(x0, vmean), vinv), w0);
        let o1 = vfmaq_f32(b1, vmulq_f32(vsubq_f32(x1, vmean), vinv), w1);
        unsafe {
            vst1q_f32(dst.add(j), o0);
            vst1q_f32(dst.add(j + 4), o1);
        }
        j += 8;
    }
    while j + 4 <= dim {
        let x0 = unsafe { vld1q_f32(src.add(j)) };
        let w0 = unsafe { vld1q_f32(weight.add(j)) };
        let b0 = unsafe { vld1q_f32(bias.add(j)) };
        let o0 = vfmaq_f32(b0, vmulq_f32(vsubq_f32(x0, vmean), vinv), w0);
        unsafe { vst1q_f32(dst.add(j), o0) };
        j += 4;
    }
    while j < dim {
        unsafe {
            let n = (*src.add(j) - mean_f) * inv_std;
            *dst.add(j) = n * *weight.add(j) + *bias.add(j);
        }
        j += 1;
    }
}

/// Fused residual add + LayerNorm: updates `x[i] += residual[i] * scale` in place
/// while accumulating `mean` in pass 1, then computes `var` in pass 2 and writes
/// the affine LayerNorm result to `dst`. Safe when `dst == x`.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn add_scaled_layer_norm_row_neon(
    x: *mut f32,
    residual: *const f32,
    scale: f32,
    weight: *const f32,
    bias: *const f32,
    dst: *mut f32,
    inv_dim: f64,
    eps64: f64,
    dim: usize,
) {
    let mut sum0 = vdupq_n_f64(0.0);
    let mut sum1 = vdupq_n_f64(0.0);
    let mut i = 0usize;

    if scale == 1.0 {
        while i + 4 <= dim {
            let vx = unsafe { vld1q_f32(x.add(i)) };
            let vr = unsafe { vld1q_f32(residual.add(i)) };
            let v = vaddq_f32(vx, vr);
            unsafe { vst1q_f32(x.add(i), v) };
            sum0 = vaddq_f64(sum0, vcvt_f64_f32(vget_low_f32(v)));
            sum1 = vaddq_f64(sum1, vcvt_high_f64_f32(v));
            i += 4;
        }
        let mut sum = vaddvq_f64(vaddq_f64(sum0, sum1));
        while i < dim {
            let v = unsafe {
                let nv = *x.add(i) + *residual.add(i);
                *x.add(i) = nv;
                nv
            };
            sum += f64::from(v);
            i += 1;
        }
        let mean = sum * inv_dim;
        unsafe { ln_finish_from_mean_neon(x, weight, bias, dst, mean, inv_dim, eps64, dim) };
    } else {
        let vscale = vdupq_n_f32(scale);
        while i + 4 <= dim {
            let vx = unsafe { vld1q_f32(x.add(i)) };
            let vr = unsafe { vld1q_f32(residual.add(i)) };
            let v = vfmaq_f32(vx, vr, vscale);
            unsafe { vst1q_f32(x.add(i), v) };
            sum0 = vaddq_f64(sum0, vcvt_f64_f32(vget_low_f32(v)));
            sum1 = vaddq_f64(sum1, vcvt_high_f64_f32(v));
            i += 4;
        }
        let mut sum = vaddvq_f64(vaddq_f64(sum0, sum1));
        while i < dim {
            let v = unsafe {
                let nv = *x.add(i) + *residual.add(i) * scale;
                *x.add(i) = nv;
                nv
            };
            sum += f64::from(v);
            i += 1;
        }
        let mean = sum * inv_dim;
        unsafe { ln_finish_from_mean_neon(x, weight, bias, dst, mean, inv_dim, eps64, dim) };
    }
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn ln_finish_from_mean_neon(
    src: *const f32,
    weight: *const f32,
    bias: *const f32,
    dst: *mut f32,
    mean: f64,
    inv_dim: f64,
    eps64: f64,
    dim: usize,
) {
    let vmean_d = vdupq_n_f64(mean);
    let mut var0 = vdupq_n_f64(0.0);
    let mut var1 = vdupq_n_f64(0.0);
    let mut k = 0usize;
    while k + 4 <= dim {
        let v = unsafe { vld1q_f32(src.add(k)) };
        let d0 = vsubq_f64(vcvt_f64_f32(vget_low_f32(v)), vmean_d);
        let d1 = vsubq_f64(vcvt_high_f64_f32(v), vmean_d);
        var0 = vfmaq_f64(var0, d0, d0);
        var1 = vfmaq_f64(var1, d1, d1);
        k += 4;
    }
    let mut var_sum = vaddvq_f64(vaddq_f64(var0, var1));
    while k < dim {
        let d = f64::from(unsafe { *src.add(k) }) - mean;
        var_sum += d * d;
        k += 1;
    }

    let inv_std = (1.0f64 / (var_sum * inv_dim + eps64).sqrt()) as f32;
    let mean_f = mean as f32;
    let vmean = vdupq_n_f32(mean_f);
    let vinv = vdupq_n_f32(inv_std);
    let mut j = 0usize;
    while j + 8 <= dim {
        let x0 = unsafe { vld1q_f32(src.add(j)) };
        let x1 = unsafe { vld1q_f32(src.add(j + 4)) };
        let w0 = unsafe { vld1q_f32(weight.add(j)) };
        let w1 = unsafe { vld1q_f32(weight.add(j + 4)) };
        let b0 = unsafe { vld1q_f32(bias.add(j)) };
        let b1 = unsafe { vld1q_f32(bias.add(j + 4)) };
        let o0 = vfmaq_f32(b0, vmulq_f32(vsubq_f32(x0, vmean), vinv), w0);
        let o1 = vfmaq_f32(b1, vmulq_f32(vsubq_f32(x1, vmean), vinv), w1);
        unsafe {
            vst1q_f32(dst.add(j), o0);
            vst1q_f32(dst.add(j + 4), o1);
        }
        j += 8;
    }
    while j + 4 <= dim {
        let x0 = unsafe { vld1q_f32(src.add(j)) };
        let w0 = unsafe { vld1q_f32(weight.add(j)) };
        let b0 = unsafe { vld1q_f32(bias.add(j)) };
        let o0 = vfmaq_f32(b0, vmulq_f32(vsubq_f32(x0, vmean), vinv), w0);
        unsafe { vst1q_f32(dst.add(j), o0) };
        j += 4;
    }
    while j < dim {
        unsafe {
            let n = (*src.add(j) - mean_f) * inv_std;
            *dst.add(j) = n * *weight.add(j) + *bias.add(j);
        }
        j += 1;
    }
}

/// In-place SiLU activation (8-wide unrolled + 4-wide + scalar tail).
#[target_feature(enable = "neon")]
pub(crate) unsafe fn silu_inplace_neon(ptr: *mut f32, n: usize) {
    let mut i = 0usize;
    while i + 8 <= n {
        let v0 = unsafe { vld1q_f32(ptr.add(i)) };
        let v1 = unsafe { vld1q_f32(ptr.add(i + 4)) };
        let r0 = unsafe { silu_ps_neon(v0) };
        let r1 = unsafe { silu_ps_neon(v1) };
        unsafe {
            vst1q_f32(ptr.add(i), r0);
            vst1q_f32(ptr.add(i + 4), r1);
        }
        i += 8;
    }
    if i + 4 <= n {
        let v0 = unsafe { vld1q_f32(ptr.add(i)) };
        let r0 = unsafe { silu_ps_neon(v0) };
        unsafe { vst1q_f32(ptr.add(i), r0) };
        i += 4;
    }
    while i < n {
        unsafe { *ptr.add(i) = silu_scalar(*ptr.add(i)) };
        i += 1;
    }
}

/// In-place exact-erf GELU activation (8-wide unrolled + 4-wide + scalar tail).
#[target_feature(enable = "neon")]
pub(crate) unsafe fn gelu_erf_inplace_neon(ptr: *mut f32, n: usize) {
    let mut i = 0usize;
    while i + 8 <= n {
        let v0 = unsafe { vld1q_f32(ptr.add(i)) };
        let v1 = unsafe { vld1q_f32(ptr.add(i + 4)) };
        let r0 = unsafe { gelu_erf_ps_neon(v0) };
        let r1 = unsafe { gelu_erf_ps_neon(v1) };
        unsafe {
            vst1q_f32(ptr.add(i), r0);
            vst1q_f32(ptr.add(i + 4), r1);
        }
        i += 8;
    }
    if i + 4 <= n {
        let v0 = unsafe { vld1q_f32(ptr.add(i)) };
        let r0 = unsafe { gelu_erf_ps_neon(v0) };
        unsafe { vst1q_f32(ptr.add(i), r0) };
        i += 4;
    }
    while i < n {
        unsafe { *ptr.add(i) = gelu_erf_scalar(*ptr.add(i)) };
        i += 1;
    }
}

/// Split SwiGLU: `out[i] = silu(gate[i]) * up[i]`.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn swiglu_split_neon(gate: *const f32, up: *const f32, out: *mut f32, n: usize) {
    let mut i = 0usize;
    while i + 8 <= n {
        let g0 = unsafe { vld1q_f32(gate.add(i)) };
        let g1 = unsafe { vld1q_f32(gate.add(i + 4)) };
        let u0 = unsafe { vld1q_f32(up.add(i)) };
        let u1 = unsafe { vld1q_f32(up.add(i + 4)) };
        let r0 = vmulq_f32(unsafe { silu_ps_neon(g0) }, u0);
        let r1 = vmulq_f32(unsafe { silu_ps_neon(g1) }, u1);
        unsafe {
            vst1q_f32(out.add(i), r0);
            vst1q_f32(out.add(i + 4), r1);
        }
        i += 8;
    }
    if i + 4 <= n {
        let g0 = unsafe { vld1q_f32(gate.add(i)) };
        let u0 = unsafe { vld1q_f32(up.add(i)) };
        let r0 = vmulq_f32(unsafe { silu_ps_neon(g0) }, u0);
        unsafe { vst1q_f32(out.add(i), r0) };
        i += 4;
    }
    while i < n {
        unsafe { *out.add(i) = silu_scalar(*gate.add(i)) * *up.add(i) };
        i += 1;
    }
}

/// GLU over `[rows, 2 * dim]`: `out[r, i] = x[r, i] * sigmoid(x[r, dim + i])`.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn glu_rows_neon(x: *const f32, out: *mut f32, rows: usize, dim: usize) {
    for r in 0..rows {
        let a = unsafe { x.add(r * 2 * dim) };
        let b = unsafe { a.add(dim) };
        let o = unsafe { out.add(r * dim) };
        let mut i = 0usize;
        while i + 8 <= dim {
            let va0 = unsafe { vld1q_f32(a.add(i)) };
            let va1 = unsafe { vld1q_f32(a.add(i + 4)) };
            let vb0 = unsafe { vld1q_f32(b.add(i)) };
            let vb1 = unsafe { vld1q_f32(b.add(i + 4)) };
            let vo0 = vmulq_f32(va0, unsafe { sigmoid_ps_neon(vb0) });
            let vo1 = vmulq_f32(va1, unsafe { sigmoid_ps_neon(vb1) });
            unsafe {
                vst1q_f32(o.add(i), vo0);
                vst1q_f32(o.add(i + 4), vo1);
            }
            i += 8;
        }
        if i + 4 <= dim {
            let va0 = unsafe { vld1q_f32(a.add(i)) };
            let vb0 = unsafe { vld1q_f32(b.add(i)) };
            let vo0 = vmulq_f32(va0, unsafe { sigmoid_ps_neon(vb0) });
            unsafe { vst1q_f32(o.add(i), vo0) };
            i += 4;
        }
        while i < dim {
            unsafe { *o.add(i) = *a.add(i) * sigmoid_scalar(*b.add(i)) };
            i += 1;
        }
    }
}

/// Scaled vector addition: `dst[i] += src[i] * scale` (16-wide unrolled).
#[target_feature(enable = "neon")]
pub(crate) unsafe fn add_scaled_inplace_neon(dst: *mut f32, src: *const f32, scale: f32, n: usize) {
    let vs = vdupq_n_f32(scale);
    let mut i = 0usize;
    while i + 16 <= n {
        let d0 = unsafe { vld1q_f32(dst.add(i)) };
        let d1 = unsafe { vld1q_f32(dst.add(i + 4)) };
        let d2 = unsafe { vld1q_f32(dst.add(i + 8)) };
        let d3 = unsafe { vld1q_f32(dst.add(i + 12)) };
        let s0 = unsafe { vld1q_f32(src.add(i)) };
        let s1 = unsafe { vld1q_f32(src.add(i + 4)) };
        let s2 = unsafe { vld1q_f32(src.add(i + 8)) };
        let s3 = unsafe { vld1q_f32(src.add(i + 12)) };
        unsafe {
            vst1q_f32(dst.add(i), vfmaq_f32(d0, s0, vs));
            vst1q_f32(dst.add(i + 4), vfmaq_f32(d1, s1, vs));
            vst1q_f32(dst.add(i + 8), vfmaq_f32(d2, s2, vs));
            vst1q_f32(dst.add(i + 12), vfmaq_f32(d3, s3, vs));
        }
        i += 16;
    }
    while i + 4 <= n {
        let d0 = unsafe { vld1q_f32(dst.add(i)) };
        let s0 = unsafe { vld1q_f32(src.add(i)) };
        unsafe { vst1q_f32(dst.add(i), vfmaq_f32(d0, s0, vs)) };
        i += 4;
    }
    while i < n {
        unsafe { *dst.add(i) += *src.add(i) * scale };
        i += 1;
    }
}

/// Vector addition: `dst[i] += src[i]` (16-wide unrolled).
#[target_feature(enable = "neon")]
pub(crate) unsafe fn add_inplace_neon(dst: *mut f32, src: *const f32, n: usize) {
    let mut i = 0usize;
    while i + 16 <= n {
        let d0 = unsafe { vld1q_f32(dst.add(i)) };
        let d1 = unsafe { vld1q_f32(dst.add(i + 4)) };
        let d2 = unsafe { vld1q_f32(dst.add(i + 8)) };
        let d3 = unsafe { vld1q_f32(dst.add(i + 12)) };
        let s0 = unsafe { vld1q_f32(src.add(i)) };
        let s1 = unsafe { vld1q_f32(src.add(i + 4)) };
        let s2 = unsafe { vld1q_f32(src.add(i + 8)) };
        let s3 = unsafe { vld1q_f32(src.add(i + 12)) };
        unsafe {
            vst1q_f32(dst.add(i), vaddq_f32(d0, s0));
            vst1q_f32(dst.add(i + 4), vaddq_f32(d1, s1));
            vst1q_f32(dst.add(i + 8), vaddq_f32(d2, s2));
            vst1q_f32(dst.add(i + 12), vaddq_f32(d3, s3));
        }
        i += 16;
    }
    while i + 4 <= n {
        let d0 = unsafe { vld1q_f32(dst.add(i)) };
        let s0 = unsafe { vld1q_f32(src.add(i)) };
        unsafe { vst1q_f32(dst.add(i), vaddq_f32(d0, s0)) };
        i += 4;
    }
    while i < n {
        unsafe { *dst.add(i) += *src.add(i) };
        i += 1;
    }
}

/// In-place ReLU preserving NaN and `-0.0` semantics (`if *v < 0.0 { *v = 0.0 }`).
#[target_feature(enable = "neon")]
pub(crate) unsafe fn relu_inplace_neon(ptr: *mut f32, n: usize) {
    let zero = vdupq_n_f32(0.0);
    let mut i = 0usize;
    while i + 16 <= n {
        let v0 = unsafe { vld1q_f32(ptr.add(i)) };
        let v1 = unsafe { vld1q_f32(ptr.add(i + 4)) };
        let v2 = unsafe { vld1q_f32(ptr.add(i + 8)) };
        let v3 = unsafe { vld1q_f32(ptr.add(i + 12)) };
        unsafe {
            vst1q_f32(ptr.add(i), vbslq_f32(vcltq_f32(v0, zero), zero, v0));
            vst1q_f32(ptr.add(i + 4), vbslq_f32(vcltq_f32(v1, zero), zero, v1));
            vst1q_f32(ptr.add(i + 8), vbslq_f32(vcltq_f32(v2, zero), zero, v2));
            vst1q_f32(ptr.add(i + 12), vbslq_f32(vcltq_f32(v3, zero), zero, v3));
        }
        i += 16;
    }
    while i + 4 <= n {
        let v0 = unsafe { vld1q_f32(ptr.add(i)) };
        unsafe { vst1q_f32(ptr.add(i), vbslq_f32(vcltq_f32(v0, zero), zero, v0)) };
        i += 4;
    }
    while i < n {
        unsafe {
            if *ptr.add(i) < 0.0 {
                *ptr.add(i) = 0.0;
            }
        }
        i += 1;
    }
}

/// Internal softmax over `ptr[0..n]` when `max_v` is already known.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn softmax_with_max_neon(ptr: *mut f32, n: usize, max_v: f32) {
    if n == 0 {
        return;
    }
    if max_v == f32::NEG_INFINITY {
        let zero = vdupq_n_f32(0.0);
        let mut j = 0usize;
        while j + 4 <= n {
            unsafe { vst1q_f32(ptr.add(j), zero) };
            j += 4;
        }
        while j < n {
            unsafe { *ptr.add(j) = 0.0 };
            j += 1;
        }
        return;
    }

    let vm = vdupq_n_f32(max_v);
    let mut vsum0 = vdupq_n_f32(0.0);
    let mut vsum1 = vdupq_n_f32(0.0);
    let mut j = 0usize;
    while j + 8 <= n {
        let v0 = unsafe { vld1q_f32(ptr.add(j)) };
        let v1 = unsafe { vld1q_f32(ptr.add(j + 4)) };
        let e0 = unsafe { exp_ps_neon(vsubq_f32(v0, vm)) };
        let e1 = unsafe { exp_ps_neon(vsubq_f32(v1, vm)) };
        unsafe {
            vst1q_f32(ptr.add(j), e0);
            vst1q_f32(ptr.add(j + 4), e1);
        }
        vsum0 = vaddq_f32(vsum0, e0);
        vsum1 = vaddq_f32(vsum1, e1);
        j += 8;
    }
    if j + 4 <= n {
        let v0 = unsafe { vld1q_f32(ptr.add(j)) };
        let e0 = unsafe { exp_ps_neon(vsubq_f32(v0, vm)) };
        unsafe { vst1q_f32(ptr.add(j), e0) };
        vsum0 = vaddq_f32(vsum0, e0);
        j += 4;
    }
    let mut sum = vaddvq_f32(vaddq_f32(vsum0, vsum1));
    while j < n {
        let e = (unsafe { *ptr.add(j) } - max_v).exp();
        unsafe { *ptr.add(j) = e };
        sum += e;
        j += 1;
    }

    let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
    let vinv = vdupq_n_f32(inv);
    let mut k = 0usize;
    while k + 8 <= n {
        let v0 = unsafe { vld1q_f32(ptr.add(k)) };
        let v1 = unsafe { vld1q_f32(ptr.add(k + 4)) };
        unsafe {
            vst1q_f32(ptr.add(k), vmulq_f32(v0, vinv));
            vst1q_f32(ptr.add(k + 4), vmulq_f32(v1, vinv));
        }
        k += 8;
    }
    if k + 4 <= n {
        let v0 = unsafe { vld1q_f32(ptr.add(k)) };
        unsafe { vst1q_f32(ptr.add(k), vmulq_f32(v0, vinv)) };
        k += 4;
    }
    while k < n {
        unsafe { *ptr.add(k) *= inv };
        k += 1;
    }
}

/// In-place softmax over `ptr[0..n]` (8-wide unrolled).
#[target_feature(enable = "neon")]
pub(crate) unsafe fn softmax_inplace_neon(ptr: *mut f32, n: usize) {
    if n == 0 {
        return;
    }
    let mut vmax0 = vdupq_n_f32(f32::NEG_INFINITY);
    let mut vmax1 = vdupq_n_f32(f32::NEG_INFINITY);
    let mut i = 0usize;
    while i + 8 <= n {
        vmax0 = vmaxq_f32(vmax0, unsafe { vld1q_f32(ptr.add(i)) });
        vmax1 = vmaxq_f32(vmax1, unsafe { vld1q_f32(ptr.add(i + 4)) });
        i += 8;
    }
    if i + 4 <= n {
        vmax0 = vmaxq_f32(vmax0, unsafe { vld1q_f32(ptr.add(i)) });
        i += 4;
    }
    let mut max_v = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
    while i < n {
        let v = unsafe { *ptr.add(i) };
        if v > max_v {
            max_v = v;
        }
        i += 1;
    }
    unsafe { softmax_with_max_neon(ptr, n, max_v) };
}

/// In-place NEOX rotate-half RoPE on `x[n_tokens, n_heads, head_dim]` using
/// `cos`/`sin` tables of shape `[n_tokens, head_dim]`.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn apply_rope_neox_inplace_neon(
    x: *mut f32,
    cos: *const f32,
    sin: *const f32,
    n_tokens: usize,
    n_heads: usize,
    head_dim: usize,
) {
    let half = head_dim / 2;
    for t in 0..n_tokens {
        let ct = unsafe { cos.add(t * head_dim) };
        let st = unsafe { sin.add(t * head_dim) };
        for h in 0..n_heads {
            let row = unsafe { x.add((t * n_heads + h) * head_dim) };
            let mut i = 0usize;
            while i + 4 <= half {
                let x1 = unsafe { vld1q_f32(row.add(i)) };
                let x2 = unsafe { vld1q_f32(row.add(i + half)) };
                let c = unsafe { vld1q_f32(ct.add(i)) };
                let s = unsafe { vld1q_f32(st.add(i)) };
                let y1 = vfmsq_f32(vmulq_f32(x1, c), x2, s);
                let y2 = vfmaq_f32(vmulq_f32(x2, c), x1, s);
                unsafe {
                    vst1q_f32(row.add(i), y1);
                    vst1q_f32(row.add(i + half), y2);
                }
                i += 4;
            }
            while i < half {
                unsafe {
                    let x1 = *row.add(i);
                    let x2 = *row.add(i + half);
                    let c = *ct.add(i);
                    let s = *st.add(i);
                    *row.add(i) = x1 * c - x2 * s;
                    *row.add(i + half) = x2 * c + x1 * s;
                }
                i += 1;
            }
        }
    }
}

/// Convert `n` f32 values to IEEE-754 binary16 using hardware `fcvtn`/`fcvtn2`.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn f32_to_f16_slice_neon(src: *const f32, dst: *mut u16, n: usize) {
    let mut i = 0usize;
    while i + 8 <= n {
        let a = unsafe { vld1q_f32(src.add(i)) };
        let b = unsafe { vld1q_f32(src.add(i + 4)) };
        let h = unsafe { f32x4x2_to_f16x8_neon(a, b) };
        unsafe { vst1q_u16(dst.add(i), h) };
        i += 8;
    }
    while i < n {
        unsafe { *dst.add(i) = f32_to_f16(*src.add(i)) };
        i += 1;
    }
}

// ============================================================================
// 3. Convolutions
// ============================================================================

/// Load 4 stride-2 3-tap windows `(kx=0, kx=1, kx=2)` starting at `row[iw0]`.
/// Caller must ensure `iw0 + 9 <= w_in`.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn load_3tap_s2_x4(row: *const f32, iw0: usize) -> (float32x4_t, float32x4_t, float32x4_t) {
    let p = unsafe { vld2q_f32(row.add(iw0)) };
    let tail = unsafe { vld1q_dup_f32(row.add(iw0 + 8)) };
    let x2 = vextq_f32::<1>(p.0, tail);
    (p.0, p.1, x2)
}

/// 3x3 stride-2 pad-1 NCHW 2D convolution using NEON `vld2q_f32`.
/// Includes a fast 4-output-channel path for `c_in == 1` (Cohere & Parakeet stem conv0).
#[target_feature(enable = "neon")]
pub(crate) unsafe fn conv2d_3x3s2p1_neon(
    in_ptr: *const f32,
    w_ptr: *const f32,
    b_ptr: Option<*const f32>,
    c_in: usize,
    h_in: usize,
    w_in: usize,
    h_out: usize,
    w_out: usize,
    oc0: usize,
    oc1: usize,
    out_ptr: *mut f32,
) {
    let hw_in = h_in * w_in;
    let hw_out = h_out * w_out;
    let mut oc = oc0;

    if c_in == 1 {
        while oc + 4 <= oc1 {
            let bv0 = b_ptr.map_or(0.0, |p| unsafe { *p.add(oc) });
            let bv1 = b_ptr.map_or(0.0, |p| unsafe { *p.add(oc + 1) });
            let bv2 = b_ptr.map_or(0.0, |p| unsafe { *p.add(oc + 2) });
            let bv3 = b_ptr.map_or(0.0, |p| unsafe { *p.add(oc + 3) });
            let vb0 = vdupq_n_f32(bv0);
            let vb1 = vdupq_n_f32(bv1);
            let vb2 = vdupq_n_f32(bv2);
            let vb3 = vdupq_n_f32(bv3);

            let wp = [
                unsafe { w_ptr.add(oc * 9) },
                unsafe { w_ptr.add((oc + 1) * 9) },
                unsafe { w_ptr.add((oc + 2) * 9) },
                unsafe { w_ptr.add((oc + 3) * 9) },
            ];
            let mut vw = [[vdupq_n_f32(0.0); 9]; 4];
            for c in 0..4 {
                for t in 0..9 {
                    vw[c][t] = vdupq_n_f32(unsafe { *wp[c].add(t) });
                }
            }

            let op0 = unsafe { out_ptr.add(oc * hw_out) };
            let op1 = unsafe { out_ptr.add((oc + 1) * hw_out) };
            let op2 = unsafe { out_ptr.add((oc + 2) * hw_out) };
            let op3 = unsafe { out_ptr.add((oc + 3) * hw_out) };
            let bvs = [bv0, bv1, bv2, bv3];
            let ops = [op0, op1, op2, op3];

            for oh in 0..h_out {
                let ih0 = (oh * 2) as isize - 1;
                let row_off = oh * w_out;
                if ih0 >= 0 && ih0 + 2 < h_in as isize && w_out > 0 {
                    let r0 = unsafe { in_ptr.add((ih0 as usize) * w_in) };
                    let r1 = unsafe { r0.add(w_in) };
                    let r2 = unsafe { r1.add(w_in) };

                    // ow == 0 boundary
                    for c in 0..4 {
                        let mut acc = bvs[c];
                        let wc = wp[c];
                        for (ky, rp) in [r0, r1, r2].iter().enumerate() {
                            for kx in 1..3 {
                                let iw = kx - 1;
                                if iw < w_in {
                                    unsafe {
                                        acc += *rp.add(iw) * *wc.add(ky * 3 + kx);
                                    }
                                }
                            }
                        }
                        unsafe { *ops[c].add(row_off) = acc };
                    }

                    // Interior ow in 4-wide chunks using vld2q_f32 deinterleaving
                    let mut ow = 1usize;
                    while ow + 4 <= w_out && (ow * 2 - 1) + 9 <= w_in {
                        let iw0 = ow * 2 - 1;
                        let (x00, x01, x02) = unsafe { load_3tap_s2_x4(r0, iw0) };
                        let (x10, x11, x12) = unsafe { load_3tap_s2_x4(r1, iw0) };
                        let (x20, x21, x22) = unsafe { load_3tap_s2_x4(r2, iw0) };

                        macro_rules! eval_ch {
                            ($c:expr, $vb:ident, $op:ident) => {{
                                let mut a = $vb;
                                a = vfmaq_f32(a, x00, vw[$c][0]);
                                a = vfmaq_f32(a, x01, vw[$c][1]);
                                a = vfmaq_f32(a, x02, vw[$c][2]);
                                a = vfmaq_f32(a, x10, vw[$c][3]);
                                a = vfmaq_f32(a, x11, vw[$c][4]);
                                a = vfmaq_f32(a, x12, vw[$c][5]);
                                a = vfmaq_f32(a, x20, vw[$c][6]);
                                a = vfmaq_f32(a, x21, vw[$c][7]);
                                a = vfmaq_f32(a, x22, vw[$c][8]);
                                unsafe { vst1q_f32($op.add(row_off + ow), a) };
                            }};
                        }
                        eval_ch!(0, vb0, op0);
                        eval_ch!(1, vb1, op1);
                        eval_ch!(2, vb2, op2);
                        eval_ch!(3, vb3, op3);
                        ow += 4;
                    }

                    // Tail ow
                    while ow < w_out {
                        let iw0 = (ow * 2) as isize - 1;
                        for c in 0..4 {
                            let mut acc = bvs[c];
                            let wc = wp[c];
                            for (ky, rp) in [r0, r1, r2].iter().enumerate() {
                                for kx in 0..3 {
                                    let iw = iw0 + kx as isize;
                                    if iw >= 0 && iw < w_in as isize {
                                        unsafe {
                                            acc += *rp.add(iw as usize) * *wc.add(ky * 3 + kx);
                                        }
                                    }
                                }
                            }
                            unsafe { *ops[c].add(row_off + ow) = acc };
                        }
                        ow += 1;
                    }
                } else {
                    for ow in 0..w_out {
                        let iw0 = (ow * 2) as isize - 1;
                        for c in 0..4 {
                            let mut acc = bvs[c];
                            let wc = wp[c];
                            for ky in 0..3 {
                                let ih = ih0 + ky as isize;
                                if ih < 0 || ih >= h_in as isize {
                                    continue;
                                }
                                let rp = unsafe { in_ptr.add((ih as usize) * w_in) };
                                for kx in 0..3 {
                                    let iw = iw0 + kx as isize;
                                    if iw >= 0 && iw < w_in as isize {
                                        unsafe {
                                            acc += *rp.add(iw as usize) * *wc.add(ky * 3 + kx);
                                        }
                                    }
                                }
                            }
                            unsafe { *ops[c].add(row_off + ow) = acc };
                        }
                    }
                }
            }
            oc += 4;
        }
    }

    // Remainder channels (c_in == 1) or general c_in > 1 using NEON vld2q_f32
    while oc < oc1 {
        let bv = b_ptr.map_or(0.0, |p| unsafe { *p.add(oc) });
        let vb = vdupq_n_f32(bv);
        let op = unsafe { out_ptr.add(oc * hw_out) };
        let w_oc = oc * c_in * 9;

        for oh in 0..h_out {
            let ih0 = (oh * 2) as isize - 1;
            let row_off = oh * w_out;
            if ih0 >= 0 && ih0 + 2 < h_in as isize && w_out > 0 {
                // ow == 0 boundary
                let mut acc0 = bv;
                for ic in 0..c_in {
                    let i_ic = ic * hw_in + (ih0 as usize) * w_in;
                    let w_ic = w_oc + ic * 9;
                    for ky in 0..3 {
                        let r = unsafe { in_ptr.add(i_ic + ky * w_in) };
                        let wr = unsafe { w_ptr.add(w_ic + ky * 3) };
                        for kx in 1..3 {
                            let iw = kx - 1;
                            if iw < w_in {
                                unsafe { acc0 += *r.add(iw) * *wr.add(kx) };
                            }
                        }
                    }
                }
                unsafe { *op.add(row_off) = acc0 };

                // Interior ow in 4-wide chunks accumulating across all input channels
                let mut ow = 1usize;
                while ow + 4 <= w_out && (ow * 2 - 1) + 9 <= w_in {
                    let iw0 = ow * 2 - 1;
                    let mut a = vb;
                    for ic in 0..c_in {
                        let r0 = unsafe { in_ptr.add(ic * hw_in + (ih0 as usize) * w_in) };
                        let r1 = unsafe { r0.add(w_in) };
                        let r2 = unsafe { r1.add(w_in) };
                        let wc = unsafe { w_ptr.add(w_oc + ic * 9) };
                        let (x00, x01, x02) = unsafe { load_3tap_s2_x4(r0, iw0) };
                        let (x10, x11, x12) = unsafe { load_3tap_s2_x4(r1, iw0) };
                        let (x20, x21, x22) = unsafe { load_3tap_s2_x4(r2, iw0) };
                        unsafe {
                            a = vfmaq_n_f32(a, x00, *wc);
                            a = vfmaq_n_f32(a, x01, *wc.add(1));
                            a = vfmaq_n_f32(a, x02, *wc.add(2));
                            a = vfmaq_n_f32(a, x10, *wc.add(3));
                            a = vfmaq_n_f32(a, x11, *wc.add(4));
                            a = vfmaq_n_f32(a, x12, *wc.add(5));
                            a = vfmaq_n_f32(a, x20, *wc.add(6));
                            a = vfmaq_n_f32(a, x21, *wc.add(7));
                            a = vfmaq_n_f32(a, x22, *wc.add(8));
                        }
                    }
                    unsafe { vst1q_f32(op.add(row_off + ow), a) };
                    ow += 4;
                }

                // Tail ow
                while ow < w_out {
                    let iw0 = (ow * 2) as isize - 1;
                    let mut acc = bv;
                    for ic in 0..c_in {
                        let i_ic = ic * hw_in + (ih0 as usize) * w_in;
                        let w_ic = w_oc + ic * 9;
                        for ky in 0..3 {
                            let r = unsafe { in_ptr.add(i_ic + ky * w_in) };
                            let wr = unsafe { w_ptr.add(w_ic + ky * 3) };
                            for kx in 0..3 {
                                let iw = iw0 + kx as isize;
                                if iw >= 0 && iw < w_in as isize {
                                    unsafe { acc += *r.add(iw as usize) * *wr.add(kx) };
                                }
                            }
                        }
                    }
                    unsafe { *op.add(row_off + ow) = acc };
                    ow += 1;
                }
            } else {
                for ow in 0..w_out {
                    let iw0 = (ow * 2) as isize - 1;
                    let mut acc = bv;
                    for ic in 0..c_in {
                        let i_ic = ic * hw_in;
                        let w_ic = w_oc + ic * 9;
                        for ky in 0..3 {
                            let ih = ih0 + ky as isize;
                            if ih < 0 || ih >= h_in as isize {
                                continue;
                            }
                            let i_row = i_ic + (ih as usize) * w_in;
                            let w_row = w_ic + ky * 3;
                            for kx in 0..3 {
                                let iw = iw0 + kx as isize;
                                if iw >= 0 && iw < w_in as isize {
                                    unsafe {
                                        acc += *in_ptr.add(i_row + iw as usize)
                                            * *w_ptr.add(w_row + kx);
                                    }
                                }
                            }
                        }
                    }
                    unsafe { *op.add(row_off + ow) = acc };
                }
            }
        }
        oc += 1;
    }
}

/// Depthwise 3x3 stride-2 pad-1 NCHW 2D convolution using NEON `vld2q_f32`.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn conv2d_dw_3x3s2p1_neon(
    in_ptr: *const f32,
    w_ptr: *const f32,
    b_ptr: Option<*const f32>,
    h_in: usize,
    w_in: usize,
    h_out: usize,
    w_out: usize,
    c0: usize,
    c1: usize,
    out_ptr: *mut f32,
) {
    let hw_in = h_in * w_in;
    let hw_out = h_out * w_out;

    for c in c0..c1 {
        let bv = b_ptr.map_or(0.0, |p| unsafe { *p.add(c) });
        let vb = vdupq_n_f32(bv);
        let i_base = unsafe { in_ptr.add(c * hw_in) };
        let o_base = unsafe { out_ptr.add(c * hw_out) };
        let wc = unsafe { w_ptr.add(c * 9) };
        let wv = [
            vdupq_n_f32(unsafe { *wc }),
            vdupq_n_f32(unsafe { *wc.add(1) }),
            vdupq_n_f32(unsafe { *wc.add(2) }),
            vdupq_n_f32(unsafe { *wc.add(3) }),
            vdupq_n_f32(unsafe { *wc.add(4) }),
            vdupq_n_f32(unsafe { *wc.add(5) }),
            vdupq_n_f32(unsafe { *wc.add(6) }),
            vdupq_n_f32(unsafe { *wc.add(7) }),
            vdupq_n_f32(unsafe { *wc.add(8) }),
        ];

        for oh in 0..h_out {
            let ih0 = (oh * 2) as isize - 1;
            let row_off = oh * w_out;
            if ih0 >= 0 && ih0 + 2 < h_in as isize && w_out > 0 {
                let r0 = unsafe { i_base.add((ih0 as usize) * w_in) };
                let r1 = unsafe { r0.add(w_in) };
                let r2 = unsafe { r1.add(w_in) };

                // ow == 0 boundary
                let mut acc0 = bv;
                for (ky, rp) in [r0, r1, r2].iter().enumerate() {
                    for kx in 1..3 {
                        let iw = kx - 1;
                        if iw < w_in {
                            unsafe { acc0 += *rp.add(iw) * *wc.add(ky * 3 + kx) };
                        }
                    }
                }
                unsafe { *o_base.add(row_off) = acc0 };

                let mut ow = 1usize;
                while ow + 4 <= w_out && (ow * 2 - 1) + 9 <= w_in {
                    let iw0 = ow * 2 - 1;
                    let (x00, x01, x02) = unsafe { load_3tap_s2_x4(r0, iw0) };
                    let (x10, x11, x12) = unsafe { load_3tap_s2_x4(r1, iw0) };
                    let (x20, x21, x22) = unsafe { load_3tap_s2_x4(r2, iw0) };

                    let mut a = vb;
                    a = vfmaq_f32(a, x00, wv[0]);
                    a = vfmaq_f32(a, x01, wv[1]);
                    a = vfmaq_f32(a, x02, wv[2]);
                    a = vfmaq_f32(a, x10, wv[3]);
                    a = vfmaq_f32(a, x11, wv[4]);
                    a = vfmaq_f32(a, x12, wv[5]);
                    a = vfmaq_f32(a, x20, wv[6]);
                    a = vfmaq_f32(a, x21, wv[7]);
                    a = vfmaq_f32(a, x22, wv[8]);
                    unsafe { vst1q_f32(o_base.add(row_off + ow), a) };
                    ow += 4;
                }

                while ow < w_out {
                    let iw0 = (ow * 2) as isize - 1;
                    let mut acc = bv;
                    for (ky, rp) in [r0, r1, r2].iter().enumerate() {
                        for kx in 0..3 {
                            let iw = iw0 + kx as isize;
                            if iw >= 0 && iw < w_in as isize {
                                unsafe { acc += *rp.add(iw as usize) * *wc.add(ky * 3 + kx) };
                            }
                        }
                    }
                    unsafe { *o_base.add(row_off + ow) = acc };
                    ow += 1;
                }
            } else {
                for ow in 0..w_out {
                    let iw0 = (ow * 2) as isize - 1;
                    let mut acc = bv;
                    for ky in 0..3 {
                        let ih = ih0 + ky as isize;
                        if ih < 0 || ih >= h_in as isize {
                            continue;
                        }
                        let rp = unsafe { i_base.add((ih as usize) * w_in) };
                        for kx in 0..3 {
                            let iw = iw0 + kx as isize;
                            if iw >= 0 && iw < w_in as isize {
                                unsafe { acc += *rp.add(iw as usize) * *wc.add(ky * 3 + kx) };
                            }
                        }
                    }
                    unsafe { *o_base.add(row_off + ow) = acc };
                }
            }
        }
    }
}

/// Pointwise 1x1 NCHW 2D convolution: 4 output channels x 8 spatial elements
/// (`2x float32x4_t`) FMA register tiling.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn conv2d_pw1x1_neon(
    in_ptr: *const f32,
    w_ptr: *const f32,
    b_ptr: Option<*const f32>,
    c_in: usize,
    hw: usize,
    oc0: usize,
    oc1: usize,
    out_ptr: *mut f32,
) {
    const HW_TILE: usize = 256;
    let mut oc = oc0;

    while oc + 4 <= oc1 {
        let bv0 = b_ptr.map_or(0.0, |p| unsafe { *p.add(oc) });
        let bv1 = b_ptr.map_or(0.0, |p| unsafe { *p.add(oc + 1) });
        let bv2 = b_ptr.map_or(0.0, |p| unsafe { *p.add(oc + 2) });
        let bv3 = b_ptr.map_or(0.0, |p| unsafe { *p.add(oc + 3) });
        let w0 = unsafe { w_ptr.add(oc * c_in) };
        let w1 = unsafe { w0.add(c_in) };
        let w2 = unsafe { w1.add(c_in) };
        let w3 = unsafe { w2.add(c_in) };
        let o0 = unsafe { out_ptr.add(oc * hw) };
        let o1 = unsafe { o0.add(hw) };
        let o2 = unsafe { o1.add(hw) };
        let o3 = unsafe { o2.add(hw) };

        let mut p0 = 0usize;
        while p0 < hw {
            let p1 = (p0 + HW_TILE).min(hw);
            let mut p = p0;
            while p + 8 <= p1 {
                let mut a00 = vdupq_n_f32(bv0);
                let mut a01 = vdupq_n_f32(bv0);
                let mut a10 = vdupq_n_f32(bv1);
                let mut a11 = vdupq_n_f32(bv1);
                let mut a20 = vdupq_n_f32(bv2);
                let mut a21 = vdupq_n_f32(bv2);
                let mut a30 = vdupq_n_f32(bv3);
                let mut a31 = vdupq_n_f32(bv3);
                for ic in 0..c_in {
                    let ip = unsafe { in_ptr.add(ic * hw + p) };
                    let x0 = unsafe { vld1q_f32(ip) };
                    let x1 = unsafe { vld1q_f32(ip.add(4)) };
                    let v0 = unsafe { *w0.add(ic) };
                    let v1 = unsafe { *w1.add(ic) };
                    let v2 = unsafe { *w2.add(ic) };
                    let v3 = unsafe { *w3.add(ic) };
                    a00 = vfmaq_n_f32(a00, x0, v0);
                    a01 = vfmaq_n_f32(a01, x1, v0);
                    a10 = vfmaq_n_f32(a10, x0, v1);
                    a11 = vfmaq_n_f32(a11, x1, v1);
                    a20 = vfmaq_n_f32(a20, x0, v2);
                    a21 = vfmaq_n_f32(a21, x1, v2);
                    a30 = vfmaq_n_f32(a30, x0, v3);
                    a31 = vfmaq_n_f32(a31, x1, v3);
                }
                unsafe {
                    vst1q_f32(o0.add(p), a00);
                    vst1q_f32(o0.add(p + 4), a01);
                    vst1q_f32(o1.add(p), a10);
                    vst1q_f32(o1.add(p + 4), a11);
                    vst1q_f32(o2.add(p), a20);
                    vst1q_f32(o2.add(p + 4), a21);
                    vst1q_f32(o3.add(p), a30);
                    vst1q_f32(o3.add(p + 4), a31);
                }
                p += 8;
            }
            if p + 4 <= p1 {
                let mut a0 = vdupq_n_f32(bv0);
                let mut a1 = vdupq_n_f32(bv1);
                let mut a2 = vdupq_n_f32(bv2);
                let mut a3 = vdupq_n_f32(bv3);
                for ic in 0..c_in {
                    let x0 = unsafe { vld1q_f32(in_ptr.add(ic * hw + p)) };
                    unsafe {
                        a0 = vfmaq_n_f32(a0, x0, *w0.add(ic));
                        a1 = vfmaq_n_f32(a1, x0, *w1.add(ic));
                        a2 = vfmaq_n_f32(a2, x0, *w2.add(ic));
                        a3 = vfmaq_n_f32(a3, x0, *w3.add(ic));
                    }
                }
                unsafe {
                    vst1q_f32(o0.add(p), a0);
                    vst1q_f32(o1.add(p), a1);
                    vst1q_f32(o2.add(p), a2);
                    vst1q_f32(o3.add(p), a3);
                }
                p += 4;
            }
            while p < p1 {
                let mut a0 = bv0;
                let mut a1 = bv1;
                let mut a2 = bv2;
                let mut a3 = bv3;
                for ic in 0..c_in {
                    let x = unsafe { *in_ptr.add(ic * hw + p) };
                    unsafe {
                        a0 += x * *w0.add(ic);
                        a1 += x * *w1.add(ic);
                        a2 += x * *w2.add(ic);
                        a3 += x * *w3.add(ic);
                    }
                }
                unsafe {
                    *o0.add(p) = a0;
                    *o1.add(p) = a1;
                    *o2.add(p) = a2;
                    *o3.add(p) = a3;
                }
                p += 1;
            }
            p0 = p1;
        }
        oc += 4;
    }

    while oc < oc1 {
        let bv = b_ptr.map_or(0.0, |p| unsafe { *p.add(oc) });
        let o_row = unsafe { std::slice::from_raw_parts_mut(out_ptr.add(oc * hw), hw) };
        o_row.fill(bv);
        let w_oc = oc * c_in;
        for ic in 0..c_in {
            let wt = unsafe { *w_ptr.add(w_oc + ic) };
            if wt == 0.0 {
                continue;
            }
            let src = unsafe { in_ptr.add(ic * hw) };
            unsafe { axpy_f32_neon(o_row.as_mut_ptr(), src, wt, hw) };
        }
        oc += 1;
    }
}

/// Time-major Conformer depthwise 1D convolution with folded BatchNorm and SiLU.
/// Processes 8 channels (`2x float32x4_t`) per outer step plus 4-channel and 1-channel tails.
/// Hoists weight vectors into registers when `kernel_size <= 16`.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn dw_conv1d_bn_silu_neon_channels(
    in_ptr: *const f32,
    w_ptr: *const f32,
    b_ptr: *const f32,
    a_ptr: *const f32,
    beta_ptr: *const f32,
    tv: usize,
    channels: usize,
    kernel_size: usize,
    pad: usize,
    c0: usize,
    c1: usize,
    out_ptr: *mut f32,
) {
    let mut c = c0;
    while c + 8 <= c1 {
        let vb0 = unsafe { vld1q_f32(b_ptr.add(c)) };
        let vb1 = unsafe { vld1q_f32(b_ptr.add(c + 4)) };
        let va0 = unsafe { vld1q_f32(a_ptr.add(c)) };
        let va1 = unsafe { vld1q_f32(a_ptr.add(c + 4)) };
        let vbeta0 = unsafe { vld1q_f32(beta_ptr.add(c)) };
        let vbeta1 = unsafe { vld1q_f32(beta_ptr.add(c + 4)) };

        if kernel_size <= 16 {
            let mut w0_regs = [vdupq_n_f32(0.0); 16];
            let mut w1_regs = [vdupq_n_f32(0.0); 16];
            for kk in 0..kernel_size {
                let mut t0 = [0.0f32; 4];
                let mut t1 = [0.0f32; 4];
                for lane in 0..4 {
                    t0[lane] = unsafe { *w_ptr.add((c + lane) * kernel_size + kk) };
                    t1[lane] = unsafe { *w_ptr.add((c + 4 + lane) * kernel_size + kk) };
                }
                w0_regs[kk] = unsafe { vld1q_f32(t0.as_ptr()) };
                w1_regs[kk] = unsafe { vld1q_f32(t1.as_ptr()) };
            }

            for t in 0..tv {
                let mut acc0 = vb0;
                let mut acc1 = vb1;
                if kernel_size >= pad && t >= pad && t + (kernel_size - pad) <= tv {
                    let base_t = t - pad;
                    for kk in 0..kernel_size {
                        let ip = unsafe { in_ptr.add((base_t + kk) * channels + c) };
                        let iv0 = unsafe { vld1q_f32(ip) };
                        let iv1 = unsafe { vld1q_f32(ip.add(4)) };
                        acc0 = vfmaq_f32(acc0, w0_regs[kk], iv0);
                        acc1 = vfmaq_f32(acc1, w1_regs[kk], iv1);
                    }
                } else {
                    let k_start = pad.saturating_sub(t);
                    let k_end = kernel_size.min(tv + pad - t);
                    for kk in k_start..k_end {
                        let ti = t + kk - pad;
                        let ip = unsafe { in_ptr.add(ti * channels + c) };
                        let iv0 = unsafe { vld1q_f32(ip) };
                        let iv1 = unsafe { vld1q_f32(ip.add(4)) };
                        acc0 = vfmaq_f32(acc0, w0_regs[kk], iv0);
                        acc1 = vfmaq_f32(acc1, w1_regs[kk], iv1);
                    }
                }
                let y0 = vfmaq_f32(vbeta0, acc0, va0);
                let y1 = vfmaq_f32(vbeta1, acc1, va1);
                let o0 = unsafe { silu_ps_neon(y0) };
                let o1 = unsafe { silu_ps_neon(y1) };
                let op = unsafe { out_ptr.add(t * channels + c) };
                unsafe {
                    vst1q_f32(op, o0);
                    vst1q_f32(op.add(4), o1);
                }
            }
        } else {
            for t in 0..tv {
                let k_start = pad.saturating_sub(t);
                let k_end = kernel_size.min(tv + pad - t);
                let mut acc0 = vb0;
                let mut acc1 = vb1;
                for kk in k_start..k_end {
                    let ti = t + kk - pad;
                    let mut t0 = [0.0f32; 4];
                    let mut t1 = [0.0f32; 4];
                    for lane in 0..4 {
                        t0[lane] = unsafe { *w_ptr.add((c + lane) * kernel_size + kk) };
                        t1[lane] = unsafe { *w_ptr.add((c + 4 + lane) * kernel_size + kk) };
                    }
                    let w0 = unsafe { vld1q_f32(t0.as_ptr()) };
                    let w1 = unsafe { vld1q_f32(t1.as_ptr()) };
                    let ip = unsafe { in_ptr.add(ti * channels + c) };
                    let iv0 = unsafe { vld1q_f32(ip) };
                    let iv1 = unsafe { vld1q_f32(ip.add(4)) };
                    acc0 = vfmaq_f32(acc0, w0, iv0);
                    acc1 = vfmaq_f32(acc1, w1, iv1);
                }
                let y0 = vfmaq_f32(vbeta0, acc0, va0);
                let y1 = vfmaq_f32(vbeta1, acc1, va1);
                let o0 = unsafe { silu_ps_neon(y0) };
                let o1 = unsafe { silu_ps_neon(y1) };
                let op = unsafe { out_ptr.add(t * channels + c) };
                unsafe {
                    vst1q_f32(op, o0);
                    vst1q_f32(op.add(4), o1);
                }
            }
        }
        c += 8;
    }

    if c + 4 <= c1 {
        let vb0 = unsafe { vld1q_f32(b_ptr.add(c)) };
        let va0 = unsafe { vld1q_f32(a_ptr.add(c)) };
        let vbeta0 = unsafe { vld1q_f32(beta_ptr.add(c)) };
        if kernel_size <= 16 {
            let mut w0_regs = [vdupq_n_f32(0.0); 16];
            for kk in 0..kernel_size {
                let mut t0 = [0.0f32; 4];
                for lane in 0..4 {
                    t0[lane] = unsafe { *w_ptr.add((c + lane) * kernel_size + kk) };
                }
                w0_regs[kk] = unsafe { vld1q_f32(t0.as_ptr()) };
            }
            for t in 0..tv {
                let mut acc0 = vb0;
                if kernel_size >= pad && t >= pad && t + (kernel_size - pad) <= tv {
                    let base_t = t - pad;
                    for kk in 0..kernel_size {
                        let iv0 = unsafe { vld1q_f32(in_ptr.add((base_t + kk) * channels + c)) };
                        acc0 = vfmaq_f32(acc0, w0_regs[kk], iv0);
                    }
                } else {
                    let k_start = pad.saturating_sub(t);
                    let k_end = kernel_size.min(tv + pad - t);
                    for kk in k_start..k_end {
                        let ti = t + kk - pad;
                        let iv0 = unsafe { vld1q_f32(in_ptr.add(ti * channels + c)) };
                        acc0 = vfmaq_f32(acc0, w0_regs[kk], iv0);
                    }
                }
                let y0 = vfmaq_f32(vbeta0, acc0, va0);
                let o0 = unsafe { silu_ps_neon(y0) };
                unsafe { vst1q_f32(out_ptr.add(t * channels + c), o0) };
            }
        } else {
            for t in 0..tv {
                let k_start = pad.saturating_sub(t);
                let k_end = kernel_size.min(tv + pad - t);
                let mut acc0 = vb0;
                for kk in k_start..k_end {
                    let ti = t + kk - pad;
                    let mut t0 = [0.0f32; 4];
                    for lane in 0..4 {
                        t0[lane] = unsafe { *w_ptr.add((c + lane) * kernel_size + kk) };
                    }
                    let w0 = unsafe { vld1q_f32(t0.as_ptr()) };
                    let iv0 = unsafe { vld1q_f32(in_ptr.add(ti * channels + c)) };
                    acc0 = vfmaq_f32(acc0, w0, iv0);
                }
                let y0 = vfmaq_f32(vbeta0, acc0, va0);
                let o0 = unsafe { silu_ps_neon(y0) };
                unsafe { vst1q_f32(out_ptr.add(t * channels + c), o0) };
            }
        }
        c += 4;
    }

    while c < c1 {
        let bv = unsafe { *b_ptr.add(c) };
        let av = unsafe { *a_ptr.add(c) };
        let betav = unsafe { *beta_ptr.add(c) };
        let w_base = c * kernel_size;
        for t in 0..tv {
            let k_start = pad.saturating_sub(t);
            let k_end = kernel_size.min(tv + pad - t);
            let mut acc = bv;
            for kk in k_start..k_end {
                let ti = t + kk - pad;
                unsafe {
                    acc += *w_ptr.add(w_base + kk) * *in_ptr.add(ti * channels + c);
                }
            }
            unsafe { *out_ptr.add(t * channels + c) = silu_scalar(acc * av + betav) };
        }
        c += 1;
    }
}

// ============================================================================
// 4. Attention Kernels
// ============================================================================

/// 16-wide unrolled NEON dot product of two f32 slices of length `len`.
#[inline]
#[target_feature(enable = "neon")]
pub(crate) unsafe fn dot_f32_neon(a: *const f32, b: *const f32, len: usize) -> f32 {
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut acc2 = vdupq_n_f32(0.0);
    let mut acc3 = vdupq_n_f32(0.0);
    let mut i = 0usize;
    while i + 16 <= len {
        acc0 = vfmaq_f32(acc0, unsafe { vld1q_f32(a.add(i)) }, unsafe { vld1q_f32(b.add(i)) });
        acc1 = vfmaq_f32(acc1, unsafe { vld1q_f32(a.add(i + 4)) }, unsafe { vld1q_f32(b.add(i + 4)) });
        acc2 = vfmaq_f32(acc2, unsafe { vld1q_f32(a.add(i + 8)) }, unsafe { vld1q_f32(b.add(i + 8)) });
        acc3 = vfmaq_f32(acc3, unsafe { vld1q_f32(a.add(i + 12)) }, unsafe { vld1q_f32(b.add(i + 12)) });
        i += 16;
    }
    if i + 8 <= len {
        acc0 = vfmaq_f32(acc0, unsafe { vld1q_f32(a.add(i)) }, unsafe { vld1q_f32(b.add(i)) });
        acc1 = vfmaq_f32(acc1, unsafe { vld1q_f32(a.add(i + 4)) }, unsafe { vld1q_f32(b.add(i + 4)) });
        i += 8;
    }
    if i + 4 <= len {
        acc0 = vfmaq_f32(acc0, unsafe { vld1q_f32(a.add(i)) }, unsafe { vld1q_f32(b.add(i)) });
        i += 4;
    }
    let mut sum = vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
    while i < len {
        sum += unsafe { *a.add(i) * *b.add(i) };
        i += 1;
    }
    sum
}

/// 16-wide unrolled NEON AXPY: `dst[i] += src[i] * scale`.
#[inline]
#[target_feature(enable = "neon")]
pub(crate) unsafe fn axpy_f32_neon(dst: *mut f32, src: *const f32, scale: f32, len: usize) {
    unsafe { add_scaled_inplace_neon(dst, src, scale, len) };
}

/// Helper: zero `n` floats with NEON.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn zero_f32_neon(ptr: *mut f32, n: usize) {
    let zero = vdupq_n_f32(0.0);
    let mut d = 0usize;
    while d + 4 <= n {
        unsafe { vst1q_f32(ptr.add(d), zero) };
        d += 4;
    }
    while d < n {
        unsafe { *ptr.add(d) = 0.0 };
        d += 1;
    }
}

/// Helper: 4-query x 16-dim register-resident P·V accumulation over contiguous `v_contig`.
/// Accumulates `o[r, d] = sum_{ki in k_start..k_end} scores4[r * scores_stride + ki] * v_contig[ki * head_dim + d]`.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn pv_4q_contiguous_neon(
    scores4: *const f32,
    scores_stride: usize,
    v_contig: *const f32,
    k_start: usize,
    k_end: usize,
    head_dim: usize,
    o0: *mut f32,
    o1: *mut f32,
    o2: *mut f32,
    o3: *mut f32,
) {
    let s0 = scores4;
    let s1 = unsafe { scores4.add(scores_stride) };
    let s2 = unsafe { scores4.add(2 * scores_stride) };
    let s3 = unsafe { scores4.add(3 * scores_stride) };

    // 16 dims per pass: 4x4 = 16 accumulator regs + 4 v regs + 1 p reg = 21 <= 32 NEON regs.
    let mut d = 0usize;
    while d + 16 <= head_dim {
        let mut a00 = vdupq_n_f32(0.0);
        let mut a01 = vdupq_n_f32(0.0);
        let mut a02 = vdupq_n_f32(0.0);
        let mut a03 = vdupq_n_f32(0.0);
        let mut a10 = vdupq_n_f32(0.0);
        let mut a11 = vdupq_n_f32(0.0);
        let mut a12 = vdupq_n_f32(0.0);
        let mut a13 = vdupq_n_f32(0.0);
        let mut a20 = vdupq_n_f32(0.0);
        let mut a21 = vdupq_n_f32(0.0);
        let mut a22 = vdupq_n_f32(0.0);
        let mut a23 = vdupq_n_f32(0.0);
        let mut a30 = vdupq_n_f32(0.0);
        let mut a31 = vdupq_n_f32(0.0);
        let mut a32 = vdupq_n_f32(0.0);
        let mut a33 = vdupq_n_f32(0.0);

        for ki in k_start..k_end {
            let vp = unsafe { v_contig.add(ki * head_dim + d) };
            let v0 = unsafe { vld1q_f32(vp) };
            let v1 = unsafe { vld1q_f32(vp.add(4)) };
            let v2 = unsafe { vld1q_f32(vp.add(8)) };
            let v3 = unsafe { vld1q_f32(vp.add(12)) };
            let p0 = unsafe { *s0.add(ki) };
            let p1 = unsafe { *s1.add(ki) };
            let p2 = unsafe { *s2.add(ki) };
            let p3 = unsafe { *s3.add(ki) };
            a00 = vfmaq_n_f32(a00, v0, p0);
            a01 = vfmaq_n_f32(a01, v1, p0);
            a02 = vfmaq_n_f32(a02, v2, p0);
            a03 = vfmaq_n_f32(a03, v3, p0);
            a10 = vfmaq_n_f32(a10, v0, p1);
            a11 = vfmaq_n_f32(a11, v1, p1);
            a12 = vfmaq_n_f32(a12, v2, p1);
            a13 = vfmaq_n_f32(a13, v3, p1);
            a20 = vfmaq_n_f32(a20, v0, p2);
            a21 = vfmaq_n_f32(a21, v1, p2);
            a22 = vfmaq_n_f32(a22, v2, p2);
            a23 = vfmaq_n_f32(a23, v3, p2);
            a30 = vfmaq_n_f32(a30, v0, p3);
            a31 = vfmaq_n_f32(a31, v1, p3);
            a32 = vfmaq_n_f32(a32, v2, p3);
            a33 = vfmaq_n_f32(a33, v3, p3);
        }

        unsafe {
            vst1q_f32(o0.add(d), a00);
            vst1q_f32(o0.add(d + 4), a01);
            vst1q_f32(o0.add(d + 8), a02);
            vst1q_f32(o0.add(d + 12), a03);
            vst1q_f32(o1.add(d), a10);
            vst1q_f32(o1.add(d + 4), a11);
            vst1q_f32(o1.add(d + 8), a12);
            vst1q_f32(o1.add(d + 12), a13);
            vst1q_f32(o2.add(d), a20);
            vst1q_f32(o2.add(d + 4), a21);
            vst1q_f32(o2.add(d + 8), a22);
            vst1q_f32(o2.add(d + 12), a23);
            vst1q_f32(o3.add(d), a30);
            vst1q_f32(o3.add(d + 4), a31);
            vst1q_f32(o3.add(d + 8), a32);
            vst1q_f32(o3.add(d + 12), a33);
        }
        d += 16;
    }

    while d + 4 <= head_dim {
        let mut a0 = vdupq_n_f32(0.0);
        let mut a1 = vdupq_n_f32(0.0);
        let mut a2 = vdupq_n_f32(0.0);
        let mut a3 = vdupq_n_f32(0.0);
        for ki in k_start..k_end {
            let v0 = unsafe { vld1q_f32(v_contig.add(ki * head_dim + d)) };
            unsafe {
                a0 = vfmaq_n_f32(a0, v0, *s0.add(ki));
                a1 = vfmaq_n_f32(a1, v0, *s1.add(ki));
                a2 = vfmaq_n_f32(a2, v0, *s2.add(ki));
                a3 = vfmaq_n_f32(a3, v0, *s3.add(ki));
            }
        }
        unsafe {
            vst1q_f32(o0.add(d), a0);
            vst1q_f32(o1.add(d), a1);
            vst1q_f32(o2.add(d), a2);
            vst1q_f32(o3.add(d), a3);
        }
        d += 4;
    }

    while d < head_dim {
        let mut a0 = 0.0f32;
        let mut a1 = 0.0f32;
        let mut a2 = 0.0f32;
        let mut a3 = 0.0f32;
        for ki in k_start..k_end {
            let v = unsafe { *v_contig.add(ki * head_dim + d) };
            unsafe {
                a0 += v * *s0.add(ki);
                a1 += v * *s1.add(ki);
                a2 += v * *s2.add(ki);
                a3 += v * *s3.add(ki);
            }
        }
        unsafe {
            *o0.add(d) = a0;
            *o1.add(d) = a1;
            *o2.add(d) = a2;
            *o3.add(d) = a3;
        }
        d += 1;
    }
}

/// Contiguous 4-query-tiled NEON attention block.
/// `k_contig` and `v_contig` are `[kv_len, head_dim]` contiguous.
/// `scores4` must hold at least `4 * kv_len` floats.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn attn_block_4q_contiguous_neon(
    q_base: *const f32,
    q_stride: usize,
    k_contig: *const f32,
    v_contig: *const f32,
    kv_len: usize,
    q0: usize,
    q1: usize,
    head_dim: usize,
    scale: f32,
    out_base: *mut f32,
    out_stride: usize,
    scores4: *mut f32,
) {
    if kv_len == 0 {
        for qi in q0..q1 {
            unsafe { zero_f32_neon(out_base.add(qi * out_stride), head_dim) };
        }
        return;
    }

    let s0 = scores4;
    let s1 = unsafe { scores4.add(kv_len) };
    let s2 = unsafe { scores4.add(2 * kv_len) };
    let s3 = unsafe { scores4.add(3 * kv_len) };

    let mut qi = q0;
    while qi + 4 <= q1 {
        let qp0 = unsafe { q_base.add(qi * q_stride) };
        let qp1 = unsafe { qp0.add(q_stride) };
        let qp2 = unsafe { qp1.add(q_stride) };
        let qp3 = unsafe { qp2.add(q_stride) };

        // 1. QK^T: load k[ki] once and compute all 4 dot products.
        let mut max0 = f32::NEG_INFINITY;
        let mut max1 = f32::NEG_INFINITY;
        let mut max2 = f32::NEG_INFINITY;
        let mut max3 = f32::NEG_INFINITY;

        if head_dim == 64 {
            for ki in 0..kv_len {
                let kp = unsafe { k_contig.add(ki * 64) };
                let mut a00 = vdupq_n_f32(0.0);
                let mut a01 = vdupq_n_f32(0.0);
                let mut a10 = vdupq_n_f32(0.0);
                let mut a11 = vdupq_n_f32(0.0);
                let mut a20 = vdupq_n_f32(0.0);
                let mut a21 = vdupq_n_f32(0.0);
                let mut a30 = vdupq_n_f32(0.0);
                let mut a31 = vdupq_n_f32(0.0);
                for step in 0..4 {
                    let off = step * 16;
                    let k0 = unsafe { vld1q_f32(kp.add(off)) };
                    let k1 = unsafe { vld1q_f32(kp.add(off + 4)) };
                    let k2 = unsafe { vld1q_f32(kp.add(off + 8)) };
                    let k3 = unsafe { vld1q_f32(kp.add(off + 12)) };

                    a00 = vfmaq_f32(a00, k0, unsafe { vld1q_f32(qp0.add(off)) });
                    a01 = vfmaq_f32(a01, k1, unsafe { vld1q_f32(qp0.add(off + 4)) });
                    a00 = vfmaq_f32(a00, k2, unsafe { vld1q_f32(qp0.add(off + 8)) });
                    a01 = vfmaq_f32(a01, k3, unsafe { vld1q_f32(qp0.add(off + 12)) });

                    a10 = vfmaq_f32(a10, k0, unsafe { vld1q_f32(qp1.add(off)) });
                    a11 = vfmaq_f32(a11, k1, unsafe { vld1q_f32(qp1.add(off + 4)) });
                    a10 = vfmaq_f32(a10, k2, unsafe { vld1q_f32(qp1.add(off + 8)) });
                    a11 = vfmaq_f32(a11, k3, unsafe { vld1q_f32(qp1.add(off + 12)) });

                    a20 = vfmaq_f32(a20, k0, unsafe { vld1q_f32(qp2.add(off)) });
                    a21 = vfmaq_f32(a21, k1, unsafe { vld1q_f32(qp2.add(off + 4)) });
                    a20 = vfmaq_f32(a20, k2, unsafe { vld1q_f32(qp2.add(off + 8)) });
                    a21 = vfmaq_f32(a21, k3, unsafe { vld1q_f32(qp2.add(off + 12)) });

                    a30 = vfmaq_f32(a30, k0, unsafe { vld1q_f32(qp3.add(off)) });
                    a31 = vfmaq_f32(a31, k1, unsafe { vld1q_f32(qp3.add(off + 4)) });
                    a30 = vfmaq_f32(a30, k2, unsafe { vld1q_f32(qp3.add(off + 8)) });
                    a31 = vfmaq_f32(a31, k3, unsafe { vld1q_f32(qp3.add(off + 12)) });
                }
                let sc0 = vaddvq_f32(vaddq_f32(a00, a01)) * scale;
                let sc1 = vaddvq_f32(vaddq_f32(a10, a11)) * scale;
                let sc2 = vaddvq_f32(vaddq_f32(a20, a21)) * scale;
                let sc3 = vaddvq_f32(vaddq_f32(a30, a31)) * scale;
                unsafe {
                    *s0.add(ki) = sc0;
                    *s1.add(ki) = sc1;
                    *s2.add(ki) = sc2;
                    *s3.add(ki) = sc3;
                }
                if sc0 > max0 {
                    max0 = sc0;
                }
                if sc1 > max1 {
                    max1 = sc1;
                }
                if sc2 > max2 {
                    max2 = sc2;
                }
                if sc3 > max3 {
                    max3 = sc3;
                }
            }
        } else {
            for ki in 0..kv_len {
                let kp = unsafe { k_contig.add(ki * head_dim) };
                let mut a00 = vdupq_n_f32(0.0);
                let mut a01 = vdupq_n_f32(0.0);
                let mut a10 = vdupq_n_f32(0.0);
                let mut a11 = vdupq_n_f32(0.0);
                let mut a20 = vdupq_n_f32(0.0);
                let mut a21 = vdupq_n_f32(0.0);
                let mut a30 = vdupq_n_f32(0.0);
                let mut a31 = vdupq_n_f32(0.0);
                let mut d = 0usize;
                while d + 8 <= head_dim {
                    let k0 = unsafe { vld1q_f32(kp.add(d)) };
                    let k1 = unsafe { vld1q_f32(kp.add(d + 4)) };
                    a00 = vfmaq_f32(a00, k0, unsafe { vld1q_f32(qp0.add(d)) });
                    a01 = vfmaq_f32(a01, k1, unsafe { vld1q_f32(qp0.add(d + 4)) });
                    a10 = vfmaq_f32(a10, k0, unsafe { vld1q_f32(qp1.add(d)) });
                    a11 = vfmaq_f32(a11, k1, unsafe { vld1q_f32(qp1.add(d + 4)) });
                    a20 = vfmaq_f32(a20, k0, unsafe { vld1q_f32(qp2.add(d)) });
                    a21 = vfmaq_f32(a21, k1, unsafe { vld1q_f32(qp2.add(d + 4)) });
                    a30 = vfmaq_f32(a30, k0, unsafe { vld1q_f32(qp3.add(d)) });
                    a31 = vfmaq_f32(a31, k1, unsafe { vld1q_f32(qp3.add(d + 4)) });
                    d += 8;
                }
                if d + 4 <= head_dim {
                    let k0 = unsafe { vld1q_f32(kp.add(d)) };
                    a00 = vfmaq_f32(a00, k0, unsafe { vld1q_f32(qp0.add(d)) });
                    a10 = vfmaq_f32(a10, k0, unsafe { vld1q_f32(qp1.add(d)) });
                    a20 = vfmaq_f32(a20, k0, unsafe { vld1q_f32(qp2.add(d)) });
                    a30 = vfmaq_f32(a30, k0, unsafe { vld1q_f32(qp3.add(d)) });
                    d += 4;
                }
                let mut sc0 = vaddvq_f32(vaddq_f32(a00, a01));
                let mut sc1 = vaddvq_f32(vaddq_f32(a10, a11));
                let mut sc2 = vaddvq_f32(vaddq_f32(a20, a21));
                let mut sc3 = vaddvq_f32(vaddq_f32(a30, a31));
                while d < head_dim {
                    let kv = unsafe { *kp.add(d) };
                    unsafe {
                        sc0 += kv * *qp0.add(d);
                        sc1 += kv * *qp1.add(d);
                        sc2 += kv * *qp2.add(d);
                        sc3 += kv * *qp3.add(d);
                    }
                    d += 1;
                }
                sc0 *= scale;
                sc1 *= scale;
                sc2 *= scale;
                sc3 *= scale;
                unsafe {
                    *s0.add(ki) = sc0;
                    *s1.add(ki) = sc1;
                    *s2.add(ki) = sc2;
                    *s3.add(ki) = sc3;
                }
                if sc0 > max0 {
                    max0 = sc0;
                }
                if sc1 > max1 {
                    max1 = sc1;
                }
                if sc2 > max2 {
                    max2 = sc2;
                }
                if sc3 > max3 {
                    max3 = sc3;
                }
            }
        }

        // 2. Softmax all 4 rows.
        unsafe {
            softmax_with_max_neon(s0, kv_len, max0);
            softmax_with_max_neon(s1, kv_len, max1);
            softmax_with_max_neon(s2, kv_len, max2);
            softmax_with_max_neon(s3, kv_len, max3);
        }

        // 3. Register-resident 4-query P·V accumulation.
        let o0 = unsafe { out_base.add(qi * out_stride) };
        let o1 = unsafe { o0.add(out_stride) };
        let o2 = unsafe { o1.add(out_stride) };
        let o3 = unsafe { o2.add(out_stride) };
        unsafe { pv_4q_contiguous_neon(scores4, kv_len, v_contig, 0, kv_len, head_dim, o0, o1, o2, o3) };
        qi += 4;
    }

    // Remainder 1..3 queries.
    while qi < q1 {
        unsafe {
            attn_row_neon(
                q_base.add(qi * q_stride),
                k_contig,
                v_contig,
                head_dim,
                kv_len,
                head_dim,
                scale,
                out_base.add(qi * out_stride),
                scores4,
            );
        }
        qi += 1;
    }
}

/// Single-query NEON attention (works for contiguous or strided KV).
/// Keeps all 16 output registers resident when `head_dim == 64`.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn attn_row_neon(
    qp: *const f32,
    k_base: *const f32,
    v_base: *const f32,
    kv_stride: usize,
    kv_len: usize,
    head_dim: usize,
    scale: f32,
    op: *mut f32,
    scores: *mut f32,
) {
    if kv_len == 0 {
        unsafe { zero_f32_neon(op, head_dim) };
        return;
    }

    // 1. Q·K^T
    let mut max_v = f32::NEG_INFINITY;
    for ki in 0..kv_len {
        let kp = unsafe { k_base.add(ki * kv_stride) };
        let s = unsafe { dot_f32_neon(qp, kp, head_dim) } * scale;
        unsafe { *scores.add(ki) = s };
        if s > max_v {
            max_v = s;
        }
    }

    // 2. Softmax
    unsafe { softmax_with_max_neon(scores, kv_len, max_v) };

    // 3. P·V
    if head_dim == 64 {
        let mut o0 = vdupq_n_f32(0.0);
        let mut o1 = vdupq_n_f32(0.0);
        let mut o2 = vdupq_n_f32(0.0);
        let mut o3 = vdupq_n_f32(0.0);
        let mut o4 = vdupq_n_f32(0.0);
        let mut o5 = vdupq_n_f32(0.0);
        let mut o6 = vdupq_n_f32(0.0);
        let mut o7 = vdupq_n_f32(0.0);
        let mut o8 = vdupq_n_f32(0.0);
        let mut o9 = vdupq_n_f32(0.0);
        let mut o10 = vdupq_n_f32(0.0);
        let mut o11 = vdupq_n_f32(0.0);
        let mut o12 = vdupq_n_f32(0.0);
        let mut o13 = vdupq_n_f32(0.0);
        let mut o14 = vdupq_n_f32(0.0);
        let mut o15 = vdupq_n_f32(0.0);
        for ki in 0..kv_len {
            let w = unsafe { *scores.add(ki) };
            let vp = unsafe { v_base.add(ki * kv_stride) };
            o0 = vfmaq_n_f32(o0, unsafe { vld1q_f32(vp) }, w);
            o1 = vfmaq_n_f32(o1, unsafe { vld1q_f32(vp.add(4)) }, w);
            o2 = vfmaq_n_f32(o2, unsafe { vld1q_f32(vp.add(8)) }, w);
            o3 = vfmaq_n_f32(o3, unsafe { vld1q_f32(vp.add(12)) }, w);
            o4 = vfmaq_n_f32(o4, unsafe { vld1q_f32(vp.add(16)) }, w);
            o5 = vfmaq_n_f32(o5, unsafe { vld1q_f32(vp.add(20)) }, w);
            o6 = vfmaq_n_f32(o6, unsafe { vld1q_f32(vp.add(24)) }, w);
            o7 = vfmaq_n_f32(o7, unsafe { vld1q_f32(vp.add(28)) }, w);
            o8 = vfmaq_n_f32(o8, unsafe { vld1q_f32(vp.add(32)) }, w);
            o9 = vfmaq_n_f32(o9, unsafe { vld1q_f32(vp.add(36)) }, w);
            o10 = vfmaq_n_f32(o10, unsafe { vld1q_f32(vp.add(40)) }, w);
            o11 = vfmaq_n_f32(o11, unsafe { vld1q_f32(vp.add(44)) }, w);
            o12 = vfmaq_n_f32(o12, unsafe { vld1q_f32(vp.add(48)) }, w);
            o13 = vfmaq_n_f32(o13, unsafe { vld1q_f32(vp.add(52)) }, w);
            o14 = vfmaq_n_f32(o14, unsafe { vld1q_f32(vp.add(56)) }, w);
            o15 = vfmaq_n_f32(o15, unsafe { vld1q_f32(vp.add(60)) }, w);
        }
        unsafe {
            vst1q_f32(op, o0);
            vst1q_f32(op.add(4), o1);
            vst1q_f32(op.add(8), o2);
            vst1q_f32(op.add(12), o3);
            vst1q_f32(op.add(16), o4);
            vst1q_f32(op.add(20), o5);
            vst1q_f32(op.add(24), o6);
            vst1q_f32(op.add(28), o7);
            vst1q_f32(op.add(32), o8);
            vst1q_f32(op.add(36), o9);
            vst1q_f32(op.add(40), o10);
            vst1q_f32(op.add(44), o11);
            vst1q_f32(op.add(48), o12);
            vst1q_f32(op.add(52), o13);
            vst1q_f32(op.add(56), o14);
            vst1q_f32(op.add(60), o15);
        }
        return;
    }

    let mut d = 0usize;
    while d + 16 <= head_dim {
        let mut o0 = vdupq_n_f32(0.0);
        let mut o1 = vdupq_n_f32(0.0);
        let mut o2 = vdupq_n_f32(0.0);
        let mut o3 = vdupq_n_f32(0.0);
        for ki in 0..kv_len {
            let w = unsafe { *scores.add(ki) };
            let vp = unsafe { v_base.add(ki * kv_stride + d) };
            o0 = vfmaq_n_f32(o0, unsafe { vld1q_f32(vp) }, w);
            o1 = vfmaq_n_f32(o1, unsafe { vld1q_f32(vp.add(4)) }, w);
            o2 = vfmaq_n_f32(o2, unsafe { vld1q_f32(vp.add(8)) }, w);
            o3 = vfmaq_n_f32(o3, unsafe { vld1q_f32(vp.add(12)) }, w);
        }
        unsafe {
            vst1q_f32(op.add(d), o0);
            vst1q_f32(op.add(d + 4), o1);
            vst1q_f32(op.add(d + 8), o2);
            vst1q_f32(op.add(d + 12), o3);
        }
        d += 16;
    }
    while d + 4 <= head_dim {
        let mut o0 = vdupq_n_f32(0.0);
        for ki in 0..kv_len {
            let w = unsafe { *scores.add(ki) };
            let vp = unsafe { v_base.add(ki * kv_stride + d) };
            o0 = vfmaq_n_f32(o0, unsafe { vld1q_f32(vp) }, w);
        }
        unsafe { vst1q_f32(op.add(d), o0) };
        d += 4;
    }
    while d < head_dim {
        let mut o0 = 0.0f32;
        for ki in 0..kv_len {
            o0 += unsafe { *scores.add(ki) * *v_base.add(ki * kv_stride + d) };
        }
        unsafe { *op.add(d) = o0 };
        d += 1;
    }
}

/// Single-query NEON attention over contiguous FP16 KV cache `[kv_len, head_dim]`
/// using hardware `fcvtl`/`fcvtl2` conversion. Keeps all 16 output registers
/// resident when `head_dim == 64`.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn attn_row_f16_kv_neon(
    qp: *const f32,
    k_f16_contig: *const u16,
    v_f16_contig: *const u16,
    kv_len: usize,
    head_dim: usize,
    scale: f32,
    op: *mut f32,
    scores: *mut f32,
) {
    if kv_len == 0 {
        unsafe { zero_f32_neon(op, head_dim) };
        return;
    }

    // 1. Q·K^T with hardware fcvtl/fcvtl2
    let mut max_v = f32::NEG_INFINITY;
    for ki in 0..kv_len {
        let kp = unsafe { k_f16_contig.add(ki * head_dim) };
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let mut d = 0usize;
        while d + 8 <= head_dim {
            let h = unsafe { vld1q_u16(kp.add(d)) };
            let (k0, k1) = unsafe { f16x8_to_f32x4x2_neon(h) };
            acc0 = vfmaq_f32(acc0, k0, unsafe { vld1q_f32(qp.add(d)) });
            acc1 = vfmaq_f32(acc1, k1, unsafe { vld1q_f32(qp.add(d + 4)) });
            d += 8;
        }
        let mut s = vaddvq_f32(vaddq_f32(acc0, acc1));
        while d < head_dim {
            s += unsafe { *qp.add(d) * f16_to_f32(*kp.add(d)) };
            d += 1;
        }
        s *= scale;
        unsafe { *scores.add(ki) = s };
        if s > max_v {
            max_v = s;
        }
    }

    // 2. Softmax
    unsafe { softmax_with_max_neon(scores, kv_len, max_v) };

    // 3. P·V with hardware fcvtl/fcvtl2
    if head_dim == 64 {
        let mut o0 = vdupq_n_f32(0.0);
        let mut o1 = vdupq_n_f32(0.0);
        let mut o2 = vdupq_n_f32(0.0);
        let mut o3 = vdupq_n_f32(0.0);
        let mut o4 = vdupq_n_f32(0.0);
        let mut o5 = vdupq_n_f32(0.0);
        let mut o6 = vdupq_n_f32(0.0);
        let mut o7 = vdupq_n_f32(0.0);
        let mut o8 = vdupq_n_f32(0.0);
        let mut o9 = vdupq_n_f32(0.0);
        let mut o10 = vdupq_n_f32(0.0);
        let mut o11 = vdupq_n_f32(0.0);
        let mut o12 = vdupq_n_f32(0.0);
        let mut o13 = vdupq_n_f32(0.0);
        let mut o14 = vdupq_n_f32(0.0);
        let mut o15 = vdupq_n_f32(0.0);
        for ki in 0..kv_len {
            let w = unsafe { *scores.add(ki) };
            let vp = unsafe { v_f16_contig.add(ki * 64) };
            let (v0, v1) = unsafe { f16x8_to_f32x4x2_neon(vld1q_u16(vp)) };
            let (v2, v3) = unsafe { f16x8_to_f32x4x2_neon(vld1q_u16(vp.add(8))) };
            let (v4, v5) = unsafe { f16x8_to_f32x4x2_neon(vld1q_u16(vp.add(16))) };
            let (v6, v7) = unsafe { f16x8_to_f32x4x2_neon(vld1q_u16(vp.add(24))) };
            let (v8, v9) = unsafe { f16x8_to_f32x4x2_neon(vld1q_u16(vp.add(32))) };
            let (v10, v11) = unsafe { f16x8_to_f32x4x2_neon(vld1q_u16(vp.add(40))) };
            let (v12, v13) = unsafe { f16x8_to_f32x4x2_neon(vld1q_u16(vp.add(48))) };
            let (v14, v15) = unsafe { f16x8_to_f32x4x2_neon(vld1q_u16(vp.add(56))) };
            o0 = vfmaq_n_f32(o0, v0, w);
            o1 = vfmaq_n_f32(o1, v1, w);
            o2 = vfmaq_n_f32(o2, v2, w);
            o3 = vfmaq_n_f32(o3, v3, w);
            o4 = vfmaq_n_f32(o4, v4, w);
            o5 = vfmaq_n_f32(o5, v5, w);
            o6 = vfmaq_n_f32(o6, v6, w);
            o7 = vfmaq_n_f32(o7, v7, w);
            o8 = vfmaq_n_f32(o8, v8, w);
            o9 = vfmaq_n_f32(o9, v9, w);
            o10 = vfmaq_n_f32(o10, v10, w);
            o11 = vfmaq_n_f32(o11, v11, w);
            o12 = vfmaq_n_f32(o12, v12, w);
            o13 = vfmaq_n_f32(o13, v13, w);
            o14 = vfmaq_n_f32(o14, v14, w);
            o15 = vfmaq_n_f32(o15, v15, w);
        }
        unsafe {
            vst1q_f32(op, o0);
            vst1q_f32(op.add(4), o1);
            vst1q_f32(op.add(8), o2);
            vst1q_f32(op.add(12), o3);
            vst1q_f32(op.add(16), o4);
            vst1q_f32(op.add(20), o5);
            vst1q_f32(op.add(24), o6);
            vst1q_f32(op.add(28), o7);
            vst1q_f32(op.add(32), o8);
            vst1q_f32(op.add(36), o9);
            vst1q_f32(op.add(40), o10);
            vst1q_f32(op.add(44), o11);
            vst1q_f32(op.add(48), o12);
            vst1q_f32(op.add(52), o13);
            vst1q_f32(op.add(56), o14);
            vst1q_f32(op.add(60), o15);
        }
        return;
    }

    let mut d = 0usize;
    while d + 16 <= head_dim {
        let mut o0 = vdupq_n_f32(0.0);
        let mut o1 = vdupq_n_f32(0.0);
        let mut o2 = vdupq_n_f32(0.0);
        let mut o3 = vdupq_n_f32(0.0);
        for ki in 0..kv_len {
            let w = unsafe { *scores.add(ki) };
            let vp = unsafe { v_f16_contig.add(ki * head_dim + d) };
            let (v0, v1) = unsafe { f16x8_to_f32x4x2_neon(vld1q_u16(vp)) };
            let (v2, v3) = unsafe { f16x8_to_f32x4x2_neon(vld1q_u16(vp.add(8))) };
            o0 = vfmaq_n_f32(o0, v0, w);
            o1 = vfmaq_n_f32(o1, v1, w);
            o2 = vfmaq_n_f32(o2, v2, w);
            o3 = vfmaq_n_f32(o3, v3, w);
        }
        unsafe {
            vst1q_f32(op.add(d), o0);
            vst1q_f32(op.add(d + 4), o1);
            vst1q_f32(op.add(d + 8), o2);
            vst1q_f32(op.add(d + 12), o3);
        }
        d += 16;
    }
    while d + 8 <= head_dim {
        let mut o0 = vdupq_n_f32(0.0);
        let mut o1 = vdupq_n_f32(0.0);
        for ki in 0..kv_len {
            let w = unsafe { *scores.add(ki) };
            let vp = unsafe { v_f16_contig.add(ki * head_dim + d) };
            let (v0, v1) = unsafe { f16x8_to_f32x4x2_neon(vld1q_u16(vp)) };
            o0 = vfmaq_n_f32(o0, v0, w);
            o1 = vfmaq_n_f32(o1, v1, w);
        }
        unsafe {
            vst1q_f32(op.add(d), o0);
            vst1q_f32(op.add(d + 4), o1);
        }
        d += 8;
    }
    while d < head_dim {
        let mut o0 = 0.0f32;
        for ki in 0..kv_len {
            o0 += unsafe { *scores.add(ki) * f16_to_f32(*v_f16_contig.add(ki * head_dim + d)) };
        }
        unsafe { *op.add(d) = o0 };
        d += 1;
    }
}

/// Helper: compute `qu = q + u_row`, `qv = q + pv_row` using NEON.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn build_qu_qv_neon(
    q_row: *const f32,
    u_row: *const f32,
    pv_row: *const f32,
    qu: *mut f32,
    qv: *mut f32,
    head_dim: usize,
) {
    let mut c = 0usize;
    while c + 4 <= head_dim {
        let qv_r = unsafe { vld1q_f32(q_row.add(c)) };
        let uv_r = unsafe { vld1q_f32(u_row.add(c)) };
        let pvv_r = unsafe { vld1q_f32(pv_row.add(c)) };
        unsafe {
            vst1q_f32(qu.add(c), vaddq_f32(qv_r, uv_r));
            vst1q_f32(qv.add(c), vaddq_f32(qv_r, pvv_r));
        }
        c += 4;
    }
    while c < head_dim {
        unsafe {
            let qv_s = *q_row.add(c);
            *qu.add(c) = qv_s + *u_row.add(c);
            *qv.add(c) = qv_s + *pv_row.add(c);
        }
        c += 1;
    }
}

/// Helper: compute 4 dot products `(qv0..qv3) · p_contig[pi]` for `pi in p_lo..p_hi`.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn dot4_row_neon(
    q0: *const f32,
    q1: *const f32,
    q2: *const f32,
    q3: *const f32,
    x: *const f32,
    head_dim: usize,
) -> (f32, f32, f32, f32) {
    let mut a00 = vdupq_n_f32(0.0);
    let mut a01 = vdupq_n_f32(0.0);
    let mut a10 = vdupq_n_f32(0.0);
    let mut a11 = vdupq_n_f32(0.0);
    let mut a20 = vdupq_n_f32(0.0);
    let mut a21 = vdupq_n_f32(0.0);
    let mut a30 = vdupq_n_f32(0.0);
    let mut a31 = vdupq_n_f32(0.0);
    let mut d = 0usize;
    while d + 8 <= head_dim {
        let x0 = unsafe { vld1q_f32(x.add(d)) };
        let x1 = unsafe { vld1q_f32(x.add(d + 4)) };
        a00 = vfmaq_f32(a00, x0, unsafe { vld1q_f32(q0.add(d)) });
        a01 = vfmaq_f32(a01, x1, unsafe { vld1q_f32(q0.add(d + 4)) });
        a10 = vfmaq_f32(a10, x0, unsafe { vld1q_f32(q1.add(d)) });
        a11 = vfmaq_f32(a11, x1, unsafe { vld1q_f32(q1.add(d + 4)) });
        a20 = vfmaq_f32(a20, x0, unsafe { vld1q_f32(q2.add(d)) });
        a21 = vfmaq_f32(a21, x1, unsafe { vld1q_f32(q2.add(d + 4)) });
        a30 = vfmaq_f32(a30, x0, unsafe { vld1q_f32(q3.add(d)) });
        a31 = vfmaq_f32(a31, x1, unsafe { vld1q_f32(q3.add(d + 4)) });
        d += 8;
    }
    if d + 4 <= head_dim {
        let x0 = unsafe { vld1q_f32(x.add(d)) };
        a00 = vfmaq_f32(a00, x0, unsafe { vld1q_f32(q0.add(d)) });
        a10 = vfmaq_f32(a10, x0, unsafe { vld1q_f32(q1.add(d)) });
        a20 = vfmaq_f32(a20, x0, unsafe { vld1q_f32(q2.add(d)) });
        a30 = vfmaq_f32(a30, x0, unsafe { vld1q_f32(q3.add(d)) });
        d += 4;
    }
    let mut s0 = vaddvq_f32(vaddq_f32(a00, a01));
    let mut s1 = vaddvq_f32(vaddq_f32(a10, a11));
    let mut s2 = vaddvq_f32(vaddq_f32(a20, a21));
    let mut s3 = vaddvq_f32(vaddq_f32(a30, a31));
    while d < head_dim {
        let xv = unsafe { *x.add(d) };
        unsafe {
            s0 += xv * *q0.add(d);
            s1 += xv * *q1.add(d);
            s2 += xv * *q2.add(d);
            s3 += xv * *q3.add(d);
        }
        d += 1;
    }
    (s0, s1, s2, s3)
}

/// Parakeet contiguous 4-query-tiled relative-position multi-head self-attention
/// for query range `q0..q1` of one head.
///
/// `k_contig`: `[tv, head_dim]`, `v_contig`: `[tv, head_dim]`, `p_contig`: `[pos_len, head_dim]`.
/// Supports both full attention (`local_window == None`) and local-window attention
/// (`local_window == Some((w_left, w_right))`).
///
/// Minimum required `scratch.len()`: `4 * tv.max(1)`.
/// Passing `4 * tv.max(1) + 4 * pos_len` avoids temporary allocation when `pos_len > 512`.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn rel_pos_mhsa_block_neon(
    q_base: *const f32,
    q_stride: usize,
    k_contig: *const f32,
    v_contig: *const f32,
    p_contig: *const f32,
    u_row: *const f32,
    pv_row: *const f32,
    t_enc: usize,
    tv: usize,
    pos_len: usize,
    q0: usize,
    q1: usize,
    head_dim: usize,
    scale: f32,
    local_window: Option<(usize, usize)>,
    out_base: *mut f32,
    out_stride: usize,
    scratch: &mut [f32],
) {
    if q0 >= q1 {
        return;
    }
    if tv == 0 {
        for qi in q0..q1 {
            unsafe { zero_f32_neon(out_base.add(qi * out_stride), head_dim) };
        }
        return;
    }

    let scores_need = 4 * tv;
    assert!(
        scratch.len() >= scores_need,
        "rel_pos_mhsa_block_neon: scratch too small ({} < {scores_need})",
        scratch.len()
    );
    let (scores4_slice, rest_scratch) = scratch.split_at_mut(scores_need);
    let scores4 = scores4_slice.as_mut_ptr();

    // Small stack buffers for typical head_dim <= 128 and pos_len <= 512.
    let mut qu_stack = [0.0f32; 4 * 128];
    let mut qv_stack = [0.0f32; 4 * 128];
    let mut qu_heap = Vec::new();
    let mut qv_heap = Vec::new();
    let (qu_buf, qv_buf): (&mut [f32], &mut [f32]) = if head_dim <= 128 {
        (&mut qu_stack[..4 * head_dim], &mut qv_stack[..4 * head_dim])
    } else {
        qu_heap.resize(4 * head_dim, 0.0);
        qv_heap.resize(4 * head_dim, 0.0);
        (&mut qu_heap, &mut qv_heap)
    };

    let pos_need = 4 * pos_len;
    let mut pos_stack = [0.0f32; 4 * 512];
    let mut pos_heap = Vec::new();
    let pos_scores_ptr = if rest_scratch.len() >= pos_need {
        rest_scratch.as_mut_ptr()
    } else if pos_len <= 512 {
        pos_stack.as_mut_ptr()
    } else {
        pos_heap.resize(pos_need, 0.0);
        pos_heap.as_mut_ptr()
    };

    let qu0 = qu_buf.as_mut_ptr();
    let qu1 = unsafe { qu0.add(head_dim) };
    let qu2 = unsafe { qu1.add(head_dim) };
    let qu3 = unsafe { qu2.add(head_dim) };
    let qv0 = qv_buf.as_mut_ptr();
    let qv1 = unsafe { qv0.add(head_dim) };
    let qv2 = unsafe { qv1.add(head_dim) };
    let qv3 = unsafe { qv2.add(head_dim) };

    let s0 = scores4;
    let s1 = unsafe { scores4.add(tv) };
    let s2 = unsafe { scores4.add(2 * tv) };
    let s3 = unsafe { scores4.add(3 * tv) };

    let ps0 = pos_scores_ptr;
    let ps1 = unsafe { pos_scores_ptr.add(pos_len) };
    let ps2 = unsafe { pos_scores_ptr.add(2 * pos_len) };
    let ps3 = unsafe { pos_scores_ptr.add(3 * pos_len) };

    let mut qi = q0;
    while qi + 4 <= q1 {
        unsafe {
            build_qu_qv_neon(q_base.add(qi * q_stride), u_row, pv_row, qu0, qv0, head_dim);
            build_qu_qv_neon(q_base.add((qi + 1) * q_stride), u_row, pv_row, qu1, qv1, head_dim);
            build_qu_qv_neon(q_base.add((qi + 2) * q_stride), u_row, pv_row, qu2, qv2, head_dim);
            build_qu_qv_neon(q_base.add((qi + 3) * q_stride), u_row, pv_row, qu3, qv3, head_dim);
        }

        let o0 = unsafe { out_base.add(qi * out_stride) };
        let o1 = unsafe { o0.add(out_stride) };
        let o2 = unsafe { o1.add(out_stride) };
        let o3 = unsafe { o2.add(out_stride) };

        if let Some((w_left, w_right)) = local_window {
            let ks = [
                qi.saturating_sub(w_left),
                (qi + 1).saturating_sub(w_left),
                (qi + 2).saturating_sub(w_left),
                (qi + 3).saturating_sub(w_left),
            ];
            let ke = [
                (qi + w_right + 1).min(tv),
                (qi + 1 + w_right + 1).min(tv),
                (qi + 2 + w_right + 1).min(tv),
                (qi + 3 + w_right + 1).min(tv),
            ];
            let union_start = ks[0].min(ks[1]).min(ks[2]).min(ks[3]);
            let union_end = ke[0].max(ke[1]).max(ke[2]).max(ke[3]);

            if union_start >= union_end {
                unsafe {
                    zero_f32_neon(o0, head_dim);
                    zero_f32_neon(o1, head_dim);
                    zero_f32_neon(o2, head_dim);
                    zero_f32_neon(o3, head_dim);
                }
                qi += 4;
                continue;
            }

            // Precompute position scores over [0, (w_left + w_right + 1).min(pos_len)).
            let p_hi = (w_left + w_right + 1).min(pos_len);
            for pi in 0..p_hi {
                let (p0, p1, p2, p3) =
                    unsafe { dot4_row_neon(qv0, qv1, qv2, qv3, p_contig.add(pi * head_dim), head_dim) };
                unsafe {
                    *ps0.add(pi) = p0;
                    *ps1.add(pi) = p1;
                    *ps2.add(pi) = p2;
                    *ps3.add(pi) = p3;
                }
            }

            let mut maxs = [f32::NEG_INFINITY; 4];
            let sp = [s0, s1, s2, s3];
            let psp = [ps0, ps1, ps2, ps3];

            for ki in union_start..union_end {
                let (c0, c1, c2, c3) =
                    unsafe { dot4_row_neon(qu0, qu1, qu2, qu3, k_contig.add(ki * head_dim), head_dim) };
                let cs = [c0, c1, c2, c3];
                for r in 0..4 {
                    if ki >= ks[r] && ki < ke[r] {
                        let pi = w_left + ki - (qi + r);
                        let pos_s = if pi < pos_len {
                            unsafe { *psp[r].add(pi) }
                        } else {
                            0.0
                        };
                        let sc = (cs[r] + pos_s) * scale;
                        unsafe { *sp[r].add(ki) = sc };
                        if sc > maxs[r] {
                            maxs[r] = sc;
                        }
                    }
                }
            }

            // Softmax each query strictly over its [ks[r], ke[r]) band, then zero out
            // the remaining union slots so the tiled 4-query P·V only traverses union.
            for r in 0..4 {
                if ks[r] < ke[r] {
                    unsafe { softmax_with_max_neon(sp[r].add(ks[r]), ke[r] - ks[r], maxs[r]) };
                }
                for ki in union_start..ks[r].min(union_end) {
                    unsafe { *sp[r].add(ki) = 0.0 };
                }
                for ki in ke[r].max(union_start)..union_end {
                    unsafe { *sp[r].add(ki) = 0.0 };
                }
            }

            unsafe {
                pv_4q_contiguous_neon(
                    scores4,
                    tv,
                    v_contig,
                    union_start,
                    union_end,
                    head_dim,
                    o0,
                    o1,
                    o2,
                    o3,
                );
            }
        } else {
            // Full attention: pos index pi = (t_enc - 1) + ki - (qi + r).
            let p_base = t_enc.saturating_sub(1);
            let p_lo = p_base.saturating_sub(qi + 3);
            let p_hi = (p_base + tv.saturating_sub(1)).saturating_sub(qi).saturating_add(1).min(pos_len);
            for pi in p_lo..p_hi {
                let (p0, p1, p2, p3) =
                    unsafe { dot4_row_neon(qv0, qv1, qv2, qv3, p_contig.add(pi * head_dim), head_dim) };
                unsafe {
                    *ps0.add(pi) = p0;
                    *ps1.add(pi) = p1;
                    *ps2.add(pi) = p2;
                    *ps3.add(pi) = p3;
                }
            }

            let mut max0 = f32::NEG_INFINITY;
            let mut max1 = f32::NEG_INFINITY;
            let mut max2 = f32::NEG_INFINITY;
            let mut max3 = f32::NEG_INFINITY;
            for ki in 0..tv {
                let (c0, c1, c2, c3) =
                    unsafe { dot4_row_neon(qu0, qu1, qu2, qu3, k_contig.add(ki * head_dim), head_dim) };
                let pi0 = (p_base + ki).wrapping_sub(qi);
                let pi1 = (p_base + ki).wrapping_sub(qi + 1);
                let pi2 = (p_base + ki).wrapping_sub(qi + 2);
                let pi3 = (p_base + ki).wrapping_sub(qi + 3);
                let sc0 = (c0 + if pi0 < pos_len { unsafe { *ps0.add(pi0) } } else { 0.0 }) * scale;
                let sc1 = (c1 + if pi1 < pos_len { unsafe { *ps1.add(pi1) } } else { 0.0 }) * scale;
                let sc2 = (c2 + if pi2 < pos_len { unsafe { *ps2.add(pi2) } } else { 0.0 }) * scale;
                let sc3 = (c3 + if pi3 < pos_len { unsafe { *ps3.add(pi3) } } else { 0.0 }) * scale;
                unsafe {
                    *s0.add(ki) = sc0;
                    *s1.add(ki) = sc1;
                    *s2.add(ki) = sc2;
                    *s3.add(ki) = sc3;
                }
                if sc0 > max0 {
                    max0 = sc0;
                }
                if sc1 > max1 {
                    max1 = sc1;
                }
                if sc2 > max2 {
                    max2 = sc2;
                }
                if sc3 > max3 {
                    max3 = sc3;
                }
            }

            unsafe {
                softmax_with_max_neon(s0, tv, max0);
                softmax_with_max_neon(s1, tv, max1);
                softmax_with_max_neon(s2, tv, max2);
                softmax_with_max_neon(s3, tv, max3);
                pv_4q_contiguous_neon(scores4, tv, v_contig, 0, tv, head_dim, o0, o1, o2, o3);
            }
        }

        qi += 4;
    }

    // Remainder 1..3 queries.
    while qi < q1 {
        unsafe {
            build_qu_qv_neon(q_base.add(qi * q_stride), u_row, pv_row, qu0, qv0, head_dim);
        }
        let op = unsafe { out_base.add(qi * out_stride) };
        let (k_start, k_end) = match local_window {
            Some((w_left, w_right)) => (qi.saturating_sub(w_left), (qi + w_right + 1).min(tv)),
            None => (0, tv),
        };
        if k_start >= k_end {
            unsafe { zero_f32_neon(op, head_dim) };
            qi += 1;
            continue;
        }

        let mut max_v = f32::NEG_INFINITY;
        if let Some((w_left, _w_right)) = local_window {
            for ki in k_start..k_end {
                let pi = w_left + ki - qi;
                let content = unsafe { dot_f32_neon(qu0, k_contig.add(ki * head_dim), head_dim) };
                let pos_s = if pi < pos_len {
                    unsafe { dot_f32_neon(qv0, p_contig.add(pi * head_dim), head_dim) }
                } else {
                    0.0
                };
                let sc = (content + pos_s) * scale;
                unsafe { *s0.add(ki) = sc };
                if sc > max_v {
                    max_v = sc;
                }
            }
        } else {
            let p_base = t_enc.saturating_sub(1);
            let p_lo = p_base.saturating_sub(qi);
            let p_hi = (p_base + tv.saturating_sub(1)).saturating_sub(qi).saturating_add(1).min(pos_len);
            for pi in p_lo..p_hi {
                unsafe { *ps0.add(pi) = dot_f32_neon(qv0, p_contig.add(pi * head_dim), head_dim) };
            }
            for ki in 0..tv {
                let content = unsafe { dot_f32_neon(qu0, k_contig.add(ki * head_dim), head_dim) };
                let pi = (p_base + ki).wrapping_sub(qi);
                let pos_s = if pi < pos_len {
                    unsafe { *ps0.add(pi) }
                } else {
                    0.0
                };
                let sc = (content + pos_s) * scale;
                unsafe { *s0.add(ki) = sc };
                if sc > max_v {
                    max_v = sc;
                }
            }
        }

        unsafe { softmax_with_max_neon(s0.add(k_start), k_end - k_start, max_v) };

        let mut d = 0usize;
        while d + 16 <= head_dim {
            let mut a0 = vdupq_n_f32(0.0);
            let mut a1 = vdupq_n_f32(0.0);
            let mut a2 = vdupq_n_f32(0.0);
            let mut a3 = vdupq_n_f32(0.0);
            for ki in k_start..k_end {
                let w = unsafe { *s0.add(ki) };
                let vp = unsafe { v_contig.add(ki * head_dim + d) };
                a0 = vfmaq_n_f32(a0, unsafe { vld1q_f32(vp) }, w);
                a1 = vfmaq_n_f32(a1, unsafe { vld1q_f32(vp.add(4)) }, w);
                a2 = vfmaq_n_f32(a2, unsafe { vld1q_f32(vp.add(8)) }, w);
                a3 = vfmaq_n_f32(a3, unsafe { vld1q_f32(vp.add(12)) }, w);
            }
            unsafe {
                vst1q_f32(op.add(d), a0);
                vst1q_f32(op.add(d + 4), a1);
                vst1q_f32(op.add(d + 8), a2);
                vst1q_f32(op.add(d + 12), a3);
            }
            d += 16;
        }
        while d + 4 <= head_dim {
            let mut a0 = vdupq_n_f32(0.0);
            for ki in k_start..k_end {
                let w = unsafe { *s0.add(ki) };
                let vp = unsafe { v_contig.add(ki * head_dim + d) };
                a0 = vfmaq_n_f32(a0, unsafe { vld1q_f32(vp) }, w);
            }
            unsafe { vst1q_f32(op.add(d), a0) };
            d += 4;
        }
        while d < head_dim {
            let mut a0 = 0.0f32;
            for ki in k_start..k_end {
                a0 += unsafe { *s0.add(ki) * *v_contig.add(ki * head_dim + d) };
            }
            unsafe { *op.add(d) = a0 };
            d += 1;
        }

        qi += 1;
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg_vec(seed: u64, n: usize, scale: f32) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((s >> 33) as f32) / (u32::MAX as f32 / 2.0) - 1.0;
                u * scale
            })
            .collect()
    }

    fn assert_close(a: &[f32], b: &[f32], atol: f32, rtol: f32, label: &str) {
        assert_eq!(a.len(), b.len(), "{label}: length mismatch");
        for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            let diff = (x - y).abs();
            let tol = atol + rtol * y.abs();
            assert!(
                diff <= tol,
                "{label}[{i}]: got {x}, expected {y} (diff={diff}, tol={tol})"
            );
        }
    }

    #[test]
    fn test_exp_ps_neon_range() {
        let mut max_rel = 0.0f32;
        let mut x = -88.0f32;
        while x <= 88.0 {
            let got = unsafe {
                let v = exp_ps_neon(vdupq_n_f32(x));
                let mut out = [0.0f32; 4];
                vst1q_f32(out.as_mut_ptr(), v);
                out[0]
            };
            let exp_ref = x.exp();
            if exp_ref > f32::MIN_POSITIVE {
                let rel = (got - exp_ref).abs() / exp_ref;
                if rel > max_rel {
                    max_rel = rel;
                }
                assert!(
                    rel < 1e-6,
                    "exp({x}): got {got}, ref {exp_ref}, rel={rel}"
                );
            } else {
                // Subnormal region: check tight absolute error.
                assert!(
                    (got - exp_ref).abs() < 1e-39,
                    "exp({x}) subnormal: got {got}, ref {exp_ref}"
                );
            }
            x += 0.25;
        }
        assert!(max_rel < 1e-6, "max_rel={max_rel}");
    }

    #[test]
    fn test_sigmoid_silu_gelu_erf_neon() {
        let xs = lcg_vec(1, 256, 8.0);
        let mut sig_got = vec![0.0f32; xs.len()];
        let mut silu_got = vec![0.0f32; xs.len()];
        let mut gelu_got = vec![0.0f32; xs.len()];
        unsafe {
            for i in (0..xs.len()).step_by(4) {
                let v = vld1q_f32(xs.as_ptr().add(i));
                vst1q_f32(sig_got.as_mut_ptr().add(i), sigmoid_ps_neon(v));
                vst1q_f32(silu_got.as_mut_ptr().add(i), silu_ps_neon(v));
                vst1q_f32(gelu_got.as_mut_ptr().add(i), gelu_erf_ps_neon(v));
            }
        }
        let sig_ref: Vec<f32> = xs.iter().map(|&x| sigmoid_scalar(x)).collect();
        let silu_ref: Vec<f32> = xs.iter().map(|&x| silu_scalar(x)).collect();
        let gelu_ref: Vec<f32> = xs.iter().map(|&x| gelu_erf_scalar(x)).collect();
        assert_close(&sig_got, &sig_ref, 1e-6, 1e-6, "sigmoid");
        assert_close(&silu_got, &silu_ref, 1e-6, 1e-6, "silu");
        assert_close(&gelu_got, &gelu_ref, 1e-5, 1e-6, "gelu_erf");
    }

    #[test]
    fn test_rms_norm_tiny_eps() {
        for &dim in &[1usize, 3, 4, 7, 64, 515] {
            let src = lcg_vec(2 + dim as u64, dim, 1e-4);
            let w = lcg_vec(3 + dim as u64, dim, 2.0);
            let eps = 2.441_406_25e-10_f64 as f32;
            let inv_dim = 1.0f64 / dim as f64;
            let eps64 = f64::from(eps);

            let mut out = vec![0.0f32; dim];
            unsafe {
                rms_norm_row_neon(src.as_ptr(), w.as_ptr(), out.as_mut_ptr(), inv_dim, eps64, dim);
            }
            let sum_sq: f64 = src.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
            let inv_rms = (1.0f64 / (sum_sq * inv_dim + eps64).sqrt()) as f32;
            let ref_out: Vec<f32> = (0..dim).map(|i| src[i] * inv_rms * w[i]).collect();
            assert_close(&out, &ref_out, 1e-6, 1e-6, "rms_norm_row_neon");

            // In-place parity
            let mut inplace = src.clone();
            unsafe {
                rms_norm_row_neon(
                    inplace.as_ptr(),
                    w.as_ptr(),
                    inplace.as_mut_ptr(),
                    inv_dim,
                    eps64,
                    dim,
                );
            }
            assert_close(&inplace, &ref_out, 1e-6, 1e-6, "rms_norm_row_neon_inplace");
        }
    }

    #[test]
    fn test_layer_norm_and_fused_add_ln() {
        for &dim in &[1usize, 5, 16, 384, 513] {
            let x = lcg_vec(10 + dim as u64, dim, 3.0);
            let res = lcg_vec(20 + dim as u64, dim, 2.0);
            let w = lcg_vec(30 + dim as u64, dim, 1.5);
            let b = lcg_vec(40 + dim as u64, dim, 0.5);
            let eps64 = 1.0e-5f64;
            let inv_dim = 1.0f64 / dim as f64;

            let mut out = vec![0.0f32; dim];
            unsafe {
                layer_norm_row_neon(
                    x.as_ptr(),
                    w.as_ptr(),
                    b.as_ptr(),
                    out.as_mut_ptr(),
                    inv_dim,
                    eps64,
                    dim,
                );
            }
            let mean: f64 = x.iter().map(|&v| f64::from(v)).sum::<f64>() * inv_dim;
            let var: f64 = x
                .iter()
                .map(|&v| {
                    let d = f64::from(v) - mean;
                    d * d
                })
                .sum::<f64>()
                * inv_dim;
            let inv_std = (1.0 / (var + eps64).sqrt()) as f32;
            let ref_out: Vec<f32> = (0..dim)
                .map(|i| ((f64::from(x[i]) - mean) as f32 * inv_std) * w[i] + b[i])
                .collect();
            assert_close(&out, &ref_out, 1e-5, 1e-5, "layer_norm_row_neon");

            for &scale in &[1.0f32, 0.5f32] {
                let mut xf = x.clone();
                let mut dst = vec![0.0f32; dim];
                unsafe {
                    add_scaled_layer_norm_row_neon(
                        xf.as_mut_ptr(),
                        res.as_ptr(),
                        scale,
                        w.as_ptr(),
                        b.as_ptr(),
                        dst.as_mut_ptr(),
                        inv_dim,
                        eps64,
                        dim,
                    );
                }
                let x_ref: Vec<f32> = (0..dim).map(|i| x[i] + res[i] * scale).collect();
                assert_close(&xf, &x_ref, 1e-6, 1e-6, "fused_ln_x");
                let mean2: f64 = x_ref.iter().map(|&v| f64::from(v)).sum::<f64>() * inv_dim;
                let var2: f64 = x_ref
                    .iter()
                    .map(|&v| {
                        let d = f64::from(v) - mean2;
                        d * d
                    })
                    .sum::<f64>()
                    * inv_dim;
                let inv_std2 = (1.0 / (var2 + eps64).sqrt()) as f32;
                let dst_ref: Vec<f32> = (0..dim)
                    .map(|i| ((f64::from(x_ref[i]) - mean2) as f32 * inv_std2) * w[i] + b[i])
                    .collect();
                assert_close(&dst, &dst_ref, 1e-5, 1e-5, "fused_ln_dst");
            }
        }
    }

    #[test]
    fn test_activations_and_relu_nan() {
        let n = 37usize;
        let base = lcg_vec(55, n, 4.0);
        let up = lcg_vec(56, n, 2.0);

        let mut a = base.clone();
        unsafe { silu_inplace_neon(a.as_mut_ptr(), n) };
        let a_ref: Vec<f32> = base.iter().map(|&x| silu_scalar(x)).collect();
        assert_close(&a, &a_ref, 1e-6, 1e-6, "silu_inplace");

        let mut g = base.clone();
        unsafe { gelu_erf_inplace_neon(g.as_mut_ptr(), n) };
        let g_ref: Vec<f32> = base.iter().map(|&x| gelu_erf_scalar(x)).collect();
        assert_close(&g, &g_ref, 1e-5, 1e-6, "gelu_erf_inplace");

        let mut sw = vec![0.0f32; n];
        unsafe { swiglu_split_neon(base.as_ptr(), up.as_ptr(), sw.as_mut_ptr(), n) };
        let sw_ref: Vec<f32> = (0..n).map(|i| silu_scalar(base[i]) * up[i]).collect();
        assert_close(&sw, &sw_ref, 1e-6, 1e-6, "swiglu_split");

        let rows = 3;
        let dim = 19;
        let gx = lcg_vec(57, rows * 2 * dim, 3.0);
        let mut go = vec![0.0f32; rows * dim];
        unsafe { glu_rows_neon(gx.as_ptr(), go.as_mut_ptr(), rows, dim) };
        let mut go_ref = vec![0.0f32; rows * dim];
        for r in 0..rows {
            for i in 0..dim {
                go_ref[r * dim + i] = gx[r * 2 * dim + i] * sigmoid_scalar(gx[r * 2 * dim + dim + i]);
            }
        }
        assert_close(&go, &go_ref, 1e-6, 1e-6, "glu_rows");

        let mut d1 = base.clone();
        unsafe { add_scaled_inplace_neon(d1.as_mut_ptr(), up.as_ptr(), 0.75, n) };
        let d1_ref: Vec<f32> = (0..n).map(|i| base[i] + up[i] * 0.75).collect();
        assert_close(&d1, &d1_ref, 1e-6, 1e-6, "add_scaled_inplace");

        let mut d2 = base.clone();
        unsafe { add_inplace_neon(d2.as_mut_ptr(), up.as_ptr(), n) };
        let d2_ref: Vec<f32> = (0..n).map(|i| base[i] + up[i]).collect();
        assert_close(&d2, &d2_ref, 1e-6, 1e-6, "add_inplace");

        let mut r = vec![-1.0, 0.0, 1.5, f32::NAN, -0.0, -5.0, 2.0, f32::NAN, -2.0, 3.0, -0.1, 0.1, -9.0, 9.0, f32::INFINITY, f32::NEG_INFINITY, -3.0, f32::NAN, 4.0];
        let mut r_ref = r.clone();
        for v in &mut r_ref {
            if *v < 0.0 {
                *v = 0.0;
            }
        }
        unsafe { relu_inplace_neon(r.as_mut_ptr(), r.len()) };
        for i in 0..r.len() {
            if r_ref[i].is_nan() {
                assert!(r[i].is_nan(), "relu NaN lost at {i}");
            } else {
                assert_eq!(r[i].to_bits(), r_ref[i].to_bits(), "relu mismatch at {i}");
            }
        }

        let mut sm = lcg_vec(58, 35, 5.0);
        let mut sm_ref = sm.clone();
        let max_v = sm_ref.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum_e: f32 = sm_ref.iter().map(|&x| (x - max_v).exp()).sum();
        for v in &mut sm_ref {
            *v = (*v - max_v).exp() / sum_e;
        }
        unsafe { softmax_inplace_neon(sm.as_mut_ptr(), sm.len()) };
        assert_close(&sm, &sm_ref, 1e-6, 1e-5, "softmax_inplace");
    }

    #[test]
    fn test_rope_and_f32_to_f16() {
        let (nt, nh, hd) = (4, 3, 14);
        let mut x = lcg_vec(60, nt * nh * hd, 2.0);
        let cos = lcg_vec(61, nt * hd, 1.0);
        let sin = lcg_vec(62, nt * hd, 1.0);
        let mut xref = x.clone();
        let half = hd / 2;
        for t in 0..nt {
            for h in 0..nh {
                let b = (t * nh + h) * hd;
                for i in 0..half {
                    let x1 = xref[b + i];
                    let x2 = xref[b + i + half];
                    let c = cos[t * hd + i];
                    let s = sin[t * hd + i];
                    xref[b + i] = x1 * c - x2 * s;
                    xref[b + i + half] = x2 * c + x1 * s;
                }
            }
        }
        unsafe { apply_rope_neox_inplace_neon(x.as_mut_ptr(), cos.as_ptr(), sin.as_ptr(), nt, nh, hd) };
        assert_close(&x, &xref, 1e-6, 1e-6, "rope_neox");

        let vals = lcg_vec(63, 21, 100.0);
        let mut h_got = vec![0u16; vals.len()];
        unsafe { f32_to_f16_slice_neon(vals.as_ptr(), h_got.as_mut_ptr(), vals.len()) };
        for (i, (&got, &v)) in h_got.iter().zip(vals.iter()).enumerate() {
            assert_eq!(got, f32_to_f16(v), "f32_to_f16 mismatch at {i} for {v}");
        }
    }

    #[test]
    fn test_conv_kernels() {
        // conv2d_3x3s2p1_neon: c_in == 1 (fast 4-oc path + remainder) and c_in == 3
        for &c_in in &[1usize, 3] {
            let (c_out, h_in, w_in) = (6usize, 13usize, 29usize);
            let h_out = (h_in + 2 - 3) / 2 + 1;
            let w_out = (w_in + 2 - 3) / 2 + 1;
            let inp = lcg_vec(70 + c_in as u64, c_in * h_in * w_in, 1.0);
            let w = lcg_vec(71 + c_in as u64, c_out * c_in * 9, 0.5);
            let b = lcg_vec(72 + c_in as u64, c_out, 0.25);
            let mut got = vec![0.0f32; c_out * h_out * w_out];
            let mut ref_out = vec![0.0f32; c_out * h_out * w_out];
            unsafe {
                conv2d_3x3s2p1_neon(
                    inp.as_ptr(),
                    w.as_ptr(),
                    Some(b.as_ptr()),
                    c_in,
                    h_in,
                    w_in,
                    h_out,
                    w_out,
                    0,
                    c_out,
                    got.as_mut_ptr(),
                );
            }
            for oc in 0..c_out {
                for oh in 0..h_out {
                    for ow in 0..w_out {
                        let mut acc = b[oc];
                        for ic in 0..c_in {
                            for ky in 0..3 {
                                let ih = (oh * 2) as isize - 1 + ky as isize;
                                if ih < 0 || ih >= h_in as isize {
                                    continue;
                                }
                                for kx in 0..3 {
                                    let iw = (ow * 2) as isize - 1 + kx as isize;
                                    if iw >= 0 && iw < w_in as isize {
                                        acc += inp[(ic * h_in + ih as usize) * w_in + iw as usize]
                                            * w[((oc * c_in + ic) * 3 + ky) * 3 + kx];
                                    }
                                }
                            }
                        }
                        ref_out[(oc * h_out + oh) * w_out + ow] = acc;
                    }
                }
            }
            assert_close(&got, &ref_out, 1e-5, 1e-5, "conv2d_3x3s2p1_neon");
        }

        // conv2d_dw_3x3s2p1_neon
        let (ch, h_in, w_in) = (5usize, 11usize, 27usize);
        let h_out = (h_in + 2 - 3) / 2 + 1;
        let w_out = (w_in + 2 - 3) / 2 + 1;
        let inp = lcg_vec(80, ch * h_in * w_in, 1.0);
        let w = lcg_vec(81, ch * 9, 0.5);
        let b = lcg_vec(82, ch, 0.2);
        let mut got = vec![0.0f32; ch * h_out * w_out];
        let mut ref_out = vec![0.0f32; ch * h_out * w_out];
        unsafe {
            conv2d_dw_3x3s2p1_neon(
                inp.as_ptr(),
                w.as_ptr(),
                Some(b.as_ptr()),
                h_in,
                w_in,
                h_out,
                w_out,
                0,
                ch,
                got.as_mut_ptr(),
            );
        }
        for c in 0..ch {
            for oh in 0..h_out {
                for ow in 0..w_out {
                    let mut acc = b[c];
                    for ky in 0..3 {
                        let ih = (oh * 2) as isize - 1 + ky as isize;
                        if ih < 0 || ih >= h_in as isize {
                            continue;
                        }
                        for kx in 0..3 {
                            let iw = (ow * 2) as isize - 1 + kx as isize;
                            if iw >= 0 && iw < w_in as isize {
                                acc += inp[(c * h_in + ih as usize) * w_in + iw as usize]
                                    * w[(c * 3 + ky) * 3 + kx];
                            }
                        }
                    }
                    ref_out[(c * h_out + oh) * w_out + ow] = acc;
                }
            }
        }
        assert_close(&got, &ref_out, 1e-5, 1e-5, "conv2d_dw_3x3s2p1_neon");

        // conv2d_pw1x1_neon
        let (ci, co, hw) = (7usize, 6usize, 23usize);
        let inp = lcg_vec(90, ci * hw, 1.0);
        let w = lcg_vec(91, co * ci, 0.5);
        let b = lcg_vec(92, co, 0.1);
        let mut got = vec![0.0f32; co * hw];
        let mut ref_out = vec![0.0f32; co * hw];
        unsafe {
            conv2d_pw1x1_neon(
                inp.as_ptr(),
                w.as_ptr(),
                Some(b.as_ptr()),
                ci,
                hw,
                0,
                co,
                got.as_mut_ptr(),
            );
        }
        for oc in 0..co {
            for p in 0..hw {
                let mut acc = b[oc];
                for ic in 0..ci {
                    acc += inp[ic * hw + p] * w[oc * ci + ic];
                }
                ref_out[oc * hw + p] = acc;
            }
        }
        assert_close(&got, &ref_out, 1e-5, 1e-5, "conv2d_pw1x1_neon");

        // dw_conv1d_bn_silu_neon_channels (tests 8-ch, 4-ch, 1-ch paths)
        for &ks in &[9usize, 19usize] {
            let (tv, ch) = (17usize, 13usize);
            let pad = (ks - 1) / 2;
            let inp = lcg_vec(100 + ks as u64, tv * ch, 1.0);
            let w = lcg_vec(101 + ks as u64, ch * ks, 0.3);
            let b = lcg_vec(102 + ks as u64, ch, 0.1);
            let a = lcg_vec(103 + ks as u64, ch, 1.2);
            let beta = lcg_vec(104 + ks as u64, ch, 0.2);
            let mut got = vec![0.0f32; tv * ch];
            let mut ref_out = vec![0.0f32; tv * ch];
            unsafe {
                dw_conv1d_bn_silu_neon_channels(
                    inp.as_ptr(),
                    w.as_ptr(),
                    b.as_ptr(),
                    a.as_ptr(),
                    beta.as_ptr(),
                    tv,
                    ch,
                    ks,
                    pad,
                    0,
                    ch,
                    got.as_mut_ptr(),
                );
            }
            for t in 0..tv {
                let k_start = pad.saturating_sub(t);
                let k_end = ks.min(tv + pad - t);
                for c in 0..ch {
                    let mut acc = b[c];
                    for kk in k_start..k_end {
                        acc += w[c * ks + kk] * inp[(t + kk - pad) * ch + c];
                    }
                    ref_out[t * ch + c] = silu_scalar(acc * a[c] + beta[c]);
                }
            }
            assert_close(&got, &ref_out, 1e-5, 1e-5, "dw_conv1d_bn_silu_neon_channels");
        }
    }

    #[test]
    fn test_attention_kernels() {
        for &hd in &[64usize, 37usize] {
            let (q_len, kv_len) = (6usize, 19usize);
            let scale = 1.0 / (hd as f32).sqrt();
            let q = lcg_vec(110 + hd as u64, q_len * hd, 0.5);
            let k = lcg_vec(111 + hd as u64, kv_len * hd, 0.5);
            let v = lcg_vec(112 + hd as u64, kv_len * hd, 0.5);
            let mut got = vec![0.0f32; q_len * hd];
            let mut scores4 = vec![0.0f32; 4 * kv_len];

            unsafe {
                attn_block_4q_contiguous_neon(
                    q.as_ptr(),
                    hd,
                    k.as_ptr(),
                    v.as_ptr(),
                    kv_len,
                    0,
                    q_len,
                    hd,
                    scale,
                    got.as_mut_ptr(),
                    hd,
                    scores4.as_mut_ptr(),
                );
            }

            let mut ref_out = vec![0.0f32; q_len * hd];
            let mut sref = vec![0.0f32; kv_len];
            for qi in 0..q_len {
                let mut mx = f32::NEG_INFINITY;
                for ki in 0..kv_len {
                    let s: f32 = (0..hd).map(|d| q[qi * hd + d] * k[ki * hd + d]).sum::<f32>() * scale;
                    sref[ki] = s;
                    mx = mx.max(s);
                }
                let esum: f32 = sref.iter().map(|&x| (x - mx).exp()).sum();
                for s in &mut sref {
                    *s = (*s - mx).exp() / esum;
                }
                for d in 0..hd {
                    ref_out[qi * hd + d] = (0..kv_len).map(|ki| sref[ki] * v[ki * hd + d]).sum();
                }
            }
            assert_close(&got, &ref_out, 1e-5, 1e-5, "attn_block_4q_contiguous_neon");

            // FP16 KV cache test
            let k_f16: Vec<u16> = k.iter().map(|&x| f32_to_f16(x)).collect();
            let v_f16: Vec<u16> = v.iter().map(|&x| f32_to_f16(x)).collect();
            let mut got_f16 = vec![0.0f32; hd];
            let mut scores = vec![0.0f32; kv_len];
            unsafe {
                attn_row_f16_kv_neon(
                    q.as_ptr(),
                    k_f16.as_ptr(),
                    v_f16.as_ptr(),
                    kv_len,
                    hd,
                    scale,
                    got_f16.as_mut_ptr(),
                    scores.as_mut_ptr(),
                );
            }
            let mut mx = f32::NEG_INFINITY;
            for ki in 0..kv_len {
                let s: f32 = (0..hd)
                    .map(|d| q[d] * f16_to_f32(k_f16[ki * hd + d]))
                    .sum::<f32>()
                    * scale;
                sref[ki] = s;
                mx = mx.max(s);
            }
            let esum: f32 = sref.iter().map(|&x| (x - mx).exp()).sum();
            for s in &mut sref {
                *s = (*s - mx).exp() / esum;
            }
            let ref_f16: Vec<f32> = (0..hd)
                .map(|d| (0..kv_len).map(|ki| sref[ki] * f16_to_f32(v_f16[ki * hd + d])).sum())
                .collect();
            assert_close(&got_f16, &ref_f16, 1e-5, 1e-5, "attn_row_f16_kv_neon");
        }
    }

    #[test]
    fn test_rel_pos_mhsa_full_and_local() {
        let (t_enc, tv, hd) = (11usize, 9usize, 64usize);
        let scale = 1.0 / (hd as f32).sqrt();
        let q = lcg_vec(200, t_enc * hd, 0.4);
        let k = lcg_vec(201, tv * hd, 0.4);
        let v = lcg_vec(202, tv * hd, 0.4);
        let u = lcg_vec(203, hd, 0.3);
        let pv = lcg_vec(204, hd, 0.3);

        for &window in &[None, Some((2usize, 3usize))] {
            let pos_len = match window {
                Some((l, r)) => l + r + 1,
                None => 2 * t_enc - 1,
            };
            let p = lcg_vec(205 + pos_len as u64, pos_len * hd, 0.4);
            let mut got = vec![0.0f32; t_enc * hd];
            let mut scratch = vec![0.0f32; 4 * tv.max(1)];
            unsafe {
                rel_pos_mhsa_block_neon(
                    q.as_ptr(),
                    hd,
                    k.as_ptr(),
                    v.as_ptr(),
                    p.as_ptr(),
                    u.as_ptr(),
                    pv.as_ptr(),
                    t_enc,
                    tv,
                    pos_len,
                    0,
                    t_enc,
                    hd,
                    scale,
                    window,
                    got.as_mut_ptr(),
                    hd,
                    &mut scratch,
                );
            }

            let mut ref_out = vec![0.0f32; t_enc * hd];
            let mut scores = vec![0.0f32; tv];
            for qi in 0..t_enc {
                let (k_start, k_end) = match window {
                    Some((l, r)) => (qi.saturating_sub(l), (qi + r + 1).min(tv)),
                    None => (0, tv),
                };
                if k_start >= k_end {
                    continue;
                }
                scores.fill(f32::NEG_INFINITY);
                let mut mx = f32::NEG_INFINITY;
                for ki in k_start..k_end {
                    let pi = match window {
                        Some((l, _)) => l + ki - qi,
                        None => (t_enc - 1) + ki - qi,
                    };
                    let mut c = 0.0f32;
                    let mut ps = 0.0f32;
                    for d in 0..hd {
                        c += (q[qi * hd + d] + u[d]) * k[ki * hd + d];
                        ps += (q[qi * hd + d] + pv[d]) * p[pi * hd + d];
                    }
                    let sc = (c + ps) * scale;
                    scores[ki] = sc;
                    mx = mx.max(sc);
                }
                let esum: f32 = scores[k_start..k_end].iter().map(|&x| (x - mx).exp()).sum();
                for s in &mut scores[k_start..k_end] {
                    *s = (*s - mx).exp() / esum;
                }
                for d in 0..hd {
                    ref_out[qi * hd + d] = (k_start..k_end).map(|ki| scores[ki] * v[ki * hd + d]).sum();
                }
            }
            assert_close(
                &got,
                &ref_out,
                1e-5,
                1e-5,
                if window.is_some() {
                    "rel_pos_mhsa_local"
                } else {
                    "rel_pos_mhsa_full"
                },
            );
        }
    }
}
