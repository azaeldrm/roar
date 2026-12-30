use roar_core::gguf::quant::{
    bf16_to_f32, f16_to_f32, f32_to_f16, Q8_0_BLOCK_BYTES, Q8_0_BLOCK_ELEMS,
};

use crate::pool::CpuPool;

#[derive(Clone, Copy)]
struct SendMutPtr<T>(*mut T);

unsafe impl<T> Send for SendMutPtr<T> {}
unsafe impl<T> Sync for SendMutPtr<T> {}

impl<T> SendMutPtr<T> {
    #[inline]
    fn as_ptr(&self) -> *mut T {
        self.0
    }
}

#[derive(Clone, Copy)]
struct SendConstPtr<T>(*const T);

unsafe impl<T> Send for SendConstPtr<T> {}
unsafe impl<T> Sync for SendConstPtr<T> {}

impl<T> SendConstPtr<T> {
    #[inline]
    fn as_ptr(&self) -> *const T {
        self.0
    }
}

// ============================================================================
// Quantized activation matrix (Q8_0 split scales + i8 payloads)
// ============================================================================

/// Pre-quantized `[m, k]` activation matrix (`k % 32 == 0`) with split
/// `scales` (`[m * (k / 32)]`) and `qs` (`[m * k]`) so each 32-element block
/// can be loaded directly with AVX2/NEON without decoding `f16` scales.
#[derive(Debug, Clone, Default)]
pub struct QuantizedMatrix {
    pub m: usize,
    pub k: usize,
    pub scales: Vec<f32>,
    pub qs: Vec<i8>,
}

impl QuantizedMatrix {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_capacity(m: usize, k: usize) -> Self {
        let nb = k / Q8_0_BLOCK_ELEMS;
        Self {
            m: 0,
            k: 0,
            scales: Vec::with_capacity(m * nb),
            qs: Vec::with_capacity(m * k),
        }
    }

    pub fn resize_for(&mut self, m: usize, k: usize) {
        assert_eq!(k % Q8_0_BLOCK_ELEMS, 0, "k must be a multiple of 32");
        let nb = k / Q8_0_BLOCK_ELEMS;
        self.m = m;
        self.k = k;
        self.scales.resize(m * nb, 0.0);
        self.qs.resize(m * k, 0);
    }
}

#[inline]
fn quantize_row_q8_0_scalar(src: &[f32], scales: &mut [f32], qs: &mut [i8]) {
    let nb = src.len() / Q8_0_BLOCK_ELEMS;
    for b in 0..nb {
        let s = &src[b * Q8_0_BLOCK_ELEMS..(b + 1) * Q8_0_BLOCK_ELEMS];
        let mut amax = 0.0f32;
        for &v in s {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        scales[b] = d;
        let q = &mut qs[b * Q8_0_BLOCK_ELEMS..(b + 1) * Q8_0_BLOCK_ELEMS];
        for i in 0..Q8_0_BLOCK_ELEMS {
            q[i] = (s[i] * id).round().clamp(-127.0, 127.0) as i8;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn quantize_row_q8_0_avx2(src: &[f32], scales: &mut [f32], qs: &mut [i8]) {
    use std::arch::x86_64::*;

    let nb = src.len() / Q8_0_BLOCK_ELEMS;
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFF));
    let neg127 = _mm256_set1_ps(-127.0);
    let pos127 = _mm256_set1_ps(127.0);

    for b in 0..nb {
        let s_ptr = unsafe { src.as_ptr().add(b * Q8_0_BLOCK_ELEMS) };
        let v0 = unsafe { _mm256_loadu_ps(s_ptr) };
        let v1 = unsafe { _mm256_loadu_ps(s_ptr.add(8)) };
        let v2 = unsafe { _mm256_loadu_ps(s_ptr.add(16)) };
        let v3 = unsafe { _mm256_loadu_ps(s_ptr.add(24)) };

        let m0 = _mm256_max_ps(_mm256_and_ps(v0, abs_mask), _mm256_and_ps(v1, abs_mask));
        let m1 = _mm256_max_ps(_mm256_and_ps(v2, abs_mask), _mm256_and_ps(v3, abs_mask));
        let mx = _mm256_max_ps(m0, m1);
        let hi128 = _mm256_extractf128_ps(mx, 1);
        let mut m128 = _mm_max_ps(_mm256_castps256_ps128(mx), hi128);
        m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
        let amax = _mm_cvtss_f32(m128);

        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        unsafe { *scales.get_unchecked_mut(b) = d };

        let inv = _mm256_set1_ps(id);
        let r0 = _mm256_cvtps_epi32(_mm256_min_ps(
            _mm256_max_ps(
                _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_ps(v0, inv)),
                neg127,
            ),
            pos127,
        ));
        let r1 = _mm256_cvtps_epi32(_mm256_min_ps(
            _mm256_max_ps(
                _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_ps(v1, inv)),
                neg127,
            ),
            pos127,
        ));
        let r2 = _mm256_cvtps_epi32(_mm256_min_ps(
            _mm256_max_ps(
                _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_ps(v2, inv)),
                neg127,
            ),
            pos127,
        ));
        let r3 = _mm256_cvtps_epi32(_mm256_min_ps(
            _mm256_max_ps(
                _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_ps(v3, inv)),
                neg127,
            ),
            pos127,
        ));

        // Note: `_mm256_packs_epi32` packs within 128-bit lanes, so fix order
        // with permutevar8x32 / permute4x64 to stay contiguous 0..31.
        let p01 = _mm256_packs_epi32(r0, r1);
        let p23 = _mm256_packs_epi32(r2, r3);
        let p0123 = _mm256_packs_epi16(p01, p23);
        // Lane order after two in-lane packs is:
        // [0..4, 8..12, 16..20, 24..28 | 4..8, 12..16, 20..24, 28..32] (32-bit words).
        let perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        let ordered = _mm256_permutevar8x32_epi32(p0123, perm);

        let q_ptr = unsafe { qs.as_mut_ptr().add(b * Q8_0_BLOCK_ELEMS).cast::<__m256i>() };
        unsafe { _mm256_storeu_si256(q_ptr, ordered) };
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn quantize_row_q8_0_neon(src: &[f32], scales: &mut [f32], qs: &mut [i8]) {
    use std::arch::aarch64::*;

    let nb = src.len() / Q8_0_BLOCK_ELEMS;
    let neg127 = vdupq_n_f32(-127.0);
    let pos127 = vdupq_n_f32(127.0);

    for b in 0..nb {
        let s_ptr = unsafe { src.as_ptr().add(b * Q8_0_BLOCK_ELEMS) };
        let v0 = unsafe { vld1q_f32(s_ptr) };
        let v1 = unsafe { vld1q_f32(s_ptr.add(4)) };
        let v2 = unsafe { vld1q_f32(s_ptr.add(8)) };
        let v3 = unsafe { vld1q_f32(s_ptr.add(12)) };
        let v4 = unsafe { vld1q_f32(s_ptr.add(16)) };
        let v5 = unsafe { vld1q_f32(s_ptr.add(20)) };
        let v6 = unsafe { vld1q_f32(s_ptr.add(24)) };
        let v7 = unsafe { vld1q_f32(s_ptr.add(28)) };

        let m01 = vmaxq_f32(vabsq_f32(v0), vabsq_f32(v1));
        let m23 = vmaxq_f32(vabsq_f32(v2), vabsq_f32(v3));
        let m45 = vmaxq_f32(vabsq_f32(v4), vabsq_f32(v5));
        let m67 = vmaxq_f32(vabsq_f32(v6), vabsq_f32(v7));
        let m0123 = vmaxq_f32(m01, m23);
        let m4567 = vmaxq_f32(m45, m67);
        let amax = vmaxvq_f32(vmaxq_f32(m0123, m4567));
        let d = amax / 127.0;
        if !amax.is_finite() || d <= 0.0 {
            unsafe { *scales.get_unchecked_mut(b) = 0.0 };
            let zero = vdupq_n_s8(0);
            let q_ptr = unsafe { qs.as_mut_ptr().add(b * Q8_0_BLOCK_ELEMS) };
            unsafe {
                vst1q_s8(q_ptr, zero);
                vst1q_s8(q_ptr.add(16), zero);
            }
            continue;
        }

        let id = 1.0 / d;
        unsafe { *scales.get_unchecked_mut(b) = d };

        let inv = vdupq_n_f32(id);
        let i0 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(v0, inv), neg127), pos127));
        let i1 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(v1, inv), neg127), pos127));
        let i2 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(v2, inv), neg127), pos127));
        let i3 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(v3, inv), neg127), pos127));
        let i4 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(v4, inv), neg127), pos127));
        let i5 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(v5, inv), neg127), pos127));
        let i6 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(v6, inv), neg127), pos127));
        let i7 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(v7, inv), neg127), pos127));

        let h0 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
        let h1 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
        let h2 = vcombine_s16(vqmovn_s32(i4), vqmovn_s32(i5));
        let h3 = vcombine_s16(vqmovn_s32(i6), vqmovn_s32(i7));

        let q0 = vcombine_s8(vqmovn_s16(h0), vqmovn_s16(h1));
        let q1 = vcombine_s8(vqmovn_s16(h2), vqmovn_s16(h3));

        let q_ptr = unsafe { qs.as_mut_ptr().add(b * Q8_0_BLOCK_ELEMS) };
        unsafe {
            vst1q_s8(q_ptr, q0);
            vst1q_s8(q_ptr.add(16), q1);
        }
    }
}

/// Quantize `[m, k]` f32 activation matrix into split Q8_0 buffers inside `dst`.
pub fn quantize_matrix_q8_0(
    pool: &CpuPool,
    x: &[f32],
    m: usize,
    k: usize,
    dst: &mut QuantizedMatrix,
) {
    assert_eq!(k % Q8_0_BLOCK_ELEMS, 0, "k must be a multiple of 32");
    assert!(x.len() >= m * k, "x buffer too short");
    dst.resize_for(m, k);
    if m == 0 {
        return;
    }
    let nb = k / Q8_0_BLOCK_ELEMS;

    #[cfg(target_arch = "x86_64")]
    let use_avx2 = is_x86_feature_detected!("avx2");
    #[cfg(target_arch = "aarch64")]
    let use_neon = std::arch::is_aarch64_feature_detected!("neon");

    // Fast path for single-row decode activations: avoid threadpool dispatch overhead.
    if m == 1 {
        let src = &x[..k];
        let sc = &mut dst.scales[..nb];
        let qs = &mut dst.qs[..k];
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            unsafe { quantize_row_q8_0_avx2(src, sc, qs) };
            return;
        }
        #[cfg(target_arch = "aarch64")]
        if use_neon {
            unsafe { quantize_row_q8_0_neon(src, sc, qs) };
            return;
        }
        quantize_row_q8_0_scalar(src, sc, qs);
        return;
    }

    let x_ptr = SendConstPtr(x.as_ptr());
    let s_ptr = SendMutPtr(dst.scales.as_mut_ptr());
    let q_ptr = SendMutPtr(dst.qs.as_mut_ptr());

    let min_chunk = if m >= 16 { 4 } else { m.max(1) };
    pool.parallel_for(m, min_chunk, |r0, r1| {
        for r in r0..r1 {
            let src = unsafe { std::slice::from_raw_parts(x_ptr.as_ptr().add(r * k), k) };
            let sc = unsafe { std::slice::from_raw_parts_mut(s_ptr.as_ptr().add(r * nb), nb) };
            let qs = unsafe { std::slice::from_raw_parts_mut(q_ptr.as_ptr().add(r * k), k) };
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                unsafe { quantize_row_q8_0_avx2(src, sc, qs) };
                continue;
            }
            #[cfg(target_arch = "aarch64")]
            if use_neon {
                unsafe { quantize_row_q8_0_neon(src, sc, qs) };
                continue;
            }
            quantize_row_q8_0_scalar(src, sc, qs);
        }
    });
}

// ============================================================================
// Linear / MatMul: Q8_0
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[inline]
fn f16_lut() -> &'static [f32] {
    use std::sync::OnceLock;
    static LUT: OnceLock<&'static [f32]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut table = vec![0.0f32; 65536];
        for (i, slot) in table.iter_mut().enumerate() {
            *slot = f16_to_f32(i as u16);
        }
        Box::leak(table.into_boxed_slice())
    })
}

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn read_q8_scale_lut(blk: *const u8, lut: *const f32) -> f32 {
    let bits = unsafe { (blk as *const u16).read_unaligned() };
    unsafe { *lut.add(usize::from(bits)) }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let sum = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum);
    let sums = _mm_add_ps(sum, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

/// Fast degree-6 approximation of `exp(x)` for AVX2+FMA.
/// Clamps input to `[-88.0, 88.0]`; max relative error vs `f32::exp` is `< 3e-7`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn exp_ps_avx2(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let lo = _mm256_set1_ps(-88.0);
    let hi = _mm256_set1_ps(88.0);
    let xc = _mm256_min_ps(_mm256_max_ps(x, lo), hi);

    let log2e = _mm256_set1_ps(std::f32::consts::LOG2_E);
    let ln2_hi = _mm256_set1_ps(0.693_145_75);
    let ln2_lo = _mm256_set1_ps(1.428_606_8e-6);

    let t = _mm256_mul_ps(xc, log2e);
    let n = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(t);
    // Cody-Waite range reduction: r = x - n * ln(2), |r| <= ln(2)/2
    let r = _mm256_fnmadd_ps(n, ln2_lo, _mm256_fnmadd_ps(n, ln2_hi, xc));

    // Degree-6 polynomial for exp(r) on [-ln(2)/2, ln(2)/2] (matches exp_ps_neon)
    let c6 = _mm256_set1_ps(1.0 / 720.0);
    let c5 = _mm256_set1_ps(1.0 / 120.0);
    let c4 = _mm256_set1_ps(1.0 / 24.0);
    let c3 = _mm256_set1_ps(1.0 / 6.0);
    let c2 = _mm256_set1_ps(0.5);
    let c1 = _mm256_set1_ps(1.0);
    let mut p = _mm256_fmadd_ps(c6, r, c5);
    p = _mm256_fmadd_ps(p, r, c4);
    p = _mm256_fmadd_ps(p, r, c3);
    p = _mm256_fmadd_ps(p, r, c2);
    p = _mm256_fmadd_ps(p, r, c1);
    p = _mm256_fmadd_ps(p, r, c1);

    // Reconstruct 2^n via IEEE-754 exponent bits.
    let ni = _mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127));
    let pow2n = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(ni));
    _mm256_mul_ps(p, pow2n)
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn sigmoid_ps_avx2(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let one = _mm256_set1_ps(1.0);
    let neg_x = _mm256_xor_ps(x, _mm256_set1_ps(-0.0));
    let e = unsafe { exp_ps_avx2(neg_x) };
    _mm256_div_ps(one, _mm256_add_ps(one, e))
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn silu_ps_avx2(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let one = _mm256_set1_ps(1.0);
    let neg_x = _mm256_xor_ps(x, _mm256_set1_ps(-0.0));
    let e = unsafe { exp_ps_avx2(neg_x) };
    _mm256_div_ps(x, _mm256_add_ps(one, e))
}

/// Fast accurate AVX2+FMA exact-erf GELU: `0.5 * x * (1 + erf(x / sqrt(2)))`.
/// Uses FP32 Abramowitz & Stegun 7.1.26 (max abs error `< 3.5e-7` for finite values).
/// Handles `NaN -> NaN`, `+inf -> +inf`, `-inf -> 0.0`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn gelu_erf_ps_avx2(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    const A1: f32 = 0.254_829_6;
    const A2: f32 = -0.284_496_72;
    const A3: f32 = 1.421_413_8;
    const A4: f32 = -1.453_152_1;
    const A5: f32 = 1.061_405_4;
    const P: f32 = 0.327_591_1;

    let one = _mm256_set1_ps(1.0);
    let half = _mm256_set1_ps(0.5);
    let six = _mm256_set1_ps(6.0);
    let sign_mask = _mm256_set1_ps(-0.0);
    let abs_x = _mm256_andnot_ps(sign_mask, x);
    let ax = _mm256_mul_ps(abs_x, _mm256_set1_ps(std::f32::consts::FRAC_1_SQRT_2));
    let t = _mm256_div_ps(one, _mm256_fmadd_ps(_mm256_set1_ps(P), ax, one));

    let mut poly = _mm256_fmadd_ps(_mm256_set1_ps(A5), t, _mm256_set1_ps(A4));
    poly = _mm256_fmadd_ps(poly, t, _mm256_set1_ps(A3));
    poly = _mm256_fmadd_ps(poly, t, _mm256_set1_ps(A2));
    poly = _mm256_fmadd_ps(poly, t, _mm256_set1_ps(A1));
    poly = _mm256_mul_ps(poly, t);

    let neg_ax2 = _mm256_xor_ps(_mm256_mul_ps(ax, ax), sign_mask);
    let e = unsafe { exp_ps_avx2(neg_ax2) };
    let erf_poly = _mm256_fnmadd_ps(poly, e, one);
    let gt_six = _mm256_cmp_ps::<_CMP_GT_OQ>(ax, six);
    let erf_abs = _mm256_blendv_ps(erf_poly, one, gt_six);
    let erf = _mm256_or_ps(_mm256_and_ps(x, sign_mask), erf_abs);
    let res = _mm256_mul_ps(_mm256_mul_ps(half, x), _mm256_add_ps(one, erf));
    let is_neg_inf = _mm256_cmp_ps::<_CMP_EQ_OQ>(x, _mm256_set1_ps(f32::NEG_INFINITY));
    _mm256_blendv_ps(res, _mm256_setzero_ps(), is_neg_inf)
}

#[inline]
fn gelu_erf_scalar(x: f32) -> f32 {
    let xd = f64::from(x);
    let ax = (xd * std::f64::consts::FRAC_1_SQRT_2).abs();
    let erf = if xd.is_nan() {
        f64::NAN
    } else if !xd.is_finite() {
        if xd.is_sign_positive() {
            1.0
        } else {
            -1.0
        }
    } else if ax > 6.0 {
        if xd < 0.0 {
            -1.0
        } else {
            1.0
        }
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
        if xd < 0.0 {
            -y
        } else {
            y
        }
    };
    if x == f32::NEG_INFINITY {
        0.0
    } else {
        (0.5 * xd * (1.0 + erf)) as f32
    }
}

/// Deinterleave 16 contiguous floats `[v0, v1]` into `(evens, odds)`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn deinterleave_8x2_ps(
    v0: std::arch::x86_64::__m256,
    v1: std::arch::x86_64::__m256,
) -> (std::arch::x86_64::__m256, std::arch::x86_64::__m256) {
    use std::arch::x86_64::*;
    let ev_mix = _mm256_shuffle_ps::<0x88>(v0, v1);
    let od_mix = _mm256_shuffle_ps::<0xDD>(v0, v1);
    let ev = _mm256_castpd_ps(_mm256_permute4x64_pd::<0xD8>(_mm256_castps_pd(ev_mix)));
    let od = _mm256_castpd_ps(_mm256_permute4x64_pd::<0xD8>(_mm256_castps_pd(od_mix)));
    (ev, od)
}

/// Scalar Q8_0 x Q8_0 row dot product (exact reference for SIMD tests).
#[inline]
fn dot_q8_0_q8_0_scalar(
    x_scales: &[f32],
    x_qs: &[i8],
    w_row: &[u8],
    nb: usize,
) -> f32 {
    let mut acc = 0.0f32;
    for b in 0..nb {
        let blk = &w_row[b * Q8_0_BLOCK_BYTES..(b + 1) * Q8_0_BLOCK_BYTES];
        let dw = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dx = x_scales[b];
        let xq = &x_qs[b * Q8_0_BLOCK_ELEMS..(b + 1) * Q8_0_BLOCK_ELEMS];
        let mut isum = 0i32;
        for i in 0..Q8_0_BLOCK_ELEMS {
            isum += i32::from(blk[2 + i] as i8) * i32::from(xq[i]);
        }
        acc += (isum as f32) * (dw * dx);
    }
    acc
}

/// Exact Q8_0 block dot product using `cvtepi8_epi16` + `_mm256_madd_epi16`.
/// Branchless, 100% exact for all `i8` values including `-128`, and faster
/// than `maddubs` + `sign` on Zen 3 (avoids `vpsignb` ALU contention and
/// `-128` fixup branching).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn q8_dot_block_cvtepi8(
    w_lo: std::arch::x86_64::__m256i,
    w_hi: std::arch::x86_64::__m256i,
    x_lo: std::arch::x86_64::__m256i,
    x_hi: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    _mm256_add_epi32(_mm256_madd_epi16(w_lo, x_lo), _mm256_madd_epi16(w_hi, x_hi))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn linear_q8_0_avx2_gemv_4rows(
    x_scales: *const f32,
    x_qs: *const i8,
    w_ptr: *const u8,
    lut: *const f32,
    bias: Option<*const f32>,
    nb: usize,
    n0: usize,
    n_end: usize,
    out_ptr: *mut f32,
) {
    use std::arch::x86_64::*;
    let row_bytes = nb * Q8_0_BLOCK_BYTES;

    let mut ni = n0;
    while ni + 4 <= n_end {
        let w0 = unsafe { w_ptr.add(ni * row_bytes) };
        let w1 = unsafe { w0.add(row_bytes) };
        let w2 = unsafe { w1.add(row_bytes) };
        let w3 = unsafe { w2.add(row_bytes) };

        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();

        let mut boff = 0usize;
        let mut xoff = 0usize;
        for b in 0..nb {
            let p0 = unsafe { w0.add(boff) };
            let p1 = unsafe { w1.add(boff) };
            let p2 = unsafe { w2.add(boff) };
            let p3 = unsafe { w3.add(boff) };

            let xp = unsafe { x_qs.add(xoff) };
            let x_lo = unsafe { _mm256_cvtepi8_epi16(_mm_loadu_si128(xp.cast::<__m128i>())) };
            let x_hi =
                unsafe { _mm256_cvtepi8_epi16(_mm_loadu_si128(xp.add(16).cast::<__m128i>())) };
            let dx = unsafe { *x_scales.add(b) };

            let d0 = unsafe { read_q8_scale_lut(p0, lut) } * dx;
            let d1 = unsafe { read_q8_scale_lut(p1, lut) } * dx;
            let d2 = unsafe { read_q8_scale_lut(p2, lut) } * dx;
            let d3 = unsafe { read_q8_scale_lut(p3, lut) } * dx;

            let w0_lo =
                unsafe { _mm256_cvtepi8_epi16(_mm_loadu_si128(p0.add(2).cast::<__m128i>())) };
            let w0_hi =
                unsafe { _mm256_cvtepi8_epi16(_mm_loadu_si128(p0.add(18).cast::<__m128i>())) };
            let w1_lo =
                unsafe { _mm256_cvtepi8_epi16(_mm_loadu_si128(p1.add(2).cast::<__m128i>())) };
            let w1_hi =
                unsafe { _mm256_cvtepi8_epi16(_mm_loadu_si128(p1.add(18).cast::<__m128i>())) };
            let w2_lo =
                unsafe { _mm256_cvtepi8_epi16(_mm_loadu_si128(p2.add(2).cast::<__m128i>())) };
            let w2_hi =
                unsafe { _mm256_cvtepi8_epi16(_mm_loadu_si128(p2.add(18).cast::<__m128i>())) };
            let w3_lo =
                unsafe { _mm256_cvtepi8_epi16(_mm_loadu_si128(p3.add(2).cast::<__m128i>())) };
            let w3_hi =
                unsafe { _mm256_cvtepi8_epi16(_mm_loadu_si128(p3.add(18).cast::<__m128i>())) };

            let s0 = unsafe { q8_dot_block_cvtepi8(w0_lo, w0_hi, x_lo, x_hi) };
            let s1 = unsafe { q8_dot_block_cvtepi8(w1_lo, w1_hi, x_lo, x_hi) };
            let s2 = unsafe { q8_dot_block_cvtepi8(w2_lo, w2_hi, x_lo, x_hi) };
            let s3 = unsafe { q8_dot_block_cvtepi8(w3_lo, w3_hi, x_lo, x_hi) };

            acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s0), _mm256_set1_ps(d0), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s1), _mm256_set1_ps(d1), acc1);
            acc2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s2), _mm256_set1_ps(d2), acc2);
            acc3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s3), _mm256_set1_ps(d3), acc3);

            boff += Q8_0_BLOCK_BYTES;
            xoff += Q8_0_BLOCK_ELEMS;
        }

        let mut y0 = unsafe { hsum256_ps(acc0) };
        let mut y1 = unsafe { hsum256_ps(acc1) };
        let mut y2 = unsafe { hsum256_ps(acc2) };
        let mut y3 = unsafe { hsum256_ps(acc3) };
        if let Some(bp) = bias {
            y0 += unsafe { *bp.add(ni) };
            y1 += unsafe { *bp.add(ni + 1) };
            y2 += unsafe { *bp.add(ni + 2) };
            y3 += unsafe { *bp.add(ni + 3) };
        }
        unsafe {
            *out_ptr.add(ni) = y0;
            *out_ptr.add(ni + 1) = y1;
            *out_ptr.add(ni + 2) = y2;
            *out_ptr.add(ni + 3) = y3;
        }
        ni += 4;
    }

    while ni < n_end {
        let w0 = unsafe { w_ptr.add(ni * row_bytes) };
        let mut acc0 = _mm256_setzero_ps();
        let mut boff = 0usize;
        let mut xoff = 0usize;
        for b in 0..nb {
            let p0 = unsafe { w0.add(boff) };
            let xp = unsafe { x_qs.add(xoff) };
            let x_lo = unsafe { _mm256_cvtepi8_epi16(_mm_loadu_si128(xp.cast::<__m128i>())) };
            let x_hi =
                unsafe { _mm256_cvtepi8_epi16(_mm_loadu_si128(xp.add(16).cast::<__m128i>())) };
            let dx = unsafe { *x_scales.add(b) };
            let d0 = unsafe { read_q8_scale_lut(p0, lut) } * dx;
            let w0_lo =
                unsafe { _mm256_cvtepi8_epi16(_mm_loadu_si128(p0.add(2).cast::<__m128i>())) };
            let w0_hi =
                unsafe { _mm256_cvtepi8_epi16(_mm_loadu_si128(p0.add(18).cast::<__m128i>())) };
            let s0 = unsafe { q8_dot_block_cvtepi8(w0_lo, w0_hi, x_lo, x_hi) };
            acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s0), _mm256_set1_ps(d0), acc0);
            boff += Q8_0_BLOCK_BYTES;
            xoff += Q8_0_BLOCK_ELEMS;
        }
        let mut y0 = unsafe { hsum256_ps(acc0) };
        if let Some(bp) = bias {
            y0 += unsafe { *bp.add(ni) };
        }
        unsafe { *out_ptr.add(ni) = y0 };
        ni += 1;
    }
}

/// 4 activation rows x 2 output rows tiled AVX2+FMA Q8_0 GEMM kernel with
/// L1/L2 `f16` LUT scale decoding. Keeps 8 YMM accumulators for low register
/// pressure and minimal spills on Zen 3; exact for all `i8` values including `-128`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn linear_q8_0_avx2_gemm_tile(
    x_scales: *const f32,
    x_qs: *const i8,
    w_ptr: *const u8,
    lut: *const f32,
    bias: Option<*const f32>,
    m: usize,
    k: usize,
    n: usize,
    nb: usize,
    n0: usize,
    n_end: usize,
    out_ptr: *mut f32,
) {
    use std::arch::x86_64::*;
    let row_bytes = nb * Q8_0_BLOCK_BYTES;

    let mut ni = n0;
    while ni + 2 <= n_end {
        let w0 = unsafe { w_ptr.add(ni * row_bytes) };
        let w1 = unsafe { w0.add(row_bytes) };
        let b0 = bias.map_or(0.0, |bp| unsafe { *bp.add(ni) });
        let b1 = bias.map_or(0.0, |bp| unsafe { *bp.add(ni + 1) });

        let mut mi = 0usize;
        while mi + 4 <= m {
            let mut a00 = _mm256_setzero_ps();
            let mut a01 = _mm256_setzero_ps();
            let mut a10 = _mm256_setzero_ps();
            let mut a11 = _mm256_setzero_ps();
            let mut a20 = _mm256_setzero_ps();
            let mut a21 = _mm256_setzero_ps();
            let mut a30 = _mm256_setzero_ps();
            let mut a31 = _mm256_setzero_ps();

            let x0_base = unsafe { x_qs.add(mi * k) };
            let x1_base = unsafe { x0_base.add(k) };
            let x2_base = unsafe { x1_base.add(k) };
            let x3_base = unsafe { x2_base.add(k) };
            let s0_base = unsafe { x_scales.add(mi * nb) };
            let s1_base = unsafe { s0_base.add(nb) };
            let s2_base = unsafe { s1_base.add(nb) };
            let s3_base = unsafe { s2_base.add(nb) };

            let mut boff = 0usize;
            let mut xoff = 0usize;
            for b in 0..nb {
                let p0 = unsafe { w0.add(boff) };
                let p1 = unsafe { w1.add(boff) };
                let dw0 = unsafe { read_q8_scale_lut(p0, lut) };
                let dw1 = unsafe { read_q8_scale_lut(p1, lut) };
                let w0_lo =
                    unsafe { _mm256_cvtepi8_epi16(_mm_loadu_si128(p0.add(2).cast::<__m128i>())) };
                let w0_hi =
                    unsafe { _mm256_cvtepi8_epi16(_mm_loadu_si128(p0.add(18).cast::<__m128i>())) };
                let w1_lo =
                    unsafe { _mm256_cvtepi8_epi16(_mm_loadu_si128(p1.add(2).cast::<__m128i>())) };
                let w1_hi =
                    unsafe { _mm256_cvtepi8_epi16(_mm_loadu_si128(p1.add(18).cast::<__m128i>())) };

                macro_rules! step_row {
                    ($xb:ident, $sb:ident, $acc0:ident, $acc1:ident) => {{
                        let xp = unsafe { $xb.add(xoff) };
                        let xl =
                            unsafe { _mm256_cvtepi8_epi16(_mm_loadu_si128(xp.cast::<__m128i>())) };
                        let xh = unsafe {
                            _mm256_cvtepi8_epi16(_mm_loadu_si128(xp.add(16).cast::<__m128i>()))
                        };
                        let dx = unsafe { *$sb.add(b) };
                        let s0 = unsafe { q8_dot_block_cvtepi8(w0_lo, w0_hi, xl, xh) };
                        let s1 = unsafe { q8_dot_block_cvtepi8(w1_lo, w1_hi, xl, xh) };
                        $acc0 = _mm256_fmadd_ps(
                            _mm256_set1_ps(dw0 * dx),
                            _mm256_cvtepi32_ps(s0),
                            $acc0,
                        );
                        $acc1 = _mm256_fmadd_ps(
                            _mm256_set1_ps(dw1 * dx),
                            _mm256_cvtepi32_ps(s1),
                            $acc1,
                        );
                    }};
                }
                step_row!(x0_base, s0_base, a00, a01);
                step_row!(x1_base, s1_base, a10, a11);
                step_row!(x2_base, s2_base, a20, a21);
                step_row!(x3_base, s3_base, a30, a31);

                if boff + 256 < row_bytes {
                    unsafe {
                        _mm_prefetch::<_MM_HINT_T0>(p0.add(256).cast::<i8>());
                        _mm_prefetch::<_MM_HINT_T0>(p1.add(256).cast::<i8>());
                    }
                }
                boff += Q8_0_BLOCK_BYTES;
                xoff += Q8_0_BLOCK_ELEMS;
            }

            unsafe {
                let o0 = out_ptr.add(mi * n + ni);
                *o0 = hsum256_ps(a00) + b0;
                *o0.add(1) = hsum256_ps(a01) + b1;
                let o1 = o0.add(n);
                *o1 = hsum256_ps(a10) + b0;
                *o1.add(1) = hsum256_ps(a11) + b1;
                let o2 = o1.add(n);
                *o2 = hsum256_ps(a20) + b0;
                *o2.add(1) = hsum256_ps(a21) + b1;
                let o3 = o2.add(n);
                *o3 = hsum256_ps(a30) + b0;
                *o3.add(1) = hsum256_ps(a31) + b1;
            }
            mi += 4;
        }

        while mi < m {
            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut boff = 0usize;
            let mut xoff = 0usize;
            let xb = unsafe { x_qs.add(mi * k) };
            let sb = unsafe { x_scales.add(mi * nb) };
            for b in 0..nb {
                let p0 = unsafe { w0.add(boff) };
                let p1 = unsafe { w1.add(boff) };
                let dw0 = unsafe { read_q8_scale_lut(p0, lut) };
                let dw1 = unsafe { read_q8_scale_lut(p1, lut) };
                let w0_lo =
                    unsafe { _mm256_cvtepi8_epi16(_mm_loadu_si128(p0.add(2).cast::<__m128i>())) };
                let w0_hi =
                    unsafe { _mm256_cvtepi8_epi16(_mm_loadu_si128(p0.add(18).cast::<__m128i>())) };
                let w1_lo =
                    unsafe { _mm256_cvtepi8_epi16(_mm_loadu_si128(p1.add(2).cast::<__m128i>())) };
                let w1_hi =
                    unsafe { _mm256_cvtepi8_epi16(_mm_loadu_si128(p1.add(18).cast::<__m128i>())) };
                let xp = unsafe { xb.add(xoff) };
                let xl = unsafe { _mm256_cvtepi8_epi16(_mm_loadu_si128(xp.cast::<__m128i>())) };
                let xh =
                    unsafe { _mm256_cvtepi8_epi16(_mm_loadu_si128(xp.add(16).cast::<__m128i>())) };
                let dx0 = unsafe { *sb.add(b) };
                let s0 = unsafe { q8_dot_block_cvtepi8(w0_lo, w0_hi, xl, xh) };
                let s1 = unsafe { q8_dot_block_cvtepi8(w1_lo, w1_hi, xl, xh) };
                a0 = _mm256_fmadd_ps(_mm256_set1_ps(dw0 * dx0), _mm256_cvtepi32_ps(s0), a0);
                a1 = _mm256_fmadd_ps(_mm256_set1_ps(dw1 * dx0), _mm256_cvtepi32_ps(s1), a1);
                boff += Q8_0_BLOCK_BYTES;
                xoff += Q8_0_BLOCK_ELEMS;
            }
            unsafe {
                *out_ptr.add(mi * n + ni) = hsum256_ps(a0) + b0;
                *out_ptr.add(mi * n + ni + 1) = hsum256_ps(a1) + b1;
            }
            mi += 1;
        }

        ni += 2;
    }

    if ni < n_end {
        let w0 = unsafe { w_ptr.add(ni * row_bytes) };
        let b0 = bias.map_or(0.0, |bp| unsafe { *bp.add(ni) });
        let mut mi = 0usize;
        while mi < m {
            let mut a0 = _mm256_setzero_ps();
            let mut boff = 0usize;
            let mut xoff = 0usize;
            let xb = unsafe { x_qs.add(mi * k) };
            let sb = unsafe { x_scales.add(mi * nb) };
            for b in 0..nb {
                let p0 = unsafe { w0.add(boff) };
                let dw0 = unsafe { read_q8_scale_lut(p0, lut) };
                let w0_lo =
                    unsafe { _mm256_cvtepi8_epi16(_mm_loadu_si128(p0.add(2).cast::<__m128i>())) };
                let w0_hi =
                    unsafe { _mm256_cvtepi8_epi16(_mm_loadu_si128(p0.add(18).cast::<__m128i>())) };
                let xp = unsafe { xb.add(xoff) };
                let xl = unsafe { _mm256_cvtepi8_epi16(_mm_loadu_si128(xp.cast::<__m128i>())) };
                let xh =
                    unsafe { _mm256_cvtepi8_epi16(_mm_loadu_si128(xp.add(16).cast::<__m128i>())) };
                let dx0 = unsafe { *sb.add(b) };
                let s0 = unsafe { q8_dot_block_cvtepi8(w0_lo, w0_hi, xl, xh) };
                a0 = _mm256_fmadd_ps(_mm256_set1_ps(dw0 * dx0), _mm256_cvtepi32_ps(s0), a0);
                boff += Q8_0_BLOCK_BYTES;
                xoff += Q8_0_BLOCK_ELEMS;
            }
            unsafe { *out_ptr.add(mi * n + ni) = hsum256_ps(a0) + b0 };
            mi += 1;
        }
    }
}

/// Matrix multiply using a pre-quantized `QuantizedMatrix` activation buffer
/// and GGML `Q8_0` row-major weights `[n, k]`.
pub fn linear_q8_0_prequant(
    pool: &CpuPool,
    xq: &QuantizedMatrix,
    w_q8: &[u8],
    bias: Option<&[f32]>,
    n: usize,
    out: &mut [f32],
) {
    let m = xq.m;
    let k = xq.k;
    assert_eq!(k % Q8_0_BLOCK_ELEMS, 0, "k must be a multiple of 32");
    let nb = k / Q8_0_BLOCK_ELEMS;
    assert!(xq.scales.len() >= m * nb, "xq.scales buffer too short");
    assert!(xq.qs.len() >= m * k, "xq.qs buffer too short");
    let row_bytes = nb * Q8_0_BLOCK_BYTES;
    assert!(w_q8.len() >= n * row_bytes, "w_q8 buffer too short");
    assert!(out.len() >= m * n, "out buffer too short");
    if let Some(b) = bias {
        assert!(b.len() >= n, "bias buffer too short");
    }
    if m == 0 || n == 0 {
        return;
    }

    #[cfg(target_arch = "x86_64")]
    let use_avx2_fma = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    #[cfg(target_arch = "x86_64")]
    let lut_ptr = SendConstPtr(if use_avx2_fma {
        f16_lut().as_ptr()
    } else {
        std::ptr::null()
    });
    #[cfg(target_arch = "aarch64")]
    let use_i8mm = std::arch::is_aarch64_feature_detected!("i8mm")
        && std::arch::is_aarch64_feature_detected!("dotprod");
    #[cfg(target_arch = "aarch64")]
    let use_dotprod = std::arch::is_aarch64_feature_detected!("dotprod");

    let xs_ptr = SendConstPtr(xq.scales.as_ptr());
    let xq_ptr = SendConstPtr(xq.qs.as_ptr());
    let w_ptr = SendConstPtr(w_q8.as_ptr());
    let b_ptr = bias.map(|b| SendConstPtr(b.as_ptr()));
    let out_ptr = SendMutPtr(out.as_mut_ptr());

    // Parallelize across output rows `n` in groups of 8 (for m == 1 && n >= 32,
    // matching the 8-row unrolled dotprod GEMV) or 4 otherwise.
    let work_bytes = m * n * k;
    let min_n = if work_bytes < 64 * 1024 {
        n
    } else if m == 1 {
        16
    } else {
        4
    };

    let group_size = if m == 1 && n >= 32 { 8 } else { 4 };
    let n_groups = n.div_ceil(group_size);
    let min_groups = min_n.div_ceil(group_size).max(1);

    pool.parallel_for(n_groups, min_groups, |g0, g1| {
        let n0 = g0 * group_size;
        let n_end = (g1 * group_size).min(n);
        if n0 >= n_end {
            return;
        }
        let bp = b_ptr.map(|p| p.as_ptr());

        #[cfg(target_arch = "x86_64")]
        if use_avx2_fma {
            if m == 1 {
                unsafe {
                    linear_q8_0_avx2_gemv_4rows(
                        xs_ptr.as_ptr(),
                        xq_ptr.as_ptr(),
                        w_ptr.as_ptr(),
                        lut_ptr.as_ptr(),
                        bp,
                        nb,
                        n0,
                        n_end,
                        out_ptr.as_ptr(),
                    );
                }
            } else {
                unsafe {
                    linear_q8_0_avx2_gemm_tile(
                        xs_ptr.as_ptr(),
                        xq_ptr.as_ptr(),
                        w_ptr.as_ptr(),
                        lut_ptr.as_ptr(),
                        bp,
                        m,
                        k,
                        n,
                        nb,
                        n0,
                        n_end,
                        out_ptr.as_ptr(),
                    );
                }
            }
            return;
        }

        #[cfg(target_arch = "aarch64")]
        {
            if m == 1 {
                if use_dotprod {
                    unsafe {
                        crate::gemm_aarch64::linear_q8_0_gemv_dotprod(
                            xs_ptr.as_ptr(),
                            xq_ptr.as_ptr(),
                            w_ptr.as_ptr(),
                            bp,
                            nb,
                            n0,
                            n_end,
                            out_ptr.as_ptr(),
                        );
                    }
                } else {
                    unsafe {
                        crate::gemm_aarch64::linear_q8_0_gemv_neon(
                            xs_ptr.as_ptr(),
                            xq_ptr.as_ptr(),
                            w_ptr.as_ptr(),
                            bp,
                            nb,
                            n0,
                            n_end,
                            out_ptr.as_ptr(),
                        );
                    }
                }
            } else if use_i8mm {
                unsafe {
                    crate::gemm_aarch64::linear_q8_0_gemm_i8mm(
                        xs_ptr.as_ptr(),
                        xq_ptr.as_ptr(),
                        w_ptr.as_ptr(),
                        bp,
                        m,
                        k,
                        n,
                        nb,
                        n0,
                        n_end,
                        out_ptr.as_ptr(),
                    );
                }
            } else if use_dotprod {
                unsafe {
                    crate::gemm_aarch64::linear_q8_0_gemm_dotprod(
                        xs_ptr.as_ptr(),
                        xq_ptr.as_ptr(),
                        w_ptr.as_ptr(),
                        bp,
                        m,
                        k,
                        n,
                        nb,
                        n0,
                        n_end,
                        out_ptr.as_ptr(),
                    );
                }
            } else {
                for mi in 0..m {
                    unsafe {
                        crate::gemm_aarch64::linear_q8_0_gemv_neon(
                            xs_ptr.as_ptr().add(mi * nb),
                            xq_ptr.as_ptr().add(mi * k),
                            w_ptr.as_ptr(),
                            bp,
                            nb,
                            n0,
                            n_end,
                            out_ptr.as_ptr().add(mi * n),
                        );
                    }
                }
            }
            return;
        }

        #[allow(unreachable_code)]
        for ni in n0..n_end {
            let w_row = unsafe {
                std::slice::from_raw_parts(w_ptr.as_ptr().add(ni * row_bytes), row_bytes)
            };
            let bv = bp.map_or(0.0, |p| unsafe { *p.add(ni) });
            for mi in 0..m {
                let xs = unsafe { std::slice::from_raw_parts(xs_ptr.as_ptr().add(mi * nb), nb) };
                let xqs = unsafe { std::slice::from_raw_parts(xq_ptr.as_ptr().add(mi * k), k) };
                let val = dot_q8_0_q8_0_scalar(xs, xqs, w_row, nb) + bv;
                unsafe { *out_ptr.as_ptr().add(mi * n + ni) = val };
            }
        }
    });
}

/// Computes `out[m, n] = x[m, k] @ dequant(w_q8[n, k])^T + bias[n]`.
pub fn linear_q8_0(
    pool: &CpuPool,
    x: &[f32],
    w_q8: &[u8],
    bias: Option<&[f32]>,
    m: usize,
    k: usize,
    n: usize,
    out: &mut [f32],
) {
    let mut xq = QuantizedMatrix::new();
    quantize_matrix_q8_0(pool, x, m, k, &mut xq);
    linear_q8_0_prequant(pool, &xq, w_q8, bias, n, out);
}

// ============================================================================
// Linear / MatMul: F32, F16, BF16
// ============================================================================

#[inline]
fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc += x * y;
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2(a: *const f32, b: *const f32, len: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= len {
        let va0 = unsafe { _mm256_loadu_ps(a.add(i)) };
        let vb0 = unsafe { _mm256_loadu_ps(b.add(i)) };
        let va1 = unsafe { _mm256_loadu_ps(a.add(i + 8)) };
        let vb1 = unsafe { _mm256_loadu_ps(b.add(i + 8)) };
        acc0 = _mm256_fmadd_ps(va0, vb0, acc0);
        acc1 = _mm256_fmadd_ps(va1, vb1, acc1);
        i += 16;
    }
    if i + 8 <= len {
        let va0 = unsafe { _mm256_loadu_ps(a.add(i)) };
        let vb0 = unsafe { _mm256_loadu_ps(b.add(i)) };
        acc0 = _mm256_fmadd_ps(va0, vb0, acc0);
        i += 8;
    }
    let mut sum = unsafe { hsum256_ps(_mm256_add_ps(acc0, acc1)) };
    while i < len {
        sum += unsafe { *a.add(i) * *b.add(i) };
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_f32_avx2(dst: *mut f32, src: *const f32, scale: f32, len: usize) {
    use std::arch::x86_64::*;
    let vs = _mm256_set1_ps(scale);
    let mut i = 0usize;
    while i + 16 <= len {
        let d0 = unsafe { _mm256_loadu_ps(dst.add(i)) };
        let s0 = unsafe { _mm256_loadu_ps(src.add(i)) };
        let d1 = unsafe { _mm256_loadu_ps(dst.add(i + 8)) };
        let s1 = unsafe { _mm256_loadu_ps(src.add(i + 8)) };
        unsafe {
            _mm256_storeu_ps(dst.add(i), _mm256_fmadd_ps(s0, vs, d0));
            _mm256_storeu_ps(dst.add(i + 8), _mm256_fmadd_ps(s1, vs, d1));
        }
        i += 16;
    }
    while i + 8 <= len {
        let d0 = unsafe { _mm256_loadu_ps(dst.add(i)) };
        let s0 = unsafe { _mm256_loadu_ps(src.add(i)) };
        unsafe { _mm256_storeu_ps(dst.add(i), _mm256_fmadd_ps(s0, vs, d0)) };
        i += 8;
    }
    while i < len {
        unsafe { *dst.add(i) += *src.add(i) * scale };
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn linear_f32_avx2_tile(
    x_ptr: *const f32,
    x_row_stride: usize,
    w_ptr: *const f32,
    bias: Option<*const f32>,
    m: usize,
    k: usize,
    n: usize,
    n0: usize,
    n_end: usize,
    out_ptr: *mut f32,
) {
    use std::arch::x86_64::*;
    let mut ni = n0;
    while ni + 2 <= n_end {
        let w0 = unsafe { w_ptr.add(ni * k) };
        let w1 = unsafe { w0.add(k) };
        let b0 = bias.map_or(0.0, |bp| unsafe { *bp.add(ni) });
        let b1 = bias.map_or(0.0, |bp| unsafe { *bp.add(ni + 1) });

        let mut mi = 0usize;
        while mi + 4 <= m {
            let x0 = unsafe { x_ptr.add(mi * x_row_stride) };
            let x1 = unsafe { x0.add(x_row_stride) };
            let x2 = unsafe { x1.add(x_row_stride) };
            let x3 = unsafe { x2.add(x_row_stride) };

            let mut a00 = _mm256_setzero_ps();
            let mut a01 = _mm256_setzero_ps();
            let mut a10 = _mm256_setzero_ps();
            let mut a11 = _mm256_setzero_ps();
            let mut a20 = _mm256_setzero_ps();
            let mut a21 = _mm256_setzero_ps();
            let mut a30 = _mm256_setzero_ps();
            let mut a31 = _mm256_setzero_ps();

            let mut kk = 0usize;
            while kk + 8 <= k {
                let vw0 = unsafe { _mm256_loadu_ps(w0.add(kk)) };
                let vw1 = unsafe { _mm256_loadu_ps(w1.add(kk)) };
                let vx0 = unsafe { _mm256_loadu_ps(x0.add(kk)) };
                a00 = _mm256_fmadd_ps(vx0, vw0, a00);
                a01 = _mm256_fmadd_ps(vx0, vw1, a01);
                let vx1 = unsafe { _mm256_loadu_ps(x1.add(kk)) };
                a10 = _mm256_fmadd_ps(vx1, vw0, a10);
                a11 = _mm256_fmadd_ps(vx1, vw1, a11);
                let vx2 = unsafe { _mm256_loadu_ps(x2.add(kk)) };
                a20 = _mm256_fmadd_ps(vx2, vw0, a20);
                a21 = _mm256_fmadd_ps(vx2, vw1, a21);
                let vx3 = unsafe { _mm256_loadu_ps(x3.add(kk)) };
                a30 = _mm256_fmadd_ps(vx3, vw0, a30);
                a31 = _mm256_fmadd_ps(vx3, vw1, a31);
                kk += 8;
            }

            let mut y00 = unsafe { hsum256_ps(a00) } + b0;
            let mut y01 = unsafe { hsum256_ps(a01) } + b1;
            let mut y10 = unsafe { hsum256_ps(a10) } + b0;
            let mut y11 = unsafe { hsum256_ps(a11) } + b1;
            let mut y20 = unsafe { hsum256_ps(a20) } + b0;
            let mut y21 = unsafe { hsum256_ps(a21) } + b1;
            let mut y30 = unsafe { hsum256_ps(a30) } + b0;
            let mut y31 = unsafe { hsum256_ps(a31) } + b1;

            while kk < k {
                let sw0 = unsafe { *w0.add(kk) };
                let sw1 = unsafe { *w1.add(kk) };
                let sx0 = unsafe { *x0.add(kk) };
                let sx1 = unsafe { *x1.add(kk) };
                let sx2 = unsafe { *x2.add(kk) };
                let sx3 = unsafe { *x3.add(kk) };
                y00 += sx0 * sw0;
                y01 += sx0 * sw1;
                y10 += sx1 * sw0;
                y11 += sx1 * sw1;
                y20 += sx2 * sw0;
                y21 += sx2 * sw1;
                y30 += sx3 * sw0;
                y31 += sx3 * sw1;
                kk += 1;
            }

            unsafe {
                *out_ptr.add(mi * n + ni) = y00;
                *out_ptr.add(mi * n + ni + 1) = y01;
                *out_ptr.add((mi + 1) * n + ni) = y10;
                *out_ptr.add((mi + 1) * n + ni + 1) = y11;
                *out_ptr.add((mi + 2) * n + ni) = y20;
                *out_ptr.add((mi + 2) * n + ni + 1) = y21;
                *out_ptr.add((mi + 3) * n + ni) = y30;
                *out_ptr.add((mi + 3) * n + ni + 1) = y31;
            }
            mi += 4;
        }

        while mi < m {
            let x0 = unsafe { x_ptr.add(mi * x_row_stride) };
            let y0 = unsafe { dot_f32_avx2(x0, w0, k) } + b0;
            let y1 = unsafe { dot_f32_avx2(x0, w1, k) } + b1;
            unsafe {
                *out_ptr.add(mi * n + ni) = y0;
                *out_ptr.add(mi * n + ni + 1) = y1;
            }
            mi += 1;
        }
        ni += 2;
    }

    if ni < n_end {
        let w0 = unsafe { w_ptr.add(ni * k) };
        let b0 = bias.map_or(0.0, |bp| unsafe { *bp.add(ni) });
        for mi in 0..m {
            let x0 = unsafe { x_ptr.add(mi * x_row_stride) };
            let y0 = unsafe { dot_f32_avx2(x0, w0, k) } + b0;
            unsafe { *out_ptr.add(mi * n + ni) = y0 };
        }
    }
}

/// Computes `out[m, n] = x_rows[m, k] @ w[n, k]^T + bias[n]` for `f32` weights
/// where row `mi` of `x` starts at `x[mi * x_row_stride..mi * x_row_stride + k]`.
#[allow(clippy::too_many_arguments)]
pub fn linear_f32_strided_x(
    pool: &CpuPool,
    x: &[f32],
    x_row_stride: usize,
    w: &[f32],
    bias: Option<&[f32]>,
    m: usize,
    k: usize,
    n: usize,
    out: &mut [f32],
) {
    assert!(x.len() >= if m == 0 { 0 } else { (m - 1) * x_row_stride + k });
    assert!(w.len() >= n * k);
    assert!(out.len() >= m * n);
    if let Some(b) = bias {
        assert!(b.len() >= n);
    }
    if m == 0 || n == 0 {
        return;
    }

    #[cfg(target_arch = "x86_64")]
    let use_avx2_fma = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    #[cfg(target_arch = "aarch64")]
    let use_neon = std::arch::is_aarch64_feature_detected!("neon");

    let x_ptr = SendConstPtr(x.as_ptr());
    let w_ptr = SendConstPtr(w.as_ptr());
    let b_ptr = bias.map(|b| SendConstPtr(b.as_ptr()));
    let out_ptr = SendMutPtr(out.as_mut_ptr());

    let n_groups = n.div_ceil(4);
    let min_groups = if m * n * k < 64 * 1024 { n_groups } else { 2 };

    pool.parallel_for(n_groups, min_groups, |g0, g1| {
        let n0 = g0 * 4;
        let n_end = (g1 * 4).min(n);
        if n0 >= n_end {
            return;
        }
        let bp = b_ptr.map(|p| p.as_ptr());
        #[cfg(target_arch = "x86_64")]
        if use_avx2_fma {
            unsafe {
                linear_f32_avx2_tile(
                    x_ptr.as_ptr(),
                    x_row_stride,
                    w_ptr.as_ptr(),
                    bp,
                    m,
                    k,
                    n,
                    n0,
                    n_end,
                    out_ptr.as_ptr(),
                );
            }
            return;
        }
        #[cfg(target_arch = "aarch64")]
        if use_neon {
            unsafe {
                crate::gemm_aarch64::linear_f32_gemm_neon(
                    x_ptr.as_ptr(),
                    x_row_stride,
                    w_ptr.as_ptr(),
                    bp,
                    m,
                    k,
                    n,
                    n0,
                    n_end,
                    out_ptr.as_ptr(),
                );
            }
            return;
        }
        for ni in n0..n_end {
            let wr = unsafe { std::slice::from_raw_parts(w_ptr.as_ptr().add(ni * k), k) };
            let bv = bp.map_or(0.0, |p| unsafe { *p.add(ni) });
            for mi in 0..m {
                let xr =
                    unsafe { std::slice::from_raw_parts(x_ptr.as_ptr().add(mi * x_row_stride), k) };
                unsafe { *out_ptr.as_ptr().add(mi * n + ni) = dot_f32_scalar(xr, wr) + bv };
            }
        }
    });
}

/// Computes `out[m, n] = x[m, k] @ w[n, k]^T + bias[n]` for `f32` weights.
pub fn linear_f32(
    pool: &CpuPool,
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    m: usize,
    k: usize,
    n: usize,
    out: &mut [f32],
) {
    linear_f32_strided_x(pool, x, k, w, bias, m, k, n, out);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn linear_f16_avx2_tile(
    x_ptr: *const f32,
    w_ptr: *const u8,
    bias: Option<*const f32>,
    m: usize,
    k: usize,
    n: usize,
    n0: usize,
    n_end: usize,
    out_ptr: *mut f32,
) {
    use std::arch::x86_64::*;
    let row_bytes = k * 2;
    let mut ni = n0;
    while ni + 2 <= n_end {
        let w0 = unsafe { w_ptr.add(ni * row_bytes) };
        let w1 = unsafe { w0.add(row_bytes) };
        let b0 = bias.map_or(0.0, |bp| unsafe { *bp.add(ni) });
        let b1 = bias.map_or(0.0, |bp| unsafe { *bp.add(ni + 1) });

        let mut mi = 0usize;
        while mi + 4 <= m {
            let x0 = unsafe { x_ptr.add(mi * k) };
            let x1 = unsafe { x0.add(k) };
            let x2 = unsafe { x1.add(k) };
            let x3 = unsafe { x2.add(k) };

            let mut a00 = _mm256_setzero_ps();
            let mut a01 = _mm256_setzero_ps();
            let mut a10 = _mm256_setzero_ps();
            let mut a11 = _mm256_setzero_ps();
            let mut a20 = _mm256_setzero_ps();
            let mut a21 = _mm256_setzero_ps();
            let mut a30 = _mm256_setzero_ps();
            let mut a31 = _mm256_setzero_ps();

            let mut kk = 0usize;
            while kk + 8 <= k {
                let vw0 =
                    _mm256_cvtph_ps(unsafe { _mm_loadu_si128(w0.add(kk * 2).cast::<__m128i>()) });
                let vw1 =
                    _mm256_cvtph_ps(unsafe { _mm_loadu_si128(w1.add(kk * 2).cast::<__m128i>()) });
                let vx0 = unsafe { _mm256_loadu_ps(x0.add(kk)) };
                a00 = _mm256_fmadd_ps(vx0, vw0, a00);
                a01 = _mm256_fmadd_ps(vx0, vw1, a01);
                let vx1 = unsafe { _mm256_loadu_ps(x1.add(kk)) };
                a10 = _mm256_fmadd_ps(vx1, vw0, a10);
                a11 = _mm256_fmadd_ps(vx1, vw1, a11);
                let vx2 = unsafe { _mm256_loadu_ps(x2.add(kk)) };
                a20 = _mm256_fmadd_ps(vx2, vw0, a20);
                a21 = _mm256_fmadd_ps(vx2, vw1, a21);
                let vx3 = unsafe { _mm256_loadu_ps(x3.add(kk)) };
                a30 = _mm256_fmadd_ps(vx3, vw0, a30);
                a31 = _mm256_fmadd_ps(vx3, vw1, a31);
                kk += 8;
            }

            let mut y00 = unsafe { hsum256_ps(a00) } + b0;
            let mut y01 = unsafe { hsum256_ps(a01) } + b1;
            let mut y10 = unsafe { hsum256_ps(a10) } + b0;
            let mut y11 = unsafe { hsum256_ps(a11) } + b1;
            let mut y20 = unsafe { hsum256_ps(a20) } + b0;
            let mut y21 = unsafe { hsum256_ps(a21) } + b1;
            let mut y30 = unsafe { hsum256_ps(a30) } + b0;
            let mut y31 = unsafe { hsum256_ps(a31) } + b1;

            while kk < k {
                let sw0 = f16_to_f32(unsafe { (w0.add(kk * 2) as *const u16).read_unaligned() }.to_le());
                let sw1 = f16_to_f32(unsafe { (w1.add(kk * 2) as *const u16).read_unaligned() }.to_le());
                let sx0 = unsafe { *x0.add(kk) };
                let sx1 = unsafe { *x1.add(kk) };
                let sx2 = unsafe { *x2.add(kk) };
                let sx3 = unsafe { *x3.add(kk) };
                y00 += sx0 * sw0;
                y01 += sx0 * sw1;
                y10 += sx1 * sw0;
                y11 += sx1 * sw1;
                y20 += sx2 * sw0;
                y21 += sx2 * sw1;
                y30 += sx3 * sw0;
                y31 += sx3 * sw1;
                kk += 1;
            }

            unsafe {
                *out_ptr.add(mi * n + ni) = y00;
                *out_ptr.add(mi * n + ni + 1) = y01;
                *out_ptr.add((mi + 1) * n + ni) = y10;
                *out_ptr.add((mi + 1) * n + ni + 1) = y11;
                *out_ptr.add((mi + 2) * n + ni) = y20;
                *out_ptr.add((mi + 2) * n + ni + 1) = y21;
                *out_ptr.add((mi + 3) * n + ni) = y30;
                *out_ptr.add((mi + 3) * n + ni + 1) = y31;
            }
            mi += 4;
        }

        while mi < m {
            let x0 = unsafe { x_ptr.add(mi * k) };
            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut kk = 0usize;
            while kk + 8 <= k {
                let vx = unsafe { _mm256_loadu_ps(x0.add(kk)) };
                let vw0 =
                    _mm256_cvtph_ps(unsafe { _mm_loadu_si128(w0.add(kk * 2).cast::<__m128i>()) });
                let vw1 =
                    _mm256_cvtph_ps(unsafe { _mm_loadu_si128(w1.add(kk * 2).cast::<__m128i>()) });
                a0 = _mm256_fmadd_ps(vx, vw0, a0);
                a1 = _mm256_fmadd_ps(vx, vw1, a1);
                kk += 8;
            }
            let mut y0 = unsafe { hsum256_ps(a0) } + b0;
            let mut y1 = unsafe { hsum256_ps(a1) } + b1;
            while kk < k {
                let sx = unsafe { *x0.add(kk) };
                y0 += sx * f16_to_f32(unsafe { (w0.add(kk * 2) as *const u16).read_unaligned() }.to_le());
                y1 += sx * f16_to_f32(unsafe { (w1.add(kk * 2) as *const u16).read_unaligned() }.to_le());
                kk += 1;
            }
            unsafe {
                *out_ptr.add(mi * n + ni) = y0;
                *out_ptr.add(mi * n + ni + 1) = y1;
            }
            mi += 1;
        }
        ni += 2;
    }

    if ni < n_end {
        let w0 = unsafe { w_ptr.add(ni * row_bytes) };
        let b0 = bias.map_or(0.0, |bp| unsafe { *bp.add(ni) });
        for mi in 0..m {
            let x0 = unsafe { x_ptr.add(mi * k) };
            let mut a0 = _mm256_setzero_ps();
            let mut kk = 0usize;
            while kk + 8 <= k {
                let vx = unsafe { _mm256_loadu_ps(x0.add(kk)) };
                let vw0 =
                    _mm256_cvtph_ps(unsafe { _mm_loadu_si128(w0.add(kk * 2).cast::<__m128i>()) });
                a0 = _mm256_fmadd_ps(vx, vw0, a0);
                kk += 8;
            }
            let mut y0 = unsafe { hsum256_ps(a0) } + b0;
            while kk < k {
                y0 += unsafe { *x0.add(kk) }
                    * f16_to_f32(unsafe { (w0.add(kk * 2) as *const u16).read_unaligned() }.to_le());
                kk += 1;
            }
            unsafe { *out_ptr.add(mi * n + ni) = y0 };
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn linear_bf16_avx2_tile(
    x_ptr: *const f32,
    w_ptr: *const u8,
    bias: Option<*const f32>,
    m: usize,
    k: usize,
    n: usize,
    n0: usize,
    n_end: usize,
    out_ptr: *mut f32,
) {
    use std::arch::x86_64::*;
    let row_bytes = k * 2;
    let mut ni = n0;
    while ni + 2 <= n_end {
        let w0 = unsafe { w_ptr.add(ni * row_bytes) };
        let w1 = unsafe { w0.add(row_bytes) };
        let b0 = bias.map_or(0.0, |bp| unsafe { *bp.add(ni) });
        let b1 = bias.map_or(0.0, |bp| unsafe { *bp.add(ni + 1) });

        let mut mi = 0usize;
        while mi + 4 <= m {
            let x0 = unsafe { x_ptr.add(mi * k) };
            let x1 = unsafe { x0.add(k) };
            let x2 = unsafe { x1.add(k) };
            let x3 = unsafe { x2.add(k) };

            let mut a00 = _mm256_setzero_ps();
            let mut a01 = _mm256_setzero_ps();
            let mut a10 = _mm256_setzero_ps();
            let mut a11 = _mm256_setzero_ps();
            let mut a20 = _mm256_setzero_ps();
            let mut a21 = _mm256_setzero_ps();
            let mut a30 = _mm256_setzero_ps();
            let mut a31 = _mm256_setzero_ps();

            let mut kk = 0usize;
            while kk + 8 <= k {
                let vw0 = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(
                    unsafe { _mm_loadu_si128(w0.add(kk * 2).cast::<__m128i>()) },
                )));
                let vw1 = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(
                    unsafe { _mm_loadu_si128(w1.add(kk * 2).cast::<__m128i>()) },
                )));
                let vx0 = unsafe { _mm256_loadu_ps(x0.add(kk)) };
                a00 = _mm256_fmadd_ps(vx0, vw0, a00);
                a01 = _mm256_fmadd_ps(vx0, vw1, a01);
                let vx1 = unsafe { _mm256_loadu_ps(x1.add(kk)) };
                a10 = _mm256_fmadd_ps(vx1, vw0, a10);
                a11 = _mm256_fmadd_ps(vx1, vw1, a11);
                let vx2 = unsafe { _mm256_loadu_ps(x2.add(kk)) };
                a20 = _mm256_fmadd_ps(vx2, vw0, a20);
                a21 = _mm256_fmadd_ps(vx2, vw1, a21);
                let vx3 = unsafe { _mm256_loadu_ps(x3.add(kk)) };
                a30 = _mm256_fmadd_ps(vx3, vw0, a30);
                a31 = _mm256_fmadd_ps(vx3, vw1, a31);
                kk += 8;
            }

            let mut y00 = unsafe { hsum256_ps(a00) } + b0;
            let mut y01 = unsafe { hsum256_ps(a01) } + b1;
            let mut y10 = unsafe { hsum256_ps(a10) } + b0;
            let mut y11 = unsafe { hsum256_ps(a11) } + b1;
            let mut y20 = unsafe { hsum256_ps(a20) } + b0;
            let mut y21 = unsafe { hsum256_ps(a21) } + b1;
            let mut y30 = unsafe { hsum256_ps(a30) } + b0;
            let mut y31 = unsafe { hsum256_ps(a31) } + b1;

            while kk < k {
                let sw0 = bf16_to_f32(unsafe { (w0.add(kk * 2) as *const u16).read_unaligned() }.to_le());
                let sw1 = bf16_to_f32(unsafe { (w1.add(kk * 2) as *const u16).read_unaligned() }.to_le());
                let sx0 = unsafe { *x0.add(kk) };
                let sx1 = unsafe { *x1.add(kk) };
                let sx2 = unsafe { *x2.add(kk) };
                let sx3 = unsafe { *x3.add(kk) };
                y00 += sx0 * sw0;
                y01 += sx0 * sw1;
                y10 += sx1 * sw0;
                y11 += sx1 * sw1;
                y20 += sx2 * sw0;
                y21 += sx2 * sw1;
                y30 += sx3 * sw0;
                y31 += sx3 * sw1;
                kk += 1;
            }

            unsafe {
                *out_ptr.add(mi * n + ni) = y00;
                *out_ptr.add(mi * n + ni + 1) = y01;
                *out_ptr.add((mi + 1) * n + ni) = y10;
                *out_ptr.add((mi + 1) * n + ni + 1) = y11;
                *out_ptr.add((mi + 2) * n + ni) = y20;
                *out_ptr.add((mi + 2) * n + ni + 1) = y21;
                *out_ptr.add((mi + 3) * n + ni) = y30;
                *out_ptr.add((mi + 3) * n + ni + 1) = y31;
            }
            mi += 4;
        }

        while mi < m {
            let x0 = unsafe { x_ptr.add(mi * k) };
            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut kk = 0usize;
            while kk + 8 <= k {
                let vx = unsafe { _mm256_loadu_ps(x0.add(kk)) };
                let vw0 = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(
                    unsafe { _mm_loadu_si128(w0.add(kk * 2).cast::<__m128i>()) },
                )));
                let vw1 = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(
                    unsafe { _mm_loadu_si128(w1.add(kk * 2).cast::<__m128i>()) },
                )));
                a0 = _mm256_fmadd_ps(vx, vw0, a0);
                a1 = _mm256_fmadd_ps(vx, vw1, a1);
                kk += 8;
            }
            let mut y0 = unsafe { hsum256_ps(a0) } + b0;
            let mut y1 = unsafe { hsum256_ps(a1) } + b1;
            while kk < k {
                let sx = unsafe { *x0.add(kk) };
                y0 += sx * bf16_to_f32(unsafe { (w0.add(kk * 2) as *const u16).read_unaligned() }.to_le());
                y1 += sx * bf16_to_f32(unsafe { (w1.add(kk * 2) as *const u16).read_unaligned() }.to_le());
                kk += 1;
            }
            unsafe {
                *out_ptr.add(mi * n + ni) = y0;
                *out_ptr.add(mi * n + ni + 1) = y1;
            }
            mi += 1;
        }
        ni += 2;
    }

    if ni < n_end {
        let w0 = unsafe { w_ptr.add(ni * row_bytes) };
        let b0 = bias.map_or(0.0, |bp| unsafe { *bp.add(ni) });
        for mi in 0..m {
            let x0 = unsafe { x_ptr.add(mi * k) };
            let mut a0 = _mm256_setzero_ps();
            let mut kk = 0usize;
            while kk + 8 <= k {
                let vx = unsafe { _mm256_loadu_ps(x0.add(kk)) };
                let vw0 = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(
                    unsafe { _mm_loadu_si128(w0.add(kk * 2).cast::<__m128i>()) },
                )));
                a0 = _mm256_fmadd_ps(vx, vw0, a0);
                kk += 8;
            }
            let mut y0 = unsafe { hsum256_ps(a0) } + b0;
            while kk < k {
                y0 += unsafe { *x0.add(kk) }
                    * bf16_to_f32(unsafe { (w0.add(kk * 2) as *const u16).read_unaligned() }.to_le());
                kk += 1;
            }
            unsafe { *out_ptr.add(mi * n + ni) = y0 };
        }
    }
}

/// Computes `out[m, n] = x[m, k] @ f16_le(w_bytes[n, k])^T + bias[n]` from unaligned LE bytes.
#[allow(clippy::too_many_arguments)]
pub fn linear_f16_bytes(
    pool: &CpuPool,
    x: &[f32],
    w_bytes: &[u8],
    bias: Option<&[f32]>,
    m: usize,
    k: usize,
    n: usize,
    out: &mut [f32],
) {
    assert!(x.len() >= m * k);
    assert!(w_bytes.len() >= n * k * 2);
    assert!(out.len() >= m * n);
    if let Some(b) = bias {
        assert!(b.len() >= n);
    }
    if m == 0 || n == 0 {
        return;
    }

    #[cfg(target_arch = "x86_64")]
    let use_avx2_f16c = is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
        && is_x86_feature_detected!("f16c");
    #[cfg(target_arch = "aarch64")]
    let use_neon = std::arch::is_aarch64_feature_detected!("neon");

    let x_ptr = SendConstPtr(x.as_ptr());
    let w_ptr = SendConstPtr(w_bytes.as_ptr());
    let b_ptr = bias.map(|b| SendConstPtr(b.as_ptr()));
    let out_ptr = SendMutPtr(out.as_mut_ptr());

    let n_groups = n.div_ceil(4);
    let min_groups = if m * n * k < 64 * 1024 { n_groups } else { 2 };

    pool.parallel_for(n_groups, min_groups, |g0, g1| {
        let n0 = g0 * 4;
        let n_end = (g1 * 4).min(n);
        if n0 >= n_end {
            return;
        }
        let bp = b_ptr.map(|p| p.as_ptr());
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        if use_neon {
            unsafe {
                crate::gemm_aarch64::linear_f16_gemm_neon(
                    x_ptr.as_ptr(),
                    w_ptr.as_ptr(),
                    bp,
                    m,
                    k,
                    n,
                    n0,
                    n_end,
                    out_ptr.as_ptr(),
                );
            }
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if use_avx2_f16c {
            unsafe {
                linear_f16_avx2_tile(
                    x_ptr.as_ptr(),
                    w_ptr.as_ptr(),
                    bp,
                    m,
                    k,
                    n,
                    n0,
                    n_end,
                    out_ptr.as_ptr(),
                );
            }
            return;
        }
        let row_bytes = k * 2;
        for ni in n0..n_end {
            let bv = bp.map_or(0.0, |p| unsafe { *p.add(ni) });
            let w_row = unsafe { w_ptr.as_ptr().add(ni * row_bytes) };
            for mi in 0..m {
                let x_row = unsafe { std::slice::from_raw_parts(x_ptr.as_ptr().add(mi * k), k) };
                let mut acc = 0.0f32;
                for i in 0..k {
                    let bits = u16::from_le_bytes(unsafe {
                        [*w_row.add(i * 2), *w_row.add(i * 2 + 1)]
                    });
                    acc += x_row[i] * f16_to_f32(bits);
                }
                unsafe { *out_ptr.as_ptr().add(mi * n + ni) = acc + bv };
            }
        }
    });
}

/// Computes `out[m, n] = x[m, k] @ f16(w_f16[n, k])^T + bias[n]`.
#[allow(clippy::too_many_arguments)]
pub fn linear_f16(
    pool: &CpuPool,
    x: &[f32],
    w_f16: &[u16],
    bias: Option<&[f32]>,
    m: usize,
    k: usize,
    n: usize,
    out: &mut [f32],
) {
    assert!(w_f16.len() >= n * k);
    #[cfg(target_endian = "little")]
    {
        let w_bytes = unsafe {
            std::slice::from_raw_parts(w_f16.as_ptr().cast::<u8>(), w_f16.len() * 2)
        };
        linear_f16_bytes(pool, x, w_bytes, bias, m, k, n, out);
    }
    #[cfg(not(target_endian = "little"))]
    {
        assert!(x.len() >= m * k);
        assert!(out.len() >= m * n);
        if let Some(b) = bias {
            assert!(b.len() >= n);
        }
        if m == 0 || n == 0 {
            return;
        }
        let x_ptr = SendConstPtr(x.as_ptr());
        let w_ptr = SendConstPtr(w_f16.as_ptr());
        let b_ptr = bias.map(|b| SendConstPtr(b.as_ptr()));
        let out_ptr = SendMutPtr(out.as_mut_ptr());
        let min_n = if m * n * k < 64 * 1024 { n } else { 4 };
        pool.parallel_for(n, min_n, |n0, n1| {
            for ni in n0..n1 {
                let bv = b_ptr.map_or(0.0, |p| unsafe { *p.as_ptr().add(ni) });
                let w_row = unsafe { std::slice::from_raw_parts(w_ptr.as_ptr().add(ni * k), k) };
                for mi in 0..m {
                    let x_row = unsafe { std::slice::from_raw_parts(x_ptr.as_ptr().add(mi * k), k) };
                    let mut acc = 0.0f32;
                    for i in 0..k {
                        acc += x_row[i] * f16_to_f32(w_row[i]);
                    }
                    unsafe { *out_ptr.as_ptr().add(mi * n + ni) = acc + bv };
                }
            }
        });
    }
}

/// Computes `out[m, n] = x[m, k] @ bf16_le(w_bytes[n, k])^T + bias[n]` from unaligned LE bytes.
#[allow(clippy::too_many_arguments)]
pub fn linear_bf16_bytes(
    pool: &CpuPool,
    x: &[f32],
    w_bytes: &[u8],
    bias: Option<&[f32]>,
    m: usize,
    k: usize,
    n: usize,
    out: &mut [f32],
) {
    assert!(x.len() >= m * k);
    assert!(w_bytes.len() >= n * k * 2);
    assert!(out.len() >= m * n);
    if let Some(b) = bias {
        assert!(b.len() >= n);
    }
    if m == 0 || n == 0 {
        return;
    }

    #[cfg(target_arch = "x86_64")]
    let use_avx2_fma = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    #[cfg(target_arch = "aarch64")]
    let use_neon = std::arch::is_aarch64_feature_detected!("neon");

    let x_ptr = SendConstPtr(x.as_ptr());
    let w_ptr = SendConstPtr(w_bytes.as_ptr());
    let b_ptr = bias.map(|b| SendConstPtr(b.as_ptr()));
    let out_ptr = SendMutPtr(out.as_mut_ptr());

    let n_groups = n.div_ceil(4);
    let min_groups = if m * n * k < 64 * 1024 { n_groups } else { 2 };

    pool.parallel_for(n_groups, min_groups, |g0, g1| {
        let n0 = g0 * 4;
        let n_end = (g1 * 4).min(n);
        if n0 >= n_end {
            return;
        }
        let bp = b_ptr.map(|p| p.as_ptr());
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        if use_neon {
            unsafe {
                crate::gemm_aarch64::linear_bf16_gemm_neon(
                    x_ptr.as_ptr(),
                    w_ptr.as_ptr(),
                    bp,
                    m,
                    k,
                    n,
                    n0,
                    n_end,
                    out_ptr.as_ptr(),
                );
            }
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if use_avx2_fma {
            unsafe {
                linear_bf16_avx2_tile(
                    x_ptr.as_ptr(),
                    w_ptr.as_ptr(),
                    bp,
                    m,
                    k,
                    n,
                    n0,
                    n_end,
                    out_ptr.as_ptr(),
                );
            }
            return;
        }
        let row_bytes = k * 2;
        for ni in n0..n_end {
            let bv = bp.map_or(0.0, |p| unsafe { *p.add(ni) });
            let w_row = unsafe { w_ptr.as_ptr().add(ni * row_bytes) };
            for mi in 0..m {
                let x_row = unsafe { std::slice::from_raw_parts(x_ptr.as_ptr().add(mi * k), k) };
                let mut acc = 0.0f32;
                for i in 0..k {
                    let bits = u16::from_le_bytes(unsafe {
                        [*w_row.add(i * 2), *w_row.add(i * 2 + 1)]
                    });
                    acc += x_row[i] * bf16_to_f32(bits);
                }
                unsafe { *out_ptr.as_ptr().add(mi * n + ni) = acc + bv };
            }
        }
    });
}

/// Computes `out[m, n] = x[m, k] @ bf16(w_bf16[n, k])^T + bias[n]`.
#[allow(clippy::too_many_arguments)]
pub fn linear_bf16(
    pool: &CpuPool,
    x: &[f32],
    w_bf16: &[u16],
    bias: Option<&[f32]>,
    m: usize,
    k: usize,
    n: usize,
    out: &mut [f32],
) {
    assert!(w_bf16.len() >= n * k);
    #[cfg(target_endian = "little")]
    {
        let w_bytes = unsafe {
            std::slice::from_raw_parts(w_bf16.as_ptr().cast::<u8>(), w_bf16.len() * 2)
        };
        linear_bf16_bytes(pool, x, w_bytes, bias, m, k, n, out);
    }
    #[cfg(not(target_endian = "little"))]
    {
        assert!(x.len() >= m * k);
        assert!(out.len() >= m * n);
        if let Some(b) = bias {
            assert!(b.len() >= n);
        }
        if m == 0 || n == 0 {
            return;
        }
        let x_ptr = SendConstPtr(x.as_ptr());
        let w_ptr = SendConstPtr(w_bf16.as_ptr());
        let b_ptr = bias.map(|b| SendConstPtr(b.as_ptr()));
        let out_ptr = SendMutPtr(out.as_mut_ptr());
        let min_n = if m * n * k < 64 * 1024 { n } else { 4 };
        pool.parallel_for(n, min_n, |n0, n1| {
            for ni in n0..n1 {
                let bv = b_ptr.map_or(0.0, |p| unsafe { *p.as_ptr().add(ni) });
                let w_row = unsafe { std::slice::from_raw_parts(w_ptr.as_ptr().add(ni * k), k) };
                for mi in 0..m {
                    let x_row = unsafe { std::slice::from_raw_parts(x_ptr.as_ptr().add(mi * k), k) };
                    let mut acc = 0.0f32;
                    for i in 0..k {
                        acc += x_row[i] * bf16_to_f32(w_row[i]);
                    }
                    unsafe { *out_ptr.as_ptr().add(mi * n + ni) = acc + bv };
                }
            }
        });
    }
}

// ============================================================================
// Embeddings
// ============================================================================

/// Dequantize one row of a `Q8_0` embedding table `[vocab, dim]` into `out`.
pub fn embed_lookup_q8_0(w_q8: &[u8], token_id: usize, dim: usize, out: &mut [f32]) {
    assert_eq!(dim % Q8_0_BLOCK_ELEMS, 0, "dim must be a multiple of 32");
    assert!(out.len() >= dim);
    let nb = dim / Q8_0_BLOCK_ELEMS;
    let row_bytes = nb * Q8_0_BLOCK_BYTES;
    let start = token_id * row_bytes;
    let row = &w_q8[start..start + row_bytes];
    for b in 0..nb {
        let blk = &row[b * Q8_0_BLOCK_BYTES..(b + 1) * Q8_0_BLOCK_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dst = &mut out[b * Q8_0_BLOCK_ELEMS..(b + 1) * Q8_0_BLOCK_ELEMS];
        for i in 0..Q8_0_BLOCK_ELEMS {
            dst[i] = f32::from(blk[2 + i] as i8) * d;
        }
    }
}

/// Copy one row of an `f32` embedding table `[vocab, dim]` into `out`.
pub fn embed_lookup_f32(w: &[f32], token_id: usize, dim: usize, out: &mut [f32]) {
    assert!(out.len() >= dim);
    let start = token_id * dim;
    out[..dim].copy_from_slice(&w[start..start + dim]);
}

/// Dequantize one row of an `f16` embedding table `[vocab, dim]` into `out`.
pub fn embed_lookup_f16(w_f16: &[u16], token_id: usize, dim: usize, out: &mut [f32]) {
    assert!(out.len() >= dim);
    let row = &w_f16[token_id * dim..(token_id + 1) * dim];
    for (dst, &bits) in out[..dim].iter_mut().zip(row.iter()) {
        *dst = f16_to_f32(bits);
    }
}

/// Dequantize one row of a `bf16` embedding table `[vocab, dim]` into `out`.
pub fn embed_lookup_bf16(w_bf16: &[u16], token_id: usize, dim: usize, out: &mut [f32]) {
    assert!(out.len() >= dim);
    let row = &w_bf16[token_id * dim..(token_id + 1) * dim];
    for (dst, &bits) in out[..dim].iter_mut().zip(row.iter()) {
        *dst = bf16_to_f32(bits);
    }
}

// ============================================================================
// Norms, Activations, RoPE
// ============================================================================

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn rms_norm_row_avx2(
    src: *const f32,
    weight: *const f32,
    dst: *mut f32,
    inv_dim: f64,
    eps64: f64,
    dim: usize,
) {
    use std::arch::x86_64::*;
    let mut sum0 = _mm256_setzero_pd();
    let mut sum1 = _mm256_setzero_pd();
    let mut i = 0usize;
    while i + 8 <= dim {
        let lo = unsafe { _mm256_cvtps_pd(_mm_loadu_ps(src.add(i))) };
        let hi = unsafe { _mm256_cvtps_pd(_mm_loadu_ps(src.add(i + 4))) };
        sum0 = _mm256_fmadd_pd(lo, lo, sum0);
        sum1 = _mm256_fmadd_pd(hi, hi, sum1);
        i += 8;
    }
    if i + 4 <= dim {
        let lo = unsafe { _mm256_cvtps_pd(_mm_loadu_ps(src.add(i))) };
        sum0 = _mm256_fmadd_pd(lo, lo, sum0);
        i += 4;
    }
    let s = _mm256_add_pd(sum0, sum1);
    let hi128 = _mm256_extractf128_pd(s, 1);
    let lo128 = _mm256_castpd256_pd128(s);
    let s2 = _mm_add_pd(lo128, hi128);
    let s1 = _mm_add_sd(s2, _mm_unpackhi_pd(s2, s2));
    let mut sum_sq = _mm_cvtsd_f64(s1);
    while i < dim {
        let vf = f64::from(unsafe { *src.add(i) });
        sum_sq += vf * vf;
        i += 1;
    }
    let inv_rms = (1.0f64 / (sum_sq * inv_dim + eps64).sqrt()) as f32;
    let v_inv = _mm256_set1_ps(inv_rms);
    let mut j = 0usize;
    while j + 8 <= dim {
        let vx = unsafe { _mm256_loadu_ps(src.add(j)) };
        let vw = unsafe { _mm256_loadu_ps(weight.add(j)) };
        let vo = _mm256_mul_ps(_mm256_mul_ps(vx, v_inv), vw);
        unsafe { _mm256_storeu_ps(dst.add(j), vo) };
        j += 8;
    }
    while j < dim {
        unsafe { *dst.add(j) = *src.add(j) * inv_rms * *weight.add(j) };
        j += 1;
    }
}

/// RMSNorm over `rows` rows of length `dim`, using `f64` sum-of-squares for
/// precision with tiny `eps` values such as `2.44140625e-10`.
pub fn rms_norm_rows(
    x: &[f32],
    weight: &[f32],
    eps: f32,
    rows: usize,
    dim: usize,
    out: &mut [f32],
) {
    assert!(x.len() >= rows * dim);
    assert!(weight.len() >= dim);
    assert!(out.len() >= rows * dim);
    if rows == 0 || dim == 0 {
        return;
    }
    let inv_dim = 1.0f64 / (dim as f64);
    let eps64 = f64::from(eps);
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        let xp = x.as_ptr();
        let wp = weight.as_ptr();
        let op = out.as_mut_ptr();
        for r in 0..rows {
            unsafe {
                rms_norm_row_avx2(xp.add(r * dim), wp, op.add(r * dim), inv_dim, eps64, dim);
            }
        }
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        let xp = x.as_ptr();
        let wp = weight.as_ptr();
        let op = out.as_mut_ptr();
        for r in 0..rows {
            unsafe {
                crate::neon_ops::rms_norm_row_neon(
                    xp.add(r * dim),
                    wp,
                    op.add(r * dim),
                    inv_dim,
                    eps64,
                    dim,
                );
            }
        }
        return;
    }
    for r in 0..rows {
        let xr = &x[r * dim..(r + 1) * dim];
        let or = &mut out[r * dim..(r + 1) * dim];
        let mut sum_sq = 0.0f64;
        for &v in xr {
            let vf = f64::from(v);
            sum_sq += vf * vf;
        }
        let inv_rms = (1.0f64 / (sum_sq * inv_dim + eps64).sqrt()) as f32;
        for i in 0..dim {
            or[i] = xr[i] * inv_rms * weight[i];
        }
    }
}

/// In-place RMSNorm over `rows` rows of length `dim`.
pub fn rms_norm_inplace(x: &mut [f32], weight: &[f32], eps: f32, rows: usize, dim: usize) {
    assert!(x.len() >= rows * dim);
    assert!(weight.len() >= dim);
    if rows == 0 || dim == 0 {
        return;
    }
    let inv_dim = 1.0f64 / (dim as f64);
    let eps64 = f64::from(eps);
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        let xp = x.as_mut_ptr();
        let wp = weight.as_ptr();
        for r in 0..rows {
            let rp = unsafe { xp.add(r * dim) };
            unsafe { rms_norm_row_avx2(rp, wp, rp, inv_dim, eps64, dim) };
        }
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        let xp = x.as_mut_ptr();
        let wp = weight.as_ptr();
        for r in 0..rows {
            let rp = unsafe { xp.add(r * dim) };
            unsafe { crate::neon_ops::rms_norm_row_neon(rp, wp, rp, inv_dim, eps64, dim) };
        }
        return;
    }
    for r in 0..rows {
        let row = &mut x[r * dim..(r + 1) * dim];
        let mut sum_sq = 0.0f64;
        for &v in row.iter() {
            let vf = f64::from(v);
            sum_sq += vf * vf;
        }
        let inv_rms = (1.0f64 / (sum_sq * inv_dim + eps64).sqrt()) as f32;
        for i in 0..dim {
            row[i] *= inv_rms * weight[i];
        }
    }
}

/// In-place RMSNorm across `[n_tokens, n_heads, head_dim]` with shared `weight[head_dim]`.
pub fn rms_norm_heads_inplace(
    x: &mut [f32],
    weight: &[f32],
    eps: f32,
    n_tokens: usize,
    n_heads: usize,
    head_dim: usize,
) {
    rms_norm_inplace(x, weight, eps, n_tokens * n_heads, head_dim);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn silu_inplace_avx2(ptr: *mut f32, n: usize) {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    while i + 8 <= n {
        let v = unsafe { _mm256_loadu_ps(ptr.add(i)) };
        let r = unsafe { silu_ps_avx2(v) };
        unsafe { _mm256_storeu_ps(ptr.add(i), r) };
        i += 8;
    }
    while i < n {
        unsafe { *ptr.add(i) = silu(*ptr.add(i)) };
        i += 1;
    }
}

pub fn silu_inplace(x: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        unsafe { silu_inplace_avx2(x.as_mut_ptr(), x.len()) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        unsafe { crate::neon_ops::silu_inplace_neon(x.as_mut_ptr(), x.len()) };
        return;
    }
    for v in x.iter_mut() {
        *v = silu(*v);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn swiglu_split_avx2(gate: *const f32, up: *const f32, out: *mut f32, n: usize) {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    while i + 8 <= n {
        let g = unsafe { _mm256_loadu_ps(gate.add(i)) };
        let u = unsafe { _mm256_loadu_ps(up.add(i)) };
        let r = _mm256_mul_ps(unsafe { silu_ps_avx2(g) }, u);
        unsafe { _mm256_storeu_ps(out.add(i), r) };
        i += 8;
    }
    while i < n {
        unsafe { *out.add(i) = silu(*gate.add(i)) * *up.add(i) };
        i += 1;
    }
}

pub fn swiglu_split_into(gate: &[f32], up: &[f32], out: &mut [f32]) {
    let n = out.len();
    assert!(gate.len() >= n && up.len() >= n);
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        unsafe { swiglu_split_avx2(gate.as_ptr(), up.as_ptr(), out.as_mut_ptr(), n) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        unsafe { crate::neon_ops::swiglu_split_neon(gate.as_ptr(), up.as_ptr(), out.as_mut_ptr(), n) };
        return;
    }
    for i in 0..n {
        out[i] = silu(gate[i]) * up[i];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn glu_rows_avx2(x: *const f32, out: *mut f32, rows: usize, dim: usize) {
    use std::arch::x86_64::*;
    for r in 0..rows {
        let a = unsafe { x.add(r * 2 * dim) };
        let b = unsafe { a.add(dim) };
        let o = unsafe { out.add(r * dim) };
        let mut i = 0usize;
        while i + 8 <= dim {
            let va = unsafe { _mm256_loadu_ps(a.add(i)) };
            let vb = unsafe { _mm256_loadu_ps(b.add(i)) };
            let vo = _mm256_mul_ps(va, unsafe { sigmoid_ps_avx2(vb) });
            unsafe { _mm256_storeu_ps(o.add(i), vo) };
            i += 8;
        }
        while i < dim {
            unsafe { *o.add(i) = *a.add(i) * sigmoid(*b.add(i)) };
            i += 1;
        }
    }
}

/// GLU over `[rows, 2 * dim]`: `out[r, i] = x[r, i] * sigmoid(x[r, dim + i])`.
pub fn glu_rows(x: &[f32], rows: usize, dim: usize, out: &mut [f32]) {
    assert!(x.len() >= rows * 2 * dim);
    assert!(out.len() >= rows * dim);
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        unsafe { glu_rows_avx2(x.as_ptr(), out.as_mut_ptr(), rows, dim) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        unsafe { crate::neon_ops::glu_rows_neon(x.as_ptr(), out.as_mut_ptr(), rows, dim) };
        return;
    }
    for r in 0..rows {
        let row = &x[r * 2 * dim..(r + 1) * 2 * dim];
        let a = &row[..dim];
        let b = &row[dim..];
        let o = &mut out[r * dim..(r + 1) * dim];
        for i in 0..dim {
            o[i] = a[i] * sigmoid(b[i]);
        }
    }
}

pub fn add_scaled_inplace(dst: &mut [f32], src: &[f32], scale: f32) {
    let n = dst.len();
    assert!(src.len() >= n);
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        unsafe { axpy_f32_avx2(dst.as_mut_ptr(), src.as_ptr(), scale, n) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        unsafe {
            crate::neon_ops::add_scaled_inplace_neon(dst.as_mut_ptr(), src.as_ptr(), scale, n);
        }
        return;
    }
    for i in 0..n {
        dst[i] += src[i] * scale;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn softmax_inplace_avx2(ptr: *mut f32, n: usize) {
    use std::arch::x86_64::*;
    let mut vmax = _mm256_set1_ps(f32::NEG_INFINITY);
    let mut i = 0usize;
    while i + 8 <= n {
        let v = unsafe { _mm256_loadu_ps(ptr.add(i)) };
        vmax = _mm256_max_ps(vmax, v);
        i += 8;
    }
    let hi128 = _mm256_extractf128_ps(vmax, 1);
    let mut m128 = _mm_max_ps(_mm256_castps256_ps128(vmax), hi128);
    m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
    m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
    let mut max_v = _mm_cvtss_f32(m128);
    while i < n {
        let v = unsafe { *ptr.add(i) };
        if v > max_v {
            max_v = v;
        }
        i += 1;
    }

    let vm = _mm256_set1_ps(max_v);
    let mut vsum = _mm256_setzero_ps();
    let mut j = 0usize;
    while j + 8 <= n {
        let v = unsafe { _mm256_loadu_ps(ptr.add(j)) };
        let e = unsafe { exp_ps_avx2(_mm256_sub_ps(v, vm)) };
        unsafe { _mm256_storeu_ps(ptr.add(j), e) };
        vsum = _mm256_add_ps(vsum, e);
        j += 8;
    }
    let mut sum = unsafe { hsum256_ps(vsum) };
    while j < n {
        let e = (unsafe { *ptr.add(j) } - max_v).exp();
        unsafe { *ptr.add(j) = e };
        sum += e;
        j += 1;
    }

    let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
    let vinv = _mm256_set1_ps(inv);
    let mut k = 0usize;
    while k + 8 <= n {
        let v = unsafe { _mm256_loadu_ps(ptr.add(k)) };
        unsafe { _mm256_storeu_ps(ptr.add(k), _mm256_mul_ps(v, vinv)) };
        k += 8;
    }
    while k < n {
        unsafe { *ptr.add(k) *= inv };
        k += 1;
    }
}

pub fn softmax_inplace(x: &mut [f32]) {
    if x.is_empty() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if x.len() >= 16 && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        unsafe { softmax_inplace_avx2(x.as_mut_ptr(), x.len()) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        unsafe { crate::neon_ops::softmax_inplace_neon(x.as_mut_ptr(), x.len()) };
        return;
    }
    let mut max_v = f32::NEG_INFINITY;
    for &v in x.iter() {
        if v > max_v {
            max_v = v;
        }
    }
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        let e = (*v - max_v).exp();
        *v = e;
        sum += e;
    }
    let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
    for v in x.iter_mut() {
        *v *= inv;
    }
}

/// Fill NEOX RoPE cosine and sine tables matching `encoder.cpp`:
/// `inv_freq[i] = 1.0 / (theta as f64).powf(2*i / head_dim) as f32`,
/// `c[i] = c[i + half] = cos(pos * inv_freq[i])`, `s[i] = s[i + half] = sin(pos * inv_freq[i])`.
pub fn fill_rope_tables(
    theta: f32,
    head_dim: usize,
    pos0: usize,
    n_pos: usize,
    cos_out: &mut Vec<f32>,
    sin_out: &mut Vec<f32>,
) {
    assert_eq!(head_dim % 2, 0, "head_dim must be even");
    let half = head_dim / 2;
    let mut inv_freq = vec![0.0f32; half];
    for i in 0..half {
        let e = (2 * i) as f32 / (head_dim as f32);
        let p = f64::from(theta).powf(f64::from(e)) as f32;
        inv_freq[i] = 1.0 / p;
    }
    cos_out.resize(n_pos * head_dim, 0.0);
    sin_out.resize(n_pos * head_dim, 0.0);
    for t in 0..n_pos {
        let pos = (pos0 + t) as f32;
        let c = &mut cos_out[t * head_dim..(t + 1) * head_dim];
        let s = &mut sin_out[t * head_dim..(t + 1) * head_dim];
        for i in 0..half {
            let f = f64::from(pos * inv_freq[i]);
            let cv = f.cos() as f32;
            let sv = f.sin() as f32;
            c[i] = cv;
            c[i + half] = cv;
            s[i] = sv;
            s[i + half] = sv;
        }
    }
}

/// Apply NEOX rotate-half RoPE in place to `x[n_tokens, n_heads, head_dim]`
/// using `cos`/`sin` tables of shape `[n_tokens, head_dim]`.
pub fn apply_rope_neox_inplace(
    x: &mut [f32],
    cos: &[f32],
    sin: &[f32],
    n_tokens: usize,
    n_heads: usize,
    head_dim: usize,
) {
    assert_eq!(head_dim % 2, 0, "head_dim must be even");
    assert!(x.len() >= n_tokens * n_heads * head_dim);
    assert!(cos.len() >= n_tokens * head_dim);
    assert!(sin.len() >= n_tokens * head_dim);
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        unsafe {
            crate::neon_ops::apply_rope_neox_inplace_neon(
                x.as_mut_ptr(),
                cos.as_ptr(),
                sin.as_ptr(),
                n_tokens,
                n_heads,
                head_dim,
            );
        }
        return;
    }
    let half = head_dim / 2;
    for t in 0..n_tokens {
        let ct = &cos[t * head_dim..(t + 1) * head_dim];
        let st = &sin[t * head_dim..(t + 1) * head_dim];
        for h in 0..n_heads {
            let base = (t * n_heads + h) * head_dim;
            let row = &mut x[base..base + head_dim];
            for i in 0..half {
                let x1 = row[i];
                let x2 = row[i + half];
                let c = ct[i];
                let s = st[i];
                row[i] = x1 * c - x2 * s;
                row[i + half] = x2 * c + x1 * s;
            }
        }
    }
}

// ============================================================================
// Shared Parallel LayerNorm, Activations, Elementwise & F16 Conversion
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn ln_finish_from_mean_avx2(
    src: *const f32,
    weight: *const f32,
    bias: *const f32,
    dst: *mut f32,
    mean: f64,
    inv_dim: f64,
    eps64: f64,
    dim: usize,
) {
    use std::arch::x86_64::*;
    let vmean_d = _mm256_set1_pd(mean);
    let mut var0 = _mm256_setzero_pd();
    let mut var1 = _mm256_setzero_pd();
    let mut k = 0usize;
    while k + 8 <= dim {
        let d0 = _mm256_sub_pd(unsafe { _mm256_cvtps_pd(_mm_loadu_ps(src.add(k))) }, vmean_d);
        let d1 = _mm256_sub_pd(
            unsafe { _mm256_cvtps_pd(_mm_loadu_ps(src.add(k + 4))) },
            vmean_d,
        );
        var0 = _mm256_fmadd_pd(d0, d0, var0);
        var1 = _mm256_fmadd_pd(d1, d1, var1);
        k += 8;
    }
    if k + 4 <= dim {
        let d0 = _mm256_sub_pd(unsafe { _mm256_cvtps_pd(_mm_loadu_ps(src.add(k))) }, vmean_d);
        var0 = _mm256_fmadd_pd(d0, d0, var0);
        k += 4;
    }
    let s = _mm256_add_pd(var0, var1);
    let s2 = _mm_add_pd(_mm256_castpd256_pd128(s), _mm256_extractf128_pd(s, 1));
    let mut var_sum = _mm_cvtsd_f64(_mm_add_sd(s2, _mm_unpackhi_pd(s2, s2)));
    while k < dim {
        let d = f64::from(unsafe { *src.add(k) }) - mean;
        var_sum += d * d;
        k += 1;
    }

    let inv_std = (1.0f64 / (var_sum * inv_dim + eps64).sqrt()) as f32;
    let mean_f = mean as f32;
    let vmean = _mm256_set1_ps(mean_f);
    let vinv = _mm256_set1_ps(inv_std);
    let mut j = 0usize;
    while j + 8 <= dim {
        let x0 = unsafe { _mm256_loadu_ps(src.add(j)) };
        let w0 = unsafe { _mm256_loadu_ps(weight.add(j)) };
        let b0 = unsafe { _mm256_loadu_ps(bias.add(j)) };
        let n0 = _mm256_mul_ps(_mm256_sub_ps(x0, vmean), vinv);
        unsafe { _mm256_storeu_ps(dst.add(j), _mm256_fmadd_ps(n0, w0, b0)) };
        j += 8;
    }
    while j < dim {
        unsafe {
            let n = (*src.add(j) - mean_f) * inv_std;
            *dst.add(j) = n * *weight.add(j) + *bias.add(j);
        }
        j += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn layer_norm_row_avx2(
    src: *const f32,
    weight: *const f32,
    bias: *const f32,
    dst: *mut f32,
    inv_dim: f64,
    eps64: f64,
    dim: usize,
) {
    use std::arch::x86_64::*;
    let mut sum0 = _mm256_setzero_pd();
    let mut sum1 = _mm256_setzero_pd();
    let mut i = 0usize;
    while i + 8 <= dim {
        sum0 = _mm256_add_pd(sum0, unsafe { _mm256_cvtps_pd(_mm_loadu_ps(src.add(i))) });
        sum1 = _mm256_add_pd(
            sum1,
            unsafe { _mm256_cvtps_pd(_mm_loadu_ps(src.add(i + 4))) },
        );
        i += 8;
    }
    if i + 4 <= dim {
        sum0 = _mm256_add_pd(sum0, unsafe { _mm256_cvtps_pd(_mm_loadu_ps(src.add(i))) });
        i += 4;
    }
    let s = _mm256_add_pd(sum0, sum1);
    let s2 = _mm_add_pd(_mm256_castpd256_pd128(s), _mm256_extractf128_pd(s, 1));
    let mut sum = _mm_cvtsd_f64(_mm_add_sd(s2, _mm_unpackhi_pd(s2, s2)));
    while i < dim {
        sum += f64::from(unsafe { *src.add(i) });
        i += 1;
    }
    let mean = sum * inv_dim;
    unsafe { ln_finish_from_mean_avx2(src, weight, bias, dst, mean, inv_dim, eps64, dim) };
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn add_scaled_layer_norm_row_avx2(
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
    use std::arch::x86_64::*;
    let mut sum0 = _mm256_setzero_pd();
    let mut sum1 = _mm256_setzero_pd();
    let mut i = 0usize;
    if scale == 1.0 {
        while i + 8 <= dim {
            let v = _mm256_add_ps(unsafe { _mm256_loadu_ps(x.add(i)) }, unsafe {
                _mm256_loadu_ps(residual.add(i))
            });
            unsafe { _mm256_storeu_ps(x.add(i), v) };
            sum0 = _mm256_add_pd(sum0, _mm256_cvtps_pd(_mm256_castps256_ps128(v)));
            sum1 = _mm256_add_pd(sum1, _mm256_cvtps_pd(_mm256_extractf128_ps(v, 1)));
            i += 8;
        }
        let s = _mm256_add_pd(sum0, sum1);
        let s2 = _mm_add_pd(_mm256_castpd256_pd128(s), _mm256_extractf128_pd(s, 1));
        let mut sum = _mm_cvtsd_f64(_mm_add_sd(s2, _mm_unpackhi_pd(s2, s2)));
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
        unsafe { ln_finish_from_mean_avx2(x, weight, bias, dst, mean, inv_dim, eps64, dim) };
    } else {
        let vscale = _mm256_set1_ps(scale);
        while i + 8 <= dim {
            let v = _mm256_fmadd_ps(
                unsafe { _mm256_loadu_ps(residual.add(i)) },
                vscale,
                unsafe { _mm256_loadu_ps(x.add(i)) },
            );
            unsafe { _mm256_storeu_ps(x.add(i), v) };
            sum0 = _mm256_add_pd(sum0, _mm256_cvtps_pd(_mm256_castps256_ps128(v)));
            sum1 = _mm256_add_pd(sum1, _mm256_cvtps_pd(_mm256_extractf128_ps(v, 1)));
            i += 8;
        }
        let s = _mm256_add_pd(sum0, sum1);
        let s2 = _mm_add_pd(_mm256_castpd256_pd128(s), _mm256_extractf128_pd(s, 1));
        let mut sum = _mm_cvtsd_f64(_mm_add_sd(s2, _mm_unpackhi_pd(s2, s2)));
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
        unsafe { ln_finish_from_mean_avx2(x, weight, bias, dst, mean, inv_dim, eps64, dim) };
    }
}

#[inline]
unsafe fn layer_norm_row_scalar(
    src: *const f32,
    weight: *const f32,
    bias: *const f32,
    dst: *mut f32,
    inv_dim: f64,
    eps64: f64,
    dim: usize,
) {
    let mut sum = 0.0f64;
    for i in 0..dim {
        sum += f64::from(unsafe { *src.add(i) });
    }
    let mean = sum * inv_dim;
    let mut var_sum = 0.0f64;
    for i in 0..dim {
        let d = f64::from(unsafe { *src.add(i) }) - mean;
        var_sum += d * d;
    }
    let inv_std = (1.0f64 / (var_sum * inv_dim + eps64).sqrt()) as f32;
    let mean_f = mean as f32;
    for i in 0..dim {
        unsafe {
            let n = (*src.add(i) - mean_f) * inv_std;
            *dst.add(i) = n * *weight.add(i) + *bias.add(i);
        }
    }
}

/// Parallel row-wise LayerNorm with affine weight & bias using `f64` accumulation.
#[allow(clippy::too_many_arguments)]
pub fn layer_norm_rows_par(
    pool: &CpuPool,
    x: &[f32],
    weight: &[f32],
    bias: &[f32],
    eps: f32,
    rows: usize,
    dim: usize,
    out: &mut [f32],
) {
    assert!(x.len() >= rows * dim && out.len() >= rows * dim);
    assert!(weight.len() >= dim && bias.len() >= dim);
    if rows == 0 || dim == 0 {
        return;
    }

    #[cfg(target_arch = "x86_64")]
    let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    #[cfg(target_arch = "aarch64")]
    let use_neon = std::arch::is_aarch64_feature_detected!("neon");

    let xp = SendConstPtr(x.as_ptr());
    let wp = SendConstPtr(weight.as_ptr());
    let bp = SendConstPtr(bias.as_ptr());
    let op = SendMutPtr(out.as_mut_ptr());
    let inv_dim = 1.0f64 / (dim as f64);
    let eps64 = f64::from(eps);
    let min_chunk = if rows * dim < 32 * 1024 {
        rows.max(1)
    } else {
        16
    };

    pool.parallel_for(rows, min_chunk, |r0, r1| {
        for r in r0..r1 {
            let off = r * dim;
            let src = unsafe { xp.as_ptr().add(off) };
            let dst = unsafe { op.as_ptr().add(off) };
            #[cfg(target_arch = "aarch64")]
            if use_neon {
                unsafe {
                    crate::neon_ops::layer_norm_row_neon(
                        src,
                        wp.as_ptr(),
                        bp.as_ptr(),
                        dst,
                        inv_dim,
                        eps64,
                        dim,
                    );
                }
                continue;
            }
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                unsafe {
                    layer_norm_row_avx2(src, wp.as_ptr(), bp.as_ptr(), dst, inv_dim, eps64, dim);
                }
                continue;
            }
            unsafe {
                layer_norm_row_scalar(src, wp.as_ptr(), bp.as_ptr(), dst, inv_dim, eps64, dim);
            }
        }
    });
}

/// Parallel in-place row-wise LayerNorm with affine weight & bias using `f64` accumulation.
pub fn layer_norm_inplace_par(
    pool: &CpuPool,
    x: &mut [f32],
    weight: &[f32],
    bias: &[f32],
    eps: f32,
    rows: usize,
    dim: usize,
) {
    assert!(x.len() >= rows * dim);
    assert!(weight.len() >= dim && bias.len() >= dim);
    if rows == 0 || dim == 0 {
        return;
    }

    #[cfg(target_arch = "x86_64")]
    let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    #[cfg(target_arch = "aarch64")]
    let use_neon = std::arch::is_aarch64_feature_detected!("neon");

    let xp = SendMutPtr(x.as_mut_ptr());
    let wp = SendConstPtr(weight.as_ptr());
    let bp = SendConstPtr(bias.as_ptr());
    let inv_dim = 1.0f64 / (dim as f64);
    let eps64 = f64::from(eps);
    let min_chunk = if rows * dim < 32 * 1024 {
        rows.max(1)
    } else {
        16
    };

    pool.parallel_for(rows, min_chunk, |r0, r1| {
        for r in r0..r1 {
            let rp = unsafe { xp.as_ptr().add(r * dim) };
            #[cfg(target_arch = "aarch64")]
            if use_neon {
                unsafe {
                    crate::neon_ops::layer_norm_row_neon(
                        rp,
                        wp.as_ptr(),
                        bp.as_ptr(),
                        rp,
                        inv_dim,
                        eps64,
                        dim,
                    );
                }
                continue;
            }
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                unsafe {
                    layer_norm_row_avx2(rp, wp.as_ptr(), bp.as_ptr(), rp, inv_dim, eps64, dim);
                }
                continue;
            }
            unsafe {
                layer_norm_row_scalar(rp, wp.as_ptr(), bp.as_ptr(), rp, inv_dim, eps64, dim);
            }
        }
    });
}

/// Fused parallel residual add + LayerNorm: updates `x[i] += residual[i] * scale`
/// and writes `out = LN(x) * weight + bias`.
#[allow(clippy::too_many_arguments)]
pub fn add_scaled_layer_norm_rows_par(
    pool: &CpuPool,
    x: &mut [f32],
    residual: &[f32],
    scale: f32,
    weight: &[f32],
    bias: &[f32],
    eps: f32,
    rows: usize,
    dim: usize,
    out: &mut [f32],
) {
    assert!(x.len() >= rows * dim && residual.len() >= rows * dim && out.len() >= rows * dim);
    assert!(weight.len() >= dim && bias.len() >= dim);
    if rows == 0 || dim == 0 {
        return;
    }

    #[cfg(target_arch = "x86_64")]
    let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    #[cfg(target_arch = "aarch64")]
    let use_neon = std::arch::is_aarch64_feature_detected!("neon");

    let xp = SendMutPtr(x.as_mut_ptr());
    let rp = SendConstPtr(residual.as_ptr());
    let wp = SendConstPtr(weight.as_ptr());
    let bp = SendConstPtr(bias.as_ptr());
    let op = SendMutPtr(out.as_mut_ptr());
    let inv_dim = 1.0f64 / (dim as f64);
    let eps64 = f64::from(eps);
    let min_chunk = if rows * dim < 32 * 1024 {
        rows.max(1)
    } else {
        16
    };

    pool.parallel_for(rows, min_chunk, |r0, r1| {
        for r in r0..r1 {
            let off = r * dim;
            let xrow = unsafe { xp.as_ptr().add(off) };
            let rrow = unsafe { rp.as_ptr().add(off) };
            let orow = unsafe { op.as_ptr().add(off) };
            #[cfg(target_arch = "aarch64")]
            if use_neon {
                unsafe {
                    crate::neon_ops::add_scaled_layer_norm_row_neon(
                        xrow,
                        rrow,
                        scale,
                        wp.as_ptr(),
                        bp.as_ptr(),
                        orow,
                        inv_dim,
                        eps64,
                        dim,
                    );
                }
                continue;
            }
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                unsafe {
                    add_scaled_layer_norm_row_avx2(
                        xrow,
                        rrow,
                        scale,
                        wp.as_ptr(),
                        bp.as_ptr(),
                        orow,
                        inv_dim,
                        eps64,
                        dim,
                    );
                }
                continue;
            }
            for i in 0..dim {
                unsafe { *xrow.add(i) += *rrow.add(i) * scale };
            }
            unsafe {
                layer_norm_row_scalar(xrow, wp.as_ptr(), bp.as_ptr(), orow, inv_dim, eps64, dim);
            }
        }
    });
}

/// Fused parallel in-place residual add + LayerNorm: updates `x[i] += residual[i] * scale`
/// and replaces `x` with `LN(x) * weight + bias`.
#[allow(clippy::too_many_arguments)]
pub fn add_scaled_layer_norm_inplace_par(
    pool: &CpuPool,
    x: &mut [f32],
    residual: &[f32],
    scale: f32,
    weight: &[f32],
    bias: &[f32],
    eps: f32,
    rows: usize,
    dim: usize,
) {
    assert!(x.len() >= rows * dim && residual.len() >= rows * dim);
    assert!(weight.len() >= dim && bias.len() >= dim);
    if rows == 0 || dim == 0 {
        return;
    }

    #[cfg(target_arch = "x86_64")]
    let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    #[cfg(target_arch = "aarch64")]
    let use_neon = std::arch::is_aarch64_feature_detected!("neon");

    let xp = SendMutPtr(x.as_mut_ptr());
    let rp = SendConstPtr(residual.as_ptr());
    let wp = SendConstPtr(weight.as_ptr());
    let bp = SendConstPtr(bias.as_ptr());
    let inv_dim = 1.0f64 / (dim as f64);
    let eps64 = f64::from(eps);
    let min_chunk = if rows * dim < 32 * 1024 {
        rows.max(1)
    } else {
        16
    };

    pool.parallel_for(rows, min_chunk, |r0, r1| {
        for r in r0..r1 {
            let off = r * dim;
            let xrow = unsafe { xp.as_ptr().add(off) };
            let rrow = unsafe { rp.as_ptr().add(off) };
            #[cfg(target_arch = "aarch64")]
            if use_neon {
                unsafe {
                    crate::neon_ops::add_scaled_layer_norm_row_neon(
                        xrow,
                        rrow,
                        scale,
                        wp.as_ptr(),
                        bp.as_ptr(),
                        xrow,
                        inv_dim,
                        eps64,
                        dim,
                    );
                }
                continue;
            }
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                unsafe {
                    add_scaled_layer_norm_row_avx2(
                        xrow,
                        rrow,
                        scale,
                        wp.as_ptr(),
                        bp.as_ptr(),
                        xrow,
                        inv_dim,
                        eps64,
                        dim,
                    );
                }
                continue;
            }
            for i in 0..dim {
                unsafe { *xrow.add(i) += *rrow.add(i) * scale };
            }
            unsafe {
                layer_norm_row_scalar(xrow, wp.as_ptr(), bp.as_ptr(), xrow, inv_dim, eps64, dim);
            }
        }
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gelu_erf_inplace_avx2(ptr: *mut f32, n: usize) {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    while i + 8 <= n {
        let v = unsafe { _mm256_loadu_ps(ptr.add(i)) };
        let r = unsafe { gelu_erf_ps_avx2(v) };
        unsafe { _mm256_storeu_ps(ptr.add(i), r) };
        i += 8;
    }
    while i < n {
        unsafe { *ptr.add(i) = gelu_erf_scalar(*ptr.add(i)) };
        i += 1;
    }
}

/// Parallel exact-erf GELU in place using FP32 A&S 7.1.26 SIMD kernels.
pub fn gelu_erf_inplace_par(pool: &CpuPool, x: &mut [f32]) {
    let len = x.len();
    if len == 0 {
        return;
    }

    #[cfg(target_arch = "x86_64")]
    let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    #[cfg(target_arch = "aarch64")]
    let use_neon = std::arch::is_aarch64_feature_detected!("neon");

    let ptr = SendMutPtr(x.as_mut_ptr());
    pool.parallel_for(len, 16 * 1024, |s, e| {
        let p = unsafe { ptr.as_ptr().add(s) };
        let n = e - s;
        #[cfg(target_arch = "aarch64")]
        if use_neon {
            unsafe { crate::neon_ops::gelu_erf_inplace_neon(p, n) };
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            unsafe { gelu_erf_inplace_avx2(p, n) };
            return;
        }
        let slice = unsafe { std::slice::from_raw_parts_mut(p, n) };
        for v in slice.iter_mut() {
            *v = gelu_erf_scalar(*v);
        }
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_inplace_avx2(dst: *mut f32, src: *const f32, n: usize) {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    while i + 16 <= n {
        let d0 = unsafe { _mm256_loadu_ps(dst.add(i)) };
        let s0 = unsafe { _mm256_loadu_ps(src.add(i)) };
        let d1 = unsafe { _mm256_loadu_ps(dst.add(i + 8)) };
        let s1 = unsafe { _mm256_loadu_ps(src.add(i + 8)) };
        unsafe {
            _mm256_storeu_ps(dst.add(i), _mm256_add_ps(d0, s0));
            _mm256_storeu_ps(dst.add(i + 8), _mm256_add_ps(d1, s1));
        }
        i += 16;
    }
    while i + 8 <= n {
        let d0 = unsafe { _mm256_loadu_ps(dst.add(i)) };
        let s0 = unsafe { _mm256_loadu_ps(src.add(i)) };
        unsafe { _mm256_storeu_ps(dst.add(i), _mm256_add_ps(d0, s0)) };
        i += 8;
    }
    while i < n {
        unsafe { *dst.add(i) += *src.add(i) };
        i += 1;
    }
}

/// Elementwise `dst[i] += src[i]`, parallelized when `dst.len() >= 65536`.
pub fn add_inplace_par(pool: &CpuPool, dst: &mut [f32], src: &[f32]) {
    let len = dst.len();
    assert!(src.len() >= len);
    if len == 0 {
        return;
    }

    #[cfg(target_arch = "x86_64")]
    let use_avx2 = is_x86_feature_detected!("avx2");
    #[cfg(target_arch = "aarch64")]
    let use_neon = std::arch::is_aarch64_feature_detected!("neon");

    if len < 65_536 {
        #[cfg(target_arch = "aarch64")]
        if use_neon {
            unsafe { crate::neon_ops::add_inplace_neon(dst.as_mut_ptr(), src.as_ptr(), len) };
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            unsafe { add_inplace_avx2(dst.as_mut_ptr(), src.as_ptr(), len) };
            return;
        }
        for i in 0..len {
            dst[i] += src[i];
        }
        return;
    }

    let dp = SendMutPtr(dst.as_mut_ptr());
    let sp = SendConstPtr(src.as_ptr());
    pool.parallel_for(len, 16 * 1024, |s, e| {
        let d = unsafe { dp.as_ptr().add(s) };
        let r = unsafe { sp.as_ptr().add(s) };
        let n = e - s;
        #[cfg(target_arch = "aarch64")]
        if use_neon {
            unsafe { crate::neon_ops::add_inplace_neon(d, r, n) };
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            unsafe { add_inplace_avx2(d, r, n) };
            return;
        }
        for i in 0..n {
            unsafe { *d.add(i) += *r.add(i) };
        }
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn relu_inplace_avx2(ptr: *mut f32, n: usize) {
    use std::arch::x86_64::*;
    let zero = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        let v0 = unsafe { _mm256_loadu_ps(ptr.add(i)) };
        let v1 = unsafe { _mm256_loadu_ps(ptr.add(i + 8)) };
        let m0 = _mm256_cmp_ps::<_CMP_LT_OQ>(v0, zero);
        let m1 = _mm256_cmp_ps::<_CMP_LT_OQ>(v1, zero);
        unsafe {
            _mm256_storeu_ps(ptr.add(i), _mm256_blendv_ps(v0, zero, m0));
            _mm256_storeu_ps(ptr.add(i + 8), _mm256_blendv_ps(v1, zero, m1));
        }
        i += 16;
    }
    while i + 8 <= n {
        let v0 = unsafe { _mm256_loadu_ps(ptr.add(i)) };
        let m0 = _mm256_cmp_ps::<_CMP_LT_OQ>(v0, zero);
        unsafe { _mm256_storeu_ps(ptr.add(i), _mm256_blendv_ps(v0, zero, m0)) };
        i += 8;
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

/// In-place ReLU preserving NaN and `-0.0` semantics, parallelized when `x.len() >= 65536`.
pub fn relu_inplace_par(pool: &CpuPool, x: &mut [f32]) {
    let len = x.len();
    if len == 0 {
        return;
    }

    #[cfg(target_arch = "x86_64")]
    let use_avx2 = is_x86_feature_detected!("avx2");
    #[cfg(target_arch = "aarch64")]
    let use_neon = std::arch::is_aarch64_feature_detected!("neon");

    if len < 65_536 {
        #[cfg(target_arch = "aarch64")]
        if use_neon {
            unsafe { crate::neon_ops::relu_inplace_neon(x.as_mut_ptr(), len) };
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            unsafe { relu_inplace_avx2(x.as_mut_ptr(), len) };
            return;
        }
        for v in x.iter_mut() {
            if *v < 0.0 {
                *v = 0.0;
            }
        }
        return;
    }

    let ptr = SendMutPtr(x.as_mut_ptr());
    pool.parallel_for(len, 16 * 1024, |s, e| {
        let p = unsafe { ptr.as_ptr().add(s) };
        let n = e - s;
        #[cfg(target_arch = "aarch64")]
        if use_neon {
            unsafe { crate::neon_ops::relu_inplace_neon(p, n) };
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            unsafe { relu_inplace_avx2(p, n) };
            return;
        }
        for i in 0..n {
            unsafe {
                if *p.add(i) < 0.0 {
                    *p.add(i) = 0.0;
                }
            }
        }
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn f32_to_f16_slice_avx2(src: *const f32, dst: *mut u16, n: usize) {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    while i + 8 <= n {
        let v = unsafe { _mm256_loadu_ps(src.add(i)) };
        let h = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(v);
        unsafe { _mm_storeu_si128(dst.add(i).cast::<__m128i>(), h) };
        i += 8;
    }
    while i < n {
        unsafe { *dst.add(i) = f32_to_f16(*src.add(i)) };
        i += 1;
    }
}

/// Convert `src` `f32` values into IEEE-754 binary16 bits in `dst[..src.len()]`.
pub fn f32_to_f16_slice(src: &[f32], dst: &mut [u16]) {
    let n = src.len();
    assert!(dst.len() >= n);
    if n == 0 {
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        unsafe { crate::neon_ops::f32_to_f16_slice_neon(src.as_ptr(), dst.as_mut_ptr(), n) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("f16c") {
        unsafe { f32_to_f16_slice_avx2(src.as_ptr(), dst.as_mut_ptr(), n) };
        return;
    }
    for i in 0..n {
        dst[i] = f32_to_f16(src[i]);
    }
}

// ============================================================================
// Convolutions
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn conv2d_3x3s2p1_avx2(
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
    use std::arch::x86_64::*;
    let hw_in = h_in * w_in;
    let hw_out = h_out * w_out;

    // Fast 4-output-channel path for c_in == 1 (Cohere stem conv.0).
    let mut oc = oc0;
    if c_in == 1 {
        while oc + 4 <= oc1 {
            let bv0 = b_ptr.map_or(0.0, |p| unsafe { *p.add(oc) });
            let bv1 = b_ptr.map_or(0.0, |p| unsafe { *p.add(oc + 1) });
            let bv2 = b_ptr.map_or(0.0, |p| unsafe { *p.add(oc + 2) });
            let bv3 = b_ptr.map_or(0.0, |p| unsafe { *p.add(oc + 3) });
            let vb0 = _mm256_set1_ps(bv0);
            let vb1 = _mm256_set1_ps(bv1);
            let vb2 = _mm256_set1_ps(bv2);
            let vb3 = _mm256_set1_ps(bv3);

            let wp = [
                unsafe { w_ptr.add(oc * 9) },
                unsafe { w_ptr.add((oc + 1) * 9) },
                unsafe { w_ptr.add((oc + 2) * 9) },
                unsafe { w_ptr.add((oc + 3) * 9) },
            ];
            let mut vw = [[_mm256_setzero_ps(); 9]; 4];
            for c in 0..4 {
                for t in 0..9 {
                    vw[c][t] = _mm256_set1_ps(unsafe { *wp[c].add(t) });
                }
            }

            let op0 = unsafe { out_ptr.add(oc * hw_out) };
            let op1 = unsafe { out_ptr.add((oc + 1) * hw_out) };
            let op2 = unsafe { out_ptr.add((oc + 2) * hw_out) };
            let op3 = unsafe { out_ptr.add((oc + 3) * hw_out) };

            for oh in 0..h_out {
                let ih0 = (oh * 2) as isize - 1;
                let interior_h = ih0 >= 0 && ih0 + 2 < h_in as isize;
                if interior_h {
                    let r0 = unsafe { in_ptr.add((ih0 as usize) * w_in) };
                    let r1 = unsafe { r0.add(w_in) };
                    let r2 = unsafe { r1.add(w_in) };
                    let row_off = oh * w_out;

                    // ow == 0 boundary
                    for (c, op) in [op0, op1, op2, op3].iter().enumerate() {
                        let mut acc = b_ptr.map_or(0.0, |p| unsafe { *p.add(oc + c) });
                        let wc = wp[c];
                        unsafe {
                            acc += *r0 * *wc.add(1) + *r0.add(1) * *wc.add(2);
                            acc += *r1 * *wc.add(4) + *r1.add(1) * *wc.add(5);
                            acc += *r2 * *wc.add(7) + *r2.add(1) * *wc.add(8);
                            *op.add(row_off) = acc;
                        }
                    }

                    // Interior ow in 8-wide chunks
                    let mut ow = 1usize;
                    while ow + 8 < w_out && (ow * 2 - 1) + 18 <= w_in {
                        let iw0 = ow * 2 - 1;
                        let (x00, x01) = unsafe {
                            deinterleave_8x2_ps(
                                _mm256_loadu_ps(r0.add(iw0)),
                                _mm256_loadu_ps(r0.add(iw0 + 8)),
                            )
                        };
                        let (x02, _) = unsafe {
                            deinterleave_8x2_ps(
                                _mm256_loadu_ps(r0.add(iw0 + 2)),
                                _mm256_loadu_ps(r0.add(iw0 + 10)),
                            )
                        };
                        let (x10, x11) = unsafe {
                            deinterleave_8x2_ps(
                                _mm256_loadu_ps(r1.add(iw0)),
                                _mm256_loadu_ps(r1.add(iw0 + 8)),
                            )
                        };
                        let (x12, _) = unsafe {
                            deinterleave_8x2_ps(
                                _mm256_loadu_ps(r1.add(iw0 + 2)),
                                _mm256_loadu_ps(r1.add(iw0 + 10)),
                            )
                        };
                        let (x20, x21) = unsafe {
                            deinterleave_8x2_ps(
                                _mm256_loadu_ps(r2.add(iw0)),
                                _mm256_loadu_ps(r2.add(iw0 + 8)),
                            )
                        };
                        let (x22, _) = unsafe {
                            deinterleave_8x2_ps(
                                _mm256_loadu_ps(r2.add(iw0 + 2)),
                                _mm256_loadu_ps(r2.add(iw0 + 10)),
                            )
                        };

                        macro_rules! eval_ch {
                            ($c:expr, $vb:ident, $op:ident) => {{
                                let mut a = $vb;
                                a = _mm256_fmadd_ps(x00, vw[$c][0], a);
                                a = _mm256_fmadd_ps(x01, vw[$c][1], a);
                                a = _mm256_fmadd_ps(x02, vw[$c][2], a);
                                a = _mm256_fmadd_ps(x10, vw[$c][3], a);
                                a = _mm256_fmadd_ps(x11, vw[$c][4], a);
                                a = _mm256_fmadd_ps(x12, vw[$c][5], a);
                                a = _mm256_fmadd_ps(x20, vw[$c][6], a);
                                a = _mm256_fmadd_ps(x21, vw[$c][7], a);
                                a = _mm256_fmadd_ps(x22, vw[$c][8], a);
                                unsafe { _mm256_storeu_ps($op.add(row_off + ow), a) };
                            }};
                        }
                        eval_ch!(0, vb0, op0);
                        eval_ch!(1, vb1, op1);
                        eval_ch!(2, vb2, op2);
                        eval_ch!(3, vb3, op3);
                        ow += 8;
                    }

                    // Tail ow
                    while ow < w_out {
                        let iw0 = (ow * 2) as isize - 1;
                        for (c, op) in [op0, op1, op2, op3].iter().enumerate() {
                            let mut acc = b_ptr.map_or(0.0, |p| unsafe { *p.add(oc + c) });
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
                            unsafe { *op.add(row_off + ow) = acc };
                        }
                        ow += 1;
                    }
                } else {
                    let row_off = oh * w_out;
                    for ow in 0..w_out {
                        let iw0 = (ow * 2) as isize - 1;
                        for (c, op) in [op0, op1, op2, op3].iter().enumerate() {
                            let mut acc = b_ptr.map_or(0.0, |p| unsafe { *p.add(oc + c) });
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
                            unsafe { *op.add(row_off + ow) = acc };
                        }
                    }
                }
            }
            oc += 4;
        }
    }

    // Remainder channels or c_in > 1
    while oc < oc1 {
        let bv = b_ptr.map_or(0.0, |p| unsafe { *p.add(oc) });
        let o_base = oc * hw_out;
        let w_oc = oc * c_in * 9;
        for oh in 0..h_out {
            let ih0 = (oh * 2) as isize - 1;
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
                                    acc += *in_ptr.add(i_row + iw as usize) * *w_ptr.add(w_row + kx);
                                }
                            }
                        }
                    }
                }
                unsafe { *out_ptr.add(o_base + oh * w_out + ow) = acc };
            }
        }
        oc += 1;
    }
}

/// Standard NCHW 2D convolution.
/// `input`: `[c_in, h_in, w_in]`, `weight`: `[c_out, c_in, kh, kw]`,
/// `out`: `[c_out, h_out, w_out]`.
pub fn conv2d_f32_nchw(
    pool: &CpuPool,
    input: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    c_in: usize,
    h_in: usize,
    w_in: usize,
    c_out: usize,
    kh: usize,
    kw: usize,
    stride: usize,
    pad: usize,
    out: &mut [f32],
) {
    assert!(stride > 0);
    let h_out = (h_in + 2 * pad - kh) / stride + 1;
    let w_out = (w_in + 2 * pad - kw) / stride + 1;
    assert!(input.len() >= c_in * h_in * w_in);
    assert!(weight.len() >= c_out * c_in * kh * kw);
    assert!(out.len() >= c_out * h_out * w_out);
    if let Some(b) = bias {
        assert!(b.len() >= c_out);
    }

    let in_ptr = SendConstPtr(input.as_ptr());
    let w_ptr = SendConstPtr(weight.as_ptr());
    let b_ptr = bias.map(|b| SendConstPtr(b.as_ptr()));
    let out_ptr = SendMutPtr(out.as_mut_ptr());
    let hw_in = h_in * w_in;
    let hw_out = h_out * w_out;
    let k_hw = kh * kw;

    #[cfg(target_arch = "x86_64")]
    let use_fast_3x3s2p1 = kh == 3
        && kw == 3
        && stride == 2
        && pad == 1
        && c_in == 1
        && w_in >= 20
        && is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma");
    #[cfg(target_arch = "aarch64")]
    let use_neon_3x3s2p1 =
        kh == 3 && kw == 3 && stride == 2 && pad == 1 && std::arch::is_aarch64_feature_detected!("neon");

    let min_oc = if c_out * hw_out * c_in * k_hw < 64 * 1024 {
        c_out
    } else {
        4
    };

    pool.parallel_for(c_out, min_oc, |oc0, oc1| {
        #[cfg(target_arch = "x86_64")]
        if use_fast_3x3s2p1 {
            unsafe {
                conv2d_3x3s2p1_avx2(
                    in_ptr.as_ptr(),
                    w_ptr.as_ptr(),
                    b_ptr.map(|p| p.as_ptr()),
                    c_in,
                    h_in,
                    w_in,
                    h_out,
                    w_out,
                    oc0,
                    oc1,
                    out_ptr.as_ptr(),
                );
            }
            return;
        }
        #[cfg(target_arch = "aarch64")]
        if use_neon_3x3s2p1 {
            unsafe {
                crate::neon_ops::conv2d_3x3s2p1_neon(
                    in_ptr.as_ptr(),
                    w_ptr.as_ptr(),
                    b_ptr.map(|p| p.as_ptr()),
                    c_in,
                    h_in,
                    w_in,
                    h_out,
                    w_out,
                    oc0,
                    oc1,
                    out_ptr.as_ptr(),
                );
            }
            return;
        }
        for oc in oc0..oc1 {
            let bv = b_ptr.map_or(0.0, |p| unsafe { *p.as_ptr().add(oc) });
            let o_base = oc * hw_out;
            let w_oc = oc * c_in * k_hw;
            for oh in 0..h_out {
                let ih0 = (oh * stride) as isize - pad as isize;
                for ow in 0..w_out {
                    let iw0 = (ow * stride) as isize - pad as isize;
                    let mut acc = bv;
                    for ic in 0..c_in {
                        let i_ic = ic * hw_in;
                        let w_ic = w_oc + ic * k_hw;
                        for ky in 0..kh {
                            let ih = ih0 + ky as isize;
                            if ih < 0 || ih >= h_in as isize {
                                continue;
                            }
                            let i_row = i_ic + (ih as usize) * w_in;
                            let w_row = w_ic + ky * kw;
                            for kx in 0..kw {
                                let iw = iw0 + kx as isize;
                                if iw < 0 || iw >= w_in as isize {
                                    continue;
                                }
                                unsafe {
                                    acc += *in_ptr.as_ptr().add(i_row + iw as usize)
                                        * *w_ptr.as_ptr().add(w_row + kx);
                                }
                            }
                        }
                    }
                    unsafe { *out_ptr.as_ptr().add(o_base + oh * w_out + ow) = acc };
                }
            }
        }
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn conv2d_dw_3x3s2p1_avx2(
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
    use std::arch::x86_64::*;
    let hw_in = h_in * w_in;
    let hw_out = h_out * w_out;

    for c in c0..c1 {
        let bv = b_ptr.map_or(0.0, |p| unsafe { *p.add(c) });
        let vb = _mm256_set1_ps(bv);
        let i_base = unsafe { in_ptr.add(c * hw_in) };
        let o_base = unsafe { out_ptr.add(c * hw_out) };
        let wc = unsafe { w_ptr.add(c * 9) };
        let wv = [
            _mm256_set1_ps(unsafe { *wc }),
            _mm256_set1_ps(unsafe { *wc.add(1) }),
            _mm256_set1_ps(unsafe { *wc.add(2) }),
            _mm256_set1_ps(unsafe { *wc.add(3) }),
            _mm256_set1_ps(unsafe { *wc.add(4) }),
            _mm256_set1_ps(unsafe { *wc.add(5) }),
            _mm256_set1_ps(unsafe { *wc.add(6) }),
            _mm256_set1_ps(unsafe { *wc.add(7) }),
            _mm256_set1_ps(unsafe { *wc.add(8) }),
        ];

        for oh in 0..h_out {
            let ih0 = (oh * 2) as isize - 1;
            let row_off = oh * w_out;
            if ih0 >= 0 && ih0 + 2 < h_in as isize {
                let r0 = unsafe { i_base.add((ih0 as usize) * w_in) };
                let r1 = unsafe { r0.add(w_in) };
                let r2 = unsafe { r1.add(w_in) };

                // ow == 0
                unsafe {
                    *o_base.add(row_off) = bv
                        + *r0 * *wc.add(1)
                        + *r0.add(1) * *wc.add(2)
                        + *r1 * *wc.add(4)
                        + *r1.add(1) * *wc.add(5)
                        + *r2 * *wc.add(7)
                        + *r2.add(1) * *wc.add(8);
                }

                let mut ow = 1usize;
                while ow + 8 < w_out && (ow * 2 - 1) + 18 <= w_in {
                    let iw0 = ow * 2 - 1;
                    let (x00, x01) = unsafe {
                        deinterleave_8x2_ps(
                            _mm256_loadu_ps(r0.add(iw0)),
                            _mm256_loadu_ps(r0.add(iw0 + 8)),
                        )
                    };
                    let (x02, _) = unsafe {
                        deinterleave_8x2_ps(
                            _mm256_loadu_ps(r0.add(iw0 + 2)),
                            _mm256_loadu_ps(r0.add(iw0 + 10)),
                        )
                    };
                    let (x10, x11) = unsafe {
                        deinterleave_8x2_ps(
                            _mm256_loadu_ps(r1.add(iw0)),
                            _mm256_loadu_ps(r1.add(iw0 + 8)),
                        )
                    };
                    let (x12, _) = unsafe {
                        deinterleave_8x2_ps(
                            _mm256_loadu_ps(r1.add(iw0 + 2)),
                            _mm256_loadu_ps(r1.add(iw0 + 10)),
                        )
                    };
                    let (x20, x21) = unsafe {
                        deinterleave_8x2_ps(
                            _mm256_loadu_ps(r2.add(iw0)),
                            _mm256_loadu_ps(r2.add(iw0 + 8)),
                        )
                    };
                    let (x22, _) = unsafe {
                        deinterleave_8x2_ps(
                            _mm256_loadu_ps(r2.add(iw0 + 2)),
                            _mm256_loadu_ps(r2.add(iw0 + 10)),
                        )
                    };

                    let mut a = vb;
                    a = _mm256_fmadd_ps(x00, wv[0], a);
                    a = _mm256_fmadd_ps(x01, wv[1], a);
                    a = _mm256_fmadd_ps(x02, wv[2], a);
                    a = _mm256_fmadd_ps(x10, wv[3], a);
                    a = _mm256_fmadd_ps(x11, wv[4], a);
                    a = _mm256_fmadd_ps(x12, wv[5], a);
                    a = _mm256_fmadd_ps(x20, wv[6], a);
                    a = _mm256_fmadd_ps(x21, wv[7], a);
                    a = _mm256_fmadd_ps(x22, wv[8], a);
                    unsafe { _mm256_storeu_ps(o_base.add(row_off + ow), a) };
                    ow += 8;
                }

                while ow < w_out {
                    let iw0 = (ow * 2) as isize - 1;
                    let mut acc = bv;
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
                                unsafe {
                                    acc += *rp.add(iw as usize) * *wc.add(ky * 3 + kx);
                                }
                            }
                        }
                    }
                    unsafe { *o_base.add(row_off + ow) = acc };
                }
            }
        }
    }
}

/// Depthwise NCHW 2D convolution.
/// `input`: `[channels, h_in, w_in]`, `weight`: `[channels, kh, kw]`,
/// `out`: `[channels, h_out, w_out]`.
pub fn conv2d_dw_f32_nchw(
    pool: &CpuPool,
    input: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    channels: usize,
    h_in: usize,
    w_in: usize,
    kh: usize,
    kw: usize,
    stride: usize,
    pad: usize,
    out: &mut [f32],
) {
    assert!(stride > 0);
    let h_out = (h_in + 2 * pad - kh) / stride + 1;
    let w_out = (w_in + 2 * pad - kw) / stride + 1;
    assert!(input.len() >= channels * h_in * w_in);
    assert!(weight.len() >= channels * kh * kw);
    assert!(out.len() >= channels * h_out * w_out);
    if let Some(b) = bias {
        assert!(b.len() >= channels);
    }

    let in_ptr = SendConstPtr(input.as_ptr());
    let w_ptr = SendConstPtr(weight.as_ptr());
    let b_ptr = bias.map(|b| SendConstPtr(b.as_ptr()));
    let out_ptr = SendMutPtr(out.as_mut_ptr());
    let hw_in = h_in * w_in;
    let hw_out = h_out * w_out;
    let k_hw = kh * kw;

    #[cfg(target_arch = "x86_64")]
    let use_fast_3x3s2p1 = kh == 3
        && kw == 3
        && stride == 2
        && pad == 1
        && w_in >= 20
        && is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma");
    #[cfg(target_arch = "aarch64")]
    let use_neon_3x3s2p1 =
        kh == 3 && kw == 3 && stride == 2 && pad == 1 && std::arch::is_aarch64_feature_detected!("neon");

    let min_c = if channels * hw_out * k_hw < 64 * 1024 {
        channels
    } else {
        4
    };

    pool.parallel_for(channels, min_c, |c0, c1| {
        #[cfg(target_arch = "x86_64")]
        if use_fast_3x3s2p1 {
            unsafe {
                conv2d_dw_3x3s2p1_avx2(
                    in_ptr.as_ptr(),
                    w_ptr.as_ptr(),
                    b_ptr.map(|p| p.as_ptr()),
                    h_in,
                    w_in,
                    h_out,
                    w_out,
                    c0,
                    c1,
                    out_ptr.as_ptr(),
                );
            }
            return;
        }
        #[cfg(target_arch = "aarch64")]
        if use_neon_3x3s2p1 {
            unsafe {
                crate::neon_ops::conv2d_dw_3x3s2p1_neon(
                    in_ptr.as_ptr(),
                    w_ptr.as_ptr(),
                    b_ptr.map(|p| p.as_ptr()),
                    h_in,
                    w_in,
                    h_out,
                    w_out,
                    c0,
                    c1,
                    out_ptr.as_ptr(),
                );
            }
            return;
        }
        for c in c0..c1 {
            let bv = b_ptr.map_or(0.0, |p| unsafe { *p.as_ptr().add(c) });
            let i_base = c * hw_in;
            let o_base = c * hw_out;
            let w_base = c * k_hw;
            for oh in 0..h_out {
                let ih0 = (oh * stride) as isize - pad as isize;
                for ow in 0..w_out {
                    let iw0 = (ow * stride) as isize - pad as isize;
                    let mut acc = bv;
                    for ky in 0..kh {
                        let ih = ih0 + ky as isize;
                        if ih < 0 || ih >= h_in as isize {
                            continue;
                        }
                        let i_row = i_base + (ih as usize) * w_in;
                        let w_row = w_base + ky * kw;
                        for kx in 0..kw {
                            let iw = iw0 + kx as isize;
                            if iw < 0 || iw >= w_in as isize {
                                continue;
                            }
                            unsafe {
                                acc += *in_ptr.as_ptr().add(i_row + iw as usize)
                                    * *w_ptr.as_ptr().add(w_row + kx);
                            }
                        }
                    }
                    unsafe { *out_ptr.as_ptr().add(o_base + oh * w_out + ow) = acc };
                }
            }
        }
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn conv2d_pw1x1_avx2_tile(
    in_ptr: *const f32,
    w_ptr: *const f32,
    b_ptr: Option<*const f32>,
    c_in: usize,
    hw: usize,
    oc0: usize,
    oc1: usize,
    out_ptr: *mut f32,
) {
    use std::arch::x86_64::*;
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
            while p + 16 <= p1 {
                let mut a00 = _mm256_set1_ps(bv0);
                let mut a01 = _mm256_set1_ps(bv0);
                let mut a10 = _mm256_set1_ps(bv1);
                let mut a11 = _mm256_set1_ps(bv1);
                let mut a20 = _mm256_set1_ps(bv2);
                let mut a21 = _mm256_set1_ps(bv2);
                let mut a30 = _mm256_set1_ps(bv3);
                let mut a31 = _mm256_set1_ps(bv3);
                for ic in 0..c_in {
                    let ip = unsafe { in_ptr.add(ic * hw + p) };
                    let x0 = unsafe { _mm256_loadu_ps(ip) };
                    let x1 = unsafe { _mm256_loadu_ps(ip.add(8)) };
                    let v0 = _mm256_set1_ps(unsafe { *w0.add(ic) });
                    let v1 = _mm256_set1_ps(unsafe { *w1.add(ic) });
                    let v2 = _mm256_set1_ps(unsafe { *w2.add(ic) });
                    let v3 = _mm256_set1_ps(unsafe { *w3.add(ic) });
                    a00 = _mm256_fmadd_ps(x0, v0, a00);
                    a01 = _mm256_fmadd_ps(x1, v0, a01);
                    a10 = _mm256_fmadd_ps(x0, v1, a10);
                    a11 = _mm256_fmadd_ps(x1, v1, a11);
                    a20 = _mm256_fmadd_ps(x0, v2, a20);
                    a21 = _mm256_fmadd_ps(x1, v2, a21);
                    a30 = _mm256_fmadd_ps(x0, v3, a30);
                    a31 = _mm256_fmadd_ps(x1, v3, a31);
                }
                unsafe {
                    _mm256_storeu_ps(o0.add(p), a00);
                    _mm256_storeu_ps(o0.add(p + 8), a01);
                    _mm256_storeu_ps(o1.add(p), a10);
                    _mm256_storeu_ps(o1.add(p + 8), a11);
                    _mm256_storeu_ps(o2.add(p), a20);
                    _mm256_storeu_ps(o2.add(p + 8), a21);
                    _mm256_storeu_ps(o3.add(p), a30);
                    _mm256_storeu_ps(o3.add(p + 8), a31);
                }
                p += 16;
            }
            while p < p1 {
                let mut a0 = bv0;
                let mut a1 = bv1;
                let mut a2 = bv2;
                let mut a3 = bv3;
                for ic in 0..c_in {
                    let x = unsafe { *in_ptr.add(ic * hw + p) };
                    a0 += x * unsafe { *w0.add(ic) };
                    a1 += x * unsafe { *w1.add(ic) };
                    a2 += x * unsafe { *w2.add(ic) };
                    a3 += x * unsafe { *w3.add(ic) };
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
            unsafe { axpy_f32_avx2(o_row.as_mut_ptr(), src, wt, hw) };
        }
        oc += 1;
    }
}

/// Pointwise 1x1 NCHW 2D convolution.
/// `input`: `[c_in, h, w]`, `weight`: `[c_out, c_in]`, `out`: `[c_out, h, w]`.
pub fn conv2d_pw1x1_f32_nchw(
    pool: &CpuPool,
    input: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    c_in: usize,
    h: usize,
    w: usize,
    c_out: usize,
    out: &mut [f32],
) {
    let hw = h * w;
    assert!(input.len() >= c_in * hw);
    assert!(weight.len() >= c_out * c_in);
    assert!(out.len() >= c_out * hw);
    if let Some(b) = bias {
        assert!(b.len() >= c_out);
    }
    if c_out == 0 || hw == 0 {
        return;
    }

    #[cfg(target_arch = "x86_64")]
    let use_avx2_fma = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    #[cfg(target_arch = "aarch64")]
    let use_neon = std::arch::is_aarch64_feature_detected!("neon");

    let in_ptr = SendConstPtr(input.as_ptr());
    let w_ptr = SendConstPtr(weight.as_ptr());
    let b_ptr = bias.map(|b| SendConstPtr(b.as_ptr()));
    let out_ptr = SendMutPtr(out.as_mut_ptr());

    let oc_groups = c_out.div_ceil(4);
    let min_groups = if c_out * c_in * hw < 64 * 1024 {
        oc_groups
    } else {
        2
    };

    pool.parallel_for(oc_groups, min_groups, |g0, g1| {
        let oc0 = g0 * 4;
        let oc1 = (g1 * 4).min(c_out);
        if oc0 >= oc1 {
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if use_avx2_fma {
            unsafe {
                conv2d_pw1x1_avx2_tile(
                    in_ptr.as_ptr(),
                    w_ptr.as_ptr(),
                    b_ptr.map(|p| p.as_ptr()),
                    c_in,
                    hw,
                    oc0,
                    oc1,
                    out_ptr.as_ptr(),
                );
            }
            return;
        }
        #[cfg(target_arch = "aarch64")]
        if use_neon {
            unsafe {
                crate::neon_ops::conv2d_pw1x1_neon(
                    in_ptr.as_ptr(),
                    w_ptr.as_ptr(),
                    b_ptr.map(|p| p.as_ptr()),
                    c_in,
                    hw,
                    oc0,
                    oc1,
                    out_ptr.as_ptr(),
                );
            }
            return;
        }
        for oc in oc0..oc1 {
            let bv = b_ptr.map_or(0.0, |p| unsafe { *p.as_ptr().add(oc) });
            let o_row = unsafe { std::slice::from_raw_parts_mut(out_ptr.as_ptr().add(oc * hw), hw) };
            o_row.fill(bv);
            let w_oc = oc * c_in;
            for ic in 0..c_in {
                let wt = unsafe { *w_ptr.as_ptr().add(w_oc + ic) };
                if wt == 0.0 {
                    continue;
                }
                let src = unsafe { in_ptr.as_ptr().add(ic * hw) };
                for p in 0..hw {
                    o_row[p] += unsafe { *src.add(p) } * wt;
                }
            }
        }
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dw_conv1d_bn_silu_avx2_channels(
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
    use std::arch::x86_64::*;
    let mut c = c0;
    while c + 8 <= c1 {
        let vb = unsafe { _mm256_loadu_ps(b_ptr.add(c)) };
        let va = unsafe { _mm256_loadu_ps(a_ptr.add(c)) };
        let vbeta = unsafe { _mm256_loadu_ps(beta_ptr.add(c)) };

        // Fast path for kernel_size <= 16 (Cohere uses kernel_size = 9).
        if kernel_size <= 16 {
            let mut w_regs = [_mm256_setzero_ps(); 16];
            for kk in 0..kernel_size {
                let mut tmp = [0.0f32; 8];
                for lane in 0..8 {
                    tmp[lane] = unsafe { *w_ptr.add((c + lane) * kernel_size + kk) };
                }
                w_regs[kk] = unsafe { _mm256_loadu_ps(tmp.as_ptr()) };
            }

            for t in 0..tv {
                let mut acc = vb;
                if t >= pad && t + (kernel_size - pad) <= tv {
                    let base_t = t - pad;
                    for kk in 0..kernel_size {
                        let iv = unsafe { _mm256_loadu_ps(in_ptr.add((base_t + kk) * channels + c)) };
                        acc = _mm256_fmadd_ps(w_regs[kk], iv, acc);
                    }
                } else {
                    let k_start = pad.saturating_sub(t);
                    let k_end = kernel_size.min(tv + pad - t);
                    for kk in k_start..k_end {
                        let ti = t + kk - pad;
                        let iv = unsafe { _mm256_loadu_ps(in_ptr.add(ti * channels + c)) };
                        acc = _mm256_fmadd_ps(w_regs[kk], iv, acc);
                    }
                }
                let y = _mm256_fmadd_ps(acc, va, vbeta);
                let out_v = unsafe { silu_ps_avx2(y) };
                unsafe { _mm256_storeu_ps(out_ptr.add(t * channels + c), out_v) };
            }
        } else {
            for t in 0..tv {
                let k_start = pad.saturating_sub(t);
                let k_end = kernel_size.min(tv + pad - t);
                let mut acc = vb;
                for kk in k_start..k_end {
                    let ti = t + kk - pad;
                    let mut tmp = [0.0f32; 8];
                    for lane in 0..8 {
                        tmp[lane] = unsafe { *w_ptr.add((c + lane) * kernel_size + kk) };
                    }
                    let wv = unsafe { _mm256_loadu_ps(tmp.as_ptr()) };
                    let iv = unsafe { _mm256_loadu_ps(in_ptr.add(ti * channels + c)) };
                    acc = _mm256_fmadd_ps(wv, iv, acc);
                }
                let y = _mm256_fmadd_ps(acc, va, vbeta);
                let out_v = unsafe { silu_ps_avx2(y) };
                unsafe { _mm256_storeu_ps(out_ptr.add(t * channels + c), out_v) };
            }
        }
        c += 8;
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
            unsafe { *out_ptr.add(t * channels + c) = silu(acc * av + betav) };
        }
        c += 1;
    }
}

/// Time-major Conformer depthwise 1D convolution with folded BatchNorm and SiLU.
/// `input`, `out`: `[t_len, channels]`, `weight`: `[channels, kernel_size]`.
/// Padding outside `0..t_valid` is zero; output rows `t >= t_valid` are zeroed.
pub fn depthwise_conv1d_bn_silu(
    pool: &CpuPool,
    input: &[f32],
    weight: &[f32],
    bias: &[f32],
    bn_alpha: &[f32],
    bn_beta: &[f32],
    t_len: usize,
    t_valid: usize,
    channels: usize,
    kernel_size: usize,
    out: &mut [f32],
) {
    assert!(input.len() >= t_len * channels);
    assert!(weight.len() >= channels * kernel_size);
    assert!(bias.len() >= channels);
    assert!(bn_alpha.len() >= channels);
    assert!(bn_beta.len() >= channels);
    assert!(out.len() >= t_len * channels);

    let tv = t_valid.min(t_len);
    if tv < t_len {
        out[tv * channels..t_len * channels].fill(0.0);
    }
    if tv == 0 || channels == 0 {
        return;
    }

    let pad = (kernel_size - 1) / 2;
    let in_ptr = SendConstPtr(input.as_ptr());
    let w_ptr = SendConstPtr(weight.as_ptr());
    let b_ptr = SendConstPtr(bias.as_ptr());
    let a_ptr = SendConstPtr(bn_alpha.as_ptr());
    let beta_ptr = SendConstPtr(bn_beta.as_ptr());
    let out_ptr = SendMutPtr(out.as_mut_ptr());

    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        let c_groups = channels.div_ceil(8);
        let min_groups = if tv * channels * kernel_size < 64 * 1024 {
            c_groups
        } else {
            2
        };
        pool.parallel_for(c_groups, min_groups, |g0, g1| {
            let c0 = g0 * 8;
            let c1 = (g1 * 8).min(channels);
            if c0 >= c1 {
                return;
            }
            unsafe {
                dw_conv1d_bn_silu_avx2_channels(
                    in_ptr.as_ptr(),
                    w_ptr.as_ptr(),
                    b_ptr.as_ptr(),
                    a_ptr.as_ptr(),
                    beta_ptr.as_ptr(),
                    tv,
                    channels,
                    kernel_size,
                    pad,
                    c0,
                    c1,
                    out_ptr.as_ptr(),
                );
            }
        });
        return;
    }

    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        let c_groups = channels.div_ceil(8);
        let min_groups = if tv * channels * kernel_size < 64 * 1024 {
            c_groups
        } else {
            2
        };
        pool.parallel_for(c_groups, min_groups, |g0, g1| {
            let c0 = g0 * 8;
            let c1 = (g1 * 8).min(channels);
            if c0 >= c1 {
                return;
            }
            unsafe {
                crate::neon_ops::dw_conv1d_bn_silu_neon_channels(
                    in_ptr.as_ptr(),
                    w_ptr.as_ptr(),
                    b_ptr.as_ptr(),
                    a_ptr.as_ptr(),
                    beta_ptr.as_ptr(),
                    tv,
                    channels,
                    kernel_size,
                    pad,
                    c0,
                    c1,
                    out_ptr.as_ptr(),
                );
            }
        });
        return;
    }

    let min_t = if tv * channels * kernel_size < 64 * 1024 {
        tv
    } else {
        4
    };

    pool.parallel_for(tv, min_t, |t0, t1| {
        for t in t0..t1 {
            let k_start = pad.saturating_sub(t);
            let k_end = kernel_size.min(tv + pad - t);
            let o_base = t * channels;
            for c in 0..channels {
                let mut acc = unsafe { *b_ptr.as_ptr().add(c) };
                let w_base = c * kernel_size;
                for kk in k_start..k_end {
                    let ti = t + kk - pad;
                    unsafe {
                        acc += *w_ptr.as_ptr().add(w_base + kk)
                            * *in_ptr.as_ptr().add(ti * channels + c);
                    }
                }
                let y = unsafe { acc * *a_ptr.as_ptr().add(c) + *beta_ptr.as_ptr().add(c) };
                unsafe { *out_ptr.as_ptr().add(o_base + c) = silu(y) };
            }
        }
    });
}

// ============================================================================
// Multi-Head Attention
// ============================================================================

#[inline]
fn dot_slice(a: *const f32, b: *const f32, len: usize, use_avx2_fma: bool) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if use_avx2_fma {
        return unsafe { dot_f32_avx2(a, b, len) };
    }
    let _ = use_avx2_fma;
    let sa = unsafe { std::slice::from_raw_parts(a, len) };
    let sb = unsafe { std::slice::from_raw_parts(b, len) };
    dot_f32_scalar(sa, sb)
}

#[inline]
fn axpy_slice(dst: *mut f32, src: *const f32, scale: f32, len: usize, use_avx2_fma: bool) {
    #[cfg(target_arch = "x86_64")]
    if use_avx2_fma {
        unsafe { axpy_f32_avx2(dst, src, scale, len) };
        return;
    }
    let _ = use_avx2_fma;
    for i in 0..len {
        unsafe { *dst.add(i) += *src.add(i) * scale };
    }
}

/// Single `#[target_feature]` attention row kernel (Q*K dot -> fast softmax -> P*V),
/// avoiding per-vector function calls and `vzeroupper` transitions.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn attn_row_avx2(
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
    use std::arch::x86_64::*;

    // 1. scores[ki] = dot(q, k[ki]) * scale, tracking max_v in the same pass
    let mut max_v = f32::NEG_INFINITY;
    for ki in 0..kv_len {
        let kp = unsafe { k_base.add(ki * kv_stride) };
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut d = 0usize;
        while d + 16 <= head_dim {
            let q0 = unsafe { _mm256_loadu_ps(qp.add(d)) };
            let k0 = unsafe { _mm256_loadu_ps(kp.add(d)) };
            let q1 = unsafe { _mm256_loadu_ps(qp.add(d + 8)) };
            let k1 = unsafe { _mm256_loadu_ps(kp.add(d + 8)) };
            acc0 = _mm256_fmadd_ps(q0, k0, acc0);
            acc1 = _mm256_fmadd_ps(q1, k1, acc1);
            d += 16;
        }
        if d + 8 <= head_dim {
            let q0 = unsafe { _mm256_loadu_ps(qp.add(d)) };
            let k0 = unsafe { _mm256_loadu_ps(kp.add(d)) };
            acc0 = _mm256_fmadd_ps(q0, k0, acc0);
            d += 8;
        }
        let mut s = unsafe { hsum256_ps(_mm256_add_ps(acc0, acc1)) };
        while d < head_dim {
            s += unsafe { *qp.add(d) * *kp.add(d) };
            d += 1;
        }
        s *= scale;
        unsafe { *scores.add(ki) = s };
        if s > max_v {
            max_v = s;
        }
    }

    // 2. Fast AVX2 softmax in place over scores[0..kv_len]
    let vm = _mm256_set1_ps(max_v);
    let mut vsum = _mm256_setzero_ps();
    let mut j = 0usize;
    while j + 8 <= kv_len {
        let v = unsafe { _mm256_loadu_ps(scores.add(j)) };
        let e = unsafe { exp_ps_avx2(_mm256_sub_ps(v, vm)) };
        unsafe { _mm256_storeu_ps(scores.add(j), e) };
        vsum = _mm256_add_ps(vsum, e);
        j += 8;
    }
    let mut sum = unsafe { hsum256_ps(vsum) };
    while j < kv_len {
        let e = (unsafe { *scores.add(j) } - max_v).exp();
        unsafe { *scores.add(j) = e };
        sum += e;
        j += 1;
    }
    let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
    let vinv = _mm256_set1_ps(inv);
    let mut j2 = 0usize;
    while j2 + 8 <= kv_len {
        let v = unsafe { _mm256_loadu_ps(scores.add(j2)) };
        unsafe { _mm256_storeu_ps(scores.add(j2), _mm256_mul_ps(v, vinv)) };
        j2 += 8;
    }
    while j2 < kv_len {
        unsafe { *scores.add(j2) *= inv };
        j2 += 1;
    }

    // 3. out = sum_ki scores[ki] * v[ki]
    let mut d = 0usize;
    while d + 8 <= head_dim {
        unsafe { _mm256_storeu_ps(op.add(d), _mm256_setzero_ps()) };
        d += 8;
    }
    while d < head_dim {
        unsafe { *op.add(d) = 0.0 };
        d += 1;
    }
    for ki in 0..kv_len {
        let w = unsafe { *scores.add(ki) };
        let vw = _mm256_set1_ps(w);
        let vp = unsafe { v_base.add(ki * kv_stride) };
        let mut d = 0usize;
        while d + 16 <= head_dim {
            let o0 = unsafe { _mm256_loadu_ps(op.add(d)) };
            let v0 = unsafe { _mm256_loadu_ps(vp.add(d)) };
            let o1 = unsafe { _mm256_loadu_ps(op.add(d + 8)) };
            let v1 = unsafe { _mm256_loadu_ps(vp.add(d + 8)) };
            unsafe {
                _mm256_storeu_ps(op.add(d), _mm256_fmadd_ps(v0, vw, o0));
                _mm256_storeu_ps(op.add(d + 8), _mm256_fmadd_ps(v1, vw, o1));
            }
            d += 16;
        }
        while d + 8 <= head_dim {
            let o0 = unsafe { _mm256_loadu_ps(op.add(d)) };
            let v0 = unsafe { _mm256_loadu_ps(vp.add(d)) };
            unsafe { _mm256_storeu_ps(op.add(d), _mm256_fmadd_ps(v0, vw, o0)) };
            d += 8;
        }
        while d < head_dim {
            unsafe { *op.add(d) += *vp.add(d) * w };
            d += 1;
        }
    }
}

/// Bidirectional encoder multi-head attention over `[t_full, n_heads, head_dim]`.
/// Attends only to keys/values in `0..t_valid`; output positions `>= t_valid` are zeroed.
pub fn encoder_mha(
    pool: &CpuPool,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    t_full: usize,
    t_valid: usize,
    n_heads: usize,
    head_dim: usize,
    out: &mut [f32],
) {
    let row_stride = n_heads * head_dim;
    let total = t_full * row_stride;
    assert!(q.len() >= total && k.len() >= total && v.len() >= total && out.len() >= total);
    let tv = t_valid.min(t_full);
    if tv < t_full {
        out[tv * row_stride..total].fill(0.0);
    }
    if tv == 0 || n_heads == 0 || head_dim == 0 {
        return;
    }

    #[cfg(target_arch = "x86_64")]
    let use_avx2_fma = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2_fma = false;

    let scale = 1.0 / (head_dim as f32).sqrt();
    let q_ptr = SendConstPtr(q.as_ptr());
    let k_ptr = SendConstPtr(k.as_ptr());
    let v_ptr = SendConstPtr(v.as_ptr());
    let out_ptr = SendMutPtr(out.as_mut_ptr());

    // Parallelize across (head, qi) tiles on x86_64/fallback; pack KV head-major
    // and run 4-query contiguous blocks on aarch64 to eliminate TLB thrashing.
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        let head_mat = tv * head_dim;
        let total_packed = n_heads * head_mat;
        let mut k_packed = Vec::<f32>::with_capacity(total_packed);
        let mut v_packed = Vec::<f32>::with_capacity(total_packed);
        let kp_ptr = SendMutPtr(k_packed.as_mut_ptr());
        let vp_ptr = SendMutPtr(v_packed.as_mut_ptr());
        pool.parallel_for(n_heads, 1, |h0, h1| {
            for h in h0..h1 {
                let h_off = h * head_dim;
                let dst_base = h * head_mat;
                for ki in 0..tv {
                    let src_off = ki * row_stride + h_off;
                    let dst_off = dst_base + ki * head_dim;
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            k_ptr.as_ptr().add(src_off),
                            kp_ptr.as_ptr().add(dst_off),
                            head_dim,
                        );
                        std::ptr::copy_nonoverlapping(
                            v_ptr.as_ptr().add(src_off),
                            vp_ptr.as_ptr().add(dst_off),
                            head_dim,
                        );
                    }
                }
            }
        });
        unsafe {
            k_packed.set_len(total_packed);
            v_packed.set_len(total_packed);
        }

        const Q_BLOCK: usize = 32;
        let n_q_blocks = tv.div_ceil(Q_BLOCK);
        let k_packed_ptr = SendConstPtr(k_packed.as_ptr());
        let v_packed_ptr = SendConstPtr(v_packed.as_ptr());
        pool.parallel_for(n_heads * n_q_blocks, 1, |t0, t1| {
            let mut scores4 = vec![0.0f32; 4 * tv];
            for idx in t0..t1 {
                let h = idx / n_q_blocks;
                let qb = idx % n_q_blocks;
                let q0 = qb * Q_BLOCK;
                let q1 = (q0 + Q_BLOCK).min(tv);
                let h_off = h * head_dim;
                unsafe {
                    crate::neon_ops::attn_block_4q_contiguous_neon(
                        q_ptr.as_ptr().add(h_off),
                        row_stride,
                        k_packed_ptr.as_ptr().add(h * head_mat),
                        v_packed_ptr.as_ptr().add(h * head_mat),
                        tv,
                        q0,
                        q1,
                        head_dim,
                        scale,
                        out_ptr.as_ptr().add(h_off),
                        row_stride,
                        scores4.as_mut_ptr(),
                    );
                }
            }
        });
        return;
    }

    // Parallelize across (head, qi) tiles so 6 threads stay balanced even with 8 heads.
    let total_tasks = n_heads * tv;
    let min_task = if total_tasks * tv * head_dim < 128 * 1024 {
        total_tasks
    } else {
        8
    };
    pool.parallel_for(total_tasks, min_task, |t0, t1| {
        #[cfg(target_arch = "x86_64")]
        if use_avx2_fma {
            let mut stack_scores = [0.0f32; 512];
            let mut heap_scores = Vec::new();
            let scores_ptr = if tv <= 512 {
                stack_scores.as_mut_ptr()
            } else {
                heap_scores.resize(tv, 0.0f32);
                heap_scores.as_mut_ptr()
            };
            for idx in t0..t1 {
                let h = idx / tv;
                let qi = idx % tv;
                let h_off = h * head_dim;
                unsafe {
                    attn_row_avx2(
                        q_ptr.as_ptr().add(qi * row_stride + h_off),
                        k_ptr.as_ptr().add(h_off),
                        v_ptr.as_ptr().add(h_off),
                        row_stride,
                        tv,
                        head_dim,
                        scale,
                        out_ptr.as_ptr().add(qi * row_stride + h_off),
                        scores_ptr,
                    );
                }
            }
            return;
        }
        let mut scores = vec![0.0f32; tv];
        for idx in t0..t1 {
            let h = idx / tv;
            let qi = idx % tv;
            let h_off = h * head_dim;
            let qp = unsafe { q_ptr.as_ptr().add(qi * row_stride + h_off) };
            for ki in 0..tv {
                let kp = unsafe { k_ptr.as_ptr().add(ki * row_stride + h_off) };
                scores[ki] = dot_slice(qp, kp, head_dim, use_avx2_fma) * scale;
            }
            softmax_inplace(&mut scores);

            let op = unsafe { out_ptr.as_ptr().add(qi * row_stride + h_off) };
            unsafe { std::slice::from_raw_parts_mut(op, head_dim).fill(0.0) };
            for ki in 0..tv {
                let w = scores[ki];
                let vp = unsafe { v_ptr.as_ptr().add(ki * row_stride + h_off) };
                axpy_slice(op, vp, w, head_dim, use_avx2_fma);
            }
        }
    });
}

/// Causal decoder self-attention with GQA.
/// `q`, `out`: `[n_q, n_heads, head_dim]`,
/// `k_cache`, `v_cache`: `[past_len + n_q, n_kv_heads, head_dim]`.
pub fn decoder_self_attn_gqa(
    pool: &CpuPool,
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    n_q: usize,
    past_len: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    out: &mut [f32],
) {
    assert!(n_kv_heads > 0 && n_heads.is_multiple_of(n_kv_heads));
    let q_stride = n_heads * head_dim;
    let kv_stride = n_kv_heads * head_dim;
    let total_len = past_len + n_q;
    assert!(q.len() >= n_q * q_stride && out.len() >= n_q * q_stride);
    assert!(k_cache.len() >= total_len * kv_stride && v_cache.len() >= total_len * kv_stride);
    if n_q == 0 || n_heads == 0 || head_dim == 0 {
        return;
    }

    #[cfg(target_arch = "x86_64")]
    let use_avx2_fma = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2_fma = false;

    let group = n_heads / n_kv_heads;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let q_ptr = SendConstPtr(q.as_ptr());
    let k_ptr = SendConstPtr(k_cache.as_ptr());
    let v_ptr = SendConstPtr(v_cache.as_ptr());
    let out_ptr = SendMutPtr(out.as_mut_ptr());

    pool.parallel_for(n_heads, 1, |h0, h1| {
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("neon") {
            let mut stack_scores = [0.0f32; 512];
            let mut heap_scores = Vec::new();
            let scores_ptr = if total_len <= 512 {
                stack_scores.as_mut_ptr()
            } else {
                heap_scores.resize(total_len, 0.0f32);
                heap_scores.as_mut_ptr()
            };
            for h in h0..h1 {
                let kvh = h / group;
                let q_off = h * head_dim;
                let kv_off = kvh * head_dim;
                for qi in 0..n_q {
                    let attend_len = past_len + qi + 1;
                    unsafe {
                        crate::neon_ops::attn_row_neon(
                            q_ptr.as_ptr().add(qi * q_stride + q_off),
                            k_ptr.as_ptr().add(kv_off),
                            v_ptr.as_ptr().add(kv_off),
                            kv_stride,
                            attend_len,
                            head_dim,
                            scale,
                            out_ptr.as_ptr().add(qi * q_stride + q_off),
                            scores_ptr,
                        );
                    }
                }
            }
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if use_avx2_fma {
            let mut stack_scores = [0.0f32; 512];
            let mut heap_scores = Vec::new();
            let scores_ptr = if total_len <= 512 {
                stack_scores.as_mut_ptr()
            } else {
                heap_scores.resize(total_len, 0.0f32);
                heap_scores.as_mut_ptr()
            };
            for h in h0..h1 {
                let kvh = h / group;
                let q_off = h * head_dim;
                let kv_off = kvh * head_dim;
                for qi in 0..n_q {
                    let attend_len = past_len + qi + 1;
                    unsafe {
                        attn_row_avx2(
                            q_ptr.as_ptr().add(qi * q_stride + q_off),
                            k_ptr.as_ptr().add(kv_off),
                            v_ptr.as_ptr().add(kv_off),
                            kv_stride,
                            attend_len,
                            head_dim,
                            scale,
                            out_ptr.as_ptr().add(qi * q_stride + q_off),
                            scores_ptr,
                        );
                    }
                }
            }
            return;
        }
        let mut scores = vec![0.0f32; total_len];
        for h in h0..h1 {
            let kvh = h / group;
            let q_off = h * head_dim;
            let kv_off = kvh * head_dim;
            for qi in 0..n_q {
                let attend_len = past_len + qi + 1;
                let qp = unsafe { q_ptr.as_ptr().add(qi * q_stride + q_off) };
                let s = &mut scores[..attend_len];
                for ki in 0..attend_len {
                    let kp = unsafe { k_ptr.as_ptr().add(ki * kv_stride + kv_off) };
                    s[ki] = dot_slice(qp, kp, head_dim, use_avx2_fma) * scale;
                }
                softmax_inplace(s);

                let op = unsafe { out_ptr.as_ptr().add(qi * q_stride + q_off) };
                unsafe { std::slice::from_raw_parts_mut(op, head_dim).fill(0.0) };
                for ki in 0..attend_len {
                    let w = s[ki];
                    let vp = unsafe { v_ptr.as_ptr().add(ki * kv_stride + kv_off) };
                    axpy_slice(op, vp, w, head_dim, use_avx2_fma);
                }
            }
        }
    });
}

/// Decoder cross-attention.
/// `q`, `out`: `[n_q, n_heads, head_dim]`,
/// `k_enc`, `v_enc`: `[t_valid, n_heads, head_dim]`.
pub fn decoder_cross_attn(
    pool: &CpuPool,
    q: &[f32],
    k_enc: &[f32],
    v_enc: &[f32],
    n_q: usize,
    t_valid: usize,
    n_heads: usize,
    head_dim: usize,
    out: &mut [f32],
) {
    let row_stride = n_heads * head_dim;
    assert!(q.len() >= n_q * row_stride && out.len() >= n_q * row_stride);
    assert!(k_enc.len() >= t_valid * row_stride && v_enc.len() >= t_valid * row_stride);
    if n_q == 0 || n_heads == 0 || head_dim == 0 {
        return;
    }
    if t_valid == 0 {
        out[..n_q * row_stride].fill(0.0);
        return;
    }

    #[cfg(target_arch = "x86_64")]
    let use_avx2_fma = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2_fma = false;

    let scale = 1.0 / (head_dim as f32).sqrt();
    let q_ptr = SendConstPtr(q.as_ptr());
    let k_ptr = SendConstPtr(k_enc.as_ptr());
    let v_ptr = SendConstPtr(v_enc.as_ptr());
    let out_ptr = SendMutPtr(out.as_mut_ptr());

    pool.parallel_for(n_heads, 1, |h0, h1| {
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("neon") {
            let mut stack_scores = [0.0f32; 512];
            let mut heap_scores = Vec::new();
            let scores_ptr = if t_valid <= 512 {
                stack_scores.as_mut_ptr()
            } else {
                heap_scores.resize(t_valid, 0.0f32);
                heap_scores.as_mut_ptr()
            };
            for h in h0..h1 {
                let h_off = h * head_dim;
                for qi in 0..n_q {
                    unsafe {
                        crate::neon_ops::attn_row_neon(
                            q_ptr.as_ptr().add(qi * row_stride + h_off),
                            k_ptr.as_ptr().add(h_off),
                            v_ptr.as_ptr().add(h_off),
                            row_stride,
                            t_valid,
                            head_dim,
                            scale,
                            out_ptr.as_ptr().add(qi * row_stride + h_off),
                            scores_ptr,
                        );
                    }
                }
            }
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if use_avx2_fma {
            let mut stack_scores = [0.0f32; 512];
            let mut heap_scores = Vec::new();
            let scores_ptr = if t_valid <= 512 {
                stack_scores.as_mut_ptr()
            } else {
                heap_scores.resize(t_valid, 0.0f32);
                heap_scores.as_mut_ptr()
            };
            for h in h0..h1 {
                let h_off = h * head_dim;
                for qi in 0..n_q {
                    unsafe {
                        attn_row_avx2(
                            q_ptr.as_ptr().add(qi * row_stride + h_off),
                            k_ptr.as_ptr().add(h_off),
                            v_ptr.as_ptr().add(h_off),
                            row_stride,
                            t_valid,
                            head_dim,
                            scale,
                            out_ptr.as_ptr().add(qi * row_stride + h_off),
                            scores_ptr,
                        );
                    }
                }
            }
            return;
        }
        let mut scores = vec![0.0f32; t_valid];
        for h in h0..h1 {
            let h_off = h * head_dim;
            for qi in 0..n_q {
                let qp = unsafe { q_ptr.as_ptr().add(qi * row_stride + h_off) };
                for ki in 0..t_valid {
                    let kp = unsafe { k_ptr.as_ptr().add(ki * row_stride + h_off) };
                    scores[ki] = dot_slice(qp, kp, head_dim, use_avx2_fma) * scale;
                }
                softmax_inplace(&mut scores);

                let op = unsafe { out_ptr.as_ptr().add(qi * row_stride + h_off) };
                unsafe { std::slice::from_raw_parts_mut(op, head_dim).fill(0.0) };
                for ki in 0..t_valid {
                    let w = scores[ki];
                    let vp = unsafe { v_ptr.as_ptr().add(ki * row_stride + h_off) };
                    axpy_slice(op, vp, w, head_dim, use_avx2_fma);
                }
            }
        }
    });
}

// ============================================================================
// Head-Major Contiguous KV Attention (FP16 & FP32) & Relative-Position MHSA
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn softmax_with_max_avx2(scores: *mut f32, len: usize, max_v: f32) {
    use std::arch::x86_64::*;
    if len == 0 {
        return;
    }
    if max_v == f32::NEG_INFINITY {
        let mut j = 0usize;
        while j < len {
            unsafe { *scores.add(j) = 0.0 };
            j += 1;
        }
        return;
    }
    let vm = _mm256_set1_ps(max_v);
    let mut vsum = _mm256_setzero_ps();
    let mut j = 0usize;
    while j + 8 <= len {
        let v = unsafe { _mm256_loadu_ps(scores.add(j)) };
        let e = unsafe { exp_ps_avx2(_mm256_sub_ps(v, vm)) };
        unsafe { _mm256_storeu_ps(scores.add(j), e) };
        vsum = _mm256_add_ps(vsum, e);
        j += 8;
    }
    let mut sum = unsafe { hsum256_ps(vsum) };
    while j < len {
        let e = (unsafe { *scores.add(j) } - max_v).exp();
        unsafe { *scores.add(j) = e };
        sum += e;
        j += 1;
    }
    let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
    let vinv = _mm256_set1_ps(inv);
    let mut j2 = 0usize;
    while j2 + 8 <= len {
        let v = unsafe { _mm256_loadu_ps(scores.add(j2)) };
        unsafe { _mm256_storeu_ps(scores.add(j2), _mm256_mul_ps(v, vinv)) };
        j2 += 8;
    }
    while j2 < len {
        unsafe { *scores.add(j2) *= inv };
        j2 += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn attn_row_f16_kv_avx2(
    qp: *const f32,
    k_f16_contig: *const u16,
    v_f16_contig: *const u16,
    kv_len: usize,
    head_dim: usize,
    scale: f32,
    op: *mut f32,
    scores: *mut f32,
) {
    use std::arch::x86_64::*;
    if kv_len == 0 {
        for d in 0..head_dim {
            unsafe { *op.add(d) = 0.0 };
        }
        return;
    }

    // 1. Q·K^T
    let mut max_v = f32::NEG_INFINITY;
    for ki in 0..kv_len {
        let kp = unsafe { k_f16_contig.add(ki * head_dim) };
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut d = 0usize;
        while d + 16 <= head_dim {
            let k0 = _mm256_cvtph_ps(unsafe { _mm_loadu_si128(kp.add(d).cast::<__m128i>()) });
            let k1 = _mm256_cvtph_ps(unsafe { _mm_loadu_si128(kp.add(d + 8).cast::<__m128i>()) });
            acc0 = _mm256_fmadd_ps(unsafe { _mm256_loadu_ps(qp.add(d)) }, k0, acc0);
            acc1 = _mm256_fmadd_ps(unsafe { _mm256_loadu_ps(qp.add(d + 8)) }, k1, acc1);
            d += 16;
        }
        if d + 8 <= head_dim {
            let k0 = _mm256_cvtph_ps(unsafe { _mm_loadu_si128(kp.add(d).cast::<__m128i>()) });
            acc0 = _mm256_fmadd_ps(unsafe { _mm256_loadu_ps(qp.add(d)) }, k0, acc0);
            d += 8;
        }
        let mut s = unsafe { hsum256_ps(_mm256_add_ps(acc0, acc1)) };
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
    unsafe { softmax_with_max_avx2(scores, kv_len, max_v) };

    // 3. P·V
    let mut d = 0usize;
    while d + 8 <= head_dim {
        unsafe { _mm256_storeu_ps(op.add(d), _mm256_setzero_ps()) };
        d += 8;
    }
    while d < head_dim {
        unsafe { *op.add(d) = 0.0 };
        d += 1;
    }
    for ki in 0..kv_len {
        let w = unsafe { *scores.add(ki) };
        let vw = _mm256_set1_ps(w);
        let vp = unsafe { v_f16_contig.add(ki * head_dim) };
        let mut d = 0usize;
        while d + 16 <= head_dim {
            let o0 = unsafe { _mm256_loadu_ps(op.add(d)) };
            let v0 = _mm256_cvtph_ps(unsafe { _mm_loadu_si128(vp.add(d).cast::<__m128i>()) });
            let o1 = unsafe { _mm256_loadu_ps(op.add(d + 8)) };
            let v1 = _mm256_cvtph_ps(unsafe { _mm_loadu_si128(vp.add(d + 8).cast::<__m128i>()) });
            unsafe {
                _mm256_storeu_ps(op.add(d), _mm256_fmadd_ps(v0, vw, o0));
                _mm256_storeu_ps(op.add(d + 8), _mm256_fmadd_ps(v1, vw, o1));
            }
            d += 16;
        }
        while d + 8 <= head_dim {
            let o0 = unsafe { _mm256_loadu_ps(op.add(d)) };
            let v0 = _mm256_cvtph_ps(unsafe { _mm_loadu_si128(vp.add(d).cast::<__m128i>()) });
            unsafe { _mm256_storeu_ps(op.add(d), _mm256_fmadd_ps(v0, vw, o0)) };
            d += 8;
        }
        while d < head_dim {
            unsafe { *op.add(d) += f16_to_f32(*vp.add(d)) * w };
            d += 1;
        }
    }
}

#[inline]
unsafe fn attn_row_f16_kv_scalar(
    qp: *const f32,
    k_f16_contig: *const u16,
    v_f16_contig: *const u16,
    kv_len: usize,
    head_dim: usize,
    scale: f32,
    op: *mut f32,
    scores: &mut [f32],
) {
    if kv_len == 0 {
        unsafe { std::slice::from_raw_parts_mut(op, head_dim).fill(0.0) };
        return;
    }
    let s = &mut scores[..kv_len];
    for (ki, slot) in s.iter_mut().enumerate() {
        let kp = unsafe { k_f16_contig.add(ki * head_dim) };
        let mut dot = 0.0f32;
        for d in 0..head_dim {
            dot += unsafe { *qp.add(d) * f16_to_f32(*kp.add(d)) };
        }
        *slot = dot * scale;
    }
    softmax_inplace(s);
    unsafe { std::slice::from_raw_parts_mut(op, head_dim).fill(0.0) };
    for (ki, &w) in s.iter().enumerate() {
        let vp = unsafe { v_f16_contig.add(ki * head_dim) };
        for d in 0..head_dim {
            unsafe { *op.add(d) += f16_to_f32(*vp.add(d)) * w };
        }
    }
}

/// Causal decoder self-attention with GQA over head-major contiguous FP16 KV caches.
/// `q`, `out`: `[n_q, n_heads, head_dim]`,
/// `k_heads`, `v_heads`: `[n_kv_heads, head_cap, head_dim]`.
#[allow(clippy::too_many_arguments)]
pub fn decoder_self_attn_head_major_f16(
    pool: &CpuPool,
    q: &[f32],
    k_heads: &[u16],
    v_heads: &[u16],
    head_cap: usize,
    n_q: usize,
    past_len: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    out: &mut [f32],
) {
    assert!(n_kv_heads > 0 && n_heads.is_multiple_of(n_kv_heads));
    let q_stride = n_heads * head_dim;
    let total_len = past_len + n_q;
    let head_mat = head_cap * head_dim;
    assert!(head_cap >= total_len);
    assert!(q.len() >= n_q * q_stride && out.len() >= n_q * q_stride);
    assert!(k_heads.len() >= n_kv_heads * head_mat && v_heads.len() >= n_kv_heads * head_mat);
    if n_q == 0 || n_heads == 0 || head_dim == 0 {
        return;
    }

    #[cfg(target_arch = "x86_64")]
    let use_avx2_f16c = is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
        && is_x86_feature_detected!("f16c");
    #[cfg(target_arch = "aarch64")]
    let use_neon = std::arch::is_aarch64_feature_detected!("neon");

    let group = n_heads / n_kv_heads;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let q_ptr = SendConstPtr(q.as_ptr());
    let k_ptr = SendConstPtr(k_heads.as_ptr());
    let v_ptr = SendConstPtr(v_heads.as_ptr());
    let out_ptr = SendMutPtr(out.as_mut_ptr());

    pool.parallel_for(n_heads, 1, |h0, h1| {
        let mut stack_scores = [0.0f32; 512];
        let mut heap_scores = Vec::new();
        let scores = if total_len <= 512 {
            &mut stack_scores[..total_len]
        } else {
            heap_scores.resize(total_len, 0.0f32);
            &mut heap_scores[..total_len]
        };
        for h in h0..h1 {
            let kvh = h / group;
            let q_off = h * head_dim;
            let kb = unsafe { k_ptr.as_ptr().add(kvh * head_mat) };
            let vb = unsafe { v_ptr.as_ptr().add(kvh * head_mat) };
            for qi in 0..n_q {
                let attend_len = past_len + qi + 1;
                let qp = unsafe { q_ptr.as_ptr().add(qi * q_stride + q_off) };
                let op = unsafe { out_ptr.as_ptr().add(qi * q_stride + q_off) };
                #[cfg(target_arch = "aarch64")]
                if use_neon {
                    unsafe {
                        crate::neon_ops::attn_row_f16_kv_neon(
                            qp,
                            kb,
                            vb,
                            attend_len,
                            head_dim,
                            scale,
                            op,
                            scores.as_mut_ptr(),
                        );
                    }
                    continue;
                }
                #[cfg(target_arch = "x86_64")]
                if use_avx2_f16c {
                    unsafe {
                        attn_row_f16_kv_avx2(
                            qp,
                            kb,
                            vb,
                            attend_len,
                            head_dim,
                            scale,
                            op,
                            scores.as_mut_ptr(),
                        );
                    }
                    continue;
                }
                unsafe {
                    attn_row_f16_kv_scalar(qp, kb, vb, attend_len, head_dim, scale, op, scores);
                }
            }
        }
    });
}

/// Decoder cross-attention over head-major contiguous FP16 encoder KV caches.
/// `q`, `out`: `[n_q, n_heads, head_dim]`,
/// `k_heads`, `v_heads`: `[n_heads, head_cap, head_dim]`, attending `0..t_valid`.
#[allow(clippy::too_many_arguments)]
pub fn decoder_cross_attn_head_major_f16(
    pool: &CpuPool,
    q: &[f32],
    k_heads: &[u16],
    v_heads: &[u16],
    head_cap: usize,
    n_q: usize,
    t_valid: usize,
    n_heads: usize,
    head_dim: usize,
    out: &mut [f32],
) {
    let row_stride = n_heads * head_dim;
    let head_mat = head_cap * head_dim;
    assert!(head_cap >= t_valid);
    assert!(q.len() >= n_q * row_stride && out.len() >= n_q * row_stride);
    assert!(k_heads.len() >= n_heads * head_mat && v_heads.len() >= n_heads * head_mat);
    if n_q == 0 || n_heads == 0 || head_dim == 0 {
        return;
    }
    if t_valid == 0 {
        out[..n_q * row_stride].fill(0.0);
        return;
    }

    #[cfg(target_arch = "x86_64")]
    let use_avx2_f16c = is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
        && is_x86_feature_detected!("f16c");
    #[cfg(target_arch = "aarch64")]
    let use_neon = std::arch::is_aarch64_feature_detected!("neon");

    let scale = 1.0 / (head_dim as f32).sqrt();
    let q_ptr = SendConstPtr(q.as_ptr());
    let k_ptr = SendConstPtr(k_heads.as_ptr());
    let v_ptr = SendConstPtr(v_heads.as_ptr());
    let out_ptr = SendMutPtr(out.as_mut_ptr());

    pool.parallel_for(n_heads, 1, |h0, h1| {
        let mut stack_scores = [0.0f32; 512];
        let mut heap_scores = Vec::new();
        let scores = if t_valid <= 512 {
            &mut stack_scores[..t_valid]
        } else {
            heap_scores.resize(t_valid, 0.0f32);
            &mut heap_scores[..t_valid]
        };
        for h in h0..h1 {
            let h_off = h * head_dim;
            let kb = unsafe { k_ptr.as_ptr().add(h * head_mat) };
            let vb = unsafe { v_ptr.as_ptr().add(h * head_mat) };
            for qi in 0..n_q {
                let qp = unsafe { q_ptr.as_ptr().add(qi * row_stride + h_off) };
                let op = unsafe { out_ptr.as_ptr().add(qi * row_stride + h_off) };
                #[cfg(target_arch = "aarch64")]
                if use_neon {
                    unsafe {
                        crate::neon_ops::attn_row_f16_kv_neon(
                            qp,
                            kb,
                            vb,
                            t_valid,
                            head_dim,
                            scale,
                            op,
                            scores.as_mut_ptr(),
                        );
                    }
                    continue;
                }
                #[cfg(target_arch = "x86_64")]
                if use_avx2_f16c {
                    unsafe {
                        attn_row_f16_kv_avx2(
                            qp,
                            kb,
                            vb,
                            t_valid,
                            head_dim,
                            scale,
                            op,
                            scores.as_mut_ptr(),
                        );
                    }
                    continue;
                }
                unsafe {
                    attn_row_f16_kv_scalar(qp, kb, vb, t_valid, head_dim, scale, op, scores);
                }
            }
        }
    });
}

/// Causal decoder self-attention with GQA over head-major contiguous FP32 KV caches.
/// `q`, `out`: `[n_q, n_heads, head_dim]`,
/// `k_heads`, `v_heads`: `[n_kv_heads, head_cap, head_dim]`.
#[allow(clippy::too_many_arguments)]
pub fn decoder_self_attn_head_major_f32(
    pool: &CpuPool,
    q: &[f32],
    k_heads: &[f32],
    v_heads: &[f32],
    head_cap: usize,
    n_q: usize,
    past_len: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    out: &mut [f32],
) {
    assert!(n_kv_heads > 0 && n_heads.is_multiple_of(n_kv_heads));
    let q_stride = n_heads * head_dim;
    let total_len = past_len + n_q;
    let head_mat = head_cap * head_dim;
    assert!(head_cap >= total_len);
    assert!(q.len() >= n_q * q_stride && out.len() >= n_q * q_stride);
    assert!(k_heads.len() >= n_kv_heads * head_mat && v_heads.len() >= n_kv_heads * head_mat);
    if n_q == 0 || n_heads == 0 || head_dim == 0 {
        return;
    }

    #[cfg(target_arch = "x86_64")]
    let use_avx2_fma = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    #[cfg(target_arch = "aarch64")]
    let use_neon = std::arch::is_aarch64_feature_detected!("neon");

    let group = n_heads / n_kv_heads;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let q_ptr = SendConstPtr(q.as_ptr());
    let k_ptr = SendConstPtr(k_heads.as_ptr());
    let v_ptr = SendConstPtr(v_heads.as_ptr());
    let out_ptr = SendMutPtr(out.as_mut_ptr());

    pool.parallel_for(n_heads, 1, |h0, h1| {
        let mut stack_scores = [0.0f32; 512];
        let mut heap_scores = Vec::new();
        let scores = if total_len <= 512 {
            &mut stack_scores[..total_len]
        } else {
            heap_scores.resize(total_len, 0.0f32);
            &mut heap_scores[..total_len]
        };
        for h in h0..h1 {
            let kvh = h / group;
            let q_off = h * head_dim;
            let kb = unsafe { k_ptr.as_ptr().add(kvh * head_mat) };
            let vb = unsafe { v_ptr.as_ptr().add(kvh * head_mat) };
            for qi in 0..n_q {
                let attend_len = past_len + qi + 1;
                let qp = unsafe { q_ptr.as_ptr().add(qi * q_stride + q_off) };
                let op = unsafe { out_ptr.as_ptr().add(qi * q_stride + q_off) };
                #[cfg(target_arch = "aarch64")]
                if use_neon {
                    unsafe {
                        crate::neon_ops::attn_row_neon(
                            qp,
                            kb,
                            vb,
                            head_dim,
                            attend_len,
                            head_dim,
                            scale,
                            op,
                            scores.as_mut_ptr(),
                        );
                    }
                    continue;
                }
                #[cfg(target_arch = "x86_64")]
                if use_avx2_fma {
                    unsafe {
                        attn_row_avx2(
                            qp,
                            kb,
                            vb,
                            head_dim,
                            attend_len,
                            head_dim,
                            scale,
                            op,
                            scores.as_mut_ptr(),
                        );
                    }
                    continue;
                }
                let s = &mut scores[..attend_len];
                for (ki, slot) in s.iter_mut().enumerate() {
                    let krow = unsafe { std::slice::from_raw_parts(kb.add(ki * head_dim), head_dim) };
                    let qrow = unsafe { std::slice::from_raw_parts(qp, head_dim) };
                    *slot = dot_f32_scalar(qrow, krow) * scale;
                }
                softmax_inplace(s);
                unsafe { std::slice::from_raw_parts_mut(op, head_dim).fill(0.0) };
                for (ki, &w) in s.iter().enumerate() {
                    let vp = unsafe { vb.add(ki * head_dim) };
                    for d in 0..head_dim {
                        unsafe { *op.add(d) += *vp.add(d) * w };
                    }
                }
            }
        }
    });
}

/// Decoder cross-attention over head-major contiguous FP32 encoder KV caches.
/// `q`, `out`: `[n_q, n_heads, head_dim]`,
/// `k_heads`, `v_heads`: `[n_heads, head_cap, head_dim]`, attending `0..t_valid`.
#[allow(clippy::too_many_arguments)]
pub fn decoder_cross_attn_head_major_f32(
    pool: &CpuPool,
    q: &[f32],
    k_heads: &[f32],
    v_heads: &[f32],
    head_cap: usize,
    n_q: usize,
    t_valid: usize,
    n_heads: usize,
    head_dim: usize,
    out: &mut [f32],
) {
    let row_stride = n_heads * head_dim;
    let head_mat = head_cap * head_dim;
    assert!(head_cap >= t_valid);
    assert!(q.len() >= n_q * row_stride && out.len() >= n_q * row_stride);
    assert!(k_heads.len() >= n_heads * head_mat && v_heads.len() >= n_heads * head_mat);
    if n_q == 0 || n_heads == 0 || head_dim == 0 {
        return;
    }
    if t_valid == 0 {
        out[..n_q * row_stride].fill(0.0);
        return;
    }

    #[cfg(target_arch = "x86_64")]
    let use_avx2_fma = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    #[cfg(target_arch = "aarch64")]
    let use_neon = std::arch::is_aarch64_feature_detected!("neon");

    let scale = 1.0 / (head_dim as f32).sqrt();
    let q_ptr = SendConstPtr(q.as_ptr());
    let k_ptr = SendConstPtr(k_heads.as_ptr());
    let v_ptr = SendConstPtr(v_heads.as_ptr());
    let out_ptr = SendMutPtr(out.as_mut_ptr());

    pool.parallel_for(n_heads, 1, |h0, h1| {
        let mut stack_scores = [0.0f32; 512];
        let mut heap_scores = Vec::new();
        let scores = if t_valid <= 512 {
            &mut stack_scores[..t_valid]
        } else {
            heap_scores.resize(t_valid, 0.0f32);
            &mut heap_scores[..t_valid]
        };
        for h in h0..h1 {
            let h_off = h * head_dim;
            let kb = unsafe { k_ptr.as_ptr().add(h * head_mat) };
            let vb = unsafe { v_ptr.as_ptr().add(h * head_mat) };
            for qi in 0..n_q {
                let qp = unsafe { q_ptr.as_ptr().add(qi * row_stride + h_off) };
                let op = unsafe { out_ptr.as_ptr().add(qi * row_stride + h_off) };
                #[cfg(target_arch = "aarch64")]
                if use_neon {
                    unsafe {
                        crate::neon_ops::attn_row_neon(
                            qp,
                            kb,
                            vb,
                            head_dim,
                            t_valid,
                            head_dim,
                            scale,
                            op,
                            scores.as_mut_ptr(),
                        );
                    }
                    continue;
                }
                #[cfg(target_arch = "x86_64")]
                if use_avx2_fma {
                    unsafe {
                        attn_row_avx2(
                            qp,
                            kb,
                            vb,
                            head_dim,
                            t_valid,
                            head_dim,
                            scale,
                            op,
                            scores.as_mut_ptr(),
                        );
                    }
                    continue;
                }
                let s = &mut scores[..t_valid];
                for (ki, slot) in s.iter_mut().enumerate() {
                    let krow = unsafe { std::slice::from_raw_parts(kb.add(ki * head_dim), head_dim) };
                    let qrow = unsafe { std::slice::from_raw_parts(qp, head_dim) };
                    *slot = dot_f32_scalar(qrow, krow) * scale;
                }
                softmax_inplace(s);
                unsafe { std::slice::from_raw_parts_mut(op, head_dim).fill(0.0) };
                for (ki, &w) in s.iter().enumerate() {
                    let vp = unsafe { vb.add(ki * head_dim) };
                    for d in 0..head_dim {
                        unsafe { *op.add(d) += *vp.add(d) * w };
                    }
                }
            }
        }
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn rel_pos_mhsa_block_avx2(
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
    qu: *mut f32,
    qv: *mut f32,
    pos_scores: *mut f32,
    scores: *mut f32,
) {
    use std::arch::x86_64::*;
    for qi in q0..q1 {
        let q_row = unsafe { q_base.add(qi * q_stride) };
        let op = unsafe { out_base.add(qi * out_stride) };
        let mut c = 0usize;
        while c + 8 <= head_dim {
            let qr = unsafe { _mm256_loadu_ps(q_row.add(c)) };
            let ur = unsafe { _mm256_loadu_ps(u_row.add(c)) };
            let pvr = unsafe { _mm256_loadu_ps(pv_row.add(c)) };
            unsafe {
                _mm256_storeu_ps(qu.add(c), _mm256_add_ps(qr, ur));
                _mm256_storeu_ps(qv.add(c), _mm256_add_ps(qr, pvr));
            }
            c += 8;
        }
        while c < head_dim {
            unsafe {
                let qs = *q_row.add(c);
                *qu.add(c) = qs + *u_row.add(c);
                *qv.add(c) = qs + *pv_row.add(c);
            }
            c += 1;
        }

        let (k_start, k_end) = match local_window {
            Some((w_left, w_right)) => (qi.saturating_sub(w_left), (qi + w_right + 1).min(tv)),
            None => (0, tv),
        };
        if k_start >= k_end {
            for d in 0..head_dim {
                unsafe { *op.add(d) = 0.0 };
            }
            continue;
        }

        let mut max_v = f32::NEG_INFINITY;
        let active_len = k_end - k_start;
        if let Some((w_left, _w_right)) = local_window {
            for ki in k_start..k_end {
                let pi = w_left + ki - qi;
                let content = unsafe { dot_f32_avx2(qu, k_contig.add(ki * head_dim), head_dim) };
                let pos_s = if pi < pos_len {
                    unsafe { dot_f32_avx2(qv, p_contig.add(pi * head_dim), head_dim) }
                } else {
                    0.0
                };
                let sc = (content + pos_s) * scale;
                unsafe { *scores.add(ki - k_start) = sc };
                if sc > max_v {
                    max_v = sc;
                }
            }
        } else {
            let p_base = t_enc.saturating_sub(1);
            let p_lo = p_base.saturating_sub(qi);
            let p_hi = (p_base + tv.saturating_sub(1))
                .saturating_sub(qi)
                .saturating_add(1)
                .min(pos_len);
            for pi in p_lo..p_hi {
                unsafe {
                    *pos_scores.add(pi) = dot_f32_avx2(qv, p_contig.add(pi * head_dim), head_dim);
                }
            }
            for ki in 0..tv {
                let content = unsafe { dot_f32_avx2(qu, k_contig.add(ki * head_dim), head_dim) };
                let pi = (p_base + ki).wrapping_sub(qi);
                let pos_s = if pi < pos_len {
                    unsafe { *pos_scores.add(pi) }
                } else {
                    0.0
                };
                let sc = (content + pos_s) * scale;
                unsafe { *scores.add(ki) = sc };
                if sc > max_v {
                    max_v = sc;
                }
            }
        }

        unsafe { softmax_with_max_avx2(scores, active_len, max_v) };

        let mut d = 0usize;
        while d + 8 <= head_dim {
            unsafe { _mm256_storeu_ps(op.add(d), _mm256_setzero_ps()) };
            d += 8;
        }
        while d < head_dim {
            unsafe { *op.add(d) = 0.0 };
            d += 1;
        }
        for ki in k_start..k_end {
            let w = unsafe { *scores.add(ki - k_start) };
            if w == 0.0 {
                continue;
            }
            unsafe { axpy_f32_avx2(op, v_contig.add(ki * head_dim), w, head_dim) };
        }
    }
}

/// Parallel relative-position multi-head self-attention (Parakeet Conformer).
/// Packs `k[0..tv]`, `v[0..tv]`, and `p[0..pos_len]` head-major in parallel and
/// partitions `(head, q_block)` with `Q_BLOCK = 32`.
/// Matches `parakeet/encoder.rs::run_rel_pos_mhsa` exactly for both full
/// (`local_window == None`) and local-window (`Some((w_left, w_right))`) attention.
#[allow(clippy::too_many_arguments)]
pub fn rel_pos_mhsa_par(
    pool: &CpuPool,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    p: &[f32],
    pos_u: &[f32],
    pos_v: &[f32],
    t_enc: usize,
    t_valid: usize,
    pos_len: usize,
    n_heads: usize,
    head_dim: usize,
    local_window: Option<(usize, usize)>,
    out: &mut [f32],
) {
    let d_model = n_heads * head_dim;
    assert!(q.len() >= t_enc * d_model && out.len() >= t_enc * d_model);
    assert!(k.len() >= t_enc * d_model && v.len() >= t_enc * d_model);
    assert!(p.len() >= pos_len * d_model);
    assert!(pos_u.len() >= d_model && pos_v.len() >= d_model);
    if t_enc == 0 || n_heads == 0 || head_dim == 0 {
        return;
    }
    let tv = t_valid.min(t_enc);
    if tv == 0 {
        out[..t_enc * d_model].fill(0.0);
        return;
    }

    let kv_mat = tv * head_dim;
    let p_mat = pos_len * head_dim;
    let total_kv = n_heads * kv_mat;
    let total_p = n_heads * p_mat;
    let mut k_packed = Vec::<f32>::with_capacity(total_kv);
    let mut v_packed = Vec::<f32>::with_capacity(total_kv);
    let mut p_packed = Vec::<f32>::with_capacity(total_p);

    let k_src = SendConstPtr(k.as_ptr());
    let v_src = SendConstPtr(v.as_ptr());
    let p_src = SendConstPtr(p.as_ptr());
    let k_dst = SendMutPtr(k_packed.as_mut_ptr());
    let v_dst = SendMutPtr(v_packed.as_mut_ptr());
    let p_dst = SendMutPtr(p_packed.as_mut_ptr());

    pool.parallel_for(n_heads, 1, |h0, h1| {
        for h in h0..h1 {
            let h_off = h * head_dim;
            let kv_base = h * kv_mat;
            for ki in 0..tv {
                let src_off = ki * d_model + h_off;
                let dst_off = kv_base + ki * head_dim;
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        k_src.as_ptr().add(src_off),
                        k_dst.as_ptr().add(dst_off),
                        head_dim,
                    );
                    std::ptr::copy_nonoverlapping(
                        v_src.as_ptr().add(src_off),
                        v_dst.as_ptr().add(dst_off),
                        head_dim,
                    );
                }
            }
            let p_base = h * p_mat;
            for pi in 0..pos_len {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        p_src.as_ptr().add(pi * d_model + h_off),
                        p_dst.as_ptr().add(p_base + pi * head_dim),
                        head_dim,
                    );
                }
            }
        }
    });
    unsafe {
        k_packed.set_len(total_kv);
        v_packed.set_len(total_kv);
        p_packed.set_len(total_p);
    }

    #[cfg(target_arch = "x86_64")]
    let use_avx2_fma = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    #[cfg(target_arch = "aarch64")]
    let use_neon = std::arch::is_aarch64_feature_detected!("neon");

    const Q_BLOCK: usize = 32;
    let n_q_blocks = t_enc.div_ceil(Q_BLOCK);
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    let q_ptr = SendConstPtr(q.as_ptr());
    let kp_ptr = SendConstPtr(k_packed.as_ptr());
    let vp_ptr = SendConstPtr(v_packed.as_ptr());
    let pp_ptr = SendConstPtr(p_packed.as_ptr());
    let u_ptr = SendConstPtr(pos_u.as_ptr());
    let pv_ptr = SendConstPtr(pos_v.as_ptr());
    let out_ptr = SendMutPtr(out.as_mut_ptr());

    pool.parallel_for(n_heads * n_q_blocks, 1, |t0, t1| {
        #[cfg(target_arch = "aarch64")]
        if use_neon {
            let mut scratch = vec![0.0f32; 4 * tv + 4 * pos_len];
            for idx in t0..t1 {
                let h = idx / n_q_blocks;
                let qb = idx % n_q_blocks;
                let q0 = qb * Q_BLOCK;
                let q1 = (q0 + Q_BLOCK).min(t_enc);
                let h_off = h * head_dim;
                unsafe {
                    crate::neon_ops::rel_pos_mhsa_block_neon(
                        q_ptr.as_ptr().add(h_off),
                        d_model,
                        kp_ptr.as_ptr().add(h * kv_mat),
                        vp_ptr.as_ptr().add(h * kv_mat),
                        pp_ptr.as_ptr().add(h * p_mat),
                        u_ptr.as_ptr().add(h_off),
                        pv_ptr.as_ptr().add(h_off),
                        t_enc,
                        tv,
                        pos_len,
                        q0,
                        q1,
                        head_dim,
                        scale,
                        local_window,
                        out_ptr.as_ptr().add(h_off),
                        d_model,
                        &mut scratch,
                    );
                }
            }
            return;
        }

        let mut qu = vec![0.0f32; head_dim];
        let mut qv = vec![0.0f32; head_dim];
        let mut pos_scores = vec![0.0f32; pos_len];
        let mut scores = vec![0.0f32; tv];

        for idx in t0..t1 {
            let h = idx / n_q_blocks;
            let qb = idx % n_q_blocks;
            let q0 = qb * Q_BLOCK;
            let q1 = (q0 + Q_BLOCK).min(t_enc);
            let h_off = h * head_dim;

            #[cfg(target_arch = "x86_64")]
            if use_avx2_fma {
                unsafe {
                    rel_pos_mhsa_block_avx2(
                        q_ptr.as_ptr().add(h_off),
                        d_model,
                        kp_ptr.as_ptr().add(h * kv_mat),
                        vp_ptr.as_ptr().add(h * kv_mat),
                        pp_ptr.as_ptr().add(h * p_mat),
                        u_ptr.as_ptr().add(h_off),
                        pv_ptr.as_ptr().add(h_off),
                        t_enc,
                        tv,
                        pos_len,
                        q0,
                        q1,
                        head_dim,
                        scale,
                        local_window,
                        out_ptr.as_ptr().add(h_off),
                        d_model,
                        qu.as_mut_ptr(),
                        qv.as_mut_ptr(),
                        pos_scores.as_mut_ptr(),
                        scores.as_mut_ptr(),
                    );
                }
                continue;
            }

            let u_row = unsafe { std::slice::from_raw_parts(u_ptr.as_ptr().add(h_off), head_dim) };
            let pv_row = unsafe { std::slice::from_raw_parts(pv_ptr.as_ptr().add(h_off), head_dim) };
            let kb = unsafe { kp_ptr.as_ptr().add(h * kv_mat) };
            let vb = unsafe { vp_ptr.as_ptr().add(h * kv_mat) };
            let pb = unsafe { pp_ptr.as_ptr().add(h * p_mat) };

            for qi in q0..q1 {
                let q_row = unsafe {
                    std::slice::from_raw_parts(q_ptr.as_ptr().add(qi * d_model + h_off), head_dim)
                };
                for c in 0..head_dim {
                    qu[c] = q_row[c] + u_row[c];
                    qv[c] = q_row[c] + pv_row[c];
                }
                let (k_start, k_end) = match local_window {
                    Some((w_left, w_right)) => (qi.saturating_sub(w_left), (qi + w_right + 1).min(tv)),
                    None => (0, tv),
                };
                let out_row = unsafe {
                    std::slice::from_raw_parts_mut(out_ptr.as_ptr().add(qi * d_model + h_off), head_dim)
                };
                if k_start >= k_end {
                    out_row.fill(0.0);
                    continue;
                }
                let active = &mut scores[..k_end - k_start];
                if let Some((w_left, _w_right)) = local_window {
                    for ki in k_start..k_end {
                        let pi = w_left + ki - qi;
                        let k_row = unsafe { std::slice::from_raw_parts(kb.add(ki * head_dim), head_dim) };
                        let content = dot_f32_scalar(&qu, k_row);
                        let pos_s = if pi < pos_len {
                            let p_row =
                                unsafe { std::slice::from_raw_parts(pb.add(pi * head_dim), head_dim) };
                            dot_f32_scalar(&qv, p_row)
                        } else {
                            0.0
                        };
                        active[ki - k_start] = (content + pos_s) * scale;
                    }
                } else {
                    let p_base = t_enc.saturating_sub(1);
                    let p_lo = p_base.saturating_sub(qi);
                    let p_hi = (p_base + tv.saturating_sub(1))
                        .saturating_sub(qi)
                        .saturating_add(1)
                        .min(pos_len);
                    for (pi, slot) in pos_scores.iter_mut().enumerate().take(p_hi).skip(p_lo) {
                        let p_row =
                            unsafe { std::slice::from_raw_parts(pb.add(pi * head_dim), head_dim) };
                        *slot = dot_f32_scalar(&qv, p_row);
                    }
                    for ki in 0..tv {
                        let k_row = unsafe { std::slice::from_raw_parts(kb.add(ki * head_dim), head_dim) };
                        let content = dot_f32_scalar(&qu, k_row);
                        let pi = (p_base + ki).wrapping_sub(qi);
                        let pos_s = if pi < pos_len { pos_scores[pi] } else { 0.0 };
                        active[ki] = (content + pos_s) * scale;
                    }
                }
                softmax_inplace(active);
                out_row.fill(0.0);
                for (off, &w) in active.iter().enumerate() {
                    if w == 0.0 {
                        continue;
                    }
                    let v_row = unsafe {
                        std::slice::from_raw_parts(vb.add((k_start + off) * head_dim), head_dim)
                    };
                    for d in 0..head_dim {
                        out_row[d] += v_row[d] * w;
                    }
                }
            }
        }
    });
}

// ============================================================================
// Tests & Microbenchmarks
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use roar_core::gguf::quant::{dequantize_q8_0, quantize_q8_0};
    use std::time::Instant;

    struct Rng(u64);
    impl Rng {
        fn new(seed: u64) -> Self {
            Self(seed)
        }
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn f32(&mut self, lo: f32, hi: f32) -> f32 {
            let u = (self.next_u64() >> 40) as f32 / ((1u64 << 24) as f32);
            lo + (hi - lo) * u
        }
    }

    fn bf16_from_f32(x: f32) -> u16 {
        (x.to_bits() >> 16) as u16
    }

    #[test]
    fn test_quantize_matrix_avx2_matches_scalar() {
        let mut rng = Rng::new(0x1234_5678);
        let pool = CpuPool::new(4);
        for &(m, k) in &[(1, 32), (3, 96), (17, 768)] {
            let x: Vec<f32> = (0..m * k).map(|_| rng.f32(-3.0, 3.0)).collect();
            let mut qm = QuantizedMatrix::new();
            quantize_matrix_q8_0(&pool, &x, m, k, &mut qm);

            let nb = k / 32;
            let mut ref_scales = vec![0.0f32; m * nb];
            let mut ref_qs = vec![0i8; m * k];
            for r in 0..m {
                quantize_row_q8_0_scalar(
                    &x[r * k..(r + 1) * k],
                    &mut ref_scales[r * nb..(r + 1) * nb],
                    &mut ref_qs[r * k..(r + 1) * k],
                );
            }

            for i in 0..m * nb {
                assert!(
                    (qm.scales[i] - ref_scales[i]).abs() < 1e-6,
                    "scale mismatch at {i}: {} vs {}",
                    qm.scales[i],
                    ref_scales[i]
                );
            }
            for i in 0..m * k {
                // Allow ±1 only on exact half-way rounding ties between round() and roundeven.
                assert!(
                    (i32::from(qm.qs[i]) - i32::from(ref_qs[i])).abs() <= 1,
                    "q mismatch at {i}: {} vs {}",
                    qm.qs[i],
                    ref_qs[i]
                );
            }
        }
    }

    #[test]
    fn test_linear_q8_0_matches_scalar_and_f32_ref() {
        let mut rng = Rng::new(0xDEAD_BEEF);
        let pool = CpuPool::new(4);

        let shapes = [
            (1, 32, 1),
            (1, 32, 4),
            (1, 32, 7),
            (3, 32, 7),
            (4, 768, 7),
            (17, 768, 19),
            (1, 1280, 13),
            (138, 768, 64),
        ];

        for &(m, k, n) in &shapes {
            let nb = k / 32;
            let row_bytes = nb * 34;
            let x: Vec<f32> = (0..m * k).map(|_| rng.f32(-1.0, 1.0)).collect();
            let w_f32: Vec<f32> = (0..n * k).map(|_| rng.f32(-0.5, 0.5)).collect();
            let bias: Vec<f32> = (0..n).map(|_| rng.f32(-0.2, 0.2)).collect();
            let mut w_q8 = vec![0u8; n * row_bytes];
            for ni in 0..n {
                quantize_q8_0(
                    &w_f32[ni * k..(ni + 1) * k],
                    &mut w_q8[ni * row_bytes..(ni + 1) * row_bytes],
                )
                .unwrap();
            }

            // Test prequantized path against exact scalar Q8_0 x Q8_0 reference.
            let mut xq = QuantizedMatrix::new();
            quantize_matrix_q8_0(&pool, &x, m, k, &mut xq);
            let mut out = vec![0.0f32; m * n];
            linear_q8_0_prequant(&pool, &xq, &w_q8, Some(&bias), n, &mut out);

            let mut max_q8_diff = 0.0f32;
            for mi in 0..m {
                for ni in 0..n {
                    let ref_v = dot_q8_0_q8_0_scalar(
                        &xq.scales[mi * nb..(mi + 1) * nb],
                        &xq.qs[mi * k..(mi + 1) * k],
                        &w_q8[ni * row_bytes..(ni + 1) * row_bytes],
                        nb,
                    ) + bias[ni];
                    let d = (out[mi * n + ni] - ref_v).abs();
                    if d > max_q8_diff {
                        max_q8_diff = d;
                    }
                }
            }
            assert!(
                max_q8_diff < 1e-4,
                "shape ({m},{k},{n}) max Q8 scalar diff = {max_q8_diff}"
            );

            // Also test linear_q8_0 vs f32-dequantized weight reference.
            if m * n * k <= 17 * 768 * 19 {
                let mut w_deq = vec![0.0f32; n * k];
                for ni in 0..n {
                    dequantize_q8_0(
                        &w_q8[ni * row_bytes..(ni + 1) * row_bytes],
                        &mut w_deq[ni * k..(ni + 1) * k],
                    )
                    .unwrap();
                }
                let mut out2 = vec![0.0f32; m * n];
                linear_q8_0(&pool, &x, &w_q8, Some(&bias), m, k, n, &mut out2);
                let mut max_deq_diff = 0.0f32;
                let mut max_mag = 1.0f32;
                for mi in 0..m {
                    for ni in 0..n {
                        let ref_v = dot_f32_scalar(&x[mi * k..(mi + 1) * k], &w_deq[ni * k..(ni + 1) * k])
                            + bias[ni];
                        max_mag = max_mag.max(ref_v.abs());
                        let d = (out2[mi * n + ni] - ref_v).abs();
                        if d > max_deq_diff {
                            max_deq_diff = d;
                        }
                    }
                }
                assert!(
                    max_deq_diff < 0.05 * max_mag,
                    "shape ({m},{k},{n}) max deq diff = {max_deq_diff} (max_mag={max_mag})"
                );
            }
        }
    }

    #[test]
    fn test_linear_q8_0_handles_neg128_weights() {
        let pool = CpuPool::new(2);
        let m = 5;
        let k = 64;
        let n = 6;
        let nb = k / 32;
        let row_bytes = nb * 34;

        let mut rng = Rng::new(0xCAFE_BABE);
        let x: Vec<f32> = (0..m * k).map(|_| rng.f32(-2.0, 2.0)).collect();
        let mut w_q8 = vec![0u8; n * row_bytes];
        for ni in 0..n {
            for b in 0..nb {
                let off = ni * row_bytes + b * 34;
                let d_bits = f32_to_f16(0.125).to_le_bytes();
                w_q8[off] = d_bits[0];
                w_q8[off + 1] = d_bits[1];
                for i in 0..32 {
                    // Sprinkle -128 weights throughout to verify exactness.
                    let q: i8 = if (ni + b + i) % 3 == 0 {
                        -128
                    } else {
                        ((i as i32 * 7 + ni as i32 * 13) % 255 - 127) as i8
                    };
                    w_q8[off + 2 + i] = q as u8;
                }
            }
        }

        let mut xq = QuantizedMatrix::new();
        quantize_matrix_q8_0(&pool, &x, m, k, &mut xq);
        let mut out = vec![0.0f32; m * n];
        linear_q8_0_prequant(&pool, &xq, &w_q8, None, n, &mut out);

        for mi in 0..m {
            for ni in 0..n {
                let ref_v = dot_q8_0_q8_0_scalar(
                    &xq.scales[mi * nb..(mi + 1) * nb],
                    &xq.qs[mi * k..(mi + 1) * k],
                    &w_q8[ni * row_bytes..(ni + 1) * row_bytes],
                    nb,
                );
                let d = (out[mi * n + ni] - ref_v).abs();
                assert!(d < 1e-4, "neg128 mismatch at ({mi},{ni}): {} vs {}", out[mi * n + ni], ref_v);
            }
        }
    }

    #[test]
    fn test_linear_f32_f16_bf16_and_embeddings() {
        let mut rng = Rng::new(0x9999_1111);
        let pool = CpuPool::new(4);
        let (m, k, n) = (7, 53, 11);
        let x: Vec<f32> = (0..m * k).map(|_| rng.f32(-1.0, 1.0)).collect();
        let w: Vec<f32> = (0..n * k).map(|_| rng.f32(-1.0, 1.0)).collect();
        let b: Vec<f32> = (0..n).map(|_| rng.f32(-0.5, 0.5)).collect();

        let mut out_f32 = vec![0.0f32; m * n];
        linear_f32(&pool, &x, &w, Some(&b), m, k, n, &mut out_f32);
        for mi in 0..m {
            for ni in 0..n {
                let ref_v = dot_f32_scalar(&x[mi * k..(mi + 1) * k], &w[ni * k..(ni + 1) * k]) + b[ni];
                assert!((out_f32[mi * n + ni] - ref_v).abs() < 1e-4);
            }
        }

        let w_f16: Vec<u16> = w.iter().map(|&v| f32_to_f16(v)).collect();
        let mut out_f16 = vec![0.0f32; m * n];
        linear_f16(&pool, &x, &w_f16, Some(&b), m, k, n, &mut out_f16);
        for mi in 0..m {
            for ni in 0..n {
                let mut ref_v = b[ni];
                for i in 0..k {
                    ref_v += x[mi * k + i] * f16_to_f32(w_f16[ni * k + i]);
                }
                assert!((out_f16[mi * n + ni] - ref_v).abs() < 1e-5);
            }
        }

        let w_bf16: Vec<u16> = w.iter().map(|&v| bf16_from_f32(v)).collect();
        let mut out_bf16 = vec![0.0f32; m * n];
        linear_bf16(&pool, &x, &w_bf16, Some(&b), m, k, n, &mut out_bf16);
        for mi in 0..m {
            for ni in 0..n {
                let mut ref_v = b[ni];
                for i in 0..k {
                    ref_v += x[mi * k + i] * bf16_to_f32(w_bf16[ni * k + i]);
                }
                assert!((out_bf16[mi * n + ni] - ref_v).abs() < 1e-5);
            }
        }

        // Embeddings
        let dim = 64;
        let row_bytes = (dim / 32) * 34;
        let ew: Vec<f32> = (0..5 * dim).map(|_| rng.f32(-1.0, 1.0)).collect();
        let mut eq = vec![0u8; 5 * row_bytes];
        for r in 0..5 {
            quantize_q8_0(&ew[r * dim..(r + 1) * dim], &mut eq[r * row_bytes..(r + 1) * row_bytes]).unwrap();
        }
        let mut out_e = vec![0.0f32; dim];
        let mut ref_e = vec![0.0f32; dim];
        embed_lookup_q8_0(&eq, 3, dim, &mut out_e);
        dequantize_q8_0(&eq[3 * row_bytes..4 * row_bytes], &mut ref_e).unwrap();
        assert_eq!(out_e, ref_e);
        embed_lookup_f32(&ew, 2, dim, &mut out_e);
        assert_eq!(&out_e[..], &ew[2 * dim..3 * dim]);
    }

    #[test]
    fn test_linear_q8_0_and_f32_shapes_and_bias_variants() {
        let mut rng = Rng::new(0x0123_4567_89AB_CDEF);
        let pool = CpuPool::new(4);

        let q8_shapes = [
            (1, 32, 1),
            (1, 64, 5),
            (1, 640, 13),
            (2, 64, 4),
            (2, 640, 13),
            (3, 96, 9),
            (5, 128, 15),
        ];
        for &(m, k, n) in &q8_shapes {
            let nb = k / 32;
            let row_bytes = nb * 34;
            let x: Vec<f32> = (0..m * k).map(|_| rng.f32(-1.5, 1.5)).collect();
            let w_f32: Vec<f32> = (0..n * k).map(|_| rng.f32(-0.5, 0.5)).collect();
            let bias: Vec<f32> = (0..n).map(|_| rng.f32(-0.3, 0.3)).collect();
            let mut w_q8 = vec![0u8; n * row_bytes];
            for ni in 0..n {
                quantize_q8_0(
                    &w_f32[ni * k..(ni + 1) * k],
                    &mut w_q8[ni * row_bytes..(ni + 1) * row_bytes],
                )
                .unwrap();
            }
            let mut xq = QuantizedMatrix::new();
            quantize_matrix_q8_0(&pool, &x, m, k, &mut xq);

            for with_bias in [false, true] {
                let b_opt = if with_bias { Some(bias.as_slice()) } else { None };
                let mut out = vec![0.0f32; m * n];
                linear_q8_0_prequant(&pool, &xq, &w_q8, b_opt, n, &mut out);
                for mi in 0..m {
                    for ni in 0..n {
                        let ref_v = dot_q8_0_q8_0_scalar(
                            &xq.scales[mi * nb..(mi + 1) * nb],
                            &xq.qs[mi * k..(mi + 1) * k],
                            &w_q8[ni * row_bytes..(ni + 1) * row_bytes],
                            nb,
                        ) + b_opt.map_or(0.0, |b| b[ni]);
                        let d = (out[mi * n + ni] - ref_v).abs();
                        assert!(
                            d < 1e-4,
                            "q8_0 ({m},{k},{n}) bias={with_bias} ({mi},{ni}): {} vs {ref_v}",
                            out[mi * n + ni]
                        );
                    }
                }
            }
        }

        let f32_shapes = [
            (1, 3, 1),
            (1, 17, 5),
            (1, 64, 12),
            (1, 67, 13),
            (2, 19, 7),
            (2, 32, 8),
            (3, 29, 9),
            (7, 53, 11),
        ];
        for &(m, k, n) in &f32_shapes {
            let x: Vec<f32> = (0..m * k).map(|_| rng.f32(-1.5, 1.5)).collect();
            let w: Vec<f32> = (0..n * k).map(|_| rng.f32(-0.8, 0.8)).collect();
            let bias: Vec<f32> = (0..n).map(|_| rng.f32(-0.4, 0.4)).collect();
            for with_bias in [false, true] {
                let b_opt = if with_bias { Some(bias.as_slice()) } else { None };
                let mut out = vec![0.0f32; m * n];
                linear_f32(&pool, &x, &w, b_opt, m, k, n, &mut out);
                for mi in 0..m {
                    for ni in 0..n {
                        let ref_v = dot_f32_scalar(&x[mi * k..(mi + 1) * k], &w[ni * k..(ni + 1) * k])
                            + b_opt.map_or(0.0, |b| b[ni]);
                        let d = (out[mi * n + ni] - ref_v).abs();
                        assert!(
                            d < 1e-4,
                            "f32 ({m},{k},{n}) bias={with_bias} ({mi},{ni}): {} vs {ref_v}",
                            out[mi * n + ni]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_norms_activations_and_rope() {
        let mut rng = Rng::new(0x55AA_55AA);
        let rows = 5;
        let dim = 16;
        let eps = 2.441_406_2e-10_f32;
        let x: Vec<f32> = (0..rows * dim).map(|_| rng.f32(-2.0, 2.0)).collect();
        let w: Vec<f32> = (0..dim).map(|_| rng.f32(0.5, 1.5)).collect();
        let mut out = vec![0.0f32; rows * dim];
        rms_norm_rows(&x, &w, eps, rows, dim, &mut out);
        let mut inp = x.clone();
        rms_norm_inplace(&mut inp, &w, eps, rows, dim);
        for i in 0..rows * dim {
            assert!((out[i] - inp[i]).abs() < 1e-6);
        }
        // Check unit RMS after dividing out weight.
        for r in 0..rows {
            let mut ss = 0.0f64;
            for i in 0..dim {
                let u = f64::from(out[r * dim + i] / w[i]);
                ss += u * u;
            }
            assert!((ss / dim as f64 - 1.0).abs() < 1e-5);
        }

        let mut h = x.clone();
        rms_norm_heads_inplace(&mut h, &w[..8], eps, rows, 2, 8);
        let mut h_ref = vec![0.0f32; rows * dim];
        rms_norm_rows(&x, &w[..8], eps, rows * 2, 8, &mut h_ref);
        for i in 0..rows * dim {
            assert!((h[i] - h_ref[i]).abs() < 1e-6);
        }

        // SiLU / SwiGLU / GLU / add_scaled / softmax
        let gate: Vec<f32> = (0..12).map(|_| rng.f32(-3.0, 3.0)).collect();
        let up: Vec<f32> = (0..12).map(|_| rng.f32(-2.0, 2.0)).collect();
        let mut sg = vec![0.0f32; 12];
        swiglu_split_into(&gate, &up, &mut sg);
        let mut g_silu = gate.clone();
        silu_inplace(&mut g_silu);
        for i in 0..12 {
            assert!((sg[i] - g_silu[i] * up[i]).abs() < 1e-6);
        }

        let g_in: Vec<f32> = (0..3 * 2 * 7).map(|_| rng.f32(-2.0, 2.0)).collect();
        let mut g_out = vec![0.0f32; 3 * 7];
        glu_rows(&g_in, 3, 7, &mut g_out);
        for r in 0..3 {
            for i in 0..7 {
                let a = g_in[r * 14 + i];
                let b = g_in[r * 14 + 7 + i];
                let ref_v = a * (1.0 / (1.0 + (-b).exp()));
                assert!((g_out[r * 7 + i] - ref_v).abs() < 1e-6);
            }
        }

        let mut dst = gate.clone();
        add_scaled_inplace(&mut dst, &up, 0.5);
        for i in 0..12 {
            assert!((dst[i] - (gate[i] + 0.5 * up[i])).abs() < 1e-6);
        }

        let mut sm = vec![1.0f32, 2.0, 3.0, -1.0];
        softmax_inplace(&mut sm);
        assert!((sm.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert!(sm[2] > sm[1] && sm[1] > sm[0] && sm[0] > sm[3]);

        // RoPE
        let mut cos = Vec::new();
        let mut sin = Vec::new();
        let hd = 8;
        fill_rope_tables(10000.0, hd, 3, 4, &mut cos, &mut sin);
        assert_eq!(cos.len(), 32);
        assert_eq!(cos[0], cos[4]);
        assert_eq!(sin[1], sin[5]);
        let mut rx: Vec<f32> = (0..4 * 2 * hd).map(|_| rng.f32(-1.0, 1.0)).collect();
        let rorig = rx.clone();
        apply_rope_neox_inplace(&mut rx, &cos, &sin, 4, 2, hd);
        for t in 0..4 {
            for head in 0..2 {
                let base = (t * 2 + head) * hd;
                for i in 0..hd / 2 {
                    let x1 = rorig[base + i];
                    let x2 = rorig[base + i + hd / 2];
                    let c = cos[t * hd + i];
                    let s = sin[t * hd + i];
                    assert!((rx[base + i] - (x1 * c - x2 * s)).abs() < 1e-6);
                    assert!((rx[base + i + hd / 2] - (x2 * c + x1 * s)).abs() < 1e-6);
                }
            }
        }
    }

    #[test]
    fn test_convolutions_match_naive_ref() {
        let mut rng = Rng::new(0x7777_3333);
        let pool = CpuPool::new(4);

        // conv2d
        let (ci, hi, wi, co, kh, kw, st, pad) = (3, 7, 9, 5, 3, 3, 2, 1);
        let ho = (hi + 2 * pad - kh) / st + 1;
        let wo = (wi + 2 * pad - kw) / st + 1;
        let inp: Vec<f32> = (0..ci * hi * wi).map(|_| rng.f32(-1.0, 1.0)).collect();
        let w: Vec<f32> = (0..co * ci * kh * kw).map(|_| rng.f32(-1.0, 1.0)).collect();
        let b: Vec<f32> = (0..co).map(|_| rng.f32(-0.5, 0.5)).collect();
        let mut out = vec![0.0f32; co * ho * wo];
        conv2d_f32_nchw(&pool, &inp, &w, Some(&b), ci, hi, wi, co, kh, kw, st, pad, &mut out);
        for oc in 0..co {
            for oh in 0..ho {
                for ow in 0..wo {
                    let mut ref_v = b[oc];
                    for ic in 0..ci {
                        for ky in 0..kh {
                            for kx in 0..kw {
                                let ih = (oh * st + ky) as isize - pad as isize;
                                let iw = (ow * st + kx) as isize - pad as isize;
                                if ih >= 0 && ih < hi as isize && iw >= 0 && iw < wi as isize {
                                    ref_v += inp[(ic * hi + ih as usize) * wi + iw as usize]
                                        * w[((oc * ci + ic) * kh + ky) * kw + kx];
                                }
                            }
                        }
                    }
                    assert!((out[(oc * ho + oh) * wo + ow] - ref_v).abs() < 1e-5);
                }
            }
        }

        // dw conv2d
        let dw_w: Vec<f32> = (0..ci * kh * kw).map(|_| rng.f32(-1.0, 1.0)).collect();
        let dw_b: Vec<f32> = (0..ci).map(|_| rng.f32(-0.5, 0.5)).collect();
        let mut dw_out = vec![0.0f32; ci * ho * wo];
        conv2d_dw_f32_nchw(&pool, &inp, &dw_w, Some(&dw_b), ci, hi, wi, kh, kw, st, pad, &mut dw_out);
        for c in 0..ci {
            for oh in 0..ho {
                for ow in 0..wo {
                    let mut ref_v = dw_b[c];
                    for ky in 0..kh {
                        for kx in 0..kw {
                            let ih = (oh * st + ky) as isize - pad as isize;
                            let iw = (ow * st + kx) as isize - pad as isize;
                            if ih >= 0 && ih < hi as isize && iw >= 0 && iw < wi as isize {
                                ref_v += inp[(c * hi + ih as usize) * wi + iw as usize]
                                    * dw_w[(c * kh + ky) * kw + kx];
                            }
                        }
                    }
                    assert!((dw_out[(c * ho + oh) * wo + ow] - ref_v).abs() < 1e-5);
                }
            }
        }

        // pw 1x1 conv2d
        let pw_w: Vec<f32> = (0..co * ci).map(|_| rng.f32(-1.0, 1.0)).collect();
        let mut pw_out = vec![0.0f32; co * hi * wi];
        conv2d_pw1x1_f32_nchw(&pool, &inp, &pw_w, Some(&b), ci, hi, wi, co, &mut pw_out);
        for oc in 0..co {
            for p in 0..hi * wi {
                let mut ref_v = b[oc];
                for ic in 0..ci {
                    ref_v += inp[ic * hi * wi + p] * pw_w[oc * ci + ic];
                }
                assert!((pw_out[oc * hi * wi + p] - ref_v).abs() < 1e-5);
            }
        }

        // depthwise conv1d + bn + silu
        let (t_len, t_valid, ch, ks) = (11, 8, 6, 9);
        let c1_in: Vec<f32> = (0..t_len * ch).map(|_| rng.f32(-1.0, 1.0)).collect();
        let c1_w: Vec<f32> = (0..ch * ks).map(|_| rng.f32(-1.0, 1.0)).collect();
        let c1_b: Vec<f32> = (0..ch).map(|_| rng.f32(-0.5, 0.5)).collect();
        let c1_a: Vec<f32> = (0..ch).map(|_| rng.f32(0.5, 1.5)).collect();
        let c1_bt: Vec<f32> = (0..ch).map(|_| rng.f32(-0.3, 0.3)).collect();
        let mut c1_out = vec![99.0f32; t_len * ch];
        depthwise_conv1d_bn_silu(
            &pool, &c1_in, &c1_w, &c1_b, &c1_a, &c1_bt, t_len, t_valid, ch, ks, &mut c1_out,
        );
        let pad1 = (ks - 1) / 2;
        for t in 0..t_len {
            for c in 0..ch {
                if t >= t_valid {
                    assert_eq!(c1_out[t * ch + c], 0.0);
                    continue;
                }
                let mut acc = c1_b[c];
                for kk in 0..ks {
                    let ti = (t + kk) as isize - pad1 as isize;
                    if ti >= 0 && ti < t_valid as isize {
                        acc += c1_w[c * ks + kk] * c1_in[ti as usize * ch + c];
                    }
                }
                let y = acc * c1_a[c] + c1_bt[c];
                let ref_v = silu(y);
                assert!((c1_out[t * ch + c] - ref_v).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn test_attention_matches_naive_ref() {
        let mut rng = Rng::new(0xABCD_1234);
        let pool = CpuPool::new(4);

        // Encoder MHA
        let (t_full, t_valid, nh, hd) = (9, 6, 4, 24);
        let n = t_full * nh * hd;
        let q: Vec<f32> = (0..n).map(|_| rng.f32(-1.0, 1.0)).collect();
        let k: Vec<f32> = (0..n).map(|_| rng.f32(-1.0, 1.0)).collect();
        let v: Vec<f32> = (0..n).map(|_| rng.f32(-1.0, 1.0)).collect();
        let mut out = vec![7.0f32; n];
        encoder_mha(&pool, &q, &k, &v, t_full, t_valid, nh, hd, &mut out);
        let scale = 1.0 / (hd as f32).sqrt();
        for t in 0..t_full {
            for h in 0..nh {
                let off = (t * nh + h) * hd;
                if t >= t_valid {
                    assert!(out[off..off + hd].iter().all(|&x| x == 0.0));
                    continue;
                }
                let mut scores = vec![0.0f32; t_valid];
                for ki in 0..t_valid {
                    let koff = (ki * nh + h) * hd;
                    scores[ki] = dot_f32_scalar(&q[off..off + hd], &k[koff..koff + hd]) * scale;
                }
                softmax_inplace(&mut scores);
                for d in 0..hd {
                    let mut ref_v = 0.0f32;
                    for ki in 0..t_valid {
                        ref_v += scores[ki] * v[(ki * nh + h) * hd + d];
                    }
                    assert!((out[off + d] - ref_v).abs() < 1e-5);
                }
            }
        }

        // Decoder self-attn GQA
        let (n_q, past_len, n_kv) = (4, 5, 2);
        let total = past_len + n_q;
        let dq: Vec<f32> = (0..n_q * nh * hd).map(|_| rng.f32(-1.0, 1.0)).collect();
        let dk: Vec<f32> = (0..total * n_kv * hd).map(|_| rng.f32(-1.0, 1.0)).collect();
        let dv: Vec<f32> = (0..total * n_kv * hd).map(|_| rng.f32(-1.0, 1.0)).collect();
        let mut dout = vec![0.0f32; n_q * nh * hd];
        decoder_self_attn_gqa(&pool, &dq, &dk, &dv, n_q, past_len, nh, n_kv, hd, &mut dout);
        for qi in 0..n_q {
            for h in 0..nh {
                let kvh = h / (nh / n_kv);
                let qoff = (qi * nh + h) * hd;
                let alen = past_len + qi + 1;
                let mut scores = vec![0.0f32; alen];
                for ki in 0..alen {
                    let koff = (ki * n_kv + kvh) * hd;
                    scores[ki] = dot_f32_scalar(&dq[qoff..qoff + hd], &dk[koff..koff + hd]) * scale;
                }
                softmax_inplace(&mut scores);
                for d in 0..hd {
                    let mut ref_v = 0.0f32;
                    for ki in 0..alen {
                        ref_v += scores[ki] * dv[(ki * n_kv + kvh) * hd + d];
                    }
                    assert!((dout[qoff + d] - ref_v).abs() < 1e-5);
                }
            }
        }

        // Decoder cross-attn
        let ck: Vec<f32> = (0..t_valid * nh * hd).map(|_| rng.f32(-1.0, 1.0)).collect();
        let cv: Vec<f32> = (0..t_valid * nh * hd).map(|_| rng.f32(-1.0, 1.0)).collect();
        let mut cout = vec![0.0f32; n_q * nh * hd];
        decoder_cross_attn(&pool, &dq, &ck, &cv, n_q, t_valid, nh, hd, &mut cout);
        for qi in 0..n_q {
            for h in 0..nh {
                let qoff = (qi * nh + h) * hd;
                let mut scores = vec![0.0f32; t_valid];
                for ki in 0..t_valid {
                    let koff = (ki * nh + h) * hd;
                    scores[ki] = dot_f32_scalar(&dq[qoff..qoff + hd], &ck[koff..koff + hd]) * scale;
                }
                softmax_inplace(&mut scores);
                for d in 0..hd {
                    let mut ref_v = 0.0f32;
                    for ki in 0..t_valid {
                        ref_v += scores[ki] * cv[(ki * nh + h) * hd + d];
                    }
                    assert!((cout[qoff + d] - ref_v).abs() < 1e-5);
                }
            }
        }
    }

    #[test]
    fn test_fast_avx2_conv_act_and_norm_large_shapes() {
        let mut rng = Rng::new(0xBEEF_4242);
        let pool = CpuPool::new(4);

        // Large silu_inplace across [-100, 100] (covers clamping, zero, extremes)
        let mut xs: Vec<f32> = (-1000..=1000).map(|i| i as f32 * 0.1).collect();
        let x_ref = xs.clone();
        silu_inplace(&mut xs);
        let mut max_silu_err = 0.0f32;
        for (got, orig) in xs.iter().zip(x_ref.iter()) {
            let ref_v = silu(*orig);
            max_silu_err = max_silu_err.max((got - ref_v).abs());
        }
        assert!(max_silu_err < 1e-5, "silu max abs err = {max_silu_err}");

        // Large softmax_inplace
        let mut sm: Vec<f32> = (0..138).map(|_| rng.f32(-6.0, 6.0)).collect();
        let mut sm_ref = sm.clone();
        softmax_inplace(&mut sm);
        let max_v = sm_ref.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum: f32 = sm_ref.iter().map(|v| (v - max_v).exp()).sum();
        for v in &mut sm_ref {
            *v = (*v - max_v).exp() / sum;
        }
        let max_sm_err = sm
            .iter()
            .zip(sm_ref.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_sm_err < 1e-6, "softmax max abs err = {max_sm_err}");

        // conv2d 3x3 stride 2 pad 1 hitting AVX2 4-channel interior fast path
        let (ci, hi, wi, co) = (1, 17, 32, 10);
        let ho = (hi + 2 - 3) / 2 + 1;
        let wo = (wi + 2 - 3) / 2 + 1;
        let inp: Vec<f32> = (0..ci * hi * wi).map(|_| rng.f32(-1.0, 1.0)).collect();
        let w: Vec<f32> = (0..co * ci * 9).map(|_| rng.f32(-0.5, 0.5)).collect();
        let b: Vec<f32> = (0..co).map(|_| rng.f32(-0.2, 0.2)).collect();
        let mut out = vec![0.0f32; co * ho * wo];
        conv2d_f32_nchw(&pool, &inp, &w, Some(&b), ci, hi, wi, co, 3, 3, 2, 1, &mut out);
        for oc in 0..co {
            for oh in 0..ho {
                for ow in 0..wo {
                    let mut ref_v = b[oc];
                    for ky in 0..3 {
                        for kx in 0..3 {
                            let ih = (oh * 2 + ky) as isize - 1;
                            let iw = (ow * 2 + kx) as isize - 1;
                            if ih >= 0 && ih < hi as isize && iw >= 0 && iw < wi as isize {
                                ref_v += inp[ih as usize * wi + iw as usize]
                                    * w[(oc * 3 + ky) * 3 + kx];
                            }
                        }
                    }
                    let d = (out[(oc * ho + oh) * wo + ow] - ref_v).abs();
                    assert!(d < 1e-5, "conv2d fast path mismatch at ({oc},{oh},{ow}): {d}");
                }
            }
        }

        // dw conv2d 3x3 stride 2 pad 1 hitting AVX2 interior fast path
        let (ch, hi, wi) = (10, 17, 32);
        let ho = (hi + 2 - 3) / 2 + 1;
        let wo = (wi + 2 - 3) / 2 + 1;
        let dinp: Vec<f32> = (0..ch * hi * wi).map(|_| rng.f32(-1.0, 1.0)).collect();
        let dw: Vec<f32> = (0..ch * 9).map(|_| rng.f32(-0.5, 0.5)).collect();
        let db: Vec<f32> = (0..ch).map(|_| rng.f32(-0.2, 0.2)).collect();
        let mut dout = vec![0.0f32; ch * ho * wo];
        conv2d_dw_f32_nchw(&pool, &dinp, &dw, Some(&db), ch, hi, wi, 3, 3, 2, 1, &mut dout);
        for c in 0..ch {
            for oh in 0..ho {
                for ow in 0..wo {
                    let mut ref_v = db[c];
                    for ky in 0..3 {
                        for kx in 0..3 {
                            let ih = (oh * 2 + ky) as isize - 1;
                            let iw = (ow * 2 + kx) as isize - 1;
                            if ih >= 0 && ih < hi as isize && iw >= 0 && iw < wi as isize {
                                ref_v += dinp[(c * hi + ih as usize) * wi + iw as usize]
                                    * dw[(c * 3 + ky) * 3 + kx];
                            }
                        }
                    }
                    let d = (dout[(c * ho + oh) * wo + ow] - ref_v).abs();
                    assert!(d < 1e-5, "dw conv2d fast path mismatch at ({c},{oh},{ow}): {d}");
                }
            }
        }

        // pw1x1 hitting tiled 4x16 AVX2 fast path (including tail oc & tail hw)
        let (ci, h, w_dim, co) = (13, 5, 11, 10);
        let pinp: Vec<f32> = (0..ci * h * w_dim).map(|_| rng.f32(-1.0, 1.0)).collect();
        let pw: Vec<f32> = (0..co * ci).map(|_| rng.f32(-0.5, 0.5)).collect();
        let pb: Vec<f32> = (0..co).map(|_| rng.f32(-0.2, 0.2)).collect();
        let mut pout = vec![0.0f32; co * h * w_dim];
        conv2d_pw1x1_f32_nchw(&pool, &pinp, &pw, Some(&pb), ci, h, w_dim, co, &mut pout);
        for oc in 0..co {
            for p in 0..h * w_dim {
                let mut ref_v = pb[oc];
                for ic in 0..ci {
                    ref_v += pinp[ic * h * w_dim + p] * pw[oc * ci + ic];
                }
                let d = (pout[oc * h * w_dim + p] - ref_v).abs();
                assert!(d < 1e-5, "pw1x1 fast path mismatch at ({oc},{p}): {d}");
            }
        }

        // depthwise conv1d + bn + silu hitting 8-channel AVX2 fast path (with odd tail channels)
        let (t_len, t_valid, ch, ks) = (25, 22, 19, 9);
        let c1_in: Vec<f32> = (0..t_len * ch).map(|_| rng.f32(-1.0, 1.0)).collect();
        let c1_w: Vec<f32> = (0..ch * ks).map(|_| rng.f32(-0.5, 0.5)).collect();
        let c1_b: Vec<f32> = (0..ch).map(|_| rng.f32(-0.2, 0.2)).collect();
        let c1_a: Vec<f32> = (0..ch).map(|_| rng.f32(0.5, 1.5)).collect();
        let c1_bt: Vec<f32> = (0..ch).map(|_| rng.f32(-0.3, 0.3)).collect();
        let mut c1_out = vec![99.0f32; t_len * ch];
        depthwise_conv1d_bn_silu(
            &pool, &c1_in, &c1_w, &c1_b, &c1_a, &c1_bt, t_len, t_valid, ch, ks, &mut c1_out,
        );
        let pad1 = (ks - 1) / 2;
        for t in 0..t_len {
            for c in 0..ch {
                if t >= t_valid {
                    assert_eq!(c1_out[t * ch + c], 0.0);
                    continue;
                }
                let mut acc = c1_b[c];
                for kk in 0..ks {
                    let ti = (t + kk) as isize - pad1 as isize;
                    if ti >= 0 && ti < t_valid as isize {
                        acc += c1_w[c * ks + kk] * c1_in[ti as usize * ch + c];
                    }
                }
                let ref_v = silu(acc * c1_a[c] + c1_bt[c]);
                let d = (c1_out[t * ch + c] - ref_v).abs();
                assert!(d < 1e-5, "dw1d fast path mismatch at ({t},{c}): {d}");
            }
        }
    }

    #[test]
    fn test_linear_f32_strided_x_and_half_bytes() {
        let mut rng = Rng::new(0xA1B2_C3D4_E5F6_0718);
        let pool = CpuPool::new(4);

        // linear_f32_strided_x with row stride > k and m = 0, 1, 5, 9
        let k = 27;
        let stride = 41;
        let n = 13;
        for &m in &[0usize, 1, 5, 9] {
            let x_len = if m == 0 { 0 } else { (m - 1) * stride + k };
            let x: Vec<f32> = (0..x_len).map(|_| rng.f32(-1.5, 1.5)).collect();
            let w: Vec<f32> = (0..n * k).map(|_| rng.f32(-0.8, 0.8)).collect();
            let b: Vec<f32> = (0..n).map(|_| rng.f32(-0.4, 0.4)).collect();
            let mut out = vec![0.0f32; m * n];
            linear_f32_strided_x(&pool, &x, stride, &w, Some(&b), m, k, n, &mut out);
            for mi in 0..m {
                for ni in 0..n {
                    let xr = &x[mi * stride..mi * stride + k];
                    let wr = &w[ni * k..(ni + 1) * k];
                    let ref_v = dot_f32_scalar(xr, wr) + b[ni];
                    let d = (out[mi * n + ni] - ref_v).abs();
                    assert!(d < 1e-4, "strided_x m={m} ({mi},{ni}): {d}");
                }
            }
        }

        // linear_f16_bytes and linear_bf16_bytes with deliberately unaligned (+1 byte) slice
        let (m, k, n) = (7, 29, 11);
        let x: Vec<f32> = (0..m * k).map(|_| rng.f32(-1.0, 1.0)).collect();
        let w: Vec<f32> = (0..n * k).map(|_| rng.f32(-1.0, 1.0)).collect();
        let b: Vec<f32> = (0..n).map(|_| rng.f32(-0.5, 0.5)).collect();

        let mut f16_buf = vec![0u8; 1 + n * k * 2];
        for (i, &val) in w.iter().enumerate() {
            let bytes = f32_to_f16(val).to_le_bytes();
            f16_buf[1 + i * 2] = bytes[0];
            f16_buf[1 + i * 2 + 1] = bytes[1];
        }
        let mut out_f16 = vec![0.0f32; m * n];
        linear_f16_bytes(&pool, &x, &f16_buf[1..], Some(&b), m, k, n, &mut out_f16);
        for mi in 0..m {
            for ni in 0..n {
                let mut ref_v = b[ni];
                for i in 0..k {
                    let bits = u16::from_le_bytes([
                        f16_buf[1 + (ni * k + i) * 2],
                        f16_buf[1 + (ni * k + i) * 2 + 1],
                    ]);
                    ref_v += x[mi * k + i] * f16_to_f32(bits);
                }
                assert!(
                    (out_f16[mi * n + ni] - ref_v).abs() < 1e-4,
                    "f16_bytes mismatch at ({mi},{ni})"
                );
            }
        }

        let mut bf16_buf = vec![0u8; 1 + n * k * 2];
        for (i, &val) in w.iter().enumerate() {
            let bytes = bf16_from_f32(val).to_le_bytes();
            bf16_buf[1 + i * 2] = bytes[0];
            bf16_buf[1 + i * 2 + 1] = bytes[1];
        }
        let mut out_bf16 = vec![0.0f32; m * n];
        linear_bf16_bytes(&pool, &x, &bf16_buf[1..], Some(&b), m, k, n, &mut out_bf16);
        for mi in 0..m {
            for ni in 0..n {
                let mut ref_v = b[ni];
                for i in 0..k {
                    let bits = u16::from_le_bytes([
                        bf16_buf[1 + (ni * k + i) * 2],
                        bf16_buf[1 + (ni * k + i) * 2 + 1],
                    ]);
                    ref_v += x[mi * k + i] * bf16_to_f32(bits);
                }
                assert!(
                    (out_bf16[mi * n + ni] - ref_v).abs() < 1e-4,
                    "bf16_bytes mismatch at ({mi},{ni})"
                );
            }
        }
    }

    #[test]
    fn test_layer_norm_and_fused_add_scaled_par() {
        let mut rng = Rng::new(0x2468_ACE0);
        let pool = CpuPool::new(4);
        let eps = 1.0e-5_f32;

        for &(rows, dim) in &[(1usize, 13usize), (37, 129), (64, 512)] {
            let x: Vec<f32> = (0..rows * dim).map(|_| rng.f32(-3.0, 3.0)).collect();
            let res: Vec<f32> = (0..rows * dim).map(|_| rng.f32(-2.0, 2.0)).collect();
            let w: Vec<f32> = (0..dim).map(|_| rng.f32(0.5, 1.5)).collect();
            let b: Vec<f32> = (0..dim).map(|_| rng.f32(-0.4, 0.4)).collect();

            // 1. layer_norm_rows_par vs reference
            let mut out = vec![0.0f32; rows * dim];
            layer_norm_rows_par(&pool, &x, &w, &b, eps, rows, dim, &mut out);
            for r in 0..rows {
                let xr = &x[r * dim..(r + 1) * dim];
                let mean: f64 = xr.iter().map(|&v| f64::from(v)).sum::<f64>() / dim as f64;
                let var: f64 = xr
                    .iter()
                    .map(|&v| {
                        let d = f64::from(v) - mean;
                        d * d
                    })
                    .sum::<f64>()
                    / dim as f64;
                let inv = (1.0 / (var + f64::from(eps)).sqrt()) as f32;
                let mean_f = mean as f32;
                for i in 0..dim {
                    let ref_v = (xr[i] - mean_f) * inv * w[i] + b[i];
                    assert!(
                        (out[r * dim + i] - ref_v).abs() < 1e-5,
                        "ln_rows ({rows},{dim}) r={r} i={i}: {} vs {ref_v}",
                        out[r * dim + i]
                    );
                }
            }

            // 2. layer_norm_inplace_par matches out-of-place
            let mut x_ip = x.clone();
            layer_norm_inplace_par(&pool, &mut x_ip, &w, &b, eps, rows, dim);
            for i in 0..rows * dim {
                assert!((x_ip[i] - out[i]).abs() < 1e-6);
            }

            // 3. add_scaled_layer_norm_rows_par for scale=1.0 and scale=0.5
            for &scale in &[1.0f32, 0.5f32] {
                let mut x_f = x.clone();
                let mut out_f = vec![0.0f32; rows * dim];
                add_scaled_layer_norm_rows_par(
                    &pool, &mut x_f, &res, scale, &w, &b, eps, rows, dim, &mut out_f,
                );

                let mut x_ref = x.clone();
                for i in 0..rows * dim {
                    x_ref[i] += res[i] * scale;
                    assert!((x_f[i] - x_ref[i]).abs() < 1e-5);
                }
                let mut out_ref = vec![0.0f32; rows * dim];
                layer_norm_rows_par(&pool, &x_ref, &w, &b, eps, rows, dim, &mut out_ref);
                for i in 0..rows * dim {
                    assert!(
                        (out_f[i] - out_ref[i]).abs() < 1e-5,
                        "fused_ln ({rows},{dim}) scale={scale} i={i}: {} vs {}",
                        out_f[i],
                        out_ref[i]
                    );
                }

                // 4. add_scaled_layer_norm_inplace_par matches out_f
                let mut x_fip = x.clone();
                add_scaled_layer_norm_inplace_par(
                    &pool, &mut x_fip, &res, scale, &w, &b, eps, rows, dim,
                );
                for i in 0..rows * dim {
                    assert!((x_fip[i] - out_f[i]).abs() < 1e-6);
                }
            }
        }
    }

    #[test]
    fn test_gelu_add_relu_and_f32_to_f16_slice() {
        let mut rng = Rng::new(0x1357_9BDF);
        let pool = CpuPool::new(4);

        // gelu_erf_inplace_par across [-12, 12] + special values
        let mut gx: Vec<f32> = (-1200..=1200).map(|i| i as f32 * 0.01).collect();
        gx.extend_from_slice(&[f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.0, 0.0]);
        let gx_orig = gx.clone();
        gelu_erf_inplace_par(&pool, &mut gx);
        for (i, (&got, &orig)) in gx.iter().zip(gx_orig.iter()).enumerate() {
            if orig.is_nan() {
                assert!(got.is_nan(), "gelu NaN failed at {i}");
            } else if orig == f32::INFINITY {
                assert_eq!(got, f32::INFINITY);
            } else if orig == f32::NEG_INFINITY {
                assert_eq!(got, 0.0);
            } else {
                let ref_v = gelu_erf_scalar(orig);
                let d = (got - ref_v).abs();
                assert!(d < 1e-5, "gelu({orig}) = {got}, ref = {ref_v}, diff = {d}");
            }
        }

        // add_inplace_par: small (<65536) and large (>=65536)
        for &len in &[37usize, 70_005usize] {
            let mut dst: Vec<f32> = (0..len).map(|_| rng.f32(-5.0, 5.0)).collect();
            let src: Vec<f32> = (0..len).map(|_| rng.f32(-5.0, 5.0)).collect();
            let orig = dst.clone();
            add_inplace_par(&pool, &mut dst, &src);
            for i in 0..len {
                assert!((dst[i] - (orig[i] + src[i])).abs() < 1e-6);
            }
        }

        // relu_inplace_par: small and large + NaN / -0.0 preservation
        for &len in &[29usize, 70_003usize] {
            let mut rx: Vec<f32> = (0..len).map(|_| rng.f32(-3.0, 3.0)).collect();
            rx[0] = f32::NAN;
            rx[1] = -0.0;
            rx[2] = -2.5;
            rx[3] = 3.5;
            let orig = rx.clone();
            relu_inplace_par(&pool, &mut rx);
            assert!(rx[0].is_nan());
            assert_eq!(rx[1].to_bits(), (-0.0f32).to_bits());
            assert_eq!(rx[2], 0.0);
            assert_eq!(rx[3], 3.5);
            for i in 4..len {
                let exp = if orig[i] < 0.0 { 0.0 } else { orig[i] };
                assert_eq!(rx[i], exp);
            }
        }

        // f32_to_f16_slice
        let vals: Vec<f32> = (0..137).map(|_| rng.f32(-10.0, 10.0)).collect();
        let mut h_out = vec![0u16; vals.len()];
        f32_to_f16_slice(&vals, &mut h_out);
        for i in 0..vals.len() {
            assert_eq!(
                h_out[i],
                f32_to_f16(vals[i]),
                "f32_to_f16 mismatch at {i}: val={}",
                vals[i]
            );
        }
    }

    #[test]
    fn test_head_major_attention_f16_and_f32() {
        let mut rng = Rng::new(0xFEDC_BA98_7654_3210);
        let pool = CpuPool::new(4);

        let (n_q, past_len, n_heads, n_kv_heads, head_dim, head_cap) = (4, 6, 4, 2, 64, 16);
        let total = past_len + n_q;
        let group = n_heads / n_kv_heads;
        let scale = 1.0 / (head_dim as f32).sqrt();

        let q: Vec<f32> = (0..n_q * n_heads * head_dim).map(|_| rng.f32(-1.0, 1.0)).collect();
        let k_f32: Vec<f32> = (0..n_kv_heads * head_cap * head_dim)
            .map(|_| rng.f32(-1.0, 1.0))
            .collect();
        let v_f32: Vec<f32> = (0..n_kv_heads * head_cap * head_dim)
            .map(|_| rng.f32(-1.0, 1.0))
            .collect();
        let mut k_f16 = vec![0u16; k_f32.len()];
        let mut v_f16 = vec![0u16; v_f32.len()];
        f32_to_f16_slice(&k_f32, &mut k_f16);
        f32_to_f16_slice(&v_f32, &mut v_f16);

        // Self-attention f32
        let mut out_self_f32 = vec![0.0f32; n_q * n_heads * head_dim];
        decoder_self_attn_head_major_f32(
            &pool,
            &q,
            &k_f32,
            &v_f32,
            head_cap,
            n_q,
            past_len,
            n_heads,
            n_kv_heads,
            head_dim,
            &mut out_self_f32,
        );
        for qi in 0..n_q {
            for h in 0..n_heads {
                let kvh = h / group;
                let alen = past_len + qi + 1;
                let qoff = (qi * n_heads + h) * head_dim;
                let kbase = kvh * head_cap * head_dim;
                let mut scores = vec![0.0f32; alen];
                for ki in 0..alen {
                    scores[ki] = dot_f32_scalar(
                        &q[qoff..qoff + head_dim],
                        &k_f32[kbase + ki * head_dim..kbase + (ki + 1) * head_dim],
                    ) * scale;
                }
                softmax_inplace(&mut scores);
                for d in 0..head_dim {
                    let mut ref_v = 0.0f32;
                    for ki in 0..alen {
                        ref_v += scores[ki] * v_f32[kbase + ki * head_dim + d];
                    }
                    assert!(
                        (out_self_f32[qoff + d] - ref_v).abs() < 1e-5,
                        "self_hm_f32 qi={qi} h={h} d={d}"
                    );
                }
            }
        }

        // Self-attention f16
        let mut out_self_f16 = vec![0.0f32; n_q * n_heads * head_dim];
        decoder_self_attn_head_major_f16(
            &pool,
            &q,
            &k_f16,
            &v_f16,
            head_cap,
            n_q,
            past_len,
            n_heads,
            n_kv_heads,
            head_dim,
            &mut out_self_f16,
        );
        for i in 0..out_self_f16.len() {
            assert!(
                (out_self_f16[i] - out_self_f32[i]).abs() < 2e-3,
                "self_hm_f16 vs f32 mismatch at {i}: {} vs {}",
                out_self_f16[i],
                out_self_f32[i]
            );
        }

        // Cross-attention f32 & f16 (also test t_valid = 0)
        let t_valid = total;
        let ck_f32: Vec<f32> = (0..n_heads * head_cap * head_dim)
            .map(|_| rng.f32(-1.0, 1.0))
            .collect();
        let cv_f32: Vec<f32> = (0..n_heads * head_cap * head_dim)
            .map(|_| rng.f32(-1.0, 1.0))
            .collect();
        let mut ck_f16 = vec![0u16; ck_f32.len()];
        let mut cv_f16 = vec![0u16; cv_f32.len()];
        f32_to_f16_slice(&ck_f32, &mut ck_f16);
        f32_to_f16_slice(&cv_f32, &mut cv_f16);

        let mut out_cross_f32 = vec![0.0f32; n_q * n_heads * head_dim];
        decoder_cross_attn_head_major_f32(
            &pool,
            &q,
            &ck_f32,
            &cv_f32,
            head_cap,
            n_q,
            t_valid,
            n_heads,
            head_dim,
            &mut out_cross_f32,
        );
        for qi in 0..n_q {
            for h in 0..n_heads {
                let qoff = (qi * n_heads + h) * head_dim;
                let kbase = h * head_cap * head_dim;
                let mut scores = vec![0.0f32; t_valid];
                for ki in 0..t_valid {
                    scores[ki] = dot_f32_scalar(
                        &q[qoff..qoff + head_dim],
                        &ck_f32[kbase + ki * head_dim..kbase + (ki + 1) * head_dim],
                    ) * scale;
                }
                softmax_inplace(&mut scores);
                for d in 0..head_dim {
                    let mut ref_v = 0.0f32;
                    for ki in 0..t_valid {
                        ref_v += scores[ki] * cv_f32[kbase + ki * head_dim + d];
                    }
                    assert!(
                        (out_cross_f32[qoff + d] - ref_v).abs() < 1e-5,
                        "cross_hm_f32 qi={qi} h={h} d={d}"
                    );
                }
            }
        }

        let mut out_cross_f16 = vec![0.0f32; n_q * n_heads * head_dim];
        decoder_cross_attn_head_major_f16(
            &pool,
            &q,
            &ck_f16,
            &cv_f16,
            head_cap,
            n_q,
            t_valid,
            n_heads,
            head_dim,
            &mut out_cross_f16,
        );
        for i in 0..out_cross_f16.len() {
            assert!(
                (out_cross_f16[i] - out_cross_f32[i]).abs() < 2e-3,
                "cross_hm_f16 vs f32 mismatch at {i}"
            );
        }

        // t_valid == 0 zeroes output
        out_cross_f32.fill(5.0);
        out_cross_f16.fill(5.0);
        decoder_cross_attn_head_major_f32(
            &pool,
            &q,
            &ck_f32,
            &cv_f32,
            head_cap,
            n_q,
            0,
            n_heads,
            head_dim,
            &mut out_cross_f32,
        );
        decoder_cross_attn_head_major_f16(
            &pool,
            &q,
            &ck_f16,
            &cv_f16,
            head_cap,
            n_q,
            0,
            n_heads,
            head_dim,
            &mut out_cross_f16,
        );
        assert!(out_cross_f32.iter().all(|&x| x == 0.0));
        assert!(out_cross_f16.iter().all(|&x| x == 0.0));
    }

    #[test]
    fn test_rel_pos_mhsa_par_full_and_local_window() {
        let mut rng = Rng::new(0x0F1E_2D3C_4B5A_6978);
        let pool = CpuPool::new(4);

        let (t_enc, t_valid, n_heads, head_dim) = (39, 31, 4, 24);
        let d_model = n_heads * head_dim;
        let scale = 1.0f32 / (head_dim as f32).sqrt();

        let q: Vec<f32> = (0..t_enc * d_model).map(|_| rng.f32(-1.0, 1.0)).collect();
        let k: Vec<f32> = (0..t_enc * d_model).map(|_| rng.f32(-1.0, 1.0)).collect();
        let v: Vec<f32> = (0..t_enc * d_model).map(|_| rng.f32(-1.0, 1.0)).collect();
        let pos_u: Vec<f32> = (0..d_model).map(|_| rng.f32(-0.5, 0.5)).collect();
        let pos_v: Vec<f32> = (0..d_model).map(|_| rng.f32(-0.5, 0.5)).collect();

        // Full attention
        let pos_len_full = 2 * t_enc - 1;
        let p_full: Vec<f32> = (0..pos_len_full * d_model)
            .map(|_| rng.f32(-1.0, 1.0))
            .collect();
        let mut out_full = vec![99.0f32; t_enc * d_model];
        rel_pos_mhsa_par(
            &pool,
            &q,
            &k,
            &v,
            &p_full,
            &pos_u,
            &pos_v,
            t_enc,
            t_valid,
            pos_len_full,
            n_heads,
            head_dim,
            None,
            &mut out_full,
        );
        for h in 0..n_heads {
            let h_off = h * head_dim;
            for qi in 0..t_enc {
                let mut qu = vec![0.0f32; head_dim];
                let mut qv = vec![0.0f32; head_dim];
                for c in 0..head_dim {
                    let qval = q[qi * d_model + h_off + c];
                    qu[c] = qval + pos_u[h_off + c];
                    qv[c] = qval + pos_v[h_off + c];
                }
                let mut scores = vec![0.0f32; t_valid];
                for ki in 0..t_valid {
                    let pi = (t_enc - 1) + ki - qi;
                    let content = dot_f32_scalar(
                        &qu,
                        &k[ki * d_model + h_off..ki * d_model + h_off + head_dim],
                    );
                    let pos_s = dot_f32_scalar(
                        &qv,
                        &p_full[pi * d_model + h_off..pi * d_model + h_off + head_dim],
                    );
                    scores[ki] = (content + pos_s) * scale;
                }
                softmax_inplace(&mut scores);
                for d in 0..head_dim {
                    let mut ref_v = 0.0f32;
                    for ki in 0..t_valid {
                        ref_v += scores[ki] * v[ki * d_model + h_off + d];
                    }
                    let got = out_full[qi * d_model + h_off + d];
                    assert!(
                        (got - ref_v).abs() < 1e-5,
                        "rel_pos_full h={h} qi={qi} d={d}: {got} vs {ref_v}"
                    );
                }
            }
        }

        // Local-window attention (includes qi where k_start >= k_end since t_valid=31 < t_enc=39 and w_left=3)
        let (w_left, w_right) = (3usize, 4usize);
        let pos_len_loc = w_left + w_right + 1;
        let p_loc: Vec<f32> = (0..pos_len_loc * d_model)
            .map(|_| rng.f32(-1.0, 1.0))
            .collect();
        let mut out_loc = vec![99.0f32; t_enc * d_model];
        rel_pos_mhsa_par(
            &pool,
            &q,
            &k,
            &v,
            &p_loc,
            &pos_u,
            &pos_v,
            t_enc,
            t_valid,
            pos_len_loc,
            n_heads,
            head_dim,
            Some((w_left, w_right)),
            &mut out_loc,
        );
        for h in 0..n_heads {
            let h_off = h * head_dim;
            for qi in 0..t_enc {
                let k_start = qi.saturating_sub(w_left);
                let k_end = (qi + w_right + 1).min(t_valid);
                if k_start >= k_end {
                    for d in 0..head_dim {
                        assert_eq!(out_loc[qi * d_model + h_off + d], 0.0);
                    }
                    continue;
                }
                let mut qu = vec![0.0f32; head_dim];
                let mut qv = vec![0.0f32; head_dim];
                for c in 0..head_dim {
                    let qval = q[qi * d_model + h_off + c];
                    qu[c] = qval + pos_u[h_off + c];
                    qv[c] = qval + pos_v[h_off + c];
                }
                let mut scores = vec![0.0f32; k_end - k_start];
                for ki in k_start..k_end {
                    let pi = w_left + ki - qi;
                    let content = dot_f32_scalar(
                        &qu,
                        &k[ki * d_model + h_off..ki * d_model + h_off + head_dim],
                    );
                    let pos_s = dot_f32_scalar(
                        &qv,
                        &p_loc[pi * d_model + h_off..pi * d_model + h_off + head_dim],
                    );
                    scores[ki - k_start] = (content + pos_s) * scale;
                }
                softmax_inplace(&mut scores);
                for d in 0..head_dim {
                    let mut ref_v = 0.0f32;
                    for ki in k_start..k_end {
                        ref_v += scores[ki - k_start] * v[ki * d_model + h_off + d];
                    }
                    let got = out_loc[qi * d_model + h_off + d];
                    assert!(
                        (got - ref_v).abs() < 1e-5,
                        "rel_pos_loc h={h} qi={qi} d={d}: {got} vs {ref_v}"
                    );
                }
            }
        }

        // tv == 0 edge case
        let mut out_zero = vec![7.0f32; t_enc * d_model];
        rel_pos_mhsa_par(
            &pool,
            &q,
            &k,
            &v,
            &p_full,
            &pos_u,
            &pos_v,
            t_enc,
            0,
            pos_len_full,
            n_heads,
            head_dim,
            None,
            &mut out_zero,
        );
        assert!(out_zero.iter().all(|&x| x == 0.0));
    }

    #[test]
    #[ignore = "timing benchmark; run with cargo test --release -- --ignored --nocapture"]
    fn bench_linear_q8_0_6threads() {
        let mut rng = Rng::new(0x1337_C0DE);
        let pool = CpuPool::new(6);

        for &(label, m, k, n, iters) in &[
            ("enc_qkv", 138usize, 768usize, 2304usize, 50usize),
            ("dec_lm_head", 1usize, 1024usize, 16384usize, 100usize),
        ] {
            let nb = k / 32;
            let row_bytes = nb * 34;
            let x: Vec<f32> = (0..m * k).map(|_| rng.f32(-1.0, 1.0)).collect();
            let w_f32: Vec<f32> = (0..n * k).map(|_| rng.f32(-0.5, 0.5)).collect();
            let mut w_q8 = vec![0u8; n * row_bytes];
            for ni in 0..n {
                quantize_q8_0(
                    &w_f32[ni * k..(ni + 1) * k],
                    &mut w_q8[ni * row_bytes..(ni + 1) * row_bytes],
                )
                .unwrap();
            }
            let mut xq = QuantizedMatrix::new();
            let mut out = vec![0.0f32; m * n];

            // Warmup
            quantize_matrix_q8_0(&pool, &x, m, k, &mut xq);
            linear_q8_0_prequant(&pool, &xq, &w_q8, None, n, &mut out);

            let t0 = Instant::now();
            for _ in 0..iters {
                quantize_matrix_q8_0(&pool, &x, m, k, &mut xq);
                linear_q8_0_prequant(&pool, &xq, &w_q8, None, n, &mut out);
            }
            let elapsed = t0.elapsed().as_secs_f64() / iters as f64;
            let flops = 2.0 * (m as f64) * (k as f64) * (n as f64);
            let gflops = flops / elapsed / 1e9;
            println!(
                "{label} ({m}x{k}x{n}, 6T): {:.3} ms ({:.1} GFLOP/s)",
                elapsed * 1000.0,
                gflops
            );
        }
    }
}
