//! ARM64 NEON / dotprod / i8mm GEMM and GEMV micro-kernels for Q8_0, F32, F16, and BF16.
#![cfg(target_arch = "aarch64")]

use std::arch::aarch64::*;
use std::arch::asm;
use std::ptr;

use roar_core::gguf::quant::{bf16_to_f32, f16_to_f32, Q8_0_BLOCK_BYTES, Q8_0_BLOCK_ELEMS};

/// Outer M-block size to keep activation tiles hot in L1/L2 cache while streaming weight panels.
const MB: usize = 64;

/// Number of Q8_0 blocks to prefetch ahead for weight rows.
const Q8_PREFETCH_BLOCKS: usize = 4;

/// Number of `f32`/`f16`/`bf16` elements to prefetch ahead in inner loops.
const F_PREFETCH_ELEMS: usize = 64;

// ============================================================================
// Hardware Conversion, Prefetch, and `i8mm` Helpers
// ============================================================================

/// Issue a non-faulting L1D read prefetch hint (`prfm pldl1keep`).
#[inline(always)]
unsafe fn prefetch_l1(ptr: *const u8) {
    unsafe {
        asm!(
            "prfm pldl1keep, [{p}]",
            p = in(reg) ptr,
            options(nostack, readonly, preserves_flags),
        );
    }
}

/// Convert 4 little-endian IEEE 754 `f16` Q8_0 block scales to `float32x4_t` in one `fcvtl`.
/// Preserves subnormal FP16 inputs accurately under default FPCR (FZ=0).
#[inline]
#[target_feature(enable = "neon")]
unsafe fn read_q8_scales_4(
    p0: *const u8,
    p1: *const u8,
    p2: *const u8,
    p3: *const u8,
) -> float32x4_t {
    unsafe {
        let mut raw = vdup_n_u16(ptr::read_unaligned(p0.cast::<u16>()));
        raw = vset_lane_u16::<1>(ptr::read_unaligned(p1.cast::<u16>()), raw);
        raw = vset_lane_u16::<2>(ptr::read_unaligned(p2.cast::<u16>()), raw);
        raw = vset_lane_u16::<3>(ptr::read_unaligned(p3.cast::<u16>()), raw);
        let out: float32x4_t;
        asm!(
            "fcvtl {out:v}.4s, {inp:v}.4h",
            inp = in(vreg) raw,
            out = lateout(vreg) out,
            options(pure, nomem, nostack),
        );
        out
    }
}

/// Convert 1 little-endian IEEE 754 `f16` Q8_0 block scale to `f32` via hardware `fcvt`.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn read_q8_scale_1(p: *const u8) -> f32 {
    unsafe {
        let bits = ptr::read_unaligned(p.cast::<u16>());
        let raw = vdup_n_u16(bits);
        let out: float32x4_t;
        asm!(
            "fcvtl {out:v}.4s, {inp:v}.4h",
            inp = in(vreg) raw,
            out = lateout(vreg) out,
            options(pure, nomem, nostack),
        );
        vgetq_lane_f32::<0>(out)
    }
}

/// Load 8 unaligned little-endian `f16` values and widen to two `float32x4_t` vectors
/// via hardware `fcvtl` + `fcvtl2`.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn f16x8_to_f32x4x2(p: *const u8) -> (float32x4_t, float32x4_t) {
    unsafe {
        let raw = vreinterpretq_u16_u8(vld1q_u8(p));
        let lo: float32x4_t;
        let hi: float32x4_t;
        asm!(
            "fcvtl {lo:v}.4s, {inp:v}.4h",
            "fcvtl2 {hi:v}.4s, {inp:v}.8h",
            inp = in(vreg) raw,
            lo = out(vreg) lo,
            hi = lateout(vreg) hi,
            options(pure, nomem, nostack),
        );
        (lo, hi)
    }
}

/// Load 4 unaligned little-endian `f16` values and widen to `float32x4_t` via `fcvtl`.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn f16x4_to_f32x4(p: *const u8) -> float32x4_t {
    unsafe {
        let raw = vreinterpret_u16_u8(vld1_u8(p));
        let out: float32x4_t;
        asm!(
            "fcvtl {out:v}.4s, {inp:v}.4h",
            inp = in(vreg) raw,
            out = lateout(vreg) out,
            options(pure, nomem, nostack),
        );
        out
    }
}

/// Load 8 unaligned little-endian `bf16` values and widen to two `float32x4_t` vectors.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn bf16x8_to_f32x4x2(p: *const u8) -> (float32x4_t, float32x4_t) {
    unsafe {
        let raw = vreinterpretq_u16_u8(vld1q_u8(p));
        let lo = vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(raw)));
        let hi = vreinterpretq_f32_u32(vshll_high_n_u16::<16>(raw));
        (lo, hi)
    }
}

/// Load 4 unaligned little-endian `bf16` values and widen to `float32x4_t`.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn bf16x4_to_f32x4(p: *const u8) -> float32x4_t {
    unsafe {
        let raw = vreinterpret_u16_u8(vld1_u8(p));
        vreinterpretq_f32_u32(vshll_n_u16::<16>(raw))
    }
}

/// ARMv8.6-A `SMMLA`: accumulates a 2x8 × 8x2 signed int8 matrix product into a 2x2 int32 tile.
///
/// With `a = [a0[0..8], a1[0..8]]` and `b = [w0[0..8], w1[0..8]]`:
/// - lane 0 += dot(a0, w0)
/// - lane 1 += dot(a0, w1)
/// - lane 2 += dot(a1, w0)
/// - lane 3 += dot(a1, w1)
#[inline]
#[target_feature(enable = "i8mm")]
unsafe fn smmla_s32(mut acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    unsafe {
        asm!(
            "smmla {acc:v}.4s, {a:v}.16b, {b:v}.16b",
            acc = inout(vreg) acc,
            a = in(vreg) a,
            b = in(vreg) b,
            options(pure, nomem, nostack),
        );
    }
    acc
}

/// Pairwise-reduce four `float32x4_t` accumulators into `[sum(a0), sum(a1), sum(a2), sum(a3)]`.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn reduce_4_f32(
    a0: float32x4_t,
    a1: float32x4_t,
    a2: float32x4_t,
    a3: float32x4_t,
) -> float32x4_t {
    let p01 = vpaddq_f32(a0, a1);
    let p23 = vpaddq_f32(a2, a3);
    vpaddq_f32(p01, p23)
}

/// Pairwise-reduce four `int32x4_t` accumulators into `[sum(s0), sum(s1), sum(s2), sum(s3)]`.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn reduce_4_s32(
    s0: int32x4_t,
    s1: int32x4_t,
    s2: int32x4_t,
    s3: int32x4_t,
) -> int32x4_t {
    let p01 = vpaddq_s32(s0, s1);
    let p23 = vpaddq_s32(s2, s3);
    vpaddq_s32(p01, p23)
}

// ============================================================================
// Single-row Q8_0 Dot Helpers
// ============================================================================

#[inline]
#[target_feature(enable = "dotprod")]
unsafe fn dot_q8_0_row_dotprod(
    x_scales: *const f32,
    x_qs: *const i8,
    w_row: *const u8,
    nb: usize,
) -> f32 {
    unsafe {
        let zero = vdupq_n_s32(0);
        let mut acc = 0.0f32;
        let mut boff = 0usize;
        let mut xoff = 0usize;
        for b in 0..nb {
            let p = w_row.add(boff);
            if b + Q8_PREFETCH_BLOCKS < nb {
                prefetch_l1(p.add(Q8_PREFETCH_BLOCKS * Q8_0_BLOCK_BYTES));
            }
            let dw = read_q8_scale_1(p);
            let dx = *x_scales.add(b);
            let qp = p.add(2).cast::<i8>();
            let xp = x_qs.add(xoff);
            let s = vdotq_s32(
                vdotq_s32(zero, vld1q_s8(qp), vld1q_s8(xp)),
                vld1q_s8(qp.add(16)),
                vld1q_s8(xp.add(16)),
            );
            acc += (vaddvq_s32(s) as f32) * (dw * dx);
            boff += Q8_0_BLOCK_BYTES;
            xoff += Q8_0_BLOCK_ELEMS;
        }
        acc
    }
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn dot_q8_0_row_neon(
    x_scales: *const f32,
    x_qs: *const i8,
    w_row: *const u8,
    nb: usize,
) -> f32 {
    unsafe {
        let mut acc = 0.0f32;
        let mut boff = 0usize;
        let mut xoff = 0usize;
        for b in 0..nb {
            let p = w_row.add(boff);
            if b + Q8_PREFETCH_BLOCKS < nb {
                prefetch_l1(p.add(Q8_PREFETCH_BLOCKS * Q8_0_BLOCK_BYTES));
            }
            let dw = read_q8_scale_1(p);
            let dx = *x_scales.add(b);
            let qp = p.add(2).cast::<i8>();
            let xp = x_qs.add(xoff);
            let mut s = vpaddlq_s16(vmull_s8(vld1_s8(qp), vld1_s8(xp)));
            s = vpadalq_s16(s, vmull_s8(vld1_s8(qp.add(8)), vld1_s8(xp.add(8))));
            s = vpadalq_s16(s, vmull_s8(vld1_s8(qp.add(16)), vld1_s8(xp.add(16))));
            s = vpadalq_s16(s, vmull_s8(vld1_s8(qp.add(24)), vld1_s8(xp.add(24))));
            acc += (vaddvq_s32(s) as f32) * (dw * dx);
            boff += Q8_0_BLOCK_BYTES;
            xoff += Q8_0_BLOCK_ELEMS;
        }
        acc
    }
}

// ============================================================================
// 1. Q8_0 `i8mm` (`smmla`) 8x4 GEMM Kernel
// ============================================================================

/// ARM64 `i8mm` (`smmla`) + `dotprod` Q8_0 GEMM kernel with `MB = 64` M-blocking,
/// `8x4` main tile (4 activation pairs × 2 weight pairs = 8 `acc` regs, zero register spills),
/// `4x4`, `2x4`, `1x4`, and `m×1` tails.
#[target_feature(enable = "i8mm,dotprod")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn linear_q8_0_gemm_i8mm(
    x_scales: *const f32,
    x_qs: *const i8,
    w_ptr: *const u8,
    bias: Option<*const f32>,
    m: usize,
    k: usize,
    n: usize,
    nb: usize,
    n0: usize,
    n_end: usize,
    out_ptr: *mut f32,
) {
    unsafe {
        let row_bytes = nb * Q8_0_BLOCK_BYTES;
        let zero = vdupq_n_s32(0);

        // Helper macro: accumulate one activation pair (2 rows) against both weight pairs (4 cols)
        // using 4 `smmla` instructions per pair per weight pair (zero `vpaddq_s32`).
        macro_rules! i8mm_pair_step {
            (
                $x_r0:expr, $x_r1:expr,
                $s_r0:expr, $s_r1:expr,
                $b:expr, $xoff:expr,
                $b0:expr, $b1:expr, $b2:expr, $b3:expr,
                $b4:expr, $b5:expr, $b6:expr, $b7:expr,
                $dw01:expr, $dw23:expr,
                $acc0:expr, $acc1:expr
            ) => {{
                let mut c0 = zero;
                let mut c1 = zero;
                let xp0 = $x_r0.add($xoff);
                let xp1 = $x_r1.add($xoff);

                let x0_lo = vreinterpretq_s64_s8(vld1q_s8(xp0));
                let x1_lo = vreinterpretq_s64_s8(vld1q_s8(xp1));
                let a0 = vreinterpretq_s8_s64(vzip1q_s64(x0_lo, x1_lo));
                let a1 = vreinterpretq_s8_s64(vzip2q_s64(x0_lo, x1_lo));
                c0 = smmla_s32(c0, a0, $b0);
                c0 = smmla_s32(c0, a1, $b1);
                c1 = smmla_s32(c1, a0, $b4);
                c1 = smmla_s32(c1, a1, $b5);

                let x0_hi = vreinterpretq_s64_s8(vld1q_s8(xp0.add(16)));
                let x1_hi = vreinterpretq_s64_s8(vld1q_s8(xp1.add(16)));
                let a2 = vreinterpretq_s8_s64(vzip1q_s64(x0_hi, x1_hi));
                let a3 = vreinterpretq_s8_s64(vzip2q_s64(x0_hi, x1_hi));
                c0 = smmla_s32(c0, a2, $b2);
                c0 = smmla_s32(c0, a3, $b3);
                c1 = smmla_s32(c1, a2, $b6);
                c1 = smmla_s32(c1, a3, $b7);

                let d0 = *$s_r0.add($b);
                let d1 = *$s_r1.add($b);
                let dx01 = vcombine_f32(vdup_n_f32(d0), vdup_n_f32(d1));
                $acc0 = vfmaq_f32($acc0, vcvtq_f32_s32(c0), vmulq_f32($dw01, dx01));
                $acc1 = vfmaq_f32($acc1, vcvtq_f32_s32(c1), vmulq_f32($dw23, dx01));
            }};
        }

        macro_rules! load_w_panel_i8mm {
            ($p0:expr, $p1:expr, $p2:expr, $p3:expr) => {{
                let w0_lo = vreinterpretq_s64_s8(vld1q_s8($p0.add(2).cast::<i8>()));
                let w1_lo = vreinterpretq_s64_s8(vld1q_s8($p1.add(2).cast::<i8>()));
                let b0 = vreinterpretq_s8_s64(vzip1q_s64(w0_lo, w1_lo));
                let b1 = vreinterpretq_s8_s64(vzip2q_s64(w0_lo, w1_lo));
                let w0_hi = vreinterpretq_s64_s8(vld1q_s8($p0.add(18).cast::<i8>()));
                let w1_hi = vreinterpretq_s64_s8(vld1q_s8($p1.add(18).cast::<i8>()));
                let b2 = vreinterpretq_s8_s64(vzip1q_s64(w0_hi, w1_hi));
                let b3 = vreinterpretq_s8_s64(vzip2q_s64(w0_hi, w1_hi));

                let w2_lo = vreinterpretq_s64_s8(vld1q_s8($p2.add(2).cast::<i8>()));
                let w3_lo = vreinterpretq_s64_s8(vld1q_s8($p3.add(2).cast::<i8>()));
                let b4 = vreinterpretq_s8_s64(vzip1q_s64(w2_lo, w3_lo));
                let b5 = vreinterpretq_s8_s64(vzip2q_s64(w2_lo, w3_lo));
                let w2_hi = vreinterpretq_s64_s8(vld1q_s8($p2.add(18).cast::<i8>()));
                let w3_hi = vreinterpretq_s64_s8(vld1q_s8($p3.add(18).cast::<i8>()));
                let b6 = vreinterpretq_s8_s64(vzip1q_s64(w2_hi, w3_hi));
                let b7 = vreinterpretq_s8_s64(vzip2q_s64(w2_hi, w3_hi));

                let dw = read_q8_scales_4($p0, $p1, $p2, $p3);
                let dw01 = vcombine_f32(vget_low_f32(dw), vget_low_f32(dw));
                let dw23 = vcombine_f32(vget_high_f32(dw), vget_high_f32(dw));
                (b0, b1, b2, b3, b4, b5, b6, b7, dw01, dw23)
            }};
        }

        macro_rules! store_pair {
            ($acc0:expr, $acc1:expr, $b_vec:expr, $out0:expr, $n:expr) => {{
                let mut r0 = vcombine_f32(vget_low_f32($acc0), vget_low_f32($acc1));
                let mut r1 = vcombine_f32(vget_high_f32($acc0), vget_high_f32($acc1));
                if let Some(bv) = $b_vec {
                    r0 = vaddq_f32(r0, bv);
                    r1 = vaddq_f32(r1, bv);
                }
                vst1q_f32($out0, r0);
                vst1q_f32($out0.add($n), r1);
            }};
        }

        let mut m0 = 0usize;
        while m0 < m {
            let m_end = (m0 + MB).min(m);

            let mut ni = n0;
            while ni + 4 <= n_end {
                let w0 = w_ptr.add(ni * row_bytes);
                let w1 = w0.add(row_bytes);
                let w2 = w1.add(row_bytes);
                let w3 = w2.add(row_bytes);
                let b_vec = bias.map(|bp| vld1q_f32(bp.add(ni)));

                let mut mi = m0;

                // 8x4 main tile: split into weight pair 0 (w0,w1) then weight pair 1 (w2,w3)
                // so peak live vector registers stay <= 24 with zero stack spills.
                while mi + 8 <= m_end {
                    let x0 = x_qs.add(mi * k);
                    let x1 = x0.add(k);
                    let x2 = x1.add(k);
                    let x3 = x2.add(k);
                    let x4 = x3.add(k);
                    let x5 = x4.add(k);
                    let x6 = x5.add(k);
                    let x7 = x6.add(k);

                    let s0 = x_scales.add(mi * nb);

                    let mut acc00 = vdupq_n_f32(0.0);
                    let mut acc01 = vdupq_n_f32(0.0);
                    let mut acc10 = vdupq_n_f32(0.0);
                    let mut acc11 = vdupq_n_f32(0.0);
                    let mut acc20 = vdupq_n_f32(0.0);
                    let mut acc21 = vdupq_n_f32(0.0);
                    let mut acc30 = vdupq_n_f32(0.0);
                    let mut acc31 = vdupq_n_f32(0.0);

                    if nb > 0 {
                        // Zero-spill `8x4` i8mm kernel loop:
                        //   acc00..acc31 (8 f32 regs), c00..c31 (8 i32 regs),
                        //   b01/b23/a/dw/dx temps (<= 8 regs) => peak <= 24 / 32 vector regs!
                        // Every `p_i` points to the current Q8_0 block start (scale at +0, qs at +2).
                        let p0 = w0;
                        let p1 = w1;
                        let p2 = w2;
                        let p3 = w3;
                        let px0 = x0;
                        let px1 = x1;
                        let px2 = x2;
                        let px3 = x3;
                        let px4 = x4;
                        let px5 = x5;
                        let px6 = x6;
                        let px7 = x7;
                        let ps_base = s0;
                        let rem = nb;
                        let s_stride_bytes = nb * 4;

                        asm!(
                            "1:",
                            // Guarded L1 prefetch 4 blocks ahead (4 * 34 = 136 bytes)
                            "cmp {rem}, #4",
                            "b.ls 2f",
                            "prfm pldl1keep, [{p0}, #136]",
                            "prfm pldl1keep, [{p1}, #136]",
                            "prfm pldl1keep, [{p2}, #136]",
                            "prfm pldl1keep, [{p3}, #136]",
                            "2:",
                            // Zero c00..c31
                            "movi {c00:v}.4s, #0",
                            "movi {c01:v}.4s, #0",
                            "movi {c10:v}.4s, #0",
                            "movi {c11:v}.4s, #0",
                            "movi {c20:v}.4s, #0",
                            "movi {c21:v}.4s, #0",
                            "movi {c30:v}.4s, #0",
                            "movi {c31:v}.4s, #0",

                            // --- Chunk 0 (bytes 0..8, weight offset +2) ---
                            "ldur {t0:d}, [{p0}, #2]",
                            "ldur {t1:d}, [{p1}, #2]",
                            "ins {t0:v}.d[1], {t1:v}.d[0]",
                            "ldur {t1:d}, [{p2}, #2]",
                            "ldur {t2:d}, [{p3}, #2]",
                            "ins {t1:v}.d[1], {t2:v}.d[0]",
                            "ldr {t2:d}, [{px0}, #0]",
                            "ldr {t3:d}, [{px1}, #0]",
                            "ins {t2:v}.d[1], {t3:v}.d[0]",
                            "smmla {c00:v}.4s, {t2:v}.16b, {t0:v}.16b",
                            "smmla {c01:v}.4s, {t2:v}.16b, {t1:v}.16b",
                            "ldr {t2:d}, [{px2}, #0]",
                            "ldr {t3:d}, [{px3}, #0]",
                            "ins {t2:v}.d[1], {t3:v}.d[0]",
                            "smmla {c10:v}.4s, {t2:v}.16b, {t0:v}.16b",
                            "smmla {c11:v}.4s, {t2:v}.16b, {t1:v}.16b",
                            "ldr {t2:d}, [{px4}, #0]",
                            "ldr {t3:d}, [{px5}, #0]",
                            "ins {t2:v}.d[1], {t3:v}.d[0]",
                            "smmla {c20:v}.4s, {t2:v}.16b, {t0:v}.16b",
                            "smmla {c21:v}.4s, {t2:v}.16b, {t1:v}.16b",
                            "ldr {t2:d}, [{px6}, #0]",
                            "ldr {t3:d}, [{px7}, #0]",
                            "ins {t2:v}.d[1], {t3:v}.d[0]",
                            "smmla {c30:v}.4s, {t2:v}.16b, {t0:v}.16b",
                            "smmla {c31:v}.4s, {t2:v}.16b, {t1:v}.16b",

                            // --- Chunk 1 (bytes 8..16, weight offset +10) ---
                            "ldur {t0:d}, [{p0}, #10]",
                            "ldur {t1:d}, [{p1}, #10]",
                            "ins {t0:v}.d[1], {t1:v}.d[0]",
                            "ldur {t1:d}, [{p2}, #10]",
                            "ldur {t2:d}, [{p3}, #10]",
                            "ins {t1:v}.d[1], {t2:v}.d[0]",
                            "ldr {t2:d}, [{px0}, #8]",
                            "ldr {t3:d}, [{px1}, #8]",
                            "ins {t2:v}.d[1], {t3:v}.d[0]",
                            "smmla {c00:v}.4s, {t2:v}.16b, {t0:v}.16b",
                            "smmla {c01:v}.4s, {t2:v}.16b, {t1:v}.16b",
                            "ldr {t2:d}, [{px2}, #8]",
                            "ldr {t3:d}, [{px3}, #8]",
                            "ins {t2:v}.d[1], {t3:v}.d[0]",
                            "smmla {c10:v}.4s, {t2:v}.16b, {t0:v}.16b",
                            "smmla {c11:v}.4s, {t2:v}.16b, {t1:v}.16b",
                            "ldr {t2:d}, [{px4}, #8]",
                            "ldr {t3:d}, [{px5}, #8]",
                            "ins {t2:v}.d[1], {t3:v}.d[0]",
                            "smmla {c20:v}.4s, {t2:v}.16b, {t0:v}.16b",
                            "smmla {c21:v}.4s, {t2:v}.16b, {t1:v}.16b",
                            "ldr {t2:d}, [{px6}, #8]",
                            "ldr {t3:d}, [{px7}, #8]",
                            "ins {t2:v}.d[1], {t3:v}.d[0]",
                            "smmla {c30:v}.4s, {t2:v}.16b, {t0:v}.16b",
                            "smmla {c31:v}.4s, {t2:v}.16b, {t1:v}.16b",

                            // --- Chunk 2 (bytes 16..24, weight offset +18) ---
                            "ldur {t0:d}, [{p0}, #18]",
                            "ldur {t1:d}, [{p1}, #18]",
                            "ins {t0:v}.d[1], {t1:v}.d[0]",
                            "ldur {t1:d}, [{p2}, #18]",
                            "ldur {t2:d}, [{p3}, #18]",
                            "ins {t1:v}.d[1], {t2:v}.d[0]",
                            "ldr {t2:d}, [{px0}, #16]",
                            "ldr {t3:d}, [{px1}, #16]",
                            "ins {t2:v}.d[1], {t3:v}.d[0]",
                            "smmla {c00:v}.4s, {t2:v}.16b, {t0:v}.16b",
                            "smmla {c01:v}.4s, {t2:v}.16b, {t1:v}.16b",
                            "ldr {t2:d}, [{px2}, #16]",
                            "ldr {t3:d}, [{px3}, #16]",
                            "ins {t2:v}.d[1], {t3:v}.d[0]",
                            "smmla {c10:v}.4s, {t2:v}.16b, {t0:v}.16b",
                            "smmla {c11:v}.4s, {t2:v}.16b, {t1:v}.16b",
                            "ldr {t2:d}, [{px4}, #16]",
                            "ldr {t3:d}, [{px5}, #16]",
                            "ins {t2:v}.d[1], {t3:v}.d[0]",
                            "smmla {c20:v}.4s, {t2:v}.16b, {t0:v}.16b",
                            "smmla {c21:v}.4s, {t2:v}.16b, {t1:v}.16b",
                            "ldr {t2:d}, [{px6}, #16]",
                            "ldr {t3:d}, [{px7}, #16]",
                            "ins {t2:v}.d[1], {t3:v}.d[0]",
                            "smmla {c30:v}.4s, {t2:v}.16b, {t0:v}.16b",
                            "smmla {c31:v}.4s, {t2:v}.16b, {t1:v}.16b",

                            // --- Chunk 3 (bytes 24..32, weight offset +26) ---
                            "ldur {t0:d}, [{p0}, #26]",
                            "ldur {t1:d}, [{p1}, #26]",
                            "ins {t0:v}.d[1], {t1:v}.d[0]",
                            "ldur {t1:d}, [{p2}, #26]",
                            "ldur {t2:d}, [{p3}, #26]",
                            "ins {t1:v}.d[1], {t2:v}.d[0]",
                            "ldr {t2:d}, [{px0}, #24]",
                            "ldr {t3:d}, [{px1}, #24]",
                            "ins {t2:v}.d[1], {t3:v}.d[0]",
                            "smmla {c00:v}.4s, {t2:v}.16b, {t0:v}.16b",
                            "smmla {c01:v}.4s, {t2:v}.16b, {t1:v}.16b",
                            "ldr {t2:d}, [{px2}, #24]",
                            "ldr {t3:d}, [{px3}, #24]",
                            "ins {t2:v}.d[1], {t3:v}.d[0]",
                            "smmla {c10:v}.4s, {t2:v}.16b, {t0:v}.16b",
                            "smmla {c11:v}.4s, {t2:v}.16b, {t1:v}.16b",
                            "ldr {t2:d}, [{px4}, #24]",
                            "ldr {t3:d}, [{px5}, #24]",
                            "ins {t2:v}.d[1], {t3:v}.d[0]",
                            "smmla {c20:v}.4s, {t2:v}.16b, {t0:v}.16b",
                            "smmla {c21:v}.4s, {t2:v}.16b, {t1:v}.16b",
                            "ldr {t2:d}, [{px6}, #24]",
                            "ldr {t3:d}, [{px7}, #24]",
                            "ins {t2:v}.d[1], {t3:v}.d[0]",
                            "smmla {c30:v}.4s, {t2:v}.16b, {t0:v}.16b",
                            "smmla {c31:v}.4s, {t2:v}.16b, {t1:v}.16b",

                            // Decode 4 f16 weight scales with one hardware `fcvtl`
                            "ldr {t0:h}, [{p0}]",
                            "ld1 {{ {t0:v}.h }}[1], [{p1}]",
                            "ld1 {{ {t0:v}.h }}[2], [{p2}]",
                            "ld1 {{ {t0:v}.h }}[3], [{p3}]",
                            "fcvtl {t0:v}.4s, {t0:v}.4h",
                            "dup {t1:v}.2d, {t0:v}.d[0]",   // dw01 = [dw0, dw1, dw0, dw1]
                            "dup {t2:v}.2d, {t0:v}.d[1]",   // dw23 = [dw2, dw3, dw2, dw3]

                            // Pair 0 (s0, s1)
                            "mov {sp_tmp}, {ps_base}",
                            "ld1r {{ {t3:v}.2s }}, [{sp_tmp}], {s_stride}",
                            "ld1r {{ {t0:v}.2s }}, [{sp_tmp}], {s_stride}",
                            "ins {t3:v}.d[1], {t0:v}.d[0]",
                            "scvtf {c00:v}.4s, {c00:v}.4s",
                            "scvtf {c01:v}.4s, {c01:v}.4s",
                            "fmul {t0:v}.4s, {t1:v}.4s, {t3:v}.4s",
                            "fmla {acc00:v}.4s, {c00:v}.4s, {t0:v}.4s",
                            "fmul {t0:v}.4s, {t2:v}.4s, {t3:v}.4s",
                            "fmla {acc01:v}.4s, {c01:v}.4s, {t0:v}.4s",

                            // Pair 1 (s2, s3)
                            "ld1r {{ {t3:v}.2s }}, [{sp_tmp}], {s_stride}",
                            "ld1r {{ {t0:v}.2s }}, [{sp_tmp}], {s_stride}",
                            "ins {t3:v}.d[1], {t0:v}.d[0]",
                            "scvtf {c10:v}.4s, {c10:v}.4s",
                            "scvtf {c11:v}.4s, {c11:v}.4s",
                            "fmul {t0:v}.4s, {t1:v}.4s, {t3:v}.4s",
                            "fmla {acc10:v}.4s, {c10:v}.4s, {t0:v}.4s",
                            "fmul {t0:v}.4s, {t2:v}.4s, {t3:v}.4s",
                            "fmla {acc11:v}.4s, {c11:v}.4s, {t0:v}.4s",

                            // Pair 2 (s4, s5)
                            "ld1r {{ {t3:v}.2s }}, [{sp_tmp}], {s_stride}",
                            "ld1r {{ {t0:v}.2s }}, [{sp_tmp}], {s_stride}",
                            "ins {t3:v}.d[1], {t0:v}.d[0]",
                            "scvtf {c20:v}.4s, {c20:v}.4s",
                            "scvtf {c21:v}.4s, {c21:v}.4s",
                            "fmul {t0:v}.4s, {t1:v}.4s, {t3:v}.4s",
                            "fmla {acc20:v}.4s, {c20:v}.4s, {t0:v}.4s",
                            "fmul {t0:v}.4s, {t2:v}.4s, {t3:v}.4s",
                            "fmla {acc21:v}.4s, {c21:v}.4s, {t0:v}.4s",

                            // Pair 3 (s6, s7)
                            "ld1r {{ {t3:v}.2s }}, [{sp_tmp}], {s_stride}",
                            "ld1r {{ {t0:v}.2s }}, [{sp_tmp}]",
                            "ins {t3:v}.d[1], {t0:v}.d[0]",
                            "scvtf {c30:v}.4s, {c30:v}.4s",
                            "scvtf {c31:v}.4s, {c31:v}.4s",
                            "fmul {t0:v}.4s, {t1:v}.4s, {t3:v}.4s",
                            "fmla {acc30:v}.4s, {c30:v}.4s, {t0:v}.4s",
                            "fmul {t0:v}.4s, {t2:v}.4s, {t3:v}.4s",
                            "fmla {acc31:v}.4s, {c31:v}.4s, {t0:v}.4s",

                            // Advance pointers
                            "add {p0}, {p0}, #34",
                            "add {p1}, {p1}, #34",
                            "add {p2}, {p2}, #34",
                            "add {p3}, {p3}, #34",
                            "add {px0}, {px0}, #32",
                            "add {px1}, {px1}, #32",
                            "add {px2}, {px2}, #32",
                            "add {px3}, {px3}, #32",
                            "add {px4}, {px4}, #32",
                            "add {px5}, {px5}, #32",
                            "add {px6}, {px6}, #32",
                            "add {px7}, {px7}, #32",
                            "add {ps_base}, {ps_base}, #4",
                            "subs {rem}, {rem}, #1",
                            "b.ne 1b",

                            p0 = inout(reg) p0 => _,
                            p1 = inout(reg) p1 => _,
                            p2 = inout(reg) p2 => _,
                            p3 = inout(reg) p3 => _,
                            px0 = inout(reg) px0 => _,
                            px1 = inout(reg) px1 => _,
                            px2 = inout(reg) px2 => _,
                            px3 = inout(reg) px3 => _,
                            px4 = inout(reg) px4 => _,
                            px5 = inout(reg) px5 => _,
                            px6 = inout(reg) px6 => _,
                            px7 = inout(reg) px7 => _,
                            ps_base = inout(reg) ps_base => _,
                            s_stride = in(reg) s_stride_bytes,
                            rem = inout(reg) rem => _,
                            sp_tmp = out(reg) _,
                            acc00 = inout(vreg) acc00,
                            acc01 = inout(vreg) acc01,
                            acc10 = inout(vreg) acc10,
                            acc11 = inout(vreg) acc11,
                            acc20 = inout(vreg) acc20,
                            acc21 = inout(vreg) acc21,
                            acc30 = inout(vreg) acc30,
                            acc31 = inout(vreg) acc31,
                            c00 = out(vreg) _,
                            c01 = out(vreg) _,
                            c10 = out(vreg) _,
                            c11 = out(vreg) _,
                            c20 = out(vreg) _,
                            c21 = out(vreg) _,
                            c30 = out(vreg) _,
                            c31 = out(vreg) _,
                            t0 = out(vreg) _,
                            t1 = out(vreg) _,
                            t2 = out(vreg) _,
                            t3 = out(vreg) _,
                            options(nostack, readonly),
                        );
                    }

                    let o0 = out_ptr.add(mi * n + ni);
                    store_pair!(acc00, acc01, b_vec, o0, n);
                    store_pair!(acc10, acc11, b_vec, o0.add(2 * n), n);
                    store_pair!(acc20, acc21, b_vec, o0.add(4 * n), n);
                    store_pair!(acc30, acc31, b_vec, o0.add(6 * n), n);

                    mi += 8;
                }

                // 4x4 tail
                if mi + 4 <= m_end {
                    let x0 = x_qs.add(mi * k);
                    let x1 = x0.add(k);
                    let x2 = x1.add(k);
                    let x3 = x2.add(k);

                    let s0 = x_scales.add(mi * nb);
                    let s1 = s0.add(nb);
                    let s2 = s1.add(nb);
                    let s3 = s2.add(nb);

                    let mut acc00 = vdupq_n_f32(0.0);
                    let mut acc01 = vdupq_n_f32(0.0);
                    let mut acc10 = vdupq_n_f32(0.0);
                    let mut acc11 = vdupq_n_f32(0.0);

                    let mut boff = 0usize;
                    let mut xoff = 0usize;
                    for b in 0..nb {
                        let p0 = w0.add(boff);
                        let p1 = w1.add(boff);
                        let p2 = w2.add(boff);
                        let p3 = w3.add(boff);

                        if b + Q8_PREFETCH_BLOCKS < nb {
                            let poff = Q8_PREFETCH_BLOCKS * Q8_0_BLOCK_BYTES;
                            prefetch_l1(p0.add(poff));
                            prefetch_l1(p1.add(poff));
                            prefetch_l1(p2.add(poff));
                            prefetch_l1(p3.add(poff));
                        }

                        let (b0, b1, b2, b3, b4, b5, b6, b7, dw01, dw23) =
                            load_w_panel_i8mm!(p0, p1, p2, p3);

                        i8mm_pair_step!(
                            x0, x1, s0, s1, b, xoff, b0, b1, b2, b3, b4, b5, b6, b7, dw01, dw23,
                            acc00, acc01
                        );
                        i8mm_pair_step!(
                            x2, x3, s2, s3, b, xoff, b0, b1, b2, b3, b4, b5, b6, b7, dw01, dw23,
                            acc10, acc11
                        );

                        boff += Q8_0_BLOCK_BYTES;
                        xoff += Q8_0_BLOCK_ELEMS;
                    }

                    let o0 = out_ptr.add(mi * n + ni);
                    store_pair!(acc00, acc01, b_vec, o0, n);
                    store_pair!(acc10, acc11, b_vec, o0.add(2 * n), n);

                    mi += 4;
                }

                // 2x4 tail
                if mi + 2 <= m_end {
                    let x0 = x_qs.add(mi * k);
                    let x1 = x0.add(k);
                    let s0 = x_scales.add(mi * nb);
                    let s1 = s0.add(nb);

                    let mut acc00 = vdupq_n_f32(0.0);
                    let mut acc01 = vdupq_n_f32(0.0);

                    let mut boff = 0usize;
                    let mut xoff = 0usize;
                    for b in 0..nb {
                        let p0 = w0.add(boff);
                        let p1 = w1.add(boff);
                        let p2 = w2.add(boff);
                        let p3 = w3.add(boff);

                        if b + Q8_PREFETCH_BLOCKS < nb {
                            let poff = Q8_PREFETCH_BLOCKS * Q8_0_BLOCK_BYTES;
                            prefetch_l1(p0.add(poff));
                            prefetch_l1(p1.add(poff));
                            prefetch_l1(p2.add(poff));
                            prefetch_l1(p3.add(poff));
                        }

                        let (b0, b1, b2, b3, b4, b5, b6, b7, dw01, dw23) =
                            load_w_panel_i8mm!(p0, p1, p2, p3);

                        i8mm_pair_step!(
                            x0, x1, s0, s1, b, xoff, b0, b1, b2, b3, b4, b5, b6, b7, dw01, dw23,
                            acc00, acc01
                        );

                        boff += Q8_0_BLOCK_BYTES;
                        xoff += Q8_0_BLOCK_ELEMS;
                    }

                    store_pair!(acc00, acc01, b_vec, out_ptr.add(mi * n + ni), n);
                    mi += 2;
                }

                // 1x4 tail (`vdotq_s32`)
                if mi < m_end {
                    let x0_base = x_qs.add(mi * k);
                    let s0_base = x_scales.add(mi * nb);
                    let mut acc = vdupq_n_f32(0.0);
                    let mut boff = 0usize;
                    let mut xoff = 0usize;
                    for b in 0..nb {
                        let p0 = w0.add(boff);
                        let p1 = w1.add(boff);
                        let p2 = w2.add(boff);
                        let p3 = w3.add(boff);
                        if b + Q8_PREFETCH_BLOCKS < nb {
                            let poff = Q8_PREFETCH_BLOCKS * Q8_0_BLOCK_BYTES;
                            prefetch_l1(p0.add(poff));
                            prefetch_l1(p1.add(poff));
                            prefetch_l1(p2.add(poff));
                            prefetch_l1(p3.add(poff));
                        }
                        let xp = x0_base.add(xoff);
                        let a0 = vld1q_s8(xp);
                        let a1 = vld1q_s8(xp.add(16));
                        let dx = *s0_base.add(b);
                        let t0 = vdotq_s32(
                            vdotq_s32(zero, vld1q_s8(p0.add(2).cast::<i8>()), a0),
                            vld1q_s8(p0.add(18).cast::<i8>()),
                            a1,
                        );
                        let t1 = vdotq_s32(
                            vdotq_s32(zero, vld1q_s8(p1.add(2).cast::<i8>()), a0),
                            vld1q_s8(p1.add(18).cast::<i8>()),
                            a1,
                        );
                        let t2 = vdotq_s32(
                            vdotq_s32(zero, vld1q_s8(p2.add(2).cast::<i8>()), a0),
                            vld1q_s8(p2.add(18).cast::<i8>()),
                            a1,
                        );
                        let t3 = vdotq_s32(
                            vdotq_s32(zero, vld1q_s8(p3.add(2).cast::<i8>()), a0),
                            vld1q_s8(p3.add(18).cast::<i8>()),
                            a1,
                        );
                        let sums = reduce_4_s32(t0, t1, t2, t3);
                        let dw = read_q8_scales_4(p0, p1, p2, p3);
                        acc = vfmaq_f32(
                            acc,
                            vcvtq_f32_s32(sums),
                            vmulq_f32(dw, vdupq_n_f32(dx)),
                        );
                        boff += Q8_0_BLOCK_BYTES;
                        xoff += Q8_0_BLOCK_ELEMS;
                    }
                    if let Some(bv) = b_vec {
                        acc = vaddq_f32(acc, bv);
                    }
                    vst1q_f32(out_ptr.add(mi * n + ni), acc);
                }

                ni += 4;
            }

            // `m x 1` tail
            while ni < n_end {
                let w_row = w_ptr.add(ni * row_bytes);
                let bv = bias.map_or(0.0, |bp| *bp.add(ni));
                for mi in m0..m_end {
                    let xs = x_scales.add(mi * nb);
                    let xqs = x_qs.add(mi * k);
                    *out_ptr.add(mi * n + ni) = dot_q8_0_row_dotprod(xs, xqs, w_row, nb) + bv;
                }
                ni += 1;
            }

            m0 = m_end;
        }
    }
}

// ============================================================================
// 2. Q8_0 `dotprod` 4x4 GEMM Kernel
// ============================================================================

/// ARM64 `dotprod` Q8_0 GEMM kernel with `MB = 64` M-blocking, `4x4` main tile
/// (loading each weight block once for 4 activation rows), `2x4`, `1x4`, and `m×1` tails.
#[target_feature(enable = "dotprod")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn linear_q8_0_gemm_dotprod(
    x_scales: *const f32,
    x_qs: *const i8,
    w_ptr: *const u8,
    bias: Option<*const f32>,
    m: usize,
    k: usize,
    n: usize,
    nb: usize,
    n0: usize,
    n_end: usize,
    out_ptr: *mut f32,
) {
    unsafe {
        let row_bytes = nb * Q8_0_BLOCK_BYTES;
        let zero = vdupq_n_s32(0);

        macro_rules! dotprod_row_step {
            (
                $x_base:expr, $s_base:expr, $b:expr, $xoff:expr,
                $w0l:expr, $w0h:expr, $w1l:expr, $w1h:expr,
                $w2l:expr, $w2h:expr, $w3l:expr, $w3h:expr,
                $dw:expr, $acc:expr
            ) => {{
                let xp = $x_base.add($xoff);
                let a0 = vld1q_s8(xp);
                let a1 = vld1q_s8(xp.add(16));
                let dx = *$s_base.add($b);
                let t0 = vdotq_s32(vdotq_s32(zero, $w0l, a0), $w0h, a1);
                let t1 = vdotq_s32(vdotq_s32(zero, $w1l, a0), $w1h, a1);
                let t2 = vdotq_s32(vdotq_s32(zero, $w2l, a0), $w2h, a1);
                let t3 = vdotq_s32(vdotq_s32(zero, $w3l, a0), $w3h, a1);
                let sums = reduce_4_s32(t0, t1, t2, t3);
                $acc = vfmaq_f32(
                    $acc,
                    vcvtq_f32_s32(sums),
                    vmulq_f32($dw, vdupq_n_f32(dx)),
                );
            }};
        }

        let mut m0 = 0usize;
        while m0 < m {
            let m_end = (m0 + MB).min(m);

            let mut ni = n0;
            while ni + 4 <= n_end {
                let w0 = w_ptr.add(ni * row_bytes);
                let w1 = w0.add(row_bytes);
                let w2 = w1.add(row_bytes);
                let w3 = w2.add(row_bytes);
                let b_vec = bias.map(|bp| vld1q_f32(bp.add(ni)));

                let mut mi = m0;

                // 4x4 main tile
                while mi + 4 <= m_end {
                    let x0 = x_qs.add(mi * k);
                    let x1 = x0.add(k);
                    let x2 = x1.add(k);
                    let x3 = x2.add(k);
                    let s0 = x_scales.add(mi * nb);
                    let s1 = s0.add(nb);
                    let s2 = s1.add(nb);
                    let s3 = s2.add(nb);

                    let mut acc0 = vdupq_n_f32(0.0);
                    let mut acc1 = vdupq_n_f32(0.0);
                    let mut acc2 = vdupq_n_f32(0.0);
                    let mut acc3 = vdupq_n_f32(0.0);

                    let mut boff = 0usize;
                    let mut xoff = 0usize;
                    for b in 0..nb {
                        let p0 = w0.add(boff);
                        let p1 = w1.add(boff);
                        let p2 = w2.add(boff);
                        let p3 = w3.add(boff);

                        if b + Q8_PREFETCH_BLOCKS < nb {
                            let poff = Q8_PREFETCH_BLOCKS * Q8_0_BLOCK_BYTES;
                            prefetch_l1(p0.add(poff));
                            prefetch_l1(p1.add(poff));
                            prefetch_l1(p2.add(poff));
                            prefetch_l1(p3.add(poff));
                        }

                        // Lower 16B half across all 4x4 `sdot`s, then upper 16B half into same `t`
                        // accumulators to cut live weight/activation registers in half (zero spills).
                        let mut t00 = zero;
                        let mut t01 = zero;
                        let mut t02 = zero;
                        let mut t03 = zero;
                        let mut t10 = zero;
                        let mut t11 = zero;
                        let mut t12 = zero;
                        let mut t13 = zero;
                        let mut t20 = zero;
                        let mut t21 = zero;
                        let mut t22 = zero;
                        let mut t23 = zero;
                        let mut t30 = zero;
                        let mut t31 = zero;
                        let mut t32 = zero;
                        let mut t33 = zero;

                        let w0l = vld1q_s8(p0.add(2).cast::<i8>());
                        let w1l = vld1q_s8(p1.add(2).cast::<i8>());
                        let w2l = vld1q_s8(p2.add(2).cast::<i8>());
                        let w3l = vld1q_s8(p3.add(2).cast::<i8>());
                        let a0l = vld1q_s8(x0.add(xoff));
                        t00 = vdotq_s32(t00, w0l, a0l);
                        t01 = vdotq_s32(t01, w1l, a0l);
                        t02 = vdotq_s32(t02, w2l, a0l);
                        t03 = vdotq_s32(t03, w3l, a0l);
                        let a1l = vld1q_s8(x1.add(xoff));
                        t10 = vdotq_s32(t10, w0l, a1l);
                        t11 = vdotq_s32(t11, w1l, a1l);
                        t12 = vdotq_s32(t12, w2l, a1l);
                        t13 = vdotq_s32(t13, w3l, a1l);
                        let a2l = vld1q_s8(x2.add(xoff));
                        t20 = vdotq_s32(t20, w0l, a2l);
                        t21 = vdotq_s32(t21, w1l, a2l);
                        t22 = vdotq_s32(t22, w2l, a2l);
                        t23 = vdotq_s32(t23, w3l, a2l);
                        let a3l = vld1q_s8(x3.add(xoff));
                        t30 = vdotq_s32(t30, w0l, a3l);
                        t31 = vdotq_s32(t31, w1l, a3l);
                        t32 = vdotq_s32(t32, w2l, a3l);
                        t33 = vdotq_s32(t33, w3l, a3l);

                        let w0h = vld1q_s8(p0.add(18).cast::<i8>());
                        let w1h = vld1q_s8(p1.add(18).cast::<i8>());
                        let w2h = vld1q_s8(p2.add(18).cast::<i8>());
                        let w3h = vld1q_s8(p3.add(18).cast::<i8>());
                        let a0h = vld1q_s8(x0.add(xoff + 16));
                        t00 = vdotq_s32(t00, w0h, a0h);
                        t01 = vdotq_s32(t01, w1h, a0h);
                        t02 = vdotq_s32(t02, w2h, a0h);
                        t03 = vdotq_s32(t03, w3h, a0h);
                        let a1h = vld1q_s8(x1.add(xoff + 16));
                        t10 = vdotq_s32(t10, w0h, a1h);
                        t11 = vdotq_s32(t11, w1h, a1h);
                        t12 = vdotq_s32(t12, w2h, a1h);
                        t13 = vdotq_s32(t13, w3h, a1h);
                        let a2h = vld1q_s8(x2.add(xoff + 16));
                        t20 = vdotq_s32(t20, w0h, a2h);
                        t21 = vdotq_s32(t21, w1h, a2h);
                        t22 = vdotq_s32(t22, w2h, a2h);
                        t23 = vdotq_s32(t23, w3h, a2h);
                        let a3h = vld1q_s8(x3.add(xoff + 16));
                        t30 = vdotq_s32(t30, w0h, a3h);
                        t31 = vdotq_s32(t31, w1h, a3h);
                        t32 = vdotq_s32(t32, w2h, a3h);
                        t33 = vdotq_s32(t33, w3h, a3h);

                        let dw = read_q8_scales_4(p0, p1, p2, p3);
                        acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(reduce_4_s32(t00, t01, t02, t03)), vmulq_f32(dw, vdupq_n_f32(*s0.add(b))));
                        acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(reduce_4_s32(t10, t11, t12, t13)), vmulq_f32(dw, vdupq_n_f32(*s1.add(b))));
                        acc2 = vfmaq_f32(acc2, vcvtq_f32_s32(reduce_4_s32(t20, t21, t22, t23)), vmulq_f32(dw, vdupq_n_f32(*s2.add(b))));
                        acc3 = vfmaq_f32(acc3, vcvtq_f32_s32(reduce_4_s32(t30, t31, t32, t33)), vmulq_f32(dw, vdupq_n_f32(*s3.add(b))));

                        boff += Q8_0_BLOCK_BYTES;
                        xoff += Q8_0_BLOCK_ELEMS;
                    }

                    if let Some(bv) = b_vec {
                        acc0 = vaddq_f32(acc0, bv);
                        acc1 = vaddq_f32(acc1, bv);
                        acc2 = vaddq_f32(acc2, bv);
                        acc3 = vaddq_f32(acc3, bv);
                    }
                    let o0 = out_ptr.add(mi * n + ni);
                    vst1q_f32(o0, acc0);
                    vst1q_f32(o0.add(n), acc1);
                    vst1q_f32(o0.add(2 * n), acc2);
                    vst1q_f32(o0.add(3 * n), acc3);
                    mi += 4;
                }

                // 2x4 tail
                if mi + 2 <= m_end {
                    let x0 = x_qs.add(mi * k);
                    let x1 = x0.add(k);
                    let s0 = x_scales.add(mi * nb);
                    let s1 = s0.add(nb);
                    let mut acc0 = vdupq_n_f32(0.0);
                    let mut acc1 = vdupq_n_f32(0.0);

                    let mut boff = 0usize;
                    let mut xoff = 0usize;
                    for b in 0..nb {
                        let p0 = w0.add(boff);
                        let p1 = w1.add(boff);
                        let p2 = w2.add(boff);
                        let p3 = w3.add(boff);

                        if b + Q8_PREFETCH_BLOCKS < nb {
                            let poff = Q8_PREFETCH_BLOCKS * Q8_0_BLOCK_BYTES;
                            prefetch_l1(p0.add(poff));
                            prefetch_l1(p1.add(poff));
                            prefetch_l1(p2.add(poff));
                            prefetch_l1(p3.add(poff));
                        }

                        let w0l = vld1q_s8(p0.add(2).cast::<i8>());
                        let w0h = vld1q_s8(p0.add(18).cast::<i8>());
                        let w1l = vld1q_s8(p1.add(2).cast::<i8>());
                        let w1h = vld1q_s8(p1.add(18).cast::<i8>());
                        let w2l = vld1q_s8(p2.add(2).cast::<i8>());
                        let w2h = vld1q_s8(p2.add(18).cast::<i8>());
                        let w3l = vld1q_s8(p3.add(2).cast::<i8>());
                        let w3h = vld1q_s8(p3.add(18).cast::<i8>());
                        let dw = read_q8_scales_4(p0, p1, p2, p3);

                        dotprod_row_step!(x0, s0, b, xoff, w0l, w0h, w1l, w1h, w2l, w2h, w3l, w3h, dw, acc0);
                        dotprod_row_step!(x1, s1, b, xoff, w0l, w0h, w1l, w1h, w2l, w2h, w3l, w3h, dw, acc1);

                        boff += Q8_0_BLOCK_BYTES;
                        xoff += Q8_0_BLOCK_ELEMS;
                    }

                    if let Some(bv) = b_vec {
                        acc0 = vaddq_f32(acc0, bv);
                        acc1 = vaddq_f32(acc1, bv);
                    }
                    let o0 = out_ptr.add(mi * n + ni);
                    vst1q_f32(o0, acc0);
                    vst1q_f32(o0.add(n), acc1);
                    mi += 2;
                }

                // 1x4 tail
                if mi < m_end {
                    let x0 = x_qs.add(mi * k);
                    let s0 = x_scales.add(mi * nb);
                    let mut acc = vdupq_n_f32(0.0);

                    let mut boff = 0usize;
                    let mut xoff = 0usize;
                    for b in 0..nb {
                        let p0 = w0.add(boff);
                        let p1 = w1.add(boff);
                        let p2 = w2.add(boff);
                        let p3 = w3.add(boff);

                        if b + Q8_PREFETCH_BLOCKS < nb {
                            let poff = Q8_PREFETCH_BLOCKS * Q8_0_BLOCK_BYTES;
                            prefetch_l1(p0.add(poff));
                            prefetch_l1(p1.add(poff));
                            prefetch_l1(p2.add(poff));
                            prefetch_l1(p3.add(poff));
                        }

                        let xp = x0.add(xoff);
                        let a0 = vld1q_s8(xp);
                        let a1 = vld1q_s8(xp.add(16));
                        let dx = *s0.add(b);
                        let t0 = vdotq_s32(
                            vdotq_s32(zero, vld1q_s8(p0.add(2).cast::<i8>()), a0),
                            vld1q_s8(p0.add(18).cast::<i8>()),
                            a1,
                        );
                        let t1 = vdotq_s32(
                            vdotq_s32(zero, vld1q_s8(p1.add(2).cast::<i8>()), a0),
                            vld1q_s8(p1.add(18).cast::<i8>()),
                            a1,
                        );
                        let t2 = vdotq_s32(
                            vdotq_s32(zero, vld1q_s8(p2.add(2).cast::<i8>()), a0),
                            vld1q_s8(p2.add(18).cast::<i8>()),
                            a1,
                        );
                        let t3 = vdotq_s32(
                            vdotq_s32(zero, vld1q_s8(p3.add(2).cast::<i8>()), a0),
                            vld1q_s8(p3.add(18).cast::<i8>()),
                            a1,
                        );
                        let sums = reduce_4_s32(t0, t1, t2, t3);
                        let dw = read_q8_scales_4(p0, p1, p2, p3);
                        acc = vfmaq_f32(
                            acc,
                            vcvtq_f32_s32(sums),
                            vmulq_f32(dw, vdupq_n_f32(dx)),
                        );

                        boff += Q8_0_BLOCK_BYTES;
                        xoff += Q8_0_BLOCK_ELEMS;
                    }

                    if let Some(bv) = b_vec {
                        acc = vaddq_f32(acc, bv);
                    }
                    vst1q_f32(out_ptr.add(mi * n + ni), acc);
                }

                ni += 4;
            }

            // `m x 1` tail
            while ni < n_end {
                let w_row = w_ptr.add(ni * row_bytes);
                let bv = bias.map_or(0.0, |bp| *bp.add(ni));
                for mi in m0..m_end {
                    let xs = x_scales.add(mi * nb);
                    let xqs = x_qs.add(mi * k);
                    *out_ptr.add(mi * n + ni) = dot_q8_0_row_dotprod(xs, xqs, w_row, nb) + bv;
                }
                ni += 1;
            }

            m0 = m_end;
        }
    }
}

// ============================================================================
// 3. Q8_0 `dotprod` 8-Row GEMV Kernel (`m == 1`)
// ============================================================================

/// 8-row unrolled ARM64 `dotprod` Q8_0 GEMV kernel with hardware `read_q8_scales_4`
/// and `prfm` prefetching, plus 4-row and 1-row tails.
#[target_feature(enable = "dotprod")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn linear_q8_0_gemv_dotprod(
    x_scales: *const f32,
    x_qs: *const i8,
    w_ptr: *const u8,
    bias: Option<*const f32>,
    nb: usize,
    n0: usize,
    n_end: usize,
    out_ptr: *mut f32,
) {
    unsafe {
        let row_bytes = nb * Q8_0_BLOCK_BYTES;
        let zero = vdupq_n_s32(0);

        let mut ni = n0;
        // 8-row main loop
        while ni + 8 <= n_end {
            let w0 = w_ptr.add(ni * row_bytes);
            let w1 = w0.add(row_bytes);
            let w2 = w1.add(row_bytes);
            let w3 = w2.add(row_bytes);
            let w4 = w3.add(row_bytes);
            let w5 = w4.add(row_bytes);
            let w6 = w5.add(row_bytes);
            let w7 = w6.add(row_bytes);

            let mut acc0 = vdupq_n_f32(0.0);
            let mut acc1 = vdupq_n_f32(0.0);
            let mut boff = 0usize;
            let mut xoff = 0usize;

            for b in 0..nb {
                let p0 = w0.add(boff);
                let p1 = w1.add(boff);
                let p2 = w2.add(boff);
                let p3 = w3.add(boff);
                let p4 = w4.add(boff);
                let p5 = w5.add(boff);
                let p6 = w6.add(boff);
                let p7 = w7.add(boff);

                if b + Q8_PREFETCH_BLOCKS < nb {
                    let poff = Q8_PREFETCH_BLOCKS * Q8_0_BLOCK_BYTES;
                    prefetch_l1(p0.add(poff));
                    prefetch_l1(p1.add(poff));
                    prefetch_l1(p2.add(poff));
                    prefetch_l1(p3.add(poff));
                    prefetch_l1(p4.add(poff));
                    prefetch_l1(p5.add(poff));
                    prefetch_l1(p6.add(poff));
                    prefetch_l1(p7.add(poff));
                }

                let xp = x_qs.add(xoff);
                let x0 = vld1q_s8(xp);
                let x1 = vld1q_s8(xp.add(16));
                let dx_vec = vdupq_n_f32(*x_scales.add(b));

                let s0 = vdotq_s32(
                    vdotq_s32(zero, vld1q_s8(p0.add(2).cast::<i8>()), x0),
                    vld1q_s8(p0.add(18).cast::<i8>()),
                    x1,
                );
                let s1 = vdotq_s32(
                    vdotq_s32(zero, vld1q_s8(p1.add(2).cast::<i8>()), x0),
                    vld1q_s8(p1.add(18).cast::<i8>()),
                    x1,
                );
                let s2 = vdotq_s32(
                    vdotq_s32(zero, vld1q_s8(p2.add(2).cast::<i8>()), x0),
                    vld1q_s8(p2.add(18).cast::<i8>()),
                    x1,
                );
                let s3 = vdotq_s32(
                    vdotq_s32(zero, vld1q_s8(p3.add(2).cast::<i8>()), x0),
                    vld1q_s8(p3.add(18).cast::<i8>()),
                    x1,
                );
                let sums0 = reduce_4_s32(s0, s1, s2, s3);
                let dw0 = read_q8_scales_4(p0, p1, p2, p3);
                acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(sums0), vmulq_f32(dw0, dx_vec));

                let s4 = vdotq_s32(
                    vdotq_s32(zero, vld1q_s8(p4.add(2).cast::<i8>()), x0),
                    vld1q_s8(p4.add(18).cast::<i8>()),
                    x1,
                );
                let s5 = vdotq_s32(
                    vdotq_s32(zero, vld1q_s8(p5.add(2).cast::<i8>()), x0),
                    vld1q_s8(p5.add(18).cast::<i8>()),
                    x1,
                );
                let s6 = vdotq_s32(
                    vdotq_s32(zero, vld1q_s8(p6.add(2).cast::<i8>()), x0),
                    vld1q_s8(p6.add(18).cast::<i8>()),
                    x1,
                );
                let s7 = vdotq_s32(
                    vdotq_s32(zero, vld1q_s8(p7.add(2).cast::<i8>()), x0),
                    vld1q_s8(p7.add(18).cast::<i8>()),
                    x1,
                );
                let sums1 = reduce_4_s32(s4, s5, s6, s7);
                let dw1 = read_q8_scales_4(p4, p5, p6, p7);
                acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(sums1), vmulq_f32(dw1, dx_vec));

                boff += Q8_0_BLOCK_BYTES;
                xoff += Q8_0_BLOCK_ELEMS;
            }

            if let Some(bp) = bias {
                acc0 = vaddq_f32(acc0, vld1q_f32(bp.add(ni)));
                acc1 = vaddq_f32(acc1, vld1q_f32(bp.add(ni + 4)));
            }
            vst1q_f32(out_ptr.add(ni), acc0);
            vst1q_f32(out_ptr.add(ni + 4), acc1);
            ni += 8;
        }

        // 4-row tail
        if ni + 4 <= n_end {
            let w0 = w_ptr.add(ni * row_bytes);
            let w1 = w0.add(row_bytes);
            let w2 = w1.add(row_bytes);
            let w3 = w2.add(row_bytes);

            let mut acc = vdupq_n_f32(0.0);
            let mut boff = 0usize;
            let mut xoff = 0usize;
            for b in 0..nb {
                let p0 = w0.add(boff);
                let p1 = w1.add(boff);
                let p2 = w2.add(boff);
                let p3 = w3.add(boff);

                if b + Q8_PREFETCH_BLOCKS < nb {
                    let poff = Q8_PREFETCH_BLOCKS * Q8_0_BLOCK_BYTES;
                    prefetch_l1(p0.add(poff));
                    prefetch_l1(p1.add(poff));
                    prefetch_l1(p2.add(poff));
                    prefetch_l1(p3.add(poff));
                }

                let xp = x_qs.add(xoff);
                let x0 = vld1q_s8(xp);
                let x1 = vld1q_s8(xp.add(16));
                let dx_vec = vdupq_n_f32(*x_scales.add(b));

                let s0 = vdotq_s32(
                    vdotq_s32(zero, vld1q_s8(p0.add(2).cast::<i8>()), x0),
                    vld1q_s8(p0.add(18).cast::<i8>()),
                    x1,
                );
                let s1 = vdotq_s32(
                    vdotq_s32(zero, vld1q_s8(p1.add(2).cast::<i8>()), x0),
                    vld1q_s8(p1.add(18).cast::<i8>()),
                    x1,
                );
                let s2 = vdotq_s32(
                    vdotq_s32(zero, vld1q_s8(p2.add(2).cast::<i8>()), x0),
                    vld1q_s8(p2.add(18).cast::<i8>()),
                    x1,
                );
                let s3 = vdotq_s32(
                    vdotq_s32(zero, vld1q_s8(p3.add(2).cast::<i8>()), x0),
                    vld1q_s8(p3.add(18).cast::<i8>()),
                    x1,
                );
                let sums = reduce_4_s32(s0, s1, s2, s3);
                let dw = read_q8_scales_4(p0, p1, p2, p3);
                acc = vfmaq_f32(acc, vcvtq_f32_s32(sums), vmulq_f32(dw, dx_vec));

                boff += Q8_0_BLOCK_BYTES;
                xoff += Q8_0_BLOCK_ELEMS;
            }

            if let Some(bp) = bias {
                acc = vaddq_f32(acc, vld1q_f32(bp.add(ni)));
            }
            vst1q_f32(out_ptr.add(ni), acc);
            ni += 4;
        }

        // 1-row tail
        while ni < n_end {
            let w_row = w_ptr.add(ni * row_bytes);
            let bv = bias.map_or(0.0, |bp| *bp.add(ni));
            *out_ptr.add(ni) = dot_q8_0_row_dotprod(x_scales, x_qs, w_row, nb) + bv;
            ni += 1;
        }
    }
}

// ============================================================================
// 4. Q8_0 NEON 4-Row GEMV Kernel (No `dotprod`)
// ============================================================================

/// 4-row unrolled ARM64 NEON Q8_0 GEMV fallback kernel (no `dotprod`),
/// using hardware `read_q8_scales_4` and `prfm` prefetching, plus 1-row tail.
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn linear_q8_0_gemv_neon(
    x_scales: *const f32,
    x_qs: *const i8,
    w_ptr: *const u8,
    bias: Option<*const f32>,
    nb: usize,
    n0: usize,
    n_end: usize,
    out_ptr: *mut f32,
) {
    unsafe {
        let row_bytes = nb * Q8_0_BLOCK_BYTES;

        let mut ni = n0;
        while ni + 4 <= n_end {
            let w0 = w_ptr.add(ni * row_bytes);
            let w1 = w0.add(row_bytes);
            let w2 = w1.add(row_bytes);
            let w3 = w2.add(row_bytes);

            let mut acc = vdupq_n_f32(0.0);
            let mut boff = 0usize;
            let mut xoff = 0usize;
            for b in 0..nb {
                let p0 = w0.add(boff);
                let p1 = w1.add(boff);
                let p2 = w2.add(boff);
                let p3 = w3.add(boff);

                if b + Q8_PREFETCH_BLOCKS < nb {
                    let poff = Q8_PREFETCH_BLOCKS * Q8_0_BLOCK_BYTES;
                    prefetch_l1(p0.add(poff));
                    prefetch_l1(p1.add(poff));
                    prefetch_l1(p2.add(poff));
                    prefetch_l1(p3.add(poff));
                }

                let xp = x_qs.add(xoff);
                let x0 = vld1_s8(xp);
                let x1 = vld1_s8(xp.add(8));
                let x2 = vld1_s8(xp.add(16));
                let x3 = vld1_s8(xp.add(24));
                let dx_vec = vdupq_n_f32(*x_scales.add(b));

                macro_rules! row_dot_neon {
                    ($p:expr) => {{
                        let qp = $p.add(2).cast::<i8>();
                        let mut s = vpaddlq_s16(vmull_s8(vld1_s8(qp), x0));
                        s = vpadalq_s16(s, vmull_s8(vld1_s8(qp.add(8)), x1));
                        s = vpadalq_s16(s, vmull_s8(vld1_s8(qp.add(16)), x2));
                        s = vpadalq_s16(s, vmull_s8(vld1_s8(qp.add(24)), x3));
                        s
                    }};
                }

                let s0 = row_dot_neon!(p0);
                let s1 = row_dot_neon!(p1);
                let s2 = row_dot_neon!(p2);
                let s3 = row_dot_neon!(p3);
                let sums = reduce_4_s32(s0, s1, s2, s3);
                let dw = read_q8_scales_4(p0, p1, p2, p3);
                acc = vfmaq_f32(acc, vcvtq_f32_s32(sums), vmulq_f32(dw, dx_vec));

                boff += Q8_0_BLOCK_BYTES;
                xoff += Q8_0_BLOCK_ELEMS;
            }

            if let Some(bp) = bias {
                acc = vaddq_f32(acc, vld1q_f32(bp.add(ni)));
            }
            vst1q_f32(out_ptr.add(ni), acc);
            ni += 4;
        }

        while ni < n_end {
            let w_row = w_ptr.add(ni * row_bytes);
            let bv = bias.map_or(0.0, |bp| *bp.add(ni));
            *out_ptr.add(ni) = dot_q8_0_row_neon(x_scales, x_qs, w_row, nb) + bv;
            ni += 1;
        }
    }
}

// ============================================================================
// 5. F32 NEON 4x4 GEMM Kernel (with Strided-X Support)
// ============================================================================

#[inline]
#[target_feature(enable = "neon")]
unsafe fn dot_f32_row_neon(a: *const f32, b: *const f32, len: usize) -> f32 {
    unsafe {
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let mut kk = 0usize;
        while kk + 8 <= len {
            acc0 = vfmaq_f32(acc0, vld1q_f32(a.add(kk)), vld1q_f32(b.add(kk)));
            acc1 = vfmaq_f32(acc1, vld1q_f32(a.add(kk + 4)), vld1q_f32(b.add(kk + 4)));
            kk += 8;
        }
        if kk + 4 <= len {
            acc0 = vfmaq_f32(acc0, vld1q_f32(a.add(kk)), vld1q_f32(b.add(kk)));
            kk += 4;
        }
        let mut sum = vaddvq_f32(vaddq_f32(acc0, acc1));
        while kk < len {
            sum += *a.add(kk) * *b.add(kk);
            kk += 1;
        }
        sum
    }
}

/// ARM64 NEON `4x4` F32 GEMM kernel with `MB = 64` M-blocking, `vpaddq_f32` pairwise reductions,
/// `prfm` prefetching, and arbitrary `x_row_stride` (enables zero-im2col strided conv1).
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn linear_f32_gemm_neon(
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
    unsafe {
        let mut m0 = 0usize;
        while m0 < m {
            let m_end = (m0 + MB).min(m);

            let mut ni = n0;
            while ni + 4 <= n_end {
                let w0 = w_ptr.add(ni * k);
                let w1 = w0.add(k);
                let w2 = w1.add(k);
                let w3 = w2.add(k);
                let b_vec = bias.map(|bp| vld1q_f32(bp.add(ni)));

                let mut mi = m0;

                // 4x4 main tile
                while mi + 4 <= m_end {
                    let x0 = x_ptr.add(mi * x_row_stride);
                    let x1 = x0.add(x_row_stride);
                    let x2 = x1.add(x_row_stride);
                    let x3 = x2.add(x_row_stride);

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

                    let mut kk = 0usize;
                    while kk + 8 <= k {
                        if kk + F_PREFETCH_ELEMS < k {
                            let pf = kk + F_PREFETCH_ELEMS;
                            prefetch_l1(w0.add(pf).cast::<u8>());
                            prefetch_l1(w1.add(pf).cast::<u8>());
                            prefetch_l1(w2.add(pf).cast::<u8>());
                            prefetch_l1(w3.add(pf).cast::<u8>());
                        }

                        // First 4 elements
                        let vw0 = vld1q_f32(w0.add(kk));
                        let vw1 = vld1q_f32(w1.add(kk));
                        let vw2 = vld1q_f32(w2.add(kk));
                        let vw3 = vld1q_f32(w3.add(kk));

                        let vx0 = vld1q_f32(x0.add(kk));
                        a00 = vfmaq_f32(a00, vx0, vw0);
                        a01 = vfmaq_f32(a01, vx0, vw1);
                        a02 = vfmaq_f32(a02, vx0, vw2);
                        a03 = vfmaq_f32(a03, vx0, vw3);

                        let vx1 = vld1q_f32(x1.add(kk));
                        a10 = vfmaq_f32(a10, vx1, vw0);
                        a11 = vfmaq_f32(a11, vx1, vw1);
                        a12 = vfmaq_f32(a12, vx1, vw2);
                        a13 = vfmaq_f32(a13, vx1, vw3);

                        let vx2 = vld1q_f32(x2.add(kk));
                        a20 = vfmaq_f32(a20, vx2, vw0);
                        a21 = vfmaq_f32(a21, vx2, vw1);
                        a22 = vfmaq_f32(a22, vx2, vw2);
                        a23 = vfmaq_f32(a23, vx2, vw3);

                        let vx3 = vld1q_f32(x3.add(kk));
                        a30 = vfmaq_f32(a30, vx3, vw0);
                        a31 = vfmaq_f32(a31, vx3, vw1);
                        a32 = vfmaq_f32(a32, vx3, vw2);
                        a33 = vfmaq_f32(a33, vx3, vw3);

                        // Next 4 elements
                        let vw0 = vld1q_f32(w0.add(kk + 4));
                        let vw1 = vld1q_f32(w1.add(kk + 4));
                        let vw2 = vld1q_f32(w2.add(kk + 4));
                        let vw3 = vld1q_f32(w3.add(kk + 4));

                        let vx0 = vld1q_f32(x0.add(kk + 4));
                        a00 = vfmaq_f32(a00, vx0, vw0);
                        a01 = vfmaq_f32(a01, vx0, vw1);
                        a02 = vfmaq_f32(a02, vx0, vw2);
                        a03 = vfmaq_f32(a03, vx0, vw3);

                        let vx1 = vld1q_f32(x1.add(kk + 4));
                        a10 = vfmaq_f32(a10, vx1, vw0);
                        a11 = vfmaq_f32(a11, vx1, vw1);
                        a12 = vfmaq_f32(a12, vx1, vw2);
                        a13 = vfmaq_f32(a13, vx1, vw3);

                        let vx2 = vld1q_f32(x2.add(kk + 4));
                        a20 = vfmaq_f32(a20, vx2, vw0);
                        a21 = vfmaq_f32(a21, vx2, vw1);
                        a22 = vfmaq_f32(a22, vx2, vw2);
                        a23 = vfmaq_f32(a23, vx2, vw3);

                        let vx3 = vld1q_f32(x3.add(kk + 4));
                        a30 = vfmaq_f32(a30, vx3, vw0);
                        a31 = vfmaq_f32(a31, vx3, vw1);
                        a32 = vfmaq_f32(a32, vx3, vw2);
                        a33 = vfmaq_f32(a33, vx3, vw3);

                        kk += 8;
                    }

                    if kk + 4 <= k {
                        let vw0 = vld1q_f32(w0.add(kk));
                        let vw1 = vld1q_f32(w1.add(kk));
                        let vw2 = vld1q_f32(w2.add(kk));
                        let vw3 = vld1q_f32(w3.add(kk));

                        let vx0 = vld1q_f32(x0.add(kk));
                        a00 = vfmaq_f32(a00, vx0, vw0);
                        a01 = vfmaq_f32(a01, vx0, vw1);
                        a02 = vfmaq_f32(a02, vx0, vw2);
                        a03 = vfmaq_f32(a03, vx0, vw3);

                        let vx1 = vld1q_f32(x1.add(kk));
                        a10 = vfmaq_f32(a10, vx1, vw0);
                        a11 = vfmaq_f32(a11, vx1, vw1);
                        a12 = vfmaq_f32(a12, vx1, vw2);
                        a13 = vfmaq_f32(a13, vx1, vw3);

                        let vx2 = vld1q_f32(x2.add(kk));
                        a20 = vfmaq_f32(a20, vx2, vw0);
                        a21 = vfmaq_f32(a21, vx2, vw1);
                        a22 = vfmaq_f32(a22, vx2, vw2);
                        a23 = vfmaq_f32(a23, vx2, vw3);

                        let vx3 = vld1q_f32(x3.add(kk));
                        a30 = vfmaq_f32(a30, vx3, vw0);
                        a31 = vfmaq_f32(a31, vx3, vw1);
                        a32 = vfmaq_f32(a32, vx3, vw2);
                        a33 = vfmaq_f32(a33, vx3, vw3);

                        kk += 4;
                    }

                    let mut r0 = reduce_4_f32(a00, a01, a02, a03);
                    let mut r1 = reduce_4_f32(a10, a11, a12, a13);
                    let mut r2 = reduce_4_f32(a20, a21, a22, a23);
                    let mut r3 = reduce_4_f32(a30, a31, a32, a33);

                    if kk < k {
                        let mut t0 = [0.0f32; 4];
                        let mut t1 = [0.0f32; 4];
                        let mut t2 = [0.0f32; 4];
                        let mut t3 = [0.0f32; 4];
                        while kk < k {
                            let sw0 = *w0.add(kk);
                            let sw1 = *w1.add(kk);
                            let sw2 = *w2.add(kk);
                            let sw3 = *w3.add(kk);
                            let sx0 = *x0.add(kk);
                            let sx1 = *x1.add(kk);
                            let sx2 = *x2.add(kk);
                            let sx3 = *x3.add(kk);
                            t0[0] += sx0 * sw0;
                            t0[1] += sx0 * sw1;
                            t0[2] += sx0 * sw2;
                            t0[3] += sx0 * sw3;
                            t1[0] += sx1 * sw0;
                            t1[1] += sx1 * sw1;
                            t1[2] += sx1 * sw2;
                            t1[3] += sx1 * sw3;
                            t2[0] += sx2 * sw0;
                            t2[1] += sx2 * sw1;
                            t2[2] += sx2 * sw2;
                            t2[3] += sx2 * sw3;
                            t3[0] += sx3 * sw0;
                            t3[1] += sx3 * sw1;
                            t3[2] += sx3 * sw2;
                            t3[3] += sx3 * sw3;
                            kk += 1;
                        }
                        r0 = vaddq_f32(r0, vld1q_f32(t0.as_ptr()));
                        r1 = vaddq_f32(r1, vld1q_f32(t1.as_ptr()));
                        r2 = vaddq_f32(r2, vld1q_f32(t2.as_ptr()));
                        r3 = vaddq_f32(r3, vld1q_f32(t3.as_ptr()));
                    }

                    if let Some(bv) = b_vec {
                        r0 = vaddq_f32(r0, bv);
                        r1 = vaddq_f32(r1, bv);
                        r2 = vaddq_f32(r2, bv);
                        r3 = vaddq_f32(r3, bv);
                    }
                    let o0 = out_ptr.add(mi * n + ni);
                    vst1q_f32(o0, r0);
                    vst1q_f32(o0.add(n), r1);
                    vst1q_f32(o0.add(2 * n), r2);
                    vst1q_f32(o0.add(3 * n), r3);
                    mi += 4;
                }

                // 2x4 tail
                if mi + 2 <= m_end {
                    let x0 = x_ptr.add(mi * x_row_stride);
                    let x1 = x0.add(x_row_stride);

                    let mut a00 = vdupq_n_f32(0.0);
                    let mut a01 = vdupq_n_f32(0.0);
                    let mut a02 = vdupq_n_f32(0.0);
                    let mut a03 = vdupq_n_f32(0.0);
                    let mut a10 = vdupq_n_f32(0.0);
                    let mut a11 = vdupq_n_f32(0.0);
                    let mut a12 = vdupq_n_f32(0.0);
                    let mut a13 = vdupq_n_f32(0.0);

                    let mut kk = 0usize;
                    while kk + 4 <= k {
                        let vw0 = vld1q_f32(w0.add(kk));
                        let vw1 = vld1q_f32(w1.add(kk));
                        let vw2 = vld1q_f32(w2.add(kk));
                        let vw3 = vld1q_f32(w3.add(kk));

                        let vx0 = vld1q_f32(x0.add(kk));
                        a00 = vfmaq_f32(a00, vx0, vw0);
                        a01 = vfmaq_f32(a01, vx0, vw1);
                        a02 = vfmaq_f32(a02, vx0, vw2);
                        a03 = vfmaq_f32(a03, vx0, vw3);

                        let vx1 = vld1q_f32(x1.add(kk));
                        a10 = vfmaq_f32(a10, vx1, vw0);
                        a11 = vfmaq_f32(a11, vx1, vw1);
                        a12 = vfmaq_f32(a12, vx1, vw2);
                        a13 = vfmaq_f32(a13, vx1, vw3);
                        kk += 4;
                    }

                    let mut r0 = reduce_4_f32(a00, a01, a02, a03);
                    let mut r1 = reduce_4_f32(a10, a11, a12, a13);
                    if kk < k {
                        let mut t0 = [0.0f32; 4];
                        let mut t1 = [0.0f32; 4];
                        while kk < k {
                            let sw0 = *w0.add(kk);
                            let sw1 = *w1.add(kk);
                            let sw2 = *w2.add(kk);
                            let sw3 = *w3.add(kk);
                            let sx0 = *x0.add(kk);
                            let sx1 = *x1.add(kk);
                            t0[0] += sx0 * sw0;
                            t0[1] += sx0 * sw1;
                            t0[2] += sx0 * sw2;
                            t0[3] += sx0 * sw3;
                            t1[0] += sx1 * sw0;
                            t1[1] += sx1 * sw1;
                            t1[2] += sx1 * sw2;
                            t1[3] += sx1 * sw3;
                            kk += 1;
                        }
                        r0 = vaddq_f32(r0, vld1q_f32(t0.as_ptr()));
                        r1 = vaddq_f32(r1, vld1q_f32(t1.as_ptr()));
                    }
                    if let Some(bv) = b_vec {
                        r0 = vaddq_f32(r0, bv);
                        r1 = vaddq_f32(r1, bv);
                    }
                    let o0 = out_ptr.add(mi * n + ni);
                    vst1q_f32(o0, r0);
                    vst1q_f32(o0.add(n), r1);
                    mi += 2;
                }

                // 1x4 tail
                if mi < m_end {
                    let x0 = x_ptr.add(mi * x_row_stride);
                    let mut a0 = vdupq_n_f32(0.0);
                    let mut a1 = vdupq_n_f32(0.0);
                    let mut a2 = vdupq_n_f32(0.0);
                    let mut a3 = vdupq_n_f32(0.0);

                    let mut kk = 0usize;
                    while kk + 4 <= k {
                        let vx = vld1q_f32(x0.add(kk));
                        a0 = vfmaq_f32(a0, vx, vld1q_f32(w0.add(kk)));
                        a1 = vfmaq_f32(a1, vx, vld1q_f32(w1.add(kk)));
                        a2 = vfmaq_f32(a2, vx, vld1q_f32(w2.add(kk)));
                        a3 = vfmaq_f32(a3, vx, vld1q_f32(w3.add(kk)));
                        kk += 4;
                    }
                    let mut r0 = reduce_4_f32(a0, a1, a2, a3);
                    if kk < k {
                        let mut t0 = [0.0f32; 4];
                        while kk < k {
                            let sx = *x0.add(kk);
                            t0[0] += sx * *w0.add(kk);
                            t0[1] += sx * *w1.add(kk);
                            t0[2] += sx * *w2.add(kk);
                            t0[3] += sx * *w3.add(kk);
                            kk += 1;
                        }
                        r0 = vaddq_f32(r0, vld1q_f32(t0.as_ptr()));
                    }
                    if let Some(bv) = b_vec {
                        r0 = vaddq_f32(r0, bv);
                    }
                    vst1q_f32(out_ptr.add(mi * n + ni), r0);
                }

                ni += 4;
            }

            // `m x 1` tail
            while ni < n_end {
                let w0 = w_ptr.add(ni * k);
                let bv = bias.map_or(0.0, |bp| *bp.add(ni));
                for mi in m0..m_end {
                    let x0 = x_ptr.add(mi * x_row_stride);
                    *out_ptr.add(mi * n + ni) = dot_f32_row_neon(x0, w0, k) + bv;
                }
                ni += 1;
            }

            m0 = m_end;
        }
    }
}

// ============================================================================
// 6 & 7. F16 / BF16 NEON 4x4 GEMM Kernels (Shared Generic Macro)
// ============================================================================

macro_rules! impl_half_gemm_neon {
    (
        $fn_name:ident,
        $load8:ident,
        $load4:ident,
        $load1_scalar:ident
    ) => {
        #[target_feature(enable = "neon")]
        #[allow(clippy::too_many_arguments)]
        pub(crate) unsafe fn $fn_name(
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
            unsafe {
                let row_bytes = k * 2;
                let mut m0 = 0usize;
                while m0 < m {
                    let m_end = (m0 + MB).min(m);

                    let mut ni = n0;
                    while ni + 4 <= n_end {
                        let w0 = w_ptr.add(ni * row_bytes);
                        let w1 = w0.add(row_bytes);
                        let w2 = w1.add(row_bytes);
                        let w3 = w2.add(row_bytes);
                        let b_vec = bias.map(|bp| vld1q_f32(bp.add(ni)));

                        let mut mi = m0;

                        // 4x4 main tile (`kk += 8` using `fcvtl`/`fcvtl2` or `shll`/`shll2`)
                        while mi + 4 <= m_end {
                            let x0 = x_ptr.add(mi * k);
                            let x1 = x0.add(k);
                            let x2 = x1.add(k);
                            let x3 = x2.add(k);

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

                            let mut kk = 0usize;
                            while kk + 8 <= k {
                                let boff = kk * 2;
                                if kk + F_PREFETCH_ELEMS < k {
                                    let poff = (kk + F_PREFETCH_ELEMS) * 2;
                                    prefetch_l1(w0.add(poff));
                                    prefetch_l1(w1.add(poff));
                                    prefetch_l1(w2.add(poff));
                                    prefetch_l1(w3.add(poff));
                                }

                                let (w0l, w0h) = $load8(w0.add(boff));
                                let (w1l, w1h) = $load8(w1.add(boff));
                                let (w2l, w2h) = $load8(w2.add(boff));
                                let (w3l, w3h) = $load8(w3.add(boff));

                                // Consume `lo` half first, then `hi` half using one `vx` row at a time
                                // to keep live vector registers <= 25 with zero stack spills.
                                let vx0_lo = vld1q_f32(x0.add(kk));
                                a00 = vfmaq_f32(a00, vx0_lo, w0l);
                                a01 = vfmaq_f32(a01, vx0_lo, w1l);
                                a02 = vfmaq_f32(a02, vx0_lo, w2l);
                                a03 = vfmaq_f32(a03, vx0_lo, w3l);
                                let vx1_lo = vld1q_f32(x1.add(kk));
                                a10 = vfmaq_f32(a10, vx1_lo, w0l);
                                a11 = vfmaq_f32(a11, vx1_lo, w1l);
                                a12 = vfmaq_f32(a12, vx1_lo, w2l);
                                a13 = vfmaq_f32(a13, vx1_lo, w3l);
                                let vx2_lo = vld1q_f32(x2.add(kk));
                                a20 = vfmaq_f32(a20, vx2_lo, w0l);
                                a21 = vfmaq_f32(a21, vx2_lo, w1l);
                                a22 = vfmaq_f32(a22, vx2_lo, w2l);
                                a23 = vfmaq_f32(a23, vx2_lo, w3l);
                                let vx3_lo = vld1q_f32(x3.add(kk));
                                a30 = vfmaq_f32(a30, vx3_lo, w0l);
                                a31 = vfmaq_f32(a31, vx3_lo, w1l);
                                a32 = vfmaq_f32(a32, vx3_lo, w2l);
                                a33 = vfmaq_f32(a33, vx3_lo, w3l);

                                let vx0_hi = vld1q_f32(x0.add(kk + 4));
                                a00 = vfmaq_f32(a00, vx0_hi, w0h);
                                a01 = vfmaq_f32(a01, vx0_hi, w1h);
                                a02 = vfmaq_f32(a02, vx0_hi, w2h);
                                a03 = vfmaq_f32(a03, vx0_hi, w3h);
                                let vx1_hi = vld1q_f32(x1.add(kk + 4));
                                a10 = vfmaq_f32(a10, vx1_hi, w0h);
                                a11 = vfmaq_f32(a11, vx1_hi, w1h);
                                a12 = vfmaq_f32(a12, vx1_hi, w2h);
                                a13 = vfmaq_f32(a13, vx1_hi, w3h);
                                let vx2_hi = vld1q_f32(x2.add(kk + 4));
                                a20 = vfmaq_f32(a20, vx2_hi, w0h);
                                a21 = vfmaq_f32(a21, vx2_hi, w1h);
                                a22 = vfmaq_f32(a22, vx2_hi, w2h);
                                a23 = vfmaq_f32(a23, vx2_hi, w3h);
                                let vx3_hi = vld1q_f32(x3.add(kk + 4));
                                a30 = vfmaq_f32(a30, vx3_hi, w0h);
                                a31 = vfmaq_f32(a31, vx3_hi, w1h);
                                a32 = vfmaq_f32(a32, vx3_hi, w2h);
                                a33 = vfmaq_f32(a33, vx3_hi, w3h);

                                kk += 8;
                            }

                            if kk + 4 <= k {
                                let boff = kk * 2;
                                let vx0 = vld1q_f32(x0.add(kk));
                                let vx1 = vld1q_f32(x1.add(kk));
                                let vx2 = vld1q_f32(x2.add(kk));
                                let vx3 = vld1q_f32(x3.add(kk));

                                let vw0 = $load4(w0.add(boff));
                                a00 = vfmaq_f32(a00, vx0, vw0);
                                a10 = vfmaq_f32(a10, vx1, vw0);
                                a20 = vfmaq_f32(a20, vx2, vw0);
                                a30 = vfmaq_f32(a30, vx3, vw0);

                                let vw1 = $load4(w1.add(boff));
                                a01 = vfmaq_f32(a01, vx0, vw1);
                                a11 = vfmaq_f32(a11, vx1, vw1);
                                a21 = vfmaq_f32(a21, vx2, vw1);
                                a31 = vfmaq_f32(a31, vx3, vw1);

                                let vw2 = $load4(w2.add(boff));
                                a02 = vfmaq_f32(a02, vx0, vw2);
                                a12 = vfmaq_f32(a12, vx1, vw2);
                                a22 = vfmaq_f32(a22, vx2, vw2);
                                a32 = vfmaq_f32(a32, vx3, vw2);

                                let vw3 = $load4(w3.add(boff));
                                a03 = vfmaq_f32(a03, vx0, vw3);
                                a13 = vfmaq_f32(a13, vx1, vw3);
                                a23 = vfmaq_f32(a23, vx2, vw3);
                                a33 = vfmaq_f32(a33, vx3, vw3);

                                kk += 4;
                            }

                            let mut r0 = reduce_4_f32(a00, a01, a02, a03);
                            let mut r1 = reduce_4_f32(a10, a11, a12, a13);
                            let mut r2 = reduce_4_f32(a20, a21, a22, a23);
                            let mut r3 = reduce_4_f32(a30, a31, a32, a33);

                            if kk < k {
                                let mut t0 = [0.0f32; 4];
                                let mut t1 = [0.0f32; 4];
                                let mut t2 = [0.0f32; 4];
                                let mut t3 = [0.0f32; 4];
                                while kk < k {
                                    let boff = kk * 2;
                                    let sw0 = $load1_scalar(ptr::read_unaligned(w0.add(boff).cast::<u16>()));
                                    let sw1 = $load1_scalar(ptr::read_unaligned(w1.add(boff).cast::<u16>()));
                                    let sw2 = $load1_scalar(ptr::read_unaligned(w2.add(boff).cast::<u16>()));
                                    let sw3 = $load1_scalar(ptr::read_unaligned(w3.add(boff).cast::<u16>()));
                                    let sx0 = *x0.add(kk);
                                    let sx1 = *x1.add(kk);
                                    let sx2 = *x2.add(kk);
                                    let sx3 = *x3.add(kk);
                                    t0[0] += sx0 * sw0;
                                    t0[1] += sx0 * sw1;
                                    t0[2] += sx0 * sw2;
                                    t0[3] += sx0 * sw3;
                                    t1[0] += sx1 * sw0;
                                    t1[1] += sx1 * sw1;
                                    t1[2] += sx1 * sw2;
                                    t1[3] += sx1 * sw3;
                                    t2[0] += sx2 * sw0;
                                    t2[1] += sx2 * sw1;
                                    t2[2] += sx2 * sw2;
                                    t2[3] += sx2 * sw3;
                                    t3[0] += sx3 * sw0;
                                    t3[1] += sx3 * sw1;
                                    t3[2] += sx3 * sw2;
                                    t3[3] += sx3 * sw3;
                                    kk += 1;
                                }
                                r0 = vaddq_f32(r0, vld1q_f32(t0.as_ptr()));
                                r1 = vaddq_f32(r1, vld1q_f32(t1.as_ptr()));
                                r2 = vaddq_f32(r2, vld1q_f32(t2.as_ptr()));
                                r3 = vaddq_f32(r3, vld1q_f32(t3.as_ptr()));
                            }

                            if let Some(bv) = b_vec {
                                r0 = vaddq_f32(r0, bv);
                                r1 = vaddq_f32(r1, bv);
                                r2 = vaddq_f32(r2, bv);
                                r3 = vaddq_f32(r3, bv);
                            }
                            let o0 = out_ptr.add(mi * n + ni);
                            vst1q_f32(o0, r0);
                            vst1q_f32(o0.add(n), r1);
                            vst1q_f32(o0.add(2 * n), r2);
                            vst1q_f32(o0.add(3 * n), r3);
                            mi += 4;
                        }

                        // 2x4 tail
                        if mi + 2 <= m_end {
                            let x0 = x_ptr.add(mi * k);
                            let x1 = x0.add(k);

                            let mut a00 = vdupq_n_f32(0.0);
                            let mut a01 = vdupq_n_f32(0.0);
                            let mut a02 = vdupq_n_f32(0.0);
                            let mut a03 = vdupq_n_f32(0.0);
                            let mut a10 = vdupq_n_f32(0.0);
                            let mut a11 = vdupq_n_f32(0.0);
                            let mut a12 = vdupq_n_f32(0.0);
                            let mut a13 = vdupq_n_f32(0.0);

                            let mut kk = 0usize;
                            while kk + 8 <= k {
                                let boff = kk * 2;
                                if kk + F_PREFETCH_ELEMS < k {
                                    let poff = (kk + F_PREFETCH_ELEMS) * 2;
                                    prefetch_l1(w0.add(poff));
                                    prefetch_l1(w1.add(poff));
                                    prefetch_l1(w2.add(poff));
                                    prefetch_l1(w3.add(poff));
                                }

                                let vx0_lo = vld1q_f32(x0.add(kk));
                                let vx0_hi = vld1q_f32(x0.add(kk + 4));
                                let vx1_lo = vld1q_f32(x1.add(kk));
                                let vx1_hi = vld1q_f32(x1.add(kk + 4));

                                let (w0l, w0h) = $load8(w0.add(boff));
                                a00 = vfmaq_f32(a00, vx0_lo, w0l);
                                a00 = vfmaq_f32(a00, vx0_hi, w0h);
                                a10 = vfmaq_f32(a10, vx1_lo, w0l);
                                a10 = vfmaq_f32(a10, vx1_hi, w0h);

                                let (w1l, w1h) = $load8(w1.add(boff));
                                a01 = vfmaq_f32(a01, vx0_lo, w1l);
                                a01 = vfmaq_f32(a01, vx0_hi, w1h);
                                a11 = vfmaq_f32(a11, vx1_lo, w1l);
                                a11 = vfmaq_f32(a11, vx1_hi, w1h);

                                let (w2l, w2h) = $load8(w2.add(boff));
                                a02 = vfmaq_f32(a02, vx0_lo, w2l);
                                a02 = vfmaq_f32(a02, vx0_hi, w2h);
                                a12 = vfmaq_f32(a12, vx1_lo, w2l);
                                a12 = vfmaq_f32(a12, vx1_hi, w2h);

                                let (w3l, w3h) = $load8(w3.add(boff));
                                a03 = vfmaq_f32(a03, vx0_lo, w3l);
                                a03 = vfmaq_f32(a03, vx0_hi, w3h);
                                a13 = vfmaq_f32(a13, vx1_lo, w3l);
                                a13 = vfmaq_f32(a13, vx1_hi, w3h);

                                kk += 8;
                            }

                            if kk + 4 <= k {
                                let boff = kk * 2;
                                let vx0 = vld1q_f32(x0.add(kk));
                                let vx1 = vld1q_f32(x1.add(kk));

                                let vw0 = $load4(w0.add(boff));
                                a00 = vfmaq_f32(a00, vx0, vw0);
                                a10 = vfmaq_f32(a10, vx1, vw0);

                                let vw1 = $load4(w1.add(boff));
                                a01 = vfmaq_f32(a01, vx0, vw1);
                                a11 = vfmaq_f32(a11, vx1, vw1);

                                let vw2 = $load4(w2.add(boff));
                                a02 = vfmaq_f32(a02, vx0, vw2);
                                a12 = vfmaq_f32(a12, vx1, vw2);

                                let vw3 = $load4(w3.add(boff));
                                a03 = vfmaq_f32(a03, vx0, vw3);
                                a13 = vfmaq_f32(a13, vx1, vw3);

                                kk += 4;
                            }

                            let mut r0 = reduce_4_f32(a00, a01, a02, a03);
                            let mut r1 = reduce_4_f32(a10, a11, a12, a13);
                            if kk < k {
                                let mut t0 = [0.0f32; 4];
                                let mut t1 = [0.0f32; 4];
                                while kk < k {
                                    let boff = kk * 2;
                                    let sw0 = $load1_scalar(ptr::read_unaligned(w0.add(boff).cast::<u16>()));
                                    let sw1 = $load1_scalar(ptr::read_unaligned(w1.add(boff).cast::<u16>()));
                                    let sw2 = $load1_scalar(ptr::read_unaligned(w2.add(boff).cast::<u16>()));
                                    let sw3 = $load1_scalar(ptr::read_unaligned(w3.add(boff).cast::<u16>()));
                                    let sx0 = *x0.add(kk);
                                    let sx1 = *x1.add(kk);
                                    t0[0] += sx0 * sw0;
                                    t0[1] += sx0 * sw1;
                                    t0[2] += sx0 * sw2;
                                    t0[3] += sx0 * sw3;
                                    t1[0] += sx1 * sw0;
                                    t1[1] += sx1 * sw1;
                                    t1[2] += sx1 * sw2;
                                    t1[3] += sx1 * sw3;
                                    kk += 1;
                                }
                                r0 = vaddq_f32(r0, vld1q_f32(t0.as_ptr()));
                                r1 = vaddq_f32(r1, vld1q_f32(t1.as_ptr()));
                            }
                            if let Some(bv) = b_vec {
                                r0 = vaddq_f32(r0, bv);
                                r1 = vaddq_f32(r1, bv);
                            }
                            let o0 = out_ptr.add(mi * n + ni);
                            vst1q_f32(o0, r0);
                            vst1q_f32(o0.add(n), r1);
                            mi += 2;
                        }

                        // 1x4 tail
                        if mi < m_end {
                            let x0 = x_ptr.add(mi * k);
                            let mut a0 = vdupq_n_f32(0.0);
                            let mut a1 = vdupq_n_f32(0.0);
                            let mut a2 = vdupq_n_f32(0.0);
                            let mut a3 = vdupq_n_f32(0.0);

                            let mut kk = 0usize;
                            while kk + 8 <= k {
                                let boff = kk * 2;
                                if kk + F_PREFETCH_ELEMS < k {
                                    let poff = (kk + F_PREFETCH_ELEMS) * 2;
                                    prefetch_l1(w0.add(poff));
                                    prefetch_l1(w1.add(poff));
                                    prefetch_l1(w2.add(poff));
                                    prefetch_l1(w3.add(poff));
                                }

                                let vx_lo = vld1q_f32(x0.add(kk));
                                let vx_hi = vld1q_f32(x0.add(kk + 4));

                                let (w0l, w0h) = $load8(w0.add(boff));
                                a0 = vfmaq_f32(a0, vx_lo, w0l);
                                a0 = vfmaq_f32(a0, vx_hi, w0h);

                                let (w1l, w1h) = $load8(w1.add(boff));
                                a1 = vfmaq_f32(a1, vx_lo, w1l);
                                a1 = vfmaq_f32(a1, vx_hi, w1h);

                                let (w2l, w2h) = $load8(w2.add(boff));
                                a2 = vfmaq_f32(a2, vx_lo, w2l);
                                a2 = vfmaq_f32(a2, vx_hi, w2h);

                                let (w3l, w3h) = $load8(w3.add(boff));
                                a3 = vfmaq_f32(a3, vx_lo, w3l);
                                a3 = vfmaq_f32(a3, vx_hi, w3h);

                                kk += 8;
                            }

                            if kk + 4 <= k {
                                let boff = kk * 2;
                                let vx = vld1q_f32(x0.add(kk));
                                a0 = vfmaq_f32(a0, vx, $load4(w0.add(boff)));
                                a1 = vfmaq_f32(a1, vx, $load4(w1.add(boff)));
                                a2 = vfmaq_f32(a2, vx, $load4(w2.add(boff)));
                                a3 = vfmaq_f32(a3, vx, $load4(w3.add(boff)));
                                kk += 4;
                            }

                            let mut r0 = reduce_4_f32(a0, a1, a2, a3);
                            if kk < k {
                                let mut t0 = [0.0f32; 4];
                                while kk < k {
                                    let boff = kk * 2;
                                    let sx = *x0.add(kk);
                                    t0[0] += sx * $load1_scalar(ptr::read_unaligned(w0.add(boff).cast::<u16>()));
                                    t0[1] += sx * $load1_scalar(ptr::read_unaligned(w1.add(boff).cast::<u16>()));
                                    t0[2] += sx * $load1_scalar(ptr::read_unaligned(w2.add(boff).cast::<u16>()));
                                    t0[3] += sx * $load1_scalar(ptr::read_unaligned(w3.add(boff).cast::<u16>()));
                                    kk += 1;
                                }
                                r0 = vaddq_f32(r0, vld1q_f32(t0.as_ptr()));
                            }
                            if let Some(bv) = b_vec {
                                r0 = vaddq_f32(r0, bv);
                            }
                            vst1q_f32(out_ptr.add(mi * n + ni), r0);
                        }

                        ni += 4;
                    }

                    // `m x 1` tail
                    while ni < n_end {
                        let w0 = w_ptr.add(ni * row_bytes);
                        let bv = bias.map_or(0.0, |bp| *bp.add(ni));
                        for mi in m0..m_end {
                            let x0 = x_ptr.add(mi * k);
                            let mut acc0 = vdupq_n_f32(0.0);
                            let mut acc1 = vdupq_n_f32(0.0);
                            let mut kk = 0usize;
                            while kk + 8 <= k {
                                if kk + F_PREFETCH_ELEMS < k {
                                    prefetch_l1(w0.add((kk + F_PREFETCH_ELEMS) * 2));
                                }
                                let (wl, wh) = $load8(w0.add(kk * 2));
                                acc0 = vfmaq_f32(acc0, vld1q_f32(x0.add(kk)), wl);
                                acc1 = vfmaq_f32(acc1, vld1q_f32(x0.add(kk + 4)), wh);
                                kk += 8;
                            }
                            if kk + 4 <= k {
                                acc0 = vfmaq_f32(acc0, vld1q_f32(x0.add(kk)), $load4(w0.add(kk * 2)));
                                kk += 4;
                            }
                            let mut sum = vaddvq_f32(vaddq_f32(acc0, acc1));
                            while kk < k {
                                let wv = $load1_scalar(ptr::read_unaligned(w0.add(kk * 2).cast::<u16>()));
                                sum += *x0.add(kk) * wv;
                                kk += 1;
                            }
                            *out_ptr.add(mi * n + ni) = sum + bv;
                        }
                        ni += 1;
                    }

                    m0 = m_end;
                }
            }
        }
    };
}

impl_half_gemm_neon!(
    linear_f16_gemm_neon,
    f16x8_to_f32x4x2,
    f16x4_to_f32x4,
    f16_to_f32
);

impl_half_gemm_neon!(
    linear_bf16_gemm_neon,
    bf16x8_to_f32x4x2,
    bf16x4_to_f32x4,
    bf16_to_f32
);

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use roar_core::gguf::quant::f32_to_f16;

    fn lcg(state: &mut u64) -> f32 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let bits = ((*state >> 40) as u32) as f32 / (1u32 << 24) as f32;
        bits * 2.0 - 1.0
    }

    fn make_q8_data(m: usize, k: usize, n: usize, seed: u64) -> (Vec<f32>, Vec<i8>, Vec<u8>, Vec<f32>) {
        let nb = k / Q8_0_BLOCK_ELEMS;
        let mut s = seed;
        let mut x_scales = vec![0.0f32; m * nb];
        let mut x_qs = vec![0i8; m * k];
        for r in 0..m {
            for b in 0..nb {
                x_scales[r * nb + b] = lcg(&mut s) * 0.25 + 0.01;
                for i in 0..Q8_0_BLOCK_ELEMS {
                    x_qs[r * k + b * Q8_0_BLOCK_ELEMS + i] = (lcg(&mut s) * 127.0).round() as i8;
                }
            }
        }
        let mut w_q8 = vec![0u8; n * nb * Q8_0_BLOCK_BYTES];
        for ni in 0..n {
            for b in 0..nb {
                let off = (ni * nb + b) * Q8_0_BLOCK_BYTES;
                let scale = if (ni + b) % 17 == 0 {
                    // Exercise subnormal f16 scale path
                    f16_to_f32(0x0015)
                } else {
                    lcg(&mut s) * 0.25 + 0.01
                };
                let scale_bits = f32_to_f16(scale);
                w_q8[off..off + 2].copy_from_slice(&scale_bits.to_le_bytes());
                for i in 0..Q8_0_BLOCK_ELEMS {
                    w_q8[off + 2 + i] = ((lcg(&mut s) * 127.0).round() as i8) as u8;
                }
            }
        }
        let bias: Vec<f32> = (0..n).map(|_| lcg(&mut s) * 0.5).collect();
        (x_scales, x_qs, w_q8, bias)
    }

    fn ref_q8_0(
        x_scales: &[f32],
        x_qs: &[i8],
        w_q8: &[u8],
        bias: Option<&[f32]>,
        m: usize,
        k: usize,
        n: usize,
    ) -> Vec<f32> {
        let nb = k / Q8_0_BLOCK_ELEMS;
        let row_bytes = nb * Q8_0_BLOCK_BYTES;
        let mut out = vec![0.0f32; m * n];
        for mi in 0..m {
            for ni in 0..n {
                let mut acc = bias.map_or(0.0, |b| b[ni]);
                for b in 0..nb {
                    let off = ni * row_bytes + b * Q8_0_BLOCK_BYTES;
                    let dw = f16_to_f32(u16::from_le_bytes([w_q8[off], w_q8[off + 1]]));
                    let dx = x_scales[mi * nb + b];
                    let mut s = 0i32;
                    for i in 0..Q8_0_BLOCK_ELEMS {
                        let wv = w_q8[off + 2 + i] as i8 as i32;
                        let xv = x_qs[mi * k + b * Q8_0_BLOCK_ELEMS + i] as i32;
                        s += wv * xv;
                    }
                    acc += (s as f32) * (dw * dx);
                }
                out[mi * n + ni] = acc;
            }
        }
        out
    }

    fn assert_close(got: &[f32], expected: &[f32], tol: f32, ctx: &str) {
        assert_eq!(got.len(), expected.len(), "{ctx}: len mismatch");
        for (i, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
            let diff = (g - e).abs();
            let limit = tol * (1.0 + e.abs());
            assert!(diff <= limit, "{ctx}[{i}]: got {g}, expected {e}, diff {diff} > {limit}");
        }
    }

    fn f32_to_bf16(x: f32) -> u16 {
        (x.to_bits() >> 16) as u16
    }

    #[test]
    fn test_f16_subnormal_conversion() {
        if !std::arch::is_aarch64_feature_detected!("neon") {
            return;
        }
        let samples: [u16; 8] = [0x0000, 0x8000, 0x0001, 0x0015, 0x03FF, 0x0400, 0x3C00, 0xBC00];
        let mut bytes = Vec::with_capacity(16);
        for &b in &samples {
            bytes.extend_from_slice(&b.to_le_bytes());
        }
        unsafe {
            let (lo, hi) = f16x8_to_f32x4x2(bytes.as_ptr());
            let mut got = [0.0f32; 8];
            vst1q_f32(got.as_mut_ptr(), lo);
            vst1q_f32(got.as_mut_ptr().add(4), hi);
            for (i, &b) in samples.iter().enumerate() {
                assert_eq!(got[i].to_bits(), f16_to_f32(b).to_bits(), "sample {i}: {b:#x}");
            }
            let s4 = read_q8_scales_4(
                bytes.as_ptr(),
                bytes.as_ptr().add(4),
                bytes.as_ptr().add(6),
                bytes.as_ptr().add(12),
            );
            let mut got4 = [0.0f32; 4];
            vst1q_f32(got4.as_mut_ptr(), s4);
            assert_eq!(got4[0].to_bits(), f16_to_f32(samples[0]).to_bits());
            assert_eq!(got4[1].to_bits(), f16_to_f32(samples[2]).to_bits());
            assert_eq!(got4[2].to_bits(), f16_to_f32(samples[3]).to_bits());
            assert_eq!(got4[3].to_bits(), f16_to_f32(samples[6]).to_bits());
        }
    }

    #[test]
    fn test_q8_0_gemm_and_gemv_kernels() {
        let has_neon = std::arch::is_aarch64_feature_detected!("neon");
        let has_dotprod = std::arch::is_aarch64_feature_detected!("dotprod");
        let has_i8mm = std::arch::is_aarch64_feature_detected!("i8mm");

        let ms = [1, 2, 3, 4, 7, 8, 9, 65];
        let ns = [1, 3, 4, 5, 8, 9];
        let ks = [32, 64, 96];

        for &k in &ks {
            let nb = k / Q8_0_BLOCK_ELEMS;
            for &n in &ns {
                for &m in &ms {
                    let (x_scales, x_qs, w_q8, bias) =
                        make_q8_data(m, k, n, (m as u64) * 131 + (n as u64) * 17 + k as u64);
                    let expected_bias = ref_q8_0(&x_scales, &x_qs, &w_q8, Some(&bias), m, k, n);
                    let expected_nobias = ref_q8_0(&x_scales, &x_qs, &w_q8, None, m, k, n);

                    if has_i8mm && has_dotprod {
                        for use_bias in [false, true] {
                            let mut out = vec![0.0f32; m * n];
                            let bp = if use_bias { Some(bias.as_ptr()) } else { None };
                            unsafe {
                                linear_q8_0_gemm_i8mm(
                                    x_scales.as_ptr(),
                                    x_qs.as_ptr(),
                                    w_q8.as_ptr(),
                                    bp,
                                    m,
                                    k,
                                    n,
                                    nb,
                                    0,
                                    n,
                                    out.as_mut_ptr(),
                                );
                            }
                            let exp = if use_bias { &expected_bias } else { &expected_nobias };
                            assert_close(&out, exp, 1e-4, &format!("i8mm m={m} n={n} k={k} bias={use_bias}"));
                        }
                    }

                    if has_dotprod {
                        for use_bias in [false, true] {
                            let mut out = vec![0.0f32; m * n];
                            let bp = if use_bias { Some(bias.as_ptr()) } else { None };
                            unsafe {
                                linear_q8_0_gemm_dotprod(
                                    x_scales.as_ptr(),
                                    x_qs.as_ptr(),
                                    w_q8.as_ptr(),
                                    bp,
                                    m,
                                    k,
                                    n,
                                    nb,
                                    0,
                                    n,
                                    out.as_mut_ptr(),
                                );
                            }
                            let exp = if use_bias { &expected_bias } else { &expected_nobias };
                            assert_close(&out, exp, 1e-4, &format!("dotprod m={m} n={n} k={k} bias={use_bias}"));
                        }
                    }

                    if m == 1 && has_dotprod {
                        let mut out = vec![0.0f32; n];
                        unsafe {
                            linear_q8_0_gemv_dotprod(
                                x_scales.as_ptr(),
                                x_qs.as_ptr(),
                                w_q8.as_ptr(),
                                Some(bias.as_ptr()),
                                nb,
                                0,
                                n,
                                out.as_mut_ptr(),
                            );
                        }
                        assert_close(&out, &expected_bias, 1e-4, &format!("gemv_dotprod n={n} k={k}"));
                    }

                    if m == 1 && has_neon {
                        let mut out = vec![0.0f32; n];
                        unsafe {
                            linear_q8_0_gemv_neon(
                                x_scales.as_ptr(),
                                x_qs.as_ptr(),
                                w_q8.as_ptr(),
                                Some(bias.as_ptr()),
                                nb,
                                0,
                                n,
                                out.as_mut_ptr(),
                            );
                        }
                        assert_close(&out, &expected_bias, 1e-4, &format!("gemv_neon n={n} k={k}"));
                    }
                }
            }
        }
    }

    #[test]
    fn test_f32_gemm_neon_including_strided_x() {
        if !std::arch::is_aarch64_feature_detected!("neon") {
            return;
        }
        let ms = [1, 2, 3, 4, 7, 8, 9, 65];
        let ns = [1, 3, 4, 5, 8, 9];
        let ks = [1, 3, 4, 7, 8, 13, 32, 64, 96];
        let mut s = 0x1234_5678_9ABC_DEF0u64;

        for &k in &ks {
            let stride = k + 5;
            for &n in &ns {
                for &m in &ms {
                    let x_stride: Vec<f32> = (0..m * stride).map(|_| lcg(&mut s)).collect();
                    let w: Vec<f32> = (0..n * k).map(|_| lcg(&mut s)).collect();
                    let bias: Vec<f32> = (0..n).map(|_| lcg(&mut s)).collect();

                    let mut expected = vec![0.0f32; m * n];
                    for mi in 0..m {
                        for ni in 0..n {
                            let mut acc = bias[ni];
                            for kk in 0..k {
                                acc += x_stride[mi * stride + kk] * w[ni * k + kk];
                            }
                            expected[mi * n + ni] = acc;
                        }
                    }

                    let mut out = vec![0.0f32; m * n];
                    unsafe {
                        linear_f32_gemm_neon(
                            x_stride.as_ptr(),
                            stride,
                            w.as_ptr(),
                            Some(bias.as_ptr()),
                            m,
                            k,
                            n,
                            0,
                            n,
                            out.as_mut_ptr(),
                        );
                    }
                    assert_close(&out, &expected, 1e-4, &format!("f32 strided m={m} n={n} k={k}"));
                }
            }
        }
    }

    #[test]
    fn test_f16_and_bf16_gemm_neon() {
        if !std::arch::is_aarch64_feature_detected!("neon") {
            return;
        }
        let ms = [1, 2, 3, 4, 7, 8, 9, 65];
        let ns = [1, 3, 4, 5, 8, 9];
        let ks = [1, 3, 4, 7, 8, 13, 32, 64, 96];
        let mut s = 0xCAFE_BABE_DEAD_BEEFu64;

        for &k in &ks {
            for &n in &ns {
                for &m in &ms {
                    let x: Vec<f32> = (0..m * k).map(|_| lcg(&mut s)).collect();
                    let bias: Vec<f32> = (0..n).map(|_| lcg(&mut s)).collect();

                    let mut w_f16 = vec![0u8; n * k * 2];
                    let mut w_f16_ref = vec![0.0f32; n * k];
                    let mut w_bf16 = vec![0u8; n * k * 2];
                    let mut w_bf16_ref = vec![0.0f32; n * k];
                    for i in 0..n * k {
                        let v = lcg(&mut s);
                        let hb = f32_to_f16(v);
                        w_f16[i * 2..i * 2 + 2].copy_from_slice(&hb.to_le_bytes());
                        w_f16_ref[i] = f16_to_f32(hb);

                        let bb = f32_to_bf16(v);
                        w_bf16[i * 2..i * 2 + 2].copy_from_slice(&bb.to_le_bytes());
                        w_bf16_ref[i] = bf16_to_f32(bb);
                    }

                    let mut exp_f16 = vec![0.0f32; m * n];
                    let mut exp_bf16 = vec![0.0f32; m * n];
                    for mi in 0..m {
                        for ni in 0..n {
                            let mut a16 = bias[ni];
                            let mut abf = bias[ni];
                            for kk in 0..k {
                                a16 += x[mi * k + kk] * w_f16_ref[ni * k + kk];
                                abf += x[mi * k + kk] * w_bf16_ref[ni * k + kk];
                            }
                            exp_f16[mi * n + ni] = a16;
                            exp_bf16[mi * n + ni] = abf;
                        }
                    }

                    let mut out_f16 = vec![0.0f32; m * n];
                    unsafe {
                        linear_f16_gemm_neon(
                            x.as_ptr(),
                            w_f16.as_ptr(),
                            Some(bias.as_ptr()),
                            m,
                            k,
                            n,
                            0,
                            n,
                            out_f16.as_mut_ptr(),
                        );
                    }
                    assert_close(&out_f16, &exp_f16, 1e-4, &format!("f16 m={m} n={n} k={k}"));

                    let mut out_bf16 = vec![0.0f32; m * n];
                    unsafe {
                        linear_bf16_gemm_neon(
                            x.as_ptr(),
                            w_bf16.as_ptr(),
                            Some(bias.as_ptr()),
                            m,
                            k,
                            n,
                            0,
                            n,
                            out_bf16.as_mut_ptr(),
                        );
                    }
                    assert_close(&out_bf16, &exp_bf16, 1e-4, &format!("bf16 m={m} n={n} k={k}"));
                }
            }
        }
    }
}
