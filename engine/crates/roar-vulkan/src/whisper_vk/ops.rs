use roar_core::RoarResult;

use crate::vk::buffer::VkBuf;
use crate::vk::ffi::{VkBuffer, VK_NULL_HANDLE};
use crate::vk::push::{
    as_bytes, ActKind, DecAttnPush, DenseGemmPush, ElemPush, EncAttnPush, KvWriteF16Push,
    KvWritePush, NormPush, Q8GemmPush, QuantActPush,
};
use crate::vk::{VkContext, VkTier};

use super::weights::{GpuF32Slice, GpuWeight, GpuWhisperWeights};

#[inline]
pub fn grid_1d_32k(groups: u32) -> (u32, u32) {
    if groups <= 32768 {
        (groups, 1)
    } else {
        (32768, groups.div_ceil(32768))
    }
}

#[allow(clippy::too_many_arguments)]
pub fn layer_norm_rows(
    ctx: &mut VkContext,
    w: &GpuWhisperWeights,
    in_buf: VkBuffer,
    gamma: GpuF32Slice,
    beta: GpuF32Slice,
    out_buf: VkBuffer,
    rows: usize,
    dim: usize,
    eps: f32,
) -> RoarResult<()> {
    let push = NormPush {
        mode: 2,
        rows: rows as u32,
        dim: dim as u32,
        off_in: 0,
        off_out: 0,
        off_res: 0,
        eps,
    };
    let (gx, gy) = grid_1d_32k(rows as u32);
    let pipe = if ctx.pipes.norm_sg != VK_NULL_HANDLE {
        ctx.pipes.norm_sg
    } else {
        ctx.pipes.norm
    };
    ctx.dispatch_off(
        pipe,
        &[
            (in_buf, 0),
            w.f32_binding(gamma),
            w.f32_binding(beta),
            (out_buf, 0),
            (VK_NULL_HANDLE, 0),
        ],
        &[false, false, false, true, false],
        as_bytes(&push),
        gx,
        gy,
        1,
    )?;
    ctx.barrier_compute();
    Ok(())
}

/// Fused residual add (`res_buf += pos_emb[elem_off..]`) + LayerNorm -> `out_buf` (rk_norm mode 4).
#[allow(clippy::too_many_arguments)]
pub fn add_layer_norm_rows(
    ctx: &mut VkContext,
    w: &GpuWhisperWeights,
    res_buf: VkBuffer,
    pos_emb: GpuF32Slice,
    elem_off: usize,
    gamma: GpuF32Slice,
    beta: GpuF32Slice,
    out_buf: VkBuffer,
    rows: usize,
    dim: usize,
    eps: f32,
) -> RoarResult<()> {
    let push = NormPush {
        mode: 4,
        rows: rows as u32,
        dim: dim as u32,
        off_in: pos_emb.off + elem_off as u32,
        off_out: 0,
        off_res: 0,
        eps,
    };
    let (gx, gy) = grid_1d_32k(rows as u32);
    let pipe = if ctx.pipes.norm_sg != VK_NULL_HANDLE {
        ctx.pipes.norm_sg
    } else {
        ctx.pipes.norm
    };
    ctx.dispatch_off(
        pipe,
        &[
            (w.f32_slabs[pos_emb.slab].buffer, 0),
            w.f32_binding(gamma),
            w.f32_binding(beta),
            (out_buf, 0),
            (res_buf, 0),
        ],
        &[false, false, false, true, true],
        as_bytes(&push),
        gx,
        gy,
        1,
    )?;
    ctx.barrier_compute();
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn elem_op_ex(
    ctx: &mut VkContext,
    a: VkBuffer,
    b: VkBuffer,
    out: VkBuffer,
    u: VkBuffer,
    sc: VkBuffer,
    push: ElemPush,
    emit_barrier: bool,
) -> RoarResult<()> {
    let groups = push.n.div_ceil(256).min(65535);
    ctx.dispatch(
        ctx.pipes.elem,
        &[a, b, out, u, sc],
        &[false, false, true, false, false],
        as_bytes(&push),
        groups,
        1,
        1,
    )?;
    if emit_barrier {
        ctx.barrier_compute();
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn elem_op(
    ctx: &mut VkContext,
    a: VkBuffer,
    b: VkBuffer,
    out: VkBuffer,
    u: VkBuffer,
    sc: VkBuffer,
    push: ElemPush,
) -> RoarResult<()> {
    elem_op_ex(ctx, a, b, out, u, sc, push, true)
}

pub fn gelu_erf_inplace(ctx: &mut VkContext, buf: VkBuffer, n: usize) -> RoarResult<()> {
    elem_op(
        ctx,
        VK_NULL_HANDLE,
        VK_NULL_HANDLE,
        buf,
        VK_NULL_HANDLE,
        VK_NULL_HANDLE,
        ElemPush {
            mode: 10,
            n: n as u32,
            ..Default::default()
        },
    )
}

pub fn add_pos_emb_inplace(
    ctx: &mut VkContext,
    w: &GpuWhisperWeights,
    dst: VkBuffer,
    pos_emb: GpuF32Slice,
    elem_off: usize,
    n: usize,
) -> RoarResult<()> {
    elem_op(
        ctx,
        w.f32_slabs[pos_emb.slab].buffer,
        VK_NULL_HANDLE,
        dst,
        VK_NULL_HANDLE,
        VK_NULL_HANDLE,
        ElemPush {
            mode: 12,
            n: n as u32,
            off_a: pos_emb.off + elem_off as u32,
            ..Default::default()
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub fn im2col_1d(
    ctx: &mut VkContext,
    inp: VkBuffer,
    out: VkBuffer,
    c_in: usize,
    t_in: usize,
    k: usize,
    stride: usize,
    pad: usize,
    src_is_tf: bool,
) -> RoarResult<()> {
    let t_out = (t_in + 2 * pad - k) / stride + 1;
    let n = t_out * c_in * k;
    elem_op(
        ctx,
        inp,
        VK_NULL_HANDLE,
        out,
        VK_NULL_HANDLE,
        VK_NULL_HANDLE,
        ElemPush {
            mode: 13,
            n: n as u32,
            dim: c_in as u32,
            p0: t_in as u32,
            p1: stride as u32,
            off_a: 0,
            off_b: k as u32,
            off_out: 0,
            off_u: pad as u32,
            off_sc: u32::from(src_is_tf),
            scale: 0.0,
        },
    )
}

pub fn embed_lookup_ex(
    ctx: &mut VkContext,
    w: &GpuWhisperWeights,
    emb: &GpuWeight,
    token_id: u32,
    out: VkBuffer,
    out_off: u32,
    emit_barrier: bool,
) -> RoarResult<()> {
    match *emb {
        GpuWeight::Q8SoA {
            k,
            qs_slab,
            qs_word_off,
            row_qs_words,
            sc_slab,
            sc_word_off,
            row_sc_words,
            ..
        } => elem_op_ex(
            ctx,
            VK_NULL_HANDLE,
            VK_NULL_HANDLE,
            out,
            w.qs_slabs[qs_slab].buffer,
            w.sc_slabs[sc_slab].buffer,
            ElemPush {
                mode: 6,
                n: k as u32,
                dim: k as u32,
                p0: token_id,
                p1: row_qs_words,
                off_b: row_sc_words,
                off_out: out_off,
                off_u: qs_word_off,
                off_sc: sc_word_off,
                ..Default::default()
            },
            emit_barrier,
        ),
        GpuWeight::F16 { k, slab, word_off, .. } => elem_op_ex(
            ctx,
            VK_NULL_HANDLE,
            VK_NULL_HANDLE,
            out,
            w.f16_slabs[slab].buffer,
            VK_NULL_HANDLE,
            ElemPush {
                mode: 14,
                n: k as u32,
                dim: k as u32,
                p0: token_id,
                off_u: word_off,
                off_out: out_off,
                ..Default::default()
            },
            emit_barrier,
        ),
        GpuWeight::F32 { k, slab, off, .. } => elem_op_ex(
            ctx,
            w.f32_slabs[slab].buffer,
            VK_NULL_HANDLE,
            out,
            VK_NULL_HANDLE,
            VK_NULL_HANDLE,
            ElemPush {
                mode: 7,
                n: k as u32,
                dim: k as u32,
                p0: token_id,
                off_a: off,
                off_out: out_off,
                ..Default::default()
            },
            emit_barrier,
        ),
    }
}

#[inline]
#[allow(dead_code)]
pub fn embed_lookup(
    ctx: &mut VkContext,
    w: &GpuWhisperWeights,
    emb: &GpuWeight,
    token_id: u32,
    out: VkBuffer,
    out_off: u32,
) -> RoarResult<()> {
    embed_lookup_ex(ctx, w, emb, token_id, out, out_off, true)
}

#[inline]
pub fn can_dp4a(ctx: &VkContext, m: usize) -> bool {
    let min_m = if ctx.pipes.q8_gemm_smallm != VK_NULL_HANDLE {
        9
    } else {
        8
    };
    ctx.tier == VkTier::Dp4aVk13
        && m >= min_m
        && ctx.pipes.quant_act != VK_NULL_HANDLE
        && ctx.pipes.q8_gemm_dp4a != VK_NULL_HANDLE
}

/// Pre-quantize activations `x_buf[x_off..]` (`[m, k]`) into `(xq_qs, xq_sc)` for shared DP4A linears.
/// Returns `true` if quantization was dispatched (and barrier emitted).
pub fn quantize_act(
    ctx: &mut VkContext,
    x_buf: VkBuffer,
    x_off: u32,
    m: usize,
    k: usize,
    xq_qs: &VkBuf,
    xq_sc: &VkBuf,
) -> RoarResult<bool> {
    if !can_dp4a(ctx, m) || !k.is_multiple_of(32) || !xq_qs.is_valid() || !xq_sc.is_valid() {
        return Ok(false);
    }
    let qpush = QuantActPush {
        m: m as u32,
        k: k as u32,
        x_off,
    };
    let total_blocks = (m * (k / 32)) as u32;
    let (qgx, qgy) = grid_1d_32k(total_blocks.div_ceil(2));
    ctx.dispatch(
        ctx.pipes.quant_act,
        &[x_buf, xq_qs.buffer, xq_sc.buffer],
        &[false, true, true],
        as_bytes(&qpush),
        qgx,
        qgy,
        1,
    )?;
    ctx.barrier_compute();
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
pub fn linear_ex(
    ctx: &mut VkContext,
    w: &GpuWhisperWeights,
    lin: &GpuWeight,
    x_buf: VkBuffer,
    x_off: u32,
    bias: Option<GpuF32Slice>,
    out_buf: VkBuffer,
    out_off: u32,
    m: usize,
    add_res: bool,
    alpha: f32,
    act: ActKind,
    xq_qs: Option<&VkBuf>,
    xq_sc: Option<&VkBuf>,
    prequant: bool,
    emit_barrier: bool,
) -> RoarResult<u64> {
    let (b_buf, b_off, has_bias) = match bias {
        Some(bs) => (w.f32_slabs[bs.slab].buffer, bs.off, 1u32),
        None => (VK_NULL_HANDLE, 0u32, 0u32),
    };
    let flags = has_bias | if add_res { 2u32 } else { 0u32 } | act.flag_bits();

    let macs = match *lin {
        GpuWeight::Q8SoA {
            k,
            n,
            qs_slab,
            qs_word_off,
            row_qs_words,
            sc_slab,
            sc_word_off,
            row_sc_words,
        } => {
            let push = Q8GemmPush {
                m: m as u32,
                n: n as u32,
                k: k as u32,
                row_qs_words,
                row_sc_words,
                x_off,
                out_off,
                qs_word_off,
                sc_word_off,
                b_off,
                flags,
                alpha,
            };
            let qs_buf = w.qs_slabs[qs_slab].buffer;
            let sc_buf = w.sc_slabs[sc_slab].buffer;

            if m == 1 {
                if n <= 1536
                    && ctx.pipes.q8_gemv_sg_small != VK_NULL_HANDLE
                    && x_off.is_multiple_of(4)
                    && k.is_multiple_of(32)
                {
                    let (gx, gy) = grid_1d_32k((n as u32).div_ceil(8));
                    ctx.dispatch(
                        ctx.pipes.q8_gemv_sg_small,
                        &[x_buf, qs_buf, sc_buf, b_buf, out_buf],
                        &[false, false, false, false, true],
                        as_bytes(&push),
                        gx,
                        gy,
                        1,
                    )?;
                } else if ctx.pipes.q8_gemv_sg != VK_NULL_HANDLE
                    && x_off.is_multiple_of(4)
                    && k.is_multiple_of(32)
                {
                    let (gx, gy) = grid_1d_32k((n as u32).div_ceil(32));
                    ctx.dispatch(
                        ctx.pipes.q8_gemv_sg,
                        &[x_buf, qs_buf, sc_buf, b_buf, out_buf],
                        &[false, false, false, false, true],
                        as_bytes(&push),
                        gx,
                        gy,
                        1,
                    )?;
                } else {
                    let (gx, gy) = grid_1d_32k((n as u32).div_ceil(2));
                    ctx.dispatch(
                        ctx.pipes.q8_gemv,
                        &[x_buf, qs_buf, sc_buf, b_buf, out_buf],
                        &[false, false, false, false, true],
                        as_bytes(&push),
                        gx,
                        gy,
                        1,
                    )?;
                }
            } else if (2..=8).contains(&m)
                && ctx.pipes.q8_gemm_smallm != VK_NULL_HANDLE
                && x_off.is_multiple_of(4)
                && k.is_multiple_of(32)
            {
                let (gx, gy) = grid_1d_32k((n as u32).div_ceil(8));
                ctx.dispatch(
                    ctx.pipes.q8_gemm_smallm,
                    &[x_buf, qs_buf, sc_buf, b_buf, out_buf],
                    &[false, false, false, false, true],
                    as_bytes(&push),
                    gx,
                    gy,
                    1,
                )?;
            } else if can_dp4a(ctx, m)
                && let (Some(xqq), Some(xqs)) = (xq_qs, xq_sc)
            {
                if !prequant {
                    let qpush = QuantActPush {
                        m: m as u32,
                        k: k as u32,
                        x_off,
                    };
                    let total_blocks = (m * (k / 32)) as u32;
                    let (qgx, qgy) = grid_1d_32k(total_blocks.div_ceil(2));
                    ctx.dispatch(
                        ctx.pipes.quant_act,
                        &[x_buf, xqq.buffer, xqs.buffer],
                        &[false, true, true],
                        as_bytes(&qpush),
                        qgx,
                        qgy,
                        1,
                    )?;
                    ctx.barrier_compute();
                }
                let mut dpush = push;
                dpush.x_off = 0;
                if m >= 48 && n >= 48 && ctx.pipes.q8_gemm_dp4a_64 != VK_NULL_HANDLE {
                    let gx = (n as u32).div_ceil(64);
                    let gy = (m as u32).div_ceil(64);
                    ctx.dispatch(
                        ctx.pipes.q8_gemm_dp4a_64,
                        &[xqq.buffer, xqs.buffer, qs_buf, sc_buf, b_buf, out_buf],
                        &[false, false, false, false, false, true],
                        as_bytes(&dpush),
                        gx,
                        gy,
                        1,
                    )?;
                } else {
                    let gx = (n as u32).div_ceil(32);
                    let gy = (m as u32).div_ceil(32);
                    ctx.dispatch(
                        ctx.pipes.q8_gemm_dp4a,
                        &[xqq.buffer, xqs.buffer, qs_buf, sc_buf, b_buf, out_buf],
                        &[false, false, false, false, false, true],
                        as_bytes(&dpush),
                        gx,
                        gy,
                        1,
                    )?;
                }
            } else if ctx.tier == VkTier::MaliValhall && ctx.pipes.q8_gemm_mali != VK_NULL_HANDLE {
                let gx = (n as u32).div_ceil(8);
                let gy = (m as u32).div_ceil(16);
                ctx.dispatch(
                    ctx.pipes.q8_gemm_mali,
                    &[x_buf, qs_buf, sc_buf, b_buf, out_buf],
                    &[false, false, false, false, true],
                    as_bytes(&push),
                    gx,
                    gy,
                    1,
                )?;
            } else if m >= 48 && n >= 48 && ctx.pipes.q8_gemm_f32_64 != VK_NULL_HANDLE {
                let gx = (n as u32).div_ceil(64);
                let gy = (m as u32).div_ceil(64);
                ctx.dispatch(
                    ctx.pipes.q8_gemm_f32_64,
                    &[x_buf, qs_buf, sc_buf, b_buf, out_buf],
                    &[false, false, false, false, true],
                    as_bytes(&push),
                    gx,
                    gy,
                    1,
                )?;
            } else {
                let gx = (n as u32).div_ceil(32);
                let gy = (m as u32).div_ceil(32);
                ctx.dispatch(
                    ctx.pipes.q8_gemm_f32,
                    &[x_buf, qs_buf, sc_buf, b_buf, out_buf],
                    &[false, false, false, false, true],
                    as_bytes(&push),
                    gx,
                    gy,
                    1,
                )?;
            }
            (m as u64) * (n as u64) * (k as u64)
        }
        GpuWeight::F16 { k, n, slab, word_off } => {
            let push = DenseGemmPush {
                m: m as u32,
                n: n as u32,
                k: k as u32,
                x_off,
                w_off: word_off,
                b_off,
                out_off,
                flags,
                alpha,
            };
            let gx = (n as u32).div_ceil(32);
            let gy = (m as u32).div_ceil(32);
            ctx.dispatch(
                ctx.pipes.f16_gemm,
                &[x_buf, w.f16_slabs[slab].buffer, b_buf, out_buf],
                &[false, false, false, true],
                as_bytes(&push),
                gx,
                gy,
                1,
            )?;
            (m as u64) * (n as u64) * (k as u64)
        }
        GpuWeight::F32 { k, n, slab, off } => {
            let push = DenseGemmPush {
                m: m as u32,
                n: n as u32,
                k: k as u32,
                x_off,
                w_off: off,
                b_off,
                out_off,
                flags,
                alpha,
            };
            let gx = (n as u32).div_ceil(64);
            let gy = (m as u32).div_ceil(64);
            ctx.dispatch(
                ctx.pipes.f32_gemm,
                &[x_buf, w.f32_slabs[slab].buffer, b_buf, out_buf],
                &[false, false, false, true],
                as_bytes(&push),
                gx,
                gy,
                1,
            )?;
            (m as u64) * (n as u64) * (k as u64)
        }
    };

    if emit_barrier {
        ctx.barrier_compute();
        ctx.maybe_split_submit(macs)?;
    }
    Ok(macs)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn linear_off(
    ctx: &mut VkContext,
    w: &GpuWhisperWeights,
    lin: &GpuWeight,
    x_buf: VkBuffer,
    x_off: u32,
    bias: Option<GpuF32Slice>,
    out_buf: VkBuffer,
    out_off: u32,
    m: usize,
    add_res: bool,
    alpha: f32,
    xq_qs: Option<&VkBuf>,
    xq_sc: Option<&VkBuf>,
) -> RoarResult<()> {
    let _ = linear_ex(
        ctx,
        w,
        lin,
        x_buf,
        x_off,
        bias,
        out_buf,
        out_off,
        m,
        add_res,
        alpha,
        ActKind::None,
        xq_qs,
        xq_sc,
        false,
        true,
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn linear(
    ctx: &mut VkContext,
    w: &GpuWhisperWeights,
    lin: &GpuWeight,
    x_buf: VkBuffer,
    bias: Option<GpuF32Slice>,
    out_buf: VkBuffer,
    m: usize,
    add_res: bool,
    alpha: f32,
    xq_qs: Option<&VkBuf>,
    xq_sc: Option<&VkBuf>,
) -> RoarResult<()> {
    linear_off(ctx, w, lin, x_buf, 0, bias, out_buf, 0, m, add_res, alpha, xq_qs, xq_sc)
}

#[allow(clippy::too_many_arguments)]
pub fn enc_attn(
    ctx: &mut VkContext,
    q: VkBuffer,
    k: VkBuffer,
    v: VkBuffer,
    out: VkBuffer,
    t_q: usize,
    t_kv: usize,
    n_heads: usize,
    head_dim: usize,
) -> RoarResult<()> {
    let push = EncAttnPush {
        t_q: t_q as u32,
        t_kv: t_kv as u32,
        n_heads: n_heads as u32,
        head_dim: head_dim as u32,
        scale: 1.0 / (head_dim as f32).sqrt(),
    };
    if head_dim == 64 && ctx.pipes.enc_attn_hd64_f16 != VK_NULL_HANDLE {
        let (gx, gy) = grid_1d_32k((t_q.div_ceil(16) * n_heads) as u32);
        ctx.dispatch(
            ctx.pipes.enc_attn_hd64_f16,
            &[q, k, v, out],
            &[false, false, false, true],
            as_bytes(&push),
            gx,
            gy,
            1,
        )?;
    } else if head_dim == 64 && ctx.pipes.enc_attn_hd64_sg != VK_NULL_HANDLE {
        let (gx, gy) = grid_1d_32k((t_q.div_ceil(16) * n_heads) as u32);
        ctx.dispatch(
            ctx.pipes.enc_attn_hd64_sg,
            &[q, k, v, out],
            &[false, false, false, true],
            as_bytes(&push),
            gx,
            gy,
            1,
        )?;
    } else if head_dim == 128 && ctx.pipes.enc_attn_hd128_sg != VK_NULL_HANDLE {
        let (gx, gy) = grid_1d_32k((t_q.div_ceil(8) * n_heads) as u32);
        ctx.dispatch(
            ctx.pipes.enc_attn_hd128_sg,
            &[q, k, v, out],
            &[false, false, false, true],
            as_bytes(&push),
            gx,
            gy,
            1,
        )?;
    } else if head_dim == 64 && ctx.pipes.enc_attn_hd64 != VK_NULL_HANDLE {
        let (gx, gy) = grid_1d_32k((t_q.div_ceil(16) * n_heads) as u32);
        ctx.dispatch(
            ctx.pipes.enc_attn_hd64,
            &[q, k, v, out],
            &[false, false, false, true],
            as_bytes(&push),
            gx,
            gy,
            1,
        )?;
    } else {
        let (gx, gy) = grid_1d_32k((t_q * n_heads) as u32);
        ctx.dispatch(
            ctx.pipes.enc_attn,
            &[q, k, v, out],
            &[false, false, false, true],
            as_bytes(&push),
            gx,
            gy,
            1,
        )?;
    }
    ctx.barrier_compute();
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn dec_attn(
    ctx: &mut VkContext,
    q: VkBuffer,
    k: VkBuffer,
    v: VkBuffer,
    out: VkBuffer,
    n_q: usize,
    past_len: usize,
    t_kv: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    is_causal: bool,
    kv_cap: usize,
    is_fp16_hm: bool,
) -> RoarResult<()> {
    let push = DecAttnPush {
        n_q: n_q as u32,
        past_len: past_len as u32,
        t_kv: t_kv as u32,
        n_heads: n_heads as u32,
        n_kv_heads: n_kv_heads as u32,
        head_dim: head_dim as u32,
        is_causal: u32::from(is_causal),
        scale: 1.0 / (head_dim as f32).sqrt(),
        kv_cap: kv_cap as u32,
        flags: u32::from(is_fp16_hm),
    };
    let (gx, gy) = grid_1d_32k((n_q * n_heads) as u32);
    let pipe = if (head_dim == 64 || head_dim == 128) && ctx.pipes.dec_attn_sg != VK_NULL_HANDLE {
        ctx.pipes.dec_attn_sg
    } else {
        ctx.pipes.dec_attn
    };
    ctx.dispatch(
        pipe,
        &[q, k, v, out],
        &[false, false, false, true],
        as_bytes(&push),
        gx,
        gy,
        1,
    )?;
    ctx.barrier_compute();
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn kv_write_f16_ex(
    ctx: &mut VkContext,
    src: VkBuffer,
    dst: VkBuffer,
    n_tok: usize,
    n_kv_heads: usize,
    head_dim: usize,
    cap: usize,
    pos0: usize,
    emit_barrier: bool,
) -> RoarResult<()> {
    let push = KvWriteF16Push {
        n_tok: n_tok as u32,
        n_kv_heads: n_kv_heads as u32,
        head_dim: head_dim as u32,
        cap: cap as u32,
        pos0: pos0 as u32,
    };
    let total = (n_tok * n_kv_heads * (head_dim / 2)) as u32;
    let (gx, gy) = grid_1d_32k(total.div_ceil(64));
    ctx.dispatch(
        ctx.pipes.kv_write_f16,
        &[src, dst],
        &[false, true],
        as_bytes(&push),
        gx,
        gy,
        1,
    )?;
    if emit_barrier {
        ctx.barrier_compute();
    }
    Ok(())
}

pub fn kv_write_ex(
    ctx: &mut VkContext,
    src: VkBuffer,
    dst: VkBuffer,
    n_elems: usize,
    src_off: u32,
    dst_off: u32,
    emit_barrier: bool,
) -> RoarResult<()> {
    let push = KvWritePush {
        n_elems: n_elems as u32,
        src_off,
        dst_off,
    };
    ctx.dispatch(
        ctx.pipes.kv_write,
        &[src, dst],
        &[false, true],
        as_bytes(&push),
        (n_elems as u32).div_ceil(64),
        1,
        1,
    )?;
    if emit_barrier {
        ctx.barrier_compute();
    }
    Ok(())
}

#[inline]
#[allow(dead_code)]
pub fn kv_write(
    ctx: &mut VkContext,
    src: VkBuffer,
    dst: VkBuffer,
    n_elems: usize,
    src_off: u32,
    dst_off: u32,
) -> RoarResult<()> {
    kv_write_ex(ctx, src, dst, n_elems, src_off, dst_off, true)
}
