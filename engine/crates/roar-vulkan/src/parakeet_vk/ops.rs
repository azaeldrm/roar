use roar_core::RoarResult;

use crate::vk::buffer::VkBuf;
use crate::vk::ffi::{VkBuffer, VK_NULL_HANDLE};
use crate::vk::push::{
    as_bytes, ActKind, Conv2dPush, DenseGemmPush, DwConv1dPush, ElemPush, NormPush, Q8GemmPush,
    QuantActPush, RelPosAttnPush,
};
use crate::vk::{VkContext, VkTier};

use super::weights::{GpuF32Slice, GpuParakeetWeights, GpuWeight};

#[inline]
pub fn grid_1d_32k(groups: u32) -> (u32, u32) {
    if groups <= 32768 {
        (groups, 1)
    } else {
        (32768, groups.div_ceil(32768))
    }
}

#[allow(clippy::too_many_arguments)]
pub fn conv2d_sub(
    ctx: &mut VkContext,
    w: &GpuParakeetWeights,
    in_buf: VkBuffer,
    weight: GpuF32Slice,
    bias: GpuF32Slice,
    out_buf: VkBuffer,
    mode: u32,
    c_in: usize,
    h_in: usize,
    w_in: usize,
    c_out: usize,
    h_out: usize,
    w_out: usize,
    h_valid: usize,
    kh: usize,
    kw: usize,
    stride: usize,
    pad: usize,
    act_mode: u32, // 0 = none, 1 = silu, 2 = relu
) -> RoarResult<()> {
    let total = (c_out * h_out * w_out) as u32;
    let push = Conv2dPush {
        mode,
        c_in: c_in as u32,
        h_in: h_in as u32,
        w_in: w_in as u32,
        c_out: c_out as u32,
        h_out: h_out as u32,
        w_out: w_out as u32,
        h_valid: h_valid as u32,
        kh: kh as u32,
        kw: kw as u32,
        stride: stride as u32,
        pad: pad as u32,
        has_bias: 1,
        apply_silu: act_mode,
    };
    if mode == 2 && ctx.pipes.pw_conv2d != VK_NULL_HANDLE {
        let gx = ((h_out * w_out) as u32).div_ceil(32);
        let gy = (c_out as u32).div_ceil(32);
        ctx.dispatch_off(
            ctx.pipes.pw_conv2d,
            &[
                (in_buf, 0),
                w.f32_binding(weight),
                w.f32_binding(bias),
                (out_buf, 0),
            ],
            &[false, false, false, true],
            as_bytes(&push),
            gx,
            gy,
            1,
        )?;
    } else {
        ctx.dispatch_off(
            ctx.pipes.conv2d_sub,
            &[
                (in_buf, 0),
                w.f32_binding(weight),
                w.f32_binding(bias),
                (out_buf, 0),
            ],
            &[false, false, false, true],
            as_bytes(&push),
            total.div_ceil(64),
            1,
            1,
        )?;
    }
    ctx.barrier_compute();
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn dw_conv1d(
    ctx: &mut VkContext,
    w: &GpuParakeetWeights,
    in_buf: VkBuffer,
    weight: GpuF32Slice,
    bias: GpuF32Slice,
    alpha: GpuF32Slice,
    beta: GpuF32Slice,
    out_buf: VkBuffer,
    t_len: usize,
    t_valid: usize,
    channels: usize,
    kernel_size: usize,
    pad_left: usize,
    flags: u32, // bit0 = silu, bit1 = skip_bn
) -> RoarResult<()> {
    let total = (t_len * channels) as u32;
    let push = DwConv1dPush {
        t_len: t_len as u32,
        t_valid: t_valid as u32,
        channels: channels as u32,
        kernel_size: kernel_size as u32,
        pad: pad_left as u32,
        apply_silu: flags,
    };
    ctx.dispatch_off(
        ctx.pipes.dw_conv1d,
        &[
            (in_buf, 0),
            w.f32_binding(weight),
            w.f32_binding(bias),
            w.f32_binding(alpha),
            w.f32_binding(beta),
            (out_buf, 0),
        ],
        &[false, false, false, false, false, true],
        as_bytes(&push),
        total.div_ceil(64),
        1,
        1,
    )?;
    ctx.barrier_compute();
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn layer_norm_rows(
    ctx: &mut VkContext,
    w: &GpuParakeetWeights,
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

#[allow(clippy::too_many_arguments)]
fn elem_op(
    ctx: &mut VkContext,
    a: VkBuffer,
    b: VkBuffer,
    out: VkBuffer,
    push: ElemPush,
) -> RoarResult<()> {
    let groups = push.n.div_ceil(256).min(65535);
    ctx.dispatch(
        ctx.pipes.elem,
        &[a, b, out, VK_NULL_HANDLE, VK_NULL_HANDLE],
        &[false, false, true, false, false],
        as_bytes(&push),
        groups,
        1,
        1,
    )?;
    ctx.barrier_compute();
    Ok(())
}

pub fn silu_inplace(ctx: &mut VkContext, buf: VkBuffer, n: usize) -> RoarResult<()> {
    elem_op(
        ctx,
        VK_NULL_HANDLE,
        VK_NULL_HANDLE,
        buf,
        ElemPush {
            mode: 9,
            n: n as u32,
            ..Default::default()
        },
    )
}

pub fn scale_inplace(ctx: &mut VkContext, buf: VkBuffer, n: usize, scale: f32) -> RoarResult<()> {
    elem_op(
        ctx,
        VK_NULL_HANDLE,
        VK_NULL_HANDLE,
        buf,
        ElemPush {
            mode: 11,
            n: n as u32,
            scale,
            ..Default::default()
        },
    )
}

pub fn glu_rows(
    ctx: &mut VkContext,
    x: VkBuffer,
    out: VkBuffer,
    rows: usize,
    dim: usize,
) -> RoarResult<()> {
    elem_op(
        ctx,
        x,
        VK_NULL_HANDLE,
        out,
        ElemPush {
            mode: 1,
            n: (rows * dim) as u32,
            dim: dim as u32,
            ..Default::default()
        },
    )
}

pub fn mel_transpose(
    ctx: &mut VkContext,
    mel: VkBuffer,
    out: VkBuffer,
    n_mels: usize,
    n_frames: usize,
) -> RoarResult<()> {
    elem_op(
        ctx,
        mel,
        VK_NULL_HANDLE,
        out,
        ElemPush {
            mode: 3,
            n: (n_mels * n_frames) as u32,
            dim: n_mels as u32,
            p0: n_frames as u32,
            ..Default::default()
        },
    )
}

pub fn sub_flatten(
    ctx: &mut VkContext,
    sub: VkBuffer,
    out: VkBuffer,
    sc: usize,
    t_full: usize,
    t_out: usize,
    f_cur: usize,
) -> RoarResult<()> {
    elem_op(
        ctx,
        sub,
        VK_NULL_HANDLE,
        out,
        ElemPush {
            mode: 4,
            n: (t_out * sc * f_cur) as u32,
            dim: sc as u32,
            p0: t_full as u32,
            p1: f_cur as u32,
            ..Default::default()
        },
    )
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

/// Pre-quantize activations `x_buf` (`[m, k]`) into `(xq_qs, xq_sc)` for shared DP4A linears.
/// Returns `true` if quantization was dispatched (and barrier emitted).
pub fn quantize_act(
    ctx: &mut VkContext,
    x_buf: VkBuffer,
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
        x_off: 0,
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
    w: &GpuParakeetWeights,
    lin: &GpuWeight,
    x_buf: VkBuffer,
    bias: Option<GpuF32Slice>,
    out_buf: VkBuffer,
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
                x_off: 0,
                out_off: 0,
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
                } else if ctx.pipes.q8_gemv_sg != VK_NULL_HANDLE && k.is_multiple_of(32) {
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
                        x_off: 0,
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
                if m >= 48 && n >= 48 && ctx.pipes.q8_gemm_dp4a_64 != VK_NULL_HANDLE {
                    let gx = (n as u32).div_ceil(64);
                    let gy = (m as u32).div_ceil(64);
                    ctx.dispatch(
                        ctx.pipes.q8_gemm_dp4a_64,
                        &[xqq.buffer, xqs.buffer, qs_buf, sc_buf, b_buf, out_buf],
                        &[false, false, false, false, false, true],
                        as_bytes(&push),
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
                        as_bytes(&push),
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
                x_off: 0,
                w_off: word_off,
                b_off,
                out_off: 0,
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
                x_off: 0,
                w_off: off,
                b_off,
                out_off: 0,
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
pub fn linear(
    ctx: &mut VkContext,
    w: &GpuParakeetWeights,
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
    let _ = linear_ex(
        ctx,
        w,
        lin,
        x_buf,
        bias,
        out_buf,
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
pub fn rel_pos_attn(
    ctx: &mut VkContext,
    w: &GpuParakeetWeights,
    q: VkBuffer,
    k: VkBuffer,
    v: VkBuffer,
    p: VkBuffer,
    pos_u: GpuF32Slice,
    pos_v: GpuF32Slice,
    out: VkBuffer,
    t_enc: usize,
    t_valid: usize,
    pos_len: usize,
    n_heads: usize,
    head_dim: usize,
    local_window: Option<(usize, usize)>,
) -> RoarResult<()> {
    let (is_local, w_left, w_right) = match local_window {
        Some((wl, wr)) => (1u32, wl as u32, wr as u32),
        None => (0u32, 0u32, 0u32),
    };
    let push = RelPosAttnPush {
        t_enc: t_enc as u32,
        t_valid: t_valid as u32,
        pos_len: pos_len as u32,
        n_heads: n_heads as u32,
        head_dim: head_dim as u32,
        is_local,
        w_left,
        w_right,
        scale: 1.0 / (head_dim as f32).sqrt(),
    };
    let (pipe, gx, gy) = if (head_dim == 64 || head_dim == 128)
        && ctx.pipes.rel_pos_shift_sg != VK_NULL_HANDLE
    {
        let (x, y) = grid_1d_32k((t_enc.div_ceil(8) * n_heads) as u32);
        (ctx.pipes.rel_pos_shift_sg, x, y)
    } else {
        let (x, y) = grid_1d_32k((t_enc * n_heads) as u32);
        (ctx.pipes.rel_pos_shift, x, y)
    };
    ctx.dispatch_off(
        pipe,
        &[
            (q, 0),
            (k, 0),
            (v, 0),
            (p, 0),
            w.f32_binding(pos_u),
            w.f32_binding(pos_v),
            (out, 0),
        ],
        &[false, false, false, false, false, false, true],
        as_bytes(&push),
        gx,
        gy,
        1,
    )?;
    ctx.barrier_compute();
    Ok(())
}
