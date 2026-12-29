use roar_core::gguf::quant::{bf16_to_f32, dequantize_q8_0, f16_to_f32, Q8_0_BLOCK_BYTES, Q8_0_BLOCK_ELEMS};
use roar_core::gguf::{GgmlType, GgufFile};
use roar_core::{RoarError, RoarResult};
use roar_cpu::parakeet::weights::{fold_batch_norm, ConvNormType, HParams, NORM_EPS};

use crate::vk::buffer::{free_buffer, madvise_dontneed, SlabSlice, SlabWriter, VkBuf};
use crate::vk::matrix::q8_0_soa_strides;
use crate::vk::VkContext;

#[derive(Clone, Copy, Debug)]
pub struct GpuF32Slice {
    pub slab: usize,
    pub off: u32,
    pub len: usize,
}

#[derive(Clone, Copy, Debug)]
pub enum GpuWeight {
    Q8SoA {
        k: usize,
        n: usize,
        qs_slab: usize,
        qs_word_off: u32,
        row_qs_words: u32,
        sc_slab: usize,
        sc_word_off: u32,
        row_sc_words: u32,
    },
    F16 {
        k: usize,
        n: usize,
        slab: usize,
        word_off: u32,
    },
    F32 {
        k: usize,
        n: usize,
        slab: usize,
        off: u32,
    },
}

impl GpuWeight {
    #[inline]
    pub fn n(&self) -> usize {
        match *self {
            Self::Q8SoA { n, .. } | Self::F16 { n, .. } | Self::F32 { n, .. } => n,
        }
    }
    #[inline]
    pub fn k(&self) -> usize {
        match *self {
            Self::Q8SoA { k, .. } | Self::F16 { k, .. } | Self::F32 { k, .. } => k,
        }
    }
}

pub struct GpuPreEncode {
    pub conv0_w: GpuF32Slice,
    pub conv0_b: GpuF32Slice,
    pub conv2_w: GpuF32Slice,
    pub conv2_b: GpuF32Slice,
    pub conv3_w: GpuF32Slice,
    pub conv3_b: GpuF32Slice,
    pub conv5_w: GpuF32Slice,
    pub conv5_b: GpuF32Slice,
    pub conv6_w: GpuF32Slice,
    pub conv6_b: GpuF32Slice,
    pub out_w: GpuWeight,
    pub out_b: GpuF32Slice,
}

pub struct GpuConformerBlock {
    pub norm_ff1_w: GpuF32Slice,
    pub norm_ff1_b: GpuF32Slice,
    pub ff1_lin1_w: GpuWeight,
    pub ff1_lin1_b: Option<GpuF32Slice>,
    pub ff1_lin2_w: GpuWeight,
    pub ff1_lin2_b: Option<GpuF32Slice>,

    pub norm_attn_w: GpuF32Slice,
    pub norm_attn_b: GpuF32Slice,
    pub attn_q_w: GpuWeight,
    pub attn_q_b: Option<GpuF32Slice>,
    pub attn_k_w: GpuWeight,
    pub attn_k_b: Option<GpuF32Slice>,
    pub attn_v_w: GpuWeight,
    pub attn_v_b: Option<GpuF32Slice>,
    pub attn_out_w: GpuWeight,
    pub attn_out_b: Option<GpuF32Slice>,
    pub attn_pos_w: GpuWeight,
    pub attn_pos_u: GpuF32Slice,
    pub attn_pos_v: GpuF32Slice,

    pub norm_conv_w: GpuF32Slice,
    pub norm_conv_b: GpuF32Slice,
    pub conv_pw1_w: GpuWeight,
    pub conv_pw1_b: Option<GpuF32Slice>,
    pub conv_dw_w: GpuF32Slice,
    pub conv_dw_b: GpuF32Slice,
    pub conv_bn_alpha: GpuF32Slice,
    pub conv_bn_beta: GpuF32Slice,
    pub conv_pw2_w: GpuWeight,
    pub conv_pw2_b: Option<GpuF32Slice>,

    pub norm_ff2_w: GpuF32Slice,
    pub norm_ff2_b: GpuF32Slice,
    pub ff2_lin1_w: GpuWeight,
    pub ff2_lin1_b: Option<GpuF32Slice>,
    pub ff2_lin2_w: GpuWeight,
    pub ff2_lin2_b: Option<GpuF32Slice>,

    pub norm_out_w: GpuF32Slice,
    pub norm_out_b: GpuF32Slice,
}

pub struct GpuParakeetWeights {
    pub qs_slabs: Vec<VkBuf>,
    pub sc_slabs: Vec<VkBuf>,
    pub f16_slabs: Vec<VkBuf>,
    pub f32_slabs: Vec<VkBuf>,

    pub pre_encode: GpuPreEncode,
    pub blocks: Vec<GpuConformerBlock>,
    pub zero_d: GpuF32Slice,
}

impl GpuParakeetWeights {
    #[inline]
    pub fn f32_binding(&self, s: GpuF32Slice) -> (crate::vk::ffi::VkBuffer, u64) {
        (self.f32_slabs[s.slab].buffer, u64::from(s.off) * 4)
    }

    pub fn free(mut self, ctx: &VkContext) {
        for s in &mut self.qs_slabs {
            free_buffer(ctx, s);
        }
        for s in &mut self.sc_slabs {
            free_buffer(ctx, s);
        }
        for s in &mut self.f16_slabs {
            free_buffer(ctx, s);
        }
        for s in &mut self.f32_slabs {
            free_buffer(ctx, s);
        }
    }
}

fn push_f32(ctx: &mut VkContext, b: &mut SlabWriter, data: &[f32]) -> RoarResult<GpuF32Slice> {
    let s: SlabSlice = b.push_f32(ctx, data)?;
    Ok(GpuF32Slice {
        slab: s.slab_idx,
        off: s.word_off,
        len: data.len(),
    })
}

fn read_tensor_f32(file: &GgufFile, name: &str, expected_elems: usize) -> RoarResult<Vec<f32>> {
    let info = file
        .tensor_info(name)
        .ok_or_else(|| RoarError::bad_file(format!("parakeet-vk: missing tensor '{name}'")))?;
    let elems = info.n_elements();
    if elems != expected_elems {
        return Err(RoarError::bad_file(format!(
            "parakeet-vk: tensor '{name}' has {elems} elems, expected {expected_elems}"
        )));
    }
    let raw = file.tensor_bytes(name)?;
    let mut out = vec![0.0f32; elems];
    match info.dtype {
        GgmlType::F32 => {
            for (slot, &chunk) in out.iter_mut().zip(raw.as_chunks::<4>().0) {
                *slot = f32::from_le_bytes(chunk);
            }
        }
        GgmlType::F16 => {
            for (slot, &chunk) in out.iter_mut().zip(raw.as_chunks::<2>().0) {
                *slot = f16_to_f32(u16::from_le_bytes(chunk));
            }
        }
        GgmlType::BF16 => {
            for (slot, &chunk) in out.iter_mut().zip(raw.as_chunks::<2>().0) {
                *slot = bf16_to_f32(u16::from_le_bytes(chunk));
            }
        }
        GgmlType::Q8_0 => {
            let nb = elems / Q8_0_BLOCK_ELEMS;
            if raw.len() != nb * Q8_0_BLOCK_BYTES {
                return Err(RoarError::bad_file(format!(
                    "parakeet-vk: bad Q8_0 size for '{name}'"
                )));
            }
            dequantize_q8_0(raw, &mut out)?;
        }
        other => {
            return Err(RoarError::bad_file(format!(
                "parakeet-vk: unsupported dtype {other:?} for '{name}'"
            )));
        }
    }
    madvise_dontneed(raw);
    Ok(out)
}

fn load_f32_gpu(
    ctx: &mut VkContext,
    file: &GgufFile,
    f32_w: &mut SlabWriter,
    name: &str,
    expected_elems: usize,
) -> RoarResult<GpuF32Slice> {
    let info = file
        .tensor_info(name)
        .ok_or_else(|| RoarError::bad_file(format!("parakeet-vk: missing tensor '{name}'")))?;
    if info.dtype == GgmlType::F32 && info.n_elements() == expected_elems {
        let raw = file.tensor_bytes(name)?;
        let s = f32_w.push_bytes(ctx, raw)?;
        madvise_dontneed(raw);
        return Ok(GpuF32Slice {
            slab: s.slab_idx,
            off: s.word_off,
            len: expected_elems,
        });
    }
    let vals = read_tensor_f32(file, name, expected_elems)?;
    push_f32(ctx, f32_w, &vals)
}

fn load_opt_bias_gpu(
    ctx: &mut VkContext,
    file: &GgufFile,
    f32_w: &mut SlabWriter,
    name: &str,
    expected_len: usize,
    required: bool,
) -> RoarResult<Option<GpuF32Slice>> {
    if file.tensor_info(name).is_some() {
        Ok(Some(load_f32_gpu(ctx, file, f32_w, name, expected_len)?))
    } else if required {
        Err(RoarError::bad_file(format!(
            "parakeet-vk: missing required bias '{name}'"
        )))
    } else {
        Ok(None)
    }
}

fn load_weight_gpu(
    ctx: &mut VkContext,
    file: &GgufFile,
    qs_w: &mut SlabWriter,
    sc_w: &mut SlabWriter,
    f16_w: &mut SlabWriter,
    f32_w: &mut SlabWriter,
    name: &str,
    expected_k: usize,
    expected_n: usize,
) -> RoarResult<GpuWeight> {
    let info = file
        .tensor_info(name)
        .ok_or_else(|| RoarError::bad_file(format!("parakeet-vk: missing tensor '{name}'")))?;
    let (k, n) = match info.dims.as_slice() {
        [dk, dn] => (*dk as usize, *dn as usize),
        [1, dk, dn] => (*dk as usize, *dn as usize),
        dims => {
            return Err(RoarError::bad_file(format!(
                "parakeet-vk: tensor '{name}' unexpected shape {dims:?}"
            )));
        }
    };
    if k != expected_k || n != expected_n {
        return Err(RoarError::bad_file(format!(
            "parakeet-vk: tensor '{name}' shape [{k}, {n}] != expected [{expected_k}, {expected_n}]"
        )));
    }
    let bytes = file.tensor_bytes(name)?;
    match info.dtype {
        GgmlType::Q8_0 => {
            if !k.is_multiple_of(32) {
                return Err(RoarError::bad_file(format!(
                    "parakeet-vk: Q8_0 tensor '{name}' k={k} not multiple of 32"
                )));
            }
            let (qslice, sslice, row_qs_words, row_sc_words) =
                SlabWriter::stream_q8_0(ctx, qs_w, sc_w, bytes, n, k)?;
            madvise_dontneed(bytes);
            Ok(GpuWeight::Q8SoA {
                k,
                n,
                qs_slab: qslice.slab_idx,
                qs_word_off: qslice.word_off,
                row_qs_words,
                sc_slab: sslice.slab_idx,
                sc_word_off: sslice.word_off,
                row_sc_words,
            })
        }
        GgmlType::F16 => {
            // Stream raw IEEE-754 binary16 bytes straight into slab (pad trailing u16 to u32).
            let n_words = (n * k).div_ceil(2);
            let sl = f16_w.write_with(ctx, n_words * 4, |dst| {
                let copy_len = bytes.len().min(dst.len());
                dst[..copy_len].copy_from_slice(&bytes[..copy_len]);
                if copy_len < dst.len() {
                    dst[copy_len..].fill(0);
                }
            })?;
            madvise_dontneed(bytes);
            Ok(GpuWeight::F16 {
                k,
                n,
                slab: sl.slab_idx,
                word_off: sl.word_off,
            })
        }
        GgmlType::F32 => {
            let sl = f32_w.push_bytes(ctx, bytes)?;
            madvise_dontneed(bytes);
            Ok(GpuWeight::F32 {
                k,
                n,
                slab: sl.slab_idx,
                off: sl.word_off,
            })
        }
        GgmlType::BF16 => {
            let vals = read_tensor_f32(file, name, n * k)?;
            let sl = f32_w.push_f32(ctx, &vals)?;
            Ok(GpuWeight::F32 {
                k,
                n,
                slab: sl.slab_idx,
                off: sl.word_off,
            })
        }
        other => Err(RoarError::bad_file(format!(
            "parakeet-vk: unsupported dtype {other:?} for '{name}'"
        ))),
    }
}

/// Pass 1 (metadata only, zero mmap page faults): compute exact slab byte capacities.
fn plan_parakeet_slabs(
    file: &GgufFile,
    hp: &HParams,
    slab_cap: usize,
    align: usize,
) -> (Vec<usize>, Vec<usize>, Vec<usize>, Vec<usize>) {
    let mut qs_sz = Vec::new();
    let mut sc_sz = Vec::new();
    let mut f16_sz = Vec::new();
    let mut f32_sz = Vec::new();

    let d = hp.enc_d_model;
    let d_ff = hp.enc_d_ff;
    let sc = hp.enc_subsampling_channels;
    let k = hp.enc_conv_kernel;
    let flat_in = sc * (hp.fe_num_mels / hp.enc_subsampling_factor);

    // zero_d
    f32_sz.push(d * 4);

    macro_rules! plan_w {
        ($name:expr, $ek:expr, $en:expr) => {
            if let Some(info) = file.tensor_info($name) {
                match info.dtype {
                    GgmlType::Q8_0 => {
                        let (rqs, rsc) = q8_0_soa_strides($ek);
                        qs_sz.push($en * rqs * 4);
                        sc_sz.push($en * rsc * 4);
                    }
                    GgmlType::F16 => f16_sz.push(($en * $ek).div_ceil(2) * 4),
                    GgmlType::F32 | GgmlType::BF16 => f32_sz.push($en * $ek * 4),
                    _ => {}
                }
            }
        };
    }

    macro_rules! plan_f32 {
        ($name:expr, $elems:expr) => {
            if file.tensor_info($name).is_some() {
                f32_sz.push($elems * 4);
            }
        };
    }

    for (n, e) in [
        ("enc.pre_encode.conv.0.weight", sc * 9),
        ("enc.pre_encode.conv.0.bias", sc),
        ("enc.pre_encode.conv.2.weight", sc * 9),
        ("enc.pre_encode.conv.2.bias", sc),
        ("enc.pre_encode.conv.3.weight", sc * sc),
        ("enc.pre_encode.conv.3.bias", sc),
        ("enc.pre_encode.conv.5.weight", sc * 9),
        ("enc.pre_encode.conv.5.bias", sc),
        ("enc.pre_encode.conv.6.weight", sc * sc),
        ("enc.pre_encode.conv.6.bias", sc),
        ("enc.pre_encode.out.bias", d),
    ] {
        plan_f32!(n, e);
    }
    plan_w!("enc.pre_encode.out.weight", flat_in, d);

    for i in 0..hp.enc_n_layers {
        let p = format!("enc.blocks.{i}");
        // Folded BN alpha/beta (or LN weight/bias)
        f32_sz.push(d * 4);
        f32_sz.push(d * 4);

        plan_f32!(&format!("{p}.norm_ff1.weight"), d);
        plan_f32!(&format!("{p}.norm_ff1.bias"), d);
        plan_w!(&format!("{p}.ff1.linear1.weight"), d, d_ff);
        plan_f32!(&format!("{p}.ff1.linear1.bias"), d_ff);
        plan_w!(&format!("{p}.ff1.linear2.weight"), d_ff, d);
        plan_f32!(&format!("{p}.ff1.linear2.bias"), d);

        plan_f32!(&format!("{p}.norm_attn.weight"), d);
        plan_f32!(&format!("{p}.norm_attn.bias"), d);
        plan_w!(&format!("{p}.attn.linear_q.weight"), d, d);
        plan_f32!(&format!("{p}.attn.linear_q.bias"), d);
        plan_w!(&format!("{p}.attn.linear_k.weight"), d, d);
        plan_f32!(&format!("{p}.attn.linear_k.bias"), d);
        plan_w!(&format!("{p}.attn.linear_v.weight"), d, d);
        plan_f32!(&format!("{p}.attn.linear_v.bias"), d);
        plan_w!(&format!("{p}.attn.linear_out.weight"), d, d);
        plan_f32!(&format!("{p}.attn.linear_out.bias"), d);
        plan_w!(&format!("{p}.attn.linear_pos.weight"), d, d);
        plan_f32!(&format!("{p}.attn.pos_bias_u"), d);
        plan_f32!(&format!("{p}.attn.pos_bias_v"), d);

        plan_f32!(&format!("{p}.norm_conv.weight"), d);
        plan_f32!(&format!("{p}.norm_conv.bias"), d);
        plan_w!(&format!("{p}.conv.pointwise1.weight"), d, 2 * d);
        plan_f32!(&format!("{p}.conv.pointwise1.bias"), 2 * d);
        plan_f32!(&format!("{p}.conv.depthwise.weight"), d * k);
        plan_f32!(&format!("{p}.conv.depthwise.bias"), d);
        plan_w!(&format!("{p}.conv.pointwise2.weight"), d, d);
        plan_f32!(&format!("{p}.conv.pointwise2.bias"), d);

        plan_f32!(&format!("{p}.norm_ff2.weight"), d);
        plan_f32!(&format!("{p}.norm_ff2.bias"), d);
        plan_w!(&format!("{p}.ff2.linear1.weight"), d, d_ff);
        plan_f32!(&format!("{p}.ff2.linear1.bias"), d_ff);
        plan_w!(&format!("{p}.ff2.linear2.weight"), d_ff, d);
        plan_f32!(&format!("{p}.ff2.linear2.bias"), d);

        plan_f32!(&format!("{p}.norm_out.weight"), d);
        plan_f32!(&format!("{p}.norm_out.bias"), d);
    }

    (
        SlabWriter::plan_slab_caps(&qs_sz, slab_cap, align),
        SlabWriter::plan_slab_caps(&sc_sz, slab_cap, align),
        SlabWriter::plan_slab_caps(&f16_sz, slab_cap, align),
        SlabWriter::plan_slab_caps(&f32_sz, slab_cap, align),
    )
}

pub fn load_parakeet_weights_gpu(
    ctx: &mut VkContext,
    file: &GgufFile,
    hp: &HParams,
) -> RoarResult<GpuParakeetWeights> {
    if hp.enc_head_dim > 256 {
        return Err(RoarError::unsupported_model(format!(
            "parakeet-vk: head_dim {} exceeds 256",
            hp.enc_head_dim
        )));
    }

    let d = hp.enc_d_model;
    let d_ff = hp.enc_d_ff;
    let sc = hp.enc_subsampling_channels;
    let k = hp.enc_conv_kernel;
    let flat_in = sc * (hp.fe_num_mels / hp.enc_subsampling_factor);
    let ub = hp.enc_use_bias;

    let slab_cap = ctx.max_storage_buffer_range.min(112 * 1024 * 1024);
    let align = ctx.min_ssbo_offset_align;
    let (qs_caps, sc_caps, f16_caps, f32_caps) = plan_parakeet_slabs(file, hp, slab_cap, align);

    let mut qs_w = SlabWriter::new(ctx, qs_caps, align);
    let mut sc_w = SlabWriter::new(ctx, sc_caps, align);
    let mut f16_w = SlabWriter::new(ctx, f16_caps, align);
    let mut f32_w = SlabWriter::new(ctx, f32_caps, align);

    let res = (|| -> RoarResult<_> {
        let zero_d = push_f32(ctx, &mut f32_w, &vec![0.0f32; d])?;

        let pre_encode = GpuPreEncode {
            conv0_w: load_f32_gpu(ctx, file, &mut f32_w, "enc.pre_encode.conv.0.weight", sc * 9)?,
            conv0_b: load_f32_gpu(ctx, file, &mut f32_w, "enc.pre_encode.conv.0.bias", sc)?,
            conv2_w: load_f32_gpu(ctx, file, &mut f32_w, "enc.pre_encode.conv.2.weight", sc * 9)?,
            conv2_b: load_f32_gpu(ctx, file, &mut f32_w, "enc.pre_encode.conv.2.bias", sc)?,
            conv3_w: load_f32_gpu(ctx, file, &mut f32_w, "enc.pre_encode.conv.3.weight", sc * sc)?,
            conv3_b: load_f32_gpu(ctx, file, &mut f32_w, "enc.pre_encode.conv.3.bias", sc)?,
            conv5_w: load_f32_gpu(ctx, file, &mut f32_w, "enc.pre_encode.conv.5.weight", sc * 9)?,
            conv5_b: load_f32_gpu(ctx, file, &mut f32_w, "enc.pre_encode.conv.5.bias", sc)?,
            conv6_w: load_f32_gpu(ctx, file, &mut f32_w, "enc.pre_encode.conv.6.weight", sc * sc)?,
            conv6_b: load_f32_gpu(ctx, file, &mut f32_w, "enc.pre_encode.conv.6.bias", sc)?,
            out_w: load_weight_gpu(
                ctx, file, &mut qs_w, &mut sc_w, &mut f16_w, &mut f32_w,
                "enc.pre_encode.out.weight", flat_in, d,
            )?,
            out_b: load_f32_gpu(ctx, file, &mut f32_w, "enc.pre_encode.out.bias", d)?,
        };

        let mut blocks = Vec::with_capacity(hp.enc_n_layers);
        for i in 0..hp.enc_n_layers {
            let p = format!("enc.blocks.{i}");
            let (conv_bn_alpha, conv_bn_beta) = if hp.enc_conv_norm_type == ConvNormType::BatchNorm {
                let bn_w = read_tensor_f32(file, &format!("{p}.conv.bn.weight"), d)?;
                let bn_b = read_tensor_f32(file, &format!("{p}.conv.bn.bias"), d)?;
                let rm = read_tensor_f32(file, &format!("{p}.conv.bn.running_mean"), d)?;
                let rv = read_tensor_f32(file, &format!("{p}.conv.bn.running_var"), d)?;
                let (a, b) = fold_batch_norm(&bn_w, &bn_b, &rm, &rv, NORM_EPS);
                (push_f32(ctx, &mut f32_w, &a)?, push_f32(ctx, &mut f32_w, &b)?)
            } else {
                let ln_w = load_f32_gpu(ctx, file, &mut f32_w, &format!("{p}.conv.bn.weight"), d)?;
                let ln_b = load_f32_gpu(ctx, file, &mut f32_w, &format!("{p}.conv.bn.bias"), d)?;
                (ln_w, ln_b)
            };

            let conv_dw_b =
                load_opt_bias_gpu(ctx, file, &mut f32_w, &format!("{p}.conv.depthwise.bias"), d, ub)?
                    .unwrap_or(zero_d);

            blocks.push(GpuConformerBlock {
                norm_ff1_w: load_f32_gpu(ctx, file, &mut f32_w, &format!("{p}.norm_ff1.weight"), d)?,
                norm_ff1_b: load_f32_gpu(ctx, file, &mut f32_w, &format!("{p}.norm_ff1.bias"), d)?,
                ff1_lin1_w: load_weight_gpu(ctx, file, &mut qs_w, &mut sc_w, &mut f16_w, &mut f32_w, &format!("{p}.ff1.linear1.weight"), d, d_ff)?,
                ff1_lin1_b: load_opt_bias_gpu(ctx, file, &mut f32_w, &format!("{p}.ff1.linear1.bias"), d_ff, ub)?,
                ff1_lin2_w: load_weight_gpu(ctx, file, &mut qs_w, &mut sc_w, &mut f16_w, &mut f32_w, &format!("{p}.ff1.linear2.weight"), d_ff, d)?,
                ff1_lin2_b: load_opt_bias_gpu(ctx, file, &mut f32_w, &format!("{p}.ff1.linear2.bias"), d, ub)?,

                norm_attn_w: load_f32_gpu(ctx, file, &mut f32_w, &format!("{p}.norm_attn.weight"), d)?,
                norm_attn_b: load_f32_gpu(ctx, file, &mut f32_w, &format!("{p}.norm_attn.bias"), d)?,
                attn_q_w: load_weight_gpu(ctx, file, &mut qs_w, &mut sc_w, &mut f16_w, &mut f32_w, &format!("{p}.attn.linear_q.weight"), d, d)?,
                attn_q_b: load_opt_bias_gpu(ctx, file, &mut f32_w, &format!("{p}.attn.linear_q.bias"), d, ub)?,
                attn_k_w: load_weight_gpu(ctx, file, &mut qs_w, &mut sc_w, &mut f16_w, &mut f32_w, &format!("{p}.attn.linear_k.weight"), d, d)?,
                attn_k_b: load_opt_bias_gpu(ctx, file, &mut f32_w, &format!("{p}.attn.linear_k.bias"), d, ub)?,
                attn_v_w: load_weight_gpu(ctx, file, &mut qs_w, &mut sc_w, &mut f16_w, &mut f32_w, &format!("{p}.attn.linear_v.weight"), d, d)?,
                attn_v_b: load_opt_bias_gpu(ctx, file, &mut f32_w, &format!("{p}.attn.linear_v.bias"), d, ub)?,
                attn_out_w: load_weight_gpu(ctx, file, &mut qs_w, &mut sc_w, &mut f16_w, &mut f32_w, &format!("{p}.attn.linear_out.weight"), d, d)?,
                attn_out_b: load_opt_bias_gpu(ctx, file, &mut f32_w, &format!("{p}.attn.linear_out.bias"), d, ub)?,
                attn_pos_w: load_weight_gpu(ctx, file, &mut qs_w, &mut sc_w, &mut f16_w, &mut f32_w, &format!("{p}.attn.linear_pos.weight"), d, d)?,
                attn_pos_u: load_f32_gpu(ctx, file, &mut f32_w, &format!("{p}.attn.pos_bias_u"), d)?,
                attn_pos_v: load_f32_gpu(ctx, file, &mut f32_w, &format!("{p}.attn.pos_bias_v"), d)?,

                norm_conv_w: load_f32_gpu(ctx, file, &mut f32_w, &format!("{p}.norm_conv.weight"), d)?,
                norm_conv_b: load_f32_gpu(ctx, file, &mut f32_w, &format!("{p}.norm_conv.bias"), d)?,
                conv_pw1_w: load_weight_gpu(ctx, file, &mut qs_w, &mut sc_w, &mut f16_w, &mut f32_w, &format!("{p}.conv.pointwise1.weight"), d, 2 * d)?,
                conv_pw1_b: load_opt_bias_gpu(ctx, file, &mut f32_w, &format!("{p}.conv.pointwise1.bias"), 2 * d, ub)?,
                conv_dw_w: load_f32_gpu(ctx, file, &mut f32_w, &format!("{p}.conv.depthwise.weight"), d * k)?,
                conv_dw_b,
                conv_bn_alpha,
                conv_bn_beta,
                conv_pw2_w: load_weight_gpu(ctx, file, &mut qs_w, &mut sc_w, &mut f16_w, &mut f32_w, &format!("{p}.conv.pointwise2.weight"), d, d)?,
                conv_pw2_b: load_opt_bias_gpu(ctx, file, &mut f32_w, &format!("{p}.conv.pointwise2.bias"), d, ub)?,

                norm_ff2_w: load_f32_gpu(ctx, file, &mut f32_w, &format!("{p}.norm_ff2.weight"), d)?,
                norm_ff2_b: load_f32_gpu(ctx, file, &mut f32_w, &format!("{p}.norm_ff2.bias"), d)?,
                ff2_lin1_w: load_weight_gpu(ctx, file, &mut qs_w, &mut sc_w, &mut f16_w, &mut f32_w, &format!("{p}.ff2.linear1.weight"), d, d_ff)?,
                ff2_lin1_b: load_opt_bias_gpu(ctx, file, &mut f32_w, &format!("{p}.ff2.linear1.bias"), d_ff, ub)?,
                ff2_lin2_w: load_weight_gpu(ctx, file, &mut qs_w, &mut sc_w, &mut f16_w, &mut f32_w, &format!("{p}.ff2.linear2.weight"), d_ff, d)?,
                ff2_lin2_b: load_opt_bias_gpu(ctx, file, &mut f32_w, &format!("{p}.ff2.linear2.bias"), d, ub)?,

                norm_out_w: load_f32_gpu(ctx, file, &mut f32_w, &format!("{p}.norm_out.weight"), d)?,
                norm_out_b: load_f32_gpu(ctx, file, &mut f32_w, &format!("{p}.norm_out.bias"), d)?,
            });
        }
        Ok((pre_encode, blocks, zero_d))
    })();

    let (pre_encode, blocks, zero_d) = match res {
        Ok(v) => v,
        Err(e) => {
            qs_w.abort(ctx);
            sc_w.abort(ctx);
            f16_w.abort(ctx);
            f32_w.abort(ctx);
            return Err(e);
        }
    };

    let qs_slabs = qs_w.finish(ctx)?;
    let sc_slabs = sc_w.finish(ctx)?;
    let f16_slabs = f16_w.finish(ctx)?;
    let f32_slabs = f32_w.finish(ctx)?;

    Ok(GpuParakeetWeights {
        qs_slabs,
        sc_slabs,
        f16_slabs,
        f32_slabs,
        pre_encode,
        blocks,
        zero_d,
    })
}
