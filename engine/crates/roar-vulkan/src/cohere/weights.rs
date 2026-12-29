use roar_core::gguf::quant::{bf16_to_f32, f16_to_f32};
use roar_core::gguf::{GgmlType, GgufFile, GgufMeta};
use roar_core::{RoarError, RoarResult};
use roar_cpu::cohere::weights::{subsample_length, HParams};

use crate::vk::buffer::{madvise_dontneed, SlabSlice, SlabWriter, VkBuf};
use crate::vk::matrix::q8_0_soa_strides;
use crate::vk::VkContext;

#[derive(Clone, Copy, Debug)]
pub struct GpuF32Slice {
    pub slab: usize,
    pub off: u32,
    pub len: usize,
}

#[derive(Clone, Copy, Debug)]
pub enum GpuLinearWeight {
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
    F32 {
        k: usize,
        n: usize,
        slab: usize,
        off: u32,
    },
}

impl GpuLinearWeight {
    #[inline]
    pub fn n(&self) -> usize {
        match *self {
            Self::Q8SoA { n, .. } | Self::F32 { n, .. } => n,
        }
    }
    #[inline]
    pub fn k(&self) -> usize {
        match *self {
            Self::Q8SoA { k, .. } | Self::F32 { k, .. } => k,
        }
    }
}

pub struct GpuPreEncode {
    pub conv0_w: GpuF32Slice,
    pub conv0_b: GpuF32Slice,
    pub dw_w: Vec<GpuF32Slice>,
    pub dw_b: Vec<GpuF32Slice>,
    pub pw_w: Vec<GpuF32Slice>,
    pub pw_b: Vec<GpuF32Slice>,
    pub out_w: GpuLinearWeight,
    pub out_b: GpuF32Slice,
}

pub struct GpuEncBlock {
    pub norm_ff1_w: GpuF32Slice,
    pub ff1_gate_w: GpuLinearWeight,
    pub ff1_up_w: GpuLinearWeight,
    pub ff1_gate_b: Option<GpuF32Slice>,
    pub ff1_up_b: Option<GpuF32Slice>,
    pub ff1_down_w: GpuLinearWeight,
    pub ff1_down_b: Option<GpuF32Slice>,

    pub norm_attn_w: GpuF32Slice,
    pub attn_q_w: GpuLinearWeight,
    pub attn_k_w: GpuLinearWeight,
    pub attn_v_w: GpuLinearWeight,
    pub attn_out_w: GpuLinearWeight,
    pub attn_out_b: Option<GpuF32Slice>,
    pub attn_q_norm: GpuF32Slice,
    pub attn_k_norm: GpuF32Slice,

    pub norm_conv_w: GpuF32Slice,
    pub conv_pw1_w: GpuLinearWeight,
    pub conv_pw1_b: Option<GpuF32Slice>,
    pub conv_dw_w: GpuF32Slice,
    pub conv_dw_b: GpuF32Slice,
    pub conv_bn_alpha: GpuF32Slice,
    pub conv_bn_beta: GpuF32Slice,
    pub conv_pw2_w: GpuLinearWeight,
    pub conv_pw2_b: Option<GpuF32Slice>,

    pub norm_ff2_w: GpuF32Slice,
    pub ff2_gate_w: GpuLinearWeight,
    pub ff2_up_w: GpuLinearWeight,
    pub ff2_gate_b: Option<GpuF32Slice>,
    pub ff2_up_b: Option<GpuF32Slice>,
    pub ff2_down_w: GpuLinearWeight,
    pub ff2_down_b: Option<GpuF32Slice>,
}

pub struct GpuDecBlock {
    pub norm_self_w: GpuF32Slice,
    pub self_q_w: GpuLinearWeight,
    pub self_k_w: GpuLinearWeight,
    pub self_v_w: GpuLinearWeight,
    pub self_out_w: GpuLinearWeight,
    pub self_q_norm: GpuF32Slice,
    pub self_k_norm: GpuF32Slice,

    pub norm_cross_w: GpuF32Slice,
    pub cross_q_w: GpuLinearWeight,
    pub cross_k_w: GpuLinearWeight,
    pub cross_v_w: GpuLinearWeight,
    pub cross_out_w: GpuLinearWeight,
    pub cross_q_norm: GpuF32Slice,
    pub cross_k_norm: GpuF32Slice,

    pub norm_ff_w: GpuF32Slice,
    pub ff_gate_w: GpuLinearWeight,
    pub ff_up_w: GpuLinearWeight,
    pub ff_down_w: GpuLinearWeight,
}

pub struct GpuCohereWeights {
    pub qs_slabs: Vec<VkBuf>,
    pub sc_slabs: Vec<VkBuf>,
    pub f32_slabs: Vec<VkBuf>,

    pub pre_encode: GpuPreEncode,
    pub enc_blocks: Vec<GpuEncBlock>,
    pub enc_final_norm: GpuF32Slice,
    pub enc_dec_proj: GpuLinearWeight,
    pub enc_rope_cos: GpuF32Slice,
    pub enc_rope_sin: GpuF32Slice,
    pub enc_rope_max_pos: usize,

    pub dec_embed: GpuLinearWeight,
    pub dec_blocks: Vec<GpuDecBlock>,
    pub dec_final_norm: GpuF32Slice,
    pub dec_rope_cos: GpuF32Slice,
    pub dec_rope_sin: GpuF32Slice,
    pub dec_rope_max_pos: usize,
}

impl GpuCohereWeights {
    #[inline]
    pub fn f32_binding(&self, s: GpuF32Slice) -> (crate::vk::ffi::VkBuffer, u64) {
        (self.f32_slabs[s.slab].buffer, u64::from(s.off) * 4)
    }

    pub fn free(mut self, ctx: &VkContext) {
        for s in &mut self.qs_slabs {
            crate::vk::buffer::free_buffer(ctx, s);
        }
        for s in &mut self.sc_slabs {
            crate::vk::buffer::free_buffer(ctx, s);
        }
        for s in &mut self.f32_slabs {
            crate::vk::buffer::free_buffer(ctx, s);
        }
    }
}

fn should_skip_tensor(name: &str) -> bool {
    name.starts_with("ts.ctc.") || name.starts_with("ts.boundary.")
}

fn push_f32(ctx: &mut VkContext, b: &mut SlabWriter, data: &[f32]) -> RoarResult<GpuF32Slice> {
    let s: SlabSlice = b.push_f32(ctx, data)?;
    Ok(GpuF32Slice {
        slab: s.slab_idx,
        off: s.word_off,
        len: data.len(),
    })
}

fn load_f32_gpu(
    ctx: &mut VkContext,
    file: &GgufFile,
    f32_w: &mut SlabWriter,
    name: &str,
    expected_dims: &[u64],
) -> RoarResult<GpuF32Slice> {
    debug_assert!(!should_skip_tensor(name));
    let info = file
        .tensor_info(name)
        .ok_or_else(|| RoarError::bad_file(format!("cohere-vk: missing tensor '{name}'")))?;
    if info.dims != expected_dims {
        return Err(RoarError::bad_file(format!(
            "cohere-vk: tensor '{name}' shape mismatch: got {:?}, expected {:?}",
            info.dims, expected_dims
        )));
    }
    let raw = file.tensor_bytes(name)?;
    if info.dtype == GgmlType::F32 {
        let s = f32_w.push_bytes(ctx, raw)?;
        madvise_dontneed(raw);
        return Ok(GpuF32Slice {
            slab: s.slab_idx,
            off: s.word_off,
            len: info.n_elements(),
        });
    }
    let vals = file.tensor_f32(name)?;
    madvise_dontneed(raw);
    push_f32(ctx, f32_w, &vals)
}

fn load_linear_gpu(
    ctx: &mut VkContext,
    file: &GgufFile,
    qs_w: &mut SlabWriter,
    sc_w: &mut SlabWriter,
    f32_w: &mut SlabWriter,
    name: &str,
    k: usize,
    n: usize,
) -> RoarResult<GpuLinearWeight> {
    debug_assert!(!should_skip_tensor(name));
    let info = file
        .tensor_info(name)
        .ok_or_else(|| RoarError::bad_file(format!("cohere-vk: missing tensor '{name}'")))?;
    if info.dims != [k as u64, n as u64] {
        return Err(RoarError::bad_file(format!(
            "cohere-vk: tensor '{name}' shape mismatch: got {:?}, expected [{k}, {n}]",
            info.dims
        )));
    }
    let bytes = file.tensor_bytes(name)?;
    match info.dtype {
        GgmlType::Q8_0 => {
            if !k.is_multiple_of(32) {
                return Err(RoarError::bad_file(format!(
                    "cohere-vk: Q8_0 tensor '{name}' k={k} not multiple of 32"
                )));
            }
            let (qslice, sslice, row_qs_words, row_sc_words) =
                SlabWriter::stream_q8_0(ctx, qs_w, sc_w, bytes, n, k)?;
            madvise_dontneed(bytes);
            Ok(GpuLinearWeight::Q8SoA {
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
        GgmlType::F32 => {
            let sl = f32_w.push_bytes(ctx, bytes)?;
            madvise_dontneed(bytes);
            Ok(GpuLinearWeight::F32 {
                k,
                n,
                slab: sl.slab_idx,
                off: sl.word_off,
            })
        }
        GgmlType::F16 => {
            let count = n * k;
            let sl = f32_w.write_with(ctx, count * 4, |dst| {
                for i in 0..count {
                    let b = u16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]]);
                    let v = f16_to_f32(b).to_le_bytes();
                    dst[i * 4..i * 4 + 4].copy_from_slice(&v);
                }
            })?;
            madvise_dontneed(bytes);
            Ok(GpuLinearWeight::F32 {
                k,
                n,
                slab: sl.slab_idx,
                off: sl.word_off,
            })
        }
        GgmlType::BF16 => {
            let count = n * k;
            let sl = f32_w.write_with(ctx, count * 4, |dst| {
                for i in 0..count {
                    let b = u16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]]);
                    let v = bf16_to_f32(b).to_le_bytes();
                    dst[i * 4..i * 4 + 4].copy_from_slice(&v);
                }
            })?;
            madvise_dontneed(bytes);
            Ok(GpuLinearWeight::F32 {
                k,
                n,
                slab: sl.slab_idx,
                off: sl.word_off,
            })
        }
        other => Err(RoarError::bad_file(format!(
            "cohere-vk: unsupported dtype {other:?} for '{name}'"
        ))),
    }
}

fn build_rope_tables_f64(theta: f32, head_dim: usize, max_pos: usize) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let mut inv_freq = vec![0.0f32; half];
    for i in 0..half {
        let e = (2 * i) as f32 / (head_dim as f32);
        let p = f64::from(theta).powf(f64::from(e)) as f32;
        inv_freq[i] = 1.0 / p;
    }
    let mut cos_out = vec![0.0f32; max_pos * head_dim];
    let mut sin_out = vec![0.0f32; max_pos * head_dim];
    for t in 0..max_pos {
        let pos = t as f32;
        for i in 0..half {
            let ang = f64::from(pos * inv_freq[i]);
            let c = ang.cos() as f32;
            let s = ang.sin() as f32;
            cos_out[t * head_dim + i] = c;
            cos_out[t * head_dim + i + half] = c;
            sin_out[t * head_dim + i] = s;
            sin_out[t * head_dim + i + half] = s;
        }
    }
    (cos_out, sin_out)
}

fn plan_cohere_slabs(
    file: &GgufFile,
    hp: &HParams,
    load_decoder: bool,
    enc_rope_max_pos: usize,
    dec_rope_max_pos: usize,
    slab_cap: usize,
    align: usize,
) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
    let mut qs_sz = Vec::new();
    let mut sc_sz = Vec::new();
    let mut f32_sz = Vec::new();

    let d = hp.enc_d_model;
    let d_ff = hp.enc_d_ff;
    let hd = hp.enc_head_dim;
    let sc = hp.sub_channels;
    let f_out = subsample_length(hp.n_mels, hp);
    let n_dw = hp.sub_n_stages - 1;

    macro_rules! plan_f32 {
        ($name:expr) => {
            if let Some(info) = file.tensor_info($name) {
                f32_sz.push(info.n_elements() * 4);
            }
        };
    }
    macro_rules! plan_w {
        ($name:expr, $k:expr, $n:expr) => {
            if let Some(info) = file.tensor_info($name) {
                match info.dtype {
                    GgmlType::Q8_0 => {
                        let (rqs, rsc) = q8_0_soa_strides($k);
                        qs_sz.push($n * rqs * 4);
                        sc_sz.push($n * rsc * 4);
                    }
                    GgmlType::F32 | GgmlType::F16 | GgmlType::BF16 => f32_sz.push($n * $k * 4),
                    _ => {}
                }
            }
        };
    }

    plan_f32!("enc.pre_encode.conv.0.weight");
    plan_f32!("enc.pre_encode.conv.0.bias");
    for st in 0..n_dw {
        plan_f32!(&format!("enc.pre_encode.conv.{}.weight", 2 + 3 * st));
        plan_f32!(&format!("enc.pre_encode.conv.{}.bias", 2 + 3 * st));
        plan_f32!(&format!("enc.pre_encode.conv.{}.weight", 3 + 3 * st));
        plan_f32!(&format!("enc.pre_encode.conv.{}.bias", 3 + 3 * st));
    }
    plan_w!("enc.pre_encode.out.weight", f_out * sc, d);
    plan_f32!("enc.pre_encode.out.bias");

    for i in 0..hp.enc_n_layers {
        let p = format!("enc.blocks.{i}.");
        plan_f32!(&format!("{p}norm_ff1.weight"));
        plan_w!(&format!("{p}ff1.gate_proj.weight"), d, d_ff);
        plan_w!(&format!("{p}ff1.up_proj.weight"), d, d_ff);
        plan_w!(&format!("{p}ff1.down_proj.weight"), d_ff, d);
        if hp.enc_mlp_bias {
            plan_f32!(&format!("{p}ff1.gate_proj.bias"));
            plan_f32!(&format!("{p}ff1.up_proj.bias"));
            plan_f32!(&format!("{p}ff1.down_proj.bias"));
        }

        plan_f32!(&format!("{p}norm_attn.weight"));
        plan_w!(&format!("{p}attn.linear_q.weight"), d, d);
        plan_w!(&format!("{p}attn.linear_k.weight"), d, d);
        plan_w!(&format!("{p}attn.linear_v.weight"), d, d);
        plan_w!(&format!("{p}attn.linear_out.weight"), d, d);
        if hp.enc_attn_out_bias {
            plan_f32!(&format!("{p}attn.linear_out.bias"));
        }
        plan_f32!(&format!("{p}attn.q_norm.weight"));
        plan_f32!(&format!("{p}attn.k_norm.weight"));

        plan_f32!(&format!("{p}norm_conv.weight"));
        plan_w!(&format!("{p}conv.pointwise1.weight"), d, 2 * d);
        plan_f32!(&format!("{p}conv.depthwise.weight"));
        plan_w!(&format!("{p}conv.pointwise2.weight"), d, d);
        if hp.enc_conv_bias {
            plan_f32!(&format!("{p}conv.pointwise1.bias"));
            plan_f32!(&format!("{p}conv.depthwise.bias"));
            plan_f32!(&format!("{p}conv.pointwise2.bias"));
        } else {
            f32_sz.push(d * 4); // zero bias
        }
        f32_sz.push(d * 4); // bn alpha
        f32_sz.push(d * 4); // bn beta

        plan_f32!(&format!("{p}norm_ff2.weight"));
        plan_w!(&format!("{p}ff2.gate_proj.weight"), d, d_ff);
        plan_w!(&format!("{p}ff2.up_proj.weight"), d, d_ff);
        plan_w!(&format!("{p}ff2.down_proj.weight"), d_ff, d);
        if hp.enc_mlp_bias {
            plan_f32!(&format!("{p}ff2.gate_proj.bias"));
            plan_f32!(&format!("{p}ff2.up_proj.bias"));
            plan_f32!(&format!("{p}ff2.down_proj.bias"));
        }
    }

    plan_f32!("enc.final_norm.weight");
    plan_w!("enc_dec_proj.weight", d, hp.dec_d_model);
    f32_sz.push(enc_rope_max_pos * hd * 4); // cos
    f32_sz.push(enc_rope_max_pos * hd * 4); // sin

    if load_decoder {
        let dm = hp.dec_d_model;
        let dec_dff = hp.dec_d_ff;
        let dec_hd = hp.dec_head_dim;
        let kv_dim = hp.dec_n_kv_heads * dec_hd;

        plan_w!("dec.embed.token.weight", dm, hp.vocab_size);
        for l in 0..hp.dec_n_layers {
            let p = format!("dec.blocks.{l}.");
            plan_f32!(&format!("{p}norm_self.weight"));
            plan_w!(&format!("{p}self_attn.q.weight"), dm, dm);
            plan_w!(&format!("{p}self_attn.k.weight"), dm, kv_dim);
            plan_w!(&format!("{p}self_attn.v.weight"), dm, kv_dim);
            plan_w!(&format!("{p}self_attn.out.weight"), dm, dm);
            plan_f32!(&format!("{p}self_attn.q_norm.weight"));
            plan_f32!(&format!("{p}self_attn.k_norm.weight"));
            plan_f32!(&format!("{p}norm_cross.weight"));
            plan_w!(&format!("{p}cross_attn.q.weight"), dm, dm);
            plan_w!(&format!("{p}cross_attn.k.weight"), dm, dm);
            plan_w!(&format!("{p}cross_attn.v.weight"), dm, dm);
            plan_w!(&format!("{p}cross_attn.out.weight"), dm, dm);
            plan_f32!(&format!("{p}cross_attn.q_norm.weight"));
            plan_f32!(&format!("{p}cross_attn.k_norm.weight"));
            plan_f32!(&format!("{p}norm_ff.weight"));
            plan_w!(&format!("{p}ffn.gate_proj.weight"), dm, dec_dff);
            plan_w!(&format!("{p}ffn.up_proj.weight"), dm, dec_dff);
            plan_w!(&format!("{p}ffn.down_proj.weight"), dec_dff, dm);
        }
        plan_f32!("dec.final_norm.weight");
        f32_sz.push(dec_rope_max_pos * dec_hd * 4); // cos
        f32_sz.push(dec_rope_max_pos * dec_hd * 4); // sin
    }

    (
        SlabWriter::plan_slab_caps(&qs_sz, slab_cap, align),
        SlabWriter::plan_slab_caps(&sc_sz, slab_cap, align),
        SlabWriter::plan_slab_caps(&f32_sz, slab_cap, align),
    )
}

pub fn load_cohere_weights_gpu(
    ctx: &mut VkContext,
    file: &GgufFile,
    hp: &HParams,
    load_decoder: bool,
) -> RoarResult<GpuCohereWeights> {
    // Explicitly skip ts.ctc.* and ts.boundary.* (saves 54–85 MB VRAM!).
    let _skipped_count = file
        .tensors()
        .iter()
        .filter(|t| should_skip_tensor(&t.name))
        .count();

    let d = hp.enc_d_model;
    let d_ff = hp.enc_d_ff;
    let hd = hp.enc_head_dim;
    let sc = hp.sub_channels;
    let sk = hp.sub_kernel;
    let f_out = subsample_length(hp.n_mels, hp);
    let n_dw = hp.sub_n_stages - 1;
    let enc_rope_max_pos = 1024usize;
    let dec_rope_max_pos = hp.gen_max_length.max(512);

    let slab_cap = ctx.max_storage_buffer_range.min(112 * 1024 * 1024);
    let align = ctx.min_ssbo_offset_align;
    let (qs_caps, sc_caps, f32_caps) = plan_cohere_slabs(
        file,
        hp,
        load_decoder,
        enc_rope_max_pos,
        dec_rope_max_pos,
        slab_cap,
        align,
    );

    let mut qs_w = SlabWriter::new(ctx, qs_caps, align);
    let mut sc_w = SlabWriter::new(ctx, sc_caps, align);
    let mut f32_w = SlabWriter::new(ctx, f32_caps, align);

    let res = (|| -> RoarResult<_> {
        let conv0_w = load_f32_gpu(ctx, file, &mut f32_w, "enc.pre_encode.conv.0.weight", &[sk as u64, sk as u64, 1, sc as u64])?;
        let conv0_b = load_f32_gpu(ctx, file, &mut f32_w, "enc.pre_encode.conv.0.bias", &[sc as u64])?;
        let mut dw_w = Vec::with_capacity(n_dw);
        let mut dw_b = Vec::with_capacity(n_dw);
        let mut pw_w = Vec::with_capacity(n_dw);
        let mut pw_b = Vec::with_capacity(n_dw);
        for st in 0..n_dw {
            let dw_pfx = format!("enc.pre_encode.conv.{}", 2 + 3 * st);
            let pw_pfx = format!("enc.pre_encode.conv.{}", 3 + 3 * st);
            dw_w.push(load_f32_gpu(ctx, file, &mut f32_w, &format!("{dw_pfx}.weight"), &[sk as u64, sk as u64, 1, sc as u64])?);
            dw_b.push(load_f32_gpu(ctx, file, &mut f32_w, &format!("{dw_pfx}.bias"), &[sc as u64])?);
            pw_w.push(load_f32_gpu(ctx, file, &mut f32_w, &format!("{pw_pfx}.weight"), &[1, 1, sc as u64, sc as u64])?);
            pw_b.push(load_f32_gpu(ctx, file, &mut f32_w, &format!("{pw_pfx}.bias"), &[sc as u64])?);
        }
        let out_w = load_linear_gpu(ctx, file, &mut qs_w, &mut sc_w, &mut f32_w, "enc.pre_encode.out.weight", f_out * sc, d)?;
        let out_b = load_f32_gpu(ctx, file, &mut f32_w, "enc.pre_encode.out.bias", &[d as u64])?;

        let mut enc_blocks = Vec::with_capacity(hp.enc_n_layers);
        for i in 0..hp.enc_n_layers {
            let p = format!("enc.blocks.{i}.");
            let norm_ff1_w = load_f32_gpu(ctx, file, &mut f32_w, &format!("{p}norm_ff1.weight"), &[d as u64])?;
            let ff1_gate_w = load_linear_gpu(ctx, file, &mut qs_w, &mut sc_w, &mut f32_w, &format!("{p}ff1.gate_proj.weight"), d, d_ff)?;
            let ff1_up_w = load_linear_gpu(ctx, file, &mut qs_w, &mut sc_w, &mut f32_w, &format!("{p}ff1.up_proj.weight"), d, d_ff)?;
            let ff1_down_w = load_linear_gpu(ctx, file, &mut qs_w, &mut sc_w, &mut f32_w, &format!("{p}ff1.down_proj.weight"), d_ff, d)?;
            let (ff1_gate_b, ff1_up_b, ff1_down_b) = if hp.enc_mlp_bias {
                (
                    Some(load_f32_gpu(ctx, file, &mut f32_w, &format!("{p}ff1.gate_proj.bias"), &[d_ff as u64])?),
                    Some(load_f32_gpu(ctx, file, &mut f32_w, &format!("{p}ff1.up_proj.bias"), &[d_ff as u64])?),
                    Some(load_f32_gpu(ctx, file, &mut f32_w, &format!("{p}ff1.down_proj.bias"), &[d as u64])?),
                )
            } else {
                (None, None, None)
            };

            let norm_attn_w = load_f32_gpu(ctx, file, &mut f32_w, &format!("{p}norm_attn.weight"), &[d as u64])?;
            let attn_q_w = load_linear_gpu(ctx, file, &mut qs_w, &mut sc_w, &mut f32_w, &format!("{p}attn.linear_q.weight"), d, d)?;
            let attn_k_w = load_linear_gpu(ctx, file, &mut qs_w, &mut sc_w, &mut f32_w, &format!("{p}attn.linear_k.weight"), d, d)?;
            let attn_v_w = load_linear_gpu(ctx, file, &mut qs_w, &mut sc_w, &mut f32_w, &format!("{p}attn.linear_v.weight"), d, d)?;
            let attn_out_w = load_linear_gpu(ctx, file, &mut qs_w, &mut sc_w, &mut f32_w, &format!("{p}attn.linear_out.weight"), d, d)?;
            let attn_out_b = if hp.enc_attn_out_bias {
                Some(load_f32_gpu(ctx, file, &mut f32_w, &format!("{p}attn.linear_out.bias"), &[d as u64])?)
            } else {
                None
            };
            let attn_q_norm = load_f32_gpu(ctx, file, &mut f32_w, &format!("{p}attn.q_norm.weight"), &[hd as u64])?;
            let attn_k_norm = load_f32_gpu(ctx, file, &mut f32_w, &format!("{p}attn.k_norm.weight"), &[hd as u64])?;

            let norm_conv_w = load_f32_gpu(ctx, file, &mut f32_w, &format!("{p}norm_conv.weight"), &[d as u64])?;
            let conv_pw1_w = load_linear_gpu(ctx, file, &mut qs_w, &mut sc_w, &mut f32_w, &format!("{p}conv.pointwise1.weight"), d, 2 * d)?;
            let conv_dw_w = load_f32_gpu(ctx, file, &mut f32_w, &format!("{p}conv.depthwise.weight"), &[hp.enc_conv_kernel as u64, 1, d as u64])?;
            let conv_pw2_w = load_linear_gpu(ctx, file, &mut qs_w, &mut sc_w, &mut f32_w, &format!("{p}conv.pointwise2.weight"), d, d)?;
            let (conv_pw1_b, conv_dw_b, conv_pw2_b) = if hp.enc_conv_bias {
                (
                    Some(load_f32_gpu(ctx, file, &mut f32_w, &format!("{p}conv.pointwise1.bias"), &[(2 * d) as u64])?),
                    load_f32_gpu(ctx, file, &mut f32_w, &format!("{p}conv.depthwise.bias"), &[d as u64])?,
                    Some(load_f32_gpu(ctx, file, &mut f32_w, &format!("{p}conv.pointwise2.bias"), &[d as u64])?),
                )
            } else {
                (None, push_f32(ctx, &mut f32_w, &vec![0.0f32; d])?, None)
            };

            // Fold Conv1d BatchNorm into (alpha, beta) at load time.
            let bn_w = file.tensor_f32(&format!("{p}conv.bn.weight"))?;
            let bn_b = file.tensor_f32(&format!("{p}conv.bn.bias"))?;
            let bn_rm = file.tensor_f32(&format!("{p}conv.bn.running_mean"))?;
            let bn_rv = file.tensor_f32(&format!("{p}conv.bn.running_var"))?;
            for nm in ["weight", "bias", "running_mean", "running_var"] {
                if let Ok(raw) = file.tensor_bytes(&format!("{p}conv.bn.{nm}")) {
                    madvise_dontneed(raw);
                }
            }
            let mut alpha = vec![0.0f32; d];
            let mut beta = vec![0.0f32; d];
            let eps = hp.enc_bn_eps;
            for c in 0..d {
                let invstd = 1.0f32 / (bn_rv[c] + eps).sqrt();
                let a = invstd * bn_w[c];
                alpha[c] = a;
                beta[c] = bn_b[c] - bn_rm[c] * a;
            }
            let conv_bn_alpha = push_f32(ctx, &mut f32_w, &alpha)?;
            let conv_bn_beta = push_f32(ctx, &mut f32_w, &beta)?;

            let norm_ff2_w = load_f32_gpu(ctx, file, &mut f32_w, &format!("{p}norm_ff2.weight"), &[d as u64])?;
            let ff2_gate_w = load_linear_gpu(ctx, file, &mut qs_w, &mut sc_w, &mut f32_w, &format!("{p}ff2.gate_proj.weight"), d, d_ff)?;
            let ff2_up_w = load_linear_gpu(ctx, file, &mut qs_w, &mut sc_w, &mut f32_w, &format!("{p}ff2.up_proj.weight"), d, d_ff)?;
            let ff2_down_w = load_linear_gpu(ctx, file, &mut qs_w, &mut sc_w, &mut f32_w, &format!("{p}ff2.down_proj.weight"), d_ff, d)?;
            let (ff2_gate_b, ff2_up_b, ff2_down_b) = if hp.enc_mlp_bias {
                (
                    Some(load_f32_gpu(ctx, file, &mut f32_w, &format!("{p}ff2.gate_proj.bias"), &[d_ff as u64])?),
                    Some(load_f32_gpu(ctx, file, &mut f32_w, &format!("{p}ff2.up_proj.bias"), &[d_ff as u64])?),
                    Some(load_f32_gpu(ctx, file, &mut f32_w, &format!("{p}ff2.down_proj.bias"), &[d as u64])?),
                )
            } else {
                (None, None, None)
            };

            enc_blocks.push(GpuEncBlock {
                norm_ff1_w, ff1_gate_w, ff1_up_w, ff1_gate_b, ff1_up_b, ff1_down_w, ff1_down_b,
                norm_attn_w, attn_q_w, attn_k_w, attn_v_w, attn_out_w, attn_out_b, attn_q_norm, attn_k_norm,
                norm_conv_w, conv_pw1_w, conv_pw1_b, conv_dw_w, conv_dw_b, conv_bn_alpha, conv_bn_beta, conv_pw2_w, conv_pw2_b,
                norm_ff2_w, ff2_gate_w, ff2_up_w, ff2_gate_b, ff2_up_b, ff2_down_w, ff2_down_b,
            });
        }

        let enc_final_norm = load_f32_gpu(ctx, file, &mut f32_w, "enc.final_norm.weight", &[d as u64])?;
        let enc_dec_proj = load_linear_gpu(ctx, file, &mut qs_w, &mut sc_w, &mut f32_w, "enc_dec_proj.weight", d, hp.dec_d_model)?;

        let (ecos, esin) = build_rope_tables_f64(hp.enc_rope_theta, hd, enc_rope_max_pos);
        let enc_rope_cos = push_f32(ctx, &mut f32_w, &ecos)?;
        let enc_rope_sin = push_f32(ctx, &mut f32_w, &esin)?;

        let dm = hp.dec_d_model;
        let dec_dff = hp.dec_d_ff;
        let dec_hd = hp.dec_head_dim;
        let kv_dim = hp.dec_n_kv_heads * dec_hd;

        let (dec_embed, dec_blocks, dec_final_norm, dec_rope_cos, dec_rope_sin, dec_max_out) =
            if load_decoder {
                let emb = load_linear_gpu(ctx, file, &mut qs_w, &mut sc_w, &mut f32_w, "dec.embed.token.weight", dm, hp.vocab_size)?;
                let mut blocks = Vec::with_capacity(hp.dec_n_layers);
                for l in 0..hp.dec_n_layers {
                    let p = format!("dec.blocks.{l}.");
                    blocks.push(GpuDecBlock {
                        norm_self_w: load_f32_gpu(ctx, file, &mut f32_w, &format!("{p}norm_self.weight"), &[dm as u64])?,
                        self_q_w: load_linear_gpu(ctx, file, &mut qs_w, &mut sc_w, &mut f32_w, &format!("{p}self_attn.q.weight"), dm, dm)?,
                        self_k_w: load_linear_gpu(ctx, file, &mut qs_w, &mut sc_w, &mut f32_w, &format!("{p}self_attn.k.weight"), dm, kv_dim)?,
                        self_v_w: load_linear_gpu(ctx, file, &mut qs_w, &mut sc_w, &mut f32_w, &format!("{p}self_attn.v.weight"), dm, kv_dim)?,
                        self_out_w: load_linear_gpu(ctx, file, &mut qs_w, &mut sc_w, &mut f32_w, &format!("{p}self_attn.out.weight"), dm, dm)?,
                        self_q_norm: load_f32_gpu(ctx, file, &mut f32_w, &format!("{p}self_attn.q_norm.weight"), &[dec_hd as u64])?,
                        self_k_norm: load_f32_gpu(ctx, file, &mut f32_w, &format!("{p}self_attn.k_norm.weight"), &[dec_hd as u64])?,
                        norm_cross_w: load_f32_gpu(ctx, file, &mut f32_w, &format!("{p}norm_cross.weight"), &[dm as u64])?,
                        cross_q_w: load_linear_gpu(ctx, file, &mut qs_w, &mut sc_w, &mut f32_w, &format!("{p}cross_attn.q.weight"), dm, dm)?,
                        cross_k_w: load_linear_gpu(ctx, file, &mut qs_w, &mut sc_w, &mut f32_w, &format!("{p}cross_attn.k.weight"), dm, dm)?,
                        cross_v_w: load_linear_gpu(ctx, file, &mut qs_w, &mut sc_w, &mut f32_w, &format!("{p}cross_attn.v.weight"), dm, dm)?,
                        cross_out_w: load_linear_gpu(ctx, file, &mut qs_w, &mut sc_w, &mut f32_w, &format!("{p}cross_attn.out.weight"), dm, dm)?,
                        cross_q_norm: load_f32_gpu(ctx, file, &mut f32_w, &format!("{p}cross_attn.q_norm.weight"), &[dec_hd as u64])?,
                        cross_k_norm: load_f32_gpu(ctx, file, &mut f32_w, &format!("{p}cross_attn.k_norm.weight"), &[dec_hd as u64])?,
                        norm_ff_w: load_f32_gpu(ctx, file, &mut f32_w, &format!("{p}norm_ff.weight"), &[dm as u64])?,
                        ff_gate_w: load_linear_gpu(ctx, file, &mut qs_w, &mut sc_w, &mut f32_w, &format!("{p}ffn.gate_proj.weight"), dm, dec_dff)?,
                        ff_up_w: load_linear_gpu(ctx, file, &mut qs_w, &mut sc_w, &mut f32_w, &format!("{p}ffn.up_proj.weight"), dm, dec_dff)?,
                        ff_down_w: load_linear_gpu(ctx, file, &mut qs_w, &mut sc_w, &mut f32_w, &format!("{p}ffn.down_proj.weight"), dec_dff, dm)?,
                    });
                }
                let fn_w = load_f32_gpu(ctx, file, &mut f32_w, "dec.final_norm.weight", &[dm as u64])?;
                let (dcos, dsin) = build_rope_tables_f64(hp.dec_rope_theta, dec_hd, dec_rope_max_pos);
                let dc = push_f32(ctx, &mut f32_w, &dcos)?;
                let ds = push_f32(ctx, &mut f32_w, &dsin)?;
                (emb, blocks, fn_w, dc, ds, dec_rope_max_pos)
            } else {
                let z = GpuF32Slice { slab: 0, off: 0, len: 0 };
                let dummy_lin = GpuLinearWeight::F32 { k: 0, n: 0, slab: 0, off: 0 };
                (dummy_lin, Vec::new(), z, z, z, 0)
            };

        Ok((
            GpuPreEncode { conv0_w, conv0_b, dw_w, dw_b, pw_w, pw_b, out_w, out_b },
            enc_blocks, enc_final_norm, enc_dec_proj, enc_rope_cos, enc_rope_sin,
            dec_embed, dec_blocks, dec_final_norm, dec_rope_cos, dec_rope_sin, dec_max_out,
        ))
    })();

    let (
        pre_encode, enc_blocks, enc_final_norm, enc_dec_proj, enc_rope_cos, enc_rope_sin,
        dec_embed, dec_blocks, dec_final_norm, dec_rope_cos, dec_rope_sin, dec_max_out,
    ) = match res {
        Ok(v) => v,
        Err(e) => {
            qs_w.abort(ctx);
            sc_w.abort(ctx);
            f32_w.abort(ctx);
            return Err(e);
        }
    };

    let qs_slabs = qs_w.finish(ctx)?;
    let sc_slabs = sc_w.finish(ctx)?;
    let f32_slabs = f32_w.finish(ctx)?;

    let _ = file.kv_str("general.architecture");

    Ok(GpuCohereWeights {
        qs_slabs,
        sc_slabs,
        f32_slabs,
        pre_encode,
        enc_blocks,
        enc_final_norm,
        enc_dec_proj,
        enc_rope_cos,
        enc_rope_sin,
        enc_rope_max_pos,
        dec_embed,
        dec_blocks,
        dec_final_norm,
        dec_rope_cos,
        dec_rope_sin,
        dec_rope_max_pos: dec_max_out,
    })
}
