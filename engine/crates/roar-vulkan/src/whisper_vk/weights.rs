use roar_core::gguf::quant::{bf16_to_f32, f16_to_f32};
use roar_core::gguf::{GgmlType, GgufFile};
use roar_core::{RoarError, RoarResult};
use roar_cpu::whisper::weights::WhisperHParams;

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

pub struct GpuWhisperEncBlock {
    pub norm_attn_w: GpuF32Slice,
    pub norm_attn_b: GpuF32Slice,
    pub attn_q_w: GpuWeight,
    pub attn_q_b: GpuF32Slice,
    pub attn_k_w: GpuWeight,
    pub attn_v_w: GpuWeight,
    pub attn_v_b: GpuF32Slice,
    pub attn_out_w: GpuWeight,
    pub attn_out_b: GpuF32Slice,

    pub norm_ffn_w: GpuF32Slice,
    pub norm_ffn_b: GpuF32Slice,
    pub ffn_fc1_w: GpuWeight,
    pub ffn_fc1_b: GpuF32Slice,
    pub ffn_fc2_w: GpuWeight,
    pub ffn_fc2_b: GpuF32Slice,
}

pub struct GpuWhisperDecBlock {
    pub norm_self_w: GpuF32Slice,
    pub norm_self_b: GpuF32Slice,
    pub self_q_w: GpuWeight,
    pub self_q_b: GpuF32Slice,
    pub self_k_w: GpuWeight,
    pub self_v_w: GpuWeight,
    pub self_v_b: GpuF32Slice,
    pub self_out_w: GpuWeight,
    pub self_out_b: GpuF32Slice,

    pub norm_cross_w: GpuF32Slice,
    pub norm_cross_b: GpuF32Slice,
    pub cross_q_w: GpuWeight,
    pub cross_q_b: GpuF32Slice,
    pub cross_k_w: GpuWeight,
    pub cross_v_w: GpuWeight,
    pub cross_v_b: GpuF32Slice,
    pub cross_out_w: GpuWeight,
    pub cross_out_b: GpuF32Slice,

    pub norm_ffn_w: GpuF32Slice,
    pub norm_ffn_b: GpuF32Slice,
    pub ffn_fc1_w: GpuWeight,
    pub ffn_fc1_b: GpuF32Slice,
    pub ffn_fc2_w: GpuWeight,
    pub ffn_fc2_b: GpuF32Slice,
}

pub struct GpuWhisperWeights {
    pub qs_slabs: Vec<VkBuf>,
    pub sc_slabs: Vec<VkBuf>,
    pub f16_slabs: Vec<VkBuf>,
    pub f32_slabs: Vec<VkBuf>,

    pub conv0_w: GpuWeight,
    pub conv0_b: GpuF32Slice,
    pub conv1_w: GpuWeight,
    pub conv1_b: GpuF32Slice,

    pub enc_pos_emb: GpuF32Slice,
    pub enc_final_norm_w: GpuF32Slice,
    pub enc_final_norm_b: GpuF32Slice,
    pub enc_blocks: Vec<GpuWhisperEncBlock>,

    pub dec_token_embd: Option<GpuWeight>,
    pub dec_pos_emb: Option<GpuF32Slice>,
    pub dec_final_norm_w: Option<GpuF32Slice>,
    pub dec_final_norm_b: Option<GpuF32Slice>,
    pub dec_blocks: Vec<GpuWhisperDecBlock>,
}

impl GpuWhisperWeights {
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

fn load_f32_checked(
    ctx: &mut VkContext,
    file: &GgufFile,
    f32_w: &mut SlabWriter,
    name: &str,
    expected_dims: &[u64],
) -> RoarResult<GpuF32Slice> {
    let info = file
        .tensor_info(name)
        .ok_or_else(|| RoarError::bad_file(format!("whisper-vk: missing tensor '{name}'")))?;
    if info.dtype != GgmlType::F32 {
        return Err(RoarError::bad_file(format!(
            "whisper-vk: expected F32 for '{name}', got {:?}",
            info.dtype
        )));
    }
    if info.dims != expected_dims {
        return Err(RoarError::bad_file(format!(
            "whisper-vk: tensor '{name}' shape mismatch: got {:?}, expected {:?}",
            info.dims, expected_dims
        )));
    }
    let raw = file.tensor_bytes(name)?;
    let s: SlabSlice = f32_w.push_bytes(ctx, raw)?;
    madvise_dontneed(raw);
    Ok(GpuF32Slice {
        slab: s.slab_idx,
        off: s.word_off,
        len: info.n_elements(),
    })
}

fn load_conv_w_f32(
    ctx: &mut VkContext,
    file: &GgufFile,
    f32_w: &mut SlabWriter,
    name: &str,
    expected_dims: &[u64],
    k_in: usize,
    c_out: usize,
) -> RoarResult<GpuWeight> {
    let s = load_f32_checked(ctx, file, f32_w, name, expected_dims)?;
    Ok(GpuWeight::F32 {
        k: k_in,
        n: c_out,
        slab: s.slab,
        off: s.off,
    })
}

fn load_weight_gpu(
    ctx: &mut VkContext,
    file: &GgufFile,
    qs_w: &mut SlabWriter,
    sc_w: &mut SlabWriter,
    f16_w: &mut SlabWriter,
    f32_w: &mut SlabWriter,
    name: &str,
    k: usize,
    n: usize,
) -> RoarResult<GpuWeight> {
    let info = file
        .tensor_info(name)
        .ok_or_else(|| RoarError::bad_file(format!("whisper-vk: missing tensor '{name}'")))?;
    let expected = [k as u64, n as u64];
    if info.dims != expected {
        return Err(RoarError::bad_file(format!(
            "whisper-vk: tensor '{name}' shape mismatch: got {:?}, expected {:?}",
            info.dims, expected
        )));
    }
    let bytes = file.tensor_bytes(name)?;
    match info.dtype {
        GgmlType::Q8_0 => {
            if !k.is_multiple_of(32) {
                return Err(RoarError::bad_file(format!(
                    "whisper-vk: Q8_0 tensor '{name}' k={k} not multiple of 32"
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
            let count = n * k;
            let sl = f32_w.write_with(ctx, count * 4, |dst| {
                for i in 0..count {
                    let b = u16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]]);
                    let v = bf16_to_f32(b).to_le_bytes();
                    dst[i * 4..i * 4 + 4].copy_from_slice(&v);
                }
            })?;
            madvise_dontneed(bytes);
            Ok(GpuWeight::F32 {
                k,
                n,
                slab: sl.slab_idx,
                off: sl.word_off,
            })
        }
        other => Err(RoarError::bad_file(format!(
            "whisper-vk: unsupported dtype {other:?} for '{name}'"
        ))),
    }
}

#[allow(dead_code)]
fn _keep_f16_import(_: u16) -> f32 {
    f16_to_f32(0)
}

fn plan_whisper_slabs(
    file: &GgufFile,
    hp: &WhisperHParams,
    load_decoder: bool,
    slab_cap: usize,
    align: usize,
) -> (Vec<usize>, Vec<usize>, Vec<usize>, Vec<usize>) {
    let mut qs_sz = Vec::new();
    let mut sc_sz = Vec::new();
    let mut f16_sz = Vec::new();
    let mut f32_sz = Vec::new();

    let d = hp.enc_d_model;
    let enc_ff = hp.enc_ffn_dim;
    let dec_ff = hp.dec_ffn_dim;
    let vocab = hp.dec_vocab_size;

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
                    GgmlType::F16 => f16_sz.push(($n * $k).div_ceil(2) * 4),
                    GgmlType::F32 | GgmlType::BF16 => f32_sz.push($n * $k * 4),
                    _ => {}
                }
            }
        };
    }

    plan_f32!("enc.conv.0.weight");
    plan_f32!("enc.conv.0.bias");
    plan_f32!("enc.conv.1.weight");
    plan_f32!("enc.conv.1.bias");
    plan_f32!("enc.pos_emb.weight");
    plan_f32!("enc.final_norm.weight");
    plan_f32!("enc.final_norm.bias");

    for i in 0..hp.enc_n_layers {
        let p = format!("enc.blocks.{i}");
        plan_f32!(&format!("{p}.norm_attn.weight"));
        plan_f32!(&format!("{p}.norm_attn.bias"));
        plan_w!(&format!("{p}.attn.q.weight"), d, d);
        plan_f32!(&format!("{p}.attn.q.bias"));
        plan_w!(&format!("{p}.attn.k.weight"), d, d);
        plan_w!(&format!("{p}.attn.v.weight"), d, d);
        plan_f32!(&format!("{p}.attn.v.bias"));
        plan_w!(&format!("{p}.attn.out.weight"), d, d);
        plan_f32!(&format!("{p}.attn.out.bias"));
        plan_f32!(&format!("{p}.norm_ffn.weight"));
        plan_f32!(&format!("{p}.norm_ffn.bias"));
        plan_w!(&format!("{p}.ffn.fc1.weight"), d, enc_ff);
        plan_f32!(&format!("{p}.ffn.fc1.bias"));
        plan_w!(&format!("{p}.ffn.fc2.weight"), enc_ff, d);
        plan_f32!(&format!("{p}.ffn.fc2.bias"));
    }

    if load_decoder {
        plan_w!("dec.token_embd.weight", d, vocab);
        plan_f32!("dec.pos_emb.weight");
        plan_f32!("dec.final_norm.weight");
        plan_f32!("dec.final_norm.bias");
        for i in 0..hp.dec_n_layers {
            let p = format!("dec.blocks.{i}");
            plan_f32!(&format!("{p}.norm_self.weight"));
            plan_f32!(&format!("{p}.norm_self.bias"));
            plan_w!(&format!("{p}.self_attn.q.weight"), d, d);
            plan_f32!(&format!("{p}.self_attn.q.bias"));
            plan_w!(&format!("{p}.self_attn.k.weight"), d, d);
            plan_w!(&format!("{p}.self_attn.v.weight"), d, d);
            plan_f32!(&format!("{p}.self_attn.v.bias"));
            plan_w!(&format!("{p}.self_attn.out.weight"), d, d);
            plan_f32!(&format!("{p}.self_attn.out.bias"));
            plan_f32!(&format!("{p}.norm_cross.weight"));
            plan_f32!(&format!("{p}.norm_cross.bias"));
            plan_w!(&format!("{p}.cross_attn.q.weight"), d, d);
            plan_f32!(&format!("{p}.cross_attn.q.bias"));
            plan_w!(&format!("{p}.cross_attn.k.weight"), d, d);
            plan_w!(&format!("{p}.cross_attn.v.weight"), d, d);
            plan_f32!(&format!("{p}.cross_attn.v.bias"));
            plan_w!(&format!("{p}.cross_attn.out.weight"), d, d);
            plan_f32!(&format!("{p}.cross_attn.out.bias"));
            plan_f32!(&format!("{p}.norm_ffn.weight"));
            plan_f32!(&format!("{p}.norm_ffn.bias"));
            plan_w!(&format!("{p}.ffn.fc1.weight"), d, dec_ff);
            plan_f32!(&format!("{p}.ffn.fc1.bias"));
            plan_w!(&format!("{p}.ffn.fc2.weight"), dec_ff, d);
            plan_f32!(&format!("{p}.ffn.fc2.bias"));
        }
    }

    (
        SlabWriter::plan_slab_caps(&qs_sz, slab_cap, align),
        SlabWriter::plan_slab_caps(&sc_sz, slab_cap, align),
        SlabWriter::plan_slab_caps(&f16_sz, slab_cap, align),
        SlabWriter::plan_slab_caps(&f32_sz, slab_cap, align),
    )
}

pub fn load_whisper_weights_gpu(
    ctx: &mut VkContext,
    file: &GgufFile,
    hp: &WhisperHParams,
    load_decoder: bool,
) -> RoarResult<GpuWhisperWeights> {
    if hp.enc_head_dim > 256 || hp.dec_head_dim > 256 {
        return Err(RoarError::unsupported_model(
            "whisper-vk: head_dim exceeds 256",
        ));
    }

    let d = hp.enc_d_model;
    let d_u = d as u64;
    let mel_u = hp.enc_num_mel_bins as u64;
    let enc_ff = hp.enc_ffn_dim;
    let enc_ff_u = enc_ff as u64;
    let src_pos_u = hp.enc_max_source_positions as u64;
    let dec_ff = hp.dec_ffn_dim;
    let dec_ff_u = dec_ff as u64;
    let tgt_pos_u = hp.dec_max_target_positions as u64;
    let vocab = hp.dec_vocab_size;

    let slab_cap = ctx.max_storage_buffer_range.min(112 * 1024 * 1024);
    let align = ctx.min_ssbo_offset_align;
    let (qs_caps, sc_caps, f16_caps, f32_caps) =
        plan_whisper_slabs(file, hp, load_decoder, slab_cap, align);

    let mut qs_w = SlabWriter::new(ctx, qs_caps, align);
    let mut sc_w = SlabWriter::new(ctx, sc_caps, align);
    let mut f16_w = SlabWriter::new(ctx, f16_caps, align);
    let mut f32_w = SlabWriter::new(ctx, f32_caps, align);

    let res = (|| -> RoarResult<_> {
        let conv0_w = load_conv_w_f32(ctx, file, &mut f32_w, "enc.conv.0.weight", &[3, mel_u, d_u], hp.enc_num_mel_bins * 3, d)?;
        let conv0_b = load_f32_checked(ctx, file, &mut f32_w, "enc.conv.0.bias", &[d_u])?;
        let conv1_w = load_conv_w_f32(ctx, file, &mut f32_w, "enc.conv.1.weight", &[3, d_u, d_u], d * 3, d)?;
        let conv1_b = load_f32_checked(ctx, file, &mut f32_w, "enc.conv.1.bias", &[d_u])?;

        let enc_pos_emb = load_f32_checked(ctx, file, &mut f32_w, "enc.pos_emb.weight", &[d_u, src_pos_u])?;
        let enc_final_norm_w = load_f32_checked(ctx, file, &mut f32_w, "enc.final_norm.weight", &[d_u])?;
        let enc_final_norm_b = load_f32_checked(ctx, file, &mut f32_w, "enc.final_norm.bias", &[d_u])?;

        let mut enc_blocks = Vec::with_capacity(hp.enc_n_layers);
        for i in 0..hp.enc_n_layers {
            let p = format!("enc.blocks.{i}");
            enc_blocks.push(GpuWhisperEncBlock {
                norm_attn_w: load_f32_checked(ctx, file, &mut f32_w, &format!("{p}.norm_attn.weight"), &[d_u])?,
                norm_attn_b: load_f32_checked(ctx, file, &mut f32_w, &format!("{p}.norm_attn.bias"), &[d_u])?,
                attn_q_w: load_weight_gpu(ctx, file, &mut qs_w, &mut sc_w, &mut f16_w, &mut f32_w, &format!("{p}.attn.q.weight"), d, d)?,
                attn_q_b: load_f32_checked(ctx, file, &mut f32_w, &format!("{p}.attn.q.bias"), &[d_u])?,
                attn_k_w: load_weight_gpu(ctx, file, &mut qs_w, &mut sc_w, &mut f16_w, &mut f32_w, &format!("{p}.attn.k.weight"), d, d)?,
                attn_v_w: load_weight_gpu(ctx, file, &mut qs_w, &mut sc_w, &mut f16_w, &mut f32_w, &format!("{p}.attn.v.weight"), d, d)?,
                attn_v_b: load_f32_checked(ctx, file, &mut f32_w, &format!("{p}.attn.v.bias"), &[d_u])?,
                attn_out_w: load_weight_gpu(ctx, file, &mut qs_w, &mut sc_w, &mut f16_w, &mut f32_w, &format!("{p}.attn.out.weight"), d, d)?,
                attn_out_b: load_f32_checked(ctx, file, &mut f32_w, &format!("{p}.attn.out.bias"), &[d_u])?,

                norm_ffn_w: load_f32_checked(ctx, file, &mut f32_w, &format!("{p}.norm_ffn.weight"), &[d_u])?,
                norm_ffn_b: load_f32_checked(ctx, file, &mut f32_w, &format!("{p}.norm_ffn.bias"), &[d_u])?,
                ffn_fc1_w: load_weight_gpu(ctx, file, &mut qs_w, &mut sc_w, &mut f16_w, &mut f32_w, &format!("{p}.ffn.fc1.weight"), d, enc_ff)?,
                ffn_fc1_b: load_f32_checked(ctx, file, &mut f32_w, &format!("{p}.ffn.fc1.bias"), &[enc_ff_u])?,
                ffn_fc2_w: load_weight_gpu(ctx, file, &mut qs_w, &mut sc_w, &mut f16_w, &mut f32_w, &format!("{p}.ffn.fc2.weight"), enc_ff, d)?,
                ffn_fc2_b: load_f32_checked(ctx, file, &mut f32_w, &format!("{p}.ffn.fc2.bias"), &[d_u])?,
            });
        }

        let (dec_token_embd, dec_pos_emb, dec_final_norm_w, dec_final_norm_b, dec_blocks) =
            if load_decoder {
                let emb = load_weight_gpu(ctx, file, &mut qs_w, &mut sc_w, &mut f16_w, &mut f32_w, "dec.token_embd.weight", d, vocab)?;
                let pos = load_f32_checked(ctx, file, &mut f32_w, "dec.pos_emb.weight", &[d_u, tgt_pos_u])?;
                let fn_w = load_f32_checked(ctx, file, &mut f32_w, "dec.final_norm.weight", &[d_u])?;
                let fn_b = load_f32_checked(ctx, file, &mut f32_w, "dec.final_norm.bias", &[d_u])?;
                let mut blks = Vec::with_capacity(hp.dec_n_layers);
                for i in 0..hp.dec_n_layers {
                    let p = format!("dec.blocks.{i}");
                    blks.push(GpuWhisperDecBlock {
                        norm_self_w: load_f32_checked(ctx, file, &mut f32_w, &format!("{p}.norm_self.weight"), &[d_u])?,
                        norm_self_b: load_f32_checked(ctx, file, &mut f32_w, &format!("{p}.norm_self.bias"), &[d_u])?,
                        self_q_w: load_weight_gpu(ctx, file, &mut qs_w, &mut sc_w, &mut f16_w, &mut f32_w, &format!("{p}.self_attn.q.weight"), d, d)?,
                        self_q_b: load_f32_checked(ctx, file, &mut f32_w, &format!("{p}.self_attn.q.bias"), &[d_u])?,
                        self_k_w: load_weight_gpu(ctx, file, &mut qs_w, &mut sc_w, &mut f16_w, &mut f32_w, &format!("{p}.self_attn.k.weight"), d, d)?,
                        self_v_w: load_weight_gpu(ctx, file, &mut qs_w, &mut sc_w, &mut f16_w, &mut f32_w, &format!("{p}.self_attn.v.weight"), d, d)?,
                        self_v_b: load_f32_checked(ctx, file, &mut f32_w, &format!("{p}.self_attn.v.bias"), &[d_u])?,
                        self_out_w: load_weight_gpu(ctx, file, &mut qs_w, &mut sc_w, &mut f16_w, &mut f32_w, &format!("{p}.self_attn.out.weight"), d, d)?,
                        self_out_b: load_f32_checked(ctx, file, &mut f32_w, &format!("{p}.self_attn.out.bias"), &[d_u])?,

                        norm_cross_w: load_f32_checked(ctx, file, &mut f32_w, &format!("{p}.norm_cross.weight"), &[d_u])?,
                        norm_cross_b: load_f32_checked(ctx, file, &mut f32_w, &format!("{p}.norm_cross.bias"), &[d_u])?,
                        cross_q_w: load_weight_gpu(ctx, file, &mut qs_w, &mut sc_w, &mut f16_w, &mut f32_w, &format!("{p}.cross_attn.q.weight"), d, d)?,
                        cross_q_b: load_f32_checked(ctx, file, &mut f32_w, &format!("{p}.cross_attn.q.bias"), &[d_u])?,
                        cross_k_w: load_weight_gpu(ctx, file, &mut qs_w, &mut sc_w, &mut f16_w, &mut f32_w, &format!("{p}.cross_attn.k.weight"), d, d)?,
                        cross_v_w: load_weight_gpu(ctx, file, &mut qs_w, &mut sc_w, &mut f16_w, &mut f32_w, &format!("{p}.cross_attn.v.weight"), d, d)?,
                        cross_v_b: load_f32_checked(ctx, file, &mut f32_w, &format!("{p}.cross_attn.v.bias"), &[d_u])?,
                        cross_out_w: load_weight_gpu(ctx, file, &mut qs_w, &mut sc_w, &mut f16_w, &mut f32_w, &format!("{p}.cross_attn.out.weight"), d, d)?,
                        cross_out_b: load_f32_checked(ctx, file, &mut f32_w, &format!("{p}.cross_attn.out.bias"), &[d_u])?,

                        norm_ffn_w: load_f32_checked(ctx, file, &mut f32_w, &format!("{p}.norm_ffn.weight"), &[d_u])?,
                        norm_ffn_b: load_f32_checked(ctx, file, &mut f32_w, &format!("{p}.norm_ffn.bias"), &[d_u])?,
                        ffn_fc1_w: load_weight_gpu(ctx, file, &mut qs_w, &mut sc_w, &mut f16_w, &mut f32_w, &format!("{p}.ffn.fc1.weight"), d, dec_ff)?,
                        ffn_fc1_b: load_f32_checked(ctx, file, &mut f32_w, &format!("{p}.ffn.fc1.bias"), &[dec_ff_u])?,
                        ffn_fc2_w: load_weight_gpu(ctx, file, &mut qs_w, &mut sc_w, &mut f16_w, &mut f32_w, &format!("{p}.ffn.fc2.weight"), dec_ff, d)?,
                        ffn_fc2_b: load_f32_checked(ctx, file, &mut f32_w, &format!("{p}.ffn.fc2.bias"), &[d_u])?,
                    });
                }
                (Some(emb), Some(pos), Some(fn_w), Some(fn_b), blks)
            } else {
                (None, None, None, None, Vec::new())
            };

        Ok((
            conv0_w, conv0_b, conv1_w, conv1_b, enc_pos_emb, enc_final_norm_w, enc_final_norm_b,
            enc_blocks, dec_token_embd, dec_pos_emb, dec_final_norm_w, dec_final_norm_b, dec_blocks,
        ))
    })();

    let (
        conv0_w, conv0_b, conv1_w, conv1_b, enc_pos_emb, enc_final_norm_w, enc_final_norm_b,
        enc_blocks, dec_token_embd, dec_pos_emb, dec_final_norm_w, dec_final_norm_b, dec_blocks,
    ) = match res {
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

    Ok(GpuWhisperWeights {
        qs_slabs,
        sc_slabs,
        f16_slabs,
        f32_slabs,
        conv0_w,
        conv0_b,
        conv1_w,
        conv1_b,
        enc_pos_emb,
        enc_final_norm_w,
        enc_final_norm_b,
        enc_blocks,
        dec_token_embd,
        dec_pos_emb,
        dec_final_norm_w,
        dec_final_norm_b,
        dec_blocks,
    })
}
