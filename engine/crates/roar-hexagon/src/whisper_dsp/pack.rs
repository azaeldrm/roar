//! Streaming Whisper weight repacker (Q8_0 planar SoA + F32 Conv1d stem) and
//! deterministic session slab sizing matching `roar_whisper_enc.inc`.

use roar_core::gguf::quant::{bf16_to_f32, f16_to_f32, Q8_0_BLOCK_ELEMS};
use roar_core::gguf::{GgmlType, GgufFile};
use roar_core::{RoarError, RoarResult};
use roar_cpu::whisper::weights::WhisperHParams;

use crate::fastrpc::{DspSlab, DspTransport};
use crate::pack::{align_up, repack_q8_0_to_soa, ALIGN_128, MAX_SLAB_BYTES, PAGE_4K};
use crate::wire::{
    RoarMatDesc, RoarVecDesc, RoarWhisperModelDesc, ROAR_DSP_MAX_SLABS,
    ROAR_DSP_MAX_WHISPER_DEC_LAYERS, ROAR_DSP_MAX_WHISPER_ENC_LAYERS, ROAR_DTYPE_F32,
    ROAR_DTYPE_Q8_0,
};

pub const WHISPER_STEM_CHUNK: usize = 128;
pub const WHISPER_ENC_BATCH: usize = 160;
pub const WHISPER_DEC_CHUNK: usize = 64;
pub const WHISPER_LAYER_NORM_EPS: f32 = 1.0e-5;

#[cfg(any(target_os = "linux", target_os = "android"))]
fn madvise_dontneed(slice: &[u8]) {
    use std::ffi::{c_int, c_void};
    const MADV_DONTNEED: c_int = 4;
    unsafe extern "C" {
        fn madvise(addr: *mut c_void, len: usize, advice: c_int) -> c_int;
    }
    let start = slice.as_ptr() as usize;
    let end = start.saturating_add(slice.len());
    let aligned_start = align_up(start, PAGE_4K);
    let aligned_end = end & !(PAGE_4K - 1);
    if aligned_end > aligned_start {
        unsafe {
            let _ = madvise(
                aligned_start as *mut c_void,
                aligned_end - aligned_start,
                MADV_DONTNEED,
            );
        }
    }
}

#[cfg(not(any(target_os = "linux", target_os = "android")))]
fn madvise_dontneed(_slice: &[u8]) {}

/// Computes the deterministic Whisper session slab size matching
/// `roar_whisper_session_layout()` in `engine/dsp/roar_dsp/roar_whisper_enc.inc`.
pub fn compute_whisper_session_slab_bytes(hp: &WhisperHParams) -> usize {
    let te = hp.enc_max_source_positions;
    let ed = hp.enc_d_model;
    let eff = hp.enc_ffn_dim;
    let nmels = hp.enc_num_mel_bins;
    let dec_n = hp.dec_n_layers;
    let dd = hp.dec_d_model;
    let dec_nh = hp.dec_n_heads;
    let dec_hd = hp.dec_head_dim;
    let dff = hp.dec_ffn_dim;
    let max_ctx = hp.dec_max_target_positions;
    let vocab = hp.dec_vocab_size;

    let mut total = 0usize;
    let mut add = |bytes: usize| {
        total += align_up(bytes, ALIGN_128);
    };

    // Encoder FP32 scratch
    add(te * ed * 4); // enc_x
    add(te * ed * 4); // enc_h
    add(te * ed * 4); // enc_q
    add(te * 2 * ed * 4); // conv0_out (aliased enc_k + enc_v)
    add(te * ed * 4); // enc_attn
    add(te * ed * 4); // enc_proj
    add(WHISPER_STEM_CHUNK * nmels * 3 * 4); // stem_im2col
    add(3 * ed * 4); // stem_pad_in
    add(WHISPER_ENC_BATCH * eff * 4); // enc_ff

    // Persistent FP16 head-major KV caches
    add(dec_n * dec_nh * te * dec_hd * 2); // cross_k
    add(dec_n * dec_nh * te * dec_hd * 2); // cross_v
    add(dec_n * dec_nh * max_ctx * dec_hd * 2); // self_k
    add(dec_n * dec_nh * max_ctx * dec_hd * 2); // self_v

    // Decoder FP32 scratch (chunked <= WHISPER_DEC_CHUNK)
    for _ in 0..7 {
        add(WHISPER_DEC_CHUNK * dd * 4); // dec_x, h, q, k, v, attn, proj
    }
    add(WHISPER_DEC_CHUNK * dff * 4); // dec_ff
    add(vocab * 4); // dec_logits

    // Alignment slack
    align_up(total + 1024 * 1024, PAGE_4K)
}

/// Computes the deterministic per-lane KV slab size matching
/// `roar_whisper_carve_lane_kv()` in `engine/dsp/roar_dsp/roar_whisper_enc.inc`.
pub fn compute_whisper_lane_kv_slab_bytes(hp: &WhisperHParams) -> usize {
    let cross_bytes = align_up(
        hp.dec_n_layers * hp.dec_n_heads * hp.enc_max_source_positions * hp.dec_head_dim * 2,
        ALIGN_128,
    );
    let self_bytes = align_up(
        hp.dec_n_layers * hp.dec_n_heads * hp.dec_max_target_positions * hp.dec_head_dim * 2,
        ALIGN_128,
    );
    align_up(2 * cross_bytes + 2 * self_bytes, PAGE_4K)
}

pub struct PackedWhisperWeights {
    pub slabs: Vec<Box<dyn DspSlab>>,
    pub desc: RoarWhisperModelDesc,
}

#[derive(Clone, Copy)]
enum MatPlanKind {
    Q8 {
        rows: usize,
        cols: usize,
        row_stride: usize,
        sc_stride: usize,
    },
    F32 {
        rows: usize,
        cols: usize,
        row_stride: usize,
    },
}

struct SlabPlanner {
    slab_sizes: Vec<usize>,
}

impl SlabPlanner {
    fn new() -> Self {
        Self {
            slab_sizes: vec![0],
        }
    }

    fn alloc(&mut self, bytes: usize) -> RoarResult<(u32, u32)> {
        let aligned = align_up(bytes.max(ALIGN_128), ALIGN_128);
        if aligned > MAX_SLAB_BYTES {
            return Err(RoarError::bad_file(format!(
                "whisper-dsp: single tensor ({aligned} bytes) exceeds MAX_SLAB_BYTES ({MAX_SLAB_BYTES})"
            )));
        }
        let last_idx = self.slab_sizes.len() - 1;
        if self.slab_sizes[last_idx] + aligned <= MAX_SLAB_BYTES {
            let off = self.slab_sizes[last_idx];
            self.slab_sizes[last_idx] += aligned;
            let off_u32 = u32::try_from(off)
                .map_err(|_| RoarError::bad_file("whisper-dsp: slab offset overflows u32"))?;
            return Ok((last_idx as u32, off_u32));
        }
        if self.slab_sizes.len() >= ROAR_DSP_MAX_SLABS {
            return Err(RoarError::bad_file(format!(
                "whisper-dsp: model requires more than {ROAR_DSP_MAX_SLABS} weight slabs"
            )));
        }
        let new_idx = self.slab_sizes.len();
        self.slab_sizes.push(aligned);
        Ok((new_idx as u32, 0))
    }

    fn plan_vec(&mut self, len: usize) -> RoarResult<RoarVecDesc> {
        if len == 0 {
            return Ok(RoarVecDesc::default());
        }
        let (slab_id, off) = self.alloc(len * 4)?;
        Ok(RoarVecDesc {
            slab_id,
            off,
            len: len as u32,
            dtype: ROAR_DTYPE_F32,
        })
    }

    fn plan_f32_mat(&mut self, cols: usize, rows: usize) -> RoarResult<RoarMatDesc> {
        let row_stride = cols * 4;
        let (slab_id, qs_off) = self.alloc(rows * row_stride)?;
        Ok(RoarMatDesc {
            slab_id,
            qs_off,
            sc_off: 0,
            rows: rows as u32,
            cols: cols as u32,
            row_stride: row_stride as u32,
            sc_stride: 0,
            dtype: ROAR_DTYPE_F32,
        })
    }

    fn plan_mat(
        &mut self,
        file: &GgufFile,
        name: &str,
        cols: usize,
        rows: usize,
    ) -> RoarResult<RoarMatDesc> {
        let info = file
            .tensor_info(name)
            .ok_or_else(|| RoarError::bad_file(format!("whisper-dsp: missing tensor '{name}'")))?;
        if info.dims != [cols as u64, rows as u64] {
            return Err(RoarError::bad_file(format!(
                "whisper-dsp: tensor '{name}' shape mismatch: got {:?}, expected [{cols}, {rows}]",
                info.dims
            )));
        }
        match classify_mat(info.dtype, cols, rows, name)? {
            MatPlanKind::Q8 {
                rows,
                cols,
                row_stride,
                sc_stride,
            } => {
                let qs_bytes = align_up(rows * row_stride, ALIGN_128);
                let sc_bytes = align_up(rows * sc_stride, ALIGN_128);
                let (slab_id, base_off) = self.alloc(qs_bytes + sc_bytes)?;
                let sc_off = base_off
                    .checked_add(qs_bytes as u32)
                    .ok_or_else(|| RoarError::bad_file("whisper-dsp: mat sc_off overflow"))?;
                Ok(RoarMatDesc {
                    slab_id,
                    qs_off: base_off,
                    sc_off,
                    rows: rows as u32,
                    cols: cols as u32,
                    row_stride: row_stride as u32,
                    sc_stride: sc_stride as u32,
                    dtype: ROAR_DTYPE_Q8_0,
                })
            }
            MatPlanKind::F32 {
                rows,
                cols,
                row_stride,
            } => {
                let (slab_id, qs_off) = self.alloc(rows * row_stride)?;
                Ok(RoarMatDesc {
                    slab_id,
                    qs_off,
                    sc_off: 0,
                    rows: rows as u32,
                    cols: cols as u32,
                    row_stride: row_stride as u32,
                    sc_stride: 0,
                    dtype: ROAR_DTYPE_F32,
                })
            }
        }
    }
}

fn classify_mat(dtype: GgmlType, cols: usize, rows: usize, name: &str) -> RoarResult<MatPlanKind> {
    match dtype {
        GgmlType::Q8_0 => {
            if !cols.is_multiple_of(Q8_0_BLOCK_ELEMS) {
                return Err(RoarError::bad_file(format!(
                    "whisper-dsp: Q8_0 tensor '{name}' k={cols} not divisible by 32"
                )));
            }
            let row_stride = align_up(cols, ALIGN_128);
            let sc_stride = align_up((cols / Q8_0_BLOCK_ELEMS) * 2, ALIGN_128);
            Ok(MatPlanKind::Q8 {
                rows,
                cols,
                row_stride,
                sc_stride,
            })
        }
        GgmlType::F32 | GgmlType::F16 | GgmlType::BF16 => Ok(MatPlanKind::F32 {
            rows,
            cols,
            row_stride: cols * 4,
        }),
        other => Err(RoarError::bad_file(format!(
            "whisper-dsp: unsupported dtype {other:?} for linear tensor '{name}'"
        ))),
    }
}

fn load_vec_f32(file: &GgufFile, name: &str, expected_dims: &[u64]) -> RoarResult<Vec<f32>> {
    let info = file
        .tensor_info(name)
        .ok_or_else(|| RoarError::bad_file(format!("whisper-dsp: missing tensor '{name}'")))?;
    if info.dims != expected_dims {
        return Err(RoarError::bad_file(format!(
            "whisper-dsp: tensor '{name}' shape mismatch: got {:?}, expected {:?}",
            info.dims, expected_dims
        )));
    }
    let out = file.tensor_f32(name)?;
    if let Ok(raw) = file.tensor_bytes(name) {
        madvise_dontneed(raw);
    }
    Ok(out)
}

fn write_f32_slice(
    slabs: &mut [Box<dyn DspSlab>],
    off: usize,
    slab_id: u32,
    data: &[f32],
) -> RoarResult<()> {
    let slab = slabs[slab_id as usize].as_mut_slice();
    let nbytes = data.len() * 4;
    if off + nbytes > slab.len() {
        return Err(RoarError::invalid_arg("whisper-dsp: slab write out of bounds"));
    }
    unsafe {
        std::ptr::copy_nonoverlapping(data.as_ptr().cast::<u8>(), slab.as_mut_ptr().add(off), nbytes);
    }
    Ok(())
}

fn write_vec_from_gguf(
    file: &GgufFile,
    slabs: &mut [Box<dyn DspSlab>],
    desc: &RoarVecDesc,
    name: &str,
    expected_dims: &[u64],
) -> RoarResult<()> {
    if desc.len == 0 {
        return Ok(());
    }
    let data = load_vec_f32(file, name, expected_dims)?;
    if data.len() != desc.len as usize {
        return Err(RoarError::invalid_arg("whisper-dsp: vector length mismatch"));
    }
    write_f32_slice(slabs, desc.off as usize, desc.slab_id, &data)
}

fn write_mat_from_gguf(
    file: &GgufFile,
    slabs: &mut [Box<dyn DspSlab>],
    desc: &RoarMatDesc,
    name: &str,
) -> RoarResult<()> {
    let info = file
        .tensor_info(name)
        .ok_or_else(|| RoarError::bad_file(format!("whisper-dsp: missing tensor '{name}'")))?;
    let raw = file.tensor_bytes(name)?;
    let rows = desc.rows as usize;
    let cols = desc.cols as usize;
    let slab = slabs[desc.slab_id as usize].as_mut_slice();

    match desc.dtype {
        ROAR_DTYPE_Q8_0 => {
            let qs_off = desc.qs_off as usize;
            let sc_off = desc.sc_off as usize;
            let rs = desc.row_stride as usize;
            let ss = desc.sc_stride as usize;
            let (qs_region, rest) = slab[qs_off..].split_at_mut(sc_off - qs_off);
            repack_q8_0_to_soa(
                raw,
                rows,
                cols,
                &mut qs_region[..rows * rs],
                &mut rest[..rows * ss],
                rs,
                ss,
            )?;
        }
        ROAR_DTYPE_F32 => {
            let n_elems = rows * cols;
            let dst = &mut slab[desc.qs_off as usize..desc.qs_off as usize + n_elems * 4];
            match info.dtype {
                GgmlType::F32 => {
                    dst.copy_from_slice(&raw[..n_elems * 4]);
                }
                GgmlType::F16 => {
                    for i in 0..n_elems {
                        let v = f16_to_f32(u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]));
                        dst[4 * i..4 * i + 4].copy_from_slice(&v.to_le_bytes());
                    }
                }
                GgmlType::BF16 => {
                    for i in 0..n_elems {
                        let v = bf16_to_f32(u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]));
                        dst[4 * i..4 * i + 4].copy_from_slice(&v.to_le_bytes());
                    }
                }
                other => {
                    return Err(RoarError::bad_file(format!(
                        "whisper-dsp: unexpected dtype {other:?} for '{name}'"
                    )));
                }
            }
        }
        other => {
            return Err(RoarError::bad_file(format!(
                "whisper-dsp: unexpected packed mat dtype {other} for '{name}'"
            )));
        }
    }

    madvise_dontneed(raw);
    Ok(())
}

/// Validates and streams all Whisper weights into 128 B-aligned planar SoA slabs.
/// `conv1_w` is transposed from `[oc, ic, ki]` to `[oc, ki, ic]` for zero-copy strided GEMM.
pub fn pack_whisper_weights(
    file: &GgufFile,
    hp: &WhisperHParams,
    eos_id: i32,
    transport: &dyn DspTransport,
) -> RoarResult<PackedWhisperWeights> {
    if cfg!(not(target_endian = "little")) {
        return Err(RoarError::bad_file("whisper-dsp: big-endian host unsupported"));
    }
    if hp.enc_n_layers > ROAR_DSP_MAX_WHISPER_ENC_LAYERS {
        return Err(RoarError::bad_file(format!(
            "whisper-dsp: enc_n_layers={} exceeds {ROAR_DSP_MAX_WHISPER_ENC_LAYERS}",
            hp.enc_n_layers
        )));
    }
    if hp.dec_n_layers > ROAR_DSP_MAX_WHISPER_DEC_LAYERS {
        return Err(RoarError::bad_file(format!(
            "whisper-dsp: dec_n_layers={} exceeds {ROAR_DSP_MAX_WHISPER_DEC_LAYERS}",
            hp.dec_n_layers
        )));
    }

    let d = hp.enc_d_model;
    let d_u = d as u64;
    let n_mels = hp.enc_num_mel_bins;
    let n_mels_u = n_mels as u64;
    let enc_ff = hp.enc_ffn_dim;
    let enc_ff_u = enc_ff as u64;
    let dec_ff = hp.dec_ffn_dim;
    let dec_ff_u = dec_ff as u64;
    let src_pos = hp.enc_max_source_positions;
    let tgt_pos = hp.dec_max_target_positions;
    let vocab = hp.dec_vocab_size;

    let mut planner = SlabPlanner::new();
    let mut desc = RoarWhisperModelDesc {
        enc_n_layers: hp.enc_n_layers as u32,
        enc_d_model: d as u32,
        enc_n_heads: hp.enc_n_heads as u32,
        enc_head_dim: hp.enc_head_dim as u32,
        enc_ffn_dim: enc_ff as u32,
        n_mels: n_mels as u32,
        enc_max_pos: src_pos as u32,
        dec_n_layers: hp.dec_n_layers as u32,
        dec_d_model: hp.dec_d_model as u32,
        dec_n_heads: hp.dec_n_heads as u32,
        dec_head_dim: hp.dec_head_dim as u32,
        dec_ffn_dim: dec_ff as u32,
        dec_max_ctx: tgt_pos as u32,
        vocab_size: vocab as u32,
        norm_eps: WHISPER_LAYER_NORM_EPS,
        eos_id,
        no_speech_id: hp.no_timestamps_token_id - 1,
        timestamp_begin: hp.no_timestamps_token_id + 1,
        ..RoarWhisperModelDesc::default()
    };

    // Validate conv tensor shapes up front and plan exact F32 matrices
    let c0_info = file
        .tensor_info("enc.conv.0.weight")
        .ok_or_else(|| RoarError::bad_file("whisper-dsp: missing enc.conv.0.weight"))?;
    if c0_info.dims != [3, n_mels_u, d_u] {
        return Err(RoarError::bad_file(format!(
            "whisper-dsp: enc.conv.0.weight shape mismatch: got {:?}, expected [3, {n_mels}, {d}]",
            c0_info.dims
        )));
    }
    let c1_info = file
        .tensor_info("enc.conv.1.weight")
        .ok_or_else(|| RoarError::bad_file("whisper-dsp: missing enc.conv.1.weight"))?;
    if c1_info.dims != [3, d_u, d_u] {
        return Err(RoarError::bad_file(format!(
            "whisper-dsp: enc.conv.1.weight shape mismatch: got {:?}, expected [3, {d}, {d}]",
            c1_info.dims
        )));
    }

    desc.conv0_w = planner.plan_f32_mat(n_mels * 3, d)?;
    desc.conv0_b = planner.plan_vec(d)?;
    desc.conv1_w = planner.plan_f32_mat(d * 3, d)?;
    desc.conv1_b = planner.plan_vec(d)?;

    desc.enc_pos_emb = planner.plan_vec(src_pos * d)?;
    desc.enc_final_norm_w = planner.plan_vec(d)?;
    desc.enc_final_norm_b = planner.plan_vec(d)?;

    for i in 0..hp.enc_n_layers {
        let p = format!("enc.blocks.{i}.");
        let l = &mut desc.enc_layers[i];
        l.norm_attn_w = planner.plan_vec(d)?;
        l.norm_attn_b = planner.plan_vec(d)?;
        l.attn_q_w = planner.plan_mat(file, &format!("{p}attn.q.weight"), d, d)?;
        l.attn_q_b = planner.plan_vec(d)?;
        l.attn_k_w = planner.plan_mat(file, &format!("{p}attn.k.weight"), d, d)?;
        l.attn_v_w = planner.plan_mat(file, &format!("{p}attn.v.weight"), d, d)?;
        l.attn_v_b = planner.plan_vec(d)?;
        l.attn_out_w = planner.plan_mat(file, &format!("{p}attn.out.weight"), d, d)?;
        l.attn_out_b = planner.plan_vec(d)?;

        l.norm_ffn_w = planner.plan_vec(d)?;
        l.norm_ffn_b = planner.plan_vec(d)?;
        l.ffn_fc1_w = planner.plan_mat(file, &format!("{p}ffn.fc1.weight"), d, enc_ff)?;
        l.ffn_fc1_b = planner.plan_vec(enc_ff)?;
        l.ffn_fc2_w = planner.plan_mat(file, &format!("{p}ffn.fc2.weight"), enc_ff, d)?;
        l.ffn_fc2_b = planner.plan_vec(d)?;
    }

    desc.dec_token_embd = planner.plan_mat(file, "dec.token_embd.weight", d, vocab)?;
    desc.dec_pos_emb = planner.plan_vec(tgt_pos * d)?;
    desc.dec_final_norm_w = planner.plan_vec(d)?;
    desc.dec_final_norm_b = planner.plan_vec(d)?;

    for i in 0..hp.dec_n_layers {
        let p = format!("dec.blocks.{i}.");
        let l = &mut desc.dec_layers[i];
        l.norm_self_w = planner.plan_vec(d)?;
        l.norm_self_b = planner.plan_vec(d)?;
        l.self_q_w = planner.plan_mat(file, &format!("{p}self_attn.q.weight"), d, d)?;
        l.self_q_b = planner.plan_vec(d)?;
        l.self_k_w = planner.plan_mat(file, &format!("{p}self_attn.k.weight"), d, d)?;
        l.self_v_w = planner.plan_mat(file, &format!("{p}self_attn.v.weight"), d, d)?;
        l.self_v_b = planner.plan_vec(d)?;
        l.self_out_w = planner.plan_mat(file, &format!("{p}self_attn.out.weight"), d, d)?;
        l.self_out_b = planner.plan_vec(d)?;

        l.norm_cross_w = planner.plan_vec(d)?;
        l.norm_cross_b = planner.plan_vec(d)?;
        l.cross_q_w = planner.plan_mat(file, &format!("{p}cross_attn.q.weight"), d, d)?;
        l.cross_q_b = planner.plan_vec(d)?;
        l.cross_k_w = planner.plan_mat(file, &format!("{p}cross_attn.k.weight"), d, d)?;
        l.cross_v_w = planner.plan_mat(file, &format!("{p}cross_attn.v.weight"), d, d)?;
        l.cross_v_b = planner.plan_vec(d)?;
        l.cross_out_w = planner.plan_mat(file, &format!("{p}cross_attn.out.weight"), d, d)?;
        l.cross_out_b = planner.plan_vec(d)?;

        l.norm_ffn_w = planner.plan_vec(d)?;
        l.norm_ffn_b = planner.plan_vec(d)?;
        l.ffn_fc1_w = planner.plan_mat(file, &format!("{p}ffn.fc1.weight"), d, dec_ff)?;
        l.ffn_fc1_b = planner.plan_vec(dec_ff)?;
        l.ffn_fc2_w = planner.plan_mat(file, &format!("{p}ffn.fc2.weight"), dec_ff, d)?;
        l.ffn_fc2_b = planner.plan_vec(d)?;
    }

    // Allocate slabs
    let mut slabs: Vec<Box<dyn DspSlab>> = Vec::with_capacity(planner.slab_sizes.len());
    for (idx, &sz) in planner.slab_sizes.iter().enumerate() {
        let slab = transport.alloc_slab(sz)?;
        let va = slab.dsp_va();
        if va == 0 {
            return Err(RoarError::backend("whisper-dsp: allocated slab has null DSP VA"));
        }
        desc.slab_va[idx] = va;
        slabs.push(slab);
    }
    desc.n_slabs = slabs.len() as u32;

    // Pass 2: stream pack weights into slabs
    let c0_w = load_vec_f32(file, "enc.conv.0.weight", &[3, n_mels_u, d_u])?;
    write_f32_slice(&mut slabs, desc.conv0_w.qs_off as usize, desc.conv0_w.slab_id, &c0_w)?;
    write_vec_from_gguf(file, &mut slabs, &desc.conv0_b, "enc.conv.0.bias", &[d_u])?;

    // Transpose conv1_w from [oc, ic, ki] to [oc, ki, ic] for zero-copy strided GEMM.
    let c1_src = load_vec_f32(file, "enc.conv.1.weight", &[3, d_u, d_u])?;
    let mut c1_t = vec![0.0f32; c1_src.len()];
    for oc in 0..d {
        for ic in 0..d {
            let sbase = (oc * d + ic) * 3;
            c1_t[oc * 3 * d + ic] = c1_src[sbase];
            c1_t[(oc * 3 + 1) * d + ic] = c1_src[sbase + 1];
            c1_t[(oc * 3 + 2) * d + ic] = c1_src[sbase + 2];
        }
    }
    write_f32_slice(&mut slabs, desc.conv1_w.qs_off as usize, desc.conv1_w.slab_id, &c1_t)?;
    write_vec_from_gguf(file, &mut slabs, &desc.conv1_b, "enc.conv.1.bias", &[d_u])?;

    write_vec_from_gguf(
        file,
        &mut slabs,
        &desc.enc_pos_emb,
        "enc.pos_emb.weight",
        &[d_u, src_pos as u64],
    )?;
    write_vec_from_gguf(file, &mut slabs, &desc.enc_final_norm_w, "enc.final_norm.weight", &[d_u])?;
    write_vec_from_gguf(file, &mut slabs, &desc.enc_final_norm_b, "enc.final_norm.bias", &[d_u])?;

    for i in 0..hp.enc_n_layers {
        let p = format!("enc.blocks.{i}.");
        let l = &desc.enc_layers[i];
        write_vec_from_gguf(file, &mut slabs, &l.norm_attn_w, &format!("{p}norm_attn.weight"), &[d_u])?;
        write_vec_from_gguf(file, &mut slabs, &l.norm_attn_b, &format!("{p}norm_attn.bias"), &[d_u])?;
        write_mat_from_gguf(file, &mut slabs, &l.attn_q_w, &format!("{p}attn.q.weight"))?;
        write_vec_from_gguf(file, &mut slabs, &l.attn_q_b, &format!("{p}attn.q.bias"), &[d_u])?;
        write_mat_from_gguf(file, &mut slabs, &l.attn_k_w, &format!("{p}attn.k.weight"))?;
        write_mat_from_gguf(file, &mut slabs, &l.attn_v_w, &format!("{p}attn.v.weight"))?;
        write_vec_from_gguf(file, &mut slabs, &l.attn_v_b, &format!("{p}attn.v.bias"), &[d_u])?;
        write_mat_from_gguf(file, &mut slabs, &l.attn_out_w, &format!("{p}attn.out.weight"))?;
        write_vec_from_gguf(file, &mut slabs, &l.attn_out_b, &format!("{p}attn.out.bias"), &[d_u])?;

        write_vec_from_gguf(file, &mut slabs, &l.norm_ffn_w, &format!("{p}norm_ffn.weight"), &[d_u])?;
        write_vec_from_gguf(file, &mut slabs, &l.norm_ffn_b, &format!("{p}norm_ffn.bias"), &[d_u])?;
        write_mat_from_gguf(file, &mut slabs, &l.ffn_fc1_w, &format!("{p}ffn.fc1.weight"))?;
        write_vec_from_gguf(file, &mut slabs, &l.ffn_fc1_b, &format!("{p}ffn.fc1.bias"), &[enc_ff_u])?;
        write_mat_from_gguf(file, &mut slabs, &l.ffn_fc2_w, &format!("{p}ffn.fc2.weight"))?;
        write_vec_from_gguf(file, &mut slabs, &l.ffn_fc2_b, &format!("{p}ffn.fc2.bias"), &[d_u])?;
    }

    write_mat_from_gguf(file, &mut slabs, &desc.dec_token_embd, "dec.token_embd.weight")?;
    write_vec_from_gguf(
        file,
        &mut slabs,
        &desc.dec_pos_emb,
        "dec.pos_emb.weight",
        &[d_u, tgt_pos as u64],
    )?;
    write_vec_from_gguf(file, &mut slabs, &desc.dec_final_norm_w, "dec.final_norm.weight", &[d_u])?;
    write_vec_from_gguf(file, &mut slabs, &desc.dec_final_norm_b, "dec.final_norm.bias", &[d_u])?;

    for i in 0..hp.dec_n_layers {
        let p = format!("dec.blocks.{i}.");
        let l = &desc.dec_layers[i];
        write_vec_from_gguf(file, &mut slabs, &l.norm_self_w, &format!("{p}norm_self.weight"), &[d_u])?;
        write_vec_from_gguf(file, &mut slabs, &l.norm_self_b, &format!("{p}norm_self.bias"), &[d_u])?;
        write_mat_from_gguf(file, &mut slabs, &l.self_q_w, &format!("{p}self_attn.q.weight"))?;
        write_vec_from_gguf(file, &mut slabs, &l.self_q_b, &format!("{p}self_attn.q.bias"), &[d_u])?;
        write_mat_from_gguf(file, &mut slabs, &l.self_k_w, &format!("{p}self_attn.k.weight"))?;
        write_mat_from_gguf(file, &mut slabs, &l.self_v_w, &format!("{p}self_attn.v.weight"))?;
        write_vec_from_gguf(file, &mut slabs, &l.self_v_b, &format!("{p}self_attn.v.bias"), &[d_u])?;
        write_mat_from_gguf(file, &mut slabs, &l.self_out_w, &format!("{p}self_attn.out.weight"))?;
        write_vec_from_gguf(file, &mut slabs, &l.self_out_b, &format!("{p}self_attn.out.bias"), &[d_u])?;

        write_vec_from_gguf(file, &mut slabs, &l.norm_cross_w, &format!("{p}norm_cross.weight"), &[d_u])?;
        write_vec_from_gguf(file, &mut slabs, &l.norm_cross_b, &format!("{p}norm_cross.bias"), &[d_u])?;
        write_mat_from_gguf(file, &mut slabs, &l.cross_q_w, &format!("{p}cross_attn.q.weight"))?;
        write_vec_from_gguf(file, &mut slabs, &l.cross_q_b, &format!("{p}cross_attn.q.bias"), &[d_u])?;
        write_mat_from_gguf(file, &mut slabs, &l.cross_k_w, &format!("{p}cross_attn.k.weight"))?;
        write_mat_from_gguf(file, &mut slabs, &l.cross_v_w, &format!("{p}cross_attn.v.weight"))?;
        write_vec_from_gguf(file, &mut slabs, &l.cross_v_b, &format!("{p}cross_attn.v.bias"), &[d_u])?;
        write_mat_from_gguf(file, &mut slabs, &l.cross_out_w, &format!("{p}cross_attn.out.weight"))?;
        write_vec_from_gguf(file, &mut slabs, &l.cross_out_b, &format!("{p}cross_attn.out.bias"), &[d_u])?;

        write_vec_from_gguf(file, &mut slabs, &l.norm_ffn_w, &format!("{p}norm_ffn.weight"), &[d_u])?;
        write_vec_from_gguf(file, &mut slabs, &l.norm_ffn_b, &format!("{p}norm_ffn.bias"), &[d_u])?;
        write_mat_from_gguf(file, &mut slabs, &l.ffn_fc1_w, &format!("{p}ffn.fc1.weight"))?;
        write_vec_from_gguf(file, &mut slabs, &l.ffn_fc1_b, &format!("{p}ffn.fc1.bias"), &[dec_ff_u])?;
        write_mat_from_gguf(file, &mut slabs, &l.ffn_fc2_w, &format!("{p}ffn.fc2.weight"))?;
        write_vec_from_gguf(file, &mut slabs, &l.ffn_fc2_b, &format!("{p}ffn.fc2.bias"), &[d_u])?;
    }

    Ok(PackedWhisperWeights { slabs, desc })
}
