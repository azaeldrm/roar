//! Streaming `Q8_0` -> 128 B-aligned planar SoA repacker, Conv1d BN folder,
//! `PhraseBoost` wire serializer, and session slab sizing.

use roar_core::gguf::quant::{
    bf16_to_f32, f16_to_f32, Q8_0_BLOCK_BYTES, Q8_0_BLOCK_ELEMS,
};
use roar_core::gguf::{GgmlType, GgufFile};
use roar_core::text::PhraseBoost;
use roar_core::{RoarError, RoarResult};
use roar_cpu::cohere::weights::{subsample_length, HParams};

use crate::fastrpc::{as_bytes, DspSlab, DspTransport};
use crate::wire::{
    RoarCohereModelDesc, RoarMatDesc, RoarPhraseBoostEdgeWire, RoarPhraseBoostHeaderWire,
    RoarPhraseBoostNodeWire, RoarVecDesc, ROAR_DSP_MAX_BOOST_EDGES, ROAR_DSP_MAX_BOOST_NODES,
    ROAR_DSP_MAX_DEC_LAYERS, ROAR_DSP_MAX_ENC_LAYERS, ROAR_DSP_MAX_PROMPT_LEN, ROAR_DSP_MAX_SLABS,
    ROAR_DSP_MAX_SUB_STAGES, ROAR_DTYPE_F32, ROAR_DTYPE_Q8_0,
};

pub const MAX_SLAB_BYTES: usize = 512 * 1024 * 1024;
pub const ALIGN_128: usize = 128;
pub const PAGE_4K: usize = 4096;

#[inline]
pub const fn align_up(v: usize, align: usize) -> usize {
    (v + align - 1) & !(align - 1)
}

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

/// Repacks interleaved GGUF `Q8_0` (`[f16 scale (2B) | 32 x i8 qs]`, 34 B/block) into
/// 128 B-aligned planar SoA `qs[rows, row_stride]` and `sc[rows, sc_stride]`.
pub fn repack_q8_0_to_soa(
    src: &[u8],
    rows: usize,
    cols: usize,
    qs_dst: &mut [u8],
    sc_dst: &mut [u8],
    row_stride: usize,
    sc_stride: usize,
) -> RoarResult<()> {
    if !cols.is_multiple_of(Q8_0_BLOCK_ELEMS) {
        return Err(RoarError::bad_file(format!(
            "hexagon: Q8_0 cols={cols} not divisible by 32"
        )));
    }
    let n_blocks = cols / Q8_0_BLOCK_ELEMS;
    let sc_bytes = n_blocks * 2;
    if row_stride < cols || !row_stride.is_multiple_of(ALIGN_128) {
        return Err(RoarError::invalid_arg("hexagon: invalid Q8_0 row_stride"));
    }
    if sc_stride < sc_bytes || !sc_stride.is_multiple_of(ALIGN_128) {
        return Err(RoarError::invalid_arg("hexagon: invalid Q8_0 sc_stride"));
    }
    let need_src = rows
        .checked_mul(n_blocks)
        .and_then(|v| v.checked_mul(Q8_0_BLOCK_BYTES))
        .ok_or_else(|| RoarError::bad_file("hexagon: Q8_0 src size overflow"))?;
    if src.len() < need_src {
        return Err(RoarError::bad_file("hexagon: Q8_0 src buffer truncated"));
    }
    if qs_dst.len() < rows * row_stride || sc_dst.len() < rows * sc_stride {
        return Err(RoarError::invalid_arg("hexagon: SoA dst buffer too short"));
    }

    let src_row_bytes = n_blocks * Q8_0_BLOCK_BYTES;
    for r in 0..rows {
        let srow = &src[r * src_row_bytes..(r + 1) * src_row_bytes];
        let qrow = &mut qs_dst[r * row_stride..(r + 1) * row_stride];
        let scrow = &mut sc_dst[r * sc_stride..(r + 1) * sc_stride];
        for b in 0..n_blocks {
            let blk = &srow[b * Q8_0_BLOCK_BYTES..(b + 1) * Q8_0_BLOCK_BYTES];
            let sc_off = b * 2;
            scrow[sc_off] = blk[0];
            scrow[sc_off + 1] = blk[1];
            let q_off = b * Q8_0_BLOCK_ELEMS;
            qrow[q_off..q_off + Q8_0_BLOCK_ELEMS].copy_from_slice(&blk[2..Q8_0_BLOCK_BYTES]);
        }
        if row_stride > cols {
            qrow[cols..row_stride].fill(0);
        }
        if sc_stride > sc_bytes {
            scrow[sc_bytes..sc_stride].fill(0);
        }
    }
    Ok(())
}

/// Folds eval-mode BatchNorm1d parameters into affine `(alpha, beta)`:
/// `alpha[c] = gamma[c] / sqrt(var[c] + eps)`, `beta[c] = bias[c] - mean[c] * alpha[c]`.
/// Matches `roar-cpu/src/cohere/weights.rs` 1:1.
pub fn fold_conv_bn(
    gamma: &[f32],
    beta: &[f32],
    mean: &[f32],
    var: &[f32],
    eps: f32,
) -> RoarResult<(Vec<f32>, Vec<f32>)> {
    let n = gamma.len();
    if beta.len() != n || mean.len() != n || var.len() != n {
        return Err(RoarError::bad_file("hexagon: Conv1d BN length mismatch"));
    }
    let mut alpha = vec![0.0f32; n];
    let mut out_beta = vec![0.0f32; n];
    for c in 0..n {
        let invstd = 1.0f32 / (var[c] + eps).sqrt();
        let a = invstd * gamma[c];
        alpha[c] = a;
        out_beta[c] = beta[c] - mean[c] * a;
    }
    Ok((alpha, out_beta))
}

/// Serializes a `PhraseBoost` raw Aho-Corasick trie into the flat wire format:
/// `[RoarPhraseBoostHeaderWire][RoarPhraseBoostNodeWire * n_nodes][RoarPhraseBoostEdgeWire * n_edges]`.
pub fn serialize_phrase_boost(boost: &PhraseBoost, eos_id: i32) -> RoarResult<Vec<u8>> {
    let (nodes, edges) = boost.export_raw_trie();
    if nodes.len() > ROAR_DSP_MAX_BOOST_NODES {
        return Err(RoarError::invalid_arg(format!(
            "hexagon: phrase boost node count {} exceeds limit {}",
            nodes.len(),
            ROAR_DSP_MAX_BOOST_NODES
        )));
    }
    if edges.len() > ROAR_DSP_MAX_BOOST_EDGES {
        return Err(RoarError::invalid_arg(format!(
            "hexagon: phrase boost edge count {} exceeds limit {}",
            edges.len(),
            ROAR_DSP_MAX_BOOST_EDGES
        )));
    }
    let total = std::mem::size_of::<RoarPhraseBoostHeaderWire>()
        + nodes.len() * std::mem::size_of::<RoarPhraseBoostNodeWire>()
        + edges.len() * std::mem::size_of::<RoarPhraseBoostEdgeWire>();
    let mut out = Vec::with_capacity(total);
    let hdr = RoarPhraseBoostHeaderWire {
        n_nodes: nodes.len() as u32,
        n_edges: edges.len() as u32,
        eos_id,
        flags: 0,
    };
    out.extend_from_slice(as_bytes(&hdr));
    for n in &nodes {
        let fail = u16::try_from(n.fail)
            .map_err(|_| RoarError::invalid_arg("hexagon: phrase boost fail index overflow"))?;
        let child_off = u16::try_from(n.child_off)
            .map_err(|_| RoarError::invalid_arg("hexagon: phrase boost child_off overflow"))?;
        let child_len = u16::try_from(n.child_len)
            .map_err(|_| RoarError::invalid_arg("hexagon: phrase boost child_len overflow"))?;
        let wire = RoarPhraseBoostNodeWire {
            fail,
            child_off,
            child_len,
            _pad: 0,
            earned: n.earned,
            locked: n.locked,
        };
        out.extend_from_slice(as_bytes(&wire));
    }
    for e in &edges {
        let wire = RoarPhraseBoostEdgeWire {
            token: e.token,
            target: e.target,
        };
        out.extend_from_slice(as_bytes(&wire));
    }
    Ok(out)
}

/// Computes maximum encoder frame count for one Cohere chunk (matching `roar-cpu`).
pub fn max_encoder_frames_for_chunk(hp: &HParams) -> usize {
    let max_samples = ((hp.chunk_max_audio_clip_s as f64 * hp.fe_sample_rate as f64)
        .round_ties_even() as usize)
        .max(1);
    let max_mel_valid = max_samples / hp.fe_hop_length;
    subsample_length(max_mel_valid, hp) + 2
}

/// Computes the deterministic session slab size (matching `roar_cohere_session_ptrs_t`
/// in `engine/dsp/roar_dsp/roar_speech_ops.inc`) with generous 1 MiB alignment slack.
pub fn compute_session_slab_bytes(hp: &HParams, max_enc_frames: usize) -> usize {
    let max_enc = align_up(max_enc_frames.max(1), 32);
    let max_ctx = hp.gen_max_length.max(1);
    let max_prompt = ROAR_DSP_MAX_PROMPT_LEN;
    let enc_d = hp.enc_d_model;
    let enc_dff = hp.enc_d_ff;
    let enc_hd = hp.enc_head_dim;
    let dec_n = hp.dec_n_layers;
    let dec_d = hp.dec_d_model;
    let dec_nh = hp.dec_n_heads;
    let dec_nkv = hp.dec_n_kv_heads;
    let dec_hd = hp.dec_head_dim;
    let dec_dff = hp.dec_d_ff;
    let vocab = hp.vocab_size;
    let f_out = subsample_length(hp.n_mels, hp);
    let stem_dim = f_out * hp.sub_channels;

    let mut total = 0usize;
    let mut add = |bytes: usize| {
        total += align_up(bytes, ALIGN_128);
    };

    // Encoder FP32 scratch
    for _ in 0..7 {
        add(max_enc * enc_d * 4);
    }
    add(max_enc * 2 * enc_d * 4); // enc_conv_pw1
    add(max_enc * enc_d * 4); // enc_conv_glu
    add(max_enc * enc_d * 4); // enc_conv_dw
    add(3 * max_enc.max(128) * enc_dff * 4); // enc_ff_scratch (gate/up/sw)
    add(max_enc * stem_dim * 4); // stem_flat
    add(max_enc * dec_d * 4); // enc_dec
    add(max_enc * (enc_hd / 2) * 4); // rope_cos
    add(max_enc * (enc_hd / 2) * 4); // rope_sin

    // Decoder FP16 head-major KV caches
    add(dec_n * dec_nh * max_enc * dec_hd * 2); // cross_k
    add(dec_n * dec_nh * max_enc * dec_hd * 2); // cross_v
    add(dec_n * dec_nkv * max_ctx * dec_hd * 2); // self_k
    add(dec_n * dec_nkv * max_ctx * dec_hd * 2); // self_v

    // Decoder FP32 scratch
    for _ in 0..5 {
        add(max_prompt * dec_d * 4); // dec_x, h, q, attn, proj
    }
    add(max_prompt * dec_nkv * dec_hd * 4); // dec_k
    add(max_prompt * dec_nkv * dec_hd * 4); // dec_v
    add(3 * max_prompt * dec_dff * 4); // dec_ff_scratch
    add(vocab * 4); // dec_logits
    add(max_prompt * (dec_hd / 2) * 4); // dec_rope_cos
    add(max_prompt * (dec_hd / 2) * 4); // dec_rope_sin

    // Persistent PhraseBoost trie + seen bitset
    add(std::mem::size_of::<RoarPhraseBoostHeaderWire>());
    add(ROAR_DSP_MAX_BOOST_NODES * std::mem::size_of::<RoarPhraseBoostNodeWire>());
    add(ROAR_DSP_MAX_BOOST_EDGES * std::mem::size_of::<RoarPhraseBoostEdgeWire>());
    add(align_up(vocab, 32) / 8);

    // Alignment slack
    align_up(total + 1024 * 1024, PAGE_4K)
}

/// Packed weight slabs + validated descriptor ready for DSP execution.
pub struct PackedCohereWeights {
    pub slabs: Vec<Box<dyn DspSlab>>,
    pub desc: RoarCohereModelDesc,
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
                "hexagon: single tensor ({aligned} bytes) exceeds MAX_SLAB_BYTES ({MAX_SLAB_BYTES})"
            )));
        }
        let last_idx = self.slab_sizes.len() - 1;
        if self.slab_sizes[last_idx] + aligned <= MAX_SLAB_BYTES {
            let off = self.slab_sizes[last_idx];
            self.slab_sizes[last_idx] += aligned;
            let off_u32 = u32::try_from(off)
                .map_err(|_| RoarError::bad_file("hexagon: slab offset overflows u32"))?;
            return Ok((last_idx as u32, off_u32));
        }
        if self.slab_sizes.len() >= ROAR_DSP_MAX_SLABS {
            return Err(RoarError::bad_file(format!(
                "hexagon: model requires more than {ROAR_DSP_MAX_SLABS} weight slabs"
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
        let bytes = len * 4;
        let (slab_id, off) = self.alloc(bytes)?;
        Ok(RoarVecDesc {
            slab_id,
            off,
            len: len as u32,
            dtype: ROAR_DTYPE_F32,
        })
    }

    fn plan_mat(&mut self, file: &GgufFile, name: &str, cols: usize, rows: usize) -> RoarResult<RoarMatDesc> {
        let info = file
            .tensor_info(name)
            .ok_or_else(|| RoarError::bad_file(format!("cohere: missing tensor '{name}'")))?;
        if info.dims != [cols as u64, rows as u64] {
            return Err(RoarError::bad_file(format!(
                "cohere: tensor '{name}' shape mismatch: got {:?}, expected [{cols}, {rows}]",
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
                let total = qs_bytes + sc_bytes;
                let (slab_id, base_off) = self.alloc(total)?;
                let sc_off = base_off
                    .checked_add(qs_bytes as u32)
                    .ok_or_else(|| RoarError::bad_file("hexagon: mat sc_off overflow"))?;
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
                    "cohere: Q8_0 tensor '{name}' k={cols} not divisible by 32"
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
            "cohere: unsupported dtype {other:?} for linear tensor '{name}'"
        ))),
    }
}

fn load_vec_f32(file: &GgufFile, name: &str, expected_dims: &[u64]) -> RoarResult<Vec<f32>> {
    let info = file
        .tensor_info(name)
        .ok_or_else(|| RoarError::bad_file(format!("cohere: missing tensor '{name}'")))?;
    if info.dims != expected_dims {
        return Err(RoarError::bad_file(format!(
            "cohere: tensor '{name}' shape mismatch: got {:?}, expected {:?}",
            info.dims, expected_dims
        )));
    }
    let out = file.tensor_f32(name)?;
    if let Ok(raw) = file.tensor_bytes(name) {
        madvise_dontneed(raw);
    }
    Ok(out)
}

fn write_f32_slice(slabs: &mut [Box<dyn DspSlab>], desc: &RoarVecDesc, data: &[f32]) -> RoarResult<()> {
    if desc.len == 0 {
        return Ok(());
    }
    if data.len() != desc.len as usize {
        return Err(RoarError::invalid_arg("hexagon: vector length mismatch"));
    }
    let slab = slabs[desc.slab_id as usize].as_mut_slice();
    let off = desc.off as usize;
    let nbytes = data.len() * 4;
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
    write_f32_slice(slabs, desc, &data)
}

fn write_mat_from_gguf(
    file: &GgufFile,
    slabs: &mut [Box<dyn DspSlab>],
    desc: &RoarMatDesc,
    name: &str,
) -> RoarResult<()> {
    let info = file
        .tensor_info(name)
        .ok_or_else(|| RoarError::bad_file(format!("cohere: missing tensor '{name}'")))?;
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
            repack_q8_0_to_soa(raw, rows, cols, &mut qs_region[..rows * rs], &mut rest[..rows * ss], rs, ss)?;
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
                        "hexagon: unexpected dtype {other:?} for '{name}'"
                    )));
                }
            }
        }
        other => {
            return Err(RoarError::bad_file(format!(
                "hexagon: unexpected packed mat dtype {other} for '{name}'"
            )));
        }
    }

    madvise_dontneed(raw);
    Ok(())
}

/// Validates and streams all active Cohere Transcribe 2 weights into 128 B-aligned planar SoA
/// slabs allocated from `transport`. Skips unused `ts.ctc.*` and `ts.boundary.*` tensors.
pub fn pack_cohere_weights(
    file: &GgufFile,
    hp: &HParams,
    transport: &dyn DspTransport,
) -> RoarResult<PackedCohereWeights> {
    if cfg!(not(target_endian = "little")) {
        return Err(RoarError::bad_file("hexagon: big-endian host unsupported"));
    }
    if hp.enc_n_layers > ROAR_DSP_MAX_ENC_LAYERS {
        return Err(RoarError::bad_file(format!(
            "hexagon: enc_n_layers={} exceeds {ROAR_DSP_MAX_ENC_LAYERS}",
            hp.enc_n_layers
        )));
    }
    if hp.dec_n_layers > ROAR_DSP_MAX_DEC_LAYERS {
        return Err(RoarError::bad_file(format!(
            "hexagon: dec_n_layers={} exceeds {ROAR_DSP_MAX_DEC_LAYERS}",
            hp.dec_n_layers
        )));
    }
    let n_dw = hp.sub_n_stages.saturating_sub(1);
    if n_dw > ROAR_DSP_MAX_SUB_STAGES {
        return Err(RoarError::bad_file(format!(
            "hexagon: sub_n_stages-1={n_dw} exceeds {ROAR_DSP_MAX_SUB_STAGES}"
        )));
    }

    let d = hp.enc_d_model;
    let d_ff = hp.enc_d_ff;
    let hd = hp.enc_head_dim;
    let sc = hp.sub_channels;
    let sk = hp.sub_kernel;
    let f_out = subsample_length(hp.n_mels, hp);
    let dm = hp.dec_d_model;
    let dec_dff = hp.dec_d_ff;
    let dec_hd = hp.dec_head_dim;
    let kv_dim = hp.dec_n_kv_heads * dec_hd;

    // Pass 1: plan exact slab layout from GGUF metadata (zero weight pages faulted).
    let mut planner = SlabPlanner::new();
    let mut desc = RoarCohereModelDesc {
        enc_n_layers: hp.enc_n_layers as u32,
        enc_d_model: d as u32,
        enc_n_heads: hp.enc_n_heads as u32,
        enc_head_dim: hd as u32,
        enc_d_ff: d_ff as u32,
        enc_conv_kernel: hp.enc_conv_kernel as u32,
        sub_n_stages: hp.sub_n_stages as u32,
        sub_channels: sc as u32,
        sub_kernel: sk as u32,
        sub_stride: hp.sub_stride as u32,
        n_mels: hp.n_mels as u32,
        max_enc_frames: max_encoder_frames_for_chunk(hp) as u32,
        enc_ffn_scale: hp.enc_ffn_scale,
        enc_rms_eps: hp.enc_rms_eps,
        enc_rope_theta: hp.enc_rope_theta,
        dec_n_layers: hp.dec_n_layers as u32,
        dec_d_model: dm as u32,
        dec_n_heads: hp.dec_n_heads as u32,
        dec_n_kv_heads: hp.dec_n_kv_heads as u32,
        dec_head_dim: dec_hd as u32,
        dec_d_ff: dec_dff as u32,
        vocab_size: hp.vocab_size as u32,
        max_ctx: hp.gen_max_length as u32,
        dec_rms_eps: hp.dec_rms_eps,
        dec_rope_theta: hp.dec_rope_theta,
        eos_id: hp.eos_id,
        ..RoarCohereModelDesc::default()
    };

    desc.conv0_w = planner.plan_vec(sk * sk * sc)?;
    desc.conv0_b = planner.plan_vec(sc)?;
    for st in 0..n_dw {
        desc.dw_w[st] = planner.plan_vec(sk * sk * sc)?;
        desc.dw_b[st] = planner.plan_vec(sc)?;
        desc.pw_w[st] = planner.plan_vec(sc * sc)?;
        desc.pw_b[st] = planner.plan_vec(sc)?;
    }
    desc.pre_out_w = planner.plan_mat(file, "enc.pre_encode.out.weight", f_out * sc, d)?;
    desc.pre_out_b = planner.plan_vec(d)?;

    for i in 0..hp.enc_n_layers {
        let p = format!("enc.blocks.{i}.");
        let l = &mut desc.enc_layers[i];
        l.norm_ff1 = planner.plan_vec(d)?;
        l.norm_attn = planner.plan_vec(d)?;
        l.attn_q_norm = planner.plan_vec(hd)?;
        l.attn_k_norm = planner.plan_vec(hd)?;
        l.norm_conv = planner.plan_vec(d)?;
        l.norm_ff2 = planner.plan_vec(d)?;

        l.ff1_gate_w = planner.plan_mat(file, &format!("{p}ff1.gate_proj.weight"), d, d_ff)?;
        l.ff1_up_w = planner.plan_mat(file, &format!("{p}ff1.up_proj.weight"), d, d_ff)?;
        l.ff1_down_w = planner.plan_mat(file, &format!("{p}ff1.down_proj.weight"), d_ff, d)?;
        if hp.enc_mlp_bias {
            l.ff1_gate_b = planner.plan_vec(d_ff)?;
            l.ff1_up_b = planner.plan_vec(d_ff)?;
            l.ff1_down_b = planner.plan_vec(d)?;
        }

        l.attn_q_w = planner.plan_mat(file, &format!("{p}attn.linear_q.weight"), d, d)?;
        l.attn_k_w = planner.plan_mat(file, &format!("{p}attn.linear_k.weight"), d, d)?;
        l.attn_v_w = planner.plan_mat(file, &format!("{p}attn.linear_v.weight"), d, d)?;
        l.attn_out_w = planner.plan_mat(file, &format!("{p}attn.linear_out.weight"), d, d)?;
        if hp.enc_attn_out_bias {
            l.attn_out_b = planner.plan_vec(d)?;
        }

        l.conv_pw1_w = planner.plan_mat(file, &format!("{p}conv.pointwise1.weight"), d, 2 * d)?;
        l.conv_pw2_w = planner.plan_mat(file, &format!("{p}conv.pointwise2.weight"), d, d)?;
        if hp.enc_conv_bias {
            l.conv_pw1_b = planner.plan_vec(2 * d)?;
            l.conv_pw2_b = planner.plan_vec(d)?;
        }
        l.conv_dw_w = planner.plan_vec(hp.enc_conv_kernel * d)?;
        l.conv_dw_b = planner.plan_vec(d)?;
        l.conv_bn_alpha = planner.plan_vec(d)?;
        l.conv_bn_beta = planner.plan_vec(d)?;

        l.ff2_gate_w = planner.plan_mat(file, &format!("{p}ff2.gate_proj.weight"), d, d_ff)?;
        l.ff2_up_w = planner.plan_mat(file, &format!("{p}ff2.up_proj.weight"), d, d_ff)?;
        l.ff2_down_w = planner.plan_mat(file, &format!("{p}ff2.down_proj.weight"), d_ff, d)?;
        if hp.enc_mlp_bias {
            l.ff2_gate_b = planner.plan_vec(d_ff)?;
            l.ff2_up_b = planner.plan_vec(d_ff)?;
            l.ff2_down_b = planner.plan_vec(d)?;
        }
    }

    desc.enc_final_norm = planner.plan_vec(d)?;
    desc.enc_dec_proj = planner.plan_mat(file, "enc_dec_proj.weight", d, dm)?;
    desc.dec_embed = planner.plan_mat(file, "dec.embed.token.weight", dm, hp.vocab_size)?;

    for i in 0..hp.dec_n_layers {
        let p = format!("dec.blocks.{i}.");
        let l = &mut desc.dec_layers[i];
        l.norm_self = planner.plan_vec(dm)?;
        l.self_q_norm = planner.plan_vec(dec_hd)?;
        l.self_k_norm = planner.plan_vec(dec_hd)?;
        l.norm_cross = planner.plan_vec(dm)?;
        l.cross_q_norm = planner.plan_vec(dec_hd)?;
        l.cross_k_norm = planner.plan_vec(dec_hd)?;
        l.norm_ff = planner.plan_vec(dm)?;

        l.self_q_w = planner.plan_mat(file, &format!("{p}self_attn.q.weight"), dm, dm)?;
        l.self_k_w = planner.plan_mat(file, &format!("{p}self_attn.k.weight"), dm, kv_dim)?;
        l.self_v_w = planner.plan_mat(file, &format!("{p}self_attn.v.weight"), dm, kv_dim)?;
        l.self_out_w = planner.plan_mat(file, &format!("{p}self_attn.out.weight"), dm, dm)?;

        l.cross_q_w = planner.plan_mat(file, &format!("{p}cross_attn.q.weight"), dm, dm)?;
        l.cross_k_w = planner.plan_mat(file, &format!("{p}cross_attn.k.weight"), dm, dm)?;
        l.cross_v_w = planner.plan_mat(file, &format!("{p}cross_attn.v.weight"), dm, dm)?;
        l.cross_out_w = planner.plan_mat(file, &format!("{p}cross_attn.out.weight"), dm, dm)?;

        l.ff_gate_w = planner.plan_mat(file, &format!("{p}ffn.gate_proj.weight"), dm, dec_dff)?;
        l.ff_up_w = planner.plan_mat(file, &format!("{p}ffn.up_proj.weight"), dm, dec_dff)?;
        l.ff_down_w = planner.plan_mat(file, &format!("{p}ffn.down_proj.weight"), dec_dff, dm)?;
    }

    desc.dec_final_norm = planner.plan_vec(dm)?;

    // Allocate slabs from transport and populate slab VAs.
    let mut slabs: Vec<Box<dyn DspSlab>> = Vec::with_capacity(planner.slab_sizes.len());
    for (idx, &sz) in planner.slab_sizes.iter().enumerate() {
        let slab = transport.alloc_slab(sz)?;
        let va = slab.dsp_va();
        if va == 0 {
            return Err(RoarError::backend("hexagon: allocated slab has null DSP VA"));
        }
        desc.slab_va[idx] = va;
        slabs.push(slab);
    }
    desc.n_slabs = slabs.len() as u32;

    // Pass 2: stream repack every active tensor into its slab + madvise(MADV_DONTNEED).
    write_vec_from_gguf(
        file,
        &mut slabs,
        &desc.conv0_w,
        "enc.pre_encode.conv.0.weight",
        &[sk as u64, sk as u64, 1, sc as u64],
    )?;
    write_vec_from_gguf(
        file,
        &mut slabs,
        &desc.conv0_b,
        "enc.pre_encode.conv.0.bias",
        &[sc as u64],
    )?;
    for st in 0..n_dw {
        let dw_pfx = format!("enc.pre_encode.conv.{}", 2 + 3 * st);
        let pw_pfx = format!("enc.pre_encode.conv.{}", 3 + 3 * st);
        write_vec_from_gguf(
            file,
            &mut slabs,
            &desc.dw_w[st],
            &format!("{dw_pfx}.weight"),
            &[sk as u64, sk as u64, 1, sc as u64],
        )?;
        write_vec_from_gguf(
            file,
            &mut slabs,
            &desc.dw_b[st],
            &format!("{dw_pfx}.bias"),
            &[sc as u64],
        )?;
        write_vec_from_gguf(
            file,
            &mut slabs,
            &desc.pw_w[st],
            &format!("{pw_pfx}.weight"),
            &[1, 1, sc as u64, sc as u64],
        )?;
        write_vec_from_gguf(
            file,
            &mut slabs,
            &desc.pw_b[st],
            &format!("{pw_pfx}.bias"),
            &[sc as u64],
        )?;
    }
    write_mat_from_gguf(file, &mut slabs, &desc.pre_out_w, "enc.pre_encode.out.weight")?;
    write_vec_from_gguf(
        file,
        &mut slabs,
        &desc.pre_out_b,
        "enc.pre_encode.out.bias",
        &[d as u64],
    )?;

    for i in 0..hp.enc_n_layers {
        let p = format!("enc.blocks.{i}.");
        let l = &desc.enc_layers[i];
        write_vec_from_gguf(file, &mut slabs, &l.norm_ff1, &format!("{p}norm_ff1.weight"), &[d as u64])?;
        write_vec_from_gguf(file, &mut slabs, &l.norm_attn, &format!("{p}norm_attn.weight"), &[d as u64])?;
        write_vec_from_gguf(file, &mut slabs, &l.attn_q_norm, &format!("{p}attn.q_norm.weight"), &[hd as u64])?;
        write_vec_from_gguf(file, &mut slabs, &l.attn_k_norm, &format!("{p}attn.k_norm.weight"), &[hd as u64])?;
        write_vec_from_gguf(file, &mut slabs, &l.norm_conv, &format!("{p}norm_conv.weight"), &[d as u64])?;
        write_vec_from_gguf(file, &mut slabs, &l.norm_ff2, &format!("{p}norm_ff2.weight"), &[d as u64])?;

        write_mat_from_gguf(file, &mut slabs, &l.ff1_gate_w, &format!("{p}ff1.gate_proj.weight"))?;
        write_mat_from_gguf(file, &mut slabs, &l.ff1_up_w, &format!("{p}ff1.up_proj.weight"))?;
        write_mat_from_gguf(file, &mut slabs, &l.ff1_down_w, &format!("{p}ff1.down_proj.weight"))?;
        if hp.enc_mlp_bias {
            write_vec_from_gguf(file, &mut slabs, &l.ff1_gate_b, &format!("{p}ff1.gate_proj.bias"), &[d_ff as u64])?;
            write_vec_from_gguf(file, &mut slabs, &l.ff1_up_b, &format!("{p}ff1.up_proj.bias"), &[d_ff as u64])?;
            write_vec_from_gguf(file, &mut slabs, &l.ff1_down_b, &format!("{p}ff1.down_proj.bias"), &[d as u64])?;
        }

        write_mat_from_gguf(file, &mut slabs, &l.attn_q_w, &format!("{p}attn.linear_q.weight"))?;
        write_mat_from_gguf(file, &mut slabs, &l.attn_k_w, &format!("{p}attn.linear_k.weight"))?;
        write_mat_from_gguf(file, &mut slabs, &l.attn_v_w, &format!("{p}attn.linear_v.weight"))?;
        write_mat_from_gguf(file, &mut slabs, &l.attn_out_w, &format!("{p}attn.linear_out.weight"))?;
        if hp.enc_attn_out_bias {
            write_vec_from_gguf(file, &mut slabs, &l.attn_out_b, &format!("{p}attn.linear_out.bias"), &[d as u64])?;
        }

        write_mat_from_gguf(file, &mut slabs, &l.conv_pw1_w, &format!("{p}conv.pointwise1.weight"))?;
        write_mat_from_gguf(file, &mut slabs, &l.conv_pw2_w, &format!("{p}conv.pointwise2.weight"))?;
        if hp.enc_conv_bias {
            write_vec_from_gguf(file, &mut slabs, &l.conv_pw1_b, &format!("{p}conv.pointwise1.bias"), &[(2 * d) as u64])?;
            write_vec_from_gguf(file, &mut slabs, &l.conv_pw2_b, &format!("{p}conv.pointwise2.bias"), &[d as u64])?;
            write_vec_from_gguf(file, &mut slabs, &l.conv_dw_b, &format!("{p}conv.depthwise.bias"), &[d as u64])?;
        } else {
            let zeros = vec![0.0f32; d];
            write_f32_slice(&mut slabs, &l.conv_dw_b, &zeros)?;
        }
        write_vec_from_gguf(
            file,
            &mut slabs,
            &l.conv_dw_w,
            &format!("{p}conv.depthwise.weight"),
            &[hp.enc_conv_kernel as u64, 1, d as u64],
        )?;

        let bn_w = load_vec_f32(file, &format!("{p}conv.bn.weight"), &[d as u64])?;
        let bn_b = load_vec_f32(file, &format!("{p}conv.bn.bias"), &[d as u64])?;
        let bn_rm = load_vec_f32(file, &format!("{p}conv.bn.running_mean"), &[d as u64])?;
        let bn_rv = load_vec_f32(file, &format!("{p}conv.bn.running_var"), &[d as u64])?;
        let (bn_alpha, bn_beta) = fold_conv_bn(&bn_w, &bn_b, &bn_rm, &bn_rv, hp.enc_bn_eps)?;
        write_f32_slice(&mut slabs, &l.conv_bn_alpha, &bn_alpha)?;
        write_f32_slice(&mut slabs, &l.conv_bn_beta, &bn_beta)?;

        write_mat_from_gguf(file, &mut slabs, &l.ff2_gate_w, &format!("{p}ff2.gate_proj.weight"))?;
        write_mat_from_gguf(file, &mut slabs, &l.ff2_up_w, &format!("{p}ff2.up_proj.weight"))?;
        write_mat_from_gguf(file, &mut slabs, &l.ff2_down_w, &format!("{p}ff2.down_proj.weight"))?;
        if hp.enc_mlp_bias {
            write_vec_from_gguf(file, &mut slabs, &l.ff2_gate_b, &format!("{p}ff2.gate_proj.bias"), &[d_ff as u64])?;
            write_vec_from_gguf(file, &mut slabs, &l.ff2_up_b, &format!("{p}ff2.up_proj.bias"), &[d_ff as u64])?;
            write_vec_from_gguf(file, &mut slabs, &l.ff2_down_b, &format!("{p}ff2.down_proj.bias"), &[d as u64])?;
        }
    }

    write_vec_from_gguf(file, &mut slabs, &desc.enc_final_norm, "enc.final_norm.weight", &[d as u64])?;
    write_mat_from_gguf(file, &mut slabs, &desc.enc_dec_proj, "enc_dec_proj.weight")?;
    write_mat_from_gguf(file, &mut slabs, &desc.dec_embed, "dec.embed.token.weight")?;

    for i in 0..hp.dec_n_layers {
        let p = format!("dec.blocks.{i}.");
        let l = &desc.dec_layers[i];
        write_vec_from_gguf(file, &mut slabs, &l.norm_self, &format!("{p}norm_self.weight"), &[dm as u64])?;
        write_vec_from_gguf(file, &mut slabs, &l.self_q_norm, &format!("{p}self_attn.q_norm.weight"), &[dec_hd as u64])?;
        write_vec_from_gguf(file, &mut slabs, &l.self_k_norm, &format!("{p}self_attn.k_norm.weight"), &[dec_hd as u64])?;
        write_vec_from_gguf(file, &mut slabs, &l.norm_cross, &format!("{p}norm_cross.weight"), &[dm as u64])?;
        write_vec_from_gguf(file, &mut slabs, &l.cross_q_norm, &format!("{p}cross_attn.q_norm.weight"), &[dec_hd as u64])?;
        write_vec_from_gguf(file, &mut slabs, &l.cross_k_norm, &format!("{p}cross_attn.k_norm.weight"), &[dec_hd as u64])?;
        write_vec_from_gguf(file, &mut slabs, &l.norm_ff, &format!("{p}norm_ff.weight"), &[dm as u64])?;

        write_mat_from_gguf(file, &mut slabs, &l.self_q_w, &format!("{p}self_attn.q.weight"))?;
        write_mat_from_gguf(file, &mut slabs, &l.self_k_w, &format!("{p}self_attn.k.weight"))?;
        write_mat_from_gguf(file, &mut slabs, &l.self_v_w, &format!("{p}self_attn.v.weight"))?;
        write_mat_from_gguf(file, &mut slabs, &l.self_out_w, &format!("{p}self_attn.out.weight"))?;

        write_mat_from_gguf(file, &mut slabs, &l.cross_q_w, &format!("{p}cross_attn.q.weight"))?;
        write_mat_from_gguf(file, &mut slabs, &l.cross_k_w, &format!("{p}cross_attn.k.weight"))?;
        write_mat_from_gguf(file, &mut slabs, &l.cross_v_w, &format!("{p}cross_attn.v.weight"))?;
        write_mat_from_gguf(file, &mut slabs, &l.cross_out_w, &format!("{p}cross_attn.out.weight"))?;

        write_mat_from_gguf(file, &mut slabs, &l.ff_gate_w, &format!("{p}ffn.gate_proj.weight"))?;
        write_mat_from_gguf(file, &mut slabs, &l.ff_up_w, &format!("{p}ffn.up_proj.weight"))?;
        write_mat_from_gguf(file, &mut slabs, &l.ff_down_w, &format!("{p}ffn.down_proj.weight"))?;
    }

    write_vec_from_gguf(file, &mut slabs, &desc.dec_final_norm, "dec.final_norm.weight", &[dm as u64])?;

    Ok(PackedCohereWeights { slabs, desc })
}

#[cfg(test)]
mod tests {
    use super::*;
    use roar_core::gguf::quant::{dequantize_q8_0, f32_to_f16};

    #[test]
    fn q8_0_planar_soa_roundtrip_including_subnormal_and_neg128() {
        let rows = 3usize;
        let cols = 160usize; // 5 blocks -> row_stride = 256, sc_stride = 128
        let n_blocks = cols / 32;
        let row_stride = align_up(cols, ALIGN_128);
        let sc_stride = align_up(n_blocks * 2, ALIGN_128);
        assert_eq!(row_stride, 256);
        assert_eq!(sc_stride, 128);

        let mut src = vec![0u8; rows * n_blocks * Q8_0_BLOCK_BYTES];
        // Include subnormal scales (< 2^-14), normal scales, negative scale, and -128 weights.
        let test_scales: [u16; 5] = [
            0x0001,            // smallest positive subnormal ~5.96e-8
            0x0200,            // subnormal ~3.05e-5
            0x8001,            // negative subnormal
            f32_to_f16(0.25),  // normal
            f32_to_f16(-1.5),  // negative normal
        ];

        for r in 0..rows {
            for b in 0..n_blocks {
                let off = (r * n_blocks + b) * Q8_0_BLOCK_BYTES;
                let sc = test_scales[(r + b) % test_scales.len()].to_le_bytes();
                src[off] = sc[0];
                src[off + 1] = sc[1];
                for i in 0..32 {
                    let q: i8 = if i == 0 {
                        -128
                    } else if i == 31 {
                        127
                    } else {
                        ((r * 17 + b * 13 + i * 7) as i32 % 255 - 128) as i8
                    };
                    src[off + 2 + i] = q as u8;
                }
            }
        }

        let mut qs = vec![0xAAu8; rows * row_stride];
        let mut sc = vec![0x55u8; rows * sc_stride];
        repack_q8_0_to_soa(&src, rows, cols, &mut qs, &mut sc, row_stride, sc_stride).unwrap();

        let mut ref_f32 = vec![0.0f32; rows * cols];
        dequantize_q8_0(&src, &mut ref_f32).unwrap();

        for r in 0..rows {
            // Check padding bytes are zeroed.
            assert!(qs[r * row_stride + cols..(r + 1) * row_stride].iter().all(|&b| b == 0));
            assert!(sc[r * sc_stride + n_blocks * 2..(r + 1) * sc_stride].iter().all(|&b| b == 0));
            // Check exact bit-identical dequantization from planar SoA.
            for b in 0..n_blocks {
                let d_bits = u16::from_le_bytes([
                    sc[r * sc_stride + 2 * b],
                    sc[r * sc_stride + 2 * b + 1],
                ]);
                let d = f16_to_f32(d_bits);
                for i in 0..32 {
                    let q = qs[r * row_stride + b * 32 + i] as i8;
                    let got = f32::from(q) * d;
                    let expected = ref_f32[r * cols + b * 32 + i];
                    assert_eq!(got.to_bits(), expected.to_bits(), "r={r} b={b} i={i}");
                }
            }
        }
    }

    #[test]
    fn conv_bn_folding_exact() {
        let gamma = [2.0f32, -0.5];
        let beta = [1.0f32, 0.25];
        let mean = [3.0f32, -2.0];
        let var = [4.0f32, 9.0];
        let eps = 1e-5f32;
        let (a, b) = fold_conv_bn(&gamma, &beta, &mean, &var, eps).unwrap();
        for c in 0..2 {
            let x = 1.75f32;
            let ref_y = (x - mean[c]) / (var[c] + eps).sqrt() * gamma[c] + beta[c];
            let folded_y = x * a[c] + b[c];
            assert!((ref_y - folded_y).abs() < 1e-5, "c={c}: {ref_y} vs {folded_y}");
        }
    }

    #[test]
    fn phrase_boost_wire_serialization_roundtrip() {
        let mut boost = PhraseBoost::new();
        boost.build(&[vec![10, 20, 30], vec![10, 21]], 5.0);
        let wire = serialize_phrase_boost(&boost, 2).unwrap();
        let (raw_nodes, raw_edges) = boost.export_raw_trie();

        assert_eq!(
            wire.len(),
            std::mem::size_of::<RoarPhraseBoostHeaderWire>()
                + raw_nodes.len() * std::mem::size_of::<RoarPhraseBoostNodeWire>()
                + raw_edges.len() * std::mem::size_of::<RoarPhraseBoostEdgeWire>()
        );

        let hdr = unsafe { std::ptr::read_unaligned(wire.as_ptr().cast::<RoarPhraseBoostHeaderWire>()) };
        assert_eq!(hdr.n_nodes as usize, raw_nodes.len());
        assert_eq!(hdr.n_edges as usize, raw_edges.len());
        assert_eq!(hdr.eos_id, 2);
        assert_eq!(hdr.flags, 0);

        let nodes_off = std::mem::size_of::<RoarPhraseBoostHeaderWire>();
        let edges_off = nodes_off + raw_nodes.len() * std::mem::size_of::<RoarPhraseBoostNodeWire>();
        for (i, rn) in raw_nodes.iter().enumerate() {
            let off = nodes_off + i * std::mem::size_of::<RoarPhraseBoostNodeWire>();
            let wn = unsafe { std::ptr::read_unaligned(wire.as_ptr().add(off).cast::<RoarPhraseBoostNodeWire>()) };
            assert_eq!(wn.fail as u32, rn.fail);
            assert_eq!(wn.child_off as u32, rn.child_off);
            assert_eq!(wn.child_len as u32, rn.child_len);
            assert_eq!(wn.earned.to_bits(), rn.earned.to_bits());
            assert_eq!(wn.locked.to_bits(), rn.locked.to_bits());
        }
        for (i, re) in raw_edges.iter().enumerate() {
            let off = edges_off + i * std::mem::size_of::<RoarPhraseBoostEdgeWire>();
            let we = unsafe { std::ptr::read_unaligned(wire.as_ptr().add(off).cast::<RoarPhraseBoostEdgeWire>()) };
            assert_eq!(we.token, re.token);
            assert_eq!(we.target, re.target);
        }
    }
}
