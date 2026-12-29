//! Streaming weight packer for Parakeet FastConformer encoder on Hexagon DSP.
//! Repacks `Q8_0` and `F16` (e.g. `conv.pointwise{1,2}.weight`) into 128 B-aligned planar SoA `Q8_0`,
//! folds eval-mode BatchNorm1d into affine `(alpha, beta)`, and computes deterministic session slabs.

use roar_core::gguf::quant::{
    bf16_to_f32, dequantize_q8_0, f16_to_f32, f32_to_f16, Q8_0_BLOCK_BYTES, Q8_0_BLOCK_ELEMS,
};
use roar_core::gguf::{GgmlType, GgufFile};
use roar_core::{RoarError, RoarResult};
use roar_cpu::parakeet::weights::{ConvNormType, HParams, NORM_EPS};

use crate::fastrpc::{DspSlab, DspTransport};
use crate::pack::{align_up, fold_conv_bn, repack_q8_0_to_soa, ALIGN_128, MAX_SLAB_BYTES, PAGE_4K};
use crate::wire::{
    RoarMatDesc, RoarParakeetModelDesc, RoarVecDesc, ROAR_DSP_MAX_PARAKEET_LAYERS,
    ROAR_DSP_MAX_SLABS, ROAR_DTYPE_F32, ROAR_DTYPE_Q8_0, ROAR_PARAKEET_FLAG_CONV_NORM_LN,
    ROAR_PARAKEET_FLAG_KESTREL_MASKING, ROAR_PARAKEET_FLAG_MASK_AFTER_POINTWISE,
    ROAR_PARAKEET_FLAG_XSCALING,
};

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

/// Converts interleaved IEEE `F16` weights `[rows, cols]` (row-major) into 128 B-aligned
/// planar SoA `Q8_0` (`qs[rows, row_stride]` i8 + `sc[rows, sc_stride]` u16 f16).
pub fn repack_f16_to_q8_0_soa(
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
            "parakeet hexagon: F16->Q8_0 cols={cols} not divisible by 32"
        )));
    }
    let n_blocks = cols / Q8_0_BLOCK_ELEMS;
    let sc_bytes = n_blocks * 2;
    if row_stride < cols || !row_stride.is_multiple_of(ALIGN_128) {
        return Err(RoarError::invalid_arg("parakeet hexagon: invalid Q8_0 row_stride"));
    }
    if sc_stride < sc_bytes || !sc_stride.is_multiple_of(ALIGN_128) {
        return Err(RoarError::invalid_arg("parakeet hexagon: invalid Q8_0 sc_stride"));
    }
    let need_src = rows
        .checked_mul(cols)
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| RoarError::bad_file("parakeet hexagon: F16 src size overflow"))?;
    if src.len() < need_src {
        return Err(RoarError::bad_file("parakeet hexagon: F16 src buffer truncated"));
    }
    if qs_dst.len() < rows * row_stride || sc_dst.len() < rows * sc_stride {
        return Err(RoarError::invalid_arg("parakeet hexagon: SoA dst buffer too short"));
    }

    let mut blk_f32 = [0.0f32; Q8_0_BLOCK_ELEMS];
    for r in 0..rows {
        let srow = &src[r * cols * 2..(r + 1) * cols * 2];
        let qrow = &mut qs_dst[r * row_stride..(r + 1) * row_stride];
        let scrow = &mut sc_dst[r * sc_stride..(r + 1) * sc_stride];
        for b in 0..n_blocks {
            let mut amax = 0.0f32;
            let c0 = b * Q8_0_BLOCK_ELEMS;
            for i in 0..Q8_0_BLOCK_ELEMS {
                let off = (c0 + i) * 2;
                let v = f16_to_f32(u16::from_le_bytes([srow[off], srow[off + 1]]));
                blk_f32[i] = v;
                let a = v.abs();
                if a > amax {
                    amax = a;
                }
            }
            let sc_f32 = amax / 127.0f32;
            let sc_bits = f32_to_f16(sc_f32);
            let sc_eff = f16_to_f32(sc_bits);
            let inv = if sc_eff > 0.0f32 { 1.0f32 / sc_eff } else { 0.0f32 };
            scrow[b * 2..b * 2 + 2].copy_from_slice(&sc_bits.to_le_bytes());
            for (i, &v) in blk_f32.iter().enumerate() {
                let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
                qrow[c0 + i] = q as u8;
            }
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

/// Computes maximum encoder frames for one Parakeet chunk (with slack for padding/rounding).
pub fn max_parakeet_enc_frames(hp: &HParams) -> usize {
    let max_s = if hp.has_vad_head {
        f64::from(hp.seg_max_segment_seconds).max(30.0)
    } else {
        35.0
    };
    let max_samples = (max_s * hp.fe_sample_rate as f64).round_ties_even() as usize;
    let max_mel = max_samples / hp.fe_hop_length + 1;
    let s1 = HParams::subsampling_stage_out(max_mel);
    let s2 = HParams::subsampling_stage_out(s1);
    let s3 = HParams::subsampling_stage_out(s2);
    align_up(s3 + 4, 32)
}

#[inline]
fn subsample_stage(len: usize) -> usize {
    if len == 0 {
        0
    } else {
        (len - 1) / 2 + 1
    }
}

/// Matches `roar_parakeet_session_layout` in `engine/dsp/roar_dsp/roar_parakeet_enc.inc`.
pub fn compute_parakeet_session_slab_bytes(
    hp: &HParams,
    max_enc_frames: usize,
    max_mel_frames: usize,
) -> usize {
    let max_enc = max_enc_frames.max(1);
    let mut mpl = 2 * max_enc - 1;
    if hp.enc_att_context_left >= 0 && hp.enc_att_context_right >= 0 {
        let local_len = (hp.enc_att_context_left as usize) + (hp.enc_att_context_right as usize) + 1;
        if local_len > mpl {
            mpl = local_len;
        }
    }
    let d = hp.enc_d_model;
    let d_ff = hp.enc_d_ff;
    let f0 = subsample_stage(hp.fe_num_mels);
    let f_final = subsample_stage(subsample_stage(f0));
    let flat_dim = hp.enc_subsampling_channels * f_final;
    let t0_tile = 8 * 4 + 8;
    let mut stem_plane_elems = hp.enc_subsampling_channels * t0_tile * f0;
    let mel_t_elems = max_mel_frames.max(144) * (hp.fe_num_mels + 4);
    if mel_t_elems > stem_plane_elems && f0 != 64 {
        stem_plane_elems = mel_t_elems;
    }

    let mut total = 0usize;
    let mut add = |bytes: usize| {
        total += align_up(bytes, ALIGN_128);
    };

    // x, h, ff_out, q, k, v, attn_out, conv_glu, conv_dw (9 buffers of [max_enc, d])
    for _ in 0..9 {
        add(max_enc * d * 4);
    }
    add(max_enc * d_ff * 4); // ff_mid
    add(mpl * d * 4); // pos_emb
    add(mpl * d * 4); // p_proj
    add(max_enc * 2 * d * 4); // conv_pw1
    add(max_enc * flat_dim * 4); // stem_flat
    add(stem_plane_elems * 4); // stem_a
    add(stem_plane_elems * 4); // stem_b

    align_up(total + 1024 * 1024, PAGE_4K)
}

/// Packed encoder weight slabs + validated wire descriptor.
pub struct PackedParakeetWeights {
    pub slabs: Vec<Box<dyn DspSlab>>,
    pub desc: RoarParakeetModelDesc,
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
                "parakeet hexagon: tensor ({aligned} bytes) exceeds MAX_SLAB_BYTES"
            )));
        }
        let last_idx = self.slab_sizes.len() - 1;
        if self.slab_sizes[last_idx] + aligned <= MAX_SLAB_BYTES {
            let off = self.slab_sizes[last_idx];
            self.slab_sizes[last_idx] += aligned;
            let off_u32 = u32::try_from(off)
                .map_err(|_| RoarError::bad_file("parakeet hexagon: slab offset overflows u32"))?;
            return Ok((last_idx as u32, off_u32));
        }
        if self.slab_sizes.len() >= ROAR_DSP_MAX_SLABS {
            return Err(RoarError::bad_file(format!(
                "parakeet hexagon: model requires more than {ROAR_DSP_MAX_SLABS} slabs"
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

    fn plan_mat(
        &mut self,
        file: &GgufFile,
        name: &str,
        expected_k: usize,
        expected_n: usize,
    ) -> RoarResult<RoarMatDesc> {
        let info = file
            .tensor_info(name)
            .ok_or_else(|| RoarError::bad_file(format!("parakeet: missing tensor '{name}'")))?;
        let (k, n) = match info.dims.as_slice() {
            [dk, dn] => (*dk as usize, *dn as usize),
            [1, dk, dn] => (*dk as usize, *dn as usize),
            other => {
                return Err(RoarError::bad_file(format!(
                    "parakeet: tensor '{name}' unexpected shape {other:?}"
                )));
            }
        };
        if k != expected_k || n != expected_n {
            return Err(RoarError::bad_file(format!(
                "parakeet: tensor '{name}' shape [{k}, {n}] != expected [{expected_k}, {expected_n}]"
            )));
        }

        let plan = match info.dtype {
            GgmlType::Q8_0 => {
                if !k.is_multiple_of(Q8_0_BLOCK_ELEMS) {
                    return Err(RoarError::bad_file(format!(
                        "parakeet: Q8_0 tensor '{name}' k={k} not divisible by 32"
                    )));
                }
                MatPlanKind::Q8 {
                    rows: n,
                    cols: k,
                    row_stride: align_up(k, ALIGN_128),
                    sc_stride: align_up((k / Q8_0_BLOCK_ELEMS) * 2, ALIGN_128),
                }
            }
            // Repack F16 pointwise Conv1d weights to Q8_0 planar SoA so they run on HMX!
            GgmlType::F16 if k.is_multiple_of(Q8_0_BLOCK_ELEMS) => MatPlanKind::Q8 {
                rows: n,
                cols: k,
                row_stride: align_up(k, ALIGN_128),
                sc_stride: align_up((k / Q8_0_BLOCK_ELEMS) * 2, ALIGN_128),
            },
            GgmlType::F32 | GgmlType::F16 | GgmlType::BF16 => MatPlanKind::F32 {
                rows: n,
                cols: k,
                row_stride: k * 4,
            },
            other => {
                return Err(RoarError::bad_file(format!(
                    "parakeet: unsupported dtype {other:?} for '{name}'"
                )));
            }
        };

        match plan {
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
                    .ok_or_else(|| RoarError::bad_file("parakeet hexagon: sc_off overflow"))?;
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

fn read_tensor_f32(file: &GgufFile, name: &str, expected_elems: usize) -> RoarResult<Vec<f32>> {
    let info = file
        .tensor_info(name)
        .ok_or_else(|| RoarError::bad_file(format!("parakeet: missing tensor '{name}'")))?;
    let elems = info.n_elements();
    if elems != expected_elems {
        return Err(RoarError::bad_file(format!(
            "parakeet: tensor '{name}' has {elems} elems, expected {expected_elems}"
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
                    "parakeet: bad Q8_0 byte size for '{name}'"
                )));
            }
            dequantize_q8_0(raw, &mut out)?;
        }
        other => {
            return Err(RoarError::bad_file(format!(
                "parakeet: unsupported dtype {other:?} for '{name}'"
            )));
        }
    }
    madvise_dontneed(raw);
    Ok(out)
}

fn write_f32_slice(
    slabs: &mut [Box<dyn DspSlab>],
    desc: &RoarVecDesc,
    data: &[f32],
) -> RoarResult<()> {
    if desc.len == 0 {
        return Ok(());
    }
    if data.len() != desc.len as usize {
        return Err(RoarError::invalid_arg("parakeet hexagon: vec len mismatch"));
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
) -> RoarResult<()> {
    if desc.len == 0 {
        return Ok(());
    }
    let data = read_tensor_f32(file, name, desc.len as usize)?;
    write_f32_slice(slabs, desc, &data)
}

fn write_opt_vec_from_gguf(
    file: &GgufFile,
    slabs: &mut [Box<dyn DspSlab>],
    desc: &RoarVecDesc,
    name: &str,
) -> RoarResult<()> {
    if desc.len == 0 {
        return Ok(());
    }
    write_vec_from_gguf(file, slabs, desc, name)
}

fn write_mat_from_gguf(
    file: &GgufFile,
    slabs: &mut [Box<dyn DspSlab>],
    desc: &RoarMatDesc,
    name: &str,
) -> RoarResult<()> {
    let info = file
        .tensor_info(name)
        .ok_or_else(|| RoarError::bad_file(format!("parakeet: missing tensor '{name}'")))?;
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
            match info.dtype {
                GgmlType::Q8_0 => {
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
                GgmlType::F16 => {
                    repack_f16_to_q8_0_soa(
                        raw,
                        rows,
                        cols,
                        &mut qs_region[..rows * rs],
                        &mut rest[..rows * ss],
                        rs,
                        ss,
                    )?;
                }
                other => {
                    return Err(RoarError::bad_file(format!(
                        "parakeet hexagon: unexpected dtype {other:?} for Q8_0 slab '{name}'"
                    )));
                }
            }
        }
        ROAR_DTYPE_F32 => {
            let n_elems = rows * cols;
            let dst = &mut slab[desc.qs_off as usize..desc.qs_off as usize + n_elems * 4];
            match info.dtype {
                GgmlType::F32 => dst.copy_from_slice(&raw[..n_elems * 4]),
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
                        "parakeet hexagon: unexpected dtype {other:?} for F32 slab '{name}'"
                    )));
                }
            }
        }
        other => {
            return Err(RoarError::bad_file(format!(
                "parakeet hexagon: unexpected packed mat dtype {other} for '{name}'"
            )));
        }
    }

    madvise_dontneed(raw);
    Ok(())
}

/// Validates and streams all Parakeet encoder weights into 128 B-aligned planar SoA slabs.
pub fn pack_parakeet_weights(
    file: &GgufFile,
    hp: &HParams,
    transport: &dyn DspTransport,
) -> RoarResult<PackedParakeetWeights> {
    if cfg!(not(target_endian = "little")) {
        return Err(RoarError::bad_file("parakeet hexagon: big-endian host unsupported"));
    }
    if hp.enc_n_layers == 0 || hp.enc_n_layers > ROAR_DSP_MAX_PARAKEET_LAYERS {
        return Err(RoarError::bad_file(format!(
            "parakeet hexagon: enc_n_layers={} out of range 1..={ROAR_DSP_MAX_PARAKEET_LAYERS}",
            hp.enc_n_layers
        )));
    }

    let d = hp.enc_d_model;
    let d_ff = hp.enc_d_ff;
    let sc = hp.enc_subsampling_channels;
    let k_conv = hp.enc_conv_kernel;
    let flat_in = sc * (hp.fe_num_mels / hp.enc_subsampling_factor);
    let max_enc = max_parakeet_enc_frames(hp);

    let mut flags = 0u32;
    if hp.enc_xscaling {
        flags |= ROAR_PARAKEET_FLAG_XSCALING;
    }
    if hp.kestrel_length_masking {
        flags |= ROAR_PARAKEET_FLAG_KESTREL_MASKING;
    }
    if hp.mask_after_pointwise {
        flags |= ROAR_PARAKEET_FLAG_MASK_AFTER_POINTWISE;
    }
    if hp.enc_conv_norm_type == ConvNormType::LayerNorm {
        flags |= ROAR_PARAKEET_FLAG_CONV_NORM_LN;
    }

    let mut planner = SlabPlanner::new();
    let mut desc = RoarParakeetModelDesc {
        enc_n_layers: hp.enc_n_layers as u32,
        enc_d_model: d as u32,
        enc_n_heads: hp.enc_n_heads as u32,
        enc_head_dim: hp.enc_head_dim as u32,
        enc_d_ff: d_ff as u32,
        enc_conv_kernel: k_conv as u32,
        sub_channels: sc as u32,
        n_mels: hp.fe_num_mels as u32,
        max_enc_frames: max_enc as u32,
        flags,
        att_context_left: hp.enc_att_context_left,
        att_context_right: hp.enc_att_context_right,
        conv_context_left: hp.enc_conv_context_left,
        conv_context_right: hp.enc_conv_context_right,
        norm_eps: NORM_EPS,
        ..RoarParakeetModelDesc::default()
    };

    // Pass 1: Plan layout
    desc.conv0_w = planner.plan_vec(sc * 9)?;
    desc.conv0_b = planner.plan_vec(sc)?;
    desc.conv2_w = planner.plan_vec(sc * 9)?;
    desc.conv2_b = planner.plan_vec(sc)?;
    desc.conv3_w = planner.plan_vec(sc * sc)?;
    desc.conv3_b = planner.plan_vec(sc)?;
    desc.conv5_w = planner.plan_vec(sc * 9)?;
    desc.conv5_b = planner.plan_vec(sc)?;
    desc.conv6_w = planner.plan_vec(sc * sc)?;
    desc.conv6_b = planner.plan_vec(sc)?;
    desc.pre_out_w = planner.plan_mat(file, "enc.pre_encode.out.weight", flat_in, d)?;
    desc.pre_out_b = planner.plan_vec(d)?;

    let has_opt = |name: &str| file.tensor_info(name).is_some();

    for i in 0..hp.enc_n_layers {
        let p = format!("enc.blocks.{i}.");
        let l = &mut desc.layers[i];

        l.norm_ff1_w = planner.plan_vec(d)?;
        l.norm_ff1_b = planner.plan_vec(d)?;
        l.norm_attn_w = planner.plan_vec(d)?;
        l.norm_attn_b = planner.plan_vec(d)?;
        l.norm_conv_w = planner.plan_vec(d)?;
        l.norm_conv_b = planner.plan_vec(d)?;
        l.norm_ff2_w = planner.plan_vec(d)?;
        l.norm_ff2_b = planner.plan_vec(d)?;
        l.norm_out_w = planner.plan_vec(d)?;
        l.norm_out_b = planner.plan_vec(d)?;

        l.ff1_lin1_w = planner.plan_mat(file, &format!("{p}ff1.linear1.weight"), d, d_ff)?;
        if hp.enc_use_bias || has_opt(&format!("{p}ff1.linear1.bias")) {
            l.ff1_lin1_b = planner.plan_vec(d_ff)?;
        }
        l.ff1_lin2_w = planner.plan_mat(file, &format!("{p}ff1.linear2.weight"), d_ff, d)?;
        if hp.enc_use_bias || has_opt(&format!("{p}ff1.linear2.bias")) {
            l.ff1_lin2_b = planner.plan_vec(d)?;
        }

        l.attn_q_w = planner.plan_mat(file, &format!("{p}attn.linear_q.weight"), d, d)?;
        if hp.enc_use_bias || has_opt(&format!("{p}attn.linear_q.bias")) {
            l.attn_q_b = planner.plan_vec(d)?;
        }
        l.attn_k_w = planner.plan_mat(file, &format!("{p}attn.linear_k.weight"), d, d)?;
        if hp.enc_use_bias || has_opt(&format!("{p}attn.linear_k.bias")) {
            l.attn_k_b = planner.plan_vec(d)?;
        }
        l.attn_v_w = planner.plan_mat(file, &format!("{p}attn.linear_v.weight"), d, d)?;
        if hp.enc_use_bias || has_opt(&format!("{p}attn.linear_v.bias")) {
            l.attn_v_b = planner.plan_vec(d)?;
        }
        l.attn_pos_w = planner.plan_mat(file, &format!("{p}attn.linear_pos.weight"), d, d)?;
        l.attn_out_w = planner.plan_mat(file, &format!("{p}attn.linear_out.weight"), d, d)?;
        if hp.enc_use_bias || has_opt(&format!("{p}attn.linear_out.bias")) {
            l.attn_out_b = planner.plan_vec(d)?;
        }
        l.pos_bias_u = planner.plan_vec(d)?;
        l.pos_bias_v = planner.plan_vec(d)?;

        l.conv_pw1_w = planner.plan_mat(file, &format!("{p}conv.pointwise1.weight"), d, 2 * d)?;
        if hp.enc_use_bias || has_opt(&format!("{p}conv.pointwise1.bias")) {
            l.conv_pw1_b = planner.plan_vec(2 * d)?;
        }
        l.conv_dw_w = planner.plan_vec(d * k_conv)?;
        if hp.enc_use_bias || has_opt(&format!("{p}conv.depthwise.bias")) {
            l.conv_dw_b = planner.plan_vec(d)?;
        }
        l.conv_norm_a = planner.plan_vec(d)?;
        l.conv_norm_b = planner.plan_vec(d)?;
        l.conv_pw2_w = planner.plan_mat(file, &format!("{p}conv.pointwise2.weight"), d, d)?;
        if hp.enc_use_bias || has_opt(&format!("{p}conv.pointwise2.bias")) {
            l.conv_pw2_b = planner.plan_vec(d)?;
        }

        l.ff2_lin1_w = planner.plan_mat(file, &format!("{p}ff2.linear1.weight"), d, d_ff)?;
        if hp.enc_use_bias || has_opt(&format!("{p}ff2.linear1.bias")) {
            l.ff2_lin1_b = planner.plan_vec(d_ff)?;
        }
        l.ff2_lin2_w = planner.plan_mat(file, &format!("{p}ff2.linear2.weight"), d_ff, d)?;
        if hp.enc_use_bias || has_opt(&format!("{p}ff2.linear2.bias")) {
            l.ff2_lin2_b = planner.plan_vec(d)?;
        }
    }

    // Allocate weight slabs
    let mut slabs: Vec<Box<dyn DspSlab>> = Vec::with_capacity(planner.slab_sizes.len());
    for (idx, &sz) in planner.slab_sizes.iter().enumerate() {
        let slab = transport.alloc_slab(sz)?;
        let va = slab.dsp_va();
        if va == 0 {
            return Err(RoarError::backend("parakeet hexagon: null DSP VA for weight slab"));
        }
        desc.slab_va[idx] = va;
        slabs.push(slab);
    }
    desc.n_slabs = slabs.len() as u32;

    // Pass 2: Populate slabs
    write_vec_from_gguf(file, &mut slabs, &desc.conv0_w, "enc.pre_encode.conv.0.weight")?;
    write_vec_from_gguf(file, &mut slabs, &desc.conv0_b, "enc.pre_encode.conv.0.bias")?;
    write_vec_from_gguf(file, &mut slabs, &desc.conv2_w, "enc.pre_encode.conv.2.weight")?;
    write_vec_from_gguf(file, &mut slabs, &desc.conv2_b, "enc.pre_encode.conv.2.bias")?;
    write_vec_from_gguf(file, &mut slabs, &desc.conv3_w, "enc.pre_encode.conv.3.weight")?;
    write_vec_from_gguf(file, &mut slabs, &desc.conv3_b, "enc.pre_encode.conv.3.bias")?;
    write_vec_from_gguf(file, &mut slabs, &desc.conv5_w, "enc.pre_encode.conv.5.weight")?;
    write_vec_from_gguf(file, &mut slabs, &desc.conv5_b, "enc.pre_encode.conv.5.bias")?;
    write_vec_from_gguf(file, &mut slabs, &desc.conv6_w, "enc.pre_encode.conv.6.weight")?;
    write_vec_from_gguf(file, &mut slabs, &desc.conv6_b, "enc.pre_encode.conv.6.bias")?;
    write_mat_from_gguf(file, &mut slabs, &desc.pre_out_w, "enc.pre_encode.out.weight")?;
    write_vec_from_gguf(file, &mut slabs, &desc.pre_out_b, "enc.pre_encode.out.bias")?;

    for i in 0..hp.enc_n_layers {
        let p = format!("enc.blocks.{i}.");
        let l = &desc.layers[i];

        write_vec_from_gguf(file, &mut slabs, &l.norm_ff1_w, &format!("{p}norm_ff1.weight"))?;
        write_vec_from_gguf(file, &mut slabs, &l.norm_ff1_b, &format!("{p}norm_ff1.bias"))?;
        write_vec_from_gguf(file, &mut slabs, &l.norm_attn_w, &format!("{p}norm_attn.weight"))?;
        write_vec_from_gguf(file, &mut slabs, &l.norm_attn_b, &format!("{p}norm_attn.bias"))?;
        write_vec_from_gguf(file, &mut slabs, &l.norm_conv_w, &format!("{p}norm_conv.weight"))?;
        write_vec_from_gguf(file, &mut slabs, &l.norm_conv_b, &format!("{p}norm_conv.bias"))?;
        write_vec_from_gguf(file, &mut slabs, &l.norm_ff2_w, &format!("{p}norm_ff2.weight"))?;
        write_vec_from_gguf(file, &mut slabs, &l.norm_ff2_b, &format!("{p}norm_ff2.bias"))?;
        write_vec_from_gguf(file, &mut slabs, &l.norm_out_w, &format!("{p}norm_out.weight"))?;
        write_vec_from_gguf(file, &mut slabs, &l.norm_out_b, &format!("{p}norm_out.bias"))?;

        write_mat_from_gguf(file, &mut slabs, &l.ff1_lin1_w, &format!("{p}ff1.linear1.weight"))?;
        write_opt_vec_from_gguf(file, &mut slabs, &l.ff1_lin1_b, &format!("{p}ff1.linear1.bias"))?;
        write_mat_from_gguf(file, &mut slabs, &l.ff1_lin2_w, &format!("{p}ff1.linear2.weight"))?;
        write_opt_vec_from_gguf(file, &mut slabs, &l.ff1_lin2_b, &format!("{p}ff1.linear2.bias"))?;

        write_mat_from_gguf(file, &mut slabs, &l.attn_q_w, &format!("{p}attn.linear_q.weight"))?;
        write_opt_vec_from_gguf(file, &mut slabs, &l.attn_q_b, &format!("{p}attn.linear_q.bias"))?;
        write_mat_from_gguf(file, &mut slabs, &l.attn_k_w, &format!("{p}attn.linear_k.weight"))?;
        write_opt_vec_from_gguf(file, &mut slabs, &l.attn_k_b, &format!("{p}attn.linear_k.bias"))?;
        write_mat_from_gguf(file, &mut slabs, &l.attn_v_w, &format!("{p}attn.linear_v.weight"))?;
        write_opt_vec_from_gguf(file, &mut slabs, &l.attn_v_b, &format!("{p}attn.linear_v.bias"))?;
        write_mat_from_gguf(file, &mut slabs, &l.attn_pos_w, &format!("{p}attn.linear_pos.weight"))?;
        write_mat_from_gguf(file, &mut slabs, &l.attn_out_w, &format!("{p}attn.linear_out.weight"))?;
        write_opt_vec_from_gguf(file, &mut slabs, &l.attn_out_b, &format!("{p}attn.linear_out.bias"))?;
        write_vec_from_gguf(file, &mut slabs, &l.pos_bias_u, &format!("{p}attn.pos_bias_u"))?;
        write_vec_from_gguf(file, &mut slabs, &l.pos_bias_v, &format!("{p}attn.pos_bias_v"))?;

        write_mat_from_gguf(file, &mut slabs, &l.conv_pw1_w, &format!("{p}conv.pointwise1.weight"))?;
        write_opt_vec_from_gguf(file, &mut slabs, &l.conv_pw1_b, &format!("{p}conv.pointwise1.bias"))?;
        write_vec_from_gguf(file, &mut slabs, &l.conv_dw_w, &format!("{p}conv.depthwise.weight"))?;
        write_opt_vec_from_gguf(file, &mut slabs, &l.conv_dw_b, &format!("{p}conv.depthwise.bias"))?;

        if hp.enc_conv_norm_type == ConvNormType::BatchNorm {
            let bn_w = read_tensor_f32(file, &format!("{p}conv.bn.weight"), d)?;
            let bn_b = read_tensor_f32(file, &format!("{p}conv.bn.bias"), d)?;
            let rm = read_tensor_f32(file, &format!("{p}conv.bn.running_mean"), d)?;
            let rv = read_tensor_f32(file, &format!("{p}conv.bn.running_var"), d)?;
            let (alpha, beta) = fold_conv_bn(&bn_w, &bn_b, &rm, &rv, NORM_EPS)?;
            write_f32_slice(&mut slabs, &l.conv_norm_a, &alpha)?;
            write_f32_slice(&mut slabs, &l.conv_norm_b, &beta)?;
        } else {
            write_vec_from_gguf(file, &mut slabs, &l.conv_norm_a, &format!("{p}conv.bn.weight"))?;
            write_vec_from_gguf(file, &mut slabs, &l.conv_norm_b, &format!("{p}conv.bn.bias"))?;
        }

        write_mat_from_gguf(file, &mut slabs, &l.conv_pw2_w, &format!("{p}conv.pointwise2.weight"))?;
        write_opt_vec_from_gguf(file, &mut slabs, &l.conv_pw2_b, &format!("{p}conv.pointwise2.bias"))?;

        write_mat_from_gguf(file, &mut slabs, &l.ff2_lin1_w, &format!("{p}ff2.linear1.weight"))?;
        write_opt_vec_from_gguf(file, &mut slabs, &l.ff2_lin1_b, &format!("{p}ff2.linear1.bias"))?;
        write_mat_from_gguf(file, &mut slabs, &l.ff2_lin2_w, &format!("{p}ff2.linear2.weight"))?;
        write_opt_vec_from_gguf(file, &mut slabs, &l.ff2_lin2_b, &format!("{p}ff2.linear2.bias"))?;
    }

    Ok(PackedParakeetWeights { slabs, desc })
}
