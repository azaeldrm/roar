use roar_core::gguf::quant::{
    bf16_to_f32, dequantize_q8_0, f16_to_f32, Q8_0_BLOCK_BYTES, Q8_0_BLOCK_ELEMS,
};
use roar_core::gguf::{GgmlType, GgufFile, GgufMeta};
use roar_core::{RoarError, RoarResult};

use crate::kernels::{self, QuantizedMatrix};
use crate::pool::CpuPool;

/// Standard NeMo LayerNorm & BatchNorm epsilon (`conformer.h:28`).
pub const NORM_EPS: f32 = 1e-5;

/// Parakeet decoder head variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeadKind {
    Tdt,
    Rnnt,
    Ctc,
}

/// Self-attention context style.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttContextStyle {
    Regular,
    ChunkedLimited,
    ChunkedLimitedWithRc,
}

/// Conv-module normalization type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConvNormType {
    BatchNorm,
    LayerNorm,
}

/// Long-form local attention window (`weights.h:54`).
pub const LONGFORM_ATT_CONTEXT: i32 = 256;

/// Hyperparameters parsed from `stt.parakeet.*` and `stt.frontend.*`.
#[derive(Debug, Clone)]
pub struct HParams {
    pub head_kind: HeadKind,

    // Encoder
    pub enc_n_layers: usize,
    pub enc_d_model: usize,
    pub enc_n_heads: usize,
    pub enc_head_dim: usize,
    pub enc_d_ff: usize,
    pub enc_conv_kernel: usize,
    pub enc_subsampling_factor: usize,
    pub enc_subsampling_channels: usize,
    pub enc_pos_emb_max_len: usize,
    pub enc_use_bias: bool,
    pub enc_xscaling: bool,
    pub enc_att_context_left: i32,
    pub enc_att_context_right: i32,
    pub enc_att_context_style: AttContextStyle,
    pub enc_conv_context_left: i32,
    pub enc_conv_context_right: i32,
    pub enc_conv_norm_type: ConvNormType,
    pub kestrel_length_masking: bool,
    pub mask_after_pointwise: bool,

    // Predictor
    pub pred_hidden: usize,
    pub pred_n_layers: usize,
    pub pred_vocab: usize, // vocab_size + 1 (includes blank/start row)

    // Joint
    pub joint_hidden: usize,
    pub joint_num_extra_outputs: usize,
    pub joint_activation: String,

    // TDT
    pub tdt_durations: Vec<i32>,
    pub tdt_max_symbols: i32,
    pub tdt_global_symbol_budget: bool,

    // VAD + long-form segmenter
    pub has_vad_head: bool,
    pub vad_hidden: usize,
    pub vad_context_kernel: usize,
    pub vad_speech_threshold: f32,
    pub vad_min_speech_seconds: f32,
    pub vad_min_gap_seconds: f32,
    pub seg_max_segment_seconds: f32,
    pub seg_min_segment_seconds: f32,
    pub seg_min_pause_seconds: f32,
    pub seg_scan_block_seconds: f32,

    // Frontend
    pub fe_num_mels: usize,
    pub fe_sample_rate: usize,
    pub fe_n_fft: usize,
    pub fe_win_length: usize,
    pub fe_hop_length: usize,

    // Capabilities / metadata
    pub languages: Vec<String>,
    pub supports_lang_detect: bool,
}

impl HParams {
    #[inline]
    pub fn joint_n_classes(&self) -> usize {
        self.pred_vocab + self.joint_num_extra_outputs
    }

    #[inline]
    pub fn blank_id(&self) -> usize {
        self.pred_vocab - 1
    }

    #[inline]
    pub fn subsampling_stage_out(input_frames: usize) -> usize {
        if input_frames == 0 {
            0
        } else {
            (input_frames - 1) / 2 + 1
        }
    }

    /// Valid length of each pre_encode stage:
    /// `[0]` = mel frames (`n_samples / hop` under kestrel masking),
    /// `[1..=3]` = after each stride-2, k=3, p=1 conv.
    pub fn pre_encode_stage_lengths(&self, n_samples: usize, mel_frames: usize) -> [usize; 4] {
        let mut len = [0usize; 4];
        len[0] = if self.kestrel_length_masking {
            n_samples / self.fe_hop_length
        } else {
            mel_frames
        };
        for d in 1..4 {
            len[d] = Self::subsampling_stage_out(len[d - 1]);
        }
        len
    }
}

fn read_pos_usize(file: &GgufFile, key: &str) -> RoarResult<usize> {
    let v = file.kv_i32(key)?;
    if v <= 0 {
        return Err(RoarError::bad_file(format!(
            "parakeet: expected positive integer for '{key}', got {v}"
        )));
    }
    Ok(v as usize)
}

fn kv_i32_or(file: &GgufFile, key: &str, default: i32) -> RoarResult<i32> {
    if file.has_kv(key) {
        file.kv_i32(key)
    } else {
        Ok(default)
    }
}

fn kv_bool_or(file: &GgufFile, key: &str, default: bool) -> RoarResult<bool> {
    if file.has_kv(key) {
        file.kv_bool(key)
    } else {
        Ok(default)
    }
}

fn kv_str_or<'a>(file: &'a GgufFile, key: &str, default: &'a str) -> RoarResult<&'a str> {
    if file.has_kv(key) {
        file.kv_str(key)
    } else {
        Ok(default)
    }
}

pub fn read_hparams(file: &GgufFile) -> RoarResult<HParams> {
    let arch = file.kv_str("general.architecture")?;
    if arch != "parakeet" {
        return Err(RoarError::bad_file(format!(
            "parakeet: expected architecture 'parakeet', got '{arch}'"
        )));
    }

    let enc_n_layers = read_pos_usize(file, "stt.parakeet.encoder.n_layers")?;
    let enc_d_model = read_pos_usize(file, "stt.parakeet.encoder.d_model")?;
    let enc_n_heads = read_pos_usize(file, "stt.parakeet.encoder.n_heads")?;
    let enc_d_ff = read_pos_usize(file, "stt.parakeet.encoder.d_ff")?;
    let enc_conv_kernel = read_pos_usize(file, "stt.parakeet.encoder.conv_kernel")?;
    let enc_subsampling_factor = read_pos_usize(file, "stt.parakeet.encoder.subsampling_factor")?;
    let enc_subsampling_channels =
        read_pos_usize(file, "stt.parakeet.encoder.subsampling_channels")?;
    let enc_pos_emb_max_len = read_pos_usize(file, "stt.parakeet.encoder.pos_emb_max_len")?;

    if enc_subsampling_factor != 8 {
        return Err(RoarError::bad_file(format!(
            "parakeet: unsupported subsampling_factor {enc_subsampling_factor} (only 8 supported)"
        )));
    }
    if !enc_d_model.is_multiple_of(enc_n_heads) {
        return Err(RoarError::bad_file(format!(
            "parakeet: d_model ({enc_d_model}) not divisible by n_heads ({enc_n_heads})"
        )));
    }
    let enc_head_dim = enc_d_model / enc_n_heads;

    let enc_use_bias = kv_bool_or(file, "stt.parakeet.encoder.use_bias", false)?;
    let enc_xscaling = kv_bool_or(file, "stt.parakeet.encoder.xscaling", false)?;
    let mut enc_att_context_left = kv_i32_or(file, "stt.parakeet.encoder.att_context_left", -1)?;
    let mut enc_att_context_right = kv_i32_or(file, "stt.parakeet.encoder.att_context_right", -1)?;

    let enc_att_context_style =
        match kv_str_or(file, "stt.parakeet.encoder.att_context_style", "regular")? {
            "regular" => AttContextStyle::Regular,
            "chunked_limited" => AttContextStyle::ChunkedLimited,
            "chunked_limited_with_rc" => AttContextStyle::ChunkedLimitedWithRc,
            other => {
                return Err(RoarError::bad_file(format!(
                    "parakeet: unsupported att_context_style '{other}'"
                )));
            }
        };

    let enc_conv_context_left = kv_i32_or(file, "stt.parakeet.encoder.conv_context_left", -1)?;
    let enc_conv_context_right = kv_i32_or(file, "stt.parakeet.encoder.conv_context_right", -1)?;
    let enc_conv_norm_type =
        match kv_str_or(file, "stt.parakeet.encoder.conv_norm_type", "batch_norm")? {
            "batch_norm" => ConvNormType::BatchNorm,
            "layer_norm" => ConvNormType::LayerNorm,
            other => {
                return Err(RoarError::bad_file(format!(
                    "parakeet: unsupported conv_norm_type '{other}'"
                )));
            }
        };

    let masking = kv_str_or(file, "stt.parakeet.encoder.length_masking", "none")?;
    let (kestrel_length_masking, mask_after_pointwise) = match masking {
        "none" => (false, false),
        "kestrel" => (true, false),
        "transformers" => (true, true),
        other => {
            return Err(RoarError::bad_file(format!(
                "parakeet: unsupported length_masking '{other}'"
            )));
        }
    };

    // Match parakeet/weights.cpp:543-552: non-kestrel full-attention Regular
    // checkpoints default to local attention [256, 256] (full attention for <= 257 frames).
    if enc_att_context_style == AttContextStyle::Regular
        && enc_att_context_left < 0
        && enc_att_context_right < 0
        && !kestrel_length_masking
    {
        enc_att_context_left = LONGFORM_ATT_CONTEXT;
        enc_att_context_right = LONGFORM_ATT_CONTEXT;
    }

    let head_kind = match kv_str_or(file, "stt.parakeet.head_kind", "tdt")? {
        "tdt" => HeadKind::Tdt,
        "rnnt" => HeadKind::Rnnt,
        "ctc" => HeadKind::Ctc,
        other => {
            return Err(RoarError::bad_file(format!(
                "parakeet: unsupported head_kind '{other}'"
            )));
        }
    };
    if head_kind != HeadKind::Tdt {
        return Err(RoarError::bad_file(
            "parakeet: only head_kind='tdt' is supported by this CPU oracle",
        ));
    }

    let pred_hidden = read_pos_usize(file, "stt.parakeet.predictor.hidden")?;
    let pred_n_layers = read_pos_usize(file, "stt.parakeet.predictor.n_layers")?;
    let pred_vocab = read_pos_usize(file, "stt.parakeet.predictor.vocab")?;
    if pred_vocab <= 1 {
        return Err(RoarError::bad_file(
            "parakeet: predictor.vocab must be > 1",
        ));
    }

    let joint_hidden = read_pos_usize(file, "stt.parakeet.joint.hidden")?;
    let joint_num_extra_outputs = file.kv_i32("stt.parakeet.joint.num_extra_outputs")?;
    if joint_num_extra_outputs <= 0 {
        return Err(RoarError::bad_file(
            "parakeet: joint.num_extra_outputs must be positive for TDT",
        ));
    }
    let joint_num_extra_outputs = joint_num_extra_outputs as usize;
    let joint_activation = file.kv_str("stt.parakeet.joint.activation")?.to_string();
    if !matches!(joint_activation.as_str(), "relu" | "sigmoid" | "tanh") {
        return Err(RoarError::bad_file(format!(
            "parakeet: unsupported joint activation '{joint_activation}'"
        )));
    }

    let tdt_durations = file.kv_i32_array("stt.parakeet.tdt.durations")?;
    if tdt_durations.len() != joint_num_extra_outputs {
        return Err(RoarError::bad_file(format!(
            "parakeet: tdt.durations len ({}) != joint.num_extra_outputs ({joint_num_extra_outputs})",
            tdt_durations.len()
        )));
    }
    if tdt_durations.iter().any(|&d| d < 0) {
        return Err(RoarError::bad_file(
            "parakeet: tdt.durations contains negative value",
        ));
    }
    let tdt_max_symbols = kv_i32_or(file, "stt.parakeet.tdt.max_symbols", 10)?;
    if tdt_max_symbols < 0 {
        return Err(RoarError::bad_file(
            "parakeet: tdt.max_symbols must be >= 0",
        ));
    }
    let tdt_global_symbol_budget =
        match kv_str_or(file, "stt.parakeet.tdt.symbol_budget", "per_frame")? {
            "per_frame" => false,
            "global" => true,
            other => {
                return Err(RoarError::bad_file(format!(
                    "parakeet: unsupported tdt.symbol_budget '{other}'"
                )));
            }
        };

    // Optional VAD head + long-form segmenter
    let has_vad_head = file.has_kv("stt.parakeet.vad.hidden");
    let (
        vad_hidden,
        vad_context_kernel,
        vad_speech_threshold,
        vad_min_speech_seconds,
        vad_min_gap_seconds,
        seg_max_segment_seconds,
        seg_min_segment_seconds,
        seg_min_pause_seconds,
        seg_scan_block_seconds,
    ) = if has_vad_head {
        let vh = read_pos_usize(file, "stt.parakeet.vad.hidden")?;
        let vk = read_pos_usize(file, "stt.parakeet.vad.context_kernel")?;
        let act = file.kv_str("stt.parakeet.vad.activation")?;
        if act != "silu" || vk.is_multiple_of(2) {
            return Err(RoarError::bad_file(format!(
                "parakeet: unsupported vad config (activation='{act}', kernel={vk})"
            )));
        }
        (
            vh,
            vk,
            file.kv_f32("stt.parakeet.vad.speech_threshold")?,
            file.kv_f32("stt.parakeet.vad.min_speech_seconds")?,
            file.kv_f32("stt.parakeet.vad.min_gap_seconds")?,
            file.kv_f32("stt.parakeet.segmenter.max_segment_seconds")?,
            file.kv_f32("stt.parakeet.segmenter.min_segment_seconds")?,
            file.kv_f32("stt.parakeet.segmenter.min_pause_seconds")?,
            file.kv_f32("stt.parakeet.segmenter.scan_block_seconds")?,
        )
    } else {
        (0, 0, 0.5, 0.1, 0.1, 30.0, 1.0, 0.2, 120.0)
    };

    let fe_num_mels = read_pos_usize(file, "stt.frontend.num_mels")?;
    if !fe_num_mels.is_multiple_of(enc_subsampling_factor) {
        return Err(RoarError::bad_file(format!(
            "parakeet: n_mels ({fe_num_mels}) not divisible by subsampling_factor ({enc_subsampling_factor})"
        )));
    }
    let fe_sample_rate = read_pos_usize(file, "stt.frontend.sample_rate")?;
    let fe_n_fft = read_pos_usize(file, "stt.frontend.n_fft")?;
    let fe_win_length = read_pos_usize(file, "stt.frontend.win_length")?;
    let fe_hop_length = read_pos_usize(file, "stt.frontend.hop_length")?;

    let languages = if file.has_kv("general.languages") {
        file.kv_str_array("general.languages")?.to_vec()
    } else {
        Vec::new()
    };
    let supports_lang_detect = kv_bool_or(file, "stt.capability.lang_detect", false)?;

    Ok(HParams {
        head_kind,
        enc_n_layers,
        enc_d_model,
        enc_n_heads,
        enc_head_dim,
        enc_d_ff,
        enc_conv_kernel,
        enc_subsampling_factor,
        enc_subsampling_channels,
        enc_pos_emb_max_len,
        enc_use_bias,
        enc_xscaling,
        enc_att_context_left,
        enc_att_context_right,
        enc_att_context_style,
        enc_conv_context_left,
        enc_conv_context_right,
        enc_conv_norm_type,
        kestrel_length_masking,
        mask_after_pointwise,
        pred_hidden,
        pred_n_layers,
        pred_vocab,
        joint_hidden,
        joint_num_extra_outputs,
        joint_activation,
        tdt_durations,
        tdt_max_symbols,
        tdt_global_symbol_budget,
        has_vad_head,
        vad_hidden,
        vad_context_kernel,
        vad_speech_threshold,
        vad_min_speech_seconds,
        vad_min_gap_seconds,
        seg_max_segment_seconds,
        seg_min_segment_seconds,
        seg_min_pause_seconds,
        seg_scan_block_seconds,
        fe_num_mels,
        fe_sample_rate,
        fe_n_fft,
        fe_win_length,
        fe_hop_length,
        languages,
        supports_lang_detect,
    })
}

// ============================================================================
// Fast F16 linear (AVX2+FMA+F16C tiled kernel with scalar fallback)
// ============================================================================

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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn linear_f16_avx2_tile(
    x_ptr: *const f32,
    w_ptr: *const u16,
    bias: Option<*const f32>,
    m: usize,
    k: usize,
    n: usize,
    n0: usize,
    n_end: usize,
    out_ptr: *mut f32,
) {
    use std::arch::x86_64::*;
    let k8 = k & !7;

    let mut ni = n0;
    while ni + 4 <= n_end {
        let w0 = unsafe { w_ptr.add(ni * k) };
        let w1 = unsafe { w0.add(k) };
        let w2 = unsafe { w1.add(k) };
        let w3 = unsafe { w2.add(k) };
        let b0 = bias.map_or(0.0, |bp| unsafe { *bp.add(ni) });
        let b1 = bias.map_or(0.0, |bp| unsafe { *bp.add(ni + 1) });
        let b2 = bias.map_or(0.0, |bp| unsafe { *bp.add(ni + 2) });
        let b3 = bias.map_or(0.0, |bp| unsafe { *bp.add(ni + 3) });

        let mut mi = 0usize;
        while mi + 2 <= m {
            let x0 = unsafe { x_ptr.add(mi * k) };
            let x1 = unsafe { x0.add(k) };

            let mut a00 = _mm256_setzero_ps();
            let mut a01 = _mm256_setzero_ps();
            let mut a02 = _mm256_setzero_ps();
            let mut a03 = _mm256_setzero_ps();
            let mut a10 = _mm256_setzero_ps();
            let mut a11 = _mm256_setzero_ps();
            let mut a12 = _mm256_setzero_ps();
            let mut a13 = _mm256_setzero_ps();

            let mut ki = 0usize;
            while ki < k8 {
                let xv0 = unsafe { _mm256_loadu_ps(x0.add(ki)) };
                let xv1 = unsafe { _mm256_loadu_ps(x1.add(ki)) };

                let wv0 =
                    unsafe { _mm256_cvtph_ps(_mm_loadu_si128(w0.add(ki).cast::<__m128i>())) };
                let wv1 =
                    unsafe { _mm256_cvtph_ps(_mm_loadu_si128(w1.add(ki).cast::<__m128i>())) };
                let wv2 =
                    unsafe { _mm256_cvtph_ps(_mm_loadu_si128(w2.add(ki).cast::<__m128i>())) };
                let wv3 =
                    unsafe { _mm256_cvtph_ps(_mm_loadu_si128(w3.add(ki).cast::<__m128i>())) };

                a00 = _mm256_fmadd_ps(xv0, wv0, a00);
                a01 = _mm256_fmadd_ps(xv0, wv1, a01);
                a02 = _mm256_fmadd_ps(xv0, wv2, a02);
                a03 = _mm256_fmadd_ps(xv0, wv3, a03);

                a10 = _mm256_fmadd_ps(xv1, wv0, a10);
                a11 = _mm256_fmadd_ps(xv1, wv1, a11);
                a12 = _mm256_fmadd_ps(xv1, wv2, a12);
                a13 = _mm256_fmadd_ps(xv1, wv3, a13);

                ki += 8;
            }

            let mut y00 = unsafe { hsum256_ps(a00) } + b0;
            let mut y01 = unsafe { hsum256_ps(a01) } + b1;
            let mut y02 = unsafe { hsum256_ps(a02) } + b2;
            let mut y03 = unsafe { hsum256_ps(a03) } + b3;
            let mut y10 = unsafe { hsum256_ps(a10) } + b0;
            let mut y11 = unsafe { hsum256_ps(a11) } + b1;
            let mut y12 = unsafe { hsum256_ps(a12) } + b2;
            let mut y13 = unsafe { hsum256_ps(a13) } + b3;

            while ki < k {
                let xv0 = unsafe { *x0.add(ki) };
                let xv1 = unsafe { *x1.add(ki) };
                let wv0 = f16_to_f32(unsafe { *w0.add(ki) });
                let wv1 = f16_to_f32(unsafe { *w1.add(ki) });
                let wv2 = f16_to_f32(unsafe { *w2.add(ki) });
                let wv3 = f16_to_f32(unsafe { *w3.add(ki) });
                y00 += xv0 * wv0;
                y01 += xv0 * wv1;
                y02 += xv0 * wv2;
                y03 += xv0 * wv3;
                y10 += xv1 * wv0;
                y11 += xv1 * wv1;
                y12 += xv1 * wv2;
                y13 += xv1 * wv3;
                ki += 1;
            }

            unsafe {
                let o0 = out_ptr.add(mi * n + ni);
                *o0 = y00;
                *o0.add(1) = y01;
                *o0.add(2) = y02;
                *o0.add(3) = y03;
                let o1 = o0.add(n);
                *o1 = y10;
                *o1.add(1) = y11;
                *o1.add(2) = y12;
                *o1.add(3) = y13;
            }
            mi += 2;
        }

        while mi < m {
            let x0 = unsafe { x_ptr.add(mi * k) };
            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut a2 = _mm256_setzero_ps();
            let mut a3 = _mm256_setzero_ps();
            let mut ki = 0usize;
            while ki < k8 {
                let xv = unsafe { _mm256_loadu_ps(x0.add(ki)) };
                let wv0 =
                    unsafe { _mm256_cvtph_ps(_mm_loadu_si128(w0.add(ki).cast::<__m128i>())) };
                let wv1 =
                    unsafe { _mm256_cvtph_ps(_mm_loadu_si128(w1.add(ki).cast::<__m128i>())) };
                let wv2 =
                    unsafe { _mm256_cvtph_ps(_mm_loadu_si128(w2.add(ki).cast::<__m128i>())) };
                let wv3 =
                    unsafe { _mm256_cvtph_ps(_mm_loadu_si128(w3.add(ki).cast::<__m128i>())) };
                a0 = _mm256_fmadd_ps(xv, wv0, a0);
                a1 = _mm256_fmadd_ps(xv, wv1, a1);
                a2 = _mm256_fmadd_ps(xv, wv2, a2);
                a3 = _mm256_fmadd_ps(xv, wv3, a3);
                ki += 8;
            }
            let mut y0 = unsafe { hsum256_ps(a0) } + b0;
            let mut y1 = unsafe { hsum256_ps(a1) } + b1;
            let mut y2 = unsafe { hsum256_ps(a2) } + b2;
            let mut y3 = unsafe { hsum256_ps(a3) } + b3;
            while ki < k {
                let xv = unsafe { *x0.add(ki) };
                y0 += xv * f16_to_f32(unsafe { *w0.add(ki) });
                y1 += xv * f16_to_f32(unsafe { *w1.add(ki) });
                y2 += xv * f16_to_f32(unsafe { *w2.add(ki) });
                y3 += xv * f16_to_f32(unsafe { *w3.add(ki) });
                ki += 1;
            }
            unsafe {
                let o = out_ptr.add(mi * n + ni);
                *o = y0;
                *o.add(1) = y1;
                *o.add(2) = y2;
                *o.add(3) = y3;
            }
            mi += 1;
        }
        ni += 4;
    }

    while ni < n_end {
        let w0 = unsafe { w_ptr.add(ni * k) };
        let b0 = bias.map_or(0.0, |bp| unsafe { *bp.add(ni) });
        for mi in 0..m {
            let x0 = unsafe { x_ptr.add(mi * k) };
            let mut a0 = _mm256_setzero_ps();
            let mut ki = 0usize;
            while ki < k8 {
                let xv = unsafe { _mm256_loadu_ps(x0.add(ki)) };
                let wv = unsafe { _mm256_cvtph_ps(_mm_loadu_si128(w0.add(ki).cast::<__m128i>())) };
                a0 = _mm256_fmadd_ps(xv, wv, a0);
                ki += 8;
            }
            let mut y = unsafe { hsum256_ps(a0) } + b0;
            while ki < k {
                y += unsafe { *x0.add(ki) } * f16_to_f32(unsafe { *w0.add(ki) });
                ki += 1;
            }
            unsafe { *out_ptr.add(mi * n + ni) = y };
        }
        ni += 1;
    }
}

/// Fast `out[m, n] = x[m, k] @ f16(w_bytes[n, k])^T + bias[n]` using AVX2+FMA+F16C
/// on x86_64 with parallel dispatch over output rows (scalar fallback elsewhere).
pub fn linear_f16_fast(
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

    // Check alignment for fast u16 slice access on x86_64; fall back to scalar byte reads if unaligned.
    #[cfg(target_arch = "x86_64")]
    let aligned = (w_bytes.as_ptr() as usize).is_multiple_of(std::mem::align_of::<u16>());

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

        #[cfg(target_arch = "x86_64")]
        if use_avx2_f16c && aligned {
            unsafe {
                linear_f16_avx2_tile(
                    x_ptr.as_ptr(),
                    w_ptr.as_ptr().cast::<u16>(),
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
            let wr = unsafe { std::slice::from_raw_parts(w_ptr.as_ptr().add(ni * row_bytes), row_bytes) };
            let bv = bp.map_or(0.0, |p| unsafe { *p.add(ni) });
            for mi in 0..m {
                let xr = unsafe { std::slice::from_raw_parts(x_ptr.as_ptr().add(mi * k), k) };
                let mut acc = 0.0f32;
                for ki in 0..k {
                    let bits = u16::from_le_bytes([wr[ki * 2], wr[ki * 2 + 1]]);
                    acc += xr[ki] * f16_to_f32(bits);
                }
                unsafe { *out_ptr.as_ptr().add(mi * n + ni) = acc + bv };
            }
        }
    });
}

// ============================================================================
// Zero-copy GGUF tensor descriptors & weight loading
// ============================================================================

#[derive(Debug, Clone)]
pub struct LinearRef {
    pub name: String,
    pub dtype: GgmlType,
    pub k: usize,
    pub n: usize,
}

impl LinearRef {
    pub fn load(file: &GgufFile, name: &str, expected_k: usize, expected_n: usize) -> RoarResult<Self> {
        let info = file
            .tensor_info(name)
            .ok_or_else(|| RoarError::bad_file(format!("parakeet: missing tensor '{name}'")))?;
        let dims = &info.dims;
        // Accept both 2D [k, n] and 3D Conv1d k=1 [1, k, n].
        let (k, n) = match dims.as_slice() {
            [dk, dn] => (*dk as usize, *dn as usize),
            [1, dk, dn] => (*dk as usize, *dn as usize),
            _ => {
                return Err(RoarError::bad_file(format!(
                    "parakeet: tensor '{name}' unexpected rank/shape {dims:?}"
                )));
            }
        };
        if k != expected_k || n != expected_n {
            return Err(RoarError::bad_file(format!(
                "parakeet: tensor '{name}' shape [{k}, {n}] != expected [{expected_k}, {expected_n}]"
            )));
        }
        match info.dtype {
            GgmlType::Q8_0 => {
                if !k.is_multiple_of(Q8_0_BLOCK_ELEMS) {
                    return Err(RoarError::bad_file(format!(
                        "parakeet: Q8_0 tensor '{name}' has k={k} not divisible by 32"
                    )));
                }
            }
            GgmlType::F16 | GgmlType::F32 | GgmlType::BF16 => {}
            other => {
                return Err(RoarError::bad_file(format!(
                    "parakeet: tensor '{name}' unsupported dtype {other:?}"
                )));
            }
        }
        let abs_off = file
            .data_offset()
            .checked_add(info.offset as usize)
            .ok_or_else(|| RoarError::bad_file(format!("parakeet: offset overflow for '{name}'")))?;
        if abs_off + info.nbytes > file.file_len() {
            return Err(RoarError::bad_file(format!(
                "parakeet: tensor '{name}' extends past EOF"
            )));
        }
        Ok(Self {
            name: name.to_string(),
            dtype: info.dtype,
            k,
            n,
        })
    }

    #[inline]
    pub fn needs_q8_activation(&self) -> bool {
        self.dtype == GgmlType::Q8_0
    }

    #[inline]
    pub fn bytes<'a>(&self, file: &'a GgufFile) -> &'a [u8] {
        file.tensor_bytes(&self.name)
            .expect("tensor bounds validated at load")
    }

    pub fn linear(
        &self,
        file: &GgufFile,
        pool: &CpuPool,
        x: &[f32],
        xq: &QuantizedMatrix,
        bias: Option<&[f32]>,
        m: usize,
        out: &mut [f32],
    ) {
        let raw = self.bytes(file);
        match self.dtype {
            GgmlType::Q8_0 => {
                kernels::linear_q8_0_prequant(pool, xq, raw, bias, self.n, out);
            }
            GgmlType::F16 => {
                linear_f16_fast(pool, x, raw, bias, m, self.k, self.n, out);
            }
            GgmlType::F32 => {
                let wf = unsafe { std::slice::from_raw_parts(raw.as_ptr().cast::<f32>(), self.k * self.n) };
                if (raw.as_ptr() as usize).is_multiple_of(std::mem::align_of::<f32>()) {
                    kernels::linear_f32(pool, x, wf, bias, m, self.k, self.n, out);
                } else {
                    let mut tmp = vec![0.0f32; self.k * self.n];
                    for (i, slot) in tmp.iter_mut().enumerate() {
                        let o = i * 4;
                        *slot = f32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]]);
                    }
                    kernels::linear_f32(pool, x, &tmp, bias, m, self.k, self.n, out);
                }
            }
            GgmlType::BF16 => {
                let mut wu16 = Vec::with_capacity(self.k * self.n);
                for &chunk in raw.as_chunks::<2>().0 {
                    wu16.push(u16::from_le_bytes(chunk));
                }
                kernels::linear_bf16(pool, x, &wu16, bias, m, self.k, self.n, out);
            }
            _ => unreachable!("validated at load"),
        }
    }
}

/// Dequantize any supported tensor (`F32`, `F16`, `BF16`, `Q8_0`) to `Vec<f32>`.
fn read_tensor_to_f32(file: &GgufFile, name: &str, expected_elems: usize) -> RoarResult<Vec<f32>> {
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
    Ok(out)
}

fn read_opt_bias(
    file: &GgufFile,
    name: &str,
    expected_len: usize,
    required: bool,
) -> RoarResult<Option<Vec<f32>>> {
    if file.tensor_info(name).is_some() {
        Ok(Some(read_tensor_to_f32(file, name, expected_len)?))
    } else if required {
        Err(RoarError::bad_file(format!(
            "parakeet: missing required bias tensor '{name}'"
        )))
    } else {
        Ok(None)
    }
}

/// Fold eval-mode BatchNorm1d into affine `y = x * alpha + beta`.
#[inline]
pub fn fold_batch_norm(
    weight: &[f32],
    bias: &[f32],
    running_mean: &[f32],
    running_var: &[f32],
    eps: f32,
) -> (Vec<f32>, Vec<f32>) {
    let n = weight.len();
    let mut alpha = Vec::with_capacity(n);
    let mut beta = Vec::with_capacity(n);
    for i in 0..n {
        let a = weight[i] / (running_var[i] + eps).sqrt();
        alpha.push(a);
        beta.push(bias[i] - running_mean[i] * a);
    }
    (alpha, beta)
}

pub struct PreEncodeWeights {
    pub conv0_w: Vec<f32>,
    pub conv0_b: Vec<f32>,
    pub conv2_w: Vec<f32>,
    pub conv2_b: Vec<f32>,
    pub conv3_w: Vec<f32>,
    pub conv3_b: Vec<f32>,
    pub conv5_w: Vec<f32>,
    pub conv5_b: Vec<f32>,
    pub conv6_w: Vec<f32>,
    pub conv6_b: Vec<f32>,
    pub out_w: LinearRef,
    pub out_b: Vec<f32>,
}

pub struct ConformerBlockWeights {
    pub norm_ff1_w: Vec<f32>,
    pub norm_ff1_b: Vec<f32>,
    pub ff1_lin1_w: LinearRef,
    pub ff1_lin1_b: Option<Vec<f32>>,
    pub ff1_lin2_w: LinearRef,
    pub ff1_lin2_b: Option<Vec<f32>>,

    pub norm_attn_w: Vec<f32>,
    pub norm_attn_b: Vec<f32>,
    pub attn_q_w: LinearRef,
    pub attn_q_b: Option<Vec<f32>>,
    pub attn_k_w: LinearRef,
    pub attn_k_b: Option<Vec<f32>>,
    pub attn_v_w: LinearRef,
    pub attn_v_b: Option<Vec<f32>>,
    pub attn_out_w: LinearRef,
    pub attn_out_b: Option<Vec<f32>>,
    pub attn_pos_w: LinearRef,
    pub attn_pos_u: Vec<f32>, // [n_heads * head_dim]
    pub attn_pos_v: Vec<f32>, // [n_heads * head_dim]

    pub norm_conv_w: Vec<f32>,
    pub norm_conv_b: Vec<f32>,
    pub conv_pw1_w: LinearRef,
    pub conv_pw1_b: Option<Vec<f32>>,
    pub conv_dw_w: Vec<f32>, // [d_model, kernel]
    pub conv_dw_b: Option<Vec<f32>>,
    pub conv_pw2_w: LinearRef,
    pub conv_pw2_b: Option<Vec<f32>>,
    // Either pre-folded BatchNorm affine (alpha, beta) or LayerNorm affine (gamma, beta)
    pub conv_bn_alpha: Vec<f32>,
    pub conv_bn_beta: Vec<f32>,

    pub norm_ff2_w: Vec<f32>,
    pub norm_ff2_b: Vec<f32>,
    pub ff2_lin1_w: LinearRef,
    pub ff2_lin1_b: Option<Vec<f32>>,
    pub ff2_lin2_w: LinearRef,
    pub ff2_lin2_b: Option<Vec<f32>>,

    pub norm_out_w: Vec<f32>,
    pub norm_out_b: Vec<f32>,
}

/// Owned linear weight kept in compact `Q8_0` when the GGUF stores it as
/// `Q8_0` (with `k % 32 == 0`), avoiding F32 expansion and enabling native
/// quantized GEMV/GEMM kernels.
#[derive(Debug, Clone)]
pub enum OwnedLinear {
    Q8_0 { data: Vec<u8>, k: usize, n: usize },
    F32 { data: Vec<f32>, k: usize, n: usize },
}

impl OwnedLinear {
    pub fn from_f32(data: Vec<f32>, k: usize, n: usize) -> Self {
        let expected = k
            .checked_mul(n)
            .expect("OwnedLinear::from_f32 shape overflow");
        assert_eq!(data.len(), expected, "OwnedLinear::from_f32 shape mismatch");
        Self::F32 { data, k, n }
    }

    pub fn load(
        file: &GgufFile,
        name: &str,
        expected_k: usize,
        expected_n: usize,
    ) -> RoarResult<Self> {
        let info = file
            .tensor_info(name)
            .ok_or_else(|| RoarError::bad_file(format!("parakeet: missing tensor '{name}'")))?;
        let dims = &info.dims;
        let (k, n) = match dims.as_slice() {
            [dk, dn] => (*dk as usize, *dn as usize),
            [1, dk, dn] => (*dk as usize, *dn as usize),
            _ => {
                return Err(RoarError::bad_file(format!(
                    "parakeet: tensor '{name}' unexpected rank/shape {dims:?}"
                )));
            }
        };
        if k != expected_k || n != expected_n {
            return Err(RoarError::bad_file(format!(
                "parakeet: tensor '{name}' shape [{k}, {n}] != expected [{expected_k}, {expected_n}]"
            )));
        }
        let expected_elems = expected_k
            .checked_mul(expected_n)
            .ok_or_else(|| RoarError::bad_file(format!("parakeet: size overflow for '{name}'")))?;
        let elems = info.n_elements();
        if elems != expected_elems {
            return Err(RoarError::bad_file(format!(
                "parakeet: tensor '{name}' has {elems} elems, expected {expected_elems}"
            )));
        }
        if info.dtype == GgmlType::Q8_0 && k.is_multiple_of(Q8_0_BLOCK_ELEMS) {
            let nb = expected_k / Q8_0_BLOCK_ELEMS;
            let expected_bytes = expected_n
                .checked_mul(nb)
                .and_then(|v| v.checked_mul(Q8_0_BLOCK_BYTES))
                .ok_or_else(|| {
                    RoarError::bad_file(format!("parakeet: Q8_0 byte size overflow for '{name}'"))
                })?;
            let raw = file.tensor_bytes(name)?;
            if raw.len() != expected_bytes {
                return Err(RoarError::bad_file(format!(
                    "parakeet: bad Q8_0 byte size for '{name}': got {}, expected {expected_bytes}",
                    raw.len()
                )));
            }
            return Ok(Self::Q8_0 {
                data: raw.to_vec(),
                k: expected_k,
                n: expected_n,
            });
        }
        let data = read_tensor_to_f32(file, name, expected_elems)?;
        Ok(Self::F32 {
            data,
            k: expected_k,
            n: expected_n,
        })
    }

    #[inline]
    pub fn is_q8_0(&self) -> bool {
        matches!(self, Self::Q8_0 { .. })
    }

    #[inline]
    pub fn linear(
        &self,
        pool: &CpuPool,
        x: &[f32],
        xq: &mut QuantizedMatrix,
        bias: Option<&[f32]>,
        m: usize,
        out: &mut [f32],
    ) {
        match self {
            Self::Q8_0 { data, k, n } => {
                kernels::quantize_matrix_q8_0(pool, x, m, *k, xq);
                kernels::linear_q8_0_prequant(pool, xq, data, bias, *n, out);
            }
            Self::F32 { data, k, n } => {
                kernels::linear_f32(pool, x, data, bias, m, *k, *n, out);
            }
        }
    }
}

pub struct LstmLayerWeights {
    pub wx: OwnedLinear, // [4*H, H] row-major
    pub wh: OwnedLinear, // [4*H, H] row-major
    pub b: Vec<f32>,     // [4*H]
}

pub struct PredictorWeights {
    pub embed_w: Vec<f32>, // [pred_vocab, pred_hidden]
    pub lstm: Vec<LstmLayerWeights>,
}

pub struct JointWeights {
    pub enc_w: OwnedLinear,  // [joint_hidden, d_enc]
    pub enc_b: Vec<f32>,     // [joint_hidden]
    pub pred_w: OwnedLinear, // [joint_hidden, pred_hidden]
    pub pred_b: Vec<f32>,    // [joint_hidden]
    pub out_w: OwnedLinear,  // [joint_n_classes, joint_hidden]
    pub out_b: Vec<f32>,     // [joint_n_classes]
}

pub struct VadWeights {
    pub proj_w: Vec<f32>, // [H, d_model]
    pub proj_b: Vec<f32>, // [H]
    pub ctx_w: Vec<f32>,  // [H, H, K]
    pub ctx_b: Vec<f32>,  // [H]
    pub out_w: Vec<f32>,  // [H]
    pub out_b: f32,
}

pub struct ParakeetWeights {
    pub pre_encode: PreEncodeWeights,
    pub blocks: Vec<ConformerBlockWeights>,
    pub predictor: PredictorWeights,
    pub joint: JointWeights,
    pub vad: Option<VadWeights>,
    pub zero_d: Vec<f32>, // [d_model] shared zeros for bias-free dw conv
}

impl ParakeetWeights {
    pub fn load(file: &GgufFile, hp: &HParams) -> RoarResult<Self> {
        let d = hp.enc_d_model;
        let d_ff = hp.enc_d_ff;
        let sc = hp.enc_subsampling_channels;
        let k = hp.enc_conv_kernel;
        let flat_in = sc * (hp.fe_num_mels / hp.enc_subsampling_factor);
        let ub = hp.enc_use_bias;

        let pre_encode = PreEncodeWeights {
            conv0_w: read_tensor_to_f32(file, "enc.pre_encode.conv.0.weight", sc * 9)?,
            conv0_b: read_tensor_to_f32(file, "enc.pre_encode.conv.0.bias", sc)?,
            conv2_w: read_tensor_to_f32(file, "enc.pre_encode.conv.2.weight", sc * 9)?,
            conv2_b: read_tensor_to_f32(file, "enc.pre_encode.conv.2.bias", sc)?,
            conv3_w: read_tensor_to_f32(file, "enc.pre_encode.conv.3.weight", sc * sc)?,
            conv3_b: read_tensor_to_f32(file, "enc.pre_encode.conv.3.bias", sc)?,
            conv5_w: read_tensor_to_f32(file, "enc.pre_encode.conv.5.weight", sc * 9)?,
            conv5_b: read_tensor_to_f32(file, "enc.pre_encode.conv.5.bias", sc)?,
            conv6_w: read_tensor_to_f32(file, "enc.pre_encode.conv.6.weight", sc * sc)?,
            conv6_b: read_tensor_to_f32(file, "enc.pre_encode.conv.6.bias", sc)?,
            out_w: LinearRef::load(file, "enc.pre_encode.out.weight", flat_in, d)?,
            out_b: read_tensor_to_f32(file, "enc.pre_encode.out.bias", d)?,
        };

        let mut blocks = Vec::with_capacity(hp.enc_n_layers);
        for i in 0..hp.enc_n_layers {
            let p = format!("enc.blocks.{i}");
            let (conv_bn_alpha, conv_bn_beta) = if hp.enc_conv_norm_type == ConvNormType::BatchNorm
            {
                let bn_w = read_tensor_to_f32(file, &format!("{p}.conv.bn.weight"), d)?;
                let bn_b = read_tensor_to_f32(file, &format!("{p}.conv.bn.bias"), d)?;
                let rm = read_tensor_to_f32(file, &format!("{p}.conv.bn.running_mean"), d)?;
                let rv = read_tensor_to_f32(file, &format!("{p}.conv.bn.running_var"), d)?;
                fold_batch_norm(&bn_w, &bn_b, &rm, &rv, NORM_EPS)
            } else {
                let ln_w = read_tensor_to_f32(file, &format!("{p}.conv.bn.weight"), d)?;
                let ln_b = read_tensor_to_f32(file, &format!("{p}.conv.bn.bias"), d)?;
                (ln_w, ln_b)
            };

            blocks.push(ConformerBlockWeights {
                norm_ff1_w: read_tensor_to_f32(file, &format!("{p}.norm_ff1.weight"), d)?,
                norm_ff1_b: read_tensor_to_f32(file, &format!("{p}.norm_ff1.bias"), d)?,
                ff1_lin1_w: LinearRef::load(file, &format!("{p}.ff1.linear1.weight"), d, d_ff)?,
                ff1_lin1_b: read_opt_bias(file, &format!("{p}.ff1.linear1.bias"), d_ff, ub)?,
                ff1_lin2_w: LinearRef::load(file, &format!("{p}.ff1.linear2.weight"), d_ff, d)?,
                ff1_lin2_b: read_opt_bias(file, &format!("{p}.ff1.linear2.bias"), d, ub)?,

                norm_attn_w: read_tensor_to_f32(file, &format!("{p}.norm_attn.weight"), d)?,
                norm_attn_b: read_tensor_to_f32(file, &format!("{p}.norm_attn.bias"), d)?,
                attn_q_w: LinearRef::load(file, &format!("{p}.attn.linear_q.weight"), d, d)?,
                attn_q_b: read_opt_bias(file, &format!("{p}.attn.linear_q.bias"), d, ub)?,
                attn_k_w: LinearRef::load(file, &format!("{p}.attn.linear_k.weight"), d, d)?,
                attn_k_b: read_opt_bias(file, &format!("{p}.attn.linear_k.bias"), d, ub)?,
                attn_v_w: LinearRef::load(file, &format!("{p}.attn.linear_v.weight"), d, d)?,
                attn_v_b: read_opt_bias(file, &format!("{p}.attn.linear_v.bias"), d, ub)?,
                attn_out_w: LinearRef::load(file, &format!("{p}.attn.linear_out.weight"), d, d)?,
                attn_out_b: read_opt_bias(file, &format!("{p}.attn.linear_out.bias"), d, ub)?,
                attn_pos_w: LinearRef::load(file, &format!("{p}.attn.linear_pos.weight"), d, d)?,
                attn_pos_u: read_tensor_to_f32(file, &format!("{p}.attn.pos_bias_u"), d)?,
                attn_pos_v: read_tensor_to_f32(file, &format!("{p}.attn.pos_bias_v"), d)?,

                norm_conv_w: read_tensor_to_f32(file, &format!("{p}.norm_conv.weight"), d)?,
                norm_conv_b: read_tensor_to_f32(file, &format!("{p}.norm_conv.bias"), d)?,
                conv_pw1_w: LinearRef::load(file, &format!("{p}.conv.pointwise1.weight"), d, 2 * d)?,
                conv_pw1_b: read_opt_bias(file, &format!("{p}.conv.pointwise1.bias"), 2 * d, ub)?,
                conv_dw_w: read_tensor_to_f32(file, &format!("{p}.conv.depthwise.weight"), d * k)?,
                conv_dw_b: read_opt_bias(file, &format!("{p}.conv.depthwise.bias"), d, ub)?,
                conv_pw2_w: LinearRef::load(file, &format!("{p}.conv.pointwise2.weight"), d, d)?,
                conv_pw2_b: read_opt_bias(file, &format!("{p}.conv.pointwise2.bias"), d, ub)?,
                conv_bn_alpha,
                conv_bn_beta,

                norm_ff2_w: read_tensor_to_f32(file, &format!("{p}.norm_ff2.weight"), d)?,
                norm_ff2_b: read_tensor_to_f32(file, &format!("{p}.norm_ff2.bias"), d)?,
                ff2_lin1_w: LinearRef::load(file, &format!("{p}.ff2.linear1.weight"), d, d_ff)?,
                ff2_lin1_b: read_opt_bias(file, &format!("{p}.ff2.linear1.bias"), d_ff, ub)?,
                ff2_lin2_w: LinearRef::load(file, &format!("{p}.ff2.linear2.weight"), d_ff, d)?,
                ff2_lin2_b: read_opt_bias(file, &format!("{p}.ff2.linear2.bias"), d, ub)?,

                norm_out_w: read_tensor_to_f32(file, &format!("{p}.norm_out.weight"), d)?,
                norm_out_b: read_tensor_to_f32(file, &format!("{p}.norm_out.bias"), d)?,
            });
        }

        // Predictor + Joint kept in native Q8_0 when quantized in GGUF (F32 fallback otherwise).
        let ph = hp.pred_hidden;
        let pv = hp.pred_vocab;
        let embed_w = read_tensor_to_f32(file, "pred.embed.weight", pv * ph)?;
        let mut lstm = Vec::with_capacity(hp.pred_n_layers);
        for l in 0..hp.pred_n_layers {
            let p = format!("pred.lstm.{l}");
            lstm.push(LstmLayerWeights {
                wx: OwnedLinear::load(file, &format!("{p}.Wx"), ph, 4 * ph)?,
                wh: OwnedLinear::load(file, &format!("{p}.Wh"), ph, 4 * ph)?,
                b: read_tensor_to_f32(file, &format!("{p}.bias"), 4 * ph)?,
            });
        }
        let predictor = PredictorWeights { embed_w, lstm };

        let jh = hp.joint_hidden;
        let jn = hp.joint_n_classes();
        let joint = JointWeights {
            enc_w: OwnedLinear::load(file, "joint.enc.weight", d, jh)?,
            enc_b: read_tensor_to_f32(file, "joint.enc.bias", jh)?,
            pred_w: OwnedLinear::load(file, "joint.pred.weight", ph, jh)?,
            pred_b: read_tensor_to_f32(file, "joint.pred.bias", jh)?,
            out_w: OwnedLinear::load(file, "joint.out.weight", jh, jn)?,
            out_b: read_tensor_to_f32(file, "joint.out.bias", jn)?,
        };

        let vad = if hp.has_vad_head {
            let vh = hp.vad_hidden;
            let vk = hp.vad_context_kernel;
            let out_b_vec = read_tensor_to_f32(file, "vad.out.bias", 1)?;
            Some(VadWeights {
                proj_w: read_tensor_to_f32(file, "vad.proj.weight", vh * d)?,
                proj_b: read_tensor_to_f32(file, "vad.proj.bias", vh)?,
                ctx_w: read_tensor_to_f32(file, "vad.ctx.weight", vh * vh * vk)?,
                ctx_b: read_tensor_to_f32(file, "vad.ctx.bias", vh)?,
                out_w: read_tensor_to_f32(file, "vad.out.weight", vh)?,
                out_b: out_b_vec[0],
            })
        } else {
            None
        };

        Ok(Self {
            pre_encode,
            blocks,
            predictor,
            joint,
            vad,
            zero_d: vec![0.0f32; d],
        })
    }
}
