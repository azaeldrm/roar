use roar_core::gguf::{GgmlType, GgufFile, GgufMeta};
use roar_core::{RoarError, RoarResult};

use crate::kernels::{self, QuantizedMatrix};
use crate::pool::CpuPool;

/// Cohere Transcribe 2 hyperparameters parsed from GGUF metadata.
#[derive(Debug, Clone)]
pub struct HParams {
    // Encoder
    pub enc_n_layers: usize,
    pub enc_d_model: usize,
    pub enc_n_heads: usize,
    pub enc_head_dim: usize,
    pub enc_d_ff: usize,
    pub enc_mlp_bias: bool,
    pub enc_ffn_scale: f32,
    pub enc_rms_eps: f32,
    pub enc_attn_out_bias: bool,
    pub enc_rope_theta: f32,
    pub enc_max_pos: usize,
    pub enc_conv_kernel: usize,
    pub enc_conv_bias: bool,
    pub enc_bn_eps: f32,
    pub sub_factor: usize,
    pub sub_n_stages: usize,
    pub sub_channels: usize,
    pub sub_kernel: usize,
    pub sub_stride: usize,
    pub n_mels: usize,

    // Decoder
    pub dec_n_layers: usize,
    pub dec_d_model: usize,
    pub dec_n_heads: usize,
    pub dec_n_kv_heads: usize,
    pub dec_head_dim: usize,
    pub dec_d_ff: usize,
    pub dec_rms_eps: f32,
    pub dec_rope_theta: f32,
    pub dec_max_pos: usize,
    pub vocab_size: usize,

    // Tokens & prompt
    pub decoder_start_token_id: i32,
    pub gen_max_length: usize,
    pub eos_id: i32,
    pub bos_id: i32,
    pub pad_id: i32,
    pub unk_id: i32,

    pub prompt_prefix_ids: Vec<i32>,
    pub prompt_languages: Vec<String>,
    pub prompt_language_ids: Vec<i32>,
    pub prompt_auto_language_id: i32,
    pub prompt_styles: Vec<String>,
    pub prompt_style_ids: Vec<i32>,
    pub prompt_default_style: String,
    pub no_space_languages: Vec<String>,

    // Long-form energy chunking
    pub chunk_max_audio_clip_s: f32,
    pub chunk_overlap_s: f32,
    pub chunk_energy_window: usize,

    // Frontend
    pub fe_sample_rate: usize,
    pub fe_hop_length: usize,
}

fn read_f64_or_f32(file: &GgufFile, f64_key: &str, f32_key: &str) -> RoarResult<f32> {
    if file.has_kv(f64_key) {
        file.kv_f32(f64_key)
    } else {
        file.kv_f32(f32_key)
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

fn read_pos_usize(file: &GgufFile, key: &str) -> RoarResult<usize> {
    let v = file.kv_i32(key)?;
    if v <= 0 {
        return Err(RoarError::bad_file(format!(
            "cohere: expected positive integer for '{key}', got {v}"
        )));
    }
    Ok(v as usize)
}

fn compute_sub_stages(factor: usize, stride: usize) -> RoarResult<usize> {
    if factor < 2 || stride < 2 {
        return Err(RoarError::bad_file(
            "cohere: invalid subsampling parameters",
        ));
    }
    let mut stages = 0usize;
    let mut cur = 1usize;
    while cur < factor {
        cur = cur
            .checked_mul(stride)
            .ok_or_else(|| RoarError::bad_file("cohere: subsampling factor overflow"))?;
        stages += 1;
    }
    if cur != factor {
        return Err(RoarError::bad_file("cohere: subsampling factor mismatch"));
    }
    Ok(stages)
}

pub fn subsample_stage(len: usize, hp: &HParams) -> usize {
    let p = ((hp.sub_kernel - 1) / 2) as isize;
    let n = len as isize + 2 * p - hp.sub_kernel as isize;
    let s = hp.sub_stride as isize;
    let q = if n >= 0 {
        n / s
    } else {
        -((-n + s - 1) / s)
    };
    (q + 1).max(0) as usize
}

pub fn subsample_length(mut len: usize, hp: &HParams) -> usize {
    for _ in 0..hp.sub_n_stages {
        len = subsample_stage(len, hp);
    }
    len
}

pub fn read_hparams(file: &GgufFile) -> RoarResult<HParams> {
    let enc_n_layers = read_pos_usize(file, "stt.cohere_v2.encoder.n_layers")?;
    let enc_d_model = read_pos_usize(file, "stt.cohere_v2.encoder.d_model")?;
    let enc_n_heads = read_pos_usize(file, "stt.cohere_v2.encoder.n_heads")?;
    let enc_head_dim = read_pos_usize(file, "stt.cohere_v2.encoder.head_dim")?;
    let enc_d_ff = read_pos_usize(file, "stt.cohere_v2.encoder.d_ff")?;
    let enc_mlp_bias = kv_bool_or(file, "stt.cohere_v2.encoder.mlp_bias", true)?;
    let enc_ffn_scale = file.kv_f32("stt.cohere_v2.encoder.ffn_residual_scale")?;
    let enc_rms_eps = read_f64_or_f32(
        file,
        "stt.cohere_v2.encoder.rms_norm_eps_f64",
        "stt.cohere_v2.encoder.rms_norm_eps",
    )?;
    let enc_attn_out_bias =
        kv_bool_or(file, "stt.cohere_v2.encoder.attention_output_bias", true)?;
    let enc_rope_theta = file.kv_f32("stt.cohere_v2.encoder.rope_theta")?;
    let enc_max_pos = file.kv_i32("stt.cohere_v2.encoder.max_position_embeddings")?.max(0) as usize;
    let enc_conv_kernel = read_pos_usize(file, "stt.cohere_v2.encoder.conv_kernel")?;
    let enc_conv_bias = kv_bool_or(file, "stt.cohere_v2.encoder.conv_bias", true)?;
    let enc_bn_eps = read_f64_or_f32(
        file,
        "stt.cohere_v2.encoder.conv_bn_eps_f64",
        "stt.cohere_v2.encoder.conv_bn_eps",
    )?;
    let sub_factor = read_pos_usize(file, "stt.cohere_v2.encoder.subsampling_factor")?;
    let sub_channels = read_pos_usize(file, "stt.cohere_v2.encoder.subsampling_channels")?;
    let sub_kernel = read_pos_usize(file, "stt.cohere_v2.encoder.subsampling_kernel")?;
    let sub_stride = read_pos_usize(file, "stt.cohere_v2.encoder.subsampling_stride")?;
    let n_mels = read_pos_usize(file, "stt.cohere_v2.encoder.num_mel_bins")?;
    let sub_n_stages = compute_sub_stages(sub_factor, sub_stride)?;

    if file.kv_str("stt.cohere_v2.encoder.ffn_act")? != "swiglu_silu"
        || file.kv_str("stt.cohere_v2.encoder.norm")? != "rms_norm"
        || file.kv_str("stt.cohere_v2.encoder.rope_style")? != "neox"
        || file.kv_str("stt.cohere_v2.encoder.conv_act")? != "silu"
        || file.kv_str("stt.cohere_v2.encoder.subsampling_act")? != "silu"
        || kv_bool_or(file, "stt.cohere_v2.encoder.attention_bias", false)?
        || !kv_bool_or(file, "stt.cohere_v2.encoder.qk_norm", true)?
    {
        return Err(RoarError::bad_file(
            "cohere: unsupported encoder configuration",
        ));
    }

    if enc_conv_kernel.is_multiple_of(2)
        || !enc_head_dim.is_multiple_of(2)
        || enc_n_heads * enc_head_dim != enc_d_model
    {
        return Err(RoarError::bad_file("cohere: invalid encoder dimensions"));
    }

    let dec_n_layers = read_pos_usize(file, "stt.cohere_v2.decoder.n_layers")?;
    let dec_d_model = read_pos_usize(file, "stt.cohere_v2.decoder.d_model")?;
    let dec_n_heads = read_pos_usize(file, "stt.cohere_v2.decoder.n_heads")?;
    let dec_n_kv_heads = read_pos_usize(file, "stt.cohere_v2.decoder.n_kv_heads")?;
    let dec_head_dim = read_pos_usize(file, "stt.cohere_v2.decoder.head_dim")?;
    let dec_d_ff = read_pos_usize(file, "stt.cohere_v2.decoder.d_ff")?;
    let dec_rms_eps = read_f64_or_f32(
        file,
        "stt.cohere_v2.decoder.rms_norm_eps_f64",
        "stt.cohere_v2.decoder.rms_norm_eps",
    )?;
    let dec_rope_theta = file.kv_f32("stt.cohere_v2.decoder.rope_theta")?;
    let dec_max_pos = file.kv_i32("stt.cohere_v2.decoder.max_position_embeddings")?.max(0) as usize;
    let vocab_size = read_pos_usize(file, "stt.cohere_v2.decoder.vocab_size")?;

    let cross_heads = read_pos_usize(file, "stt.cohere_v2.decoder.cross_n_heads")?;
    let enc_d = read_pos_usize(file, "stt.cohere_v2.decoder.encoder_d_model")?;
    if cross_heads != dec_n_heads
        || enc_d != enc_d_model
        || kv_bool_or(file, "stt.cohere_v2.decoder.mlp_bias", false)?
        || kv_bool_or(file, "stt.cohere_v2.decoder.attention_bias", false)?
        || !kv_bool_or(file, "stt.cohere_v2.decoder.tied_head", true)?
        || !kv_bool_or(file, "stt.cohere_v2.decoder.qk_norm", true)?
        || file.kv_str("stt.cohere_v2.decoder.rope_style")? != "neox"
        || kv_str_or(file, "stt.cohere_v2.decoder.ffn_act", "swiglu_silu")? != "swiglu_silu"
    {
        return Err(RoarError::bad_file(
            "cohere: unsupported decoder configuration",
        ));
    }

    if !dec_head_dim.is_multiple_of(2)
        || dec_n_heads * dec_head_dim != dec_d_model
        || !dec_n_heads.is_multiple_of(dec_n_kv_heads)
    {
        return Err(RoarError::bad_file("cohere: invalid decoder dimensions"));
    }

    let decoder_start_token_id = file.kv_i32("stt.cohere_v2.decoder_start_token_id")?;
    let gen_max_length = read_pos_usize(file, "stt.cohere_v2.generation.max_length")?;
    let eos_id = file.kv_i32("tokenizer.ggml.eos_token_id")?;
    let bos_id = file.kv_i32("tokenizer.ggml.bos_token_id")?;
    let pad_id = file.kv_i32("tokenizer.ggml.padding_token_id")?;
    let unk_id = file.kv_i32("tokenizer.ggml.unknown_token_id")?;

    let prompt_prefix_ids = file.kv_i32_array("stt.cohere_v2.prompt.prefix_token_ids")?;
    let prompt_languages = file
        .kv_str_array("stt.cohere_v2.prompt.languages")?
        .to_vec();
    let prompt_language_ids = file.kv_i32_array("stt.cohere_v2.prompt.language_token_ids")?;
    let prompt_auto_language_id = file.kv_i32("stt.cohere_v2.prompt.auto_language_token_id")?;
    let prompt_styles = file
        .kv_str_array("stt.cohere_v2.prompt.transcript_styles")?
        .to_vec();
    let prompt_style_ids = file.kv_i32_array("stt.cohere_v2.prompt.transcript_style_token_ids")?;
    let prompt_default_style = file
        .kv_str("stt.cohere_v2.prompt.default_transcript_style")?
        .to_string();
    let no_space_languages = file
        .kv_str_array("stt.cohere_v2.no_space_languages")?
        .to_vec();

    if prompt_languages.len() != prompt_language_ids.len()
        || prompt_styles.len() != prompt_style_ids.len()
        || gen_max_length < prompt_prefix_ids.len() + 3
    {
        return Err(RoarError::bad_file("cohere: invalid prompt metadata"));
    }

    let chunk_max_audio_clip_s = file.kv_f32("stt.cohere_v2.chunk.max_audio_clip_s")?;
    let chunk_overlap_s = file.kv_f32("stt.cohere_v2.chunk.overlap_s")?;
    let chunk_energy_window = file
        .kv_i32("stt.cohere_v2.chunk.energy_window_samples")?
        .max(1) as usize;

    let fe_sample_rate = read_pos_usize(file, "stt.frontend.sample_rate")?;
    let fe_hop_length = read_pos_usize(file, "stt.frontend.hop_length")?;

    Ok(HParams {
        enc_n_layers,
        enc_d_model,
        enc_n_heads,
        enc_head_dim,
        enc_d_ff,
        enc_mlp_bias,
        enc_ffn_scale,
        enc_rms_eps,
        enc_attn_out_bias,
        enc_rope_theta,
        enc_max_pos,
        enc_conv_kernel,
        enc_conv_bias,
        enc_bn_eps,
        sub_factor,
        sub_n_stages,
        sub_channels,
        sub_kernel,
        sub_stride,
        n_mels,
        dec_n_layers,
        dec_d_model,
        dec_n_heads,
        dec_n_kv_heads,
        dec_head_dim,
        dec_d_ff,
        dec_rms_eps,
        dec_rope_theta,
        dec_max_pos,
        vocab_size,
        decoder_start_token_id,
        gen_max_length,
        eos_id,
        bos_id,
        pad_id,
        unk_id,
        prompt_prefix_ids,
        prompt_languages,
        prompt_language_ids,
        prompt_auto_language_id,
        prompt_styles,
        prompt_style_ids,
        prompt_default_style,
        no_space_languages,
        chunk_max_audio_clip_s,
        chunk_overlap_s,
        chunk_energy_window,
        fe_sample_rate,
        fe_hop_length,
    })
}

/// Zero-copy linear weight descriptor pointing into an mmap-backed `GgufFile`.
/// GGML dims are `[k, n]`, corresponding to row-major `[n, k]`.
#[derive(Debug, Clone)]
pub struct LinearWeight {
    pub name: String,
    pub dtype: GgmlType,
    pub k: usize,
    pub n: usize,
}

impl LinearWeight {
    pub fn validate(file: &GgufFile, name: &str, k: usize, n: usize) -> RoarResult<Self> {
        let info = file
            .tensor_info(name)
            .ok_or_else(|| RoarError::bad_file(format!("cohere: missing tensor '{name}'")))?;
        let expected = [k as u64, n as u64];
        if info.dims != expected {
            return Err(RoarError::bad_file(format!(
                "cohere: tensor '{name}' shape mismatch: got {:?}, expected {:?}",
                info.dims, expected
            )));
        }
        match info.dtype {
            GgmlType::Q8_0 => {
                if !k.is_multiple_of(32) {
                    return Err(RoarError::bad_file(format!(
                        "cohere: Q8_0 tensor '{name}' k={k} not divisible by 32"
                    )));
                }
            }
            GgmlType::F32 | GgmlType::F16 | GgmlType::BF16 => {}
            other => {
                return Err(RoarError::bad_file(format!(
                    "cohere: unsupported dtype {other:?} for linear tensor '{name}'"
                )));
            }
        }
        // Validate backing slice bounds and alignment once at load time.
        let bytes = file.tensor_bytes(name)?;
        if cfg!(not(target_endian = "little")) {
            return Err(RoarError::bad_file("cohere: big-endian host unsupported"));
        }
        match info.dtype {
            GgmlType::F32 if !(bytes.as_ptr() as usize).is_multiple_of(4) => {
                return Err(RoarError::bad_file(format!(
                    "cohere: F32 tensor '{name}' is not 4-byte aligned"
                )));
            }
            GgmlType::F16 | GgmlType::BF16 if !(bytes.as_ptr() as usize).is_multiple_of(2) => {
                return Err(RoarError::bad_file(format!(
                    "cohere: F16/BF16 tensor '{name}' is not 2-byte aligned"
                )));
            }
            _ => {}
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

    pub fn linear(
        &self,
        file: &GgufFile,
        pool: &CpuPool,
        x_f32: &[f32],
        x_q8: &QuantizedMatrix,
        bias: Option<&[f32]>,
        m: usize,
        out: &mut [f32],
    ) {
        let bytes = file
            .tensor_bytes(&self.name)
            .expect("validated tensor must exist");
        match self.dtype {
            GgmlType::Q8_0 => {
                kernels::linear_q8_0_prequant(pool, x_q8, bytes, bias, self.n, out);
            }
            GgmlType::F32 => {
                let w = unsafe {
                    std::slice::from_raw_parts(bytes.as_ptr().cast::<f32>(), self.n * self.k)
                };
                kernels::linear_f32(pool, x_f32, w, bias, m, self.k, self.n, out);
            }
            GgmlType::F16 => {
                let w = unsafe {
                    std::slice::from_raw_parts(bytes.as_ptr().cast::<u16>(), self.n * self.k)
                };
                kernels::linear_f16(pool, x_f32, w, bias, m, self.k, self.n, out);
            }
            GgmlType::BF16 => {
                let w = unsafe {
                    std::slice::from_raw_parts(bytes.as_ptr().cast::<u16>(), self.n * self.k)
                };
                kernels::linear_bf16(pool, x_f32, w, bias, m, self.k, self.n, out);
            }
            _ => unreachable!("validated dtype"),
        }
    }

    pub fn embed_lookup(&self, file: &GgufFile, token_id: usize, out: &mut [f32]) {
        assert!(token_id < self.n, "token_id {token_id} out of range {}", self.n);
        let bytes = file
            .tensor_bytes(&self.name)
            .expect("validated tensor must exist");
        match self.dtype {
            GgmlType::Q8_0 => kernels::embed_lookup_q8_0(bytes, token_id, self.k, out),
            GgmlType::F32 => {
                let w = unsafe {
                    std::slice::from_raw_parts(bytes.as_ptr().cast::<f32>(), self.n * self.k)
                };
                kernels::embed_lookup_f32(w, token_id, self.k, out);
            }
            GgmlType::F16 => {
                let w = unsafe {
                    std::slice::from_raw_parts(bytes.as_ptr().cast::<u16>(), self.n * self.k)
                };
                kernels::embed_lookup_f16(w, token_id, self.k, out);
            }
            GgmlType::BF16 => {
                let w = unsafe {
                    std::slice::from_raw_parts(bytes.as_ptr().cast::<u16>(), self.n * self.k)
                };
                kernels::embed_lookup_bf16(w, token_id, self.k, out);
            }
            _ => unreachable!("validated dtype"),
        }
    }
}

fn load_f32(file: &GgufFile, name: &str, expected_dims: &[u64]) -> RoarResult<Vec<f32>> {
    let info = file
        .tensor_info(name)
        .ok_or_else(|| RoarError::bad_file(format!("cohere: missing tensor '{name}'")))?;
    if info.dims != expected_dims {
        return Err(RoarError::bad_file(format!(
            "cohere: tensor '{name}' shape mismatch: got {:?}, expected {:?}",
            info.dims, expected_dims
        )));
    }
    file.tensor_f32(name)
}

pub struct PreEncodeWeights {
    pub conv0_w: Vec<f32>,
    pub conv0_b: Vec<f32>,
    pub dw_w: Vec<Vec<f32>>,
    pub dw_b: Vec<Vec<f32>>,
    pub pw_w: Vec<Vec<f32>>,
    pub pw_b: Vec<Vec<f32>>,
    pub out_w: LinearWeight,
    pub out_b: Vec<f32>,
}

pub struct EncBlockWeights {
    pub norm_ff1_w: Vec<f32>,
    pub ff1_gate_w: LinearWeight,
    pub ff1_up_w: LinearWeight,
    pub ff1_gate_b: Option<Vec<f32>>,
    pub ff1_up_b: Option<Vec<f32>>,
    pub ff1_down_w: LinearWeight,
    pub ff1_down_b: Option<Vec<f32>>,

    pub norm_attn_w: Vec<f32>,
    pub attn_q_w: LinearWeight,
    pub attn_k_w: LinearWeight,
    pub attn_v_w: LinearWeight,
    pub attn_out_w: LinearWeight,
    pub attn_out_b: Option<Vec<f32>>,
    pub attn_q_norm: Vec<f32>,
    pub attn_k_norm: Vec<f32>,

    pub norm_conv_w: Vec<f32>,
    pub conv_pw1_w: LinearWeight,
    pub conv_pw1_b: Option<Vec<f32>>,
    pub conv_dw_w: Vec<f32>,
    pub conv_dw_b: Vec<f32>,
    pub conv_bn_alpha: Vec<f32>,
    pub conv_bn_beta: Vec<f32>,
    pub conv_pw2_w: LinearWeight,
    pub conv_pw2_b: Option<Vec<f32>>,

    pub norm_ff2_w: Vec<f32>,
    pub ff2_gate_w: LinearWeight,
    pub ff2_up_w: LinearWeight,
    pub ff2_gate_b: Option<Vec<f32>>,
    pub ff2_up_b: Option<Vec<f32>>,
    pub ff2_down_w: LinearWeight,
    pub ff2_down_b: Option<Vec<f32>>,
}

pub struct DecBlockWeights {
    pub norm_self_w: Vec<f32>,
    pub self_q_w: LinearWeight,
    pub self_k_w: LinearWeight,
    pub self_v_w: LinearWeight,
    pub self_out_w: LinearWeight,
    pub self_q_norm: Vec<f32>,
    pub self_k_norm: Vec<f32>,

    pub norm_cross_w: Vec<f32>,
    pub cross_q_w: LinearWeight,
    pub cross_k_w: LinearWeight,
    pub cross_v_w: LinearWeight,
    pub cross_out_w: LinearWeight,
    pub cross_q_norm: Vec<f32>,
    pub cross_k_norm: Vec<f32>,

    pub norm_ff_w: Vec<f32>,
    pub ff_gate_w: LinearWeight,
    pub ff_up_w: LinearWeight,
    pub ff_down_w: LinearWeight,
}

pub struct CohereWeights {
    pub pre_encode: PreEncodeWeights,
    pub enc_blocks: Vec<EncBlockWeights>,
    pub enc_final_norm: Vec<f32>,
    pub enc_dec_proj: LinearWeight,

    pub dec_embed: LinearWeight,
    pub dec_blocks: Vec<DecBlockWeights>,
    pub dec_final_norm: Vec<f32>,
}

impl CohereWeights {
    pub fn load(file: &GgufFile, hp: &HParams) -> RoarResult<Self> {
        let d = hp.enc_d_model;
        let d_ff = hp.enc_d_ff;
        let hd = hp.enc_head_dim;
        let sc = hp.sub_channels;
        let sk = hp.sub_kernel;
        let f_out = subsample_length(hp.n_mels, hp);
        let n_dw = hp.sub_n_stages - 1;

        let conv0_w = load_f32(
            file,
            "enc.pre_encode.conv.0.weight",
            &[sk as u64, sk as u64, 1, sc as u64],
        )?;
        let conv0_b = load_f32(file, "enc.pre_encode.conv.0.bias", &[sc as u64])?;
        let mut dw_w = Vec::with_capacity(n_dw);
        let mut dw_b = Vec::with_capacity(n_dw);
        let mut pw_w = Vec::with_capacity(n_dw);
        let mut pw_b = Vec::with_capacity(n_dw);
        for st in 0..n_dw {
            let dw_pfx = format!("enc.pre_encode.conv.{}", 2 + 3 * st);
            let pw_pfx = format!("enc.pre_encode.conv.{}", 3 + 3 * st);
            dw_w.push(load_f32(
                file,
                &format!("{dw_pfx}.weight"),
                &[sk as u64, sk as u64, 1, sc as u64],
            )?);
            dw_b.push(load_f32(file, &format!("{dw_pfx}.bias"), &[sc as u64])?);
            pw_w.push(load_f32(
                file,
                &format!("{pw_pfx}.weight"),
                &[1, 1, sc as u64, sc as u64],
            )?);
            pw_b.push(load_f32(file, &format!("{pw_pfx}.bias"), &[sc as u64])?);
        }
        let out_w = LinearWeight::validate(file, "enc.pre_encode.out.weight", f_out * sc, d)?;
        let out_b = load_f32(file, "enc.pre_encode.out.bias", &[d as u64])?;
        let pre_encode = PreEncodeWeights {
            conv0_w,
            conv0_b,
            dw_w,
            dw_b,
            pw_w,
            pw_b,
            out_w,
            out_b,
        };

        let mut enc_blocks = Vec::with_capacity(hp.enc_n_layers);
        for i in 0..hp.enc_n_layers {
            let p = format!("enc.blocks.{i}.");

            let norm_ff1_w = load_f32(file, &format!("{p}norm_ff1.weight"), &[d as u64])?;
            let ff1_gate_w =
                LinearWeight::validate(file, &format!("{p}ff1.gate_proj.weight"), d, d_ff)?;
            let ff1_up_w =
                LinearWeight::validate(file, &format!("{p}ff1.up_proj.weight"), d, d_ff)?;
            let ff1_down_w =
                LinearWeight::validate(file, &format!("{p}ff1.down_proj.weight"), d_ff, d)?;
            let (ff1_gate_b, ff1_up_b, ff1_down_b) = if hp.enc_mlp_bias {
                (
                    Some(load_f32(
                        file,
                        &format!("{p}ff1.gate_proj.bias"),
                        &[d_ff as u64],
                    )?),
                    Some(load_f32(
                        file,
                        &format!("{p}ff1.up_proj.bias"),
                        &[d_ff as u64],
                    )?),
                    Some(load_f32(
                        file,
                        &format!("{p}ff1.down_proj.bias"),
                        &[d as u64],
                    )?),
                )
            } else {
                (None, None, None)
            };

            let norm_attn_w = load_f32(file, &format!("{p}norm_attn.weight"), &[d as u64])?;
            let attn_q_w =
                LinearWeight::validate(file, &format!("{p}attn.linear_q.weight"), d, d)?;
            let attn_k_w =
                LinearWeight::validate(file, &format!("{p}attn.linear_k.weight"), d, d)?;
            let attn_v_w =
                LinearWeight::validate(file, &format!("{p}attn.linear_v.weight"), d, d)?;
            let attn_out_w =
                LinearWeight::validate(file, &format!("{p}attn.linear_out.weight"), d, d)?;
            let attn_out_b = if hp.enc_attn_out_bias {
                Some(load_f32(
                    file,
                    &format!("{p}attn.linear_out.bias"),
                    &[d as u64],
                )?)
            } else {
                None
            };
            let attn_q_norm = load_f32(file, &format!("{p}attn.q_norm.weight"), &[hd as u64])?;
            let attn_k_norm = load_f32(file, &format!("{p}attn.k_norm.weight"), &[hd as u64])?;

            let norm_conv_w = load_f32(file, &format!("{p}norm_conv.weight"), &[d as u64])?;
            let conv_pw1_w =
                LinearWeight::validate(file, &format!("{p}conv.pointwise1.weight"), d, 2 * d)?;
            let conv_dw_w = load_f32(
                file,
                &format!("{p}conv.depthwise.weight"),
                &[hp.enc_conv_kernel as u64, 1, d as u64],
            )?;
            let conv_pw2_w =
                LinearWeight::validate(file, &format!("{p}conv.pointwise2.weight"), d, d)?;
            let (conv_pw1_b, conv_dw_b, conv_pw2_b) = if hp.enc_conv_bias {
                (
                    Some(load_f32(
                        file,
                        &format!("{p}conv.pointwise1.bias"),
                        &[(2 * d) as u64],
                    )?),
                    load_f32(file, &format!("{p}conv.depthwise.bias"), &[d as u64])?,
                    Some(load_f32(
                        file,
                        &format!("{p}conv.pointwise2.bias"),
                        &[d as u64],
                    )?),
                )
            } else {
                (None, vec![0.0f32; d], None)
            };

            let bn_w = load_f32(file, &format!("{p}conv.bn.weight"), &[d as u64])?;
            let bn_b = load_f32(file, &format!("{p}conv.bn.bias"), &[d as u64])?;
            let bn_rm = load_f32(file, &format!("{p}conv.bn.running_mean"), &[d as u64])?;
            let bn_rv = load_f32(file, &format!("{p}conv.bn.running_var"), &[d as u64])?;
            let mut conv_bn_alpha = vec![0.0f32; d];
            let mut conv_bn_beta = vec![0.0f32; d];
            let eps = hp.enc_bn_eps;
            for c in 0..d {
                let invstd = 1.0f32 / (bn_rv[c] + eps).sqrt();
                let a = invstd * bn_w[c];
                conv_bn_alpha[c] = a;
                conv_bn_beta[c] = bn_b[c] - bn_rm[c] * a;
            }

            let norm_ff2_w = load_f32(file, &format!("{p}norm_ff2.weight"), &[d as u64])?;
            let ff2_gate_w =
                LinearWeight::validate(file, &format!("{p}ff2.gate_proj.weight"), d, d_ff)?;
            let ff2_up_w =
                LinearWeight::validate(file, &format!("{p}ff2.up_proj.weight"), d, d_ff)?;
            let ff2_down_w =
                LinearWeight::validate(file, &format!("{p}ff2.down_proj.weight"), d_ff, d)?;
            let (ff2_gate_b, ff2_up_b, ff2_down_b) = if hp.enc_mlp_bias {
                (
                    Some(load_f32(
                        file,
                        &format!("{p}ff2.gate_proj.bias"),
                        &[d_ff as u64],
                    )?),
                    Some(load_f32(
                        file,
                        &format!("{p}ff2.up_proj.bias"),
                        &[d_ff as u64],
                    )?),
                    Some(load_f32(
                        file,
                        &format!("{p}ff2.down_proj.bias"),
                        &[d as u64],
                    )?),
                )
            } else {
                (None, None, None)
            };

            enc_blocks.push(EncBlockWeights {
                norm_ff1_w,
                ff1_gate_w,
                ff1_up_w,
                ff1_gate_b,
                ff1_up_b,
                ff1_down_w,
                ff1_down_b,
                norm_attn_w,
                attn_q_w,
                attn_k_w,
                attn_v_w,
                attn_out_w,
                attn_out_b,
                attn_q_norm,
                attn_k_norm,
                norm_conv_w,
                conv_pw1_w,
                conv_pw1_b,
                conv_dw_w,
                conv_dw_b,
                conv_bn_alpha,
                conv_bn_beta,
                conv_pw2_w,
                conv_pw2_b,
                norm_ff2_w,
                ff2_gate_w,
                ff2_up_w,
                ff2_gate_b,
                ff2_up_b,
                ff2_down_w,
                ff2_down_b,
            });
        }

        let enc_final_norm = load_f32(file, "enc.final_norm.weight", &[d as u64])?;
        let enc_dec_proj = LinearWeight::validate(file, "enc_dec_proj.weight", d, hp.dec_d_model)?;

        let dm = hp.dec_d_model;
        let dec_dff = hp.dec_d_ff;
        let dec_hd = hp.dec_head_dim;
        let kv_dim = hp.dec_n_kv_heads * dec_hd;

        let dec_embed =
            LinearWeight::validate(file, "dec.embed.token.weight", dm, hp.vocab_size)?;
        let mut dec_blocks = Vec::with_capacity(hp.dec_n_layers);
        for l in 0..hp.dec_n_layers {
            let p = format!("dec.blocks.{l}.");
            dec_blocks.push(DecBlockWeights {
                norm_self_w: load_f32(file, &format!("{p}norm_self.weight"), &[dm as u64])?,
                self_q_w: LinearWeight::validate(
                    file,
                    &format!("{p}self_attn.q.weight"),
                    dm,
                    dm,
                )?,
                self_k_w: LinearWeight::validate(
                    file,
                    &format!("{p}self_attn.k.weight"),
                    dm,
                    kv_dim,
                )?,
                self_v_w: LinearWeight::validate(
                    file,
                    &format!("{p}self_attn.v.weight"),
                    dm,
                    kv_dim,
                )?,
                self_out_w: LinearWeight::validate(
                    file,
                    &format!("{p}self_attn.out.weight"),
                    dm,
                    dm,
                )?,
                self_q_norm: load_f32(
                    file,
                    &format!("{p}self_attn.q_norm.weight"),
                    &[dec_hd as u64],
                )?,
                self_k_norm: load_f32(
                    file,
                    &format!("{p}self_attn.k_norm.weight"),
                    &[dec_hd as u64],
                )?,
                norm_cross_w: load_f32(file, &format!("{p}norm_cross.weight"), &[dm as u64])?,
                cross_q_w: LinearWeight::validate(
                    file,
                    &format!("{p}cross_attn.q.weight"),
                    dm,
                    dm,
                )?,
                cross_k_w: LinearWeight::validate(
                    file,
                    &format!("{p}cross_attn.k.weight"),
                    dm,
                    dm,
                )?,
                cross_v_w: LinearWeight::validate(
                    file,
                    &format!("{p}cross_attn.v.weight"),
                    dm,
                    dm,
                )?,
                cross_out_w: LinearWeight::validate(
                    file,
                    &format!("{p}cross_attn.out.weight"),
                    dm,
                    dm,
                )?,
                cross_q_norm: load_f32(
                    file,
                    &format!("{p}cross_attn.q_norm.weight"),
                    &[dec_hd as u64],
                )?,
                cross_k_norm: load_f32(
                    file,
                    &format!("{p}cross_attn.k_norm.weight"),
                    &[dec_hd as u64],
                )?,
                norm_ff_w: load_f32(file, &format!("{p}norm_ff.weight"), &[dm as u64])?,
                ff_gate_w: LinearWeight::validate(
                    file,
                    &format!("{p}ffn.gate_proj.weight"),
                    dm,
                    dec_dff,
                )?,
                ff_up_w: LinearWeight::validate(
                    file,
                    &format!("{p}ffn.up_proj.weight"),
                    dm,
                    dec_dff,
                )?,
                ff_down_w: LinearWeight::validate(
                    file,
                    &format!("{p}ffn.down_proj.weight"),
                    dec_dff,
                    dm,
                )?,
            });
        }
        let dec_final_norm = load_f32(file, "dec.final_norm.weight", &[dm as u64])?;

        Ok(Self {
            pre_encode,
            enc_blocks,
            enc_final_norm,
            enc_dec_proj,
            dec_embed,
            dec_blocks,
            dec_final_norm,
        })
    }
}
