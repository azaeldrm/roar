use roar_core::gguf::{GgmlType, GgufFile, GgufMeta};
use roar_core::text::Tokenizer;
use roar_core::{RoarError, RoarResult};

use crate::kernels::{self, QuantizedMatrix};
use crate::pool::CpuPool;

/// OpenAI Whisper hyperparameters parsed from GGUF metadata.
#[derive(Debug, Clone)]
pub struct WhisperHParams {
    // Encoder
    pub enc_n_layers: usize,
    pub enc_d_model: usize,
    pub enc_n_heads: usize,
    pub enc_head_dim: usize,
    pub enc_ffn_dim: usize,
    pub enc_num_mel_bins: usize,
    pub enc_max_source_positions: usize,

    // Decoder
    pub dec_n_layers: usize,
    pub dec_d_model: usize,
    pub dec_n_heads: usize,
    pub dec_head_dim: usize,
    pub dec_ffn_dim: usize,
    pub dec_max_target_positions: usize,
    pub dec_vocab_size: usize,

    // Token IDs & suppression
    pub decoder_start_token_id: i32,
    pub no_timestamps_token_id: i32,
    pub sot_token_id: i32,
    pub transcribe_token_id: i32,
    pub translate_token_id: i32,
    pub prev_sot_token_id: i32,
    pub suppress_tokens: Vec<i32>,
    pub begin_suppress_tokens: Vec<i32>,

    // Capabilities
    pub cap_lang_detect: bool,
    pub cap_translate: bool,

    // Frontend
    pub fe_num_mels: usize,
    pub fe_sample_rate: usize,
    pub fe_n_fft: usize,
    pub fe_win_length: usize,
    pub fe_hop_length: usize,
    pub fe_n_samples: usize,
    pub fe_nb_max_frames: usize,
}

fn read_pos_usize(file: &GgufFile, key: &str) -> RoarResult<usize> {
    let v = file.kv_i32(key)?;
    if v <= 0 {
        return Err(RoarError::bad_file(format!(
            "whisper: expected positive integer for '{key}', got {v}"
        )));
    }
    Ok(v as usize)
}

fn read_opt_i32(file: &GgufFile, key: &str, default: i32) -> RoarResult<i32> {
    if file.has_kv(key) {
        file.kv_i32(key)
    } else {
        Ok(default)
    }
}

fn read_opt_usize(file: &GgufFile, key: &str, default: usize) -> RoarResult<usize> {
    if file.has_kv(key) {
        let v = file.kv_i32(key)?;
        if v <= 0 {
            Ok(default)
        } else {
            Ok(v as usize)
        }
    } else {
        Ok(default)
    }
}

fn read_opt_bool(file: &GgufFile, key: &str, default: bool) -> RoarResult<bool> {
    if file.has_kv(key) {
        file.kv_bool(key)
    } else {
        Ok(default)
    }
}

fn read_opt_i32_array(file: &GgufFile, key: &str) -> RoarResult<Vec<i32>> {
    if file.has_kv(key) {
        file.kv_i32_array(key)
    } else {
        Ok(Vec::new())
    }
}

pub fn read_hparams(file: &GgufFile) -> RoarResult<WhisperHParams> {
    let enc_n_layers = read_pos_usize(file, "stt.whisper.encoder.n_layers")?;
    let enc_d_model = read_pos_usize(file, "stt.whisper.encoder.d_model")?;
    let enc_n_heads = read_pos_usize(file, "stt.whisper.encoder.n_heads")?;
    let enc_ffn_dim = read_pos_usize(file, "stt.whisper.encoder.ffn_dim")?;
    let enc_num_mel_bins = read_pos_usize(file, "stt.whisper.encoder.num_mel_bins")?;
    let enc_max_source_positions =
        read_pos_usize(file, "stt.whisper.encoder.max_source_positions")?;
    let enc_act = file.kv_str("stt.whisper.encoder.activation")?;

    let dec_n_layers = read_pos_usize(file, "stt.whisper.decoder.n_layers")?;
    let dec_d_model = read_pos_usize(file, "stt.whisper.decoder.d_model")?;
    let dec_n_heads = read_pos_usize(file, "stt.whisper.decoder.n_heads")?;
    let dec_ffn_dim = read_pos_usize(file, "stt.whisper.decoder.ffn_dim")?;
    let dec_max_target_positions =
        read_pos_usize(file, "stt.whisper.decoder.max_target_positions")?;
    let dec_vocab_size = read_pos_usize(file, "stt.whisper.decoder.vocab_size")?;
    let dec_act = file.kv_str("stt.whisper.decoder.activation")?;

    let tie_emb = read_opt_bool(file, "stt.whisper.decoder.tie_word_embeddings", true)?;
    let scale_emb = read_opt_bool(file, "stt.whisper.decoder.scale_embedding", false)?;

    if !enc_d_model.is_multiple_of(enc_n_heads) {
        return Err(RoarError::bad_file(
            "whisper: encoder d_model not divisible by n_heads",
        ));
    }
    if !dec_d_model.is_multiple_of(dec_n_heads) {
        return Err(RoarError::bad_file(
            "whisper: decoder d_model not divisible by n_heads",
        ));
    }
    if enc_d_model != dec_d_model {
        return Err(RoarError::bad_file(
            "whisper: encoder and decoder d_model mismatch",
        ));
    }
    if enc_act != "gelu" || dec_act != "gelu" {
        return Err(RoarError::bad_file(format!(
            "whisper: only 'gelu' activation supported (enc='{enc_act}', dec='{dec_act}')"
        )));
    }
    if !tie_emb {
        return Err(RoarError::bad_file(
            "whisper: tie_word_embeddings=false is not supported",
        ));
    }
    if scale_emb {
        return Err(RoarError::bad_file(
            "whisper: scale_embedding=true is not supported",
        ));
    }

    let decoder_start_token_id = file.kv_i32("stt.whisper.decoder_start_token_id")?;
    let no_timestamps_token_id = file.kv_i32("stt.whisper.no_timestamps_token_id")?;
    let mut sot_token_id = read_opt_i32(file, "stt.whisper.sot_token_id", -1)?;
    if sot_token_id < 0 {
        sot_token_id = decoder_start_token_id;
    }
    let transcribe_token_id = read_opt_i32(file, "stt.whisper.transcribe_token_id", -1)?;
    let translate_token_id = read_opt_i32(file, "stt.whisper.translate_token_id", -1)?;
    let prev_sot_token_id = read_opt_i32(file, "stt.whisper.prev_sot_token_id", -1)?;

    let suppress_tokens = read_opt_i32_array(file, "stt.whisper.suppress_tokens")?;
    let begin_suppress_tokens = read_opt_i32_array(file, "stt.whisper.begin_suppress_tokens")?;

    let cap_lang_detect = read_opt_bool(file, "stt.capability.lang_detect", true)?;
    let cap_translate = read_opt_bool(file, "stt.capability.translate", false)?;

    let fe_num_mels = read_pos_usize(file, "stt.frontend.num_mels")?;
    let fe_sample_rate = read_pos_usize(file, "stt.frontend.sample_rate")?;
    let fe_n_fft = read_pos_usize(file, "stt.frontend.n_fft")?;
    let fe_win_length = read_pos_usize(file, "stt.frontend.win_length")?;
    let fe_hop_length = read_pos_usize(file, "stt.frontend.hop_length")?;
    let fe_n_samples = read_opt_usize(file, "stt.frontend.n_samples", 480_000)?;
    let fe_nb_max_frames = read_opt_usize(file, "stt.frontend.nb_max_frames", 3000)?;

    if fe_num_mels != enc_num_mel_bins {
        return Err(RoarError::bad_file(
            "whisper: frontend num_mels != encoder num_mel_bins",
        ));
    }
    if fe_win_length != fe_n_fft {
        return Err(RoarError::bad_file(
            "whisper: frontend win_length != n_fft",
        ));
    }

    Ok(WhisperHParams {
        enc_n_layers,
        enc_d_model,
        enc_n_heads,
        enc_head_dim: enc_d_model / enc_n_heads,
        enc_ffn_dim,
        enc_num_mel_bins,
        enc_max_source_positions,
        dec_n_layers,
        dec_d_model,
        dec_n_heads,
        dec_head_dim: dec_d_model / dec_n_heads,
        dec_ffn_dim,
        dec_max_target_positions,
        dec_vocab_size,
        decoder_start_token_id,
        no_timestamps_token_id,
        sot_token_id,
        transcribe_token_id,
        translate_token_id,
        prev_sot_token_id,
        suppress_tokens,
        begin_suppress_tokens,
        cap_lang_detect,
        cap_translate,
        fe_num_mels,
        fe_sample_rate,
        fe_n_fft,
        fe_win_length,
        fe_hop_length,
        fe_n_samples,
        fe_nb_max_frames,
    })
}

/// Resolve supported languages and `<|lang|>` token IDs from GGUF metadata.
pub fn load_lang_table(
    file: &GgufFile,
    tok: &Tokenizer,
    is_multilingual: bool,
) -> RoarResult<(Vec<String>, Vec<i32>)> {
    if !file.has_kv("general.languages") {
        return Ok((Vec::new(), Vec::new()));
    }
    let raw = file.kv_str_array("general.languages")?;
    let mut codes = Vec::with_capacity(raw.len());
    let mut ids = Vec::with_capacity(if is_multilingual { raw.len() } else { 0 });
    for code in raw {
        if code.is_empty() {
            continue;
        }
        codes.push(code.clone());
        if !is_multilingual {
            continue;
        }
        let piece = format!("<|{code}|>");
        let id = tok.find(&piece).ok_or_else(|| {
            RoarError::bad_file(format!(
                "whisper: language '{code}' has no '{piece}' token in tokenizer vocab"
            ))
        })?;
        ids.push(id);
    }
    Ok((codes, ids))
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
            .ok_or_else(|| RoarError::bad_file(format!("whisper: missing tensor '{name}'")))?;
        let expected = [k as u64, n as u64];
        if info.dims != expected {
            return Err(RoarError::bad_file(format!(
                "whisper: tensor '{name}' shape mismatch: got {:?}, expected {:?}",
                info.dims, expected
            )));
        }
        match info.dtype {
            GgmlType::Q8_0 => {
                if !k.is_multiple_of(32) {
                    return Err(RoarError::bad_file(format!(
                        "whisper: Q8_0 tensor '{name}' k={k} not divisible by 32"
                    )));
                }
            }
            GgmlType::F32 | GgmlType::F16 | GgmlType::BF16 => {}
            other => {
                return Err(RoarError::bad_file(format!(
                    "whisper: unsupported dtype {other:?} for linear tensor '{name}'"
                )));
            }
        }
        if cfg!(not(target_endian = "little")) {
            return Err(RoarError::bad_file("whisper: big-endian host unsupported"));
        }
        let bytes = file.tensor_bytes(name)?;
        match info.dtype {
            GgmlType::F32 if !(bytes.as_ptr() as usize).is_multiple_of(4) => {
                return Err(RoarError::bad_file(format!(
                    "whisper: F32 tensor '{name}' is not 4-byte aligned"
                )));
            }
            GgmlType::F16 | GgmlType::BF16 if !(bytes.as_ptr() as usize).is_multiple_of(2) => {
                return Err(RoarError::bad_file(format!(
                    "whisper: F16/BF16 tensor '{name}' is not 2-byte aligned"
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
                kernels::linear_f16_bytes(pool, x_f32, bytes, bias, m, self.k, self.n, out);
            }
            GgmlType::BF16 => {
                kernels::linear_bf16_bytes(pool, x_f32, bytes, bias, m, self.k, self.n, out);
            }
            _ => unreachable!("validated dtype"),
        }
    }

    /// Look up one embedding row `[dim]` (used for `dec.token_embd.weight`).
    pub fn embed_lookup(&self, file: &GgufFile, token_id: usize, out: &mut [f32]) {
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

fn load_f32_checked(file: &GgufFile, name: &str, expected_dims: &[u64]) -> RoarResult<Vec<f32>> {
    let info = file
        .tensor_info(name)
        .ok_or_else(|| RoarError::bad_file(format!("whisper: missing tensor '{name}'")))?;
    if info.dtype != GgmlType::F32 {
        return Err(RoarError::bad_file(format!(
            "whisper: expected F32 for '{name}', got {:?}",
            info.dtype
        )));
    }
    if info.dims != expected_dims {
        return Err(RoarError::bad_file(format!(
            "whisper: tensor '{name}' shape mismatch: got {:?}, expected {:?}",
            info.dims, expected_dims
        )));
    }
    file.tensor_f32(name)
}

pub struct EncBlock {
    pub norm_attn_w: Vec<f32>,
    pub norm_attn_b: Vec<f32>,
    pub attn_q_w: LinearWeight,
    pub attn_q_b: Vec<f32>,
    pub attn_k_w: LinearWeight,
    pub attn_v_w: LinearWeight,
    pub attn_v_b: Vec<f32>,
    pub attn_out_w: LinearWeight,
    pub attn_out_b: Vec<f32>,

    pub norm_ffn_w: Vec<f32>,
    pub norm_ffn_b: Vec<f32>,
    pub ffn_fc1_w: LinearWeight,
    pub ffn_fc1_b: Vec<f32>,
    pub ffn_fc2_w: LinearWeight,
    pub ffn_fc2_b: Vec<f32>,
}

pub struct DecBlock {
    pub norm_self_w: Vec<f32>,
    pub norm_self_b: Vec<f32>,
    pub self_q_w: LinearWeight,
    pub self_q_b: Vec<f32>,
    pub self_k_w: LinearWeight,
    pub self_v_w: LinearWeight,
    pub self_v_b: Vec<f32>,
    pub self_out_w: LinearWeight,
    pub self_out_b: Vec<f32>,

    pub norm_cross_w: Vec<f32>,
    pub norm_cross_b: Vec<f32>,
    pub cross_q_w: LinearWeight,
    pub cross_q_b: Vec<f32>,
    pub cross_k_w: LinearWeight,
    pub cross_v_w: LinearWeight,
    pub cross_v_b: Vec<f32>,
    pub cross_out_w: LinearWeight,
    pub cross_out_b: Vec<f32>,

    pub norm_ffn_w: Vec<f32>,
    pub norm_ffn_b: Vec<f32>,
    pub ffn_fc1_w: LinearWeight,
    pub ffn_fc1_b: Vec<f32>,
    pub ffn_fc2_w: LinearWeight,
    pub ffn_fc2_b: Vec<f32>,
}

pub struct WhisperWeights {
    // Conv1d stem: conv0 stored flat as [c_out, c_in, 3];
    // conv1 reordered once at load to [c_out, 3, c_in] for zero-transpose strided GEMM.
    pub conv0_w: Vec<f32>,
    pub conv0_b: Vec<f32>,
    pub conv1_w_tci: Vec<f32>,
    pub conv1_b: Vec<f32>,

    // Encoder top
    pub enc_pos_emb: Vec<f32>,
    pub enc_final_norm_w: Vec<f32>,
    pub enc_final_norm_b: Vec<f32>,
    pub enc_blocks: Vec<EncBlock>,

    // Decoder top
    pub dec_token_embd: LinearWeight,
    pub dec_pos_emb: Vec<f32>,
    pub dec_final_norm_w: Vec<f32>,
    pub dec_final_norm_b: Vec<f32>,
    pub dec_blocks: Vec<DecBlock>,
}

impl WhisperWeights {
    pub fn load(file: &GgufFile, hp: &WhisperHParams) -> RoarResult<Self> {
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

        let conv0_w = load_f32_checked(file, "enc.conv.0.weight", &[3, mel_u, d_u])?;
        let conv0_b = load_f32_checked(file, "enc.conv.0.bias", &[d_u])?;
        let conv1_w_raw = load_f32_checked(file, "enc.conv.1.weight", &[3, d_u, d_u])?;
        let mut conv1_w_tci = vec![0.0f32; d * 3 * d];
        for oc in 0..d {
            for ic in 0..d {
                let src = (oc * d + ic) * 3;
                conv1_w_tci[(oc * 3) * d + ic] = conv1_w_raw[src];
                conv1_w_tci[(oc * 3 + 1) * d + ic] = conv1_w_raw[src + 1];
                conv1_w_tci[(oc * 3 + 2) * d + ic] = conv1_w_raw[src + 2];
            }
        }
        drop(conv1_w_raw);
        let conv1_b = load_f32_checked(file, "enc.conv.1.bias", &[d_u])?;

        let enc_pos_emb = load_f32_checked(file, "enc.pos_emb.weight", &[d_u, src_pos_u])?;
        let enc_final_norm_w = load_f32_checked(file, "enc.final_norm.weight", &[d_u])?;
        let enc_final_norm_b = load_f32_checked(file, "enc.final_norm.bias", &[d_u])?;

        let mut enc_blocks = Vec::with_capacity(hp.enc_n_layers);
        for i in 0..hp.enc_n_layers {
            enc_blocks.push(EncBlock {
                norm_attn_w: load_f32_checked(
                    file,
                    &format!("enc.blocks.{i}.norm_attn.weight"),
                    &[d_u],
                )?,
                norm_attn_b: load_f32_checked(
                    file,
                    &format!("enc.blocks.{i}.norm_attn.bias"),
                    &[d_u],
                )?,
                attn_q_w: LinearWeight::validate(
                    file,
                    &format!("enc.blocks.{i}.attn.q.weight"),
                    d,
                    d,
                )?,
                attn_q_b: load_f32_checked(file, &format!("enc.blocks.{i}.attn.q.bias"), &[d_u])?,
                attn_k_w: LinearWeight::validate(
                    file,
                    &format!("enc.blocks.{i}.attn.k.weight"),
                    d,
                    d,
                )?,
                attn_v_w: LinearWeight::validate(
                    file,
                    &format!("enc.blocks.{i}.attn.v.weight"),
                    d,
                    d,
                )?,
                attn_v_b: load_f32_checked(file, &format!("enc.blocks.{i}.attn.v.bias"), &[d_u])?,
                attn_out_w: LinearWeight::validate(
                    file,
                    &format!("enc.blocks.{i}.attn.out.weight"),
                    d,
                    d,
                )?,
                attn_out_b: load_f32_checked(
                    file,
                    &format!("enc.blocks.{i}.attn.out.bias"),
                    &[d_u],
                )?,
                norm_ffn_w: load_f32_checked(
                    file,
                    &format!("enc.blocks.{i}.norm_ffn.weight"),
                    &[d_u],
                )?,
                norm_ffn_b: load_f32_checked(
                    file,
                    &format!("enc.blocks.{i}.norm_ffn.bias"),
                    &[d_u],
                )?,
                ffn_fc1_w: LinearWeight::validate(
                    file,
                    &format!("enc.blocks.{i}.ffn.fc1.weight"),
                    d,
                    enc_ff,
                )?,
                ffn_fc1_b: load_f32_checked(
                    file,
                    &format!("enc.blocks.{i}.ffn.fc1.bias"),
                    &[enc_ff_u],
                )?,
                ffn_fc2_w: LinearWeight::validate(
                    file,
                    &format!("enc.blocks.{i}.ffn.fc2.weight"),
                    enc_ff,
                    d,
                )?,
                ffn_fc2_b: load_f32_checked(
                    file,
                    &format!("enc.blocks.{i}.ffn.fc2.bias"),
                    &[d_u],
                )?,
            });
        }

        let dec_token_embd = LinearWeight::validate(file, "dec.token_embd.weight", d, vocab)?;
        let dec_pos_emb = load_f32_checked(file, "dec.pos_emb.weight", &[d_u, tgt_pos_u])?;
        let dec_final_norm_w = load_f32_checked(file, "dec.final_norm.weight", &[d_u])?;
        let dec_final_norm_b = load_f32_checked(file, "dec.final_norm.bias", &[d_u])?;

        let mut dec_blocks = Vec::with_capacity(hp.dec_n_layers);
        for i in 0..hp.dec_n_layers {
            dec_blocks.push(DecBlock {
                norm_self_w: load_f32_checked(
                    file,
                    &format!("dec.blocks.{i}.norm_self.weight"),
                    &[d_u],
                )?,
                norm_self_b: load_f32_checked(
                    file,
                    &format!("dec.blocks.{i}.norm_self.bias"),
                    &[d_u],
                )?,
                self_q_w: LinearWeight::validate(
                    file,
                    &format!("dec.blocks.{i}.self_attn.q.weight"),
                    d,
                    d,
                )?,
                self_q_b: load_f32_checked(
                    file,
                    &format!("dec.blocks.{i}.self_attn.q.bias"),
                    &[d_u],
                )?,
                self_k_w: LinearWeight::validate(
                    file,
                    &format!("dec.blocks.{i}.self_attn.k.weight"),
                    d,
                    d,
                )?,
                self_v_w: LinearWeight::validate(
                    file,
                    &format!("dec.blocks.{i}.self_attn.v.weight"),
                    d,
                    d,
                )?,
                self_v_b: load_f32_checked(
                    file,
                    &format!("dec.blocks.{i}.self_attn.v.bias"),
                    &[d_u],
                )?,
                self_out_w: LinearWeight::validate(
                    file,
                    &format!("dec.blocks.{i}.self_attn.out.weight"),
                    d,
                    d,
                )?,
                self_out_b: load_f32_checked(
                    file,
                    &format!("dec.blocks.{i}.self_attn.out.bias"),
                    &[d_u],
                )?,
                norm_cross_w: load_f32_checked(
                    file,
                    &format!("dec.blocks.{i}.norm_cross.weight"),
                    &[d_u],
                )?,
                norm_cross_b: load_f32_checked(
                    file,
                    &format!("dec.blocks.{i}.norm_cross.bias"),
                    &[d_u],
                )?,
                cross_q_w: LinearWeight::validate(
                    file,
                    &format!("dec.blocks.{i}.cross_attn.q.weight"),
                    d,
                    d,
                )?,
                cross_q_b: load_f32_checked(
                    file,
                    &format!("dec.blocks.{i}.cross_attn.q.bias"),
                    &[d_u],
                )?,
                cross_k_w: LinearWeight::validate(
                    file,
                    &format!("dec.blocks.{i}.cross_attn.k.weight"),
                    d,
                    d,
                )?,
                cross_v_w: LinearWeight::validate(
                    file,
                    &format!("dec.blocks.{i}.cross_attn.v.weight"),
                    d,
                    d,
                )?,
                cross_v_b: load_f32_checked(
                    file,
                    &format!("dec.blocks.{i}.cross_attn.v.bias"),
                    &[d_u],
                )?,
                cross_out_w: LinearWeight::validate(
                    file,
                    &format!("dec.blocks.{i}.cross_attn.out.weight"),
                    d,
                    d,
                )?,
                cross_out_b: load_f32_checked(
                    file,
                    &format!("dec.blocks.{i}.cross_attn.out.bias"),
                    &[d_u],
                )?,
                norm_ffn_w: load_f32_checked(
                    file,
                    &format!("dec.blocks.{i}.norm_ffn.weight"),
                    &[d_u],
                )?,
                norm_ffn_b: load_f32_checked(
                    file,
                    &format!("dec.blocks.{i}.norm_ffn.bias"),
                    &[d_u],
                )?,
                ffn_fc1_w: LinearWeight::validate(
                    file,
                    &format!("dec.blocks.{i}.ffn.fc1.weight"),
                    d,
                    dec_ff,
                )?,
                ffn_fc1_b: load_f32_checked(
                    file,
                    &format!("dec.blocks.{i}.ffn.fc1.bias"),
                    &[dec_ff_u],
                )?,
                ffn_fc2_w: LinearWeight::validate(
                    file,
                    &format!("dec.blocks.{i}.ffn.fc2.weight"),
                    dec_ff,
                    d,
                )?,
                ffn_fc2_b: load_f32_checked(
                    file,
                    &format!("dec.blocks.{i}.ffn.fc2.bias"),
                    &[d_u],
                )?,
            });
        }

        Ok(Self {
            conv0_w,
            conv0_b,
            conv1_w_tci,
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
}
