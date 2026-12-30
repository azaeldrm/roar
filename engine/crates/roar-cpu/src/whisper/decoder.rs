use roar_core::cancel::CancelCheck;
use roar_core::gguf::GgufFile;
use roar_core::{RoarError, RoarResult};

use crate::kernels::{self, QuantizedMatrix};
use crate::pool::CpuPool;

use super::ops::{
    add_inplace, add_layer_norm_rows, gelu_erf_inplace, layer_norm_rows, LAYER_NORM_EPS,
};
use super::weights::{WhisperHParams, WhisperWeights};

/// Toggle head-major KV cache precision (`true` = FP16, `false` = FP32).
pub const USE_F16_KV: bool = true;

/// Head-major contiguous KV cache storage: `[layer][head * cap * head_dim]`.
enum KvCache {
    F16 { k: Vec<Vec<u16>>, v: Vec<Vec<u16>> },
    F32 { k: Vec<Vec<f32>>, v: Vec<Vec<f32>> },
}

impl KvCache {
    fn new(n_layers: usize, cap_elems: usize, use_f16: bool) -> Self {
        if use_f16 {
            Self::F16 {
                k: (0..n_layers).map(|_| vec![0u16; cap_elems]).collect(),
                v: (0..n_layers).map(|_| vec![0u16; cap_elems]).collect(),
            }
        } else {
            Self::F32 {
                k: (0..n_layers).map(|_| vec![0.0f32; cap_elems]).collect(),
                v: (0..n_layers).map(|_| vec![0.0f32; cap_elems]).collect(),
            }
        }
    }

    fn ensure_cap(&mut self, min_elems: usize) {
        match self {
            Self::F16 { k, v } => {
                for buf in k.iter_mut().chain(v.iter_mut()) {
                    if buf.len() < min_elems {
                        buf.resize(min_elems, 0);
                    }
                }
            }
            Self::F32 { k, v } => {
                for buf in k.iter_mut().chain(v.iter_mut()) {
                    if buf.len() < min_elems {
                        buf.resize(min_elems, 0.0);
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn write_side(
        &mut self,
        pool: &CpuPool,
        layer: usize,
        is_v: bool,
        src: &[f32],
        n_tok: usize,
        pos_start: usize,
        head_cap: usize,
        n_heads: usize,
        head_dim: usize,
    ) {
        let row_stride = n_heads * head_dim;
        let head_mat = head_cap * head_dim;
        assert!(src.len() >= n_tok * row_stride);
        assert!(pos_start + n_tok <= head_cap);
        if n_tok == 0 || n_heads == 0 || head_dim == 0 {
            return;
        }
        match self {
            Self::F16 { k, v } => {
                let dst = if is_v { &mut v[layer] } else { &mut k[layer] };
                assert!(dst.len() >= n_heads * head_mat);
                if n_tok <= 8 {
                    for h in 0..n_heads {
                        let h_src = h * head_dim;
                        let h_dst = h * head_mat;
                        for t in 0..n_tok {
                            let s = &src[t * row_stride + h_src..t * row_stride + h_src + head_dim];
                            let d_off = h_dst + (pos_start + t) * head_dim;
                            kernels::f32_to_f16_slice(s, &mut dst[d_off..d_off + head_dim]);
                        }
                    }
                } else {
                    let src_ptr = src.as_ptr() as usize;
                    let dst_ptr = dst.as_mut_ptr() as usize;
                    pool.parallel_for(n_heads, 1, |h0, h1| {
                        for h in h0..h1 {
                            let h_src = h * head_dim;
                            let h_dst = h * head_mat;
                            for t in 0..n_tok {
                                let s = unsafe {
                                    std::slice::from_raw_parts(
                                        (src_ptr as *const f32).add(t * row_stride + h_src),
                                        head_dim,
                                    )
                                };
                                let d_slice = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        (dst_ptr as *mut u16).add(h_dst + (pos_start + t) * head_dim),
                                        head_dim,
                                    )
                                };
                                kernels::f32_to_f16_slice(s, d_slice);
                            }
                        }
                    });
                }
            }
            Self::F32 { k, v } => {
                let dst = if is_v { &mut v[layer] } else { &mut k[layer] };
                assert!(dst.len() >= n_heads * head_mat);
                if n_tok <= 8 {
                    for h in 0..n_heads {
                        let h_src = h * head_dim;
                        let h_dst = h * head_mat;
                        for t in 0..n_tok {
                            let s = &src[t * row_stride + h_src..t * row_stride + h_src + head_dim];
                            let d_off = h_dst + (pos_start + t) * head_dim;
                            dst[d_off..d_off + head_dim].copy_from_slice(s);
                        }
                    }
                } else {
                    let src_ptr = src.as_ptr() as usize;
                    let dst_ptr = dst.as_mut_ptr() as usize;
                    pool.parallel_for(n_heads, 1, |h0, h1| {
                        for h in h0..h1 {
                            let h_src = h * head_dim;
                            let h_dst = h * head_mat;
                            for t in 0..n_tok {
                                let s = unsafe {
                                    std::slice::from_raw_parts(
                                        (src_ptr as *const f32).add(t * row_stride + h_src),
                                        head_dim,
                                    )
                                };
                                let d_slice = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        (dst_ptr as *mut f32).add(h_dst + (pos_start + t) * head_dim),
                                        head_dim,
                                    )
                                };
                                d_slice.copy_from_slice(s);
                            }
                        }
                    });
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn self_attn(
        &self,
        pool: &CpuPool,
        layer: usize,
        q: &[f32],
        head_cap: usize,
        n_q: usize,
        past_len: usize,
        n_heads: usize,
        head_dim: usize,
        out: &mut [f32],
    ) {
        match self {
            Self::F16 { k, v } => kernels::decoder_self_attn_head_major_f16(
                pool, q, &k[layer], &v[layer], head_cap, n_q, past_len, n_heads, n_heads, head_dim,
                out,
            ),
            Self::F32 { k, v } => kernels::decoder_self_attn_head_major_f32(
                pool, q, &k[layer], &v[layer], head_cap, n_q, past_len, n_heads, n_heads, head_dim,
                out,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn cross_attn(
        &self,
        pool: &CpuPool,
        layer: usize,
        q: &[f32],
        head_cap: usize,
        n_q: usize,
        t_valid: usize,
        n_heads: usize,
        head_dim: usize,
        out: &mut [f32],
    ) {
        match self {
            Self::F16 { k, v } => kernels::decoder_cross_attn_head_major_f16(
                pool, q, &k[layer], &v[layer], head_cap, n_q, t_valid, n_heads, head_dim, out,
            ),
            Self::F32 { k, v } => kernels::decoder_cross_attn_head_major_f32(
                pool, q, &k[layer], &v[layer], head_cap, n_q, t_valid, n_heads, head_dim, out,
            ),
        }
    }
}

/// Reusable KV caches and scratch buffers for the Whisper decoder.
pub struct DecoderState {
    pub dm: usize,
    pub max_ctx: usize,
    pub cross_cap: usize,
    pub vocab_size: usize,

    // Per-layer head-major contiguous caches:
    // self_kv[l]:  [n_heads, max_ctx, head_dim]
    // cross_kv[l]: [n_heads, cross_cap, head_dim]
    self_kv: KvCache,
    cross_kv: KvCache,

    // Scratch buffers
    cross_tmp: Vec<f32>,
    x: Vec<f32>,
    h: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn_out: Vec<f32>,
    proj_out: Vec<f32>,
    ff: Vec<f32>,
    pub logits: Vec<f32>,
    pub sot_logits: Vec<f32>,
    pub sample_scratch: Vec<f64>,
    xq: QuantizedMatrix,
    xq_ff: QuantizedMatrix,
}

impl DecoderState {
    pub fn new(hp: &WhisperHParams) -> Self {
        let dm = hp.dec_d_model;
        let max_ctx = hp.dec_max_target_positions;
        let n_layers = hp.dec_n_layers;
        let cross_cap = hp.enc_max_source_positions;

        let self_kv = KvCache::new(n_layers, max_ctx * dm, USE_F16_KV);
        let cross_kv = KvCache::new(n_layers, cross_cap * dm, USE_F16_KV);

        Self {
            dm,
            max_ctx,
            cross_cap,
            vocab_size: hp.dec_vocab_size,
            self_kv,
            cross_kv,
            cross_tmp: Vec::new(),
            x: Vec::new(),
            h: Vec::new(),
            q: Vec::new(),
            k: Vec::new(),
            v: Vec::new(),
            attn_out: Vec::new(),
            proj_out: Vec::new(),
            ff: Vec::new(),
            logits: vec![0.0f32; hp.dec_vocab_size],
            sot_logits: vec![0.0f32; hp.dec_vocab_size],
            sample_scratch: Vec::new(),
            xq: QuantizedMatrix::new(),
            xq_ff: QuantizedMatrix::new(),
        }
    }

    fn ensure_cross_cap(&mut self, t_enc: usize) {
        if t_enc > self.cross_cap {
            self.cross_cap = t_enc;
            self.cross_kv.ensure_cap(self.cross_cap * self.dm);
        }
    }

    fn ensure_tok_scratch(&mut self, n_tok: usize, hp: &WhisperHParams) {
        let td = n_tok * hp.dec_d_model;
        self.x.resize(td, 0.0);
        self.h.resize(td, 0.0);
        self.q.resize(td, 0.0);
        self.k.resize(td, 0.0);
        self.v.resize(td, 0.0);
        self.attn_out.resize(td, 0.0);
        self.proj_out.resize(td, 0.0);
        self.ff.resize(n_tok * hp.dec_ffn_dim, 0.0);
    }

    /// Precompute cross-attention K/V for all decoder layers from `enc_out` (`[t_enc, d_model]`).
    /// Computed once per 30 s chunk and reused across all decode steps AND fallback retries.
    pub fn precompute_cross_kv(
        &mut self,
        file: &GgufFile,
        pool: &CpuPool,
        hp: &WhisperHParams,
        w: &WhisperWeights,
        enc_out: &[f32],
        t_enc: usize,
        cancel: CancelCheck<'_>,
    ) -> RoarResult<()> {
        let d = hp.dec_d_model;
        let n_heads = hp.dec_n_heads;
        let head_dim = hp.dec_head_dim;
        let td = t_enc * d;
        self.ensure_cross_cap(t_enc);
        self.cross_tmp.resize(td, 0.0);

        let needs_q8 = w
            .dec_blocks
            .iter()
            .any(|b| b.cross_k_w.needs_q8_activation() || b.cross_v_w.needs_q8_activation());
        if needs_q8 {
            kernels::quantize_matrix_q8_0(pool, &enc_out[..td], t_enc, d, &mut self.xq);
        }

        for (li, block) in w.dec_blocks.iter().enumerate() {
            if cancel.is_cancelled() {
                return Err(RoarError::cancelled());
            }
            block.cross_k_w.linear(
                file,
                pool,
                &enc_out[..td],
                &self.xq,
                None, // Whisper cross K has no bias
                t_enc,
                &mut self.cross_tmp[..td],
            );
            self.cross_kv.write_side(
                pool,
                li,
                false,
                &self.cross_tmp[..td],
                t_enc,
                0,
                self.cross_cap,
                n_heads,
                head_dim,
            );
            block.cross_v_w.linear(
                file,
                pool,
                &enc_out[..td],
                &self.xq,
                Some(&block.cross_v_b),
                t_enc,
                &mut self.cross_tmp[..td],
            );
            self.cross_kv.write_side(
                pool,
                li,
                true,
                &self.cross_tmp[..td],
                t_enc,
                0,
                self.cross_cap,
                n_heads,
                head_dim,
            );
        }
        Ok(())
    }

    /// Run decoder forward pass for `token_ids` starting at `past_len`.
    /// Updates self-KV cache at `[past_len .. past_len + token_ids.len())`.
    /// Populates `self.logits` with the last token's raw unscaled logits.
    /// If `capture_sot_row` is `Some(sot_idx)`, also populates `self.sot_logits`
    /// with the raw unscaled logits at row `sot_idx`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &mut self,
        file: &GgufFile,
        pool: &CpuPool,
        hp: &WhisperHParams,
        w: &WhisperWeights,
        token_ids: &[i32],
        past_len: usize,
        t_enc: usize,
        capture_sot_row: Option<usize>,
    ) -> RoarResult<()> {
        let n_tok = token_ids.len();
        if n_tok == 0 {
            return Err(RoarError::invalid_arg("whisper: empty decoder token_ids"));
        }
        if past_len + n_tok > self.max_ctx {
            return Err(RoarError::input_too_long(
                "whisper: decoder context window exceeded",
            ));
        }

        let d = hp.dec_d_model;
        let d_ff = hp.dec_ffn_dim;
        let n_heads = hp.dec_n_heads;
        let head_dim = hp.dec_head_dim;
        let td = n_tok * d;

        self.ensure_tok_scratch(n_tok, hp);

        // Token embedding + learned positional embedding
        for (i, &tid) in token_ids.iter().enumerate() {
            if tid < 0 || (tid as usize) >= self.vocab_size {
                return Err(RoarError::invalid_arg(format!(
                    "whisper: token id {tid} out of range (vocab={})",
                    self.vocab_size
                )));
            }
            let pos = past_len + i;
            let row = &mut self.x[i * d..(i + 1) * d];
            w.dec_token_embd.embed_lookup(file, tid as usize, row);
            add_inplace(row, &w.dec_pos_emb[pos * d..(pos + 1) * d]);
        }

        // Initial LayerNorm into self.h (block 0 norm_self, or final norm when no blocks).
        if let Some(first) = w.dec_blocks.first() {
            layer_norm_rows(
                pool,
                &self.x[..td],
                &first.norm_self_w,
                &first.norm_self_b,
                LAYER_NORM_EPS,
                n_tok,
                d,
                &mut self.h[..td],
            );
        } else {
            layer_norm_rows(
                pool,
                &self.x[..td],
                &w.dec_final_norm_w,
                &w.dec_final_norm_b,
                LAYER_NORM_EPS,
                n_tok,
                d,
                &mut self.h[..td],
            );
        }

        let n_layers = w.dec_blocks.len();
        for (li, block) in w.dec_blocks.iter().enumerate() {
            // 1. Causal self-attention (self.h already contains LN_self(self.x))
            if block.self_q_w.needs_q8_activation()
                || block.self_k_w.needs_q8_activation()
                || block.self_v_w.needs_q8_activation()
            {
                kernels::quantize_matrix_q8_0(pool, &self.h[..td], n_tok, d, &mut self.xq);
            }
            block.self_q_w.linear(
                file,
                pool,
                &self.h[..td],
                &self.xq,
                Some(&block.self_q_b),
                n_tok,
                &mut self.q[..td],
            );
            block.self_k_w.linear(
                file,
                pool,
                &self.h[..td],
                &self.xq,
                None, // Whisper self K has no bias
                n_tok,
                &mut self.k[..td],
            );
            block.self_v_w.linear(
                file,
                pool,
                &self.h[..td],
                &self.xq,
                Some(&block.self_v_b),
                n_tok,
                &mut self.v[..td],
            );

            self.self_kv.write_side(
                pool,
                li,
                false,
                &self.k[..td],
                n_tok,
                past_len,
                self.max_ctx,
                n_heads,
                head_dim,
            );
            self.self_kv.write_side(
                pool,
                li,
                true,
                &self.v[..td],
                n_tok,
                past_len,
                self.max_ctx,
                n_heads,
                head_dim,
            );

            self.self_kv.self_attn(
                pool,
                li,
                &self.q[..td],
                self.max_ctx,
                n_tok,
                past_len,
                n_heads,
                head_dim,
                &mut self.attn_out[..td],
            );

            if block.self_out_w.needs_q8_activation() {
                kernels::quantize_matrix_q8_0(pool, &self.attn_out[..td], n_tok, d, &mut self.xq);
            }
            block.self_out_w.linear(
                file,
                pool,
                &self.attn_out[..td],
                &self.xq,
                Some(&block.self_out_b),
                n_tok,
                &mut self.proj_out[..td],
            );

            // Fuse self-attn residual add + cross-attn LayerNorm.
            add_layer_norm_rows(
                pool,
                &mut self.x[..td],
                &self.proj_out[..td],
                &block.norm_cross_w,
                &block.norm_cross_b,
                LAYER_NORM_EPS,
                n_tok,
                d,
                &mut self.h[..td],
            );

            // 2. Cross-attention against precomputed head-major cross KV
            if block.cross_q_w.needs_q8_activation() {
                kernels::quantize_matrix_q8_0(pool, &self.h[..td], n_tok, d, &mut self.xq);
            }
            block.cross_q_w.linear(
                file,
                pool,
                &self.h[..td],
                &self.xq,
                Some(&block.cross_q_b),
                n_tok,
                &mut self.q[..td],
            );
            self.cross_kv.cross_attn(
                pool,
                li,
                &self.q[..td],
                self.cross_cap,
                n_tok,
                t_enc,
                n_heads,
                head_dim,
                &mut self.attn_out[..td],
            );
            if block.cross_out_w.needs_q8_activation() {
                kernels::quantize_matrix_q8_0(pool, &self.attn_out[..td], n_tok, d, &mut self.xq);
            }
            block.cross_out_w.linear(
                file,
                pool,
                &self.attn_out[..td],
                &self.xq,
                Some(&block.cross_out_b),
                n_tok,
                &mut self.proj_out[..td],
            );

            // Fuse cross-attn residual add + FFN LayerNorm.
            add_layer_norm_rows(
                pool,
                &mut self.x[..td],
                &self.proj_out[..td],
                &block.norm_ffn_w,
                &block.norm_ffn_b,
                LAYER_NORM_EPS,
                n_tok,
                d,
                &mut self.h[..td],
            );

            // 3. FFN: fc2(GELU_erf(fc1(LN(x))))
            if block.ffn_fc1_w.needs_q8_activation() {
                kernels::quantize_matrix_q8_0(pool, &self.h[..td], n_tok, d, &mut self.xq);
            }
            block.ffn_fc1_w.linear(
                file,
                pool,
                &self.h[..td],
                &self.xq,
                Some(&block.ffn_fc1_b),
                n_tok,
                &mut self.ff[..n_tok * d_ff],
            );
            gelu_erf_inplace(pool, &mut self.ff[..n_tok * d_ff]);
            if block.ffn_fc2_w.needs_q8_activation() {
                kernels::quantize_matrix_q8_0(
                    pool,
                    &self.ff[..n_tok * d_ff],
                    n_tok,
                    d_ff,
                    &mut self.xq_ff,
                );
            }
            block.ffn_fc2_w.linear(
                file,
                pool,
                &self.ff[..n_tok * d_ff],
                &self.xq_ff,
                Some(&block.ffn_fc2_b),
                n_tok,
                &mut self.proj_out[..td],
            );

            // Fuse post-FFN residual add + next block's norm_self (or dec_final_norm).
            let (next_w, next_b) = if li + 1 < n_layers {
                (&w.dec_blocks[li + 1].norm_self_w, &w.dec_blocks[li + 1].norm_self_b)
            } else {
                (&w.dec_final_norm_w, &w.dec_final_norm_b)
            };
            add_layer_norm_rows(
                pool,
                &mut self.x[..td],
                &self.proj_out[..td],
                next_w,
                next_b,
                LAYER_NORM_EPS,
                n_tok,
                d,
                &mut self.h[..td],
            );
        }

        // self.h already contains LN_final(self.x); run tied token_embd LM head on last row (and SOT row if requested).

        let last_off = (n_tok - 1) * d;
        let last_row = &self.h[last_off..last_off + d];
        if w.dec_token_embd.needs_q8_activation() {
            kernels::quantize_matrix_q8_0(pool, last_row, 1, d, &mut self.xq);
        }
        w.dec_token_embd
            .linear(file, pool, last_row, &self.xq, None, 1, &mut self.logits);

        if let Some(sot_idx) = capture_sot_row {
            if sot_idx == n_tok - 1 {
                self.sot_logits.copy_from_slice(&self.logits);
            } else if sot_idx < n_tok {
                let sot_off = sot_idx * d;
                let sot_row = &self.h[sot_off..sot_off + d];
                if w.dec_token_embd.needs_q8_activation() {
                    kernels::quantize_matrix_q8_0(pool, sot_row, 1, d, &mut self.xq);
                }
                w.dec_token_embd.linear(
                    file,
                    pool,
                    sot_row,
                    &self.xq,
                    None,
                    1,
                    &mut self.sot_logits,
                );
            }
        }

        Ok(())
    }

    /// Run single-token SOT pass using precomputed cross-KV to detect spoken language.
    /// Returns `(lang_token_id, lang_code)`.
    pub fn detect_language(
        &mut self,
        file: &GgufFile,
        pool: &CpuPool,
        hp: &WhisperHParams,
        w: &WhisperWeights,
        t_enc: usize,
        lang_codes: &[String],
        lang_token_ids: &[i32],
    ) -> RoarResult<(i32, String)> {
        let sot = hp.decoder_start_token_id;
        self.forward(file, pool, hp, w, &[sot], 0, t_enc, None)?;

        let mut best_val = f32::NEG_INFINITY;
        let mut best_idx: Option<usize> = None;
        for (i, &id) in lang_token_ids.iter().enumerate() {
            if id >= 0 && (id as usize) < self.logits.len() {
                let v = self.logits[id as usize];
                if v > best_val {
                    best_val = v;
                    best_idx = Some(i);
                }
            }
        }
        let idx = best_idx.ok_or_else(|| {
            RoarError::failed("whisper: could not resolve a decoder language token")
        })?;
        Ok((lang_token_ids[idx], lang_codes[idx].clone()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn head_major_kv_cache_matches_flat_attention_f32_and_f16() {
        let pool = CpuPool::new(2);
        let n_heads = 4usize;
        let head_dim = 16usize;
        let dm = n_heads * head_dim;
        let max_ctx = 32usize;
        let past_len = 5usize;
        let n_q = 3usize;
        let total = past_len + n_q;
        let t_enc = 12usize;
        let cross_cap = 20usize;

        let mk = |len: usize, seed: usize| -> Vec<f32> {
            (0..len)
                .map(|i| (((i * 31 + seed) % 101) as f32 - 50.0) * 0.04)
                .collect()
        };

        let q = mk(n_q * dm, 3);
        let k_past = mk(past_len * dm, 7);
        let v_past = mk(past_len * dm, 13);
        let k_new = mk(n_q * dm, 17);
        let v_new = mk(n_q * dm, 23);

        let mut k_flat = Vec::with_capacity(total * dm);
        k_flat.extend_from_slice(&k_past);
        k_flat.extend_from_slice(&k_new);
        let mut v_flat = Vec::with_capacity(total * dm);
        v_flat.extend_from_slice(&v_past);
        v_flat.extend_from_slice(&v_new);

        let mut ref_self = vec![0.0f32; n_q * dm];
        kernels::decoder_self_attn_gqa(
            &pool, &q, &k_flat, &v_flat, n_q, past_len, n_heads, n_heads, head_dim, &mut ref_self,
        );

        let ek = mk(t_enc * dm, 29);
        let ev = mk(t_enc * dm, 37);
        let mut ref_cross = vec![0.0f32; n_q * dm];
        kernels::decoder_cross_attn(
            &pool, &q, &ek, &ev, n_q, t_enc, n_heads, head_dim, &mut ref_cross,
        );

        for (use_f16, tol) in [(false, 1e-5f32), (true, 5e-3f32)] {
            let mut self_kv = KvCache::new(1, max_ctx * dm, use_f16);
            self_kv.write_side(&pool, 0, false, &k_past, past_len, 0, max_ctx, n_heads, head_dim);
            self_kv.write_side(&pool, 0, true, &v_past, past_len, 0, max_ctx, n_heads, head_dim);
            self_kv.write_side(&pool, 0, false, &k_new, n_q, past_len, max_ctx, n_heads, head_dim);
            self_kv.write_side(&pool, 0, true, &v_new, n_q, past_len, max_ctx, n_heads, head_dim);
            let mut got_self = vec![0.0f32; n_q * dm];
            self_kv.self_attn(
                &pool, 0, &q, max_ctx, n_q, past_len, n_heads, head_dim, &mut got_self,
            );
            let self_diff = ref_self
                .iter()
                .zip(got_self.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                self_diff < tol,
                "self_attn use_f16={use_f16}: max_diff={self_diff} >= {tol}"
            );

            let mut cross_kv = KvCache::new(1, cross_cap * dm, use_f16);
            cross_kv.write_side(&pool, 0, false, &ek, t_enc, 0, cross_cap, n_heads, head_dim);
            cross_kv.write_side(&pool, 0, true, &ev, t_enc, 0, cross_cap, n_heads, head_dim);
            let mut got_cross = vec![0.0f32; n_q * dm];
            cross_kv.cross_attn(
                &pool, 0, &q, cross_cap, n_q, t_enc, n_heads, head_dim, &mut got_cross,
            );
            let cross_diff = ref_cross
                .iter()
                .zip(got_cross.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                cross_diff < tol,
                "cross_attn use_f16={use_f16}: max_diff={cross_diff} >= {tol}"
            );
        }
    }
}
