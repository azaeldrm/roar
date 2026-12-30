//! Whisper temperature fallback, raw unscaled logprobs, deterministic MT19937 sampling,
//! and pure-Rust zlib-framed DEFLATE compression ratio check.
//!
//! Matches Roar's patched `v0.3.0` (`core/patches/transcribe-whisper-fallback.patch`).

/// Whisper fallback configuration matching `transcribe_whisper_run_ext_init()` defaults.
#[derive(Debug, Clone, Copy)]
pub struct FallbackConfig {
    pub temperature: f32,
    pub temperature_inc: f32,
    pub compression_ratio_thold: f32,
    pub logprob_thold: f32,
    pub no_speech_thold: f32,
    pub max_prev_context_tokens: usize,
    pub max_new_tokens: usize,
    pub seed: u32,
}

impl Default for FallbackConfig {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            temperature_inc: 0.2,
            compression_ratio_thold: 2.4,
            logprob_thold: -1.0,
            no_speech_thold: 0.6,
            max_prev_context_tokens: 223,
            max_new_tokens: 256,
            seed: 0,
        }
    }
}

/// One tier in Whisper's temperature fallback schedule.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FallbackTier {
    pub temperature: f32,
    pub drop_prev: bool,
}

/// Build the fallback tier schedule matching `transcribe-whisper-fallback.patch`:
/// - Always starts with `(t0, drop_prev=false)`.
/// - When `temperature_inc > 0` and `has_prev_tokens`: inserts `(t0, drop_prev=true)`
///   before escalating to `T > t0` (all with `drop_prev=true`).
pub fn build_fallback_tiers(cfg: &FallbackConfig, has_prev_tokens: bool) -> Vec<FallbackTier> {
    let mut tiers = vec![FallbackTier {
        temperature: cfg.temperature,
        drop_prev: false,
    }];
    if cfg.temperature_inc > 0.0 {
        if has_prev_tokens {
            tiers.push(FallbackTier {
                temperature: cfg.temperature,
                drop_prev: true,
            });
        }
        let mut t = cfg.temperature + cfg.temperature_inc;
        while t <= 1.0 + 1e-4 {
            tiers.push(FallbackTier {
                temperature: t,
                drop_prev: has_prev_tokens,
            });
            t += cfg.temperature_inc;
        }
    }
    tiers
}

/// Packed bitmask of suppressed token IDs (1 bit per vocab entry).
#[derive(Debug, Clone)]
pub struct SuppressBitmask {
    vocab_size: usize,
    words: Vec<u64>,
}

impl SuppressBitmask {
    pub fn new(vocab_size: usize, ids: &[i32]) -> Self {
        let mut mask = Self {
            vocab_size,
            words: vec![0u64; vocab_size.div_ceil(64)],
        };
        mask.merge(ids);
        mask
    }

    pub fn merge(&mut self, ids: &[i32]) {
        for &id in ids {
            if id >= 0 && (id as usize) < self.vocab_size {
                let u = id as usize;
                self.words[u / 64] |= 1u64 << (u % 64);
            }
        }
    }

    #[inline]
    pub fn is_suppressed(&self, idx: usize) -> bool {
        if let Some(&w) = self.words.get(idx / 64) {
            (w & (1u64 << (idx % 64))) != 0
        } else {
            false
        }
    }
}

/// Mask suppressed token IDs to `-INFINITY`.
#[inline]
pub fn suppress_tokens_inplace(logits: &mut [f32], ids: &[i32]) {
    let n = logits.len();
    for &id in ids {
        if id >= 0 && (id as usize) < n {
            logits[id as usize] = f32::NEG_INFINITY;
        }
    }
}

/// Single-pass-per-word greedy argmax + raw unscaled logprob without mutating `logits`.
/// Matches `suppress_tokens_inplace(logits, ids); argmax_and_logprob(logits)` bit-for-bit.
pub fn greedy_pick_bitmask(logits: &[f32], mask: &SuppressBitmask) -> (i32, f32) {
    let n = logits.len();
    if n == 0 {
        return (0, f32::NEG_INFINITY);
    }

    let mut best_id = 0usize;
    let mut best_l = if mask.is_suppressed(0) {
        f32::NEG_INFINITY
    } else {
        logits[0]
    };
    let mut max_l = if best_l.is_finite() {
        best_l
    } else {
        f32::NEG_INFINITY
    };

    let n_full = n / 64;
    for wi in 0..n_full {
        let base = wi * 64;
        let word = mask.words.get(wi).copied().unwrap_or(0);
        if word == 0 {
            for j in 0..64 {
                let l = logits[base + j];
                if l > best_l {
                    best_l = l;
                    best_id = base + j;
                }
                if l.is_finite() && l > max_l {
                    max_l = l;
                }
            }
        } else {
            let mut allowed = !word;
            while allowed != 0 {
                let bit = allowed.trailing_zeros() as usize;
                allowed &= allowed - 1;
                let idx = base + bit;
                let l = logits[idx];
                if l > best_l {
                    best_l = l;
                    best_id = idx;
                }
                if l.is_finite() && l > max_l {
                    max_l = l;
                }
            }
        }
    }

    let tail_base = n_full * 64;
    let tail_len = n - tail_base;
    if tail_len > 0 {
        let word = mask.words.get(n_full).copied().unwrap_or(0);
        let valid_bits = (1u64 << tail_len) - 1;
        let mut allowed = (!word) & valid_bits;
        while allowed != 0 {
            let bit = allowed.trailing_zeros() as usize;
            allowed &= allowed - 1;
            let idx = tail_base + bit;
            let l = logits[idx];
            if l > best_l {
                best_l = l;
                best_id = idx;
            }
            if l.is_finite() && l > max_l {
                max_l = l;
            }
        }
    }

    let lp = if !max_l.is_finite() {
        f32::NEG_INFINITY
    } else {
        let mut sum_exp = 0.0f64;
        for wi in 0..n_full {
            let base = wi * 64;
            let word = mask.words.get(wi).copied().unwrap_or(0);
            if word == 0 {
                for &l in &logits[base..base + 64] {
                    if l.is_finite() {
                        sum_exp += f64::from(l - max_l).exp();
                    }
                }
            } else {
                let mut allowed = !word;
                while allowed != 0 {
                    let bit = allowed.trailing_zeros() as usize;
                    allowed &= allowed - 1;
                    let l = logits[base + bit];
                    if l.is_finite() {
                        sum_exp += f64::from(l - max_l).exp();
                    }
                }
            }
        }
        if tail_len > 0 {
            let word = mask.words.get(n_full).copied().unwrap_or(0);
            let valid_bits = (1u64 << tail_len) - 1;
            let mut allowed = (!word) & valid_bits;
            while allowed != 0 {
                let bit = allowed.trailing_zeros() as usize;
                allowed &= allowed - 1;
                let l = logits[tail_base + bit];
                if l.is_finite() {
                    sum_exp += f64::from(l - max_l).exp();
                }
            }
        }
        if sum_exp <= 0.0 {
            f32::NEG_INFINITY
        } else {
            let log_z = max_l + sum_exp.ln() as f32;
            best_l - log_z
        }
    };

    (best_id as i32, lp)
}

/// Compute `log_softmax(logits)[token_id]` on **raw unscaled logits**
/// (no `logits * T` multiplier — matches `transcribe-whisper-fallback.patch`).
pub fn logprob_of_token(logits: &[f32], token_id: usize) -> f32 {
    if token_id >= logits.len() {
        return f32::NEG_INFINITY;
    }
    let mut max_l = f32::NEG_INFINITY;
    for &l in logits {
        if l.is_finite() && l > max_l {
            max_l = l;
        }
    }
    if !max_l.is_finite() {
        return f32::NEG_INFINITY;
    }
    let mut sum_exp = 0.0f64;
    for &l in logits {
        if l.is_finite() {
            sum_exp += f64::from(l - max_l).exp();
        }
    }
    if sum_exp <= 0.0 {
        return f32::NEG_INFINITY;
    }
    let log_z = max_l + sum_exp.ln() as f32;
    logits[token_id] - log_z
}

/// Fused greedy argmax + raw unscaled logprob.
pub fn argmax_and_logprob(logits: &[f32]) -> (i32, f32) {
    if logits.is_empty() {
        return (0, f32::NEG_INFINITY);
    }
    let mut best_id = 0usize;
    let mut best_l = logits[0];
    let mut max_l = if best_l.is_finite() {
        best_l
    } else {
        f32::NEG_INFINITY
    };
    for (i, &l) in logits.iter().enumerate().skip(1) {
        if l > best_l {
            best_l = l;
            best_id = i;
        }
        if l.is_finite() && l > max_l {
            max_l = l;
        }
    }
    let lp = if !max_l.is_finite() {
        f32::NEG_INFINITY
    } else {
        let mut sum_exp = 0.0f64;
        for &l in logits {
            if l.is_finite() {
                sum_exp += f64::from(l - max_l).exp();
            }
        }
        if sum_exp <= 0.0 {
            f32::NEG_INFINITY
        } else {
            let log_z = max_l + sum_exp.ln() as f32;
            best_l - log_z
        }
    };
    (best_id as i32, lp)
}

/// Softmax probability of `no_speech_token_id` from raw SOT-position logits.
pub fn no_speech_prob(sot_logits: &[f32], no_speech_token_id: i32) -> f32 {
    if no_speech_token_id < 0 || (no_speech_token_id as usize) >= sot_logits.len() {
        return 0.0;
    }
    let ns_idx = no_speech_token_id as usize;
    let mut max_l = f32::NEG_INFINITY;
    for &l in sot_logits {
        if l.is_finite() && l > max_l {
            max_l = l;
        }
    }
    if !max_l.is_finite() {
        return 0.0;
    }
    let mut sum = 0.0f64;
    let mut ns = 0.0f64;
    for (i, &l) in sot_logits.iter().enumerate() {
        if l.is_finite() {
            let e = f64::from(l - max_l).exp();
            sum += e;
            if i == ns_idx {
                ns = e;
            }
        }
    }
    if sum > 0.0 { (ns / sum) as f32 } else { 0.0 }
}

/// Determine whether a new failed tier is a better candidate than the currently tracked best.
/// Matches `transcribe-whisper-fallback.patch`.
#[inline]
pub fn is_better_candidate(
    have_accepted: bool,
    accepted_comp_ok: bool,
    accepted_avg_logprob: f32,
    accepted_comp_ratio: f32,
    comp_ok: bool,
    avg_logprob: f32,
    comp_ratio: f32,
) -> bool {
    !have_accepted
        || (comp_ok && !accepted_comp_ok)
        || (comp_ok == accepted_comp_ok
            && if comp_ok {
                avg_logprob > accepted_avg_logprob
            } else {
                comp_ratio < accepted_comp_ratio
            })
}

/// Minimal standard MT19937 PRNG for deterministic `T > 0` temperature sampling.
pub struct Mt19937 {
    mt: [u32; 624],
    idx: usize,
}

impl Mt19937 {
    pub fn new(seed: u32) -> Self {
        let mut mt = [0u32; 624];
        mt[0] = seed;
        for i in 1..624 {
            let prev = mt[i - 1];
            mt[i] = 1_812_433_253u32
                .wrapping_mul(prev ^ (prev >> 30))
                .wrapping_add(i as u32);
        }
        Self { mt, idx: 624 }
    }

    pub fn next_u32(&mut self) -> u32 {
        if self.idx >= 624 {
            self.twist();
        }
        let mut y = self.mt[self.idx];
        self.idx += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9D2C_5680;
        y ^= (y << 15) & 0xEFC6_0000;
        y ^= y >> 18;
        y
    }

    fn twist(&mut self) {
        for i in 0..624 {
            let x = (self.mt[i] & 0x8000_0000) | (self.mt[(i + 1) % 624] & 0x7FFF_FFFF);
            let mut xa = x >> 1;
            if (x & 1) != 0 {
                xa ^= 0x9908_B0DF;
            }
            self.mt[i] = self.mt[(i + 397) % 624] ^ xa;
        }
        self.idx = 0;
    }

    /// Uniform double in `[0.0, 1.0)` with 53-bit precision.
    pub fn next_f64(&mut self) -> f64 {
        let a = u64::from(self.next_u32() >> 5);
        let b = u64::from(self.next_u32() >> 6);
        ((a << 26) | b) as f64 * (1.0 / ((1u64 << 53) as f64))
    }
}

/// Sample from raw logits at temperature `T`.
/// `T <= 0.0` uses greedy argmax; `T > 0.0` samples from `softmax(logits / T)`.
pub fn sample_from_logits(
    logits: &[f32],
    temperature: f32,
    rng: &mut Mt19937,
    scratch: &mut Vec<f64>,
) -> i32 {
    if logits.is_empty() {
        return 0;
    }
    if temperature <= 0.0 {
        let mut best_id = 0usize;
        let mut best_l = logits[0];
        for (i, &l) in logits.iter().enumerate().skip(1) {
            if l > best_l {
                best_l = l;
                best_id = i;
            }
        }
        return best_id as i32;
    }

    let mut max_l = f32::NEG_INFINITY;
    for &l in logits {
        if l.is_finite() && l > max_l {
            max_l = l;
        }
    }
    if !max_l.is_finite() {
        return 0;
    }

    if scratch.len() < logits.len() {
        scratch.resize(logits.len(), 0.0);
    }
    let probs = &mut scratch[..logits.len()];
    let mut sum = 0.0f64;
    let inv_t = 1.0 / f64::from(temperature);
    for (p, &l) in probs.iter_mut().zip(logits.iter()) {
        if l.is_finite() {
            let v = (f64::from(l - max_l) * inv_t).exp();
            *p = v;
            sum += v;
        } else {
            *p = 0.0;
        }
    }
    if sum <= 0.0 {
        let mut best_id = 0usize;
        for (i, &l) in logits.iter().enumerate().skip(1) {
            if l > logits[best_id] {
                best_id = i;
            }
        }
        return best_id as i32;
    }

    let r = rng.next_f64() * sum;
    let mut acc = 0.0f64;
    for (i, &p) in probs.iter().enumerate() {
        acc += p;
        if r < acc {
            return i as i32;
        }
    }
    (logits.len() - 1) as i32
}

// ---------- Pure-Rust zlib-framed DEFLATE compressor (fixed Huffman + LZ77) ----------

struct BitWriter {
    out: Vec<u8>,
    bit_buf: u64,
    bit_count: u32,
}

impl BitWriter {
    fn new(cap: usize) -> Self {
        Self {
            out: Vec::with_capacity(cap),
            bit_buf: 0,
            bit_count: 0,
        }
    }

    #[inline]
    fn write_bits(&mut self, val: u32, nbits: u32) {
        self.bit_buf |= u64::from(val) << self.bit_count;
        self.bit_count += nbits;
        while self.bit_count >= 8 {
            self.out.push((self.bit_buf & 0xFF) as u8);
            self.bit_buf >>= 8;
            self.bit_count -= 8;
        }
    }

    #[inline]
    fn write_huff_msb(&mut self, code: u32, nbits: u32) {
        // DEFLATE writes Huffman codes MSB-first (bit-reversed relative to LSB stream).
        let rev = code.reverse_bits() >> (32 - nbits);
        self.write_bits(rev, nbits);
    }

    fn flush_byte(&mut self) {
        if self.bit_count > 0 {
            self.out.push((self.bit_buf & 0xFF) as u8);
            self.bit_buf = 0;
            self.bit_count = 0;
        }
    }
}

#[inline]
fn write_fixed_lit(bw: &mut BitWriter, sym: u32) {
    if sym <= 143 {
        bw.write_huff_msb(0b0011_0000 + sym, 8);
    } else if sym <= 255 {
        bw.write_huff_msb(0b1_1001_0000 + (sym - 144), 9);
    } else if sym <= 279 {
        bw.write_huff_msb(sym - 256, 7);
    } else {
        bw.write_huff_msb(0b1100_0000 + (sym - 280), 8);
    }
}

const LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LEN_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

fn write_fixed_match(bw: &mut BitWriter, len: usize, dist: usize) {
    let l = len as u16;
    let mut li = 28usize;
    for (i, &base) in LEN_BASE.iter().enumerate() {
        let next = if i + 1 < 29 { LEN_BASE[i + 1] } else { 259 };
        if l >= base && l < next {
            li = i;
            break;
        }
    }
    write_fixed_lit(bw, 257 + li as u32);
    if LEN_EXTRA[li] > 0 {
        bw.write_bits(u32::from(l - LEN_BASE[li]), u32::from(LEN_EXTRA[li]));
    }

    let d = dist as u16;
    let mut di = 29usize;
    for (i, &base) in DIST_BASE.iter().enumerate() {
        let next = if i + 1 < 30 { DIST_BASE[i + 1] } else { 32769 };
        if d >= base && d < next {
            di = i;
            break;
        }
    }
    bw.write_huff_msb(di as u32, 5);
    if DIST_EXTRA[di] > 0 {
        bw.write_bits(u32::from(d - DIST_BASE[di]), u32::from(DIST_EXTRA[di]));
    }
}

fn adler32(data: &[u8]) -> u32 {
    const MOD: u32 = 65521;
    let mut a = 1u32;
    let mut b = 0u32;
    for &byte in data {
        a += u32::from(byte);
        if a >= MOD {
            a -= MOD;
        }
        b += a;
        if b >= MOD {
            b -= MOD;
        }
    }
    (b << 16) | a
}

/// Compress bytes into a valid zlib-framed DEFLATE stream (fixed Huffman + LZ77).
/// Used exclusively for Whisper's `compression_ratio` repetition detector (zero external crates).
pub fn zlib_compress_len(raw: &[u8]) -> usize {
    const HASH_BITS: usize = 12;
    const HASH_SIZE: usize = 1 << HASH_BITS;
    const MAX_CHAIN: usize = 16;
    const WINDOW: usize = 32768;
    const MIN_MATCH: usize = 3;
    const MAX_MATCH: usize = 258;

    let mut bw = BitWriter::new(raw.len() + 16);
    // Zlib header (CM=8 deflate, CINFO=7 32K, default level, check bits valid)
    bw.out.push(0x78);
    bw.out.push(0x9C);
    // DEFLATE block header: BFINAL=1, BTYPE=01 (fixed Huffman)
    bw.write_bits(1, 1);
    bw.write_bits(1, 2);

    let mut head = vec![u32::MAX; HASH_SIZE];
    let mut prev = vec![u32::MAX; raw.len()];

    let hash3 = |pos: usize| -> usize {
        let a = raw[pos] as usize;
        let b = raw[pos + 1] as usize;
        let c = raw[pos + 2] as usize;
        ((a << 5) ^ (b << 2) ^ c).wrapping_mul(2654435761usize) >> (usize::BITS as usize - HASH_BITS)
    };

    let mut pos = 0usize;
    let n = raw.len();
    while pos < n {
        let mut best_len = 0usize;
        let mut best_dist = 0usize;

        if pos + MIN_MATCH <= n {
            let h = hash3(pos);
            let mut cand = head[h];
            prev[pos] = cand;
            head[h] = pos as u32;

            let mut steps = 0usize;
            while cand != u32::MAX && steps < MAX_CHAIN {
                let ci = cand as usize;
                let dist = pos - ci;
                if dist == 0 || dist > WINDOW {
                    break;
                }
                let max_l = (n - pos).min(MAX_MATCH);
                if raw[ci + best_len] == raw[pos + best_len] || best_len == 0 {
                    let mut l = 0usize;
                    while l < max_l && raw[ci + l] == raw[pos + l] {
                        l += 1;
                    }
                    if l >= MIN_MATCH && l > best_len {
                        best_len = l;
                        best_dist = dist;
                        if l == max_l {
                            break;
                        }
                    }
                }
                cand = prev[ci];
                steps += 1;
            }
        }

        if best_len >= MIN_MATCH {
            write_fixed_match(&mut bw, best_len, best_dist);
            let end = (pos + best_len).min(n);
            for p in (pos + 1)..end {
                if p + MIN_MATCH <= n {
                    let h = hash3(p);
                    prev[p] = head[h];
                    head[h] = p as u32;
                }
            }
            pos = end;
        } else {
            write_fixed_lit(&mut bw, u32::from(raw[pos]));
            pos += 1;
        }
    }

    // End-of-block symbol 256
    write_fixed_lit(&mut bw, 256);
    bw.flush_byte();
    let csum = adler32(raw);
    bw.out.extend_from_slice(&csum.to_be_bytes());
    bw.out.len()
}

/// HF `_retrieve_compression_ratio`: packs each token ID as little-endian bytes of width
/// `floor(log2(vocab_size) / 8) + 1` (2 bytes for Whisper), compresses with zlib DEFLATE,
/// and returns `raw.len() / compressed.len()`.
pub fn compute_compression_ratio_hf(tokens: &[i32], vocab_size: usize) -> f32 {
    if tokens.is_empty() {
        return 0.0;
    }
    let bytes_per_token = if vocab_size > 1 {
        ((vocab_size as f64).log2() / 8.0).floor() as usize + 1
    } else {
        1
    };
    let mut raw = Vec::with_capacity(tokens.len() * bytes_per_token);
    for &t in tokens {
        let v = t as u32;
        for b in 0..bytes_per_token {
            raw.push(((v >> (8 * b)) & 0xFF) as u8);
        }
    }
    let comp_len = zlib_compress_len(&raw);
    if comp_len == 0 {
        return 0.0;
    }
    raw.len() as f32 / comp_len as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn logprob_uses_raw_unscaled_logits() {
        let logits = [1.0f32, 3.0, 2.0, 0.0];
        let max_l = 3.0f64;
        let z = ((1.0 - max_l).exp() + 1.0 + (2.0 - max_l).exp() + (-max_l).exp()).ln() + max_l;
        let expected_1 = (3.0 - z) as f32;
        let got_1 = logprob_of_token(&logits, 1);
        assert!((got_1 - expected_1).abs() < 1e-6);

        let (best, best_lp) = argmax_and_logprob(&logits);
        assert_eq!(best, 1);
        assert!((best_lp - expected_1).abs() < 1e-6);

        // Suppressed (-inf) logits contribute zero mass.
        let sup = [f32::NEG_INFINITY, 5.0, f32::NEG_INFINITY];
        assert!((logprob_of_token(&sup, 1) - 0.0).abs() < 1e-6);
    }

    #[test]
    fn fallback_tiers_with_and_without_prev_tokens() {
        let cfg = FallbackConfig::default();

        let no_prev = build_fallback_tiers(&cfg, false);
        assert_eq!(no_prev.len(), 6);
        assert_eq!(no_prev[0], FallbackTier { temperature: 0.0, drop_prev: false });
        assert!(no_prev.iter().all(|t| !t.drop_prev));
        assert!((no_prev[1].temperature - 0.2).abs() < 1e-5);
        assert!((no_prev[5].temperature - 1.0).abs() < 1e-5);

        let with_prev = build_fallback_tiers(&cfg, true);
        assert_eq!(with_prev.len(), 7);
        assert_eq!(with_prev[0], FallbackTier { temperature: 0.0, drop_prev: false });
        assert_eq!(with_prev[1], FallbackTier { temperature: 0.0, drop_prev: true });
        assert!(with_prev[2..].iter().all(|t| t.drop_prev));
        assert!((with_prev[2].temperature - 0.2).abs() < 1e-5);
        assert!((with_prev[6].temperature - 1.0).abs() < 1e-5);
    }

    #[test]
    fn compression_ratio_separates_normal_and_repetitive_tokens() {
        // Distinct pseudo-random sequence (like natural speech) -> low ratio (< 2.4)
        let normal: Vec<i32> = (0..60)
            .map(|i| (i * 7919 + 104729) % 40000)
            .collect();
        let r_norm = compute_compression_ratio_hf(&normal, 51865);
        assert!(
            r_norm < 2.4,
            "expected normal tokens ratio < 2.4, got {r_norm}"
        );

        // Repetitive loop -> high ratio (> 2.4)
        let repeated: Vec<i32> = [1234, 5678, 9012, 345]
            .iter()
            .copied()
            .cycle()
            .take(80)
            .collect();
        let r_rep = compute_compression_ratio_hf(&repeated, 51865);
        assert!(
            r_rep > 2.4,
            "expected repeated tokens ratio > 2.4, got {r_rep}"
        );

        assert_eq!(compute_compression_ratio_hf(&[], 51865), 0.0);
    }

    #[test]
    fn better_candidate_prefers_non_repeating_highest_logprob() {
        // First candidate always wins
        assert!(is_better_candidate(false, false, f32::NEG_INFINITY, f32::INFINITY, false, -2.0, 3.5));
        // Non-repeating beats repeating even with lower logprob
        assert!(is_better_candidate(true, false, -0.5, 3.0, true, -1.8, 1.5));
        // Repeating never beats non-repeating
        assert!(!is_better_candidate(true, true, -1.8, 1.5, false, -0.2, 3.0));
        // Among non-repeating, higher avg_logprob wins
        assert!(is_better_candidate(true, true, -1.8, 1.5, true, -1.2, 1.9));
        assert!(!is_better_candidate(true, true, -1.2, 1.5, true, -1.8, 1.2));
        // Among repeating, lower compression ratio wins
        assert!(is_better_candidate(true, false, -0.5, 3.5, false, -1.0, 2.8));
    }

    #[test]
    fn mt19937_matches_standard_first_output() {
        // Canonical MT19937 seed=5489 first value is 3499211612.
        let mut rng = Mt19937::new(5489);
        assert_eq!(rng.next_u32(), 3_499_211_612);
    }

    #[test]
    fn no_speech_prob_matches_softmax_row() {
        let logits = [0.0f32, 0.0, 2.0, 0.0];
        let p = no_speech_prob(&logits, 2);
        let exp_p = (2.0f64.exp() / (3.0 + 2.0f64.exp())) as f32;
        assert!((p - exp_p).abs() < 1e-6);
        assert!(p > FallbackConfig::default().no_speech_thold);
        assert_eq!(no_speech_prob(&logits, -1), 0.0);
        assert_eq!(no_speech_prob(&logits, 99), 0.0);
    }

    #[test]
    fn greedy_pick_bitmask_matches_suppress_and_argmax_bit_for_bit() {
        let assert_exact = |raw: &[f32], suppress: &[i32], begin_suppress: &[i32]| {
            let mut ref_logits = raw.to_vec();
            suppress_tokens_inplace(&mut ref_logits, suppress);
            suppress_tokens_inplace(&mut ref_logits, begin_suppress);
            let expected = argmax_and_logprob(&ref_logits);

            let mut mask = SuppressBitmask::new(raw.len(), suppress);
            mask.merge(begin_suppress);
            let got = greedy_pick_bitmask(raw, &mask);

            assert_eq!(got.0, expected.0, "id mismatch");
            if expected.1.is_nan() {
                assert!(got.1.is_nan(), "expected NaN, got {}", got.1);
            } else {
                assert_eq!(
                    got.1.to_bits(),
                    expected.1.to_bits(),
                    "logprob bits mismatch: got {} vs expected {}",
                    got.1,
                    expected.1
                );
            }
        };

        // Empty slice
        assert_exact(&[], &[], &[]);

        // Non-multiple-of-64 vocab with multiple suppressed blocks + clean blocks
        let mut big: Vec<f32> = (0..300)
            .map(|i| (((i * 43 + 7) % 113) as f32 - 56.0) * 0.1)
            .collect();
        big[0] = 99.0; // suppressed index 0
        big[63] = 50.0; // block boundary
        big[64] = 12.5;
        big[299] = 12.5; // tie in tail (lower index 64 must win)
        assert_exact(&big, &[0, 63, 128, 255, 298, -1, 999], &[1, 65, 297]);

        // All suppressed
        let small = [1.0f32, 2.0, 3.0, 4.0];
        assert_exact(&small, &[0, 1, 2, 3], &[]);

        // NaN and -inf logits (both index 0 and middle)
        let specials1 = [f32::NEG_INFINITY, f32::NAN, 1.5, f32::NEG_INFINITY, 2.5];
        assert_exact(&specials1, &[4], &[]);
        let specials2 = [f32::NAN, 1.0, 2.0, 3.0];
        assert_exact(&specials2, &[3], &[]);
        let specials3 = [f32::NAN, 1.0, 2.0, 3.0];
        assert_exact(&specials3, &[0], &[]);

        // Exact multiple of 64
        let exact64: Vec<f32> = (0..128).map(|i| (i as f32) * 0.05).collect();
        assert_exact(&exact64, &[127, 126], &[125]);
    }
}
