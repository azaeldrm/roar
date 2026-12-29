use std::borrow::Cow;

use crate::audio::wav::float_to_pcm16;

pub const SAMPLE_RATE: i32 = 16000;
pub const CAP_SAMPLES: i32 = SAMPLE_RATE * 60;
pub const MIN_PIECE_SAMPLES: i32 = 17600;
pub const MAX_PIECE_SAMPLES: i32 = 480000;
pub const VOICE_RMS: f64 = 0.004;
pub const SPEECH_LEAD_MS: i32 = 300;
pub const SPEECH_TAIL_MS: i32 = 500;
pub const SPEECH_GAP_MS: i32 = 300;
pub const SPEECH_MIN_MS: i32 = 120;
pub const SILENCED_MS: i32 = 1000;

#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CutReason {
    #[default]
    Pause = 0,
    Edge = 1,
    Stop = 2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Piece {
    pub index: i32,
    pub start: i32,
    pub end: i32,
    pub has_overlap: bool,
    pub reason: CutReason,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChunkerParams {
    pub rate: i32,
    pub min_ms: i32,
    pub max_ms: i32,
    pub pause_ms: i32,
    pub fallback_window_ms: i32,
    pub fallback_overlap_ms: i32,
    pub voice_rms: f64,
}

impl Default for ChunkerParams {
    fn default() -> Self {
        Chunker::default_params()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct BlockResult {
    pub rms: f64,
    pub level: f32,
    pub muted: bool,
    pub has_piece: bool,
    pub piece: Piece,
}

#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FinishKind {
    #[default]
    Silent = 0,
    Single = 1,
    Streamed = 2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FinishResult {
    pub kind: FinishKind,
    pub start: i32,
    pub end: i32,
    pub has_tail: bool,
    pub tail: Piece,
    pub audio_ms: i64,
}

pub struct SplitPiece<'a> {
    pub piece: Piece,
    pub pcm: Cow<'a, [f32]>,
}

fn format_fixed_half_up(mut x: f64, precision: usize) -> String {
    if x.is_nan() {
        return "NaN".to_string();
    }
    if x.is_infinite() {
        return if x < 0.0 {
            "-Infinity".to_string()
        } else {
            "Infinity".to_string()
        };
    }
    let neg = x.is_sign_negative() && x != 0.0;
    if x < 0.0 {
        x = -x;
    }
    if x == 0.0 {
        let mut z = String::from("0.");
        for _ in 0..precision {
            z.push('0');
        }
        return z;
    }

    // Format in scientific notation with full round-trip precision (matching C++ to_chars).
    let sci = format!("{x:e}");
    let mut parts = sci.split(['e', 'E']);
    let mant = parts.next().unwrap_or("0");
    let exp10: i32 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0);

    let digits: Vec<u8> = mant
        .bytes()
        .filter(|b| b.is_ascii_digit())
        .collect();

    let keep = exp10 + (precision as i32) + 1;
    let mut out = String::new();
    if neg {
        out.push('-');
    }

    if keep < 0 {
        out.push_str("0.");
        for _ in 0..precision {
            out.push('0');
        }
        return out;
    }
    if keep == 0 {
        if !digits.is_empty() && digits[0] >= b'5' {
            if precision == 0 {
                out.push('1');
            } else {
                out.push_str("0.");
                for _ in 0..(precision - 1) {
                    out.push('0');
                }
                out.push('1');
            }
        } else {
            out.push_str("0.");
            for _ in 0..precision {
                out.push('0');
            }
        }
        return out;
    }

    let keep_u = keep as usize;
    let mut d = vec![b'0'; keep_u];
    let copy_n = digits.len().min(keep_u);
    d[..copy_n].copy_from_slice(&digits[..copy_n]);

    if keep_u < digits.len() && digits[keep_u] >= b'5' {
        let mut carry = 1u8;
        for b in d.iter_mut().rev() {
            let v = (*b - b'0') + carry;
            if v >= 10 {
                *b = b'0';
                carry = 1;
            } else {
                *b = b'0' + v;
                carry = 0;
                break;
            }
        }
        if carry != 0 {
            d.insert(0, b'1');
        }
    }

    let d_str = std::str::from_utf8(&d).unwrap();
    let frac_start = (d.len() as i32) - (precision as i32);
    if frac_start <= 0 {
        out.push_str("0.");
        for _ in 0..(-frac_start) {
            out.push('0');
        }
        out.push_str(d_str);
    } else {
        let split = frac_start as usize;
        out.push_str(&d_str[..split]);
        out.push('.');
        out.push_str(&d_str[split..split + precision]);
    }
    out
}

pub fn speech_span(first: i32, last: i32, count: i32, rate: i32) -> (i32, i32) {
    if first < 0 {
        return (0, count);
    }
    let lead = ((rate as i64) * (SPEECH_LEAD_MS as i64) / 1000) as i32;
    let tail = ((rate as i64) * (SPEECH_TAIL_MS as i64) / 1000) as i32;
    let s0 = (first - lead).max(0);
    let s1 = (last + tail).min(count);
    (s0, s1)
}

#[inline]
pub fn level(rms: f64) -> f32 {
    if rms.is_nan() || rms <= 0.0 {
        return 0.0;
    }
    let v = (20.0 * rms.log10() + 60.0) / 60.0;
    v.clamp(0.0, 1.0) as f32
}

pub fn block_rms_short(pcm: &[i16], start: i32, count: i32) -> f64 {
    if count <= 0 || pcm.is_empty() {
        return 0.0;
    }
    let src = &pcm[start as usize..(start + count) as usize];
    if count <= 8_000_000 {
        let mut energy = 0i64;
        for &s in src {
            let si = i64::from(s);
            energy += si * si;
        }
        ((energy as f64) / (count as f64)).sqrt() / 32768.0
    } else {
        let mut energy = 0.0f64;
        for &s in src {
            let sf = f64::from(s);
            energy += sf * sf;
        }
        (energy / (count as f64)).sqrt() / 32768.0
    }
}

pub fn find_split_energy(pcm: &[i16], start: i32, end: i32, window: i32) -> i32 {
    if end <= start || window <= 0 {
        return start;
    }
    let seg_len = end - start;
    if seg_len <= window {
        return start + seg_len / 2;
    }
    let mut min_e = f64::INFINITY;
    let mut best = start;
    let upper = seg_len - window;
    let mut i = 0;
    while i < upper {
        let e = block_rms_short(pcm, start + i, window);
        if e < min_e {
            min_e = e;
            best = start + i;
        }
        i += window;
    }
    best
}

pub fn threads_for(max_freqs: &[i64], cores: i32) -> i32 {
    let mut known = 0i32;
    let mut min_f = i64::MAX;
    let mut max_f = 0i64;
    let mut min_count = 0i32;
    for &f in max_freqs {
        if f <= 0 {
            continue;
        }
        known += 1;
        if f < min_f {
            min_f = f;
            min_count = 1;
        } else if f == min_f {
            min_count += 1;
        }
        if f > max_f {
            max_f = f;
        }
    }
    let fast = if known == cores && known > 0 && min_f != max_f {
        known - min_count
    } else {
        cores / 2
    };
    fast.clamp(2, 6)
}

pub fn piece_samples(start: i32, end: i32) -> usize {
    if start < 0 || end < start {
        return 0;
    }
    let kept = (end - start) as usize;
    kept.max(MIN_PIECE_SAMPLES as usize)
}

pub fn pcm16_to_float(pcm: &[i16], start: i32, end: i32, out: &mut [f32]) -> bool {
    if start < 0 || end < start {
        return false;
    }
    let kept = (end - start) as usize;
    if kept > out.len() {
        return false;
    }
    if start as usize + kept > pcm.len() {
        return false;
    }
    const INV_SCALE: f32 = 1.0 / 32768.0;
    let src = &pcm[start as usize..start as usize + kept];
    for (dst, &s) in out[..kept].iter_mut().zip(src.iter()) {
        *dst = (s as f32) * INV_SCALE;
    }
    if out.len() > kept {
        out[kept..].fill(0.0);
    }
    true
}

#[derive(Debug, Clone, Copy)]
pub struct SpeechEdges {
    rate: i32,
    first: i32,
    last: i32,
    voiced: i32,
    start: i32,
    end: i32,
    voice: i32,
}

impl Default for SpeechEdges {
    fn default() -> Self {
        Self::new(SAMPLE_RATE)
    }
}

impl SpeechEdges {
    pub fn new(rate: i32) -> Self {
        Self {
            rate,
            first: -1,
            last: 0,
            voiced: 0,
            start: -1,
            end: 0,
            voice: 0,
        }
    }

    pub fn block(&mut self, at: i32, n: i32, voiced: bool) {
        if !voiced {
            return;
        }
        self.voiced += n;
        let gap = (self.rate as i64) * (SPEECH_GAP_MS as i64) / 1000;
        if self.start < 0 || (at as i64) - (self.end as i64) > gap {
            self.start = at;
            self.voice = 0;
        }
        self.voice += n;
        self.end = at + n;
        let min_voice = (self.rate as i64) * (SPEECH_MIN_MS as i64) / 1000;
        if (self.voice as i64) >= min_voice {
            if self.first < 0 {
                self.first = self.start;
            }
            self.last = self.end;
        }
    }

    pub fn has_speech(&self, count: i32, strict: bool) -> bool {
        !(self.voiced < self.rate / 10 || count < self.rate / 4 || (strict && self.first < 0))
    }

    pub fn heard(&self, count: i32, strict: bool) -> Option<(i32, i32)> {
        if !self.has_speech(count, strict) {
            return None;
        }
        Some(speech_span(self.first, self.last, count, self.rate))
    }

    pub fn first(&self) -> i32 {
        self.first
    }

    pub fn last(&self) -> i32 {
        self.last
    }

    pub fn voiced(&self) -> i32 {
        self.voiced
    }
}

pub struct Chunker {
    rate: i32,
    min_ms: i32,
    pause_ms: i32,
    voice_rms: f64,

    block_samples: i32,
    min_samples: i32,
    max_samples: i32,
    fb_samples: i32,
    fb_overlap_samples: i32,
    need_quiet_blocks: i32,

    all_edges: SpeechEdges,
    chunk_edges: SpeechEdges,
    total_samples: i32,
    chunk_start: i32,
    last_cut_end: i32,
    next_has_overlap: bool,
    emitted_count: i32,
    quiet_run: i32,
    block_count: i32,
    noise_rms: f64,
    speech_rms: f64,
    pause_cuts: i32,
    edge_cuts: i32,
    longest_quiet_blocks: i32,
    eligible_blocks: i32,

    leading_zeros: i64,
    live: bool,
}

impl Default for Chunker {
    fn default() -> Self {
        Self::new(Self::default_params())
    }
}

impl Chunker {
    pub const fn default_params() -> ChunkerParams {
        ChunkerParams {
            rate: SAMPLE_RATE,
            min_ms: 12000,
            max_ms: 30000,
            pause_ms: 350,
            fallback_window_ms: 5000,
            fallback_overlap_ms: 1000,
            voice_rms: VOICE_RMS,
        }
    }

    pub fn valid_params(p: &ChunkerParams) -> bool {
        if p.rate < 20 || p.rate > 1_000_000 {
            return false;
        }
        if p.min_ms < 0 || p.max_ms <= 0 || p.min_ms > p.max_ms {
            return false;
        }
        if p.pause_ms < 0 || p.fallback_window_ms < 0 || p.fallback_overlap_ms < 0 {
            return false;
        }
        if p.fallback_overlap_ms >= p.max_ms {
            return false;
        }
        if !p.voice_rms.is_finite() || p.voice_rms < 0.0 {
            return false;
        }
        let max_s = (p.max_ms as i64) * (p.rate as i64) / 1000;
        if max_s <= 0 || max_s > (i32::MAX as i64) {
            return false;
        }
        let fb_s = (p.fallback_window_ms as i64) * (p.rate as i64) / 1000;
        fb_s <= (i32::MAX as i64)
    }

    pub fn new(p: ChunkerParams) -> Self {
        Self {
            rate: p.rate,
            min_ms: p.min_ms,
            pause_ms: p.pause_ms,
            voice_rms: p.voice_rms,
            block_samples: p.rate / 20,
            min_samples: ((p.min_ms as i64) * (p.rate as i64) / 1000) as i32,
            max_samples: ((p.max_ms as i64) * (p.rate as i64) / 1000) as i32,
            fb_samples: ((p.fallback_window_ms as i64) * (p.rate as i64) / 1000) as i32,
            fb_overlap_samples: ((p.fallback_overlap_ms as i64) * (p.rate as i64) / 1000) as i32,
            need_quiet_blocks: (p.pause_ms / 50).max(1),
            all_edges: SpeechEdges::new(p.rate),
            chunk_edges: SpeechEdges::new(p.rate),
            total_samples: 0,
            chunk_start: 0,
            last_cut_end: 0,
            next_has_overlap: false,
            emitted_count: 0,
            quiet_run: 0,
            block_count: 0,
            noise_rms: 0.004,
            speech_rms: 0.05,
            pause_cuts: 0,
            edge_cuts: 0,
            longest_quiet_blocks: 0,
            eligible_blocks: 0,
            leading_zeros: 0,
            live: false,
        }
    }

    pub fn quiet_threshold(&self) -> f64 {
        let dyn_t = self.noise_rms + 0.18 * (self.speech_rms - self.noise_rms).max(0.0);
        let by_floor = self.noise_rms * 2.2 + 0.004;
        dyn_t.min(by_floor).clamp(0.010, 0.060)
    }

    fn emit(&mut self, pcm: &[i16], raw_cut: i32, overlap_samples: i32, reason: CutReason) -> Piece {
        let cut = raw_cut.clamp(self.chunk_start + 1, self.total_samples);
        let piece = Piece {
            index: self.emitted_count,
            start: self.chunk_start,
            end: cut,
            has_overlap: self.next_has_overlap,
            reason,
        };
        self.emitted_count += 1;
        let next_start = if overlap_samples > 0 && cut > self.chunk_start + overlap_samples {
            cut - overlap_samples
        } else {
            cut
        };
        self.chunk_start = next_start;
        self.last_cut_end = cut;
        self.next_has_overlap = next_start < cut;
        self.quiet_run = 0;

        self.chunk_edges = SpeechEdges::new(self.rate);
        let mut pos = self.chunk_start;
        while pos < self.total_samples {
            let bn = self.block_samples.min(self.total_samples - pos);
            let voiced = block_rms_short(pcm, pos, bn) > self.voice_rms;
            self.chunk_edges.block(pos - self.chunk_start, bn, voiced);
            pos += bn;
        }
        piece
    }

    pub fn feed(&mut self, pcm: &[i16], offset: i32, count: i32, rms: f64) -> Option<Piece> {
        if count <= 0 {
            return None;
        }
        if self.block_count == 0 {
            self.noise_rms = rms.min(0.03);
            self.speech_rms = rms.max(0.03);
        } else {
            if rms < self.noise_rms {
                self.noise_rms = 0.7 * self.noise_rms + 0.3 * rms;
            } else if rms < self.noise_rms * 1.8 + 0.005 {
                self.noise_rms = 0.96 * self.noise_rms + 0.04 * rms;
            }
            if rms > self.speech_rms {
                self.speech_rms = 0.8 * self.speech_rms + 0.2 * rms;
            } else if rms > self.noise_rms * 2.5 {
                self.speech_rms = 0.985 * self.speech_rms + 0.015 * rms;
            }
        }
        self.block_count += 1;

        let voiced = rms > self.voice_rms;
        self.all_edges.block(offset, count, voiced);
        self.chunk_edges.block(offset - self.chunk_start, count, voiced);
        self.total_samples = offset + count;

        let cur_len = self.total_samples - self.chunk_start;
        let quiet_thresh = self.quiet_threshold();

        let has_real_speech = self.chunk_edges.has_speech(cur_len, true);
        if cur_len >= self.min_samples && has_real_speech {
            self.eligible_blocks += 1;
            if rms < quiet_thresh {
                self.quiet_run += 1;
                self.longest_quiet_blocks = self.longest_quiet_blocks.max(self.quiet_run);
                if self.quiet_run >= self.need_quiet_blocks {
                    let pause_samples = self.need_quiet_blocks * self.block_samples;
                    let cut = self.total_samples - pause_samples / 2;
                    self.pause_cuts += 1;
                    return Some(self.emit(pcm, cut, 0, CutReason::Pause));
                }
            } else {
                self.quiet_run = 0;
            }
        } else {
            self.quiet_run = 0;
        }

        if self.total_samples - self.chunk_start >= self.max_samples {
            if !has_real_speech {
                let lead = ((self.rate as i64) * (SPEECH_LEAD_MS as i64) / 1000) as i32;
                self.chunk_start = self.chunk_start.max(self.total_samples - lead);
                self.chunk_edges = SpeechEdges::new(self.rate);
                self.quiet_run = 0;
                return None;
            }
            let limit = self.chunk_start + self.max_samples;
            let cut = if self.fb_samples > 0 {
                let s0 = if limit > self.chunk_start + self.fb_samples {
                    limit - self.fb_samples
                } else {
                    self.chunk_start
                };
                find_split_energy(pcm, s0, limit, self.rate / 10)
            } else {
                limit
            };
            self.edge_cuts += 1;
            return Some(self.emit(pcm, cut, self.fb_overlap_samples, CutReason::Edge));
        }
        None
    }

    pub fn capture(&mut self, pcm: &[i16], offset: i32, count: i32) -> BlockResult {
        let mut out = BlockResult::default();
        if count <= 0 {
            return out;
        }

        let mut energy = 0.0f64;
        let slice = &pcm[offset as usize..(offset + count) as usize];
        for &s in slice {
            if s != 0 {
                self.live = true;
            }
            let sd = f64::from(s);
            energy += sd * sd;
        }
        if !self.live {
            self.leading_zeros += i64::from(count);
            if self.leading_zeros >= (self.rate as i64) * (SILENCED_MS as i64) / 1000 {
                out.muted = true;
                return out;
            }
        }
        let rms = (energy / (count as f64)).sqrt() / 32768.0;
        out.rms = rms;
        out.level = level(rms);
        if let Some(piece) = self.feed(pcm, offset, count, rms) {
            out.has_piece = true;
            out.piece = piece;
        }
        out
    }

    pub fn finish(&mut self, strict: bool) -> FinishResult {
        if self.emitted_count == 0 {
            let Some((s0, s1)) = self.all_edges.heard(self.total_samples, strict) else {
                return FinishResult {
                    kind: FinishKind::Silent,
                    ..FinishResult::default()
                };
            };
            let kept = s1 - s0;
            return FinishResult {
                kind: FinishKind::Single,
                start: s0,
                end: s1,
                has_tail: false,
                tail: Piece::default(),
                audio_ms: (kept as i64) * 1000 / (self.rate as i64),
            };
        }

        let audio_ms = match self.all_edges.heard(self.total_samples, strict) {
            Some((all_s0, all_s1)) => ((all_s1 - all_s0) as i64) * 1000 / (self.rate as i64),
            None => (self.total_samples as i64) * 1000 / (self.rate as i64),
        };

        let rem = self.total_samples - self.chunk_start;
        let new_after_cut = self.total_samples - self.last_cut_end;
        if rem <= 0 || new_after_cut < self.rate / 10 || !self.chunk_edges.has_speech(rem, true) {
            return FinishResult {
                kind: FinishKind::Streamed,
                audio_ms,
                ..FinishResult::default()
            };
        }

        let s0 = self.chunk_start;
        let mut s1 = self.total_samples;
        if self.chunk_edges.first() >= 0 {
            let tail_margin = ((self.rate as i64) * (SPEECH_TAIL_MS as i64) / 1000) as i32;
            let tail_end = self
                .total_samples
                .min(self.chunk_start + self.chunk_edges.last() + tail_margin);
            s1 = (s0 + rem.min(self.rate / 4)).max(tail_end);
        }
        let tail = Piece {
            index: self.emitted_count,
            start: s0,
            end: s1,
            has_overlap: self.next_has_overlap,
            reason: CutReason::Stop,
        };
        self.emitted_count += 1;
        FinishResult {
            kind: FinishKind::Streamed,
            start: 0,
            end: 0,
            has_tail: true,
            tail,
            audio_ms,
        }
    }

    pub fn speech_span(&self, strict: bool) -> Option<(i32, i32)> {
        if self.total_samples <= 0 {
            return None;
        }
        self.all_edges
            .heard(self.total_samples, strict)
            .or(Some((0, self.total_samples)))
    }

    pub fn describe(&self) -> String {
        let rec_s = format_fixed_half_up((self.total_samples as f64) / (self.rate as f64), 1);
        let stats = format!(
            "recorded={rec_s}s cuts={} (pause={} edge={}) longest_quiet_after_12s_ms={} need_ms={} quiet_thresh={} noise_rms={} speech_rms={}",
            self.pause_cuts + self.edge_cuts,
            self.pause_cuts,
            self.edge_cuts,
            self.longest_quiet_blocks * 50,
            self.pause_ms,
            format_fixed_half_up(self.quiet_threshold(), 4),
            format_fixed_half_up(self.noise_rms, 4),
            format_fixed_half_up(self.speech_rms, 4),
        );
        if self.emitted_count > 0 {
            return format!("background pieces: {stats}");
        }
        let why = if self.total_samples < self.min_samples {
            format!("shorter than {} s", self.min_ms / 1000)
        } else if self.eligible_blocks == 0 {
            format!("no speech heard after {} s", self.min_ms / 1000)
        } else {
            format!(
                "no pause of {} ms after {} s",
                self.pause_ms,
                self.min_ms / 1000
            )
        };
        format!("no background piece ({why}), whole recording at stop: {stats}")
    }

    pub fn total_samples(&self) -> i32 {
        self.total_samples
    }

    pub fn rate(&self) -> i32 {
        self.rate
    }
}

fn push_float_slice<'a>(
    out: &mut Vec<SplitPiece<'a>>,
    piece: Piece,
    src: &'a [f32],
    raw_start: i32,
    raw_end: i32,
) {
    let max_len = src.len() as i32;
    let s0 = raw_start.clamp(0, max_len);
    let s1 = raw_end.clamp(s0, max_len);
    let kept = (s1 - s0) as usize;
    if kept >= MIN_PIECE_SAMPLES as usize {
        out.push(SplitPiece {
            piece,
            pcm: Cow::Borrowed(&src[s0 as usize..s1 as usize]),
        });
    } else {
        let mut buf = vec![0.0f32; MIN_PIECE_SAMPLES as usize];
        if kept > 0 {
            buf[..kept].copy_from_slice(&src[s0 as usize..s1 as usize]);
        }
        out.push(SplitPiece {
            piece,
            pcm: Cow::Owned(buf),
        });
    }
}

fn append_fixed_windows<'a>(out: &mut Vec<SplitPiece<'a>>, src: &'a [f32]) {
    let total = src.len() as i32;
    let max_w = MAX_PIECE_SAMPLES;
    let overlap = SAMPLE_RATE;
    let mut start = 0;
    let mut idx = 0;
    while start < total {
        let end = total.min(start + max_w);
        let has_overlap = idx > 0;
        let reason = if end < total {
            CutReason::Edge
        } else {
            CutReason::Stop
        };
        let p = Piece {
            index: idx,
            start,
            end,
            has_overlap,
            reason,
        };
        idx += 1;
        push_float_slice(out, p, src, start, end);
        if end >= total {
            break;
        }
        start = (start + 1).max(end - overlap);
    }
}

fn append_fixed_windows_owned(out: &mut Vec<SplitPiece<'_>>, src: &[f32]) {
    let total = src.len() as i32;
    let max_w = MAX_PIECE_SAMPLES;
    let overlap = SAMPLE_RATE;
    let mut start = 0;
    let mut idx = 0;
    while start < total {
        let end = total.min(start + max_w);
        let has_overlap = idx > 0;
        let reason = if end < total {
            CutReason::Edge
        } else {
            CutReason::Stop
        };
        let p = Piece {
            index: idx,
            start,
            end,
            has_overlap,
            reason,
        };
        idx += 1;
        let s0 = start.clamp(0, total) as usize;
        let s1 = end.clamp(start, total) as usize;
        let kept = s1 - s0;
        let buf_len = kept.max(MIN_PIECE_SAMPLES as usize);
        let mut buf = vec![0.0f32; buf_len];
        buf[..kept].copy_from_slice(&src[s0..s1]);
        out.push(SplitPiece {
            piece: p,
            pcm: Cow::Owned(buf),
        });
        if end >= total {
            break;
        }
        start = (start + 1).max(end - overlap);
    }
}

pub fn split_offline<'a>(samples: &'a [f32], strict: bool) -> Vec<SplitPiece<'a>> {
    let mut out = Vec::new();
    if samples.is_empty() {
        return out;
    }
    if samples.len() <= MAX_PIECE_SAMPLES as usize {
        let end = samples.len() as i32;
        push_float_slice(
            &mut out,
            Piece {
                index: 0,
                start: 0,
                end,
                has_overlap: false,
                reason: CutReason::Stop,
            },
            samples,
            0,
            end,
        );
        return out;
    }

    let mut shorts = vec![0i16; samples.len()];
    let mut chunker = Chunker::default();
    let block = SAMPLE_RATE / 20;
    let total = samples.len() as i32;
    let mut pos = 0;
    while pos < total {
        let n = block.min(total - pos);
        let mut energy = 0.0f64;
        for i in pos..pos + n {
            let f = samples[i as usize];
            shorts[i as usize] = float_to_pcm16(f);
            let v = f64::from(f);
            energy += v * v;
        }
        let rms = (energy / (n as f64)).sqrt();
        if let Some(p) = chunker.feed(&shorts, pos, n, rms) {
            push_float_slice(&mut out, p, samples, p.start, p.end);
        }
        pos += n;
    }

    let fin = chunker.finish(strict);
    match fin.kind {
        FinishKind::Streamed => {
            if fin.has_tail {
                push_float_slice(&mut out, fin.tail, samples, fin.tail.start, fin.tail.end);
            }
        }
        FinishKind::Single => {
            let kept = (fin.end - fin.start).max(0) as usize;
            let done_len = kept.max(MIN_PIECE_SAMPLES as usize);
            let mut done_pcm = vec![0.0f32; done_len];
            pcm16_to_float(&shorts, fin.start, fin.end, &mut done_pcm);
            if done_len <= MAX_PIECE_SAMPLES as usize {
                out.push(SplitPiece {
                    piece: Piece {
                        index: 0,
                        start: 0,
                        end: done_len as i32,
                        has_overlap: false,
                        reason: CutReason::Stop,
                    },
                    pcm: Cow::Owned(done_pcm),
                });
            } else {
                append_fixed_windows_owned(&mut out, &done_pcm);
            }
        }
        FinishKind::Silent => {
            if out.is_empty() {
                append_fixed_windows(&mut out, samples);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const PI: f64 = std::f64::consts::PI;

    fn fill_tone(buf: &mut [i16], start: i32, end: i32, rms: f64) {
        let amp = (rms * 2.0f64.sqrt() * 32768.0).min(32767.0);
        let limit = end.min(buf.len() as i32);
        for i in start..limit {
            buf[i as usize] =
                ((2.0 * PI * 440.0 * (i as f64) / (SAMPLE_RATE as f64)).sin() * amp) as i32 as i16;
        }
    }

    fn feed_all(chunker: &mut Chunker, pcm: &[i16]) -> Vec<Piece> {
        let count = pcm.len() as i32;
        let block = SAMPLE_RATE / 20;
        let mut pieces = Vec::new();
        let mut pos = 0;
        while pos < count {
            let n = block.min(count - pos);
            let mut energy = 0.0f64;
            for i in pos..pos + n {
                let s = f64::from(pcm[i as usize]);
                energy += s * s;
            }
            let rms = (energy / (n as f64)).sqrt() / 32768.0;
            if let Some(p) = chunker.feed(pcm, pos, n, rms) {
                pieces.push(p);
            }
            pos += n;
        }
        pieces
    }

    #[test]
    fn keeps_the_speech_and_its_margins() {
        assert_eq!(speech_span(-1, 0, 1000, SAMPLE_RATE), (0, 1000));
        assert_eq!(speech_span(16000, 32000, 80000, SAMPLE_RATE), (11200, 40000));
    }

    #[test]
    fn a_click_is_not_speech() {
        let mut edges = SpeechEdges::default();
        edges.block(0, 800, true);
        assert_eq!(edges.first(), -1);
        for i in 1..=4 {
            edges.block(16000 + i * 800, 800, true);
        }
        assert_eq!(edges.first(), 16800);
    }

    #[test]
    fn a_recording_with_nothing_said_is_silent() {
        let mut quiet = SpeechEdges::default();
        for i in 0..160 {
            quiet.block(i * 800, 800, false);
        }
        assert_eq!(quiet.heard(128000, true), None);
        assert_eq!(quiet.heard(128000, false), None);

        let mut clicks = SpeechEdges::default();
        for i in 0..160 {
            clicks.block(i * 800, 800, i % 40 == 0);
        }
        assert_eq!(clicks.heard(128000, true), None);
        assert_eq!(clicks.heard(128000, false), Some((0, 128000)));
    }

    #[test]
    fn speech_reaches_both_models_alike() {
        let mut edges = SpeechEdges::default();
        for i in 0..100 {
            edges.block(i * 800, 800, (20..40).contains(&i));
        }
        for strict in [false, true] {
            assert_eq!(edges.heard(80000, strict), Some((11200, 40000)));
        }
        let mut short_edges = SpeechEdges::default();
        short_edges.block(0, 3200, true);
        assert_eq!(short_edges.heard(3200, false), None);
    }

    #[test]
    fn level_runs_from_minus_60db_to_full_scale() {
        assert_eq!(level(0.0), 0.0);
        assert_eq!(level(0.0005), 0.0);
        assert!((level(0.001 * 31.6227766) - 0.5).abs() < 0.001);
        assert_eq!(level(1.0), 1.0);
    }

    #[test]
    fn a_model_gets_the_faster_cores() {
        let s24 = [2265600, 2265600, 2956800, 2956800, 2956800, 3148800, 3148800, 3398400];
        assert_eq!(threads_for(&s24, 8), 6);
        let zeros = [0; 8];
        assert_eq!(threads_for(&zeros, 8), 4);
        assert_eq!(threads_for(&[], 2), 2);
    }

    #[test]
    fn short_dictation_under_12s_takes_exact_single_shot_path_and_preserves_soft_edges() {
        let mut pcm = vec![0i16; (SAMPLE_RATE * 8) as usize];
        fill_tone(&mut pcm, SAMPLE_RATE, SAMPLE_RATE + SAMPLE_RATE / 2, 0.006);
        fill_tone(&mut pcm, SAMPLE_RATE + SAMPLE_RATE / 2, SAMPLE_RATE * 5, 0.12);
        fill_tone(&mut pcm, SAMPLE_RATE * 5, SAMPLE_RATE * 5 + SAMPLE_RATE / 2, 0.006);

        let mut chunker = Chunker::default();
        let emitted = feed_all(&mut chunker, &pcm);
        assert!(emitted.is_empty());
        let done = chunker.finish(true);
        assert_eq!(done.kind, FinishKind::Single);

        let mut edges = SpeechEdges::default();
        let block = SAMPLE_RATE / 20;
        let mut pos = 0;
        while pos < pcm.len() as i32 {
            let n = block.min(pcm.len() as i32 - pos);
            let mut e = 0.0f64;
            for i in pos..pos + n {
                let s = f64::from(pcm[i as usize]);
                e += s * s;
            }
            edges.block(pos, n, (e / (n as f64)).sqrt() / 32768.0 > 0.004);
            pos += n;
        }
        let (s0, s1) = edges.heard(pcm.len() as i32, true).unwrap();
        let kept = s1 - s0;
        assert_eq!(done.start, s0);
        assert_eq!(done.end, s1);
        assert_eq!(done.audio_ms, (kept as i64) * 1000 / (SAMPLE_RATE as i64));

        let mut got = vec![0.0f32; piece_samples(done.start, done.end)];
        assert!(pcm16_to_float(&pcm, done.start, done.end, &mut got));
        let mut expected = vec![0.0f32; (kept as usize).max(MIN_PIECE_SAMPLES as usize)];
        for i in 0..kept as usize {
            expected[i] = (pcm[s0 as usize + i] as f32) / 32768.0;
        }
        assert_eq!(got, expected);
    }

    #[test]
    fn cpu_only_chunker_waits_until_30s() {
        let mut pcm = vec![0i16; (SAMPLE_RATE * 20) as usize];
        fill_tone(&mut pcm, SAMPLE_RATE, SAMPLE_RATE * 8, 0.12);
        let mut p = Chunker::default_params();
        p.min_ms = 30000;
        let mut chunker = Chunker::new(p);
        assert!(feed_all(&mut chunker, &pcm).is_empty());
        assert_eq!(chunker.finish(false).kind, FinishKind::Single);
    }

    #[test]
    fn describe_says_why_no_background_piece_was_cut() {
        let mut short_pcm = vec![0i16; (SAMPLE_RATE * 8) as usize];
        let len = short_pcm.len() as i32;
        fill_tone(&mut short_pcm, 0, len, 0.08);
        let mut c1 = Chunker::default();
        assert!(feed_all(&mut c1, &short_pcm).is_empty());
        let _ = c1.finish(false);
        assert!(c1.describe().starts_with("no background piece (shorter than 12 s)"));

        let mut steady = vec![0i16; (SAMPLE_RATE * 25) as usize];
        let len = steady.len() as i32;
        fill_tone(&mut steady, 0, len, 0.08);
        let mut c2 = Chunker::default();
        assert!(feed_all(&mut c2, &steady).is_empty());
        let _ = c2.finish(false);
        let d2 = c2.describe();
        assert!(d2.starts_with("no background piece (no pause of 350 ms after 12 s)"));
        assert!(d2.contains("recorded=25.0s"));

        let mut paused = vec![0i16; (SAMPLE_RATE * 20) as usize];
        let len = paused.len() as i32;
        fill_tone(&mut paused, 0, SAMPLE_RATE * 13, 0.08);
        fill_tone(&mut paused, SAMPLE_RATE * 13 + SAMPLE_RATE / 2, len, 0.08);
        let mut c3 = Chunker::default();
        assert_eq!(feed_all(&mut c3, &paused).len(), 1);
        let _ = c3.finish(false);
        let d3 = c3.describe();
        assert!(d3.starts_with("background pieces: "));
        assert!(d3.contains("cuts=1 (pause=1 edge=0)"));
    }

    #[test]
    fn describe_uses_dot_and_half_up() {
        let pcm = vec![0i16; 4000];
        let mut c = Chunker::default();
        feed_all(&mut c, &pcm);
        let d = c.describe();
        assert!(d.contains("recorded=0.3s"), "got: {d}");
        assert!(d.contains("quiet_thresh=0.0100"), "got: {d}");
    }

    #[test]
    fn silence_and_clicks_emit_no_chunks_and_finish_silent() {
        let quiet = vec![0i16; (SAMPLE_RATE * 15) as usize];
        let mut c1 = Chunker::default();
        assert!(feed_all(&mut c1, &quiet).is_empty());
        assert_eq!(c1.finish(false).kind, FinishKind::Silent);
        assert_eq!(c1.finish(true).kind, FinishKind::Silent);

        let mut clicks = vec![0i16; (SAMPLE_RATE * 16) as usize];
        for s in [1, 4, 7, 10, 13] {
            fill_tone(&mut clicks, s * SAMPLE_RATE, s * SAMPLE_RATE + SAMPLE_RATE / 20, 0.2);
        }
        let mut c2 = Chunker::default();
        assert!(feed_all(&mut c2, &clicks).is_empty());
        assert_eq!(c2.finish(true).kind, FinishKind::Silent);

        let mut late = vec![0i16; (SAMPLE_RATE * 36) as usize];
        fill_tone(&mut late, SAMPLE_RATE * 32, SAMPLE_RATE * 36, 0.12);
        let mut c3 = Chunker::default();
        assert!(feed_all(&mut c3, &late).is_empty());
        let f = c3.finish(true);
        assert_eq!(f.kind, FinishKind::Single);
        assert!((4000..=5000).contains(&f.audio_ms));
    }

    #[test]
    fn pause_after_12s_cuts_cleanly_with_zero_overlap_and_skips_silent_tail() {
        let mut pcm = vec![0i16; (SAMPLE_RATE * 20) as usize];
        fill_tone(&mut pcm, 0, SAMPLE_RATE * 13, 0.10);
        fill_tone(&mut pcm, SAMPLE_RATE * 13 + SAMPLE_RATE * 6 / 10, SAMPLE_RATE * 18, 0.10);

        let mut chunker = Chunker::default();
        let emitted = feed_all(&mut chunker, &pcm);
        assert_eq!(emitted.len(), 1);
        assert_eq!(emitted[0].reason, CutReason::Pause);
        assert!(!emitted[0].has_overlap);
        assert!(emitted[0].end >= SAMPLE_RATE * 13 && emitted[0].end <= SAMPLE_RATE * 13 + SAMPLE_RATE / 2);

        let done = chunker.finish(true);
        assert_eq!(done.kind, FinishKind::Streamed);
        assert!(done.has_tail);
        assert_eq!(done.tail.reason, CutReason::Stop);
        assert!(!done.tail.has_overlap);
        assert_eq!(done.tail.start, emitted[0].end);
    }

    #[test]
    fn trailing_pause_right_before_stop_skips_empty_tail() {
        let mut pcm = vec![0i16; (SAMPLE_RATE * 15) as usize];
        fill_tone(&mut pcm, 0, SAMPLE_RATE * 13, 0.10);
        let mut chunker = Chunker::default();
        assert_eq!(feed_all(&mut chunker, &pcm).len(), 1);
        let done = chunker.finish(true);
        assert_eq!(done.kind, FinishKind::Streamed);
        assert!(!done.has_tail);
    }

    #[test]
    fn adaptive_noise_floor_still_detects_pauses_in_noisy_room() {
        let mut pcm = vec![0i16; (SAMPLE_RATE * 22) as usize];
        let len = pcm.len() as i32;
        fill_tone(&mut pcm, 0, len, 0.025);
        fill_tone(&mut pcm, 0, SAMPLE_RATE * 14, 0.14);
        fill_tone(&mut pcm, SAMPLE_RATE * 14 + SAMPLE_RATE * 7 / 10, SAMPLE_RATE * 20, 0.14);

        let mut chunker = Chunker::default();
        let emitted = feed_all(&mut chunker, &pcm);
        assert_eq!(emitted.len(), 1);
        assert_eq!(emitted[0].reason, CutReason::Pause);
        assert!(emitted[0].end >= SAMPLE_RATE * 14 && emitted[0].end <= SAMPLE_RATE * 15);
    }

    #[test]
    fn continuous_speech_hits_30s_safety_valve_with_1s_overlap_and_handles_60s_cap() {
        let mut pcm = vec![0i16; CAP_SAMPLES as usize];
        fill_tone(&mut pcm, 0, CAP_SAMPLES, 0.12);
        fill_tone(
            &mut pcm,
            SAMPLE_RATE * 27 + SAMPLE_RATE / 2,
            SAMPLE_RATE * 27 + SAMPLE_RATE * 7 / 10,
            0.02,
        );

        let mut chunker = Chunker::default();
        let emitted = feed_all(&mut chunker, &pcm);
        assert!(emitted.len() >= 2);
        assert_eq!(emitted[0].reason, CutReason::Edge);
        assert!(!emitted[0].has_overlap);
        assert!(emitted[0].end >= SAMPLE_RATE * 27 && emitted[0].end <= SAMPLE_RATE * 28);
        assert_eq!(emitted[1].start, emitted[0].end - SAMPLE_RATE);
        assert!(emitted[1].has_overlap);
        assert_eq!(emitted[1].reason, CutReason::Edge);

        let done = chunker.finish(false);
        assert_eq!(done.kind, FinishKind::Streamed);
        assert!(done.has_tail);
        assert!(done.tail.has_overlap);
        assert_eq!(done.tail.reason, CutReason::Stop);
        assert!((59000..=60000).contains(&done.audio_ms));
    }

    #[test]
    fn capture_detects_muted_microphone_and_computes_level() {
        let zeros = vec![0i16; (SAMPLE_RATE * 2) as usize];
        let mut c = Chunker::default();
        let block = SAMPLE_RATE / 20;
        for b in 0..19 {
            let out = c.capture(&zeros, b * block, block);
            assert!(!out.muted);
            assert_eq!(out.rms, 0.0);
            assert_eq!(out.level, 0.0);
            assert!(!out.has_piece);
        }
        let muted_out = c.capture(&zeros, 19 * block, block);
        assert!(muted_out.muted);
        assert_eq!(c.total_samples(), 19 * block);

        let mut live = vec![0i16; (SAMPLE_RATE * 2) as usize];
        live[5] = 1;
        let mut c2 = Chunker::default();
        for b in 0..40 {
            let out = c2.capture(&live, b * block, block);
            assert!(!out.muted);
        }
        assert_eq!(c2.total_samples(), SAMPLE_RATE * 2);
    }

    #[test]
    fn offline_split_gives_no_empty_piece_and_pads_short_ones() {
        assert!(split_offline(&[], false).is_empty());

        let blip = vec![0.25f32; 1600];
        let padded = split_offline(&blip, false);
        assert_eq!(padded.len(), 1);
        assert_eq!(padded[0].piece.start, 0);
        assert_eq!(padded[0].piece.end, 1600);
        assert_eq!(padded[0].pcm.len(), MIN_PIECE_SAMPLES as usize);
        assert_eq!(padded[0].pcm[1599], 0.25);
        assert!(padded[0].pcm[blip.len()..].iter().all(|&x| x == 0.0));

        let enough = vec![0.25f32; MIN_PIECE_SAMPLES as usize];
        let got = split_offline(&enough, false);
        assert!(matches!(got[0].pcm, Cow::Borrowed(_)));
    }

    #[test]
    fn offline_split_keeps_short_audio_single_and_cuts_long_audio() {
        let short_pcm: Vec<f32> = (0..(SAMPLE_RATE * 25) as usize)
            .map(|i| ((2.0 * PI * 440.0 * (i as f64) / (SAMPLE_RATE as f64)).sin() * 0.1) as f32)
            .collect();
        let single = split_offline(&short_pcm, false);
        assert_eq!(single.len(), 1);
        assert_eq!(single[0].piece.reason, CutReason::Stop);
        assert!(!single[0].piece.has_overlap);
        assert_eq!(single[0].pcm.len(), short_pcm.len());
        assert!(matches!(single[0].pcm, Cow::Borrowed(_)));

        let mut long_pause = vec![0.0f32; (SAMPLE_RATE * 45) as usize];
        for i in 0..SAMPLE_RATE * 14 {
            long_pause[i as usize] =
                ((2.0 * PI * 440.0 * (i as f64) / (SAMPLE_RATE as f64)).sin() * 0.12) as f32;
        }
        for i in SAMPLE_RATE * 14 + SAMPLE_RATE * 6 / 10..SAMPLE_RATE * 29 {
            long_pause[i as usize] =
                ((2.0 * PI * 440.0 * (i as f64) / (SAMPLE_RATE as f64)).sin() * 0.12) as f32;
        }
        for i in SAMPLE_RATE * 29 + SAMPLE_RATE * 6 / 10..SAMPLE_RATE * 45 {
            long_pause[i as usize] =
                ((2.0 * PI * 440.0 * (i as f64) / (SAMPLE_RATE as f64)).sin() * 0.12) as f32;
        }
        let pause_pieces = split_offline(&long_pause, false);
        assert_eq!(pause_pieces.len(), 3);
        assert_eq!(pause_pieces[0].piece.reason, CutReason::Pause);
        assert_eq!(pause_pieces[1].piece.reason, CutReason::Pause);
        assert_eq!(pause_pieces[2].piece.reason, CutReason::Stop);
        assert!(pause_pieces.iter().all(|p| p.pcm.len() <= MAX_PIECE_SAMPLES as usize));

        let cont: Vec<f32> = (0..(SAMPLE_RATE * 40) as usize)
            .map(|i| ((2.0 * PI * 440.0 * (i as f64) / (SAMPLE_RATE as f64)).sin() * 0.12) as f32)
            .collect();
        let edge_pieces = split_offline(&cont, false);
        assert_eq!(edge_pieces.len(), 2);
        assert_eq!(edge_pieces[0].piece.reason, CutReason::Edge);
        assert!(!edge_pieces[0].piece.has_overlap);
        assert_eq!(edge_pieces[1].piece.reason, CutReason::Stop);
        assert!(edge_pieces[1].piece.has_overlap);
        assert_eq!(edge_pieces[1].piece.start, edge_pieces[0].piece.end - SAMPLE_RATE);

        let mut late_speech = vec![0.0f32; (SAMPLE_RATE * 36) as usize];
        for i in SAMPLE_RATE * 32..SAMPLE_RATE * 36 {
            late_speech[i as usize] =
                ((2.0 * PI * 440.0 * (i as f64) / (SAMPLE_RATE as f64)).sin() * 0.12) as f32;
        }
        let late_pieces = split_offline(&late_speech, true);
        assert_eq!(late_pieces.len(), 1);
        assert!(late_pieces[0].pcm.len() <= MAX_PIECE_SAMPLES as usize);

        let quiet_long = vec![0.0005f32; (SAMPLE_RATE * 40) as usize];
        let quiet_pieces = split_offline(&quiet_long, false);
        assert_eq!(quiet_pieces.len(), 2);
        assert!(quiet_pieces.iter().all(|p| p.pcm.len() <= MAX_PIECE_SAMPLES as usize));
        assert!(quiet_pieces[1].piece.has_overlap);
    }
}
