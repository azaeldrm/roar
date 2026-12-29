// Log-mel feature extraction ported faithfully from `core/engine/mel.{h,cpp}`:
// Stockham auto-sort mixed-radix real-input FFT (handles 512, 400, and arbitrary even n_fft)
// + sparse Slaney filterbank.

use std::f64::consts::PI;

use crate::error::{RoarError, RoarResult};
use crate::gguf::{GgmlType, GgufFile, GgufMeta};

const LOG_EPS: f64 = 1.0 / (1u32 << 24) as f64; // exact 2^-24
const NORM_EPS: f64 = 1.0e-05;
const WHISPER_FLOOR: f64 = 1.0e-10;
const MIN_FRAMES_PER_THREAD: usize = 256;

const SLANEY_FSP: f64 = 200.0 / 3.0;
const SLANEY_MIN_LOG_HZ: f64 = 1000.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MelNormalize {
    PerFeature,
    WhisperLogMel,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MelPad {
    Reflect,
    Zero,
}

#[derive(Debug, Clone)]
pub struct MelConfig {
    pub n_mels: usize,
    pub n_fft: usize,
    pub win_length: usize,
    pub hop_length: usize,
    pub pre_emphasis: f32,
    pub f_min: f32,
    pub f_max: f32,
    pub periodic_window: bool,
    pub normalize: MelNormalize,
    pub pad: MelPad,
    /// `[n_mels][n_fft / 2 + 1]` row-major; empty = computed (Slaney scale & norm).
    pub filterbank: Vec<f32>,
    /// `[win_length]`; empty = computed (Hann).
    pub window: Vec<f32>,
}

impl Default for MelConfig {
    fn default() -> Self {
        Self {
            n_mels: 80,
            n_fft: 512,
            win_length: 400,
            hop_length: 160,
            pre_emphasis: 0.0,
            f_min: 0.0,
            f_max: 8000.0,
            periodic_window: false,
            normalize: MelNormalize::PerFeature,
            pad: MelPad::Reflect,
            filterbank: Vec::new(),
            window: Vec::new(),
        }
    }
}

/// Row-major `[n_mels][n_frames]` log-mel spectrogram.
#[derive(Debug, Clone, Default)]
pub struct Mel {
    pub data: Vec<f32>,
    pub n_mels: usize,
    pub n_frames: usize,
}

#[inline]
fn slaney_hz_to_mel(hz: f64) -> f64 {
    let min_log_mel = SLANEY_MIN_LOG_HZ / SLANEY_FSP;
    let log_step = 6.4_f64.ln() / 27.0;
    if hz < SLANEY_MIN_LOG_HZ {
        hz / SLANEY_FSP
    } else {
        min_log_mel + (hz / SLANEY_MIN_LOG_HZ).ln() / log_step
    }
}

#[inline]
fn slaney_mel_to_hz(mel: f64) -> f64 {
    let min_log_mel = SLANEY_MIN_LOG_HZ / SLANEY_FSP;
    let log_step = 6.4_f64.ln() / 27.0;
    if mel < min_log_mel {
        mel * SLANEY_FSP
    } else {
        SLANEY_MIN_LOG_HZ * (log_step * (mel - min_log_mel)).exp()
    }
}

pub fn build_slaney_filterbank(
    sr: i32,
    n_fft: usize,
    n_mels: usize,
    f_min: f64,
    f_max: f64,
) -> Vec<f32> {
    let n_freq = n_fft / 2 + 1;
    let mut out = vec![0.0f32; n_mels * n_freq];

    let fft_hz: Vec<f64> = (0..n_freq)
        .map(|k| (sr as f64) * (k as f64) / (n_fft as f64))
        .collect();

    let mel_min = slaney_hz_to_mel(f_min);
    let mel_max = slaney_hz_to_mel(f_max);
    let mel_hz: Vec<f64> = (0..n_mels + 2)
        .map(|m| slaney_mel_to_hz(mel_min + (mel_max - mel_min) * (m as f64) / ((n_mels + 1) as f64)))
        .collect();

    let diff: Vec<f64> = (0..n_mels + 1)
        .map(|m| mel_hz[m + 1] - mel_hz[m])
        .collect();

    for m in 0..n_mels {
        let enorm = 2.0 / (mel_hz[m + 2] - mel_hz[m]);
        let row = &mut out[m * n_freq..(m + 1) * n_freq];
        for (k, slot) in row.iter_mut().enumerate() {
            let f = fft_hz[k];
            let up = (f - mel_hz[m]) / diff[m];
            let down = (mel_hz[m + 2] - f) / diff[m + 1];
            *slot = (up.min(down).max(0.0) * enorm) as f32;
        }
    }
    out
}

struct FftStage {
    radix: usize,
    sub_len: usize,
    groups: usize,
    tw_off: usize,
}

/// Iterative Stockham auto-sort mixed-radix FFT for half-size real-input transform.
struct RealFftPlan {
    half: usize, // M = n_fft / 2
    stages: Vec<FftStage>,
    tw_re: Vec<f64>,
    tw_im: Vec<f64>,
    unpack_re: Vec<f64>, // [half / 2 + 1]
    unpack_im: Vec<f64>,
}

impl RealFftPlan {
    fn new(n_fft: usize) -> Self {
        let half = n_fft / 2;
        let mut rem = half;
        let mut factors = Vec::new();
        while rem.is_multiple_of(4) {
            factors.push(4);
            rem /= 4;
        }
        while rem.is_multiple_of(5) {
            factors.push(5);
            rem /= 5;
        }
        while rem.is_multiple_of(3) {
            factors.push(3);
            rem /= 3;
        }
        while rem.is_multiple_of(2) {
            factors.push(2);
            rem /= 2;
        }
        let mut d = 7;
        while d * d <= rem {
            while rem.is_multiple_of(d) {
                factors.push(d);
                rem /= d;
            }
            d += 2;
        }
        if rem > 1 {
            factors.push(rem);
        }

        let mut stages = Vec::with_capacity(factors.len());
        let mut tw_re = Vec::new();
        let mut tw_im = Vec::new();
        let mut sub = 1;
        for r in factors {
            let tw_off = tw_re.len();
            let span = (sub * r) as f64;
            if sub > 1 {
                let count = sub * (r - 1);
                tw_re.resize(tw_off + count, 0.0);
                tw_im.resize(tw_off + count, 0.0);
                for l in 0..sub {
                    for m in 1..r {
                        let ang = -2.0 * PI * ((m * l) as f64) / span;
                        let idx = tw_off + l * (r - 1) + (m - 1);
                        tw_re[idx] = ang.cos();
                        tw_im[idx] = ang.sin();
                    }
                }
            }
            stages.push(FftStage {
                radix: r,
                sub_len: sub,
                groups: half / (sub * r),
                tw_off,
            });
            sub *= r;
        }

        let q = half / 2;
        let mut unpack_re = Vec::with_capacity(q + 1);
        let mut unpack_im = Vec::with_capacity(q + 1);
        for k in 0..=q {
            let ang = -2.0 * PI * (k as f64) / (n_fft as f64);
            unpack_re.push(ang.cos());
            unpack_im.push(ang.sin());
        }

        Self {
            half,
            stages,
            tw_re,
            tw_im,
            unpack_re,
            unpack_im,
        }
    }

    fn power(
        &self,
        x: &[f64],
        buf0_re: &mut [f64],
        buf0_im: &mut [f64],
        buf1_re: &mut [f64],
        buf1_im: &mut [f64],
        out_pwr: &mut [f64],
    ) {
        const COS_2PI_5: f64 = 0.309_016_994_374_947_45;
        const SIN_2PI_5: f64 = 0.951_056_516_295_153_5;
        const COS_4PI_5: f64 = -0.809_016_994_374_947_5;
        const SIN_4PI_5: f64 = 0.587_785_252_292_473_1;
        const SIN_PI_3: f64 = 0.866_025_403_784_438_6;

        let m = self.half;
        for k in 0..m {
            buf0_re[k] = x[2 * k];
            buf0_im[k] = x[2 * k + 1];
        }

        let mut in_re: &mut [f64] = buf0_re;
        let mut in_im: &mut [f64] = buf0_im;
        let mut out_re: &mut [f64] = buf1_re;
        let mut out_im: &mut [f64] = buf1_im;

        for st in &self.stages {
            let r = st.radix;
            let l_len = st.sub_len;
            let j_len = st.groups;
            let twr = &self.tw_re[st.tw_off..];
            let twi = &self.tw_im[st.tw_off..];

            match r {
                2 => {
                    for l in 0..l_len {
                        let (wr, wi) = if l_len > 1 { (twr[l], twi[l]) } else { (1.0, 0.0) };
                        let i0 = (l * 2) * j_len;
                        let i1 = i0 + j_len;
                        let o0 = l * j_len;
                        let o1 = (l_len + l) * j_len;
                        for j in 0..j_len {
                            let a_r = in_re[i0 + j];
                            let a_i = in_im[i0 + j];
                            let b_r = in_re[i1 + j];
                            let b_i = in_im[i1 + j];
                            let t_r = b_r * wr - b_i * wi;
                            let t_i = b_r * wi + b_i * wr;
                            out_re[o0 + j] = a_r + t_r;
                            out_im[o0 + j] = a_i + t_i;
                            out_re[o1 + j] = a_r - t_r;
                            out_im[o1 + j] = a_i - t_i;
                        }
                    }
                }
                4 => {
                    for l in 0..l_len {
                        let (w1r, w1i, w2r, w2i, w3r, w3i) = if l_len > 1 {
                            (
                                twr[l * 3],
                                twi[l * 3],
                                twr[l * 3 + 1],
                                twi[l * 3 + 1],
                                twr[l * 3 + 2],
                                twi[l * 3 + 2],
                            )
                        } else {
                            (1.0, 0.0, 1.0, 0.0, 1.0, 0.0)
                        };
                        let base = l * 4 * j_len;
                        let o0 = l * j_len;
                        let o1 = (l_len + l) * j_len;
                        let o2 = (2 * l_len + l) * j_len;
                        let o3 = (3 * l_len + l) * j_len;
                        for j in 0..j_len {
                            let x0r = in_re[base + j];
                            let x0i = in_im[base + j];
                            let a1r = in_re[base + j_len + j];
                            let a1i = in_im[base + j_len + j];
                            let a2r = in_re[base + 2 * j_len + j];
                            let a2i = in_im[base + 2 * j_len + j];
                            let a3r = in_re[base + 3 * j_len + j];
                            let a3i = in_im[base + 3 * j_len + j];
                            let x1r = a1r * w1r - a1i * w1i;
                            let x1i = a1r * w1i + a1i * w1r;
                            let x2r = a2r * w2r - a2i * w2i;
                            let x2i = a2r * w2i + a2i * w2r;
                            let x3r = a3r * w3r - a3i * w3i;
                            let x3i = a3r * w3i + a3i * w3r;

                            let t0r = x0r + x2r;
                            let t0i = x0i + x2i;
                            let t1r = x0r - x2r;
                            let t1i = x0i - x2i;
                            let t2r = x1r + x3r;
                            let t2i = x1i + x3i;
                            let t3r = x1r - x3r;
                            let t3i = x1i - x3i;

                            out_re[o0 + j] = t0r + t2r;
                            out_im[o0 + j] = t0i + t2i;
                            out_re[o1 + j] = t1r + t3i;
                            out_im[o1 + j] = t1i - t3r;
                            out_re[o2 + j] = t0r - t2r;
                            out_im[o2 + j] = t0i - t2i;
                            out_re[o3 + j] = t1r - t3i;
                            out_im[o3 + j] = t1i + t3r;
                        }
                    }
                }
                5 => {
                    for l in 0..l_len {
                        let base = l * 5 * j_len;
                        for j in 0..j_len {
                            let mut xr = [0.0f64; 5];
                            let mut xi = [0.0f64; 5];
                            xr[0] = in_re[base + j];
                            xi[0] = in_im[base + j];
                            for k in 1..5 {
                                let ar = in_re[base + k * j_len + j];
                                let ai = in_im[base + k * j_len + j];
                                if l_len > 1 {
                                    let wr = twr[l * 4 + (k - 1)];
                                    let wi = twi[l * 4 + (k - 1)];
                                    xr[k] = ar * wr - ai * wi;
                                    xi[k] = ar * wi + ai * wr;
                                } else {
                                    xr[k] = ar;
                                    xi[k] = ai;
                                }
                            }
                            let s1r = xr[1] + xr[4];
                            let s1i = xi[1] + xi[4];
                            let s2r = xr[2] + xr[3];
                            let s2i = xi[2] + xi[3];
                            let d1r = xr[1] - xr[4];
                            let d1i = xi[1] - xi[4];
                            let d2r = xr[2] - xr[3];
                            let d2i = xi[2] - xi[3];

                            let a1r = xr[0] + COS_2PI_5 * s1r + COS_4PI_5 * s2r;
                            let a1i = xi[0] + COS_2PI_5 * s1i + COS_4PI_5 * s2i;
                            let b1r = SIN_2PI_5 * d1r + SIN_4PI_5 * d2r;
                            let b1i = SIN_2PI_5 * d1i + SIN_4PI_5 * d2i;

                            let a2r = xr[0] + COS_4PI_5 * s1r + COS_2PI_5 * s2r;
                            let a2i = xi[0] + COS_4PI_5 * s1i + COS_2PI_5 * s2i;
                            let b2r = SIN_4PI_5 * d1r - SIN_2PI_5 * d2r;
                            let b2i = SIN_4PI_5 * d1i - SIN_2PI_5 * d2i;

                            out_re[l * j_len + j] = xr[0] + s1r + s2r;
                            out_im[l * j_len + j] = xi[0] + s1i + s2i;
                            out_re[(l_len + l) * j_len + j] = a1r + b1i;
                            out_im[(l_len + l) * j_len + j] = a1i - b1r;
                            out_re[(2 * l_len + l) * j_len + j] = a2r + b2i;
                            out_im[(2 * l_len + l) * j_len + j] = a2i - b2r;
                            out_re[(3 * l_len + l) * j_len + j] = a2r - b2i;
                            out_im[(3 * l_len + l) * j_len + j] = a2i + b2r;
                            out_re[(4 * l_len + l) * j_len + j] = a1r - b1i;
                            out_im[(4 * l_len + l) * j_len + j] = a1i + b1r;
                        }
                    }
                }
                3 => {
                    for l in 0..l_len {
                        let base = l * 3 * j_len;
                        for j in 0..j_len {
                            let x0r = in_re[base + j];
                            let x0i = in_im[base + j];
                            let mut x1r = in_re[base + j_len + j];
                            let mut x1i = in_im[base + j_len + j];
                            let mut x2r = in_re[base + 2 * j_len + j];
                            let mut x2i = in_im[base + 2 * j_len + j];
                            if l_len > 1 {
                                let w1r = twr[l * 2];
                                let w1i = twi[l * 2];
                                let w2r = twr[l * 2 + 1];
                                let w2i = twi[l * 2 + 1];
                                let t1r = x1r * w1r - x1i * w1i;
                                let t1i = x1r * w1i + x1i * w1r;
                                let t2r = x2r * w2r - x2i * w2i;
                                let t2i = x2r * w2i + x2i * w2r;
                                x1r = t1r;
                                x1i = t1i;
                                x2r = t2r;
                                x2i = t2i;
                            }
                            let sr = x1r + x2r;
                            let si = x1i + x2i;
                            let dr = SIN_PI_3 * (x1r - x2r);
                            let di = SIN_PI_3 * (x1i - x2i);
                            let ar = x0r - 0.5 * sr;
                            let ai = x0i - 0.5 * si;

                            out_re[l * j_len + j] = x0r + sr;
                            out_im[l * j_len + j] = x0i + si;
                            out_re[(l_len + l) * j_len + j] = ar + di;
                            out_im[(l_len + l) * j_len + j] = ai - dr;
                            out_re[(2 * l_len + l) * j_len + j] = ar - di;
                            out_im[(2 * l_len + l) * j_len + j] = ai + dr;
                        }
                    }
                }
                _ => {
                    for l in 0..l_len {
                        let base = l * r * j_len;
                        for j in 0..j_len {
                            for q in 0..r {
                                let mut sum_r = in_re[base + j];
                                let mut sum_i = in_im[base + j];
                                for k in 1..r {
                                    let mut ar = in_re[base + k * j_len + j];
                                    let mut ai = in_im[base + k * j_len + j];
                                    if l_len > 1 {
                                        let wr = twr[l * (r - 1) + (k - 1)];
                                        let wi = twi[l * (r - 1) + (k - 1)];
                                        let tr = ar * wr - ai * wi;
                                        let ti = ar * wi + ai * wr;
                                        ar = tr;
                                        ai = ti;
                                    }
                                    let ang = -2.0 * PI * ((k * q) as f64) / (r as f64);
                                    let cr = ang.cos();
                                    let ci = ang.sin();
                                    sum_r += ar * cr - ai * ci;
                                    sum_i += ar * ci + ai * cr;
                                }
                                out_re[(q * l_len + l) * j_len + j] = sum_r;
                                out_im[(q * l_len + l) * j_len + j] = sum_i;
                            }
                        }
                    }
                }
            }

            std::mem::swap(&mut in_re, &mut out_re);
            std::mem::swap(&mut in_im, &mut out_im);
        }

        // Unpack real-input spectrum power |X[0..M]|^2 from Z[0..M-1].
        let z0r = in_re[0];
        let z0i = in_im[0];
        let dc = z0r + z0i;
        let nyq = z0r - z0i;
        out_pwr[0] = dc * dc;
        out_pwr[m] = nyq * nyq;

        let half_m = m / 2;
        let limit = if m.is_multiple_of(2) { half_m - 1 } else { half_m };
        for k in 1..=limit {
            let ar = in_re[k];
            let ai = in_im[k];
            let br = in_re[m - k];
            let bi = in_im[m - k];
            let er = 0.5 * (ar + br);
            let ei = 0.5 * (ai - bi);
            let or_ = 0.5 * (ai + bi);
            let oi = -0.5 * (ar - br);
            let wr = self.unpack_re[k];
            let wi = self.unpack_im[k];
            let tr = wr * or_ - wi * oi;
            let ti = wr * oi + wi * or_;
            let xr = er + tr;
            let xi = ei + ti;
            let yr = er - tr;
            let yi = ei - ti;
            out_pwr[k] = xr * xr + xi * xi;
            out_pwr[m - k] = yr * yr + yi * yi;
        }
        if m.is_multiple_of(2) {
            let mr = in_re[half_m];
            let mi = in_im[half_m];
            out_pwr[half_m] = mr * mr + mi * mi;
        }
    }
}

#[derive(Clone, Copy)]
struct SparseRow {
    lo: usize,
    len: usize,
    off: usize,
}

struct MelTables {
    n_freq: usize,
    window: Vec<f64>,
    fb_rows: Vec<SparseRow>,
    fb_weights: Vec<f64>,
    fft: RealFftPlan,
}

impl MelTables {
    fn new(cfg: &MelConfig) -> RoarResult<Self> {
        if cfg.n_fft < 2
            || !cfg.n_fft.is_multiple_of(2)
            || cfg.win_length == 0
            || cfg.win_length > cfg.n_fft
            || cfg.hop_length == 0
            || cfg.n_mels == 0
        {
            return Err(RoarError::invalid_arg("mel: invalid config"));
        }

        let n_freq = cfg.n_fft / 2 + 1;
        let mut window = vec![0.0f64; cfg.n_fft];
        let pad_left = (cfg.n_fft - cfg.win_length) / 2;
        if !cfg.window.is_empty() {
            if cfg.window.len() != cfg.win_length {
                return Err(RoarError::invalid_arg("mel: window length mismatch"));
            }
            for i in 0..cfg.win_length {
                window[pad_left + i] = f64::from(cfg.window[i]);
            }
        } else {
            let denom = if cfg.periodic_window {
                cfg.win_length as f64
            } else {
                cfg.win_length.saturating_sub(1).max(1) as f64
            };
            for i in 0..cfg.win_length {
                window[pad_left + i] = 0.5 - 0.5 * (2.0 * PI * (i as f64) / denom).cos();
            }
        }

        let computed_fb;
        let fb_src: &[f32] = if cfg.filterbank.is_empty() {
            let sr = (2.0 * f64::from(cfg.f_max)).round() as i32;
            computed_fb = build_slaney_filterbank(
                if sr > 0 { sr } else { 16000 },
                cfg.n_fft,
                cfg.n_mels,
                f64::from(cfg.f_min),
                f64::from(cfg.f_max),
            );
            &computed_fb
        } else {
            if cfg.filterbank.len() != cfg.n_mels * n_freq {
                return Err(RoarError::invalid_arg("mel: filterbank size mismatch"));
            }
            &cfg.filterbank
        };

        let mut fb_rows = vec![SparseRow { lo: 0, len: 0, off: 0 }; cfg.n_mels];
        let mut fb_weights = Vec::new();
        for m in 0..cfg.n_mels {
            let row = &fb_src[m * n_freq..(m + 1) * n_freq];
            let mut lo = n_freq;
            let mut hi = 0usize;
            for (k, &v) in row.iter().enumerate() {
                if v != 0.0 {
                    if k < lo {
                        lo = k;
                    }
                    hi = k + 1;
                }
            }
            if lo < hi {
                let off = fb_weights.len();
                let len = hi - lo;
                fb_weights.reserve(len);
                for &v in &row[lo..hi] {
                    fb_weights.push(f64::from(v));
                }
                fb_rows[m] = SparseRow { lo, len, off };
            }
        }

        Ok(Self {
            n_freq,
            window,
            fb_rows,
            fb_weights,
            fft: RealFftPlan::new(cfg.n_fft),
        })
    }
}

pub fn read_mel_config(file: &GgufFile) -> RoarResult<MelConfig> {
    if file.has_kv("stt.frontend.type") && file.kv_str("stt.frontend.type")? != "mel" {
        return Err(RoarError::bad_file("mel: unsupported frontend type"));
    }
    if file.has_kv("stt.frontend.sample_rate") && file.kv_i32("stt.frontend.sample_rate")? != 16000
    {
        return Err(RoarError::bad_file("mel: unsupported sample rate"));
    }

    let n_mels_i = file.kv_i32("stt.frontend.num_mels")?;
    let n_fft_i = file.kv_i32("stt.frontend.n_fft")?;
    let win_len_i = file.kv_i32("stt.frontend.win_length")?;
    let hop_len_i = file.kv_i32("stt.frontend.hop_length")?;
    let pre_emphasis = if file.has_kv("stt.frontend.pre_emphasis") {
        file.kv_f32("stt.frontend.pre_emphasis")?
    } else {
        0.0
    };
    let f_min = if file.has_kv("stt.frontend.f_min") {
        file.kv_f32("stt.frontend.f_min")?
    } else {
        0.0
    };
    let f_max = if file.has_kv("stt.frontend.f_max") {
        file.kv_f32("stt.frontend.f_max")?
    } else {
        8000.0
    };

    if n_mels_i <= 0
        || n_fft_i < 2
        || (n_fft_i & 1) != 0
        || win_len_i <= 0
        || win_len_i > n_fft_i
        || hop_len_i <= 0
        || !f_max.is_finite()
        || !f_min.is_finite()
        || f_max <= f_min
    {
        return Err(RoarError::bad_file("mel: invalid frontend parameters"));
    }
    let n_mels = n_mels_i as usize;
    let n_fft = n_fft_i as usize;
    let win_length = win_len_i as usize;
    let hop_length = hop_len_i as usize;

    if file.has_kv("stt.frontend.center") && !file.kv_bool("stt.frontend.center")? {
        return Err(RoarError::bad_file(
            "mel: non-centered STFT not supported",
        ));
    }
    if file.has_kv("stt.frontend.mel_norm") && file.kv_str("stt.frontend.mel_norm")? != "slaney" {
        return Err(RoarError::bad_file("mel: unsupported mel norm"));
    }

    let periodic_window = match if file.has_kv("stt.frontend.window") {
        file.kv_str("stt.frontend.window")?
    } else {
        "hann"
    } {
        "hann" | "hann_symmetric" => false,
        "hann_periodic" => true,
        _ => return Err(RoarError::bad_file("mel: unsupported window type")),
    };

    let normalize = match if file.has_kv("stt.frontend.normalize") {
        file.kv_str("stt.frontend.normalize")?
    } else {
        "per_feature"
    } {
        "per_feature" => MelNormalize::PerFeature,
        "whisper_logmel" | "per_utterance" => MelNormalize::WhisperLogMel,
        _ => return Err(RoarError::bad_file("mel: unsupported normalize mode")),
    };

    let pad = match if file.has_kv("stt.frontend.pad_mode") {
        file.kv_str("stt.frontend.pad_mode")?
    } else {
        "reflect"
    } {
        "reflect" => MelPad::Reflect,
        "constant" | "zero" => MelPad::Zero,
        _ => return Err(RoarError::bad_file("mel: unsupported pad mode")),
    };

    let mut filterbank = Vec::new();
    if let Some(info) = file.tensor_info("frontend.mel_filterbank") {
        if info.dtype != GgmlType::F32 {
            return Err(RoarError::bad_file("mel: expected f32 filterbank tensor"));
        }
        filterbank = file.tensor_f32("frontend.mel_filterbank")?;
        let expected = n_mels * (n_fft / 2 + 1);
        if filterbank.len() != expected {
            return Err(RoarError::bad_file("mel: bad filterbank shape"));
        }
    }

    let mut window = Vec::new();
    if let Some(info) = file.tensor_info("frontend.window") {
        if info.dtype != GgmlType::F32 {
            return Err(RoarError::bad_file("mel: expected f32 window tensor"));
        }
        window = file.tensor_f32("frontend.window")?;
        if window.len() != win_length {
            return Err(RoarError::bad_file("mel: bad window shape"));
        }
    }

    Ok(MelConfig {
        n_mels,
        n_fft,
        win_length,
        hop_length,
        pre_emphasis,
        f_min,
        f_max,
        periodic_window,
        normalize,
        pad,
        filterbank,
        window,
    })
}

pub struct MelFrontend {
    config: MelConfig,
    tables: MelTables,
}

impl MelFrontend {
    pub fn new(config: MelConfig) -> RoarResult<Self> {
        let tables = MelTables::new(&config)?;
        Ok(Self { config, tables })
    }

    pub fn config(&self) -> &MelConfig {
        &self.config
    }

    /// Number of frames `count` samples yield, before any trailing padding frame is dropped.
    pub fn frames_for(&self, count: usize) -> usize {
        if self.config.hop_length == 0 {
            return 0;
        }
        count / self.config.hop_length + 1
    }

    pub fn compute(&self, samples: &[f32], threads: usize) -> RoarResult<Mel> {
        let mut out = Mel::default();
        self.compute_into(samples, threads, &mut out)?;
        Ok(out)
    }

    pub fn compute_into(&self, samples: &[f32], threads: usize, out: &mut Mel) -> RoarResult<()> {
        let count = samples.len();
        let n_fft = self.config.n_fft;
        let half = n_fft / 2;
        let n_freq = self.tables.n_freq;
        let hop = self.config.hop_length;
        let n_mels = self.config.n_mels;
        let pad = n_fft / 2;
        let raw_frames = self.frames_for(count);

        let reflect = self.config.pad == MelPad::Reflect;
        let whisper = self.config.normalize == MelNormalize::WhisperLogMel;
        let mask_last = !whisper && !reflect;
        let n_frames = if whisper { raw_frames.saturating_sub(1) } else { raw_frames };
        let n_norm = if mask_last { raw_frames.saturating_sub(1) } else { raw_frames };

        if raw_frames < 2
            || n_frames < 1
            || (!whisper && n_norm < 2)
            || (reflect && count < pad + 1)
            || count == 0
        {
            return Err(RoarError::invalid_arg("mel: too few samples"));
        }

        let total = n_mels * n_frames;
        out.data.resize(total, 0.0);
        out.n_mels = n_mels;
        out.n_frames = n_frames;

        let pre_alpha = f64::from(self.config.pre_emphasis);
        let has_pre = self.config.pre_emphasis != 0.0;
        let win = &self.tables.window;
        let fb_rows = &self.tables.fb_rows;
        let fb_w = &self.tables.fb_weights;
        let fft = &self.tables.fft;

        let mut n_workers = if threads == 0 {
            std::thread::available_parallelism()
                .map(|n| n.get().min(8))
                .unwrap_or(1)
        } else {
            threads
        };
        let max_useful = (n_frames / MIN_FRAMES_PER_THREAD).max(1);
        n_workers = n_workers.min(max_useful).min(n_frames).max(1);

        let process_range = |t_begin: usize, t_end: usize, dst_cols: &mut [f32]| {
            // dst_cols covers frames [t_begin..t_end], stored row-major with stride (t_end - t_begin)
            // when split across threads, or stride n_frames when single-threaded.
            let stride = t_end - t_begin;
            let mut frame = vec![0.0f64; n_fft];
            let mut b0r = vec![0.0f64; half];
            let mut b0i = vec![0.0f64; half];
            let mut b1r = vec![0.0f64; half];
            let mut b1i = vec![0.0f64; half];
            let mut pwr = vec![0.0f64; n_freq];

            let n_s = count as isize;
            let emph_at = |idx: isize| -> f64 {
                let cur = f64::from(samples[idx as usize]);
                if !has_pre || idx == 0 {
                    cur
                } else {
                    cur - pre_alpha * f64::from(samples[(idx - 1) as usize])
                }
            };

            for t in t_begin..t_end {
                let col = t - t_begin;
                if mask_last && t >= n_norm {
                    for m in 0..n_mels {
                        dst_cols[m * stride + col] = 0.0;
                    }
                    continue;
                }

                let base = (t as isize) * (hop as isize) - (pad as isize);
                if base > 0 && base + (n_fft as isize) <= n_s {
                    let b = base as usize;
                    if has_pre {
                        for i in 0..n_fft {
                            let idx = b + i;
                            let s = f64::from(samples[idx])
                                - pre_alpha * f64::from(samples[idx - 1]);
                            frame[i] = s * win[i];
                        }
                    } else {
                        for i in 0..n_fft {
                            frame[i] = f64::from(samples[b + i]) * win[i];
                        }
                    }
                } else {
                    for i in 0..n_fft {
                        let idx = base + (i as isize);
                        let s = if idx >= 0 && idx < n_s {
                            emph_at(idx)
                        } else if reflect {
                            if idx < 0 {
                                emph_at(-idx)
                            } else {
                                emph_at(2 * (n_s - 1) - idx)
                            }
                        } else {
                            0.0
                        };
                        frame[i] = s * win[i];
                    }
                }

                fft.power(&frame, &mut b0r, &mut b0i, &mut b1r, &mut b1i, &mut pwr);

                for (m, sr) in fb_rows.iter().enumerate() {
                    let w = &fb_w[sr.off..sr.off + sr.len];
                    let p = &pwr[sr.lo..sr.lo + sr.len];
                    let mut sum = 0.0f64;
                    for k in 0..sr.len {
                        sum += w[k] * p[k];
                    }
                    let val = if whisper {
                        sum.max(WHISPER_FLOOR).log10() as f32
                    } else {
                        (sum + LOG_EPS).ln() as f32
                    };
                    dst_cols[m * stride + col] = val;
                }
            }
        };

        if n_workers <= 1 {
            process_range(0, n_frames, &mut out.data);
        } else {
            let chunk = n_frames.div_ceil(n_workers);
            let mut ranges = Vec::with_capacity(n_workers);
            let mut start = 0;
            while start < n_frames {
                let end = n_frames.min(start + chunk);
                ranges.push((start, end));
                start = end;
            }
            let mut work: Vec<((usize, usize), Vec<f32>)> = ranges
                .into_iter()
                .map(|(b, e)| ((b, e), vec![0.0f32; n_mels * (e - b)]))
                .collect();

            crate::raw_thread::scoped_for_each(&mut work, |((b, e), buf)| {
                process_range(*b, *e, buf);
            });

            for ((b, e), buf) in work {
                let stride = e - b;
                for m in 0..n_mels {
                    let src = &buf[m * stride..(m + 1) * stride];
                    let dst = &mut out.data[m * n_frames + b..m * n_frames + e];
                    dst.copy_from_slice(src);
                }
            }
        }

        if whisper {
            let mut max_val = f64::NEG_INFINITY;
            for &v in &out.data {
                let vd = f64::from(v);
                if vd > max_val {
                    max_val = vd;
                }
            }
            let floor_val = max_val - 8.0;
            for slot in &mut out.data {
                let v = f64::from(*slot).max(floor_val);
                *slot = ((v + 4.0) / 4.0) as f32;
            }
        } else {
            for m in 0..n_mels {
                let row = &mut out.data[m * n_frames..(m + 1) * n_frames];
                let mut sum = 0.0f64;
                for &v in &row[..n_norm] {
                    sum += f64::from(v);
                }
                let mean = sum / (n_norm as f64);
                let mut sumsq = 0.0f64;
                for &v in &row[..n_norm] {
                    let d = f64::from(v) - mean;
                    sumsq += d * d;
                }
                let var = sumsq / ((n_norm - 1) as f64);
                let inv = 1.0 / (var.sqrt() + NORM_EPS);
                for slot in &mut row[..n_norm] {
                    *slot = ((f64::from(*slot) - mean) * inv) as f32;
                }
                if mask_last {
                    row[n_norm] = 0.0;
                }
            }
        }

        Ok(())
    }
}

/// NeMo counts `floor(count / hop)` frames and ignores the last centre-padded one. Drops it in place.
pub fn drop_padding_frame(mel: &mut Mel, count: usize, hop_length: usize) {
    if hop_length == 0 || mel.n_mels == 0 || mel.n_frames == 0 {
        return;
    }
    let valid = count / hop_length;
    if valid >= mel.n_frames {
        return;
    }
    let old_stride = mel.n_frames;
    for m in 1..mel.n_mels {
        mel.data.copy_within(m * old_stride..m * old_stride + valid, m * valid);
    }
    mel.data.truncate(mel.n_mels * valid);
    mel.n_frames = valid;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::wav::read_wav_all;
    use std::path::Path;

    fn naive_real_power(x: &[f64]) -> Vec<f64> {
        let n = x.len();
        let n_freq = n / 2 + 1;
        let mut out = vec![0.0f64; n_freq];
        for k in 0..n_freq {
            let mut re = 0.0f64;
            let mut im = 0.0f64;
            for (t, &xt) in x.iter().enumerate() {
                let ang = -2.0 * PI * ((k * t) as f64) / (n as f64);
                re += xt * ang.cos();
                im += xt * ang.sin();
            }
            out[k] = re * re + im * im;
        }
        out
    }

    #[test]
    fn fft_matches_naive_dft_for_512_400_and_non_power_of_two() {
        for n_fft in [512usize, 400, 320, 256, 200, 120, 62] {
            let plan = RealFftPlan::new(n_fft);
            let half = n_fft / 2;
            let x: Vec<f64> = (0..n_fft)
                .map(|i| {
                    let t = i as f64;
                    (0.13 * t).sin() + 0.7 * (0.41 * t + 0.3).cos() - 0.25 * (0.07 * t).sin()
                })
                .collect();
            let mut b0r = vec![0.0; half];
            let mut b0i = vec![0.0; half];
            let mut b1r = vec![0.0; half];
            let mut b1i = vec![0.0; half];
            let mut pwr = vec![0.0; n_fft / 2 + 1];
            plan.power(&x, &mut b0r, &mut b0i, &mut b1r, &mut b1i, &mut pwr);
            let expected = naive_real_power(&x);
            for (k, (&got, &exp)) in pwr.iter().zip(expected.iter()).enumerate() {
                let rel = (got - exp).abs() / exp.max(1.0);
                assert!(
                    rel < 1e-10,
                    "n_fft={n_fft} k={k} got={got} exp={exp} rel={rel}"
                );
            }
        }
    }

    #[test]
    fn slaney_filterbank_properties() {
        let fb = build_slaney_filterbank(16000, 512, 80, 0.0, 8000.0);
        let n_freq = 257;
        assert_eq!(fb.len(), 80 * n_freq);
        for m in 0..80 {
            let row = &fb[m * n_freq..(m + 1) * n_freq];
            let sum: f32 = row.iter().sum();
            assert!(sum > 0.0, "empty mel row {m}");
            assert!(row.iter().all(|&v| v >= 0.0 && v.is_finite()));
        }
    }

    #[test]
    fn mel_cohere_and_whisper_synthetic_and_multithread_parity() {
        let sr = 16000usize;
        let samples: Vec<f32> = (0..sr * 3)
            .map(|i| {
                let t = (i as f64) / (sr as f64);
                (0.25 * (2.0 * PI * 440.0 * t).sin() + 0.1 * (2.0 * PI * 1000.0 * t).sin()) as f32
            })
            .collect();

        // NeMo/Cohere config
        let cfg = MelConfig {
            n_mels: 128,
            n_fft: 512,
            win_length: 400,
            hop_length: 160,
            pre_emphasis: 0.97,
            f_min: 0.0,
            f_max: 8000.0,
            periodic_window: false,
            normalize: MelNormalize::PerFeature,
            pad: MelPad::Reflect,
            filterbank: Vec::new(),
            window: Vec::new(),
        };
        let fe = MelFrontend::new(cfg).unwrap();
        let mel_1 = fe.compute(&samples, 1).unwrap();
        let mel_4 = fe.compute(&samples, 4).unwrap();
        assert_eq!(mel_1.n_mels, 128);
        assert_eq!(mel_1.n_frames, 301);
        assert_eq!(mel_1.data.len(), 128 * 301);
        assert_eq!(mel_1.data, mel_4.data);
        assert!(mel_1.data.iter().all(|v| v.is_finite()));

        // drop_padding_frame
        let mut dropped = mel_1.clone();
        drop_padding_frame(&mut dropped, samples.len(), 160);
        assert_eq!(dropped.n_frames, 300);
        for m in 0..128 {
            assert_eq!(
                &dropped.data[m * 300..(m + 1) * 300],
                &mel_1.data[m * 301..m * 301 + 300]
            );
        }

        // Whisper config (n_fft = 400)
        let wcfg = MelConfig {
            n_mels: 80,
            n_fft: 400,
            win_length: 400,
            hop_length: 160,
            pre_emphasis: 0.0,
            f_min: 0.0,
            f_max: 8000.0,
            periodic_window: true,
            normalize: MelNormalize::WhisperLogMel,
            pad: MelPad::Reflect,
            filterbank: Vec::new(),
            window: Vec::new(),
        };
        let wfe = MelFrontend::new(wcfg).unwrap();
        let wmel = wfe.compute(&samples, 2).unwrap();
        assert_eq!(wmel.n_mels, 80);
        assert_eq!(wmel.n_frames, 300);
        assert!(wmel.data.iter().all(|v| v.is_finite()));
        let max_v = wmel.data.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let min_v = wmel.data.iter().copied().fold(f32::INFINITY, f32::min);
        assert!(max_v - min_v <= 2.0001, "whisper dynamic range exceeded: [{min_v}, {max_v}]");
    }

    fn find_local_fixture(rel: &str) -> Option<std::path::PathBuf> {
        let mut dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        loop {
            let candidate = dir.join(".local").join(rel);
            if candidate.exists() {
                return Some(candidate);
            }
            dir = dir.parent()?;
        }
    }

    #[test]
    fn mel_real_cohere_nano_gguf_and_speech30_wav() {
        let Some(model_path) =
            find_local_fixture("missions/roar-v02/hf-mirror/roar-models/cohere-transcribe-2.0-nano-Q8_0.gguf")
        else {
            return;
        };
        let gguf = GgufFile::open(&model_path).unwrap();
        let cfg = read_mel_config(&gguf).unwrap();
        let fe = MelFrontend::new(cfg).unwrap();

        let sine: Vec<f32> = (0..16000)
            .map(|i| (0.25 * (2.0 * PI * 440.0 * (i as f64) / 16000.0).sin()) as f32)
            .collect();
        let m_sine = fe.compute(&sine, 1).unwrap();
        assert_eq!(m_sine.n_mels, fe.config().n_mels);
        assert_eq!(m_sine.n_frames, 101);
        assert!(m_sine.data.iter().all(|v| v.is_finite()));

        if let Some(wav_path) =
            find_local_fixture("missions/roar-nemotron-streaming/clips/speech30.wav")
        {
            let wav_bytes = std::fs::read(&wav_path).unwrap();
            let samples = read_wav_all(&wav_bytes).unwrap();
            let mut mel = fe.compute(&samples, 0).unwrap();
            assert_eq!(mel.n_mels, fe.config().n_mels);
            assert!(mel.n_frames > 100);
            assert!(mel.data.iter().all(|v| v.is_finite()));
            let before = mel.n_frames;
            drop_padding_frame(&mut mel, samples.len(), fe.config().hop_length);
            assert_eq!(mel.n_frames, samples.len() / fe.config().hop_length);
            assert!(mel.n_frames <= before);
        }
    }
}
