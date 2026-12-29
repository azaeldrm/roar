//! Long-form pause segmentation for Parakeet checkpoints with a VAD head.
//! Faithful port of `parakeet/longform.cpp`.

use roar_core::RoarResult;

use super::weights::HParams;

const PAUSE_EPSILON: f64 = 1e-6;

#[derive(Debug, Clone, Copy)]
pub struct LongformParams {
    pub sample_rate: usize,
    pub frame_seconds: f64,
    pub speech_threshold: f32,
    pub min_speech_seconds: f64,
    pub min_gap_seconds: f64,
    pub max_segment_seconds: f64,
    pub min_segment_seconds: f64,
    pub min_pause_seconds: f64,
    pub scan_block_seconds: f64,
    pub boundary_window_secs: f64,
    pub min_tail_seconds: f64,
    pub min_feature_samples: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Segment {
    pub start: usize,
    pub n_samples: usize,
}

/// Recover the decimal literal from a float32 GGUF constant (e.g. `0.1f32 -> 0.1f64`),
/// matching `as_decimal` in `parakeet/model.cpp`.
fn as_decimal(f: f32) -> f64 {
    format!("{f:.6}").parse::<f64>().unwrap_or(f64::from(f))
}

impl LongformParams {
    pub fn from_hparams(hp: &HParams) -> Self {
        Self {
            sample_rate: hp.fe_sample_rate,
            frame_seconds: (hp.fe_hop_length as f64) / (hp.fe_sample_rate as f64)
                * (hp.enc_subsampling_factor as f64),
            speech_threshold: hp.vad_speech_threshold,
            min_speech_seconds: as_decimal(hp.vad_min_speech_seconds),
            min_gap_seconds: as_decimal(hp.vad_min_gap_seconds),
            max_segment_seconds: as_decimal(hp.seg_max_segment_seconds),
            min_segment_seconds: as_decimal(hp.seg_min_segment_seconds),
            min_pause_seconds: as_decimal(hp.seg_min_pause_seconds),
            scan_block_seconds: as_decimal(hp.seg_scan_block_seconds),
            boundary_window_secs: 0.1,
            min_tail_seconds: 0.5,
            min_feature_samples: 320,
        }
    }
}

#[inline]
pub fn round_half_even(x: f64) -> i64 {
    x.round_ties_even() as i64
}

#[inline]
fn samples_for(seconds: f64, rate: usize) -> usize {
    round_half_even(seconds * rate as f64).max(0) as usize
}

pub fn fits_one_segment(n_samples: usize, p: &LongformParams) -> bool {
    n_samples <= samples_for(p.max_segment_seconds, p.sample_rate)
}

pub fn speech_regions(probs: &[f32], p: &LongformParams) -> Vec<(f64, f64)> {
    let n = probs.len();
    let mut regions: Vec<(f64, f64)> = Vec::new();
    let mut run_start: Option<usize> = None;
    for i in 0..=n {
        let speaking = i < n && probs[i] >= p.speech_threshold;
        if speaking && run_start.is_none() {
            run_start = Some(i);
        } else if !speaking
            && let Some(rs) = run_start.take()
        {
            let start = rs as f64 * p.frame_seconds;
            let end = i as f64 * p.frame_seconds;
            if let Some(last) = regions.last_mut()
                && start - last.1 < p.min_gap_seconds
            {
                last.1 = end;
            } else {
                regions.push((start, end));
            }
        }
    }
    regions
        .into_iter()
        .filter(|&(s, e)| e - s >= p.min_speech_seconds)
        .collect()
}

pub fn pauses_from_speech(
    mut speech: Vec<(f64, f64)>,
    duration: f64,
    p: &LongformParams,
) -> Vec<(f64, f64)> {
    let least = p.min_pause_seconds - PAUSE_EPSILON;
    speech.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
    let mut pauses = Vec::new();
    let mut previous = 0.0f64;
    for (s, e) in speech {
        if s - previous >= least {
            pauses.push((previous, s));
        }
        previous = previous.max(e);
    }
    if duration - previous >= least {
        pauses.push((previous, duration));
    }
    pauses
}

pub fn next_cut(pauses: &[(f64, f64)], p: &LongformParams) -> f64 {
    let mut last: Option<(f64, f64)> = None;
    for &r in pauses {
        if r.0 >= p.min_segment_seconds && r.1 <= p.max_segment_seconds {
            last = Some(r);
        }
    }
    if last.is_none() {
        for &r in pauses {
            let mid = (r.0 + r.1) / 2.0;
            if p.min_segment_seconds <= mid && mid <= p.max_segment_seconds {
                last = Some(r);
            }
        }
    }
    match last {
        Some(r) => (r.0 + r.1) / 2.0,
        None => p.max_segment_seconds,
    }
}

pub fn scan_block_sizes(n_samples: usize, p: &LongformParams) -> Vec<usize> {
    let max_frames = samples_for(p.scan_block_seconds, p.sample_rate);
    let window_frames = samples_for(p.boundary_window_secs, p.sample_rate).max(4);
    let min_tail_frames = window_frames.max(samples_for(p.min_tail_seconds, p.sample_rate));
    let mut sizes = Vec::new();
    let mut emitted = 0usize;
    while emitted < n_samples {
        let remaining = n_samples - emitted;
        let boundary = if remaining <= max_frames {
            remaining
        } else {
            max_frames.min(remaining.saturating_sub(min_tail_frames))
        };
        let boundary = boundary.max(1);
        sizes.push(boundary);
        emitted += boundary;
    }
    sizes
}

fn has_speech(regions: &[(f64, f64)], seconds: f64) -> bool {
    regions.iter().any(|&(s, e)| e > 0.0 && s < seconds)
}

pub fn pause_segments<F>(
    n_samples: usize,
    p: &LongformParams,
    mut speech_fn: F,
) -> RoarResult<Vec<Segment>>
where
    F: FnMut(usize, usize) -> RoarResult<Vec<(f64, f64)>>,
{
    if n_samples == 0 {
        return Ok(Vec::new());
    }
    if fits_one_segment(n_samples, p) {
        return Ok(vec![Segment {
            start: 0,
            n_samples,
        }]);
    }
    let rate = p.sample_rate as f64;
    let cap_samples = samples_for(p.max_segment_seconds, p.sample_rate);

    let mut out = Vec::new();
    let mut regions: Vec<(f64, f64)> = Vec::new();
    let mut consumed = 0usize;
    let mut carry_len = 0usize;
    let mut block_start = 0usize;
    let mut cuts = 0usize;

    for block_len in scan_block_sizes(n_samples, p) {
        let offset = carry_len as f64 / rate;
        let block_regions = speech_fn(block_start, block_len)?;
        for (s, e) in block_regions {
            regions.push((s + offset, e + offset));
        }
        carry_len += block_len;
        block_start += block_len;
        while carry_len > cap_samples {
            let cut = next_cut(&pauses_from_speech(regions.clone(), carry_len as f64 / rate, p), p);
            let index = (round_half_even(cut * rate).max(1) as usize).min(carry_len);
            let seconds = index as f64 / rate;
            if has_speech(&regions, seconds) {
                out.push(Segment {
                    start: consumed,
                    n_samples: index,
                });
            }
            consumed += index;
            carry_len -= index;
            cuts += 1;
            regions.retain_mut(|r| {
                if r.1 > seconds {
                    r.0 = (r.0 - seconds).max(0.0);
                    r.1 -= seconds;
                    true
                } else {
                    false
                }
            });
        }
    }

    if cuts > 0
        && (carry_len < p.min_feature_samples || !has_speech(&regions, carry_len as f64 / rate))
    {
        return Ok(out);
    }
    if carry_len > 0 {
        out.push(Segment {
            start: consumed,
            n_samples: carry_len,
        });
    }
    Ok(out)
}
