// Long-audio energy-minimum pause-cut planner and multi-lane batch coordinator.
//
// `plan_cuts` mirrors `whisper.blood`'s `lanes.blood` section planner for
// timestamped Whisper decoding; `plan_window_cuts` guarantees every window is
// strictly <= `max_win_frames` for `<|notimestamps|>` decoding while still
// cutting at the quietest 200 ms energy pause within +/-5 s of each even split.

use crate::audio::mel::Mel;

/// Whisper encoder window length in 10 ms mel frames (30 s at 100 fps).
pub const WHISPER_WIN_FRAMES: usize = 3000;

/// Sample hop per 10 ms mel frame at 16 kHz.
pub const WHISPER_HOP_SAMPLES: usize = 160;

/// Half-width of the pause-energy scoring window in frames (2 * 10 = 200 ms).
pub const WHISPER_PAUSE_HALF_WINDOW_FRAMES: usize = 10;

/// Search radius around each nominal even split in frames (+/-5 s).
pub const WHISPER_CUT_SEARCH_RADIUS_FRAMES: usize = 500;

/// Target window length for `plan_window_cuts`, leaving >=1.5-5 s wiggle room
/// for pause snapping while keeping every window <= `WHISPER_WIN_FRAMES` and
/// avoiding unnecessary extra encoder windows on 3-4 min recordings.
pub const WHISPER_TARGET_WINDOW_FRAMES: usize = 2850;

/// Deterministic integer-scaled frame energies from normalized `f32` PCM.
///
/// Each whole `hop_samples` frame clamps samples to `[-1.0, 1.0]` (treating NaN
/// as `0.0`), scales by `32768.0`, rounds to `i64`, and sums `v * v` in `u64`
/// (saturating on overflow). Returns an empty vector if `hop_samples == 0` or
/// `samples.len() < hop_samples`.
pub fn frame_energies_f32(samples: &[f32], hop_samples: usize) -> Vec<u64> {
    if hop_samples == 0 || samples.len() < hop_samples {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(samples.len() / hop_samples);
    for frame in samples.chunks_exact(hop_samples) {
        let mut sum = 0u64;
        for &s in frame {
            let clamped = if s.is_nan() { 0.0 } else { s.clamp(-1.0, 1.0) };
            let v = (clamped * 32768.0).round() as i64;
            sum = sum.saturating_add((v * v) as u64);
        }
        out.push(sum);
    }
    out
}

/// Deterministic integer frame energies from signed 16-bit PCM.
///
/// Each whole `hop_samples` frame sums `i64::from(s) * i64::from(s)` in `u64`
/// (saturating on overflow). Returns an empty vector if `hop_samples == 0` or
/// `pcm.len() < hop_samples`.
pub fn frame_energies_i16(pcm: &[i16], hop_samples: usize) -> Vec<u64> {
    if hop_samples == 0 || pcm.len() < hop_samples {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(pcm.len() / hop_samples);
    for frame in pcm.chunks_exact(hop_samples) {
        let mut sum = 0u64;
        for &s in frame {
            let v = i64::from(s);
            sum = sum.saturating_add((v * v) as u64);
        }
        out.push(sum);
    }
    out
}

#[inline]
fn prefix_sums(energy: &[u64]) -> Vec<u128> {
    let mut prefix = Vec::with_capacity(energy.len() + 1);
    prefix.push(0u128);
    let mut acc = 0u128;
    for &e in energy {
        acc += u128::from(e);
        prefix.push(acc);
    }
    prefix
}

#[inline]
fn find_quietest_cut(
    prefix: &[u128],
    n: usize,
    search_lo: usize,
    search_hi_inclusive: usize,
) -> usize {
    let mut best_at = search_lo;
    let mut best_score = u128::MAX;
    for j in search_lo..=search_hi_inclusive {
        let lo = j.saturating_sub(WHISPER_PAUSE_HALF_WINDOW_FRAMES);
        let hi = j.saturating_add(WHISPER_PAUSE_HALF_WINDOW_FRAMES).min(n);
        let score = prefix[hi] - prefix[lo];
        if score < best_score {
            best_score = score;
            best_at = j;
        }
    }
    best_at
}

/// Exact `whisper.blood` lane-cut planner (`lanes.blood:plan_cuts`).
///
/// Splits `0..energy.len()` into `(energy.len() / win_frames).clamp(1, max_lanes)`
/// lanes by picking the quietest 200 ms energy window within +/-5 s of each
/// even split (ties broken by the earliest frame index). Clips shorter than
/// `2 * win_frames` stay in a single lane `[0, n]`.
///
/// Invariants:
/// - `n == 0` returns `[0]`.
/// - Otherwise `cuts[0] == 0`, `*cuts.last() == n`, and `cuts` is strictly increasing.
pub fn plan_cuts(energy: &[u64], win_frames: usize, max_lanes: usize) -> Vec<usize> {
    let n = energy.len();
    if n == 0 {
        return vec![0];
    }
    if win_frames == 0 || max_lanes <= 1 {
        return vec![0, n];
    }
    let lanes = (n / win_frames).clamp(1, max_lanes);
    if lanes == 1 {
        return vec![0, n];
    }

    let prefix = prefix_sums(energy);
    let mut cuts = Vec::with_capacity(lanes + 1);
    cuts.push(0);
    let mut prev_cut = 0usize;

    for i in 1..lanes {
        let mid = ((n as u128 * i as u128) / lanes as u128) as usize;
        let search_lo = mid
            .saturating_sub(WHISPER_CUT_SEARCH_RADIUS_FRAMES)
            .max(prev_cut + 1);
        let mut search_hi = mid
            .saturating_add(WHISPER_CUT_SEARCH_RADIUS_FRAMES)
            .min(n.saturating_sub(lanes - i));
        if search_hi <= search_lo && search_lo < n {
            search_hi = (search_lo + 1).min(n);
        }
        let best_at = find_quietest_cut(&prefix, n, search_lo, search_hi - 1);
        cuts.push(best_at);
        prev_cut = best_at;
    }

    cuts.push(n);
    cuts
}

/// Pause-aligned window planner for `<|notimestamps|>` Whisper decoding.
///
/// Guarantees every resulting window `[cuts[i], cuts[i + 1])` has length in
/// `1..=max_win_frames` while placing each interior cut on the quietest 200 ms
/// energy window within +/-5 s of the even split (intersected with feasibility
/// bounds).
///
/// Invariants:
/// - `n == 0` returns `[0]`.
/// - `max_win_frames == 0 || n <= max_win_frames` returns `[0, n]`.
/// - Otherwise `cuts[0] == 0`, `*cuts.last() == n`, strictly increasing, and
///   every window satisfies `1 <= w[1] - w[0] <= max_win_frames`.
pub fn plan_window_cuts(
    energy: &[u64],
    max_win_frames: usize,
    target_win_frames: usize,
) -> Vec<usize> {
    let n = energy.len();
    if n == 0 {
        return vec![0];
    }
    if max_win_frames == 0 || n <= max_win_frames {
        return vec![0, n];
    }

    let target = target_win_frames.clamp(1, max_win_frames);
    let n_windows = n.div_ceil(target).max(2);
    let prefix = prefix_sums(energy);

    let mut cuts = Vec::with_capacity(n_windows + 1);
    cuts.push(0);
    let mut prev_cut = 0usize;

    for i in 1..n_windows {
        let rem_wins = n_windows - i;
        let mid = ((n as u128 * i as u128) / n_windows as u128) as usize;
        let min_feasible = n
            .saturating_sub(rem_wins.saturating_mul(max_win_frames))
            .max(prev_cut + 1);
        let max_feasible = prev_cut
            .saturating_add(max_win_frames)
            .min(n - rem_wins);
        let search_lo = mid
            .saturating_sub(WHISPER_CUT_SEARCH_RADIUS_FRAMES)
            .clamp(min_feasible, max_feasible);
        let search_hi = mid
            .saturating_add(WHISPER_CUT_SEARCH_RADIUS_FRAMES)
            .clamp(min_feasible, max_feasible);
        let best_at = find_quietest_cut(&prefix, n, search_lo, search_hi);
        cuts.push(best_at);
        prev_cut = best_at;
    }

    cuts.push(n);
    cuts
}

/// One scheduled window within a lane for a decode round or wave.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LaneWindow {
    pub lane_id: usize,
    pub first_frame: usize,
    pub n_frames: usize,
}

/// Per-lane decode progress and accumulated token output.
#[derive(Debug, Clone)]
pub struct LaneState {
    pub id: usize,
    pub start_frame: usize,
    pub end_frame: usize,
    pub seek: usize,
    pub text_ids: Vec<i32>,
    pub any_truncated: bool,
}

/// Coordinator for multi-lane round-based or wave-based batched decoding.
#[derive(Debug, Clone)]
pub struct LaneBatchPlan {
    lanes: Vec<LaneState>,
}

impl LaneBatchPlan {
    /// Creates one lane for each non-empty `[cuts[k], cuts[k + 1])` span.
    pub fn from_cuts(cuts: &[usize]) -> Self {
        let mut lanes = Vec::with_capacity(cuts.len().saturating_sub(1));
        for w in cuts.windows(2) {
            if w[0] < w[1] {
                let id = lanes.len();
                lanes.push(LaneState {
                    id,
                    start_frame: w[0],
                    end_frame: w[1],
                    seek: w[0],
                    text_ids: Vec::new(),
                    any_truncated: false,
                });
            }
        }
        Self { lanes }
    }

    pub fn num_lanes(&self) -> usize {
        self.lanes.len()
    }

    pub fn lanes(&self) -> &[LaneState] {
        &self.lanes
    }

    pub fn is_complete(&self) -> bool {
        self.lanes.iter().all(|l| l.seek >= l.end_frame)
    }

    /// Collects the next window for every incomplete lane in ascending `lane_id` order.
    /// Returns an empty vector if `win_frames == 0`.
    pub fn next_round(&self, win_frames: usize) -> Vec<LaneWindow> {
        if win_frames == 0 {
            return Vec::new();
        }
        self.lanes
            .iter()
            .filter(|l| l.seek < l.end_frame)
            .map(|l| LaneWindow {
                lane_id: l.id,
                first_frame: l.seek,
                n_frames: (l.end_frame - l.seek).min(win_frames),
            })
            .collect()
    }

    /// Collects up to `max_batch` pending windows in ascending `lane_id` order.
    /// Returns an empty vector if `win_frames == 0` or `max_batch == 0`.
    pub fn next_wave(&self, win_frames: usize, max_batch: usize) -> Vec<LaneWindow> {
        if win_frames == 0 || max_batch == 0 {
            return Vec::new();
        }
        self.lanes
            .iter()
            .filter(|l| l.seek < l.end_frame)
            .take(max_batch)
            .map(|l| LaneWindow {
                lane_id: l.id,
                first_frame: l.seek,
                n_frames: (l.end_frame - l.seek).min(win_frames),
            })
            .collect()
    }

    /// Advances a lane's seek cursor and records decoded output tokens.
    ///
    /// When `no_speech_skip` is true, `seek` still advances but `text_ids` and
    /// `truncated` are ignored.
    pub fn advance_lane(
        &mut self,
        lane_id: usize,
        advance_frames: usize,
        text_ids: &[i32],
        no_speech_skip: bool,
        truncated: bool,
    ) {
        if let Some(lane) = self.lanes.get_mut(lane_id) {
            lane.seek = lane.seek.saturating_add(advance_frames).min(lane.end_frame);
            if !no_speech_skip {
                lane.text_ids.extend_from_slice(text_ids);
                lane.any_truncated |= truncated;
            }
        }
    }

    /// Concatenates token IDs across lanes in ascending lane order.
    pub fn into_merged_tokens(self) -> (Vec<i32>, bool) {
        let total: usize = self.lanes.iter().map(|l| l.text_ids.len()).sum();
        let mut all_text_ids = Vec::with_capacity(total);
        let mut any_truncated = false;
        for lane in self.lanes {
            all_text_ids.extend_from_slice(&lane.text_ids);
            any_truncated |= lane.any_truncated;
        }
        (all_text_ids, any_truncated)
    }
}

/// Slices `[first_frame, first_frame + n_frames)` from a channel-first `Mel`
/// into `out` laid out as `[mel.n_mels][target_frames]`, right-padded with `0.0`.
pub fn slice_mel_window(
    mel: &Mel,
    first_frame: usize,
    n_frames: usize,
    target_frames: usize,
    out: &mut Vec<f32>,
) {
    out.clear();
    let Some(out_len) = mel.n_mels.checked_mul(target_frames) else {
        return;
    };
    out.resize(out_len, 0.0f32);
    if mel.n_mels == 0 || mel.n_frames == 0 || target_frames == 0 {
        return;
    }
    let copy_frames = n_frames
        .min(target_frames)
        .min(mel.n_frames.saturating_sub(first_frame));
    if copy_frames == 0 {
        return;
    }
    for m in 0..mel.n_mels {
        let Some(src_start) = m.checked_mul(mel.n_frames).and_then(|b| b.checked_add(first_frame)) else {
            break;
        };
        let avail = mel.data.len().saturating_sub(src_start);
        let row_copy = copy_frames.min(avail);
        if row_copy == 0 {
            continue;
        }
        let dst_start = m * target_frames;
        out[dst_start..dst_start + row_copy]
            .copy_from_slice(&mel.data[src_start..src_start + row_copy]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_energies_empty_and_short_and_zero_hop() {
        assert!(frame_energies_f32(&[], WHISPER_HOP_SAMPLES).is_empty());
        assert!(frame_energies_f32(&[0.5; 159], WHISPER_HOP_SAMPLES).is_empty());
        assert!(frame_energies_f32(&[0.5; 320], 0).is_empty());

        assert!(frame_energies_i16(&[], WHISPER_HOP_SAMPLES).is_empty());
        assert!(frame_energies_i16(&[100; 159], WHISPER_HOP_SAMPLES).is_empty());
        assert!(frame_energies_i16(&[100; 320], 0).is_empty());
    }

    #[test]
    fn frame_energies_f32_and_i16_agreement() {
        let mut pcm = Vec::with_capacity(WHISPER_HOP_SAMPLES * 3 + 42);
        for i in 0..(WHISPER_HOP_SAMPLES * 3 + 42) {
            let v = ((i as i32 * 997) % 65536 - 32768) as i16;
            pcm.push(v);
        }
        let samples: Vec<f32> = pcm.iter().map(|&s| f32::from(s) / 32768.0).collect();

        let e_i16 = frame_energies_i16(&pcm, WHISPER_HOP_SAMPLES);
        let e_f32 = frame_energies_f32(&samples, WHISPER_HOP_SAMPLES);
        assert_eq!(e_i16.len(), 3);
        assert_eq!(e_f32, e_i16);
    }

    #[test]
    fn frame_energies_f32_clamps_and_handles_nan() {
        let samples = vec![f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 2.5, -2.5];
        let e = frame_energies_f32(&samples, 5);
        assert_eq!(e.len(), 1);
        let full_scale_sq = (32768u64) * (32768u64);
        assert_eq!(e[0], 4 * full_scale_sq);
    }

    #[test]
    fn plan_cuts_basic_and_lane_counts() {
        assert_eq!(plan_cuts(&[], WHISPER_WIN_FRAMES, 8), vec![0]);

        let e1100 = vec![100u64; 1100];
        assert_eq!(plan_cuts(&e1100, WHISPER_WIN_FRAMES, 8), vec![0, 1100]);

        let e3000 = vec![100u64; 3000];
        assert_eq!(plan_cuts(&e3000, WHISPER_WIN_FRAMES, 8), vec![0, 3000]);

        let e5999 = vec![100u64; 5999];
        assert_eq!(plan_cuts(&e5999, WHISPER_WIN_FRAMES, 8), vec![0, 5999]);

        let e6000 = vec![100u64; 6000];
        let c6000 = plan_cuts(&e6000, WHISPER_WIN_FRAMES, 8);
        assert_eq!(c6000.len(), 3); // 2 lanes
        assert_eq!(c6000[0], 0);
        assert_eq!(*c6000.last().unwrap(), 6000);
        // Flat energy ties break to earliest j = mid - 500 = 2500.
        assert_eq!(c6000[1], 2500);

        let e24000 = vec![100u64; 24000];
        let c24000_8 = plan_cuts(&e24000, WHISPER_WIN_FRAMES, 8);
        assert_eq!(c24000_8.len(), 9); // 8 lanes
        let c24000_4 = plan_cuts(&e24000, WHISPER_WIN_FRAMES, 4);
        assert_eq!(c24000_4.len(), 5); // capped at 4 lanes

        // win_frames == 0 or max_lanes <= 1 returns single lane.
        assert_eq!(plan_cuts(&e6000, 0, 8), vec![0, 6000]);
        assert_eq!(plan_cuts(&e6000, WHISPER_WIN_FRAMES, 1), vec![0, 6000]);
        assert_eq!(plan_cuts(&e6000, WHISPER_WIN_FRAMES, 0), vec![0, 6000]);
    }

    #[test]
    fn plan_cuts_snaps_to_pause_valley() {
        let n = 6000;
        let mid = 3000;
        let gap_center = mid + 317;
        let gap_lo = gap_center - 10;
        let gap_hi = gap_center + 10;
        let mut energy = vec![1_000_000u64; n];
        for e in &mut energy[gap_lo..gap_hi] {
            *e = 0;
        }
        let cuts = plan_cuts(&energy, WHISPER_WIN_FRAMES, 8);
        assert_eq!(cuts.len(), 3);
        assert_eq!(cuts[0], 0);
        assert_eq!(cuts[2], n);
        assert_eq!(cuts[1], gap_center);
    }

    #[test]
    fn plan_cuts_degenerate_small_window_strictly_increasing() {
        let energy = vec![10u64; 3];
        let cuts = plan_cuts(&energy, 1, 5);
        assert_eq!(cuts[0], 0);
        assert_eq!(*cuts.last().unwrap(), 3);
        assert_eq!(cuts.len(), 4);
        for w in cuts.windows(2) {
            assert!(w[0] < w[1]);
        }
    }

    #[test]
    fn plan_window_cuts_short_and_empty() {
        assert_eq!(
            plan_window_cuts(&[], WHISPER_WIN_FRAMES, WHISPER_TARGET_WINDOW_FRAMES),
            vec![0]
        );
        for n in [1, 500, 2750, 3000] {
            let e = vec![100u64; n];
            assert_eq!(
                plan_window_cuts(&e, WHISPER_WIN_FRAMES, WHISPER_TARGET_WINDOW_FRAMES),
                vec![0, n]
            );
        }
        let e = vec![100u64; 4000];
        assert_eq!(
            plan_window_cuts(&e, 0, WHISPER_TARGET_WINDOW_FRAMES),
            vec![0, 4000]
        );
    }

    #[test]
    fn plan_window_cuts_sweep_invariants() {
        let lengths = [
            3001, 4500, 5999, 6000, 6001, 9000, 11999, 12000, 12001, 18000, 24000, 180000,
        ];
        for &n in &lengths {
            let energy = vec![50_000u64; n];
            let cuts =
                plan_window_cuts(&energy, WHISPER_WIN_FRAMES, WHISPER_TARGET_WINDOW_FRAMES);
            assert_eq!(cuts[0], 0, "n={n}");
            assert_eq!(*cuts.last().unwrap(), n, "n={n}");
            for w in cuts.windows(2) {
                let len = w[1].saturating_sub(w[0]);
                assert!(w[0] < w[1], "n={n}: non-increasing {:?}", w);
                assert!(
                    (1..=WHISPER_WIN_FRAMES).contains(&len),
                    "n={n}: window {:?} len={len} out of bounds",
                    w
                );
            }
        }
    }

    #[test]
    fn plan_window_cuts_snaps_to_pause_valley() {
        let n = 5500;
        let mid = n / 2; // 2750; feasibility bounds allow [2500, 3000]
        let gap_center = mid + 180; // 2930, within both +/-500 and [2500, 3000]
        let mut energy = vec![1_000_000u64; n];
        for e in &mut energy[gap_center - 10..gap_center + 10] {
            *e = 0;
        }
        let cuts = plan_window_cuts(&energy, WHISPER_WIN_FRAMES, WHISPER_TARGET_WINDOW_FRAMES);
        assert_eq!(cuts, vec![0, gap_center, n]);
    }

    #[test]
    fn plan_window_cuts_respects_feasibility_over_pause_outside_bounds() {
        // n = 5800 -> n_windows = ceil(5800/2750) = 3, mid_1 = 1933.
        // Putting a pause at 2400 is fine for window 0 (2400 <= 3000).
        // For n = 6000 -> n_windows = 3, mid_1 = 2000; try n = 5000 -> 2 windows,
        // feasible range for cut 1 is [2000, 3000]. Put silence at 1950 (outside).
        // Wait: 5000 - 1950 = 3050 > 3000! Cut MUST stay >= 2000.
        let n = 5000;
        let mut energy = vec![1_000_000u64; n];
        for e in &mut energy[1940..1960] {
            *e = 0;
        }
        let cuts = plan_window_cuts(&energy, WHISPER_WIN_FRAMES, WHISPER_TARGET_WINDOW_FRAMES);
        assert_eq!(cuts.len(), 3);
        assert!(cuts[1] >= 2000 && cuts[1] <= 3000);
        for w in cuts.windows(2) {
            assert!(w[1] - w[0] <= WHISPER_WIN_FRAMES);
        }
    }

    #[test]
    fn lane_batch_plan_rounds_silence_truncation_and_order() {
        let mut plan = LaneBatchPlan::from_cuts(&[0, 5000, 5000, 7500, 10000]);
        assert_eq!(plan.num_lanes(), 3);
        assert!(!plan.is_complete());

        let r1 = plan.next_round(3000);
        assert_eq!(
            r1,
            vec![
                LaneWindow {
                    lane_id: 0,
                    first_frame: 0,
                    n_frames: 3000,
                },
                LaneWindow {
                    lane_id: 1,
                    first_frame: 5000,
                    n_frames: 2500,
                },
                LaneWindow {
                    lane_id: 2,
                    first_frame: 7500,
                    n_frames: 2500,
                },
            ]
        );

        // Complete lane 2 with silence skip (tokens & truncated flag ignored).
        plan.advance_lane(2, 2500, &[999], true, true);
        // Complete lane 1 with truncation flag recorded.
        plan.advance_lane(1, 2500, &[20, 21], false, true);
        // Partially advance lane 0.
        plan.advance_lane(0, 3000, &[10, 11], false, false);

        assert!(!plan.is_complete());
        let r2 = plan.next_round(3000);
        assert_eq!(
            r2,
            vec![LaneWindow {
                lane_id: 0,
                first_frame: 3000,
                n_frames: 2000,
            }]
        );

        // Overshoot advance clamps seek to end_frame.
        plan.advance_lane(0, 9999, &[12], false, false);
        assert_eq!(plan.lanes()[0].seek, 5000);
        assert!(plan.is_complete());
        assert!(plan.next_round(3000).is_empty());

        let (tokens, truncated) = plan.into_merged_tokens();
        assert_eq!(tokens, vec![10, 11, 12, 20, 21]);
        assert!(truncated);
    }

    #[test]
    fn lane_batch_plan_wave_scheduling() {
        let mut plan = LaneBatchPlan::from_cuts(&[0, 2000, 4000, 6000, 8000, 10000]);
        let w1 = plan.next_wave(3000, 2);
        assert_eq!(
            w1,
            vec![
                LaneWindow {
                    lane_id: 0,
                    first_frame: 0,
                    n_frames: 2000,
                },
                LaneWindow {
                    lane_id: 1,
                    first_frame: 2000,
                    n_frames: 2000,
                },
            ]
        );
        for w in w1 {
            plan.advance_lane(w.lane_id, w.n_frames, &[w.lane_id as i32], false, false);
        }
        let w2 = plan.next_wave(3000, 2);
        assert_eq!(w2.iter().map(|w| w.lane_id).collect::<Vec<_>>(), vec![2, 3]);
        for w in w2 {
            plan.advance_lane(w.lane_id, w.n_frames, &[w.lane_id as i32], false, false);
        }
        let w3 = plan.next_wave(3000, 2);
        assert_eq!(w3.iter().map(|w| w.lane_id).collect::<Vec<_>>(), vec![4]);
        plan.advance_lane(4, 2000, &[4], false, false);

        assert!(plan.is_complete());
        assert!(plan.next_wave(3000, 2).is_empty());
        let (tokens, truncated) = plan.into_merged_tokens();
        assert_eq!(tokens, vec![0, 1, 2, 3, 4]);
        assert!(!truncated);
    }

    #[test]
    fn slice_mel_window_exact_padding_and_clamping() {
        let n_mels = 3;
        let n_frames = 5;
        let mut data = Vec::with_capacity(n_mels * n_frames);
        for m in 0..n_mels {
            for t in 0..n_frames {
                data.push((m * 10 + t + 1) as f32);
            }
        }
        let mel = Mel {
            data,
            n_mels,
            n_frames,
        };
        let mut out = vec![99.0f32; 50];

        // Partial slice with right zero-padding.
        slice_mel_window(&mel, 2, 2, 4, &mut out);
        assert_eq!(
            out,
            vec![
                3.0, 4.0, 0.0, 0.0, // mel 0
                13.0, 14.0, 0.0, 0.0, // mel 1
                23.0, 24.0, 0.0, 0.0, // mel 2
            ]
        );

        // Request past end of mel clamps to available frames and zero-pads rest.
        slice_mel_window(&mel, 3, 10, 4, &mut out);
        assert_eq!(
            out,
            vec![
                4.0, 5.0, 0.0, 0.0, // mel 0
                14.0, 15.0, 0.0, 0.0, // mel 1
                24.0, 25.0, 0.0, 0.0, // mel 2
            ]
        );

        // first_frame beyond mel.n_frames produces all zeros.
        slice_mel_window(&mel, 10, 5, 3, &mut out);
        assert_eq!(out, vec![0.0f32; 9]);

        // target_frames smaller than n_frames truncates cleanly.
        slice_mel_window(&mel, 1, 4, 2, &mut out);
        assert_eq!(out, vec![2.0, 3.0, 12.0, 13.0, 22.0, 23.0]);

        // Truncated/inconsistent Mel.data never panics (safe under panic = "abort").
        let short_mel = Mel {
            data: vec![1.0, 2.0, 3.0],
            n_mels: 2,
            n_frames: 5,
        };
        slice_mel_window(&short_mel, 1, 4, 4, &mut out);
        assert_eq!(out, vec![2.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);

        // Zero win_frames returns empty schedule instead of zero-progress windows.
        let plan = LaneBatchPlan::from_cuts(&[0, 3000]);
        assert!(plan.next_round(0).is_empty());
        assert!(plan.next_wave(0, 4).is_empty());
        assert!(plan.next_wave(3000, 0).is_empty());
    }
}
