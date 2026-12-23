use core::mem::MaybeUninit;
use core::ptr::{self, NonNull};

use crate::check_abi;
use crate::error::{Error, OwnedCString, Result};

/// Reason a [`Chunker`] or [`split`](crate::split) emitted a [`Piece`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum CutReason {
    /// Cut at a detected pause after sufficient speech.
    Pause,
    /// Fallback cut at the maximum window edge.
    Edge,
    /// Final piece cut when stopping or ending a recording.
    Stop,
    /// An unrecognized cut reason returned by a newer native library.
    Unknown(i32),
}

impl CutReason {
    pub(crate) fn from_raw(raw: roar_sys::roar_cut_reason) -> Self {
        match raw {
            roar_sys::ROAR_CUT_PAUSE => Self::Pause,
            roar_sys::ROAR_CUT_EDGE => Self::Edge,
            roar_sys::ROAR_CUT_STOP => Self::Stop,
            other => Self::Unknown(other),
        }
    }
}

/// Index range `[start, end)` of one chunk to transcribe.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Piece {
    /// Zero-based sequential piece index.
    pub index: i32,
    /// Start sample index (inclusive).
    pub start: usize,
    /// End sample index (exclusive).
    pub end: usize,
    /// Whether this piece overlaps the previous piece's end (typically 1 s).
    pub has_overlap: bool,
    /// Why this cut occurred.
    pub reason: CutReason,
}

impl Piece {
    pub(crate) fn from_raw(raw: roar_sys::roar_piece) -> Self {
        Self {
            index: raw.index,
            start: usize::try_from(raw.start).unwrap_or(0),
            end: usize::try_from(raw.end).unwrap_or(0),
            has_overlap: raw.has_overlap != 0,
            reason: CutReason::from_raw(raw.reason),
        }
    }
}

/// Result of feeding one live microphone block to [`Chunker::capture`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Block {
    /// Measured RMS amplitude in `0.0..=1.0`.
    pub rms: f64,
    /// Normalized display level in `0.0..=1.0` (`-60 dBFS` to `0 dBFS`).
    pub level: f32,
    /// `true` if a full second of exact zeros was seen from the start (microphone muted).
    /// When muted, the block is not fed into the chunker.
    pub muted: bool,
    /// Emitted piece if this block triggered a cut.
    pub piece: Option<Piece>,
}

/// Classification of how a live recording ended in [`Chunker::finish`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum FinishKind {
    /// Nothing was said.
    Silent,
    /// No piece was cut during capture; transcribe `[start, end)` as a single piece.
    Single,
    /// One or more pieces were already cut; also transcribe `tail` if present.
    Streamed,
    /// An unrecognized finish kind returned by a newer native library.
    Unknown(i32),
}

impl FinishKind {
    fn from_raw(raw: roar_sys::roar_finish_kind) -> Self {
        match raw {
            roar_sys::ROAR_FINISH_SILENT => Self::Silent,
            roar_sys::ROAR_FINISH_SINGLE => Self::Single,
            roar_sys::ROAR_FINISH_STREAMED => Self::Streamed,
            other => Self::Unknown(other),
        }
    }
}

/// Summary returned by [`Chunker::finish`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Finish {
    /// How the recording ended.
    pub kind: FinishKind,
    /// Start sample index for [`FinishKind::Single`].
    pub start: usize,
    /// End sample index for [`FinishKind::Single`].
    pub end: usize,
    /// Trailing piece to transcribe for [`FinishKind::Streamed`], if any.
    pub tail: Option<Piece>,
    /// Duration in milliseconds of speech and its margins.
    pub audio_ms: i64,
}

/// Builder for custom [`Chunker`] parameters.
///
/// Unspecified fields inherit the native library's defaults from `roar_chunker_params_init`.
#[derive(Debug, Clone, Default)]
pub struct ChunkerOptions {
    rate: Option<i32>,
    min_ms: Option<i32>,
    max_ms: Option<i32>,
    pause_ms: Option<i32>,
    fallback_window_ms: Option<i32>,
    fallback_overlap_ms: Option<i32>,
    voice_rms: Option<f64>,
}

impl ChunkerOptions {
    /// Creates an empty builder that uses Roar's default chunker parameters.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the audio sample rate in Hz (default `16000`).
    pub fn rate(mut self, rate: i32) -> Self {
        self.rate = Some(rate);
        self
    }

    /// Sets the minimum piece length in milliseconds before a pause cut may fire (default `12000`).
    pub fn min_ms(mut self, min_ms: i32) -> Self {
        self.min_ms = Some(min_ms);
        self
    }

    /// Sets the maximum piece length in milliseconds (default `30000`).
    pub fn max_ms(mut self, max_ms: i32) -> Self {
        self.max_ms = Some(max_ms);
        self
    }

    /// Sets the quiet duration in milliseconds required for a pause cut (default `350`).
    pub fn pause_ms(mut self, pause_ms: i32) -> Self {
        self.pause_ms = Some(pause_ms);
        self
    }

    /// Sets the energy-search window in milliseconds for edge cuts (default `5000`).
    pub fn fallback_window_ms(mut self, fallback_window_ms: i32) -> Self {
        self.fallback_window_ms = Some(fallback_window_ms);
        self
    }

    /// Sets the overlap in milliseconds added after an edge cut (default `1000`).
    pub fn fallback_overlap_ms(mut self, fallback_overlap_ms: i32) -> Self {
        self.fallback_overlap_ms = Some(fallback_overlap_ms);
        self
    }

    /// Sets the RMS threshold for voiced speech detection (default `0.004`).
    pub fn voice_rms(mut self, voice_rms: f64) -> Self {
        self.voice_rms = Some(voice_rms);
        self
    }
}

/// Live audio chunker that owns its 16-bit PCM recording buffer.
///
/// Roar's native chunker indexes back into the full recording buffer across calls, so
/// `Chunker` owns a `Vec<i16>` internally to guarantee every offset passed to C remains valid.
pub struct Chunker {
    ptr: Option<NonNull<roar_sys::roar_chunker>>,
    pcm: Vec<i16>,
}

// SAFETY: `roar_chunker` has no thread affinity; moving it to another thread is safe when
// no concurrent calls occur. `Chunker` is not `Sync`, and mutating methods require `&mut self`.
unsafe impl Send for Chunker {}

impl std::fmt::Debug for Chunker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Chunker")
            .field("closed", &self.ptr.is_none())
            .field("samples", &self.pcm.len())
            .finish()
    }
}

impl Chunker {
    /// Creates a new chunker with Roar's default parameters.
    pub fn new() -> Result<Self> {
        check_abi()?;
        // SAFETY: Passing NULL to `roar_chunker_create` requests the library's default parameters.
        let raw = unsafe { roar_sys::roar_chunker_create(ptr::null()) };
        let ptr = NonNull::new(raw).ok_or_else(|| Error::oom("roar_chunker_create failed"))?;
        Ok(Self {
            ptr: Some(ptr),
            pcm: Vec::new(),
        })
    }

    /// Creates a new chunker with custom [`ChunkerOptions`].
    pub fn with_options(options: &ChunkerOptions) -> Result<Self> {
        check_abi()?;
        let mut params = MaybeUninit::<roar_sys::roar_chunker_params>::uninit();
        // SAFETY: `roar_chunker_params_init` initializes every field of `roar_chunker_params`.
        let mut params = unsafe {
            roar_sys::roar_chunker_params_init(params.as_mut_ptr());
            params.assume_init()
        };
        if let Some(v) = options.rate {
            params.rate = v;
        }
        if let Some(v) = options.min_ms {
            params.min_ms = v;
        }
        if let Some(v) = options.max_ms {
            params.max_ms = v;
        }
        if let Some(v) = options.pause_ms {
            params.pause_ms = v;
        }
        if let Some(v) = options.fallback_window_ms {
            params.fallback_window_ms = v;
        }
        if let Some(v) = options.fallback_overlap_ms {
            params.fallback_overlap_ms = v;
        }
        if let Some(v) = options.voice_rms {
            params.voice_rms = v;
        }

        // SAFETY: `params` was initialized via `roar_chunker_params_init`.
        let raw = unsafe { roar_sys::roar_chunker_create(&params) };
        let ptr = NonNull::new(raw)
            .ok_or_else(|| Error::invalid_arg("invalid chunker parameters or allocation failed"))?;
        Ok(Self {
            ptr: Some(ptr),
            pcm: Vec::new(),
        })
    }

    /// Returns `true` if [`Chunker::close`] has already been called.
    pub fn is_closed(&self) -> bool {
        self.ptr.is_none()
    }

    /// Explicitly releases the native chunker handle. Calling `close` more than once is safe.
    pub fn close(&mut self) {
        if let Some(ptr) = self.ptr.take() {
            // SAFETY: `ptr` was allocated by `roar_chunker_create` and is freed at most once.
            unsafe { roar_sys::roar_chunker_free(ptr.as_ptr()) };
        }
    }

    /// Returns a read-only view of all PCM samples currently buffered by this chunker.
    pub fn pcm(&self) -> &[i16] {
        &self.pcm
    }

    fn raw_ptr(&self) -> Result<*mut roar_sys::roar_chunker> {
        self.ptr
            .map(NonNull::as_ptr)
            .ok_or_else(|| Error::closed("chunker is closed"))
    }

    /// Appends `samples` with a precomputed `rms` in `0.0..=1.0`, returning a [`Piece`] if a cut fires.
    pub fn feed(&mut self, samples: &[i16], rms: f64) -> Result<Option<Piece>> {
        let ptr = self.raw_ptr()?;
        if samples.is_empty() {
            return Ok(None);
        }
        let offset = self.pcm.len();
        let new_len = offset
            .checked_add(samples.len())
            .ok_or_else(|| Error::invalid_arg("PCM buffer length overflow"))?;
        let offset_i32 =
            i32::try_from(offset).map_err(|_| Error::invalid_arg("PCM offset exceeds i32::MAX"))?;
        let count_i32 = i32::try_from(samples.len())
            .map_err(|_| Error::invalid_arg("sample count exceeds i32::MAX"))?;
        if new_len > i32::MAX as usize {
            return Err(Error::invalid_arg("total PCM length exceeds i32::MAX"));
        }

        self.pcm.extend_from_slice(samples);
        let mut raw_piece = MaybeUninit::<roar_sys::roar_piece>::zeroed();
        // SAFETY: `ptr` is valid, `self.pcm` contains `offset + count` valid `i16` samples,
        // and `raw_piece` points to writable `roar_piece` storage.
        let cut = unsafe {
            roar_sys::roar_chunker_feed(
                ptr,
                self.pcm.as_ptr(),
                offset_i32,
                count_i32,
                rms,
                raw_piece.as_mut_ptr(),
            )
        };
        if cut != 0 {
            // SAFETY: `roar_chunker_feed` populated `raw_piece` when returning non-zero.
            let raw_piece = unsafe { raw_piece.assume_init() };
            Ok(Some(Piece::from_raw(raw_piece)))
        } else {
            Ok(None)
        }
    }

    /// Measures and feeds a live microphone block, appending it to the owned PCM buffer unless muted.
    pub fn capture(&mut self, samples: &[i16]) -> Result<Block> {
        let ptr = self.raw_ptr()?;
        let prev_len = self.pcm.len();
        let new_len = prev_len
            .checked_add(samples.len())
            .ok_or_else(|| Error::invalid_arg("PCM buffer length overflow"))?;
        let offset_i32 = i32::try_from(prev_len)
            .map_err(|_| Error::invalid_arg("PCM offset exceeds i32::MAX"))?;
        let count_i32 = i32::try_from(samples.len())
            .map_err(|_| Error::invalid_arg("sample count exceeds i32::MAX"))?;
        if new_len > i32::MAX as usize {
            return Err(Error::invalid_arg("total PCM length exceeds i32::MAX"));
        }

        self.pcm.extend_from_slice(samples);
        let mut raw_block = MaybeUninit::<roar_sys::roar_block>::uninit();
        // SAFETY: `roar_block_init` initializes `raw_block` and sets `struct_size`.
        let mut raw_block = unsafe {
            roar_sys::roar_block_init(raw_block.as_mut_ptr());
            raw_block.assume_init()
        };

        // SAFETY: `ptr` is valid, `self.pcm` holds `prev_len + samples.len()` samples,
        // and `raw_block` was initialized by `roar_block_init`.
        let status = unsafe {
            roar_sys::roar_chunker_capture(
                ptr,
                self.pcm.as_ptr(),
                offset_i32,
                count_i32,
                &mut raw_block,
            )
        };
        if status != roar_sys::ROAR_OK {
            self.pcm.truncate(prev_len);
            return Err(Error::from_status(status, None));
        }

        let muted = raw_block.muted != 0;
        if muted {
            // Muted blocks are not fed into the native chunker, so keep the owned buffer aligned.
            self.pcm.truncate(prev_len);
        }

        Ok(Block {
            rms: raw_block.rms,
            level: raw_block.level,
            muted,
            piece: if raw_block.has_piece != 0 {
                Some(Piece::from_raw(raw_block.piece))
            } else {
                None
            },
        })
    }

    /// Finalizes the recording and reports whether it was silent, a single piece, or streamed.
    ///
    /// `strict` requires a sustained stretch of voiced audio before treating the recording as
    /// speech (match [`ModelInfo::strict`](crate::ModelInfo::strict): `false` for Whisper,
    /// `true` for Cohere models).
    pub fn finish(&mut self, strict: bool) -> Result<Finish> {
        let ptr = self.raw_ptr()?;
        let mut raw_finish = MaybeUninit::<roar_sys::roar_finish>::uninit();
        // SAFETY: `roar_finish_init` initializes `raw_finish` and sets `struct_size`.
        let mut raw_finish = unsafe {
            roar_sys::roar_finish_init(raw_finish.as_mut_ptr());
            raw_finish.assume_init()
        };

        // SAFETY: `ptr` is valid, `self.pcm` contains all fed samples, and `raw_finish` was initialized.
        let status = unsafe {
            roar_sys::roar_chunker_finish(
                ptr,
                self.pcm.as_ptr(),
                i32::from(strict),
                &mut raw_finish,
            )
        };
        if status != roar_sys::ROAR_OK {
            return Err(Error::from_status(status, None));
        }

        Ok(Finish {
            kind: FinishKind::from_raw(raw_finish.kind),
            start: usize::try_from(raw_finish.start).unwrap_or(0),
            end: usize::try_from(raw_finish.end).unwrap_or(0),
            tail: if raw_finish.has_tail != 0 {
                Some(Piece::from_raw(raw_finish.tail))
            } else {
                None
            },
            audio_ms: raw_finish.audio_ms,
        })
    }

    /// Returns the speech span `[start, end)` across the recording, or `None` if nothing was recorded.
    ///
    /// `strict` enables stricter speech gating matching [`ModelInfo::strict`](crate::ModelInfo::strict).
    pub fn speech_span(&self, strict: bool) -> Result<Option<(usize, usize)>> {
        let ptr = self.raw_ptr()?;
        let mut start = 0_i32;
        let mut end = 0_i32;
        // SAFETY: `ptr`, `start`, and `end` are valid pointers.
        let ok = unsafe {
            roar_sys::roar_chunker_speech_span(ptr, i32::from(strict), &mut start, &mut end)
        };
        if ok == 0 {
            Ok(None)
        } else {
            Ok(Some((
                usize::try_from(start).unwrap_or(0),
                usize::try_from(end).unwrap_or(0),
            )))
        }
    }

    /// Returns a diagnostic one-line summary of the chunker's cuts (contains no spoken words).
    pub fn describe(&self) -> Result<String> {
        let ptr = self.raw_ptr()?;
        // SAFETY: `ptr` is valid; `roar_chunker_describe` returns an allocated C string or NULL.
        let raw = unsafe { roar_sys::roar_chunker_describe(ptr) };
        // SAFETY: `raw` is transferred to us to free with `roar_string_free`.
        let owned = unsafe { OwnedCString::from_raw(raw) }
            .ok_or_else(|| Error::oom("roar_chunker_describe returned null"))?;
        Ok(owned.to_string_lossy())
    }

    /// Converts a piece emitted by this chunker into normalized, zero-padded `f32` audio.
    pub fn piece_audio(&self, piece: &Piece) -> Result<Vec<f32>> {
        pcm16_to_float(&self.pcm, piece.start, piece.end)
    }

    /// Converts a sample range `[start, end)` from this chunker's buffer into normalized, zero-padded `f32` audio.
    pub fn range_audio(&self, start: usize, end: usize) -> Result<Vec<f32>> {
        pcm16_to_float(&self.pcm, start, end)
    }
}

impl Drop for Chunker {
    fn drop(&mut self) {
        self.close();
    }
}

/// Returns the number of `f32` samples needed for `[start, end)` (at least [`MIN_PIECE_SAMPLES`](crate::MIN_PIECE_SAMPLES)).
pub fn piece_samples(start: usize, end: usize) -> Result<usize> {
    check_abi()?;
    let start_i32 =
        i32::try_from(start).map_err(|_| Error::invalid_arg("start exceeds i32::MAX"))?;
    let end_i32 = i32::try_from(end).map_err(|_| Error::invalid_arg("end exceeds i32::MAX"))?;
    if end_i32 < start_i32 {
        return Err(Error::invalid_arg("end must be >= start"));
    }
    // SAFETY: `roar_piece_samples` is a pure range-length calculation.
    Ok(unsafe { roar_sys::roar_piece_samples(start_i32, end_i32) })
}

/// Converts `pcm[start..end]` to normalized `f32` (`/ 32768.0`) and pads with zeros up to at least
/// [`MIN_PIECE_SAMPLES`](crate::MIN_PIECE_SAMPLES).
pub fn pcm16_to_float(pcm: &[i16], start: usize, end: usize) -> Result<Vec<f32>> {
    let cap = piece_samples(start, end)?;
    let mut out = vec![0.0_f32; cap];
    pcm16_to_float_into(pcm, start, end, &mut out)?;
    Ok(out)
}

/// Converts `pcm[start..end]` into `out`, zero-padding any remaining elements up to `out.len()`.
pub fn pcm16_to_float_into(pcm: &[i16], start: usize, end: usize, out: &mut [f32]) -> Result<()> {
    check_abi()?;
    if start > end || end > pcm.len() {
        return Err(Error::invalid_arg("PCM slice range out of bounds"));
    }
    let start_i32 =
        i32::try_from(start).map_err(|_| Error::invalid_arg("start exceeds i32::MAX"))?;
    let end_i32 = i32::try_from(end).map_err(|_| Error::invalid_arg("end exceeds i32::MAX"))?;
    if end - start > out.len() {
        return Err(Error::invalid_arg("output buffer smaller than piece range"));
    }
    // SAFETY: `start..end` is verified in-bounds of `pcm`, and `out` has capacity >= `end - start`.
    let status = unsafe {
        roar_sys::roar_pcm16_to_float(
            pcm.as_ptr(),
            start_i32,
            end_i32,
            out.as_mut_ptr(),
            out.len(),
        )
    };
    if status != roar_sys::ROAR_OK {
        return Err(Error::from_status(status, None));
    }
    Ok(())
}
