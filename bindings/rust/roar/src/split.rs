use core::marker::PhantomData;
use core::mem::MaybeUninit;
use core::ptr::{self, NonNull};
use core::slice;

use crate::check_abi;
use crate::chunker::Piece;
use crate::error::{Error, Result};

/// One piece returned by [`Pieces::get`] or iteration over [`Pieces`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SplitPiece<'p> {
    /// Range and cut metadata for this piece.
    pub piece: Piece,
    /// Normalized 16 kHz mono audio for this piece (at least [`MIN_PIECE_SAMPLES`](crate::MIN_PIECE_SAMPLES) samples).
    ///
    /// Pieces shorter than 1.1 s (`MIN_PIECE_SAMPLES`) are zero-padded, so `samples.len()` can be
    /// longer than `piece.end - piece.start`.
    pub samples: &'p [f32],
}

/// Offline split pieces borrowing the input `samples` slice.
///
/// Empty input produces `0` pieces (`is_empty() == true`). Non-empty pieces at least
/// [`MIN_PIECE_SAMPLES`](crate::MIN_PIECE_SAMPLES) (1.1 s) long borrow directly into the caller's
/// `samples` slice; shorter pieces are zero-padded to `MIN_PIECE_SAMPLES` in memory owned by
/// `Pieces`, so `SplitPiece::samples.len()` can be longer than `piece.end - piece.start`.
///
/// # Lifetime safety
///
/// Using `Pieces<'a>` while `samples` stays alive compiles:
///
/// ```
/// let samples = vec![0.0_f32; 16_000];
/// let pieces = roar::split(&samples, false).unwrap();
/// let slice = pieces.get(0).unwrap().samples;
/// assert!(!slice.is_empty());
/// ```
///
/// `Pieces<'a>` borrows the input slice and cannot outlive it:
///
/// ```compile_fail,E0597
/// let pieces = {
///     let samples = vec![0.0_f32; 16_000];
///     roar::split(&samples, false).unwrap()
/// };
/// drop(pieces);
/// ```
///
/// Audio slices borrowed from [`Pieces::get`] cannot outlive the `Pieces` container:
///
/// ```compile_fail,E0597
/// let samples = vec![0.0_f32; 16_000];
/// let slice = {
///     let pieces = roar::split(&samples, false).unwrap();
///     pieces.get(0).unwrap().samples
/// };
/// let _ = slice.len();
/// ```
pub struct Pieces<'a> {
    ptr: NonNull<roar_sys::roar_pieces>,
    _samples: PhantomData<&'a [f32]>,
}

// SAFETY: `roar_pieces` is immutable after creation and only accessed via `const` getters
// and freed on drop, while `&'a [f32]` is `Send`. Moving `Pieces<'a>` across threads is safe.
unsafe impl Send for Pieces<'_> {}

impl std::fmt::Debug for Pieces<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Pieces").field("len", &self.len()).finish()
    }
}

impl<'a> Pieces<'a> {
    /// Returns the number of pieces.
    pub fn len(&self) -> usize {
        // SAFETY: `self.ptr` is a live `roar_pieces` handle.
        let n = unsafe { roar_sys::roar_pieces_count(self.ptr.as_ptr()) };
        usize::try_from(n).unwrap_or(0)
    }

    /// Returns `true` if there are no pieces.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns the piece and audio slice at `index`, or `None` if out of bounds.
    ///
    /// The returned slice borrows `&self` so it cannot outlive either `Pieces` (which owns
    /// padded short pieces) or the underlying input slice `'a`.
    pub fn get(&self, index: usize) -> Option<SplitPiece<'_>> {
        let idx = i32::try_from(index).ok()?;
        let mut raw_piece = MaybeUninit::<roar_sys::roar_piece>::uninit();
        let mut pcm_ptr: *const f32 = ptr::null();
        let mut count: usize = 0;

        // SAFETY: `self.ptr` is live and all out-pointers are valid writable locations.
        let status = unsafe {
            roar_sys::roar_pieces_get(
                self.ptr.as_ptr(),
                idx,
                raw_piece.as_mut_ptr(),
                &mut pcm_ptr,
                &mut count,
            )
        };
        if status != roar_sys::ROAR_OK {
            return None;
        }
        // SAFETY: `roar_pieces_get` succeeded and initialized `raw_piece`.
        let piece = Piece::from_raw(unsafe { raw_piece.assume_init() });
        let samples = if count == 0 {
            &[]
        } else if pcm_ptr.is_null() {
            return None;
        } else {
            // SAFETY: `roar_pieces_get` guarantees `pcm_ptr` points to `count` valid `f32`
            // samples living either in the borrowed input `'a` or inside `self.ptr`.
            // Since `&self` has lifetime `<= 'a`, the slice cannot outlive either backing buffer.
            unsafe { slice::from_raw_parts(pcm_ptr, count) }
        };
        Some(SplitPiece { piece, samples })
    }

    /// Returns an iterator over all pieces in order.
    pub fn iter(&self) -> PiecesIter<'_> {
        PiecesIter {
            pieces: self,
            index: 0,
            len: self.len(),
        }
    }
}

impl Drop for Pieces<'_> {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` was created by `roar_split` and is freed exactly once here.
        unsafe { roar_sys::roar_pieces_free(self.ptr.as_ptr()) };
    }
}

/// Iterator over the pieces of a [`Pieces`] collection.
pub struct PiecesIter<'p> {
    pieces: &'p Pieces<'p>,
    index: usize,
    len: usize,
}

impl<'p> Iterator for PiecesIter<'p> {
    type Item = SplitPiece<'p>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.index >= self.len {
            return None;
        }
        let item = self.pieces.get(self.index);
        self.index += 1;
        item
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.len.saturating_sub(self.index);
        (rem, Some(rem))
    }
}

impl ExactSizeIterator for PiecesIter<'_> {}

impl<'b, 'a> IntoIterator for &'b Pieces<'a> {
    type Item = SplitPiece<'b>;
    type IntoIter = PiecesIter<'b>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

/// Splits a finished 16 kHz mono recording into pieces of at most 30 seconds.
///
/// `strict` enables stricter speech detection (match [`ModelInfo::strict`](crate::ModelInfo::strict):
/// `false` for Whisper and Parakeet, `true` for Cohere models).
///
/// Empty audio returns `0` pieces. Any piece shorter than
/// [`MIN_PIECE_SAMPLES`](crate::MIN_PIECE_SAMPLES) (1.1 s) is padded with trailing zeros inside
/// [`Pieces`], so its audio slice can be longer than `piece.end - piece.start`.
///
/// The returned [`Pieces`] borrows `samples` for its entire lifetime.
pub fn split<'a>(samples: &'a [f32], strict: bool) -> Result<Pieces<'a>> {
    check_abi()?;
    let mut raw: *mut roar_sys::roar_pieces = ptr::null_mut();
    // SAFETY: `samples` is valid for `samples.len()` elements and remains borrowed for `'a`.
    let status = unsafe {
        roar_sys::roar_split(samples.as_ptr(), samples.len(), i32::from(strict), &mut raw)
    };
    if status != roar_sys::ROAR_OK {
        return Err(Error::from_status(status, None));
    }
    let ptr =
        NonNull::new(raw).ok_or_else(|| Error::failed("roar_split succeeded but returned null"))?;
    Ok(Pieces {
        ptr,
        _samples: PhantomData,
    })
}
