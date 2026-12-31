//! Reading and writing 16 kHz mono WAV audio.

use core::ffi::c_char;

use crate::check_abi;
use crate::error::{opt_cstr_to_string, Error, ErrorKind, Result};

const ERR_BUF_LEN: usize = 256;

/// Returns the number of samples in a 16 kHz mono WAV buffer (16-bit PCM or 32-bit float).
pub fn samples(bytes: &[u8]) -> Result<usize> {
    check_abi()?;
    let mut err_buf = [0 as c_char; ERR_BUF_LEN];
    // SAFETY: `bytes` and `err_buf` are valid for their respective lengths; `roar_wav_samples`
    // writes at most `ERR_BUF_LEN` bytes (including a trailing NUL) into `err_buf`.
    let n = unsafe {
        roar_sys::roar_wav_samples(
            bytes.as_ptr(),
            bytes.len(),
            err_buf.as_mut_ptr(),
            err_buf.len(),
        )
    };
    if n < 0 {
        // SAFETY: `roar_wav_samples` always NUL-terminates `err_buf` when `error_size > 0`.
        let detail = unsafe { opt_cstr_to_string(err_buf.as_ptr()) };
        return Err(Error::new(ErrorKind::Input, detail));
    }
    usize::try_from(n)
        .map_err(|_| Error::new(ErrorKind::Input, Some("sample count overflow".into())))
}

/// Decodes a 16 kHz mono WAV buffer (16-bit PCM or 32-bit float) into normalized `f32` samples.
pub fn read(bytes: &[u8]) -> Result<Vec<f32>> {
    let count = samples(bytes)?;
    let mut out = vec![0.0_f32; count];
    let mut err_buf = [0 as c_char; ERR_BUF_LEN];
    // SAFETY: `bytes`, `out`, and `err_buf` are valid for their lengths; `out` has capacity `count`.
    let status = unsafe {
        roar_sys::roar_wav_read(
            bytes.as_ptr(),
            bytes.len(),
            out.as_mut_ptr(),
            out.len(),
            err_buf.as_mut_ptr(),
            err_buf.len(),
        )
    };
    if status != roar_sys::ROAR_OK {
        // SAFETY: `roar_wav_read` always NUL-terminates `err_buf` when `error_size > 0`.
        let detail = unsafe { opt_cstr_to_string(err_buf.as_ptr()) };
        return Err(Error::from_status_with_detail(status, detail));
    }
    Ok(out)
}

/// Returns the byte size of a 16-bit PCM WAV containing `count` samples.
pub fn size_pcm16(count: usize) -> Result<usize> {
    check_abi()?;
    // SAFETY: `roar_wav_size_pcm16` is a pure size calculation.
    let size = unsafe { roar_sys::roar_wav_size_pcm16(count) };
    if size == 0 {
        return Err(Error::invalid_use("WAV size exceeds 4 GiB format limit"));
    }
    Ok(size)
}

/// Encodes `f32` samples as a 16 kHz mono 16-bit PCM WAV file in memory.
pub fn write_pcm16(samples: &[f32]) -> Result<Vec<u8>> {
    let size = size_pcm16(samples.len())?;
    let mut out = vec![0_u8; size];
    // SAFETY: `samples` and `out` are valid for their lengths and `out.len() == size_pcm16(samples.len())`.
    let status = unsafe {
        roar_sys::roar_wav_write_pcm16(samples.as_ptr(), samples.len(), out.as_mut_ptr(), out.len())
    };
    if status != roar_sys::ROAR_OK {
        return Err(Error::from_status(status));
    }
    Ok(out)
}
