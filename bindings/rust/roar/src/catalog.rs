use core::ffi::{c_char, CStr};
use core::mem::{size_of, MaybeUninit};

use crate::check_abi;
use crate::error::{to_cstring, Error, Result};

/// Metadata for a catalog model or a loaded model (Draft 7 shared engine contract, Section 1).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelInfo {
    /// Short model identifier (or file stem for a non-catalog file).
    pub id: String,
    /// Human-readable display name.
    pub name: String,
    /// Model family (for example `"whisper"`, `"parakeet"`, `"cohere"`).
    pub family: String,
    /// SPDX license identifier (empty for unknown non-catalog files).
    pub license: String,
    /// Rough RAM footprint in bytes while loaded (`0` if unknown).
    pub memory_bytes: u64,
    /// Installed GGUF file name.
    pub file_name: String,
    /// File size in bytes.
    pub size: u64,
    /// Expected SHA-256 hex digest.
    pub sha256: String,
    /// Download URL.
    pub url: String,
    /// Whether this model runs on a GPU where available.
    pub gpu: bool,
    /// Whether this model accepts hints.
    pub hints: bool,
    /// Whether this model requires strict speech gating to avoid hallucinating on silence.
    pub strict: bool,
    /// Whether the encoder runs on a Hexagon NPU where available.
    pub npu: bool,
}

impl ModelInfo {
    /// Returns the number of models in the built-in catalog.
    pub fn count() -> Result<usize> {
        model_count()
    }

    /// Returns the catalog entry at `index`.
    pub fn at(index: usize) -> Result<Self> {
        model_at(index)
    }

    /// Looks up a catalog entry by its short `id`.
    pub fn find(id: &str) -> Result<Self> {
        model_find(id)
    }

    /// Returns all entries in the built-in catalog in catalog order.
    pub fn all() -> Result<Vec<Self>> {
        models()
    }

    pub(crate) fn from_raw(raw: &roar_sys::roar_model_info) -> Result<Self> {
        // SAFETY: `roar_model_at`, `roar_model_find`, and `roar_get_model_info` populate valid
        // NUL-terminated UTF-8 pointers (or NULL for optional fields). Copy them into owned Strings.
        unsafe {
            Ok(Self {
                id: opt_str(raw.id),
                name: opt_str(raw.name),
                family: opt_str(raw.family),
                license: opt_str(raw.license),
                memory_bytes: raw.memory_bytes,
                file_name: opt_str(raw.file_name),
                size: raw.size,
                sha256: opt_str(raw.sha256),
                url: opt_str(raw.url),
                gpu: raw.gpu != 0,
                hints: raw.hints != 0,
                strict: raw.strict != 0,
                npu: raw.npu != 0,
            })
        }
    }
}

unsafe fn opt_str(ptr: *const c_char) -> String {
    if ptr.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned()
    }
}

fn init_raw_model_info() -> roar_sys::roar_model_info {
    let mut info = MaybeUninit::<roar_sys::roar_model_info>::uninit();
    // SAFETY: `roar_model_info_init` initializes all fields and sets `struct_size`.
    unsafe {
        roar_sys::roar_model_info_init(info.as_mut_ptr(), size_of::<roar_sys::roar_model_info>());
        info.assume_init()
    }
}

/// Returns the number of models in Roar's built-in catalog.
pub fn model_count() -> Result<usize> {
    check_abi()?;
    // SAFETY: `roar_model_count` takes no arguments and returns a non-negative count.
    let count = unsafe { roar_sys::roar_model_count() };
    usize::try_from(count)
        .map_err(|_| Error::internal("roar_model_count returned a negative value"))
}

/// Returns the catalog model at `index`.
pub fn model_at(index: usize) -> Result<ModelInfo> {
    check_abi()?;
    let idx = i32::try_from(index).map_err(|_| Error::invalid_use("model index out of range"))?;
    let mut raw = init_raw_model_info();
    // SAFETY: `raw` was initialized with `roar_model_info_init` to its full size.
    let status = unsafe { roar_sys::roar_model_at(idx, &mut raw) };
    if status != roar_sys::ROAR_OK {
        return Err(Error::from_status(status));
    }
    ModelInfo::from_raw(&raw)
}

/// Finds a catalog model by its short `id`.
pub fn model_find(id: &str) -> Result<ModelInfo> {
    check_abi()?;
    let c_id = to_cstring(id)?;
    let mut raw = init_raw_model_info();
    // SAFETY: `c_id` is NUL-terminated and `raw` was initialized via `roar_model_info_init`.
    let status = unsafe { roar_sys::roar_model_find(c_id.as_ptr(), &mut raw) };
    if status != roar_sys::ROAR_OK {
        return Err(Error::from_status(status));
    }
    ModelInfo::from_raw(&raw)
}

/// Returns every entry in Roar's built-in model catalog.
pub fn models() -> Result<Vec<ModelInfo>> {
    let count = model_count()?;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        out.push(model_at(i)?);
    }
    Ok(out)
}
