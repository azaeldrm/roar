use core::ffi::{c_char, CStr};
use core::mem::{size_of, MaybeUninit};

use crate::check_abi;
use crate::engine::Backend;
use crate::error::{to_cstring, Error, Result};

/// Metadata for one GGUF model entry in Roar's built-in catalog.
///
/// All string fields borrow static data embedded in the Roar library.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelInfo {
    /// Short model identifier (for example `"whisper"` or `"nano"`).
    pub id: &'static str,
    /// Human-readable display name.
    pub name: &'static str,
    /// Installed GGUF file name.
    pub file_name: &'static str,
    /// File size in bytes.
    pub size: u64,
    /// Expected SHA-256 hex digest.
    pub sha256: &'static str,
    /// Download URL.
    pub url: &'static str,
    /// Whether this model runs on a GPU where available.
    pub gpu: bool,
    /// Whether this model accepts hints.
    pub hints: bool,
    /// Whether this model requires strict speech gating to avoid hallucinating on silence.
    pub strict: bool,
    /// Whether the encoder runs on a Hexagon NPU where available.
    pub npu: bool,
    /// Decoder backend used when running on Hexagon.
    pub npu_decoder: Backend,
    /// GPU backend used without NPU.
    pub gpu_backend: Backend,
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

    fn from_raw(raw: &roar_sys::roar_model_info) -> Result<Self> {
        // SAFETY: Strings returned by `roar_model_at` / `roar_model_find` point into static
        // constant storage inside the native library and live for the lifetime of the process.
        unsafe {
            Ok(Self {
                id: static_cstr(raw.id)?,
                name: static_cstr(raw.name)?,
                file_name: static_cstr(raw.file_name)?,
                size: raw.size,
                sha256: static_cstr(raw.sha256)?,
                url: static_cstr(raw.url)?,
                gpu: raw.gpu != 0,
                hints: raw.hints != 0,
                strict: raw.strict != 0,
                npu: raw.npu != 0,
                npu_decoder: Backend::from_raw(raw.npu_decoder),
                gpu_backend: Backend::from_raw(raw.gpu_backend),
            })
        }
    }
}

unsafe fn static_cstr(ptr: *const c_char) -> Result<&'static str> {
    if ptr.is_null() {
        return Err(Error::failed("catalog returned a null string pointer"));
    }
    // SAFETY: Caller guarantees `ptr` points to a valid NUL-terminated static UTF-8 string.
    unsafe { CStr::from_ptr(ptr) }
        .to_str()
        .map_err(|_| Error::failed("catalog string is not valid UTF-8"))
}

fn init_raw_model_info() -> roar_sys::roar_model_info {
    let mut info = MaybeUninit::<roar_sys::roar_model_info>::uninit();
    // SAFETY: `roar_model_info_init_sized` initializes the entire `roar_model_info` buffer
    // up to `size_of::<roar_model_info>()` bytes and sets `struct_size`.
    unsafe {
        roar_sys::roar_model_info_init_sized(
            info.as_mut_ptr(),
            size_of::<roar_sys::roar_model_info>(),
        );
        info.assume_init()
    }
}

/// Returns the number of models in Roar's built-in catalog.
pub fn model_count() -> Result<usize> {
    check_abi()?;
    // SAFETY: `roar_model_count` takes no arguments and returns a non-negative count.
    let count = unsafe { roar_sys::roar_model_count() };
    usize::try_from(count).map_err(|_| Error::failed("roar_model_count returned a negative value"))
}

/// Returns the catalog model at `index`.
pub fn model_at(index: usize) -> Result<ModelInfo> {
    check_abi()?;
    let idx = i32::try_from(index).map_err(|_| Error::invalid_arg("model index out of range"))?;
    let mut raw = init_raw_model_info();
    // SAFETY: `raw` was initialized with `roar_model_info_init_sized` to its full size.
    let status = unsafe { roar_sys::roar_model_at(idx, &mut raw) };
    if status != roar_sys::ROAR_OK {
        return Err(Error::from_status(status, None));
    }
    ModelInfo::from_raw(&raw)
}

/// Finds a catalog model by its short `id`.
pub fn model_find(id: &str) -> Result<ModelInfo> {
    check_abi()?;
    let c_id = to_cstring(id)?;
    let mut raw = init_raw_model_info();
    // SAFETY: `c_id` is NUL-terminated and `raw` was initialized via `roar_model_info_init_sized`.
    let status = unsafe { roar_sys::roar_model_find(c_id.as_ptr(), &mut raw) };
    if status != roar_sys::ROAR_OK {
        return Err(Error::from_status(status, None));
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
