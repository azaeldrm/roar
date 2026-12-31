pub mod kv;
pub mod quant;

pub use kv::{
    GgmlType, GgufArray, GgufMeta, GgufValue, TensorInfo, GGUF_DEFAULT_ALIGNMENT, GGUF_MAGIC,
};

use std::collections::HashMap;
use std::fs::File;
use std::io;
use std::path::Path;

use crate::error::{RoarError, RoarResult};

const MAX_ARRAY_DEPTH: usize = 16;
const MAX_TENSOR_DIMS: usize = 16;

/// Read-only memory-mapped file backing zero-copy GGUF tensor access.
#[cfg(unix)]
pub struct MmapFile {
    ptr: *mut std::ffi::c_void,
    len: usize,
}

#[cfg(unix)]
unsafe impl Send for MmapFile {}
#[cfg(unix)]
unsafe impl Sync for MmapFile {}

#[cfg(unix)]
impl MmapFile {
    pub fn open(path: &Path) -> RoarResult<Self> {
        use std::os::unix::io::AsRawFd;

        const PROT_READ: i32 = 1;
        const MAP_PRIVATE: i32 = 2;
        const MAP_FAILED: *mut std::ffi::c_void = !0usize as *mut std::ffi::c_void;

        unsafe extern "C" {
            fn mmap(
                addr: *mut std::ffi::c_void,
                len: usize,
                prot: i32,
                flags: i32,
                fd: i32,
                offset: i64,
            ) -> *mut std::ffi::c_void;
            fn munmap(addr: *mut std::ffi::c_void, len: usize) -> i32;
        }
        // Silence unused lint inside impl block if drop calls its own extern.
        let _ = munmap as unsafe extern "C" fn(*mut std::ffi::c_void, usize) -> i32;

        let file = File::open(path).map_err(|e| {
            if e.kind() == io::ErrorKind::NotFound {
                RoarError::file_not_found(format!("{}: {e}", path.display()))
            } else {
                RoarError::bad_file(format!("{}: {e}", path.display()))
            }
        })?;

        let meta = file
            .metadata()
            .map_err(|e| RoarError::bad_file(format!("{}: {e}", path.display())))?;
        if !meta.is_file() {
            return Err(RoarError::bad_file(format!(
                "{}: path is not a regular file",
                path.display()
            )));
        }
        let len_u64 = meta.len();
        if len_u64 == 0 {
            return Err(RoarError::bad_file(format!(
                "{}: empty file",
                path.display()
            )));
        }
        let len = usize::try_from(len_u64)
            .map_err(|_| RoarError::bad_file(format!("{}: file too large", path.display())))?;

        let ptr = unsafe {
            mmap(
                std::ptr::null_mut(),
                len,
                PROT_READ,
                MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        if ptr == MAP_FAILED || ptr.is_null() {
            let err = io::Error::last_os_error();
            return Err(RoarError::bad_file(format!(
                "{}: mmap failed: {err}",
                path.display()
            )));
        }
        Ok(Self { ptr, len })
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        if self.len == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.len) }
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

#[cfg(unix)]
impl Drop for MmapFile {
    fn drop(&mut self) {
        unsafe extern "C" {
            fn munmap(addr: *mut std::ffi::c_void, len: usize) -> i32;
        }
        if !self.ptr.is_null() && self.len > 0 {
            unsafe {
                let _ = munmap(self.ptr, self.len);
            }
            self.ptr = std::ptr::null_mut();
            self.len = 0;
        }
    }
}

#[cfg(not(unix))]
pub struct MmapFile {
    data: Vec<u8>,
}

#[cfg(not(unix))]
impl MmapFile {
    pub fn open(path: &Path) -> RoarResult<Self> {
        let meta = std::fs::metadata(path).map_err(|e| {
            if e.kind() == io::ErrorKind::NotFound {
                RoarError::file_not_found(format!("{}: {e}", path.display()))
            } else {
                RoarError::bad_file(format!("{}: {e}", path.display()))
            }
        })?;
        if !meta.is_file() {
            return Err(RoarError::bad_file(format!(
                "{}: path is not a regular file",
                path.display()
            )));
        }
        if meta.len() == 0 {
            return Err(RoarError::bad_file(format!(
                "{}: empty file",
                path.display()
            )));
        }
        let data = std::fs::read(path).map_err(|e| {
            if e.kind() == io::ErrorKind::NotFound {
                RoarError::file_not_found(format!("{}: {e}", path.display()))
            } else {
                RoarError::bad_file(format!("{}: {e}", path.display()))
            }
        })?;
        Ok(Self { data })
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        &self.data
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.data.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }
}

impl std::fmt::Debug for MmapFile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MmapFile")
            .field("len", &self.len())
            .finish()
    }
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    #[inline]
    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    #[inline]
    fn read_bytes(&mut self, n: usize) -> RoarResult<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| RoarError::bad_file("gguf: cursor overflow"))?;
        if end > self.data.len() {
            return Err(RoarError::bad_file(format!(
                "gguf: unexpected EOF at offset {} (need {n} bytes, have {})",
                self.pos,
                self.remaining()
            )));
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    #[inline]
    fn read_u8(&mut self) -> RoarResult<u8> {
        Ok(self.read_bytes(1)?[0])
    }

    #[inline]
    fn read_i8(&mut self) -> RoarResult<i8> {
        Ok(self.read_u8()? as i8)
    }

    #[inline]
    fn read_u16(&mut self) -> RoarResult<u16> {
        let b = self.read_bytes(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    #[inline]
    fn read_i16(&mut self) -> RoarResult<i16> {
        let b = self.read_bytes(2)?;
        Ok(i16::from_le_bytes([b[0], b[1]]))
    }

    #[inline]
    fn read_u32(&mut self) -> RoarResult<u32> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    #[inline]
    fn read_i32(&mut self) -> RoarResult<i32> {
        let b = self.read_bytes(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    #[inline]
    fn read_u64(&mut self) -> RoarResult<u64> {
        let b = self.read_bytes(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    #[inline]
    fn read_i64(&mut self) -> RoarResult<i64> {
        let b = self.read_bytes(8)?;
        Ok(i64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    #[inline]
    fn read_f32(&mut self) -> RoarResult<f32> {
        let b = self.read_bytes(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    #[inline]
    fn read_f64(&mut self) -> RoarResult<f64> {
        let b = self.read_bytes(8)?;
        Ok(f64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    #[inline]
    fn read_bool(&mut self) -> RoarResult<bool> {
        match self.read_u8()? {
            0 => Ok(false),
            1 => Ok(true),
            v => Err(RoarError::bad_file(format!("gguf: invalid bool byte {v}"))),
        }
    }

    fn read_string(&mut self) -> RoarResult<String> {
        let len_u64 = self.read_u64()?;
        let len = usize::try_from(len_u64)
            .map_err(|_| RoarError::bad_file("gguf: string length overflow"))?;
        let bytes = self.read_bytes(len)?;
        let s = std::str::from_utf8(bytes)
            .map_err(|e| RoarError::bad_file(format!("gguf: invalid UTF-8 string: {e}")))?;
        Ok(s.to_owned())
    }

    fn check_array_count(&self, count_u64: u64, min_elem_bytes: usize) -> RoarResult<usize> {
        let count = usize::try_from(count_u64)
            .map_err(|_| RoarError::bad_file("gguf: array length overflow"))?;
        if min_elem_bytes > 0 && count > self.remaining() / min_elem_bytes {
            return Err(RoarError::bad_file(format!(
                "gguf: array length {count} exceeds remaining {} bytes",
                self.remaining()
            )));
        }
        Ok(count)
    }

    fn read_array(&mut self, depth: usize) -> RoarResult<GgufArray> {
        if depth >= MAX_ARRAY_DEPTH {
            return Err(RoarError::bad_file("gguf: array nesting depth exceeded"));
        }
        let elem_type = self.read_u32()?;
        let count_u64 = self.read_u64()?;
        match elem_type {
            0 => {
                let n = self.check_array_count(count_u64, 1)?;
                let bytes = self.read_bytes(n)?;
                Ok(GgufArray::U8(bytes.to_vec()))
            }
            1 => {
                let n = self.check_array_count(count_u64, 1)?;
                let bytes = self.read_bytes(n)?;
                let mut v = Vec::with_capacity(n);
                for &b in bytes {
                    v.push(b as i8);
                }
                Ok(GgufArray::I8(v))
            }
            2 => {
                let n = self.check_array_count(count_u64, 2)?;
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(self.read_u16()?);
                }
                Ok(GgufArray::U16(v))
            }
            3 => {
                let n = self.check_array_count(count_u64, 2)?;
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(self.read_i16()?);
                }
                Ok(GgufArray::I16(v))
            }
            4 => {
                let n = self.check_array_count(count_u64, 4)?;
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(self.read_u32()?);
                }
                Ok(GgufArray::U32(v))
            }
            5 => {
                let n = self.check_array_count(count_u64, 4)?;
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(self.read_i32()?);
                }
                Ok(GgufArray::I32(v))
            }
            6 => {
                let n = self.check_array_count(count_u64, 4)?;
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(self.read_f32()?);
                }
                Ok(GgufArray::F32(v))
            }
            7 => {
                let n = self.check_array_count(count_u64, 1)?;
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(self.read_bool()?);
                }
                Ok(GgufArray::Bool(v))
            }
            8 => {
                let n = self.check_array_count(count_u64, 8)?;
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(self.read_string()?);
                }
                Ok(GgufArray::String(v))
            }
            9 => {
                let n = self.check_array_count(count_u64, 12)?;
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(GgufValue::Array(self.read_array(depth + 1)?));
                }
                Ok(GgufArray::Nested(v))
            }
            10 => {
                let n = self.check_array_count(count_u64, 8)?;
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(self.read_u64()?);
                }
                Ok(GgufArray::U64(v))
            }
            11 => {
                let n = self.check_array_count(count_u64, 8)?;
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(self.read_i64()?);
                }
                Ok(GgufArray::I64(v))
            }
            12 => {
                let n = self.check_array_count(count_u64, 8)?;
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(self.read_f64()?);
                }
                Ok(GgufArray::F64(v))
            }
            other => Err(RoarError::bad_file(format!(
                "gguf: unknown array element type {other}"
            ))),
        }
    }

    fn read_value(&mut self, type_id: u32, depth: usize) -> RoarResult<GgufValue> {
        match type_id {
            0 => Ok(GgufValue::U8(self.read_u8()?)),
            1 => Ok(GgufValue::I8(self.read_i8()?)),
            2 => Ok(GgufValue::U16(self.read_u16()?)),
            3 => Ok(GgufValue::I16(self.read_i16()?)),
            4 => Ok(GgufValue::U32(self.read_u32()?)),
            5 => Ok(GgufValue::I32(self.read_i32()?)),
            6 => Ok(GgufValue::F32(self.read_f32()?)),
            7 => Ok(GgufValue::Bool(self.read_bool()?)),
            8 => Ok(GgufValue::String(self.read_string()?)),
            9 => Ok(GgufValue::Array(self.read_array(depth)?)),
            10 => Ok(GgufValue::U64(self.read_u64()?)),
            11 => Ok(GgufValue::I64(self.read_i64()?)),
            12 => Ok(GgufValue::F64(self.read_f64()?)),
            other => Err(RoarError::bad_file(format!(
                "gguf: unknown value type {other}"
            ))),
        }
    }
}

fn align_up(offset: usize, alignment: usize) -> RoarResult<usize> {
    let rem = offset % alignment;
    if rem == 0 {
        Ok(offset)
    } else {
        offset
            .checked_add(alignment - rem)
            .ok_or_else(|| RoarError::bad_file("gguf: alignment overflow"))
    }
}

/// Zero-copy GGUF v2/v3 reader backed by an OS memory mapping.
#[derive(Debug)]
pub struct GgufFile {
    version: u32,
    alignment: usize,
    data_offset: usize,
    kv: HashMap<String, GgufValue>,
    kv_order: Vec<String>,
    tensors: Vec<TensorInfo>,
    tensor_map: HashMap<String, usize>,
    mmap: MmapFile,
}

impl GgufFile {
    pub fn open(path: &Path) -> RoarResult<Self> {
        let mmap = MmapFile::open(path)?;
        let bytes = mmap.as_slice();
        let mut cursor = Cursor::new(bytes);

        let magic = cursor.read_bytes(4)?;
        if magic != GGUF_MAGIC {
            return Err(RoarError::bad_file("gguf: bad magic"));
        }

        let version = cursor.read_u32()?;
        if version != 2 && version != 3 {
            return Err(RoarError::bad_file(format!(
                "gguf: unsupported version {version} (expected 2 or 3)"
            )));
        }

        let n_tensors_u64 = cursor.read_u64()?;
        let n_kv_u64 = cursor.read_u64()?;

        // Guard pre-allocation against corrupted headers.
        // Minimum KV entry: 8B key len + 4B value type + 1B min value = 13 bytes.
        let n_kv = usize::try_from(n_kv_u64)
            .map_err(|_| RoarError::bad_file("gguf: n_kv overflow"))?;
        if n_kv > cursor.remaining() / 13 {
            return Err(RoarError::bad_file("gguf: n_kv exceeds file size"));
        }

        let mut kv = HashMap::with_capacity(n_kv);
        let mut kv_order = Vec::with_capacity(n_kv);
        for _ in 0..n_kv {
            let key = cursor.read_string()?;
            let value_type = cursor.read_u32()?;
            let value = cursor.read_value(value_type, 0)?;
            if !kv.contains_key(&key) {
                kv_order.push(key.clone());
            }
            kv.insert(key, value);
        }

        // Minimum tensor descriptor: 8B name len + 4B n_dims + 4B dtype + 8B offset = 24 bytes.
        let n_tensors = usize::try_from(n_tensors_u64)
            .map_err(|_| RoarError::bad_file("gguf: n_tensors overflow"))?;
        if n_tensors > cursor.remaining() / 24 {
            return Err(RoarError::bad_file("gguf: n_tensors exceeds file size"));
        }

        let mut tensors = Vec::with_capacity(n_tensors);
        let mut tensor_map = HashMap::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let name = cursor.read_string()?;
            if name.is_empty() {
                return Err(RoarError::bad_file("gguf: empty tensor name"));
            }
            let n_dims = cursor.read_u32()? as usize;
            if n_dims > MAX_TENSOR_DIMS {
                return Err(RoarError::bad_file(format!(
                    "gguf: tensor '{name}' has too many dims ({n_dims})"
                )));
            }
            if n_dims > cursor.remaining() / 8 {
                return Err(RoarError::bad_file(format!(
                    "gguf: tensor '{name}' dims exceed remaining bytes"
                )));
            }
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(cursor.read_u64()?);
            }
            let dtype = GgmlType::from_u32(cursor.read_u32()?);
            let offset = cursor.read_u64()?;
            let nbytes = dtype.tensor_bytes(&dims)?;

            let idx = tensors.len();
            if tensor_map.insert(name.clone(), idx).is_some() {
                return Err(RoarError::bad_file(format!(
                    "gguf: duplicate tensor name '{name}'"
                )));
            }
            tensors.push(TensorInfo {
                name,
                dims,
                dtype,
                offset,
                nbytes,
            });
        }

        let alignment = match kv.get("general.alignment") {
            Some(GgufValue::U32(a)) => {
                let a = *a as usize;
                if a == 0 || !a.is_power_of_two() {
                    return Err(RoarError::bad_file(format!(
                        "gguf: invalid general.alignment {a}"
                    )));
                }
                a
            }
            Some(_) => {
                return Err(RoarError::bad_file(
                    "gguf: general.alignment must be u32",
                ));
            }
            None => GGUF_DEFAULT_ALIGNMENT,
        };

        let data_offset = align_up(cursor.pos, alignment)?;
        let file_len = bytes.len();
        if !tensors.is_empty() && data_offset > file_len {
            return Err(RoarError::bad_file(format!(
                "gguf: data_offset {data_offset} exceeds file length {file_len}"
            )));
        }

        for t in &tensors {
            let rel = usize::try_from(t.offset)
                .map_err(|_| RoarError::bad_file(format!("gguf: tensor '{}' offset overflow", t.name)))?;
            let start = data_offset.checked_add(rel).ok_or_else(|| {
                RoarError::bad_file(format!("gguf: tensor '{}' start overflow", t.name))
            })?;
            let end = start.checked_add(t.nbytes).ok_or_else(|| {
                RoarError::bad_file(format!("gguf: tensor '{}' end overflow", t.name))
            })?;
            if end > file_len {
                return Err(RoarError::bad_file(format!(
                    "gguf: tensor '{}' [{start}..{end}] exceeds file length {file_len}",
                    t.name
                )));
            }
        }

        Ok(Self {
            version,
            alignment,
            data_offset,
            kv,
            kv_order,
            tensors,
            tensor_map,
            mmap,
        })
    }

    #[inline]
    pub fn version(&self) -> u32 {
        self.version
    }

    #[inline]
    pub fn alignment(&self) -> usize {
        self.alignment
    }

    #[inline]
    pub fn data_offset(&self) -> usize {
        self.data_offset
    }

    #[inline]
    pub fn file_len(&self) -> usize {
        self.mmap.len()
    }

    #[inline]
    pub fn kv_keys(&self) -> &[String] {
        &self.kv_order
    }

    #[inline]
    pub fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }

    #[inline]
    pub fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        self.tensor_map.get(name).map(|&idx| &self.tensors[idx])
    }

    pub fn tensor_bytes(&self, name: &str) -> RoarResult<&[u8]> {
        let info = self
            .tensor_info(name)
            .ok_or_else(|| RoarError::bad_file(format!("gguf: missing tensor '{name}'")))?;
        let start = self.data_offset + info.offset as usize;
        let end = start + info.nbytes;
        Ok(&self.mmap.as_slice()[start..end])
    }

    pub fn tensor_f32(&self, name: &str) -> RoarResult<Vec<f32>> {
        let info = self
            .tensor_info(name)
            .ok_or_else(|| RoarError::bad_file(format!("gguf: missing tensor '{name}'")))?;
        let start = self.data_offset + info.offset as usize;
        let end = start + info.nbytes;
        let bytes = &self.mmap.as_slice()[start..end];
        quant::dequantize_tensor_to_f32(info.dtype, bytes, info.n_elements())
    }
}

impl GgufMeta for GgufFile {
    fn get_kv(&self, key: &str) -> Option<&GgufValue> {
        self.kv.get(key)
    }
}

/// Summary metadata returned by [`verify_gguf`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufSummary {
    pub architecture: String,
    pub family: &'static str,
    pub file_size: u64,
    pub tensor_bytes: u64,
    pub estimated_memory_bytes: u64,
}

/// Validates a GGUF file on disk without loading weights into backend memory.
///
/// Checks that the file exists, is a valid GGUF v2/v3 file with consistent headers,
/// metadata, alignment, and tensor bounds, and reports a supported Roar architecture
/// (`"whisper"`, `"cohere_v2"`, or `"parakeet"`).
pub fn verify_gguf(path: &Path) -> RoarResult<GgufSummary> {
    let gguf = GgufFile::open(path)?;
    let arch = gguf.kv_str("general.architecture")?;
    let family = match arch {
        "whisper" => "whisper",
        "cohere_v2" => "cohere",
        "parakeet" => "parakeet",
        other => {
            return Err(RoarError::unsupported_model(format!(
                "unsupported architecture '{other}'"
            )));
        }
    };
    let file_size = gguf.file_len() as u64;
    let tensor_bytes = gguf
        .tensors()
        .iter()
        .try_fold(0u64, |acc, t| acc.checked_add(t.nbytes as u64))
        .ok_or_else(|| RoarError::bad_file("gguf: tensor size sum overflow"))?;
    // Conservative estimate: weights plus ~15% runtime/KV/workspace overhead.
    let estimated_memory_bytes = tensor_bytes.saturating_add(tensor_bytes / 7);
    Ok(GgufSummary {
        architecture: arch.to_string(),
        family,
        file_size,
        tensor_bytes,
        estimated_memory_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::DetailCode;
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn write_temp_file(tag: &str, bytes: &[u8]) -> std::path::PathBuf {
        let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "roar-core-gguf-{}-{}-{tag}.gguf",
            std::process::id(),
            id
        ));
        let mut f = File::create(&path).unwrap();
        f.write_all(bytes).unwrap();
        path
    }

    struct TempGuard(std::path::PathBuf);
    impl Drop for TempGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn push_kv_header(buf: &mut Vec<u8>, key: &str, ty: u32) {
        push_str(buf, key);
        buf.extend_from_slice(&ty.to_le_bytes());
    }

    fn build_synthetic_gguf(version: u32, alignment: Option<u32>) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(&GGUF_MAGIC);
        buf.extend_from_slice(&version.to_le_bytes());
        buf.extend_from_slice(&2u64.to_le_bytes()); // n_tensors
        let n_kv: u64 = 14 + u64::from(alignment.is_some());
        buf.extend_from_slice(&n_kv.to_le_bytes());

        push_kv_header(&mut buf, "t.u8", 0);
        buf.push(200);
        push_kv_header(&mut buf, "t.i8", 1);
        buf.push((-5i8) as u8);
        push_kv_header(&mut buf, "t.u16", 2);
        buf.extend_from_slice(&50000u16.to_le_bytes());
        push_kv_header(&mut buf, "t.i16", 3);
        buf.extend_from_slice(&(-1234i16).to_le_bytes());
        push_kv_header(&mut buf, "t.u32", 4);
        buf.extend_from_slice(&42u32.to_le_bytes());
        push_kv_header(&mut buf, "t.i32", 5);
        buf.extend_from_slice(&(-99i32).to_le_bytes());
        push_kv_header(&mut buf, "t.f32", 6);
        buf.extend_from_slice(&1.25f32.to_le_bytes());
        push_kv_header(&mut buf, "t.bool", 7);
        buf.push(1);
        push_kv_header(&mut buf, "t.str", 8);
        push_str(&mut buf, "hello gguf");
        // Array of strings
        push_kv_header(&mut buf, "t.arr_str", 9);
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&2u64.to_le_bytes());
        push_str(&mut buf, "alpha");
        push_str(&mut buf, "beta");
        // Nested array: [[1, 2], [3]]
        push_kv_header(&mut buf, "t.arr_nested", 9);
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&2u64.to_le_bytes());
        buf.extend_from_slice(&5u32.to_le_bytes());
        buf.extend_from_slice(&2u64.to_le_bytes());
        buf.extend_from_slice(&1i32.to_le_bytes());
        buf.extend_from_slice(&2i32.to_le_bytes());
        buf.extend_from_slice(&5u32.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.extend_from_slice(&3i32.to_le_bytes());
        push_kv_header(&mut buf, "t.u64", 10);
        buf.extend_from_slice(&123_456_789_012u64.to_le_bytes());
        push_kv_header(&mut buf, "t.i64", 11);
        buf.extend_from_slice(&(-987_654_321i64).to_le_bytes());
        push_kv_header(&mut buf, "t.f64", 12);
        buf.extend_from_slice(&std::f64::consts::PI.to_le_bytes());

        if let Some(align) = alignment {
            push_kv_header(&mut buf, "general.alignment", 4);
            buf.extend_from_slice(&align.to_le_bytes());
        }

        // Tensor 0: weights.f32 [4], F32 (16 bytes) at offset 0
        push_str(&mut buf, "weights.f32");
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&4u64.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // GGML_TYPE_F32
        buf.extend_from_slice(&0u64.to_le_bytes());

        // Tensor 1: weights.q8 [32], Q8_0 (34 bytes) at offset 32
        push_str(&mut buf, "weights.q8");
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&32u64.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes()); // GGML_TYPE_Q8_0
        buf.extend_from_slice(&32u64.to_le_bytes());

        let align = alignment.unwrap_or(GGUF_DEFAULT_ALIGNMENT as u32) as usize;
        let pad = align_up(buf.len(), align).unwrap() - buf.len();
        buf.resize(buf.len() + pad, 0);

        // Data for tensor 0
        for v in [1.0f32, -2.5, 3.75, 0.0] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        buf.resize(buf.len() + 16, 0); // pad to offset 32

        // Data for tensor 1 (Q8_0 block)
        let src: Vec<f32> = (0..32).map(|i| (i as f32 - 16.0) * 0.25).collect();
        let mut q8 = [0u8; quant::Q8_0_BLOCK_BYTES];
        quant::quantize_q8_0(&src, &mut q8).unwrap();
        buf.extend_from_slice(&q8);

        buf
    }

    #[test]
    fn synthetic_gguf_v3_and_v2_roundtrip() {
        for (ver, align) in [(3u32, None), (2u32, Some(64u32))] {
            let bytes = build_synthetic_gguf(ver, align);
            let path = write_temp_file(&format!("v{ver}"), &bytes);
            let _g = TempGuard(path.clone());

            let gguf = GgufFile::open(&path).unwrap();
            assert_eq!(gguf.version(), ver);
            assert_eq!(gguf.alignment(), align.unwrap_or(32) as usize);
            assert_eq!(gguf.data_offset() % gguf.alignment(), 0);
            assert_eq!(gguf.kv_keys().len(), 14 + usize::from(align.is_some()));
            assert_eq!(gguf.kv_keys()[0], "t.u8");

            assert!(matches!(gguf.get_kv("t.u8"), Some(GgufValue::U8(200))));
            assert!(matches!(gguf.get_kv("t.i8"), Some(GgufValue::I8(-5))));
            assert!(matches!(gguf.get_kv("t.u16"), Some(GgufValue::U16(50000))));
            assert!(matches!(gguf.get_kv("t.i16"), Some(GgufValue::I16(-1234))));
            assert_eq!(gguf.kv_u32("t.u32").unwrap(), 42);
            assert_eq!(gguf.kv_i32("t.i32").unwrap(), -99);
            assert_eq!(gguf.kv_f32("t.f32").unwrap(), 1.25);
            assert!(gguf.kv_bool("t.bool").unwrap());
            assert_eq!(gguf.kv_str("t.str").unwrap(), "hello gguf");
            assert_eq!(
                gguf.kv_str_array("t.arr_str").unwrap(),
                &["alpha".to_string(), "beta".to_string()]
            );
            match gguf.get_kv("t.arr_nested").unwrap() {
                GgufValue::Array(GgufArray::Nested(items)) => {
                    assert_eq!(items.len(), 2);
                    assert!(matches!(&items[0], GgufValue::Array(GgufArray::I32(v)) if v == &[1, 2]));
                    assert!(matches!(&items[1], GgufValue::Array(GgufArray::I32(v)) if v == &[3]));
                }
                other => panic!("expected nested array, got {other:?}"),
            }
            assert!(matches!(gguf.get_kv("t.u64"), Some(GgufValue::U64(123_456_789_012))));
            assert!(matches!(gguf.get_kv("t.i64"), Some(GgufValue::I64(-987_654_321))));
            assert!((gguf.kv_f64("t.f64").unwrap() - std::f64::consts::PI).abs() < 1e-12);

            assert_eq!(gguf.tensors().len(), 2);
            assert_eq!(gguf.tensor_info("weights.f32").unwrap().nbytes, 16);
            assert_eq!(gguf.tensor_bytes("weights.f32").unwrap().len(), 16);
            assert_eq!(gguf.tensor_f32("weights.f32").unwrap(), vec![1.0, -2.5, 3.75, 0.0]);

            let q8 = gguf.tensor_f32("weights.q8").unwrap();
            assert_eq!(q8.len(), 32);
            for (i, &val) in q8.iter().enumerate() {
                let expected = (i as f32 - 16.0) * 0.25;
                assert!((val - expected).abs() < 0.05, "i={i} val={val} expected={expected}");
            }
        }
    }

    #[test]
    fn missing_and_malformed_files_return_clean_errors() {
        let missing = Path::new("/tmp/roar-definitely-does-not-exist-987654321.gguf");
        let err = GgufFile::open(missing).unwrap_err();
        assert_eq!(err.detail, DetailCode::FileNotFound);

        // Bad magic
        let p_magic = write_temp_file("magic", b"NOPE\x03\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00");
        let _g1 = TempGuard(p_magic.clone());
        assert_eq!(GgufFile::open(&p_magic).unwrap_err().detail, DetailCode::BadFile);

        // Bad version
        let mut bad_ver = Vec::new();
        bad_ver.extend_from_slice(&GGUF_MAGIC);
        bad_ver.extend_from_slice(&99u32.to_le_bytes());
        bad_ver.extend_from_slice(&0u64.to_le_bytes());
        bad_ver.extend_from_slice(&0u64.to_le_bytes());
        let p_ver = write_temp_file("ver", &bad_ver);
        let _g2 = TempGuard(p_ver.clone());
        assert_eq!(GgufFile::open(&p_ver).unwrap_err().detail, DetailCode::BadFile);

        // Huge n_kv header
        let mut huge_kv = Vec::new();
        huge_kv.extend_from_slice(&GGUF_MAGIC);
        huge_kv.extend_from_slice(&3u32.to_le_bytes());
        huge_kv.extend_from_slice(&0u64.to_le_bytes());
        huge_kv.extend_from_slice(&u64::MAX.to_le_bytes());
        let p_kv = write_temp_file("hugekv", &huge_kv);
        let _g3 = TempGuard(p_kv.clone());
        assert_eq!(GgufFile::open(&p_kv).unwrap_err().detail, DetailCode::BadFile);

        // Truncated tensor payload
        let mut trunc = build_synthetic_gguf(3, None);
        trunc.pop();
        let p_trunc = write_temp_file("trunc", &trunc);
        let _g4 = TempGuard(p_trunc.clone());
        assert_eq!(GgufFile::open(&p_trunc).unwrap_err().detail, DetailCode::BadFile);

        // Non-power-of-two alignment
        let bad_align = build_synthetic_gguf(3, Some(48));
        let p_align = write_temp_file("align", &bad_align);
        let _g5 = TempGuard(p_align.clone());
        assert_eq!(GgufFile::open(&p_align).unwrap_err().detail, DetailCode::BadFile);
    }

    #[test]
    fn verify_gguf_checks_architecture_and_summarizes() {
        let missing = Path::new("/tmp/roar-verify-does-not-exist-987654321.gguf");
        assert_eq!(verify_gguf(missing).unwrap_err().detail, DetailCode::FileNotFound);

        let build_with_arch = |arch: &str| {
            let mut buf = Vec::new();
            buf.extend_from_slice(&GGUF_MAGIC);
            buf.extend_from_slice(&3u32.to_le_bytes());
            buf.extend_from_slice(&1u64.to_le_bytes()); // n_tensors
            buf.extend_from_slice(&1u64.to_le_bytes()); // n_kv
            push_kv_header(&mut buf, "general.architecture", 8);
            push_str(&mut buf, arch);
            push_str(&mut buf, "w");
            buf.extend_from_slice(&1u32.to_le_bytes());
            buf.extend_from_slice(&4u64.to_le_bytes());
            buf.extend_from_slice(&0u32.to_le_bytes()); // F32
            buf.extend_from_slice(&0u64.to_le_bytes());
            let pad = align_up(buf.len(), GGUF_DEFAULT_ALIGNMENT).unwrap() - buf.len();
            buf.resize(buf.len() + pad, 0);
            buf.resize(buf.len() + 16, 0);
            buf
        };

        for (arch, expected_family) in [
            ("whisper", "whisper"),
            ("cohere_v2", "cohere"),
            ("parakeet", "parakeet"),
        ] {
            let p = write_temp_file(&format!("verify-{arch}"), &build_with_arch(arch));
            let _g = TempGuard(p.clone());
            let summary = verify_gguf(&p).unwrap();
            assert_eq!(summary.architecture, arch);
            assert_eq!(summary.family, expected_family);
            assert_eq!(summary.tensor_bytes, 16);
            assert!(summary.estimated_memory_bytes >= 16);
            assert!(summary.file_size > 16);
        }

        let p_bad = write_temp_file("verify-unknown", &build_with_arch("llama"));
        let _g = TempGuard(p_bad.clone());
        assert_eq!(
            verify_gguf(&p_bad).unwrap_err().detail,
            DetailCode::UnsupportedModel
        );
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
    fn real_gguf_smoke_tests() {
        let rel_paths = [
            "missions/roar-v02/hf-mirror/roar-models/cohere-transcribe-2.0-nano-Q8_0.gguf",
            "missions/roar-v02/hf-mirror/roar-models/cohere-transcribe-2.0-Q8_0.gguf",
            "missions/roar-v02/hf-mirror/roar-models/whisper-small-Q8_0.gguf",
            "missions/roar-v02/hf-mirror/roar-models/whisper-large-v3-turbo-Q8_0.gguf",
            "missions/roar-parakeet/models/parakeet-tdt_ctc-110m-Q8_0.gguf",
        ];
        for rel in rel_paths {
            let Some(p) = find_local_fixture(rel) else {
                continue;
            };
            let gguf = GgufFile::open(&p).unwrap_or_else(|e| panic!("failed to open {rel}: {e}"));
            assert!(gguf.version() == 2 || gguf.version() == 3);
            assert!(!gguf.kv_keys().is_empty());
            assert!(!gguf.tensors().is_empty());
            assert!(gguf.has_kv("general.architecture"));
            let first = &gguf.tensors()[0];
            let slice = gguf.tensor_bytes(&first.name).unwrap();
            assert_eq!(slice.len(), first.nbytes);
            if gguf.tensor_info("frontend.mel_filterbank").is_some() {
                let fb = gguf.tensor_f32("frontend.mel_filterbank").unwrap();
                assert!(!fb.is_empty());
            }
        }
    }
}
