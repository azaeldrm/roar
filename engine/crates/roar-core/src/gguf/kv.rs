use crate::error::{RoarError, RoarResult};

pub const GGUF_MAGIC: [u8; 4] = *b"GGUF";
pub const GGUF_DEFAULT_ALIGNMENT: usize = 32;

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2K = 10,
    Q3K = 11,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    IQ4NL = 20,
    IQ4XS = 23,
    BF16 = 30,
    Unknown(u32),
}

impl GgmlType {
    pub const fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            9 => Self::Q8_1,
            10 => Self::Q2K,
            11 => Self::Q3K,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            20 => Self::IQ4NL,
            23 => Self::IQ4XS,
            30 => Self::BF16,
            other => Self::Unknown(other),
        }
    }

    /// `(elements_per_block, bytes_per_block)`.
    pub const fn block_layout(self) -> Option<(usize, usize)> {
        match self {
            Self::F32 => Some((1, 4)),
            Self::F16 | Self::BF16 => Some((1, 2)),
            Self::Q4_0 => Some((32, 18)),
            Self::Q4_1 => Some((32, 20)),
            Self::Q5_0 => Some((32, 22)),
            Self::Q5_1 => Some((32, 24)),
            Self::Q8_0 => Some((32, 34)),
            Self::Q8_1 => Some((32, 36)),
            Self::Q2K => Some((256, 84)),
            Self::Q3K => Some((256, 110)),
            Self::Q4K => Some((256, 144)),
            Self::Q5K => Some((256, 176)),
            Self::Q6K => Some((256, 210)),
            Self::IQ4NL => Some((32, 18)),
            Self::IQ4XS => Some((256, 136)),
            Self::Unknown(_) => None,
        }
    }

    pub fn row_bytes(self, cols: usize) -> RoarResult<usize> {
        let (be, bb) = self
            .block_layout()
            .ok_or_else(|| RoarError::bad_file(format!("unsupported GgmlType {self:?}")))?;
        if !cols.is_multiple_of(be) {
            return Err(RoarError::bad_file(format!(
                "cols={cols} not divisible by block size {be} for {self:?}"
            )));
        }
        Ok((cols / be) * bb)
    }

    pub fn tensor_bytes(self, dims: &[u64]) -> RoarResult<usize> {
        if dims.is_empty() {
            return Ok(0);
        }
        let ne0 = usize::try_from(dims[0])
            .map_err(|_| RoarError::bad_file("tensor dimension overflow"))?;
        let row_b = self.row_bytes(ne0)?;
        let mut rows: usize = 1;
        for &d in &dims[1..] {
            let d = usize::try_from(d)
                .map_err(|_| RoarError::bad_file("tensor dimension overflow"))?;
            rows = rows
                .checked_mul(d)
                .ok_or_else(|| RoarError::bad_file("tensor byte size overflow"))?;
        }
        row_b
            .checked_mul(rows)
            .ok_or_else(|| RoarError::bad_file("tensor byte size overflow"))
    }
}

#[derive(Debug, Clone)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(GgufArray),
    U64(u64),
    I64(i64),
    F64(f64),
}

#[derive(Debug, Clone)]
pub enum GgufArray {
    U8(Vec<u8>),
    I8(Vec<i8>),
    U16(Vec<u16>),
    I16(Vec<i16>),
    U32(Vec<u32>),
    I32(Vec<i32>),
    F32(Vec<f32>),
    Bool(Vec<bool>),
    String(Vec<String>),
    U64(Vec<u64>),
    I64(Vec<i64>),
    F64(Vec<f64>),
    Nested(Vec<GgufValue>),
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    /// GGML dimension order: `dims[0]` is the innermost/contiguous dimension (`ne[0]`).
    pub dims: Vec<u64>,
    pub dtype: GgmlType,
    /// Byte offset relative to the start of the GGUF tensor data section.
    pub offset: u64,
    /// Total byte length of tensor payload.
    pub nbytes: usize,
}

impl TensorInfo {
    pub fn n_elements(&self) -> usize {
        self.dims.iter().fold(1usize, |acc, &d| acc.saturating_mul(d as usize))
    }
}

/// Read-only view over GGUF metadata KVs so components like `Tokenizer` stay testable
/// without requiring a real GGUF file on disk.
pub trait GgufMeta {
    fn get_kv(&self, key: &str) -> Option<&GgufValue>;

    fn has_kv(&self, key: &str) -> bool {
        self.get_kv(key).is_some()
    }

    fn kv_str(&self, key: &str) -> RoarResult<&str> {
        match self.get_kv(key) {
            Some(GgufValue::String(s)) => Ok(s.as_str()),
            Some(_) => Err(RoarError::bad_file(format!("gguf key '{key}' is not a string"))),
            None => Err(RoarError::bad_file(format!("missing gguf key '{key}'"))),
        }
    }

    fn kv_bool(&self, key: &str) -> RoarResult<bool> {
        match self.get_kv(key) {
            Some(GgufValue::Bool(v)) => Ok(*v),
            Some(_) => Err(RoarError::bad_file(format!("gguf key '{key}' is not a bool"))),
            None => Err(RoarError::bad_file(format!("missing gguf key '{key}'"))),
        }
    }

    fn kv_i32(&self, key: &str) -> RoarResult<i32> {
        match self.get_kv(key) {
            Some(GgufValue::I32(v)) => Ok(*v),
            Some(GgufValue::U32(v)) => i32::try_from(*v)
                .map_err(|_| RoarError::bad_file(format!("gguf key '{key}' overflows i32"))),
            Some(GgufValue::I64(v)) => i32::try_from(*v)
                .map_err(|_| RoarError::bad_file(format!("gguf key '{key}' overflows i32"))),
            Some(GgufValue::U64(v)) => i32::try_from(*v)
                .map_err(|_| RoarError::bad_file(format!("gguf key '{key}' overflows i32"))),
            Some(GgufValue::I16(v)) => Ok(i32::from(*v)),
            Some(GgufValue::U16(v)) => Ok(i32::from(*v)),
            Some(GgufValue::I8(v)) => Ok(i32::from(*v)),
            Some(GgufValue::U8(v)) => Ok(i32::from(*v)),
            Some(_) => Err(RoarError::bad_file(format!("gguf key '{key}' is not an integer"))),
            None => Err(RoarError::bad_file(format!("missing gguf key '{key}'"))),
        }
    }

    fn kv_u32(&self, key: &str) -> RoarResult<u32> {
        match self.get_kv(key) {
            Some(GgufValue::U32(v)) => Ok(*v),
            Some(GgufValue::I32(v)) => u32::try_from(*v)
                .map_err(|_| RoarError::bad_file(format!("gguf key '{key}' is negative"))),
            Some(GgufValue::U64(v)) => u32::try_from(*v)
                .map_err(|_| RoarError::bad_file(format!("gguf key '{key}' overflows u32"))),
            Some(GgufValue::I64(v)) => u32::try_from(*v)
                .map_err(|_| RoarError::bad_file(format!("gguf key '{key}' overflows u32"))),
            Some(GgufValue::U16(v)) => Ok(u32::from(*v)),
            Some(GgufValue::U8(v)) => Ok(u32::from(*v)),
            Some(_) => Err(RoarError::bad_file(format!("gguf key '{key}' is not an unsigned int"))),
            None => Err(RoarError::bad_file(format!("missing gguf key '{key}'"))),
        }
    }

    fn kv_f32(&self, key: &str) -> RoarResult<f32> {
        match self.get_kv(key) {
            Some(GgufValue::F32(v)) => Ok(*v),
            Some(GgufValue::F64(v)) => Ok(*v as f32),
            Some(_) => Err(RoarError::bad_file(format!("gguf key '{key}' is not a float"))),
            None => Err(RoarError::bad_file(format!("missing gguf key '{key}'"))),
        }
    }

    fn kv_f64(&self, key: &str) -> RoarResult<f64> {
        match self.get_kv(key) {
            Some(GgufValue::F64(v)) => Ok(*v),
            Some(GgufValue::F32(v)) => Ok(f64::from(*v)),
            Some(_) => Err(RoarError::bad_file(format!("gguf key '{key}' is not a float"))),
            None => Err(RoarError::bad_file(format!("missing gguf key '{key}'"))),
        }
    }

    fn kv_str_array(&self, key: &str) -> RoarResult<&[String]> {
        match self.get_kv(key) {
            Some(GgufValue::Array(GgufArray::String(v))) => Ok(v.as_slice()),
            Some(_) => Err(RoarError::bad_file(format!("gguf key '{key}' is not a string array"))),
            None => Err(RoarError::bad_file(format!("missing gguf key '{key}'"))),
        }
    }

    fn kv_i32_array(&self, key: &str) -> RoarResult<Vec<i32>> {
        match self.get_kv(key) {
            Some(GgufValue::Array(GgufArray::I32(v))) => Ok(v.clone()),
            Some(GgufValue::Array(GgufArray::U32(v))) => v
                .iter()
                .map(|&x| {
                    i32::try_from(x)
                        .map_err(|_| RoarError::bad_file(format!("gguf key '{key}' overflows i32")))
                })
                .collect(),
            Some(_) => Err(RoarError::bad_file(format!("gguf key '{key}' is not an i32 array"))),
            None => Err(RoarError::bad_file(format!("missing gguf key '{key}'"))),
        }
    }

    fn kv_u8_array(&self, key: &str) -> RoarResult<&[u8]> {
        match self.get_kv(key) {
            Some(GgufValue::Array(GgufArray::U8(v))) => Ok(v.as_slice()),
            Some(_) => Err(RoarError::bad_file(format!("gguf key '{key}' is not a u8 array"))),
            None => Err(RoarError::bad_file(format!("missing gguf key '{key}'"))),
        }
    }
}
