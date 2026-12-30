use std::mem::size_of;

/// Helper verifying push constant structs obey the Vulkan 1.1 guaranteed 128-byte limit
/// and 4-byte alignment at compile time.
pub const fn assert_push_ok<T>() {
    let sz = size_of::<T>();
    assert!(
        sz <= 128,
        "Vulkan push-constant struct exceeds guaranteed 128-byte Vulkan 1.1 limit"
    );
    assert!(
        sz.is_multiple_of(4),
        "Vulkan push-constant struct size must be a multiple of 4 bytes"
    );
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Conv2dPush {
    pub mode: u32,
    pub c_in: u32,
    pub h_in: u32,
    pub w_in: u32,
    pub c_out: u32,
    pub h_out: u32,
    pub w_out: u32,
    pub h_valid: u32,
    pub kh: u32,
    pub kw: u32,
    pub stride: u32,
    pub pad: u32,
    pub has_bias: u32,
    pub apply_silu: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct DwConv1dPush {
    pub t_len: u32,
    pub t_valid: u32,
    pub channels: u32,
    pub kernel_size: u32,
    pub pad: u32,
    pub apply_silu: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct NormPush {
    pub mode: u32,
    pub rows: u32,
    pub dim: u32,
    pub off_in: u32,
    pub off_out: u32,
    pub off_res: u32,
    pub eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct ElemPush {
    pub mode: u32,
    pub n: u32,
    pub dim: u32,
    pub p0: u32,
    pub p1: u32,
    pub off_a: u32,
    pub off_b: u32,
    pub off_out: u32,
    pub off_u: u32,
    pub off_sc: u32,
    pub scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct RopePush {
    pub n_tokens: u32,
    pub n_heads: u32,
    pub head_dim: u32,
    pub pos0: u32,
    pub use_tables: u32,
    pub theta: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Q8GemmPush {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub row_qs_words: u32,
    pub row_sc_words: u32,
    pub x_off: u32,
    pub out_off: u32,
    pub qs_word_off: u32,
    pub sc_word_off: u32,
    pub b_off: u32,
    pub flags: u32,
    pub alpha: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct DenseGemmPush {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub x_off: u32,
    pub w_off: u32,
    pub b_off: u32,
    pub out_off: u32,
    pub flags: u32,
    pub alpha: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct EncAttnPush {
    pub t_q: u32,
    pub t_kv: u32,
    pub n_heads: u32,
    pub head_dim: u32,
    pub scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct RelPosAttnPush {
    pub t_enc: u32,
    pub t_valid: u32,
    pub pos_len: u32,
    pub n_heads: u32,
    pub head_dim: u32,
    pub is_local: u32,
    pub w_left: u32,
    pub w_right: u32,
    pub scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct DecAttnPush {
    pub n_q: u32,
    pub past_len: u32,
    pub t_kv: u32,
    pub n_heads: u32,
    pub n_kv_heads: u32,
    pub head_dim: u32,
    pub is_causal: u32,
    pub scale: f32,
    pub kv_cap: u32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct KvWritePush {
    pub n_elems: u32,
    pub src_off: u32,
    pub dst_off: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct KvWriteF16Push {
    pub n_tok: u32,
    pub n_kv_heads: u32,
    pub head_dim: u32,
    pub cap: u32,
    pub pos0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct ArgmaxS1Push {
    pub n: u32,
    pub off_logits: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct ArgmaxS2Push {
    pub n_parts: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct WhisperPickS1Push {
    pub n: u32,
    pub off_logits: u32,
    pub use_mask: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct WhisperPickS2Push {
    pub n_parts: u32,
    pub n_vocab: u32,
    pub off_logits: u32,
    pub target_id: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct QuantActPush {
    pub m: u32,
    pub k: u32,
    pub x_off: u32,
}

const _: () = {
    assert_push_ok::<Conv2dPush>();
    assert_push_ok::<DwConv1dPush>();
    assert_push_ok::<NormPush>();
    assert_push_ok::<ElemPush>();
    assert_push_ok::<RopePush>();
    assert_push_ok::<Q8GemmPush>();
    assert_push_ok::<DenseGemmPush>();
    assert_push_ok::<EncAttnPush>();
    assert_push_ok::<RelPosAttnPush>();
    assert_push_ok::<DecAttnPush>();
    assert_push_ok::<KvWritePush>();
    assert_push_ok::<KvWriteF16Push>();
    assert_push_ok::<ArgmaxS1Push>();
    assert_push_ok::<ArgmaxS2Push>();
    assert_push_ok::<WhisperPickS1Push>();
    assert_push_ok::<WhisperPickS2Push>();
    assert_push_ok::<QuantActPush>();
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActKind {
    None,
    GeluErf,
    Silu,
}

impl ActKind {
    #[inline]
    pub const fn flag_bits(self) -> u32 {
        match self {
            Self::None => 0,
            Self::GeluErf => 4,
            Self::Silu => 8,
        }
    }
}

pub fn as_bytes<T: Copy>(v: &T) -> &[u8] {
    unsafe { std::slice::from_raw_parts((v as *const T).cast::<u8>(), size_of::<T>()) }
}
