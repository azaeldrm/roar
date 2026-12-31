pub mod backend;
pub mod cohere;
#[cfg(target_arch = "aarch64")]
pub(crate) mod gemm_aarch64;
pub mod kernels;
#[cfg(target_arch = "aarch64")]
pub(crate) mod neon_ops;
pub mod parakeet;
pub mod pool;
pub mod whisper;

pub use backend::CpuBackend;
pub use cohere::CohereV2Model;
pub use parakeet::ParakeetModel;
pub use whisper::WhisperModel;

/// Returns the active CPU SIMD micro-kernel tier on this host.
pub fn active_simd_name() -> &'static str {
    #[cfg(target_arch = "aarch64")]
    {
        let has_dotprod = std::arch::is_aarch64_feature_detected!("dotprod");
        let has_i8mm = std::arch::is_aarch64_feature_detected!("i8mm");
        if has_i8mm && has_dotprod {
            "i8mm"
        } else if has_dotprod {
            "dotprod"
        } else {
            "neon"
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            "avx2"
        } else {
            "scalar"
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        "scalar"
    }
}
