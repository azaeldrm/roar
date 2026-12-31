//! Zero-SDK Qualcomm Hexagon NPU backend (`roar-hexagon`).
//!
//! Provides the `DspTransport` abstraction, zero-SDK `dlopen("libcdsprpc.so")` client,
//! x86_64 PC host-simulation transport, streaming `Q8_0` planar SoA repacker, and
//! 100% DSP-resident Cohere Transcribe 2 engine.

pub mod cohere_dsp;
pub mod fastrpc;
#[cfg(all(unix, not(target_os = "android")))]
pub mod host_sim;
pub mod pack;
pub mod parakeet_dsp;
pub mod whisper_dsp;
pub mod wire;

use std::path::PathBuf;
use std::sync::Arc;

use roar_core::gguf::{GgufFile, GgufMeta};
use roar_core::{BackendKind, RoarError, RoarResult, SpeechBackend, SpeechModel};

pub use cohere_dsp::CohereDspModel;
pub use fastrpc::{DspSlab, DspTransport, FastRpcTransport};
#[cfg(all(unix, not(target_os = "android")))]
pub use host_sim::HostSimTransport;
pub use parakeet_dsp::ParakeetDspModel;
pub use whisper_dsp::WhisperDspModel;

/// Zero-SDK Hexagon NPU backend implementing [`SpeechBackend`].
#[derive(Debug, Clone, Default)]
pub struct HexagonBackend {
    pub dsp_lib_dir: Option<PathBuf>,
}

impl HexagonBackend {
    pub fn new(dsp_lib_dir: Option<PathBuf>) -> Self {
        Self { dsp_lib_dir }
    }

    pub fn load_with_transport(
        &self,
        gguf: GgufFile,
        transport: Arc<dyn DspTransport>,
        threads: usize,
    ) -> RoarResult<Box<dyn SpeechModel>> {
        let arch = gguf.kv_str("general.architecture").unwrap_or("");
        match arch {
            "cohere_v2" => Ok(Box::new(CohereDspModel::load(gguf, transport, threads)?)),
            "parakeet" => Ok(Box::new(ParakeetDspModel::load(gguf, transport, threads)?)),
            "whisper" => Ok(Box::new(WhisperDspModel::load(gguf, transport, threads)?)),
            other => Err(RoarError::unsupported_model(format!(
                "hexagon: unsupported architecture '{other}'"
            ))),
        }
    }
}

impl SpeechBackend for HexagonBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Hexagon
    }

    fn load_gguf(&self, gguf: GgufFile, threads: usize) -> RoarResult<Box<dyn SpeechModel>> {
        let transport = FastRpcTransport::open(self.dsp_lib_dir.as_deref())?;
        self.load_with_transport(gguf, Arc::new(transport), threads)
    }
}
