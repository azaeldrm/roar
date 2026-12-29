use roar_core::gguf::{GgufFile, GgufMeta};
use roar_core::{BackendKind, RoarError, RoarResult, SpeechBackend, SpeechModel};

use crate::cohere::CohereV2Model;
use crate::parakeet::ParakeetModel;
use crate::whisper::WhisperModel;

/// Pure-Rust CPU inference backend.
#[derive(Debug, Clone, Copy, Default)]
pub struct CpuBackend;

impl SpeechBackend for CpuBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Cpu
    }

    fn load_gguf(&self, gguf: GgufFile, threads: usize) -> RoarResult<Box<dyn SpeechModel>> {
        let arch = gguf.kv_str("general.architecture")?;
        match arch {
            "cohere_v2" => Ok(Box::new(CohereV2Model::load(gguf, threads)?)),
            "parakeet" => Ok(Box::new(ParakeetModel::load(gguf, threads)?)),
            "whisper" => Ok(Box::new(WhisperModel::load(gguf, threads)?)),
            other => Err(RoarError::unsupported_model(format!(
                "unsupported CPU architecture '{other}'"
            ))),
        }
    }
}
