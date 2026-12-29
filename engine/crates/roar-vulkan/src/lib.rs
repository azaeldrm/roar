//! Zero-SDK pure-Rust mobile Vulkan 1.1 compute backend for Roar.

pub mod cohere;
pub mod parakeet_vk;
pub mod vk;
pub mod whisper_vk;

use std::path::PathBuf;

use roar_core::gguf::{GgufFile, GgufMeta};
use roar_core::{BackendKind, RoarError, RoarResult, SpeechBackend, SpeechModel};

pub use cohere::CohereVulkanModel;
pub use parakeet_vk::ParakeetVulkanModel;
pub use vk::VkTier;
pub use whisper_vk::WhisperVulkanModel;

#[derive(Debug, Clone)]
pub struct VulkanConfig {
    pub pipeline_cache_dir: Option<PathBuf>,
    pub low_priority: bool,
    pub decoder_backend: BackendKind,
}

impl Default for VulkanConfig {
    fn default() -> Self {
        Self {
            pipeline_cache_dir: None,
            low_priority: true,
            decoder_backend: BackendKind::Auto,
        }
    }
}

pub struct VulkanBackend {
    config: VulkanConfig,
}

impl VulkanBackend {
    pub fn new(config: VulkanConfig) -> Self {
        Self { config }
    }

    pub fn is_available() -> bool {
        vk::probe_vulkan_available()
    }

    pub fn probe_gpu() -> Option<[i32; 3]> {
        vk::probe_vulkan_gpu()
    }
}

impl Default for VulkanBackend {
    fn default() -> Self {
        Self::new(VulkanConfig::default())
    }
}

impl SpeechBackend for VulkanBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Vulkan
    }

    fn load_gguf(&self, gguf: GgufFile, threads: usize) -> RoarResult<Box<dyn SpeechModel>> {
        let arch = gguf.kv_str("general.architecture")?;
        match arch {
            "cohere_v2" => Ok(Box::new(CohereVulkanModel::load(gguf, threads, &self.config)?)),
            "parakeet" => Ok(Box::new(ParakeetVulkanModel::load(gguf, threads, &self.config)?)),
            "whisper" => Ok(Box::new(WhisperVulkanModel::load(gguf, threads, &self.config)?)),
            other => Err(RoarError::unsupported_model(format!(
                "unsupported Vulkan architecture '{other}'"
            ))),
        }
    }
}
