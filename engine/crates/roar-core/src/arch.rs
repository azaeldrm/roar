use std::sync::atomic::AtomicBool;

use crate::cancel::CancelCheck;
use crate::error::{DetailCode, RoarResult};
use crate::gguf::GgufFile;

/// Default wall-clock wait limit for a busy NPU (shared engine contract).
pub const DEFAULT_NPU_WAIT_MS: u32 = 250;

/// Consecutive all-memory-free busy jobs before dropping the NPU (Rule 8).
pub const ALL_FREE_BUSY_JOBS_TO_DROP: u32 = 3;

/// Maps a GGUF `general.architecture` (or family alias) to the public Roar model family name.
/// Returns `""` for unsupported/unknown architectures.
pub fn family_for_arch(arch: &str) -> &'static str {
    match arch {
        "whisper" => "whisper",
        "cohere_v2" | "cohere" => "cohere",
        "parakeet" => "parakeet",
        _ => "",
    }
}

/// Public execution route (matches `roar_route` enum values in C ABI v1).
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Route {
    Auto = 0,
    Npu = 1,
    Gpu = 2,
    Cpu = 3,
}

impl Route {
    pub const fn from_i32(v: i32) -> Option<Self> {
        match v {
            0 => Some(Self::Auto),
            1 => Some(Self::Npu),
            2 => Some(Self::Gpu),
            3 => Some(Self::Cpu),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "AUTO",
            Self::Npu => "NPU",
            Self::Gpu => "GPU",
            Self::Cpu => "CPU",
        }
    }
}

/// Internal execution backend kind.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendKind {
    Cpu = 0,
    Gpu = 1,
    Hexagon = 2,
    Vulkan = 3,
    Auto = 4,
}

impl BackendKind {
    pub const fn from_i32(v: i32) -> Option<Self> {
        match v {
            0 => Some(Self::Cpu),
            1 => Some(Self::Gpu),
            2 => Some(Self::Hexagon),
            3 => Some(Self::Vulkan),
            4 => Some(Self::Auto),
            _ => None,
        }
    }

    pub const fn to_route(self) -> Route {
        match self {
            Self::Hexagon => Route::Npu,
            Self::Gpu | Self::Vulkan => Route::Gpu,
            Self::Cpu => Route::Cpu,
            Self::Auto => Route::Auto,
        }
    }
}

/// Wall-clock timings for one transcription call (milliseconds).
#[derive(Debug, Clone, Copy, Default)]
pub struct Timings {
    pub mel_ms: f64,
    pub encode_ms: f64,
    pub decode_ms: f64,
    pub total_ms: f64,
}

/// Hardware-lease outcome reported back from a backend call to `roar-abi`.
#[derive(Debug, Clone, Copy, Default)]
pub struct LeaseStats {
    /// Total wall-clock milliseconds spent waiting on a busy NPU (0 if acquired immediately).
    pub hardware_wait_ms: f64,
    /// True if the NPU entered `BROKEN` state during this call and should be dropped for good.
    pub npu_dropped: bool,
    /// True if every VTCM probe on every try reported full memory free for the full wait budget.
    pub all_tries_free_full_wait: bool,
    /// True if any VTCM probe reported contention (`avail < total`).
    pub saw_contention: bool,
}

/// Capabilities advertised by a loaded speech model.
#[derive(Debug, Clone, Copy, Default)]
pub struct ModelCapabilities {
    pub supports_vocabulary: bool,
    pub supports_prompt: bool,
    pub supports_lang_detect: bool,
    pub is_whisper: bool,
}

/// Per-call transcription options passed to `SpeechModel::transcribe`.
pub struct RunOptions<'a> {
    pub language: Option<&'a str>,
    pub vocabulary: &'a [String],
    pub prompt: Option<&'a str>,
    pub cancel: CancelCheck<'a>,
    pub observer: Option<&'a mut dyn LayerObserver>,
    /// Wall-clock wait limit for a busy NPU (milliseconds). Defaults to `DEFAULT_NPU_WAIT_MS` (250 ms).
    pub npu_wait_ms: u32,
    /// Optional cooperative yield flag checked during NPU busy-wait loops.
    pub yield_requested: Option<&'a AtomicBool>,
    /// Optional callback invoked once when the backend starts waiting on a busy NPU.
    pub on_npu_waiting: Option<&'a mut (dyn FnMut() + Send)>,
    /// Optional output slot populated with NPU wait duration and drop status.
    pub lease_stats: Option<&'a mut LeaseStats>,
    /// When `true`, `RoarEngine` owns the Rule 8 consecutive all-free busy-job counter across
    /// pieces and `AUTO` model swaps, so the lease should not escalate per piece.
    pub per_job_rule8_handled: bool,
}

impl Default for RunOptions<'_> {
    fn default() -> Self {
        Self {
            language: None,
            vocabulary: &[],
            prompt: None,
            cancel: CancelCheck::default(),
            observer: None,
            npu_wait_ms: DEFAULT_NPU_WAIT_MS,
            yield_requested: None,
            on_npu_waiting: None,
            lease_stats: None,
            per_job_rule8_handled: false,
        }
    }
}

impl RunOptions<'_> {
    pub fn with_npu_wait_ms(mut self, npu_wait_ms: u32) -> Self {
        self.npu_wait_ms = npu_wait_ms;
        self
    }

    pub fn is_yield_requested(&self) -> bool {
        self.yield_requested
            .is_some_and(|flag| flag.load(std::sync::atomic::Ordering::Acquire))
    }
}

/// Output of one `SpeechModel::transcribe` call.
#[derive(Debug, Clone)]
pub struct TranscribeOutput {
    pub text: String,
    pub language: Option<String>,
    pub detail: DetailCode,
    pub timings: Timings,
    pub token_ids: Vec<i32>,
}

/// One captured intermediate activation tensor from `LayerObserver`.
#[derive(Debug, Clone)]
pub struct LayerDump {
    pub name: String,
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

/// Optional observer hook for dumping golden reference activations (`mel`, `encoder_stem`,
/// `encoder_layer_i`, `encoder_out`, `decoder_logits_step_t`, etc.) so Hexagon and Vulkan
/// backends can verify numerical parity layer-by-layer against `roar-cpu`.
pub trait LayerObserver {
    fn observe(&mut self, name: &str, shape: &[usize], data: &[f32]);
}

/// Simple in-memory `LayerObserver` that collects all observed tensors.
#[derive(Debug, Default)]
pub struct VecLayerObserver {
    pub dumps: Vec<LayerDump>,
}

impl VecLayerObserver {
    pub fn new() -> Self {
        Self { dumps: Vec::new() }
    }
}

impl LayerObserver for VecLayerObserver {
    fn observe(&mut self, name: &str, shape: &[usize], data: &[f32]) {
        self.dumps.push(LayerDump {
            name: name.to_string(),
            shape: shape.to_vec(),
            data: data.to_vec(),
        });
    }
}

/// A loaded speech-to-text model + session ready to transcribe 16 kHz mono f32 PCM.
pub trait SpeechModel: Send {
    fn arch_name(&self) -> &str;
    fn backend(&self) -> BackendKind;
    fn decoder_backend(&self) -> BackendKind;
    fn route(&self) -> Route {
        self.backend().to_route()
    }
    fn route_detail(&self) -> &'static str {
        match (self.backend(), self.decoder_backend()) {
            (BackendKind::Hexagon, BackendKind::Hexagon) => "NPU",
            (BackendKind::Hexagon, BackendKind::Vulkan | BackendKind::Gpu) => "NPU+Vulkan",
            (BackendKind::Hexagon, BackendKind::Cpu) => "NPU+CPU",
            (BackendKind::Vulkan | BackendKind::Gpu, BackendKind::Cpu) => "Vulkan+CPU",
            (BackendKind::Vulkan | BackendKind::Gpu, _) => "Vulkan",
            (BackendKind::Cpu, _) => "CPU",
            _ => "AUTO",
        }
    }
    /// Approximate loaded RAM used by weights/slabs in bytes (0 if unknown).
    fn memory_bytes(&self) -> u64 {
        0
    }
    fn capabilities(&self) -> ModelCapabilities;
    fn transcribe(
        &mut self,
        samples: &[f32],
        opts: &mut RunOptions<'_>,
    ) -> RoarResult<TranscribeOutput>;
}

/// Backend loader interface implemented by `roar-cpu`, `roar-vulkan`, and `roar-hexagon`.
pub trait SpeechBackend {
    fn kind(&self) -> BackendKind;
    fn load_gguf(
        &self,
        gguf: GgufFile,
        threads: usize,
    ) -> RoarResult<Box<dyn SpeechModel>>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn route_enum_matches_contract() {
        assert_eq!(Route::Auto as i32, 0);
        assert_eq!(Route::Npu as i32, 1);
        assert_eq!(Route::Gpu as i32, 2);
        assert_eq!(Route::Cpu as i32, 3);
        assert_eq!(Route::from_i32(0), Some(Route::Auto));
        assert_eq!(Route::from_i32(1), Some(Route::Npu));
        assert_eq!(Route::from_i32(2), Some(Route::Gpu));
        assert_eq!(Route::from_i32(3), Some(Route::Cpu));
        assert_eq!(Route::from_i32(4), None);
        assert_eq!(Route::Auto.as_str(), "AUTO");
        assert_eq!(Route::Npu.as_str(), "NPU");
        assert_eq!(Route::Gpu.as_str(), "GPU");
        assert_eq!(Route::Cpu.as_str(), "CPU");
        assert_eq!(RunOptions::default().npu_wait_ms, 250);
    }
}
