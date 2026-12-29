use crate::cancel::CancelCheck;
use crate::error::{DetailCode, RoarResult};
use crate::gguf::GgufFile;

/// Execution backend kind (matches `roar_backend` in `core/include/roar.h`).
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendKind {
    Cpu = 0,
    Gpu = 1,
    Hexagon = 2,
    OpenCl = 3,
    Vulkan = 4,
    Auto = 5,
}

impl BackendKind {
    pub const fn from_i32(v: i32) -> Option<Self> {
        match v {
            0 => Some(Self::Cpu),
            1 => Some(Self::Gpu),
            2 => Some(Self::Hexagon),
            3 => Some(Self::OpenCl),
            4 => Some(Self::Vulkan),
            5 => Some(Self::Auto),
            _ => None,
        }
    }

    pub const fn is_valid_decoder(v: i32) -> bool {
        matches!(v, 0..=5)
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

/// Capabilities advertised by a loaded speech model.
#[derive(Debug, Clone, Copy, Default)]
pub struct ModelCapabilities {
    pub supports_vocabulary: bool,
    pub supports_prompt: bool,
    pub supports_lang_detect: bool,
    pub is_whisper: bool,
}

/// Per-call transcription options passed to `SpeechModel::transcribe`.
#[derive(Default)]
pub struct RunOptions<'a> {
    pub language: Option<&'a str>,
    pub vocabulary: &'a [String],
    pub prompt: Option<&'a str>,
    pub cancel: CancelCheck<'a>,
    pub observer: Option<&'a mut dyn LayerObserver>,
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
    fn capabilities(&self) -> ModelCapabilities;
    fn transcribe(
        &mut self,
        samples: &[f32],
        opts: &mut RunOptions<'_>,
    ) -> RoarResult<TranscribeOutput>;
}

/// Backend loader interface implemented by `roar-cpu`, and later `roar-hexagon` / `roar-vulkan`.
pub trait SpeechBackend {
    fn kind(&self) -> BackendKind;
    fn load_gguf(
        &self,
        gguf: GgufFile,
        threads: usize,
    ) -> RoarResult<Box<dyn SpeechModel>>;
}
