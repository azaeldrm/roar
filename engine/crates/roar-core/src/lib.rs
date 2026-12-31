pub mod arch;
pub mod audio;
pub mod cancel;
pub mod catalog;
pub mod error;
pub mod gguf;
pub mod log;
pub mod raw_thread;
pub mod text;

pub use arch::{
    BackendKind, LayerDump, LayerObserver, LeaseStats, ModelCapabilities, Route, RunOptions,
    SpeechBackend, SpeechModel, Timings, TranscribeOutput, VecLayerObserver, DEFAULT_NPU_WAIT_MS,
};
pub use cancel::Canceller;
pub use error::{DetailCode, RoarError, RoarResult, RoarStatus};
pub use gguf::{verify_gguf, GgufSummary};
