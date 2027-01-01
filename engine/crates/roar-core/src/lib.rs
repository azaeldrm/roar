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
    family_for_arch, BackendKind, LayerDump, LayerObserver, LeaseStats, ModelCapabilities, Route,
    RunOptions, SpeechBackend, SpeechModel, Timings, TranscribeOutput, VecLayerObserver,
    ALL_FREE_BUSY_JOBS_TO_DROP, DEFAULT_NPU_WAIT_MS,
};
pub use cancel::Canceller;
pub use error::{DetailCode, RoarError, RoarResult, RoarStatus};
pub use gguf::{verify_gguf, GgufSummary};
