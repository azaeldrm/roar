pub mod arch;
pub mod audio;
pub mod cancel;
pub mod catalog;
pub mod error;
pub mod gguf;
pub mod raw_thread;
pub mod text;

pub use arch::{
    BackendKind, LayerDump, LayerObserver, ModelCapabilities, RunOptions, SpeechBackend,
    SpeechModel, Timings, TranscribeOutput, VecLayerObserver,
};
pub use cancel::Canceller;
pub use error::{DetailCode, RoarError, RoarResult, RoarStatus};
