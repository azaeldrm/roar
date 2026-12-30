pub mod chunker;
pub mod lanes;
pub mod live;
pub mod mel;
pub mod merge;
pub mod unicode;
pub mod wav;

pub use chunker::{
    block_rms_short, find_split_energy, level, pcm16_to_float, piece_samples, speech_span,
    split_offline, threads_for, BlockResult, Chunker, ChunkerParams, CutReason, FinishKind,
    FinishResult, Piece, SpeechEdges, SplitPiece, CAP_SAMPLES, MAX_PIECE_SAMPLES,
    MIN_PIECE_SAMPLES, SAMPLE_RATE, SILENCED_MS, SPEECH_GAP_MS, SPEECH_LEAD_MS, SPEECH_MIN_MS,
    SPEECH_TAIL_MS, VOICE_RMS,
};
pub use lanes::{
    frame_energies_f32, frame_energies_i16, plan_cuts, plan_window_cuts, slice_mel_window,
    LaneBatchPlan, LaneState, LaneWindow, WHISPER_CUT_SEARCH_RADIUS_FRAMES, WHISPER_HOP_SAMPLES,
    WHISPER_PAUSE_HALF_WINDOW_FRAMES, WHISPER_TARGET_WINDOW_FRAMES, WHISPER_WIN_FRAMES,
};
pub use live::{Live, LiveFed, LiveJob, LiveParams, LiveUpdate};
pub use mel::{drop_padding_frame, read_mel_config, Mel, MelConfig, MelFrontend, MelNormalize, MelPad};
pub use merge::merge_chunk_texts;
pub use wav::{parse_wav, read_wav_all, read_wav_samples, wav_size_pcm16, write_wav_pcm16, WavInfo};
