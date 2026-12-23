use std::env;
use std::fs;
use std::process;

use roar::{transcribe_file, Backend, EngineOptions, FileOptions};

fn main() {
    let mut args = env::args().skip(1);
    let Some(model_path) = args.next() else {
        eprintln!("usage: transcribe <model.gguf> <audio.wav> <output.txt>");
        process::exit(2);
    };
    let Some(wav_path) = args.next() else {
        eprintln!("usage: transcribe <model.gguf> <audio.wav> <output.txt>");
        process::exit(2);
    };
    let Some(out_path) = args.next() else {
        eprintln!("usage: transcribe <model.gguf> <audio.wav> <output.txt>");
        process::exit(2);
    };

    let mut engine = EngineOptions::new(&model_path)
        .backend(Backend::Auto)
        .load()
        .unwrap_or_else(|e| {
            eprintln!("failed to load engine: {e}");
            process::exit(1);
        });

    let transcript =
        transcribe_file(&mut engine, &wav_path, &FileOptions::new()).unwrap_or_else(|e| {
            eprintln!("transcription failed: {e}");
            process::exit(1);
        });

    if let Err(e) = fs::write(&out_path, &transcript.text) {
        eprintln!("failed to write transcript to {out_path}: {e}");
        process::exit(1);
    }

    println!(
        "wrote {} bytes (detected language: {:?}, total_ms: {:.1})",
        transcript.text.len(),
        transcript.language,
        transcript.timings.total_ms
    );
}
