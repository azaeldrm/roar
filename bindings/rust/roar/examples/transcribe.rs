use std::env;
use std::fs;
use std::process;

use roar::{transcribe_file, FileOptions, RoarOptions, Route};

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

    let engine = RoarOptions::new(&model_path)
        .route(Route::Auto)
        .load()
        .unwrap_or_else(|e| {
            eprintln!("failed to load engine: {e}");
            process::exit(1);
        });

    let result = transcribe_file(&engine, &wav_path, &FileOptions::new()).unwrap_or_else(|e| {
        eprintln!("transcription failed: {e}");
        process::exit(1);
    });

    if let Err(e) = fs::write(&out_path, &result.text) {
        eprintln!("failed to write transcript to {out_path}: {e}");
        process::exit(1);
    }

    println!(
        "wrote {} bytes (route: {:?}, detail: {}, language: {:?}, total_ms: {:.1})",
        result.text.len(),
        result.route,
        result.route_detail,
        result.language,
        result.total_ms
    );
}
