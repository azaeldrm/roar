use std::sync::{Arc, Mutex};

use roar::log::{clear_handler, set_handler, LogLevel};
use roar::{Backend, EngineOptions};

#[test]
fn log_callback_receives_lines_catches_panics_and_clears() {
    let lines: Arc<Mutex<Vec<(LogLevel, String)>>> = Arc::new(Mutex::new(Vec::new()));
    let lines_cb = Arc::clone(&lines);

    set_handler(move |level, line| {
        lines_cb.lock().unwrap().push((level, line.to_owned()));
    })
    .unwrap();

    // Triggering a missing-file engine load emits a warning line through Roar's logger.
    let _ = EngineOptions::new("missing-model-for-log-test.gguf")
        .backend(Backend::Cpu)
        .threads(1)
        .load();

    let captured = lines.lock().unwrap().clone();
    assert!(
        !captured.is_empty(),
        "expected log handler to receive at least one native log line"
    );
    assert!(
        captured
            .iter()
            .any(|(lvl, line)| *lvl == LogLevel::Warn && !line.is_empty()),
        "expected a non-empty Warn log line"
    );

    // A panicking handler must be caught by catch_unwind and never abort across FFI.
    set_handler(|_level, _line| {
        panic!("intentional panic inside log handler");
    })
    .unwrap();

    let _ = EngineOptions::new("missing-model-for-panic-test.gguf")
        .backend(Backend::Cpu)
        .threads(1)
        .load();

    // Clearing the handler stops further delivery.
    clear_handler().unwrap();

    let after_clear = Arc::new(Mutex::new(0_usize));
    let after_clear_cb = Arc::clone(&after_clear);
    set_handler(move |_level, _line| {
        *after_clear_cb.lock().unwrap() += 1;
    })
    .unwrap();
    clear_handler().unwrap();

    let _ = EngineOptions::new("missing-model-after-clear.gguf")
        .backend(Backend::Cpu)
        .threads(1)
        .load();

    assert_eq!(*after_clear.lock().unwrap(), 0);

    // Replacing/clearing a handler drops the old handler outside locks, so a Drop impl
    // that re-enters `clear_handler` must not deadlock.
    struct ReentrantDrop;
    impl Drop for ReentrantDrop {
        fn drop(&mut self) {
            let _ = clear_handler();
        }
    }
    let guard = ReentrantDrop;
    set_handler(move |_level, _line| {
        let _keep = &guard;
    })
    .unwrap();
    clear_handler().unwrap();
}
