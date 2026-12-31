use std::sync::OnceLock;

pub const LOG_INFO: i32 = 0;
pub const LOG_WARN: i32 = 1;

static LOG_SINK: OnceLock<fn(i32, &str)> = OnceLock::new();

/// Registers the process-wide log sink (leaked `OnceLock`, zero static destructors).
/// First registration wins; subsequent calls are no-ops.
pub fn register_sink(sink: fn(i32, &str)) {
    let _ = LOG_SINK.set(sink);
}

#[inline]
pub fn info(msg: &str) {
    if let Some(sink) = LOG_SINK.get() {
        sink(LOG_INFO, msg);
    }
}

#[inline]
pub fn warn(msg: &str) {
    if let Some(sink) = LOG_SINK.get() {
        sink(LOG_WARN, msg);
    }
}
