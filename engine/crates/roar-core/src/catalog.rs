use crate::arch::BackendKind;

/// One entry in the Roar model catalog (generated from `core/models.json` by `build.rs`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CatalogEntry {
    pub id: &'static str,
    pub name: &'static str,
    pub family: &'static str,
    pub license: &'static str,
    pub prefix: &'static str,
    pub file_name: &'static str,
    pub size: u64,
    pub sha256: &'static str,
    pub url: &'static str,
    pub gpu: i32,
    pub hints: i32,
    pub strict: i32,
    pub npu: i32,
    pub npu_decoder: BackendKind,
    pub gpu_backend: BackendKind,
}

include!(concat!(env!("OUT_DIR"), "/catalog_generated.rs"));

pub fn model_count() -> usize {
    MODELS.len()
}

pub fn model_at(index: usize) -> Option<&'static CatalogEntry> {
    MODELS.get(index)
}

pub fn model_find(id: &str) -> Option<&'static CatalogEntry> {
    MODELS.iter().find(|entry| entry.id == id)
}

/// Finds a catalog entry matching an exact filename (e.g. `whisper-small-q8_0-9b9c8811bbcc82a7.gguf`)
/// or matching a filename that starts with `<prefix>-` / `<prefix>.` (case-insensitive).
pub fn model_find_by_file_name(file_name: &str) -> Option<&'static CatalogEntry> {
    let lower = file_name.to_ascii_lowercase();
    if let Some(exact) = MODELS
        .iter()
        .find(|entry| entry.file_name.eq_ignore_ascii_case(&lower))
    {
        return Some(exact);
    }
    MODELS.iter().find(|entry| {
        lower.starts_with(entry.prefix)
            && matches!(
                lower.as_bytes().get(entry.prefix.len()),
                Some(b'-' | b'.' | b'_') | None
            )
    })
}

/// Finds a catalog entry by exact catalog byte size (useful when verifying renamed files).
pub fn model_find_by_size(size: u64) -> Option<&'static CatalogEntry> {
    let mut matched = None;
    for entry in MODELS {
        if entry.size == size {
            if matched.is_some() {
                return None; // ambiguous
            }
            matched = Some(entry);
        }
    }
    matched
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalog_entries_and_lookups() {
        assert_eq!(model_count(), 6);
        let whisper = model_at(0).unwrap();
        assert_eq!(whisper.id, "whisper");
        assert_eq!(whisper.family, "whisper");
        assert_eq!(whisper.license, "MIT");
        assert_eq!(model_at(5).unwrap().id, "parakeet110m");
        assert!(model_at(6).is_none());

        let nano = model_find("nano").unwrap();
        assert_eq!(nano.name, "Cohere Nano");
        assert_eq!(nano.family, "cohere");
        assert_eq!(nano.license, "Apache-2.0");
        assert!(nano.size > 0);
        assert_eq!(nano.sha256.len(), 64);
        assert!(nano.file_name.ends_with(".gguf"));
        assert_eq!(nano.strict, 1);
        assert_eq!(nano.hints, 0);
        assert_eq!(nano.npu_decoder, BackendKind::Gpu);
        assert_eq!(nano.gpu_backend, BackendKind::Vulkan);

        assert_eq!(model_find("whisperSmall").unwrap().license, "Apache-2.0");
        assert_eq!(model_find("cohere2b").unwrap().family, "cohere");
        assert_eq!(model_find("parakeetUltra").unwrap().license, "CC-BY-4.0");
        let p110 = model_find("parakeet110m").unwrap();
        assert_eq!(p110.family, "parakeet");
        assert_eq!(p110.license, "CC-BY-4.0");
        assert_eq!(p110.npu_decoder, BackendKind::Cpu);
        assert_eq!(p110.gpu_backend, BackendKind::Vulkan);
        assert!(model_find("does-not-exist").is_none());

        assert_eq!(model_find_by_file_name(nano.file_name), Some(nano));
        assert_eq!(
            model_find_by_file_name("cohere-transcribe-2.0-nano-Q8_0.gguf"),
            Some(nano)
        );
        assert_eq!(model_find_by_size(nano.size), Some(nano));
        assert!(model_find_by_file_name("custom-model.gguf").is_none());
    }
}
