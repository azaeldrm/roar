use crate::arch::BackendKind;

/// One entry in the Roar model catalog (generated from `core/models.json` by `build.rs`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CatalogEntry {
    pub id: &'static str,
    pub name: &'static str,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalog_entries_and_lookups() {
        assert_eq!(model_count(), 6);
        assert_eq!(model_at(0).unwrap().id, "whisper");
        assert_eq!(model_at(5).unwrap().id, "parakeet110m");
        assert!(model_at(6).is_none());

        let nano = model_find("nano").unwrap();
        assert_eq!(nano.name, "Cohere Nano");
        assert!(nano.size > 0);
        assert_eq!(nano.sha256.len(), 64);
        assert!(nano.file_name.ends_with(".gguf"));
        assert_eq!(nano.strict, 1);
        assert_eq!(nano.hints, 0);
        assert_eq!(nano.npu_decoder, BackendKind::Gpu);
        assert_eq!(nano.gpu_backend, BackendKind::Vulkan);

        let p110 = model_find("parakeet110m").unwrap();
        assert_eq!(p110.npu_decoder, BackendKind::Cpu);
        assert_eq!(p110.gpu_backend, BackendKind::Vulkan);
        assert!(model_find("does-not-exist").is_none());
    }
}
