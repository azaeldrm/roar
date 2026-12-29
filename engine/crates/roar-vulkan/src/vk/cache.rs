use std::ffi::c_void;
use std::fs;
use std::path::{Path, PathBuf};

use super::ffi::{
    VkDevice, VkFns, VkPhysicalDeviceProperties, VkPipelineCache, VkPipelineCacheCreateInfo,
    VK_NULL_HANDLE, VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO, VK_SUCCESS,
};

pub fn cache_filename(props: &VkPhysicalDeviceProperties, spirv_hash: u64) -> String {
    let mut uuid_hex = String::with_capacity(32);
    for b in props.pipeline_cache_uuid {
        uuid_hex.push_str(&format!("{b:02x}"));
    }
    format!(
        "roar_vk_{:04x}_{:04x}_{:08x}_{}_{:016x}.bin",
        props.vendor_id, props.device_id, props.driver_version, uuid_hex, spirv_hash
    )
}

pub fn cache_path(
    dir: Option<&Path>,
    props: &VkPhysicalDeviceProperties,
    spirv_hash: u64,
) -> Option<PathBuf> {
    dir.map(|d| d.join(cache_filename(props, spirv_hash)))
}

pub fn load_cache_bytes(path: Option<&Path>) -> Vec<u8> {
    let Some(p) = path else {
        return Vec::new();
    };
    fs::read(p).unwrap_or_default()
}

/// Atomically persist pipeline cache bytes using a temp file + rename in the same directory.
pub fn save_cache_bytes_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp_name = format!(
        ".{}.{}.tmp",
        path.file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("roar_vk_cache"),
        std::process::id()
    );
    let tmp_path = path.with_file_name(tmp_name);
    fs::write(&tmp_path, bytes)?;
    fs::rename(&tmp_path, path)?;
    Ok(())
}

#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn create_pipeline_cache(
    fns: &VkFns,
    device: VkDevice,
    init_bytes: &[u8],
) -> VkPipelineCache {
    let ci = VkPipelineCacheCreateInfo {
        s_type: VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
        p_next: std::ptr::null(),
        flags: 0,
        initial_data_size: init_bytes.len(),
        p_initial_data: if init_bytes.is_empty() {
            std::ptr::null()
        } else {
            init_bytes.as_ptr().cast::<c_void>()
        },
    };
    let mut cache: VkPipelineCache = VK_NULL_HANDLE;
    let rc = unsafe { (fns.create_pipeline_cache)(device, &ci, std::ptr::null(), &mut cache) };
    if rc == VK_SUCCESS {
        cache
    } else {
        // Retry empty if stale/corrupt cache data was rejected.
        let empty = VkPipelineCacheCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
            p_next: std::ptr::null(),
            flags: 0,
            initial_data_size: 0,
            p_initial_data: std::ptr::null(),
        };
        let _ =
            unsafe { (fns.create_pipeline_cache)(device, &empty, std::ptr::null(), &mut cache) };
        cache
    }
}

#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn persist_pipeline_cache(
    fns: &VkFns,
    device: VkDevice,
    cache: VkPipelineCache,
    path: Option<&Path>,
    init_len: usize,
) {
    let Some(p) = path else {
        return;
    };
    if cache == VK_NULL_HANDLE {
        return;
    }
    let mut sz: usize = 0;
    let rc = unsafe { (fns.get_pipeline_cache_data)(device, cache, &mut sz, std::ptr::null_mut()) };
    if rc != VK_SUCCESS || sz == 0 || sz == init_len {
        return;
    }
    let mut buf = vec![0u8; sz];
    let rc2 = unsafe {
        (fns.get_pipeline_cache_data)(device, cache, &mut sz, buf.as_mut_ptr().cast::<c_void>())
    };
    if rc2 == VK_SUCCESS && sz > 0 {
        buf.truncate(sz);
        let _ = save_cache_bytes_atomic(p, &buf);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pipeline_cache_key_and_atomic_roundtrip() {
        let props = VkPhysicalDeviceProperties {
            vendor_id: 0x10DE,
            device_id: 0x2204,
            driver_version: 0x0012_3456,
            pipeline_cache_uuid: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
            ..Default::default()
        };

        let dir = std::env::temp_dir().join(format!("roar_vk_cache_test_{}", std::process::id()));
        let p = cache_path(Some(&dir), &props, 0xDEAD_BEEF_CAFE_BABEu64).unwrap();
        let name = p.file_name().unwrap().to_str().unwrap();
        assert!(name.contains("10de_2204_00123456_"));
        assert!(name.contains("deadbeefcafebabe"));

        let payload = b"vk-cache-test-bytes-1234";
        save_cache_bytes_atomic(&p, payload).unwrap();
        let loaded = load_cache_bytes(Some(&p));
        assert_eq!(loaded, payload);

        // Overwrite atomically.
        let payload2 = b"vk-cache-updated-567890";
        save_cache_bytes_atomic(&p, payload2).unwrap();
        assert_eq!(load_cache_bytes(Some(&p)), payload2);

        let _ = fs::remove_dir_all(&dir);
    }
}
