pub mod buffer;
pub mod cache;
pub mod dispatch;
pub mod ffi;
pub mod matrix;
pub mod pipeline;
pub mod push;
pub mod spirv;
pub mod sync;

use std::ffi::{c_char, c_void, CStr};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicPtr, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use roar_core::cancel::CancelCheck;
use roar_core::{Canceller, RoarError, RoarResult};

use self::buffer::{alloc_buffer_raw, free_buffer, BufKind, VkBuf};
use self::cache::{cache_path, create_pipeline_cache, load_cache_bytes, persist_pipeline_cache};
use self::ffi::*;
use self::pipeline::create_compute_pipeline;
use self::sync::SyncTracker;

/// Vendor feature-tier dispatch classification (no Vulkan 1.2/1.3 extension is ever mandatory).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VkTier {
    /// Vulkan 1.1+, std430, FP32 compute, integer-decoded FP16 scales, subgroup-agnostic.
    BaselineVk11,
    /// Arm Mali Valhall (`vendorID == 0x13B5`, integrated, `subgroupSize == 16`, `shaderFloat16`).
    MaliValhall,
    /// Vulkan 1.3 + `shaderIntegerDotProduct` (DP4A `OpSDotAccSat` tiled GEMM).
    Dp4aVk13,
}

impl VkTier {
    pub fn from_env_override(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "baseline" | "vk11" | "f32" => Some(Self::BaselineVk11),
            "mali" | "valhall" => Some(Self::MaliValhall),
            "dp4a" | "vk13" => Some(Self::Dp4aVk13),
            _ => None,
        }
    }
}

pub fn select_vk_tier(
    vendor_id: u32,
    device_type: u32,
    subgroup_size: u32,
    subgroup_ops: VkFlags,
    has_fp16: bool,
    has_dp4a: bool,
    env_override: Option<&str>,
) -> VkTier {
    let want_dp4a = cfg!(roar_has_dp4a) && has_dp4a;
    let has_sg_basic = (subgroup_ops & VK_SUBGROUP_FEATURE_BASIC_BIT) != 0;
    let has_sg_shuf = has_sg_basic && (subgroup_ops & VK_SUBGROUP_FEATURE_SHUFFLE_BIT) != 0;
    let is_mali = vendor_id == VENDOR_ARM_MALI
        && device_type != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
        && subgroup_size == 16
        && has_fp16
        && has_sg_shuf;

    if let Some(ov) = env_override.and_then(VkTier::from_env_override) {
        return match ov {
            VkTier::Dp4aVk13 if want_dp4a => VkTier::Dp4aVk13,
            VkTier::MaliValhall if has_sg_shuf => VkTier::MaliValhall,
            VkTier::BaselineVk11 => VkTier::BaselineVk11,
            _ => VkTier::BaselineVk11,
        };
    }

    if is_mali {
        VkTier::MaliValhall
    } else if want_dp4a && vendor_id == VENDOR_QUALCOMM {
        // Qualcomm Adreno 7xx+ (Vulkan 1.3 + shaderIntegerDotProduct): DP4A uses integer-decoded
        // FP16 weight scales (subnormal FTZ safe), zero subgroup ops, and 4.6 KiB LDS.
        VkTier::Dp4aVk13
    } else if want_dp4a && vendor_id == VENDOR_NVIDIA {
        // Keep desktop NVIDIA on BaselineVk11 by default (env override ROAR_VK_TIER=dp4a supported).
        VkTier::BaselineVk11
    } else {
        VkTier::BaselineVk11
    }
}

/// Holds one idle Vulkan instance alive for the process lifetime on desktop Linux to work around
/// NVIDIA driver bug where GPUs disappear after ~10 instance create/destroy cycles.
#[cfg(all(unix, not(target_os = "android")))]
static KEEP_DRIVER_ALIVE: Mutex<Option<KeepAliveHandle>> = Mutex::new(None);

#[cfg(all(unix, not(target_os = "android")))]
struct KeepAliveHandle {
    _lib: *mut c_void,
    _instance: VkInstance,
}
#[cfg(all(unix, not(target_os = "android")))]
unsafe impl Send for KeepAliveHandle {}

#[cfg(unix)]
fn dlopen_vulkan() -> Option<(*mut c_void, PfnGetInstanceProcAddr)> {
    let try_handle = |handle: *mut c_void| -> Option<(*mut c_void, PfnGetInstanceProcAddr)> {
        if handle.is_null() {
            return None;
        }
        let sym = unsafe { dlsym(handle, c"vkGetInstanceProcAddr".as_ptr()) };
        if !sym.is_null() {
            let gipa: PfnGetInstanceProcAddr = unsafe { std::mem::transmute(sym) };
            return Some((handle, gipa));
        }
        unsafe {
            dlclose(handle);
        }
        None
    };

    let h0 = unsafe { dlopen(c"libvulkan.so".as_ptr(), RTLD_NOW | RTLD_LOCAL) };
    if let Some(found) = try_handle(h0) {
        return Some(found);
    }
    let h1 = unsafe { dlopen(c"libvulkan.so.1".as_ptr(), RTLD_NOW | RTLD_LOCAL) };
    try_handle(h1)
}

#[cfg(not(unix))]
fn dlopen_vulkan() -> Option<(*mut c_void, PfnGetInstanceProcAddr)> {
    None
}

fn device_rank(device_type: u32) -> i32 {
    match device_type {
        VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU => 40,
        VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU => 30,
        VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU => 20,
        _ => 10,
    }
}

pub fn probe_vulkan_available() -> bool {
    let Some((lib, gipa)) = dlopen_vulkan() else {
        return false;
    };
    let Some(create_instance) = (unsafe {
        load_instance_proc::<PfnCreateInstance>(gipa, std::ptr::null_mut(), c"vkCreateInstance")
    }) else {
        #[cfg(unix)]
        unsafe {
            dlclose(lib);
        }
        return false;
    };
    let app = VkApplicationInfo {
        s_type: VK_STRUCTURE_TYPE_APPLICATION_INFO,
        p_next: std::ptr::null(),
        p_application_name: c"roar".as_ptr(),
        application_version: 1,
        p_engine_name: c"roar-vulkan".as_ptr(),
        engine_version: 1,
        api_version: VK_API_VERSION_1_1,
    };
    let ici = VkInstanceCreateInfo {
        s_type: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        p_next: std::ptr::null(),
        flags: 0,
        p_application_info: &app,
        enabled_layer_count: 0,
        pp_enabled_layer_names: std::ptr::null(),
        enabled_extension_count: 0,
        pp_enabled_extension_names: std::ptr::null(),
    };
    let mut inst: VkInstance = std::ptr::null_mut();
    let rc = unsafe { create_instance(&ici, std::ptr::null(), &mut inst) };
    if rc != VK_SUCCESS || inst.is_null() {
        #[cfg(unix)]
        unsafe {
            dlclose(lib);
        }
        return false;
    }

    unsafe {
        if let (Some(enum_pd), Some(destroy_inst)) = (
            load_instance_proc::<PfnEnumeratePhysicalDevices>(
                gipa,
                inst,
                c"vkEnumeratePhysicalDevices",
            ),
            load_instance_proc::<PfnDestroyInstance>(gipa, inst, c"vkDestroyInstance"),
        ) {
            let mut count = 0u32;
            let rc2 = enum_pd(inst, &mut count, std::ptr::null_mut());
            #[cfg(all(unix, not(target_os = "android")))]
            {
                let mut guard = KEEP_DRIVER_ALIVE.lock().unwrap();
                if guard.is_none() {
                    *guard = Some(KeepAliveHandle {
                        _lib: lib,
                        _instance: inst,
                    });
                    return rc2 == VK_SUCCESS && count > 0;
                }
            }
            destroy_inst(inst, std::ptr::null());
            #[cfg(unix)]
            dlclose(lib);
            rc2 == VK_SUCCESS && count > 0
        } else {
            #[cfg(unix)]
            dlclose(lib);
            false
        }
    }
}

/// Probes the first Vulkan 1.1+ GPU without creating a logical device.
/// Returns `[vendor_id, subgroup_size, flags]` matching `VulkanGpu.of`:
/// - bit 0: integrated GPU
/// - bit 1: compute subgroup arithmetic
/// - bit 2: 16-bit storage + shader float16
/// - bit 3: scalar block layout
pub fn probe_vulkan_gpu() -> Option<[i32; 3]> {
    let (lib, gipa) = dlopen_vulkan()?;
    let cleanup_lib = |lib: *mut c_void| {
        #[cfg(unix)]
        unsafe {
            dlclose(lib);
        }
        #[cfg(not(unix))]
        let _ = lib;
    };

    let Some(create_instance) = (unsafe {
        load_instance_proc::<PfnCreateInstance>(gipa, std::ptr::null_mut(), c"vkCreateInstance")
    }) else {
        cleanup_lib(lib);
        return None;
    };

    let app = VkApplicationInfo {
        s_type: VK_STRUCTURE_TYPE_APPLICATION_INFO,
        p_next: std::ptr::null(),
        p_application_name: c"roar".as_ptr(),
        application_version: 1,
        p_engine_name: c"roar-vulkan".as_ptr(),
        engine_version: 1,
        api_version: VK_API_VERSION_1_1,
    };
    let ici = VkInstanceCreateInfo {
        s_type: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        p_next: std::ptr::null(),
        flags: 0,
        p_application_info: &app,
        enabled_layer_count: 0,
        pp_enabled_layer_names: std::ptr::null(),
        enabled_extension_count: 0,
        pp_enabled_extension_names: std::ptr::null(),
    };
    let mut inst: VkInstance = std::ptr::null_mut();
    if unsafe { create_instance(&ici, std::ptr::null(), &mut inst) } != VK_SUCCESS || inst.is_null()
    {
        cleanup_lib(lib);
        return None;
    }

    let finish = |inst: VkInstance, lib: *mut c_void, out: Option<[i32; 3]>| -> Option<[i32; 3]> {
        #[cfg(all(unix, not(target_os = "android")))]
        {
            let mut guard = KEEP_DRIVER_ALIVE.lock().unwrap();
            if guard.is_none() {
                *guard = Some(KeepAliveHandle {
                    _lib: lib,
                    _instance: inst,
                });
                return out;
            }
        }
        unsafe {
            if let Some(destroy_inst) =
                load_instance_proc::<PfnDestroyInstance>(gipa, inst, c"vkDestroyInstance")
            {
                destroy_inst(inst, std::ptr::null());
            }
        }
        cleanup_lib(lib);
        out
    };

    let out = unsafe {
        let enum_pd = load_instance_proc::<PfnEnumeratePhysicalDevices>(
            gipa,
            inst,
            c"vkEnumeratePhysicalDevices",
        )?;
        let get_props = load_instance_proc::<PfnGetPhysicalDeviceProperties>(
            gipa,
            inst,
            c"vkGetPhysicalDeviceProperties",
        )?;
        let get_props2 = load_instance_proc::<PfnGetPhysicalDeviceProperties2>(
            gipa,
            inst,
            c"vkGetPhysicalDeviceProperties2",
        )?;
        let get_feats2 = load_instance_proc::<PfnGetPhysicalDeviceFeatures2>(
            gipa,
            inst,
            c"vkGetPhysicalDeviceFeatures2",
        )?;
        let enum_ext = load_instance_proc::<PfnEnumerateDeviceExtensionProperties>(
            gipa,
            inst,
            c"vkEnumerateDeviceExtensionProperties",
        )?;

        let mut count = 0u32;
        if enum_pd(inst, &mut count, std::ptr::null_mut()) != VK_SUCCESS || count == 0 {
            return finish(inst, lib, None);
        }
        let mut gpus = vec![std::ptr::null_mut(); count as usize];
        if enum_pd(inst, &mut count, gpus.as_mut_ptr()) < 0 || count == 0 {
            return finish(inst, lib, None);
        }
        let gpu = gpus[0];

        let mut first = VkPhysicalDeviceProperties::default();
        get_props(gpu, &mut first);
        if first.api_version < VK_API_VERSION_1_1 {
            return finish(inst, lib, None);
        }

        let mut ext_count = 0u32;
        if enum_ext(gpu, std::ptr::null(), &mut ext_count, std::ptr::null_mut()) != VK_SUCCESS {
            return finish(inst, lib, None);
        }
        let mut exts = vec![VkExtensionProperties::default(); ext_count as usize];
        if ext_count > 0 && enum_ext(gpu, std::ptr::null(), &mut ext_count, exts.as_mut_ptr()) < 0 {
            return finish(inst, lib, None);
        }
        exts.truncate(ext_count as usize);

        let has_ext = |want: &str| -> bool {
            exts.iter().any(|e| {
                let cstr = CStr::from_ptr(e.extension_name.as_ptr().cast::<std::ffi::c_char>());
                cstr.to_str().ok() == Some(want)
            })
        };

        let mut subgroup = VkPhysicalDeviceSubgroupProperties {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
            ..Default::default()
        };
        let mut props2 = VkPhysicalDeviceProperties2 {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
            p_next: (&mut subgroup as *mut VkPhysicalDeviceSubgroupProperties).cast(),
            properties: VkPhysicalDeviceProperties::default(),
        };
        get_props2(gpu, &mut props2);

        let v12 = first.api_version >= VK_API_VERSION_1_2;
        let f16_ext = has_ext("VK_KHR_16bit_storage") && has_ext("VK_KHR_shader_float16_int8");
        let scalar_ext = has_ext("VK_EXT_scalar_block_layout");

        let mut storage = VkPhysicalDevice16BitStorageFeatures {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES,
            ..Default::default()
        };
        let mut f16 = VkPhysicalDeviceShaderFloat16Int8Features {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES,
            ..Default::default()
        };
        let mut scalar = VkPhysicalDeviceScalarBlockLayoutFeatures {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SCALAR_BLOCK_LAYOUT_FEATURES,
            ..Default::default()
        };
        let mut feats2 = VkPhysicalDeviceFeatures2 {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
            p_next: (&mut storage as *mut VkPhysicalDevice16BitStorageFeatures).cast(),
            features: VkPhysicalDeviceFeatures::default(),
        };
        if v12 || f16_ext {
            f16.p_next = feats2.p_next;
            feats2.p_next = (&mut f16 as *mut VkPhysicalDeviceShaderFloat16Int8Features).cast();
        }
        if v12 || scalar_ext {
            scalar.p_next = feats2.p_next;
            feats2.p_next = (&mut scalar as *mut VkPhysicalDeviceScalarBlockLayoutFeatures).cast();
        }
        get_feats2(gpu, &mut feats2);

        let integrated = first.device_type == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
        let subgroup_arith = (subgroup.supported_stages & VK_SHADER_STAGE_COMPUTE_BIT) != 0
            && (subgroup.supported_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0;
        let float16 =
            f16_ext && storage.storage_buffer_16bit_access != 0 && f16.shader_float16 != 0;
        let scalar_layout = scalar.scalar_block_layout != 0;

        let mut flags = 0i32;
        if integrated {
            flags |= 1 << 0;
        }
        if subgroup_arith {
            flags |= 1 << 1;
        }
        if float16 {
            flags |= 1 << 2;
        }
        if scalar_layout {
            flags |= 1 << 3;
        }
        Some([first.vendor_id as i32, subgroup.subgroup_size as i32, flags])
    };

    finish(inst, lib, out)
}

pub struct Pipelines {
    pub conv2d_sub: VkPipeline,
    pub pw_conv2d: VkPipeline,
    pub dw_conv1d: VkPipeline,
    pub norm: VkPipeline,
    pub norm_sg: VkPipeline,
    pub elem: VkPipeline,
    pub rope: VkPipeline,
    pub q8_gemm_f32: VkPipeline,
    pub q8_gemm_f32_64: VkPipeline,
    pub q8_gemm_smallm: VkPipeline,
    pub q8_gemv: VkPipeline,
    pub q8_gemv_sg: VkPipeline,
    pub q8_gemv_sg_small: VkPipeline,
    pub f32_gemm: VkPipeline,
    pub f16_gemm: VkPipeline,
    pub enc_attn: VkPipeline,
    pub enc_attn_hd64: VkPipeline,
    pub enc_attn_hd64_sg: VkPipeline,
    pub enc_attn_hd64_f16: VkPipeline,
    pub enc_attn_hd128_sg: VkPipeline,
    pub rel_pos_shift: VkPipeline,
    pub rel_pos_shift_sg: VkPipeline,
    pub dec_attn: VkPipeline,
    pub dec_attn_sg: VkPipeline,
    pub kv_write: VkPipeline,
    pub kv_write_f16: VkPipeline,
    pub argmax_s1: VkPipeline,
    pub argmax_s2: VkPipeline,
    pub whisper_pick_s1: VkPipeline,
    pub whisper_pick_s2: VkPipeline,
    pub q8_gemm_mali: VkPipeline,
    pub quant_act: VkPipeline,
    pub q8_gemm_dp4a: VkPipeline,
    pub q8_gemm_dp4a_64: VkPipeline,
}

impl Default for Pipelines {
    fn default() -> Self {
        Self {
            conv2d_sub: VK_NULL_HANDLE,
            pw_conv2d: VK_NULL_HANDLE,
            dw_conv1d: VK_NULL_HANDLE,
            norm: VK_NULL_HANDLE,
            norm_sg: VK_NULL_HANDLE,
            elem: VK_NULL_HANDLE,
            rope: VK_NULL_HANDLE,
            q8_gemm_f32: VK_NULL_HANDLE,
            q8_gemm_f32_64: VK_NULL_HANDLE,
            q8_gemm_smallm: VK_NULL_HANDLE,
            q8_gemv: VK_NULL_HANDLE,
            q8_gemv_sg: VK_NULL_HANDLE,
            q8_gemv_sg_small: VK_NULL_HANDLE,
            f32_gemm: VK_NULL_HANDLE,
            f16_gemm: VK_NULL_HANDLE,
            enc_attn: VK_NULL_HANDLE,
            enc_attn_hd64: VK_NULL_HANDLE,
            enc_attn_hd64_sg: VK_NULL_HANDLE,
            enc_attn_hd64_f16: VK_NULL_HANDLE,
            enc_attn_hd128_sg: VK_NULL_HANDLE,
            rel_pos_shift: VK_NULL_HANDLE,
            rel_pos_shift_sg: VK_NULL_HANDLE,
            dec_attn: VK_NULL_HANDLE,
            dec_attn_sg: VK_NULL_HANDLE,
            kv_write: VK_NULL_HANDLE,
            kv_write_f16: VK_NULL_HANDLE,
            argmax_s1: VK_NULL_HANDLE,
            argmax_s2: VK_NULL_HANDLE,
            whisper_pick_s1: VK_NULL_HANDLE,
            whisper_pick_s2: VK_NULL_HANDLE,
            q8_gemm_mali: VK_NULL_HANDLE,
            quant_act: VK_NULL_HANDLE,
            q8_gemm_dp4a: VK_NULL_HANDLE,
            q8_gemm_dp4a_64: VK_NULL_HANDLE,
        }
    }
}

pub const MAX_DESC_BINDINGS: usize = 8;
pub const CMD_BUF_RING: usize = 16;

pub const VK_FENCE_TIMEOUT_MS_DEFAULT: u64 = 30_000;
pub const VK_FENCE_POLL_SLICE: Duration = Duration::from_millis(25);
pub const VK_QUIESCE_WAIT: Duration = Duration::from_millis(250);

/// Selects the max MACs per queue submission before issuing a watchdog-safe `split_submit`.
/// Only discrete desktop GPUs get 250 GMACs; all integrated/mobile GPUs (including Qualcomm
/// Adreno `Dp4aVk13`, Mali, and `BaselineVk11`) default to 60 GMACs.
pub fn select_max_submit_macs(device_type: u32, env_override: Option<&str>) -> u64 {
    let default_max_macs = if device_type == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU {
        VK_MAX_SUBMIT_MACS_DEFAULT
    } else {
        VK_MAX_SUBMIT_MACS_MOBILE_DEFAULT
    };
    env_override
        .and_then(|s| s.trim().parse::<u64>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(default_max_macs)
}

/// Selects the wall-clock fence wait timeout (`ROAR_VK_FENCE_TIMEOUT_MS` positive ms override).
pub fn select_fence_timeout(env_override: Option<&str>) -> Duration {
    let ms = env_override
        .and_then(|s| s.trim().parse::<u64>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(VK_FENCE_TIMEOUT_MS_DEFAULT);
    Duration::from_millis(ms)
}

/// Bounded wait loop for an abandoned in-flight submission.
/// Returns `true` only when GPU work is known to have finished (`!submission_in_flight`,
/// `VK_SUCCESS`, or `VK_ERROR_DEVICE_LOST`). Otherwise marks `abandoned = true` and returns `false`.
pub(crate) fn quiesce_in_flight_loop(
    wait: Duration,
    submission_in_flight: &AtomicBool,
    abandoned: &AtomicBool,
    mut wait_slice: impl FnMut(Duration) -> VkResult,
) -> bool {
    if !submission_in_flight.load(Ordering::Acquire) {
        return true;
    }
    if abandoned.load(Ordering::Acquire) {
        return false;
    }
    let start = Instant::now();
    loop {
        let remaining = wait.saturating_sub(start.elapsed());
        match wait_slice(remaining) {
            VK_SUCCESS | VK_ERROR_DEVICE_LOST => {
                submission_in_flight.store(false, Ordering::Release);
                return true;
            }
            VK_TIMEOUT => {
                if start.elapsed() >= wait {
                    abandoned.store(true, Ordering::Release);
                    return false;
                }
            }
            _ => {
                abandoned.store(true, Ordering::Release);
                return false;
            }
        }
    }
}

pub(crate) fn fallback_reason(quiesced: bool, timed_out: bool) -> &'static str {
    if !quiesced {
        "abandoned_in_flight"
    } else if timed_out {
        "fence_timeout"
    } else {
        "device_lost"
    }
}

#[cfg(test)]
pub(crate) fn quiesce_and_teardown(
    quiesced: bool,
    free_buffers: impl FnOnce(),
    recycle: impl FnOnce(),
) -> bool {
    if quiesced {
        free_buffers();
        recycle();
        true
    } else {
        false
    }
}

/// Single-slot idle pool that drops displaced or mismatched entries outside the mutex lock.
struct IdleSlot<T> {
    slot: Mutex<Option<T>>,
}

impl<T> IdleSlot<T> {
    fn new() -> Self {
        Self {
            slot: Mutex::new(None),
        }
    }

    fn take_matching(&self, matches: impl FnOnce(&T) -> bool) -> Option<T> {
        let evicted;
        let result = {
            let mut guard = self.slot.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(entry) = guard.take() {
                if matches(&entry) {
                    evicted = None;
                    Some(entry)
                } else {
                    evicted = Some(entry);
                    None
                }
            } else {
                evicted = None;
                None
            }
        };
        drop(evicted);
        result
    }

    fn put_if_ready(&self, mut entry: T, prepare: impl FnOnce(&mut T) -> bool) -> bool {
        if !prepare(&mut entry) {
            drop(entry);
            return false;
        }
        let displaced = {
            let mut guard = self.slot.lock().unwrap_or_else(|p| p.into_inner());
            guard.replace(entry)
        };
        drop(displaced);
        true
    }
}

fn vk_context_pool() -> &'static IdleSlot<VkContext> {
    static POOL: OnceLock<&'static IdleSlot<VkContext>> = OnceLock::new();
    POOL.get_or_init(|| Box::leak(Box::new(IdleSlot::new())))
}

pub struct VkContext {
    lib: *mut c_void,
    pub instance: VkInstance,
    pub physical_device: VkPhysicalDevice,
    pub device: VkDevice,
    pub queue: VkQueue,
    pub queue_family: u32,
    pub fns: VkFns,

    pub props: VkPhysicalDeviceProperties,
    pub mem_props: VkPhysicalDeviceMemoryProperties,
    pub api_version: u32,
    pub is_uma: bool,
    pub max_storage_buffer_range: usize,
    pub max_push_constants_size: usize,
    pub max_compute_workgroup_count: [u32; 3],
    pub non_coherent_atom_size: u64,
    pub min_ssbo_offset_align: usize,
    pub max_shared_mem: usize,
    pub subgroup_size: u32,
    pub subgroup_ops: VkFlags,
    pub has_sg_shuf: bool,
    pub has_sg_arith: bool,
    pub use_fp16_kv: bool,
    pub has_fp16: bool,
    pub has_dp4a: bool,
    pub tier: VkTier,

    pub device_lost: AtomicBool,
    pub submission_in_flight: AtomicBool,
    pub timed_out: AtomicBool,
    pub abandoned: AtomicBool,
    pub fence_timeout: Duration,
    active_cancel_ptr: AtomicPtr<Canceller>,
    active_cancel_job: AtomicI64,
    pub max_submit_macs: u64,
    pub pending_macs: u64,

    pub pipeline_cache: VkPipelineCache,
    pub pipeline_cache_dir: Option<PathBuf>,
    pub low_priority: bool,
    pub pipeline_cache_path: Option<PathBuf>,
    pipeline_cache_init_len: usize,

    /// Shared descriptor set layouts & pipeline layouts for 1..=8 SSBO bindings.
    pub dsl: [VkDescriptorSetLayout; MAX_DESC_BINDINGS],
    pub pipe_layout: [VkPipelineLayout; MAX_DESC_BINDINGS],
    pub pipes: Pipelines,

    pub desc_pool: VkDescriptorPool,
    pub cmd_pool: VkCommandPool,
    pub cmd_bufs: Vec<VkCommandBuffer>,
    pub active_cb_idx: usize,
    pub batch_open: bool,
    pub fence: VkFence,

    pub last_pipeline: VkPipeline,
    /// Tiny 256-byte zeroed dummy SSBO bound for unused optional descriptor slots (e.g. bias).
    pub dummy_buf: VkBuf,
    pub sync: SyncTracker,
}

unsafe impl Send for VkContext {}
unsafe impl Sync for VkContext {}

impl VkContext {
    pub fn new(pipeline_cache_dir: Option<PathBuf>, low_priority: bool) -> RoarResult<Self> {
        let (lib, gipa) =
            dlopen_vulkan().ok_or_else(|| RoarError::backend("libvulkan.so unavailable"))?;

        let cleanup_lib = |l: *mut c_void| {
            #[cfg(unix)]
            unsafe {
                dlclose(l);
            }
            let _ = l;
        };

        // Negotiate instance API version (1.3 if loader supports, else 1.1).
        let mut req_api = VK_API_VERSION_1_1;
        if let Some(enum_ver) = unsafe {
            load_instance_proc::<PfnEnumerateInstanceVersion>(
                gipa,
                std::ptr::null_mut(),
                c"vkEnumerateInstanceVersion",
            )
        } {
            let mut loader_ver = 0u32;
            if unsafe { enum_ver(&mut loader_ver) } == VK_SUCCESS && loader_ver >= VK_API_VERSION_1_3
            {
                req_api = VK_API_VERSION_1_3;
            }
        }

        let Some(create_instance) = (unsafe {
            load_instance_proc::<PfnCreateInstance>(gipa, std::ptr::null_mut(), c"vkCreateInstance")
        }) else {
            cleanup_lib(lib);
            return Err(RoarError::backend("vkCreateInstance missing"));
        };

        let app = VkApplicationInfo {
            s_type: VK_STRUCTURE_TYPE_APPLICATION_INFO,
            p_next: std::ptr::null(),
            p_application_name: c"roar".as_ptr(),
            application_version: 1,
            p_engine_name: c"roar-vulkan".as_ptr(),
            engine_version: 1,
            api_version: req_api,
        };
        let ici = VkInstanceCreateInfo {
            s_type: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
            p_next: std::ptr::null(),
            flags: 0,
            p_application_info: &app,
            enabled_layer_count: 0,
            pp_enabled_layer_names: std::ptr::null(),
            enabled_extension_count: 0,
            pp_enabled_extension_names: std::ptr::null(),
        };
        let mut instance: VkInstance = std::ptr::null_mut();
        let rc = unsafe { create_instance(&ici, std::ptr::null(), &mut instance) };
        if rc != VK_SUCCESS || instance.is_null() {
            cleanup_lib(lib);
            return Err(RoarError::backend(format!(
                "vkCreateInstance failed: {rc}"
            )));
        }

        macro_rules! inst_fn {
            ($ty:ty, $name:literal) => {
                unsafe { load_instance_proc::<$ty>(gipa, instance, $name) }.ok_or_else(|| {
                    RoarError::backend(format!("missing Vulkan symbol {}", $name.to_string_lossy()))
                })?
            };
        }

        let destroy_instance: PfnDestroyInstance = inst_fn!(PfnDestroyInstance, c"vkDestroyInstance");
        let enumerate_physical_devices: PfnEnumeratePhysicalDevices =
            inst_fn!(PfnEnumeratePhysicalDevices, c"vkEnumeratePhysicalDevices");
        let get_physical_device_properties: PfnGetPhysicalDeviceProperties = inst_fn!(
            PfnGetPhysicalDeviceProperties,
            c"vkGetPhysicalDeviceProperties"
        );
        let get_physical_device_properties2: Option<PfnGetPhysicalDeviceProperties2> = unsafe {
            load_instance_proc(gipa, instance, c"vkGetPhysicalDeviceProperties2")
        };
        let get_physical_device_features2: Option<PfnGetPhysicalDeviceFeatures2> = unsafe {
            load_instance_proc(gipa, instance, c"vkGetPhysicalDeviceFeatures2")
        };
        let get_physical_device_memory_properties: PfnGetPhysicalDeviceMemoryProperties = inst_fn!(
            PfnGetPhysicalDeviceMemoryProperties,
            c"vkGetPhysicalDeviceMemoryProperties"
        );
        let get_physical_device_queue_family_properties: PfnGetPhysicalDeviceQueueFamilyProperties = inst_fn!(
            PfnGetPhysicalDeviceQueueFamilyProperties,
            c"vkGetPhysicalDeviceQueueFamilyProperties"
        );
        let enumerate_device_extension_properties: PfnEnumerateDeviceExtensionProperties = inst_fn!(
            PfnEnumerateDeviceExtensionProperties,
            c"vkEnumerateDeviceExtensionProperties"
        );
        let create_device: PfnCreateDevice = inst_fn!(PfnCreateDevice, c"vkCreateDevice");
        let gdpa: Option<PfnGetDeviceProcAddr> =
            unsafe { load_instance_proc(gipa, instance, c"vkGetDeviceProcAddr") };

        // Keep one driver instance alive on desktop Linux NVIDIA.
        #[cfg(all(unix, not(target_os = "android")))]
        {
            let mut guard = KEEP_DRIVER_ALIVE.lock().unwrap();
            if guard.is_none() {
                let mut alive_inst: VkInstance = std::ptr::null_mut();
                if unsafe { create_instance(&ici, std::ptr::null(), &mut alive_inst) } == VK_SUCCESS
                    && !alive_inst.is_null()
                {
                    *guard = Some(KeepAliveHandle {
                        _lib: lib,
                        _instance: alive_inst,
                    });
                }
            }
        }

        // Enumerate physical devices.
        let mut pd_count = 0u32;
        let rc = unsafe { enumerate_physical_devices(instance, &mut pd_count, std::ptr::null_mut()) };
        if rc != VK_SUCCESS || pd_count == 0 {
            unsafe { destroy_instance(instance, std::ptr::null()) };
            return Err(RoarError::backend("no Vulkan physical devices"));
        }
        let mut pds = vec![std::ptr::null_mut(); pd_count as usize];
        let rc = unsafe { enumerate_physical_devices(instance, &mut pd_count, pds.as_mut_ptr()) };
        if rc != VK_SUCCESS {
            unsafe { destroy_instance(instance, std::ptr::null()) };
            return Err(RoarError::backend("vkEnumeratePhysicalDevices failed"));
        }

        let dev_override = std::env::var("ROAR_VK_DEVICE")
            .ok()
            .and_then(|s| s.parse::<usize>().ok());

        let mut chosen_pd: VkPhysicalDevice = std::ptr::null_mut();
        let mut chosen_props = VkPhysicalDeviceProperties::default();
        let mut chosen_qf = 0u32;
        let mut best_rank = -1i32;

        for (idx, &pd) in pds.iter().enumerate() {
            let mut props = VkPhysicalDeviceProperties::default();
            unsafe { get_physical_device_properties(pd, &mut props) };
            if props.api_version < VK_API_VERSION_1_1 {
                continue;
            }
            let mut qf_count = 0u32;
            unsafe { get_physical_device_queue_family_properties(pd, &mut qf_count, std::ptr::null_mut()) };
            let mut qfs = vec![VkQueueFamilyProperties::default(); qf_count as usize];
            unsafe { get_physical_device_queue_family_properties(pd, &mut qf_count, qfs.as_mut_ptr()) };
            let Some(qf_idx) = qfs.iter().position(|q| (q.queue_flags & VK_QUEUE_COMPUTE_BIT) != 0)
            else {
                continue;
            };

            if dev_override == Some(idx) {
                chosen_pd = pd;
                chosen_props = props;
                chosen_qf = qf_idx as u32;
                break;
            }
            let r = device_rank(props.device_type);
            if r > best_rank {
                best_rank = r;
                chosen_pd = pd;
                chosen_props = props;
                chosen_qf = qf_idx as u32;
            }
        }

        if chosen_pd.is_null() {
            unsafe { destroy_instance(instance, std::ptr::null()) };
            return Err(RoarError::backend("no Vulkan 1.1+ compute GPU found"));
        }

        let mut mem_props = VkPhysicalDeviceMemoryProperties::default();
        unsafe { get_physical_device_memory_properties(chosen_pd, &mut mem_props) };

        let dl_hv_coh = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
            | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
            | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        let has_unified_mem = (0..mem_props.memory_type_count).any(|i| {
            let f = mem_props.memory_types[i as usize].property_flags;
            (f & dl_hv_coh) == dl_hv_coh
        });
        let is_uma = chosen_props.device_type != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU && has_unified_mem;

        // Query subgroup properties & optional Vulkan 1.2/1.3 features safely.
        let mut subgroup_size = 32u32;
        let mut subgroup_ops: VkFlags = 0;
        let mut subgroup_stages: VkFlags = 0;
        if let Some(gp2) = get_physical_device_properties2 {
            let mut sg = VkPhysicalDeviceSubgroupProperties {
                s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
                p_next: std::ptr::null_mut(),
                ..Default::default()
            };
            let mut p2 = VkPhysicalDeviceProperties2 {
                s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
                p_next: (&mut sg as *mut VkPhysicalDeviceSubgroupProperties).cast::<c_void>(),
                properties: VkPhysicalDeviceProperties::default(),
            };
            unsafe { gp2(chosen_pd, &mut p2) };
            subgroup_size = sg.subgroup_size;
            subgroup_ops = sg.supported_operations;
            subgroup_stages = sg.supported_stages;
        }
        let sg_compute = (subgroup_stages & VK_SHADER_STAGE_COMPUTE_BIT) != 0
            && (subgroup_ops & VK_SUBGROUP_FEATURE_BASIC_BIT) != 0;
        let has_sg_shuf = sg_compute && (subgroup_ops & VK_SUBGROUP_FEATURE_SHUFFLE_BIT) != 0;
        let has_sg_arith = sg_compute && (subgroup_ops & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0;

        let can_vk12 = req_api >= VK_API_VERSION_1_2 && chosen_props.api_version >= VK_API_VERSION_1_2;
        let can_vk13 = req_api >= VK_API_VERSION_1_3 && chosen_props.api_version >= VK_API_VERSION_1_3;

        let mut has_fp16 = false;
        let mut has_dp4a = false;
        if let Some(gf2) = get_physical_device_features2 {
            let mut f16_i8 = VkPhysicalDeviceShaderFloat16Int8Features {
                s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES,
                p_next: std::ptr::null_mut(),
                shader_float16: VK_FALSE,
                shader_int8: VK_FALSE,
            };
            let mut dp4a_feat = VkPhysicalDeviceShaderIntegerDotProductFeatures {
                s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES,
                p_next: std::ptr::null_mut(),
                shader_integer_dot_product: VK_FALSE,
            };
            let mut p_next: *mut c_void = std::ptr::null_mut();
            if can_vk12 {
                f16_i8.p_next = p_next;
                p_next = (&mut f16_i8 as *mut VkPhysicalDeviceShaderFloat16Int8Features).cast::<c_void>();
            }
            if can_vk13 {
                dp4a_feat.p_next = p_next;
                p_next = (&mut dp4a_feat as *mut VkPhysicalDeviceShaderIntegerDotProductFeatures)
                    .cast::<c_void>();
            }
            let mut f2 = VkPhysicalDeviceFeatures2 {
                s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
                p_next,
                features: VkPhysicalDeviceFeatures::default(),
            };
            unsafe { gf2(chosen_pd, &mut f2) };
            has_fp16 = f16_i8.shader_float16 == VK_TRUE;
            has_dp4a = dp4a_feat.shader_integer_dot_product == VK_TRUE;
        }

        // Check device extensions for global priority.
        let mut ext_count = 0u32;
        let _ = unsafe {
            enumerate_device_extension_properties(
                chosen_pd,
                std::ptr::null(),
                &mut ext_count,
                std::ptr::null_mut(),
            )
        };
        let mut exts = vec![VkExtensionProperties::default(); ext_count as usize];
        if ext_count > 0 {
            let _ = unsafe {
                enumerate_device_extension_properties(
                    chosen_pd,
                    std::ptr::null(),
                    &mut ext_count,
                    exts.as_mut_ptr(),
                )
            };
        }
        let has_ext = |name: &str| {
            exts.iter().any(|e| {
                let len = e.extension_name.iter().position(|&b| b == 0).unwrap_or(256);
                std::str::from_utf8(&e.extension_name[..len]).ok() == Some(name)
            })
        };
        let gp_ext: Option<&CStr> = if low_priority {
            if has_ext("VK_KHR_global_priority") {
                Some(c"VK_KHR_global_priority")
            } else if has_ext("VK_EXT_global_priority") {
                Some(c"VK_EXT_global_priority")
            } else {
                None
            }
        } else {
            None
        };

        // Explicitly disable robustBufferAccess (Mali/Adreno perf); all buffers padded by 256 B.
        let mut enabled_features = VkPhysicalDeviceFeatures::default();
        enabled_features.set_robust_buffer_access(false);

        let mut req_f16_i8 = VkPhysicalDeviceShaderFloat16Int8Features {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES,
            p_next: std::ptr::null_mut(),
            shader_float16: if has_fp16 { VK_TRUE } else { VK_FALSE },
            // Deliberately keep shaderInt8 disabled.
            shader_int8: VK_FALSE,
        };
        let mut req_dp4a = VkPhysicalDeviceShaderIntegerDotProductFeatures {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES,
            p_next: std::ptr::null_mut(),
            shader_integer_dot_product: if has_dp4a { VK_TRUE } else { VK_FALSE },
        };
        let mut dev_pnext: *mut c_void = std::ptr::null_mut();
        if can_vk12 && has_fp16 {
            req_f16_i8.p_next = dev_pnext;
            dev_pnext = (&mut req_f16_i8 as *mut VkPhysicalDeviceShaderFloat16Int8Features).cast::<c_void>();
        }
        if can_vk13 && has_dp4a {
            req_dp4a.p_next = dev_pnext;
            dev_pnext = (&mut req_dp4a as *mut VkPhysicalDeviceShaderIntegerDotProductFeatures).cast::<c_void>();
        }

        let prio: f32 = 1.0;
        let gp_ci = VkDeviceQueueGlobalPriorityCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO,
            p_next: std::ptr::null(),
            global_priority: VK_QUEUE_GLOBAL_PRIORITY_LOW,
        };
        let create_dev_attempt = |use_gp: bool| -> (VkResult, VkDevice) {
            let mut ext_ptrs: Vec<*const c_char> = Vec::new();
            let q_pnext = if use_gp {
                if let Some(ext) = gp_ext {
                    ext_ptrs.push(ext.as_ptr());
                    (&gp_ci as *const VkDeviceQueueGlobalPriorityCreateInfo).cast::<c_void>()
                } else {
                    std::ptr::null()
                }
            } else {
                std::ptr::null()
            };
            let qci = VkDeviceQueueCreateInfo {
                s_type: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                p_next: q_pnext,
                flags: 0,
                queue_family_index: chosen_qf,
                queue_count: 1,
                p_queue_priorities: &prio,
            };
            let dci = VkDeviceCreateInfo {
                s_type: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
                p_next: dev_pnext,
                flags: 0,
                queue_create_info_count: 1,
                p_queue_create_infos: &qci,
                enabled_layer_count: 0,
                pp_enabled_layer_names: std::ptr::null(),
                enabled_extension_count: ext_ptrs.len() as u32,
                pp_enabled_extension_names: if ext_ptrs.is_empty() {
                    std::ptr::null()
                } else {
                    ext_ptrs.as_ptr()
                },
                p_enabled_features: &enabled_features,
            };
            let mut dev: VkDevice = std::ptr::null_mut();
            let r = unsafe { create_device(chosen_pd, &dci, std::ptr::null(), &mut dev) };
            (r, dev)
        };

        let (mut dev_rc, mut device) = create_dev_attempt(gp_ext.is_some());
        if dev_rc != VK_SUCCESS && gp_ext.is_some() {
            // Silently retry without low global priority if refused (e.g. VK_ERROR_NOT_PERMITTED).
            let (rc2, dev2) = create_dev_attempt(false);
            dev_rc = rc2;
            device = dev2;
        }
        if dev_rc != VK_SUCCESS || device.is_null() {
            unsafe { destroy_instance(instance, std::ptr::null()) };
            return Err(RoarError::backend(format!(
                "vkCreateDevice failed: {dev_rc}"
            )));
        }

        macro_rules! dev_fn {
            ($ty:ty, $name:literal) => {
                unsafe { load_device_proc::<$ty>(gdpa, device, gipa, instance, $name) }.ok_or_else(
                    || {
                        RoarError::backend(format!(
                            "missing Vulkan device symbol {}",
                            $name.to_string_lossy()
                        ))
                    },
                )?
            };
        }

        let fns = VkFns {
            gipa,
            gdpa,
            create_instance,
            destroy_instance,
            enumerate_physical_devices,
            get_physical_device_properties,
            get_physical_device_properties2,
            get_physical_device_features2,
            get_physical_device_memory_properties,
            get_physical_device_queue_family_properties,
            enumerate_device_extension_properties,
            create_device,
            destroy_device: dev_fn!(PfnDestroyDevice, c"vkDestroyDevice"),
            // Always call vkGetDeviceQueue (never vkGetDeviceQueue2 — avoids Mali-G710 NULL bug!).
            get_device_queue: dev_fn!(PfnGetDeviceQueue, c"vkGetDeviceQueue"),
            device_wait_idle: dev_fn!(PfnDeviceWaitIdle, c"vkDeviceWaitIdle"),
            queue_submit: dev_fn!(PfnQueueSubmit, c"vkQueueSubmit"),
            queue_wait_idle: dev_fn!(PfnQueueWaitIdle, c"vkQueueWaitIdle"),
            allocate_memory: dev_fn!(PfnAllocateMemory, c"vkAllocateMemory"),
            free_memory: dev_fn!(PfnFreeMemory, c"vkFreeMemory"),
            map_memory: dev_fn!(PfnMapMemory, c"vkMapMemory"),
            unmap_memory: dev_fn!(PfnUnmapMemory, c"vkUnmapMemory"),
            flush_mapped_memory_ranges: dev_fn!(
                PfnFlushMappedMemoryRanges,
                c"vkFlushMappedMemoryRanges"
            ),
            invalidate_mapped_memory_ranges: dev_fn!(
                PfnInvalidateMappedMemoryRanges,
                c"vkInvalidateMappedMemoryRanges"
            ),
            create_buffer: dev_fn!(PfnCreateBuffer, c"vkCreateBuffer"),
            destroy_buffer: dev_fn!(PfnDestroyBuffer, c"vkDestroyBuffer"),
            get_buffer_memory_requirements: dev_fn!(
                PfnGetBufferMemoryRequirements,
                c"vkGetBufferMemoryRequirements"
            ),
            bind_buffer_memory: dev_fn!(PfnBindBufferMemory, c"vkBindBufferMemory"),
            create_shader_module: dev_fn!(PfnCreateShaderModule, c"vkCreateShaderModule"),
            destroy_shader_module: dev_fn!(PfnDestroyShaderModule, c"vkDestroyShaderModule"),
            create_pipeline_cache: dev_fn!(PfnCreatePipelineCache, c"vkCreatePipelineCache"),
            destroy_pipeline_cache: dev_fn!(PfnDestroyPipelineCache, c"vkDestroyPipelineCache"),
            get_pipeline_cache_data: dev_fn!(PfnGetPipelineCacheData, c"vkGetPipelineCacheData"),
            create_descriptor_set_layout: dev_fn!(
                PfnCreateDescriptorSetLayout,
                c"vkCreateDescriptorSetLayout"
            ),
            destroy_descriptor_set_layout: dev_fn!(
                PfnDestroyDescriptorSetLayout,
                c"vkDestroyDescriptorSetLayout"
            ),
            create_pipeline_layout: dev_fn!(PfnCreatePipelineLayout, c"vkCreatePipelineLayout"),
            destroy_pipeline_layout: dev_fn!(PfnDestroyPipelineLayout, c"vkDestroyPipelineLayout"),
            create_compute_pipelines: dev_fn!(PfnCreateComputePipelines, c"vkCreateComputePipelines"),
            destroy_pipeline: dev_fn!(PfnDestroyPipeline, c"vkDestroyPipeline"),
            create_descriptor_pool: dev_fn!(PfnCreateDescriptorPool, c"vkCreateDescriptorPool"),
            destroy_descriptor_pool: dev_fn!(PfnDestroyDescriptorPool, c"vkDestroyDescriptorPool"),
            reset_descriptor_pool: dev_fn!(PfnResetDescriptorPool, c"vkResetDescriptorPool"),
            allocate_descriptor_sets: dev_fn!(PfnAllocateDescriptorSets, c"vkAllocateDescriptorSets"),
            update_descriptor_sets: dev_fn!(PfnUpdateDescriptorSets, c"vkUpdateDescriptorSets"),
            create_command_pool: dev_fn!(PfnCreateCommandPool, c"vkCreateCommandPool"),
            destroy_command_pool: dev_fn!(PfnDestroyCommandPool, c"vkDestroyCommandPool"),
            allocate_command_buffers: dev_fn!(PfnAllocateCommandBuffers, c"vkAllocateCommandBuffers"),
            reset_command_buffer: dev_fn!(PfnResetCommandBuffer, c"vkResetCommandBuffer"),
            begin_command_buffer: dev_fn!(PfnBeginCommandBuffer, c"vkBeginCommandBuffer"),
            end_command_buffer: dev_fn!(PfnEndCommandBuffer, c"vkEndCommandBuffer"),
            cmd_bind_pipeline: dev_fn!(PfnCmdBindPipeline, c"vkCmdBindPipeline"),
            cmd_bind_descriptor_sets: dev_fn!(PfnCmdBindDescriptorSets, c"vkCmdBindDescriptorSets"),
            cmd_push_constants: dev_fn!(PfnCmdPushConstants, c"vkCmdPushConstants"),
            cmd_dispatch: dev_fn!(PfnCmdDispatch, c"vkCmdDispatch"),
            cmd_copy_buffer: dev_fn!(PfnCmdCopyBuffer, c"vkCmdCopyBuffer"),
            cmd_pipeline_barrier: dev_fn!(PfnCmdPipelineBarrier, c"vkCmdPipelineBarrier"),
            create_fence: dev_fn!(PfnCreateFence, c"vkCreateFence"),
            destroy_fence: dev_fn!(PfnDestroyFence, c"vkDestroyFence"),
            reset_fences: dev_fn!(PfnResetFences, c"vkResetFences"),
            wait_for_fences: dev_fn!(PfnWaitForFences, c"vkWaitForFences"),
        };

        let mut queue: VkQueue = std::ptr::null_mut();
        unsafe { (fns.get_device_queue)(device, chosen_qf, 0, &mut queue) };
        if queue.is_null() {
            unsafe {
                (fns.destroy_device)(device, std::ptr::null());
                (fns.destroy_instance)(instance, std::ptr::null());
            }
            return Err(RoarError::backend("vkGetDeviceQueue returned NULL"));
        }

        let max_storage_buffer_range =
            (chosen_props.limits.max_storage_buffer_range as usize).max(128 * 1024 * 1024);
        let max_push_constants_size =
            (chosen_props.limits.max_push_constants_size as usize).max(128);
        let shared_push = max_push_constants_size.min(VK_MAX_PUSH_CONSTANTS_ALLOWED) as u32;
        let max_compute_workgroup_count = [
            chosen_props.limits.max_compute_work_group_count[0].max(65535),
            chosen_props.limits.max_compute_work_group_count[1].max(65535),
            chosen_props.limits.max_compute_work_group_count[2].max(65535),
        ];
        let non_coherent_atom_size = chosen_props.limits.non_coherent_atom_size.max(1);
        let min_ssbo_offset_align =
            (chosen_props.limits.min_storage_buffer_offset_alignment as usize).max(128);
        let max_shared_mem = chosen_props.limits.max_compute_shared_memory_size as usize;

        // Shared descriptor set layouts & pipeline layouts for 1..=8 SSBO bindings.
        let mut dsl = [VK_NULL_HANDLE; MAX_DESC_BINDINGS];
        let mut pipe_layout = [VK_NULL_HANDLE; MAX_DESC_BINDINGS];
        for n in 1..=MAX_DESC_BINDINGS {
            let bindings: Vec<VkDescriptorSetLayoutBinding> = (0..n)
                .map(|b| VkDescriptorSetLayoutBinding {
                    binding: b as u32,
                    descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    descriptor_count: 1,
                    stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                    p_immutable_samplers: std::ptr::null(),
                })
                .collect();
            let dsl_ci = VkDescriptorSetLayoutCreateInfo {
                s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                p_next: std::ptr::null(),
                flags: 0,
                binding_count: n as u32,
                p_bindings: bindings.as_ptr(),
            };
            let rc = unsafe {
                (fns.create_descriptor_set_layout)(
                    device,
                    &dsl_ci,
                    std::ptr::null(),
                    &mut dsl[n - 1],
                )
            };
            if rc != VK_SUCCESS {
                return Err(RoarError::backend(format!(
                    "vkCreateDescriptorSetLayout({n}) failed: {rc}"
                )));
            }
            let pc_range = VkPushConstantRange {
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                offset: 0,
                size: shared_push,
            };
            let pl_ci = VkPipelineLayoutCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                p_next: std::ptr::null(),
                flags: 0,
                set_layout_count: 1,
                p_set_layouts: &dsl[n - 1],
                push_constant_range_count: 1,
                p_push_constant_ranges: &pc_range,
            };
            let rc2 = unsafe {
                (fns.create_pipeline_layout)(
                    device,
                    &pl_ci,
                    std::ptr::null(),
                    &mut pipe_layout[n - 1],
                )
            };
            if rc2 != VK_SUCCESS {
                return Err(RoarError::backend(format!(
                    "vkCreatePipelineLayout({n}) failed: {rc2}"
                )));
            }
        }

        // Transient descriptor pool (reset ONLY at begin_batch(), never inside split_submit!).
        let pool_size = VkDescriptorPoolSize {
            descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptor_count: 65536,
        };
        let dp_ci = VkDescriptorPoolCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            p_next: std::ptr::null(),
            flags: 0,
            max_sets: 16384,
            pool_size_count: 1,
            p_pool_sizes: &pool_size,
        };
        let mut desc_pool: VkDescriptorPool = VK_NULL_HANDLE;
        let rc = unsafe { (fns.create_descriptor_pool)(device, &dp_ci, std::ptr::null(), &mut desc_pool) };
        if rc != VK_SUCCESS {
            return Err(RoarError::backend(format!(
                "vkCreateDescriptorPool failed: {rc}"
            )));
        }

        // Command pool + ring of command buffers for watchdog-safe split_submit.
        let cp_ci = VkCommandPoolCreateInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            p_next: std::ptr::null(),
            flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
            queue_family_index: chosen_qf,
        };
        let mut cmd_pool: VkCommandPool = VK_NULL_HANDLE;
        let rc = unsafe { (fns.create_command_pool)(device, &cp_ci, std::ptr::null(), &mut cmd_pool) };
        if rc != VK_SUCCESS {
            return Err(RoarError::backend(format!(
                "vkCreateCommandPool failed: {rc}"
            )));
        }
        let mut cmd_bufs = vec![std::ptr::null_mut(); CMD_BUF_RING];
        let cb_ai = VkCommandBufferAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            p_next: std::ptr::null(),
            command_pool: cmd_pool,
            level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            command_buffer_count: CMD_BUF_RING as u32,
        };
        let rc = unsafe { (fns.allocate_command_buffers)(device, &cb_ai, cmd_bufs.as_mut_ptr()) };
        if rc != VK_SUCCESS {
            return Err(RoarError::backend(format!(
                "vkAllocateCommandBuffers failed: {rc}"
            )));
        }

        let f_ci = VkFenceCreateInfo {
            s_type: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
            p_next: std::ptr::null(),
            flags: 0,
        };
        let mut fence: VkFence = VK_NULL_HANDLE;
        let rc = unsafe { (fns.create_fence)(device, &f_ci, std::ptr::null(), &mut fence) };
        if rc != VK_SUCCESS {
            return Err(RoarError::backend(format!("vkCreateFence failed: {rc}")));
        }

        // Load pipeline cache atomically from disk.
        let spv_hash = spirv::spirv_hash();
        let pcache_path = cache_path(pipeline_cache_dir.as_deref(), &chosen_props, spv_hash);
        let init_cache = load_cache_bytes(pcache_path.as_deref());
        let pipeline_cache_init_len = init_cache.len();
        let pipeline_cache = create_pipeline_cache(&fns, device, &init_cache);

        let env_tier = std::env::var("ROAR_VK_TIER").ok();
        let tier = select_vk_tier(
            chosen_props.vendor_id,
            chosen_props.device_type,
            subgroup_size,
            subgroup_ops,
            has_fp16,
            has_dp4a,
            env_tier.as_deref(),
        );

        let max_submit_macs = select_max_submit_macs(
            chosen_props.device_type,
            std::env::var("ROAR_VK_MAX_SUBMIT_MACS").ok().as_deref(),
        );
        let fence_timeout = select_fence_timeout(
            std::env::var("ROAR_VK_FENCE_TIMEOUT_MS").ok().as_deref(),
        );

        let env_flag = |key: &str| -> bool {
            std::env::var(key)
                .ok()
                .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        };
        let no_sg = env_flag("ROAR_VK_NO_SG");
        let use_fp16_kv = !env_flag("ROAR_VK_KV_FP32");
        let attn_f32 = env_flag("ROAR_VK_ATTN_F32");

        // Compile pipelines for all required shaders (+ subgroup + Mali + optional DP4A).
        let mk = |spv: &[u8], n_bind: usize, name: &str| -> RoarResult<VkPipeline> {
            create_compute_pipeline(&fns, device, pipeline_cache, pipe_layout[n_bind - 1], spv, name)
        };
        let can_64_lds = max_shared_mem >= 17 * 1024;
        let can_attn64_lds = max_shared_mem >= 16 * 1024;
        let sg_mult8 = matches!(subgroup_size, 8 | 16 | 32 | 64);
        let sg_mult16 = matches!(subgroup_size, 16 | 32 | 64);
        let enable_sg_shuf = !no_sg && has_sg_shuf;
        let enable_sg_arith = !no_sg && has_sg_arith;
        let pipes = Pipelines {
            conv2d_sub: mk(spirv::RK_CONV2D_SUB, 4, "rk_conv2d_sub")?,
            pw_conv2d: mk(spirv::RK_PW_CONV2D, 4, "rk_pw_conv2d")?,
            dw_conv1d: mk(spirv::RK_DW_CONV1D, 6, "rk_dw_conv1d")?,
            norm: mk(spirv::RK_NORM, 5, "rk_norm")?,
            norm_sg: if enable_sg_arith && sg_mult16 {
                mk(spirv::RK_NORM_SG, 5, "rk_norm_sg").unwrap_or(VK_NULL_HANDLE)
            } else {
                VK_NULL_HANDLE
            },
            elem: mk(spirv::RK_ELEM, 5, "rk_elem")?,
            rope: mk(spirv::RK_ROPE, 3, "rk_rope")?,
            q8_gemm_f32: mk(spirv::RK_Q8_GEMM_F32, 5, "rk_q8_gemm_f32")?,
            q8_gemm_f32_64: if can_64_lds {
                mk(spirv::RK_Q8_GEMM_F32_64, 5, "rk_q8_gemm_f32_64").unwrap_or(VK_NULL_HANDLE)
            } else {
                VK_NULL_HANDLE
            },
            q8_gemm_smallm: if enable_sg_shuf && sg_mult8 {
                mk(spirv::RK_Q8_GEMM_SMALLM, 5, "rk_q8_gemm_smallm").unwrap_or(VK_NULL_HANDLE)
            } else {
                VK_NULL_HANDLE
            },
            q8_gemv: mk(spirv::RK_Q8_GEMV, 5, "rk_q8_gemv")?,
            q8_gemv_sg: if enable_sg_shuf && sg_mult8 {
                mk(spirv::RK_Q8_GEMV_SG, 5, "rk_q8_gemv_sg").unwrap_or(VK_NULL_HANDLE)
            } else {
                VK_NULL_HANDLE
            },
            q8_gemv_sg_small: if enable_sg_shuf && sg_mult8 {
                mk(spirv::RK_Q8_GEMV_SG_SMALL, 5, "rk_q8_gemv_sg_small").unwrap_or(VK_NULL_HANDLE)
            } else {
                VK_NULL_HANDLE
            },
            f32_gemm: mk(spirv::RK_F32_GEMM, 4, "rk_f32_gemm")?,
            f16_gemm: mk(spirv::RK_F16_GEMM, 4, "rk_f16_gemm")?,
            enc_attn: mk(spirv::RK_ENC_ATTN, 4, "rk_enc_attn")?,
            enc_attn_hd64: if can_attn64_lds {
                mk(spirv::RK_ENC_ATTN_HD64, 4, "rk_enc_attn_hd64").unwrap_or(VK_NULL_HANDLE)
            } else {
                VK_NULL_HANDLE
            },
            enc_attn_hd64_sg: if enable_sg_shuf && sg_mult8 && can_attn64_lds {
                mk(spirv::RK_ENC_ATTN_HD64_SG, 4, "rk_enc_attn_hd64_sg").unwrap_or(VK_NULL_HANDLE)
            } else {
                VK_NULL_HANDLE
            },
            enc_attn_hd64_f16: if can_vk12
                && has_fp16
                && enable_sg_shuf
                && sg_mult8
                && max_shared_mem >= 8192
                && !attn_f32
            {
                mk(spirv::RK_ENC_ATTN_HD64_F16, 4, "rk_enc_attn_hd64_f16").unwrap_or(VK_NULL_HANDLE)
            } else {
                VK_NULL_HANDLE
            },
            enc_attn_hd128_sg: if enable_sg_shuf && sg_mult16 && can_attn64_lds {
                mk(spirv::RK_ENC_ATTN_HD128_SG, 4, "rk_enc_attn_hd128_sg").unwrap_or(VK_NULL_HANDLE)
            } else {
                VK_NULL_HANDLE
            },
            rel_pos_shift: mk(spirv::RK_REL_POS_SHIFT, 7, "rk_rel_pos_shift")?,
            rel_pos_shift_sg: if enable_sg_shuf && sg_mult16 && can_attn64_lds {
                mk(spirv::RK_REL_POS_SHIFT_SG, 7, "rk_rel_pos_shift_sg").unwrap_or(VK_NULL_HANDLE)
            } else {
                VK_NULL_HANDLE
            },
            dec_attn: mk(spirv::RK_DEC_ATTN, 4, "rk_dec_attn")?,
            dec_attn_sg: if enable_sg_shuf && sg_mult16 {
                mk(spirv::RK_DEC_ATTN_SG, 4, "rk_dec_attn_sg").unwrap_or(VK_NULL_HANDLE)
            } else {
                VK_NULL_HANDLE
            },
            kv_write: mk(spirv::RK_KV_WRITE, 2, "rk_kv_write")?,
            kv_write_f16: mk(spirv::RK_KV_WRITE_F16, 2, "rk_kv_write_f16")?,
            argmax_s1: mk(spirv::RK_ARGMAX_S1, 3, "rk_argmax_s1")?,
            argmax_s2: mk(spirv::RK_ARGMAX_S2, 3, "rk_argmax_s2")?,
            whisper_pick_s1: mk(spirv::RK_WHISPER_PICK_S1, 5, "rk_whisper_pick_s1")?,
            whisper_pick_s2: mk(spirv::RK_WHISPER_PICK_S2, 5, "rk_whisper_pick_s2")?,
            q8_gemm_mali: if enable_sg_shuf && tier == VkTier::MaliValhall {
                mk(spirv::RK_Q8_GEMM_MALI, 5, "rk_q8_gemm_mali").unwrap_or(VK_NULL_HANDLE)
            } else {
                VK_NULL_HANDLE
            },
            quant_act: if tier == VkTier::Dp4aVk13 {
                mk(spirv::RK_QUANT_ACT, 3, "rk_quant_act").unwrap_or(VK_NULL_HANDLE)
            } else {
                VK_NULL_HANDLE
            },
            q8_gemm_dp4a: if tier == VkTier::Dp4aVk13 && cfg!(roar_has_dp4a) {
                mk(spirv::RK_Q8_GEMM_DP4A, 6, "rk_q8_gemm_dp4a").unwrap_or(VK_NULL_HANDLE)
            } else {
                VK_NULL_HANDLE
            },
            q8_gemm_dp4a_64: if tier == VkTier::Dp4aVk13 && cfg!(roar_has_dp4a) {
                mk(spirv::RK_Q8_GEMM_DP4A_64, 6, "rk_q8_gemm_dp4a_64").unwrap_or(VK_NULL_HANDLE)
            } else {
                VK_NULL_HANDLE
            },
        };

        // Persist updated pipeline cache atomically.
        persist_pipeline_cache(
            &fns,
            device,
            pipeline_cache,
            pcache_path.as_deref(),
            pipeline_cache_init_len,
        );

        let dummy_buf = alloc_buffer_raw(&fns, device, &mem_props, is_uma, 256, BufKind::Device)?;

        Ok(Self {
            lib,
            instance,
            physical_device: chosen_pd,
            device,
            queue,
            queue_family: chosen_qf,
            fns,
            props: chosen_props,
            mem_props,
            api_version: chosen_props.api_version,
            is_uma,
            max_storage_buffer_range,
            max_push_constants_size,
            max_compute_workgroup_count,
            non_coherent_atom_size,
            min_ssbo_offset_align,
            max_shared_mem,
            subgroup_size,
            subgroup_ops,
            has_sg_shuf,
            has_sg_arith,
            use_fp16_kv,
            has_fp16,
            has_dp4a,
            tier,
            device_lost: AtomicBool::new(false),
            submission_in_flight: AtomicBool::new(false),
            timed_out: AtomicBool::new(false),
            abandoned: AtomicBool::new(false),
            fence_timeout,
            active_cancel_ptr: AtomicPtr::new(std::ptr::null_mut()),
            active_cancel_job: AtomicI64::new(0),
            max_submit_macs,
            pending_macs: 0,
            pipeline_cache,
            pipeline_cache_dir,
            low_priority,
            pipeline_cache_path: pcache_path,
            pipeline_cache_init_len,
            dsl,
            pipe_layout,
            pipes,
            desc_pool,
            cmd_pool,
            cmd_bufs,
            active_cb_idx: 0,
            batch_open: false,
            fence,
            last_pipeline: VK_NULL_HANDLE,
            dummy_buf,
            sync: SyncTracker::new(),
        })
    }

    /// Acquires an idle pooled `VkContext` matching `(pipeline_cache_dir, low_priority)`,
    /// or creates a new one. Any mismatched or lost cached context is dropped outside the lock.
    pub fn acquire(pipeline_cache_dir: Option<PathBuf>, low_priority: bool) -> RoarResult<Self> {
        if let Some(ctx) = vk_context_pool().take_matching(|ctx| {
            !ctx.is_device_lost()
                && !ctx.is_submission_in_flight()
                && !ctx.is_abandoned()
                && ctx.low_priority == low_priority
                && ctx.pipeline_cache_dir == pipeline_cache_dir
        }) {
            return Ok(ctx);
        }
        Self::new(pipeline_cache_dir, low_priority)
    }

    /// Waits for all submitted GPU work to finish and clears batch tracking state before
    /// freeing model-owned buffers.
    pub fn wait_idle(&mut self) {
        if !self.is_device_lost() {
            let rc = unsafe { (self.fns.device_wait_idle)(self.device) };
            if rc == VK_ERROR_DEVICE_LOST {
                self.latch_device_lost();
            }
        }
        self.sync.end_batch_and_wait();
        self.batch_open = false;
    }

    /// Resets transient pools/command buffers and parks this context in the idle pool.
    /// Evicts (drops) the context if device is lost, submission is still in flight, abandoned,
    /// or any reset call fails.
    pub fn recycle(self) {
        if self.is_device_lost() || self.is_submission_in_flight() || self.is_abandoned() {
            return;
        }
        vk_context_pool().put_if_ready(self, |ctx| {
            if ctx.is_device_lost() || ctx.is_submission_in_flight() || ctx.is_abandoned() {
                return false;
            }
            let rc = unsafe { (ctx.fns.device_wait_idle)(ctx.device) };
            if rc != VK_SUCCESS {
                if rc == VK_ERROR_DEVICE_LOST {
                    ctx.latch_device_lost();
                }
                return false;
            }
            let rc = unsafe { (ctx.fns.reset_descriptor_pool)(ctx.device, ctx.desc_pool, 0) };
            if rc != VK_SUCCESS {
                if rc == VK_ERROR_DEVICE_LOST {
                    ctx.latch_device_lost();
                }
                return false;
            }
            for &cb in &ctx.cmd_bufs {
                let rc = unsafe { (ctx.fns.reset_command_buffer)(cb, 0) };
                if rc != VK_SUCCESS {
                    if rc == VK_ERROR_DEVICE_LOST {
                        ctx.latch_device_lost();
                    }
                    return false;
                }
            }
            ctx.active_cb_idx = 0;
            ctx.batch_open = false;
            ctx.pending_macs = 0;
            ctx.last_pipeline = VK_NULL_HANDLE;
            ctx.sync.end_batch_and_wait();
            true
        });
    }

    pub fn device_name(&self) -> String {
        let len = self
            .props
            .device_name
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(256);
        String::from_utf8_lossy(&self.props.device_name[..len]).to_string()
    }

    #[inline]
    pub fn is_device_lost(&self) -> bool {
        self.device_lost.load(Ordering::Acquire)
    }

    #[inline]
    pub fn is_submission_in_flight(&self) -> bool {
        self.submission_in_flight.load(Ordering::Acquire)
    }

    #[inline]
    pub fn is_timed_out(&self) -> bool {
        self.timed_out.load(Ordering::Acquire)
    }

    #[inline]
    pub fn is_abandoned(&self) -> bool {
        self.abandoned.load(Ordering::Acquire)
    }

    /// Zero-UAF teardown for model-owned GPU resources.
    /// Always calls `try_quiesce_in_flight(VK_QUIESCE_WAIT)` before running `free_resources`.
    /// When the GPU fails to quiesce, calls `abandon_resources` instead (skipping `.free(&ctx)`,
    /// `wait_idle`, and `recycle`) and drops `ctx` to avoid GPU use-after-free.
    /// Returns `(fallback_reason, quiesced)`.
    pub(crate) fn teardown_or_abandon(
        ctx_slot: &mut Option<Self>,
        recycle_on_quiesce: bool,
        free_resources: impl FnOnce(&Self),
        abandon_resources: impl FnOnce(),
    ) -> (&'static str, bool) {
        let Some(mut ctx) = ctx_slot.take() else {
            return ("device_lost", true);
        };
        let quiesced = ctx.try_quiesce_in_flight(VK_QUIESCE_WAIT);
        let reason = ctx.fallback_reason(quiesced);
        if quiesced {
            if recycle_on_quiesce {
                ctx.wait_idle();
                free_resources(&ctx);
                ctx.recycle();
            } else {
                free_resources(&ctx);
                drop(ctx);
            }
        } else {
            abandon_resources();
            drop(ctx);
        }
        (reason, quiesced)
    }

    #[inline]
    pub(crate) fn should_fallback_after_err(ctx_slot: &Option<Self>, err: &RoarError) -> bool {
        err.detail != roar_core::DetailCode::Cancelled
            && ctx_slot.as_ref().is_some_and(Self::is_device_lost)
    }

    #[inline]
    pub fn fallback_reason(&self, quiesced: bool) -> &'static str {
        fallback_reason(quiesced, self.is_timed_out())
    }

    /// Scopes an active `CancelCheck` to this context for sliced fence waits.
    /// An RAII guard unconditionally restores the previous cancel pointer (and discards any
    /// unsubmitted open batch) on return or unwind.
    pub fn with_cancel<R>(&mut self, cancel: CancelCheck<'_>, f: impl FnOnce(&mut Self) -> R) -> R {
        struct RestoreCancel<'a> {
            ctx: &'a mut VkContext,
            prev_ptr: *mut Canceller,
            prev_job: i64,
        }
        impl Drop for RestoreCancel<'_> {
            fn drop(&mut self) {
                // Clear/restore pointer before job id so readers never observe a mismatched pair.
                self.ctx
                    .active_cancel_ptr
                    .store(self.prev_ptr, Ordering::Release);
                self.ctx
                    .active_cancel_job
                    .store(self.prev_job, Ordering::Release);
                self.ctx.abort_open_batch();
            }
        }
        let prev_job = self
            .active_cancel_job
            .swap(cancel.job(), Ordering::AcqRel);
        let prev_ptr = self.active_cancel_ptr.swap(
            cancel
                .canceller_ptr()
                .map_or(std::ptr::null_mut(), |p| p.cast_mut()),
            Ordering::AcqRel,
        );
        let guard = RestoreCancel {
            ctx: self,
            prev_ptr,
            prev_job,
        };
        f(guard.ctx)
    }

    /// Bounded wait for an abandoned in-flight submission to finish.
    /// Returns `true` when safe to destroy/free GPU resources, or `false` if GPU work may
    /// still be executing (sets `abandoned = true` so subsequent `Drop` skips waiting again).
    pub fn try_quiesce_in_flight(&self, wait: Duration) -> bool {
        let device = self.device;
        let fence = self.fence;
        let wait_fn = self.fns.wait_for_fences;
        quiesce_in_flight_loop(
            wait,
            &self.submission_in_flight,
            &self.abandoned,
            |slice| {
                let ns = slice.as_nanos().min(u64::MAX as u128) as u64;
                unsafe { wait_fn(device, 1, &fence, 1, ns) }
            },
        )
    }

    #[inline]
    pub fn latch_device_lost(&self) {
        self.device_lost.store(true, Ordering::Release);
    }

    #[inline]
    pub fn check_not_lost(&self) -> RoarResult<()> {
        if self.is_device_lost() {
            Err(RoarError::backend("VK_ERROR_DEVICE_LOST"))
        } else {
            Ok(())
        }
    }

    #[inline]
    pub fn check_vk_rc(&self, op: &str, rc: VkResult) -> RoarResult<()> {
        if rc == VK_SUCCESS {
            Ok(())
        } else {
            if rc == VK_ERROR_DEVICE_LOST {
                self.latch_device_lost();
            }
            Err(RoarError::backend(format!("{op} failed: {rc}")))
        }
    }

    #[inline]
    pub fn active_cb(&self) -> VkCommandBuffer {
        self.cmd_bufs[self.active_cb_idx]
    }
}

impl Drop for VkContext {
    fn drop(&mut self) {
        if !self.try_quiesce_in_flight(VK_QUIESCE_WAIT) {
            // An abandoned GPU submission is still executing after timeout/cancel.
            // Skip freeing dummy_buf, persisting cache, destroying handles, and dlclose
            // rather than risking a GPU use-after-free.
            return;
        }
        if !self.is_device_lost() {
            unsafe {
                let _ = (self.fns.device_wait_idle)(self.device);
            }
        }
        persist_pipeline_cache(
            &self.fns,
            self.device,
            self.pipeline_cache,
            self.pipeline_cache_path.as_deref(),
            self.pipeline_cache_init_len,
        );
        let mut dummy = std::mem::take(&mut self.dummy_buf);
        free_buffer(self, &mut dummy);
        let p = &self.pipes;
        let all_pipes = [
            p.conv2d_sub,
            p.pw_conv2d,
            p.dw_conv1d,
            p.norm,
            p.norm_sg,
            p.elem,
            p.rope,
            p.q8_gemm_f32,
            p.q8_gemm_f32_64,
            p.q8_gemm_smallm,
            p.q8_gemv,
            p.q8_gemv_sg,
            p.q8_gemv_sg_small,
            p.f32_gemm,
            p.f16_gemm,
            p.enc_attn,
            p.enc_attn_hd64,
            p.enc_attn_hd64_sg,
            p.enc_attn_hd64_f16,
            p.enc_attn_hd128_sg,
            p.rel_pos_shift,
            p.rel_pos_shift_sg,
            p.dec_attn,
            p.dec_attn_sg,
            p.kv_write,
            p.kv_write_f16,
            p.argmax_s1,
            p.argmax_s2,
            p.whisper_pick_s1,
            p.whisper_pick_s2,
            p.q8_gemm_mali,
            p.quant_act,
            p.q8_gemm_dp4a,
            p.q8_gemm_dp4a_64,
        ];
        unsafe {
            for pipe in all_pipes {
                if pipe != VK_NULL_HANDLE {
                    (self.fns.destroy_pipeline)(self.device, pipe, std::ptr::null());
                }
            }
            if self.pipeline_cache != VK_NULL_HANDLE {
                (self.fns.destroy_pipeline_cache)(self.device, self.pipeline_cache, std::ptr::null());
            }
            for &pl in &self.pipe_layout {
                if pl != VK_NULL_HANDLE {
                    (self.fns.destroy_pipeline_layout)(self.device, pl, std::ptr::null());
                }
            }
            for &d in &self.dsl {
                if d != VK_NULL_HANDLE {
                    (self.fns.destroy_descriptor_set_layout)(self.device, d, std::ptr::null());
                }
            }
            if self.fence != VK_NULL_HANDLE {
                (self.fns.destroy_fence)(self.device, self.fence, std::ptr::null());
            }
            if self.cmd_pool != VK_NULL_HANDLE {
                (self.fns.destroy_command_pool)(self.device, self.cmd_pool, std::ptr::null());
            }
            if self.desc_pool != VK_NULL_HANDLE {
                (self.fns.destroy_descriptor_pool)(self.device, self.desc_pool, std::ptr::null());
            }
            (self.fns.destroy_device)(self.device, std::ptr::null());
            (self.fns.destroy_instance)(self.instance, std::ptr::null());
            #[cfg(unix)]
            if !self.lib.is_null() {
                dlclose(self.lib);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vk_tier_selection_rules() {
        // Mali Valhall auto-selects when integrated ARM Mali + subgroup 16 + fp16 + shuffle.
        assert_eq!(
            select_vk_tier(
                VENDOR_ARM_MALI,
                VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU,
                16,
                VK_SUBGROUP_FEATURE_BASIC_BIT
                    | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT
                    | VK_SUBGROUP_FEATURE_SHUFFLE_BIT,
                true,
                false,
                None
            ),
            VkTier::MaliValhall
        );
        // SHUFFLE_RELATIVE_BIT alone without SHUFFLE_BIT (needed for subgroupShuffleXor) stays on BaselineVk11.
        assert_eq!(
            select_vk_tier(
                VENDOR_ARM_MALI,
                VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU,
                16,
                VK_SUBGROUP_FEATURE_BASIC_BIT
                    | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT
                    | VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT,
                true,
                false,
                None
            ),
            VkTier::BaselineVk11
        );
        // Missing BASIC_BIT disables Mali subgroup tier.
        assert_eq!(
            select_vk_tier(
                VENDOR_ARM_MALI,
                VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU,
                16,
                VK_SUBGROUP_FEATURE_ARITHMETIC_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_BIT,
                true,
                false,
                None
            ),
            VkTier::BaselineVk11
        );
        // Adreno 7xx+ selects Dp4aVk13 when Vulkan 1.3 DP4A is compiled in, else BaselineVk11.
        let expected_adreno = if cfg!(roar_has_dp4a) {
            VkTier::Dp4aVk13
        } else {
            VkTier::BaselineVk11
        };
        assert_eq!(
            select_vk_tier(
                VENDOR_QUALCOMM,
                VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU,
                64,
                VK_SUBGROUP_FEATURE_BASIC_BIT
                    | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT
                    | VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT,
                true,
                true,
                None
            ),
            expected_adreno
        );
        // Adreno without DP4A stays on BaselineVk11.
        assert_eq!(
            select_vk_tier(
                VENDOR_QUALCOMM,
                VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU,
                64,
                VK_SUBGROUP_FEATURE_ARITHMETIC_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT,
                true,
                false,
                None
            ),
            VkTier::BaselineVk11
        );
        // Exynos Xclipse stays on BaselineVk11 until verified on hardware.
        assert_eq!(
            select_vk_tier(
                VENDOR_SAMSUNG_XCLIPSE,
                VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU,
                32,
                VK_SUBGROUP_FEATURE_ARITHMETIC_BIT,
                true,
                true,
                None
            ),
            VkTier::BaselineVk11
        );
        // Explicit env override to baseline always works.
        assert_eq!(
            select_vk_tier(
                VENDOR_ARM_MALI,
                VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU,
                16,
                VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT,
                true,
                true,
                Some("baseline")
            ),
            VkTier::BaselineVk11
        );
    }

    struct FakeEntry {
        id: usize,
        cache_dir: Option<PathBuf>,
        low_priority: bool,
        device_lost: bool,
        on_drop: Option<std::sync::Arc<dyn Fn(usize) + Send + Sync>>,
    }

    impl Drop for FakeEntry {
        fn drop(&mut self) {
            if let Some(cb) = self.on_drop.take() {
                cb(self.id);
            }
        }
    }

    #[test]
    fn idle_slot_reuses_matching_key() {
        let slot = IdleSlot::new();
        let dir = Some(PathBuf::from("/tmp/roar-vk-cache"));
        let entry = FakeEntry {
            id: 1,
            cache_dir: dir.clone(),
            low_priority: true,
            device_lost: false,
            on_drop: None,
        };
        assert!(slot.put_if_ready(entry, |e| !e.device_lost));
        let got = slot
            .take_matching(|e| !e.device_lost && e.low_priority && e.cache_dir == dir)
            .expect("matching entry should be reused");
        assert_eq!(got.id, 1);
    }

    #[test]
    fn idle_slot_evicts_device_lost_on_put_and_take() {
        use std::sync::atomic::AtomicUsize;
        use std::sync::Arc;

        let drops = Arc::new(AtomicUsize::new(0));
        let slot = IdleSlot::new();
        let lost = FakeEntry {
            id: 1,
            cache_dir: None,
            low_priority: true,
            device_lost: true,
            on_drop: Some({
                let drops = Arc::clone(&drops);
                Arc::new(move |_| {
                    drops.fetch_add(1, Ordering::AcqRel);
                })
            }),
        };
        assert!(!slot.put_if_ready(lost, |e| !e.device_lost));
        assert_eq!(drops.load(Ordering::Acquire), 1);

        // If a pooled entry becomes device_lost after pooling, take_matching evicts it.
        let became_lost = FakeEntry {
            id: 2,
            cache_dir: None,
            low_priority: true,
            device_lost: false,
            on_drop: Some({
                let drops = Arc::clone(&drops);
                Arc::new(move |_| {
                    drops.fetch_add(1, Ordering::AcqRel);
                })
            }),
        };
        assert!(slot.put_if_ready(became_lost, |_| true));
        slot.slot.lock().unwrap().as_mut().unwrap().device_lost = true;
        assert!(slot.take_matching(|e| !e.device_lost).is_none());
        assert_eq!(drops.load(Ordering::Acquire), 2);
    }

    #[test]
    fn idle_slot_evicts_on_key_mismatch() {
        use std::sync::atomic::AtomicUsize;
        use std::sync::Arc;

        let drops = Arc::new(AtomicUsize::new(0));
        let slot = IdleSlot::new();
        let entry = FakeEntry {
            id: 1,
            cache_dir: Some(PathBuf::from("/cache-a")),
            low_priority: true,
            device_lost: false,
            on_drop: Some({
                let drops = Arc::clone(&drops);
                Arc::new(move |_| {
                    drops.fetch_add(1, Ordering::AcqRel);
                })
            }),
        };
        assert!(slot.put_if_ready(entry, |e| !e.device_lost));
        // Mismatched low_priority evicts cached entry.
        assert!(slot
            .take_matching(|e| !e.device_lost && !e.low_priority && e.cache_dir == Some(PathBuf::from("/cache-a")))
            .is_none());
        assert_eq!(drops.load(Ordering::Acquire), 1);

        let entry2 = FakeEntry {
            id: 2,
            cache_dir: Some(PathBuf::from("/cache-a")),
            low_priority: true,
            device_lost: false,
            on_drop: Some({
                let drops = Arc::clone(&drops);
                Arc::new(move |_| {
                    drops.fetch_add(1, Ordering::AcqRel);
                })
            }),
        };
        assert!(slot.put_if_ready(entry2, |e| !e.device_lost));
        // Mismatched pipeline_cache_dir evicts cached entry.
        assert!(slot
            .take_matching(|e| !e.device_lost && e.low_priority && e.cache_dir == Some(PathBuf::from("/cache-b")))
            .is_none());
        assert_eq!(drops.load(Ordering::Acquire), 2);
    }

    #[test]
    fn idle_slot_evicts_on_reset_failure() {
        use std::sync::atomic::AtomicUsize;
        use std::sync::Arc;

        let drops = Arc::new(AtomicUsize::new(0));
        let slot = IdleSlot::new();
        let entry = FakeEntry {
            id: 1,
            cache_dir: None,
            low_priority: true,
            device_lost: false,
            on_drop: Some({
                let drops = Arc::clone(&drops);
                Arc::new(move |_| {
                    drops.fetch_add(1, Ordering::AcqRel);
                })
            }),
        };
        assert!(!slot.put_if_ready(entry, |_| false));
        assert_eq!(drops.load(Ordering::Acquire), 1);
        assert!(slot.take_matching(|_| true).is_none());
    }

    #[test]
    fn idle_slot_drops_displaced_and_evicted_outside_mutex() {
        use std::sync::Arc;

        let slot = Arc::new(IdleSlot::new());
        let saw_unlocked = Arc::new(AtomicBool::new(false));
        let saw_unlocked_take = Arc::new(AtomicBool::new(false));

        let old = FakeEntry {
            id: 1,
            cache_dir: None,
            low_priority: true,
            device_lost: false,
            on_drop: Some({
                let slot = Arc::clone(&slot);
                let flag = Arc::clone(&saw_unlocked);
                Arc::new(move |_| {
                    // Would deadlock if slot mutex were still held during Drop.
                    let g = slot.slot.try_lock();
                    flag.store(g.is_ok(), Ordering::Release);
                })
            }),
        };
        assert!(slot.put_if_ready(old, |_| true));

        let replacement = FakeEntry {
            id: 2,
            cache_dir: None,
            low_priority: false,
            device_lost: false,
            on_drop: Some({
                let slot = Arc::clone(&slot);
                let flag = Arc::clone(&saw_unlocked_take);
                Arc::new(move |_| {
                    let g = slot.slot.try_lock();
                    flag.store(g.is_ok(), Ordering::Release);
                })
            }),
        };
        assert!(slot.put_if_ready(replacement, |_| true));
        assert!(saw_unlocked.load(Ordering::Acquire));

        assert!(slot.take_matching(|e| e.low_priority).is_none());
        assert!(saw_unlocked_take.load(Ordering::Acquire));
    }

    #[test]
    fn select_max_submit_macs_rules() {
        // Discrete desktop GPUs keep 250 GMACs.
        assert_eq!(
            select_max_submit_macs(VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU, None),
            250_000_000_000
        );
        // All non-discrete/mobile GPUs default to 60 GMACs (regardless of Dp4aVk13 tier).
        assert_eq!(
            select_max_submit_macs(VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU, None),
            60_000_000_000
        );
        assert_eq!(
            select_max_submit_macs(VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU, None),
            60_000_000_000
        );
        assert_eq!(
            select_max_submit_macs(VK_PHYSICAL_DEVICE_TYPE_CPU, None),
            60_000_000_000
        );
        assert_eq!(
            select_max_submit_macs(VK_PHYSICAL_DEVICE_TYPE_OTHER, None),
            60_000_000_000
        );
        // Valid positive override applies to both discrete and mobile.
        assert_eq!(
            select_max_submit_macs(VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU, Some("42000")),
            42_000
        );
        assert_eq!(
            select_max_submit_macs(VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU, Some(" 90000 ")),
            90_000
        );
        // Invalid / zero / negative overrides fall back to device-type default.
        assert_eq!(
            select_max_submit_macs(VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU, Some("0")),
            60_000_000_000
        );
        assert_eq!(
            select_max_submit_macs(VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU, Some("-1")),
            60_000_000_000
        );
        assert_eq!(
            select_max_submit_macs(VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU, Some("nope")),
            250_000_000_000
        );
        assert_eq!(
            select_max_submit_macs(VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU, Some("")),
            250_000_000_000
        );
    }

    #[test]
    fn select_fence_timeout_rules() {
        assert_eq!(select_fence_timeout(None), Duration::from_millis(30_000));
        assert_eq!(
            select_fence_timeout(Some("1234")),
            Duration::from_millis(1234)
        );
        assert_eq!(
            select_fence_timeout(Some(" 500 ")),
            Duration::from_millis(500)
        );
        assert_eq!(
            select_fence_timeout(Some("0")),
            Duration::from_millis(30_000)
        );
        assert_eq!(
            select_fence_timeout(Some("-5")),
            Duration::from_millis(30_000)
        );
        assert_eq!(
            select_fence_timeout(Some("bad")),
            Duration::from_millis(30_000)
        );
    }

    #[test]
    fn sliced_fence_wait_state_machine() {
        use roar_core::DetailCode;

        // 1. Completes after several VK_TIMEOUT slices -> clears submission_in_flight, returns Ok.
        let in_flight = AtomicBool::new(true);
        let timed_out = AtomicBool::new(false);
        let lost = AtomicBool::new(false);
        let mut calls = 0u32;
        let res = dispatch::wait_fence_loop(
            "vkWaitForFences",
            Duration::from_secs(5),
            Duration::from_millis(25),
            &in_flight,
            &timed_out,
            &lost,
            |slice| {
                assert!(slice <= Duration::from_millis(25));
                calls += 1;
                if calls < 4 { VK_TIMEOUT } else { VK_SUCCESS }
            },
            || false,
        );
        assert!(res.is_ok());
        assert_eq!(calls, 4);
        assert!(!in_flight.load(Ordering::Acquire));
        assert!(!timed_out.load(Ordering::Acquire));
        assert!(!lost.load(Ordering::Acquire));

        // 2. Times out after deadline -> latches device_lost + timed_out, leaves submission_in_flight = true.
        let in_flight = AtomicBool::new(true);
        let timed_out = AtomicBool::new(false);
        let lost = AtomicBool::new(false);
        let err = dispatch::wait_fence_loop(
            "vkWaitForFences",
            Duration::from_millis(10),
            Duration::from_millis(5),
            &in_flight,
            &timed_out,
            &lost,
            |slice| {
                std::thread::sleep(slice.min(Duration::from_millis(5)));
                VK_TIMEOUT
            },
            || false,
        )
        .unwrap_err();
        assert_eq!(err.detail, DetailCode::Timeout);
        assert!(in_flight.load(Ordering::Acquire));
        assert!(timed_out.load(Ordering::Acquire));
        assert!(lost.load(Ordering::Acquire));

        // 3a. Cancelled mid-wait while GPU finishes cleanly -> waits for VK_SUCCESS, clears
        //     submission_in_flight = false, keeps device_lost = false, returns Cancelled.
        let in_flight = AtomicBool::new(true);
        let timed_out = AtomicBool::new(false);
        let lost = AtomicBool::new(false);
        let mut wait_calls = 0u32;
        let mut cancel_polls = 0u32;
        let err = dispatch::wait_fence_loop(
            "vkWaitForFences",
            Duration::from_secs(5),
            Duration::from_millis(25),
            &in_flight,
            &timed_out,
            &lost,
            |_| {
                wait_calls += 1;
                if wait_calls < 5 { VK_TIMEOUT } else { VK_SUCCESS }
            },
            || {
                cancel_polls += 1;
                cancel_polls >= 2
            },
        )
        .unwrap_err();
        assert_eq!(err.detail, DetailCode::Cancelled);
        assert_eq!(wait_calls, 5, "must keep polling until in-flight submit finishes");
        assert!(!in_flight.load(Ordering::Acquire));
        assert!(!timed_out.load(Ordering::Acquire));
        assert!(!lost.load(Ordering::Acquire));

        // 3b. Cancelled mid-wait AND GPU genuinely hangs past fence_timeout -> latches
        //     device_lost + timed_out, leaves submission_in_flight = true for zero-UAF abandon.
        let in_flight = AtomicBool::new(true);
        let timed_out = AtomicBool::new(false);
        let lost = AtomicBool::new(false);
        let err = dispatch::wait_fence_loop(
            "vkWaitForFences",
            Duration::from_millis(10),
            Duration::from_millis(5),
            &in_flight,
            &timed_out,
            &lost,
            |slice| {
                std::thread::sleep(slice.min(Duration::from_millis(5)));
                VK_TIMEOUT
            },
            || true,
        )
        .unwrap_err();
        assert_eq!(err.detail, DetailCode::Timeout);
        assert!(in_flight.load(Ordering::Acquire));
        assert!(timed_out.load(Ordering::Acquire));
        assert!(lost.load(Ordering::Acquire));

        // 4. VK_ERROR_DEVICE_LOST -> clears submission_in_flight, latches device_lost.
        let in_flight = AtomicBool::new(true);
        let timed_out = AtomicBool::new(false);
        let lost = AtomicBool::new(false);
        let err = dispatch::wait_fence_loop(
            "vkWaitForFences",
            Duration::from_secs(5),
            Duration::from_millis(25),
            &in_flight,
            &timed_out,
            &lost,
            |_| VK_ERROR_DEVICE_LOST,
            || false,
        )
        .unwrap_err();
        assert_eq!(err.detail, DetailCode::HardwareFailed);
        assert!(!in_flight.load(Ordering::Acquire));
        assert!(!timed_out.load(Ordering::Acquire));
        assert!(lost.load(Ordering::Acquire));

        // 5. Other driver error -> latches device_lost, leaves submission_in_flight = true.
        let in_flight = AtomicBool::new(true);
        let timed_out = AtomicBool::new(false);
        let lost = AtomicBool::new(false);
        let err = dispatch::wait_fence_loop(
            "vkWaitForFences",
            Duration::from_secs(5),
            Duration::from_millis(25),
            &in_flight,
            &timed_out,
            &lost,
            |_| VK_ERROR_OUT_OF_DEVICE_MEMORY,
            || false,
        )
        .unwrap_err();
        assert_eq!(err.detail, DetailCode::HardwareFailed);
        assert!(in_flight.load(Ordering::Acquire));
        assert!(!timed_out.load(Ordering::Acquire));
        assert!(lost.load(Ordering::Acquire));
    }

    #[test]
    fn quiesce_and_abandon_state_machine() {
        // Signals VK_SUCCESS -> returns true, clears submission_in_flight, frees & recycles.
        let in_flight = AtomicBool::new(true);
        let abandoned = AtomicBool::new(false);
        let ok = quiesce_in_flight_loop(
            Duration::from_millis(25),
            &in_flight,
            &abandoned,
            |_| VK_SUCCESS,
        );
        assert!(ok);
        assert!(!in_flight.load(Ordering::Acquire));
        assert!(!abandoned.load(Ordering::Acquire));
        let mut freed = false;
        let mut recycled = false;
        assert!(quiesce_and_teardown(ok, || freed = true, || recycled = true));
        assert!(freed && recycled);

        // Signals VK_ERROR_DEVICE_LOST -> returns true, clears submission_in_flight.
        let in_flight = AtomicBool::new(true);
        let abandoned = AtomicBool::new(false);
        let ok = quiesce_in_flight_loop(
            Duration::from_millis(25),
            &in_flight,
            &abandoned,
            |_| VK_ERROR_DEVICE_LOST,
        );
        assert!(ok);
        assert!(!in_flight.load(Ordering::Acquire));
        assert!(!abandoned.load(Ordering::Acquire));

        // Stays VK_TIMEOUT -> retries early returns until deadline, sets abandoned, skips free & recycle.
        let in_flight = AtomicBool::new(true);
        let abandoned = AtomicBool::new(false);
        let mut wait_calls = 0u32;
        let ok = quiesce_in_flight_loop(
            Duration::from_millis(10),
            &in_flight,
            &abandoned,
            |_| {
                wait_calls += 1;
                std::thread::sleep(Duration::from_millis(4));
                VK_TIMEOUT
            },
        );
        assert!(!ok);
        assert!(wait_calls >= 2);
        assert!(in_flight.load(Ordering::Acquire));
        assert!(abandoned.load(Ordering::Acquire));
        assert_eq!(fallback_reason(ok, true), "abandoned_in_flight");
        assert_eq!(fallback_reason(true, true), "fence_timeout");
        assert_eq!(fallback_reason(true, false), "device_lost");

        let mut freed2 = false;
        let mut recycled2 = false;
        assert!(!quiesce_and_teardown(
            ok,
            || freed2 = true,
            || recycled2 = true
        ));
        assert!(!freed2 && !recycled2);

        // Subsequent quiesce sees abandoned=true and returns false immediately without waiting.
        let mut second_wait_calls = 0u32;
        let ok2 = quiesce_in_flight_loop(
            Duration::from_millis(250),
            &in_flight,
            &abandoned,
            |_| {
                second_wait_calls += 1;
                VK_SUCCESS
            },
        );
        assert!(!ok2);
        assert_eq!(second_wait_calls, 0);
    }
}
