#![allow(non_camel_case_types, non_snake_case, dead_code)]

use std::ffi::{c_char, c_void, CStr};
use std::mem::{align_of, offset_of, size_of};

pub type VkBool32 = u32;
pub type VkFlags = u32;
pub type VkDeviceSize = u64;
pub type VkResult = i32;

pub type VkInstance = *mut c_void;
pub type VkPhysicalDevice = *mut c_void;
pub type VkDevice = *mut c_void;
pub type VkQueue = *mut c_void;
pub type VkCommandBuffer = *mut c_void;

pub type VkDeviceMemory = u64;
pub type VkBuffer = u64;
pub type VkShaderModule = u64;
pub type VkPipelineCache = u64;
pub type VkPipelineLayout = u64;
pub type VkPipeline = u64;
pub type VkDescriptorSetLayout = u64;
pub type VkDescriptorPool = u64;
pub type VkDescriptorSet = u64;
pub type VkCommandPool = u64;
pub type VkFence = u64;

pub const VK_NULL_HANDLE: u64 = 0;
pub const VK_TRUE: VkBool32 = 1;
pub const VK_FALSE: VkBool32 = 0;

pub const VK_SUCCESS: VkResult = 0;
pub const VK_NOT_READY: VkResult = 1;
pub const VK_TIMEOUT: VkResult = 2;
pub const VK_ERROR_OUT_OF_HOST_MEMORY: VkResult = -1;
pub const VK_ERROR_OUT_OF_DEVICE_MEMORY: VkResult = -2;
pub const VK_ERROR_DEVICE_LOST: VkResult = -4;
pub const VK_ERROR_NOT_PERMITTED_EXT: VkResult = -1000174001;

pub const fn vk_make_version(major: u32, minor: u32, patch: u32) -> u32 {
    (major << 22) | (minor << 12) | patch
}
pub const fn vk_version_major(v: u32) -> u32 {
    v >> 22
}
pub const fn vk_version_minor(v: u32) -> u32 {
    (v >> 12) & 0x3FF
}
pub const fn vk_version_patch(v: u32) -> u32 {
    v & 0xFFF
}

pub const VK_API_VERSION_1_1: u32 = vk_make_version(1, 1, 0);
pub const VK_API_VERSION_1_2: u32 = vk_make_version(1, 2, 0);
pub const VK_API_VERSION_1_3: u32 = vk_make_version(1, 3, 0);

// Vendor IDs
pub const VENDOR_ARM_MALI: u32 = 0x13B5;
pub const VENDOR_QUALCOMM: u32 = 0x5143;
pub const VENDOR_SAMSUNG_XCLIPSE: u32 = 0x144D;
pub const VENDOR_NVIDIA: u32 = 0x10DE;

// Physical device types
pub const VK_PHYSICAL_DEVICE_TYPE_OTHER: u32 = 0;
pub const VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: u32 = 1;
pub const VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: u32 = 2;
pub const VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: u32 = 3;
pub const VK_PHYSICAL_DEVICE_TYPE_CPU: u32 = 4;

// Structure types
pub const VK_STRUCTURE_TYPE_APPLICATION_INFO: u32 = 0;
pub const VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO: u32 = 1;
pub const VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO: u32 = 2;
pub const VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO: u32 = 3;
pub const VK_STRUCTURE_TYPE_SUBMIT_INFO: u32 = 4;
pub const VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO: u32 = 5;
pub const VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE: u32 = 6;
pub const VK_STRUCTURE_TYPE_FENCE_CREATE_INFO: u32 = 8;
pub const VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO: u32 = 12;
pub const VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO: u32 = 16;
pub const VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO: u32 = 17;
pub const VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO: u32 = 18;
pub const VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO: u32 = 29;
pub const VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO: u32 = 30;
pub const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO: u32 = 32;
pub const VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO: u32 = 33;
pub const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO: u32 = 34;
pub const VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET: u32 = 35;
pub const VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO: u32 = 39;
pub const VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO: u32 = 40;
pub const VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO: u32 = 42;
pub const VK_STRUCTURE_TYPE_MEMORY_BARRIER: u32 = 46;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2: u32 = 1000059000;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2: u32 = 1000059001;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES: u32 = 1000094000;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES: u32 = 1000082000;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES: u32 = 1000083000;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SCALAR_BLOCK_LAYOUT_FEATURES: u32 = 1000221000;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES: u32 = 1000280000;
pub const VK_STRUCTURE_TYPE_DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO: u32 = 1000174000;

// Flags
pub const VK_QUEUE_COMPUTE_BIT: VkFlags = 0x0000_0002;
pub const VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT: VkFlags = 0x0000_0001;
pub const VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT: VkFlags = 0x0000_0002;
pub const VK_MEMORY_PROPERTY_HOST_COHERENT_BIT: VkFlags = 0x0000_0004;
pub const VK_MEMORY_PROPERTY_HOST_CACHED_BIT: VkFlags = 0x0000_0008;

pub const VK_BUFFER_USAGE_TRANSFER_SRC_BIT: VkFlags = 0x0000_0001;
pub const VK_BUFFER_USAGE_TRANSFER_DST_BIT: VkFlags = 0x0000_0002;
pub const VK_BUFFER_USAGE_STORAGE_BUFFER_BIT: VkFlags = 0x0000_0020;

pub const VK_SHARING_MODE_EXCLUSIVE: u32 = 0;
pub const VK_SHADER_STAGE_COMPUTE_BIT: VkFlags = 0x0000_0020;
pub const VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: u32 = 7;
pub const VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT: VkFlags = 0x0000_0001;
pub const VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT: VkFlags = 0x0000_0002;
pub const VK_COMMAND_BUFFER_LEVEL_PRIMARY: u32 = 0;
pub const VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT: VkFlags = 0x0000_0001;
pub const VK_PIPELINE_BIND_POINT_COMPUTE: u32 = 1;

pub const VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT: VkFlags = 0x0000_0800;
pub const VK_PIPELINE_STAGE_TRANSFER_BIT: VkFlags = 0x0000_1000;
pub const VK_PIPELINE_STAGE_HOST_BIT: VkFlags = 0x0000_4000;

pub const VK_ACCESS_SHADER_READ_BIT: VkFlags = 0x0000_0020;
pub const VK_ACCESS_SHADER_WRITE_BIT: VkFlags = 0x0000_0040;
pub const VK_ACCESS_TRANSFER_READ_BIT: VkFlags = 0x0000_0800;
pub const VK_ACCESS_TRANSFER_WRITE_BIT: VkFlags = 0x0000_1000;
pub const VK_ACCESS_HOST_READ_BIT: VkFlags = 0x0000_2000;
pub const VK_ACCESS_HOST_WRITE_BIT: VkFlags = 0x0000_4000;

pub const VK_SUBGROUP_FEATURE_BASIC_BIT: VkFlags = 0x0000_0001;
pub const VK_SUBGROUP_FEATURE_ARITHMETIC_BIT: VkFlags = 0x0000_0004;
pub const VK_SUBGROUP_FEATURE_SHUFFLE_BIT: VkFlags = 0x0000_0010;
pub const VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT: VkFlags = 0x0000_0020;

pub const VK_QUEUE_GLOBAL_PRIORITY_LOW: u32 = 128;
pub const VK_QUEUE_GLOBAL_PRIORITY_MEDIUM: u32 = 256;

// Limits & sizes
pub const VK_WHOLE_SIZE: VkDeviceSize = !0u64;
pub const VK_MAX_PUSH_CONSTANTS_ALLOWED: usize = 128;
pub const VK_MAX_SUBMIT_MACS_DEFAULT: u64 = 250_000_000_000;
pub const VK_MAX_SUBMIT_MACS_MOBILE_BASELINE: u64 = 80_000_000_000;
pub const VK_BUFFER_TAIL_PAD: usize = 256;
pub const VK_SLAB_MAX_BYTES: usize = 112 * 1024 * 1024; // <= 112 MiB per slab

// Dynamic loader (dlopen/dlsym)
pub const RTLD_NOW: i32 = 2;
pub const RTLD_LOCAL: i32 = 0;

#[cfg(unix)]
unsafe extern "C" {
    pub fn dlopen(filename: *const c_char, flag: i32) -> *mut c_void;
    pub fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    pub fn dlclose(handle: *mut c_void) -> i32;
}

// ============================================================================
// #[repr(C)] Vulkan 1.1 Structs
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkExtensionProperties {
    pub extension_name: [u8; 256],
    pub spec_version: u32,
}
impl Default for VkExtensionProperties {
    fn default() -> Self {
        Self {
            extension_name: [0u8; 256],
            spec_version: 0,
        }
    }
}

#[repr(C)]
pub struct VkApplicationInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub p_application_name: *const c_char,
    pub application_version: u32,
    pub p_engine_name: *const c_char,
    pub engine_version: u32,
    pub api_version: u32,
}

#[repr(C)]
pub struct VkInstanceCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: VkFlags,
    pub p_application_info: *const VkApplicationInfo,
    pub enabled_layer_count: u32,
    pub pp_enabled_layer_names: *const *const c_char,
    pub enabled_extension_count: u32,
    pub pp_enabled_extension_names: *const *const c_char,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VkPhysicalDeviceLimits {
    pub max_image_dimension_1d: u32,
    pub max_image_dimension_2d: u32,
    pub max_image_dimension_3d: u32,
    pub max_image_dimension_cube: u32,
    pub max_image_array_layers: u32,
    pub max_texel_buffer_elements: u32,
    pub max_uniform_buffer_range: u32,
    pub max_storage_buffer_range: u32,
    pub max_push_constants_size: u32,
    pub max_memory_allocation_count: u32,
    pub max_sampler_allocation_count: u32,
    pub buffer_image_granularity: VkDeviceSize,
    pub sparse_address_space_size: VkDeviceSize,
    pub max_bound_descriptor_sets: u32,
    pub max_per_stage_descriptor_samplers: u32,
    pub max_per_stage_descriptor_uniform_buffers: u32,
    pub max_per_stage_descriptor_storage_buffers: u32,
    pub max_per_stage_descriptor_sampled_images: u32,
    pub max_per_stage_descriptor_storage_images: u32,
    pub max_per_stage_descriptor_input_attachments: u32,
    pub max_per_stage_resources: u32,
    pub max_descriptor_set_samplers: u32,
    pub max_descriptor_set_uniform_buffers: u32,
    pub max_descriptor_set_uniform_buffers_dynamic: u32,
    pub max_descriptor_set_storage_buffers: u32,
    pub max_descriptor_set_storage_buffers_dynamic: u32,
    pub max_descriptor_set_sampled_images: u32,
    pub max_descriptor_set_storage_images: u32,
    pub max_descriptor_set_input_attachments: u32,
    pub max_vertex_input_attributes: u32,
    pub max_vertex_input_bindings: u32,
    pub max_vertex_input_attribute_offset: u32,
    pub max_vertex_input_binding_stride: u32,
    pub max_vertex_output_components: u32,
    pub max_tessellation_generation_level: u32,
    pub max_tessellation_patch_size: u32,
    pub max_tessellation_control_per_vertex_input_components: u32,
    pub max_tessellation_control_per_vertex_output_components: u32,
    pub max_tessellation_control_per_patch_output_components: u32,
    pub max_tessellation_control_total_output_components: u32,
    pub max_tessellation_evaluation_input_components: u32,
    pub max_tessellation_evaluation_output_components: u32,
    pub max_geometry_shader_invocations: u32,
    pub max_geometry_input_components: u32,
    pub max_geometry_output_components: u32,
    pub max_geometry_output_vertices: u32,
    pub max_geometry_total_output_components: u32,
    pub max_fragment_input_components: u32,
    pub max_fragment_output_attachments: u32,
    pub max_fragment_dual_src_attachments: u32,
    pub max_fragment_combined_output_resources: u32,
    pub max_compute_shared_memory_size: u32,
    pub max_compute_work_group_count: [u32; 3],
    pub max_compute_work_group_invocations: u32,
    pub max_compute_work_group_size: [u32; 3],
    pub sub_pixel_precision_bits: u32,
    pub sub_texel_precision_bits: u32,
    pub mipmap_precision_bits: u32,
    pub max_draw_indexed_index_value: u32,
    pub max_draw_indirect_count: u32,
    pub max_sampler_lod_bias: f32,
    pub max_sampler_anisotropy: f32,
    pub max_viewports: u32,
    pub max_viewport_dimensions: [u32; 2],
    pub viewport_bounds_range: [f32; 2],
    pub viewport_sub_pixel_bits: u32,
    pub min_memory_map_alignment: usize,
    pub min_texel_buffer_offset_alignment: VkDeviceSize,
    pub min_uniform_buffer_offset_alignment: VkDeviceSize,
    pub min_storage_buffer_offset_alignment: VkDeviceSize,
    pub min_texel_offset: i32,
    pub max_texel_offset: u32,
    pub min_texel_gather_offset: i32,
    pub max_texel_gather_offset: u32,
    pub min_interpolation_offset: f32,
    pub max_interpolation_offset: f32,
    pub sub_pixel_interpolation_offset_bits: u32,
    pub max_framebuffer_width: u32,
    pub max_framebuffer_height: u32,
    pub max_framebuffer_layers: u32,
    pub framebuffer_color_sample_counts: VkFlags,
    pub framebuffer_depth_sample_counts: VkFlags,
    pub framebuffer_stencil_sample_counts: VkFlags,
    pub framebuffer_no_attachments_sample_counts: VkFlags,
    pub max_color_attachments: u32,
    pub sampled_image_color_sample_counts: VkFlags,
    pub sampled_image_integer_sample_counts: VkFlags,
    pub sampled_image_depth_sample_counts: VkFlags,
    pub sampled_image_stencil_sample_counts: VkFlags,
    pub storage_image_sample_counts: VkFlags,
    pub max_sample_mask_words: u32,
    pub timestamp_compute_and_graphics: VkBool32,
    pub timestamp_period: f32,
    pub max_clip_distances: u32,
    pub max_cull_distances: u32,
    pub max_combined_clip_and_cull_distances: u32,
    pub discrete_queue_priorities: u32,
    pub point_size_range: [f32; 2],
    pub line_width_range: [f32; 2],
    pub point_size_granularity: f32,
    pub line_width_granularity: f32,
    pub strict_lines: VkBool32,
    pub standard_sample_locations: VkBool32,
    pub optimal_buffer_copy_offset_alignment: VkDeviceSize,
    pub optimal_buffer_copy_row_pitch_alignment: VkDeviceSize,
    pub non_coherent_atom_size: VkDeviceSize,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VkPhysicalDeviceSparseProperties {
    pub residency_standard_2d_block_shape: VkBool32,
    pub residency_standard_2d_multisample_block_shape: VkBool32,
    pub residency_standard_3d_block_shape: VkBool32,
    pub residency_aligned_mip_size: VkBool32,
    pub residency_non_resident_strict: VkBool32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkPhysicalDeviceProperties {
    pub api_version: u32,
    pub driver_version: u32,
    pub vendor_id: u32,
    pub device_id: u32,
    pub device_type: u32,
    pub device_name: [u8; 256],
    pub pipeline_cache_uuid: [u8; 16],
    pub limits: VkPhysicalDeviceLimits,
    pub sparse_properties: VkPhysicalDeviceSparseProperties,
}

impl Default for VkPhysicalDeviceProperties {
    fn default() -> Self {
        Self {
            api_version: 0,
            driver_version: 0,
            vendor_id: 0,
            device_id: 0,
            device_type: 0,
            device_name: [0u8; 256],
            pipeline_cache_uuid: [0u8; 16],
            limits: VkPhysicalDeviceLimits::default(),
            sparse_properties: VkPhysicalDeviceSparseProperties::default(),
        }
    }
}

#[repr(C)]
pub struct VkPhysicalDeviceProperties2 {
    pub s_type: u32,
    pub p_next: *mut c_void,
    pub properties: VkPhysicalDeviceProperties,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VkPhysicalDeviceSubgroupProperties {
    pub s_type: u32,
    pub p_next: *mut c_void,
    pub subgroup_size: u32,
    pub supported_stages: VkFlags,
    pub supported_operations: VkFlags,
    pub quad_operations_in_all_stages: VkBool32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkPhysicalDeviceFeatures {
    pub features: [VkBool32; 55],
}
impl Default for VkPhysicalDeviceFeatures {
    fn default() -> Self {
        Self {
            features: [0u32; 55],
        }
    }
}
impl VkPhysicalDeviceFeatures {
    /// Index 0 in VkPhysicalDeviceFeatures is `robustBufferAccess`.
    #[inline]
    pub fn set_robust_buffer_access(&mut self, enabled: bool) {
        self.features[0] = if enabled { VK_TRUE } else { VK_FALSE };
    }
}

#[repr(C)]
pub struct VkPhysicalDeviceFeatures2 {
    pub s_type: u32,
    pub p_next: *mut c_void,
    pub features: VkPhysicalDeviceFeatures,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VkPhysicalDeviceShaderFloat16Int8Features {
    pub s_type: u32,
    pub p_next: *mut c_void,
    pub shader_float16: VkBool32,
    pub shader_int8: VkBool32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VkPhysicalDevice16BitStorageFeatures {
    pub s_type: u32,
    pub p_next: *mut c_void,
    pub storage_buffer_16bit_access: VkBool32,
    pub uniform_and_storage_buffer_16bit_access: VkBool32,
    pub storage_push_constant_16: VkBool32,
    pub storage_input_output_16: VkBool32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VkPhysicalDeviceScalarBlockLayoutFeatures {
    pub s_type: u32,
    pub p_next: *mut c_void,
    pub scalar_block_layout: VkBool32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VkPhysicalDeviceShaderIntegerDotProductFeatures {
    pub s_type: u32,
    pub p_next: *mut c_void,
    pub shader_integer_dot_product: VkBool32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VkQueueFamilyProperties {
    pub queue_flags: VkFlags,
    pub queue_count: u32,
    pub timestamp_valid_bits: u32,
    pub min_image_transfer_granularity: [u32; 3],
}

#[repr(C)]
pub struct VkDeviceQueueGlobalPriorityCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub global_priority: u32,
}

#[repr(C)]
pub struct VkDeviceQueueCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: VkFlags,
    pub queue_family_index: u32,
    pub queue_count: u32,
    pub p_queue_priorities: *const f32,
}

#[repr(C)]
pub struct VkDeviceCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: VkFlags,
    pub queue_create_info_count: u32,
    pub p_queue_create_infos: *const VkDeviceQueueCreateInfo,
    pub enabled_layer_count: u32,
    pub pp_enabled_layer_names: *const *const c_char,
    pub enabled_extension_count: u32,
    pub pp_enabled_extension_names: *const *const c_char,
    pub p_enabled_features: *const VkPhysicalDeviceFeatures,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VkMemoryType {
    pub property_flags: VkFlags,
    pub heap_index: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VkMemoryHeap {
    pub size: VkDeviceSize,
    pub flags: VkFlags,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VkPhysicalDeviceMemoryProperties {
    pub memory_type_count: u32,
    pub memory_types: [VkMemoryType; 32],
    pub memory_heap_count: u32,
    pub memory_heaps: [VkMemoryHeap; 16],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VkMemoryRequirements {
    pub size: VkDeviceSize,
    pub alignment: VkDeviceSize,
    pub memory_type_bits: u32,
}

#[repr(C)]
pub struct VkMemoryAllocateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub allocation_size: VkDeviceSize,
    pub memory_type_index: u32,
}

#[repr(C)]
pub struct VkMappedMemoryRange {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub memory: VkDeviceMemory,
    pub offset: VkDeviceSize,
    pub size: VkDeviceSize,
}

#[repr(C)]
pub struct VkBufferCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: VkFlags,
    pub size: VkDeviceSize,
    pub usage: VkFlags,
    pub sharing_mode: u32,
    pub queue_family_index_count: u32,
    pub p_queue_family_indices: *const u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VkBufferCopy {
    pub src_offset: VkDeviceSize,
    pub dst_offset: VkDeviceSize,
    pub size: VkDeviceSize,
}

#[repr(C)]
pub struct VkShaderModuleCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: VkFlags,
    pub code_size: usize,
    pub p_code: *const u32,
}

#[repr(C)]
pub struct VkPipelineCacheCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: VkFlags,
    pub initial_data_size: usize,
    pub p_initial_data: *const c_void,
}

#[repr(C)]
pub struct VkDescriptorSetLayoutBinding {
    pub binding: u32,
    pub descriptor_type: u32,
    pub descriptor_count: u32,
    pub stage_flags: VkFlags,
    pub p_immutable_samplers: *const c_void,
}

#[repr(C)]
pub struct VkDescriptorSetLayoutCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: VkFlags,
    pub binding_count: u32,
    pub p_bindings: *const VkDescriptorSetLayoutBinding,
}

#[repr(C)]
pub struct VkPushConstantRange {
    pub stage_flags: VkFlags,
    pub offset: u32,
    pub size: u32,
}

#[repr(C)]
pub struct VkPipelineLayoutCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: VkFlags,
    pub set_layout_count: u32,
    pub p_set_layouts: *const VkDescriptorSetLayout,
    pub push_constant_range_count: u32,
    pub p_push_constant_ranges: *const VkPushConstantRange,
}

#[repr(C)]
pub struct VkPipelineShaderStageCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: VkFlags,
    pub stage: VkFlags,
    pub module: VkShaderModule,
    pub p_name: *const c_char,
    pub p_specialization_info: *const c_void,
}

#[repr(C)]
pub struct VkComputePipelineCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: VkFlags,
    pub stage: VkPipelineShaderStageCreateInfo,
    pub layout: VkPipelineLayout,
    pub base_pipeline_handle: VkPipeline,
    pub base_pipeline_index: i32,
}

#[repr(C)]
pub struct VkDescriptorPoolSize {
    pub descriptor_type: u32,
    pub descriptor_count: u32,
}

#[repr(C)]
pub struct VkDescriptorPoolCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: VkFlags,
    pub max_sets: u32,
    pub pool_size_count: u32,
    pub p_pool_sizes: *const VkDescriptorPoolSize,
}

#[repr(C)]
pub struct VkDescriptorSetAllocateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub descriptor_pool: VkDescriptorPool,
    pub descriptor_set_count: u32,
    pub p_set_layouts: *const VkDescriptorSetLayout,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VkDescriptorBufferInfo {
    pub buffer: VkBuffer,
    pub offset: VkDeviceSize,
    pub range: VkDeviceSize,
}

#[repr(C)]
pub struct VkWriteDescriptorSet {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub dst_set: VkDescriptorSet,
    pub dst_binding: u32,
    pub dst_array_element: u32,
    pub descriptor_count: u32,
    pub descriptor_type: u32,
    pub p_image_info: *const c_void,
    pub p_buffer_info: *const VkDescriptorBufferInfo,
    pub p_texel_buffer_view: *const c_void,
}

#[repr(C)]
pub struct VkCommandPoolCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: VkFlags,
    pub queue_family_index: u32,
}

#[repr(C)]
pub struct VkCommandBufferAllocateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub command_pool: VkCommandPool,
    pub level: u32,
    pub command_buffer_count: u32,
}

#[repr(C)]
pub struct VkCommandBufferBeginInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: VkFlags,
    pub p_inheritance_info: *const c_void,
}

#[repr(C)]
pub struct VkMemoryBarrier {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub src_access_mask: VkFlags,
    pub dst_access_mask: VkFlags,
}

#[repr(C)]
pub struct VkFenceCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: VkFlags,
}

#[repr(C)]
pub struct VkSubmitInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub wait_semaphore_count: u32,
    pub p_wait_semaphores: *const u64,
    pub p_wait_dst_stage_mask: *const VkFlags,
    pub command_buffer_count: u32,
    pub p_command_buffers: *const VkCommandBuffer,
    pub signal_semaphore_count: u32,
    pub p_signal_semaphores: *const u64,
}

// ============================================================================
// Compile-time ABI assertions (64-bit LP64 Linux / Android arm64-v8a)
// ============================================================================

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(size_of::<VkPhysicalDeviceLimits>() == 504);
    assert!(size_of::<VkPhysicalDeviceProperties>() == 824);
    assert!(offset_of!(VkPhysicalDeviceProperties, pipeline_cache_uuid) == 276);
    assert!(offset_of!(VkPhysicalDeviceProperties, limits) == 296);
    assert!(align_of::<VkPhysicalDeviceProperties>() == 8);
    assert!(size_of::<VkPhysicalDeviceMemoryProperties>() == 520);
    assert!(size_of::<VkDescriptorBufferInfo>() == 24);
    assert!(size_of::<VkBufferCopy>() == 24);
    assert!(size_of::<VkMemoryRequirements>() == 24);
    assert!(size_of::<VkPhysicalDeviceFeatures>() == 220);
    assert!(size_of::<VkMemoryBarrier>() == 24);
};

// ============================================================================
// Function pointer types
// ============================================================================

pub type PfnVoid = unsafe extern "C" fn();
pub type PfnGetInstanceProcAddr = unsafe extern "C" fn(VkInstance, *const c_char) -> Option<PfnVoid>;
pub type PfnGetDeviceProcAddr = unsafe extern "C" fn(VkDevice, *const c_char) -> Option<PfnVoid>;
pub type PfnEnumerateInstanceVersion = unsafe extern "C" fn(*mut u32) -> VkResult;
pub type PfnCreateInstance =
    unsafe extern "C" fn(*const VkInstanceCreateInfo, *const c_void, *mut VkInstance) -> VkResult;
pub type PfnDestroyInstance = unsafe extern "C" fn(VkInstance, *const c_void);
pub type PfnEnumeratePhysicalDevices =
    unsafe extern "C" fn(VkInstance, *mut u32, *mut VkPhysicalDevice) -> VkResult;
pub type PfnGetPhysicalDeviceProperties =
    unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceProperties);
pub type PfnGetPhysicalDeviceProperties2 =
    unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceProperties2);
pub type PfnGetPhysicalDeviceFeatures2 =
    unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceFeatures2);
pub type PfnGetPhysicalDeviceMemoryProperties =
    unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceMemoryProperties);
pub type PfnGetPhysicalDeviceQueueFamilyProperties =
    unsafe extern "C" fn(VkPhysicalDevice, *mut u32, *mut VkQueueFamilyProperties);
pub type PfnEnumerateDeviceExtensionProperties =
    unsafe extern "C" fn(VkPhysicalDevice, *const c_char, *mut u32, *mut VkExtensionProperties) -> VkResult;
pub type PfnCreateDevice = unsafe extern "C" fn(
    VkPhysicalDevice,
    *const VkDeviceCreateInfo,
    *const c_void,
    *mut VkDevice,
) -> VkResult;
pub type PfnDestroyDevice = unsafe extern "C" fn(VkDevice, *const c_void);
pub type PfnGetDeviceQueue = unsafe extern "C" fn(VkDevice, u32, u32, *mut VkQueue);
pub type PfnDeviceWaitIdle = unsafe extern "C" fn(VkDevice) -> VkResult;
pub type PfnQueueSubmit = unsafe extern "C" fn(VkQueue, u32, *const VkSubmitInfo, VkFence) -> VkResult;
pub type PfnQueueWaitIdle = unsafe extern "C" fn(VkQueue) -> VkResult;

pub type PfnAllocateMemory =
    unsafe extern "C" fn(VkDevice, *const VkMemoryAllocateInfo, *const c_void, *mut VkDeviceMemory) -> VkResult;
pub type PfnFreeMemory = unsafe extern "C" fn(VkDevice, VkDeviceMemory, *const c_void);
pub type PfnMapMemory = unsafe extern "C" fn(
    VkDevice,
    VkDeviceMemory,
    VkDeviceSize,
    VkDeviceSize,
    VkFlags,
    *mut *mut c_void,
) -> VkResult;
pub type PfnUnmapMemory = unsafe extern "C" fn(VkDevice, VkDeviceMemory);
pub type PfnFlushMappedMemoryRanges =
    unsafe extern "C" fn(VkDevice, u32, *const VkMappedMemoryRange) -> VkResult;
pub type PfnInvalidateMappedMemoryRanges =
    unsafe extern "C" fn(VkDevice, u32, *const VkMappedMemoryRange) -> VkResult;

pub type PfnCreateBuffer =
    unsafe extern "C" fn(VkDevice, *const VkBufferCreateInfo, *const c_void, *mut VkBuffer) -> VkResult;
pub type PfnDestroyBuffer = unsafe extern "C" fn(VkDevice, VkBuffer, *const c_void);
pub type PfnGetBufferMemoryRequirements =
    unsafe extern "C" fn(VkDevice, VkBuffer, *mut VkMemoryRequirements);
pub type PfnBindBufferMemory =
    unsafe extern "C" fn(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize) -> VkResult;

pub type PfnCreateShaderModule = unsafe extern "C" fn(
    VkDevice,
    *const VkShaderModuleCreateInfo,
    *const c_void,
    *mut VkShaderModule,
) -> VkResult;
pub type PfnDestroyShaderModule = unsafe extern "C" fn(VkDevice, VkShaderModule, *const c_void);

pub type PfnCreatePipelineCache = unsafe extern "C" fn(
    VkDevice,
    *const VkPipelineCacheCreateInfo,
    *const c_void,
    *mut VkPipelineCache,
) -> VkResult;
pub type PfnDestroyPipelineCache = unsafe extern "C" fn(VkDevice, VkPipelineCache, *const c_void);
pub type PfnGetPipelineCacheData =
    unsafe extern "C" fn(VkDevice, VkPipelineCache, *mut usize, *mut c_void) -> VkResult;

pub type PfnCreateDescriptorSetLayout = unsafe extern "C" fn(
    VkDevice,
    *const VkDescriptorSetLayoutCreateInfo,
    *const c_void,
    *mut VkDescriptorSetLayout,
) -> VkResult;
pub type PfnDestroyDescriptorSetLayout =
    unsafe extern "C" fn(VkDevice, VkDescriptorSetLayout, *const c_void);
pub type PfnCreatePipelineLayout = unsafe extern "C" fn(
    VkDevice,
    *const VkPipelineLayoutCreateInfo,
    *const c_void,
    *mut VkPipelineLayout,
) -> VkResult;
pub type PfnDestroyPipelineLayout = unsafe extern "C" fn(VkDevice, VkPipelineLayout, *const c_void);
pub type PfnCreateComputePipelines = unsafe extern "C" fn(
    VkDevice,
    VkPipelineCache,
    u32,
    *const VkComputePipelineCreateInfo,
    *const c_void,
    *mut VkPipeline,
) -> VkResult;
pub type PfnDestroyPipeline = unsafe extern "C" fn(VkDevice, VkPipeline, *const c_void);

pub type PfnCreateDescriptorPool = unsafe extern "C" fn(
    VkDevice,
    *const VkDescriptorPoolCreateInfo,
    *const c_void,
    *mut VkDescriptorPool,
) -> VkResult;
pub type PfnDestroyDescriptorPool = unsafe extern "C" fn(VkDevice, VkDescriptorPool, *const c_void);
pub type PfnResetDescriptorPool =
    unsafe extern "C" fn(VkDevice, VkDescriptorPool, VkFlags) -> VkResult;
pub type PfnAllocateDescriptorSets =
    unsafe extern "C" fn(VkDevice, *const VkDescriptorSetAllocateInfo, *mut VkDescriptorSet) -> VkResult;
pub type PfnUpdateDescriptorSets =
    unsafe extern "C" fn(VkDevice, u32, *const VkWriteDescriptorSet, u32, *const c_void);

pub type PfnCreateCommandPool = unsafe extern "C" fn(
    VkDevice,
    *const VkCommandPoolCreateInfo,
    *const c_void,
    *mut VkCommandPool,
) -> VkResult;
pub type PfnDestroyCommandPool = unsafe extern "C" fn(VkDevice, VkCommandPool, *const c_void);
pub type PfnAllocateCommandBuffers =
    unsafe extern "C" fn(VkDevice, *const VkCommandBufferAllocateInfo, *mut VkCommandBuffer) -> VkResult;
pub type PfnResetCommandBuffer = unsafe extern "C" fn(VkCommandBuffer, VkFlags) -> VkResult;
pub type PfnBeginCommandBuffer =
    unsafe extern "C" fn(VkCommandBuffer, *const VkCommandBufferBeginInfo) -> VkResult;
pub type PfnEndCommandBuffer = unsafe extern "C" fn(VkCommandBuffer) -> VkResult;

pub type PfnCmdBindPipeline = unsafe extern "C" fn(VkCommandBuffer, u32, VkPipeline);
pub type PfnCmdBindDescriptorSets = unsafe extern "C" fn(
    VkCommandBuffer,
    u32,
    VkPipelineLayout,
    u32,
    u32,
    *const VkDescriptorSet,
    u32,
    *const u32,
);
pub type PfnCmdPushConstants =
    unsafe extern "C" fn(VkCommandBuffer, VkPipelineLayout, VkFlags, u32, u32, *const c_void);
pub type PfnCmdDispatch = unsafe extern "C" fn(VkCommandBuffer, u32, u32, u32);
pub type PfnCmdCopyBuffer =
    unsafe extern "C" fn(VkCommandBuffer, VkBuffer, VkBuffer, u32, *const VkBufferCopy);
pub type PfnCmdPipelineBarrier = unsafe extern "C" fn(
    VkCommandBuffer,
    VkFlags,
    VkFlags,
    VkFlags,
    u32,
    *const VkMemoryBarrier,
    u32,
    *const c_void,
    u32,
    *const c_void,
);

pub type PfnCreateFence =
    unsafe extern "C" fn(VkDevice, *const VkFenceCreateInfo, *const c_void, *mut VkFence) -> VkResult;
pub type PfnDestroyFence = unsafe extern "C" fn(VkDevice, VkFence, *const c_void);
pub type PfnResetFences = unsafe extern "C" fn(VkDevice, u32, *const VkFence) -> VkResult;
pub type PfnWaitForFences =
    unsafe extern "C" fn(VkDevice, u32, *const VkFence, VkBool32, u64) -> VkResult;

pub unsafe fn load_instance_proc<T: Copy>(
    gipa: PfnGetInstanceProcAddr,
    instance: VkInstance,
    name: &CStr,
) -> Option<T> {
    debug_assert_eq!(size_of::<T>(), size_of::<Option<PfnVoid>>());
    let f = unsafe { gipa(instance, name.as_ptr()) }?;
    Some(unsafe { std::mem::transmute_copy::<PfnVoid, T>(&f) })
}

pub unsafe fn load_device_proc<T: Copy>(
    gdpa: Option<PfnGetDeviceProcAddr>,
    device: VkDevice,
    gipa: PfnGetInstanceProcAddr,
    instance: VkInstance,
    name: &CStr,
) -> Option<T> {
    debug_assert_eq!(size_of::<T>(), size_of::<Option<PfnVoid>>());
    if let Some(gdpa_fn) = gdpa
        && let Some(f) = unsafe { gdpa_fn(device, name.as_ptr()) }
    {
        return Some(unsafe { std::mem::transmute_copy::<PfnVoid, T>(&f) });
    }
    let f = unsafe { gipa(instance, name.as_ptr()) }?;
    Some(unsafe { std::mem::transmute_copy::<PfnVoid, T>(&f) })
}

/// Loaded Vulkan 1.0/1.1 function table for one device.
#[derive(Clone, Copy)]
pub struct VkFns {
    pub gipa: PfnGetInstanceProcAddr,
    pub gdpa: Option<PfnGetDeviceProcAddr>,
    pub create_instance: PfnCreateInstance,
    pub destroy_instance: PfnDestroyInstance,
    pub enumerate_physical_devices: PfnEnumeratePhysicalDevices,
    pub get_physical_device_properties: PfnGetPhysicalDeviceProperties,
    pub get_physical_device_properties2: Option<PfnGetPhysicalDeviceProperties2>,
    pub get_physical_device_features2: Option<PfnGetPhysicalDeviceFeatures2>,
    pub get_physical_device_memory_properties: PfnGetPhysicalDeviceMemoryProperties,
    pub get_physical_device_queue_family_properties: PfnGetPhysicalDeviceQueueFamilyProperties,
    pub enumerate_device_extension_properties: PfnEnumerateDeviceExtensionProperties,
    pub create_device: PfnCreateDevice,
    pub destroy_device: PfnDestroyDevice,
    pub get_device_queue: PfnGetDeviceQueue,
    pub device_wait_idle: PfnDeviceWaitIdle,
    pub queue_submit: PfnQueueSubmit,
    pub queue_wait_idle: PfnQueueWaitIdle,
    pub allocate_memory: PfnAllocateMemory,
    pub free_memory: PfnFreeMemory,
    pub map_memory: PfnMapMemory,
    pub unmap_memory: PfnUnmapMemory,
    pub flush_mapped_memory_ranges: PfnFlushMappedMemoryRanges,
    pub invalidate_mapped_memory_ranges: PfnInvalidateMappedMemoryRanges,
    pub create_buffer: PfnCreateBuffer,
    pub destroy_buffer: PfnDestroyBuffer,
    pub get_buffer_memory_requirements: PfnGetBufferMemoryRequirements,
    pub bind_buffer_memory: PfnBindBufferMemory,
    pub create_shader_module: PfnCreateShaderModule,
    pub destroy_shader_module: PfnDestroyShaderModule,
    pub create_pipeline_cache: PfnCreatePipelineCache,
    pub destroy_pipeline_cache: PfnDestroyPipelineCache,
    pub get_pipeline_cache_data: PfnGetPipelineCacheData,
    pub create_descriptor_set_layout: PfnCreateDescriptorSetLayout,
    pub destroy_descriptor_set_layout: PfnDestroyDescriptorSetLayout,
    pub create_pipeline_layout: PfnCreatePipelineLayout,
    pub destroy_pipeline_layout: PfnDestroyPipelineLayout,
    pub create_compute_pipelines: PfnCreateComputePipelines,
    pub destroy_pipeline: PfnDestroyPipeline,
    pub create_descriptor_pool: PfnCreateDescriptorPool,
    pub destroy_descriptor_pool: PfnDestroyDescriptorPool,
    pub reset_descriptor_pool: PfnResetDescriptorPool,
    pub allocate_descriptor_sets: PfnAllocateDescriptorSets,
    pub update_descriptor_sets: PfnUpdateDescriptorSets,
    pub create_command_pool: PfnCreateCommandPool,
    pub destroy_command_pool: PfnDestroyCommandPool,
    pub allocate_command_buffers: PfnAllocateCommandBuffers,
    pub reset_command_buffer: PfnResetCommandBuffer,
    pub begin_command_buffer: PfnBeginCommandBuffer,
    pub end_command_buffer: PfnEndCommandBuffer,
    pub cmd_bind_pipeline: PfnCmdBindPipeline,
    pub cmd_bind_descriptor_sets: PfnCmdBindDescriptorSets,
    pub cmd_push_constants: PfnCmdPushConstants,
    pub cmd_dispatch: PfnCmdDispatch,
    pub cmd_copy_buffer: PfnCmdCopyBuffer,
    pub cmd_pipeline_barrier: PfnCmdPipelineBarrier,
    pub create_fence: PfnCreateFence,
    pub destroy_fence: PfnDestroyFence,
    pub reset_fences: PfnResetFences,
    pub wait_for_fences: PfnWaitForFences,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ffi_struct_layouts_match_vulkan_1_1() {
        assert_eq!(size_of::<VkPhysicalDeviceLimits>(), 504);
        assert_eq!(size_of::<VkPhysicalDeviceProperties>(), 824);
        assert_eq!(offset_of!(VkPhysicalDeviceProperties, pipeline_cache_uuid), 276);
        assert_eq!(offset_of!(VkPhysicalDeviceProperties, limits), 296);
        assert_eq!(offset_of!(VkPhysicalDeviceLimits, max_storage_buffer_range), 28);
        assert_eq!(offset_of!(VkPhysicalDeviceLimits, max_push_constants_size), 32);
        assert_eq!(offset_of!(VkPhysicalDeviceLimits, max_memory_allocation_count), 36);
        assert_eq!(offset_of!(VkPhysicalDeviceLimits, min_storage_buffer_offset_alignment), 328);
        assert_eq!(offset_of!(VkPhysicalDeviceLimits, non_coherent_atom_size), 496);
        assert_eq!(size_of::<VkPhysicalDeviceMemoryProperties>(), 520);
        assert_eq!(size_of::<VkDescriptorBufferInfo>(), 24);
        assert_eq!(size_of::<VkBufferCopy>(), 24);
        assert_eq!(size_of::<VkMemoryRequirements>(), 24);
        assert_eq!(size_of::<VkMemoryBarrier>(), 24);
    }
}
