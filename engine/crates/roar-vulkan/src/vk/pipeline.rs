use std::ffi::CStr;

use roar_core::{RoarError, RoarResult};

use super::ffi::{
    VkComputePipelineCreateInfo, VkDevice, VkFns, VkPipeline, VkPipelineCache, VkPipelineLayout,
    VkPipelineShaderStageCreateInfo, VkShaderModule, VkShaderModuleCreateInfo, VK_NULL_HANDLE,
    VK_SHADER_STAGE_COMPUTE_BIT, VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
    VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
    VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, VK_SUCCESS,
};

/// Create a `VkPipeline` from raw SPIR-V bytes by copying into an aligned `Vec<u32>` first
/// (guarantees 4-byte alignment regardless of `include_bytes!` placement).
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn create_compute_pipeline(
    fns: &VkFns,
    device: VkDevice,
    cache: VkPipelineCache,
    layout: VkPipelineLayout,
    spv_bytes: &[u8],
    name: &str,
) -> RoarResult<VkPipeline> {
    if spv_bytes.len() < 20 || !spv_bytes.len().is_multiple_of(4) {
        return Err(RoarError::backend(format!(
            "invalid SPIR-V blob for {name}: len={}",
            spv_bytes.len()
        )));
    }
    let word_count = spv_bytes.len() / 4;
    let mut words = Vec::<u32>::with_capacity(word_count);
    let (chunks, _) = spv_bytes.as_chunks::<4>();
    for chunk in chunks {
        words.push(u32::from_le_bytes(*chunk));
    }

    let smci = VkShaderModuleCreateInfo {
        s_type: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        p_next: std::ptr::null(),
        flags: 0,
        code_size: words.len() * 4,
        p_code: words.as_ptr(),
    };
    let mut module: VkShaderModule = VK_NULL_HANDLE;
    let rc = unsafe { (fns.create_shader_module)(device, &smci, std::ptr::null(), &mut module) };
    if rc != VK_SUCCESS {
        return Err(RoarError::backend(format!(
            "vkCreateShaderModule({name}) failed: {rc}"
        )));
    }

    let entry: &CStr = c"main";
    let cpci = VkComputePipelineCreateInfo {
        s_type: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        p_next: std::ptr::null(),
        flags: 0,
        stage: VkPipelineShaderStageCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            p_next: std::ptr::null(),
            flags: 0,
            stage: VK_SHADER_STAGE_COMPUTE_BIT,
            module,
            p_name: entry.as_ptr(),
            p_specialization_info: std::ptr::null(),
        },
        layout,
        base_pipeline_handle: VK_NULL_HANDLE,
        base_pipeline_index: -1,
    };

    let mut pipeline: VkPipeline = VK_NULL_HANDLE;
    let rc2 = unsafe {
        (fns.create_compute_pipelines)(device, cache, 1, &cpci, std::ptr::null(), &mut pipeline)
    };
    unsafe { (fns.destroy_shader_module)(device, module, std::ptr::null()) };

    if rc2 != VK_SUCCESS || pipeline == VK_NULL_HANDLE {
        return Err(RoarError::backend(format!(
            "vkCreateComputePipelines({name}) failed: {rc2}"
        )));
    }
    Ok(pipeline)
}
