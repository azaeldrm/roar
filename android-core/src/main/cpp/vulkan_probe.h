#pragma once

// Asks the Vulkan driver what the phone's first GPU can do, without opening it. VulkanGpu.kt decides with the answer.
// What it reads mirrors device->mali in core/patches/ggml-vulkan-mali.patch and must change with it.
#include <cstdint>
#include <cstring>
#include <vector>

#include <vulkan/vulkan.h>

namespace roar_vulkan {

struct GpuFacts {
    uint32_t vendor_id = 0;
    uint32_t subgroup_size = 0;
    bool integrated = false, subgroup_arithmetic = false, float16 = false, scalar_layout = false;
};

// False when Vulkan 1.1 or a GPU is missing.
inline bool probe_gpu(GpuFacts &out) {
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.apiVersion = VK_API_VERSION_1_1;
    VkInstanceCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    info.pApplicationInfo = &app;
    VkInstance instance = VK_NULL_HANDLE;
    if (vkCreateInstance(&info, nullptr, &instance) != VK_SUCCESS) return false;
    struct Destroy {
        VkInstance instance;
        ~Destroy() { vkDestroyInstance(instance, nullptr); }
    } destroy{instance};

    uint32_t count = 0;
    if (vkEnumeratePhysicalDevices(instance, &count, nullptr) != VK_SUCCESS || count == 0) return false;
    std::vector<VkPhysicalDevice> gpus(count);
    if (vkEnumeratePhysicalDevices(instance, &count, gpus.data()) < 0 || count == 0) return false;
    VkPhysicalDevice gpu = gpus[0];
    VkPhysicalDeviceProperties first{};
    vkGetPhysicalDeviceProperties(gpu, &first);
    if (first.apiVersion < VK_API_VERSION_1_1) return false;

    uint32_t n = 0;
    if (vkEnumerateDeviceExtensionProperties(gpu, nullptr, &n, nullptr) != VK_SUCCESS) return false;
    std::vector<VkExtensionProperties> extensions(n);
    if (n > 0 && vkEnumerateDeviceExtensionProperties(gpu, nullptr, &n, extensions.data()) < 0) return false;
    extensions.resize(n);
    const auto has = [&](const char *name) {
        for (const auto &e : extensions) {
            if (std::strcmp(e.extensionName, name) == 0) return true;
        }
        return false;
    };

    VkPhysicalDeviceSubgroupProperties subgroup{};
    subgroup.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
    VkPhysicalDeviceProperties2 props{};
    props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props.pNext = &subgroup;
    vkGetPhysicalDeviceProperties2(gpu, &props);

    // Only structs the driver knows go into the chain: a 1.1 driver takes the last two from their extensions.
    const bool v12 = first.apiVersion >= VK_API_VERSION_1_2;
    const bool f16_ext = has("VK_KHR_16bit_storage") && has("VK_KHR_shader_float16_int8");
    const bool scalar_ext = has("VK_EXT_scalar_block_layout");
    VkPhysicalDevice16BitStorageFeatures storage{};
    storage.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
    VkPhysicalDeviceShaderFloat16Int8Features f16{};
    f16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
    VkPhysicalDeviceScalarBlockLayoutFeatures scalar{};
    scalar.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SCALAR_BLOCK_LAYOUT_FEATURES;
    VkPhysicalDeviceFeatures2 features{};
    features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    features.pNext = &storage;
    if (v12 || f16_ext) {
        f16.pNext = features.pNext;
        features.pNext = &f16;
    }
    if (v12 || scalar_ext) {
        scalar.pNext = features.pNext;
        features.pNext = &scalar;
    }
    vkGetPhysicalDeviceFeatures2(gpu, &features);

    out.vendor_id = first.vendorID;
    out.integrated = first.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
    out.subgroup_size = subgroup.subgroupSize;
    out.subgroup_arithmetic = (subgroup.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) &&
                              (subgroup.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT);
    out.float16 = f16_ext && storage.storageBuffer16BitAccess && f16.shaderFloat16;
    out.scalar_layout = scalar.scalarBlockLayout;
    return true;
}

}  // namespace roar_vulkan
