/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: LGPL-2.1-or-later
 * A d3d12_device for offline tests of root signatures and shader interfaces. No GPU and no Vulkan driver.
 *
 * The physical device reports the values of RADV on a GFX10 GPU (Mesa src/amd/vulkan/radv_physical_device.c and
 * radv_constants.h). vkd3d_bindless_state_init() selects the binding model from them as at device creation:
 * with descriptorHeap the VK_EXT_descriptor_heap path, without it the legacy descriptor set path. The Vulkan
 * calls of root signature creation and cleanup are stubs that give out handles.
 *
 * Include this header in one translation unit of a test executable: it defines the debug control functions
 * that libvkd3d calls.
 */
#ifndef ROOT_SIGNATURE_TEST_DEVICE_H
#define ROOT_SIGNATURE_TEST_DEVICE_H

#include "../vkd3d/vkd3d_private.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* libvkd3d asks the debug control of its own test suite; a host test has none. */
bool vkd3d_debug_control_is_test_suite(void) { return false; }
bool vkd3d_debug_control_explode_on_vvl_error(void) { return false; }
bool vkd3d_debug_control_has_out_of_spec_test_behavior(VKD3D_DEBUG_CONTROL_OUT_OF_SPEC_BEHAVIOR behavior)
{
    (void)behavior;
    return false;
}
VKD3D_DEBUG_CONTROL_BEHAVIOR_FLAGS vkd3d_debug_control_get_behavior_flags(void) { return 0; }
bool vkd3d_debug_control_mute_message_id(const char *vuid)
{
    (void)vuid;
    return false;
}

static unsigned int failures;

#define CHECK(cond, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL (%s:%d): ", __FILE__, __LINE__); \
        fprintf(stderr, __VA_ARGS__); \
        fprintf(stderr, "\n"); \
        ++failures; \
    } \
} while (0)

enum rs_test_binding_model
{
    RS_TEST_DESCRIPTOR_HEAP,
    RS_TEST_LEGACY,
};

static uint64_t rs_test_next_handle = 0x1000;

/* RADV on GFX10: a sampled image descriptor holds the image and its FMASK descriptor (64 bytes),
 * a storage image 32 bytes, a buffer or a sampler 16 bytes. */
static VkDeviceSize VKAPI_CALL rs_test_vkGetPhysicalDeviceDescriptorSizeEXT(VkPhysicalDevice physical_device,
        VkDescriptorType type)
{
    (void)physical_device;
    switch (type)
    {
        case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
            return 64;
        case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
            return 32;
        default:
            return 16;
    }
}

static VkResult VKAPI_CALL rs_test_vkCreateDescriptorSetLayout(VkDevice device,
        const VkDescriptorSetLayoutCreateInfo *create_info, const VkAllocationCallbacks *allocator,
        VkDescriptorSetLayout *layout)
{
    (void)device;
    (void)create_info;
    (void)allocator;
    *layout = (VkDescriptorSetLayout)(uintptr_t)rs_test_next_handle++;
    return VK_SUCCESS;
}

static void VKAPI_CALL rs_test_vkDestroyDescriptorSetLayout(VkDevice device, VkDescriptorSetLayout layout,
        const VkAllocationCallbacks *allocator)
{
    (void)device;
    (void)layout;
    (void)allocator;
}

static VkResult VKAPI_CALL rs_test_vkCreatePipelineLayout(VkDevice device,
        const VkPipelineLayoutCreateInfo *create_info, const VkAllocationCallbacks *allocator,
        VkPipelineLayout *layout)
{
    (void)device;
    (void)create_info;
    (void)allocator;
    *layout = (VkPipelineLayout)(uintptr_t)rs_test_next_handle++;
    return VK_SUCCESS;
}

static void VKAPI_CALL rs_test_vkDestroyPipelineLayout(VkDevice device, VkPipelineLayout layout,
        const VkAllocationCallbacks *allocator)
{
    (void)device;
    (void)layout;
    (void)allocator;
}

static struct d3d12_device *rs_test_create_device(enum rs_test_binding_model model)
{
    struct vkd3d_physical_device_info *info;
    struct d3d12_device *device;
    HRESULT hr;

    if (!(device = calloc(1, sizeof(*device))))
    {
        CHECK(false, "out of memory");
        return NULL;
    }

    /* Root signatures hold a reference to the device. The test keeps its own, so that no release
     * destroys this partial device. */
    device->refcount = 1;
    device->vk_device = (VkDevice)(uintptr_t)0xbeefu;
    device->vk_physical_device = (VkPhysicalDevice)(uintptr_t)0xcafeu;
    pthread_mutex_init(&device->sampler_state.mutex, NULL);

    info = &device->device_info;
    info->properties2.properties.vendorID = 0x1002;
    info->properties2.properties.limits.maxPushConstantsSize = 256;
    info->properties2.properties.limits.minStorageBufferOffsetAlignment = 4;
    info->properties2.properties.limits.maxBoundDescriptorSets = 32;
    device->vk_info.device_limits = info->properties2.properties.limits;
    info->push_descriptor_properties.maxPushDescriptors = 32;
    info->robustness2_properties.robustStorageBufferAccessSizeAlignment = 4;
    info->robustness2_properties.robustUniformBufferAccessSizeAlignment = 4;

    info->vulkan_1_2_features.descriptorIndexing = VK_TRUE;
    info->vulkan_1_2_features.shaderStorageTexelBufferArrayNonUniformIndexing = VK_TRUE;
    info->vulkan_1_2_features.shaderStorageImageArrayNonUniformIndexing = VK_TRUE;
    info->vulkan_1_2_features.descriptorBindingVariableDescriptorCount = VK_TRUE;
    info->vulkan_1_2_features.descriptorBindingUniformBufferUpdateAfterBind = VK_TRUE;
    info->vulkan_1_2_features.shaderUniformBufferArrayNonUniformIndexing = VK_TRUE;
    info->vulkan_1_2_properties.maxPerStageDescriptorUpdateAfterBindUniformBuffers = 8388606;
    info->vulkan_1_2_properties.maxPerStageDescriptorUpdateAfterBindSampledImages = 8388606;
    info->vulkan_1_2_properties.maxPerStageDescriptorUpdateAfterBindStorageImages = 8388606;
    info->vulkan_1_2_properties.maxPerStageDescriptorUpdateAfterBindStorageBuffers = 8388606;
    info->vulkan_1_2_properties.maxPerStageDescriptorUpdateAfterBindSamplers = 8388606;
    info->vulkan_1_2_properties.maxDescriptorSetUpdateAfterBindSampledImages = 8388606;
    info->vulkan_1_2_properties.maxDescriptorSetUpdateAfterBindStorageImages = 8388606;
    info->vulkan_1_2_properties.maxDescriptorSetUpdateAfterBindStorageBuffers = 8388606;
    info->vulkan_1_2_properties.maxDescriptorSetUpdateAfterBindUniformBuffers = 8388606;
    info->vulkan_1_2_properties.maxDescriptorSetUpdateAfterBindSamplers = 8388606;

    if (model == RS_TEST_DESCRIPTOR_HEAP)
    {
        info->descriptor_heap_features.descriptorHeap = VK_TRUE;
        info->descriptor_heap_properties.maxSamplerHeapSize = ~(VkDeviceSize)0;
        info->descriptor_heap_properties.maxResourceHeapSize = ~(VkDeviceSize)0;
        info->descriptor_heap_properties.samplerDescriptorSize = 16;
        info->descriptor_heap_properties.imageDescriptorSize = 64;
        info->descriptor_heap_properties.bufferDescriptorSize = 16;
        info->descriptor_heap_properties.samplerDescriptorAlignment = 4;
        info->descriptor_heap_properties.imageDescriptorAlignment = 4;
        info->descriptor_heap_properties.bufferDescriptorAlignment = 4;
        info->descriptor_heap_properties.maxPushDataSize = 256;
    }

    device->vk_procs.vkGetPhysicalDeviceDescriptorSizeEXT = rs_test_vkGetPhysicalDeviceDescriptorSizeEXT;
    device->vk_procs.vkCreateDescriptorSetLayout = rs_test_vkCreateDescriptorSetLayout;
    device->vk_procs.vkDestroyDescriptorSetLayout = rs_test_vkDestroyDescriptorSetLayout;
    device->vk_procs.vkCreatePipelineLayout = rs_test_vkCreatePipelineLayout;
    device->vk_procs.vkDestroyPipelineLayout = rs_test_vkDestroyPipelineLayout;

    hr = vkd3d_bindless_state_init(&device->bindless_state, device);
    CHECK(SUCCEEDED(hr), "bindless state: hr %#x", (unsigned int)hr);
    CHECK(d3d12_device_use_descriptor_heap(device) == (model == RS_TEST_DESCRIPTOR_HEAP),
            "binding model %u: descriptor heap %u", model, d3d12_device_use_descriptor_heap(device));
    if (FAILED(hr))
    {
        pthread_mutex_destroy(&device->sampler_state.mutex);
        free(device);
        return NULL;
    }
    return device;
}

static void rs_test_destroy_device(struct d3d12_device *device)
{
    CHECK(device->refcount == 1, "device refcount %u after the test", (unsigned int)device->refcount);
    vkd3d_bindless_state_cleanup(&device->bindless_state, device);
    pthread_mutex_destroy(&device->sampler_state.mutex);
    free(device);
}

/* Serializes a version 1.1 root signature to a DXBC container with an RTS0 part and creates the root
 * signature from it, through the entry of ID3D12Device::CreateRootSignature. */
static HRESULT rs_test_create_root_signature(struct d3d12_device *device, const D3D12_ROOT_SIGNATURE_DESC1 *desc,
        struct d3d12_root_signature **root_signature)
{
    D3D12_VERSIONED_ROOT_SIGNATURE_DESC versioned;
    struct vkd3d_shader_code dxbc = {0};
    HRESULT hr;
    int ret;

    *root_signature = NULL;
    memset(&versioned, 0, sizeof(versioned));
    versioned.Version = D3D_ROOT_SIGNATURE_VERSION_1_1;
    versioned.Desc_1_1 = *desc;
    if ((ret = vkd3d_shader_serialize_root_signature(
            (const struct vkd3d_versioned_root_signature_desc *)&versioned, &dxbc)) < 0)
    {
        CHECK(false, "root signature serialization: vkd3d result %d", ret);
        return E_FAIL;
    }

    hr = d3d12_root_signature_create(device, dxbc.code, dxbc.size, root_signature);
    vkd3d_shader_free_shader_code(&dxbc);
    return hr;
}

static void rs_test_release_root_signature(struct d3d12_root_signature *root_signature)
{
    if (root_signature)
        ID3D12RootSignature_Release(&root_signature->ID3D12RootSignature_iface);
}

#endif
