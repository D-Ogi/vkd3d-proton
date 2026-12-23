/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: LGPL-2.1-or-later
 *
 * Offline host unit tests for:
 * - BD-579 (D3D12 RelaxedCasting): DXGI_FORMAT_R16_UINT and DXGI_FORMAT_R16_SINT
 *   depth-stencil resource validation, depth format lookup, and CheckFormatSupport
 *   comparison-sampling guard (must not advertise comparison sample/gather on integer
 *   formats, while preserving R16_UNORM / R32_FLOAT comparison support).
 * - BD-581 (MaxSamplerDescriptorHeapSize): VK_EXT_descriptor_heap sampler heap size
 *   bounded by the custom border color bank (min(4096, maxCustomBorderColorSamplers)),
 *   and vkd3d_sampler_state_register_custom_border_color bank bounds and failure hygiene.
 */
#define VKD3D_DBG_CHANNEL VKD3D_DBG_CHANNEL_API

#include "../vkd3d/vkd3d_private.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern CONST_VTBL struct ID3D12Device15Vtbl d3d12_device_vtbl_heap_generic;

static unsigned int checks;
static unsigned int failures;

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

#define CHECK(cond, ...) do { \
    ++checks; \
    if (!(cond)) { \
        fprintf(stderr, "FAIL (%s:%d): ", __FILE__, __LINE__); \
        fprintf(stderr, __VA_ARGS__); \
        fprintf(stderr, "\n"); \
        ++failures; \
    } \
} while (0)

static struct
{
    uint32_t next_border_idx;
    unsigned int register_calls;
    VkResult fail_next_register;
} g_mock;

static void VKAPI_CALL mock_vkGetPhysicalDeviceFormatProperties2(
        VkPhysicalDevice physicalDevice, VkFormat format, VkFormatProperties2 *pFormatProperties)
{
    VkFormatProperties3 *props3;
    VkFormatFeatureFlags2 flags = 0;

    (void)physicalDevice;
    switch (format)
    {
        case VK_FORMAT_D16_UNORM:
        case VK_FORMAT_D32_SFLOAT:
        case VK_FORMAT_D32_SFLOAT_S8_UINT:
            flags = VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT |
                    VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT |
                    VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_LINEAR_BIT |
                    VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT |
                    VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT;
            break;
        case VK_FORMAT_D24_UNORM_S8_UINT:
            /* Simulate AMD hardware without native D24S8. */
            flags = 0;
            break;
        case VK_FORMAT_R16_UNORM:
        case VK_FORMAT_R16_SNORM:
        case VK_FORMAT_R16_SFLOAT:
        case VK_FORMAT_R32_SFLOAT:
            flags = VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT |
                    VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BLEND_BIT |
                    VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT |
                    VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_LINEAR_BIT |
                    VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT |
                    VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT |
                    VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT;
            break;
        case VK_FORMAT_R16_UINT:
        case VK_FORMAT_R16_SINT:
        case VK_FORMAT_R32_UINT:
        case VK_FORMAT_R32_SINT:
            flags = VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT |
                    VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT |
                    VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT |
                    VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT |
                    VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT;
            break;
        default:
            flags = VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT |
                    VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT |
                    VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT;
            break;
    }

    pFormatProperties->formatProperties.optimalTilingFeatures = (VkFormatFeatureFlags)flags;
    pFormatProperties->formatProperties.linearTilingFeatures = (VkFormatFeatureFlags)flags;
    pFormatProperties->formatProperties.bufferFeatures = VK_FORMAT_FEATURE_UNIFORM_TEXEL_BUFFER_BIT;

    for (props3 = pFormatProperties->pNext; props3; props3 = props3->pNext)
    {
        if (props3->sType == VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3)
        {
            props3->optimalTilingFeatures = flags;
            props3->linearTilingFeatures = flags;
            props3->bufferFeatures = VK_FORMAT_FEATURE_2_UNIFORM_TEXEL_BUFFER_BIT;
        }
    }
}

static VkResult VKAPI_CALL mock_vkGetPhysicalDeviceImageFormatProperties2(
        VkPhysicalDevice physicalDevice,
        const VkPhysicalDeviceImageFormatInfo2 *pImageFormatInfo,
        VkImageFormatProperties2 *pImageFormatProperties)
{
    (void)physicalDevice;
    (void)pImageFormatInfo;
    memset(&pImageFormatProperties->imageFormatProperties, 0,
            sizeof(pImageFormatProperties->imageFormatProperties));
    pImageFormatProperties->imageFormatProperties.maxExtent.width = 16384;
    pImageFormatProperties->imageFormatProperties.maxExtent.height = 16384;
    pImageFormatProperties->imageFormatProperties.maxExtent.depth = 2048;
    pImageFormatProperties->imageFormatProperties.maxMipLevels = 15;
    pImageFormatProperties->imageFormatProperties.maxArrayLayers = 2048;
    pImageFormatProperties->imageFormatProperties.sampleCounts =
            VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_2_BIT | VK_SAMPLE_COUNT_4_BIT | VK_SAMPLE_COUNT_8_BIT;
    pImageFormatProperties->imageFormatProperties.maxResourceSize = 1ull << 32;
    return VK_SUCCESS;
}

static VkResult VKAPI_CALL mock_vkRegisterCustomBorderColorEXT(
        VkDevice device, const VkSamplerCustomBorderColorCreateInfoEXT *pBorderColor,
        VkBool32 requestIndex, uint32_t *pIndex)
{
    (void)device;
    (void)pBorderColor;
    (void)requestIndex;
    g_mock.register_calls++;
    if (g_mock.fail_next_register != VK_SUCCESS)
    {
        VkResult vr = g_mock.fail_next_register;
        g_mock.fail_next_register = VK_SUCCESS;
        return vr;
    }
    *pIndex = g_mock.next_border_idx++;
    return VK_SUCCESS;
}

static void init_mock_device(struct d3d12_device *device)
{
    memset(device, 0, sizeof(*device));
    device->ID3D12Device_iface.lpVtbl = &d3d12_device_vtbl_heap_generic;
    device->vk_physical_device = (VkPhysicalDevice)(uintptr_t)0x1000u;
    device->vk_device = (VkDevice)(uintptr_t)0x2000u;
    device->vk_procs.vkGetPhysicalDeviceFormatProperties2 = mock_vkGetPhysicalDeviceFormatProperties2;
    device->vk_procs.vkGetPhysicalDeviceImageFormatProperties2 = mock_vkGetPhysicalDeviceImageFormatProperties2;
    device->vk_procs.vkRegisterCustomBorderColorEXT = mock_vkRegisterCustomBorderColorEXT;
    device->vk_info.EXT_descriptor_heap = true;
    device->vk_info.EXT_custom_border_color = true;
    device->device_info.descriptor_heap_features.descriptorHeap = VK_TRUE;
    device->device_info.descriptor_heap_properties.maxSamplerHeapSize = ~(VkDeviceSize)0u;
    device->device_info.descriptor_heap_properties.minSamplerHeapReservedRangeWithEmbedded = 0;
    device->device_info.descriptor_heap_properties.samplerDescriptorSize = 16;
    device->device_info.custom_border_color_properties.maxCustomBorderColorSamplers = 4096;
    device->bindless_state.flags = VKD3D_BINDLESS_HEAP;
    device->bindless_state.sampler_size_log2 = 4; /* 16 bytes */
    device->memory_info.has_gpu_upload_heap = true;
}

static void test_bd579_relaxed_casting_depth_formats(void)
{
    struct d3d12_device *device = calloc(1, sizeof(*device));
    D3D12_RESOURCE_DESC1 desc;
    D3D12_FEATURE_DATA_FORMAT_SUPPORT fs;
    const struct vkd3d_format *fmt;
    HRESULT hr;

    CHECK(device != NULL, "alloc mock device");
    if (!device)
        return;

    init_mock_device(device);
    hr = vkd3d_init_format_info(device);
    CHECK(hr == S_OK, "vkd3d_init_format_info succeeded (hr=%08lx)", (unsigned long)hr);

    /* 1. R16_UINT and R16_SINT must resolve to VK_FORMAT_D16_UNORM on depth_stencil lookup. */
    fmt = vkd3d_get_format(device, DXGI_FORMAT_R16_UINT, true);
    CHECK(fmt != NULL && fmt->vk_format == VK_FORMAT_D16_UNORM &&
            fmt->vk_aspect_mask == VK_IMAGE_ASPECT_DEPTH_BIT &&
            fmt->type == VKD3D_FORMAT_TYPE_UINT,
            "R16_UINT depth format resolves to D16_UNORM/UINT");

    fmt = vkd3d_get_format(device, DXGI_FORMAT_R16_SINT, true);
    CHECK(fmt != NULL && fmt->vk_format == VK_FORMAT_D16_UNORM &&
            fmt->vk_aspect_mask == VK_IMAGE_ASPECT_DEPTH_BIT &&
            fmt->type == VKD3D_FORMAT_TYPE_SINT,
            "R16_SINT depth format resolves to D16_UNORM/SINT");

    /* 2. Disallowed cross-kind formats must NOT resolve to depth formats. */
    fmt = vkd3d_get_format(device, DXGI_FORMAT_R16_FLOAT, true);
    CHECK(fmt != NULL && fmt->vk_format == VK_FORMAT_R16_SFLOAT, "R16_FLOAT stays color");
    fmt = vkd3d_get_format(device, DXGI_FORMAT_R16_SNORM, true);
    CHECK(fmt != NULL && fmt->vk_format == VK_FORMAT_R16_SNORM, "R16_SNORM stays color");
    fmt = vkd3d_get_format(device, DXGI_FORMAT_R32_UINT, true);
    CHECK(fmt != NULL && fmt->vk_format == VK_FORMAT_R32_UINT, "R32_UINT stays color");
    fmt = vkd3d_get_format(device, DXGI_FORMAT_R32_SINT, true);
    CHECK(fmt != NULL && fmt->vk_format == VK_FORMAT_R32_SINT, "R32_SINT stays color");

    /* 3. CreateCommittedResource validation for RelaxedCasting Case 45 (R16_UINT + ALLOW_DEPTH_STENCIL)
     *    and R16_SINT + ALLOW_DEPTH_STENCIL must succeed; disallowed formats must return E_INVALIDARG. */
    memset(&desc, 0, sizeof(desc));
    desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    desc.Width = 1;
    desc.Height = 1;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.SampleDesc.Count = 1;
    desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;

    desc.Format = DXGI_FORMAT_R16_UINT;
    hr = d3d12_resource_validate_desc(&desc, 0, NULL, device);
    CHECK(hr == S_OK, "R16_UINT + ALLOW_DEPTH_STENCIL accepted (hr=%08lx)", (unsigned long)hr);

    desc.Format = DXGI_FORMAT_R16_SINT;
    hr = d3d12_resource_validate_desc(&desc, 0, NULL, device);
    CHECK(hr == S_OK, "R16_SINT + ALLOW_DEPTH_STENCIL accepted (hr=%08lx)", (unsigned long)hr);

    desc.Format = DXGI_FORMAT_R16_FLOAT;
    hr = d3d12_resource_validate_desc(&desc, 0, NULL, device);
    CHECK(hr == E_INVALIDARG, "R16_FLOAT + ALLOW_DEPTH_STENCIL rejected (hr=%08lx)", (unsigned long)hr);

    desc.Format = DXGI_FORMAT_R16_SNORM;
    hr = d3d12_resource_validate_desc(&desc, 0, NULL, device);
    CHECK(hr == E_INVALIDARG, "R16_SNORM + ALLOW_DEPTH_STENCIL rejected (hr=%08lx)", (unsigned long)hr);

    desc.Format = DXGI_FORMAT_R32_UINT;
    hr = d3d12_resource_validate_desc(&desc, 0, NULL, device);
    CHECK(hr == E_INVALIDARG, "R32_UINT + ALLOW_DEPTH_STENCIL rejected (hr=%08lx)", (unsigned long)hr);

    /* 4. CheckFormatSupport must NOT report comparison sampling/gather on integer R16_UINT/R16_SINT,
     *    while still reporting both on R16_UNORM and R32_FLOAT. */
    memset(&fs, 0, sizeof(fs));
    fs.Format = DXGI_FORMAT_R16_UINT;
    hr = ID3D12Device15_CheckFeatureSupport(&device->ID3D12Device_iface,
            D3D12_FEATURE_FORMAT_SUPPORT, &fs, sizeof(fs));
    CHECK(hr == S_OK, "CheckFeatureSupport(R16_UINT) succeeded");
    CHECK((fs.Support1 & (D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE_COMPARISON |
            D3D12_FORMAT_SUPPORT1_SHADER_GATHER_COMPARISON)) == 0,
            "R16_UINT does not advertise comparison sample/gather (Support1=%#x)", fs.Support1);

    memset(&fs, 0, sizeof(fs));
    fs.Format = DXGI_FORMAT_R16_SINT;
    hr = ID3D12Device15_CheckFeatureSupport(&device->ID3D12Device_iface,
            D3D12_FEATURE_FORMAT_SUPPORT, &fs, sizeof(fs));
    CHECK(hr == S_OK, "CheckFeatureSupport(R16_SINT) succeeded");
    CHECK((fs.Support1 & (D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE_COMPARISON |
            D3D12_FORMAT_SUPPORT1_SHADER_GATHER_COMPARISON)) == 0,
            "R16_SINT does not advertise comparison sample/gather (Support1=%#x)", fs.Support1);

    memset(&fs, 0, sizeof(fs));
    fs.Format = DXGI_FORMAT_R16_UNORM;
    hr = ID3D12Device15_CheckFeatureSupport(&device->ID3D12Device_iface,
            D3D12_FEATURE_FORMAT_SUPPORT, &fs, sizeof(fs));
    CHECK(hr == S_OK, "CheckFeatureSupport(R16_UNORM) succeeded");
    CHECK((fs.Support1 & (D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE_COMPARISON |
            D3D12_FORMAT_SUPPORT1_SHADER_GATHER_COMPARISON)) ==
            (D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE_COMPARISON |
             D3D12_FORMAT_SUPPORT1_SHADER_GATHER_COMPARISON),
            "R16_UNORM preserves comparison sample/gather (Support1=%#x)", fs.Support1);

    memset(&fs, 0, sizeof(fs));
    fs.Format = DXGI_FORMAT_R32_FLOAT;
    hr = ID3D12Device15_CheckFeatureSupport(&device->ID3D12Device_iface,
            D3D12_FEATURE_FORMAT_SUPPORT, &fs, sizeof(fs));
    CHECK(hr == S_OK, "CheckFeatureSupport(R32_FLOAT) succeeded");
    CHECK((fs.Support1 & (D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE_COMPARISON |
            D3D12_FORMAT_SUPPORT1_SHADER_GATHER_COMPARISON)) ==
            (D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE_COMPARISON |
             D3D12_FORMAT_SUPPORT1_SHADER_GATHER_COMPARISON),
            "R32_FLOAT preserves comparison sample/gather (Support1=%#x)", fs.Support1);

    vkd3d_cleanup_format_info(device);
    free(device);
}

static void test_bd581_sampler_heap_and_border_bank(void)
{
    struct d3d12_device *device = calloc(1, sizeof(*device));
    struct vkd3d_sampler_state state;
    VkSamplerCustomBorderColorCreateInfoEXT info;
    uint32_t count, idx, i;
    unsigned int calls_before;
    HRESULT hr;

    CHECK(device != NULL, "alloc mock device");
    if (!device)
        return;

    /* 1. AMD RADV (maxSamplerHeapSize=~0, maxCustomBorderColorSamplers=4096) -> 4096. */
    init_mock_device(device);
    count = d3d12_device_get_max_descriptor_heap_size(device, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);
    CHECK(count == 4096u, "AMD RADV descriptor_heap reports 4096 samplers (got %u)", count);
    CHECK(((count - 1u) >> 4) + 1u <= 16384u, "VerifySamplerBorderColor RT height fits D3D12 16384 limit");

    /* 2. Driver reporting > 4096 custom border colors is still bounded by VKD3D_MAX_CUSTOM_BORDER_COLOR_BANK_SIZE. */
    device->device_info.custom_border_color_properties.maxCustomBorderColorSamplers = 65536u;
    count = d3d12_device_get_max_descriptor_heap_size(device, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);
    CHECK(count == VKD3D_MAX_CUSTOM_BORDER_COLOR_BANK_SIZE,
            "Huge custom border bank capped at 4096 (got %u)", count);

    /* 3. NVIDIA-like (maxCustomBorderColorSamplers=4000) -> 4000. */
    device->device_info.custom_border_color_properties.maxCustomBorderColorSamplers = 4000u;
    count = d3d12_device_get_max_descriptor_heap_size(device, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);
    CHECK(count == 4000u, "4000 custom border bank reports 4000 samplers (got %u)", count);

    /* 4. Low custom border color count (< 2048) clamps at VKD3D_MIN_SAMPLER_DESCRIPTOR_COUNT (2048). */
    device->device_info.custom_border_color_properties.maxCustomBorderColorSamplers = 1024u;
    count = d3d12_device_get_max_descriptor_heap_size(device, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);
    CHECK(count == VKD3D_MIN_SAMPLER_DESCRIPTOR_COUNT,
            "Low custom border bank clamps to 2048 (got %u)", count);

    /* 5. Missing EXT_custom_border_color reports 2048. */
    device->vk_info.EXT_custom_border_color = false;
    device->device_info.custom_border_color_properties.maxCustomBorderColorSamplers = 4096u;
    count = d3d12_device_get_max_descriptor_heap_size(device, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);
    CHECK(count == VKD3D_MIN_SAMPLER_DESCRIPTOR_COUNT,
            "No EXT_custom_border_color reports 2048 (got %u)", count);

    /* 6. Tight maxSamplerHeapSize (3000 * 16 usable) reports 3000. */
    device->vk_info.EXT_custom_border_color = true;
    device->device_info.descriptor_heap_properties.maxSamplerHeapSize = 3000u * 16u + 64u;
    device->device_info.descriptor_heap_properties.minSamplerHeapReservedRangeWithEmbedded = 64u;
    count = d3d12_device_get_max_descriptor_heap_size(device, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);
    CHECK(count == 3000u, "Tight maxSamplerHeapSize reports 3000 (got %u)", count);

    /* 7. Sampler state border color bank registration: error hygiene + full 4096 capacity + dedup + overflow. */
    init_mock_device(device);
    memset(&g_mock, 0, sizeof(g_mock));
    hr = vkd3d_sampler_state_init(&state, device);
    CHECK(hr == S_OK, "vkd3d_sampler_state_init succeeded");
    CHECK(state.border_color_bank_size == 4096u, "border_color_bank_size == 4096 (got %zu)",
            state.border_color_bank_size);

    memset(&info, 0, sizeof(info));
    info.sType = VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT;

    /* Failing vkRegisterCustomBorderColorEXT must return UINT32_MAX without caching or incrementing count. */
    g_mock.fail_next_register = VK_ERROR_OUT_OF_HOST_MEMORY;
    info.customBorderColor.uint32[0] = 0xdeadbeefu;
    idx = vkd3d_sampler_state_register_custom_border_color(device, &state,
            VK_BORDER_COLOR_INT_CUSTOM_EXT, &info);
    CHECK(idx == UINT32_MAX, "Failed registration returns UINT32_MAX (got %u)", idx);
    CHECK(state.border_color_count == 0u, "Failed registration does not increment border_color_count (got %zu)",
            state.border_color_count);

    /* Register all 4096 unique border colors cleanly. */
    for (i = 0; i < 4096u; ++i)
    {
        info.customBorderColor.uint32[0] = i + 1u;
        idx = vkd3d_sampler_state_register_custom_border_color(device, &state,
                VK_BORDER_COLOR_INT_CUSTOM_EXT, &info);
        if (idx != i)
        {
            CHECK(idx == i, "Color %u expected index %u, got %u", i, i, idx);
            break;
        }
    }
    CHECK(state.border_color_count == 4096u, "All 4096 unique border colors registered (count=%zu)",
            state.border_color_count);

    /* Duplicate hits cache with no extra vkRegisterCustomBorderColorEXT call. */
    calls_before = g_mock.register_calls;
    info.customBorderColor.uint32[0] = 1234u;
    idx = vkd3d_sampler_state_register_custom_border_color(device, &state,
            VK_BORDER_COLOR_INT_CUSTOM_EXT, &info);
    CHECK(idx == 1233u && g_mock.register_calls == calls_before,
            "Duplicate border color reused cached index 1233 without VK call (idx=%u)", idx);

    /* 4097th distinct color overflows bank cleanly to UINT32_MAX. */
    info.customBorderColor.uint32[0] = 0x7fffffffu;
    idx = vkd3d_sampler_state_register_custom_border_color(device, &state,
            VK_BORDER_COLOR_INT_CUSTOM_EXT, &info);
    CHECK(idx == UINT32_MAX, "4097th distinct color returns UINT32_MAX (got %u)", idx);

    vkd3d_sampler_state_cleanup(&state, device);
    free(device);
}

int main(void)
{
    test_bd579_relaxed_casting_depth_formats();
    test_bd581_sampler_heap_and_border_bank();
    printf("relaxed_cast_sampler_heap_test: %u checks, %u failures\n", checks, failures);
    return failures ? 1 : 0;
}
