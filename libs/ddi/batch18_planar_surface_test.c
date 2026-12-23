/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: LGPL-2.1-or-later
 *
 * Offline host unit tests for Batch 18 Map Default Texture Bug 3:
 * Planar YUV (NV12/P010/P016) CPU-visible surface queries and create-time checks in vkd3d-proton.
 * No GPU required.
 */
#define VKD3D_DBG_CHANNEL VKD3D_DBG_CHANNEL_API

#include "../vkd3d/vkd3d_private.h"
#include "bc250_vkd3d_engine.h"

#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

struct mock_image
{
    VkImageCreateInfo info;
    uint32_t plane_count;
    struct bc250_image_surface planes[BC250_SURFACE_MAX_PLANES];
};

static struct
{
    unsigned int create_image_calls;
    unsigned int destroy_image_calls;
    unsigned int bind_image_calls;
    unsigned int plane_query_calls;
    unsigned int legacy_query_calls;
    VkImageCreateInfo last_create_info;

    /* Mutate the Nth created image (1-based) to test bound-vs-described mismatch and metadata refusal. */
    unsigned int mutate_on_create_index;
    uint32_t mutate_plane;
    uint64_t mutate_offset_delta;
    uint32_t mutate_metadata;
    uint32_t mutate_plane_count;
    VkResult force_plane_query_result;
} g_mock;

static void reset_mock(void)
{
    memset(&g_mock, 0, sizeof(g_mock));
}

static uint32_t format_plane_count(VkFormat fmt)
{
    switch (fmt)
    {
        case VK_FORMAT_G8_B8R8_2PLANE_420_UNORM:
        case VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16:
        case VK_FORMAT_G16_B16R16_2PLANE_420_UNORM:
            return 2;
        case VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM:
            return 3;
        default:
            return 1;
    }
}

static uint32_t format_plane_bpe(VkFormat fmt, uint32_t plane)
{
    switch (fmt)
    {
        case VK_FORMAT_G8_B8R8_2PLANE_420_UNORM:
            return plane == 0 ? 1 : 2;
        case VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16:
        case VK_FORMAT_G16_B16R16_2PLANE_420_UNORM:
            return plane == 0 ? 2 : 4;
        case VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM:
            return 1;
        default:
            return 4;
    }
}

static void fill_mock_planes(struct mock_image *img)
{
    uint64_t offset = 0;
    uint32_t p, lv;

    img->plane_count = format_plane_count(img->info.format);
    for (p = 0; p < img->plane_count; ++p)
    {
        struct bc250_image_surface *s = &img->planes[p];
        uint32_t pw = p == 0 ? img->info.extent.width : img->info.extent.width / 2;
        uint32_t ph = p == 0 ? img->info.extent.height : img->info.extent.height / 2;
        uint32_t bpe = format_plane_bpe(img->info.format, p);

        vkd3d_bc250_surface_init(s);
        s->swizzle_mode = 25; /* 64KB_S_X style */
        s->resource_type = 1; /* 2D */
        s->bpe = bpe;
        s->element_width = 1;
        s->element_height = 1;
        s->equation_index = 10 + p;
        s->tile_swizzle = 0;
        s->block_width = 128;
        s->block_height = 128;
        s->block_slices = 1;
        s->first_mip_in_tail = img->info.mipLevels;
        s->level_count = img->info.mipLevels;
        s->slice_count = img->info.arrayLayers;
        s->metadata = 0;
        s->slice_size = 0x10000ull * ((pw * ph * bpe + 0xffffull) / 0x10000ull);
        if (!s->slice_size)
            s->slice_size = 0x10000ull;
        s->surface_size = s->slice_size * s->slice_count;
        s->surface_offset = offset;
        offset += s->surface_size;
        for (lv = 0; lv < s->level_count; ++lv)
        {
            s->levels[lv].pitch = max(pw >> lv, 1u);
            s->levels[lv].height = max(ph >> lv, 1u);
            s->levels[lv].depth = 1;
            s->levels[lv].macro_block_offset = 0x10000ull * lv;
        }
    }
}

static VkResult VKAPI_CALL mock_vkCreateImage(VkDevice dev, const VkImageCreateInfo *pCreateInfo,
        const VkAllocationCallbacks *pAlloc, VkImage *pImage)
{
    struct mock_image *img;
    (void)dev;
    (void)pAlloc;

    g_mock.create_image_calls++;
    g_mock.last_create_info = *pCreateInfo;
    img = calloc(1, sizeof(*img));
    img->info = *pCreateInfo;
    fill_mock_planes(img);

    if (g_mock.mutate_on_create_index && g_mock.create_image_calls == g_mock.mutate_on_create_index)
    {
        if (g_mock.mutate_plane < img->plane_count)
        {
            img->planes[g_mock.mutate_plane].surface_offset += g_mock.mutate_offset_delta;
            img->planes[g_mock.mutate_plane].metadata |= g_mock.mutate_metadata;
        }
        if (g_mock.mutate_plane_count)
            img->plane_count = g_mock.mutate_plane_count;
    }

    *pImage = (VkImage)(uintptr_t)img;
    return VK_SUCCESS;
}

static void VKAPI_CALL mock_vkDestroyImage(VkDevice dev, VkImage image, const VkAllocationCallbacks *pAlloc)
{
    (void)dev;
    (void)pAlloc;
    g_mock.destroy_image_calls++;
    free((struct mock_image *)(uintptr_t)image);
}

static void VKAPI_CALL mock_vkGetImageMemoryRequirements(VkDevice dev, VkImage image, VkMemoryRequirements *reqs)
{
    const struct mock_image *img = (const struct mock_image *)(uintptr_t)image;
    uint64_t total = 0;
    uint32_t p;
    (void)dev;

    for (p = 0; p < img->plane_count; ++p)
    {
        uint64_t end = img->planes[p].surface_offset + img->planes[p].surface_size;
        if (end > total)
            total = end;
    }
    reqs->size = total ? total : 0x10000ull;
    reqs->alignment = 0x10000ull;
    reqs->memoryTypeBits = 0x1u;
}

static VkResult VKAPI_CALL mock_vkBindImageMemory2(VkDevice dev, uint32_t count, const VkBindImageMemoryInfo *infos)
{
    (void)dev;
    (void)count;
    (void)infos;
    g_mock.bind_image_calls++;
    return VK_SUCCESS;
}

static void VKAPI_CALL mock_vkGetPhysicalDeviceFormatProperties(VkPhysicalDevice phys, VkFormat format,
        VkFormatProperties *props)
{
    (void)phys;
    (void)format;
    memset(props, 0, sizeof(*props));
    props->optimalTilingFeatures = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
            VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
            VK_FORMAT_FEATURE_TRANSFER_DST_BIT |
            VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT |
            VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT |
            VK_FORMAT_FEATURE_DISJOINT_BIT;
    props->linearTilingFeatures = props->optimalTilingFeatures;
}

static void VKAPI_CALL mock_vkGetPhysicalDeviceFormatProperties2(VkPhysicalDevice phys, VkFormat format,
        VkFormatProperties2 *props2)
{
    mock_vkGetPhysicalDeviceFormatProperties(phys, format, &props2->formatProperties);
    if (props2->pNext)
    {
        VkFormatProperties3 *p3 = (VkFormatProperties3 *)props2->pNext;
        if (p3->sType == VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3)
        {
            p3->optimalTilingFeatures = props2->formatProperties.optimalTilingFeatures;
            p3->linearTilingFeatures = props2->formatProperties.linearTilingFeatures;
            p3->bufferFeatures = props2->formatProperties.bufferFeatures;
        }
    }
}

static VkResult VKAPI_CALL mock_vkGetPhysicalDeviceImageFormatProperties2(VkPhysicalDevice phys,
        const VkPhysicalDeviceImageFormatInfo2 *info, VkImageFormatProperties2 *props2)
{
    (void)phys;
    (void)info;
    memset(&props2->imageFormatProperties, 0, sizeof(props2->imageFormatProperties));
    props2->imageFormatProperties.maxExtent.width = 16384;
    props2->imageFormatProperties.maxExtent.height = 16384;
    props2->imageFormatProperties.maxExtent.depth = 2048;
    props2->imageFormatProperties.maxMipLevels = 15;
    props2->imageFormatProperties.maxArrayLayers = 2048;
    props2->imageFormatProperties.sampleCounts = VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_4_BIT;
    props2->imageFormatProperties.maxResourceSize = 1ull << 32;
    return VK_SUCCESS;
}

static VkResult VKAPI_CALL mock_bc250_get_image_surface(VkDevice dev, VkImage image, struct bc250_image_surface *out)
{
    const struct mock_image *img = (const struct mock_image *)(uintptr_t)image;
    (void)dev;

    g_mock.legacy_query_calls++;
    if (!out || out->revision != BC250_SURFACE_REVISION || out->size != sizeof(*out))
        return VK_ERROR_INITIALIZATION_FAILED;
    memset((uint8_t *)out + offsetof(struct bc250_image_surface, swizzle_mode), 0,
            sizeof(*out) - offsetof(struct bc250_image_surface, swizzle_mode));
    if (img->plane_count != 1)
        return VK_ERROR_FEATURE_NOT_PRESENT;
    *out = img->planes[0];
    return VK_SUCCESS;
}

static VkResult VKAPI_CALL mock_bc250_get_image_plane_surface(VkDevice dev, VkImage image, uint32_t plane,
        uint32_t *out_plane_count, struct bc250_image_surface *out)
{
    const struct mock_image *img = (const struct mock_image *)(uintptr_t)image;
    (void)dev;

    g_mock.plane_query_calls++;
    if (!out || out->revision != BC250_SURFACE_REVISION || out->size != sizeof(*out))
        return VK_ERROR_INITIALIZATION_FAILED;
    if (out_plane_count)
        *out_plane_count = 0;
    memset((uint8_t *)out + offsetof(struct bc250_image_surface, swizzle_mode), 0,
            sizeof(*out) - offsetof(struct bc250_image_surface, swizzle_mode));
    if (g_mock.force_plane_query_result != VK_SUCCESS)
        return g_mock.force_plane_query_result;
    if (plane >= img->plane_count || img->plane_count > BC250_SURFACE_MAX_PLANES)
        return VK_ERROR_FEATURE_NOT_PRESENT;
    *out = img->planes[plane];
    if (out_plane_count)
        *out_plane_count = img->plane_count;
    return VK_SUCCESS;
}

static struct vkd3d_instance g_mock_instance;

static struct d3d12_device *create_mock_device(void)
{
    extern CONST_VTBL struct ID3D12Device15Vtbl d3d12_device_vtbl_default;
    struct d3d12_device *device = calloc(1, sizeof(*device));
    memset(&g_mock_instance, 0, sizeof(g_mock_instance));
    g_mock_instance.vk_procs.vkGetPhysicalDeviceFormatProperties = mock_vkGetPhysicalDeviceFormatProperties;
    g_mock_instance.vk_procs.vkGetPhysicalDeviceFormatProperties2 = mock_vkGetPhysicalDeviceFormatProperties2;

    device->ID3D12Device_iface.lpVtbl = &d3d12_device_vtbl_default;
    device->refcount = 1;
    device->vkd3d_instance = &g_mock_instance;
    device->vk_physical_device = (VkPhysicalDevice)(uintptr_t)0x2222u;
    device->vk_device = (VkDevice)(uintptr_t)0x1111u;

    device->device_info.properties2.properties.limits.maxImageDimension2D = 16384;
    device->device_info.properties2.properties.limits.maxImageDimension3D = 2048;
    device->device_info.properties2.properties.limits.maxImageArrayLayers = 2048;
    device->vk_info.device_limits = device->device_info.properties2.properties.limits;

    device->vk_procs.vkGetPhysicalDeviceFormatProperties = mock_vkGetPhysicalDeviceFormatProperties;
    device->vk_procs.vkGetPhysicalDeviceFormatProperties2 = mock_vkGetPhysicalDeviceFormatProperties2;
    device->vk_procs.vkGetPhysicalDeviceImageFormatProperties2 = mock_vkGetPhysicalDeviceImageFormatProperties2;
    device->vk_procs.vkCreateImage = mock_vkCreateImage;
    device->vk_procs.vkDestroyImage = mock_vkDestroyImage;
    device->vk_procs.vkGetImageMemoryRequirements = mock_vkGetImageMemoryRequirements;
    device->vk_procs.vkBindImageMemory2 = mock_vkBindImageMemory2;
    pthread_mutex_init(&device->mutex, NULL);
    pthread_mutex_init(&device->global_submission_mutex, NULL);
    vkd3d_private_store_init(&device->private_store);
    vkd3d_va_map_init(&device->memory_allocator.va_map);

    device->bc250_get_image_surface = mock_bc250_get_image_surface;
    device->bc250_get_image_plane_surface = mock_bc250_get_image_plane_surface;

    CHECK(SUCCEEDED(vkd3d_init_format_info(device)), "vkd3d_init_format_info");
    return device;
}

static void destroy_mock_device(struct d3d12_device *device)
{
    vkd3d_cleanup_format_info(device);
    vkd3d_va_map_cleanup(&device->memory_allocator.va_map);
    vkd3d_private_store_destroy(&device->private_store);
    pthread_mutex_destroy(&device->global_submission_mutex);
    pthread_mutex_destroy(&device->mutex);
    free(device);
}

static D3D12_RESOURCE_DESC1 make_tex2d_desc(DXGI_FORMAT fmt, UINT64 w, UINT h, UINT16 layers, UINT16 mips)
{
    D3D12_RESOURCE_DESC1 d;
    memset(&d, 0, sizeof(d));
    d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    d.Width = w;
    d.Height = h;
    d.DepthOrArraySize = layers;
    d.MipLevels = mips;
    d.Format = fmt;
    d.SampleDesc.Count = 1;
    d.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
    return d;
}

static void test_query_image_planes(struct d3d12_device *device)
{
    ID3D12Device *iface = (ID3D12Device *)&device->ID3D12Device_iface;
    const DXGI_FORMAT planar_fmts[] = {DXGI_FORMAT_NV12, DXGI_FORMAT_P010, DXGI_FORMAT_P016};
    const uint32_t expected_bpe[3][2] = {{1, 2}, {2, 4}, {2, 4}};
    unsigned int f;

    for (f = 0; f < ARRAY_SIZE(planar_fmts); ++f)
    {
        D3D12_RESOURCE_DESC1 desc = make_tex2d_desc(planar_fmts[f], 128, 96, 1, 1);
        struct bc250_image_surface planes[BC250_SURFACE_MAX_PLANES];
        uint32_t count = 0;
        HRESULT hr;

        reset_mock();
        vkd3d_bc250_surface_init(&planes[0]);
        vkd3d_bc250_surface_init(&planes[1]);
        vkd3d_bc250_surface_init(&planes[2]);

        hr = vkd3d_query_image_planes(iface, &desc, BC250_SURFACE_MAX_PLANES, &count, planes);
        CHECK(hr == S_OK, "planar fmt %#x -> S_OK (got %#x)", planar_fmts[f], (unsigned)hr);
        CHECK(count == 2, "planar fmt %#x plane_count == 2 (got %u)", planar_fmts[f], count);
        CHECK(g_mock.create_image_calls == 1 && g_mock.destroy_image_calls == 1,
                "single vkCreateImage/vkDestroyImage for all planes (create=%u destroy=%u)",
                g_mock.create_image_calls, g_mock.destroy_image_calls);
        CHECK((g_mock.last_create_info.flags & VK_IMAGE_CREATE_ALIAS_BIT) != 0,
                "planar query sets VK_IMAGE_CREATE_ALIAS_BIT");
        CHECK(planes[0].bpe == expected_bpe[f][0] && planes[1].bpe == expected_bpe[f][1],
                "planar fmt %#x bpe (%u,%u) matches expected (%u,%u)", planar_fmts[f],
                planes[0].bpe, planes[1].bpe, expected_bpe[f][0], expected_bpe[f][1]);
        CHECK(planes[0].surface_offset == 0 && planes[1].surface_offset >= planes[0].surface_size,
                "plane 0 at 0 and plane 1 after plane 0 (off1=%llu size0=%llu)",
                (unsigned long long)planes[1].surface_offset, (unsigned long long)planes[0].surface_size);
        CHECK(planes[0].equation_index == 10 && planes[1].equation_index == 11,
                "per-plane equations preserved (%u,%u)", planes[0].equation_index, planes[1].equation_index);
        CHECK(planes[2].swizzle_mode == 0 && planes[2].surface_size == 0,
                "unused tail entry 2 stays zeroed");

        /* Short capacity (1) on a 2-plane image -> S_FALSE, count=2, plane 0 filled. */
        reset_mock();
        vkd3d_bc250_surface_init(&planes[0]);
        count = 0;
        hr = vkd3d_query_image_planes(iface, &desc, 1, &count, planes);
        CHECK(hr == S_FALSE && count == 2 && planes[0].bpe == expected_bpe[f][0],
                "capacity 1 on 2-plane fmt %#x -> S_FALSE, count=2", planar_fmts[f]);
    }

    /* Single-plane RGBA8 via QueryImagePlanes -> S_OK, count=1. */
    {
        D3D12_RESOURCE_DESC1 desc = make_tex2d_desc(DXGI_FORMAT_R8G8B8A8_UNORM, 64, 64, 1, 3);
        struct bc250_image_surface planes[BC250_SURFACE_MAX_PLANES];
        uint32_t count = 0;

        reset_mock();
        vkd3d_bc250_surface_init(&planes[0]);
        vkd3d_bc250_surface_init(&planes[1]);
        CHECK(vkd3d_query_image_planes(iface, &desc, 2, &count, planes) == S_OK && count == 1 && planes[0].bpe == 4,
                "RGBA8 via QueryImagePlanes -> S_OK, count=1");
    }

    /* Argument validation: bad Revision/Size on ANY entry must write nothing. */
    {
        D3D12_RESOURCE_DESC1 desc = make_tex2d_desc(DXGI_FORMAT_NV12, 64, 64, 1, 1);
        D3D12_RESOURCE_DESC1 bad;
        struct bc250_image_surface planes[2], before[2];
        uint32_t count = 77;

        memset(planes, 0x5a, sizeof(planes));
        planes[0].revision = BC250_SURFACE_REVISION;
        planes[0].size = sizeof(planes[0]);
        planes[1].revision = 2; /* bad revision on entry 1 */
        planes[1].size = sizeof(planes[1]);
        memcpy(before, planes, sizeof(before));
        CHECK(vkd3d_query_image_planes(iface, &desc, 2, &count, planes) == E_INVALIDARG &&
                count == 77 && !memcmp(planes, before, sizeof(planes)),
                "bad revision on entry 1 returns E_INVALIDARG untouched");

        planes[1].revision = BC250_SURFACE_REVISION;
        planes[1].size = sizeof(planes[1]) - 8;
        memcpy(before, planes, sizeof(before));
        CHECK(vkd3d_query_image_planes(iface, &desc, 2, &count, planes) == E_INVALIDARG &&
                count == 77 && !memcmp(planes, before, sizeof(planes)),
                "bad size on entry 1 returns E_INVALIDARG untouched");

        vkd3d_bc250_surface_init(&planes[0]);
        CHECK(vkd3d_query_image_planes(iface, &desc, 0, &count, planes) == E_INVALIDARG, "capacity 0 refused");
        CHECK(vkd3d_query_image_planes(iface, &desc, 4, &count, planes) == E_INVALIDARG, "capacity 4 refused");
        CHECK(vkd3d_query_image_planes(iface, &desc, 1, NULL, planes) == E_INVALIDARG, "NULL plane_count refused");
        CHECK(vkd3d_query_image_planes(iface, &desc, 1, &count, NULL) == E_INVALIDARG, "NULL surfaces refused");

        /* Buffer, MSAA, depth-stencil refused with E_INVALIDARG. */
        bad = desc;
        bad.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        CHECK(vkd3d_query_image_planes(iface, &bad, 1, &count, planes) == E_INVALIDARG && count == 0,
                "buffer refused");
        bad = desc;
        bad.SampleDesc.Count = 2;
        CHECK(vkd3d_query_image_planes(iface, &bad, 1, &count, planes) == E_INVALIDARG && count == 0,
                "MSAA refused");
        bad = make_tex2d_desc(DXGI_FORMAT_D32_FLOAT, 64, 64, 1, 1);
        CHECK(vkd3d_query_image_planes(iface, &bad, 1, &count, planes) == E_INVALIDARG && count == 0,
                "depth format refused");
    }

    /* Older ICD with only bc250GetImageSurface: 1-plane RGBA8 succeeds, 2-plane NV12 returns E_NOTIMPL. */
    {
        D3D12_RESOURCE_DESC1 rgba = make_tex2d_desc(DXGI_FORMAT_R8G8B8A8_UNORM, 64, 64, 1, 1);
        D3D12_RESOURCE_DESC1 nv12 = make_tex2d_desc(DXGI_FORMAT_NV12, 64, 64, 1, 1);
        struct bc250_image_surface planes[2];
        uint32_t count = 0;

        device->bc250_get_image_plane_surface = NULL;
        reset_mock();
        vkd3d_bc250_surface_init(&planes[0]);
        vkd3d_bc250_surface_init(&planes[1]);
        CHECK(vkd3d_query_image_planes(iface, &rgba, 2, &count, planes) == S_OK && count == 1 &&
                g_mock.legacy_query_calls == 1,
                "legacy ICD fallback succeeds for 1-plane RGBA8");
        CHECK(vkd3d_query_image_planes(iface, &nv12, 2, &count, planes) == E_NOTIMPL && count == 0,
                "legacy ICD fallback returns E_NOTIMPL for 2-plane NV12");

        device->bc250_get_image_surface = NULL;
        CHECK(vkd3d_query_image_planes(iface, &rgba, 2, &count, planes) == E_NOTIMPL && count == 0,
                "no ICD surface query returns E_NOTIMPL");

        device->bc250_get_image_surface = mock_bc250_get_image_surface;
        device->bc250_get_image_plane_surface = mock_bc250_get_image_plane_surface;
    }
}

static void test_placed_cpu_visible_planar_check(struct d3d12_device *device)
{
    extern CONST_VTBL struct ID3D12Heap1Vtbl d3d12_heap_vtbl;
    struct d3d12_heap heap;
    D3D12_RESOURCE_DESC1 nv12 = make_tex2d_desc(DXGI_FORMAT_NV12, 128, 96, 1, 1);
    struct d3d12_resource *res = NULL;
    HRESULT hr;

    memset(&heap, 0, sizeof(heap));
    heap.ID3D12Heap_iface.lpVtbl = &d3d12_heap_vtbl;
    heap.refcount = 1;
    heap.internal_refcount = 1;
    heap.device = device;
    heap.desc.SizeInBytes = 4 * 1024 * 1024;
    heap.desc.Alignment = D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT;
    heap.desc.Properties.Type = D3D12_HEAP_TYPE_CUSTOM;
    heap.desc.Properties.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_WRITE_BACK;
    heap.desc.Properties.MemoryPoolPreference = D3D12_MEMORY_POOL_L0;
    heap.allocation.device_allocation.vk_memory = (VkDeviceMemory)(uintptr_t)0x3333u;
    heap.allocation.device_allocation.vk_memory_type = 0;
    heap.allocation.flags = VKD3D_ALLOCATION_FLAG_BORROWED_MEMORY;
    heap.allocation.resource.size = heap.desc.SizeInBytes;

    /* 1. Matching 2-plane NV12 on CPU-visible borrowed heap -> S_OK! */
    reset_mock();
    hr = d3d12_resource_create_placed(device, &nv12, &heap, 0, D3D12_RESOURCE_STATE_COMMON, NULL, 0, NULL, &res);
    CHECK(hr == S_OK && res != NULL, "NV12 placed on CPU-visible borrowed heap succeeds (hr=%#x)", (unsigned)hr);
    if (res)
    {
        CHECK((res->flags & VKD3D_RESOURCE_CPU_VISIBLE_IN_PLACE) != 0, "VKD3D_RESOURCE_CPU_VISIBLE_IN_PLACE set");
        CHECK(g_mock.bind_image_calls == 1, "vkBindImageMemory2 called once");
        ID3D12Resource2_Release(&res->ID3D12Resource_iface);
        res = NULL;
    }

    /* 2. Plane 1 offset mismatch on bound image (create #1 is bound, create #2 is described) -> E_INVALIDARG! */
    reset_mock();
    g_mock.mutate_on_create_index = 1;
    g_mock.mutate_plane = 1;
    g_mock.mutate_offset_delta = 0x10000;
    hr = d3d12_resource_create_placed(device, &nv12, &heap, 0, D3D12_RESOURCE_STATE_COMMON, NULL, 0, NULL, &res);
    CHECK(hr == E_INVALIDARG && res == NULL, "NV12 plane 1 offset mismatch refused (hr=%#x)", (unsigned)hr);

    /* 3. Plane 1 DCC metadata on bound image -> E_INVALIDARG! */
    reset_mock();
    g_mock.mutate_on_create_index = 1;
    g_mock.mutate_plane = 1;
    g_mock.mutate_metadata = BC250_SURFACE_METADATA_DCC;
    hr = d3d12_resource_create_placed(device, &nv12, &heap, 0, D3D12_RESOURCE_STATE_COMMON, NULL, 0, NULL, &res);
    CHECK(hr == E_INVALIDARG && res == NULL, "NV12 plane 1 DCC metadata refused (hr=%#x)", (unsigned)hr);

    /* 4. Plane count mismatch on bound image -> E_INVALIDARG! */
    reset_mock();
    g_mock.mutate_on_create_index = 1;
    g_mock.mutate_plane_count = 1;
    hr = d3d12_resource_create_placed(device, &nv12, &heap, 0, D3D12_RESOURCE_STATE_COMMON, NULL, 0, NULL, &res);
    CHECK(hr == E_INVALIDARG && res == NULL, "NV12 plane count mismatch refused (hr=%#x)", (unsigned)hr);

    /* 5. P010 and P016 also succeed on CPU-visible borrowed heap! */
    {
        const DXGI_FORMAT p0_fmts[] = {DXGI_FORMAT_P010, DXGI_FORMAT_P016};
        unsigned int i;
        for (i = 0; i < ARRAY_SIZE(p0_fmts); ++i)
        {
            D3D12_RESOURCE_DESC1 d = make_tex2d_desc(p0_fmts[i], 128, 96, 1, 1);
            reset_mock();
            hr = d3d12_resource_create_placed(device, &d, &heap, 0, D3D12_RESOURCE_STATE_COMMON, NULL, 0, NULL, &res);
            CHECK(hr == S_OK && res != NULL, "fmt %#x placed on CPU-visible borrowed heap succeeds (hr=%#x)",
                    p0_fmts[i], (unsigned)hr);
            if (res)
            {
                ID3D12Resource2_Release(&res->ID3D12Resource_iface);
                res = NULL;
            }
        }
    }
}

int main(void)
{
    struct d3d12_device *device = create_mock_device();
    test_query_image_planes(device);
    test_placed_cpu_visible_planar_check(device);
    destroy_mock_device(device);

    printf("batch18_planar_surface_test: %u checks, %u failures\n", checks, failures);
    return failures ? 1 : 0;
}
