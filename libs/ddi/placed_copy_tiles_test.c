/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: LGPL-2.1-or-later
 *
 * Offline host unit tests for BD-558 (CopyTiles & GetResourceTiling on non-reserved
 * Placed and Committed 64KB-swizzled 2D and 3D textures):
 * 1. Placed 2D 64KB_UNDEFINED_SWIZZLE texture: sparse.tilings/tiles populated,
 *    GetResourceTiling non-zero, CopyTiles both directions emits vkCmdCopyBufferToImage2 /
 *    vkCmdCopyImageToBuffer2, zero vkBindSparse calls.
 * 2. Placed 3D 64KB_UNDEFINED_SWIZZLE texture: standard 64KB 3D tile shapes (1B/2B/4B/8B/16B
 *    + BC1/BC7 2D & 3D), GetResourceTiling DepthInTiles, CopyTiles with 3D box coordinates.
 * 3. Committed 2D & 3D 64KB_UNDEFINED_SWIZZLE textures: sparse.tilings/tiles populated,
 *    GetResourceTiling and CopyTiles work cleanly.
 * 4. Reserved fallback (d3d12_resource_create_reserved_fallback): no double-init, clean destroy.
 * 5. Placed & Committed UNKNOWN layout textures: ZERO overhead (sparse.tilings == NULL).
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

#define MAX_RECORDED_COPIES 32

struct recorded_tile_copy
{
    bool to_buffer;
    VkDeviceSize buffer_offset;
    uint32_t buffer_row_length;
    uint32_t buffer_image_height;
    uint32_t mip_level;
    uint32_t base_array_layer;
    VkOffset3D image_offset;
    VkExtent3D image_extent;
};

static struct
{
    uint64_t next_handle;
    unsigned int bind_sparse_calls;
    unsigned int copy_b2i_calls;
    unsigned int copy_i2b_calls;
    unsigned int recorded_count;
    struct recorded_tile_copy recorded[MAX_RECORDED_COPIES];
} g_mock;

static void mock_reset_copies(void)
{
    g_mock.copy_b2i_calls = 0;
    g_mock.copy_i2b_calls = 0;
    g_mock.recorded_count = 0;
    memset(g_mock.recorded, 0, sizeof(g_mock.recorded));
}

static VkResult VKAPI_CALL mock_vkCreateCommandPool(VkDevice device,
        const VkCommandPoolCreateInfo *pCreateInfo, const VkAllocationCallbacks *pAllocator,
        VkCommandPool *pCommandPool)
{
    (void)device; (void)pCreateInfo; (void)pAllocator;
    *pCommandPool = (VkCommandPool)(uintptr_t)(g_mock.next_handle++);
    return VK_SUCCESS;
}

static void VKAPI_CALL mock_vkDestroyCommandPool(VkDevice device, VkCommandPool pool,
        const VkAllocationCallbacks *pAllocator)
{
    (void)device; (void)pool; (void)pAllocator;
}

static VkResult VKAPI_CALL mock_vkAllocateCommandBuffers(VkDevice device,
        const VkCommandBufferAllocateInfo *pAllocateInfo, VkCommandBuffer *pCommandBuffers)
{
    uint32_t i;
    (void)device;
    for (i = 0; i < pAllocateInfo->commandBufferCount; i++)
        pCommandBuffers[i] = (VkCommandBuffer)(uintptr_t)(g_mock.next_handle++);
    return VK_SUCCESS;
}

static void VKAPI_CALL mock_vkFreeCommandBuffers(VkDevice device, VkCommandPool pool,
        uint32_t count, const VkCommandBuffer *pCommandBuffers)
{
    (void)device; (void)pool; (void)count; (void)pCommandBuffers;
}

static VkResult VKAPI_CALL mock_vkBeginCommandBuffer(VkCommandBuffer cmd,
        const VkCommandBufferBeginInfo *pBeginInfo)
{
    (void)cmd; (void)pBeginInfo;
    return VK_SUCCESS;
}

static VkResult VKAPI_CALL mock_vkEndCommandBuffer(VkCommandBuffer cmd)
{
    (void)cmd;
    return VK_SUCCESS;
}

static VkResult VKAPI_CALL mock_vkCreateImage(VkDevice dev, const VkImageCreateInfo *pCreateInfo,
        const VkAllocationCallbacks *pAlloc, VkImage *pImage)
{
    (void)dev; (void)pCreateInfo; (void)pAlloc;
    *pImage = (VkImage)(uintptr_t)(g_mock.next_handle++);
    return VK_SUCCESS;
}

static void VKAPI_CALL mock_vkDestroyImage(VkDevice dev, VkImage image, const VkAllocationCallbacks *pAlloc)
{
    (void)dev; (void)image; (void)pAlloc;
}

static void VKAPI_CALL mock_vkGetImageMemoryRequirements(VkDevice dev, VkImage image, VkMemoryRequirements *reqs)
{
    (void)dev; (void)image;
    reqs->size = 0x100000ull; /* 1 MB */
    reqs->alignment = 0x10000ull; /* 64 KB */
    reqs->memoryTypeBits = 0x1u;
}

static void VKAPI_CALL mock_vkGetImageMemoryRequirements2(VkDevice dev,
        const VkImageMemoryRequirementsInfo2 *pInfo, VkMemoryRequirements2 *pReqs)
{
    mock_vkGetImageMemoryRequirements(dev, pInfo->image, &pReqs->memoryRequirements);
    if (pReqs->pNext)
    {
        VkMemoryDedicatedRequirements *ded = (VkMemoryDedicatedRequirements *)pReqs->pNext;
        if (ded->sType == VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS)
        {
            ded->prefersDedicatedAllocation = VK_TRUE;
            ded->requiresDedicatedAllocation = VK_TRUE;
        }
    }
}

static VkResult VKAPI_CALL mock_vkAllocateMemory(VkDevice dev, const VkMemoryAllocateInfo *pInfo,
        const VkAllocationCallbacks *pAlloc, VkDeviceMemory *pMem)
{
    (void)dev; (void)pInfo; (void)pAlloc;
    *pMem = (VkDeviceMemory)(uintptr_t)(g_mock.next_handle++);
    return VK_SUCCESS;
}

static void VKAPI_CALL mock_vkFreeMemory(VkDevice dev, VkDeviceMemory mem, const VkAllocationCallbacks *pAlloc)
{
    (void)dev; (void)mem; (void)pAlloc;
}

static VkResult VKAPI_CALL mock_vkBindImageMemory2(VkDevice dev, uint32_t count, const VkBindImageMemoryInfo *infos)
{
    (void)dev; (void)count; (void)infos;
    return VK_SUCCESS;
}

static VkResult VKAPI_CALL mock_vkQueueBindSparse(VkQueue queue, uint32_t count,
        const VkBindSparseInfo *pBindInfo, VkFence fence)
{
    (void)queue; (void)count; (void)pBindInfo; (void)fence;
    g_mock.bind_sparse_calls++;
    return VK_SUCCESS;
}

static void VKAPI_CALL mock_vkGetPhysicalDeviceFormatProperties(VkPhysicalDevice phys, VkFormat format,
        VkFormatProperties *props)
{
    (void)phys; (void)format;
    memset(props, 0, sizeof(*props));
    props->optimalTilingFeatures = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
            VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
            VK_FORMAT_FEATURE_TRANSFER_DST_BIT |
            VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT |
            VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT;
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
    (void)phys; (void)info;
    memset(&props2->imageFormatProperties, 0, sizeof(props2->imageFormatProperties));
    props2->imageFormatProperties.maxExtent.width = 16384;
    props2->imageFormatProperties.maxExtent.height = 16384;
    props2->imageFormatProperties.maxExtent.depth = 2048;
    props2->imageFormatProperties.maxMipLevels = 15;
    props2->imageFormatProperties.maxArrayLayers = 2048;
    props2->imageFormatProperties.sampleCounts = VK_SAMPLE_COUNT_1_BIT;
    props2->imageFormatProperties.maxResourceSize = 1ull << 32;
    return VK_SUCCESS;
}

static void VKAPI_CALL mock_vkCmdPipelineBarrier2(VkCommandBuffer cmd, const VkDependencyInfo *pDep)
{
    (void)cmd; (void)pDep;
}

static void VKAPI_CALL mock_vkCmdCopyBufferToImage2(VkCommandBuffer cmd, const VkCopyBufferToImageInfo2 *pInfo)
{
    uint32_t i;
    (void)cmd;
    g_mock.copy_b2i_calls++;
    for (i = 0; i < pInfo->regionCount && g_mock.recorded_count < MAX_RECORDED_COPIES; i++)
    {
        struct recorded_tile_copy *rec = &g_mock.recorded[g_mock.recorded_count++];
        const VkBufferImageCopy2 *r = &pInfo->pRegions[i];
        rec->to_buffer = false;
        rec->buffer_offset = r->bufferOffset;
        rec->buffer_row_length = r->bufferRowLength;
        rec->buffer_image_height = r->bufferImageHeight;
        rec->mip_level = r->imageSubresource.mipLevel;
        rec->base_array_layer = r->imageSubresource.baseArrayLayer;
        rec->image_offset = r->imageOffset;
        rec->image_extent = r->imageExtent;
    }
}

static void VKAPI_CALL mock_vkCmdCopyImageToBuffer2(VkCommandBuffer cmd, const VkCopyImageToBufferInfo2 *pInfo)
{
    uint32_t i;
    (void)cmd;
    g_mock.copy_i2b_calls++;
    for (i = 0; i < pInfo->regionCount && g_mock.recorded_count < MAX_RECORDED_COPIES; i++)
    {
        struct recorded_tile_copy *rec = &g_mock.recorded[g_mock.recorded_count++];
        const VkBufferImageCopy2 *r = &pInfo->pRegions[i];
        rec->to_buffer = true;
        rec->buffer_offset = r->bufferOffset;
        rec->buffer_row_length = r->bufferRowLength;
        rec->buffer_image_height = r->bufferImageHeight;
        rec->mip_level = r->imageSubresource.mipLevel;
        rec->base_array_layer = r->imageSubresource.baseArrayLayer;
        rec->image_offset = r->imageOffset;
        rec->image_extent = r->imageExtent;
    }
}

static struct vkd3d_instance g_mock_instance;
static struct vkd3d_queue_family_info g_direct_qf;

static struct d3d12_device *create_mock_device(void)
{
    extern CONST_VTBL struct ID3D12Device15Vtbl d3d12_device_vtbl_default;
    struct d3d12_device *device = calloc(1, sizeof(*device));

    memset(&g_mock, 0, sizeof(g_mock));
    g_mock.next_handle = 0x9000u;

    memset(&g_mock_instance, 0, sizeof(g_mock_instance));
    g_mock_instance.vk_procs.vkGetPhysicalDeviceFormatProperties = mock_vkGetPhysicalDeviceFormatProperties;
    g_mock_instance.vk_procs.vkGetPhysicalDeviceFormatProperties2 = mock_vkGetPhysicalDeviceFormatProperties2;

    device->ID3D12Device_iface.lpVtbl = &d3d12_device_vtbl_default;
    device->refcount = 1;
    device->vkd3d_instance = &g_mock_instance;
    device->vk_physical_device = (VkPhysicalDevice)(uintptr_t)0x2222u;
    device->vk_device = (VkDevice)(uintptr_t)0x1111u;

    device->device_info.properties2.properties.limits.maxImageDimension1D = 16384;
    device->device_info.properties2.properties.limits.maxImageDimension2D = 16384;
    device->device_info.properties2.properties.limits.maxImageDimension3D = 2048;
    device->device_info.properties2.properties.limits.maxImageArrayLayers = 2048;
    device->device_info.properties2.properties.limits.maxFramebufferWidth = 16384;
    device->device_info.properties2.properties.limits.maxFramebufferHeight = 16384;
    device->device_info.properties2.properties.limits.maxFramebufferLayers = 2048;
    device->device_info.properties2.properties.limits.bufferImageGranularity = 0x10000ull;
    device->vk_info.device_limits = device->device_info.properties2.properties.limits;

    device->memory_properties.memoryHeapCount = 1;
    device->memory_properties.memoryHeaps[0].size = 1ull << 30;
    device->memory_properties.memoryHeaps[0].flags = VK_MEMORY_HEAP_DEVICE_LOCAL_BIT;
    device->memory_properties.memoryTypeCount = 1;
    device->memory_properties.memoryTypes[0].heapIndex = 0;
    device->memory_properties.memoryTypes[0].propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;

    memset(&g_direct_qf, 0, sizeof(g_direct_qf));
    g_direct_qf.vk_family_index = 0;
    g_direct_qf.vk_queue_flags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
    device->queue_families[VKD3D_QUEUE_FAMILY_GRAPHICS] = &g_direct_qf;

    device->vk_procs.vkCreateCommandPool = mock_vkCreateCommandPool;
    device->vk_procs.vkDestroyCommandPool = mock_vkDestroyCommandPool;
    device->vk_procs.vkAllocateCommandBuffers = mock_vkAllocateCommandBuffers;
    device->vk_procs.vkFreeCommandBuffers = mock_vkFreeCommandBuffers;
    device->vk_procs.vkBeginCommandBuffer = mock_vkBeginCommandBuffer;
    device->vk_procs.vkEndCommandBuffer = mock_vkEndCommandBuffer;
    device->vk_procs.vkCreateImage = mock_vkCreateImage;
    device->vk_procs.vkDestroyImage = mock_vkDestroyImage;
    device->vk_procs.vkGetImageMemoryRequirements = mock_vkGetImageMemoryRequirements;
    device->vk_procs.vkGetImageMemoryRequirements2 = mock_vkGetImageMemoryRequirements2;
    device->vk_procs.vkAllocateMemory = mock_vkAllocateMemory;
    device->vk_procs.vkFreeMemory = mock_vkFreeMemory;
    device->vk_procs.vkBindImageMemory2 = mock_vkBindImageMemory2;
    device->vk_procs.vkQueueBindSparse = mock_vkQueueBindSparse;
    device->vk_procs.vkGetPhysicalDeviceFormatProperties = mock_vkGetPhysicalDeviceFormatProperties;
    device->vk_procs.vkGetPhysicalDeviceFormatProperties2 = mock_vkGetPhysicalDeviceFormatProperties2;
    device->vk_procs.vkGetPhysicalDeviceImageFormatProperties2 = mock_vkGetPhysicalDeviceImageFormatProperties2;
    device->vk_procs.vkCmdPipelineBarrier2 = mock_vkCmdPipelineBarrier2;
    device->vk_procs.vkCmdCopyBufferToImage2 = mock_vkCmdCopyBufferToImage2;
    device->vk_procs.vkCmdCopyImageToBuffer2 = mock_vkCmdCopyImageToBuffer2;

    pthread_mutex_init(&device->mutex, NULL);
    pthread_mutex_init(&device->global_submission_mutex, NULL);
    vkd3d_private_store_init(&device->private_store);
    CHECK(SUCCEEDED(vkd3d_memory_allocator_init(&device->memory_allocator, device)),
            "vkd3d_memory_allocator_init");
    CHECK(SUCCEEDED(vkd3d_init_format_info(device)), "vkd3d_init_format_info");

    return device;
}

static void destroy_mock_device(struct d3d12_device *device)
{
    vkd3d_cleanup_format_info(device);
    vkd3d_memory_allocator_cleanup(&device->memory_allocator, device);
    vkd3d_private_store_destroy(&device->private_store);
    pthread_mutex_destroy(&device->global_submission_mutex);
    pthread_mutex_destroy(&device->mutex);
    free(device);
}

static void init_mock_heap(struct d3d12_heap *heap, struct d3d12_device *device)
{
    memset(heap, 0, sizeof(*heap));
    heap->refcount = 100;
    heap->internal_refcount = 100;
    heap->device = device;
    heap->desc.SizeInBytes = 64ull * 1024ull * 1024ull;
    heap->desc.Alignment = D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT;
    heap->desc.Properties.Type = D3D12_HEAP_TYPE_DEFAULT;
    heap->desc.Flags = D3D12_HEAP_FLAG_ALLOW_ALL_BUFFERS_AND_TEXTURES;
    heap->allocation.device_allocation.vk_memory = (VkDeviceMemory)(uintptr_t)0x7777u;
    heap->allocation.device_allocation.vk_memory_type = 0;
    heap->allocation.resource.size = heap->desc.SizeInBytes;
}

static void init_mock_linear_buffer(struct d3d12_resource *buf)
{
    extern CONST_VTBL struct ID3D12Resource2Vtbl d3d12_resource_vtbl;

    memset(buf, 0, sizeof(*buf));
    buf->ID3D12Resource_iface.lpVtbl = &d3d12_resource_vtbl;
    buf->desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    buf->desc.Width = 16ull * 1024ull * 1024ull;
    buf->desc.Height = 1;
    buf->desc.DepthOrArraySize = 1;
    buf->desc.MipLevels = 1;
    buf->res.vk_buffer = (VkBuffer)(uintptr_t)0x6666u;
    buf->mem.offset = 0x1000u;
}

static D3D12_RESOURCE_DESC1 make_tex2d_desc(DXGI_FORMAT fmt, UINT64 w, UINT h, UINT16 layers, UINT16 mips,
        D3D12_TEXTURE_LAYOUT layout)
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
    d.Layout = layout;
    return d;
}

static D3D12_RESOURCE_DESC1 make_tex3d_desc(DXGI_FORMAT fmt, UINT64 w, UINT h, UINT16 depth, UINT16 mips,
        D3D12_TEXTURE_LAYOUT layout)
{
    D3D12_RESOURCE_DESC1 d;
    memset(&d, 0, sizeof(d));
    d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    d.Width = w;
    d.Height = h;
    d.DepthOrArraySize = depth;
    d.MipLevels = mips;
    d.Format = fmt;
    d.SampleDesc.Count = 1;
    d.Layout = layout;
    return d;
}

static void test_placed_2d_and_3d_copy_tiles(struct d3d12_device *device, struct d3d12_heap *heap,
        struct d3d12_command_list *list, struct d3d12_resource *linear_buf)
{
    ID3D12Device *dev_iface = (ID3D12Device *)&device->ID3D12Device_iface;
    D3D12_RESOURCE_DESC1 desc;
    struct d3d12_resource *tex2d = NULL, *tex3d = NULL, *unknown_tex = NULL;
    UINT tile_count = 0, tiling_count = 4;
    D3D12_PACKED_MIP_INFO packed;
    D3D12_TILE_SHAPE shape;
    D3D12_SUBRESOURCE_TILING tilings[4];
    D3D12_TILED_RESOURCE_COORDINATE coord;
    D3D12_TILE_REGION_SIZE region;
    HRESULT hr;

    /* 1. Placed 2D 64KB_UNDEFINED_SWIZZLE (256x256, 2 mips, R8G8B8A8_UNORM -> 128x128x1 tiles). */
    desc = make_tex2d_desc(DXGI_FORMAT_R8G8B8A8_UNORM, 256, 256, 1, 2,
            D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE);
    hr = d3d12_resource_create_placed(device, &desc, heap, 0, D3D12_RESOURCE_STATE_COPY_DEST,
            NULL, 0, NULL, &tex2d);
    CHECK(SUCCEEDED(hr) && tex2d != NULL, "Placed 2D 64KB create failed: %08lx", (unsigned long)hr);
    CHECK(g_mock.bind_sparse_calls == 0, "Placed 2D 64KB must not invoke vkBindSparse");

    if (tex2d)
    {
        CHECK(!(tex2d->flags & VKD3D_RESOURCE_RESERVED), "Placed 2D must not have VKD3D_RESOURCE_RESERVED");
        CHECK(tex2d->sparse.tilings != NULL && tex2d->sparse.tiles != NULL,
                "Placed 2D 64KB must populate sparse.tilings and sparse.tiles");

        memset(&packed, 0, sizeof(packed));
        memset(&shape, 0, sizeof(shape));
        memset(tilings, 0, sizeof(tilings));
        tile_count = 0;
        tiling_count = 4;
        ID3D12Device_GetResourceTiling(dev_iface, (ID3D12Resource *)&tex2d->ID3D12Resource_iface,
                &tile_count, &packed, &shape, &tiling_count, 0, tilings);

        CHECK(tile_count == 5, "Placed 2D 256x256 2-mip tile_count expected 5, got %u", tile_count);
        CHECK(shape.WidthInTexels == 128 && shape.HeightInTexels == 128 && shape.DepthInTexels == 1,
                "Placed 2D 4B tile_shape expected 128x128x1, got %ux%ux%u",
                shape.WidthInTexels, shape.HeightInTexels, shape.DepthInTexels);
        CHECK(packed.NumStandardMips == 2 && packed.NumPackedMips == 0,
                "Placed 2D packed mips expected 2/0, got %u/%u", packed.NumStandardMips, packed.NumPackedMips);
        CHECK(tiling_count == 2 &&
                tilings[0].WidthInTiles == 2 && tilings[0].HeightInTiles == 2 && tilings[0].DepthInTiles == 1 &&
                tilings[0].StartTileIndexInOverallResource == 0 &&
                tilings[1].WidthInTiles == 1 && tilings[1].HeightInTiles == 1 && tilings[1].DepthInTiles == 1 &&
                tilings[1].StartTileIndexInOverallResource == 4,
                "Placed 2D subresource tilings mismatch (count=%u, mip0=%ux%ux%u@%u, mip1=%ux%ux%u@%u)",
                tiling_count,
                tilings[0].WidthInTiles, tilings[0].HeightInTiles, tilings[0].DepthInTiles,
                tilings[0].StartTileIndexInOverallResource,
                tilings[1].WidthInTiles, tilings[1].HeightInTiles, tilings[1].DepthInTiles,
                tilings[1].StartTileIndexInOverallResource);

        /* CopyTiles: LINEAR_BUFFER_TO_SWIZZLED_TILED_RESOURCE (4 tiles of mip 0). */
        memset(&coord, 0, sizeof(coord));
        memset(&region, 0, sizeof(region));
        region.NumTiles = 4;
        region.UseBox = TRUE;
        region.Width = 2;
        region.Height = 2;
        region.Depth = 1;

        mock_reset_copies();
        ID3D12GraphicsCommandList10_CopyTiles(&list->ID3D12GraphicsCommandList_iface,
                (ID3D12Resource *)&tex2d->ID3D12Resource_iface, &coord, &region,
                (ID3D12Resource *)&linear_buf->ID3D12Resource_iface, 0x2000u,
                D3D12_TILE_COPY_FLAG_LINEAR_BUFFER_TO_SWIZZLED_TILED_RESOURCE);
        CHECK(g_mock.copy_b2i_calls == 4 && g_mock.copy_i2b_calls == 0 && g_mock.recorded_count == 4,
                "Placed 2D CopyTiles B2I expected 4 copies, got b2i=%u i2b=%u",
                g_mock.copy_b2i_calls, g_mock.copy_i2b_calls);
        if (g_mock.recorded_count == 4)
        {
            CHECK(g_mock.recorded[0].buffer_offset == 0x3000u &&
                    g_mock.recorded[0].buffer_row_length == 128 &&
                    g_mock.recorded[0].buffer_image_height == 128 &&
                    g_mock.recorded[0].image_offset.x == 0 && g_mock.recorded[0].image_offset.y == 0 &&
                    g_mock.recorded[0].image_extent.width == 128 && g_mock.recorded[0].image_extent.height == 128,
                    "Placed 2D CopyTiles tile 0 geometry mismatch");
            CHECK(g_mock.recorded[3].buffer_offset == 0x3000u + 3u * VKD3D_TILE_SIZE &&
                    g_mock.recorded[3].image_offset.x == 128 && g_mock.recorded[3].image_offset.y == 128,
                    "Placed 2D CopyTiles tile 3 geometry mismatch");
        }

        /* Reverse direction: SWIZZLED_TILED_RESOURCE_TO_LINEAR_BUFFER. */
        mock_reset_copies();
        ID3D12GraphicsCommandList10_CopyTiles(&list->ID3D12GraphicsCommandList_iface,
                (ID3D12Resource *)&tex2d->ID3D12Resource_iface, &coord, &region,
                (ID3D12Resource *)&linear_buf->ID3D12Resource_iface, 0,
                D3D12_TILE_COPY_FLAG_SWIZZLED_TILED_RESOURCE_TO_LINEAR_BUFFER);
        CHECK(g_mock.copy_i2b_calls == 4 && g_mock.copy_b2i_calls == 0,
                "Placed 2D CopyTiles I2B expected 4 copies, got i2b=%u b2i=%u",
                g_mock.copy_i2b_calls, g_mock.copy_b2i_calls);

        ID3D12Resource_Release((ID3D12Resource *)&tex2d->ID3D12Resource_iface);
    }

    /* 2. Placed 3D 64KB_UNDEFINED_SWIZZLE (64x64x32, 2 mips, R8G8B8A8_UNORM -> 32x32x16 tiles). */
    desc = make_tex3d_desc(DXGI_FORMAT_R8G8B8A8_UNORM, 64, 64, 32, 2,
            D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE);
    hr = d3d12_resource_create_placed(device, &desc, heap, 0, D3D12_RESOURCE_STATE_COPY_DEST,
            NULL, 0, NULL, &tex3d);
    CHECK(SUCCEEDED(hr) && tex3d != NULL, "Placed 3D 64KB create failed: %08lx", (unsigned long)hr);

    if (tex3d)
    {
        memset(&packed, 0, sizeof(packed));
        memset(&shape, 0, sizeof(shape));
        memset(tilings, 0, sizeof(tilings));
        tile_count = 0;
        tiling_count = 4;
        ID3D12Device_GetResourceTiling(dev_iface, (ID3D12Resource *)&tex3d->ID3D12Resource_iface,
                &tile_count, &packed, &shape, &tiling_count, 0, tilings);

        CHECK(tile_count == 9, "Placed 3D 64x64x32 2-mip tile_count expected 9, got %u", tile_count);
        CHECK(shape.WidthInTexels == 32 && shape.HeightInTexels == 32 && shape.DepthInTexels == 16,
                "Placed 3D 4B tile_shape expected 32x32x16, got %ux%ux%u",
                shape.WidthInTexels, shape.HeightInTexels, shape.DepthInTexels);
        CHECK(tiling_count == 2 &&
                tilings[0].WidthInTiles == 2 && tilings[0].HeightInTiles == 2 && tilings[0].DepthInTiles == 2 &&
                tilings[0].StartTileIndexInOverallResource == 0 &&
                tilings[1].WidthInTiles == 1 && tilings[1].HeightInTiles == 1 && tilings[1].DepthInTiles == 1 &&
                tilings[1].StartTileIndexInOverallResource == 8,
                "Placed 3D subresource tilings mismatch");

        /* CopyTiles 3D box: 2x1x2 = 4 tiles spanning Z=0 and Z=1. */
        memset(&coord, 0, sizeof(coord));
        coord.Y = 1;
        memset(&region, 0, sizeof(region));
        region.NumTiles = 4;
        region.UseBox = TRUE;
        region.Width = 2;
        region.Height = 1;
        region.Depth = 2;

        mock_reset_copies();
        ID3D12GraphicsCommandList10_CopyTiles(&list->ID3D12GraphicsCommandList_iface,
                (ID3D12Resource *)&tex3d->ID3D12Resource_iface, &coord, &region,
                (ID3D12Resource *)&linear_buf->ID3D12Resource_iface, 0,
                D3D12_TILE_COPY_FLAG_LINEAR_BUFFER_TO_SWIZZLED_TILED_RESOURCE);
        CHECK(g_mock.copy_b2i_calls == 4 && g_mock.recorded_count == 4,
                "Placed 3D CopyTiles B2I expected 4 copies, got %u", g_mock.copy_b2i_calls);
        if (g_mock.recorded_count == 4)
        {
            CHECK(g_mock.recorded[0].image_offset.x == 0 && g_mock.recorded[0].image_offset.y == 32 &&
                    g_mock.recorded[0].image_offset.z == 0 &&
                    g_mock.recorded[0].image_extent.width == 32 && g_mock.recorded[0].image_extent.height == 32 &&
                    g_mock.recorded[0].image_extent.depth == 16,
                    "Placed 3D CopyTiles tile 0 mismatch");
            CHECK(g_mock.recorded[3].image_offset.x == 32 && g_mock.recorded[3].image_offset.y == 32 &&
                    g_mock.recorded[3].image_offset.z == 16 &&
                    g_mock.recorded[3].image_extent.depth == 16,
                    "Placed 3D CopyTiles tile 3 (Z=1) mismatch");
        }

        mock_reset_copies();
        ID3D12GraphicsCommandList10_CopyTiles(&list->ID3D12GraphicsCommandList_iface,
                (ID3D12Resource *)&tex3d->ID3D12Resource_iface, &coord, &region,
                (ID3D12Resource *)&linear_buf->ID3D12Resource_iface, 0,
                D3D12_TILE_COPY_FLAG_SWIZZLED_TILED_RESOURCE_TO_LINEAR_BUFFER);
        CHECK(g_mock.copy_i2b_calls == 4, "Placed 3D CopyTiles I2B expected 4 copies, got %u", g_mock.copy_i2b_calls);

        ID3D12Resource_Release((ID3D12Resource *)&tex3d->ID3D12Resource_iface);
    }

    /* 3. Placed UNKNOWN layout texture: ZERO overhead (sparse.tilings == NULL). */
    desc = make_tex2d_desc(DXGI_FORMAT_R8G8B8A8_UNORM, 256, 256, 1, 1, D3D12_TEXTURE_LAYOUT_UNKNOWN);
    hr = d3d12_resource_create_placed(device, &desc, heap, 0, D3D12_RESOURCE_STATE_COMMON,
            NULL, 0, NULL, &unknown_tex);
    CHECK(SUCCEEDED(hr) && unknown_tex != NULL, "Placed UNKNOWN texture create failed: %08lx", (unsigned long)hr);
    if (unknown_tex)
    {
        tile_count = 99;
        tiling_count = 1;
        ID3D12Device_GetResourceTiling(dev_iface, (ID3D12Resource *)&unknown_tex->ID3D12Resource_iface,
                &tile_count, NULL, NULL, &tiling_count, 0, tilings);
        CHECK(unknown_tex->sparse.tilings == NULL && unknown_tex->sparse.tiles == NULL &&
                unknown_tex->sparse.tile_count == 0 && tile_count == 0 && tiling_count == 0,
                "Placed UNKNOWN texture must have zero tiling overhead");
        ID3D12Resource_Release((ID3D12Resource *)&unknown_tex->ID3D12Resource_iface);
    }
}

static void test_standard_64kb_tile_shapes(struct d3d12_device *device, struct d3d12_heap *heap)
{
    static const struct
    {
        DXGI_FORMAT fmt;
        bool is_3d;
        UINT w, h, d;
        const char *name;
    } cases[] =
    {
        /* Standard 3D 64KB tile shapes (1B, 2B, 4B, 8B, 16B). */
        { DXGI_FORMAT_R8_UNORM,            true,  64,  32, 32, "3D 1B R8" },
        { DXGI_FORMAT_R16_UINT,            true,  32,  32, 32, "3D 2B R16" },
        { DXGI_FORMAT_R8G8B8A8_UNORM,      true,  32,  32, 16, "3D 4B RGBA8" },
        { DXGI_FORMAT_R16G16B16A16_FLOAT,  true,  32,  16, 16, "3D 8B RGBA16F" },
        { DXGI_FORMAT_R32G32B32A32_FLOAT,  true,  16,  16, 16, "3D 16B RGBA32F" },
        /* Block-compressed 2D & 3D 64KB tile shapes (BC1 = 8B/4x4, BC7 = 16B/4x4). */
        { DXGI_FORMAT_BC1_UNORM,           false, 512, 256, 1, "2D BC1" },
        { DXGI_FORMAT_BC7_UNORM,           false, 256, 256, 1, "2D BC7" },
        { DXGI_FORMAT_BC1_UNORM,           true,  128, 64, 16, "3D BC1" },
        { DXGI_FORMAT_BC7_UNORM,           true,  64,  64, 16, "3D BC7" },
    };
    ID3D12Device *dev_iface = (ID3D12Device *)&device->ID3D12Device_iface;
    unsigned int i;

    for (i = 0; i < ARRAY_SIZE(cases); i++)
    {
        D3D12_RESOURCE_DESC1 desc = cases[i].is_3d
                ? make_tex3d_desc(cases[i].fmt, cases[i].w, cases[i].h, (UINT16)cases[i].d, 1,
                        D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE)
                : make_tex2d_desc(cases[i].fmt, cases[i].w, cases[i].h, 1, 1,
                        D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE);
        struct d3d12_resource *tex = NULL;
        D3D12_TILE_SHAPE shape;
        UINT tile_count = 0;
        HRESULT hr;

        hr = d3d12_resource_create_placed(device, &desc, heap, 0, D3D12_RESOURCE_STATE_COMMON,
                NULL, 0, NULL, &tex);
        CHECK(SUCCEEDED(hr) && tex != NULL, "%s: create_placed failed: %08lx", cases[i].name, (unsigned long)hr);
        if (tex)
        {
            memset(&shape, 0, sizeof(shape));
            ID3D12Device_GetResourceTiling(dev_iface, (ID3D12Resource *)&tex->ID3D12Resource_iface,
                    &tile_count, NULL, &shape, NULL, 0, NULL);
            CHECK(tile_count == 1 && shape.WidthInTexels == cases[i].w &&
                    shape.HeightInTexels == cases[i].h && shape.DepthInTexels == cases[i].d,
                    "%s: expected 1 tile of %ux%ux%u, got count=%u shape=%ux%ux%u",
                    cases[i].name, cases[i].w, cases[i].h, cases[i].d,
                    tile_count, shape.WidthInTexels, shape.HeightInTexels, shape.DepthInTexels);
            ID3D12Resource_Release((ID3D12Resource *)&tex->ID3D12Resource_iface);
        }
    }
}

static void test_committed_and_reserved_fallback(struct d3d12_device *device,
        struct d3d12_command_list *list, struct d3d12_resource *linear_buf)
{
    ID3D12Device *dev_iface = (ID3D12Device *)&device->ID3D12Device_iface;
    D3D12_HEAP_PROPERTIES heap_props;
    D3D12_RESOURCE_DESC1 desc;
    struct d3d12_resource *comm_2d = NULL, *comm_3d = NULL, *comm_unknown = NULL, *fallback_res = NULL;
    D3D12_TILE_SHAPE shape;
    UINT tile_count = 0;
    D3D12_TILED_RESOURCE_COORDINATE coord;
    D3D12_TILE_REGION_SIZE region;
    HRESULT hr;

    memset(&heap_props, 0, sizeof(heap_props));
    heap_props.Type = D3D12_HEAP_TYPE_DEFAULT;

    /* 1. Committed 2D 64KB_UNDEFINED_SWIZZLE. */
    desc = make_tex2d_desc(DXGI_FORMAT_R8G8B8A8_UNORM, 256, 128, 1, 1,
            D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE);
    hr = d3d12_resource_create_committed(device, &desc, &heap_props, D3D12_HEAP_FLAG_CREATE_NOT_ZEROED,
            D3D12_RESOURCE_STATE_COPY_DEST, NULL, 0, NULL, NULL, &comm_2d);
    CHECK(SUCCEEDED(hr) && comm_2d != NULL, "Committed 2D 64KB create failed: %08lx", (unsigned long)hr);
    if (comm_2d)
    {
        memset(&shape, 0, sizeof(shape));
        ID3D12Device_GetResourceTiling(dev_iface, (ID3D12Resource *)&comm_2d->ID3D12Resource_iface,
                &tile_count, NULL, &shape, NULL, 0, NULL);
        CHECK(tile_count == 2 && shape.WidthInTexels == 128 && shape.HeightInTexels == 128 && shape.DepthInTexels == 1,
                "Committed 2D 64KB tiling mismatch (count=%u, shape=%ux%ux%u)",
                tile_count, shape.WidthInTexels, shape.HeightInTexels, shape.DepthInTexels);

        memset(&coord, 0, sizeof(coord));
        memset(&region, 0, sizeof(region));
        region.NumTiles = 2;
        mock_reset_copies();
        ID3D12GraphicsCommandList10_CopyTiles(&list->ID3D12GraphicsCommandList_iface,
                (ID3D12Resource *)&comm_2d->ID3D12Resource_iface, &coord, &region,
                (ID3D12Resource *)&linear_buf->ID3D12Resource_iface, 0,
                D3D12_TILE_COPY_FLAG_LINEAR_BUFFER_TO_SWIZZLED_TILED_RESOURCE);
        CHECK(g_mock.copy_b2i_calls == 2, "Committed 2D CopyTiles expected 2 copies, got %u", g_mock.copy_b2i_calls);
        ID3D12Resource_Release((ID3D12Resource *)&comm_2d->ID3D12Resource_iface);
    }

    /* 2. Committed 3D 64KB_UNDEFINED_SWIZZLE. */
    desc = make_tex3d_desc(DXGI_FORMAT_R16_UINT, 64, 32, 32, 1,
            D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE);
    hr = d3d12_resource_create_committed(device, &desc, &heap_props, D3D12_HEAP_FLAG_CREATE_NOT_ZEROED,
            D3D12_RESOURCE_STATE_COPY_DEST, NULL, 0, NULL, NULL, &comm_3d);
    CHECK(SUCCEEDED(hr) && comm_3d != NULL, "Committed 3D 64KB create failed: %08lx", (unsigned long)hr);
    if (comm_3d)
    {
        memset(&shape, 0, sizeof(shape));
        ID3D12Device_GetResourceTiling(dev_iface, (ID3D12Resource *)&comm_3d->ID3D12Resource_iface,
                &tile_count, NULL, &shape, NULL, 0, NULL);
        CHECK(tile_count == 2 && shape.WidthInTexels == 32 && shape.HeightInTexels == 32 && shape.DepthInTexels == 32,
                "Committed 3D 64KB tiling mismatch (count=%u, shape=%ux%ux%u)",
                tile_count, shape.WidthInTexels, shape.HeightInTexels, shape.DepthInTexels);
        ID3D12Resource_Release((ID3D12Resource *)&comm_3d->ID3D12Resource_iface);
    }

    /* 3. Committed UNKNOWN layout texture: ZERO overhead. */
    desc = make_tex2d_desc(DXGI_FORMAT_R8G8B8A8_UNORM, 128, 128, 1, 1, D3D12_TEXTURE_LAYOUT_UNKNOWN);
    hr = d3d12_resource_create_committed(device, &desc, &heap_props, D3D12_HEAP_FLAG_CREATE_NOT_ZEROED,
            D3D12_RESOURCE_STATE_COMMON, NULL, 0, NULL, NULL, &comm_unknown);
    CHECK(SUCCEEDED(hr) && comm_unknown != NULL, "Committed UNKNOWN create failed: %08lx", (unsigned long)hr);
    if (comm_unknown)
    {
        CHECK(comm_unknown->sparse.tilings == NULL && comm_unknown->sparse.tiles == NULL &&
                comm_unknown->sparse.tile_count == 0,
                "Committed UNKNOWN texture must have zero tiling overhead");
        ID3D12Resource_Release((ID3D12Resource *)&comm_unknown->ID3D12Resource_iface);
    }

    /* 4. Reserved fallback (supported_sparse_sample_counts == 0 -> d3d12_resource_create_reserved_fallback):
     * must not double-init sparse.tilings and must destroy cleanly. */
    desc = make_tex2d_desc(DXGI_FORMAT_R8G8B8A8_UNORM, 256, 256, 1, 1,
            D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE);
    hr = d3d12_resource_create_reserved(device, &desc, D3D12_RESOURCE_STATE_COMMON,
            NULL, 0, NULL, &fallback_res);
    CHECK(SUCCEEDED(hr) && fallback_res != NULL, "Reserved fallback create failed: %08lx", (unsigned long)hr);
    if (fallback_res)
    {
        CHECK(!(fallback_res->flags & VKD3D_RESOURCE_RESERVED) &&
                fallback_res->sparse.tilings != NULL && fallback_res->sparse.tiles != NULL &&
                fallback_res->sparse.tile_count == 4,
                "Reserved fallback must produce valid non-reserved tiling (count=%u)",
                fallback_res->sparse.tile_count);
        ID3D12Resource_Release((ID3D12Resource *)&fallback_res->ID3D12Resource_iface);
    }

    CHECK(g_mock.bind_sparse_calls == 0, "Zero vkBindSparse calls expected across all non-reserved tests");
}

int main(void)
{
    struct d3d12_device *device;
    struct d3d12_heap heap;
    struct d3d12_resource linear_buf;
    struct d3d12_command_allocator *alloc = NULL;
    struct d3d12_command_list *list = NULL;
    HRESULT hr;

    device = create_mock_device();
    init_mock_heap(&heap, device);
    init_mock_linear_buffer(&linear_buf);

    hr = d3d12_command_allocator_create(device, D3D12_COMMAND_LIST_TYPE_DIRECT, 0, &alloc);
    CHECK(SUCCEEDED(hr) && alloc != NULL, "allocator create failed");
    hr = d3d12_command_list_create(device, 0, D3D12_COMMAND_LIST_TYPE_DIRECT, &list);
    CHECK(SUCCEEDED(hr) && list != NULL, "list create failed");
    hr = ID3D12GraphicsCommandList10_Reset(&list->ID3D12GraphicsCommandList_iface,
            &alloc->ID3D12CommandAllocator_iface, NULL);
    CHECK(SUCCEEDED(hr), "list reset failed");

    test_placed_2d_and_3d_copy_tiles(device, &heap, list, &linear_buf);
    test_standard_64kb_tile_shapes(device, &heap);
    test_committed_and_reserved_fallback(device, list, &linear_buf);

    ID3D12GraphicsCommandList10_Release(&list->ID3D12GraphicsCommandList_iface);
    ID3D12CommandAllocator_Release(&alloc->ID3D12CommandAllocator_iface);
    destroy_mock_device(device);

    printf("placed_copy_tiles_test: %u checks, %u failures\n", checks, failures);
    return failures ? 1 : 0;
}
