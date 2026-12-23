/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: LGPL-2.1-or-later
 *
 * Offline host unit tests for 4a5f233e (D3D12 Resource Serialization):
 * Deferred clear flushing and post-flush synchronization across:
 * 1. CopyResource (color RTV & depth DSV) post-flush memory barrier and O(1) no-clear fast path
 * 2. CopyTextureRegion post-flush memory barrier with VKD3D_RENDERING_ACTIVE guard
 * 3. CopyTiles post-flush memory barrier before vkCmdCopyImageToBuffer2
 * 4. ResolveSubresource and ResolveSubresourceRegion (DECOMPRESS) flush + barrier + RP guard
 * 5. ResourceBarrier early-return guards (trivial_copy_resource, defer_read_barriers) and
 *    srcStage/srcAccess augmentation on TRANSITION, UAV (including UAV(NULL)), and BEGIN_ONLY
 * 6. Enhanced Barrier (TEXTURE normal & split-begin, GLOBAL narrow & aspect-filtered, BUFFER)
 * 7. ClearUnorderedAccessViewUint and ClearUnorderedAccessViewFloat post-flush sync
 * 8. Subresource-scoped TRANSITION & enhanced TEXTURE barriers on multi-slice and depth+stencil
 * 9. Partial ClearRenderTargetView over pending deferred clear (LOAD_OP_LOAD sync) and
 *    defer_attachment_clear overflow (> 16 clears)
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

static struct
{
    uint64_t next_handle;
    unsigned int seq;

    unsigned int begin_rendering_calls;
    unsigned int last_begin_rendering_seq;
    unsigned int end_rendering_calls;
    unsigned int last_end_rendering_seq;
    unsigned int rendering_depth;
    unsigned int max_rendering_depth;
    bool barrier_while_rendering;

    unsigned int barrier_calls;
    unsigned int last_barrier_seq;
    VkPipelineStageFlags2 last_barrier_src_stage;
    VkAccessFlags2 last_barrier_src_access;
    VkPipelineStageFlags2 last_barrier_dst_stage;
    VkAccessFlags2 last_barrier_dst_access;
    unsigned int last_clear_sync_barrier_seq;
    VkPipelineStageFlags2 last_clear_sync_src_stage;
    VkAccessFlags2 last_clear_sync_src_access;
    VkPipelineStageFlags2 last_clear_sync_dst_stage;
    VkAccessFlags2 last_clear_sync_dst_access;

    unsigned int copy_image_calls;
    unsigned int last_copy_image_seq;
    unsigned int copy_image_to_buf_calls;
    unsigned int last_copy_image_to_buf_seq;
    unsigned int resolve_image_calls;
    unsigned int last_resolve_image_seq;
    unsigned int clear_color_image_calls;
    unsigned int last_clear_color_image_seq;
    unsigned int clear_attachments_calls;
    unsigned int last_clear_attachments_seq;
    unsigned int first_begin_rendering_seq;
    unsigned int first_end_rendering_seq;
} g_mock;

static void mock_reset(void)
{
    memset(&g_mock, 0, sizeof(g_mock));
    g_mock.next_handle = 0x7000u;
}

static void mock_reset_op_counters(void)
{
    g_mock.rendering_depth = 0;
    g_mock.max_rendering_depth = 0;
    g_mock.barrier_while_rendering = false;
    g_mock.last_clear_sync_barrier_seq = 0;
    g_mock.last_clear_sync_src_stage = 0;
    g_mock.last_clear_sync_src_access = 0;
    g_mock.last_clear_sync_dst_stage = 0;
    g_mock.last_clear_sync_dst_access = 0;
    g_mock.first_begin_rendering_seq = 0;
    g_mock.first_end_rendering_seq = 0;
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

static void VKAPI_CALL mock_vkCmdBeginRendering(VkCommandBuffer cmd, const VkRenderingInfo *pInfo)
{
    (void)cmd; (void)pInfo;
    g_mock.begin_rendering_calls++;
    g_mock.last_begin_rendering_seq = ++g_mock.seq;
    if (!g_mock.first_begin_rendering_seq)
        g_mock.first_begin_rendering_seq = g_mock.last_begin_rendering_seq;
    g_mock.rendering_depth++;
    if (g_mock.rendering_depth > g_mock.max_rendering_depth)
        g_mock.max_rendering_depth = g_mock.rendering_depth;
}

static void VKAPI_CALL mock_vkCmdEndRendering(VkCommandBuffer cmd)
{
    (void)cmd;
    g_mock.end_rendering_calls++;
    g_mock.last_end_rendering_seq = ++g_mock.seq;
    if (!g_mock.first_end_rendering_seq)
        g_mock.first_end_rendering_seq = g_mock.last_end_rendering_seq;
    if (g_mock.rendering_depth > 0)
        g_mock.rendering_depth--;
}

static void VKAPI_CALL mock_vkCmdPipelineBarrier2(VkCommandBuffer cmd, const VkDependencyInfo *pDep)
{
    VkPipelineStageFlags2 src_stage = 0, dst_stage = 0;
    VkAccessFlags2 src_access = 0, dst_access = 0;
    uint32_t i;

    (void)cmd;
    g_mock.barrier_calls++;
    g_mock.last_barrier_seq = ++g_mock.seq;
    if (g_mock.rendering_depth > 0)
        g_mock.barrier_while_rendering = true;

    if (pDep)
    {
        for (i = 0; i < pDep->memoryBarrierCount; i++)
        {
            src_stage |= pDep->pMemoryBarriers[i].srcStageMask;
            src_access |= pDep->pMemoryBarriers[i].srcAccessMask;
            dst_stage |= pDep->pMemoryBarriers[i].dstStageMask;
            dst_access |= pDep->pMemoryBarriers[i].dstAccessMask;
        }
        for (i = 0; i < pDep->imageMemoryBarrierCount; i++)
        {
            src_stage |= pDep->pImageMemoryBarriers[i].srcStageMask;
            src_access |= pDep->pImageMemoryBarriers[i].srcAccessMask;
            dst_stage |= pDep->pImageMemoryBarriers[i].dstStageMask;
            dst_access |= pDep->pImageMemoryBarriers[i].dstAccessMask;
        }
    }

    g_mock.last_barrier_src_stage = src_stage;
    g_mock.last_barrier_src_access = src_access;
    g_mock.last_barrier_dst_stage = dst_stage;
    g_mock.last_barrier_dst_access = dst_access;

    if (src_access & (VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
            VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT))
    {
        g_mock.last_clear_sync_barrier_seq = g_mock.last_barrier_seq;
        g_mock.last_clear_sync_src_stage = src_stage;
        g_mock.last_clear_sync_src_access = src_access;
        g_mock.last_clear_sync_dst_stage = dst_stage;
        g_mock.last_clear_sync_dst_access = dst_access;
    }
}

static void VKAPI_CALL mock_vkCmdCopyImage2(VkCommandBuffer cmd, const VkCopyImageInfo2 *pInfo)
{
    (void)cmd; (void)pInfo;
    g_mock.copy_image_calls++;
    g_mock.last_copy_image_seq = ++g_mock.seq;
}

static void VKAPI_CALL mock_vkCmdCopyImageToBuffer2(VkCommandBuffer cmd,
        const VkCopyImageToBufferInfo2 *pInfo)
{
    (void)cmd; (void)pInfo;
    g_mock.copy_image_to_buf_calls++;
    g_mock.last_copy_image_to_buf_seq = ++g_mock.seq;
}

static void VKAPI_CALL mock_vkCmdCopyBufferToImage2(VkCommandBuffer cmd,
        const VkCopyBufferToImageInfo2 *pInfo)
{
    (void)cmd; (void)pInfo;
}

static void VKAPI_CALL mock_vkCmdResolveImage2(VkCommandBuffer cmd, const VkResolveImageInfo2 *pInfo)
{
    (void)cmd; (void)pInfo;
    g_mock.resolve_image_calls++;
    g_mock.last_resolve_image_seq = ++g_mock.seq;
}

static void VKAPI_CALL mock_vkCmdClearColorImage(VkCommandBuffer cmd, VkImage image,
        VkImageLayout imageLayout, const VkClearColorValue *pColor,
        uint32_t rangeCount, const VkImageSubresourceRange *pRanges)
{
    (void)cmd; (void)image; (void)imageLayout; (void)pColor; (void)rangeCount; (void)pRanges;
    g_mock.clear_color_image_calls++;
    g_mock.last_clear_color_image_seq = ++g_mock.seq;
}

static void VKAPI_CALL mock_vkCmdClearAttachments(VkCommandBuffer cmd, uint32_t attachmentCount,
        const VkClearAttachment *pAttachments, uint32_t rectCount, const VkClearRect *pRects)
{
    (void)cmd; (void)attachmentCount; (void)pAttachments; (void)rectCount; (void)pRects;
    g_mock.clear_attachments_calls++;
    g_mock.last_clear_attachments_seq = ++g_mock.seq;
}

static struct vkd3d_queue_family_info g_direct_qf;
static struct vkd3d_format g_mock_formats[256];
static struct vkd3d_format g_mock_ds_formats[256];
static struct vkd3d_format_compatibility_list g_mock_compat_lists[256];

static struct d3d12_device *create_mock_device(bool unified_layouts)
{
    struct d3d12_device *device = calloc(1, sizeof(*device));

    device->refcount = 1;
    device->vk_device = (VkDevice)(uintptr_t)0x1111u;

    device->device_info.properties2.properties.limits.maxFramebufferWidth = 16384;
    device->device_info.properties2.properties.limits.maxFramebufferHeight = 16384;
    device->device_info.properties2.properties.limits.maxFramebufferLayers = 2048;
    device->vk_info.device_limits = device->device_info.properties2.properties.limits;
    device->vk_info.KHR_unified_image_layouts = unified_layouts;
    device->device_info.unified_image_layouts_features.unifiedImageLayouts =
            unified_layouts ? VK_TRUE : VK_FALSE;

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
    device->vk_procs.vkCmdBeginRendering = mock_vkCmdBeginRendering;
    device->vk_procs.vkCmdEndRendering = mock_vkCmdEndRendering;
    device->vk_procs.vkCmdPipelineBarrier2 = mock_vkCmdPipelineBarrier2;
    device->vk_procs.vkCmdCopyImage2 = mock_vkCmdCopyImage2;
    device->vk_procs.vkCmdCopyImageToBuffer2 = mock_vkCmdCopyImageToBuffer2;
    device->vk_procs.vkCmdCopyBufferToImage2 = mock_vkCmdCopyBufferToImage2;
    device->vk_procs.vkCmdResolveImage2 = mock_vkCmdResolveImage2;
    device->vk_procs.vkCmdClearColorImage = mock_vkCmdClearColorImage;
    device->vk_procs.vkCmdClearAttachments = mock_vkCmdClearAttachments;

    device->bindless_state.flags = VKD3D_BINDLESS_MUTABLE_EMBEDDED |
            VKD3D_BINDLESS_MUTABLE_EMBEDDED_PACKED_METADATA;
    device->bindless_state.packed_metadata_offset = 0;

    memset(g_mock_formats, 0, sizeof(g_mock_formats));
    memset(g_mock_ds_formats, 0, sizeof(g_mock_ds_formats));
    memset(g_mock_compat_lists, 0, sizeof(g_mock_compat_lists));
    device->formats = g_mock_formats;
    device->depth_stencil_formats = g_mock_ds_formats;
    device->format_compatibility_lists = g_mock_compat_lists;
    device->format_compatibility_list_count = ARRAY_SIZE(g_mock_compat_lists);

    return device;
}

static struct d3d12_command_list *create_mock_direct_list(struct d3d12_device *device,
        struct d3d12_command_allocator **out_alloc)
{
    struct d3d12_command_allocator *alloc = NULL;
    struct d3d12_command_list *list = NULL;
    HRESULT hr;

    hr = d3d12_command_allocator_create(device, D3D12_COMMAND_LIST_TYPE_DIRECT, 0, &alloc);
    CHECK(SUCCEEDED(hr) && alloc != NULL, "d3d12_command_allocator_create failed: %08lx", (unsigned long)hr);
    hr = d3d12_command_list_create(device, 0, D3D12_COMMAND_LIST_TYPE_DIRECT, &list);
    CHECK(SUCCEEDED(hr) && list != NULL, "d3d12_command_list_create failed: %08lx", (unsigned long)hr);
    hr = ID3D12GraphicsCommandList10_Reset(&list->ID3D12GraphicsCommandList_iface,
            &alloc->ID3D12CommandAllocator_iface, NULL);
    CHECK(SUCCEEDED(hr), "command list Reset failed: %08lx", (unsigned long)hr);

    *out_alloc = alloc;
    return list;
}

static void init_mock_texture(struct d3d12_resource *res, VkImage vk_img,
        const struct vkd3d_format *fmt, UINT sample_count, D3D12_RESOURCE_FLAGS flags)
{
    extern CONST_VTBL struct ID3D12Resource2Vtbl d3d12_resource_vtbl;

    memset(res, 0, sizeof(*res));
    res->ID3D12Resource_iface.lpVtbl = &d3d12_resource_vtbl;
    res->desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    res->desc.Width = 10;
    res->desc.Height = 10;
    res->desc.DepthOrArraySize = 1;
    res->desc.MipLevels = 1;
    res->desc.Format = fmt->dxgi_format;
    res->desc.SampleDesc.Count = sample_count;
    res->desc.Flags = flags;
    res->format = fmt;
    res->flags = VKD3D_RESOURCE_COMMITTED;
    if (flags & D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS)
        res->flags |= VKD3D_RESOURCE_GENERAL_LAYOUT;
    res->res.vk_image = vk_img;
    res->common_layout = VK_IMAGE_LAYOUT_GENERAL;
}

static void init_mock_buffer(struct d3d12_resource *res, VkBuffer vk_buf, uint64_t width)
{
    extern CONST_VTBL struct ID3D12Resource2Vtbl d3d12_resource_vtbl;

    memset(res, 0, sizeof(*res));
    res->ID3D12Resource_iface.lpVtbl = &d3d12_resource_vtbl;
    res->desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    res->desc.Width = width;
    res->desc.Height = 1;
    res->desc.DepthOrArraySize = 1;
    res->desc.MipLevels = 1;
    res->res.vk_buffer = vk_buf;
}

static void queue_deferred_clear(struct d3d12_command_list *list, struct d3d12_resource *tex,
        struct vkd3d_view *view, VkImageAspectFlags aspects)
{
    struct vkd3d_deferred_clear *clear;

    assert(list->deferred_clear_count < VKD3D_MAX_DEFERRED_CLEAR_COUNT);
    clear = &list->deferred_clears[list->deferred_clear_count++];
    memset(clear, 0, sizeof(*clear));
    clear->resource = tex;
    clear->view = view;
    clear->clear_aspects = aspects;
    if (aspects & VK_IMAGE_ASPECT_COLOR_BIT)
        clear->clear_value.color.float32[0] = 1.0f;
    else
        clear->clear_value.depthStencil.depth = 1.0f;
}

static void test_deferred_clear_sync(bool unified_layouts)
{
    struct d3d12_device *device;
    struct d3d12_command_allocator *alloc = NULL;
    struct d3d12_command_list *list;
    struct vkd3d_format r32f_fmt, d32f_fmt;
    struct d3d12_resource src_tex, dst_tex, dsv_tex, dsv_dst, msaa_tex;
    struct vkd3d_view color_view, dsv_view, msaa_view;
    D3D12_RESOURCE_BARRIER barrier;
    D3D12_TEXTURE_COPY_LOCATION src_loc, dst_loc;
    const char *mode = unified_layouts ? "unified" : "non-unified";

    mock_reset();
    device = create_mock_device(unified_layouts);
    list = create_mock_direct_list(device, &alloc);

    memset(&r32f_fmt, 0, sizeof(r32f_fmt));
    r32f_fmt.dxgi_format = DXGI_FORMAT_R32_FLOAT;
    r32f_fmt.vk_format = VK_FORMAT_R32_SFLOAT;
    r32f_fmt.vk_aspect_mask = VK_IMAGE_ASPECT_COLOR_BIT;
    r32f_fmt.byte_count = 4;
    r32f_fmt.block_width = 1;
    r32f_fmt.block_height = 1;
    r32f_fmt.block_byte_count = 4;
    r32f_fmt.plane_count = 1;
    g_mock_formats[DXGI_FORMAT_R32_FLOAT] = r32f_fmt;

    memset(&d32f_fmt, 0, sizeof(d32f_fmt));
    d32f_fmt.dxgi_format = DXGI_FORMAT_D32_FLOAT;
    d32f_fmt.vk_format = VK_FORMAT_D32_SFLOAT;
    d32f_fmt.vk_aspect_mask = VK_IMAGE_ASPECT_DEPTH_BIT;
    d32f_fmt.byte_count = 4;
    d32f_fmt.block_width = 1;
    d32f_fmt.block_height = 1;
    d32f_fmt.block_byte_count = 4;
    d32f_fmt.plane_count = 1;

    init_mock_texture(&src_tex, (VkImage)(uintptr_t)0x8101u, &r32f_fmt, 1,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS);
    init_mock_texture(&dst_tex, (VkImage)(uintptr_t)0x8102u, &r32f_fmt, 1,
            D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS);
    init_mock_texture(&dsv_tex, (VkImage)(uintptr_t)0x8103u, &d32f_fmt, 1,
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
    init_mock_texture(&dsv_dst, (VkImage)(uintptr_t)0x8104u, &d32f_fmt, 1,
            D3D12_RESOURCE_FLAG_NONE);
    init_mock_texture(&msaa_tex, (VkImage)(uintptr_t)0x8105u, &r32f_fmt, 4,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);

    memset(&color_view, 0, sizeof(color_view));
    color_view.refcount = 10;
    color_view.format = &r32f_fmt;
    color_view.vk_image_view = (VkImageView)(uintptr_t)0x8201u;
    color_view.info.texture.vk_view_type = VK_IMAGE_VIEW_TYPE_2D;
    color_view.info.texture.aspect_mask = VK_IMAGE_ASPECT_COLOR_BIT;
    color_view.info.texture.layer_count = 1;

    dsv_view = color_view;
    dsv_view.format = &d32f_fmt;
    dsv_view.vk_image_view = (VkImageView)(uintptr_t)0x8202u;
    dsv_view.info.texture.aspect_mask = VK_IMAGE_ASPECT_DEPTH_BIT;

    msaa_view = color_view;
    msaa_view.vk_image_view = (VkImageView)(uintptr_t)0x8203u;

    /* 1. CopyResource with deferred RTV clear must emit COLOR_ATTACHMENT_WRITE -> COPY barrier
     * strictly between vkCmdEndRendering and vkCmdCopyImage2 (even under unified layouts). */
    mock_reset_op_counters();
    queue_deferred_clear(list, &src_tex, &color_view, VK_IMAGE_ASPECT_COLOR_BIT);
    ID3D12GraphicsCommandList10_CopyResource(&list->ID3D12GraphicsCommandList_iface,
            (ID3D12Resource *)&dst_tex.ID3D12Resource_iface,
            (ID3D12Resource *)&src_tex.ID3D12Resource_iface);
    CHECK(list->deferred_clear_count == 0 &&
            g_mock.last_begin_rendering_seq < g_mock.last_end_rendering_seq &&
            g_mock.last_end_rendering_seq < g_mock.last_clear_sync_barrier_seq &&
            g_mock.last_clear_sync_barrier_seq < g_mock.last_copy_image_seq &&
            (g_mock.last_clear_sync_src_stage & VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT) &&
            (g_mock.last_clear_sync_src_access & VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT) &&
            (g_mock.last_clear_sync_dst_stage & VK_PIPELINE_STAGE_2_COPY_BIT) &&
            (g_mock.last_clear_sync_dst_stage & VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT) &&
            (g_mock.last_clear_sync_dst_access & VK_ACCESS_2_TRANSFER_READ_BIT) &&
            (g_mock.last_clear_sync_dst_access & VK_ACCESS_2_SHADER_SAMPLED_READ_BIT) &&
            !g_mock.barrier_while_rendering && g_mock.max_rendering_depth == 1,
            "%s: CopyResource after deferred color clear must sync COLOR_ATTACHMENT_WRITE -> COPY + COMPUTE", mode);

    /* 1b. CopyResource with deferred DSV clear must emit LATE_FRAGMENT_TESTS / DS_WRITE -> COPY. */
    mock_reset_op_counters();
    queue_deferred_clear(list, &dsv_tex, &dsv_view, VK_IMAGE_ASPECT_DEPTH_BIT);
    ID3D12GraphicsCommandList10_CopyResource(&list->ID3D12GraphicsCommandList_iface,
            (ID3D12Resource *)&dsv_dst.ID3D12Resource_iface,
            (ID3D12Resource *)&dsv_tex.ID3D12Resource_iface);
    CHECK(list->deferred_clear_count == 0 &&
            g_mock.last_end_rendering_seq < g_mock.last_clear_sync_barrier_seq &&
            g_mock.last_clear_sync_barrier_seq < g_mock.last_copy_image_seq &&
            (g_mock.last_clear_sync_src_stage & VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT) &&
            (g_mock.last_clear_sync_src_access & VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT) &&
            (g_mock.last_clear_sync_dst_stage & VK_PIPELINE_STAGE_2_COPY_BIT),
            "%s: CopyResource after deferred DSV clear must sync DS_WRITE -> COPY", mode);

    /* 1c. O(1) fast path: CopyResource with no pending clears emits zero clear-sync barriers. */
    mock_reset_op_counters();
    ID3D12GraphicsCommandList10_CopyResource(&list->ID3D12GraphicsCommandList_iface,
            (ID3D12Resource *)&dst_tex.ID3D12Resource_iface,
            (ID3D12Resource *)&src_tex.ID3D12Resource_iface);
    CHECK(g_mock.last_clear_sync_barrier_seq == 0,
            "%s: CopyResource with no pending clears must not emit clear-sync barrier", mode);

    /* 2. CopyTextureRegion with active render pass ends RP first, flushes clear, emits barrier, copies. */
    mock_reset_op_counters();
    g_mock.rendering_depth = 1;
    g_mock.max_rendering_depth = 1;
    list->rendering_info.state_flags |= VKD3D_RENDERING_ACTIVE;
    queue_deferred_clear(list, &src_tex, &color_view, VK_IMAGE_ASPECT_COLOR_BIT);
    memset(&src_loc, 0, sizeof(src_loc));
    src_loc.pResource = (ID3D12Resource *)&src_tex.ID3D12Resource_iface;
    src_loc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    memset(&dst_loc, 0, sizeof(dst_loc));
    dst_loc.pResource = (ID3D12Resource *)&dst_tex.ID3D12Resource_iface;
    dst_loc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    ID3D12GraphicsCommandList10_CopyTextureRegion(&list->ID3D12GraphicsCommandList_iface,
            &dst_loc, 0, 0, 0, &src_loc, NULL);
    CHECK(list->deferred_clear_count == 0 &&
            g_mock.max_rendering_depth == 1 && !g_mock.barrier_while_rendering &&
            g_mock.last_end_rendering_seq < g_mock.last_clear_sync_barrier_seq &&
            (g_mock.last_clear_sync_src_access & VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT) &&
            (g_mock.last_clear_sync_dst_stage & VK_PIPELINE_STAGE_2_COPY_BIT),
            "%s: CopyTextureRegion with active RP must end RP, flush clear, and emit sync barrier", mode);

    /* 3. CopyTiles flushes deferred clear and emits barrier strictly before vkCmdCopyImageToBuffer2. */
    {
        struct d3d12_resource tiled_tex, lin_buf;
        struct d3d12_sparse_tile tile;
        D3D12_SUBRESOURCE_TILING tiling;
        D3D12_TILED_RESOURCE_COORDINATE coord = { 0, 0, 0, 0 };
        D3D12_TILE_REGION_SIZE size = { 1, FALSE, 0, 0, 0 };

        init_mock_texture(&tiled_tex, (VkImage)(uintptr_t)0x8120u, &r32f_fmt, 1,
                D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
        tiled_tex.flags |= VKD3D_RESOURCE_RESERVED;
        memset(&tile, 0, sizeof(tile));
        tile.image.subresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        tile.image.extent.width = 10;
        tile.image.extent.height = 10;
        tile.image.extent.depth = 1;
        memset(&tiling, 0, sizeof(tiling));
        tiling.WidthInTiles = 1;
        tiling.HeightInTiles = 1;
        tiling.DepthInTiles = 1;
        tiled_tex.sparse.tile_shape.WidthInTexels = 10;
        tiled_tex.sparse.tile_shape.HeightInTexels = 10;
        tiled_tex.sparse.tile_shape.DepthInTexels = 1;
        tiled_tex.sparse.tile_count = 1;
        tiled_tex.sparse.tiling_count = 1;
        tiled_tex.sparse.tiles = &tile;
        tiled_tex.sparse.tilings = &tiling;
        tiled_tex.sparse.packed_mips.NumStandardMips = 1;
        init_mock_buffer(&lin_buf, (VkBuffer)(uintptr_t)0x8121u, VKD3D_TILE_SIZE);

        mock_reset_op_counters();
        queue_deferred_clear(list, &tiled_tex, &color_view, VK_IMAGE_ASPECT_COLOR_BIT);
        ID3D12GraphicsCommandList10_CopyTiles(&list->ID3D12GraphicsCommandList_iface,
                (ID3D12Resource *)&tiled_tex.ID3D12Resource_iface, &coord, &size,
                (ID3D12Resource *)&lin_buf.ID3D12Resource_iface, 0,
                D3D12_TILE_COPY_FLAG_SWIZZLED_TILED_RESOURCE_TO_LINEAR_BUFFER);
        CHECK(list->deferred_clear_count == 0 &&
                g_mock.last_end_rendering_seq < g_mock.last_clear_sync_barrier_seq &&
                g_mock.last_clear_sync_barrier_seq < g_mock.last_copy_image_to_buf_seq &&
                (g_mock.last_clear_sync_src_access & VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT) &&
                (g_mock.last_clear_sync_dst_stage & VK_PIPELINE_STAGE_2_COPY_BIT),
                "%s: CopyTiles must sync flushed clear before vkCmdCopyImageToBuffer2", mode);
    }

    /* 4a. ResolveSubresource flushes deferred clear on MSAA src, emits barrier, resolves (with active RP). */
    mock_reset_op_counters();
    g_mock.rendering_depth = 1;
    g_mock.max_rendering_depth = 1;
    list->rendering_info.state_flags |= VKD3D_RENDERING_ACTIVE;
    queue_deferred_clear(list, &msaa_tex, &msaa_view, VK_IMAGE_ASPECT_COLOR_BIT);
    ID3D12GraphicsCommandList10_ResolveSubresource(&list->ID3D12GraphicsCommandList_iface,
            (ID3D12Resource *)&dst_tex.ID3D12Resource_iface, 0,
            (ID3D12Resource *)&msaa_tex.ID3D12Resource_iface, 0, DXGI_FORMAT_R32_FLOAT);
    CHECK(list->deferred_clear_count == 0 &&
            g_mock.max_rendering_depth == 1 && !g_mock.barrier_while_rendering &&
            g_mock.last_end_rendering_seq < g_mock.last_clear_sync_barrier_seq &&
            g_mock.last_clear_sync_barrier_seq < g_mock.last_resolve_image_seq &&
            (g_mock.last_clear_sync_src_access & VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT) &&
            (g_mock.last_clear_sync_dst_stage & VK_PIPELINE_STAGE_2_RESOLVE_BIT),
            "%s: ResolveSubresource must end RP, flush deferred clear, and sync before resolve", mode);

    /* 4b. ResolveSubresourceRegion(DECOMPRESS) ends active RP, flushes deferred clear, syncs, copies. */
    mock_reset_op_counters();
    g_mock.rendering_depth = 1;
    g_mock.max_rendering_depth = 1;
    list->rendering_info.state_flags |= VKD3D_RENDERING_ACTIVE;
    queue_deferred_clear(list, &src_tex, &color_view, VK_IMAGE_ASPECT_COLOR_BIT);
    ID3D12GraphicsCommandList10_ResolveSubresourceRegion(&list->ID3D12GraphicsCommandList_iface,
            (ID3D12Resource *)&dst_tex.ID3D12Resource_iface, 0, 0, 0,
            (ID3D12Resource *)&src_tex.ID3D12Resource_iface, 0, NULL,
            DXGI_FORMAT_R32_FLOAT, D3D12_RESOLVE_MODE_DECOMPRESS);
    CHECK(list->deferred_clear_count == 0 &&
            g_mock.max_rendering_depth == 1 && !g_mock.barrier_while_rendering &&
            g_mock.last_end_rendering_seq < g_mock.last_clear_sync_barrier_seq &&
            g_mock.last_clear_sync_barrier_seq < g_mock.last_copy_image_seq &&
            (g_mock.last_clear_sync_src_access & VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT),
            "%s: ResolveSubresourceRegion(DECOMPRESS) must end RP, flush clear, and sync before copy", mode);

    /* 5a. ResourceBarrier trivial_copy_resource fast path (COPY_DEST -> PIXEL_SHADER_RESOURCE)
     * must NOT bypass flushing a pending deferred clear, and must include COLOR_ATTACHMENT_WRITE. */
    mock_reset_op_counters();
    queue_deferred_clear(list, &src_tex, &color_view, VK_IMAGE_ASPECT_COLOR_BIT);
    memset(&barrier, 0, sizeof(barrier));
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barrier.Transition.pResource = (ID3D12Resource *)&src_tex.ID3D12Resource_iface;
    barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
    barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
    ID3D12GraphicsCommandList10_ResourceBarrier(&list->ID3D12GraphicsCommandList_iface, 1, &barrier);
    CHECK(list->deferred_clear_count == 0 &&
            g_mock.last_end_rendering_seq < g_mock.last_barrier_seq &&
            (g_mock.last_barrier_src_stage & VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT) &&
            (g_mock.last_barrier_src_access & VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT),
            "%s: COPY_DEST -> PSR barrier with pending deferred clear must not bypass flush and must sync clear", mode);

    /* 5b. ResourceBarrier defer_read_barriers fast path (PSR -> COPY_SOURCE while RP active)
     * must NOT defer when target texture has a pending deferred clear. */
    mock_reset_op_counters();
    g_mock.rendering_depth = 1;
    g_mock.max_rendering_depth = 1;
    list->rendering_info.state_flags |= VKD3D_RENDERING_ACTIVE;
    list->cmd.suspend_resume.block_resume = true;
    queue_deferred_clear(list, &src_tex, &color_view, VK_IMAGE_ASPECT_COLOR_BIT);
    barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
    barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
    ID3D12GraphicsCommandList10_ResourceBarrier(&list->ID3D12GraphicsCommandList_iface, 1, &barrier);
    CHECK(list->deferred_clear_count == 0 && list->deferred_read_barrier_count == 0 &&
            g_mock.max_rendering_depth == 1 && !g_mock.barrier_while_rendering &&
            g_mock.last_end_rendering_seq < g_mock.last_barrier_seq &&
            (g_mock.last_barrier_src_stage & VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT) &&
            (g_mock.last_barrier_src_access & VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT),
            "%s: PSR -> COPY_SOURCE with active RP and pending deferred clear must flush and sync", mode);

    /* 5c. ResourceBarrier UAV barrier flushes deferred clear AND includes COLOR_ATTACHMENT_WRITE. */
    mock_reset_op_counters();
    queue_deferred_clear(list, &src_tex, &color_view, VK_IMAGE_ASPECT_COLOR_BIT);
    memset(&barrier, 0, sizeof(barrier));
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    barrier.UAV.pResource = (ID3D12Resource *)&src_tex.ID3D12Resource_iface;
    ID3D12GraphicsCommandList10_ResourceBarrier(&list->ID3D12GraphicsCommandList_iface, 1, &barrier);
    CHECK(list->deferred_clear_count == 0 &&
            g_mock.last_end_rendering_seq < g_mock.last_barrier_seq &&
            (g_mock.last_barrier_src_stage & VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT) &&
            (g_mock.last_barrier_src_access & VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT),
            "%s: UAV barrier flushing deferred clear must include COLOR_ATTACHMENT_OUTPUT/WRITE", mode);

    /* 5d. Legacy BEGIN_ONLY split barrier flushes deferred clear and emits sync barrier. */
    mock_reset_op_counters();
    queue_deferred_clear(list, &src_tex, &color_view, VK_IMAGE_ASPECT_COLOR_BIT);
    memset(&barrier, 0, sizeof(barrier));
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barrier.Flags = D3D12_RESOURCE_BARRIER_FLAG_BEGIN_ONLY;
    barrier.Transition.pResource = (ID3D12Resource *)&src_tex.ID3D12Resource_iface;
    barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_COMMON;
    barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
    ID3D12GraphicsCommandList10_ResourceBarrier(&list->ID3D12GraphicsCommandList_iface, 1, &barrier);
    CHECK(list->deferred_clear_count == 0 &&
            g_mock.last_end_rendering_seq < g_mock.last_barrier_seq &&
            (g_mock.last_barrier_src_stage & VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT) &&
            (g_mock.last_barrier_src_access & VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT),
            "%s: BEGIN_ONLY split barrier flushing deferred clear must emit clear sync barrier", mode);

    /* 6. Enhanced texture barrier with non-RT SyncBefore (COPY -> PIXEL_SHADING) and split-begin. */
    {
        D3D12_TEXTURE_BARRIER tex_barrier;
        D3D12_BARRIER_GROUP group;

        memset(&tex_barrier, 0, sizeof(tex_barrier));
        tex_barrier.SyncBefore = D3D12_BARRIER_SYNC_COPY;
        tex_barrier.SyncAfter = D3D12_BARRIER_SYNC_PIXEL_SHADING;
        tex_barrier.AccessBefore = D3D12_BARRIER_ACCESS_COPY_DEST;
        tex_barrier.AccessAfter = D3D12_BARRIER_ACCESS_SHADER_RESOURCE;
        tex_barrier.LayoutBefore = D3D12_BARRIER_LAYOUT_COMMON;
        tex_barrier.LayoutAfter = D3D12_BARRIER_LAYOUT_SHADER_RESOURCE;
        tex_barrier.pResource = (ID3D12Resource *)&src_tex.ID3D12Resource_iface;
        tex_barrier.Subresources.IndexOrFirstMipLevel = 0xffffffffu;

        memset(&group, 0, sizeof(group));
        group.Type = D3D12_BARRIER_TYPE_TEXTURE;
        group.NumBarriers = 1;
        group.pTextureBarriers = &tex_barrier;

        mock_reset_op_counters();
        queue_deferred_clear(list, &src_tex, &color_view, VK_IMAGE_ASPECT_COLOR_BIT);
        ID3D12GraphicsCommandList10_Barrier(&list->ID3D12GraphicsCommandList_iface, 1, &group);
        CHECK(list->deferred_clear_count == 0 &&
                g_mock.last_end_rendering_seq < g_mock.last_barrier_seq &&
                (g_mock.last_barrier_src_stage & VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT) &&
                (g_mock.last_barrier_src_access & VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT),
                "%s: Enhanced texture barrier (COPY -> PS) must flush and sync deferred clear", mode);

        mock_reset_op_counters();
        tex_barrier.SyncAfter = D3D12_BARRIER_SYNC_SPLIT;
        queue_deferred_clear(list, &src_tex, &color_view, VK_IMAGE_ASPECT_COLOR_BIT);
        ID3D12GraphicsCommandList10_Barrier(&list->ID3D12GraphicsCommandList_iface, 1, &group);
        CHECK(list->deferred_clear_count == 0 &&
                g_mock.last_end_rendering_seq < g_mock.last_barrier_seq &&
                (g_mock.last_barrier_src_stage & VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT) &&
                (g_mock.last_barrier_src_access & VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT),
                "%s: Enhanced split-begin texture barrier must flush and sync deferred clear", mode);
    }

    /* 5e. Legacy UAV(NULL) barrier flushes deferred clear AND syncs ALL_COMMANDS / MEMORY_READ|WRITE. */
    mock_reset_op_counters();
    queue_deferred_clear(list, &src_tex, &color_view, VK_IMAGE_ASPECT_COLOR_BIT);
    memset(&barrier, 0, sizeof(barrier));
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    barrier.UAV.pResource = NULL;
    ID3D12GraphicsCommandList10_ResourceBarrier(&list->ID3D12GraphicsCommandList_iface, 1, &barrier);
    CHECK(list->deferred_clear_count == 0 &&
            g_mock.last_end_rendering_seq < g_mock.last_barrier_seq &&
            (g_mock.last_barrier_src_stage & VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT) &&
            (g_mock.last_barrier_src_access & VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT) &&
            (g_mock.last_barrier_dst_stage & VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT) &&
            (g_mock.last_barrier_dst_access & (VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT)) ==
                    (VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT),
            "%s: UAV(NULL) barrier flushing deferred clear must cover ALL_COMMANDS / MEMORY_READ|WRITE", mode);

    /* 7. ClearUnorderedAccessViewUint and ClearUnorderedAccessViewFloat post-flush sync. */
    {
        struct vkd3d_format r32u_fmt;
        struct d3d12_resource uav_u32_tex;
        struct vkd3d_view uav_u32_view;
        struct vkd3d_descriptor_metadata_view meta_u32, meta_f32;
        D3D12_GPU_DESCRIPTOR_HANDLE gpu_h = { 0 };
        D3D12_CPU_DESCRIPTOR_HANDLE cpu_h;
        const UINT zero_u[4] = { 0, 0, 0, 0 };
        const float zero_f[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

        memset(&r32u_fmt, 0, sizeof(r32u_fmt));
        r32u_fmt.dxgi_format = DXGI_FORMAT_R32_UINT;
        r32u_fmt.vk_format = VK_FORMAT_R32_UINT;
        r32u_fmt.vk_aspect_mask = VK_IMAGE_ASPECT_COLOR_BIT;
        r32u_fmt.type = VKD3D_FORMAT_TYPE_UINT;
        r32u_fmt.byte_count = 4;
        r32u_fmt.block_width = 1;
        r32u_fmt.block_height = 1;
        r32u_fmt.block_byte_count = 4;
        r32u_fmt.plane_count = 1;
        g_mock_formats[DXGI_FORMAT_R32_UINT] = r32u_fmt;
        g_mock_compat_lists[DXGI_FORMAT_R32_UINT].uint_format = DXGI_FORMAT_R32_UINT;
        g_mock_compat_lists[DXGI_FORMAT_R32_FLOAT].uint_format = DXGI_FORMAT_R32_UINT;

        init_mock_texture(&uav_u32_tex, (VkImage)(uintptr_t)0x8130u, &r32u_fmt, 1,
                D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        uav_u32_view = color_view;
        uav_u32_view.format = &r32u_fmt;
        uav_u32_view.vk_image_view = (VkImageView)(uintptr_t)0x8230u;

        memset(&meta_u32, 0, sizeof(meta_u32));
        meta_u32.info.flags = VKD3D_DESCRIPTOR_FLAG_IMAGE_VIEW;
        meta_u32.info.image.flags = VKD3D_DESCRIPTOR_FLAG_IMAGE_VIEW;
        meta_u32.info.image.view = &uav_u32_view;
        meta_u32.info.image.dxgi_format = DXGI_FORMAT_R32_UINT;
        meta_u32.info.image.vk_view_type = VK_IMAGE_VIEW_TYPE_2D;
        meta_u32.info.image.array_size = 1;

        mock_reset_op_counters();
        queue_deferred_clear(list, &uav_u32_tex, &uav_u32_view, VK_IMAGE_ASPECT_COLOR_BIT);
        cpu_h.ptr = (SIZE_T)(uintptr_t)&meta_u32;
        ID3D12GraphicsCommandList10_ClearUnorderedAccessViewUint(&list->ID3D12GraphicsCommandList_iface,
                gpu_h, cpu_h, (ID3D12Resource *)&uav_u32_tex.ID3D12Resource_iface, zero_u, 0, NULL);
        CHECK(list->deferred_clear_count == 0 &&
                g_mock.last_end_rendering_seq < g_mock.last_clear_sync_barrier_seq &&
                g_mock.last_clear_sync_barrier_seq < g_mock.last_clear_color_image_seq &&
                (g_mock.last_clear_sync_src_access & VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT) &&
                (g_mock.last_clear_sync_dst_stage & VK_PIPELINE_STAGE_2_CLEAR_BIT) &&
                (g_mock.last_clear_sync_dst_stage & VK_PIPELINE_STAGE_2_COPY_BIT) &&
                (g_mock.last_clear_sync_dst_stage & VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT),
                "%s: ClearUnorderedAccessViewUint must flush deferred clear and emit sync barrier before clear", mode);

        memset(&meta_f32, 0, sizeof(meta_f32));
        meta_f32.info.flags = VKD3D_DESCRIPTOR_FLAG_IMAGE_VIEW;
        meta_f32.info.image.flags = VKD3D_DESCRIPTOR_FLAG_IMAGE_VIEW;
        meta_f32.info.image.view = &color_view;
        meta_f32.info.image.dxgi_format = DXGI_FORMAT_R32_FLOAT;
        meta_f32.info.image.vk_view_type = VK_IMAGE_VIEW_TYPE_2D;
        meta_f32.info.image.array_size = 1;

        mock_reset_op_counters();
        queue_deferred_clear(list, &src_tex, &color_view, VK_IMAGE_ASPECT_COLOR_BIT);
        cpu_h.ptr = (SIZE_T)(uintptr_t)&meta_f32;
        ID3D12GraphicsCommandList10_ClearUnorderedAccessViewFloat(&list->ID3D12GraphicsCommandList_iface,
                gpu_h, cpu_h, (ID3D12Resource *)&src_tex.ID3D12Resource_iface, zero_f, 0, NULL);
        CHECK(list->deferred_clear_count == 0 &&
                g_mock.last_end_rendering_seq < g_mock.last_clear_sync_barrier_seq &&
                g_mock.last_clear_sync_barrier_seq < g_mock.last_clear_color_image_seq &&
                (g_mock.last_clear_sync_src_access & VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT) &&
                (g_mock.last_clear_sync_dst_stage & VK_PIPELINE_STAGE_2_CLEAR_BIT),
                "%s: ClearUnorderedAccessViewFloat must flush deferred clear and emit sync barrier before clear", mode);
        /* uav_u32_tex leaves scope here; drop pending clear_uav references before test 8. */
        memset(&list->cmd.clear_uav, 0, sizeof(list->cmd.clear_uav));
    }

    /* 8. Enhanced BUFFER barrier must NOT flush unrelated texture clears;
     * Enhanced GLOBAL barrier must aspect-filter, fold src sync before sanitization, and ensure visibility. */
    {
        struct d3d12_resource buf;
        D3D12_BUFFER_BARRIER buf_barrier;
        D3D12_GLOBAL_BARRIER glob_barrier;
        D3D12_BARRIER_GROUP group;

        init_mock_buffer(&buf, (VkBuffer)(uintptr_t)0x8140u, 1024);

        /* 8a. BUFFER barrier leaves texture deferred clears untouched. */
        mock_reset_op_counters();
        queue_deferred_clear(list, &src_tex, &color_view, VK_IMAGE_ASPECT_COLOR_BIT);
        queue_deferred_clear(list, &dsv_tex, &dsv_view, VK_IMAGE_ASPECT_DEPTH_BIT);
        memset(&buf_barrier, 0, sizeof(buf_barrier));
        buf_barrier.SyncBefore = D3D12_BARRIER_SYNC_ALL;
        buf_barrier.SyncAfter = D3D12_BARRIER_SYNC_ALL;
        buf_barrier.AccessBefore = D3D12_BARRIER_ACCESS_COMMON;
        buf_barrier.AccessAfter = D3D12_BARRIER_ACCESS_COMMON;
        buf_barrier.pResource = (ID3D12Resource *)&buf.ID3D12Resource_iface;
        buf_barrier.Size = UINT64_MAX;
        memset(&group, 0, sizeof(group));
        group.Type = D3D12_BARRIER_TYPE_BUFFER;
        group.NumBarriers = 1;
        group.pBufferBarriers = &buf_barrier;
        ID3D12GraphicsCommandList10_Barrier(&list->ID3D12GraphicsCommandList_iface, 1, &group);
        CHECK(list->deferred_clear_count == 2,
                "%s: Enhanced BUFFER barrier must not flush unrelated texture deferred clears", mode);

        /* 8b. GLOBAL barrier SyncBefore=RENDER_TARGET, SyncAfter=NONE flushes ONLY color clear
         * and emits COLOR_ATTACHMENT_OUTPUT/WRITE -> ALL_COMMANDS/MEMORY_READ|WRITE. */
        mock_reset_op_counters();
        memset(&glob_barrier, 0, sizeof(glob_barrier));
        glob_barrier.SyncBefore = D3D12_BARRIER_SYNC_RENDER_TARGET;
        glob_barrier.SyncAfter = D3D12_BARRIER_SYNC_NONE;
        glob_barrier.AccessBefore = D3D12_BARRIER_ACCESS_RENDER_TARGET;
        glob_barrier.AccessAfter = D3D12_BARRIER_ACCESS_NO_ACCESS;
        memset(&group, 0, sizeof(group));
        group.Type = D3D12_BARRIER_TYPE_GLOBAL;
        group.NumBarriers = 1;
        group.pGlobalBarriers = &glob_barrier;
        ID3D12GraphicsCommandList10_Barrier(&list->ID3D12GraphicsCommandList_iface, 1, &group);
        CHECK(list->deferred_clear_count == 1 &&
                list->deferred_clears[0].resource == &dsv_tex &&
                g_mock.last_end_rendering_seq < g_mock.last_barrier_seq &&
                (g_mock.last_barrier_src_stage & VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT) &&
                (g_mock.last_barrier_src_access & VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT) &&
                (g_mock.last_barrier_dst_stage & VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT) &&
                (g_mock.last_barrier_dst_access & (VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT)) ==
                        (VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT),
                "%s: Enhanced GLOBAL(RENDER_TARGET -> NONE) must flush only color clear with full visibility", mode);

        /* 8c. GLOBAL barrier SyncBefore=DEPTH_STENCIL flushes remaining depth clear. */
        mock_reset_op_counters();
        glob_barrier.SyncBefore = D3D12_BARRIER_SYNC_DEPTH_STENCIL;
        glob_barrier.SyncAfter = D3D12_BARRIER_SYNC_COPY;
        glob_barrier.AccessBefore = D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE;
        glob_barrier.AccessAfter = D3D12_BARRIER_ACCESS_COPY_SOURCE;
        ID3D12GraphicsCommandList10_Barrier(&list->ID3D12GraphicsCommandList_iface, 1, &group);
        CHECK(list->deferred_clear_count == 0 &&
                g_mock.last_end_rendering_seq < g_mock.last_barrier_seq &&
                (g_mock.last_barrier_src_stage & VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT) &&
                (g_mock.last_barrier_src_access & VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT) &&
                (g_mock.last_barrier_dst_stage & VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT),
                "%s: Enhanced GLOBAL(DEPTH_STENCIL -> COPY) must flush remaining depth clear with sync", mode);
    }

    /* 9. Subresource-scoped TRANSITION and enhanced TEXTURE barriers on multi-slice and depth+stencil textures. */
    {
        struct vkd3d_format d24s8_fmt;
        struct d3d12_resource array_tex, array_dst, ds_tex, ds_dst;
        struct vkd3d_view slice0_view, slice1_view, ds_view;
        D3D12_TEXTURE_BARRIER tex_barrier;
        D3D12_BARRIER_GROUP group;

        memset(&d24s8_fmt, 0, sizeof(d24s8_fmt));
        d24s8_fmt.dxgi_format = DXGI_FORMAT_D24_UNORM_S8_UINT;
        d24s8_fmt.vk_format = VK_FORMAT_D24_UNORM_S8_UINT;
        d24s8_fmt.vk_aspect_mask = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
        d24s8_fmt.byte_count = 4;
        d24s8_fmt.block_width = 1;
        d24s8_fmt.block_height = 1;
        d24s8_fmt.block_byte_count = 4;
        d24s8_fmt.plane_count = 2;

        init_mock_texture(&array_tex, (VkImage)(uintptr_t)0x8150u, &r32f_fmt, 1,
                D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS);
        array_tex.desc.DepthOrArraySize = 2;
        init_mock_texture(&array_dst, (VkImage)(uintptr_t)0x8151u, &r32f_fmt, 1,
                D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS);
        array_dst.desc.DepthOrArraySize = 2;

        slice0_view = color_view;
        slice0_view.vk_image_view = (VkImageView)(uintptr_t)0x8250u;
        slice0_view.info.texture.vk_view_type = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
        slice0_view.info.texture.layer_idx = 0;
        slice0_view.info.texture.layer_count = 1;

        slice1_view = slice0_view;
        slice1_view.vk_image_view = (VkImageView)(uintptr_t)0x8251u;
        slice1_view.info.texture.layer_idx = 1;

        /* 9a. Legacy TRANSITION on slice 0 leaves slice 1 deferred; later CopyResource flushes & syncs slice 1. */
        mock_reset_op_counters();
        queue_deferred_clear(list, &array_tex, &slice0_view, VK_IMAGE_ASPECT_COLOR_BIT);
        queue_deferred_clear(list, &array_tex, &slice1_view, VK_IMAGE_ASPECT_COLOR_BIT);
        memset(&barrier, 0, sizeof(barrier));
        barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        barrier.Transition.pResource = (ID3D12Resource *)&array_tex.ID3D12Resource_iface;
        barrier.Transition.Subresource = 0;
        barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_COMMON;
        barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
        ID3D12GraphicsCommandList10_ResourceBarrier(&list->ID3D12GraphicsCommandList_iface, 1, &barrier);
        CHECK(list->deferred_clear_count == 1 &&
                list->deferred_clears[0].view == &slice1_view &&
                (g_mock.last_barrier_src_access & VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT),
                "%s: Subresource TRANSITION on slice 0 must keep slice 1 deferred", mode);

        mock_reset_op_counters();
        ID3D12GraphicsCommandList10_CopyResource(&list->ID3D12GraphicsCommandList_iface,
                (ID3D12Resource *)&array_dst.ID3D12Resource_iface,
                (ID3D12Resource *)&array_tex.ID3D12Resource_iface);
        CHECK(list->deferred_clear_count == 0 &&
                g_mock.last_end_rendering_seq < g_mock.last_clear_sync_barrier_seq &&
                g_mock.last_clear_sync_barrier_seq < g_mock.last_copy_image_seq,
                "%s: Subsequent CopyResource must flush and sync remaining slice 1 clear", mode);

        /* 9b. Enhanced TEXTURE barrier on slice 0 leaves slice 1 deferred. */
        mock_reset_op_counters();
        queue_deferred_clear(list, &array_tex, &slice0_view, VK_IMAGE_ASPECT_COLOR_BIT);
        queue_deferred_clear(list, &array_tex, &slice1_view, VK_IMAGE_ASPECT_COLOR_BIT);
        memset(&tex_barrier, 0, sizeof(tex_barrier));
        tex_barrier.SyncBefore = D3D12_BARRIER_SYNC_RENDER_TARGET;
        tex_barrier.SyncAfter = D3D12_BARRIER_SYNC_COPY;
        tex_barrier.AccessBefore = D3D12_BARRIER_ACCESS_RENDER_TARGET;
        tex_barrier.AccessAfter = D3D12_BARRIER_ACCESS_COPY_SOURCE;
        tex_barrier.LayoutBefore = D3D12_BARRIER_LAYOUT_COMMON;
        tex_barrier.LayoutAfter = D3D12_BARRIER_LAYOUT_COPY_SOURCE;
        tex_barrier.pResource = (ID3D12Resource *)&array_tex.ID3D12Resource_iface;
        tex_barrier.Subresources.IndexOrFirstMipLevel = 0;
        tex_barrier.Subresources.NumMipLevels = 1;
        tex_barrier.Subresources.FirstArraySlice = 0;
        tex_barrier.Subresources.NumArraySlices = 1;
        tex_barrier.Subresources.FirstPlane = 0;
        tex_barrier.Subresources.NumPlanes = 1;
        memset(&group, 0, sizeof(group));
        group.Type = D3D12_BARRIER_TYPE_TEXTURE;
        group.NumBarriers = 1;
        group.pTextureBarriers = &tex_barrier;
        ID3D12GraphicsCommandList10_Barrier(&list->ID3D12GraphicsCommandList_iface, 1, &group);
        CHECK(list->deferred_clear_count == 1 &&
                list->deferred_clears[0].view == &slice1_view &&
                (g_mock.last_barrier_src_access & VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT),
                "%s: Enhanced TEXTURE barrier on slice 0 must keep slice 1 deferred", mode);

        mock_reset_op_counters();
        ID3D12GraphicsCommandList10_CopyResource(&list->ID3D12GraphicsCommandList_iface,
                (ID3D12Resource *)&array_dst.ID3D12Resource_iface,
                (ID3D12Resource *)&array_tex.ID3D12Resource_iface);
        CHECK(list->deferred_clear_count == 0 &&
                g_mock.last_end_rendering_seq < g_mock.last_clear_sync_barrier_seq &&
                g_mock.last_clear_sync_barrier_seq < g_mock.last_copy_image_seq,
                "%s: CopyResource after enhanced slice 0 barrier must flush and sync slice 1", mode);

        /* 9c. Combined depth+stencil clear: plane-0 TRANSITION flushes ONLY depth and retains stencil. */
        init_mock_texture(&ds_tex, (VkImage)(uintptr_t)0x8152u, &d24s8_fmt, 1,
                D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
        init_mock_texture(&ds_dst, (VkImage)(uintptr_t)0x8153u, &d24s8_fmt, 1,
                D3D12_RESOURCE_FLAG_NONE);
        ds_view = color_view;
        ds_view.format = &d24s8_fmt;
        ds_view.vk_image_view = (VkImageView)(uintptr_t)0x8252u;
        ds_view.info.texture.aspect_mask = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;

        mock_reset_op_counters();
        queue_deferred_clear(list, &ds_tex, &ds_view,
                VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT);
        memset(&barrier, 0, sizeof(barrier));
        barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        barrier.Transition.pResource = (ID3D12Resource *)&ds_tex.ID3D12Resource_iface;
        barrier.Transition.Subresource = 0; /* plane 0 = depth */
        barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_COMMON;
        barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
        ID3D12GraphicsCommandList10_ResourceBarrier(&list->ID3D12GraphicsCommandList_iface, 1, &barrier);
        CHECK(list->deferred_clear_count == 1 &&
                list->deferred_clears[0].clear_aspects == VK_IMAGE_ASPECT_STENCIL_BIT &&
                (g_mock.last_barrier_src_access & VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT),
                "%s: Depth-only TRANSITION must split combined D+S clear and retain STENCIL", mode);

        mock_reset_op_counters();
        barrier.Transition.Subresource = 1; /* plane 1 = stencil */
        ID3D12GraphicsCommandList10_ResourceBarrier(&list->ID3D12GraphicsCommandList_iface, 1, &barrier);
        CHECK(list->deferred_clear_count == 0 &&
                (g_mock.last_barrier_src_access & VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT),
                "%s: Stencil-only TRANSITION must flush and sync retained STENCIL clear", mode);

        /* 9d. Combined depth+stencil clear with enhanced TEXTURE plane-0 barrier retains stencil until CopyResource. */
        mock_reset_op_counters();
        queue_deferred_clear(list, &ds_tex, &ds_view,
                VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT);
        tex_barrier.pResource = (ID3D12Resource *)&ds_tex.ID3D12Resource_iface;
        tex_barrier.SyncBefore = D3D12_BARRIER_SYNC_DEPTH_STENCIL;
        tex_barrier.AccessBefore = D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE;
        tex_barrier.Subresources.FirstPlane = 0;
        tex_barrier.Subresources.NumPlanes = 1;
        ID3D12GraphicsCommandList10_Barrier(&list->ID3D12GraphicsCommandList_iface, 1, &group);
        CHECK(list->deferred_clear_count == 1 &&
                list->deferred_clears[0].clear_aspects == VK_IMAGE_ASPECT_STENCIL_BIT,
                "%s: Enhanced TEXTURE plane-0 barrier must retain STENCIL clear", mode);

        mock_reset_op_counters();
        ID3D12GraphicsCommandList10_CopyResource(&list->ID3D12GraphicsCommandList_iface,
                (ID3D12Resource *)&ds_dst.ID3D12Resource_iface,
                (ID3D12Resource *)&ds_tex.ID3D12Resource_iface);
        CHECK(list->deferred_clear_count == 0 &&
                g_mock.last_end_rendering_seq < g_mock.last_clear_sync_barrier_seq &&
                g_mock.last_clear_sync_barrier_seq < g_mock.last_copy_image_seq,
                "%s: CopyResource after depth-only enhanced barrier must flush and sync retained STENCIL", mode);
    }

    /* 10a. Partial ClearRenderTargetView over pending deferred clear must emit
     * attachment-write -> attachment-read+write barrier before the LOAD_OP_LOAD clear pass. */
    {
        struct d3d12_rtv_desc rtv_desc;
        D3D12_CPU_DESCRIPTOR_HANDLE rtv_h;
        const float partial_color[4] = { 0.5f, 0.25f, 0.0f, 1.0f };
        const D3D12_RECT partial_rect = { 0, 0, 4, 4 };
        unsigned int prev_begin_rp;

        memset(&rtv_desc, 0, sizeof(rtv_desc));
        rtv_desc.format = &r32f_fmt;
        rtv_desc.resource = &src_tex;
        rtv_desc.view = &color_view;
        rtv_h.ptr = (SIZE_T)(uintptr_t)&rtv_desc;

        mock_reset_op_counters();
        prev_begin_rp = g_mock.begin_rendering_calls;
        queue_deferred_clear(list, &src_tex, &color_view, VK_IMAGE_ASPECT_COLOR_BIT);
        ID3D12GraphicsCommandList10_ClearRenderTargetView(&list->ID3D12GraphicsCommandList_iface,
                rtv_h, partial_color, 1, &partial_rect);
        CHECK(list->deferred_clear_count == 0 &&
                g_mock.begin_rendering_calls == prev_begin_rp + 2 &&
                g_mock.first_end_rendering_seq < g_mock.last_clear_sync_barrier_seq &&
                g_mock.last_clear_sync_barrier_seq < g_mock.last_begin_rendering_seq &&
                (g_mock.last_clear_sync_src_access & VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT) &&
                (g_mock.last_clear_sync_dst_access & VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT) &&
                (g_mock.last_clear_sync_dst_access & VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT),
                "%s: Partial ClearRTV over deferred clear must emit attachment barrier before LOAD_OP_LOAD pass", mode);
    }

    /* 10b. defer_attachment_clear overflow (> 16 clears) must flush and emit ALL_COMMANDS sync barrier. */
    {
        struct d3d12_resource ov_tex[VKD3D_MAX_DEFERRED_CLEAR_COUNT + 1];
        struct vkd3d_view ov_view[VKD3D_MAX_DEFERRED_CLEAR_COUNT + 1];
        struct d3d12_rtv_desc ov_rtv;
        D3D12_CPU_DESCRIPTOR_HANDLE rtv_h;
        const float clr[4] = { 1.0f, 0.0f, 0.0f, 1.0f };
        unsigned int k, prev_begin_rp;

        for (k = 0; k < ARRAY_SIZE(ov_tex); k++)
        {
            init_mock_texture(&ov_tex[k], (VkImage)(uintptr_t)(0x8400u + k), &r32f_fmt, 1,
                    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
            ov_view[k] = color_view;
            ov_view[k].vk_image_view = (VkImageView)(uintptr_t)(0x8500u + k);
        }

        mock_reset_op_counters();
        for (k = 0; k < VKD3D_MAX_DEFERRED_CLEAR_COUNT; k++)
            queue_deferred_clear(list, &ov_tex[k], &ov_view[k], VK_IMAGE_ASPECT_COLOR_BIT);

        prev_begin_rp = g_mock.begin_rendering_calls;
        memset(&ov_rtv, 0, sizeof(ov_rtv));
        ov_rtv.format = &r32f_fmt;
        ov_rtv.resource = &ov_tex[VKD3D_MAX_DEFERRED_CLEAR_COUNT];
        ov_rtv.view = &ov_view[VKD3D_MAX_DEFERRED_CLEAR_COUNT];
        rtv_h.ptr = (SIZE_T)(uintptr_t)&ov_rtv;

        ID3D12GraphicsCommandList10_ClearRenderTargetView(&list->ID3D12GraphicsCommandList_iface,
                rtv_h, clr, 0, NULL);
        CHECK(list->deferred_clear_count == 1 &&
                list->deferred_clears[0].resource == &ov_tex[VKD3D_MAX_DEFERRED_CLEAR_COUNT] &&
                g_mock.begin_rendering_calls == prev_begin_rp + VKD3D_MAX_DEFERRED_CLEAR_COUNT &&
                g_mock.last_end_rendering_seq < g_mock.last_clear_sync_barrier_seq &&
                (g_mock.last_clear_sync_src_access & VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT) &&
                (g_mock.last_clear_sync_dst_stage & VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT) &&
                (g_mock.last_clear_sync_dst_access & (VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT)) ==
                        (VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT),
                "%s: 17th deferred clear overflow must flush 16 clears and emit ALL_COMMANDS barrier", mode);

        /* Clean up the 17th deferred clear before list teardown. */
        list->deferred_clear_count = 0;
    }

    ID3D12GraphicsCommandList10_Release(&list->ID3D12GraphicsCommandList_iface);
    ID3D12CommandAllocator_Release(&alloc->ID3D12CommandAllocator_iface);
    free(device);
}

int main(void)
{
    test_deferred_clear_sync(false);
    test_deferred_clear_sync(true);

    printf("deferred_clear_sync_test: %u checks, %u failures\n", checks, failures);
    return failures ? 1 : 0;
}
