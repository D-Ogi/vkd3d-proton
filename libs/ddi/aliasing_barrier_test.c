/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: LGPL-2.1-or-later
 *
 * Offline host unit tests for BD-574 #4 (legacy D3D12_RESOURCE_BARRIER_TYPE_ALIASING):
 * 1. Committed resources (VKD3D_RESOURCE_ALLOCATION) are never silently dropped
 * 2. Placed and committed textures receive full GPU dst cache invalidation
 * 3. NULL before/after combinations work cleanly
 * 4. BEGIN_ONLY and END_ONLY flags preserve ordering across Direct, Compute, and Copy queues
 * 5. Queue-sanitized GPU-only barriers with ZERO VK_PIPELINE_STAGE_2_HOST_BIT / VK_ACCESS_2_HOST_*
 * 6. Batching with adjacent TRANSITION barriers into a single vkCmdPipelineBarrier2
 * 7. Deferred RTV/DSV clears flushed before barrier on both NONE and BEGIN_ONLY
 * 8. Enhanced GLOBAL(SYNC_ALL, ACCESS_COMMON) still emits HOST_BIT (BD-500 regression guard)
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

#define GRAPHICS_ONLY_STAGES ( \
        VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT | \
        VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT | \
        VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT | \
        VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT | \
        VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | \
        VK_PIPELINE_STAGE_2_TESSELLATION_CONTROL_SHADER_BIT | \
        VK_PIPELINE_STAGE_2_TESSELLATION_EVALUATION_SHADER_BIT | \
        VK_PIPELINE_STAGE_2_GEOMETRY_SHADER_BIT | \
        VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT | \
        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | \
        VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | \
        VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT | \
        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | \
        VK_PIPELINE_STAGE_2_BLIT_BIT | \
        VK_PIPELINE_STAGE_2_RESOLVE_BIT)

#define GRAPHICS_ONLY_ACCESS ( \
        VK_ACCESS_2_INDEX_READ_BIT | \
        VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT | \
        VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT | \
        VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | \
        VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | \
        VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | \
        VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT)

#define COMPUTE_ONLY_STAGES ( \
        VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | \
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | \
        VK_PIPELINE_STAGE_2_CLEAR_BIT | \
        VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | \
        VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_COPY_BIT_KHR | \
        VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR)

#define COMPUTE_OR_SHADER_ACCESS ( \
        VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | \
        VK_ACCESS_2_UNIFORM_READ_BIT | \
        VK_ACCESS_2_SHADER_READ_BIT | \
        VK_ACCESS_2_SHADER_WRITE_BIT | \
        VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | \
        VK_ACCESS_2_SHADER_STORAGE_READ_BIT | \
        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT)

static struct
{
    uint64_t next_handle;
    unsigned int seq;

    unsigned int begin_rendering_calls;
    unsigned int end_rendering_calls;
    unsigned int last_end_rendering_seq;
    unsigned int rendering_depth;
    unsigned int max_rendering_depth;
    bool barrier_while_rendering;

    unsigned int barrier_calls;
    unsigned int last_barrier_seq;
    uint32_t last_memory_barrier_count;
    uint32_t last_image_barrier_count;
    VkPipelineStageFlags2 last_mem_src_stage;
    VkAccessFlags2 last_mem_src_access;
    VkPipelineStageFlags2 last_mem_dst_stage;
    VkAccessFlags2 last_mem_dst_access;
    VkPipelineStageFlags2 all_src_stages;
    VkAccessFlags2 all_src_access;
    VkPipelineStageFlags2 all_dst_stages;
    VkAccessFlags2 all_dst_access;
} g_mock;

static void mock_reset(void)
{
    memset(&g_mock, 0, sizeof(g_mock));
    g_mock.next_handle = 0x8000u;
}

static void mock_reset_barriers(void)
{
    g_mock.begin_rendering_calls = 0;
    g_mock.end_rendering_calls = 0;
    g_mock.last_end_rendering_seq = 0;
    g_mock.rendering_depth = 0;
    g_mock.max_rendering_depth = 0;
    g_mock.barrier_while_rendering = false;
    g_mock.barrier_calls = 0;
    g_mock.last_barrier_seq = 0;
    g_mock.last_memory_barrier_count = 0;
    g_mock.last_image_barrier_count = 0;
    g_mock.last_mem_src_stage = 0;
    g_mock.last_mem_src_access = 0;
    g_mock.last_mem_dst_stage = 0;
    g_mock.last_mem_dst_access = 0;
    g_mock.all_src_stages = 0;
    g_mock.all_src_access = 0;
    g_mock.all_dst_stages = 0;
    g_mock.all_dst_access = 0;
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
    ++g_mock.seq;
    g_mock.rendering_depth++;
    if (g_mock.rendering_depth > g_mock.max_rendering_depth)
        g_mock.max_rendering_depth = g_mock.rendering_depth;
}

static void VKAPI_CALL mock_vkCmdEndRendering(VkCommandBuffer cmd)
{
    (void)cmd;
    g_mock.end_rendering_calls++;
    g_mock.last_end_rendering_seq = ++g_mock.seq;
    if (g_mock.rendering_depth > 0)
        g_mock.rendering_depth--;
}

static void VKAPI_CALL mock_vkCmdPipelineBarrier2(VkCommandBuffer cmd, const VkDependencyInfo *pDep)
{
    uint32_t i;

    (void)cmd;
    g_mock.barrier_calls++;
    g_mock.last_barrier_seq = ++g_mock.seq;
    if (g_mock.rendering_depth > 0)
        g_mock.barrier_while_rendering = true;

    g_mock.last_memory_barrier_count = pDep ? pDep->memoryBarrierCount : 0;
    g_mock.last_image_barrier_count = pDep ? pDep->imageMemoryBarrierCount : 0;
    g_mock.last_mem_src_stage = 0;
    g_mock.last_mem_src_access = 0;
    g_mock.last_mem_dst_stage = 0;
    g_mock.last_mem_dst_access = 0;

    if (pDep)
    {
        for (i = 0; i < pDep->memoryBarrierCount; i++)
        {
            g_mock.last_mem_src_stage |= pDep->pMemoryBarriers[i].srcStageMask;
            g_mock.last_mem_src_access |= pDep->pMemoryBarriers[i].srcAccessMask;
            g_mock.last_mem_dst_stage |= pDep->pMemoryBarriers[i].dstStageMask;
            g_mock.last_mem_dst_access |= pDep->pMemoryBarriers[i].dstAccessMask;
            g_mock.all_src_stages |= pDep->pMemoryBarriers[i].srcStageMask;
            g_mock.all_src_access |= pDep->pMemoryBarriers[i].srcAccessMask;
            g_mock.all_dst_stages |= pDep->pMemoryBarriers[i].dstStageMask;
            g_mock.all_dst_access |= pDep->pMemoryBarriers[i].dstAccessMask;
        }
        for (i = 0; i < pDep->imageMemoryBarrierCount; i++)
        {
            g_mock.all_src_stages |= pDep->pImageMemoryBarriers[i].srcStageMask;
            g_mock.all_src_access |= pDep->pImageMemoryBarriers[i].srcAccessMask;
            g_mock.all_dst_stages |= pDep->pImageMemoryBarriers[i].dstStageMask;
            g_mock.all_dst_access |= pDep->pImageMemoryBarriers[i].dstAccessMask;
        }
    }
}

static struct vkd3d_queue_family_info g_direct_qf;
static struct vkd3d_queue_family_info g_compute_qf;
static struct vkd3d_queue_family_info g_copy_qf;
static struct vkd3d_format g_mock_formats[256];
static struct vkd3d_format g_mock_ds_formats[256];
static struct vkd3d_format_compatibility_list g_mock_compat_lists[256];

static struct d3d12_device *create_mock_device(void)
{
    struct d3d12_device *device = calloc(1, sizeof(*device));

    device->refcount = 1;
    device->vk_device = (VkDevice)(uintptr_t)0x1111u;

    device->device_info.properties2.properties.limits.maxFramebufferWidth = 16384;
    device->device_info.properties2.properties.limits.maxFramebufferHeight = 16384;
    device->device_info.properties2.properties.limits.maxFramebufferLayers = 2048;
    device->vk_info.device_limits = device->device_info.properties2.properties.limits;

    memset(&g_direct_qf, 0, sizeof(g_direct_qf));
    g_direct_qf.vk_family_index = 0;
    g_direct_qf.vk_queue_flags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
    device->queue_families[VKD3D_QUEUE_FAMILY_GRAPHICS] = &g_direct_qf;

    memset(&g_compute_qf, 0, sizeof(g_compute_qf));
    g_compute_qf.vk_family_index = 1;
    g_compute_qf.vk_queue_flags = VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
    device->queue_families[VKD3D_QUEUE_FAMILY_COMPUTE] = &g_compute_qf;

    memset(&g_copy_qf, 0, sizeof(g_copy_qf));
    g_copy_qf.vk_family_index = 2;
    g_copy_qf.vk_queue_flags = VK_QUEUE_TRANSFER_BIT;
    device->queue_families[VKD3D_QUEUE_FAMILY_TRANSFER] = &g_copy_qf;

    device->vk_procs.vkCreateCommandPool = mock_vkCreateCommandPool;
    device->vk_procs.vkDestroyCommandPool = mock_vkDestroyCommandPool;
    device->vk_procs.vkAllocateCommandBuffers = mock_vkAllocateCommandBuffers;
    device->vk_procs.vkFreeCommandBuffers = mock_vkFreeCommandBuffers;
    device->vk_procs.vkBeginCommandBuffer = mock_vkBeginCommandBuffer;
    device->vk_procs.vkEndCommandBuffer = mock_vkEndCommandBuffer;
    device->vk_procs.vkCmdBeginRendering = mock_vkCmdBeginRendering;
    device->vk_procs.vkCmdEndRendering = mock_vkCmdEndRendering;
    device->vk_procs.vkCmdPipelineBarrier2 = mock_vkCmdPipelineBarrier2;

    memset(g_mock_formats, 0, sizeof(g_mock_formats));
    memset(g_mock_ds_formats, 0, sizeof(g_mock_ds_formats));
    memset(g_mock_compat_lists, 0, sizeof(g_mock_compat_lists));
    device->formats = g_mock_formats;
    device->depth_stencil_formats = g_mock_ds_formats;
    device->format_compatibility_lists = g_mock_compat_lists;
    device->format_compatibility_list_count = ARRAY_SIZE(g_mock_compat_lists);

    return device;
}

static struct d3d12_command_list *create_mock_list(struct d3d12_device *device,
        D3D12_COMMAND_LIST_TYPE type, struct d3d12_command_allocator **out_alloc)
{
    struct d3d12_command_allocator *alloc = NULL;
    struct d3d12_command_list *list = NULL;
    HRESULT hr;

    hr = d3d12_command_allocator_create(device, type, 0, &alloc);
    CHECK(SUCCEEDED(hr) && alloc != NULL, "d3d12_command_allocator_create(%d) failed: %08lx", (int)type, (unsigned long)hr);
    hr = d3d12_command_list_create(device, 0, type, &list);
    CHECK(SUCCEEDED(hr) && list != NULL, "d3d12_command_list_create(%d) failed: %08lx", (int)type, (unsigned long)hr);
    hr = ID3D12GraphicsCommandList10_Reset(&list->ID3D12GraphicsCommandList_iface,
            &alloc->ID3D12CommandAllocator_iface, NULL);
    CHECK(SUCCEEDED(hr), "command list Reset(%d) failed: %08lx", (int)type, (unsigned long)hr);

    *out_alloc = alloc;
    return list;
}

static void init_mock_buffer(struct d3d12_resource *res, VkBuffer vk_buf, bool committed)
{
    extern CONST_VTBL struct ID3D12Resource2Vtbl d3d12_resource_vtbl;

    memset(res, 0, sizeof(*res));
    res->ID3D12Resource_iface.lpVtbl = &d3d12_resource_vtbl;
    res->desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    res->desc.Width = 4096;
    res->desc.Height = 1;
    res->desc.DepthOrArraySize = 1;
    res->desc.MipLevels = 1;
    res->flags = committed ? (VKD3D_RESOURCE_COMMITTED | VKD3D_RESOURCE_ALLOCATION) : 0;
    res->res.vk_buffer = vk_buf;
}

static void init_mock_texture(struct d3d12_resource *res, VkImage vk_img,
        const struct vkd3d_format *fmt, bool committed)
{
    extern CONST_VTBL struct ID3D12Resource2Vtbl d3d12_resource_vtbl;

    memset(res, 0, sizeof(*res));
    res->ID3D12Resource_iface.lpVtbl = &d3d12_resource_vtbl;
    res->desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    res->desc.Width = 64;
    res->desc.Height = 64;
    res->desc.DepthOrArraySize = 1;
    res->desc.MipLevels = 1;
    res->desc.Format = fmt->dxgi_format;
    res->desc.SampleDesc.Count = 1;
    res->desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    res->format = fmt;
    res->flags = committed ? (VKD3D_RESOURCE_COMMITTED | VKD3D_RESOURCE_ALLOCATION) : 0;
    res->res.vk_image = vk_img;
    res->common_layout = VK_IMAGE_LAYOUT_GENERAL;
}

static void check_gpu_only_aliasing_barrier_count(const char *label, VkQueueFlags queue_flags,
        unsigned int expected_barriers)
{
    CHECK(g_mock.barrier_calls == expected_barriers, "%s: expected %u vkCmdPipelineBarrier2, got %u",
            label, expected_barriers, g_mock.barrier_calls);
    CHECK(g_mock.last_memory_barrier_count == 1, "%s: expected 1 memory barrier, got %u",
            label, g_mock.last_memory_barrier_count);
    CHECK((g_mock.last_mem_src_stage & VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT) != 0,
            "%s: srcStageMask must include ALL_COMMANDS_BIT (got %#llx)",
            label, (unsigned long long)g_mock.last_mem_src_stage);
    CHECK((g_mock.last_mem_src_access & VK_ACCESS_2_MEMORY_WRITE_BIT) != 0,
            "%s: srcAccessMask must include MEMORY_WRITE_BIT (got %#llx)",
            label, (unsigned long long)g_mock.last_mem_src_access);
    CHECK((g_mock.last_mem_dst_stage & VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT) != 0,
            "%s: dstStageMask must include ALL_COMMANDS_BIT (got %#llx)",
            label, (unsigned long long)g_mock.last_mem_dst_stage);
    CHECK((g_mock.last_mem_dst_access & (VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT)) ==
            (VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT),
            "%s: dstAccessMask must include MEMORY_READ | MEMORY_WRITE (got %#llx)",
            label, (unsigned long long)g_mock.last_mem_dst_access);

    /* Never emit HOST_BIT / HOST_READ / HOST_WRITE on legacy ALIASING barriers. */
    CHECK(((g_mock.all_src_stages | g_mock.all_dst_stages) & VK_PIPELINE_STAGE_2_HOST_BIT) == 0,
            "%s: legacy ALIASING must NOT set VK_PIPELINE_STAGE_2_HOST_BIT (src=%#llx dst=%#llx)",
            label, (unsigned long long)g_mock.all_src_stages, (unsigned long long)g_mock.all_dst_stages);
    CHECK(((g_mock.all_src_access | g_mock.all_dst_access) &
            (VK_ACCESS_2_HOST_READ_BIT | VK_ACCESS_2_HOST_WRITE_BIT)) == 0,
            "%s: legacy ALIASING must NOT set HOST access flags (src=%#llx dst=%#llx)",
            label, (unsigned long long)g_mock.all_src_access, (unsigned long long)g_mock.all_dst_access);

    if (!(queue_flags & VK_QUEUE_GRAPHICS_BIT))
    {
        CHECK(((g_mock.all_src_stages | g_mock.all_dst_stages) & GRAPHICS_ONLY_STAGES) == 0,
                "%s: non-graphics queue must not emit graphics stages (src=%#llx dst=%#llx)",
                label, (unsigned long long)g_mock.all_src_stages, (unsigned long long)g_mock.all_dst_stages);
        CHECK(((g_mock.all_src_access | g_mock.all_dst_access) & GRAPHICS_ONLY_ACCESS) == 0,
                "%s: non-graphics queue must not emit graphics access (src=%#llx dst=%#llx)",
                label, (unsigned long long)g_mock.all_src_access, (unsigned long long)g_mock.all_dst_access);
    }

    if (!(queue_flags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)))
    {
        CHECK(((g_mock.all_src_stages | g_mock.all_dst_stages) & COMPUTE_ONLY_STAGES) == 0,
                "%s: copy queue must not emit compute stages (src=%#llx dst=%#llx)",
                label, (unsigned long long)g_mock.all_src_stages, (unsigned long long)g_mock.all_dst_stages);
        CHECK(((g_mock.all_src_access | g_mock.all_dst_access) & COMPUTE_OR_SHADER_ACCESS) == 0,
                "%s: copy queue must not emit shader/compute access (src=%#llx dst=%#llx)",
                label, (unsigned long long)g_mock.all_src_access, (unsigned long long)g_mock.all_dst_access);
    }
}

static void check_gpu_only_aliasing_barrier(const char *label, VkQueueFlags queue_flags)
{
    check_gpu_only_aliasing_barrier_count(label, queue_flags, 1);
}

static void test_committed_placed_and_null_aliasing(void)
{
    struct d3d12_device *device;
    struct d3d12_command_allocator *alloc = NULL;
    struct d3d12_command_list *list;
    struct d3d12_resource committed_buf, placed_buf, committed_tex, placed_tex_a, placed_tex_b;
    struct vkd3d_format rtv_fmt;
    D3D12_RESOURCE_BARRIER b;

    mock_reset();
    device = create_mock_device();
    list = create_mock_list(device, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc);

    memset(&rtv_fmt, 0, sizeof(rtv_fmt));
    rtv_fmt.dxgi_format = DXGI_FORMAT_R8G8B8A8_UNORM;
    rtv_fmt.vk_format = VK_FORMAT_R8G8B8A8_UNORM;
    rtv_fmt.vk_aspect_mask = VK_IMAGE_ASPECT_COLOR_BIT;
    rtv_fmt.byte_count = 4;

    init_mock_buffer(&committed_buf, (VkBuffer)(uintptr_t)0x3001u, true);
    init_mock_buffer(&placed_buf, (VkBuffer)(uintptr_t)0x3002u, false);
    init_mock_texture(&committed_tex, (VkImage)(uintptr_t)0x4001u, &rtv_fmt, true);
    init_mock_texture(&placed_tex_a, (VkImage)(uintptr_t)0x4002u, &rtv_fmt, false);
    init_mock_texture(&placed_tex_b, (VkImage)(uintptr_t)0x4003u, &rtv_fmt, false);

    /* 1. Committed -> Committed (previously silently dropped!). */
    mock_reset_barriers();
    memset(&b, 0, sizeof(b));
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_ALIASING;
    b.Aliasing.pResourceBefore = (ID3D12Resource *)&committed_buf.ID3D12Resource_iface;
    b.Aliasing.pResourceAfter = (ID3D12Resource *)&committed_tex.ID3D12Resource_iface;
    ID3D12GraphicsCommandList10_ResourceBarrier(&list->ID3D12GraphicsCommandList_iface, 1, &b);
    check_gpu_only_aliasing_barrier("committed_buf -> committed_tex", g_direct_qf.vk_queue_flags);

    /* 2. NULL -> Committed texture (engine-ddi single-resource aliasing pattern!). */
    mock_reset_barriers();
    b.Aliasing.pResourceBefore = NULL;
    b.Aliasing.pResourceAfter = (ID3D12Resource *)&committed_tex.ID3D12Resource_iface;
    ID3D12GraphicsCommandList10_ResourceBarrier(&list->ID3D12GraphicsCommandList_iface, 1, &b);
    check_gpu_only_aliasing_barrier("NULL -> committed_tex", g_direct_qf.vk_queue_flags);

    /* 3. Committed -> NULL. */
    mock_reset_barriers();
    b.Aliasing.pResourceBefore = (ID3D12Resource *)&committed_buf.ID3D12Resource_iface;
    b.Aliasing.pResourceAfter = NULL;
    ID3D12GraphicsCommandList10_ResourceBarrier(&list->ID3D12GraphicsCommandList_iface, 1, &b);
    check_gpu_only_aliasing_barrier("committed_buf -> NULL", g_direct_qf.vk_queue_flags);

    /* 4. Placed texture -> Placed texture (previously alias_dst_access was 0!). */
    mock_reset_barriers();
    b.Aliasing.pResourceBefore = (ID3D12Resource *)&placed_tex_a.ID3D12Resource_iface;
    b.Aliasing.pResourceAfter = (ID3D12Resource *)&placed_tex_b.ID3D12Resource_iface;
    ID3D12GraphicsCommandList10_ResourceBarrier(&list->ID3D12GraphicsCommandList_iface, 1, &b);
    check_gpu_only_aliasing_barrier("placed_tex_a -> placed_tex_b", g_direct_qf.vk_queue_flags);

    /* 5. NULL -> Placed texture (engine-ddi single-resource placed texture aliasing). */
    mock_reset_barriers();
    b.Aliasing.pResourceBefore = NULL;
    b.Aliasing.pResourceAfter = (ID3D12Resource *)&placed_tex_b.ID3D12Resource_iface;
    ID3D12GraphicsCommandList10_ResourceBarrier(&list->ID3D12GraphicsCommandList_iface, 1, &b);
    check_gpu_only_aliasing_barrier("NULL -> placed_tex", g_direct_qf.vk_queue_flags);

    /* 6. Placed buffer -> Placed texture. */
    mock_reset_barriers();
    b.Aliasing.pResourceBefore = (ID3D12Resource *)&placed_buf.ID3D12Resource_iface;
    b.Aliasing.pResourceAfter = (ID3D12Resource *)&placed_tex_a.ID3D12Resource_iface;
    ID3D12GraphicsCommandList10_ResourceBarrier(&list->ID3D12GraphicsCommandList_iface, 1, &b);
    check_gpu_only_aliasing_barrier("placed_buf -> placed_tex", g_direct_qf.vk_queue_flags);

    /* 7. NULL -> NULL. */
    mock_reset_barriers();
    b.Aliasing.pResourceBefore = NULL;
    b.Aliasing.pResourceAfter = NULL;
    ID3D12GraphicsCommandList10_ResourceBarrier(&list->ID3D12GraphicsCommandList_iface, 1, &b);
    check_gpu_only_aliasing_barrier("NULL -> NULL", g_direct_qf.vk_queue_flags);

    ID3D12GraphicsCommandList10_Release(&list->ID3D12GraphicsCommandList_iface);
    ID3D12CommandAllocator_Release(&alloc->ID3D12CommandAllocator_iface);
    free(device);
}

static void test_begin_end_flags_and_all_queues(void)
{
    static const struct
    {
        D3D12_COMMAND_LIST_TYPE type;
        const char *name;
        VkQueueFlags flags;
    } queues[] =
    {
        { D3D12_COMMAND_LIST_TYPE_DIRECT,  "DIRECT",  VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT },
        { D3D12_COMMAND_LIST_TYPE_COMPUTE, "COMPUTE", VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT },
        { D3D12_COMMAND_LIST_TYPE_COPY,    "COPY",    VK_QUEUE_TRANSFER_BIT },
    };
    static const struct
    {
        D3D12_RESOURCE_BARRIER_FLAGS flag;
        const char *name;
    } barrier_flags[] =
    {
        { D3D12_RESOURCE_BARRIER_FLAG_NONE,       "NONE" },
        { D3D12_RESOURCE_BARRIER_FLAG_BEGIN_ONLY, "BEGIN_ONLY" },
        { D3D12_RESOURCE_BARRIER_FLAG_END_ONLY,   "END_ONLY" },
    };
    struct d3d12_device *device;
    struct d3d12_resource committed_buf, placed_tex;
    struct vkd3d_format rtv_fmt;
    unsigned int qi, fi;

    mock_reset();
    device = create_mock_device();

    memset(&rtv_fmt, 0, sizeof(rtv_fmt));
    rtv_fmt.dxgi_format = DXGI_FORMAT_R8G8B8A8_UNORM;
    rtv_fmt.vk_format = VK_FORMAT_R8G8B8A8_UNORM;
    rtv_fmt.vk_aspect_mask = VK_IMAGE_ASPECT_COLOR_BIT;
    rtv_fmt.byte_count = 4;

    init_mock_buffer(&committed_buf, (VkBuffer)(uintptr_t)0x3101u, true);
    init_mock_texture(&placed_tex, (VkImage)(uintptr_t)0x4101u, &rtv_fmt, false);

    for (qi = 0; qi < ARRAY_SIZE(queues); qi++)
    {
        struct d3d12_command_allocator *alloc = NULL;
        struct d3d12_command_list *list = create_mock_list(device, queues[qi].type, &alloc);

        for (fi = 0; fi < ARRAY_SIZE(barrier_flags); fi++)
        {
            D3D12_RESOURCE_BARRIER b;
            char label[128];

            mock_reset_barriers();
            memset(&b, 0, sizeof(b));
            b.Type = D3D12_RESOURCE_BARRIER_TYPE_ALIASING;
            b.Flags = barrier_flags[fi].flag;
            b.Aliasing.pResourceBefore = NULL;
            b.Aliasing.pResourceAfter = (ID3D12Resource *)&committed_buf.ID3D12Resource_iface;
            snprintf(label, sizeof(label), "%s/%s committed_buf", queues[qi].name, barrier_flags[fi].name);
            ID3D12GraphicsCommandList10_ResourceBarrier(&list->ID3D12GraphicsCommandList_iface, 1, &b);
            check_gpu_only_aliasing_barrier(label, queues[qi].flags);

            mock_reset_barriers();
            b.Aliasing.pResourceBefore = NULL;
            b.Aliasing.pResourceAfter = (ID3D12Resource *)&placed_tex.ID3D12Resource_iface;
            snprintf(label, sizeof(label), "%s/%s placed_tex", queues[qi].name, barrier_flags[fi].name);
            ID3D12GraphicsCommandList10_ResourceBarrier(&list->ID3D12GraphicsCommandList_iface, 1, &b);
            check_gpu_only_aliasing_barrier(label, queues[qi].flags);
        }

        ID3D12GraphicsCommandList10_Release(&list->ID3D12GraphicsCommandList_iface);
        ID3D12CommandAllocator_Release(&alloc->ID3D12CommandAllocator_iface);
    }

    free(device);
}

static void test_batching_with_transitions(void)
{
    struct d3d12_device *device;
    struct d3d12_command_allocator *alloc = NULL;
    struct d3d12_command_list *list;
    struct d3d12_resource tex1, tex2, placed_tex;
    struct vkd3d_format rtv_fmt;
    D3D12_RESOURCE_BARRIER barriers[3];

    mock_reset();
    device = create_mock_device();
    list = create_mock_list(device, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc);

    memset(&rtv_fmt, 0, sizeof(rtv_fmt));
    rtv_fmt.dxgi_format = DXGI_FORMAT_R8G8B8A8_UNORM;
    rtv_fmt.vk_format = VK_FORMAT_R8G8B8A8_UNORM;
    rtv_fmt.vk_aspect_mask = VK_IMAGE_ASPECT_COLOR_BIT;
    rtv_fmt.byte_count = 4;

    init_mock_texture(&tex1, (VkImage)(uintptr_t)0x4201u, &rtv_fmt, true);
    init_mock_texture(&tex2, (VkImage)(uintptr_t)0x4202u, &rtv_fmt, true);
    init_mock_texture(&placed_tex, (VkImage)(uintptr_t)0x4203u, &rtv_fmt, false);

    memset(barriers, 0, sizeof(barriers));
    barriers[0].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barriers[0].Transition.pResource = (ID3D12Resource *)&tex1.ID3D12Resource_iface;
    barriers[0].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    barriers[0].Transition.StateBefore = D3D12_RESOURCE_STATE_RENDER_TARGET;
    barriers[0].Transition.StateAfter = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;

    barriers[1].Type = D3D12_RESOURCE_BARRIER_TYPE_ALIASING;
    barriers[1].Aliasing.pResourceBefore = NULL;
    barriers[1].Aliasing.pResourceAfter = (ID3D12Resource *)&placed_tex.ID3D12Resource_iface;

    barriers[2].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barriers[2].Transition.pResource = (ID3D12Resource *)&tex2.ID3D12Resource_iface;
    barriers[2].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    barriers[2].Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
    barriers[2].Transition.StateAfter = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;

    mock_reset_barriers();
    ID3D12GraphicsCommandList10_ResourceBarrier(&list->ID3D12GraphicsCommandList_iface, 3, barriers);

    CHECK(g_mock.barrier_calls == 1,
            "Batching: TRANSITION + ALIASING + TRANSITION must emit 1 vkCmdPipelineBarrier2, got %u",
            g_mock.barrier_calls);
    CHECK(g_mock.last_memory_barrier_count == 1 && g_mock.last_image_barrier_count == 2,
            "Batching: expected 1 memory barrier + 2 image barriers, got mem=%u img=%u",
            g_mock.last_memory_barrier_count, g_mock.last_image_barrier_count);
    CHECK((g_mock.last_mem_dst_access & (VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT)) ==
            (VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT),
            "Batching: memory barrier must invalidate dst caches (got %#llx)",
            (unsigned long long)g_mock.last_mem_dst_access);
    CHECK(((g_mock.all_src_stages | g_mock.all_dst_stages) & VK_PIPELINE_STAGE_2_HOST_BIT) == 0,
            "Batching: batched TRANSITION + ALIASING must NOT set HOST_BIT");

    ID3D12GraphicsCommandList10_Release(&list->ID3D12GraphicsCommandList_iface);
    ID3D12CommandAllocator_Release(&alloc->ID3D12CommandAllocator_iface);
    free(device);
}

static void test_deferred_clear_flush_on_aliasing(void)
{
    struct d3d12_device *device;
    struct d3d12_command_allocator *alloc = NULL;
    struct d3d12_command_list *list;
    struct d3d12_resource tex_before, tex_after;
    struct vkd3d_format rtv_fmt;
    struct vkd3d_view rtv_view_before, rtv_view_after;
    D3D12_RESOURCE_BARRIER b;

    mock_reset();
    device = create_mock_device();
    list = create_mock_list(device, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc);

    memset(&rtv_fmt, 0, sizeof(rtv_fmt));
    rtv_fmt.dxgi_format = DXGI_FORMAT_R32_FLOAT;
    rtv_fmt.vk_format = VK_FORMAT_R32_SFLOAT;
    rtv_fmt.vk_aspect_mask = VK_IMAGE_ASPECT_COLOR_BIT;
    rtv_fmt.byte_count = 4;

    init_mock_texture(&tex_before, (VkImage)(uintptr_t)0x4301u, &rtv_fmt, true);
    init_mock_texture(&tex_after, (VkImage)(uintptr_t)0x4302u, &rtv_fmt, false);

    memset(&rtv_view_before, 0, sizeof(rtv_view_before));
    rtv_view_before.refcount = 10;
    rtv_view_before.vk_image_view = (VkImageView)(uintptr_t)0x5301u;
    rtv_view_before.format = &rtv_fmt;
    rtv_view_before.info.texture.vk_view_type = VK_IMAGE_VIEW_TYPE_2D;
    rtv_view_before.info.texture.aspect_mask = VK_IMAGE_ASPECT_COLOR_BIT;
    rtv_view_before.info.texture.layer_count = 1;

    rtv_view_after = rtv_view_before;
    rtv_view_after.vk_image_view = (VkImageView)(uintptr_t)0x5302u;

    /* Pending clear on committed tex_before + ALIASING(tex_before, tex_after, BEGIN_ONLY). */
    list->deferred_clear_count = 1;
    memset(&list->deferred_clears[0], 0, sizeof(list->deferred_clears[0]));
    list->deferred_clears[0].resource = &tex_before;
    list->deferred_clears[0].view = &rtv_view_before;
    list->deferred_clears[0].clear_aspects = VK_IMAGE_ASPECT_COLOR_BIT;

    mock_reset_barriers();
    memset(&b, 0, sizeof(b));
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_ALIASING;
    b.Flags = D3D12_RESOURCE_BARRIER_FLAG_BEGIN_ONLY;
    b.Aliasing.pResourceBefore = (ID3D12Resource *)&tex_before.ID3D12Resource_iface;
    b.Aliasing.pResourceAfter = (ID3D12Resource *)&tex_after.ID3D12Resource_iface;
    ID3D12GraphicsCommandList10_ResourceBarrier(&list->ID3D12GraphicsCommandList_iface, 1, &b);

    CHECK(list->deferred_clear_count == 0, "ALIASING(BEGIN_ONLY) must flush deferred clear on before");
    CHECK(g_mock.begin_rendering_calls == 1 && g_mock.end_rendering_calls == 1 &&
            g_mock.max_rendering_depth == 1 && !g_mock.barrier_while_rendering,
            "Deferred clear flush must run cleanly outside barrier without nested RP");
    CHECK(g_mock.last_barrier_seq > g_mock.last_end_rendering_seq,
            "Barrier must follow flushed deferred clear EndRendering");
    check_gpu_only_aliasing_barrier("ALIASING(BEGIN_ONLY) + deferred clear", g_direct_qf.vk_queue_flags);

    /* Pending clear on tex_after + ALIASING(tex_before, tex_after, NONE). */
    list->deferred_clear_count = 1;
    memset(&list->deferred_clears[0], 0, sizeof(list->deferred_clears[0]));
    list->deferred_clears[0].resource = &tex_after;
    list->deferred_clears[0].view = &rtv_view_after;
    list->deferred_clears[0].clear_aspects = VK_IMAGE_ASPECT_COLOR_BIT;

    mock_reset_barriers();
    b.Flags = D3D12_RESOURCE_BARRIER_FLAG_NONE;
    ID3D12GraphicsCommandList10_ResourceBarrier(&list->ID3D12GraphicsCommandList_iface, 1, &b);
    CHECK(list->deferred_clear_count == 0, "ALIASING(NONE) must also flush deferred clear on after");
    CHECK(g_mock.last_barrier_seq > g_mock.last_end_rendering_seq,
            "Barrier must follow flushed deferred clear on after");
    /* Placed tex_after gets 1 pre-clear UNDEFINED->COLOR_ATTACHMENT activation barrier inside
     * flush_clears + 1 post-clear GPU-only aliasing barrier at barrier_batch_end. */
    check_gpu_only_aliasing_barrier_count("ALIASING(NONE) + deferred clear on after",
            g_direct_qf.vk_queue_flags, 2);

    ID3D12GraphicsCommandList10_Release(&list->ID3D12GraphicsCommandList_iface);
    ID3D12CommandAllocator_Release(&alloc->ID3D12CommandAllocator_iface);
    free(device);
}

static void test_enhanced_global_keeps_host_bit(void)
{
    static const D3D12_COMMAND_LIST_TYPE queue_types[] =
    {
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        D3D12_COMMAND_LIST_TYPE_COMPUTE,
        D3D12_COMMAND_LIST_TYPE_COPY,
    };
    struct d3d12_device *device;
    unsigned int qi;

    mock_reset();
    device = create_mock_device();

    for (qi = 0; qi < ARRAY_SIZE(queue_types); qi++)
    {
        struct d3d12_command_allocator *alloc = NULL;
        struct d3d12_command_list *list = create_mock_list(device, queue_types[qi], &alloc);
        D3D12_GLOBAL_BARRIER global;
        D3D12_BARRIER_GROUP group;

        memset(&global, 0, sizeof(global));
        global.SyncBefore = D3D12_BARRIER_SYNC_ALL;
        global.SyncAfter = D3D12_BARRIER_SYNC_ALL;
        global.AccessBefore = D3D12_BARRIER_ACCESS_COMMON;
        global.AccessAfter = D3D12_BARRIER_ACCESS_COMMON;

        memset(&group, 0, sizeof(group));
        group.Type = D3D12_BARRIER_TYPE_GLOBAL;
        group.NumBarriers = 1;
        group.pGlobalBarriers = &global;

        mock_reset_barriers();
        ID3D12GraphicsCommandList10_Barrier(&list->ID3D12GraphicsCommandList_iface, 1, &group);

        CHECK(g_mock.barrier_calls == 1,
                "Enhanced GLOBAL(SYNC_ALL, ACCESS_COMMON) queue %d must emit 1 barrier", (int)queue_types[qi]);
        CHECK((g_mock.last_mem_src_stage & VK_PIPELINE_STAGE_2_HOST_BIT) != 0 &&
                (g_mock.last_mem_dst_stage & VK_PIPELINE_STAGE_2_HOST_BIT) != 0,
                "BD-500 regression guard: Enhanced GLOBAL(SYNC_ALL, ACCESS_COMMON) queue %d must retain HOST_BIT",
                (int)queue_types[qi]);
        CHECK((g_mock.last_mem_src_access & VK_ACCESS_2_HOST_WRITE_BIT) != 0 &&
                (g_mock.last_mem_dst_access & VK_ACCESS_2_HOST_READ_BIT) != 0,
                "BD-500 regression guard: Enhanced GLOBAL(SYNC_ALL, ACCESS_COMMON) queue %d must retain HOST access",
                (int)queue_types[qi]);

        ID3D12GraphicsCommandList10_Release(&list->ID3D12GraphicsCommandList_iface);
        ID3D12CommandAllocator_Release(&alloc->ID3D12CommandAllocator_iface);
    }

    free(device);
}

int main(void)
{
    test_committed_placed_and_null_aliasing();
    test_begin_end_flags_and_all_queues();
    test_batching_with_transitions();
    test_deferred_clear_flush_on_aliasing();
    test_enhanced_global_keeps_host_bit();

    printf("aliasing_barrier_test: %u checks, %u failures\n", checks, failures);
    return failures ? 1 : 0;
}
