/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: LGPL-2.1-or-later
 *
 * Offline host unit tests for BD-560 (inline virtual query lifecycle across render passes):
 * 1. Interleaved EndQuery + ResolveQueryData across 2 render passes:
 *    Query A (OCCLUSION) and Query B (SO_STATISTICS_STREAM0) both span RP #1 and RP #2.
 *    After RP #2 ends, EndQuery(A) + ResolveQueryData(A) must NOT drain or gather
 *    Query B's RP #1 segment. EndQuery(B) must then push BOTH RP #1 and RP #2 segments
 *    atomically into pending_queries, and ResolveQueryData(B) must copy and link BOTH
 *    segments in cs_resolve_query's linked list.
 * 2. Multi-RP (3 render passes) with interleaved resolves on another heap:
 *    All 3 RP segments of Query B are emitted atomically on EndQuery(B) and linked together.
 * 3. Same (heap, index) reused twice (Begin..End..Begin..End..Resolve) without an
 *    intermediate ResolveQueryData: stale segments from the abandoned first lifetime
 *    are pruned on the second BeginQuery so only the second lifetime is gathered.
 * 4. Reset() and command list teardown with active multi-RP segments: clean reset, no leaks.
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

struct test_query_entry
{
    uint32_t dst_index;
    uint32_t src_index;
    uint32_t next;
};

struct test_copy_query_rec
{
    VkQueryPool pool;
    uint32_t first_query;
    uint32_t query_count;
};

struct test_gather_dispatch_rec
{
    VkDeviceAddress dst_va;
    uint32_t query_count;
};

static struct
{
    uint64_t next_handle;
    unsigned int begin_rendering_calls;
    unsigned int end_rendering_calls;

    unsigned int begin_query_calls;
    unsigned int end_query_calls;
    unsigned int begin_query_indexed_calls;
    unsigned int end_query_indexed_calls;

    struct test_copy_query_rec copy_recs[64];
    unsigned int copy_rec_count;

    struct test_query_entry uploaded_entries[64];
    unsigned int uploaded_entry_count;

    struct test_gather_dispatch_rec gather_dispatches[32];
    unsigned int gather_dispatch_count;
    struct vkd3d_query_gather_args last_push_args;
    bool have_last_push_args;

    unsigned int copy_buffer_calls;
} g_mock;

static void mock_reset(void)
{
    memset(&g_mock, 0, sizeof(g_mock));
    g_mock.next_handle = 0x6000u;
}

static void mock_reset_resolve_log(void)
{
    g_mock.copy_rec_count = 0;
    g_mock.uploaded_entry_count = 0;
    g_mock.gather_dispatch_count = 0;
    g_mock.have_last_push_args = false;
    g_mock.copy_buffer_calls = 0;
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

static VkResult VKAPI_CALL mock_vkCreateQueryPool(VkDevice device,
        const VkQueryPoolCreateInfo *pCreateInfo, const VkAllocationCallbacks *pAllocator,
        VkQueryPool *pQueryPool)
{
    (void)device; (void)pCreateInfo; (void)pAllocator;
    *pQueryPool = (VkQueryPool)(uintptr_t)(g_mock.next_handle++);
    return VK_SUCCESS;
}

static void VKAPI_CALL mock_vkDestroyQueryPool(VkDevice device, VkQueryPool pool,
        const VkAllocationCallbacks *pAllocator)
{
    (void)device; (void)pool; (void)pAllocator;
}

static void VKAPI_CALL mock_vkResetQueryPool(VkDevice device, VkQueryPool pool,
        uint32_t firstQuery, uint32_t queryCount)
{
    (void)device; (void)pool; (void)firstQuery; (void)queryCount;
}

static void VKAPI_CALL mock_vkCmdResetQueryPool(VkCommandBuffer cmd, VkQueryPool pool,
        uint32_t firstQuery, uint32_t queryCount)
{
    (void)cmd; (void)pool; (void)firstQuery; (void)queryCount;
}

static void VKAPI_CALL mock_vkCmdBeginQuery(VkCommandBuffer cmd, VkQueryPool pool,
        uint32_t query, VkQueryControlFlags flags)
{
    (void)cmd; (void)pool; (void)query; (void)flags;
    g_mock.begin_query_calls++;
}

static void VKAPI_CALL mock_vkCmdEndQuery(VkCommandBuffer cmd, VkQueryPool pool, uint32_t query)
{
    (void)cmd; (void)pool; (void)query;
    g_mock.end_query_calls++;
}

static void VKAPI_CALL mock_vkCmdBeginQueryIndexedEXT(VkCommandBuffer cmd, VkQueryPool pool,
        uint32_t query, VkQueryControlFlags flags, uint32_t index)
{
    (void)cmd; (void)pool; (void)query; (void)flags; (void)index;
    g_mock.begin_query_indexed_calls++;
}

static void VKAPI_CALL mock_vkCmdEndQueryIndexedEXT(VkCommandBuffer cmd, VkQueryPool pool,
        uint32_t query, uint32_t index)
{
    (void)cmd; (void)pool; (void)query; (void)index;
    g_mock.end_query_indexed_calls++;
}

static void VKAPI_CALL mock_vkCmdCopyQueryPoolResults(VkCommandBuffer cmd, VkQueryPool queryPool,
        uint32_t firstQuery, uint32_t queryCount, VkBuffer dstBuffer, VkDeviceSize dstOffset,
        VkDeviceSize stride, VkQueryResultFlags flags)
{
    (void)cmd; (void)dstBuffer; (void)dstOffset; (void)stride; (void)flags;
    if (g_mock.copy_rec_count < ARRAY_SIZE(g_mock.copy_recs))
    {
        struct test_copy_query_rec *rec = &g_mock.copy_recs[g_mock.copy_rec_count++];
        rec->pool = queryPool;
        rec->first_query = firstQuery;
        rec->query_count = queryCount;
    }
}

static void VKAPI_CALL mock_vkCmdUpdateBuffer(VkCommandBuffer cmd, VkBuffer dstBuffer,
        VkDeviceSize dstOffset, VkDeviceSize dataSize, const void *pData)
{
    unsigned int count = (unsigned int)(dataSize / sizeof(struct test_query_entry));
    unsigned int i;
    const struct test_query_entry *entries = pData;

    (void)cmd; (void)dstBuffer; (void)dstOffset;
    for (i = 0; i < count && g_mock.uploaded_entry_count < ARRAY_SIZE(g_mock.uploaded_entries); i++)
        g_mock.uploaded_entries[g_mock.uploaded_entry_count++] = entries[i];
}

static void VKAPI_CALL mock_vkCmdBindPipeline(VkCommandBuffer cmd,
        VkPipelineBindPoint bindPoint, VkPipeline pipeline)
{
    (void)cmd; (void)bindPoint; (void)pipeline;
}

static void VKAPI_CALL mock_vkCmdPushConstants(VkCommandBuffer cmd, VkPipelineLayout layout,
        VkShaderStageFlags stageFlags, uint32_t offset, uint32_t size, const void *pValues)
{
    (void)cmd; (void)layout; (void)stageFlags; (void)offset;
    if (size == sizeof(struct vkd3d_query_gather_args))
    {
        memcpy(&g_mock.last_push_args, pValues, sizeof(g_mock.last_push_args));
        g_mock.have_last_push_args = true;
    }
}

static void VKAPI_CALL mock_vkCmdDispatch(VkCommandBuffer cmd, uint32_t x, uint32_t y, uint32_t z)
{
    (void)cmd; (void)x; (void)y; (void)z;
    if (g_mock.have_last_push_args &&
            g_mock.gather_dispatch_count < ARRAY_SIZE(g_mock.gather_dispatches))
    {
        struct test_gather_dispatch_rec *rec =
                &g_mock.gather_dispatches[g_mock.gather_dispatch_count++];
        rec->dst_va = g_mock.last_push_args.dst_va;
        rec->query_count = g_mock.last_push_args.query_count;
    }
}

static void VKAPI_CALL mock_vkCmdCopyBuffer2(VkCommandBuffer cmd, const VkCopyBufferInfo2 *pInfo)
{
    (void)cmd; (void)pInfo;
    g_mock.copy_buffer_calls++;
}

static void VKAPI_CALL mock_vkCmdPipelineBarrier2(VkCommandBuffer cmd, const VkDependencyInfo *pDep)
{
    (void)cmd; (void)pDep;
}

static void VKAPI_CALL mock_vkCmdSetViewportWithCount(VkCommandBuffer cmd,
        uint32_t count, const VkViewport *viewports)
{
    (void)cmd; (void)count; (void)viewports;
}

static void VKAPI_CALL mock_vkCmdSetScissorWithCount(VkCommandBuffer cmd,
        uint32_t count, const VkRect2D *scissors)
{
    (void)cmd; (void)count; (void)scissors;
}

static void VKAPI_CALL mock_vkCmdSetPrimitiveTopology(VkCommandBuffer cmd, VkPrimitiveTopology topo)
{
    (void)cmd; (void)topo;
}

static void VKAPI_CALL mock_vkCmdBeginRendering(VkCommandBuffer cmd, const VkRenderingInfo *pInfo)
{
    (void)cmd; (void)pInfo;
    g_mock.begin_rendering_calls++;
}

static void VKAPI_CALL mock_vkCmdEndRendering(VkCommandBuffer cmd)
{
    (void)cmd;
    g_mock.end_rendering_calls++;
}

static void VKAPI_CALL mock_vkCmdDraw(VkCommandBuffer cmd, uint32_t vc, uint32_t ic,
        uint32_t fv, uint32_t fi)
{
    (void)cmd; (void)vc; (void)ic; (void)fv; (void)fi;
}

static struct vkd3d_queue_family_info g_direct_qf;

static struct d3d12_device *create_mock_device(void)
{
    struct d3d12_device *device = calloc(1, sizeof(*device));

    device->refcount = 1;
    device->vk_device = (VkDevice)(uintptr_t)0x1111u;

    device->device_info.properties2.properties.limits.maxFramebufferWidth = 16384;
    device->device_info.properties2.properties.limits.maxFramebufferHeight = 16384;
    device->device_info.properties2.properties.limits.maxFramebufferLayers = 2048;
    device->device_info.properties2.properties.limits.minStorageBufferOffsetAlignment = 16;
    device->vk_info.device_limits = device->device_info.properties2.properties.limits;
    device->vk_info.EXT_transform_feedback = true;

    device->meta_ops.query.vk_gather_pipeline_layout = (VkPipelineLayout)(uintptr_t)0xA001u;
    device->meta_ops.query.vk_gather_occlusion_pipeline = (VkPipeline)(uintptr_t)0xA002u;
    device->meta_ops.query.vk_gather_so_statistics_pipeline = (VkPipeline)(uintptr_t)0xA003u;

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
    device->vk_procs.vkCreateQueryPool = mock_vkCreateQueryPool;
    device->vk_procs.vkDestroyQueryPool = mock_vkDestroyQueryPool;
    device->vk_procs.vkResetQueryPool = mock_vkResetQueryPool;
    device->vk_procs.vkCmdResetQueryPool = mock_vkCmdResetQueryPool;
    device->vk_procs.vkCmdBeginQuery = mock_vkCmdBeginQuery;
    device->vk_procs.vkCmdEndQuery = mock_vkCmdEndQuery;
    device->vk_procs.vkCmdBeginQueryIndexedEXT = mock_vkCmdBeginQueryIndexedEXT;
    device->vk_procs.vkCmdEndQueryIndexedEXT = mock_vkCmdEndQueryIndexedEXT;
    device->vk_procs.vkCmdCopyQueryPoolResults = mock_vkCmdCopyQueryPoolResults;
    device->vk_procs.vkCmdUpdateBuffer = mock_vkCmdUpdateBuffer;
    device->vk_procs.vkCmdBindPipeline = mock_vkCmdBindPipeline;
    device->vk_procs.vkCmdPushConstants = mock_vkCmdPushConstants;
    device->vk_procs.vkCmdDispatch = mock_vkCmdDispatch;
    device->vk_procs.vkCmdCopyBuffer2 = mock_vkCmdCopyBuffer2;
    device->vk_procs.vkCmdPipelineBarrier2 = mock_vkCmdPipelineBarrier2;
    device->vk_procs.vkCmdSetViewportWithCount = mock_vkCmdSetViewportWithCount;
    device->vk_procs.vkCmdSetScissorWithCount = mock_vkCmdSetScissorWithCount;
    device->vk_procs.vkCmdSetPrimitiveTopology = mock_vkCmdSetPrimitiveTopology;
    device->vk_procs.vkCmdBeginRendering = mock_vkCmdBeginRendering;
    device->vk_procs.vkCmdEndRendering = mock_vkCmdEndRendering;
    device->vk_procs.vkCmdDraw = mock_vkCmdDraw;

    return device;
}

static void init_mock_pso(struct d3d12_pipeline_state *pso, struct d3d12_device *device)
{
    extern CONST_VTBL struct ID3D12PipelineStateVtbl d3d12_pipeline_state_vtbl;

    memset(pso, 0, sizeof(*pso));
    pso->ID3D12PipelineState_iface.lpVtbl = &d3d12_pipeline_state_vtbl;
    pso->device = device;
    pso->pipeline_type = VKD3D_PIPELINE_TYPE_GRAPHICS;
    pso->graphics.pipeline = (VkPipeline)(uintptr_t)0x9100u;
    pso->graphics.stage_flags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    pso->graphics.ms_desc.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    pso->graphics.pipeline_dynamic_states = VKD3D_DYNAMIC_STATE_VIEWPORT |
            VKD3D_DYNAMIC_STATE_SCISSOR | VKD3D_DYNAMIC_STATE_TOPOLOGY;
}

static void init_mock_query_heap(struct d3d12_query_heap *heap, struct d3d12_device *device,
        D3D12_QUERY_HEAP_TYPE type, UINT count, VkBuffer vk_buf, VkDeviceAddress va)
{
    extern CONST_VTBL struct ID3D12QueryHeapVtbl d3d12_query_heap_vtbl;

    memset(heap, 0, sizeof(*heap));
    heap->ID3D12QueryHeap_iface.lpVtbl = &d3d12_query_heap_vtbl;
    heap->refcount = 1;
    heap->device = device;
    heap->desc.Type = type;
    heap->desc.Count = count;
    heap->vk_buffer = vk_buf;
    heap->va = va;
    heap->initialized = 1;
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

static void end_render_pass_via_uav_barrier(struct d3d12_command_list *list)
{
    D3D12_RESOURCE_BARRIER b;

    memset(&b, 0, sizeof(b));
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    b.UAV.pResource = NULL;
    ID3D12GraphicsCommandList10_ResourceBarrier(&list->ID3D12GraphicsCommandList_iface, 1, &b);
}

static unsigned int count_uploaded_chain_length(uint32_t target_dst_index)
{
    unsigned int i, len = 0;
    uint32_t cur = ~0u;

    for (i = 0; i < g_mock.uploaded_entry_count; i++)
    {
        if (g_mock.uploaded_entries[i].dst_index == target_dst_index)
        {
            cur = i;
            break;
        }
    }
    while (cur != ~0u && cur < g_mock.uploaded_entry_count && len <= g_mock.uploaded_entry_count)
    {
        len++;
        cur = g_mock.uploaded_entries[cur].next;
    }
    return len;
}

static unsigned int count_dispatches_for_heap(VkDeviceAddress heap_va)
{
    unsigned int i, n = 0;
    for (i = 0; i < g_mock.gather_dispatch_count; i++)
        if (g_mock.gather_dispatches[i].dst_va == heap_va)
            n++;
    return n;
}

static unsigned int total_copied_queries(void)
{
    unsigned int i, n = 0;
    for (i = 0; i < g_mock.copy_rec_count; i++)
        n += g_mock.copy_recs[i].query_count;
    return n;
}

static void setup_list_with_scratch(struct d3d12_device *device,
        struct d3d12_command_allocator **out_alloc,
        struct d3d12_command_list **out_list,
        struct vkd3d_scratch_buffer *scratch)
{
    struct d3d12_command_allocator *alloc = NULL;
    struct d3d12_command_list *list = NULL;
    HRESULT hr;

    hr = d3d12_command_allocator_create(device, D3D12_COMMAND_LIST_TYPE_DIRECT, 0, &alloc);
    CHECK(SUCCEEDED(hr) && alloc != NULL, "d3d12_command_allocator_create failed");
    hr = d3d12_command_list_create(device, 0, D3D12_COMMAND_LIST_TYPE_DIRECT, &list);
    CHECK(SUCCEEDED(hr) && list != NULL, "d3d12_command_list_create failed");
    hr = ID3D12GraphicsCommandList10_Reset(&list->ID3D12GraphicsCommandList_iface,
            &alloc->ID3D12CommandAllocator_iface, NULL);
    CHECK(SUCCEEDED(hr), "command list Reset failed");

    memset(scratch, 0, sizeof(*scratch));
    scratch->allocation.resource.vk_buffer = (VkBuffer)(uintptr_t)0x7700u;
    scratch->allocation.resource.va = 0x70000000ull;
    scratch->allocation.resource.size = 65536;
    scratch->allocation.device_allocation.vk_memory_type = 0;
    alloc->scratch_pools[VKD3D_SCRATCH_POOL_KIND_DEVICE_STORAGE].scratch_buffers = scratch;
    alloc->scratch_pools[VKD3D_SCRATCH_POOL_KIND_DEVICE_STORAGE].scratch_buffer_count = 1;
    alloc->scratch_pools[VKD3D_SCRATCH_POOL_KIND_DEVICE_STORAGE].scratch_buffers_size = 1;

    *out_alloc = alloc;
    *out_list = list;
}

static void teardown_list_with_scratch(struct d3d12_command_allocator *alloc,
        struct d3d12_command_list *list)
{
    alloc->scratch_pools[VKD3D_SCRATCH_POOL_KIND_DEVICE_STORAGE].scratch_buffers = NULL;
    alloc->scratch_pools[VKD3D_SCRATCH_POOL_KIND_DEVICE_STORAGE].scratch_buffer_count = 0;
    alloc->scratch_pools[VKD3D_SCRATCH_POOL_KIND_DEVICE_STORAGE].scratch_buffers_size = 0;
    ID3D12GraphicsCommandList10_Release(&list->ID3D12GraphicsCommandList_iface);
    ID3D12CommandAllocator_Release(&alloc->ID3D12CommandAllocator_iface);
}

static void test_interleaved_two_rp_resolve(void)
{
    struct d3d12_device *device;
    struct d3d12_command_allocator *alloc = NULL;
    struct d3d12_command_list *list = NULL;
    struct vkd3d_scratch_buffer scratch;
    struct d3d12_pipeline_state pso;
    struct d3d12_query_heap occ_heap, so_heap;
    struct d3d12_resource dst_buf;

    mock_reset();
    device = create_mock_device();
    setup_list_with_scratch(device, &alloc, &list, &scratch);
    init_mock_pso(&pso, device);
    init_mock_query_heap(&occ_heap, device, D3D12_QUERY_HEAP_TYPE_OCCLUSION, 16,
            (VkBuffer)(uintptr_t)0x8001u, 0x10000000ull);
    init_mock_query_heap(&so_heap, device, D3D12_QUERY_HEAP_TYPE_SO_STATISTICS, 16,
            (VkBuffer)(uintptr_t)0x8002u, 0x20000000ull);
    init_mock_buffer(&dst_buf, (VkBuffer)(uintptr_t)0x8010u, 4096);

    ID3D12GraphicsCommandList10_SetPipelineState(&list->ID3D12GraphicsCommandList_iface,
            &pso.ID3D12PipelineState_iface);
    ID3D12GraphicsCommandList10_IASetPrimitiveTopology(&list->ID3D12GraphicsCommandList_iface,
            D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

    /* Begin Query A (OCCLUSION[0]) and Query B (SO_STATISTICS_STREAM0[0]). */
    ID3D12GraphicsCommandList10_BeginQuery(&list->ID3D12GraphicsCommandList_iface,
            &occ_heap.ID3D12QueryHeap_iface, D3D12_QUERY_TYPE_OCCLUSION, 0);
    ID3D12GraphicsCommandList10_BeginQuery(&list->ID3D12GraphicsCommandList_iface,
            &so_heap.ID3D12QueryHeap_iface, D3D12_QUERY_TYPE_SO_STATISTICS_STREAM0, 0);

    /* Render Pass #1 -> end RP #1 -> Render Pass #2 -> end RP #2 (both queries still active). */
    ID3D12GraphicsCommandList10_DrawInstanced(&list->ID3D12GraphicsCommandList_iface, 6, 1, 0, 0);
    end_render_pass_via_uav_barrier(list);
    ID3D12GraphicsCommandList10_DrawInstanced(&list->ID3D12GraphicsCommandList_iface, 3, 1, 0, 0);
    end_render_pass_via_uav_barrier(list);

    /* Invariant: pending_queries must be EMPTY while both queries are still active! */
    CHECK(list->active_queries_count == 2 && list->pending_queries_count == 0,
            "Test 1: pending_queries must stay empty (%zu) while queries span RP #1 and RP #2",
            list->pending_queries_count);

    /* EndQuery(A) + ResolveQueryData(A) while Query B is STILL ACTIVE. */
    mock_reset_resolve_log();
    ID3D12GraphicsCommandList10_EndQuery(&list->ID3D12GraphicsCommandList_iface,
            &occ_heap.ID3D12QueryHeap_iface, D3D12_QUERY_TYPE_OCCLUSION, 0);
    CHECK(list->active_queries_count == 1 && list->pending_queries_count == 2,
            "Test 1: EndQuery(A) must emit both RP segments of A atomically (got %zu)",
            list->pending_queries_count);

    ID3D12GraphicsCommandList10_ResolveQueryData(&list->ID3D12GraphicsCommandList_iface,
            &occ_heap.ID3D12QueryHeap_iface, D3D12_QUERY_TYPE_OCCLUSION, 0, 1,
            (ID3D12Resource *)&dst_buf.ID3D12Resource_iface, 0);
    CHECK(list->pending_queries_count == 0 && list->active_queries_count == 1,
            "Test 1: ResolveQueryData(A) must drain A while leaving B active");
    CHECK(count_dispatches_for_heap(occ_heap.va) == 1 &&
            count_dispatches_for_heap(so_heap.va) == 0 &&
            total_copied_queries() == 2 &&
            count_uploaded_chain_length(0) == 2,
            "Test 1: ResolveQueryData(A) must gather ONLY A's 2 segments and NEVER touch SO heap (so_dispatches=%u, copied=%u)",
            count_dispatches_for_heap(so_heap.va), total_copied_queries());

    /* Now EndQuery(B) + ResolveQueryData(B): BOTH RP #1 and RP #2 segments of B must be gathered together! */
    mock_reset_resolve_log();
    ID3D12GraphicsCommandList10_EndQuery(&list->ID3D12GraphicsCommandList_iface,
            &so_heap.ID3D12QueryHeap_iface, D3D12_QUERY_TYPE_SO_STATISTICS_STREAM0, 0);
    CHECK(list->active_queries_count == 0 && list->active_query_segments_count == 0 &&
            list->pending_queries_count == 2,
            "Test 1: EndQuery(B) must push BOTH RP #1 and RP #2 segments of B and reset segment pool (got pending=%zu, segs=%zu)",
            list->pending_queries_count, list->active_query_segments_count);

    ID3D12GraphicsCommandList10_ResolveQueryData(&list->ID3D12GraphicsCommandList_iface,
            &so_heap.ID3D12QueryHeap_iface, D3D12_QUERY_TYPE_SO_STATISTICS_STREAM0, 0, 1,
            (ID3D12Resource *)&dst_buf.ID3D12Resource_iface, 64);
    CHECK(list->pending_queries_count == 0 &&
            count_dispatches_for_heap(so_heap.va) == 1 &&
            count_dispatches_for_heap(occ_heap.va) == 0 &&
            total_copied_queries() == 2 &&
            count_uploaded_chain_length(0) == 2,
            "Test 1: ResolveQueryData(B) must copy and sum BOTH RP segments of B (copied=%u, chain=%u)",
            total_copied_queries(), count_uploaded_chain_length(0));

    teardown_list_with_scratch(alloc, list);
    free(device);
}

static void test_three_rp_with_interleaved_resolves(void)
{
    struct d3d12_device *device;
    struct d3d12_command_allocator *alloc = NULL;
    struct d3d12_command_list *list = NULL;
    struct vkd3d_scratch_buffer scratch;
    struct d3d12_pipeline_state pso;
    struct d3d12_query_heap occ_heap, so_heap;
    struct d3d12_resource dst_buf;

    mock_reset();
    device = create_mock_device();
    setup_list_with_scratch(device, &alloc, &list, &scratch);
    init_mock_pso(&pso, device);
    init_mock_query_heap(&occ_heap, device, D3D12_QUERY_HEAP_TYPE_OCCLUSION, 16,
            (VkBuffer)(uintptr_t)0x8021u, 0x30000000ull);
    init_mock_query_heap(&so_heap, device, D3D12_QUERY_HEAP_TYPE_SO_STATISTICS, 16,
            (VkBuffer)(uintptr_t)0x8022u, 0x40000000ull);
    init_mock_buffer(&dst_buf, (VkBuffer)(uintptr_t)0x8023u, 4096);

    ID3D12GraphicsCommandList10_SetPipelineState(&list->ID3D12GraphicsCommandList_iface,
            &pso.ID3D12PipelineState_iface);
    ID3D12GraphicsCommandList10_IASetPrimitiveTopology(&list->ID3D12GraphicsCommandList_iface,
            D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

    /* Start long-lived SO query[3] across 3 render passes, with an OCCLUSION resolve after RP #1 and RP #2. */
    ID3D12GraphicsCommandList10_BeginQuery(&list->ID3D12GraphicsCommandList_iface,
            &so_heap.ID3D12QueryHeap_iface, D3D12_QUERY_TYPE_SO_STATISTICS_STREAM0, 3);

    /* RP #1 */
    ID3D12GraphicsCommandList10_BeginQuery(&list->ID3D12GraphicsCommandList_iface,
            &occ_heap.ID3D12QueryHeap_iface, D3D12_QUERY_TYPE_OCCLUSION, 0);
    ID3D12GraphicsCommandList10_DrawInstanced(&list->ID3D12GraphicsCommandList_iface, 3, 1, 0, 0);
    end_render_pass_via_uav_barrier(list);
    ID3D12GraphicsCommandList10_EndQuery(&list->ID3D12GraphicsCommandList_iface,
            &occ_heap.ID3D12QueryHeap_iface, D3D12_QUERY_TYPE_OCCLUSION, 0);
    mock_reset_resolve_log();
    ID3D12GraphicsCommandList10_ResolveQueryData(&list->ID3D12GraphicsCommandList_iface,
            &occ_heap.ID3D12QueryHeap_iface, D3D12_QUERY_TYPE_OCCLUSION, 0, 1,
            (ID3D12Resource *)&dst_buf.ID3D12Resource_iface, 0);
    CHECK(count_dispatches_for_heap(so_heap.va) == 0 && total_copied_queries() == 1,
            "Test 2: Resolve after RP #1 must not touch active SO query");

    /* RP #2 */
    ID3D12GraphicsCommandList10_BeginQuery(&list->ID3D12GraphicsCommandList_iface,
            &occ_heap.ID3D12QueryHeap_iface, D3D12_QUERY_TYPE_OCCLUSION, 1);
    ID3D12GraphicsCommandList10_DrawInstanced(&list->ID3D12GraphicsCommandList_iface, 3, 1, 0, 0);
    end_render_pass_via_uav_barrier(list);
    ID3D12GraphicsCommandList10_EndQuery(&list->ID3D12GraphicsCommandList_iface,
            &occ_heap.ID3D12QueryHeap_iface, D3D12_QUERY_TYPE_OCCLUSION, 1);
    mock_reset_resolve_log();
    ID3D12GraphicsCommandList10_ResolveQueryData(&list->ID3D12GraphicsCommandList_iface,
            &occ_heap.ID3D12QueryHeap_iface, D3D12_QUERY_TYPE_OCCLUSION, 1, 1,
            (ID3D12Resource *)&dst_buf.ID3D12Resource_iface, 8);
    CHECK(count_dispatches_for_heap(so_heap.va) == 0 && total_copied_queries() == 1,
            "Test 2: Resolve after RP #2 must not touch active SO query");

    /* RP #3 -> EndQuery(SO[3]) inside RP #3 -> end RP #3 -> ResolveQueryData(SO[3]). */
    ID3D12GraphicsCommandList10_DrawInstanced(&list->ID3D12GraphicsCommandList_iface, 3, 1, 0, 0);
    mock_reset_resolve_log();
    ID3D12GraphicsCommandList10_EndQuery(&list->ID3D12GraphicsCommandList_iface,
            &so_heap.ID3D12QueryHeap_iface, D3D12_QUERY_TYPE_SO_STATISTICS_STREAM0, 3);
    CHECK(list->active_queries_count == 0 && list->active_query_segments_count == 0 &&
            list->pending_queries_count == 3,
            "Test 2: EndQuery(SO[3]) after 3 RPs must push all 3 segments atomically and reset segment pool (got pending=%zu, segs=%zu)",
            list->pending_queries_count, list->active_query_segments_count);

    end_render_pass_via_uav_barrier(list);
    ID3D12GraphicsCommandList10_ResolveQueryData(&list->ID3D12GraphicsCommandList_iface,
            &so_heap.ID3D12QueryHeap_iface, D3D12_QUERY_TYPE_SO_STATISTICS_STREAM0, 3, 1,
            (ID3D12Resource *)&dst_buf.ID3D12Resource_iface, 64);
    CHECK(count_dispatches_for_heap(so_heap.va) == 1 &&
            total_copied_queries() == 3 &&
            count_uploaded_chain_length(3) == 3,
            "Test 2: ResolveQueryData(SO[3]) must copy and link all 3 RP segments (copied=%u, chain=%u)",
            total_copied_queries(), count_uploaded_chain_length(3));

    teardown_list_with_scratch(alloc, list);
    free(device);
}

static void test_same_query_reused_without_resolve(void)
{
    struct d3d12_device *device;
    struct d3d12_command_allocator *alloc = NULL;
    struct d3d12_command_list *list = NULL;
    struct vkd3d_scratch_buffer scratch;
    struct d3d12_pipeline_state pso;
    struct d3d12_query_heap so_heap;
    struct d3d12_resource dst_buf;

    mock_reset();
    device = create_mock_device();
    setup_list_with_scratch(device, &alloc, &list, &scratch);
    init_mock_pso(&pso, device);
    init_mock_query_heap(&so_heap, device, D3D12_QUERY_HEAP_TYPE_SO_STATISTICS, 16,
            (VkBuffer)(uintptr_t)0x8030u, 0x50000000ull);
    init_mock_buffer(&dst_buf, (VkBuffer)(uintptr_t)0x8031u, 4096);

    ID3D12GraphicsCommandList10_SetPipelineState(&list->ID3D12GraphicsCommandList_iface,
            &pso.ID3D12PipelineState_iface);
    ID3D12GraphicsCommandList10_IASetPrimitiveTopology(&list->ID3D12GraphicsCommandList_iface,
            D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

    /* Lifetime 1 on (so_heap, 2): spans 2 RPs, ended without ResolveQueryData. */
    ID3D12GraphicsCommandList10_BeginQuery(&list->ID3D12GraphicsCommandList_iface,
            &so_heap.ID3D12QueryHeap_iface, D3D12_QUERY_TYPE_SO_STATISTICS_STREAM0, 2);
    ID3D12GraphicsCommandList10_DrawInstanced(&list->ID3D12GraphicsCommandList_iface, 3, 1, 0, 0);
    end_render_pass_via_uav_barrier(list);
    ID3D12GraphicsCommandList10_DrawInstanced(&list->ID3D12GraphicsCommandList_iface, 3, 1, 0, 0);
    end_render_pass_via_uav_barrier(list);
    ID3D12GraphicsCommandList10_EndQuery(&list->ID3D12GraphicsCommandList_iface,
            &so_heap.ID3D12QueryHeap_iface, D3D12_QUERY_TYPE_SO_STATISTICS_STREAM0, 2);
    CHECK(list->pending_queries_count == 2,
            "Test 3: first lifetime should have 2 pending segments");

    /* Lifetime 2 on SAME (so_heap, 2): must prune the 2 stale segments from lifetime 1! */
    ID3D12GraphicsCommandList10_BeginQuery(&list->ID3D12GraphicsCommandList_iface,
            &so_heap.ID3D12QueryHeap_iface, D3D12_QUERY_TYPE_SO_STATISTICS_STREAM0, 2);
    CHECK(list->pending_queries_count == 0,
            "Test 3: second BeginQuery on same (heap, index) must prune stale pending segments (got %zu)",
            list->pending_queries_count);

    ID3D12GraphicsCommandList10_DrawInstanced(&list->ID3D12GraphicsCommandList_iface, 3, 1, 0, 0);
    end_render_pass_via_uav_barrier(list);
    ID3D12GraphicsCommandList10_EndQuery(&list->ID3D12GraphicsCommandList_iface,
            &so_heap.ID3D12QueryHeap_iface, D3D12_QUERY_TYPE_SO_STATISTICS_STREAM0, 2);
    CHECK(list->pending_queries_count == 1,
            "Test 3: second lifetime (1 RP) should leave exactly 1 pending segment (got %zu)",
            list->pending_queries_count);

    mock_reset_resolve_log();
    ID3D12GraphicsCommandList10_ResolveQueryData(&list->ID3D12GraphicsCommandList_iface,
            &so_heap.ID3D12QueryHeap_iface, D3D12_QUERY_TYPE_SO_STATISTICS_STREAM0, 2, 1,
            (ID3D12Resource *)&dst_buf.ID3D12Resource_iface, 0);
    CHECK(total_copied_queries() == 1 && count_uploaded_chain_length(2) == 1,
            "Test 3: ResolveQueryData must gather ONLY the 1 segment from the second lifetime (copied=%u, chain=%u)",
            total_copied_queries(), count_uploaded_chain_length(2));

    teardown_list_with_scratch(alloc, list);
    free(device);
}

static void test_reset_and_teardown_with_active_segments(void)
{
    struct d3d12_device *device;
    struct d3d12_command_allocator *alloc = NULL;
    struct d3d12_command_list *list = NULL;
    struct vkd3d_scratch_buffer scratch;
    struct d3d12_pipeline_state pso;
    struct d3d12_query_heap so_heap;
    HRESULT hr;

    mock_reset();
    device = create_mock_device();
    setup_list_with_scratch(device, &alloc, &list, &scratch);
    init_mock_pso(&pso, device);
    init_mock_query_heap(&so_heap, device, D3D12_QUERY_HEAP_TYPE_SO_STATISTICS, 16,
            (VkBuffer)(uintptr_t)0x8040u, 0x60000000ull);

    ID3D12GraphicsCommandList10_SetPipelineState(&list->ID3D12GraphicsCommandList_iface,
            &pso.ID3D12PipelineState_iface);
    ID3D12GraphicsCommandList10_IASetPrimitiveTopology(&list->ID3D12GraphicsCommandList_iface,
            D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

    /* Accumulate active segments across 2 RPs, then Close + Reset without EndQuery. */
    ID3D12GraphicsCommandList10_BeginQuery(&list->ID3D12GraphicsCommandList_iface,
            &so_heap.ID3D12QueryHeap_iface, D3D12_QUERY_TYPE_SO_STATISTICS_STREAM0, 0);
    ID3D12GraphicsCommandList10_DrawInstanced(&list->ID3D12GraphicsCommandList_iface, 3, 1, 0, 0);
    end_render_pass_via_uav_barrier(list);
    ID3D12GraphicsCommandList10_DrawInstanced(&list->ID3D12GraphicsCommandList_iface, 3, 1, 0, 0);
    end_render_pass_via_uav_barrier(list);

    hr = ID3D12GraphicsCommandList10_Close(&list->ID3D12GraphicsCommandList_iface);
    CHECK(SUCCEEDED(hr), "Test 4: Close succeeded");

    hr = ID3D12GraphicsCommandList10_Reset(&list->ID3D12GraphicsCommandList_iface,
            &alloc->ID3D12CommandAllocator_iface, NULL);
    CHECK(SUCCEEDED(hr) && list->active_queries_count == 0 &&
            list->active_query_segments_count == 0 && list->pending_queries_count == 0,
            "Test 4: Reset must clear active_queries, active_query_segments, and pending_queries");

    /* Record another multi-RP query and Release directly (tests cleanup free path). */
    ID3D12GraphicsCommandList10_SetPipelineState(&list->ID3D12GraphicsCommandList_iface,
            &pso.ID3D12PipelineState_iface);
    ID3D12GraphicsCommandList10_IASetPrimitiveTopology(&list->ID3D12GraphicsCommandList_iface,
            D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    ID3D12GraphicsCommandList10_BeginQuery(&list->ID3D12GraphicsCommandList_iface,
            &so_heap.ID3D12QueryHeap_iface, D3D12_QUERY_TYPE_SO_STATISTICS_STREAM0, 1);
    ID3D12GraphicsCommandList10_DrawInstanced(&list->ID3D12GraphicsCommandList_iface, 3, 1, 0, 0);
    end_render_pass_via_uav_barrier(list);
    ID3D12GraphicsCommandList10_DrawInstanced(&list->ID3D12GraphicsCommandList_iface, 3, 1, 0, 0);

    teardown_list_with_scratch(alloc, list);
    free(device);
}

int main(void)
{
    test_interleaved_two_rp_resolve();
    test_three_rp_with_interleaved_resolves();
    test_same_query_reused_without_resolve();
    test_reset_and_teardown_with_active_segments();

    printf("inline_query_lifecycle_test: %u checks, %u failures\n", checks, failures);
    return failures ? 1 : 0;
}
