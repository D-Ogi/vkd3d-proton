/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: LGPL-2.1-or-later
 * Offline host tests for BD-501: D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS1,
 * D3D12_QUERY_TYPE_PIPELINE_STATISTICS1, D3D12_QUERY_DATA_PIPELINE_STATISTICS1,
 * and paired VK_QUERY_TYPE_PIPELINE_STATISTICS + VK_QUERY_TYPE_MESH_PRIMITIVES_GENERATED_EXT.
 * No GPU or Vulkan driver required.
 */
#define VKD3D_DBG_CHANNEL VKD3D_DBG_CHANNEL_API

#include "../vkd3d/vkd3d_private.h"

#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    if (!(cond)) { \
        fprintf(stderr, "FAIL (%s:%d): ", __FILE__, __LINE__); \
        fprintf(stderr, __VA_ARGS__); \
        fprintf(stderr, "\n"); \
        ++failures; \
    } \
} while (0)

struct created_pool_rec
{
    VkQueryPool handle;
    VkQueryType query_type;
    uint32_t query_count;
    VkQueryPipelineStatisticFlags pipeline_stats;
    VkQueryPoolCreateFlags flags;
};

struct cmd_query_rec
{
    VkCommandBuffer cmd;
    VkQueryPool pool;
    uint32_t query;
    uint32_t count;
    VkQueryControlFlags flags;
};

struct copy_results_rec
{
    VkCommandBuffer cmd;
    VkQueryPool pool;
    uint32_t first_query;
    uint32_t query_count;
    VkBuffer dst_buffer;
    VkDeviceSize dst_offset;
    VkDeviceSize stride;
    VkQueryResultFlags flags;
};

struct fill_buffer_rec
{
    VkCommandBuffer cmd;
    VkBuffer dst_buffer;
    VkDeviceSize dst_offset;
    VkDeviceSize size;
    uint32_t data;
};

static struct
{
    uint64_t next_handle;
    bool fail_second_pool;

    unsigned int create_pool_calls;
    struct created_pool_rec created_pools[16];

    unsigned int destroy_pool_calls;
    VkQueryPool destroyed_pools[16];

    unsigned int host_reset_calls;
    VkQueryPool last_host_reset_pool;
    uint32_t last_host_reset_first;
    uint32_t last_host_reset_count;

    unsigned int cmd_reset_calls;
    struct cmd_query_rec cmd_resets[16];

    unsigned int begin_query_calls;
    struct cmd_query_rec begin_queries[16];

    unsigned int end_query_calls;
    struct cmd_query_rec end_queries[16];

    unsigned int copy_results_calls;
    struct copy_results_rec copy_results[16];

    unsigned int fill_buffer_calls;
    struct fill_buffer_rec fill_buffers[8];

    unsigned int barrier_calls;
    VkMemoryBarrier2 last_barrier;

    unsigned int get_results_calls;
    VkQueryPool cpu_primary_pool;
    VkQueryPool cpu_mesh_prims_pool;
} g_mock;

static void mock_reset(void)
{
    memset(&g_mock, 0, sizeof(g_mock));
    g_mock.next_handle = 0x2000u;
}

static VkResult VKAPI_CALL mock_vkCreateQueryPool(VkDevice device,
        const VkQueryPoolCreateInfo *pCreateInfo, const VkAllocationCallbacks *pAllocator,
        VkQueryPool *pQueryPool)
{
    (void)device;
    (void)pAllocator;

    if (g_mock.fail_second_pool && g_mock.create_pool_calls == 1u)
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;

    *pQueryPool = (VkQueryPool)(uintptr_t)(g_mock.next_handle++);
    if (g_mock.create_pool_calls < ARRAY_SIZE(g_mock.created_pools))
    {
        struct created_pool_rec *rec = &g_mock.created_pools[g_mock.create_pool_calls];
        rec->handle = *pQueryPool;
        rec->query_type = pCreateInfo->queryType;
        rec->query_count = pCreateInfo->queryCount;
        rec->pipeline_stats = pCreateInfo->pipelineStatistics;
        rec->flags = pCreateInfo->flags;
    }
    g_mock.create_pool_calls++;
    return VK_SUCCESS;
}

static void VKAPI_CALL mock_vkDestroyQueryPool(VkDevice device, VkQueryPool queryPool,
        const VkAllocationCallbacks *pAllocator)
{
    (void)device;
    (void)pAllocator;
    if (queryPool == VK_NULL_HANDLE)
        return;
    if (g_mock.destroy_pool_calls < ARRAY_SIZE(g_mock.destroyed_pools))
        g_mock.destroyed_pools[g_mock.destroy_pool_calls] = queryPool;
    g_mock.destroy_pool_calls++;
}

static void VKAPI_CALL mock_vkResetQueryPool(VkDevice device, VkQueryPool queryPool,
        uint32_t firstQuery, uint32_t queryCount)
{
    (void)device;
    g_mock.host_reset_calls++;
    g_mock.last_host_reset_pool = queryPool;
    g_mock.last_host_reset_first = firstQuery;
    g_mock.last_host_reset_count = queryCount;
}

static void VKAPI_CALL mock_vkCmdResetQueryPool(VkCommandBuffer cmd, VkQueryPool queryPool,
        uint32_t firstQuery, uint32_t queryCount)
{
    if (g_mock.cmd_reset_calls < ARRAY_SIZE(g_mock.cmd_resets))
    {
        struct cmd_query_rec *rec = &g_mock.cmd_resets[g_mock.cmd_reset_calls];
        rec->cmd = cmd;
        rec->pool = queryPool;
        rec->query = firstQuery;
        rec->count = queryCount;
        rec->flags = 0;
    }
    g_mock.cmd_reset_calls++;
}

static void VKAPI_CALL mock_vkCmdBeginQuery(VkCommandBuffer cmd, VkQueryPool queryPool,
        uint32_t query, VkQueryControlFlags flags)
{
    if (g_mock.begin_query_calls < ARRAY_SIZE(g_mock.begin_queries))
    {
        struct cmd_query_rec *rec = &g_mock.begin_queries[g_mock.begin_query_calls];
        rec->cmd = cmd;
        rec->pool = queryPool;
        rec->query = query;
        rec->count = 1;
        rec->flags = flags;
    }
    g_mock.begin_query_calls++;
}

static void VKAPI_CALL mock_vkCmdEndQuery(VkCommandBuffer cmd, VkQueryPool queryPool, uint32_t query)
{
    if (g_mock.end_query_calls < ARRAY_SIZE(g_mock.end_queries))
    {
        struct cmd_query_rec *rec = &g_mock.end_queries[g_mock.end_query_calls];
        rec->cmd = cmd;
        rec->pool = queryPool;
        rec->query = query;
        rec->count = 1;
        rec->flags = 0;
    }
    g_mock.end_query_calls++;
}

static void VKAPI_CALL mock_vkCmdCopyQueryPoolResults(VkCommandBuffer cmd, VkQueryPool queryPool,
        uint32_t firstQuery, uint32_t queryCount, VkBuffer dstBuffer, VkDeviceSize dstOffset,
        VkDeviceSize stride, VkQueryResultFlags flags)
{
    if (g_mock.copy_results_calls < ARRAY_SIZE(g_mock.copy_results))
    {
        struct copy_results_rec *rec = &g_mock.copy_results[g_mock.copy_results_calls];
        rec->cmd = cmd;
        rec->pool = queryPool;
        rec->first_query = firstQuery;
        rec->query_count = queryCount;
        rec->dst_buffer = dstBuffer;
        rec->dst_offset = dstOffset;
        rec->stride = stride;
        rec->flags = flags;
    }
    g_mock.copy_results_calls++;
}

static void VKAPI_CALL mock_vkCmdFillBuffer(VkCommandBuffer cmd, VkBuffer dstBuffer,
        VkDeviceSize dstOffset, VkDeviceSize size, uint32_t data)
{
    if (g_mock.fill_buffer_calls < ARRAY_SIZE(g_mock.fill_buffers))
    {
        struct fill_buffer_rec *rec = &g_mock.fill_buffers[g_mock.fill_buffer_calls];
        rec->cmd = cmd;
        rec->dst_buffer = dstBuffer;
        rec->dst_offset = dstOffset;
        rec->size = size;
        rec->data = data;
    }
    g_mock.fill_buffer_calls++;
}

static void VKAPI_CALL mock_vkCmdPipelineBarrier2(VkCommandBuffer cmd, const VkDependencyInfo *pDep)
{
    (void)cmd;
    if (pDep && pDep->memoryBarrierCount && pDep->pMemoryBarriers)
        g_mock.last_barrier = pDep->pMemoryBarriers[0];
    g_mock.barrier_calls++;
}

static void VKAPI_CALL mock_vkDestroyBuffer(VkDevice device, VkBuffer buffer,
        const VkAllocationCallbacks *pAllocator)
{
    (void)device;
    (void)buffer;
    (void)pAllocator;
}

static VkResult VKAPI_CALL mock_vkGetQueryPoolResults(VkDevice device, VkQueryPool queryPool,
        uint32_t firstQuery, uint32_t queryCount, size_t dataSize, void *pData,
        VkDeviceSize stride, VkQueryResultFlags flags)
{
    uint32_t i, field;

    (void)device;
    (void)flags;
    g_mock.get_results_calls++;

    if (queryPool == g_mock.cpu_primary_pool)
    {
        uint32_t field_count = g_mock.cpu_mesh_prims_pool ? 13u : 11u;
        for (i = 0; i < queryCount; i++)
        {
            uint64_t *slot = (uint64_t *)((uint8_t *)pData + i * stride);
            if ((size_t)(i * stride + field_count * sizeof(uint64_t)) > dataSize)
                return VK_ERROR_UNKNOWN;
            for (field = 0; field < field_count; field++)
                slot[field] = (uint64_t)(firstQuery + i + 1u) * 100ull + (uint64_t)(field + 1u);
        }
        return VK_SUCCESS;
    }

    if (queryPool == g_mock.cpu_mesh_prims_pool)
    {
        for (i = 0; i < queryCount; i++)
        {
            uint64_t *slot = (uint64_t *)((uint8_t *)pData + i * stride);
            if ((size_t)(i * stride + sizeof(uint64_t)) > dataSize)
                return VK_ERROR_UNKNOWN;
            slot[0] = (uint64_t)(firstQuery + i + 1u) * 100ull + 14ull;
        }
        return VK_SUCCESS;
    }

    return VK_ERROR_UNKNOWN;
}

static struct d3d12_device *create_mock_device(bool mesh_shader_queries)
{
    static struct vkd3d_queue_family_info direct_qf;
    struct d3d12_device *device = calloc(1, sizeof(*device));
    if (!device)
        return NULL;

    device->refcount = 1;
    device->vk_device = (VkDevice)(uintptr_t)0xDE01u;
    pthread_mutex_init(&device->mutex, NULL);

    direct_qf.vk_family_index = 0;
    direct_qf.vk_queue_flags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
    device->queue_families[VKD3D_QUEUE_FAMILY_GRAPHICS] = &direct_qf;

    device->device_info.features2.features.pipelineStatisticsQuery = VK_TRUE;
    device->device_info.mesh_shader_features.meshShader = VK_TRUE;
    device->device_info.mesh_shader_features.taskShader = VK_TRUE;
    device->device_info.mesh_shader_features.meshShaderQueries = mesh_shader_queries ? VK_TRUE : VK_FALSE;

    device->vk_procs.vkCreateQueryPool = mock_vkCreateQueryPool;
    device->vk_procs.vkDestroyQueryPool = mock_vkDestroyQueryPool;
    device->vk_procs.vkResetQueryPool = mock_vkResetQueryPool;
    device->vk_procs.vkCmdResetQueryPool = mock_vkCmdResetQueryPool;
    device->vk_procs.vkCmdBeginQuery = mock_vkCmdBeginQuery;
    device->vk_procs.vkCmdEndQuery = mock_vkCmdEndQuery;
    device->vk_procs.vkCmdCopyQueryPoolResults = mock_vkCmdCopyQueryPoolResults;
    device->vk_procs.vkCmdFillBuffer = mock_vkCmdFillBuffer;
    device->vk_procs.vkCmdPipelineBarrier2 = mock_vkCmdPipelineBarrier2;
    device->vk_procs.vkDestroyBuffer = mock_vkDestroyBuffer;
    device->vk_procs.vkGetQueryPoolResults = mock_vkGetQueryPoolResults;

    return device;
}

static void destroy_mock_device(struct d3d12_device *device)
{
    unsigned int i;

    if (!device)
        return;

    for (i = 0; i < device->query_pool_count; i++)
        mock_vkDestroyQueryPool(device->vk_device, device->query_pools[i].vk_query_pool, NULL);

    pthread_mutex_destroy(&device->mutex);
    free(device);
}

static void init_mock_buffer(struct d3d12_resource *res, VkBuffer vk_buf, VkDeviceSize mem_offset, uint64_t size)
{
    extern CONST_VTBL struct ID3D12Resource2Vtbl d3d12_resource_vtbl;

    memset(res, 0, sizeof(*res));
    res->ID3D12Resource_iface.lpVtbl = &d3d12_resource_vtbl;
    res->desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    res->desc.Width = size;
    res->desc.Height = 1;
    res->desc.DepthOrArraySize = 1;
    res->desc.MipLevels = 1;
    res->res.vk_buffer = vk_buf;
    res->mem.offset = mem_offset;
    res->initial_layout_transition = 0;
}

static void test_abi_and_layout(void)
{
    const VkQueryPipelineStatisticFlags expected_legacy = 0x000007FFu;
    const VkQueryPipelineStatisticFlags expected_mesh = 0x00001FFFu;

    CHECK(D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS1 == 7,
            "D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS1 must be 7, got %d",
            (int)D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS1);
    CHECK(D3D12_QUERY_TYPE_PIPELINE_STATISTICS1 == 10,
            "D3D12_QUERY_TYPE_PIPELINE_STATISTICS1 must be 10, got %d",
            (int)D3D12_QUERY_TYPE_PIPELINE_STATISTICS1);

    CHECK(sizeof(D3D12_QUERY_DATA_PIPELINE_STATISTICS) == 88u,
            "sizeof(D3D12_QUERY_DATA_PIPELINE_STATISTICS) must be 88, got %zu",
            sizeof(D3D12_QUERY_DATA_PIPELINE_STATISTICS));
    CHECK(sizeof(D3D12_QUERY_DATA_PIPELINE_STATISTICS1) == 112u,
            "sizeof(D3D12_QUERY_DATA_PIPELINE_STATISTICS1) must be 112, got %zu",
            sizeof(D3D12_QUERY_DATA_PIPELINE_STATISTICS1));

    CHECK(offsetof(D3D12_QUERY_DATA_PIPELINE_STATISTICS1, IAVertices) == 0u, "IAVertices offset mismatch");
    CHECK(offsetof(D3D12_QUERY_DATA_PIPELINE_STATISTICS1, IAPrimitives) == 8u, "IAPrimitives offset mismatch");
    CHECK(offsetof(D3D12_QUERY_DATA_PIPELINE_STATISTICS1, VSInvocations) == 16u, "VSInvocations offset mismatch");
    CHECK(offsetof(D3D12_QUERY_DATA_PIPELINE_STATISTICS1, GSInvocations) == 24u, "GSInvocations offset mismatch");
    CHECK(offsetof(D3D12_QUERY_DATA_PIPELINE_STATISTICS1, GSPrimitives) == 32u, "GSPrimitives offset mismatch");
    CHECK(offsetof(D3D12_QUERY_DATA_PIPELINE_STATISTICS1, CInvocations) == 40u, "CInvocations offset mismatch");
    CHECK(offsetof(D3D12_QUERY_DATA_PIPELINE_STATISTICS1, CPrimitives) == 48u, "CPrimitives offset mismatch");
    CHECK(offsetof(D3D12_QUERY_DATA_PIPELINE_STATISTICS1, PSInvocations) == 56u, "PSInvocations offset mismatch");
    CHECK(offsetof(D3D12_QUERY_DATA_PIPELINE_STATISTICS1, HSInvocations) == 64u, "HSInvocations offset mismatch");
    CHECK(offsetof(D3D12_QUERY_DATA_PIPELINE_STATISTICS1, DSInvocations) == 72u, "DSInvocations offset mismatch");
    CHECK(offsetof(D3D12_QUERY_DATA_PIPELINE_STATISTICS1, CSInvocations) == 80u, "CSInvocations offset mismatch");
    CHECK(offsetof(D3D12_QUERY_DATA_PIPELINE_STATISTICS1, ASInvocations) == 88u, "ASInvocations offset mismatch");
    CHECK(offsetof(D3D12_QUERY_DATA_PIPELINE_STATISTICS1, MSInvocations) == 96u, "MSInvocations offset mismatch");
    CHECK(offsetof(D3D12_QUERY_DATA_PIPELINE_STATISTICS1, MSPrimitives) == 104u, "MSPrimitives offset mismatch");

    CHECK(d3d12_query_heap_type_get_data_size(D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS1) == 112u,
            "d3d12_query_heap_type_get_data_size(PIPELINE_STATISTICS1) must be 112");
    CHECK(!d3d12_query_heap_type_is_inline(D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS1),
            "PIPELINE_STATISTICS1 must not be inline");

    CHECK(vkd3d_pipeline_statistics_flags(false) == expected_legacy,
            "Legacy pipeline statistics flags must be %#x, got %#x",
            expected_legacy, vkd3d_pipeline_statistics_flags(false));
    CHECK(vkd3d_pipeline_statistics_flags(true) == expected_mesh,
            "Mesh pipeline statistics flags must be %#x, got %#x",
            expected_mesh, vkd3d_pipeline_statistics_flags(true));
}

static void test_query_heap_create_and_cleanup(void)
{
    struct d3d12_query_heap *heap = NULL;
    D3D12_QUERY_HEAP_DESC desc;
    struct d3d12_device *device;
    VkQueryPool primary_pool, companion_pool;
    HRESULT hr;

    /* 1. PIPELINE_STATISTICS1 with meshShaderQueries enabled creates and destroys paired pools. */
    mock_reset();
    device = create_mock_device(true);
    memset(&desc, 0, sizeof(desc));
    desc.Type = D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS1;
    desc.Count = 8;

    hr = d3d12_query_heap_create(device, &desc, 0, &heap);
    CHECK(hr == S_OK && heap != NULL, "d3d12_query_heap_create(PIPELINE_STATISTICS1) failed: %#x", (unsigned)hr);
    CHECK(g_mock.create_pool_calls == 2u, "Expected 2 Vulkan query pools, got %u", g_mock.create_pool_calls);
    if (heap && g_mock.create_pool_calls == 2u)
    {
        CHECK(g_mock.created_pools[0].query_type == VK_QUERY_TYPE_PIPELINE_STATISTICS &&
                g_mock.created_pools[0].query_count == 8u &&
                g_mock.created_pools[0].pipeline_stats == 0x00001FFFu,
                "Unexpected primary pool: type=%d count=%u stats=%#x",
                (int)g_mock.created_pools[0].query_type,
                g_mock.created_pools[0].query_count,
                g_mock.created_pools[0].pipeline_stats);
        CHECK(g_mock.created_pools[1].query_type == VK_QUERY_TYPE_MESH_PRIMITIVES_GENERATED_EXT &&
                g_mock.created_pools[1].query_count == 8u &&
                g_mock.created_pools[1].pipeline_stats == 0u,
                "Unexpected companion pool: type=%d count=%u stats=%#x",
                (int)g_mock.created_pools[1].query_type,
                g_mock.created_pools[1].query_count,
                g_mock.created_pools[1].pipeline_stats);

        primary_pool = heap->vk_query_pool;
        companion_pool = heap->vk_mesh_prims_query_pool;
        CHECK(primary_pool == g_mock.created_pools[0].handle &&
                companion_pool == g_mock.created_pools[1].handle &&
                primary_pool != companion_pool,
                "Heap pool handles mismatch");

        ID3D12QueryHeap_Release(&heap->ID3D12QueryHeap_iface);
        CHECK(g_mock.destroy_pool_calls == 2u &&
                g_mock.destroyed_pools[0] == primary_pool &&
                g_mock.destroyed_pools[1] == companion_pool,
                "Release must destroy both primary and companion pools (got %u destroys)",
                g_mock.destroy_pool_calls);
    }

    /* 2. Companion pool failure must clean up primary pool without leak. */
    mock_reset();
    g_mock.fail_second_pool = true;
    heap = NULL;
    hr = d3d12_query_heap_create(device, &desc, 0, &heap);
    CHECK(FAILED(hr) && heap == NULL, "Expected failure when companion pool creation fails");
    CHECK(g_mock.create_pool_calls == 1u && g_mock.destroy_pool_calls == 1u &&
            g_mock.destroyed_pools[0] == g_mock.created_pools[0].handle,
            "Failed companion pool creation must destroy primary pool");

    /* 3. Legacy PIPELINE_STATISTICS must only create 1 pool with 11 bits even when meshShaderQueries is enabled. */
    mock_reset();
    desc.Type = D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS;
    hr = d3d12_query_heap_create(device, &desc, 0, &heap);
    CHECK(hr == S_OK && heap != NULL, "Legacy PIPELINE_STATISTICS creation failed");
    if (heap)
    {
        CHECK(g_mock.create_pool_calls == 1u &&
                g_mock.created_pools[0].pipeline_stats == 0x000007FFu &&
                heap->vk_mesh_prims_query_pool == VK_NULL_HANDLE,
                "Legacy PIPELINE_STATISTICS must use 11 bits and no companion pool");
        ID3D12QueryHeap_Release(&heap->ID3D12QueryHeap_iface);
        CHECK(g_mock.destroy_pool_calls == 1u, "Legacy release must destroy 1 pool");
    }
    destroy_mock_device(device);

    /* 4. PIPELINE_STATISTICS1 with meshShaderQueries disabled falls back to 11 bits and no companion pool. */
    mock_reset();
    device = create_mock_device(false);
    desc.Type = D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS1;
    heap = NULL;
    hr = d3d12_query_heap_create(device, &desc, 0, &heap);
    CHECK(hr == S_OK && heap != NULL, "Fallback PIPELINE_STATISTICS1 creation failed");
    if (heap)
    {
        CHECK(g_mock.create_pool_calls == 1u &&
                g_mock.created_pools[0].query_type == VK_QUERY_TYPE_PIPELINE_STATISTICS &&
                g_mock.created_pools[0].pipeline_stats == 0x000007FFu &&
                heap->vk_mesh_prims_query_pool == VK_NULL_HANDLE,
                "Fallback PIPELINE_STATISTICS1 must use 11 bits and no companion pool");
        ID3D12QueryHeap_Release(&heap->ID3D12QueryHeap_iface);
        CHECK(g_mock.destroy_pool_calls == 1u, "Fallback release must destroy 1 pool");
    }
    destroy_mock_device(device);
}

static void test_command_list_paired_queries(void)
{
    struct d3d12_command_list *list = NULL;
    struct d3d12_command_allocator allocator;
    struct d3d12_query_heap *heap = NULL;
    struct d3d12_resource dst_buf;
    D3D12_QUERY_HEAP_DESC desc;
    struct d3d12_device *device;
    HRESULT hr;

    mock_reset();
    device = create_mock_device(true);
    memset(&desc, 0, sizeof(desc));
    desc.Type = D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS1;
    desc.Count = 8;

    hr = d3d12_query_heap_create(device, &desc, 0, &heap);
    CHECK(hr == S_OK && heap != NULL, "Failed to create PIPELINE_STATISTICS1 heap");
    hr = d3d12_command_list_create(device, 0, D3D12_COMMAND_LIST_TYPE_DIRECT, &list);
    CHECK(hr == S_OK && list != NULL, "Failed to create DIRECT command list");

    if (heap && list)
    {
        memset(&allocator, 0, sizeof(allocator));
        allocator.device = device;
        list->allocator = &allocator;
        list->is_recording = true;
        list->cmd.iteration_count = 1;
        list->cmd.vk_command_buffer = (VkCommandBuffer)(uintptr_t)0xC001u;
        list->cmd.iterations[0].vk_command_buffer = list->cmd.vk_command_buffer;

        /* First BeginQuery: hoists resets for both pools in query_ranges and begins both. */
        ID3D12GraphicsCommandList10_BeginQuery(&list->ID3D12GraphicsCommandList_iface,
                &heap->ID3D12QueryHeap_iface, D3D12_QUERY_TYPE_PIPELINE_STATISTICS1, 2);

        CHECK(g_mock.cmd_reset_calls == 0u, "First BeginQuery should hoist resets, got %u inline resets",
                g_mock.cmd_reset_calls);
        CHECK(list->query_ranges.count == 2u, "Expected 2 hoisted query reset ranges, got %zu",
                list->query_ranges.count);
        CHECK(g_mock.begin_query_calls == 2u, "Expected 2 vkCmdBeginQuery calls, got %u",
                g_mock.begin_query_calls);
        if (g_mock.begin_query_calls == 2u)
        {
            CHECK(g_mock.begin_queries[0].pool == heap->vk_query_pool &&
                    g_mock.begin_queries[0].query == 2u &&
                    g_mock.begin_queries[0].flags == 0u,
                    "Unexpected primary BeginQuery call");
            CHECK(g_mock.begin_queries[1].pool == heap->vk_mesh_prims_query_pool &&
                    g_mock.begin_queries[1].query == 2u &&
                    g_mock.begin_queries[1].flags == 0u,
                    "Unexpected companion BeginQuery call");
        }
        CHECK(list->cmd.active_non_inline_running_queries == 1u,
                "active_non_inline_running_queries should be 1, got %u",
                list->cmd.active_non_inline_running_queries);

        /* First EndQuery: ends both pools. */
        ID3D12GraphicsCommandList10_EndQuery(&list->ID3D12GraphicsCommandList_iface,
                &heap->ID3D12QueryHeap_iface, D3D12_QUERY_TYPE_PIPELINE_STATISTICS1, 2);

        CHECK(g_mock.end_query_calls == 2u, "Expected 2 vkCmdEndQuery calls, got %u", g_mock.end_query_calls);
        if (g_mock.end_query_calls == 2u)
        {
            CHECK(g_mock.end_queries[0].pool == heap->vk_mesh_prims_query_pool &&
                    g_mock.end_queries[0].query == 2u,
                    "Unexpected companion EndQuery call");
            CHECK(g_mock.end_queries[1].pool == heap->vk_query_pool &&
                    g_mock.end_queries[1].query == 2u,
                    "Unexpected primary EndQuery call");
        }
        CHECK(list->cmd.active_non_inline_running_queries == 0u,
                "active_non_inline_running_queries should return to 0");

        /* Re-begin same index 2: must emit inline vkCmdResetQueryPool for BOTH pools. */
        ID3D12GraphicsCommandList10_BeginQuery(&list->ID3D12GraphicsCommandList_iface,
                &heap->ID3D12QueryHeap_iface, D3D12_QUERY_TYPE_PIPELINE_STATISTICS1, 2);
        ID3D12GraphicsCommandList10_EndQuery(&list->ID3D12GraphicsCommandList_iface,
                &heap->ID3D12QueryHeap_iface, D3D12_QUERY_TYPE_PIPELINE_STATISTICS1, 2);

        CHECK(g_mock.cmd_reset_calls == 2u, "Re-begin must emit 2 inline resets, got %u", g_mock.cmd_reset_calls);
        if (g_mock.cmd_reset_calls == 2u)
        {
            CHECK(g_mock.cmd_resets[0].pool == heap->vk_query_pool &&
                    g_mock.cmd_resets[0].query == 2u && g_mock.cmd_resets[0].count == 1u,
                    "Unexpected primary inline reset");
            CHECK(g_mock.cmd_resets[1].pool == heap->vk_mesh_prims_query_pool &&
                    g_mock.cmd_resets[1].query == 2u && g_mock.cmd_resets[1].count == 1u,
                    "Unexpected companion inline reset");
        }

        /* ResolveQueryData: emits paired vkCmdCopyQueryPoolResults with stride 112 at +0 and +104. */
        init_mock_buffer(&dst_buf, (VkBuffer)(uintptr_t)0xB001u, 512, 4096);
        ID3D12GraphicsCommandList10_ResolveQueryData(&list->ID3D12GraphicsCommandList_iface,
                &heap->ID3D12QueryHeap_iface, D3D12_QUERY_TYPE_PIPELINE_STATISTICS1,
                1, 3, (ID3D12Resource *)&dst_buf.ID3D12Resource_iface, 256);

        CHECK(g_mock.fill_buffer_calls == 0u, "Paired resolve must not emit vkCmdFillBuffer");
        CHECK(g_mock.copy_results_calls == 2u, "Expected 2 vkCmdCopyQueryPoolResults calls, got %u",
                g_mock.copy_results_calls);
        if (g_mock.copy_results_calls == 2u)
        {
            const VkQueryResultFlags expected_flags = VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT;

            CHECK(g_mock.copy_results[0].pool == heap->vk_query_pool &&
                    g_mock.copy_results[0].first_query == 1u &&
                    g_mock.copy_results[0].query_count == 3u &&
                    g_mock.copy_results[0].dst_buffer == dst_buf.res.vk_buffer &&
                    g_mock.copy_results[0].dst_offset == 512u + 256u &&
                    g_mock.copy_results[0].stride == 112u &&
                    g_mock.copy_results[0].flags == expected_flags,
                    "Unexpected primary CopyQueryPoolResults (offset=%"PRIu64" stride=%"PRIu64")",
                    g_mock.copy_results[0].dst_offset, g_mock.copy_results[0].stride);

            CHECK(g_mock.copy_results[1].pool == heap->vk_mesh_prims_query_pool &&
                    g_mock.copy_results[1].first_query == 1u &&
                    g_mock.copy_results[1].query_count == 3u &&
                    g_mock.copy_results[1].dst_buffer == dst_buf.res.vk_buffer &&
                    g_mock.copy_results[1].dst_offset == 512u + 256u + 104u &&
                    g_mock.copy_results[1].stride == 112u &&
                    g_mock.copy_results[1].flags == expected_flags,
                    "Unexpected companion CopyQueryPoolResults (offset=%"PRIu64" stride=%"PRIu64")",
                    g_mock.copy_results[1].dst_offset, g_mock.copy_results[1].stride);
        }

        list->allocator = NULL;
        list->is_recording = false;
    }

    if (list)
        ID3D12GraphicsCommandList10_Release(&list->ID3D12GraphicsCommandList_iface);
    if (heap)
        ID3D12QueryHeap_Release(&heap->ID3D12QueryHeap_iface);
    destroy_mock_device(device);
}

static void test_command_list_fallback_no_mesh_queries(void)
{
    struct d3d12_command_list *list = NULL;
    struct d3d12_command_allocator allocator;
    struct d3d12_query_heap *heap = NULL;
    struct d3d12_resource dst_buf;
    D3D12_QUERY_HEAP_DESC desc;
    struct d3d12_device *device;
    HRESULT hr;

    mock_reset();
    device = create_mock_device(false);
    memset(&desc, 0, sizeof(desc));
    desc.Type = D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS1;
    desc.Count = 4;

    hr = d3d12_query_heap_create(device, &desc, 0, &heap);
    CHECK(hr == S_OK && heap != NULL, "Failed to create fallback PIPELINE_STATISTICS1 heap");
    hr = d3d12_command_list_create(device, 0, D3D12_COMMAND_LIST_TYPE_DIRECT, &list);
    CHECK(hr == S_OK && list != NULL, "Failed to create DIRECT command list");

    if (heap && list)
    {
        memset(&allocator, 0, sizeof(allocator));
        allocator.device = device;
        list->allocator = &allocator;
        list->is_recording = true;
        list->cmd.iteration_count = 1;
        list->cmd.vk_command_buffer = (VkCommandBuffer)(uintptr_t)0xC002u;
        list->cmd.iterations[0].vk_command_buffer = list->cmd.vk_command_buffer;

        ID3D12GraphicsCommandList10_BeginQuery(&list->ID3D12GraphicsCommandList_iface,
                &heap->ID3D12QueryHeap_iface, D3D12_QUERY_TYPE_PIPELINE_STATISTICS1, 0);
        ID3D12GraphicsCommandList10_EndQuery(&list->ID3D12GraphicsCommandList_iface,
                &heap->ID3D12QueryHeap_iface, D3D12_QUERY_TYPE_PIPELINE_STATISTICS1, 0);

        CHECK(g_mock.begin_query_calls == 1u && g_mock.end_query_calls == 1u,
                "Fallback must only begin/end primary pool");

        init_mock_buffer(&dst_buf, (VkBuffer)(uintptr_t)0xB002u, 64, 4096);
        ID3D12GraphicsCommandList10_ResolveQueryData(&list->ID3D12GraphicsCommandList_iface,
                &heap->ID3D12QueryHeap_iface, D3D12_QUERY_TYPE_PIPELINE_STATISTICS1,
                0, 2, (ID3D12Resource *)&dst_buf.ID3D12Resource_iface, 128);

        CHECK(g_mock.fill_buffer_calls == 1u &&
                g_mock.fill_buffers[0].dst_offset == 64u + 128u &&
                g_mock.fill_buffers[0].size == 224u &&
                g_mock.fill_buffers[0].data == 0u,
                "Fallback resolve must zero-fill 224 bytes before copying legacy stats");
        CHECK(g_mock.barrier_calls == 1u &&
                g_mock.last_barrier.srcStageMask == VK_PIPELINE_STAGE_2_CLEAR_BIT &&
                g_mock.last_barrier.dstStageMask == VK_PIPELINE_STAGE_2_COPY_BIT,
                "Fallback resolve must emit CLEAR -> COPY barrier");
        CHECK(g_mock.copy_results_calls == 1u &&
                g_mock.copy_results[0].pool == heap->vk_query_pool &&
                g_mock.copy_results[0].dst_offset == 64u + 128u &&
                g_mock.copy_results[0].stride == 112u,
                "Fallback resolve must emit 1 copy with stride 112");

        list->allocator = NULL;
        list->is_recording = false;
    }

    if (list)
        ID3D12GraphicsCommandList10_Release(&list->ID3D12GraphicsCommandList_iface);
    if (heap)
        ID3D12QueryHeap_Release(&heap->ID3D12QueryHeap_iface);
    destroy_mock_device(device);
}

static void test_cpu_resolve(void)
{
    D3D12_QUERY_DATA_PIPELINE_STATISTICS1 out[2];
    struct d3d12_query_heap *heap = NULL;
    D3D12_QUERY_HEAP_DESC desc;
    struct d3d12_device *device;
    HRESULT hr;

    /* 1. CPU resolve with meshShaderQueries enabled. */
    mock_reset();
    device = create_mock_device(true);
    memset(&desc, 0, sizeof(desc));
    desc.Type = D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS1;
    desc.Count = 4;

    hr = d3d12_query_heap_create(device, &desc, D3D12_QUERY_HEAP_FLAG_CPU_RESOLVE, &heap);
    CHECK(hr == S_OK && heap != NULL, "Failed to create CPU_RESOLVE PIPELINE_STATISTICS1 heap");
    if (heap)
    {
        g_mock.cpu_primary_pool = heap->vk_query_pool;
        g_mock.cpu_mesh_prims_pool = heap->vk_mesh_prims_query_pool;

        memset(out, 0xCC, sizeof(out));
        hr = d3d12_query_heap_resolve_cpu(heap, D3D12_QUERY_TYPE_PIPELINE_STATISTICS1, 1, 2, out);
        CHECK(hr == S_OK, "CPU resolve failed: %#x", (unsigned)hr);
        CHECK(g_mock.get_results_calls == 2u, "Expected 2 vkGetQueryPoolResults calls, got %u",
                g_mock.get_results_calls);
        CHECK(out[0].IAVertices == 201ull && out[0].CSInvocations == 211ull &&
                out[0].ASInvocations == 212ull && out[0].MSInvocations == 213ull &&
                out[0].MSPrimitives == 214ull,
                "Unexpected slot 0 CPU resolve values (AS=%"PRIu64" MS=%"PRIu64" Prims=%"PRIu64")",
                out[0].ASInvocations, out[0].MSInvocations, out[0].MSPrimitives);
        CHECK(out[1].IAVertices == 301ull && out[1].CSInvocations == 311ull &&
                out[1].ASInvocations == 312ull && out[1].MSInvocations == 313ull &&
                out[1].MSPrimitives == 314ull,
                "Unexpected slot 1 CPU resolve values (AS=%"PRIu64" MS=%"PRIu64" Prims=%"PRIu64")",
                out[1].ASInvocations, out[1].MSInvocations, out[1].MSPrimitives);

        ID3D12QueryHeap_Release(&heap->ID3D12QueryHeap_iface);
    }
    destroy_mock_device(device);

    /* 2. CPU resolve fallback with meshShaderQueries disabled zeroes mesh fields. */
    mock_reset();
    device = create_mock_device(false);
    heap = NULL;
    hr = d3d12_query_heap_create(device, &desc, D3D12_QUERY_HEAP_FLAG_CPU_RESOLVE, &heap);
    CHECK(hr == S_OK && heap != NULL, "Failed to create fallback CPU_RESOLVE heap");
    if (heap)
    {
        g_mock.cpu_primary_pool = heap->vk_query_pool;
        g_mock.cpu_mesh_prims_pool = VK_NULL_HANDLE;

        memset(out, 0xAA, sizeof(out));
        hr = d3d12_query_heap_resolve_cpu(heap, D3D12_QUERY_TYPE_PIPELINE_STATISTICS1, 0, 1, out);
        CHECK(hr == S_OK && g_mock.get_results_calls == 1u, "Fallback CPU resolve failed");
        CHECK(out[0].IAVertices == 101ull && out[0].CSInvocations == 111ull &&
                out[0].ASInvocations == 0ull && out[0].MSInvocations == 0ull &&
                out[0].MSPrimitives == 0ull,
                "Fallback CPU resolve must zero AS/MS/MSPrimitives");

        ID3D12QueryHeap_Release(&heap->ID3D12QueryHeap_iface);
    }
    destroy_mock_device(device);
}

static void test_device_virtual_query_pools(void)
{
    struct vkd3d_query_pool stats1_pool, mesh_prims_pool;
    struct d3d12_device *device;
    HRESULT hr;

    mock_reset();
    device = create_mock_device(true);

    hr = d3d12_device_get_query_pool(device, VKD3D_QUERY_TYPE_INDEX_PIPELINE_STATISTICS1, &stats1_pool);
    CHECK(hr == S_OK, "d3d12_device_get_query_pool(PIPELINE_STATISTICS1) failed");
    hr = d3d12_device_get_query_pool(device, VKD3D_QUERY_TYPE_INDEX_MESH_PRIMITIVES_GENERATED, &mesh_prims_pool);
    CHECK(hr == S_OK, "d3d12_device_get_query_pool(MESH_PRIMITIVES_GENERATED) failed");

    CHECK(g_mock.create_pool_calls == 2u, "Expected 2 virtual query pools, got %u", g_mock.create_pool_calls);
    if (g_mock.create_pool_calls == 2u)
    {
        CHECK(g_mock.created_pools[0].query_type == VK_QUERY_TYPE_PIPELINE_STATISTICS &&
                g_mock.created_pools[0].pipeline_stats == 0x00001FFFu,
                "Virtual PIPELINE_STATISTICS1 pool mismatch");
        CHECK(g_mock.created_pools[1].query_type == VK_QUERY_TYPE_MESH_PRIMITIVES_GENERATED_EXT &&
                g_mock.created_pools[1].pipeline_stats == 0u,
                "Virtual MESH_PRIMITIVES_GENERATED pool mismatch");
    }
    CHECK(g_mock.host_reset_calls == 2u, "Virtual query pools must be host-reset on creation");

    d3d12_device_return_query_pool(device, &stats1_pool);
    d3d12_device_return_query_pool(device, &mesh_prims_pool);
    destroy_mock_device(device);
}

static void test_mesh_pipeline_stats_caps(void)
{
    extern CONST_VTBL struct ID3D12Device15Vtbl d3d12_device_vtbl_default;
    D3D12_FEATURE_DATA_D3D12_OPTIONS12 opts12;
    D3D12_FEATURE_DATA_D3D12_OPTIONS9 opts9;
    struct d3d12_device *device;
    HRESULT hr;

    /* 1. Mesh shaders + meshShaderQueries=VK_TRUE -> OPTIONS9 TRUE, OPTIONS12 D3D12_TRI_STATE_TRUE. */
    mock_reset();
    device = create_mock_device(true);
    device->ID3D12Device_iface.lpVtbl = &d3d12_device_vtbl_default;
    d3d12_device_caps_init_feature_options9(device);
    d3d12_device_caps_init_feature_options12(device);

    memset(&opts9, 0xCC, sizeof(opts9));
    memset(&opts12, 0xCC, sizeof(opts12));
    hr = ID3D12Device15_CheckFeatureSupport(&device->ID3D12Device_iface,
            D3D12_FEATURE_D3D12_OPTIONS9, &opts9, sizeof(opts9));
    CHECK(hr == S_OK && opts9.MeshShaderPipelineStatsSupported == TRUE,
            "meshShaderQueries=VK_TRUE: expected OPTIONS9.MeshShaderPipelineStatsSupported == TRUE (hr=%#x, val=%d)",
            (unsigned)hr, (int)opts9.MeshShaderPipelineStatsSupported);
    hr = ID3D12Device15_CheckFeatureSupport(&device->ID3D12Device_iface,
            D3D12_FEATURE_D3D12_OPTIONS12, &opts12, sizeof(opts12));
    CHECK(hr == S_OK &&
            opts12.MSPrimitivesPipelineStatisticIncludesCulledPrimitives == D3D12_TRI_STATE_TRUE,
            "meshShaderQueries=VK_TRUE: expected OPTIONS12.MSPrimitivesPipelineStatisticIncludesCulledPrimitives == TRUE (hr=%#x, val=%d)",
            (unsigned)hr, (int)opts12.MSPrimitivesPipelineStatisticIncludesCulledPrimitives);
    destroy_mock_device(device);

    /* 2. Mesh shaders + meshShaderQueries=VK_FALSE -> OPTIONS9 FALSE, OPTIONS12 D3D12_TRI_STATE_UNKNOWN. */
    mock_reset();
    device = create_mock_device(false);
    device->ID3D12Device_iface.lpVtbl = &d3d12_device_vtbl_default;
    d3d12_device_caps_init_feature_options9(device);
    d3d12_device_caps_init_feature_options12(device);

    memset(&opts9, 0xCC, sizeof(opts9));
    memset(&opts12, 0xCC, sizeof(opts12));
    hr = ID3D12Device15_CheckFeatureSupport(&device->ID3D12Device_iface,
            D3D12_FEATURE_D3D12_OPTIONS9, &opts9, sizeof(opts9));
    CHECK(hr == S_OK && opts9.MeshShaderPipelineStatsSupported == FALSE,
            "meshShaderQueries=VK_FALSE: expected OPTIONS9.MeshShaderPipelineStatsSupported == FALSE (hr=%#x, val=%d)",
            (unsigned)hr, (int)opts9.MeshShaderPipelineStatsSupported);
    hr = ID3D12Device15_CheckFeatureSupport(&device->ID3D12Device_iface,
            D3D12_FEATURE_D3D12_OPTIONS12, &opts12, sizeof(opts12));
    CHECK(hr == S_OK &&
            opts12.MSPrimitivesPipelineStatisticIncludesCulledPrimitives == D3D12_TRI_STATE_UNKNOWN,
            "meshShaderQueries=VK_FALSE: expected OPTIONS12.MSPrimitivesPipelineStatisticIncludesCulledPrimitives == UNKNOWN (hr=%#x, val=%d)",
            (unsigned)hr, (int)opts12.MSPrimitivesPipelineStatisticIncludesCulledPrimitives);
    destroy_mock_device(device);

    /* 3. No mesh shader tier even with meshShaderQueries=VK_TRUE -> OPTIONS9 FALSE, OPTIONS12 D3D12_TRI_STATE_UNKNOWN. */
    mock_reset();
    device = create_mock_device(true);
    device->device_info.mesh_shader_features.meshShader = VK_FALSE;
    device->device_info.mesh_shader_features.taskShader = VK_FALSE;
    device->ID3D12Device_iface.lpVtbl = &d3d12_device_vtbl_default;
    d3d12_device_caps_init_feature_options9(device);
    d3d12_device_caps_init_feature_options12(device);

    memset(&opts9, 0xCC, sizeof(opts9));
    memset(&opts12, 0xCC, sizeof(opts12));
    hr = ID3D12Device15_CheckFeatureSupport(&device->ID3D12Device_iface,
            D3D12_FEATURE_D3D12_OPTIONS9, &opts9, sizeof(opts9));
    CHECK(hr == S_OK && opts9.MeshShaderPipelineStatsSupported == FALSE,
            "no mesh shader tier: expected OPTIONS9.MeshShaderPipelineStatsSupported == FALSE (hr=%#x, val=%d)",
            (unsigned)hr, (int)opts9.MeshShaderPipelineStatsSupported);
    hr = ID3D12Device15_CheckFeatureSupport(&device->ID3D12Device_iface,
            D3D12_FEATURE_D3D12_OPTIONS12, &opts12, sizeof(opts12));
    CHECK(hr == S_OK &&
            opts12.MSPrimitivesPipelineStatisticIncludesCulledPrimitives == D3D12_TRI_STATE_UNKNOWN,
            "no mesh shader tier: expected OPTIONS12.MSPrimitivesPipelineStatisticIncludesCulledPrimitives == UNKNOWN (hr=%#x, val=%d)",
            (unsigned)hr, (int)opts12.MSPrimitivesPipelineStatisticIncludesCulledPrimitives);
    destroy_mock_device(device);
}

int main(void)
{
    test_abi_and_layout();
    test_query_heap_create_and_cleanup();
    test_command_list_paired_queries();
    test_command_list_fallback_no_mesh_queries();
    test_cpu_resolve();
    test_device_virtual_query_pools();
    test_mesh_pipeline_stats_caps();

    if (failures)
    {
        fprintf(stderr, "pipeline_stats1_test: %u failure(s).\n", failures);
        return 1;
    }

    printf("pipeline_stats1_test: PASS (BD-501 ABI/layout, paired meshShaderQueries pools, Begin/End/Resolve, fallback, CPU resolve, OPTIONS9/OPTIONS12 caps).\n");
    return 0;
}
