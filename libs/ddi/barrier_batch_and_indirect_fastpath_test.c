/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: LGPL-2.1-or-later
 *
 * Offline host unit tests for vkd3d-proton CPU Perf Wave 1A + 1C:
 * - Part 1A: Inline 16-entry barrier_batch (< 4 KiB stack frame, zero __chkstk),
 *   lazy 64-entry overflow allocation and dedup preservation, >64 auto-flush,
 *   OOM flush fallback, and overflow cleanup on command list release.
 * - Part 1C-1: SetPipelineState VS<->MS pure_heap_push no-invalidate fast/slow paths,
 *   dirty_vbos/topology restoration on MS->VS, and preserved invalidation for
 *   pure_heap_push == false and COMPUTE -> GRAPHICS.
 * - Part 1C-2: ExecuteIndirect fast path for DRAW, DRAW_INDEXED, and DISPATCH_MESH
 *   (with and without count_buffer), slow-path fast_draw_blockers refresh, and
 *   slow-path fallbacks for non-eligible signatures/states.
 */
#define VKD3D_DBG_CHANNEL VKD3D_DBG_CHANNEL_API

#include "root_signature_test_device.h"

static unsigned int checks;

#undef CHECK
#define CHECK(cond, ...) do { \
    ++checks; \
    if (!(cond)) { \
        fprintf(stderr, "FAIL (%s:%d): ", __FILE__, __LINE__); \
        fprintf(stderr, __VA_ARGS__); \
        fprintf(stderr, "\n"); \
        ++failures; \
    } \
} while (0)

#define MAX_RECORDED_BARRIERS 16
#define GPU_PUSH_DATA_BYTES 256

static struct
{
    uint64_t next_handle;

    unsigned int pipeline_barrier2_calls;
    uint32_t barrier_image_counts[MAX_RECORDED_BARRIERS];
    uint32_t total_image_barriers;

    unsigned int push_data_calls;
    unsigned int push_constants_calls;
    uint8_t gpu_push_data[GPU_PUSH_DATA_BYTES];

    unsigned int begin_rendering_calls;
    unsigned int end_rendering_calls;
    unsigned int begin_cond_render_calls;
    unsigned int end_cond_render_calls;
    unsigned int bind_pipeline_calls;
    VkPipeline last_bound_pipeline;

    unsigned int bind_ib2_calls;
    unsigned int bind_ib3_calls;
    unsigned int bind_vb2_calls;
    unsigned int bind_vb3_calls;
    uint32_t last_vb3_first;
    uint32_t last_vb3_count;
    VkBindVertexBuffer3InfoKHR last_vb3_infos[4];
    unsigned int set_topology_calls;
    VkPrimitiveTopology last_topology;

    unsigned int draw_calls;
    unsigned int draw_indexed_calls;
    unsigned int draw_mesh_calls;

    unsigned int draw_indirect_calls;
    unsigned int draw_indirect_count_calls;
    unsigned int draw_indexed_indirect_calls;
    unsigned int draw_indexed_indirect_count_calls;
    unsigned int draw_mesh_indirect_calls;
    unsigned int draw_mesh_indirect_count_calls;

    VkBuffer last_indirect_buf;
    VkDeviceSize last_indirect_offset;
    VkBuffer last_count_buf;
    VkDeviceSize last_count_offset;
    uint32_t last_indirect_draw_count;
    uint32_t last_indirect_stride;
} g_mock;

static struct vkd3d_queue_family_info g_direct_qf;

static void mock_reset_counters(void)
{
    g_mock.pipeline_barrier2_calls = 0;
    memset(g_mock.barrier_image_counts, 0, sizeof(g_mock.barrier_image_counts));
    g_mock.total_image_barriers = 0;

    g_mock.push_data_calls = 0;
    g_mock.push_constants_calls = 0;

    g_mock.begin_rendering_calls = 0;
    g_mock.end_rendering_calls = 0;
    g_mock.begin_cond_render_calls = 0;
    g_mock.end_cond_render_calls = 0;
    g_mock.bind_pipeline_calls = 0;
    g_mock.last_bound_pipeline = VK_NULL_HANDLE;

    g_mock.bind_ib2_calls = 0;
    g_mock.bind_ib3_calls = 0;
    g_mock.bind_vb2_calls = 0;
    g_mock.bind_vb3_calls = 0;
    g_mock.last_vb3_first = 0;
    g_mock.last_vb3_count = 0;
    memset(g_mock.last_vb3_infos, 0, sizeof(g_mock.last_vb3_infos));
    g_mock.set_topology_calls = 0;
    g_mock.last_topology = VK_PRIMITIVE_TOPOLOGY_MAX_ENUM;

    g_mock.draw_calls = 0;
    g_mock.draw_indexed_calls = 0;
    g_mock.draw_mesh_calls = 0;

    g_mock.draw_indirect_calls = 0;
    g_mock.draw_indirect_count_calls = 0;
    g_mock.draw_indexed_indirect_calls = 0;
    g_mock.draw_indexed_indirect_count_calls = 0;
    g_mock.draw_mesh_indirect_calls = 0;
    g_mock.draw_mesh_indirect_count_calls = 0;

    g_mock.last_indirect_buf = VK_NULL_HANDLE;
    g_mock.last_indirect_offset = 0;
    g_mock.last_count_buf = VK_NULL_HANDLE;
    g_mock.last_count_offset = 0;
    g_mock.last_indirect_draw_count = 0;
    g_mock.last_indirect_stride = 0;
}

static void mock_reset_all(void)
{
    memset(&g_mock, 0, sizeof(g_mock));
    g_mock.next_handle = 0xa000u;
    memset(g_mock.gpu_push_data, 0xaa, sizeof(g_mock.gpu_push_data));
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
    for (i = 0; i < pAllocateInfo->commandBufferCount; ++i)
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

static void VKAPI_CALL mock_vkCmdPipelineBarrier2(VkCommandBuffer cmd,
        const VkDependencyInfo *pDependencyInfo)
{
    uint32_t img_count = pDependencyInfo ? pDependencyInfo->imageMemoryBarrierCount : 0;
    (void)cmd;
    if (g_mock.pipeline_barrier2_calls < MAX_RECORDED_BARRIERS)
        g_mock.barrier_image_counts[g_mock.pipeline_barrier2_calls] = img_count;
    g_mock.pipeline_barrier2_calls++;
    g_mock.total_image_barriers += img_count;
}

static void VKAPI_CALL mock_vkCmdBeginRendering(VkCommandBuffer cmd,
        const VkRenderingInfo *pRenderingInfo)
{
    (void)cmd; (void)pRenderingInfo;
    g_mock.begin_rendering_calls++;
}

static void VKAPI_CALL mock_vkCmdEndRendering(VkCommandBuffer cmd)
{
    (void)cmd;
    g_mock.end_rendering_calls++;
}

static void VKAPI_CALL mock_vkCmdBeginConditionalRenderingEXT(VkCommandBuffer cmd,
        const VkConditionalRenderingBeginInfoEXT *info)
{
    (void)cmd; (void)info;
    g_mock.begin_cond_render_calls++;
}

static void VKAPI_CALL mock_vkCmdEndConditionalRenderingEXT(VkCommandBuffer cmd)
{
    (void)cmd;
    g_mock.end_cond_render_calls++;
}

static void VKAPI_CALL mock_vkCmdBindPipeline(VkCommandBuffer cmd,
        VkPipelineBindPoint bindPoint, VkPipeline pipeline)
{
    (void)cmd; (void)bindPoint;
    g_mock.bind_pipeline_calls++;
    g_mock.last_bound_pipeline = pipeline;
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
    (void)cmd;
    g_mock.set_topology_calls++;
    g_mock.last_topology = topo;
}

static void VKAPI_CALL mock_vkCmdSetPrimitiveRestartEnable(VkCommandBuffer cmd, VkBool32 enable)
{
    (void)cmd; (void)enable;
}

static void VKAPI_CALL mock_vkCmdSetPrimitiveRestartIndexEXT(VkCommandBuffer cmd, uint32_t restartIndex)
{
    (void)cmd; (void)restartIndex;
}

static void VKAPI_CALL mock_vkCmdSetStencilWriteMask(VkCommandBuffer cmd,
        VkStencilFaceFlags faceMask, uint32_t writeMask)
{
    (void)cmd; (void)faceMask; (void)writeMask;
}

static void VKAPI_CALL mock_vkCmdSetRasterizationSamplesEXT(VkCommandBuffer cmd,
        VkSampleCountFlagBits samples)
{
    (void)cmd; (void)samples;
}

static void VKAPI_CALL mock_vkCmdBindResourceHeapEXT(VkCommandBuffer cmd,
        const VkBindHeapInfoEXT *info)
{
    (void)cmd; (void)info;
}

static void VKAPI_CALL mock_vkCmdBindSamplerHeapEXT(VkCommandBuffer cmd,
        const VkBindHeapInfoEXT *info)
{
    (void)cmd; (void)info;
}

static void VKAPI_CALL mock_vkCmdBindDescriptorSets(VkCommandBuffer cmd,
        VkPipelineBindPoint bindPoint, VkPipelineLayout layout, uint32_t firstSet,
        uint32_t descriptorSetCount, const VkDescriptorSet *pDescriptorSets,
        uint32_t dynamicOffsetCount, const uint32_t *pDynamicOffsets)
{
    (void)cmd; (void)bindPoint; (void)layout; (void)firstSet;
    (void)descriptorSetCount; (void)pDescriptorSets;
    (void)dynamicOffsetCount; (void)pDynamicOffsets;
}

static void VKAPI_CALL mock_vkCmdPushDataEXT(VkCommandBuffer cmd, const VkPushDataInfoEXT *pPushDataInfo)
{
    (void)cmd;
    g_mock.push_data_calls++;
    if (pPushDataInfo->offset + pPushDataInfo->data.size <= GPU_PUSH_DATA_BYTES)
        memcpy(g_mock.gpu_push_data + pPushDataInfo->offset,
                pPushDataInfo->data.address, pPushDataInfo->data.size);
}

static void VKAPI_CALL mock_vkCmdPushConstants(VkCommandBuffer cmd, VkPipelineLayout layout,
        VkShaderStageFlags stageFlags, uint32_t offset, uint32_t size, const void *pValues)
{
    (void)cmd; (void)layout; (void)stageFlags;
    g_mock.push_constants_calls++;
    if (offset + size <= GPU_PUSH_DATA_BYTES)
        memcpy(g_mock.gpu_push_data + offset, pValues, size);
}

static void VKAPI_CALL mock_vkCmdBindIndexBuffer2KHR(VkCommandBuffer cmd,
        VkBuffer buffer, VkDeviceSize offset, VkDeviceSize size, VkIndexType indexType)
{
    (void)cmd; (void)buffer; (void)offset; (void)size; (void)indexType;
    g_mock.bind_ib2_calls++;
}

static void VKAPI_CALL mock_vkCmdBindIndexBuffer3KHR(VkCommandBuffer cmd,
        const VkBindIndexBuffer3InfoKHR *pInfo)
{
    (void)cmd; (void)pInfo;
    g_mock.bind_ib3_calls++;
}

static void VKAPI_CALL mock_vkCmdBindVertexBuffers2(VkCommandBuffer cmd,
        uint32_t firstBinding, uint32_t bindingCount, const VkBuffer *pBuffers,
        const VkDeviceSize *pOffsets, const VkDeviceSize *pSizes, const VkDeviceSize *pStrides)
{
    (void)cmd; (void)firstBinding; (void)bindingCount;
    (void)pBuffers; (void)pOffsets; (void)pSizes; (void)pStrides;
    g_mock.bind_vb2_calls++;
}

static void VKAPI_CALL mock_vkCmdBindVertexBuffers3KHR(VkCommandBuffer cmd,
        uint32_t firstBinding, uint32_t bindingCount, const VkBindVertexBuffer3InfoKHR *pBindingInfos)
{
    uint32_t i;
    (void)cmd;
    g_mock.bind_vb3_calls++;
    g_mock.last_vb3_first = firstBinding;
    g_mock.last_vb3_count = bindingCount;
    for (i = 0; i < bindingCount && i < ARRAY_SIZE(g_mock.last_vb3_infos); ++i)
        g_mock.last_vb3_infos[i] = pBindingInfos[i];
}

static void VKAPI_CALL mock_vkCmdDraw(VkCommandBuffer cmd,
        uint32_t vertexCount, uint32_t instanceCount, uint32_t firstVertex, uint32_t firstInstance)
{
    (void)cmd; (void)vertexCount; (void)instanceCount; (void)firstVertex; (void)firstInstance;
    g_mock.draw_calls++;
}

static void VKAPI_CALL mock_vkCmdDrawIndexed(VkCommandBuffer cmd,
        uint32_t indexCount, uint32_t instanceCount, uint32_t firstIndex,
        int32_t vertexOffset, uint32_t firstInstance)
{
    (void)cmd; (void)indexCount; (void)instanceCount;
    (void)firstIndex; (void)vertexOffset; (void)firstInstance;
    g_mock.draw_indexed_calls++;
}

static void VKAPI_CALL mock_vkCmdDrawMeshTasksEXT(VkCommandBuffer cmd,
        uint32_t x, uint32_t y, uint32_t z)
{
    (void)cmd; (void)x; (void)y; (void)z;
    g_mock.draw_mesh_calls++;
}

static void VKAPI_CALL mock_vkCmdDrawIndirect(VkCommandBuffer cmd,
        VkBuffer buffer, VkDeviceSize offset, uint32_t drawCount, uint32_t stride)
{
    (void)cmd;
    g_mock.draw_indirect_calls++;
    g_mock.last_indirect_buf = buffer;
    g_mock.last_indirect_offset = offset;
    g_mock.last_count_buf = VK_NULL_HANDLE;
    g_mock.last_count_offset = 0;
    g_mock.last_indirect_draw_count = drawCount;
    g_mock.last_indirect_stride = stride;
}

static void VKAPI_CALL mock_vkCmdDrawIndirectCount(VkCommandBuffer cmd,
        VkBuffer buffer, VkDeviceSize offset, VkBuffer countBuffer, VkDeviceSize countBufferOffset,
        uint32_t maxDrawCount, uint32_t stride)
{
    (void)cmd;
    g_mock.draw_indirect_count_calls++;
    g_mock.last_indirect_buf = buffer;
    g_mock.last_indirect_offset = offset;
    g_mock.last_count_buf = countBuffer;
    g_mock.last_count_offset = countBufferOffset;
    g_mock.last_indirect_draw_count = maxDrawCount;
    g_mock.last_indirect_stride = stride;
}

static void VKAPI_CALL mock_vkCmdDrawIndexedIndirect(VkCommandBuffer cmd,
        VkBuffer buffer, VkDeviceSize offset, uint32_t drawCount, uint32_t stride)
{
    (void)cmd;
    g_mock.draw_indexed_indirect_calls++;
    g_mock.last_indirect_buf = buffer;
    g_mock.last_indirect_offset = offset;
    g_mock.last_count_buf = VK_NULL_HANDLE;
    g_mock.last_count_offset = 0;
    g_mock.last_indirect_draw_count = drawCount;
    g_mock.last_indirect_stride = stride;
}

static void VKAPI_CALL mock_vkCmdDrawIndexedIndirectCount(VkCommandBuffer cmd,
        VkBuffer buffer, VkDeviceSize offset, VkBuffer countBuffer, VkDeviceSize countBufferOffset,
        uint32_t maxDrawCount, uint32_t stride)
{
    (void)cmd;
    g_mock.draw_indexed_indirect_count_calls++;
    g_mock.last_indirect_buf = buffer;
    g_mock.last_indirect_offset = offset;
    g_mock.last_count_buf = countBuffer;
    g_mock.last_count_offset = countBufferOffset;
    g_mock.last_indirect_draw_count = maxDrawCount;
    g_mock.last_indirect_stride = stride;
}

static void VKAPI_CALL mock_vkCmdDrawMeshTasksIndirectEXT(VkCommandBuffer cmd,
        VkBuffer buffer, VkDeviceSize offset, uint32_t drawCount, uint32_t stride)
{
    (void)cmd;
    g_mock.draw_mesh_indirect_calls++;
    g_mock.last_indirect_buf = buffer;
    g_mock.last_indirect_offset = offset;
    g_mock.last_count_buf = VK_NULL_HANDLE;
    g_mock.last_count_offset = 0;
    g_mock.last_indirect_draw_count = drawCount;
    g_mock.last_indirect_stride = stride;
}

static void VKAPI_CALL mock_vkCmdDrawMeshTasksIndirectCountEXT(VkCommandBuffer cmd,
        VkBuffer buffer, VkDeviceSize offset, VkBuffer countBuffer, VkDeviceSize countBufferOffset,
        uint32_t maxDrawCount, uint32_t stride)
{
    (void)cmd;
    g_mock.draw_mesh_indirect_count_calls++;
    g_mock.last_indirect_buf = buffer;
    g_mock.last_indirect_offset = offset;
    g_mock.last_count_buf = countBuffer;
    g_mock.last_count_offset = countBufferOffset;
    g_mock.last_indirect_draw_count = maxDrawCount;
    g_mock.last_indirect_stride = stride;
}

static void VKAPI_CALL mock_vkCmdBeginQuery(VkCommandBuffer cmd,
        VkQueryPool queryPool, uint32_t query, VkQueryControlFlags flags)
{
    (void)cmd; (void)queryPool; (void)query; (void)flags;
}

static void VKAPI_CALL mock_vkCmdEndQuery(VkCommandBuffer cmd, VkQueryPool queryPool, uint32_t query)
{
    (void)cmd; (void)queryPool; (void)query;
}

static void VKAPI_CALL mock_vkCmdResetQueryPool(VkCommandBuffer cmd, VkQueryPool queryPool,
        uint32_t firstQuery, uint32_t queryCount)
{
    (void)cmd; (void)queryPool; (void)firstQuery; (void)queryCount;
}

static struct d3d12_device *create_test_device(enum rs_test_binding_model model)
{
    struct d3d12_device *device = rs_test_create_device(model);
    if (!device)
        return NULL;

    vkd3d_va_map_init(&device->memory_allocator.va_map);

    device->device_info.properties2.properties.limits.maxFramebufferWidth = 16384;
    device->device_info.properties2.properties.limits.maxFramebufferHeight = 16384;
    device->device_info.properties2.properties.limits.maxFramebufferLayers = 2048;
    device->vk_info.device_limits = device->device_info.properties2.properties.limits;
    device->device_info.vulkan_1_2_features.drawIndirectCount = VK_TRUE;
    device->device_info.device_address_commands_features.deviceAddressCommands = VK_TRUE;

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
    device->vk_procs.vkCmdPipelineBarrier2 = mock_vkCmdPipelineBarrier2;
    device->vk_procs.vkCmdBeginRendering = mock_vkCmdBeginRendering;
    device->vk_procs.vkCmdEndRendering = mock_vkCmdEndRendering;
    device->vk_procs.vkCmdBeginConditionalRenderingEXT = mock_vkCmdBeginConditionalRenderingEXT;
    device->vk_procs.vkCmdEndConditionalRenderingEXT = mock_vkCmdEndConditionalRenderingEXT;
    device->vk_procs.vkCmdBindPipeline = mock_vkCmdBindPipeline;
    device->vk_procs.vkCmdSetViewportWithCount = mock_vkCmdSetViewportWithCount;
    device->vk_procs.vkCmdSetScissorWithCount = mock_vkCmdSetScissorWithCount;
    device->vk_procs.vkCmdSetPrimitiveTopology = mock_vkCmdSetPrimitiveTopology;
    device->vk_procs.vkCmdSetPrimitiveRestartEnable = mock_vkCmdSetPrimitiveRestartEnable;
    device->vk_procs.vkCmdSetPrimitiveRestartIndexEXT = mock_vkCmdSetPrimitiveRestartIndexEXT;
    device->vk_procs.vkCmdSetStencilWriteMask = mock_vkCmdSetStencilWriteMask;
    device->vk_procs.vkCmdSetRasterizationSamplesEXT = mock_vkCmdSetRasterizationSamplesEXT;
    device->vk_procs.vkCmdBindResourceHeapEXT = mock_vkCmdBindResourceHeapEXT;
    device->vk_procs.vkCmdBindSamplerHeapEXT = mock_vkCmdBindSamplerHeapEXT;
    device->vk_procs.vkCmdBindDescriptorSets = mock_vkCmdBindDescriptorSets;
    device->vk_procs.vkCmdPushDataEXT = mock_vkCmdPushDataEXT;
    device->vk_procs.vkCmdPushConstants = mock_vkCmdPushConstants;
    device->vk_procs.vkCmdBindIndexBuffer2KHR = mock_vkCmdBindIndexBuffer2KHR;
    device->vk_procs.vkCmdBindIndexBuffer3KHR = mock_vkCmdBindIndexBuffer3KHR;
    device->vk_procs.vkCmdBindVertexBuffers2 = mock_vkCmdBindVertexBuffers2;
    device->vk_procs.vkCmdBindVertexBuffers3KHR = mock_vkCmdBindVertexBuffers3KHR;
    device->vk_procs.vkCmdDraw = mock_vkCmdDraw;
    device->vk_procs.vkCmdDrawIndexed = mock_vkCmdDrawIndexed;
    device->vk_procs.vkCmdDrawMeshTasksEXT = mock_vkCmdDrawMeshTasksEXT;
    device->vk_procs.vkCmdDrawIndirect = mock_vkCmdDrawIndirect;
    device->vk_procs.vkCmdDrawIndirectCount = mock_vkCmdDrawIndirectCount;
    device->vk_procs.vkCmdDrawIndexedIndirect = mock_vkCmdDrawIndexedIndirect;
    device->vk_procs.vkCmdDrawIndexedIndirectCount = mock_vkCmdDrawIndexedIndirectCount;
    device->vk_procs.vkCmdDrawMeshTasksIndirectEXT = mock_vkCmdDrawMeshTasksIndirectEXT;
    device->vk_procs.vkCmdDrawMeshTasksIndirectCountEXT = mock_vkCmdDrawMeshTasksIndirectCountEXT;
    device->vk_procs.vkCmdBeginQuery = mock_vkCmdBeginQuery;
    device->vk_procs.vkCmdEndQuery = mock_vkCmdEndQuery;
    device->vk_procs.vkCmdResetQueryPool = mock_vkCmdResetQueryPool;

    return device;
}

static void destroy_test_device(struct d3d12_device *device)
{
    vkd3d_va_map_cleanup(&device->memory_allocator.va_map);
    rs_test_destroy_device(device);
}

static struct d3d12_command_list *create_test_list(struct d3d12_device *device,
        struct d3d12_command_allocator **out_alloc)
{
    struct d3d12_command_allocator *alloc = NULL;
    struct d3d12_command_list *list = NULL;
    HRESULT hr;

    hr = d3d12_command_allocator_create(device, D3D12_COMMAND_LIST_TYPE_DIRECT, 0, &alloc);
    CHECK(SUCCEEDED(hr) && alloc != NULL, "command allocator create failed: %#x", (unsigned int)hr);
    hr = d3d12_command_list_create(device, 0, D3D12_COMMAND_LIST_TYPE_DIRECT, &list);
    CHECK(SUCCEEDED(hr) && list != NULL, "command list create failed: %#x", (unsigned int)hr);
    hr = ID3D12GraphicsCommandList10_Reset(&list->ID3D12GraphicsCommandList_iface,
            &alloc->ID3D12CommandAllocator_iface, NULL);
    CHECK(SUCCEEDED(hr), "command list reset failed: %#x", (unsigned int)hr);

    *out_alloc = alloc;
    return list;
}

static struct d3d12_root_signature *create_test_root_signature(struct d3d12_device *device)
{
    struct d3d12_root_signature *rs = NULL;
    D3D12_ROOT_PARAMETER1 params[3];
    D3D12_DESCRIPTOR_RANGE1 range;
    D3D12_ROOT_SIGNATURE_DESC1 desc;
    HRESULT hr;

    memset(params, 0, sizeof(params));
    memset(&range, 0, sizeof(range));
    memset(&desc, 0, sizeof(desc));

    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
    params[0].Descriptor.ShaderRegister = 0;
    params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    params[1].Constants.ShaderRegister = 1;
    params[1].Constants.Num32BitValues = 2;
    params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    range.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
    range.NumDescriptors = 4;
    range.BaseShaderRegister = 0;
    params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    params[2].DescriptorTable.NumDescriptorRanges = 1;
    params[2].DescriptorTable.pDescriptorRanges = &range;
    params[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    desc.NumParameters = ARRAY_SIZE(params);
    desc.pParameters = params;

    hr = rs_test_create_root_signature(device, &desc, &rs);
    CHECK(SUCCEEDED(hr) && rs != NULL, "root signature create failed: %#x", (unsigned int)hr);
    return rs;
}

static void init_vs_pso(struct d3d12_pipeline_state *pso, struct d3d12_device *device,
        VkPipeline vk_pipe, bool fast_bind)
{
    extern CONST_VTBL struct ID3D12PipelineStateVtbl d3d12_pipeline_state_vtbl;

    memset(pso, 0, sizeof(*pso));
    pso->ID3D12PipelineState_iface.lpVtbl = &d3d12_pipeline_state_vtbl;
    pso->device = device;
    pso->pipeline_type = VKD3D_PIPELINE_TYPE_GRAPHICS;
    pso->graphics.pipeline = vk_pipe;
    pso->graphics.stage_flags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    pso->graphics.stage_count = 2;
    pso->graphics.stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    pso->graphics.stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    pso->graphics.ms_desc.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    pso->graphics.ds_desc.front.writeMask = 0xffu;
    pso->graphics.ds_desc.back.writeMask = 0xffu;
    pso->graphics.vertex_buffer_mask = 0x3u;
    pso->graphics.vertex_buffer_stride_align_mask[0] = 3u;
    pso->graphics.vertex_buffer_stride_align_mask[1] = 3u;
    pso->graphics.vertex_buffer_align_mask_or = 3u;
    pso->graphics.pipeline_dynamic_states =
            VKD3D_DYNAMIC_STATE_VIEWPORT |
            VKD3D_DYNAMIC_STATE_SCISSOR |
            VKD3D_DYNAMIC_STATE_TOPOLOGY |
            VKD3D_DYNAMIC_STATE_VERTEX_BUFFER_STRIDE;
    pso->graphics.fast_bind_eligible = fast_bind;
}

static void init_ms_pso(struct d3d12_pipeline_state *pso, struct d3d12_device *device,
        VkPipeline vk_pipe, bool fast_bind)
{
    extern CONST_VTBL struct ID3D12PipelineStateVtbl d3d12_pipeline_state_vtbl;

    memset(pso, 0, sizeof(*pso));
    pso->ID3D12PipelineState_iface.lpVtbl = &d3d12_pipeline_state_vtbl;
    pso->device = device;
    pso->pipeline_type = VKD3D_PIPELINE_TYPE_MESH_GRAPHICS;
    pso->graphics.pipeline = vk_pipe;
    pso->graphics.stage_flags = VK_SHADER_STAGE_MESH_BIT_EXT | VK_SHADER_STAGE_FRAGMENT_BIT;
    pso->graphics.stage_count = 2;
    pso->graphics.stages[0].stage = VK_SHADER_STAGE_MESH_BIT_EXT;
    pso->graphics.stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    pso->graphics.ms_desc.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    pso->graphics.ds_desc.front.writeMask = 0xffu;
    pso->graphics.ds_desc.back.writeMask = 0xffu;
    pso->graphics.pipeline_dynamic_states =
            VKD3D_DYNAMIC_STATE_VIEWPORT |
            VKD3D_DYNAMIC_STATE_SCISSOR;
    pso->graphics.fast_bind_eligible = fast_bind;
}

static void init_cs_pso(struct d3d12_pipeline_state *pso, struct d3d12_device *device,
        VkPipeline vk_pipe)
{
    extern CONST_VTBL struct ID3D12PipelineStateVtbl d3d12_pipeline_state_vtbl;

    memset(pso, 0, sizeof(*pso));
    pso->ID3D12PipelineState_iface.lpVtbl = &d3d12_pipeline_state_vtbl;
    pso->device = device;
    pso->pipeline_type = VKD3D_PIPELINE_TYPE_COMPUTE;
    pso->compute.vk_pipeline = vk_pipe;
}

static void init_mock_buffer(struct d3d12_resource *res, VkBuffer vk_buf, VkDeviceSize mem_offset,
        VkDeviceAddress va)
{
    extern CONST_VTBL struct ID3D12Resource2Vtbl d3d12_resource_vtbl;

    memset(res, 0, sizeof(*res));
    res->ID3D12Resource_iface.lpVtbl = &d3d12_resource_vtbl;
    res->desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    res->desc.Width = 65536;
    res->desc.Height = 1;
    res->desc.DepthOrArraySize = 1;
    res->desc.MipLevels = 1;
    res->flags = VKD3D_RESOURCE_COMMITTED | VKD3D_RESOURCE_ALLOCATION;
    res->res.vk_buffer = vk_buf;
    res->res.va = va;
    res->mem.offset = mem_offset;
}

static void init_mock_texture(struct d3d12_resource *res, VkImage vk_img, const struct vkd3d_format *fmt)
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
    res->flags = VKD3D_RESOURCE_COMMITTED | VKD3D_RESOURCE_ALLOCATION;
    res->res.vk_image = vk_img;
    res->common_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
}

/* Part 1A: Inline 16-entry barrier_batch, lazy 64-entry overflow, dedup, >64 flush, OOM fallback. */
static void test_barrier_batch_inline_overflow_flush_and_oom(void)
{
    struct d3d12_command_allocator *alloc = NULL;
    struct d3d12_command_allocator *oom_alloc = NULL;
    struct d3d12_command_list *list = NULL;
    struct d3d12_command_list *oom_list = NULL;
    struct d3d12_device *device = NULL;
    struct d3d12_resource textures[72];
    D3D12_RESOURCE_BARRIER barriers[72];
    struct vkd3d_format rgba8_fmt;
    VkImageMemoryBarrier2 *overflow_ptr;
    size_t batch_size;
    unsigned int i;

    mock_reset_all();
    device = create_test_device(RS_TEST_DESCRIPTOR_HEAP);
    CHECK(device != NULL, "1A: heap device creation failed");
    if (!device)
        return;

    batch_size = d3d12_command_list_debug_barrier_batch_sizeof();
    CHECK(batch_size <= 1700, "1A: sizeof(d3d12_command_list_barrier_batch) must be <= 1700, got %zu", batch_size);

    memset(&rgba8_fmt, 0, sizeof(rgba8_fmt));
    rgba8_fmt.dxgi_format = DXGI_FORMAT_R8G8B8A8_UNORM;
    rgba8_fmt.vk_format = VK_FORMAT_R8G8B8A8_UNORM;
    rgba8_fmt.vk_aspect_mask = VK_IMAGE_ASPECT_COLOR_BIT;
    rgba8_fmt.plane_count = 1;

    for (i = 0; i < ARRAY_SIZE(textures); ++i)
        init_mock_texture(&textures[i], (VkImage)(uintptr_t)(0x50000u + i), &rgba8_fmt);

    list = create_test_list(device, &alloc);
    CHECK(list->barrier_batch_overflow == NULL, "1A: new command list must start with NULL barrier_batch_overflow");

    /* 1..16 unique transitions + 1 exact duplicate at slot 16 -> stays inline, zero overflow alloc. */
    for (i = 0; i < 16; ++i)
    {
        memset(&barriers[i], 0, sizeof(barriers[i]));
        barriers[i].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        barriers[i].Transition.pResource = (ID3D12Resource *)&textures[i].ID3D12Resource_iface;
        barriers[i].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        barriers[i].Transition.StateBefore = D3D12_RESOURCE_STATE_RENDER_TARGET;
        barriers[i].Transition.StateAfter = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
    }
    barriers[16] = barriers[0];

    mock_reset_counters();
    ID3D12GraphicsCommandList10_ResourceBarrier(&list->ID3D12GraphicsCommandList_iface, 17, barriers);
    CHECK(list->barrier_batch_overflow == NULL,
            "1A: 16 unique + 1 duplicate transitions must stay inline without overflow alloc");
    CHECK(g_mock.pipeline_barrier2_calls == 1 && g_mock.barrier_image_counts[0] == 16,
            "1A: inline batch expected 1 barrier with 16 images, got calls=%u count=%u",
            g_mock.pipeline_barrier2_calls, g_mock.barrier_image_counts[0]);

    /* 32 unique transitions + 4 duplicates -> spills lazily into 64-entry overflow, dedup intact. */
    for (i = 0; i < 32; ++i)
    {
        memset(&barriers[i], 0, sizeof(barriers[i]));
        barriers[i].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        barriers[i].Transition.pResource = (ID3D12Resource *)&textures[i].ID3D12Resource_iface;
        barriers[i].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        barriers[i].Transition.StateBefore = D3D12_RESOURCE_STATE_RENDER_TARGET;
        barriers[i].Transition.StateAfter = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
    }
    barriers[32] = barriers[0];
    barriers[33] = barriers[15];
    barriers[34] = barriers[16];
    barriers[35] = barriers[31];

    mock_reset_counters();
    ID3D12GraphicsCommandList10_ResourceBarrier(&list->ID3D12GraphicsCommandList_iface, 36, barriers);
    CHECK(list->barrier_batch_overflow != NULL,
            "1A: 32 unique transitions must lazily allocate barrier_batch_overflow");
    CHECK(g_mock.pipeline_barrier2_calls == 1 && g_mock.barrier_image_counts[0] == 32,
            "1A: overflow batch expected 1 barrier with 32 deduplicated images, got calls=%u count=%u",
            g_mock.pipeline_barrier2_calls, g_mock.barrier_image_counts[0]);
    overflow_ptr = list->barrier_batch_overflow;

    /* 64 unique transitions -> single Vulkan barrier, reuses existing overflow buffer. */
    for (i = 0; i < 64; ++i)
    {
        memset(&barriers[i], 0, sizeof(barriers[i]));
        barriers[i].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        barriers[i].Transition.pResource = (ID3D12Resource *)&textures[i].ID3D12Resource_iface;
        barriers[i].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        barriers[i].Transition.StateBefore = D3D12_RESOURCE_STATE_RENDER_TARGET;
        barriers[i].Transition.StateAfter = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
    }

    mock_reset_counters();
    ID3D12GraphicsCommandList10_ResourceBarrier(&list->ID3D12GraphicsCommandList_iface, 64, barriers);
    CHECK(list->barrier_batch_overflow == overflow_ptr,
            "1A: 64-entry batch must reuse existing barrier_batch_overflow buffer");
    CHECK(g_mock.pipeline_barrier2_calls == 1 && g_mock.barrier_image_counts[0] == 64,
            "1A: 64-entry batch expected 1 barrier with 64 images, got calls=%u count=%u",
            g_mock.pipeline_barrier2_calls, g_mock.barrier_image_counts[0]);

    /* 70 unique transitions -> auto-flush at 64, remaining 6 in second barrier. */
    for (i = 0; i < 70; ++i)
    {
        memset(&barriers[i], 0, sizeof(barriers[i]));
        barriers[i].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        barriers[i].Transition.pResource = (ID3D12Resource *)&textures[i].ID3D12Resource_iface;
        barriers[i].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        barriers[i].Transition.StateBefore = D3D12_RESOURCE_STATE_RENDER_TARGET;
        barriers[i].Transition.StateAfter = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
    }

    mock_reset_counters();
    ID3D12GraphicsCommandList10_ResourceBarrier(&list->ID3D12GraphicsCommandList_iface, 70, barriers);
    CHECK(g_mock.pipeline_barrier2_calls == 2 &&
            g_mock.barrier_image_counts[0] == 64 &&
            g_mock.barrier_image_counts[1] == 6 &&
            g_mock.total_image_barriers == 70,
            "1A: 70-entry batch expected 2 barriers (64 + 6), got calls=%u (%u, %u) total=%u",
            g_mock.pipeline_barrier2_calls, g_mock.barrier_image_counts[0],
            g_mock.barrier_image_counts[1], g_mock.total_image_barriers);

    /* OOM fallback on fresh list: 35 unique transitions flush in 16 + 16 + 3 without crash or loss. */
    oom_list = create_test_list(device, &oom_alloc);
    d3d12_command_list_debug_set_barrier_batch_force_oom(oom_list, true);
    mock_reset_counters();
    ID3D12GraphicsCommandList10_ResourceBarrier(&oom_list->ID3D12GraphicsCommandList_iface, 35, barriers);
    d3d12_command_list_debug_set_barrier_batch_force_oom(oom_list, false);

    CHECK(oom_list->barrier_batch_overflow == NULL,
            "1A OOM: barrier_batch_overflow must remain NULL when allocation fails");
    CHECK(g_mock.pipeline_barrier2_calls == 3 &&
            g_mock.barrier_image_counts[0] == 16 &&
            g_mock.barrier_image_counts[1] == 16 &&
            g_mock.barrier_image_counts[2] == 3 &&
            g_mock.total_image_barriers == 35,
            "1A OOM: 35 transitions expected 3 flushes (16 + 16 + 3), got calls=%u (%u, %u, %u) total=%u",
            g_mock.pipeline_barrier2_calls, g_mock.barrier_image_counts[0],
            g_mock.barrier_image_counts[1], g_mock.barrier_image_counts[2], g_mock.total_image_barriers);

    ID3D12GraphicsCommandList10_Release(&oom_list->ID3D12GraphicsCommandList_iface);
    ID3D12CommandAllocator_Release(&oom_alloc->ID3D12CommandAllocator_iface);
    ID3D12GraphicsCommandList10_Release(&list->ID3D12GraphicsCommandList_iface);
    ID3D12CommandAllocator_Release(&alloc->ID3D12CommandAllocator_iface);
    destroy_test_device(device);
}

/* Part 1C-1: SetPipelineState VS<->MS pure_heap_push no-invalidate + dirty_vbos/topology restore. */
static void test_set_pipeline_state_vs_ms_pure_heap_push(void)
{
    struct d3d12_command_allocator *alloc = NULL;
    struct d3d12_command_allocator *legacy_alloc = NULL;
    struct d3d12_root_signature *rs = NULL;
    struct d3d12_root_signature *legacy_rs = NULL;
    struct d3d12_command_list *list = NULL;
    struct d3d12_command_list *legacy_list = NULL;
    struct d3d12_device *device = NULL;
    struct d3d12_device *legacy_device = NULL;
    d3d12_command_list_iface *iface;
    struct d3d12_pipeline_state pso_vs, pso_ms, pso_vs_slow, pso_ms_slow, pso_cs;
    struct d3d12_pipeline_state legacy_vs, legacy_ms;
    D3D12_VIEWPORT vp = { 0.0f, 0.0f, 1280.0f, 720.0f, 0.0f, 1.0f };
    D3D12_RECT sc = { 0, 0, 1280, 720 };
    D3D12_VERTEX_BUFFER_VIEW vbv;
    uint32_t cvals[2] = { 0x11223344u, 0x55667788u };

    mock_reset_all();
    device = create_test_device(RS_TEST_DESCRIPTOR_HEAP);
    CHECK(device != NULL, "1C-1: heap device creation failed");
    if (!device)
        return;

    rs = create_test_root_signature(device);
    list = create_test_list(device, &alloc);
    iface = &list->ID3D12GraphicsCommandList_iface;

    init_vs_pso(&pso_vs, device, (VkPipeline)(uintptr_t)0x2001u, true);
    init_ms_pso(&pso_ms, device, (VkPipeline)(uintptr_t)0x2002u, true);
    init_vs_pso(&pso_vs_slow, device, (VkPipeline)(uintptr_t)0x2003u, false);
    init_ms_pso(&pso_ms_slow, device, (VkPipeline)(uintptr_t)0x2004u, false);
    init_cs_pso(&pso_cs, device, (VkPipeline)(uintptr_t)0x2005u);

    ID3D12GraphicsCommandList10_SetGraphicsRootSignature(iface, &rs->ID3D12RootSignature_iface);
    CHECK(list->graphics_bindings.pure_heap_push, "1C-1: expected pure_heap_push == true on heap device");
    ID3D12GraphicsCommandList10_SetGraphicsRootConstantBufferView(iface, 0, 0x40001000ull);
    ID3D12GraphicsCommandList10_SetGraphicsRoot32BitConstants(iface, 1, 2, cvals, 0);
    ID3D12GraphicsCommandList10_RSSetViewports(iface, 1, &vp);
    ID3D12GraphicsCommandList10_RSSetScissorRects(iface, 1, &sc);
    ID3D12GraphicsCommandList10_IASetPrimitiveTopology(iface, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

    vbv.BufferLocation = 0x81000000ull;
    vbv.SizeInBytes = 1024;
    vbv.StrideInBytes = 32;
    ID3D12GraphicsCommandList10_IASetVertexBuffers(iface, 0, 1, &vbv);
    vbv.BufferLocation = 0x82000000ull;
    vbv.SizeInBytes = 512;
    vbv.StrideInBytes = 16;
    ID3D12GraphicsCommandList10_IASetVertexBuffers(iface, 1, 1, &vbv);

    list->dynamic_state.rasterization_samples = VK_SAMPLE_COUNT_1_BIT;
    ID3D12GraphicsCommandList10_SetPipelineState(iface, &pso_vs.ID3D12PipelineState_iface);
    ID3D12GraphicsCommandList10_DrawInstanced(iface, 3, 1, 0, 0);
    CHECK((list->fast_draw_blockers & ~VKD3D_FAST_DRAW_BLOCK_INDEX_BUFFER) == 0,
            "1C-1: warmup draw must clear non-IB fast_draw_blockers (got %#x)",
            list->fast_draw_blockers);

    /* Fast-bind VS -> MS switch with pure_heap_push: no root param invalidation, no push data re-emit. */
    mock_reset_counters();
    ID3D12GraphicsCommandList10_SetPipelineState(iface, &pso_ms.ID3D12PipelineState_iface);
    CHECK(list->active_pipeline_type == VKD3D_PIPELINE_TYPE_MESH_GRAPHICS,
            "1C-1: VS->MS fast switch must update active_pipeline_type to MESH_GRAPHICS");
    CHECK(list->graphics_bindings.push_data_dirty_min == UINT32_MAX &&
            list->graphics_bindings.push_data_dirty_max == 0,
            "1C-1: VS->MS pure_heap_push switch must NOT invalidate push data (min=%u max=%u)",
            list->graphics_bindings.push_data_dirty_min, list->graphics_bindings.push_data_dirty_max);
    CHECK((list->fast_draw_blockers & VKD3D_FAST_DRAW_BLOCK_BINDINGS) == 0,
            "1C-1: VS->MS pure_heap_push switch must NOT latch FAST_DRAW_BLOCK_BINDINGS");

    /* Update slot 1 VB while MS PSO is bound to confirm MS->VS restores/rebinds it. */
    vbv.BufferLocation = 0x83000000ull;
    vbv.SizeInBytes = 256;
    vbv.StrideInBytes = 16;
    ID3D12GraphicsCommandList10_IASetVertexBuffers(iface, 1, 1, &vbv);

    ID3D12GraphicsCommandList10_DispatchMesh(iface, 4, 1, 1);
    CHECK(g_mock.draw_mesh_calls == 1 && g_mock.bind_pipeline_calls == 1 &&
            g_mock.last_bound_pipeline == pso_ms.graphics.pipeline,
            "1C-1: DispatchMesh after VS->MS switch must bind MS pipeline and draw mesh");
    CHECK(g_mock.push_data_calls == 0 && g_mock.begin_rendering_calls == 0,
            "1C-1: DispatchMesh after VS->MS pure_heap_push switch must skip push data & slow RP (push=%u rp=%u)",
            g_mock.push_data_calls, g_mock.begin_rendering_calls);
    CHECK(g_mock.bind_vb3_calls == 0 && (list->dynamic_state.dirty_vbos & (1u << 1)) != 0,
            "1C-1: DispatchMesh must keep slot 1 dirty_vbos intact while VERTEX_BUFFER_STRIDE is inactive");

    /* Fast-bind MS -> VS switch: still no push data invalidation, but VBs and topology MUST rebind! */
    mock_reset_counters();
    ID3D12GraphicsCommandList10_SetPipelineState(iface, &pso_vs.ID3D12PipelineState_iface);
    CHECK(list->active_pipeline_type == VKD3D_PIPELINE_TYPE_GRAPHICS,
            "1C-1: MS->VS fast switch must update active_pipeline_type to GRAPHICS");
    CHECK(list->graphics_bindings.push_data_dirty_min == UINT32_MAX &&
            list->graphics_bindings.push_data_dirty_max == 0,
            "1C-1: MS->VS pure_heap_push switch must NOT invalidate push data");

    ID3D12GraphicsCommandList10_DrawInstanced(iface, 6, 1, 0, 0);
    CHECK(g_mock.draw_calls == 1 && g_mock.bind_pipeline_calls == 1 &&
            g_mock.last_bound_pipeline == pso_vs.graphics.pipeline,
            "1C-1: DrawInstanced after MS->VS switch must bind VS pipeline and draw");
    CHECK(g_mock.push_data_calls == 0 && g_mock.begin_rendering_calls == 0,
            "1C-1: DrawInstanced after MS->VS pure_heap_push switch must skip push data & slow RP");
    CHECK(g_mock.bind_vb3_calls == 1 && g_mock.last_vb3_first == 0 && g_mock.last_vb3_count == 2 &&
            g_mock.last_vb3_infos[0].addressRange.address == 0x81000000ull &&
            g_mock.last_vb3_infos[1].addressRange.address == 0x83000000ull,
            "1C-1: MS->VS switch must rebind both VB slots with updated slot 1 address (calls=%u first=%u count=%u va1=%#llx)",
            g_mock.bind_vb3_calls, g_mock.last_vb3_first, g_mock.last_vb3_count,
            (unsigned long long)g_mock.last_vb3_infos[1].addressRange.address);
    CHECK(g_mock.set_topology_calls == 1 && g_mock.last_topology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
            "1C-1: MS->VS switch must re-emit dynamic topology (calls=%u topo=%u)",
            g_mock.set_topology_calls, (unsigned int)g_mock.last_topology);

    /* Non-fast-bind slow path VS -> MS with pure_heap_push must also skip root invalidation. */
    mock_reset_counters();
    ID3D12GraphicsCommandList10_SetPipelineState(iface, &pso_ms_slow.ID3D12PipelineState_iface);
    CHECK(list->active_pipeline_type == VKD3D_PIPELINE_TYPE_MESH_GRAPHICS &&
            list->graphics_bindings.push_data_dirty_min == UINT32_MAX &&
            list->graphics_bindings.push_data_dirty_max == 0,
            "1C-1: slow-path VS->MS pure_heap_push switch must keep push data valid");

    ID3D12GraphicsCommandList10_SetPipelineState(iface, &pso_vs_slow.ID3D12PipelineState_iface);
    CHECK(list->active_pipeline_type == VKD3D_PIPELINE_TYPE_GRAPHICS &&
            list->graphics_bindings.push_data_dirty_min == UINT32_MAX &&
            list->graphics_bindings.push_data_dirty_max == 0,
            "1C-1: slow-path MS->VS pure_heap_push switch must keep push data valid");

    /* COMPUTE -> GRAPHICS with pure_heap_push MUST still invalidate graphics push data! */
    ID3D12GraphicsCommandList10_SetPipelineState(iface, &pso_cs.ID3D12PipelineState_iface);
    CHECK(list->active_pipeline_type == VKD3D_PIPELINE_TYPE_COMPUTE,
            "1C-1: SetPipelineState(CS) must set active_pipeline_type to COMPUTE");
    ID3D12GraphicsCommandList10_SetPipelineState(iface, &pso_vs.ID3D12PipelineState_iface);
    CHECK(list->active_pipeline_type == VKD3D_PIPELINE_TYPE_GRAPHICS &&
            list->graphics_bindings.push_data_dirty_min < list->graphics_bindings.push_data_dirty_max,
            "1C-1: COMPUTE->GRAPHICS switch MUST invalidate graphics push data (min=%u max=%u)",
            list->graphics_bindings.push_data_dirty_min, list->graphics_bindings.push_data_dirty_max);

    /* pure_heap_push == false (legacy descriptor sets): VS -> MS MUST still invalidate root parameters! */
    legacy_device = create_test_device(RS_TEST_LEGACY);
    CHECK(legacy_device != NULL, "1C-1: legacy device creation failed");
    if (legacy_device)
    {
        legacy_rs = create_test_root_signature(legacy_device);
        legacy_list = create_test_list(legacy_device, &legacy_alloc);
        init_vs_pso(&legacy_vs, legacy_device, (VkPipeline)(uintptr_t)0x3001u, true);
        init_ms_pso(&legacy_ms, legacy_device, (VkPipeline)(uintptr_t)0x3002u, true);

        ID3D12GraphicsCommandList10_SetGraphicsRootSignature(&legacy_list->ID3D12GraphicsCommandList_iface,
                &legacy_rs->ID3D12RootSignature_iface);
        CHECK(!legacy_list->graphics_bindings.pure_heap_push,
                "1C-1: legacy device must have pure_heap_push == false");
        ID3D12GraphicsCommandList10_SetPipelineState(&legacy_list->ID3D12GraphicsCommandList_iface,
                &legacy_vs.ID3D12PipelineState_iface);

        /* Clear dirty masks as if a draw had flushed them. */
        vkd3d_root_parameter_mask_clear(&legacy_list->graphics_bindings.root_constant_dirty_mask);
        vkd3d_root_parameter_mask_clear(&legacy_list->graphics_bindings.root_descriptor_dirty_mask);
        legacy_list->graphics_bindings.legacy_descriptor_set_dirty_mask = 0;

        ID3D12GraphicsCommandList10_SetPipelineState(&legacy_list->ID3D12GraphicsCommandList_iface,
                &legacy_ms.ID3D12PipelineState_iface);
        CHECK(legacy_list->active_pipeline_type == VKD3D_PIPELINE_TYPE_MESH_GRAPHICS &&
                !vkd3d_root_parameter_mask_is_empty(&legacy_list->graphics_bindings.root_constant_dirty_mask),
                "1C-1: VS->MS with pure_heap_push == false MUST invalidate root parameters");

        ID3D12GraphicsCommandList10_Release(&legacy_list->ID3D12GraphicsCommandList_iface);
        ID3D12CommandAllocator_Release(&legacy_alloc->ID3D12CommandAllocator_iface);
        ID3D12RootSignature_Release(&legacy_rs->ID3D12RootSignature_iface);
        destroy_test_device(legacy_device);
    }

    ID3D12GraphicsCommandList10_Release(iface);
    ID3D12CommandAllocator_Release(&alloc->ID3D12CommandAllocator_iface);
    ID3D12RootSignature_Release(&rs->ID3D12RootSignature_iface);
    destroy_test_device(device);
}

/* Part 1C-2: ExecuteIndirect fast path for DRAW, DRAW_INDEXED, DISPATCH_MESH + negative controls. */
static void test_execute_indirect_fast_path(void)
{
    struct d3d12_command_allocator *alloc = NULL;
    struct d3d12_root_signature *rs = NULL;
    struct d3d12_command_list *list = NULL;
    struct d3d12_device *device = NULL;
    d3d12_command_list_iface *iface;
    struct d3d12_pipeline_state pso_vs, pso_ms;
    struct d3d12_command_signature *sig_draw = NULL;
    struct d3d12_command_signature *sig_draw_indexed = NULL;
    struct d3d12_command_signature *sig_dispatch_mesh = NULL;
    struct d3d12_resource arg_buf, count_buf;
    D3D12_INDIRECT_ARGUMENT_DESC arg_desc;
    D3D12_COMMAND_SIGNATURE_DESC sig_desc;
    D3D12_VIEWPORT vp = { 0.0f, 0.0f, 1920.0f, 1080.0f, 0.0f, 1.0f };
    D3D12_RECT sc = { 0, 0, 1920, 1080 };
    D3D12_INDEX_BUFFER_VIEW ibv;
    uint32_t cvals[2] = { 0xdeadbeefu, 0xcafebabeu };
    uint32_t cost_before;
    HRESULT hr;

    mock_reset_all();
    device = create_test_device(RS_TEST_DESCRIPTOR_HEAP);
    CHECK(device != NULL, "1C-2: heap device creation failed");
    if (!device)
        return;

    rs = create_test_root_signature(device);
    list = create_test_list(device, &alloc);
    iface = &list->ID3D12GraphicsCommandList_iface;

    init_vs_pso(&pso_vs, device, (VkPipeline)(uintptr_t)0x4001u, true);
    pso_vs.graphics.vertex_buffer_mask = 0;
    pso_vs.graphics.vertex_buffer_align_mask_or = 0;
    pso_vs.graphics.pipeline_dynamic_states =
            VKD3D_DYNAMIC_STATE_VIEWPORT | VKD3D_DYNAMIC_STATE_SCISSOR | VKD3D_DYNAMIC_STATE_TOPOLOGY;
    init_ms_pso(&pso_ms, device, (VkPipeline)(uintptr_t)0x4002u, true);

    memset(&arg_desc, 0, sizeof(arg_desc));
    memset(&sig_desc, 0, sizeof(sig_desc));
    sig_desc.NumArgumentDescs = 1;
    sig_desc.pArgumentDescs = &arg_desc;

    arg_desc.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DRAW;
    sig_desc.ByteStride = 20;
    hr = d3d12_command_signature_create(device, NULL, &sig_desc, &sig_draw);
    CHECK(SUCCEEDED(hr) && sig_draw != NULL, "1C-2: DRAW command signature create failed: %#x", (unsigned int)hr);

    arg_desc.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED;
    sig_desc.ByteStride = 24;
    hr = d3d12_command_signature_create(device, NULL, &sig_desc, &sig_draw_indexed);
    CHECK(SUCCEEDED(hr) && sig_draw_indexed != NULL,
            "1C-2: DRAW_INDEXED command signature create failed: %#x", (unsigned int)hr);

    arg_desc.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH;
    sig_desc.ByteStride = 16;
    hr = d3d12_command_signature_create(device, NULL, &sig_desc, &sig_dispatch_mesh);
    CHECK(SUCCEEDED(hr) && sig_dispatch_mesh != NULL,
            "1C-2: DISPATCH_MESH command signature create failed: %#x", (unsigned int)hr);

    init_mock_buffer(&arg_buf, (VkBuffer)(uintptr_t)0x7001u, 0x100u, 0x90000100ull);
    init_mock_buffer(&count_buf, (VkBuffer)(uintptr_t)0x7002u, 0x40u, 0x90010040ull);

    ID3D12GraphicsCommandList10_SetGraphicsRootSignature(iface, &rs->ID3D12RootSignature_iface);
    ID3D12GraphicsCommandList10_SetGraphicsRootConstantBufferView(iface, 0, 0x50000000ull);
    ID3D12GraphicsCommandList10_RSSetViewports(iface, 1, &vp);
    ID3D12GraphicsCommandList10_RSSetScissorRects(iface, 1, &sc);
    ID3D12GraphicsCommandList10_IASetPrimitiveTopology(iface, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    list->dynamic_state.rasterization_samples = VK_SAMPLE_COUNT_1_BIT;
    ID3D12GraphicsCommandList10_SetPipelineState(iface, &pso_vs.ID3D12PipelineState_iface);

    /* 1st ExecuteIndirect(DRAW): cold RP takes slow path, starts RP, and MUST refresh fast_draw_blockers to 0. */
    mock_reset_counters();
    ID3D12GraphicsCommandList10_ExecuteIndirect(iface, &sig_draw->ID3D12CommandSignature_iface,
            4, (ID3D12Resource *)&arg_buf.ID3D12Resource_iface, 0x20u, NULL, 0);
    CHECK(g_mock.begin_rendering_calls == 1 && g_mock.draw_indirect_calls == 1,
            "1C-2: 1st DRAW indirect expected slow RP + 1 vkCmdDrawIndirect (rp=%u draw=%u)",
            g_mock.begin_rendering_calls, g_mock.draw_indirect_calls);
    CHECK(g_mock.last_indirect_buf == arg_buf.res.vk_buffer &&
            g_mock.last_indirect_offset == 0x120u &&
            g_mock.last_indirect_draw_count == 4 &&
            g_mock.last_indirect_stride == 20,
            "1C-2: 1st DRAW indirect args mismatch (off=%#llx cnt=%u stride=%u)",
            (unsigned long long)g_mock.last_indirect_offset,
            g_mock.last_indirect_draw_count, g_mock.last_indirect_stride);
    CHECK((list->fast_draw_blockers & ~VKD3D_FAST_DRAW_BLOCK_INDEX_BUFFER) == 0 &&
            (d3d12_command_list_debug_compute_fast_draw_blockers(list) & ~VKD3D_FAST_DRAW_BLOCK_INDEX_BUFFER) == 0,
            "1C-2: execute_indirect_slow MUST refresh non-IB fast_draw_blockers to 0 (got %#x / %#x)",
            list->fast_draw_blockers, d3d12_command_list_debug_compute_fast_draw_blockers(list));

    /* 2nd consecutive ExecuteIndirect(DRAW): hits fast path with dirty root constants pushed via vkCmdPushDataEXT. */
    mock_reset_counters();
    list->inline_queues = false;
    cost_before = list->cmd.estimated_cost;
    ID3D12GraphicsCommandList10_SetGraphicsRoot32BitConstants(iface, 1, 2, cvals, 0);
    ID3D12GraphicsCommandList10_ExecuteIndirect(iface, &sig_draw->ID3D12CommandSignature_iface,
            8, (ID3D12Resource *)&arg_buf.ID3D12Resource_iface, 0x80u, NULL, 0);
    CHECK(g_mock.begin_rendering_calls == 0 && g_mock.bind_pipeline_calls == 0 &&
            g_mock.push_data_calls == 1 && g_mock.draw_indirect_calls == 1,
            "1C-2: 2nd DRAW indirect must take fast path (rp=%u pipe=%u push=%u draw=%u)",
            g_mock.begin_rendering_calls, g_mock.bind_pipeline_calls,
            g_mock.push_data_calls, g_mock.draw_indirect_calls);
    CHECK(g_mock.last_indirect_offset == 0x180u &&
            g_mock.last_indirect_draw_count == 8 &&
            g_mock.last_indirect_stride == 20 &&
            list->cmd.estimated_cost == cost_before + VKD3D_COMMAND_COST_HIGH * 8u,
            "1C-2: 2nd DRAW indirect fast path args/cost mismatch");
    list->inline_queues = true;

    /* 3rd ExecuteIndirect(DRAW) with count_buffer: hits fast path vkCmdDrawIndirectCount. */
    mock_reset_counters();
    ID3D12GraphicsCommandList10_ExecuteIndirect(iface, &sig_draw->ID3D12CommandSignature_iface,
            6, (ID3D12Resource *)&arg_buf.ID3D12Resource_iface, 0x40u, (ID3D12Resource *)&count_buf.ID3D12Resource_iface, 0x10u);
    CHECK(g_mock.begin_rendering_calls == 0 && g_mock.draw_indirect_count_calls == 1 &&
            g_mock.last_indirect_buf == arg_buf.res.vk_buffer &&
            g_mock.last_indirect_offset == 0x140u &&
            g_mock.last_count_buf == count_buf.res.vk_buffer &&
            g_mock.last_count_offset == 0x50u &&
            g_mock.last_indirect_draw_count == 6 &&
            g_mock.last_indirect_stride == 20,
            "1C-2: DRAW indirect+count fast path mismatch (calls=%u arg_off=%#llx cnt_off=%#llx)",
            g_mock.draw_indirect_count_calls,
            (unsigned long long)g_mock.last_indirect_offset,
            (unsigned long long)g_mock.last_count_offset);

    /* DRAW_INDEXED: inline IB bind + fast indirect draw, then with count_buffer. */
    ibv.BufferLocation = 0x88000000ull;
    ibv.SizeInBytes = 4096;
    ibv.Format = DXGI_FORMAT_R16_UINT;
    ID3D12GraphicsCommandList10_IASetIndexBuffer(iface, &ibv);

    mock_reset_counters();
    ID3D12GraphicsCommandList10_ExecuteIndirect(iface, &sig_draw_indexed->ID3D12CommandSignature_iface,
            3, (ID3D12Resource *)&arg_buf.ID3D12Resource_iface, 0x60u, NULL, 0);
    CHECK(g_mock.begin_rendering_calls == 0 && g_mock.bind_ib3_calls == 1 &&
            g_mock.draw_indexed_indirect_calls == 1 &&
            g_mock.last_indirect_offset == 0x160u &&
            g_mock.last_indirect_draw_count == 3 &&
            g_mock.last_indirect_stride == 24 &&
            list->fast_draw_blockers == 0,
            "1C-2: DRAW_INDEXED fast path with dirty IB failed (rp=%u ib3=%u draw=%u blockers=%#x)",
            g_mock.begin_rendering_calls, g_mock.bind_ib3_calls,
            g_mock.draw_indexed_indirect_calls, list->fast_draw_blockers);

    mock_reset_counters();
    ID3D12GraphicsCommandList10_ExecuteIndirect(iface, &sig_draw_indexed->ID3D12CommandSignature_iface,
            5, (ID3D12Resource *)&arg_buf.ID3D12Resource_iface, 0x70u, (ID3D12Resource *)&count_buf.ID3D12Resource_iface, 0x18u);
    CHECK(g_mock.begin_rendering_calls == 0 && g_mock.bind_ib3_calls == 0 &&
            g_mock.draw_indexed_indirect_count_calls == 1 &&
            g_mock.last_indirect_offset == 0x170u &&
            g_mock.last_count_buf == count_buf.res.vk_buffer &&
            g_mock.last_count_offset == 0x58u &&
            g_mock.last_indirect_draw_count == 5 &&
            g_mock.last_indirect_stride == 24,
            "1C-2: DRAW_INDEXED+count fast path failed (calls=%u)", g_mock.draw_indexed_indirect_count_calls);

    /* DISPATCH_MESH after VS->MS fast PSO switch: binds MS via fast churn, zero push data, fast indirect mesh! */
    mock_reset_counters();
    ID3D12GraphicsCommandList10_SetPipelineState(iface, &pso_ms.ID3D12PipelineState_iface);
    ID3D12GraphicsCommandList10_ExecuteIndirect(iface, &sig_dispatch_mesh->ID3D12CommandSignature_iface,
            2, (ID3D12Resource *)&arg_buf.ID3D12Resource_iface, 0x30u, NULL, 0);
    CHECK(g_mock.begin_rendering_calls == 0 && g_mock.push_data_calls == 0 &&
            g_mock.bind_pipeline_calls == 1 && g_mock.last_bound_pipeline == pso_ms.graphics.pipeline &&
            g_mock.draw_mesh_indirect_calls == 1 &&
            g_mock.last_indirect_offset == 0x130u &&
            g_mock.last_indirect_draw_count == 2 &&
            g_mock.last_indirect_stride == 16 &&
            list->fast_draw_blockers == 0,
            "1C-2: DISPATCH_MESH fast path after VS->MS switch failed (rp=%u push=%u pipe=%u mesh=%u)",
            g_mock.begin_rendering_calls, g_mock.push_data_calls,
            g_mock.bind_pipeline_calls, g_mock.draw_mesh_indirect_calls);

    mock_reset_counters();
    ID3D12GraphicsCommandList10_ExecuteIndirect(iface, &sig_dispatch_mesh->ID3D12CommandSignature_iface,
            7, (ID3D12Resource *)&arg_buf.ID3D12Resource_iface, 0x50u, (ID3D12Resource *)&count_buf.ID3D12Resource_iface, 0x20u);
    CHECK(g_mock.begin_rendering_calls == 0 && g_mock.bind_pipeline_calls == 0 &&
            g_mock.draw_mesh_indirect_count_calls == 1 &&
            g_mock.last_indirect_offset == 0x150u &&
            g_mock.last_count_buf == count_buf.res.vk_buffer &&
            g_mock.last_count_offset == 0x60u &&
            g_mock.last_indirect_draw_count == 7 &&
            g_mock.last_indirect_stride == 16,
            "1C-2: DISPATCH_MESH+count fast path failed (calls=%u)", g_mock.draw_mesh_indirect_count_calls);

    /* Negative controls: must bypass fast path cleanly. */
    /* 1. max_command_count == 0 -> no draw emitted. */
    mock_reset_counters();
    ID3D12GraphicsCommandList10_ExecuteIndirect(iface, &sig_dispatch_mesh->ID3D12CommandSignature_iface,
            0, (ID3D12Resource *)&arg_buf.ID3D12Resource_iface, 0, NULL, 0);
    CHECK(g_mock.draw_mesh_indirect_calls == 0, "1C-2 neg: max_command_count == 0 must emit 0 draws");

    /* 2. Mismatched pipeline type (MESH_GRAPHICS PSO selected, DRAW signature called) -> must bypass fast path
     * and take execute_indirect_slow (which refreshes fast_draw_blockers and rejects unbound mismatched PSO). */
    mock_reset_counters();
    list->current_pipeline = VK_NULL_HANDLE;
    list->fast_draw_blockers = VKD3D_FAST_DRAW_BLOCK_ENV;
    ID3D12GraphicsCommandList10_ExecuteIndirect(iface, &sig_draw->ID3D12CommandSignature_iface,
            1, (ID3D12Resource *)&arg_buf.ID3D12Resource_iface, 0, NULL, 0);
    CHECK(g_mock.draw_indirect_calls == 0 && list->fast_draw_blockers == VKD3D_FAST_DRAW_BLOCK_PIPELINE,
            "1C-2 neg: DRAW with MESH_GRAPHICS PSO must bypass fast path (draw=%u blockers=%#x)",
            g_mock.draw_indirect_calls, list->fast_draw_blockers);
    /* Re-bind pso_ms for the subsequent negative controls. */
    ID3D12GraphicsCommandList10_DispatchMesh(iface, 1, 1, 1);

    /* 3. argument_buffer_offset_for_command != 0 -> slow path skips (DGC skip). */
    mock_reset_counters();
    sig_dispatch_mesh->argument_buffer_offset_for_command = 4;
    ID3D12GraphicsCommandList10_ExecuteIndirect(iface, &sig_dispatch_mesh->ID3D12CommandSignature_iface,
            1, (ID3D12Resource *)&arg_buf.ID3D12Resource_iface, 0, NULL, 0);
    sig_dispatch_mesh->argument_buffer_offset_for_command = 0;
    CHECK(g_mock.draw_mesh_indirect_calls == 0,
            "1C-2 neg: non-zero argument_buffer_offset_for_command must take slow path");

    /* 4. count_buffer when drawIndirectCount == VK_FALSE -> slow path returns without drawing. */
    mock_reset_counters();
    device->device_info.vulkan_1_2_features.drawIndirectCount = VK_FALSE;
    ID3D12GraphicsCommandList10_ExecuteIndirect(iface, &sig_dispatch_mesh->ID3D12CommandSignature_iface,
            1, (ID3D12Resource *)&arg_buf.ID3D12Resource_iface, 0, (ID3D12Resource *)&count_buf.ID3D12Resource_iface, 0);
    device->device_info.vulkan_1_2_features.drawIndirectCount = VK_TRUE;
    CHECK(g_mock.draw_mesh_indirect_count_calls == 0,
            "1C-2 neg: count_buffer without drawIndirectCount must take slow path and skip draw");

    /* 5. Active blocker (e.g. non-heap / ENV blocker) forces slow path and refreshes fast_draw_blockers. */
    mock_reset_counters();
    list->fast_draw_blockers |= VKD3D_FAST_DRAW_BLOCK_ENV;
    ID3D12GraphicsCommandList10_ExecuteIndirect(iface, &sig_dispatch_mesh->ID3D12CommandSignature_iface,
            1, (ID3D12Resource *)&arg_buf.ID3D12Resource_iface, 0x10u, NULL, 0);
    CHECK(g_mock.draw_mesh_indirect_calls == 1 && list->fast_draw_blockers == 0,
            "1C-2 neg: transient blocker must fall to slow path, emit draw, and refresh fast_draw_blockers");

    /* 6. requires_state_template == true must bypass fast path and defer to DGC batch. */
    mock_reset_counters();
    sig_dispatch_mesh->requires_state_template = true;
    ID3D12GraphicsCommandList10_ExecuteIndirect(iface, &sig_dispatch_mesh->ID3D12CommandSignature_iface,
            1, (ID3D12Resource *)&arg_buf.ID3D12Resource_iface, 0x10u, NULL, 0);
    sig_dispatch_mesh->requires_state_template = false;
    CHECK(g_mock.draw_mesh_indirect_calls == 0 && list->dgc_batch.draws_count == 1 &&
            (list->fast_draw_blockers & VKD3D_FAST_DRAW_BLOCK_DGC) != 0,
            "1C-2 neg: requires_state_template must bypass fast path and queue DGC draw (mesh=%u dgc=%zu blockers=%#x)",
            g_mock.draw_mesh_indirect_calls, list->dgc_batch.draws_count, list->fast_draw_blockers);
    list->dgc_batch.draws_count = 0;

    /* 7. H1 regression: DrawInstanced leaves block_resume == false; deferred SetPredication + ExecuteIndirect
     * must take slow path to latch conditional rendering and set block_resume = true, then 2nd hits fast path. */
    {
        struct d3d12_command_allocator *pred_alloc = NULL;
        struct d3d12_command_list *pred_list = create_test_list(device, &pred_alloc);
        d3d12_command_list_iface *pred_iface = &pred_list->ID3D12GraphicsCommandList_iface;

        ID3D12GraphicsCommandList10_SetGraphicsRootSignature(pred_iface, &rs->ID3D12RootSignature_iface);
        ID3D12GraphicsCommandList10_SetGraphicsRootConstantBufferView(pred_iface, 0, 0x50000000ull);
        ID3D12GraphicsCommandList10_RSSetViewports(pred_iface, 1, &vp);
        ID3D12GraphicsCommandList10_RSSetScissorRects(pred_iface, 1, &sc);
        ID3D12GraphicsCommandList10_IASetPrimitiveTopology(pred_iface, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        pred_list->dynamic_state.rasterization_samples = VK_SAMPLE_COUNT_1_BIT;
        ID3D12GraphicsCommandList10_SetPipelineState(pred_iface, &pso_vs.ID3D12PipelineState_iface);
        ID3D12GraphicsCommandList10_DrawInstanced(pred_iface, 3, 1, 0, 0);

        CHECK(!pred_list->cmd.suspend_resume.block_resume &&
                (pred_list->fast_draw_blockers & ~VKD3D_FAST_DRAW_BLOCK_INDEX_BUFFER) == 0,
                "1C-2 H1: DrawInstanced warmup must leave block_resume == false and non-IB blockers == 0 (br=%u blockers=%#x)",
                (unsigned int)pred_list->cmd.suspend_resume.block_resume, pred_list->fast_draw_blockers);

        pred_list->predication.vk_buffer = (VkBuffer)(uintptr_t)0x7777u;
        pred_list->predication.vk_buffer_offset = 0x20u;
        pred_list->predication.enabled_on_command_buffer = true;
        pred_list->predication.current_enabled = false;
        pred_list->predication.fallback_enabled = false;

        mock_reset_counters();
        ID3D12GraphicsCommandList10_ExecuteIndirect(pred_iface, &sig_draw->ID3D12CommandSignature_iface,
                2, (ID3D12Resource *)&arg_buf.ID3D12Resource_iface, 0x10u, NULL, 0);
        CHECK(g_mock.begin_cond_render_calls == 1 &&
                pred_list->predication.current_enabled &&
                pred_list->cmd.suspend_resume.block_resume &&
                g_mock.draw_indirect_calls == 1 &&
                (pred_list->fast_draw_blockers & ~VKD3D_FAST_DRAW_BLOCK_INDEX_BUFFER) == 0,
                "1C-2 H1: ExecuteIndirect with !block_resume must take slow path and begin conditional rendering (cond=%u cur=%u br=%u draw=%u blockers=%#x)",
                g_mock.begin_cond_render_calls, (unsigned int)pred_list->predication.current_enabled,
                (unsigned int)pred_list->cmd.suspend_resume.block_resume,
                g_mock.draw_indirect_calls, pred_list->fast_draw_blockers);

        /* 2nd ExecuteIndirect now has block_resume == true and fast_draw_blockers == 0 -> hits fast path. */
        mock_reset_counters();
        pred_list->inline_queues = false;
        cost_before = pred_list->cmd.estimated_cost;
        ID3D12GraphicsCommandList10_SetGraphicsRoot32BitConstants(pred_iface, 1, 2, cvals, 0);
        ID3D12GraphicsCommandList10_ExecuteIndirect(pred_iface, &sig_draw->ID3D12CommandSignature_iface,
                4, (ID3D12Resource *)&arg_buf.ID3D12Resource_iface, 0x30u, NULL, 0);
        CHECK(g_mock.begin_cond_render_calls == 0 && g_mock.begin_rendering_calls == 0 &&
                g_mock.push_data_calls == 1 && g_mock.draw_indirect_calls == 1 &&
                g_mock.last_indirect_offset == 0x130u &&
                g_mock.last_indirect_draw_count == 4 &&
                pred_list->cmd.estimated_cost == cost_before + VKD3D_COMMAND_COST_HIGH * 4u,
                "1C-2 H1: 2nd ExecuteIndirect after block_resume latched must hit fast path (cond=%u rp=%u push=%u draw=%u)",
                g_mock.begin_cond_render_calls, g_mock.begin_rendering_calls,
                g_mock.push_data_calls, g_mock.draw_indirect_calls);

        ID3D12GraphicsCommandList10_Release(pred_iface);
        ID3D12CommandAllocator_Release(&pred_alloc->ID3D12CommandAllocator_iface);
    }

    ID3D12CommandSignature_Release(&sig_draw->ID3D12CommandSignature_iface);
    ID3D12CommandSignature_Release(&sig_draw_indexed->ID3D12CommandSignature_iface);
    ID3D12CommandSignature_Release(&sig_dispatch_mesh->ID3D12CommandSignature_iface);
    ID3D12GraphicsCommandList10_Release(iface);
    ID3D12CommandAllocator_Release(&alloc->ID3D12CommandAllocator_iface);
    ID3D12RootSignature_Release(&rs->ID3D12RootSignature_iface);
    destroy_test_device(device);
}

int main(void)
{
    test_barrier_batch_inline_overflow_flush_and_oom();
    test_set_pipeline_state_vs_ms_pure_heap_push();
    test_execute_indirect_fast_path();

    if (failures)
    {
        fprintf(stderr, "barrier_batch_and_indirect_fastpath_test: %u checks, %u failures\n", checks, failures);
        return 1;
    }

    printf("barrier_batch_and_indirect_fastpath_test: %u checks passed\n", checks);
    return 0;
}
