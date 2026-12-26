/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: LGPL-2.1-or-later
 *
 * Offline host unit tests for P010 Rev 4 Phase 1 Fast-Path 1E:
 * - Coalesced vkCmdPushDataEXT on VK_EXT_descriptor_heap across raw VA root descriptors,
 *   root 32-bit constants, and descriptor table offsets
 * - Single-branch fast draw path in DrawIndexedInstanced and DrawInstanced
 * - Compute/Graphics bind-point switching, root signature switching, and ClearState
 * - Slow-path fallbacks (dirty index buffer, dirty dynamic state, active queries,
 *   patch topology, inline redzone, legacy non-heap device)
 */
#define VKD3D_DBG_CHANNEL VKD3D_DBG_CHANNEL_API

#include "root_signature_test_device.h"
#include "copy_utils.h"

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

#define MAX_RECORDED_PUSHES 32
#define GPU_PUSH_DATA_BYTES 256

struct recorded_push
{
    uint32_t offset;
    uint32_t size;
};

static struct
{
    uint64_t next_handle;

    unsigned int push_data_calls;
    unsigned int push_constants_calls;
    struct recorded_push pushes[MAX_RECORDED_PUSHES];
    uint8_t gpu_push_data[GPU_PUSH_DATA_BYTES];

    unsigned int draw_calls;
    unsigned int draw_indexed_calls;
    unsigned int draw_mesh_calls;
    unsigned int dispatch_calls;
    unsigned int bind_ib2_calls;
    unsigned int bind_ib3_calls;
    VkBindIndexBuffer3InfoKHR last_ib3_info;
    unsigned int bind_vb2_calls;
    unsigned int bind_vb3_calls;
    uint32_t last_vb3_first;
    uint32_t last_vb3_count;
    VkBindVertexBuffer3InfoKHR last_vb3_infos[2];
    unsigned int set_viewport_calls;
    unsigned int set_scissor_calls;
    unsigned int set_topology_calls;
    VkPrimitiveTopology last_topology;
    unsigned int set_blend_constants_calls;
    float last_blend_constants[4];
    unsigned int set_prim_restart_calls;
    unsigned int set_stencil_ref_calls;
    VkStencilFaceFlags last_stencil_ref_face_mask;
    unsigned int set_stencil_write_mask_calls;
    VkStencilFaceFlags last_stencil_write_mask_face_mask;
    unsigned int set_rasterization_samples_calls;
    unsigned int begin_cond_render_calls;
    unsigned int end_cond_render_calls;
    unsigned int pipeline_barrier2_calls;
    uint32_t last_dispatch_xyz[3];
    unsigned int bind_resource_heap_calls;
    unsigned int bind_sampler_heap_calls;
    unsigned int begin_rendering_calls;
    unsigned int end_rendering_calls;
    unsigned int bind_pipeline_calls;
    unsigned int begin_query_calls;
    unsigned int write_resource_desc_calls;
    uint32_t last_write_resource_desc_count;
    VkPipeline last_bound_pipeline;
    VkBuffer last_bound_ib;
    VkBuffer last_bound_vb;
    VkDeviceSize last_vb_strides[2];

    uint32_t last_draw_count;
    uint32_t last_draw_instances;
    int32_t last_base_vertex;
} g_mock;

static struct vkd3d_queue_family_info g_direct_qf;

static void mock_reset_counters(void)
{
    g_mock.push_data_calls = 0;
    g_mock.push_constants_calls = 0;
    g_mock.draw_calls = 0;
    g_mock.draw_indexed_calls = 0;
    g_mock.draw_mesh_calls = 0;
    g_mock.dispatch_calls = 0;
    g_mock.bind_ib2_calls = 0;
    g_mock.bind_ib3_calls = 0;
    memset(&g_mock.last_ib3_info, 0, sizeof(g_mock.last_ib3_info));
    g_mock.bind_vb2_calls = 0;
    g_mock.bind_vb3_calls = 0;
    g_mock.last_vb3_first = 0;
    g_mock.last_vb3_count = 0;
    memset(g_mock.last_vb3_infos, 0, sizeof(g_mock.last_vb3_infos));
    g_mock.set_viewport_calls = 0;
    g_mock.set_scissor_calls = 0;
    g_mock.set_topology_calls = 0;
    g_mock.last_topology = VK_PRIMITIVE_TOPOLOGY_MAX_ENUM;
    g_mock.set_blend_constants_calls = 0;
    memset(g_mock.last_blend_constants, 0, sizeof(g_mock.last_blend_constants));
    g_mock.set_prim_restart_calls = 0;
    g_mock.set_stencil_ref_calls = 0;
    g_mock.last_stencil_ref_face_mask = 0;
    g_mock.set_stencil_write_mask_calls = 0;
    g_mock.last_stencil_write_mask_face_mask = 0;
    g_mock.set_rasterization_samples_calls = 0;
    g_mock.begin_cond_render_calls = 0;
    g_mock.end_cond_render_calls = 0;
    g_mock.pipeline_barrier2_calls = 0;
    memset(g_mock.last_dispatch_xyz, 0, sizeof(g_mock.last_dispatch_xyz));
    g_mock.bind_resource_heap_calls = 0;
    g_mock.bind_sampler_heap_calls = 0;
    g_mock.begin_rendering_calls = 0;
    g_mock.end_rendering_calls = 0;
    g_mock.bind_pipeline_calls = 0;
    g_mock.begin_query_calls = 0;
    g_mock.write_resource_desc_calls = 0;
    g_mock.last_write_resource_desc_count = 0;
    g_mock.last_bound_pipeline = VK_NULL_HANDLE;
    g_mock.last_bound_ib = VK_NULL_HANDLE;
    g_mock.last_bound_vb = VK_NULL_HANDLE;
    g_mock.last_vb_strides[0] = 0;
    g_mock.last_vb_strides[1] = 0;
}

static void mock_reset_all(void)
{
    memset(&g_mock, 0, sizeof(g_mock));
    g_mock.next_handle = 0x9000u;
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
    g_mock.set_viewport_calls++;
}

static void VKAPI_CALL mock_vkCmdSetScissorWithCount(VkCommandBuffer cmd,
        uint32_t count, const VkRect2D *scissors)
{
    (void)cmd; (void)count; (void)scissors;
    g_mock.set_scissor_calls++;
}

static void VKAPI_CALL mock_vkCmdBindResourceHeapEXT(VkCommandBuffer cmd,
        const VkBindHeapInfoEXT *info)
{
    (void)cmd; (void)info;
    g_mock.bind_resource_heap_calls++;
}

static void VKAPI_CALL mock_vkCmdBindSamplerHeapEXT(VkCommandBuffer cmd,
        const VkBindHeapInfoEXT *info)
{
    (void)cmd; (void)info;
    g_mock.bind_sampler_heap_calls++;
}

static void VKAPI_CALL mock_vkCmdSetPrimitiveTopology(VkCommandBuffer cmd, VkPrimitiveTopology topo)
{
    (void)cmd;
    g_mock.set_topology_calls++;
    g_mock.last_topology = topo;
}

static void VKAPI_CALL mock_vkCmdSetBlendConstants(VkCommandBuffer cmd, const float blendConstants[4])
{
    (void)cmd;
    g_mock.set_blend_constants_calls++;
    memcpy(g_mock.last_blend_constants, blendConstants, sizeof(g_mock.last_blend_constants));
}

static void VKAPI_CALL mock_vkCmdSetStencilWriteMask(VkCommandBuffer cmd,
        VkStencilFaceFlags faceMask, uint32_t writeMask)
{
    (void)cmd; (void)writeMask;
    g_mock.set_stencil_write_mask_calls++;
    g_mock.last_stencil_write_mask_face_mask = faceMask;
}

static void VKAPI_CALL mock_vkCmdSetRasterizationSamplesEXT(VkCommandBuffer cmd,
        VkSampleCountFlagBits samples)
{
    (void)cmd; (void)samples;
    g_mock.set_rasterization_samples_calls++;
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

static void VKAPI_CALL mock_vkCmdBindIndexBuffer2KHR(VkCommandBuffer cmd,
        VkBuffer buffer, VkDeviceSize offset, VkDeviceSize size, VkIndexType indexType)
{
    (void)cmd; (void)offset; (void)size; (void)indexType;
    g_mock.bind_ib2_calls++;
    g_mock.last_bound_ib = buffer;
}

static void VKAPI_CALL mock_vkCmdBindIndexBuffer3KHR(VkCommandBuffer cmd,
        const VkBindIndexBuffer3InfoKHR *pInfo)
{
    (void)cmd;
    g_mock.bind_ib3_calls++;
    if (pInfo)
        g_mock.last_ib3_info = *pInfo;
}

static void VKAPI_CALL mock_vkCmdBindVertexBuffers2(VkCommandBuffer cmd,
        uint32_t firstBinding, uint32_t bindingCount, const VkBuffer *pBuffers,
        const VkDeviceSize *pOffsets, const VkDeviceSize *pSizes, const VkDeviceSize *pStrides)
{
    uint32_t i;
    (void)cmd; (void)pOffsets; (void)pSizes;
    g_mock.bind_vb2_calls++;
    if (bindingCount && pBuffers)
        g_mock.last_bound_vb = pBuffers[0];
    if (pStrides)
    {
        for (i = 0; i < bindingCount; ++i)
        {
            if (firstBinding + i < 2)
                g_mock.last_vb_strides[firstBinding + i] = pStrides[i];
        }
    }
}

static void VKAPI_CALL mock_vkCmdBindVertexBuffers3KHR(VkCommandBuffer cmd,
        uint32_t firstBinding, uint32_t bindingCount, const VkBindVertexBuffer3InfoKHR *pBindingInfos)
{
    uint32_t i;
    (void)cmd;
    g_mock.bind_vb3_calls++;
    g_mock.last_vb3_first = firstBinding;
    g_mock.last_vb3_count = bindingCount;
    for (i = 0; i < bindingCount && i < 2; ++i)
        g_mock.last_vb3_infos[i] = pBindingInfos[i];
}

static void VKAPI_CALL mock_vkCmdSetPrimitiveRestartEnable(VkCommandBuffer cmd, VkBool32 enable)
{
    (void)cmd; (void)enable;
    g_mock.set_prim_restart_calls++;
}

static void VKAPI_CALL mock_vkCmdSetPrimitiveRestartIndexEXT(VkCommandBuffer cmd, uint32_t restartIndex)
{
    (void)cmd; (void)restartIndex;
}

static void VKAPI_CALL mock_vkCmdSetStencilReference(VkCommandBuffer cmd,
        VkStencilFaceFlags faceMask, uint32_t reference)
{
    (void)cmd; (void)reference;
    g_mock.set_stencil_ref_calls++;
    g_mock.last_stencil_ref_face_mask = faceMask;
}

static void VKAPI_CALL mock_vkCmdDrawMeshTasksEXT(VkCommandBuffer cmd,
        uint32_t x, uint32_t y, uint32_t z)
{
    (void)cmd; (void)x; (void)y; (void)z;
    g_mock.draw_mesh_calls++;
}

static void VKAPI_CALL mock_vkCmdPipelineBarrier2(VkCommandBuffer cmd,
        const VkDependencyInfo *pDependencyInfo)
{
    (void)cmd; (void)pDependencyInfo;
    g_mock.pipeline_barrier2_calls++;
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

static void VKAPI_CALL mock_vkCmdPushDataEXT(VkCommandBuffer cmd, const VkPushDataInfoEXT *pPushDataInfo)
{
    (void)cmd;
    CHECK(pPushDataInfo->sType == VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT, "bad push data sType");
    CHECK(pPushDataInfo->offset + pPushDataInfo->data.size <= GPU_PUSH_DATA_BYTES,
            "push data range [%u, %u) out of bounds",
            pPushDataInfo->offset, (unsigned int)(pPushDataInfo->offset + pPushDataInfo->data.size));

    if (g_mock.push_data_calls < MAX_RECORDED_PUSHES)
    {
        g_mock.pushes[g_mock.push_data_calls].offset = pPushDataInfo->offset;
        g_mock.pushes[g_mock.push_data_calls].size = (uint32_t)pPushDataInfo->data.size;
    }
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

static void VKAPI_CALL mock_vkCmdDraw(VkCommandBuffer cmd,
        uint32_t vertexCount, uint32_t instanceCount, uint32_t firstVertex, uint32_t firstInstance)
{
    (void)cmd; (void)firstVertex; (void)firstInstance;
    g_mock.draw_calls++;
    g_mock.last_draw_count = vertexCount;
    g_mock.last_draw_instances = instanceCount;
}

static void VKAPI_CALL mock_vkCmdDrawIndexed(VkCommandBuffer cmd,
        uint32_t indexCount, uint32_t instanceCount, uint32_t firstIndex,
        int32_t vertexOffset, uint32_t firstInstance)
{
    (void)cmd; (void)firstIndex; (void)firstInstance;
    g_mock.draw_indexed_calls++;
    g_mock.last_draw_count = indexCount;
    g_mock.last_draw_instances = instanceCount;
    g_mock.last_base_vertex = vertexOffset;
}

static void VKAPI_CALL mock_vkCmdDispatch(VkCommandBuffer cmd,
        uint32_t x, uint32_t y, uint32_t z)
{
    (void)cmd;
    g_mock.dispatch_calls++;
    g_mock.last_dispatch_xyz[0] = x;
    g_mock.last_dispatch_xyz[1] = y;
    g_mock.last_dispatch_xyz[2] = z;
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

static void VKAPI_CALL mock_vkCmdBeginQuery(VkCommandBuffer cmd,
        VkQueryPool queryPool, uint32_t query, VkQueryControlFlags flags)
{
    (void)cmd; (void)queryPool; (void)query; (void)flags;
    g_mock.begin_query_calls++;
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

static VkResult VKAPI_CALL mock_vkWriteResourceDescriptorsEXT(VkDevice device,
        uint32_t descriptorCount, const VkResourceDescriptorInfoEXT *pDescriptorInfos,
        const VkHostAddressRangeEXT *pDescriptors)
{
    uint32_t i;
    (void)device;
    g_mock.write_resource_desc_calls++;
    g_mock.last_write_resource_desc_count = descriptorCount;
    for (i = 0; i < descriptorCount; ++i)
    {
        CHECK(pDescriptorInfos[i].sType == VK_STRUCTURE_TYPE_RESOURCE_DESCRIPTOR_INFO_EXT,
                "bad VkResourceDescriptorInfoEXT sType");
        CHECK(pDescriptorInfos[i].pNext == NULL, "bad VkResourceDescriptorInfoEXT pNext");
        if (pDescriptors[i].address && pDescriptors[i].size)
            memset(pDescriptors[i].address, (int)(0x40u + (i * 0x11u) + (uint32_t)pDescriptorInfos[i].type),
                    pDescriptors[i].size);
    }
    return VK_SUCCESS;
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
    device->device_info.properties2.properties.limits.maxComputeWorkGroupCount[0] = 65535;
    device->device_info.properties2.properties.limits.maxComputeWorkGroupCount[1] = 65535;
    device->device_info.properties2.properties.limits.maxComputeWorkGroupCount[2] = 65535;
    device->vk_info.device_limits = device->device_info.properties2.properties.limits;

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
    device->vk_procs.vkCmdBindPipeline = mock_vkCmdBindPipeline;
    device->vk_procs.vkCmdSetViewportWithCount = mock_vkCmdSetViewportWithCount;
    device->vk_procs.vkCmdSetScissorWithCount = mock_vkCmdSetScissorWithCount;
    device->vk_procs.vkCmdBindResourceHeapEXT = mock_vkCmdBindResourceHeapEXT;
    device->vk_procs.vkCmdBindSamplerHeapEXT = mock_vkCmdBindSamplerHeapEXT;
    device->vk_procs.vkCmdSetPrimitiveTopology = mock_vkCmdSetPrimitiveTopology;
    device->vk_procs.vkCmdSetBlendConstants = mock_vkCmdSetBlendConstants;
    device->vk_procs.vkCmdSetStencilWriteMask = mock_vkCmdSetStencilWriteMask;
    device->vk_procs.vkCmdSetRasterizationSamplesEXT = mock_vkCmdSetRasterizationSamplesEXT;
    device->vk_procs.vkCmdBeginConditionalRenderingEXT = mock_vkCmdBeginConditionalRenderingEXT;
    device->vk_procs.vkCmdEndConditionalRenderingEXT = mock_vkCmdEndConditionalRenderingEXT;
    device->vk_procs.vkCmdBindIndexBuffer2KHR = mock_vkCmdBindIndexBuffer2KHR;
    device->vk_procs.vkCmdBindIndexBuffer3KHR = mock_vkCmdBindIndexBuffer3KHR;
    device->vk_procs.vkCmdBindVertexBuffers2 = mock_vkCmdBindVertexBuffers2;
    device->vk_procs.vkCmdBindVertexBuffers3KHR = mock_vkCmdBindVertexBuffers3KHR;
    device->vk_procs.vkCmdSetPrimitiveRestartEnable = mock_vkCmdSetPrimitiveRestartEnable;
    device->vk_procs.vkCmdSetPrimitiveRestartIndexEXT = mock_vkCmdSetPrimitiveRestartIndexEXT;
    device->vk_procs.vkCmdSetStencilReference = mock_vkCmdSetStencilReference;
    device->vk_procs.vkCmdDrawMeshTasksEXT = mock_vkCmdDrawMeshTasksEXT;
    device->vk_procs.vkCmdPipelineBarrier2 = mock_vkCmdPipelineBarrier2;
    device->vk_procs.vkCmdBeginRendering = mock_vkCmdBeginRendering;
    device->vk_procs.vkCmdEndRendering = mock_vkCmdEndRendering;
    device->vk_procs.vkCmdPushDataEXT = mock_vkCmdPushDataEXT;
    device->vk_procs.vkCmdPushConstants = mock_vkCmdPushConstants;
    device->vk_procs.vkCmdDraw = mock_vkCmdDraw;
    device->vk_procs.vkCmdDrawIndexed = mock_vkCmdDrawIndexed;
    device->vk_procs.vkCmdDispatch = mock_vkCmdDispatch;
    device->vk_procs.vkCmdBindDescriptorSets = mock_vkCmdBindDescriptorSets;
    device->vk_procs.vkCmdBeginQuery = mock_vkCmdBeginQuery;
    device->vk_procs.vkCmdEndQuery = mock_vkCmdEndQuery;
    device->vk_procs.vkCmdResetQueryPool = mock_vkCmdResetQueryPool;
    device->vk_procs.vkWriteResourceDescriptorsEXT = mock_vkWriteResourceDescriptorsEXT;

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

static void init_graphics_pso(struct d3d12_pipeline_state *pso, struct d3d12_device *device,
        VkPipeline vk_pipe)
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
    pso->graphics.pipeline_dynamic_states = VKD3D_DYNAMIC_STATE_VIEWPORT |
            VKD3D_DYNAMIC_STATE_SCISSOR | VKD3D_DYNAMIC_STATE_TOPOLOGY;
}

static void init_compute_pso(struct d3d12_pipeline_state *pso, struct d3d12_device *device,
        VkPipeline vk_pipe)
{
    extern CONST_VTBL struct ID3D12PipelineStateVtbl d3d12_pipeline_state_vtbl;

    memset(pso, 0, sizeof(*pso));
    pso->ID3D12PipelineState_iface.lpVtbl = &d3d12_pipeline_state_vtbl;
    pso->device = device;
    pso->pipeline_type = VKD3D_PIPELINE_TYPE_COMPUTE;
    pso->compute.vk_pipeline = vk_pipe;
}

static D3D12_GPU_DESCRIPTOR_HANDLE make_embedded_table_handle(struct d3d12_device *device, uint32_t offset)
{
    D3D12_GPU_DESCRIPTOR_HANDLE h;
    h.ptr = VKD3D_RESOURCE_EMBEDDED_RESOURCE_HEAP_MASK |
            ((uint64_t)offset << device->bindless_state.cbv_srv_uav_size_log2);
    return h;
}

static uint64_t read_u64(const uint8_t *buf, uint32_t offset)
{
    uint64_t v = 0;
    memcpy(&v, buf + offset, sizeof(v));
    return v;
}

static uint32_t read_u32(const uint8_t *buf, uint32_t offset)
{
    uint32_t v = 0;
    memcpy(&v, buf + offset, sizeof(v));
    return v;
}

/* Test 1: Contiguous draw-loop root layout (2 root CBVs + 2 descriptor tables = 24B contiguous). */
static void test_concert_coalesced_fast_draw(void)
{
    struct d3d12_command_allocator *alloc = NULL;
    struct d3d12_root_signature *rs = NULL;
    struct d3d12_pipeline_state gfx_pso;
    struct d3d12_command_list *list;
    struct d3d12_device *device;
    d3d12_command_list_iface *iface;
    D3D12_ROOT_PARAMETER1 params[4];
    D3D12_DESCRIPTOR_RANGE1 ranges[2];
    D3D12_ROOT_SIGNATURE_DESC1 desc;
    D3D12_VIEWPORT vp = { 0.0f, 0.0f, 1920.0f, 1080.0f, 0.0f, 1.0f };
    D3D12_RECT sc = { 0, 0, 1920, 1080 };
    uint32_t cost_before;
    HRESULT hr;

    mock_reset_all();
    device = create_test_device(RS_TEST_DESCRIPTOR_HEAP);
    CHECK(device != NULL, "heap device creation failed");
    if (!device)
        return;

    memset(params, 0, sizeof(params));
    memset(ranges, 0, sizeof(ranges));
    memset(&desc, 0, sizeof(desc));

    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
    params[0].Descriptor.ShaderRegister = 0;
    params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
    params[1].Descriptor.ShaderRegister = 1;
    params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    ranges[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
    ranges[0].NumDescriptors = 4;
    ranges[0].BaseShaderRegister = 0;
    params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    params[2].DescriptorTable.NumDescriptorRanges = 1;
    params[2].DescriptorTable.pDescriptorRanges = &ranges[0];
    params[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;

    ranges[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
    ranges[1].NumDescriptors = 4;
    ranges[1].BaseShaderRegister = 4;
    params[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    params[3].DescriptorTable.NumDescriptorRanges = 1;
    params[3].DescriptorTable.pDescriptorRanges = &ranges[1];
    params[3].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;

    desc.NumParameters = 4;
    desc.pParameters = params;

    hr = rs_test_create_root_signature(device, &desc, &rs);
    CHECK(SUCCEEDED(hr) && rs != NULL, "rs create failed: %#x", (unsigned int)hr);
    CHECK(rs->descriptor_table_offset == 16, "expected table offset 16, got %u", rs->descriptor_table_offset);
    CHECK(rs->descriptor_table_count == 2, "expected 2 tables, got %u", rs->descriptor_table_count);

    list = create_test_list(device, &alloc);
    iface = &list->ID3D12GraphicsCommandList_iface;
    init_graphics_pso(&gfx_pso, device, (VkPipeline)(uintptr_t)0x101u);

    ID3D12GraphicsCommandList10_SetPipelineState(iface, &gfx_pso.ID3D12PipelineState_iface);
    ID3D12GraphicsCommandList10_SetGraphicsRootSignature(iface, &rs->ID3D12RootSignature_iface);
    ID3D12GraphicsCommandList10_IASetPrimitiveTopology(iface, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    ID3D12GraphicsCommandList10_RSSetViewports(iface, 1, &vp);
    ID3D12GraphicsCommandList10_RSSetScissorRects(iface, 1, &sc);
    ID3D12GraphicsCommandList10_SetGraphicsRootConstantBufferView(iface, 0, 0x10000000ull);
    ID3D12GraphicsCommandList10_SetGraphicsRootConstantBufferView(iface, 1, 0x20000000ull);
    ID3D12GraphicsCommandList10_SetGraphicsRootDescriptorTable(iface, 2, make_embedded_table_handle(device, 11));
    ID3D12GraphicsCommandList10_SetGraphicsRootDescriptorTable(iface, 3, make_embedded_table_handle(device, 22));

    /* Draw 1: cold path begins render pass, binds pipeline, and pushes full [0, 24) in 1 call. */
    mock_reset_counters();
    ID3D12GraphicsCommandList10_DrawIndexedInstanced(iface, 36, 1, 0, 5, 0);
    CHECK(g_mock.begin_rendering_calls == 1, "draw 1 should begin rendering once, got %u", g_mock.begin_rendering_calls);
    CHECK(g_mock.push_data_calls == 1, "draw 1 should coalesce into 1 push data call, got %u", g_mock.push_data_calls);
    CHECK(g_mock.pushes[0].offset == 0 && g_mock.pushes[0].size == 24,
            "draw 1 push range expected [0, 24), got [%u, %u)",
            g_mock.pushes[0].offset, g_mock.pushes[0].offset + g_mock.pushes[0].size);
    CHECK(read_u64(g_mock.gpu_push_data, 0) == 0x10000000ull, "cbv0 mismatch");
    CHECK(read_u64(g_mock.gpu_push_data, 8) == 0x20000000ull, "cbv1 mismatch");
    CHECK(read_u32(g_mock.gpu_push_data, 16) == 11u, "table0 mismatch");
    CHECK(read_u32(g_mock.gpu_push_data, 20) == 22u, "table1 mismatch");
    CHECK(g_mock.draw_indexed_calls == 1 && g_mock.last_draw_count == 36 && g_mock.last_base_vertex == 5,
            "draw 1 indexed args mismatch");

    /* Draw 2: steady-state fast path - update CBV 1 + table 2 -> 1 push [8, 20) (12 bytes). */
    mock_reset_counters();
    cost_before = list->cmd.estimated_cost;
    CHECK(list->fast_draw_blockers == 0 && d3d12_command_list_debug_compute_fast_draw_blockers(list) == 0,
            "draw 2 expected zero fast_draw_blockers (cached=%#x auth=%#x)",
            list->fast_draw_blockers, d3d12_command_list_debug_compute_fast_draw_blockers(list));
    ID3D12GraphicsCommandList10_SetGraphicsRootConstantBufferView(iface, 1, 0x20001000ull);
    ID3D12GraphicsCommandList10_SetGraphicsRootDescriptorTable(iface, 2, make_embedded_table_handle(device, 33));
    ID3D12GraphicsCommandList10_DrawIndexedInstanced(iface, 48, 2, 0, -3, 0);
    CHECK(g_mock.begin_rendering_calls == 0, "draw 2 should stay in active render pass");
    CHECK(g_mock.push_data_calls == 1, "draw 2 should coalesce into 1 push data call, got %u", g_mock.push_data_calls);
    CHECK(g_mock.pushes[0].offset == 8 && g_mock.pushes[0].size == 12,
            "draw 2 push range expected [8, 20), got [%u, %u)",
            g_mock.pushes[0].offset, g_mock.pushes[0].offset + g_mock.pushes[0].size);
    CHECK(read_u64(g_mock.gpu_push_data, 0) == 0x10000000ull, "cbv0 must remain intact");
    CHECK(read_u64(g_mock.gpu_push_data, 8) == 0x20001000ull, "cbv1 updated mismatch");
    CHECK(read_u32(g_mock.gpu_push_data, 16) == 33u, "table0 updated mismatch");
    CHECK(read_u32(g_mock.gpu_push_data, 20) == 22u, "table1 must remain intact");
    CHECK(g_mock.draw_indexed_calls == 1 && g_mock.last_draw_count == 48 && g_mock.last_base_vertex == -3,
            "draw 2 indexed args mismatch");
    CHECK(list->cmd.estimated_cost == cost_before + VKD3D_COMMAND_COST_HIGH, "draw 2 cost not updated");

    /* Draw 3: no root updates -> 0 push data calls, fast DrawIndexed still emitted. */
    mock_reset_counters();
    ID3D12GraphicsCommandList10_DrawIndexedInstanced(iface, 12, 1, 0, 0, 0);
    CHECK(g_mock.push_data_calls == 0, "draw 3 should emit 0 push data calls, got %u", g_mock.push_data_calls);
    CHECK(g_mock.draw_indexed_calls == 1 && g_mock.last_draw_count == 12, "draw 3 missing");

    /* Draw 4: DrawInstanced fast path with only CBV 0 updated -> 1 push [0, 8). */
    mock_reset_counters();
    ID3D12GraphicsCommandList10_SetGraphicsRootConstantBufferView(iface, 0, 0x10002000ull);
    ID3D12GraphicsCommandList10_DrawInstanced(iface, 6, 4, 0, 0);
    CHECK(g_mock.push_data_calls == 1, "draw 4 expected 1 push data call, got %u", g_mock.push_data_calls);
    CHECK(g_mock.pushes[0].offset == 0 && g_mock.pushes[0].size == 8,
            "draw 4 push range expected [0, 8), got [%u, %u)",
            g_mock.pushes[0].offset, g_mock.pushes[0].offset + g_mock.pushes[0].size);
    CHECK(read_u64(g_mock.gpu_push_data, 0) == 0x10002000ull, "cbv0 updated mismatch");
    CHECK(g_mock.draw_calls == 1 && g_mock.last_draw_count == 6 && g_mock.last_draw_instances == 4,
            "draw 4 args mismatch");

    ID3D12GraphicsCommandList10_Release(iface);
    ID3D12CommandAllocator_Release(&alloc->ID3D12CommandAllocator_iface);
    rs_test_release_root_signature(rs);
    destroy_test_device(device);
}

/* Test 2: Mixed layout with root constants between CBV and descriptor tables,
 * plus Compute <-> Graphics switching, root signature switching, and ClearState. */
static void test_mixed_constants_compute_and_rs_switch(void)
{
    struct d3d12_command_allocator *alloc = NULL;
    struct d3d12_root_signature *rs_gfx = NULL, *rs_gfx2 = NULL, *rs_comp = NULL;
    struct d3d12_pipeline_state gfx_pso, comp_pso;
    struct d3d12_command_list *list;
    struct d3d12_device *device;
    d3d12_command_list_iface *iface;
    D3D12_ROOT_PARAMETER1 params[4];
    D3D12_DESCRIPTOR_RANGE1 range;
    D3D12_ROOT_SIGNATURE_DESC1 desc;
    D3D12_VIEWPORT vp = { 0.0f, 0.0f, 640.0f, 480.0f, 0.0f, 1.0f };
    D3D12_RECT sc = { 0, 0, 640, 480 };
    uint32_t consts_a[4] = { 0x11111111u, 0x22222222u, 0x33333333u, 0x44444444u };
    uint32_t consts_b[2] = { 0xaaaaaaaau, 0xbbbbbbbbu };
    HRESULT hr;

    mock_reset_all();
    device = create_test_device(RS_TEST_DESCRIPTOR_HEAP);
    if (!device)
        return;

    /* rs_gfx: [0,8) CBV0, [8,24) 4 constants, [24,32) 2 constants, [32,36) table0 */
    memset(params, 0, sizeof(params));
    memset(&range, 0, sizeof(range));
    memset(&desc, 0, sizeof(desc));

    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
    params[0].Descriptor.ShaderRegister = 0;
    params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    params[1].Constants.ShaderRegister = 1;
    params[1].Constants.Num32BitValues = 4;
    params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    params[2].Constants.ShaderRegister = 2;
    params[2].Constants.Num32BitValues = 2;
    params[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    range.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
    range.NumDescriptors = 8;
    range.BaseShaderRegister = 0;
    params[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    params[3].DescriptorTable.NumDescriptorRanges = 1;
    params[3].DescriptorTable.pDescriptorRanges = &range;
    params[3].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    desc.NumParameters = 4;
    desc.pParameters = params;
    hr = rs_test_create_root_signature(device, &desc, &rs_gfx);
    CHECK(SUCCEEDED(hr) && rs_gfx != NULL, "rs_gfx create failed");

    /* rs_gfx2: swapped order (param 0 = table, param 1 = CBV) to verify SetRootSignature re-gather. */
    memset(params, 0, sizeof(params));
    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    params[0].DescriptorTable.NumDescriptorRanges = 1;
    params[0].DescriptorTable.pDescriptorRanges = &range;
    params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
    params[1].Descriptor.ShaderRegister = 0;
    params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    desc.NumParameters = 2;
    hr = rs_test_create_root_signature(device, &desc, &rs_gfx2);
    CHECK(SUCCEEDED(hr) && rs_gfx2 != NULL, "rs_gfx2 create failed");

    /* rs_comp: param 0 = UAV raw VA [0,8), param 1 = table [8,12) */
    memset(params, 0, sizeof(params));
    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
    params[0].Descriptor.ShaderRegister = 0;
    params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    params[1].DescriptorTable.NumDescriptorRanges = 1;
    params[1].DescriptorTable.pDescriptorRanges = &range;
    params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    desc.NumParameters = 2;
    hr = rs_test_create_root_signature(device, &desc, &rs_comp);
    CHECK(SUCCEEDED(hr) && rs_comp != NULL, "rs_comp create failed");

    list = create_test_list(device, &alloc);
    iface = &list->ID3D12GraphicsCommandList_iface;
    init_graphics_pso(&gfx_pso, device, (VkPipeline)(uintptr_t)0x201u);
    init_compute_pso(&comp_pso, device, (VkPipeline)(uintptr_t)0x202u);

    ID3D12GraphicsCommandList10_SetPipelineState(iface, &gfx_pso.ID3D12PipelineState_iface);
    ID3D12GraphicsCommandList10_SetGraphicsRootSignature(iface, &rs_gfx->ID3D12RootSignature_iface);
    ID3D12GraphicsCommandList10_IASetPrimitiveTopology(iface, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    ID3D12GraphicsCommandList10_RSSetViewports(iface, 1, &vp);
    ID3D12GraphicsCommandList10_RSSetScissorRects(iface, 1, &sc);
    ID3D12GraphicsCommandList10_SetGraphicsRootConstantBufferView(iface, 0, 0x50000000ull);
    ID3D12GraphicsCommandList10_SetGraphicsRoot32BitConstants(iface, 1, 4, consts_a, 0);
    ID3D12GraphicsCommandList10_SetGraphicsRoot32BitConstants(iface, 2, 2, consts_b, 0);
    ID3D12GraphicsCommandList10_SetGraphicsRootDescriptorTable(iface, 3, make_embedded_table_handle(device, 77));

    /* Draw 1: full [0, 36) */
    mock_reset_counters();
    ID3D12GraphicsCommandList10_DrawInstanced(iface, 3, 1, 0, 0);
    CHECK(g_mock.push_data_calls == 1 && g_mock.pushes[0].offset == 0 && g_mock.pushes[0].size == 36,
            "mixed draw 1 expected [0, 36), got calls=%u [%u, %u)",
            g_mock.push_data_calls, g_mock.pushes[0].offset, g_mock.pushes[0].offset + g_mock.pushes[0].size);

    /* Draw 2: dirty CBV0 [0,8) + dirty table [32,36), clean constants [8,32) in between.
     * Coalesced [0, 36) must preserve clean constants [8, 32) bit-for-bit. */
    mock_reset_counters();
    ID3D12GraphicsCommandList10_SetGraphicsRootConstantBufferView(iface, 0, 0x50004000ull);
    ID3D12GraphicsCommandList10_SetGraphicsRootDescriptorTable(iface, 3, make_embedded_table_handle(device, 88));
    ID3D12GraphicsCommandList10_DrawInstanced(iface, 3, 1, 0, 0);
    CHECK(g_mock.push_data_calls == 1 && g_mock.pushes[0].offset == 0 && g_mock.pushes[0].size == 36,
            "mixed draw 2 expected 1 push [0, 36), got calls=%u [%u, %u)",
            g_mock.push_data_calls, g_mock.pushes[0].offset, g_mock.pushes[0].offset + g_mock.pushes[0].size);
    CHECK(read_u64(g_mock.gpu_push_data, 0) == 0x50004000ull, "cbv0 updated mismatch");
    CHECK(read_u32(g_mock.gpu_push_data, 8) == 0x11111111u && read_u32(g_mock.gpu_push_data, 20) == 0x44444444u,
            "clean consts_a corrupted across coalesced span");
    CHECK(read_u32(g_mock.gpu_push_data, 24) == 0xaaaaaaaau && read_u32(g_mock.gpu_push_data, 28) == 0xbbbbbbbbu,
            "clean consts_b corrupted across coalesced span");
    CHECK(read_u32(g_mock.gpu_push_data, 32) == 88u, "table0 updated mismatch");

    /* Draw 3: update only 1 root constant at dst_offset 1 in param 2 -> [28, 32) (4 bytes). */
    mock_reset_counters();
    ID3D12GraphicsCommandList10_SetGraphicsRoot32BitConstant(iface, 2, 0xccccccccu, 1);
    ID3D12GraphicsCommandList10_DrawInstanced(iface, 3, 1, 0, 0);
    CHECK(g_mock.push_data_calls == 1 && g_mock.pushes[0].offset == 28 && g_mock.pushes[0].size == 4,
            "mixed draw 3 expected [28, 32), got calls=%u [%u, %u)",
            g_mock.push_data_calls, g_mock.pushes[0].offset, g_mock.pushes[0].offset + g_mock.pushes[0].size);
    CHECK(read_u32(g_mock.gpu_push_data, 24) == 0xaaaaaaaau && read_u32(g_mock.gpu_push_data, 28) == 0xccccccccu,
            "partial constant update mismatch");

    /* Switch to Compute: Dispatch should coalesce compute push data [0, 12). */
    mock_reset_counters();
    ID3D12GraphicsCommandList10_SetPipelineState(iface, &comp_pso.ID3D12PipelineState_iface);
    ID3D12GraphicsCommandList10_SetComputeRootSignature(iface, &rs_comp->ID3D12RootSignature_iface);
    ID3D12GraphicsCommandList10_SetComputeRootUnorderedAccessView(iface, 0, 0x99990000ull);
    ID3D12GraphicsCommandList10_SetComputeRootDescriptorTable(iface, 1, make_embedded_table_handle(device, 55));
    ID3D12GraphicsCommandList10_Dispatch(iface, 1, 1, 1);
    CHECK(g_mock.end_rendering_calls == 1, "dispatch should end active render pass");
    CHECK(g_mock.dispatch_calls == 1, "dispatch missing");
    CHECK(g_mock.push_data_calls == 1 && g_mock.pushes[0].offset == 0 && g_mock.pushes[0].size == 12,
            "compute push expected [0, 12), got calls=%u [%u, %u)",
            g_mock.push_data_calls, g_mock.pushes[0].offset, g_mock.pushes[0].offset + g_mock.pushes[0].size);
    CHECK(read_u64(g_mock.gpu_push_data, 0) == 0x99990000ull && read_u32(g_mock.gpu_push_data, 8) == 55u,
            "compute push payload mismatch");

    /* Switch back to Graphics: full graphics push data [0, 36) must be restored! */
    mock_reset_counters();
    ID3D12GraphicsCommandList10_SetPipelineState(iface, &gfx_pso.ID3D12PipelineState_iface);
    ID3D12GraphicsCommandList10_DrawInstanced(iface, 3, 1, 0, 0);
    CHECK(g_mock.push_data_calls == 1 && g_mock.pushes[0].offset == 0 && g_mock.pushes[0].size == 36,
            "post-compute gfx draw expected full [0, 36), got calls=%u [%u, %u)",
            g_mock.push_data_calls, g_mock.pushes[0].offset, g_mock.pushes[0].offset + g_mock.pushes[0].size);
    CHECK(read_u64(g_mock.gpu_push_data, 0) == 0x50004000ull && read_u32(g_mock.gpu_push_data, 28) == 0xccccccccu &&
            read_u32(g_mock.gpu_push_data, 32) == 88u,
            "graphics push data not restored after compute");

    /* Switch to rs_gfx2 and set its params: [0, 8) CBV (param 1), [8, 12) table (param 0). */
    mock_reset_counters();
    ID3D12GraphicsCommandList10_SetGraphicsRootSignature(iface, &rs_gfx2->ID3D12RootSignature_iface);
    ID3D12GraphicsCommandList10_SetGraphicsRootDescriptorTable(iface, 0, make_embedded_table_handle(device, 99));
    ID3D12GraphicsCommandList10_SetGraphicsRootConstantBufferView(iface, 1, 0x77770000ull);
    ID3D12GraphicsCommandList10_DrawInstanced(iface, 3, 1, 0, 0);
    CHECK(g_mock.push_data_calls == 1 && g_mock.pushes[0].offset == 0 && g_mock.pushes[0].size == 12,
            "rs_gfx2 draw expected [0, 12), got calls=%u [%u, %u)",
            g_mock.push_data_calls, g_mock.pushes[0].offset, g_mock.pushes[0].offset + g_mock.pushes[0].size);
    CHECK(read_u64(g_mock.gpu_push_data, 0) == 0x77770000ull && read_u32(g_mock.gpu_push_data, 8) == 99u,
            "rs_gfx2 push payload mismatch");

    /* ClearState must end RP and invalidate pipeline/bindings cleanly. */
    mock_reset_counters();
    ID3D12GraphicsCommandList10_ClearState(iface, &gfx_pso.ID3D12PipelineState_iface);
    CHECK(g_mock.end_rendering_calls == 1, "ClearState must end rendering");
    CHECK(list->current_pipeline == VK_NULL_HANDLE, "ClearState must invalidate current_pipeline");
    CHECK(list->graphics_bindings.root_signature == NULL, "ClearState must clear root signature");

    ID3D12GraphicsCommandList10_Release(iface);
    ID3D12CommandAllocator_Release(&alloc->ID3D12CommandAllocator_iface);
    rs_test_release_root_signature(rs_gfx);
    rs_test_release_root_signature(rs_gfx2);
    rs_test_release_root_signature(rs_comp);
    destroy_test_device(device);
}

/* Test 3: Verify slow-path fallbacks (dirty IB, dirty viewport, active query, patch topology,
 * inline redzone, and legacy non-heap device). */
static void test_slow_path_fallbacks_and_legacy(void)
{
    struct d3d12_command_allocator *alloc = NULL;
    struct d3d12_root_signature *rs = NULL;
    struct d3d12_pipeline_state gfx_pso;
    struct d3d12_command_list *list;
    struct d3d12_device *device;
    d3d12_command_list_iface *iface;
    D3D12_ROOT_PARAMETER1 params[2];
    D3D12_DESCRIPTOR_RANGE1 range;
    D3D12_ROOT_SIGNATURE_DESC1 desc;
    D3D12_VIEWPORT vp = { 0.0f, 0.0f, 800.0f, 600.0f, 0.0f, 1.0f };
    D3D12_VIEWPORT vp2 = { 0.0f, 0.0f, 1280.0f, 720.0f, 0.0f, 1.0f };
    D3D12_RECT sc = { 0, 0, 800, 600 };
    D3D12_INDEX_BUFFER_VIEW ibv;
    struct vkd3d_unique_resource ib_res;
    struct d3d12_descriptor_heap fake_heap;
    struct vkd3d_active_query fake_query;
    HRESULT hr;

    mock_reset_all();
    device = create_test_device(RS_TEST_DESCRIPTOR_HEAP);
    if (!device)
        return;

    /* Enable inline redzone to verify redzone push at redzone_inline_heap_offset stays separate and intact. */
    device->bindless_state.heap.redzone_size = 64;

    memset(params, 0, sizeof(params));
    memset(&range, 0, sizeof(range));
    memset(&desc, 0, sizeof(desc));

    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
    params[0].Descriptor.ShaderRegister = 0;
    params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    range.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
    range.NumDescriptors = 4;
    range.BaseShaderRegister = 0;
    params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    params[1].DescriptorTable.NumDescriptorRanges = 1;
    params[1].DescriptorTable.pDescriptorRanges = &range;
    params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    desc.NumParameters = 2;
    desc.pParameters = params;
    hr = rs_test_create_root_signature(device, &desc, &rs);
    CHECK(SUCCEEDED(hr) && rs != NULL, "rs with redzone failed");
    CHECK(rs->heap.redzone_style == VKD3D_ROOT_SIGNATURE_HEAP_REDZONE_STYLE_INLINE, "expected inline redzone");
    CHECK(rs->heap.redzone_inline_heap_offset == 16, "expected redzone offset 16 (aligned from 12), got %u",
            rs->heap.redzone_inline_heap_offset);

    list = create_test_list(device, &alloc);
    iface = &list->ID3D12GraphicsCommandList_iface;
    init_graphics_pso(&gfx_pso, device, (VkPipeline)(uintptr_t)0x301u);

    memset(&ib_res, 0, sizeof(ib_res));
    ib_res.vk_buffer = (VkBuffer)(uintptr_t)0x7001u;
    ib_res.va = 0x40000000ull;
    ib_res.size = 4096;
    vkd3d_va_map_insert(&device->memory_allocator.va_map, &ib_res);

    memset(&fake_heap, 0, sizeof(fake_heap));
    fake_heap.desc.NumDescriptors = 1024;
    list->descriptor_heap.buffers.resource.heap = &fake_heap;
    list->descriptor_heap.buffers.resource.va = 0x80000000ull;

    ID3D12GraphicsCommandList10_SetPipelineState(iface, &gfx_pso.ID3D12PipelineState_iface);
    ID3D12GraphicsCommandList10_SetGraphicsRootSignature(iface, &rs->ID3D12RootSignature_iface);
    ID3D12GraphicsCommandList10_IASetPrimitiveTopology(iface, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    ID3D12GraphicsCommandList10_RSSetViewports(iface, 1, &vp);
    ID3D12GraphicsCommandList10_RSSetScissorRects(iface, 1, &sc);
    ID3D12GraphicsCommandList10_SetGraphicsRootConstantBufferView(iface, 0, 0x11110000ull);
    ID3D12GraphicsCommandList10_SetGraphicsRootDescriptorTable(iface, 1, make_embedded_table_handle(device, 9));

    /* Draw 1: pushes [0, 12) AND inline redzone [16, 28) without overlapping. */
    mock_reset_counters();
    ID3D12GraphicsCommandList10_DrawIndexedInstanced(iface, 18, 1, 0, 0, 0);
    CHECK(g_mock.push_data_calls == 2, "redzone first draw expected 2 pushes (root + redzone), got %u",
            g_mock.push_data_calls);
    CHECK(g_mock.pushes[0].offset == 0 && g_mock.pushes[0].size == 12,
            "root push expected [0, 12), got [%u, %u)",
            g_mock.pushes[0].offset, g_mock.pushes[0].offset + g_mock.pushes[0].size);
    CHECK(g_mock.pushes[1].offset == 16 && g_mock.pushes[1].size == 12,
            "redzone push expected [16, 28), got [%u, %u)",
            g_mock.pushes[1].offset, g_mock.pushes[1].offset + g_mock.pushes[1].size);
    CHECK(read_u64(g_mock.gpu_push_data, 16) == 0x80000040ull && read_u32(g_mock.gpu_push_data, 24) == 1024u,
            "inline redzone values mismatch");

    /* Draw 2: steady state with redzone already pushed -> 1 push [0, 12), redzone untouched! */
    mock_reset_counters();
    ID3D12GraphicsCommandList10_SetGraphicsRootConstantBufferView(iface, 0, 0x22220000ull);
    ID3D12GraphicsCommandList10_SetGraphicsRootDescriptorTable(iface, 1, make_embedded_table_handle(device, 10));
    ID3D12GraphicsCommandList10_DrawIndexedInstanced(iface, 18, 1, 0, 0, 0);
    CHECK(g_mock.push_data_calls == 1 && g_mock.pushes[0].offset == 0 && g_mock.pushes[0].size == 12,
            "steady redzone draw expected 1 push [0, 12), got calls=%u", g_mock.push_data_calls);
    CHECK(read_u64(g_mock.gpu_push_data, 16) == 0x80000040ull && read_u32(g_mock.gpu_push_data, 24) == 1024u,
            "inline redzone overwritten by steady draw");

    /* Fallback 1: dirty index buffer must call vkCmdBindIndexBuffer2KHR. */
    mock_reset_counters();
    ibv.BufferLocation = 0x40000000ull;
    ibv.SizeInBytes = 256;
    ibv.Format = DXGI_FORMAT_R16_UINT;
    ID3D12GraphicsCommandList10_IASetIndexBuffer(iface, &ibv);
    ID3D12GraphicsCommandList10_DrawIndexedInstanced(iface, 12, 1, 0, 0, 0);
    CHECK(g_mock.bind_ib2_calls == 1, "dirty IB must take slow path and bind IB, got %u", g_mock.bind_ib2_calls);
    CHECK(g_mock.draw_indexed_calls == 1, "draw indexed missing after IB bind");

    /* Fallback 2: dirty dynamic state (viewport) must emit vkCmdSetViewportWithCount. */
    mock_reset_counters();
    ID3D12GraphicsCommandList10_RSSetViewports(iface, 1, &vp2);
    ID3D12GraphicsCommandList10_DrawIndexedInstanced(iface, 12, 1, 0, 0, 0);
    CHECK(g_mock.set_viewport_calls == 1, "dirty viewport must take slow path, got %u", g_mock.set_viewport_calls);

    /* Fallback 3: active query must take slow path and call vkCmdBeginQuery. */
    mock_reset_counters();
    memset(&fake_query, 0, sizeof(fake_query));
    fake_query.state = VKD3D_ACTIVE_QUERY_RESET;
    fake_query.vk_pool = (VkQueryPool)(uintptr_t)0x6001u;
    fake_query.vk_index = 0;
    list->active_queries = &fake_query;
    list->active_queries_count = 1;
    list->fast_draw_blockers |= VKD3D_FAST_DRAW_BLOCK_QUERIES;
    ID3D12GraphicsCommandList10_DrawIndexedInstanced(iface, 12, 1, 0, 0, 0);
    CHECK(g_mock.begin_query_calls == 1, "active query must take slow path and begin query, got %u",
            g_mock.begin_query_calls);
    list->active_queries = NULL;
    list->active_queries_count = 0;

    ID3D12GraphicsCommandList10_Release(iface);
    ID3D12CommandAllocator_Release(&alloc->ID3D12CommandAllocator_iface);
    rs_test_release_root_signature(rs);
    destroy_test_device(device);

    /* Legacy non-heap device: must still use vkCmdPushConstants and never call vkCmdPushDataEXT. */
    mock_reset_all();
    device = create_test_device(RS_TEST_LEGACY);
    if (!device)
        return;

    hr = rs_test_create_root_signature(device, &desc, &rs);
    CHECK(SUCCEEDED(hr) && rs != NULL, "legacy rs create failed");
    list = create_test_list(device, &alloc);
    iface = &list->ID3D12GraphicsCommandList_iface;
    init_graphics_pso(&gfx_pso, device, (VkPipeline)(uintptr_t)0x401u);

    ID3D12GraphicsCommandList10_SetPipelineState(iface, &gfx_pso.ID3D12PipelineState_iface);
    ID3D12GraphicsCommandList10_SetGraphicsRootSignature(iface, &rs->ID3D12RootSignature_iface);
    ID3D12GraphicsCommandList10_IASetPrimitiveTopology(iface, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    ID3D12GraphicsCommandList10_RSSetViewports(iface, 1, &vp);
    ID3D12GraphicsCommandList10_RSSetScissorRects(iface, 1, &sc);
    ID3D12GraphicsCommandList10_SetGraphicsRootConstantBufferView(iface, 0, 0x33330000ull);
    ID3D12GraphicsCommandList10_SetGraphicsRootDescriptorTable(iface, 1, (D3D12_GPU_DESCRIPTOR_HANDLE){ 5 });

    mock_reset_counters();
    ID3D12GraphicsCommandList10_DrawInstanced(iface, 3, 1, 0, 0);
    CHECK(g_mock.push_data_calls == 0, "legacy device must not call vkCmdPushDataEXT");
    CHECK(g_mock.push_constants_calls > 0, "legacy device must call vkCmdPushConstants");
    CHECK(g_mock.draw_calls == 1, "legacy draw missing");

    ID3D12GraphicsCommandList10_Release(iface);
    ID3D12CommandAllocator_Release(&alloc->ID3D12CommandAllocator_iface);
    rs_test_release_root_signature(rs);
    destroy_test_device(device);
}

/* Test 4: Fast-Path 1F Lean Reset reuse, NT-write TLS sfence gating, and fast_draw_blockers
 * exact equivalence across state transitions. */
static void test_lean_reset_nt_barrier_and_blockers(void)
{
    struct d3d12_command_allocator *alloc = NULL;
    struct d3d12_root_signature *rs_gfx = NULL, *rs_comp = NULL;
    struct d3d12_pipeline_state gfx_pso, comp_pso;
    struct d3d12_command_list *list;
    struct d3d12_device *device;
    d3d12_command_list_iface *iface;
    D3D12_ROOT_PARAMETER1 params[4];
    D3D12_DESCRIPTOR_RANGE1 range;
    D3D12_ROOT_SIGNATURE_DESC1 desc;
    D3D12_VIEWPORT vps[4] =
    {
        { 0.0f, 0.0f, 100.0f, 100.0f, 0.0f, 1.0f },
        { 10.0f, 10.0f, 200.0f, 200.0f, 0.0f, 1.0f },
        { 20.0f, 20.0f, 300.0f, 300.0f, 0.0f, 1.0f },
        { 30.0f, 30.0f, 400.0f, 400.0f, 0.0f, 1.0f },
    };
    D3D12_RECT scs[4] =
    {
        { 0, 0, 100, 100 },
        { 10, 10, 210, 210 },
        { 20, 20, 320, 320 },
        { 30, 30, 430, 430 },
    };
    struct vkd3d_unique_resource vb_res, ib_res, so_res;
    D3D12_VERTEX_BUFFER_VIEW vbv;
    D3D12_INDEX_BUFFER_VIEW ibv;
    D3D12_STREAM_OUTPUT_BUFFER_VIEW sobv;
    D3D12_CPU_DESCRIPTOR_HANDLE rtv_handles[3];
    struct d3d12_rtv_desc rtv_descs[3];
    struct d3d12_resource fake_rt_res;
    struct vkd3d_view fake_rt_view;
    uint32_t consts[2] = { 0xdeadbeefu, 0xcafebabeu };
    unsigned int i, stale_count = 0;
    HRESULT hr;

    mock_reset_all();
    device = create_test_device(RS_TEST_DESCRIPTOR_HEAP);
    if (!device)
        return;
    device->vk_info.EXT_transform_feedback = true;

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
    desc.NumParameters = 3;
    desc.pParameters = params;
    hr = rs_test_create_root_signature(device, &desc, &rs_gfx);
    CHECK(SUCCEEDED(hr) && rs_gfx != NULL, "rs_gfx failed");

    desc.NumParameters = 2;
    hr = rs_test_create_root_signature(device, &desc, &rs_comp);
    CHECK(SUCCEEDED(hr) && rs_comp != NULL, "rs_comp failed");

    list = create_test_list(device, &alloc);
    iface = &list->ID3D12GraphicsCommandList_iface;
    init_graphics_pso(&gfx_pso, device, (VkPipeline)(uintptr_t)0x501u);
    init_compute_pso(&comp_pso, device, (VkPipeline)(uintptr_t)0x502u);

    memset(&vb_res, 0, sizeof(vb_res));
    vb_res.vk_buffer = (VkBuffer)(uintptr_t)0x7101u;
    vb_res.va = 0x50000000ull;
    vb_res.size = 4096;
    vkd3d_va_map_insert(&device->memory_allocator.va_map, &vb_res);

    memset(&ib_res, 0, sizeof(ib_res));
    ib_res.vk_buffer = (VkBuffer)(uintptr_t)0x7102u;
    ib_res.va = 0x51000000ull;
    ib_res.size = 4096;
    vkd3d_va_map_insert(&device->memory_allocator.va_map, &ib_res);

    memset(&so_res, 0, sizeof(so_res));
    so_res.vk_buffer = (VkBuffer)(uintptr_t)0x7103u;
    so_res.va = 0x52000000ull;
    so_res.size = 4096;
    vkd3d_va_map_insert(&device->memory_allocator.va_map, &so_res);

    /* Pass 1: dirty graphics + compute + VPs + scissors + VBs + RTVs + SO + IB. */
    ID3D12GraphicsCommandList10_SetPipelineState(iface, &gfx_pso.ID3D12PipelineState_iface);
    ID3D12GraphicsCommandList10_SetGraphicsRootSignature(iface, &rs_gfx->ID3D12RootSignature_iface);
    ID3D12GraphicsCommandList10_SetGraphicsRootConstantBufferView(iface, 0, 0x50000000ull);
    ID3D12GraphicsCommandList10_SetGraphicsRoot32BitConstants(iface, 1, 2, consts, 0);
    ID3D12GraphicsCommandList10_SetGraphicsRootDescriptorTable(iface, 2, make_embedded_table_handle(device, 42));

    ID3D12GraphicsCommandList10_SetComputeRootSignature(iface, &rs_comp->ID3D12RootSignature_iface);
    ID3D12GraphicsCommandList10_SetComputeRootConstantBufferView(iface, 0, 0x51000000ull);
    ID3D12GraphicsCommandList10_SetComputeRoot32BitConstants(iface, 1, 2, consts, 0);
    CHECK(list->compute_bindings_touched, "compute_bindings_touched must be set after SetComputeRoot*");

    ID3D12GraphicsCommandList10_RSSetViewports(iface, 4, vps);
    ID3D12GraphicsCommandList10_RSSetScissorRects(iface, 4, scs);

    vbv.BufferLocation = 0x50000000ull;
    vbv.SizeInBytes = 256;
    vbv.StrideInBytes = 16;
    ID3D12GraphicsCommandList10_IASetVertexBuffers(iface, 0, 1, &vbv);
    ID3D12GraphicsCommandList10_IASetVertexBuffers(iface, 5, 1, &vbv);
    ID3D12GraphicsCommandList10_IASetVertexBuffers(iface, 31, 1, &vbv);
    CHECK(list->dynamic_state.bound_vbos_mask == ((1u << 0) | (1u << 5) | (1u << 31)),
            "bound_vbos_mask mismatch: %#x", list->dynamic_state.bound_vbos_mask);

    sobv.BufferLocation = 0x52000000ull;
    sobv.SizeInBytes = 512;
    sobv.BufferFilledSizeLocation = 0x52000200ull;
    ID3D12GraphicsCommandList10_SOSetTargets(iface, 0, 1, &sobv);
    CHECK(list->so_buffers_touched, "so_buffers_touched must be set after SOSetTargets");

    memset(&fake_rt_res, 0, sizeof(fake_rt_res));
    fake_rt_res.desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    fake_rt_res.desc.Width = 640;
    fake_rt_res.desc.Height = 480;
    fake_rt_res.desc.DepthOrArraySize = 1;
    fake_rt_res.desc.MipLevels = 1;
    memset(&fake_rt_view, 0, sizeof(fake_rt_view));
    fake_rt_view.vk_image_view = (VkImageView)(uintptr_t)0x8101u;
    fake_rt_view.info.texture.layer_count = 1;
    for (i = 0; i < 3; ++i)
    {
        memset(&rtv_descs[i], 0, sizeof(rtv_descs[i]));
        rtv_descs[i].resource = &fake_rt_res;
        rtv_descs[i].view = &fake_rt_view;
        rtv_handles[i].ptr = (SIZE_T)&rtv_descs[i];
    }
    ID3D12GraphicsCommandList10_OMSetRenderTargets(iface, 3, rtv_handles, FALSE, NULL);
    CHECK(list->rtv_dirty_count == 3, "rtv_dirty_count expected 3, got %u", list->rtv_dirty_count);

    /* NT-write TLS sfence gating test: Close() clears flag when set, leaves false when unset. */
    vkd3d_tls_has_non_temporal_writes = false;
    vkd3d_note_non_temporal_write();
    CHECK(vkd3d_tls_has_non_temporal_writes, "note_non_temporal_write must set TLS flag");
    hr = ID3D12GraphicsCommandList10_Close(iface);
    CHECK(SUCCEEDED(hr), "Close pass 1 failed: %#x", (unsigned int)hr);
    CHECK(!vkd3d_tls_has_non_temporal_writes, "Close must flush and clear TLS NT-write flag");

    /* Reset -> verify ALL arrays and scalars are back to clean D3D12 defaults! */
    hr = ID3D12GraphicsCommandList10_Reset(iface, &alloc->ID3D12CommandAllocator_iface, NULL);
    CHECK(SUCCEEDED(hr), "Reset pass 2 failed: %#x", (unsigned int)hr);
    CHECK(!list->compute_bindings_touched, "compute_bindings_touched must be cleared after Reset");
    CHECK(!list->so_buffers_touched, "so_buffers_touched must be cleared after Reset");
    CHECK(list->rtv_dirty_count == 0, "rtv_dirty_count must be 0 after Reset");
    CHECK(list->dynamic_state.bound_vbos_mask == 0 && list->dynamic_state.vertex_view_mask == 0,
            "VB masks must be 0 after Reset");
    CHECK(list->graphics_bindings.push_data_dirty_min == UINT32_MAX &&
            list->graphics_bindings.push_data_dirty_max == 0,
            "graphics push_data dirty span must be clean after Reset");

    for (i = 0; i < VKD3D_MAX_ROOT_PARAMETERS; ++i)
    {
        if (list->graphics_bindings.descriptor_tables[i] != 0 ||
                list->graphics_bindings.root_descriptors[i].info.va != 0 ||
                list->compute_bindings.descriptor_tables[i] != 0 ||
                list->compute_bindings.root_descriptors[i].info.va != 0)
            ++stale_count;
    }
    for (i = 0; i < VKD3D_MAX_ROOT_COST; ++i)
    {
        if (list->graphics_bindings.root_constants[i] != 0 ||
                list->compute_bindings.root_constants[i] != 0)
            ++stale_count;
    }
    for (i = 0; i < D3D12_VIEWPORT_AND_SCISSORRECT_OBJECT_COUNT_PER_PIPELINE; ++i)
    {
        if (list->dynamic_state.viewports[i].x != -1.0f ||
                list->dynamic_state.viewports[i].width != 1.0f ||
                list->dynamic_state.scissors[i].extent.width != 0 ||
                list->dynamic_state.scissors[i].extent.height != 0)
            ++stale_count;
    }
    for (i = 0; i < D3D12_IA_VERTEX_INPUT_RESOURCE_SLOT_COUNT; ++i)
    {
        if (list->dynamic_state.vertex_buffers[i] != VK_NULL_HANDLE ||
                list->dynamic_state.vertex_offsets[i] != 0 ||
                list->dynamic_state.vertex_sizes[i] != 0 ||
                list->dynamic_state.vertex_strides[i] != 0 ||
                list->dynamic_state.vertex_buffer_vas[i] != 0)
            ++stale_count;
    }
    for (i = 0; i < D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT; ++i)
    {
        if (list->rtvs[i].view != NULL || list->rtvs[i].resource != NULL)
            ++stale_count;
    }
    for (i = 0; i < D3D12_SO_BUFFER_SLOT_COUNT; ++i)
    {
        if (list->so_buffers[i] != VK_NULL_HANDLE || list->so_counter_buffers[i] != VK_NULL_HANDLE)
            ++stale_count;
    }
    CHECK(stale_count == 0, "lean Reset left %u stale field(s) across bindings/dynamic_state/rtvs/so", stale_count);

    /* Pass 2: pure graphics pass + fast_draw_blockers equivalence verification. */
    ID3D12GraphicsCommandList10_SetPipelineState(iface, &gfx_pso.ID3D12PipelineState_iface);
    ID3D12GraphicsCommandList10_SetGraphicsRootSignature(iface, &rs_gfx->ID3D12RootSignature_iface);
    ID3D12GraphicsCommandList10_IASetPrimitiveTopology(iface, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    ID3D12GraphicsCommandList10_RSSetViewports(iface, 1, &vps[0]);
    ID3D12GraphicsCommandList10_RSSetScissorRects(iface, 1, &scs[0]);
    CHECK(!list->compute_bindings_touched, "pure graphics pass must keep compute_bindings_touched false");

    /* Before draw 1: NO_RP and PIPELINE must be set. */
    CHECK((list->fast_draw_blockers & VKD3D_FAST_DRAW_BLOCK_NO_RP) != 0 &&
            (list->fast_draw_blockers & VKD3D_FAST_DRAW_BLOCK_PIPELINE) != 0,
            "expected NO_RP|PIPELINE before draw 1, got %#x", list->fast_draw_blockers);

    /* DrawInstanced leaves INDEX_BUFFER dirty but clears all other blockers. */
    ID3D12GraphicsCommandList10_DrawInstanced(iface, 3, 1, 0, 0);
    CHECK(list->fast_draw_blockers == VKD3D_FAST_DRAW_BLOCK_INDEX_BUFFER &&
            d3d12_command_list_debug_compute_fast_draw_blockers(list) == VKD3D_FAST_DRAW_BLOCK_INDEX_BUFFER,
            "after DrawInstanced expected only INDEX_BUFFER, got cached=%#x auth=%#x",
            list->fast_draw_blockers, d3d12_command_list_debug_compute_fast_draw_blockers(list));

    /* DrawIndexedInstanced binds IB and clears ALL blockers to 0. */
    ibv.BufferLocation = 0x51000000ull;
    ibv.SizeInBytes = 256;
    ibv.Format = DXGI_FORMAT_R16_UINT;
    ID3D12GraphicsCommandList10_IASetIndexBuffer(iface, &ibv);
    CHECK((list->fast_draw_blockers & VKD3D_FAST_DRAW_BLOCK_INDEX_BUFFER) != 0, "IASetIndexBuffer must latch INDEX_BUFFER");
    ID3D12GraphicsCommandList10_DrawIndexedInstanced(iface, 6, 1, 0, 0, 0);
    CHECK(list->fast_draw_blockers == 0 && d3d12_command_list_debug_compute_fast_draw_blockers(list) == 0,
            "after DrawIndexedInstanced expected 0 blockers, got cached=%#x auth=%#x",
            list->fast_draw_blockers, d3d12_command_list_debug_compute_fast_draw_blockers(list));

    /* Switch to patch topology -> latches PATCH_TOPO | PIPELINE. */
    ID3D12GraphicsCommandList10_IASetPrimitiveTopology(iface, D3D_PRIMITIVE_TOPOLOGY_3_CONTROL_POINT_PATCHLIST);
    CHECK((list->fast_draw_blockers & (VKD3D_FAST_DRAW_BLOCK_PATCH_TOPO | VKD3D_FAST_DRAW_BLOCK_PIPELINE)) ==
            (VKD3D_FAST_DRAW_BLOCK_PATCH_TOPO | VKD3D_FAST_DRAW_BLOCK_PIPELINE),
            "patch topology must latch PATCH_TOPO|PIPELINE, got %#x", list->fast_draw_blockers);

    /* BeginRenderPass with > ARRAY_SIZE(list->rtvs) descriptors clamps rtv_dirty_count,
     * and EndRenderPass resets rtv_dirty_count back to 0. */
    {
        D3D12_RENDER_PASS_RENDER_TARGET_DESC rp_rts[D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT + 2];
        memset(rp_rts, 0, sizeof(rp_rts));
        for (i = 0; i < ARRAY_SIZE(rp_rts); ++i)
        {
            rp_rts[i].BeginningAccess.Type = D3D12_RENDER_PASS_BEGINNING_ACCESS_TYPE_PRESERVE;
            rp_rts[i].EndingAccess.Type = D3D12_RENDER_PASS_ENDING_ACCESS_TYPE_PRESERVE;
        }
        ID3D12GraphicsCommandList10_BeginRenderPass(iface, ARRAY_SIZE(rp_rts), rp_rts, NULL,
                D3D12_RENDER_PASS_FLAG_NONE);
        CHECK(list->rtv_dirty_count <= ARRAY_SIZE(list->rtvs) &&
                list->rtv_dirty_count == ARRAY_SIZE(list->rtvs),
                "BeginRenderPass must clamp rtv_dirty_count to %zu, got %u",
                ARRAY_SIZE(list->rtvs), list->rtv_dirty_count);
        ID3D12GraphicsCommandList10_EndRenderPass(iface);
        CHECK(list->rtv_dirty_count == 0,
                "EndRenderPass must reset rtv_dirty_count to 0, got %u", list->rtv_dirty_count);
    }

    /* Close with no NT writes -> flag remains false. */
    hr = ID3D12GraphicsCommandList10_Close(iface);
    CHECK(SUCCEEDED(hr) && !vkd3d_tls_has_non_temporal_writes, "pass 2 Close cleanly kept NT flag false");

    ID3D12GraphicsCommandList10_Release(iface);
    ID3D12CommandAllocator_Release(&alloc->ID3D12CommandAllocator_iface);
    rs_test_release_root_signature(rs_gfx);
    rs_test_release_root_signature(rs_comp);
    destroy_test_device(device);
}

static void test_fast_path_1g_noop_filters_and_descriptor_heaps(void)
{
    extern CONST_VTBL struct ID3D12DescriptorHeapVtbl d3d12_descriptor_heap_vtbl;
    struct d3d12_device *device;
    struct d3d12_command_allocator *alloc = NULL;
    struct d3d12_command_list *list;
    d3d12_command_list_iface *iface;
    struct d3d12_root_signature *rs = NULL;
    struct d3d12_root_signature *rs_redzone = NULL;
    struct d3d12_pipeline_state pso;
    struct vkd3d_unique_resource ib_res;
    struct d3d12_descriptor_heap heap_a, heap_b, sampler_a, sampler_b;
    ID3D12DescriptorHeap *heaps_ab[2];
    D3D12_ROOT_PARAMETER1 params[3];
    D3D12_DESCRIPTOR_RANGE1 range;
    D3D12_VERSIONED_ROOT_SIGNATURE_DESC desc;
    D3D12_VIEWPORT vp1 = { 0.0f, 0.0f, 1280.0f, 720.0f, 0.0f, 1.0f };
    D3D12_VIEWPORT vp2 = { 0.0f, 0.0f, 1920.0f, 1080.0f, 0.0f, 1.0f };
    D3D12_RECT sc1 = { 0, 0, 1280, 720 };
    D3D12_RECT sc2 = { 10, 20, 640, 360 };
    D3D12_INDEX_BUFFER_VIEW ibv;
    uint32_t consts[2] = { 0x11112222u, 0x33334444u };
    D3D12_GPU_DESCRIPTOR_HANDLE tbl_h;
    HRESULT hr;

    mock_reset_all();
    device = create_test_device(RS_TEST_DESCRIPTOR_HEAP);
    CHECK(device != NULL, "create_test_device failed for 1G test");
    if (!device)
        return;

    memset(&desc, 0, sizeof(desc));
    memset(params, 0, sizeof(params));
    memset(&range, 0, sizeof(range));
    desc.Version = D3D_ROOT_SIGNATURE_VERSION_1_1;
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
    desc.Desc_1_1.NumParameters = 3;
    desc.Desc_1_1.pParameters = params;
    hr = rs_test_create_root_signature(device, &desc.Desc_1_1, &rs);
    CHECK(SUCCEEDED(hr) && rs != NULL, "rs create failed: %#x", (unsigned int)hr);
    hr = rs_test_create_root_signature(device, &desc.Desc_1_1, &rs_redzone);
    CHECK(SUCCEEDED(hr) && rs_redzone != NULL, "rs_redzone create failed: %#x", (unsigned int)hr);
    if (!rs || !rs_redzone)
    {
        if (rs)
            rs_test_release_root_signature(rs);
        if (rs_redzone)
            rs_test_release_root_signature(rs_redzone);
        destroy_test_device(device);
        return;
    }
    rs_redzone->heap.redzone_style = VKD3D_ROOT_SIGNATURE_HEAP_REDZONE_STYLE_INLINE;

    list = create_test_list(device, &alloc);
    iface = &list->ID3D12GraphicsCommandList_iface;
    init_graphics_pso(&pso, device, (VkPipeline)(uintptr_t)0x601u);

    memset(&ib_res, 0, sizeof(ib_res));
    ib_res.vk_buffer = (VkBuffer)(uintptr_t)0x7201u;
    ib_res.va = 0x60000000ull;
    ib_res.size = 4096;
    vkd3d_va_map_insert(&device->memory_allocator.va_map, &ib_res);

    memset(&heap_a, 0, sizeof(heap_a));
    heap_a.ID3D12DescriptorHeap_iface.lpVtbl = &d3d12_descriptor_heap_vtbl;
    heap_a.refcount = 10;
    heap_a.internal_refcount = 10;
    heap_a.device = device;
    heap_a.desc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    heap_a.desc.NumDescriptors = 1024;
    heap_a.descriptor_buffer.va = 0x70000000ull;
    heap_a.descriptor_buffer.size = 65536;
    heap_a.descriptor_buffer.reserved_offset = 65024;

    memset(&heap_b, 0, sizeof(heap_b));
    heap_b.ID3D12DescriptorHeap_iface.lpVtbl = &d3d12_descriptor_heap_vtbl;
    heap_b.refcount = 10;
    heap_b.internal_refcount = 10;
    heap_b.device = device;
    heap_b.desc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    heap_b.desc.NumDescriptors = 1024;
    heap_b.descriptor_buffer.va = 0x71000000ull;
    heap_b.descriptor_buffer.size = 65536;
    heap_b.descriptor_buffer.reserved_offset = 65024;

    memset(&sampler_a, 0, sizeof(sampler_a));
    sampler_a.ID3D12DescriptorHeap_iface.lpVtbl = &d3d12_descriptor_heap_vtbl;
    sampler_a.refcount = 10;
    sampler_a.internal_refcount = 10;
    sampler_a.device = device;
    sampler_a.desc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER;
    sampler_a.desc.NumDescriptors = 64;
    sampler_a.descriptor_buffer.va = 0x72000000ull;
    sampler_a.descriptor_buffer.size = 4096;
    sampler_a.descriptor_buffer.reserved_offset = 3584;

    heaps_ab[0] = &heap_a.ID3D12DescriptorHeap_iface;
    heaps_ab[1] = &sampler_a.ID3D12DescriptorHeap_iface;
    ID3D12GraphicsCommandList10_SetDescriptorHeaps(iface, 2, heaps_ab);
    CHECK(g_mock.bind_resource_heap_calls == 1 && g_mock.bind_sampler_heap_calls == 1,
            "initial SetDescriptorHeaps must bind both heaps (res=%u samp=%u)",
            g_mock.bind_resource_heap_calls, g_mock.bind_sampler_heap_calls);

    ID3D12GraphicsCommandList10_SetPipelineState(iface, &pso.ID3D12PipelineState_iface);
    ID3D12GraphicsCommandList10_SetGraphicsRootSignature(iface, &rs->ID3D12RootSignature_iface);
    ID3D12GraphicsCommandList10_IASetPrimitiveTopology(iface, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    ibv.BufferLocation = 0x60000000ull;
    ibv.SizeInBytes = 256;
    ibv.Format = DXGI_FORMAT_R16_UINT;
    ID3D12GraphicsCommandList10_IASetIndexBuffer(iface, &ibv);
    ID3D12GraphicsCommandList10_RSSetViewports(iface, 1, &vp1);
    ID3D12GraphicsCommandList10_RSSetScissorRects(iface, 1, &sc1);
    ID3D12GraphicsCommandList10_SetGraphicsRootConstantBufferView(iface, 0, 0x60000000ull);
    ID3D12GraphicsCommandList10_SetGraphicsRoot32BitConstants(iface, 1, 2, consts, 0);
    tbl_h = make_embedded_table_handle(device, 17);
    ID3D12GraphicsCommandList10_SetGraphicsRootDescriptorTable(iface, 2, tbl_h);

    /* Initial draw primes render pass, dynamic state, IB, and push data. */
    ID3D12GraphicsCommandList10_DrawIndexedInstanced(iface, 6, 1, 0, 0, 0);
    CHECK(list->fast_draw_blockers == 0 && list->dynamic_state.dirty_flags == 0 &&
            list->graphics_bindings.push_data_dirty_min == UINT32_MAX &&
            list->graphics_bindings.push_data_dirty_max == 0,
            "initial draw must reach clean steady state (blockers=%#x dyn=%#x)",
            list->fast_draw_blockers, list->dynamic_state.dirty_flags);

    /* 1. Redundant RSSetViewports & RSSetScissorRects stay completely clean (fast draw path!). */
    mock_reset_counters();
    ID3D12GraphicsCommandList10_RSSetViewports(iface, 1, &vp1);
    ID3D12GraphicsCommandList10_RSSetScissorRects(iface, 1, &sc1);
    CHECK(list->dynamic_state.dirty_flags == 0,
            "redundant RSSetViewports/Scissor must not dirty dynamic_state (%#x)",
            list->dynamic_state.dirty_flags);

    /* 2. Redundant SetDescriptorHeaps (exact same heaps) must NOT invalidate root params or rebind. */
    ID3D12GraphicsCommandList10_SetDescriptorHeaps(iface, 2, heaps_ab);
    CHECK(list->fast_draw_blockers == 0 &&
            list->graphics_bindings.push_data_dirty_min == UINT32_MAX &&
            list->graphics_bindings.push_data_dirty_max == 0 &&
            g_mock.bind_resource_heap_calls == 0 && g_mock.bind_sampler_heap_calls == 0,
            "redundant SetDescriptorHeaps must not invalidate root params or rebind (blockers=%#x min=%u res=%u)",
            list->fast_draw_blockers, list->graphics_bindings.push_data_dirty_min, g_mock.bind_resource_heap_calls);

    /* 3. Redundant root argument setters (CBV, 32-bit constants, table) must NOT dirty push data. */
    ID3D12GraphicsCommandList10_SetGraphicsRootConstantBufferView(iface, 0, 0x60000000ull);
    ID3D12GraphicsCommandList10_SetGraphicsRoot32BitConstants(iface, 1, 2, consts, 0);
    ID3D12GraphicsCommandList10_SetGraphicsRoot32BitConstant(iface, 1, consts[0], 0);
    ID3D12GraphicsCommandList10_SetGraphicsRootDescriptorTable(iface, 2, tbl_h);
    CHECK(list->graphics_bindings.push_data_dirty_min == UINT32_MAX &&
            list->graphics_bindings.push_data_dirty_max == 0 &&
            list->graphics_bindings.dirty_flags == 0,
            "redundant root setters must keep push data clean (min=%u max=%u dirty=%#x)",
            list->graphics_bindings.push_data_dirty_min,
            list->graphics_bindings.push_data_dirty_max,
            list->graphics_bindings.dirty_flags);

    /* Draw 2: zero push data, zero viewport/scissor updates, pure vkCmdDrawIndexed. */
    ID3D12GraphicsCommandList10_DrawIndexedInstanced(iface, 6, 1, 0, 0, 0);
    CHECK(g_mock.draw_indexed_calls == 1 && g_mock.push_data_calls == 0 &&
            g_mock.set_viewport_calls == 0 && g_mock.set_scissor_calls == 0,
            "steady-state draw after redundant setters must skip push/vp/sc (draw=%u push=%u vp=%u sc=%u)",
            g_mock.draw_indexed_calls, g_mock.push_data_calls,
            g_mock.set_viewport_calls, g_mock.set_scissor_calls);

    /* 4. Re-setting unchanged CBV + table alongside 1 changed 32-bit constant pushes ONLY 4 bytes. */
    mock_reset_counters();
    ID3D12GraphicsCommandList10_SetGraphicsRootConstantBufferView(iface, 0, 0x60000000ull);
    ID3D12GraphicsCommandList10_SetGraphicsRoot32BitConstant(iface, 1, 0x55556666u, 1);
    ID3D12GraphicsCommandList10_SetGraphicsRootDescriptorTable(iface, 2, tbl_h);
    CHECK(list->graphics_bindings.push_data_dirty_max - list->graphics_bindings.push_data_dirty_min == 4,
            "only 1 changed constant should mark 4 bytes dirty, got [%u, %u)",
            list->graphics_bindings.push_data_dirty_min, list->graphics_bindings.push_data_dirty_max);
    ID3D12GraphicsCommandList10_DrawIndexedInstanced(iface, 6, 1, 0, 0, 0);
    CHECK(g_mock.push_data_calls == 1 && g_mock.pushes[0].size == 4,
            "expected single 4-byte push, got calls=%u size=%u",
            g_mock.push_data_calls, g_mock.pushes[0].size);

    /* 5. Real viewport and scissor changes DO dirty and emit vkCmdSetViewport/Scissor. */
    mock_reset_counters();
    ID3D12GraphicsCommandList10_RSSetScissorRects(iface, 1, &sc2);
    CHECK(list->dynamic_state.dirty_flags == VKD3D_DYNAMIC_STATE_SCISSOR,
            "scissor change must dirty only SCISSOR (%#x)", list->dynamic_state.dirty_flags);
    ID3D12GraphicsCommandList10_DrawIndexedInstanced(iface, 6, 1, 0, 0, 0);
    CHECK(g_mock.set_viewport_calls == 0 && g_mock.set_scissor_calls == 1,
            "scissor-only change must emit scissor without viewport (vp=%u sc=%u)",
            g_mock.set_viewport_calls, g_mock.set_scissor_calls);

    mock_reset_counters();
    ID3D12GraphicsCommandList10_RSSetViewports(iface, 1, &vp2);
    CHECK((list->dynamic_state.dirty_flags & (VKD3D_DYNAMIC_STATE_VIEWPORT | VKD3D_DYNAMIC_STATE_SCISSOR)) ==
            (VKD3D_DYNAMIC_STATE_VIEWPORT | VKD3D_DYNAMIC_STATE_SCISSOR),
            "viewport change must dirty VIEWPORT|SCISSOR (%#x)", list->dynamic_state.dirty_flags);
    ID3D12GraphicsCommandList10_DrawIndexedInstanced(iface, 6, 1, 0, 0, 0);
    CHECK(g_mock.set_viewport_calls == 1 && g_mock.set_scissor_calls == 1,
            "viewport change must emit both viewport and scissor (vp=%u sc=%u)",
            g_mock.set_viewport_calls, g_mock.set_scissor_calls);

    /* 6. Switching to a different CBV/SRV/UAV heap DOES invalidate root parameters and rebind. */
    mock_reset_counters();
    heaps_ab[0] = &heap_b.ID3D12DescriptorHeap_iface;
    ID3D12GraphicsCommandList10_SetDescriptorHeaps(iface, 2, heaps_ab);
    CHECK(g_mock.bind_resource_heap_calls == 1 &&
            list->graphics_bindings.push_data_dirty_min == 0 &&
            list->graphics_bindings.push_data_dirty_max > 0,
            "different resource heap must rebind and invalidate push data (res=%u min=%u max=%u)",
            g_mock.bind_resource_heap_calls,
            list->graphics_bindings.push_data_dirty_min,
            list->graphics_bindings.push_data_dirty_max);

    /* 7. Subtle redzone edge case: unbind resource heap -> bind INLINE-redzone RS -> rebind SAME heap_b
     *    must still run invalidate_root_parameters because prev_resource_heap was NULL. */
    heaps_ab[0] = &sampler_a.ID3D12DescriptorHeap_iface;
    ID3D12GraphicsCommandList10_SetDescriptorHeaps(iface, 1, heaps_ab);
    ID3D12GraphicsCommandList10_SetGraphicsRootSignature(iface, &rs_redzone->ID3D12RootSignature_iface);
    CHECK((list->graphics_bindings.dirty_flags & VKD3D_PIPELINE_DIRTY_INLINE_REDZONE) == 0,
            "INLINE_REDZONE must not be set while resource.heap is NULL");
    heaps_ab[0] = &heap_b.ID3D12DescriptorHeap_iface;
    heaps_ab[1] = &sampler_a.ID3D12DescriptorHeap_iface;
    ID3D12GraphicsCommandList10_SetDescriptorHeaps(iface, 2, heaps_ab);
    CHECK((list->graphics_bindings.dirty_flags & VKD3D_PIPELINE_DIRTY_INLINE_REDZONE) != 0,
            "rebinding heap_b after resource.heap==NULL must set INLINE_REDZONE (%#x)",
            list->graphics_bindings.dirty_flags);

    /* 7b. Hoisted CBV root signature (hoist_info.num_desc != 0): rebinding the exact same
     *     descriptor table handle MUST still dirty HOISTED_DESCRIPTORS and FAST_DRAW_BLOCK_BINDINGS
     *     in case the descriptor heap slot was overwritten in-place between draws. */
    {
        bool saved_has_hoist = rs->has_hoist_desc;
        bool saved_pure_heap = rs->pure_heap_push;
        rs->hoist_info.num_desc = 1;
        rs->has_hoist_desc = true;
        rs->pure_heap_push = false;
        ID3D12GraphicsCommandList10_SetGraphicsRootSignature(iface, &rs->ID3D12RootSignature_iface);
        ID3D12GraphicsCommandList10_SetGraphicsRootDescriptorTable(iface, 2, tbl_h);
        list->graphics_bindings.dirty_flags = 0;
        list->fast_draw_blockers = 0;
        ID3D12GraphicsCommandList10_SetGraphicsRootDescriptorTable(iface, 2, tbl_h);
        CHECK((list->graphics_bindings.dirty_flags & VKD3D_PIPELINE_DIRTY_HOISTED_DESCRIPTORS) != 0 &&
                (list->fast_draw_blockers & VKD3D_FAST_DRAW_BLOCK_BINDINGS) != 0,
                "hoisted CBV RS rebind of same handle must dirty HOISTED_DESCRIPTORS and BLOCK_BINDINGS (dirty=%#x blk=%#x)",
                list->graphics_bindings.dirty_flags, list->fast_draw_blockers);
        rs->hoist_info.num_desc = 0;
        rs->has_hoist_desc = saved_has_hoist;
        rs->pure_heap_push = saved_pure_heap;
    }

    /* 7c. Sampler-only heap change under CLEAR_TABLE_OFFSETS_ON_REBIND must still set
     *     VKD3D_PIPELINE_DIRTY_DESCRIPTOR_TABLE_OFFSETS even though resource heap is unchanged. */
    {
        union vkd3d_config_flags saved_flags = vkd3d_config_flags;

        memset(&sampler_b, 0, sizeof(sampler_b));
        sampler_b.ID3D12DescriptorHeap_iface.lpVtbl = &d3d12_descriptor_heap_vtbl;
        sampler_b.refcount = 10;
        sampler_b.internal_refcount = 10;
        sampler_b.device = device;
        sampler_b.desc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER;
        sampler_b.desc.NumDescriptors = 64;
        sampler_b.descriptor_buffer.va = 0x73000000ull;
        sampler_b.descriptor_buffer.size = 4096;
        sampler_b.descriptor_buffer.reserved_offset = 3584;

        list->graphics_bindings.dirty_flags = 0;
        list->graphics_bindings.push_data_dirty_min = UINT32_MAX;
        list->graphics_bindings.push_data_dirty_max = 0;
        vkd3d_config_flags.bits.CLEAR_TABLE_OFFSETS_ON_REBIND = 1;
        heaps_ab[0] = &heap_b.ID3D12DescriptorHeap_iface;
        heaps_ab[1] = &sampler_b.ID3D12DescriptorHeap_iface;
        ID3D12GraphicsCommandList10_SetDescriptorHeaps(iface, 2, heaps_ab);
        vkd3d_config_flags = saved_flags;
        CHECK((list->graphics_bindings.dirty_flags & VKD3D_PIPELINE_DIRTY_DESCRIPTOR_TABLE_OFFSETS) != 0 &&
                list->graphics_bindings.push_data_dirty_max > list->graphics_bindings.push_data_dirty_min,
                "sampler-only rebind under CLEAR_TABLE_OFFSETS_ON_REBIND must set DIRTY_DESCRIPTOR_TABLE_OFFSETS (dirty=%#x)",
                list->graphics_bindings.dirty_flags);
    }

    /* 8. Post-Reset zero 32-bit constant still bumps root_argument_high_water and marks dirty. */
    hr = ID3D12GraphicsCommandList10_Close(iface);
    CHECK(SUCCEEDED(hr), "Close before zero-const reset failed: %#x", (unsigned int)hr);
    hr = ID3D12GraphicsCommandList10_Reset(iface, &alloc->ID3D12CommandAllocator_iface, NULL);
    CHECK(SUCCEEDED(hr) && list->state == NULL, "Reset(alloc, NULL) must succeed with NULL state");
    ID3D12GraphicsCommandList10_SetGraphicsRootSignature(iface, &rs->ID3D12RootSignature_iface);
    list->graphics_bindings.push_data_dirty_min = UINT32_MAX;
    list->graphics_bindings.push_data_dirty_max = 0;
    list->graphics_bindings.root_argument_high_water = 0;
    ID3D12GraphicsCommandList10_SetGraphicsRoot32BitConstant(iface, 1, 0u, 0);
    CHECK(list->graphics_bindings.root_argument_high_water > 0 &&
            list->graphics_bindings.push_data_dirty_max > list->graphics_bindings.push_data_dirty_min,
            "post-Reset zero constant must still bump high_water (%u) and mark dirty ([%u,%u))",
            list->graphics_bindings.root_argument_high_water,
            list->graphics_bindings.push_data_dirty_min,
            list->graphics_bindings.push_data_dirty_max);

    hr = ID3D12GraphicsCommandList10_Close(iface);
    CHECK(SUCCEEDED(hr), "final Close failed: %#x", (unsigned int)hr);

    ID3D12GraphicsCommandList10_Release(iface);
    ID3D12CommandAllocator_Release(&alloc->ID3D12CommandAllocator_iface);
    rs_test_release_root_signature(rs);
    rs_test_release_root_signature(rs_redzone);
    destroy_test_device(device);
}

static void test_fast_path_1h_inline_churn_and_dispatch_mesh(void)
{
    extern CONST_VTBL struct ID3D12PipelineStateVtbl d3d12_pipeline_state_vtbl;
    struct d3d12_device *device;
    struct d3d12_command_allocator *alloc = NULL;
    struct d3d12_command_list *list;
    d3d12_command_list_iface *iface;
    struct d3d12_root_signature *rs = NULL;
    struct d3d12_pipeline_state pso1, pso2, pso_incompat, pso_dsv_write, mesh1, mesh2;
    struct vkd3d_unique_resource ib1_res, ib2_res, vb1_res, vb2_res;
    struct d3d12_resource fake_rt_res, fake_dsv_res;
    struct d3d12_rtv_desc fake_rt_view, fake_dsv_view;
    struct vkd3d_format fake_rt_fmt, fake_dsv_fmt;
    D3D12_CPU_DESCRIPTOR_HANDLE rtv_h, dsv_h;
    D3D12_ROOT_PARAMETER1 params[1];
    D3D12_VERSIONED_ROOT_SIGNATURE_DESC desc;
    D3D12_VIEWPORT vp = { 0.0f, 0.0f, 1280.0f, 720.0f, 0.0f, 1.0f };
    D3D12_RECT sc = { 0, 0, 1280, 720 };
    D3D12_INDEX_BUFFER_VIEW ibv1, ibv2;
    D3D12_VERTEX_BUFFER_VIEW vbv1, vbv2;
    uint32_t cval = 0x12345678u;
    HRESULT hr;

    mock_reset_all();
    device = create_test_device(RS_TEST_DESCRIPTOR_HEAP);
    CHECK(device != NULL, "create_test_device failed for 1H test");
    if (!device)
        return;

    memset(&desc, 0, sizeof(desc));
    memset(params, 0, sizeof(params));
    desc.Version = D3D_ROOT_SIGNATURE_VERSION_1_1;
    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    params[0].Constants.ShaderRegister = 0;
    params[0].Constants.Num32BitValues = 1;
    params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    desc.Desc_1_1.NumParameters = 1;
    desc.Desc_1_1.pParameters = params;
    hr = rs_test_create_root_signature(device, &desc.Desc_1_1, &rs);
    CHECK(SUCCEEDED(hr) && rs != NULL, "rs create failed for 1H test: %#x", (unsigned int)hr);
    if (!rs)
    {
        destroy_test_device(device);
        return;
    }

    list = create_test_list(device, &alloc);
    iface = &list->ID3D12GraphicsCommandList_iface;

    init_graphics_pso(&pso1, device, (VkPipeline)(uintptr_t)0x901u);
    pso1.graphics.pipeline_dynamic_states |=
            VKD3D_DYNAMIC_STATE_VERTEX_BUFFER_STRIDE | VKD3D_DYNAMIC_STATE_PRIMITIVE_RESTART;
    pso1.graphics.vertex_buffer_mask = 1u;

    init_graphics_pso(&pso2, device, (VkPipeline)(uintptr_t)0x902u);
    pso2.graphics.pipeline_dynamic_states |=
            VKD3D_DYNAMIC_STATE_VERTEX_BUFFER_STRIDE | VKD3D_DYNAMIC_STATE_PRIMITIVE_RESTART;
    pso2.graphics.vertex_buffer_mask = 1u;

    init_graphics_pso(&pso_incompat, device, (VkPipeline)(uintptr_t)0x903u);
    pso_incompat.graphics.pipeline_dynamic_states |=
            VKD3D_DYNAMIC_STATE_VERTEX_BUFFER_STRIDE | VKD3D_DYNAMIC_STATE_PRIMITIVE_RESTART |
            VKD3D_DYNAMIC_STATE_STENCIL_REFERENCE;
    pso_incompat.graphics.vertex_buffer_mask = 1u;

    init_graphics_pso(&pso_dsv_write, device, (VkPipeline)(uintptr_t)0x905u);
    pso_dsv_write.graphics.pipeline_dynamic_states |=
            VKD3D_DYNAMIC_STATE_VERTEX_BUFFER_STRIDE | VKD3D_DYNAMIC_STATE_PRIMITIVE_RESTART;
    pso_dsv_write.graphics.vertex_buffer_mask = 1u;
    pso_dsv_write.graphics.dsv_format = &fake_dsv_fmt;
    pso_dsv_write.graphics.dsv_plane_optimal_mask = VKD3D_DEPTH_PLANE_OPTIMAL;

    memset(&mesh1, 0, sizeof(mesh1));
    mesh1.ID3D12PipelineState_iface.lpVtbl = &d3d12_pipeline_state_vtbl;
    mesh1.device = device;
    mesh1.pipeline_type = VKD3D_PIPELINE_TYPE_MESH_GRAPHICS;
    mesh1.graphics.pipeline = (VkPipeline)(uintptr_t)0x911u;
    mesh1.graphics.stage_flags = VK_SHADER_STAGE_MESH_BIT_EXT | VK_SHADER_STAGE_FRAGMENT_BIT;
    mesh1.graphics.stage_count = 2;
    mesh1.graphics.stages[0].stage = VK_SHADER_STAGE_MESH_BIT_EXT;
    mesh1.graphics.stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    mesh1.graphics.ms_desc.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    mesh1.graphics.pipeline_dynamic_states = VKD3D_DYNAMIC_STATE_VIEWPORT | VKD3D_DYNAMIC_STATE_SCISSOR;

    mesh2 = mesh1;
    mesh2.graphics.pipeline = (VkPipeline)(uintptr_t)0x912u;

    memset(&ib1_res, 0, sizeof(ib1_res));
    ib1_res.vk_buffer = (VkBuffer)(uintptr_t)0x8101u;
    ib1_res.va = 0x80000000ull;
    ib1_res.size = 4096;
    vkd3d_va_map_insert(&device->memory_allocator.va_map, &ib1_res);

    memset(&ib2_res, 0, sizeof(ib2_res));
    ib2_res.vk_buffer = (VkBuffer)(uintptr_t)0x8102u;
    ib2_res.va = 0x81000000ull;
    ib2_res.size = 4096;
    vkd3d_va_map_insert(&device->memory_allocator.va_map, &ib2_res);

    memset(&vb1_res, 0, sizeof(vb1_res));
    vb1_res.vk_buffer = (VkBuffer)(uintptr_t)0x8201u;
    vb1_res.va = 0x82000000ull;
    vb1_res.size = 4096;
    vkd3d_va_map_insert(&device->memory_allocator.va_map, &vb1_res);

    memset(&vb2_res, 0, sizeof(vb2_res));
    vb2_res.vk_buffer = (VkBuffer)(uintptr_t)0x8202u;
    vb2_res.va = 0x83000000ull;
    vb2_res.size = 4096;
    vkd3d_va_map_insert(&device->memory_allocator.va_map, &vb2_res);

    /* Bind a 1x MSAA RTV so rasterization_samples == VK_SAMPLE_COUNT_1_BIT. */
    memset(&fake_rt_fmt, 0, sizeof(fake_rt_fmt));
    fake_rt_fmt.vk_format = VK_FORMAT_R8G8B8A8_UNORM;
    fake_rt_fmt.vk_aspect_mask = VK_IMAGE_ASPECT_COLOR_BIT;
    memset(&fake_rt_res, 0, sizeof(fake_rt_res));
    fake_rt_res.desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    fake_rt_res.desc.Width = 1280;
    fake_rt_res.desc.Height = 720;
    fake_rt_res.desc.DepthOrArraySize = 1;
    fake_rt_res.desc.MipLevels = 1;
    fake_rt_res.desc.SampleDesc.Count = 1;
    fake_rt_res.format = &fake_rt_fmt;
    fake_rt_res.res.vk_image = (VkImage)(uintptr_t)0x8701u;
    memset(&fake_rt_view, 0, sizeof(fake_rt_view));
    fake_rt_view.resource = &fake_rt_res;
    fake_rt_view.format = &fake_rt_fmt;
    fake_rt_view.width = 1280;
    fake_rt_view.height = 720;
    fake_rt_view.layer_count = 1;
    fake_rt_view.sample_count = 1;
    fake_rt_view.view = (struct vkd3d_view *)calloc(1, sizeof(*fake_rt_view.view));
    CHECK(fake_rt_view.view != NULL, "alloc fake_rt_view.view");
    if (!fake_rt_view.view)
        goto out;
    fake_rt_view.view->vk_image_view = (VkImageView)(uintptr_t)0x8801u;
    fake_rt_view.view->format = &fake_rt_fmt;
    fake_rt_view.view->info.texture.layer_count = 1;
    rtv_h.ptr = (SIZE_T)&fake_rt_view;

    ID3D12GraphicsCommandList10_OMSetRenderTargets(iface, 1, &rtv_h, FALSE, NULL);
    ID3D12GraphicsCommandList10_SetPipelineState(iface, &pso1.ID3D12PipelineState_iface);
    ID3D12GraphicsCommandList10_SetGraphicsRootSignature(iface, &rs->ID3D12RootSignature_iface);
    ID3D12GraphicsCommandList10_IASetPrimitiveTopology(iface, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    ID3D12GraphicsCommandList10_RSSetViewports(iface, 1, &vp);
    ID3D12GraphicsCommandList10_RSSetScissorRects(iface, 1, &sc);

    ibv1.BufferLocation = ib1_res.va;
    ibv1.SizeInBytes = 256;
    ibv1.Format = DXGI_FORMAT_R16_UINT;
    ibv2 = ibv1;
    ibv2.BufferLocation = ib2_res.va;

    vbv1.BufferLocation = vb1_res.va;
    vbv1.SizeInBytes = 256;
    vbv1.StrideInBytes = 16;
    vbv2 = vbv1;
    vbv2.BufferLocation = vb2_res.va;

    ID3D12GraphicsCommandList10_IASetIndexBuffer(iface, &ibv1);
    ID3D12GraphicsCommandList10_IASetVertexBuffers(iface, 0, 1, &vbv1);
    ID3D12GraphicsCommandList10_SetGraphicsRoot32BitConstant(iface, 0, cval, 0);
    ID3D12GraphicsCommandList10_DrawIndexedInstanced(iface, 6, 1, 0, 0, 0);
    CHECK(list->fast_draw_blockers == 0 && list->dynamic_state.dirty_flags == 0 &&
            list->dynamic_state.rasterization_samples == VK_SAMPLE_COUNT_1_BIT,
            "1H prime draw failed (blockers=%#x dyn=%#x samples=%u)",
            list->fast_draw_blockers, list->dynamic_state.dirty_flags,
            list->dynamic_state.rasterization_samples);

    /* 1. Combined IB + VBO + compatible graphics PSO churn in a single fast draw! */
    mock_reset_counters();
    ID3D12GraphicsCommandList10_SetPipelineState(iface, &pso2.ID3D12PipelineState_iface);
    ID3D12GraphicsCommandList10_IASetIndexBuffer(iface, &ibv2);
    ID3D12GraphicsCommandList10_IASetVertexBuffers(iface, 0, 1, &vbv2);
    ID3D12GraphicsCommandList10_SetGraphicsRoot32BitConstant(iface, 0, 0x87654321u, 0);
    ID3D12GraphicsCommandList10_DrawIndexedInstanced(iface, 12, 1, 0, 0, 0);
    CHECK(g_mock.draw_indexed_calls == 1 && g_mock.bind_ib2_calls == 1 &&
            g_mock.bind_pipeline_calls == 1 && g_mock.bind_vb2_calls == 1 &&
            g_mock.push_data_calls == 1 && g_mock.begin_rendering_calls == 0 &&
            g_mock.end_rendering_calls == 0 &&
            g_mock.last_bound_ib == ib2_res.vk_buffer &&
            g_mock.last_bound_pipeline == pso2.graphics.pipeline &&
            g_mock.last_bound_vb == vb2_res.vk_buffer &&
            list->fast_draw_blockers == 0 && list->dynamic_state.dirty_flags == 0 &&
            list->current_pipeline == pso2.graphics.pipeline,
            "combined IB+VBO+PSO inline churn failed (draw=%u ib=%u pipe=%u vb=%u push=%u rp=%u blk=%#x)",
            g_mock.draw_indexed_calls, g_mock.bind_ib2_calls, g_mock.bind_pipeline_calls,
            g_mock.bind_vb2_calls, g_mock.push_data_calls, g_mock.begin_rendering_calls,
            list->fast_draw_blockers);

    /* 2. VBO-only churn on DrawInstanced stays on inline fast path and ignores a genuinely dirty IB. */
    mock_reset_counters();
    ID3D12GraphicsCommandList10_IASetIndexBuffer(iface, &ibv1);
    ID3D12GraphicsCommandList10_IASetVertexBuffers(iface, 0, 1, &vbv1);
    ID3D12GraphicsCommandList10_DrawInstanced(iface, 3, 1, 0, 0);
    CHECK(g_mock.draw_calls == 1 && g_mock.bind_vb2_calls == 1 && g_mock.bind_ib2_calls == 0 &&
            g_mock.last_bound_vb == vb1_res.vk_buffer && list->dynamic_state.dirty_flags == 0 &&
            list->index_buffer.is_dirty &&
            (list->fast_draw_blockers & VKD3D_FAST_DRAW_BLOCK_INDEX_BUFFER) != 0,
            "DrawInstanced VBO-only inline churn failed (draw=%u vb=%u ib=%u dirty=%d blk=%#x)",
            g_mock.draw_calls, g_mock.bind_vb2_calls, g_mock.bind_ib2_calls,
            list->index_buffer.is_dirty, list->fast_draw_blockers);

    /* 2b. A -> B -> A PSO switch back to the same command_buffer_pipeline skips redundant vkCmdBindPipeline. */
    mock_reset_counters();
    ID3D12GraphicsCommandList10_SetPipelineState(iface, &pso1.ID3D12PipelineState_iface);
    ID3D12GraphicsCommandList10_SetPipelineState(iface, &pso2.ID3D12PipelineState_iface);
    ID3D12GraphicsCommandList10_DrawInstanced(iface, 3, 1, 0, 0);
    CHECK(g_mock.draw_calls == 1 && g_mock.bind_pipeline_calls == 0 &&
            list->current_pipeline == pso2.graphics.pipeline &&
            (list->fast_draw_blockers & VKD3D_FAST_DRAW_BLOCK_PIPELINE) == 0,
            "A->B->A same-VkPipeline inline switch must skip vkCmdBindPipeline (draw=%u pipe=%u blk=%#x)",
            g_mock.draw_calls, g_mock.bind_pipeline_calls, list->fast_draw_blockers);

    /* 3. Strip-cut primitive restart triggered by IB change bails cleanly to slow path without double IB bind:
     *    (a) via IASetIndexBuffer, and
     *    (b) directly inside try_fast_draw_churn (dirty IB with dirty_flags==0 + compatible PSO switch,
     *        matching ExecuteIndirect / invalidate_index_buffer). */
    pso1.graphics.index_buffer_strip_cut_value = D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_0xFFFF;
    pso2.graphics.index_buffer_strip_cut_value = D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_0xFFFF;
    list->dynamic_state.index_buffer_strip_cut_value = D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_0xFFFF;
    ID3D12GraphicsCommandList10_IASetPrimitiveTopology(iface, D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
    ID3D12GraphicsCommandList10_DrawIndexedInstanced(iface, 6, 1, 0, 0, 0);
    mock_reset_counters();
    ibv1.Format = DXGI_FORMAT_R32_UINT;
    ID3D12GraphicsCommandList10_IASetIndexBuffer(iface, &ibv1);
    ID3D12GraphicsCommandList10_DrawIndexedInstanced(iface, 6, 1, 0, 0, 0);
    CHECK(g_mock.bind_ib2_calls == 1 && g_mock.set_prim_restart_calls == 1 &&
            g_mock.draw_indexed_calls == 1 && list->dynamic_state.dirty_flags == 0,
            "strip-cut IB bailout (a) must bind IB once and emit primitive restart (ib=%u pr=%u draw=%u)",
            g_mock.bind_ib2_calls, g_mock.set_prim_restart_calls, g_mock.draw_indexed_calls);

    mock_reset_counters();
    list->index_buffer.is_dirty = true;
    list->fast_draw_blockers |= VKD3D_FAST_DRAW_BLOCK_INDEX_BUFFER;
    ID3D12GraphicsCommandList10_SetPipelineState(iface, &pso1.ID3D12PipelineState_iface);
    CHECK(list->dynamic_state.dirty_flags == 0,
            "strip-cut subcase (b) requires dirty_flags==0 before draw so try_fast_draw_churn runs IB update (%#x)",
            list->dynamic_state.dirty_flags);
    ID3D12GraphicsCommandList10_DrawIndexedInstanced(iface, 6, 1, 0, 0, 0);
    CHECK(g_mock.bind_ib2_calls == 1 && g_mock.set_prim_restart_calls == 1 &&
            g_mock.bind_pipeline_calls == 1 && g_mock.last_bound_pipeline == pso1.graphics.pipeline &&
            g_mock.draw_indexed_calls == 1 && list->current_pipeline == pso1.graphics.pipeline &&
            list->dynamic_state.dirty_flags == 0 && list->fast_draw_blockers == 0,
            "strip-cut IB bailout (b) in try_fast_draw_churn failed (ib=%u pr=%u pipe=%u draw=%u dyn=%#x blk=%#x)",
            g_mock.bind_ib2_calls, g_mock.set_prim_restart_calls, g_mock.bind_pipeline_calls,
            g_mock.draw_indexed_calls, list->dynamic_state.dirty_flags, list->fast_draw_blockers);
    pso1.graphics.index_buffer_strip_cut_value = D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED;
    pso2.graphics.index_buffer_strip_cut_value = D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED;
    list->dynamic_state.index_buffer_strip_cut_value = D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED;
    ID3D12GraphicsCommandList10_IASetPrimitiveTopology(iface, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    ID3D12GraphicsCommandList10_DrawIndexedInstanced(iface, 6, 1, 0, 0, 0);

    /* 4. PSO switch adding STENCIL_REFERENCE updates active_flags and emits stencil reference. */
    mock_reset_counters();
    ID3D12GraphicsCommandList10_SetPipelineState(iface, &pso_incompat.ID3D12PipelineState_iface);
    ID3D12GraphicsCommandList10_DrawIndexedInstanced(iface, 6, 1, 0, 0, 0);
    CHECK(g_mock.bind_pipeline_calls == 1 && g_mock.set_stencil_ref_calls == 1 &&
            g_mock.last_stencil_ref_face_mask == VK_STENCIL_FACE_FRONT_AND_BACK &&
            g_mock.last_bound_pipeline == pso_incompat.graphics.pipeline &&
            list->dynamic_state.active_flags == pso_incompat.graphics.pipeline_dynamic_states &&
            list->fast_draw_blockers == 0,
            "dynamic-state PSO switch adding STENCIL_REFERENCE must emit new dynamic state (sr=%u mask=%#x flags=%#x)",
            g_mock.set_stencil_ref_calls, g_mock.last_stencil_ref_face_mask, list->dynamic_state.active_flags);

    /* 5. DSV write promotion must refuse inline PSO switch inside try_fast_draw_churn
     *    (with blockers==0 and READ_ONLY DSV layout before switch) and split render pass via slow path. */
    memset(&fake_dsv_fmt, 0, sizeof(fake_dsv_fmt));
    fake_dsv_fmt.vk_format = VK_FORMAT_D32_SFLOAT;
    fake_dsv_fmt.vk_aspect_mask = VK_IMAGE_ASPECT_DEPTH_BIT;
    memset(&fake_dsv_res, 0, sizeof(fake_dsv_res));
    fake_dsv_res.desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    fake_dsv_res.desc.Width = 1280;
    fake_dsv_res.desc.Height = 720;
    fake_dsv_res.desc.DepthOrArraySize = 1;
    fake_dsv_res.desc.MipLevels = 1;
    fake_dsv_res.desc.SampleDesc.Count = 1;
    fake_dsv_res.desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
    fake_dsv_res.common_layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
    fake_dsv_res.format = &fake_dsv_fmt;
    fake_dsv_res.res.vk_image = (VkImage)(uintptr_t)0x8702u;
    memset(&fake_dsv_view, 0, sizeof(fake_dsv_view));
    fake_dsv_view.resource = &fake_dsv_res;
    fake_dsv_view.view = (struct vkd3d_view *)calloc(1, sizeof(*fake_dsv_view.view));
    CHECK(fake_dsv_view.view != NULL, "alloc fake_dsv_view.view");
    if (!fake_dsv_view.view)
        goto out_free_rt;
    fake_dsv_view.view->vk_image_view = (VkImageView)(uintptr_t)0x8802u;
    fake_dsv_view.view->info.texture.layer_count = 1;
    fake_dsv_view.view->format = &fake_dsv_fmt;
    fake_dsv_view.format = &fake_dsv_fmt;
    fake_dsv_view.width = 1280;
    fake_dsv_view.height = 720;
    fake_dsv_view.layer_count = 1;
    fake_dsv_view.sample_count = 1;
    dsv_h.ptr = (SIZE_T)&fake_dsv_view;

    pso1.graphics.dsv_format = &fake_dsv_fmt;
    ID3D12GraphicsCommandList10_OMSetRenderTargets(iface, 1, &rtv_h, FALSE, &dsv_h);
    ID3D12GraphicsCommandList10_SetPipelineState(iface, &pso1.ID3D12PipelineState_iface);
    ID3D12GraphicsCommandList10_DrawIndexedInstanced(iface, 6, 1, 0, 0, 0);
    CHECK(list->fast_draw_blockers == 0 && list->dynamic_state.dirty_flags == 0 &&
            list->dsv_layout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL &&
            list->dsv_plane_optimal_mask == 0,
            "pre-promotion DSV draw must reach blockers==0 with READ_ONLY DSV layout (blk=%#x dyn=%#x layout=%d mask=%#x)",
            list->fast_draw_blockers, list->dynamic_state.dirty_flags,
            (int)list->dsv_layout, list->dsv_plane_optimal_mask);
    mock_reset_counters();
    ID3D12GraphicsCommandList10_SetPipelineState(iface, &pso_dsv_write.ID3D12PipelineState_iface);
    ID3D12GraphicsCommandList10_DrawIndexedInstanced(iface, 6, 1, 0, 0, 0);
    CHECK(g_mock.end_rendering_calls == 1 && g_mock.begin_rendering_calls == 1 &&
            g_mock.bind_pipeline_calls == 1 && g_mock.draw_indexed_calls == 1 &&
            list->dsv_plane_optimal_mask == VKD3D_DEPTH_PLANE_OPTIMAL &&
            list->fast_draw_blockers == 0,
            "DSV write promotion PSO must split render pass via slow path (end=%u beg=%u pipe=%u draw=%u mask=%#x)",
            g_mock.end_rendering_calls, g_mock.begin_rendering_calls,
            g_mock.bind_pipeline_calls, g_mock.draw_indexed_calls, list->dsv_plane_optimal_mask);

    /* 6. DispatchMesh steady-state fast path + compatible mesh PSO switch + wrong-type Draw guard. */
    ID3D12GraphicsCommandList10_OMSetRenderTargets(iface, 1, &rtv_h, FALSE, NULL);
    ID3D12GraphicsCommandList10_SetPipelineState(iface, &mesh1.ID3D12PipelineState_iface);
    ID3D12GraphicsCommandList10_DispatchMesh(iface, 4, 1, 1);
    CHECK(list->active_pipeline_type == VKD3D_PIPELINE_TYPE_MESH_GRAPHICS &&
            list->fast_draw_blockers == 0 && list->dynamic_state.dirty_flags == 0,
            "initial DispatchMesh must reach clean fast-draw state (type=%u blk=%#x dyn=%#x)",
            list->active_pipeline_type, list->fast_draw_blockers, list->dynamic_state.dirty_flags);

    /* Steady-state DispatchMesh fast path. */
    mock_reset_counters();
    ID3D12GraphicsCommandList10_SetGraphicsRoot32BitConstant(iface, 0, 0xabcdef01u, 0);
    ID3D12GraphicsCommandList10_DispatchMesh(iface, 8, 2, 1);
    CHECK(g_mock.draw_mesh_calls == 1 && g_mock.push_data_calls == 1 &&
            g_mock.bind_pipeline_calls == 0 && g_mock.begin_rendering_calls == 0,
            "steady-state DispatchMesh fast path failed (mesh=%u push=%u pipe=%u rp=%u)",
            g_mock.draw_mesh_calls, g_mock.push_data_calls,
            g_mock.bind_pipeline_calls, g_mock.begin_rendering_calls);

    /* Compatible mesh PSO switch inline. */
    mock_reset_counters();
    ID3D12GraphicsCommandList10_SetPipelineState(iface, &mesh2.ID3D12PipelineState_iface);
    ID3D12GraphicsCommandList10_DispatchMesh(iface, 2, 1, 1);
    CHECK(g_mock.draw_mesh_calls == 1 && g_mock.bind_pipeline_calls == 1 &&
            g_mock.last_bound_pipeline == mesh2.graphics.pipeline &&
            g_mock.begin_rendering_calls == 0 && list->fast_draw_blockers == 0,
            "mesh PSO inline switch failed (mesh=%u pipe=%u rp=%u blk=%#x)",
            g_mock.draw_mesh_calls, g_mock.bind_pipeline_calls,
            g_mock.begin_rendering_calls, list->fast_draw_blockers);

    /* Calling DrawInstanced while switching to a MESH_GRAPHICS PSO must NOT take fast draw or emit vkCmdDraw! */
    mock_reset_counters();
    ID3D12GraphicsCommandList10_SetPipelineState(iface, &mesh1.ID3D12PipelineState_iface);
    ID3D12GraphicsCommandList10_DrawInstanced(iface, 3, 1, 0, 0);
    CHECK(g_mock.draw_calls == 0,
            "DrawInstanced with MESH_GRAPHICS PSO bound must not emit vkCmdDraw (draw=%u)",
            g_mock.draw_calls);

    hr = ID3D12GraphicsCommandList10_Close(iface);
    CHECK(SUCCEEDED(hr), "1H final Close failed: %#x", (unsigned int)hr);

    free(fake_dsv_view.view);
out_free_rt:
    free(fake_rt_view.view);
out:
    ID3D12GraphicsCommandList10_Release(iface);
    ID3D12CommandAllocator_Release(&alloc->ID3D12CommandAllocator_iface);
    rs_test_release_root_signature(rs);
    destroy_test_device(device);
}

struct va_mutex_holder
{
    pthread_mutex_t *mutex;
    uint32_t locked;
    uint32_t release;
};

static void *hold_va_mutex_thread(void *arg)
{
    struct va_mutex_holder *h = arg;
    pthread_mutex_lock(h->mutex);
    vkd3d_atomic_uint32_store_explicit(&h->locked, 1, vkd3d_memory_order_release);
    while (!vkd3d_atomic_uint32_load_explicit(&h->release, vkd3d_memory_order_acquire))
        Sleep(1);
    pthread_mutex_unlock(h->mutex);
    return NULL;
}

static void test_fast_path_1i_mru_va_cache_and_dynamic_stride(void)
{
    struct d3d12_device *device;
    struct d3d12_command_allocator *alloc = NULL;
    struct d3d12_command_list *list;
    d3d12_command_list_iface *iface;
    struct d3d12_pipeline_state pso_dyn_stride, pso_static_stride;
    struct vkd3d_unique_resource ib_small, vb1_small, vb2_small, vb3_small, vb1_replaced;
    struct va_mutex_holder holder;
    pthread_t th = NULL;
    D3D12_VIEWPORT vp = { 0.0f, 0.0f, 1280.0f, 720.0f, 0.0f, 1.0f };
    D3D12_RECT sc = { 0, 0, 1280, 720 };
    D3D12_INDEX_BUFFER_VIEW ibv;
    D3D12_VERTEX_BUFFER_VIEW vbv[2];
    HRESULT hr;
    int rc;

    mock_reset_all();
    device = create_test_device(RS_TEST_DESCRIPTOR_HEAP);
    CHECK(device != NULL, "create_test_device failed for 1I test");
    if (!device)
        return;

    list = create_test_list(device, &alloc);
    iface = &list->ID3D12GraphicsCommandList_iface;

    init_graphics_pso(&pso_dyn_stride, device, (VkPipeline)(uintptr_t)0xa01u);
    pso_dyn_stride.graphics.pipeline_dynamic_states |= VKD3D_DYNAMIC_STATE_VERTEX_BUFFER_STRIDE;
    pso_dyn_stride.graphics.vertex_buffer_mask = 0x3u;

    init_graphics_pso(&pso_static_stride, device, (VkPipeline)(uintptr_t)0xa02u);
    pso_static_stride.graphics.vertex_buffer_mask = 0x3u;

    /* All four buffers are < VKD3D_VA_BLOCK_SIZE (64 KB), so vkd3d_va_map_deref()
     * MUST acquire va_map->mutex whenever the MRU cache misses. */
    memset(&ib_small, 0, sizeof(ib_small));
    ib_small.vk_buffer = (VkBuffer)(uintptr_t)0xa101u;
    ib_small.va = 0x90000000ull;
    ib_small.size = 4096;
#ifdef VKD3D_ENABLE_BREADCRUMBS
    ib_small.cookie.index = 41u;
#endif
    vkd3d_va_map_insert(&device->memory_allocator.va_map, &ib_small);

    memset(&vb1_small, 0, sizeof(vb1_small));
    vb1_small.vk_buffer = (VkBuffer)(uintptr_t)0xa201u;
    vb1_small.va = 0x91000000ull;
    vb1_small.size = 4096;
#ifdef VKD3D_ENABLE_BREADCRUMBS
    vb1_small.cookie.index = 42u;
#endif
    vkd3d_va_map_insert(&device->memory_allocator.va_map, &vb1_small);

    memset(&vb2_small, 0, sizeof(vb2_small));
    vb2_small.vk_buffer = (VkBuffer)(uintptr_t)0xa202u;
    vb2_small.va = 0x92000000ull;
    vb2_small.size = 4096;
    vkd3d_va_map_insert(&device->memory_allocator.va_map, &vb2_small);

    memset(&vb3_small, 0, sizeof(vb3_small));
    vb3_small.vk_buffer = (VkBuffer)(uintptr_t)0xa203u;
    vb3_small.va = 0x93000000ull;
    vb3_small.size = 4096;
    vkd3d_va_map_insert(&device->memory_allocator.va_map, &vb3_small);

    /* Prime MRU caches (ib_va_cache + 2-slot vb_va_cache) and prime a steady-state draw. */
    ID3D12GraphicsCommandList10_SetPipelineState(iface, &pso_dyn_stride.ID3D12PipelineState_iface);
    ID3D12GraphicsCommandList10_IASetPrimitiveTopology(iface, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    ID3D12GraphicsCommandList10_RSSetViewports(iface, 1, &vp);
    ID3D12GraphicsCommandList10_RSSetScissorRects(iface, 1, &sc);

    ibv.BufferLocation = ib_small.va;
    ibv.SizeInBytes = 256;
    ibv.Format = DXGI_FORMAT_R16_UINT;
    ID3D12GraphicsCommandList10_IASetIndexBuffer(iface, &ibv);

    vbv[0].BufferLocation = vb1_small.va;
    vbv[0].SizeInBytes = 256;
    vbv[0].StrideInBytes = 16;
    vbv[1].BufferLocation = vb2_small.va;
    vbv[1].SizeInBytes = 256;
    vbv[1].StrideInBytes = 24;
    ID3D12GraphicsCommandList10_IASetVertexBuffers(iface, 0, 2, vbv);
    ID3D12GraphicsCommandList10_DrawIndexedInstanced(iface, 6, 1, 0, 0, 0);
    CHECK(list->fast_draw_blockers == 0 && list->current_pipeline == pso_dyn_stride.graphics.pipeline,
            "1I prime draw must reach steady state (blk=%#x)", list->fast_draw_blockers);

#ifdef VKD3D_ENABLE_BREADCRUMBS
    CHECK(list->ib_va_cache.cookie_index == 41u && list->vb_va_cache[1].cookie_index == 42u,
            "MRU VA cache must preserve breadcrumb cookie indices (ib=%u vb=%u)",
            list->ib_va_cache.cookie_index, list->vb_va_cache[1].cookie_index);
#else
    CHECK(list->ib_va_cache.cookie_index == 0u && list->vb_va_cache[0].cookie_index == 0u,
            "MRU VA cache cookie_index must be 0 when breadcrumbs disabled");
#endif

    /* 1. Hold va_map->mutex on a helper thread: stepping offsets inside ib_small, vb1_small, and
     *    vb2_small MUST hit the MRU caches without ever touching va_map->mutex! */
    holder.mutex = &device->memory_allocator.va_map.mutex;
    holder.locked = 0;
    holder.release = 0;
    rc = pthread_create(&th, NULL, hold_va_mutex_thread, &holder);
    CHECK(rc == 0, "spawn va_map mutex holder thread (rc=%d)", rc);
    if (rc == 0)
    {
        while (!vkd3d_atomic_uint32_load_explicit(&holder.locked, vkd3d_memory_order_acquire))
            Sleep(1);

        ibv.BufferLocation = ib_small.va + 128;
        ID3D12GraphicsCommandList10_IASetIndexBuffer(iface, &ibv);
        CHECK(list->index_buffer.buffer == ib_small.vk_buffer &&
                list->index_buffer.buffer_va == ib_small.va &&
                list->index_buffer.offset == 128,
                "IB MRU cache hit failed (buf=0x%llx off=%llu)",
                (unsigned long long)(uintptr_t)list->index_buffer.buffer,
                (unsigned long long)list->index_buffer.offset);

        /* Alternate both small VBs at new offsets AND change stride on dynamic-stride PSO. */
        vbv[0].BufferLocation = vb1_small.va + 64;
        vbv[0].StrideInBytes = 32;
        vbv[1].BufferLocation = vb2_small.va + 96;
        vbv[1].StrideInBytes = 48;
        ID3D12GraphicsCommandList10_IASetVertexBuffers(iface, 0, 2, vbv);
        CHECK(list->dynamic_state.vertex_buffers[0] == vb1_small.vk_buffer &&
                list->dynamic_state.vertex_offsets[0] == 64 &&
                list->dynamic_state.vertex_strides[0] == 32 &&
                list->dynamic_state.vertex_buffers[1] == vb2_small.vk_buffer &&
                list->dynamic_state.vertex_offsets[1] == 96 &&
                list->dynamic_state.vertex_strides[1] == 48,
                "2-slot VB MRU cache hit failed (b0=0x%llx o0=%llu b1=0x%llx o1=%llu)",
                (unsigned long long)(uintptr_t)list->dynamic_state.vertex_buffers[0],
                (unsigned long long)list->dynamic_state.vertex_offsets[0],
                (unsigned long long)(uintptr_t)list->dynamic_state.vertex_buffers[1],
                (unsigned long long)list->dynamic_state.vertex_offsets[1]);

        /* 2. Dynamic-stride PSO: stride change must NOT invalidate current_pipeline or latch PIPELINE blocker,
         *    and the subsequent draw must stay on fast churn (0 pipeline binds, 1 VB2 bind with new strides). */
        CHECK(list->current_pipeline == pso_dyn_stride.graphics.pipeline &&
                (list->fast_draw_blockers & VKD3D_FAST_DRAW_BLOCK_PIPELINE) == 0 &&
                (list->dynamic_state.dirty_flags & VKD3D_DYNAMIC_STATE_VERTEX_BUFFER_STRIDE) != 0,
                "stride change with dynamic VERTEX_BUFFER_STRIDE must keep current_pipeline valid (pipe=0x%llx blk=%#x dyn=%#x)",
                (unsigned long long)(uintptr_t)list->current_pipeline,
                list->fast_draw_blockers, list->dynamic_state.dirty_flags);

        mock_reset_counters();
        ID3D12GraphicsCommandList10_DrawIndexedInstanced(iface, 6, 1, 0, 0, 0);
        CHECK(g_mock.bind_pipeline_calls == 0 &&
                g_mock.bind_vb2_calls == 1 &&
                g_mock.draw_indexed_calls == 1 &&
                g_mock.last_vb_strides[0] == 32 &&
                g_mock.last_vb_strides[1] == 48 &&
                list->dynamic_state.dirty_flags == 0 &&
                list->fast_draw_blockers == 0,
                "dynamic-stride draw must stay on fast churn (pipe=%u vb2=%u draw=%u s0=%llu s1=%llu dyn=%#x blk=%#x)",
                g_mock.bind_pipeline_calls, g_mock.bind_vb2_calls, g_mock.draw_indexed_calls,
                (unsigned long long)g_mock.last_vb_strides[0],
                (unsigned long long)g_mock.last_vb_strides[1],
                list->dynamic_state.dirty_flags, list->fast_draw_blockers);

        /* Verify MRU promotion preserves both slots cleanly without duplicating/clobbering slot 1. */
        vbv[0].BufferLocation = vb1_small.va + 256;
        ID3D12GraphicsCommandList10_IASetVertexBuffers(iface, 0, 1, &vbv[0]);
        CHECK(list->dynamic_state.vertex_buffers[0] == vb1_small.vk_buffer &&
                list->dynamic_state.vertex_offsets[0] == 256 &&
                list->vb_va_cache[0].vk_buffer == vb1_small.vk_buffer &&
                list->vb_va_cache[1].vk_buffer == vb2_small.vk_buffer,
                "VB MRU promotion failed (off=%llu mru0=0x%llx mru1=0x%llx)",
                (unsigned long long)list->dynamic_state.vertex_offsets[0],
                (unsigned long long)(uintptr_t)list->vb_va_cache[0].vk_buffer,
                (unsigned long long)(uintptr_t)list->vb_va_cache[1].vk_buffer);

        vkd3d_atomic_uint32_store_explicit(&holder.release, 1, vkd3d_memory_order_release);
        pthread_join(th, NULL);
    }

    /* 2b. Verify 2-slot LRU eviction with a 3rd small VB (evicts vb2_small, keeps vb1_small in slot 1). */
    vbv[0].BufferLocation = vb3_small.va + 32;
    ID3D12GraphicsCommandList10_IASetVertexBuffers(iface, 0, 1, &vbv[0]);
    CHECK(list->dynamic_state.vertex_buffers[0] == vb3_small.vk_buffer &&
            list->dynamic_state.vertex_offsets[0] == 32 &&
            list->vb_va_cache[0].vk_buffer == vb3_small.vk_buffer &&
            list->vb_va_cache[1].vk_buffer == vb1_small.vk_buffer,
            "VB LRU eviction failed (mru0=0x%llx mru1=0x%llx)",
            (unsigned long long)(uintptr_t)list->vb_va_cache[0].vk_buffer,
            (unsigned long long)(uintptr_t)list->vb_va_cache[1].vk_buffer);

    /* 2c. Verify ib_va_cache and vb_va_cache survive Close() + Reset() and hit without va_map->mutex. */
    hr = ID3D12GraphicsCommandList10_Close(iface);
    CHECK(SUCCEEDED(hr), "1I Close before Reset failed: %#x", (unsigned int)hr);
    hr = ID3D12GraphicsCommandList10_Reset(iface, &alloc->ID3D12CommandAllocator_iface, NULL);
    CHECK(SUCCEEDED(hr), "1I Reset failed: %#x", (unsigned int)hr);

    holder.locked = 0;
    holder.release = 0;
    rc = pthread_create(&th, NULL, hold_va_mutex_thread, &holder);
    CHECK(rc == 0, "spawn post-Reset mutex holder thread (rc=%d)", rc);
    if (rc == 0)
    {
        while (!vkd3d_atomic_uint32_load_explicit(&holder.locked, vkd3d_memory_order_acquire))
            Sleep(1);

        ibv.BufferLocation = ib_small.va + 512;
        ID3D12GraphicsCommandList10_IASetIndexBuffer(iface, &ibv);
        vbv[0].BufferLocation = vb1_small.va + 512;
        ID3D12GraphicsCommandList10_IASetVertexBuffers(iface, 0, 1, &vbv[0]);
        CHECK(list->index_buffer.buffer == ib_small.vk_buffer &&
                list->index_buffer.offset == 512 &&
                list->dynamic_state.vertex_buffers[0] == vb1_small.vk_buffer &&
                list->dynamic_state.vertex_offsets[0] == 512,
                "post-Reset MRU cache must hit without va_map->mutex (ib=0x%llx vb=0x%llx)",
                (unsigned long long)(uintptr_t)list->index_buffer.buffer,
                (unsigned long long)(uintptr_t)list->dynamic_state.vertex_buffers[0]);

        vkd3d_atomic_uint32_store_explicit(&holder.release, 1, vkd3d_memory_order_release);
        pthread_join(th, NULL);
    }

    /* 3. Static-stride PSO (without VKD3D_DYNAMIC_STATE_VERTEX_BUFFER_STRIDE): stride change MUST still invalidate pipeline. */
    ID3D12GraphicsCommandList10_SetPipelineState(iface, &pso_static_stride.ID3D12PipelineState_iface);
    ID3D12GraphicsCommandList10_IASetPrimitiveTopology(iface, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    ID3D12GraphicsCommandList10_RSSetViewports(iface, 1, &vp);
    ID3D12GraphicsCommandList10_RSSetScissorRects(iface, 1, &sc);
    ID3D12GraphicsCommandList10_DrawIndexedInstanced(iface, 6, 1, 0, 0, 0);
    CHECK(list->current_pipeline == pso_static_stride.graphics.pipeline &&
            (list->dynamic_state.active_flags & VKD3D_DYNAMIC_STATE_VERTEX_BUFFER_STRIDE) == 0,
            "static-stride PSO prime failed (flags=%#x)", list->dynamic_state.active_flags);
    vbv[0].StrideInBytes = 64;
    ID3D12GraphicsCommandList10_IASetVertexBuffers(iface, 0, 1, &vbv[0]);
    CHECK(list->current_pipeline == VK_NULL_HANDLE &&
            (list->fast_draw_blockers & VKD3D_FAST_DRAW_BLOCK_PIPELINE) != 0,
            "stride change without dynamic VERTEX_BUFFER_STRIDE must still invalidate current_pipeline");

    /* 4. Generation invalidation: remove vb1_small and insert vb1_replaced at the EXACT SAME VA
     *    with a new VkBuffer -> MRU cache must miss and resolve vb1_replaced. */
    vkd3d_va_map_remove(&device->memory_allocator.va_map, &vb1_small);
    memset(&vb1_replaced, 0, sizeof(vb1_replaced));
    vb1_replaced.vk_buffer = (VkBuffer)(uintptr_t)0xa999u;
    vb1_replaced.va = vb1_small.va;
    vb1_replaced.size = 4096;
    vkd3d_va_map_insert(&device->memory_allocator.va_map, &vb1_replaced);

    vbv[0].BufferLocation = vb1_replaced.va + 128;
    ID3D12GraphicsCommandList10_IASetVertexBuffers(iface, 0, 1, &vbv[0]);
    CHECK(list->dynamic_state.vertex_buffers[0] == vb1_replaced.vk_buffer &&
            list->dynamic_state.vertex_offsets[0] == 128,
            "va_map generation bump must invalidate stale VB MRU cache (buf=0x%llx off=%llu)",
            (unsigned long long)(uintptr_t)list->dynamic_state.vertex_buffers[0],
            (unsigned long long)list->dynamic_state.vertex_offsets[0]);

    /* 5. Re-prime ib_va_cache at the CURRENT generation so the range bounds check is genuinely
     *    evaluated (not short-circuited by stale generation), then test exact upper (va + size)
     *    and lower (va - 1) boundaries. */
    ibv.BufferLocation = ib_small.va;
    ID3D12GraphicsCommandList10_IASetIndexBuffer(iface, &ibv);
    CHECK(list->ib_va_cache.vk_buffer == ib_small.vk_buffer &&
            list->ib_va_cache.generation == vkd3d_va_map_generation(&device->memory_allocator.va_map),
            "ib_va_cache re-prime at current generation failed (gen=%u map_gen=%u)",
            list->ib_va_cache.generation,
            vkd3d_va_map_generation(&device->memory_allocator.va_map));

    ibv.BufferLocation = ib_small.va + ib_small.size;
    ID3D12GraphicsCommandList10_IASetIndexBuffer(iface, &ibv);
    CHECK(list->index_buffer.buffer == VK_NULL_HANDLE,
            "IB VA at exact upper boundary va+size must miss MRU cache and resolve NULL (0x%llx)",
            (unsigned long long)(uintptr_t)list->index_buffer.buffer);

    ibv.BufferLocation = ib_small.va - 1;
    ID3D12GraphicsCommandList10_IASetIndexBuffer(iface, &ibv);
    CHECK(list->index_buffer.buffer == VK_NULL_HANDLE,
            "IB VA at lower boundary va-1 must miss MRU cache and resolve NULL (0x%llx)",
            (unsigned long long)(uintptr_t)list->index_buffer.buffer);

    hr = ID3D12GraphicsCommandList10_Close(iface);
    CHECK(SUCCEEDED(hr), "1I Close failed: %#x", (unsigned int)hr);

    ID3D12GraphicsCommandList10_Release(iface);
    ID3D12CommandAllocator_Release(&alloc->ID3D12CommandAllocator_iface);
    destroy_test_device(device);
}

static void test_fast_path_1j_copy_utils_and_vbo_addr1(void)
{
    static const size_t sizes[] = { 0, 16, 32, 64, 80, 128, 144 };
    struct d3d12_device *device;
    struct d3d12_command_allocator *alloc = NULL;
    struct d3d12_command_list *list;
    d3d12_command_list_iface *iface;
    struct d3d12_pipeline_state pso;
    struct vkd3d_unique_resource vb1, vb2;
    D3D12_VIEWPORT vp = { 0.0f, 0.0f, 1280.0f, 720.0f, 0.0f, 1.0f };
    D3D12_RECT sc = { 0, 0, 1280, 720 };
    D3D12_VERTEX_BUFFER_VIEW vbv[2];
    _Alignas(64) uint8_t src_buf[256];
    _Alignas(64) uint8_t dst_buf[256];
    unsigned int s, i;
    HRESULT hr;

    /* 1. Verify 64B-batched + 16B-tail aligned memcpy helpers (non-temporal & cached)
     *    at both 64B-aligned (+64) and 16B-only-aligned (+16) offsets with guard bytes. */
    for (i = 0; i < sizeof(src_buf); ++i)
        src_buf[i] = (uint8_t)(0x10u + i);

    for (s = 0; s < ARRAY_SIZE(sizes); ++s)
    {
        static const size_t offsets[] = { 16, 64 };
        size_t sz = sizes[s];
        unsigned int o;

        for (o = 0; o < ARRAY_SIZE(offsets); ++o)
        {
            size_t off = offsets[o];

            memset(dst_buf, 0x5au, sizeof(dst_buf));
            vkd3d_memcpy_aligned_non_temporal(dst_buf + off, src_buf + off, sz);
            vkd3d_memcpy_non_temporal_barrier();
            CHECK((sz == 0 || memcmp(dst_buf + off, src_buf + off, sz) == 0) &&
                    dst_buf[off - 1] == 0x5au && dst_buf[off + sz] == 0x5au,
                    "vkd3d_memcpy_aligned_non_temporal off=%zu size=%zu exact copy + guard failed",
                    off, sz);

            memset(dst_buf, 0xa5u, sizeof(dst_buf));
            vkd3d_memcpy_aligned_cached(dst_buf + off, src_buf + off, sz);
            CHECK((sz == 0 || memcmp(dst_buf + off, src_buf + off, sz) == 0) &&
                    dst_buf[off - 1] == 0xa5u && dst_buf[off + sz] == 0xa5u,
                    "vkd3d_memcpy_aligned_cached off=%zu size=%zu exact copy + guard failed",
                    off, sz);
        }
    }

    /* 2. Verify inline range.count == 1 and multi-slot range.count == 2 vkCmdBindVertexBuffers3KHR. */
    mock_reset_all();
    device = create_test_device(RS_TEST_DESCRIPTOR_HEAP);
    CHECK(device != NULL, "create_test_device failed for 1J test");
    if (!device)
        return;

    device->device_info.device_address_commands_features.deviceAddressCommands = VK_TRUE;

    list = create_test_list(device, &alloc);
    iface = &list->ID3D12GraphicsCommandList_iface;

    init_graphics_pso(&pso, device, (VkPipeline)(uintptr_t)0xb01u);
    pso.graphics.pipeline_dynamic_states |= VKD3D_DYNAMIC_STATE_VERTEX_BUFFER_STRIDE;
    pso.graphics.vertex_buffer_mask = 0x3u;

    memset(&vb1, 0, sizeof(vb1));
    vb1.vk_buffer = (VkBuffer)(uintptr_t)0xb101u;
    vb1.va = 0x95000000ull;
    vb1.size = 4096;
    vkd3d_va_map_insert(&device->memory_allocator.va_map, &vb1);

    memset(&vb2, 0, sizeof(vb2));
    vb2.vk_buffer = (VkBuffer)(uintptr_t)0xb102u;
    vb2.va = 0x96000000ull;
    vb2.size = 4096;
    vkd3d_va_map_insert(&device->memory_allocator.va_map, &vb2);

    ID3D12GraphicsCommandList10_SetPipelineState(iface, &pso.ID3D12PipelineState_iface);
    ID3D12GraphicsCommandList10_IASetPrimitiveTopology(iface, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    ID3D12GraphicsCommandList10_RSSetViewports(iface, 1, &vp);
    ID3D12GraphicsCommandList10_RSSetScissorRects(iface, 1, &sc);

    /* Multi-slot bind (count == 2) */
    vbv[0].BufferLocation = vb1.va + 64;
    vbv[0].SizeInBytes = 512;
    vbv[0].StrideInBytes = 32;
    vbv[1].BufferLocation = vb2.va + 128;
    vbv[1].SizeInBytes = 256;
    vbv[1].StrideInBytes = 16;
    ID3D12GraphicsCommandList10_IASetVertexBuffers(iface, 0, 2, vbv);
    mock_reset_counters();
    ID3D12GraphicsCommandList10_DrawInstanced(iface, 3, 1, 0, 0);
    CHECK(g_mock.bind_vb3_calls == 1 && g_mock.last_vb3_first == 0 && g_mock.last_vb3_count == 2 &&
            g_mock.last_vb3_infos[0].addressRange.address == vb1.va + 64 &&
            g_mock.last_vb3_infos[0].addressRange.size == 512 &&
            g_mock.last_vb3_infos[0].addressRange.stride == 32 &&
            g_mock.last_vb3_infos[1].addressRange.address == vb2.va + 128 &&
            g_mock.last_vb3_infos[1].addressRange.size == 256 &&
            g_mock.last_vb3_infos[1].addressRange.stride == 16,
            "multi-slot BindVertexBuffers3KHR failed (calls=%u cnt=%u)",
            g_mock.bind_vb3_calls, g_mock.last_vb3_count);

    /* Single-slot inline fast path (range.count == 1, valid buffer) */
    vbv[0].BufferLocation = vb1.va + 256;
    vbv[0].SizeInBytes = 1024;
    vbv[0].StrideInBytes = 48;
    ID3D12GraphicsCommandList10_IASetVertexBuffers(iface, 0, 1, &vbv[0]);
    mock_reset_counters();
    ID3D12GraphicsCommandList10_DrawInstanced(iface, 3, 1, 0, 0);
    CHECK(g_mock.bind_vb3_calls == 1 && g_mock.last_vb3_first == 0 && g_mock.last_vb3_count == 1 &&
            g_mock.last_vb3_infos[0].sType == VK_STRUCTURE_TYPE_BIND_VERTEX_BUFFER_3_INFO_KHR &&
            g_mock.last_vb3_infos[0].setStride == VK_TRUE &&
            g_mock.last_vb3_infos[0].addressRange.address == vb1.va + 256 &&
            g_mock.last_vb3_infos[0].addressRange.size == 1024 &&
            g_mock.last_vb3_infos[0].addressRange.stride == 48,
            "single-slot inline BindVertexBuffers3KHR failed (calls=%u cnt=%u addr=0x%llx)",
            g_mock.bind_vb3_calls, g_mock.last_vb3_count,
            (unsigned long long)g_mock.last_vb3_infos[0].addressRange.address);

    /* Single-slot inline fast path on non-zero slot (start_slot == 1, range.count == 1) */
    vbv[1].BufferLocation = vb2.va + 512;
    vbv[1].SizeInBytes = 768;
    vbv[1].StrideInBytes = 24;
    ID3D12GraphicsCommandList10_IASetVertexBuffers(iface, 1, 1, &vbv[1]);
    mock_reset_counters();
    ID3D12GraphicsCommandList10_DrawInstanced(iface, 3, 1, 0, 0);
    CHECK(g_mock.bind_vb3_calls == 1 && g_mock.last_vb3_first == 1 && g_mock.last_vb3_count == 1 &&
            g_mock.last_vb3_infos[0].addressRange.address == vb2.va + 512 &&
            g_mock.last_vb3_infos[0].addressRange.size == 768 &&
            g_mock.last_vb3_infos[0].addressRange.stride == 24,
            "single-slot non-zero BindVertexBuffers3KHR failed (calls=%u first=%u cnt=%u)",
            g_mock.bind_vb3_calls, g_mock.last_vb3_first, g_mock.last_vb3_count);

    /* Single-slot inline fast path with NULL buffer (BufferLocation == 0 -> address/size/stride 0) */
    vbv[0].BufferLocation = 0;
    vbv[0].SizeInBytes = 0;
    vbv[0].StrideInBytes = 0;
    ID3D12GraphicsCommandList10_IASetVertexBuffers(iface, 0, 1, &vbv[0]);
    mock_reset_counters();
    ID3D12GraphicsCommandList10_DrawInstanced(iface, 3, 1, 0, 0);
    CHECK(g_mock.bind_vb3_calls == 1 && g_mock.last_vb3_count == 1 &&
            g_mock.last_vb3_infos[0].addressRange.address == 0 &&
            g_mock.last_vb3_infos[0].addressRange.size == 0 &&
            g_mock.last_vb3_infos[0].addressRange.stride == 0,
            "single-slot inline NULL BindVertexBuffers3KHR failed (calls=%u addr=0x%llx)",
            g_mock.bind_vb3_calls,
            (unsigned long long)g_mock.last_vb3_infos[0].addressRange.address);

    hr = ID3D12GraphicsCommandList10_Close(iface);
    CHECK(SUCCEEDED(hr), "1J Close failed: %#x", (unsigned int)hr);

    ID3D12GraphicsCommandList10_Release(iface);
    ID3D12CommandAllocator_Release(&alloc->ID3D12CommandAllocator_iface);
    destroy_test_device(device);
}

static void test_fast_path_1l_dynamic_churn_topology_and_dispatch(void)
{
    struct d3d12_device *device;
    struct d3d12_command_allocator *alloc = NULL;
    struct d3d12_command_list *list;
    d3d12_command_list_iface *iface;
    struct d3d12_root_signature *rs_gfx = NULL, *rs_comp = NULL;
    struct d3d12_pipeline_state pso_dyn, pso_dyn_vb, pso_static_topo, pso_disallowed_dyn, mesh1, mesh2;
    struct d3d12_pipeline_state comp1, comp2, comp_barrier;
    struct vkd3d_unique_resource ib1, vb1;
    struct vkd3d_format fake_rt_fmt;
    struct d3d12_resource fake_rt_res;
    struct d3d12_rtv_desc fake_rt_view;
    D3D12_CPU_DESCRIPTOR_HANDLE rtv_h;
    D3D12_ROOT_PARAMETER1 root_param;
    D3D12_ROOT_SIGNATURE_DESC1 rs_desc;
    D3D12_VIEWPORT vp1 = { 0.0f, 0.0f, 800.0f, 600.0f, 0.0f, 1.0f };
    D3D12_VIEWPORT vp2 = { 10.0f, 20.0f, 640.0f, 480.0f, 0.0f, 1.0f };
    D3D12_RECT sc1 = { 0, 0, 800, 600 };
    D3D12_RECT sc2 = { 10, 20, 650, 500 };
    FLOAT blend1[4] = { 0.25f, 0.5f, 0.75f, 1.0f };
    FLOAT blend2[4] = { 1.0f, 0.0f, 0.5f, 0.25f };
    D3D12_INDEX_BUFFER_VIEW ibv;
    D3D12_VERTEX_BUFFER_VIEW vbv;
    HRESULT hr;

    mock_reset_all();
    device = create_test_device(RS_TEST_DESCRIPTOR_HEAP);
    CHECK(device != NULL, "create_test_device failed for 1L test");
    if (!device)
        return;

    memset(&root_param, 0, sizeof(root_param));
    root_param.ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    root_param.Constants.ShaderRegister = 0;
    root_param.Constants.Num32BitValues = 4;
    root_param.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    memset(&rs_desc, 0, sizeof(rs_desc));
    rs_desc.NumParameters = 1;
    rs_desc.pParameters = &root_param;
    hr = rs_test_create_root_signature(device, &rs_desc, &rs_gfx);
    CHECK(SUCCEEDED(hr) && rs_gfx != NULL, "1L rs_gfx create failed");
    hr = rs_test_create_root_signature(device, &rs_desc, &rs_comp);
    CHECK(SUCCEEDED(hr) && rs_comp != NULL, "1L rs_comp create failed");
    if (!rs_gfx || !rs_comp)
    {
        if (rs_gfx)
            rs_test_release_root_signature(rs_gfx);
        if (rs_comp)
            rs_test_release_root_signature(rs_comp);
        destroy_test_device(device);
        return;
    }

    list = create_test_list(device, &alloc);
    iface = &list->ID3D12GraphicsCommandList_iface;

    init_graphics_pso(&pso_dyn, device, (VkPipeline)(uintptr_t)0xc01u);
    pso_dyn.graphics.pipeline_dynamic_states =
            VKD3D_DYNAMIC_STATE_VIEWPORT | VKD3D_DYNAMIC_STATE_SCISSOR |
            VKD3D_DYNAMIC_STATE_TOPOLOGY | VKD3D_DYNAMIC_STATE_BLEND_CONSTANTS |
            VKD3D_DYNAMIC_STATE_STENCIL_REFERENCE | VKD3D_DYNAMIC_STATE_STENCIL_WRITE_MASK |
            VKD3D_DYNAMIC_STATE_PRIMITIVE_RESTART;

    init_graphics_pso(&pso_dyn_vb, device, (VkPipeline)(uintptr_t)0xc02u);
    pso_dyn_vb.graphics.pipeline_dynamic_states =
            pso_dyn.graphics.pipeline_dynamic_states | VKD3D_DYNAMIC_STATE_VERTEX_BUFFER_STRIDE;
    pso_dyn_vb.graphics.vertex_buffer_mask = 0x1u;

    init_graphics_pso(&pso_static_topo, device, (VkPipeline)(uintptr_t)0xc03u);
    pso_static_topo.graphics.pipeline_dynamic_states =
            VKD3D_DYNAMIC_STATE_VIEWPORT | VKD3D_DYNAMIC_STATE_SCISSOR;

    init_graphics_pso(&pso_disallowed_dyn, device, (VkPipeline)(uintptr_t)0xc04u);
    pso_disallowed_dyn.graphics.pipeline_dynamic_states =
            pso_dyn.graphics.pipeline_dynamic_states | VKD3D_DYNAMIC_STATE_RASTERIZATION_SAMPLES;

    init_graphics_pso(&mesh1, device, (VkPipeline)(uintptr_t)0xc11u);
    mesh1.pipeline_type = VKD3D_PIPELINE_TYPE_MESH_GRAPHICS;
    mesh1.graphics.stage_flags = VK_SHADER_STAGE_MESH_BIT_EXT | VK_SHADER_STAGE_FRAGMENT_BIT;
    mesh1.graphics.pipeline_dynamic_states =
            VKD3D_DYNAMIC_STATE_VIEWPORT | VKD3D_DYNAMIC_STATE_SCISSOR |
            VKD3D_DYNAMIC_STATE_BLEND_CONSTANTS;

    init_graphics_pso(&mesh2, device, (VkPipeline)(uintptr_t)0xc12u);
    mesh2.pipeline_type = VKD3D_PIPELINE_TYPE_MESH_GRAPHICS;
    mesh2.graphics.stage_flags = VK_SHADER_STAGE_MESH_BIT_EXT | VK_SHADER_STAGE_FRAGMENT_BIT;
    mesh2.graphics.pipeline_dynamic_states =
            VKD3D_DYNAMIC_STATE_VIEWPORT | VKD3D_DYNAMIC_STATE_SCISSOR |
            VKD3D_DYNAMIC_STATE_BLEND_CONSTANTS | VKD3D_DYNAMIC_STATE_STENCIL_REFERENCE;

    init_compute_pso(&comp1, device, (VkPipeline)(uintptr_t)0xc21u);
    init_compute_pso(&comp2, device, (VkPipeline)(uintptr_t)0xc22u);
    init_compute_pso(&comp_barrier, device, (VkPipeline)(uintptr_t)0xc23u);
    comp_barrier.compute.code.meta.flags = VKD3D_SHADER_META_FLAG_FORCE_COMPUTE_BARRIER_AFTER_DISPATCH;

    memset(&ib1, 0, sizeof(ib1));
    ib1.vk_buffer = (VkBuffer)(uintptr_t)0xc300u;
    ib1.va = 0x97000000ull;
    ib1.size = 4096;
    vkd3d_va_map_insert(&device->memory_allocator.va_map, &ib1);

    memset(&vb1, 0, sizeof(vb1));
    vb1.vk_buffer = (VkBuffer)(uintptr_t)0xc301u;
    vb1.va = 0x98000000ull;
    vb1.size = 4096;
    vkd3d_va_map_insert(&device->memory_allocator.va_map, &vb1);

    memset(&fake_rt_fmt, 0, sizeof(fake_rt_fmt));
    fake_rt_fmt.vk_format = VK_FORMAT_R8G8B8A8_UNORM;
    fake_rt_fmt.vk_aspect_mask = VK_IMAGE_ASPECT_COLOR_BIT;
    memset(&fake_rt_res, 0, sizeof(fake_rt_res));
    fake_rt_res.desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    fake_rt_res.desc.Width = 800;
    fake_rt_res.desc.Height = 600;
    fake_rt_res.desc.DepthOrArraySize = 1;
    fake_rt_res.desc.MipLevels = 1;
    fake_rt_res.desc.SampleDesc.Count = 1;
    fake_rt_res.format = &fake_rt_fmt;
    fake_rt_res.res.vk_image = (VkImage)(uintptr_t)0xc701u;
    memset(&fake_rt_view, 0, sizeof(fake_rt_view));
    fake_rt_view.resource = &fake_rt_res;
    fake_rt_view.format = &fake_rt_fmt;
    fake_rt_view.width = 800;
    fake_rt_view.height = 600;
    fake_rt_view.layer_count = 1;
    fake_rt_view.sample_count = 1;
    fake_rt_view.view = (struct vkd3d_view *)calloc(1, sizeof(*fake_rt_view.view));
    CHECK(fake_rt_view.view != NULL, "1L alloc fake_rt_view.view");
    if (!fake_rt_view.view)
        goto out_1l;
    fake_rt_view.view->vk_image_view = (VkImageView)(uintptr_t)0xc801u;
    fake_rt_view.view->format = &fake_rt_fmt;
    fake_rt_view.view->info.texture.layer_count = 1;
    rtv_h.ptr = (SIZE_T)&fake_rt_view;

    /* Prime graphics render pass + 1x MSAA RTV + IB + steady state. */
    ID3D12GraphicsCommandList10_OMSetRenderTargets(iface, 1, &rtv_h, FALSE, NULL);
    ID3D12GraphicsCommandList10_SetPipelineState(iface, &pso_dyn.ID3D12PipelineState_iface);
    ID3D12GraphicsCommandList10_SetGraphicsRootSignature(iface, &rs_gfx->ID3D12RootSignature_iface);
    ID3D12GraphicsCommandList10_IASetPrimitiveTopology(iface, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    ID3D12GraphicsCommandList10_RSSetViewports(iface, 1, &vp1);
    ID3D12GraphicsCommandList10_RSSetScissorRects(iface, 1, &sc1);
    ibv.BufferLocation = ib1.va;
    ibv.SizeInBytes = 256;
    ibv.Format = DXGI_FORMAT_R16_UINT;
    ID3D12GraphicsCommandList10_IASetIndexBuffer(iface, &ibv);
    vbv.BufferLocation = vb1.va;
    vbv.SizeInBytes = 256;
    vbv.StrideInBytes = 16;
    ID3D12GraphicsCommandList10_IASetVertexBuffers(iface, 0, 1, &vbv);
    ID3D12GraphicsCommandList10_DrawIndexedInstanced(iface, 3, 1, 0, 0, 0);
    CHECK(list->fast_draw_blockers == 0 && list->dynamic_state.dirty_flags == 0 &&
            list->dynamic_state.rasterization_samples == VK_SAMPLE_COUNT_1_BIT,
            "1L prime draw must reach clean fast-draw state (blk=%#x dyn=%#x samples=%u)",
            list->fast_draw_blockers, list->dynamic_state.dirty_flags,
            (unsigned int)list->dynamic_state.rasterization_samples);

    /* 1. Dynamic state churn (viewport + scissor + blend factor + stencil ref + stencil write mask)
     *    explicitly proven to execute inside try_fast_draw_churn (not slow-path fallback). */
    mock_reset_counters();
    ID3D12GraphicsCommandList10_RSSetViewports(iface, 1, &vp2);
    ID3D12GraphicsCommandList10_RSSetScissorRects(iface, 1, &sc2);
    ID3D12GraphicsCommandList10_OMSetBlendFactor(iface, blend1);
    ID3D12GraphicsCommandList10_OMSetStencilRef(iface, 0x5au);
    list->dynamic_state.dirty_flags |= VKD3D_DYNAMIC_STATE_STENCIL_WRITE_MASK;
    CHECK(d3d12_command_list_debug_try_fast_draw_churn(list, VKD3D_PIPELINE_TYPE_GRAPHICS, false),
            "1L graphics dynamic-state churn must succeed directly inside try_fast_draw_churn");
    CHECK(g_mock.begin_rendering_calls == 0 && g_mock.bind_pipeline_calls == 0 &&
            g_mock.set_viewport_calls == 1 && g_mock.set_scissor_calls == 1 &&
            g_mock.set_blend_constants_calls == 1 &&
            g_mock.last_blend_constants[0] == 0.25f && g_mock.last_blend_constants[3] == 1.0f &&
            g_mock.set_stencil_ref_calls == 1 &&
            g_mock.last_stencil_ref_face_mask == VK_STENCIL_FACE_FRONT_AND_BACK &&
            g_mock.set_stencil_write_mask_calls == 1 &&
            g_mock.last_stencil_write_mask_face_mask == VK_STENCIL_FACE_FRONT_AND_BACK &&
            list->dynamic_state.dirty_flags == 0 && list->fast_draw_blockers == 0,
            "1L graphics dynamic-state churn failed (vp=%u sc=%u bc=%u sr=%u swm=%u rp=%u blk=%#x)",
            g_mock.set_viewport_calls, g_mock.set_scissor_calls,
            g_mock.set_blend_constants_calls, g_mock.set_stencil_ref_calls,
            g_mock.set_stencil_write_mask_calls, g_mock.begin_rendering_calls, list->fast_draw_blockers);
    ID3D12GraphicsCommandList10_DrawInstanced(iface, 6, 1, 0, 0);
    CHECK(g_mock.draw_calls == 1, "1L post-churn DrawInstanced missing");

    /* 2. Dynamic topology switch (strip_cut DISABLED): keeps current_pipeline valid,
     *    dirties ONLY TOPOLOGY (not PRIMITIVE_RESTART or PATCH_CONTROL_POINTS). */
    mock_reset_counters();
    ID3D12GraphicsCommandList10_IASetPrimitiveTopology(iface, D3D_PRIMITIVE_TOPOLOGY_LINELIST);
    CHECK(list->current_pipeline == pso_dyn.graphics.pipeline &&
            (list->fast_draw_blockers & VKD3D_FAST_DRAW_BLOCK_PIPELINE) == 0 &&
            list->dynamic_state.dirty_flags == VKD3D_DYNAMIC_STATE_TOPOLOGY,
            "dynamic topology switch must keep pipeline valid and dirty only TOPOLOGY (pipe=0x%llx blk=%#x dyn=%#x)",
            (unsigned long long)(uintptr_t)list->current_pipeline,
            list->fast_draw_blockers, list->dynamic_state.dirty_flags);
    ID3D12GraphicsCommandList10_DrawInstanced(iface, 4, 1, 0, 0);
    CHECK(g_mock.draw_calls == 1 && g_mock.bind_pipeline_calls == 0 &&
            g_mock.set_topology_calls == 1 && g_mock.last_topology == VK_PRIMITIVE_TOPOLOGY_LINE_LIST &&
            g_mock.set_prim_restart_calls == 0 && list->dynamic_state.dirty_flags == 0,
            "dynamic topology draw failed (draw=%u pipe=%u topo=%u last=%u pr=%u)",
            g_mock.draw_calls, g_mock.bind_pipeline_calls,
            g_mock.set_topology_calls, (unsigned int)g_mock.last_topology, g_mock.set_prim_restart_calls);

    /* 2b. With strip cut enabled, switching to/from strip topology dirties PRIMITIVE_RESTART,
     *     while list->list (neither supports restart) dirties only TOPOLOGY. */
    pso_dyn.graphics.index_buffer_strip_cut_value = D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_0xFFFF;
    list->dynamic_state.index_buffer_strip_cut_value = D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_0xFFFF;
    mock_reset_counters();
    ID3D12GraphicsCommandList10_IASetPrimitiveTopology(iface, D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
    CHECK(list->current_pipeline == pso_dyn.graphics.pipeline &&
            list->dynamic_state.dirty_flags == (VKD3D_DYNAMIC_STATE_TOPOLOGY | VKD3D_DYNAMIC_STATE_PRIMITIVE_RESTART),
            "strip-cut switch to TRIANGLESTRIP must dirty TOPOLOGY|PRIMITIVE_RESTART (dyn=%#x)",
            list->dynamic_state.dirty_flags);
    ID3D12GraphicsCommandList10_DrawInstanced(iface, 4, 1, 0, 0);
    CHECK(g_mock.set_topology_calls == 1 && g_mock.set_prim_restart_calls == 1 && g_mock.bind_pipeline_calls == 0,
            "strip-cut TRIANGLESTRIP draw failed (topo=%u pr=%u pipe=%u)",
            g_mock.set_topology_calls, g_mock.set_prim_restart_calls, g_mock.bind_pipeline_calls);

    mock_reset_counters();
    ID3D12GraphicsCommandList10_IASetPrimitiveTopology(iface, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    CHECK(list->dynamic_state.dirty_flags == (VKD3D_DYNAMIC_STATE_TOPOLOGY | VKD3D_DYNAMIC_STATE_PRIMITIVE_RESTART),
            "strip-cut switch off TRIANGLESTRIP must dirty PRIMITIVE_RESTART (dyn=%#x)",
            list->dynamic_state.dirty_flags);
    ID3D12GraphicsCommandList10_DrawInstanced(iface, 3, 1, 0, 0);
    CHECK(g_mock.set_topology_calls == 1 && g_mock.set_prim_restart_calls == 1,
            "strip-cut off draw failed (topo=%u pr=%u)", g_mock.set_topology_calls, g_mock.set_prim_restart_calls);

    mock_reset_counters();
    ID3D12GraphicsCommandList10_IASetPrimitiveTopology(iface, D3D_PRIMITIVE_TOPOLOGY_LINELIST);
    CHECK(list->dynamic_state.dirty_flags == VKD3D_DYNAMIC_STATE_TOPOLOGY,
            "non-strip to non-strip must not dirty PRIMITIVE_RESTART (dyn=%#x)", list->dynamic_state.dirty_flags);
    ID3D12GraphicsCommandList10_DrawInstanced(iface, 2, 1, 0, 0);
    CHECK(g_mock.set_topology_calls == 1 && g_mock.set_prim_restart_calls == 0,
            "non-strip to non-strip draw must not emit primitive restart (topo=%u pr=%u)",
            g_mock.set_topology_calls, g_mock.set_prim_restart_calls);
    pso_dyn.graphics.index_buffer_strip_cut_value = D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED;
    list->dynamic_state.index_buffer_strip_cut_value = D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED;

    /* 2c. Switching to/from PATCH_LIST MUST invalidate current_pipeline and latch PATCH_TOPO. */
    ID3D12GraphicsCommandList10_IASetPrimitiveTopology(iface, D3D_PRIMITIVE_TOPOLOGY_3_CONTROL_POINT_PATCHLIST);
    CHECK(list->current_pipeline == VK_NULL_HANDLE &&
            (list->fast_draw_blockers & (VKD3D_FAST_DRAW_BLOCK_PIPELINE | VKD3D_FAST_DRAW_BLOCK_PATCH_TOPO)) ==
                    (VKD3D_FAST_DRAW_BLOCK_PIPELINE | VKD3D_FAST_DRAW_BLOCK_PATCH_TOPO) &&
            (list->dynamic_state.dirty_flags & VKD3D_DYNAMIC_STATE_PATCH_CONTROL_POINTS) != 0,
            "PATCH_LIST switch must invalidate pipeline and latch PATCH_TOPO/PATCH_CONTROL_POINTS (blk=%#x dyn=%#x)",
            list->fast_draw_blockers, list->dynamic_state.dirty_flags);
    ID3D12GraphicsCommandList10_IASetPrimitiveTopology(iface, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    CHECK(list->current_pipeline == VK_NULL_HANDLE,
            "switching off PATCH_LIST must leave pipeline invalidated");
    ID3D12GraphicsCommandList10_DrawInstanced(iface, 3, 1, 0, 0);
    CHECK(list->fast_draw_blockers == 0 && list->current_pipeline == pso_dyn.graphics.pipeline,
            "post-PATCH recovery draw must restore clean fast-draw state (blk=%#x)", list->fast_draw_blockers);

    /* 3. Switching to PSO that newly enables VERTEX_BUFFER_STRIDE succeeds inside try_fast_draw_churn
     *    and rebinds VBO inline; switching to PSO adding disallowed RASTERIZATION_SAMPLES MUST bail out. */
    mock_reset_counters();
    ID3D12GraphicsCommandList10_SetPipelineState(iface, &pso_dyn_vb.ID3D12PipelineState_iface);
    CHECK(d3d12_command_list_debug_try_fast_draw_churn(list, VKD3D_PIPELINE_TYPE_GRAPHICS, false),
            "PSO adding VERTEX_BUFFER_STRIDE must succeed directly inside try_fast_draw_churn");
    CHECK(g_mock.bind_pipeline_calls == 1 &&
            g_mock.bind_vb2_calls == 1 && g_mock.last_bound_vb == vb1.vk_buffer &&
            list->dynamic_state.active_flags == pso_dyn_vb.graphics.pipeline_dynamic_states &&
            list->fast_draw_blockers == 0 && list->dynamic_state.dirty_flags == 0,
            "PSO adding VERTEX_BUFFER_STRIDE must rebind VBO inline (pipe=%u vb2=%u blk=%#x)",
            g_mock.bind_pipeline_calls, g_mock.bind_vb2_calls, list->fast_draw_blockers);
    ID3D12GraphicsCommandList10_DrawInstanced(iface, 3, 1, 0, 0);
    CHECK(g_mock.draw_calls == 1, "post-pso_dyn_vb DrawInstanced missing");

    mock_reset_counters();
    ID3D12GraphicsCommandList10_SetPipelineState(iface, &pso_disallowed_dyn.ID3D12PipelineState_iface);
    CHECK(!d3d12_command_list_debug_try_fast_draw_churn(list, VKD3D_PIPELINE_TYPE_GRAPHICS, false),
            "PSO adding disallowed RASTERIZATION_SAMPLES must bail out of try_fast_draw_churn");
    CHECK(g_mock.bind_pipeline_calls == 0 && g_mock.set_rasterization_samples_calls == 0,
            "disallowed dynamic-state bailout must emit zero Vulkan commands before returning false");
    ID3D12GraphicsCommandList10_DrawInstanced(iface, 3, 1, 0, 0);
    CHECK(g_mock.bind_pipeline_calls == 1 && g_mock.set_rasterization_samples_calls == 1 &&
            g_mock.draw_calls == 1 && list->fast_draw_blockers == 0,
            "disallowed dynamic-state slow fallback failed (pipe=%u rs=%u draw=%u blk=%#x)",
            g_mock.bind_pipeline_calls, g_mock.set_rasterization_samples_calls,
            g_mock.draw_calls, list->fast_draw_blockers);

    /* 3b. Static-topology PSO (no VKD3D_DYNAMIC_STATE_TOPOLOGY) MUST still invalidate pipeline on topology change. */
    ID3D12GraphicsCommandList10_SetPipelineState(iface, &pso_static_topo.ID3D12PipelineState_iface);
    ID3D12GraphicsCommandList10_DrawInstanced(iface, 3, 1, 0, 0);
    CHECK(list->current_pipeline == pso_static_topo.graphics.pipeline &&
            (list->dynamic_state.active_flags & VKD3D_DYNAMIC_STATE_TOPOLOGY) == 0,
            "static-topology PSO prime failed (flags=%#x)", list->dynamic_state.active_flags);
    ID3D12GraphicsCommandList10_IASetPrimitiveTopology(iface, D3D_PRIMITIVE_TOPOLOGY_LINELIST);
    CHECK(list->current_pipeline == VK_NULL_HANDLE &&
            (list->fast_draw_blockers & VKD3D_FAST_DRAW_BLOCK_PIPELINE) != 0,
            "static-topology PSO must invalidate current_pipeline on topology change");
    ID3D12GraphicsCommandList10_IASetPrimitiveTopology(iface, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

    /* 4. MESH_GRAPHICS dynamic-state churn + mesh PSO switch adding STENCIL_REFERENCE. */
    ID3D12GraphicsCommandList10_SetPipelineState(iface, &mesh1.ID3D12PipelineState_iface);
    ID3D12GraphicsCommandList10_DispatchMesh(iface, 2, 1, 1);
    CHECK(list->active_pipeline_type == VKD3D_PIPELINE_TYPE_MESH_GRAPHICS &&
            list->fast_draw_blockers == 0 && list->dynamic_state.dirty_flags == 0,
            "1L mesh1 prime failed (type=%u blk=%#x dyn=%#x)",
            list->active_pipeline_type, list->fast_draw_blockers, list->dynamic_state.dirty_flags);

    mock_reset_counters();
    ID3D12GraphicsCommandList10_RSSetViewports(iface, 1, &vp1);
    ID3D12GraphicsCommandList10_RSSetScissorRects(iface, 1, &sc1);
    ID3D12GraphicsCommandList10_OMSetBlendFactor(iface, blend2);
    ID3D12GraphicsCommandList10_SetPipelineState(iface, &mesh2.ID3D12PipelineState_iface);
    CHECK(d3d12_command_list_debug_try_fast_draw_churn(list, VKD3D_PIPELINE_TYPE_MESH_GRAPHICS, false),
            "1L MESH_GRAPHICS dynamic-state + PSO churn must succeed directly inside try_fast_draw_churn");
    CHECK(g_mock.begin_rendering_calls == 0 &&
            g_mock.bind_pipeline_calls == 1 && g_mock.last_bound_pipeline == mesh2.graphics.pipeline &&
            g_mock.set_viewport_calls == 1 && g_mock.set_scissor_calls == 1 &&
            g_mock.set_blend_constants_calls == 1 && g_mock.last_blend_constants[0] == 1.0f &&
            g_mock.set_stencil_ref_calls == 1 &&
            g_mock.last_stencil_ref_face_mask == VK_STENCIL_FACE_FRONT_AND_BACK &&
            list->dynamic_state.active_flags == mesh2.graphics.pipeline_dynamic_states &&
            list->fast_draw_blockers == 0 && list->dynamic_state.dirty_flags == 0,
            "1L MESH_GRAPHICS dynamic-state + PSO churn failed (pipe=%u vp=%u sc=%u bc=%u sr=%u)",
            g_mock.bind_pipeline_calls, g_mock.set_viewport_calls,
            g_mock.set_scissor_calls, g_mock.set_blend_constants_calls, g_mock.set_stencil_ref_calls);
    ID3D12GraphicsCommandList10_DispatchMesh(iface, 5, 2, 1);
    CHECK(g_mock.draw_mesh_calls == 1, "1L post-churn DispatchMesh missing");

    /* 5. Steady-state Dispatch fast path, compute PSO churn, forced-barrier bailout, and limit guard. */
    mock_reset_counters();
    ID3D12GraphicsCommandList10_SetPipelineState(iface, &comp1.ID3D12PipelineState_iface);
    ID3D12GraphicsCommandList10_SetComputeRootSignature(iface, &rs_comp->ID3D12RootSignature_iface);
    ID3D12GraphicsCommandList10_SetComputeRoot32BitConstant(iface, 0, 0x11223344u, 0);
    ID3D12GraphicsCommandList10_Dispatch(iface, 1, 1, 1);
    CHECK(g_mock.end_rendering_calls == 1 && g_mock.bind_pipeline_calls == 1 &&
            g_mock.dispatch_calls == 1 && g_mock.push_data_calls == 1 &&
            list->current_pipeline == comp1.compute.vk_pipeline,
            "initial Dispatch after RP must end RP and bind comp1 (end=%u pipe=%u disp=%u)",
            g_mock.end_rendering_calls, g_mock.bind_pipeline_calls, g_mock.dispatch_calls);

    /* Steady-state Dispatch fast path proven directly inside try_fast_dispatch. */
    mock_reset_counters();
    ID3D12GraphicsCommandList10_SetComputeRoot32BitConstant(iface, 0, 0x55667788u, 1);
    CHECK(d3d12_command_list_debug_try_fast_dispatch(list, 4, 2, 1),
            "steady-state Dispatch must succeed directly inside try_fast_dispatch");
    CHECK(g_mock.dispatch_calls == 1 && g_mock.bind_pipeline_calls == 0 &&
            g_mock.end_rendering_calls == 0 && g_mock.push_data_calls == 1 &&
            g_mock.pushes[0].offset == 4 && g_mock.pushes[0].size == 4 &&
            read_u32(g_mock.gpu_push_data, 4) == 0x55667788u &&
            g_mock.last_dispatch_xyz[0] == 4 && g_mock.last_dispatch_xyz[1] == 2 &&
            g_mock.last_dispatch_xyz[2] == 1,
            "steady-state fast Dispatch failed (disp=%u pipe=%u push=%u xyz=%u,%u,%u)",
            g_mock.dispatch_calls, g_mock.bind_pipeline_calls, g_mock.push_data_calls,
            g_mock.last_dispatch_xyz[0], g_mock.last_dispatch_xyz[1], g_mock.last_dispatch_xyz[2]);

    /* Compute PSO switch inline in try_fast_dispatch. */
    mock_reset_counters();
    ID3D12GraphicsCommandList10_SetPipelineState(iface, &comp2.ID3D12PipelineState_iface);
    CHECK(d3d12_command_list_debug_try_fast_dispatch(list, 8, 1, 1),
            "compute PSO switch must succeed directly inside try_fast_dispatch");
    CHECK(g_mock.dispatch_calls == 1 && g_mock.bind_pipeline_calls == 1 &&
            g_mock.last_bound_pipeline == comp2.compute.vk_pipeline &&
            g_mock.pipeline_barrier2_calls == 0 &&
            list->current_pipeline == comp2.compute.vk_pipeline,
            "fast Dispatch compute PSO switch failed (disp=%u pipe=%u bar=%u)",
            g_mock.dispatch_calls, g_mock.bind_pipeline_calls, g_mock.pipeline_barrier2_calls);

    /* Compute PSO with forced post-dispatch barrier MUST bail out of try_fast_dispatch and emit barrier via slow path. */
    mock_reset_counters();
    ID3D12GraphicsCommandList10_SetPipelineState(iface, &comp_barrier.ID3D12PipelineState_iface);
    CHECK(!d3d12_command_list_debug_try_fast_dispatch(list, 2, 1, 1),
            "forced-barrier compute PSO must bail out of try_fast_dispatch");
    ID3D12GraphicsCommandList10_Dispatch(iface, 2, 1, 1);
    CHECK(g_mock.dispatch_calls == 1 && g_mock.bind_pipeline_calls == 1 &&
            g_mock.pipeline_barrier2_calls == 1,
            "forced-barrier compute PSO must bail to slow path and emit barrier (disp=%u pipe=%u bar=%u)",
            g_mock.dispatch_calls, g_mock.bind_pipeline_calls, g_mock.pipeline_barrier2_calls);

    /* Workgroup count exceeding device limits MUST bail out of try_fast_dispatch and be skipped by slow path. */
    mock_reset_counters();
    ID3D12GraphicsCommandList10_SetPipelineState(iface, &comp1.ID3D12PipelineState_iface);
    CHECK(!d3d12_command_list_debug_try_fast_dispatch(list, 1, 70000, 1),
            "over-limit Dispatch must bail out of try_fast_dispatch");
    ID3D12GraphicsCommandList10_Dispatch(iface, 1, 70000, 1);
    CHECK(g_mock.dispatch_calls == 0,
            "over-limit Dispatch must be skipped by slow path (disp=%u)", g_mock.dispatch_calls);

    /* 5b. Fresh command list (!block_resume): first-action Dispatch MUST bail out of try_fast_dispatch
     *     so HW conditional rendering (SetPredication) begins and block_resume is latched true. */
    hr = ID3D12GraphicsCommandList10_Close(iface);
    CHECK(SUCCEEDED(hr), "1L Close before fresh-list Dispatch failed: %#x", (unsigned int)hr);
    hr = ID3D12GraphicsCommandList10_Reset(iface, &alloc->ID3D12CommandAllocator_iface, NULL);
    CHECK(SUCCEEDED(hr), "1L Reset for fresh-list Dispatch failed: %#x", (unsigned int)hr);
    CHECK(!list->cmd.suspend_resume.block_resume, "fresh Reset list must have block_resume == false");

    device->device_info.conditional_rendering_features.conditionalRendering = VK_TRUE;
    ID3D12GraphicsCommandList10_SetPipelineState(iface, &comp1.ID3D12PipelineState_iface);
    ID3D12GraphicsCommandList10_SetComputeRootSignature(iface, &rs_comp->ID3D12RootSignature_iface);
    list->predication.enabled_on_command_buffer = true;
    list->predication.vk_buffer = (VkBuffer)(uintptr_t)0xc901u;
    list->predication.vk_buffer_offset = 0;

    mock_reset_counters();
    CHECK(!d3d12_command_list_debug_try_fast_dispatch(list, 1, 1, 1),
            "first-action Dispatch with !block_resume must bail out of try_fast_dispatch");
    ID3D12GraphicsCommandList10_Dispatch(iface, 1, 1, 1);
    CHECK(list->cmd.suspend_resume.block_resume && g_mock.begin_cond_render_calls == 1 &&
            g_mock.dispatch_calls == 1,
            "first-action Dispatch must start HW conditional rendering and latch block_resume (br=%d cr=%u disp=%u)",
            list->cmd.suspend_resume.block_resume, g_mock.begin_cond_render_calls, g_mock.dispatch_calls);

    /* Subsequent Dispatch on same list now hits try_fast_dispatch cleanly. */
    mock_reset_counters();
    CHECK(d3d12_command_list_debug_try_fast_dispatch(list, 3, 1, 1),
            "post-block_resume Dispatch must succeed inside try_fast_dispatch");
    CHECK(g_mock.dispatch_calls == 1 && g_mock.begin_cond_render_calls == 0,
            "post-block_resume fast Dispatch failed (disp=%u cr=%u)",
            g_mock.dispatch_calls, g_mock.begin_cond_render_calls);

    /* 5c. Dispatch while inside explicit BeginRenderPass (is_inside_render_pass == true)
     *     MUST bail out of try_fast_dispatch and invalidate the command list via slow path. */
    list->is_inside_render_pass = true;
    mock_reset_counters();
    CHECK(!d3d12_command_list_debug_try_fast_dispatch(list, 1, 1, 1),
            "Dispatch inside explicit BeginRenderPass must bail out of try_fast_dispatch");
    ID3D12GraphicsCommandList10_Dispatch(iface, 1, 1, 1);
    CHECK(!list->is_valid, "Dispatch inside BeginRenderPass must mark command list invalid");
    list->is_inside_render_pass = false;
    list->is_valid = true;

    hr = ID3D12GraphicsCommandList10_Close(iface);
    CHECK(SUCCEEDED(hr), "1L Close failed: %#x", (unsigned int)hr);

    free(fake_rt_view.view);
out_1l:
    ID3D12GraphicsCommandList10_Release(iface);
    ID3D12CommandAllocator_Release(&alloc->ID3D12CommandAllocator_iface);
    rs_test_release_root_signature(rs_gfx);
    rs_test_release_root_signature(rs_comp);
    destroy_test_device(device);
}

static void test_fast_path_1m_stencil_root_va_and_vb_cache(void)
{
    struct d3d12_device *device = create_test_device(RS_TEST_DESCRIPTOR_HEAP);
    struct d3d12_command_allocator *alloc = NULL;
    struct d3d12_command_list *list = NULL;
    ID3D12GraphicsCommandList10 *iface = NULL;
    struct d3d12_root_signature *rs_gfx = NULL;
    D3D12_ROOT_PARAMETER1 params[3];
    D3D12_VERSIONED_ROOT_SIGNATURE_DESC rs_desc;
    struct d3d12_pipeline_state pso_stencil;
    struct vkd3d_unique_resource vbs[4];
    D3D12_VERTEX_BUFFER_VIEW vbvs[4];
    struct vkd3d_format fake_rt_fmt;
    struct d3d12_resource fake_rt_res;
    struct d3d12_rtv_desc fake_rt_view;
    D3D12_CPU_DESCRIPTOR_HANDLE rtv_h;
    D3D12_VIEWPORT vp1 = { 0.0f, 0.0f, 800.0f, 600.0f, 0.0f, 1.0f };
    D3D12_RECT sc1 = { 0, 0, 800, 600 };
    uint32_t const_byte_off;
    HRESULT hr;
    unsigned int i;

    memset(params, 0, sizeof(params));
    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    params[0].Constants.ShaderRegister = 0;
    params[0].Constants.Num32BitValues = 4;
    params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
    params[1].Descriptor.ShaderRegister = 1;
    params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
    params[2].Descriptor.ShaderRegister = 2;
    params[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    memset(&rs_desc, 0, sizeof(rs_desc));
    rs_desc.Version = D3D_ROOT_SIGNATURE_VERSION_1_1;
    rs_desc.Desc_1_1.NumParameters = ARRAY_SIZE(params);
    rs_desc.Desc_1_1.pParameters = params;

    hr = rs_test_create_root_signature(device, &rs_desc.Desc_1_1, &rs_gfx);
    CHECK(SUCCEEDED(hr) && rs_gfx != NULL, "1M rs_gfx create failed: %#x", (unsigned int)hr);
    if (!rs_gfx)
    {
        destroy_test_device(device);
        return;
    }

    CHECK(rs_gfx->pure_heap_push && !rs_gfx->has_hoist_desc && rs_gfx->param_dword_offset[0] != 0xffu,
            "1M raw-VA/constant root signature must mark pure_heap_push=1, has_hoist_desc=0 (off0=%u)",
            rs_gfx->param_dword_offset[0]);
    const_byte_off = ((uint32_t)rs_gfx->param_dword_offset[0] + 2u) * sizeof(uint32_t);

    list = create_test_list(device, &alloc);
    iface = &list->ID3D12GraphicsCommandList_iface;

    init_graphics_pso(&pso_stencil, device, (VkPipeline)(uintptr_t)0xd01u);
    pso_stencil.graphics.pipeline_dynamic_states =
            VKD3D_DYNAMIC_STATE_VIEWPORT | VKD3D_DYNAMIC_STATE_SCISSOR |
            VKD3D_DYNAMIC_STATE_STENCIL_REFERENCE | VKD3D_DYNAMIC_STATE_STENCIL_WRITE_MASK;

    for (i = 0; i < 4; ++i)
    {
        memset(&vbs[i], 0, sizeof(vbs[i]));
        vbs[i].vk_buffer = (VkBuffer)(uintptr_t)(0xd300u + i);
        vbs[i].va = 0x99000000ull + (uint64_t)i * 0x10000ull;
        vbs[i].size = 4096;
        vkd3d_va_map_insert(&device->memory_allocator.va_map, &vbs[i]);
        vbvs[i].BufferLocation = vbs[i].va;
        vbvs[i].SizeInBytes = 256;
        vbvs[i].StrideInBytes = 16;
    }

    memset(&fake_rt_fmt, 0, sizeof(fake_rt_fmt));
    fake_rt_fmt.vk_format = VK_FORMAT_R8G8B8A8_UNORM;
    fake_rt_fmt.vk_aspect_mask = VK_IMAGE_ASPECT_COLOR_BIT;
    memset(&fake_rt_res, 0, sizeof(fake_rt_res));
    fake_rt_res.desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    fake_rt_res.desc.Width = 640;
    fake_rt_res.desc.Height = 360;
    fake_rt_res.desc.DepthOrArraySize = 1;
    fake_rt_res.desc.MipLevels = 1;
    fake_rt_res.desc.SampleDesc.Count = 1;
    fake_rt_res.format = &fake_rt_fmt;
    fake_rt_res.res.vk_image = (VkImage)(uintptr_t)0xd701u;
    memset(&fake_rt_view, 0, sizeof(fake_rt_view));
    fake_rt_view.resource = &fake_rt_res;
    fake_rt_view.format = &fake_rt_fmt;
    fake_rt_view.width = 640;
    fake_rt_view.height = 360;
    fake_rt_view.layer_count = 1;
    fake_rt_view.sample_count = 1;
    fake_rt_view.view = (struct vkd3d_view *)calloc(1, sizeof(*fake_rt_view.view));
    CHECK(fake_rt_view.view != NULL, "1M alloc fake_rt_view.view");
    if (!fake_rt_view.view)
        goto out_1m;
    fake_rt_view.view->vk_image_view = (VkImageView)(uintptr_t)0xd801u;
    fake_rt_view.view->format = &fake_rt_fmt;
    fake_rt_view.view->info.texture.layer_count = 1;
    rtv_h.ptr = (SIZE_T)&fake_rt_view;

    ID3D12GraphicsCommandList10_OMSetRenderTargets(iface, 1, &rtv_h, FALSE, NULL);
    ID3D12GraphicsCommandList10_SetPipelineState(iface, &pso_stencil.ID3D12PipelineState_iface);
    ID3D12GraphicsCommandList10_SetGraphicsRootSignature(iface, &rs_gfx->ID3D12RootSignature_iface);
    ID3D12GraphicsCommandList10_IASetPrimitiveTopology(iface, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    ID3D12GraphicsCommandList10_RSSetViewports(iface, 1, &vp1);
    ID3D12GraphicsCommandList10_RSSetScissorRects(iface, 1, &sc1);
    ID3D12GraphicsCommandList10_IASetVertexBuffers(iface, 0, 4, vbvs);
    ID3D12GraphicsCommandList10_DrawInstanced(iface, 3, 1, 0, 0);
    CHECK((list->fast_draw_blockers & ~VKD3D_FAST_DRAW_BLOCK_INDEX_BUFFER) == 0 &&
            list->dynamic_state.dirty_flags == 0,
            "1M prime draw must reach steady fast-draw state (blk=%#x dyn=%#x)",
            list->fast_draw_blockers, list->dynamic_state.dirty_flags);

    /* 1. Split front != back stencil reference & write mask MUST emit 2 Vulkan calls each. */
    mock_reset_counters();
    list->dynamic_state.dsv_plane_write_enable |= (1u << 1);
    list->dynamic_state.stencil_front.reference = 0x11u;
    list->dynamic_state.stencil_back.reference = 0x22u;
    list->dynamic_state.stencil_front.write_mask = 0x0fu;
    list->dynamic_state.stencil_back.write_mask = 0xf0u;
    list->dynamic_state.dirty_flags |= VKD3D_DYNAMIC_STATE_STENCIL_REFERENCE |
            VKD3D_DYNAMIC_STATE_STENCIL_WRITE_MASK;
    CHECK(d3d12_command_list_debug_try_fast_draw_churn(list, VKD3D_PIPELINE_TYPE_GRAPHICS, false),
            "1M split stencil churn must succeed inside try_fast_draw_churn");
    CHECK(g_mock.set_stencil_ref_calls == 2 && g_mock.set_stencil_write_mask_calls == 2 &&
            g_mock.last_stencil_ref_face_mask == VK_STENCIL_FACE_BACK_BIT &&
            g_mock.last_stencil_write_mask_face_mask == VK_STENCIL_FACE_BACK_BIT,
            "1M split front!=back stencil must emit 2 calls each (sr=%u/%#x swm=%u/%#x)",
            g_mock.set_stencil_ref_calls, g_mock.last_stencil_ref_face_mask,
            g_mock.set_stencil_write_mask_calls, g_mock.last_stencil_write_mask_face_mask);

    /* 2. 1-dword SetGraphicsRoot32BitConstant fast path: writes exact offset and skips unchanged writes. */
    mock_reset_counters();
    ID3D12GraphicsCommandList10_SetGraphicsRoot32BitConstant(iface, 0, 0xdeadbeefu, 2);
    ID3D12GraphicsCommandList10_DrawInstanced(iface, 3, 1, 0, 0);
    CHECK(g_mock.push_data_calls == 1 && g_mock.pushes[0].offset == const_byte_off && g_mock.pushes[0].size == 4 &&
            read_u32(g_mock.gpu_push_data, const_byte_off) == 0xdeadbeefu,
            "1M 1-dword graphics root constant push failed (calls=%u off=%u want=%u sz=%u val=%#x)",
            g_mock.push_data_calls, g_mock.pushes[0].offset, const_byte_off, g_mock.pushes[0].size,
            read_u32(g_mock.gpu_push_data, const_byte_off));

    mock_reset_counters();
    ID3D12GraphicsCommandList10_SetGraphicsRoot32BitConstant(iface, 0, 0xdeadbeefu, 2);
    ID3D12GraphicsCommandList10_DrawInstanced(iface, 3, 1, 0, 0);
    CHECK(g_mock.push_data_calls == 0 && read_u32(g_mock.gpu_push_data, const_byte_off) == 0xdeadbeefu,
            "1M unchanged 1-dword graphics root constant must not push (calls=%u)",
            g_mock.push_data_calls);

    /* 3. Raw-VA root descriptor fast path: latches root_descriptor_raw_va_valid_mask and skips identical VA. */
    mock_reset_counters();
    ID3D12GraphicsCommandList10_SetGraphicsRootConstantBufferView(iface, 1, vbs[0].va);
    CHECK(vkd3d_root_parameter_mask_test(&list->graphics_bindings.root_descriptor_raw_va_valid_mask, 1),
            "1M raw-VA CBV bind must set root_descriptor_raw_va_valid_mask bit");
    ID3D12GraphicsCommandList10_DrawInstanced(iface, 3, 1, 0, 0);
    CHECK(g_mock.push_data_calls == 1, "1M initial raw-VA CBV must push once (calls=%u)", g_mock.push_data_calls);

    mock_reset_counters();
    ID3D12GraphicsCommandList10_SetGraphicsRootConstantBufferView(iface, 1, vbs[0].va);
    ID3D12GraphicsCommandList10_DrawInstanced(iface, 3, 1, 0, 0);
    CHECK(g_mock.push_data_calls == 0, "1M repeated identical raw-VA CBV must skip push (calls=%u)", g_mock.push_data_calls);

    /* 4. 4-slot vb_va_cache hit across all 4 slots (churn offsets within all 4 cached VBs). */
    for (i = 0; i < 4; ++i)
        vbvs[i].BufferLocation = vbs[i].va + 16u;
    mock_reset_counters();
    ID3D12GraphicsCommandList10_IASetVertexBuffers(iface, 0, 4, vbvs);
    CHECK(list->vb_va_cache[0].vk_buffer != VK_NULL_HANDLE &&
            list->vb_va_cache[1].vk_buffer != VK_NULL_HANDLE &&
            list->vb_va_cache[2].vk_buffer != VK_NULL_HANDLE &&
            list->vb_va_cache[3].vk_buffer != VK_NULL_HANDLE,
            "1M 4-slot vb_va_cache must retain all 4 VBs");

    hr = ID3D12GraphicsCommandList10_Close(iface);
    CHECK(SUCCEEDED(hr), "1M Close failed: %#x", (unsigned int)hr);
    hr = ID3D12GraphicsCommandList10_Reset(iface, &alloc->ID3D12CommandAllocator_iface, NULL);
    CHECK(SUCCEEDED(hr), "1M Reset failed: %#x", (unsigned int)hr);
    CHECK(vkd3d_root_parameter_mask_is_empty(&list->graphics_bindings.root_descriptor_raw_va_valid_mask),
            "1M Reset must clear root_descriptor_raw_va_valid_mask");

    free(fake_rt_view.view);
out_1m:
    ID3D12GraphicsCommandList10_Release(iface);
    ID3D12CommandAllocator_Release(&alloc->ID3D12CommandAllocator_iface);
    rs_test_release_root_signature(rs_gfx);
    destroy_test_device(device);
}

static void test_fast_path_1n_copy_pure_heap_and_direct_va(void)
{
    struct d3d12_device *device;
    struct d3d12_command_allocator *alloc = NULL;
    struct d3d12_command_list *list;
    d3d12_command_list_iface *iface;
    struct d3d12_root_signature *rs_a = NULL, *rs_b = NULL;
    struct d3d12_pipeline_state pso;
    D3D12_ROOT_SIGNATURE_DESC1 desc_a, desc_b;
    D3D12_ROOT_PARAMETER1 params_a[3], params_b[3];
    D3D12_DESCRIPTOR_RANGE1 range_a, range_b;
    D3D12_VIEWPORT vp = { 0.0f, 0.0f, 1280.0f, 720.0f, 0.0f, 1.0f };
    D3D12_RECT sc = { 0, 0, 1280, 720 };
    D3D12_INDEX_BUFFER_VIEW ibv;
    D3D12_VERTEX_BUFFER_VIEW vbv[2];
    _Alignas(64) uint8_t src_region[2048];
    _Alignas(64) uint8_t dst_region[2048];
    vkd3d_cpu_descriptor_va_t src_cpu_va, dst_gpu_va, dst_cpu_va;
    unsigned int i;
    HRESULT hr;

    /* 1. Embedded planar 32B/64B/96B descriptor copy: GPU-dest branchless NT path vs CPU-dest cached+metadata path. */
    for (i = 0; i < sizeof(src_region); ++i)
        src_region[i] = (uint8_t)(0x21u + i);

    /* log2_offset = 10 -> metadata sits at payload + 1024 B. */
    src_cpu_va = (vkd3d_cpu_descriptor_va_t)(uintptr_t)src_region | 10u;
    dst_gpu_va = (vkd3d_cpu_descriptor_va_t)(uintptr_t)dst_region;
    dst_cpu_va = (vkd3d_cpu_descriptor_va_t)(uintptr_t)dst_region | 10u;

    /* GPU-dest count == 1 (32B), count == 2 (64B), count == 3 (96B): copies payload only, sets TLS NT flag. */
    memset(dst_region, 0x77u, sizeof(dst_region));
    vkd3d_tls_has_non_temporal_writes = false;
    d3d12_desc_copy_embedded_resource_single_32(dst_gpu_va, src_cpu_va);
    vkd3d_flush_non_temporal_writes();
    CHECK(memcmp(dst_region, src_region, 32) == 0 && dst_region[32] == 0x77u && dst_region[1024] == 0x77u,
            "1N embedded single_32 GPU-dest copy mismatch");

    memset(dst_region, 0x77u, sizeof(dst_region));
    vkd3d_tls_has_non_temporal_writes = false;
    d3d12_desc_copy_embedded_resource_pair_64(dst_gpu_va, src_cpu_va);
    CHECK(vkd3d_tls_has_non_temporal_writes, "1N embedded pair_64 GPU-dest must note NT write");
    vkd3d_flush_non_temporal_writes();
    CHECK(memcmp(dst_region, src_region, 64) == 0 && dst_region[64] == 0x77u && dst_region[1024] == 0x77u,
            "1N embedded pair_64 GPU-dest copy mismatch");

    memset(dst_region, 0x77u, sizeof(dst_region));
    d3d12_desc_copy_embedded_resource(dst_gpu_va, src_cpu_va, 96);
    vkd3d_flush_non_temporal_writes();
    CHECK(memcmp(dst_region, src_region, 96) == 0 && dst_region[96] == 0x77u && dst_region[1024] == 0x77u,
            "1N embedded general 96B GPU-dest copy mismatch");

    /* CPU-dest count == 1, 2, 3: must copy both payload and metadata (+1024). */
    memset(dst_region, 0x55u, sizeof(dst_region));
    d3d12_desc_copy_embedded_resource_single_32(dst_cpu_va, src_cpu_va);
    CHECK(memcmp(dst_region, src_region, 32) == 0 &&
            memcmp(dst_region + 1024, src_region + 1024, 32) == 0 &&
            dst_region[32] == 0x55u && dst_region[1024 + 32] == 0x55u,
            "1N embedded single_32 CPU-dest payload+metadata mismatch");

    memset(dst_region, 0x55u, sizeof(dst_region));
    d3d12_desc_copy_embedded_resource_pair_64(dst_cpu_va, src_cpu_va);
    CHECK(memcmp(dst_region, src_region, 64) == 0 &&
            memcmp(dst_region + 1024, src_region + 1024, 64) == 0 &&
            dst_region[64] == 0x55u && dst_region[1024 + 64] == 0x55u,
            "1N embedded pair_64 CPU-dest payload+metadata mismatch");

    memset(dst_region, 0x55u, sizeof(dst_region));
    d3d12_desc_copy_embedded_resource(dst_cpu_va, src_cpu_va, 96);
    CHECK(memcmp(dst_region, src_region, 96) == 0 &&
            memcmp(dst_region + 1024, src_region + 1024, 96) == 0 &&
            dst_region[96] == 0x55u && dst_region[1024 + 96] == 0x55u,
            "1N embedded 96B CPU-dest payload+metadata mismatch");

    /* 2. pure_heap_push root-setter slimming + cross-root-signature lazy scatter + direct-VA VB/IB. */
    mock_reset_all();
    device = create_test_device(RS_TEST_DESCRIPTOR_HEAP);
    CHECK(device != NULL, "1N create_test_device failed");
    if (!device)
        return;

    device->device_info.device_address_commands_features.deviceAddressCommands = VK_TRUE;

    memset(&desc_a, 0, sizeof(desc_a));
    memset(params_a, 0, sizeof(params_a));
    memset(&range_a, 0, sizeof(range_a));
    params_a[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    params_a[0].Constants.ShaderRegister = 0;
    params_a[0].Constants.Num32BitValues = 2;
    params_a[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    params_a[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
    params_a[1].Descriptor.ShaderRegister = 1;
    params_a[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    range_a.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
    range_a.NumDescriptors = 4;
    range_a.BaseShaderRegister = 0;
    params_a[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    params_a[2].DescriptorTable.NumDescriptorRanges = 1;
    params_a[2].DescriptorTable.pDescriptorRanges = &range_a;
    params_a[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
    desc_a.NumParameters = 3;
    desc_a.pParameters = params_a;

    hr = rs_test_create_root_signature(device, &desc_a, &rs_a);
    CHECK(SUCCEEDED(hr) && rs_a && rs_a->pure_heap_push, "1N rs_a must be pure_heap_push");

    /* Second root signature with same param indices 1 (CBV) and 2 (table), extra constants at 0. */
    memset(&desc_b, 0, sizeof(desc_b));
    memset(params_b, 0, sizeof(params_b));
    memset(&range_b, 0, sizeof(range_b));
    params_b[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    params_b[0].Constants.ShaderRegister = 0;
    params_b[0].Constants.Num32BitValues = 4;
    params_b[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    params_b[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
    params_b[1].Descriptor.ShaderRegister = 1;
    params_b[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    range_b.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
    range_b.NumDescriptors = 8;
    range_b.BaseShaderRegister = 0;
    params_b[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    params_b[2].DescriptorTable.NumDescriptorRanges = 1;
    params_b[2].DescriptorTable.pDescriptorRanges = &range_b;
    params_b[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
    desc_b.NumParameters = 3;
    desc_b.pParameters = params_b;

    hr = rs_test_create_root_signature(device, &desc_b, &rs_b);
    CHECK(SUCCEEDED(hr) && rs_b && rs_b->pure_heap_push, "1N rs_b must be pure_heap_push");
    if (!rs_a || !rs_b)
        goto out_1n;

    list = create_test_list(device, &alloc);
    iface = &list->ID3D12GraphicsCommandList_iface;
    init_graphics_pso(&pso, device, (VkPipeline)(uintptr_t)0xe01u);
    pso.graphics.pipeline_dynamic_states |= VKD3D_DYNAMIC_STATE_VERTEX_BUFFER_STRIDE;
    pso.graphics.vertex_buffer_mask = 0x1u;
    pso.graphics.vertex_buffer_stride_align_mask[0] = 3u;

    ID3D12GraphicsCommandList10_SetPipelineState(iface, &pso.ID3D12PipelineState_iface);
    ID3D12GraphicsCommandList10_SetGraphicsRootSignature(iface, &rs_a->ID3D12RootSignature_iface);
    ID3D12GraphicsCommandList10_IASetPrimitiveTopology(iface, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    ID3D12GraphicsCommandList10_RSSetViewports(iface, 1, &vp);
    ID3D12GraphicsCommandList10_RSSetScissorRects(iface, 1, &sc);

    /* Setting raw-VA CBV + table under pure_heap_push must skip shadow arrays and dirty_flags bit. */
    list->graphics_bindings.dirty_flags = 0;
    ID3D12GraphicsCommandList10_SetGraphicsRootConstantBufferView(iface, 1, 0x33001000ull);
    ID3D12GraphicsCommandList10_SetGraphicsRootDescriptorTable(iface, 2, make_embedded_table_handle(device, 42));
    CHECK(list->graphics_bindings.root_descriptors[1].info.va == 0 &&
            vkd3d_root_parameter_mask_is_empty(&list->graphics_bindings.root_descriptor_active_mask) &&
            list->graphics_bindings.descriptor_tables[2] == 0 &&
            !list->graphics_bindings.descriptor_tables_shadow_dirty,
            "1N pure_heap_push root setters must avoid shadow arrays");
#ifndef VKD3D_ENABLE_BREADCRUMBS
    CHECK((list->graphics_bindings.dirty_flags & VKD3D_PIPELINE_DIRTY_DESCRIPTOR_TABLE_OFFSETS) == 0,
            "1N pure_heap_push table setter must skip DIRTY_DESCRIPTOR_TABLE_OFFSETS in release");
#endif
    /* H1 regression (Work Graphs DispatchGraph): fetch_root_parameter_data must read live
     * pure_heap_push CBV VA and descriptor table offset even while shadow arrays remain zero. */
    {
        union vkd3d_root_parameter_data fetched;
        memset(&fetched, 0, sizeof(fetched));
        d3d12_command_list_fetch_root_parameter_data(list, &list->graphics_bindings, &fetched);
        CHECK(fetched.root_descriptor_vas[0] == 0x33001000ull &&
                fetched.root_constants[rs_a->descriptor_table_offset / sizeof(uint32_t)] == 42u,
                "1N fetch_root_parameter_data must read pure_heap_push values without scattering (va=%#"PRIx64" tbl=%u)",
                fetched.root_descriptor_vas[0],
                fetched.root_constants[rs_a->descriptor_table_offset / sizeof(uint32_t)]);
    }

    /* Direct-VA IB and 1-slot VB NOT in va_map must bind directly via vkCmdBind*3KHR! */
    ibv.BufferLocation = 0x77000000ull;
    ibv.SizeInBytes = 1024;
    ibv.Format = DXGI_FORMAT_R32_UINT;
    ID3D12GraphicsCommandList10_IASetIndexBuffer(iface, &ibv);

    vbv[0].BufferLocation = 0x78000000ull;
    vbv[0].SizeInBytes = 2048;
    vbv[0].StrideInBytes = 32;
    ID3D12GraphicsCommandList10_IASetVertexBuffers(iface, 0, 1, vbv);

    mock_reset_counters();
    ID3D12GraphicsCommandList10_DrawIndexedInstanced(iface, 6, 1, 0, 0, 0);
    CHECK(g_mock.bind_ib3_calls == 1 &&
            g_mock.last_ib3_info.addressRange.address == 0x77000000ull &&
            g_mock.last_ib3_info.addressRange.size == 1024 &&
            g_mock.last_ib3_info.indexType == VK_INDEX_TYPE_UINT32,
            "1N direct-VA IB bind failed (calls=%u addr=%#"PRIx64")",
            g_mock.bind_ib3_calls, g_mock.last_ib3_info.addressRange.address);
    CHECK(g_mock.bind_vb3_calls == 1 && g_mock.last_vb3_first == 0 && g_mock.last_vb3_count == 1 &&
            g_mock.last_vb3_infos[0].addressRange.address == 0x78000000ull &&
            g_mock.last_vb3_infos[0].addressRange.size == 2048 &&
            g_mock.last_vb3_infos[0].addressRange.stride == 32,
            "1N direct-VA 1-slot VB bind failed (calls=%u addr=%#"PRIx64")",
            g_mock.bind_vb3_calls, g_mock.last_vb3_infos[0].addressRange.address);
    CHECK(read_u64(g_mock.gpu_push_data, (uint32_t)rs_a->param_dword_offset[1] * 4u) == 0x33001000ull &&
            read_u32(g_mock.gpu_push_data, (uint32_t)rs_a->param_dword_offset[2] * 4u) == 42u,
            "1N pure_heap_push draw push data mismatch");

    /* Repeat identical IB, VB, CBV, and table -> 0 rebinds and 0 push_data calls. */
    mock_reset_counters();
    ID3D12GraphicsCommandList10_IASetIndexBuffer(iface, &ibv);
    ID3D12GraphicsCommandList10_IASetVertexBuffers(iface, 0, 1, vbv);
    ID3D12GraphicsCommandList10_SetGraphicsRootConstantBufferView(iface, 1, 0x33001000ull);
    ID3D12GraphicsCommandList10_SetGraphicsRootDescriptorTable(iface, 2, make_embedded_table_handle(device, 42));
    ID3D12GraphicsCommandList10_DrawIndexedInstanced(iface, 6, 1, 0, 0, 0);
    CHECK(g_mock.bind_ib3_calls == 0 && g_mock.bind_vb3_calls == 0 && g_mock.push_data_calls == 0,
            "1N repeated direct-VA/root binds must be no-ops (ib=%u vb=%u push=%u)",
            g_mock.bind_ib3_calls, g_mock.bind_vb3_calls, g_mock.push_data_calls);

    /* Switching root signatures must lazily scatter pure_heap_push values and inherit them into rs_b. */
    ID3D12GraphicsCommandList10_SetGraphicsRootSignature(iface, &rs_b->ID3D12RootSignature_iface);
    CHECK(list->graphics_bindings.root_descriptors[1].info.va == 0x33001000ull &&
            list->graphics_bindings.descriptor_tables[2] == 42u &&
            list->graphics_bindings.descriptor_tables_shadow_dirty,
            "1N SetRootSignature must lazily scatter pure_heap_push root descriptors & tables");
    mock_reset_counters();
    ID3D12GraphicsCommandList10_DrawIndexedInstanced(iface, 6, 1, 0, 0, 0);
    CHECK(read_u64(g_mock.gpu_push_data, (uint32_t)rs_b->param_dword_offset[1] * 4u) == 0x33001000ull &&
            read_u32(g_mock.gpu_push_data, (uint32_t)rs_b->param_dword_offset[2] * 4u) == 42u,
            "1N rs_b must inherit scattered CBV VA and table offset cleanly");

    /* Single-bit update_vertex_buffers alignment clamp + NULL VB/IB direct-VA unbind. */
    vbv[0].BufferLocation = 0x78000002ull;
    vbv[0].StrideInBytes = 33;
    ID3D12GraphicsCommandList10_IASetVertexBuffers(iface, 0, 1, vbv);
    mock_reset_counters();
    ID3D12GraphicsCommandList10_DrawIndexedInstanced(iface, 6, 1, 0, 0, 0);
    CHECK(g_mock.bind_vb3_calls == 1 &&
            g_mock.last_vb3_infos[0].addressRange.address == 0x78000000ull &&
            g_mock.last_vb3_infos[0].addressRange.stride == 36,
            "1N single-bit update_vertex_buffers alignment clamp mismatch (addr=%#"PRIx64" stride=%"PRIu64")",
            g_mock.last_vb3_infos[0].addressRange.address, g_mock.last_vb3_infos[0].addressRange.stride);

    ibv.BufferLocation = 0;
    ibv.SizeInBytes = 0;
    vbv[0].BufferLocation = 0;
    vbv[0].SizeInBytes = 0;
    vbv[0].StrideInBytes = 0;
    ID3D12GraphicsCommandList10_IASetIndexBuffer(iface, &ibv);
    ID3D12GraphicsCommandList10_IASetVertexBuffers(iface, 0, 1, vbv);
    mock_reset_counters();
    ID3D12GraphicsCommandList10_DrawIndexedInstanced(iface, 6, 1, 0, 0, 0);
    CHECK(g_mock.bind_ib3_calls == 1 && g_mock.last_ib3_info.addressRange.address == 0 &&
            g_mock.bind_vb3_calls == 1 && g_mock.last_vb3_infos[0].addressRange.address == 0,
            "1N direct-VA NULL IB/VB unbind failed");

    /* Reset must clear scattered shadows and shadow_dirty flag cleanly. */
    hr = ID3D12GraphicsCommandList10_Close(iface);
    CHECK(SUCCEEDED(hr), "1N Close failed: %#x", (unsigned int)hr);
    hr = ID3D12GraphicsCommandList10_Reset(iface, &alloc->ID3D12CommandAllocator_iface, NULL);
    CHECK(SUCCEEDED(hr), "1N Reset failed: %#x", (unsigned int)hr);
    CHECK(list->graphics_bindings.root_descriptors[1].info.va == 0 &&
            list->graphics_bindings.descriptor_tables[2] == 0 &&
            !list->graphics_bindings.descriptor_tables_shadow_dirty,
            "1N Reset must clear scattered root_descriptors and descriptor_tables");

    ID3D12GraphicsCommandList10_Release(iface);
    ID3D12CommandAllocator_Release(&alloc->ID3D12CommandAllocator_iface);
out_1n:
    if (rs_a)
        rs_test_release_root_signature(rs_a);
    if (rs_b)
        rs_test_release_root_signature(rs_b);
    destroy_test_device(device);
}

static void test_fast_path_1o_vbo_align_fast_bind_inline_vb_ib_and_copy(void)
{
    extern CONST_VTBL struct ID3D12Device15Vtbl d3d12_device_vtbl_heap_32_16_planar;
    struct d3d12_device *device;
    struct d3d12_command_allocator *alloc = NULL;
    struct d3d12_command_list *list;
    d3d12_command_list_iface *iface;
    struct d3d12_root_signature *rs = NULL;
    struct d3d12_pipeline_state pso_a, pso_b, pso_c, pso_slow;
    struct vkd3d_format fake_rt_fmt;
    struct d3d12_resource fake_rt_res;
    struct d3d12_rtv_desc fake_rt_view;
    D3D12_CPU_DESCRIPTOR_HANDLE rtv_h;
    D3D12_ROOT_SIGNATURE_DESC1 rs_desc;
    D3D12_ROOT_PARAMETER1 rs_params[2];
    D3D12_DESCRIPTOR_RANGE1 rs_range;
    D3D12_VIEWPORT vp = { 0.0f, 0.0f, 1280.0f, 720.0f, 0.0f, 1.0f };
    D3D12_RECT sc = { 0, 0, 1280, 720 };
    D3D12_INDEX_BUFFER_VIEW ibv;
    D3D12_VERTEX_BUFFER_VIEW vbv;
    _Alignas(64) uint8_t src_region[2048];
    _Alignas(64) uint8_t dst_region[2048];
    D3D12_CPU_DESCRIPTOR_HANDLE dst_handles[4], src_handles[4];
    UINT dst_size;
    unsigned int i;
    HRESULT hr;

    mock_reset_all();
    device = create_test_device(RS_TEST_DESCRIPTOR_HEAP);
    CHECK(device != NULL, "1O create_test_device failed");
    if (!device)
        return;

    device->inline_queues = true;
    device->device_info.device_address_commands_features.deviceAddressCommands = VK_TRUE;
    device->ID3D12Device_iface.lpVtbl = &d3d12_device_vtbl_heap_32_16_planar;
    device->bindless_state.cbv_srv_uav_size = 32;
    device->bindless_state.cbv_srv_uav_size_log2 = 5;
    device->bindless_state.sampler_size = 16;
    device->bindless_state.packed_raw_buffer_offset = 16;
    device->bindless_state.heap.ubo_size = 16;
    device->bindless_state.heap.uniform_texel_buffer_size = 16;
    device->bindless_state.heap.storage_texel_buffer_size = 16;
    device->device_info.descriptor_heap_properties.bufferDescriptorSize = 16;

    memset(&rs_desc, 0, sizeof(rs_desc));
    memset(rs_params, 0, sizeof(rs_params));
    memset(&rs_range, 0, sizeof(rs_range));
    rs_params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
    rs_params[0].Descriptor.ShaderRegister = 0;
    rs_params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    rs_range.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
    rs_range.NumDescriptors = 4;
    rs_range.BaseShaderRegister = 0;
    rs_params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    rs_params[1].DescriptorTable.NumDescriptorRanges = 1;
    rs_params[1].DescriptorTable.pDescriptorRanges = &rs_range;
    rs_params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
    rs_desc.NumParameters = 2;
    rs_desc.pParameters = rs_params;

    hr = rs_test_create_root_signature(device, &rs_desc, &rs);
    CHECK(SUCCEEDED(hr) && rs && rs->pure_heap_push, "1O rs must be pure_heap_push");
    if (!rs)
        goto out_1o;

    list = create_test_list(device, &alloc);
    iface = &list->ID3D12GraphicsCommandList_iface;
    CHECK(list->inline_queues && list->vk_procs == &device->vk_procs,
            "1O command list must cache inline_queues and vk_procs");

    /* 1. Precomputed fast_bind_eligible PSOs + O(1) unaligned_vbo_offsets_mask guard + inline direct-VA VB/IB. */
    init_graphics_pso(&pso_a, device, (VkPipeline)(uintptr_t)0xf01u);
    pso_a.graphics.pipeline_dynamic_states |= VKD3D_DYNAMIC_STATE_VERTEX_BUFFER_STRIDE |
            VKD3D_DYNAMIC_STATE_STENCIL_WRITE_MASK;
    pso_a.graphics.ds_desc.front.writeMask = 0xffu;
    pso_a.graphics.ds_desc.back.writeMask = 0xffu;
    pso_a.graphics.vertex_buffer_mask = 0x3u;
    pso_a.graphics.vertex_buffer_stride_align_mask[0] = 3u;
    pso_a.graphics.vertex_buffer_stride_align_mask[1] = 3u;
    pso_a.graphics.vertex_buffer_align_mask_or = 3u;
    pso_a.graphics.fast_bind_eligible = true;

    init_graphics_pso(&pso_b, device, (VkPipeline)(uintptr_t)0xf02u);
    pso_b.graphics.pipeline_dynamic_states |= VKD3D_DYNAMIC_STATE_VERTEX_BUFFER_STRIDE |
            VKD3D_DYNAMIC_STATE_STENCIL_WRITE_MASK;
    pso_b.graphics.ds_desc.front.writeMask = 0x0fu;
    pso_b.graphics.ds_desc.back.writeMask = 0x0fu;
    pso_b.graphics.vertex_buffer_mask = 0x3u;
    pso_b.graphics.vertex_buffer_stride_align_mask[0] = 3u;
    pso_b.graphics.vertex_buffer_stride_align_mask[1] = 3u;
    pso_b.graphics.vertex_buffer_align_mask_or = 3u;
    pso_b.graphics.fast_bind_eligible = true;

    init_graphics_pso(&pso_c, device, (VkPipeline)(uintptr_t)0xf03u);
    pso_c.graphics.pipeline_dynamic_states |= VKD3D_DYNAMIC_STATE_VERTEX_BUFFER_STRIDE |
            VKD3D_DYNAMIC_STATE_STENCIL_WRITE_MASK;
    pso_c.graphics.ds_desc.front.writeMask = 0x0fu;
    pso_c.graphics.ds_desc.back.writeMask = 0x0fu;
    pso_c.graphics.vertex_buffer_mask = 0x2u;
    pso_c.graphics.vertex_buffer_stride_align_mask[1] = 0u;
    pso_c.graphics.vertex_buffer_align_mask_or = 0u;
    pso_c.graphics.fast_bind_eligible = true;

    init_graphics_pso(&pso_slow, device, (VkPipeline)(uintptr_t)0xf04u);
    pso_slow.graphics.pipeline_dynamic_states |= VKD3D_DYNAMIC_STATE_VERTEX_BUFFER_STRIDE |
            VKD3D_DYNAMIC_STATE_DEPTH_BIAS;
    pso_slow.graphics.explicit_dynamic_states = VKD3D_DYNAMIC_STATE_DEPTH_BIAS;
    pso_slow.graphics.rs_desc.depthBiasConstantFactor = 2.0f;
    pso_slow.graphics.multiple_viewports = true;
    pso_slow.graphics.vertex_buffer_mask = 0x1u;
    pso_slow.graphics.fast_bind_eligible = false;

    /* Bind a 1x MSAA RTV so rasterization_samples == VK_SAMPLE_COUNT_1_BIT. */
    memset(&fake_rt_fmt, 0, sizeof(fake_rt_fmt));
    fake_rt_fmt.vk_format = VK_FORMAT_R8G8B8A8_UNORM;
    fake_rt_fmt.vk_aspect_mask = VK_IMAGE_ASPECT_COLOR_BIT;
    memset(&fake_rt_res, 0, sizeof(fake_rt_res));
    fake_rt_res.desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    fake_rt_res.desc.Width = 1280;
    fake_rt_res.desc.Height = 720;
    fake_rt_res.desc.DepthOrArraySize = 1;
    fake_rt_res.desc.MipLevels = 1;
    fake_rt_res.desc.SampleDesc.Count = 1;
    fake_rt_res.format = &fake_rt_fmt;
    fake_rt_res.res.vk_image = (VkImage)(uintptr_t)0x9701u;
    memset(&fake_rt_view, 0, sizeof(fake_rt_view));
    fake_rt_view.resource = &fake_rt_res;
    fake_rt_view.format = &fake_rt_fmt;
    fake_rt_view.width = 1280;
    fake_rt_view.height = 720;
    fake_rt_view.layer_count = 1;
    fake_rt_view.sample_count = 1;
    fake_rt_view.view = (struct vkd3d_view *)calloc(1, sizeof(*fake_rt_view.view));
    CHECK(fake_rt_view.view != NULL, "1O alloc fake_rt_view.view");
    if (!fake_rt_view.view)
    {
        ID3D12GraphicsCommandList10_Release(iface);
        ID3D12CommandAllocator_Release(&alloc->ID3D12CommandAllocator_iface);
        goto out_1o;
    }
    fake_rt_view.view->vk_image_view = (VkImageView)(uintptr_t)0x9801u;
    fake_rt_view.view->format = &fake_rt_fmt;
    fake_rt_view.view->info.texture.layer_count = 1;
    rtv_h.ptr = (SIZE_T)&fake_rt_view;

    ID3D12GraphicsCommandList10_OMSetRenderTargets(iface, 1, &rtv_h, FALSE, NULL);
    ID3D12GraphicsCommandList10_SetPipelineState(iface, &pso_a.ID3D12PipelineState_iface);
    ID3D12GraphicsCommandList10_SetGraphicsRootSignature(iface, &rs->ID3D12RootSignature_iface);
    CHECK(list->graphics_bindings.pure_heap_push, "1O SetGraphicsRootSignature must cache pure_heap_push");
    ID3D12GraphicsCommandList10_IASetPrimitiveTopology(iface, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    ID3D12GraphicsCommandList10_RSSetViewports(iface, 1, &vp);
    ID3D12GraphicsCommandList10_RSSetScissorRects(iface, 1, &sc);
    ID3D12GraphicsCommandList10_SetGraphicsRootConstantBufferView(iface, 0, 0x41000000ull);
    ID3D12GraphicsCommandList10_SetGraphicsRootDescriptorTable(iface, 1, make_embedded_table_handle(device, 7));

    ibv.BufferLocation = 0x81000000ull;
    ibv.SizeInBytes = 512;
    ibv.Format = DXGI_FORMAT_R16_UINT;
    ID3D12GraphicsCommandList10_IASetIndexBuffer(iface, &ibv);

    vbv.BufferLocation = 0x82000000ull;
    vbv.SizeInBytes = 1024;
    vbv.StrideInBytes = 32;
    ID3D12GraphicsCommandList10_IASetVertexBuffers(iface, 0, 1, &vbv);
    vbv.BufferLocation = 0x83000000ull;
    vbv.SizeInBytes = 256;
    vbv.StrideInBytes = 16;
    ID3D12GraphicsCommandList10_IASetVertexBuffers(iface, 1, 1, &vbv);
    CHECK(list->dynamic_state.unaligned_vbo_offsets_mask == 0,
            "1O aligned VBO must keep unaligned_vbo_offsets_mask == 0 (got %#x)",
            list->dynamic_state.unaligned_vbo_offsets_mask);

    /* Cold draw enters render pass; inline_queues skips dead estimated_cost increments. */
    mock_reset_counters();
    ID3D12GraphicsCommandList10_DrawIndexedInstanced(iface, 6, 1, 0, 0, 0);
    CHECK(g_mock.draw_indexed_calls == 1 && list->cmd.estimated_cost == 0 &&
            list->fast_draw_blockers == 0 &&
            list->dynamic_state.rasterization_samples == VK_SAMPLE_COUNT_1_BIT,
            "1O inline_queues cold draw mismatch (cost=%u blk=%#x samples=%u)",
            list->cmd.estimated_cost, list->fast_draw_blockers,
            (unsigned int)list->dynamic_state.rasterization_samples);

    /* Pure direct-VA IB + 1-slot VB churn handled inline in can_fast_draw(). */
    ibv.BufferLocation = 0x81000400ull;
    vbv.BufferLocation = 0x82000800ull;
    ID3D12GraphicsCommandList10_IASetIndexBuffer(iface, &ibv);
    ID3D12GraphicsCommandList10_IASetVertexBuffers(iface, 0, 1, &vbv);
    mock_reset_counters();
    ID3D12GraphicsCommandList10_DrawIndexedInstanced(iface, 12, 1, 0, 0, 0);
    CHECK(g_mock.bind_ib3_calls == 1 && g_mock.last_ib3_info.addressRange.address == 0x81000400ull &&
            g_mock.bind_vb3_calls == 1 && g_mock.last_vb3_first == 0 && g_mock.last_vb3_count == 1 &&
            g_mock.last_vb3_infos[0].addressRange.address == 0x82000800ull &&
            g_mock.draw_indexed_calls == 1 && list->fast_draw_blockers == 0 &&
            list->dynamic_state.dirty_flags == 0 && list->cmd.estimated_cost == 0,
            "1O inline direct-VA IB+VB churn failed (ib=%u vb=%u draw=%u blk=%#x dirty=%#x)",
            g_mock.bind_ib3_calls, g_mock.bind_vb3_calls, g_mock.draw_indexed_calls,
            list->fast_draw_blockers, list->dynamic_state.dirty_flags);

    /* Fast-bind PSO switch (pso_a -> pso_b) with aligned slot 0: skips check_vbo_alignment (0 VB rebinds). */
    ID3D12GraphicsCommandList10_SetPipelineState(iface, &pso_b.ID3D12PipelineState_iface);
    CHECK((list->dynamic_state.dirty_flags & VKD3D_DYNAMIC_STATE_STENCIL_WRITE_MASK) != 0,
            "1O fast_bind_eligible PSO switch must still dirty changed stencil write mask");
    mock_reset_counters();
    ID3D12GraphicsCommandList10_DrawIndexedInstanced(iface, 6, 1, 0, 0, 0);
    CHECK(g_mock.bind_pipeline_calls == 1 && g_mock.last_bound_pipeline == pso_b.graphics.pipeline &&
            g_mock.bind_vb3_calls == 0 && g_mock.set_stencil_write_mask_calls == 1 &&
            g_mock.draw_indexed_calls == 1,
            "1O fast_bind_eligible PSO switch with aligned VBs must not rebind VBs (pipe=%u vb=%u swm=%u)",
            g_mock.bind_pipeline_calls, g_mock.bind_vb3_calls, g_mock.set_stencil_write_mask_calls);

    /* Bind unaligned VB on slot 1 with pso_c (byte-aligned slot 1 -> binds unaligned cleanly, leaving bit 1 set). */
    ID3D12GraphicsCommandList10_SetPipelineState(iface, &pso_c.ID3D12PipelineState_iface);
    vbv.BufferLocation = 0x83000002ull;
    vbv.SizeInBytes = 256;
    vbv.StrideInBytes = 16;
    ID3D12GraphicsCommandList10_IASetVertexBuffers(iface, 1, 1, &vbv);
    CHECK(list->dynamic_state.unaligned_vbo_offsets_mask == (1u << 1),
            "1O unaligned slot 1 VBO must set bit 1 in unaligned_vbo_offsets_mask (got %#x)",
            list->dynamic_state.unaligned_vbo_offsets_mask);
    mock_reset_counters();
    ID3D12GraphicsCommandList10_DrawIndexedInstanced(iface, 6, 1, 0, 0, 0);
    CHECK(g_mock.bind_vb3_calls == 1 && g_mock.last_vb3_first == 1 &&
            g_mock.last_vb3_infos[0].addressRange.address == 0x83000002ull &&
            (list->dynamic_state.dirty_vbos & (1u << 1)) == 0 &&
            list->dynamic_state.unaligned_vbo_offsets_mask == (1u << 1),
            "1O byte-aligned pso_c must keep slot 1 unaligned and keep bit 1 latched");

    /* Switch to pso_b (4B-aligned slot 1): unaligned_vbo_offsets_mask triggers check_vbo_alignment & clamps slot 1! */
    ID3D12GraphicsCommandList10_SetPipelineState(iface, &pso_b.ID3D12PipelineState_iface);
    mock_reset_counters();
    ID3D12GraphicsCommandList10_DrawIndexedInstanced(iface, 6, 1, 0, 0, 0);
    CHECK(g_mock.bind_pipeline_calls == 1 && g_mock.bind_vb3_calls == 1 &&
            g_mock.last_vb3_first == 1 && g_mock.last_vb3_infos[0].addressRange.address == 0x83000000ull &&
            list->dynamic_state.unaligned_vbo_offsets_mask == 0,
            "1O unaligned_vbo_offsets_mask must trigger check_vbo_alignment and clamp slot 1 (vb=%u addr=%#"PRIx64" mask=%#x)",
            g_mock.bind_vb3_calls, g_mock.last_vb3_infos[0].addressRange.address,
            list->dynamic_state.unaligned_vbo_offsets_mask);

    /* Non-fast_bind_eligible PSO slow fallback in SetPipelineState (depth bias + multiple_viewports) & recovery. */
    ID3D12GraphicsCommandList10_SetPipelineState(iface, &pso_slow.ID3D12PipelineState_iface);
    CHECK((list->dynamic_state.dirty_flags & (VKD3D_DYNAMIC_STATE_DEPTH_BIAS |
            VKD3D_DYNAMIC_STATE_VIEWPORT | VKD3D_DYNAMIC_STATE_SCISSOR)) ==
            (VKD3D_DYNAMIC_STATE_DEPTH_BIAS | VKD3D_DYNAMIC_STATE_VIEWPORT | VKD3D_DYNAMIC_STATE_SCISSOR) &&
            list->dynamic_state.multiple_viewports,
            "1O slow PSO fallback must dirty depth_bias and multiple_viewports (dirty=%#x mv=%d)",
            list->dynamic_state.dirty_flags, list->dynamic_state.multiple_viewports);

    list->dynamic_state.dirty_flags = 0;
    ID3D12GraphicsCommandList10_SetPipelineState(iface, &pso_a.ID3D12PipelineState_iface);
    CHECK(!list->dynamic_state.multiple_viewports &&
            (list->dynamic_state.dirty_flags & (VKD3D_DYNAMIC_STATE_VIEWPORT | VKD3D_DYNAMIC_STATE_SCISSOR)) ==
            (VKD3D_DYNAMIC_STATE_VIEWPORT | VKD3D_DYNAMIC_STATE_SCISSOR),
            "1O leaving multiple_viewports PSO to fast_bind_eligible PSO must clear multiple_viewports and dirty vp/sc");

    /* Slow-path fallback in try_fast_draw_churn: !fast_bind_eligible with SAMPLE_LOCATIONS must bail out. */
    {
        struct d3d12_pipeline_state pso_sl;
        init_graphics_pso(&pso_sl, device, (VkPipeline)(uintptr_t)0xf05u);
        pso_sl.graphics.pipeline_dynamic_states |= VKD3D_DYNAMIC_STATE_SAMPLE_LOCATIONS;
        pso_sl.graphics.fast_bind_eligible = false;
        list->dynamic_state.dirty_flags = 0;
        ID3D12GraphicsCommandList10_SetPipelineState(iface, &pso_sl.ID3D12PipelineState_iface);
        CHECK(!d3d12_command_list_debug_try_fast_draw_churn(list, VKD3D_PIPELINE_TYPE_GRAPHICS, true),
                "1O non-fast_bind_eligible PSO with SAMPLE_LOCATIONS must bail out of try_fast_draw_churn");
    }

    /* Unaligned VBO set right before Reset must be cleared by Reset(). */
    vbv.BufferLocation = 0x84000001ull;
    ID3D12GraphicsCommandList10_IASetVertexBuffers(iface, 0, 1, &vbv);
    CHECK((list->dynamic_state.unaligned_vbo_offsets_mask & 1u) != 0,
            "1O unaligned slot 0 must set bit 0 before Reset");
    hr = ID3D12GraphicsCommandList10_Close(iface);
    CHECK(SUCCEEDED(hr), "1O Close failed: %#x", (unsigned int)hr);
    hr = ID3D12GraphicsCommandList10_Reset(iface, &alloc->ID3D12CommandAllocator_iface, NULL);
    CHECK(SUCCEEDED(hr), "1O Reset failed: %#x", (unsigned int)hr);
    CHECK(list->dynamic_state.unaligned_vbo_offsets_mask == 0 && !list->graphics_bindings.pure_heap_push,
            "1O Reset must clear unaligned_vbo_offsets_mask (%#x) and pure_heap_push (%d)",
            list->dynamic_state.unaligned_vbo_offsets_mask, list->graphics_bindings.pure_heap_push);

    /* 2. Multi-range CopyDescriptors_embedded_32_16_planar: single-dst gather & 1-to-1 scatter. */
    for (i = 0; i < sizeof(src_region); ++i)
        src_region[i] = (uint8_t)(0x11u + i * 3u);

    /* 2a. Single-dst gather: 1 GPU dst (size 4), 4 individual srcs (mix of CPU |10 and GPU |0). */
    dst_handles[0].ptr = (SIZE_T)(uintptr_t)dst_region;
    dst_size = 4;
    src_handles[0].ptr = (SIZE_T)((uintptr_t)(src_region + 0 * 32) | 10u);
    src_handles[1].ptr = (SIZE_T)((uintptr_t)(src_region + 2 * 32));
    src_handles[2].ptr = (SIZE_T)((uintptr_t)(src_region + 5 * 32) | 10u);
    src_handles[3].ptr = (SIZE_T)((uintptr_t)(src_region + 7 * 32));
    memset(dst_region, 0x66u, sizeof(dst_region));
    vkd3d_tls_has_non_temporal_writes = false;
    ID3D12Device15_CopyDescriptors(&device->ID3D12Device_iface,
            1, dst_handles, &dst_size, 4, src_handles, NULL, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    CHECK(vkd3d_tls_has_non_temporal_writes, "1O gather GPU-dest must note NT write");
    vkd3d_flush_non_temporal_writes();
    CHECK(memcmp(dst_region + 0 * 32, src_region + 0 * 32, 32) == 0 &&
            memcmp(dst_region + 1 * 32, src_region + 2 * 32, 32) == 0 &&
            memcmp(dst_region + 2 * 32, src_region + 5 * 32, 32) == 0 &&
            memcmp(dst_region + 3 * 32, src_region + 7 * 32, 32) == 0 &&
            dst_region[128] == 0x66u && dst_region[1024] == 0x66u,
            "1O single-dst gather GPU-dest payload mismatch");

    /* 2b. Single-dst gather count clipping: NULL dst_range_sizes (implies 1), dst_size=2, dst_size=0. */
    memset(dst_region, 0x66u, sizeof(dst_region));
    vkd3d_tls_has_non_temporal_writes = false;
    ID3D12Device15_CopyDescriptors(&device->ID3D12Device_iface,
            1, dst_handles, NULL, 4, src_handles, NULL, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    CHECK(vkd3d_tls_has_non_temporal_writes, "1O gather NULL dst_size (1) must note NT write");
    vkd3d_flush_non_temporal_writes();
    CHECK(memcmp(dst_region, src_region, 32) == 0 && dst_region[32] == 0x66u,
            "1O gather NULL dst_size must clip to 1 descriptor");

    memset(dst_region, 0x66u, sizeof(dst_region));
    dst_size = 2;
    ID3D12Device15_CopyDescriptors(&device->ID3D12Device_iface,
            1, dst_handles, &dst_size, 4, src_handles, NULL, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    vkd3d_flush_non_temporal_writes();
    CHECK(memcmp(dst_region + 0 * 32, src_region + 0 * 32, 32) == 0 &&
            memcmp(dst_region + 1 * 32, src_region + 2 * 32, 32) == 0 &&
            dst_region[64] == 0x66u,
            "1O gather dst_size=2 must clip to 2 descriptors");

    memset(dst_region, 0x66u, sizeof(dst_region));
    dst_size = 0;
    vkd3d_tls_has_non_temporal_writes = false;
    ID3D12Device15_CopyDescriptors(&device->ID3D12Device_iface,
            1, dst_handles, &dst_size, 4, src_handles, NULL, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    CHECK(!vkd3d_tls_has_non_temporal_writes && dst_region[0] == 0x66u,
            "1O gather dst_size=0 must copy 0 descriptors and not note NT write");

    /* 2c. 1-to-1 scatter: mixed GPU (NT) and CPU (cached + metadata) destinations. */
    dst_handles[0].ptr = (SIZE_T)(uintptr_t)(dst_region + 0 * 32);
    dst_handles[1].ptr = (SIZE_T)((uintptr_t)(dst_region + 3 * 32) | 10u);
    dst_handles[2].ptr = (SIZE_T)(uintptr_t)(dst_region + 6 * 32);
    dst_handles[3].ptr = (SIZE_T)((uintptr_t)(dst_region + 9 * 32) | 10u);
    src_handles[0].ptr = (SIZE_T)((uintptr_t)(src_region + 1 * 32) | 10u);
    src_handles[1].ptr = (SIZE_T)((uintptr_t)(src_region + 3 * 32) | 10u);
    src_handles[2].ptr = (SIZE_T)((uintptr_t)(src_region + 4 * 32) | 10u);
    src_handles[3].ptr = (SIZE_T)((uintptr_t)(src_region + 6 * 32) | 10u);
    memset(dst_region, 0x55u, sizeof(dst_region));
    vkd3d_tls_has_non_temporal_writes = false;
    ID3D12Device15_CopyDescriptors(&device->ID3D12Device_iface,
            4, dst_handles, NULL, 4, src_handles, NULL, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    CHECK(vkd3d_tls_has_non_temporal_writes, "1O mixed scatter with GPU dests must note NT write");
    vkd3d_flush_non_temporal_writes();
    CHECK(memcmp(dst_region + 0 * 32, src_region + 1 * 32, 32) == 0 && dst_region[1024 + 0 * 32] == 0x55u &&
            memcmp(dst_region + 3 * 32, src_region + 3 * 32, 32) == 0 &&
            memcmp(dst_region + 1024 + 3 * 32, src_region + 1024 + 3 * 32, 32) == 0 &&
            memcmp(dst_region + 6 * 32, src_region + 4 * 32, 32) == 0 && dst_region[1024 + 6 * 32] == 0x55u &&
            memcmp(dst_region + 9 * 32, src_region + 6 * 32, 32) == 0 &&
            memcmp(dst_region + 1024 + 9 * 32, src_region + 1024 + 6 * 32, 32) == 0,
            "1O mixed 1-to-1 scatter payload/metadata mismatch");

    /* 2d. 1-to-1 scatter: all CPU destinations must NOT note NT write. */
    dst_handles[0].ptr = (SIZE_T)((uintptr_t)(dst_region + 0 * 32) | 10u);
    dst_handles[1].ptr = (SIZE_T)((uintptr_t)(dst_region + 1 * 32) | 10u);
    memset(dst_region, 0x55u, sizeof(dst_region));
    vkd3d_tls_has_non_temporal_writes = false;
    ID3D12Device15_CopyDescriptors(&device->ID3D12Device_iface,
            2, dst_handles, NULL, 2, src_handles, NULL, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    CHECK(!vkd3d_tls_has_non_temporal_writes &&
            memcmp(dst_region + 0 * 32, src_region + 1 * 32, 32) == 0 &&
            memcmp(dst_region + 1024 + 0 * 32, src_region + 1024 + 1 * 32, 32) == 0 &&
            memcmp(dst_region + 1 * 32, src_region + 3 * 32, 32) == 0 &&
            memcmp(dst_region + 1024 + 1 * 32, src_region + 1024 + 3 * 32, 32) == 0,
            "1O all-CPU 1-to-1 scatter must stay cached and copy metadata");

    /* 3. Batched 1x vkWriteResourceDescriptorsEXT for buffer SRV/UAV heap + NT vs cached view writer. */
    {
        D3D12_SHADER_RESOURCE_VIEW_DESC srv_desc;
        D3D12_UNORDERED_ACCESS_VIEW_DESC uav_desc;
        D3D12_CONSTANT_BUFFER_VIEW_DESC cbv_desc;

        memset(&srv_desc, 0, sizeof(srv_desc));
        srv_desc.Format = DXGI_FORMAT_UNKNOWN;
        srv_desc.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
        srv_desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        srv_desc.Buffer.NumElements = 16;
        srv_desc.Buffer.StructureByteStride = 16;

        memset(dst_region, 0, 64);
        mock_reset_counters();
        vkd3d_tls_has_non_temporal_writes = false;
        d3d12_desc_create_srv_heap((vkd3d_cpu_descriptor_va_t)(uintptr_t)dst_region, device, NULL, &srv_desc);
        CHECK(g_mock.write_resource_desc_calls == 1 && g_mock.last_write_resource_desc_count == 2 &&
                vkd3d_tls_has_non_temporal_writes && dst_region[0] != 0 && dst_region[16] != 0,
                "1O buffer SRV heap must batch 2 writes into 1 vkWriteResourceDescriptorsEXT + NT store (calls=%u cnt=%u)",
                g_mock.write_resource_desc_calls, g_mock.last_write_resource_desc_count);
        vkd3d_flush_non_temporal_writes();

        memset(&uav_desc, 0, sizeof(uav_desc));
        uav_desc.Format = DXGI_FORMAT_UNKNOWN;
        uav_desc.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
        uav_desc.Buffer.NumElements = 16;
        uav_desc.Buffer.StructureByteStride = 16;

        memset(dst_region, 0, 64);
        mock_reset_counters();
        vkd3d_tls_has_non_temporal_writes = false;
        d3d12_desc_create_uav_heap((vkd3d_cpu_descriptor_va_t)(uintptr_t)dst_region, device, NULL, NULL, &uav_desc);
        CHECK(g_mock.write_resource_desc_calls == 1 && g_mock.last_write_resource_desc_count == 2 &&
                vkd3d_tls_has_non_temporal_writes && dst_region[0] != 0 && dst_region[16] != 0,
                "1O buffer UAV heap must batch 2 writes into 1 vkWriteResourceDescriptorsEXT + NT store (calls=%u cnt=%u)",
                g_mock.write_resource_desc_calls, g_mock.last_write_resource_desc_count);
        vkd3d_flush_non_temporal_writes();

        memset(&cbv_desc, 0, sizeof(cbv_desc));
        cbv_desc.BufferLocation = 0x90000000ull;
        cbv_desc.SizeInBytes = 256;
        memset(dst_region, 0, 64);
        mock_reset_counters();
        vkd3d_tls_has_non_temporal_writes = false;
        d3d12_desc_create_cbv_heap((vkd3d_cpu_descriptor_va_t)((uintptr_t)dst_region | 10u), device, &cbv_desc);
        CHECK(g_mock.write_resource_desc_calls == 1 && !vkd3d_tls_has_non_temporal_writes &&
                dst_region[16] != 0,
                "1O CPU-heap CBV must use cached fallback without noting NT write");
    }

    free(fake_rt_view.view);
    ID3D12GraphicsCommandList10_Release(iface);
    ID3D12CommandAllocator_Release(&alloc->ID3D12CommandAllocator_iface);
out_1o:
    if (rs)
        rs_test_release_root_signature(rs);
    destroy_test_device(device);
}

int main(void)
{
    test_concert_coalesced_fast_draw();
    test_mixed_constants_compute_and_rs_switch();
    test_slow_path_fallbacks_and_legacy();
    test_lean_reset_nt_barrier_and_blockers();
    test_fast_path_1g_noop_filters_and_descriptor_heaps();
    test_fast_path_1h_inline_churn_and_dispatch_mesh();
    test_fast_path_1i_mru_va_cache_and_dynamic_stride();
    test_fast_path_1j_copy_utils_and_vbo_addr1();
    test_fast_path_1l_dynamic_churn_topology_and_dispatch();
    test_fast_path_1m_stencil_root_va_and_vb_cache();
    test_fast_path_1n_copy_pure_heap_and_direct_va();
    test_fast_path_1o_vbo_align_fast_bind_inline_vb_ib_and_copy();

    if (failures)
    {
        fprintf(stderr, "fast_draw_push_data_test: %u failure(s) out of %u checks\n", failures, checks);
        return 1;
    }

    printf("fast_draw_push_data_test: PASS (%u checks)\n", checks);
    return 0;
}
