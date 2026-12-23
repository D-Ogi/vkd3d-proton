/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: LGPL-2.1-or-later
 *
 * Offline host unit tests for BD-572 (D3D12 Index Buffer Format vs Strip Cut Value):
 * - All 6 (R16_UINT, R32_UINT) x (DISABLED, 0xFFFF, 0xFFFFFFFF) combinations
 * - Ordering: vkCmdSetPrimitiveRestartIndexEXT strictly AFTER vkCmdBindIndexBuffer2KHR /
 *   vkCmdBindIndexBuffer3KHR (RADV resets primitive_restart_index on every index buffer bind)
 * - Same-format IB re-bind while R32_UINT + 0xFFFF is active
 * - Dynamic IASetIndexBufferStripCutValue transitions without IB re-bind (0xFFFF <-> 0xFFFFFFFF)
 * - Pipeline state switch and PSO reset transitions
 * - List vs strip topology transitions and DrawInstanced -> DrawIndexedInstanced sequence
 * - Graceful fallback when VK_EXT_primitive_restart_index is absent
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

    unsigned int bind_ib2_calls;
    unsigned int bind_ib3_calls;
    unsigned int last_bind_ib_seq;
    VkIndexType last_bind_index_type;
    VkBuffer last_bind_buffer;
    VkDeviceAddress last_bind_address;

    unsigned int set_restart_enable_calls;
    unsigned int last_restart_enable_seq;
    VkBool32 last_restart_enable;

    unsigned int set_restart_index_calls;
    unsigned int last_restart_index_seq;
    uint32_t last_restart_index;
    /* Simulated RADV state: BindIndexBuffer resets effective_restart_index to format default. */
    uint32_t effective_restart_index;

    unsigned int draw_calls;
    unsigned int draw_indexed_calls;
    unsigned int exec_dgc_calls;
    unsigned int last_exec_dgc_seq;
    VkBool32 restart_enable_at_dgc;
    uint32_t effective_restart_index_at_dgc;
} g_mock;

static void mock_reset(void)
{
    memset(&g_mock, 0, sizeof(g_mock));
    g_mock.next_handle = 0x5000u;
    g_mock.effective_restart_index = 0xffffffffu;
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

static void VKAPI_CALL mock_vkCmdBindPipeline(VkCommandBuffer cmd,
        VkPipelineBindPoint bindPoint, VkPipeline pipeline)
{
    (void)cmd; (void)bindPoint; (void)pipeline;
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

static void VKAPI_CALL mock_vkCmdSetPrimitiveRestartEnable(VkCommandBuffer cmd, VkBool32 enable)
{
    (void)cmd;
    g_mock.set_restart_enable_calls++;
    g_mock.last_restart_enable_seq = ++g_mock.seq;
    g_mock.last_restart_enable = enable;
}

static void VKAPI_CALL mock_vkCmdSetPrimitiveRestartIndexEXT(VkCommandBuffer cmd, uint32_t index)
{
    (void)cmd;
    g_mock.set_restart_index_calls++;
    g_mock.last_restart_index_seq = ++g_mock.seq;
    g_mock.last_restart_index = index;
    g_mock.effective_restart_index = index;
}

static void VKAPI_CALL mock_vkCmdBindIndexBuffer2KHR(VkCommandBuffer cmd, VkBuffer buffer,
        VkDeviceSize offset, VkDeviceSize size, VkIndexType indexType)
{
    (void)cmd; (void)offset; (void)size;
    g_mock.bind_ib2_calls++;
    g_mock.last_bind_ib_seq = ++g_mock.seq;
    g_mock.last_bind_index_type = indexType;
    g_mock.last_bind_buffer = buffer;
    /* Emulate RADV: radv_CmdBindIndexBuffer2 resets primitive_restart_index to format default. */
    g_mock.effective_restart_index = (indexType == VK_INDEX_TYPE_UINT16) ? 0xffffu : 0xffffffffu;
}

static void VKAPI_CALL mock_vkCmdBindIndexBuffer3KHR(VkCommandBuffer cmd,
        const VkBindIndexBuffer3InfoKHR *pInfo)
{
    (void)cmd;
    g_mock.bind_ib3_calls++;
    g_mock.last_bind_ib_seq = ++g_mock.seq;
    g_mock.last_bind_index_type = pInfo->indexType;
    g_mock.last_bind_address = pInfo->addressRange.address;
    /* Emulate RADV: radv_CmdBindIndexBuffer3KHR resets primitive_restart_index to format default. */
    g_mock.effective_restart_index = (pInfo->indexType == VK_INDEX_TYPE_UINT16) ? 0xffffu : 0xffffffffu;
}

static void VKAPI_CALL mock_vkCmdBeginRendering(VkCommandBuffer cmd, const VkRenderingInfo *pInfo)
{
    (void)cmd; (void)pInfo;
}

static void VKAPI_CALL mock_vkCmdEndRendering(VkCommandBuffer cmd)
{
    (void)cmd;
}

static void VKAPI_CALL mock_vkCmdDraw(VkCommandBuffer cmd, uint32_t vc, uint32_t ic,
        uint32_t fv, uint32_t fi)
{
    (void)cmd; (void)vc; (void)ic; (void)fv; (void)fi;
    g_mock.draw_calls++;
}

static void VKAPI_CALL mock_vkCmdDrawIndexed(VkCommandBuffer cmd, uint32_t ic, uint32_t inst,
        uint32_t fi, int32_t vo, uint32_t finst)
{
    (void)cmd; (void)ic; (void)inst; (void)fi; (void)vo; (void)finst;
    g_mock.draw_indexed_calls++;
}

static void VKAPI_CALL mock_vkGetGeneratedCommandsMemoryRequirementsEXT(VkDevice device,
        const VkGeneratedCommandsMemoryRequirementsInfoEXT *pInfo,
        VkMemoryRequirements2 *pMemoryRequirements)
{
    (void)device; (void)pInfo;
    memset(&pMemoryRequirements->memoryRequirements, 0, sizeof(pMemoryRequirements->memoryRequirements));
    pMemoryRequirements->memoryRequirements.size = 64;
    pMemoryRequirements->memoryRequirements.alignment = 16;
    pMemoryRequirements->memoryRequirements.memoryTypeBits = 1;
}

static void VKAPI_CALL mock_vkCmdExecuteGeneratedCommandsEXT(VkCommandBuffer cmd,
        VkBool32 isPreprocessed, const VkGeneratedCommandsInfoEXT *pGeneratedCommandsInfo)
{
    (void)cmd; (void)isPreprocessed; (void)pGeneratedCommandsInfo;
    g_mock.exec_dgc_calls++;
    g_mock.last_exec_dgc_seq = ++g_mock.seq;
    g_mock.restart_enable_at_dgc = g_mock.last_restart_enable;
    g_mock.effective_restart_index_at_dgc = g_mock.effective_restart_index;
}

static struct vkd3d_queue_family_info g_direct_qf;

static struct d3d12_device *create_mock_device(bool has_restart_index_ext, bool use_bda_bind)
{
    struct d3d12_device *device = calloc(1, sizeof(*device));

    device->refcount = 1;
    device->vk_device = (VkDevice)(uintptr_t)0x1111u;

    vkd3d_va_map_init(&device->memory_allocator.va_map);

    device->device_info.properties2.properties.limits.maxFramebufferWidth = 16384;
    device->device_info.properties2.properties.limits.maxFramebufferHeight = 16384;
    device->device_info.properties2.properties.limits.maxFramebufferLayers = 2048;
    device->vk_info.device_limits = device->device_info.properties2.properties.limits;

    device->vk_info.EXT_primitive_restart_index = has_restart_index_ext;
    device->device_info.primitive_restart_index_features.primitiveRestartIndex =
            has_restart_index_ext ? VK_TRUE : VK_FALSE;
    device->device_info.device_address_commands_features.deviceAddressCommands =
            use_bda_bind ? VK_TRUE : VK_FALSE;
    device->device_info.device_generated_commands_properties.maxIndirectSequenceCount = 1024;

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
    device->vk_procs.vkCmdSetPrimitiveTopology = mock_vkCmdSetPrimitiveTopology;
    device->vk_procs.vkCmdSetPrimitiveRestartEnable = mock_vkCmdSetPrimitiveRestartEnable;
    device->vk_procs.vkCmdSetPrimitiveRestartIndexEXT =
            has_restart_index_ext ? mock_vkCmdSetPrimitiveRestartIndexEXT : NULL;
    device->vk_procs.vkCmdBindIndexBuffer2KHR = mock_vkCmdBindIndexBuffer2KHR;
    device->vk_procs.vkCmdBindIndexBuffer3KHR = mock_vkCmdBindIndexBuffer3KHR;
    device->vk_procs.vkCmdBeginRendering = mock_vkCmdBeginRendering;
    device->vk_procs.vkCmdEndRendering = mock_vkCmdEndRendering;
    device->vk_procs.vkCmdDraw = mock_vkCmdDraw;
    device->vk_procs.vkCmdDrawIndexed = mock_vkCmdDrawIndexed;
    device->vk_procs.vkGetGeneratedCommandsMemoryRequirementsEXT =
            mock_vkGetGeneratedCommandsMemoryRequirementsEXT;
    device->vk_procs.vkCmdExecuteGeneratedCommandsEXT = mock_vkCmdExecuteGeneratedCommandsEXT;

    return device;
}

static void destroy_mock_device(struct d3d12_device *device)
{
    vkd3d_va_map_cleanup(&device->memory_allocator.va_map);
    free(device);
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

static void init_mock_pso(struct d3d12_pipeline_state *pso, struct d3d12_device *device,
        VkPipeline vk_pipe, D3D12_INDEX_BUFFER_STRIP_CUT_VALUE strip_cut, bool dynamic_strip_cut)
{
    extern CONST_VTBL struct ID3D12PipelineStateVtbl d3d12_pipeline_state_vtbl;

    memset(pso, 0, sizeof(*pso));
    pso->ID3D12PipelineState_iface.lpVtbl = &d3d12_pipeline_state_vtbl;
    pso->device = device;
    pso->pipeline_type = VKD3D_PIPELINE_TYPE_GRAPHICS;
    pso->graphics.pipeline = vk_pipe;
    pso->graphics.stage_flags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    pso->graphics.ms_desc.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    pso->graphics.index_buffer_strip_cut_value = strip_cut;
    pso->graphics.pipeline_dynamic_states = VKD3D_DYNAMIC_STATE_VIEWPORT |
            VKD3D_DYNAMIC_STATE_SCISSOR | VKD3D_DYNAMIC_STATE_TOPOLOGY;
    if (strip_cut != D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED || dynamic_strip_cut)
        pso->graphics.pipeline_dynamic_states |= VKD3D_DYNAMIC_STATE_PRIMITIVE_RESTART;
    if (dynamic_strip_cut)
        pso->graphics.explicit_dynamic_states |= VKD3D_DYNAMIC_STATE_PRIMITIVE_RESTART;
}

static void register_mock_ib(struct d3d12_device *device, struct vkd3d_unique_resource *res,
        VkBuffer vk_buf, VkDeviceAddress va, VkDeviceSize size)
{
    memset(res, 0, sizeof(*res));
    res->vk_buffer = vk_buf;
    res->va = va;
    res->size = size;
    vkd3d_va_map_insert(&device->memory_allocator.va_map, res);
}

static void test_six_combinations_and_ordering(bool use_bda_bind)
{
    struct d3d12_device *device;
    struct d3d12_command_allocator *alloc = NULL;
    struct d3d12_command_list *list;
    struct d3d12_pipeline_state pso_dyn, pso_ffff, pso_ffffffff, pso_disabled;
    struct vkd3d_unique_resource ib_res_a, ib_res_b;
    D3D12_INDEX_BUFFER_VIEW ibv_r16, ibv_r32_a, ibv_r32_b;
    const char *path = use_bda_bind ? "BindIndexBuffer3KHR" : "BindIndexBuffer2KHR";

    mock_reset();
    device = create_mock_device(true, use_bda_bind);
    list = create_mock_direct_list(device, &alloc);

    register_mock_ib(device, &ib_res_a, (VkBuffer)(uintptr_t)0x3001u, 0x10000000ull, 4096);
    register_mock_ib(device, &ib_res_b, (VkBuffer)(uintptr_t)0x3002u, 0x20000000ull, 4096);

    ibv_r16.BufferLocation = ib_res_a.va;
    ibv_r16.SizeInBytes = 256;
    ibv_r16.Format = DXGI_FORMAT_R16_UINT;

    ibv_r32_a.BufferLocation = ib_res_a.va;
    ibv_r32_a.SizeInBytes = 512;
    ibv_r32_a.Format = DXGI_FORMAT_R32_UINT;

    ibv_r32_b.BufferLocation = ib_res_b.va;
    ibv_r32_b.SizeInBytes = 512;
    ibv_r32_b.Format = DXGI_FORMAT_R32_UINT;

    init_mock_pso(&pso_dyn, device, (VkPipeline)(uintptr_t)0x9001u,
            D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED, true);
    init_mock_pso(&pso_ffff, device, (VkPipeline)(uintptr_t)0x9002u,
            D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_0xFFFF, false);
    init_mock_pso(&pso_ffffffff, device, (VkPipeline)(uintptr_t)0x9003u,
            D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_0xFFFFFFFF, false);
    init_mock_pso(&pso_disabled, device, (VkPipeline)(uintptr_t)0x9004u,
            D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED, false);

    ID3D12GraphicsCommandList10_SetPipelineState(&list->ID3D12GraphicsCommandList_iface,
            &pso_dyn.ID3D12PipelineState_iface);
    ID3D12GraphicsCommandList10_IASetPrimitiveTopology(&list->ID3D12GraphicsCommandList_iface,
            D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);

    /* 1. R16_UINT + DISABLED -> VK_FALSE */
    ID3D12GraphicsCommandList10_IASetIndexBuffer(&list->ID3D12GraphicsCommandList_iface, &ibv_r16);
    ID3D12GraphicsCommandList10_IASetIndexBufferStripCutValue(&list->ID3D12GraphicsCommandList_iface,
            D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED);
    ID3D12GraphicsCommandList10_DrawIndexedInstanced(&list->ID3D12GraphicsCommandList_iface, 4, 1, 0, 0, 0);
    CHECK(g_mock.last_restart_enable == VK_FALSE && g_mock.set_restart_index_calls == 0,
            "%s: R16_UINT + DISABLED must disable primitive restart", path);
    CHECK(use_bda_bind ? (g_mock.bind_ib3_calls == 1 && g_mock.bind_ib2_calls == 0)
                       : (g_mock.bind_ib2_calls == 1 && g_mock.bind_ib3_calls == 0),
            "%s: expected matching index buffer bind path", path);

    /* 2. R16_UINT + 0xFFFF -> VK_TRUE + 0xFFFF */
    ID3D12GraphicsCommandList10_IASetIndexBufferStripCutValue(&list->ID3D12GraphicsCommandList_iface,
            D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_0xFFFF);
    ID3D12GraphicsCommandList10_DrawIndexedInstanced(&list->ID3D12GraphicsCommandList_iface, 4, 1, 0, 0, 0);
    CHECK(g_mock.last_restart_enable == VK_TRUE && g_mock.effective_restart_index == 0xffffu,
            "%s: R16_UINT + 0xFFFF must enable restart with 0xFFFF", path);

    /* 3. R16_UINT + 0xFFFFFFFF -> VK_FALSE (0xFFFFFFFF cannot match 16-bit indices) */
    ID3D12GraphicsCommandList10_IASetIndexBufferStripCutValue(&list->ID3D12GraphicsCommandList_iface,
            D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_0xFFFFFFFF);
    ID3D12GraphicsCommandList10_DrawIndexedInstanced(&list->ID3D12GraphicsCommandList_iface, 4, 1, 0, 0, 0);
    CHECK(g_mock.last_restart_enable == VK_FALSE,
            "%s: R16_UINT + 0xFFFFFFFF must disable primitive restart", path);

    /* 4. R32_UINT + 0xFFFFFFFF -> VK_TRUE + 0xFFFFFFFF */
    ID3D12GraphicsCommandList10_IASetIndexBuffer(&list->ID3D12GraphicsCommandList_iface, &ibv_r32_a);
    ID3D12GraphicsCommandList10_DrawIndexedInstanced(&list->ID3D12GraphicsCommandList_iface, 4, 1, 0, 0, 0);
    CHECK(g_mock.last_restart_enable == VK_TRUE && g_mock.effective_restart_index == 0xffffffffu &&
            g_mock.last_restart_index_seq > g_mock.last_bind_ib_seq,
            "%s: R32_UINT + 0xFFFFFFFF must enable restart with 0xFFFFFFFF after IB bind", path);

    /* 5. R32_UINT + 0xFFFF (no IB re-bind) -> VK_TRUE + 0xFFFF */
    ID3D12GraphicsCommandList10_IASetIndexBufferStripCutValue(&list->ID3D12GraphicsCommandList_iface,
            D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_0xFFFF);
    ID3D12GraphicsCommandList10_DrawIndexedInstanced(&list->ID3D12GraphicsCommandList_iface, 4, 1, 0, 0, 0);
    CHECK(g_mock.last_restart_enable == VK_TRUE && g_mock.effective_restart_index == 0xffffu,
            "%s: R32_UINT + 0xFFFF must set restart index to 0xFFFF", path);

    /* Critical RADV ordering: re-binding another R32_UINT IB while 0xFFFF is active must
     * re-emit vkCmdSetPrimitiveRestartIndexEXT(0xFFFF) strictly AFTER BindIndexBuffer. */
    {
        unsigned int prev_bind_seq = g_mock.last_bind_ib_seq;
        unsigned int prev_idx_calls = g_mock.set_restart_index_calls;
        ID3D12GraphicsCommandList10_IASetIndexBuffer(&list->ID3D12GraphicsCommandList_iface, &ibv_r32_b);
        ID3D12GraphicsCommandList10_DrawIndexedInstanced(&list->ID3D12GraphicsCommandList_iface, 4, 1, 0, 0, 0);
        CHECK(g_mock.last_bind_ib_seq > prev_bind_seq &&
                g_mock.set_restart_index_calls > prev_idx_calls &&
                g_mock.last_restart_index_seq > g_mock.last_bind_ib_seq &&
                g_mock.effective_restart_index == 0xffffu,
                "%s: R32_UINT IB re-bind must re-emit SetPrimitiveRestartIndexEXT(0xFFFF) AFTER BindIndexBuffer", path);
    }

    /* Same-IB transition 0xFFFF -> 0xFFFFFFFF without IB re-bind must restore 0xFFFFFFFF. */
    ID3D12GraphicsCommandList10_IASetIndexBufferStripCutValue(&list->ID3D12GraphicsCommandList_iface,
            D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_0xFFFFFFFF);
    ID3D12GraphicsCommandList10_DrawIndexedInstanced(&list->ID3D12GraphicsCommandList_iface, 4, 1, 0, 0, 0);
    CHECK(g_mock.last_restart_enable == VK_TRUE && g_mock.effective_restart_index == 0xffffffffu,
            "%s: R32_UINT 0xFFFF -> 0xFFFFFFFF without IB re-bind must restore 0xFFFFFFFF", path);

    /* 6. R32_UINT + DISABLED -> VK_FALSE */
    ID3D12GraphicsCommandList10_IASetIndexBufferStripCutValue(&list->ID3D12GraphicsCommandList_iface,
            D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED);
    ID3D12GraphicsCommandList10_DrawIndexedInstanced(&list->ID3D12GraphicsCommandList_iface, 4, 1, 0, 0, 0);
    CHECK(g_mock.last_restart_enable == VK_FALSE,
            "%s: R32_UINT + DISABLED must disable primitive restart", path);

    /* PSO switch transitions: PSO(0xFFFF) -> PSO(0xFFFFFFFF) -> PSO(DISABLED) -> PSO(0xFFFF). */
    ID3D12GraphicsCommandList10_SetPipelineState(&list->ID3D12GraphicsCommandList_iface,
            &pso_ffff.ID3D12PipelineState_iface);
    ID3D12GraphicsCommandList10_DrawIndexedInstanced(&list->ID3D12GraphicsCommandList_iface, 4, 1, 0, 0, 0);
    CHECK(g_mock.last_restart_enable == VK_TRUE && g_mock.effective_restart_index == 0xffffu,
            "%s: PSO(0xFFFF) on R32_UINT must enable restart at 0xFFFF", path);

    ID3D12GraphicsCommandList10_SetPipelineState(&list->ID3D12GraphicsCommandList_iface,
            &pso_ffffffff.ID3D12PipelineState_iface);
    ID3D12GraphicsCommandList10_DrawIndexedInstanced(&list->ID3D12GraphicsCommandList_iface, 4, 1, 0, 0, 0);
    CHECK(g_mock.last_restart_enable == VK_TRUE && g_mock.effective_restart_index == 0xffffffffu,
            "%s: PSO(0xFFFFFFFF) on R32_UINT must enable restart at 0xFFFFFFFF", path);

    /* Switch IB from R32_UINT to R16_UINT under PSO(0xFFFFFFFF) -> must disable restart. */
    ID3D12GraphicsCommandList10_IASetIndexBuffer(&list->ID3D12GraphicsCommandList_iface, &ibv_r16);
    ID3D12GraphicsCommandList10_DrawIndexedInstanced(&list->ID3D12GraphicsCommandList_iface, 4, 1, 0, 0, 0);
    CHECK(g_mock.last_restart_enable == VK_FALSE,
            "%s: switching R32_UINT -> R16_UINT under PSO(0xFFFFFFFF) must disable restart", path);

    /* Switch PSO(0xFFFFFFFF) -> PSO(DISABLED, static) -> PSO(0xFFFF) with R32_UINT IB. */
    ID3D12GraphicsCommandList10_SetPipelineState(&list->ID3D12GraphicsCommandList_iface,
            &pso_disabled.ID3D12PipelineState_iface);
    ID3D12GraphicsCommandList10_IASetIndexBuffer(&list->ID3D12GraphicsCommandList_iface, &ibv_r32_a);
    ID3D12GraphicsCommandList10_DrawIndexedInstanced(&list->ID3D12GraphicsCommandList_iface, 4, 1, 0, 0, 0);
    ID3D12GraphicsCommandList10_SetPipelineState(&list->ID3D12GraphicsCommandList_iface,
            &pso_ffff.ID3D12PipelineState_iface);
    ID3D12GraphicsCommandList10_DrawIndexedInstanced(&list->ID3D12GraphicsCommandList_iface, 4, 1, 0, 0, 0);
    CHECK(g_mock.last_restart_enable == VK_TRUE && g_mock.effective_restart_index == 0xffffu,
            "%s: PSO(DISABLED) -> PSO(0xFFFF) on R32_UINT must re-enable restart at 0xFFFF", path);

    /* Non-strip topology (TRIANGLELIST) disables restart; back to TRIANGLESTRIP restores 0xFFFF. */
    ID3D12GraphicsCommandList10_IASetPrimitiveTopology(&list->ID3D12GraphicsCommandList_iface,
            D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    ID3D12GraphicsCommandList10_DrawIndexedInstanced(&list->ID3D12GraphicsCommandList_iface, 3, 1, 0, 0, 0);
    CHECK(g_mock.last_restart_enable == VK_FALSE,
            "%s: TRIANGLELIST must disable primitive restart", path);

    ID3D12GraphicsCommandList10_IASetPrimitiveTopology(&list->ID3D12GraphicsCommandList_iface,
            D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
    ID3D12GraphicsCommandList10_DrawIndexedInstanced(&list->ID3D12GraphicsCommandList_iface, 4, 1, 0, 0, 0);
    CHECK(g_mock.last_restart_enable == VK_TRUE && g_mock.effective_restart_index == 0xffffu,
            "%s: returning to TRIANGLESTRIP must restore restart at 0xFFFF", path);

    /* DrawInstanced (non-indexed) between IASetIndexBuffer(R32_UINT) and DrawIndexedInstanced:
     * BindIndexBuffer happens on DrawIndexedInstanced, and SetPrimitiveRestartIndexEXT(0xFFFF)
     * must STILL follow that BindIndexBuffer! */
    {
        unsigned int prev_bind_seq = g_mock.last_bind_ib_seq;
        ID3D12GraphicsCommandList10_IASetIndexBuffer(&list->ID3D12GraphicsCommandList_iface, &ibv_r32_b);
        ID3D12GraphicsCommandList10_DrawInstanced(&list->ID3D12GraphicsCommandList_iface, 3, 1, 0, 0);
        ID3D12GraphicsCommandList10_DrawIndexedInstanced(&list->ID3D12GraphicsCommandList_iface, 4, 1, 0, 0, 0);
        CHECK(g_mock.last_bind_ib_seq > prev_bind_seq &&
                g_mock.last_restart_index_seq > g_mock.last_bind_ib_seq &&
                g_mock.effective_restart_index == 0xffffu,
                "%s: DrawInstanced before DrawIndexedInstanced must still emit 0xFFFF AFTER BindIndexBuffer", path);
    }

    /* PSO reset: dynamic override via IASetIndexBufferStripCutValue then re-bind same PSO. */
    ID3D12GraphicsCommandList10_SetPipelineState(&list->ID3D12GraphicsCommandList_iface,
            &pso_dyn.ID3D12PipelineState_iface);
    ID3D12GraphicsCommandList10_IASetIndexBufferStripCutValue(&list->ID3D12GraphicsCommandList_iface,
            D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_0xFFFF);
    ID3D12GraphicsCommandList10_DrawIndexedInstanced(&list->ID3D12GraphicsCommandList_iface, 4, 1, 0, 0, 0);
    CHECK(g_mock.last_restart_enable == VK_TRUE && g_mock.effective_restart_index == 0xffffu,
            "%s: dynamic override to 0xFFFF works", path);
    ID3D12GraphicsCommandList10_SetPipelineState(&list->ID3D12GraphicsCommandList_iface,
            &pso_dyn.ID3D12PipelineState_iface);
    ID3D12GraphicsCommandList10_DrawIndexedInstanced(&list->ID3D12GraphicsCommandList_iface, 4, 1, 0, 0, 0);
    CHECK(g_mock.last_restart_enable == VK_FALSE,
            "%s: re-binding same PSO must reset dynamic strip cut value back to PSO default (DISABLED)", path);

    ID3D12GraphicsCommandList10_Release(&list->ID3D12GraphicsCommandList_iface);
    ID3D12CommandAllocator_Release(&alloc->ID3D12CommandAllocator_iface);
    vkd3d_va_map_remove(&device->memory_allocator.va_map, &ib_res_a);
    vkd3d_va_map_remove(&device->memory_allocator.va_map, &ib_res_b);
    destroy_mock_device(device);
}

static void test_fallback_without_extension(void)
{
    struct d3d12_device *device;
    struct d3d12_command_allocator *alloc = NULL;
    struct d3d12_command_list *list;
    struct d3d12_pipeline_state pso_dyn;
    struct vkd3d_unique_resource ib_res;
    D3D12_INDEX_BUFFER_VIEW ibv_r16, ibv_r32;

    mock_reset();
    device = create_mock_device(false, false);
    list = create_mock_direct_list(device, &alloc);

    register_mock_ib(device, &ib_res, (VkBuffer)(uintptr_t)0x3010u, 0x30000000ull, 4096);
    ibv_r16.BufferLocation = ib_res.va;
    ibv_r16.SizeInBytes = 256;
    ibv_r16.Format = DXGI_FORMAT_R16_UINT;
    ibv_r32.BufferLocation = ib_res.va;
    ibv_r32.SizeInBytes = 512;
    ibv_r32.Format = DXGI_FORMAT_R32_UINT;

    init_mock_pso(&pso_dyn, device, (VkPipeline)(uintptr_t)0x9010u,
            D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED, true);

    ID3D12GraphicsCommandList10_SetPipelineState(&list->ID3D12GraphicsCommandList_iface,
            &pso_dyn.ID3D12PipelineState_iface);
    ID3D12GraphicsCommandList10_IASetPrimitiveTopology(&list->ID3D12GraphicsCommandList_iface,
            D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);

    /* R16_UINT + 0xFFFF -> VK_TRUE (no EXT call) */
    ID3D12GraphicsCommandList10_IASetIndexBuffer(&list->ID3D12GraphicsCommandList_iface, &ibv_r16);
    ID3D12GraphicsCommandList10_IASetIndexBufferStripCutValue(&list->ID3D12GraphicsCommandList_iface,
            D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_0xFFFF);
    ID3D12GraphicsCommandList10_DrawIndexedInstanced(&list->ID3D12GraphicsCommandList_iface, 4, 1, 0, 0, 0);
    CHECK(g_mock.last_restart_enable == VK_TRUE && g_mock.set_restart_index_calls == 0,
            "Fallback: R16_UINT + 0xFFFF enables restart without EXT call");

    /* R16_UINT + 0xFFFFFFFF -> VK_FALSE (still works without EXT!) */
    ID3D12GraphicsCommandList10_IASetIndexBufferStripCutValue(&list->ID3D12GraphicsCommandList_iface,
            D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_0xFFFFFFFF);
    ID3D12GraphicsCommandList10_DrawIndexedInstanced(&list->ID3D12GraphicsCommandList_iface, 4, 1, 0, 0, 0);
    CHECK(g_mock.last_restart_enable == VK_FALSE && g_mock.set_restart_index_calls == 0,
            "Fallback: R16_UINT + 0xFFFFFFFF disables restart without EXT");

    /* R32_UINT + 0xFFFFFFFF -> VK_TRUE (no EXT call) */
    ID3D12GraphicsCommandList10_IASetIndexBuffer(&list->ID3D12GraphicsCommandList_iface, &ibv_r32);
    ID3D12GraphicsCommandList10_DrawIndexedInstanced(&list->ID3D12GraphicsCommandList_iface, 4, 1, 0, 0, 0);
    CHECK(g_mock.last_restart_enable == VK_TRUE && g_mock.set_restart_index_calls == 0,
            "Fallback: R32_UINT + 0xFFFFFFFF enables restart without EXT call");

    /* R32_UINT + 0xFFFF -> graceful fallback to VK_FALSE, zero NULL deref */
    ID3D12GraphicsCommandList10_IASetIndexBufferStripCutValue(&list->ID3D12GraphicsCommandList_iface,
            D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_0xFFFF);
    ID3D12GraphicsCommandList10_DrawIndexedInstanced(&list->ID3D12GraphicsCommandList_iface, 4, 1, 0, 0, 0);
    CHECK(g_mock.last_restart_enable == VK_FALSE && g_mock.set_restart_index_calls == 0,
            "Fallback: R32_UINT + 0xFFFF disables restart safely without EXT");

    ID3D12GraphicsCommandList10_Release(&list->ID3D12GraphicsCommandList_iface);
    ID3D12CommandAllocator_Release(&alloc->ID3D12CommandAllocator_iface);
    vkd3d_va_map_remove(&device->memory_allocator.va_map, &ib_res);
    destroy_mock_device(device);
}

static void test_dgc_and_null_ib_strip_cut(void)
{
    extern CONST_VTBL struct ID3D12CommandSignatureVtbl d3d12_command_signature_vtbl;
    extern CONST_VTBL struct ID3D12Resource2Vtbl d3d12_resource_vtbl;
    struct d3d12_device *device;
    struct d3d12_command_allocator *alloc = NULL;
    struct d3d12_command_list *list;
    struct d3d12_pipeline_state pso_ffff, pso_ffffffff;
    struct vkd3d_unique_resource ib_res;
    struct d3d12_resource arg_buf;
    struct d3d12_command_signature sig_draw_indexed, sig_ibv_draw_indexed;
    struct vkd3d_scratch_buffer dgc_scratch;
    D3D12_INDIRECT_ARGUMENT_DESC arg_draw_indexed[1];
    D3D12_INDIRECT_ARGUMENT_DESC arg_ibv_draw_indexed[2];
    D3D12_INDEX_BUFFER_VIEW ibv_r16, ibv_r32;

    mock_reset();
    device = create_mock_device(true, false);
    list = create_mock_direct_list(device, &alloc);

    memset(&dgc_scratch, 0, sizeof(dgc_scratch));
    dgc_scratch.allocation.resource.vk_buffer = (VkBuffer)(uintptr_t)0x3099u;
    dgc_scratch.allocation.resource.va = 0x60000000ull;
    dgc_scratch.allocation.resource.size = 4096;
    dgc_scratch.allocation.device_allocation.vk_memory_type = 0;
    alloc->scratch_pools[VKD3D_SCRATCH_POOL_KIND_INDIRECT_PREPROCESS].scratch_buffers = &dgc_scratch;
    alloc->scratch_pools[VKD3D_SCRATCH_POOL_KIND_INDIRECT_PREPROCESS].scratch_buffer_count = 1;
    alloc->scratch_pools[VKD3D_SCRATCH_POOL_KIND_INDIRECT_PREPROCESS].scratch_buffers_size = 1;

    register_mock_ib(device, &ib_res, (VkBuffer)(uintptr_t)0x3020u, 0x40000000ull, 4096);
    ibv_r16.BufferLocation = ib_res.va;
    ibv_r16.SizeInBytes = 256;
    ibv_r16.Format = DXGI_FORMAT_R16_UINT;
    ibv_r32.BufferLocation = ib_res.va;
    ibv_r32.SizeInBytes = 512;
    ibv_r32.Format = DXGI_FORMAT_R32_UINT;

    memset(&arg_buf, 0, sizeof(arg_buf));
    arg_buf.ID3D12Resource_iface.lpVtbl = &d3d12_resource_vtbl;
    arg_buf.desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    arg_buf.desc.Width = 4096;
    arg_buf.res.vk_buffer = (VkBuffer)(uintptr_t)0x3021u;
    arg_buf.res.va = 0x50000000ull;

    init_mock_pso(&pso_ffff, device, (VkPipeline)(uintptr_t)0x9020u,
            D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_0xFFFF, false);
    init_mock_pso(&pso_ffffffff, device, (VkPipeline)(uintptr_t)0x9021u,
            D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_0xFFFFFFFF, false);

    memset(arg_draw_indexed, 0, sizeof(arg_draw_indexed));
    arg_draw_indexed[0].Type = D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED;
    memset(&sig_draw_indexed, 0, sizeof(sig_draw_indexed));
    sig_draw_indexed.ID3D12CommandSignature_iface.lpVtbl = &d3d12_command_signature_vtbl;
    sig_draw_indexed.pipeline_type = VKD3D_PIPELINE_TYPE_GRAPHICS;
    sig_draw_indexed.requires_state_template = true;
    sig_draw_indexed.desc.ByteStride = sizeof(D3D12_DRAW_INDEXED_ARGUMENTS);
    sig_draw_indexed.desc.NumArgumentDescs = 1;
    sig_draw_indexed.desc.pArgumentDescs = arg_draw_indexed;
    sig_draw_indexed.state_template.dgc.stride = sig_draw_indexed.desc.ByteStride;
    sig_draw_indexed.state_template.dgc.layout_implicit = (VkIndirectCommandsLayoutEXT)(uintptr_t)0x9901u;

    memset(arg_ibv_draw_indexed, 0, sizeof(arg_ibv_draw_indexed));
    arg_ibv_draw_indexed[0].Type = D3D12_INDIRECT_ARGUMENT_TYPE_INDEX_BUFFER_VIEW;
    arg_ibv_draw_indexed[1].Type = D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED;
    memset(&sig_ibv_draw_indexed, 0, sizeof(sig_ibv_draw_indexed));
    sig_ibv_draw_indexed.ID3D12CommandSignature_iface.lpVtbl = &d3d12_command_signature_vtbl;
    sig_ibv_draw_indexed.pipeline_type = VKD3D_PIPELINE_TYPE_GRAPHICS;
    sig_ibv_draw_indexed.requires_state_template = true;
    sig_ibv_draw_indexed.desc.ByteStride = sizeof(D3D12_INDEX_BUFFER_VIEW) + sizeof(D3D12_DRAW_INDEXED_ARGUMENTS);
    sig_ibv_draw_indexed.desc.NumArgumentDescs = 2;
    sig_ibv_draw_indexed.desc.pArgumentDescs = arg_ibv_draw_indexed;
    sig_ibv_draw_indexed.state_template.dgc.stride = sig_ibv_draw_indexed.desc.ByteStride;
    sig_ibv_draw_indexed.state_template.dgc.layout_implicit = (VkIndirectCommandsLayoutEXT)(uintptr_t)0x9902u;

    /* 1. Fresh command list (NULL CPU IB) + PSO(0xFFFFFFFF) + DGC ExecuteIndirect with IBV token
     * (require_ibo_update == true): must NOT disable primitive restart to VK_FALSE! */
    ID3D12GraphicsCommandList10_SetPipelineState(&list->ID3D12GraphicsCommandList_iface,
            &pso_ffffffff.ID3D12PipelineState_iface);
    ID3D12GraphicsCommandList10_IASetPrimitiveTopology(&list->ID3D12GraphicsCommandList_iface,
            D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
    ID3D12GraphicsCommandList10_ExecuteIndirect(&list->ID3D12GraphicsCommandList_iface,
            &sig_ibv_draw_indexed.ID3D12CommandSignature_iface, 1,
            (ID3D12Resource *)&arg_buf.ID3D12Resource_iface, 0, NULL, 0);
    d3d12_command_list_flush_dgc_batch_draws(list);
    CHECK(g_mock.exec_dgc_calls == 1 &&
            g_mock.restart_enable_at_dgc == VK_TRUE &&
            g_mock.effective_restart_index_at_dgc == 0xffffffffu,
            "DGC require_ibo_update=true with NULL CPU IB + 0xFFFFFFFF must keep restart enabled at 0xFFFFFFFF");

    /* 2. DGC ExecuteIndirect without IBV token (require_ibo_update == false) + R32_UINT + 0xFFFF:
     * must bind IB and emit vkCmdSetPrimitiveRestartIndexEXT(0xFFFF) strictly AFTER BindIndexBuffer
     * and BEFORE vkCmdExecuteGeneratedCommandsEXT. */
    {
        unsigned int prev_bind_seq = g_mock.last_bind_ib_seq;
        ID3D12GraphicsCommandList10_SetPipelineState(&list->ID3D12GraphicsCommandList_iface,
                &pso_ffff.ID3D12PipelineState_iface);
        ID3D12GraphicsCommandList10_IASetPrimitiveTopology(&list->ID3D12GraphicsCommandList_iface,
                D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
        ID3D12GraphicsCommandList10_IASetIndexBuffer(&list->ID3D12GraphicsCommandList_iface, &ibv_r32);
        ID3D12GraphicsCommandList10_ExecuteIndirect(&list->ID3D12GraphicsCommandList_iface,
                &sig_draw_indexed.ID3D12CommandSignature_iface, 1,
                (ID3D12Resource *)&arg_buf.ID3D12Resource_iface, 0, NULL, 0);
        d3d12_command_list_flush_dgc_batch_draws(list);
        CHECK(g_mock.exec_dgc_calls == 2 &&
                g_mock.last_bind_ib_seq > prev_bind_seq &&
                g_mock.last_restart_index_seq > g_mock.last_bind_ib_seq &&
                g_mock.last_exec_dgc_seq > g_mock.last_restart_index_seq &&
                g_mock.restart_enable_at_dgc == VK_TRUE &&
                g_mock.effective_restart_index_at_dgc == 0xffffu,
                "DGC require_ibo_update=false + R32_UINT + 0xFFFF must emit 0xFFFF strictly between BindIB and DGC");
    }

    /* 3. clear_signature_state after DGC with IBV token must reset index buffer metadata and dirty PRIMITIVE_RESTART. */
    ID3D12GraphicsCommandList10_SetPipelineState(&list->ID3D12GraphicsCommandList_iface,
            &pso_ffffffff.ID3D12PipelineState_iface);
    ID3D12GraphicsCommandList10_IASetIndexBuffer(&list->ID3D12GraphicsCommandList_iface, &ibv_r32);
    ID3D12GraphicsCommandList10_ExecuteIndirect(&list->ID3D12GraphicsCommandList_iface,
            &sig_ibv_draw_indexed.ID3D12CommandSignature_iface, 1,
            (ID3D12Resource *)&arg_buf.ID3D12Resource_iface, 0, NULL, 0);
    CHECK(list->index_buffer.buffer == VK_NULL_HANDLE &&
            list->index_buffer.dxgi_format == DXGI_FORMAT_UNKNOWN &&
            list->index_buffer.vk_type == VK_INDEX_TYPE_UINT16 &&
            (list->dynamic_state.dirty_flags & VKD3D_DYNAMIC_STATE_PRIMITIVE_RESTART),
            "clear_signature_state must reset index_buffer metadata and dirty PRIMITIVE_RESTART");
    d3d12_command_list_flush_dgc_batch_draws(list);

    /* 4. IASetIndexBuffer(NULL) + 0xFFFFFFFF keeps restart enabled, while R16_UINT + 0xFFFFFFFF disables it. */
    ID3D12GraphicsCommandList10_IASetIndexBuffer(&list->ID3D12GraphicsCommandList_iface, &ibv_r16);
    ID3D12GraphicsCommandList10_DrawIndexedInstanced(&list->ID3D12GraphicsCommandList_iface, 4, 1, 0, 0, 0);
    CHECK(g_mock.last_restart_enable == VK_FALSE,
            "Bound R16_UINT + 0xFFFFFFFF must disable primitive restart");
    ID3D12GraphicsCommandList10_IASetIndexBuffer(&list->ID3D12GraphicsCommandList_iface, NULL);
    ID3D12GraphicsCommandList10_DrawInstanced(&list->ID3D12GraphicsCommandList_iface, 4, 1, 0, 0);
    CHECK(g_mock.last_restart_enable == VK_TRUE && g_mock.effective_restart_index == 0xffffffffu,
            "IASetIndexBuffer(NULL) + 0xFFFFFFFF must keep primitive restart enabled at 0xFFFFFFFF");

    alloc->scratch_pools[VKD3D_SCRATCH_POOL_KIND_INDIRECT_PREPROCESS].scratch_buffers = NULL;
    alloc->scratch_pools[VKD3D_SCRATCH_POOL_KIND_INDIRECT_PREPROCESS].scratch_buffer_count = 0;
    alloc->scratch_pools[VKD3D_SCRATCH_POOL_KIND_INDIRECT_PREPROCESS].scratch_buffers_size = 0;
    ID3D12GraphicsCommandList10_Release(&list->ID3D12GraphicsCommandList_iface);
    ID3D12CommandAllocator_Release(&alloc->ID3D12CommandAllocator_iface);
    vkd3d_va_map_remove(&device->memory_allocator.va_map, &ib_res);
    destroy_mock_device(device);
}

static void test_no_redundant_dirty_when_disabled_or_non_strip(void)
{
    struct d3d12_device *device;
    struct d3d12_command_allocator *alloc = NULL;
    struct d3d12_command_list *list;
    struct d3d12_pipeline_state pso_disabled, pso_dyn, pso_ffff;
    struct vkd3d_unique_resource ib_res_a, ib_res_b;
    D3D12_INDEX_BUFFER_VIEW ibv_r16, ibv_r32_a, ibv_r32_b;
    unsigned int prev_enable_calls, prev_index_calls;

    mock_reset();
    device = create_mock_device(true, false);
    list = create_mock_direct_list(device, &alloc);

    register_mock_ib(device, &ib_res_a, (VkBuffer)(uintptr_t)0x3051u, 0x70000000ull, 4096);
    register_mock_ib(device, &ib_res_b, (VkBuffer)(uintptr_t)0x3052u, 0x80000000ull, 4096);

    ibv_r16.BufferLocation = ib_res_a.va;
    ibv_r16.SizeInBytes = 256;
    ibv_r16.Format = DXGI_FORMAT_R16_UINT;

    ibv_r32_a.BufferLocation = ib_res_a.va;
    ibv_r32_a.SizeInBytes = 512;
    ibv_r32_a.Format = DXGI_FORMAT_R32_UINT;

    ibv_r32_b.BufferLocation = ib_res_b.va;
    ibv_r32_b.SizeInBytes = 512;
    ibv_r32_b.Format = DXGI_FORMAT_R32_UINT;

    init_mock_pso(&pso_disabled, device, (VkPipeline)(uintptr_t)0x9050u,
            D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED, false);
    init_mock_pso(&pso_dyn, device, (VkPipeline)(uintptr_t)0x9051u,
            D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED, true);
    init_mock_pso(&pso_ffff, device, (VkPipeline)(uintptr_t)0x9052u,
            D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_0xFFFF, false);

    /* 1. Static DISABLED PSO + TRIANGLESTRIP: IB binds must not dirty PRIMITIVE_RESTART. */
    ID3D12GraphicsCommandList10_SetPipelineState(&list->ID3D12GraphicsCommandList_iface,
            &pso_disabled.ID3D12PipelineState_iface);
    ID3D12GraphicsCommandList10_IASetPrimitiveTopology(&list->ID3D12GraphicsCommandList_iface,
            D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
    ID3D12GraphicsCommandList10_IASetIndexBuffer(&list->ID3D12GraphicsCommandList_iface, &ibv_r16);
    ID3D12GraphicsCommandList10_DrawIndexedInstanced(&list->ID3D12GraphicsCommandList_iface, 4, 1, 0, 0, 0);

    prev_enable_calls = g_mock.set_restart_enable_calls;
    ID3D12GraphicsCommandList10_IASetIndexBuffer(&list->ID3D12GraphicsCommandList_iface, &ibv_r32_a);
    CHECK((list->dynamic_state.dirty_flags & VKD3D_DYNAMIC_STATE_PRIMITIVE_RESTART) == 0,
            "Static DISABLED PSO: IASetIndexBuffer must not dirty PRIMITIVE_RESTART");
    ID3D12GraphicsCommandList10_DrawIndexedInstanced(&list->ID3D12GraphicsCommandList_iface, 4, 1, 0, 0, 0);
    CHECK(g_mock.set_restart_enable_calls == prev_enable_calls,
            "Static DISABLED PSO: DrawIndexedInstanced must not emit redundant SetPrimitiveRestartEnable");

    /* 2. Dynamic strip-cut PSO currently DISABLED + TRIANGLESTRIP: IB rebinds must emit zero extra calls. */
    ID3D12GraphicsCommandList10_SetPipelineState(&list->ID3D12GraphicsCommandList_iface,
            &pso_dyn.ID3D12PipelineState_iface);
    ID3D12GraphicsCommandList10_DrawIndexedInstanced(&list->ID3D12GraphicsCommandList_iface, 4, 1, 0, 0, 0);
    prev_enable_calls = g_mock.set_restart_enable_calls;
    prev_index_calls = g_mock.set_restart_index_calls;
    ID3D12GraphicsCommandList10_IASetIndexBuffer(&list->ID3D12GraphicsCommandList_iface, &ibv_r32_b);
    CHECK((list->dynamic_state.dirty_flags & VKD3D_DYNAMIC_STATE_PRIMITIVE_RESTART) == 0,
            "Dynamic DISABLED PSO: IASetIndexBuffer must not dirty PRIMITIVE_RESTART");
    ID3D12GraphicsCommandList10_DrawIndexedInstanced(&list->ID3D12GraphicsCommandList_iface, 4, 1, 0, 0, 0);
    CHECK(g_mock.set_restart_enable_calls == prev_enable_calls &&
            g_mock.set_restart_index_calls == prev_index_calls,
            "Dynamic DISABLED PSO: IB rebind must not emit redundant SetPrimitiveRestartEnable/Index");

    /* 3. Active 0xFFFF PSO with TRIANGLELIST (non-strip): IB rebinds skip restart updates,
     * and switching back to TRIANGLESTRIP restores VK_TRUE + 0xFFFF. */
    ID3D12GraphicsCommandList10_SetPipelineState(&list->ID3D12GraphicsCommandList_iface,
            &pso_ffff.ID3D12PipelineState_iface);
    ID3D12GraphicsCommandList10_IASetPrimitiveTopology(&list->ID3D12GraphicsCommandList_iface,
            D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    ID3D12GraphicsCommandList10_DrawIndexedInstanced(&list->ID3D12GraphicsCommandList_iface, 3, 1, 0, 0, 0);
    CHECK(g_mock.last_restart_enable == VK_FALSE, "PSO(0xFFFF) + TRIANGLELIST disables restart");
    prev_enable_calls = g_mock.set_restart_enable_calls;
    prev_index_calls = g_mock.set_restart_index_calls;
    ID3D12GraphicsCommandList10_IASetIndexBuffer(&list->ID3D12GraphicsCommandList_iface, &ibv_r32_a);
    CHECK((list->dynamic_state.dirty_flags & VKD3D_DYNAMIC_STATE_PRIMITIVE_RESTART) == 0,
            "PSO(0xFFFF) + TRIANGLELIST: IASetIndexBuffer must not dirty PRIMITIVE_RESTART");
    ID3D12GraphicsCommandList10_DrawIndexedInstanced(&list->ID3D12GraphicsCommandList_iface, 3, 1, 0, 0, 0);
    CHECK(g_mock.set_restart_enable_calls == prev_enable_calls &&
            g_mock.set_restart_index_calls == prev_index_calls,
            "PSO(0xFFFF) + TRIANGLELIST: IB rebind must not emit redundant restart calls");
    ID3D12GraphicsCommandList10_IASetPrimitiveTopology(&list->ID3D12GraphicsCommandList_iface,
            D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
    ID3D12GraphicsCommandList10_DrawIndexedInstanced(&list->ID3D12GraphicsCommandList_iface, 4, 1, 0, 0, 0);
    CHECK(g_mock.last_restart_enable == VK_TRUE && g_mock.effective_restart_index == 0xffffu,
            "PSO(0xFFFF): switching back to TRIANGLESTRIP after non-strip IB rebind must restore 0xFFFF");

    ID3D12GraphicsCommandList10_Release(&list->ID3D12GraphicsCommandList_iface);
    ID3D12CommandAllocator_Release(&alloc->ID3D12CommandAllocator_iface);
    vkd3d_va_map_remove(&device->memory_allocator.va_map, &ib_res_a);
    vkd3d_va_map_remove(&device->memory_allocator.va_map, &ib_res_b);
    destroy_mock_device(device);
}

int main(void)
{
    test_six_combinations_and_ordering(false);
    test_six_combinations_and_ordering(true);
    test_fallback_without_extension();
    test_dgc_and_null_ib_strip_cut();
    test_no_redundant_dirty_when_disabled_or_non_strip();

    printf("strip_cut_test: %u checks, %u failures\n", checks, failures);
    return failures ? 1 : 0;
}
