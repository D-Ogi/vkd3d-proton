/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: LGPL-2.1-or-later
 *
 * Offline host unit tests for Batch 17 G5 vkd3d-proton fixes (no GPU required):
 * 1. Programmable Sample Positions Tier 1 (caps, dynamic states, SetSamplePositions,
 *    BD-492 center-pattern preservation, ClearState reset, depth-stencil barrier pNext).
 * 2. View Instancing (bundle ViewInstanceMask non-inheritance + leakage, non-graphics
 *    pipeline guard in SetViewInstanceMask).
 * 3. Resource Serialization deferred-clear flushes (ResourceBarrier COMMON,
 *    CopyResource, CopyTextureRegion).
 * 4. UMH Reserved Resource CopyTiles hardening (NumTiles == 0, invalid tile index,
 *    packed-mip tile guard).
 * 5. SW VRS Tier 1 Contract Plumbing (Rev 2 layout, provenance modes, UAV/DSV-only
 *    VRS dynamic state, Tier 1 combiner clamping).
 */
#define VKD3D_DBG_CHANNEL VKD3D_DBG_CHANNEL_API

#include "../vkd3d/vkd3d_private.h"
#include "vkd3d_bc250_vrs.h"
#include "bc250_vkd3d_engine.h"

#include <math.h>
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

struct vkd3d_adapter_caps
{
    struct d3d12_device *device;
};

uint32_t d3d12_graphics_pipeline_state_get_dynamic_state_flags(struct d3d12_pipeline_state *state,
        const struct vkd3d_pipeline_key *key);
void vkd3d_fragment_output_pipeline_desc_init(struct vkd3d_fragment_output_pipeline_desc *desc,
        struct d3d12_pipeline_state *state, const struct vkd3d_format *dsv_format,
        uint32_t dynamic_view_mask, uint32_t dynamic_state_flags);

static struct
{
    uint64_t next_handle;
    unsigned int seq;

    unsigned int set_sl_enable_calls;
    VkBool32 last_sl_enable;

    unsigned int set_sl_calls;
    VkSampleLocationsInfoEXT last_sl_info;
    VkSampleLocationEXT last_sl_locs[VKD3D_MAX_SAMPLE_LOCATIONS];

    unsigned int set_rast_samples_calls;
    VkSampleCountFlagBits last_rast_samples;

    unsigned int bind_pipeline_calls;
    unsigned int draw_calls;
    unsigned int begin_rendering_calls;
    unsigned int last_begin_rendering_seq;
    unsigned int end_rendering_calls;
    unsigned int rendering_depth;
    unsigned int max_rendering_depth;
    bool barrier_while_rendering;

    unsigned int barrier_calls;
    unsigned int last_barrier_seq;
    VkPipelineStageFlags2 last_barrier_src_stage;
    VkAccessFlags2 last_barrier_src_access;
    VkPipelineStageFlags2 last_barrier_dst_stage;
    VkAccessFlags2 last_barrier_dst_access;
    bool last_barrier_had_sl_pnext;
    VkSampleLocationsInfoEXT last_barrier_sl_info;
    VkSampleLocationEXT last_barrier_sl_locs[VKD3D_MAX_SAMPLE_LOCATIONS];

    unsigned int copy_image_calls;
    unsigned int last_copy_image_seq;
    unsigned int copy_image_to_buf_calls;
    unsigned int copy_buf_to_image_calls;

    unsigned int wbi_op_count;
    struct
    {
        bool is_marker;
        VkPipelineStageFlagBits stage;
        VkBuffer buffer;
        VkDeviceSize offset;
        VkDeviceSize size;
        uint32_t values[VKD3D_MAX_WBI_BATCH_SIZE];
    } wbi_ops[VKD3D_MAX_WBI_BATCH_SIZE + 8];
} g_mock;

static void mock_reset(void)
{
    memset(&g_mock, 0, sizeof(g_mock));
    g_mock.next_handle = 0x5000u;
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
    g_mock.bind_pipeline_calls++;
}

static void VKAPI_CALL mock_vkCmdSetViewportWithCountEXT(VkCommandBuffer cmd,
        uint32_t count, const VkViewport *viewports)
{
    (void)cmd; (void)count; (void)viewports;
}

static void VKAPI_CALL mock_vkCmdSetScissorWithCountEXT(VkCommandBuffer cmd,
        uint32_t count, const VkRect2D *scissors)
{
    (void)cmd; (void)count; (void)scissors;
}

static void VKAPI_CALL mock_vkCmdSetPrimitiveTopologyEXT(VkCommandBuffer cmd, VkPrimitiveTopology topo)
{
    (void)cmd; (void)topo;
}

static void VKAPI_CALL mock_vkCmdSetRasterizationSamplesEXT(VkCommandBuffer cmd,
        VkSampleCountFlagBits samples)
{
    (void)cmd;
    g_mock.set_rast_samples_calls++;
    g_mock.last_rast_samples = samples;
}

static void VKAPI_CALL mock_vkCmdSetSampleLocationsEnableEXT(VkCommandBuffer cmd, VkBool32 enable)
{
    (void)cmd;
    g_mock.set_sl_enable_calls++;
    g_mock.last_sl_enable = enable;
}

static void VKAPI_CALL mock_vkCmdSetSampleLocationsEXT(VkCommandBuffer cmd,
        const VkSampleLocationsInfoEXT *pInfo)
{
    (void)cmd;
    g_mock.set_sl_calls++;
    g_mock.last_sl_info = *pInfo;
    if (pInfo->pSampleLocations && pInfo->sampleLocationsCount <= VKD3D_MAX_SAMPLE_LOCATIONS)
    {
        memcpy(g_mock.last_sl_locs, pInfo->pSampleLocations,
                pInfo->sampleLocationsCount * sizeof(VkSampleLocationEXT));
    }
}

static void VKAPI_CALL mock_vkCmdBeginRendering(VkCommandBuffer cmd, const VkRenderingInfo *pInfo)
{
    (void)cmd; (void)pInfo;
    g_mock.begin_rendering_calls++;
    g_mock.last_begin_rendering_seq = ++g_mock.seq;
    g_mock.rendering_depth++;
    if (g_mock.rendering_depth > g_mock.max_rendering_depth)
        g_mock.max_rendering_depth = g_mock.rendering_depth;
}

static void VKAPI_CALL mock_vkCmdEndRendering(VkCommandBuffer cmd)
{
    (void)cmd;
    g_mock.end_rendering_calls++;
    if (g_mock.rendering_depth > 0)
        g_mock.rendering_depth--;
}

static void VKAPI_CALL mock_vkCmdDraw(VkCommandBuffer cmd, uint32_t vc, uint32_t ic,
        uint32_t fv, uint32_t fi)
{
    (void)cmd; (void)vc; (void)ic; (void)fv; (void)fi;
    g_mock.draw_calls++;
}

static void VKAPI_CALL mock_vkCmdPipelineBarrier2(VkCommandBuffer cmd, const VkDependencyInfo *pDep)
{
    uint32_t i;
    (void)cmd;
    g_mock.barrier_calls++;
    g_mock.last_barrier_seq = ++g_mock.seq;
    if (g_mock.rendering_depth > 0)
        g_mock.barrier_while_rendering = true;
    g_mock.last_barrier_had_sl_pnext = false;
    g_mock.last_barrier_src_stage = 0;
    g_mock.last_barrier_src_access = 0;
    g_mock.last_barrier_dst_stage = 0;
    g_mock.last_barrier_dst_access = 0;

    if (!pDep)
        return;

    for (i = 0; i < pDep->memoryBarrierCount; i++)
    {
        g_mock.last_barrier_src_stage |= pDep->pMemoryBarriers[i].srcStageMask;
        g_mock.last_barrier_src_access |= pDep->pMemoryBarriers[i].srcAccessMask;
        g_mock.last_barrier_dst_stage |= pDep->pMemoryBarriers[i].dstStageMask;
        g_mock.last_barrier_dst_access |= pDep->pMemoryBarriers[i].dstAccessMask;
    }

    for (i = 0; i < pDep->imageMemoryBarrierCount; i++)
    {
        const VkBaseInStructure *node = (const VkBaseInStructure *)pDep->pImageMemoryBarriers[i].pNext;
        g_mock.last_barrier_src_stage |= pDep->pImageMemoryBarriers[i].srcStageMask;
        g_mock.last_barrier_src_access |= pDep->pImageMemoryBarriers[i].srcAccessMask;
        g_mock.last_barrier_dst_stage |= pDep->pImageMemoryBarriers[i].dstStageMask;
        g_mock.last_barrier_dst_access |= pDep->pImageMemoryBarriers[i].dstAccessMask;
        while (node)
        {
            if (node->sType == VK_STRUCTURE_TYPE_SAMPLE_LOCATIONS_INFO_EXT)
            {
                const VkSampleLocationsInfoEXT *sl = (const VkSampleLocationsInfoEXT *)node;
                g_mock.last_barrier_had_sl_pnext = true;
                g_mock.last_barrier_sl_info = *sl;
                if (sl->pSampleLocations && sl->sampleLocationsCount <= VKD3D_MAX_SAMPLE_LOCATIONS)
                    memcpy(g_mock.last_barrier_sl_locs, sl->pSampleLocations,
                            sl->sampleLocationsCount * sizeof(VkSampleLocationEXT));
                break;
            }
            node = node->pNext;
        }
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
}

static void VKAPI_CALL mock_vkCmdCopyBufferToImage2(VkCommandBuffer cmd,
        const VkCopyBufferToImageInfo2 *pInfo)
{
    (void)cmd; (void)pInfo;
    g_mock.copy_buf_to_image_calls++;
}

static void VKAPI_CALL mock_vkCmdUpdateBuffer(VkCommandBuffer cmd, VkBuffer dstBuffer,
        VkDeviceSize dstOffset, VkDeviceSize dataSize, const void *pData)
{
    unsigned int idx;
    (void)cmd;
    if (g_mock.wbi_op_count < ARRAY_SIZE(g_mock.wbi_ops))
    {
        idx = g_mock.wbi_op_count;
        g_mock.wbi_ops[idx].is_marker = false;
        g_mock.wbi_ops[idx].stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
        g_mock.wbi_ops[idx].buffer = dstBuffer;
        g_mock.wbi_ops[idx].offset = dstOffset;
        g_mock.wbi_ops[idx].size = dataSize;
        if (pData && dataSize <= sizeof(g_mock.wbi_ops[idx].values))
            memcpy(g_mock.wbi_ops[idx].values, pData, (size_t)dataSize);
    }
    g_mock.wbi_op_count++;
}

static void VKAPI_CALL mock_vkCmdWriteBufferMarkerAMD(VkCommandBuffer cmd,
        VkPipelineStageFlagBits pipelineStage, VkBuffer dstBuffer,
        VkDeviceSize dstOffset, uint32_t marker)
{
    unsigned int idx;
    (void)cmd;
    if (g_mock.wbi_op_count < ARRAY_SIZE(g_mock.wbi_ops))
    {
        idx = g_mock.wbi_op_count;
        g_mock.wbi_ops[idx].is_marker = true;
        g_mock.wbi_ops[idx].stage = pipelineStage;
        g_mock.wbi_ops[idx].buffer = dstBuffer;
        g_mock.wbi_ops[idx].offset = dstOffset;
        g_mock.wbi_ops[idx].size = sizeof(uint32_t);
        g_mock.wbi_ops[idx].values[0] = marker;
    }
    g_mock.wbi_op_count++;
}

static struct vkd3d_queue_family_info g_direct_qf;

static struct d3d12_device *create_mock_device(void)
{
    struct d3d12_device *device = calloc(1, sizeof(*device));

    device->refcount = 1;
    device->vk_device = (VkDevice)(uintptr_t)0x1111u;

    device->vk_info.EXT_sample_locations = true;
    device->vk_info.EXT_extended_dynamic_state3 = true;
    device->vk_info.KHR_fragment_shading_rate = true;

    device->device_info.sample_locations_properties.variableSampleLocations = VK_TRUE;
    device->device_info.sample_locations_properties.sampleLocationSubPixelBits = 4;
    device->device_info.sample_locations_properties.sampleLocationSampleCounts =
            VK_SAMPLE_COUNT_2_BIT | VK_SAMPLE_COUNT_4_BIT | VK_SAMPLE_COUNT_8_BIT;
    device->device_info.sample_locations_properties.maxSampleLocationGridSize.width = 2;
    device->device_info.sample_locations_properties.maxSampleLocationGridSize.height = 2;
    device->device_info.sample_locations_properties.sampleLocationCoordinateRange[0] = 0.0f;
    device->device_info.sample_locations_properties.sampleLocationCoordinateRange[1] = 0.9375f;

    device->device_info.extended_dynamic_state3_features.extendedDynamicState3SampleLocationsEnable = VK_TRUE;
    device->device_info.extended_dynamic_state3_features.extendedDynamicState3RasterizationSamples = VK_TRUE;

    device->device_info.properties2.properties.limits.maxFramebufferWidth = 16384;
    device->device_info.properties2.properties.limits.maxFramebufferHeight = 16384;
    device->device_info.properties2.properties.limits.maxFramebufferLayers = 2048;
    device->device_info.properties2.properties.limits.framebufferColorSampleCounts =
            VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_2_BIT | VK_SAMPLE_COUNT_4_BIT | VK_SAMPLE_COUNT_8_BIT;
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
    device->vk_procs.vkCmdSetViewportWithCount = mock_vkCmdSetViewportWithCountEXT;
    device->vk_procs.vkCmdSetScissorWithCount = mock_vkCmdSetScissorWithCountEXT;
    device->vk_procs.vkCmdSetPrimitiveTopology = mock_vkCmdSetPrimitiveTopologyEXT;
    device->vk_procs.vkCmdSetRasterizationSamplesEXT = mock_vkCmdSetRasterizationSamplesEXT;
    device->vk_procs.vkCmdSetSampleLocationsEnableEXT = mock_vkCmdSetSampleLocationsEnableEXT;
    device->vk_procs.vkCmdSetSampleLocationsEXT = mock_vkCmdSetSampleLocationsEXT;
    device->vk_procs.vkCmdBeginRendering = mock_vkCmdBeginRendering;
    device->vk_procs.vkCmdEndRendering = mock_vkCmdEndRendering;
    device->vk_procs.vkCmdDraw = mock_vkCmdDraw;
    device->vk_procs.vkCmdPipelineBarrier2 = mock_vkCmdPipelineBarrier2;
    device->vk_procs.vkCmdCopyImage2 = mock_vkCmdCopyImage2;
    device->vk_procs.vkCmdCopyImageToBuffer2 = mock_vkCmdCopyImageToBuffer2;
    device->vk_procs.vkCmdCopyBufferToImage2 = mock_vkCmdCopyBufferToImage2;
    device->vk_procs.vkCmdUpdateBuffer = mock_vkCmdUpdateBuffer;
    device->vk_procs.vkCmdWriteBufferMarkerAMD = mock_vkCmdWriteBufferMarkerAMD;

    return device;
}

static void init_mock_texture(struct d3d12_resource *res, VkImage vk_img,
        const struct vkd3d_format *fmt, UINT sample_count, D3D12_RESOURCE_FLAGS flags)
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
    res->desc.SampleDesc.Count = sample_count;
    res->desc.Flags = flags;
    res->format = fmt;
    res->flags = VKD3D_RESOURCE_COMMITTED;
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

static void init_mock_graphics_pso(struct d3d12_pipeline_state *pso, struct d3d12_device *device,
        VkPipeline vk_pipe, VkSampleCountFlagBits samples, bool use_center, uint32_t dyn_flags,
        const struct vkd3d_format *dsv_fmt)
{
    extern CONST_VTBL struct ID3D12PipelineStateVtbl d3d12_pipeline_state_vtbl;

    memset(pso, 0, sizeof(*pso));
    pso->ID3D12PipelineState_iface.lpVtbl = &d3d12_pipeline_state_vtbl;
    pso->device = device;
    pso->pipeline_type = VKD3D_PIPELINE_TYPE_GRAPHICS;
    pso->graphics.pipeline = vk_pipe;
    pso->graphics.rt_count = 1;
    pso->graphics.rtv_active_mask = 1;
    pso->graphics.rtv_formats[0] = VK_FORMAT_R8G8B8A8_UNORM;
    pso->graphics.stage_flags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    pso->graphics.ms_desc.rasterizationSamples = samples;
    pso->graphics.use_center_sample_locations = use_center;
    pso->graphics.pipeline_dynamic_states = dyn_flags;
    pso->graphics.dsv_format = dsv_fmt;
}

/* --------------------------------------------------------------------------
 * 1. Programmable Sample Positions Tier 1 (9e51c738 Render Passes)
 * -------------------------------------------------------------------------- */
static void test_programmable_sample_positions(void)
{
    struct d3d12_device *device;
    struct d3d12_command_allocator *alloc = NULL;
    struct d3d12_command_list *list;
    struct d3d12_pipeline_state pso_4x, pso_center_4x, pso_1x;
    struct d3d12_resource dsv_tex;
    struct vkd3d_format d32_fmt;
    struct vkd3d_view dsv_view;
    struct vkd3d_fragment_output_pipeline_desc frag_out;
    uint32_t dyn_flags, i;
    bool has_sl = false, has_sl_en = false;
    D3D12_SAMPLE_POSITION custom_pos[4] = {
        { -8, -8 },
        {  0,  0 },
        {  7,  7 },
        { -4,  3 },
    };
    D3D12_RESOURCE_BARRIER barrier;

    mock_reset();
    device = create_mock_device();

    /* Tier 1 capability determination (positive + each prerequisite gated). */
    CHECK(d3d12_device_determine_programmable_sample_positions_tier(device) ==
            D3D12_PROGRAMMABLE_SAMPLE_POSITIONS_TIER_1,
            "All prerequisites met must report TIER_1");

    device->vk_info.EXT_sample_locations = false;
    CHECK(d3d12_device_determine_programmable_sample_positions_tier(device) ==
            D3D12_PROGRAMMABLE_SAMPLE_POSITIONS_TIER_NOT_SUPPORTED,
            "Missing EXT_sample_locations must report NOT_SUPPORTED");
    device->vk_info.EXT_sample_locations = true;

    device->device_info.sample_locations_properties.variableSampleLocations = VK_FALSE;
    CHECK(d3d12_device_determine_programmable_sample_positions_tier(device) ==
            D3D12_PROGRAMMABLE_SAMPLE_POSITIONS_TIER_NOT_SUPPORTED,
            "variableSampleLocations=FALSE must report NOT_SUPPORTED");
    device->device_info.sample_locations_properties.variableSampleLocations = VK_TRUE;

    device->device_info.sample_locations_properties.sampleLocationSubPixelBits = 3;
    CHECK(d3d12_device_determine_programmable_sample_positions_tier(device) ==
            D3D12_PROGRAMMABLE_SAMPLE_POSITIONS_TIER_NOT_SUPPORTED,
            "subPixelBits < 4 must report NOT_SUPPORTED");
    device->device_info.sample_locations_properties.sampleLocationSubPixelBits = 4;

    device->device_info.sample_locations_properties.sampleLocationSampleCounts =
            VK_SAMPLE_COUNT_2_BIT | VK_SAMPLE_COUNT_4_BIT;
    CHECK(d3d12_device_determine_programmable_sample_positions_tier(device) ==
            D3D12_PROGRAMMABLE_SAMPLE_POSITIONS_TIER_NOT_SUPPORTED,
            "Missing 8x sample count must report NOT_SUPPORTED");
    device->device_info.sample_locations_properties.sampleLocationSampleCounts =
            VK_SAMPLE_COUNT_2_BIT | VK_SAMPLE_COUNT_4_BIT | VK_SAMPLE_COUNT_8_BIT;

    device->device_info.extended_dynamic_state3_features.extendedDynamicState3SampleLocationsEnable = VK_FALSE;
    CHECK(d3d12_device_determine_programmable_sample_positions_tier(device) ==
            D3D12_PROGRAMMABLE_SAMPLE_POSITIONS_TIER_NOT_SUPPORTED,
            "Missing EDS3 SampleLocationsEnable must report NOT_SUPPORTED");
    device->device_info.extended_dynamic_state3_features.extendedDynamicState3SampleLocationsEnable = VK_TRUE;

    device->device_info.sample_locations_properties.maxSampleLocationGridSize.width = 0;
    CHECK(d3d12_device_determine_programmable_sample_positions_tier(device) ==
            D3D12_PROGRAMMABLE_SAMPLE_POSITIONS_TIER_NOT_SUPPORTED,
            "maxSampleLocationGridSize.width < 1 must report NOT_SUPPORTED");
    device->device_info.sample_locations_properties.maxSampleLocationGridSize.width = 2;

    device->device_info.sample_locations_properties.maxSampleLocationGridSize.height = 0;
    CHECK(d3d12_device_determine_programmable_sample_positions_tier(device) ==
            D3D12_PROGRAMMABLE_SAMPLE_POSITIONS_TIER_NOT_SUPPORTED,
            "maxSampleLocationGridSize.height < 1 must report NOT_SUPPORTED");
    device->device_info.sample_locations_properties.maxSampleLocationGridSize.height = 2;

    device->device_info.sample_locations_properties.sampleLocationCoordinateRange[0] = 0.0625f;
    CHECK(d3d12_device_determine_programmable_sample_positions_tier(device) ==
            D3D12_PROGRAMMABLE_SAMPLE_POSITIONS_TIER_NOT_SUPPORTED,
            "sampleLocationCoordinateRange[0] > 0.0f must report NOT_SUPPORTED");
    device->device_info.sample_locations_properties.sampleLocationCoordinateRange[0] = 0.0f;

    device->device_info.sample_locations_properties.sampleLocationCoordinateRange[1] = 0.875f;
    CHECK(d3d12_device_determine_programmable_sample_positions_tier(device) ==
            D3D12_PROGRAMMABLE_SAMPLE_POSITIONS_TIER_NOT_SUPPORTED,
            "sampleLocationCoordinateRange[1] < 0.9375f must report NOT_SUPPORTED");
    device->device_info.sample_locations_properties.sampleLocationCoordinateRange[1] = 0.9375f;

    memset(&d32_fmt, 0, sizeof(d32_fmt));
    d32_fmt.dxgi_format = DXGI_FORMAT_D32_FLOAT;
    d32_fmt.vk_format = VK_FORMAT_D32_SFLOAT;
    d32_fmt.vk_aspect_mask = VK_IMAGE_ASPECT_DEPTH_BIT;

    /* Dynamic state flags & GPL fragment-output library inclusion. */
    init_mock_graphics_pso(&pso_4x, device, (VkPipeline)(uintptr_t)0x9001u, VK_SAMPLE_COUNT_4_BIT, false, 0, &d32_fmt);
    dyn_flags = d3d12_graphics_pipeline_state_get_dynamic_state_flags(&pso_4x, NULL);
    CHECK((dyn_flags & VKD3D_DYNAMIC_STATE_SAMPLE_LOCATIONS) &&
            (dyn_flags & VKD3D_DYNAMIC_STATE_SAMPLE_LOCATIONS_ENABLE),
            "4x MSAA PSO with Tier 1 must enable SAMPLE_LOCATIONS and SAMPLE_LOCATIONS_ENABLE");

    vkd3d_fragment_output_pipeline_desc_init(&frag_out, &pso_4x, NULL, 0, dyn_flags);
    for (i = 0; i < frag_out.dy_info.dynamicStateCount; i++)
    {
        if (frag_out.dy_states[i] == VK_DYNAMIC_STATE_SAMPLE_LOCATIONS_EXT)
            has_sl = true;
        if (frag_out.dy_states[i] == VK_DYNAMIC_STATE_SAMPLE_LOCATIONS_ENABLE_EXT)
            has_sl_en = true;
    }
    CHECK(has_sl && has_sl_en,
            "GPL fragment-output pipeline must include SAMPLE_LOCATIONS_EXT and SAMPLE_LOCATIONS_ENABLE_EXT");

    init_mock_graphics_pso(&pso_1x, device, (VkPipeline)(uintptr_t)0x9002u, VK_SAMPLE_COUNT_1_BIT, false, 0, &d32_fmt);
    dyn_flags = d3d12_graphics_pipeline_state_get_dynamic_state_flags(&pso_1x, NULL);
    CHECK(!(dyn_flags & (VKD3D_DYNAMIC_STATE_SAMPLE_LOCATIONS | VKD3D_DYNAMIC_STATE_SAMPLE_LOCATIONS_ENABLE)),
            "1x non-MSAA PSO must not enable sample location dynamic states");

    /* SetSamplePositions + DrawInstanced + DSV barrier VkSampleLocationsInfoEXT. */
    list = create_mock_direct_list(device, &alloc);

    init_mock_texture(&dsv_tex, (VkImage)(uintptr_t)0x7777u, &d32_fmt, 4,
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
    dsv_tex.common_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    memset(&dsv_view, 0, sizeof(dsv_view));
    dsv_view.refcount = 10;
    dsv_view.vk_image_view = (VkImageView)(uintptr_t)0x7778u;
    dsv_view.format = &d32_fmt;
    dsv_view.info.texture.vk_view_type = VK_IMAGE_VIEW_TYPE_2D;
    dsv_view.info.texture.aspect_mask = VK_IMAGE_ASPECT_DEPTH_BIT;
    dsv_view.info.texture.layer_count = 1;

    list->dsv.resource = &dsv_tex;
    list->dsv.format = &d32_fmt;
    list->dsv.view = &dsv_view;
    list->dsv.width = 64;
    list->dsv.height = 64;
    list->dsv.layer_count = 1;
    list->dsv.sample_count = VK_SAMPLE_COUNT_4_BIT;
    list->fb_width = 64;
    list->fb_height = 64;
    list->fb_layer_count = 1;
    list->dynamic_state.rasterization_samples = VK_SAMPLE_COUNT_4_BIT;

    dyn_flags = VKD3D_DYNAMIC_STATE_VIEWPORT | VKD3D_DYNAMIC_STATE_SCISSOR |
            VKD3D_DYNAMIC_STATE_TOPOLOGY | VKD3D_DYNAMIC_STATE_SAMPLE_LOCATIONS |
            VKD3D_DYNAMIC_STATE_SAMPLE_LOCATIONS_ENABLE;
    init_mock_graphics_pso(&pso_4x, device, (VkPipeline)(uintptr_t)0x9001u,
            VK_SAMPLE_COUNT_4_BIT, false, dyn_flags, &d32_fmt);
    init_mock_graphics_pso(&pso_center_4x, device, (VkPipeline)(uintptr_t)0x9003u,
            VK_SAMPLE_COUNT_4_BIT, true, dyn_flags, &d32_fmt);

    ID3D12GraphicsCommandList10_SetPipelineState(&list->ID3D12GraphicsCommandList_iface,
            &pso_4x.ID3D12PipelineState_iface);
    ID3D12GraphicsCommandList10_SetSamplePositions(&list->ID3D12GraphicsCommandList_iface,
            4, 1, custom_pos);
    ID3D12GraphicsCommandList10_DrawInstanced(&list->ID3D12GraphicsCommandList_iface, 3, 1, 0, 0);

    CHECK(g_mock.set_sl_enable_calls == 1 && g_mock.last_sl_enable == VK_TRUE,
            "Draw with custom sample positions must call vkCmdSetSampleLocationsEnableEXT(VK_TRUE)");
    CHECK(g_mock.set_sl_calls == 1 &&
            g_mock.last_sl_info.sampleLocationsPerPixel == VK_SAMPLE_COUNT_4_BIT &&
            g_mock.last_sl_info.sampleLocationGridSize.width == 1 &&
            g_mock.last_sl_info.sampleLocationGridSize.height == 1 &&
            g_mock.last_sl_info.sampleLocationsCount == 4,
            "vkCmdSetSampleLocationsEXT metadata mismatch");
    CHECK(fabsf(g_mock.last_sl_locs[0].x - 0.0f) < 1e-6f &&
            fabsf(g_mock.last_sl_locs[0].y - 0.0f) < 1e-6f &&
            fabsf(g_mock.last_sl_locs[1].x - 0.5f) < 1e-6f &&
            fabsf(g_mock.last_sl_locs[1].y - 0.5f) < 1e-6f &&
            fabsf(g_mock.last_sl_locs[2].x - 0.9375f) < 1e-6f &&
            fabsf(g_mock.last_sl_locs[2].y - 0.9375f) < 1e-6f &&
            fabsf(g_mock.last_sl_locs[3].x - 0.25f) < 1e-6f &&
            fabsf(g_mock.last_sl_locs[3].y - 0.6875f) < 1e-6f,
            "INT8 -> float sample position conversion mismatch");

    /* Depth-stencil layout transition must chain VkSampleLocationsInfoEXT onto barrier pNext. */
    memset(&barrier, 0, sizeof(barrier));
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barrier.Transition.pResource = (ID3D12Resource *)&dsv_tex.ID3D12Resource_iface;
    barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_DEPTH_WRITE;
    barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
    ID3D12GraphicsCommandList10_ResourceBarrier(&list->ID3D12GraphicsCommandList_iface, 1, &barrier);

    CHECK(g_mock.last_barrier_had_sl_pnext &&
            g_mock.last_barrier_sl_info.sampleLocationsPerPixel == VK_SAMPLE_COUNT_4_BIT &&
            g_mock.last_barrier_sl_info.sampleLocationsCount == 4 &&
            fabsf(g_mock.last_barrier_sl_locs[2].x - 0.9375f) < 1e-6f,
            "Depth-stencil layout transition must attach VkSampleLocationsInfoEXT to pNext");

    /* BD-492 preservation: disable custom positions -> bind center-pattern PSO -> (0.5, 0.5). */
    ID3D12GraphicsCommandList10_SetSamplePositions(&list->ID3D12GraphicsCommandList_iface, 0, 0, NULL);
    ID3D12GraphicsCommandList10_SetPipelineState(&list->ID3D12GraphicsCommandList_iface,
            &pso_center_4x.ID3D12PipelineState_iface);
    ID3D12GraphicsCommandList10_DrawInstanced(&list->ID3D12GraphicsCommandList_iface, 3, 1, 0, 0);

    CHECK(g_mock.set_sl_enable_calls == 2 && g_mock.last_sl_enable == VK_TRUE,
            "BD-492 center-pattern PSO must dynamically enable sample locations when custom is disabled");
    CHECK(g_mock.set_sl_calls == 2 &&
            fabsf(g_mock.last_sl_locs[0].x - 0.5f) < 1e-6f &&
            fabsf(g_mock.last_sl_locs[0].y - 0.5f) < 1e-6f &&
            fabsf(g_mock.last_sl_locs[3].x - 0.5f) < 1e-6f &&
            fabsf(g_mock.last_sl_locs[3].y - 0.5f) < 1e-6f,
            "BD-492 center-pattern PSO must emit (0.5, 0.5) for all samples");

    /* Switch back to normal 4x PSO with custom disabled -> must disable sample locations. */
    ID3D12GraphicsCommandList10_SetPipelineState(&list->ID3D12GraphicsCommandList_iface,
            &pso_4x.ID3D12PipelineState_iface);
    ID3D12GraphicsCommandList10_DrawInstanced(&list->ID3D12GraphicsCommandList_iface, 3, 1, 0, 0);
    CHECK(g_mock.set_sl_enable_calls == 3 && g_mock.last_sl_enable == VK_FALSE,
            "Switching from center PSO back to normal PSO with custom disabled must emit VK_FALSE");

    /* ClearState resets stored sample positions. */
    ID3D12GraphicsCommandList10_SetSamplePositions(&list->ID3D12GraphicsCommandList_iface, 4, 1, custom_pos);
    CHECK(list->dynamic_state.sample_positions.num_samples == 4, "SetSamplePositions stored num_samples");
    ID3D12GraphicsCommandList10_ClearState(&list->ID3D12GraphicsCommandList_iface, NULL);
    CHECK(list->dynamic_state.sample_positions.num_samples == 0 &&
            list->dynamic_state.sample_positions.num_pixels == 0,
            "ClearState must reset sample positions");

    /* MUST-FIX #1: SetSamplePositions must be a no-op when PSP tier is NOT_SUPPORTED
     * (e.g. EXT_sample_locations present for BD-492, but no EDS3 SampleLocationsEnable). */
    device->device_info.extended_dynamic_state3_features.extendedDynamicState3SampleLocationsEnable = VK_FALSE;
    ID3D12GraphicsCommandList10_SetSamplePositions(&list->ID3D12GraphicsCommandList_iface, 4, 1, custom_pos);
    CHECK(list->dynamic_state.sample_positions.num_samples == 0 &&
            list->dynamic_state.sample_positions.num_pixels == 0,
            "SetSamplePositions must be ignored when PSP tier is NOT_SUPPORTED");
    device->device_info.extended_dynamic_state3_features.extendedDynamicState3SampleLocationsEnable = VK_TRUE;

    ID3D12GraphicsCommandList10_Release(&list->ID3D12GraphicsCommandList_iface);
    ID3D12CommandAllocator_Release(&alloc->ID3D12CommandAllocator_iface);
    free(device);
}

/* --------------------------------------------------------------------------
 * 2. View Instancing (7d856efa)
 * -------------------------------------------------------------------------- */
static void test_view_instancing(void)
{
    struct d3d12_device *device;
    struct d3d12_command_allocator *alloc = NULL;
    struct d3d12_command_list *list;
    struct d3d12_bundle_allocator *bundle_alloc = NULL;
    struct d3d12_bundle *bundle_a = NULL, *bundle_b = NULL;
    struct d3d12_pipeline_state pso_rt, pso_gfx;
    HRESULT hr;

    mock_reset();
    device = create_mock_device();
    list = create_mock_direct_list(device, &alloc);

    hr = d3d12_bundle_allocator_create(device, &bundle_alloc);
    CHECK(SUCCEEDED(hr) && bundle_alloc != NULL, "d3d12_bundle_allocator_create failed");

    /* Bundle A does NOT call SetViewInstanceMask: must start at 0 and leak 0 out. */
    hr = d3d12_bundle_create(device, 0, D3D12_COMMAND_LIST_TYPE_BUNDLE, &bundle_a);
    CHECK(SUCCEEDED(hr) && bundle_a != NULL, "d3d12_bundle_create A failed");
    hr = ID3D12GraphicsCommandList10_Reset(&bundle_a->ID3D12GraphicsCommandList_iface,
            &bundle_alloc->ID3D12CommandAllocator_iface, NULL);
    CHECK(SUCCEEDED(hr), "bundle A Reset failed");
    ID3D12GraphicsCommandList10_Close(&bundle_a->ID3D12GraphicsCommandList_iface);
    ID3D12GraphicsCommandList10_SetViewInstanceMask(&list->ID3D12GraphicsCommandList_iface, 0x3u);
    CHECK(list->dynamic_state.view_mask == 0x3u, "Parent view_mask must be 0x3 before bundle A");
    d3d12_bundle_execute(bundle_a, &list->ID3D12GraphicsCommandList_iface);
    CHECK(list->dynamic_state.view_mask == 0u,
            "Bundle without SetViewInstanceMask must reset caller view_mask to 0 and leak 0 (got %#x)",
            list->dynamic_state.view_mask);

    /* Bundle B calls SetViewInstanceMask(0x5): must override parent 0xC and leak 0x5 out. */
    hr = d3d12_bundle_create(device, 0, D3D12_COMMAND_LIST_TYPE_BUNDLE, &bundle_b);
    CHECK(SUCCEEDED(hr) && bundle_b != NULL, "d3d12_bundle_create B failed");
    hr = ID3D12GraphicsCommandList10_Reset(&bundle_b->ID3D12GraphicsCommandList_iface,
            &bundle_alloc->ID3D12CommandAllocator_iface, NULL);
    CHECK(SUCCEEDED(hr), "bundle B Reset failed");
    ID3D12GraphicsCommandList10_SetViewInstanceMask(&bundle_b->ID3D12GraphicsCommandList_iface, 0x5u);
    ID3D12GraphicsCommandList10_Close(&bundle_b->ID3D12GraphicsCommandList_iface);
    ID3D12GraphicsCommandList10_SetViewInstanceMask(&list->ID3D12GraphicsCommandList_iface, 0xCu);
    CHECK(list->dynamic_state.view_mask == 0xCu, "Parent view_mask must be 0xC before bundle B");
    d3d12_bundle_execute(bundle_b, &list->ID3D12GraphicsCommandList_iface);
    CHECK(list->dynamic_state.view_mask == 0x5u,
            "Bundle with SetViewInstanceMask(0x5) must leak 0x5 back to caller (got %#x)",
            list->dynamic_state.view_mask);

    /* SetViewInstanceMask with non-graphics pipeline (e.g., RAY_TRACING) must NOT read graphics union. */
    memset(&pso_rt, 0, sizeof(pso_rt));
    pso_rt.pipeline_type = VKD3D_PIPELINE_TYPE_RAY_TRACING;
    list->state = &pso_rt;
    list->current_pipeline = (VkPipeline)(uintptr_t)0xAA01u;
    ID3D12GraphicsCommandList10_SetViewInstanceMask(&list->ID3D12GraphicsCommandList_iface, 0x7u);
    CHECK(list->current_pipeline == (VkPipeline)(uintptr_t)0xAA01u &&
            list->dynamic_state.view_mask == 0x7u,
            "SetViewInstanceMask on non-graphics pipeline must not invalidate pipeline");

    /* With graphics pipeline + dynamic_mask, mask change invalidates current_pipeline. */
    init_mock_graphics_pso(&pso_gfx, device, (VkPipeline)(uintptr_t)0xAA02u, VK_SAMPLE_COUNT_1_BIT, false, 0, NULL);
    pso_gfx.graphics.multiview.dynamic_mask = true;
    list->state = &pso_gfx;
    list->current_pipeline = (VkPipeline)(uintptr_t)0xAA02u;
    ID3D12GraphicsCommandList10_SetViewInstanceMask(&list->ID3D12GraphicsCommandList_iface, 0x1u);
    CHECK(list->current_pipeline == VK_NULL_HANDLE && list->dynamic_state.view_mask == 0x1u,
            "SetViewInstanceMask on graphics dynamic_mask PSO must invalidate current_pipeline");
    list->state = NULL;

    ID3D12GraphicsCommandList10_Release(&bundle_a->ID3D12GraphicsCommandList_iface);
    ID3D12GraphicsCommandList10_Release(&bundle_b->ID3D12GraphicsCommandList_iface);
    ID3D12CommandAllocator_Release(&bundle_alloc->ID3D12CommandAllocator_iface);
    ID3D12GraphicsCommandList10_Release(&list->ID3D12GraphicsCommandList_iface);
    ID3D12CommandAllocator_Release(&alloc->ID3D12CommandAllocator_iface);
    free(device);
}

/* --------------------------------------------------------------------------
 * 3. Resource Serialization deferred-clear flush (4a5f233e)
 * -------------------------------------------------------------------------- */
static void queue_mock_deferred_clear(struct d3d12_command_list *list,
        struct d3d12_resource *tex, struct vkd3d_view *view)
{
    assert(list->deferred_clear_count < VKD3D_MAX_DEFERRED_CLEAR_COUNT);
    memset(&list->deferred_clears[list->deferred_clear_count], 0, sizeof(*list->deferred_clears));
    list->deferred_clears[list->deferred_clear_count].resource = tex;
    list->deferred_clears[list->deferred_clear_count].view = view;
    list->deferred_clears[list->deferred_clear_count].clear_aspects = VK_IMAGE_ASPECT_COLOR_BIT;
    list->deferred_clears[list->deferred_clear_count].clear_value.color.float32[0] = 1.0f;
    list->deferred_clear_count++;
}

static void test_deferred_clear_flushes(void)
{
    struct d3d12_device *device;
    struct d3d12_command_allocator *alloc = NULL;
    struct d3d12_command_list *list;
    struct d3d12_resource src_tex, dst_tex, other_tex;
    struct vkd3d_format r32f_fmt;
    struct vkd3d_view clear_view, other_view;
    D3D12_RESOURCE_BARRIER barrier;
    D3D12_TEXTURE_COPY_LOCATION src_loc, dst_loc;

    mock_reset();
    device = create_mock_device();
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

    init_mock_texture(&src_tex, (VkImage)(uintptr_t)0x6101u, &r32f_fmt, 1,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    init_mock_texture(&dst_tex, (VkImage)(uintptr_t)0x6102u, &r32f_fmt, 1,
            D3D12_RESOURCE_FLAG_NONE);

    memset(&clear_view, 0, sizeof(clear_view));
    clear_view.refcount = 10;
    clear_view.format = &r32f_fmt;
    clear_view.vk_image_view = (VkImageView)(uintptr_t)0x6103u;
    clear_view.info.texture.vk_view_type = VK_IMAGE_VIEW_TYPE_2D;
    clear_view.info.texture.aspect_mask = VK_IMAGE_ASPECT_COLOR_BIT;
    clear_view.info.texture.miplevel_idx = 0;
    clear_view.info.texture.layer_idx = 0;
    clear_view.info.texture.layer_count = 1;

    /* (a) ResourceBarrier from COMMON -> COPY_SOURCE flushes deferred clear first. */
    queue_mock_deferred_clear(list, &src_tex, &clear_view);
    memset(&barrier, 0, sizeof(barrier));
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barrier.Transition.pResource = (ID3D12Resource *)&src_tex.ID3D12Resource_iface;
    barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_COMMON;
    barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
    ID3D12GraphicsCommandList10_ResourceBarrier(&list->ID3D12GraphicsCommandList_iface, 1, &barrier);
    CHECK(list->deferred_clear_count == 0 && g_mock.begin_rendering_calls == 1 &&
            g_mock.last_begin_rendering_seq < g_mock.last_barrier_seq,
            "COMMON ResourceBarrier must flush deferred clear before emitting transition barrier");

    /* (b) CopyResource flushes deferred clear on src before vkCmdCopyImage2. */
    queue_mock_deferred_clear(list, &src_tex, &clear_view);
    ID3D12GraphicsCommandList10_CopyResource(&list->ID3D12GraphicsCommandList_iface,
            (ID3D12Resource *)&dst_tex.ID3D12Resource_iface, (ID3D12Resource *)&src_tex.ID3D12Resource_iface);
    CHECK(list->deferred_clear_count == 0 && g_mock.begin_rendering_calls == 2 &&
            g_mock.copy_image_calls == 1 &&
            g_mock.last_begin_rendering_seq < g_mock.last_copy_image_seq,
            "CopyResource must flush deferred clear on src before vkCmdCopyImage2");

    /* (c) CopyTextureRegion flushes deferred clear on src before transfer. */
    queue_mock_deferred_clear(list, &src_tex, &clear_view);
    memset(&src_loc, 0, sizeof(src_loc));
    src_loc.pResource = (ID3D12Resource *)&src_tex.ID3D12Resource_iface;
    src_loc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    src_loc.SubresourceIndex = 0;
    memset(&dst_loc, 0, sizeof(dst_loc));
    dst_loc.pResource = (ID3D12Resource *)&dst_tex.ID3D12Resource_iface;
    dst_loc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    dst_loc.SubresourceIndex = 0;
    ID3D12GraphicsCommandList10_CopyTextureRegion(&list->ID3D12GraphicsCommandList_iface,
            &dst_loc, 0, 0, 0, &src_loc, NULL);
    CHECK(list->deferred_clear_count == 0 && g_mock.begin_rendering_calls == 3,
            "CopyTextureRegion must flush deferred clear on src before transfer");

    /* (d) Regression (BLOCKER #1): VKD3D_RENDERING_ACTIVE active before CopyTextureRegion
     * flushing src clear must end the active dynamic render pass BEFORE issuing the clear
     * barrier + vkCmdBeginRendering (no nested render pass, no barrier inside rendering). */
    g_mock.rendering_depth = 1;
    g_mock.max_rendering_depth = 1;
    g_mock.barrier_while_rendering = false;
    list->rendering_info.state_flags |= VKD3D_RENDERING_ACTIVE;
    queue_mock_deferred_clear(list, &src_tex, &clear_view);
    ID3D12GraphicsCommandList10_CopyTextureRegion(&list->ID3D12GraphicsCommandList_iface,
            &dst_loc, 0, 0, 0, &src_loc, NULL);
    CHECK(list->deferred_clear_count == 0 && g_mock.begin_rendering_calls == 4 &&
            g_mock.max_rendering_depth == 1 && !g_mock.barrier_while_rendering &&
            !(list->rendering_info.state_flags & VKD3D_RENDERING_ACTIVE),
            "CopyTextureRegion with VKD3D_RENDERING_ACTIVE must end render pass before flushing deferred clear");

    /* (e) Regression (BLOCKER #1): VKD3D_RENDERING_ACTIVE active + deferred clear on an UNRELATED
     * texture must NOT flush the unrelated clear or nest rendering/barriers. */
    init_mock_texture(&other_tex, (VkImage)(uintptr_t)0x6109u, &r32f_fmt, 1,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    other_view = clear_view;
    other_view.vk_image_view = (VkImageView)(uintptr_t)0x610Au;
    g_mock.rendering_depth = 1;
    g_mock.max_rendering_depth = 1;
    g_mock.barrier_while_rendering = false;
    list->rendering_info.state_flags |= VKD3D_RENDERING_ACTIVE;
    queue_mock_deferred_clear(list, &other_tex, &other_view);
    ID3D12GraphicsCommandList10_CopyTextureRegion(&list->ID3D12GraphicsCommandList_iface,
            &dst_loc, 0, 0, 0, &src_loc, NULL);
    CHECK(list->deferred_clear_count == 1 && g_mock.begin_rendering_calls == 4 &&
            g_mock.max_rendering_depth == 1 && !g_mock.barrier_while_rendering &&
            !(list->rendering_info.state_flags & VKD3D_RENDERING_ACTIVE),
            "CopyTextureRegion with unrelated deferred clear must end active RP without flushing unrelated clear");
    list->deferred_clear_count = 0;

    /* (f) UAV barrier with texture resource and with NULL resource both flush deferred clears. */
    queue_mock_deferred_clear(list, &src_tex, &clear_view);
    memset(&barrier, 0, sizeof(barrier));
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    barrier.UAV.pResource = (ID3D12Resource *)&src_tex.ID3D12Resource_iface;
    ID3D12GraphicsCommandList10_ResourceBarrier(&list->ID3D12GraphicsCommandList_iface, 1, &barrier);
    CHECK(list->deferred_clear_count == 0 && g_mock.begin_rendering_calls == 5 &&
            g_mock.last_begin_rendering_seq < g_mock.last_barrier_seq,
            "UAV barrier on texture must flush deferred clear before barrier");

    queue_mock_deferred_clear(list, &src_tex, &clear_view);
    barrier.UAV.pResource = NULL;
    ID3D12GraphicsCommandList10_ResourceBarrier(&list->ID3D12GraphicsCommandList_iface, 1, &barrier);
    CHECK(list->deferred_clear_count == 0 && g_mock.begin_rendering_calls == 6 &&
            g_mock.last_begin_rendering_seq < g_mock.last_barrier_seq,
            "Global NULL UAV barrier must flush all deferred clears before barrier");

    /* Negative control: UAV barrier on a buffer must NOT flush an unrelated texture deferred clear. */
    {
        struct d3d12_resource uav_buf;
        init_mock_buffer(&uav_buf, (VkBuffer)(uintptr_t)0x6115u, 4096);
        queue_mock_deferred_clear(list, &src_tex, &clear_view);
        barrier.UAV.pResource = (ID3D12Resource *)&uav_buf.ID3D12Resource_iface;
        ID3D12GraphicsCommandList10_ResourceBarrier(&list->ID3D12GraphicsCommandList_iface, 1, &barrier);
        CHECK(list->deferred_clear_count == 1 && g_mock.begin_rendering_calls == 6,
                "Buffer UAV barrier must NOT flush pending texture deferred clear");
        list->deferred_clear_count = 0;
    }

    /* (g) CopyTiles on a tiled texture flushes deferred clear before transfer. */
    {
        struct d3d12_resource tiled_tex, lin_buf;
        struct d3d12_sparse_tile tile;
        D3D12_SUBRESOURCE_TILING tiling;
        D3D12_TILED_RESOURCE_COORDINATE coord = { 0, 0, 0, 0 };
        D3D12_TILE_REGION_SIZE size = { 1, FALSE, 0, 0, 0 };

        init_mock_texture(&tiled_tex, (VkImage)(uintptr_t)0x6120u, &r32f_fmt, 1,
                D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
        tiled_tex.flags |= VKD3D_RESOURCE_RESERVED;
        memset(&tile, 0, sizeof(tile));
        tile.image.subresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        tile.image.extent.width = 64;
        tile.image.extent.height = 64;
        tile.image.extent.depth = 1;
        memset(&tiling, 0, sizeof(tiling));
        tiling.WidthInTiles = 1;
        tiling.HeightInTiles = 1;
        tiling.DepthInTiles = 1;
        tiling.StartTileIndexInOverallResource = 0;
        tiled_tex.sparse.tile_shape.WidthInTexels = 64;
        tiled_tex.sparse.tile_shape.HeightInTexels = 64;
        tiled_tex.sparse.tile_shape.DepthInTexels = 1;
        tiled_tex.sparse.tile_count = 1;
        tiled_tex.sparse.tiling_count = 1;
        tiled_tex.sparse.tiles = &tile;
        tiled_tex.sparse.tilings = &tiling;
        tiled_tex.sparse.packed_mips.NumStandardMips = 1;
        init_mock_buffer(&lin_buf, (VkBuffer)(uintptr_t)0x6121u, VKD3D_TILE_SIZE);

        queue_mock_deferred_clear(list, &tiled_tex, &clear_view);
        ID3D12GraphicsCommandList10_CopyTiles(&list->ID3D12GraphicsCommandList_iface,
                (ID3D12Resource *)&tiled_tex.ID3D12Resource_iface, &coord, &size,
                (ID3D12Resource *)&lin_buf.ID3D12Resource_iface, 0,
                D3D12_TILE_COPY_FLAG_SWIZZLED_TILED_RESOURCE_TO_LINEAR_BUFFER);
        CHECK(list->deferred_clear_count == 0 && g_mock.begin_rendering_calls == 7 &&
                g_mock.copy_image_to_buf_calls == 1,
                "CopyTiles must flush deferred clear on tiled texture before transfer");
    }

    /* (h) Enhanced texture barrier (normal and split begin) flushes deferred clear. */
    {
        D3D12_TEXTURE_BARRIER tex_barrier;
        D3D12_BARRIER_GROUP group;

        memset(&tex_barrier, 0, sizeof(tex_barrier));
        tex_barrier.SyncBefore = D3D12_BARRIER_SYNC_RENDER_TARGET;
        tex_barrier.SyncAfter = D3D12_BARRIER_SYNC_COPY;
        tex_barrier.AccessBefore = D3D12_BARRIER_ACCESS_RENDER_TARGET;
        tex_barrier.AccessAfter = D3D12_BARRIER_ACCESS_COPY_SOURCE;
        tex_barrier.LayoutBefore = D3D12_BARRIER_LAYOUT_RENDER_TARGET;
        tex_barrier.LayoutAfter = D3D12_BARRIER_LAYOUT_COPY_SOURCE;
        tex_barrier.pResource = (ID3D12Resource *)&src_tex.ID3D12Resource_iface;
        tex_barrier.Subresources.IndexOrFirstMipLevel = 0xffffffffu;

        memset(&group, 0, sizeof(group));
        group.Type = D3D12_BARRIER_TYPE_TEXTURE;
        group.NumBarriers = 1;
        group.pTextureBarriers = &tex_barrier;

        queue_mock_deferred_clear(list, &src_tex, &clear_view);
        ID3D12GraphicsCommandList10_Barrier(&list->ID3D12GraphicsCommandList_iface, 1, &group);
        CHECK(list->deferred_clear_count == 0 && g_mock.begin_rendering_calls == 8 &&
                g_mock.last_begin_rendering_seq < g_mock.last_barrier_seq,
                "Enhanced texture barrier must flush deferred clear before barrier");

        tex_barrier.SyncAfter = D3D12_BARRIER_SYNC_SPLIT;
        queue_mock_deferred_clear(list, &src_tex, &clear_view);
        ID3D12GraphicsCommandList10_Barrier(&list->ID3D12GraphicsCommandList_iface, 1, &group);
        CHECK(list->deferred_clear_count == 0 && g_mock.begin_rendering_calls == 9,
                "Enhanced split-begin texture barrier must also flush deferred clear");
    }

    /* (i) Legacy BEGIN_ONLY split barrier flushes deferred clears before continue
     *     (TRANSITION for target only, TRANSITION with NULL, ALIASING, UAV named/NULL). */
    {
        memset(&barrier, 0, sizeof(barrier));
        barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        barrier.Flags = D3D12_RESOURCE_BARRIER_FLAG_BEGIN_ONLY;
        barrier.Transition.pResource = (ID3D12Resource *)&src_tex.ID3D12Resource_iface;
        barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_RENDER_TARGET;
        barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
        queue_mock_deferred_clear(list, &src_tex, &clear_view);
        queue_mock_deferred_clear(list, &other_tex, &other_view);
        ID3D12GraphicsCommandList10_ResourceBarrier(&list->ID3D12GraphicsCommandList_iface, 1, &barrier);
        CHECK(list->deferred_clear_count == 1 && list->deferred_clears[0].resource == &other_tex &&
                g_mock.begin_rendering_calls == 10,
                "Legacy BEGIN_ONLY transition must flush target deferred clear without flushing unrelated texture");

        /* Boundary: BEGIN_ONLY TRANSITION with pResource == NULL is safely ignored without flushing. */
        barrier.Transition.pResource = NULL;
        ID3D12GraphicsCommandList10_ResourceBarrier(&list->ID3D12GraphicsCommandList_iface, 1, &barrier);
        CHECK(list->deferred_clear_count == 1 && g_mock.begin_rendering_calls == 10,
                "Legacy BEGIN_ONLY transition with NULL resource must not crash or flush unrelated clear");

        memset(&barrier, 0, sizeof(barrier));
        barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_ALIASING;
        barrier.Flags = D3D12_RESOURCE_BARRIER_FLAG_BEGIN_ONLY;
        barrier.Aliasing.pResourceBefore = NULL;
        barrier.Aliasing.pResourceAfter = NULL;
        ID3D12GraphicsCommandList10_ResourceBarrier(&list->ID3D12GraphicsCommandList_iface, 1, &barrier);
        CHECK(list->deferred_clear_count == 0 && g_mock.begin_rendering_calls == 11,
                "Legacy BEGIN_ONLY global aliasing barrier must flush remaining deferred clears");

        /* Boundary: BEGIN_ONLY UAV (named target only, then NULL global). */
        memset(&barrier, 0, sizeof(barrier));
        barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        barrier.Flags = D3D12_RESOURCE_BARRIER_FLAG_BEGIN_ONLY;
        barrier.UAV.pResource = (ID3D12Resource *)&src_tex.ID3D12Resource_iface;
        queue_mock_deferred_clear(list, &src_tex, &clear_view);
        queue_mock_deferred_clear(list, &other_tex, &other_view);
        ID3D12GraphicsCommandList10_ResourceBarrier(&list->ID3D12GraphicsCommandList_iface, 1, &barrier);
        CHECK(list->deferred_clear_count == 1 && list->deferred_clears[0].resource == &other_tex &&
                g_mock.begin_rendering_calls == 12,
                "Legacy BEGIN_ONLY named UAV barrier must flush only target deferred clear");

        barrier.UAV.pResource = NULL;
        ID3D12GraphicsCommandList10_ResourceBarrier(&list->ID3D12GraphicsCommandList_iface, 1, &barrier);
        CHECK(list->deferred_clear_count == 0 && g_mock.begin_rendering_calls == 13,
                "Legacy BEGIN_ONLY NULL UAV barrier must flush remaining deferred clears");
    }

    /* (j) Non-unified-layout GPU: GENERAL_LAYOUT texture COPY_DEST / COPY_SOURCE transitions
     *     include TRANSFER_WRITE / TRANSFER_READ under both Legacy and Enhanced Barriers;
     *     non-GENERAL texture omits them. */
    {
        struct d3d12_resource gen_tex, opt_tex;
        D3D12_TEXTURE_BARRIER tex_barrier;
        D3D12_BARRIER_GROUP group;

        CHECK(!d3d12_device_supports_unified_layouts(device), "mock device is non-unified-layout");

        init_mock_texture(&gen_tex, (VkImage)(uintptr_t)0x6130u, &r32f_fmt, 1,
                D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS);
        gen_tex.flags |= VKD3D_RESOURCE_GENERAL_LAYOUT;
        gen_tex.common_layout = VK_IMAGE_LAYOUT_GENERAL;

        init_mock_texture(&opt_tex, (VkImage)(uintptr_t)0x6131u, &r32f_fmt, 1,
                D3D12_RESOURCE_FLAG_NONE);

        memset(&barrier, 0, sizeof(barrier));
        barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        barrier.Transition.pResource = (ID3D12Resource *)&gen_tex.ID3D12Resource_iface;
        barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
        barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
        ID3D12GraphicsCommandList10_ResourceBarrier(&list->ID3D12GraphicsCommandList_iface, 1, &barrier);
        CHECK((g_mock.last_barrier_src_access & VK_ACCESS_2_TRANSFER_WRITE_BIT) != 0 &&
                (g_mock.last_barrier_dst_access & VK_ACCESS_2_TRANSFER_READ_BIT) != 0,
                "GENERAL_LAYOUT texture COPY_DEST->COPY_SOURCE must emit TRANSFER_WRITE->TRANSFER_READ "
                "(src=%#llx dst=%#llx)",
                (unsigned long long)g_mock.last_barrier_src_access,
                (unsigned long long)g_mock.last_barrier_dst_access);

        barrier.Transition.pResource = (ID3D12Resource *)&opt_tex.ID3D12Resource_iface;
        ID3D12GraphicsCommandList10_ResourceBarrier(&list->ID3D12GraphicsCommandList_iface, 1, &barrier);
        CHECK((g_mock.last_barrier_src_access & VK_ACCESS_2_TRANSFER_WRITE_BIT) == 0 &&
                (g_mock.last_barrier_dst_access & VK_ACCESS_2_TRANSFER_READ_BIT) == 0,
                "Non-GENERAL texture on non-unified GPU keeps TRANSFER access elision "
                "(src=%#llx dst=%#llx)",
                (unsigned long long)g_mock.last_barrier_src_access,
                (unsigned long long)g_mock.last_barrier_dst_access);

        /* Enhanced texture barrier parity on non-unified-layout GPU. */
        memset(&tex_barrier, 0, sizeof(tex_barrier));
        tex_barrier.SyncBefore = D3D12_BARRIER_SYNC_COPY;
        tex_barrier.SyncAfter = D3D12_BARRIER_SYNC_COPY;
        tex_barrier.AccessBefore = D3D12_BARRIER_ACCESS_COPY_DEST;
        tex_barrier.AccessAfter = D3D12_BARRIER_ACCESS_COPY_SOURCE;
        tex_barrier.LayoutBefore = D3D12_BARRIER_LAYOUT_COPY_DEST;
        tex_barrier.LayoutAfter = D3D12_BARRIER_LAYOUT_COPY_SOURCE;
        tex_barrier.Subresources.IndexOrFirstMipLevel = 0xffffffffu;
        memset(&group, 0, sizeof(group));
        group.Type = D3D12_BARRIER_TYPE_TEXTURE;
        group.NumBarriers = 1;
        group.pTextureBarriers = &tex_barrier;

        tex_barrier.pResource = (ID3D12Resource *)&gen_tex.ID3D12Resource_iface;
        ID3D12GraphicsCommandList10_Barrier(&list->ID3D12GraphicsCommandList_iface, 1, &group);
        CHECK((g_mock.last_barrier_src_access & VK_ACCESS_2_TRANSFER_WRITE_BIT) != 0 &&
                (g_mock.last_barrier_dst_access & VK_ACCESS_2_TRANSFER_READ_BIT) != 0,
                "Enhanced texture barrier on GENERAL_LAYOUT texture must keep TRANSFER_WRITE->TRANSFER_READ "
                "(src=%#llx dst=%#llx)",
                (unsigned long long)g_mock.last_barrier_src_access,
                (unsigned long long)g_mock.last_barrier_dst_access);

        tex_barrier.pResource = (ID3D12Resource *)&opt_tex.ID3D12Resource_iface;
        ID3D12GraphicsCommandList10_Barrier(&list->ID3D12GraphicsCommandList_iface, 1, &group);
        CHECK((g_mock.last_barrier_src_access & VK_ACCESS_2_TRANSFER_WRITE_BIT) == 0 &&
                (g_mock.last_barrier_dst_access & VK_ACCESS_2_TRANSFER_READ_BIT) == 0,
                "Enhanced texture barrier on non-GENERAL texture keeps TRANSFER access elision "
                "(src=%#llx dst=%#llx)",
                (unsigned long long)g_mock.last_barrier_src_access,
                (unsigned long long)g_mock.last_barrier_dst_access);
    }

    /* (k) Legacy UAV barrier flushes VKD3D_RESOURCE_LINEAR_STAGING_COPY (both named and NULL),
     *     while a named UAV barrier on a non-staging texture leaves unrelated tracking untouched. */
    {
        struct d3d12_resource staging_tex, plain_uav_tex;
        unsigned int copies_before;

        init_mock_texture(&staging_tex, (VkImage)(uintptr_t)0x6140u, &r32f_fmt, 1,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        staging_tex.flags |= VKD3D_RESOURCE_LINEAR_STAGING_COPY | VKD3D_RESOURCE_GENERAL_LAYOUT;
        staging_tex.common_layout = VK_IMAGE_LAYOUT_GENERAL;
        staging_tex.mem.resource.vk_buffer = (VkBuffer)(uintptr_t)0x6141u;

        init_mock_texture(&plain_uav_tex, (VkImage)(uintptr_t)0x6142u, &r32f_fmt, 1,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);

        copies_before = g_mock.copy_image_to_buf_calls;
        memset(&barrier, 0, sizeof(barrier));
        barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        barrier.UAV.pResource = (ID3D12Resource *)&staging_tex.ID3D12Resource_iface;
        ID3D12GraphicsCommandList10_ResourceBarrier(&list->ID3D12GraphicsCommandList_iface, 1, &barrier);
        CHECK(g_mock.copy_image_to_buf_calls == copies_before + 1 &&
                list->subresource_tracking_count == 0 &&
                (g_mock.last_barrier_src_stage & VK_PIPELINE_STAGE_2_COPY_BIT) != 0 &&
                (g_mock.last_barrier_src_access & VK_ACCESS_2_TRANSFER_WRITE_BIT) != 0,
                "Named UAV barrier on LINEAR_STAGING_COPY texture must flush staging copy and sync TRANSFER_WRITE");

        /* Negative control: named UAV barrier on a non-staging texture leaves unrelated
         * subresource_tracking untouched and omits COPY_BIT / TRANSFER_WRITE_BIT. */
        {
            VkImageSubresourceLayers sub = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
            CHECK(list->subresource_tracking != NULL && list->subresource_tracking_size >= 1,
                    "subresource_tracking buffer allocated by prior update");
            list->subresource_tracking[0].resource = &staging_tex;
            list->subresource_tracking[0].subresource = sub;
            list->subresource_tracking_count = 1;
        }
        copies_before = g_mock.copy_image_to_buf_calls;
        barrier.UAV.pResource = (ID3D12Resource *)&plain_uav_tex.ID3D12Resource_iface;
        ID3D12GraphicsCommandList10_ResourceBarrier(&list->ID3D12GraphicsCommandList_iface, 1, &barrier);
        CHECK(g_mock.copy_image_to_buf_calls == copies_before &&
                list->subresource_tracking_count == 1 &&
                (g_mock.last_barrier_src_stage & VK_PIPELINE_STAGE_2_COPY_BIT) == 0 &&
                (g_mock.last_barrier_src_access & VK_ACCESS_2_TRANSFER_WRITE_BIT) == 0,
                "Named UAV barrier on non-staging texture must leave unrelated tracking untouched and omit COPY_BIT/TRANSFER_WRITE");

        /* NULL UAV barrier flushes the pending staging copy update left above. */
        copies_before = g_mock.copy_image_to_buf_calls;
        barrier.UAV.pResource = NULL;
        ID3D12GraphicsCommandList10_ResourceBarrier(&list->ID3D12GraphicsCommandList_iface, 1, &barrier);
        CHECK(g_mock.copy_image_to_buf_calls == copies_before + 1 &&
                list->subresource_tracking_count == 0 &&
                (g_mock.last_barrier_src_stage & VK_PIPELINE_STAGE_2_COPY_BIT) != 0 &&
                (g_mock.last_barrier_src_access & VK_ACCESS_2_TRANSFER_WRITE_BIT) != 0,
                "NULL UAV barrier must flush pending LINEAR_STAGING_COPY updates");
    }

    ID3D12GraphicsCommandList10_Release(&list->ID3D12GraphicsCommandList_iface);
    ID3D12CommandAllocator_Release(&alloc->ID3D12CommandAllocator_iface);
    free(device);
}

/* --------------------------------------------------------------------------
 * 4. UMH Reserved Resource CopyTiles hardening (f4940664)
 * -------------------------------------------------------------------------- */
static void test_copy_tiles_hardening(void)
{
    struct d3d12_device *device;
    struct d3d12_command_allocator *alloc = NULL;
    struct d3d12_command_list *list;
    struct d3d12_resource tiled_tex, lin_buf;
    struct vkd3d_format rgba8_fmt;
    struct d3d12_sparse_tile tiles[2];
    D3D12_SUBRESOURCE_TILING tilings[2];
    D3D12_TILED_RESOURCE_COORDINATE coord;
    D3D12_TILE_REGION_SIZE size;

    mock_reset();
    device = create_mock_device();
    list = create_mock_direct_list(device, &alloc);

    memset(&rgba8_fmt, 0, sizeof(rgba8_fmt));
    rgba8_fmt.dxgi_format = DXGI_FORMAT_R8G8B8A8_UNORM;
    rgba8_fmt.vk_format = VK_FORMAT_R8G8B8A8_UNORM;
    rgba8_fmt.vk_aspect_mask = VK_IMAGE_ASPECT_COLOR_BIT;
    rgba8_fmt.byte_count = 4;
    rgba8_fmt.block_width = 1;
    rgba8_fmt.block_height = 1;
    rgba8_fmt.block_byte_count = 4;
    rgba8_fmt.plane_count = 1;

    init_mock_texture(&tiled_tex, (VkImage)(uintptr_t)0x8101u, &rgba8_fmt, 1, D3D12_RESOURCE_FLAG_NONE);
    tiled_tex.flags = VKD3D_RESOURCE_RESERVED;
    tiled_tex.desc.MipLevels = 2;
    init_mock_buffer(&lin_buf, (VkBuffer)(uintptr_t)0x8102u, 2 * VKD3D_TILE_SIZE);

    memset(tiles, 0, sizeof(tiles));
    tiles[0].image.subresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    tiles[0].image.subresource.mipLevel = 0;
    tiles[0].image.subresource.arrayLayer = 0;
    tiles[0].image.extent.width = 128;
    tiles[0].image.extent.height = 128;
    tiles[0].image.extent.depth = 1;
    /* Tile 1 is a packed mip-tail buffer entry (union .buffer, NOT .image). */
    memset(&tiles[1], 0xDD, sizeof(tiles[1]));

    memset(tilings, 0, sizeof(tilings));
    tilings[0].WidthInTiles = 1;
    tilings[0].HeightInTiles = 1;
    tilings[0].DepthInTiles = 1;
    tilings[0].StartTileIndexInOverallResource = 0;
    tilings[1].StartTileIndexInOverallResource = ~0u; /* packed mip */

    tiled_tex.sparse.tile_count = 2;
    tiled_tex.sparse.tiling_count = 2;
    tiled_tex.sparse.tiles = tiles;
    tiled_tex.sparse.tilings = tilings;
    tiled_tex.sparse.tile_shape.WidthInTexels = 128;
    tiled_tex.sparse.tile_shape.HeightInTexels = 128;
    tiled_tex.sparse.tile_shape.DepthInTexels = 1;
    tiled_tex.sparse.packed_mips.NumStandardMips = 1;
    tiled_tex.sparse.packed_mips.NumPackedMips = 1;
    tiled_tex.sparse.packed_mips.NumTilesForPackedMips = 1;
    tiled_tex.sparse.packed_mips.StartTileIndexInOverallResource = 1;

    /* (a) NumTiles == 0 must be a clean no-op (0 barriers, 0 copies). */
    memset(&coord, 0, sizeof(coord));
    memset(&size, 0, sizeof(size));
    size.NumTiles = 0;
    ID3D12GraphicsCommandList10_CopyTiles(&list->ID3D12GraphicsCommandList_iface,
            (ID3D12Resource *)&tiled_tex.ID3D12Resource_iface, &coord, &size,
            (ID3D12Resource *)&lin_buf.ID3D12Resource_iface, 0,
            D3D12_TILE_COPY_FLAG_SWIZZLED_TILED_RESOURCE_TO_LINEAR_BUFFER);
    CHECK(g_mock.barrier_calls == 0 && g_mock.copy_image_to_buf_calls == 0,
            "CopyTiles with NumTiles==0 must emit 0 barriers and 0 copies");

    /* (b) Out-of-bounds subresource -> VKD3D_INVALID_TILE_INDEX skipped cleanly. */
    coord.Subresource = 99;
    size.NumTiles = 1;
    ID3D12GraphicsCommandList10_CopyTiles(&list->ID3D12GraphicsCommandList_iface,
            (ID3D12Resource *)&tiled_tex.ID3D12Resource_iface, &coord, &size,
            (ID3D12Resource *)&lin_buf.ID3D12Resource_iface, 0,
            D3D12_TILE_COPY_FLAG_SWIZZLED_TILED_RESOURCE_TO_LINEAR_BUFFER);
    CHECK(g_mock.copy_image_to_buf_calls == 0,
            "CopyTiles with invalid tile index must skip copy cleanly");

    /* (c) Region covering tile 0 (standard) + tile 1 (packed mip): copies tile 0, skips tile 1. */
    coord.Subresource = 0;
    size.NumTiles = 2;
    size.UseBox = FALSE;
    ID3D12GraphicsCommandList10_CopyTiles(&list->ID3D12GraphicsCommandList_iface,
            (ID3D12Resource *)&tiled_tex.ID3D12Resource_iface, &coord, &size,
            (ID3D12Resource *)&lin_buf.ID3D12Resource_iface, 0,
            D3D12_TILE_COPY_FLAG_SWIZZLED_TILED_RESOURCE_TO_LINEAR_BUFFER);
    CHECK(g_mock.copy_image_to_buf_calls == 1,
            "CopyTiles spanning 1 standard + 1 packed mip tile must emit exactly 1 copy (got %u)",
            g_mock.copy_image_to_buf_calls);

    ID3D12GraphicsCommandList10_Release(&list->ID3D12GraphicsCommandList_iface);
    ID3D12CommandAllocator_Release(&alloc->ID3D12CommandAllocator_iface);
    free(device);
}

/* --------------------------------------------------------------------------
 * 5. SW VRS Tier 1 & Tier 2 Contract Plumbing
 * -------------------------------------------------------------------------- */
static enum bc250_vrs_mode g_mock_vrs_provenance_mode = BC250_VRS_MODE_NONE;
static uint32_t g_mock_vrs_provenance_calls = 0;

static enum bc250_vrs_mode VKAPI_CALL mock_query_vrs_provenance(VkPhysicalDevice physical_device)
{
    (void)physical_device;
    g_mock_vrs_provenance_calls++;
    return g_mock_vrs_provenance_mode;
}

static PFN_vkVoidFunction VKAPI_CALL mock_get_instance_proc_addr_vrs(VkInstance instance, const char *name)
{
    (void)instance;
    if (name && strcmp(name, BC250_VRS_PROVENANCE_QUERY_NAME) == 0)
        return (PFN_vkVoidFunction)mock_query_vrs_provenance;
    return NULL;
}

static PFN_vkVoidFunction VKAPI_CALL mock_get_instance_proc_addr_generic(VkInstance instance, const char *name)
{
    (void)instance;
    (void)name;
    return NULL;
}

static void test_sw_vrs_contract_plumbing(void)
{
    struct d3d12_device *device;
    struct d3d12_command_allocator *alloc = NULL;
    struct d3d12_command_list *list;
    struct vkd3d_adapter_caps caps;
    struct vkd3d_vrs_contract raw;
    struct d3d12_pipeline_state pso;
    struct vkd3d_format d32_fmt;
    D3D12_SHADING_RATE_COMBINER combiners[2] = {
        D3D12_SHADING_RATE_COMBINER_MAX,
        D3D12_SHADING_RATE_COMBINER_OVERRIDE,
    };
    uint32_t dyn_flags;
    HRESULT hr;

    /* ABI layout and provenance flag invariants. */
    CHECK(sizeof(BC250_VKD3D_VRS_CONTRACT) == 32 &&
            offsetof(BC250_VKD3D_VRS_CONTRACT, ProvenanceFlags) == 28 &&
            BC250_VKD3D_VRS_CONTRACT_REVISION == 2u &&
            BC250_VKD3D_VRS_FLAG_SOFTWARE_TIER1 == (1u << 0) &&
            BC250_VKD3D_VRS_FLAG_NOOP_STUB == (1u << 1) &&
            BC250_VKD3D_VRS_FLAG_SOFTWARE_TIER2 == (1u << 2) &&
            VKD3D_VRS_PROVENANCE_FLAG_SOFTWARE_TIER1 == BC250_VKD3D_VRS_FLAG_SOFTWARE_TIER1 &&
            VKD3D_VRS_PROVENANCE_FLAG_NOOP_STUB == BC250_VKD3D_VRS_FLAG_NOOP_STUB &&
            VKD3D_VRS_PROVENANCE_FLAG_SOFTWARE_TIER2 == BC250_VKD3D_VRS_FLAG_SOFTWARE_TIER2,
            "BC250_VKD3D_VRS_CONTRACT rev 2 layout/flags invariant");

    /* Provenance query admission: SOFTWARE_TIER2 (4) accepted, unknown mode (99) fail-closed. */
    g_mock_vrs_provenance_calls = 0;
    g_mock_vrs_provenance_mode = BC250_VRS_MODE_SOFTWARE_TIER2;
    CHECK(vkd3d_query_bc250_vrs_mode(mock_get_instance_proc_addr_vrs, VK_NULL_HANDLE, true) ==
            BC250_VRS_MODE_SOFTWARE_TIER2 && g_mock_vrs_provenance_calls == 1u,
            "vkd3d_query_bc250_vrs_mode must accept SOFTWARE_TIER2 (4)");

    g_mock_vrs_provenance_mode = (enum bc250_vrs_mode)99;
    CHECK(vkd3d_query_bc250_vrs_mode(mock_get_instance_proc_addr_vrs, VK_NULL_HANDLE, true) ==
            BC250_VRS_MODE_NONE && g_mock_vrs_provenance_calls == 2u,
            "vkd3d_query_bc250_vrs_mode must fail-close unknown mode (99) to NONE");

    CHECK(vkd3d_query_bc250_vrs_mode(mock_get_instance_proc_addr_generic, VK_NULL_HANDLE, true) ==
            BC250_VRS_MODE_NATIVE_HW,
            "vkd3d_query_bc250_vrs_mode without query proc must default to NATIVE_HW");

    g_mock_vrs_provenance_mode = BC250_VRS_MODE_SOFTWARE_TIER2;
    CHECK(vkd3d_query_bc250_vrs_mode(mock_get_instance_proc_addr_vrs, VK_NULL_HANDLE, false) ==
            BC250_VRS_MODE_NONE && g_mock_vrs_provenance_calls == 2u,
            "vkd3d_query_bc250_vrs_mode without pipelineFragmentShadingRate must return NONE");

    mock_reset();
    device = create_mock_device();
    caps.device = device;

    /* Configure Tier 1 pipelineFragmentShadingRate only. */
    device->vk_info.KHR_fragment_shading_rate = true;
    device->device_info.fragment_shading_rate_features.pipelineFragmentShadingRate = VK_TRUE;
    device->device_info.fragment_shading_rate_features.primitiveFragmentShadingRate = VK_FALSE;
    device->device_info.fragment_shading_rate_features.attachmentFragmentShadingRate = VK_FALSE;
    device->device_info.fragment_shading_rate_properties.fragmentShadingRateNonTrivialCombinerOps = VK_FALSE;

    /* (a) NATIVE_HW mode */
    device->device_info.bc250_vrs_mode = BC250_VRS_MODE_NATIVE_HW;
    device->d3d12_caps.options6.VariableShadingRateTier = D3D12_VARIABLE_SHADING_RATE_TIER_1;
    hr = vkd3d_adapter_caps_get_vrs_contract(&caps, &raw);
    CHECK(SUCCEEDED(hr) && raw.native_pipeline_shading_rate == 1u &&
            raw.native_primitive_shading_rate == 0u &&
            raw.native_attachment_shading_rate == 0u &&
            raw.emulated_vrs == 0u && raw.provenance_flags == 0u,
            "NATIVE_HW VRS contract mismatch");

    /* (b) SOFTWARE_TIER1 mode (normal) */
    device->device_info.bc250_vrs_mode = BC250_VRS_MODE_SOFTWARE_TIER1;
    device->d3d12_caps.options6.VariableShadingRateTier = D3D12_VARIABLE_SHADING_RATE_TIER_1;
    hr = vkd3d_adapter_caps_get_vrs_contract(&caps, &raw);
    CHECK(SUCCEEDED(hr) && raw.native_pipeline_shading_rate == 0u &&
            raw.native_primitive_shading_rate == 0u &&
            raw.native_attachment_shading_rate == 0u &&
            raw.non_trivial_combiner_ops == 0u &&
            raw.shading_rate_image_tile_size == 0u &&
            raw.emulated_vrs == 0u &&
            raw.provenance_flags == VKD3D_VRS_PROVENANCE_FLAG_SOFTWARE_TIER1,
            "SOFTWARE_TIER1 VRS contract mismatch");

    /* (c) SOFTWARE_TIER1 mode with VKD3D_FEATURE_LEVEL Tier 2 override -> emulated_vrs == 1 */
    device->d3d12_caps.options6.VariableShadingRateTier = D3D12_VARIABLE_SHADING_RATE_TIER_2;
    hr = vkd3d_adapter_caps_get_vrs_contract(&caps, &raw);
    CHECK(SUCCEEDED(hr) && raw.native_pipeline_shading_rate == 0u &&
            raw.emulated_vrs == 1u &&
            raw.provenance_flags == VKD3D_VRS_PROVENANCE_FLAG_SOFTWARE_TIER1,
            "SOFTWARE_TIER1 + Tier 2 override must set emulated_vrs=1");

    /* (c2) SOFTWARE_TIER2 mode: full BC-250 Tier 2 profile (tile 8x8, non-trivial combiners) */
    device->vk_info.KHR_fragment_shading_rate = true;
    device->device_info.fragment_shading_rate_features.pipelineFragmentShadingRate = VK_TRUE;
    device->device_info.fragment_shading_rate_features.primitiveFragmentShadingRate = VK_TRUE;
    device->device_info.fragment_shading_rate_features.attachmentFragmentShadingRate = VK_TRUE;
    device->device_info.fragment_shading_rate_properties.minFragmentShadingRateAttachmentTexelSize.width = 8;
    device->device_info.fragment_shading_rate_properties.minFragmentShadingRateAttachmentTexelSize.height = 8;
    device->device_info.fragment_shading_rate_properties.maxFragmentShadingRateAttachmentTexelSize.width = 8;
    device->device_info.fragment_shading_rate_properties.maxFragmentShadingRateAttachmentTexelSize.height = 8;
    device->device_info.fragment_shading_rate_properties.fragmentShadingRateNonTrivialCombinerOps = VK_TRUE;
    device->device_info.fragment_shading_rate_properties.fragmentShadingRateStrictMultiplyCombiner = VK_TRUE;
    device->device_info.fragment_shading_rate_properties.fragmentShadingRateWithShaderSampleMask = VK_TRUE;
    device->device_info.fragment_shading_rate_properties.primitiveFragmentShadingRateWithMultipleViewports = VK_TRUE;
    device->device_info.bc250_vrs_mode = BC250_VRS_MODE_SOFTWARE_TIER2;
    device->d3d12_caps.options6.VariableShadingRateTier = D3D12_VARIABLE_SHADING_RATE_TIER_2;
    device->d3d12_caps.options6.AdditionalShadingRatesSupported = FALSE;
    device->d3d12_caps.options7.MeshShaderTier = D3D12_MESH_SHADER_TIER_NOT_SUPPORTED;
    hr = vkd3d_adapter_caps_get_vrs_contract(&caps, &raw);
    CHECK(SUCCEEDED(hr) && raw.native_pipeline_shading_rate == 0u &&
            raw.native_primitive_shading_rate == 0u &&
            raw.native_attachment_shading_rate == 0u &&
            raw.non_trivial_combiner_ops == 1u &&
            raw.shading_rate_image_tile_size == 8u &&
            raw.emulated_vrs == 0u &&
            raw.provenance_flags == VKD3D_VRS_PROVENANCE_FLAG_SOFTWARE_TIER2,
            "SOFTWARE_TIER2 full profile VRS contract mismatch");

    /* (c3) SOFTWARE_TIER2 missing Tier 2 (attachment=FALSE) + options6==TIER_2 -> emulated_vrs=1 */
    device->device_info.fragment_shading_rate_features.attachmentFragmentShadingRate = VK_FALSE;
    device->d3d12_caps.options6.VariableShadingRateTier = D3D12_VARIABLE_SHADING_RATE_TIER_2;
    hr = vkd3d_adapter_caps_get_vrs_contract(&caps, &raw);
    CHECK(SUCCEEDED(hr) && raw.native_pipeline_shading_rate == 0u &&
            raw.native_primitive_shading_rate == 0u &&
            raw.native_attachment_shading_rate == 0u &&
            raw.non_trivial_combiner_ops == 0u &&
            raw.shading_rate_image_tile_size == 0u &&
            raw.emulated_vrs == 1u &&
            raw.provenance_flags == VKD3D_VRS_PROVENANCE_FLAG_SOFTWARE_TIER2,
            "SOFTWARE_TIER2 missing attachment + TIER_2 must set emulated_vrs=1");

    /* (c4) SOFTWARE_TIER2 missing Tier 2 (tile {0,0}) + options6==TIER_2 -> emulated_vrs=1 */
    device->device_info.fragment_shading_rate_features.attachmentFragmentShadingRate = VK_TRUE;
    device->device_info.fragment_shading_rate_properties.minFragmentShadingRateAttachmentTexelSize.width = 0;
    device->device_info.fragment_shading_rate_properties.minFragmentShadingRateAttachmentTexelSize.height = 0;
    device->device_info.fragment_shading_rate_properties.maxFragmentShadingRateAttachmentTexelSize.width = 0;
    device->device_info.fragment_shading_rate_properties.maxFragmentShadingRateAttachmentTexelSize.height = 0;
    device->d3d12_caps.options6.VariableShadingRateTier = D3D12_VARIABLE_SHADING_RATE_TIER_2;
    hr = vkd3d_adapter_caps_get_vrs_contract(&caps, &raw);
    CHECK(SUCCEEDED(hr) && raw.non_trivial_combiner_ops == 0u &&
            raw.shading_rate_image_tile_size == 0u &&
            raw.emulated_vrs == 1u &&
            raw.provenance_flags == VKD3D_VRS_PROVENANCE_FLAG_SOFTWARE_TIER2,
            "SOFTWARE_TIER2 tile {0,0} + TIER_2 must set emulated_vrs=1");

    /* (c5) SOFTWARE_TIER2 missing Tier 2 + options6==TIER_1 -> clean degrade (emulated_vrs=0) */
    device->device_info.fragment_shading_rate_features.attachmentFragmentShadingRate = VK_FALSE;
    device->d3d12_caps.options6.VariableShadingRateTier = D3D12_VARIABLE_SHADING_RATE_TIER_1;
    hr = vkd3d_adapter_caps_get_vrs_contract(&caps, &raw);
    CHECK(SUCCEEDED(hr) && raw.non_trivial_combiner_ops == 0u &&
            raw.shading_rate_image_tile_size == 0u &&
            raw.emulated_vrs == 0u &&
            raw.provenance_flags == VKD3D_VRS_PROVENANCE_FLAG_SOFTWARE_TIER2,
            "SOFTWARE_TIER2 missing Tier 2 + TIER_1 must degrade cleanly with emulated_vrs=0");

    /* (c6) SOFTWARE_TIER2 missing both Tier 1 & Tier 2 (KHR_fragment_shading_rate=false) + TIER_1 -> emulated_vrs=1 */
    device->vk_info.KHR_fragment_shading_rate = false;
    device->d3d12_caps.options6.VariableShadingRateTier = D3D12_VARIABLE_SHADING_RATE_TIER_1;
    hr = vkd3d_adapter_caps_get_vrs_contract(&caps, &raw);
    CHECK(SUCCEEDED(hr) && raw.non_trivial_combiner_ops == 0u &&
            raw.shading_rate_image_tile_size == 0u &&
            raw.emulated_vrs == 1u &&
            raw.provenance_flags == VKD3D_VRS_PROVENANCE_FLAG_SOFTWARE_TIER2,
            "SOFTWARE_TIER2 without KHR_fragment_shading_rate + TIER_1 must set emulated_vrs=1");

    /* Restore Tier 1 baseline for remaining tests. */
    device->vk_info.KHR_fragment_shading_rate = true;
    device->device_info.fragment_shading_rate_features.pipelineFragmentShadingRate = VK_TRUE;
    device->device_info.fragment_shading_rate_features.primitiveFragmentShadingRate = VK_FALSE;
    device->device_info.fragment_shading_rate_features.attachmentFragmentShadingRate = VK_FALSE;
    device->device_info.fragment_shading_rate_properties.fragmentShadingRateNonTrivialCombinerOps = VK_FALSE;

    /* (d) NOOP_STUB mode */
    device->device_info.bc250_vrs_mode = BC250_VRS_MODE_NOOP_STUB;
    device->d3d12_caps.options6.VariableShadingRateTier = D3D12_VARIABLE_SHADING_RATE_TIER_2;
    hr = vkd3d_adapter_caps_get_vrs_contract(&caps, &raw);
    CHECK(SUCCEEDED(hr) && raw.native_pipeline_shading_rate == 0u &&
            raw.emulated_vrs == 1u &&
            raw.provenance_flags == VKD3D_VRS_PROVENANCE_FLAG_NOOP_STUB,
            "NOOP_STUB VRS contract mismatch");

    /* (e) NONE mode without/with override */
    device->device_info.bc250_vrs_mode = BC250_VRS_MODE_NONE;
    device->d3d12_caps.options6.VariableShadingRateTier = D3D12_VARIABLE_SHADING_RATE_TIER_NOT_SUPPORTED;
    hr = vkd3d_adapter_caps_get_vrs_contract(&caps, &raw);
    CHECK(SUCCEEDED(hr) && raw.native_pipeline_shading_rate == 0u &&
            raw.emulated_vrs == 0u && raw.provenance_flags == 0u,
            "NONE VRS contract without override mismatch");

    device->d3d12_caps.options6.VariableShadingRateTier = D3D12_VARIABLE_SHADING_RATE_TIER_2;
    hr = vkd3d_adapter_caps_get_vrs_contract(&caps, &raw);
    CHECK(SUCCEEDED(hr) && raw.native_pipeline_shading_rate == 0u &&
            raw.emulated_vrs == 1u && raw.provenance_flags == 0u,
            "NONE VRS contract with override mismatch");

    memset(&d32_fmt, 0, sizeof(d32_fmt));
    d32_fmt.dxgi_format = DXGI_FORMAT_D32_FLOAT;
    d32_fmt.vk_format = VK_FORMAT_D32_SFLOAT;
    d32_fmt.vk_aspect_mask = VK_IMAGE_ASPECT_DEPTH_BIT;

    /* (f) state.c:5031 UAV-only and DSV-only VRS dynamic state gate */
    memset(&pso, 0, sizeof(pso));
    pso.device = device;
    pso.pipeline_type = VKD3D_PIPELINE_TYPE_GRAPHICS;
    pso.graphics.rt_count = 0;
    pso.graphics.dsv_format = NULL;
    pso.graphics.stage_flags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    pso.graphics.ms_desc.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    dyn_flags = d3d12_graphics_pipeline_state_get_dynamic_state_flags(&pso, NULL);
    CHECK((dyn_flags & VKD3D_DYNAMIC_STATE_FRAGMENT_SHADING_RATE) != 0,
            "UAV-only PS draw (rt_count==0, dsv==0, FRAGMENT_BIT) must enable dynamic FSR");

    pso.graphics.stage_flags = VK_SHADER_STAGE_VERTEX_BIT;
    pso.graphics.dsv_format = &d32_fmt;
    dyn_flags = d3d12_graphics_pipeline_state_get_dynamic_state_flags(&pso, NULL);
    CHECK((dyn_flags & VKD3D_DYNAMIC_STATE_FRAGMENT_SHADING_RATE) != 0,
            "DSV-only draw (rt_count==0, dsv!=0) must enable dynamic FSR");

    pso.graphics.forced_sample_count = 4;
    dyn_flags = d3d12_graphics_pipeline_state_get_dynamic_state_flags(&pso, NULL);
    CHECK((dyn_flags & VKD3D_DYNAMIC_STATE_FRAGMENT_SHADING_RATE) == 0,
            "ForcedSampleCount draw must NOT enable dynamic FSR");

    /* (g) command.c:25717 Tier 1 combiner clamping */
    list = create_mock_direct_list(device, &alloc);
    ID3D12GraphicsCommandList10_RSSetShadingRate(&list->ID3D12GraphicsCommandList_iface,
            D3D12_SHADING_RATE_2X2, combiners);
    CHECK(list->dynamic_state.fragment_shading_rate.fragment_size.width == 2 &&
            list->dynamic_state.fragment_shading_rate.fragment_size.height == 2 &&
            list->dynamic_state.fragment_shading_rate.combiner_ops[0] ==
                    VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR &&
            list->dynamic_state.fragment_shading_rate.combiner_ops[1] ==
                    VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR,
            "Tier 1 RSSetShadingRate must clamp combiner_ops to {KEEP, KEEP}");

    /* Tier 2 preserves non-KEEP combiners. */
    device->device_info.fragment_shading_rate_features.primitiveFragmentShadingRate = VK_TRUE;
    device->device_info.fragment_shading_rate_features.attachmentFragmentShadingRate = VK_TRUE;
    ID3D12GraphicsCommandList10_RSSetShadingRate(&list->ID3D12GraphicsCommandList_iface,
            D3D12_SHADING_RATE_2X1, combiners);
    CHECK(list->dynamic_state.fragment_shading_rate.fragment_size.width == 2 &&
            list->dynamic_state.fragment_shading_rate.fragment_size.height == 1 &&
            list->dynamic_state.fragment_shading_rate.combiner_ops[0] ==
                    VK_FRAGMENT_SHADING_RATE_COMBINER_OP_MAX_KHR &&
            list->dynamic_state.fragment_shading_rate.combiner_ops[1] ==
                    VK_FRAGMENT_SHADING_RATE_COMBINER_OP_REPLACE_KHR,
            "Tier 2 RSSetShadingRate must preserve non-KEEP combiner_ops");

    ID3D12GraphicsCommandList10_Release(&list->ID3D12GraphicsCommandList_iface);
    ID3D12CommandAllocator_Release(&alloc->ID3D12CommandAllocator_iface);
    free(device);
}

/* --------------------------------------------------------------------------
 * 6. WriteBufferImmediate batching and ordering (d3cc07b7)
 * -------------------------------------------------------------------------- */
static void test_wbi_batch_ordering(void)
{
    struct d3d12_device *device;
    struct d3d12_command_allocator *alloc = NULL;
    struct d3d12_command_list *list;
    struct vkd3d_unique_resource ures;
    const VkBuffer vk_buf = (VkBuffer)(uintptr_t)0x9001u;
    const D3D12_GPU_VIRTUAL_ADDRESS base_va = 0x10000000ull;

    mock_reset();
    device = create_mock_device();
    device->vk_info.AMD_buffer_marker = true;
    vkd3d_va_map_init(&device->memory_allocator.va_map);

    memset(&ures, 0, sizeof(ures));
    ures.va = base_va;
    ures.size = 4096;
    ures.vk_buffer = vk_buf;
    vkd3d_va_map_insert(&device->memory_allocator.va_map, &ures);

    list = create_mock_direct_list(device, &alloc);

    /* (a) DEFAULT -> MARKER_OUT -> DEFAULT (non-contiguous tail):
     *     vkCmdWriteBufferMarkerAMD must advance `first = i + 1` so the following
     *     DEFAULT entry writes to its own offset (252) rather than stale offset 4. */
    {
        const D3D12_WRITEBUFFERIMMEDIATE_PARAMETER params[3] = {
            { base_va + 0,   0x11111111u },
            { base_va + 4,   0x22222222u },
            { base_va + 252, 0x1234567Fu },
        };
        const D3D12_WRITEBUFFERIMMEDIATE_MODE modes[3] = {
            D3D12_WRITEBUFFERIMMEDIATE_MODE_DEFAULT,
            D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_OUT,
            D3D12_WRITEBUFFERIMMEDIATE_MODE_DEFAULT,
        };
        g_mock.wbi_op_count = 0;
        ID3D12GraphicsCommandList10_WriteBufferImmediate(&list->ID3D12GraphicsCommandList_iface, 3, params, modes);
        CHECK(g_mock.wbi_op_count == 3, "DEFAULT->MARKER_OUT->DEFAULT emits 3 ops (got %u)", g_mock.wbi_op_count);
        CHECK(!g_mock.wbi_ops[0].is_marker && g_mock.wbi_ops[0].offset == 0 &&
                g_mock.wbi_ops[0].size == 4 && g_mock.wbi_ops[0].values[0] == 0x11111111u,
                "op0: UpdateBuffer(off=0, sz=4, 0x11111111)");
        CHECK(g_mock.wbi_ops[1].is_marker && g_mock.wbi_ops[1].stage == VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT &&
                g_mock.wbi_ops[1].offset == 4 && g_mock.wbi_ops[1].values[0] == 0x22222222u,
                "op1: WriteBufferMarkerAMD(BOTTOM_OF_PIPE, off=4, 0x22222222)");
        CHECK(!g_mock.wbi_ops[2].is_marker && g_mock.wbi_ops[2].offset == 252 &&
                g_mock.wbi_ops[2].size == 4 && g_mock.wbi_ops[2].values[0] == 0x1234567Fu,
                "op2: UpdateBuffer(off=252, sz=4, 0x1234567F) (got off=%llu sz=%llu val=%#x)",
                (unsigned long long)g_mock.wbi_ops[2].offset, (unsigned long long)g_mock.wbi_ops[2].size,
                g_mock.wbi_ops[2].values[0]);
    }

    /* (b) DEFAULT -> MARKER_OUT -> DEFAULT + contiguous DEFAULT coalescing. */
    {
        const D3D12_WRITEBUFFERIMMEDIATE_PARAMETER params[4] = {
            { base_va + 0,  0x01010101u },
            { base_va + 4,  0x02020202u },
            { base_va + 8,  0x03030303u },
            { base_va + 12, 0x04040404u },
        };
        const D3D12_WRITEBUFFERIMMEDIATE_MODE modes[4] = {
            D3D12_WRITEBUFFERIMMEDIATE_MODE_DEFAULT,
            D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_OUT,
            D3D12_WRITEBUFFERIMMEDIATE_MODE_DEFAULT,
            D3D12_WRITEBUFFERIMMEDIATE_MODE_DEFAULT,
        };
        g_mock.wbi_op_count = 0;
        ID3D12GraphicsCommandList10_WriteBufferImmediate(&list->ID3D12GraphicsCommandList_iface, 4, params, modes);
        CHECK(g_mock.wbi_op_count == 3, "DEFAULT->MARKER_OUT->2xDEFAULT emits 3 ops (got %u)", g_mock.wbi_op_count);
        CHECK(!g_mock.wbi_ops[2].is_marker && g_mock.wbi_ops[2].offset == 8 && g_mock.wbi_ops[2].size == 8 &&
                g_mock.wbi_ops[2].values[0] == 0x03030303u && g_mock.wbi_ops[2].values[1] == 0x04040404u,
                "op2: coalesced UpdateBuffer(off=8, sz=8, {0x03030303, 0x04040404})");
    }

    /* (c) DEFAULT -> MARKER_IN -> DEFAULT: MARKER_IN must NOT reorder before earlier batched DEFAULT. */
    {
        const D3D12_WRITEBUFFERIMMEDIATE_PARAMETER params[3] = {
            { base_va + 16, 0xAAAAAAAAu },
            { base_va + 20, 0xBBBBBBBBu },
            { base_va + 24, 0xCCCCCCCCu },
        };
        const D3D12_WRITEBUFFERIMMEDIATE_MODE modes[3] = {
            D3D12_WRITEBUFFERIMMEDIATE_MODE_DEFAULT,
            D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_IN,
            D3D12_WRITEBUFFERIMMEDIATE_MODE_DEFAULT,
        };
        g_mock.wbi_op_count = 0;
        ID3D12GraphicsCommandList10_WriteBufferImmediate(&list->ID3D12GraphicsCommandList_iface, 3, params, modes);
        CHECK(g_mock.wbi_op_count == 3, "DEFAULT->MARKER_IN->DEFAULT emits 3 ops (got %u)", g_mock.wbi_op_count);
        CHECK(!g_mock.wbi_ops[0].is_marker && g_mock.wbi_ops[0].offset == 16 &&
                g_mock.wbi_ops[0].values[0] == 0xAAAAAAAAu,
                "op0: DEFAULT stays first (off=16)");
        CHECK(g_mock.wbi_ops[1].is_marker && g_mock.wbi_ops[1].stage == VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT &&
                g_mock.wbi_ops[1].offset == 20 && g_mock.wbi_ops[1].values[0] == 0xBBBBBBBBu,
                "op1: MARKER_IN stays second (TOP_OF_PIPE, off=20)");
        CHECK(!g_mock.wbi_ops[2].is_marker && g_mock.wbi_ops[2].offset == 24 &&
                g_mock.wbi_ops[2].size == 4 && g_mock.wbi_ops[2].values[0] == 0xCCCCCCCCu,
                "op2: trailing DEFAULT stays third (off=24, sz=4)");
    }

    /* (d) Inside active render pass: standalone MARKER_IN (batch_len == 0) emits directly without ending RP;
     *     DEFAULT followed by MARKER_IN preserves order and flushes cleanly. */
    {
        const D3D12_WRITEBUFFERIMMEDIATE_PARAMETER p_in = { base_va + 32, 0x55555555u };
        const D3D12_WRITEBUFFERIMMEDIATE_MODE m_in = D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_IN;
        const D3D12_WRITEBUFFERIMMEDIATE_PARAMETER p_pair[2] = {
            { base_va + 40, 0x66666666u },
            { base_va + 44, 0x77777777u },
        };
        const D3D12_WRITEBUFFERIMMEDIATE_MODE m_pair[2] = {
            D3D12_WRITEBUFFERIMMEDIATE_MODE_DEFAULT,
            D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_IN,
        };

        list->rendering_info.state_flags |= VKD3D_RENDERING_ACTIVE;
        g_mock.wbi_op_count = 0;
        ID3D12GraphicsCommandList10_WriteBufferImmediate(&list->ID3D12GraphicsCommandList_iface, 1, &p_in, &m_in);
        CHECK((list->rendering_info.state_flags & VKD3D_RENDERING_ACTIVE) != 0 &&
                g_mock.wbi_op_count == 1 && g_mock.wbi_ops[0].is_marker && g_mock.wbi_ops[0].offset == 32,
                "standalone MARKER_IN inside active RP emits directly without ending RP");

        g_mock.wbi_op_count = 0;
        ID3D12GraphicsCommandList10_WriteBufferImmediate(&list->ID3D12GraphicsCommandList_iface, 2, p_pair, m_pair);
        CHECK(!(list->rendering_info.state_flags & VKD3D_RENDERING_ACTIVE) &&
                g_mock.wbi_op_count == 2 && !g_mock.wbi_ops[0].is_marker && g_mock.wbi_ops[0].offset == 40 &&
                g_mock.wbi_ops[1].is_marker && g_mock.wbi_ops[1].offset == 44,
                "DEFAULT->MARKER_IN inside active RP preserves order and ends RP to flush");
    }

    /* (e) VKD3D_MAX_WBI_BATCH_SIZE boundary rollover: fill exact batch size ending with MARKER_OUT,
     *     followed by two non-contiguous DEFAULT entries in the same call. */
    {
        D3D12_WRITEBUFFERIMMEDIATE_PARAMETER params[VKD3D_MAX_WBI_BATCH_SIZE + 2];
        D3D12_WRITEBUFFERIMMEDIATE_MODE modes[VKD3D_MAX_WBI_BATCH_SIZE + 2];
        unsigned int k;

        for (k = 0; k < VKD3D_MAX_WBI_BATCH_SIZE - 1; ++k)
        {
            params[k].Dest = base_va + k * sizeof(uint32_t);
            params[k].Value = 0x1000u + k;
            modes[k] = D3D12_WRITEBUFFERIMMEDIATE_MODE_DEFAULT;
        }
        params[VKD3D_MAX_WBI_BATCH_SIZE - 1].Dest = base_va + 512;
        params[VKD3D_MAX_WBI_BATCH_SIZE - 1].Value = 0xDEAD0001u;
        modes[VKD3D_MAX_WBI_BATCH_SIZE - 1] = D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_OUT;

        params[VKD3D_MAX_WBI_BATCH_SIZE].Dest = base_va + 768;
        params[VKD3D_MAX_WBI_BATCH_SIZE].Value = 0xCAFE0002u;
        modes[VKD3D_MAX_WBI_BATCH_SIZE] = D3D12_WRITEBUFFERIMMEDIATE_MODE_DEFAULT;

        params[VKD3D_MAX_WBI_BATCH_SIZE + 1].Dest = base_va + 1024;
        params[VKD3D_MAX_WBI_BATCH_SIZE + 1].Value = 0xBEEF0003u;
        modes[VKD3D_MAX_WBI_BATCH_SIZE + 1] = D3D12_WRITEBUFFERIMMEDIATE_MODE_DEFAULT;

        g_mock.wbi_op_count = 0;
        ID3D12GraphicsCommandList10_WriteBufferImmediate(&list->ID3D12GraphicsCommandList_iface,
                VKD3D_MAX_WBI_BATCH_SIZE + 2, params, modes);
        CHECK(g_mock.wbi_op_count == 4, "MAX_WBI_BATCH_SIZE+2 emits 4 ops (got %u)", g_mock.wbi_op_count);
        CHECK(!g_mock.wbi_ops[0].is_marker && g_mock.wbi_ops[0].offset == 0 &&
                g_mock.wbi_ops[0].size == (VKD3D_MAX_WBI_BATCH_SIZE - 1) * sizeof(uint32_t) &&
                g_mock.wbi_ops[0].values[0] == 0x1000u &&
                g_mock.wbi_ops[0].values[VKD3D_MAX_WBI_BATCH_SIZE - 2] == 0x1000u + VKD3D_MAX_WBI_BATCH_SIZE - 2,
                "rollover op0: coalesced UpdateBuffer for first MAX-1 entries");
        CHECK(g_mock.wbi_ops[1].is_marker && g_mock.wbi_ops[1].offset == 512 &&
                g_mock.wbi_ops[1].values[0] == 0xDEAD0001u,
                "rollover op1: MARKER_OUT at batch boundary");
        CHECK(!g_mock.wbi_ops[2].is_marker && g_mock.wbi_ops[2].offset == 768 &&
                g_mock.wbi_ops[2].size == 4 && g_mock.wbi_ops[2].values[0] == 0xCAFE0002u,
                "rollover op2: post-boundary DEFAULT at offset 768");
        CHECK(!g_mock.wbi_ops[3].is_marker && g_mock.wbi_ops[3].offset == 1024 &&
                g_mock.wbi_ops[3].size == 4 && g_mock.wbi_ops[3].values[0] == 0xBEEF0003u,
                "rollover op3: trailing DEFAULT at offset 1024");
    }

    ID3D12GraphicsCommandList10_Release(&list->ID3D12GraphicsCommandList_iface);
    ID3D12CommandAllocator_Release(&alloc->ID3D12CommandAllocator_iface);
    vkd3d_va_map_remove(&device->memory_allocator.va_map, &ures);
    vkd3d_va_map_cleanup(&device->memory_allocator.va_map);
    free(device);
}

int main(void)
{
    test_programmable_sample_positions();
    test_view_instancing();
    test_deferred_clear_flushes();
    test_copy_tiles_hardening();
    test_sw_vrs_contract_plumbing();
    test_wbi_batch_ordering();

    printf("batch17_g5_test: %u checks, %u failures\n", checks, failures);
    return failures ? 1 : 0;
}
