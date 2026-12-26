/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: LGPL-2.1-or-later
 * Offline host tests for BD-495: indirect ray tracing with root arguments via
 * VK_EXT_device_generated_commands (VK_INDIRECT_COMMANDS_TOKEN_TYPE_TRACE_RAYS2_EXT).
 * No GPU or Vulkan driver required.
 */
#define VKD3D_DBG_CHANNEL VKD3D_DBG_CHANNEL_API

#include "../vkd3d/vkd3d_private.h"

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

#define TEST_RT_DGC_STAGES \
        (VK_SHADER_STAGE_RAYGEN_BIT_KHR | \
         VK_SHADER_STAGE_ANY_HIT_BIT_KHR | \
         VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR | \
         VK_SHADER_STAGE_MISS_BIT_KHR | \
         VK_SHADER_STAGE_INTERSECTION_BIT_KHR | \
         VK_SHADER_STAGE_CALLABLE_BIT_KHR)

struct mock_dgc_layout_call
{
    VkIndirectCommandsLayoutUsageFlagsEXT flags;
    VkShaderStageFlags shader_stages;
    uint32_t indirect_stride;
    VkPipelineLayout pipeline_layout;
    uint32_t token_count;
    VkIndirectCommandsLayoutTokenEXT tokens[8];
    VkIndirectCommandsPushConstantTokenEXT pc_tokens[8];
};

struct mock_patch_command
{
    uint32_t token;
    uint32_t src_offset;
    uint32_t dst_offset;
};

static struct
{
    uint64_t next_handle;
    unsigned int layout_calls;
    struct mock_dgc_layout_call layouts[4];

    unsigned int compute_pipeline_calls;
    uint32_t last_workgroup_size_x;

    uint8_t mapped_patch_buf[4096];
    VkDeviceSize last_buffer_size;

    unsigned int seq_counter;
    unsigned int end_rendering_calls;
    unsigned int end_rendering_seq;

    unsigned int bind_pipeline_calls;
    unsigned int bind_pipeline_seq;
    VkPipelineBindPoint last_bind_point;
    VkPipeline last_bound_pipeline;

    unsigned int set_stack_size_calls;
    unsigned int set_stack_size_seq;
    uint32_t last_stack_size;

    unsigned int mem_req_calls;
    VkPipeline last_mem_req_pipeline;
    VkIndirectCommandsLayoutEXT last_mem_req_layout;

    unsigned int exec_dgc_calls;
    VkBool32 last_exec_is_preprocessed;
    VkShaderStageFlags last_exec_shader_stages;
    VkPipeline last_exec_pipeline;
    VkIndirectCommandsLayoutEXT last_exec_layout;
    VkDeviceAddress last_exec_indirect_va;
    VkDeviceSize last_exec_indirect_size;
    VkDeviceAddress last_exec_count_va;
    uint32_t last_exec_max_seq;

    unsigned int push_constants_calls;
} g_mock;

static void mock_reset(void)
{
    memset(&g_mock, 0, sizeof(g_mock));
    g_mock.next_handle = 0x1000u;
}

static VkResult VKAPI_CALL mock_vkCreateIndirectCommandsLayoutEXT(VkDevice device,
        const VkIndirectCommandsLayoutCreateInfoEXT *pCreateInfo,
        const VkAllocationCallbacks *pAllocator,
        VkIndirectCommandsLayoutEXT *pIndirectCommandsLayout)
{
    (void)device;
    (void)pAllocator;

    if (g_mock.layout_calls < ARRAY_SIZE(g_mock.layouts))
    {
        struct mock_dgc_layout_call *dst = &g_mock.layouts[g_mock.layout_calls];
        uint32_t i;

        memset(dst, 0, sizeof(*dst));
        dst->flags = pCreateInfo->flags;
        dst->shader_stages = pCreateInfo->shaderStages;
        dst->indirect_stride = pCreateInfo->indirectStride;
        dst->pipeline_layout = pCreateInfo->pipelineLayout;
        dst->token_count = pCreateInfo->tokenCount;
        for (i = 0; i < pCreateInfo->tokenCount && i < ARRAY_SIZE(dst->tokens); i++)
        {
            dst->tokens[i] = pCreateInfo->pTokens[i];
            if ((dst->tokens[i].type == VK_INDIRECT_COMMANDS_TOKEN_TYPE_PUSH_CONSTANT_EXT ||
                    dst->tokens[i].type == VK_INDIRECT_COMMANDS_TOKEN_TYPE_PUSH_DATA_EXT ||
                    dst->tokens[i].type == VK_INDIRECT_COMMANDS_TOKEN_TYPE_SEQUENCE_INDEX_EXT ||
                    dst->tokens[i].type == VK_INDIRECT_COMMANDS_TOKEN_TYPE_PUSH_DATA_SEQUENCE_INDEX_EXT) &&
                    pCreateInfo->pTokens[i].data.pPushConstant)
            {
                dst->pc_tokens[i] = *pCreateInfo->pTokens[i].data.pPushConstant;
                dst->tokens[i].data.pPushConstant = &dst->pc_tokens[i];
            }
        }
    }
    g_mock.layout_calls++;
    *pIndirectCommandsLayout = (VkIndirectCommandsLayoutEXT)(uintptr_t)(g_mock.next_handle++);
    return VK_SUCCESS;
}

static void VKAPI_CALL mock_vkDestroyIndirectCommandsLayoutEXT(VkDevice device,
        VkIndirectCommandsLayoutEXT layout, const VkAllocationCallbacks *pAllocator)
{
    (void)device;
    (void)layout;
    (void)pAllocator;
}

static VkResult VKAPI_CALL mock_vkCreateBuffer(VkDevice device, const VkBufferCreateInfo *pCreateInfo,
        const VkAllocationCallbacks *pAllocator, VkBuffer *pBuffer)
{
    (void)device;
    (void)pAllocator;
    g_mock.last_buffer_size = pCreateInfo->size;
    *pBuffer = (VkBuffer)(uintptr_t)(g_mock.next_handle++);
    return VK_SUCCESS;
}

static void VKAPI_CALL mock_vkDestroyBuffer(VkDevice device, VkBuffer buffer,
        const VkAllocationCallbacks *pAllocator)
{
    (void)device;
    (void)buffer;
    (void)pAllocator;
}

static void VKAPI_CALL mock_vkGetBufferMemoryRequirements(VkDevice device, VkBuffer buffer,
        VkMemoryRequirements *pMemoryRequirements)
{
    (void)device;
    (void)buffer;
    pMemoryRequirements->size = g_mock.last_buffer_size ? g_mock.last_buffer_size : 256;
    pMemoryRequirements->alignment = 16;
    pMemoryRequirements->memoryTypeBits = 1u;
}

static VkResult VKAPI_CALL mock_vkAllocateMemory(VkDevice device, const VkMemoryAllocateInfo *pAllocateInfo,
        const VkAllocationCallbacks *pAllocator, VkDeviceMemory *pMemory)
{
    (void)device;
    (void)pAllocateInfo;
    (void)pAllocator;
    *pMemory = (VkDeviceMemory)(uintptr_t)(g_mock.next_handle++);
    return VK_SUCCESS;
}

static void VKAPI_CALL mock_vkFreeMemory(VkDevice device, VkDeviceMemory memory,
        const VkAllocationCallbacks *pAllocator)
{
    (void)device;
    (void)memory;
    (void)pAllocator;
}

static VkResult VKAPI_CALL mock_vkBindBufferMemory2(VkDevice device, uint32_t bindInfoCount,
        const VkBindBufferMemoryInfo *pBindInfos)
{
    (void)device;
    (void)bindInfoCount;
    (void)pBindInfos;
    return VK_SUCCESS;
}

static VkDeviceAddress VKAPI_CALL mock_vkGetBufferDeviceAddress(VkDevice device,
        const VkBufferDeviceAddressInfo *pInfo)
{
    (void)device;
    (void)pInfo;
    return 0x20000000ull;
}

static VkResult VKAPI_CALL mock_vkMapMemory(VkDevice device, VkDeviceMemory memory,
        VkDeviceSize offset, VkDeviceSize size, VkMemoryMapFlags flags, void **ppData)
{
    (void)device;
    (void)memory;
    (void)offset;
    (void)size;
    (void)flags;
    *ppData = g_mock.mapped_patch_buf;
    return VK_SUCCESS;
}

static void VKAPI_CALL mock_vkUnmapMemory(VkDevice device, VkDeviceMemory memory)
{
    (void)device;
    (void)memory;
}

static VkResult VKAPI_CALL mock_vkCreateComputePipelines(VkDevice device, VkPipelineCache cache,
        uint32_t createInfoCount, const VkComputePipelineCreateInfo *pCreateInfos,
        const VkAllocationCallbacks *pAllocator, VkPipeline *pPipelines)
{
    uint32_t i;
    (void)device;
    (void)cache;
    (void)pAllocator;
    for (i = 0; i < createInfoCount; i++)
    {
        if (pCreateInfos[i].stage.pSpecializationInfo &&
                pCreateInfos[i].stage.pSpecializationInfo->pData &&
                pCreateInfos[i].stage.pSpecializationInfo->dataSize >= sizeof(uint32_t))
        {
            g_mock.last_workgroup_size_x = *(const uint32_t *)pCreateInfos[i].stage.pSpecializationInfo->pData;
        }
        pPipelines[i] = (VkPipeline)(uintptr_t)(g_mock.next_handle++);
    }
    g_mock.compute_pipeline_calls += createInfoCount;
    return VK_SUCCESS;
}

static void VKAPI_CALL mock_vkDestroyPipeline(VkDevice device, VkPipeline pipeline,
        const VkAllocationCallbacks *pAllocator)
{
    (void)device;
    (void)pipeline;
    (void)pAllocator;
}

static VkResult VKAPI_CALL mock_vkCreateShaderModule(VkDevice device,
        const VkShaderModuleCreateInfo *pCreateInfo, const VkAllocationCallbacks *pAllocator,
        VkShaderModule *pShaderModule)
{
    (void)device;
    (void)pCreateInfo;
    (void)pAllocator;
    *pShaderModule = (VkShaderModule)(uintptr_t)(g_mock.next_handle++);
    return VK_SUCCESS;
}

static void VKAPI_CALL mock_vkDestroyShaderModule(VkDevice device, VkShaderModule module,
        const VkAllocationCallbacks *pAllocator)
{
    (void)device;
    (void)module;
    (void)pAllocator;
}

static void VKAPI_CALL mock_vkCmdEndRendering(VkCommandBuffer cmd)
{
    (void)cmd;
    g_mock.end_rendering_calls++;
    g_mock.end_rendering_seq = ++g_mock.seq_counter;
}

static void VKAPI_CALL mock_vkCmdBindPipeline(VkCommandBuffer cmd,
        VkPipelineBindPoint bindPoint, VkPipeline pipeline)
{
    (void)cmd;
    g_mock.bind_pipeline_calls++;
    g_mock.bind_pipeline_seq = ++g_mock.seq_counter;
    g_mock.last_bind_point = bindPoint;
    g_mock.last_bound_pipeline = pipeline;
}

static void VKAPI_CALL mock_vkCmdSetRayTracingPipelineStackSizeKHR(VkCommandBuffer cmd,
        uint32_t pipelineStackSize)
{
    (void)cmd;
    g_mock.set_stack_size_calls++;
    g_mock.set_stack_size_seq = ++g_mock.seq_counter;
    g_mock.last_stack_size = pipelineStackSize;
}

static void VKAPI_CALL mock_vkGetGeneratedCommandsMemoryRequirementsEXT(VkDevice device,
        const VkGeneratedCommandsMemoryRequirementsInfoEXT *pInfo,
        VkMemoryRequirements2 *pMemoryRequirements)
{
    const VkGeneratedCommandsPipelineInfoEXT *pipe_info = pInfo->pNext;
    (void)device;
    g_mock.mem_req_calls++;
    g_mock.last_mem_req_layout = pInfo->indirectCommandsLayout;
    g_mock.last_mem_req_pipeline = pipe_info ? pipe_info->pipeline : VK_NULL_HANDLE;
    pMemoryRequirements->memoryRequirements.size = 256;
    pMemoryRequirements->memoryRequirements.alignment = 64;
    pMemoryRequirements->memoryRequirements.memoryTypeBits = 1u;
}

static void VKAPI_CALL mock_vkCmdExecuteGeneratedCommandsEXT(VkCommandBuffer cmd,
        VkBool32 isPreprocessed, const VkGeneratedCommandsInfoEXT *pGeneratedCommandsInfo)
{
    const VkGeneratedCommandsPipelineInfoEXT *pipe_info = pGeneratedCommandsInfo->pNext;
    (void)cmd;
    g_mock.exec_dgc_calls++;
    g_mock.last_exec_is_preprocessed = isPreprocessed;
    g_mock.last_exec_shader_stages = pGeneratedCommandsInfo->shaderStages;
    g_mock.last_exec_layout = pGeneratedCommandsInfo->indirectCommandsLayout;
    g_mock.last_exec_pipeline = pipe_info ? pipe_info->pipeline : VK_NULL_HANDLE;
    g_mock.last_exec_indirect_va = pGeneratedCommandsInfo->indirectAddress;
    g_mock.last_exec_indirect_size = pGeneratedCommandsInfo->indirectAddressSize;
    g_mock.last_exec_count_va = pGeneratedCommandsInfo->sequenceCountAddress;
    g_mock.last_exec_max_seq = pGeneratedCommandsInfo->maxSequenceCount;
}

static void VKAPI_CALL mock_vkCmdPushConstants(VkCommandBuffer cmd, VkPipelineLayout layout,
        VkShaderStageFlags stageFlags, uint32_t offset, uint32_t size, const void *pValues)
{
    (void)cmd;
    (void)layout;
    (void)stageFlags;
    (void)offset;
    (void)size;
    (void)pValues;
    g_mock.push_constants_calls++;
}

static void VKAPI_CALL mock_vkCmdPipelineBarrier2(VkCommandBuffer cmd, const VkDependencyInfo *pDep)
{
    (void)cmd;
    (void)pDep;
}

static void VKAPI_CALL mock_vkCmdDispatch(VkCommandBuffer cmd, uint32_t x, uint32_t y, uint32_t z)
{
    (void)cmd;
    (void)x;
    (void)y;
    (void)z;
}

static struct d3d12_device *create_mock_device(VkShaderStageFlags dgc_stages)
{
    struct d3d12_device *device = calloc(1, sizeof(*device));
    CHECK(device != NULL, "Failed to allocate mock device");
    if (!device)
        return NULL;

    device->refcount = 1;
    device->vk_device = (VkDevice)(uintptr_t)0xBEEFu;

    device->memory_properties.memoryTypeCount = 1;
    device->memory_properties.memoryTypes[0].propertyFlags =
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    device->memory_properties.memoryTypes[0].heapIndex = 0;
    device->memory_properties.memoryHeapCount = 1;
    device->memory_properties.memoryHeaps[0].size = 256ull * 1024ull * 1024ull;
    device->memory_properties.memoryHeaps[0].flags = VK_MEMORY_HEAP_DEVICE_LOCAL_BIT;

    device->device_info.properties2.properties.limits.maxPushConstantsSize = 256;
    device->device_info.vulkan_1_3_properties.maxBufferSize = 64ull * 1024ull * 1024ull;
    device->device_info.vulkan_1_1_properties.maxMemoryAllocationSize = 64ull * 1024ull * 1024ull;
    device->device_info.device_generated_commands_features.deviceGeneratedCommands = VK_TRUE;
    device->device_info.device_generated_commands_properties.supportedIndirectCommandsShaderStages = dgc_stages;
    device->device_info.device_generated_commands_properties.maxIndirectCommandsTokenCount = 16;
    device->device_info.device_generated_commands_properties.maxIndirectSequenceCount = 1024;
    device->device_info.vulkan_1_2_features.drawIndirectCount = VK_TRUE;
    device->device_info.acceleration_structure_features.accelerationStructure = VK_TRUE;
    device->device_info.ray_tracing_pipeline_features.rayTracingPipeline = VK_TRUE;
    device->device_info.ray_tracing_maintenance1_features.rayTracingMaintenance1 = VK_TRUE;
    device->device_info.ray_tracing_maintenance1_features.rayTracingPipelineTraceRaysIndirect2 = VK_TRUE;
    device->d3d12_caps.options5.RaytracingTier = D3D12_RAYTRACING_TIER_1_1;

    device->vk_procs.vkCreateIndirectCommandsLayoutEXT = mock_vkCreateIndirectCommandsLayoutEXT;
    device->vk_procs.vkDestroyIndirectCommandsLayoutEXT = mock_vkDestroyIndirectCommandsLayoutEXT;
    device->vk_procs.vkCreateBuffer = mock_vkCreateBuffer;
    device->vk_procs.vkDestroyBuffer = mock_vkDestroyBuffer;
    device->vk_procs.vkGetBufferMemoryRequirements = mock_vkGetBufferMemoryRequirements;
    device->vk_procs.vkAllocateMemory = mock_vkAllocateMemory;
    device->vk_procs.vkFreeMemory = mock_vkFreeMemory;
    device->vk_procs.vkBindBufferMemory2 = mock_vkBindBufferMemory2;
    device->vk_procs.vkGetBufferDeviceAddress = mock_vkGetBufferDeviceAddress;
    device->vk_procs.vkMapMemory = mock_vkMapMemory;
    device->vk_procs.vkUnmapMemory = mock_vkUnmapMemory;
    device->vk_procs.vkCreateComputePipelines = mock_vkCreateComputePipelines;
    device->vk_procs.vkDestroyPipeline = mock_vkDestroyPipeline;
    device->vk_procs.vkCreateShaderModule = mock_vkCreateShaderModule;
    device->vk_procs.vkDestroyShaderModule = mock_vkDestroyShaderModule;
    device->vk_procs.vkCmdEndRendering = mock_vkCmdEndRendering;
    device->vk_procs.vkCmdBindPipeline = mock_vkCmdBindPipeline;
    device->vk_procs.vkCmdSetRayTracingPipelineStackSizeKHR = mock_vkCmdSetRayTracingPipelineStackSizeKHR;
    device->vk_procs.vkGetGeneratedCommandsMemoryRequirementsEXT = mock_vkGetGeneratedCommandsMemoryRequirementsEXT;
    device->vk_procs.vkCmdExecuteGeneratedCommandsEXT = mock_vkCmdExecuteGeneratedCommandsEXT;
    device->vk_procs.vkCmdPushConstants = mock_vkCmdPushConstants;
    device->vk_procs.vkCmdPipelineBarrier2 = mock_vkCmdPipelineBarrier2;
    device->vk_procs.vkCmdDispatch = mock_vkCmdDispatch;

    device->meta_ops.device = device;
    device->meta_ops.execute_indirect.vk_pipeline_layout = (VkPipelineLayout)(uintptr_t)0x5000u;
    pthread_mutex_init(&device->meta_ops.execute_indirect.mutex, NULL);
    return device;
}

static void destroy_mock_device(struct d3d12_device *device)
{
    free(device->meta_ops.execute_indirect.pipelines);
    pthread_mutex_destroy(&device->meta_ops.execute_indirect.mutex);
    free(device);
}

static void init_mock_root_signature(struct d3d12_root_signature *rs,
        struct d3d12_device *device,
        struct vkd3d_shader_root_parameter *params,
        struct vkd3d_shader_push_constant_buffer *root_consts)
{
    extern CONST_VTBL struct ID3D12RootSignatureVtbl d3d12_root_signature_vtbl;

    memset(rs, 0, sizeof(*rs));
    memset(params, 0, sizeof(*params) * 2);
    memset(root_consts, 0, sizeof(*root_consts));

    rs->ID3D12RootSignature_iface.lpVtbl = &d3d12_root_signature_vtbl;
    rs->device = device;
    rs->refcount = 1;
    rs->internal_refcount = 1;
    rs->layout_compatibility_hash = 0x123456789ull;
    rs->pso_compatibility_hash = 0x123456789ull;

    rs->raygen.vk_pipeline_layout = (VkPipelineLayout)(uintptr_t)0x7777u;
    rs->raygen.vk_push_stages = TEST_RT_DGC_STAGES;
    rs->raygen.push_constant_range.stageFlags = TEST_RT_DGC_STAGES;
    rs->raygen.push_constant_range.offset = 0;
    rs->raygen.push_constant_range.size = 32;

    /* Root param 0: 4 32-bit constants starting at constant_index 2 (byte offset 8). */
    root_consts[0].offset = 2 * sizeof(uint32_t);
    root_consts[0].size = 4 * sizeof(uint32_t);

    params[0].parameter_type = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    params[0].constant.constant_index = 2;
    params[0].constant.constant_count = 4;

    /* Root param 1: raw VA SRV at raw_va_root_descriptor_index = 0 (byte offset 0). */
    params[1].parameter_type = D3D12_ROOT_PARAMETER_TYPE_SRV;
    params[1].descriptor.raw_va_root_descriptor_index = 0;

    rs->parameters = params;
    rs->parameter_count = 2;
    rs->root_constants = root_consts;
    rs->root_constant_count = 1;
    vkd3d_root_parameter_mask_set(&rs->root_constant_mask, 0);
    vkd3d_root_parameter_mask_set(&rs->root_descriptor_raw_va_mask, 1);
    memset(rs->param_dword_offset, 0xff, sizeof(rs->param_dword_offset));
    rs->param_dword_offset[0] = 2;
    rs->param_dword_offset[1] = 0;
}

static void test_rt_dgc_capability_gate(void)
{
    D3D12_INDIRECT_ARGUMENT_DESC args[2];
    D3D12_COMMAND_SIGNATURE_DESC desc;
    struct vkd3d_shader_root_parameter params[2];
    struct vkd3d_shader_push_constant_buffer root_consts[1];
    struct d3d12_root_signature rs;
    struct d3d12_command_signature *sig = NULL;
    struct d3d12_device *device;
    HRESULT hr;

    memset(args, 0, sizeof(args));
    args[0].Type = D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT;
    args[0].Constant.RootParameterIndex = 0;
    args[0].Constant.DestOffsetIn32BitValues = 0;
    args[0].Constant.Num32BitValuesToSet = 2;
    args[1].Type = D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_RAYS;

    desc.ByteStride = 2 * sizeof(uint32_t) + sizeof(D3D12_DISPATCH_RAYS_DESC);
    desc.NumArgumentDescs = ARRAY_SIZE(args);
    desc.pArgumentDescs = args;
    desc.NodeMask = 0;

    /* Case 1: Missing all RT DGC stages -> falls back cleanly (requires_state_template = false). */
    mock_reset();
    device = create_mock_device(VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_COMPUTE_BIT);
    init_mock_root_signature(&rs, device, params, root_consts);
    hr = d3d12_command_signature_create(device, &rs, &desc, &sig);
    CHECK(hr == S_OK && sig != NULL, "Expected S_OK fallback without RT DGC stages, got %#x", (unsigned)hr);
    if (sig)
    {
        CHECK(!sig->requires_state_template, "Expected requires_state_template == false without RT stages");
        CHECK(g_mock.layout_calls == 0, "Expected 0 DGC layout calls without RT stages, got %u", g_mock.layout_calls);
        ID3D12CommandSignature_Release(&sig->ID3D12CommandSignature_iface);
        sig = NULL;
    }
    destroy_mock_device(device);

    /* Case 2: Partial RT DGC stages (missing CALLABLE_BIT_KHR) -> still rejected. */
    mock_reset();
    device = create_mock_device(VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_COMPUTE_BIT |
            (TEST_RT_DGC_STAGES & ~VK_SHADER_STAGE_CALLABLE_BIT_KHR));
    init_mock_root_signature(&rs, device, params, root_consts);
    hr = d3d12_command_signature_create(device, &rs, &desc, &sig);
    CHECK(hr == S_OK && sig != NULL, "Expected S_OK fallback with partial RT DGC stages, got %#x", (unsigned)hr);
    if (sig)
    {
        CHECK(!sig->requires_state_template, "Expected requires_state_template == false with partial RT stages");
        CHECK(g_mock.layout_calls == 0, "Expected 0 DGC layout calls with partial RT stages");
        ID3D12CommandSignature_Release(&sig->ID3D12CommandSignature_iface);
        sig = NULL;
    }
    destroy_mock_device(device);

    /* Case 3: Missing rayTracingMaintenance1 -> rejected per VUID-VkIndirectCommandsLayoutTokenEXT-rayTracingMaintenance1-11128. */
    mock_reset();
    device = create_mock_device(VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_COMPUTE_BIT | TEST_RT_DGC_STAGES);
    device->device_info.ray_tracing_maintenance1_features.rayTracingMaintenance1 = VK_FALSE;
    init_mock_root_signature(&rs, device, params, root_consts);
    hr = d3d12_command_signature_create(device, &rs, &desc, &sig);
    CHECK(hr == S_OK && sig != NULL, "Expected S_OK fallback without rayTracingMaintenance1, got %#x", (unsigned)hr);
    if (sig)
    {
        CHECK(!sig->requires_state_template, "Expected requires_state_template == false without rayTracingMaintenance1");
        CHECK(g_mock.layout_calls == 0, "Expected 0 DGC layout calls without rayTracingMaintenance1");
        ID3D12CommandSignature_Release(&sig->ID3D12CommandSignature_iface);
        sig = NULL;
    }
    destroy_mock_device(device);

    /* Case 4: Missing rayTracingPipelineTraceRaysIndirect2 -> rejected. */
    mock_reset();
    device = create_mock_device(VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_COMPUTE_BIT | TEST_RT_DGC_STAGES);
    device->device_info.ray_tracing_maintenance1_features.rayTracingPipelineTraceRaysIndirect2 = VK_FALSE;
    init_mock_root_signature(&rs, device, params, root_consts);
    hr = d3d12_command_signature_create(device, &rs, &desc, &sig);
    CHECK(hr == S_OK && sig != NULL, "Expected S_OK fallback without TraceRaysIndirect2, got %#x", (unsigned)hr);
    if (sig)
    {
        CHECK(!sig->requires_state_template, "Expected requires_state_template == false without TraceRaysIndirect2");
        CHECK(g_mock.layout_calls == 0, "Expected 0 DGC layout calls without TraceRaysIndirect2");
        ID3D12CommandSignature_Release(&sig->ID3D12CommandSignature_iface);
        sig = NULL;
    }
    destroy_mock_device(device);

    /* Case 5: Ray tracing tier 1.0 not supported (no raygen pipeline layout) -> rejected. */
    mock_reset();
    device = create_mock_device(VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_COMPUTE_BIT | TEST_RT_DGC_STAGES);
    device->d3d12_caps.options5.RaytracingTier = D3D12_RAYTRACING_TIER_NOT_SUPPORTED;
    init_mock_root_signature(&rs, device, params, root_consts);
    hr = d3d12_command_signature_create(device, &rs, &desc, &sig);
    CHECK(hr == S_OK && sig != NULL, "Expected S_OK fallback without RT tier 1.0, got %#x", (unsigned)hr);
    if (sig)
    {
        CHECK(!sig->requires_state_template, "Expected requires_state_template == false without RT tier 1.0");
        CHECK(g_mock.layout_calls == 0, "Expected 0 DGC layout calls without RT tier 1.0");
        ID3D12CommandSignature_Release(&sig->ID3D12CommandSignature_iface);
        sig = NULL;
    }
    destroy_mock_device(device);
}

static void test_rt_dgc_layout_and_tokens(void)
{
    D3D12_INDIRECT_ARGUMENT_DESC args[3];
    D3D12_COMMAND_SIGNATURE_DESC desc;
    struct vkd3d_shader_root_parameter params[2];
    struct vkd3d_shader_push_constant_buffer root_consts[1];
    struct d3d12_root_signature rs;
    struct d3d12_command_signature *sig = NULL;
    struct d3d12_device *device;
    const struct mock_patch_command *patch_cmds;
    HRESULT hr;
    uint32_t i;

    mock_reset();
    device = create_mock_device(VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_COMPUTE_BIT | TEST_RT_DGC_STAGES);
    init_mock_root_signature(&rs, device, params, root_consts);

    memset(args, 0, sizeof(args));
    args[0].Type = D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT;
    args[0].Constant.RootParameterIndex = 0;
    args[0].Constant.DestOffsetIn32BitValues = 1;
    args[0].Constant.Num32BitValuesToSet = 2;

    args[1].Type = D3D12_INDIRECT_ARGUMENT_TYPE_SHADER_RESOURCE_VIEW;
    args[1].ShaderResourceView.RootParameterIndex = 1;

    args[2].Type = D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_RAYS;

    desc.ByteStride = 2 * sizeof(uint32_t) + sizeof(D3D12_GPU_VIRTUAL_ADDRESS) + sizeof(D3D12_DISPATCH_RAYS_DESC);
    desc.NumArgumentDescs = ARRAY_SIZE(args);
    desc.pArgumentDescs = args;
    desc.NodeMask = 0;

    hr = d3d12_command_signature_create(device, &rs, &desc, &sig);
    CHECK(hr == S_OK && sig != NULL, "Expected S_OK creating RT DGC signature, got %#x", (unsigned)hr);
    if (sig)
    {
        CHECK(sig->requires_state_template, "Expected requires_state_template == true");
        CHECK(sig->pipeline_type == VKD3D_PIPELINE_TYPE_RAY_TRACING, "Expected RAY_TRACING pipeline_type");
        CHECK(sig->state_template.dgc.stride == 120u, "Expected stride 120, got %u", sig->state_template.dgc.stride);
        CHECK(g_mock.layout_calls == 2, "Expected 2 DGC layout calls (implicit + preprocess), got %u", g_mock.layout_calls);

        if (g_mock.layout_calls >= 2)
        {
            CHECK(g_mock.layouts[0].flags == 0, "Expected implicit layout flags == 0");
            CHECK(g_mock.layouts[1].flags == VK_INDIRECT_COMMANDS_LAYOUT_USAGE_EXPLICIT_PREPROCESS_BIT_EXT,
                    "Expected preprocess layout flag");
            for (i = 0; i < 2; i++)
            {
                const struct mock_dgc_layout_call *lc = &g_mock.layouts[i];
                CHECK(lc->shader_stages == TEST_RT_DGC_STAGES,
                        "Layout %u shaderStages %#x != %#x", i, lc->shader_stages, TEST_RT_DGC_STAGES);
                CHECK(lc->pipeline_layout == rs.raygen.vk_pipeline_layout,
                        "Layout %u pipelineLayout mismatch", i);
                CHECK(lc->indirect_stride == 120u, "Layout %u stride %u != 120", i, lc->indirect_stride);
                CHECK(lc->token_count == 3u, "Layout %u tokenCount %u != 3", i, lc->token_count);
                CHECK(lc->tokens[0].type == VK_INDIRECT_COMMANDS_TOKEN_TYPE_PUSH_CONSTANT_EXT &&
                        lc->tokens[0].offset == 0u &&
                        lc->pc_tokens[0].updateRange.offset == 12u &&
                        lc->pc_tokens[0].updateRange.size == 8u &&
                        lc->pc_tokens[0].updateRange.stageFlags == TEST_RT_DGC_STAGES,
                        "Layout %u token 0 (root const) mismatch", i);
                CHECK(lc->tokens[1].type == VK_INDIRECT_COMMANDS_TOKEN_TYPE_PUSH_CONSTANT_EXT &&
                        lc->tokens[1].offset == 8u &&
                        lc->pc_tokens[1].updateRange.offset == 0u &&
                        lc->pc_tokens[1].updateRange.size == 8u,
                        "Layout %u token 1 (root SRV) mismatch", i);
                CHECK(lc->tokens[2].type == VK_INDIRECT_COMMANDS_TOKEN_TYPE_TRACE_RAYS2_EXT &&
                        lc->tokens[2].offset == 16u,
                        "Layout %u token 2 (TRACE_RAYS2) mismatch: type=%u offset=%u",
                        i, lc->tokens[2].type, lc->tokens[2].offset);
            }
        }

        /* 2 u32s (const) + 2 u32s (SRV VA) + 26 u32s (VkTraceRaysIndirectCommand2KHR) = 30 patch commands. */
        CHECK(g_mock.compute_pipeline_calls == 1, "Expected 1 patch pipeline creation");
        CHECK(g_mock.last_workgroup_size_x == 30u, "Expected 30 patch commands, got %u", g_mock.last_workgroup_size_x);
        patch_cmds = (const struct mock_patch_command *)g_mock.mapped_patch_buf;
        for (i = 0; i < 26u; i++)
        {
            CHECK(patch_cmds[4u + i].src_offset == 4u + i && patch_cmds[4u + i].dst_offset == 4u + i,
                    "Patch command %u offset mismatch: src=%u dst=%u",
                    i, patch_cmds[4u + i].src_offset, patch_cmds[4u + i].dst_offset);
        }

        ID3D12CommandSignature_Release(&sig->ID3D12CommandSignature_iface);
        sig = NULL;
    }

    /* Unaligned ByteStride (122) must align stream_stride to 124. */
    mock_reset();
    desc.ByteStride = 122;
    hr = d3d12_command_signature_create(device, &rs, &desc, &sig);
    CHECK(hr == S_OK && sig != NULL, "Expected S_OK for unaligned ByteStride, got %#x", (unsigned)hr);
    if (sig)
    {
        CHECK(sig->state_template.dgc.stride == 124u,
                "Expected aligned stream_stride 124, got %u", sig->state_template.dgc.stride);
        ID3D12CommandSignature_Release(&sig->ID3D12CommandSignature_iface);
    }

    destroy_mock_device(device);
}

static void test_rt_dgc_execute_indirect(void)
{
    D3D12_INDIRECT_ARGUMENT_DESC args[2];
    D3D12_COMMAND_SIGNATURE_DESC desc;
    struct vkd3d_shader_root_parameter params[2];
    struct vkd3d_shader_push_constant_buffer root_consts[1];
    struct d3d12_root_signature rs;
    struct d3d12_command_signature *sig = NULL;
    struct d3d12_command_list *list = NULL;
    struct d3d12_command_allocator allocator;
    struct vkd3d_scratch_buffer preprocess_scratch;
    struct d3d12_rt_state_object rt_state;
    struct d3d12_rt_state_object_variant rt_variant;
    struct d3d12_resource arg_buf;
    struct d3d12_resource count_buf;
    struct d3d12_device *device;
    const uint32_t init_consts[4] = { 0x1111u, 0x2222u, 0x3333u, 0x4444u };
    HRESULT hr;

    mock_reset();
    device = create_mock_device(VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_COMPUTE_BIT | TEST_RT_DGC_STAGES);
    init_mock_root_signature(&rs, device, params, root_consts);

    memset(args, 0, sizeof(args));
    args[0].Type = D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT;
    args[0].Constant.RootParameterIndex = 0;
    args[0].Constant.DestOffsetIn32BitValues = 0;
    args[0].Constant.Num32BitValuesToSet = 2;
    args[1].Type = D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_RAYS;

    desc.ByteStride = 2 * sizeof(uint32_t) + sizeof(D3D12_DISPATCH_RAYS_DESC);
    desc.NumArgumentDescs = ARRAY_SIZE(args);
    desc.pArgumentDescs = args;
    desc.NodeMask = 0;

    hr = d3d12_command_signature_create(device, &rs, &desc, &sig);
    CHECK(hr == S_OK && sig != NULL, "Expected S_OK creating RT DGC signature");

    hr = d3d12_command_list_create(device, 0, D3D12_COMMAND_LIST_TYPE_DIRECT, &list);
    CHECK(hr == S_OK && list != NULL, "Expected S_OK creating command list");

    if (sig && list)
    {
        memset(&allocator, 0, sizeof(allocator));
        memset(&preprocess_scratch, 0, sizeof(preprocess_scratch));
        preprocess_scratch.allocation.resource.vk_buffer = (VkBuffer)(uintptr_t)0x9001u;
        preprocess_scratch.allocation.resource.va = 0x30000000ull;
        preprocess_scratch.allocation.resource.size = 65536;
        preprocess_scratch.allocation.device_allocation.size = 65536;
        preprocess_scratch.allocation.device_allocation.vk_memory_type = 0;
        allocator.scratch_pools[VKD3D_SCRATCH_POOL_KIND_INDIRECT_PREPROCESS].scratch_buffers = &preprocess_scratch;
        allocator.scratch_pools[VKD3D_SCRATCH_POOL_KIND_INDIRECT_PREPROCESS].scratch_buffer_count = 1;
        allocator.scratch_pools[VKD3D_SCRATCH_POOL_KIND_INDIRECT_PREPROCESS].scratch_buffers_size = 1;

        list->allocator = &allocator;
        list->is_recording = true;
        list->cmd.vk_command_buffer = (VkCommandBuffer)(uintptr_t)0xC001u;
        list->cmd.vk_post_indirect_barrier_commands = list->cmd.vk_command_buffer;
        list->cmd.active_non_inline_running_queries = 1;

        memset(&rt_variant, 0, sizeof(rt_variant));
        rt_variant.pipeline = (VkPipeline)(uintptr_t)0x8888u;
        rt_variant.global_root_signature = &rs;

        memset(&rt_state, 0, sizeof(rt_state));
        rt_state.type = D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE;
        rt_state.pipelines = &rt_variant;
        rt_state.pipelines_count = 1;
        rt_state.pipeline_stack_size = 512;

        {
            extern CONST_VTBL struct ID3D12Resource2Vtbl d3d12_resource_vtbl;
            memset(&arg_buf, 0, sizeof(arg_buf));
            arg_buf.ID3D12Resource_iface.lpVtbl = &d3d12_resource_vtbl;
            arg_buf.res.va = 0x40000000ull;
            memset(&count_buf, 0, sizeof(count_buf));
            count_buf.ID3D12Resource_iface.lpVtbl = &d3d12_resource_vtbl;
            count_buf.res.va = 0x50000000ull;
        }

        ID3D12GraphicsCommandList10_SetPipelineState1(&list->ID3D12GraphicsCommandList_iface,
                &rt_state.ID3D12StateObject_iface);
        ID3D12GraphicsCommandList10_SetComputeRootSignature(&list->ID3D12GraphicsCommandList_iface,
                &rs.ID3D12RootSignature_iface);
        ID3D12GraphicsCommandList10_SetComputeRoot32BitConstants(&list->ID3D12GraphicsCommandList_iface,
                0, 4, init_consts, 0);

        /* Pre-populate graphics root constants to verify clear_signature_state touches compute_bindings only. */
        list->graphics_bindings.root_constants[2] = 0xCAFEu;
        list->graphics_bindings.root_constants[3] = 0xBABEu;

        /* Simulate an active dynamic render pass to verify it ends BEFORE vkCmdBindPipeline / SetStackSize. */
        list->rendering_info.state_flags = VKD3D_RENDERING_ACTIVE;

        ID3D12GraphicsCommandList10_ExecuteIndirect(&list->ID3D12GraphicsCommandList_iface,
                &sig->ID3D12CommandSignature_iface, 4,
                (ID3D12Resource *)&arg_buf.ID3D12Resource_iface, 64,
                (ID3D12Resource *)&count_buf.ID3D12Resource_iface, 16);

        CHECK(g_mock.end_rendering_calls == 1 &&
                g_mock.end_rendering_seq < g_mock.bind_pipeline_seq &&
                g_mock.end_rendering_seq < g_mock.set_stack_size_seq &&
                !(list->rendering_info.state_flags & VKD3D_RENDERING_ACTIVE),
                "Dynamic render pass must end before RT pipeline bind and stack size (end=%u bind=%u stack=%u)",
                g_mock.end_rendering_seq, g_mock.bind_pipeline_seq, g_mock.set_stack_size_seq);
        CHECK(list->dgc_batch.draws_count == 0, "RT ExecuteIndirect must not enter graphics DGC batch");
        CHECK(g_mock.bind_pipeline_calls == 1 &&
                g_mock.last_bind_point == VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR &&
                g_mock.last_bound_pipeline == rt_variant.pipeline,
                "Expected RT pipeline bind (%p), got calls=%u bindPoint=%u pipe=%p",
                (void *)rt_variant.pipeline, g_mock.bind_pipeline_calls,
                g_mock.last_bind_point, (void *)g_mock.last_bound_pipeline);
        CHECK(g_mock.set_stack_size_calls == 1 && g_mock.last_stack_size == 512u,
                "Expected stack size 512, got calls=%u size=%u",
                g_mock.set_stack_size_calls, g_mock.last_stack_size);
        CHECK(g_mock.mem_req_calls == 1 && g_mock.last_mem_req_pipeline == rt_variant.pipeline,
                "Expected preprocess memory requirements queried with RT pipeline");
        CHECK(g_mock.exec_dgc_calls == 1, "Expected 1 vkCmdExecuteGeneratedCommandsEXT call, got %u",
                g_mock.exec_dgc_calls);
        CHECK(g_mock.last_exec_shader_stages == TEST_RT_DGC_STAGES,
                "Expected RT shader stages %#x in ExecuteGeneratedCommands, got %#x",
                TEST_RT_DGC_STAGES, g_mock.last_exec_shader_stages);
        CHECK(g_mock.last_exec_pipeline == rt_variant.pipeline,
                "Expected RT pipeline in ExecuteGeneratedCommands pipeline_info");
        CHECK(g_mock.last_exec_indirect_va == 0x40000040ull &&
                g_mock.last_exec_indirect_size == 4u * desc.ByteStride &&
                g_mock.last_exec_count_va == 0x50000010ull &&
                g_mock.last_exec_max_seq == 4u,
                "Unexpected ExecuteGeneratedCommands buffer args");

        /* Signature modified root constants [0..1] (constant_index 2..3) on compute_bindings, not graphics_bindings. */
        CHECK(list->compute_bindings.root_constants[2] == 0u &&
                list->compute_bindings.root_constants[3] == 0u &&
                list->compute_bindings.root_constants[4] == 0x3333u &&
                list->compute_bindings.root_constants[5] == 0x4444u,
                "Expected compute_bindings root constants [0..1] cleared and [2..3] preserved");
        CHECK(list->graphics_bindings.root_constants[2] == 0xCAFEu &&
                list->graphics_bindings.root_constants[3] == 0xBABEu,
                "Expected graphics_bindings root constants untouched");

        list->allocator = NULL;
        list->is_recording = false;
        ID3D12GraphicsCommandList10_Release(&list->ID3D12GraphicsCommandList_iface);
    }

    if (sig)
        ID3D12CommandSignature_Release(&sig->ID3D12CommandSignature_iface);
    destroy_mock_device(device);
}

int main(void)
{
    test_rt_dgc_capability_gate();
    test_rt_dgc_layout_and_tokens();
    test_rt_dgc_execute_indirect();

    if (failures)
    {
        fprintf(stderr, "rt_dgc_test: %u failure(s).\n", failures);
        return 1;
    }

    printf("rt_dgc_test: PASS (BD-495 RT DGC capability gate, layout/tokens, and ExecuteIndirect).\n");
    return 0;
}
