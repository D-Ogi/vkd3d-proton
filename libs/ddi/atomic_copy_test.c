/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: LGPL-2.1-or-later
 * Offline host tests for BD-500: AtomicCopyBufferUINT / AtomicCopyBufferUINT64
 * meta compute shaders, lazy pipeline creation, barriers, conditional rendering,
 * copy-queue fallback, and copy-queue enhanced global barrier legality.
 * No GPU or Vulkan driver required.
 */
#define VKD3D_DBG_CHANNEL VKD3D_DBG_CHANNEL_API

#include "../vkd3d/vkd3d_private.h"
#include <spirv/unified1/spirv.h>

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

struct recorded_barrier
{
    VkCommandBuffer cmd;
    VkMemoryBarrier2 mem;
    unsigned int seq;
};

static struct
{
    uint64_t next_handle;
    unsigned int seq_counter;

    unsigned int layout_calls;
    uint32_t last_layout_set_count;
    uint32_t last_layout_pc_count;
    VkPushConstantRange last_layout_pc_range;

    unsigned int shader_module_calls;
    unsigned int compute_pipeline_calls;
    VkPipelineLayout last_pipeline_layout;

    unsigned int command_pool_calls;
    uint32_t last_command_pool_qf;
    unsigned int alloc_cmd_calls;
    unsigned int begin_cmd_calls;
    unsigned int end_cmd_calls;

    unsigned int barrier_calls;
    struct recorded_barrier barriers[16];

    unsigned int bind_pipeline_calls;
    unsigned int bind_pipeline_seq;
    VkCommandBuffer bind_pipeline_cmd;
    VkPipelineBindPoint last_bind_point;
    VkPipeline last_bound_pipeline;

    unsigned int push_constants_calls;
    unsigned int push_constants_seq;
    VkCommandBuffer push_constants_cmd;
    VkPipelineLayout last_push_layout;
    VkShaderStageFlags last_push_stages;
    uint32_t last_push_offset;
    uint32_t last_push_size;
    struct vkd3d_atomic_copy_buffer_args last_push_args;

    unsigned int dispatch_calls;
    unsigned int dispatch_seq;
    VkCommandBuffer dispatch_cmd;
    uint32_t last_dispatch_x;
    uint32_t last_dispatch_y;
    uint32_t last_dispatch_z;
    bool dispatch_while_conditional_active;

    unsigned int copy_buffer_calls;

    unsigned int begin_cond_calls;
    unsigned int end_cond_calls;
    bool cond_active;

    unsigned int query_suspend_calls;
    unsigned int query_suspend_true_seq;
    unsigned int query_suspend_false_seq;
    VkCommandBuffer query_suspend_true_cmd;
    VkCommandBuffer query_suspend_false_cmd;
    bool query_suspended;
    bool dispatch_while_query_suspended;
} g_mock;

static void mock_reset(void)
{
    memset(&g_mock, 0, sizeof(g_mock));
    g_mock.next_handle = 0x1000u;
}

static VkResult VKAPI_CALL mock_vkCreatePipelineLayout(VkDevice device,
        const VkPipelineLayoutCreateInfo *pCreateInfo, const VkAllocationCallbacks *pAllocator,
        VkPipelineLayout *pPipelineLayout)
{
    (void)device;
    (void)pAllocator;
    g_mock.layout_calls++;
    g_mock.last_layout_set_count = pCreateInfo->setLayoutCount;
    g_mock.last_layout_pc_count = pCreateInfo->pushConstantRangeCount;
    if (pCreateInfo->pushConstantRangeCount && pCreateInfo->pPushConstantRanges)
        g_mock.last_layout_pc_range = pCreateInfo->pPushConstantRanges[0];
    *pPipelineLayout = (VkPipelineLayout)(uintptr_t)(g_mock.next_handle++);
    return VK_SUCCESS;
}

static void VKAPI_CALL mock_vkDestroyPipelineLayout(VkDevice device, VkPipelineLayout layout,
        const VkAllocationCallbacks *pAllocator)
{
    (void)device;
    (void)layout;
    (void)pAllocator;
}

static VkResult VKAPI_CALL mock_vkCreateShaderModule(VkDevice device,
        const VkShaderModuleCreateInfo *pCreateInfo, const VkAllocationCallbacks *pAllocator,
        VkShaderModule *pShaderModule)
{
    (void)device;
    (void)pCreateInfo;
    (void)pAllocator;
    g_mock.shader_module_calls++;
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
        g_mock.last_pipeline_layout = pCreateInfos[i].layout;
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

static VkResult VKAPI_CALL mock_vkCreateCommandPool(VkDevice device,
        const VkCommandPoolCreateInfo *pCreateInfo, const VkAllocationCallbacks *pAllocator,
        VkCommandPool *pCommandPool)
{
    (void)device;
    (void)pAllocator;
    g_mock.command_pool_calls++;
    g_mock.last_command_pool_qf = pCreateInfo->queueFamilyIndex;
    *pCommandPool = (VkCommandPool)(uintptr_t)(g_mock.next_handle++);
    return VK_SUCCESS;
}

static void VKAPI_CALL mock_vkDestroyCommandPool(VkDevice device, VkCommandPool pool,
        const VkAllocationCallbacks *pAllocator)
{
    (void)device;
    (void)pool;
    (void)pAllocator;
}

static VkResult VKAPI_CALL mock_vkAllocateCommandBuffers(VkDevice device,
        const VkCommandBufferAllocateInfo *pAllocateInfo, VkCommandBuffer *pCommandBuffers)
{
    uint32_t i;

    (void)device;
    g_mock.alloc_cmd_calls += pAllocateInfo->commandBufferCount;
    for (i = 0; i < pAllocateInfo->commandBufferCount; i++)
        pCommandBuffers[i] = (VkCommandBuffer)(uintptr_t)(g_mock.next_handle++);
    return VK_SUCCESS;
}

static void VKAPI_CALL mock_vkFreeCommandBuffers(VkDevice device, VkCommandPool pool,
        uint32_t count, const VkCommandBuffer *pCommandBuffers)
{
    (void)device;
    (void)pool;
    (void)count;
    (void)pCommandBuffers;
}

static VkResult VKAPI_CALL mock_vkBeginCommandBuffer(VkCommandBuffer cmd,
        const VkCommandBufferBeginInfo *pBeginInfo)
{
    (void)cmd;
    (void)pBeginInfo;
    g_mock.begin_cmd_calls++;
    return VK_SUCCESS;
}

static VkResult VKAPI_CALL mock_vkEndCommandBuffer(VkCommandBuffer cmd)
{
    (void)cmd;
    g_mock.end_cmd_calls++;
    return VK_SUCCESS;
}

static void VKAPI_CALL mock_vkCmdPipelineBarrier2(VkCommandBuffer cmd, const VkDependencyInfo *pDep)
{
    if (pDep && pDep->memoryBarrierCount && pDep->pMemoryBarriers &&
            g_mock.barrier_calls < ARRAY_SIZE(g_mock.barriers))
    {
        struct recorded_barrier *rec = &g_mock.barriers[g_mock.barrier_calls];
        rec->cmd = cmd;
        rec->mem = pDep->pMemoryBarriers[0];
        rec->seq = ++g_mock.seq_counter;
    }
    g_mock.barrier_calls++;
}

static void VKAPI_CALL mock_vkCmdBindPipeline(VkCommandBuffer cmd,
        VkPipelineBindPoint bindPoint, VkPipeline pipeline)
{
    g_mock.bind_pipeline_calls++;
    g_mock.bind_pipeline_seq = ++g_mock.seq_counter;
    g_mock.bind_pipeline_cmd = cmd;
    g_mock.last_bind_point = bindPoint;
    g_mock.last_bound_pipeline = pipeline;
}

static void VKAPI_CALL mock_vkCmdPushConstants(VkCommandBuffer cmd, VkPipelineLayout layout,
        VkShaderStageFlags stageFlags, uint32_t offset, uint32_t size, const void *pValues)
{
    g_mock.push_constants_calls++;
    g_mock.push_constants_seq = ++g_mock.seq_counter;
    g_mock.push_constants_cmd = cmd;
    g_mock.last_push_layout = layout;
    g_mock.last_push_stages = stageFlags;
    g_mock.last_push_offset = offset;
    g_mock.last_push_size = size;
    if (pValues && size == sizeof(g_mock.last_push_args))
        memcpy(&g_mock.last_push_args, pValues, sizeof(g_mock.last_push_args));
}

static void VKAPI_CALL mock_vkCmdDispatch(VkCommandBuffer cmd, uint32_t x, uint32_t y, uint32_t z)
{
    g_mock.dispatch_calls++;
    g_mock.dispatch_seq = ++g_mock.seq_counter;
    g_mock.dispatch_cmd = cmd;
    g_mock.last_dispatch_x = x;
    g_mock.last_dispatch_y = y;
    g_mock.last_dispatch_z = z;
    g_mock.dispatch_while_conditional_active = g_mock.cond_active;
    g_mock.dispatch_while_query_suspended = g_mock.query_suspended;
}

static void VKAPI_PTR mock_cmd_set_pipeline_query_suspended(VkCommandBuffer cmd, VkBool32 suspended)
{
    g_mock.query_suspend_calls++;
    if (suspended)
    {
        g_mock.query_suspend_true_seq = ++g_mock.seq_counter;
        g_mock.query_suspend_true_cmd = cmd;
        g_mock.query_suspended = true;
    }
    else
    {
        g_mock.query_suspend_false_seq = ++g_mock.seq_counter;
        g_mock.query_suspend_false_cmd = cmd;
        g_mock.query_suspended = false;
    }
}

static void VKAPI_CALL mock_vkCmdCopyBuffer2(VkCommandBuffer cmd, const VkCopyBufferInfo2 *pCopyBufferInfo)
{
    (void)cmd;
    (void)pCopyBufferInfo;
    g_mock.copy_buffer_calls++;
}

static void VKAPI_CALL mock_vkCmdBeginConditionalRenderingEXT(VkCommandBuffer cmd,
        const VkConditionalRenderingBeginInfoEXT *pBeginInfo)
{
    (void)cmd;
    (void)pBeginInfo;
    g_mock.begin_cond_calls++;
    g_mock.cond_active = true;
}

static void VKAPI_CALL mock_vkCmdEndConditionalRenderingEXT(VkCommandBuffer cmd)
{
    (void)cmd;
    g_mock.end_cond_calls++;
    g_mock.cond_active = false;
}

static struct d3d12_device *create_mock_device(bool vmm, bool int64_atomics)
{
    static struct vkd3d_queue_family_info direct_qf;
    static struct vkd3d_queue_family_info compute_qf;
    static struct vkd3d_queue_family_info copy_qf;
    struct d3d12_device *device = calloc(1, sizeof(*device));

    CHECK(device != NULL, "Failed to allocate mock device");
    device->vk_device = (VkDevice)(uintptr_t)0xDEAD0001u;
    device->refcount = 1;

    device->device_info.features2.features.shaderInt64 = int64_atomics ? VK_TRUE : VK_FALSE;
    device->device_info.vulkan_1_2_features.vulkanMemoryModel = vmm ? VK_TRUE : VK_FALSE;
    device->device_info.vulkan_1_2_features.vulkanMemoryModelDeviceScope = vmm ? VK_TRUE : VK_FALSE;
    device->device_info.vulkan_1_2_features.shaderBufferInt64Atomics = int64_atomics ? VK_TRUE : VK_FALSE;
    device->device_info.conditional_rendering_features.conditionalRendering = VK_TRUE;

    direct_qf.vk_family_index = 0;
    direct_qf.vk_queue_flags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
    compute_qf.vk_family_index = 1;
    compute_qf.vk_queue_flags = VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
    copy_qf.vk_family_index = 2;
    copy_qf.vk_queue_flags = VK_QUEUE_TRANSFER_BIT;

    device->queue_families[VKD3D_QUEUE_FAMILY_GRAPHICS] = &direct_qf;
    device->queue_families[VKD3D_QUEUE_FAMILY_COMPUTE] = &compute_qf;
    device->queue_families[VKD3D_QUEUE_FAMILY_TRANSFER] = &copy_qf;
    device->queue_families[VKD3D_QUEUE_FAMILY_INTERNAL_COMPUTE] = &compute_qf;

    device->vk_procs.vkCreatePipelineLayout = mock_vkCreatePipelineLayout;
    device->vk_procs.vkDestroyPipelineLayout = mock_vkDestroyPipelineLayout;
    device->vk_procs.vkCreateShaderModule = mock_vkCreateShaderModule;
    device->vk_procs.vkDestroyShaderModule = mock_vkDestroyShaderModule;
    device->vk_procs.vkCreateComputePipelines = mock_vkCreateComputePipelines;
    device->vk_procs.vkDestroyPipeline = mock_vkDestroyPipeline;
    device->vk_procs.vkCreateCommandPool = mock_vkCreateCommandPool;
    device->vk_procs.vkDestroyCommandPool = mock_vkDestroyCommandPool;
    device->vk_procs.vkAllocateCommandBuffers = mock_vkAllocateCommandBuffers;
    device->vk_procs.vkFreeCommandBuffers = mock_vkFreeCommandBuffers;
    device->vk_procs.vkBeginCommandBuffer = mock_vkBeginCommandBuffer;
    device->vk_procs.vkEndCommandBuffer = mock_vkEndCommandBuffer;
    device->vk_procs.vkCmdPipelineBarrier2 = mock_vkCmdPipelineBarrier2;
    device->vk_procs.vkCmdBindPipeline = mock_vkCmdBindPipeline;
    device->vk_procs.vkCmdPushConstants = mock_vkCmdPushConstants;
    device->vk_procs.vkCmdDispatch = mock_vkCmdDispatch;
    device->vk_procs.vkCmdCopyBuffer2 = mock_vkCmdCopyBuffer2;
    device->vk_procs.vkCmdBeginConditionalRenderingEXT = mock_vkCmdBeginConditionalRenderingEXT;
    device->vk_procs.vkCmdEndConditionalRenderingEXT = mock_vkCmdEndConditionalRenderingEXT;

    device->meta_ops.device = device;
    pthread_mutex_init(&device->meta_ops.atomic_copy.mutex, NULL);
    {
        VkPushConstantRange pc_range;
        pc_range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pc_range.offset = 0;
        pc_range.size = sizeof(struct vkd3d_atomic_copy_buffer_args);
        mock_vkCreatePipelineLayout(device->vk_device,
                &(VkPipelineLayoutCreateInfo){
                    .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                    .pushConstantRangeCount = 1,
                    .pPushConstantRanges = &pc_range,
                }, NULL, &device->meta_ops.atomic_copy.vk_pipeline_layout);
    }

    return device;
}

static void destroy_mock_device(struct d3d12_device *device)
{
    pthread_mutex_destroy(&device->meta_ops.atomic_copy.mutex);
    free(device);
}

static void init_mock_buffer(struct d3d12_resource *res, VkBuffer vk_buf, VkDeviceAddress va, uint64_t width)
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
    res->res.va = va;
    res->mem.offset = 0x100u;
}

static void test_spirv_modules_and_push_constants(void)
{
    unsigned int variant;

    CHECK(sizeof(struct vkd3d_atomic_copy_buffer_args) == 16u,
            "Push constant args must be 16 bytes, got %zu", sizeof(struct vkd3d_atomic_copy_buffer_args));
    CHECK(offsetof(struct vkd3d_atomic_copy_buffer_args, dst_va) == 0u &&
            offsetof(struct vkd3d_atomic_copy_buffer_args, src_va) == 8u,
            "Unexpected push constant member offsets");

    for (variant = 0; variant < 2; variant++)
    {
        const bool is_u64 = variant != 0;
        const uint32_t *code = NULL;
        size_t size = 0;
        size_t word_count, pos;
        bool has_shader = false, has_vmm = false, has_vmm_device = false;
        bool has_psba = false, has_int64 = false, has_int64_atomics = false;
        bool has_atomic_load = false, has_atomic_exchange = false;
        bool has_local_size_111 = false;

        vkd3d_meta_get_atomic_copy_buffer_spirv(is_u64, &code, &size);
        CHECK(code != NULL && size >= 20u && (size % 4u) == 0u,
                "Invalid SPIR-V blob for u%u", is_u64 ? 64u : 32u);
        if (!code || size < 20u)
            continue;

        word_count = size / 4u;
        CHECK(code[0] == SpvMagicNumber, "Bad SPIR-V magic %#x", code[0]);
        CHECK(code[1] >= 0x00010500u, "Expected SPIR-V >= 1.5, got %#x", code[1]);

        pos = 5;
        while (pos < word_count)
        {
            uint32_t insn = code[pos];
            uint32_t op = insn & 0xffffu;
            uint32_t count = insn >> 16;

            CHECK(count >= 1u && pos + count <= word_count, "Corrupt SPIR-V instruction at word %zu", pos);
            if (count == 0u || pos + count > word_count)
                break;

            if (op == SpvOpCapability && count >= 2u)
            {
                uint32_t cap = code[pos + 1];
                if (cap == SpvCapabilityShader) has_shader = true;
                if (cap == SpvCapabilityVulkanMemoryModel) has_vmm = true;
                if (cap == SpvCapabilityVulkanMemoryModelDeviceScope) has_vmm_device = true;
                if (cap == SpvCapabilityPhysicalStorageBufferAddresses) has_psba = true;
                if (cap == SpvCapabilityInt64) has_int64 = true;
                if (cap == SpvCapabilityInt64Atomics) has_int64_atomics = true;
            }
            else if (op == SpvOpExecutionMode && count >= 6u &&
                    code[pos + 2] == SpvExecutionModeLocalSize)
            {
                if (code[pos + 3] == 1u && code[pos + 4] == 1u && code[pos + 5] == 1u)
                    has_local_size_111 = true;
            }
            else if (op == SpvOpAtomicLoad)
            {
                has_atomic_load = true;
            }
            else if (op == SpvOpAtomicExchange)
            {
                has_atomic_exchange = true;
            }

            pos += count;
        }

        CHECK(has_shader && has_vmm && has_vmm_device && has_psba,
                "Missing base SPIR-V capabilities for u%u (shader=%d vmm=%d dev=%d psba=%d)",
                is_u64 ? 64u : 32u, has_shader, has_vmm, has_vmm_device, has_psba);
        CHECK(has_int64 == is_u64 && has_int64_atomics == is_u64,
                "Unexpected int64 capabilities for u%u (int64=%d atomics=%d)",
                is_u64 ? 64u : 32u, has_int64, has_int64_atomics);
        CHECK(has_atomic_load && has_atomic_exchange,
                "Expected OpAtomicLoad + OpAtomicExchange in u%u shader (load=%d xchg=%d)",
                is_u64 ? 64u : 32u, has_atomic_load, has_atomic_exchange);
        CHECK(has_local_size_111, "Expected LocalSize 1 1 1 in u%u shader", is_u64 ? 64u : 32u);
    }
}

static void test_pipeline_lazy_creation_and_feature_gates(void)
{
    struct vkd3d_atomic_copy_buffer_info info1, info2;
    struct d3d12_device *device;
    HRESULT hr;

    mock_reset();
    device = create_mock_device(true, true);

    CHECK(g_mock.compute_pipeline_calls == 0u, "Pipelines must be created lazily");

    hr = vkd3d_meta_get_atomic_copy_buffer_pipeline(&device->meta_ops, false, &info1);
    CHECK(hr == S_OK && info1.vk_pipeline != VK_NULL_HANDLE, "u32 lazy creation failed: %#x", (unsigned)hr);
    CHECK(g_mock.compute_pipeline_calls == 1u, "Expected 1 compute pipeline created");

    hr = vkd3d_meta_get_atomic_copy_buffer_pipeline(&device->meta_ops, false, &info2);
    CHECK(hr == S_OK && info2.vk_pipeline == info1.vk_pipeline, "Expected cached u32 pipeline");
    CHECK(g_mock.compute_pipeline_calls == 1u, "Cached u32 lookup must not recreate pipeline");

    hr = vkd3d_meta_get_atomic_copy_buffer_pipeline(&device->meta_ops, true, &info2);
    CHECK(hr == S_OK && info2.vk_pipeline != VK_NULL_HANDLE && info2.vk_pipeline != info1.vk_pipeline,
            "u64 lazy creation failed: %#x", (unsigned)hr);
    CHECK(g_mock.compute_pipeline_calls == 2u, "Expected 2 compute pipelines total");

    destroy_mock_device(device);

    /* Feature gate: u32 succeeds without int64 atomics, u64 returns E_NOTIMPL. */
    mock_reset();
    device = create_mock_device(true, false);
    hr = vkd3d_meta_get_atomic_copy_buffer_pipeline(&device->meta_ops, false, &info1);
    CHECK(hr == S_OK, "u32 should succeed without int64 atomics, got %#x", (unsigned)hr);
    hr = vkd3d_meta_get_atomic_copy_buffer_pipeline(&device->meta_ops, true, &info2);
    CHECK(hr == E_NOTIMPL, "u64 must return E_NOTIMPL without shaderBufferInt64Atomics, got %#x", (unsigned)hr);
    destroy_mock_device(device);

    /* Feature gate: both return E_NOTIMPL without VulkanMemoryModel. */
    mock_reset();
    device = create_mock_device(false, true);
    hr = vkd3d_meta_get_atomic_copy_buffer_pipeline(&device->meta_ops, false, &info1);
    CHECK(hr == E_NOTIMPL, "u32 must return E_NOTIMPL without vulkanMemoryModel, got %#x", (unsigned)hr);
    destroy_mock_device(device);
}

static void test_direct_and_predicated_atomic_copy(void)
{
    struct d3d12_command_list *list = NULL;
    struct d3d12_command_allocator allocator;
    struct d3d12_resource dst_buf, src_buf, dep_buf;
    ID3D12Resource *deps[2];
    struct d3d12_device *device;
    HRESULT hr;

    mock_reset();
    device = create_mock_device(true, true);
    hr = d3d12_command_list_create(device, 0, D3D12_COMMAND_LIST_TYPE_DIRECT, &list);
    CHECK(hr == S_OK && list != NULL, "Failed to create DIRECT command list");

    if (list)
    {
        memset(&allocator, 0, sizeof(allocator));
        allocator.device = device;
        list->allocator = &allocator;
        list->is_recording = true;
        list->cmd.iteration_count = 1;
        list->cmd.vk_command_buffer = (VkCommandBuffer)(uintptr_t)0xC001u;
        list->cmd.iterations[0].vk_command_buffer = list->cmd.vk_command_buffer;

        init_mock_buffer(&dst_buf, (VkBuffer)(uintptr_t)0xB001u, 0x10000000ull, 4096);
        init_mock_buffer(&src_buf, (VkBuffer)(uintptr_t)0xB002u, 0x20000000ull, 4096);
        init_mock_buffer(&dep_buf, (VkBuffer)(uintptr_t)0xB003u, 0x30000000ull, 4096);
        deps[0] = (ID3D12Resource *)&dep_buf.ID3D12Resource_iface;
        deps[1] = NULL;

        /* Simulate active SetPredication (deferred begin until action command). */
        list->predication.enabled_on_command_buffer = true;
        list->predication.current_enabled = false;
        list->predication.vk_buffer = (VkBuffer)(uintptr_t)0xB004u;
        list->predication.vk_buffer_offset = 16;

        /* Pre-populate pipeline tracking to verify meta dispatch invalidates it. */
        list->current_pipeline = (VkPipeline)(uintptr_t)0x7777u;
        list->command_buffer_pipeline = (VkPipeline)(uintptr_t)0x7777u;

        ID3D12GraphicsCommandList10_AtomicCopyBufferUINT64(&list->ID3D12GraphicsCommandList_iface,
                (ID3D12Resource *)&dst_buf.ID3D12Resource_iface, 64,
                (ID3D12Resource *)&src_buf.ID3D12Resource_iface, 128,
                2, deps, NULL);

        CHECK(g_mock.begin_cond_calls == 1u && g_mock.dispatch_while_conditional_active,
                "AtomicCopyBufferUINT64 must execute inside active conditional rendering");
        CHECK(g_mock.barrier_calls == 2u, "Expected 2 barriers (pre + post), got %u", g_mock.barrier_calls);
        if (g_mock.barrier_calls >= 2u)
        {
            const VkMemoryBarrier2 *pre = &g_mock.barriers[0].mem;
            const VkMemoryBarrier2 *post = &g_mock.barriers[1].mem;

            CHECK(pre->srcStageMask == (VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_2_HOST_BIT) &&
                    pre->srcAccessMask == (VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_HOST_WRITE_BIT) &&
                    pre->dstStageMask == (VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                            VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_2_HOST_BIT) &&
                    pre->dstAccessMask == (VK_ACCESS_2_MEMORY_READ_BIT |
                            VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_HOST_READ_BIT),
                    "Unexpected pre-copy barrier masks");

            CHECK(post->srcStageMask == VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT &&
                    post->srcAccessMask == (VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT) &&
                    post->dstStageMask == (VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_2_HOST_BIT) &&
                    post->dstAccessMask == (VK_ACCESS_2_MEMORY_READ_BIT |
                            VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_HOST_READ_BIT),
                    "Unexpected post-copy barrier masks");

            CHECK(g_mock.barriers[0].seq < g_mock.dispatch_seq &&
                    g_mock.dispatch_seq < g_mock.barriers[1].seq,
                    "Expected pre-barrier < dispatch < post-barrier ordering");
        }

        CHECK(g_mock.bind_pipeline_calls == 1u &&
                g_mock.last_bind_point == VK_PIPELINE_BIND_POINT_COMPUTE,
                "Expected compute pipeline bind");
        CHECK(g_mock.push_constants_calls == 1u &&
                g_mock.last_push_size == 16u &&
                g_mock.last_push_args.dst_va == 0x10000040ull &&
                g_mock.last_push_args.src_va == 0x20000080ull,
                "Unexpected push constants (dst=%#"PRIx64" src=%#"PRIx64")",
                g_mock.last_push_args.dst_va, g_mock.last_push_args.src_va);
        CHECK(g_mock.dispatch_calls == 1u &&
                g_mock.last_dispatch_x == 1u &&
                g_mock.last_dispatch_y == 1u &&
                g_mock.last_dispatch_z == 1u,
                "Expected vkCmdDispatch(1, 1, 1)");
        CHECK(list->current_pipeline == VK_NULL_HANDLE &&
                list->command_buffer_pipeline == VK_NULL_HANDLE,
                "Meta compute dispatch must invalidate tracked pipeline");

        /* Unaligned offset guard must be ignored safely. */
        ID3D12GraphicsCommandList10_AtomicCopyBufferUINT64(&list->ID3D12GraphicsCommandList_iface,
                (ID3D12Resource *)&dst_buf.ID3D12Resource_iface, 4,
                (ID3D12Resource *)&src_buf.ID3D12Resource_iface, 0,
                0, NULL, NULL);
        CHECK(g_mock.dispatch_calls == 1u, "Unaligned AtomicCopyBufferUINT64 must not dispatch");

        /* Out-of-bounds offset guard must be ignored safely. */
        ID3D12GraphicsCommandList10_AtomicCopyBufferUINT(&list->ID3D12GraphicsCommandList_iface,
                (ID3D12Resource *)&dst_buf.ID3D12Resource_iface, 4096,
                (ID3D12Resource *)&src_buf.ID3D12Resource_iface, 0,
                0, NULL, NULL);
        CHECK(g_mock.dispatch_calls == 1u, "Out-of-bounds AtomicCopyBufferUINT must not dispatch");

        list->allocator = NULL;
        list->is_recording = false;
        ID3D12GraphicsCommandList10_Release(&list->ID3D12GraphicsCommandList_iface);
    }

    destroy_mock_device(device);
}

static void test_copy_queue_fallback_and_global_barriers(void)
{
    struct d3d12_command_list *list = NULL;
    struct d3d12_command_allocator allocator;
    struct d3d12_resource dst_buf, src_buf;
    D3D12_GLOBAL_BARRIER global_barrier;
    D3D12_BARRIER_GROUP group;
    struct d3d12_device *device;
    VkCommandBuffer orig_cmd;
    HRESULT hr;

    /* Verify queue sanitization helper directly. */
    {
        VkPipelineStageFlags2 transfer_stages;
        VkAccessFlags2 transfer_access;
        VkPipelineStageFlags2 compute_stages;

        transfer_stages = vkd3d_sanitize_barrier_stages_for_queue(
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_BLIT_BIT | VK_PIPELINE_STAGE_2_HOST_BIT,
                VK_QUEUE_TRANSFER_BIT);
        CHECK(transfer_stages == (VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_2_HOST_BIT),
                "Transfer queue must strip graphics/compute stages -> ALL_COMMANDS|HOST, got %#"PRIx64,
                transfer_stages);

        transfer_access = vkd3d_sanitize_barrier_access_for_queue(
                VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_HOST_READ_BIT,
                VK_QUEUE_TRANSFER_BIT);
        CHECK(transfer_access == (VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_HOST_READ_BIT),
                "Transfer queue must fold shader write to MEMORY_WRITE, got %#"PRIx64, transfer_access);

        compute_stages = vkd3d_sanitize_barrier_stages_for_queue(
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                VK_PIPELINE_STAGE_2_BLIT_BIT,
                VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT);
        CHECK(compute_stages == VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                "Compute queue must strip graphics stages, got %#"PRIx64, compute_stages);
    }

    mock_reset();
    device = create_mock_device(true, true);
    hr = d3d12_command_list_create(device, 0, D3D12_COMMAND_LIST_TYPE_COPY, &list);
    CHECK(hr == S_OK && list != NULL, "Failed to create COPY command list");

    if (list)
    {
        memset(&allocator, 0, sizeof(allocator));
        allocator.device = device;
        allocator.primary_pool.vk_queue_flags = VK_QUEUE_TRANSFER_BIT;
        allocator.primary_pool.vk_family_index = 2;
        list->allocator = &allocator;
        list->is_recording = true;
        list->cmd.iteration_count = 1;
        orig_cmd = (VkCommandBuffer)(uintptr_t)0xC100u;
        list->cmd.vk_command_buffer = orig_cmd;
        list->cmd.iterations[0].vk_command_buffer = orig_cmd;
        list->cmd.iterations[0].fallback = false;

        /* 1. Enhanced global barrier SYNC_ALL/ACCESS_COMMON on pure COPY queue must stay legal on transfer queue. */
        global_barrier.SyncBefore = D3D12_BARRIER_SYNC_ALL;
        global_barrier.SyncAfter = D3D12_BARRIER_SYNC_ALL;
        global_barrier.AccessBefore = D3D12_BARRIER_ACCESS_COMMON;
        global_barrier.AccessAfter = D3D12_BARRIER_ACCESS_COMMON;
        group.Type = D3D12_BARRIER_TYPE_GLOBAL;
        group.NumBarriers = 1;
        group.pGlobalBarriers = &global_barrier;

        ID3D12GraphicsCommandList10_Barrier(&list->ID3D12GraphicsCommandList_iface, 1, &group);

        CHECK(g_mock.barrier_calls == 1u, "Expected 1 global barrier on COPY queue, got %u", g_mock.barrier_calls);
        CHECK(!list->cmd.iterations[list->cmd.iteration_count - 1].fallback,
                "Global SYNC_ALL/ACCESS_COMMON barrier should not force fallback on COPY queue");
        if (g_mock.barrier_calls >= 1u)
        {
            const VkMemoryBarrier2 *b = &g_mock.barriers[0].mem;
            const VkPipelineStageFlags2 illegal_on_transfer =
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                    VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
                    VK_PIPELINE_STAGE_2_BLIT_BIT |
                    VK_PIPELINE_STAGE_2_RESOLVE_BIT;
            CHECK((b->srcStageMask & illegal_on_transfer) == 0 &&
                    (b->dstStageMask & illegal_on_transfer) == 0,
                    "Illegal stage flags on pure COPY queue: src=%#"PRIx64" dst=%#"PRIx64,
                    b->srcStageMask, b->dstStageMask);
            CHECK((b->srcStageMask & VK_PIPELINE_STAGE_2_HOST_BIT) &&
                    (b->dstStageMask & VK_PIPELINE_STAGE_2_HOST_BIT),
                    "Expected HOST_BIT on SYNC_ALL/ACCESS_COMMON global barrier");
        }

        /* 2. AtomicCopyBufferUINT on COPY queue must trigger compute fallback and dispatch on fallback cmd. */
        init_mock_buffer(&dst_buf, (VkBuffer)(uintptr_t)0xB101u, 0x60000000ull, 256);
        init_mock_buffer(&src_buf, (VkBuffer)(uintptr_t)0xB102u, 0x70000000ull, 256);

        ID3D12GraphicsCommandList10_AtomicCopyBufferUINT(&list->ID3D12GraphicsCommandList_iface,
                (ID3D12Resource *)&dst_buf.ID3D12Resource_iface, 16,
                (ID3D12Resource *)&src_buf.ID3D12Resource_iface, 32,
                0, NULL, NULL);

        CHECK(list->cmd.iteration_count == 2u && list->cmd.iterations[1].fallback,
                "Expected COPY queue to switch to compute fallback iteration");
        CHECK(g_mock.command_pool_calls == 1u && g_mock.last_command_pool_qf == 1u,
                "Expected fallback command pool on INTERNAL_COMPUTE qf 1, got calls=%u qf=%u",
                g_mock.command_pool_calls, g_mock.last_command_pool_qf);
        CHECK(g_mock.dispatch_calls == 1u && g_mock.dispatch_cmd != orig_cmd &&
                g_mock.dispatch_cmd == list->cmd.vk_command_buffer,
                "Expected atomic copy dispatch on fallback command buffer");
        CHECK(g_mock.last_push_args.dst_va == 0x60000010ull &&
                g_mock.last_push_args.src_va == 0x70000020ull,
                "Unexpected u32 push constants on COPY queue");

        list->allocator = NULL;
        list->is_recording = false;
        ID3D12GraphicsCommandList10_Release(&list->ID3D12GraphicsCommandList_iface);
    }

    destroy_mock_device(device);
}

static struct
{
    bool return_null_proc;
    VkBool32 query_return;
    uint32_t out_abi_version;
    PFN_bc250_cmd_set_pipeline_query_suspended out_cmd_proc;
    VkDevice seen_device;
    uint32_t seen_input_abi_version;
    unsigned int query_calls;
} g_suspend_probe;

static VkBool32 VKAPI_PTR mock_get_pipeline_query_suspend_procs(VkDevice device,
        Bc250PipelineQuerySuspendProcs *out_procs)
{
    g_suspend_probe.query_calls++;
    g_suspend_probe.seen_device = device;
    if (out_procs)
    {
        g_suspend_probe.seen_input_abi_version = out_procs->abi_version;
        out_procs->abi_version = g_suspend_probe.out_abi_version;
        out_procs->cmd_set_pipeline_query_suspended = g_suspend_probe.out_cmd_proc;
    }
    return g_suspend_probe.query_return;
}

static PFN_vkVoidFunction VKAPI_CALL mock_vkGetInstanceProcAddr(VkInstance instance, const char *pName)
{
    if (instance != VK_NULL_HANDLE || !pName)
        return NULL;
    if (strcmp(pName, BC250_PIPELINE_QUERY_SUSPEND_QUERY_NAME) != 0)
        return NULL;
    if (g_suspend_probe.return_null_proc)
        return NULL;
    return (PFN_vkVoidFunction)mock_get_pipeline_query_suspend_procs;
}

static void test_pipeline_query_suspend_abi_and_bracketing(void)
{
    const VkDevice mock_dev = (VkDevice)(uintptr_t)0xDEAD1234u;
    Bc250PipelineQuerySuspendProcs procs;
    bool ok;

    /* 1. Valid ABI probe succeeds and populates struct. */
    memset(&g_suspend_probe, 0, sizeof(g_suspend_probe));
    g_suspend_probe.query_return = VK_TRUE;
    g_suspend_probe.out_abi_version = BC250_PIPELINE_QUERY_SUSPEND_ABI_VERSION;
    g_suspend_probe.out_cmd_proc = mock_cmd_set_pipeline_query_suspended;
    memset(&procs, 0xAA, sizeof(procs));

    ok = bc250_pipeline_query_suspend_query_procs(mock_vkGetInstanceProcAddr, mock_dev, &procs);
    CHECK(ok, "Valid pipeline query suspend probe must succeed");
    CHECK(g_suspend_probe.query_calls == 1u &&
            g_suspend_probe.seen_device == mock_dev &&
            g_suspend_probe.seen_input_abi_version == BC250_PIPELINE_QUERY_SUSPEND_ABI_VERSION,
            "Probe must pass device and ABI version %u", BC250_PIPELINE_QUERY_SUSPEND_ABI_VERSION);
    CHECK(procs.abi_version == BC250_PIPELINE_QUERY_SUSPEND_ABI_VERSION &&
            procs.cmd_set_pipeline_query_suspended == mock_cmd_set_pipeline_query_suspended,
            "Populated procs mismatch after valid probe");

    /* 2. Wrong ABI version fails and zeroes output struct. */
    memset(&g_suspend_probe, 0, sizeof(g_suspend_probe));
    g_suspend_probe.query_return = VK_TRUE;
    g_suspend_probe.out_abi_version = BC250_PIPELINE_QUERY_SUSPEND_ABI_VERSION + 1u;
    g_suspend_probe.out_cmd_proc = mock_cmd_set_pipeline_query_suspended;
    memset(&procs, 0xAA, sizeof(procs));

    ok = bc250_pipeline_query_suspend_query_procs(mock_vkGetInstanceProcAddr, mock_dev, &procs);
    CHECK(!ok && procs.abi_version == 0u && procs.reserved == 0u &&
            procs.cmd_set_pipeline_query_suspended == NULL,
            "Wrong ABI version must fail and zero procs");

    /* 3. Query returning VK_FALSE fails and zeroes output struct. */
    memset(&g_suspend_probe, 0, sizeof(g_suspend_probe));
    g_suspend_probe.query_return = VK_FALSE;
    g_suspend_probe.out_abi_version = BC250_PIPELINE_QUERY_SUSPEND_ABI_VERSION;
    g_suspend_probe.out_cmd_proc = mock_cmd_set_pipeline_query_suspended;
    memset(&procs, 0xAA, sizeof(procs));

    ok = bc250_pipeline_query_suspend_query_procs(mock_vkGetInstanceProcAddr, mock_dev, &procs);
    CHECK(!ok && procs.abi_version == 0u && procs.cmd_set_pipeline_query_suspended == NULL,
            "VK_FALSE query return must fail and zero procs");

    /* 4. Query returning NULL command proc fails and zeroes output struct. */
    memset(&g_suspend_probe, 0, sizeof(g_suspend_probe));
    g_suspend_probe.query_return = VK_TRUE;
    g_suspend_probe.out_abi_version = BC250_PIPELINE_QUERY_SUSPEND_ABI_VERSION;
    g_suspend_probe.out_cmd_proc = NULL;
    memset(&procs, 0xAA, sizeof(procs));

    ok = bc250_pipeline_query_suspend_query_procs(mock_vkGetInstanceProcAddr, mock_dev, &procs);
    CHECK(!ok && procs.abi_version == 0u && procs.cmd_set_pipeline_query_suspended == NULL,
            "NULL command proc must fail and zero procs");

    /* 5. Missing named proc (non-RADV driver) fails and zeroes output struct. */
    memset(&g_suspend_probe, 0, sizeof(g_suspend_probe));
    g_suspend_probe.return_null_proc = true;
    memset(&procs, 0xAA, sizeof(procs));

    ok = bc250_pipeline_query_suspend_query_procs(mock_vkGetInstanceProcAddr, mock_dev, &procs);
    CHECK(!ok && procs.abi_version == 0u && procs.cmd_set_pipeline_query_suspended == NULL,
            "NULL lookup proc must fail and zero procs");

    /* 6. NULL get_proc_addr fails and zeroes output struct. */
    memset(&procs, 0xAA, sizeof(procs));
    ok = bc250_pipeline_query_suspend_query_procs(NULL, mock_dev, &procs);
    CHECK(!ok && procs.abi_version == 0u && procs.cmd_set_pipeline_query_suspended == NULL,
            "NULL get_proc_addr must fail and zero procs");

    /* 7. NULL device fails and zeroes output struct. */
    memset(&g_suspend_probe, 0, sizeof(g_suspend_probe));
    g_suspend_probe.query_return = VK_TRUE;
    g_suspend_probe.out_abi_version = BC250_PIPELINE_QUERY_SUSPEND_ABI_VERSION;
    g_suspend_probe.out_cmd_proc = mock_cmd_set_pipeline_query_suspended;
    memset(&procs, 0xAA, sizeof(procs));

    ok = bc250_pipeline_query_suspend_query_procs(mock_vkGetInstanceProcAddr, VK_NULL_HANDLE, &procs);
    CHECK(!ok && g_suspend_probe.query_calls == 0u &&
            procs.abi_version == 0u && procs.cmd_set_pipeline_query_suspended == NULL,
            "NULL VkDevice must fail without calling query and zero procs");

    /* 8. NULL out_procs returns false safely. */
    ok = bc250_pipeline_query_suspend_query_procs(mock_vkGetInstanceProcAddr, mock_dev, NULL);
    CHECK(!ok, "NULL out_procs must return false");

    /* 9. Bracket AtomicCopyBufferUINT/UINT64 on DIRECT, COMPUTE, and COPY command lists. */
    {
        static const D3D12_COMMAND_LIST_TYPE list_types[] = {
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            D3D12_COMMAND_LIST_TYPE_COMPUTE,
            D3D12_COMMAND_LIST_TYPE_COPY,
        };
        unsigned int idx;

        for (idx = 0; idx < ARRAY_SIZE(list_types); idx++)
        {
            struct d3d12_command_list *list = NULL;
            struct d3d12_command_allocator allocator;
            struct d3d12_resource dst_buf, src_buf;
            struct d3d12_device *device;
            HRESULT hr;

            mock_reset();
            device = create_mock_device(true, true);
            device->pipeline_query_suspend_procs.abi_version = BC250_PIPELINE_QUERY_SUSPEND_ABI_VERSION;
            device->pipeline_query_suspend_procs.cmd_set_pipeline_query_suspended =
                    mock_cmd_set_pipeline_query_suspended;

            hr = d3d12_command_list_create(device, 0, list_types[idx], &list);
            CHECK(hr == S_OK && list != NULL, "Failed to create list type %u", (unsigned)list_types[idx]);

            if (list)
            {
                memset(&allocator, 0, sizeof(allocator));
                allocator.device = device;
                if (list_types[idx] == D3D12_COMMAND_LIST_TYPE_COPY)
                {
                    allocator.primary_pool.vk_queue_flags = VK_QUEUE_TRANSFER_BIT;
                    allocator.primary_pool.vk_family_index = 2;
                }
                list->allocator = &allocator;
                list->is_recording = true;
                list->cmd.iteration_count = 1;
                list->cmd.vk_command_buffer = (VkCommandBuffer)(uintptr_t)(0xC200u + idx);
                list->cmd.iterations[0].vk_command_buffer = list->cmd.vk_command_buffer;

                init_mock_buffer(&dst_buf, (VkBuffer)(uintptr_t)0xB201u, 0x40000000ull, 256);
                init_mock_buffer(&src_buf, (VkBuffer)(uintptr_t)0xB202u, 0x50000000ull, 256);

                /* Early-return path before dispatch must never leave query suspended. */
                ID3D12GraphicsCommandList10_AtomicCopyBufferUINT(&list->ID3D12GraphicsCommandList_iface,
                        (ID3D12Resource *)&dst_buf.ID3D12Resource_iface, 2,
                        (ID3D12Resource *)&src_buf.ID3D12Resource_iface, 0,
                        0, NULL, NULL);
                CHECK(g_mock.query_suspend_calls == 0u && !g_mock.query_suspended,
                        "Early return must not suspend pipeline query (list type %u)", (unsigned)list_types[idx]);

                ID3D12GraphicsCommandList10_AtomicCopyBufferUINT(&list->ID3D12GraphicsCommandList_iface,
                        (ID3D12Resource *)&dst_buf.ID3D12Resource_iface, 16,
                        (ID3D12Resource *)&src_buf.ID3D12Resource_iface, 32,
                        0, NULL, NULL);

                CHECK(g_mock.dispatch_calls == 1u,
                        "Expected 1 dispatch for list type %u, got %u",
                        (unsigned)list_types[idx], g_mock.dispatch_calls);
                CHECK(g_mock.query_suspend_calls == 2u &&
                        g_mock.dispatch_while_query_suspended &&
                        !g_mock.query_suspended,
                        "Dispatch must be bracketed by suspend(TRUE)/suspend(FALSE) (list type %u)",
                        (unsigned)list_types[idx]);
                CHECK(g_mock.query_suspend_true_seq < g_mock.dispatch_seq &&
                        g_mock.dispatch_seq < g_mock.query_suspend_false_seq,
                        "Expected suspend(TRUE) < dispatch < suspend(FALSE) ordering (list type %u)",
                        (unsigned)list_types[idx]);
                CHECK(g_mock.query_suspend_true_cmd == g_mock.dispatch_cmd &&
                        g_mock.query_suspend_false_cmd == g_mock.dispatch_cmd,
                        "Suspend/resume must target dispatch command buffer (list type %u)",
                        (unsigned)list_types[idx]);

                list->allocator = NULL;
                list->is_recording = false;
                ID3D12GraphicsCommandList10_Release(&list->ID3D12GraphicsCommandList_iface);
            }

            destroy_mock_device(device);
        }
    }
}

int main(void)
{
    test_spirv_modules_and_push_constants();
    test_pipeline_lazy_creation_and_feature_gates();
    test_direct_and_predicated_atomic_copy();
    test_copy_queue_fallback_and_global_barriers();
    test_pipeline_query_suspend_abi_and_bracketing();

    if (failures)
    {
        fprintf(stderr, "atomic_copy_test: %u failure(s).\n", failures);
        return 1;
    }

    printf("atomic_copy_test: PASS (BD-500 u32/u64 SPIR-V, lazy pipelines, barriers, predication, copy-queue fallback, pipeline query suspend).\n");
    return 0;
}
