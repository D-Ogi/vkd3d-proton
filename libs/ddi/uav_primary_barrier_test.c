/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: LGPL-2.1-or-later */
/*
 * Offline host unit tests for UAV primary image barriers and cross-submit tracking:
 * 1. Single-CL PRESENT -> UAV / UAV -> PRESENT baseline emits VkImageMemoryBarrier2
 *    (GENERAL + SHADER_WRITE_BIT) and Enhanced TEXTURE barrier tracking.
 * 2. Explicit D3D12_RESOURCE_BARRIER_TYPE_UAV on a candidate (LINEAR / EXTERNAL / ALLOW_DISPLAY)
 *    emits GENERAL -> GENERAL VkImageMemoryBarrier2 (Case b).
 * 3. Negative controls: UAV(normal_optimal_uav) and UAV(NULL) emit global VkMemoryBarrier2 only
 *    (imageMemoryBarrierCount == 0); non-UAV primaries and UAV buffers are not candidates.
 * 4. Cross-submit (Case c): Submit 1 (B0: PRESENT -> UAV, B1 front buffer untouched) ->
 *    Submit 2 (Dispatch only, no barrier) submits ONE VkSubmitInfo2 with [uav_primary_cmd, CL2]
 *    carrying B0 ONLY (NEVER B1!) -> re-executing CL2 replays cleanly -> Submit 3 (B0: UAV -> PRESENT)
 *    removes B0 -> Submit 4 (Dispatch SRV read) has uav_primary_cmd == VK_NULL_HANDLE (deadlock guard).
 * 5. Destruction safety: d3d12_resource_destroy removes B0 (both non-external and VKD3D_RESOURCE_EXTERNAL)
 *    before vkDestroyImage / early return; threaded-queue early release keeps resource alive through
 *    process_execute and leaves zero stale entries.
 * 6. Cross-queue (Direct -> Compute) emits uav_primary_cmd on Compute, and Copy-queue guard ensures
 *    Copy queues never emit uav_primary_cmd.
 * 7. Multi-CL [CL_dispatch, CL_barrier_out] with legacy UAV -> PSR and Enhanced UAV -> PRESENT
 *    (AccessAfter = NO_ACCESS) still prepends uav_primary_cmd (H1).
 * 8. Enhanced TEXTURE barrier with LayoutAfter = COMMON (== PRESENT) and AccessAfter = UNORDERED_ACCESS
 *    keeps active_count == 0 so subsequent Dispatch emits no uav_primary_cmd (C1).
 * 9. Simultaneous transition_cmd + uav_primary_cmd + serializing_semaphore chains pool->timeline
 *    across 2 VkSubmitInfo2 entries with 3 signal semaphores, and rolls back pool->timeline_value
 *    on failed submit (H2).
 * 10. Scale (>16 CBs uav_heap_cmds, >16 active primaries heap snapshot + >4 events heap fallback),
 *     partial-subresource non-eviction + ALIASING barrier eviction (M2), and V10 borrowed-heap
 *     synchronous Release drain across concurrent vkQueueSubmit2 (M1).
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

#define MAX_BARRIER_RECORDS 32
#define MAX_SUBMIT_RECORDS 32
#define MAX_RECORDED_IMAGE_BARRIERS 24
#define MAX_RECORDED_CMDS 24
#define MAX_RECORDED_SEMS 4

struct barrier_record
{
    VkCommandBuffer cmd;
    uint32_t memory_barrier_count;
    uint32_t image_barrier_count;
    VkMemoryBarrier2 mem_barrier;
    VkImageMemoryBarrier2 img_barriers[MAX_RECORDED_IMAGE_BARRIERS];
};

struct submit_record
{
    VkQueue queue;
    uint32_t submit_count;
    uint32_t cmd_counts[4];
    VkCommandBuffer cmds[4][MAX_RECORDED_CMDS];
    uint32_t wait_sem_counts[4];
    VkSemaphore wait_sems[4][MAX_RECORDED_SEMS];
    uint64_t wait_vals[4][MAX_RECORDED_SEMS];
    uint32_t signal_sem_counts[4];
    VkSemaphore signal_sems[4][MAX_RECORDED_SEMS];
    uint64_t signal_vals[4][MAX_RECORDED_SEMS];
};

struct submit_pause_ctx
{
    pthread_mutex_t mutex;
    pthread_cond_t cond;
    bool armed;
    bool in_submit;
    bool release_submit;
};

static struct
{
    pthread_mutex_t lock;
    bool lock_init;
    uint64_t next_handle;

    unsigned int barrier_count;
    struct barrier_record barriers[MAX_BARRIER_RECORDS];

    unsigned int submit_count;
    struct submit_record submits[MAX_SUBMIT_RECORDS];

    VkResult next_submit_result;
    struct submit_pause_ctx *pause_ctx;

    unsigned int dispatch_calls;
    unsigned int destroy_image_calls;
    VkImage last_destroyed_image;
    VkSemaphore last_timeline_semaphore;
    uint32_t active_count_at_destroy_image;
    struct d3d12_device *active_device;
} g_mock;

static void mock_reset_events(void)
{
    if (g_mock.lock_init)
        pthread_mutex_lock(&g_mock.lock);
    g_mock.barrier_count = 0;
    memset(g_mock.barriers, 0, sizeof(g_mock.barriers));
    g_mock.submit_count = 0;
    memset(g_mock.submits, 0, sizeof(g_mock.submits));
    g_mock.next_submit_result = VK_SUCCESS;
    g_mock.pause_ctx = NULL;
    g_mock.dispatch_calls = 0;
    g_mock.destroy_image_calls = 0;
    g_mock.last_destroyed_image = VK_NULL_HANDLE;
    g_mock.active_count_at_destroy_image = 0;
    if (g_mock.lock_init)
        pthread_mutex_unlock(&g_mock.lock);
}

static const struct barrier_record *find_barrier_for_cmd(VkCommandBuffer cmd)
{
    unsigned int i;

    for (i = 0; i < g_mock.barrier_count; i++)
    {
        if (g_mock.barriers[i].cmd == cmd)
            return &g_mock.barriers[i];
    }
    return NULL;
}

static VkResult VKAPI_CALL mock_vkCreateCommandPool(VkDevice device,
        const VkCommandPoolCreateInfo *pCreateInfo, const VkAllocationCallbacks *pAllocator,
        VkCommandPool *pCommandPool)
{
    (void)device; (void)pCreateInfo; (void)pAllocator;
    pthread_mutex_lock(&g_mock.lock);
    *pCommandPool = (VkCommandPool)(uintptr_t)(g_mock.next_handle++);
    pthread_mutex_unlock(&g_mock.lock);
    return VK_SUCCESS;
}

static void VKAPI_CALL mock_vkDestroyCommandPool(VkDevice device, VkCommandPool pool,
        const VkAllocationCallbacks *pAllocator)
{
    (void)device; (void)pool; (void)pAllocator;
}

static VkResult VKAPI_CALL mock_vkResetCommandPool(VkDevice device, VkCommandPool pool,
        VkCommandPoolResetFlags flags)
{
    (void)device; (void)pool; (void)flags;
    return VK_SUCCESS;
}

static VkResult VKAPI_CALL mock_vkAllocateCommandBuffers(VkDevice device,
        const VkCommandBufferAllocateInfo *pAllocateInfo, VkCommandBuffer *pCommandBuffers)
{
    uint32_t i;

    (void)device;
    pthread_mutex_lock(&g_mock.lock);
    for (i = 0; i < pAllocateInfo->commandBufferCount; i++)
        pCommandBuffers[i] = (VkCommandBuffer)(uintptr_t)(g_mock.next_handle++);
    pthread_mutex_unlock(&g_mock.lock);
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

static VkResult VKAPI_CALL mock_vkResetCommandBuffer(VkCommandBuffer cmd, VkCommandBufferResetFlags flags)
{
    (void)cmd; (void)flags;
    return VK_SUCCESS;
}

static VkResult VKAPI_CALL mock_vkCreateSemaphore(VkDevice device,
        const VkSemaphoreCreateInfo *pCreateInfo, const VkAllocationCallbacks *pAllocator,
        VkSemaphore *pSemaphore)
{
    const VkBaseInStructure *pnext;
    bool is_timeline = false;

    (void)device; (void)pAllocator;
    if (pCreateInfo)
    {
        for (pnext = pCreateInfo->pNext; pnext; pnext = pnext->pNext)
        {
            if (pnext->sType == VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO)
            {
                const VkSemaphoreTypeCreateInfo *ti = (const VkSemaphoreTypeCreateInfo *)pnext;
                if (ti->semaphoreType == VK_SEMAPHORE_TYPE_TIMELINE)
                    is_timeline = true;
            }
        }
    }
    pthread_mutex_lock(&g_mock.lock);
    *pSemaphore = (VkSemaphore)(uintptr_t)(g_mock.next_handle++);
    if (is_timeline)
        g_mock.last_timeline_semaphore = *pSemaphore;
    pthread_mutex_unlock(&g_mock.lock);
    return VK_SUCCESS;
}

static void VKAPI_CALL mock_vkDestroySemaphore(VkDevice device, VkSemaphore sem,
        const VkAllocationCallbacks *pAllocator)
{
    (void)device; (void)sem; (void)pAllocator;
}

static VkResult VKAPI_CALL mock_vkGetSemaphoreCounterValue(VkDevice device, VkSemaphore sem, uint64_t *pValue)
{
    (void)device; (void)sem;
    *pValue = 1000000ull;
    return VK_SUCCESS;
}

static VkResult VKAPI_CALL mock_vkWaitSemaphores(VkDevice device, const VkSemaphoreWaitInfo *pWaitInfo,
        uint64_t timeout)
{
    (void)device; (void)pWaitInfo; (void)timeout;
    return VK_SUCCESS;
}

static VkResult VKAPI_CALL mock_vkQueueWaitIdle(VkQueue queue)
{
    (void)queue;
    return VK_SUCCESS;
}

static void VKAPI_CALL mock_vkDestroyImage(VkDevice device, VkImage image,
        const VkAllocationCallbacks *pAllocator)
{
    (void)device; (void)pAllocator;
    pthread_mutex_lock(&g_mock.lock);
    g_mock.destroy_image_calls++;
    g_mock.last_destroyed_image = image;
    if (g_mock.active_device)
    {
        g_mock.active_count_at_destroy_image = vkd3d_atomic_uint32_load_explicit(
                &g_mock.active_device->uav_primary_tracker.active_count,
                vkd3d_memory_order_acquire);
    }
    pthread_mutex_unlock(&g_mock.lock);
}

static void VKAPI_CALL mock_vkCmdBindPipeline(VkCommandBuffer cmd, VkPipelineBindPoint bindPoint,
        VkPipeline pipeline)
{
    (void)cmd; (void)bindPoint; (void)pipeline;
}

static void VKAPI_CALL mock_vkCmdDispatch(VkCommandBuffer cmd, uint32_t x, uint32_t y, uint32_t z)
{
    (void)cmd; (void)x; (void)y; (void)z;
    pthread_mutex_lock(&g_mock.lock);
    g_mock.dispatch_calls++;
    pthread_mutex_unlock(&g_mock.lock);
}

static void VKAPI_CALL mock_vkCmdDraw(VkCommandBuffer cmd, uint32_t vertex_count,
        uint32_t instance_count, uint32_t first_vertex, uint32_t first_instance)
{
    (void)cmd; (void)vertex_count; (void)instance_count; (void)first_vertex; (void)first_instance;
    pthread_mutex_lock(&g_mock.lock);
    g_mock.dispatch_calls++;
    pthread_mutex_unlock(&g_mock.lock);
}

static void VKAPI_CALL mock_vkCmdDrawIndexed(VkCommandBuffer cmd, uint32_t index_count,
        uint32_t instance_count, uint32_t first_index, int32_t vertex_offset, uint32_t first_instance)
{
    (void)cmd; (void)index_count; (void)instance_count; (void)first_index;
    (void)vertex_offset; (void)first_instance;
    pthread_mutex_lock(&g_mock.lock);
    g_mock.dispatch_calls++;
    pthread_mutex_unlock(&g_mock.lock);
}

static void VKAPI_CALL mock_vkCmdDrawMeshTasksEXT(VkCommandBuffer cmd, uint32_t x, uint32_t y, uint32_t z)
{
    (void)cmd; (void)x; (void)y; (void)z;
    pthread_mutex_lock(&g_mock.lock);
    g_mock.dispatch_calls++;
    pthread_mutex_unlock(&g_mock.lock);
}

static void VKAPI_CALL mock_vkCmdDrawIndirect(VkCommandBuffer cmd, VkBuffer buffer,
        VkDeviceSize offset, uint32_t draw_count, uint32_t stride)
{
    (void)cmd; (void)buffer; (void)offset; (void)draw_count; (void)stride;
    pthread_mutex_lock(&g_mock.lock);
    g_mock.dispatch_calls++;
    pthread_mutex_unlock(&g_mock.lock);
}

static void VKAPI_CALL mock_vkCmdPipelineBarrier2(VkCommandBuffer cmd, const VkDependencyInfo *pDep)
{
    pthread_mutex_lock(&g_mock.lock);
    if (g_mock.barrier_count < MAX_BARRIER_RECORDS)
    {
        struct barrier_record *rec = &g_mock.barriers[g_mock.barrier_count];
        uint32_t i;

        memset(rec, 0, sizeof(*rec));
        rec->cmd = cmd;
        if (pDep)
        {
            rec->memory_barrier_count = pDep->memoryBarrierCount;
            rec->image_barrier_count = pDep->imageMemoryBarrierCount;
            if (pDep->memoryBarrierCount > 0 && pDep->pMemoryBarriers)
                rec->mem_barrier = pDep->pMemoryBarriers[0];
            for (i = 0; i < pDep->imageMemoryBarrierCount && i < MAX_RECORDED_IMAGE_BARRIERS; i++)
                rec->img_barriers[i] = pDep->pImageMemoryBarriers[i];
        }
    }
    g_mock.barrier_count++;
    pthread_mutex_unlock(&g_mock.lock);
}

static VkResult VKAPI_CALL mock_vkQueueSubmit2(VkQueue queue, uint32_t submitCount,
        const VkSubmitInfo2 *pSubmits, VkFence fence)
{
    struct submit_pause_ctx *pause_ctx;
    VkResult vr;

    (void)fence;
    pthread_mutex_lock(&g_mock.lock);
    if (g_mock.submit_count < MAX_SUBMIT_RECORDS)
    {
        struct submit_record *rec = &g_mock.submits[g_mock.submit_count];
        uint32_t i, j;

        memset(rec, 0, sizeof(*rec));
        rec->queue = queue;
        rec->submit_count = submitCount;
        for (i = 0; i < submitCount && i < 4; i++)
        {
            rec->cmd_counts[i] = pSubmits[i].commandBufferInfoCount;
            for (j = 0; j < pSubmits[i].commandBufferInfoCount && j < MAX_RECORDED_CMDS; j++)
                rec->cmds[i][j] = pSubmits[i].pCommandBufferInfos[j].commandBuffer;
            rec->wait_sem_counts[i] = pSubmits[i].waitSemaphoreInfoCount;
            for (j = 0; j < pSubmits[i].waitSemaphoreInfoCount && j < MAX_RECORDED_SEMS; j++)
            {
                rec->wait_sems[i][j] = pSubmits[i].pWaitSemaphoreInfos[j].semaphore;
                rec->wait_vals[i][j] = pSubmits[i].pWaitSemaphoreInfos[j].value;
            }
            rec->signal_sem_counts[i] = pSubmits[i].signalSemaphoreInfoCount;
            for (j = 0; j < pSubmits[i].signalSemaphoreInfoCount && j < MAX_RECORDED_SEMS; j++)
            {
                rec->signal_sems[i][j] = pSubmits[i].pSignalSemaphoreInfos[j].semaphore;
                rec->signal_vals[i][j] = pSubmits[i].pSignalSemaphoreInfos[j].value;
            }
        }
    }
    g_mock.submit_count++;
    vr = g_mock.next_submit_result;
    g_mock.next_submit_result = VK_SUCCESS;
    pause_ctx = g_mock.pause_ctx;
    pthread_mutex_unlock(&g_mock.lock);

    if (pause_ctx)
    {
        pthread_mutex_lock(&pause_ctx->mutex);
        if (pause_ctx->armed)
        {
            pause_ctx->armed = false;
            pause_ctx->in_submit = true;
            pthread_cond_broadcast(&pause_ctx->cond);
            while (!pause_ctx->release_submit)
                pthread_cond_wait(&pause_ctx->cond, &pause_ctx->mutex);
            pause_ctx->in_submit = false;
            pthread_cond_broadcast(&pause_ctx->cond);
        }
        pthread_mutex_unlock(&pause_ctx->mutex);
    }

    return vr;
}

static HRESULT APIENTRY mock_bind_queue(void *userdata, void *cookie, VkQueue queue)
{
    (void)userdata; (void)cookie; (void)queue;
    return S_OK;
}

static void APIENTRY mock_unbind_queue(void *userdata, void *cookie, VkQueue queue)
{
    (void)userdata; (void)cookie; (void)queue;
}

static struct vkd3d_queue_family_info g_direct_qf;
static struct vkd3d_queue_family_info g_compute_qf;
static struct vkd3d_queue_family_info g_copy_qf;
static struct vkd3d_queue g_direct_vk_queue;
static struct vkd3d_queue *g_direct_vk_queue_ptr;
static struct vkd3d_queue g_compute_vk_queue;
static struct vkd3d_queue *g_compute_vk_queue_ptr;
static struct vkd3d_queue g_copy_vk_queue;
static struct vkd3d_queue *g_copy_vk_queue_ptr;
static struct vkd3d_queue g_fallback_vk_queue;
static struct vkd3d_format g_mock_formats[256];
static struct vkd3d_format g_mock_ds_formats[256];
static struct vkd3d_format_compatibility_list g_mock_compat_lists[256];

static struct d3d12_device *create_mock_device(bool inline_queues)
{
    struct d3d12_device *device = calloc(1, sizeof(*device));

    if (!g_mock.lock_init)
    {
        pthread_mutex_init(&g_mock.lock, NULL);
        g_mock.lock_init = true;
    }
    mock_reset_events();
    g_mock.next_handle = 0x5000u;
    g_mock.last_timeline_semaphore = VK_NULL_HANDLE;
    g_mock.active_device = device;

    device->refcount = 1;
    device->independent_device = true;
    device->vk_device = (VkDevice)(uintptr_t)0x1111u;
    device->inline_queues = inline_queues;
    device->inline_callbacks.pfn_bind_queue = mock_bind_queue;
    device->inline_callbacks.pfn_unbind_queue = mock_unbind_queue;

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
    g_direct_qf.queue_count = 1;
    g_direct_vk_queue_ptr = &g_direct_vk_queue;
    g_direct_qf.queues = &g_direct_vk_queue_ptr;
    device->queue_families[VKD3D_QUEUE_FAMILY_GRAPHICS] = &g_direct_qf;

    memset(&g_compute_qf, 0, sizeof(g_compute_qf));
    g_compute_qf.vk_family_index = 1;
    g_compute_qf.vk_queue_flags = VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
    g_compute_qf.queue_count = 1;
    g_compute_vk_queue_ptr = &g_compute_vk_queue;
    g_compute_qf.queues = &g_compute_vk_queue_ptr;
    device->queue_families[VKD3D_QUEUE_FAMILY_COMPUTE] = &g_compute_qf;

    memset(&g_copy_qf, 0, sizeof(g_copy_qf));
    g_copy_qf.vk_family_index = 2;
    g_copy_qf.vk_queue_flags = VK_QUEUE_TRANSFER_BIT;
    g_copy_qf.queue_count = 1;
    g_copy_vk_queue_ptr = &g_copy_vk_queue;
    g_copy_qf.queues = &g_copy_vk_queue_ptr;
    device->queue_families[VKD3D_QUEUE_FAMILY_TRANSFER] = &g_copy_qf;

    memset(&g_direct_vk_queue, 0, sizeof(g_direct_vk_queue));
    pthread_mutex_init(&g_direct_vk_queue.mutex, NULL);
    pthread_mutex_init(&g_direct_vk_queue.command_queue_mutex, NULL);
    g_direct_vk_queue.vk_queue = (VkQueue)(uintptr_t)0xA001u;
    g_direct_vk_queue.device = device;
    g_direct_vk_queue.vk_family_index = 0;
    g_direct_vk_queue.vk_queue_flags = g_direct_qf.vk_queue_flags;
    g_direct_vk_queue.submission_timeline = (VkSemaphore)(uintptr_t)0xB001u;

    memset(&g_compute_vk_queue, 0, sizeof(g_compute_vk_queue));
    pthread_mutex_init(&g_compute_vk_queue.mutex, NULL);
    pthread_mutex_init(&g_compute_vk_queue.command_queue_mutex, NULL);
    g_compute_vk_queue.vk_queue = (VkQueue)(uintptr_t)0xA002u;
    g_compute_vk_queue.device = device;
    g_compute_vk_queue.vk_family_index = 1;
    g_compute_vk_queue.vk_queue_flags = g_compute_qf.vk_queue_flags;
    g_compute_vk_queue.submission_timeline = (VkSemaphore)(uintptr_t)0xB002u;

    memset(&g_copy_vk_queue, 0, sizeof(g_copy_vk_queue));
    pthread_mutex_init(&g_copy_vk_queue.mutex, NULL);
    pthread_mutex_init(&g_copy_vk_queue.command_queue_mutex, NULL);
    g_copy_vk_queue.vk_queue = (VkQueue)(uintptr_t)0xA003u;
    g_copy_vk_queue.device = device;
    g_copy_vk_queue.vk_family_index = 2;
    g_copy_vk_queue.vk_queue_flags = g_copy_qf.vk_queue_flags;
    g_copy_vk_queue.submission_timeline = (VkSemaphore)(uintptr_t)0xB003u;

    memset(&g_fallback_vk_queue, 0, sizeof(g_fallback_vk_queue));
    pthread_mutex_init(&g_fallback_vk_queue.mutex, NULL);
    pthread_mutex_init(&g_fallback_vk_queue.command_queue_mutex, NULL);
    g_fallback_vk_queue.vk_queue = (VkQueue)(uintptr_t)0xA0FFu;
    g_fallback_vk_queue.device = device;
    g_fallback_vk_queue.vk_family_index = 0;
    g_fallback_vk_queue.vk_queue_flags = g_direct_qf.vk_queue_flags;
    g_fallback_vk_queue.submission_timeline = (VkSemaphore)(uintptr_t)0xB0FFu;
    device->memory_transfers.vkd3d_queue = &g_fallback_vk_queue;

    device->vk_procs.vkCreateCommandPool = mock_vkCreateCommandPool;
    device->vk_procs.vkDestroyCommandPool = mock_vkDestroyCommandPool;
    device->vk_procs.vkResetCommandPool = mock_vkResetCommandPool;
    device->vk_procs.vkAllocateCommandBuffers = mock_vkAllocateCommandBuffers;
    device->vk_procs.vkFreeCommandBuffers = mock_vkFreeCommandBuffers;
    device->vk_procs.vkBeginCommandBuffer = mock_vkBeginCommandBuffer;
    device->vk_procs.vkEndCommandBuffer = mock_vkEndCommandBuffer;
    device->vk_procs.vkResetCommandBuffer = mock_vkResetCommandBuffer;
    device->vk_procs.vkCreateSemaphore = mock_vkCreateSemaphore;
    device->vk_procs.vkDestroySemaphore = mock_vkDestroySemaphore;
    device->vk_procs.vkGetSemaphoreCounterValue = mock_vkGetSemaphoreCounterValue;
    device->vk_procs.vkWaitSemaphores = mock_vkWaitSemaphores;
    device->vk_procs.vkQueueWaitIdle = mock_vkQueueWaitIdle;
    device->vk_procs.vkDestroyImage = mock_vkDestroyImage;
    device->vk_procs.vkCmdBindPipeline = mock_vkCmdBindPipeline;
    device->vk_procs.vkCmdDispatch = mock_vkCmdDispatch;
    device->vk_procs.vkCmdDraw = mock_vkCmdDraw;
    device->vk_procs.vkCmdDrawIndexed = mock_vkCmdDrawIndexed;
    device->vk_procs.vkCmdDrawMeshTasksEXT = mock_vkCmdDrawMeshTasksEXT;
    device->vk_procs.vkCmdDrawIndirect = mock_vkCmdDrawIndirect;
    device->vk_procs.vkCmdPipelineBarrier2 = mock_vkCmdPipelineBarrier2;
    device->vk_procs.vkQueueSubmit2 = mock_vkQueueSubmit2;

    memset(g_mock_formats, 0, sizeof(g_mock_formats));
    memset(g_mock_ds_formats, 0, sizeof(g_mock_ds_formats));
    memset(g_mock_compat_lists, 0, sizeof(g_mock_compat_lists));
    device->formats = g_mock_formats;
    device->depth_stencil_formats = g_mock_ds_formats;
    device->format_compatibility_lists = g_mock_compat_lists;
    device->format_compatibility_list_count = ARRAY_SIZE(g_mock_compat_lists);

    pthread_mutex_init(&device->mutex, NULL);
    pthread_mutex_init(&device->global_submission_mutex, NULL);
    pthread_mutex_init(&device->inline_mutex, NULL);
    pthread_mutex_init(&device->memory_transfers.mutex, NULL);
    vkd3d_uav_primary_tracker_init(&device->uav_primary_tracker);
    vkd3d_private_store_init(&device->private_store);

    return device;
}

static void destroy_mock_device(struct d3d12_device *device)
{
    g_mock.active_device = NULL;
    vkd3d_free(device->inline_command_queues);
    vkd3d_private_store_destroy(&device->private_store);
    vkd3d_uav_primary_tracker_cleanup(&device->uav_primary_tracker);
    pthread_mutex_destroy(&device->memory_transfers.mutex);
    pthread_mutex_destroy(&device->inline_mutex);
    pthread_mutex_destroy(&device->global_submission_mutex);
    pthread_mutex_destroy(&device->mutex);
    pthread_mutex_destroy(&g_fallback_vk_queue.command_queue_mutex);
    pthread_mutex_destroy(&g_fallback_vk_queue.mutex);
    vkd3d_free(g_copy_vk_queue.command_queues);
    pthread_mutex_destroy(&g_copy_vk_queue.command_queue_mutex);
    pthread_mutex_destroy(&g_copy_vk_queue.mutex);
    vkd3d_free(g_compute_vk_queue.command_queues);
    pthread_mutex_destroy(&g_compute_vk_queue.command_queue_mutex);
    pthread_mutex_destroy(&g_compute_vk_queue.mutex);
    vkd3d_free(g_direct_vk_queue.command_queues);
    pthread_mutex_destroy(&g_direct_vk_queue.command_queue_mutex);
    pthread_mutex_destroy(&g_direct_vk_queue.mutex);
    free(device);
}

static struct d3d12_command_list *create_mock_list(struct d3d12_device *device,
        D3D12_COMMAND_LIST_TYPE type, struct d3d12_command_allocator **out_alloc)
{
    struct d3d12_command_allocator *alloc = NULL;
    struct d3d12_command_list *list = NULL;
    HRESULT hr;

    hr = d3d12_command_allocator_create(device, type, 0, &alloc);
    CHECK(SUCCEEDED(hr) && alloc != NULL, "d3d12_command_allocator_create(%d) failed: %08lx",
            (int)type, (unsigned long)hr);
    hr = d3d12_command_list_create(device, 0, type, &list);
    CHECK(SUCCEEDED(hr) && list != NULL, "d3d12_command_list_create(%d) failed: %08lx",
            (int)type, (unsigned long)hr);
    hr = ID3D12GraphicsCommandList10_Reset(&list->ID3D12GraphicsCommandList_iface,
            &alloc->ID3D12CommandAllocator_iface, NULL);
    CHECK(SUCCEEDED(hr), "command list Reset(%d) failed: %08lx", (int)type, (unsigned long)hr);

    *out_alloc = alloc;
    return list;
}

static struct d3d12_command_queue *create_mock_queue(struct d3d12_device *device,
        D3D12_COMMAND_LIST_TYPE type)
{
    struct d3d12_command_queue *queue = NULL;
    D3D12_COMMAND_QUEUE_DESC desc;
    HRESULT hr;

    memset(&desc, 0, sizeof(desc));
    desc.Type = type;

    if (device->inline_queues)
        hr = d3d12_command_queue_create_inline(device, &desc, (void *)(uintptr_t)(type + 1), &queue);
    else
        hr = d3d12_command_queue_create(device, &desc, VK_QUEUE_FAMILY_IGNORED, &queue);

    CHECK(SUCCEEDED(hr) && queue != NULL, "create_mock_queue(type=%d inline=%d) failed: %08lx",
            (int)type, (int)device->inline_queues, (unsigned long)hr);
    return queue;
}

static void init_mock_rgba8_format(struct vkd3d_format *fmt)
{
    memset(fmt, 0, sizeof(*fmt));
    fmt->dxgi_format = DXGI_FORMAT_R8G8B8A8_UNORM;
    fmt->vk_format = VK_FORMAT_R8G8B8A8_UNORM;
    fmt->vk_aspect_mask = VK_IMAGE_ASPECT_COLOR_BIT;
    fmt->byte_count = 4;
}

static void init_mock_texture(struct d3d12_resource *res, struct d3d12_device *device,
        VkImage vk_img, const struct vkd3d_format *fmt,
        D3D12_RESOURCE_FLAGS res_flags, uint32_t vkd3d_flags, D3D12_HEAP_FLAGS heap_flags)
{
    extern CONST_VTBL struct ID3D12Resource2Vtbl d3d12_resource_vtbl;

    memset(res, 0, sizeof(*res));
    res->ID3D12Resource_iface.lpVtbl = &d3d12_resource_vtbl;
    res->refcount = 1;
    res->internal_refcount = 1;
    res->device = device;
    res->desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    res->desc.Width = 1920;
    res->desc.Height = 1080;
    res->desc.DepthOrArraySize = 1;
    res->desc.MipLevels = 1;
    res->desc.Format = fmt->dxgi_format;
    res->desc.SampleDesc.Count = 1;
    res->desc.Flags = res_flags;
    res->heap_flags = heap_flags;
    res->format = fmt;
    res->flags = vkd3d_flags;
    res->res.vk_image = vk_img;
    res->common_layout = VK_IMAGE_LAYOUT_GENERAL;
    vkd3d_private_store_init(&res->private_store);
    d3d_destruction_notifier_init(&res->destruction_notifier, (IUnknown *)&res->ID3D12Resource_iface);
}

static void cleanup_stack_texture(struct d3d12_resource *res)
{
    d3d_destruction_notifier_free(&res->destruction_notifier);
    vkd3d_private_store_destroy(&res->private_store);
}

static void init_mock_buffer(struct d3d12_resource *res, struct d3d12_device *device,
        VkBuffer vk_buf, D3D12_RESOURCE_FLAGS res_flags, uint32_t vkd3d_flags)
{
    extern CONST_VTBL struct ID3D12Resource2Vtbl d3d12_resource_vtbl;

    memset(res, 0, sizeof(*res));
    res->ID3D12Resource_iface.lpVtbl = &d3d12_resource_vtbl;
    res->refcount = 1;
    res->internal_refcount = 1;
    res->device = device;
    res->desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    res->desc.Width = 4096;
    res->desc.Height = 1;
    res->desc.DepthOrArraySize = 1;
    res->desc.MipLevels = 1;
    res->desc.Flags = res_flags;
    res->flags = vkd3d_flags;
    res->res.vk_buffer = vk_buf;
}

static void init_mock_compute_pso(struct d3d12_pipeline_state *pso, VkPipeline vk_pipe)
{
    memset(pso, 0, sizeof(*pso));
    pso->pipeline_type = VKD3D_PIPELINE_TYPE_COMPUTE;
    pso->compute.vk_pipeline = vk_pipe;
}

static void record_dispatch(struct d3d12_command_list *list, struct d3d12_pipeline_state *pso)
{
    list->state = pso;
    list->active_pipeline_type = pso->pipeline_type;
    list->current_pipeline = VK_NULL_HANDLE;
    list->command_buffer_pipeline = VK_NULL_HANDLE;
    ID3D12GraphicsCommandList10_Dispatch(&list->ID3D12GraphicsCommandList_iface, 1, 1, 1);
}

/* Case 1: Single-CL PRESENT -> UAV / UAV -> PRESENT baseline + Enhanced TEXTURE barrier tracking. */
static void test_single_cl_transition_baseline(void)
{
    struct d3d12_device *device = create_mock_device(true);
    struct d3d12_command_allocator *alloc = NULL;
    struct d3d12_command_list *list = create_mock_list(device, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc);
    struct vkd3d_format fmt;
    struct d3d12_resource primary;
    D3D12_RESOURCE_BARRIER b;
    D3D12_TEXTURE_BARRIER tex_b;
    D3D12_BARRIER_GROUP group;

    init_mock_rgba8_format(&fmt);
    init_mock_texture(&primary, device, (VkImage)(uintptr_t)0x4001u, &fmt,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            VKD3D_RESOURCE_LINEAR_IMAGE | VKD3D_RESOURCE_GENERAL_LAYOUT,
            D3D12_HEAP_FLAG_NONE);

    CHECK(d3d12_resource_is_uav_primary_candidate(&primary),
            "Case 1: linear UAV texture must satisfy candidate predicate");

    /* PRESENT -> UNORDERED_ACCESS */
    mock_reset_events();
    memset(&b, 0, sizeof(b));
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = (ID3D12Resource *)&primary.ID3D12Resource_iface;
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    b.Transition.StateBefore = D3D12_RESOURCE_STATE_PRESENT;
    b.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    ID3D12GraphicsCommandList10_ResourceBarrier(&list->ID3D12GraphicsCommandList_iface, 1, &b);

    CHECK(g_mock.barrier_count == 1 && g_mock.barriers[0].image_barrier_count == 1,
            "Case 1: PRESENT -> UAV must emit 1 VkImageMemoryBarrier2 (got calls=%u img=%u)",
            g_mock.barrier_count, g_mock.barriers[0].image_barrier_count);
    CHECK(g_mock.barriers[0].img_barriers[0].image == primary.res.vk_image &&
            g_mock.barriers[0].img_barriers[0].newLayout == VK_IMAGE_LAYOUT_GENERAL &&
            (g_mock.barriers[0].img_barriers[0].dstAccessMask & VK_ACCESS_2_SHADER_WRITE_BIT) != 0,
            "Case 1: PRESENT -> UAV image barrier must target B0 in GENERAL with SHADER_WRITE_BIT");
    CHECK(list->uav_primary_events_count == 1 &&
            list->uav_primary_events[0].resource == &primary &&
            list->uav_primary_events[0].in_uav &&
            list->uav_primary_events[0].barrier_emitted,
            "Case 1: PRESENT -> UAV must record in_uav=true, barrier_emitted=true");

    /* UNORDERED_ACCESS -> PRESENT */
    mock_reset_events();
    b.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    b.Transition.StateAfter = D3D12_RESOURCE_STATE_PRESENT;
    ID3D12GraphicsCommandList10_ResourceBarrier(&list->ID3D12GraphicsCommandList_iface, 1, &b);

    CHECK(g_mock.barrier_count == 1 && g_mock.barriers[0].image_barrier_count == 1,
            "Case 1: UAV -> PRESENT must emit 1 VkImageMemoryBarrier2");
    CHECK(g_mock.barriers[0].img_barriers[0].image == primary.res.vk_image &&
            g_mock.barriers[0].img_barriers[0].oldLayout == VK_IMAGE_LAYOUT_GENERAL &&
            (g_mock.barriers[0].img_barriers[0].srcAccessMask & VK_ACCESS_2_SHADER_WRITE_BIT) != 0,
            "Case 1: UAV -> PRESENT image barrier must carry GENERAL + src SHADER_WRITE_BIT");
    CHECK(list->uav_primary_events_count == 1 &&
            !list->uav_primary_events[0].in_uav &&
            list->uav_primary_events[0].barrier_emitted,
            "Case 1: UAV -> PRESENT on same CL must update in_uav=false and keep prior barrier_emitted=true");

    /* Fresh CL with ONLY UAV -> PRESENT must record in_uav=false, barrier_emitted=false (H1). */
    {
        struct d3d12_command_allocator *exit_alloc = NULL;
        struct d3d12_command_list *exit_list = create_mock_list(device, D3D12_COMMAND_LIST_TYPE_DIRECT, &exit_alloc);
        ID3D12GraphicsCommandList10_ResourceBarrier(&exit_list->ID3D12GraphicsCommandList_iface, 1, &b);
        CHECK(exit_list->uav_primary_events_count == 1 &&
                !exit_list->uav_primary_events[0].in_uav &&
                !exit_list->uav_primary_events[0].barrier_emitted,
                "Case 1 (H1): standalone UAV -> PRESENT must record in_uav=false, barrier_emitted=false");
        ID3D12GraphicsCommandList10_Release(&exit_list->ID3D12GraphicsCommandList_iface);
        ID3D12CommandAllocator_Release(&exit_alloc->ID3D12CommandAllocator_iface);
    }

    /* Enhanced TEXTURE barrier PRESENT -> UNORDERED_ACCESS */
    mock_reset_events();
    memset(&tex_b, 0, sizeof(tex_b));
    tex_b.SyncBefore = D3D12_BARRIER_SYNC_NONE;
    tex_b.SyncAfter = D3D12_BARRIER_SYNC_COMPUTE_SHADING;
    tex_b.AccessBefore = D3D12_BARRIER_ACCESS_NO_ACCESS;
    tex_b.AccessAfter = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS;
    tex_b.LayoutBefore = D3D12_BARRIER_LAYOUT_PRESENT;
    tex_b.LayoutAfter = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS;
    tex_b.pResource = (ID3D12Resource *)&primary.ID3D12Resource_iface;
    tex_b.Subresources.IndexOrFirstMipLevel = 0xffffffffu;
    memset(&group, 0, sizeof(group));
    group.Type = D3D12_BARRIER_TYPE_TEXTURE;
    group.NumBarriers = 1;
    group.pTextureBarriers = &tex_b;
    ID3D12GraphicsCommandList10_Barrier(&list->ID3D12GraphicsCommandList_iface, 1, &group);

    CHECK(list->uav_primary_events_count == 1 &&
            list->uav_primary_events[0].in_uav &&
            list->uav_primary_events[0].barrier_emitted,
            "Case 1: Enhanced TEXTURE PRESENT -> UAV must update in_uav=true, barrier_emitted=true");

    cleanup_stack_texture(&primary);
    ID3D12GraphicsCommandList10_Release(&list->ID3D12GraphicsCommandList_iface);
    ID3D12CommandAllocator_Release(&alloc->ID3D12CommandAllocator_iface);
    destroy_mock_device(device);
}

/* Case 2: Explicit D3D12_RESOURCE_BARRIER_TYPE_UAV on candidates emits GENERAL -> GENERAL image barrier. */
static void test_explicit_uav_barrier_on_candidates(void)
{
    struct d3d12_device *device = create_mock_device(true);
    struct d3d12_command_allocator *alloc = NULL;
    struct d3d12_command_list *list = create_mock_list(device, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc);
    struct vkd3d_format fmt;
    struct d3d12_resource linear_tex, external_tex, display_tex;
    struct d3d12_resource *candidates[3];
    const char *names[3] = { "LINEAR_IMAGE", "EXTERNAL", "ALLOW_DISPLAY" };
    unsigned int i;

    init_mock_rgba8_format(&fmt);
    init_mock_texture(&linear_tex, device, (VkImage)(uintptr_t)0x4101u, &fmt,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            VKD3D_RESOURCE_LINEAR_IMAGE, D3D12_HEAP_FLAG_NONE);
    init_mock_texture(&external_tex, device, (VkImage)(uintptr_t)0x4102u, &fmt,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            VKD3D_RESOURCE_EXTERNAL, D3D12_HEAP_FLAG_NONE);
    init_mock_texture(&display_tex, device, (VkImage)(uintptr_t)0x4103u, &fmt,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            0, D3D12_HEAP_FLAG_ALLOW_DISPLAY);

    candidates[0] = &linear_tex;
    candidates[1] = &external_tex;
    candidates[2] = &display_tex;

    for (i = 0; i < ARRAY_SIZE(candidates); i++)
    {
        D3D12_RESOURCE_BARRIER b;

        CHECK(d3d12_resource_is_uav_primary_candidate(candidates[i]),
                "Case 2 (%s): must satisfy candidate predicate", names[i]);

        mock_reset_events();
        memset(&b, 0, sizeof(b));
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        b.UAV.pResource = (ID3D12Resource *)&candidates[i]->ID3D12Resource_iface;
        ID3D12GraphicsCommandList10_ResourceBarrier(&list->ID3D12GraphicsCommandList_iface, 1, &b);

        CHECK(g_mock.barrier_count == 1,
                "Case 2 (%s): expected 1 vkCmdPipelineBarrier2, got %u", names[i], g_mock.barrier_count);
        CHECK(g_mock.barriers[0].image_barrier_count == 1 && g_mock.barriers[0].memory_barrier_count == 0,
                "Case 2 (%s): expected 1 image barrier and 0 memory barriers, got img=%u mem=%u",
                names[i], g_mock.barriers[0].image_barrier_count, g_mock.barriers[0].memory_barrier_count);
        CHECK(g_mock.barriers[0].img_barriers[0].image == candidates[i]->res.vk_image &&
                g_mock.barriers[0].img_barriers[0].oldLayout == VK_IMAGE_LAYOUT_GENERAL &&
                g_mock.barriers[0].img_barriers[0].newLayout == VK_IMAGE_LAYOUT_GENERAL,
                "Case 2 (%s): image barrier must be GENERAL -> GENERAL on candidate image", names[i]);
        CHECK((g_mock.barriers[0].img_barriers[0].srcAccessMask & VK_ACCESS_2_SHADER_WRITE_BIT) != 0 &&
                (g_mock.barriers[0].img_barriers[0].dstAccessMask & VK_ACCESS_2_SHADER_WRITE_BIT) != 0,
                "Case 2 (%s): image barrier must carry SHADER_WRITE_BIT in src and dst access", names[i]);
    }

    CHECK(list->uav_primary_events_count == 3,
            "Case 2: expected 3 tracked candidate events, got %zu", list->uav_primary_events_count);

    cleanup_stack_texture(&display_tex);
    cleanup_stack_texture(&external_tex);
    cleanup_stack_texture(&linear_tex);
    ID3D12GraphicsCommandList10_Release(&list->ID3D12GraphicsCommandList_iface);
    ID3D12CommandAllocator_Release(&alloc->ID3D12CommandAllocator_iface);
    destroy_mock_device(device);
}

/* Case 3: Negative controls: normal optimal UAV texture and UAV(NULL) keep global VkMemoryBarrier2 only. */
static void test_negative_controls(void)
{
    struct d3d12_device *device = create_mock_device(true);
    struct d3d12_command_allocator *alloc = NULL;
    struct d3d12_command_list *list = create_mock_list(device, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc);
    struct vkd3d_format fmt;
    struct d3d12_resource optimal_uav, non_uav_primary, uav_buf;
    D3D12_RESOURCE_BARRIER b;

    init_mock_rgba8_format(&fmt);
    init_mock_texture(&optimal_uav, device, (VkImage)(uintptr_t)0x4201u, &fmt,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            VKD3D_RESOURCE_COMMITTED | VKD3D_RESOURCE_ALLOCATION,
            D3D12_HEAP_FLAG_NONE);
    init_mock_texture(&non_uav_primary, device, (VkImage)(uintptr_t)0x4202u, &fmt,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            VKD3D_RESOURCE_LINEAR_IMAGE | VKD3D_RESOURCE_EXTERNAL,
            D3D12_HEAP_FLAG_ALLOW_DISPLAY);
    init_mock_buffer(&uav_buf, device, (VkBuffer)(uintptr_t)0x4203u,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            VKD3D_RESOURCE_EXTERNAL | VKD3D_RESOURCE_LINEAR_IMAGE);

    CHECK(!d3d12_resource_is_uav_primary_candidate(NULL), "Case 3: NULL must not be candidate");
    CHECK(!d3d12_resource_is_uav_primary_candidate(&optimal_uav),
            "Case 3: normal optimal UAV texture must not be candidate");
    CHECK(!d3d12_resource_is_uav_primary_candidate(&non_uav_primary),
            "Case 3: primary without ALLOW_UNORDERED_ACCESS must not be candidate");
    CHECK(!d3d12_resource_is_uav_primary_candidate(&uav_buf),
            "Case 3: UAV buffer must not be candidate");

    /* UAV(optimal_uav) -> global memory barrier only */
    mock_reset_events();
    memset(&b, 0, sizeof(b));
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    b.UAV.pResource = (ID3D12Resource *)&optimal_uav.ID3D12Resource_iface;
    ID3D12GraphicsCommandList10_ResourceBarrier(&list->ID3D12GraphicsCommandList_iface, 1, &b);

    CHECK(g_mock.barrier_count == 1 &&
            g_mock.barriers[0].memory_barrier_count == 1 &&
            g_mock.barriers[0].image_barrier_count == 0,
            "Case 3: UAV(optimal_uav) must emit global VkMemoryBarrier2 only (mem=%u img=%u)",
            g_mock.barriers[0].memory_barrier_count, g_mock.barriers[0].image_barrier_count);
    CHECK(list->uav_primary_events_count == 0,
            "Case 3: UAV(optimal_uav) must record 0 uav_primary_events");

    /* UAV(NULL) -> global memory barrier only */
    mock_reset_events();
    b.UAV.pResource = NULL;
    ID3D12GraphicsCommandList10_ResourceBarrier(&list->ID3D12GraphicsCommandList_iface, 1, &b);

    CHECK(g_mock.barrier_count == 1 &&
            g_mock.barriers[0].memory_barrier_count == 1 &&
            g_mock.barriers[0].image_barrier_count == 0,
            "Case 3: UAV(NULL) must emit global VkMemoryBarrier2 only (mem=%u img=%u)",
            g_mock.barriers[0].memory_barrier_count, g_mock.barriers[0].image_barrier_count);
    CHECK(list->uav_primary_events_count == 0,
            "Case 3: UAV(NULL) must record 0 uav_primary_events");

    cleanup_stack_texture(&non_uav_primary);
    cleanup_stack_texture(&optimal_uav);
    ID3D12GraphicsCommandList10_Release(&list->ID3D12GraphicsCommandList_iface);
    ID3D12CommandAllocator_Release(&alloc->ID3D12CommandAllocator_iface);
    destroy_mock_device(device);
}

/* Case 4: Cross-submit (Case c) + front-buffer deadlock guard + closed CL re-execution. */
static void test_cross_submit_and_deadlock_guard(void)
{
    struct d3d12_device *device = create_mock_device(true);
    struct d3d12_command_queue *queue = create_mock_queue(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
    VkSemaphore pool_timeline = g_mock.last_timeline_semaphore;
    struct d3d12_command_allocator *a1 = NULL, *a2 = NULL, *a3 = NULL, *a4 = NULL, *a_empty = NULL;
    struct d3d12_command_list *cl1, *cl2, *cl3, *cl4, *cl_empty;
    struct d3d12_pipeline_state compute_pso;
    struct vkd3d_format fmt;
    struct d3d12_resource b0, b1;
    D3D12_RESOURCE_BARRIER b;
    ID3D12CommandList *exec_list;
    const struct barrier_record *uav_bar;
    VkCommandBuffer cl2_vk_cmd;
    bool signaled_pool_timeline;
    uint32_t s;

    init_mock_rgba8_format(&fmt);
    init_mock_compute_pso(&compute_pso, (VkPipeline)(uintptr_t)0x9001u);

    /* B0 = backbuffer entering UAV, B1 = on-screen front buffer untouched in PRESENT. */
    init_mock_texture(&b0, device, (VkImage)(uintptr_t)0x4301u, &fmt,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            VKD3D_RESOURCE_LINEAR_IMAGE | VKD3D_RESOURCE_GENERAL_LAYOUT, D3D12_HEAP_FLAG_NONE);
    init_mock_texture(&b1, device, (VkImage)(uintptr_t)0x4302u, &fmt,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            VKD3D_RESOURCE_LINEAR_IMAGE | VKD3D_RESOURCE_GENERAL_LAYOUT, D3D12_HEAP_FLAG_NONE);

    /* Submit 1: B0: PRESENT -> UAV (B1 untouched). */
    cl1 = create_mock_list(device, D3D12_COMMAND_LIST_TYPE_DIRECT, &a1);
    memset(&b, 0, sizeof(b));
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = (ID3D12Resource *)&b0.ID3D12Resource_iface;
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    b.Transition.StateBefore = D3D12_RESOURCE_STATE_PRESENT;
    b.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    ID3D12GraphicsCommandList10_ResourceBarrier(&cl1->ID3D12GraphicsCommandList_iface, 1, &b);
    CHECK(SUCCEEDED(ID3D12GraphicsCommandList10_Close(&cl1->ID3D12GraphicsCommandList_iface)), "CL1 Close");

    mock_reset_events();
    exec_list = (ID3D12CommandList *)&cl1->ID3D12GraphicsCommandList_iface;
    ID3D12CommandQueue_ExecuteCommandLists(&queue->ID3D12CommandQueue_iface, 1, &exec_list);

    CHECK(g_mock.submit_count == 1 && g_mock.submits[0].submit_count == 1 &&
            g_mock.submits[0].cmd_counts[0] == 1,
            "Case 4 Submit 1: expected 1 submit with 1 CB, got calls=%u subs=%u cmds=%u",
            g_mock.submit_count, g_mock.submits[0].submit_count, g_mock.submits[0].cmd_counts[0]);
    CHECK(vkd3d_atomic_uint32_load_explicit(&device->uav_primary_tracker.active_count,
            vkd3d_memory_order_acquire) == 1,
            "Case 4 Submit 1: tracker active_count must be 1 (B0 only)");

    /* Submit 2: Dispatch only (no barrier) -> ONE VkSubmitInfo2 with [uav_primary_cmd, CL2] carrying B0 ONLY! */
    cl2 = create_mock_list(device, D3D12_COMMAND_LIST_TYPE_DIRECT, &a2);
    record_dispatch(cl2, &compute_pso);
    CHECK(SUCCEEDED(ID3D12GraphicsCommandList10_Close(&cl2->ID3D12GraphicsCommandList_iface)), "CL2 Close");
    cl2_vk_cmd = cl2->cmd.iterations[0].vk_command_buffer;

    mock_reset_events();
    exec_list = (ID3D12CommandList *)&cl2->ID3D12GraphicsCommandList_iface;
    ID3D12CommandQueue_ExecuteCommandLists(&queue->ID3D12CommandQueue_iface, 1, &exec_list);

    CHECK(g_mock.submit_count == 1 && g_mock.submits[0].submit_count == 1 &&
            g_mock.submits[0].cmd_counts[0] == 2,
            "Case 4 Submit 2: expected ONE VkSubmitInfo2 with [uav_primary_cmd, CL2], got calls=%u subs=%u cmds=%u",
            g_mock.submit_count, g_mock.submits[0].submit_count, g_mock.submits[0].cmd_counts[0]);
    CHECK(g_mock.submits[0].cmds[0][0] != cl2_vk_cmd && g_mock.submits[0].cmds[0][1] == cl2_vk_cmd,
            "Case 4 Submit 2: uav_primary_cmd must be prepended before CL2");

    uav_bar = find_barrier_for_cmd(g_mock.submits[0].cmds[0][0]);
    CHECK(uav_bar != NULL && uav_bar->image_barrier_count == 1 && uav_bar->memory_barrier_count == 0,
            "Case 4 Submit 2: uav_primary_cmd must record 1 image barrier (found=%d img=%u mem=%u)",
            uav_bar != NULL, uav_bar ? uav_bar->image_barrier_count : 0,
            uav_bar ? uav_bar->memory_barrier_count : 0);
    if (uav_bar && uav_bar->image_barrier_count == 1)
    {
        const VkImageMemoryBarrier2 *ib = &uav_bar->img_barriers[0];
        CHECK(ib->image == b0.res.vk_image && ib->image != b1.res.vk_image,
                "Case 4 Submit 2: barrier must target B0 ONLY (never front buffer B1)");
        CHECK(ib->oldLayout == VK_IMAGE_LAYOUT_GENERAL && ib->newLayout == VK_IMAGE_LAYOUT_GENERAL,
                "Case 4 Submit 2: barrier layout must be GENERAL -> GENERAL");
        CHECK(ib->srcStageMask == VK_PIPELINE_STAGE_2_NONE && ib->srcAccessMask == VK_ACCESS_2_NONE,
                "Case 4 Submit 2: src masks must be NONE/NONE (zero GPU stall)");
        CHECK(ib->dstStageMask == VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT &&
                ib->dstAccessMask == VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                "Case 4 Submit 2: dst masks must be COMPUTE_SHADER_BIT / SHADER_STORAGE_WRITE_BIT");
    }

    signaled_pool_timeline = false;
    for (s = 0; s < g_mock.submits[0].signal_sem_counts[0]; s++)
    {
        if (pool_timeline != VK_NULL_HANDLE &&
                g_mock.submits[0].signal_sems[0][s] == pool_timeline &&
                g_mock.submits[0].signal_vals[0][s] > 0)
            signaled_pool_timeline = true;
    }
    CHECK(signaled_pool_timeline,
            "Case 4 Submit 2: VkSubmitInfo2 must signal transition_pool->timeline for uav_primary_cmd");

    /* Re-execute closed CL2 a second time without Reset: must still prepend uav_primary_cmd! */
    mock_reset_events();
    ID3D12CommandQueue_ExecuteCommandLists(&queue->ID3D12CommandQueue_iface, 1, &exec_list);
    CHECK(g_mock.submit_count == 1 && g_mock.submits[0].submit_count == 1 &&
            g_mock.submits[0].cmd_counts[0] == 2 && g_mock.submits[0].cmds[0][1] == cl2_vk_cmd,
            "Case 4 Submit 2b (re-exec): closed CL2 replay must still prepend uav_primary_cmd");

    /* Non-shader CL while B0 is active: must NOT emit uav_primary_cmd. */
    cl_empty = create_mock_list(device, D3D12_COMMAND_LIST_TYPE_DIRECT, &a_empty);
    CHECK(SUCCEEDED(ID3D12GraphicsCommandList10_Close(&cl_empty->ID3D12GraphicsCommandList_iface)), "CL_empty Close");
    mock_reset_events();
    exec_list = (ID3D12CommandList *)&cl_empty->ID3D12GraphicsCommandList_iface;
    ID3D12CommandQueue_ExecuteCommandLists(&queue->ID3D12CommandQueue_iface, 1, &exec_list);
    CHECK(g_mock.submit_count == 1 && g_mock.submits[0].cmd_counts[0] == 1,
            "Case 4 Submit 2c: CL without shader work must not emit uav_primary_cmd");

    /* Submit 3: B0: UAV -> PRESENT removes B0 from tracker. */
    cl3 = create_mock_list(device, D3D12_COMMAND_LIST_TYPE_DIRECT, &a3);
    b.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    b.Transition.StateAfter = D3D12_RESOURCE_STATE_PRESENT;
    ID3D12GraphicsCommandList10_ResourceBarrier(&cl3->ID3D12GraphicsCommandList_iface, 1, &b);
    CHECK(SUCCEEDED(ID3D12GraphicsCommandList10_Close(&cl3->ID3D12GraphicsCommandList_iface)), "CL3 Close");

    mock_reset_events();
    exec_list = (ID3D12CommandList *)&cl3->ID3D12GraphicsCommandList_iface;
    ID3D12CommandQueue_ExecuteCommandLists(&queue->ID3D12CommandQueue_iface, 1, &exec_list);

    CHECK(g_mock.submit_count == 1 && g_mock.submits[0].cmd_counts[0] == 1,
            "Case 4 Submit 3: UAV -> PRESENT must not prepend uav_primary_cmd");
    CHECK(vkd3d_atomic_uint32_load_explicit(&device->uav_primary_tracker.active_count,
            vkd3d_memory_order_acquire) == 0,
            "Case 4 Submit 3: tracker active_count must drop to 0 after UAV -> PRESENT");

    /* Submit 4: Dispatch (SRV read on B0) -> uav_primary_cmd == VK_NULL_HANDLE (deadlock guard!). */
    cl4 = create_mock_list(device, D3D12_COMMAND_LIST_TYPE_DIRECT, &a4);
    record_dispatch(cl4, &compute_pso);
    CHECK(SUCCEEDED(ID3D12GraphicsCommandList10_Close(&cl4->ID3D12GraphicsCommandList_iface)), "CL4 Close");

    mock_reset_events();
    exec_list = (ID3D12CommandList *)&cl4->ID3D12GraphicsCommandList_iface;
    ID3D12CommandQueue_ExecuteCommandLists(&queue->ID3D12CommandQueue_iface, 1, &exec_list);

    CHECK(g_mock.submit_count == 1 && g_mock.submits[0].submit_count == 1 &&
            g_mock.submits[0].cmd_counts[0] == 1 &&
            g_mock.submits[0].cmds[0][0] == cl4->cmd.iterations[0].vk_command_buffer,
            "Case 4 Submit 4 (deadlock guard): Dispatch after UAV -> PRESENT must NOT emit uav_primary_cmd");

    ID3D12CommandQueue_Release(&queue->ID3D12CommandQueue_iface);
    cleanup_stack_texture(&b1);
    cleanup_stack_texture(&b0);
    ID3D12GraphicsCommandList10_Release(&cl1->ID3D12GraphicsCommandList_iface);
    ID3D12GraphicsCommandList10_Release(&cl2->ID3D12GraphicsCommandList_iface);
    ID3D12GraphicsCommandList10_Release(&cl3->ID3D12GraphicsCommandList_iface);
    ID3D12GraphicsCommandList10_Release(&cl4->ID3D12GraphicsCommandList_iface);
    ID3D12GraphicsCommandList10_Release(&cl_empty->ID3D12GraphicsCommandList_iface);
    ID3D12CommandAllocator_Release(&a1->ID3D12CommandAllocator_iface);
    ID3D12CommandAllocator_Release(&a2->ID3D12CommandAllocator_iface);
    ID3D12CommandAllocator_Release(&a3->ID3D12CommandAllocator_iface);
    ID3D12CommandAllocator_Release(&a4->ID3D12CommandAllocator_iface);
    ID3D12CommandAllocator_Release(&a_empty->ID3D12CommandAllocator_iface);
    destroy_mock_device(device);
}

/* Case 5: Destruction safety (normal + EXTERNAL + threaded-queue early release). */
static void test_destruction_and_threaded_lifetime(void)
{
    struct vkd3d_format fmt;
    struct d3d12_pipeline_state compute_pso;
    D3D12_RESOURCE_BARRIER b;

    init_mock_rgba8_format(&fmt);
    init_mock_compute_pso(&compute_pso, (VkPipeline)(uintptr_t)0x9002u);

    /* 5a: Inline mode - destroy normal candidate + VKD3D_RESOURCE_EXTERNAL candidate. */
    {
        struct d3d12_device *device = create_mock_device(true);
        struct d3d12_command_queue *queue = create_mock_queue(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        struct d3d12_command_allocator *a1 = NULL, *a2 = NULL, *a3 = NULL;
        struct d3d12_command_list *cl1, *cl2, *cl3;
        struct d3d12_resource *b0 = vkd3d_calloc(1, sizeof(*b0));
        struct d3d12_resource b_ext;
        ID3D12CommandList *exec_list;

        init_mock_texture(b0, device, (VkImage)(uintptr_t)0x4401u, &fmt,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                VKD3D_RESOURCE_LINEAR_IMAGE, D3D12_HEAP_FLAG_NONE);
        init_mock_texture(&b_ext, device, (VkImage)(uintptr_t)0x4402u, &fmt,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                VKD3D_RESOURCE_EXTERNAL, D3D12_HEAP_FLAG_NONE);

        cl1 = create_mock_list(device, D3D12_COMMAND_LIST_TYPE_DIRECT, &a1);
        memset(&b, 0, sizeof(b));
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition.pResource = (ID3D12Resource *)&b0->ID3D12Resource_iface;
        b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        b.Transition.StateBefore = D3D12_RESOURCE_STATE_PRESENT;
        b.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        ID3D12GraphicsCommandList10_ResourceBarrier(&cl1->ID3D12GraphicsCommandList_iface, 1, &b);
        CHECK(SUCCEEDED(ID3D12GraphicsCommandList10_Close(&cl1->ID3D12GraphicsCommandList_iface)), "5a CL1 Close");

        exec_list = (ID3D12CommandList *)&cl1->ID3D12GraphicsCommandList_iface;
        ID3D12CommandQueue_ExecuteCommandLists(&queue->ID3D12CommandQueue_iface, 1, &exec_list);
        CHECK(vkd3d_atomic_uint32_load_explicit(&device->uav_primary_tracker.active_count,
                vkd3d_memory_order_acquire) == 1,
                "Case 5a: B0 must be tracked before destroy");

        /* Destroy B0 via real d3d12_resource_decref -> d3d12_resource_destroy. */
        mock_reset_events();
        d3d12_resource_decref(b0);
        CHECK(g_mock.destroy_image_calls == 1 && g_mock.last_destroyed_image == (VkImage)(uintptr_t)0x4401u,
                "Case 5a: d3d12_resource_decref must invoke d3d12_resource_destroy -> vkDestroyImage");
        CHECK(g_mock.active_count_at_destroy_image == 0,
                "Case 5a: B0 must be removed from tracker BEFORE vkDestroyImage (got %u)",
                g_mock.active_count_at_destroy_image);
        CHECK(vkd3d_atomic_uint32_load_explicit(&device->uav_primary_tracker.active_count,
                vkd3d_memory_order_acquire) == 0,
                "Case 5a: active_count must be 0 after B0 destroy");

        /* Dispatch after destroy must NOT emit any stale VkImage barrier. */
        cl2 = create_mock_list(device, D3D12_COMMAND_LIST_TYPE_DIRECT, &a2);
        record_dispatch(cl2, &compute_pso);
        CHECK(SUCCEEDED(ID3D12GraphicsCommandList10_Close(&cl2->ID3D12GraphicsCommandList_iface)), "5a CL2 Close");
        mock_reset_events();
        exec_list = (ID3D12CommandList *)&cl2->ID3D12GraphicsCommandList_iface;
        ID3D12CommandQueue_ExecuteCommandLists(&queue->ID3D12CommandQueue_iface, 1, &exec_list);
        CHECK(g_mock.submit_count == 1 && g_mock.submits[0].cmd_counts[0] == 1,
                "Case 5a: Dispatch after B0 destroy must not emit stale uav_primary_cmd");

        /* VKD3D_RESOURCE_EXTERNAL must also be removed before d3d12_resource_destroy returns early. */
        cl3 = create_mock_list(device, D3D12_COMMAND_LIST_TYPE_DIRECT, &a3);
        b.Transition.pResource = (ID3D12Resource *)&b_ext.ID3D12Resource_iface;
        ID3D12GraphicsCommandList10_ResourceBarrier(&cl3->ID3D12GraphicsCommandList_iface, 1, &b);
        CHECK(SUCCEEDED(ID3D12GraphicsCommandList10_Close(&cl3->ID3D12GraphicsCommandList_iface)), "5a CL3 Close");
        exec_list = (ID3D12CommandList *)&cl3->ID3D12GraphicsCommandList_iface;
        ID3D12CommandQueue_ExecuteCommandLists(&queue->ID3D12CommandQueue_iface, 1, &exec_list);
        CHECK(vkd3d_atomic_uint32_load_explicit(&device->uav_primary_tracker.active_count,
                vkd3d_memory_order_acquire) == 1,
                "Case 5a: EXTERNAL primary must be tracked");

        d3d12_resource_decref(&b_ext);
        CHECK(vkd3d_atomic_uint32_load_explicit(&device->uav_primary_tracker.active_count,
                vkd3d_memory_order_acquire) == 0,
                "Case 5a: EXTERNAL primary destroy must remove tracker entry before early return");
        vkd3d_private_store_destroy(&b_ext.private_store);

        ID3D12CommandQueue_Release(&queue->ID3D12CommandQueue_iface);
        ID3D12GraphicsCommandList10_Release(&cl1->ID3D12GraphicsCommandList_iface);
        ID3D12GraphicsCommandList10_Release(&cl2->ID3D12GraphicsCommandList_iface);
        ID3D12GraphicsCommandList10_Release(&cl3->ID3D12GraphicsCommandList_iface);
        ID3D12CommandAllocator_Release(&a1->ID3D12CommandAllocator_iface);
        ID3D12CommandAllocator_Release(&a2->ID3D12CommandAllocator_iface);
        ID3D12CommandAllocator_Release(&a3->ID3D12CommandAllocator_iface);
        destroy_mock_device(device);
    }

    /* 5b: Threaded-queue lifetime safety - app drops its ref immediately after ExecuteCommandLists
     * before submission thread runs; sub.execute ref keeps B_thr alive through process_execute
     * and destroys + unregisters it cleanly on completion. */
    {
        struct d3d12_device *device = create_mock_device(false);
        struct d3d12_command_queue *queue = create_mock_queue(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
        struct d3d12_command_allocator *a1 = NULL;
        struct d3d12_command_list *cl1;
        struct d3d12_resource *b_thr = vkd3d_calloc(1, sizeof(*b_thr));
        ID3D12CommandList *exec_list;

        init_mock_texture(b_thr, device, (VkImage)(uintptr_t)0x4403u, &fmt,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                VKD3D_RESOURCE_LINEAR_IMAGE, D3D12_HEAP_FLAG_NONE);

        cl1 = create_mock_list(device, D3D12_COMMAND_LIST_TYPE_DIRECT, &a1);
        memset(&b, 0, sizeof(b));
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition.pResource = (ID3D12Resource *)&b_thr->ID3D12Resource_iface;
        b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        b.Transition.StateBefore = D3D12_RESOURCE_STATE_PRESENT;
        b.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        ID3D12GraphicsCommandList10_ResourceBarrier(&cl1->ID3D12GraphicsCommandList_iface, 1, &b);
        CHECK(SUCCEEDED(ID3D12GraphicsCommandList10_Close(&cl1->ID3D12GraphicsCommandList_iface)), "5b CL1 Close");

        mock_reset_events();
        exec_list = (ID3D12CommandList *)&cl1->ID3D12GraphicsCommandList_iface;
        ID3D12CommandQueue_ExecuteCommandLists(&queue->ID3D12CommandQueue_iface, 1, &exec_list);

        /* Drop app internal ref right away while threaded queue may still be processing. */
        d3d12_resource_decref(b_thr);

        /* Releasing queue submits STOP and joins the submission thread, draining CL1 completely. */
        ID3D12CommandQueue_Release(&queue->ID3D12CommandQueue_iface);

        CHECK(g_mock.submit_count >= 1 && g_mock.submits[0].submit_count == 1 &&
                g_mock.submits[0].cmd_counts[0] == 1,
                "Case 5b: threaded queue must have submitted CL1 (submits=%u)", g_mock.submit_count);
        CHECK(g_mock.destroy_image_calls == 1 && g_mock.last_destroyed_image == (VkImage)(uintptr_t)0x4403u,
                "Case 5b: threaded queue early release must destroy B_thr cleanly (calls=%u)",
                g_mock.destroy_image_calls);
        CHECK(vkd3d_atomic_uint32_load_explicit(&device->uav_primary_tracker.active_count,
                vkd3d_memory_order_acquire) == 0,
                "Case 5b: threaded queue early release must leave active_count == 0 (no zombie entry)");

        ID3D12GraphicsCommandList10_Release(&cl1->ID3D12GraphicsCommandList_iface);
        ID3D12CommandAllocator_Release(&a1->ID3D12CommandAllocator_iface);
        destroy_mock_device(device);
    }
}

/* Case 6: Cross-queue (Direct -> Compute) and Copy-queue guard. */
static void test_cross_queue_and_copy_guard(void)
{
    struct d3d12_device *device = create_mock_device(true);
    struct d3d12_command_queue *direct_q = create_mock_queue(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
    struct d3d12_command_queue *compute_q = create_mock_queue(device, D3D12_COMMAND_LIST_TYPE_COMPUTE);
    struct d3d12_command_queue *copy_q = create_mock_queue(device, D3D12_COMMAND_LIST_TYPE_COPY);
    struct d3d12_command_allocator *a_dir = NULL, *a_comp = NULL, *a_copy = NULL, *a_out = NULL;
    struct d3d12_command_list *cl_dir, *cl_comp, *cl_copy, *cl_out;
    struct d3d12_pipeline_state compute_pso;
    struct vkd3d_format fmt;
    struct d3d12_resource b0;
    D3D12_RESOURCE_BARRIER b;
    ID3D12CommandList *exec_list;
    const struct barrier_record *uav_bar;

    init_mock_rgba8_format(&fmt);
    init_mock_compute_pso(&compute_pso, (VkPipeline)(uintptr_t)0x9003u);
    init_mock_texture(&b0, device, (VkImage)(uintptr_t)0x4501u, &fmt,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            VKD3D_RESOURCE_LINEAR_IMAGE | VKD3D_RESOURCE_GENERAL_LAYOUT, D3D12_HEAP_FLAG_NONE);

    /* Direct queue transitions B0 into UAV. */
    cl_dir = create_mock_list(device, D3D12_COMMAND_LIST_TYPE_DIRECT, &a_dir);
    memset(&b, 0, sizeof(b));
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = (ID3D12Resource *)&b0.ID3D12Resource_iface;
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    b.Transition.StateBefore = D3D12_RESOURCE_STATE_PRESENT;
    b.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    ID3D12GraphicsCommandList10_ResourceBarrier(&cl_dir->ID3D12GraphicsCommandList_iface, 1, &b);
    CHECK(SUCCEEDED(ID3D12GraphicsCommandList10_Close(&cl_dir->ID3D12GraphicsCommandList_iface)), "Case 6 dir Close");
    exec_list = (ID3D12CommandList *)&cl_dir->ID3D12GraphicsCommandList_iface;
    ID3D12CommandQueue_ExecuteCommandLists(&direct_q->ID3D12CommandQueue_iface, 1, &exec_list);

    /* Compute queue Dispatch must prepend uav_primary_cmd for B0 on Compute queue. */
    cl_comp = create_mock_list(device, D3D12_COMMAND_LIST_TYPE_COMPUTE, &a_comp);
    record_dispatch(cl_comp, &compute_pso);
    CHECK(SUCCEEDED(ID3D12GraphicsCommandList10_Close(&cl_comp->ID3D12GraphicsCommandList_iface)), "Case 6 comp Close");

    mock_reset_events();
    exec_list = (ID3D12CommandList *)&cl_comp->ID3D12GraphicsCommandList_iface;
    ID3D12CommandQueue_ExecuteCommandLists(&compute_q->ID3D12CommandQueue_iface, 1, &exec_list);

    CHECK(g_mock.submit_count == 1 && g_mock.submits[0].queue == g_compute_vk_queue.vk_queue &&
            g_mock.submits[0].submit_count == 1 && g_mock.submits[0].cmd_counts[0] == 2,
            "Case 6: Compute queue Dispatch must emit ONE VkSubmitInfo2 with [uav_primary_cmd, CL_comp] (cmds=%u)",
            g_mock.submits[0].cmd_counts[0]);
    uav_bar = find_barrier_for_cmd(g_mock.submits[0].cmds[0][0]);
    CHECK(uav_bar != NULL && uav_bar->image_barrier_count == 1 &&
            uav_bar->img_barriers[0].image == b0.res.vk_image &&
            uav_bar->img_barriers[0].dstStageMask == VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT &&
            uav_bar->img_barriers[0].dstAccessMask == VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            "Case 6: Compute uav_primary_cmd must carry B0 COMPUTE_SHADER_BIT / SHADER_STORAGE_WRITE_BIT");

    /* Copy queue guard: even if has_shader_work were forcibly set, Copy queue NEVER emits uav_primary_cmd! */
    cl_copy = create_mock_list(device, D3D12_COMMAND_LIST_TYPE_COPY, &a_copy);
    cl_copy->has_shader_work = true;
    CHECK(SUCCEEDED(ID3D12GraphicsCommandList10_Close(&cl_copy->ID3D12GraphicsCommandList_iface)), "Case 6 copy Close");

    mock_reset_events();
    exec_list = (ID3D12CommandList *)&cl_copy->ID3D12GraphicsCommandList_iface;
    ID3D12CommandQueue_ExecuteCommandLists(&copy_q->ID3D12CommandQueue_iface, 1, &exec_list);

    CHECK(g_mock.submit_count == 1 && g_mock.submits[0].queue == g_copy_vk_queue.vk_queue &&
            g_mock.submits[0].cmd_counts[0] == 1 && g_mock.barrier_count == 0,
            "Case 6: Copy queue must NEVER emit uav_primary_cmd (cmds=%u barriers=%u)",
            g_mock.submits[0].cmd_counts[0], g_mock.barrier_count);

    /* Direct queue transitions B0 out of UAV -> Compute queue Dispatch no longer emits uav_primary_cmd. */
    cl_out = create_mock_list(device, D3D12_COMMAND_LIST_TYPE_DIRECT, &a_out);
    b.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    b.Transition.StateAfter = D3D12_RESOURCE_STATE_PRESENT;
    ID3D12GraphicsCommandList10_ResourceBarrier(&cl_out->ID3D12GraphicsCommandList_iface, 1, &b);
    CHECK(SUCCEEDED(ID3D12GraphicsCommandList10_Close(&cl_out->ID3D12GraphicsCommandList_iface)), "Case 6 out Close");
    exec_list = (ID3D12CommandList *)&cl_out->ID3D12GraphicsCommandList_iface;
    ID3D12CommandQueue_ExecuteCommandLists(&direct_q->ID3D12CommandQueue_iface, 1, &exec_list);

    mock_reset_events();
    exec_list = (ID3D12CommandList *)&cl_comp->ID3D12GraphicsCommandList_iface;
    ID3D12CommandQueue_ExecuteCommandLists(&compute_q->ID3D12CommandQueue_iface, 1, &exec_list);
    CHECK(g_mock.submit_count == 1 && g_mock.submits[0].cmd_counts[0] == 1,
            "Case 6: Compute Dispatch after Direct UAV -> PRESENT must not emit uav_primary_cmd");

    ID3D12CommandQueue_Release(&copy_q->ID3D12CommandQueue_iface);
    ID3D12CommandQueue_Release(&compute_q->ID3D12CommandQueue_iface);
    ID3D12CommandQueue_Release(&direct_q->ID3D12CommandQueue_iface);
    cleanup_stack_texture(&b0);
    ID3D12GraphicsCommandList10_Release(&cl_dir->ID3D12GraphicsCommandList_iface);
    ID3D12GraphicsCommandList10_Release(&cl_comp->ID3D12GraphicsCommandList_iface);
    ID3D12GraphicsCommandList10_Release(&cl_copy->ID3D12GraphicsCommandList_iface);
    ID3D12GraphicsCommandList10_Release(&cl_out->ID3D12GraphicsCommandList_iface);
    ID3D12CommandAllocator_Release(&a_dir->ID3D12CommandAllocator_iface);
    ID3D12CommandAllocator_Release(&a_comp->ID3D12CommandAllocator_iface);
    ID3D12CommandAllocator_Release(&a_copy->ID3D12CommandAllocator_iface);
    ID3D12CommandAllocator_Release(&a_out->ID3D12CommandAllocator_iface);
    destroy_mock_device(device);
}

/* Case 7 (H1): Multi-CL ExecuteCommandLists([CL_dispatch, CL_barrier_out]) with legacy UAV -> PSR
 * and Enhanced UAV -> PRESENT (AccessAfter = NO_ACCESS) must still prepend uav_primary_cmd. */
static void test_multi_cl_dispatch_and_exit_barrier(void)
{
    struct d3d12_device *device = create_mock_device(true);
    struct d3d12_command_queue *queue = create_mock_queue(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
    struct d3d12_command_allocator *a_in = NULL, *a_disp = NULL, *a_leg_out = NULL, *a_enh_out = NULL;
    struct d3d12_command_list *cl_in, *cl_disp, *cl_leg_out, *cl_enh_out;
    struct d3d12_pipeline_state compute_pso;
    struct vkd3d_format fmt;
    struct d3d12_resource b0;
    D3D12_RESOURCE_BARRIER b;
    D3D12_TEXTURE_BARRIER tex_b;
    D3D12_BARRIER_GROUP group;
    ID3D12CommandList *exec_one;
    ID3D12CommandList *exec_pair[2];
    const struct barrier_record *uav_bar;

    init_mock_rgba8_format(&fmt);
    init_mock_compute_pso(&compute_pso, (VkPipeline)(uintptr_t)0x9007u);
    init_mock_texture(&b0, device, (VkImage)(uintptr_t)0x4701u, &fmt,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            VKD3D_RESOURCE_LINEAR_IMAGE | VKD3D_RESOURCE_GENERAL_LAYOUT, D3D12_HEAP_FLAG_NONE);

    cl_in = create_mock_list(device, D3D12_COMMAND_LIST_TYPE_DIRECT, &a_in);
    memset(&b, 0, sizeof(b));
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = (ID3D12Resource *)&b0.ID3D12Resource_iface;
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    b.Transition.StateBefore = D3D12_RESOURCE_STATE_PRESENT;
    b.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    ID3D12GraphicsCommandList10_ResourceBarrier(&cl_in->ID3D12GraphicsCommandList_iface, 1, &b);
    CHECK(SUCCEEDED(ID3D12GraphicsCommandList10_Close(&cl_in->ID3D12GraphicsCommandList_iface)), "Case 7 cl_in Close");

    cl_disp = create_mock_list(device, D3D12_COMMAND_LIST_TYPE_DIRECT, &a_disp);
    record_dispatch(cl_disp, &compute_pso);
    CHECK(SUCCEEDED(ID3D12GraphicsCommandList10_Close(&cl_disp->ID3D12GraphicsCommandList_iface)), "Case 7 cl_disp Close");

    /* 7a: Legacy exiting transition UAV -> PIXEL_SHADER_RESOURCE */
    cl_leg_out = create_mock_list(device, D3D12_COMMAND_LIST_TYPE_DIRECT, &a_leg_out);
    b.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    b.Transition.StateAfter = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
    ID3D12GraphicsCommandList10_ResourceBarrier(&cl_leg_out->ID3D12GraphicsCommandList_iface, 1, &b);
    CHECK(SUCCEEDED(ID3D12GraphicsCommandList10_Close(&cl_leg_out->ID3D12GraphicsCommandList_iface)), "Case 7 cl_leg_out Close");

    exec_one = (ID3D12CommandList *)&cl_in->ID3D12GraphicsCommandList_iface;
    ID3D12CommandQueue_ExecuteCommandLists(&queue->ID3D12CommandQueue_iface, 1, &exec_one);
    CHECK(vkd3d_atomic_uint32_load_explicit(&device->uav_primary_tracker.active_count,
            vkd3d_memory_order_acquire) == 1, "Case 7a: B0 active");

    mock_reset_events();
    exec_pair[0] = (ID3D12CommandList *)&cl_disp->ID3D12GraphicsCommandList_iface;
    exec_pair[1] = (ID3D12CommandList *)&cl_leg_out->ID3D12GraphicsCommandList_iface;
    ID3D12CommandQueue_ExecuteCommandLists(&queue->ID3D12CommandQueue_iface, 2, exec_pair);

    CHECK(g_mock.submit_count == 1 && g_mock.submits[0].submit_count == 1 &&
            g_mock.submits[0].cmd_counts[0] == 3,
            "Case 7a (H1): [CL_dispatch, CL_uav_to_psr] must submit ONE VkSubmitInfo2 with [uav_primary_cmd, CL_disp, CL_out] (cmds=%u)",
            g_mock.submits[0].cmd_counts[0]);
    uav_bar = find_barrier_for_cmd(g_mock.submits[0].cmds[0][0]);
    CHECK(uav_bar != NULL && uav_bar->image_barrier_count == 1 &&
            uav_bar->img_barriers[0].image == b0.res.vk_image &&
            uav_bar->img_barriers[0].dstAccessMask == VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            "Case 7a (H1): prepended uav_primary_cmd must carry B0 SHADER_STORAGE_WRITE_BIT");
    CHECK(vkd3d_atomic_uint32_load_explicit(&device->uav_primary_tracker.active_count,
            vkd3d_memory_order_acquire) == 0,
            "Case 7a (H1): B0 must be removed from tracker after submit");

    /* 7b: Enhanced exiting transition UNORDERED_ACCESS -> PRESENT (AccessAfter = NO_ACCESS) */
    cl_enh_out = create_mock_list(device, D3D12_COMMAND_LIST_TYPE_DIRECT, &a_enh_out);
    memset(&tex_b, 0, sizeof(tex_b));
    tex_b.SyncBefore = D3D12_BARRIER_SYNC_COMPUTE_SHADING;
    tex_b.SyncAfter = D3D12_BARRIER_SYNC_NONE;
    tex_b.AccessBefore = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS;
    tex_b.AccessAfter = D3D12_BARRIER_ACCESS_NO_ACCESS;
    tex_b.LayoutBefore = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS;
    tex_b.LayoutAfter = D3D12_BARRIER_LAYOUT_PRESENT;
    tex_b.pResource = (ID3D12Resource *)&b0.ID3D12Resource_iface;
    tex_b.Subresources.IndexOrFirstMipLevel = 0xffffffffu;
    memset(&group, 0, sizeof(group));
    group.Type = D3D12_BARRIER_TYPE_TEXTURE;
    group.NumBarriers = 1;
    group.pTextureBarriers = &tex_b;
    ID3D12GraphicsCommandList10_Barrier(&cl_enh_out->ID3D12GraphicsCommandList_iface, 1, &group);
    CHECK(SUCCEEDED(ID3D12GraphicsCommandList10_Close(&cl_enh_out->ID3D12GraphicsCommandList_iface)), "Case 7 cl_enh_out Close");

    ID3D12CommandQueue_ExecuteCommandLists(&queue->ID3D12CommandQueue_iface, 1, &exec_one);
    mock_reset_events();
    exec_pair[1] = (ID3D12CommandList *)&cl_enh_out->ID3D12GraphicsCommandList_iface;
    ID3D12CommandQueue_ExecuteCommandLists(&queue->ID3D12CommandQueue_iface, 2, exec_pair);

    CHECK(g_mock.submit_count == 1 && g_mock.submits[0].submit_count == 1 &&
            g_mock.submits[0].cmd_counts[0] == 3,
            "Case 7b (H1): [CL_dispatch, Enhanced UAV->PRESENT] must submit [uav_primary_cmd, CL_disp, CL_out] (cmds=%u)",
            g_mock.submits[0].cmd_counts[0]);
    CHECK(vkd3d_atomic_uint32_load_explicit(&device->uav_primary_tracker.active_count,
            vkd3d_memory_order_acquire) == 0,
            "Case 7b (H1): B0 must be removed from tracker after Enhanced UAV->PRESENT");

    ID3D12CommandQueue_Release(&queue->ID3D12CommandQueue_iface);
    cleanup_stack_texture(&b0);
    ID3D12GraphicsCommandList10_Release(&cl_in->ID3D12GraphicsCommandList_iface);
    ID3D12GraphicsCommandList10_Release(&cl_disp->ID3D12GraphicsCommandList_iface);
    ID3D12GraphicsCommandList10_Release(&cl_leg_out->ID3D12GraphicsCommandList_iface);
    ID3D12GraphicsCommandList10_Release(&cl_enh_out->ID3D12GraphicsCommandList_iface);
    ID3D12CommandAllocator_Release(&a_in->ID3D12CommandAllocator_iface);
    ID3D12CommandAllocator_Release(&a_disp->ID3D12CommandAllocator_iface);
    ID3D12CommandAllocator_Release(&a_leg_out->ID3D12CommandAllocator_iface);
    ID3D12CommandAllocator_Release(&a_enh_out->ID3D12CommandAllocator_iface);
    destroy_mock_device(device);
}

/* Case 8 (C1): Enhanced TEXTURE barrier with LayoutAfter = COMMON (== PRESENT) and
 * AccessAfter = UNORDERED_ACCESS must NOT leave primary active in tracker. */
static void test_enhanced_common_layout_uav_access(void)
{
    struct d3d12_device *device = create_mock_device(true);
    struct d3d12_command_queue *queue = create_mock_queue(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
    struct d3d12_command_allocator *a1 = NULL, *a2 = NULL;
    struct d3d12_command_list *cl1, *cl2;
    struct d3d12_pipeline_state compute_pso;
    struct vkd3d_format fmt;
    struct d3d12_resource b0;
    D3D12_TEXTURE_BARRIER tex_b;
    D3D12_BARRIER_GROUP group;
    ID3D12CommandList *exec_list;

    init_mock_rgba8_format(&fmt);
    init_mock_compute_pso(&compute_pso, (VkPipeline)(uintptr_t)0x9008u);
    init_mock_texture(&b0, device, (VkImage)(uintptr_t)0x4801u, &fmt,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            VKD3D_RESOURCE_LINEAR_IMAGE | VKD3D_RESOURCE_GENERAL_LAYOUT, D3D12_HEAP_FLAG_NONE);

    cl1 = create_mock_list(device, D3D12_COMMAND_LIST_TYPE_DIRECT, &a1);
    memset(&tex_b, 0, sizeof(tex_b));
    tex_b.SyncBefore = D3D12_BARRIER_SYNC_COMPUTE_SHADING;
    tex_b.SyncAfter = D3D12_BARRIER_SYNC_COMPUTE_SHADING;
    tex_b.AccessBefore = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS;
    tex_b.AccessAfter = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS;
    tex_b.LayoutBefore = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS;
    tex_b.LayoutAfter = D3D12_BARRIER_LAYOUT_COMMON;
    tex_b.pResource = (ID3D12Resource *)&b0.ID3D12Resource_iface;
    tex_b.Subresources.IndexOrFirstMipLevel = 0xffffffffu;
    memset(&group, 0, sizeof(group));
    group.Type = D3D12_BARRIER_TYPE_TEXTURE;
    group.NumBarriers = 1;
    group.pTextureBarriers = &tex_b;
    ID3D12GraphicsCommandList10_Barrier(&cl1->ID3D12GraphicsCommandList_iface, 1, &group);
    CHECK(SUCCEEDED(ID3D12GraphicsCommandList10_Close(&cl1->ID3D12GraphicsCommandList_iface)), "Case 8 CL1 Close");

    exec_list = (ID3D12CommandList *)&cl1->ID3D12GraphicsCommandList_iface;
    ID3D12CommandQueue_ExecuteCommandLists(&queue->ID3D12CommandQueue_iface, 1, &exec_list);

    CHECK(vkd3d_atomic_uint32_load_explicit(&device->uav_primary_tracker.active_count,
            vkd3d_memory_order_acquire) == 0,
            "Case 8 (C1): LayoutAfter == COMMON (== PRESENT) must NOT keep B0 in tracker even with AccessAfter == UAV");

    cl2 = create_mock_list(device, D3D12_COMMAND_LIST_TYPE_DIRECT, &a2);
    record_dispatch(cl2, &compute_pso);
    CHECK(SUCCEEDED(ID3D12GraphicsCommandList10_Close(&cl2->ID3D12GraphicsCommandList_iface)), "Case 8 CL2 Close");

    mock_reset_events();
    exec_list = (ID3D12CommandList *)&cl2->ID3D12GraphicsCommandList_iface;
    ID3D12CommandQueue_ExecuteCommandLists(&queue->ID3D12CommandQueue_iface, 1, &exec_list);
    CHECK(g_mock.submit_count == 1 && g_mock.submits[0].cmd_counts[0] == 1,
            "Case 8 (C1): Dispatch after LayoutAfter == COMMON must NOT prepend uav_primary_cmd");

    ID3D12CommandQueue_Release(&queue->ID3D12CommandQueue_iface);
    cleanup_stack_texture(&b0);
    ID3D12GraphicsCommandList10_Release(&cl1->ID3D12GraphicsCommandList_iface);
    ID3D12GraphicsCommandList10_Release(&cl2->ID3D12GraphicsCommandList_iface);
    ID3D12CommandAllocator_Release(&a1->ID3D12CommandAllocator_iface);
    ID3D12CommandAllocator_Release(&a2->ID3D12CommandAllocator_iface);
    destroy_mock_device(device);
}

/* Case 9 (H2): Simultaneous transition_cmd + uav_primary_cmd + serializing_semaphore (3 signal sems),
 * plus pool->timeline_value rollback on failed vkQueueSubmit2. */
static void test_transition_plus_uav_primary_and_rollback(void)
{
    struct d3d12_device *device = create_mock_device(true);
    struct d3d12_command_queue *queue = create_mock_queue(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
    VkSemaphore pool_timeline = g_mock.last_timeline_semaphore;
    struct d3d12_command_allocator *a_in = NULL, *a_both = NULL, *a_disp = NULL;
    struct d3d12_command_list *cl_in, *cl_both, *cl_disp;
    struct d3d12_pipeline_state compute_pso;
    struct vkd3d_format fmt;
    struct d3d12_resource b0, fresh_tex;
    D3D12_RESOURCE_BARRIER b;
    ID3D12CommandList *exec_list;
    uint64_t val_transition = 0, val_uav = 0, val_failed = 0, val_recovered = 0;
    bool saw_wait_transition = false, saw_serializing = false;
    uint32_t s;

    init_mock_rgba8_format(&fmt);
    init_mock_compute_pso(&compute_pso, (VkPipeline)(uintptr_t)0x9009u);
    init_mock_texture(&b0, device, (VkImage)(uintptr_t)0x4901u, &fmt,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            VKD3D_RESOURCE_LINEAR_IMAGE | VKD3D_RESOURCE_GENERAL_LAYOUT, D3D12_HEAP_FLAG_NONE);
    init_mock_texture(&fresh_tex, device, (VkImage)(uintptr_t)0x4902u, &fmt,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            VKD3D_RESOURCE_COMMITTED, D3D12_HEAP_FLAG_NONE);
    fresh_tex.initial_layout_transition = 1;

    /* Activate B0 in UAV tracker. */
    cl_in = create_mock_list(device, D3D12_COMMAND_LIST_TYPE_DIRECT, &a_in);
    memset(&b, 0, sizeof(b));
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = (ID3D12Resource *)&b0.ID3D12Resource_iface;
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    b.Transition.StateBefore = D3D12_RESOURCE_STATE_PRESENT;
    b.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    ID3D12GraphicsCommandList10_ResourceBarrier(&cl_in->ID3D12GraphicsCommandList_iface, 1, &b);
    CHECK(SUCCEEDED(ID3D12GraphicsCommandList10_Close(&cl_in->ID3D12GraphicsCommandList_iface)), "Case 9 cl_in Close");
    exec_list = (ID3D12CommandList *)&cl_in->ID3D12GraphicsCommandList_iface;
    ID3D12CommandQueue_ExecuteCommandLists(&queue->ID3D12CommandQueue_iface, 1, &exec_list);

    /* CL needing BOTH initial layout transition (fresh_tex) AND uav_primary_cmd (Dispatch while B0 active). */
    cl_both = create_mock_list(device, D3D12_COMMAND_LIST_TYPE_DIRECT, &a_both);
    b.Transition.pResource = (ID3D12Resource *)&fresh_tex.ID3D12Resource_iface;
    b.Transition.StateBefore = D3D12_RESOURCE_STATE_COMMON;
    b.Transition.StateAfter = D3D12_RESOURCE_STATE_RENDER_TARGET;
    ID3D12GraphicsCommandList10_ResourceBarrier(&cl_both->ID3D12GraphicsCommandList_iface, 1, &b);
    record_dispatch(cl_both, &compute_pso);
    CHECK(SUCCEEDED(ID3D12GraphicsCommandList10_Close(&cl_both->ID3D12GraphicsCommandList_iface)), "Case 9 cl_both Close");

    mock_reset_events();
    exec_list = (ID3D12CommandList *)&cl_both->ID3D12GraphicsCommandList_iface;
    ID3D12CommandQueue_ExecuteCommandLists(&queue->ID3D12CommandQueue_iface, 1, &exec_list);

    CHECK(g_mock.submit_count == 1 && g_mock.submits[0].submit_count == 2,
            "Case 9: simultaneous transition_cmd + uav_primary_cmd must emit 2 VkSubmitInfo2 entries (got calls=%u subs=%u)",
            g_mock.submit_count, g_mock.submits[0].submit_count);
    CHECK(g_mock.submits[0].cmd_counts[0] == 1 && g_mock.submits[0].cmd_counts[1] == 2,
            "Case 9: submit[0] must hold transition_cmd (1) and submit[1] must hold [uav_primary_cmd, CL] (2), got %u and %u",
            g_mock.submits[0].cmd_counts[0], g_mock.submits[0].cmd_counts[1]);
    CHECK(g_mock.submits[0].cmds[0][0] != g_mock.submits[0].cmds[1][0],
            "Case 9: transition_cmd and uav_primary_cmd must use distinct command buffer slots");

    for (s = 0; s < g_mock.submits[0].signal_sem_counts[0]; s++)
    {
        if (g_mock.submits[0].signal_sems[0][s] == pool_timeline)
            val_transition = g_mock.submits[0].signal_vals[0][s];
    }
    for (s = 0; s < g_mock.submits[0].wait_sem_counts[1]; s++)
    {
        if (g_mock.submits[0].wait_sems[1][s] == pool_timeline &&
                g_mock.submits[0].wait_vals[1][s] == val_transition)
            saw_wait_transition = true;
    }
    for (s = 0; s < g_mock.submits[0].signal_sem_counts[1]; s++)
    {
        if (g_mock.submits[0].signal_sems[1][s] == pool_timeline)
            val_uav = g_mock.submits[0].signal_vals[1][s];
        if (queue->serializing_semaphore &&
                g_mock.submits[0].signal_sems[1][s] == queue->serializing_semaphore)
            saw_serializing = true;
    }
    CHECK(val_transition == 1 && val_uav == 2 && saw_wait_transition,
            "Case 9: pool->timeline must chain cleanly 1 -> 2 (tr=%llu uav=%llu waited=%d)",
            (unsigned long long)val_transition, (unsigned long long)val_uav, saw_wait_transition);
    CHECK(!queue->serializing_semaphore ||
            (g_mock.submits[0].signal_sem_counts[1] == 3 && saw_serializing),
            "Case 9: submit[1] must hold all 3 signal semaphores (got %u)",
            g_mock.submits[0].signal_sem_counts[1]);

    /* H2 rollback test: inject vkQueueSubmit2 failure on next Dispatch and verify timeline_value rolls back. */
    cl_disp = create_mock_list(device, D3D12_COMMAND_LIST_TYPE_DIRECT, &a_disp);
    record_dispatch(cl_disp, &compute_pso);
    CHECK(SUCCEEDED(ID3D12GraphicsCommandList10_Close(&cl_disp->ID3D12GraphicsCommandList_iface)), "Case 9 cl_disp Close");

    mock_reset_events();
    g_mock.next_submit_result = VK_ERROR_DEVICE_LOST;
    exec_list = (ID3D12CommandList *)&cl_disp->ID3D12GraphicsCommandList_iface;
    ID3D12CommandQueue_ExecuteCommandLists(&queue->ID3D12CommandQueue_iface, 1, &exec_list);
    for (s = 0; s < g_mock.submits[0].signal_sem_counts[0]; s++)
    {
        if (g_mock.submits[0].signal_sems[0][s] == pool_timeline)
            val_failed = g_mock.submits[0].signal_vals[0][s];
    }

    /* Reset device removed state for follow-up submit check of rolled-back timeline_value. */
    device->removed_reason = S_OK;
    mock_reset_events();
    ID3D12CommandQueue_ExecuteCommandLists(&queue->ID3D12CommandQueue_iface, 1, &exec_list);
    for (s = 0; s < g_mock.submits[0].signal_sem_counts[0]; s++)
    {
        if (g_mock.submits[0].signal_sems[0][s] == pool_timeline)
            val_recovered = g_mock.submits[0].signal_vals[0][s];
    }
    CHECK(val_failed == 3 && val_recovered == 3,
            "Case 9 (H2): failed submit must roll back pool->timeline_value so next submit reuses 3 (failed=%llu recovered=%llu)",
            (unsigned long long)val_failed, (unsigned long long)val_recovered);

    ID3D12CommandQueue_Release(&queue->ID3D12CommandQueue_iface);
    cleanup_stack_texture(&fresh_tex);
    cleanup_stack_texture(&b0);
    ID3D12GraphicsCommandList10_Release(&cl_in->ID3D12GraphicsCommandList_iface);
    ID3D12GraphicsCommandList10_Release(&cl_both->ID3D12GraphicsCommandList_iface);
    ID3D12GraphicsCommandList10_Release(&cl_disp->ID3D12GraphicsCommandList_iface);
    ID3D12CommandAllocator_Release(&a_in->ID3D12CommandAllocator_iface);
    ID3D12CommandAllocator_Release(&a_both->ID3D12CommandAllocator_iface);
    ID3D12CommandAllocator_Release(&a_disp->ID3D12CommandAllocator_iface);
    destroy_mock_device(device);
}

struct borrowed_submit_args
{
    struct d3d12_command_queue *queue;
    ID3D12CommandList *cl;
};

static void *borrowed_submit_thread(void *arg)
{
    struct borrowed_submit_args *a = arg;

    ID3D12CommandQueue_ExecuteCommandLists(&a->queue->ID3D12CommandQueue_iface, 1, &a->cl);
    return NULL;
}

struct borrowed_release_args
{
    struct d3d12_resource *resource;
    uint32_t started;
    uint32_t returned;
    unsigned int destroy_calls_at_return;
};

static void *borrowed_release_thread(void *arg)
{
    struct borrowed_release_args *a = arg;

    vkd3d_atomic_uint32_store_explicit(&a->started, 1, vkd3d_memory_order_release);
    ID3D12Resource2_Release(&a->resource->ID3D12Resource_iface);
    pthread_mutex_lock(&g_mock.lock);
    a->destroy_calls_at_return = g_mock.destroy_image_calls;
    pthread_mutex_unlock(&g_mock.lock);
    vkd3d_atomic_uint32_store_explicit(&a->returned, 1, vkd3d_memory_order_release);
    return NULL;
}

/* Case 10 (L1/M2/M1): >16 CBs (uav_heap_cmds), >16 active primaries (heap snapshot + >4 events heap fallback),
 * partial-subresource non-eviction + ALIASING barrier eviction (M2), and V10 borrowed-heap Release sync (M1). */
static void test_scale_aliasing_partial_subresource_and_v10_borrowed(void)
{
    struct d3d12_device *device = create_mock_device(true);
    struct d3d12_command_queue *queue = create_mock_queue(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
    struct d3d12_pipeline_state compute_pso;
    struct vkd3d_format fmt;
    struct d3d12_resource primaries[18];
    struct d3d12_command_allocator *a_act = NULL;
    struct d3d12_command_list *cl_act;
    struct d3d12_command_allocator *disp_allocs[18] = {0};
    struct d3d12_command_list *disp_cls[18] = {0};
    ID3D12CommandList *disp_ifaces[18];
    ID3D12CommandList *exec_one;
    const struct barrier_record *uav_bar;
    unsigned int i;

    init_mock_rgba8_format(&fmt);
    init_mock_compute_pso(&compute_pso, (VkPipeline)(uintptr_t)0x9010u);

    /* 10a: Activate 18 UAV primaries in one CL (exercises >4 inline_uav_primary_events heap growth)
     * and execute 18 Dispatch CLs in one ExecuteCommandLists (exercises >16 uav_heap_cmds AND >16 heap snapshot). */
    cl_act = create_mock_list(device, D3D12_COMMAND_LIST_TYPE_DIRECT, &a_act);
    for (i = 0; i < 18; i++)
    {
        D3D12_RESOURCE_BARRIER b;

        init_mock_texture(&primaries[i], device, (VkImage)(uintptr_t)(0x4A00u + i), &fmt,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                VKD3D_RESOURCE_LINEAR_IMAGE | VKD3D_RESOURCE_GENERAL_LAYOUT, D3D12_HEAP_FLAG_NONE);
        memset(&b, 0, sizeof(b));
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition.pResource = (ID3D12Resource *)&primaries[i].ID3D12Resource_iface;
        b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        b.Transition.StateBefore = D3D12_RESOURCE_STATE_PRESENT;
        b.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        ID3D12GraphicsCommandList10_ResourceBarrier(&cl_act->ID3D12GraphicsCommandList_iface, 1, &b);
    }
    CHECK(SUCCEEDED(ID3D12GraphicsCommandList10_Close(&cl_act->ID3D12GraphicsCommandList_iface)), "Case 10a cl_act Close");

    exec_one = (ID3D12CommandList *)&cl_act->ID3D12GraphicsCommandList_iface;
    ID3D12CommandQueue_ExecuteCommandLists(&queue->ID3D12CommandQueue_iface, 1, &exec_one);
    CHECK(vkd3d_atomic_uint32_load_explicit(&device->uav_primary_tracker.active_count,
            vkd3d_memory_order_acquire) == 18,
            "Case 10a: all 18 primaries must be active in tracker (got %u)",
            vkd3d_atomic_uint32_load_explicit(&device->uav_primary_tracker.active_count,
                    vkd3d_memory_order_acquire));

    for (i = 0; i < 18; i++)
    {
        disp_cls[i] = create_mock_list(device, D3D12_COMMAND_LIST_TYPE_DIRECT, &disp_allocs[i]);
        record_dispatch(disp_cls[i], &compute_pso);
        CHECK(SUCCEEDED(ID3D12GraphicsCommandList10_Close(&disp_cls[i]->ID3D12GraphicsCommandList_iface)), "Case 10a disp Close");
        disp_ifaces[i] = (ID3D12CommandList *)&disp_cls[i]->ID3D12GraphicsCommandList_iface;
    }

    mock_reset_events();
    ID3D12CommandQueue_ExecuteCommandLists(&queue->ID3D12CommandQueue_iface, 18, disp_ifaces);
    CHECK(g_mock.submit_count == 1 && g_mock.submits[0].submit_count == 1 &&
            g_mock.submits[0].cmd_counts[0] == 19,
            "Case 10a: 18 Dispatch CLs must submit ONE VkSubmitInfo2 with 19 CBs via uav_heap_cmds (got %u)",
            g_mock.submits[0].cmd_counts[0]);
    uav_bar = find_barrier_for_cmd(g_mock.submits[0].cmds[0][0]);
    CHECK(uav_bar != NULL && uav_bar->image_barrier_count == 18,
            "Case 10a: uav_primary_cmd must record all 18 image barriers via heap snapshot (got %u)",
            uav_bar ? uav_bar->image_barrier_count : 0);

    /* Remove the 18 primaries cleanly before next sub-cases. */
    for (i = 0; i < 18; i++)
        vkd3d_uav_primary_tracker_remove(&device->uav_primary_tracker, &primaries[i]);
    CHECK(vkd3d_atomic_uint32_load_explicit(&device->uav_primary_tracker.active_count,
            vkd3d_memory_order_acquire) == 0, "Case 10a: tracker drained to 0");

    /* 10b (M2): Partial-subresource non-UAV transition must NOT evict subresource 0 in UAV;
     * ALIASING(before=B_mip) MUST evict B_mip. */
    {
        struct d3d12_resource b_mip;
        struct d3d12_command_allocator *a_p0 = NULL, *a_p1 = NULL, *a_alias = NULL;
        struct d3d12_command_list *cl_p0, *cl_p1, *cl_alias;
        D3D12_RESOURCE_BARRIER b;

        init_mock_texture(&b_mip, device, (VkImage)(uintptr_t)0x4B01u, &fmt,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                VKD3D_RESOURCE_LINEAR_IMAGE | VKD3D_RESOURCE_GENERAL_LAYOUT, D3D12_HEAP_FLAG_NONE);
        b_mip.desc.MipLevels = 2;

        cl_p0 = create_mock_list(device, D3D12_COMMAND_LIST_TYPE_DIRECT, &a_p0);
        memset(&b, 0, sizeof(b));
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition.pResource = (ID3D12Resource *)&b_mip.ID3D12Resource_iface;
        b.Transition.Subresource = 0;
        b.Transition.StateBefore = D3D12_RESOURCE_STATE_PRESENT;
        b.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        ID3D12GraphicsCommandList10_ResourceBarrier(&cl_p0->ID3D12GraphicsCommandList_iface, 1, &b);
        CHECK(SUCCEEDED(ID3D12GraphicsCommandList10_Close(&cl_p0->ID3D12GraphicsCommandList_iface)), "Case 10b p0 Close");
        exec_one = (ID3D12CommandList *)&cl_p0->ID3D12GraphicsCommandList_iface;
        ID3D12CommandQueue_ExecuteCommandLists(&queue->ID3D12CommandQueue_iface, 1, &exec_one);
        CHECK(vkd3d_atomic_uint32_load_explicit(&device->uav_primary_tracker.active_count,
                vkd3d_memory_order_acquire) == 1, "Case 10b: subresource 0 in UAV activates B_mip");

        cl_p1 = create_mock_list(device, D3D12_COMMAND_LIST_TYPE_DIRECT, &a_p1);
        b.Transition.Subresource = 1;
        b.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
        b.Transition.StateAfter = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
        ID3D12GraphicsCommandList10_ResourceBarrier(&cl_p1->ID3D12GraphicsCommandList_iface, 1, &b);
        CHECK(SUCCEEDED(ID3D12GraphicsCommandList10_Close(&cl_p1->ID3D12GraphicsCommandList_iface)), "Case 10b p1 Close");
        exec_one = (ID3D12CommandList *)&cl_p1->ID3D12GraphicsCommandList_iface;
        ID3D12CommandQueue_ExecuteCommandLists(&queue->ID3D12CommandQueue_iface, 1, &exec_one);
        CHECK(vkd3d_atomic_uint32_load_explicit(&device->uav_primary_tracker.active_count,
                vkd3d_memory_order_acquire) == 1,
                "Case 10b (M2): partial subresource 1 COPY_DEST -> PSR must NOT evict subresource 0 in UAV");

        cl_alias = create_mock_list(device, D3D12_COMMAND_LIST_TYPE_DIRECT, &a_alias);
        memset(&b, 0, sizeof(b));
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_ALIASING;
        b.Aliasing.pResourceBefore = (ID3D12Resource *)&b_mip.ID3D12Resource_iface;
        b.Aliasing.pResourceAfter = NULL;
        ID3D12GraphicsCommandList10_ResourceBarrier(&cl_alias->ID3D12GraphicsCommandList_iface, 1, &b);
        CHECK(SUCCEEDED(ID3D12GraphicsCommandList10_Close(&cl_alias->ID3D12GraphicsCommandList_iface)), "Case 10b alias Close");
        exec_one = (ID3D12CommandList *)&cl_alias->ID3D12GraphicsCommandList_iface;
        ID3D12CommandQueue_ExecuteCommandLists(&queue->ID3D12CommandQueue_iface, 1, &exec_one);
        CHECK(vkd3d_atomic_uint32_load_explicit(&device->uav_primary_tracker.active_count,
                vkd3d_memory_order_acquire) == 0,
                "Case 10b (M2): ALIASING(before=B_mip) must evict B_mip from tracker");

        cleanup_stack_texture(&b_mip);
        ID3D12GraphicsCommandList10_Release(&cl_p0->ID3D12GraphicsCommandList_iface);
        ID3D12GraphicsCommandList10_Release(&cl_p1->ID3D12GraphicsCommandList_iface);
        ID3D12GraphicsCommandList10_Release(&cl_alias->ID3D12GraphicsCommandList_iface);
        ID3D12CommandAllocator_Release(&a_p0->ID3D12CommandAllocator_iface);
        ID3D12CommandAllocator_Release(&a_p1->ID3D12CommandAllocator_iface);
        ID3D12CommandAllocator_Release(&a_alias->ID3D12CommandAllocator_iface);
    }

    /* 10c (M1): V10 borrowed-heap primary Release drains concurrent snapshot()..vkQueueSubmit2()
     * window and destroys VkImage synchronously BEFORE ID3D12Resource::Release returns! */
    {
        struct d3d12_heap mock_heap;
        struct d3d12_resource *b_borrowed = vkd3d_calloc(1, sizeof(*b_borrowed));
        struct d3d12_command_allocator *a_b_in = NULL, *a_b_disp = NULL;
        struct d3d12_command_list *cl_b_in, *cl_b_disp;
        struct submit_pause_ctx pause_ctx;
        struct borrowed_submit_args sub_args;
        struct borrowed_release_args rel_args;
        D3D12_RESOURCE_BARRIER b;
        pthread_t sub_thread = NULL;
        pthread_t rel_thread = NULL;
        unsigned int mid_submit_destroys = 0;
        int rc_sub, rc_rel;

        memset(&mock_heap, 0, sizeof(mock_heap));
        mock_heap.internal_refcount = 2;
        mock_heap.allocation.flags = VKD3D_ALLOCATION_FLAG_BORROWED_MEMORY;

        init_mock_texture(b_borrowed, device, (VkImage)(uintptr_t)0x4C01u, &fmt,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                VKD3D_RESOURCE_LINEAR_IMAGE | VKD3D_RESOURCE_GENERAL_LAYOUT, D3D12_HEAP_FLAG_NONE);
        b_borrowed->heap = &mock_heap;
        d3d12_device_add_ref(device);

        cl_b_in = create_mock_list(device, D3D12_COMMAND_LIST_TYPE_DIRECT, &a_b_in);
        memset(&b, 0, sizeof(b));
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition.pResource = (ID3D12Resource *)&b_borrowed->ID3D12Resource_iface;
        b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        b.Transition.StateBefore = D3D12_RESOURCE_STATE_PRESENT;
        b.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        ID3D12GraphicsCommandList10_ResourceBarrier(&cl_b_in->ID3D12GraphicsCommandList_iface, 1, &b);
        CHECK(SUCCEEDED(ID3D12GraphicsCommandList10_Close(&cl_b_in->ID3D12GraphicsCommandList_iface)), "Case 10c in Close");
        exec_one = (ID3D12CommandList *)&cl_b_in->ID3D12GraphicsCommandList_iface;
        ID3D12CommandQueue_ExecuteCommandLists(&queue->ID3D12CommandQueue_iface, 1, &exec_one);
        CHECK(vkd3d_atomic_uint32_load_explicit(&device->uav_primary_tracker.active_count,
                vkd3d_memory_order_acquire) == 1, "Case 10c: borrowed primary active");

        cl_b_disp = create_mock_list(device, D3D12_COMMAND_LIST_TYPE_DIRECT, &a_b_disp);
        record_dispatch(cl_b_disp, &compute_pso);
        CHECK(SUCCEEDED(ID3D12GraphicsCommandList10_Close(&cl_b_disp->ID3D12GraphicsCommandList_iface)), "Case 10c disp Close");

        memset(&pause_ctx, 0, sizeof(pause_ctx));
        pthread_mutex_init(&pause_ctx.mutex, NULL);
        pthread_cond_init(&pause_ctx.cond, NULL);
        pause_ctx.armed = true;

        sub_args.queue = queue;
        sub_args.cl = (ID3D12CommandList *)&cl_b_disp->ID3D12GraphicsCommandList_iface;

        memset(&rel_args, 0, sizeof(rel_args));
        rel_args.resource = b_borrowed;

        mock_reset_events();
        g_mock.pause_ctx = &pause_ctx;

        rc_sub = pthread_create(&sub_thread, NULL, borrowed_submit_thread, &sub_args);
        CHECK(rc_sub == 0, "Case 10c: spawn submit thread (rc=%d)", rc_sub);
        if (rc_sub == 0)
        {
            pthread_mutex_lock(&pause_ctx.mutex);
            while (!pause_ctx.in_submit)
                pthread_cond_wait(&pause_ctx.cond, &pause_ctx.mutex);
            pthread_mutex_unlock(&pause_ctx.mutex);

            /* While submit thread is paused inside vkQueueSubmit2 with active_snapshots == 1,
             * spawn Release on a second thread: it must wait and NOT destroy VkImage mid-submit. */
            CHECK(vkd3d_atomic_uint32_load_explicit(&device->uav_primary_tracker.active_snapshots,
                    vkd3d_memory_order_acquire) == 1,
                    "Case 10c (M1): borrowed snapshot must increment active_snapshots during submit");
            CHECK(b_borrowed->internal_refcount == 1,
                    "Case 10c (M1): borrowed primary must NOT take deferred internal_refcount pin (got %ld)",
                    (long)b_borrowed->internal_refcount);

            rc_rel = pthread_create(&rel_thread, NULL, borrowed_release_thread, &rel_args);
            CHECK(rc_rel == 0, "Case 10c: spawn release thread (rc=%d)", rc_rel);
            if (rc_rel == 0)
            {
                while (!vkd3d_atomic_uint32_load_explicit(&rel_args.started, vkd3d_memory_order_acquire))
                    Sleep(1);
                Sleep(15);

                pthread_mutex_lock(&g_mock.lock);
                mid_submit_destroys = g_mock.destroy_image_calls;
                pthread_mutex_unlock(&g_mock.lock);

                CHECK(!vkd3d_atomic_uint32_load_explicit(&rel_args.returned, vkd3d_memory_order_acquire) &&
                        mid_submit_destroys == 0,
                        "Case 10c (M1): Release must wait on snapshot_cond and never call vkDestroyImage mid-submit");

                pthread_mutex_lock(&pause_ctx.mutex);
                pause_ctx.release_submit = true;
                pthread_cond_broadcast(&pause_ctx.cond);
                pthread_mutex_unlock(&pause_ctx.mutex);

                pthread_join(rel_thread, NULL);
            }
            else
            {
                pthread_mutex_lock(&pause_ctx.mutex);
                pause_ctx.release_submit = true;
                pthread_cond_broadcast(&pause_ctx.cond);
                pthread_mutex_unlock(&pause_ctx.mutex);
            }
            pthread_join(sub_thread, NULL);
        }

        g_mock.pause_ctx = NULL;
        pthread_cond_destroy(&pause_ctx.cond);
        pthread_mutex_destroy(&pause_ctx.mutex);

        CHECK(g_mock.submit_count == 1 && g_mock.submits[0].cmd_counts[0] == 2,
                "Case 10c: Dispatch while borrowed primary active must prepend uav_primary_cmd");
        CHECK(rel_args.destroy_calls_at_return == 1 &&
                g_mock.destroy_image_calls == 1 &&
                g_mock.last_destroyed_image == (VkImage)(uintptr_t)0x4C01u,
                "Case 10c (M1): V10 borrowed primary Release must synchronously call vkDestroyImage before returning");
        CHECK(vkd3d_atomic_uint32_load_explicit(&device->uav_primary_tracker.active_count,
                vkd3d_memory_order_acquire) == 0 &&
                vkd3d_atomic_uint32_load_explicit(&device->uav_primary_tracker.active_snapshots,
                vkd3d_memory_order_acquire) == 0,
                "Case 10c (M1): tracker active_count and active_snapshots must both be 0 after drain");
        CHECK(mock_heap.internal_refcount == 1,
                "Case 10c (M1): mock_heap refcount decremented cleanly on synchronous destroy");

        ID3D12GraphicsCommandList10_Release(&cl_b_in->ID3D12GraphicsCommandList_iface);
        ID3D12GraphicsCommandList10_Release(&cl_b_disp->ID3D12GraphicsCommandList_iface);
        ID3D12CommandAllocator_Release(&a_b_in->ID3D12CommandAllocator_iface);
        ID3D12CommandAllocator_Release(&a_b_disp->ID3D12CommandAllocator_iface);
    }

    ID3D12CommandQueue_Release(&queue->ID3D12CommandQueue_iface);
    for (i = 0; i < 18; i++)
    {
        cleanup_stack_texture(&primaries[i]);
        ID3D12GraphicsCommandList10_Release(&disp_cls[i]->ID3D12GraphicsCommandList_iface);
        ID3D12CommandAllocator_Release(&disp_allocs[i]->ID3D12CommandAllocator_iface);
    }
    ID3D12GraphicsCommandList10_Release(&cl_act->ID3D12GraphicsCommandList_iface);
    ID3D12CommandAllocator_Release(&a_act->ID3D12CommandAllocator_iface);
    destroy_mock_device(device);
}

/* Case 11: Dec 24-27 fast paths and queue sync modes (barrier_command_buffer, driver_pipeline_sync,
 * 1-list inline fast ECL, and fast Draw/DrawIndexed/Dispatch/DispatchMesh/ExecuteIndirect). */
static void test_fast_paths_and_queue_sync_modes(void)
{
    struct d3d12_device *device = create_mock_device(true);
    struct d3d12_command_queue *queue_bcb, *queue_psync;
    struct d3d12_command_allocator *a_in = NULL, *a_disp = NULL, *a_fast = NULL;
    struct d3d12_command_list *cl_in, *cl_disp, *cl_fast;
    struct d3d12_pipeline_state compute_pso, gfx_pso, mesh_pso;
    struct d3d12_command_signature indirect_sig;
    D3D12_INDIRECT_ARGUMENT_DESC indirect_arg_desc;
    struct d3d12_resource b0, arg_buf;
    struct vkd3d_format fmt;
    D3D12_RESOURCE_BARRIER b;
    ID3D12CommandList *exec_list;
    VkCommandBuffer fake_barrier_cb = (VkCommandBuffer)(uintptr_t)0xBA01u;
    VkCommandBuffer uav_cmd;
    const struct barrier_record *rec;

    device->vk_info.EXT_descriptor_heap = true;
    init_mock_rgba8_format(&fmt);
    init_mock_compute_pso(&compute_pso, (VkPipeline)(uintptr_t)0x9101u);
    memset(&gfx_pso, 0, sizeof(gfx_pso));
    gfx_pso.pipeline_type = VKD3D_PIPELINE_TYPE_GRAPHICS;
    gfx_pso.graphics.pipeline = (VkPipeline)(uintptr_t)0x9102u;
    memset(&mesh_pso, 0, sizeof(mesh_pso));
    mesh_pso.pipeline_type = VKD3D_PIPELINE_TYPE_MESH_GRAPHICS;
    mesh_pso.graphics.pipeline = (VkPipeline)(uintptr_t)0x9103u;

    init_mock_texture(&b0, device, (VkImage)(uintptr_t)0x4D01u, &fmt,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            VKD3D_RESOURCE_LINEAR_IMAGE | VKD3D_RESOURCE_GENERAL_LAYOUT, D3D12_HEAP_FLAG_NONE);
    init_mock_buffer(&arg_buf, device, (VkBuffer)(uintptr_t)0x4D02u,
            D3D12_RESOURCE_FLAG_NONE, VKD3D_RESOURCE_COMMITTED);

    /* 11a: Inline queue with reusable barrier_command_buffer (serializing_semaphore == NULL). */
    g_direct_vk_queue.barrier_command_buffer = fake_barrier_cb;
    g_direct_vk_queue.driver_pipeline_sync = false;
    queue_bcb = create_mock_queue(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
    CHECK(queue_bcb->serializing_semaphore == VK_NULL_HANDLE,
            "Case 11a: barrier_command_buffer queue must omit serializing_semaphore");

    cl_in = create_mock_list(device, D3D12_COMMAND_LIST_TYPE_DIRECT, &a_in);
    memset(&b, 0, sizeof(b));
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = (ID3D12Resource *)&b0.ID3D12Resource_iface;
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    b.Transition.StateBefore = D3D12_RESOURCE_STATE_PRESENT;
    b.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    ID3D12GraphicsCommandList10_ResourceBarrier(&cl_in->ID3D12GraphicsCommandList_iface, 1, &b);
    CHECK(SUCCEEDED(ID3D12GraphicsCommandList10_Close(&cl_in->ID3D12GraphicsCommandList_iface)), "Case 11a cl_in Close");
    exec_list = (ID3D12CommandList *)&cl_in->ID3D12GraphicsCommandList_iface;
    ID3D12CommandQueue_ExecuteCommandLists(&queue_bcb->ID3D12CommandQueue_iface, 1, &exec_list);

    /* Clean 1-list fast-dispatch CL (hits try_fast_dispatch + 1-list inline fast ECL). */
    cl_disp = create_mock_list(device, D3D12_COMMAND_LIST_TYPE_DIRECT, &a_disp);
    cl_disp->state = &compute_pso;
    cl_disp->active_pipeline_type = VKD3D_PIPELINE_TYPE_COMPUTE;
    cl_disp->current_pipeline = compute_pso.compute.vk_pipeline;
    cl_disp->command_buffer_pipeline = compute_pso.compute.vk_pipeline;
    cl_disp->cmd.suspend_resume.block_resume = true;
    cl_disp->has_shader_work = false;
    ID3D12GraphicsCommandList10_Dispatch(&cl_disp->ID3D12GraphicsCommandList_iface, 1, 1, 1);
    CHECK(cl_disp->has_shader_work,
            "Case 11a: try_fast_dispatch must latch has_shader_work");
    CHECK(SUCCEEDED(ID3D12GraphicsCommandList10_Close(&cl_disp->ID3D12GraphicsCommandList_iface)), "Case 11a cl_disp Close");

    mock_reset_events();
    exec_list = (ID3D12CommandList *)&cl_disp->ID3D12GraphicsCommandList_iface;
    ID3D12CommandQueue_ExecuteCommandLists(&queue_bcb->ID3D12CommandQueue_iface, 1, &exec_list);

    CHECK(g_mock.submit_count == 1 && g_mock.submits[0].submit_count == 1 &&
            g_mock.submits[0].cmd_counts[0] == 3,
            "Case 11a: barrier_cb queue must submit [uav_primary_cmd, CL, barrier_cb] (got cmds=%u)",
            g_mock.submits[0].cmd_counts[0]);
    CHECK(g_mock.submits[0].cmds[0][1] == cl_disp->cmd.iterations[0].vk_command_buffer &&
            g_mock.submits[0].cmds[0][2] == fake_barrier_cb,
            "Case 11a: trailing barrier_command_buffer must stay last after prepended uav_primary_cmd");
    CHECK(g_mock.submits[0].signal_sem_counts[0] == 2,
            "Case 11a: barrier_cb queue must signal 2 semaphores (timeline + pool), got %u",
            g_mock.submits[0].signal_sem_counts[0]);
    uav_cmd = g_mock.submits[0].cmds[0][0];
    rec = find_barrier_for_cmd(uav_cmd);
    CHECK(rec && rec->image_barrier_count == 1 &&
            rec->img_barriers[0].image == b0.res.vk_image &&
            (rec->img_barriers[0].dstAccessMask & VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT),
            "Case 11a: prepended uav_primary_cmd must carry B0 SHADER_STORAGE_WRITE_BIT");

    /* 11b: Design B queue with driver_pipeline_sync == true (no barrier_cb, no serializing_semaphore).
     * Release queue_bcb first because inline queues do not share a VkQueue. */
    ID3D12CommandQueue_Release(&queue_bcb->ID3D12CommandQueue_iface);
    queue_bcb = NULL;
    g_direct_vk_queue.barrier_command_buffer = VK_NULL_HANDLE;
    g_direct_vk_queue.driver_pipeline_sync = true;
    queue_psync = create_mock_queue(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
    CHECK(queue_psync->serializing_semaphore == VK_NULL_HANDLE,
            "Case 11b: driver_pipeline_sync queue must omit serializing_semaphore");

    mock_reset_events();
    ID3D12CommandQueue_ExecuteCommandLists(&queue_psync->ID3D12CommandQueue_iface, 1, &exec_list);
    CHECK(g_mock.submit_count == 1 && g_mock.submits[0].submit_count == 1 &&
            g_mock.submits[0].cmd_counts[0] == 2 &&
            g_mock.submits[0].cmds[0][1] == cl_disp->cmd.iterations[0].vk_command_buffer,
            "Case 11b: driver_pipeline_sync queue must submit [uav_primary_cmd, CL] (got cmds=%u)",
            g_mock.submits[0].cmd_counts[0]);
    CHECK(g_mock.submits[0].signal_sem_counts[0] == 2,
            "Case 11b: driver_pipeline_sync queue must signal 2 semaphores (timeline + pool), got %u",
            g_mock.submits[0].signal_sem_counts[0]);
    uav_cmd = g_mock.submits[0].cmds[0][0];
    rec = find_barrier_for_cmd(uav_cmd);
    CHECK(rec && rec->image_barrier_count == 1 &&
            rec->img_barriers[0].image == b0.res.vk_image &&
            (rec->img_barriers[0].dstAccessMask & VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT),
            "Case 11b: driver_pipeline_sync uav_primary_cmd must carry B0 SHADER_STORAGE_WRITE_BIT");

    /* 11c: Fast-draw, fast-draw-indexed, fast-DispatchMesh, and fast-ExecuteIndirect latch has_shader_work. */
    cl_fast = create_mock_list(device, D3D12_COMMAND_LIST_TYPE_DIRECT, &a_fast);
    cl_fast->rendering_info.state_flags |= VKD3D_RENDERING_ACTIVE;
    cl_fast->index_buffer.is_dirty = false;
    cl_fast->dynamic_state.dirty_flags = 0;
    cl_fast->fast_draw_blockers = 0;
    cl_fast->cmd.suspend_resume.block_resume = true;

    cl_fast->state = &gfx_pso;
    cl_fast->active_pipeline_type = VKD3D_PIPELINE_TYPE_GRAPHICS;
    cl_fast->current_pipeline = gfx_pso.graphics.pipeline;
    cl_fast->has_shader_work = false;
    ID3D12GraphicsCommandList10_DrawInstanced(&cl_fast->ID3D12GraphicsCommandList_iface, 3, 1, 0, 0);
    CHECK(cl_fast->has_shader_work, "Case 11c: fast DrawInstanced must latch has_shader_work");

    cl_fast->has_shader_work = false;
    ID3D12GraphicsCommandList10_DrawIndexedInstanced(&cl_fast->ID3D12GraphicsCommandList_iface, 3, 1, 0, 0, 0);
    CHECK(cl_fast->has_shader_work, "Case 11c: fast DrawIndexedInstanced must latch has_shader_work");

    {
        extern CONST_VTBL struct ID3D12CommandSignatureVtbl d3d12_command_signature_vtbl;

        memset(&indirect_arg_desc, 0, sizeof(indirect_arg_desc));
        indirect_arg_desc.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DRAW;
        memset(&indirect_sig, 0, sizeof(indirect_sig));
        indirect_sig.ID3D12CommandSignature_iface.lpVtbl = &d3d12_command_signature_vtbl;
        indirect_sig.pipeline_type = VKD3D_PIPELINE_TYPE_GRAPHICS;
        indirect_sig.desc.ByteStride = sizeof(D3D12_DRAW_ARGUMENTS);
        indirect_sig.desc.NumArgumentDescs = 1;
        indirect_sig.desc.pArgumentDescs = &indirect_arg_desc;
        cl_fast->has_shader_work = false;
        ID3D12GraphicsCommandList10_ExecuteIndirect(&cl_fast->ID3D12GraphicsCommandList_iface,
                &indirect_sig.ID3D12CommandSignature_iface, 1,
                (ID3D12Resource *)&arg_buf.ID3D12Resource_iface, 0, NULL, 0);
        CHECK(cl_fast->has_shader_work, "Case 11c: fast ExecuteIndirect must latch has_shader_work");
    }

    cl_fast->state = &mesh_pso;
    cl_fast->active_pipeline_type = VKD3D_PIPELINE_TYPE_MESH_GRAPHICS;
    cl_fast->current_pipeline = mesh_pso.graphics.pipeline;
    cl_fast->has_shader_work = false;
    ID3D12GraphicsCommandList10_DispatchMesh(&cl_fast->ID3D12GraphicsCommandList_iface, 1, 1, 1);
    CHECK(cl_fast->has_shader_work, "Case 11c: fast DispatchMesh must latch has_shader_work");

    ID3D12CommandQueue_Release(&queue_psync->ID3D12CommandQueue_iface);
    g_direct_vk_queue.driver_pipeline_sync = false;
    cleanup_stack_texture(&b0);
    ID3D12GraphicsCommandList10_Release(&cl_in->ID3D12GraphicsCommandList_iface);
    ID3D12GraphicsCommandList10_Release(&cl_disp->ID3D12GraphicsCommandList_iface);
    ID3D12GraphicsCommandList10_Release(&cl_fast->ID3D12GraphicsCommandList_iface);
    ID3D12CommandAllocator_Release(&a_in->ID3D12CommandAllocator_iface);
    ID3D12CommandAllocator_Release(&a_disp->ID3D12CommandAllocator_iface);
    ID3D12CommandAllocator_Release(&a_fast->ID3D12CommandAllocator_iface);
    destroy_mock_device(device);
}

int main(void)
{
    test_single_cl_transition_baseline();
    test_explicit_uav_barrier_on_candidates();
    test_negative_controls();
    test_cross_submit_and_deadlock_guard();
    test_destruction_and_threaded_lifetime();
    test_cross_queue_and_copy_guard();
    test_multi_cl_dispatch_and_exit_barrier();
    test_enhanced_common_layout_uav_access();
    test_transition_plus_uav_primary_and_rollback();
    test_scale_aliasing_partial_subresource_and_v10_borrowed();
    test_fast_paths_and_queue_sync_modes();

    printf("uav_primary_barrier_test: %u checks, %u failures\n", checks, failures);
    return failures ? 1 : 0;
}
