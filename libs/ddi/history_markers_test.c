/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: LGPL-2.1-or-later
 *
 * Offline host unit tests for BD-506 Layer B (vkd3d-proton Engine ABI 1.15):
 * 1. ABI 1.14 vs 1.15 table population & size boundary via Bc250Vkd3dEngineGetFuncs
 * 2. WriteTimestamp on DIRECT (TIMESTAMP), COMPUTE (TIMESTAMP), and COPY (COPY_QUEUE_TIMESTAMP):
 *    TOP_OF_PIPE_BIT vs ALL_COMMANDS_BIT, hoisted/inline query resets, validation, and COPY ResolveQueryData
 * 3. WriteTimestamp on BUNDLE + ExecuteBundleWithTimestamps:
 *    replaying a bundle twice at different baseSlot offsets, ordinary ExecuteBundle skipping timestamps,
 *    NULL parentQueryHeap skipping timestamps, and bounds safety
 * 4. ExecuteCommandListsWithMarkers No-Split Rule + pNext chaining:
 *    (a) inline queue mode merging 6 lists into ONE VkSubmitInfo2 with optional transition_cmd unannotated before it
 *    (b) non-inline threaded queue with active stagger_submissions proving unannotated splits into multiple
 *        vkQueueSubmit2 calls while annotated merges all 6 into ONE VkSubmitInfo2 with deep-copied markers
 * 5. ExecuteCommandListsWithMarkers Refusal Rule R1:
 *    (a) fallback-queue command buffer refuses annotation cleanly without splitting markers
 *    (b) serialized cross-queue initial transition refuses annotation cleanly without splitting markers
 *    plus markers validation and markers == NULL passthrough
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

#define MAX_TS_EVENTS 64
#define MAX_SUBMIT_RECORDS 16

struct ts_event
{
    unsigned int seq;
    bool is_draw;
    VkPipelineStageFlags2 stage;
    VkQueryPool pool;
    uint32_t query;
};

struct submit_record
{
    VkQueue queue;
    uint32_t submit_count;
    uint32_t cmd_counts[4];
    bool has_markers[4];
    struct bc250_submit_markers_info markers[4];
    void *first_rt_cmd_list[4];
    uint32_t first_seq_low_0[4];
    uint32_t first_seq_low_1[4];
    uint32_t first_seq_high[4];
    uint32_t first_seq_size[4];
};

static struct
{
    pthread_mutex_t lock;
    bool lock_init;
    uint64_t next_handle;
    unsigned int seq;

    unsigned int reset_pool_calls;
    unsigned int ts_event_count;
    struct ts_event ts_events[MAX_TS_EVENTS];

    unsigned int copy_query_calls;
    VkQueryPool last_copy_query_pool;
    uint32_t last_copy_first_query;
    uint32_t last_copy_query_count;
    VkDeviceSize last_copy_dst_offset;
    VkDeviceSize last_copy_stride;
    VkQueryResultFlags last_copy_flags;

    unsigned int queue_submit_calls;
    struct submit_record submits[MAX_SUBMIT_RECORDS];
} g_mock;

static void mock_reset_events(void)
{
    if (g_mock.lock_init)
        pthread_mutex_lock(&g_mock.lock);
    g_mock.seq = 0;
    g_mock.reset_pool_calls = 0;
    g_mock.ts_event_count = 0;
    memset(g_mock.ts_events, 0, sizeof(g_mock.ts_events));
    g_mock.copy_query_calls = 0;
    g_mock.last_copy_query_pool = VK_NULL_HANDLE;
    g_mock.last_copy_first_query = 0;
    g_mock.last_copy_query_count = 0;
    g_mock.last_copy_dst_offset = 0;
    g_mock.last_copy_stride = 0;
    g_mock.last_copy_flags = 0;
    g_mock.queue_submit_calls = 0;
    memset(g_mock.submits, 0, sizeof(g_mock.submits));
    if (g_mock.lock_init)
        pthread_mutex_unlock(&g_mock.lock);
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

static void VKAPI_CALL mock_vkResetQueryPool(VkDevice device, VkQueryPool pool,
        uint32_t firstQuery, uint32_t queryCount)
{
    (void)device; (void)pool; (void)firstQuery; (void)queryCount;
}

static void VKAPI_CALL mock_vkCmdSetPrimitiveRestartEnable(VkCommandBuffer cmd, VkBool32 enable)
{
    (void)cmd; (void)enable;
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
    (void)device; (void)pCreateInfo; (void)pAllocator;
    pthread_mutex_lock(&g_mock.lock);
    *pSemaphore = (VkSemaphore)(uintptr_t)(g_mock.next_handle++);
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

static VkResult VKAPI_CALL mock_vkWaitSemaphores(VkDevice device, const VkSemaphoreWaitInfo *pWaitInfo, uint64_t timeout)
{
    (void)device; (void)pWaitInfo; (void)timeout;
    return VK_SUCCESS;
}

static VkResult VKAPI_CALL mock_vkQueueWaitIdle(VkQueue queue)
{
    (void)queue;
    return VK_SUCCESS;
}

static VkResult VKAPI_CALL mock_vkCreateQueryPool(VkDevice device, const VkQueryPoolCreateInfo *pInfo,
        const VkAllocationCallbacks *pAlloc, VkQueryPool *pPool)
{
    (void)device; (void)pInfo; (void)pAlloc;
    pthread_mutex_lock(&g_mock.lock);
    *pPool = (VkQueryPool)(uintptr_t)(g_mock.next_handle++);
    pthread_mutex_unlock(&g_mock.lock);
    return VK_SUCCESS;
}

static void VKAPI_CALL mock_vkDestroyQueryPool(VkDevice device, VkQueryPool pool,
        const VkAllocationCallbacks *pAlloc)
{
    (void)device; (void)pool; (void)pAlloc;
}

static void VKAPI_CALL mock_vkDestroyBuffer(VkDevice device, VkBuffer buffer,
        const VkAllocationCallbacks *pAlloc)
{
    (void)device; (void)buffer; (void)pAlloc;
}

static void VKAPI_CALL mock_vkCmdResetQueryPool(VkCommandBuffer cmd, VkQueryPool pool,
        uint32_t firstQuery, uint32_t queryCount)
{
    (void)cmd; (void)pool; (void)firstQuery; (void)queryCount;
    pthread_mutex_lock(&g_mock.lock);
    g_mock.reset_pool_calls++;
    pthread_mutex_unlock(&g_mock.lock);
}

static void VKAPI_CALL mock_vkCmdWriteTimestamp2(VkCommandBuffer cmd, VkPipelineStageFlags2 stage,
        VkQueryPool pool, uint32_t query)
{
    (void)cmd;
    pthread_mutex_lock(&g_mock.lock);
    if (g_mock.ts_event_count < MAX_TS_EVENTS)
    {
        struct ts_event *ev = &g_mock.ts_events[g_mock.ts_event_count++];
        ev->seq = ++g_mock.seq;
        ev->is_draw = false;
        ev->stage = stage;
        ev->pool = pool;
        ev->query = query;
    }
    pthread_mutex_unlock(&g_mock.lock);
}

static void VKAPI_CALL mock_vkCmdCopyQueryPoolResults(VkCommandBuffer cmd, VkQueryPool pool,
        uint32_t firstQuery, uint32_t queryCount, VkBuffer dstBuffer, VkDeviceSize dstOffset,
        VkDeviceSize stride, VkQueryResultFlags flags)
{
    (void)cmd; (void)dstBuffer;
    pthread_mutex_lock(&g_mock.lock);
    g_mock.copy_query_calls++;
    g_mock.last_copy_query_pool = pool;
    g_mock.last_copy_first_query = firstQuery;
    g_mock.last_copy_query_count = queryCount;
    g_mock.last_copy_dst_offset = dstOffset;
    g_mock.last_copy_stride = stride;
    g_mock.last_copy_flags = flags;
    pthread_mutex_unlock(&g_mock.lock);
}

static void VKAPI_CALL mock_vkCmdPipelineBarrier2(VkCommandBuffer cmd, const VkDependencyInfo *pDep)
{
    (void)cmd; (void)pDep;
}

static void VKAPI_CALL mock_vkCmdBeginRendering(VkCommandBuffer cmd, const VkRenderingInfo *pInfo)
{
    (void)cmd; (void)pInfo;
}

static void VKAPI_CALL mock_vkCmdEndRendering(VkCommandBuffer cmd)
{
    (void)cmd;
}

static void VKAPI_CALL mock_vkCmdBindPipeline(VkCommandBuffer cmd, VkPipelineBindPoint bp, VkPipeline p)
{
    (void)cmd; (void)bp; (void)p;
}

static void VKAPI_CALL mock_vkCmdSetViewportWithCount(VkCommandBuffer cmd, uint32_t c, const VkViewport *v)
{
    (void)cmd; (void)c; (void)v;
}

static void VKAPI_CALL mock_vkCmdSetScissorWithCount(VkCommandBuffer cmd, uint32_t c, const VkRect2D *s)
{
    (void)cmd; (void)c; (void)s;
}

static void VKAPI_CALL mock_vkCmdSetPrimitiveTopology(VkCommandBuffer cmd, VkPrimitiveTopology t)
{
    (void)cmd; (void)t;
}

static void VKAPI_CALL mock_vkCmdDraw(VkCommandBuffer cmd, uint32_t vc, uint32_t ic, uint32_t fv, uint32_t fi)
{
    (void)cmd; (void)vc; (void)ic; (void)fv; (void)fi;
    pthread_mutex_lock(&g_mock.lock);
    if (g_mock.ts_event_count < MAX_TS_EVENTS)
    {
        struct ts_event *ev = &g_mock.ts_events[g_mock.ts_event_count++];
        ev->seq = ++g_mock.seq;
        ev->is_draw = true;
    }
    pthread_mutex_unlock(&g_mock.lock);
}

static VkResult VKAPI_CALL mock_vkQueueSubmit2(VkQueue queue, uint32_t submitCount,
        const VkSubmitInfo2 *pSubmits, VkFence fence)
{
    (void)fence;
    pthread_mutex_lock(&g_mock.lock);
    if (g_mock.queue_submit_calls < MAX_SUBMIT_RECORDS)
    {
        struct submit_record *rec = &g_mock.submits[g_mock.queue_submit_calls];
        uint32_t i;

        memset(rec, 0, sizeof(*rec));
        rec->queue = queue;
        rec->submit_count = submitCount;
        for (i = 0; i < submitCount && i < 4; i++)
        {
            const VkBaseInStructure *pnext;

            rec->cmd_counts[i] = pSubmits[i].commandBufferInfoCount;
            for (pnext = pSubmits[i].pNext; pnext; pnext = pnext->pNext)
            {
                if ((uint32_t)pnext->sType == BC250_SUBMIT_MARKERS_STYPE)
                {
                    const struct bc250_submit_markers_info *mi = (const struct bc250_submit_markers_info *)pnext;
                    rec->has_markers[i] = true;
                    rec->markers[i] = *mi;
                    if (mi->batched_marker_count > 0 && mi->batched_markers)
                    {
                        rec->first_rt_cmd_list[i] = mi->batched_markers[0].rt_command_list;
                        rec->first_seq_high[i] = mi->batched_markers[0].first_api_seq_high;
                        rec->first_seq_size[i] = mi->batched_markers[0].completed_seq_low_size;
                        if (mi->batched_markers[0].completed_seq_low &&
                                mi->batched_markers[0].completed_seq_low_size >= sizeof(uint32_t))
                            rec->first_seq_low_0[i] = mi->batched_markers[0].completed_seq_low[0];
                        if (mi->batched_markers[0].completed_seq_low &&
                                mi->batched_markers[0].completed_seq_low_size >= 2 * sizeof(uint32_t))
                            rec->first_seq_low_1[i] = mi->batched_markers[0].completed_seq_low[1];
                    }
                }
            }
        }
    }
    g_mock.queue_submit_calls++;
    pthread_mutex_unlock(&g_mock.lock);
    return VK_SUCCESS;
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
static struct vkd3d_queue g_direct_vk_queues[2];
static struct vkd3d_queue *g_direct_vk_queue_ptrs[2];
static struct vkd3d_queue g_copy_vk_queue;
static struct vkd3d_queue *g_copy_vk_queue_ptr;
static struct vkd3d_queue g_fallback_vk_queue;

static struct d3d12_device *create_mock_device(bool inline_queues)
{
    struct d3d12_device *device = calloc(1, sizeof(*device));
    unsigned int i;

    if (!g_mock.lock_init)
    {
        pthread_mutex_init(&g_mock.lock, NULL);
        g_mock.lock_init = true;
    }
    mock_reset_events();
    g_mock.next_handle = 0x5000u;

    device->refcount = 1;
    device->independent_device = true;
    device->vk_device = (VkDevice)(uintptr_t)0x1111u;
    device->inline_queues = inline_queues;
    device->inline_callbacks.pfn_bind_queue = mock_bind_queue;
    device->inline_callbacks.pfn_unbind_queue = mock_unbind_queue;

    device->device_info.properties2.properties.limits.maxFramebufferWidth = 16384;
    device->device_info.properties2.properties.limits.maxFramebufferHeight = 16384;
    device->device_info.properties2.properties.limits.maxFramebufferLayers = 2048;
    device->vk_info.device_limits = device->device_info.properties2.properties.limits;

    memset(&g_direct_qf, 0, sizeof(g_direct_qf));
    g_direct_qf.vk_family_index = 0;
    g_direct_qf.vk_queue_flags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
    g_direct_qf.queue_count = inline_queues ? 2 : 1;
    g_direct_vk_queue_ptrs[0] = &g_direct_vk_queues[0];
    g_direct_vk_queue_ptrs[1] = &g_direct_vk_queues[1];
    g_direct_qf.queues = g_direct_vk_queue_ptrs;
    device->queue_families[VKD3D_QUEUE_FAMILY_GRAPHICS] = &g_direct_qf;

    memset(&g_compute_qf, 0, sizeof(g_compute_qf));
    g_compute_qf.vk_family_index = 1;
    g_compute_qf.vk_queue_flags = VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
    device->queue_families[VKD3D_QUEUE_FAMILY_COMPUTE] = &g_compute_qf;

    memset(&g_copy_qf, 0, sizeof(g_copy_qf));
    g_copy_qf.vk_family_index = 2;
    g_copy_qf.vk_queue_flags = VK_QUEUE_TRANSFER_BIT;
    g_copy_qf.queue_count = 1;
    g_copy_vk_queue_ptr = &g_copy_vk_queue;
    g_copy_qf.queues = &g_copy_vk_queue_ptr;
    device->queue_families[VKD3D_QUEUE_FAMILY_TRANSFER] = &g_copy_qf;

    for (i = 0; i < 2; i++)
    {
        memset(&g_direct_vk_queues[i], 0, sizeof(g_direct_vk_queues[i]));
        pthread_mutex_init(&g_direct_vk_queues[i].mutex, NULL);
        pthread_mutex_init(&g_direct_vk_queues[i].command_queue_mutex, NULL);
        g_direct_vk_queues[i].vk_queue = (VkQueue)(uintptr_t)(0xA001u + i);
        g_direct_vk_queues[i].device = device;
        g_direct_vk_queues[i].vk_family_index = 0;
        g_direct_vk_queues[i].vk_queue_flags = g_direct_qf.vk_queue_flags;
        g_direct_vk_queues[i].submission_timeline = (VkSemaphore)(uintptr_t)(0xB001u + i);
    }

    memset(&g_copy_vk_queue, 0, sizeof(g_copy_vk_queue));
    pthread_mutex_init(&g_copy_vk_queue.mutex, NULL);
    pthread_mutex_init(&g_copy_vk_queue.command_queue_mutex, NULL);
    g_copy_vk_queue.vk_queue = (VkQueue)(uintptr_t)0xA010u;
    g_copy_vk_queue.device = device;
    g_copy_vk_queue.vk_family_index = 2;
    g_copy_vk_queue.vk_queue_flags = g_copy_qf.vk_queue_flags;
    g_copy_vk_queue.submission_timeline = (VkSemaphore)(uintptr_t)0xB010u;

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
    device->vk_procs.vkCreateQueryPool = mock_vkCreateQueryPool;
    device->vk_procs.vkDestroyQueryPool = mock_vkDestroyQueryPool;
    device->vk_procs.vkDestroyBuffer = mock_vkDestroyBuffer;
    device->vk_procs.vkResetQueryPool = mock_vkResetQueryPool;
    device->vk_procs.vkCmdResetQueryPool = mock_vkCmdResetQueryPool;
    device->vk_procs.vkCmdWriteTimestamp2 = mock_vkCmdWriteTimestamp2;
    device->vk_procs.vkCmdCopyQueryPoolResults = mock_vkCmdCopyQueryPoolResults;
    device->vk_procs.vkCmdPipelineBarrier2 = mock_vkCmdPipelineBarrier2;
    device->vk_procs.vkCmdBeginRendering = mock_vkCmdBeginRendering;
    device->vk_procs.vkCmdEndRendering = mock_vkCmdEndRendering;
    device->vk_procs.vkCmdBindPipeline = mock_vkCmdBindPipeline;
    device->vk_procs.vkCmdSetViewportWithCount = mock_vkCmdSetViewportWithCount;
    device->vk_procs.vkCmdSetScissorWithCount = mock_vkCmdSetScissorWithCount;
    device->vk_procs.vkCmdSetPrimitiveTopology = mock_vkCmdSetPrimitiveTopology;
    device->vk_procs.vkCmdSetPrimitiveRestartEnable = mock_vkCmdSetPrimitiveRestartEnable;
    device->vk_procs.vkCmdDraw = mock_vkCmdDraw;
    device->vk_procs.vkQueueSubmit2 = mock_vkQueueSubmit2;

    pthread_mutex_init(&device->mutex, NULL);
    pthread_mutex_init(&device->global_submission_mutex, NULL);
    pthread_mutex_init(&device->inline_mutex, NULL);
    pthread_mutex_init(&device->memory_transfers.mutex, NULL);
    vkd3d_private_store_init(&device->private_store);

    return device;
}

static void destroy_mock_device(struct d3d12_device *device)
{
    unsigned int i;

    vkd3d_free(device->inline_command_queues);
    vkd3d_private_store_destroy(&device->private_store);
    pthread_mutex_destroy(&device->memory_transfers.mutex);
    pthread_mutex_destroy(&device->inline_mutex);
    pthread_mutex_destroy(&device->global_submission_mutex);
    pthread_mutex_destroy(&device->mutex);
    pthread_mutex_destroy(&g_fallback_vk_queue.command_queue_mutex);
    pthread_mutex_destroy(&g_fallback_vk_queue.mutex);
    pthread_mutex_destroy(&g_copy_vk_queue.command_queue_mutex);
    pthread_mutex_destroy(&g_copy_vk_queue.mutex);
    for (i = 0; i < 2; i++)
    {
        vkd3d_free(g_direct_vk_queues[i].command_queues);
        pthread_mutex_destroy(&g_direct_vk_queues[i].command_queue_mutex);
        pthread_mutex_destroy(&g_direct_vk_queues[i].mutex);
    }
    vkd3d_free(g_copy_vk_queue.command_queues);
    free(device);
}

static struct d3d12_command_list *create_mock_list(struct d3d12_device *device,
        D3D12_COMMAND_LIST_TYPE type, struct d3d12_command_allocator **out_alloc)
{
    struct d3d12_command_allocator *alloc = NULL;
    struct d3d12_command_list *list = NULL;
    HRESULT hr;

    hr = d3d12_command_allocator_create(device, type, 0, &alloc);
    CHECK(SUCCEEDED(hr) && alloc != NULL, "allocator create(%d) failed: %08lx", (int)type, (unsigned long)hr);
    hr = d3d12_command_list_create(device, 0, type, &list);
    CHECK(SUCCEEDED(hr) && list != NULL, "list create(%d) failed: %08lx", (int)type, (unsigned long)hr);
    hr = ID3D12GraphicsCommandList10_Reset(&list->ID3D12GraphicsCommandList_iface,
            &alloc->ID3D12CommandAllocator_iface, NULL);
    CHECK(SUCCEEDED(hr), "list reset(%d) failed: %08lx", (int)type, (unsigned long)hr);
    *out_alloc = alloc;
    return list;
}

static struct d3d12_query_heap *create_mock_query_heap(struct d3d12_device *device,
        D3D12_QUERY_HEAP_TYPE type, UINT count)
{
    D3D12_QUERY_HEAP_DESC desc;
    struct d3d12_query_heap *heap = NULL;
    HRESULT hr;

    memset(&desc, 0, sizeof(desc));
    desc.Type = type;
    desc.Count = count;
    hr = d3d12_query_heap_create(device, &desc, 0, &heap);
    CHECK(SUCCEEDED(hr) && heap != NULL, "query_heap_create(%d, %u) failed: %08lx",
            (int)type, count, (unsigned long)hr);
    return heap;
}

static void test_abi_1_14_vs_1_15_table(const char *dll_path)
{
    HMODULE dll = LoadLibraryA(dll_path);
    PFN_BC250_VKD3D_ENGINE_GET_FUNCS get_funcs;
    BC250_VKD3D_ENGINE_FUNCS funcs;
    UINT32 k;
    bool tail_untouched;

    CHECK(dll != NULL, "LoadLibraryA(%s) failed (err=%lu)", dll_path, (unsigned long)GetLastError());
    if (!dll)
        return;

    get_funcs = (PFN_BC250_VKD3D_ENGINE_GET_FUNCS)(void *)GetProcAddress(dll, BC250_VKD3D_ENGINE_GET_FUNCS_NAME);
    CHECK(get_funcs != NULL, "GetProcAddress(%s) failed", BC250_VKD3D_ENGINE_GET_FUNCS_NAME);
    if (!get_funcs)
    {
        FreeLibrary(dll);
        return;
    }

    /* 1.14 caller with 1.15-sized struct: 1.15 entries MUST stay NULL. */
    memset(&funcs, 0xaa, sizeof(funcs));
    funcs.Size = sizeof(funcs);
    CHECK(get_funcs((1u << 16) | 14u, &funcs) == S_OK &&
            funcs.AbiVersion == BC250_VKD3D_ENGINE_ABI_VERSION &&
            funcs.QueryImagePlanes != NULL &&
            funcs.WriteTimestamp == NULL &&
            funcs.ExecuteBundleWithTimestamps == NULL &&
            funcs.ExecuteCommandListsWithMarkers == NULL,
            "ABI 1.14 caller must receive QueryImagePlanes and NULL for all three 1.15 entries");

    /* 1.15 caller with 1.14 Size: tail past BC250_VKD3D_ENGINE_FUNCS_SIZE_1_14 MUST remain untouched. */
    memset(&funcs, 0x5c, sizeof(funcs));
    funcs.Size = BC250_VKD3D_ENGINE_FUNCS_SIZE_1_14;
    CHECK(get_funcs((1u << 16) | 15u, &funcs) == S_OK &&
            funcs.Size == BC250_VKD3D_ENGINE_FUNCS_SIZE_1_14 &&
            funcs.QueryImagePlanes != NULL,
            "ABI 1.15 with 1.14 Size succeeds and fills up to QueryImagePlanes");
    tail_untouched = true;
    for (k = BC250_VKD3D_ENGINE_FUNCS_SIZE_1_14; k < sizeof(funcs); k++)
        tail_untouched &= (((const BYTE *)&funcs)[k] == 0x5c);
    CHECK(tail_untouched, "ABI 1.15 with 1.14 Size must not overwrite bytes past SIZE_1_14");

    /* 1.15 caller with full Size: all 3 1.15 entries MUST be populated, 1.16 entries MUST stay NULL. */
    memset(&funcs, 0xaa, sizeof(funcs));
    funcs.Size = sizeof(funcs);
    CHECK(get_funcs((1u << 16) | 15u, &funcs) == S_OK &&
            funcs.AbiVersion == BC250_VKD3D_ENGINE_ABI_VERSION &&
            funcs.WriteTimestamp != NULL &&
            funcs.ExecuteBundleWithTimestamps != NULL &&
            funcs.ExecuteCommandListsWithMarkers != NULL &&
            funcs.GetQueueSubmissionTimeline == NULL &&
            funcs.QueryQueueSubmissionState == NULL,
            "ABI 1.15 caller must receive 1.15 entries and NULL for 1.16 entries");

    /* 1.16 caller with 1.15 Size: tail past BC250_VKD3D_ENGINE_FUNCS_SIZE_1_15 MUST remain untouched. */
    memset(&funcs, 0x3d, sizeof(funcs));
    funcs.Size = BC250_VKD3D_ENGINE_FUNCS_SIZE_1_15;
    CHECK(get_funcs((1u << 16) | 16u, &funcs) == S_OK &&
            funcs.Size == BC250_VKD3D_ENGINE_FUNCS_SIZE_1_15 &&
            funcs.ExecuteCommandListsWithMarkers != NULL,
            "ABI 1.16 with 1.15 Size succeeds and fills up to ExecuteCommandListsWithMarkers");
    tail_untouched = true;
    for (k = BC250_VKD3D_ENGINE_FUNCS_SIZE_1_15; k < sizeof(funcs); k++)
        tail_untouched &= (((const BYTE *)&funcs)[k] == 0x3d);
    CHECK(tail_untouched, "ABI 1.16 with 1.15 Size must not overwrite bytes past SIZE_1_15");

    /* 1.16 caller with full Size: both 1.16 entries MUST be populated. */
    memset(&funcs, 0, sizeof(funcs));
    funcs.Size = sizeof(funcs);
    CHECK(get_funcs((1u << 16) | 16u, &funcs) == S_OK &&
            funcs.AbiVersion == BC250_VKD3D_ENGINE_ABI_VERSION &&
            funcs.GetQueueSubmissionTimeline != NULL &&
            funcs.QueryQueueSubmissionState != NULL,
            "ABI 1.16 caller must receive GetQueueSubmissionTimeline and QueryQueueSubmissionState");

    /* Direct export argument validation checks for 1.16 (no GPU). */
    if (funcs.GetQueueSubmissionTimeline && funcs.QueryQueueSubmissionState)
    {
        VkSemaphore sem = (VkSemaphore)(uintptr_t)0xdead;
        UINT64 val = 99u;
        CHECK(funcs.GetQueueSubmissionTimeline(NULL, &sem, &val) == E_INVALIDARG &&
                sem == VK_NULL_HANDLE && val == 0u,
                "Export GetQueueSubmissionTimeline(NULL queue) returns E_INVALIDARG and zeroes outputs");
        val = 77u;
        CHECK(funcs.QueryQueueSubmissionState(NULL, &val) == E_INVALIDARG && val == 0u,
                "Export QueryQueueSubmissionState(NULL queue) returns E_INVALIDARG and zeroes output");
    }

    /* Direct export argument validation checks (no GPU). */
    if (funcs.WriteTimestamp && funcs.ExecuteBundleWithTimestamps && funcs.ExecuteCommandListsWithMarkers)
    {
        BC250_VKD3D_SUBMIT_MARKERS bad_m;
        memset(&bad_m, 0, sizeof(bad_m));
        CHECK(funcs.WriteTimestamp(NULL, NULL, 0, TRUE) == E_INVALIDARG,
                "Export WriteTimestamp(NULL) must return E_INVALIDARG");
        CHECK(funcs.ExecuteBundleWithTimestamps(NULL, NULL, NULL, 0) == E_INVALIDARG,
                "Export ExecuteBundleWithTimestamps(NULL) must return E_INVALIDARG");
        CHECK(funcs.ExecuteCommandListsWithMarkers(NULL, 0, NULL, NULL) == E_INVALIDARG,
                "Export ExecuteCommandListsWithMarkers(NULL queue) must return E_INVALIDARG");
        bad_m.Size = sizeof(bad_m) - 4;
        CHECK(funcs.ExecuteCommandListsWithMarkers((void *)(uintptr_t)0x1, 1, NULL, &bad_m) == E_INVALIDARG,
                "Export ExecuteCommandListsWithMarkers(bad Size) must return E_INVALIDARG");
        bad_m.Size = sizeof(bad_m);
        bad_m.Reserved = 1;
        CHECK(funcs.ExecuteCommandListsWithMarkers((void *)(uintptr_t)0x1, 1, NULL, &bad_m) == E_INVALIDARG,
                "Export ExecuteCommandListsWithMarkers(Reserved != 0) must return E_INVALIDARG");
    }

    /* Future ABI (minor + 1) must fail with E_NOINTERFACE. */
    memset(&funcs, 0, sizeof(funcs));
    funcs.Size = sizeof(funcs);
    CHECK(get_funcs((BC250_VKD3D_ENGINE_ABI_MAJOR << 16) | (BC250_VKD3D_ENGINE_ABI_MINOR + 1u), &funcs) == E_NOINTERFACE,
            "Future ABI (minor + 1) must return E_NOINTERFACE");

    FreeLibrary(dll);
}

static void test_write_timestamp_direct_compute_copy(void)
{
    extern CONST_VTBL struct ID3D12Resource2Vtbl d3d12_resource_vtbl;
    struct d3d12_device *device = create_mock_device(true);
    struct d3d12_command_allocator *dir_alloc = NULL, *cmp_alloc = NULL, *cpy_alloc = NULL;
    struct d3d12_command_list *dir_list = create_mock_list(device, D3D12_COMMAND_LIST_TYPE_DIRECT, &dir_alloc);
    struct d3d12_command_list *cmp_list = create_mock_list(device, D3D12_COMMAND_LIST_TYPE_COMPUTE, &cmp_alloc);
    struct d3d12_command_list *cpy_list = create_mock_list(device, D3D12_COMMAND_LIST_TYPE_COPY, &cpy_alloc);
    struct d3d12_query_heap *ts_heap = create_mock_query_heap(device, D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 8);
    struct d3d12_query_heap *copy_ts_heap = create_mock_query_heap(device, D3D12_QUERY_HEAP_TYPE_COPY_QUEUE_TIMESTAMP, 8);
    struct d3d12_resource dst_buf;
    HRESULT hr;

    /* 1. DIRECT: ToP (0) and EoP (1). */
    mock_reset_events();
    hr = vkd3d_command_list_write_timestamp((ID3D12GraphicsCommandList *)&dir_list->ID3D12GraphicsCommandList_iface,
            &ts_heap->ID3D12QueryHeap_iface, 0, true);
    CHECK(hr == S_OK, "DIRECT WriteTimestamp(ToP) failed: %08lx", (unsigned long)hr);
    hr = vkd3d_command_list_write_timestamp((ID3D12GraphicsCommandList *)&dir_list->ID3D12GraphicsCommandList_iface,
            &ts_heap->ID3D12QueryHeap_iface, 1, false);
    CHECK(hr == S_OK, "DIRECT WriteTimestamp(EoP) failed: %08lx", (unsigned long)hr);
    CHECK(g_mock.ts_event_count == 2 &&
            g_mock.ts_events[0].stage == VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT &&
            g_mock.ts_events[0].pool == ts_heap->vk_query_pool && g_mock.ts_events[0].query == 0 &&
            g_mock.ts_events[1].stage == VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT &&
            g_mock.ts_events[1].pool == ts_heap->vk_query_pool && g_mock.ts_events[1].query == 1,
            "DIRECT WriteTimestamp emitted wrong stage/slot (count=%u, s0=%#llx q0=%u, s1=%#llx q1=%u)",
            g_mock.ts_event_count, (unsigned long long)g_mock.ts_events[0].stage, g_mock.ts_events[0].query,
            (unsigned long long)g_mock.ts_events[1].stage, g_mock.ts_events[1].query);
    CHECK(g_mock.reset_pool_calls == 0, "First writes to slots 0,1 must hoist resets instead of inline reset");

    /* Writing same slot 0 again triggers inline vkCmdResetQueryPool. */
    hr = vkd3d_command_list_write_timestamp((ID3D12GraphicsCommandList *)&dir_list->ID3D12GraphicsCommandList_iface,
            &ts_heap->ID3D12QueryHeap_iface, 0, true);
    CHECK(hr == S_OK && g_mock.reset_pool_calls == 1,
            "Second write to same slot 0 must emit inline vkCmdResetQueryPool (calls=%u)", g_mock.reset_pool_calls);

    /* 2. COMPUTE: ToP (2) and EoP (3). */
    mock_reset_events();
    hr = vkd3d_command_list_write_timestamp((ID3D12GraphicsCommandList *)&cmp_list->ID3D12GraphicsCommandList_iface,
            &ts_heap->ID3D12QueryHeap_iface, 2, true);
    CHECK(hr == S_OK, "COMPUTE WriteTimestamp(ToP) failed: %08lx", (unsigned long)hr);
    hr = vkd3d_command_list_write_timestamp((ID3D12GraphicsCommandList *)&cmp_list->ID3D12GraphicsCommandList_iface,
            &ts_heap->ID3D12QueryHeap_iface, 3, false);
    CHECK(hr == S_OK, "COMPUTE WriteTimestamp(EoP) failed: %08lx", (unsigned long)hr);
    CHECK(g_mock.ts_event_count == 2 &&
            g_mock.ts_events[0].stage == VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT && g_mock.ts_events[0].query == 2 &&
            g_mock.ts_events[1].stage == VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT && g_mock.ts_events[1].query == 3,
            "COMPUTE WriteTimestamp emitted wrong stage/slot");

    /* 3. COPY: COPY_QUEUE_TIMESTAMP ToP (0), EoP (1), and ResolveQueryData raw 64-bit WAIT. */
    mock_reset_events();
    hr = vkd3d_command_list_write_timestamp((ID3D12GraphicsCommandList *)&cpy_list->ID3D12GraphicsCommandList_iface,
            &copy_ts_heap->ID3D12QueryHeap_iface, 0, true);
    CHECK(hr == S_OK, "COPY WriteTimestamp(ToP) failed: %08lx", (unsigned long)hr);
    hr = vkd3d_command_list_write_timestamp((ID3D12GraphicsCommandList *)&cpy_list->ID3D12GraphicsCommandList_iface,
            &copy_ts_heap->ID3D12QueryHeap_iface, 1, false);
    CHECK(hr == S_OK, "COPY WriteTimestamp(EoP) failed: %08lx", (unsigned long)hr);
    CHECK(g_mock.ts_event_count == 2 &&
            g_mock.ts_events[0].stage == VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT &&
            g_mock.ts_events[0].pool == copy_ts_heap->vk_query_pool && g_mock.ts_events[0].query == 0 &&
            g_mock.ts_events[1].stage == VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT &&
            g_mock.ts_events[1].pool == copy_ts_heap->vk_query_pool && g_mock.ts_events[1].query == 1,
            "COPY WriteTimestamp emitted wrong stage/pool/slot");

    memset(&dst_buf, 0, sizeof(dst_buf));
    dst_buf.ID3D12Resource_iface.lpVtbl = &d3d12_resource_vtbl;
    dst_buf.desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    dst_buf.desc.Width = 4096;
    dst_buf.res.vk_buffer = (VkBuffer)(uintptr_t)0x6001u;
    dst_buf.mem.offset = 0x100u;

    ID3D12GraphicsCommandList10_ResolveQueryData(&cpy_list->ID3D12GraphicsCommandList_iface,
            &copy_ts_heap->ID3D12QueryHeap_iface, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2,
            (ID3D12Resource *)&dst_buf.ID3D12Resource_iface, 16);
    CHECK(g_mock.copy_query_calls == 1 &&
            g_mock.last_copy_query_pool == copy_ts_heap->vk_query_pool &&
            g_mock.last_copy_first_query == 0 && g_mock.last_copy_query_count == 2 &&
            g_mock.last_copy_dst_offset == 0x110u && g_mock.last_copy_stride == sizeof(uint64_t) &&
            g_mock.last_copy_flags == (VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT),
            "COPY ResolveQueryData must emit 64-bit WAIT CopyQueryPoolResults");

    /* 4. Validation errors: mismatched heap types, OOB index, NULL heap on non-bundle, closed list. */
    CHECK(vkd3d_command_list_write_timestamp((ID3D12GraphicsCommandList *)&dir_list->ID3D12GraphicsCommandList_iface,
            &copy_ts_heap->ID3D12QueryHeap_iface, 0, true) == E_INVALIDARG,
            "DIRECT with COPY_QUEUE_TIMESTAMP heap must return E_INVALIDARG");
    CHECK(vkd3d_command_list_write_timestamp((ID3D12GraphicsCommandList *)&cpy_list->ID3D12GraphicsCommandList_iface,
            &ts_heap->ID3D12QueryHeap_iface, 0, true) == E_INVALIDARG,
            "COPY with TIMESTAMP heap must return E_INVALIDARG");
    CHECK(vkd3d_command_list_write_timestamp((ID3D12GraphicsCommandList *)&dir_list->ID3D12GraphicsCommandList_iface,
            &ts_heap->ID3D12QueryHeap_iface, 8, true) == E_INVALIDARG,
            "OOB index must return E_INVALIDARG");
    CHECK(vkd3d_command_list_write_timestamp((ID3D12GraphicsCommandList *)&dir_list->ID3D12GraphicsCommandList_iface,
            NULL, 0, true) == E_INVALIDARG,
            "NULL queryHeap on DIRECT list must return E_INVALIDARG");

    ID3D12GraphicsCommandList10_Close(&dir_list->ID3D12GraphicsCommandList_iface);
    CHECK(vkd3d_command_list_write_timestamp((ID3D12GraphicsCommandList *)&dir_list->ID3D12GraphicsCommandList_iface,
            &ts_heap->ID3D12QueryHeap_iface, 0, true) == E_INVALIDARG,
            "Closed DIRECT list must return E_INVALIDARG");

    ID3D12QueryHeap_Release(&copy_ts_heap->ID3D12QueryHeap_iface);
    ID3D12QueryHeap_Release(&ts_heap->ID3D12QueryHeap_iface);
    ID3D12GraphicsCommandList10_Release(&cpy_list->ID3D12GraphicsCommandList_iface);
    ID3D12GraphicsCommandList10_Release(&cmp_list->ID3D12GraphicsCommandList_iface);
    ID3D12GraphicsCommandList10_Release(&dir_list->ID3D12GraphicsCommandList_iface);
    ID3D12CommandAllocator_Release(&cpy_alloc->ID3D12CommandAllocator_iface);
    ID3D12CommandAllocator_Release(&cmp_alloc->ID3D12CommandAllocator_iface);
    ID3D12CommandAllocator_Release(&dir_alloc->ID3D12CommandAllocator_iface);
    destroy_mock_device(device);
}

static void test_bundle_timestamp_replay(void)
{
    extern CONST_VTBL struct ID3D12PipelineStateVtbl d3d12_pipeline_state_vtbl;
    struct d3d12_device *device = create_mock_device(true);
    struct d3d12_command_allocator *parent_alloc = NULL;
    struct d3d12_command_list *parent = create_mock_list(device, D3D12_COMMAND_LIST_TYPE_DIRECT, &parent_alloc);
    struct d3d12_bundle_allocator *bundle_alloc = NULL;
    struct d3d12_bundle *bundle = NULL;
    struct d3d12_query_heap *ts_heap = create_mock_query_heap(device, D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 32);
    struct d3d12_pipeline_state pso;
    HRESULT hr;

    memset(&pso, 0, sizeof(pso));
    pso.ID3D12PipelineState_iface.lpVtbl = &d3d12_pipeline_state_vtbl;
    pso.device = device;
    pso.pipeline_type = VKD3D_PIPELINE_TYPE_GRAPHICS;
    pso.graphics.pipeline = (VkPipeline)(uintptr_t)0x9001u;
    pso.graphics.stage_flags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    pso.graphics.ms_desc.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    pso.graphics.pipeline_dynamic_states = VKD3D_DYNAMIC_STATE_VIEWPORT |
            VKD3D_DYNAMIC_STATE_SCISSOR | VKD3D_DYNAMIC_STATE_TOPOLOGY;

    hr = d3d12_bundle_allocator_create(device, &bundle_alloc);
    CHECK(SUCCEEDED(hr) && bundle_alloc != NULL, "bundle_allocator_create failed");
    hr = d3d12_bundle_create(device, 0, D3D12_COMMAND_LIST_TYPE_BUNDLE, &bundle);
    CHECK(SUCCEEDED(hr) && bundle != NULL, "bundle_create failed");
    hr = ID3D12GraphicsCommandList10_Reset(&bundle->ID3D12GraphicsCommandList_iface,
            &bundle_alloc->ID3D12CommandAllocator_iface, NULL);
    CHECK(SUCCEEDED(hr), "bundle reset failed");

    /* Bundle with non-NULL queryHeap must fail. */
    CHECK(vkd3d_command_list_write_timestamp((ID3D12GraphicsCommandList *)&bundle->ID3D12GraphicsCommandList_iface,
            &ts_heap->ID3D12QueryHeap_iface, 0, true) == E_INVALIDARG,
            "BUNDLE WriteTimestamp with non-NULL queryHeap must return E_INVALIDARG");

    /* Record 2 marked ops inside the bundle: [ToP(0), Draw, EoP(1), ToP(2), Draw, EoP(3)]. */
    CHECK(vkd3d_command_list_write_timestamp((ID3D12GraphicsCommandList *)&bundle->ID3D12GraphicsCommandList_iface,
            NULL, 0, true) == S_OK, "bundle ToP(0)");
    ID3D12GraphicsCommandList10_DrawInstanced(&bundle->ID3D12GraphicsCommandList_iface, 3, 1, 0, 0);
    CHECK(vkd3d_command_list_write_timestamp((ID3D12GraphicsCommandList *)&bundle->ID3D12GraphicsCommandList_iface,
            NULL, 1, false) == S_OK, "bundle EoP(1)");
    CHECK(vkd3d_command_list_write_timestamp((ID3D12GraphicsCommandList *)&bundle->ID3D12GraphicsCommandList_iface,
            NULL, 2, true) == S_OK, "bundle ToP(2)");
    ID3D12GraphicsCommandList10_DrawInstanced(&bundle->ID3D12GraphicsCommandList_iface, 6, 1, 0, 0);
    CHECK(vkd3d_command_list_write_timestamp((ID3D12GraphicsCommandList *)&bundle->ID3D12GraphicsCommandList_iface,
            NULL, 3, false) == S_OK, "bundle EoP(3)");

    /* Executing still-recording bundle must fail. */
    CHECK(vkd3d_command_list_execute_bundle_with_timestamps(
            (ID3D12GraphicsCommandList *)&parent->ID3D12GraphicsCommandList_iface,
            (ID3D12GraphicsCommandList *)&bundle->ID3D12GraphicsCommandList_iface,
            &ts_heap->ID3D12QueryHeap_iface, 10) == E_INVALIDARG,
            "ExecuteBundleWithTimestamps on recording bundle must return E_INVALIDARG");

    hr = ID3D12GraphicsCommandList10_Close(&bundle->ID3D12GraphicsCommandList_iface);
    CHECK(SUCCEEDED(hr), "bundle close failed");

    /* Set up graphics PSO & topology on parent so draws record vkCmdDraw. */
    ID3D12GraphicsCommandList10_SetPipelineState(&parent->ID3D12GraphicsCommandList_iface,
            &pso.ID3D12PipelineState_iface);
    ID3D12GraphicsCommandList10_IASetPrimitiveTopology(&parent->ID3D12GraphicsCommandList_iface,
            D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

    /* Replay bundle TWICE at baseSlot = 10 and baseSlot = 20. */
    mock_reset_events();
    hr = vkd3d_command_list_execute_bundle_with_timestamps(
            (ID3D12GraphicsCommandList *)&parent->ID3D12GraphicsCommandList_iface,
            (ID3D12GraphicsCommandList *)&bundle->ID3D12GraphicsCommandList_iface,
            &ts_heap->ID3D12QueryHeap_iface, 10);
    CHECK(hr == S_OK, "ExecuteBundleWithTimestamps(base=10) failed: %08lx", (unsigned long)hr);
    hr = vkd3d_command_list_execute_bundle_with_timestamps(
            (ID3D12GraphicsCommandList *)&parent->ID3D12GraphicsCommandList_iface,
            (ID3D12GraphicsCommandList *)&bundle->ID3D12GraphicsCommandList_iface,
            &ts_heap->ID3D12QueryHeap_iface, 20);
    CHECK(hr == S_OK, "ExecuteBundleWithTimestamps(base=20) failed: %08lx", (unsigned long)hr);

    /* Expected 12 events: [ToP(10), Draw, EoP(11), ToP(12), Draw, EoP(13), ToP(20), Draw, EoP(21), ToP(22), Draw, EoP(23)]. */
    CHECK(g_mock.ts_event_count == 12, "Expected 12 interleaved bundle events, got %u", g_mock.ts_event_count);
    if (g_mock.ts_event_count == 12)
    {
        CHECK(!g_mock.ts_events[0].is_draw && g_mock.ts_events[0].stage == VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT &&
                g_mock.ts_events[0].query == 10 &&
                g_mock.ts_events[1].is_draw &&
                !g_mock.ts_events[2].is_draw && g_mock.ts_events[2].stage == VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT &&
                g_mock.ts_events[2].query == 11 &&
                !g_mock.ts_events[3].is_draw && g_mock.ts_events[3].stage == VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT &&
                g_mock.ts_events[3].query == 12 &&
                g_mock.ts_events[4].is_draw &&
                !g_mock.ts_events[5].is_draw && g_mock.ts_events[5].stage == VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT &&
                g_mock.ts_events[5].query == 13,
                "First bundle replay (base=10) timestamp/draw ordering mismatch");
        CHECK(!g_mock.ts_events[6].is_draw && g_mock.ts_events[6].stage == VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT &&
                g_mock.ts_events[6].query == 20 &&
                g_mock.ts_events[7].is_draw &&
                !g_mock.ts_events[8].is_draw && g_mock.ts_events[8].stage == VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT &&
                g_mock.ts_events[8].query == 21 &&
                !g_mock.ts_events[9].is_draw && g_mock.ts_events[9].stage == VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT &&
                g_mock.ts_events[9].query == 22 &&
                g_mock.ts_events[10].is_draw &&
                !g_mock.ts_events[11].is_draw && g_mock.ts_events[11].stage == VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT &&
                g_mock.ts_events[11].query == 23,
                "Second bundle replay (base=20) timestamp/draw ordering mismatch");
    }

    /* Ordinary ExecuteBundle must skip all recorded timestamp ops and still replay draws. */
    mock_reset_events();
    ID3D12GraphicsCommandList10_ExecuteBundle(&parent->ID3D12GraphicsCommandList_iface,
            (ID3D12GraphicsCommandList *)&bundle->ID3D12GraphicsCommandList_iface);
    CHECK(g_mock.ts_event_count == 2 && g_mock.ts_events[0].is_draw && g_mock.ts_events[1].is_draw,
            "Ordinary ExecuteBundle must replay 2 draws and emit 0 timestamps (events=%u)", g_mock.ts_event_count);

    /* ExecuteBundleWithTimestamps with NULL parentQueryHeap also skips timestamps cleanly. */
    mock_reset_events();
    hr = vkd3d_command_list_execute_bundle_with_timestamps(
            (ID3D12GraphicsCommandList *)&parent->ID3D12GraphicsCommandList_iface,
            (ID3D12GraphicsCommandList *)&bundle->ID3D12GraphicsCommandList_iface, NULL, 0);
    CHECK(hr == S_OK && g_mock.ts_event_count == 2 && g_mock.ts_events[0].is_draw && g_mock.ts_events[1].is_draw,
            "ExecuteBundleWithTimestamps(NULL heap) must replay 2 draws and emit 0 timestamps");

    /* Out-of-bounds baseSlot + relSlot (heap count 32, baseSlot = 30 -> slots 30,31 valid, 32,33 skipped). */
    mock_reset_events();
    hr = vkd3d_command_list_execute_bundle_with_timestamps(
            (ID3D12GraphicsCommandList *)&parent->ID3D12GraphicsCommandList_iface,
            (ID3D12GraphicsCommandList *)&bundle->ID3D12GraphicsCommandList_iface,
            &ts_heap->ID3D12QueryHeap_iface, 30);
    CHECK(hr == S_OK && g_mock.ts_event_count == 4 &&
            !g_mock.ts_events[0].is_draw && g_mock.ts_events[0].query == 30 &&
            g_mock.ts_events[1].is_draw &&
            !g_mock.ts_events[2].is_draw && g_mock.ts_events[2].query == 31 &&
            g_mock.ts_events[3].is_draw,
            "OOB bundle timestamp slots must be safely skipped without OOB GPU writes (events=%u)",
            g_mock.ts_event_count);

    ID3D12QueryHeap_Release(&ts_heap->ID3D12QueryHeap_iface);
    ID3D12GraphicsCommandList10_Release(&bundle->ID3D12GraphicsCommandList_iface);
    ID3D12CommandAllocator_Release(&bundle_alloc->ID3D12CommandAllocator_iface);
    ID3D12GraphicsCommandList10_Release(&parent->ID3D12GraphicsCommandList_iface);
    ID3D12CommandAllocator_Release(&parent_alloc->ID3D12CommandAllocator_iface);
    destroy_mock_device(device);
}

static void test_execute_command_lists_inline_and_r1(void)
{
    struct d3d12_device *device = create_mock_device(true);
    D3D12_COMMAND_QUEUE_DESC qdesc;
    struct d3d12_command_queue *dir_queue = NULL;
    struct d3d12_command_queue *cpy_queue = NULL;
    struct d3d12_command_allocator *allocs[6] = {0};
    struct d3d12_command_list *lists[6] = {0};
    ID3D12CommandList *ifaces[6] = {0};
    struct d3d12_command_allocator *cpy_alloc = NULL;
    struct d3d12_command_list *cpy_list = NULL;
    ID3D12CommandList *cpy_iface = NULL;
    uint32_t seq_low[2] = { 101, 102 };
    uint32_t header_seq = 0;
    struct bc250_submit_batched_marker bm;
    struct bc250_submit_markers_info markers;
    struct d3d12_query_heap *init_heap;
    unsigned int i;
    HRESULT hr;

    memset(&qdesc, 0, sizeof(qdesc));
    qdesc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    hr = d3d12_command_queue_create_inline(device, &qdesc, (void *)(uintptr_t)0x1, &dir_queue);
    CHECK(SUCCEEDED(hr) && dir_queue != NULL, "create_inline DIRECT queue failed: %08lx", (unsigned long)hr);

    qdesc.Type = D3D12_COMMAND_LIST_TYPE_COPY;
    hr = d3d12_command_queue_create_inline(device, &qdesc, (void *)(uintptr_t)0x2, &cpy_queue);
    CHECK(SUCCEEDED(hr) && cpy_queue != NULL, "create_inline COPY queue failed: %08lx", (unsigned long)hr);

    for (i = 0; i < 6; i++)
    {
        lists[i] = create_mock_list(device, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocs[i]);
        lists[i]->cmd.estimated_cost = VKD3D_COMMAND_COST_MERGE_THRESHOLD;
        hr = ID3D12GraphicsCommandList10_Close(&lists[i]->ID3D12GraphicsCommandList_iface);
        CHECK(SUCCEEDED(hr), "close list[%u]", i);
        ifaces[i] = (ID3D12CommandList *)&lists[i]->ID3D12GraphicsCommandList_iface;
    }

    memset(&bm, 0, sizeof(bm));
    bm.rt_command_list = (void *)(uintptr_t)0xCAFE0001u;
    bm.completed_seq_low = seq_low;
    bm.first_api_seq_high = 7u;
    bm.completed_seq_low_size = sizeof(seq_low);

    memset(&markers, 0, sizeof(markers));
    markers.sType = BC250_SUBMIT_MARKERS_STYPE;
    markers.pNext = NULL;
    markers.version = BC250_SUBMIT_MARKERS_VERSION;
    markers.size = sizeof(markers);
    markers.marker_log_type = BC250_VKD3D_MARKER_LOG_TYPE_BATCHED;
    markers.batched_marker_count = 1;
    markers.batched_markers = &bm;
    markers.history_memory = (VkDeviceMemory)(uintptr_t)0xD00D0001ull;
    markers.history_header_seq = &header_seq;

    /* 1. Inline annotated 6-list submit -> 1 VkSubmitInfo2 with all 6 cmd buffers + exact markers pNext. */
    mock_reset_events();
    hr = vkd3d_command_queue_execute_command_lists_with_markers(&dir_queue->ID3D12CommandQueue_iface,
            6, ifaces, &markers);
    CHECK(hr == S_OK, "ExecuteCommandListsWithMarkers(6 lists) failed: %08lx", (unsigned long)hr);
    CHECK(g_mock.queue_submit_calls == 1 &&
            g_mock.submits[0].submit_count == 1 &&
            g_mock.submits[0].cmd_counts[0] == 6 &&
            g_mock.submits[0].has_markers[0] &&
            g_mock.submits[0].markers[0].sType == BC250_SUBMIT_MARKERS_STYPE &&
            g_mock.submits[0].markers[0].version == BC250_SUBMIT_MARKERS_VERSION &&
            g_mock.submits[0].markers[0].size == sizeof(markers) &&
            g_mock.submits[0].markers[0].marker_log_type == BC250_VKD3D_MARKER_LOG_TYPE_BATCHED &&
            g_mock.submits[0].markers[0].batched_marker_count == 1 &&
            g_mock.submits[0].markers[0].batched_markers == &bm &&
            g_mock.submits[0].markers[0].history_memory == markers.history_memory &&
            g_mock.submits[0].markers[0].history_header_seq == &header_seq,
            "Annotated 6-list inline submit must produce 1 VkSubmitInfo2 with 6 cmd bufs and exact markers pNext "
            "(calls=%u, count=%u, cmds=%u, has=%d)",
            g_mock.queue_submit_calls, g_mock.submits[0].submit_count,
            g_mock.submits[0].cmd_counts[0], (int)g_mock.submits[0].has_markers[0]);

    /* 2. Optional init transition_cmd stays its own UNANNOTATED VkSubmitInfo2[0] before annotated work submit[1]. */
    init_heap = create_mock_query_heap(device, D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 4);
    lists[0]->init_transitions = vkd3d_calloc(1, sizeof(*lists[0]->init_transitions));
    lists[0]->init_transitions_count = 1;
    lists[0]->init_transitions_size = 1;
    lists[0]->init_transitions[0].type = VKD3D_INITIAL_TRANSITION_TYPE_QUERY_HEAP;
    lists[0]->init_transitions[0].query_heap = init_heap;
    ID3D12QueryHeap_AddRef(&init_heap->ID3D12QueryHeap_iface);

    mock_reset_events();
    hr = vkd3d_command_queue_execute_command_lists_with_markers(&dir_queue->ID3D12CommandQueue_iface,
            6, ifaces, &markers);
    CHECK(hr == S_OK && g_mock.queue_submit_calls == 1 &&
            g_mock.submits[0].submit_count == 2 &&
            g_mock.submits[0].cmd_counts[0] == 1 && !g_mock.submits[0].has_markers[0] &&
            g_mock.submits[0].cmd_counts[1] == 6 && g_mock.submits[0].has_markers[1],
            "Optional transition_cmd must be unannotated submit[0], all 6 lists in annotated submit[1] "
            "(calls=%u count=%u s0_cmds=%u s0_has=%d s1_cmds=%u s1_has=%d)",
            g_mock.queue_submit_calls, g_mock.submits[0].submit_count,
            g_mock.submits[0].cmd_counts[0], (int)g_mock.submits[0].has_markers[0],
            g_mock.submits[0].cmd_counts[1], (int)g_mock.submits[0].has_markers[1]);
    ID3D12QueryHeap_Release(&init_heap->ID3D12QueryHeap_iface);

    /* 3a. Refusal Rule R1 (fallback-queue command buffer, no transition_cmd): drops annotation cleanly. */
    cpy_list = create_mock_list(device, D3D12_COMMAND_LIST_TYPE_COPY, &cpy_alloc);
    cpy_list->cmd.iterations[0].estimated_cost = 1;
    cpy_list->cmd.iterations[1].vk_command_buffer = (VkCommandBuffer)(uintptr_t)(g_mock.next_handle++);
    cpy_list->cmd.iterations[1].fallback = true;
    cpy_list->cmd.iterations[1].estimated_cost = 1;
    cpy_list->cmd.iteration_count = 2;
    cpy_list->is_recording = false;
    cpy_list->submit_allocator = cpy_alloc;
    cpy_iface = (ID3D12CommandList *)&cpy_list->ID3D12GraphicsCommandList_iface;

    mock_reset_events();
    hr = vkd3d_command_queue_execute_command_lists_with_markers(&cpy_queue->ID3D12CommandQueue_iface,
            1, &cpy_iface, &markers);
    CHECK(hr == S_OK && g_mock.queue_submit_calls >= 2,
            "R1 fallback-cmd submit must still execute via ordinary path (hr=%08lx, calls=%u)",
            (unsigned long)hr, g_mock.queue_submit_calls);
    {
        bool any_markers = false;
        for (i = 0; i < g_mock.queue_submit_calls && i < MAX_SUBMIT_RECORDS; i++)
        {
            uint32_t s;
            for (s = 0; s < g_mock.submits[i].submit_count && s < 4; s++)
                any_markers |= g_mock.submits[i].has_markers[s];
        }
        CHECK(!any_markers, "R1 fallback-cmd refusal must drop BC250_SUBMIT_MARKERS_STYPE from ALL submits");
    }

    /* 3b. Refusal Rule R1 (serialized cross-queue transition_cmd): drops annotation cleanly. */
    init_heap = create_mock_query_heap(device, D3D12_QUERY_HEAP_TYPE_COPY_QUEUE_TIMESTAMP, 4);
    cpy_list->init_transitions = vkd3d_calloc(1, sizeof(*cpy_list->init_transitions));
    cpy_list->init_transitions_count = 1;
    cpy_list->init_transitions_size = 1;
    cpy_list->init_transitions[0].type = VKD3D_INITIAL_TRANSITION_TYPE_QUERY_HEAP;
    cpy_list->init_transitions[0].query_heap = init_heap;
    ID3D12QueryHeap_AddRef(&init_heap->ID3D12QueryHeap_iface);

    mock_reset_events();
    hr = vkd3d_command_queue_execute_command_lists_with_markers(&cpy_queue->ID3D12CommandQueue_iface,
            1, &cpy_iface, &markers);
    CHECK(hr == S_OK && g_mock.queue_submit_calls >= 3,
            "R1 serialized-transition submit must execute all 3 split submits (hr=%08lx, calls=%u)",
            (unsigned long)hr, g_mock.queue_submit_calls);
    {
        bool any_markers = false;
        for (i = 0; i < g_mock.queue_submit_calls && i < MAX_SUBMIT_RECORDS; i++)
        {
            uint32_t s;
            for (s = 0; s < g_mock.submits[i].submit_count && s < 4; s++)
                any_markers |= g_mock.submits[i].has_markers[s];
        }
        CHECK(!any_markers, "R1 serialized-transition refusal must drop BC250_SUBMIT_MARKERS_STYPE from ALL submits");
    }
    ID3D12QueryHeap_Release(&init_heap->ID3D12QueryHeap_iface);

    /* 4. markers == NULL behaves identically to ordinary ExecuteCommandLists (no markers pNext). */
    mock_reset_events();
    hr = vkd3d_command_queue_execute_command_lists_with_markers(&dir_queue->ID3D12CommandQueue_iface,
            1, &ifaces[1], NULL);
    CHECK(hr == S_OK && g_mock.queue_submit_calls == 1 && !g_mock.submits[0].has_markers[0],
            "markers == NULL must submit unannotated");

    /* 5. Invalid markers validation -> E_INVALIDARG without submitting. */
    {
        struct bc250_submit_markers_info bad = markers;
        struct bc250_submit_batched_marker bad_bm = bm;

        mock_reset_events();
        bad.marker_log_type = 99u;
        CHECK(vkd3d_command_queue_execute_command_lists_with_markers(&dir_queue->ID3D12CommandQueue_iface,
                1, &ifaces[1], &bad) == E_INVALIDARG && g_mock.queue_submit_calls == 0,
                "Invalid marker_log_type must return E_INVALIDARG without submitting");

        bad = markers;
        bad.batched_marker_count = 0;
        CHECK(vkd3d_command_queue_execute_command_lists_with_markers(&dir_queue->ID3D12CommandQueue_iface,
                1, &ifaces[1], &bad) == E_INVALIDARG && g_mock.queue_submit_calls == 0,
                "BATCHED with 0 count must return E_INVALIDARG");

        bad = markers;
        bad_bm = bm;
        bad_bm.rt_command_list = NULL;
        bad.batched_markers = &bad_bm;
        CHECK(vkd3d_command_queue_execute_command_lists_with_markers(&dir_queue->ID3D12CommandQueue_iface,
                1, &ifaces[1], &bad) == E_INVALIDARG && g_mock.queue_submit_calls == 0,
                "BATCHED entry with NULL rt_command_list must return E_INVALIDARG");

        bad = markers;
        bad_bm = bm;
        bad_bm.completed_seq_low_size = 6;
        bad.batched_markers = &bad_bm;
        CHECK(vkd3d_command_queue_execute_command_lists_with_markers(&dir_queue->ID3D12CommandQueue_iface,
                1, &ifaces[1], &bad) == E_INVALIDARG && g_mock.queue_submit_calls == 0,
                "BATCHED entry with non-multiple-of-4 size must return E_INVALIDARG");

        bad = markers;
        bad.history_memory = VK_NULL_HANDLE;
        CHECK(vkd3d_command_queue_execute_command_lists_with_markers(&dir_queue->ID3D12CommandQueue_iface,
                1, &ifaces[1], &bad) == E_INVALIDARG && g_mock.queue_submit_calls == 0,
                "Non-NULL history_header_seq with NULL history_memory must return E_INVALIDARG");

        CHECK(vkd3d_command_queue_execute_command_lists_with_markers(&dir_queue->ID3D12CommandQueue_iface,
                0, NULL, &markers) == E_INVALIDARG && g_mock.queue_submit_calls == 0,
                "0 command lists with non-NULL markers must return E_INVALIDARG");
    }

    ID3D12CommandQueue_Release(&cpy_queue->ID3D12CommandQueue_iface);
    ID3D12CommandQueue_Release(&dir_queue->ID3D12CommandQueue_iface);
    ID3D12GraphicsCommandList10_Release(&cpy_list->ID3D12GraphicsCommandList_iface);
    ID3D12CommandAllocator_Release(&cpy_alloc->ID3D12CommandAllocator_iface);
    for (i = 0; i < 6; i++)
    {
        ID3D12GraphicsCommandList10_Release(&lists[i]->ID3D12GraphicsCommandList_iface);
        ID3D12CommandAllocator_Release(&allocs[i]->ID3D12CommandAllocator_iface);
    }
    destroy_mock_device(device);
}

static void wait_queue_drained(struct d3d12_command_queue *q)
{
    unsigned int spins = 0;
    while (vkd3d_atomic_uint32_load_explicit(&q->inflight_submissions, vkd3d_memory_order_acquire) != 0 &&
            spins < 5000)
    {
        Sleep(1);
        spins++;
    }
}

/* Proves No-Split Rule actually suppresses active stagger_submissions in threaded queue mode
 * AND verifies deep-copied markers survive immediate caller stack mutation. */
static void test_no_split_stagger_and_deep_copy(void)
{
    struct d3d12_device *device = create_mock_device(false);
    D3D12_COMMAND_QUEUE_DESC qdesc;
    struct d3d12_command_queue *dir_queue = NULL;
    struct d3d12_command_queue *peer_queue = NULL;
    struct d3d12_command_allocator *allocs[6] = {0};
    struct d3d12_command_list *lists[6] = {0};
    ID3D12CommandList *ifaces[6] = {0};
    uint32_t seq_low[2] = { 0x11223344u, 0x55667788u };
    uint32_t header_seq = 0;
    struct bc250_submit_batched_marker bm;
    struct bc250_submit_markers_info markers;
    unsigned int i;
    HRESULT hr;

    memset(&qdesc, 0, sizeof(qdesc));
    qdesc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    qdesc.Priority = D3D12_COMMAND_QUEUE_PRIORITY_NORMAL;
    hr = d3d12_command_queue_create(device, &qdesc, VK_QUEUE_FAMILY_IGNORED, &dir_queue);
    CHECK(SUCCEEDED(hr) && dir_queue != NULL, "create threaded DIRECT queue failed: %08lx", (unsigned long)hr);

    qdesc.Priority = D3D12_COMMAND_QUEUE_PRIORITY_HIGH;
    hr = d3d12_command_queue_create(device, &qdesc, VK_QUEUE_FAMILY_IGNORED, &peer_queue);
    CHECK(SUCCEEDED(hr) && peer_queue != NULL, "create threaded HIGH peer queue failed: %08lx", (unsigned long)hr);

    /* Mark peer_queue as recently active so d3d12_command_queue_needs_staggered_submissions(dir_queue) == true. */
    vkd3d_atomic_uint64_store_explicit(&peer_queue->last_submission_time_ns,
            vkd3d_get_current_time_ns(), vkd3d_memory_order_relaxed);

    for (i = 0; i < 6; i++)
    {
        lists[i] = create_mock_list(device, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocs[i]);
        /* Each list hits VKD3D_COMMAND_COST_MERGE_THRESHOLD so stagger_submissions splits into 6 submits. */
        lists[i]->cmd.estimated_cost = VKD3D_COMMAND_COST_MERGE_THRESHOLD;
        hr = ID3D12GraphicsCommandList10_Close(&lists[i]->ID3D12GraphicsCommandList_iface);
        CHECK(SUCCEEDED(hr), "close threaded list[%u]", i);
        ifaces[i] = (ID3D12CommandList *)&lists[i]->ID3D12GraphicsCommandList_iface;
    }

    /* 1. Control: unannotated ExecuteCommandLists MUST split across multiple vkQueueSubmit2 calls. */
    mock_reset_events();
    ID3D12CommandQueue_ExecuteCommandLists(&dir_queue->ID3D12CommandQueue_iface, 6, ifaces);
    wait_queue_drained(dir_queue);
    CHECK(g_mock.queue_submit_calls >= 2,
            "Control unannotated threaded submit under stagger_submissions must split (calls=%u)",
            g_mock.queue_submit_calls);

    /* 2. Annotated ExecuteCommandListsWithMarkers MUST NOT split and MUST preserve deep-copied markers. */
    vkd3d_atomic_uint64_store_explicit(&peer_queue->last_submission_time_ns,
            vkd3d_get_current_time_ns(), vkd3d_memory_order_relaxed);
    memset(&bm, 0, sizeof(bm));
    bm.rt_command_list = (void *)(uintptr_t)0xFEEDFACEu;
    bm.completed_seq_low = seq_low;
    bm.first_api_seq_high = 42u;
    bm.completed_seq_low_size = sizeof(seq_low);

    memset(&markers, 0, sizeof(markers));
    markers.sType = BC250_SUBMIT_MARKERS_STYPE;
    markers.pNext = NULL;
    markers.version = BC250_SUBMIT_MARKERS_VERSION;
    markers.size = sizeof(markers);
    markers.marker_log_type = BC250_VKD3D_MARKER_LOG_TYPE_BATCHED;
    markers.batched_marker_count = 1;
    markers.batched_markers = &bm;
    markers.history_memory = (VkDeviceMemory)(uintptr_t)0xBEEF0002ull;
    markers.history_header_seq = &header_seq;

    mock_reset_events();
    hr = vkd3d_command_queue_execute_command_lists_with_markers(&dir_queue->ID3D12CommandQueue_iface,
            6, ifaces, &markers);
    /* Immediately clobber caller stack buffers to verify deep-copy safety on submission thread. */
    memset(&markers, 0xdd, sizeof(markers));
    memset(&bm, 0xdd, sizeof(bm));
    seq_low[0] = 0xdeadbeefu;
    seq_low[1] = 0xdeadbeefu;

    wait_queue_drained(dir_queue);
    CHECK(hr == S_OK &&
            g_mock.queue_submit_calls == 1 &&
            g_mock.submits[0].submit_count == 1 &&
            g_mock.submits[0].cmd_counts[0] == 6 &&
            g_mock.submits[0].has_markers[0] &&
            g_mock.submits[0].markers[0].sType == BC250_SUBMIT_MARKERS_STYPE &&
            g_mock.submits[0].markers[0].batched_marker_count == 1 &&
            g_mock.submits[0].first_rt_cmd_list[0] == (void *)(uintptr_t)0xFEEDFACEu &&
            g_mock.submits[0].first_seq_high[0] == 42u &&
            g_mock.submits[0].first_seq_size[0] == 8u &&
            g_mock.submits[0].first_seq_low_0[0] == 0x11223344u &&
            g_mock.submits[0].first_seq_low_1[0] == 0x55667788u &&
            g_mock.submits[0].markers[0].history_memory == (VkDeviceMemory)(uintptr_t)0xBEEF0002ull &&
            g_mock.submits[0].markers[0].history_header_seq == &header_seq,
            "Annotated threaded submit must bypass stagger_submissions into 1 VkSubmitInfo2 with deep-copied markers "
            "(calls=%u count=%u cmds=%u has=%d seq0=%#x seq1=%#x)",
            g_mock.queue_submit_calls, g_mock.submits[0].submit_count, g_mock.submits[0].cmd_counts[0],
            (int)g_mock.submits[0].has_markers[0], g_mock.submits[0].first_seq_low_0[0],
            g_mock.submits[0].first_seq_low_1[0]);

    ID3D12CommandQueue_Release(&peer_queue->ID3D12CommandQueue_iface);
    ID3D12CommandQueue_Release(&dir_queue->ID3D12CommandQueue_iface);
    for (i = 0; i < 6; i++)
    {
        ID3D12GraphicsCommandList10_Release(&lists[i]->ID3D12GraphicsCommandList_iface);
        ID3D12CommandAllocator_Release(&allocs[i]->ID3D12CommandAllocator_iface);
    }
    destroy_mock_device(device);
}

int main(int argc, char **argv)
{
    const char *dll_path = argc > 1 ? argv[1] : "amdgpu_wddm_vkd3d.dll";

    test_abi_1_14_vs_1_15_table(dll_path);
    test_write_timestamp_direct_compute_copy();
    test_bundle_timestamp_replay();
    test_execute_command_lists_inline_and_r1();
    test_no_split_stagger_and_deep_copy();

    printf("history_markers_test: %u checks, %u failures\n", checks, failures);
    return failures ? 1 : 0;
}
