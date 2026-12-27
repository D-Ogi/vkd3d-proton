/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: LGPL-2.1-or-later
 *
 * Offline host unit tests for Design B Part 2 (per-VkQueue inter-submit pipeline sync
 * and barrier_command_buffer elision):
 * 1. Capability probe absent (proc == NULL, partial procs, NULL handles) -> keeps
 *    barrier_command_buffer (stock AMD / older Mesa compatibility).
 * 2. Capability probe returns supported == 0 (or error) -> keeps barrier_command_buffer
 *    and never calls bc250SetQueuePipelineSync.
 * 3. Capability probe returns supported == 1 + bc250SetQueuePipelineSync returns VK_SUCCESS:
 *    - DIRECT and COMPUTE queues opt in, elide barrier_command_buffer (VK_NULL_HANDLE)
 *      and barrier_pool (VK_NULL_HANDLE), and leave serializing_semaphore == VK_NULL_HANDLE.
 *    - COPY (transfer-only / SDMA) queue NEVER calls bc250SetQueuePipelineSync and keeps
 *      its existing barrier_command_buffer behavior.
 *    - Non-implicit-host-sync driver retains barrier_command_buffer with HOST_BIT.
 * 4. bc250SetQueuePipelineSync returns VK_ERROR_FEATURE_NOT_PRESENT -> gracefully falls
 *    back to creating barrier_command_buffer and appending it on ExecuteCommandLists.
 * 5. Fallback copy-queue transition (last_submit_was_fallback == true): next primary-queue
 *    submit injects cross-queue submission_timeline wait semaphore and clears
 *    last_submit_was_fallback; subsequent primary submit has 0 waits; vkd3d_queue_drain()
 *    also waits on submission_timeline before advancing it.
 * 6. ExecuteCommandLists with barrier_command_buffer == VK_NULL_HANDLE (both 1-list fast
 *    path and multi-list path) never appends a VK_NULL_HANDLE command buffer and preserves
 *    cross-queue ID3D12CommandQueue::Signal / Wait timeline synchronization.
 */
#define VKD3D_DBG_CHANNEL VKD3D_DBG_CHANNEL_API

#include "../vkd3d/vkd3d_private.h"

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

#define MAX_RECORDED_SUBMITS 32
#define MAX_RECORDED_CMDS    8
#define MAX_RECORDED_SEMS    8

struct recorded_submit
{
    VkQueue vk_queue;
    uint32_t cmd_count;
    VkCommandBuffer cmds[MAX_RECORDED_CMDS];
    uint32_t wait_count;
    VkSemaphoreSubmitInfo waits[MAX_RECORDED_SEMS];
    uint32_t signal_count;
    VkSemaphoreSubmitInfo signals[MAX_RECORDED_SEMS];
};

struct sem_counter
{
    VkSemaphore sem;
    uint64_t value;
};

static struct
{
    uintptr_t next_handle;
    unsigned int barrier_pool_create_calls;
    unsigned int barrier_record_calls;
    unsigned int set_sync_calls;
    VkQueue set_sync_queues[16];
    VkBool32 set_sync_enables[16];
    VkResult set_sync_result;

    unsigned int query_support_calls;
    VkResult query_support_result;
    uint32_t query_support_value;

    bool expose_query_on_null_instance;
    bool expose_set_on_null_instance;
    bool expose_query_on_instance;
    bool expose_set_on_instance;
    bool expose_query_on_device;
    bool expose_set_on_device;

    VkResult submit_result;
    unsigned int submit_count;
    struct recorded_submit submits[MAX_RECORDED_SUBMITS];
    bool saw_null_cmd_buffer;

    struct sem_counter counters[16];
    unsigned int counter_count;

    unsigned int bind_calls;
    unsigned int unbind_calls;
    VkMemoryBarrier2 last_memory_barrier;
} g_mock;

static void mock_reset(void)
{
    memset(&g_mock, 0, sizeof(g_mock));
    g_mock.next_handle = 0x10000u;
    g_mock.submit_result = VK_SUCCESS;
    g_mock.set_sync_result = VK_SUCCESS;
    g_mock.query_support_result = VK_SUCCESS;
}

static void mock_set_sem_counter(VkSemaphore sem, uint64_t value)
{
    unsigned int i;

    for (i = 0; i < g_mock.counter_count; i++)
    {
        if (g_mock.counters[i].sem == sem)
        {
            g_mock.counters[i].value = value;
            return;
        }
    }
    if (g_mock.counter_count < ARRAY_SIZE(g_mock.counters))
    {
        g_mock.counters[g_mock.counter_count].sem = sem;
        g_mock.counters[g_mock.counter_count].value = value;
        g_mock.counter_count++;
    }
}

static VkResult VKAPI_CALL fake_query_pipeline_sync_support(VkPhysicalDevice physical_device, uint32_t *pSupported)
{
    g_mock.query_support_calls++;
    if (!physical_device || !pSupported)
        return VK_ERROR_INITIALIZATION_FAILED;
    if (g_mock.query_support_result != VK_SUCCESS)
        return g_mock.query_support_result;
    *pSupported = g_mock.query_support_value;
    return VK_SUCCESS;
}

static VkResult VKAPI_CALL fake_set_queue_pipeline_sync(VkQueue queue, VkBool32 enable)
{
    if (g_mock.set_sync_calls < ARRAY_SIZE(g_mock.set_sync_queues))
    {
        g_mock.set_sync_queues[g_mock.set_sync_calls] = queue;
        g_mock.set_sync_enables[g_mock.set_sync_calls] = enable;
    }
    g_mock.set_sync_calls++;
    return g_mock.set_sync_result;
}

static PFN_vkVoidFunction VKAPI_CALL fake_get_instance_proc_addr(VkInstance instance, const char *pName)
{
    if (!pName)
        return NULL;

    if (!strcmp(pName, BC250_PIPELINE_SYNC_SUPPORT_QUERY_NAME))
    {
        if (!instance && g_mock.expose_query_on_null_instance)
            return (PFN_vkVoidFunction)fake_query_pipeline_sync_support;
        if (instance && g_mock.expose_query_on_instance)
            return (PFN_vkVoidFunction)fake_query_pipeline_sync_support;
        return NULL;
    }
    if (!strcmp(pName, BC250_SET_QUEUE_PIPELINE_SYNC_NAME))
    {
        if (!instance && g_mock.expose_set_on_null_instance)
            return (PFN_vkVoidFunction)fake_set_queue_pipeline_sync;
        if (instance && g_mock.expose_set_on_instance)
            return (PFN_vkVoidFunction)fake_set_queue_pipeline_sync;
        return NULL;
    }
    return NULL;
}

static PFN_vkVoidFunction VKAPI_CALL fake_get_device_proc_addr(VkDevice device, const char *pName)
{
    if (!device || !pName)
        return NULL;

    if (!strcmp(pName, BC250_PIPELINE_SYNC_SUPPORT_QUERY_NAME) && g_mock.expose_query_on_device)
        return (PFN_vkVoidFunction)fake_query_pipeline_sync_support;
    if (!strcmp(pName, BC250_SET_QUEUE_PIPELINE_SYNC_NAME) && g_mock.expose_set_on_device)
        return (PFN_vkVoidFunction)fake_set_queue_pipeline_sync;
    return NULL;
}

static void VKAPI_CALL fake_get_device_queue(VkDevice dev, uint32_t family, uint32_t idx, VkQueue *queue)
{
    (void)dev;
    (void)family;
    (void)idx;
    *queue = (VkQueue)(++g_mock.next_handle);
}

static VkResult VKAPI_CALL fake_create_semaphore(VkDevice dev, const VkSemaphoreCreateInfo *info,
        const VkAllocationCallbacks *alloc, VkSemaphore *sem)
{
    (void)dev;
    (void)info;
    (void)alloc;
    *sem = (VkSemaphore)(++g_mock.next_handle);
    mock_set_sem_counter(*sem, 0);
    return VK_SUCCESS;
}

static void VKAPI_CALL fake_destroy_semaphore(VkDevice dev, VkSemaphore sem, const VkAllocationCallbacks *alloc)
{
    (void)dev;
    (void)sem;
    (void)alloc;
}

static VkResult VKAPI_CALL fake_get_semaphore_counter_value(VkDevice dev, VkSemaphore sem, uint64_t *value)
{
    unsigned int i;

    (void)dev;
    for (i = 0; i < g_mock.counter_count; i++)
    {
        if (g_mock.counters[i].sem == sem)
        {
            *value = g_mock.counters[i].value;
            return VK_SUCCESS;
        }
    }
    *value = 0;
    return VK_SUCCESS;
}

static VkResult VKAPI_CALL fake_wait_semaphores(VkDevice dev, const VkSemaphoreWaitInfo *info, uint64_t timeout)
{
    (void)dev;
    (void)info;
    (void)timeout;
    return VK_SUCCESS;
}

static VkResult VKAPI_CALL fake_create_command_pool(VkDevice dev, const VkCommandPoolCreateInfo *info,
        const VkAllocationCallbacks *alloc, VkCommandPool *pool)
{
    (void)dev;
    (void)info;
    (void)alloc;
    g_mock.barrier_pool_create_calls++;
    *pool = (VkCommandPool)(++g_mock.next_handle);
    return VK_SUCCESS;
}

static void VKAPI_CALL fake_destroy_command_pool(VkDevice dev, VkCommandPool pool, const VkAllocationCallbacks *alloc)
{
    (void)dev;
    (void)pool;
    (void)alloc;
}

static VkResult VKAPI_CALL fake_allocate_command_buffers(VkDevice dev, const VkCommandBufferAllocateInfo *info,
        VkCommandBuffer *cmds)
{
    uint32_t i;

    (void)dev;
    for (i = 0; i < info->commandBufferCount; i++)
        cmds[i] = (VkCommandBuffer)(++g_mock.next_handle);
    return VK_SUCCESS;
}

static VkResult VKAPI_CALL fake_begin_command_buffer(VkCommandBuffer cmd, const VkCommandBufferBeginInfo *info)
{
    (void)cmd;
    (void)info;
    return VK_SUCCESS;
}

static VkResult VKAPI_CALL fake_end_command_buffer(VkCommandBuffer cmd)
{
    (void)cmd;
    return VK_SUCCESS;
}

static void VKAPI_CALL fake_cmd_pipeline_barrier2(VkCommandBuffer cmd, const VkDependencyInfo *dep)
{
    (void)cmd;
    g_mock.barrier_record_calls++;
    if (dep && dep->memoryBarrierCount && dep->pMemoryBarriers)
        g_mock.last_memory_barrier = dep->pMemoryBarriers[0];
}

static VkResult VKAPI_CALL fake_queue_wait_idle(VkQueue vk_queue)
{
    (void)vk_queue;
    return VK_SUCCESS;
}

static VkResult VKAPI_CALL fake_queue_bind_sparse(VkQueue vk_queue, uint32_t bind_info_count,
        const VkBindSparseInfo *bind_infos, VkFence fence)
{
    (void)vk_queue;
    (void)bind_info_count;
    (void)bind_infos;
    (void)fence;
    return g_mock.submit_result;
}

static VkResult VKAPI_CALL fake_queue_submit2(VkQueue vk_queue, uint32_t submit_count,
        const VkSubmitInfo2 *submits, VkFence fence)
{
    uint32_t i, j;

    (void)fence;
    for (i = 0; i < submit_count; i++)
    {
        struct recorded_submit *rec = NULL;

        if (g_mock.submit_count < ARRAY_SIZE(g_mock.submits))
            rec = &g_mock.submits[g_mock.submit_count];
        g_mock.submit_count++;

        if (rec)
        {
            memset(rec, 0, sizeof(*rec));
            rec->vk_queue = vk_queue;
            rec->cmd_count = submits[i].commandBufferInfoCount;
            rec->wait_count = submits[i].waitSemaphoreInfoCount;
            rec->signal_count = submits[i].signalSemaphoreInfoCount;
        }

        for (j = 0; j < submits[i].commandBufferInfoCount; j++)
        {
            VkCommandBuffer cb = submits[i].pCommandBufferInfos[j].commandBuffer;
            if (cb == VK_NULL_HANDLE)
                g_mock.saw_null_cmd_buffer = true;
            if (rec && j < MAX_RECORDED_CMDS)
                rec->cmds[j] = cb;
        }
        for (j = 0; j < submits[i].waitSemaphoreInfoCount; j++)
        {
            if (rec && j < MAX_RECORDED_SEMS)
                rec->waits[j] = submits[i].pWaitSemaphoreInfos[j];
        }
        for (j = 0; j < submits[i].signalSemaphoreInfoCount; j++)
        {
            if (rec && j < MAX_RECORDED_SEMS)
                rec->signals[j] = submits[i].pSignalSemaphoreInfos[j];
        }
    }

    return g_mock.submit_result;
}

static HRESULT APIENTRY fake_bind_queue(void *userdata, void *cookie, VkQueue queue)
{
    (void)userdata;
    (void)cookie;
    (void)queue;
    g_mock.bind_calls++;
    return S_OK;
}

static void APIENTRY fake_unbind_queue(void *userdata, void *cookie, VkQueue queue)
{
    (void)userdata;
    (void)cookie;
    (void)queue;
    g_mock.unbind_calls++;
}

static ULONG STDMETHODCALLTYPE fake_allocator_addref(ID3D12CommandAllocator *iface)
{
    struct d3d12_command_allocator *a = CONTAINING_RECORD(iface,
            struct d3d12_command_allocator, ID3D12CommandAllocator_iface);
    return InterlockedIncrement(&a->refcount);
}

static ULONG STDMETHODCALLTYPE fake_allocator_release(ID3D12CommandAllocator *iface)
{
    struct d3d12_command_allocator *a = CONTAINING_RECORD(iface,
            struct d3d12_command_allocator, ID3D12CommandAllocator_iface);
    return InterlockedDecrement(&a->refcount);
}

static struct d3d12_device *create_mock_device(VkDriverId driver_id, bool inline_queues)
{
    struct d3d12_device *device = calloc(1, sizeof(*device));

    if (!device)
        return NULL;

    device->refcount = 100;
    device->vk_device = (VkDevice)(uintptr_t)0xD001u;
    device->vk_physical_device = (VkPhysicalDevice)(uintptr_t)0xF001u;
    device->device_info.vulkan_1_2_properties.driverID = driver_id;
    device->inline_queues = inline_queues;
    device->inline_callbacks.pfn_bind_queue = fake_bind_queue;
    device->inline_callbacks.pfn_unbind_queue = fake_unbind_queue;

    device->vk_procs.vkGetDeviceQueue = fake_get_device_queue;
    device->vk_procs.vkCreateSemaphore = fake_create_semaphore;
    device->vk_procs.vkDestroySemaphore = fake_destroy_semaphore;
    device->vk_procs.vkGetSemaphoreCounterValue = fake_get_semaphore_counter_value;
    device->vk_procs.vkWaitSemaphores = fake_wait_semaphores;
    device->vk_procs.vkCreateCommandPool = fake_create_command_pool;
    device->vk_procs.vkDestroyCommandPool = fake_destroy_command_pool;
    device->vk_procs.vkAllocateCommandBuffers = fake_allocate_command_buffers;
    device->vk_procs.vkBeginCommandBuffer = fake_begin_command_buffer;
    device->vk_procs.vkEndCommandBuffer = fake_end_command_buffer;
    device->vk_procs.vkCmdPipelineBarrier2 = fake_cmd_pipeline_barrier2;
    device->vk_procs.vkQueueWaitIdle = fake_queue_wait_idle;
    device->vk_procs.vkQueueSubmit2 = fake_queue_submit2;
    device->vk_procs.vkQueueBindSparse = fake_queue_bind_sparse;

    pthread_mutex_init(&device->inline_mutex, NULL);
    pthread_mutex_init(&device->global_submission_mutex, NULL);
    pthread_mutex_init(&device->memory_transfers.mutex, NULL);
    pthread_mutex_init(&device->mutex, NULL);
    vkd3d_private_store_init(&device->private_store);

    return device;
}

static void destroy_mock_device(struct d3d12_device *device)
{
    if (!device)
        return;
    vkd3d_free(device->inline_command_queues);
    vkd3d_private_store_destroy(&device->private_store);
    pthread_mutex_destroy(&device->mutex);
    pthread_mutex_destroy(&device->memory_transfers.mutex);
    pthread_mutex_destroy(&device->global_submission_mutex);
    pthread_mutex_destroy(&device->inline_mutex);
    free(device);
}

/* Test 1: Capability probe absent (proc == NULL, partial procs, NULL args) keeps barrier_command_buffer. */
static void test_probe_absent_keeps_barrier_cb(void)
{
    PFN_bc250_set_queue_pipeline_sync set_fn = (PFN_bc250_set_queue_pipeline_sync)(uintptr_t)0xdead;
    VkPhysicalDevice phys = (VkPhysicalDevice)(uintptr_t)0xA001u;
    VkInstance inst = (VkInstance)(uintptr_t)0xB001u;
    VkDevice vk_dev = (VkDevice)(uintptr_t)0xC001u;
    struct d3d12_device *device;
    struct vkd3d_queue *vq = NULL;
    VkQueueFamilyProperties props;
    bool supported;
    HRESULT hr;

    mock_reset();

    /* Both procs NULL. */
    supported = vkd3d_bc250_pipeline_sync_query_procs(fake_get_instance_proc_addr, inst,
            fake_get_device_proc_addr, vk_dev, phys, &set_fn);
    CHECK(!supported && set_fn == NULL && g_mock.query_support_calls == 0,
            "T1: absent procs -> unsupported, NULL fn, 0 query calls");

    /* Partial export: query present, set absent -> unsupported. */
    g_mock.expose_query_on_null_instance = true;
    g_mock.query_support_value = 1;
    set_fn = (PFN_bc250_set_queue_pipeline_sync)(uintptr_t)0xdead;
    supported = vkd3d_bc250_pipeline_sync_query_procs(fake_get_instance_proc_addr, inst,
            fake_get_device_proc_addr, vk_dev, phys, &set_fn);
    CHECK(!supported && set_fn == NULL && g_mock.query_support_calls == 0,
            "T1: missing set proc -> unsupported without calling query");

    /* Partial export: set present, query absent -> unsupported. */
    g_mock.expose_query_on_null_instance = false;
    g_mock.expose_set_on_null_instance = true;
    supported = vkd3d_bc250_pipeline_sync_query_procs(fake_get_instance_proc_addr, inst,
            fake_get_device_proc_addr, vk_dev, phys, &set_fn);
    CHECK(!supported && set_fn == NULL, "T1: missing query proc -> unsupported");

    /* NULL physical device / NULL proc resolvers. */
    g_mock.expose_query_on_null_instance = true;
    supported = vkd3d_bc250_pipeline_sync_query_procs(NULL, VK_NULL_HANDLE, NULL, VK_NULL_HANDLE, phys, &set_fn);
    CHECK(!supported && set_fn == NULL, "T1: NULL resolvers -> unsupported");
    supported = vkd3d_bc250_pipeline_sync_query_procs(fake_get_instance_proc_addr, inst,
            fake_get_device_proc_addr, vk_dev, VK_NULL_HANDLE, &set_fn);
    CHECK(!supported && set_fn == NULL, "T1: NULL physical device -> unsupported");

    /* Queue creation with supports_queue_pipeline_sync == false keeps barrier_command_buffer. */
    mock_reset();
    device = create_mock_device(VK_DRIVER_ID_MESA_RADV, true);
    CHECK(device != NULL, "T1: alloc mock device");
    if (!device)
        return;

    device->supports_queue_pipeline_sync = vkd3d_bc250_pipeline_sync_query_procs(
            fake_get_instance_proc_addr, inst, fake_get_device_proc_addr, vk_dev,
            phys, &device->bc250_set_queue_pipeline_sync);

    memset(&props, 0, sizeof(props));
    props.queueFlags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
    props.timestampValidBits = 64;

    hr = vkd3d_queue_create(device, 0, 0, &props, &vq);
    CHECK(hr == S_OK && vq != NULL &&
            !vq->driver_pipeline_sync &&
            vq->barrier_command_buffer != VK_NULL_HANDLE &&
            vq->barrier_pool != VK_NULL_HANDLE &&
            g_mock.barrier_record_calls == 1 &&
            g_mock.set_sync_calls == 0,
            "T1: absent probe keeps barrier_command_buffer on inline RADV (hr=0x%08x)", (unsigned int)hr);

    if (vq)
        vkd3d_queue_destroy(vq, device);
    destroy_mock_device(device);
}

/* Test 2: Capability probe returns supported == 0 (or error) -> keeps barrier_command_buffer. */
static void test_probe_unsupported_keeps_barrier_cb(void)
{
    VkPhysicalDevice phys = (VkPhysicalDevice)(uintptr_t)0xA002u;
    VkInstance inst = (VkInstance)(uintptr_t)0xB002u;
    VkDevice vk_dev = (VkDevice)(uintptr_t)0xC002u;
    struct d3d12_device *device;
    struct vkd3d_queue *vq = NULL;
    VkQueueFamilyProperties props;
    HRESULT hr;

    mock_reset();
    g_mock.expose_query_on_null_instance = true;
    g_mock.expose_set_on_null_instance = true;
    g_mock.query_support_result = VK_SUCCESS;
    g_mock.query_support_value = 0;

    device = create_mock_device(VK_DRIVER_ID_MESA_RADV, true);
    CHECK(device != NULL, "T2: alloc mock device");
    if (!device)
        return;

    device->supports_queue_pipeline_sync = vkd3d_bc250_pipeline_sync_query_procs(
            fake_get_instance_proc_addr, inst, fake_get_device_proc_addr, vk_dev,
            phys, &device->bc250_set_queue_pipeline_sync);
    CHECK(!device->supports_queue_pipeline_sync &&
            device->bc250_set_queue_pipeline_sync == NULL &&
            g_mock.query_support_calls == 1,
            "T2: supported == 0 disables queue pipeline sync");

    /* Also check error return from query_support (even if value is non-zero). */
    g_mock.query_support_result = VK_ERROR_INITIALIZATION_FAILED;
    g_mock.query_support_value = 1;
    CHECK(!vkd3d_bc250_pipeline_sync_query_procs(fake_get_instance_proc_addr, inst,
            fake_get_device_proc_addr, vk_dev, phys, &device->bc250_set_queue_pipeline_sync) &&
            device->bc250_set_queue_pipeline_sync == NULL,
            "T2: query error disables queue pipeline sync");

    memset(&props, 0, sizeof(props));
    props.queueFlags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
    props.timestampValidBits = 64;

    hr = vkd3d_queue_create(device, 0, 0, &props, &vq);
    CHECK(hr == S_OK && vq != NULL &&
            !vq->driver_pipeline_sync &&
            vq->barrier_command_buffer != VK_NULL_HANDLE &&
            g_mock.barrier_record_calls == 1 &&
            g_mock.set_sync_calls == 0,
            "T2: supported == 0 keeps barrier_command_buffer and skips SetQueuePipelineSync");

    if (vq)
        vkd3d_queue_destroy(vq, device);
    destroy_mock_device(device);
}

/* Test 3: supported == 1 + SetQueuePipelineSync == VK_SUCCESS:
 *   - DIRECT & COMPUTE opt in and elide barrier_command_buffer + serializing_semaphore.
 *   - COPY (transfer-only / SDMA) NEVER calls SetQueuePipelineSync and keeps barrier_command_buffer.
 *   - Device-proc fallback resolution works as well as NULL-instance resolution.
 *   - Non-implicit-host-sync driver retains barrier_command_buffer with HOST_BIT. */
static void test_opt_in_direct_compute_and_skip_copy(void)
{
    VkPhysicalDevice phys = (VkPhysicalDevice)(uintptr_t)0xA003u;
    VkInstance inst = (VkInstance)(uintptr_t)0xB003u;
    VkDevice vk_dev = (VkDevice)(uintptr_t)0xC003u;
    struct d3d12_device *device = NULL;
    struct vkd3d_queue *vq_direct = NULL;
    struct vkd3d_queue *vq_compute = NULL;
    struct vkd3d_queue *vq_copy = NULL;
    struct vkd3d_queue *vq_other = NULL;
    struct vkd3d_queue_family_info fam_direct, fam_compute, fam_copy;
    struct d3d12_command_queue *q_direct = NULL;
    struct d3d12_command_queue *q_compute = NULL;
    struct d3d12_command_queue *q_copy = NULL;
    VkQueueFamilyProperties props;
    D3D12_COMMAND_QUEUE_DESC qdesc;
    HRESULT hr;

    /* Loader safety: exposing bc250QueryPipelineSyncSupport only via non-NULL vk_instance
     * or vk_device (with VK_NULL_HANDLE returning NULL, as under vulkan-1.dll) must NOT
     * resolve or call the VkPhysicalDevice query. */
    mock_reset();
    g_mock.expose_query_on_null_instance = false;
    g_mock.expose_query_on_instance = true;
    g_mock.expose_query_on_device = true;
    g_mock.expose_set_on_null_instance = true;
    g_mock.expose_set_on_instance = true;
    g_mock.expose_set_on_device = true;
    g_mock.query_support_value = 1;
    {
        PFN_bc250_set_queue_pipeline_sync set_fn = (PFN_bc250_set_queue_pipeline_sync)(uintptr_t)0xdead;
        bool ok = vkd3d_bc250_pipeline_sync_query_procs(fake_get_instance_proc_addr, inst,
                fake_get_device_proc_addr, vk_dev, phys, &set_fn);
        CHECK(!ok && set_fn == NULL && g_mock.query_support_calls == 0,
                "T3: non-NULL instance/device-only query_support rejected without calling query");
    }

    /* Once query_support resolves via VK_NULL_HANDLE (direct ICD hosting), set_queue_sync
     * may still resolve via vkGetDeviceProcAddr fallback. */
    mock_reset();
    g_mock.expose_query_on_null_instance = true;
    g_mock.expose_set_on_device = true;
    g_mock.query_support_value = 1;
    {
        PFN_bc250_set_queue_pipeline_sync set_fn = NULL;
        bool ok = vkd3d_bc250_pipeline_sync_query_procs(fake_get_instance_proc_addr, inst,
                fake_get_device_proc_addr, vk_dev, phys, &set_fn);
        CHECK(ok && set_fn == fake_set_queue_pipeline_sync && g_mock.query_support_calls == 1,
                "T3: direct query_support + vkGetDeviceProcAddr set_queue_sync fallback succeeds");
    }

    /* Main check via standard vkGetInstanceProcAddr(VK_NULL_HANDLE, ...). */
    mock_reset();
    g_mock.expose_query_on_null_instance = true;
    g_mock.expose_set_on_null_instance = true;
    g_mock.query_support_value = 1;
    g_mock.set_sync_result = VK_SUCCESS;

    device = create_mock_device(VK_DRIVER_ID_MESA_RADV, true);
    CHECK(device != NULL, "T3: alloc mock device");
    if (!device)
        return;

    device->supports_queue_pipeline_sync = vkd3d_bc250_pipeline_sync_query_procs(
            fake_get_instance_proc_addr, inst, fake_get_device_proc_addr, vk_dev,
            phys, &device->bc250_set_queue_pipeline_sync);
    CHECK(device->supports_queue_pipeline_sync &&
            device->bc250_set_queue_pipeline_sync == fake_set_queue_pipeline_sync,
            "T3: device enabled supports_queue_pipeline_sync");

    /* DIRECT queue (GFX + COMPUTE + TRANSFER) -> opts in, elides barrier CB. */
    memset(&props, 0, sizeof(props));
    props.queueFlags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
    props.timestampValidBits = 64;
    hr = vkd3d_queue_create(device, 0, 0, &props, &vq_direct);
    CHECK(hr == S_OK && vq_direct != NULL &&
            vq_direct->driver_pipeline_sync &&
            vq_direct->barrier_command_buffer == VK_NULL_HANDLE &&
            vq_direct->barrier_pool == VK_NULL_HANDLE &&
            g_mock.set_sync_calls == 1 &&
            g_mock.set_sync_queues[0] == vq_direct->vk_queue &&
            g_mock.set_sync_enables[0] == VK_TRUE &&
            g_mock.barrier_record_calls == 0,
            "T3: DIRECT queue opted in and elided barrier_command_buffer");

    /* COMPUTE queue (COMPUTE + TRANSFER) -> opts in, elides barrier CB. */
    props.queueFlags = VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
    hr = vkd3d_queue_create(device, 1, 0, &props, &vq_compute);
    CHECK(hr == S_OK && vq_compute != NULL &&
            vq_compute->driver_pipeline_sync &&
            vq_compute->barrier_command_buffer == VK_NULL_HANDLE &&
            vq_compute->barrier_pool == VK_NULL_HANDLE &&
            g_mock.set_sync_calls == 2 &&
            g_mock.set_sync_queues[1] == vq_compute->vk_queue &&
            g_mock.set_sync_enables[1] == VK_TRUE &&
            g_mock.barrier_record_calls == 0,
            "T3: COMPUTE queue opted in and elided barrier_command_buffer");

    /* COPY queue (TRANSFER only / SDMA) -> NEVER calls SetQueuePipelineSync, keeps barrier CB. */
    props.queueFlags = VK_QUEUE_TRANSFER_BIT;
    hr = vkd3d_queue_create(device, 2, 0, &props, &vq_copy);
    CHECK(hr == S_OK && vq_copy != NULL &&
            !vq_copy->driver_pipeline_sync &&
            vq_copy->barrier_command_buffer != VK_NULL_HANDLE &&
            vq_copy->barrier_pool != VK_NULL_HANDLE &&
            g_mock.set_sync_calls == 2 &&
            g_mock.barrier_record_calls == 1,
            "T3: COPY queue NEVER called SetQueuePipelineSync and kept barrier_command_buffer (calls=%u)",
            g_mock.set_sync_calls);

    if (vq_direct && vq_compute && vq_copy)
    {
        memset(&fam_direct, 0, sizeof(fam_direct));
        fam_direct.queues = &vq_direct;
        fam_direct.queue_count = 1;
        fam_direct.vk_family_index = 0;
        fam_direct.vk_queue_flags = vq_direct->vk_queue_flags;
        device->queue_families[VKD3D_QUEUE_FAMILY_GRAPHICS] = &fam_direct;

        memset(&fam_compute, 0, sizeof(fam_compute));
        fam_compute.queues = &vq_compute;
        fam_compute.queue_count = 1;
        fam_compute.vk_family_index = 1;
        fam_compute.vk_queue_flags = vq_compute->vk_queue_flags;
        device->queue_families[VKD3D_QUEUE_FAMILY_COMPUTE] = &fam_compute;

        memset(&fam_copy, 0, sizeof(fam_copy));
        fam_copy.queues = &vq_copy;
        fam_copy.queue_count = 1;
        fam_copy.vk_family_index = 2;
        fam_copy.vk_queue_flags = vq_copy->vk_queue_flags;
        device->queue_families[VKD3D_QUEUE_FAMILY_TRANSFER] = &fam_copy;
        device->memory_transfers.vkd3d_queue = vq_direct;

        memset(&qdesc, 0, sizeof(qdesc));
        qdesc.NodeMask = 1;

        qdesc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
        hr = d3d12_command_queue_create_inline(device, &qdesc, (void *)(uintptr_t)0x101, &q_direct);
        CHECK(hr == S_OK && q_direct != NULL &&
                q_direct->serializing_semaphore == VK_NULL_HANDLE &&
                q_direct->vkd3d_queue->barrier_command_buffer == VK_NULL_HANDLE,
                "T3: DIRECT ID3D12CommandQueue elided both barrier CB and serializing_semaphore");

        qdesc.Type = D3D12_COMMAND_LIST_TYPE_COMPUTE;
        hr = d3d12_command_queue_create_inline(device, &qdesc, (void *)(uintptr_t)0x102, &q_compute);
        CHECK(hr == S_OK && q_compute != NULL &&
                q_compute->serializing_semaphore == VK_NULL_HANDLE &&
                q_compute->vkd3d_queue->barrier_command_buffer == VK_NULL_HANDLE,
                "T3: COMPUTE ID3D12CommandQueue elided both barrier CB and serializing_semaphore");

        qdesc.Type = D3D12_COMMAND_LIST_TYPE_COPY;
        hr = d3d12_command_queue_create_inline(device, &qdesc, (void *)(uintptr_t)0x103, &q_copy);
        CHECK(hr == S_OK && q_copy != NULL &&
                q_copy->serializing_semaphore == VK_NULL_HANDLE &&
                q_copy->vkd3d_queue->barrier_command_buffer != VK_NULL_HANDLE &&
                g_mock.set_sync_calls == 2,
                "T3: COPY ID3D12CommandQueue kept barrier CB and never called SetQueuePipelineSync");

        if (q_copy)
            ID3D12CommandQueue_Release(&q_copy->ID3D12CommandQueue_iface);
        if (q_compute)
            ID3D12CommandQueue_Release(&q_compute->ID3D12CommandQueue_iface);
        if (q_direct)
            ID3D12CommandQueue_Release(&q_direct->ID3D12CommandQueue_iface);
    }

    /* Non-implicit-host-sync driver retains barrier_command_buffer with HOST_BIT. */
    device->device_info.vulkan_1_2_properties.driverID = VK_DRIVER_ID_INTEL_OPEN_SOURCE_MESA;
    props.queueFlags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
    memset(&g_mock.last_memory_barrier, 0, sizeof(g_mock.last_memory_barrier));
    hr = vkd3d_queue_create(device, 0, 1, &props, &vq_other);
    CHECK(hr == S_OK && vq_other != NULL &&
            !vq_other->driver_pipeline_sync &&
            vq_other->barrier_command_buffer != VK_NULL_HANDLE &&
            (g_mock.last_memory_barrier.dstStageMask & VK_PIPELINE_STAGE_2_HOST_BIT) != 0 &&
            g_mock.set_sync_calls == 2,
            "T3: non-implicit-host-sync driver retains HOST_BIT barrier CB without opting in");

    if (vq_other)
        vkd3d_queue_destroy(vq_other, device);
    if (vq_copy)
        vkd3d_queue_destroy(vq_copy, device);
    if (vq_compute)
        vkd3d_queue_destroy(vq_compute, device);
    if (vq_direct)
        vkd3d_queue_destroy(vq_direct, device);
    destroy_mock_device(device);
}

/* Test 4: SetQueuePipelineSync returns VK_ERROR_FEATURE_NOT_PRESENT -> falls back to barrier CB. */
static void test_set_sync_error_falls_back_to_barrier_cb(void)
{
    struct d3d12_device *device = NULL;
    struct vkd3d_queue *vq = NULL;
    struct vkd3d_queue_family_info fam;
    struct d3d12_command_queue *q = NULL;
    struct d3d12_command_allocator *alloc = NULL;
    struct d3d12_command_list *list = NULL;
    ID3D12CommandAllocatorVtbl alloc_vtbl;
    ID3D12CommandList *iface;
    VkQueueFamilyProperties props;
    D3D12_COMMAND_QUEUE_DESC qdesc;
    HRESULT hr;

    mock_reset();
    g_mock.set_sync_result = VK_ERROR_FEATURE_NOT_PRESENT;

    device = create_mock_device(VK_DRIVER_ID_MESA_RADV, true);
    CHECK(device != NULL, "T4: alloc mock device");
    if (!device)
        return;

    device->supports_queue_pipeline_sync = true;
    device->bc250_set_queue_pipeline_sync = fake_set_queue_pipeline_sync;

    memset(&props, 0, sizeof(props));
    props.queueFlags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
    props.timestampValidBits = 64;

    hr = vkd3d_queue_create(device, 0, 0, &props, &vq);
    CHECK(hr == S_OK && vq != NULL &&
            g_mock.set_sync_calls == 1 &&
            !vq->driver_pipeline_sync &&
            vq->barrier_command_buffer != VK_NULL_HANDLE &&
            vq->barrier_pool != VK_NULL_HANDLE &&
            g_mock.barrier_record_calls == 1,
            "T4: SetQueuePipelineSync error falls back cleanly to barrier_command_buffer");

    if (vq)
    {
        memset(&fam, 0, sizeof(fam));
        fam.queues = &vq;
        fam.queue_count = 1;
        fam.vk_family_index = 0;
        fam.vk_queue_flags = props.queueFlags;
        device->queue_families[VKD3D_QUEUE_FAMILY_GRAPHICS] = &fam;
        device->memory_transfers.vkd3d_queue = vq;

        memset(&qdesc, 0, sizeof(qdesc));
        qdesc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
        qdesc.NodeMask = 1;
        hr = d3d12_command_queue_create_inline(device, &qdesc, (void *)(uintptr_t)0x201, &q);
        CHECK(hr == S_OK && q != NULL && q->serializing_semaphore == VK_NULL_HANDLE,
                "T4: fallback queue created with barrier CB and no serializing_semaphore");

        alloc = calloc(1, sizeof(*alloc));
        if (q && alloc && SUCCEEDED(d3d12_command_list_create(device, 0, D3D12_COMMAND_LIST_TYPE_DIRECT, &list)))
        {
            memset(&alloc_vtbl, 0, sizeof(alloc_vtbl));
            alloc_vtbl.AddRef = fake_allocator_addref;
            alloc_vtbl.Release = fake_allocator_release;
            alloc->ID3D12CommandAllocator_iface.lpVtbl = &alloc_vtbl;
            alloc->refcount = 1;
            alloc->internal_refcount = 1;
            alloc->device = device;
            list->is_recording = false;
            list->submit_allocator = alloc;
            list->cmd.iterations[0].vk_command_buffer = (VkCommandBuffer)(uintptr_t)0x4001u;
            list->cmd.iteration_count = 1;
            iface = (ID3D12CommandList *)&list->ID3D12GraphicsCommandList_iface;

            ID3D12CommandQueue_ExecuteCommandLists(&q->ID3D12CommandQueue_iface, 1, &iface);
            CHECK(g_mock.submit_count == 1 &&
                    g_mock.submits[0].cmd_count == 2 &&
                    g_mock.submits[0].cmds[0] == (VkCommandBuffer)(uintptr_t)0x4001u &&
                    g_mock.submits[0].cmds[1] == vq->barrier_command_buffer &&
                    !g_mock.saw_null_cmd_buffer,
                    "T4: fallback ECL appends barrier_command_buffer");

            mock_set_sem_counter(vq->submission_timeline, vq->submission_timeline_count);
            d3d12_device_inline_retire(device);
            list->submit_allocator = NULL;
            ID3D12GraphicsCommandList10_Release(&list->ID3D12GraphicsCommandList_iface);
        }
        free(alloc);
        if (q)
            ID3D12CommandQueue_Release(&q->ID3D12CommandQueue_iface);
        vkd3d_queue_destroy(vq, device);
    }

    destroy_mock_device(device);
}

/* Test 5: Fallback copy-queue transition (last_submit_was_fallback == true):
 *   - Submit #1 ends on fallback queue (different VkQueue) with barrier_command_buffer == VK_NULL_HANDLE
 *     and serializing_semaphore == VK_NULL_HANDLE -> sets last_submit_was_fallback == true and signals
 *     submission_timeline.
 *   - Submit #2 on primary queue (while fallback submit is still in flight) injects cross-queue
 *     submission_timeline wait semaphore and clears last_submit_was_fallback == false.
 *   - Submit #3 on primary queue has 0 wait semaphores.
 *   - vkd3d_queue_drain() after a fallback submit also waits on submission_timeline and clears the flag. */
static void test_fallback_queue_cross_queue_serialization(void)
{
    struct d3d12_device *device = NULL;
    struct vkd3d_queue *vq_primary = NULL;
    struct vkd3d_queue *vq_fallback = NULL;
    struct vkd3d_queue_family_info fam_primary;
    struct d3d12_command_queue *q = NULL;
    struct d3d12_command_allocator *alloc = NULL;
    struct d3d12_command_list *list_fb = NULL;
    struct d3d12_command_list *list_pri = NULL;
    ID3D12CommandAllocatorVtbl alloc_vtbl;
    ID3D12CommandList *iface_fb, *iface_pri;
    VkQueueFamilyProperties props;
    D3D12_COMMAND_QUEUE_DESC qdesc;
    HRESULT hr;

    mock_reset();
    g_mock.set_sync_result = VK_SUCCESS;

    device = create_mock_device(VK_DRIVER_ID_MESA_RADV, true);
    CHECK(device != NULL, "T5: alloc mock device");
    if (!device)
        return;

    device->supports_queue_pipeline_sync = true;
    device->bc250_set_queue_pipeline_sync = fake_set_queue_pipeline_sync;

    memset(&props, 0, sizeof(props));
    props.queueFlags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
    props.timestampValidBits = 64;

    hr = vkd3d_queue_create(device, 0, 0, &props, &vq_primary);
    CHECK(hr == S_OK && vq_primary != NULL && vq_primary->driver_pipeline_sync &&
            vq_primary->barrier_command_buffer == VK_NULL_HANDLE,
            "T5: primary queue opted into driver_pipeline_sync");

    hr = vkd3d_queue_create(device, 0, 1, &props, &vq_fallback);
    CHECK(hr == S_OK && vq_fallback != NULL && vq_fallback->vk_queue != vq_primary->vk_queue,
            "T5: separate fallback vkd3d_queue created");

    if (vq_primary && vq_fallback)
    {
        memset(&fam_primary, 0, sizeof(fam_primary));
        fam_primary.queues = &vq_primary;
        fam_primary.queue_count = 1;
        fam_primary.vk_family_index = 0;
        fam_primary.vk_queue_flags = props.queueFlags;
        device->queue_families[VKD3D_QUEUE_FAMILY_GRAPHICS] = &fam_primary;
        device->memory_transfers.vkd3d_queue = vq_fallback;
        device->concurrent_transfer_queue = true;

        memset(&qdesc, 0, sizeof(qdesc));
        qdesc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
        qdesc.NodeMask = 1;
        hr = d3d12_command_queue_create_inline(device, &qdesc, (void *)(uintptr_t)0x301, &q);
        CHECK(hr == S_OK && q != NULL && q->serializing_semaphore == VK_NULL_HANDLE,
                "T5: inline command queue has NULL barrier CB and NULL serializing_semaphore");

        alloc = calloc(1, sizeof(*alloc));
        if (q && alloc &&
                SUCCEEDED(d3d12_command_list_create(device, 0, D3D12_COMMAND_LIST_TYPE_DIRECT, &list_fb)) &&
                SUCCEEDED(d3d12_command_list_create(device, 0, D3D12_COMMAND_LIST_TYPE_DIRECT, &list_pri)))
        {
            memset(&alloc_vtbl, 0, sizeof(alloc_vtbl));
            alloc_vtbl.AddRef = fake_allocator_addref;
            alloc_vtbl.Release = fake_allocator_release;
            alloc->ID3D12CommandAllocator_iface.lpVtbl = &alloc_vtbl;
            alloc->refcount = 1;
            alloc->internal_refcount = 1;
            alloc->device = device;

            /* 2-iteration list: iter 0 on primary, iter 1 on fallback (last chunk is fallback!). */
            list_fb->is_recording = false;
            list_fb->submit_allocator = alloc;
            list_fb->cmd.iterations[0].vk_command_buffer = (VkCommandBuffer)(uintptr_t)0x5001u;
            list_fb->cmd.iterations[0].fallback = false;
            list_fb->cmd.iterations[1].vk_command_buffer = (VkCommandBuffer)(uintptr_t)0x5002u;
            list_fb->cmd.iterations[1].fallback = true;
            list_fb->cmd.iteration_count = 2;
            iface_fb = (ID3D12CommandList *)&list_fb->ID3D12GraphicsCommandList_iface;

            /* 1-iteration primary list. */
            list_pri->is_recording = false;
            list_pri->submit_allocator = alloc;
            list_pri->cmd.iterations[0].vk_command_buffer = (VkCommandBuffer)(uintptr_t)0x5003u;
            list_pri->cmd.iterations[0].fallback = false;
            list_pri->cmd.iteration_count = 1;
            iface_pri = (ID3D12CommandList *)&list_pri->ID3D12GraphicsCommandList_iface;

            /* Keep GPU semaphore counter at 0 so fallback submit is still in flight. */
            mock_set_sem_counter(vq_primary->submission_timeline, 0);

            /* Submit #1: [primary (0x5001) -> timeline=1, fallback (0x5002) waits 1 -> timeline=2]. */
            ID3D12CommandQueue_ExecuteCommandLists(&q->ID3D12CommandQueue_iface, 1, &iface_fb);
            CHECK(g_mock.submit_count == 2 &&
                    g_mock.submits[0].vk_queue == vq_primary->vk_queue &&
                    g_mock.submits[0].cmd_count == 1 &&
                    g_mock.submits[0].cmds[0] == (VkCommandBuffer)(uintptr_t)0x5001u &&
                    g_mock.submits[0].signal_count == 1 &&
                    g_mock.submits[0].signals[0].semaphore == vq_primary->submission_timeline &&
                    g_mock.submits[0].signals[0].value == 1 &&
                    g_mock.submits[1].vk_queue == vq_fallback->vk_queue &&
                    g_mock.submits[1].cmd_count == 1 &&
                    g_mock.submits[1].cmds[0] == (VkCommandBuffer)(uintptr_t)0x5002u &&
                    g_mock.submits[1].wait_count == 1 &&
                    g_mock.submits[1].waits[0].semaphore == vq_primary->submission_timeline &&
                    g_mock.submits[1].waits[0].value == 1 &&
                    g_mock.submits[1].signal_count == 1 &&
                    g_mock.submits[1].signals[0].semaphore == vq_primary->submission_timeline &&
                    g_mock.submits[1].signals[0].value == 2 &&
                    vq_primary->last_submit_was_fallback == true,
                    "T5: fallback-ending ECL signaled timeline=2 and set last_submit_was_fallback=true (submits=%u fb=%d)",
                    g_mock.submit_count, (int)vq_primary->last_submit_was_fallback);

            /* Submit #2: next primary ECL MUST inject cross-queue wait on submission_timeline == 2
             * and clear last_submit_was_fallback. */
            ID3D12CommandQueue_ExecuteCommandLists(&q->ID3D12CommandQueue_iface, 1, &iface_pri);
            CHECK(g_mock.submit_count == 3 &&
                    g_mock.submits[2].vk_queue == vq_primary->vk_queue &&
                    g_mock.submits[2].cmd_count == 1 &&
                    g_mock.submits[2].cmds[0] == (VkCommandBuffer)(uintptr_t)0x5003u &&
                    g_mock.submits[2].wait_count == 1 &&
                    g_mock.submits[2].waits[0].semaphore == vq_primary->submission_timeline &&
                    g_mock.submits[2].waits[0].value == 2 &&
                    g_mock.submits[2].waits[0].stageMask == VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT &&
                    g_mock.submits[2].signal_count == 1 &&
                    g_mock.submits[2].signals[0].value == 3 &&
                    vq_primary->last_submit_was_fallback == false,
                    "T5: next primary ECL injected cross-queue wait on timeline=2 and cleared last_submit_was_fallback (w=%u val=%llu fb=%d)",
                    g_mock.submits[2].wait_count,
                    (unsigned long long)g_mock.submits[2].waits[0].value,
                    (int)vq_primary->last_submit_was_fallback);

            /* Submit #3: back-to-back primary ECL has 0 wait semaphores. */
            ID3D12CommandQueue_ExecuteCommandLists(&q->ID3D12CommandQueue_iface, 1, &iface_pri);
            CHECK(g_mock.submit_count == 4 &&
                    g_mock.submits[3].vk_queue == vq_primary->vk_queue &&
                    g_mock.submits[3].wait_count == 0 &&
                    g_mock.submits[3].signal_count == 1 &&
                    g_mock.submits[3].signals[0].value == 4 &&
                    vq_primary->last_submit_was_fallback == false,
                    "T5: steady-state primary ECL has 0 wait semaphores (w=%u)",
                    g_mock.submits[3].wait_count);

            /* Submit #4: another fallback-ending ECL followed by failed and then successful vkd3d_queue_drain(). */
            ID3D12CommandQueue_ExecuteCommandLists(&q->ID3D12CommandQueue_iface, 1, &iface_fb);
            CHECK(vq_primary->last_submit_was_fallback == true &&
                    vq_primary->submission_timeline_count == 6,
                    "T5: second fallback ECL set last_submit_was_fallback=true at timeline=6");

            /* Failed drain must NOT advance submission_timeline_count or clear last_submit_was_fallback. */
            g_mock.submit_result = VK_ERROR_OUT_OF_HOST_MEMORY;
            vkd3d_queue_drain(vq_primary, device);
            CHECK(g_mock.submit_count == 7 &&
                    vq_primary->submission_timeline_count == 6 &&
                    vq_primary->last_submit_was_fallback == true,
                    "T5: failed vkd3d_queue_drain preserved timeline=6 and last_submit_was_fallback=true (tl=%llu fb=%d)",
                    (unsigned long long)vq_primary->submission_timeline_count,
                    (int)vq_primary->last_submit_was_fallback);

            g_mock.submit_result = VK_SUCCESS;
            vkd3d_queue_drain(vq_primary, device);
            CHECK(g_mock.submit_count == 8 &&
                    g_mock.submits[7].vk_queue == vq_primary->vk_queue &&
                    g_mock.submits[7].wait_count == 1 &&
                    g_mock.submits[7].waits[0].semaphore == vq_primary->submission_timeline &&
                    g_mock.submits[7].waits[0].value == 6 &&
                    g_mock.submits[7].signal_count == 1 &&
                    g_mock.submits[7].signals[0].value == 7 &&
                    vq_primary->submission_timeline_count == 7 &&
                    vq_primary->last_submit_was_fallback == false,
                    "T5: vkd3d_queue_drain waited on fallback timeline=6, committed timeline=7, and cleared last_submit_was_fallback");

            CHECK(!g_mock.saw_null_cmd_buffer, "T5: never submitted VK_NULL_HANDLE command buffer");

            mock_set_sem_counter(vq_primary->submission_timeline, vq_primary->submission_timeline_count);
            d3d12_device_inline_retire(device);

            list_fb->submit_allocator = NULL;
            list_pri->submit_allocator = NULL;
            ID3D12GraphicsCommandList10_Release(&list_fb->ID3D12GraphicsCommandList_iface);
            ID3D12GraphicsCommandList10_Release(&list_pri->ID3D12GraphicsCommandList_iface);
        }
        else
        {
            if (list_fb)
                ID3D12GraphicsCommandList10_Release(&list_fb->ID3D12GraphicsCommandList_iface);
            if (list_pri)
                ID3D12GraphicsCommandList10_Release(&list_pri->ID3D12GraphicsCommandList_iface);
        }
        free(alloc);
        if (q)
            ID3D12CommandQueue_Release(&q->ID3D12CommandQueue_iface);
    }

    if (vq_fallback)
        vkd3d_queue_destroy(vq_fallback, device);
    if (vq_primary)
        vkd3d_queue_destroy(vq_primary, device);
    destroy_mock_device(device);
}

/* Test 6: ExecuteCommandLists with barrier_command_buffer == VK_NULL_HANDLE (1-list fast path
 * and multi-list path) never appends VK_NULL_HANDLE and preserves cross-queue Wait/Signal. */
static void test_elided_ecl_and_cross_queue_wait_signal(void)
{
    struct d3d12_device *device = NULL;
    struct vkd3d_queue *vq_direct = NULL;
    struct vkd3d_queue *vq_compute = NULL;
    struct vkd3d_queue_family_info fam_direct, fam_compute;
    struct d3d12_command_queue *q_direct = NULL;
    struct d3d12_command_queue *q_compute = NULL;
    struct d3d12_fence *fence = NULL;
    struct d3d12_command_allocator *alloc = NULL;
    struct d3d12_command_list *list_a1 = NULL;
    struct d3d12_command_list *list_a2 = NULL;
    struct d3d12_command_list *list_b = NULL;
    ID3D12CommandAllocatorVtbl alloc_vtbl;
    ID3D12CommandList *ifaces_a[2];
    ID3D12CommandList *iface_b;
    VkQueueFamilyProperties props;
    D3D12_COMMAND_QUEUE_DESC qdesc;
    HRESULT hr;

    mock_reset();
    g_mock.set_sync_result = VK_SUCCESS;

    device = create_mock_device(VK_DRIVER_ID_MESA_RADV, true);
    CHECK(device != NULL, "T6: alloc mock device");
    if (!device)
        return;

    device->supports_queue_pipeline_sync = true;
    device->bc250_set_queue_pipeline_sync = fake_set_queue_pipeline_sync;

    memset(&props, 0, sizeof(props));
    props.timestampValidBits = 64;

    props.queueFlags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
    hr = vkd3d_queue_create(device, 0, 0, &props, &vq_direct);
    CHECK(hr == S_OK && vq_direct != NULL &&
            vq_direct->driver_pipeline_sync && vq_direct->barrier_command_buffer == VK_NULL_HANDLE,
            "T6: DIRECT vkd3d_queue opted in");

    props.queueFlags = VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
    hr = vkd3d_queue_create(device, 1, 0, &props, &vq_compute);
    CHECK(hr == S_OK && vq_compute != NULL &&
            vq_compute->driver_pipeline_sync && vq_compute->barrier_command_buffer == VK_NULL_HANDLE,
            "T6: COMPUTE vkd3d_queue opted in");

    if (vq_direct && vq_compute)
    {
        memset(&fam_direct, 0, sizeof(fam_direct));
        fam_direct.queues = &vq_direct;
        fam_direct.queue_count = 1;
        fam_direct.vk_family_index = 0;
        fam_direct.vk_queue_flags = vq_direct->vk_queue_flags;
        device->queue_families[VKD3D_QUEUE_FAMILY_GRAPHICS] = &fam_direct;

        memset(&fam_compute, 0, sizeof(fam_compute));
        fam_compute.queues = &vq_compute;
        fam_compute.queue_count = 1;
        fam_compute.vk_family_index = 1;
        fam_compute.vk_queue_flags = vq_compute->vk_queue_flags;
        device->queue_families[VKD3D_QUEUE_FAMILY_COMPUTE] = &fam_compute;
        device->memory_transfers.vkd3d_queue = vq_direct;

        memset(&qdesc, 0, sizeof(qdesc));
        qdesc.NodeMask = 1;
        qdesc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
        hr = d3d12_command_queue_create_inline(device, &qdesc, (void *)(uintptr_t)0x401, &q_direct);
        CHECK(hr == S_OK && q_direct != NULL, "T6: create DIRECT queue");

        qdesc.Type = D3D12_COMMAND_LIST_TYPE_COMPUTE;
        hr = d3d12_command_queue_create_inline(device, &qdesc, (void *)(uintptr_t)0x402, &q_compute);
        CHECK(hr == S_OK && q_compute != NULL, "T6: create COMPUTE queue");

        hr = d3d12_fence_create(device, 0, D3D12_FENCE_FLAG_NONE, &fence);
        CHECK(hr == S_OK && fence != NULL, "T6: create fence");

        alloc = calloc(1, sizeof(*alloc));
        if (q_direct && q_compute && fence && alloc &&
                SUCCEEDED(d3d12_command_list_create(device, 0, D3D12_COMMAND_LIST_TYPE_DIRECT, &list_a1)) &&
                SUCCEEDED(d3d12_command_list_create(device, 0, D3D12_COMMAND_LIST_TYPE_DIRECT, &list_a2)) &&
                SUCCEEDED(d3d12_command_list_create(device, 0, D3D12_COMMAND_LIST_TYPE_COMPUTE, &list_b)))
        {
            memset(&alloc_vtbl, 0, sizeof(alloc_vtbl));
            alloc_vtbl.AddRef = fake_allocator_addref;
            alloc_vtbl.Release = fake_allocator_release;
            alloc->ID3D12CommandAllocator_iface.lpVtbl = &alloc_vtbl;
            alloc->refcount = 1;
            alloc->internal_refcount = 1;
            alloc->device = device;

            list_a1->is_recording = false;
            list_a1->submit_allocator = alloc;
            list_a1->cmd.iterations[0].vk_command_buffer = (VkCommandBuffer)(uintptr_t)0x6001u;
            list_a1->cmd.iteration_count = 1;

            list_a2->is_recording = false;
            list_a2->submit_allocator = alloc;
            list_a2->cmd.iterations[0].vk_command_buffer = (VkCommandBuffer)(uintptr_t)0x6002u;
            list_a2->cmd.iteration_count = 1;

            list_b->is_recording = false;
            list_b->submit_allocator = alloc;
            list_b->cmd.iterations[0].vk_command_buffer = (VkCommandBuffer)(uintptr_t)0x6003u;
            list_b->cmd.iteration_count = 1;

            ifaces_a[0] = (ID3D12CommandList *)&list_a1->ID3D12GraphicsCommandList_iface;
            ifaces_a[1] = (ID3D12CommandList *)&list_a2->ID3D12GraphicsCommandList_iface;
            iface_b = (ID3D12CommandList *)&list_b->ID3D12GraphicsCommandList_iface;

            /* 1-list fast path on DIRECT: exactly 1 cmd buffer, 0 waits, 1 timeline signal. */
            ID3D12CommandQueue_ExecuteCommandLists(&q_direct->ID3D12CommandQueue_iface, 1, &ifaces_a[0]);
            CHECK(g_mock.submit_count == 1 &&
                    g_mock.submits[0].vk_queue == vq_direct->vk_queue &&
                    g_mock.submits[0].cmd_count == 1 &&
                    g_mock.submits[0].cmds[0] == (VkCommandBuffer)(uintptr_t)0x6001u &&
                    g_mock.submits[0].wait_count == 0 &&
                    g_mock.submits[0].signal_count == 1 &&
                    g_mock.submits[0].signals[0].semaphore == vq_direct->submission_timeline &&
                    g_mock.submits[0].signals[0].value == 1,
                    "T6: 1-list fast path submits 1 CB without barrier CB or binary semaphore");

            /* Multi-list general path on DIRECT: exactly 2 cmd buffers, 0 waits, 1 timeline signal. */
            ID3D12CommandQueue_ExecuteCommandLists(&q_direct->ID3D12CommandQueue_iface, 2, ifaces_a);
            CHECK(g_mock.submit_count == 2 &&
                    g_mock.submits[1].vk_queue == vq_direct->vk_queue &&
                    g_mock.submits[1].cmd_count == 2 &&
                    g_mock.submits[1].cmds[0] == (VkCommandBuffer)(uintptr_t)0x6001u &&
                    g_mock.submits[1].cmds[1] == (VkCommandBuffer)(uintptr_t)0x6002u &&
                    g_mock.submits[1].wait_count == 0 &&
                    g_mock.submits[1].signal_count == 1 &&
                    g_mock.submits[1].signals[0].value == 2,
                    "T6: 2-list general path submits 2 CBs without barrier CB");

            /* Cross-queue Signal on DIRECT (fence -> 10) + Wait on COMPUTE (fence == 10) + ECL on COMPUTE. */
            hr = ID3D12CommandQueue_Signal(&q_direct->ID3D12CommandQueue_iface,
                    (ID3D12Fence *)&fence->ID3D12Fence_iface, 10);
            CHECK(hr == S_OK, "T6: DIRECT Signal(fence, 10) succeeded");

            hr = ID3D12CommandQueue_Wait(&q_compute->ID3D12CommandQueue_iface,
                    (ID3D12Fence *)&fence->ID3D12Fence_iface, 10);
            CHECK(hr == S_OK, "T6: COMPUTE Wait(fence, 10) succeeded");

            ID3D12CommandQueue_ExecuteCommandLists(&q_compute->ID3D12CommandQueue_iface, 1, &iface_b);
            CHECK(g_mock.submit_count == 3 &&
                    g_mock.submits[2].vk_queue == vq_compute->vk_queue &&
                    g_mock.submits[2].cmd_count == 1 &&
                    g_mock.submits[2].cmds[0] == (VkCommandBuffer)(uintptr_t)0x6003u &&
                    g_mock.submits[2].wait_count == 1 &&
                    g_mock.submits[2].waits[0].semaphore == vq_direct->submission_timeline &&
                    g_mock.submits[2].waits[0].value == 2 &&
                    g_mock.submits[2].signal_count == 1 &&
                    g_mock.submits[2].signals[0].semaphore == vq_compute->submission_timeline &&
                    g_mock.submits[2].signals[0].value == 1,
                    "T6: COMPUTE ECL preserved cross-queue Wait(DIRECT timeline=2) with 1 CB and no barrier CB (w=%u sem=%p val=%llu)",
                    g_mock.submits[2].wait_count,
                    (void *)g_mock.submits[2].waits[0].semaphore,
                    (unsigned long long)g_mock.submits[2].waits[0].value);

            /* Signal from COMPUTE (fence -> 20), complete GPU timelines, retire, and check GetCompletedValue(). */
            hr = ID3D12CommandQueue_Signal(&q_compute->ID3D12CommandQueue_iface,
                    (ID3D12Fence *)&fence->ID3D12Fence_iface, 20);
            CHECK(hr == S_OK, "T6: COMPUTE Signal(fence, 20) succeeded");

            mock_set_sem_counter(vq_direct->submission_timeline, 2);
            mock_set_sem_counter(vq_compute->submission_timeline, 1);
            d3d12_device_inline_retire(device);
            CHECK(ID3D12Fence1_GetCompletedValue(&fence->ID3D12Fence_iface) == 20,
                    "T6: retired fence reached value 20 (got %llu)",
                    (unsigned long long)ID3D12Fence1_GetCompletedValue(&fence->ID3D12Fence_iface));
            CHECK(alloc->internal_refcount == 1,
                    "T6: allocator internal_refcount returned to 1 after retire (got %ld)",
                    (long)alloc->internal_refcount);
            CHECK(!g_mock.saw_null_cmd_buffer, "T6: never submitted VK_NULL_HANDLE command buffer");

            list_a1->submit_allocator = NULL;
            list_a2->submit_allocator = NULL;
            list_b->submit_allocator = NULL;
            ID3D12GraphicsCommandList10_Release(&list_a1->ID3D12GraphicsCommandList_iface);
            ID3D12GraphicsCommandList10_Release(&list_a2->ID3D12GraphicsCommandList_iface);
            ID3D12GraphicsCommandList10_Release(&list_b->ID3D12GraphicsCommandList_iface);
        }
        else
        {
            if (list_a1)
                ID3D12GraphicsCommandList10_Release(&list_a1->ID3D12GraphicsCommandList_iface);
            if (list_a2)
                ID3D12GraphicsCommandList10_Release(&list_a2->ID3D12GraphicsCommandList_iface);
            if (list_b)
                ID3D12GraphicsCommandList10_Release(&list_b->ID3D12GraphicsCommandList_iface);
        }
        free(alloc);
        if (fence)
            ID3D12Fence1_Release(&fence->ID3D12Fence_iface);
        if (q_compute)
            ID3D12CommandQueue_Release(&q_compute->ID3D12CommandQueue_iface);
        if (q_direct)
            ID3D12CommandQueue_Release(&q_direct->ID3D12CommandQueue_iface);
    }

    if (vq_compute)
        vkd3d_queue_destroy(vq_compute, device);
    if (vq_direct)
        vkd3d_queue_destroy(vq_direct, device);
    destroy_mock_device(device);
}

int main(void)
{
    test_probe_absent_keeps_barrier_cb();
    test_probe_unsupported_keeps_barrier_cb();
    test_opt_in_direct_compute_and_skip_copy();
    test_set_sync_error_falls_back_to_barrier_cb();
    test_fallback_queue_cross_queue_serialization();
    test_elided_ecl_and_cross_queue_wait_signal();

    printf("ddi-queue-pipeline-sync: %u checks, %u failures\n", checks, failures);
    return failures ? 1 : 0;
}
