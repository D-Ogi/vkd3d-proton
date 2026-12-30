/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: LGPL-2.1-or-later
 *
 * Offline host unit tests for Wave 5B vkd3d-proton inline retirement and
 * memory transfer queue lock-free fast paths:
 * 1. d3d12_device_inline_retire() skips inline_mutex and vkGetSemaphoreCounterValue
 *    when inline_pending_fences == 0 (proven while a helper thread holds inline_mutex).
 * 2. Production vkd3d_enqueue_timeline_semaphore() updates enqueued_fence_count_atomic
 *    and inline_pending_fences; d3d12_device_inline_retire() skips idle queues and
 *    polls vkGetSemaphoreCounterValue only on queues with pending entries.
 * 3. Retiring pending entries invokes the release callback while inline_pending_fences
 *    is still non-zero, drops both counters to 0 after completion, and re-enables the
 *    lock-free mutex skip (proven under contention).
 * 4. pthread_mutex_trylock() returns EBUSY under contention and 0 when unlocked.
 * 5. vkd3d_memory_transfer_queue_flush() and vkd3d_memory_transfer_queue_retire(false)
 *    return immediately without acquiring queue->mutex when empty, and retire() clears
 *    has_tracked_resources (1 -> 0) to re-enable the lock-free skip.
 */
#define VKD3D_DBG_CHANNEL VKD3D_DBG_CHANNEL_API

#include "../vkd3d/vkd3d_private.h"

#include <errno.h>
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
    VkSemaphore sem_q0;
    VkSemaphore sem_q1;
    uint64_t val_q0;
    uint64_t val_q1;
    unsigned int polls_q0;
    unsigned int polls_q1;
    unsigned int callback_calls;
    bool callback_completed;
    uint32_t pending_seen_in_callback;
} g_test;

static VkResult VKAPI_CALL fake_reset_command_pool_1g(VkDevice vk_device,
        VkCommandPool pool, VkCommandPoolResetFlags flags)
{
    (void)vk_device;
    (void)pool;
    (void)flags;
    return VK_SUCCESS;
}

static VkResult VKAPI_CALL fake_get_semaphore_counter_value(VkDevice vk_device,
        VkSemaphore semaphore, uint64_t *value)
{
    (void)vk_device;
    if (semaphore == g_test.sem_q0)
    {
        g_test.polls_q0++;
        *value = g_test.val_q0;
        return VK_SUCCESS;
    }
    if (semaphore == g_test.sem_q1)
    {
        g_test.polls_q1++;
        *value = g_test.val_q1;
        return VK_SUCCESS;
    }
    *value = 0;
    return VK_ERROR_DEVICE_LOST;
}

static void fake_release_callback(struct vkd3d_fence_worker *worker, void *userdata, bool complete)
{
    (void)userdata;
    g_test.callback_calls++;
    g_test.callback_completed = complete;
    /* Verify inline_pending_fences is still non-zero while callbacks execute so no concurrent
     * caller can observe 0 before fence signals become visible. */
    g_test.pending_seen_in_callback = vkd3d_atomic_uint32_load_explicit(
            &worker->device->inline_pending_fences, vkd3d_memory_order_acquire);
}

struct mutex_holder
{
    pthread_mutex_t *mutex;
    uint32_t locked;
    uint32_t release;
};

static void *hold_mutex_thread(void *arg)
{
    struct mutex_holder *h = arg;
    pthread_mutex_lock(h->mutex);
    vkd3d_atomic_uint32_store_explicit(&h->locked, 1, vkd3d_memory_order_release);
    while (!vkd3d_atomic_uint32_load_explicit(&h->release, vkd3d_memory_order_acquire))
        Sleep(1);
    pthread_mutex_unlock(h->mutex);
    return NULL;
}

static void test_trylock(void)
{
    pthread_mutex_t mtx;
    struct mutex_holder holder = { &mtx, 0, 0 };
    pthread_t th = NULL;
    int rc;

    pthread_mutex_init(&mtx, NULL);
    rc = pthread_mutex_trylock(&mtx);
    CHECK(rc == 0, "trylock on unlocked mutex succeeds (rc=%d)", rc);
    pthread_mutex_unlock(&mtx);

    rc = pthread_create(&th, NULL, hold_mutex_thread, &holder);
    CHECK(rc == 0, "spawn holder thread (rc=%d)", rc);
    if (rc != 0)
    {
        pthread_mutex_destroy(&mtx);
        return;
    }
    while (!vkd3d_atomic_uint32_load_explicit(&holder.locked, vkd3d_memory_order_acquire))
        Sleep(1);

    rc = pthread_mutex_trylock(&mtx);
    CHECK(rc == EBUSY, "trylock on contended mutex returns EBUSY (rc=%d)", rc);

    vkd3d_atomic_uint32_store_explicit(&holder.release, 1, vkd3d_memory_order_release);
    pthread_join(th, NULL);

    rc = pthread_mutex_trylock(&mtx);
    CHECK(rc == 0, "trylock succeeds after holder unlocks (rc=%d)", rc);
    pthread_mutex_unlock(&mtx);
    pthread_mutex_destroy(&mtx);
}

static void test_memory_transfer_fastpaths(void)
{
    struct vkd3d_memory_transfer_tracked_resource tracked[1];
    struct vkd3d_memory_transfer_queue mtq;
    struct mutex_holder holder = { &mtq.mutex, 0, 0 };
    pthread_t th = NULL;
    HRESULT hr;
    int rc;

    memset(&mtq, 0, sizeof(mtq));
    memset(tracked, 0, sizeof(tracked));
    pthread_mutex_init(&mtq.mutex, NULL);

    /* 1. Empty queue: hold mtq.mutex on another thread; flush and non-waiting retire must not block. */
    rc = pthread_create(&th, NULL, hold_mutex_thread, &holder);
    CHECK(rc == 0, "spawn mtq holder thread (rc=%d)", rc);
    if (rc != 0)
    {
        pthread_mutex_destroy(&mtq.mutex);
        return;
    }
    while (!vkd3d_atomic_uint32_load_explicit(&holder.locked, vkd3d_memory_order_acquire))
        Sleep(1);

    hr = vkd3d_memory_transfer_queue_flush(&mtq);
    CHECK(hr == S_OK, "empty transfer queue flush returns S_OK without locking mutex");

    vkd3d_memory_transfer_queue_retire(&mtq, false);
    CHECK(vkd3d_atomic_uint32_load_explicit(&mtq.has_tracked_resources, vkd3d_memory_order_acquire) == 0,
            "empty transfer queue retire returns without locking mutex");

    vkd3d_atomic_uint32_store_explicit(&holder.release, 1, vkd3d_memory_order_release);
    pthread_join(th, NULL);

    /* 2. Non-empty -> empty tracked_resource transition (1 -> 0) clears has_tracked_resources
     *    and re-enables the lock-free retire fast path. */
    mtq.last_known_value = 5;
    tracked[0].resource = NULL;
    tracked[0].semaphore_value = 5;
    mtq.tracked_resources = tracked;
    mtq.tracked_resource_size = 1;
    mtq.tracked_resource_count = 1;
    vkd3d_atomic_uint32_store_explicit(&mtq.has_tracked_resources, 1, vkd3d_memory_order_release);

    vkd3d_memory_transfer_queue_retire(&mtq, false);
    CHECK(mtq.tracked_resource_count == 0 &&
            vkd3d_atomic_uint32_load_explicit(&mtq.has_tracked_resources, vkd3d_memory_order_acquire) == 0,
            "retire drained tracked_resources and cleared has_tracked_resources (count=%zu flag=%u)",
            mtq.tracked_resource_count,
            vkd3d_atomic_uint32_load_explicit(&mtq.has_tracked_resources, vkd3d_memory_order_acquire));

    holder.locked = 0;
    holder.release = 0;
    rc = pthread_create(&th, NULL, hold_mutex_thread, &holder);
    CHECK(rc == 0, "spawn post-drain mtq holder thread (rc=%d)", rc);
    if (rc == 0)
    {
        while (!vkd3d_atomic_uint32_load_explicit(&holder.locked, vkd3d_memory_order_acquire))
            Sleep(1);
        vkd3d_memory_transfer_queue_retire(&mtq, false);
        CHECK(vkd3d_atomic_uint32_load_explicit(&mtq.has_tracked_resources, vkd3d_memory_order_acquire) == 0,
                "post-drain transfer queue retire skips held mutex");
        vkd3d_atomic_uint32_store_explicit(&holder.release, 1, vkd3d_memory_order_release);
        pthread_join(th, NULL);
    }

    pthread_mutex_destroy(&mtq.mutex);
}

static void test_inline_retire_fastpaths(void)
{
    struct d3d12_device *device = calloc(1, sizeof(*device));
    struct d3d12_command_queue *q0 = calloc(1, sizeof(*q0));
    struct d3d12_command_queue *q1 = calloc(1, sizeof(*q1));
    struct vkd3d_queue *vq0 = calloc(1, sizeof(*vq0));
    struct vkd3d_queue *vq1 = calloc(1, sizeof(*vq1));
    struct d3d12_command_queue *queues[2] = { q0, q1 };
    struct vkd3d_fence_wait_info fence_info;
    HRESULT hr;

    CHECK(device && q0 && q1 && vq0 && vq1, "alloc test fixtures");
    if (!device || !q0 || !q1 || !vq0 || !vq1)
    {
        free(vq1);
        free(vq0);
        free(q1);
        free(q0);
        free(device);
        return;
    }

    memset(&g_test, 0, sizeof(g_test));
    g_test.sem_q0 = (VkSemaphore)(uintptr_t)0x1001;
    g_test.sem_q1 = (VkSemaphore)(uintptr_t)0x2002;
    g_test.val_q0 = 0;
    g_test.val_q1 = 0;

    device->inline_queues = true;
    device->vk_procs.vkGetSemaphoreCounterValue = fake_get_semaphore_counter_value;
    pthread_mutex_init(&device->inline_mutex, NULL);
    pthread_mutex_init(&device->memory_transfers.mutex, NULL);
    device->inline_command_queues = queues;
    device->inline_command_queue_count = 2;

    vq0->submission_timeline = g_test.sem_q0;
    vq1->submission_timeline = g_test.sem_q1;

    q0->device = device;
    q0->vkd3d_queue = vq0;
    q0->fence_worker.device = device;
    q0->fence_worker.queue = q0;
    pthread_mutex_init(&q0->fence_worker.mutex, NULL);
    pthread_cond_init(&q0->fence_worker.cond, NULL);

    q1->device = device;
    q1->vkd3d_queue = vq1;
    q1->fence_worker.device = device;
    q1->fence_worker.queue = q1;
    pthread_mutex_init(&q1->fence_worker.mutex, NULL);
    pthread_cond_init(&q1->fence_worker.cond, NULL);

    /* 1. With inline_pending_fences == 0, retire skips inline_mutex even while contended. */
    {
        struct mutex_holder holder = { &device->inline_mutex, 0, 0 };
        pthread_t th = NULL;
        int rc = pthread_create(&th, NULL, hold_mutex_thread, &holder);
        CHECK(rc == 0, "spawn inline_mutex holder (rc=%d)", rc);
        if (rc == 0)
        {
            while (!vkd3d_atomic_uint32_load_explicit(&holder.locked, vkd3d_memory_order_acquire))
                Sleep(1);

            d3d12_device_inline_retire(device);
            CHECK(g_test.polls_q0 == 0 && g_test.polls_q1 == 0,
                    "zero-pending inline_retire skips inline_mutex and polls 0 queues (%u, %u)",
                    g_test.polls_q0, g_test.polls_q1);

            vkd3d_atomic_uint32_store_explicit(&holder.release, 1, vkd3d_memory_order_release);
            pthread_join(th, NULL);
        }
    }

    /* 2. Enqueue 1 fence entry on q0 via production vkd3d_enqueue_timeline_semaphore();
     *    verify enqueue-side atomic updates and idle q1 skip. */
    memset(&fence_info, 0, sizeof(fence_info));
    fence_info.vk_semaphore = g_test.sem_q0;
    fence_info.vk_semaphore_value = 5;
    fence_info.release_callback = fake_release_callback;
    hr = vkd3d_enqueue_timeline_semaphore(&q0->fence_worker, &fence_info, NULL);
    CHECK(hr == S_OK &&
            vkd3d_atomic_uint32_load_explicit(&q0->fence_worker.enqueued_fence_count_atomic, vkd3d_memory_order_acquire) == 1 &&
            vkd3d_atomic_uint32_load_explicit(&device->inline_pending_fences, vkd3d_memory_order_acquire) == 1,
            "production enqueue updated both atomic counters (hr=0x%08x q0=%u dev=%u)",
            (unsigned int)hr,
            vkd3d_atomic_uint32_load_explicit(&q0->fence_worker.enqueued_fence_count_atomic, vkd3d_memory_order_acquire),
            vkd3d_atomic_uint32_load_explicit(&device->inline_pending_fences, vkd3d_memory_order_acquire));

    d3d12_device_inline_retire(device);
    CHECK(g_test.polls_q0 == 1 && g_test.polls_q1 == 0 && g_test.callback_calls == 0,
            "unretired q0 polled once, idle q1 polled 0 times (q0=%u q1=%u cb=%u)",
            g_test.polls_q0, g_test.polls_q1, g_test.callback_calls);

    /* 3. Advance q0 timeline to 5; retire completes callback while inline_pending_fences > 0, then drops to 0. */
    g_test.val_q0 = 5;
    d3d12_device_inline_retire(device);
    CHECK(g_test.callback_calls == 1 && g_test.callback_completed && g_test.pending_seen_in_callback == 1,
            "callback ran with complete=1 while inline_pending_fences was still 1 (cb=%u comp=%d seen=%u)",
            g_test.callback_calls, g_test.callback_completed, g_test.pending_seen_in_callback);
    CHECK(g_test.polls_q1 == 0, "idle q1 still polled 0 times across progress loop (%u)", g_test.polls_q1);
    CHECK(vkd3d_atomic_uint32_load_explicit(&device->inline_pending_fences, vkd3d_memory_order_acquire) == 0 &&
            vkd3d_atomic_uint32_load_explicit(&q0->fence_worker.enqueued_fence_count_atomic, vkd3d_memory_order_acquire) == 0,
            "counters drop to 0 after retirement completes");

    /* 4. Post-retire call re-enables lock-free mutex skip (proven while inline_mutex is held) and makes 0 polls. */
    {
        unsigned int before_q0 = g_test.polls_q0;
        struct mutex_holder holder = { &device->inline_mutex, 0, 0 };
        pthread_t th = NULL;
        int rc = pthread_create(&th, NULL, hold_mutex_thread, &holder);
        CHECK(rc == 0, "spawn post-retire inline_mutex holder (rc=%d)", rc);
        if (rc == 0)
        {
            while (!vkd3d_atomic_uint32_load_explicit(&holder.locked, vkd3d_memory_order_acquire))
                Sleep(1);
            d3d12_device_inline_retire(device);
            CHECK(g_test.polls_q0 == before_q0 && g_test.polls_q1 == 0,
                    "post-retire call skips held inline_mutex and makes 0 semaphore polls");
            vkd3d_atomic_uint32_store_explicit(&holder.release, 1, vkd3d_memory_order_release);
            pthread_join(th, NULL);
        }
    }

    /* 5. Wave 6A / Fast-Path 1J bounded try_only retirement: enqueue
     *    2 * VKD3D_INLINE_RETIRE_TRY_MAX_ENTRIES + 2 completed entries on q0;
     *    try_only retires exactly VKD3D_INLINE_RETIRE_TRY_MAX_ENTRIES per call, and
     *    full d3d12_device_inline_retire drains the remaining entries to 0 with no leak/underflow. */
    {
        const unsigned int total = 2u * VKD3D_INLINE_RETIRE_TRY_MAX_ENTRIES + 2u;
        unsigned int cb_before = g_test.callback_calls;
        unsigned int i;

        g_test.val_q0 = 100;
        for (i = 0; i < total; i++)
        {
            memset(&fence_info, 0, sizeof(fence_info));
            fence_info.vk_semaphore = g_test.sem_q0;
            fence_info.vk_semaphore_value = 10 + i;
            fence_info.release_callback = fake_release_callback;
            hr = vkd3d_enqueue_timeline_semaphore(&q0->fence_worker, &fence_info, NULL);
            CHECK(hr == S_OK, "enqueue bounded entry %u (hr=0x%08x)", i, (unsigned int)hr);
        }

        d3d12_device_inline_retire_ex(device, true);
        CHECK(g_test.callback_calls == cb_before + VKD3D_INLINE_RETIRE_TRY_MAX_ENTRIES &&
                vkd3d_atomic_uint32_load_explicit(&q0->fence_worker.enqueued_fence_count_atomic,
                        vkd3d_memory_order_acquire) == total - VKD3D_INLINE_RETIRE_TRY_MAX_ENTRIES &&
                vkd3d_atomic_uint32_load_explicit(&device->inline_pending_fences,
                        vkd3d_memory_order_acquire) == total - VKD3D_INLINE_RETIRE_TRY_MAX_ENTRIES,
                "first try_only retire capped at %u entries (cb_delta=%u q0=%u dev=%u)",
                (unsigned int)VKD3D_INLINE_RETIRE_TRY_MAX_ENTRIES,
                g_test.callback_calls - cb_before,
                vkd3d_atomic_uint32_load_explicit(&q0->fence_worker.enqueued_fence_count_atomic,
                        vkd3d_memory_order_acquire),
                vkd3d_atomic_uint32_load_explicit(&device->inline_pending_fences,
                        vkd3d_memory_order_acquire));

        /* 6. Contended try_only with pending entries skips held inline_mutex without blocking or polling. */
        {
            unsigned int polls_before = g_test.polls_q0;
            unsigned int cb_contended = g_test.callback_calls;
            struct mutex_holder holder = { &device->inline_mutex, 0, 0 };
            pthread_t th = NULL;
            int rc = pthread_create(&th, NULL, hold_mutex_thread, &holder);
            CHECK(rc == 0, "spawn contended try_only holder (rc=%d)", rc);
            if (rc == 0)
            {
                while (!vkd3d_atomic_uint32_load_explicit(&holder.locked, vkd3d_memory_order_acquire))
                    Sleep(1);
                d3d12_device_inline_retire_ex(device, true);
                CHECK(g_test.polls_q0 == polls_before && g_test.callback_calls == cb_contended,
                        "contended try_only with pending entries returns without blocking or polling");
                vkd3d_atomic_uint32_store_explicit(&holder.release, 1, vkd3d_memory_order_release);
                pthread_join(th, NULL);
            }
        }

        /* Second try_only retires another TRY_MAX_ENTRIES entries, leaving 2; blocking retire drains remaining 2 to 0. */
        d3d12_device_inline_retire_ex(device, true);
        CHECK(g_test.callback_calls == cb_before + 2u * VKD3D_INLINE_RETIRE_TRY_MAX_ENTRIES &&
                vkd3d_atomic_uint32_load_explicit(&device->inline_pending_fences,
                        vkd3d_memory_order_acquire) == total - 2u * VKD3D_INLINE_RETIRE_TRY_MAX_ENTRIES,
                "second try_only retired another %u entries (dev=%u)",
                (unsigned int)VKD3D_INLINE_RETIRE_TRY_MAX_ENTRIES,
                vkd3d_atomic_uint32_load_explicit(&device->inline_pending_fences,
                        vkd3d_memory_order_acquire));

        d3d12_device_inline_retire(device);
        CHECK(g_test.callback_calls == cb_before + total &&
                vkd3d_atomic_uint32_load_explicit(&q0->fence_worker.enqueued_fence_count_atomic,
                        vkd3d_memory_order_acquire) == 0 &&
                vkd3d_atomic_uint32_load_explicit(&device->inline_pending_fences,
                        vkd3d_memory_order_acquire) == 0,
                "blocking retire drained remaining entries cleanly to 0 (cb_delta=%u q0=%u dev=%u)",
                g_test.callback_calls - cb_before,
                vkd3d_atomic_uint32_load_explicit(&q0->fence_worker.enqueued_fence_count_atomic,
                        vkd3d_memory_order_acquire),
                vkd3d_atomic_uint32_load_explicit(&device->inline_pending_fences,
                        vkd3d_memory_order_acquire));
    }

    /* 7. Single-pass try_only across two active queues caps each queue at VKD3D_INLINE_RETIRE_TRY_MAX_ENTRIES
     *    and visits each queue once (no multi-pass progress loop). */
    {
        const unsigned int per_q = VKD3D_INLINE_RETIRE_TRY_MAX_ENTRIES + 2u;
        unsigned int cb_before = g_test.callback_calls;
        unsigned int polls_q0_before = g_test.polls_q0;
        unsigned int polls_q1_before = g_test.polls_q1;
        unsigned int i;

        g_test.val_q0 = 200;
        g_test.val_q1 = 200;
        for (i = 0; i < per_q; i++)
        {
            memset(&fence_info, 0, sizeof(fence_info));
            fence_info.vk_semaphore = g_test.sem_q0;
            fence_info.vk_semaphore_value = 110 + i;
            fence_info.release_callback = fake_release_callback;
            CHECK(vkd3d_enqueue_timeline_semaphore(&q0->fence_worker, &fence_info, NULL) == S_OK,
                    "enqueue two-queue q0 entry %u", i);

            fence_info.vk_semaphore = g_test.sem_q1;
            fence_info.vk_semaphore_value = 110 + i;
            CHECK(vkd3d_enqueue_timeline_semaphore(&q1->fence_worker, &fence_info, NULL) == S_OK,
                    "enqueue two-queue q1 entry %u", i);
        }

        d3d12_device_inline_retire_ex(device, true);
        CHECK(g_test.polls_q0 == polls_q0_before + 1 && g_test.polls_q1 == polls_q1_before + 1 &&
                g_test.callback_calls == cb_before + 2u * VKD3D_INLINE_RETIRE_TRY_MAX_ENTRIES &&
                vkd3d_atomic_uint32_load_explicit(&q0->fence_worker.enqueued_fence_count_atomic,
                        vkd3d_memory_order_acquire) == per_q - VKD3D_INLINE_RETIRE_TRY_MAX_ENTRIES &&
                vkd3d_atomic_uint32_load_explicit(&q1->fence_worker.enqueued_fence_count_atomic,
                        vkd3d_memory_order_acquire) == per_q - VKD3D_INLINE_RETIRE_TRY_MAX_ENTRIES &&
                vkd3d_atomic_uint32_load_explicit(&device->inline_pending_fences,
                        vkd3d_memory_order_acquire) == 2u * (per_q - VKD3D_INLINE_RETIRE_TRY_MAX_ENTRIES),
                "single-pass try_only polled each queue once and retired %u each (q0=%u q1=%u dev=%u)",
                (unsigned int)VKD3D_INLINE_RETIRE_TRY_MAX_ENTRIES,
                vkd3d_atomic_uint32_load_explicit(&q0->fence_worker.enqueued_fence_count_atomic,
                        vkd3d_memory_order_acquire),
                vkd3d_atomic_uint32_load_explicit(&q1->fence_worker.enqueued_fence_count_atomic,
                        vkd3d_memory_order_acquire),
                vkd3d_atomic_uint32_load_explicit(&device->inline_pending_fences,
                        vkd3d_memory_order_acquire));

        d3d12_device_inline_retire(device);
        CHECK(g_test.callback_calls == cb_before + 2u * per_q &&
                vkd3d_atomic_uint32_load_explicit(&q0->fence_worker.enqueued_fence_count_atomic,
                        vkd3d_memory_order_acquire) == 0 &&
                vkd3d_atomic_uint32_load_explicit(&q1->fence_worker.enqueued_fence_count_atomic,
                        vkd3d_memory_order_acquire) == 0 &&
                vkd3d_atomic_uint32_load_explicit(&device->inline_pending_fences,
                        vkd3d_memory_order_acquire) == 0,
                "blocking retire drained both queues cleanly to 0");
    }

    vkd3d_free(q0->fence_worker.enqueued_fences);
    vkd3d_free(q1->fence_worker.enqueued_fences);
    pthread_cond_destroy(&q0->fence_worker.cond);
    pthread_mutex_destroy(&q0->fence_worker.mutex);
    pthread_cond_destroy(&q1->fence_worker.cond);
    pthread_mutex_destroy(&q1->fence_worker.mutex);
    pthread_mutex_destroy(&device->memory_transfers.mutex);
    pthread_mutex_destroy(&device->inline_mutex);
    free(vq0);
    free(vq1);
    free(q0);
    free(q1);
    free(device);
}

static struct
{
    unsigned int submit_calls;
    uint32_t last_cmd_count;
    uint32_t last_wait_sem_count;
    uint32_t last_signal_sem_count;
    VkCommandBuffer last_cmd_buffers[8];
    VkResult submit_result;
    uint64_t last_signal_value;
    unsigned int bind_calls;
    unsigned int unbind_calls;
    unsigned int barrier_record_calls;
    VkCommandBufferUsageFlags last_begin_flags;
    VkMemoryBarrier2 last_memory_barrier;
    uintptr_t next_handle;
} g_submit_test;

static void VKAPI_CALL fake_get_device_queue(VkDevice dev, uint32_t family, uint32_t idx, VkQueue *queue)
{
    (void)dev; (void)family; (void)idx;
    *queue = (VkQueue)(++g_submit_test.next_handle);
}

static VkResult VKAPI_CALL fake_begin_command_buffer(VkCommandBuffer cmd, const VkCommandBufferBeginInfo *info)
{
    (void)cmd;
    g_submit_test.last_begin_flags = info ? info->flags : 0;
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
    g_submit_test.barrier_record_calls++;
    if (dep && dep->memoryBarrierCount && dep->pMemoryBarriers)
        g_submit_test.last_memory_barrier = dep->pMemoryBarriers[0];
}

static VkResult VKAPI_CALL fake_create_semaphore(VkDevice dev, const VkSemaphoreCreateInfo *info,
        const VkAllocationCallbacks *alloc, VkSemaphore *sem)
{
    (void)dev;
    (void)info;
    (void)alloc;
    *sem = (VkSemaphore)(++g_submit_test.next_handle);
    return VK_SUCCESS;
}

static void VKAPI_CALL fake_destroy_semaphore(VkDevice dev, VkSemaphore sem, const VkAllocationCallbacks *alloc)
{
    (void)dev;
    (void)sem;
    (void)alloc;
}

static VkResult VKAPI_CALL fake_create_command_pool(VkDevice dev, const VkCommandPoolCreateInfo *info,
        const VkAllocationCallbacks *alloc, VkCommandPool *pool)
{
    (void)dev;
    (void)info;
    (void)alloc;
    *pool = (VkCommandPool)(++g_submit_test.next_handle);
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
        cmds[i] = (VkCommandBuffer)(++g_submit_test.next_handle);
    return VK_SUCCESS;
}

static VkResult VKAPI_CALL fake_wait_semaphores(VkDevice dev, const VkSemaphoreWaitInfo *info, uint64_t timeout)
{
    (void)dev;
    (void)info;
    (void)timeout;
    return VK_SUCCESS;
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
    return g_submit_test.submit_result;
}

static HRESULT APIENTRY fake_bind_queue(void *userdata, void *cookie, VkQueue queue)
{
    (void)userdata;
    (void)cookie;
    (void)queue;
    g_submit_test.bind_calls++;
    return S_OK;
}

static void APIENTRY fake_unbind_queue(void *userdata, void *cookie, VkQueue queue)
{
    (void)userdata;
    (void)cookie;
    (void)queue;
    g_submit_test.unbind_calls++;
}

static VkResult VKAPI_CALL fake_queue_submit2(VkQueue vk_queue, uint32_t submit_count,
        const VkSubmitInfo2 *submits, VkFence fence)
{
    uint32_t i, j;
    (void)vk_queue;
    (void)fence;
    g_submit_test.submit_calls++;
    g_submit_test.last_wait_sem_count = 0;
    g_submit_test.last_signal_sem_count = 0;
    for (i = 0; i < submit_count; i++)
    {
        g_submit_test.last_wait_sem_count += submits[i].waitSemaphoreInfoCount;
        g_submit_test.last_signal_sem_count += submits[i].signalSemaphoreInfoCount;
        for (j = 0; j < submits[i].commandBufferInfoCount && g_submit_test.last_cmd_count + j < 8; j++)
            g_submit_test.last_cmd_buffers[g_submit_test.last_cmd_count + j] =
                    submits[i].pCommandBufferInfos[j].commandBuffer;
        g_submit_test.last_cmd_count += submits[i].commandBufferInfoCount;
        if (submits[i].signalSemaphoreInfoCount && submits[i].pSignalSemaphoreInfos)
            g_submit_test.last_signal_value = submits[i].pSignalSemaphoreInfos[0].value;
    }
    return g_submit_test.submit_result;
}

static ULONG STDMETHODCALLTYPE fake_allocator_release(ID3D12CommandAllocator *iface)
{
    struct d3d12_command_allocator *a = CONTAINING_RECORD(iface, struct d3d12_command_allocator, ID3D12CommandAllocator_iface);
    return InterlockedDecrement(&a->refcount);
}

static ULONG STDMETHODCALLTYPE fake_allocator_addref(ID3D12CommandAllocator *iface)
{
    struct d3d12_command_allocator *a = CONTAINING_RECORD(iface, struct d3d12_command_allocator, ID3D12CommandAllocator_iface);
    return InterlockedIncrement(&a->refcount);
}

static void test_abi16_submission_timeline_and_zero_alloc_ecl(void)
{
    struct d3d12_device *device = calloc(1, sizeof(*device));
    struct vkd3d_queue *vq = calloc(1, sizeof(*vq));
    struct vkd3d_queue_family_info fam;
    struct d3d12_command_queue *q = NULL;
    struct d3d12_command_allocator *allocs[10] = {0};
    struct d3d12_command_list *lists[10] = {0};
    ID3D12CommandList *ifaces[10] = {0};
    ID3D12CommandAllocatorVtbl alloc_vtbl;
    D3D12_COMMAND_QUEUE_DESC qdesc;
    VkSemaphore sem = VK_NULL_HANDLE;
    UINT64 val = 0;
    HRESULT hr;
    unsigned int i;

    CHECK(device && vq, "alloc ABI 1.16 test fixtures");
    if (!device || !vq)
        goto out;

    memset(&alloc_vtbl, 0, sizeof(alloc_vtbl));
    alloc_vtbl.AddRef = fake_allocator_addref;
    alloc_vtbl.Release = fake_allocator_release;

    memset(&g_test, 0, sizeof(g_test));
    memset(&g_submit_test, 0, sizeof(g_submit_test));
    g_test.sem_q0 = (VkSemaphore)(uintptr_t)0x3003;
    g_test.val_q0 = 42;
    g_submit_test.submit_result = VK_SUCCESS;
    g_submit_test.next_handle = 0x10000;

    device->refcount = 10;
    device->inline_queues = true;
    device->inline_callbacks.pfn_bind_queue = fake_bind_queue;
    device->inline_callbacks.pfn_unbind_queue = fake_unbind_queue;
    device->vk_procs.vkGetSemaphoreCounterValue = fake_get_semaphore_counter_value;
    device->vk_procs.vkCreateSemaphore = fake_create_semaphore;
    device->vk_procs.vkDestroySemaphore = fake_destroy_semaphore;
    device->vk_procs.vkCreateCommandPool = fake_create_command_pool;
    device->vk_procs.vkDestroyCommandPool = fake_destroy_command_pool;
    device->vk_procs.vkAllocateCommandBuffers = fake_allocate_command_buffers;
    device->vk_procs.vkWaitSemaphores = fake_wait_semaphores;
    device->vk_procs.vkQueueWaitIdle = fake_queue_wait_idle;
    device->vk_procs.vkQueueSubmit2 = fake_queue_submit2;
    device->vk_procs.vkQueueBindSparse = fake_queue_bind_sparse;
    pthread_mutex_init(&device->inline_mutex, NULL);
    pthread_mutex_init(&device->global_submission_mutex, NULL);
    pthread_mutex_init(&device->memory_transfers.mutex, NULL);
    pthread_mutex_init(&device->mutex, NULL);
    vkd3d_private_store_init(&device->private_store);

    /* Simulate a reused vkd3d_queue starting at non-zero submission_timeline_count = 42. */
    vq->vk_queue = (VkQueue)(uintptr_t)0x5005;
    vq->device = device;
    vq->vk_family_index = 0;
    vq->vk_queue_index = 0;
    vq->vk_queue_flags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT |
            VK_QUEUE_SPARSE_BINDING_BIT;
    vq->submission_timeline = g_test.sem_q0;
    vq->submission_timeline_count = 42;
    pthread_mutex_init(&vq->mutex, NULL);
    pthread_mutex_init(&vq->command_queue_mutex, NULL);
    device->memory_transfers.vkd3d_queue = vq;

    memset(&fam, 0, sizeof(fam));
    fam.queues = &vq;
    fam.queue_count = 1;
    fam.vk_family_index = 0;
    fam.vk_queue_flags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
    device->queue_families[VKD3D_QUEUE_FAMILY_GRAPHICS] = &fam;

    for (i = 0; i < 10; i++)
    {
        allocs[i] = calloc(1, sizeof(*allocs[i]));
        CHECK(allocs[i] != NULL, "alloc allocator %u", i);
        if (!allocs[i])
            goto out;
        hr = d3d12_command_list_create(device, 0, D3D12_COMMAND_LIST_TYPE_DIRECT, &lists[i]);
        CHECK(SUCCEEDED(hr) && lists[i] != NULL, "create list %u (hr=0x%08x)", i, (unsigned int)hr);
        if (FAILED(hr) || !lists[i])
            goto out;
        allocs[i]->ID3D12CommandAllocator_iface.lpVtbl = &alloc_vtbl;
        allocs[i]->refcount = 1;
        allocs[i]->internal_refcount = 1;
        allocs[i]->device = device;
        lists[i]->is_recording = false;
        lists[i]->submit_allocator = allocs[i];
        lists[i]->cmd.iterations[0].vk_command_buffer = (VkCommandBuffer)(uintptr_t)(0x7000 + i * 2);
        lists[i]->cmd.iterations[0].estimated_cost = 1;
        lists[i]->cmd.iterations[1].vk_command_buffer = (VkCommandBuffer)(uintptr_t)(0x7001 + i * 2);
        lists[i]->cmd.iterations[1].estimated_cost = 1;
        lists[i]->cmd.iteration_count = 1;
        ifaces[i] = (ID3D12CommandList *)&lists[i]->ID3D12GraphicsCommandList_iface;
    }

    /* 1. NULL and foreign COM vtbl checks. */
    CHECK(vkd3d_command_queue_get_submission_timeline(NULL, &sem, &val) == E_INVALIDARG &&
            sem == VK_NULL_HANDLE && val == 0,
            "get_submission_timeline rejects NULL queue");
    CHECK(vkd3d_command_queue_query_submission_state(NULL, &val) == E_INVALIDARG && val == 0,
            "query_submission_state rejects NULL queue");
    {
        ID3D12CommandQueueVtbl bogus_vtbl;
        ID3D12CommandQueue bogus_iface;
        memset(&bogus_vtbl, 0, sizeof(bogus_vtbl));
        bogus_iface.lpVtbl = &bogus_vtbl;
        sem = (VkSemaphore)(uintptr_t)0x9999;
        val = 123;
        CHECK(vkd3d_command_queue_get_submission_timeline(&bogus_iface, &sem, &val) == E_INVALIDARG &&
                sem == VK_NULL_HANDLE && val == 0,
                "get_submission_timeline rejects foreign vtbl");
        val = 123;
        CHECK(vkd3d_command_queue_query_submission_state(&bogus_iface, &val) == E_INVALIDARG && val == 0,
                "query_submission_state rejects foreign vtbl");
    }

    /* 2. Create real inline command queue on reused vkd3d_queue (submission_timeline_count = 42). */
    memset(&qdesc, 0, sizeof(qdesc));
    qdesc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    qdesc.NodeMask = 1;
    hr = d3d12_command_queue_create_inline(device, &qdesc, (void *)(uintptr_t)0xCAFE, &q);
    CHECK(hr == S_OK && q != NULL && g_submit_test.bind_calls == 1,
            "create inline command queue on reused vkd3d_queue (hr=0x%08x bind=%u)",
            (unsigned int)hr, g_submit_test.bind_calls);
    if (FAILED(hr) || !q)
        goto out;

    /* Initial timeline must start at 42 (not 0). */
    hr = vkd3d_command_queue_get_submission_timeline(&q->ID3D12CommandQueue_iface, &sem, &val);
    CHECK(hr == S_OK && sem == g_test.sem_q0 && val == 42,
            "reused vkd3d_queue reports initial timeline value 42 (hr=0x%08x val=%llu)",
            (unsigned int)hr, (unsigned long long)val);

    /* Non-inline device flag must be rejected. */
    device->inline_queues = false;
    CHECK(vkd3d_command_queue_get_submission_timeline(&q->ID3D12CommandQueue_iface, &sem, &val) == E_INVALIDARG &&
            sem == VK_NULL_HANDLE && val == 0,
            "get_submission_timeline rejects non-inline queue");
    CHECK(vkd3d_command_queue_query_submission_state(&q->ID3D12CommandQueue_iface, &val) == E_INVALIDARG && val == 0,
            "query_submission_state rejects non-inline queue");
    device->inline_queues = true;

    /* 3. Empty ExecuteCommandLists(0, NULL): keeps val=42, returns S_OK. */
    ID3D12CommandQueue_ExecuteCommandLists(&q->ID3D12CommandQueue_iface, 0, NULL);
    hr = vkd3d_command_queue_query_submission_state(&q->ID3D12CommandQueue_iface, &val);
    CHECK(hr == S_OK && val == 42 && g_submit_test.submit_calls == 0,
            "empty ExecuteCommandLists preserves initial val 42 without submit (hr=0x%08x val=%llu)",
            (unsigned int)hr, (unsigned long long)val);

    /* 4. Single-list ExecuteCommandLists (inline 1..3 allocator + stack <=16 cmd buffer fast path). */
    ID3D12CommandQueue_ExecuteCommandLists(&q->ID3D12CommandQueue_iface, 1, ifaces);
    hr = vkd3d_command_queue_query_submission_state(&q->ID3D12CommandQueue_iface, &val);
    CHECK(hr == S_OK && val == 43 && g_submit_test.submit_calls == 1 && g_submit_test.last_cmd_count == 1 &&
            allocs[0]->internal_refcount == 2,
            "1-list inline ECL bumped timeline to 43 and held allocator ref (hr=0x%08x val=%llu ref=%ld)",
            (unsigned int)hr, (unsigned long long)val, (long)allocs[0]->internal_refcount);

    /* 5. 3-list ExecuteCommandLists (upper boundary of VKD3D_SUBMISSION_INLINE_ALLOCATORS = 3). */
    g_submit_test.last_cmd_count = 0;
    ID3D12CommandQueue_ExecuteCommandLists(&q->ID3D12CommandQueue_iface, 3, ifaces);
    hr = vkd3d_command_queue_query_submission_state(&q->ID3D12CommandQueue_iface, &val);
    CHECK(hr == S_OK && val == 44 && g_submit_test.last_cmd_count == 3 &&
            allocs[0]->internal_refcount == 3 && allocs[1]->internal_refcount == 2 && allocs[2]->internal_refcount == 2,
            "3-list inline ECL bumped timeline to 44 and refcounted all 3 inline allocators");

    /* 6. 4-list ExecuteCommandLists (heap allocator fallback > 3, still stack cmd buffers <= 16). */
    g_submit_test.last_cmd_count = 0;
    ID3D12CommandQueue_ExecuteCommandLists(&q->ID3D12CommandQueue_iface, 4, ifaces);
    hr = vkd3d_command_queue_query_submission_state(&q->ID3D12CommandQueue_iface, &val);
    CHECK(hr == S_OK && val == 45 && g_submit_test.last_cmd_count == 4 &&
            allocs[3]->internal_refcount == 2,
            "4-list heap-allocator ECL bumped timeline to 45 (hr=0x%08x val=%llu)",
            (unsigned int)hr, (unsigned long long)val);

    /* 7. Exact boundary: 16 cmd buffers (stack fast path) vs 17 cmd buffers (heap fallback),
     *    plus early error return (is_recording == true) while cmd_on_stack == true. */
    for (i = 0; i < 8; i++)
        lists[i]->cmd.iteration_count = 2;
    g_submit_test.last_cmd_count = 0;
    ID3D12CommandQueue_ExecuteCommandLists(&q->ID3D12CommandQueue_iface, 8, ifaces);
    hr = vkd3d_command_queue_query_submission_state(&q->ID3D12CommandQueue_iface, &val);
    CHECK(hr == S_OK && val == 46 && g_submit_test.last_cmd_count == 16,
            "16-cmd-buffer exact stack boundary ECL bumped timeline to 46 (hr=0x%08x val=%llu cmds=%u)",
            (unsigned int)hr, (unsigned long long)val, g_submit_test.last_cmd_count);

    lists[8]->cmd.iteration_count = 1;
    g_submit_test.last_cmd_count = 0;
    ID3D12CommandQueue_ExecuteCommandLists(&q->ID3D12CommandQueue_iface, 9, ifaces);
    hr = vkd3d_command_queue_query_submission_state(&q->ID3D12CommandQueue_iface, &val);
    CHECK(hr == S_OK && val == 47 && g_submit_test.last_cmd_count == 17,
            "17-cmd-buffer heap fallback ECL bumped timeline to 47 (hr=0x%08x val=%llu cmds=%u)",
            (unsigned int)hr, (unsigned long long)val, g_submit_test.last_cmd_count);

    for (i = 0; i < 10; i++)
        lists[i]->cmd.iteration_count = 2;
    g_submit_test.last_cmd_count = 0;
    ID3D12CommandQueue_ExecuteCommandLists(&q->ID3D12CommandQueue_iface, 10, ifaces);
    hr = vkd3d_command_queue_query_submission_state(&q->ID3D12CommandQueue_iface, &val);
    CHECK(hr == S_OK && val == 48 && g_submit_test.last_cmd_count == 20,
            "20-cmd-buffer heap fallback ECL bumped timeline to 48 (hr=0x%08x val=%llu cmds=%u)",
            (unsigned int)hr, (unsigned long long)val, g_submit_test.last_cmd_count);
    for (i = 0; i < 10; i++)
        lists[i]->cmd.iteration_count = 1;

    /* Partial-NULL out-params on valid inline queue. */
    sem = (VkSemaphore)(uintptr_t)0x9999;
    val = 123;
    CHECK(vkd3d_command_queue_get_submission_timeline(&q->ID3D12CommandQueue_iface, &sem, NULL) == E_INVALIDARG &&
            sem == VK_NULL_HANDLE,
            "get_submission_timeline rejects NULL out_current_value and zeroes out_semaphore");
    CHECK(vkd3d_command_queue_get_submission_timeline(&q->ID3D12CommandQueue_iface, NULL, &val) == E_INVALIDARG &&
            val == 0,
            "get_submission_timeline rejects NULL out_semaphore and zeroes out_current_value");
    CHECK(vkd3d_command_queue_query_submission_state(&q->ID3D12CommandQueue_iface, NULL) == E_INVALIDARG,
            "query_submission_state rejects NULL out_last_submitted_value");

    /* Retire all submissions and confirm every allocator internal_refcount drops back to 1. */
    g_test.val_q0 = 48;
    d3d12_device_inline_retire(device);
    CHECK(allocs[0]->internal_refcount == 1 && allocs[1]->internal_refcount == 1 &&
            allocs[2]->internal_refcount == 1 && allocs[3]->internal_refcount == 1 &&
            allocs[9]->internal_refcount == 1,
            "inline retire released all inline and heap allocator arrays cleanly (%ld,%ld,%ld,%ld,%ld)",
            (long)allocs[0]->internal_refcount, (long)allocs[1]->internal_refcount,
            (long)allocs[2]->internal_refcount, (long)allocs[3]->internal_refcount,
            (long)allocs[9]->internal_refcount);

    /* 8. Failed vkQueueSubmit2 (non-fatal VK_ERROR_OUT_OF_HOST_MEMORY): QueryQueueSubmissionState
     *    reports failure AND neither last_submission_timeline_value nor vq->submission_timeline_count advances. */
    g_submit_test.submit_result = VK_ERROR_OUT_OF_HOST_MEMORY;
    ID3D12CommandQueue_ExecuteCommandLists(&q->ID3D12CommandQueue_iface, 1, ifaces);
    hr = vkd3d_command_queue_query_submission_state(&q->ID3D12CommandQueue_iface, &val);
    CHECK(hr == E_OUTOFMEMORY && val == 48 && vq->submission_timeline_count == 48,
            "failed vkQueueSubmit2 rolled back timeline counter (hr=0x%08x val=%llu vq=%llu)",
            (unsigned int)hr, (unsigned long long)val, (unsigned long long)vq->submission_timeline_count);
    d3d12_device_inline_retire(device);
    CHECK(allocs[0]->internal_refcount == 1,
            "failed inline ECL still released its allocator reference on retire (%ld)",
            (long)allocs[0]->internal_refcount);

    /* 8b. Failed UpdateTileMappings (vkQueueBindSparse error) rolls back timeline counter and
     *     propagates failure through QueryQueueSubmissionState; next valid bind succeeds cleanly. */
    {
        extern CONST_VTBL struct ID3D12Resource2Vtbl d3d12_resource_vtbl;
        struct d3d12_resource sparse_buf;
        struct d3d12_sparse_tile sparse_tile;
        D3D12_SUBRESOURCE_TILING sparse_tiling;
        D3D12_TILED_RESOURCE_COORDINATE coord;
        D3D12_TILE_REGION_SIZE region;
        D3D12_TILE_RANGE_FLAGS rflag = D3D12_TILE_RANGE_FLAG_NULL;
        UINT rcount = 1;

        memset(&sparse_buf, 0, sizeof(sparse_buf));
        memset(&sparse_tile, 0, sizeof(sparse_tile));
        memset(&sparse_tiling, 0, sizeof(sparse_tiling));
        memset(&coord, 0, sizeof(coord));
        memset(&region, 0, sizeof(region));
        sparse_buf.ID3D12Resource_iface.lpVtbl = &d3d12_resource_vtbl;
        sparse_buf.refcount = 2;
        sparse_buf.internal_refcount = 2;
        sparse_buf.device = device;
        sparse_buf.flags = VKD3D_RESOURCE_RESERVED;
        sparse_buf.desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        sparse_buf.desc.Width = VKD3D_TILE_SIZE;
        sparse_buf.res.vk_buffer = (VkBuffer)(uintptr_t)0x9001;
        sparse_tile.buffer.offset = 0;
        sparse_tile.buffer.length = VKD3D_TILE_SIZE;
        sparse_tiling.WidthInTiles = 1;
        sparse_tiling.HeightInTiles = 1;
        sparse_tiling.DepthInTiles = 1;
        sparse_buf.sparse.tiles = &sparse_tile;
        sparse_buf.sparse.tile_count = 1;
        sparse_buf.sparse.tilings = &sparse_tiling;
        sparse_buf.sparse.tiling_count = 1;
        region.NumTiles = 1;

        g_submit_test.submit_result = VK_ERROR_OUT_OF_DEVICE_MEMORY;
        ID3D12CommandQueue_UpdateTileMappings(&q->ID3D12CommandQueue_iface,
                (ID3D12Resource *)&sparse_buf.ID3D12Resource_iface,
                1, &coord, &region, NULL, 1, &rflag, NULL, &rcount, D3D12_TILE_MAPPING_FLAG_NONE);
        hr = vkd3d_command_queue_query_submission_state(&q->ID3D12CommandQueue_iface, &val);
        CHECK(hr == E_OUTOFMEMORY && val == 48 && vq->submission_timeline_count == 48,
                "failed vkQueueBindSparse rolled back timeline counter (hr=0x%08x val=%llu vq=%llu)",
                (unsigned int)hr, (unsigned long long)val, (unsigned long long)vq->submission_timeline_count);

        g_submit_test.submit_result = VK_SUCCESS;
        ID3D12CommandQueue_UpdateTileMappings(&q->ID3D12CommandQueue_iface,
                (ID3D12Resource *)&sparse_buf.ID3D12Resource_iface,
                1, &coord, &region, NULL, 1, &rflag, NULL, &rcount, D3D12_TILE_MAPPING_FLAG_NONE);
        hr = vkd3d_command_queue_query_submission_state(&q->ID3D12CommandQueue_iface, &val);
        CHECK(hr == S_OK && val == 49 && vq->submission_timeline_count == 49,
                "valid vkQueueBindSparse after failure advanced timeline cleanly to 49 (hr=0x%08x val=%llu vq=%llu)",
                (unsigned int)hr, (unsigned long long)val, (unsigned long long)vq->submission_timeline_count);
        g_test.val_q0 = 49;
        d3d12_device_inline_retire(device);
        CHECK(sparse_buf.internal_refcount == 2,
                "sparse buffer refcount restored after retire (%ld)", (long)sparse_buf.internal_refcount);
    }

    /* 8c. Release Q1 (which flushes the sparse wait semaphore -> 50) and create Q2 reusing the
     *     exact same vkd3d_queue after failed submissions: Q2 must initialize cleanly at 50
     *     (matching vq->submission_timeline_count, never poisoned ahead of GPU) and advance to 51. */
    ID3D12CommandQueue_Release(&q->ID3D12CommandQueue_iface);
    q = NULL;
    CHECK(g_submit_test.unbind_calls == 1, "Q1 release called UnbindQueue once (%u)", g_submit_test.unbind_calls);

    hr = d3d12_command_queue_create_inline(device, &qdesc, (void *)(uintptr_t)0xBABE, &q);
    CHECK(hr == S_OK && q != NULL && g_submit_test.bind_calls == 2,
            "create Q2 reusing vkd3d_queue after failures (hr=0x%08x bind=%u)",
            (unsigned int)hr, g_submit_test.bind_calls);
    if (FAILED(hr) || !q)
        goto out;
    hr = vkd3d_command_queue_get_submission_timeline(&q->ID3D12CommandQueue_iface, &sem, &val);
    CHECK(hr == S_OK && sem == g_test.sem_q0 && val == 50 && vq->submission_timeline_count == 50,
            "Q2 reusing vkd3d_queue starts cleanly at 50 (hr=0x%08x val=%llu vq=%llu)",
            (unsigned int)hr, (unsigned long long)val, (unsigned long long)vq->submission_timeline_count);
    ID3D12CommandQueue_ExecuteCommandLists(&q->ID3D12CommandQueue_iface, 1, ifaces);
    hr = vkd3d_command_queue_query_submission_state(&q->ID3D12CommandQueue_iface, &val);
    CHECK(hr == S_OK && val == 51 && vq->submission_timeline_count == 51,
            "Q2 first submit advanced timeline cleanly to 51 (hr=0x%08x val=%llu vq=%llu)",
            (unsigned int)hr, (unsigned long long)val, (unsigned long long)vq->submission_timeline_count);
    g_test.val_q0 = 51;
    d3d12_device_inline_retire(device);

    /* 10. Batched hot-submit retirement (Fast-Path 1F):
     *     With pending fences below VKD3D_INLINE_RETIRE_HIGH_WATER, ExecuteCommandLists
     *     skips vkGetSemaphoreCounterValue for VKD3D_INLINE_RETIRE_SUBMIT_BATCH - 1 submits
     *     and polls on the batch boundary; once pending >= HIGH_WATER it polls on every submit. */
    {
        unsigned int s;
        uint64_t base_val = vq->submission_timeline_count;

        g_test.polls_q0 = 0;
        g_test.val_q0 = base_val;
        vkd3d_atomic_uint32_store_explicit(&device->inline_retire_submit_counter, 0,
                vkd3d_memory_order_relaxed);

        /* First submit sees pending == 0 (0 polls, enqueues 1 fence); next BATCH - 1 submits
         * see pending in [1, BATCH - 1] and counter in [1, BATCH - 1] -> still 0 polls. */
        for (s = 0; s < VKD3D_INLINE_RETIRE_SUBMIT_BATCH; ++s)
            ID3D12CommandQueue_ExecuteCommandLists(&q->ID3D12CommandQueue_iface, 1, ifaces);

        CHECK(g_test.polls_q0 == 0,
                "first %u hot submits below high-water skip semaphore poll (polls=%u)",
                VKD3D_INLINE_RETIRE_SUBMIT_BATCH, g_test.polls_q0);
        CHECK(vkd3d_atomic_uint32_load_explicit(&device->inline_pending_fences,
                vkd3d_memory_order_acquire) == VKD3D_INLINE_RETIRE_SUBMIT_BATCH,
                "batched submits accumulated %u pending fences",
                VKD3D_INLINE_RETIRE_SUBMIT_BATCH);

        /* Advance GPU timeline so entries can retire, then issue the batch-boundary submit. */
        g_test.val_q0 = base_val + VKD3D_INLINE_RETIRE_SUBMIT_BATCH;
        ID3D12CommandQueue_ExecuteCommandLists(&q->ID3D12CommandQueue_iface, 1, ifaces);
        CHECK(g_test.polls_q0 == 1,
                "batch-boundary submit polls semaphore once (polls=%u)", g_test.polls_q0);
        {
            uint32_t expected_retired = min(VKD3D_INLINE_RETIRE_SUBMIT_BATCH,
                    (uint32_t)VKD3D_INLINE_RETIRE_TRY_MAX_ENTRIES);
            CHECK(vkd3d_atomic_uint32_load_explicit(&device->inline_pending_fences,
                    vkd3d_memory_order_acquire) ==
                    VKD3D_INLINE_RETIRE_SUBMIT_BATCH + 1 - expected_retired,
                    "batch-boundary try_only retired %u entries (pending=%u)",
                    expected_retired,
                    vkd3d_atomic_uint32_load_explicit(&device->inline_pending_fences,
                            vkd3d_memory_order_acquire));
        }

        /* Drain, then enqueue TRY_MAX_ENTRIES + 4 ready entries and prove try_only caps at TRY_MAX_ENTRIES. */
        g_test.val_q0 = vq->submission_timeline_count;
        d3d12_device_inline_retire(device);
        g_test.polls_q0 = 0;
        g_test.val_q0 = vq->submission_timeline_count;
        for (s = 0; s < (unsigned int)VKD3D_INLINE_RETIRE_TRY_MAX_ENTRIES + 4u; ++s)
            ID3D12CommandQueue_ExecuteCommandLists(&q->ID3D12CommandQueue_iface, 1, ifaces);
        g_test.val_q0 = vq->submission_timeline_count;
        d3d12_device_inline_retire_ex(device, true);
        CHECK(vkd3d_atomic_uint32_load_explicit(&device->inline_pending_fences,
                vkd3d_memory_order_acquire) == 4u,
                "try_only caps single-pass retire at TRY_MAX_ENTRIES=%u (remaining=%u)",
                (unsigned int)VKD3D_INLINE_RETIRE_TRY_MAX_ENTRIES,
                vkd3d_atomic_uint32_load_explicit(&device->inline_pending_fences,
                        vkd3d_memory_order_acquire));

        /* Push pending up to VKD3D_INLINE_RETIRE_HIGH_WATER while GPU timeline stays behind,
         * then verify the next hot submit polls immediately regardless of batch counter. */
        g_test.val_q0 = 0;
        while (vkd3d_atomic_uint32_load_explicit(&device->inline_pending_fences,
                vkd3d_memory_order_acquire) < VKD3D_INLINE_RETIRE_HIGH_WATER)
        {
            ID3D12CommandQueue_ExecuteCommandLists(&q->ID3D12CommandQueue_iface, 1, ifaces);
        }
        vkd3d_atomic_uint32_store_explicit(&device->inline_retire_submit_counter, 1,
                vkd3d_memory_order_relaxed);
        {
            unsigned int polls_before = g_test.polls_q0;
            g_test.val_q0 = vq->submission_timeline_count;
            ID3D12CommandQueue_ExecuteCommandLists(&q->ID3D12CommandQueue_iface, 1, ifaces);
            CHECK(g_test.polls_q0 == polls_before + 1,
                    "high-water pending forces immediate poll on hot submit (before=%u after=%u)",
                    polls_before, g_test.polls_q0);
        }

        /* Drain all remaining submissions via full blocking retire. */
        g_test.val_q0 = vq->submission_timeline_count;
        d3d12_device_inline_retire(device);
        CHECK(vkd3d_atomic_uint32_load_explicit(&device->inline_pending_fences,
                vkd3d_memory_order_acquire) == 0 && allocs[0]->internal_refcount == 1,
                "full retire drained all batched submissions (pending=%u ref=%ld)",
                vkd3d_atomic_uint32_load_explicit(&device->inline_pending_fences,
                        vkd3d_memory_order_acquire),
                (long)allocs[0]->internal_refcount);
    }

    /* 11. Fast-Path 1G shortlists/inline skips:
     *     (a) NV_low_latency2 == false: ExecuteCommandLists never touches low_latency_swapchain_spinlock.
     *     (b) CommandAllocator::Reset skips inline_retire when internal_refcount == 1 and
     *         pending < VKD3D_INLINE_RETIRE_HIGH_WATER, but DOES retire when internal_refcount > 1
     *         or pending >= VKD3D_INLINE_RETIRE_HIGH_WATER. */
    {
        struct d3d12_command_allocator *reset_alloc = NULL;
        struct mutex_holder holder = { &device->inline_mutex, 0, 0 };
        pthread_t th = NULL;
        int rc;

        /* (a) Hold low_latency_swapchain_spinlock on this same thread; ECL must not touch it. */
        device->vk_info.NV_low_latency2 = false;
        spinlock_acquire(&device->low_latency_swapchain_spinlock);
        ID3D12CommandQueue_ExecuteCommandLists(&q->ID3D12CommandQueue_iface, 1, ifaces);
        spinlock_release(&device->low_latency_swapchain_spinlock);
        CHECK(vkd3d_atomic_uint32_load_explicit(&device->inline_pending_fences,
                vkd3d_memory_order_acquire) == 1,
                "ECL with !NV_low_latency2 completed without touching low_latency_swapchain_spinlock");

        /* (b) Real CommandAllocator::Reset skip vs forced retire. */
        device->vk_procs.vkResetCommandPool = fake_reset_command_pool_1g;

        hr = d3d12_command_allocator_create(device, D3D12_COMMAND_LIST_TYPE_DIRECT, 0, &reset_alloc);
        CHECK(SUCCEEDED(hr) && reset_alloc != NULL,
                "d3d12_command_allocator_create for 1G test failed (hr=0x%08x)", (unsigned int)hr);
        if (SUCCEEDED(hr) && reset_alloc)
        {
            /* Case b1: internal_refcount == 1 and pending == 1 < HIGH_WATER -> must NOT acquire inline_mutex or poll. */
            g_test.polls_q0 = 0;
            rc = pthread_create(&th, NULL, hold_mutex_thread, &holder);
            CHECK(rc == 0, "spawn inline_mutex holder for Allocator::Reset skip (rc=%d)", rc);
            if (rc == 0)
            {
                while (!vkd3d_atomic_uint32_load_explicit(&holder.locked, vkd3d_memory_order_acquire))
                    Sleep(1);
                hr = ID3D12CommandAllocator_Reset(&reset_alloc->ID3D12CommandAllocator_iface);
                CHECK(hr == S_OK && g_test.polls_q0 == 0,
                        "Allocator::Reset with ref==1 and pending<HIGH_WATER skipped inline_retire (hr=0x%08x polls=%u)",
                        (unsigned int)hr, g_test.polls_q0);
                vkd3d_atomic_uint32_store_explicit(&holder.release, 1, vkd3d_memory_order_release);
                pthread_join(th, NULL);
            }

            /* Case b2: internal_refcount > 1 (this allocator is still referenced by a completed submission) -> MUST retire. */
            g_test.polls_q0 = 0;
            g_test.val_q0 = vq->submission_timeline_count;
            vkd3d_atomic_uint32_store_explicit((uint32_t *)&reset_alloc->internal_refcount, 2,
                    vkd3d_memory_order_release);
            hr = ID3D12CommandAllocator_Reset(&reset_alloc->ID3D12CommandAllocator_iface);
            CHECK(hr == S_OK && g_test.polls_q0 == 1,
                    "Allocator::Reset with ref>1 forced inline_retire poll (hr=0x%08x polls=%u)",
                    (unsigned int)hr, g_test.polls_q0);
            vkd3d_atomic_uint32_store_explicit((uint32_t *)&reset_alloc->internal_refcount, 1,
                    vkd3d_memory_order_release);

            /* Case b3: internal_refcount == 1 but pending >= HIGH_WATER -> MUST retire. */
            while (vkd3d_atomic_uint32_load_explicit(&device->inline_pending_fences,
                    vkd3d_memory_order_acquire) < VKD3D_INLINE_RETIRE_HIGH_WATER)
            {
                ID3D12CommandQueue_ExecuteCommandLists(&q->ID3D12CommandQueue_iface, 1, ifaces);
            }
            g_test.polls_q0 = 0;
            g_test.val_q0 = vq->submission_timeline_count;
            hr = ID3D12CommandAllocator_Reset(&reset_alloc->ID3D12CommandAllocator_iface);
            CHECK(hr == S_OK && g_test.polls_q0 == 1 &&
                    vkd3d_atomic_uint32_load_explicit(&device->inline_pending_fences,
                            vkd3d_memory_order_acquire) == 0,
                    "Allocator::Reset at HIGH_WATER drained all pending fences (hr=0x%08x polls=%u pending=%u)",
                    (unsigned int)hr, g_test.polls_q0,
                    vkd3d_atomic_uint32_load_explicit(&device->inline_pending_fences,
                            vkd3d_memory_order_acquire));

            ID3D12CommandAllocator_Release(&reset_alloc->ID3D12CommandAllocator_iface);
        }
    }

    /* 12. Fast-Path 1J: ExecuteCommandLists allocator deduplication + single-lock partial retire. */
    {
        struct d3d12_command_allocator *saved[4];
        uint64_t t_base = vq->submission_timeline_count;

        for (i = 0; i < 4; i++)
            saved[i] = lists[i]->submit_allocator;

        /* 4 lists sharing 1 allocator (shortlists pattern): must addRef allocs[0] ONCE (1 -> 2), not 4x! */
        for (i = 0; i < 4; i++)
            lists[i]->submit_allocator = allocs[0];
        ID3D12CommandQueue_ExecuteCommandLists(&q->ID3D12CommandQueue_iface, 4, ifaces);
        CHECK(allocs[0]->internal_refcount == 2 && allocs[1]->internal_refcount == 1,
                "4-list shared-allocator ECL deduped to 1 refcount inc (%ld,%ld)",
                (long)allocs[0]->internal_refcount, (long)allocs[1]->internal_refcount);

        /* 4 lists interleaving 2 allocators [0, 1, 0, 1]: non-adjacent dedup keeps inline slots! */
        lists[0]->submit_allocator = allocs[0];
        lists[1]->submit_allocator = allocs[1];
        lists[2]->submit_allocator = allocs[0];
        lists[3]->submit_allocator = allocs[1];
        ID3D12CommandQueue_ExecuteCommandLists(&q->ID3D12CommandQueue_iface, 4, ifaces);
        CHECK(allocs[0]->internal_refcount == 3 && allocs[1]->internal_refcount == 2,
                "4-list interleaved [0,1,0,1] ECL deduped to 1 inc per unique allocator (%ld,%ld)",
                (long)allocs[0]->internal_refcount, (long)allocs[1]->internal_refcount);

        /* Partial single-lock retire: advance only 1 of 2 pending submissions, then 2 of 2. */
        g_test.val_q0 = t_base;
        d3d12_device_inline_retire(device);
        CHECK(vkd3d_atomic_uint32_load_explicit(&device->inline_pending_fences,
                vkd3d_memory_order_acquire) == 2u,
                "single-lock retire with own_value behind leaves both entries pending");

        g_test.val_q0 = t_base + 1;
        d3d12_device_inline_retire(device);
        CHECK(vkd3d_atomic_uint32_load_explicit(&device->inline_pending_fences,
                vkd3d_memory_order_acquire) == 1u &&
                allocs[0]->internal_refcount == 2 && allocs[1]->internal_refcount == 2,
                "single-lock partial retire completed exactly first submission (%ld,%ld)",
                (long)allocs[0]->internal_refcount, (long)allocs[1]->internal_refcount);

        g_test.val_q0 = t_base + 2;
        d3d12_device_inline_retire(device);
        CHECK(vkd3d_atomic_uint32_load_explicit(&device->inline_pending_fences,
                vkd3d_memory_order_acquire) == 0u &&
                allocs[0]->internal_refcount == 1 && allocs[1]->internal_refcount == 1,
                "single-lock retire released remaining deduped allocators (%ld,%ld)",
                (long)allocs[0]->internal_refcount, (long)allocs[1]->internal_refcount);

        for (i = 0; i < 4; i++)
            lists[i]->submit_allocator = saved[i];
    }

    /* 9. Early error return while cmd_on_stack == true (recording list marks device removed
     *    without freeing stack buffer or advancing timeline), and propagates through no-op ECL. */
    {
        uint64_t pre_err_val = vq->submission_timeline_count;

        lists[0]->is_recording = true;
        ID3D12CommandQueue_ExecuteCommandLists(&q->ID3D12CommandQueue_iface, 1, ifaces);
        lists[0]->is_recording = false;
        hr = vkd3d_command_queue_query_submission_state(&q->ID3D12CommandQueue_iface, &val);
        CHECK(hr == DXGI_ERROR_INVALID_CALL && val == pre_err_val &&
                vq->submission_timeline_count == pre_err_val,
                "recording list on stack fast path returned DXGI_ERROR_INVALID_CALL without advancing timeline (hr=0x%08x val=%llu)",
                (unsigned int)hr, (unsigned long long)val);

        g_submit_test.submit_result = VK_SUCCESS;
        ID3D12CommandQueue_ExecuteCommandLists(&q->ID3D12CommandQueue_iface, 0, NULL);
        hr = vkd3d_command_queue_query_submission_state(&q->ID3D12CommandQueue_iface, &val);
        CHECK(hr == DXGI_ERROR_INVALID_CALL && val == pre_err_val,
                "device removed reason propagates through QueryQueueSubmissionState after no-op ECL (hr=0x%08x val=%llu)",
                (unsigned int)hr, (unsigned long long)val);
    }

    /* Cleanly release Q2 (verifies unbind + unmap). */
    ID3D12CommandQueue_Release(&q->ID3D12CommandQueue_iface);
    q = NULL;
    CHECK(g_submit_test.unbind_calls == 2, "Q2 release called UnbindQueue second time (%u)", g_submit_test.unbind_calls);

out:
    vkd3d_free(device ? device->inline_command_queues : NULL);
    for (i = 0; i < 10; i++)
    {
        if (lists[i])
        {
            lists[i]->submit_allocator = NULL;
            ID3D12GraphicsCommandList10_Release(&lists[i]->ID3D12GraphicsCommandList_iface);
        }
        free(allocs[i]);
    }
    if (vq)
    {
        vkd3d_free(vq->command_queues);
        pthread_mutex_destroy(&vq->command_queue_mutex);
        pthread_mutex_destroy(&vq->mutex);
    }
    if (device)
    {
        vkd3d_private_store_destroy(&device->private_store);
        pthread_mutex_destroy(&device->mutex);
        pthread_mutex_destroy(&device->memory_transfers.mutex);
        pthread_mutex_destroy(&device->global_submission_mutex);
        pthread_mutex_destroy(&device->inline_mutex);
    }
    free(vq);
    free(device);
}

static void test_fast_path_1k_inline_barrier_command_buffer(void)
{
    struct d3d12_device *device = calloc(1, sizeof(*device));
    struct vkd3d_queue *vq_radv_inline = NULL;
    struct vkd3d_queue *vq_radv_non_inline = NULL;
    struct vkd3d_queue *vq_other_inline = NULL;
    struct vkd3d_queue *vq_video_inline = NULL;
    struct vkd3d_queue *vq_nvidia_inline = NULL;
    struct vkd3d_queue *vq_amd_prop_inline = NULL;
    struct vkd3d_queue *vq_amd_oss_inline = NULL;
    struct vkd3d_queue_family_info fam;
    struct d3d12_command_queue *q = NULL;
    struct d3d12_command_queue *q_nv = NULL;
    struct d3d12_command_allocator *alloc = NULL;
    struct d3d12_command_list *list = NULL;
    ID3D12CommandList *iface;
    ID3D12CommandAllocatorVtbl alloc_vtbl;
    VkQueueFamilyProperties props;
    D3D12_COMMAND_QUEUE_DESC qdesc;
    HRESULT hr;

    CHECK(device != NULL, "alloc FP1K test device");
    if (!device)
        return;

    memset(&alloc_vtbl, 0, sizeof(alloc_vtbl));
    alloc_vtbl.AddRef = fake_allocator_addref;
    alloc_vtbl.Release = fake_allocator_release;

    memset(&g_test, 0, sizeof(g_test));
    memset(&g_submit_test, 0, sizeof(g_submit_test));
    g_submit_test.submit_result = VK_SUCCESS;
    g_submit_test.next_handle = 0x20000;

    device->refcount = 10;
    device->inline_callbacks.pfn_bind_queue = fake_bind_queue;
    device->inline_callbacks.pfn_unbind_queue = fake_unbind_queue;
    device->vk_procs.vkGetDeviceQueue = fake_get_device_queue;
    device->vk_procs.vkGetSemaphoreCounterValue = fake_get_semaphore_counter_value;
    device->vk_procs.vkCreateSemaphore = fake_create_semaphore;
    device->vk_procs.vkDestroySemaphore = fake_destroy_semaphore;
    device->vk_procs.vkCreateCommandPool = fake_create_command_pool;
    device->vk_procs.vkDestroyCommandPool = fake_destroy_command_pool;
    device->vk_procs.vkAllocateCommandBuffers = fake_allocate_command_buffers;
    device->vk_procs.vkBeginCommandBuffer = fake_begin_command_buffer;
    device->vk_procs.vkEndCommandBuffer = fake_end_command_buffer;
    device->vk_procs.vkCmdPipelineBarrier2 = fake_cmd_pipeline_barrier2;
    device->vk_procs.vkWaitSemaphores = fake_wait_semaphores;
    device->vk_procs.vkQueueWaitIdle = fake_queue_wait_idle;
    device->vk_procs.vkQueueSubmit2 = fake_queue_submit2;
    device->vk_procs.vkQueueBindSparse = fake_queue_bind_sparse;
    pthread_mutex_init(&device->inline_mutex, NULL);
    pthread_mutex_init(&device->global_submission_mutex, NULL);
    pthread_mutex_init(&device->memory_transfers.mutex, NULL);
    pthread_mutex_init(&device->mutex, NULL);
    vkd3d_private_store_init(&device->private_store);

    memset(&props, 0, sizeof(props));
    props.queueFlags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
    props.timestampValidBits = 64;

    /* Case A: RADV + inline_queues=true -> barrier_command_buffer created (no HOST_BIT),
     * serializing_semaphore stays VK_NULL_HANDLE, consecutive ECLs have 0 wait semaphores
     * and 1 signal semaphore (timeline only), appending barrier_command_buffer last. */
    device->device_info.vulkan_1_2_properties.driverID = VK_DRIVER_ID_MESA_RADV;
    device->inline_queues = true;
    hr = vkd3d_queue_create(device, 0, 0, &props, &vq_radv_inline);
    CHECK(hr == S_OK && vq_radv_inline != NULL &&
            vq_radv_inline->barrier_command_buffer != VK_NULL_HANDLE &&
            g_submit_test.barrier_record_calls == 1 &&
            g_submit_test.last_begin_flags == VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT &&
            g_submit_test.last_memory_barrier.srcStageMask == VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT &&
            g_submit_test.last_memory_barrier.srcAccessMask == VK_ACCESS_2_MEMORY_WRITE_BIT &&
            g_submit_test.last_memory_barrier.dstStageMask == VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT &&
            g_submit_test.last_memory_barrier.dstAccessMask == VK_ACCESS_2_MEMORY_READ_BIT,
            "FP1K Case A: RADV inline_queues creates SIMULTANEOUS_USE barrier CB without HOST_BIT (hr=0x%08x calls=%u)",
            (unsigned int)hr, g_submit_test.barrier_record_calls);

    if (vq_radv_inline)
    {
        g_test.sem_q0 = vq_radv_inline->submission_timeline;
        g_test.val_q0 = 0;
        device->memory_transfers.vkd3d_queue = vq_radv_inline;

        memset(&fam, 0, sizeof(fam));
        fam.queues = &vq_radv_inline;
        fam.queue_count = 1;
        fam.vk_family_index = 0;
        fam.vk_queue_flags = props.queueFlags;
        device->queue_families[VKD3D_QUEUE_FAMILY_GRAPHICS] = &fam;

        memset(&qdesc, 0, sizeof(qdesc));
        qdesc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
        qdesc.NodeMask = 1;
        hr = d3d12_command_queue_create_inline(device, &qdesc, (void *)(uintptr_t)0xF101, &q);
        CHECK(hr == S_OK && q != NULL && q->serializing_semaphore == VK_NULL_HANDLE,
                "FP1K Case A: inline queue with barrier CB skips serializing_semaphore (hr=0x%08x)",
                (unsigned int)hr);

        alloc = calloc(1, sizeof(*alloc));
        CHECK(alloc != NULL, "FP1K Case A: alloc command allocator");
        if (q && alloc)
        {
            hr = d3d12_command_list_create(device, 0, D3D12_COMMAND_LIST_TYPE_DIRECT, &list);
            CHECK(SUCCEEDED(hr) && list != NULL,
                    "FP1K Case A: create command list (hr=0x%08x)", (unsigned int)hr);
        }
        if (q && alloc && list)
        {
            alloc->ID3D12CommandAllocator_iface.lpVtbl = &alloc_vtbl;
            alloc->refcount = 1;
            alloc->internal_refcount = 1;
            alloc->device = device;
            list->is_recording = false;
            list->submit_allocator = alloc;
            list->cmd.iterations[0].vk_command_buffer = (VkCommandBuffer)(uintptr_t)0x8100;
            list->cmd.iterations[0].estimated_cost = 1;
            list->cmd.iteration_count = 1;
            iface = (ID3D12CommandList *)&list->ID3D12GraphicsCommandList_iface;

            /* Submit #1 */
            g_submit_test.last_cmd_count = 0;
            ID3D12CommandQueue_ExecuteCommandLists(&q->ID3D12CommandQueue_iface, 1, &iface);
            CHECK(g_submit_test.submit_calls == 1 &&
                    g_submit_test.last_wait_sem_count == 0 &&
                    g_submit_test.last_signal_sem_count == 1 &&
                    g_submit_test.last_cmd_count == 2 &&
                    g_submit_test.last_cmd_buffers[0] == (VkCommandBuffer)(uintptr_t)0x8100 &&
                    g_submit_test.last_cmd_buffers[1] == vq_radv_inline->barrier_command_buffer,
                    "FP1K Case A submit #1: 0 waits, 1 signal, barrier CB appended (w=%u s=%u c=%u)",
                    g_submit_test.last_wait_sem_count, g_submit_test.last_signal_sem_count,
                    g_submit_test.last_cmd_count);

            /* Submit #2 back-to-back while #1 is in flight: STILL 0 wait semaphores! */
            g_submit_test.last_cmd_count = 0;
            ID3D12CommandQueue_ExecuteCommandLists(&q->ID3D12CommandQueue_iface, 1, &iface);
            CHECK(g_submit_test.submit_calls == 2 &&
                    g_submit_test.last_wait_sem_count == 0 &&
                    g_submit_test.last_signal_sem_count == 1 &&
                    g_submit_test.last_cmd_count == 2 &&
                    g_submit_test.last_cmd_buffers[1] == vq_radv_inline->barrier_command_buffer,
                    "FP1K Case A submit #2: back-to-back ECL still has 0 wait semaphores and 1 signal (w=%u s=%u c=%u)",
                    g_submit_test.last_wait_sem_count, g_submit_test.last_signal_sem_count,
                    g_submit_test.last_cmd_count);

            g_test.val_q0 = vq_radv_inline->submission_timeline_count;
            d3d12_device_inline_retire(device);

            list->submit_allocator = NULL;
            ID3D12GraphicsCommandList10_Release(&list->ID3D12GraphicsCommandList_iface);
        }
        free(alloc);
        if (q)
            ID3D12CommandQueue_Release(&q->ID3D12CommandQueue_iface);
    }

    /* Case B: RADV + inline_queues=false preserves upstream behavior (no barrier CB). */
    device->device_info.vulkan_1_2_properties.driverID = VK_DRIVER_ID_MESA_RADV;
    device->inline_queues = false;
    hr = vkd3d_queue_create(device, 0, 0, &props, &vq_radv_non_inline);
    CHECK(hr == S_OK && vq_radv_non_inline != NULL &&
            vq_radv_non_inline->barrier_command_buffer == VK_NULL_HANDLE,
            "FP1K Case B: RADV non-inline preserves NULL barrier_command_buffer (hr=0x%08x)",
            (unsigned int)hr);

    /* Case C: non-implicit-host-sync driver + inline_queues=true keeps HOST_BIT | HOST_READ_BIT. */
    device->device_info.vulkan_1_2_properties.driverID = VK_DRIVER_ID_INTEL_OPEN_SOURCE_MESA;
    device->inline_queues = true;
    memset(&g_submit_test.last_memory_barrier, 0, sizeof(g_submit_test.last_memory_barrier));
    hr = vkd3d_queue_create(device, 0, 0, &props, &vq_other_inline);
    CHECK(hr == S_OK && vq_other_inline != NULL &&
            vq_other_inline->barrier_command_buffer != VK_NULL_HANDLE &&
            (g_submit_test.last_memory_barrier.dstStageMask & VK_PIPELINE_STAGE_2_HOST_BIT) != 0 &&
            (g_submit_test.last_memory_barrier.dstAccessMask & VK_ACCESS_2_HOST_READ_BIT) != 0,
            "FP1K Case C: non-implicit-host-sync driver retains HOST_BIT | HOST_READ_BIT");

    /* Case D: RADV + inline_queues=true on video-only queue skips barrier CB. */
    device->device_info.vulkan_1_2_properties.driverID = VK_DRIVER_ID_MESA_RADV;
    device->inline_queues = true;
    props.queueFlags = VK_QUEUE_VIDEO_DECODE_BIT_KHR;
    hr = vkd3d_queue_create(device, 0, 0, &props, &vq_video_inline);
    CHECK(hr == S_OK && vq_video_inline != NULL &&
            vq_video_inline->barrier_command_buffer == VK_NULL_HANDLE,
            "FP1K Case D: video-only queue skips barrier_command_buffer (hr=0x%08x)",
            (unsigned int)hr);

    /* Case E: NVIDIA proprietary + inline_queues=true keeps NULL barrier_command_buffer
     * and falls back to binary serializing_semaphore (upstream avoids SIMULTANEOUS_USE
     * barrier CB on NVIDIA, where it triggers GPU faults / nvlddmkm 153). */
    props.queueFlags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
    device->device_info.vulkan_1_2_properties.driverID = VK_DRIVER_ID_NVIDIA_PROPRIETARY;
    device->inline_queues = true;
    hr = vkd3d_queue_create(device, 0, 0, &props, &vq_nvidia_inline);
    CHECK(hr == S_OK && vq_nvidia_inline != NULL &&
            vq_nvidia_inline->barrier_command_buffer == VK_NULL_HANDLE,
            "FP1K Case E: NVIDIA proprietary inline_queues skips barrier_command_buffer (hr=0x%08x)",
            (unsigned int)hr);

    if (vq_nvidia_inline)
    {
        g_test.sem_q0 = vq_nvidia_inline->submission_timeline;
        g_test.val_q0 = 0;
        device->memory_transfers.vkd3d_queue = vq_nvidia_inline;

        memset(&fam, 0, sizeof(fam));
        fam.queues = &vq_nvidia_inline;
        fam.queue_count = 1;
        fam.vk_family_index = 0;
        fam.vk_queue_flags = props.queueFlags;
        device->queue_families[VKD3D_QUEUE_FAMILY_GRAPHICS] = &fam;

        memset(&qdesc, 0, sizeof(qdesc));
        qdesc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
        qdesc.NodeMask = 1;
        hr = d3d12_command_queue_create_inline(device, &qdesc, (void *)(uintptr_t)0xF102, &q_nv);
        CHECK(hr == S_OK && q_nv != NULL && q_nv->serializing_semaphore != VK_NULL_HANDLE,
                "FP1K Case E: NVIDIA inline queue creates binary serializing_semaphore (hr=0x%08x)",
                (unsigned int)hr);

        alloc = calloc(1, sizeof(*alloc));
        list = NULL;
        CHECK(alloc != NULL, "FP1K Case E: alloc command allocator");
        if (q_nv && alloc)
        {
            hr = d3d12_command_list_create(device, 0, D3D12_COMMAND_LIST_TYPE_DIRECT, &list);
            CHECK(SUCCEEDED(hr) && list != NULL,
                    "FP1K Case E: create command list (hr=0x%08x)", (unsigned int)hr);
        }
        if (q_nv && alloc && list)
        {
            alloc->ID3D12CommandAllocator_iface.lpVtbl = &alloc_vtbl;
            alloc->refcount = 1;
            alloc->internal_refcount = 1;
            alloc->device = device;
            list->is_recording = false;
            list->submit_allocator = alloc;
            list->cmd.iterations[0].vk_command_buffer = (VkCommandBuffer)(uintptr_t)0x8200;
            list->cmd.iterations[0].estimated_cost = 1;
            list->cmd.iteration_count = 1;
            iface = (ID3D12CommandList *)&list->ID3D12GraphicsCommandList_iface;

            g_submit_test.submit_calls = 0;
            g_submit_test.last_cmd_count = 0;
            ID3D12CommandQueue_ExecuteCommandLists(&q_nv->ID3D12CommandQueue_iface, 1, &iface);
            CHECK(g_submit_test.submit_calls == 1 &&
                    g_submit_test.last_wait_sem_count == 0 &&
                    g_submit_test.last_signal_sem_count == 2 &&
                    g_submit_test.last_cmd_count == 1 &&
                    g_submit_test.last_cmd_buffers[0] == (VkCommandBuffer)(uintptr_t)0x8200,
                    "FP1K Case E submit #1: 0 waits, 2 signals (timeline+binary), 1 cmdbuf (w=%u s=%u c=%u)",
                    g_submit_test.last_wait_sem_count, g_submit_test.last_signal_sem_count,
                    g_submit_test.last_cmd_count);

            g_submit_test.last_cmd_count = 0;
            ID3D12CommandQueue_ExecuteCommandLists(&q_nv->ID3D12CommandQueue_iface, 1, &iface);
            CHECK(g_submit_test.submit_calls == 2 &&
                    g_submit_test.last_wait_sem_count == 1 &&
                    g_submit_test.last_signal_sem_count == 2 &&
                    g_submit_test.last_cmd_count == 1,
                    "FP1K Case E submit #2: waits on binary serializing_semaphore with 1 cmdbuf (w=%u s=%u c=%u)",
                    g_submit_test.last_wait_sem_count, g_submit_test.last_signal_sem_count,
                    g_submit_test.last_cmd_count);

            g_test.val_q0 = vq_nvidia_inline->submission_timeline_count;
            d3d12_device_inline_retire(device);

            list->submit_allocator = NULL;
            ID3D12GraphicsCommandList10_Release(&list->ID3D12GraphicsCommandList_iface);
        }
        free(alloc);
        if (q_nv)
            ID3D12CommandQueue_Release(&q_nv->ID3D12CommandQueue_iface);
    }

    /* Case F: other non-RADV implicit-host-sync drivers (AMD proprietary / AMDVLK)
     * also keep NULL barrier_command_buffer on inline queues. */
    device->device_info.vulkan_1_2_properties.driverID = VK_DRIVER_ID_AMD_PROPRIETARY;
    device->inline_queues = true;
    hr = vkd3d_queue_create(device, 0, 0, &props, &vq_amd_prop_inline);
    CHECK(hr == S_OK && vq_amd_prop_inline != NULL &&
            vq_amd_prop_inline->barrier_command_buffer == VK_NULL_HANDLE,
            "FP1K Case F1: AMD proprietary inline_queues skips barrier_command_buffer (hr=0x%08x)",
            (unsigned int)hr);

    device->device_info.vulkan_1_2_properties.driverID = VK_DRIVER_ID_AMD_OPEN_SOURCE;
    hr = vkd3d_queue_create(device, 0, 0, &props, &vq_amd_oss_inline);
    CHECK(hr == S_OK && vq_amd_oss_inline != NULL &&
            vq_amd_oss_inline->barrier_command_buffer == VK_NULL_HANDLE,
            "FP1K Case F2: AMD open-source inline_queues skips barrier_command_buffer (hr=0x%08x)",
            (unsigned int)hr);

    if (vq_amd_oss_inline)
        vkd3d_queue_destroy(vq_amd_oss_inline, device);
    if (vq_amd_prop_inline)
        vkd3d_queue_destroy(vq_amd_prop_inline, device);
    if (vq_nvidia_inline)
        vkd3d_queue_destroy(vq_nvidia_inline, device);
    if (vq_video_inline)
        vkd3d_queue_destroy(vq_video_inline, device);
    if (vq_other_inline)
        vkd3d_queue_destroy(vq_other_inline, device);
    if (vq_radv_non_inline)
        vkd3d_queue_destroy(vq_radv_non_inline, device);
    if (vq_radv_inline)
        vkd3d_queue_destroy(vq_radv_inline, device);

    vkd3d_free(device->inline_command_queues);
    vkd3d_private_store_destroy(&device->private_store);
    pthread_mutex_destroy(&device->mutex);
    pthread_mutex_destroy(&device->memory_transfers.mutex);
    pthread_mutex_destroy(&device->global_submission_mutex);
    pthread_mutex_destroy(&device->inline_mutex);
    free(device);
}

static struct
{
    uint64_t values[64];
    unsigned int count;
    bool all_complete;
} g_ring_log;

static void ring_order_callback(struct vkd3d_fence_worker *worker, void *userdata, bool complete)
{
    uint64_t seq = 0;
    (void)worker;
    memcpy(&seq, userdata, sizeof(seq));
    if (g_ring_log.count < ARRAY_SIZE(g_ring_log.values))
        g_ring_log.values[g_ring_log.count++] = seq;
    if (!complete)
        g_ring_log.all_complete = false;
}

static VkResult VKAPI_CALL fake_queue_submit2_strict(VkQueue vk_queue, uint32_t submit_count,
        const VkSubmitInfo2 *submits, VkFence fence)
{
    uint32_t i, j;

    for (i = 0; i < submit_count; i++)
    {
        CHECK(submits[i].sType == VK_STRUCTURE_TYPE_SUBMIT_INFO_2 &&
                submits[i].pNext == NULL && submits[i].flags == 0,
                "1O strict submit_desc[%u] header must be explicitly initialized", i);
        for (j = 0; j < submits[i].commandBufferInfoCount; j++)
        {
            CHECK(submits[i].pCommandBufferInfos[j].sType == VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO &&
                    submits[i].pCommandBufferInfos[j].pNext == NULL &&
                    submits[i].pCommandBufferInfos[j].deviceMask == 0,
                    "1O strict cmd[%u] must be explicitly initialized", j);
        }
        for (j = 0; j < submits[i].signalSemaphoreInfoCount; j++)
        {
            CHECK(submits[i].pSignalSemaphoreInfos[j].sType == VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO &&
                    submits[i].pSignalSemaphoreInfos[j].pNext == NULL &&
                    submits[i].pSignalSemaphoreInfos[j].deviceIndex == 0,
                    "1O strict signal_sem[%u] must be explicitly initialized", j);
        }
    }
    return fake_queue_submit2(vk_queue, submit_count, submits, fence);
}

static void test_fast_path_1o_ring_buffer_and_inline_ecl(void)
{
    struct d3d12_device *device = calloc(1, sizeof(*device));
    struct d3d12_command_queue *q = calloc(1, sizeof(*q));
    struct vkd3d_queue *vq = calloc(1, sizeof(*vq));
    struct d3d12_command_queue *queues[1] = { q };
    struct vkd3d_fence_wait_info fence_info;
    struct vkd3d_fence_worker *worker;
    unsigned int i;
    HRESULT hr;

    CHECK(device && q && vq, "1O ring test alloc fixtures");
    if (!device || !q || !vq)
    {
        free(vq);
        free(q);
        free(device);
        return;
    }

    memset(&g_test, 0, sizeof(g_test));
    memset(&g_ring_log, 0, sizeof(g_ring_log));
    g_ring_log.all_complete = true;
    g_test.sem_q0 = (VkSemaphore)(uintptr_t)0x9001;
    g_test.val_q0 = 0;

    device->inline_queues = true;
    device->vk_procs.vkGetSemaphoreCounterValue = fake_get_semaphore_counter_value;
    pthread_mutex_init(&device->inline_mutex, NULL);
    pthread_mutex_init(&device->memory_transfers.mutex, NULL);
    device->inline_command_queues = queues;
    device->inline_command_queue_count = 1;

    vq->submission_timeline = g_test.sem_q0;
    q->device = device;
    q->vkd3d_queue = vq;
    worker = &q->fence_worker;
    worker->device = device;
    worker->queue = q;
    pthread_mutex_init(&worker->mutex, NULL);
    pthread_cond_init(&worker->cond, NULL);

    /* 1. Enqueue 12 entries (seq 1..12) into initial 16-slot ring buffer. */
    for (i = 1; i <= 12; i++)
    {
        uint64_t seq = i;
        memset(&fence_info, 0, sizeof(fence_info));
        fence_info.vk_semaphore = g_test.sem_q0;
        fence_info.vk_semaphore_value = seq;
        fence_info.release_callback = ring_order_callback;
        memcpy(fence_info.userdata, &seq, sizeof(seq));
        hr = vkd3d_enqueue_timeline_semaphore(worker, &fence_info, NULL);
        CHECK(hr == S_OK, "1O ring enqueue %u failed (hr=0x%08x)", i, (unsigned int)hr);
    }
    CHECK(worker->enqueued_fences_cap == 16 && worker->enqueued_fences_head == 0 &&
            worker->enqueued_fence_count == 12,
            "1O initial ring state mismatch (cap=%u head=%u count=%u)",
            worker->enqueued_fences_cap, worker->enqueued_fences_head, worker->enqueued_fence_count);

    /* 2. Partial retire of 1..8 advances head in O(1) to 8 with 4 entries left. */
    g_test.val_q0 = 8;
    d3d12_device_inline_retire(device);
    CHECK(g_ring_log.count == 8 && worker->enqueued_fences_head == 8 &&
            worker->enqueued_fence_count == 4 && worker->enqueued_fences_cap == 16,
            "1O partial retire state mismatch (retired=%u head=%u count=%u cap=%u)",
            g_ring_log.count, worker->enqueued_fences_head, worker->enqueued_fence_count,
            worker->enqueued_fences_cap);

    /* 3. Enqueue 10 more entries (13..22) wrapping around cap=16 into [12..15] and [0..5]. */
    for (i = 13; i <= 22; i++)
    {
        uint64_t seq = i;
        memset(&fence_info, 0, sizeof(fence_info));
        fence_info.vk_semaphore = g_test.sem_q0;
        fence_info.vk_semaphore_value = seq;
        fence_info.release_callback = ring_order_callback;
        memcpy(fence_info.userdata, &seq, sizeof(seq));
        hr = vkd3d_enqueue_timeline_semaphore(worker, &fence_info, NULL);
        CHECK(hr == S_OK, "1O wrapped ring enqueue %u failed", i);
    }
    CHECK(worker->enqueued_fences_cap == 16 && worker->enqueued_fences_head == 8 &&
            worker->enqueued_fence_count == 14,
            "1O wrapped ring state mismatch (cap=%u head=%u count=%u)",
            worker->enqueued_fences_cap, worker->enqueued_fences_head, worker->enqueued_fence_count);

    /* 4. Partial retire across wrap boundary (9..18): [8..15] + [0..1] -> head becomes 2. */
    g_test.val_q0 = 18;
    d3d12_device_inline_retire(device);
    CHECK(g_ring_log.count == 18 && worker->enqueued_fences_head == 2 &&
            worker->enqueued_fence_count == 4 && worker->enqueued_fences_cap == 16,
            "1O cross-wrap retire mismatch (retired=%u head=%u count=%u cap=%u)",
            g_ring_log.count, worker->enqueued_fences_head, worker->enqueued_fence_count,
            worker->enqueued_fences_cap);

    /* 5. Enqueue 16 more entries (23..38): fills ring to 16 (head=2) then grows 16 -> 32
     *    and linearizes [2..15] + [0..1] into [0..15] with head=0! */
    for (i = 23; i <= 38; i++)
    {
        uint64_t seq = i;
        memset(&fence_info, 0, sizeof(fence_info));
        fence_info.vk_semaphore = g_test.sem_q0;
        fence_info.vk_semaphore_value = seq;
        fence_info.release_callback = ring_order_callback;
        memcpy(fence_info.userdata, &seq, sizeof(seq));
        hr = vkd3d_enqueue_timeline_semaphore(worker, &fence_info, NULL);
        CHECK(hr == S_OK, "1O growth ring enqueue %u failed", i);
    }
    CHECK(worker->enqueued_fences_cap == 32 && worker->enqueued_fences_head == 0 &&
            worker->enqueued_fence_count == 20,
            "1O ring growth across wrap mismatch (cap=%u head=%u count=%u)",
            worker->enqueued_fences_cap, worker->enqueued_fences_head, worker->enqueued_fence_count);

    /* 6. Drain all remaining entries (19..38) to empty -> head resets to 0, strict FIFO 1..38. */
    g_test.val_q0 = 38;
    d3d12_device_inline_retire(device);
    CHECK(g_ring_log.count == 38 && g_ring_log.all_complete &&
            worker->enqueued_fence_count == 0 && worker->enqueued_fences_head == 0 &&
            vkd3d_atomic_uint32_load_explicit(&worker->enqueued_fence_count_atomic,
                    vkd3d_memory_order_acquire) == 0 &&
            vkd3d_atomic_uint32_load_explicit(&device->inline_pending_fences,
                    vkd3d_memory_order_acquire) == 0,
            "1O full ring drain state mismatch (retired=%u count=%u head=%u)",
            g_ring_log.count, worker->enqueued_fence_count, worker->enqueued_fences_head);
    for (i = 0; i < 38; i++)
    {
        CHECK(g_ring_log.values[i] == (uint64_t)(i + 1),
                "1O ring FIFO mismatch at index %u: got %llu, expected %u",
                i, (unsigned long long)g_ring_log.values[i], i + 1);
    }

    /* 7. Empty -> 1 -> empty transition preserves head=0 and count=0. */
    {
        uint64_t seq = 39;
        memset(&fence_info, 0, sizeof(fence_info));
        fence_info.vk_semaphore = g_test.sem_q0;
        fence_info.vk_semaphore_value = seq;
        fence_info.release_callback = ring_order_callback;
        memcpy(fence_info.userdata, &seq, sizeof(seq));
        CHECK(vkd3d_enqueue_timeline_semaphore(worker, &fence_info, NULL) == S_OK,
                "1O empty->1 enqueue failed");
        g_test.val_q0 = 39;
        d3d12_device_inline_retire(device);
        CHECK(g_ring_log.count == 39 && g_ring_log.values[38] == 39 &&
                worker->enqueued_fence_count == 0 && worker->enqueued_fences_head == 0,
                "1O 1->empty transition failed (count=%u head=%u)",
                worker->enqueued_fence_count, worker->enqueued_fences_head);
    }

    vkd3d_free(worker->enqueued_fences);
    pthread_cond_destroy(&worker->cond);
    pthread_mutex_destroy(&worker->mutex);
    pthread_mutex_destroy(&device->memory_transfers.mutex);
    pthread_mutex_destroy(&device->inline_mutex);
    free(vq);
    free(q);
    free(device);

    /* 8. 1-list inline ExecuteCommandLists fast path + zero-memset VkSubmitInfo2/VkSemaphoreSubmitInfo. */
    {
        struct d3d12_device *dev2 = calloc(1, sizeof(*dev2));
        struct vkd3d_queue *vq2 = calloc(1, sizeof(*vq2));
        struct vkd3d_queue_family_info fam2;
        struct d3d12_command_queue *q2 = NULL;
        struct d3d12_command_allocator *alloc2 = NULL;
        struct d3d12_command_list *list2 = NULL;
        ID3D12CommandAllocatorVtbl alloc_vtbl;
        ID3D12CommandList *iface2;
        D3D12_COMMAND_QUEUE_DESC qdesc2;

        CHECK(dev2 && vq2, "1O ECL test alloc fixtures");
        if (dev2 && vq2)
        {
            memset(&alloc_vtbl, 0, sizeof(alloc_vtbl));
            alloc_vtbl.AddRef = fake_allocator_addref;
            alloc_vtbl.Release = fake_allocator_release;

            memset(&g_test, 0, sizeof(g_test));
            memset(&g_submit_test, 0, sizeof(g_submit_test));
            g_test.sem_q0 = (VkSemaphore)(uintptr_t)0x9100;
            g_test.val_q0 = 0;
            g_submit_test.submit_result = VK_SUCCESS;
            g_submit_test.next_handle = 0x20000;

            dev2->refcount = 10;
            dev2->inline_queues = true;
            dev2->inline_callbacks.pfn_bind_queue = fake_bind_queue;
            dev2->inline_callbacks.pfn_unbind_queue = fake_unbind_queue;
            dev2->vk_procs.vkGetSemaphoreCounterValue = fake_get_semaphore_counter_value;
            dev2->vk_procs.vkCreateSemaphore = fake_create_semaphore;
            dev2->vk_procs.vkDestroySemaphore = fake_destroy_semaphore;
            dev2->vk_procs.vkCreateCommandPool = fake_create_command_pool;
            dev2->vk_procs.vkDestroyCommandPool = fake_destroy_command_pool;
            dev2->vk_procs.vkAllocateCommandBuffers = fake_allocate_command_buffers;
            dev2->vk_procs.vkWaitSemaphores = fake_wait_semaphores;
            dev2->vk_procs.vkQueueWaitIdle = fake_queue_wait_idle;
            dev2->vk_procs.vkQueueSubmit2 = fake_queue_submit2_strict;
            pthread_mutex_init(&dev2->inline_mutex, NULL);
            pthread_mutex_init(&dev2->global_submission_mutex, NULL);
            pthread_mutex_init(&dev2->memory_transfers.mutex, NULL);
            pthread_mutex_init(&dev2->mutex, NULL);
            vkd3d_private_store_init(&dev2->private_store);

            vq2->vk_queue = (VkQueue)(uintptr_t)0x5100;
            vq2->device = dev2;
            vq2->vk_family_index = 0;
            vq2->vk_queue_index = 0;
            vq2->vk_queue_flags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
            vq2->submission_timeline = g_test.sem_q0;
            vq2->barrier_command_buffer = (VkCommandBuffer)(uintptr_t)0x5200;
            pthread_mutex_init(&vq2->mutex, NULL);
            pthread_mutex_init(&vq2->command_queue_mutex, NULL);
            dev2->memory_transfers.vkd3d_queue = vq2;

            memset(&fam2, 0, sizeof(fam2));
            fam2.queues = &vq2;
            fam2.queue_count = 1;
            fam2.vk_family_index = 0;
            fam2.vk_queue_flags = vq2->vk_queue_flags;
            dev2->queue_families[VKD3D_QUEUE_FAMILY_GRAPHICS] = &fam2;

            memset(&qdesc2, 0, sizeof(qdesc2));
            qdesc2.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
            qdesc2.NodeMask = 1;
            hr = d3d12_command_queue_create_inline(dev2, &qdesc2, (void *)(uintptr_t)0xF102, &q2);
            CHECK(hr == S_OK && q2 != NULL, "1O create inline queue (hr=0x%08x)", (unsigned int)hr);

            alloc2 = calloc(1, sizeof(*alloc2));
            if (q2 && alloc2 && SUCCEEDED(d3d12_command_list_create(dev2, 0, D3D12_COMMAND_LIST_TYPE_DIRECT, &list2)))
            {
                alloc2->ID3D12CommandAllocator_iface.lpVtbl = &alloc_vtbl;
                alloc2->refcount = 1;
                alloc2->internal_refcount = 1;
                alloc2->device = dev2;
                list2->is_recording = false;
                list2->submit_allocator = alloc2;
                list2->cmd.iterations[0].vk_command_buffer = (VkCommandBuffer)(uintptr_t)0x9200;
                list2->cmd.iteration_count = 1;
                iface2 = (ID3D12CommandList *)&list2->ID3D12GraphicsCommandList_iface;

                g_submit_test.last_cmd_count = 0;
                ID3D12CommandQueue_ExecuteCommandLists(&q2->ID3D12CommandQueue_iface, 1, &iface2);
                CHECK(g_submit_test.submit_calls == 1 && g_submit_test.last_cmd_count == 2 &&
                        g_submit_test.last_cmd_buffers[0] == (VkCommandBuffer)(uintptr_t)0x9200 &&
                        g_submit_test.last_cmd_buffers[1] == vq2->barrier_command_buffer &&
                        alloc2->internal_refcount == 2,
                        "1O 1-list inline ECL fast path mismatch (submits=%u cmds=%u iref=%ld)",
                        g_submit_test.submit_calls, g_submit_test.last_cmd_count,
                        (long)alloc2->internal_refcount);

                g_test.val_q0 = vq2->submission_timeline_count;
                d3d12_device_inline_retire(dev2);
                CHECK(alloc2->internal_refcount == 1,
                        "1O inline retire must release allocator refcount back to 1 (got %ld)",
                        (long)alloc2->internal_refcount);

                list2->submit_allocator = NULL;
                ID3D12GraphicsCommandList10_Release(&list2->ID3D12GraphicsCommandList_iface);
            }
            free(alloc2);
            if (q2)
                ID3D12CommandQueue_Release(&q2->ID3D12CommandQueue_iface);

            vkd3d_free(dev2->inline_command_queues);
            vkd3d_private_store_destroy(&dev2->private_store);
            pthread_mutex_destroy(&vq2->command_queue_mutex);
            pthread_mutex_destroy(&vq2->mutex);
            pthread_mutex_destroy(&dev2->mutex);
            pthread_mutex_destroy(&dev2->memory_transfers.mutex);
            pthread_mutex_destroy(&dev2->global_submission_mutex);
            pthread_mutex_destroy(&dev2->inline_mutex);
        }
        free(vq2);
        free(dev2);
    }
}

int main(void)
{
    test_trylock();
    test_memory_transfer_fastpaths();
    test_inline_retire_fastpaths();
    test_abi16_submission_timeline_and_zero_alloc_ecl();
    test_fast_path_1k_inline_barrier_command_buffer();
    test_fast_path_1o_ring_buffer_and_inline_ecl();

    printf("ddi-inline-retire-fastpath: %u checks, %u failures\n", checks, failures);
    return failures ? 1 : 0;
}
