/* SPDX-License-Identifier: MIT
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

    /* 5. Wave 6A bounded try_only retirement: enqueue 10 completed entries on q0;
     *    try_only retires exactly VKD3D_INLINE_RETIRE_TRY_MAX_ENTRIES (4) per call, and
     *    full d3d12_device_inline_retire drains the remaining entries to 0 with no leak/underflow. */
    {
        unsigned int cb_before = g_test.callback_calls;
        unsigned int i;

        g_test.val_q0 = 100;
        for (i = 0; i < 10; i++)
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
                        vkd3d_memory_order_acquire) == 10u - VKD3D_INLINE_RETIRE_TRY_MAX_ENTRIES &&
                vkd3d_atomic_uint32_load_explicit(&device->inline_pending_fences,
                        vkd3d_memory_order_acquire) == 10u - VKD3D_INLINE_RETIRE_TRY_MAX_ENTRIES,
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

        /* Second try_only retires another 4 entries, leaving 2; blocking retire drains remaining 2 to 0. */
        d3d12_device_inline_retire_ex(device, true);
        CHECK(g_test.callback_calls == cb_before + 2u * VKD3D_INLINE_RETIRE_TRY_MAX_ENTRIES &&
                vkd3d_atomic_uint32_load_explicit(&device->inline_pending_fences,
                        vkd3d_memory_order_acquire) == 10u - 2u * VKD3D_INLINE_RETIRE_TRY_MAX_ENTRIES,
                "second try_only retired another %u entries (dev=%u)",
                (unsigned int)VKD3D_INLINE_RETIRE_TRY_MAX_ENTRIES,
                vkd3d_atomic_uint32_load_explicit(&device->inline_pending_fences,
                        vkd3d_memory_order_acquire));

        d3d12_device_inline_retire(device);
        CHECK(g_test.callback_calls == cb_before + 10u &&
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
        unsigned int cb_before = g_test.callback_calls;
        unsigned int polls_q0_before = g_test.polls_q0;
        unsigned int polls_q1_before = g_test.polls_q1;
        unsigned int i;

        g_test.val_q0 = 200;
        g_test.val_q1 = 200;
        for (i = 0; i < 6; i++)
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
                        vkd3d_memory_order_acquire) == 6u - VKD3D_INLINE_RETIRE_TRY_MAX_ENTRIES &&
                vkd3d_atomic_uint32_load_explicit(&q1->fence_worker.enqueued_fence_count_atomic,
                        vkd3d_memory_order_acquire) == 6u - VKD3D_INLINE_RETIRE_TRY_MAX_ENTRIES &&
                vkd3d_atomic_uint32_load_explicit(&device->inline_pending_fences,
                        vkd3d_memory_order_acquire) == 12u - 2u * VKD3D_INLINE_RETIRE_TRY_MAX_ENTRIES,
                "single-pass try_only polled each queue once and retired %u each (q0=%u q1=%u dev=%u)",
                (unsigned int)VKD3D_INLINE_RETIRE_TRY_MAX_ENTRIES,
                vkd3d_atomic_uint32_load_explicit(&q0->fence_worker.enqueued_fence_count_atomic,
                        vkd3d_memory_order_acquire),
                vkd3d_atomic_uint32_load_explicit(&q1->fence_worker.enqueued_fence_count_atomic,
                        vkd3d_memory_order_acquire),
                vkd3d_atomic_uint32_load_explicit(&device->inline_pending_fences,
                        vkd3d_memory_order_acquire));

        d3d12_device_inline_retire(device);
        CHECK(g_test.callback_calls == cb_before + 12u &&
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

int main(void)
{
    test_trylock();
    test_memory_transfer_fastpaths();
    test_inline_retire_fastpaths();

    printf("ddi-inline-retire-fastpath: %u checks, %u failures\n", checks, failures);
    return failures ? 1 : 0;
}
