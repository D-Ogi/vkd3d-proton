/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: LGPL-2.1-or-later */
/* Headless host regression tests for process-termination DLL_PROCESS_DETACH
 * handling and shader disk cache durability across ExitProcess. No GPU. */

#define VKD3D_DBG_CHANNEL VKD3D_DBG_CHANNEL_API

#include "../vkd3d/vkd3d_private.h"
#include "vkd3d_file_utils.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void vkd3d_set_embedder_shader_cache_path(const char *path, bool driver_without_disk_cache);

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

static unsigned int g_checks;
static unsigned int g_failures;

#define CHECK(cond, ...) do { \
    ++g_checks; \
    if (!(cond)) { \
        fprintf(stderr, "FAIL (%s:%d): ", __FILE__, __LINE__); \
        fprintf(stderr, __VA_ARGS__); \
        fprintf(stderr, "\n"); \
        ++g_failures; \
    } \
} while (0)

typedef int (__cdecl *pfn_arm_deadlock)(void);
typedef int (__cdecl *pfn_arm_sentinel)(int *);

/* ---- Vulkan pipeline cache stubs for headless Test 3 ---- */

#define TEST_CACHE_ENTRY_COUNT 8
#define TEST_DRIVER_BLOB_SIZE 1024u

static uint8_t g_expected_driver_blob[TEST_DRIVER_BLOB_SIZE];
static uint8_t g_loaded_driver_blob[TEST_DRIVER_BLOB_SIZE];
static size_t g_loaded_driver_blob_size;
static unsigned int g_create_pipeline_cache_calls;
static const uint8_t g_test_cache_uuid[VK_UUID_SIZE] = {
    0x10, 0x22, 0x34, 0x46, 0x58, 0x6a, 0x7c, 0x8e,
    0x91, 0xa3, 0xb5, 0xc7, 0xd9, 0xeb, 0xfd, 0x0f,
};

static void fill_expected_driver_blob(void)
{
    VkPipelineCacheHeaderVersionOne hdr;
    size_t i;

    memset(&hdr, 0, sizeof(hdr));
    hdr.headerSize = sizeof(hdr);
    hdr.headerVersion = VK_PIPELINE_CACHE_HEADER_VERSION_ONE;
    hdr.vendorID = 0x1002u;
    hdr.deviceID = 0x13feu;
    memcpy(hdr.pipelineCacheUUID, g_test_cache_uuid, VK_UUID_SIZE);
    memcpy(g_expected_driver_blob, &hdr, sizeof(hdr));
    for (i = sizeof(hdr); i < TEST_DRIVER_BLOB_SIZE; ++i)
        g_expected_driver_blob[i] = (uint8_t)((i * 37u + 0x5au) & 0xffu);
}

static VkResult VKAPI_CALL stub_vkCreatePipelineCache(VkDevice device,
        const VkPipelineCacheCreateInfo *info, const VkAllocationCallbacks *allocator,
        VkPipelineCache *cache)
{
    (void)device;
    (void)allocator;
    ++g_create_pipeline_cache_calls;
    g_loaded_driver_blob_size = info->initialDataSize;
    if (info->pInitialData && info->initialDataSize > 0 &&
            info->initialDataSize <= sizeof(g_loaded_driver_blob))
    {
        memcpy(g_loaded_driver_blob, info->pInitialData, info->initialDataSize);
    }
    *cache = (VkPipelineCache)(uintptr_t)0x12345678u;
    return VK_SUCCESS;
}

static VkResult VKAPI_CALL stub_vkGetPipelineCacheData(VkDevice device,
        VkPipelineCache cache, size_t *data_size, void *data)
{
    (void)device;
    (void)cache;
    if (!data)
    {
        *data_size = TEST_DRIVER_BLOB_SIZE;
        return VK_SUCCESS;
    }
    if (*data_size < TEST_DRIVER_BLOB_SIZE)
    {
        *data_size = TEST_DRIVER_BLOB_SIZE;
        return VK_INCOMPLETE;
    }
    memcpy(data, g_expected_driver_blob, TEST_DRIVER_BLOB_SIZE);
    *data_size = TEST_DRIVER_BLOB_SIZE;
    return VK_SUCCESS;
}

static void VKAPI_CALL stub_vkDestroyPipelineCache(VkDevice device,
        VkPipelineCache cache, const VkAllocationCallbacks *allocator)
{
    (void)device;
    (void)cache;
    (void)allocator;
}

static void init_fake_device(struct d3d12_device *device)
{
    memset(device, 0, sizeof(*device));
    device->refcount = 1;
    device->inline_queues = true;
    device->shader_interface_key = 0x564b443344313201ull;
    device->device_info.properties2.properties.vendorID = 0x1002u;
    device->device_info.properties2.properties.deviceID = 0x13feu;
    device->device_info.properties2.properties.driverVersion = 0x00400001u;
    memcpy(device->device_info.properties2.properties.pipelineCacheUUID,
            g_test_cache_uuid, VK_UUID_SIZE);
    device->device_info.vulkan_1_2_properties.driverID = VK_DRIVER_ID_MESA_RADV;
    device->vk_device = (VkDevice)(uintptr_t)0x1000u;
    device->vk_procs.vkCreatePipelineCache = stub_vkCreatePipelineCache;
    device->vk_procs.vkGetPipelineCacheData = stub_vkGetPipelineCacheData;
    device->vk_procs.vkDestroyPipelineCache = stub_vkDestroyPipelineCache;
}

static void make_entry_compat_and_payload(unsigned int idx,
        struct vkd3d_pipeline_cache_compatibility *compat,
        uint8_t *buf, size_t *out_len)
{
    size_t len = 117u + idx * 19u;
    size_t j;

    memset(compat, 0, sizeof(*compat));
    compat->state_desc_compat_hash = 0x1000000000000001ull + (uint64_t)idx;
    compat->root_signature_compat_hash = 0x2000000000000001ull + (uint64_t)idx * 17ull;
    for (j = 0; j < len; ++j)
        buf[j] = (uint8_t)(((idx + 1u) * 53u + j * 13u) & 0xffu);
    *out_len = len;
}

/* Stream entry header layout matching libs/vkd3d/cache.c (24 bytes). */
struct test_stream_entry_hdr
{
    uint64_t hash;
    uint64_t checksum;
    uint32_t size;
    uint32_t type;
};

struct bg_tmp_writer_ctx
{
    char path[VKD3D_PATH_MAX + 64];
    HANDLE ready_event;
};

static DWORD WINAPI bg_tmp_writer_thread(LPVOID param)
{
    struct bg_tmp_writer_ctx *ctx = (struct bg_tmp_writer_ctx *)param;
    uint8_t chunk[64];
    FILE *f;

    memset(chunk, 0xa5, sizeof(chunk));
    f = vkd3d_file_open(ctx->path, "wb");
    if (f)
    {
        fwrite(chunk, 1, sizeof(chunk), f);
        fflush(f);
        SetEvent(ctx->ready_event);
        for (;;)
        {
            fwrite(chunk, 1, sizeof(chunk), f);
            Sleep(1);
        }
    }
    SetEvent(ctx->ready_event);
    return 0;
}

/* ---- Child process entry points ---- */

static int run_child_deadlock(const char *helper_dll)
{
    HMODULE mod;
    FARPROC proc;
    pfn_arm_deadlock arm = NULL;

    mod = LoadLibraryA(helper_dll);
    if (!mod)
        return 10;
    proc = GetProcAddress(mod, "vkd3d_detach_helper_arm_deadlock");
    if (!proc)
        return 11;
    memcpy(&arm, &proc, sizeof(arm));
    if (!arm())
        return 12;
    ExitProcess(0);
}

static int run_child_engine_exit(const char *vkd3d_dll)
{
    HMODULE mod;

    mod = LoadLibraryA(vkd3d_dll);
    if (!mod)
        return 20;
    if (!GetProcAddress(mod, "Bc250Vkd3dEngineGetFuncs"))
        return 21;
    ExitProcess(0);
}

static int run_child_cache_writer(const char *vkd3d_dll, const char *cache_dir)
{
    static struct d3d12_device device;
    static struct vkd3d_pipeline_library_disk_cache cache;
    static struct bg_tmp_writer_ctx bg_ctx;
    struct vkd3d_pipeline_cache_compatibility compat;
    struct test_stream_entry_hdr torn_hdr;
    uint8_t payload[512];
    size_t len;
    HMODULE mod;
    HANDLE bg_thread;
    unsigned int i;
    DWORD deadline;

    fill_expected_driver_blob();
    mod = LoadLibraryA(vkd3d_dll);
    if (!mod || !GetProcAddress(mod, "Bc250Vkd3dEngineGetFuncs"))
        return 30;

    init_fake_device(&device);
    vkd3d_config_flag_global_add(VKD3D_CONFIG_FLAG(GLOBAL_PIPELINE_CACHE));
    vkd3d_set_embedder_shader_cache_path(cache_dir, true);

    if (FAILED(vkd3d_pipeline_library_init_disk_cache(&cache, &device)))
        return 31;
    if (!cache.library || !cache.vk_pipeline_cache)
        return 32;

    /* Commit N = 8 valid FNV-1a checksummed VKS4 stream-archive entries. */
    for (i = 0; i < TEST_CACHE_ENTRY_COUNT; ++i)
    {
        uint64_t key;
        make_entry_compat_and_payload(i, &compat, payload, &len);
        key = vkd3d_pipeline_cache_compatibility_condense(&compat);
        vkd3d_pipeline_library_disk_cache_notify_blob_insert(&cache, key, 2u /* PIPELINE */, payload, len);
    }
    if (!cache.stream_archive_write_file)
        return 33;
    fflush(cache.stream_archive_write_file);

    /* Commit a valid checksummed *.cache.driver file via the real .tmp + atomic rename path. */
    cache.driver_last_save_ns = 0;
    for (i = 0; i < 64; ++i)
        vkd3d_pipeline_library_driver_cache_notify(&cache);
    if (cache.driver_save_work)
        WaitForThreadpoolWorkCallbacks(cache.driver_save_work, FALSE);

    deadline = GetTickCount() + 3000u;
    while (GetFileAttributesA(cache.driver_path) == INVALID_FILE_ATTRIBUTES)
    {
        if ((int)(GetTickCount() - deadline) >= 0)
            return 34;
        Sleep(5);
    }

    /* Append a genuinely truncated/sliced 9th entry to the still-open *.cache.write. */
    make_entry_compat_and_payload(TEST_CACHE_ENTRY_COUNT, &compat, payload, &len);
    torn_hdr.hash = vkd3d_pipeline_cache_compatibility_condense(&compat);
    torn_hdr.checksum = 0xdeadbeefcafebabeull;
    torn_hdr.size = (uint32_t)len;
    torn_hdr.type = 2u;
    fwrite(&torn_hdr, sizeof(torn_hdr), 1, cache.stream_archive_write_file);
    fwrite(payload, 1, len / 2, cache.stream_archive_write_file);
    fflush(cache.stream_archive_write_file);

    /* Start a background thread actively writing an incomplete *.cache.driver.<pid>.999.tmp. */
    snprintf(bg_ctx.path, sizeof(bg_ctx.path), "%s.%lu.999.tmp",
            cache.driver_path, (unsigned long)GetCurrentProcessId());
    bg_ctx.ready_event = CreateEventA(NULL, TRUE, FALSE, NULL);
    if (!bg_ctx.ready_event)
        return 35;
    bg_thread = CreateThread(NULL, 0, bg_tmp_writer_thread, &bg_ctx, 0, NULL);
    if (!bg_thread)
        return 36;
    if (WaitForSingleObject(bg_ctx.ready_event, 3000) != WAIT_OBJECT_0)
        return 37;

    /* Exit immediately without closing stream_archive_write_file, stopping the
     * background .tmp writer, flushing the disk cache, or calling FreeLibrary. */
    ExitProcess(0);
}

static int run_child_cache_reader(const char *vkd3d_dll, const char *cache_dir)
{
    static struct d3d12_device device;
    static struct vkd3d_pipeline_library_disk_cache cache;
    struct vkd3d_pipeline_cache_compatibility compat;
    struct d3d12_cached_pipeline_state cached;
    uint8_t payload[512];
    size_t len;
    uint64_t key9;
    unsigned int i;
    HRESULT hr;
    HMODULE mod;

    fill_expected_driver_blob();
    mod = LoadLibraryA(vkd3d_dll);
    CHECK(mod != NULL, "reader failed to load %s", vkd3d_dll);

    init_fake_device(&device);
    vkd3d_config_flag_global_add(VKD3D_CONFIG_FLAG(GLOBAL_PIPELINE_CACHE));
    vkd3d_set_embedder_shader_cache_path(cache_dir, true);

    /* Pass A: recover all 8 committed entries + intact driver cache, skipping torn 9th entry. */
    g_create_pipeline_cache_calls = 0;
    g_loaded_driver_blob_size = 0;
    memset(g_loaded_driver_blob, 0, sizeof(g_loaded_driver_blob));
    hr = vkd3d_pipeline_library_init_disk_cache(&cache, &device);
    CHECK(SUCCEEDED(hr) && cache.library != NULL, "init_disk_cache pass A failed: hr=0x%x", (unsigned)hr);
    CHECK(g_create_pipeline_cache_calls == 1, "expected 1 vkCreatePipelineCache call, got %u",
            g_create_pipeline_cache_calls);
    CHECK(g_loaded_driver_blob_size == TEST_DRIVER_BLOB_SIZE,
            "driver cache size mismatch: got %zu expected %u",
            g_loaded_driver_blob_size, TEST_DRIVER_BLOB_SIZE);
    CHECK(memcmp(g_loaded_driver_blob, g_expected_driver_blob, TEST_DRIVER_BLOB_SIZE) == 0,
            "driver cache payload corrupted across interrupted .tmp write");

    CHECK(cache.library->pso_map.used_count == TEST_CACHE_ENTRY_COUNT,
            "expected %u recovered stream entries, got %zu",
            TEST_CACHE_ENTRY_COUNT, (size_t)cache.library->pso_map.used_count);

    for (i = 0; i < TEST_CACHE_ENTRY_COUNT; ++i)
    {
        make_entry_compat_and_payload(i, &compat, payload, &len);
        memset(&cached, 0, sizeof(cached));
        hr = vkd3d_pipeline_library_find_cached_blob_from_disk_cache(&cache, &compat, &cached);
        CHECK(SUCCEEDED(hr), "entry %u missing after ExitProcess", i);
        if (SUCCEEDED(hr))
        {
            CHECK(cached.blob.CachedBlobSizeInBytes == len,
                    "entry %u size mismatch: got %zu expected %zu",
                    i, (size_t)cached.blob.CachedBlobSizeInBytes, len);
            CHECK(cached.blob.pCachedBlob != NULL &&
                    memcmp(cached.blob.pCachedBlob, payload, len) == 0,
                    "entry %u payload mismatch", i);
        }
    }

    /* Torn 9th entry must have been cleanly skipped. */
    make_entry_compat_and_payload(TEST_CACHE_ENTRY_COUNT, &compat, payload, &len);
    memset(&cached, 0, sizeof(cached));
    hr = vkd3d_pipeline_library_find_cached_blob_from_disk_cache(&cache, &compat, &cached);
    CHECK(FAILED(hr), "torn 9th entry unexpectedly accepted");

    /* Write fresh 9th entry cleanly and flush. */
    key9 = vkd3d_pipeline_cache_compatibility_condense(&compat);
    vkd3d_pipeline_library_disk_cache_notify_blob_insert(&cache, key9, 2u /* PIPELINE */, payload, len);
    CHECK(cache.stream_archive_write_file != NULL, "fresh 9th entry write file did not open");
    if (cache.stream_archive_write_file)
        fflush(cache.stream_archive_write_file);
    vkd3d_pipeline_library_flush_disk_cache(&cache);

    /* Pass B: re-open to exercise real two-file merge (truncating torn tail in *.cache + appending entry 9). */
    hr = vkd3d_pipeline_library_init_disk_cache(&cache, &device);
    CHECK(SUCCEEDED(hr) && cache.library != NULL, "init_disk_cache pass B failed: hr=0x%x", (unsigned)hr);
    CHECK(cache.library->pso_map.used_count == TEST_CACHE_ENTRY_COUNT + 1u,
            "expected %u entries after merge, got %zu",
            TEST_CACHE_ENTRY_COUNT + 1u, (size_t)cache.library->pso_map.used_count);
    for (i = 0; i <= TEST_CACHE_ENTRY_COUNT; ++i)
    {
        make_entry_compat_and_payload(i, &compat, payload, &len);
        memset(&cached, 0, sizeof(cached));
        hr = vkd3d_pipeline_library_find_cached_blob_from_disk_cache(&cache, &compat, &cached);
        CHECK(SUCCEEDED(hr) && cached.blob.CachedBlobSizeInBytes == len &&
                memcmp(cached.blob.pCachedBlob, payload, len) == 0,
                "post-merge entry %u verification failed", i);
    }
    vkd3d_pipeline_library_flush_disk_cache(&cache);
    if (mod)
        FreeLibrary(mod);
    printf("cache-reader: %u checks, %u failures\n", g_checks, g_failures);
    return g_failures ? 1 : 0;
}

/* ---- Parent helpers (all child processes spawned with CREATE_NO_WINDOW) ---- */

static bool run_child_process(const char *args, DWORD timeout_ms,
        DWORD *out_wait, DWORD *out_exit_code, DWORD *out_elapsed_ms)
{
    char exe_path[MAX_PATH];
    char cmdline[MAX_PATH * 4];
    STARTUPINFOA si;
    PROCESS_INFORMATION pi;
    DWORD t0, wait_rc, exit_code = 0xffffffffu;

    if (!GetModuleFileNameA(NULL, exe_path, sizeof(exe_path)))
        return false;
    snprintf(cmdline, sizeof(cmdline), "\"%s\" %s", exe_path, args);
    memset(&si, 0, sizeof(si));
    si.cb = sizeof(si);
    memset(&pi, 0, sizeof(pi));

    t0 = GetTickCount();
    if (!CreateProcessA(NULL, cmdline, NULL, NULL, FALSE, CREATE_NO_WINDOW, NULL, NULL, &si, &pi))
        return false;

    wait_rc = WaitForSingleObject(pi.hProcess, timeout_ms);
    *out_elapsed_ms = GetTickCount() - t0;
    if (wait_rc == WAIT_OBJECT_0)
        GetExitCodeProcess(pi.hProcess, &exit_code);
    else
    {
        TerminateProcess(pi.hProcess, 124);
        WaitForSingleObject(pi.hProcess, 2000);
    }
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    *out_wait = wait_rc;
    *out_exit_code = exit_code;
    return true;
}

static void remove_temp_dir_recursive(const char *dir)
{
    char pattern[MAX_PATH * 2];
    char file_path[MAX_PATH * 2];
    WIN32_FIND_DATAA fd;
    HANDLE h;

    snprintf(pattern, sizeof(pattern), "%s\\*", dir);
    h = FindFirstFileA(pattern, &fd);
    if (h != INVALID_HANDLE_VALUE)
    {
        do
        {
            if (strcmp(fd.cFileName, ".") == 0 || strcmp(fd.cFileName, "..") == 0)
                continue;
            snprintf(file_path, sizeof(file_path), "%s\\%s", dir, fd.cFileName);
            DeleteFileA(file_path);
        } while (FindNextFileA(h, &fd));
        FindClose(h);
    }
    RemoveDirectoryA(dir);
}

int main(int argc, char **argv)
{
    char args[MAX_PATH * 3];
    DWORD wait_rc = 0, exit_code = 0, elapsed_ms = 0;

    if (argc == 3 && strcmp(argv[1], "--child-deadlock") == 0)
        return run_child_deadlock(argv[2]);
    if (argc == 3 && strcmp(argv[1], "--child-engine-exit") == 0)
        return run_child_engine_exit(argv[2]);
    if (argc == 4 && strcmp(argv[1], "--child-cache-writer") == 0)
        return run_child_cache_writer(argv[2], argv[3]);
    if (argc == 4 && strcmp(argv[1], "--child-cache-reader") == 0)
        return run_child_cache_reader(argv[2], argv[3]);

    if (argc == 3 && strcmp(argv[1], "--red-only") == 0)
    {
        snprintf(args, sizeof(args), "--child-deadlock \"%s\"", argv[2]);
        CHECK(run_child_process(args, 2000, &wait_rc, &exit_code, &elapsed_ms),
                "failed to spawn unpatched deadlock child");
        printf("[RED] unpatched helper wait_rc=%lu (WAIT_TIMEOUT=%lu) elapsed=%lu ms\n",
                (unsigned long)wait_rc, (unsigned long)WAIT_TIMEOUT, (unsigned long)elapsed_ms);
        CHECK(wait_rc == WAIT_TIMEOUT, "expected unpatched helper to deadlock on ExitProcess");
        return g_failures ? 1 : 0;
    }

    if (argc < 4)
    {
        fprintf(stderr, "usage: %s <vkd3d_dll> <patched_helper_dll> <unpatched_helper_dll>\n", argv[0]);
        return 2;
    }

    {
        const char *vkd3d_dll = argv[1];
        const char *patched_helper = argv[2];
        const char *unpatched_helper = argv[3];
        char temp_root[MAX_PATH];
        char cache_dir[MAX_PATH * 2];
        int cycle;

        /* Test 1c: Positive FreeLibrary control (3x load -> arm atexit sentinel -> FreeLibrary).
         * Run before Test 1b so the patched helper DLL is already warmed in OS page cache. */
        for (cycle = 0; cycle < 3; ++cycle)
        {
            int sentinel = -1;
            HMODULE mod = LoadLibraryA(patched_helper);
            pfn_arm_sentinel arm_s;

            CHECK(mod != NULL, "cycle %d: LoadLibraryA(%s) failed", cycle, patched_helper);
            if (mod)
            {
                FARPROC proc = GetProcAddress(mod, "vkd3d_detach_helper_arm_sentinel");
                arm_s = NULL;
                if (proc)
                    memcpy(&arm_s, &proc, sizeof(arm_s));
                CHECK(arm_s != NULL && arm_s(&sentinel) == 1 && sentinel == 0,
                        "cycle %d: failed to arm FreeLibrary sentinel", cycle);
                CHECK(FreeLibrary(mod) != 0, "cycle %d: FreeLibrary failed", cycle);
                CHECK(sentinel == 1, "cycle %d: FreeLibrary did not run CRT atexit (sentinel=%d)",
                        cycle, sentinel);
            }
        }
        printf("Test 1c [GREEN] FreeLibrary positive control: 3/3 cycles ran CRT atexit\n");

        /* Test 1a: RED proof on unpatched helper DLL. */
        snprintf(args, sizeof(args), "--child-deadlock \"%s\"", unpatched_helper);
        CHECK(run_child_process(args, 2000, &wait_rc, &exit_code, &elapsed_ms),
                "failed to spawn unpatched deadlock child");
        CHECK(wait_rc == WAIT_TIMEOUT,
                "unpatched helper did not deadlock as expected (wait_rc=%lu exit=%lu)",
                (unsigned long)wait_rc, (unsigned long)exit_code);
        printf("Test 1a [RED] unpatched detach deadlock reproduced: WAIT_TIMEOUT (%lu ms)\n",
                (unsigned long)elapsed_ms);

        /* Test 1b: GREEN proof on patched helper DLL. */
        snprintf(args, sizeof(args), "--child-deadlock \"%s\"", patched_helper);
        CHECK(run_child_process(args, 5000, &wait_rc, &exit_code, &elapsed_ms),
                "failed to spawn patched deadlock child");
        CHECK(wait_rc == WAIT_OBJECT_0 && exit_code == 0 && elapsed_ms < 1000,
                "patched helper failed exit check (wait=%lu exit=%lu elapsed=%lu ms)",
                (unsigned long)wait_rc, (unsigned long)exit_code, (unsigned long)elapsed_ms);
        printf("Test 1b [GREEN] patched detach exited cleanly: code=%lu in %lu ms\n",
                (unsigned long)exit_code, (unsigned long)elapsed_ms);

        /* Test 2: Real shipped amdgpu_wddm_vkd3d.dll smoke (3x Load/Free + child ExitProcess). */
        for (cycle = 0; cycle < 3; ++cycle)
        {
            HMODULE mod = LoadLibraryA(vkd3d_dll);
            CHECK(mod != NULL, "engine smoke cycle %d: LoadLibraryA(%s) failed (err=%lu)",
                    cycle, vkd3d_dll, (unsigned long)GetLastError());
            if (mod)
            {
                CHECK(GetProcAddress(mod, "Bc250Vkd3dEngineGetFuncs") != NULL,
                        "engine smoke cycle %d: missing Bc250Vkd3dEngineGetFuncs export", cycle);
                CHECK(FreeLibrary(mod) != 0, "engine smoke cycle %d: FreeLibrary failed", cycle);
            }
        }
        snprintf(args, sizeof(args), "--child-engine-exit \"%s\"", vkd3d_dll);
        CHECK(run_child_process(args, 5000, &wait_rc, &exit_code, &elapsed_ms),
                "failed to spawn engine exit child");
        CHECK(wait_rc == WAIT_OBJECT_0 && exit_code == 0 && elapsed_ms < 1000,
                "engine exit child failed (wait=%lu exit=%lu elapsed=%lu ms)",
                (unsigned long)wait_rc, (unsigned long)exit_code, (unsigned long)elapsed_ms);
        printf("Test 2 [GREEN] real amdgpu_wddm_vkd3d.dll smoke: 3x FreeLibrary + child ExitProcess(0) in %lu ms\n",
                (unsigned long)elapsed_ms);

        /* Test 3: Two-process shader disk cache durability across ExitProcess during write. */
        CHECK(GetTempPathA(sizeof(temp_root), temp_root) > 0, "GetTempPathA failed");
        snprintf(cache_dir, sizeof(cache_dir), "%svkd3d-detach-cache-%lu-%lu",
                temp_root, (unsigned long)GetCurrentProcessId(), (unsigned long)GetTickCount());
        CHECK(CreateDirectoryA(cache_dir, NULL) || GetLastError() == ERROR_ALREADY_EXISTS,
                "CreateDirectoryA(%s) failed", cache_dir);

        snprintf(args, sizeof(args), "--child-cache-writer \"%s\" \"%s\"", vkd3d_dll, cache_dir);
        CHECK(run_child_process(args, 10000, &wait_rc, &exit_code, &elapsed_ms),
                "failed to spawn cache writer child");
        CHECK(wait_rc == WAIT_OBJECT_0 && exit_code == 0,
                "cache writer child failed (wait=%lu exit=%lu elapsed=%lu ms)",
                (unsigned long)wait_rc, (unsigned long)exit_code, (unsigned long)elapsed_ms);
        printf("Test 3a [GREEN] cache writer committed 8 entries + driver cache, started torn 9th + .tmp, exited %lu in %lu ms\n",
                (unsigned long)exit_code, (unsigned long)elapsed_ms);

        snprintf(args, sizeof(args), "--child-cache-reader \"%s\" \"%s\"", vkd3d_dll, cache_dir);
        CHECK(run_child_process(args, 10000, &wait_rc, &exit_code, &elapsed_ms),
                "failed to spawn cache reader child");
        CHECK(wait_rc == WAIT_OBJECT_0 && exit_code == 0,
                "cache reader child failed (wait=%lu exit=%lu elapsed=%lu ms)",
                (unsigned long)wait_rc, (unsigned long)exit_code, (unsigned long)elapsed_ms);
        printf("Test 3b [GREEN] cache reader recovered 8/8 entries + intact driver cache + merged fresh 9th in %lu ms\n",
                (unsigned long)elapsed_ms);

        remove_temp_dir_recursive(cache_dir);
    }

    printf("ddi-dll-detach: %u checks, %u failures\n", g_checks, g_failures);
    return g_failures ? 1 : 0;
}
