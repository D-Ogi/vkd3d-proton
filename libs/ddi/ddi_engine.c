/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: LGPL-2.1-or-later
 *
 * amdgpu_wddm_vkd3d.dll: vkd3d-proton as the engine behind the BC-250 system D3D12 user-mode driver.
 * The contract is bc250_vkd3d_engine.h; this file only adapts it to vkd3d-proton's public create path
 * (vkd3d_create_instance, vkd3d_create_device), the same path d3d12core.dll takes, without the DXGI
 * adapter lookup, the Vulkan loader and the WSI extensions: the shell owns adapter, driver and present.
 */

#define VKD3D_DBG_CHANNEL VKD3D_DBG_CHANNEL_API

#define VK_NO_PROTOTYPES
#include "vkd3d.h"
#include "vkd3d_debug.h"
#include "vkd3d_core_interface.h"
#include "vkd3d_shader.h"

#include "bc250_vkd3d_engine.h"
#include "vkd3d_bc250_surface.h"
#include "ddi_cache_policy.h"
#include "ddi_physical_device.h"

#include <stdlib.h>
#include <string.h>

/* libs/vkd3d/device.c: VKD3D_CONFIG defaults of the embedding module. */
void vkd3d_config_set_embedder_defaults(const char *config);

/* libs/vkd3d/cache.c: directory of the disk cache when VKD3D_SHADER_CACHE_PATH is not set, and whether the driver
 * lacks a disk cache of its own (the archive then keeps SPIR-V, and the device persists a VkPipelineCache). */
void vkd3d_set_embedder_shader_cache_path(const char *path, bool driver_without_disk_cache);

/* The disk cache lives per user, as a vendor driver's shader cache does: %LOCALAPPDATA%\amdgpu-wddm\vkd3d, one
 * vkd3d-proton.<program>.cache pair per application. vkd3d-proton's own default is the process's working
 * directory, which for a system driver is the application's and often read-only (Program Files): with that
 * default a game recompiled every pipeline on every start. Without a usable per-user directory the engine
 * keeps V6's behaviour: no disk cache, applications' own ID3D12PipelineLibrary caches keep working.
 * In the inline queue mode (V7) the cache starts no thread: libvkd3d merges and parses the archive during
 * CreateDevice, and the thread that creates a pipeline appends it to the write archive (libs/vkd3d/cache.c).
 * The text of V6 and V7 in bc250_vkd3d_engine.h (no files, the disk cache refused in INLINE) predates this; the
 * header keeps its pinned revision until the next one.
 * Two routes, chosen per process by bc250_driver_has_disk_cache:
 * - Shader module identifiers, when hosted RADV keeps its own disk cache in this process (Mesa builds it on
 *   Windows since its commit "meson: Allow the shader cache on Windows": %LOCALAPPDATA%\mesa_shader_cache, for a
 *   user account only). The archive keeps the names of the pipelines in that cache and their descriptions, not
 *   SPIR-V, and the binaries live once, in the driver's cache. A pipeline whose binary the driver no longer has is
 *   translated again and compiled.
 * - Full SPIR-V and a driver cache file, when RADV has none (LocalSystem and other service accounts, no
 *   %LOCALAPPDATA%, MESA_SHADER_CACHE_DISABLE): SPIR-V saves the DXIL and DXBC translation on every later start, and
 *   the device creates every pipeline with one VkPipelineCache and persists it next to the archive
 *   (vkd3d-proton.<program>.cache.driver): loaded at CreateDevice, saved by a pipeline-creating thread at most every
 *   2 s after 64 new pipelines, by a submitting thread once no pipeline was created for 2 s, and at the device's
 *   final Release. Those engine callers' threads only take the data (vkGetPipelineCacheData); a work item of the
 *   process thread pool writes the file, and the opt-in pipeline log, holding a reference to this module until it
 *   is done, so no caller, final Release or FreeLibrary waits for the disk, and the device still starts no thread of
 *   its own. A new driver build discards the file; a new engine build starts the archive over but keeps this file.
 * The directory has a budget (BC250_CACHE_BUDGET_BYTES, bc250_trim_cache_directory). The path is read and created
 * with the wide calls and given to libvkd3d in UTF-8, whose file calls are wide too, so any user name works. */

/* Whether hosted RADV keeps a disk cache in this process: Mesa's rules (src/util/disk_cache_os.c
 * disk_cache_generate_cache_dir and src/util/disk_cache.c disk_cache_enabled) for the release flavour, where only
 * %LOCALAPPDATA% of a user account names the directory. A lab variable that names another directory
 * (MESA_SHADER_CACHE_DIR) is not seen here: such a process takes the SPIR-V route, which works either way. */
static bool bc250_driver_has_disk_cache(void)
{
    union
    {
        TOKEN_USER user;
        BYTE data[sizeof(TOKEN_USER) + SECURITY_MAX_SID_SIZE];
    } token;
    HANDLE process_token;
    WCHAR value[16];
    bool user;
    DWORD size;

    /* GetCurrentProcessToken needs _WIN32_WINNT 0x0602, which libvkd3d does not set. */
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &process_token))
        return false;
    user = GetTokenInformation(process_token, TokenUser, &token, sizeof(token), &size) &&
            bc250_sid_has_driver_cache((const SID *)token.user.User.Sid);
    CloseHandle(process_token);
    if (!user)
        return false;
    if (!GetEnvironmentVariableW(L"LOCALAPPDATA", NULL, 0))
        return false;
    size = GetEnvironmentVariableW(L"MESA_SHADER_CACHE_DISABLE", value, ARRAYSIZE(value));
    if (!size)
        size = GetEnvironmentVariableW(L"MESA_GLSL_CACHE_DISABLE", value, ARRAYSIZE(value));
    return !(size && size < ARRAYSIZE(value) && bc250_option_is_true(value));
}

struct bc250_cache_file
{
    WCHAR name[MAX_PATH];
    size_t group;
};

/* Keeps the directory within BC250_CACHE_BUDGET_BYTES before the first device of the process opens a file in it:
 * deletes whole program groups (archive, write archive, driver cache file, leftovers), the least recently written
 * first. A file that another process holds open stays; the next start tries again. */
static void bc250_trim_cache_directory(const WCHAR *directory)
{
    const size_t prefix_length = wcslen(L"vkd3d-proton.");
    struct { size_t file, key_length; } *first = NULL;
    struct bc250_cache_group *groups = NULL;
    struct bc250_cache_file *files = NULL;
    WCHAR pattern[MAX_PATH], path[MAX_PATH];
    size_t file_count = 0, group_count = 0, key_length, i, j;
    WCHAR exe_path[MAX_PATH], *program;
    WIN32_FIND_DATAW data;
    ULARGE_INTEGER stamp;
    uint64_t remaining;
    DWORD length;
    HANDLE find;

    if (swprintf(pattern, ARRAYSIZE(pattern), L"%ls\\vkd3d-proton.*", directory) < 0)
        return;
    /* The group of this process: vkd3d-proton.<program>.cache (libvkd3d cache.c names it so). */
    length = GetModuleFileNameW(NULL, exe_path, ARRAYSIZE(exe_path));
    program = NULL;
    if (length && length < ARRAYSIZE(exe_path))
    {
        program = wcsrchr(exe_path, L'\\');
        program = program ? program + 1 : exe_path;
    }
    if (!(files = calloc(BC250_CACHE_MAX_FILES, sizeof(*files))) ||
            !(groups = calloc(BC250_CACHE_MAX_FILES, sizeof(*groups))) ||
            !(first = calloc(BC250_CACHE_MAX_FILES, sizeof(*first))))
        goto out;
    if ((find = FindFirstFileExW(pattern, FindExInfoBasic, &data, FindExSearchNameMatch, NULL,
            FIND_FIRST_EX_LARGE_FETCH)) == INVALID_HANDLE_VALUE)
        goto out;
    do
    {
        if ((data.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) ||
                !(key_length = bc250_cache_group_key_length(data.cFileName)))
            continue;
        if (file_count == BC250_CACHE_MAX_FILES)
            break;
        for (j = 0; j < group_count; ++j)
        {
            if (first[j].key_length == key_length && !_wcsnicmp(files[first[j].file].name, data.cFileName, key_length))
                break;
        }
        if (j == group_count)
        {
            first[j].file = file_count;
            first[j].key_length = key_length;
            groups[j].current = program && key_length == prefix_length + wcslen(program) + wcslen(L".cache") &&
                    !_wcsnicmp(data.cFileName + prefix_length, program, wcslen(program));
            ++group_count;
        }
        wcscpy_s(files[file_count].name, ARRAYSIZE(files[file_count].name), data.cFileName);
        files[file_count].group = j;
        groups[j].size += ((uint64_t)data.nFileSizeHigh << 32) | data.nFileSizeLow;
        stamp.LowPart = data.ftLastWriteTime.dwLowDateTime;
        stamp.HighPart = data.ftLastWriteTime.dwHighDateTime;
        if (stamp.QuadPart > groups[j].last_write)
            groups[j].last_write = stamp.QuadPart;
        ++file_count;
    } while (FindNextFileW(find, &data));
    FindClose(find);

    remaining = bc250_cache_plan_trim(groups, group_count, BC250_CACHE_BUDGET_BYTES);
    for (i = 0; i < file_count; ++i)
    {
        if (!groups[files[i].group].drop ||
                swprintf(path, ARRAYSIZE(path), L"%ls\\%ls", directory, files[i].name) < 0)
            continue;
        DeleteFileW(path);
    }
    for (j = 0; j < group_count; ++j)
    {
        if (groups[j].drop)
            INFO("Disk cache over its budget: dropped a program group of %llu bytes; %llu bytes stay.\n",
                    (unsigned long long)groups[j].size, (unsigned long long)remaining);
    }

out:
    free(first);
    free(files);
    free(groups);
}

/* Returns FALSE when no directory could be prepared. */
static BOOL bc250_prepare_cache_directory(void)
{
    static const WCHAR suffix[] = L"\\amdgpu-wddm";
    static const WCHAR leaf[] = L"\\vkd3d";
    char utf8_path[MAX_PATH];
    WCHAR path[MAX_PATH];
    bool driver_cache;
    DWORD length;
    int utf8_length;

    length = GetEnvironmentVariableW(L"LOCALAPPDATA", path, ARRAYSIZE(path));
    if (!length || length + ARRAYSIZE(suffix) + ARRAYSIZE(leaf) > ARRAYSIZE(path))
        return FALSE;
    wcscat_s(path, ARRAYSIZE(path), suffix);
    if (!CreateDirectoryW(path, NULL) && GetLastError() != ERROR_ALREADY_EXISTS)
        return FALSE;
    wcscat_s(path, ARRAYSIZE(path), leaf);
    if (!CreateDirectoryW(path, NULL) && GetLastError() != ERROR_ALREADY_EXISTS)
        return FALSE;
    /* libvkd3d's paths hold MAX_PATH bytes; leave room for \vkd3d-proton.<program>.cache.driver.<pid>.<n>.tmp. */
    utf8_length = WideCharToMultiByte(CP_UTF8, 0, path, -1, utf8_path, sizeof(utf8_path), NULL, NULL);
    if (!utf8_length || utf8_length > MAX_PATH - 96)
        return FALSE;

    bc250_trim_cache_directory(path);
    driver_cache = bc250_driver_has_disk_cache();
    INFO("Disk cache %s, %s.\n", utf8_path, driver_cache ? "shader module identifiers (the driver keeps the binaries)" :
            "full SPIR-V and a driver cache file (the driver keeps no disk cache in this process)");
    vkd3d_set_embedder_shader_cache_path(utf8_path, !driver_cache);
    return TRUE;
}

/* A command signature that changes state needs device generated commands. Without them vkd3d-proton
 * creates the signature and ExecuteIndirect then executes nothing; a driver has to refuse the signature.
 * workgraphs: the device reports work graphs tier 1.0 and takes the VK_EXT_descriptor_heap path, which work graphs
 * need (d3d12_device_supports_workgraphs). The options only enable the extension and the feature.
 * vkd3d_bindless_state_init_heap() still decides from the physical device, and an ICD without the extension or its
 * limits gets the earlier path and work graphs tier NOT_SUPPORTED. The shader interface key includes the path
 * (vkd3d_compute_shader_interface_key), so a disk cache from the earlier path is not used. The work graph meta
 * pipelines are created at every CreateDevice of a device that has work graphs.
 * no_default_heap_robustness: DDI 0102+ requires MaxSamplerDescriptorHeapSize >= 4000 (OPTIONS19), or d3d12core.dll
 * fails D3D12CreateDevice with DXGI_ERROR_DRIVER_INTERNAL_ERROR. Enabling DESCRIPTOR_HEAP_ROBUSTNESS by default in
 * the descriptor heap path triggers dxil-spirv's 2047 sampler index clamp and forces MaxSamplerDescriptorHeapSize
 * down to 2048 (d3d12_device_get_max_descriptor_heap_size). */
static BOOL CALLBACK bc250_set_config_defaults(PINIT_ONCE once, void *param, void **context)
{
    (void)once;
    (void)param;
    (void)context;
    if (bc250_prepare_cache_directory())
        vkd3d_config_set_embedder_defaults("workgraphs,fail_unsupported_state_template,no_default_heap_robustness");
    else
        vkd3d_config_set_embedder_defaults(
                "workgraphs,pipeline_library_app_cache,fail_unsupported_state_template,no_default_heap_robustness");
    return TRUE;
}

static INIT_ONCE bc250_config_once = INIT_ONCE_STATIC_INIT;

/* libvkd3d asks the module that embeds it for the state of vkd3d-proton's test-suite debug interface
 * (d3d12core.dll implements it behind D3D12GetInterface). The engine offers no such interface, so the
 * answers are the defaults of a device that is not under test. */
bool vkd3d_debug_control_is_test_suite(void)
{
    return false;
}

bool vkd3d_debug_control_explode_on_vvl_error(void)
{
    return false;
}

bool vkd3d_debug_control_has_out_of_spec_test_behavior(VKD3D_DEBUG_CONTROL_OUT_OF_SPEC_BEHAVIOR behavior)
{
    (void)behavior;
    return false;
}

VKD3D_DEBUG_CONTROL_BEHAVIOR_FLAGS vkd3d_debug_control_get_behavior_flags(void)
{
    return 0;
}

bool vkd3d_debug_control_mute_message_id(const char *vuid)
{
    (void)vuid;
    return false;
}

/* The device of the adapter's LUID (ddi_physical_device.h). The search report goes into the log: the warnings for
 * a LUID match below the minimum version and for a second match here, the reason of a miss at the caller. */
static VkPhysicalDevice bc250_find_physical_device(struct vkd3d_instance *instance,
        PFN_vkGetInstanceProcAddr pfn_vkGetInstanceProcAddr, const LUID *luid, struct bc250_luid_search *search)
{
    VkPhysicalDevice vk_physical_device = bc250_find_physical_device_by_luid(vkd3d_instance_get_vk_instance(instance),
            pfn_vkGetInstanceProcAddr, luid, VKD3D_MIN_API_VERSION, search);

    if (search->below_api)
        WARN("Adapter %s and %u more match the LUID but are below Vulkan %u.%u.\n", search->below_api_name,
                search->below_api - 1, VK_API_VERSION_MAJOR(VKD3D_MIN_API_VERSION),
                VK_API_VERSION_MINOR(VKD3D_MIN_API_VERSION));
    if (search->extra)
        WARN("%u more physical device(s) have LUID %08lx:%08lx; using the first.\n", search->extra,
                (unsigned long)luid->HighPart, (unsigned long)luid->LowPart);
    return vk_physical_device;
}

static bool bc250_abi_served(UINT32 version)
{
    return (version >> 16) == BC250_VKD3D_ENGINE_ABI_MAJOR
            && (version & 0xffffu) <= BC250_VKD3D_ENGINE_ABI_MINOR;
}

/* The header's wait budget (V7) is the one libvkd3d applies. */
BC250_VKD3D_STATIC_ASSERT(inline_wait_budget, BC250_VKD3D_INLINE_WAIT_BUDGET_MS == VKD3D_INLINE_QUEUE_WAIT_TIMEOUT_MS);
/* So is its admission (V7). */
BC250_VKD3D_STATIC_ASSERT(inline_min_graphics_queues,
        BC250_VKD3D_INLINE_MIN_GRAPHICS_QUEUES == VKD3D_INLINE_QUEUE_MIN_GRAPHICS_QUEUES);

/* Sizes, fields included, up to which a 1.1 structure is read (V7). */
#define BC250_DEVICE_CREATE_INFO_SIZE_1_1 \
        ((UINT32)(FIELD_OFFSET(BC250_VKD3D_DEVICE_CREATE_INFO, Services) + sizeof(const BC250_VKD3D_SHELL_SERVICES *)))
#define BC250_SHELL_SERVICES_SIZE_1_1 \
        ((UINT32)(FIELD_OFFSET(BC250_VKD3D_SHELL_SERVICES, UnbindQueue) + sizeof(void *)))
#define BC250_COMMAND_QUEUE_DESC_SIZE_1_1 \
        ((UINT32)(FIELD_OFFSET(BC250_VKD3D_COMMAND_QUEUE_DESC, NodeMask) + sizeof(UINT32)))

/* Sizes, fields included, up to which a 1.2 structure is read (V10, V12). */
#define BC250_IMPORTED_MEMORY_SIZE_1_2 \
        ((UINT32)(FIELD_OFFSET(BC250_VKD3D_IMPORTED_MEMORY, Flags) + sizeof(UINT32)))
#define BC250_DEVICE_CREATE_INFO_SIZE_1_2 \
        ((UINT32)(FIELD_OFFSET(BC250_VKD3D_DEVICE_CREATE_INFO, InstanceMode) + sizeof(UINT32)))

/* What CreateDevice and QueryAdapterCaps (V11) make of a CreateInfo: libvkd3d's create info on the adapter, with
 * the instance it was found on. Both go through bc250_prepare_device(), so they refuse the same CreateInfo with the
 * same HRESULT. create_info points into the structure itself, which is therefore never copied. */
struct bc250_device_request
{
    struct vkd3d_device_create_info create_info;
    struct vkd3d_inline_queue_callbacks inline_callbacks;
    struct vkd3d_instance *instance;
};

static void bc250_release_request(struct bc250_device_request *request)
{
    if (request->instance)
        vkd3d_instance_decref(request->instance);
    request->instance = NULL;
}

static HRESULT bc250_prepare_device(const BC250_VKD3D_DEVICE_CREATE_INFO *info, struct bc250_device_request *request)
{
    struct vkd3d_instance_create_info instance_create_info;
    UINT32 instance_mode = BC250_VKD3D_INSTANCE_MODE_SHARED;
    const BC250_VKD3D_SHELL_SERVICES *services = NULL;
    UINT32 queue_mode = BC250_VKD3D_QUEUE_MODE_THREADED;
    VkPhysicalDevice vk_physical_device;
    struct bc250_luid_search luid_search;
    HRESULT hr;

    memset(request, 0, sizeof(*request));
    /* A 1.0 shell passes the 1.0 structure: compare with its size, not with this header's. */
    if (!info || info->Size < BC250_VKD3D_DEVICE_CREATE_INFO_SIZE_1_0 || !info->GetInstanceProcAddr)
        return E_INVALIDARG;
    if (!bc250_abi_served(info->AbiVersion))
        return E_NOINTERFACE;

    /* 1.1 fields: only when the structure has them and the shell requires 1.1. INLINE is 1.1: a shell that asks
     * for it while requiring 1.0 would get a THREADED device it cannot use (V3), so it fails. Other values are
     * ignored below 1.1, as a 1.0 shell does not know the field. */
    if (info->Size >= BC250_DEVICE_CREATE_INFO_SIZE_1_1)
    {
        if ((info->AbiVersion & 0xffffu) >= 1)
        {
            queue_mode = info->QueueMode;
            services = info->Services;
        }
        else if (info->QueueMode == BC250_VKD3D_QUEUE_MODE_INLINE)
        {
            WARN("The inline queue mode needs AbiVersion 1.1.\n");
            return E_INVALIDARG;
        }
    }

    switch (queue_mode)
    {
        case BC250_VKD3D_QUEUE_MODE_THREADED:
            break;

        case BC250_VKD3D_QUEUE_MODE_INLINE:
            if (!services || services->Size < BC250_SHELL_SERVICES_SIZE_1_1
                    || !services->BindQueue || !services->UnbindQueue)
            {
                WARN("The inline queue mode needs Services with BindQueue and UnbindQueue.\n");
                return E_INVALIDARG;
            }
            break;

        default:
            WARN("Unknown queue mode %u.\n", queue_mode);
            return E_INVALIDARG;
    }

    /* The 1.2 field (V12), the same way: PRIVATE below 1.2 fails, other values are ignored there. */
    if (info->Size >= BC250_DEVICE_CREATE_INFO_SIZE_1_2)
    {
        if ((info->AbiVersion & 0xffffu) >= 2)
        {
            instance_mode = info->InstanceMode;
        }
        else if (info->InstanceMode == BC250_VKD3D_INSTANCE_MODE_PRIVATE)
        {
            WARN("The private instance mode needs AbiVersion 1.2.\n");
            return E_INVALIDARG;
        }
    }
    if (instance_mode != BC250_VKD3D_INSTANCE_MODE_SHARED && instance_mode != BC250_VKD3D_INSTANCE_MODE_PRIVATE)
    {
        WARN("Unknown instance mode %u.\n", instance_mode);
        return E_INVALIDARG;
    }

    /* V6, before anything reads the configuration. */
    InitOnceExecuteOnce(&bc250_config_once, bc250_set_config_defaults, NULL, NULL);

    /* V1: no WSI extensions (present belongs to the runtime) and no VR extensions (no OpenVR/OpenXR probing
     * inside a system driver). vkd3d-proton adds the extensions it needs itself. V12: a private instance is the
     * request's own, which the device keeps (libvkd3d refuses a singleton device over it) or the query destroys. */
    memset(&instance_create_info, 0, sizeof(instance_create_info));
    instance_create_info.pfn_vkGetInstanceProcAddr = info->GetInstanceProcAddr;
    instance_create_info.private_instance = instance_mode == BC250_VKD3D_INSTANCE_MODE_PRIVATE;
    if (FAILED(hr = vkd3d_create_instance(&instance_create_info, &request->instance)))
    {
        WARN("Failed to create the vkd3d instance, hr %#x.\n", (unsigned int)hr);
        request->instance = NULL;
        return hr;
    }

    if (!(vk_physical_device = bc250_find_physical_device(request->instance, info->GetInstanceProcAddr,
            &info->AdapterLuid, &luid_search)))
    {
        /* ERR: the release log keeps it. Without this line an adapter that the Vulkan driver does not list
         * shows only as E_INVALIDARG from every GetCaps (BD-331). */
        ERR("No Vulkan physical device has LUID %08lx:%08lx (%s %d, %u devices).\n",
                (unsigned long)info->AdapterLuid.HighPart, (unsigned long)info->AdapterLuid.LowPart,
                luid_search.step, (int)luid_search.result, luid_search.count);
        bc250_release_request(request);
        return E_INVALIDARG;
    }

    request->create_info.minimum_feature_level = (D3D_FEATURE_LEVEL)info->MinimumFeatureLevel;
    request->create_info.instance = request->instance;
    request->create_info.vk_physical_device = vk_physical_device;
    request->create_info.adapter_luid = info->AdapterLuid;
    request->create_info.independent = true;

    /* V7: the shell's services have the calling convention of libvkd3d's callbacks (vkd3d.h). */
    if (queue_mode == BC250_VKD3D_QUEUE_MODE_INLINE)
    {
        request->inline_callbacks.userdata = services->Shell;
        request->inline_callbacks.pfn_bind_queue = (PFN_vkd3d_bind_queue)services->BindQueue;
        request->inline_callbacks.pfn_unbind_queue = (PFN_vkd3d_unbind_queue)services->UnbindQueue;
        request->create_info.inline_queue_callbacks = &request->inline_callbacks;
    }
    return S_OK;
}

static HRESULT APIENTRY bc250_create_device(const BC250_VKD3D_DEVICE_CREATE_INFO *info, REFIID riid, void **device)
{
    struct bc250_device_request request;
    HRESULT hr;

    if (device)
        *device = NULL;
    if (!info || !riid || !device)
        return E_INVALIDARG;
    if (FAILED(hr = bc250_prepare_device(info, &request)))
        return hr;

    hr = vkd3d_create_device(&request.create_info, riid, device);
    /* The device holds its own reference to the instance. */
    bc250_release_request(&request);

    if (FAILED(hr))
        WARN("Failed to create the device, hr %#x.\n", (unsigned int)hr);
    return hr;
}

static HRESULT APIENTRY bc250_create_command_queue(void *device, const BC250_VKD3D_COMMAND_QUEUE_DESC *desc,
        void *queueCookie, REFIID riid, void **queue)
{
    D3D12_COMMAND_QUEUE_DESC d3d12_desc;

    if (queue)
        *queue = NULL;
    if (!device || !desc || !riid || !queue || desc->Size < BC250_COMMAND_QUEUE_DESC_SIZE_1_1)
        return E_INVALIDARG;

    d3d12_desc.Type = (D3D12_COMMAND_LIST_TYPE)desc->Type;
    d3d12_desc.Priority = desc->Priority;
    d3d12_desc.Flags = (D3D12_COMMAND_QUEUE_FLAGS)desc->Flags;
    d3d12_desc.NodeMask = desc->NodeMask;

    /* E_INVALIDARG for a device in another mode or an unsupported type. */
    return vkd3d_create_inline_command_queue((ID3D12Device *)device, &d3d12_desc, queueCookie, riid, queue);
}

static HRESULT APIENTRY bc250_get_vulkan_handles(void *device, VkInstance *instance,
        VkPhysicalDevice *physical_device, VkDevice *vk_device, UINT32 *queue_family_index)
{
    ID3D12Device *d3d12_device = device;

    if (!device || !instance || !physical_device || !vk_device || !queue_family_index)
        return E_INVALIDARG;

    *instance = vkd3d_instance_get_vk_instance(vkd3d_instance_from_device(d3d12_device));
    *physical_device = vkd3d_get_vk_physical_device(d3d12_device);
    *vk_device = vkd3d_get_vk_device(d3d12_device);
    *queue_family_index = vkd3d_get_vk_direct_queue_family_index(d3d12_device);
    return S_OK;
}

static HRESULT APIENTRY bc250_create_heap_from_memory(void *device, const BC250_VKD3D_IMPORTED_MEMORY *memory,
        const struct D3D12_HEAP_DESC *heap_desc, REFIID riid, void **heap)
{
    struct vkd3d_borrowed_memory_info borrowed;

    if (heap)
        *heap = NULL;
    if (!device || !memory || !heap_desc || !riid || !heap || memory->Size < BC250_IMPORTED_MEMORY_SIZE_1_2)
        return E_INVALIDARG;
    if (memory->Flags & ~BC250_VKD3D_IMPORTED_MEMORY_FLAG_DEVICE_ADDRESS)
    {
        WARN("Unknown imported memory flags %#x.\n", memory->Flags);
        return E_INVALIDARG;
    }

    /* V10: libvkd3d checks the memory against the heap description and never frees it. */
    memset(&borrowed, 0, sizeof(borrowed));
    borrowed.vk_memory = memory->Memory;
    borrowed.size = memory->AllocationSize;
    borrowed.vk_memory_type_index = memory->MemoryTypeIndex;
    borrowed.device_address = !!(memory->Flags & BC250_VKD3D_IMPORTED_MEMORY_FLAG_DEVICE_ADDRESS);
    return vkd3d_create_heap_from_memory((ID3D12Device *)device, &borrowed, (const D3D12_HEAP_DESC *)heap_desc,
            riid, heap);
}

static HRESULT APIENTRY bc250_map_heap(void *heap, void **cpu_address)
{
    return vkd3d_heap_map((ID3D12Heap *)heap, cpu_address);
}

static HRESULT APIENTRY bc250_unmap_heap(void *heap)
{
    return vkd3d_heap_unmap((ID3D12Heap *)heap);
}

/* 1.12, V16. The ICD's surface structures (vkd3d_bc250_surface.h) and those of the ABI are two contracts with the
 * same limits; every field is copied by name, every flag by its meaning. */
BC250_VKD3D_STATIC_ASSERT(surface_limits, BC250_VKD3D_SURFACE_EQUATION_BITS == BC250_SURFACE_EQUATION_BITS
        && BC250_VKD3D_SURFACE_EQUATION_TERMS == BC250_SURFACE_EQUATION_TERMS
        && BC250_VKD3D_SURFACE_MAX_LEVELS == BC250_SURFACE_MAX_LEVELS
        && BC250_VKD3D_SURFACE_MAX_PLANES == BC250_SURFACE_MAX_PLANES
        && BC250_VKD3D_SURFACE_NO_EQUATION == BC250_SURFACE_NO_EQUATION);

static void bc250_surface_equation(const struct bc250_surface_equation *in, BC250_VKD3D_SURFACE_EQUATION *out)
{
    UINT32 b, c;

    memset(out, 0, sizeof(*out));
    out->NumBits = in->num_bits;
    out->Flags = (in->flags & BC250_SURFACE_EQUATION_STACKED_DEPTH_SLICES)
            ? BC250_VKD3D_SURFACE_EQUATION_STACKED_DEPTH_SLICES : 0;
    for (c = 0; c < BC250_VKD3D_SURFACE_EQUATION_TERMS; ++c)
    {
        for (b = 0; b < BC250_VKD3D_SURFACE_EQUATION_BITS; ++b)
        {
            out->Terms[c][b].Valid = in->terms[c][b].valid;
            out->Terms[c][b].Channel = in->terms[c][b].channel;
            out->Terms[c][b].Index = in->terms[c][b].index;
        }
    }
}

static UINT32 bc250_surface_metadata(uint32_t in)
{
    return ((in & BC250_SURFACE_METADATA_DCC) ? BC250_VKD3D_SURFACE_METADATA_DCC : 0)
            | ((in & BC250_SURFACE_METADATA_CMASK) ? BC250_VKD3D_SURFACE_METADATA_CMASK : 0)
            | ((in & BC250_SURFACE_METADATA_FMASK) ? BC250_VKD3D_SURFACE_METADATA_FMASK : 0)
            | ((in & BC250_SURFACE_METADATA_HTILE) ? BC250_VKD3D_SURFACE_METADATA_HTILE : 0);
}

/* 1.12, V16: BC250_VKD3D_FEATURE_SURFACE_EQUATIONS. The ICD is asked for the count first, then for the entries
 * that fit, so that the engine allocates no more than the adapter has. */
static HRESULT bc250_surface_equations(struct vkd3d_adapter_caps *caps, const BC250_VKD3D_FEATURE_QUERY *query)
{
    BC250_VKD3D_SURFACE_EQUATIONS *data = query->pData;
    struct bc250_surface_equation *equations;
    UINT32 count, copied, i;
    HRESULT hr;

    if (query->Reserved || !data || query->DataSize != sizeof(*data) || data->Revision != BC250_VKD3D_SURFACE_REVISION
            || data->Reserved || (data->Capacity && !data->Equations))
        return E_INVALIDARG;

    if (FAILED(hr = vkd3d_adapter_caps_get_surface_equations(caps, 0, NULL, &count)))
    {
        data->Count = 0;
        return hr;
    }
    if ((copied = count < data->Capacity ? count : data->Capacity))
    {
        if (!(equations = calloc(copied, sizeof(*equations))))
            return E_OUTOFMEMORY;
        if (FAILED(hr = vkd3d_adapter_caps_get_surface_equations(caps, copied, equations, &count)))
        {
            free(equations);
            data->Count = 0;
            return hr;
        }
        for (i = 0; i < copied && i < count; ++i)
            bc250_surface_equation(&equations[i], &data->Equations[i]);
        free(equations);
    }
    data->Count = count;
    return count > data->Capacity ? S_FALSE : S_OK;
}

BC250_VKD3D_STATIC_ASSERT(vrs_provenance_flags_match,
        VKD3D_VRS_PROVENANCE_FLAG_SOFTWARE_TIER1 == BC250_VKD3D_VRS_FLAG_SOFTWARE_TIER1 &&
        VKD3D_VRS_PROVENANCE_FLAG_NOOP_STUB == BC250_VKD3D_VRS_FLAG_NOOP_STUB &&
        VKD3D_VRS_PROVENANCE_FLAG_SOFTWARE_TIER2 == BC250_VKD3D_VRS_FLAG_SOFTWARE_TIER2);

/* 1.13, V17: BC250_VKD3D_FEATURE_VRS_CONTRACT (M922 native VRS provenance guard). */
static HRESULT bc250_vrs_contract(struct vkd3d_adapter_caps *caps, const BC250_VKD3D_FEATURE_QUERY *query)
{
    BC250_VKD3D_VRS_CONTRACT value;
    struct vkd3d_vrs_contract raw;
    HRESULT hr;

    if (query->Reserved || !query->pData || query->DataSize != sizeof(value))
        return E_INVALIDARG;
    if (FAILED(hr = vkd3d_adapter_caps_get_vrs_contract(caps, &raw)))
        return hr;

    memset(&value, 0, sizeof(value));
    value.Revision = BC250_VKD3D_VRS_CONTRACT_REVISION;
    value.NativePipelineShadingRate = raw.native_pipeline_shading_rate;
    value.NativePrimitiveShadingRate = raw.native_primitive_shading_rate;
    value.NativeAttachmentShadingRate = raw.native_attachment_shading_rate;
    value.NonTrivialCombinerOps = raw.non_trivial_combiner_ops;
    value.ShadingRateImageTileSize = raw.shading_rate_image_tile_size;
    value.EmulatedVrs = raw.emulated_vrs;
    value.ProvenanceFlags = raw.provenance_flags;
    memcpy(query->pData, &value, sizeof(value));
    return S_OK;
}

static HRESULT APIENTRY bc250_query_adapter_caps(const BC250_VKD3D_DEVICE_CREATE_INFO *info, UINT32 count,
        BC250_VKD3D_FEATURE_QUERY *queries)
{
    struct bc250_device_request request;
    struct vkd3d_adapter_caps *caps;
    HRESULT hr;
    UINT32 i;

    if (count && !queries)
        return E_INVALIDARG;

    /* V11: CreateDevice's checks and admission, then its capability decisions without a VkDevice. */
    if (SUCCEEDED(hr = bc250_prepare_device(info, &request)))
    {
        hr = vkd3d_create_adapter_caps(&request.create_info, &caps);
        /* The adapter caps object holds its own reference to the instance until it is destroyed. */
        bc250_release_request(&request);
    }
    if (FAILED(hr))
    {
        WARN("Failed to examine the adapter, hr %#x.\n", (unsigned int)hr);
        for (i = 0; i < count; ++i)
            queries[i].Result = hr;
        return hr;
    }

    for (i = 0; i < count; ++i)
    {
        if (queries[i].Feature == BC250_VKD3D_FEATURE_VIEW_INSTANCING_CONTRACT)
        {
            D3D12_FEATURE_DATA_D3D12_OPTIONS3 options;
            BC250_VKD3D_VIEW_INSTANCING_CONTRACT value;
            queries[i].Result = E_INVALIDARG;
            if (queries[i].Reserved || !queries[i].pData || queries[i].DataSize != sizeof(value))
                continue;
            memset(&options, 0, sizeof(options));
            queries[i].Result = vkd3d_adapter_caps_check_feature_support(caps,
                    D3D12_FEATURE_D3D12_OPTIONS3, &options, sizeof(options));
            if (SUCCEEDED(queries[i].Result))
            {
                value.Revision = BC250_VKD3D_VIEW_INSTANCING_CONTRACT_REVISION;
                value.ViewInstancingTier = options.ViewInstancingTier >= D3D12_VIEW_INSTANCING_TIER_2 ?
                        D3D12_VIEW_INSTANCING_TIER_2 : D3D12_VIEW_INSTANCING_TIER_NOT_SUPPORTED;
                memcpy(queries[i].pData, &value, sizeof(value));
            }
            continue;
        }
        if (queries[i].Feature == BC250_VKD3D_FEATURE_SURFACE_EQUATIONS)
        {
            queries[i].Result = bc250_surface_equations(caps, &queries[i]);
            continue;
        }
        if (queries[i].Feature == BC250_VKD3D_FEATURE_VRS_CONTRACT)
        {
            queries[i].Result = bc250_vrs_contract(caps, &queries[i]);
            continue;
        }
        queries[i].Result = queries[i].Reserved ? E_INVALIDARG : vkd3d_adapter_caps_check_feature_support(caps,
                (D3D12_FEATURE)queries[i].Feature, queries[i].pData, queries[i].DataSize);
    }
    vkd3d_destroy_adapter_caps(caps);
    return S_OK;
}

static void bc250_linear_image_info(const struct vkd3d_linear_image_info *in, BC250_VKD3D_LINEAR_IMAGE_INFO *out)
{
    out->MemoryTypeBits = in->memory_type_bits;
    out->Offset = in->offset;
    out->RowPitch = in->row_pitch;
    out->LayoutSize = in->layout_size;
    out->MemorySize = in->memory_size;
    out->MemoryAlignment = in->memory_alignment;
}

/* V13: on failure info keeps its Size and is zero otherwise. Size is the caller's, which may be larger than
 * this structure: what lies beyond it is not touched. */
static bool bc250_reset_linear_image_info(BC250_VKD3D_LINEAR_IMAGE_INFO *info)
{
    UINT32 size;

    if (!info || info->Size < sizeof(*info))
        return false;
    size = info->Size;
    memset(info, 0, sizeof(*info));
    info->Size = size;
    return true;
}

static HRESULT APIENTRY bc250_query_linear_image(void *device, const struct D3D12_RESOURCE_DESC1 *desc,
        BC250_VKD3D_LINEAR_IMAGE_INFO *info)
{
    struct vkd3d_linear_image_info image;
    HRESULT hr;

    if (!bc250_reset_linear_image_info(info) || !device || !desc)
        return E_INVALIDARG;
    if (SUCCEEDED(hr = vkd3d_query_linear_image((ID3D12Device *)device, (const D3D12_RESOURCE_DESC1 *)desc, &image)))
        bc250_linear_image_info(&image, info);
    return hr;
}

static HRESULT APIENTRY bc250_create_linear_placed_resource(void *device, void *heap, UINT64 heap_offset,
        const struct D3D12_RESOURCE_DESC1 *desc, UINT32 initial_state,
        const struct D3D12_CLEAR_VALUE *optimized_clear_value, REFIID riid, void **resource,
        BC250_VKD3D_LINEAR_IMAGE_INFO *info)
{
    struct vkd3d_linear_image_info image;
    HRESULT hr;

    if (resource)
        *resource = NULL;
    if (!bc250_reset_linear_image_info(info) || !device || !heap || !desc || !riid || !resource)
        return E_INVALIDARG;
    if (SUCCEEDED(hr = vkd3d_create_linear_placed_resource((ID3D12Device *)device, (ID3D12Heap *)heap, heap_offset,
            (const D3D12_RESOURCE_DESC1 *)desc, (D3D12_RESOURCE_STATES)initial_state,
            (const D3D12_CLEAR_VALUE *)optimized_clear_value, riid, resource, &image)))
        bc250_linear_image_info(&image, info);
    return hr;
}

/* V15: the layouts go through an array of libvkd3d's structure. layoutCount is bounded by D3D12's limits (15 mip
 * levels, 2048 layers); libvkd3d checks it against the description. */
#define BC250_MAX_LINEAR_LAYOUTS (15u * 2048u)

static void bc250_subresource_layouts(const struct vkd3d_linear_subresource_layout *in, UINT32 count,
        BC250_VKD3D_SUBRESOURCE_LAYOUT *out)
{
    UINT32 i;

    for (i = 0; i < count; ++i)
    {
        out[i].Offset = in[i].offset;
        out[i].Size = in[i].size;
        out[i].RowPitch = in[i].row_pitch;
        out[i].ArrayPitch = in[i].array_pitch;
        out[i].DepthPitch = in[i].depth_pitch;
    }
}

/* V15: on failure create keeps its Size and is zero otherwise, as info. */
static bool bc250_reset_linear_image_create(BC250_VKD3D_LINEAR_IMAGE_CREATE *create)
{
    UINT32 size;

    if (!create || create->Size < sizeof(*create))
        return false;
    size = create->Size;
    memset(create, 0, sizeof(*create));
    create->Size = size;
    return true;
}

static void bc250_linear_image_create(const struct vkd3d_linear_image_info *in, BC250_VKD3D_LINEAR_IMAGE_CREATE *out)
{
    out->VkFormat = in->vk_format;
    out->CreateFlags = in->create_flags;
    out->CreateUsage = in->create_usage;
}

/* V15: the caller's layouts are zero on every failure, when they can be addressed. */
static BOOL bc250_linear_layouts_valid(UINT32 count, BC250_VKD3D_SUBRESOURCE_LAYOUT *layouts)
{
    if (!layouts || !count || count > BC250_MAX_LINEAR_LAYOUTS)
        return FALSE;
    memset(layouts, 0, count * sizeof(*layouts));
    return TRUE;
}

static HRESULT APIENTRY bc250_query_linear_image_layouts(void *device, const struct D3D12_RESOURCE_DESC1 *desc,
        BC250_VKD3D_LINEAR_IMAGE_INFO *info, BC250_VKD3D_LINEAR_IMAGE_CREATE *create, UINT32 layout_count,
        BC250_VKD3D_SUBRESOURCE_LAYOUT *layouts)
{
    struct vkd3d_linear_subresource_layout *image_layouts;
    struct vkd3d_linear_image_info image;
    bool info_valid, create_valid;
    BOOL valid;
    HRESULT hr;

    valid = bc250_linear_layouts_valid(layout_count, layouts);
    info_valid = bc250_reset_linear_image_info(info);
    create_valid = bc250_reset_linear_image_create(create);
    if (!info_valid || !create_valid || !device || !desc || !valid)
        return E_INVALIDARG;
    if (!(image_layouts = calloc(layout_count, sizeof(*image_layouts))))
        return E_OUTOFMEMORY;
    if (SUCCEEDED(hr = vkd3d_query_linear_image_layouts((ID3D12Device *)device, (const D3D12_RESOURCE_DESC1 *)desc,
            &image, layout_count, image_layouts)))
    {
        bc250_linear_image_info(&image, info);
        bc250_linear_image_create(&image, create);
        bc250_subresource_layouts(image_layouts, layout_count, layouts);
    }
    free(image_layouts);
    return hr;
}

static HRESULT APIENTRY bc250_create_linear_placed_resource2(void *device, void *heap, UINT64 heap_offset,
        const struct D3D12_RESOURCE_DESC1 *desc, UINT32 initial_state,
        const struct D3D12_CLEAR_VALUE *optimized_clear_value, REFIID riid, void **resource,
        BC250_VKD3D_LINEAR_IMAGE_INFO *info, BC250_VKD3D_LINEAR_IMAGE_CREATE *create, UINT32 layout_count,
        BC250_VKD3D_SUBRESOURCE_LAYOUT *layouts)
{
    struct vkd3d_linear_subresource_layout *image_layouts;
    struct vkd3d_linear_image_info image;
    bool info_valid, create_valid;
    BOOL valid;
    HRESULT hr;

    if (resource)
        *resource = NULL;
    valid = bc250_linear_layouts_valid(layout_count, layouts);
    info_valid = bc250_reset_linear_image_info(info);
    create_valid = bc250_reset_linear_image_create(create);
    if (!info_valid || !create_valid || !device || !heap || !desc || !riid || !resource || !valid)
        return E_INVALIDARG;
    if (!(image_layouts = calloc(layout_count, sizeof(*image_layouts))))
        return E_OUTOFMEMORY;
    if (SUCCEEDED(hr = vkd3d_create_linear_placed_resource_layouts((ID3D12Device *)device, (ID3D12Heap *)heap,
            heap_offset, (const D3D12_RESOURCE_DESC1 *)desc, (D3D12_RESOURCE_STATES)initial_state,
            (const D3D12_CLEAR_VALUE *)optimized_clear_value, riid, resource, &image, layout_count, image_layouts)))
    {
        bc250_linear_image_info(&image, info);
        bc250_linear_image_create(&image, create);
        bc250_subresource_layouts(image_layouts, layout_count, layouts);
    }
    free(image_layouts);
    return hr;
}

static void bc250_copy_image_surface(const struct bc250_image_surface *answer, BC250_VKD3D_IMAGE_SURFACE *surface)
{
    UINT32 i;

    surface->SwizzleMode = answer->swizzle_mode;
    surface->ResourceType = answer->resource_type;
    surface->ElementBytes = answer->bpe;
    surface->ElementWidth = answer->element_width;
    surface->ElementHeight = answer->element_height;
    surface->EquationIndex = answer->equation_index;
    surface->TileSwizzle = answer->tile_swizzle;
    surface->BlockWidth = answer->block_width;
    surface->BlockHeight = answer->block_height;
    surface->BlockSlices = answer->block_slices;
    surface->FirstMipInTail = answer->first_mip_in_tail;
    surface->LevelCount = answer->level_count;
    surface->SliceCount = answer->slice_count;
    surface->Metadata = bc250_surface_metadata(answer->metadata);
    surface->SurfaceSize = answer->surface_size;
    surface->SliceSize = answer->slice_size;
    surface->SurfaceOffset = answer->surface_offset;
    for (i = 0; i < BC250_VKD3D_SURFACE_MAX_LEVELS; ++i)
    {
        surface->Levels[i].Offset = answer->levels[i].offset;
        surface->Levels[i].MacroBlockOffset = answer->levels[i].macro_block_offset;
        surface->Levels[i].Pitch = answer->levels[i].pitch;
        surface->Levels[i].Height = answer->levels[i].height;
        surface->Levels[i].Depth = answer->levels[i].depth;
        surface->Levels[i].MipTailOffset = answer->levels[i].mip_tail_offset;
        surface->Levels[i].MipTailX = answer->levels[i].mip_tail_x;
        surface->Levels[i].MipTailY = answer->levels[i].mip_tail_y;
        surface->Levels[i].MipTailZ = answer->levels[i].mip_tail_z;
    }
}

/* 1.12, V16. A Size or Revision the engine does not know: nothing written. Otherwise surface keeps Size and
 * Revision and is zero on failure. */
static HRESULT APIENTRY bc250_query_image_surface(void *device, const struct D3D12_RESOURCE_DESC1 *desc,
        BC250_VKD3D_IMAGE_SURFACE *surface)
{
    const size_t first = offsetof(BC250_VKD3D_IMAGE_SURFACE, SwizzleMode);
    struct bc250_image_surface answer;
    HRESULT hr;

    if (!surface || surface->Size != sizeof(*surface) || surface->Revision != BC250_VKD3D_SURFACE_REVISION)
        return E_INVALIDARG;
    memset((BYTE *)surface + first, 0, sizeof(*surface) - first);
    if (!device || !desc)
        return E_INVALIDARG;
    vkd3d_bc250_surface_init(&answer);
    if (FAILED(hr = vkd3d_query_image_surface((ID3D12Device *)device, (const D3D12_RESOURCE_DESC1 *)desc, &answer)))
        return hr;

    bc250_copy_image_surface(&answer, surface);
    return S_OK;
}

/* 1.14, V16 planar. A Size or Revision the engine does not know on any entry: nothing written. Otherwise
 * *planeCount is zero and every planes[0..capacity-1] keeps Size and Revision with zeroed body on failure. */
static HRESULT APIENTRY bc250_query_image_planes(void *device, const struct D3D12_RESOURCE_DESC1 *desc,
        UINT32 capacity, UINT32 *planeCount, BC250_VKD3D_IMAGE_SURFACE *planes)
{
    const size_t first = offsetof(BC250_VKD3D_IMAGE_SURFACE, SwizzleMode);
    struct bc250_image_surface answers[BC250_SURFACE_MAX_PLANES];
    uint32_t actual = 0, copied, i;
    HRESULT hr;

    if (!planeCount || !planes || !capacity || capacity > BC250_VKD3D_SURFACE_MAX_PLANES)
        return E_INVALIDARG;
    for (i = 0; i < capacity; ++i)
    {
        if (planes[i].Size != sizeof(planes[i]) || planes[i].Revision != BC250_VKD3D_SURFACE_REVISION)
            return E_INVALIDARG;
    }
    *planeCount = 0;
    for (i = 0; i < capacity; ++i)
        memset((BYTE *)&planes[i] + first, 0, sizeof(planes[i]) - first);
    if (!device || !desc)
        return E_INVALIDARG;

    for (i = 0; i < capacity; ++i)
        vkd3d_bc250_surface_init(&answers[i]);
    if (FAILED(hr = vkd3d_query_image_planes((ID3D12Device *)device, (const D3D12_RESOURCE_DESC1 *)desc,
            capacity, &actual, answers)))
        return hr;

    copied = actual < capacity ? actual : capacity;
    for (i = 0; i < copied; ++i)
        bc250_copy_image_surface(&answers[i], &planes[i]);
    *planeCount = actual;
    return actual > capacity ? S_FALSE : S_OK;
}

static HRESULT APIENTRY bc250_create_partial_graphics_library(void *device,
        const BC250_VKD3D_PARTIAL_GRAPHICS_DESC *desc, void **library)
{
    struct vkd3d_shader_signature_element elements[128];
    struct vkd3d_shader_signature signature = {elements, 0};
    struct vkd3d_partial_graphics_linkage linkage = {0};
    struct d3d12_partial_graphics_library *result = NULL;
    D3D12_SHADER_BYTECODE representative;
    HRESULT hr;
    UINT32 i;
    if (!library)
        return E_INVALIDARG;
    *library = NULL;
    if (!device || !desc || desc->Size < sizeof(*desc) || !desc->Stream ||
            desc->SignatureCount > 128 || (desc->SignatureCount && !desc->Signature) ||
            (!!desc->RepresentativeMesh != !!desc->RepresentativeMeshSize) ||
            (desc->RepresentativeMesh && (desc->ProducerStage || desc->SignatureCount)) ||
            (!desc->ProducerStage && desc->SignatureCount))
        return E_INVALIDARG;
    for (i = 0; i < desc->SignatureCount; ++i)
    {
        const BC250_VKD3D_SIGNATURE_ELEMENT *in = &desc->Signature[i];
        if (!in->SemanticName || !in->SemanticName[0] || !in->Mask || (in->Mask & ~15u) ||
                in->StreamIndex > 3 || in->RegisterIndex >= 32 ||
                in->ComponentType <= VKD3D_TYPE_VOID || in->ComponentType >= VKD3D_TYPE_COUNT ||
                (in->SystemValue > VKD3D_SV_TESS_FACTOR_LINEDEN &&
                 in->SystemValue != VKD3D_SV_BARYCENTRICS && in->SystemValue != VKD3D_SV_SHADING_RATE) ||
                (in->MinimumPrecision != VKD3D_SHADER_MINIMUM_PRECISION_NONE &&
                 in->MinimumPrecision != VKD3D_SHADER_MINIMUM_PRECISION_FLOAT_16 &&
                 in->MinimumPrecision != VKD3D_SHADER_MINIMUM_PRECISION_FLOAT_8_2 &&
                 in->MinimumPrecision != VKD3D_SHADER_MINIMUM_PRECISION_INT_16 &&
                 in->MinimumPrecision != VKD3D_SHADER_MINIMUM_PRECISION_UINT_16))
            return E_INVALIDARG;
        elements[i].semantic_name = in->SemanticName;
        elements[i].semantic_index = in->SemanticIndex;
        elements[i].stream_index = in->StreamIndex;
        elements[i].sysval_semantic = in->SystemValue;
        elements[i].component_type = in->ComponentType;
        elements[i].register_index = in->RegisterIndex;
        elements[i].mask = in->Mask;
        elements[i].min_precision = in->MinimumPrecision;
    }
    signature.element_count = desc->SignatureCount;
    linkage.producer_stage = desc->ProducerStage;
    linkage.output_signature = &signature;
    representative.pShaderBytecode = desc->RepresentativeMesh;
    representative.BytecodeLength = desc->RepresentativeMeshSize;
    hr = vkd3d_create_partial_graphics_library((ID3D12Device *)device, desc->Stream,
            desc->Subsets & ~(BC250_VKD3D_PARTIAL_LATE_SAMPLE_DESC | BC250_VKD3D_PARTIAL_DUAL_SOURCE_BLEND), !!desc->ExcludePixelShader,
            desc->ProducerStage ? &linkage : NULL,
            desc->RepresentativeMesh ? &representative : NULL,
            !!(desc->Subsets & BC250_VKD3D_PARTIAL_LATE_SAMPLE_DESC),
            !!(desc->Subsets & BC250_VKD3D_PARTIAL_DUAL_SOURCE_BLEND), &result);
    if (SUCCEEDED(hr))
        *library = result;
    return hr;
}

static void APIENTRY bc250_add_ref_partial_graphics_library(void *library)
{
    vkd3d_partial_graphics_library_add_ref(library);
}

static void APIENTRY bc250_release_partial_graphics_library(void *library)
{
    vkd3d_partial_graphics_library_release(library);
}

static HRESULT APIENTRY bc250_create_linked_graphics_pipeline(void *device,
        const struct D3D12_PIPELINE_STATE_STREAM_DESC *desc, void *const *libraries,
        UINT32 count, BOOL optimize, REFIID riid, void **pipeline)
{
    struct d3d12_partial_graphics_library *parts[4];
    UINT32 i;
    if (!pipeline)
        return E_INVALIDARG;
    *pipeline = NULL;
    if (!libraries || !count || count > 4)
        return E_INVALIDARG;
    for (i = 0; i < count; ++i)
        parts[i] = libraries[i];
    return vkd3d_create_linked_graphics_pipeline((ID3D12Device *)device, desc, parts,
            count, !!optimize, riid, pipeline);
}

BC250_VKD3D_STATIC_ASSERT(batched_marker_abi_size,
        sizeof(BC250_VKD3D_BATCHED_MARKER) == sizeof(struct bc250_submit_batched_marker));
BC250_VKD3D_STATIC_ASSERT(batched_marker_abi_rt_off,
        offsetof(BC250_VKD3D_BATCHED_MARKER, RtCommandList) == offsetof(struct bc250_submit_batched_marker, rt_command_list));
BC250_VKD3D_STATIC_ASSERT(batched_marker_abi_seq_off,
        offsetof(BC250_VKD3D_BATCHED_MARKER, CompletedSeqLow) == offsetof(struct bc250_submit_batched_marker, completed_seq_low));
BC250_VKD3D_STATIC_ASSERT(batched_marker_abi_high_off,
        offsetof(BC250_VKD3D_BATCHED_MARKER, FirstApiSeqHigh) == offsetof(struct bc250_submit_batched_marker, first_api_seq_high));
BC250_VKD3D_STATIC_ASSERT(batched_marker_abi_sz_off,
        offsetof(BC250_VKD3D_BATCHED_MARKER, CompletedSeqLowSize) == offsetof(struct bc250_submit_batched_marker, completed_seq_low_size));
#ifdef _WIN64
BC250_VKD3D_STATIC_ASSERT(submit_markers_info_abi_layout,
        sizeof(struct bc250_submit_markers_info) == 56u &&
        offsetof(struct bc250_submit_markers_info, pNext) == 8u &&
        offsetof(struct bc250_submit_markers_info, version) == 16u &&
        offsetof(struct bc250_submit_markers_info, size) == 20u &&
        offsetof(struct bc250_submit_markers_info, marker_log_type) == 24u &&
        offsetof(struct bc250_submit_markers_info, batched_marker_count) == 28u &&
        offsetof(struct bc250_submit_markers_info, batched_markers) == 32u &&
        offsetof(struct bc250_submit_markers_info, history_memory) == 40u &&
        offsetof(struct bc250_submit_markers_info, history_header_seq) == 48u);
#else
BC250_VKD3D_STATIC_ASSERT(submit_markers_info_abi_layout,
        sizeof(struct bc250_submit_markers_info) == 48u &&
        offsetof(struct bc250_submit_markers_info, pNext) == 4u &&
        offsetof(struct bc250_submit_markers_info, version) == 8u &&
        offsetof(struct bc250_submit_markers_info, size) == 12u &&
        offsetof(struct bc250_submit_markers_info, marker_log_type) == 16u &&
        offsetof(struct bc250_submit_markers_info, batched_marker_count) == 20u &&
        offsetof(struct bc250_submit_markers_info, batched_markers) == 24u &&
        offsetof(struct bc250_submit_markers_info, history_memory) == 32u &&
        offsetof(struct bc250_submit_markers_info, history_header_seq) == 40u);
#endif

static HRESULT APIENTRY bc250_write_timestamp(void *commandList, void *queryHeap,
        UINT32 index, BOOL topOfPipe)
{
    return vkd3d_command_list_write_timestamp((ID3D12GraphicsCommandList *)commandList,
            (ID3D12QueryHeap *)queryHeap, index, topOfPipe != FALSE);
}

static HRESULT APIENTRY bc250_execute_bundle_with_timestamps(void *parentList, void *bundleList,
        void *parentQueryHeap, UINT32 baseSlot)
{
    return vkd3d_command_list_execute_bundle_with_timestamps((ID3D12GraphicsCommandList *)parentList,
            (ID3D12GraphicsCommandList *)bundleList, (ID3D12QueryHeap *)parentQueryHeap, baseSlot);
}

static HRESULT APIENTRY bc250_execute_command_lists_with_markers(void *commandQueue,
        UINT32 numCommandLists, void *const *commandLists, const BC250_VKD3D_SUBMIT_MARKERS *markers)
{
    struct bc250_submit_markers_info info;

    if (!commandQueue)
        return E_INVALIDARG;

    if (!markers)
        return vkd3d_command_queue_execute_command_lists_with_markers((ID3D12CommandQueue *)commandQueue,
                numCommandLists, (ID3D12CommandList *const *)commandLists, NULL);

    if (markers->Size != sizeof(*markers) || markers->Reserved != 0)
        return E_INVALIDARG;

    memset(&info, 0, sizeof(info));
    info.sType = BC250_SUBMIT_MARKERS_STYPE;
    info.pNext = NULL;
    info.version = BC250_SUBMIT_MARKERS_VERSION;
    info.size = sizeof(info);
    info.marker_log_type = markers->MarkerLogType;
    info.batched_marker_count = markers->BatchedMarkerCount;
    info.batched_markers = (const struct bc250_submit_batched_marker *)markers->BatchedMarkers;
    info.history_memory = markers->HistoryMemory;
    info.history_header_seq = markers->HistoryHeaderSeq;

    return vkd3d_command_queue_execute_command_lists_with_markers((ID3D12CommandQueue *)commandQueue,
            numCommandLists, (ID3D12CommandList *const *)commandLists, &info);
}

static HRESULT APIENTRY bc250_get_queue_submission_timeline(void *commandQueue,
        VkSemaphore *outSemaphore, UINT64 *outCurrentValue)
{
    return vkd3d_command_queue_get_submission_timeline((ID3D12CommandQueue *)commandQueue,
            outSemaphore, outCurrentValue);
}

static HRESULT APIENTRY bc250_query_queue_submission_state(void *commandQueue,
        UINT64 *outLastSubmittedValue)
{
    return vkd3d_command_queue_query_submission_state((ID3D12CommandQueue *)commandQueue,
            outLastSubmittedValue);
}

static void APIENTRY bc250_get_linear_algebra_matrix_conversion_destination_info(void *device,
        void *desc)
{
    vkd3d_device_get_linear_algebra_matrix_conversion_destination_info((ID3D12Device *)device, desc);
}

static HRESULT APIENTRY bc250_convert_linear_algebra_matrix(void *commandList,
        const void *descs, UINT32 descCount)
{
    return vkd3d_command_list_convert_linear_algebra_matrix(
            (ID3D12GraphicsCommandList *)commandList, descs, descCount);
}

HRESULT APIENTRY Bc250Vkd3dEngineGetFuncs(UINT32 abiVersion, BC250_VKD3D_ENGINE_FUNCS *funcs)
{
    BC250_VKD3D_ENGINE_FUNCS out;
    UINT32 size, minor;

    /* A 1.0 shell passes the 1.0 structure: compare with its size, not with this header's. */
    if (!funcs || funcs->Size < BC250_VKD3D_ENGINE_FUNCS_SIZE_1_0)
        return E_INVALIDARG;
    if (!bc250_abi_served(abiVersion))
        return E_NOINTERFACE;

    size = funcs->Size;
    minor = abiVersion & 0xffffu;
    memset(&out, 0, sizeof(out));
    out.Size = size;
    out.AbiVersion = BC250_VKD3D_ENGINE_ABI_VERSION;
    out.CreateDevice = bc250_create_device;
    /* Only the entries of the minors the shell requires (Sizes): the others stay NULL. */
    if (minor >= 1)
        out.CreateCommandQueue = bc250_create_command_queue;
    if (minor >= 2)
    {
        out.GetVulkanHandles = bc250_get_vulkan_handles;
        out.CreateHeapFromMemory = bc250_create_heap_from_memory;
        out.MapHeap = bc250_map_heap;
        out.UnmapHeap = bc250_unmap_heap;
        out.QueryAdapterCaps = bc250_query_adapter_caps;
    }
    if (minor >= 3)
    {
        out.QueryLinearImage = bc250_query_linear_image;
        out.CreateLinearPlacedResource = bc250_create_linear_placed_resource;
    }
    if (minor >= 4)
    {
        out.CreatePartialGraphicsLibrary = bc250_create_partial_graphics_library;
        out.AddRefPartialGraphicsLibrary = bc250_add_ref_partial_graphics_library;
        out.ReleasePartialGraphicsLibrary = bc250_release_partial_graphics_library;
        out.CreateLinkedGraphicsPipeline = bc250_create_linked_graphics_pipeline;
    }
    if (minor >= 11)
    {
        out.QueryLinearImageLayouts = bc250_query_linear_image_layouts;
        out.CreateLinearPlacedResource2 = bc250_create_linear_placed_resource2;
    }
    if (minor >= 12)
        out.QueryImageSurface = bc250_query_image_surface;
    if (minor >= 14)
        out.QueryImagePlanes = bc250_query_image_planes;
    if (minor >= 15)
    {
        out.WriteTimestamp = bc250_write_timestamp;
        out.ExecuteBundleWithTimestamps = bc250_execute_bundle_with_timestamps;
        out.ExecuteCommandListsWithMarkers = bc250_execute_command_lists_with_markers;
    }
    if (minor >= 16)
    {
        out.GetQueueSubmissionTimeline = bc250_get_queue_submission_timeline;
        out.QueryQueueSubmissionState = bc250_query_queue_submission_state;
    }
    if (minor >= 17)
    {
        out.GetLinearAlgebraMatrixConversionDestinationInfo =
                bc250_get_linear_algebra_matrix_conversion_destination_info;
        out.ConvertLinearAlgebraMatrix = bc250_convert_linear_algebra_matrix;
    }
    /* Fill at most Size bytes: a 1.0 structure ends before CreateCommandQueue, a 1.1 structure before
     * GetVulkanHandles, a 1.2 structure before QueryLinearImage, and a larger one keeps its zeroed tail. */
    memset(funcs, 0, size);
    memcpy(funcs, &out, size < sizeof(out) ? size : sizeof(out));
    return S_OK;
}
