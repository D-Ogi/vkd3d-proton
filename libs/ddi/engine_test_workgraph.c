/* Copyright (c) 2026 D-Ogi
 * SPDX-License-Identifier: LGPL-2.1-or-later
 *
 * Run the public Work Graph workload with an engine-owned state object.
 * Only this executable supplies a direct device factory to the test fixture.
 */
#define VKD3D_DBG_CHANNEL VKD3D_DBG_CHANNEL_API
#define INITGUID
#define VKD3D_TEST_DECLARE_MAIN
#include "../../tests/d3d12_crosstest.h"
#include "vkd3d_command_list_vkd3d_ext.h"
#include "vkd3d_command_queue_vkd3d_ext.h"
#include "bc250_vkd3d_engine.h"

void test_workgraph_thread_divider_1048575(void);
void test_workgraph_thread_divider_1048576(void);
void test_workgraph_thread_divider_1048577(void);

/* InstanceMode needs ABI 1.2. The test uses no later function. */
#define WG_ABI_VERSION 0x00010002u

static HMODULE load_sibling(const WCHAR *name)
{
    WCHAR path[MAX_PATH], actual[MAX_PATH], *base;
    HMODULE module;
    DWORD len;

    len = GetModuleFileNameW(NULL, path, ARRAY_SIZE(path));
    if (!len || len >= ARRAY_SIZE(path) || !(base = wcsrchr(path, L'\\')))
        return NULL;
    ++base;
    if (wcslen(name) >= ARRAY_SIZE(path) - (base - path))
        return NULL;
    wcscpy(base, name);
    if (!(module = LoadLibraryExW(path, NULL, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32)))
    {
        printf("Failed to load %ls, error %lu.\n", name, (unsigned long)GetLastError());
        return NULL;
    }
    len = GetModuleFileNameW(module, actual, ARRAY_SIZE(actual));
    if (!len || len >= ARRAY_SIZE(actual) || _wcsicmp(actual, path))
        return NULL;
    printf("V1 engine module=%ls\n", actual);
    return module;
}

static HRESULT WINAPI create_engine_device(IUnknown *adapter, D3D_FEATURE_LEVEL minimum, REFIID iid, void **out)
{
    BC250_VKD3D_DEVICE_CREATE_INFO info = {0};
    PFN_BC250_VKD3D_ENGINE_GET_FUNCS get_funcs;
    BC250_VKD3D_ENGINE_FUNCS funcs = {0};
    HMODULE engine, driver;
    DXGI_ADAPTER_DESC desc;
    IDXGIFactory1 *factory;
    IDXGIAdapter *gpu;
    HRESULT hr;

    *out = NULL;
    /* No adapter override and no fallback to the Vulkan loader or WARP. */
    if (adapter || !(engine = load_sibling(L"amdgpu_wddm_vkd3d.dll"))
            || !(driver = load_sibling(L"amdgpu_wddm_radv.dll")))
        return E_FAIL;
    get_funcs = (PFN_BC250_VKD3D_ENGINE_GET_FUNCS)(void *)GetProcAddress(engine, BC250_VKD3D_ENGINE_GET_FUNCS_NAME);
    info.GetInstanceProcAddr = (PFN_vkGetInstanceProcAddr)(void *)GetProcAddress(driver, "vk_icdGetInstanceProcAddr");
    funcs.Size = sizeof(funcs);
    if (!get_funcs || !info.GetInstanceProcAddr || get_funcs(WG_ABI_VERSION, &funcs) != S_OK || !funcs.CreateDevice)
        return E_NOINTERFACE;
    if (FAILED(hr = CreateDXGIFactory1(&IID_IDXGIFactory1, (void **)&factory)))
        return hr;
    hr = IDXGIFactory1_EnumAdapters(factory, 0, &gpu);
    IDXGIFactory1_Release(factory);
    if (FAILED(hr))
        return hr;
    hr = IDXGIAdapter_GetDesc(gpu, &desc);
    IDXGIAdapter_Release(gpu);
    if (hr != S_OK || desc.VendorId != 0x1002 || desc.DeviceId != 0x13fe)
        return DXGI_ERROR_NOT_FOUND;

    info.Size = sizeof(info);
    info.AbiVersion = WG_ABI_VERSION;
    info.MinimumFeatureLevel = minimum;
    info.AdapterLuid = desc.AdapterLuid;
    info.QueueMode = BC250_VKD3D_QUEUE_MODE_THREADED;
    info.InstanceMode = BC250_VKD3D_INSTANCE_MODE_PRIVATE;
    hr = funcs.CreateDevice(&info, iid, out);
    printf("V1 engine device=%04x:%04x bits=%u hr=%#x\n",
            desc.VendorId, desc.DeviceId, (unsigned int)(8 * sizeof(void *)), (unsigned int)hr);
    fflush(stdout);
    return hr;
}

START_TEST(workgraph_engine)
{
    static const struct
    {
        const char *count;
        void (*run)(void);
    } cases[] =
    {
        {"1048575", test_workgraph_thread_divider_1048575},
        {"1048576", test_workgraph_thread_divider_1048576},
        {"1048577", test_workgraph_thread_divider_1048577},
    };
    const char *enabled = getenv("VKD3D_TEST_WORKGRAPH_V1");
    const char *divider = getenv("AMDGPU_WDDM_WG_DIVIDER");
    unsigned int i;

    if (argc != 2 || !enabled || strcmp(enabled, "1") || !divider || strcmp(divider, "1"))
    {
        ok(false, "Supply one record count and set VKD3D_TEST_WORKGRAPH_V1 and AMDGPU_WDDM_WG_DIVIDER to 1.\n");
        return;
    }
    for (i = 0; i < ARRAY_SIZE(cases); ++i)
        if (!strcmp(argv[1], cases[i].count))
            break;
    if (i == ARRAY_SIZE(cases))
    {
        ok(false, "Expected 1048575, 1048576 or 1048577 records.\n");
        return;
    }

    pfn_D3D12CreateDevice = create_engine_device;
    pfn_D3D12SerializeVersionedRootSignature = get_d3d12_pfn(D3D12SerializeVersionedRootSignature);
    pfn_D3D12CreateVersionedRootSignatureDeserializer = get_d3d12_pfn(D3D12CreateVersionedRootSignatureDeserializer);
    vkd3d_set_running_in_test_suite();
    cases[i].run();
    ok(!vkd3d_test_state.skip_count, "The engine workload must not skip any checks.\n");
}
