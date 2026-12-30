/*
 * Copyright 2024 Hans-Kristian Arntzen for Valve Corporation
 *
 * This library is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * This library is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with this library; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin St, Fifth Floor, Boston, MA 02110-1301, USA
 */
/* Changes for Nagi (amdgpu-wddm), 2026-10-24 to 2026-10-25: Copyright (c) 2026 D-Ogi. GNU LGPL 2.1 or later, see NOTICE. */

#define VKD3D_DBG_CHANNEL VKD3D_DBG_CHANNEL_API
#include "d3d12_crosstest.h"

/* amdgpu-wddm fork: the count arithmetic of the work graph GPU input passes, for
 * test_workgraph_multi_gpu_input_count_math. */
#define WG_MATH_FN static inline
#define WG_MATH_U32 uint32_t
#define WG_MATH_U64 uint64_t
#include "../libs/vkd3d/shaders/cs_workgraph_multi_gpu_input_math.h"

struct test_context_workgraph
{
    struct test_context context;
    ID3D12GraphicsCommandList10 *list;
    ID3D12Device5 *device;

    ID3D12RootSignature *default_root_uav_rs;
};

static bool export_strequal(LPCWSTR a, LPCWSTR b)
{
    if (!a || !b)
        return false;

    while (*a != '\0' && *b != '\0')
    {
        if (*a != *b)
            return false;
        a++;
        b++;
    }
    return *a == *b;
}

static bool init_workgraph_test_context_with_type(struct test_context_workgraph *context,
        D3D12_COMMAND_LIST_TYPE command_list_type)
{
    D3D12_FEATURE_DATA_D3D12_OPTIONS21 options21;
    D3D12_ROOT_SIGNATURE_DESC rs_desc;
    D3D12_ROOT_PARAMETER rs_param[2];
    struct test_context_desc desc = {0};

    if (command_list_type == D3D12_COMMAND_LIST_TYPE_DIRECT)
    {
        desc.no_render_target = true;
        if (!init_test_context(&context->context, &desc))
            return false;
    }
    else if (!init_compute_test_context(&context->context))
        return false;

    options21.WorkGraphsTier = D3D12_WORK_GRAPHS_TIER_NOT_SUPPORTED;

    if (FAILED(ID3D12Device_CheckFeatureSupport(context->context.device, D3D12_FEATURE_D3D12_OPTIONS21, &options21, sizeof(options21))) ||
        options21.WorkGraphsTier != D3D12_WORK_GRAPHS_TIER_1_0)
    {
        skip("Workgraphs not supported.\n");
        destroy_test_context(&context->context);
        return false;
    }

    if (FAILED(ID3D12GraphicsCommandList_QueryInterface(context->context.list, &IID_ID3D12GraphicsCommandList10, (void **)&context->list)))
    {
        skip("GCLExperimental not supported.\n");
        destroy_test_context(&context->context);
        return false;
    }

    memset(&rs_desc, 0, sizeof(rs_desc));
    memset(rs_param, 0, sizeof(rs_param));
    rs_desc.NumParameters = ARRAY_SIZE(rs_param);
    rs_desc.pParameters = rs_param;
    rs_param[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    rs_param[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
    rs_param[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    rs_param[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
    rs_param[1].Descriptor.ShaderRegister = 1;
    create_root_signature(context->context.device, &rs_desc, &context->default_root_uav_rs);

    ID3D12Device_QueryInterface(context->context.device, &IID_ID3D12Device5, (void **)&context->device);

    return true;
}

static bool init_workgraph_test_context(struct test_context_workgraph *context)
{
    return init_workgraph_test_context_with_type(context, D3D12_COMMAND_LIST_TYPE_COMPUTE);
}

static void destroy_workgraph_test_context(struct test_context_workgraph *context)
{
    ID3D12GraphicsCommandList10_Release(context->list);
    ID3D12Device5_Release(context->device);
    ID3D12RootSignature_Release(context->default_root_uav_rs);
    destroy_test_context(&context->context);
}

#include "shaders/workgraph/headers/basic.h"
#include "shaders/workgraph/headers/broadcast_custom_input_uint2.h"
#include "shaders/workgraph/headers/broadcast_custom_input_uint.h"
#include "shaders/workgraph/headers/broadcast_custom_input_u16_2.h"
#include "shaders/workgraph/headers/broadcast_custom_input.h"
#include "shaders/workgraph/headers/thread_custom_input.h"
#include "shaders/workgraph/headers/coalesce_custom_input.h"
#include "shaders/workgraph/headers/two_entry.h"
#include "shaders/workgraph/headers/rw_entry_input.h"
#include "shaders/workgraph/headers/depth_limit_32.h"
#include "shaders/workgraph/headers/depth_limit_33.h"
#include "shaders/workgraph/headers/lrat_order.h"
#include "shaders/workgraph/headers/sparse_self_recursion.h"
#include "shaders/workgraph/headers/scalar_self_recursion.h"
#include "shaders/workgraph/headers/empty_entry.h"
#include "shaders/workgraph/headers/track_rw_entry.h"
#include "shaders/workgraph/headers/multi_input_count.h"
#include "shaders/workgraph/headers/level_count.h"
#include "shaders/workgraph/headers/output_bounds.h"
#include "shaders/workgraph/headers/output_counts.h"
#include "shaders/workgraph/headers/output_index_bounds.h"
#include "shaders/workgraph/headers/output_zero_counts.h"
#include "shaders/workgraph/headers/drain_dispatch.h"
#include "shaders/workgraph/headers/level_sinks.h"
#include "shaders/workgraph/headers/empty_count64.h"

/* is_vkd3d_proton_device() is always false in the Windows build of the tests, also with the vkd3d-proton DLLs next
 * to the executable. This asks the device for the vkd3d-proton interop interface. */
static bool workgraph_is_vkd3d_proton(ID3D12Device5 *device)
{
    IUnknown *interop;

    if (FAILED(ID3D12Device5_QueryInterface(device, &IID_ID3D12DXVKInteropDevice, (void **)&interop)))
        return false;
    IUnknown_Release(interop);
    return true;
}

/* The stride 0 cases are skipped on AMD because they hang the GPU with AMD's own driver. A different driver with
 * the AMD vendor ID can run them: set VKD3D_TEST_WORKGRAPH_AMD_STRIDE_0=1. */
static bool workgraph_skip_amd_stride_0(ID3D12Device *device)
{
    const char *env = getenv("VKD3D_TEST_WORKGRAPH_AMD_STRIDE_0");

    return is_amd_windows_device(device) && !(env && env[0] == '1');
}

static void check_work_graph_properties(ID3D12StateObject *pso,
        LPCWSTR expected_program_name, LPCWSTR expected_entry_node, LPCWSTR expected_leaf_node,
        unsigned int expected_input_record_size,
        D3D12_PROGRAM_IDENTIFIER *ident, D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS *reqs)
{
    ID3D12StateObjectProperties1 *props1;
    ID3D12WorkGraphProperties *props;
    LPCWSTR program_name;
    D3D12_NODE_ID id;
    UINT num_graphs;
    HRESULT hr;
    UINT index;
    UINT size;

    hr = ID3D12StateObject_QueryInterface(pso, &IID_ID3D12WorkGraphProperties, (void **)&props);
    ok(SUCCEEDED(hr), "Failed to query work graph props, hr #%x.\n", (int)hr);

    if (SUCCEEDED(hr))
    {
        hr = ID3D12StateObject_QueryInterface(pso, &IID_ID3D12StateObjectProperties1, (void **)&props1);
        ok(SUCCEEDED(hr), "Failed to query SOP1.\n");
    }
    else
        return;

    num_graphs = ID3D12WorkGraphProperties_GetNumWorkGraphs(props);
    ok(num_graphs == 1, "Expected 1 graph, got %u.\n", num_graphs);
    program_name = ID3D12WorkGraphProperties_GetProgramName(props, 0);
    ok(export_strequal(program_name, expected_program_name), "Unexpected program name.\n");
    index = ID3D12WorkGraphProperties_GetWorkGraphIndex(props, expected_program_name);
    ok(index == 0, "Unexpected index %u\n", index);
    index = ID3D12WorkGraphProperties_GetWorkGraphIndex(props, u"DummyDoesNotExist");
    ok(index == UINT32_MAX, "Unexpected index %u\n", index);

    /* The dispatch uses entry point 0, not node 0. Check the same index even
     * for a multi-node graph. test_workgraph_node_order covers population order. */
    id = ID3D12WorkGraphProperties_GetEntrypointID(props, 0, 0);
    ok(export_strequal(id.Name, expected_entry_node), "Unexpected entry point name.\n");
    ok(id.ArrayIndex == 0, "Unexpected ArrayIndex %u.\n", id.ArrayIndex);

    if (expected_leaf_node)
    {
        id = ID3D12WorkGraphProperties_GetNodeID(props, 0, 0);
        todo_if(ID3D12WorkGraphProperties_GetNumNodes(props, 0) > 1)
        ok(export_strequal(id.Name, expected_leaf_node), "Unexpected node name.\n");
        ok(id.ArrayIndex == 0, "Unexpected ArrayIndex %u.\n", id.ArrayIndex);
    }

    /* We have a MaxDispatch property, so SV_DispatchGrid is part of the record implicitly. */
    size = ID3D12WorkGraphProperties_GetEntrypointRecordSizeInBytes(props, 0, 0);
    ok(size == expected_input_record_size, "Unexpected size %u.\n", size);

    *ident = ID3D12StateObjectProperties1_GetProgramIdentifier(props1, program_name);
    ok(ident->OpaqueData[0] || ident->OpaqueData[1] || ident->OpaqueData[2] || ident->OpaqueData[3],
        "Program identifier is NULL unexpectedly.\n");

    /* OOB writes 0 size. */
    memset(reqs, 0xff, sizeof(*reqs));
    ID3D12WorkGraphProperties_GetWorkGraphMemoryRequirements(props, 1, reqs);
    ok(reqs->MaxSizeInBytes == 0, "MaxSizeInBytes is not 0.\n");
    ok(reqs->MinSizeInBytes == 0, "MinSizeInBytes is not 0.\n");
    ok(reqs->SizeGranularityInBytes == 0, "Granularity is not 0.\n");

    memset(reqs, 0, sizeof(*reqs));
    ID3D12WorkGraphProperties_GetWorkGraphMemoryRequirements(props, 0, reqs);
    ok(reqs->MaxSizeInBytes >= reqs->MinSizeInBytes, "MinSize > MaxSize\n");

    ID3D12StateObjectProperties1_Release(props1);
    ID3D12WorkGraphProperties_Release(props);
}

static ID3D12StateObject *create_workgraph_pso(
        struct test_context_workgraph *context,
        D3D12_SHADER_BYTECODE code, LPCWSTR program_name,
        ID3D12RootSignature *rs)
{
    D3D12_GLOBAL_ROOT_SIGNATURE grs_desc;
    D3D12_STATE_SUBOBJECT subobjects[3];
    D3D12_STATE_OBJECT_DESC pso_desc;
    D3D12_WORK_GRAPH_DESC wg_desc;
    D3D12_DXIL_LIBRARY_DESC dxil;
    ID3D12StateObject *pso;
    HRESULT hr;

    memset(&pso_desc, 0, sizeof(pso_desc));
    memset(subobjects, 0, sizeof(subobjects));
    memset(&dxil, 0, sizeof(dxil));
    memset(&wg_desc, 0, sizeof(wg_desc));
    pso_desc.NumSubobjects = ARRAY_SIZE(subobjects);
    pso_desc.pSubobjects = subobjects;
    pso_desc.Type = D3D12_STATE_OBJECT_TYPE_EXECUTABLE;
    grs_desc.pGlobalRootSignature = rs;

    subobjects[0].pDesc = &dxil;
    subobjects[0].Type = D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY;
    subobjects[1].pDesc = &wg_desc;
    subobjects[1].Type = D3D12_STATE_SUBOBJECT_TYPE_WORK_GRAPH;
    subobjects[2].pDesc = &grs_desc;
    subobjects[2].Type = D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE;

    dxil.DXILLibrary = code;
    wg_desc.Flags = D3D12_WORK_GRAPH_FLAG_INCLUDE_ALL_AVAILABLE_NODES;
    wg_desc.ProgramName = program_name;

    hr = ID3D12Device5_CreateStateObject(context->device, &pso_desc, &IID_ID3D12StateObject, (void **)&pso);
    ok(SUCCEEDED(hr), "Failed to create state object, hr #%x.\n", (int)hr);
    if (FAILED(hr))
        return NULL;

    return pso;
}

struct workgraph_test_desc
{
    unsigned int entry_point_index;
    unsigned int num_records;
    unsigned int record_stride;
    unsigned int record_size;
    unsigned int num_graph_dispatches;
    unsigned int num_multi_instances;
    D3D12_DISPATCH_MODE mode;
    const void *records;
    unsigned int num_threads[3];
    bool is_bug;

    uint32_t (*expected_cb)(const struct workgraph_test_desc *desc, uint32_t i);
};

static uint32_t basic_expected(const struct workgraph_test_desc *desc, uint32_t value_index)
{
    const uint32_t *records = desc->records;
    uint32_t x, y, z, record_index;
    uint32_t expected = 0;

    x = value_index % 10;
    y = (value_index / 10) % 10;
    z = value_index / 100;

    for (record_index = 0; record_index < desc->num_records; record_index++)
    {
        if (x < records[0] * desc->num_threads[0] &&
            y < records[1] * desc->num_threads[1] &&
            z < records[2] * desc->num_threads[2])
        {
            expected += desc->num_multi_instances * desc->num_graph_dispatches;
        }
        records += desc->record_stride / sizeof(uint32_t);
    }
    return expected;
}

static uint32_t broadcast_input_expected(const struct workgraph_test_desc *desc, uint32_t value_index)
{
    const uint32_t *records = desc->records;
    uint32_t x, y, z, record_index;
    uint32_t expected = 0;

    x = value_index % 10;
    y = (value_index / 10) % 10;
    z = value_index / 100;

    for (record_index = 0; record_index < desc->num_records; record_index++)
    {
        if (x < 3 * desc->num_threads[0] &&
            y < 3 * desc->num_threads[1] &&
            z < 2 * desc->num_threads[2])
        {
            expected += records[0] ^ records[1];
        }
        records += desc->record_stride / sizeof(uint32_t);
    }
    return expected;
}

static uint32_t broadcast_input_uint2_expected(const struct workgraph_test_desc *desc, uint32_t value_index)
{
    const uint32_t *records = desc->records;
    uint32_t x, y, z, record_index;
    uint32_t expected = 0;

    x = value_index % 10;
    y = (value_index / 10) % 10;
    z = value_index / 100;

    for (record_index = 0; record_index < desc->num_records; record_index++)
    {
        if (x < records[1] * desc->num_threads[0] &&
            y < records[2] * desc->num_threads[1] &&
            z < desc->num_threads[2])
        {
            expected += records[0] ^ records[3];
        }
        records += desc->record_stride / sizeof(uint32_t);
    }
    return expected;
}

static uint32_t broadcast_input_uint16x2_expected(const struct workgraph_test_desc *desc, uint32_t value_index)
{
    const uint32_t *records = desc->records;
    uint32_t x, y, z, record_index;
    uint32_t expected = 0;

    x = value_index % 10;
    y = (value_index / 10) % 10;
    z = value_index / 100;

    for (record_index = 0; record_index < desc->num_records; record_index++)
    {
        if (x < (records[1] & 0xffff) * desc->num_threads[0] &&
            y < (records[1] >> 16) * desc->num_threads[1] &&
            z < desc->num_threads[2])
        {
            expected += records[0] ^ records[2];
        }
        records += desc->record_stride / sizeof(uint32_t);
    }
    return expected;
}

static uint32_t broadcast_input_uint_expected(const struct workgraph_test_desc *desc, uint32_t value_index)
{
    const uint32_t *records = desc->records;
    uint32_t x, y, z, record_index;
    uint32_t expected = 0;

    x = value_index % 10;
    y = (value_index / 10) % 10;
    z = value_index / 100;

    for (record_index = 0; record_index < desc->num_records; record_index++)
    {
        if (x < records[1] * desc->num_threads[0] &&
            y < desc->num_threads[1] &&
            z < desc->num_threads[2])
        {
            expected += records[0] ^ records[2];
        }
        records += desc->record_stride / sizeof(uint32_t);
    }
    return expected;
}

static uint32_t thread_input_expected(const struct workgraph_test_desc *desc, uint32_t value_index)
{
    const uint32_t *records = desc->records;
    uint32_t i;

    for (i = 0; i < desc->num_records; i++)
        if (records[2 * i] == value_index)
            return records[2 * i + 1];

    return 0;
}

static uint32_t coalesced_input_expected(const struct workgraph_test_desc *desc, uint32_t value_index)
{
    const uint32_t *records = desc->records;
    uint32_t i;

    for (i = 0; i < desc->num_records; i++)
    {
        uint32_t offset = records[2 * i];
        if (value_index >= offset && value_index < offset + desc->num_threads[0])
            return records[2 * i + 1];
    }

    return 0;
}

static void execute_workgraph_pso_simple(struct test_context_workgraph *context,
        ID3D12StateObject *pso, const D3D12_PROGRAM_IDENTIFIER *ident,
        const D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS *wg_reqs,
        const void *node_payload, size_t node_payload_stride, size_t node_payload_count,
        const D3D12_GPU_VIRTUAL_ADDRESS_RANGE_AND_STRIDE *local_root_table,
        ID3D12Resource **scratch_output)
{
    ID3D12Resource *scratch = *scratch_output;
    D3D12_DISPATCH_GRAPH_DESC dispatch_desc;
    D3D12_SET_PROGRAM_DESC program_desc;

    if (wg_reqs->MinSizeInBytes)
    {
        if (!scratch)
        {
            scratch = create_default_buffer(context->context.device, wg_reqs->MinSizeInBytes,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
        }
    }
    else
        scratch = NULL;

    memset(&program_desc, 0, sizeof(program_desc));
    program_desc.Type = D3D12_PROGRAM_TYPE_WORK_GRAPH;
    if (scratch)
    {
        program_desc.WorkGraph.BackingMemory.SizeInBytes = wg_reqs->MinSizeInBytes;
        program_desc.WorkGraph.BackingMemory.StartAddress = ID3D12Resource_GetGPUVirtualAddress(scratch);
    }

    if (local_root_table)
        program_desc.WorkGraph.NodeLocalRootArgumentsTable = *local_root_table;

    /* Only needs to be called once after memory has been allocated / clobbered by another graph.
     * Unclear if SetProgram itself initializes the work graph memory,
     * or if that is deferred to DispatchGraph time. */
    program_desc.WorkGraph.Flags = D3D12_SET_WORK_GRAPH_FLAG_INITIALIZE;
    program_desc.WorkGraph.ProgramIdentifier = *ident;
    ID3D12GraphicsCommandList10_SetProgram(context->list, &program_desc);

    dispatch_desc.Mode = D3D12_DISPATCH_MODE_NODE_CPU_INPUT;
    dispatch_desc.NodeCPUInput.EntrypointIndex = 0;
    dispatch_desc.NodeCPUInput.NumRecords = node_payload_count;
    dispatch_desc.NodeCPUInput.pRecords = (void *)node_payload;
    dispatch_desc.NodeCPUInput.RecordStrideInBytes = node_payload_stride;

    ID3D12GraphicsCommandList10_DispatchGraph(context->list, &dispatch_desc);
    *scratch_output = scratch;
}

static void execute_workgraph_test(struct test_context_workgraph *context,
        ID3D12StateObject *pso, const D3D12_PROGRAM_IDENTIFIER *ident,
        const D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS *wg_reqs, const struct workgraph_test_desc *desc)
{
    D3D12_MULTI_NODE_GPU_INPUT multi_gpu_input;
    D3D12_DISPATCH_GRAPH_DESC dispatch_desc;
    D3D12_SET_PROGRAM_DESC program_desc;
    D3D12_NODE_CPU_INPUT node_cpu_input;
    D3D12_NODE_GPU_INPUT node_gpu_input;
    ID3D12Resource *input_payload;
    ID3D12Resource *input_multi;
    struct resource_readback rb;
    ID3D12Resource *scratch;
    ID3D12Resource *output;
    ID3D12Resource *input;
    unsigned int i;

    if (wg_reqs->MinSizeInBytes)
    {
        scratch = create_default_buffer(context->context.device, wg_reqs->MinSizeInBytes,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
    }
    else
        scratch = NULL;

    output = create_default_buffer(context->context.device, 1024 * sizeof(uint32_t),
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);

    ID3D12GraphicsCommandList_SetComputeRootSignature(
        context->context.list, context->default_root_uav_rs);
    ID3D12GraphicsCommandList_SetComputeRootUnorderedAccessView(context->context.list, 0,
        ID3D12Resource_GetGPUVirtualAddress(output));

    memset(&program_desc, 0, sizeof(program_desc));
    program_desc.Type = D3D12_PROGRAM_TYPE_WORK_GRAPH;
    if (scratch)
    {
        program_desc.WorkGraph.BackingMemory.SizeInBytes = wg_reqs->MinSizeInBytes;
        program_desc.WorkGraph.BackingMemory.StartAddress = ID3D12Resource_GetGPUVirtualAddress(scratch);
    }

    /* Only needs to be called once after memory has been allocated / clobbered by another graph.
     * Unclear if SetProgram itself initializes the work graph memory,
     * or if that is deferred to DispatchGraph time. */
    program_desc.WorkGraph.Flags = D3D12_SET_WORK_GRAPH_FLAG_INITIALIZE;
    program_desc.WorkGraph.ProgramIdentifier = *ident;
    ID3D12GraphicsCommandList10_SetProgram(context->list, &program_desc);

    /* 0 stride to duplicate is allowed. Use this to easily test multi-dispatch. */

    input_payload = create_upload_buffer(context->context.device, desc->record_size, desc->records);
    node_gpu_input.EntrypointIndex = desc->entry_point_index;
    /* Value > 1 breaks on WARP. It's treated as just 1. */
    node_gpu_input.NumRecords = desc->num_records;
    node_gpu_input.Records.StartAddress = ID3D12Resource_GetGPUVirtualAddress(input_payload);
    node_gpu_input.Records.StrideInBytes = desc->record_stride;
    input = create_upload_buffer(context->context.device, sizeof(node_gpu_input), &node_gpu_input);

    multi_gpu_input.NumNodeInputs = desc->num_multi_instances;
    multi_gpu_input.NodeInputs.StartAddress = ID3D12Resource_GetGPUVirtualAddress(input);
    multi_gpu_input.NodeInputs.StrideInBytes = 0;
    input_multi = create_upload_buffer(context->context.device, sizeof(multi_gpu_input), &multi_gpu_input);

    /* Apparently the spec allows for back-to-back dispatch graphs without barrier,
     * even if the scratch buffer is the same. The thing that is explicitly dis-allowed
     * is using same scratch across multiple queues. */
    node_cpu_input.EntrypointIndex = desc->entry_point_index;
    node_cpu_input.NumRecords = desc->num_records;
    node_cpu_input.pRecords = (void *)desc->records;
    node_cpu_input.RecordStrideInBytes = desc->record_stride;

    dispatch_desc.Mode = desc->mode;

    switch (desc->mode)
    {
        case D3D12_DISPATCH_MODE_NODE_CPU_INPUT:
            dispatch_desc.NodeCPUInput = node_cpu_input;
            for (i = 0; i < desc->num_graph_dispatches; i++)
                ID3D12GraphicsCommandList10_DispatchGraph(context->list, &dispatch_desc);
            break;

        case D3D12_DISPATCH_MODE_MULTI_NODE_CPU_INPUT:
            dispatch_desc.MultiNodeCPUInput.pNodeInputs = &node_cpu_input;
            dispatch_desc.MultiNodeCPUInput.NumNodeInputs = desc->num_multi_instances;
            dispatch_desc.MultiNodeCPUInput.NodeInputStrideInBytes = 0;
            for (i = 0; i < desc->num_graph_dispatches; i++)
                ID3D12GraphicsCommandList10_DispatchGraph(context->list, &dispatch_desc);
            break;

        case D3D12_DISPATCH_MODE_NODE_GPU_INPUT:
            dispatch_desc.NodeGPUInput = ID3D12Resource_GetGPUVirtualAddress(input);
            for (i = 0; i < desc->num_graph_dispatches; i++)
                ID3D12GraphicsCommandList10_DispatchGraph(context->list, &dispatch_desc);
            break;

        case D3D12_DISPATCH_MODE_MULTI_NODE_GPU_INPUT:
            dispatch_desc.MultiNodeGPUInput = ID3D12Resource_GetGPUVirtualAddress(input_multi);
            for (i = 0; i < desc->num_graph_dispatches; i++)
                ID3D12GraphicsCommandList10_DispatchGraph(context->list, &dispatch_desc);
            break;

        default:
            break;
    }

    transition_resource_state(context->context.list, output,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);

    get_buffer_readback_with_command_list(output, DXGI_FORMAT_R32_UINT, &rb,
            context->context.queue, context->context.list);
    reset_command_list(context->context.list, context->context.allocator);

    for (i = 0; i < 1024; i++)
    {
        uint32_t expected;
        uint32_t v;

        expected = desc->expected_cb(desc, i);
        v = get_readback_uint(&rb, i, 0, 0);

        bug_if(desc->is_bug)
        ok(expected == v, "Value %u: expected %u, got %u.\n", i, expected, v);
    }

    release_resource_readback(&rb);
    if (scratch)
        ID3D12Resource_Release(scratch);
    ID3D12Resource_Release(input_payload);
    ID3D12Resource_Release(input_multi);
    ID3D12Resource_Release(input);
    ID3D12Resource_Release(output);
}

void test_workgraph_basic(void)
{
    D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS wg_reqs;
    struct test_context_workgraph context;
    D3D12_PROGRAM_IDENTIFIER ident;
    ID3D12StateObject *pso;

    if (!init_workgraph_test_context(&context))
        return;

    pso = create_workgraph_pso(&context, basic_dxil, u"Dummy", context.default_root_uav_rs);
    check_work_graph_properties(pso, u"Dummy", u"BroadcastNode", NULL,
        12 /* implied struct with uint3 SV_DispatchGrid*/, &ident, &wg_reqs);

    /* Test various ways to dispatch a basic broadcast node. */

    {
        const uint32_t records[] = { 1, 2, 2, 0, 2, 1, 1, 0 };
        struct workgraph_test_desc desc;
        memset(&desc, 0, sizeof(desc));

        desc.expected_cb = basic_expected;
        desc.mode = D3D12_DISPATCH_MODE_NODE_CPU_INPUT;
        desc.num_graph_dispatches = 3;
        desc.num_multi_instances = 1;
        desc.num_records = 2;
        desc.record_size = sizeof(records);
        desc.record_stride = 0;
        desc.records = records;
        desc.num_threads[0] = 2;
        desc.num_threads[1] = 3;
        desc.num_threads[2] = 4;

        if (workgraph_skip_amd_stride_0(context.context.device))
        {
            skip("Skipping stride 0 test. Hangs AMD GPU.\n");
        }
        else
        {
            vkd3d_test_set_context("CPU Input, stride 0");
            execute_workgraph_test(&context, pso, &ident, &wg_reqs, &desc);
        }
        desc.record_stride = 16;
        vkd3d_test_set_context("CPU Input, stride 16");
        execute_workgraph_test(&context, pso, &ident, &wg_reqs, &desc);
    }

    if (!workgraph_skip_amd_stride_0(context.context.device))
    {
        uint32_t records[] = { 1, 2, 2 };
        struct workgraph_test_desc desc;
        memset(&desc, 0, sizeof(desc));

        desc.expected_cb = basic_expected;
        desc.mode = D3D12_DISPATCH_MODE_NODE_CPU_INPUT;
        desc.num_graph_dispatches = 1;
        desc.num_multi_instances = 1;
        desc.num_records = 0;
        desc.record_size = 12;
        desc.record_stride = 0;
        desc.records = records;
        desc.num_threads[0] = 2;
        desc.num_threads[1] = 3;
        desc.num_threads[2] = 4;

        vkd3d_test_set_context("Empty CPU Input - num records");
        execute_workgraph_test(&context, pso, &ident, &wg_reqs, &desc);
        desc.num_records = 10;
        records[1] = 0;
        vkd3d_test_set_context("Empty CPU Input - empty workgroup");
        execute_workgraph_test(&context, pso, &ident, &wg_reqs, &desc);
    }
    else
    {
        skip("Skipping stride 0 tests. Hangs AMD GPU.\n");
    }

    if (!workgraph_skip_amd_stride_0(context.context.device))
    {
        const uint32_t records[] = { 1, 2, 2, 2, 1, 1 };
        struct workgraph_test_desc desc;
        memset(&desc, 0, sizeof(desc));

        desc.expected_cb = basic_expected;
        desc.mode = D3D12_DISPATCH_MODE_MULTI_NODE_CPU_INPUT;
        desc.num_graph_dispatches = 4;
        desc.num_multi_instances = 3;
        desc.num_records = 2;
        desc.record_size = sizeof(records);
        desc.record_stride = 12;
        desc.records = records;
        desc.num_threads[0] = 2;
        desc.num_threads[1] = 3;
        desc.num_threads[2] = 4;

        vkd3d_test_set_context("Multi CPU Input");
        execute_workgraph_test(&context, pso, &ident, &wg_reqs, &desc);
    }
    else
    {
        skip("Skipping GPU hang on AMD GPU due to stride = 0.\n");
    }

    {
        const uint32_t records[] = { 2, 1, 2, 2, 2, 2, 2, 2, 1 };
        struct workgraph_test_desc desc;
        memset(&desc, 0, sizeof(desc));

        desc.expected_cb = basic_expected;
        desc.mode = D3D12_DISPATCH_MODE_NODE_GPU_INPUT;
        desc.num_graph_dispatches = 4;
        desc.num_multi_instances = 1;
        desc.num_records = 1;
        desc.record_size = sizeof(records);
        desc.record_stride = 0;
        desc.records = records;
        desc.num_threads[0] = 2;
        desc.num_threads[1] = 3;
        desc.num_threads[2] = 4;

        vkd3d_test_set_context("GPU Input - single");
        execute_workgraph_test(&context, pso, &ident, &wg_reqs, &desc);
        desc.num_records = 0;
        vkd3d_test_set_context("GPU Input - empty");
        execute_workgraph_test(&context, pso, &ident, &wg_reqs, &desc);
        desc.num_records = 3;

        /* Bugged on WARP. */
        desc.is_bug = use_warp_device;
        vkd3d_test_set_context("GPU Input - multi");
        execute_workgraph_test(&context, pso, &ident, &wg_reqs, &desc);
        desc.record_stride = 12;
        vkd3d_test_set_context("GPU Input - multi + stride");
        execute_workgraph_test(&context, pso, &ident, &wg_reqs, &desc);
    }

    {
        const uint32_t records[] = { 2, 1, 2, 2, 2, 2, 2, 2, 1 };
        struct workgraph_test_desc desc;
        memset(&desc, 0, sizeof(desc));

        desc.expected_cb = basic_expected;
        desc.mode = D3D12_DISPATCH_MODE_MULTI_NODE_GPU_INPUT;
        desc.num_graph_dispatches = 4;
        desc.num_multi_instances = 2;
        desc.num_records = 1;
        desc.record_size = sizeof(records);
        desc.record_stride = 0;
        desc.records = records;
        desc.num_threads[0] = 2;
        desc.num_threads[1] = 3;
        desc.num_threads[2] = 4;

        vkd3d_test_set_context("Multi GPU Input - single");
        execute_workgraph_test(&context, pso, &ident, &wg_reqs, &desc);
        desc.num_records = 0;
        vkd3d_test_set_context("Multi GPU Input - empty");
        execute_workgraph_test(&context, pso, &ident, &wg_reqs, &desc);
        desc.num_records = 3;

        /* Bugged on WARP. */
        desc.is_bug = use_warp_device;
        vkd3d_test_set_context("Multi GPU Input - multi");
        execute_workgraph_test(&context, pso, &ident, &wg_reqs, &desc);
        desc.record_stride = 12;
        vkd3d_test_set_context("Multi GPU Input - multi + stride");
        execute_workgraph_test(&context, pso, &ident, &wg_reqs, &desc);
    }

    ID3D12StateObject_Release(pso);
    destroy_workgraph_test_context(&context);
    vkd3d_test_set_context(NULL);
}

/* Separate from test_workgraph_basic, so that it also runs on a native driver that fails the empty CPU input cases there. */
void test_workgraph_gpu_input_stride(void)
{
    D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS wg_reqs;
    struct test_context_workgraph context;
    D3D12_PROGRAM_IDENTIFIER ident;
    ID3D12StateObject *pso;

    if (!init_workgraph_test_context(&context))
        return;

    pso = create_workgraph_pso(&context, basic_dxil, u"Dummy", context.default_root_uav_rs);
    check_work_graph_properties(pso, u"Dummy", u"BroadcastNode", NULL,
        12 /* implied struct with uint3 SV_DispatchGrid*/, &ident, &wg_reqs);

    {
        /* Records that are not packed: a 12 byte record at a stride of 16 bytes. The fourth uint is padding. */
        const uint32_t records[] = { 2, 1, 2, 7, 2, 2, 2, 7, 1, 2, 1, 7 };
        struct workgraph_test_desc desc;
        memset(&desc, 0, sizeof(desc));

        desc.expected_cb = basic_expected;
        desc.num_graph_dispatches = 2;
        desc.num_multi_instances = 1;
        desc.num_records = 3;
        desc.record_size = sizeof(records);
        desc.record_stride = 16;
        desc.records = records;
        desc.num_threads[0] = 2;
        desc.num_threads[1] = 3;
        desc.num_threads[2] = 4;
        /* Bugged on WARP. */
        desc.is_bug = use_warp_device;

        desc.mode = D3D12_DISPATCH_MODE_NODE_GPU_INPUT;
        vkd3d_test_set_context("GPU Input - multi + stride 16");
        execute_workgraph_test(&context, pso, &ident, &wg_reqs, &desc);
        desc.mode = D3D12_DISPATCH_MODE_MULTI_NODE_GPU_INPUT;
        desc.num_multi_instances = 2;
        vkd3d_test_set_context("Multi GPU Input - multi + stride 16");
        execute_workgraph_test(&context, pso, &ident, &wg_reqs, &desc);
    }

    ID3D12StateObject_Release(pso);
    destroy_workgraph_test_context(&context);
    vkd3d_test_set_context(NULL);
}

static uint32_t two_entry_grid_covers(const uint32_t *grid, uint32_t value_index)
{
    uint32_t x, y, z;

    x = value_index % 10;
    y = (value_index / 10) % 10;
    z = value_index / 100;
    return x < grid[0] * 2 && y < grid[1] * 3 && z < grid[2] * 4;
}

void test_workgraph_multi_node_gpu_input_entries(void)
{
    /* One D3D12_MULTI_NODE_GPU_INPUT with inputs to two different entry points. EntryA adds 1 and EntryB adds
     * 0x10000 per thread. The inputs have different record strides (16 with padding, 12, and 0 to repeat one record),
     * and the input array itself has a stride of 32 bytes for a 24 byte D3D12_NODE_GPU_INPUT. */
    static const uint32_t records_a[] = { 1, 2, 2, 9, 2, 1, 1, 9 };
    static const uint32_t records_b[] = { 2, 2, 2, 1, 1, 1, 2, 1, 2 };
    static const D3D12_NODE_ID entry_a_id = { u"EntryA", 0 };
    static const D3D12_NODE_ID entry_b_id = { u"EntryB", 0 };
    D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS wg_reqs;
    ID3D12StateObjectProperties1 *props1 = NULL;
    D3D12_MULTI_NODE_GPU_INPUT multi_gpu_input;
    struct test_context_workgraph context;
    D3D12_DISPATCH_GRAPH_DESC dispatch_desc;
    ID3D12WorkGraphProperties *props = NULL;
    D3D12_SET_PROGRAM_DESC program_desc;
    D3D12_NODE_GPU_INPUT node_inputs[3];
    uint8_t input_array[3 * 32];
    ID3D12Resource *records_buffer;
    D3D12_GPU_VIRTUAL_ADDRESS va;
    ID3D12Resource *scratch = NULL;
    ID3D12Resource *input_multi;
    struct resource_readback rb;
    D3D12_PROGRAM_IDENTIFIER ident;
    UINT index_a, index_b, num_inputs;
    ID3D12Resource *output;
    ID3D12Resource *inputs;
    uint8_t records[80];
    ID3D12StateObject *pso;
    unsigned int i, j;
    HRESULT hr;

    if (!init_workgraph_test_context(&context))
        return;

    pso = create_workgraph_pso(&context, two_entry_dxil, u"Dummy", context.default_root_uav_rs);
    if (!pso)
    {
        destroy_workgraph_test_context(&context);
        return;
    }

    hr = ID3D12StateObject_QueryInterface(pso, &IID_ID3D12WorkGraphProperties, (void **)&props);
    ok(SUCCEEDED(hr), "Failed to query work graph props, hr #%x.\n", (int)hr);
    hr = ID3D12StateObject_QueryInterface(pso, &IID_ID3D12StateObjectProperties1, (void **)&props1);
    ok(SUCCEEDED(hr), "Failed to query SOP1, hr #%x.\n", (int)hr);
    if (!props || !props1)
        goto out;

    ok(ID3D12WorkGraphProperties_GetNumEntrypoints(props, 0) == 2, "Expected 2 entry points, got %u.\n",
            ID3D12WorkGraphProperties_GetNumEntrypoints(props, 0));
    /* The order of the entry points is not defined, so look up both. */
    index_a = ID3D12WorkGraphProperties_GetEntrypointIndex(props, 0, entry_a_id);
    index_b = ID3D12WorkGraphProperties_GetEntrypointIndex(props, 0, entry_b_id);
    ok(index_a < 2 && index_b < 2 && index_a != index_b, "Unexpected entry point indices %u, %u.\n", index_a, index_b);
    if (index_a >= 2 || index_b >= 2 || index_a == index_b)
        goto out;

    ident = ID3D12StateObjectProperties1_GetProgramIdentifier(props1, u"Dummy");
    memset(&wg_reqs, 0, sizeof(wg_reqs));
    ID3D12WorkGraphProperties_GetWorkGraphMemoryRequirements(props, 0, &wg_reqs);

    memset(records, 0, sizeof(records));
    memcpy(records, records_a, sizeof(records_a));
    memcpy(records + 32, records_b, sizeof(records_b));
    records_buffer = create_upload_buffer(context.context.device, sizeof(records), records);
    va = ID3D12Resource_GetGPUVirtualAddress(records_buffer);

    /* EntryA: 2 records at stride 16. EntryB: 3 records at stride 12. EntryA again: 1 record at stride 0, repeated 3 times. */
    node_inputs[0].EntrypointIndex = index_a;
    node_inputs[0].NumRecords = 2;
    node_inputs[0].Records.StartAddress = va;
    node_inputs[0].Records.StrideInBytes = 16;
    node_inputs[1].EntrypointIndex = index_b;
    node_inputs[1].NumRecords = 3;
    node_inputs[1].Records.StartAddress = va + 32;
    node_inputs[1].Records.StrideInBytes = 12;
    node_inputs[2].EntrypointIndex = index_a;
    node_inputs[2].NumRecords = 3;
    node_inputs[2].Records.StartAddress = va + 16;
    node_inputs[2].Records.StrideInBytes = 0;

    memset(input_array, 0, sizeof(input_array));
    for (i = 0; i < ARRAY_SIZE(node_inputs); i++)
        memcpy(input_array + 32 * i, &node_inputs[i], sizeof(node_inputs[i]));
    inputs = create_upload_buffer(context.context.device, sizeof(input_array), input_array);

    /* First one input per entry point, then a third input that targets EntryA again. */
    for (num_inputs = 2; num_inputs <= ARRAY_SIZE(node_inputs); num_inputs++)
    {
        vkd3d_test_set_context(num_inputs == 2 ? "two entry points" : "two entry points, EntryA twice");

        multi_gpu_input.NumNodeInputs = num_inputs;
        multi_gpu_input.NodeInputs.StartAddress = ID3D12Resource_GetGPUVirtualAddress(inputs);
        multi_gpu_input.NodeInputs.StrideInBytes = 32;
        input_multi = create_upload_buffer(context.context.device, sizeof(multi_gpu_input), &multi_gpu_input);

        scratch = NULL;
        if (wg_reqs.MinSizeInBytes)
        {
            scratch = create_default_buffer(context.context.device, wg_reqs.MinSizeInBytes,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
        }

        output = create_default_buffer(context.context.device, 1024 * sizeof(uint32_t),
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);

        ID3D12GraphicsCommandList_SetComputeRootSignature(context.context.list, context.default_root_uav_rs);
        ID3D12GraphicsCommandList_SetComputeRootUnorderedAccessView(context.context.list, 0,
                ID3D12Resource_GetGPUVirtualAddress(output));

        memset(&program_desc, 0, sizeof(program_desc));
        program_desc.Type = D3D12_PROGRAM_TYPE_WORK_GRAPH;
        if (scratch)
        {
            program_desc.WorkGraph.BackingMemory.SizeInBytes = wg_reqs.MinSizeInBytes;
            program_desc.WorkGraph.BackingMemory.StartAddress = ID3D12Resource_GetGPUVirtualAddress(scratch);
        }
        program_desc.WorkGraph.Flags = D3D12_SET_WORK_GRAPH_FLAG_INITIALIZE;
        program_desc.WorkGraph.ProgramIdentifier = ident;
        ID3D12GraphicsCommandList10_SetProgram(context.list, &program_desc);

        memset(&dispatch_desc, 0, sizeof(dispatch_desc));
        dispatch_desc.Mode = D3D12_DISPATCH_MODE_MULTI_NODE_GPU_INPUT;
        dispatch_desc.MultiNodeGPUInput = ID3D12Resource_GetGPUVirtualAddress(input_multi);
        for (i = 0; i < 2; i++)
            ID3D12GraphicsCommandList10_DispatchGraph(context.list, &dispatch_desc);

        transition_resource_state(context.context.list, output,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
        get_buffer_readback_with_command_list(output, DXGI_FORMAT_R32_UINT, &rb,
                context.context.queue, context.context.list);
        reset_command_list(context.context.list, context.context.allocator);

        for (i = 0; i < 1024; i++)
        {
            uint32_t expected = 0;
            uint32_t v;

            for (j = 0; j < 2; j++)
                if (two_entry_grid_covers(&records_a[4 * j], i))
                    expected += 1;
            for (j = 0; j < 3; j++)
                if (two_entry_grid_covers(&records_b[3 * j], i))
                    expected += 0x10000;
            if (num_inputs > 2 && two_entry_grid_covers(&records_a[4], i))
                expected += 3;
            /* Two DispatchGraph calls. */
            expected *= 2;

            v = get_readback_uint(&rb, i, 0, 0);
            /* The NVIDIA driver on Windows gives a wrong count when two inputs with different strides target
             * the same entry point (measured on an RTX 4090). The spec allows several inputs to the same node. */
            bug_if(use_warp_device || (num_inputs > 2 && is_nvidia_windows_device(context.context.device)))
            ok(expected == v, "Value %u: expected #%x, got #%x.\n", i, expected, v);
        }

        release_resource_readback(&rb);
        if (scratch)
            ID3D12Resource_Release(scratch);
        ID3D12Resource_Release(output);
        ID3D12Resource_Release(input_multi);
    }
    vkd3d_test_set_context(NULL);

    ID3D12Resource_Release(inputs);
    ID3D12Resource_Release(records_buffer);

out:
    if (props1)
        ID3D12StateObjectProperties1_Release(props1);
    if (props)
        ID3D12WorkGraphProperties_Release(props);
    ID3D12StateObject_Release(pso);
    destroy_workgraph_test_context(&context);
}

void test_workgraph_rw_entry_input(void)
{
    /* An entry point that writes to its input record (RWThreadNodeInputRecord). The shader adds 1 to RWBuf[value]
     * if it reads back value + 100 after its write, and 0x10000 if it reads another value.
     * With separate records, each thread must see its own write. With a record stride of 0 all records are one
     * record in memory: the native NVIDIA driver on Windows lets the threads see each other's writes there, so
     * only the launch count is checked (each record runs once). The spec makes the writeable part of GPU input
     * records undefined during graph execution (WorkGraphs.md, D3D12_NODE_GPU_INPUT), so the record data in the
     * application's buffer is not checked. */
    static const struct
    {
        const char *name;
        D3D12_DISPATCH_MODE mode;
        uint32_t stride;
        uint32_t constant_value; /* UINT32_MAX: record i has the value i. */
    } tests[] =
    {
        { "GPU input, packed", D3D12_DISPATCH_MODE_NODE_GPU_INPUT, 4, UINT32_MAX },
        { "GPU input, stride 0", D3D12_DISPATCH_MODE_NODE_GPU_INPUT, 0, 7 },
        { "Multi GPU input, stride 0", D3D12_DISPATCH_MODE_MULTI_NODE_GPU_INPUT, 0, 11 },
        { "CPU input, packed", D3D12_DISPATCH_MODE_NODE_CPU_INPUT, 4, UINT32_MAX },
        { "CPU input, stride 0", D3D12_DISPATCH_MODE_NODE_CPU_INPUT, 0, 9 },
    };
    enum { NUM_RECORDS = 256 };
    D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS wg_reqs;
    D3D12_MULTI_NODE_GPU_INPUT multi_gpu_input;
    struct test_context_workgraph context;
    D3D12_DISPATCH_GRAPH_DESC dispatch_desc;
    D3D12_SET_PROGRAM_DESC program_desc;
    D3D12_NODE_GPU_INPUT node_gpu_input;
    struct resource_readback rb;
    uint32_t records[NUM_RECORDS];
    D3D12_PROGRAM_IDENTIFIER ident;
    ID3D12Resource *records_buffer;
    ID3D12Resource *input_multi;
    ID3D12Resource *scratch;
    ID3D12Resource *output;
    ID3D12Resource *input;
    ID3D12StateObject *pso;
    unsigned int i, j;

    if (!init_workgraph_test_context(&context))
        return;

    pso = create_workgraph_pso(&context, rw_entry_input_dxil, u"Dummy", context.default_root_uav_rs);
    if (!pso)
    {
        destroy_workgraph_test_context(&context);
        return;
    }
    check_work_graph_properties(pso, u"Dummy", u"RWEntry", NULL, 4, &ident, &wg_reqs);

    for (i = 0; i < ARRAY_SIZE(tests); i++)
    {
        vkd3d_test_set_context("%s", tests[i].name);

        for (j = 0; j < NUM_RECORDS; j++)
            records[j] = tests[i].constant_value == UINT32_MAX ? j : tests[i].constant_value;

        /* GPU input records in a default heap buffer, in the shader resource state that the spec asks for. */
        records_buffer = create_default_buffer(context.context.device, sizeof(records),
                D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
        upload_buffer_data(records_buffer, 0, sizeof(records), records, context.context.queue, context.context.list);
        reset_command_list(context.context.list, context.context.allocator);
        transition_resource_state(context.context.list, records_buffer,
                D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

        node_gpu_input.EntrypointIndex = 0;
        node_gpu_input.NumRecords = NUM_RECORDS;
        node_gpu_input.Records.StartAddress = ID3D12Resource_GetGPUVirtualAddress(records_buffer);
        node_gpu_input.Records.StrideInBytes = tests[i].stride;
        input = create_upload_buffer(context.context.device, sizeof(node_gpu_input), &node_gpu_input);

        multi_gpu_input.NumNodeInputs = 1;
        multi_gpu_input.NodeInputs.StartAddress = ID3D12Resource_GetGPUVirtualAddress(input);
        multi_gpu_input.NodeInputs.StrideInBytes = 0;
        input_multi = create_upload_buffer(context.context.device, sizeof(multi_gpu_input), &multi_gpu_input);

        scratch = NULL;
        if (wg_reqs.MinSizeInBytes)
        {
            scratch = create_default_buffer(context.context.device, wg_reqs.MinSizeInBytes,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
        }
        output = create_default_buffer(context.context.device, 1024 * sizeof(uint32_t),
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);

        ID3D12GraphicsCommandList_SetComputeRootSignature(context.context.list, context.default_root_uav_rs);
        ID3D12GraphicsCommandList_SetComputeRootUnorderedAccessView(context.context.list, 0,
                ID3D12Resource_GetGPUVirtualAddress(output));

        memset(&program_desc, 0, sizeof(program_desc));
        program_desc.Type = D3D12_PROGRAM_TYPE_WORK_GRAPH;
        if (scratch)
        {
            program_desc.WorkGraph.BackingMemory.SizeInBytes = wg_reqs.MinSizeInBytes;
            program_desc.WorkGraph.BackingMemory.StartAddress = ID3D12Resource_GetGPUVirtualAddress(scratch);
        }
        program_desc.WorkGraph.Flags = D3D12_SET_WORK_GRAPH_FLAG_INITIALIZE;
        program_desc.WorkGraph.ProgramIdentifier = ident;
        ID3D12GraphicsCommandList10_SetProgram(context.list, &program_desc);

        memset(&dispatch_desc, 0, sizeof(dispatch_desc));
        dispatch_desc.Mode = tests[i].mode;
        switch (tests[i].mode)
        {
            case D3D12_DISPATCH_MODE_NODE_GPU_INPUT:
                dispatch_desc.NodeGPUInput = ID3D12Resource_GetGPUVirtualAddress(input);
                break;
            case D3D12_DISPATCH_MODE_MULTI_NODE_GPU_INPUT:
                dispatch_desc.MultiNodeGPUInput = ID3D12Resource_GetGPUVirtualAddress(input_multi);
                break;
            default:
                dispatch_desc.NodeCPUInput.EntrypointIndex = 0;
                dispatch_desc.NodeCPUInput.NumRecords = NUM_RECORDS;
                dispatch_desc.NodeCPUInput.pRecords = records;
                dispatch_desc.NodeCPUInput.RecordStrideInBytes = tests[i].stride;
                break;
        }
        ID3D12GraphicsCommandList10_DispatchGraph(context.list, &dispatch_desc);

        transition_resource_state(context.context.list, output,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
        get_buffer_readback_with_command_list(output, DXGI_FORMAT_R32_UINT, &rb,
                context.context.queue, context.context.list);
        reset_command_list(context.context.list, context.context.allocator);

        if (tests[i].constant_value == UINT32_MAX)
        {
            for (j = 0; j < 1024; j++)
            {
                uint32_t expected = j < NUM_RECORDS ? 1 : 0;
                uint32_t v = get_readback_uint(&rb, j, 0, 0);
                ok(v == expected, "Value %u: expected #%x, got #%x.\n", j, expected, v);
            }
        }
        else
        {
            uint32_t launches = 0;

            for (j = 0; j < 1024; j++)
            {
                uint32_t v = get_readback_uint(&rb, j, 0, 0);
                launches += (v & 0xffff) + (v >> 16);
            }
            ok(launches == NUM_RECORDS, "Expected %u launches, got %u.\n", NUM_RECORDS, launches);
        }

        /* The system copies CPU input records, so the application's array does not change. */
        for (j = 0; j < NUM_RECORDS; j++)
        {
            uint32_t expected = tests[i].constant_value == UINT32_MAX ? j : tests[i].constant_value;
            ok(records[j] == expected, "CPU record %u: expected %u, got %u.\n", j, expected, records[j]);
        }

        release_resource_readback(&rb);
        if (scratch)
            ID3D12Resource_Release(scratch);
        ID3D12Resource_Release(output);
        ID3D12Resource_Release(input_multi);
        ID3D12Resource_Release(input);
        ID3D12Resource_Release(records_buffer);
    }
    vkd3d_test_set_context(NULL);

    ID3D12StateObject_Release(pso);
    destroy_workgraph_test_context(&context);
}

static HRESULT try_create_workgraph_pso(struct test_context_workgraph *context, D3D12_SHADER_BYTECODE code,
        LPCWSTR entry_point, ID3D12StateObject **pso)
{
    D3D12_NODE_ID entry_point_id;
    D3D12_GLOBAL_ROOT_SIGNATURE grs_desc;
    D3D12_STATE_SUBOBJECT subobjects[3];
    D3D12_STATE_OBJECT_DESC pso_desc;
    D3D12_WORK_GRAPH_DESC wg_desc;
    D3D12_DXIL_LIBRARY_DESC dxil;

    memset(&pso_desc, 0, sizeof(pso_desc));
    memset(subobjects, 0, sizeof(subobjects));
    memset(&dxil, 0, sizeof(dxil));
    memset(&wg_desc, 0, sizeof(wg_desc));
    pso_desc.NumSubobjects = ARRAY_SIZE(subobjects);
    pso_desc.pSubobjects = subobjects;
    pso_desc.Type = D3D12_STATE_OBJECT_TYPE_EXECUTABLE;
    grs_desc.pGlobalRootSignature = context->default_root_uav_rs;

    subobjects[0].pDesc = &dxil;
    subobjects[0].Type = D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY;
    subobjects[1].pDesc = &wg_desc;
    subobjects[1].Type = D3D12_STATE_SUBOBJECT_TYPE_WORK_GRAPH;
    subobjects[2].pDesc = &grs_desc;
    subobjects[2].Type = D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE;

    dxil.DXILLibrary = code;
    wg_desc.Flags = D3D12_WORK_GRAPH_FLAG_INCLUDE_ALL_AVAILABLE_NODES;
    wg_desc.ProgramName = u"Dummy";
    if (entry_point)
    {
        entry_point_id.Name = entry_point;
        entry_point_id.ArrayIndex = 0;
        wg_desc.NumEntrypoints = 1;
        wg_desc.pEntrypoints = &entry_point_id;
    }

    *pso = NULL;
    return ID3D12Device5_CreateStateObject(context->device, &pso_desc, &IID_ID3D12StateObject, (void **)pso);
}

static void workgraph_execute_depth_limit_32(struct test_context_workgraph *context, ID3D12StateObject *pso);

void test_workgraph_depth_limit(void)
{
    /* The longest chain of nodes is at most 32 (D3D12_WORK_GRAPHS_MAX_NODE_DEPTH), and a recursive node counts
     * by its declared recursion depth (WorkGraphs.md, Node count limits). depth_limit_32 has a chain of 32 nodes,
     * depth_limit_33 a chain of 33. A graph that is too deep, or that names a missing entry point, must fail with
     * E_INVALIDARG (as on native NVIDIA) after the engine has started to build its program, without a crash, and
     * the device must stay usable. */
    struct test_context_workgraph context;
    ID3D12StateObject *pso;
    HRESULT hr;

    if (!init_workgraph_test_context(&context))
        return;

    hr = try_create_workgraph_pso(&context, depth_limit_32_dxil, NULL, &pso);
    ok(hr == S_OK && pso, "Chain of 32 nodes: expected a state object, got hr #%x.\n", (int)hr);
    if (pso)
    {
        if (hr == S_OK)
            workgraph_execute_depth_limit_32(&context, pso);
        ID3D12StateObject_Release(pso);
    }

    hr = try_create_workgraph_pso(&context, depth_limit_33_dxil, NULL, &pso);
    ok(hr == E_INVALIDARG, "Chain of 33 nodes: expected E_INVALIDARG, got hr #%x.\n", (int)hr);
    if (pso)
        ID3D12StateObject_Release(pso);

    /* An entry point in the work graph description that names no node of the library. */
    hr = try_create_workgraph_pso(&context, depth_limit_32_dxil, u"NoSuchNode", &pso);
    ok(hr == E_INVALIDARG, "Missing entry point: expected E_INVALIDARG, got hr #%x.\n", (int)hr);
    if (pso)
        ID3D12StateObject_Release(pso);

    hr = ID3D12Device5_GetDeviceRemovedReason(context.device);
    ok(hr == S_OK, "Device removed, hr #%x.\n", (int)hr);

    hr = try_create_workgraph_pso(&context, depth_limit_32_dxil, NULL, &pso);
    ok(hr == S_OK, "Chain of 32 nodes after the failure: expected S_OK, got hr #%x.\n", (int)hr);
    if (pso)
        ID3D12StateObject_Release(pso);

    destroy_workgraph_test_context(&context);
}

static void workgraph_set_fault(const char *value)
{
#ifdef _WIN32
    SetEnvironmentVariableA("AMDGPU_WDDM_WG_FAIL", value);
#else
    if (value)
        setenv("AMDGPU_WDDM_WG_FAIL", value, 1);
    else
        unsetenv("AMDGPU_WDDM_WG_FAIL");
#endif
}

/* The lab flavour of the amdgpu-wddm engine reads AMDGPU_WDDM_WG_MULTI_INPUT when it creates a work graph: small
 * staging and large input sizes and few workgroups let a test cross each limit of the multi GPU input passes with a
 * few thousand records. Other engines ignore the variable, and the tests give the same results with any value. */
#define WG_MULTI_INPUT_SMALL "staging=262144,large=2048,groups=2"

static void workgraph_set_multi_input_config(const char *value)
{
    const char *env = getenv("VKD3D_TEST_WORKGRAPH_MULTI_INPUT");

    /* VKD3D_TEST_WORKGRAPH_MULTI_INPUT replaces WG_MULTI_INPUT_SMALL, for a negative control with smaller limits. */
    if (value && env && env[0])
        value = env;
#ifdef _WIN32
    SetEnvironmentVariableA("AMDGPU_WDDM_WG_MULTI_INPUT", value);
#else
    if (value)
        setenv("AMDGPU_WDDM_WG_MULTI_INPUT", value, 1);
    else
        unsetenv("AMDGPU_WDDM_WG_MULTI_INPUT");
#endif
}

void test_workgraph_create_failure(void)
{
    /* The lab flavour of the amdgpu-wddm engine reads AMDGPU_WDDM_WG_FAIL at each work graph creation and fails
     * it at the named point as if an allocation failed there. Each point must give E_OUTOFMEMORY without a crash,
     * and the device must stay usable. depth_limit_32 has 2 nodes and 30 recursion depth slots (2 to 31); slot 31
     * is in the last level, so "pipeline:31" fails after the pipelines of all earlier levels were created.
     * Set VKD3D_TEST_WORKGRAPH_FAULT_INJECTION=1 to run this test; other engines ignore the variable. */
    static const char *points[] = { "slots", "program", "pipeline:0", "pipeline:31" };
    struct test_context_workgraph context;
    const char *env;
    ID3D12StateObject *pso;
    unsigned int i;
    HRESULT hr;

    env = getenv("VKD3D_TEST_WORKGRAPH_FAULT_INJECTION");
    if (!env || env[0] != '1')
    {
        skip("Set VKD3D_TEST_WORKGRAPH_FAULT_INJECTION=1 to run the fault injection test.\n");
        return;
    }

    if (!init_workgraph_test_context(&context))
        return;

    for (i = 0; i < ARRAY_SIZE(points); i++)
    {
        vkd3d_test_set_context("%s", points[i]);
        workgraph_set_fault(points[i]);
        hr = try_create_workgraph_pso(&context, depth_limit_32_dxil, NULL, &pso);
        workgraph_set_fault(NULL);
        ok(hr == E_OUTOFMEMORY, "Expected E_OUTOFMEMORY, got hr #%x.\n", (int)hr);
        ok(!pso, "Expected no state object.\n");
        if (pso)
            ID3D12StateObject_Release(pso);

        hr = ID3D12Device5_GetDeviceRemovedReason(context.device);
        ok(hr == S_OK, "Device removed, hr #%x.\n", (int)hr);
    }
    vkd3d_test_set_context(NULL);

    hr = try_create_workgraph_pso(&context, depth_limit_32_dxil, NULL, &pso);
    ok(hr == S_OK, "After the injected failures: expected S_OK, got hr #%x.\n", (int)hr);
    if (pso)
        ID3D12StateObject_Release(pso);

    destroy_workgraph_test_context(&context);
}

static HRESULT create_workgraph_pso_nodes(struct test_context_workgraph *context, D3D12_SHADER_BYTECODE code,
        const D3D12_NODE *nodes, unsigned int nodes_count, ID3D12StateObject **pso)
{
    D3D12_GLOBAL_ROOT_SIGNATURE grs_desc;
    D3D12_STATE_SUBOBJECT subobjects[3];
    D3D12_STATE_OBJECT_DESC pso_desc;
    D3D12_WORK_GRAPH_DESC wg_desc;
    D3D12_DXIL_LIBRARY_DESC dxil;

    memset(&pso_desc, 0, sizeof(pso_desc));
    memset(subobjects, 0, sizeof(subobjects));
    memset(&dxil, 0, sizeof(dxil));
    memset(&wg_desc, 0, sizeof(wg_desc));
    pso_desc.NumSubobjects = ARRAY_SIZE(subobjects);
    pso_desc.pSubobjects = subobjects;
    pso_desc.Type = D3D12_STATE_OBJECT_TYPE_EXECUTABLE;
    grs_desc.pGlobalRootSignature = context->default_root_uav_rs;

    subobjects[0].pDesc = &dxil;
    subobjects[0].Type = D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY;
    subobjects[1].pDesc = &wg_desc;
    subobjects[1].Type = D3D12_STATE_SUBOBJECT_TYPE_WORK_GRAPH;
    subobjects[2].pDesc = &grs_desc;
    subobjects[2].Type = D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE;

    dxil.DXILLibrary = code;
    wg_desc.Flags = D3D12_WORK_GRAPH_FLAG_INCLUDE_ALL_AVAILABLE_NODES;
    wg_desc.ProgramName = u"Dummy";
    wg_desc.NumExplicitlyDefinedNodes = nodes_count;
    wg_desc.pExplicitlyDefinedNodes = nodes;

    *pso = NULL;
    return ID3D12Device5_CreateStateObject(context->device, &pso_desc, &IID_ID3D12StateObject, (void **)pso);
}

/* Runs one DispatchGraph with CPU input to entry point 0 and reads back the first 16 values of the output UAV. */
static void workgraph_run_cpu_input(struct test_context_workgraph *context, ID3D12StateObject *pso,
        const void *records, size_t stride, size_t count,
        const D3D12_GPU_VIRTUAL_ADDRESS_RANGE_AND_STRIDE *local_root_table, uint32_t *values)
{
    D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS wg_reqs;
    ID3D12StateObjectProperties1 *props1;
    ID3D12WorkGraphProperties *props;
    D3D12_PROGRAM_IDENTIFIER ident;
    ID3D12Resource *scratch = NULL;
    struct resource_readback rb;
    ID3D12Resource *output;
    unsigned int i;
    HRESULT hr;

    hr = ID3D12StateObject_QueryInterface(pso, &IID_ID3D12StateObjectProperties1, (void **)&props1);
    ok(SUCCEEDED(hr), "Failed to query ID3D12StateObjectProperties1, hr #%x.\n", (int)hr);
    hr = ID3D12StateObject_QueryInterface(pso, &IID_ID3D12WorkGraphProperties, (void **)&props);
    ok(SUCCEEDED(hr), "Failed to query ID3D12WorkGraphProperties, hr #%x.\n", (int)hr);
    ident = ID3D12StateObjectProperties1_GetProgramIdentifier(props1, u"Dummy");
    ID3D12WorkGraphProperties_GetWorkGraphMemoryRequirements(props, 0, &wg_reqs);
    ID3D12WorkGraphProperties_Release(props);
    ID3D12StateObjectProperties1_Release(props1);

    ID3D12GraphicsCommandList_SetComputeRootSignature(context->context.list, context->default_root_uav_rs);
    output = create_default_buffer(context->context.device, 4 * 1024,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
    ID3D12GraphicsCommandList_SetComputeRootUnorderedAccessView(context->context.list, 0,
            ID3D12Resource_GetGPUVirtualAddress(output));

    execute_workgraph_pso_simple(context, pso, &ident, &wg_reqs, records, stride, count, local_root_table, &scratch);

    transition_resource_state(context->context.list, output,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    get_buffer_readback_with_command_list(output, DXGI_FORMAT_R32_UINT, &rb,
            context->context.queue, context->context.list);
    reset_command_list(context->context.list, context->context.allocator);
    for (i = 0; i < 16; i++)
        values[i] = get_readback_uint(&rb, i, 0, 0);

    release_resource_readback(&rb);
    if (scratch)
        ID3D12Resource_Release(scratch);
    ID3D12Resource_Release(output);
}

void test_workgraph_lrat_order(void)
{
    /* Default local root arguments table indices are given in the order of graph population: the explicitly
     * defined nodes first, then the listed entry points, then INCLUDE_ALL_AVAILABLE_NODES in export order
     * (WorkGraphs.md, D3D12_WORK_GRAPH_DESC and [NodeLocalRootArgumentsTableIndex]). C has the explicit index 0.
     * The explicitly defined nodes are B, then A, so B gets 1 and A gets 2. Each table record holds a different
     * constant, and each node adds its constant to its own UAV element. */
    static const uint32_t local_data[3][4] = { { 100 }, { 200 }, { 300 } };
    static const struct
    {
        const WCHAR *name;
        uint32_t index;
        uint32_t uav;
    } expected[] =
    {
        { u"A", 2, 0 },
        { u"B", 1, 1 },
        { u"C", 0, 2 },
    };
    D3D12_GPU_VIRTUAL_ADDRESS_RANGE_AND_STRIDE local_table;
    D3D12_THREAD_LAUNCH_OVERRIDES overrides;
    struct test_context_workgraph context;
    ID3D12WorkGraphProperties *props;
    D3D12_NODE nodes[2];
    ID3D12StateObject *pso;
    ID3D12Resource *local;
    uint32_t values[16];
    D3D12_NODE_ID id;
    unsigned int i;
    UINT index;
    HRESULT hr;

    if (!init_workgraph_test_context(&context))
        return;

    memset(&overrides, 0, sizeof(overrides));
    memset(nodes, 0, sizeof(nodes));
    for (i = 0; i < ARRAY_SIZE(nodes); i++)
    {
        nodes[i].NodeType = D3D12_NODE_TYPE_SHADER;
        nodes[i].Shader.OverridesType = D3D12_NODE_OVERRIDES_TYPE_THREAD_LAUNCH;
        nodes[i].Shader.pThreadLaunchOverrides = &overrides;
    }
    nodes[0].Shader.Shader = u"B";
    nodes[1].Shader.Shader = u"A";

    hr = create_workgraph_pso_nodes(&context, lrat_order_dxil, nodes, ARRAY_SIZE(nodes), &pso);
    ok(hr == S_OK, "Failed to create state object, hr #%x.\n", (int)hr);
    if (FAILED(hr))
    {
        destroy_workgraph_test_context(&context);
        return;
    }

    hr = ID3D12StateObject_QueryInterface(pso, &IID_ID3D12WorkGraphProperties, (void **)&props);
    ok(SUCCEEDED(hr), "Failed to query ID3D12WorkGraphProperties, hr #%x.\n", (int)hr);
    for (i = 0; i < ARRAY_SIZE(expected); i++)
    {
        id.Name = expected[i].name;
        id.ArrayIndex = 0;
        index = ID3D12WorkGraphProperties_GetNodeIndex(props, 0, id);
        index = ID3D12WorkGraphProperties_GetNodeLocalRootArgumentsTableIndex(props, 0, index);
        ok(index == expected[i].index, "Node %u: expected table index %u, got %u.\n", i, expected[i].index, index);
    }
    ID3D12WorkGraphProperties_Release(props);

    local = create_upload_buffer(context.context.device, sizeof(local_data), local_data);
    local_table.StartAddress = ID3D12Resource_GetGPUVirtualAddress(local);
    local_table.StrideInBytes = sizeof(local_data[0]);
    local_table.SizeInBytes = sizeof(local_data);
    workgraph_run_cpu_input(&context, pso, NULL, 0, 1, &local_table, values);

    for (i = 0; i < ARRAY_SIZE(expected); i++)
    {
        ok(values[expected[i].uav] == local_data[expected[i].index][0], "Node %u: expected %u, got %u.\n",
                i, local_data[expected[i].index][0], values[expected[i].uav]);
    }

    ID3D12Resource_Release(local);
    ID3D12StateObject_Release(pso);
    destroy_workgraph_test_context(&context);
}

/* ASCII copy of a node name for messages. */
static const char *workgraph_dbgstr_w(const WCHAR *str)
{
    static char buffers[4][64];
    static unsigned int next;
    char *buffer;
    unsigned int i;

    if (!str)
        return "(null)";
    buffer = buffers[next++ % ARRAY_SIZE(buffers)];
    for (i = 0; i + 1 < sizeof(buffers[0]) && str[i]; i++)
        buffer[i] = str[i] < 0x80 ? (char)str[i] : '?';
    buffer[i] = '\0';
    return buffer;
}

struct workgraph_order_node
{
    const WCHAR *name;
    UINT array_index;
};

struct workgraph_order_case
{
    const char *name;
    D3D12_WORK_GRAPH_FLAGS flags;
    const struct workgraph_order_node *entry_list;
    unsigned int entry_list_count;
    /* Export name of one explicitly defined node, or NULL. */
    const WCHAR *explicit_node;
    BOOL explicit_program_entry;
    /* The library lists its exports, in the reverse of the definition order. */
    bool export_list;
    HRESULT expected_hr;
    const struct workgraph_order_node *nodes;
    unsigned int node_count;
    const struct workgraph_order_node *entries;
    unsigned int entry_count;
};

static HRESULT create_workgraph_pso_desc(struct test_context_workgraph *context, D3D12_SHADER_BYTECODE code,
        const D3D12_EXPORT_DESC *exports, unsigned int export_count, const D3D12_WORK_GRAPH_DESC *wg_desc,
        ID3D12StateObject **pso)
{
    D3D12_GLOBAL_ROOT_SIGNATURE grs_desc;
    D3D12_STATE_SUBOBJECT subobjects[3];
    D3D12_STATE_OBJECT_DESC pso_desc;
    D3D12_DXIL_LIBRARY_DESC dxil;

    memset(&pso_desc, 0, sizeof(pso_desc));
    memset(subobjects, 0, sizeof(subobjects));
    memset(&dxil, 0, sizeof(dxil));
    pso_desc.NumSubobjects = ARRAY_SIZE(subobjects);
    pso_desc.pSubobjects = subobjects;
    pso_desc.Type = D3D12_STATE_OBJECT_TYPE_EXECUTABLE;
    grs_desc.pGlobalRootSignature = context->default_root_uav_rs;

    subobjects[0].pDesc = &dxil;
    subobjects[0].Type = D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY;
    subobjects[1].pDesc = wg_desc;
    subobjects[1].Type = D3D12_STATE_SUBOBJECT_TYPE_WORK_GRAPH;
    subobjects[2].pDesc = &grs_desc;
    subobjects[2].Type = D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE;
    dxil.DXILLibrary = code;
    dxil.NumExports = export_count;
    dxil.pExports = export_count ? (D3D12_EXPORT_DESC *)exports : NULL;

    *pso = NULL;
    return ID3D12Device5_CreateStateObject(context->device, &pso_desc, &IID_ID3D12StateObject, (void **)pso);
}

static void check_work_graph_node_order(ID3D12Device5 *device, ID3D12StateObject *pso,
        const struct workgraph_order_case *test)
{
    ID3D12WorkGraphProperties *props;
    D3D12_NODE_ID id;
    unsigned int i;
    HRESULT hr;
    UINT value;

    hr = ID3D12StateObject_QueryInterface(pso, &IID_ID3D12WorkGraphProperties, (void **)&props);
    ok(SUCCEEDED(hr), "Failed to query ID3D12WorkGraphProperties, hr #%x.\n", (int)hr);
    if (FAILED(hr))
        return;

    value = ID3D12WorkGraphProperties_GetNumNodes(props, 0);
    ok(value == test->node_count, "Expected %u nodes, got %u.\n", test->node_count, value);
    for (i = 0; i < test->node_count; i++)
    {
        id = ID3D12WorkGraphProperties_GetNodeID(props, 0, i);
        ok(export_strequal(id.Name, test->nodes[i].name) && id.ArrayIndex == test->nodes[i].array_index,
                "Node %u: expected %s[%u], got %s[%u].\n", i, workgraph_dbgstr_w(test->nodes[i].name),
                test->nodes[i].array_index, workgraph_dbgstr_w(id.Name), id.ArrayIndex);

        id.Name = test->nodes[i].name;
        id.ArrayIndex = test->nodes[i].array_index;
        value = ID3D12WorkGraphProperties_GetNodeIndex(props, 0, id);
        ok(value == i, "GetNodeIndex(%s[%u]): expected %u, got %u.\n", workgraph_dbgstr_w(id.Name), id.ArrayIndex,
                i, value);
    }

    /* Invalid indices and IDs (WorkGraphs.md, GetNumNodes, GetNodeID and GetNodeIndex). */
    id = ID3D12WorkGraphProperties_GetNodeID(props, 0, test->node_count);
    ok(!id.Name && !id.ArrayIndex, "GetNodeID(%u): expected {NULL, 0}, got %s[%u].\n", test->node_count,
            workgraph_dbgstr_w(id.Name), id.ArrayIndex);
    id = ID3D12WorkGraphProperties_GetNodeID(props, 1, 0);
    ok(!id.Name && !id.ArrayIndex, "GetNodeID of graph 1: expected {NULL, 0}, got %s[%u].\n",
            workgraph_dbgstr_w(id.Name), id.ArrayIndex);
    value = ID3D12WorkGraphProperties_GetNumNodes(props, 1);
    /* The Microsoft runtime implements ID3D12WorkGraphProperties (no DDI asks the driver) and returns 0, with
     * the NVIDIA driver and with amdgpu-wddm on the installed route alike. */
    bug_if(!workgraph_is_vkd3d_proton(device))
    ok(value == UINT32_MAX, "GetNumNodes of graph 1: expected -1, got %u.\n", value);
    id.Name = u"Arr";
    id.ArrayIndex = 2;
    value = ID3D12WorkGraphProperties_GetNodeIndex(props, 0, id);
    ok(value == UINT32_MAX, "GetNodeIndex(Arr[2]): expected -1, got %u.\n", value);
    id.Name = u"Nope";
    id.ArrayIndex = 0;
    value = ID3D12WorkGraphProperties_GetNodeIndex(props, 0, id);
    ok(value == UINT32_MAX, "GetNodeIndex(Nope): expected -1, got %u.\n", value);
    id.Name = test->nodes[0].name;
    id.ArrayIndex = test->nodes[0].array_index;
    value = ID3D12WorkGraphProperties_GetNodeIndex(props, 1, id);
    ok(value == UINT32_MAX, "GetNodeIndex of graph 1: expected -1, got %u.\n", value);

    value = ID3D12WorkGraphProperties_GetNumEntrypoints(props, 0);
    ok(value == test->entry_count, "Expected %u entry points, got %u.\n", test->entry_count, value);
    for (i = 0; i < test->entry_count; i++)
    {
        id = ID3D12WorkGraphProperties_GetEntrypointID(props, 0, i);
        ok(export_strequal(id.Name, test->entries[i].name) && id.ArrayIndex == test->entries[i].array_index,
                "Entry point %u: expected %s[%u], got %s[%u].\n", i, workgraph_dbgstr_w(test->entries[i].name),
                test->entries[i].array_index, workgraph_dbgstr_w(id.Name), id.ArrayIndex);

        id.Name = test->entries[i].name;
        id.ArrayIndex = test->entries[i].array_index;
        value = ID3D12WorkGraphProperties_GetEntrypointIndex(props, 0, id);
        ok(value == i, "GetEntrypointIndex(%s[%u]): expected %u, got %u.\n", workgraph_dbgstr_w(id.Name),
                id.ArrayIndex, i, value);
    }

    id = ID3D12WorkGraphProperties_GetEntrypointID(props, 0, test->entry_count);
    ok(!id.Name && !id.ArrayIndex, "GetEntrypointID(%u): expected {NULL, 0}, got %s[%u].\n", test->entry_count,
            workgraph_dbgstr_w(id.Name), id.ArrayIndex);
    id = ID3D12WorkGraphProperties_GetEntrypointID(props, 1, 0);
    ok(!id.Name && !id.ArrayIndex, "GetEntrypointID of graph 1: expected {NULL, 0}, got %s[%u].\n",
            workgraph_dbgstr_w(id.Name), id.ArrayIndex);
    value = ID3D12WorkGraphProperties_GetNumEntrypoints(props, 1);
    ok(value == UINT32_MAX, "GetNumEntrypoints of graph 1: expected -1, got %u.\n", value);
    /* The last node of each case is not an entry point. */
    id.Name = test->nodes[test->node_count - 1].name;
    id.ArrayIndex = test->nodes[test->node_count - 1].array_index;
    value = ID3D12WorkGraphProperties_GetEntrypointIndex(props, 0, id);
    ok(value == UINT32_MAX || test->node_count == 1, "GetEntrypointIndex(%s[%u]): expected -1, got %u.\n",
            workgraph_dbgstr_w(id.Name), id.ArrayIndex, value);
    id.Name = test->entries[0].name;
    id.ArrayIndex = test->entries[0].array_index;
    value = ID3D12WorkGraphProperties_GetEntrypointIndex(props, 1, id);
    ok(value == UINT32_MAX, "GetEntrypointIndex of graph 1: expected -1, got %u.\n", value);

    ID3D12WorkGraphProperties_Release(props);
}

void test_workgraph_node_order(void)
{
    /* The node order of a work graph is the order of population (WorkGraphs.md, D3D12_WORK_GRAPH_DESC): first
     * the explicitly defined nodes, then the listed entry points, then INCLUDE_ALL_AVAILABLE_NODES in the
     * export order of the library. A node that is added also adds its outputs, depth first, in the order the
     * shader declares them; an array output adds its existing elements in index order. A node that is already
     * in the graph adds nothing. An explicitly defined node that is not an entry point does not add its
     * outputs; they are added when the population from an entry point reaches the node. GetNodeID and
     * GetNodeIndex are inverses over this order. The entry point indices are in the same order. The test
     * creates the state objects only; it does not dispatch. */
#define N(name) { u"" #name, 0 }
#define ARR(index) { u"Arr", index }
    static const struct workgraph_order_node all_nodes[] =
            { N(Zeta), N(Mid), N(Kid), N(Lone), N(Beta), N(Alpha), ARR(1), ARR(3), N(Omega), N(Pi) };
    static const struct workgraph_order_node omega_nodes[] = { N(Omega), N(Lone), N(Pi) };
    static const struct workgraph_order_node omega_zeta_nodes[] =
            { N(Omega), N(Lone), N(Pi), N(Zeta), N(Mid), N(Kid), N(Beta), N(Alpha), ARR(1), ARR(3) };
    static const struct workgraph_order_node beta_first_nodes[] =
            { N(Beta), N(Zeta), N(Mid), N(Kid), N(Lone), N(Alpha), ARR(1), ARR(3), N(Omega), N(Pi) };
    static const struct workgraph_order_node mid_nodes[] = { N(Mid), N(Kid), N(Lone) };
    static const struct workgraph_order_node arr1_nodes[] = { ARR(1) };
    static const struct workgraph_order_node arr2_list[] = { ARR(2) };
    static const struct workgraph_order_node zeta_omega[] = { N(Zeta), N(Omega) };
    static const struct workgraph_order_node omega_zeta[] = { N(Omega), N(Zeta) };
    static const struct workgraph_order_node omega[] = { N(Omega) };
    static const struct workgraph_order_node mid[] = { N(Mid) };
#undef N
#undef ARR
    static const struct workgraph_order_case tests[] =
    {
        { "include all", D3D12_WORK_GRAPH_FLAG_INCLUDE_ALL_AVAILABLE_NODES, NULL, 0, NULL, FALSE, false, S_OK,
                all_nodes, ARRAY_SIZE(all_nodes), zeta_omega, ARRAY_SIZE(zeta_omega) },
        { "include all, export list", D3D12_WORK_GRAPH_FLAG_INCLUDE_ALL_AVAILABLE_NODES, NULL, 0, NULL, FALSE, true,
                S_OK, all_nodes, ARRAY_SIZE(all_nodes), zeta_omega, ARRAY_SIZE(zeta_omega) },
        { "entry Omega", 0, omega, ARRAY_SIZE(omega), NULL, FALSE, false, S_OK,
                omega_nodes, ARRAY_SIZE(omega_nodes), omega, ARRAY_SIZE(omega) },
        { "entries Omega Zeta", 0, omega_zeta, ARRAY_SIZE(omega_zeta), NULL, FALSE, false, S_OK,
                omega_zeta_nodes, ARRAY_SIZE(omega_zeta_nodes), omega_zeta, ARRAY_SIZE(omega_zeta) },
        { "entry Omega, include all", D3D12_WORK_GRAPH_FLAG_INCLUDE_ALL_AVAILABLE_NODES, omega, ARRAY_SIZE(omega),
                NULL, FALSE, false, S_OK, omega_zeta_nodes, ARRAY_SIZE(omega_zeta_nodes), omega_zeta, ARRAY_SIZE(omega_zeta) },
        { "explicit Beta, include all", D3D12_WORK_GRAPH_FLAG_INCLUDE_ALL_AVAILABLE_NODES, NULL, 0, u"Beta", FALSE, false,
                S_OK, beta_first_nodes, ARRAY_SIZE(beta_first_nodes), zeta_omega, ARRAY_SIZE(zeta_omega) },
        { "explicit entry Mid", 0, NULL, 0, u"Mid", TRUE, false, S_OK, mid_nodes, ARRAY_SIZE(mid_nodes),
                mid, ARRAY_SIZE(mid) },
        { "entry Arr[1]", 0, arr1_nodes, ARRAY_SIZE(arr1_nodes), NULL, FALSE, false, S_OK,
                arr1_nodes, ARRAY_SIZE(arr1_nodes), arr1_nodes, ARRAY_SIZE(arr1_nodes) },
        /* Kid is not an entry point, and no node in the graph writes to it. */
        { "explicit Kid only", 0, NULL, 0, u"Kid", FALSE, false, E_INVALIDARG },
        /* Arr[2] does not exist. */
        { "entry Arr[2]", 0, arr2_list, ARRAY_SIZE(arr2_list), NULL, FALSE, false, E_INVALIDARG },
    };
    static const WCHAR *export_names[] =
            { u"Pi", u"Lone", u"Arr1", u"Arr3", u"Kid", u"Mid", u"Beta", u"Omega", u"Alpha", u"Zeta" };
    D3D12_EXPORT_DESC exports[ARRAY_SIZE(export_names)];
    D3D12_THREAD_LAUNCH_OVERRIDES overrides;
    struct test_context_workgraph context;
    D3D12_NODE_ID entry_ids[2];
    D3D12_WORK_GRAPH_DESC wg_desc;
    ID3D12StateObject *pso;
    D3D12_NODE node;
    unsigned int i, j;
    HRESULT hr;

#include "shaders/workgraph/headers/node_order.h"

    if (!init_workgraph_test_context(&context))
        return;

    memset(exports, 0, sizeof(exports));
    for (i = 0; i < ARRAY_SIZE(exports); i++)
        exports[i].Name = export_names[i];

    for (i = 0; i < ARRAY_SIZE(tests); i++)
    {
        vkd3d_test_set_context("%s", tests[i].name);

        memset(&wg_desc, 0, sizeof(wg_desc));
        wg_desc.ProgramName = u"Dummy";
        wg_desc.Flags = tests[i].flags;
        for (j = 0; j < tests[i].entry_list_count; j++)
        {
            entry_ids[j].Name = tests[i].entry_list[j].name;
            entry_ids[j].ArrayIndex = tests[i].entry_list[j].array_index;
        }
        wg_desc.NumEntrypoints = tests[i].entry_list_count;
        wg_desc.pEntrypoints = tests[i].entry_list_count ? entry_ids : NULL;

        if (tests[i].explicit_node)
        {
            memset(&overrides, 0, sizeof(overrides));
            memset(&node, 0, sizeof(node));
            node.NodeType = D3D12_NODE_TYPE_SHADER;
            node.Shader.Shader = tests[i].explicit_node;
            if (tests[i].explicit_program_entry)
            {
                overrides.pProgramEntry = &tests[i].explicit_program_entry;
                node.Shader.OverridesType = D3D12_NODE_OVERRIDES_TYPE_THREAD_LAUNCH;
                node.Shader.pThreadLaunchOverrides = &overrides;
            }
            else
                node.Shader.OverridesType = D3D12_NODE_OVERRIDES_TYPE_NONE;
            wg_desc.NumExplicitlyDefinedNodes = 1;
            wg_desc.pExplicitlyDefinedNodes = &node;
        }

        hr = create_workgraph_pso_desc(&context, node_order_dxil, exports,
                tests[i].export_list ? ARRAY_SIZE(exports) : 0, &wg_desc, &pso);
        if (tests[i].expected_hr == S_OK)
            ok(hr == S_OK, "Failed to create state object, hr #%x.\n", (int)hr);
        else
            ok(FAILED(hr), "Expected failure, hr #%x.\n", (int)hr);
        if (SUCCEEDED(hr))
        {
            if (tests[i].expected_hr == S_OK)
                check_work_graph_node_order(context.device, pso, &tests[i]);
            ID3D12StateObject_Release(pso);
        }
    }
    vkd3d_test_set_context(NULL);

    destroy_workgraph_test_context(&context);
}

void test_workgraph_ddi_order(void)
{
    /* amdgpu-wddm fork: VKD3D_WORK_GRAPH_FLAG_DDI_ORDER_AMDGPU_WDDM (libs/vkd3d/workgraphs.c), the description that
     * the system D3D12 driver (bc250-win engine-ddi, work-graphs.cpp) gives the engine: every node of the graph is
     * explicitly defined, and the entry points are pEntrypoints in that order, also where the population from the
     * shaders would order them differently. A program entry that pEntrypoints does not list, INCLUDE_ALL_AVAILABLE_NODES
     * and a rename are refused. D3D12 defines no such flag, so the test runs on vkd3d-proton only. It uses the
     * library of test_workgraph_node_order, where Zeta and Omega are the program entries. */
    static const WCHAR *export_names[] =
            { u"Pi", u"Lone", u"Arr1", u"Arr3", u"Kid", u"Mid", u"Beta", u"Omega", u"Alpha", u"Zeta" };
    static const D3D12_NODE_ID omega_zeta[] = { { u"Omega", 0 }, { u"Zeta", 0 } };
    static const D3D12_NODE_ID zeta_omega[] = { { u"Zeta", 0 }, { u"Omega", 0 } };
    static const D3D12_NODE_ID omega[] = { { u"Omega", 0 } };
    static const D3D12_NODE_ID renamed = { u"Renamed", 0 };
    static const struct
    {
        const char *name;
        D3D12_WORK_GRAPH_FLAGS flags;
        const D3D12_NODE_ID *entries;
        unsigned int entry_count;
        bool rename;
        HRESULT expected_hr;
    }
    tests[] =
    {
        { "entries Omega Zeta", 0, omega_zeta, ARRAY_SIZE(omega_zeta), false, S_OK },
        { "entries Zeta Omega", 0, zeta_omega, ARRAY_SIZE(zeta_omega), false, S_OK },
        { "program entry Zeta not listed", 0, omega, ARRAY_SIZE(omega), false, E_INVALIDARG },
        { "include all", D3D12_WORK_GRAPH_FLAG_INCLUDE_ALL_AVAILABLE_NODES, omega_zeta, ARRAY_SIZE(omega_zeta), false,
                E_INVALIDARG },
        { "Omega renamed", 0, omega_zeta, ARRAY_SIZE(omega_zeta), true, E_NOTIMPL },
    };
    D3D12_NODE nodes[ARRAY_SIZE(export_names)];
    D3D12_COMMON_COMPUTE_NODE_OVERRIDES overrides;
    struct test_context_workgraph context;
    ID3D12WorkGraphProperties *props;
    D3D12_WORK_GRAPH_DESC wg_desc;
    ID3D12StateObject *pso;
    unsigned int i, j;
    D3D12_NODE_ID id;
    HRESULT hr;
    UINT value;

#include "shaders/workgraph/headers/node_order.h"

    if (!init_workgraph_test_context(&context))
        return;
    if (!workgraph_is_vkd3d_proton(context.device))
    {
        skip("The DDI order flag is a flag of vkd3d-proton.\n");
        destroy_workgraph_test_context(&context);
        return;
    }

    for (i = 0; i < ARRAY_SIZE(tests); i++)
    {
        vkd3d_test_set_context("%s", tests[i].name);

        memset(nodes, 0, sizeof(nodes));
        for (j = 0; j < ARRAY_SIZE(nodes); j++)
        {
            nodes[j].NodeType = D3D12_NODE_TYPE_SHADER;
            nodes[j].Shader.Shader = export_names[j];
            nodes[j].Shader.OverridesType = D3D12_NODE_OVERRIDES_TYPE_NONE;
            if (tests[i].rename && export_strequal(export_names[j], u"Omega"))
            {
                memset(&overrides, 0, sizeof(overrides));
                overrides.pNewName = &renamed;
                nodes[j].Shader.OverridesType = D3D12_NODE_OVERRIDES_TYPE_COMMON_COMPUTE;
                nodes[j].Shader.pCommonComputeNodeOverrides = &overrides;
            }
        }

        memset(&wg_desc, 0, sizeof(wg_desc));
        wg_desc.ProgramName = u"DDI";
        wg_desc.Flags = tests[i].flags | (D3D12_WORK_GRAPH_FLAGS)0x80000000u;
        wg_desc.NumEntrypoints = tests[i].entry_count;
        wg_desc.pEntrypoints = tests[i].entries;
        wg_desc.NumExplicitlyDefinedNodes = ARRAY_SIZE(nodes);
        wg_desc.pExplicitlyDefinedNodes = nodes;

        hr = create_workgraph_pso_desc(&context, node_order_dxil, NULL, 0, &wg_desc, &pso);
        ok(hr == tests[i].expected_hr, "Expected hr #%x, got #%x.\n", (int)tests[i].expected_hr, (int)hr);
        if (FAILED(hr))
            continue;

        hr = ID3D12StateObject_QueryInterface(pso, &IID_ID3D12WorkGraphProperties, (void **)&props);
        ok(SUCCEEDED(hr), "Failed to query ID3D12WorkGraphProperties, hr #%x.\n", (int)hr);
        if (SUCCEEDED(hr))
        {
            value = ID3D12WorkGraphProperties_GetNumNodes(props, 0);
            ok(value == ARRAY_SIZE(nodes), "Expected %u nodes, got %u.\n", (unsigned int)ARRAY_SIZE(nodes), value);
            value = ID3D12WorkGraphProperties_GetNumEntrypoints(props, 0);
            ok(value == tests[i].entry_count, "Expected %u entry points, got %u.\n", tests[i].entry_count, value);
            for (j = 0; j < tests[i].entry_count; j++)
            {
                id = ID3D12WorkGraphProperties_GetEntrypointID(props, 0, j);
                ok(export_strequal(id.Name, tests[i].entries[j].Name) && !id.ArrayIndex,
                        "Entry point %u: expected %s, got %s[%u].\n", j,
                        workgraph_dbgstr_w(tests[i].entries[j].Name), workgraph_dbgstr_w(id.Name), id.ArrayIndex);
                value = ID3D12WorkGraphProperties_GetEntrypointIndex(props, 0, tests[i].entries[j]);
                ok(value == j, "GetEntrypointIndex(%s): expected %u, got %u.\n",
                        workgraph_dbgstr_w(tests[i].entries[j].Name), j, value);
            }
            ID3D12WorkGraphProperties_Release(props);
        }
        ID3D12StateObject_Release(pso);
    }
    vkd3d_test_set_context(NULL);

    destroy_workgraph_test_context(&context);
}

void test_workgraph_array_self_recursion(void)
{
    /* N[1] is the only element of the node array N and has NodeMaxRecursionDepth(1). It recurses through
     * element 1 of a sparse output array of N (element 0 is a hole), or through a scalar output to N[1]. A node
     * may target itself, but not another node of its own array (WorkGraphs.md, Node array constraints).
     * Depth 0 adds GetRemainingRecursionLevels() + 1 = 2 to RWBuf[0], depth 1 adds 1 to RWBuf[1]. */
    static const uint32_t record = 0;
    static const struct
    {
        const char *name;
        D3D12_SHADER_BYTECODE code;
    } tests[] =
    {
        { "sparse output array", { sparse_self_recursion_code_dxil, sizeof(sparse_self_recursion_code_dxil) } },
        { "scalar output", { scalar_self_recursion_code_dxil, sizeof(scalar_self_recursion_code_dxil) } },
    };
    struct test_context_workgraph context;
    ID3D12StateObject *pso;
    uint32_t values[16];
    unsigned int i;
    HRESULT hr;

    if (!init_workgraph_test_context(&context))
        return;

    for (i = 0; i < ARRAY_SIZE(tests); i++)
    {
        vkd3d_test_set_context("%s", tests[i].name);
        hr = try_create_workgraph_pso(&context, tests[i].code, NULL, &pso);
        ok(hr == S_OK, "Failed to create state object, hr #%x.\n", (int)hr);
        if (FAILED(hr))
            continue;

        workgraph_run_cpu_input(&context, pso, &record, sizeof(record), 1, NULL, values);
        ok(values[0] == 2, "Depth 0: expected 2, got %u.\n", values[0]);
        ok(values[1] == 1, "Depth 1: expected 1, got %u.\n", values[1]);
        ok(values[2] == 0, "Depth 2: expected 0, got %u.\n", values[2]);
        ID3D12StateObject_Release(pso);
    }
    vkd3d_test_set_context(NULL);

    destroy_workgraph_test_context(&context);
}

void test_workgraph_empty_cpu_input(void)
{
    /* For an empty input record, pRecords and RecordStrideInBytes of D3D12_NODE_CPU_INPUT are ignored
     * (WorkGraphs.md, D3D12_NODE_CPU_INPUT). With pRecords NULL and each stride, the entry point must run once
     * for each record. */
    static const uint32_t strides[] = { 0, 4, 16, 4096 };
    struct test_context_workgraph context;
    ID3D12StateObject *pso;
    uint32_t values[16];
    unsigned int i;
    HRESULT hr;

    if (!init_workgraph_test_context(&context))
        return;

    hr = try_create_workgraph_pso(&context, empty_entry_dxil, NULL, &pso);
    ok(hr == S_OK, "Failed to create state object, hr #%x.\n", (int)hr);
    if (FAILED(hr))
    {
        destroy_workgraph_test_context(&context);
        return;
    }

    for (i = 0; i < ARRAY_SIZE(strides); i++)
    {
        vkd3d_test_set_context("stride %u", strides[i]);
        workgraph_run_cpu_input(&context, pso, NULL, strides[i], 37, NULL, values);
        ok(values[0] == 37, "Expected 37 launches, got %u.\n", values[0]);
    }
    vkd3d_test_set_context(NULL);

    ID3D12StateObject_Release(pso);
    destroy_workgraph_test_context(&context);
}

void test_workgraph_cpu_input_extent(void)
{
    /* The CPU input of an entry point must read only the application's record bytes. The last record is at the
     * end of a page, and the next page is not accessible.
     * rw_entry_input has a 4-byte record. With a stride of 16, the last record has no padding after it.
     * track_rw_entry has a 4-byte record with [NodeTrackRWInputSharing]. The internal word of an implementation is
     * not part of the application's record, so GetEntrypointRecordSizeInBytes() must report 4. Native NVIDIA
     * refuses this state object with E_INVALIDARG; the cases then do not run. */
#ifdef _WIN32
    static const struct
    {
        const char *name;
        bool tracked;
        uint32_t stride;
        uint32_t count;
    } tests[] =
    {
        { "record, stride 4", false, 4, 3 },
        { "record, stride 16", false, 16, 2 },
        { "tracked record, stride 4", true, 4, 3 },
        { "tracked record, stride 16", true, 16, 2 },
        { "tracked record, stride 0", true, 0, 5 },
    };
    struct test_context_workgraph context;
    ID3D12StateObject *pso[2] = { NULL };
    uint32_t values[16], *records;
    ID3D12WorkGraphProperties *props;
    SYSTEM_INFO info;
    DWORD old_protect;
    unsigned int i, j;
    uint8_t *pages;
    size_t span;
    UINT size;
    HRESULT hr;

    if (!init_workgraph_test_context(&context))
        return;

    GetSystemInfo(&info);
    pages = VirtualAlloc(NULL, 2 * info.dwPageSize, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    ok(!!pages, "Failed to allocate pages.\n");
    if (!pages)
    {
        destroy_workgraph_test_context(&context);
        return;
    }
    VirtualProtect(pages + info.dwPageSize, info.dwPageSize, PAGE_NOACCESS, &old_protect);

    hr = try_create_workgraph_pso(&context, rw_entry_input_dxil, NULL, &pso[0]);
    ok(hr == S_OK, "Failed to create state object, hr #%x.\n", (int)hr);

    hr = try_create_workgraph_pso(&context, track_rw_entry_dxil, NULL, &pso[1]);
    if (workgraph_is_vkd3d_proton(context.device))
        ok(hr == S_OK, "Failed to create the tracked state object, hr #%x.\n", (int)hr);
    else
        ok(hr == S_OK || hr == E_INVALIDARG, "Tracked state object: unexpected hr #%x.\n", (int)hr);
    if (pso[1])
    {
        hr = ID3D12StateObject_QueryInterface(pso[1], &IID_ID3D12WorkGraphProperties, (void **)&props);
        ok(SUCCEEDED(hr), "Failed to query ID3D12WorkGraphProperties, hr #%x.\n", (int)hr);
        size = ID3D12WorkGraphProperties_GetEntrypointRecordSizeInBytes(props, 0, 0);
        ok(size == 4, "Expected record size 4, got %u.\n", size);
        ID3D12WorkGraphProperties_Release(props);
    }

    for (i = 0; i < ARRAY_SIZE(tests); i++)
    {
        if (!pso[tests[i].tracked])
            continue;
        vkd3d_test_set_context("%s", tests[i].name);

        span = tests[i].stride ? (tests[i].count - 1) * tests[i].stride + 4 : 4;
        records = (uint32_t *)(pages + info.dwPageSize - span);
        for (j = 0; j < (tests[i].stride ? tests[i].count : 1); j++)
            records[j * tests[i].stride / 4] = 3 + j;

        workgraph_run_cpu_input(&context, pso[tests[i].tracked], records, tests[i].stride, tests[i].count,
                NULL, values);
        for (j = 0; j < 16; j++)
        {
            uint32_t expected = 0;

            if (tests[i].stride && j >= 3 && j < 3 + tests[i].count)
                expected = 1;
            else if (!tests[i].stride && j == 3)
                expected = tests[i].count;
            ok(values[j] == expected, "Value %u: expected %u, got %u.\n", j, expected, values[j]);
        }
    }
    vkd3d_test_set_context(NULL);

    for (i = 0; i < ARRAY_SIZE(pso); i++)
    {
        if (pso[i])
            ID3D12StateObject_Release(pso[i]);
    }
    VirtualFree(pages, 0, MEM_RELEASE);
    destroy_workgraph_test_context(&context);
#else
    skip("The CPU input extent test needs VirtualAlloc.\n");
#endif
}

/* Set VKD3D_TEST_WORKGRAPH_CASE to a part of a case name to run only the cases whose name contains it. */
static bool workgraph_case_enabled(const char *name)
{
    const char *env = getenv("VKD3D_TEST_WORKGRAPH_CASE");

    return !env || !env[0] || strstr(name, env);
}

struct workgraph_multi_input
{
    ID3D12Resource *buffer;
    D3D12_GPU_VIRTUAL_ADDRESS va;
};

/* Writes one D3D12_MULTI_NODE_GPU_INPUT at offset 0 of an upload buffer and the D3D12_NODE_GPU_INPUT array at
 * offset 256, with a stride of 32 bytes. */
static void workgraph_create_multi_input(struct test_context_workgraph *context,
        const D3D12_NODE_GPU_INPUT *inputs, unsigned int inputs_count, UINT num_node_inputs, UINT64 input_stride,
        struct workgraph_multi_input *multi)
{
    D3D12_MULTI_NODE_GPU_INPUT header;
    unsigned int i;
    uint8_t *data;
    size_t size;

    size = 256 + 32 * max(inputs_count, 1u);
    data = calloc(1, size);
    for (i = 0; i < inputs_count; i++)
        memcpy(data + 256 + 32 * i, &inputs[i], sizeof(inputs[i]));
    multi->buffer = create_upload_buffer(context->context.device, size, NULL);
    multi->va = ID3D12Resource_GetGPUVirtualAddress(multi->buffer);

    memset(&header, 0, sizeof(header));
    header.NumNodeInputs = num_node_inputs;
    header.NodeInputs.StartAddress = multi->va + 256;
    header.NodeInputs.StrideInBytes = input_stride;
    memcpy(data, &header, sizeof(header));
    update_buffer_data(multi->buffer, 0, size, data);
    free(data);
}

static bool workgraph_get_program(ID3D12StateObject *pso, D3D12_PROGRAM_IDENTIFIER *ident,
        D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS *wg_reqs, UINT *entry_indices, const D3D12_NODE_ID *entry_ids,
        unsigned int entry_count)
{
    ID3D12StateObjectProperties1 *props1 = NULL;
    ID3D12WorkGraphProperties *props = NULL;
    unsigned int i;
    bool ret = true;
    HRESULT hr;

    hr = ID3D12StateObject_QueryInterface(pso, &IID_ID3D12StateObjectProperties1, (void **)&props1);
    ok(SUCCEEDED(hr), "Failed to query ID3D12StateObjectProperties1, hr #%x.\n", (int)hr);
    hr = ID3D12StateObject_QueryInterface(pso, &IID_ID3D12WorkGraphProperties, (void **)&props);
    ok(SUCCEEDED(hr), "Failed to query ID3D12WorkGraphProperties, hr #%x.\n", (int)hr);
    if (!props1 || !props)
    {
        ret = false;
        goto out;
    }

    *ident = ID3D12StateObjectProperties1_GetProgramIdentifier(props1, u"Dummy");
    memset(wg_reqs, 0, sizeof(*wg_reqs));
    ID3D12WorkGraphProperties_GetWorkGraphMemoryRequirements(props, 0, wg_reqs);
    for (i = 0; i < entry_count; i++)
    {
        /* The order of the entry points is not defined, so look up each. */
        entry_indices[i] = ID3D12WorkGraphProperties_GetEntrypointIndex(props, 0, entry_ids[i]);
        ok(entry_indices[i] < entry_count, "Unexpected entry point index %u.\n", entry_indices[i]);
        if (entry_indices[i] >= entry_count)
            ret = false;
    }

out:
    if (props)
        ID3D12WorkGraphProperties_Release(props);
    if (props1)
        ID3D12StateObjectProperties1_Release(props1);
    return ret;
}

/* Records the root arguments, SetProgram with initialization of the backing memory and one DispatchGraph. */
static void workgraph_record_dispatch(struct test_context_workgraph *context, ID3D12GraphicsCommandList *list,
        const D3D12_PROGRAM_IDENTIFIER *ident, ID3D12Resource *scratch, UINT64 scratch_size,
        ID3D12Resource *output, const D3D12_DISPATCH_GRAPH_DESC *dispatch_desc)
{
    ID3D12GraphicsCommandList10 *list10;
    D3D12_SET_PROGRAM_DESC program_desc;
    HRESULT hr;

    hr = ID3D12GraphicsCommandList_QueryInterface(list, &IID_ID3D12GraphicsCommandList10, (void **)&list10);
    ok(SUCCEEDED(hr), "Failed to query ID3D12GraphicsCommandList10, hr #%x.\n", (int)hr);
    if (FAILED(hr))
        return;

    ID3D12GraphicsCommandList_SetComputeRootSignature(list, context->default_root_uav_rs);
    ID3D12GraphicsCommandList_SetComputeRootUnorderedAccessView(list, 0, ID3D12Resource_GetGPUVirtualAddress(output));

    memset(&program_desc, 0, sizeof(program_desc));
    program_desc.Type = D3D12_PROGRAM_TYPE_WORK_GRAPH;
    if (scratch)
    {
        program_desc.WorkGraph.BackingMemory.SizeInBytes = scratch_size;
        program_desc.WorkGraph.BackingMemory.StartAddress = ID3D12Resource_GetGPUVirtualAddress(scratch);
    }
    program_desc.WorkGraph.Flags = D3D12_SET_WORK_GRAPH_FLAG_INITIALIZE;
    program_desc.WorkGraph.ProgramIdentifier = *ident;
    ID3D12GraphicsCommandList10_SetProgram(list10, &program_desc);
    ID3D12GraphicsCommandList10_DispatchGraph(list10, dispatch_desc);
    ID3D12GraphicsCommandList10_Release(list10);
}

static ID3D12Resource *workgraph_create_backing_memory(struct test_context_workgraph *context,
        const D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS *wg_reqs)
{
    if (!wg_reqs->MinSizeInBytes)
        return NULL;
    return create_default_buffer(context->context.device, wg_reqs->MinSizeInBytes,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
}

static ID3D12Resource *workgraph_create_zeroed_output(struct test_context_workgraph *context, size_t size)
{
    ID3D12Resource *output;
    void *zeros;

    output = create_default_buffer(context->context.device, size,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
    zeros = calloc(1, size);
    ok(zeros != NULL, "Failed to allocate zero buffer.\n");
    upload_buffer_data(output, 0, size, zeros, context->context.queue, context->context.list);
    free(zeros);
    reset_command_list(context->context.list, context->context.allocator);
    transition_resource_state(context->context.list, output,
            D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    return output;
}

static void workgraph_read_output(struct test_context_workgraph *context, ID3D12Resource *output,
        uint32_t *values, unsigned int count)
{
    struct resource_readback rb;
    unsigned int i;

    transition_resource_state(context->context.list, output,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    get_buffer_readback_with_command_list(output, DXGI_FORMAT_R32_UINT, &rb,
            context->context.queue, context->context.list);
    reset_command_list(context->context.list, context->context.allocator);
    for (i = 0; i < count; i++)
        values[i] = get_readback_uint(&rb, i, 0, 0);
    release_resource_readback(&rb);
}

static void workgraph_execute_depth_limit_32(struct test_context_workgraph *context, ID3D12StateObject *pso)
{
    static const D3D12_NODE_ID entry = {u"EntryNode", 0};
    D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS wg_reqs;
    D3D12_PROGRAM_IDENTIFIER ident;
    ID3D12Resource *scratch = NULL;
    ID3D12Resource *output;
    uint32_t values[64];
    UINT entry_index;
    unsigned int i;
    HRESULT hr;

    if (!workgraph_get_program(pso, &ident, &wg_reqs, &entry_index, &entry, 1))
    {
        ok(false, "Failed to get the 32-node program.\n");
        return;
    }
    ok(entry_index == 0, "Expected entry point 0, got %u.\n", entry_index);
    if (entry_index != 0)
        return;

    /* A fresh zeroed UAV makes every missing or duplicate recursive step observable. */
    output = workgraph_create_zeroed_output(context, sizeof(values));
    ID3D12GraphicsCommandList_SetComputeRootSignature(context->context.list, context->default_root_uav_rs);
    ID3D12GraphicsCommandList_SetComputeRootUnorderedAccessView(context->context.list, 0,
            ID3D12Resource_GetGPUVirtualAddress(output));
    execute_workgraph_pso_simple(context, pso, &ident, &wg_reqs, NULL, 0, 1, NULL, &scratch);
    workgraph_read_output(context, output, values, ARRAY_SIZE(values));

    /* EntryNode emits depth 0; Recursive runs at depths 0..30, then its output is invalid. */
    for (i = 0; i < ARRAY_SIZE(values); i++)
        ok(values[i] == (i <= 30), "Depth word %u: expected %u, got %u.\n",
                i, i <= 30, values[i]);
    hr = ID3D12Device5_GetDeviceRemovedReason(context->device);
    ok(hr == S_OK, "Device removed after the 32-node dispatch, hr #%x.\n", (int)hr);

    if (scratch)
        ID3D12Resource_Release(scratch);
    ID3D12Resource_Release(output);
}

void test_workgraph_output_validity(void)
{
    /* Launch writes nine words and emits no records. A spurious child would
     * write 0xbad to word 15. Check all sixteen words in every dispatch. */
    static const uint32_t expected[][16] =
    {
        {10, 2, 0x80000001, 0x80000001, 3, 0x80000001, 0x80000001, 3, 0x80000001},
        { 8, 2, 0x80000000,          1, 2, 0x80000000,          1, 2, 0x80000000},
    };
    static const WCHAR *names[] = {u"Launch", u"Child3", u"Large36", u"Large37", u"Large70"};
    static const char *modes[] = {"cpu", "multi-cpu", "gpu", "multi-gpu"};
    static const D3D12_NODE_ID entry = {u"Launch", 0};
    D3D12_DISPATCH_GRAPH_DESC dispatches[ARRAY_SIZE(modes)];
    D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS reqs[2];
    D3D12_EXPORT_DESC exports[ARRAY_SIZE(names)];
    D3D12_NODE nodes[ARRAY_SIZE(names)];
    ID3D12StateObject *pso[2] = {NULL, NULL};
    struct test_context_workgraph context;
    ID3D12Resource *scratch, *output, *records, *gpu;
    D3D12_NODE_GPU_INPUT gpu_input;
    struct workgraph_multi_input multi;
    D3D12_PROGRAM_IDENTIFIER ident[2];
    D3D12_WORK_GRAPH_DESC graph;
    unsigned int mode, i, j, variant;
    uint32_t values[16], unused = 0;
    UINT entry_index[2];
    bool engine;
    HRESULT hr;

#include "shaders/workgraph/headers/output_validity.h"

    if (!init_workgraph_test_context(&context))
        return;

    engine = workgraph_is_vkd3d_proton(context.device);
    hr = try_create_workgraph_pso(&context, output_validity_dxil, u"Launch", &pso[0]);
    ok(hr == S_OK && pso[0], "Failed to link all targets, hr %#x.\n", (int)hr);
    if (FAILED(hr) || !pso[0])
        goto done;

    memset(&graph, 0, sizeof(graph));
    graph.ProgramName = u"Dummy";
    graph.NumEntrypoints = 1;
    graph.pEntrypoints = &entry;
    if (engine)
    {
        /* Same library, but the DDI final list omits some named exports. */
        memset(nodes, 0, sizeof(nodes));
        for (i = 0; i < ARRAY_SIZE(names); i++)
        {
            nodes[i].NodeType = D3D12_NODE_TYPE_SHADER;
            nodes[i].Shader.Shader = names[i];
            nodes[i].Shader.OverridesType = D3D12_NODE_OVERRIDES_TYPE_NONE;
        }
        graph.Flags = (D3D12_WORK_GRAPH_FLAGS)0x80000000u;
        graph.NumExplicitlyDefinedNodes = ARRAY_SIZE(nodes);
        graph.pExplicitlyDefinedNodes = nodes;
        hr = create_workgraph_pso_desc(&context, output_validity_dxil, NULL, 0, &graph, &pso[1]);
    }
    else
    {
        /* Express the same membership through the public DXIL library export list. */
        memset(exports, 0, sizeof(exports));
        for (i = 0; i < ARRAY_SIZE(names); i++)
            exports[i].Name = names[i];
        graph.Flags = D3D12_WORK_GRAPH_FLAG_INCLUDE_ALL_AVAILABLE_NODES;
        hr = create_workgraph_pso_desc(&context, output_validity_dxil, exports, ARRAY_SIZE(exports), &graph, &pso[1]);
    }
    ok(hr == S_OK && pso[1], "Failed to link subset, hr %#x.\n", (int)hr);
    if (FAILED(hr) || !pso[1])
        goto done;

    /* Launch is the only entry in both programs. All four descriptors can be reused. */
    for (i = 0; i < ARRAY_SIZE(pso); i++)
        if (!workgraph_get_program(pso[i], &ident[i], &reqs[i], &entry_index[i], &entry, 1))
            goto done;

    /* An empty record ignores its data. Keep all strides nonzero, including the
     * multi-input descriptor strides, to avoid the separate stride-zero cases. */
    memset(dispatches, 0, sizeof(dispatches));
    dispatches[0].Mode = D3D12_DISPATCH_MODE_NODE_CPU_INPUT;
    dispatches[0].NodeCPUInput.EntrypointIndex = entry_index[0];
    dispatches[0].NodeCPUInput.NumRecords = 1;
    dispatches[0].NodeCPUInput.pRecords = &unused;
    dispatches[0].NodeCPUInput.RecordStrideInBytes = sizeof(unused);
    dispatches[1].Mode = D3D12_DISPATCH_MODE_MULTI_NODE_CPU_INPUT;
    dispatches[1].MultiNodeCPUInput.NumNodeInputs = 1;
    dispatches[1].MultiNodeCPUInput.pNodeInputs = &dispatches[0].NodeCPUInput;
    dispatches[1].MultiNodeCPUInput.NodeInputStrideInBytes = sizeof(D3D12_NODE_CPU_INPUT);

    records = create_upload_buffer(context.context.device, sizeof(unused), &unused);
    memset(&gpu_input, 0, sizeof(gpu_input));
    gpu_input.EntrypointIndex = entry_index[0];
    gpu_input.NumRecords = 1;
    gpu_input.Records.StartAddress = ID3D12Resource_GetGPUVirtualAddress(records);
    gpu_input.Records.StrideInBytes = sizeof(unused);
    gpu = create_upload_buffer(context.context.device, sizeof(gpu_input), &gpu_input);
    workgraph_create_multi_input(&context, &gpu_input, 1, 1, 32, &multi);
    dispatches[2].Mode = D3D12_DISPATCH_MODE_NODE_GPU_INPUT;
    dispatches[2].NodeGPUInput = ID3D12Resource_GetGPUVirtualAddress(gpu);
    dispatches[3].Mode = D3D12_DISPATCH_MODE_MULTI_NODE_GPU_INPUT;
    dispatches[3].MultiNodeGPUInput = multi.va;

    for (mode = 0; mode < ARRAY_SIZE(modes); mode++)
    {
        /* A/B/A must not leak membership from another program. */
        for (i = 0; i < 3; i++)
        {
            variant = i & 1;
            vkd3d_test_set_context("%s run %u", modes[mode], i);
            scratch = workgraph_create_backing_memory(&context, &reqs[variant]);
            output = workgraph_create_zeroed_output(&context, 4096);
            workgraph_record_dispatch(&context, context.context.list, &ident[variant], scratch,
                    reqs[variant].MinSizeInBytes, output, &dispatches[mode]);
            workgraph_read_output(&context, output, values, ARRAY_SIZE(values));
            if (scratch)
                ID3D12Resource_Release(scratch);
            ID3D12Resource_Release(output);
            for (j = 0; j < ARRAY_SIZE(values); j++)
                ok(values[j] == expected[variant][j], "Word %u expected %#x, got %#x.\n",
                        j, expected[variant][j], values[j]);
            trace("NodeOutputIsValid route=%s mode=%s run=%u mask=%#x guard=%#x\n",
                    engine ? "engine" : "system", modes[mode], i, values[0], values[15]);
        }
    }
    vkd3d_test_set_context(NULL);
    hr = ID3D12Device5_GetDeviceRemovedReason(context.device);
    ok(hr == S_OK, "Device removed, hr %#x.\n", (int)hr);
    ID3D12Resource_Release(multi.buffer);
    ID3D12Resource_Release(gpu);
    ID3D12Resource_Release(records);

done:
    for (i = 0; i < ARRAY_SIZE(pso); i++)
        if (pso[i])
            ID3D12StateObject_Release(pso[i]);
    destroy_workgraph_test_context(&context);
}

/* The records of multi_input_count are 256 bytes. Record i of a buffer has the value (i % 7) + 1 in its first
 * dword and the buffer's tail value in its last dword. */
#define WG_COUNT_RECORD_SIZE 256u

static ID3D12Resource *workgraph_create_count_records(struct test_context_workgraph *context,
        unsigned int count, unsigned int stride, uint32_t tail)
{
    ID3D12Resource *buffer;
    unsigned int i;
    uint8_t *data;
    size_t size;

    size = (size_t)count * stride;
    data = calloc(1, size);
    for (i = 0; i < count; i++)
    {
        uint32_t value = (i % 7) + 1;

        memcpy(data + (size_t)i * stride, &value, sizeof(value));
        memcpy(data + (size_t)i * stride + WG_COUNT_RECORD_SIZE - 4, &tail, sizeof(tail));
    }
    buffer = create_upload_buffer(context->context.device, size, data);
    free(data);
    return buffer;
}

struct workgraph_count_input
{
    unsigned int entry; /* 0: EntryA, 1: EntryB. */
    unsigned int first; /* First record of the buffer. */
    unsigned int count;
    bool repeat; /* Stride 0: record first is repeated count times. */
};

/* Adds the launch count and the sums of the inputs to expected[0..2] (EntryA) and expected[4..6] (EntryB). */
static void workgraph_count_expected(const struct workgraph_count_input *input, unsigned int times, uint32_t tail,
        uint32_t *expected)
{
    uint32_t *e = expected + 4 * input->entry;
    uint64_t value = 0;
    unsigned int i;

    if (input->repeat)
        value = (uint64_t)input->count * ((input->first % 7) + 1);
    else
    {
        for (i = 0; i < input->count; i++)
            value += ((input->first + i) % 7) + 1;
    }

    e[0] += input->count * times;
    e[1] += (uint32_t)(value * times);
    e[2] += input->count * tail * times;
}

void test_workgraph_multi_gpu_input_capacity(void)
{
    /* D3D12_DISPATCH_MODE_MULTI_NODE_GPU_INPUT must launch every record of every input (WorkGraphs.md,
     * D3D12_MULTI_NODE_GPU_INPUT). A compute-only graph declares no maximum number of input records
     * (SetMaximumInputRecords applies only to graphs with graphics nodes). The records are 256 bytes.
     * With WG_MULTI_INPUT_SMALL, the amdgpu-wddm engine has a staging range of 1024 records, an input of more than
     * 8 records is large, 4 large inputs per entry point are read in place, and the classify pass has 128 threads.
     * The cases cross each of these limits: one large input, more large inputs than direct slots, a merge slot that
     * fills the staging range exactly, two entry points that share the staging range, many inputs of one record
     * (many classify passes and copy batches), and input arrays with a stride of 0. */
#define WG_CAPACITY_BUFFER_RECORDS 4096u
#define WG_CAPACITY_MAX_INPUTS 1024u
    static const D3D12_NODE_ID entry_ids[] = { { u"EntryA", 0 }, { u"EntryB", 0 } };
    struct workgraph_capacity_group
    {
        unsigned int inputs;
        unsigned int records; /* Records of each input. */
        unsigned int entry; /* 0: EntryA, 1: EntryB, 2: EntryA and EntryB in turn. */
    };
    static const struct
    {
        const char *name;
        struct workgraph_capacity_group groups[2];
        bool padded; /* Use the buffer with a stride of 260 bytes. */
        bool repeat; /* Record stride 0: each input repeats its first record. */
        unsigned int array_repeat; /* If not 0: NumNodeInputs, with an input array stride of 0. */
    }
    tests[] =
    {
        { "one large input", { { 1, 3000, 0 } } },
        { "one large input, padded stride", { { 1, 3000, 0 } }, true },
        { "one large input, stride 0", { { 1, 3000, 0 } }, false, true },
        { "five large inputs", { { 5, 200, 0 } } },
        { "five large inputs per entry point", { { 5, 100, 0 }, { 5, 100, 1 } } },
        { "merge fills the staging range", { { 128, 8, 0 } } },
        { "large inputs and a full merge", { { 4, 300, 0 }, { 128, 8, 0 } } },
        { "two entry points share the staging range", { { 64, 8, 0 }, { 64, 8, 1 } } },
        { "many inputs of one record", { { 1000, 1, 2 } } },
        { "many inputs of one record, padded stride", { { 1000, 1, 2 } }, true },
        { "input array stride 0", { { 1, 3, 0 } }, false, false, 300 },
        { "input array stride 0, large input", { { 1, 3000, 0 } }, false, false, 4 },
    };
    D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS wg_reqs;
    struct workgraph_count_input *inputs;
    D3D12_NODE_GPU_INPUT *node_inputs;
    struct workgraph_multi_input multi;
    struct test_context_workgraph context;
    D3D12_DISPATCH_GRAPH_DESC dispatch_desc;
    ID3D12Resource *records[2], *buffer;
    uint32_t expected[8], values[8];
    unsigned int i, j, k, n, first;
    D3D12_PROGRAM_IDENTIFIER ident;
    unsigned int inputs_count;
    ID3D12Resource *scratch;
    ID3D12Resource *output;
    unsigned int stride;
    UINT entry_index[2];
    ID3D12StateObject *pso;
    HRESULT hr;

    if (!init_workgraph_test_context(&context))
        return;

    workgraph_set_multi_input_config(WG_MULTI_INPUT_SMALL);
    hr = try_create_workgraph_pso(&context, multi_input_count_dxil, NULL, &pso);
    workgraph_set_multi_input_config(NULL);
    ok(hr == S_OK, "Failed to create state object, hr #%x.\n", (int)hr);
    if (!pso)
    {
        destroy_workgraph_test_context(&context);
        return;
    }
    if (!workgraph_get_program(pso, &ident, &wg_reqs, entry_index, entry_ids, ARRAY_SIZE(entry_ids)))
        goto out_pso;

    records[0] = workgraph_create_count_records(&context, WG_CAPACITY_BUFFER_RECORDS, WG_COUNT_RECORD_SIZE, 1);
    records[1] = workgraph_create_count_records(&context, WG_CAPACITY_BUFFER_RECORDS, WG_COUNT_RECORD_SIZE + 4, 1);
    inputs = calloc(WG_CAPACITY_MAX_INPUTS, sizeof(*inputs));
    node_inputs = calloc(WG_CAPACITY_MAX_INPUTS, sizeof(*node_inputs));

    for (i = 0; i < ARRAY_SIZE(tests); i++)
    {
        if (!workgraph_case_enabled(tests[i].name))
            continue;
        vkd3d_test_set_context("%s", tests[i].name);

        /* The inputs take consecutive records of the buffer. */
        inputs_count = 0;
        first = 0;
        for (j = 0; j < ARRAY_SIZE(tests[i].groups); j++)
        {
            for (k = 0; k < tests[i].groups[j].inputs; k++)
            {
                inputs[inputs_count].entry = tests[i].groups[j].entry == 2 ? k & 1 : tests[i].groups[j].entry;
                inputs[inputs_count].first = first;
                inputs[inputs_count].count = tests[i].groups[j].records;
                inputs[inputs_count].repeat = tests[i].repeat;
                first += tests[i].groups[j].records;
                inputs_count++;
            }
        }
        ok(first <= WG_CAPACITY_BUFFER_RECORDS && inputs_count <= WG_CAPACITY_MAX_INPUTS, "Case too large.\n");

        buffer = records[tests[i].padded];
        stride = tests[i].padded ? WG_COUNT_RECORD_SIZE + 4 : WG_COUNT_RECORD_SIZE;
        memset(expected, 0, sizeof(expected));
        for (j = 0; j < inputs_count; j++)
        {
            node_inputs[j].EntrypointIndex = entry_index[inputs[j].entry];
            node_inputs[j].NumRecords = inputs[j].count;
            node_inputs[j].Records.StartAddress = ID3D12Resource_GetGPUVirtualAddress(buffer) +
                    (UINT64)inputs[j].first * stride;
            node_inputs[j].Records.StrideInBytes = inputs[j].repeat ? 0 : stride;
            workgraph_count_expected(&inputs[j], max(tests[i].array_repeat, 1u), 1, expected);
        }

        n = tests[i].array_repeat ? tests[i].array_repeat : inputs_count;
        workgraph_create_multi_input(&context, node_inputs, inputs_count, n, tests[i].array_repeat ? 0 : 32, &multi);

        scratch = workgraph_create_backing_memory(&context, &wg_reqs);
        output = create_default_buffer(context.context.device, 4 * 1024,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);

        memset(&dispatch_desc, 0, sizeof(dispatch_desc));
        dispatch_desc.Mode = D3D12_DISPATCH_MODE_MULTI_NODE_GPU_INPUT;
        dispatch_desc.MultiNodeGPUInput = multi.va;
        workgraph_record_dispatch(&context, context.context.list, &ident, scratch, wg_reqs.MinSizeInBytes,
                output, &dispatch_desc);
        workgraph_read_output(&context, output, values, ARRAY_SIZE(values));

        for (j = 0; j < ARRAY_SIZE(values); j++)
            ok(values[j] == expected[j], "Value %u: expected %u, got %u.\n", j, expected[j], values[j]);

        if (scratch)
            ID3D12Resource_Release(scratch);
        ID3D12Resource_Release(output);
        ID3D12Resource_Release(multi.buffer);
    }
    vkd3d_test_set_context(NULL);

    hr = ID3D12Device5_GetDeviceRemovedReason(context.device);
    ok(hr == S_OK, "Device removed, hr #%x.\n", (int)hr);

    free(inputs);
    free(node_inputs);
    ID3D12Resource_Release(records[0]);
    ID3D12Resource_Release(records[1]);
out_pso:
    ID3D12StateObject_Release(pso);
    destroy_workgraph_test_context(&context);
#undef WG_CAPACITY_BUFFER_RECORDS
#undef WG_CAPACITY_MAX_INPUTS
}

/* Adds value to a 64-bit count in two 32-bit words, as add_merged() in cs_workgraph_multi_gpu_input_prepare.comp. */
static void workgraph_math_add_merged(uint32_t *lo, uint32_t *hi, uint64_t value)
{
    uint32_t value_lo = (uint32_t)value, value_hi = (uint32_t)(value >> 32);
    uint32_t old = *lo;

    *lo = old + value_lo;
    value_hi += wg_math_add_carry(old, value_lo);
    *hi += value_hi;
}

/* The classify pass of n inputs of records records each, with threads invocations: invocation t takes the inputs
 * t, t + threads, ... and adds its sum once. Returns the 64-bit count of the two words. */
static uint64_t workgraph_math_classify(uint64_t n, uint32_t records, uint32_t threads)
{
    uint32_t lo = 0, hi = 0;
    uint64_t taken;
    uint32_t t;

    for (t = 0; t < threads; t++)
    {
        taken = n > t ? (n - t + threads - 1) / threads : 0;
        if (taken)
            workgraph_math_add_merged(&lo, &hi, taken * records);
    }
    return ((uint64_t)hi << 32) | lo;
}

void test_workgraph_multi_gpu_input_count_math(void)
{
    /* The count arithmetic of the GPU input passes (cs_workgraph_multi_gpu_input_math.h), checked on the CPU for
     * counts near 2^32 and their 64-bit sums. A dispatch of such counts would launch billions of threads. */
    static const struct
    {
        uint32_t count, divider, expected;
    }
    div_tests[] =
    {
        { 0, 5, 0 },
        { 1, 32, 1 },
        { 32, 32, 1 },
        { 33, 32, 2 },
        { 0xffffffffu, 1, 0xffffffffu },
        { 0xffffffffu, 2, 0x80000000u },
        { 0xffffffffu, 32, 0x08000000u },
        { 0xffffffe1u, 32, 0x07ffffffu + 1 },
        { 0xffffffffu, 0xffffffffu, 1 },
    };
    static const struct
    {
        uint32_t records, stride, large;
        bool expected;
    }
    large_tests[] =
    {
        { 2048, 256, 524288, false },
        { 2049, 256, 524288, true },
        { 0xffffffffu, 256, 524288, true },
        { 0xffffffffu, 0xfffffffcu, 524288, true },
        { 131072, 0, 524288, false }, /* An empty record counts as 4 bytes. */
        { 131073, 0, 524288, true },
        { 512, 4, 2048, false },
        { 513, 4, 2048, true },
    };
    static const struct
    {
        uint64_t merged;
        uint32_t stride;
        uint64_t room;
        uint64_t expected;
    }
    merge_tests[] =
    {
        { 1024, 256, 262144, 1024 },
        { 1025, 256, 262144, 1024 },
        { 100, 256, 25599, 99 },
        { 0x100000000ull, 0, 0, 0xffffffffu }, /* NumRecords is 32 bits. */
        { 0xffffffffull * 0xffffffffull, 0, 0, 0xffffffffu },
        { 0xffffffffu, 0, 0, 0xffffffffu },
        { 1ull << 40, 4, 32u * 1024 * 1024, 8u * 1024 * 1024 },
        { 0xffffffffu, 4, 0xffffffffull * 4, 0xffffffffu },
        { 5, 260, 0, 0 },
    };
    static const struct
    {
        uint32_t old, fit, num, expected;
    }
    reserve_tests[] =
    {
        { 0, 10, 3, 3 },
        { 9, 10, 3, 1 },
        { 10, 10, 3, 0 },
        { 11, 10, 1, 0 },
        { 0, 0xffffffffu, 0xffffffffu, 0xffffffffu },
        { 0xfffffff0u, 0xffffffffu, 0xffffffffu, 0xf },
        { 0xffffffffu, 0xffffffffu, 1, 0 },
    };
    static const struct
    {
        uint64_t inputs;
        uint32_t records, threads;
        uint64_t expected;
    }
    sum_tests[] =
    {
        { 2, 0x80000000u, 65536, 0x100000000ull },
        { 0xffffffffu, 1, 65536, 0xffffffffull },
        { 0xffffffffu, 1, 128, 0xffffffffull },
        { 0xffffffffu, 0xffffffffu, 65536, 0xffffffffull * 0xffffffffull },
        { 0x1000000u, 0x100u, 65536, 0x100000000ull },
        { 3, 0xffffffffu, 1, 0x2fffffffdull },
    };
    uint32_t lo, hi, cursor, count;
    unsigned int i;
    uint64_t sum;

    for (i = 0; i < ARRAY_SIZE(div_tests); i++)
    {
        vkd3d_test_set_context("Divide %u", i);
        ok(wg_math_div_round_up(div_tests[i].count, div_tests[i].divider) == div_tests[i].expected,
                "%u / %u: expected %u, got %u.\n", div_tests[i].count, div_tests[i].divider, div_tests[i].expected,
                wg_math_div_round_up(div_tests[i].count, div_tests[i].divider));
    }

    for (i = 0; i < ARRAY_SIZE(large_tests); i++)
    {
        vkd3d_test_set_context("Large %u", i);
        ok(wg_math_is_large(large_tests[i].records, large_tests[i].stride, large_tests[i].large)
                == large_tests[i].expected, "Unexpected result.\n");
    }

    for (i = 0; i < ARRAY_SIZE(merge_tests); i++)
    {
        vkd3d_test_set_context("Merge %u", i);
        ok(wg_math_merge_count(merge_tests[i].merged, merge_tests[i].stride, merge_tests[i].room)
                == merge_tests[i].expected, "Expected %"PRIu64", got %"PRIu64".\n", merge_tests[i].expected,
                wg_math_merge_count(merge_tests[i].merged, merge_tests[i].stride, merge_tests[i].room));
    }

    vkd3d_test_set_context("Room and offsets");
    ok(wg_math_room(262144, 0) == 262144, "Unexpected room.\n");
    ok(wg_math_room(262144, 262144) == 0, "Unexpected room.\n");
    ok(wg_math_room(262144, 262160) == 0, "Unexpected room.\n");
    ok(wg_math_next_offset(0, 0, 256) == 0, "Unexpected offset.\n");
    ok(wg_math_next_offset(0, 1, 4) == 16, "Unexpected offset.\n");
    ok(wg_math_next_offset(16, 3, 260) == 800, "Unexpected offset.\n");
    ok(wg_math_next_offset(0, 0xffffffffu, 0xfffffffcu) == ((0xffffffffull * 0xfffffffcull + 15) & ~15ull),
            "Unexpected offset.\n");

    for (i = 0; i < ARRAY_SIZE(reserve_tests); i++)
    {
        vkd3d_test_set_context("Reserve %u", i);
        ok(wg_math_reserve_count(reserve_tests[i].old, reserve_tests[i].fit, reserve_tests[i].num)
                == reserve_tests[i].expected, "Expected %u, got %u.\n", reserve_tests[i].expected,
                wg_math_reserve_count(reserve_tests[i].old, reserve_tests[i].fit, reserve_tests[i].num));
    }

    /* Many reservations, then reservations of 2^32 - 1 records: the cursor stops at the fit and does not wrap. */
    vkd3d_test_set_context("Cursor");
    cursor = 0;
    for (i = 0; i < 2000000; i++)
    {
        count = wg_math_reserve_count(cursor, 0xfffffff0u, i < 1000000 ? 3 : 0xffffffffu);
        cursor += count;
        if (cursor > 0xfffffff0u)
            break;
    }
    ok(cursor == 0xfffffff0u, "Expected cursor 0xfffffff0, got %#x.\n", cursor);

    for (i = 0; i < ARRAY_SIZE(sum_tests); i++)
    {
        vkd3d_test_set_context("Sum %u", i);
        sum = workgraph_math_classify(sum_tests[i].inputs, sum_tests[i].records, sum_tests[i].threads);
        ok(sum == sum_tests[i].expected, "Expected %"PRIu64", got %"PRIu64".\n", sum_tests[i].expected, sum);
    }

    /* Carries in the low word. */
    vkd3d_test_set_context("Carry");
    lo = 0xffffffffu;
    hi = 0;
    workgraph_math_add_merged(&lo, &hi, 1);
    ok(lo == 0 && hi == 1, "Expected 0x100000000, got %#x%08x.\n", hi, lo);
    workgraph_math_add_merged(&lo, &hi, 0x1ffffffffull);
    ok(lo == 0xffffffffu && hi == 2, "Expected 0x2ffffffff, got %#x%08x.\n", hi, lo);
    ok(wg_math_add_carry(0x80000000u, 0x80000000u) == 1, "Expected a carry.\n");
    ok(wg_math_add_carry(0x7fffffffu, 0x80000000u) == 0, "Expected no carry.\n");
    vkd3d_test_set_context(NULL);
}

void test_workgraph_multi_gpu_input_counts(void)
{
    /* Launch counts of D3D12_DISPATCH_MODE_MULTI_NODE_GPU_INPUT with empty records. empty_count64 counts its
     * launches in 64 bits. The inputs come from an input array with a stride of 32, or of 0 to repeat one input.
     * With WG_MULTI_INPUT_SMALL, the classify pass of the amdgpu-wddm engine has 128 threads, and an input of more
     * than 512 empty records is large. Each case launches at most 30000 threads; the arithmetic of counts near
     * 2^32 is checked by test_workgraph_multi_gpu_input_count_math. */
    static const D3D12_NODE_ID entry_ids[] = { { u"EmptyEntry", 0 } };
    static const struct
    {
        const char *name;
        UINT num_node_inputs;
        UINT64 input_stride;
        UINT num_records[2];
        uint64_t expected;
    }
    tests[] =
    {
        { "two inputs", 2, 32, { 1000, 2000 }, 3000 },
        { "4096 inputs of one record", 4096, 0, { 1 }, 4096 },
        { "65536 inputs of no record", 65536, 0, { 0 }, 0 },
        { "six large inputs", 6, 0, { 5000 }, 30000 },
        { "large and small inputs", 2, 32, { 5000, 3 }, 5003 },
    };
    D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS wg_reqs;
    struct test_context_workgraph context;
    D3D12_DISPATCH_GRAPH_DESC dispatch_desc;
    struct workgraph_multi_input multi;
    D3D12_NODE_GPU_INPUT node_inputs[2];
    D3D12_PROGRAM_IDENTIFIER ident;
    ID3D12Resource *scratch;
    ID3D12Resource *output;
    ID3D12StateObject *pso;
    uint32_t values[2];
    UINT entry_index;
    unsigned int i;
    uint64_t count;
    HRESULT hr;

    if (!init_workgraph_test_context(&context))
        return;

    workgraph_set_multi_input_config(WG_MULTI_INPUT_SMALL);
    hr = try_create_workgraph_pso(&context, empty_count64_dxil, NULL, &pso);
    workgraph_set_multi_input_config(NULL);
    ok(hr == S_OK, "Failed to create state object, hr #%x.\n", (int)hr);
    if (!pso)
    {
        destroy_workgraph_test_context(&context);
        return;
    }
    if (!workgraph_get_program(pso, &ident, &wg_reqs, &entry_index, entry_ids, ARRAY_SIZE(entry_ids)))
        goto out;

    for (i = 0; i < ARRAY_SIZE(tests); i++)
    {
        if (!workgraph_case_enabled(tests[i].name))
            continue;
        vkd3d_test_set_context("%s", tests[i].name);

        memset(node_inputs, 0, sizeof(node_inputs));
        node_inputs[0].EntrypointIndex = entry_index;
        node_inputs[0].NumRecords = tests[i].num_records[0];
        node_inputs[1].EntrypointIndex = entry_index;
        node_inputs[1].NumRecords = tests[i].num_records[1];
        workgraph_create_multi_input(&context, node_inputs, ARRAY_SIZE(node_inputs), tests[i].num_node_inputs,
                tests[i].input_stride, &multi);

        scratch = workgraph_create_backing_memory(&context, &wg_reqs);
        output = create_default_buffer(context.context.device, 4 * 1024,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);

        memset(&dispatch_desc, 0, sizeof(dispatch_desc));
        dispatch_desc.Mode = D3D12_DISPATCH_MODE_MULTI_NODE_GPU_INPUT;
        dispatch_desc.MultiNodeGPUInput = multi.va;
        workgraph_record_dispatch(&context, context.context.list, &ident, scratch, wg_reqs.MinSizeInBytes,
                output, &dispatch_desc);
        workgraph_read_output(&context, output, values, ARRAY_SIZE(values));

        count = values[0] | ((uint64_t)values[1] << 32);
        ok(count == tests[i].expected, "Expected %"PRIu64" launches, got %"PRIu64".\n", tests[i].expected, count);

        if (scratch)
            ID3D12Resource_Release(scratch);
        ID3D12Resource_Release(output);
        ID3D12Resource_Release(multi.buffer);
    }
    vkd3d_test_set_context(NULL);

    hr = ID3D12Device5_GetDeviceRemovedReason(context.device);
    ok(hr == S_OK, "Device removed, hr #%x.\n", (int)hr);

out:
    ID3D12StateObject_Release(pso);
    destroy_workgraph_test_context(&context);
}

/* amdgpu-wddm fork, lab flavour: GetPrivateData of a work graph state object with this GUID gives the
 * struct workgraph_lost_records of all its executions so far. The engine has the same GUID
 * (AMDGPU_WDDM_WG_STATUS_GUID in libs/vkd3d/workgraphs.c). */
static const GUID workgraph_status_guid =
        { 0x5c2e9a41, 0x7d3b, 0x4f0e, { 0x9a, 0x61, 0x2b, 0x8e, 0x4d, 0x17, 0xc3, 0x05 } };

struct workgraph_lost_records
{
    uint64_t events; /* DispatchGraph calls that lost records. */
    uint64_t records; /* Records that these calls did not launch. */
    uint64_t lower_bound; /* 1 if records is a lower bound (a count that is not valid was clamped). */
};

void test_workgraph_multi_gpu_input_lost_records(void)
{
    /* The merge slot of D3D12_DISPATCH_MODE_MULTI_NODE_GPU_INPUT has a fixed staging range in the backing memory.
     * Records that do not fit are not launched. The amdgpu-wddm engine must then report the loss: an ERR line,
     * and in the lab flavour the counts through GetPrivateData. With "staging=4096", 16 records of 256 bytes fit.
     * The cases launch at most 200 records. Native drivers launch all records, so only the sums are checked
     * there. */
    static const D3D12_NODE_ID entry_ids[] = { { u"EntryA", 0 }, { u"EntryB", 0 } };
    static const struct
    {
        const char *name;
        unsigned int inputs; /* Inputs of one record each, to EntryA. */
        uint64_t lost_events, lost_records;
    }
    tests[] =
    {
        { "16 records fit", 16, 0, 0 },
        { "100 records, 84 lost", 100, 1, 84 },
        { "200 records, 184 lost", 200, 2, 268 },
    };
    D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS wg_reqs;
    struct workgraph_count_input inputs[200];
    D3D12_NODE_GPU_INPUT node_inputs[200];
    struct workgraph_multi_input multi;
    struct test_context_workgraph context;
    D3D12_DISPATCH_GRAPH_DESC dispatch_desc;
    struct workgraph_lost_records lost;
    uint32_t expected[8], values[8];
    D3D12_PROGRAM_IDENTIFIER ident;
    ID3D12Resource *scratch;
    ID3D12Resource *records;
    ID3D12Resource *output;
    UINT entry_index[2];
    ID3D12StateObject *pso;
    unsigned int i, j;
    bool is_engine;
    UINT size;
    HRESULT hr;

    if (!init_workgraph_test_context(&context))
        return;
    is_engine = workgraph_is_vkd3d_proton(context.device);

    workgraph_set_multi_input_config("staging=4096");
    hr = try_create_workgraph_pso(&context, multi_input_count_dxil, NULL, &pso);
    workgraph_set_multi_input_config(NULL);
    ok(hr == S_OK, "Failed to create state object, hr #%x.\n", (int)hr);
    if (!pso)
    {
        destroy_workgraph_test_context(&context);
        return;
    }
    if (!workgraph_get_program(pso, &ident, &wg_reqs, entry_index, entry_ids, ARRAY_SIZE(entry_ids)))
        goto out_pso;

    records = workgraph_create_count_records(&context, ARRAY_SIZE(inputs), WG_COUNT_RECORD_SIZE, 1);
    for (i = 0; i < ARRAY_SIZE(inputs); i++)
    {
        inputs[i].entry = 0;
        inputs[i].first = i;
        inputs[i].count = 1;
        inputs[i].repeat = false;
        node_inputs[i].EntrypointIndex = entry_index[0];
        node_inputs[i].NumRecords = 1;
        node_inputs[i].Records.StartAddress = ID3D12Resource_GetGPUVirtualAddress(records) +
                (UINT64)i * WG_COUNT_RECORD_SIZE;
        node_inputs[i].Records.StrideInBytes = WG_COUNT_RECORD_SIZE;
    }

    for (i = 0; i < ARRAY_SIZE(tests); i++)
    {
        vkd3d_test_set_context("%s", tests[i].name);

        memset(expected, 0, sizeof(expected));
        for (j = 0; j < tests[i].inputs; j++)
            workgraph_count_expected(&inputs[j], 1, 1, expected);
        workgraph_create_multi_input(&context, node_inputs, tests[i].inputs, tests[i].inputs, 32, &multi);

        scratch = workgraph_create_backing_memory(&context, &wg_reqs);
        output = create_default_buffer(context.context.device, 4 * 1024,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);

        memset(&dispatch_desc, 0, sizeof(dispatch_desc));
        dispatch_desc.Mode = D3D12_DISPATCH_MODE_MULTI_NODE_GPU_INPUT;
        dispatch_desc.MultiNodeGPUInput = multi.va;
        workgraph_record_dispatch(&context, context.context.list, &ident, scratch, wg_reqs.MinSizeInBytes,
                output, &dispatch_desc);
        workgraph_read_output(&context, output, values, ARRAY_SIZE(values));

        memset(&lost, 0, sizeof(lost));
        size = sizeof(lost);
        hr = ID3D12StateObject_GetPrivateData(pso, &workgraph_status_guid, &size, &lost);
        if (is_engine)
        {
            /* The engine launches the records that fit, and reports the others. */
            ok(hr == S_OK && size == sizeof(lost), "The engine does not report lost records, hr #%x.\n", (int)hr);
            ok(lost.events == tests[i].lost_events, "Expected %"PRIu64" events with lost records, got %"PRIu64".\n",
                    tests[i].lost_events, lost.events);
            ok(lost.records == tests[i].lost_records, "Expected %"PRIu64" lost records, got %"PRIu64".\n",
                    tests[i].lost_records, lost.records);
            ok(values[0] + (uint32_t)(lost.records - (i ? tests[i - 1].lost_records : 0)) == expected[0],
                    "Expected %u launched and lost records, got %u launched.\n", expected[0], values[0]);
        }
        else
        {
            for (j = 0; j < ARRAY_SIZE(values); j++)
                ok(values[j] == expected[j], "Value %u: expected %u, got %u.\n", j, expected[j], values[j]);
        }

        if (scratch)
            ID3D12Resource_Release(scratch);
        ID3D12Resource_Release(output);
        ID3D12Resource_Release(multi.buffer);
    }
    vkd3d_test_set_context(NULL);

    hr = ID3D12Device5_GetDeviceRemovedReason(context.device);
    ok(hr == S_OK, "Device removed, hr #%x.\n", (int)hr);

    ID3D12Resource_Release(records);
out_pso:
    ID3D12StateObject_Release(pso);
    destroy_workgraph_test_context(&context);
}

void test_workgraph_multi_gpu_input_backing_size(void)
{
    /* WorkGraphs.md, Discovering backing memory size requirements: a backing memory larger than the minimum can
     * make a work graph execute more efficiently. The amdgpu-wddm engine uses the backing memory above
     * MinSizeInBytes as more staging range for the merge slot of D3D12_DISPATCH_MODE_MULTI_NODE_GPU_INPUT, up to
     * MaxSizeInBytes. With "staging=4096,staging_max=131072", 16 records of 256 bytes fit with MinSizeInBytes,
     * 16 + 256 with one more SizeGranularityInBytes (64 KiB), and 512 with MaxSizeInBytes. Each case gives 600
     * inputs of one record; the engine reports the records that do not fit. Native drivers launch all records,
     * so only the sums are checked there. */
    static const D3D12_NODE_ID entry_ids[] = { { u"EntryA", 0 }, { u"EntryB", 0 } };
    static const struct
    {
        const char *name;
        unsigned int granules; /* Backing memory: MinSizeInBytes + granules * SizeGranularityInBytes, ~0u: Max. */
        uint64_t lost_events, lost_records; /* Cumulative. */
    }
    tests[] =
    {
        { "minimum, 584 lost", 0, 1, 584 },
        { "minimum + 1 granule, 328 lost", 1, 2, 912 },
        { "maximum, 88 lost", ~0u, 3, 1000 },
    };
    D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS wg_reqs;
    struct workgraph_count_input inputs[600];
    D3D12_NODE_GPU_INPUT node_inputs[600];
    struct workgraph_multi_input multi;
    struct test_context_workgraph context;
    D3D12_DISPATCH_GRAPH_DESC dispatch_desc;
    struct workgraph_lost_records lost;
    uint32_t expected[8], values[8];
    D3D12_PROGRAM_IDENTIFIER ident;
    UINT64 size, max_size;
    ID3D12Resource *scratch;
    ID3D12Resource *records;
    ID3D12Resource *output;
    UINT entry_index[2];
    ID3D12StateObject *pso;
    unsigned int i, j;
    bool is_engine;
    UINT data_size;
    HRESULT hr;

    if (!init_workgraph_test_context(&context))
        return;
    is_engine = workgraph_is_vkd3d_proton(context.device);

    workgraph_set_multi_input_config("staging=4096,staging_max=131072");
    hr = try_create_workgraph_pso(&context, multi_input_count_dxil, NULL, &pso);
    workgraph_set_multi_input_config(NULL);
    ok(hr == S_OK, "Failed to create state object, hr #%x.\n", (int)hr);
    if (!pso)
    {
        destroy_workgraph_test_context(&context);
        return;
    }
    if (!workgraph_get_program(pso, &ident, &wg_reqs, entry_index, entry_ids, ARRAY_SIZE(entry_ids)))
        goto out_pso;

    ok(wg_reqs.MaxSizeInBytes >= wg_reqs.MinSizeInBytes, "Max size %"PRIu64" is less than min size %"PRIu64".\n",
            (uint64_t)wg_reqs.MaxSizeInBytes, (uint64_t)wg_reqs.MinSizeInBytes);
    if (is_engine)
    {
        /* The staging range grows by staging_max - staging from Min to Max. */
        ok(wg_reqs.MaxSizeInBytes - wg_reqs.MinSizeInBytes >= 131072 - 4096,
                "Max size %"PRIu64" leaves no room for more staging above min size %"PRIu64".\n",
                (uint64_t)wg_reqs.MaxSizeInBytes, (uint64_t)wg_reqs.MinSizeInBytes);
    }
    /* Native drivers can report a very large maximum. The sums do not depend on the size there. */
    max_size = wg_reqs.MaxSizeInBytes;
    if (!is_engine && max_size > wg_reqs.MinSizeInBytes + 4 * (UINT64)wg_reqs.SizeGranularityInBytes)
        max_size = wg_reqs.MinSizeInBytes + 4 * (UINT64)wg_reqs.SizeGranularityInBytes;

    records = workgraph_create_count_records(&context, ARRAY_SIZE(inputs), WG_COUNT_RECORD_SIZE, 1);
    for (i = 0; i < ARRAY_SIZE(inputs); i++)
    {
        inputs[i].entry = 0;
        inputs[i].first = i;
        inputs[i].count = 1;
        inputs[i].repeat = false;
        node_inputs[i].EntrypointIndex = entry_index[0];
        node_inputs[i].NumRecords = 1;
        node_inputs[i].Records.StartAddress = ID3D12Resource_GetGPUVirtualAddress(records) +
                (UINT64)i * WG_COUNT_RECORD_SIZE;
        node_inputs[i].Records.StrideInBytes = WG_COUNT_RECORD_SIZE;
    }

    memset(expected, 0, sizeof(expected));
    for (i = 0; i < ARRAY_SIZE(inputs); i++)
        workgraph_count_expected(&inputs[i], 1, 1, expected);
    workgraph_create_multi_input(&context, node_inputs, ARRAY_SIZE(node_inputs), ARRAY_SIZE(node_inputs), 32, &multi);

    for (i = 0; i < ARRAY_SIZE(tests); i++)
    {
        vkd3d_test_set_context("%s", tests[i].name);

        if (tests[i].granules == ~0u)
            size = max_size;
        else
            size = wg_reqs.MinSizeInBytes + tests[i].granules * (UINT64)wg_reqs.SizeGranularityInBytes;
        if (size > max_size)
            size = max_size;

        scratch = NULL;
        if (size)
            scratch = create_default_buffer(context.context.device, size,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
        output = create_default_buffer(context.context.device, 4 * 1024,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);

        memset(&dispatch_desc, 0, sizeof(dispatch_desc));
        dispatch_desc.Mode = D3D12_DISPATCH_MODE_MULTI_NODE_GPU_INPUT;
        dispatch_desc.MultiNodeGPUInput = multi.va;
        workgraph_record_dispatch(&context, context.context.list, &ident, scratch, size, output, &dispatch_desc);
        workgraph_read_output(&context, output, values, ARRAY_SIZE(values));

        memset(&lost, 0, sizeof(lost));
        data_size = sizeof(lost);
        hr = ID3D12StateObject_GetPrivateData(pso, &workgraph_status_guid, &data_size, &lost);
        if (is_engine)
        {
            /* The engine launches the records that fit, and reports the others. */
            ok(hr == S_OK && data_size == sizeof(lost), "The engine does not report lost records, hr #%x.\n", (int)hr);
            ok(lost.events == tests[i].lost_events, "Expected %"PRIu64" events with lost records, got %"PRIu64".\n",
                    tests[i].lost_events, lost.events);
            ok(lost.records == tests[i].lost_records, "Expected %"PRIu64" lost records, got %"PRIu64".\n",
                    tests[i].lost_records, lost.records);
            ok(values[0] + (uint32_t)(lost.records - (i ? tests[i - 1].lost_records : 0)) == expected[0],
                    "Expected %u launched and lost records, got %u launched.\n", expected[0], values[0]);
        }
        else
        {
            for (j = 0; j < ARRAY_SIZE(values); j++)
                ok(values[j] == expected[j], "Value %u: expected %u, got %u.\n", j, expected[j], values[j]);
        }

        if (scratch)
            ID3D12Resource_Release(scratch);
        ID3D12Resource_Release(output);
    }
    vkd3d_test_set_context(NULL);

    hr = ID3D12Device5_GetDeviceRemovedReason(context.device);
    ok(hr == S_OK, "Device removed, hr #%x.\n", (int)hr);

    ID3D12Resource_Release(multi.buffer);
    ID3D12Resource_Release(records);
out_pso:
    ID3D12StateObject_Release(pso);
    destroy_workgraph_test_context(&context);
}

void test_workgraph_multi_gpu_input_two_queues(void)
{
    /* Two queues execute the same work graph at the same time, each with its own backing memory, inputs and
     * output (WorkGraphs.md: a work graph can run on several queues in parallel when each execution has its own
     * backing memory). The graph has only leaf entry points. Each execution has one large input and 16 small
     * inputs to EntryA; the records of the two executions have different tail values, so that records that one
     * execution takes from the other change the sums. With WG_MULTI_INPUT_SMALL, the small inputs of the
     * amdgpu-wddm engine are merged into the staging range and the large input is read in place. */
    static const D3D12_NODE_ID entry_ids[] = { { u"EntryA", 0 }, { u"EntryB", 0 } };
    static const uint32_t tails[2] = { 1, 3 };
    D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS wg_reqs;
    ID3D12CommandAllocator *allocators[2];
    ID3D12GraphicsCommandList *lists[2];
    struct test_context_workgraph context;
    struct workgraph_count_input inputs[17];
    D3D12_DISPATCH_GRAPH_DESC dispatch_desc;
    struct workgraph_multi_input multi[2];
    D3D12_NODE_GPU_INPUT node_inputs[17];
    ID3D12Resource *scratch[2], *output[2];
    ID3D12CommandQueue *queues[2];
    uint32_t expected[8], values[8];
    D3D12_PROGRAM_IDENTIFIER ident;
    ID3D12Resource *records[2];
    unsigned int i, j, k, iter;
    ID3D12StateObject *pso;
    UINT entry_index[2];
    HRESULT hr;

    if (!init_workgraph_test_context(&context))
        return;

    workgraph_set_multi_input_config(WG_MULTI_INPUT_SMALL);
    hr = try_create_workgraph_pso(&context, multi_input_count_dxil, NULL, &pso);
    workgraph_set_multi_input_config(NULL);
    ok(hr == S_OK, "Failed to create state object, hr #%x.\n", (int)hr);
    if (!pso)
    {
        destroy_workgraph_test_context(&context);
        return;
    }
    if (!workgraph_get_program(pso, &ident, &wg_reqs, entry_index, entry_ids, ARRAY_SIZE(entry_ids)))
        goto out_pso;

    /* One input of 3000 records, then 16 inputs of 8 records. */
    inputs[0].entry = 0;
    inputs[0].first = 0;
    inputs[0].count = 3000;
    inputs[0].repeat = false;
    for (i = 1; i < ARRAY_SIZE(inputs); i++)
    {
        inputs[i].entry = 0;
        inputs[i].first = 3000 + (i - 1) * 8;
        inputs[i].count = 8;
        inputs[i].repeat = false;
    }

    for (i = 0; i < 2; i++)
    {
        queues[i] = create_command_queue(context.context.device, D3D12_COMMAND_LIST_TYPE_COMPUTE,
                D3D12_COMMAND_QUEUE_PRIORITY_NORMAL);
        hr = ID3D12Device_CreateCommandAllocator(context.context.device, D3D12_COMMAND_LIST_TYPE_COMPUTE,
                &IID_ID3D12CommandAllocator, (void **)&allocators[i]);
        ok(hr == S_OK, "Failed to create command allocator, hr #%x.\n", (int)hr);
        hr = ID3D12Device_CreateCommandList(context.context.device, 0, D3D12_COMMAND_LIST_TYPE_COMPUTE,
                allocators[i], NULL, &IID_ID3D12GraphicsCommandList, (void **)&lists[i]);
        ok(hr == S_OK, "Failed to create command list, hr #%x.\n", (int)hr);

        records[i] = workgraph_create_count_records(&context, 3128, WG_COUNT_RECORD_SIZE, tails[i]);
        for (j = 0; j < ARRAY_SIZE(inputs); j++)
        {
            node_inputs[j].EntrypointIndex = entry_index[inputs[j].entry];
            node_inputs[j].NumRecords = inputs[j].count;
            node_inputs[j].Records.StartAddress = ID3D12Resource_GetGPUVirtualAddress(records[i]) +
                    (UINT64)inputs[j].first * WG_COUNT_RECORD_SIZE;
            node_inputs[j].Records.StrideInBytes = WG_COUNT_RECORD_SIZE;
        }
        workgraph_create_multi_input(&context, node_inputs, ARRAY_SIZE(inputs), ARRAY_SIZE(inputs), 32, &multi[i]);
        scratch[i] = workgraph_create_backing_memory(&context, &wg_reqs);
    }

    for (iter = 0; iter < 4; iter++)
    {
        vkd3d_test_set_context("Iteration %u", iter);

        for (i = 0; i < 2; i++)
        {
            output[i] = create_default_buffer(context.context.device, 4 * 1024,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
            memset(&dispatch_desc, 0, sizeof(dispatch_desc));
            dispatch_desc.Mode = D3D12_DISPATCH_MODE_MULTI_NODE_GPU_INPUT;
            dispatch_desc.MultiNodeGPUInput = multi[i].va;
            workgraph_record_dispatch(&context, lists[i], &ident, scratch[i], wg_reqs.MinSizeInBytes,
                    output[i], &dispatch_desc);
            hr = ID3D12GraphicsCommandList_Close(lists[i]);
            ok(hr == S_OK, "Failed to close command list, hr #%x.\n", (int)hr);
        }

        /* Both executions are submitted before either is waited for. */
        for (i = 0; i < 2; i++)
            exec_command_list(queues[i], lists[i]);
        for (i = 0; i < 2; i++)
            wait_queue_idle(context.context.device, queues[i]);

        for (i = 0; i < 2; i++)
        {
            memset(expected, 0, sizeof(expected));
            for (j = 0; j < ARRAY_SIZE(inputs); j++)
                workgraph_count_expected(&inputs[j], 1, tails[i], expected);

            workgraph_read_output(&context, output[i], values, ARRAY_SIZE(values));
            for (k = 0; k < ARRAY_SIZE(values); k++)
                ok(values[k] == expected[k], "Queue %u, value %u: expected %u, got %u.\n", i, k, expected[k], values[k]);

            ID3D12Resource_Release(output[i]);
            reset_command_list(lists[i], allocators[i]);
        }
    }
    vkd3d_test_set_context(NULL);

    hr = ID3D12Device5_GetDeviceRemovedReason(context.device);
    ok(hr == S_OK, "Device removed, hr #%x.\n", (int)hr);

    for (i = 0; i < 2; i++)
    {
        if (scratch[i])
            ID3D12Resource_Release(scratch[i]);
        ID3D12Resource_Release(multi[i].buffer);
        ID3D12Resource_Release(records[i]);
        ID3D12GraphicsCommandList_Release(lists[i]);
        ID3D12CommandAllocator_Release(allocators[i]);
        ID3D12CommandQueue_Release(queues[i]);
    }
out_pso:
    ID3D12StateObject_Release(pso);
    destroy_workgraph_test_context(&context);
}

/* Fills count records of WG_COUNT_RECORD_SIZE bytes in CPU memory: record i has the value (i % 7) + 1 in its first
 * dword and tail in its last dword, as workgraph_create_count_records() does in GPU memory. */
static uint8_t *workgraph_create_cpu_count_records(unsigned int count, uint32_t tail)
{
    uint8_t *data;
    unsigned int i;

    data = calloc(count, WG_COUNT_RECORD_SIZE);
    for (i = 0; i < count; i++)
    {
        uint32_t value = (i % 7) + 1;

        memcpy(data + (size_t)i * WG_COUNT_RECORD_SIZE, &value, sizeof(value));
        memcpy(data + (size_t)i * WG_COUNT_RECORD_SIZE + WG_COUNT_RECORD_SIZE - 4, &tail, sizeof(tail));
    }
    return data;
}

void test_workgraph_two_queues_levels(void)
{
    /* Two queues execute the same work graph at the same time, each with its own backing memory, inputs and
     * output (WorkGraphs.md: each set of backing memory is an independent state of work graph execution, and
     * command lists on parallel queues can use the same work graph with different backing memory). The graph has
     * two levels: each entry point sends its record to a node of the second level, which counts it. So the records
     * of the second level are in the payload memory of the execution. The records of the two executions have
     * different tail values, so that records that one execution takes from the other change the sums. */
    static const D3D12_NODE_ID entry_ids[] = { { u"EntryA", 0 }, { u"EntryB", 0 } };
    static const struct workgraph_count_input inputs[2] = { { 0, 0, 1500 }, { 1, 1500, 700 } };
    static const uint32_t tails[2] = { 1, 3 };
    D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS wg_reqs;
    ID3D12CommandAllocator *allocators[2];
    ID3D12GraphicsCommandList *lists[2];
    struct test_context_workgraph context;
    D3D12_DISPATCH_GRAPH_DESC dispatch_desc;
    D3D12_NODE_CPU_INPUT cpu_inputs[2][2];
    ID3D12Resource *scratch[2], *output[2];
    ID3D12CommandQueue *queues[2];
    uint32_t expected[8], values[8];
    D3D12_PROGRAM_IDENTIFIER ident;
    unsigned int i, j, k, iter;
    uint8_t *records[2];
    ID3D12StateObject *pso;
    UINT entry_index[2];
    HRESULT hr;

    if (!init_workgraph_test_context(&context))
        return;

    hr = try_create_workgraph_pso(&context, level_count_dxil, NULL, &pso);
    ok(hr == S_OK, "Failed to create state object, hr #%x.\n", (int)hr);
    if (!pso)
    {
        destroy_workgraph_test_context(&context);
        return;
    }
    if (!workgraph_get_program(pso, &ident, &wg_reqs, entry_index, entry_ids, ARRAY_SIZE(entry_ids)))
        goto out_pso;

    for (i = 0; i < 2; i++)
    {
        queues[i] = create_command_queue(context.context.device, D3D12_COMMAND_LIST_TYPE_COMPUTE,
                D3D12_COMMAND_QUEUE_PRIORITY_NORMAL);
        hr = ID3D12Device_CreateCommandAllocator(context.context.device, D3D12_COMMAND_LIST_TYPE_COMPUTE,
                &IID_ID3D12CommandAllocator, (void **)&allocators[i]);
        ok(hr == S_OK, "Failed to create command allocator, hr #%x.\n", (int)hr);
        hr = ID3D12Device_CreateCommandList(context.context.device, 0, D3D12_COMMAND_LIST_TYPE_COMPUTE,
                allocators[i], NULL, &IID_ID3D12GraphicsCommandList, (void **)&lists[i]);
        ok(hr == S_OK, "Failed to create command list, hr #%x.\n", (int)hr);

        records[i] = workgraph_create_cpu_count_records(2200, tails[i]);
        for (j = 0; j < ARRAY_SIZE(inputs); j++)
        {
            cpu_inputs[i][j].EntrypointIndex = entry_index[inputs[j].entry];
            cpu_inputs[i][j].NumRecords = inputs[j].count;
            cpu_inputs[i][j].pRecords = records[i] + (size_t)inputs[j].first * WG_COUNT_RECORD_SIZE;
            cpu_inputs[i][j].RecordStrideInBytes = WG_COUNT_RECORD_SIZE;
        }
        scratch[i] = workgraph_create_backing_memory(&context, &wg_reqs);
    }

    for (iter = 0; iter < 4; iter++)
    {
        vkd3d_test_set_context("Iteration %u", iter);

        for (i = 0; i < 2; i++)
        {
            output[i] = create_default_buffer(context.context.device, 4 * 1024,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
            memset(&dispatch_desc, 0, sizeof(dispatch_desc));
            dispatch_desc.Mode = D3D12_DISPATCH_MODE_MULTI_NODE_CPU_INPUT;
            dispatch_desc.MultiNodeCPUInput.NumNodeInputs = ARRAY_SIZE(inputs);
            dispatch_desc.MultiNodeCPUInput.pNodeInputs = cpu_inputs[i];
            dispatch_desc.MultiNodeCPUInput.NodeInputStrideInBytes = sizeof(cpu_inputs[i][0]);
            workgraph_record_dispatch(&context, lists[i], &ident, scratch[i], wg_reqs.MinSizeInBytes,
                    output[i], &dispatch_desc);
            hr = ID3D12GraphicsCommandList_Close(lists[i]);
            ok(hr == S_OK, "Failed to close command list, hr #%x.\n", (int)hr);
        }

        /* Both executions are submitted before either is waited for. */
        for (i = 0; i < 2; i++)
            exec_command_list(queues[i], lists[i]);
        for (i = 0; i < 2; i++)
            wait_queue_idle(context.context.device, queues[i]);

        for (i = 0; i < 2; i++)
        {
            memset(expected, 0, sizeof(expected));
            for (j = 0; j < ARRAY_SIZE(inputs); j++)
                workgraph_count_expected(&inputs[j], 1, tails[i], expected);

            workgraph_read_output(&context, output[i], values, ARRAY_SIZE(values));
            for (k = 0; k < ARRAY_SIZE(values); k++)
                ok(values[k] == expected[k], "Queue %u, value %u: expected %u, got %u.\n", i, k, expected[k], values[k]);

            ID3D12Resource_Release(output[i]);
            reset_command_list(lists[i], allocators[i]);
        }
    }
    vkd3d_test_set_context(NULL);

    hr = ID3D12Device5_GetDeviceRemovedReason(context.device);
    ok(hr == S_OK, "Device removed, hr #%x.\n", (int)hr);

    for (i = 0; i < 2; i++)
    {
        if (scratch[i])
            ID3D12Resource_Release(scratch[i]);
        free(records[i]);
        ID3D12GraphicsCommandList_Release(lists[i]);
        ID3D12CommandAllocator_Release(allocators[i]);
        ID3D12CommandQueue_Release(queues[i]);
    }
out_pso:
    ID3D12StateObject_Release(pso);
    destroy_workgraph_test_context(&context);
}

/* The lab flavour of the amdgpu-wddm engine gives the canary ranges of a work graph (AMDGPU_WDDM_WG_LIMITS=canary=1)
 * through GetPrivateData with this GUID (amdgpu_wddm_wg_canary_guid in libs/vkd3d/workgraphs.c). */
static const GUID workgraph_canary_guid =
        { 0x5c2e9a41, 0x7d3b, 0x4f0e, { 0x9a, 0x61, 0x2b, 0x8e, 0x4d, 0x17, 0xc3, 0x06 } };

struct workgraph_canaries
{
    uint32_t count;
    uint32_t pattern;
    struct
    {
        uint64_t offset;
        uint64_t size;
    } ranges[3], sinks[2]; /* sinks[i] is followed by ranges[i]. */
};

#define WG_CANARY_SIZE 4096u

/* True if [offset, offset + size) is a nonempty range of 4-byte words inside a backing memory of backing_size bytes.
 * offset + size is not computed, so that the check cannot wrap. */
static bool workgraph_range_is_inside(uint64_t offset, uint64_t size, uint64_t backing_size)
{
    return size && !(offset & 3) && !(size & 3) && offset <= backing_size && size <= backing_size - offset;
}

/* Checks the answer of the engine to the canary GetPrivateData call: the call succeeded with the full structure,
 * there are 3 canary ranges of WG_CANARY_SIZE bytes and 2 sinks, all nonempty, aligned, inside the backing memory
 * and without overlap, and the canary range of each sink follows it directly. A case that writes into the sinks runs
 * only if this is true. */
static bool workgraph_canaries_are_valid(HRESULT hr, UINT size, const struct workgraph_canaries *canaries,
        uint64_t backing_size)
{
    uint64_t offsets[5], sizes[5];
    unsigned int i, j;

    if (hr != S_OK || size != sizeof(*canaries) || canaries->count != 3)
        return false;
    for (i = 0; i < 3; i++)
    {
        offsets[i] = canaries->ranges[i].offset;
        sizes[i] = canaries->ranges[i].size;
        if (sizes[i] != WG_CANARY_SIZE)
            return false;
    }
    for (i = 0; i < 2; i++)
    {
        offsets[3 + i] = canaries->sinks[i].offset;
        sizes[3 + i] = canaries->sinks[i].size;
    }
    for (i = 0; i < 5; i++)
    {
        if (!workgraph_range_is_inside(offsets[i], sizes[i], backing_size))
            return false;
    }
    /* All ranges are inside the backing memory, so the sums below cannot wrap. */
    for (i = 0; i < 5; i++)
    {
        for (j = i + 1; j < 5; j++)
        {
            if (offsets[i] < offsets[j] + sizes[j] && offsets[j] < offsets[i] + sizes[i])
                return false;
        }
    }
    for (i = 0; i < 2; i++)
    {
        if (canaries->sinks[i].offset + canaries->sinks[i].size != canaries->ranges[i].offset)
            return false;
    }
    return true;
}

/* Reads size bytes at offset of a buffer in the COMMON state. */
static void workgraph_read_buffer_range(struct test_context_workgraph *context, ID3D12Resource *buffer,
        UINT64 offset, UINT64 size, uint32_t *data)
{
    ID3D12Resource *readback;
    D3D12_RANGE range;
    void *ptr;
    HRESULT hr;

    readback = create_readback_buffer(context->context.device, size);
    ID3D12GraphicsCommandList_CopyBufferRegion(context->context.list, readback, 0, buffer, offset, size);
    hr = ID3D12GraphicsCommandList_Close(context->context.list);
    ok(SUCCEEDED(hr), "Failed to close command list, hr #%x.\n", (int)hr);
    exec_command_list(context->context.queue, context->context.list);
    wait_queue_idle(context->context.device, context->context.queue);
    reset_command_list(context->context.list, context->context.allocator);

    range.Begin = 0;
    range.End = size;
    hr = ID3D12Resource_Map(readback, 0, &range, &ptr);
    ok(SUCCEEDED(hr), "Failed to map readback buffer, hr #%x.\n", (int)hr);
    if (SUCCEEDED(hr))
    {
        memcpy(data, ptr, size);
        range.End = 0;
        ID3D12Resource_Unmap(readback, 0, &range);
    }
    else
    {
        memset(data, 0, size);
    }
    ID3D12Resource_Release(readback);
}

/* The number of words of size bytes at offset of a buffer that are not pattern. */
static unsigned int workgraph_count_damaged_words(struct test_context_workgraph *context, ID3D12Resource *buffer,
        UINT64 offset, UINT64 size, uint32_t pattern)
{
    unsigned int i, damaged = 0;
    uint32_t *data;

    data = malloc(size);
    workgraph_read_buffer_range(context, buffer, offset, size, data);
    for (i = 0; i < size / sizeof(uint32_t); i++)
        damaged += data[i] != pattern;
    free(data);
    return damaged;
}

/* The lab flavour of the amdgpu-wddm engine reads AMDGPU_WDDM_WG_LIMITS when it creates a work graph: a small
 * payload ring and a small limit of packed offset entries let a test fill the payload memory of a level with a
 * few thousand records. Other engines ignore the variable. */
static void workgraph_set_limits(const char *value)
{
#ifdef _WIN32
    SetEnvironmentVariableA("AMDGPU_WDDM_WG_LIMITS", value);
#else
    if (value)
        setenv("AMDGPU_WDDM_WG_LIMITS", value, 1);
    else
        unsetenv("AMDGPU_WDDM_WG_LIMITS");
#endif
}

/* A case in which the engine writes node outputs into the payload sinks runs only in a runner with a time bound,
 * which sets VKD3D_TEST_WORKGRAPH_BOUNDED=1 (lab-kit wg-run.ps1, run-one-host.sh, run-tests-host.sh), and only when
 * the engine gives the canary ranges before the dispatch. */
static bool workgraph_is_bounded_runner(void)
{
    const char *env = getenv("VKD3D_TEST_WORKGRAPH_BOUNDED");

    return env && !strcmp(env, "1");
}

/* Gets the canary ranges of a state object with backing_size bytes of backing memory, before its dispatch. Returns
 * false, with no ranges, when a case that writes into the payload sinks must not run. */
static bool workgraph_get_sink_canaries(ID3D12StateObject *pso, struct workgraph_canaries *canaries,
        uint64_t backing_size)
{
    UINT size = sizeof(*canaries);
    HRESULT hr;

    memset(canaries, 0, sizeof(*canaries));
    hr = ID3D12StateObject_GetPrivateData(pso, &workgraph_canary_guid, &size, canaries);
    if (workgraph_canaries_are_valid(hr, size, canaries, backing_size))
        return true;
    ok(false, "No valid canary ranges, hr #%x, size %u, count %u.\n", (int)hr, size, canaries->count);
    memset(canaries, 0, sizeof(*canaries));
    skip("The case that writes into the sinks does not run.\n");
    return false;
}

/* Checks that the canary ranges in the backing memory were not written. */
static void workgraph_check_canaries(struct test_context_workgraph *context, ID3D12Resource *scratch,
        const struct workgraph_canaries *canaries)
{
    unsigned int damaged, w;

    for (w = 0; w < canaries->count && w < ARRAY_SIZE(canaries->ranges); w++)
    {
        damaged = workgraph_count_damaged_words(context, scratch, canaries->ranges[w].offset,
                canaries->ranges[w].size, canaries->pattern);
        ok(!damaged, "Canary range %u at %#"PRIx64": %u words were written.\n",
                w, canaries->ranges[w].offset, damaged);
    }
}

void test_workgraph_level_output_limits(void)
{
    /* The node outputs of a level go to the payload memory of the execution. The amdgpu-wddm engine has a payload
     * ring of fixed size per level, so outputs can be more than it holds. They must then not be written past the
     * ring: the engine launches the records that fit, and reports the others. EntryA sends each of its 1536 records
     * as one 128-byte record to ChildA, which counts it. With "ring=65536", 512 records fit. With "packed=8", 8
     * allocations fit; a thread launch node allocates once per wave, so 8 x 32 or 8 x 64 records fit. Native drivers
     * launch all records, so only the sums are checked there. On the engine the two cases with limits write into the
     * payload sinks, so they run only in a bounded runner and with the canary ranges (workgraph_is_bounded_runner). */
    static const D3D12_NODE_ID entry_ids[] = { { u"EntryA", 0 }, { u"EntryB", 0 } };
    static const struct workgraph_count_input input = { 0, 0, 1536 };
    static const struct
    {
        const char *limits;
        unsigned int fit; /* 0: 8 allocations of one wave each. */
    }
    tests[] =
    {
        { NULL, 1536 },
        { "ring=65536,canary=1", 512 },
        { "packed=8,canary=1", 0 },
    };
    D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS wg_reqs;
    struct test_context_workgraph context;
    D3D12_DISPATCH_GRAPH_DESC dispatch_desc;
    struct workgraph_canaries canaries;
    struct workgraph_lost_records lost;
    uint32_t expected[8], values[8];
    D3D12_PROGRAM_IDENTIFIER ident;
    ID3D12Resource *scratch;
    ID3D12Resource *output;
    ID3D12StateObject *pso;
    UINT entry_index[2];
    uint8_t *records;
    unsigned int i, j;
    bool is_engine;
    UINT size;
    HRESULT hr;

    if (!init_workgraph_test_context(&context))
        return;
    is_engine = workgraph_is_vkd3d_proton(context.device);
    records = workgraph_create_cpu_count_records(input.count, 1);

    memset(expected, 0, sizeof(expected));
    workgraph_count_expected(&input, 1, 1, expected);

    for (i = 0; i < ARRAY_SIZE(tests); i++)
    {
        vkd3d_test_set_context("%s", tests[i].limits ? tests[i].limits : "default");
        if (is_engine && tests[i].limits && !workgraph_is_bounded_runner())
        {
            skip("Set VKD3D_TEST_WORKGRAPH_BOUNDED=1 in a runner with a time bound to run this case.\n");
            continue;
        }

        workgraph_set_limits(tests[i].limits);
        hr = try_create_workgraph_pso(&context, level_count_dxil, NULL, &pso);
        workgraph_set_limits(NULL);
        ok(hr == S_OK, "Failed to create state object, hr #%x.\n", (int)hr);
        if (!pso)
            continue;
        if (!workgraph_get_program(pso, &ident, &wg_reqs, entry_index, entry_ids, ARRAY_SIZE(entry_ids)))
        {
            ID3D12StateObject_Release(pso);
            continue;
        }
        memset(&canaries, 0, sizeof(canaries));
        if (is_engine && tests[i].limits && !workgraph_get_sink_canaries(pso, &canaries, wg_reqs.MinSizeInBytes))
        {
            ID3D12StateObject_Release(pso);
            continue;
        }

        scratch = workgraph_create_backing_memory(&context, &wg_reqs);
        output = create_default_buffer(context.context.device, 4 * 1024,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);

        memset(&dispatch_desc, 0, sizeof(dispatch_desc));
        dispatch_desc.Mode = D3D12_DISPATCH_MODE_NODE_CPU_INPUT;
        dispatch_desc.NodeCPUInput.EntrypointIndex = entry_index[0];
        dispatch_desc.NodeCPUInput.NumRecords = input.count;
        dispatch_desc.NodeCPUInput.pRecords = records;
        dispatch_desc.NodeCPUInput.RecordStrideInBytes = WG_COUNT_RECORD_SIZE;
        workgraph_record_dispatch(&context, context.context.list, &ident, scratch, wg_reqs.MinSizeInBytes,
                output, &dispatch_desc);
        workgraph_read_output(&context, output, values, ARRAY_SIZE(values));

        memset(&lost, 0, sizeof(lost));
        size = sizeof(lost);
        hr = ID3D12StateObject_GetPrivateData(pso, &workgraph_status_guid, &size, &lost);
        if (is_engine)
        {
            /* The records that fit are launched with their own data: the tail sum is the launch count. */
            ok(hr == S_OK && size == sizeof(lost), "The engine does not report lost records, hr #%x.\n", (int)hr);
            if (tests[i].fit)
                ok(values[0] == tests[i].fit, "Expected %u launches, got %u.\n", tests[i].fit, values[0]);
            else
                ok(values[0] == 8 * 32 || values[0] == 8 * 64, "Expected 8 waves of launches, got %u.\n", values[0]);
            ok(values[2] == values[0], "Expected tail sum %u, got %u.\n", values[0], values[2]);
            ok(values[1] >= values[0] && values[1] <= 7 * values[0], "Value sum %u is out of range for %u launches.\n",
                    values[1], values[0]);
            ok(lost.records == input.count - values[0], "Expected %u lost records, got %"PRIu64".\n",
                    input.count - values[0], lost.records);
            ok(lost.events == (values[0] == input.count ? 0 : 1), "Got %"PRIu64" events with lost records.\n",
                    lost.events);
            if (scratch)
                workgraph_check_canaries(&context, scratch, &canaries);
        }
        else
        {
            for (j = 0; j < ARRAY_SIZE(values); j++)
                ok(values[j] == expected[j], "Value %u: expected %u, got %u.\n", j, expected[j], values[j]);
        }

        if (scratch)
            ID3D12Resource_Release(scratch);
        ID3D12Resource_Release(output);
        ID3D12StateObject_Release(pso);
    }
    vkd3d_test_set_context(NULL);

    hr = ID3D12Device5_GetDeviceRemovedReason(context.device);
    ok(hr == S_OK, "Device removed, hr #%x.\n", (int)hr);

    free(records);
    destroy_workgraph_test_context(&context);
}

void test_workgraph_output_bounds(void)
{
    /* The node output allocations of a level must stay inside the payload memory, also when they do not fit.
     * 64 thread groups of 64 threads each allocate group records (one allocation of 16 KiB per group) and one
     * thread record per thread (one allocation per wave), concurrently. The consumers check the contents of each
     * record and set one bit per record id, so that a record with wrong contents, a record that arrives twice and
     * a record that should not exist are seen. The amdgpu-wddm engine drops the allocations that do not fit (lab
     * switch AMDGPU_WDDM_WG_LIMITS) and counts their records. For it the test checks:
     * - every record that arrives is correct, and arrives once;
     * - arrived records plus lost records are the records that the groups asked for;
     * - an allocation arrives completely or not at all (the records of a group, or of a wave);
     * - the exact boundary: allocations that end at the capacity fit, one 16-byte granule less does not;
     * - counts above the limit of one allocation (256 records and 64 KiB - 15 bytes) are dropped without a wrap of
     *   count * stride, with a 64-bit lost count; it is exact for a group count, and a lower bound, marked as such,
     *   for a thread count above the limit (each lane counts as the limit + 1);
     * - the canary ranges after the sinks and after the given backing memory are not written.
     * Native drivers launch all records; for them only the cases with valid counts run, and the results and the
     * canary after the backing memory are checked.
     * On the engine, a case in which not all records fit writes into the payload sinks, so it runs only in a bounded
     * runner and with the canary ranges (workgraph_is_bounded_runner). */
    static const D3D12_NODE_ID entry_ids[] = { { u"Producer", 0 } };
    static const struct
    {
        const char *limits;
        uint32_t group_count, thread_count;
        bool engine_only; /* Counts above the declared MaxRecords. */
        int group_fit; /* Group allocations that fit, -1 when the result depends on the order. */
        int thread_fit; /* Lanes whose records fit, -1 when the result depends on the order. */
        uint64_t requested; /* Records that the groups ask for. */
        uint64_t lower_bound; /* 0: arrived + lost = requested. Else the lost count, marked as a lower bound. */
    }
    tests[] =
    {
        { "canary=1", 64, 1, false, 64, 4096, 8192 },
        /* 10 allocations of 16384 bytes end at the capacity. */
        { "ring=163840,canary=1", 64, 0, false, 10, 0, 4096 },
        { "ring=163824,canary=1", 64, 0, false, 9, 0, 4096 },
        { "packed=10,canary=1", 64, 0, false, 10, 0, 4096 },
        /* Group and wave allocations race at the boundary. */
        { "ring=262144,canary=1", 64, 1, false, -1, -1, 8192 },
        /* Nothing fits: all allocations go to the sinks at the same time. */
        { "ring=64,canary=1", 64, 1, false, 0, 0, 8192 },
        /* 0x10000001 records of 256 bytes would wrap to 256 bytes. 64 of them are more than 2^32 records. */
        { "canary=1", 0x10000001, 0, true, 0, 0, 64ull * 0x10000001, 0 },
        /* The sum of 64 lane counts of 0x04000001 would wrap. A lane count above the limit of 256 records counts as
         * 257, so the lost count is the lower bound 4096 * 257. */
        { "canary=1", 0, 0x04000001, true, 0, 0, 4096ull * 0x04000001, 4096ull * 257 },
    };
    unsigned int group_bits[64], thread_bits[64], wave_size, damaged;
    D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS wg_reqs;
    struct test_context_workgraph context;
    D3D12_DISPATCH_GRAPH_DESC dispatch_desc;
    struct workgraph_canaries canaries;
    struct workgraph_lost_records lost;
    uint32_t values[16 + 256], params[2];
    D3D12_PROGRAM_IDENTIFIER ident;
    unsigned int i, j, k, group_ok;
    ID3D12Resource *scratch;
    ID3D12Resource *output;
    ID3D12StateObject *pso;
    uint32_t *tail_pattern;
    UINT64 scratch_size;
    bool is_engine, to_sinks;
    UINT entry_index;
    UINT size;
    HRESULT hr;

    if (!init_workgraph_test_context(&context))
        return;
    is_engine = workgraph_is_vkd3d_proton(context.device);

    tail_pattern = malloc(64 * 1024);
    for (i = 0; i < 64 * 1024 / sizeof(uint32_t); i++)
        tail_pattern[i] = 0x7a11c0deu;

    for (i = 0; i < ARRAY_SIZE(tests); i++)
    {
        if (tests[i].engine_only && !is_engine)
            continue;
        vkd3d_test_set_context("Test %u, %s, counts %#x %#x", i, tests[i].limits, tests[i].group_count,
                tests[i].thread_count);
        to_sinks = is_engine && (tests[i].group_fit != 64 ||
                tests[i].thread_fit != (tests[i].thread_count ? 4096 : 0));
        if (to_sinks && !workgraph_is_bounded_runner())
        {
            skip("Set VKD3D_TEST_WORKGRAPH_BOUNDED=1 in a runner with a time bound to run this case.\n");
            continue;
        }

        workgraph_set_limits(tests[i].limits);
        hr = try_create_workgraph_pso(&context, output_bounds_dxil, NULL, &pso);
        workgraph_set_limits(NULL);
        ok(hr == S_OK, "Failed to create state object, hr #%x.\n", (int)hr);
        if (!pso)
            continue;
        if (!workgraph_get_program(pso, &ident, &wg_reqs, &entry_index, entry_ids, ARRAY_SIZE(entry_ids)))
        {
            ID3D12StateObject_Release(pso);
            continue;
        }

        /* The canary ranges after the payload sinks and after the unrolled offsets, known before the dispatch. */
        memset(&canaries, 0, sizeof(canaries));
        if (is_engine && !workgraph_get_sink_canaries(pso, &canaries, wg_reqs.MinSizeInBytes) && to_sinks)
        {
            ID3D12StateObject_Release(pso);
            continue;
        }

        /* 64 KiB more than the backing memory that the graph gets, with a pattern that nothing may write. */
        scratch_size = wg_reqs.MinSizeInBytes;
        scratch = create_default_buffer(context.context.device, scratch_size + 64 * 1024,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
        upload_buffer_data(scratch, scratch_size, 64 * 1024, tail_pattern, context.context.queue,
                context.context.list);
        reset_command_list(context.context.list, context.context.allocator);

        output = create_default_buffer(context.context.device, sizeof(values),
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);

        params[0] = tests[i].group_count;
        params[1] = tests[i].thread_count;
        memset(&dispatch_desc, 0, sizeof(dispatch_desc));
        dispatch_desc.Mode = D3D12_DISPATCH_MODE_NODE_CPU_INPUT;
        dispatch_desc.NodeCPUInput.EntrypointIndex = entry_index;
        dispatch_desc.NodeCPUInput.NumRecords = 1;
        dispatch_desc.NodeCPUInput.pRecords = params;
        dispatch_desc.NodeCPUInput.RecordStrideInBytes = sizeof(params);
        workgraph_record_dispatch(&context, context.context.list, &ident, scratch, scratch_size, output,
                &dispatch_desc);
        workgraph_read_output(&context, output, values, ARRAY_SIZE(values));

        ok(values[2] == 0, "%u records have wrong contents.\n", values[2]);
        ok(values[3] == 0, "%u records arrived more than once.\n", values[3]);
        wave_size = values[4];

        /* The records of an allocation arrive together: all 64 of a group, all lanes of a wave. */
        group_ok = 0;
        for (j = 0; j < 64; j++)
        {
            group_bits[j] = vkd3d_popcount(values[16 + 2 * j]) + vkd3d_popcount(values[16 + 2 * j + 1]);
            thread_bits[j] = vkd3d_popcount(values[16 + 128 + 2 * j]) + vkd3d_popcount(values[16 + 128 + 2 * j + 1]);
            ok(group_bits[j] == 0 || group_bits[j] == min(tests[i].group_count, 64u),
                    "Group %u: %u of its group records arrived.\n", j, group_bits[j]);
            group_ok += group_bits[j] != 0;
            if (wave_size == 32 || wave_size == 64)
            {
                for (k = 0; k < 64; k += wave_size)
                {
                    uint64_t lanes = ((uint64_t)values[16 + 128 + 2 * j + 1] << 32) | values[16 + 128 + 2 * j];
                    uint64_t mask = wave_size == 64 ? ~0ull : (0xffffffffull << k);

                    lanes &= mask;
                    ok(!lanes || lanes == mask, "Group %u, wave at %u: thread records %#"PRIx64" arrived.\n",
                            j, k, lanes);
                }
            }
        }
        ok(wave_size == 32 || wave_size == 64, "Unexpected wave size %u.\n", wave_size);

        /* Nothing is written past the backing memory that the graph got. */
        damaged = workgraph_count_damaged_words(&context, scratch, scratch_size, 64 * 1024, 0x7a11c0deu);
        ok(!damaged, "%u words after the backing memory were written.\n", damaged);

        if (is_engine)
        {
            memset(&lost, 0, sizeof(lost));
            size = sizeof(lost);
            hr = ID3D12StateObject_GetPrivateData(pso, &workgraph_status_guid, &size, &lost);
            ok(hr == S_OK && size == sizeof(lost), "The engine does not report lost records, hr #%x.\n", (int)hr);
            if (tests[i].lower_bound)
            {
                ok(lost.records == tests[i].lower_bound && lost.lower_bound == 1,
                        "Expected the lower bound %"PRIu64" of %"PRIu64" records, got %"PRIu64" (lower bound %"PRIu64").\n",
                        tests[i].lower_bound, tests[i].requested, lost.records, lost.lower_bound);
                ok(!values[0] && !values[1], "%u group and %u thread records arrived.\n", values[0], values[1]);
            }
            else
            {
                ok(values[0] + values[1] + lost.records == tests[i].requested,
                        "%u group and %u thread records arrived and %"PRIu64" were lost, expected %"PRIu64" in total.\n",
                        values[0], values[1], lost.records, tests[i].requested);
                ok(!lost.lower_bound, "The lost count is a lower bound.\n");
            }
            ok(lost.events == (lost.records ? 1 : 0), "Got %"PRIu64" events with lost records.\n", lost.events);
            if (tests[i].group_fit >= 0)
                ok(group_ok == (unsigned int)tests[i].group_fit, "Expected %d group allocations, got %u.\n",
                        tests[i].group_fit, group_ok);
            if (tests[i].thread_fit >= 0)
                ok(values[1] == (unsigned int)tests[i].thread_fit, "Expected %d thread records, got %u.\n",
                        tests[i].thread_fit, values[1]);
            if (tests[i].group_fit < 0)
                ok(values[0] + values[1] && lost.records, "Expected a partial result, got %u + %u, lost %"PRIu64".\n",
                        values[0], values[1], lost.records);

            workgraph_check_canaries(&context, scratch, &canaries);
        }
        else
        {
            ok(values[0] == 64 * min(tests[i].group_count, 64u), "Expected %u group records, got %u.\n",
                    64 * min(tests[i].group_count, 64u), values[0]);
            ok(values[1] == (tests[i].thread_count ? 4096u : 0u), "Expected %u thread records, got %u.\n",
                    tests[i].thread_count ? 4096u : 0u, values[1]);
        }

        ID3D12Resource_Release(scratch);
        ID3D12Resource_Release(output);
        ID3D12StateObject_Release(pso);
    }
    vkd3d_test_set_context(NULL);

    hr = ID3D12Device5_GetDeviceRemovedReason(context.device);
    ok(hr == S_OK, "Device removed, hr #%x.\n", (int)hr);

    free(tail_pattern);
    destroy_workgraph_test_context(&context);
}

/* Runs one DispatchGraph of an entry point with one CPU record, for the tests of the node output bounds. The lab
 * switch AMDGPU_WDDM_WG_LIMITS is set to limits while the state object is created. On the engine, a case that can
 * write into the payload sinks (to_sinks) runs only in a bounded runner and with valid canary ranges; the canary
 * ranges are then checked. On all drivers 64 KiB after the backing memory are checked. If magic is not 0, the words
 * equal to magic in each payload sink are counted (engine only). Returns false if the case did not run. */
struct workgraph_case_result
{
    uint32_t values[16 + 512];
    struct workgraph_lost_records lost;
    unsigned int sink_words[2];
};

static unsigned int workgraph_count_equal_words(struct test_context_workgraph *context, ID3D12Resource *buffer,
        UINT64 offset, UINT64 size, uint32_t value)
{
    unsigned int i, count = 0;
    uint32_t *data;

    data = malloc(size);
    workgraph_read_buffer_range(context, buffer, offset, size, data);
    for (i = 0; i < size / sizeof(uint32_t); i++)
        count += data[i] == value;
    free(data);
    return count;
}

static bool workgraph_run_bounded_case(struct test_context_workgraph *context, D3D12_SHADER_BYTECODE dxil,
        const D3D12_NODE_ID *entry_ids, unsigned int entry_count, unsigned int entry, const char *limits,
        const void *record, UINT record_size, bool to_sinks, uint32_t magic, struct workgraph_case_result *result)
{
    D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS wg_reqs;
    D3D12_DISPATCH_GRAPH_DESC dispatch_desc;
    struct workgraph_canaries canaries;
    D3D12_PROGRAM_IDENTIFIER ident;
    unsigned int damaged, i;
    ID3D12Resource *scratch;
    ID3D12Resource *output;
    uint32_t *tail_pattern;
    ID3D12StateObject *pso;
    UINT entry_index[4];
    UINT64 scratch_size;
    bool is_engine;
    UINT size;
    HRESULT hr;

    memset(result, 0, sizeof(*result));
    is_engine = workgraph_is_vkd3d_proton(context->device);
    if (is_engine && to_sinks && !workgraph_is_bounded_runner())
    {
        skip("Set VKD3D_TEST_WORKGRAPH_BOUNDED=1 in a runner with a time bound to run this case.\n");
        return false;
    }

    workgraph_set_limits(limits);
    hr = try_create_workgraph_pso(context, dxil, NULL, &pso);
    workgraph_set_limits(NULL);
    ok(hr == S_OK, "Failed to create state object, hr #%x.\n", (int)hr);
    if (!pso)
        return false;
    if (entry_count > ARRAY_SIZE(entry_index)
            || !workgraph_get_program(pso, &ident, &wg_reqs, entry_index, entry_ids, entry_count))
    {
        ID3D12StateObject_Release(pso);
        return false;
    }

    scratch_size = wg_reqs.MinSizeInBytes;
    memset(&canaries, 0, sizeof(canaries));
    if (is_engine && !workgraph_get_sink_canaries(pso, &canaries, scratch_size) && to_sinks)
    {
        ID3D12StateObject_Release(pso);
        return false;
    }

    /* 64 KiB more than the backing memory that the graph gets, with a pattern that nothing may write. */
    tail_pattern = malloc(64 * 1024);
    for (i = 0; i < 64 * 1024 / sizeof(uint32_t); i++)
        tail_pattern[i] = 0x7a11c0deu;
    scratch = create_default_buffer(context->context.device, scratch_size + 64 * 1024,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
    upload_buffer_data(scratch, scratch_size, 64 * 1024, tail_pattern, context->context.queue,
            context->context.list);
    reset_command_list(context->context.list, context->context.allocator);
    free(tail_pattern);

    output = create_default_buffer(context->context.device, sizeof(result->values),
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);

    memset(&dispatch_desc, 0, sizeof(dispatch_desc));
    dispatch_desc.Mode = D3D12_DISPATCH_MODE_NODE_CPU_INPUT;
    dispatch_desc.NodeCPUInput.EntrypointIndex = entry_index[entry];
    dispatch_desc.NodeCPUInput.NumRecords = 1;
    dispatch_desc.NodeCPUInput.pRecords = (void *)record;
    dispatch_desc.NodeCPUInput.RecordStrideInBytes = record_size;
    workgraph_record_dispatch(context, context->context.list, &ident, scratch, scratch_size, output, &dispatch_desc);
    workgraph_read_output(context, output, result->values, ARRAY_SIZE(result->values));

    damaged = workgraph_count_damaged_words(context, scratch, scratch_size, 64 * 1024, 0x7a11c0deu);
    ok(!damaged, "%u words after the backing memory were written.\n", damaged);

    if (is_engine)
    {
        size = sizeof(result->lost);
        hr = ID3D12StateObject_GetPrivateData(pso, &workgraph_status_guid, &size, &result->lost);
        ok(hr == S_OK && size == sizeof(result->lost), "The engine does not report lost records, hr #%x.\n", (int)hr);
        workgraph_check_canaries(context, scratch, &canaries);
        if (magic && canaries.count)
        {
            for (i = 0; i < ARRAY_SIZE(canaries.sinks); i++)
                result->sink_words[i] = workgraph_count_equal_words(context, scratch, canaries.sinks[i].offset,
                        canaries.sinks[i].size, magic);
        }
    }

    ID3D12Resource_Release(scratch);
    ID3D12Resource_Release(output);
    ID3D12StateObject_Release(pso);
    return true;
}

void test_workgraph_output_counts(void)
{
    /* GroupIncrementOutputCount and ThreadIncrementOutputCount add empty records. Empty records do not count against
     * the MaxRecords limit of a thread group, so a valid count can be large; the engine must launch all records that
     * fit in the payload memory of the level (an empty record takes 4 bytes there, for its unrolled offset), and
     * drop and count only the others. The payload is reserved with a compare/exchange loop, so the payload counter
     * cannot pass the capacity: with equal reservations that race at the capacity, exactly capacity / size of them
     * fit. Each case launches at most 1048640 records (case 2). The cases with "ring=" write no records into the sinks
     * (empty records have no payload), but run in a bounded runner like the other cases with limits. */
    static const D3D12_NODE_ID entry_ids[] = { { u"Producer", 0 } };
    static const struct
    {
        const char *limits;
        uint32_t groups, group_count, thread_count;
        uint32_t group_fit, thread_fit; /* Records that the engine launches. */
    }
    tests[] =
    {
        /* 16384 was the limit of one increment before. */
        { "canary=1", 1, 16384, 0, 16384, 0 },
        { "canary=1", 1, 16385, 0, 16385, 0 },
        { "canary=1", 1, 0, 16385, 0, 64 * 16385 },
        /* 65536 bytes hold 16384 empty records: exactly 16384 fit, one more does not. */
        { "ring=65536,canary=1", 1, 16384, 0, 16384, 0 },
        { "ring=65536,canary=1", 1, 16385, 0, 0, 0 },
        /* 8 group reservations of 16 KiB: 4 fit. */
        { "ring=65536,canary=1", 8, 4096, 0, 4 * 4096, 0 },
        /* 4096 thread reservations of 20 bytes race: 65536 / 20 = 3276 fit. */
        { "ring=65536,canary=1", 64, 0, 5, 0, 3276 * 5 },
    };
    struct test_context_workgraph context;
    struct workgraph_case_result result;
    uint32_t params[3];
    uint64_t requested;
    unsigned int i;
    bool is_engine;
    HRESULT hr;

    if (!init_workgraph_test_context(&context))
        return;
    is_engine = workgraph_is_vkd3d_proton(context.device);

    for (i = 0; i < ARRAY_SIZE(tests); i++)
    {
        vkd3d_test_set_context("Test %u, %s, %u groups, counts %u %u", i, tests[i].limits, tests[i].groups,
                tests[i].group_count, tests[i].thread_count);
        params[0] = tests[i].groups;
        params[1] = tests[i].group_count;
        params[2] = tests[i].thread_count;
        if (!workgraph_run_bounded_case(&context, output_counts_dxil, entry_ids, 1, 0, tests[i].limits, params,
                sizeof(params), true, 0, &result))
            continue;

        requested = (uint64_t)tests[i].groups * (tests[i].group_count + 64ull * tests[i].thread_count);
        if (is_engine)
        {
            ok(result.values[0] == tests[i].group_fit, "Expected %u group records, got %u.\n",
                    tests[i].group_fit, result.values[0]);
            ok(result.values[1] == tests[i].thread_fit, "Expected %u thread records, got %u.\n",
                    tests[i].thread_fit, result.values[1]);
            ok(result.values[0] + result.values[1] + result.lost.records == requested,
                    "%u + %u records arrived and %"PRIu64" were lost, expected %"PRIu64" in total.\n",
                    result.values[0], result.values[1], result.lost.records, requested);
            ok(result.lost.events == (result.lost.records ? 1 : 0), "Got %"PRIu64" events with lost records.\n",
                    result.lost.events);
            ok(!result.lost.lower_bound, "The lost count is a lower bound.\n");
        }
        else
        {
            ok(result.values[0] == tests[i].groups * tests[i].group_count, "Expected %u group records, got %u.\n",
                    tests[i].groups * tests[i].group_count, result.values[0]);
            ok(result.values[1] == tests[i].groups * 64 * tests[i].thread_count,
                    "Expected %u thread records, got %u.\n", tests[i].groups * 64 * tests[i].thread_count,
                    result.values[1]);
        }
    }
    vkd3d_test_set_context(NULL);

    hr = ID3D12Device5_GetDeviceRemovedReason(context.device);
    ok(hr == S_OK, "Device removed, hr #%x.\n", (int)hr);
    destroy_workgraph_test_context(&context);
}

void test_workgraph_output_index_bounds(void)
{
    /* The record count of an entry of the packed offsets has 8 bits, so an allocation of more than 256 records
     * (which is not valid) must be dropped also when its bytes fit, and an allocation of 256 records must be
     * launched. A write to a record index at or past the count of an allocation is not valid either; the engine
     * clamps the record index to the records of one allocation, so that the write stays in the payload memory and
     * its sink. For the cases that are not valid only the bounds are checked: the canary ranges, 64 KiB after the
     * backing memory, and that the device is not removed. The wave of ThreadProducer has the largest lane offset,
     * so its write past the count ends farthest after the allocation: with "ring=16384" the 64 allocated records
     * end at the capacity, and the write with index 1000 is clamped to index 254, 81152 bytes after the wave start.
     * Each case launches at most 16384 records. */
    static const D3D12_NODE_ID entry_ids[] = { { u"GroupProducer", 0 }, { u"ThreadProducer", 0 } };
    static const struct
    {
        unsigned int entry;
        const char *limits;
        uint32_t count, bad_index;
        bool valid;
        uint32_t small_fit, large_fit; /* Records that the engine launches. */
        uint64_t lost; /* Records that the engine reports as lost. */
    }
    tests[] =
    {
        { 0, "canary=1", 256, 0, true, 64 * 256, 0, 0 },
        /* 257 records of 4 bytes fit in the bytes of one allocation, but not in the count of an entry. */
        { 0, "canary=1", 257, 0, false, 0, 0, 64 * 257 },
        /* Dropped allocations, then writes with an index past the count. */
        { 0, "canary=1", 0x10000001, 300, false, 0, 0, 64ull * 0x10000001 },
        { 0, "canary=1", 0x10000001, 0x7fffffff, false, 0, 0, 64ull * 0x10000001 },
        /* Allocations that fit, then a write past the count of the last one. */
        { 0, "ring=1024,canary=1", 1, 70000, false, 64, 0, 0 },
        { 1, "ring=16384,canary=1", 1, 0, true, 0, 64, 0 },
        { 1, "ring=16384,canary=1", 1, 1000, false, 0, 64, 0 },
    };
    struct test_context_workgraph context;
    struct workgraph_case_result result;
    uint32_t params[2];
    unsigned int i;
    bool is_engine;
    HRESULT hr;

    if (!init_workgraph_test_context(&context))
        return;
    is_engine = workgraph_is_vkd3d_proton(context.device);

    for (i = 0; i < ARRAY_SIZE(tests); i++)
    {
        if (!tests[i].valid && !is_engine)
            continue;
        vkd3d_test_set_context("Test %u, %s, count %#x, index %#x", i, tests[i].limits, tests[i].count,
                tests[i].bad_index);
        params[0] = tests[i].count;
        params[1] = tests[i].bad_index;
        if (!workgraph_run_bounded_case(&context, output_index_bounds_dxil, entry_ids, ARRAY_SIZE(entry_ids),
                tests[i].entry, tests[i].limits, params, sizeof(params), true, 0, &result))
            continue;

        ok(result.values[0] == tests[i].small_fit, "Expected %u small records, got %u.\n",
                tests[i].small_fit, result.values[0]);
        ok(result.values[1] == tests[i].large_fit, "Expected %u large records, got %u.\n",
                tests[i].large_fit, result.values[1]);
        if (tests[i].valid)
        {
            ok(result.values[2] == 0, "%u records have a wrong id.\n", result.values[2]);
            ok(result.values[3] == 0, "%u records arrived more than once.\n", result.values[3]);
        }
        if (is_engine)
        {
            ok(result.lost.records == tests[i].lost, "Expected %"PRIu64" lost records, got %"PRIu64".\n",
                    tests[i].lost, result.lost.records);
            ok(!result.lost.lower_bound, "The lost count is a lower bound.\n");
        }
    }
    vkd3d_test_set_context(NULL);

    hr = ID3D12Device5_GetDeviceRemovedReason(context.device);
    ok(hr == S_OK, "Device removed, hr #%x.\n", (int)hr);
    destroy_workgraph_test_context(&context);
}

void test_workgraph_output_zero_counts(void)
{
    /* An allocation of 0 records is valid, and a group or a thread can make any number of them. Such an allocation
     * must reserve no payload memory and no packed offset entry, otherwise the work graph would need unbounded memory
     * for valid work. Each case makes 4096 allocations of 0 records and then one allocation of 64 records of 4 bytes,
     * with "ring=256" (the 256 bytes of the 64 records) and a packed offset limit of one entry for each allocation of
     * the 64 records (2 for the thread case, which takes one allocation per wave and has 2 waves with wave32). All 64
     * records must arrive. The controls show that the limits apply: with one allocation of 1 record first, the
     * allocation of 63 records does not fit in 256 bytes (16 + 256 bytes) or in a packed offset limit of 1. Each case
     * launches at most 64 records. */
    static const D3D12_NODE_ID entry_ids[] = { { u"GroupProducer", 0 }, { u"ThreadProducer", 0 } };
    static const struct
    {
        unsigned int entry;
        const char *limits;
        uint32_t calls, zero, count;
        uint32_t fit; /* Records that the engine launches. */
    }
    tests[] =
    {
        { 0, "ring=256,packed=1,canary=1", 0, 0, 64, 64 },
        { 0, "ring=256,packed=1,canary=1", 4096, 0, 64, 64 },
        { 0, "ring=256,canary=1", 1, 1, 63, 1 },
        { 0, "ring=1024,packed=1,canary=1", 1, 1, 63, 1 },
        { 1, "ring=256,packed=2,canary=1", 0, 0, 1, 64 },
        { 1, "ring=256,packed=2,canary=1", 4096, 0, 1, 64 },
    };
    struct test_context_workgraph context;
    struct workgraph_case_result result;
    uint32_t params[3], requested;
    unsigned int i;
    bool is_engine;
    HRESULT hr;

    if (!init_workgraph_test_context(&context))
        return;
    is_engine = workgraph_is_vkd3d_proton(context.device);

    for (i = 0; i < ARRAY_SIZE(tests); i++)
    {
        vkd3d_test_set_context("Test %u, %s, %u calls of %u, count %u", i, tests[i].limits, tests[i].calls,
                tests[i].zero, tests[i].count);
        params[0] = tests[i].calls;
        params[1] = tests[i].zero;
        params[2] = tests[i].count;
        if (!workgraph_run_bounded_case(&context, output_zero_counts_dxil, entry_ids, ARRAY_SIZE(entry_ids),
                tests[i].entry, tests[i].limits, params, sizeof(params), true, 0, &result))
            continue;

        requested = tests[i].entry ? 64 * tests[i].count : tests[i].calls * tests[i].zero + tests[i].count;
        ok(result.values[0] == (is_engine ? tests[i].fit : requested), "Expected %u records, got %u.\n",
                is_engine ? tests[i].fit : requested, result.values[0]);
        ok(result.values[1] == 0, "%u records have a wrong id.\n", result.values[1]);
        ok(result.values[2] == 0, "%u records arrived more than once.\n", result.values[2]);
        if (is_engine)
        {
            ok(result.lost.records == requested - tests[i].fit, "Expected %u lost records, got %"PRIu64".\n",
                    requested - tests[i].fit, result.lost.records);
            ok(!result.lost.lower_bound, "The lost count is a lower bound.\n");
        }
    }
    vkd3d_test_set_context(NULL);

    hr = ID3D12Device5_GetDeviceRemovedReason(context.device);
    ok(hr == S_OK, "Device removed, hr #%x.\n", (int)hr);
    destroy_workgraph_test_context(&context);
}

void test_workgraph_level_sinks(void)
{
    /* The outputs of level 1 go to the other payload ring than the outputs of level 0, with its own sink. 64 thread
     * groups of level 1 each allocate 16 KiB of Leaf records; with "ring=163840" 10 allocations fit. The others must
     * go to the sink of the second ring (payload ring 1), not to the ring of level 0 or past the sink. The test
     * checks the records that arrive (contents, once each, all or none of an allocation), the exact lost count, the
     * canary ranges, and that the Leaf records of the dropped allocations are in the sink of payload ring 1 and not
     * in the sink of payload ring 0. Without limits all 4096 records arrive. Each case launches at most 4096 Leaf
     * records. */
    static const D3D12_NODE_ID entry_ids[] = { { u"Entry", 0 } };
    static const struct
    {
        const char *limits;
        unsigned int fit; /* Allocations of 64 Leaf records that fit. */
    }
    tests[] =
    {
        { "canary=1", 64 },
        { "ring=163840,canary=1", 10 },
    };
    struct test_context_workgraph context;
    struct workgraph_case_result result;
    unsigned int i, j, bits, groups;
    uint32_t params = 0;
    bool is_engine;
    HRESULT hr;

    if (!init_workgraph_test_context(&context))
        return;
    is_engine = workgraph_is_vkd3d_proton(context.device);

    for (i = 0; i < ARRAY_SIZE(tests); i++)
    {
        if (tests[i].fit != 64 && !is_engine)
            continue;
        vkd3d_test_set_context("Test %u, %s", i, tests[i].limits);
        if (!workgraph_run_bounded_case(&context, level_sinks_dxil, entry_ids, 1, 0, tests[i].limits, &params,
                sizeof(params), tests[i].fit != 64, 0x51ab51abu, &result))
            continue;

        ok(result.values[0] == 64 * tests[i].fit, "Expected %u records, got %u.\n", 64 * tests[i].fit,
                result.values[0]);
        ok(result.values[2] == 0, "%u records have wrong contents.\n", result.values[2]);
        ok(result.values[3] == 0, "%u records arrived more than once.\n", result.values[3]);
        groups = 0;
        for (j = 0; j < 64; j++)
        {
            /* The 64 records of the allocation of group j have the ids j * 64 to j * 64 + 63. */
            bits = vkd3d_popcount(result.values[16 + 2 * j]) + vkd3d_popcount(result.values[16 + 2 * j + 1]);
            ok(bits == 0 || bits == 64, "Allocation %u: %u of its records arrived.\n", j, bits);
            groups += bits != 0;
        }
        ok(groups == tests[i].fit, "Expected %u allocations, got %u.\n", tests[i].fit, groups);
        if (is_engine)
        {
            ok(result.lost.records == 64 * (64 - tests[i].fit), "Expected %u lost records, got %"PRIu64".\n",
                    64 * (64 - tests[i].fit), result.lost.records);
            ok(!result.lost.lower_bound, "The lost count is a lower bound.\n");
            if (tests[i].fit != 64)
            {
                ok(result.sink_words[1] >= 64, "Expected Leaf records in the sink of payload ring 1, found %u.\n",
                        result.sink_words[1]);
                ok(!result.sink_words[0], "Found %u Leaf words in the sink of payload ring 0.\n",
                        result.sink_words[0]);
            }
        }
    }
    vkd3d_test_set_context(NULL);

    hr = ID3D12Device5_GetDeviceRemovedReason(context.device);
    ok(hr == S_OK, "Device removed, hr #%x.\n", (int)hr);
    destroy_workgraph_test_context(&context);
}

void test_workgraph_canary_admission(void)
{
    /* workgraph_canaries_are_valid decides if a case that writes into the payload sinks may run. It must refuse every
     * answer of the engine that does not describe 3 canary ranges of 4096 bytes and 2 sinks, each nonempty, 4-byte
     * aligned, inside the backing memory and without overlap, with the canary of each sink right after it. CPU only,
     * no device. */
    static const uint64_t backing = 1024 * 1024;
    struct workgraph_canaries good, c;
    unsigned int i;

    memset(&good, 0, sizeof(good));
    good.count = 3;
    good.pattern = 0xc4a7c0deu;
    good.sinks[0].offset = 0x10000;
    good.sinks[0].size = 0x20000;
    good.ranges[0].offset = 0x30000;
    good.sinks[1].offset = 0x40000;
    good.sinks[1].size = 0x20000;
    good.ranges[1].offset = 0x60000;
    good.ranges[2].offset = 0x80000;
    for (i = 0; i < 3; i++)
        good.ranges[i].size = 4096;

    ok(workgraph_canaries_are_valid(S_OK, sizeof(good), &good, backing), "A valid answer was refused.\n");
    ok(!workgraph_canaries_are_valid(E_INVALIDARG, sizeof(good), &good, backing), "A failed call was accepted.\n");
    ok(!workgraph_canaries_are_valid(S_OK, sizeof(good) - 8, &good, backing), "A short answer was accepted.\n");
    ok(!workgraph_canaries_are_valid(S_OK, sizeof(good), &good, 0x80800), "A range past the backing was accepted.\n");

    c = good; c.count = 2;
    ok(!workgraph_canaries_are_valid(S_OK, sizeof(c), &c, backing), "Two ranges were accepted.\n");
    c = good; c.ranges[2].size = 0;
    ok(!workgraph_canaries_are_valid(S_OK, sizeof(c), &c, backing), "An empty range was accepted.\n");
    c = good; c.ranges[2].size = 4092;
    ok(!workgraph_canaries_are_valid(S_OK, sizeof(c), &c, backing), "A short range was accepted.\n");
    c = good; c.ranges[2].offset = 0x80002;
    ok(!workgraph_canaries_are_valid(S_OK, sizeof(c), &c, backing), "An unaligned range was accepted.\n");
    c = good; c.ranges[2].offset = UINT64_MAX - 100;
    ok(!workgraph_canaries_are_valid(S_OK, sizeof(c), &c, backing), "A range that wraps was accepted.\n");
    c = good; c.ranges[2].offset = 0x30800;
    ok(!workgraph_canaries_are_valid(S_OK, sizeof(c), &c, backing), "Overlapping ranges were accepted.\n");
    c = good; c.ranges[2].offset = c.ranges[0].offset;
    ok(!workgraph_canaries_are_valid(S_OK, sizeof(c), &c, backing), "Equal ranges were accepted.\n");
    c = good; c.sinks[1].size = 0;
    ok(!workgraph_canaries_are_valid(S_OK, sizeof(c), &c, backing), "An empty sink was accepted.\n");
    c = good; c.sinks[1].offset = 0x30000; c.sinks[1].size = 0x30000;
    ok(!workgraph_canaries_are_valid(S_OK, sizeof(c), &c, backing), "A sink over a canary was accepted.\n");
    c = good; c.ranges[1].offset = 0x70000;
    ok(!workgraph_canaries_are_valid(S_OK, sizeof(c), &c, backing), "A canary apart from its sink was accepted.\n");
}

#define WG_PREDICATE_NONE (~0u)

struct workgraph_predicate_step
{
    /* Byte offset of the predicate in the predicate buffer (0: value 0, 8: value 1), or WG_PREDICATE_NONE for
     * SetPredication(NULL). */
    unsigned int predicate;
    D3D12_PREDICATION_OP op;
};

void test_workgraph_predication(void)
{
    /* SetPredication applies to DispatchGraph as to Dispatch. vkd3d begins the predicate of SetPredication only at
     * the next action command when SetPredication is the first action command of a list (render pass resume).
     * Each case runs with SetPredication as the first command after the reset ("deferred") and after a copy
     * ("direct"); the two must give the same result. 37 launches add 37. */
    static const struct
    {
        const char *name;
        struct workgraph_predicate_step steps[4];
        unsigned int step_count;
        uint32_t expected;
    }
    tests[] =
    {
        {"none", {{WG_PREDICATE_NONE, D3D12_PREDICATION_OP_EQUAL_ZERO}}, 1, 37},
        {"equal zero, value 0", {{0, D3D12_PREDICATION_OP_EQUAL_ZERO}}, 1, 0},
        {"equal zero, value 1", {{8, D3D12_PREDICATION_OP_EQUAL_ZERO}}, 1, 37},
        {"not equal zero, value 1", {{8, D3D12_PREDICATION_OP_NOT_EQUAL_ZERO}}, 1, 0},
        {"not equal zero, value 0", {{0, D3D12_PREDICATION_OP_NOT_EQUAL_ZERO}}, 1, 37},
        /* One DispatchGraph per step in one list: skipped, launched, skipped, then without predication. */
        {"false true false none", {{0, D3D12_PREDICATION_OP_EQUAL_ZERO}, {8, D3D12_PREDICATION_OP_EQUAL_ZERO},
                {8, D3D12_PREDICATION_OP_NOT_EQUAL_ZERO}, {WG_PREDICATE_NONE, D3D12_PREDICATION_OP_EQUAL_ZERO}}, 4, 74},
    };
    static const uint64_t predicate_values[2] = {0, 1};
    D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS wg_reqs;
    ID3D12Resource *predicates, *copy_src, *copy_dst;
    D3D12_DISPATCH_GRAPH_DESC dispatch_desc;
    struct test_context_workgraph context;
    ID3D12GraphicsCommandList10 *list10;
    D3D12_SET_PROGRAM_DESC program_desc;
    ID3D12GraphicsCommandList *list;
    D3D12_PROGRAM_IDENTIFIER ident;
    unsigned int i, j, direct;
    ID3D12Resource *scratch;
    ID3D12Resource *output;
    ID3D12StateObject *pso;
    uint32_t values[16];
    UINT entry_index;
    HRESULT hr;

    if (!init_workgraph_test_context(&context))
        return;
    list = context.context.list;

    hr = try_create_workgraph_pso(&context, empty_entry_dxil, NULL, &pso);
    ok(hr == S_OK, "Failed to create state object, hr #%x.\n", (int)hr);
    if (FAILED(hr))
    {
        destroy_workgraph_test_context(&context);
        return;
    }
    {
        static const D3D12_NODE_ID entry_id = {u"EmptyEntry", 0};

        if (!workgraph_get_program(pso, &ident, &wg_reqs, &entry_index, &entry_id, 1))
        {
            ID3D12StateObject_Release(pso);
            destroy_workgraph_test_context(&context);
            return;
        }
    }

    hr = ID3D12GraphicsCommandList_QueryInterface(list, &IID_ID3D12GraphicsCommandList10, (void **)&list10);
    ok(SUCCEEDED(hr), "Failed to query ID3D12GraphicsCommandList10, hr #%x.\n", (int)hr);
    if (FAILED(hr))
    {
        ID3D12StateObject_Release(pso);
        destroy_workgraph_test_context(&context);
        return;
    }

    predicates = create_upload_buffer(context.context.device, sizeof(predicate_values), predicate_values);
    copy_src = create_default_buffer(context.context.device, 256,
            D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_SOURCE);
    copy_dst = create_default_buffer(context.context.device, 256,
            D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    scratch = workgraph_create_backing_memory(&context, &wg_reqs);

    memset(&dispatch_desc, 0, sizeof(dispatch_desc));
    dispatch_desc.Mode = D3D12_DISPATCH_MODE_NODE_CPU_INPUT;
    dispatch_desc.NodeCPUInput.EntrypointIndex = entry_index;
    dispatch_desc.NodeCPUInput.NumRecords = 37;

    memset(&program_desc, 0, sizeof(program_desc));
    program_desc.Type = D3D12_PROGRAM_TYPE_WORK_GRAPH;
    if (scratch)
    {
        program_desc.WorkGraph.BackingMemory.SizeInBytes = wg_reqs.MinSizeInBytes;
        program_desc.WorkGraph.BackingMemory.StartAddress = ID3D12Resource_GetGPUVirtualAddress(scratch);
    }
    program_desc.WorkGraph.Flags = D3D12_SET_WORK_GRAPH_FLAG_INITIALIZE;
    program_desc.WorkGraph.ProgramIdentifier = ident;

    for (i = 0; i < ARRAY_SIZE(tests); i++)
    {
        for (direct = 0; direct < 2; direct++)
        {
            vkd3d_test_set_context("%s, %s", tests[i].name, direct ? "direct" : "deferred");
            output = create_default_buffer(context.context.device, sizeof(values),
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);

            /* The list was reset just before. A copy is an action command, so SetPredication after it begins
             * the predicate at once. */
            if (direct)
                ID3D12GraphicsCommandList_CopyBufferRegion(list, copy_dst, 0, copy_src, 0, 256);

            for (j = 0; j < tests[i].step_count; j++)
            {
                if (tests[i].steps[j].predicate == WG_PREDICATE_NONE)
                    ID3D12GraphicsCommandList_SetPredication(list, NULL, 0, D3D12_PREDICATION_OP_EQUAL_ZERO);
                else
                    ID3D12GraphicsCommandList_SetPredication(list, predicates, tests[i].steps[j].predicate,
                            tests[i].steps[j].op);

                ID3D12GraphicsCommandList_SetComputeRootSignature(list, context.default_root_uav_rs);
                ID3D12GraphicsCommandList_SetComputeRootUnorderedAccessView(list, 0,
                        ID3D12Resource_GetGPUVirtualAddress(output));
                ID3D12GraphicsCommandList10_SetProgram(list10, &program_desc);
                ID3D12GraphicsCommandList10_DispatchGraph(list10, &dispatch_desc);
                uav_barrier(list, NULL);
            }
            ID3D12GraphicsCommandList_SetPredication(list, NULL, 0, D3D12_PREDICATION_OP_EQUAL_ZERO);

            workgraph_read_output(&context, output, values, ARRAY_SIZE(values));
            ok(values[0] == tests[i].expected, "Expected %u launches, got %u.\n", tests[i].expected, values[0]);
            ID3D12Resource_Release(output);
        }
    }
    vkd3d_test_set_context(NULL);

    if (scratch)
        ID3D12Resource_Release(scratch);
    ID3D12Resource_Release(copy_dst);
    ID3D12Resource_Release(copy_src);
    ID3D12Resource_Release(predicates);
    ID3D12GraphicsCommandList10_Release(list10);
    ID3D12StateObject_Release(pso);
    destroy_workgraph_test_context(&context);
}

/* The lab flavour of the amdgpu-wddm engine gives the record pools of the draining scheduler through GetPrivateData
 * with this GUID (amdgpu_wddm_wg_pool_guid in libs/vkd3d/workgraphs.c). The last byte is the version of the struct. */
static const GUID workgraph_pool_guid =
        { 0x5c2e9a41, 0x7d3b, 0x4f0e, { 0x9a, 0x61, 0x2b, 0x8e, 0x4d, 0x17, 0xc3, 0x09 } };

#define WG_POOL_LEVELS 32
#define WG_POOL_PAYLOAD 0
#define WG_POOL_ENTRIES 1
#define WG_POOL_OFFSETS 2
#define WG_POOL_COMPONENTS 3

struct workgraph_pool_region
{
    uint64_t offset;
    uint64_t size;
};

/* struct amdgpu_wddm_wg_pools of the engine. Pool L (1 <= L < pools) holds the input records of level L. w[L] is W of
 * pool L: payload bytes, then packed entries and unrolled offsets in records. bound[L] is the largest demand on pool L
 * of one record of level L - 1. The layouts are for Min - 16 bytes, Min, Min + 64 KiB + 8 bytes, Max and Max + 64 KiB;
 * used is 0 if there is no layout for that size. */
#define WG_POOL_LAYOUTS 5

struct workgraph_pools
{
    uint32_t valid;
    uint32_t pools;
    uint32_t execution;
    uint32_t padding;
    uint64_t fixed_size;
    uint64_t staging_size;
    uint64_t sink_size;
    uint64_t min_size;
    uint64_t max_size;
    uint64_t w[WG_POOL_LEVELS][WG_POOL_COMPONENTS];
    uint64_t bound[WG_POOL_LEVELS][WG_POOL_COMPONENTS];
    struct workgraph_pool_layout
    {
        uint64_t size;
        uint64_t used;
        struct workgraph_pool_region fixed;
        struct workgraph_pool_region entries;
        struct workgraph_pool_region offsets;
        struct workgraph_pool_region empty_state;
        struct workgraph_pool_region payload[WG_POOL_LEVELS][2];
        struct workgraph_pool_region sink[WG_POOL_LEVELS][2];
        struct workgraph_pool_region staging;
    } layouts[WG_POOL_LAYOUTS];
};

/* The lab flavour of the amdgpu-wddm engine gives the round frame of a work graph through GetPrivateData with this
 * GUID (amdgpu_wddm_wg_drain_guid in libs/vkd3d/workgraphs.c). */
static const GUID workgraph_drain_guid =
        { 0x5c2e9a41, 0x7d3b, 0x4f0e, { 0x9a, 0x61, 0x2b, 0x8e, 0x4d, 0x17, 0xc3, 0x0b } };

struct workgraph_drain_info
{
    uint32_t rounds; /* Extra rounds after round 1 (AMDGPU_WDDM_WG_LIMITS=rounds=<n>). */
    uint32_t pending_rounds; /* The pending dispatches of the rounds below this report waiting work (pending=<k>). */
    uint64_t control_offset; /* struct workgraph_drain_control in the backing memory. */
    uint32_t abandoned_events;
    uint32_t abandoned_reasons; /* Bit 1 << reason of each close that abandoned work. */
    uint32_t abandoned_last_reason;
    uint32_t abandoned_flags;
    uint32_t hook_calls; /* Calls of the predication hook (AMDGPU_WDDM_WG_FAIL=drain-hook). */
    uint32_t violations; /* Engine blocks that found the predicate of SetPredication active. */
    uint64_t abandoned_records; /* Records that the closes left in the record pools. */
    uint64_t pool_state_offset; /* pool_states of struct vkd3d_workgraph_pool_state, pool_state_stride bytes apart. */
    uint32_t pool_state_stride;
    uint32_t pool_states;
};

#define WG_DRAIN_MAX_ROUNDS 64u
#define WG_DRAIN_REASON_COMPLETE 0u
#define WG_DRAIN_REASON_EXHAUSTED 1u
#define WG_DRAIN_REASON_FAULT 2u
#define WG_DRAIN_ABANDONED 1u
#define WG_DRAIN_NO_STALL (~0u)

/* struct vkd3d_workgraph_drain_control of the engine. */
struct workgraph_drain_control
{
    uint32_t pending[WG_DRAIN_MAX_ROUNDS + 1];
    uint32_t executed[3];
    uint32_t fault;
    uint32_t closes;
    uint32_t close_reason;
    uint32_t admitted; /* A record was admitted in the round of the pending word below. */
    uint32_t waiting; /* The pools held records at the last pending word. */
    uint32_t reserved[3];
};

/* Checks the control block after one DispatchGraph with "rounds" extra rounds and the pending hook pending_rounds.
 * Round 1 is r = 0. run is false if the predicate of SetPredication skipped the call. stall is the round of
 * "drain-stall:<r>", or WG_DRAIN_NO_STALL. Returns the close reason. */
static unsigned int workgraph_check_drain_control(const struct workgraph_drain_control *control,
        unsigned int rounds, unsigned int pending_rounds, unsigned int stall, bool run)
{
    unsigned int r, last, reason;
    bool executed, fault = false;
    uint32_t expected;

    /* Round r + 1 runs if pending[r] is 1, which the hook makes true for r < pending_rounds. A stall ends the
     * rounds in its own round. */
    last = pending_rounds < rounds ? pending_rounds : rounds;
    if (run && stall <= last)
    {
        last = stall;
        fault = true;
    }

    for (r = 0; r <= WG_DRAIN_MAX_ROUNDS; r++)
    {
        executed = run && r <= last;
        ok(!!(control->executed[r / 32] & (1u << (r % 32))) == executed, "Round %u: expected executed %u.\n",
                r, executed);
        expected = executed && r < pending_rounds && !(fault && r == last);
        ok(control->pending[r] == expected, "Round %u: expected pending %u, got %u.\n", r, expected,
                control->pending[r]);
    }

    if (fault)
        reason = WG_DRAIN_REASON_FAULT;
    else if (run && last == rounds && rounds < pending_rounds)
        reason = WG_DRAIN_REASON_EXHAUSTED;
    else
        reason = WG_DRAIN_REASON_COMPLETE;
    ok(control->fault == fault, "Expected fault %u, got %u.\n", fault, control->fault);
    ok(control->closes == 1, "Expected 1 close, got %u.\n", control->closes);
    ok(control->close_reason == reason, "Expected close reason %u, got %u.\n", reason, control->close_reason);
    return reason;
}

/* Checks a reply of GetPrivateData with workgraph_drain_guid before the test uses it. min_size is the size of the
 * backing memory of the calls. Returns NULL if the reply is valid, else the reason. */
static const char *workgraph_drain_info_error(HRESULT hr, UINT size, const struct workgraph_drain_info *info,
        unsigned int rounds, unsigned int pending_rounds, uint64_t min_size)
{
    if (hr != S_OK)
        return "no reply";
    if (size != sizeof(*info))
        return "wrong size";
    if (info->rounds != rounds)
        return "wrong number of extra rounds";
    if (info->pending_rounds != pending_rounds)
        return "wrong pending hook";
    /* The control block is only in the backing memory if there are extra rounds. */
    if (!rounds)
        return NULL;
    if (info->control_offset % sizeof(uint32_t))
        return "control block not aligned";
    /* A subtraction, because control_offset + size can wrap. */
    if (min_size < sizeof(struct workgraph_drain_control) ||
            info->control_offset > min_size - sizeof(struct workgraph_drain_control))
        return "control block not inside the backing memory";
    return NULL;
}

/* The largest stride of struct vkd3d_workgraph_pool_state that a test accepts: the head and 2^16 slots. This is a bound
 * of this harness, so that a bad reply cannot make it read a large range. It is not a node limit of the API. */
#define WG_POOL_STATE_MAX_STRIDE (16u + 8u * 65536u)

/* The lab flavour of the amdgpu-wddm engine gives the distributor slots of the nodes of the first program through
 * GetPrivateData with this GUID (amdgpu_wddm_wg_slot_guid in libs/vkd3d/workgraphs.c): struct workgraph_slots, then
 * for each node index of GetNodeIndex its slot and the slot of the node whose input it shares (~0 if none). The
 * distributor runs one subgroup of subgroup_size invocations and goes through the slots in chunks of that size. */
static const GUID workgraph_slot_guid =
        { 0x5c2e9a41, 0x7d3b, 0x4f0e, { 0x9a, 0x61, 0x2b, 0x8e, 0x4d, 0x17, 0xc3, 0x0c } };

struct workgraph_slots
{
    uint32_t subgroup_size;
    uint32_t wg_divider; /* 1 if the distributor splits the workgroups of each node. */
    uint32_t slots;
    uint32_t nodes;
};

/* The largest number of nodes that a test accepts in the slot reply. This is a bound of this harness, not a node
 * limit of the API. */
#define WG_SLOT_MAX_NODES 65536u

/* Gets the slot reply of a state object and checks it. *words gets the slot and the shared slot of node index i at
 * 2 * i and 2 * i + 1; the caller frees it. Returns NULL if the reply is valid, else the reason, and then *words is
 * NULL. */
static const char *workgraph_get_slots(ID3D12StateObject *pso, struct workgraph_slots *slots, uint32_t **words)
{
    const char *error = NULL;
    UINT size = 0, size2;
    unsigned int i;
    uint32_t *data;
    HRESULT hr;

    *words = NULL;
    memset(slots, 0, sizeof(*slots));
    hr = ID3D12StateObject_GetPrivateData(pso, &workgraph_slot_guid, &size, NULL);
    if (hr != S_OK)
        return "no slot reply";
    if (size < sizeof(*slots) || (size - sizeof(*slots)) % 8)
        return "wrong size of the slot reply";
    if ((size - sizeof(*slots)) / 8 > WG_SLOT_MAX_NODES)
        return "more nodes in the slot reply than the harness bound";
    if (!(data = malloc(size)))
        return "out of memory";
    size2 = size;
    hr = ID3D12StateObject_GetPrivateData(pso, &workgraph_slot_guid, &size2, data);
    memcpy(slots, data, sizeof(*slots));
    if (hr != S_OK || size2 != size)
        error = "the slot reply changed";
    else if (slots->nodes != (size - sizeof(*slots)) / 8)
        error = "wrong node count in the slot reply";
    else if (slots->subgroup_size < 4 || slots->subgroup_size > 128 ||
            (slots->subgroup_size & (slots->subgroup_size - 1)))
        error = "wrong subgroup size";
    else if (slots->wg_divider > 1)
        error = "wrong divider value";
    for (i = 0; !error && i < slots->nodes; i++)
    {
        if (data[4 + 2 * i] >= slots->slots ||
                (data[5 + 2 * i] != UINT32_MAX && data[5 + 2 * i] >= slots->slots))
            error = "a slot outside the slots of the distributor";
    }
    if (error)
    {
        free(data);
        return error;
    }
    *words = data;
    memmove(data, data + 4, size - sizeof(*slots));
    return NULL;
}

/* Checks the pool state range of a round frame reply with extra rounds against the record pools reply, before a test
 * reads the pool states. The engine puts the pool states after the control block, in the fixed bookkeeping of the pool
 * layout, and each backing memory of at least Min holds the fixed bookkeeping. The control block must be valid
 * (workgraph_drain_info_error). Returns NULL if the range is valid, else the reason. */
static const char *workgraph_pool_state_error(const struct workgraph_drain_info *info,
        const struct workgraph_pools *pools)
{
    uint64_t bytes;

    if (!pools->valid || !pools->execution)
        return "no execution on the record pools";
    if (pools->pools < 2 || pools->pools > WG_POOL_LEVELS || info->pool_states != pools->pools)
        return "wrong number of pool states";
    if (info->pool_state_stride < 16 || info->pool_state_stride % 16 ||
            info->pool_state_stride > WG_POOL_STATE_MAX_STRIDE)
        return "wrong pool state stride";
    if (info->pool_state_offset % 16)
        return "pool states not aligned";
    if (pools->fixed_size > pools->min_size)
        return "fixed bookkeeping larger than Min";
    /* Both factors are below 2^32, so the product does not wrap. A subtraction, because offset + bytes can wrap. */
    bytes = (uint64_t)info->pool_states * info->pool_state_stride;
    if (info->pool_state_offset > pools->fixed_size || bytes > pools->fixed_size - info->pool_state_offset)
        return "pool states not inside the fixed bookkeeping";
    if (info->control_offset > UINT64_MAX - sizeof(struct workgraph_drain_control) ||
            info->pool_state_offset < info->control_offset + sizeof(struct workgraph_drain_control))
        return "pool states not after the control block";
    return NULL;
}

/* Negative controls of workgraph_pool_state_error, on the CPU only. They include two replies that the first version of
 * the retention test accepted: a pool state offset near 2^64, and a stride of 2^31 for 2 pools, whose product is 0 in
 * 32 bits. */
static void workgraph_check_pool_state_admission(void)
{
    const uint64_t min_size = 0x10000;
    struct workgraph_drain_info info;
    struct workgraph_pools *pools;

    pools = calloc(1, sizeof(*pools));
    ok(!!pools, "Failed to allocate the record pools.\n");
    if (!pools)
        return;
    pools->valid = 1;
    pools->execution = 1;
    pools->pools = 3;
    pools->min_size = min_size;
    pools->fixed_size = 0x1000;

    memset(&info, 0, sizeof(info));
    info.rounds = 1;
    info.control_offset = 0x100;
    info.pool_state_offset = 0x300;
    info.pool_state_stride = 0x40;
    info.pool_states = 3;
    ok(!workgraph_drain_info_error(S_OK, sizeof(info), &info, 1, 0, min_size) &&
            !workgraph_pool_state_error(&info, pools), "A valid reply was refused.\n");

    info.control_offset = UINT64_MAX;
    ok(!!workgraph_drain_info_error(S_OK, sizeof(info), &info, 1, 0, min_size),
            "A control block offset of 2^64 - 1 was accepted.\n");
    info.control_offset = 0x100;

    info.pool_state_offset = UINT64_MAX - 15;
    ok(!!workgraph_pool_state_error(&info, pools), "A pool state offset of 2^64 - 16 was accepted.\n");
    info.pool_state_offset = 0x1000;
    ok(!!workgraph_pool_state_error(&info, pools), "Pool states after the fixed bookkeeping were accepted.\n");
    info.pool_state_offset = min_size + 0x100;
    ok(!!workgraph_pool_state_error(&info, pools), "Pool states after the backing memory were accepted.\n");
    info.pool_state_offset = 0x1000 - 0x80;
    ok(!!workgraph_pool_state_error(&info, pools), "Pool states across the fixed bookkeeping were accepted.\n");
    info.pool_state_offset = 0x1000 - 0xc0;
    ok(!workgraph_pool_state_error(&info, pools), "Pool states at the end of the fixed bookkeeping were refused.\n");
    info.pool_state_offset = 0x308;
    ok(!!workgraph_pool_state_error(&info, pools), "Pool states that are not aligned were accepted.\n");
    info.pool_state_offset = 0x100;
    ok(!!workgraph_pool_state_error(&info, pools), "Pool states in the control block were accepted.\n");
    info.pool_state_offset = 0x300;

    info.pool_states = 2;
    info.pool_state_stride = 0x80000000u;
    ok((uint32_t)(info.pool_states * info.pool_state_stride) == 0, "The 32-bit product does not wrap.\n");
    ok(!!workgraph_pool_state_error(&info, pools), "A stride of 2^31 for 2 pools was accepted.\n");
    pools->pools = 2;
    ok(!!workgraph_pool_state_error(&info, pools), "A stride of 2^31 for 2 pools was accepted.\n");
    pools->pools = 3;
    info.pool_states = 3;
    info.pool_state_stride = 0x48;
    ok(!!workgraph_pool_state_error(&info, pools), "A stride that is not a multiple of 16 was accepted.\n");
    info.pool_state_stride = 0;
    ok(!!workgraph_pool_state_error(&info, pools), "A stride of 0 was accepted.\n");
    info.pool_state_stride = 0x40;

    info.pool_states = 2;
    ok(!!workgraph_pool_state_error(&info, pools), "Less pool states than pools were accepted.\n");
    info.pool_states = 3;
    pools->pools = WG_POOL_LEVELS + 1;
    info.pool_states = WG_POOL_LEVELS + 1;
    ok(!!workgraph_pool_state_error(&info, pools), "%u pools were accepted.\n", WG_POOL_LEVELS + 1);
    pools->pools = info.pool_states = 3;
    pools->execution = 0;
    ok(!!workgraph_pool_state_error(&info, pools), "Pool states without pool execution were accepted.\n");
    pools->execution = 1;
    pools->fixed_size = min_size + 0x100;
    ok(!!workgraph_pool_state_error(&info, pools), "Fixed bookkeeping larger than Min was accepted.\n");
    pools->fixed_size = 0x1000;
    ok(!workgraph_pool_state_error(&info, pools), "The valid reply was refused at the end.\n");
    free(pools);
}

/* VKD3D_TEST_WORKGRAPH_DRAIN=frame requires the lab diagnostics of the draining scheduler (the round frame and the
 * pools), "none" requires that there are none (the release flavour or a native driver). If it is not set, they are
 * required on the amdgpu-wddm engine. Returns false, after a failure, if the value or the device is wrong. */
static bool workgraph_drain_expected(ID3D12Device5 *device, bool *frame)
{
    const char *env = getenv("VKD3D_TEST_WORKGRAPH_DRAIN");
    bool is_engine = workgraph_is_vkd3d_proton(device);

    if (!env || !env[0])
        *frame = is_engine;
    else if (!strcmp(env, "frame") || !strcmp(env, "none"))
        *frame = !strcmp(env, "frame");
    else
    {
        ok(false, "Unknown VKD3D_TEST_WORKGRAPH_DRAIN=%s.\n", env);
        return false;
    }
    if (*frame && !is_engine)
    {
        ok(false, "The draining scheduler diagnostics need the amdgpu-wddm engine.\n");
        return false;
    }
    trace("Draining scheduler diagnostics %s.\n", *frame ? "required" : "not expected");
    return true;
}

/* Negative controls of workgraph_drain_info_error, on the CPU only: each reply must be refused. */
static void workgraph_check_drain_admission(void)
{
    const uint64_t min_size = 0x10000;
    struct workgraph_drain_info info;
    uint64_t wrap;

    memset(&info, 0, sizeof(info));
    info.rounds = 2;
    info.pending_rounds = 2;
    info.control_offset = 0x100;
    ok(!workgraph_drain_info_error(S_OK, sizeof(info), &info, 2, 2, min_size), "A valid reply was refused.\n");
    ok(!!workgraph_drain_info_error(E_INVALIDARG, sizeof(info), &info, 2, 2, min_size),
            "A missing reply was accepted.\n");
    ok(!!workgraph_drain_info_error(S_OK, sizeof(info) - 4, &info, 2, 2, min_size), "A short reply was accepted.\n");
    ok(!!workgraph_drain_info_error(S_OK, sizeof(info), &info, 3, 2, min_size), "Wrong rounds were accepted.\n");
    ok(!!workgraph_drain_info_error(S_OK, sizeof(info), &info, 2, 1, min_size), "A wrong hook was accepted.\n");

    info.control_offset = 0x102;
    ok(!!workgraph_drain_info_error(S_OK, sizeof(info), &info, 2, 2, min_size),
            "A control block that is not aligned was accepted.\n");
    info.control_offset = min_size - sizeof(struct workgraph_drain_control);
    ok(!workgraph_drain_info_error(S_OK, sizeof(info), &info, 2, 2, min_size),
            "A control block at the end was refused.\n");
    info.control_offset += 4;
    ok(!!workgraph_drain_info_error(S_OK, sizeof(info), &info, 2, 2, min_size),
            "A control block across the end was accepted.\n");
    info.control_offset = 0;
    ok(!!workgraph_drain_info_error(S_OK, sizeof(info), &info, 2, 2, sizeof(struct workgraph_drain_control) - 4),
            "A control block in a smaller backing memory was accepted.\n");

    /* This offset passes the check offset + size <= min_size, because the sum wraps. */
    wrap = UINT64_MAX - 15;
    ok(wrap + sizeof(struct workgraph_drain_control) <= min_size, "The sum does not wrap.\n");
    info.control_offset = wrap;
    ok(!!workgraph_drain_info_error(S_OK, sizeof(info), &info, 2, 2, min_size),
            "A control block offset that wraps was accepted.\n");

    /* Without extra rounds the offset is not used. */
    info.rounds = info.pending_rounds = 0;
    ok(!workgraph_drain_info_error(S_OK, sizeof(info), &info, 0, 0, min_size), "A reply without rounds was refused.\n");
}

struct workgraph_drain_call
{
    const char *fault; /* AMDGPU_WDDM_WG_FAIL while the call is recorded, or NULL. */
    unsigned int predicate; /* As in struct workgraph_predicate_step. */
    D3D12_PREDICATION_OP op;
    bool same_backing; /* The call uses the backing memory of the call before, without the INITIALIZE flag. */
};

#define WG_DRAIN_MAX_CALLS 3

struct workgraph_drain_case
{
    const char *limits;
    unsigned int rounds, pending_rounds;
    bool direct; /* A copy comes before the first SetPredication, so that it is not deferred. */
    struct workgraph_drain_call calls[WG_DRAIN_MAX_CALLS];
    unsigned int call_count;
    bool bare; /* No application barrier and no ordinary Dispatch between the calls. */
};

/* Records the calls of one case in one command list, each DispatchGraph of level_sinks followed by an ordinary
 * Dispatch of drain_dispatch with the same predicate (not for a bare case), and checks the records of each call, the
 * Dispatch, 64 KiB after each backing memory and, if frame is true, the control block and the reports. If frame is
 * false, the state object must not give the round frame (a native driver or the release flavour). If pools is false,
 * the extra rounds run on the payload rings (pools=0) and the backing memory is MinSizeInBytes. If pools is true, the
 * engine runs them on the record pools, and the backing memory is WG_DRAIN_POOL_EXTRA bytes larger, so that round 1
 * holds all records of a call and the records of each call stay the same. */
#define WG_DRAIN_POOL_EXTRA (4u * 1024 * 1024)

static void workgraph_run_drain_case(struct test_context_workgraph *context, ID3D12PipelineState *cs_pso,
        ID3D12Resource *predicates, unsigned int index, const struct workgraph_drain_case *test, bool frame,
        bool pools)
{
    static const D3D12_NODE_ID entry_id = { u"Entry", 0 };
    ID3D12Resource *backing[WG_DRAIN_MAX_CALLS], *output[WG_DRAIN_MAX_CALLS], *copy_src, *copy_dst;
    unsigned int i, damaged, stall, hook_calls, events, reasons, reason;
    struct workgraph_drain_control control;
    struct workgraph_pools *pool_info;
    uint64_t backing_size;
    char limits[128];
    D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS wg_reqs;
    D3D12_DISPATCH_GRAPH_DESC dispatch_desc;
    ID3D12GraphicsCommandList10 *list10;
    D3D12_SET_PROGRAM_DESC program_desc;
    struct workgraph_drain_info info;
    ID3D12GraphicsCommandList *list;
    D3D12_PROGRAM_IDENTIFIER ident;
    bool run[WG_DRAIN_MAX_CALLS];
    uint32_t values[16 + 512];
    uint32_t *tail_pattern;
    ID3D12StateObject *pso;
    uint32_t params = 0;
    UINT entry_index;
    const char *error;
    UINT size;
    HRESULT hr;

    list = context->context.list;
    snprintf(limits, sizeof(limits), "%s%s", test->limits, pools ? "" : ",pools=0");
    workgraph_set_limits(limits);
    hr = try_create_workgraph_pso(context, level_sinks_dxil, NULL, &pso);
    workgraph_set_limits(NULL);
    ok(hr == S_OK, "Failed to create state object, hr #%x.\n", (int)hr);
    if (!pso)
        return;
    if (!workgraph_get_program(pso, &ident, &wg_reqs, &entry_index, &entry_id, 1))
    {
        ID3D12StateObject_Release(pso);
        return;
    }

    /* The reply is checked before any GPU work: a missing or bad round frame fails the case. */
    memset(&info, 0, sizeof(info));
    size = sizeof(info);
    hr = ID3D12StateObject_GetPrivateData(pso, &workgraph_drain_guid, &size, &info);
    if (frame)
    {
        error = workgraph_drain_info_error(hr, size, &info, test->rounds, test->pending_rounds,
                wg_reqs.MinSizeInBytes);
        ok(!error, "Round frame: %s (hr #%x, size %u, rounds %u, pending %u, control block %#"PRIx64").\n",
                error, (int)hr, size, info.rounds, info.pending_rounds, info.control_offset);
        if (error)
        {
            ID3D12StateObject_Release(pso);
            return;
        }
    }
    else
    {
        ok(FAILED(hr), "Got a round frame, but none was expected.\n");
    }

    /* The extra rounds run on the record pools only if they are asked for. */
    if (frame)
    {
        pool_info = calloc(1, sizeof(*pool_info));
        size = sizeof(*pool_info);
        hr = ID3D12StateObject_GetPrivateData(pso, &workgraph_pool_guid, &size, pool_info);
        ok(hr == S_OK && size == sizeof(*pool_info), "Record pools: hr #%x, size %u.\n", (int)hr, size);
        ok(pool_info->execution == (pools && test->rounds), "Expected pool execution %u, got %u.\n",
                pools && test->rounds, pool_info->execution);
        free(pool_info);
    }

    backing_size = wg_reqs.MinSizeInBytes + (pools ? WG_DRAIN_POOL_EXTRA : 0);
    /* 64 KiB more than the backing memory that the graph gets, with a pattern that nothing may write. */
    tail_pattern = malloc(64 * 1024);
    for (i = 0; i < 64 * 1024 / sizeof(uint32_t); i++)
        tail_pattern[i] = 0x7a11c0deu;
    for (i = 0; i < test->call_count; i++)
    {
        backing[i] = NULL;
        if (!test->calls[i].same_backing || !i)
        {
            backing[i] = create_default_buffer(context->context.device, backing_size + 64 * 1024,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
            upload_buffer_data(backing[i], backing_size, 64 * 1024, tail_pattern, context->context.queue,
                    list);
            reset_command_list(list, context->context.allocator);
        }
        output[i] = create_default_buffer(context->context.device, sizeof(values),
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
    }
    free(tail_pattern);

    copy_src = create_default_buffer(context->context.device, 256, D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COPY_SOURCE);
    copy_dst = create_default_buffer(context->context.device, 256, D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COPY_DEST);
    hr = ID3D12GraphicsCommandList_QueryInterface(list, &IID_ID3D12GraphicsCommandList10, (void **)&list10);
    ok(SUCCEEDED(hr), "Failed to query ID3D12GraphicsCommandList10, hr #%x.\n", (int)hr);

    memset(&dispatch_desc, 0, sizeof(dispatch_desc));
    dispatch_desc.Mode = D3D12_DISPATCH_MODE_NODE_CPU_INPUT;
    dispatch_desc.NodeCPUInput.EntrypointIndex = entry_index;
    dispatch_desc.NodeCPUInput.NumRecords = 1;
    dispatch_desc.NodeCPUInput.pRecords = &params;
    dispatch_desc.NodeCPUInput.RecordStrideInBytes = sizeof(params);

    if (test->direct)
        ID3D12GraphicsCommandList_CopyBufferRegion(list, copy_dst, 0, copy_src, 0, 256);
    for (i = 0; i < test->call_count; i++)
    {
        const struct workgraph_drain_call *call = &test->calls[i];

        if (!backing[i])
            backing[i] = backing[i - 1];
        run[i] = call->predicate == WG_PREDICATE_NONE ||
                (call->predicate == 8) == (call->op == D3D12_PREDICATION_OP_EQUAL_ZERO);

        if (call->predicate == WG_PREDICATE_NONE)
            ID3D12GraphicsCommandList_SetPredication(list, NULL, 0, D3D12_PREDICATION_OP_EQUAL_ZERO);
        else
            ID3D12GraphicsCommandList_SetPredication(list, predicates, call->predicate, call->op);

        ID3D12GraphicsCommandList_SetComputeRootSignature(list, context->default_root_uav_rs);
        ID3D12GraphicsCommandList_SetComputeRootUnorderedAccessView(list, 0,
                ID3D12Resource_GetGPUVirtualAddress(output[i]));
        memset(&program_desc, 0, sizeof(program_desc));
        program_desc.Type = D3D12_PROGRAM_TYPE_WORK_GRAPH;
        program_desc.WorkGraph.BackingMemory.SizeInBytes = backing_size;
        program_desc.WorkGraph.BackingMemory.StartAddress = ID3D12Resource_GetGPUVirtualAddress(backing[i]);
        program_desc.WorkGraph.Flags = call->same_backing ? D3D12_SET_WORK_GRAPH_FLAG_NONE :
                D3D12_SET_WORK_GRAPH_FLAG_INITIALIZE;
        program_desc.WorkGraph.ProgramIdentifier = ident;
        ID3D12GraphicsCommandList10_SetProgram(list10, &program_desc);

        workgraph_set_fault(call->fault);
        ID3D12GraphicsCommandList10_DispatchGraph(list10, &dispatch_desc);
        workgraph_set_fault(NULL);
        /* A bare case leaves the order of calls on the same backing memory to the work graph implementation. */
        if (test->bare)
            continue;
        uav_barrier(list, NULL);

        ID3D12GraphicsCommandList_SetPipelineState(list, cs_pso);
        ID3D12GraphicsCommandList_SetComputeRootSignature(list, context->default_root_uav_rs);
        ID3D12GraphicsCommandList_SetComputeRootUnorderedAccessView(list, 0,
                ID3D12Resource_GetGPUVirtualAddress(output[i]));
        ID3D12GraphicsCommandList_Dispatch(list, 1, 1, 1);
        uav_barrier(list, NULL);
    }
    ID3D12GraphicsCommandList_SetPredication(list, NULL, 0, D3D12_PREDICATION_OP_EQUAL_ZERO);
    ID3D12GraphicsCommandList10_Release(list10);

    hook_calls = events = reasons = 0;
    for (i = 0; i < test->call_count; i++)
    {
        const struct workgraph_drain_call *call = &test->calls[i];

        /* The first read back executes the list. */
        workgraph_read_output(context, output[i], values, ARRAY_SIZE(values));
        ok(values[0] == (run[i] ? 4096 : 0), "Call %u: expected %u records, got %u.\n", i, run[i] ? 4096 : 0,
                values[0]);
        ok(values[2] == 0, "Call %u: %u records have wrong contents.\n", i, values[2]);
        ok(values[3] == 0, "Call %u: %u records arrived more than once.\n", i, values[3]);
        ok(values[8] == (run[i] && !test->bare), "Call %u: expected %u launches of the Dispatch after it, got %u.\n",
                i, run[i] && !test->bare, values[8]);

        stall = WG_DRAIN_NO_STALL;
        if (call->fault && !strncmp(call->fault, "drain-stall:", 12))
            stall = atoi(call->fault + 12);
        /* An engine block on the predicate of SetPredication in round 1, and one for each extra round. */
        if (call->fault && !strcmp(call->fault, "drain-hook"))
            hook_calls += (call->predicate != WG_PREDICATE_NONE) + test->rounds;

        /* The control block of a backing memory shows its last call. */
        if (frame && test->rounds && (i + 1 == test->call_count || !test->calls[i + 1].same_backing))
        {
            vkd3d_test_set_context("Test %u, %s, call %u", index, limits, i);
            workgraph_read_buffer_range(context, backing[i], info.control_offset, sizeof(control),
                    (uint32_t *)&control);
            reason = workgraph_check_drain_control(&control, test->rounds, test->pending_rounds, stall, run[i]);
        }
        else
        {
            reason = WG_DRAIN_REASON_COMPLETE;
            if (run[i] && stall != WG_DRAIN_NO_STALL)
                reason = WG_DRAIN_REASON_FAULT;
            else if (run[i] && test->rounds < test->pending_rounds)
                reason = WG_DRAIN_REASON_EXHAUSTED;
        }
        if (reason != WG_DRAIN_REASON_COMPLETE)
        {
            events++;
            reasons |= 1u << reason;
        }
    }

    for (i = 0; i < test->call_count; i++)
    {
        if (i && backing[i] == backing[i - 1])
            continue;
        damaged = workgraph_count_damaged_words(context, backing[i], backing_size, 64 * 1024, 0x7a11c0deu);
        ok(!damaged, "%u words after backing memory %u were written.\n", damaged, i);
    }

    if (frame && test->rounds)
    {
        memset(&info, 0, sizeof(info));
        size = sizeof(info);
        hr = ID3D12StateObject_GetPrivateData(pso, &workgraph_drain_guid, &size, &info);
        ok(hr == S_OK && size == sizeof(info), "Failed to get the round frame, hr #%x, size %u.\n", (int)hr, size);
    }
    if (frame && test->rounds && hr == S_OK && size == sizeof(info))
    {
        ok(info.abandoned_events == events, "Expected %u abandonment events, got %u.\n", events,
                info.abandoned_events);
        ok(info.abandoned_reasons == reasons, "Expected reasons %#x, got %#x.\n", reasons, info.abandoned_reasons);
        ok(info.abandoned_flags == (events ? WG_DRAIN_ABANDONED : 0), "Got flags %#x.\n", info.abandoned_flags);
        ok(info.hook_calls == hook_calls, "Expected %u hook calls, got %u.\n", hook_calls, info.hook_calls);
        ok(!info.violations, "%u engine blocks found the predicate of SetPredication active.\n", info.violations);
    }

    for (i = 0; i < test->call_count; i++)
    {
        if (!i || backing[i] != backing[i - 1])
            ID3D12Resource_Release(backing[i]);
        ID3D12Resource_Release(output[i]);
    }
    ID3D12Resource_Release(copy_dst);
    ID3D12Resource_Release(copy_src);
    ID3D12StateObject_Release(pso);
}

void test_workgraph_drain_rounds(void)
{
    /* The lab flavour of the amdgpu-wddm engine records "rounds" extra rounds after round 1 of a DispatchGraph, each
     * in a conditional rendering block on the pending word of the round before (AMDGPU_WDDM_WG_LIMITS=rounds=<n>).
     * The hook pending=<k> makes rounds 1 to k report waiting work also when no record waits, and an extra round then
     * runs the levels after the entry level again with nothing to do. Each case runs on the rings (pools=0, at Min)
     * and on the record pools (at Min + 4 MiB). The records of each call must not change
     * (test_workgraph_drain_retention keeps records across rounds). AMDGPU_WDDM_WG_FAIL=drain-stall:<r> makes round r
     * a round without progress (the self-check sets the fault word and later rounds do not run), and drain-hook tries
     * to begin the predicate of SetPredication inside each engine block, which the engine must suppress. Each DispatchGraph is followed by an ordinary Dispatch that
     * must be predicated as the DispatchGraph. Other drivers ignore the switches and must give the same records. Each
     * call launches 4096 Leaf records; the largest case runs 65 rounds of 2 levels. */
#define CALL(fault, predicate, op, same) { fault, predicate, op, same }
#define NONE WG_PREDICATE_NONE
#define EQ D3D12_PREDICATION_OP_EQUAL_ZERO
#define NE D3D12_PREDICATION_OP_NOT_EQUAL_ZERO
    static const struct workgraph_drain_case tests[] =
    {
        /* Rounds and the pending hook: k < R, k = R, k = R + 1 (R exhausted), k = 0, R = 64. */
        { "canary=1", 0, 0, false, { CALL(NULL, NONE, EQ, false) }, 1 },
        { "rounds=1,canary=1", 1, 0, false, { CALL(NULL, NONE, EQ, false) }, 1 },
        { "rounds=1,pending=1,canary=1", 1, 1, false, { CALL(NULL, NONE, EQ, false) }, 1 },
        { "rounds=1,pending=2,canary=1", 1, 2, false, { CALL(NULL, NONE, EQ, false) }, 1 },
        { "rounds=4,pending=2,canary=1", 4, 2, false, { CALL(NULL, NONE, EQ, false) }, 1 },
        { "rounds=4,pending=4,canary=1", 4, 4, false, { CALL(NULL, NONE, EQ, false) }, 1 },
        { "rounds=4,pending=5,canary=1", 4, 5, false, { CALL(NULL, NONE, EQ, false) }, 1 },
        { "rounds=64,pending=64,canary=1", 64, 64, false, { CALL(NULL, NONE, EQ, false) }, 1 },
        { "rounds=64,pending=65,canary=1", 64, 65, false, { CALL(NULL, NONE, EQ, false) }, 1 },
        /* A round without progress in round 1, a middle round and the last round. */
        { "rounds=4,pending=5,canary=1", 4, 5, false, { CALL("drain-stall:0", NONE, EQ, false) }, 1 },
        { "rounds=4,pending=5,canary=1", 4, 5, false, { CALL("drain-stall:2", NONE, EQ, false) }, 1 },
        { "rounds=4,pending=5,canary=1", 4, 5, false, { CALL("drain-stall:4", NONE, EQ, false) }, 1 },
        /* After a fault and after R exhausted, the next call on the same backing memory starts from init. */
        { "rounds=2,pending=2,canary=1", 2, 2, false,
                { CALL("drain-stall:1", NONE, EQ, false), CALL(NULL, NONE, EQ, true) }, 2 },
        { "rounds=1,pending=2,canary=1", 1, 2, false,
                { CALL(NULL, NONE, EQ, false), CALL(NULL, NONE, EQ, true) }, 2 },
        /* SetPredication false, true, false with both operations, deferred and direct; the skipped calls do not
         * run round 1 and so no extra round. */
        { "rounds=2,pending=2,canary=1", 2, 2, false,
                { CALL(NULL, 0, EQ, false), CALL(NULL, 8, EQ, false), CALL(NULL, 0, EQ, false) }, 3 },
        { "rounds=2,pending=2,canary=1", 2, 2, true,
                { CALL(NULL, 0, EQ, false), CALL(NULL, 8, EQ, false), CALL(NULL, 0, EQ, false) }, 3 },
        { "rounds=2,pending=2,canary=1", 2, 2, false,
                { CALL(NULL, 8, NE, false), CALL(NULL, 0, NE, false), CALL(NULL, 8, NE, false) }, 3 },
        { "rounds=2,pending=2,canary=1", 2, 2, true,
                { CALL(NULL, 8, NE, false), CALL(NULL, 0, NE, false), CALL(NULL, 8, NE, false) }, 3 },
        /* The hook inside the engine blocks, with a true and a false predicate and without one. */
        { "rounds=2,pending=2,canary=1", 2, 2, false,
                { CALL("drain-hook", 8, EQ, false), CALL("drain-hook", 0, EQ, false),
                CALL("drain-hook", NONE, EQ, false) }, 3 },
        { "rounds=2,pending=2,canary=1", 2, 2, true,
                { CALL("drain-hook", 0, NE, false), CALL("drain-hook", 8, NE, false) }, 2 },
        /* Executed, skipped and executed on one backing memory, with no application barrier between the calls:
         * the third call must start from the state that the close of the first call left (B5). The first call
         * must run, because a skipped call does not initialize the backing memory on every driver. */
        { "rounds=2,pending=2,canary=1", 2, 2, false,
                { CALL(NULL, 8, EQ, false), CALL(NULL, 0, EQ, true), CALL(NULL, 8, EQ, true) }, 3, true },
        { "rounds=1,pending=2,canary=1", 1, 2, true,
                { CALL(NULL, 0, NE, false), CALL(NULL, 8, NE, true), CALL(NULL, 0, NE, true) }, 3, true },
        { "rounds=4,pending=5,canary=1", 4, 5, false,
                { CALL("drain-stall:2", 8, EQ, false), CALL(NULL, 0, EQ, true), CALL(NULL, 8, EQ, true) }, 3, true },
    };
#undef NE
#undef EQ
#undef NONE
#undef CALL
    static const uint64_t predicate_values[2] = {0, 1};
    struct test_context_workgraph context;
    ID3D12PipelineState *cs_pso;
    ID3D12Resource *predicates;
    unsigned int i, pools;
    bool frame;
    HRESULT hr;

    workgraph_check_drain_admission();

    if (!init_workgraph_test_context(&context))
        return;
    if (!workgraph_drain_expected(context.device, &frame))
    {
        destroy_workgraph_test_context(&context);
        return;
    }

    cs_pso = create_compute_pipeline_state(context.context.device, context.default_root_uav_rs,
            drain_dispatch_dxil);
    predicates = create_upload_buffer(context.context.device, sizeof(predicate_values), predicate_values);

    /* Each case runs on the payload rings, then on the record pools. */
    for (pools = 0; pools < 2; pools++)
    {
        for (i = 0; i < ARRAY_SIZE(tests); i++)
        {
            char name[16];

            /* VKD3D_TEST_WORKGRAPH_CASE=case<i>. runs only case i. */
            sprintf(name, "case%u.", i);
            if (!workgraph_case_enabled(name))
                continue;
            vkd3d_test_set_context("Test %u, %s, pools %u", i, tests[i].limits, pools);
            workgraph_run_drain_case(&context, cs_pso, predicates, i, &tests[i], frame, pools);
        }
    }
    vkd3d_test_set_context(NULL);

    hr = ID3D12Device5_GetDeviceRemovedReason(context.device);
    ok(hr == S_OK, "Device removed, hr #%x.\n", (int)hr);
    ID3D12Resource_Release(predicates);
    ID3D12PipelineState_Release(cs_pso);
    destroy_workgraph_test_context(&context);
}

void test_workgraph_dispatch_failure(void)
{
    /* The lab flavour of the amdgpu-wddm engine reads AMDGPU_WDDM_WG_FAIL at each scratch memory allocation of a
     * DispatchGraph call. "scratch:<n>" fails allocation n of the call (counted from 0), as if the memory was
     * exhausted. The command list must then fail Close with E_OUTOFMEMORY (it is not submitted), without a crash.
     * When n is past the last allocation of the call, Close succeeds and the graph gives the correct result.
     * This runs for each dispatch mode. Set VKD3D_TEST_WORKGRAPH_FAULT_INJECTION=1 to run this test. */
    static const D3D12_NODE_ID entry_ids[] = { { u"EntryA", 0 }, { u"EntryB", 0 } };
    static const char *mode_names[] = { "CPU input", "multi CPU input", "GPU input", "multi GPU input" };
    struct workgraph_count_input inputs[3] = { { 0, 0, 3000 }, { 1, 3000, 7 }, { 0, 3100, 2000 } };
    D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS wg_reqs;
    struct test_context_workgraph context;
    D3D12_DISPATCH_GRAPH_DESC dispatch_desc;
    struct workgraph_multi_input multi;
    D3D12_NODE_CPU_INPUT cpu_inputs[3];
    D3D12_NODE_GPU_INPUT node_inputs[3];
    uint32_t expected[8], values[8];
    unsigned int failures, n, i, j;
    D3D12_PROGRAM_IDENTIFIER ident;
    ID3D12Resource *gpu_input;
    ID3D12Resource *scratch;
    ID3D12Resource *output;
    ID3D12Resource *records;
    unsigned int mode, used;
    UINT entry_index[2];
    ID3D12StateObject *pso;
    uint8_t *cpu_records;
    char fault[32];
    const char *env;
    HRESULT hr;

    env = getenv("VKD3D_TEST_WORKGRAPH_FAULT_INJECTION");
    if (!env || env[0] != '1')
    {
        skip("Set VKD3D_TEST_WORKGRAPH_FAULT_INJECTION=1 to run the fault injection test.\n");
        return;
    }

    if (!init_workgraph_test_context(&context))
        return;

    if (!workgraph_is_vkd3d_proton(context.device))
    {
        skip("Fault injection needs the amdgpu-wddm engine.\n");
        destroy_workgraph_test_context(&context);
        return;
    }

    hr = try_create_workgraph_pso(&context, multi_input_count_dxil, NULL, &pso);
    ok(hr == S_OK, "Failed to create state object, hr #%x.\n", (int)hr);
    if (!pso)
    {
        destroy_workgraph_test_context(&context);
        return;
    }
    if (!workgraph_get_program(pso, &ident, &wg_reqs, entry_index, entry_ids, ARRAY_SIZE(entry_ids)))
        goto out_pso;

    records = workgraph_create_count_records(&context, 6000, WG_COUNT_RECORD_SIZE, 1);
    cpu_records = calloc(6000, WG_COUNT_RECORD_SIZE);
    for (i = 0; i < 6000; i++)
    {
        uint32_t value = (i % 7) + 1, tail = 1;

        memcpy(cpu_records + (size_t)i * WG_COUNT_RECORD_SIZE, &value, sizeof(value));
        memcpy(cpu_records + (size_t)i * WG_COUNT_RECORD_SIZE + WG_COUNT_RECORD_SIZE - 4, &tail, sizeof(tail));
    }
    for (i = 0; i < ARRAY_SIZE(inputs); i++)
    {
        node_inputs[i].EntrypointIndex = entry_index[inputs[i].entry];
        node_inputs[i].NumRecords = inputs[i].count;
        node_inputs[i].Records.StartAddress = ID3D12Resource_GetGPUVirtualAddress(records) +
                (UINT64)inputs[i].first * WG_COUNT_RECORD_SIZE;
        node_inputs[i].Records.StrideInBytes = WG_COUNT_RECORD_SIZE;
        cpu_inputs[i].EntrypointIndex = entry_index[inputs[i].entry];
        cpu_inputs[i].NumRecords = inputs[i].count;
        cpu_inputs[i].pRecords = cpu_records + (size_t)inputs[i].first * WG_COUNT_RECORD_SIZE;
        cpu_inputs[i].RecordStrideInBytes = WG_COUNT_RECORD_SIZE;
    }
    workgraph_create_multi_input(&context, node_inputs, ARRAY_SIZE(node_inputs), ARRAY_SIZE(node_inputs), 32, &multi);
    gpu_input = create_upload_buffer(context.context.device, sizeof(node_inputs[0]), &node_inputs[0]);
    scratch = workgraph_create_backing_memory(&context, &wg_reqs);

    for (mode = 0; mode < ARRAY_SIZE(mode_names); mode++)
    {
        memset(&dispatch_desc, 0, sizeof(dispatch_desc));
        switch (mode)
        {
            case 0:
                dispatch_desc.Mode = D3D12_DISPATCH_MODE_NODE_CPU_INPUT;
                dispatch_desc.NodeCPUInput = cpu_inputs[0];
                used = 1;
                break;
            case 1:
                dispatch_desc.Mode = D3D12_DISPATCH_MODE_MULTI_NODE_CPU_INPUT;
                dispatch_desc.MultiNodeCPUInput.NumNodeInputs = ARRAY_SIZE(cpu_inputs);
                dispatch_desc.MultiNodeCPUInput.pNodeInputs = cpu_inputs;
                dispatch_desc.MultiNodeCPUInput.NodeInputStrideInBytes = sizeof(cpu_inputs[0]);
                used = ARRAY_SIZE(cpu_inputs);
                break;
            case 2:
                dispatch_desc.Mode = D3D12_DISPATCH_MODE_NODE_GPU_INPUT;
                dispatch_desc.NodeGPUInput = ID3D12Resource_GetGPUVirtualAddress(gpu_input);
                used = 1;
                break;
            default:
                dispatch_desc.Mode = D3D12_DISPATCH_MODE_MULTI_NODE_GPU_INPUT;
                dispatch_desc.MultiNodeGPUInput = multi.va;
                used = ARRAY_SIZE(node_inputs);
                break;
        }

        memset(expected, 0, sizeof(expected));
        for (i = 0; i < used; i++)
            workgraph_count_expected(&inputs[i], 1, 1, expected);

        failures = 0;
        for (n = 0; n < 256; n++)
        {
            vkd3d_test_set_context("%s, scratch:%u", mode_names[mode], n);
            output = create_default_buffer(context.context.device, 4 * 1024,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);

            snprintf(fault, sizeof(fault), "scratch:%u", n);
            workgraph_set_fault(fault);
            workgraph_record_dispatch(&context, context.context.list, &ident, scratch, wg_reqs.MinSizeInBytes,
                    output, &dispatch_desc);
            workgraph_set_fault(NULL);

            transition_resource_state(context.context.list, output,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
            hr = ID3D12GraphicsCommandList_Close(context.context.list);
            if (hr == E_OUTOFMEMORY)
            {
                failures++;
                ID3D12Resource_Release(output);
                reset_command_list(context.context.list, context.context.allocator);
                continue;
            }

            ok(hr == S_OK, "Expected S_OK or E_OUTOFMEMORY, got hr #%x.\n", (int)hr);
            /* The list is closed, so read back with a second recording. */
            exec_command_list(context.context.queue, context.context.list);
            wait_queue_idle(context.context.device, context.context.queue);
            reset_command_list(context.context.list, context.context.allocator);
            {
                struct resource_readback rb;

                get_buffer_readback_with_command_list(output, DXGI_FORMAT_R32_UINT, &rb,
                        context.context.queue, context.context.list);
                reset_command_list(context.context.list, context.context.allocator);
                for (j = 0; j < ARRAY_SIZE(values); j++)
                    values[j] = get_readback_uint(&rb, j, 0, 0);
                release_resource_readback(&rb);
            }
            for (j = 0; j < ARRAY_SIZE(values); j++)
                ok(values[j] == expected[j], "Value %u: expected %u, got %u.\n", j, expected[j], values[j]);
            ID3D12Resource_Release(output);
            break;
        }
        vkd3d_test_set_context("%s", mode_names[mode]);
        ok(failures > 0, "No allocation failed.\n");
        ok(n < 256, "The allocations did not end.\n");

        hr = ID3D12Device5_GetDeviceRemovedReason(context.device);
        ok(hr == S_OK, "Device removed, hr #%x.\n", (int)hr);
    }
    vkd3d_test_set_context(NULL);

    if (scratch)
        ID3D12Resource_Release(scratch);
    ID3D12Resource_Release(gpu_input);
    ID3D12Resource_Release(multi.buffer);
    ID3D12Resource_Release(records);
    free(cpu_records);
out_pso:
    ID3D12StateObject_Release(pso);
    destroy_workgraph_test_context(&context);
}

void test_workgraph_broadcast_input(void)
{
    D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS wg_reqs;
    struct test_context_workgraph context;
    D3D12_PROGRAM_IDENTIFIER ident;
    ID3D12StateObject *pso;

    if (!init_workgraph_test_context(&context))
        return;

    pso = create_workgraph_pso(&context, broadcast_custom_input_dxil, u"Dummy", context.default_root_uav_rs);
    check_work_graph_properties(pso, u"Dummy", u"BroadcastNode", NULL, 8, &ident, &wg_reqs);

    {
        const uint32_t records[] = { 19, 800, 400, 90 };
        struct workgraph_test_desc desc;
        memset(&desc, 0, sizeof(desc));

        desc.expected_cb = broadcast_input_expected;
        desc.mode = D3D12_DISPATCH_MODE_NODE_CPU_INPUT;
        desc.num_graph_dispatches = 1;
        desc.num_multi_instances = 1;
        desc.num_records = 2;
        desc.record_size = sizeof(records);
        desc.record_stride = 8;
        desc.records = records;
        desc.num_threads[0] = 2;
        desc.num_threads[1] = 3;
        desc.num_threads[2] = 4;

        vkd3d_test_set_context("Plain broadcast");
        execute_workgraph_test(&context, pso, &ident, &wg_reqs, &desc);
    }

    ID3D12StateObject_Release(pso);

    /* Proves that the input struct to a broadcast node is interpreted as-is, which will complicate any attempt to
     * do GPU input nodes. 1D and 2D dispatch is supported, which we'd have to massage to indirect 3D dispatch somehow.
     * Raw 16-bit packing can be used too, which complicates things even more ... */

    pso = create_workgraph_pso(&context, broadcast_custom_input_uint2_dxil, u"Dummy", context.default_root_uav_rs);
    check_work_graph_properties(pso, u"Dummy", u"BroadcastNode", NULL, 16, &ident, &wg_reqs);

    {
        const uint32_t records[] = { 19, 3, 2, 800, 400, 2, 1, 90 };
        struct workgraph_test_desc desc;
        memset(&desc, 0, sizeof(desc));

        desc.expected_cb = broadcast_input_uint2_expected;
        desc.mode = D3D12_DISPATCH_MODE_NODE_CPU_INPUT;
        desc.num_graph_dispatches = 1;
        desc.num_multi_instances = 1;
        desc.num_records = 2;
        desc.record_size = sizeof(records);
        desc.record_stride = 16;
        desc.records = records;
        desc.num_threads[0] = 2;
        desc.num_threads[1] = 3;
        desc.num_threads[2] = 4;

        vkd3d_test_set_context("uint2 broadcast");
        execute_workgraph_test(&context, pso, &ident, &wg_reqs, &desc);
    }

    ID3D12StateObject_Release(pso);

    pso = create_workgraph_pso(&context, broadcast_custom_input_uint_dxil, u"Dummy", context.default_root_uav_rs);
    check_work_graph_properties(pso, u"Dummy", u"BroadcastNode", NULL, 12, &ident, &wg_reqs);

    {
        const uint32_t records[] = { 19, 3, 800, 400, 2, 90 };
        struct workgraph_test_desc desc;
        memset(&desc, 0, sizeof(desc));

        desc.expected_cb = broadcast_input_uint_expected;
        desc.mode = D3D12_DISPATCH_MODE_NODE_CPU_INPUT;
        desc.num_graph_dispatches = 1;
        desc.num_multi_instances = 1;
        desc.num_records = 2;
        desc.record_size = sizeof(records);
        desc.record_stride = 12;
        desc.records = records;
        desc.num_threads[0] = 2;
        desc.num_threads[1] = 3;
        desc.num_threads[2] = 4;

        vkd3d_test_set_context("uint broadcast");
        execute_workgraph_test(&context, pso, &ident, &wg_reqs, &desc);
    }

    ID3D12StateObject_Release(pso);

    pso = create_workgraph_pso(&context, broadcast_custom_input_u16_2_dxil, u"Dummy", context.default_root_uav_rs);
    check_work_graph_properties(pso, u"Dummy", u"BroadcastNode", NULL, 12, &ident, &wg_reqs);

    {
        const uint32_t records[] = { 19, 3 | (2 << 16), 800, 400, 2 | (1 << 16), 90};
        struct workgraph_test_desc desc;
        memset(&desc, 0, sizeof(desc));

        desc.expected_cb = broadcast_input_uint16x2_expected;
        desc.mode = D3D12_DISPATCH_MODE_NODE_CPU_INPUT;
        desc.num_graph_dispatches = 1;
        desc.num_multi_instances = 1;
        desc.num_records = 2;
        desc.record_size = sizeof(records);
        desc.record_stride = 12;
        desc.records = records;
        desc.num_threads[0] = 2;
        desc.num_threads[1] = 3;
        desc.num_threads[2] = 4;

        vkd3d_test_set_context("uint16_t broadcast");
        execute_workgraph_test(&context, pso, &ident, &wg_reqs, &desc);
    }

    ID3D12StateObject_Release(pso);

    destroy_workgraph_test_context(&context);
    vkd3d_test_set_context(NULL);
}

void test_workgraph_thread_input(void)
{
    D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS wg_reqs;
    struct test_context_workgraph context;
    D3D12_PROGRAM_IDENTIFIER ident;
    ID3D12StateObject *pso;
    unsigned int i;

    if (!init_workgraph_test_context(&context))
        return;

    pso = create_workgraph_pso(&context, thread_custom_input_dxil, u"Dummy", context.default_root_uav_rs);
    check_work_graph_properties(pso, u"Dummy", u"ThreadNode", NULL, 8, &ident, &wg_reqs);

    {
        struct workgraph_test_desc desc;
        uint32_t records[2 * 256];
        memset(&desc, 0, sizeof(desc));

        for (i = 0; i < ARRAY_SIZE(records) / 2; i++)
        {
            records[2 * i + 0] = (i ^ 7) * 3;
            records[2 * i + 1] = i ^ 0xabcd;
        }

        desc.expected_cb = thread_input_expected;
        desc.mode = D3D12_DISPATCH_MODE_NODE_CPU_INPUT;
        desc.num_graph_dispatches = 1;
        desc.num_multi_instances = 1;
        desc.num_records = ARRAY_SIZE(records) / 2;
        desc.record_size = sizeof(records);
        desc.record_stride = 2 * sizeof(records[0]);
        desc.records = records;

        vkd3d_test_set_context("CPU");
        execute_workgraph_test(&context, pso, &ident, &wg_reqs, &desc);
        vkd3d_test_set_context("GPU");
        desc.mode = D3D12_DISPATCH_MODE_NODE_GPU_INPUT;
        execute_workgraph_test(&context, pso, &ident, &wg_reqs, &desc);
        /* amdgpu-wddm fork: the multi GPU input path copies the records of each input. */
        vkd3d_test_set_context("Multi GPU");
        desc.mode = D3D12_DISPATCH_MODE_MULTI_NODE_GPU_INPUT;
        execute_workgraph_test(&context, pso, &ident, &wg_reqs, &desc);
    }

    ID3D12StateObject_Release(pso);
    destroy_workgraph_test_context(&context);
    vkd3d_test_set_context(NULL);
}

void test_workgraph_coalesced_input(void)
{
    D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS wg_reqs;
    struct test_context_workgraph context;
    D3D12_PROGRAM_IDENTIFIER ident;
    ID3D12StateObject *pso;

    if (!init_workgraph_test_context(&context))
        return;

    pso = create_workgraph_pso(&context, coalesce_custom_input_dxil, u"Dummy", context.default_root_uav_rs);
    check_work_graph_properties(pso, u"Dummy", u"CoalesceNode", NULL, 8, &ident, &wg_reqs);

    {
        static const uint32_t records[] =
        {
            100, 50,
            150, 40,
            200, 79,
            300, 40,
            400, 30,
            490, 20,
            530, 10,
            32, 32,
        };
        struct workgraph_test_desc desc;

        memset(&desc, 0, sizeof(desc));

        desc.expected_cb = coalesced_input_expected;
        desc.mode = D3D12_DISPATCH_MODE_NODE_CPU_INPUT;
        desc.num_graph_dispatches = 1;
        desc.num_multi_instances = 1;
        desc.num_records = ARRAY_SIZE(records) / 2;
        desc.record_size = sizeof(records);
        desc.record_stride = 2 * sizeof(records[0]);
        desc.records = records;
        desc.num_threads[0] = 24;

        vkd3d_test_set_context("CPU");
        execute_workgraph_test(&context, pso, &ident, &wg_reqs, &desc);
        vkd3d_test_set_context("GPU");
        desc.mode = D3D12_DISPATCH_MODE_NODE_GPU_INPUT;
        execute_workgraph_test(&context, pso, &ident, &wg_reqs, &desc);
        /* amdgpu-wddm fork: the multi GPU input path copies the records of each input. */
        vkd3d_test_set_context("Multi GPU");
        desc.mode = D3D12_DISPATCH_MODE_MULTI_NODE_GPU_INPUT;
        execute_workgraph_test(&context, pso, &ident, &wg_reqs, &desc);
    }

    ID3D12StateObject_Release(pso);
    destroy_workgraph_test_context(&context);
    vkd3d_test_set_context(NULL);
}

static void test_workgraph_two_level_broadcast_inner(struct test_context_workgraph *context,
    ID3D12StateObject *pso)
{
    D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS wg_reqs;
    D3D12_PROGRAM_IDENTIFIER ident;
    ID3D12Resource *scratch = NULL;
    struct resource_readback rb;
    ID3D12Resource *output[2];
    unsigned i, j, k;

    struct entry_data
    {
        uint32_t grid;
        uint32_t node_idx;
        uint32_t size;
        uint32_t offset;
        uint32_t increment;
    };

    static const struct entry_data node_data[] = {
        { 2, 0, 1, 1, 1 },
        { 2, 1, 1, 3, 2 },
        { 3, 0, 3, 5, 3 },
        { 1, 1, 3, 4, 4 },
    };

    check_work_graph_properties(pso, u"Dummy", u"EntryNode", NULL, sizeof(struct entry_data), &ident, &wg_reqs);

    ID3D12GraphicsCommandList_SetComputeRootSignature(
        context->context.list, context->default_root_uav_rs);

    for (i = 0; i < ARRAY_SIZE(output); i++)
    {
        output[i] = create_default_buffer(context->context.device, 4 * 1024, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
        ID3D12GraphicsCommandList_SetComputeRootUnorderedAccessView(context->context.list, i,
            ID3D12Resource_GetGPUVirtualAddress(output[i]));
    }

    execute_workgraph_pso_simple(context, pso, &ident, &wg_reqs, node_data, sizeof(node_data[0]), ARRAY_SIZE(node_data), NULL, &scratch);

    for (i = 0; i < ARRAY_SIZE(output); i++)
    {
        uint32_t reference_output[1024];
        memset(reference_output, 0, sizeof(reference_output));

        for (j = 0; j < ARRAY_SIZE(node_data); j++)
        {
            if (node_data[j].node_idx != i)
                continue;
            for (k = 0; k < node_data[j].size * node_data[j].grid * 64; k++)
            {
                assert(k + node_data[j].offset < ARRAY_SIZE(reference_output));
                reference_output[k + node_data[j].offset] += node_data[j].increment;
            }
        }

        transition_resource_state(context->context.list, output[i], D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
        get_buffer_readback_with_command_list(output[i], DXGI_FORMAT_R32_UINT, &rb, context->context.queue, context->context.list);

        for (j = 0; j < ARRAY_SIZE(reference_output); j++)
        {
            ok(reference_output[j] == get_readback_uint(&rb, j, 0, 0),
                "Buffer %u[%u] = %u, expected %u\n", i, j, get_readback_uint(&rb, j, 0, 0), reference_output[j]);
        }

        release_resource_readback(&rb);
        reset_command_list(context->context.list, context->context.allocator);
    }

    ID3D12Resource_Release(output[0]);
    ID3D12Resource_Release(output[1]);
    if (scratch)
        ID3D12Resource_Release(scratch);
}

void test_workgraph_two_level_broadcast(void)
{
    struct test_context_workgraph context;
    ID3D12StateObject *pso[4];
    unsigned int i;

#include "shaders/workgraph/headers/two_level_broadcast.h"
#include "shaders/workgraph/headers/two_level_broadcast_node_array.h"
#include "shaders/workgraph/headers/two_level_thread.h"
#include "shaders/workgraph/headers/two_level_thread_node_array.h"

    if (!init_workgraph_test_context(&context))
        return;

    pso[0] = create_workgraph_pso(&context, two_level_broadcast_dxil, u"Dummy", context.default_root_uav_rs);
    pso[1] = create_workgraph_pso(&context, two_level_broadcast_node_array_dxil, u"Dummy", context.default_root_uav_rs);
    pso[2] = create_workgraph_pso(&context, two_level_thread_dxil, u"Dummy", context.default_root_uav_rs);
    pso[3] = create_workgraph_pso(&context, two_level_thread_node_array_dxil, u"Dummy", context.default_root_uav_rs);

    vkd3d_test_set_context("Broadcast - Node");
    test_workgraph_two_level_broadcast_inner(&context, pso[0]);
    vkd3d_test_set_context("Broadcast - NodeArray");
    test_workgraph_two_level_broadcast_inner(&context, pso[1]);
    vkd3d_test_set_context("Thread - Node");
    test_workgraph_two_level_broadcast_inner(&context, pso[2]);
    vkd3d_test_set_context("Thread - NodeArray");
    test_workgraph_two_level_broadcast_inner(&context, pso[3]);
    vkd3d_test_set_context(NULL);

    for (i = 0; i < ARRAY_SIZE(pso); i++)
        ID3D12StateObject_Release(pso[i]);
    destroy_workgraph_test_context(&context);
}

void test_workgraph_pipeline_statistics(void)
{
    D3D12_QUERY_DATA_PIPELINE_STATISTICS *cpu_stats, *gpu_stats, *stats, *baseline_stats, *loop_stats, *tail_stats;
    D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS wg_reqs;
    D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS control_reqs;
    D3D12_DISPATCH_GRAPH_DESC dispatch_desc;
    D3D12_NODE_GPU_INPUT gpu_entry;
    D3D12_NODE_GPU_INPUT *sparse_entries = NULL;
    D3D12_MULTI_NODE_GPU_INPUT sparse_header;
    D3D12_MULTI_NODE_GPU_INPUT tail_header;
    D3D12_MULTI_NODE_GPU_INPUT baseline_header;
    D3D12_SET_PROGRAM_DESC program_desc;
    D3D12_QUERY_HEAP_DESC heap_desc;
    D3D12_PROGRAM_IDENTIFIER ident;
    D3D12_PROGRAM_IDENTIFIER control_ident;
    struct test_context_workgraph context;
    struct resource_readback control_rb;
    struct resource_readback output_rb;
    struct resource_readback query_rb;
    ID3D12Resource *output_copy = NULL;
    ID3D12Resource *control_copy[5] = { NULL };
    ID3D12Resource *zero_upload = NULL;
    ID3D12Resource *query_result = NULL;
    ID3D12Resource *gpu_entry_buffer = NULL;
    ID3D12Resource *gpu_payload = NULL;
    ID3D12Resource *sparse_entries_buffer = NULL;
    ID3D12Resource *tail_entries_buffer = NULL;
    ID3D12Resource *sparse_header_buffer = NULL;
    ID3D12Resource *tail_header_buffer = NULL;
    ID3D12Resource *baseline_header_buffer = NULL;
    ID3D12Resource *control_output[5] = { NULL };
    ID3D12Resource *control_scratch = NULL;
    ID3D12Resource *scratch = NULL;
    ID3D12Resource *output[2] = { NULL };
    ID3D12QueryHeap *query_heap = NULL;
    ID3D12StateObject *control_pso;
    ID3D12StateObject *pso;
    unsigned int i, j;
    HRESULT hr;

    struct entry_data
    {
        uint32_t grid;
        uint32_t node_idx;
        uint32_t size;
        uint32_t offset;
        uint32_t increment;
    };

    static const struct entry_data entry = { 1, 0, 1, 0, 1 };
    static const uint32_t control_entry[] = { 1, 1, 1 };
    static const uint32_t zeros[1024] = { 0 };
    uint32_t baseline_words[ARRAY_SIZE(zeros)] = { 0 };
    enum { SPARSE_EMPTY_COUNT = 10000, SPARSE_INPUT_COUNT = SPARSE_EMPTY_COUNT + 2 };

#include "shaders/workgraph/headers/two_level_broadcast.h"

    if (!init_workgraph_test_context_with_type(&context, D3D12_COMMAND_LIST_TYPE_DIRECT))
        return;

    pso = create_workgraph_pso(&context, two_level_broadcast_dxil, u"Dummy", context.default_root_uav_rs);
    if (!pso)
    {
        destroy_workgraph_test_context(&context);
        return;
    }
    check_work_graph_properties(pso, u"Dummy", u"EntryNode", NULL, sizeof(entry), &ident, &wg_reqs);
    control_pso = create_workgraph_pso(&context, basic_dxil, u"Dummy", context.default_root_uav_rs);
    if (!control_pso)
    {
        ID3D12StateObject_Release(pso);
        destroy_workgraph_test_context(&context);
        return;
    }
    check_work_graph_properties(control_pso, u"Dummy", u"BroadcastNode", NULL,
            sizeof(control_entry), &control_ident, &control_reqs);

    scratch = wg_reqs.MinSizeInBytes ? create_default_buffer(context.context.device, wg_reqs.MinSizeInBytes,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON) : NULL;
    control_scratch = control_reqs.MinSizeInBytes ? create_default_buffer(context.context.device,
            control_reqs.MinSizeInBytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON) : NULL;
    ok(!wg_reqs.MinSizeInBytes || scratch != NULL, "Failed to create graph backing.\n");
    ok(!control_reqs.MinSizeInBytes || control_scratch != NULL, "Failed to create control backing.\n");
    if ((wg_reqs.MinSizeInBytes && !scratch) || (control_reqs.MinSizeInBytes && !control_scratch))
        goto out;
    for (i = 0; i < ARRAY_SIZE(output); i++)
    {
        output[i] = create_default_buffer(context.context.device, 64 * sizeof(uint32_t),
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
        ok(output[i] != NULL, "Failed to create output %u.\n", i);
        if (!output[i])
            goto out;
    }
    for (i = 0; i < ARRAY_SIZE(control_output); i++)
    {
        control_output[i] = create_default_buffer(context.context.device, sizeof(zeros),
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
        ok(control_output[i] != NULL, "Failed to create control output %u.\n", i);
        if (!control_output[i])
            goto out;
    }
    zero_upload = create_upload_buffer(context.context.device, sizeof(zeros), zeros);
    output_copy = create_readback_buffer(context.context.device, 2 * 64 * sizeof(uint32_t));
    ok(zero_upload != NULL && output_copy != NULL, "Failed to create output transfer buffers.\n");
    if (!zero_upload || !output_copy)
        goto out;
    for (i = 0; i < ARRAY_SIZE(control_copy); i++)
    {
        control_copy[i] = create_readback_buffer(context.context.device, sizeof(zeros));
        ok(control_copy[i] != NULL, "Failed to create control readback %u.\n", i);
        if (!control_copy[i])
            goto out;
    }
    query_result = create_readback_buffer(context.context.device, 6 * sizeof(*stats));
    gpu_payload = create_upload_buffer(context.context.device, sizeof(control_entry), control_entry);
    ok(query_result != NULL && gpu_payload != NULL, "Failed to create query or GPU input buffer.\n");
    if (!query_result || !gpu_payload)
        goto out;
    memset(&gpu_entry, 0, sizeof(gpu_entry));
    gpu_entry.EntrypointIndex = 0;
    gpu_entry.NumRecords = 1;
    gpu_entry.Records.StartAddress = ID3D12Resource_GetGPUVirtualAddress(gpu_payload);
    gpu_entry.Records.StrideInBytes = sizeof(control_entry);
    gpu_entry_buffer = create_upload_buffer(context.context.device, sizeof(gpu_entry), &gpu_entry);
    ok(gpu_entry_buffer != NULL, "Failed to create GPU entry buffer.\n");
    if (!gpu_entry_buffer)
        goto out;
    memset(&baseline_header, 0, sizeof(baseline_header));
    baseline_header.NumNodeInputs = 1;
    baseline_header.NodeInputs.StartAddress = ID3D12Resource_GetGPUVirtualAddress(gpu_entry_buffer);
    baseline_header.NodeInputs.StrideInBytes = sizeof(gpu_entry);
    baseline_header_buffer = create_upload_buffer(context.context.device,
            sizeof(baseline_header), &baseline_header);
    ok(baseline_header_buffer != NULL, "Failed to create baseline input header.\n");
    if (!baseline_header_buffer)
        goto out;

    /* Keep a valid record at each end. The >4096 empty inputs force the
     * level-0 admission in the PM4 loop to execute real work. The tail-only
     * copy proves that the last record executes without help from the first. */
    sparse_entries = calloc(SPARSE_INPUT_COUNT, sizeof(*sparse_entries));
    ok(sparse_entries != NULL, "OOM allocating sparse work graph inputs.\n");
    if (!sparse_entries)
        goto out;
    sparse_entries[0] = gpu_entry;
    sparse_entries[SPARSE_INPUT_COUNT - 1] = gpu_entry;
    sparse_entries_buffer = create_upload_buffer(context.context.device,
            sizeof(*sparse_entries) * SPARSE_INPUT_COUNT, sparse_entries);
    ok(sparse_entries_buffer != NULL, "Failed to create sparse input buffer.\n");
    if (!sparse_entries_buffer)
        goto out;
    memset(&sparse_entries[0], 0, sizeof(sparse_entries[0]));
    tail_entries_buffer = create_upload_buffer(context.context.device,
            sizeof(*sparse_entries) * SPARSE_INPUT_COUNT, sparse_entries);
    free(sparse_entries);
    sparse_entries = NULL;
    ok(tail_entries_buffer != NULL, "Failed to create tail-only input buffer.\n");
    if (!tail_entries_buffer)
        goto out;
    memset(&sparse_header, 0, sizeof(sparse_header));
    sparse_header.NumNodeInputs = SPARSE_INPUT_COUNT;
    sparse_header.NodeInputs.StartAddress = ID3D12Resource_GetGPUVirtualAddress(sparse_entries_buffer);
    sparse_header.NodeInputs.StrideInBytes = sizeof(gpu_entry);
    sparse_header_buffer = create_upload_buffer(context.context.device,
            sizeof(sparse_header), &sparse_header);
    ok(sparse_header_buffer != NULL, "Failed to create sparse input header.\n");
    if (!sparse_header_buffer)
        goto out;
    tail_header = sparse_header;
    tail_header.NodeInputs.StartAddress = ID3D12Resource_GetGPUVirtualAddress(tail_entries_buffer);
    tail_header_buffer = create_upload_buffer(context.context.device,
            sizeof(tail_header), &tail_header);
    ok(tail_header_buffer != NULL, "Failed to create tail-only input header.\n");
    if (!tail_header_buffer)
        goto out;

    transition_resource_state(context.context.list, output[0],
            D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
    ID3D12GraphicsCommandList_CopyBufferRegion(context.context.list, output[0], 0,
            zero_upload, 0, 64 * sizeof(uint32_t));
    transition_resource_state(context.context.list, output[0],
            D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    transition_resource_state(context.context.list, output[1],
            D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
    ID3D12GraphicsCommandList_CopyBufferRegion(context.context.list, output[1], 0,
            zero_upload, 0, 64 * sizeof(uint32_t));
    transition_resource_state(context.context.list, output[1],
            D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    for (i = 0; i < ARRAY_SIZE(control_output); i++)
    {
        transition_resource_state(context.context.list, control_output[i],
                D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
        ID3D12GraphicsCommandList_CopyBufferRegion(context.context.list, control_output[i], 0,
                zero_upload, 0, sizeof(zeros));
        transition_resource_state(context.context.list, control_output[i],
                D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    }

    memset(&heap_desc, 0, sizeof(heap_desc));
    heap_desc.Type = D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS;
    heap_desc.Count = 6;
    hr = ID3D12Device_CreateQueryHeap(context.context.device, &heap_desc,
            &IID_ID3D12QueryHeap, (void **)&query_heap);
    ok(SUCCEEDED(hr), "Failed to create a pipeline statistics query heap, hr %#x.\n", (int)hr);
    if (FAILED(hr))
        goto out;

    ID3D12GraphicsCommandList_SetComputeRootSignature(context.context.list, context.default_root_uav_rs);
    ID3D12GraphicsCommandList_SetComputeRootUnorderedAccessView(context.context.list, 0,
            ID3D12Resource_GetGPUVirtualAddress(control_output[0]));

    memset(&program_desc, 0, sizeof(program_desc));
    program_desc.Type = D3D12_PROGRAM_TYPE_WORK_GRAPH;
    program_desc.WorkGraph.ProgramIdentifier = control_ident;
    program_desc.WorkGraph.Flags = D3D12_SET_WORK_GRAPH_FLAG_INITIALIZE;
    if (control_scratch)
    {
        program_desc.WorkGraph.BackingMemory.StartAddress = ID3D12Resource_GetGPUVirtualAddress(control_scratch);
        program_desc.WorkGraph.BackingMemory.SizeInBytes = control_reqs.MinSizeInBytes;
    }
    ID3D12GraphicsCommandList10_SetProgram(context.list, &program_desc);

    memset(&dispatch_desc, 0, sizeof(dispatch_desc));
    dispatch_desc.Mode = D3D12_DISPATCH_MODE_NODE_CPU_INPUT;
    dispatch_desc.NodeCPUInput.EntrypointIndex = 0;
    dispatch_desc.NodeCPUInput.NumRecords = 1;
    dispatch_desc.NodeCPUInput.pRecords = (void *)control_entry;
    dispatch_desc.NodeCPUInput.RecordStrideInBytes = sizeof(control_entry);

    /* A one-level CPU entry has no graph scheduling pass. Its 2 * 3 * 4 threads
     * provide a same-device check of the pipeline statistics counter. */
    ID3D12GraphicsCommandList_BeginQuery(context.context.list, query_heap,
            D3D12_QUERY_TYPE_PIPELINE_STATISTICS, 0);
    ID3D12GraphicsCommandList10_DispatchGraph(context.list, &dispatch_desc);
    ID3D12GraphicsCommandList_EndQuery(context.context.list, query_heap,
            D3D12_QUERY_TYPE_PIPELINE_STATISTICS, 0);

    dispatch_desc.Mode = D3D12_DISPATCH_MODE_NODE_GPU_INPUT;
    dispatch_desc.NodeGPUInput = ID3D12Resource_GetGPUVirtualAddress(gpu_entry_buffer);
    ID3D12GraphicsCommandList_SetComputeRootUnorderedAccessView(context.context.list, 0,
            ID3D12Resource_GetGPUVirtualAddress(control_output[1]));
    ID3D12GraphicsCommandList_BeginQuery(context.context.list, query_heap,
            D3D12_QUERY_TYPE_PIPELINE_STATISTICS, 1);
    ID3D12GraphicsCommandList10_DispatchGraph(context.list, &dispatch_desc);
    ID3D12GraphicsCommandList_EndQuery(context.context.list, query_heap,
            D3D12_QUERY_TYPE_PIPELINE_STATISTICS, 1);

    for (i = 0; i < ARRAY_SIZE(output); i++)
        ID3D12GraphicsCommandList_SetComputeRootUnorderedAccessView(context.context.list, i,
                ID3D12Resource_GetGPUVirtualAddress(output[i]));

    memset(&program_desc, 0, sizeof(program_desc));
    program_desc.Type = D3D12_PROGRAM_TYPE_WORK_GRAPH;
    program_desc.WorkGraph.ProgramIdentifier = ident;
    program_desc.WorkGraph.Flags = D3D12_SET_WORK_GRAPH_FLAG_INITIALIZE;
    if (scratch)
    {
        program_desc.WorkGraph.BackingMemory.StartAddress = ID3D12Resource_GetGPUVirtualAddress(scratch);
        program_desc.WorkGraph.BackingMemory.SizeInBytes = wg_reqs.MinSizeInBytes;
    }
    ID3D12GraphicsCommandList10_SetProgram(context.list, &program_desc);

    memset(&dispatch_desc, 0, sizeof(dispatch_desc));
    dispatch_desc.Mode = D3D12_DISPATCH_MODE_NODE_CPU_INPUT;
    dispatch_desc.NodeCPUInput.EntrypointIndex = 0;
    dispatch_desc.NodeCPUInput.NumRecords = 1;
    dispatch_desc.NodeCPUInput.pRecords = (void *)&entry;
    dispatch_desc.NodeCPUInput.RecordStrideInBytes = sizeof(entry);

    /* EntryNode has 8 threads. Each thread emits one Broadcast0 record with an 8-thread grid:
     * 8 entry invocations plus 8 * 8 child invocations. Internal graph dispatches must not count. */
    ID3D12GraphicsCommandList_BeginQuery(context.context.list, query_heap,
            D3D12_QUERY_TYPE_PIPELINE_STATISTICS, 2);
    ID3D12GraphicsCommandList10_DispatchGraph(context.list, &dispatch_desc);
    ID3D12GraphicsCommandList_EndQuery(context.context.list, query_heap,
            D3D12_QUERY_TYPE_PIPELINE_STATISTICS, 2);

    ID3D12GraphicsCommandList_SetComputeRootUnorderedAccessView(context.context.list, 0,
            ID3D12Resource_GetGPUVirtualAddress(control_output[2]));
    memset(&program_desc, 0, sizeof(program_desc));
    program_desc.Type = D3D12_PROGRAM_TYPE_WORK_GRAPH;
    program_desc.WorkGraph.ProgramIdentifier = control_ident;
    program_desc.WorkGraph.Flags = D3D12_SET_WORK_GRAPH_FLAG_INITIALIZE;
    if (control_scratch)
    {
        program_desc.WorkGraph.BackingMemory.StartAddress = ID3D12Resource_GetGPUVirtualAddress(control_scratch);
        program_desc.WorkGraph.BackingMemory.SizeInBytes = control_reqs.MinSizeInBytes;
    }
    ID3D12GraphicsCommandList10_SetProgram(context.list, &program_desc);
    memset(&dispatch_desc, 0, sizeof(dispatch_desc));
    /* Same program and input mode, with no sparse tail, calibrate physical
     * application-node invocations before checking the loop case. */
    dispatch_desc.Mode = D3D12_DISPATCH_MODE_MULTI_NODE_GPU_INPUT;
    dispatch_desc.MultiNodeGPUInput = ID3D12Resource_GetGPUVirtualAddress(baseline_header_buffer);
    ID3D12GraphicsCommandList_BeginQuery(context.context.list, query_heap,
            D3D12_QUERY_TYPE_PIPELINE_STATISTICS, 3);
    ID3D12GraphicsCommandList10_DispatchGraph(context.list, &dispatch_desc);
    ID3D12GraphicsCommandList_EndQuery(context.context.list, query_heap,
            D3D12_QUERY_TYPE_PIPELINE_STATISTICS, 3);

    ID3D12GraphicsCommandList_SetComputeRootUnorderedAccessView(context.context.list, 0,
            ID3D12Resource_GetGPUVirtualAddress(control_output[3]));
    ID3D12GraphicsCommandList10_SetProgram(context.list, &program_desc);
    dispatch_desc.MultiNodeGPUInput = ID3D12Resource_GetGPUVirtualAddress(sparse_header_buffer);
    ID3D12GraphicsCommandList_BeginQuery(context.context.list, query_heap,
            D3D12_QUERY_TYPE_PIPELINE_STATISTICS, 4);
    ID3D12GraphicsCommandList10_DispatchGraph(context.list, &dispatch_desc);
    ID3D12GraphicsCommandList_EndQuery(context.context.list, query_heap,
            D3D12_QUERY_TYPE_PIPELINE_STATISTICS, 4);

    ID3D12GraphicsCommandList_SetComputeRootUnorderedAccessView(context.context.list, 0,
            ID3D12Resource_GetGPUVirtualAddress(control_output[4]));
    ID3D12GraphicsCommandList10_SetProgram(context.list, &program_desc);
    dispatch_desc.MultiNodeGPUInput = ID3D12Resource_GetGPUVirtualAddress(tail_header_buffer);
    ID3D12GraphicsCommandList_BeginQuery(context.context.list, query_heap,
            D3D12_QUERY_TYPE_PIPELINE_STATISTICS, 5);
    ID3D12GraphicsCommandList10_DispatchGraph(context.list, &dispatch_desc);
    ID3D12GraphicsCommandList_EndQuery(context.context.list, query_heap,
            D3D12_QUERY_TYPE_PIPELINE_STATISTICS, 5);
    ID3D12GraphicsCommandList_ResolveQueryData(context.context.list, query_heap,
            D3D12_QUERY_TYPE_PIPELINE_STATISTICS, 0, 6, query_result, 0);

    transition_resource_state(context.context.list, output[0],
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    ID3D12GraphicsCommandList_CopyBufferRegion(context.context.list, output_copy, 0,
            output[0], 0, 64 * sizeof(uint32_t));
    transition_resource_state(context.context.list, output[1],
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    ID3D12GraphicsCommandList_CopyBufferRegion(context.context.list, output_copy, 64 * sizeof(uint32_t),
            output[1], 0, 64 * sizeof(uint32_t));
    for (i = 0; i < ARRAY_SIZE(control_output); i++)
    {
        transition_resource_state(context.context.list, control_output[i],
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
        ID3D12GraphicsCommandList_CopyBufferRegion(context.context.list, control_copy[i], 0,
                control_output[i], 0, sizeof(zeros));
    }
    hr = ID3D12GraphicsCommandList_Close(context.context.list);
    ok(SUCCEEDED(hr), "Failed to close command list, hr %#x.\n", (int)hr);
    if (FAILED(hr))
        goto out;
    exec_command_list(context.context.queue, context.context.list);
    wait_queue_idle(context.context.device, context.context.queue);

    init_readback(&query_rb, query_result, 6 * sizeof(*stats), 6, 1, 1, 6 * sizeof(*stats));
    if (!query_rb.data)
    {
        ID3D12Resource_Release(query_rb.resource);
        goto out;
    }
    cpu_stats = get_readback_data(&query_rb, 0, 0, 0, sizeof(*stats));
    gpu_stats = get_readback_data(&query_rb, 1, 0, 0, sizeof(*stats));
    stats = get_readback_data(&query_rb, 2, 0, 0, sizeof(*stats));
    baseline_stats = get_readback_data(&query_rb, 3, 0, 0, sizeof(*stats));
    loop_stats = get_readback_data(&query_rb, 4, 0, 0, sizeof(*stats));
    tail_stats = get_readback_data(&query_rb, 5, 0, 0, sizeof(*stats));
    trace("CSInvocations: CPU %"PRIu64", GPU %"PRIu64", two-level %"PRIu64
            ", multi baseline %"PRIu64", sparse loop %"PRIu64", tail-only %"PRIu64".\n",
            cpu_stats->CSInvocations, gpu_stats->CSInvocations, stats->CSInvocations,
            baseline_stats->CSInvocations, loop_stats->CSInvocations, tail_stats->CSInvocations);
    ok(cpu_stats->CSInvocations == 24, "CPU input got %"PRIu64" invocations, expected 24.\n",
            cpu_stats->CSInvocations);
    ok(gpu_stats->CSInvocations == 24, "GPU input got %"PRIu64" invocations, expected 24.\n",
            gpu_stats->CSInvocations);
    ok(stats->CSInvocations == 72, "Two-level graph got %"PRIu64" invocations, expected 72.\n",
            stats->CSInvocations);
    ok(baseline_stats->CSInvocations >= 24,
            "Multi-GPU baseline got %"PRIu64" invocations, expected at least 24.\n",
            baseline_stats->CSInvocations);
    ok(baseline_stats->CSInvocations <= UINT64_MAX / 2,
            "Multi-GPU baseline got %"PRIu64" invocations, too large for the sparse comparison.\n",
            baseline_stats->CSInvocations);
    if (baseline_stats->CSInvocations <= UINT64_MAX / 2)
        ok(loop_stats->CSInvocations == 2 * baseline_stats->CSInvocations,
                "Sparse loop got %"PRIu64" invocations, expected twice baseline %"PRIu64".\n",
                loop_stats->CSInvocations, baseline_stats->CSInvocations);
    ok(tail_stats->CSInvocations == baseline_stats->CSInvocations,
            "Tail-only loop got %"PRIu64" invocations, expected baseline %"PRIu64".\n",
            tail_stats->CSInvocations, baseline_stats->CSInvocations);
    release_resource_readback(&query_rb);

    for (i = 0; i < ARRAY_SIZE(control_copy); i++)
    {
        init_readback(&control_rb, control_copy[i], sizeof(zeros), ARRAY_SIZE(zeros), 1, 1, sizeof(zeros));
        if (!control_rb.data)
        {
            ID3D12Resource_Release(control_rb.resource);
            goto out;
        }
        for (j = 0; j < ARRAY_SIZE(zeros); j++)
        {
            unsigned int expected = j % 10 < 2 && (j / 10) % 10 < 3 && j / 100 < 4 ?
                    (i == 3 ? 2 : 1) : 0;
            unsigned int actual = get_readback_uint(&control_rb, j, 0, 0);
            ok(actual == expected,
                    "Control %u output[%u]: got %u, expected %u.\n",
                    i, j, actual, expected);
            if (i == 2)
                baseline_words[j] = actual;
            else if (i == 4)
                ok(actual == baseline_words[j],
                        "Tail-only output[%u]: got %u, baseline %u.\n",
                        j, actual, baseline_words[j]);
        }
        release_resource_readback(&control_rb);
    }

    init_readback(&output_rb, output_copy, 2 * 64 * sizeof(uint32_t), 128, 1, 1, 128 * sizeof(uint32_t));
    if (!output_rb.data)
    {
        ID3D12Resource_Release(output_rb.resource);
        goto out;
    }
    for (i = 0; i < 64; i++)
    {
        ok(get_readback_uint(&output_rb, i, 0, 0) == 1,
                "Output[%u]: got %u, expected 1.\n", i, get_readback_uint(&output_rb, i, 0, 0));
        ok(get_readback_uint(&output_rb, 64 + i, 0, 0) == 0,
                "Inactive output[%u]: got %u, expected 0.\n", i,
                get_readback_uint(&output_rb, 64 + i, 0, 0));
    }
    release_resource_readback(&output_rb);

out:
    if (query_heap)
        ID3D12QueryHeap_Release(query_heap);
    if (output_copy)
        ID3D12Resource_Release(output_copy);
    for (i = 0; i < ARRAY_SIZE(control_copy); i++)
        if (control_copy[i])
            ID3D12Resource_Release(control_copy[i]);
    if (zero_upload)
        ID3D12Resource_Release(zero_upload);
    if (query_result)
        ID3D12Resource_Release(query_result);
    if (gpu_entry_buffer)
        ID3D12Resource_Release(gpu_entry_buffer);
    if (gpu_payload)
        ID3D12Resource_Release(gpu_payload);
    if (sparse_header_buffer)
        ID3D12Resource_Release(sparse_header_buffer);
    if (tail_header_buffer)
        ID3D12Resource_Release(tail_header_buffer);
    if (baseline_header_buffer)
        ID3D12Resource_Release(baseline_header_buffer);
    if (sparse_entries_buffer)
        ID3D12Resource_Release(sparse_entries_buffer);
    if (tail_entries_buffer)
        ID3D12Resource_Release(tail_entries_buffer);
    free(sparse_entries);
    for (i = 0; i < ARRAY_SIZE(output); i++)
        if (output[i])
            ID3D12Resource_Release(output[i]);
    for (i = 0; i < ARRAY_SIZE(control_output); i++)
        if (control_output[i])
            ID3D12Resource_Release(control_output[i]);
    if (scratch)
        ID3D12Resource_Release(scratch);
    if (control_scratch)
        ID3D12Resource_Release(control_scratch);
    ID3D12StateObject_Release(control_pso);
    ID3D12StateObject_Release(pso);
    destroy_workgraph_test_context(&context);
}

void test_workgraph_pipeline_statistics_exact(void)
{
    D3D12_QUERY_DATA_PIPELINE_STATISTICS *stats;
    D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS reqs[2];
    D3D12_DISPATCH_GRAPH_DESC dispatch_desc = {0};
    D3D12_SET_PROGRAM_DESC program_desc = {0};
    D3D12_QUERY_HEAP_DESC heap_desc = {0};
    D3D12_PROGRAM_IDENTIFIER ident[2];
    struct test_context_workgraph context;
    struct resource_readback rb;
    ID3D12Resource *output[2] = { NULL };
    ID3D12Resource *scratch[2] = { NULL };
    ID3D12Resource *output_copy = NULL;
    ID3D12Resource *query_result = NULL;
    ID3D12Resource *zero_upload = NULL;
    ID3D12QueryHeap *query_heap = NULL;
    ID3D12StateObject *pso[2] = { NULL };
    static const uint32_t input[] = { 1, 1, 1 };
    static const uint32_t zeros[128] = { 0 };
    static const uint64_t expected_invocations[] = { 24, 72 };
    uint32_t actual, expected;
    unsigned int i, j;
    HRESULT hr;

#include "shaders/workgraph/headers/exact_one.h"
#include "shaders/workgraph/headers/exact_two.h"

    if (!init_workgraph_test_context_with_type(&context, D3D12_COMMAND_LIST_TYPE_DIRECT))
        return;

    pso[0] = create_workgraph_pso(&context, exact_one_dxil, u"Dummy", context.default_root_uav_rs);
    pso[1] = create_workgraph_pso(&context, exact_two_dxil, u"Dummy", context.default_root_uav_rs);
    if (!pso[0] || !pso[1])
        goto out;
    check_work_graph_properties(pso[0], u"Dummy", u"ExactOne", NULL,
            sizeof(input), &ident[0], &reqs[0]);
    check_work_graph_properties(pso[1], u"Dummy", u"ExactEntry", NULL,
            sizeof(input), &ident[1], &reqs[1]);

    for (i = 0; i < ARRAY_SIZE(pso); i++)
    {
        if (reqs[i].MinSizeInBytes)
            scratch[i] = create_default_buffer(context.context.device, reqs[i].MinSizeInBytes,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
        ok(!reqs[i].MinSizeInBytes || scratch[i] != NULL, "Failed to create graph %u backing.\n", i);
        if (reqs[i].MinSizeInBytes && !scratch[i])
            goto out;

        output[i] = create_default_buffer(context.context.device, sizeof(zeros),
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
        ok(output[i] != NULL, "Failed to create graph %u output.\n", i);
        if (!output[i])
            goto out;
    }
    zero_upload = create_upload_buffer(context.context.device, sizeof(zeros), zeros);
    output_copy = create_readback_buffer(context.context.device, 2 * sizeof(zeros));
    query_result = create_readback_buffer(context.context.device, 2 * sizeof(*stats));
    ok(zero_upload && output_copy && query_result, "Failed to create transfer buffers.\n");
    if (!zero_upload || !output_copy || !query_result)
        goto out;

    for (i = 0; i < ARRAY_SIZE(output); i++)
    {
        transition_resource_state(context.context.list, output[i],
                D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
        ID3D12GraphicsCommandList_CopyBufferRegion(context.context.list, output[i], 0,
                zero_upload, 0, sizeof(zeros));
        transition_resource_state(context.context.list, output[i],
                D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    }

    heap_desc.Type = D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS;
    heap_desc.Count = ARRAY_SIZE(pso);
    hr = ID3D12Device_CreateQueryHeap(context.context.device, &heap_desc,
            &IID_ID3D12QueryHeap, (void **)&query_heap);
    ok(SUCCEEDED(hr), "Failed to create query heap, hr %#x.\n", (int)hr);
    if (FAILED(hr))
        goto out;

    dispatch_desc.Mode = D3D12_DISPATCH_MODE_NODE_CPU_INPUT;
    dispatch_desc.NodeCPUInput.EntrypointIndex = 0;
    dispatch_desc.NodeCPUInput.NumRecords = 1;
    dispatch_desc.NodeCPUInput.pRecords = (void *)input;
    dispatch_desc.NodeCPUInput.RecordStrideInBytes = sizeof(input);
    ID3D12GraphicsCommandList_SetComputeRootSignature(context.context.list, context.default_root_uav_rs);
    program_desc.Type = D3D12_PROGRAM_TYPE_WORK_GRAPH;
    for (i = 0; i < ARRAY_SIZE(pso); i++)
    {
        ID3D12GraphicsCommandList_SetComputeRootUnorderedAccessView(context.context.list, 0,
                ID3D12Resource_GetGPUVirtualAddress(output[i]));
        program_desc.WorkGraph.ProgramIdentifier = ident[i];
        program_desc.WorkGraph.Flags = D3D12_SET_WORK_GRAPH_FLAG_INITIALIZE;
        program_desc.WorkGraph.BackingMemory.StartAddress = scratch[i] ?
                ID3D12Resource_GetGPUVirtualAddress(scratch[i]) : 0;
        program_desc.WorkGraph.BackingMemory.SizeInBytes = reqs[i].MinSizeInBytes;
        ID3D12GraphicsCommandList10_SetProgram(context.list, &program_desc);
        ID3D12GraphicsCommandList_BeginQuery(context.context.list, query_heap,
                D3D12_QUERY_TYPE_PIPELINE_STATISTICS, i);
        ID3D12GraphicsCommandList10_DispatchGraph(context.list, &dispatch_desc);
        ID3D12GraphicsCommandList_EndQuery(context.context.list, query_heap,
                D3D12_QUERY_TYPE_PIPELINE_STATISTICS, i);
    }
    ID3D12GraphicsCommandList_ResolveQueryData(context.context.list, query_heap,
            D3D12_QUERY_TYPE_PIPELINE_STATISTICS, 0, ARRAY_SIZE(pso), query_result, 0);
    for (i = 0; i < ARRAY_SIZE(output); i++)
    {
        transition_resource_state(context.context.list, output[i],
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
        ID3D12GraphicsCommandList_CopyBufferRegion(context.context.list, output_copy,
                i * sizeof(zeros), output[i], 0, sizeof(zeros));
    }
    hr = ID3D12GraphicsCommandList_Close(context.context.list);
    ok(SUCCEEDED(hr), "Failed to close command list, hr %#x.\n", (int)hr);
    if (FAILED(hr))
        goto out;
    exec_command_list(context.context.queue, context.context.list);
    wait_queue_idle(context.context.device, context.context.queue);

    init_readback(&rb, query_result, 2 * sizeof(*stats), 2, 1, 1, 2 * sizeof(*stats));
    if (!rb.data)
    {
        ID3D12Resource_Release(rb.resource);
        goto out;
    }
    for (i = 0; i < ARRAY_SIZE(pso); i++)
    {
        stats = get_readback_data(&rb, i, 0, 0, sizeof(*stats));
        ok(stats->CSInvocations == expected_invocations[i],
                "Exact graph %u got %"PRIu64" invocations, expected %"PRIu64".\n",
                i, stats->CSInvocations, expected_invocations[i]);
    }
    release_resource_readback(&rb);

    init_readback(&rb, output_copy, 2 * sizeof(zeros), 2 * ARRAY_SIZE(zeros), 1, 1, 2 * sizeof(zeros));
    if (!rb.data)
    {
        ID3D12Resource_Release(rb.resource);
        goto out;
    }
    for (i = 0; i < ARRAY_SIZE(output); i++)
    {
        for (j = 0; j < ARRAY_SIZE(zeros); j++)
        {
            expected = j < expected_invocations[i] ? 1 : 0;
            actual = get_readback_uint(&rb, i * ARRAY_SIZE(zeros) + j, 0, 0);
            ok(actual == expected, "Exact graph %u output[%u]: got %u, expected %u.\n",
                    i, j, actual, expected);
        }
    }
    release_resource_readback(&rb);

out:
    if (query_heap)
        ID3D12QueryHeap_Release(query_heap);
    if (query_result)
        ID3D12Resource_Release(query_result);
    if (output_copy)
        ID3D12Resource_Release(output_copy);
    if (zero_upload)
        ID3D12Resource_Release(zero_upload);
    for (i = 0; i < ARRAY_SIZE(pso); i++)
    {
        if (output[i])
            ID3D12Resource_Release(output[i]);
        if (scratch[i])
            ID3D12Resource_Release(scratch[i]);
        if (pso[i])
            ID3D12StateObject_Release(pso[i]);
    }
    destroy_workgraph_test_context(&context);
}

void test_workgraph_two_level_empty(void)
{
    D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS wg_reqs;
    struct test_context_workgraph context;
    D3D12_PROGRAM_IDENTIFIER ident;
    ID3D12Resource *scratch = NULL;
    struct resource_readback rb;
    ID3D12StateObject *pso;
    ID3D12Resource *output;
    unsigned i;

#include "shaders/workgraph/headers/two_level_empty_node.h"

    if (!init_workgraph_test_context(&context))
        return;

    pso = create_workgraph_pso(&context, two_level_empty_node_dxil, u"Dummy", context.default_root_uav_rs);

    check_work_graph_properties(pso, u"Dummy", u"EntryNode", NULL, 0, &ident, &wg_reqs);

    ID3D12GraphicsCommandList_SetComputeRootSignature(context.context.list, context.default_root_uav_rs);
    output = create_default_buffer(context.context.device, 4 * 1024, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
    ID3D12GraphicsCommandList_SetComputeRootUnorderedAccessView(context.context.list, 0, ID3D12Resource_GetGPUVirtualAddress(output));

    execute_workgraph_pso_simple(&context, pso, &ident, &wg_reqs, NULL, 0, 1, NULL, &scratch);

    transition_resource_state(context.context.list, output, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    get_buffer_readback_with_command_list(output, DXGI_FORMAT_R32_UINT, &rb, context.context.queue, context.context.list);

    {
        static const uint32_t reference[16] = { 5, 5, 4, 6, 4, 6, 3, 2, 3, 2, 9, 7, 9, 7 };

        for (i = 0; i < ARRAY_SIZE(reference); i++)
        {
            uint32_t value = get_readback_uint(&rb, i, 0, 0);
            ok(value == reference[i], "Value %u: expected %u, got %u.\n", i, reference[i], value);
        }
    }

    release_resource_readback(&rb);
    if (scratch)
        ID3D12Resource_Release(scratch);
    ID3D12Resource_Release(output);
    ID3D12StateObject_Release(pso);
    destroy_workgraph_test_context(&context);
}

void test_workgraph_basic_recursion(void)
{
    D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS wg_reqs;
    struct test_context_workgraph context;
    D3D12_PROGRAM_IDENTIFIER ident;
    ID3D12Resource *scratch = NULL;
    struct resource_readback rb;
    ID3D12StateObject *pso;
    ID3D12Resource *output;
    unsigned i;

#include "shaders/workgraph/headers/basic_recursion.h"

    if (!init_workgraph_test_context(&context))
        return;

    pso = create_workgraph_pso(&context, basic_recursion_dxil, u"Dummy", context.default_root_uav_rs);

    check_work_graph_properties(pso, u"Dummy", u"EntryNode", NULL, 0, &ident, &wg_reqs);

    ID3D12GraphicsCommandList_SetComputeRootSignature(context.context.list, context.default_root_uav_rs);
    output = create_default_buffer(context.context.device, 4 * 1024, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
    ID3D12GraphicsCommandList_SetComputeRootUnorderedAccessView(context.context.list, 0, ID3D12Resource_GetGPUVirtualAddress(output));

    execute_workgraph_pso_simple(&context, pso, &ident, &wg_reqs, NULL, 0, 1, NULL, &scratch);

    transition_resource_state(context.context.list, output, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    get_buffer_readback_with_command_list(output, DXGI_FORMAT_R32_UINT, &rb, context.context.queue, context.context.list);

    {
        static const uint32_t reference[64] = { 0, 7, 13, 17, 25, 34, 46, 59, 71, 76, 68, 47, 23, 7, 1 };

        for (i = 0; i < ARRAY_SIZE(reference); i++)
        {
            uint32_t value = get_readback_uint(&rb, i, 0, 0);
            ok(value == reference[i], "Value %u: expected %u, got %u.\n", i, reference[i], value);
        }
    }

    release_resource_readback(&rb);
    if (scratch)
        ID3D12Resource_Release(scratch);
    ID3D12Resource_Release(output);
    ID3D12StateObject_Release(pso);
    destroy_workgraph_test_context(&context);
}

void test_workgraph_cross_group_sharing(void)
{
    D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS wg_reqs;
    struct test_context_workgraph context;
    D3D12_PROGRAM_IDENTIFIER ident;
    ID3D12Resource *scratch = NULL;
    struct resource_readback rb;
    ID3D12StateObject *pso;
    ID3D12Resource *output;
    unsigned i;

#include "shaders/workgraph/headers/cross_group_sharing.h"

    if (!init_workgraph_test_context(&context))
        return;

    pso = create_workgraph_pso(&context, cross_group_sharing_dxil, u"Dummy", context.default_root_uav_rs);

    check_work_graph_properties(pso, u"Dummy", u"EntryNode", NULL, 0, &ident, &wg_reqs);

    ID3D12GraphicsCommandList_SetComputeRootSignature(context.context.list, context.default_root_uav_rs);
    output = create_default_buffer(context.context.device, 4 * 1024, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
    ID3D12GraphicsCommandList_SetComputeRootUnorderedAccessView(context.context.list, 0, ID3D12Resource_GetGPUVirtualAddress(output));

    execute_workgraph_pso_simple(&context, pso, &ident, &wg_reqs, NULL, 0, 1, NULL, &scratch);

    transition_resource_state(context.context.list, output, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    get_buffer_readback_with_command_list(output, DXGI_FORMAT_R32_UINT, &rb, context.context.queue, context.context.list);

    {
        static const uint32_t reference[4] = { 512 * 64 + 9, 256 * 64 + 11 };

        for (i = 0; i < ARRAY_SIZE(reference) * 64; i++)
        {
            uint32_t value = get_readback_uint(&rb, i, 0, 0);
            ok(value == reference[i / 64], "Value %u: expected %u, got %u.\n", i, reference[i / 64], value);
        }
    }

    release_resource_readback(&rb);
    if (scratch)
        ID3D12Resource_Release(scratch);
    ID3D12Resource_Release(output);
    ID3D12StateObject_Release(pso);
    destroy_workgraph_test_context(&context);
}

void test_workgraph_shared_inputs(void)
{
    D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS wg_reqs;
    struct test_context_workgraph context;
    D3D12_PROGRAM_IDENTIFIER ident;
    ID3D12Resource *scratch = NULL;
    struct resource_readback rb;
    ID3D12StateObject *pso;
    ID3D12Resource *output;
    unsigned i;

#include "shaders/workgraph/headers/shared_inputs.h"

    if (!init_workgraph_test_context(&context))
        return;

    pso = create_workgraph_pso(&context, shared_inputs_dxil, u"Dummy", context.default_root_uav_rs);

    check_work_graph_properties(pso, u"Dummy", u"EntryNode", NULL, 0, &ident, &wg_reqs);

    ID3D12GraphicsCommandList_SetComputeRootSignature(context.context.list, context.default_root_uav_rs);
    output = create_default_buffer(context.context.device, 4 * 1024, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
    ID3D12GraphicsCommandList_SetComputeRootUnorderedAccessView(context.context.list, 0, ID3D12Resource_GetGPUVirtualAddress(output));

    execute_workgraph_pso_simple(&context, pso, &ident, &wg_reqs, NULL, 0, 1, NULL, &scratch);

    transition_resource_state(context.context.list, output, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    get_buffer_readback_with_command_list(output, DXGI_FORMAT_R32_UINT, &rb, context.context.queue, context.context.list);

    {
        static const uint32_t reference[4] = { 512 * 9, 256 * 9 };

        for (i = 0; i < ARRAY_SIZE(reference) * 64; i++)
        {
            uint32_t value = get_readback_uint(&rb, i, 0, 0);
            ok(value == reference[i / 64], "Value %u: expected %u, got %u.\n", i, reference[i / 64], value);
        }
    }

    release_resource_readback(&rb);
    if (scratch)
        ID3D12Resource_Release(scratch);
    ID3D12Resource_Release(output);
    ID3D12StateObject_Release(pso);
    destroy_workgraph_test_context(&context);
}

void test_workgraph_local_root_signature(void)
{
    D3D12_GPU_VIRTUAL_ADDRESS_RANGE_AND_STRIDE local_table;
    D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS wg_reqs;
    struct test_context_workgraph context;
    D3D12_PROGRAM_IDENTIFIER ident;
    ID3D12Resource *scratch = NULL;
    struct resource_readback rb;
    ID3D12StateObject *pso;
    ID3D12Resource *output;
    ID3D12Resource *local;

#include "shaders/workgraph/headers/local_root_signature.h"

    struct
    {
        D3D12_GPU_VIRTUAL_ADDRESS va;
        uint32_t const0;
        uint32_t const1;
    } local_data[] = {
        { 0, 30, 20 },
        { 0, 40, 50 },
    };

    if (!init_workgraph_test_context(&context))
        return;

    pso = create_workgraph_pso(&context, local_root_signature_dxil, u"Dummy", context.default_root_uav_rs);

    check_work_graph_properties(pso, u"Dummy", u"EntryNode", NULL, 0, &ident, &wg_reqs);

    ID3D12GraphicsCommandList_SetComputeRootSignature(context.context.list, context.default_root_uav_rs);
    output = create_default_buffer(context.context.device, 4 * 1024, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
    ID3D12GraphicsCommandList_SetComputeRootUnorderedAccessView(context.context.list, 0, ID3D12Resource_GetGPUVirtualAddress(output));

    local_data[0].va = ID3D12Resource_GetGPUVirtualAddress(output);
    local_data[1].va = local_data[0].va;
    local = create_upload_buffer(context.context.device, sizeof(local_data), local_data);

    local_table.StartAddress = ID3D12Resource_GetGPUVirtualAddress(local);
    local_table.StrideInBytes = sizeof(local_data[0]);
    local_table.SizeInBytes = sizeof(local_data);
    execute_workgraph_pso_simple(&context, pso, &ident, &wg_reqs, NULL, 0, 1, &local_table, &scratch);

    transition_resource_state(context.context.list, output, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    get_buffer_readback_with_command_list(output, DXGI_FORMAT_R32_UINT, &rb, context.context.queue, context.context.list);

    {
        uint32_t value0 = get_readback_uint(&rb, local_data[0].const0, 0, 0);
        uint32_t value1 = get_readback_uint(&rb, local_data[1].const1, 0, 0);
        ok(value0 == local_data[0].const1 * 30, "Expected %u, got %u\n", local_data[0].const1 * 30, value0);
        ok(value1 == local_data[1].const0 * 60, "Expected %u, got %u\n", local_data[1].const0 * 60, value1);
    }

    release_resource_readback(&rb);
    if (scratch)
        ID3D12Resource_Release(scratch);
    ID3D12Resource_Release(output);
    ID3D12Resource_Release(local);
    ID3D12StateObject_Release(pso);
    destroy_workgraph_test_context(&context);
}

/* One output declaration of a producer, from the HLSL source of the graph. */
struct workgraph_pool_decl
{
    unsigned int pool; /* The level of the producer + 1. */
    unsigned int producer; /* The outputs of one producer add up. */
    bool thread; /* The producer is a thread launch node: one item is a wave of up to 64 threads. */
    uint32_t max_records; /* MaxRecords, or the shared budget for MaxRecordsSharedWith. */
    uint32_t record_size; /* The largest record of its targets, 0 for an empty node. */
    unsigned int shares; /* 1 + the index of the declaration whose budget it shares (MaxRecordsSharedWith), or 0. */
    uint32_t items; /* The work items of one input record of the producer: its grid if it broadcasts, else 1. */
    unsigned int input_of; /* 1 + the producer whose input record this producer shares (NodeShareInputOf), or 0. */
};

#define WG_POOL_MAX_DECLS 8

struct workgraph_pool_graph
{
    const char *name;
    const D3D12_SHADER_BYTECODE *code;
    unsigned int levels;
    struct workgraph_pool_decl decls[WG_POOL_MAX_DECLS];
    unsigned int decl_count;
};

static const unsigned int workgraph_pool_unit[WG_POOL_COMPONENTS] = { 1, 8, 4 };
static const unsigned int workgraph_pool_alignment[WG_POOL_COMPONENTS] = { 16, 8, 4 };

/* W and the record bound of each pool from the declarations. With exact true, a MaxRecordsSharedWith set is charged
 * once, with its budget and the largest record of the set (the spec bound). With exact false, the engine's rule: the
 * shader metadata does not say which declarations share a budget, so each declaration is charged on its own, and a
 * shared one with the largest MaxRecords of its producer. records and stride, if not 0, replace MaxRecords of each
 * declaration and the record size of each declaration with a payload (the pool_records and pool_stride hooks). An
 * empty record is not stored, but the node output allocator charges it 4 bytes of the payload capacity, and the
 * distributor gives it an unrolled offset. The bound of a pool is the largest demand of one input record of its
 * producers: W x items of the producer plus W x items of each producer that shares that input record, because a
 * record is admitted with all its groups and all its readers. */
static void workgraph_pool_oracle(const struct workgraph_pool_graph *graph, bool exact, uint32_t records_hook,
        uint32_t stride_hook, uint64_t w[WG_POOL_LEVELS][WG_POOL_COMPONENTS],
        uint64_t bound[WG_POOL_LEVELS][WG_POOL_COMPONENTS])
{
    uint64_t demand[WG_POOL_MAX_DECLS][WG_POOL_COMPONENTS], item[WG_POOL_COMPONENTS], payload, records, stride;
    unsigned int producer, i, j, c, pool, pools[WG_POOL_MAX_DECLS], input_of[WG_POOL_MAX_DECLS];
    uint64_t group[WG_POOL_MAX_DECLS][WG_POOL_COMPONENTS], largest, items;
    unsigned int group_pool[WG_POOL_MAX_DECLS];
    const struct workgraph_pool_decl *decl, *other;
    bool found;

    memset(w, 0, sizeof(uint64_t) * WG_POOL_LEVELS * WG_POOL_COMPONENTS);
    memset(bound, 0, sizeof(uint64_t) * WG_POOL_LEVELS * WG_POOL_COMPONENTS);
    memset(demand, 0, sizeof(demand));
    memset(pools, 0, sizeof(pools));
    memset(input_of, 0, sizeof(input_of));
    for (producer = 0; producer < WG_POOL_MAX_DECLS; producer++)
    {
        memset(item, 0, sizeof(item));
        found = false;
        pool = 0;
        largest = 0;
        items = 1;
        for (i = 0; i < graph->decl_count; i++)
            if (graph->decls[i].producer == producer && !graph->decls[i].shares)
                largest = max(largest, graph->decls[i].max_records);

        for (i = 0; i < graph->decl_count; i++)
        {
            decl = &graph->decls[i];
            if (decl->producer != producer)
                continue;
            found = true;
            pool = decl->pool;
            items = decl->items;
            input_of[producer] = decl->input_of;
            if (exact && decl->shares)
                continue;
            records = decl->shares ? largest : decl->max_records;
            stride = (decl->record_size + 15) & ~15u;
            if (exact)
            {
                for (j = 0; j < graph->decl_count; j++)
                {
                    other = &graph->decls[j];
                    if (other->shares == i + 1)
                        stride = max(stride, (other->record_size + 15) & ~15u);
                }
            }
            if (records_hook)
                records = records_hook;
            if (stride_hook && stride)
                stride = ((uint64_t)stride_hook + 15) & ~(uint64_t)15;
            payload = records * (stride ? stride : 4);
            if (decl->thread)
            {
                payload *= 64;
                records *= 64;
            }
            item[WG_POOL_PAYLOAD] += payload;
            item[WG_POOL_OFFSETS] += records;
            if (stride)
                item[WG_POOL_ENTRIES] += records;
        }
        if (!found)
            continue;
        pools[producer] = pool;
        for (c = 0; c < WG_POOL_COMPONENTS; c++)
        {
            w[pool][c] = max(w[pool][c], item[c]);
            demand[producer][c] = item[c] * items;
        }
    }

    /* The readers of one input record: the producer that owns it and the producers that share it. A reader without
     * outputs has no declaration and adds nothing. */
    memset(group, 0, sizeof(group));
    memset(group_pool, 0, sizeof(group_pool));
    for (producer = 0; producer < WG_POOL_MAX_DECLS; producer++)
    {
        if (!pools[producer])
            continue;
        j = input_of[producer] ? input_of[producer] - 1 : producer;
        group_pool[j] = pools[producer];
        for (c = 0; c < WG_POOL_COMPONENTS; c++)
            group[j][c] += demand[producer][c];
    }
    for (j = 0; j < WG_POOL_MAX_DECLS; j++)
        for (c = 0; group_pool[j] && c < WG_POOL_COMPONENTS; c++)
            bound[group_pool[j]][c] = max(bound[group_pool[j]][c], group[j][c]);
}

/* Checks one region: aligned, at or after *end, inside used bytes. */
static bool workgraph_check_pool_region(const struct workgraph_pool_region *region, uint64_t alignment, uint64_t used,
        uint64_t *end, const char *what)
{
    bool valid = !(region->offset % alignment) && region->offset >= *end && region->offset <= used &&
            region->size <= used - region->offset;

    ok(valid, "%s at %#"PRIx64", %#"PRIx64" bytes: not aligned, overlapping or outside %#"PRIx64" bytes.\n", what,
            region->offset, region->size, used);
    if (valid)
        *end = region->offset + region->size;
    return valid;
}

#define WG_POOL_REGIONS (2 + 2 * (WG_POOL_LEVELS - 1))

/* The regions that get a part of the arena, with the isolated size of each from W: the packed entries and the
 * unrolled offsets (the largest W of the pools), then the payload of each pool half (W rounded up to 16 bytes). */
static unsigned int workgraph_pool_regions(const struct workgraph_pool_graph *graph,
        const struct workgraph_pool_layout *layout, const uint64_t w[WG_POOL_LEVELS][WG_POOL_COMPONENTS],
        const struct workgraph_pool_region **regions, uint64_t *isolated)
{
    unsigned int level, half, count = 2;

    regions[0] = &layout->entries;
    regions[1] = &layout->offsets;
    isolated[0] = isolated[1] = 0;
    for (level = 1; level < graph->levels; level++)
    {
        isolated[0] = max(isolated[0], w[level][WG_POOL_ENTRIES] * workgraph_pool_unit[WG_POOL_ENTRIES]);
        isolated[1] = max(isolated[1], w[level][WG_POOL_OFFSETS] * workgraph_pool_unit[WG_POOL_OFFSETS]);
        for (half = 0; half < 2; half++)
        {
            regions[count] = &layout->payload[level][half];
            isolated[count++] = (w[level][WG_POOL_PAYLOAD] + 15) & ~(uint64_t)15;
        }
    }
    /* The unrolled offsets hold at least one record for each 4 bytes of a payload half of pool 1: the entry level
     * is not throttled. */
    if (graph->levels > 1)
        isolated[1] = max(isolated[1], (w[1][WG_POOL_PAYLOAD] + 15) & ~(uint64_t)15);
    return count;
}

/* Min from W, independently of the layouts of the engine: the fixed bookkeeping at 0, the packed entries and the
 * unrolled offsets with the largest W of the pools (the offsets also at least a payload half of pool 1), the
 * empty-record state (no size yet), the payload of each pool half with W rounded up to 16 bytes and its sink, then the
 * staging range at a multiple of 16 bytes, all rounded up to the
 * 64 KiB granularity of the backing memory. */
static uint64_t workgraph_pool_min(const struct workgraph_pool_graph *graph, const struct workgraph_pools *pools,
        const uint64_t w[WG_POOL_LEVELS][WG_POOL_COMPONENTS])
{
    uint64_t cursor, entries = 0, offsets = 0;
    unsigned int level, half;

    for (level = 1; level < graph->levels; level++)
    {
        entries = max(entries, w[level][WG_POOL_ENTRIES] * 8);
        offsets = max(offsets, w[level][WG_POOL_OFFSETS] * 4);
    }
    if (graph->levels > 1)
        offsets = max(offsets, (w[1][WG_POOL_PAYLOAD] + 15) & ~(uint64_t)15);
    cursor = pools->fixed_size;
    cursor = ((cursor + 7) & ~(uint64_t)7) + entries;
    cursor = ((cursor + 3) & ~(uint64_t)3) + offsets;
    cursor = (cursor + 15) & ~(uint64_t)15;
    for (level = 1; level < graph->levels; level++)
    {
        for (half = 0; half < 2; half++)
        {
            cursor = ((cursor + 15) & ~(uint64_t)15) + ((w[level][WG_POOL_PAYLOAD] + 15) & ~(uint64_t)15);
            cursor = ((cursor + 15) & ~(uint64_t)15) + pools->sink_size;
        }
    }
    cursor = ((cursor + 15) & ~(uint64_t)15) + pools->staging_size;
    return (cursor + 65535) & ~(uint64_t)65535;
}

/* Checks one layout and returns the bytes that its regions have above their isolated sizes (the arena). */
static uint64_t workgraph_check_pool_layout(const struct workgraph_pool_graph *graph, const struct workgraph_pools *pools,
        const struct workgraph_pool_layout *layout, const uint64_t w[WG_POOL_LEVELS][WG_POOL_COMPONENTS],
        const uint64_t exact[WG_POOL_LEVELS][WG_POOL_COMPONENTS])
{
    const struct workgraph_pool_region *regions[WG_POOL_REGIONS], *last;
    uint64_t end, isolated[WG_POOL_REGIONS], arena = 0, unused;
    const uint64_t used = layout->used;
    unsigned int level, half, count, a, b;
    uint64_t total;
    char what[64];

    end = 0;
    workgraph_check_pool_region(&layout->fixed, 64, used, &end, "Fixed bookkeeping");
    ok(layout->fixed.size == pools->fixed_size, "Got fixed size %#"PRIx64".\n", layout->fixed.size);
    /* The producers find the output guard, the last 32 bytes of the fixed bookkeeping, before the packed entries. */
    workgraph_check_pool_region(&layout->entries, 8, used, &end, "Packed entries");
    ok(layout->fixed.size >= 32 && layout->entries.offset == layout->fixed.offset + layout->fixed.size,
            "The packed entries at %#"PRIx64" do not follow the fixed bookkeeping.\n", layout->entries.offset);
    workgraph_check_pool_region(&layout->offsets, 4, used, &end, "Unrolled offsets");
    workgraph_check_pool_region(&layout->empty_state, 16, used, &end, "Empty-record state");
    ok(!layout->empty_state.size, "Got empty-record state size %#"PRIx64".\n", layout->empty_state.size);

    for (level = 1; level < graph->levels; level++)
    {
        ok(layout->entries.size >= exact[level][WG_POOL_ENTRIES] * 8 &&
                layout->offsets.size >= exact[level][WG_POOL_OFFSETS] * 4,
                "Pool %u: the shared regions are below the spec bound.\n", level);
        for (half = 0; half < 2; half++)
        {
            const struct workgraph_pool_region *payload = &layout->payload[level][half];
            const struct workgraph_pool_region *sink = &layout->sink[level][half];

            sprintf(what, "Pool %u half %u payload", level, half);
            workgraph_check_pool_region(payload, 16, used, &end, what);
            ok(payload->size >= exact[level][WG_POOL_PAYLOAD], "%s: %#"PRIx64" bytes is below the spec bound.\n",
                    what, payload->size);
            sprintf(what, "Pool %u half %u sink", level, half);
            workgraph_check_pool_region(sink, 16, used, &end, what);
            /* The producers address the payload and the sink with 32-bit offsets from the start of the payload. */
            ok(sink->offset == payload->offset + payload->size && sink->size == pools->sink_size &&
                    payload->size + sink->size <= UINT32_MAX, "%s: %#"PRIx64" bytes at %#"PRIx64".\n", what,
                    sink->size, sink->offset);
        }
    }
    for (level = graph->levels; level < WG_POOL_LEVELS; level++)
        for (half = 0; half < 2; half++)
            ok(!layout->payload[level][half].size && !layout->sink[level][half].size,
                    "Pool %u after the last level has %#"PRIx64" bytes.\n", level, layout->payload[level][half].size);
    for (half = 0; half < 2; half++)
        ok(!layout->payload[0][half].size, "Level 0 has a pool of %#"PRIx64" bytes.\n", layout->payload[0][half].size);

    workgraph_check_pool_region(&layout->staging, 16, used, &end, "Staging");
    ok(layout->staging.size == pools->staging_size, "Got staging size %#"PRIx64".\n", layout->staging.size);
    ok(layout->staging.offset == ((used - pools->staging_size) & ~(uint64_t)15), "Got staging at %#"PRIx64".\n",
            layout->staging.offset);

    /* Each region has at least its isolated size. The arena goes to the regions in proportion to their isolated sizes:
     * a region with the larger isolated size never gets the smaller part, and only alignment is left unused. */
    count = workgraph_pool_regions(graph, layout, w, regions, isolated);
    total = 0;
    for (a = 0; a < count; a++)
    {
        total += isolated[a];
        ok(regions[a]->size >= isolated[a], "Region %u: %#"PRIx64" bytes, isolated %#"PRIx64".\n", a,
                regions[a]->size, isolated[a]);
        if (regions[a]->size < isolated[a])
            return 0;
        arena += regions[a]->size - isolated[a];
        for (b = 0; b < count; b++)
        {
            if (isolated[a] >= isolated[b])
                ok(regions[a]->size - isolated[a] >= regions[b]->size - isolated[b],
                        "Region %u gets less of the arena than region %u.\n", a, b);
        }
    }
    /* Each part is the arena x isolated / total, rounded down to 16 bytes: the sum of the parts is at most 16 bytes per
     * region below the arena, so a part is at most 16 bytes per region away from its share of the sum. */
    for (a = 0; total && a < count; a++)
    {
        double share = (double)arena * (double)isolated[a] / (double)total;
        double part = (double)(regions[a]->size - isolated[a]);

        ok(part <= share + 16.0 * (count + 1) && part + 16.0 * (count + 1) >= share,
                "Region %u: %.0f arena bytes, its share is %.0f.\n", a, part, share);
    }
    last = graph->levels > 1 ? &layout->sink[graph->levels - 1][1] : &layout->empty_state;
    unused = layout->staging.offset - (last->offset + last->size);
    /* A graph without pool records has no region that grows. */
    if (total)
        ok(unused <= 32 * count + 16, "%#"PRIx64" bytes before the staging range are not used.\n", unused);
    return arena;
}

static void workgraph_check_pool_layouts(const struct workgraph_pool_graph *graph, const struct workgraph_pools *pools,
        const uint64_t w[WG_POOL_LEVELS][WG_POOL_COMPONENTS], const uint64_t exact[WG_POOL_LEVELS][WG_POOL_COMPONENTS],
        const char *limits)
{
    static const uint64_t granule = 65536;
    uint64_t expected_size, expected_used, arena[WG_POOL_LAYOUTS];
    unsigned int n;

    for (n = 0; n < WG_POOL_LAYOUTS; n++)
    {
        const struct workgraph_pool_layout *layout = &pools->layouts[n];

        vkd3d_test_set_context("%s, %s, layout %u", graph->name, limits, n);
        arena[n] = 0;
        switch (n)
        {
            case 0: expected_size = pools->min_size - 16; break;
            case 1: expected_size = pools->min_size; break;
            case 2: expected_size = pools->min_size + granule + 8; break;
            case 3: expected_size = pools->max_size; break;
            default: expected_size = pools->max_size + granule; break;
        }
        /* Below Min there is no layout; above Max no region grows. */
        expected_used = n ? min(expected_size, pools->max_size) : 0;
        ok(layout->size == expected_size, "Expected size %#"PRIx64", got %#"PRIx64".\n", expected_size, layout->size);
        ok(layout->used == expected_used, "Expected %#"PRIx64" bytes used, got %#"PRIx64".\n", expected_used,
                layout->used);
        if (!n || layout->used != expected_used)
            continue;
        arena[n] = workgraph_check_pool_layout(graph, pools, layout, w, exact);
    }
    vkd3d_test_set_context("%s, %s", graph->name, limits);

    /* At Min the arena is what the 64 KiB granularity leaves; one more granule gives it more, unless Max is Min or no
     * region can grow. The layout above Max is the layout at Max. */
    ok(arena[1] < granule + 16, "Got %#"PRIx64" arena bytes at Min.\n", arena[1]);
    if (pools->max_size > pools->min_size && graph->levels > 1)
        ok(arena[2] > arena[1], "Expected more arena bytes at Min + 64 KiB, got %#"PRIx64".\n", arena[2]);
    else
        ok(arena[2] == arena[1], "Expected the arena of Min, got %#"PRIx64" bytes.\n", arena[2]);
    ok(arena[3] >= arena[2], "Got %#"PRIx64" arena bytes at Max.\n", arena[3]);
    ok(!memcmp(&pools->layouts[4].used, &pools->layouts[3].used,
            sizeof(pools->layouts[3]) - offsetof(struct workgraph_pool_layout, used)),
            "The layout above Max is not the layout at Max.\n");
}

/* The state object of try_create_workgraph_pso() with one explicitly defined node, Reader of pool_shared_reader, whose
 * first output gets MaxRecords 16 from a node output override. */
static HRESULT workgraph_create_output_override_pso(struct test_context_workgraph *context, D3D12_SHADER_BYTECODE code,
        ID3D12StateObject **pso)
{
    static const UINT max_records = 16;
    D3D12_BROADCASTING_LAUNCH_OVERRIDES launch;
    D3D12_NODE_OUTPUT_OVERRIDES output;
    D3D12_GLOBAL_ROOT_SIGNATURE grs_desc;
    D3D12_STATE_SUBOBJECT subobjects[3];
    D3D12_STATE_OBJECT_DESC pso_desc;
    D3D12_WORK_GRAPH_DESC wg_desc;
    D3D12_DXIL_LIBRARY_DESC dxil;
    D3D12_NODE node;

    memset(&pso_desc, 0, sizeof(pso_desc));
    memset(subobjects, 0, sizeof(subobjects));
    memset(&dxil, 0, sizeof(dxil));
    memset(&wg_desc, 0, sizeof(wg_desc));
    memset(&launch, 0, sizeof(launch));
    memset(&output, 0, sizeof(output));
    memset(&node, 0, sizeof(node));
    pso_desc.NumSubobjects = ARRAY_SIZE(subobjects);
    pso_desc.pSubobjects = subobjects;
    pso_desc.Type = D3D12_STATE_OBJECT_TYPE_EXECUTABLE;
    grs_desc.pGlobalRootSignature = context->default_root_uav_rs;

    subobjects[0].pDesc = &dxil;
    subobjects[0].Type = D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY;
    subobjects[1].pDesc = &wg_desc;
    subobjects[1].Type = D3D12_STATE_SUBOBJECT_TYPE_WORK_GRAPH;
    subobjects[2].pDesc = &grs_desc;
    subobjects[2].Type = D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE;

    output.OutputIndex = 0;
    output.pMaxRecords = &max_records;
    launch.NumOutputOverrides = 1;
    launch.pOutputOverrides = &output;
    node.NodeType = D3D12_NODE_TYPE_SHADER;
    node.Shader.Shader = u"Reader";
    node.Shader.OverridesType = D3D12_NODE_OVERRIDES_TYPE_BROADCASTING_LAUNCH;
    node.Shader.pBroadcastingLaunchOverrides = &launch;

    dxil.DXILLibrary = code;
    wg_desc.Flags = D3D12_WORK_GRAPH_FLAG_INCLUDE_ALL_AVAILABLE_NODES;
    wg_desc.ProgramName = u"Dummy";
    wg_desc.NumExplicitlyDefinedNodes = 1;
    wg_desc.pExplicitlyDefinedNodes = &node;

    *pso = NULL;
    return ID3D12Device5_CreateStateObject(context->device, &pso_desc, &IID_ID3D12StateObject, (void **)pso);
}

void test_workgraph_drain_layout(void)
{
    /* The lab flavour of the amdgpu-wddm engine computes the record pools of the draining scheduler at state object
     * creation: W of each pool (the worst-case output of one producer item into it, componentwise maximum over the
     * producers), the record bound (the most that one record with all its groups can write into the next pool), and a
     * layout of the backing memory for each size from Min. Only the lab flavour with rounds=<n> runs on them
     * (test_workgraph_drain_retention), and only then are the memory requirements the Min and Max of the pools. The
     * empty-record state has no size yet, so Min is not final. The test computes W and the bound
     * from the declarations of the HLSL source, independently of the engine, and checks them and the layouts below Min,
     * at Min, Min + 64 KiB + 8 bytes, Max and above Max: every region aligned, in order, inside the backing size, each
     * payload region with its sink directly after it, the packed entries directly after the output guard, each region
     * at least its isolated size and the spec bound, and the arena shared in proportion. The hooks pool_records and
     * pool_stride (AMDGPU_WDDM_WG_LIMITS) make Min larger than the requirement of today, so that Max is Min, and make a
     * payload region exceed its 32-bit limit or W exceed 64 bits, so that the pools are not valid while the state
     * object is. Nothing is dispatched. */
#include "shaders/workgraph/headers/basic_recursion.h"
#include "shaders/workgraph/headers/shared_inputs.h"
#include "shaders/workgraph/headers/two_level_broadcast_node_array.h"
#include "shaders/workgraph/headers/two_level_thread.h"
#include "shaders/workgraph/headers/pool_shared.h"
#include "shaders/workgraph/headers/pool_empty.h"
#include "shaders/workgraph/headers/pool_shared_reader.h"
#include "shaders/workgraph/headers/pool_retain.h"
#include "shaders/workgraph/headers/pool_charge.h"
    static const struct workgraph_pool_graph graphs[] =
    {
        /* Entry (grid 8) -> Mid (grid 8, MaxRecords 1, 4 bytes) -> Leaf (MaxRecords 64, 256 bytes). */
        { "level_sinks", &level_sinks_dxil, 3, { { 1, 0, false, 1, 4, 0, 8 }, { 2, 1, false, 64, 256, 0, 8 } }, 2 },
        /* Two entry points (broadcasting, grid 1), each MaxRecords 64 of 4 bytes into Child. */
        { "output_zero_counts", &output_zero_counts_dxil, 2,
                { { 1, 0, false, 64, 4, 0, 1 }, { 1, 1, false, 64, 4, 0, 1 } }, 2 },
        /* A thread launch entry with MaxRecords 2 into Recursive, which recurses 6 times with MaxRecords 2: level 7,
         * the last depth, writes nothing. */
        { "basic_recursion", &basic_recursion_dxil, 8,
                { { 1, 0, true, 2, 4, 0, 1 }, { 2, 1, true, 2, 4, 0, 1 }, { 3, 2, true, 2, 4, 0, 1 },
                { 4, 3, true, 2, 4, 0, 1 }, { 5, 4, true, 2, 4, 0, 1 }, { 6, 5, true, 2, 4, 0, 1 },
                { 7, 6, true, 2, 4, 0, 1 } }, 7 },
        /* A thread launch entry with MaxRecords 1 of 8 bytes into Broadcast, whose input TappedInput shares. */
        { "shared_inputs", &shared_inputs_dxil, 2, { { 1, 0, true, 1, 8, 0, 1 } }, 1 },
        /* A broadcasting entry (NodeMaxDispatchGrid 256), MaxRecords 8 for a node array of 2 nodes with 12-byte
         * records. */
        { "two_level_broadcast_node_array", &two_level_broadcast_node_array_dxil, 2,
                { { 1, 0, false, 8, 12, 0, 256 } }, 1 },
        /* A broadcasting entry (NodeMaxDispatchGrid 256), MaxRecords 256 of 8 bytes, and MaxRecordsSharedWith it of
         * 8 bytes. */
        { "two_level_thread", &two_level_thread_dxil, 2,
                { { 1, 0, false, 256, 8, 0, 256 }, { 1, 0, false, 256, 8, 1, 256 } }, 2 },
        /* MaxRecords 16 of 4 bytes and MaxRecordsSharedWith it of 64 bytes; MaxRecords 32 of an empty node and
         * MaxRecordsSharedWith it of 160 bytes. */
        { "pool_shared", &pool_shared_dxil, 2,
                { { 1, 0, false, 16, 4, 0, 1 }, { 1, 0, false, 16, 64, 1, 1 }, { 1, 0, false, 32, 0, 0, 1 },
                { 1, 0, false, 32, 160, 3, 1 } }, 4 },
        /* Empty records only: 4 payload bytes and one unrolled offset each, no packed entries. */
        { "pool_empty", &pool_empty_dxil, 2, { { 1, 0, false, 8, 0, 0, 1 } }, 1 },
        /* One level, no pool. */
        { "empty_count64", &empty_count64_dxil, 1, { { 0 } }, 0 },
        /* Entry (grid 1) -> Reader (grid 2, MaxRecords 2 of 16 bytes) and Tapped (grid 3, NodeShareInputOf Reader,
         * MaxRecords 8 of 64 bytes): W of pool 2 is the W of the shared reader, and the bound adds both readers. */
        { "pool_shared_reader", &pool_shared_reader_dxil, 3,
                { { 1, 0, false, 1, 4, 0, 1 }, { 2, 1, false, 2, 16, 0, 2 }, { 2, 2, false, 8, 64, 0, 3, 2 } }, 3 },
        /* Entry (grid 4, 256-byte records) -> Mid (grid 8: 32 Leaf records of 256 bytes, one empty record, one Side
         * record) and Tap (shares the input of Mid, one Fan record) -> Done (coalescing 8, one Join record for each
         * empty record), Side (grid 64, 2 Join records) and Fan (coalescing 4) -> Join. W of pool 1 is larger than 4
         * bytes for each unrolled offset of the largest W, so the offsets floor of pool 1 sets the unrolled offsets. */
        { "pool_retain", &pool_retain_dxil, 4,
                { { 1, 0, false, 1, 256, 0, 4 }, { 2, 1, false, 32, 256, 0, 8 }, { 2, 1, false, 1, 0, 0, 8 },
                { 2, 1, false, 1, 8, 0, 8 }, { 2, 2, false, 1, 8, 0, 1, 2 }, { 3, 3, false, 8, 8, 0, 1 },
                { 3, 4, false, 2, 8, 0, 64 }, { 3, 5, false, 4, 8, 0, 1 } }, 8 },
        /* Entry (grid 1) -> A and B (17 records of 8 bytes each; coalescing 4, 128 records of 256 bytes) -> Sink. */
        { "pool_charge", &pool_charge_dxil, 3,
                { { 1, 0, false, 17, 8, 0, 1 }, { 1, 0, false, 17, 8, 0, 1 }, { 2, 1, false, 128, 256, 0, 1 },
                { 2, 2, false, 128, 256, 0, 1 } }, 4 },
    };
    static const struct
    {
        unsigned int graph;
        const char *limits;
        uint32_t records, stride;
        bool valid, max_is_min, output_override;
    }
    tests[] =
    {
        { 0, NULL, 0, 0, true }, { 1, NULL, 0, 0, true }, { 2, NULL, 0, 0, true }, { 3, NULL, 0, 0, true },
        { 4, NULL, 0, 0, true }, { 5, NULL, 0, 0, true }, { 6, NULL, 0, 0, true }, { 7, NULL, 0, 0, true },
        { 8, NULL, 0, 0, true },
        /* One record per output: the unrolled offsets take 4 bytes, so the next region needs its alignment. */
        { 0, "pool_records=1", 1, 0, true },
        /* 256 MiB and 768 MiB payload regions: Min is above the requirement of today, so Max is Min. */
        { 0, "pool_records=4096,pool_stride=65536", 4096, 65536, true, true },
        { 6, "pool_records=4096,pool_stride=65536", 4096, 65536, true, true },
        /* 4 GiB for one output: the payload region and its sink exceed the 32-bit limit. */
        { 0, "pool_records=65536,pool_stride=65536", 65536, 65536, false },
        /* About 2^64 payload bytes for one output: the pools do not fit in 64 bits, for a group and for a wave. */
        { 0, "pool_records=4294967295,pool_stride=4294967280", 4294967295u, 4294967280u, false },
        { 2, "pool_records=4294967295,pool_stride=4294967280", 4294967295u, 4294967280u, false },
        { 9, NULL, 0, 0, true },
        /* The engine does not apply node output overrides: its metadata does not describe this graph, so the pools
         * are not valid while the state object is. */
        { 9, "output override", 0, 0, false, false, true },
        { 10, NULL, 0, 0, true },
        { 11, NULL, 0, 0, true },
    };
    uint64_t w[WG_POOL_LEVELS][WG_POOL_COMPONENTS], exact[WG_POOL_LEVELS][WG_POOL_COMPONENTS];
    uint64_t bound[WG_POOL_LEVELS][WG_POOL_COMPONENTS], exact_bound[WG_POOL_LEVELS][WG_POOL_COMPONENTS];
    D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS wg_reqs, default_reqs[ARRAY_SIZE(graphs)];
    struct test_context_workgraph context;
    ID3D12WorkGraphProperties *props;
    struct workgraph_pools *pools;
    ID3D12StateObject *pso;
    unsigned int i, level, c;
    bool frame;
    UINT size;
    HRESULT hr;

    if (!init_workgraph_test_context(&context))
        return;
    if (!workgraph_drain_expected(context.device, &frame))
    {
        destroy_workgraph_test_context(&context);
        return;
    }

    pools = malloc(sizeof(*pools));
    for (i = 0; i < ARRAY_SIZE(tests); i++)
    {
        const struct workgraph_pool_graph *graph = &graphs[tests[i].graph];
        const char *limits = tests[i].limits ? tests[i].limits : "default";

        /* The hooks need the round frame of the lab flavour; other drivers have nothing to check. */
        if (tests[i].limits && !frame)
            continue;
        vkd3d_test_set_context("%s, %s", graph->name, limits);
        if (tests[i].output_override)
        {
            hr = workgraph_create_output_override_pso(&context, *graph->code, &pso);
        }
        else
        {
            workgraph_set_limits(tests[i].limits);
            hr = try_create_workgraph_pso(&context, *graph->code, NULL, &pso);
            workgraph_set_limits(NULL);
        }
        ok(hr == S_OK, "Failed to create state object, hr #%x.\n", (int)hr);
        if (!pso)
            continue;

        hr = ID3D12StateObject_QueryInterface(pso, &IID_ID3D12WorkGraphProperties, (void **)&props);
        ok(SUCCEEDED(hr), "Failed to query ID3D12WorkGraphProperties, hr #%x.\n", (int)hr);
        memset(&wg_reqs, 0, sizeof(wg_reqs));
        ID3D12WorkGraphProperties_GetWorkGraphMemoryRequirements(props, 0, &wg_reqs);
        ID3D12WorkGraphProperties_Release(props);
        /* The pools do not change the requirements: the default rows of each graph come first. */
        if (!tests[i].limits)
            default_reqs[tests[i].graph] = wg_reqs;
        else if (!tests[i].output_override)
            ok(wg_reqs.MinSizeInBytes == default_reqs[tests[i].graph].MinSizeInBytes &&
                    wg_reqs.MaxSizeInBytes == default_reqs[tests[i].graph].MaxSizeInBytes,
                    "The hooks changed the requirements to %#"PRIx64" to %#"PRIx64".\n",
                    (uint64_t)wg_reqs.MinSizeInBytes, (uint64_t)wg_reqs.MaxSizeInBytes);

        memset(pools, 0, sizeof(*pools));
        size = sizeof(*pools);
        hr = ID3D12StateObject_GetPrivateData(pso, &workgraph_pool_guid, &size, pools);
        if (!frame)
        {
            ok(FAILED(hr), "Got the record pools, but none were expected.\n");
            ID3D12StateObject_Release(pso);
            continue;
        }
        ok(hr == S_OK && size == sizeof(*pools), "Record pools: hr #%x, size %u.\n", (int)hr, size);
        ok(pools->valid == tests[i].valid, "Expected valid %u, got %u.\n", tests[i].valid, pools->valid);
        if (hr != S_OK || size != sizeof(*pools) || !pools->valid || !tests[i].valid)
        {
            ID3D12StateObject_Release(pso);
            continue;
        }
        ok(pools->pools == graph->levels, "Expected %u levels, got %u.\n", graph->levels, pools->pools);
        ok(!pools->execution, "Execution uses the pools.\n");
        ok(pools->sink_size >= 65536 && !(pools->sink_size % 16), "Got sink size %#"PRIx64".\n", pools->sink_size);
        if (pools->pools != graph->levels)
        {
            ID3D12StateObject_Release(pso);
            continue;
        }

        workgraph_pool_oracle(graph, false, tests[i].records, tests[i].stride, w, bound);
        workgraph_pool_oracle(graph, true, tests[i].records, tests[i].stride, exact, exact_bound);
        for (level = 0; level < WG_POOL_LEVELS; level++)
        {
            for (c = 0; c < WG_POOL_COMPONENTS; c++)
            {
                ok(pools->w[level][c] == w[level][c], "Pool %u component %u: expected W %"PRIu64", got %"PRIu64".\n",
                        level, c, w[level][c], pools->w[level][c]);
                ok(w[level][c] >= exact[level][c], "Pool %u component %u: W %"PRIu64" is below the spec bound %"
                        PRIu64".\n", level, c, w[level][c], exact[level][c]);
                ok(pools->bound[level][c] == bound[level][c], "Pool %u component %u: expected record bound %"PRIu64
                        ", got %"PRIu64".\n", level, c, bound[level][c], pools->bound[level][c]);
            }
        }

        /* Min is a multiple of 64 KiB, and Max is the requirement of today, or Min if it is larger. */
        ok(pools->min_size && !(pools->min_size % 65536), "Got Min %#"PRIx64".\n", pools->min_size);
        ok(pools->min_size == workgraph_pool_min(graph, pools, w), "Expected Min %#"PRIx64", got %#"PRIx64".\n",
                workgraph_pool_min(graph, pools, w), pools->min_size);
        ok(pools->max_size == max(pools->min_size, (uint64_t)wg_reqs.MaxSizeInBytes),
                "Got Max %#"PRIx64", requirement %#"PRIx64".\n", pools->max_size, (uint64_t)wg_reqs.MaxSizeInBytes);
        if (tests[i].max_is_min)
            ok(pools->max_size == pools->min_size, "Expected Max = Min, got %#"PRIx64".\n", pools->max_size);
        trace("%s, %s: Min %#"PRIx64", Max %#"PRIx64", requirements %#"PRIx64" to %#"PRIx64".\n", graph->name, limits,
                pools->min_size, pools->max_size, (uint64_t)wg_reqs.MinSizeInBytes, (uint64_t)wg_reqs.MaxSizeInBytes);
        workgraph_check_pool_layouts(graph, pools, w, exact, limits);

        ID3D12StateObject_Release(pso);
    }
    vkd3d_test_set_context(NULL);

    free(pools);
    destroy_workgraph_test_context(&context);
}

/* One half of the regions of the pool layout that get a part of the arena, for one backing size. Both halves of a pool
 * have the same size. */
struct workgraph_pool_sizes
{
    uint64_t entries;
    uint64_t offsets;
    uint64_t payload[WG_POOL_LEVELS];
};

static uint64_t workgraph_pool_align(uint64_t value, uint64_t alignment)
{
    return (value + alignment - 1) & ~(alignment - 1);
}

/* The layout of the engine for backing_size bytes, from its reply alone: the isolated sizes from W (the unrolled
 * offsets also at least a payload half of pool 1), the regions placed from offset 0 with their alignments, and the
 * arena between them and the staging range shared in proportion to the isolated sizes, 16 bytes kept for each region,
 * each part rounded down to 16 bytes, then the 32-bit limits. Returns false if there is no layout. The test checks it
 * against the layouts of the reply before it uses it. */
static bool workgraph_pool_sizes_at(const struct workgraph_pools *pools, uint64_t backing_size,
        struct workgraph_pool_sizes *sizes)
{
    uint64_t isolated[WG_POOL_REGIONS], cursor, used, limit, arena, total = 0, part[WG_POOL_REGIONS];
    unsigned int level, half, count = 2, n;

    memset(sizes, 0, sizeof(*sizes));
    if (!pools->valid || backing_size < pools->min_size || pools->pools > WG_POOL_LEVELS)
        return false;
    used = min(backing_size, pools->max_size);
    if (used < pools->staging_size)
        return false;
    limit = (used - pools->staging_size) & ~(uint64_t)15;

    isolated[0] = isolated[1] = 0;
    for (level = 1; level < pools->pools; level++)
    {
        isolated[0] = max(isolated[0], pools->w[level][WG_POOL_ENTRIES] * 8);
        isolated[1] = max(isolated[1], pools->w[level][WG_POOL_OFFSETS] * 4);
        for (half = 0; half < 2; half++)
            isolated[count++] = workgraph_pool_align(pools->w[level][WG_POOL_PAYLOAD], 16);
    }
    if (pools->pools > 1)
        isolated[1] = max(isolated[1], workgraph_pool_align(pools->w[1][WG_POOL_PAYLOAD], 16));

    cursor = pools->fixed_size;
    cursor = workgraph_pool_align(cursor, 8) + isolated[0];
    cursor = workgraph_pool_align(cursor, 4) + isolated[1];
    cursor = workgraph_pool_align(cursor, 16);
    for (n = 2; n < count; n++)
    {
        cursor = workgraph_pool_align(cursor, 16) + isolated[n];
        cursor = workgraph_pool_align(cursor, 16) + pools->sink_size;
    }
    if (cursor > limit)
        return false;

    for (n = 0; n < count; n++)
        total += isolated[n];
    arena = limit - cursor;
    arena = arena > 16 * count ? arena - 16 * count : 0;
    for (n = 0; n < count; n++)
    {
        part[n] = 0;
        if (!total)
            continue;
        /* The sizes of the test are far below 2^32, so the product does not wrap. */
        if (isolated[n] && arena > UINT64_MAX / isolated[n])
            return false;
        part[n] = (arena * isolated[n] / total) & ~(uint64_t)15;
    }
    sizes->entries = min(isolated[0] + part[0], (uint64_t)UINT32_MAX * 8);
    sizes->offsets = min(isolated[1] + part[1], (uint64_t)UINT32_MAX * 4);
    for (level = 1; level < pools->pools; level++)
    {
        n = 2 + 2 * (level - 1);
        sizes->payload[level] = min(isolated[n] + part[n], ((uint64_t)UINT32_MAX - pools->sink_size) & ~(uint64_t)15);
    }
    return true;
}

/* The capacities of one half of pool L, as the engine gives them to the output guard and to the admission: the payload
 * bytes (for pool 1 at most 4 bytes for each unrolled offset), the packed entries and the unrolled offsets. */
static void workgraph_pool_caps(const struct workgraph_pool_sizes *sizes, unsigned int pool,
        uint64_t caps[WG_POOL_COMPONENTS])
{
    uint64_t offsets = min(sizes->offsets / 4, (uint64_t)UINT32_MAX);
    uint64_t payload = sizes->payload[pool];

    if (pool == 1)
        payload = min(payload, 4 * offsets);
    caps[WG_POOL_PAYLOAD] = min(payload, (uint64_t)UINT32_MAX) & ~(uint64_t)15;
    caps[WG_POOL_ENTRIES] = min(sizes->entries / 8, (uint64_t)UINT32_MAX);
    caps[WG_POOL_OFFSETS] = offsets;
}

/* True if records / divisor records of the level before pool L, each with the bound of the pool, fit one half of
 * it. */
static bool workgraph_pool_fits(const struct workgraph_pools *pools, const struct workgraph_pool_sizes *sizes,
        unsigned int pool, uint64_t records, uint64_t divisor)
{
    uint64_t caps[WG_POOL_COMPONENTS];
    unsigned int c;

    workgraph_pool_caps(sizes, pool, caps);
    for (c = 0; c < WG_POOL_COMPONENTS; c++)
    {
        if (pools->bound[pool][c] * records > caps[c] * divisor)
            return false;
    }
    return true;
}

/* A reference of the admission of one slot (cs_workgraph_pool.comp), for the CPU controls below and for the oracle of
 * level_sinks: k of count records with u records a group and the demand of one group, and the free space after it. */
static uint64_t workgraph_pool_admit(uint64_t count, uint64_t u, const uint64_t demand[WG_POOL_COMPONENTS],
        uint64_t free_space[WG_POOL_COMPONENTS])
{
    uint64_t groups = 0, k = count, charged, fit;
    bool bounded = false;
    unsigned int c;

    for (c = 0; c < WG_POOL_COMPONENTS; c++)
    {
        if (!demand[c])
            continue;
        fit = free_space[c] / demand[c];
        groups = bounded ? min(groups, fit) : fit;
        bounded = true;
    }
    if (!bounded)
        return k;
    k = min(k, groups * u);
    charged = k / u + (k % u ? 1 : 0);
    for (c = 0; c < WG_POOL_COMPONENTS; c++)
        free_space[c] -= charged * demand[c];
    return k;
}

/* The close of the round frame adds the records that the pools hold to a lo/hi pair of 32-bit words with a carry
 * (cs_workgraph_drain.comp). */
static void workgraph_pool_add_records(uint32_t *lo, uint32_t *hi, uint64_t records)
{
    uint32_t add_lo = (uint32_t)records, add_hi = (uint32_t)(records >> 32), old = *lo;

    *lo = old + add_lo;
    if (*lo < old)
        ++add_hi;
    *hi += add_hi;
}

/* CPU controls of the admission arithmetic and of the record sum of the close: zero demand, the largest u and free
 * space, the ceiling at a group boundary, and a sum of exactly 2^32 records over 8 pools. */
static void workgraph_check_pool_arithmetic(void)
{
    uint64_t free_space[WG_POOL_COMPONENTS], demand[WG_POOL_COMPONENTS], k;
    uint32_t lo, hi;
    unsigned int i;

    /* No demand: every record, no charge. */
    memset(demand, 0, sizeof(demand));
    free_space[0] = free_space[1] = free_space[2] = 0;
    k = workgraph_pool_admit(UINT32_MAX, 32, demand, free_space);
    ok(k == UINT32_MAX && !free_space[0], "Zero demand: got k %"PRIu64".\n", k);

    /* The largest u and free space: groups x u is (2^32 - 1)^2, below 2^64. */
    demand[0] = 1;
    free_space[0] = UINT32_MAX;
    k = workgraph_pool_admit(UINT32_MAX, UINT32_MAX, demand, free_space);
    ok(k == UINT32_MAX && free_space[0] == UINT32_MAX - 1, "Largest u: got k %"PRIu64", free %"PRIu64".\n", k,
            free_space[0]);

    /* u = 4, 3 groups fit: 12 records, 11 records cost 3 groups, 13 records are cut to 12. */
    demand[0] = 100;
    free_space[0] = 399;
    k = workgraph_pool_admit(11, 4, demand, free_space);
    ok(k == 11 && free_space[0] == 99, "Ceiling: got k %"PRIu64", free %"PRIu64".\n", k, free_space[0]);
    free_space[0] = 300;
    k = workgraph_pool_admit(13, 4, demand, free_space);
    ok(k == 12 && !free_space[0], "Boundary: got k %"PRIu64", free %"PRIu64".\n", k, free_space[0]);
    free_space[0] = 99;
    k = workgraph_pool_admit(13, 4, demand, free_space);
    ok(!k && free_space[0] == 99, "No group: got k %"PRIu64", free %"PRIu64".\n", k, free_space[0]);

    /* Two components: the smaller fit decides. */
    demand[1] = 2;
    free_space[0] = 1000;
    free_space[1] = 5;
    k = workgraph_pool_admit(100, 1, demand, free_space);
    ok(k == 2 && free_space[0] == 800 && free_space[1] == 1, "Two components: got k %"PRIu64".\n", k);

    /* 8 pools of 2^29 empty records: the sum is exactly 2^32, which a 32-bit sum gives as 0. */
    lo = hi = 0;
    for (i = 0; i < 8; i++)
        workgraph_pool_add_records(&lo, &hi, 1u << 29);
    ok(!lo && hi == 1, "Records 2^32: got lo %#x, hi %#x.\n", lo, hi);
    workgraph_pool_add_records(&lo, &hi, ((uint64_t)1 << 32) + UINT32_MAX);
    ok(lo == UINT32_MAX && hi == 2, "Records 2^33 - 1: got lo %#x, hi %#x.\n", lo, hi);
}

/* The backing size of a case. Pool 1 holds the records of the entry level in each case with extra rounds. */
enum workgraph_retain_size
{
    WG_RETAIN_FIT, /* The smallest size from Min (64 KiB steps) at which each pool holds the bound of one record. */
    WG_RETAIN_HALF, /* The smallest size at which a pool holds half the bound of one record, but not the bound. */
    WG_RETAIN_MIN, /* MinSizeInBytes. */
    WG_RETAIN_GROUPS, /* The smallest size from Min (16-byte steps) at which pool 2 holds 2 groups, but not the payload
                       * of 3. */
};

/* The replies that a case asks for. A case with a GUID of an older version of a reply gets no reply, and must stop
 * before any GPU work. */
enum workgraph_retain_reply
{
    WG_RETAIN_REPLIES, /* The GUIDs of the round frame and of the record pools. */
    WG_RETAIN_NO_ROUND_FRAME, /* The round frame GUID of version 10. */
    WG_RETAIN_NO_POOLS, /* The record pool GUID of version 8. */
};

struct workgraph_retain_case
{
    const char *name;
    unsigned int graph;
    unsigned int rounds; /* AMDGPU_WDDM_WG_LIMITS=rounds=<n>. */
    enum workgraph_retain_size size;
    unsigned int reason; /* The expected close reason, or WG_RETAIN_ORACLE if the oracle of the graph gives it. */
    uint64_t abandoned; /* The expected abandoned records for WG_DRAIN_REASON_FAULT. */
    bool fewer; /* The rounds are 2 less than the case before used, which must be at least 3. */
    const char *fault; /* AMDGPU_WDDM_WG_FAIL while the call is recorded, or NULL. */
    uint32_t fault_word; /* The expected fault word of the control block of a case with a fault. */
    enum workgraph_retain_reply reply;
};

#define WG_RETAIN_VALUES 1024
#define WG_RETAIN_ORACLE (~0u)
/* The slots of pool 1 that a case can check. */
#define WG_RETAIN_SLOTS 128
/* The fault word of the control block: no progress (the self-check or drain-stall), and an invalid head of a pool
 * that the admission pass and the injection pass found. */
#define WG_DRAIN_FAULT_PROGRESS 0x1u
#define WG_DRAIN_FAULT_ADMIT_HEAD 0x2u
#define WG_DRAIN_FAULT_INJECT_HEAD 0x4u
/* The abandoned record count of the round frame is a lower bound: a pool with an invalid head lost its records. */
#define WG_DRAIN_ABANDONED_LOWER_BOUND 0x2u

/* The pool states at the close (struct vkd3d_workgraph_pool_state: the head, then one slot of kept records and block
 * offset for each node). The slots of a pool add up to its record counts, each block begins at a multiple of 16 bytes
 * inside the payload bytes of the pool, and the pools hold the abandoned records. info is the round frame after the
 * call, before the reply before the call, and its range must be the same and valid before the pool states are read.
 * kept1 gets the kept records of the first slots of pool 1. Returns false, after a failure, if nothing was read. */
static bool workgraph_check_pool_states(struct test_context_workgraph *context, ID3D12Resource *backing,
        uint64_t backing_size, const struct workgraph_drain_info *info, const struct workgraph_drain_info *before,
        const struct workgraph_pools *pools, uint32_t kept1[WG_RETAIN_SLOTS])
{
    unsigned int pool, slot, slots;
    uint64_t records = 0, kept, bytes;
    const uint32_t *state;
    const char *error;
    uint32_t *words;

    error = workgraph_pool_state_error(info, pools);
    if (!error && (info->pool_state_offset != before->pool_state_offset ||
            info->pool_state_stride != before->pool_state_stride || info->pool_states != before->pool_states))
        error = "the range is not the range before the call";
    /* At most 32 pool states of at most WG_POOL_STATE_MAX_STRIDE bytes, so the product does not wrap. The range must
     * also be inside the backing memory of the call; a subtraction, because offset + bytes can wrap. */
    bytes = (uint64_t)info->pool_states * info->pool_state_stride;
    if (!error && (info->pool_state_offset > backing_size || bytes > backing_size - info->pool_state_offset))
        error = "not inside the backing memory of the call";
    ok(!error, "Pool states: %s (%u of %u bytes at %#"PRIx64").\n", error, info->pool_states,
            info->pool_state_stride, info->pool_state_offset);
    if (error)
        return false;
    words = malloc((size_t)bytes);
    ok(!!words, "Failed to allocate %"PRIu64" bytes.\n", bytes);
    if (!words)
        return false;
    workgraph_read_buffer_range(context, backing, info->pool_state_offset, bytes, words);
    slots = (info->pool_state_stride - 16) / 8;
    memset(kept1, 0, WG_RETAIN_SLOTS * sizeof(*kept1));
    for (pool = 1; pool < info->pool_states; pool++)
    {
        state = words + pool * (info->pool_state_stride / 4);
        for (slot = 0, kept = 0; slot < slots; slot++)
        {
            kept += state[4 + 2 * slot];
            if (pool == 1 && slot < WG_RETAIN_SLOTS)
                kept1[slot] = state[4 + 2 * slot];
            ok(!(state[5 + 2 * slot] % 16) && state[5 + 2 * slot] <= state[0],
                    "Pool %u, slot %u: block at %#x, %#x bytes used.\n", pool, slot, state[5 + 2 * slot], state[0]);
        }
        ok(kept == (uint64_t)state[2] + state[3], "Pool %u: %"PRIu64" records in the slots, %u + %u in the head.\n",
                pool, kept, state[2], state[3]);
        records += (uint64_t)state[2] + state[3];
    }
    ok(records == info->abandoned_records, "The pools hold %"PRIu64" records, %"PRIu64" abandoned.\n", records,
            info->abandoned_records);
    free(words);
    return true;
}

/* Gets the record pools and the round frame of a state object for a case with "rounds" extra rounds, before any GPU
 * work. Returns NULL if both replies are valid, else the reason. */
static const char *workgraph_retain_reply_error(ID3D12StateObject *pso, const GUID *pool_guid,
        const GUID *drain_guid, unsigned int rounds, uint64_t min_size, struct workgraph_pools *pools,
        struct workgraph_drain_info *info)
{
    const char *error;
    UINT size;
    HRESULT hr;

    memset(pools, 0, sizeof(*pools));
    size = sizeof(*pools);
    hr = ID3D12StateObject_GetPrivateData(pso, pool_guid, &size, pools);
    if (hr != S_OK)
        return "no record pools";
    if (size != sizeof(*pools))
        return "wrong size of the record pools";
    if (pools->pools > WG_POOL_LEVELS)
        return "too many pools";
    if (pools->execution != !!rounds)
        return "wrong pool execution";
    if (rounds && !pools->valid)
        return "record pools not valid";
    if (rounds && pools->min_size != min_size)
        return "Min of the record pools is not MinSizeInBytes";

    memset(info, 0, sizeof(*info));
    size = sizeof(*info);
    hr = ID3D12StateObject_GetPrivateData(pso, drain_guid, &size, info);
    if ((error = workgraph_drain_info_error(hr, size, info, rounds, 0, min_size)))
        return error;
    if (rounds && (error = workgraph_pool_state_error(info, pools)))
        return error;
    return NULL;
}

/* The state of test_workgraph_drain_retention across its cases. gpu_steps counts the steps of a case that use the GPU:
 * the first one is the allocation of the backing memory. */
struct workgraph_retain_run
{
    struct test_context_workgraph context;
    struct workgraph_pools *pools;
    uint32_t *values;
    uint32_t *tail_pattern;
    unsigned int used_rounds;
    unsigned int gpu_steps;
    bool frame;
    bool fault_injection;
};
/* The outcome of level_sinks for k Mid records admitted in each round: 8 Mid records, 512 Leaf records each. Pool 2 is
 * the input of the last level, so it holds nothing at the start of a round. Returns the close reason. */
static unsigned int workgraph_level_sinks_oracle(uint64_t k, unsigned int rounds, unsigned int *mids,
        uint32_t pending[WG_DRAIN_MAX_ROUNDS + 1], uint32_t executed[3])
{
    unsigned int r, left = 8;

    memset(pending, 0, (WG_DRAIN_MAX_ROUNDS + 1) * sizeof(*pending));
    memset(executed, 0, 3 * sizeof(*executed));
    for (r = 0; r <= rounds; r++)
    {
        executed[r / 32] |= 1u << (r % 32);
        if (!k && r)
        {
            /* Records waited and none was admitted: the self-check sets the fault, pending is 0. */
            *mids = 8 - left;
            return WG_DRAIN_REASON_FAULT;
        }
        left -= (unsigned int)min((uint64_t)left, k);
        pending[r] = !!left;
        if (!left)
            break;
    }
    *mids = 8 - left;
    return left ? WG_DRAIN_REASON_EXHAUSTED : WG_DRAIN_REASON_COMPLETE;
}

#include "shaders/workgraph/headers/pool_retain.h"
#include "shaders/workgraph/headers/pool_wide_pair.h"
#include "shaders/workgraph/headers/pool_charge.h"
#include "shaders/workgraph/headers/pool_straddle.h"
#include "shaders/workgraph/headers/cross_group_sharing.h"
#include "shaders/workgraph/headers/basic_recursion.h"

static const struct
{
    const D3D12_SHADER_BYTECODE *code;
    const WCHAR *entry;
    bool input; /* The entry point has an input record of 4 bytes. */
    unsigned int entry_records; /* The records of the entry level that pool 1 must hold. */
}
workgraph_retain_graphs[] =
{
    { &level_sinks_dxil, u"Entry", true, 1 },
    { &pool_retain_dxil, u"Entry", false, 1 },
    { &basic_recursion_dxil, u"EntryNode", false, 1 },
    { &cross_group_sharing_dxil, u"EntryNode", false, 1 },
    { &pool_wide_pair_dxil, u"Entry", false, 1 },
    { &pool_charge_dxil, u"Entry", false, 1 },
    { &pool_straddle_dxil, u"A_Entry", false, 1 },
};

/* pool_straddle: the slots of the distributor that the slot reply gives. Pair 0 is A_Owner and Z_Reader, pair 1 is
 * Y_Owner and B_Reader. */
struct workgraph_straddle
{
    uint32_t subgroup_size;
    uint32_t slots;
    uint32_t owner[2];
    uint32_t reader[2];
};

/* Binds pool_straddle to the slots of the distributor, before any GPU work. The distributor goes through the slots in
 * chunks of its subgroup size S, so the case is a test of a shared reader in another chunk than its owner only if
 * owner / S and reader / S are different for both pairs, with the owner first in pair 0 and the reader first in pair 1.
 * Returns false if the case must stop: after a failure if the reply is bad, or after a skip if the slots do not cross
 * a chunk at S. A skip is not a pass of the case. */
static bool workgraph_bind_straddle(ID3D12StateObject *pso, struct workgraph_straddle *straddle)
{
    static const WCHAR *const names[4] = { u"A_Owner", u"Z_Reader", u"Y_Owner", u"B_Reader" };
    ID3D12WorkGraphProperties *props;
    struct workgraph_slots slots;
    uint32_t *words, slot[4], share[4];
    unsigned int i, index;
    const char *error;
    D3D12_NODE_ID id;
    HRESULT hr;

    memset(straddle, 0, sizeof(*straddle));
    error = workgraph_get_slots(pso, &slots, &words);
    ok(!error, "Slot reply: %s.\n", error);
    if (error)
        return false;
    hr = ID3D12StateObject_QueryInterface(pso, &IID_ID3D12WorkGraphProperties, (void **)&props);
    ok(SUCCEEDED(hr), "Failed to query ID3D12WorkGraphProperties, hr #%x.\n", (int)hr);
    if (FAILED(hr))
    {
        free(words);
        return false;
    }
    for (i = 0; i < 4 && !error; i++)
    {
        id.Name = names[i];
        id.ArrayIndex = 0;
        index = ID3D12WorkGraphProperties_GetNodeIndex(props, 0, id);
        if (index >= slots.nodes)
        {
            error = "a node of the graph has no node index";
            break;
        }
        slot[i] = words[2 * index];
        share[i] = words[2 * index + 1];
    }
    ID3D12WorkGraphProperties_Release(props);
    free(words);
    if (!error && (share[0] != UINT32_MAX || share[2] != UINT32_MAX || share[1] != slot[0] || share[3] != slot[2]))
        error = "the readers do not read the inputs of their owners";
    if (!error && slots.slots > WG_RETAIN_SLOTS)
        error = "more slots than the case reads";
    ok(!error, "pool_straddle: %s.\n", error);
    if (error)
        return false;

    straddle->subgroup_size = slots.subgroup_size;
    straddle->slots = slots.slots;
    straddle->owner[0] = slot[0];
    straddle->reader[0] = slot[1];
    straddle->owner[1] = slot[2];
    straddle->reader[1] = slot[3];
    trace("Distributor: subgroup size %u, divider %u, %u slots. A_Owner slot %u, Z_Reader slot %u (chunks %u, %u); "
            "Y_Owner slot %u, B_Reader slot %u (chunks %u, %u).\n", slots.subgroup_size, slots.wg_divider, slots.slots,
            slot[0], slot[1], slot[0] / slots.subgroup_size, slot[1] / slots.subgroup_size,
            slot[2], slot[3], slot[2] / slots.subgroup_size, slot[3] / slots.subgroup_size);
    if (slot[0] / slots.subgroup_size >= slot[1] / slots.subgroup_size ||
            slot[3] / slots.subgroup_size >= slot[2] / slots.subgroup_size)
    {
        skip("The slots of pool_straddle do not cross a chunk of %u slots in both orders.\n", slots.subgroup_size);
        return false;
    }
    return true;
}

/* One case of test_workgraph_drain_retention. index is the index of the case. */
static void workgraph_run_retain_case(struct workgraph_retain_run *run, unsigned int index,
        const struct workgraph_retain_case *test)
{
    /* pool_charge: the Sink records after each round, at 2 groups of pool 2. Round 1 and 2 admit 8 records of the
     * first slot, round 3 its last record and 4 records of the other slot, round 4 8 and round 5 5 records. */
    static const unsigned int charge_admitted[] = { 8, 16, 21, 29, 34 };
    static const uint32_t recursion_reference[64] = { 0, 7, 13, 17, 25, 34, 46, 59, 71, 76, 68, 47, 23, 7, 1 };
    static const GUID drain_guid_v10 =
            { 0x5c2e9a41, 0x7d3b, 0x4f0e, { 0x9a, 0x61, 0x2b, 0x8e, 0x4d, 0x17, 0xc3, 0x0a } };
    static const GUID pool_guid_v8 =
            { 0x5c2e9a41, 0x7d3b, 0x4f0e, { 0x9a, 0x61, 0x2b, 0x8e, 0x4d, 0x17, 0xc3, 0x08 } };
    struct test_context_workgraph *context = &run->context;
    uint32_t expected_pending[WG_DRAIN_MAX_ROUNDS + 1], expected_executed[3], kept1[WG_RETAIN_SLOTS];
    struct workgraph_drain_info info, info_after;
    struct workgraph_straddle straddle;
    struct workgraph_pools *pools = run->pools;
    uint32_t *values = run->values, fault_word;
    struct workgraph_pool_sizes sizes, check_sizes;
    D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS wg_reqs;
    struct workgraph_drain_control control;
    D3D12_DISPATCH_GRAPH_DESC dispatch_desc;
    ID3D12GraphicsCommandList10 *list10;
    D3D12_SET_PROGRAM_DESC program_desc;
    uint64_t caps[WG_POOL_COMPONENTS], k;
    unsigned int j, n, reason, mids, rounds, admitted;
    ID3D12Resource *backing, *output;
    struct workgraph_lost_records lost;
    bool frame = run->frame, fits, half, states = false;
    ID3D12GraphicsCommandList *list;
    D3D12_PROGRAM_IDENTIFIER ident;
    uint64_t backing_size, size;
    D3D12_NODE_ID entry_id;
    const char *error;
    ID3D12StateObject *pso;
    uint32_t params = 0;
    UINT entry_index;
    char limits[64];
    UINT data_size;
    HRESULT hr;

    list = context->context.list;
    memset(kept1, 0, sizeof(kept1));
    /* The case before must have used at least 3 rounds, so that 2 less is at least 1. */
    rounds = test->rounds;
    if (test->fewer && frame)
    {
        ok(run->used_rounds >= 3, "The case before used %u rounds.\n", run->used_rounds);
        if (run->used_rounds < 3)
            return;
        rounds = run->used_rounds - 2;
    }
    else if (test->fewer)
    {
        rounds = 1;
    }
    if (rounds)
        sprintf(limits, "rounds=%u,canary=1", rounds);
    else
        strcpy(limits, "ring=8388608,canary=1");
    vkd3d_test_set_context("Test %u (%s), %s", index, test->name, limits);

    /* The hooks and the GUIDs of older replies are for the lab diagnostics. */
    if ((test->fault || test->reply != WG_RETAIN_REPLIES) && !frame)
    {
        skip("The case needs the draining scheduler diagnostics.\n");
        return;
    }
    if (test->fault && !run->fault_injection)
    {
        skip("Set VKD3D_TEST_WORKGRAPH_FAULT_INJECTION=1 to run the case with AMDGPU_WDDM_WG_FAIL=%s.\n", test->fault);
        return;
    }

    workgraph_set_limits(limits);
    hr = try_create_workgraph_pso(context, *workgraph_retain_graphs[test->graph].code, NULL, &pso);
    workgraph_set_limits(NULL);
    ok(hr == S_OK, "Failed to create state object, hr #%x.\n", (int)hr);
    if (!pso)
        return;
    entry_id.Name = workgraph_retain_graphs[test->graph].entry;
    entry_id.ArrayIndex = 0;
    if (!workgraph_get_program(pso, &ident, &wg_reqs, &entry_index, &entry_id, 1))
    {
        ID3D12StateObject_Release(pso);
        return;
    }

    /* The replies are checked before any GPU work: a missing or bad reply fails the case, and the case stops. Without
     * the lab diagnostics there is no layout: the case runs at Min, and only the records of a complete run are
     * checked. */
    backing_size = wg_reqs.MinSizeInBytes;
    memset(pools, 0, sizeof(*pools));
    memset(&info, 0, sizeof(info));
    if (frame)
    {
        error = workgraph_retain_reply_error(pso,
                test->reply == WG_RETAIN_NO_POOLS ? &pool_guid_v8 : &workgraph_pool_guid,
                test->reply == WG_RETAIN_NO_ROUND_FRAME ? &drain_guid_v10 : &workgraph_drain_guid,
                rounds, wg_reqs.MinSizeInBytes, pools, &info);
        if (test->reply != WG_RETAIN_REPLIES)
        {
            ok(!!error, "A reply with an older GUID was accepted.\n");
            trace("Refused: %s.\n", error ? error : "nothing");
            ID3D12StateObject_Release(pso);
            return;
        }
        ok(!error, "Replies: %s (pools %u, execution %u, valid %u, rounds %u, control block %#"PRIx64").\n", error,
                pools->pools, pools->execution, pools->valid, info.rounds, info.control_offset);
        if (error)
        {
            ID3D12StateObject_Release(pso);
            return;
        }
    }
    memset(&straddle, 0, sizeof(straddle));
    if (frame && test->graph == 6 && !workgraph_bind_straddle(pso, &straddle))
    {
        ID3D12StateObject_Release(pso);
        return;
    }
    if (frame && rounds)
    {
        /* The layout of the test must be the layout of the engine at each size of the reply. */
        for (n = 0; n < WG_POOL_LAYOUTS; n++)
        {
            const struct workgraph_pool_layout *layout = &pools->layouts[n];

            fits = workgraph_pool_sizes_at(pools, layout->size, &check_sizes);
            ok(fits == !!layout->used, "Layout %u: expected a layout %u.\n", n, !!layout->used);
            if (!fits || !layout->used)
                continue;
            ok(check_sizes.entries == layout->entries.size && check_sizes.offsets == layout->offsets.size,
                    "Layout %u: expected entries %#"PRIx64", offsets %#"PRIx64", got %#"PRIx64", %#"PRIx64".\n",
                    n, check_sizes.entries, check_sizes.offsets, layout->entries.size, layout->offsets.size);
            for (j = 1; j < pools->pools; j++)
            {
                ok(check_sizes.payload[j] == layout->payload[j][0].size &&
                        check_sizes.payload[j] == layout->payload[j][1].size,
                        "Layout %u, pool %u: expected payload %#"PRIx64", got %#"PRIx64", %#"PRIx64".\n", n, j,
                        check_sizes.payload[j], layout->payload[j][0].size, layout->payload[j][1].size);
            }
        }

        backing_size = 0;
        for (size = pools->min_size; size <= pools->max_size && !backing_size;
                size += test->size == WG_RETAIN_GROUPS ? 16 : 65536)
        {
            if (!workgraph_pool_sizes_at(pools, size, &sizes) ||
                    !workgraph_pool_fits(pools, &sizes, 1, workgraph_retain_graphs[test->graph].entry_records, 1))
            {
                /* Pool 1 must hold the records of the entry level at Min for a case at Min. */
                if (test->size == WG_RETAIN_MIN)
                    break;
                continue;
            }
            if (test->size == WG_RETAIN_GROUPS)
            {
                workgraph_pool_caps(&sizes, 2, caps);
                if (workgraph_pool_fits(pools, &sizes, 2, 2, 1) &&
                        caps[WG_POOL_PAYLOAD] < 3 * pools->bound[2][WG_POOL_PAYLOAD])
                    backing_size = size;
                continue;
            }
            fits = half = true;
            for (j = 2; j < pools->pools; j++)
            {
                fits = fits && workgraph_pool_fits(pools, &sizes, j, 1, 1);
                half = half && workgraph_pool_fits(pools, &sizes, j, 1, 2);
            }
            if ((test->size == WG_RETAIN_MIN && !fits) || (test->size == WG_RETAIN_FIT && fits) ||
                    (test->size == WG_RETAIN_HALF && half && !fits))
                backing_size = size;
            /* A case at Min runs at Min only. */
            if (test->size == WG_RETAIN_MIN)
                break;
        }
        ok(backing_size, "No backing size for the case.\n");
        if (!backing_size)
        {
            ID3D12StateObject_Release(pso);
            return;
        }
        /* The reply put the control block inside Min, and the backing memory is at least Min. */
        ok(backing_size >= pools->min_size && info.control_offset <= backing_size - sizeof(control),
                "Control block at %#"PRIx64" not inside %#"PRIx64" bytes.\n", info.control_offset, backing_size);
        if (backing_size < pools->min_size || info.control_offset > backing_size - sizeof(control))
        {
            ID3D12StateObject_Release(pso);
            return;
        }
        trace("Backing size %#"PRIx64" (Min %#"PRIx64").\n", backing_size, pools->min_size);
    }

    run->gpu_steps++;
    backing = create_default_buffer(context->context.device, backing_size + 64 * 1024,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
    upload_buffer_data(backing, backing_size, 64 * 1024, run->tail_pattern, context->context.queue, list);
    reset_command_list(list, context->context.allocator);
    output = create_default_buffer(context->context.device, WG_RETAIN_VALUES * sizeof(*values),
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);

    hr = ID3D12GraphicsCommandList_QueryInterface(list, &IID_ID3D12GraphicsCommandList10, (void **)&list10);
    ok(SUCCEEDED(hr), "Failed to query ID3D12GraphicsCommandList10, hr #%x.\n", (int)hr);
    ID3D12GraphicsCommandList_SetComputeRootSignature(list, context->default_root_uav_rs);
    ID3D12GraphicsCommandList_SetComputeRootUnorderedAccessView(list, 0, ID3D12Resource_GetGPUVirtualAddress(output));
    memset(&program_desc, 0, sizeof(program_desc));
    program_desc.Type = D3D12_PROGRAM_TYPE_WORK_GRAPH;
    program_desc.WorkGraph.BackingMemory.SizeInBytes = backing_size;
    program_desc.WorkGraph.BackingMemory.StartAddress = ID3D12Resource_GetGPUVirtualAddress(backing);
    program_desc.WorkGraph.Flags = D3D12_SET_WORK_GRAPH_FLAG_INITIALIZE;
    program_desc.WorkGraph.ProgramIdentifier = ident;
    ID3D12GraphicsCommandList10_SetProgram(list10, &program_desc);
    memset(&dispatch_desc, 0, sizeof(dispatch_desc));
    dispatch_desc.Mode = D3D12_DISPATCH_MODE_NODE_CPU_INPUT;
    dispatch_desc.NodeCPUInput.EntrypointIndex = entry_index;
    dispatch_desc.NodeCPUInput.NumRecords = 1;
    dispatch_desc.NodeCPUInput.pRecords = workgraph_retain_graphs[test->graph].input ? &params : NULL;
    dispatch_desc.NodeCPUInput.RecordStrideInBytes = workgraph_retain_graphs[test->graph].input ? sizeof(params) : 0;
    /* The engine reads the hook when it records the call. */
    workgraph_set_fault(test->fault);
    ID3D12GraphicsCommandList10_DispatchGraph(list10, &dispatch_desc);
    workgraph_set_fault(NULL);
    ID3D12GraphicsCommandList10_Release(list10);

    run->gpu_steps++;
    workgraph_read_output(context, output, values, WG_RETAIN_VALUES);
    if (test->graph <= 1 || test->graph >= 5)
    {
        ok(values[2] == 0, "%u records have wrong contents.\n", values[2]);
        ok(values[3] == 0, "%u records arrived more than once.\n", values[3]);
    }
    n = workgraph_count_damaged_words(context, backing, backing_size, 64 * 1024, 0x7a11c0deu);
    ok(!n, "%u words after the backing memory were written.\n", n);

    memset(&control, 0, sizeof(control));
    if (frame && rounds)
    {
        /* The range of the control block is checked before the call (workgraph_retain_reply_error). */
        workgraph_read_buffer_range(context, backing, info.control_offset, sizeof(control), (uint32_t *)&control);
        for (j = 0, run->used_rounds = 0; j <= WG_DRAIN_MAX_ROUNDS; j++)
            run->used_rounds += !!(control.executed[j / 32] & (1u << (j % 32)));
        trace("%u rounds.\n", run->used_rounds);
    }
    memset(&info_after, 0, sizeof(info_after));
    if (frame)
    {
        data_size = sizeof(info_after);
        hr = ID3D12StateObject_GetPrivateData(pso, &workgraph_drain_guid, &data_size, &info_after);
        error = workgraph_drain_info_error(hr, data_size, &info_after, rounds, 0, wg_reqs.MinSizeInBytes);
        ok(!error, "Round frame after the call: %s (hr #%x, size %u).\n", error, (int)hr, data_size);
        memset(&lost, 0, sizeof(lost));
        data_size = sizeof(lost);
        hr = ID3D12StateObject_GetPrivateData(pso, &workgraph_status_guid, &data_size, &lost);
        ok(hr == S_OK && data_size == sizeof(lost), "Failed to get the lost records, hr #%x.\n", (int)hr);
        ok(!lost.events && !lost.records, "Lost %"PRIu64" records in %"PRIu64" events.\n", lost.records,
                lost.events);
        if (error)
        {
            /* The other checks use the reply. */
            ID3D12Resource_Release(output);
            ID3D12Resource_Release(backing);
            ID3D12StateObject_Release(pso);
            return;
        }
        if (rounds)
            states = workgraph_check_pool_states(context, backing, backing_size, &info_after, &info, pools, kept1);
        ok(!rounds || states, "The pool states were not read.\n");
    }

    reason = test->reason;
    switch (test->graph)
    {
        case 0:
            /* level_sinks: Mid broadcasts (u = 1), and the bound of pool 2 is the demand of one Mid record. */
            k = 8;
            if (frame && rounds)
            {
                workgraph_pool_sizes_at(pools, backing_size, &sizes);
                workgraph_pool_caps(&sizes, 2, caps);
                k = workgraph_pool_admit(8, 1, pools->bound[2], caps);
                trace("%"PRIu64" Mid records a round.\n", k);
                reason = workgraph_level_sinks_oracle(k, rounds, &mids, expected_pending, expected_executed);
                for (j = 0; j <= WG_DRAIN_MAX_ROUNDS; j++)
                    ok(control.pending[j] == expected_pending[j], "Round %u: expected pending %u, got %u.\n",
                            j, expected_pending[j], control.pending[j]);
                for (j = 0; j < 3; j++)
                    ok(control.executed[j] == expected_executed[j], "Executed word %u: expected %#x, got %#x.\n",
                            j, expected_executed[j], control.executed[j]);
                if (test->size == WG_RETAIN_FIT)
                    ok(k && k < 8, "Expected retention, got %"PRIu64" Mid records a round.\n", k);
            }
            else
            {
                mids = 8;
            }
            ok(values[0] == 512 * mids, "Expected %u Leaf records, got %u.\n", 512 * mids, values[0]);
            if (frame && rounds)
                ok(info_after.abandoned_records == 8 - mids, "Expected %u abandoned records, got %"PRIu64".\n",
                        8 - mids, info_after.abandoned_records);
            break;

        case 1:
            /* pool_retain: each admitted Mid record gives 256 Leaf records and 11 records of level 2 (2 Side, 1
             * Fan, 8 empty). A Side record gives 128 Join records, a Fan record and an empty record one each. The
             * records that are not in the outputs are the abandoned records: 4 - m Mid records, 11m - s - f - e
             * records of level 2 and 128s + f + e - j Join records, for s Side records: 4 + 10m + 127s - j. */
            ok(!(values[0] % 256), "Got %u Leaf records.\n", values[0]);
            mids = values[0] / 256;
            ok(values[5] <= 2 * mids && values[1] <= 128 * values[5] + 9 * mids,
                    "Got %u Side and %u Join records for %u Mid records.\n", values[5], values[1], mids);
            if (frame && rounds && test->fault)
            {
                /* The pool with the invalid head lost its records, so the abandoned records are a lower bound. Only
                 * round 1 admitted records, and level 2 kept Side records. */
                ok(mids && values[5] < 2 * mids, "Got %u Mid and %u Side records.\n", mids, values[5]);
                ok(info_after.abandoned_records <= 4 + 10 * mids + 127 * values[5] - values[1],
                        "Expected at most %u abandoned records, got %"PRIu64".\n",
                        4 + 10 * mids + 127 * values[5] - values[1], info_after.abandoned_records);
            }
            else if (frame && rounds)
            {
                ok(info_after.abandoned_records == 4 + 10 * mids + 127 * values[5] - values[1],
                        "Expected %u abandoned records, got %"PRIu64".\n",
                        4 + 10 * mids + 127 * values[5] - values[1], info_after.abandoned_records);
                /* Pool 3 holds less than 2 Side records, so level 2 keeps Side records across rounds. */
                workgraph_pool_sizes_at(pools, backing_size, &sizes);
                ok(!workgraph_pool_fits(pools, &sizes, 3, 2, 1), "Expected pool 3 to hold 1 Side record.\n");
                if (rounds < WG_DRAIN_MAX_ROUNDS)
                {
                    ok(info_after.abandoned_records, "Expected abandoned records.\n");
                    reason = WG_DRAIN_REASON_EXHAUSTED;
                }
                else
                {
                    reason = WG_DRAIN_REASON_COMPLETE;
                    ok(control.pending[0] == 1, "Expected retention in round 1.\n");
                }
            }
            else
            {
                reason = WG_DRAIN_REASON_COMPLETE;
            }
            if (reason == WG_DRAIN_REASON_COMPLETE)
            {
                ok(mids == 4 && values[5] == 8 && values[1] == 1060,
                        "Expected 1024 Leaf, 8 Side and 1060 Join records, got %u, %u, %u.\n", values[0],
                        values[5], values[1]);
                for (j = 0; j < 32; j++)
                    ok(values[8 + j] == ~0u && values[64 + j] == ~0u, "Leaf word %u: %#x, Side Join word: %#x.\n",
                            j, values[8 + j], values[64 + j]);
                ok(values[40] == 0xfu && values[41] == 32 && values[4] == 32, "Fan %#x, Done Join %u, Done %u.\n",
                        values[40], values[41], values[4]);
            }
            break;

        case 2:
            for (j = 0; j < ARRAY_SIZE(recursion_reference); j++)
                ok(values[j] == recursion_reference[j], "Value %u: expected %u, got %u.\n", j,
                        recursion_reference[j], values[j]);
            break;

        case 3:
            for (j = 0; j < 128; j++)
                ok(values[j] == (j < 64 ? 512 * 64 + 9 : 256 * 64 + 11), "Value %u: got %u.\n", j, values[j]);
            break;

        case 4:
            /* pool_wide_pair: one record, 8192 records for each reader, or none after a fault. */
            n = frame && rounds && reason == WG_DRAIN_REASON_FAULT ? 0 : 8192;
            ok(values[0] == n && values[1] == n && !values[2], "Expected %u records each, got %u, %u, %u bad.\n",
                    n, values[0], values[1], values[2]);
            if (frame && rounds)
                ok(info_after.abandoned_records == (reason == WG_DRAIN_REASON_FAULT ? test->abandoned : 0),
                        "Expected %"PRIu64" abandoned records, got %"PRIu64".\n", test->abandoned,
                        info_after.abandoned_records);
            break;

        case 5:
            /* pool_charge: each admitted record gives one Sink record, and each group 128 Sink records. With an
             * invalid head of pool 1 in round 1, only round 1 admits records. */
            if (frame && rounds && test->fault)
                n = charge_admitted[0];
            else
                n = frame && rounds ? charge_admitted[min(rounds, ARRAY_SIZE(charge_admitted) - 1)] : 34;
            ok(values[0] == n && !((values[0] + values[1]) % 128), "Expected %u Sink records, got %u and %u.\n",
                    n, values[0], values[1]);
            ok(vkd3d_popcount(values[8] & 0x1ffffu) + vkd3d_popcount(values[9] & 0x1ffffu) == n &&
                    !(values[8] & ~0x1ffffu) && !(values[9] & ~0x1ffffu), "Got ids %#x, %#x.\n", values[8],
                    values[9]);
            if (!test->fault)
                reason = n == 34 ? WG_DRAIN_REASON_COMPLETE : WG_DRAIN_REASON_EXHAUSTED;
            if (frame && rounds && test->fault)
            {
                ok(info_after.abandoned_records <= 34 - n, "Expected at most %u abandoned records, got %"PRIu64".\n",
                        34 - n, info_after.abandoned_records);
                ok(run->used_rounds == 2, "Got %u rounds.\n", run->used_rounds);
            }
            else if (frame && rounds)
            {
                ok(info_after.abandoned_records == 34 - n, "Expected %u abandoned records, got %"PRIu64".\n", 34 - n,
                        info_after.abandoned_records);
                ok(run->used_rounds == min(rounds + 1, ARRAY_SIZE(charge_admitted)), "Got %u rounds.\n",
                        run->used_rounds);
            }
            break;

        case 6:
            /* pool_straddle: each admitted record of level 1 runs 64 groups of its owner and 64 of its reader, each
             * group 2 Sink records with the ids of the record. A reader runs the groups and the ids of its owner. */
            ok(!values[1], "%u groups of M ran.\n", values[1]);
            for (j = 0; j < 4; j++)
                ok(!(values[4 + j] % 64) && values[4 + j] <= 256, "Reader %u: %u groups.\n", j, values[4 + j]);
            ok(values[5] == values[4] && values[7] == values[6], "Got %u, %u groups of A_Owner and Z_Reader, %u, %u "
                    "groups of Y_Owner and B_Reader.\n", values[4], values[5], values[6], values[7]);
            admitted = (values[4] + values[6]) / 64;
            ok(values[0] == 2 * (values[4] + values[5] + values[6] + values[7]), "Got %u Sink records.\n", values[0]);
            for (j = 0; j < 16; j++)
                ok(values[64 + 16 + j] == values[64 + j] && values[64 + 48 + j] == values[64 + 32 + j],
                        "Sink word %u: %#x, %#x for A_Owner and Z_Reader, %#x, %#x for Y_Owner and B_Reader.\n", j,
                        values[64 + j], values[64 + 16 + j], values[64 + 32 + j], values[64 + 48 + j]);
            for (j = 0, n = 0; j < 64; j++)
                n += vkd3d_popcount(values[64 + j]);
            ok(n == values[0], "Got %u Sink ids for %u Sink records.\n", n, values[0]);
            if (frame && rounds)
            {
                ok(info_after.abandoned_records == 8 - admitted, "Expected %u abandoned records, got %"PRIu64".\n",
                        8 - admitted, info_after.abandoned_records);
                /* The slots of the slot reply. Only the owners keep records. Admission is in slot order, so A_Owner
                 * (before Y_Owner) gets its records admitted first, and Y_Owner keeps records. */
                ok(info_after.pool_state_stride == ((16 + 8 * straddle.slots + 15) & ~15u),
                        "Expected %u slots, got a stride of %u bytes.\n", straddle.slots, info_after.pool_state_stride);
                ok(straddle.owner[0] < straddle.owner[1], "A_Owner slot %u, Y_Owner slot %u.\n", straddle.owner[0],
                        straddle.owner[1]);
                for (j = 0; j < straddle.slots && states; j++)
                    ok(!kept1[j] || j == straddle.owner[0] || j == straddle.owner[1], "Slot %u keeps %u records.\n",
                            j, kept1[j]);
                if (rounds < WG_DRAIN_MAX_ROUNDS)
                {
                    ok(info_after.abandoned_records && (!states || kept1[straddle.owner[1]]),
                            "Expected abandoned records of Y_Owner, got %"PRIu64".\n", info_after.abandoned_records);
                    reason = WG_DRAIN_REASON_EXHAUSTED;
                }
                else
                {
                    reason = WG_DRAIN_REASON_COMPLETE;
                    ok(control.pending[0] == 1, "Expected retention in round 1.\n");
                }
            }
            else
            {
                reason = WG_DRAIN_REASON_COMPLETE;
            }
            if (reason == WG_DRAIN_REASON_COMPLETE)
            {
                ok(admitted == 8 && values[0] == 2048, "Expected 8 records and 2048 Sink records, got %u, %u.\n",
                        admitted, values[0]);
                for (j = 0; j < 64; j++)
                    ok(values[64 + j] == ~0u, "Sink word %u: %#x.\n", j, values[64 + j]);
            }
            break;
    }

    if (frame && rounds)
    {
        fault_word = test->fault ? test->fault_word : reason == WG_DRAIN_REASON_FAULT;
        ok(control.close_reason == reason, "Expected close reason %u, got %u.\n", reason, control.close_reason);
        ok(control.fault == fault_word, "Expected fault %#x, got %#x.\n", fault_word, control.fault);
        ok(control.closes == 1, "Expected 1 close, got %u.\n", control.closes);
        ok(info_after.abandoned_events == (reason != WG_DRAIN_REASON_COMPLETE), "Got %u abandonment events.\n",
                info_after.abandoned_events);
        ok(info_after.abandoned_reasons == (reason != WG_DRAIN_REASON_COMPLETE ? 1u << reason : 0),
                "Got reasons %#x.\n", info_after.abandoned_reasons);
        ok(info_after.abandoned_flags == ((reason != WG_DRAIN_REASON_COMPLETE ? WG_DRAIN_ABANDONED : 0) |
                (test->fault ? WG_DRAIN_ABANDONED_LOWER_BOUND : 0)), "Got flags %#x.\n", info_after.abandoned_flags);
        if (reason == WG_DRAIN_REASON_COMPLETE)
            ok(!info_after.abandoned_records, "Got %"PRIu64" abandoned records.\n", info_after.abandoned_records);
    }

    ID3D12Resource_Release(output);
    ID3D12Resource_Release(backing);
    ID3D12StateObject_Release(pso);
}

void test_workgraph_drain_retention(void)
{
    /* The lab flavour of the amdgpu-wddm engine runs the extra rounds of the draining scheduler on the record pools
     * (AMDGPU_WDDM_WG_LIMITS=rounds=<n>): a level with outputs admits the whole records that fit the next pool, and
     * keeps the other records for the next round. The cases run with a backing memory at which each pool holds the
     * bound of one record (the records then take several rounds), with too few rounds, and with a backing memory at
     * which a pool does not hold one record, which must end in a fault and not in a hang. Each case checks the
     * records, the close reason, the abandoned records, that no record is lost, and 64 KiB after the backing memory.
     * At each close of the lab flavour, the pool states must agree with the abandoned records, and each retained block
     * must begin at a multiple of 16 bytes (an internal contract of the layout). The replies are checked before any
     * GPU work, and a case with a GUID of an older reply must stop before it.
     * The graphs: level_sinks (a chain with an exact oracle), pool_retain (shared readers, empty and nonempty records
     * in one pool, coalescing readers, a diamond, 256-byte entry records, retention at level 2), basic_recursion (8
     * levels), cross_group_sharing (an RW input, with no throttled level), pool_wide_pair (one record of two readers
     * with a grid of 512 each), pool_charge (groups that are not full, blocks of 8-byte records) and pool_straddle
     * (shared readers whose owners are in other subgroup-sized chunks of the distributor, in both slot orders).
     * With VKD3D_TEST_WORKGRAPH_FAULT_INJECTION=1, AMDGPU_WDDM_WG_FAIL=pool-head:<level> makes the retention pass of
     * that level write a head above the capacity of the pool in round 1, pool-records:<level> a head with one record
     * more than the slots, and pool-slot:<level> blocks 16 bytes after their place; pool-caps:<level> gives the passes
     * of round 2 a record capacity of 0 for that pool. The admission and injection passes of round 2 must refuse the
     * pool and set the fault word, and the abandoned record count is a lower bound. Other drivers ignore the switches
     * and give the same records.
     * Each case launches at most 16384 records. */
    static const struct workgraph_retain_case tests[] =
    {
        { "chain", 0, 64, WG_RETAIN_FIT, WG_RETAIN_ORACLE },
        { "chain, too few rounds", 0, 1, WG_RETAIN_FIT, WG_RETAIN_ORACLE },
        { "chain, drain off", 0, 0, WG_RETAIN_MIN, WG_DRAIN_REASON_COMPLETE },
        { "shared, empty, diamond", 1, 64, WG_RETAIN_FIT, WG_RETAIN_ORACLE },
        { "shared, empty, diamond, too few rounds", 1, 0, WG_RETAIN_FIT, WG_RETAIN_ORACLE, 0, true },
        { "recursion", 2, 8, WG_RETAIN_FIT, WG_DRAIN_REASON_COMPLETE },
        { "RW sharing", 3, 4, WG_RETAIN_FIT, WG_DRAIN_REASON_COMPLETE },
        { "two readers", 4, 4, WG_RETAIN_FIT, WG_DRAIN_REASON_COMPLETE },
        { "two readers, grid larger than the pool", 4, 4, WG_RETAIN_MIN, WG_DRAIN_REASON_FAULT, 1 },
        { "two readers, each fits but not both", 4, 4, WG_RETAIN_HALF, WG_DRAIN_REASON_FAULT, 1 },
        { "partial groups", 5, 64, WG_RETAIN_GROUPS, WG_RETAIN_ORACLE },
        { "partial groups, too few rounds", 5, 1, WG_RETAIN_GROUPS, WG_RETAIN_ORACLE },
        { "straddle", 6, 64, WG_RETAIN_FIT, WG_RETAIN_ORACLE },
        { "straddle, too few rounds", 6, 1, WG_RETAIN_FIT, WG_RETAIN_ORACLE },
        { "straddle, drain off", 6, 0, WG_RETAIN_MIN, WG_DRAIN_REASON_COMPLETE },
        /* Round 2: the admission of level 1 and the injection of pool 2 find the invalid head, and level 1 had no
         * records left, so no admission pass admits a record. */
        { "shared, empty, diamond, invalid head of pool 2", 1, 64, WG_RETAIN_FIT, WG_DRAIN_REASON_FAULT, 0, false,
                "pool-head:2", WG_DRAIN_FAULT_PROGRESS | WG_DRAIN_FAULT_ADMIT_HEAD | WG_DRAIN_FAULT_INJECT_HEAD },
        /* Round 2: the injection of pool 1 finds the invalid head, so level 1 has no records to admit. */
        { "partial groups, invalid head of pool 1", 5, 64, WG_RETAIN_GROUPS, WG_DRAIN_REASON_FAULT, 0, false,
                "pool-head:1", WG_DRAIN_FAULT_PROGRESS | WG_DRAIN_FAULT_INJECT_HEAD },
        /* The head of pool 1 has one record more than its slots: the head is in the capacity, and only the injection
         * finds the difference. */
        { "partial groups, records of pool 1 not in its slots", 5, 64, WG_RETAIN_GROUPS, WG_DRAIN_REASON_FAULT, 0,
                false, "pool-records:1", WG_DRAIN_FAULT_PROGRESS | WG_DRAIN_FAULT_INJECT_HEAD },
        { "chain, no round frame", 0, 64, WG_RETAIN_FIT, WG_RETAIN_ORACLE, 0, false, NULL, 0,
                WG_RETAIN_NO_ROUND_FRAME },
        { "chain, no record pools", 0, 64, WG_RETAIN_FIT, WG_RETAIN_ORACLE, 0, false, NULL, 0, WG_RETAIN_NO_POOLS },
        /* The blocks of pool 1 are 16 bytes after their place, with a valid head: only the check of the slots of the
         * injection finds it. */
        { "partial groups, blocks of pool 1 not at their place", 5, 64, WG_RETAIN_GROUPS, WG_DRAIN_REASON_FAULT, 0,
                false, "pool-slot:1", WG_DRAIN_FAULT_PROGRESS | WG_DRAIN_FAULT_INJECT_HEAD },
        /* Round 2 gives pool 1 a record capacity of 0: the pool state is valid, but above the capacity. */
        { "partial groups, pool 1 above its capacity", 5, 64, WG_RETAIN_GROUPS, WG_DRAIN_REASON_FAULT, 0, false,
                "pool-caps:1", WG_DRAIN_FAULT_PROGRESS | WG_DRAIN_FAULT_INJECT_HEAD },
    };
    struct workgraph_retain_run run;
    unsigned int i, steps;
    const char *env;
    HRESULT hr;

    workgraph_check_pool_arithmetic();
    workgraph_check_pool_state_admission();

    if (!workgraph_is_bounded_runner())
    {
        skip("Set VKD3D_TEST_WORKGRAPH_BOUNDED=1 in a runner with a time bound to run the retention cases.\n");
        return;
    }
    memset(&run, 0, sizeof(run));
    if (!init_workgraph_test_context(&run.context))
        return;
    if (!workgraph_drain_expected(run.context.device, &run.frame))
    {
        destroy_workgraph_test_context(&run.context);
        return;
    }
    env = getenv("VKD3D_TEST_WORKGRAPH_FAULT_INJECTION");
    run.fault_injection = env && !strcmp(env, "1");

    run.pools = malloc(sizeof(*run.pools));
    run.values = malloc(WG_RETAIN_VALUES * sizeof(*run.values));
    run.tail_pattern = malloc(64 * 1024);
    ok(run.pools && run.values && run.tail_pattern, "Failed to allocate the case state.\n");
    if (!run.pools || !run.values || !run.tail_pattern)
    {
        free(run.tail_pattern);
        free(run.values);
        free(run.pools);
        destroy_workgraph_test_context(&run.context);
        return;
    }
    for (i = 0; i < 64 * 1024 / sizeof(uint32_t); i++)
        run.tail_pattern[i] = 0x7a11c0deu;

    for (i = 0; i < ARRAY_SIZE(tests); i++)
    {
        char name[16];

        /* VKD3D_TEST_WORKGRAPH_CASE=case<i>. runs only case i. */
        sprintf(name, "case%u.", i);
        if (!workgraph_case_enabled(name))
            continue;
        steps = run.gpu_steps;
        workgraph_run_retain_case(&run, i, &tests[i]);
        if (tests[i].reply != WG_RETAIN_REPLIES)
            ok(run.gpu_steps == steps, "The case ran %u GPU steps after a refused reply.\n", run.gpu_steps - steps);
    }
    vkd3d_test_set_context(NULL);

    hr = ID3D12Device5_GetDeviceRemovedReason(run.context.device);
    ok(hr == S_OK, "Device removed, hr #%x.\n", (int)hr);
    free(run.tail_pattern);
    free(run.values);
    free(run.pools);
    destroy_workgraph_test_context(&run.context);
}

/* shared_divider: the records of each node, and the words of the output. */
#define WG_DIVIDER_RECORDS 32868u
#define WG_DIVIDER_VALUES 2112u

static void workgraph_set_divider(const char *value)
{
#ifdef _WIN32
    SetEnvironmentVariableA("AMDGPU_WDDM_WG_DIVIDER", value);
#else
    if (value)
        setenv("AMDGPU_WDDM_WG_DIVIDER", value, 1);
    else
        unsetenv("AMDGPU_WDDM_WG_DIVIDER");
#endif
}

void test_workgraph_shared_divider(void)
{
    /* A shared reader with 32868 records (shared_divider). The lab flavour of the amdgpu-wddm engine reads
     * AMDGPU_WDDM_WG_DIVIDER=1 when it creates a device: then the distributor splits the workgroups of each node into a
     * primary dispatch of 32768 groups and a secondary dispatch, as on a device with a maxComputeWorkGroupCount[0]
     * below 2^24 - 1. The case runs on a device with the switch, then on a device without it. Each node must run one
     * group for each of its records, and the reader must read each record of its owner once. Other drivers ignore the
     * switch. */
#include "shaders/workgraph/headers/shared_divider.h"
    static const D3D12_NODE_ID entry_id = { u"Entry", 0 };
    D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS wg_reqs;
    D3D12_DISPATCH_GRAPH_DESC dispatch_desc;
    struct test_context_workgraph context;
    struct workgraph_lost_records lost;
    ID3D12Resource *backing, *output;
    D3D12_PROGRAM_IDENTIFIER ident;
    unsigned int pass, i, word;
    ID3D12StateObject *pso;
    uint32_t *values;
    UINT entry_index;
    bool frame;
    UINT size;
    HRESULT hr;

    values = malloc(WG_DIVIDER_VALUES * sizeof(*values));
    ok(!!values, "Failed to allocate the values.\n");
    if (!values)
        return;
    for (pass = 0; pass < 2; pass++)
    {
        vkd3d_test_set_context("Divider %s", pass ? "off" : "on");
        /* The engine reads the switch when it creates the device. */
        workgraph_set_divider(pass ? NULL : "1");
        if (!init_workgraph_test_context(&context))
        {
            workgraph_set_divider(NULL);
            break;
        }
        workgraph_set_divider(NULL);
        if (!workgraph_drain_expected(context.device, &frame))
        {
            destroy_workgraph_test_context(&context);
            break;
        }

        hr = try_create_workgraph_pso(&context, shared_divider_dxil, NULL, &pso);
        ok(hr == S_OK, "Failed to create state object, hr #%x.\n", (int)hr);
        if (!pso || !workgraph_get_program(pso, &ident, &wg_reqs, &entry_index, &entry_id, 1))
        {
            if (pso)
                ID3D12StateObject_Release(pso);
            destroy_workgraph_test_context(&context);
            continue;
        }

        if (frame)
        {
            struct workgraph_slots slots;
            const char *error;
            uint32_t *words;

            /* The CPU side and the shader specialization take the divider from one value of the device. */
            error = workgraph_get_slots(pso, &slots, &words);
            ok(!error, "Slot reply: %s.\n", error);
            free(words);
            if (error)
            {
                ID3D12StateObject_Release(pso);
                destroy_workgraph_test_context(&context);
                continue;
            }
            trace("Distributor: subgroup size %u, divider %u.\n", slots.subgroup_size, slots.wg_divider);
            ok(slots.wg_divider == !pass, "Expected divider %u, got %u.\n", !pass, slots.wg_divider);
        }

        backing = workgraph_create_backing_memory(&context, &wg_reqs);
        output = create_default_buffer(context.context.device, WG_DIVIDER_VALUES * sizeof(*values),
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
        memset(&dispatch_desc, 0, sizeof(dispatch_desc));
        dispatch_desc.Mode = D3D12_DISPATCH_MODE_NODE_CPU_INPUT;
        dispatch_desc.NodeCPUInput.EntrypointIndex = entry_index;
        dispatch_desc.NodeCPUInput.NumRecords = 1;
        workgraph_record_dispatch(&context, context.context.list, &ident, backing, wg_reqs.MinSizeInBytes, output,
                &dispatch_desc);
        workgraph_read_output(&context, output, values, WG_DIVIDER_VALUES);

        ok(values[0] == WG_DIVIDER_RECORDS && values[1] == WG_DIVIDER_RECORDS && values[4] == WG_DIVIDER_RECORDS,
                "Expected %u groups each, got %u Owner, %u Reader, %u A_Pad.\n", WG_DIVIDER_RECORDS, values[0],
                values[1], values[4]);
        ok(!values[2], "%u records have wrong contents.\n", values[2]);
        ok(!values[3], "%u records arrived more than once.\n", values[3]);
        for (i = 0; i < (WG_DIVIDER_RECORDS + 31) / 32; i++)
        {
            word = i + 1 < (WG_DIVIDER_RECORDS + 31) / 32 ? ~0u : (1u << (WG_DIVIDER_RECORDS % 32)) - 1;
            ok(values[16 + i] == word && values[1056 + i] == word, "Word %u: Owner %#x, Reader %#x.\n", i,
                    values[16 + i], values[1056 + i]);
        }

        if (frame)
        {
            memset(&lost, 0, sizeof(lost));
            size = sizeof(lost);
            hr = ID3D12StateObject_GetPrivateData(pso, &workgraph_status_guid, &size, &lost);
            ok(hr == S_OK && size == sizeof(lost), "Failed to get the lost records, hr #%x.\n", (int)hr);
            ok(!lost.events && !lost.records, "Lost %"PRIu64" records in %"PRIu64" events.\n", lost.records,
                    lost.events);
        }

        hr = ID3D12Device5_GetDeviceRemovedReason(context.device);
        ok(hr == S_OK, "Device removed, hr #%x.\n", (int)hr);
        ID3D12Resource_Release(output);
        if (backing)
            ID3D12Resource_Release(backing);
        ID3D12StateObject_Release(pso);
        destroy_workgraph_test_context(&context);
    }
    vkd3d_test_set_context(NULL);
    free(values);
}

void test_workgraph_cpu_dispatch_offset(void)
{
#include "shaders/workgraph/headers/cpu_dispatch_offset.h"
    static const D3D12_NODE_ID entry_ids[] =
    {
        { u"ThreadEmpty", 0 },
        { u"ThreadRec", 0 },
        { u"CoalesceEmpty", 0 },
        { u"CoalesceRec", 0 },
    };
    static const struct
    {
        const char *name;
        unsigned int entry;
        uint32_t count;
        bool has_records;
    } cases[] =
    {
        { "thread empty 32767",   0, 32767, false },
        { "thread empty 32768",   0, 32768, false },
        { "thread empty 32769",   0, 32769, false },
        { "thread empty 65536",   0, 65536, false },
        { "thread rec 32767",     1, 32767, true  },
        { "thread rec 32768",     1, 32768, true  },
        { "thread rec 32769",     1, 32769, true  },
        { "coalesce empty 32767", 2, 32767, false },
        { "coalesce empty 32768", 2, 32768, false },
        { "coalesce empty 32769", 2, 32769, false },
        { "coalesce empty 65536", 2, 65536, false },
        { "coalesce rec 32767",   3, 32767, true  },
        { "coalesce rec 32768",   3, 32768, true  },
        { "coalesce rec 32769",   3, 32769, true  },
    };
    D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS wg_reqs;
    struct test_context_workgraph context;
    D3D12_DISPATCH_GRAPH_DESC dispatch_desc;
    D3D12_PROGRAM_IDENTIFIER ident;
    ID3D12Resource *backing = NULL;
    ID3D12Resource *output = NULL;
    ID3D12StateObject *pso = NULL;
    UINT entry_index[ARRAY_SIZE(entry_ids)];
    uint32_t *records = NULL;
    uint32_t values[2];
    unsigned int i;
    HRESULT hr;

    if (!init_workgraph_test_context(&context))
        return;

    hr = try_create_workgraph_pso(&context, cpu_dispatch_offset_dxil, NULL, &pso);
    ok(hr == S_OK, "Failed to create state object, hr #%x.\n", (int)hr);
    if (!pso)
    {
        destroy_workgraph_test_context(&context);
        return;
    }

    if (!workgraph_get_program(pso, &ident, &wg_reqs, entry_index, entry_ids, ARRAY_SIZE(entry_ids)))
        goto out_pso;

    records = malloc(32769u * sizeof(*records));
    ok(records != NULL, "Failed to allocate CPU records.\n");
    if (!records)
        goto out_pso;
    for (i = 0; i < 32769u; i++)
        records[i] = i + 1u;

    backing = workgraph_create_backing_memory(&context, &wg_reqs);

    for (i = 0; i < ARRAY_SIZE(cases); i++)
    {
        uint32_t expected_sum = (uint32_t)(((uint64_t)cases[i].count * (cases[i].count + 1u)) / 2u);

        vkd3d_test_set_context("%s", cases[i].name);
        output = workgraph_create_zeroed_output(&context, 4 * 1024);

        memset(&dispatch_desc, 0, sizeof(dispatch_desc));
        dispatch_desc.Mode = D3D12_DISPATCH_MODE_NODE_CPU_INPUT;
        dispatch_desc.NodeCPUInput.EntrypointIndex = entry_index[cases[i].entry];
        dispatch_desc.NodeCPUInput.NumRecords = cases[i].count;
        if (cases[i].has_records)
        {
            dispatch_desc.NodeCPUInput.pRecords = records;
            dispatch_desc.NodeCPUInput.RecordStrideInBytes = sizeof(*records);
        }

        workgraph_record_dispatch(&context, context.context.list, &ident, backing, wg_reqs.MinSizeInBytes,
                output, &dispatch_desc);
        workgraph_read_output(&context, output, values, ARRAY_SIZE(values));

        ok(values[0] == cases[i].count, "Expected %u invocations, got %u.\n", cases[i].count, values[0]);
        if (cases[i].has_records)
            ok(values[1] == expected_sum, "Expected sum %u, got %u.\n", expected_sum, values[1]);

        ID3D12Resource_Release(output);
    }
    vkd3d_test_set_context(NULL);

    hr = ID3D12Device5_GetDeviceRemovedReason(context.device);
    ok(hr == S_OK, "Device removed, hr #%x.\n", (int)hr);

    if (backing)
        ID3D12Resource_Release(backing);
    free(records);
out_pso:
    ID3D12StateObject_Release(pso);
    destroy_workgraph_test_context(&context);
}

void test_workgraph_broadcast_grid_override(void)
{
    static const struct
    {
        const WCHAR *program_name;
        const UINT grid[3];
        bool has_override;
        uint32_t expected_single;
        uint32_t expected_double;
        uint32_t expected_mask;
    } cases[] =
    {
        { u"GridOverrideA", { 7, 1, 1 }, true,  7, 14, 0x7fu },
        { u"GridOverrideB", { 3, 1, 1 }, true,  3,  6, 0x07u },
        { u"GridDefault",   { 2, 1, 1 }, false, 2,  4, 0x03u },
    };
    static const D3D12_NODE_ID entry_id = { u"Launch", 0 };
    D3D12_BROADCASTING_LAUNCH_OVERRIDES overrides[ARRAY_SIZE(cases)];
    D3D12_WORK_GRAPH_DESC wg_descs[ARRAY_SIZE(cases)];
    D3D12_NODE explicit_nodes[ARRAY_SIZE(cases)];
    D3D12_STATE_SUBOBJECT subobjects[2 + ARRAY_SIZE(cases)];
    D3D12_GLOBAL_ROOT_SIGNATURE grs_desc;
    D3D12_DXIL_LIBRARY_DESC dxil_desc;
    D3D12_STATE_OBJECT_DESC pso_desc;
    ID3D12StateObjectProperties1 *props1 = NULL;
    ID3D12WorkGraphProperties *wg_props = NULL;
    struct test_context_workgraph context;
    ID3D12StateObject *pso = NULL;
    ID3D12Resource *output = NULL;
    unsigned int i, rec_case;
    HRESULT hr;

#include "shaders/workgraph/headers/broadcast_grid_override.h"

    if (!init_workgraph_test_context(&context))
        return;

    memset(overrides, 0, sizeof(overrides));
    memset(wg_descs, 0, sizeof(wg_descs));
    memset(explicit_nodes, 0, sizeof(explicit_nodes));
    memset(subobjects, 0, sizeof(subobjects));
    memset(&dxil_desc, 0, sizeof(dxil_desc));
    memset(&pso_desc, 0, sizeof(pso_desc));

    dxil_desc.DXILLibrary = broadcast_grid_override_dxil;
    grs_desc.pGlobalRootSignature = context.default_root_uav_rs;

    subobjects[0].Type = D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY;
    subobjects[0].pDesc = &dxil_desc;
    subobjects[1].Type = D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE;
    subobjects[1].pDesc = &grs_desc;

    for (i = 0; i < ARRAY_SIZE(cases); i++)
    {
        wg_descs[i].ProgramName = cases[i].program_name;
        wg_descs[i].Flags = D3D12_WORK_GRAPH_FLAG_NONE;
        wg_descs[i].NumEntrypoints = 1;
        wg_descs[i].pEntrypoints = &entry_id;
        if (cases[i].has_override)
        {
            overrides[i].pDispatchGrid = cases[i].grid;
            explicit_nodes[i].NodeType = D3D12_NODE_TYPE_SHADER;
            explicit_nodes[i].Shader.Shader = u"Launch";
            explicit_nodes[i].Shader.OverridesType = D3D12_NODE_OVERRIDES_TYPE_BROADCASTING_LAUNCH;
            explicit_nodes[i].Shader.pBroadcastingLaunchOverrides = &overrides[i];
            wg_descs[i].NumExplicitlyDefinedNodes = 1;
            wg_descs[i].pExplicitlyDefinedNodes = &explicit_nodes[i];
        }
        subobjects[2 + i].Type = D3D12_STATE_SUBOBJECT_TYPE_WORK_GRAPH;
        subobjects[2 + i].pDesc = &wg_descs[i];
    }

    pso_desc.Type = D3D12_STATE_OBJECT_TYPE_EXECUTABLE;
    pso_desc.NumSubobjects = ARRAY_SIZE(subobjects);
    pso_desc.pSubobjects = subobjects;

    hr = ID3D12Device5_CreateStateObject(context.device, &pso_desc, &IID_ID3D12StateObject, (void **)&pso);
    ok(hr == S_OK && pso, "Failed to create multi-program state object, hr %#x.\n", (int)hr);
    if (FAILED(hr) || !pso)
        goto done;

    hr = ID3D12StateObject_QueryInterface(pso, &IID_ID3D12StateObjectProperties1, (void **)&props1);
    ok(hr == S_OK, "Failed to query ID3D12StateObjectProperties1, hr %#x.\n", (int)hr);
    hr = ID3D12StateObject_QueryInterface(pso, &IID_ID3D12WorkGraphProperties, (void **)&wg_props);
    ok(hr == S_OK, "Failed to query ID3D12WorkGraphProperties, hr %#x.\n", (int)hr);
    if (!props1 || !wg_props)
        goto done;

    for (i = 0; i < ARRAY_SIZE(cases); i++)
    {
        D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS wg_reqs;
        D3D12_PROGRAM_IDENTIFIER ident;
        ID3D12Resource *backing;
        UINT wg_index, entry_index;

        ident = ID3D12StateObjectProperties1_GetProgramIdentifier(props1, cases[i].program_name);
        wg_index = ID3D12WorkGraphProperties_GetWorkGraphIndex(wg_props, cases[i].program_name);
        ID3D12WorkGraphProperties_GetWorkGraphMemoryRequirements(wg_props, wg_index, &wg_reqs);
        entry_index = ID3D12WorkGraphProperties_GetEntrypointIndex(wg_props, wg_index, entry_id);
        ok(entry_index != UINT_MAX, "Program %u missing Launch entry point.\n", i);
        backing = workgraph_create_backing_memory(&context, &wg_reqs);

        for (rec_case = 0; rec_case < 2; rec_case++)
        {
            D3D12_DISPATCH_GRAPH_DESC dispatch_desc;
            uint32_t values[4] = { 0, 0, 0, 0 };
            uint32_t expected_count = rec_case == 0 ? cases[i].expected_single : cases[i].expected_double;

            output = workgraph_create_zeroed_output(&context, sizeof(values));

            memset(&dispatch_desc, 0, sizeof(dispatch_desc));
            dispatch_desc.Mode = D3D12_DISPATCH_MODE_NODE_CPU_INPUT;
            dispatch_desc.NodeCPUInput.EntrypointIndex = entry_index;
            dispatch_desc.NodeCPUInput.NumRecords = rec_case == 0 ? 1 : 2;

            workgraph_record_dispatch(&context, context.context.list, &ident, backing, wg_reqs.MinSizeInBytes,
                    output, &dispatch_desc);
            workgraph_read_output(&context, output, values, ARRAY_SIZE(values));
            ID3D12Resource_Release(output);
            output = NULL;

            ok(values[0] == expected_count && values[1] == cases[i].expected_mask,
                    "Program %u (records=%u): got count=%u mask=%#x, expected count=%u mask=%#x.\n",
                    i, dispatch_desc.NodeCPUInput.NumRecords, values[0], values[1],
                    expected_count, cases[i].expected_mask);
        }

        if (backing)
            ID3D12Resource_Release(backing);
    }

    /* Validate static vs dynamic grid override compatibility and 64-bit bounds. */
    {
        static const struct
        {
            const char *label;
            const WCHAR *shader_name;
            bool set_dispatch_grid;
            bool set_max_grid;
            UINT grid[3];
            HRESULT expected_hr;
        } validation_cases[] =
        {
            { "max_grid_on_static",     u"Launch",    false, true,  { 4, 1, 1 },         E_INVALIDARG },
            { "dispatch_grid_on_dyn",   u"LaunchDyn", true,  false, { 4, 1, 1 },         E_INVALIDARG },
            { "axis_over_65535",        u"Launch",    true,  false, { 65536, 1, 1 },     E_INVALIDARG },
            { "product_over_24bit",     u"Launch",    true,  false, { 4096, 4096, 1 },   E_INVALIDARG },
            { "zero_axis",              u"Launch",    true,  false, { 0, 1, 1 },         E_INVALIDARG },
            { "dyn_product_over_24bit", u"LaunchDyn", false, true,  { 4096, 4096, 1 },   E_INVALIDARG },
            { "both_grid_overrides",    u"Launch",    true,  true,  { 4, 1, 1 },         E_INVALIDARG },
            { "valid_max_grid_on_dyn",  u"LaunchDyn", false, true,  { 4, 1, 1 },         S_OK },
        };

        for (i = 0; i < ARRAY_SIZE(validation_cases); i++)
        {
            D3D12_BROADCASTING_LAUNCH_OVERRIDES val_override;
            D3D12_STATE_SUBOBJECT val_subobjects[3];
            D3D12_WORK_GRAPH_DESC val_wg;
            D3D12_STATE_OBJECT_DESC val_desc;
            D3D12_NODE_ID val_entry;
            D3D12_NODE val_node;
            ID3D12StateObject *val_pso = NULL;
            BOOL is_entry_true = TRUE;

            memset(&val_override, 0, sizeof(val_override));
            memset(&val_subobjects, 0, sizeof(val_subobjects));
            memset(&val_wg, 0, sizeof(val_wg));
            memset(&val_desc, 0, sizeof(val_desc));
            memset(&val_node, 0, sizeof(val_node));

            if (validation_cases[i].set_dispatch_grid)
                val_override.pDispatchGrid = validation_cases[i].grid;
            if (validation_cases[i].set_max_grid)
                val_override.pMaxDispatchGrid = validation_cases[i].grid;
            val_override.pProgramEntry = &is_entry_true;

            val_node.NodeType = D3D12_NODE_TYPE_SHADER;
            val_node.Shader.Shader = validation_cases[i].shader_name;
            val_node.Shader.OverridesType = D3D12_NODE_OVERRIDES_TYPE_BROADCASTING_LAUNCH;
            val_node.Shader.pBroadcastingLaunchOverrides = &val_override;

            val_entry.Name = validation_cases[i].shader_name;
            val_entry.ArrayIndex = 0;

            val_wg.ProgramName = u"GridValidation";
            val_wg.Flags = D3D12_WORK_GRAPH_FLAG_NONE;
            val_wg.NumEntrypoints = 1;
            val_wg.pEntrypoints = &val_entry;
            val_wg.NumExplicitlyDefinedNodes = 1;
            val_wg.pExplicitlyDefinedNodes = &val_node;

            val_subobjects[0].Type = D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY;
            val_subobjects[0].pDesc = &dxil_desc;
            val_subobjects[1].Type = D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE;
            val_subobjects[1].pDesc = &grs_desc;
            val_subobjects[2].Type = D3D12_STATE_SUBOBJECT_TYPE_WORK_GRAPH;
            val_subobjects[2].pDesc = &val_wg;

            val_desc.Type = D3D12_STATE_OBJECT_TYPE_EXECUTABLE;
            val_desc.NumSubobjects = ARRAY_SIZE(val_subobjects);
            val_desc.pSubobjects = val_subobjects;

            hr = ID3D12Device5_CreateStateObject(context.device, &val_desc,
                    &IID_ID3D12StateObject, (void **)&val_pso);
            ok(hr == validation_cases[i].expected_hr,
                    "Validation case %s: got hr %#x, expected %#x.\n",
                    validation_cases[i].label, (int)hr, (int)validation_cases[i].expected_hr);
            if (val_pso)
                ID3D12StateObject_Release(val_pso);
        }
    }

done:
    if (output)
        ID3D12Resource_Release(output);
    if (wg_props)
        ID3D12WorkGraphProperties_Release(wg_props);
    if (props1)
        ID3D12StateObjectProperties1_Release(props1);
    if (pso)
        ID3D12StateObject_Release(pso);
    destroy_workgraph_test_context(&context);
}

static void test_workgraph_program_export_isolation_variant(bool ddi)
{
#include "shaders/workgraph/headers/broadcast_grid_override.h"
#include "shaders/workgraph/headers/program_export_isolation_a.h"
#include "shaders/workgraph/headers/program_export_isolation_b.h"
    static const WCHAR *program_names[] = { u"ExportIsolationA", u"ExportIsolationB" };
    static const WCHAR *export_names[] = { u"LaunchA", u"LaunchB" };
    static const D3D12_NODE_ID launch_id = { u"Launch", 0 };
    static const UINT grids[][3] = { { 2, 1, 1 }, { 7, 1, 1 } };
    static const unsigned int order[] = { 0, 1, 0 };
    D3D12_BROADCASTING_LAUNCH_OVERRIDES overrides[2];
    D3D12_DXIL_LIBRARY_DESC libraries[4];
    D3D12_EXPORT_DESC exports[4];
    D3D12_NODE nodes[2];
    D3D12_WORK_GRAPH_DESC graphs[2];
    D3D12_STATE_SUBOBJECT subobjects[7];
    D3D12_GLOBAL_ROOT_SIGNATURE grs_desc;
    D3D12_STATE_OBJECT_DESC pso_desc;
    ID3D12StateObjectProperties1 *props1 = NULL;
    ID3D12WorkGraphProperties *wg_props = NULL;
    struct test_context_workgraph context;
    ID3D12StateObject *pso = NULL;
    unsigned int i;
    HRESULT hr;

    if (!init_workgraph_test_context(&context))
        return;
    if (ddi && !workgraph_is_vkd3d_proton(context.device))
    {
        skip("The DDI graph flag is a flag of vkd3d-proton.\n");
        destroy_workgraph_test_context(&context);
        return;
    }

    memset(overrides, 0, sizeof(overrides));
    memset(libraries, 0, sizeof(libraries));
    memset(exports, 0, sizeof(exports));
    memset(nodes, 0, sizeof(nodes));
    memset(graphs, 0, sizeof(graphs));
    memset(subobjects, 0, sizeof(subobjects));
    memset(&pso_desc, 0, sizeof(pso_desc));
    grs_desc.pGlobalRootSignature = context.default_root_uav_rs;

    for (i = 0; i < ARRAY_SIZE(libraries); i++)
    {
        /* LaunchA/B share one NodeID. UnusedA/B share a different NodeID,
         * but neither unused export belongs to either public graph. */
        exports[i].Name = i < 2 ? export_names[i] : (i == 2 ? u"UnusedA" : u"UnusedB");
        exports[i].ExportToRename = i < 2 ? u"Launch" : u"LaunchDyn";
        libraries[i].DXILLibrary = i == 0 ? program_export_isolation_a_dxil :
                i == 1 ? program_export_isolation_b_dxil : broadcast_grid_override_dxil;
        libraries[i].NumExports = 1;
        libraries[i].pExports = &exports[i];
        subobjects[i].Type = D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY;
        subobjects[i].pDesc = &libraries[i];

        if (i >= ARRAY_SIZE(graphs))
            continue;

        overrides[i].pDispatchGrid = grids[i];
        nodes[i].NodeType = D3D12_NODE_TYPE_SHADER;
        nodes[i].Shader.Shader = export_names[i];
        nodes[i].Shader.OverridesType = D3D12_NODE_OVERRIDES_TYPE_BROADCASTING_LAUNCH;
        nodes[i].Shader.pBroadcastingLaunchOverrides = &overrides[i];
        graphs[i].ProgramName = program_names[i];
        graphs[i].Flags = ddi ? (D3D12_WORK_GRAPH_FLAGS)0x80000000u : D3D12_WORK_GRAPH_FLAG_NONE;
        graphs[i].NumEntrypoints = 1;
        graphs[i].pEntrypoints = &launch_id;
        graphs[i].NumExplicitlyDefinedNodes = 1;
        graphs[i].pExplicitlyDefinedNodes = &nodes[i];
        subobjects[5 + i].Type = D3D12_STATE_SUBOBJECT_TYPE_WORK_GRAPH;
        subobjects[5 + i].pDesc = &graphs[i];
    }

    subobjects[4].Type = D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE;
    subobjects[4].pDesc = &grs_desc;
    pso_desc.Type = D3D12_STATE_OBJECT_TYPE_EXECUTABLE;
    pso_desc.NumSubobjects = ARRAY_SIZE(subobjects);
    pso_desc.pSubobjects = subobjects;

    hr = ID3D12Device5_CreateStateObject(context.device, &pso_desc,
            &IID_ID3D12StateObject, (void **)&pso);
    ok(hr == S_OK && pso, "Failed to create two isolated graphs, hr %#x.\n", (int)hr);
    if (FAILED(hr) || !pso)
        goto done;

    hr = ID3D12StateObject_QueryInterface(pso, &IID_ID3D12StateObjectProperties1, (void **)&props1);
    ok(hr == S_OK && props1, "Failed to query state object properties, hr %#x.\n", (int)hr);
    hr = ID3D12StateObject_QueryInterface(pso, &IID_ID3D12WorkGraphProperties, (void **)&wg_props);
    ok(hr == S_OK && wg_props, "Failed to query work graph properties, hr %#x.\n", (int)hr);
    if (!props1 || !wg_props)
        goto done;

    ok(ID3D12WorkGraphProperties_GetNumWorkGraphs(wg_props) == 2,
            "Expected two work graphs.\n");
    for (i = 0; i < ARRAY_SIZE(order); i++)
    {
        D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS reqs;
        D3D12_DISPATCH_GRAPH_DESC dispatch_desc;
        D3D12_PROGRAM_IDENTIFIER ident;
        D3D12_NODE_ID entry_id;
        ID3D12Resource *backing, *output;
        uint32_t values[3];
        UINT graph_index, entry_index;
        unsigned int graph = order[i];

        vkd3d_test_set_context("%s graph %u, dispatch %u", ddi ? "DDI" : "public", graph, i);
        graph_index = ID3D12WorkGraphProperties_GetWorkGraphIndex(wg_props, program_names[graph]);
        ok(graph_index != UINT_MAX, "Missing graph %u.\n", graph);
        if (graph_index == UINT_MAX)
            continue;
        ok(ID3D12WorkGraphProperties_GetNumNodes(wg_props, graph_index) == 1,
                "Graph %u must contain only its selected export.\n", graph);
        ok(ID3D12WorkGraphProperties_GetNumEntrypoints(wg_props, graph_index) == 1,
                "Graph %u must contain one entry point.\n", graph);
        entry_id = ID3D12WorkGraphProperties_GetEntrypointID(wg_props, graph_index, 0);
        ok(export_strequal(entry_id.Name, launch_id.Name) && entry_id.ArrayIndex == 0,
                "Graph %u has the wrong entry point.\n", graph);
        entry_index = ID3D12WorkGraphProperties_GetEntrypointIndex(wg_props, graph_index, launch_id);
        ok(entry_index != UINT_MAX, "Missing Launch in graph %u.\n", graph);
        if (entry_index == UINT_MAX)
            continue;

        ident = ID3D12StateObjectProperties1_GetProgramIdentifier(props1, program_names[graph]);
        ID3D12WorkGraphProperties_GetWorkGraphMemoryRequirements(wg_props, graph_index, &reqs);
        backing = workgraph_create_backing_memory(&context, &reqs);
        output = workgraph_create_zeroed_output(&context, sizeof(values));
        memset(&dispatch_desc, 0, sizeof(dispatch_desc));
        dispatch_desc.Mode = D3D12_DISPATCH_MODE_NODE_CPU_INPUT;
        dispatch_desc.NodeCPUInput.EntrypointIndex = entry_index;
        dispatch_desc.NodeCPUInput.NumRecords = 1;
        workgraph_record_dispatch(&context, context.context.list, &ident, backing,
                reqs.MinSizeInBytes, output, &dispatch_desc);
        workgraph_read_output(&context, output, values, ARRAY_SIZE(values));
        ok(values[0] == grids[graph][0] && values[1] == (1u << grids[graph][0]) - 1,
                "Graph %u wrote count %u and mask %#x.\n", graph, values[0], values[1]);
        ok(values[2] == grids[graph][0] * (graph + 1),
                "Graph %u used the wrong source shader (marker %u).\n", graph, values[2]);
        ID3D12Resource_Release(output);
        if (backing)
            ID3D12Resource_Release(backing);
    }
    vkd3d_test_set_context(NULL);

done:
    if (wg_props)
        ID3D12WorkGraphProperties_Release(wg_props);
    if (props1)
        ID3D12StateObjectProperties1_Release(props1);
    if (pso)
        ID3D12StateObject_Release(pso);
    destroy_workgraph_test_context(&context);
}

static void test_workgraph_program_export_implicit(bool include_all)
{
#include "shaders/workgraph/headers/program_export_rank.h"
    static const WCHAR *names[] = { u"Zeta", u"Alpha" };
    static const D3D12_NODE_ID launch_id = { u"Launch", 0 };
    D3D12_DXIL_LIBRARY_DESC library;
    D3D12_EXPORT_DESC exports[2];
    D3D12_STATE_SUBOBJECT subobjects[3];
    D3D12_GLOBAL_ROOT_SIGNATURE grs_desc;
    D3D12_WORK_GRAPH_DESC graph;
    D3D12_STATE_OBJECT_DESC desc;
    ID3D12WorkGraphProperties *props = NULL;
    ID3D12StateObjectProperties1 *props1 = NULL;
    struct test_context_workgraph context;
    ID3D12StateObject *pso = NULL;
    unsigned int i;
    HRESULT hr;

    if (!init_workgraph_test_context(&context))
        return;

    memset(&library, 0, sizeof(library));
    memset(exports, 0, sizeof(exports));
    memset(subobjects, 0, sizeof(subobjects));
    memset(&graph, 0, sizeof(graph));
    memset(&desc, 0, sizeof(desc));
    for (i = 0; i < ARRAY_SIZE(exports); i++)
        exports[i].Name = names[i];
    library.DXILLibrary = program_export_rank_dxil;
    library.NumExports = ARRAY_SIZE(exports);
    library.pExports = exports;
    subobjects[0].Type = D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY;
    subobjects[0].pDesc = &library;
    grs_desc.pGlobalRootSignature = context.default_root_uav_rs;
    subobjects[1].Type = D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE;
    subobjects[1].pDesc = &grs_desc;
    graph.ProgramName = include_all ? u"ExportIncludeAll" : u"ExportEntrypoint";
    graph.Flags = include_all ? D3D12_WORK_GRAPH_FLAG_INCLUDE_ALL_AVAILABLE_NODES :
            D3D12_WORK_GRAPH_FLAG_NONE;
    graph.NumEntrypoints = include_all ? 0 : 1;
    graph.pEntrypoints = include_all ? NULL : &launch_id;
    subobjects[2].Type = D3D12_STATE_SUBOBJECT_TYPE_WORK_GRAPH;
    subobjects[2].pDesc = &graph;
    desc.Type = D3D12_STATE_OBJECT_TYPE_EXECUTABLE;
    desc.NumSubobjects = ARRAY_SIZE(subobjects);
    desc.pSubobjects = subobjects;

    hr = ID3D12Device5_CreateStateObject(context.device, &desc,
            &IID_ID3D12StateObject, (void **)&pso);
    ok(hr == S_OK && pso, "%s with duplicate NodeID failed, hr %#x.\n",
            include_all ? "INCLUDE_ALL" : "pEntrypoints", (int)hr);
    if (pso)
    {
        hr = ID3D12StateObject_QueryInterface(pso, &IID_ID3D12WorkGraphProperties, (void **)&props);
        ok(hr == S_OK && props, "Failed to query work graph properties, hr %#x.\n", (int)hr);
        hr = ID3D12StateObject_QueryInterface(pso, &IID_ID3D12StateObjectProperties1, (void **)&props1);
        ok(hr == S_OK && props1, "Failed to query state object properties, hr %#x.\n", (int)hr);
        if (props)
        {
            ok(ID3D12WorkGraphProperties_GetNumNodes(props, 0) == 1,
                    "%s must add one shader per NodeID.\n", include_all ? "INCLUDE_ALL" : "pEntrypoints");
            ok(ID3D12WorkGraphProperties_GetNumEntrypoints(props, 0) == 1,
                    "%s must keep one program entry.\n", include_all ? "INCLUDE_ALL" : "pEntrypoints");
        }
        if (props && props1)
        {
            D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS reqs;
            D3D12_DISPATCH_GRAPH_DESC dispatch_desc;
            D3D12_PROGRAM_IDENTIFIER ident;
            ID3D12Resource *backing, *output;
            uint32_t value;

            ident = ID3D12StateObjectProperties1_GetProgramIdentifier(props1, graph.ProgramName);
            ID3D12WorkGraphProperties_GetWorkGraphMemoryRequirements(props, 0, &reqs);
            backing = workgraph_create_backing_memory(&context, &reqs);
            output = workgraph_create_zeroed_output(&context, sizeof(value));
            memset(&dispatch_desc, 0, sizeof(dispatch_desc));
            dispatch_desc.Mode = D3D12_DISPATCH_MODE_NODE_CPU_INPUT;
            dispatch_desc.NodeCPUInput.NumRecords = 1;
            workgraph_record_dispatch(&context, context.context.list, &ident, backing,
                    reqs.MinSizeInBytes, output, &dispatch_desc);
            workgraph_read_output(&context, output, &value, 1);
            ok(value == 1, "%s selected the later DXIL export (result %u).\n",
                    include_all ? "INCLUDE_ALL" : "pEntrypoints", value);
            ID3D12Resource_Release(output);
            if (backing)
                ID3D12Resource_Release(backing);
        }
        if (props1)
            ID3D12StateObjectProperties1_Release(props1);
        if (props)
        {
            ID3D12WorkGraphProperties_Release(props);
        }
        ID3D12StateObject_Release(pso);
    }
    destroy_workgraph_test_context(&context);
}

void test_workgraph_program_export_isolation(void)
{
    test_workgraph_program_export_isolation_variant(false);
    test_workgraph_program_export_isolation_variant(true);
    test_workgraph_program_export_implicit(false);
    test_workgraph_program_export_implicit(true);
}

void test_workgraph_cross_group_sharing_counter(void)
{
    static const struct
    {
        const char *label;
        const WCHAR *producer;
        uint32_t expected_launches;
    } variants[] =
    {
        { "fixed",    u"ProducerFixed",    4u },
        { "field",    u"ProducerField",    4u },
        { "big",      u"ProducerBig",      65536u },
        { "bigfield", u"ProducerBigField", 65536u },
    };
    struct test_context_workgraph context;
    unsigned int i;

#include "shaders/workgraph/headers/cross_group_sharing_counter.h"

    if (!init_workgraph_test_context(&context))
        return;

    for (i = 0; i < ARRAY_SIZE(variants); i++)
    {
        D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS wg_reqs;
        D3D12_DISPATCH_GRAPH_DESC dispatch_desc;
        D3D12_PROGRAM_IDENTIFIER ident;
        D3D12_NODE_ID entry_id;
        ID3D12StateObject *pso = NULL;
        ID3D12Resource *backing = NULL;
        ID3D12Resource *output = NULL;
        uint32_t values[4] = { 0, 0, 0, 0 };
        UINT entry_index = 0;
        HRESULT hr;

        vkd3d_test_set_context("%s", variants[i].label);
        entry_id.Name = variants[i].producer;
        entry_id.ArrayIndex = 0;

        hr = try_create_workgraph_pso(&context, cross_group_sharing_counter_dxil, variants[i].producer, &pso);
        ok(hr == S_OK && pso, "Failed to create state object, hr %#x.\n", (int)hr);
        if (FAILED(hr) || !pso)
            continue;

        if (!workgraph_get_program(pso, &ident, &wg_reqs, &entry_index, &entry_id, 1))
        {
            ID3D12StateObject_Release(pso);
            continue;
        }

        backing = workgraph_create_backing_memory(&context, &wg_reqs);
        output = workgraph_create_zeroed_output(&context, sizeof(values));

        memset(&dispatch_desc, 0, sizeof(dispatch_desc));
        dispatch_desc.Mode = D3D12_DISPATCH_MODE_NODE_CPU_INPUT;
        dispatch_desc.NodeCPUInput.EntrypointIndex = entry_index;
        dispatch_desc.NodeCPUInput.NumRecords = 1;

        workgraph_record_dispatch(&context, context.context.list, &ident, backing, wg_reqs.MinSizeInBytes,
                output, &dispatch_desc);
        workgraph_read_output(&context, output, values, ARRAY_SIZE(values));

        ok(values[0] == 1u && values[1] == variants[i].expected_launches,
                "%s: got finished=%u launches=%u, expected finished=1 launches=%u.\n",
                variants[i].label, values[0], values[1], variants[i].expected_launches);

        ID3D12Resource_Release(output);
        if (backing)
            ID3D12Resource_Release(backing);
        ID3D12StateObject_Release(pso);
    }

    /* A fixed grid can be resolved through the DDI even when the record has
     * SV_DispatchGrid. Check an explicit API override as well as the default
     * ProducerField case above. */
    {
        static const UINT grid[3] = { 4, 1, 1 };
        D3D12_BROADCASTING_LAUNCH_OVERRIDES grid_override;
        D3D12_NODE_ID entry_id = { u"ProducerField", 0 };
        D3D12_GLOBAL_ROOT_SIGNATURE grs_desc;
        D3D12_STATE_SUBOBJECT subobjects[3];
        D3D12_DXIL_LIBRARY_DESC dxil_desc;
        D3D12_WORK_GRAPH_DESC wg_desc;
        D3D12_STATE_OBJECT_DESC pso_desc;
        D3D12_NODE override_node;
        ID3D12StateObject *pso = NULL;
        HRESULT hr;

        memset(&grid_override, 0, sizeof(grid_override));
        memset(&override_node, 0, sizeof(override_node));
        memset(&wg_desc, 0, sizeof(wg_desc));
        memset(&dxil_desc, 0, sizeof(dxil_desc));
        memset(subobjects, 0, sizeof(subobjects));
        memset(&pso_desc, 0, sizeof(pso_desc));
        grid_override.pDispatchGrid = grid;
        override_node.NodeType = D3D12_NODE_TYPE_SHADER;
        override_node.Shader.Shader = u"LaunchField";
        override_node.Shader.OverridesType = D3D12_NODE_OVERRIDES_TYPE_BROADCASTING_LAUNCH;
        override_node.Shader.pBroadcastingLaunchOverrides = &grid_override;
        wg_desc.ProgramName = u"StaticRecordGridOverride";
        wg_desc.Flags = D3D12_WORK_GRAPH_FLAG_INCLUDE_ALL_AVAILABLE_NODES;
        wg_desc.NumEntrypoints = 1;
        wg_desc.pEntrypoints = &entry_id;
        wg_desc.NumExplicitlyDefinedNodes = 1;
        wg_desc.pExplicitlyDefinedNodes = &override_node;
        dxil_desc.DXILLibrary = cross_group_sharing_counter_dxil;
        grs_desc.pGlobalRootSignature = context.default_root_uav_rs;
        subobjects[0].Type = D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY;
        subobjects[0].pDesc = &dxil_desc;
        subobjects[1].Type = D3D12_STATE_SUBOBJECT_TYPE_WORK_GRAPH;
        subobjects[1].pDesc = &wg_desc;
        subobjects[2].Type = D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE;
        subobjects[2].pDesc = &grs_desc;
        pso_desc.Type = D3D12_STATE_OBJECT_TYPE_EXECUTABLE;
        pso_desc.NumSubobjects = ARRAY_SIZE(subobjects);
        pso_desc.pSubobjects = subobjects;

        vkd3d_test_set_context("fixed SV_DispatchGrid with API override");
        hr = ID3D12Device5_CreateStateObject(context.device, &pso_desc,
                &IID_ID3D12StateObject, (void **)&pso);
        ok(hr == S_OK && pso, "Failed to create fixed-grid state object with record grid, hr %#x.\n", (int)hr);
        if (pso)
            ID3D12StateObject_Release(pso);

        /* A record field does not turn NodeDispatchGrid into NodeMaxDispatchGrid. */
        grid_override.pDispatchGrid = NULL;
        grid_override.pMaxDispatchGrid = grid;
        pso = NULL;
        vkd3d_test_set_context("fixed SV_DispatchGrid rejects max-grid override");
        hr = ID3D12Device5_CreateStateObject(context.device, &pso_desc,
                &IID_ID3D12StateObject, (void **)&pso);
        ok(hr == E_INVALIDARG || (!workgraph_is_vkd3d_proton(context.device) && hr == E_OUTOFMEMORY),
                "Fixed record-grid accepted a max-grid override, hr %#x.\n", (int)hr);
        if (pso)
            ID3D12StateObject_Release(pso);
    }

    vkd3d_test_set_context(NULL);
    destroy_workgraph_test_context(&context);
}

void test_workgraph_wave_size(void)
{
#include "shaders/workgraph/headers/wave_size_32.h"
#include "shaders/workgraph/headers/wave_size_64.h"
    static const D3D12_NODE_ID entry_id = { u"Launch", 0 };
    const struct
    {
        uint32_t wave_size;
        D3D12_SHADER_BYTECODE code;
    } cases[] =
    {
        { 32, wave_size_32_dxil },
        { 64, wave_size_64_dxil },
    };
    D3D12_FEATURE_DATA_D3D12_OPTIONS1 options1;
    struct test_context_workgraph context;
    unsigned int i, t, ran = 0;
    HRESULT hr;

    if (!init_workgraph_test_context(&context))
        return;

    memset(&options1, 0, sizeof(options1));
    hr = ID3D12Device5_CheckFeatureSupport(context.device, D3D12_FEATURE_D3D12_OPTIONS1,
            &options1, sizeof(options1));
    ok(SUCCEEDED(hr), "Failed to query D3D12_FEATURE_D3D12_OPTIONS1, hr %#x.\n", (int)hr);
    if (FAILED(hr) || !options1.WaveOps)
    {
        skip("Wave operations not supported.\n");
        destroy_workgraph_test_context(&context);
        return;
    }

    for (i = 0; i < ARRAY_SIZE(cases); i++)
    {
        D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS wg_reqs;
        D3D12_DISPATCH_GRAPH_DESC dispatch_desc;
        D3D12_PROGRAM_IDENTIFIER ident;
        ID3D12Resource *backing = NULL;
        ID3D12Resource *output = NULL;
        ID3D12StateObject *pso = NULL;
        uint32_t values[128];
        UINT entry_index;

        if (cases[i].wave_size < options1.WaveLaneCountMin ||
                cases[i].wave_size > options1.WaveLaneCountMax)
            continue;

        vkd3d_test_set_context("WaveSize(%u)", cases[i].wave_size);
        hr = try_create_workgraph_pso(&context, cases[i].code, NULL, &pso);
        ok(hr == S_OK && pso, "Failed to create WaveSize(%u) state object, hr %#x.\n",
                cases[i].wave_size, (int)hr);
        if (FAILED(hr) || !pso)
            continue;

        if (workgraph_get_program(pso, &ident, &wg_reqs, &entry_index, &entry_id, 1))
        {
            backing = workgraph_create_backing_memory(&context, &wg_reqs);
            output = workgraph_create_zeroed_output(&context, sizeof(values));

            memset(&dispatch_desc, 0, sizeof(dispatch_desc));
            dispatch_desc.Mode = D3D12_DISPATCH_MODE_NODE_CPU_INPUT;
            dispatch_desc.NodeCPUInput.EntrypointIndex = entry_index;
            dispatch_desc.NodeCPUInput.NumRecords = 1;

            workgraph_record_dispatch(&context, context.context.list, &ident, backing,
                    wg_reqs.MinSizeInBytes, output, &dispatch_desc);
            workgraph_read_output(&context, output, values, ARRAY_SIZE(values));

            for (t = 0; t < 64; t++)
            {
                ok(values[2 * t] == cases[i].wave_size,
                        "Thread %u: WaveGetLaneCount() = %u, expected %u.\n",
                        t, values[2 * t], cases[i].wave_size);
                ok(values[2 * t + 1] == cases[i].wave_size,
                        "Thread %u: WaveActiveCountBits(true) = %u, expected %u.\n",
                        t, values[2 * t + 1], cases[i].wave_size);
            }

            ID3D12Resource_Release(output);
            if (backing)
                ID3D12Resource_Release(backing);
            ran++;
        }

        ID3D12StateObject_Release(pso);
    }
    vkd3d_test_set_context(NULL);

    if (!ran)
        skip("Device wave size range [%u, %u] includes neither 32 nor 64.\n",
                options1.WaveLaneCountMin, options1.WaveLaneCountMax);

    hr = ID3D12Device5_GetDeviceRemovedReason(context.device);
    ok(hr == S_OK, "Device removed, hr %#x.\n", (int)hr);
    destroy_workgraph_test_context(&context);
}

void test_workgraph_shared_input_compaction(void)
{
#include "shaders/workgraph/headers/shared_input_compaction.h"
    static const D3D12_NODE_ID entry_id = { u"Launch", 0 };
    D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS wg_reqs;
    D3D12_DISPATCH_GRAPH_DESC dispatch_desc;
    struct test_context_workgraph context;
    D3D12_PROGRAM_IDENTIFIER ident;
    ID3D12Resource *backing = NULL;
    ID3D12Resource *output = NULL;
    ID3D12StateObject *pso = NULL;
    uint32_t values[4];
    UINT entry_index;
    HRESULT hr;

    if (!init_workgraph_test_context(&context))
        return;

    hr = try_create_workgraph_pso(&context, shared_input_compaction_dxil, NULL, &pso);
    ok(hr == S_OK && pso, "Failed to create state object, hr %#x.\n", (int)hr);
    if (FAILED(hr) || !pso)
    {
        destroy_workgraph_test_context(&context);
        return;
    }

    if (workgraph_get_program(pso, &ident, &wg_reqs, &entry_index, &entry_id, 1))
    {
        backing = workgraph_create_backing_memory(&context, &wg_reqs);
        output = workgraph_create_zeroed_output(&context, sizeof(values));

        memset(&dispatch_desc, 0, sizeof(dispatch_desc));
        dispatch_desc.Mode = D3D12_DISPATCH_MODE_NODE_CPU_INPUT;
        dispatch_desc.NodeCPUInput.EntrypointIndex = entry_index;
        dispatch_desc.NodeCPUInput.NumRecords = 1;

        workgraph_record_dispatch(&context, context.context.list, &ident, backing,
                wg_reqs.MinSizeInBytes, output, &dispatch_desc);
        workgraph_read_output(&context, output, values, ARRAY_SIZE(values));

        ok(values[0] == 7 && values[1] == 7 && values[2] == 1,
                "Got Owner=%u Tap=%u Dynamic=%u, expected 7/7/1.\n",
                values[0], values[1], values[2]);

        ID3D12Resource_Release(output);
        if (backing)
            ID3D12Resource_Release(backing);
    }

    hr = ID3D12Device5_GetDeviceRemovedReason(context.device);
    ok(hr == S_OK, "Device removed, hr %#x.\n", (int)hr);
    ID3D12StateObject_Release(pso);
    destroy_workgraph_test_context(&context);
}

void test_workgraph_share_input_override(void)
{
#include "shaders/workgraph/headers/share_input_override.h"
#include "shaders/workgraph/headers/share_input_recursive.h"
    static const D3D12_NODE_ID launch_id = { u"Launch", 0 };
    static const D3D12_NODE_ID child_id = { u"Child", 0 };
    static const D3D12_NODE_ID tap_id = { u"Tap", 0 };
    static const D3D12_NODE_ID clear_share_id = { NULL, 0 };
    static const BOOL yes = TRUE, no = FALSE;
    D3D12_BROADCASTING_LAUNCH_OVERRIDES reader_ov, tap_ov;
    D3D12_NODE prog_a_nodes[2];
    D3D12_WORK_GRAPH_DESC wg_descs[2];
    D3D12_STATE_SUBOBJECT subobjects[4];
    D3D12_GLOBAL_ROOT_SIGNATURE grs_desc;
    D3D12_DXIL_LIBRARY_DESC dxil_desc;
    D3D12_STATE_OBJECT_DESC pso_desc;
    ID3D12StateObjectProperties1 *props1 = NULL;
    ID3D12WorkGraphProperties *wg_props = NULL;
    struct test_context_workgraph context;
    ID3D12StateObject *pso = NULL;
    HRESULT hr;

    if (!init_workgraph_test_context(&context))
        return;

    memset(&reader_ov, 0, sizeof(reader_ov));
    memset(&tap_ov, 0, sizeof(tap_ov));
    memset(prog_a_nodes, 0, sizeof(prog_a_nodes));
    memset(wg_descs, 0, sizeof(wg_descs));
    memset(subobjects, 0, sizeof(subobjects));
    memset(&dxil_desc, 0, sizeof(dxil_desc));
    memset(&pso_desc, 0, sizeof(pso_desc));

    dxil_desc.DXILLibrary = share_input_override_dxil;
    grs_desc.pGlobalRootSignature = context.default_root_uav_rs;

    /* Program A: disable HLSL sharing on Tap (make it an entry), and enable sharing on Reader -> Child. */
    reader_ov.pProgramEntry = &no;
    reader_ov.pShareInputOf = &child_id;
    prog_a_nodes[0].NodeType = D3D12_NODE_TYPE_SHADER;
    prog_a_nodes[0].Shader.Shader = u"Reader";
    prog_a_nodes[0].Shader.OverridesType = D3D12_NODE_OVERRIDES_TYPE_BROADCASTING_LAUNCH;
    prog_a_nodes[0].Shader.pBroadcastingLaunchOverrides = &reader_ov;

    tap_ov.pProgramEntry = &yes;
    tap_ov.pShareInputOf = &clear_share_id;
    prog_a_nodes[1].NodeType = D3D12_NODE_TYPE_SHADER;
    prog_a_nodes[1].Shader.Shader = u"Tap";
    prog_a_nodes[1].Shader.OverridesType = D3D12_NODE_OVERRIDES_TYPE_BROADCASTING_LAUNCH;
    prog_a_nodes[1].Shader.pBroadcastingLaunchOverrides = &tap_ov;

    wg_descs[0].ProgramName = u"ShareOverrideA";
    wg_descs[0].Flags = D3D12_WORK_GRAPH_FLAG_INCLUDE_ALL_AVAILABLE_NODES;
    wg_descs[0].NumExplicitlyDefinedNodes = ARRAY_SIZE(prog_a_nodes);
    wg_descs[0].pExplicitlyDefinedNodes = prog_a_nodes;

    /* Program B: unchanged HLSL sharing (Tap shares Child, Reader does not). */
    wg_descs[1].ProgramName = u"ShareDefaultB";
    wg_descs[1].Flags = D3D12_WORK_GRAPH_FLAG_INCLUDE_ALL_AVAILABLE_NODES;

    subobjects[0].Type = D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY;
    subobjects[0].pDesc = &dxil_desc;
    subobjects[1].Type = D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE;
    subobjects[1].pDesc = &grs_desc;
    subobjects[2].Type = D3D12_STATE_SUBOBJECT_TYPE_WORK_GRAPH;
    subobjects[2].pDesc = &wg_descs[0];
    subobjects[3].Type = D3D12_STATE_SUBOBJECT_TYPE_WORK_GRAPH;
    subobjects[3].pDesc = &wg_descs[1];

    pso_desc.Type = D3D12_STATE_OBJECT_TYPE_EXECUTABLE;
    pso_desc.NumSubobjects = ARRAY_SIZE(subobjects);
    pso_desc.pSubobjects = subobjects;

    hr = ID3D12Device5_CreateStateObject(context.device, &pso_desc, &IID_ID3D12StateObject, (void **)&pso);
    ok(hr == S_OK && pso, "Failed to create state object, hr %#x.\n", (int)hr);
    if (FAILED(hr) || !pso)
        goto done;

    hr = ID3D12StateObject_QueryInterface(pso, &IID_ID3D12StateObjectProperties1, (void **)&props1);
    ok(hr == S_OK, "Failed to query ID3D12StateObjectProperties1, hr %#x.\n", (int)hr);
    hr = ID3D12StateObject_QueryInterface(pso, &IID_ID3D12WorkGraphProperties, (void **)&wg_props);
    ok(hr == S_OK, "Failed to query ID3D12WorkGraphProperties, hr %#x.\n", (int)hr);
    if (!props1 || !wg_props)
        goto done;

    /* Program A: dispatch Launch -> Child=42, Reader=42, Tap=0; then dispatch Tap directly -> Tap=99. */
    {
        D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS wg_reqs;
        D3D12_DISPATCH_GRAPH_DESC dispatch_desc;
        D3D12_PROGRAM_IDENTIFIER ident;
        ID3D12Resource *backing, *output;
        UINT wg_idx, launch_entry, tap_entry;
        uint32_t tap_record = 99, values[4];

        ident = ID3D12StateObjectProperties1_GetProgramIdentifier(props1, u"ShareOverrideA");
        wg_idx = ID3D12WorkGraphProperties_GetWorkGraphIndex(wg_props, u"ShareOverrideA");
        ID3D12WorkGraphProperties_GetWorkGraphMemoryRequirements(wg_props, wg_idx, &wg_reqs);
        launch_entry = ID3D12WorkGraphProperties_GetEntrypointIndex(wg_props, wg_idx, launch_id);
        tap_entry = ID3D12WorkGraphProperties_GetEntrypointIndex(wg_props, wg_idx, tap_id);
        ok(launch_entry != UINT_MAX && tap_entry != UINT_MAX,
                "Program A missing Launch (%u) or Tap (%u) entry.\n", launch_entry, tap_entry);

        backing = workgraph_create_backing_memory(&context, &wg_reqs);

        output = workgraph_create_zeroed_output(&context, sizeof(values));
        memset(&dispatch_desc, 0, sizeof(dispatch_desc));
        dispatch_desc.Mode = D3D12_DISPATCH_MODE_NODE_CPU_INPUT;
        dispatch_desc.NodeCPUInput.EntrypointIndex = launch_entry;
        dispatch_desc.NodeCPUInput.NumRecords = 1;
        workgraph_record_dispatch(&context, context.context.list, &ident, backing,
                wg_reqs.MinSizeInBytes, output, &dispatch_desc);
        workgraph_read_output(&context, output, values, ARRAY_SIZE(values));
        ID3D12Resource_Release(output);
        ok(values[0] == 42 && values[1] == 42 && values[2] == 0,
                "Program A Launch: got Child=%u Reader=%u Tap=%u, expected 42/42/0.\n",
                values[0], values[1], values[2]);

        output = workgraph_create_zeroed_output(&context, sizeof(values));
        memset(&dispatch_desc, 0, sizeof(dispatch_desc));
        dispatch_desc.Mode = D3D12_DISPATCH_MODE_NODE_CPU_INPUT;
        dispatch_desc.NodeCPUInput.EntrypointIndex = tap_entry;
        dispatch_desc.NodeCPUInput.NumRecords = 1;
        dispatch_desc.NodeCPUInput.pRecords = &tap_record;
        dispatch_desc.NodeCPUInput.RecordStrideInBytes = sizeof(tap_record);
        workgraph_record_dispatch(&context, context.context.list, &ident, backing,
                wg_reqs.MinSizeInBytes, output, &dispatch_desc);
        workgraph_read_output(&context, output, values, ARRAY_SIZE(values));
        ID3D12Resource_Release(output);
        ok(values[0] == 0 && values[1] == 0 && values[2] == 99,
                "Program A Tap entry: got Child=%u Reader=%u Tap=%u, expected 0/0/99.\n",
                values[0], values[1], values[2]);

        if (backing)
            ID3D12Resource_Release(backing);
    }

    /* Program B: dispatch Launch -> Child=42, Reader=0, Tap=42. */
    {
        D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS wg_reqs;
        D3D12_DISPATCH_GRAPH_DESC dispatch_desc;
        D3D12_PROGRAM_IDENTIFIER ident;
        ID3D12Resource *backing, *output;
        UINT wg_idx, launch_entry;
        uint32_t values[4];

        ident = ID3D12StateObjectProperties1_GetProgramIdentifier(props1, u"ShareDefaultB");
        wg_idx = ID3D12WorkGraphProperties_GetWorkGraphIndex(wg_props, u"ShareDefaultB");
        ID3D12WorkGraphProperties_GetWorkGraphMemoryRequirements(wg_props, wg_idx, &wg_reqs);
        launch_entry = ID3D12WorkGraphProperties_GetEntrypointIndex(wg_props, wg_idx, launch_id);
        ok(launch_entry != UINT_MAX, "Program B missing Launch entry.\n");

        backing = workgraph_create_backing_memory(&context, &wg_reqs);
        output = workgraph_create_zeroed_output(&context, sizeof(values));
        memset(&dispatch_desc, 0, sizeof(dispatch_desc));
        dispatch_desc.Mode = D3D12_DISPATCH_MODE_NODE_CPU_INPUT;
        dispatch_desc.NodeCPUInput.EntrypointIndex = launch_entry;
        dispatch_desc.NodeCPUInput.NumRecords = 1;
        workgraph_record_dispatch(&context, context.context.list, &ident, backing,
                wg_reqs.MinSizeInBytes, output, &dispatch_desc);
        workgraph_read_output(&context, output, values, ARRAY_SIZE(values));
        ID3D12Resource_Release(output);
        if (backing)
            ID3D12Resource_Release(backing);

        ok(values[0] == 42 && values[1] == 0 && values[2] == 42,
                "Program B Launch: got Child=%u Reader=%u Tap=%u, expected 42/0/42.\n",
                values[0], values[1], values[2]);
    }

    /* Negative validation: shared-input node cannot be a program entry point. */
    {
        D3D12_BROADCASTING_LAUNCH_OVERRIDES bad_ov;
        D3D12_STATE_SUBOBJECT bad_subobjects[3];
        D3D12_WORK_GRAPH_DESC bad_wg;
        D3D12_STATE_OBJECT_DESC bad_desc;
        D3D12_NODE bad_node;
        ID3D12StateObject *bad_pso = NULL;

        memset(&bad_ov, 0, sizeof(bad_ov));
        memset(bad_subobjects, 0, sizeof(bad_subobjects));
        memset(&bad_wg, 0, sizeof(bad_wg));
        memset(&bad_desc, 0, sizeof(bad_desc));
        memset(&bad_node, 0, sizeof(bad_node));

        bad_ov.pProgramEntry = &yes;
        bad_ov.pShareInputOf = &child_id;
        bad_node.NodeType = D3D12_NODE_TYPE_SHADER;
        bad_node.Shader.Shader = u"Reader";
        bad_node.Shader.OverridesType = D3D12_NODE_OVERRIDES_TYPE_BROADCASTING_LAUNCH;
        bad_node.Shader.pBroadcastingLaunchOverrides = &bad_ov;

        bad_wg.ProgramName = u"ShareBadEntry";
        bad_wg.Flags = D3D12_WORK_GRAPH_FLAG_INCLUDE_ALL_AVAILABLE_NODES;
        bad_wg.NumExplicitlyDefinedNodes = 1;
        bad_wg.pExplicitlyDefinedNodes = &bad_node;

        bad_subobjects[0].Type = D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY;
        bad_subobjects[0].pDesc = &dxil_desc;
        bad_subobjects[1].Type = D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE;
        bad_subobjects[1].pDesc = &grs_desc;
        bad_subobjects[2].Type = D3D12_STATE_SUBOBJECT_TYPE_WORK_GRAPH;
        bad_subobjects[2].pDesc = &bad_wg;

        bad_desc.Type = D3D12_STATE_OBJECT_TYPE_EXECUTABLE;
        bad_desc.NumSubobjects = ARRAY_SIZE(bad_subobjects);
        bad_desc.pSubobjects = bad_subobjects;

        hr = ID3D12Device5_CreateStateObject(context.device, &bad_desc,
                &IID_ID3D12StateObject, (void **)&bad_pso);
        ok(hr == E_INVALIDARG, "ShareInput + pProgramEntry=TRUE: got hr %#x, expected E_INVALIDARG.\n", (int)hr);
        if (bad_pso)
            ID3D12StateObject_Release(bad_pso);
    }

    /* Negative validation: shared-input node cannot be directly targeted by another node's output. */
    {
        static const D3D12_NODE_ID reader_id = { u"Reader", 0 };
        D3D12_BROADCASTING_LAUNCH_OVERRIDES child_ov, clear_tap_ov, entry_reader_ov;
        D3D12_STATE_SUBOBJECT bad_subobjects[3];
        D3D12_WORK_GRAPH_DESC bad_wg;
        D3D12_STATE_OBJECT_DESC bad_desc;
        D3D12_NODE bad_nodes[3];
        ID3D12StateObject *bad_pso = NULL;

        memset(&child_ov, 0, sizeof(child_ov));
        memset(&clear_tap_ov, 0, sizeof(clear_tap_ov));
        memset(&entry_reader_ov, 0, sizeof(entry_reader_ov));
        memset(bad_subobjects, 0, sizeof(bad_subobjects));
        memset(&bad_wg, 0, sizeof(bad_wg));
        memset(&bad_desc, 0, sizeof(bad_desc));
        memset(bad_nodes, 0, sizeof(bad_nodes));

        /* Launch outputs directly to Child, while Child overrides pShareInputOf = Reader. */
        child_ov.pShareInputOf = &reader_id;
        bad_nodes[0].NodeType = D3D12_NODE_TYPE_SHADER;
        bad_nodes[0].Shader.Shader = u"Child";
        bad_nodes[0].Shader.OverridesType = D3D12_NODE_OVERRIDES_TYPE_BROADCASTING_LAUNCH;
        bad_nodes[0].Shader.pBroadcastingLaunchOverrides = &child_ov;

        entry_reader_ov.pProgramEntry = &yes;
        bad_nodes[1].NodeType = D3D12_NODE_TYPE_SHADER;
        bad_nodes[1].Shader.Shader = u"Reader";
        bad_nodes[1].Shader.OverridesType = D3D12_NODE_OVERRIDES_TYPE_BROADCASTING_LAUNCH;
        bad_nodes[1].Shader.pBroadcastingLaunchOverrides = &entry_reader_ov;

        clear_tap_ov.pProgramEntry = &yes;
        clear_tap_ov.pShareInputOf = &clear_share_id;
        bad_nodes[2].NodeType = D3D12_NODE_TYPE_SHADER;
        bad_nodes[2].Shader.Shader = u"Tap";
        bad_nodes[2].Shader.OverridesType = D3D12_NODE_OVERRIDES_TYPE_BROADCASTING_LAUNCH;
        bad_nodes[2].Shader.pBroadcastingLaunchOverrides = &clear_tap_ov;

        bad_wg.ProgramName = u"ShareBadDirectTarget";
        bad_wg.Flags = D3D12_WORK_GRAPH_FLAG_INCLUDE_ALL_AVAILABLE_NODES;
        bad_wg.NumExplicitlyDefinedNodes = ARRAY_SIZE(bad_nodes);
        bad_wg.pExplicitlyDefinedNodes = bad_nodes;

        bad_subobjects[0].Type = D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY;
        bad_subobjects[0].pDesc = &dxil_desc;
        bad_subobjects[1].Type = D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE;
        bad_subobjects[1].pDesc = &grs_desc;
        bad_subobjects[2].Type = D3D12_STATE_SUBOBJECT_TYPE_WORK_GRAPH;
        bad_subobjects[2].pDesc = &bad_wg;

        bad_desc.Type = D3D12_STATE_OBJECT_TYPE_EXECUTABLE;
        bad_desc.NumSubobjects = ARRAY_SIZE(bad_subobjects);
        bad_desc.pSubobjects = bad_subobjects;

        hr = ID3D12Device5_CreateStateObject(context.device, &bad_desc,
                &IID_ID3D12StateObject, (void **)&bad_pso);
        ok(hr == E_INVALIDARG, "ShareInput + direct output target: got hr %#x, expected E_INVALIDARG.\n", (int)hr);
        if (bad_pso)
            ID3D12StateObject_Release(bad_pso);
    }

    /* Negative validation: cannot share input of a recursive owner node. */
    {
        static const D3D12_NODE_ID rec_owner_id = { u"RecOwner", 0 };
        D3D12_DXIL_LIBRARY_DESC rec_dxil_desc;
        D3D12_STATE_SUBOBJECT bad_subobjects[3];
        D3D12_WORK_GRAPH_DESC bad_wg;
        D3D12_STATE_OBJECT_DESC bad_desc;
        D3D12_NODE bad_nodes[2];
        ID3D12StateObject *bad_pso = NULL;

        memset(&rec_dxil_desc, 0, sizeof(rec_dxil_desc));
        memset(bad_subobjects, 0, sizeof(bad_subobjects));
        memset(&bad_wg, 0, sizeof(bad_wg));
        memset(&bad_desc, 0, sizeof(bad_desc));
        memset(bad_nodes, 0, sizeof(bad_nodes));

        rec_dxil_desc.DXILLibrary = share_input_recursive_dxil;

        bad_nodes[0].NodeType = D3D12_NODE_TYPE_SHADER;
        bad_nodes[0].Shader.Shader = u"RecOwner";
        bad_nodes[0].Shader.OverridesType = D3D12_NODE_OVERRIDES_TYPE_NONE;
        bad_nodes[1].NodeType = D3D12_NODE_TYPE_SHADER;
        bad_nodes[1].Shader.Shader = u"RecReader";
        bad_nodes[1].Shader.OverridesType = D3D12_NODE_OVERRIDES_TYPE_NONE;

        bad_wg.ProgramName = u"ShareBadRecursiveOwner";
        bad_wg.Flags = D3D12_WORK_GRAPH_FLAG_NONE;
        bad_wg.NumEntrypoints = 1;
        bad_wg.pEntrypoints = &rec_owner_id;
        bad_wg.NumExplicitlyDefinedNodes = ARRAY_SIZE(bad_nodes);
        bad_wg.pExplicitlyDefinedNodes = bad_nodes;

        bad_subobjects[0].Type = D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY;
        bad_subobjects[0].pDesc = &rec_dxil_desc;
        bad_subobjects[1].Type = D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE;
        bad_subobjects[1].pDesc = &grs_desc;
        bad_subobjects[2].Type = D3D12_STATE_SUBOBJECT_TYPE_WORK_GRAPH;
        bad_subobjects[2].pDesc = &bad_wg;

        bad_desc.Type = D3D12_STATE_OBJECT_TYPE_EXECUTABLE;
        bad_desc.NumSubobjects = ARRAY_SIZE(bad_subobjects);
        bad_desc.pSubobjects = bad_subobjects;

        hr = ID3D12Device5_CreateStateObject(context.device, &bad_desc,
                &IID_ID3D12StateObject, (void **)&bad_pso);
        ok(hr == E_INVALIDARG, "ShareInput of recursive owner: got hr %#x, expected E_INVALIDARG.\n", (int)hr);
        if (bad_pso)
            ID3D12StateObject_Release(bad_pso);
    }

    /* Negative validation: shared owner cannot receive input from both graph entry and upstream writer. */
    {
        D3D12_BROADCASTING_LAUNCH_OVERRIDES child_entry_ov;
        D3D12_STATE_SUBOBJECT bad_subobjects[3];
        D3D12_WORK_GRAPH_DESC bad_wg;
        D3D12_STATE_OBJECT_DESC bad_desc;
        D3D12_NODE bad_node;
        ID3D12StateObject *bad_pso = NULL;

        memset(&child_entry_ov, 0, sizeof(child_entry_ov));
        memset(bad_subobjects, 0, sizeof(bad_subobjects));
        memset(&bad_wg, 0, sizeof(bad_wg));
        memset(&bad_desc, 0, sizeof(bad_desc));
        memset(&bad_node, 0, sizeof(bad_node));

        /* Launch writes to Child, Child is also a graph entry, and Tap shares Child. */
        child_entry_ov.pProgramEntry = &yes;
        bad_node.NodeType = D3D12_NODE_TYPE_SHADER;
        bad_node.Shader.Shader = u"Child";
        bad_node.Shader.OverridesType = D3D12_NODE_OVERRIDES_TYPE_BROADCASTING_LAUNCH;
        bad_node.Shader.pBroadcastingLaunchOverrides = &child_entry_ov;

        bad_wg.ProgramName = u"ShareBadDualFedOwner";
        bad_wg.Flags = D3D12_WORK_GRAPH_FLAG_INCLUDE_ALL_AVAILABLE_NODES;
        bad_wg.NumExplicitlyDefinedNodes = 1;
        bad_wg.pExplicitlyDefinedNodes = &bad_node;

        bad_subobjects[0].Type = D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY;
        bad_subobjects[0].pDesc = &dxil_desc;
        bad_subobjects[1].Type = D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE;
        bad_subobjects[1].pDesc = &grs_desc;
        bad_subobjects[2].Type = D3D12_STATE_SUBOBJECT_TYPE_WORK_GRAPH;
        bad_subobjects[2].pDesc = &bad_wg;

        bad_desc.Type = D3D12_STATE_OBJECT_TYPE_EXECUTABLE;
        bad_desc.NumSubobjects = ARRAY_SIZE(bad_subobjects);
        bad_desc.pSubobjects = bad_subobjects;

        hr = ID3D12Device5_CreateStateObject(context.device, &bad_desc,
                &IID_ID3D12StateObject, (void **)&bad_pso);
        ok(hr == E_INVALIDARG, "ShareInput of entry+upstream owner: got hr %#x, expected E_INVALIDARG.\n", (int)hr);
        if (bad_pso)
            ID3D12StateObject_Release(bad_pso);
    }

    /* Negative validation: cannot chain input sharing (Reader -> Tap -> Child). */
    {
        D3D12_BROADCASTING_LAUNCH_OVERRIDES chain_ov;
        D3D12_STATE_SUBOBJECT bad_subobjects[3];
        D3D12_WORK_GRAPH_DESC bad_wg;
        D3D12_STATE_OBJECT_DESC bad_desc;
        D3D12_NODE bad_node;
        ID3D12StateObject *bad_pso = NULL;

        memset(&chain_ov, 0, sizeof(chain_ov));
        memset(bad_subobjects, 0, sizeof(bad_subobjects));
        memset(&bad_wg, 0, sizeof(bad_wg));
        memset(&bad_desc, 0, sizeof(bad_desc));
        memset(&bad_node, 0, sizeof(bad_node));

        chain_ov.pShareInputOf = &tap_id;
        bad_node.NodeType = D3D12_NODE_TYPE_SHADER;
        bad_node.Shader.Shader = u"Reader";
        bad_node.Shader.OverridesType = D3D12_NODE_OVERRIDES_TYPE_BROADCASTING_LAUNCH;
        bad_node.Shader.pBroadcastingLaunchOverrides = &chain_ov;

        bad_wg.ProgramName = u"ShareBadChain";
        bad_wg.Flags = D3D12_WORK_GRAPH_FLAG_INCLUDE_ALL_AVAILABLE_NODES;
        bad_wg.NumExplicitlyDefinedNodes = 1;
        bad_wg.pExplicitlyDefinedNodes = &bad_node;

        bad_subobjects[0].Type = D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY;
        bad_subobjects[0].pDesc = &dxil_desc;
        bad_subobjects[1].Type = D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE;
        bad_subobjects[1].pDesc = &grs_desc;
        bad_subobjects[2].Type = D3D12_STATE_SUBOBJECT_TYPE_WORK_GRAPH;
        bad_subobjects[2].pDesc = &bad_wg;

        bad_desc.Type = D3D12_STATE_OBJECT_TYPE_EXECUTABLE;
        bad_desc.NumSubobjects = ARRAY_SIZE(bad_subobjects);
        bad_desc.pSubobjects = bad_subobjects;

        hr = ID3D12Device5_CreateStateObject(context.device, &bad_desc,
                &IID_ID3D12StateObject, (void **)&bad_pso);
        ok(hr == E_INVALIDARG, "ShareInput chain: got hr %#x, expected E_INVALIDARG.\n", (int)hr);
        if (bad_pso)
            ID3D12StateObject_Release(bad_pso);
    }

    /* Negative validation: non-empty shared reader must match owner record size. */
    {
        static const D3D12_NODE_ID plain_owner_id = { u"PlainOwner", 0 };
        D3D12_BROADCASTING_LAUNCH_OVERRIDES owner_ov, wide_ov;
        D3D12_DXIL_LIBRARY_DESC rec_dxil_desc;
        D3D12_STATE_SUBOBJECT bad_subobjects[3];
        D3D12_WORK_GRAPH_DESC bad_wg;
        D3D12_STATE_OBJECT_DESC bad_desc;
        D3D12_NODE bad_nodes[2];
        ID3D12StateObject *bad_pso = NULL;

        memset(&owner_ov, 0, sizeof(owner_ov));
        memset(&wide_ov, 0, sizeof(wide_ov));
        memset(&rec_dxil_desc, 0, sizeof(rec_dxil_desc));
        memset(bad_subobjects, 0, sizeof(bad_subobjects));
        memset(&bad_wg, 0, sizeof(bad_wg));
        memset(&bad_desc, 0, sizeof(bad_desc));
        memset(bad_nodes, 0, sizeof(bad_nodes));

        rec_dxil_desc.DXILLibrary = share_input_recursive_dxil;

        owner_ov.pProgramEntry = &yes;
        bad_nodes[0].NodeType = D3D12_NODE_TYPE_SHADER;
        bad_nodes[0].Shader.Shader = u"PlainOwner";
        bad_nodes[0].Shader.OverridesType = D3D12_NODE_OVERRIDES_TYPE_BROADCASTING_LAUNCH;
        bad_nodes[0].Shader.pBroadcastingLaunchOverrides = &owner_ov;

        wide_ov.pShareInputOf = &plain_owner_id;
        bad_nodes[1].NodeType = D3D12_NODE_TYPE_SHADER;
        bad_nodes[1].Shader.Shader = u"WideReader";
        bad_nodes[1].Shader.OverridesType = D3D12_NODE_OVERRIDES_TYPE_BROADCASTING_LAUNCH;
        bad_nodes[1].Shader.pBroadcastingLaunchOverrides = &wide_ov;

        bad_wg.ProgramName = u"ShareBadRecordSize";
        bad_wg.Flags = D3D12_WORK_GRAPH_FLAG_NONE;
        bad_wg.NumEntrypoints = 1;
        bad_wg.pEntrypoints = &plain_owner_id;
        bad_wg.NumExplicitlyDefinedNodes = ARRAY_SIZE(bad_nodes);
        bad_wg.pExplicitlyDefinedNodes = bad_nodes;

        bad_subobjects[0].Type = D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY;
        bad_subobjects[0].pDesc = &rec_dxil_desc;
        bad_subobjects[1].Type = D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE;
        bad_subobjects[1].pDesc = &grs_desc;
        bad_subobjects[2].Type = D3D12_STATE_SUBOBJECT_TYPE_WORK_GRAPH;
        bad_subobjects[2].pDesc = &bad_wg;

        bad_desc.Type = D3D12_STATE_OBJECT_TYPE_EXECUTABLE;
        bad_desc.NumSubobjects = ARRAY_SIZE(bad_subobjects);
        bad_desc.pSubobjects = bad_subobjects;

        hr = ID3D12Device5_CreateStateObject(context.device, &bad_desc,
                &IID_ID3D12StateObject, (void **)&bad_pso);
        ok(hr == E_INVALIDARG, "ShareInput record size mismatch: got hr %#x, expected E_INVALIDARG.\n", (int)hr);
        if (bad_pso)
            ID3D12StateObject_Release(bad_pso);
    }

done:
    if (wg_props)
        ID3D12WorkGraphProperties_Release(wg_props);
    if (props1)
        ID3D12StateObjectProperties1_Release(props1);
    if (pso)
        ID3D12StateObject_Release(pso);
    destroy_workgraph_test_context(&context);
}

void test_workgraph_entry_shared_input(void)
{
#include "shaders/workgraph/headers/entry_shared_input.h"
    static const D3D12_NODE_ID launch_id = { u"Launch", 0 };
    D3D12_NODE nodes[2];
    D3D12_WORK_GRAPH_DESC wg_desc;
    D3D12_STATE_SUBOBJECT subobjects[3];
    D3D12_GLOBAL_ROOT_SIGNATURE grs_desc;
    D3D12_DXIL_LIBRARY_DESC dxil_desc;
    D3D12_STATE_OBJECT_DESC pso_desc;
    ID3D12StateObjectProperties1 *props1 = NULL;
    ID3D12WorkGraphProperties *wg_props = NULL;
    struct test_context_workgraph context;
    ID3D12StateObject *pso = NULL;
    HRESULT hr;

    if (!init_workgraph_test_context(&context))
        return;

    memset(nodes, 0, sizeof(nodes));
    memset(&wg_desc, 0, sizeof(wg_desc));
    memset(subobjects, 0, sizeof(subobjects));
    memset(&dxil_desc, 0, sizeof(dxil_desc));
    memset(&pso_desc, 0, sizeof(pso_desc));

    dxil_desc.DXILLibrary = entry_shared_input_dxil;
    grs_desc.pGlobalRootSignature = context.default_root_uav_rs;

    nodes[0].NodeType = D3D12_NODE_TYPE_SHADER;
    nodes[0].Shader.Shader = u"Launch";
    nodes[0].Shader.OverridesType = D3D12_NODE_OVERRIDES_TYPE_NONE;
    nodes[1].NodeType = D3D12_NODE_TYPE_SHADER;
    nodes[1].Shader.Shader = u"Tap";
    nodes[1].Shader.OverridesType = D3D12_NODE_OVERRIDES_TYPE_NONE;

    wg_desc.ProgramName = u"EntryShared";
    wg_desc.Flags = D3D12_WORK_GRAPH_FLAG_NONE;
    wg_desc.NumEntrypoints = 1;
    wg_desc.pEntrypoints = &launch_id;
    wg_desc.NumExplicitlyDefinedNodes = ARRAY_SIZE(nodes);
    wg_desc.pExplicitlyDefinedNodes = nodes;

    subobjects[0].Type = D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY;
    subobjects[0].pDesc = &dxil_desc;
    subobjects[1].Type = D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE;
    subobjects[1].pDesc = &grs_desc;
    subobjects[2].Type = D3D12_STATE_SUBOBJECT_TYPE_WORK_GRAPH;
    subobjects[2].pDesc = &wg_desc;

    pso_desc.Type = D3D12_STATE_OBJECT_TYPE_EXECUTABLE;
    pso_desc.NumSubobjects = ARRAY_SIZE(subobjects);
    pso_desc.pSubobjects = subobjects;

    hr = ID3D12Device5_CreateStateObject(context.device, &pso_desc, &IID_ID3D12StateObject, (void **)&pso);
    ok(hr == S_OK && pso, "Failed to create state object, hr %#x.\n", (int)hr);
    if (FAILED(hr) || !pso)
        goto done;

    hr = ID3D12StateObject_QueryInterface(pso, &IID_ID3D12StateObjectProperties1, (void **)&props1);
    ok(hr == S_OK, "Failed to query ID3D12StateObjectProperties1, hr %#x.\n", (int)hr);
    hr = ID3D12StateObject_QueryInterface(pso, &IID_ID3D12WorkGraphProperties, (void **)&wg_props);
    ok(hr == S_OK, "Failed to query ID3D12WorkGraphProperties, hr %#x.\n", (int)hr);
    if (!props1 || !wg_props)
        goto done;

    {
        D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS wg_reqs;
        D3D12_DISPATCH_GRAPH_DESC dispatch_desc;
        D3D12_PROGRAM_IDENTIFIER ident;
        ID3D12Resource *backing, *output;
        UINT wg_idx, entry_index, num_entries;
        uint32_t rec = 77, values[4];

        ident = ID3D12StateObjectProperties1_GetProgramIdentifier(props1, u"EntryShared");
        wg_idx = ID3D12WorkGraphProperties_GetWorkGraphIndex(wg_props, u"EntryShared");
        ID3D12WorkGraphProperties_GetWorkGraphMemoryRequirements(wg_props, wg_idx, &wg_reqs);
        num_entries = ID3D12WorkGraphProperties_GetNumEntrypoints(wg_props, wg_idx);
        entry_index = ID3D12WorkGraphProperties_GetEntrypointIndex(wg_props, wg_idx, launch_id);
        ok(num_entries == 1, "Expected 1 entry point, got %u.\n", num_entries);
        ok(entry_index == 0, "Expected Launch entry index 0, got %u.\n", entry_index);

        backing = workgraph_create_backing_memory(&context, &wg_reqs);
        output = workgraph_create_zeroed_output(&context, sizeof(values));

        memset(&dispatch_desc, 0, sizeof(dispatch_desc));
        dispatch_desc.Mode = D3D12_DISPATCH_MODE_NODE_CPU_INPUT;
        dispatch_desc.NodeCPUInput.EntrypointIndex = entry_index;
        dispatch_desc.NodeCPUInput.NumRecords = 1;
        dispatch_desc.NodeCPUInput.pRecords = &rec;
        dispatch_desc.NodeCPUInput.RecordStrideInBytes = sizeof(rec);

        workgraph_record_dispatch(&context, context.context.list, &ident, backing,
                wg_reqs.MinSizeInBytes, output, &dispatch_desc);
        workgraph_read_output(&context, output, values, ARRAY_SIZE(values));

        ok(values[0] == 77 && values[1] == 77,
                "Got Launch=%u Tap=%u, expected 77/77.\n", values[0], values[1]);

        ID3D12Resource_Release(output);
        if (backing)
            ID3D12Resource_Release(backing);
    }

done:
    if (wg_props)
        ID3D12WorkGraphProperties_Release(wg_props);
    if (props1)
        ID3D12StateObjectProperties1_Release(props1);
    if (pso)
        ID3D12StateObject_Release(pso);
    destroy_workgraph_test_context(&context);
}

static ID3D12StateObject *workgraph_v1_create_program_pso(struct test_context_workgraph *context,
        D3D12_SHADER_BYTECODE code, LPCWSTR program_name,
        const D3D12_NODE_ID *entry, bool include_all)
{
    D3D12_GLOBAL_ROOT_SIGNATURE grs_desc;
    D3D12_STATE_SUBOBJECT subobjects[3];
    D3D12_STATE_OBJECT_DESC pso_desc;
    D3D12_WORK_GRAPH_DESC wg_desc;
    D3D12_DXIL_LIBRARY_DESC dxil;
    ID3D12StateObject *pso = NULL;
    HRESULT hr;

    memset(&pso_desc, 0, sizeof(pso_desc));
    memset(subobjects, 0, sizeof(subobjects));
    memset(&dxil, 0, sizeof(dxil));
    memset(&wg_desc, 0, sizeof(wg_desc));

    dxil.DXILLibrary = code;
    grs_desc.pGlobalRootSignature = context->default_root_uav_rs;
    wg_desc.ProgramName = program_name;
    wg_desc.Flags = include_all ? D3D12_WORK_GRAPH_FLAG_INCLUDE_ALL_AVAILABLE_NODES
            : D3D12_WORK_GRAPH_FLAG_NONE;
    if (entry)
    {
        wg_desc.NumEntrypoints = 1;
        wg_desc.pEntrypoints = entry;
    }

    subobjects[0].Type = D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY;
    subobjects[0].pDesc = &dxil;
    subobjects[1].Type = D3D12_STATE_SUBOBJECT_TYPE_WORK_GRAPH;
    subobjects[1].pDesc = &wg_desc;
    subobjects[2].Type = D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE;
    subobjects[2].pDesc = &grs_desc;

    pso_desc.Type = D3D12_STATE_OBJECT_TYPE_EXECUTABLE;
    pso_desc.NumSubobjects = ARRAY_SIZE(subobjects);
    pso_desc.pSubobjects = subobjects;

    hr = ID3D12Device5_CreateStateObject(context->device, &pso_desc, &IID_ID3D12StateObject, (void **)&pso);
    ok(SUCCEEDED(hr) && pso, "Failed to create work graph PSO, hr #%x.\n", (int)hr);
    return pso;
}

static bool workgraph_v1_query_program(ID3D12StateObject *pso, LPCWSTR program_name,
        D3D12_PROGRAM_IDENTIFIER *ident, D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS *reqs,
        ID3D12WorkGraphProperties **out_wg_props, UINT *out_wg_idx)
{
    ID3D12StateObjectProperties1 *props1 = NULL;
    ID3D12WorkGraphProperties *wg_props = NULL;
    UINT wg_idx;
    HRESULT hr;

    hr = ID3D12StateObject_QueryInterface(pso, &IID_ID3D12StateObjectProperties1, (void **)&props1);
    ok(SUCCEEDED(hr), "Failed to query ID3D12StateObjectProperties1, hr #%x.\n", (int)hr);
    hr = ID3D12StateObject_QueryInterface(pso, &IID_ID3D12WorkGraphProperties, (void **)&wg_props);
    ok(SUCCEEDED(hr), "Failed to query ID3D12WorkGraphProperties, hr #%x.\n", (int)hr);
    if (!props1 || !wg_props)
    {
        if (props1)
            ID3D12StateObjectProperties1_Release(props1);
        if (wg_props)
            ID3D12WorkGraphProperties_Release(wg_props);
        return false;
    }

    wg_idx = ID3D12WorkGraphProperties_GetWorkGraphIndex(wg_props, program_name);
    ok(wg_idx != UINT32_MAX, "Work graph program not found.\n");
    *ident = ID3D12StateObjectProperties1_GetProgramIdentifier(props1, program_name);
    memset(reqs, 0, sizeof(*reqs));
    ID3D12WorkGraphProperties_GetWorkGraphMemoryRequirements(wg_props, wg_idx, reqs);
    ok(reqs->MaxSizeInBytes >= reqs->MinSizeInBytes, "MinSize > MaxSize.\n");

    ID3D12StateObjectProperties1_Release(props1);
    if (out_wg_props)
        *out_wg_props = wg_props;
    else
        ID3D12WorkGraphProperties_Release(wg_props);
    if (out_wg_idx)
        *out_wg_idx = wg_idx;
    return wg_idx != UINT32_MAX;
}

static void workgraph_v1_record_dispatch_va(struct test_context_workgraph *context,
        ID3D12GraphicsCommandList *list, const D3D12_PROGRAM_IDENTIFIER *ident,
        D3D12_GPU_VIRTUAL_ADDRESS backing_va, UINT64 backing_size,
        ID3D12Resource *output, const D3D12_DISPATCH_GRAPH_DESC *dispatch_desc)
{
    ID3D12GraphicsCommandList10 *list10;
    D3D12_SET_PROGRAM_DESC program_desc;
    HRESULT hr;

    hr = ID3D12GraphicsCommandList_QueryInterface(list, &IID_ID3D12GraphicsCommandList10, (void **)&list10);
    ok(SUCCEEDED(hr), "Failed to query ID3D12GraphicsCommandList10, hr #%x.\n", (int)hr);
    if (FAILED(hr))
        return;

    ID3D12GraphicsCommandList_SetComputeRootSignature(list, context->default_root_uav_rs);
    ID3D12GraphicsCommandList_SetComputeRootUnorderedAccessView(list, 0,
            ID3D12Resource_GetGPUVirtualAddress(output));

    memset(&program_desc, 0, sizeof(program_desc));
    program_desc.Type = D3D12_PROGRAM_TYPE_WORK_GRAPH;
    program_desc.WorkGraph.ProgramIdentifier = *ident;
    program_desc.WorkGraph.Flags = D3D12_SET_WORK_GRAPH_FLAG_INITIALIZE;
    program_desc.WorkGraph.BackingMemory.StartAddress = backing_va;
    program_desc.WorkGraph.BackingMemory.SizeInBytes = backing_size;

    ID3D12GraphicsCommandList10_SetProgram(list10, &program_desc);
    ID3D12GraphicsCommandList10_DispatchGraph(list10, dispatch_desc);
    ID3D12GraphicsCommandList10_Release(list10);
}

void test_workgraph_v1_wg01_entry_overflow(void)
{
#include "shaders/workgraph/headers/v1_wg01_overflow.h"
    D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS reqs;
    D3D12_DISPATCH_GRAPH_DESC dispatch_desc;
    struct test_context_workgraph context;
    D3D12_PROGRAM_IDENTIFIER ident;
    ID3D12Resource *backing = NULL;
    ID3D12Resource *output = NULL;
    ID3D12StateObject *pso = NULL;
    uint32_t values[4], expected_sum = 0;
    unsigned int g, i;

    if (!init_workgraph_test_context(&context))
        return;

    pso = workgraph_v1_create_program_pso(&context, v1_wg01_overflow_dxil, u"WG01Overflow", NULL, true);
    if (!pso || !workgraph_v1_query_program(pso, u"WG01Overflow", &ident, &reqs, NULL, NULL))
        goto done;

    for (g = 0; g < 4097; g++)
        for (i = 0; i < 256; i++)
            expected_sum += (g & 0xffu) + i;

    backing = workgraph_create_backing_memory(&context, &reqs);
    output = workgraph_create_zeroed_output(&context, sizeof(values));

    memset(&dispatch_desc, 0, sizeof(dispatch_desc));
    dispatch_desc.Mode = D3D12_DISPATCH_MODE_NODE_CPU_INPUT;
    dispatch_desc.NodeCPUInput.EntrypointIndex = 0;
    dispatch_desc.NodeCPUInput.NumRecords = 1;

    workgraph_record_dispatch(&context, context.context.list, &ident, backing,
            reqs.MinSizeInBytes, output, &dispatch_desc);
    workgraph_read_output(&context, output, values, ARRAY_SIZE(values));

    ok(values[0] == 4097u * 256u, "Got %u records, expected %u.\n", values[0], 4097u * 256u);
    ok(values[1] == expected_sum, "Got checksum %u, expected %u.\n", values[1], expected_sum);
    ok(values[2] == 4097u, "Got %u producer groups, expected 4097.\n", values[2]);

done:
    if (output)
        ID3D12Resource_Release(output);
    if (backing)
        ID3D12Resource_Release(backing);
    if (pso)
        ID3D12StateObject_Release(pso);
    destroy_workgraph_test_context(&context);
}

void test_workgraph_v1_wg02_multi_gpu_staging(void)
{
#include "shaders/workgraph/headers/v1_wg02_multi_gpu.h"
    static const D3D12_NODE_ID id_256 = { u"Entry256", 0 };
    static const D3D12_NODE_ID id_16 = { u"Entry16", 0 };
    D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS reqs;
    ID3D12WorkGraphProperties *wg_props = NULL;
    struct test_context_workgraph context;
    D3D12_PROGRAM_IDENTIFIER ident;
    ID3D12Resource *backing = NULL;
    ID3D12Resource *buf_2048 = NULL;
    ID3D12Resource *buf_8192 = NULL;
    ID3D12Resource *buf_16 = NULL;
    ID3D12StateObject *pso = NULL;
    UINT wg_idx, idx_256, idx_16;
    uint32_t sum_2048 = 0, sum_8192 = 0;
    unsigned int i;

    struct rec256
    {
        uint32_t id;
        uint32_t tag;
        uint32_t pad[62];
    };
    struct rec16
    {
        uint32_t id;
        uint32_t pad[3];
    };

    if (!init_workgraph_test_context(&context))
        return;

    pso = workgraph_v1_create_program_pso(&context, v1_wg02_multi_gpu_dxil, u"WG02MultiGPU", NULL, true);
    if (!pso || !workgraph_v1_query_program(pso, u"WG02MultiGPU", &ident, &reqs, &wg_props, &wg_idx))
        goto done;

    idx_256 = ID3D12WorkGraphProperties_GetEntrypointIndex(wg_props, wg_idx, id_256);
    idx_16 = ID3D12WorkGraphProperties_GetEntrypointIndex(wg_props, wg_idx, id_16);
    ok(idx_256 != UINT32_MAX && idx_16 != UINT32_MAX, "Missing entry points.\n");

    backing = workgraph_create_backing_memory(&context, &reqs);

    {
        struct rec256 *recs = calloc(2048, sizeof(*recs));
        ok(recs != NULL, "OOM allocating 2048 Rec256.\n");
        for (i = 0; i < 2048; i++)
        {
            recs[i].id = i + 1u;
            recs[i].tag = 3u;
            sum_2048 += recs[i].id + recs[i].tag;
        }
        buf_2048 = create_upload_buffer(context.context.device, 2048 * sizeof(*recs), recs);
        free(recs);
    }

    {
        struct rec256 *recs = calloc(8192, sizeof(*recs));
        ok(recs != NULL, "OOM allocating 8192 Rec256.\n");
        for (i = 0; i < 8192; i++)
        {
            recs[i].id = (i & 0xffu) + 1u;
            recs[i].tag = 7u;
            sum_8192 += recs[i].id + recs[i].tag;
        }
        buf_8192 = create_upload_buffer(context.context.device, 8192 * sizeof(*recs), recs);
        free(recs);
    }

    {
        struct rec16 recs[16];
        memset(recs, 0, sizeof(recs));
        for (i = 0; i < 16; i++)
            recs[i].id = i + 1u;
        buf_16 = create_upload_buffer(context.context.device, sizeof(recs), recs);
    }

    /* Case 1 (65 x 2048 x 256 B) and Case 2 (513 x 2048 x 256 B). */
    {
        static const unsigned int node_counts[] = { 65, 513 };
        unsigned int c;

        for (c = 0; c < ARRAY_SIZE(node_counts); c++)
        {
            unsigned int n = node_counts[c];
            D3D12_MULTI_NODE_GPU_INPUT hdr;
            D3D12_NODE_GPU_INPUT *nodes;
            D3D12_DISPATCH_GRAPH_DESC dispatch_desc;
            ID3D12Resource *nodes_buf, *hdr_buf, *output;
            uint32_t values[4];

            vkd3d_test_set_context("multi-gpu %u x 2048 x 256 B", n);
            nodes = calloc(n, sizeof(*nodes));
            ok(nodes != NULL, "OOM allocating node inputs.\n");
            for (i = 0; i < n; i++)
            {
                nodes[i].EntrypointIndex = idx_256;
                nodes[i].NumRecords = 2048;
                nodes[i].Records.StartAddress = ID3D12Resource_GetGPUVirtualAddress(buf_2048);
                nodes[i].Records.StrideInBytes = sizeof(struct rec256);
            }
            nodes_buf = create_upload_buffer(context.context.device, n * sizeof(*nodes), nodes);
            free(nodes);

            hdr.NumNodeInputs = n;
            hdr.NodeInputs.StartAddress = ID3D12Resource_GetGPUVirtualAddress(nodes_buf);
            hdr.NodeInputs.StrideInBytes = sizeof(D3D12_NODE_GPU_INPUT);
            hdr_buf = create_upload_buffer(context.context.device, sizeof(hdr), &hdr);

            output = workgraph_create_zeroed_output(&context, sizeof(values));
            memset(&dispatch_desc, 0, sizeof(dispatch_desc));
            dispatch_desc.Mode = D3D12_DISPATCH_MODE_MULTI_NODE_GPU_INPUT;
            dispatch_desc.MultiNodeGPUInput = ID3D12Resource_GetGPUVirtualAddress(hdr_buf);

            workgraph_record_dispatch(&context, context.context.list, &ident, backing,
                    reqs.MinSizeInBytes, output, &dispatch_desc);
            workgraph_read_output(&context, output, values, ARRAY_SIZE(values));

            ok(values[0] == n * 2048u, "Got %u records, expected %u.\n", values[0], n * 2048u);
            ok(values[1] == n * sum_2048, "Got sum %u, expected %u.\n", values[1], n * sum_2048);

            ID3D12Resource_Release(output);
            ID3D12Resource_Release(hdr_buf);
            ID3D12Resource_Release(nodes_buf);
        }
    }

    /* Case 3: 100,000 x 1 small 16 B records. */
    {
        const unsigned int n = 100000u;
        D3D12_MULTI_NODE_GPU_INPUT hdr;
        D3D12_NODE_GPU_INPUT *nodes;
        D3D12_DISPATCH_GRAPH_DESC dispatch_desc;
        ID3D12Resource *nodes_buf, *hdr_buf, *output;
        D3D12_GPU_VIRTUAL_ADDRESS base16 = ID3D12Resource_GetGPUVirtualAddress(buf_16);
        uint32_t values[4], expected_sum = 0;

        vkd3d_test_set_context("multi-gpu 100000 x 1 x 16 B");
        nodes = calloc(n, sizeof(*nodes));
        ok(nodes != NULL, "OOM allocating 100k node inputs.\n");
        for (i = 0; i < n; i++)
        {
            unsigned int slot = i & 15u;
            nodes[i].EntrypointIndex = idx_16;
            nodes[i].NumRecords = 1;
            nodes[i].Records.StartAddress = base16 + (UINT64)slot * sizeof(struct rec16);
            nodes[i].Records.StrideInBytes = sizeof(struct rec16);
            expected_sum += slot + 1u;
        }
        nodes_buf = create_upload_buffer(context.context.device, (size_t)n * sizeof(*nodes), nodes);
        free(nodes);

        hdr.NumNodeInputs = n;
        hdr.NodeInputs.StartAddress = ID3D12Resource_GetGPUVirtualAddress(nodes_buf);
        hdr.NodeInputs.StrideInBytes = sizeof(D3D12_NODE_GPU_INPUT);
        hdr_buf = create_upload_buffer(context.context.device, sizeof(hdr), &hdr);

        output = workgraph_create_zeroed_output(&context, sizeof(values));
        memset(&dispatch_desc, 0, sizeof(dispatch_desc));
        dispatch_desc.Mode = D3D12_DISPATCH_MODE_MULTI_NODE_GPU_INPUT;
        dispatch_desc.MultiNodeGPUInput = ID3D12Resource_GetGPUVirtualAddress(hdr_buf);

        workgraph_record_dispatch(&context, context.context.list, &ident, backing,
                reqs.MinSizeInBytes, output, &dispatch_desc);
        workgraph_read_output(&context, output, values, ARRAY_SIZE(values));

        ok(values[2] == n, "Got %u records, expected %u.\n", values[2], n);
        ok(values[3] == expected_sum, "Got sum %u, expected %u.\n", values[3], expected_sum);

        ID3D12Resource_Release(output);
        ID3D12Resource_Release(hdr_buf);
        ID3D12Resource_Release(nodes_buf);
    }

    /* Case 4: 10 x 2 MiB (10 x 8192 x 256 B). */
    {
        const unsigned int n = 10u;
        D3D12_MULTI_NODE_GPU_INPUT hdr;
        D3D12_NODE_GPU_INPUT nodes[10];
        D3D12_DISPATCH_GRAPH_DESC dispatch_desc;
        ID3D12Resource *nodes_buf, *hdr_buf, *output;
        uint32_t values[4];

        vkd3d_test_set_context("multi-gpu 10 x 2 MiB");
        memset(nodes, 0, sizeof(nodes));
        for (i = 0; i < n; i++)
        {
            nodes[i].EntrypointIndex = idx_256;
            nodes[i].NumRecords = 8192;
            nodes[i].Records.StartAddress = ID3D12Resource_GetGPUVirtualAddress(buf_8192);
            nodes[i].Records.StrideInBytes = sizeof(struct rec256);
        }
        nodes_buf = create_upload_buffer(context.context.device, sizeof(nodes), nodes);
        hdr.NumNodeInputs = n;
        hdr.NodeInputs.StartAddress = ID3D12Resource_GetGPUVirtualAddress(nodes_buf);
        hdr.NodeInputs.StrideInBytes = sizeof(D3D12_NODE_GPU_INPUT);
        hdr_buf = create_upload_buffer(context.context.device, sizeof(hdr), &hdr);

        output = workgraph_create_zeroed_output(&context, sizeof(values));
        memset(&dispatch_desc, 0, sizeof(dispatch_desc));
        dispatch_desc.Mode = D3D12_DISPATCH_MODE_MULTI_NODE_GPU_INPUT;
        dispatch_desc.MultiNodeGPUInput = ID3D12Resource_GetGPUVirtualAddress(hdr_buf);

        workgraph_record_dispatch(&context, context.context.list, &ident, backing,
                reqs.MinSizeInBytes, output, &dispatch_desc);
        workgraph_read_output(&context, output, values, ARRAY_SIZE(values));

        ok(values[0] == n * 8192u, "Got %u records, expected %u.\n", values[0], n * 8192u);
        ok(values[1] == n * sum_8192, "Got sum %u, expected %u.\n", values[1], n * sum_8192);

        ID3D12Resource_Release(output);
        ID3D12Resource_Release(hdr_buf);
        ID3D12Resource_Release(nodes_buf);
    }

    vkd3d_test_set_context(NULL);

done:
    if (buf_16)
        ID3D12Resource_Release(buf_16);
    if (buf_8192)
        ID3D12Resource_Release(buf_8192);
    if (buf_2048)
        ID3D12Resource_Release(buf_2048);
    if (backing)
        ID3D12Resource_Release(backing);
    if (wg_props)
        ID3D12WorkGraphProperties_Release(wg_props);
    if (pso)
        ID3D12StateObject_Release(pso);
    destroy_workgraph_test_context(&context);
}

void test_workgraph_v1_deep_rounds(void)
{
#include "shaders/workgraph/headers/v1_deep_rounds.h"
    D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS reqs;
    D3D12_DISPATCH_GRAPH_DESC dispatch_desc;
    struct test_context_workgraph context;
    D3D12_PROGRAM_IDENTIFIER ident;
    ID3D12Resource *backing = NULL;
    ID3D12Resource *scaled_backing = NULL;
    ID3D12Resource *output = NULL;
    ID3D12StateObject *pso = NULL;
    uint32_t values[4], expected_sum = 0;
    unsigned int g, i;

    if (!init_workgraph_test_context(&context))
    {
        /* Negative capability check on devices without Work Graphs Tier 1.0:
         * CreateStateObject for an EXECUTABLE work graph must fail cleanly. */
        struct test_context basic;
        D3D12_FEATURE_DATA_D3D12_OPTIONS21 opts21;
        ID3D12Device5 *device5 = NULL;

        if (init_compute_test_context(&basic))
        {
            memset(&opts21, 0, sizeof(opts21));
            if (SUCCEEDED(ID3D12Device_CheckFeatureSupport(basic.device,
                    D3D12_FEATURE_D3D12_OPTIONS21, &opts21, sizeof(opts21))) &&
                    opts21.WorkGraphsTier == D3D12_WORK_GRAPHS_TIER_NOT_SUPPORTED &&
                    SUCCEEDED(ID3D12Device_QueryInterface(basic.device, &IID_ID3D12Device5, (void **)&device5)))
            {
                D3D12_STATE_OBJECT_DESC empty_exec;
                ID3D12StateObject *bad_pso = NULL;
                HRESULT hr;

                memset(&empty_exec, 0, sizeof(empty_exec));
                empty_exec.Type = D3D12_STATE_OBJECT_TYPE_EXECUTABLE;
                hr = ID3D12Device5_CreateStateObject(device5, &empty_exec, &IID_ID3D12StateObject, (void **)&bad_pso);
                ok(FAILED(hr) && bad_pso == NULL,
                        "Unsupported device unexpectedly created work graph state object (hr=%#x).\n",
                        (unsigned)hr);
                if (bad_pso)
                    ID3D12StateObject_Release(bad_pso);
                ID3D12Device5_Release(device5);
            }
            destroy_test_context(&basic);
        }
        return;
    }

    pso = workgraph_v1_create_program_pso(&context, v1_deep_rounds_dxil, u"DeepRounds", NULL, true);
    if (!pso || !workgraph_v1_query_program(pso, u"DeepRounds", &ident, &reqs, NULL, NULL))
        goto done;

    for (g = 0; g < 512; g++)
        for (i = 0; i < 256; i++)
            expected_sum += (g ^ i) & 0xffu;

    /* Primary >200-round stress at MinSizeInBytes (~512 rounds on RADV PM4 loop). */
    backing = workgraph_create_backing_memory(&context, &reqs);
    output = workgraph_create_zeroed_output(&context, sizeof(values));

    memset(&dispatch_desc, 0, sizeof(dispatch_desc));
    dispatch_desc.Mode = D3D12_DISPATCH_MODE_NODE_CPU_INPUT;
    dispatch_desc.NodeCPUInput.EntrypointIndex = 0;
    dispatch_desc.NodeCPUInput.NumRecords = 1;

    workgraph_record_dispatch(&context, context.context.list, &ident, backing,
            reqs.MinSizeInBytes, output, &dispatch_desc);
    workgraph_read_output(&context, output, values, ARRAY_SIZE(values));

    ok(values[0] == 512u * 256u, "Got %u records, expected %u.\n", values[0], 512u * 256u);
    ok(values[1] == 512u, "Got %u producer groups, expected 512.\n", values[1]);
    ok(values[2] == expected_sum, "Got checksum %u, expected %u.\n", values[2], expected_sum);
    ok(ID3D12Device_GetDeviceRemovedReason(context.context.device) == S_OK,
            "Deep rounds at MinSize unexpectedly triggered device removal.\n");

    ID3D12Resource_Release(output);
    output = NULL;

    /* Scaled 2 MiB backing check on the same PM4 loop (fewer rounds, identical result). */
    {
        UINT64 scaled_size = max(reqs.MinSizeInBytes, (UINT64)(2 * 1024 * 1024));

        scaled_backing = create_default_buffer(context.context.device, scaled_size,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
        output = workgraph_create_zeroed_output(&context, sizeof(values));

        workgraph_record_dispatch(&context, context.context.list, &ident, scaled_backing,
                scaled_size, output, &dispatch_desc);
        workgraph_read_output(&context, output, values, ARRAY_SIZE(values));

        ok(values[0] == 512u * 256u, "Scaled got %u records, expected %u.\n", values[0], 512u * 256u);
        ok(values[1] == 512u, "Scaled got %u producer groups, expected 512.\n", values[1]);
        ok(values[2] == expected_sum, "Scaled got checksum %u, expected %u.\n", values[2], expected_sum);
        ok(ID3D12Device_GetDeviceRemovedReason(context.context.device) == S_OK,
                "Scaled PM4 pass unexpectedly triggered device removal.\n");
    }

done:
    if (output)
        ID3D12Resource_Release(output);
    if (scaled_backing)
        ID3D12Resource_Release(scaled_backing);
    if (backing)
        ID3D12Resource_Release(backing);
    if (pso)
        ID3D12StateObject_Release(pso);
    destroy_workgraph_test_context(&context);
}

void test_workgraph_v1_broadcast_slice_sharing(void)
{
#include "shaders/workgraph/headers/v1_broadcast_slice.h"
    D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS reqs;
    D3D12_DISPATCH_GRAPH_DESC dispatch_desc;
    struct test_context_workgraph context;
    D3D12_PROGRAM_IDENTIFIER ident;
    ID3D12Resource *backing = NULL;
    ID3D12Resource *output = NULL;
    ID3D12StateObject *pso = NULL;
    uint32_t values[4];

    if (!init_workgraph_test_context(&context))
        return;

    pso = workgraph_v1_create_program_pso(&context, v1_broadcast_slice_dxil, u"BroadcastSlice", NULL, true);
    if (!pso || !workgraph_v1_query_program(pso, u"BroadcastSlice", &ident, &reqs, NULL, NULL))
        goto done;

    backing = workgraph_create_backing_memory(&context, &reqs);
    output = workgraph_create_zeroed_output(&context, sizeof(values));

    memset(&dispatch_desc, 0, sizeof(dispatch_desc));
    dispatch_desc.Mode = D3D12_DISPATCH_MODE_NODE_CPU_INPUT;
    dispatch_desc.NodeCPUInput.EntrypointIndex = 0;
    dispatch_desc.NodeCPUInput.NumRecords = 1;

    workgraph_record_dispatch(&context, context.context.list, &ident, backing,
            reqs.MinSizeInBytes, output, &dispatch_desc);
    workgraph_read_output(&context, output, values, ARRAY_SIZE(values));

    ok(values[0] == 65535u * 4u, "Got %u broadcast groups, expected %u.\n", values[0], 65535u * 4u);
    ok(values[1] == 1u, "Got %u FinishedCrossGroupSharing hits, expected 1.\n", values[1]);
    ok(values[2] == 65535u * 4u, "Got %u sink records, expected %u.\n", values[2], 65535u * 4u);
    ok(values[3] == 0u, "Got %u invocations on empty (0,4,1) grid, expected 0.\n", values[3]);

done:
    if (output)
        ID3D12Resource_Release(output);
    if (backing)
        ID3D12Resource_Release(backing);
    if (pso)
        ID3D12StateObject_Release(pso);
    destroy_workgraph_test_context(&context);
}

void test_workgraph_v1_empty_records(void)
{
#include "shaders/workgraph/headers/v1_empty_records.h"
    static const D3D12_NODE_ID huge_entry = { u"EntryHugeEmpty", 0 };
    static const D3D12_NODE_ID shared_entry = { u"EntrySharedEmpty", 0 };
    struct test_context_workgraph context;

    if (!init_workgraph_test_context(&context))
        return;

    /* Graph A: [MaxRecords(1<<30)] EmptyNodeOutput -> MinSizeInBytes < 1 MiB, 0 drops. */
    {
        D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS reqs;
        D3D12_DISPATCH_GRAPH_DESC dispatch_desc;
        D3D12_PROGRAM_IDENTIFIER ident;
        ID3D12StateObject *pso;
        ID3D12Resource *backing = NULL, *output = NULL;
        uint32_t values[4];

        pso = workgraph_v1_create_program_pso(&context, v1_empty_records_dxil, u"HugeEmpty", &huge_entry, false);
        if (pso && workgraph_v1_query_program(pso, u"HugeEmpty", &ident, &reqs, NULL, NULL))
        {
            ok(reqs.MinSizeInBytes < 1024ull * 1024ull,
                    "HugeEmpty MinSizeInBytes %"PRIu64" exceeds 1 MiB.\n", (uint64_t)reqs.MinSizeInBytes);

            backing = workgraph_create_backing_memory(&context, &reqs);
            output = workgraph_create_zeroed_output(&context, sizeof(values));

            memset(&dispatch_desc, 0, sizeof(dispatch_desc));
            dispatch_desc.Mode = D3D12_DISPATCH_MODE_NODE_CPU_INPUT;
            dispatch_desc.NodeCPUInput.EntrypointIndex = 0;
            dispatch_desc.NodeCPUInput.NumRecords = 1;

            workgraph_record_dispatch(&context, context.context.list, &ident, backing,
                    reqs.MinSizeInBytes, output, &dispatch_desc);
            workgraph_read_output(&context, output, values, ARRAY_SIZE(values));

            ok(values[0] == 1024u, "HugeEmpty got %u, expected 1024.\n", values[0]);
        }
        if (output)
            ID3D12Resource_Release(output);
        if (backing)
            ID3D12Resource_Release(backing);
        if (pso)
            ID3D12StateObject_Release(pso);
    }

    /* Graph B: MaxRecordsSharedWith of two EmptyNodeOutputs (MaxRecords(65536)). */
    {
        D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS reqs;
        D3D12_DISPATCH_GRAPH_DESC dispatch_desc;
        D3D12_PROGRAM_IDENTIFIER ident;
        ID3D12StateObject *pso;
        ID3D12Resource *backing = NULL, *output = NULL;
        uint32_t values[4];

        pso = workgraph_v1_create_program_pso(&context, v1_empty_records_dxil, u"SharedEmpty", &shared_entry, false);
        if (pso && workgraph_v1_query_program(pso, u"SharedEmpty", &ident, &reqs, NULL, NULL))
        {
            ok(reqs.MinSizeInBytes < 1024ull * 1024ull,
                    "SharedEmpty MinSizeInBytes %"PRIu64" exceeds 1 MiB.\n", (uint64_t)reqs.MinSizeInBytes);

            backing = workgraph_create_backing_memory(&context, &reqs);
            output = workgraph_create_zeroed_output(&context, sizeof(values));

            memset(&dispatch_desc, 0, sizeof(dispatch_desc));
            dispatch_desc.Mode = D3D12_DISPATCH_MODE_NODE_CPU_INPUT;
            dispatch_desc.NodeCPUInput.EntrypointIndex = 0;
            dispatch_desc.NodeCPUInput.NumRecords = 1;

            workgraph_record_dispatch(&context, context.context.list, &ident, backing,
                    reqs.MinSizeInBytes, output, &dispatch_desc);
            workgraph_read_output(&context, output, values, ARRAY_SIZE(values));

            ok(values[0] == 64u * 300u, "SharedEmpty A got %u, expected %u.\n", values[0], 64u * 300u);
            ok(values[1] == 64u * 700u, "SharedEmpty B got %u, expected %u.\n", values[1], 64u * 700u);
        }
        if (output)
            ID3D12Resource_Release(output);
        if (backing)
            ID3D12Resource_Release(backing);
        if (pso)
            ID3D12StateObject_Release(pso);
    }

    destroy_workgraph_test_context(&context);
}

void test_workgraph_v1_edge_matrix(void)
{
#include "shaders/workgraph/headers/v1_edge_matrix.h"
    static const D3D12_NODE_ID id_rec31 = { u"Rec31", 0 };
    static const D3D12_NODE_ID id_shared = { u"SharedProd", 0 };
    static const D3D12_NODE_ID id_stride5 = { u"Stride5Entry", 0 };
    D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS reqs;
    ID3D12WorkGraphProperties *wg_props = NULL;
    struct test_context_workgraph context;
    D3D12_PROGRAM_IDENTIFIER ident;
    ID3D12Resource *backing = NULL;
    ID3D12StateObject *pso = NULL;
    UINT wg_idx, idx_rec31, idx_shared, idx_stride5;
    unsigned int i;

    if (!init_workgraph_test_context(&context))
        return;

    pso = workgraph_v1_create_program_pso(&context, v1_edge_matrix_dxil, u"EdgeMatrix", NULL, true);
    if (!pso || !workgraph_v1_query_program(pso, u"EdgeMatrix", &ident, &reqs, &wg_props, &wg_idx))
        goto done;

    idx_rec31 = ID3D12WorkGraphProperties_GetEntrypointIndex(wg_props, wg_idx, id_rec31);
    idx_shared = ID3D12WorkGraphProperties_GetEntrypointIndex(wg_props, wg_idx, id_shared);
    idx_stride5 = ID3D12WorkGraphProperties_GetEntrypointIndex(wg_props, wg_idx, id_stride5);
    ok(idx_rec31 != UINT32_MAX && idx_shared != UINT32_MAX && idx_stride5 != UINT32_MAX,
            "Missing edge matrix entry points.\n");

    /* Allocate +64 B so we can test 8-byte aligned BackingMemory.StartAddress (va + 8). */
    backing = create_default_buffer(context.context.device, reqs.MinSizeInBytes + 64ull,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);

    /* Case A: Recursion depth 31 + 8-byte StartAddress. */
    {
        D3D12_DISPATCH_GRAPH_DESC dispatch_desc;
        ID3D12Resource *output;
        uint32_t rec = 1u, values[8];

        vkd3d_test_set_context("recursion-31 + 8B StartAddress");
        output = workgraph_create_zeroed_output(&context, sizeof(values));

        memset(&dispatch_desc, 0, sizeof(dispatch_desc));
        dispatch_desc.Mode = D3D12_DISPATCH_MODE_NODE_CPU_INPUT;
        dispatch_desc.NodeCPUInput.EntrypointIndex = idx_rec31;
        dispatch_desc.NodeCPUInput.NumRecords = 1;
        dispatch_desc.NodeCPUInput.pRecords = &rec;
        dispatch_desc.NodeCPUInput.RecordStrideInBytes = sizeof(rec);

        workgraph_v1_record_dispatch_va(&context, context.context.list, &ident,
                ID3D12Resource_GetGPUVirtualAddress(backing) + 8ull, reqs.MinSizeInBytes,
                output, &dispatch_desc);
        workgraph_read_output(&context, output, values, ARRAY_SIZE(values));

        ok(values[0] == 32u, "Rec31 got %u invocations, expected 32.\n", values[0]);
        ID3D12Resource_Release(output);
    }

    /* Case B: Coalescing partial tail (37 into 16) + NodeShareInputOf + MaxRecordsSharedWith. */
    {
        D3D12_DISPATCH_GRAPH_DESC dispatch_desc;
        ID3D12Resource *output;
        uint32_t values[8];

        vkd3d_test_set_context("coalesce-tail + share-input + shared-max-records");
        output = workgraph_create_zeroed_output(&context, sizeof(values));

        memset(&dispatch_desc, 0, sizeof(dispatch_desc));
        dispatch_desc.Mode = D3D12_DISPATCH_MODE_NODE_CPU_INPUT;
        dispatch_desc.NodeCPUInput.EntrypointIndex = idx_shared;
        dispatch_desc.NodeCPUInput.NumRecords = 1;

        workgraph_record_dispatch(&context, context.context.list, &ident, backing,
                reqs.MinSizeInBytes, output, &dispatch_desc);
        workgraph_read_output(&context, output, values, ARRAY_SIZE(values));

        ok(values[1] == 703u, "CoalOwner sum got %u, expected 703.\n", values[1]);
        ok(values[2] == 703u, "SharedTap sum got %u, expected 703.\n", values[2]);
        ok(values[3] == 3u, "EmptySide count got %u, expected 3.\n", values[3]);
        ok(values[4] == 1u, "Coalescing partial tail count got %u, expected 1.\n", values[4]);
        ID3D12Resource_Release(output);
    }

    /* Case C: 5-byte record stride (CPU input and GPU input). */
    {
        uint8_t packed[20 * 5];
        D3D12_DISPATCH_GRAPH_DESC dispatch_desc;
        D3D12_NODE_GPU_INPUT gpu_in;
        ID3D12Resource *rec_buf, *in_buf, *output;
        uint32_t values[8];

        vkd3d_test_set_context("5-byte stride");
        for (i = 0; i < 20; i++)
        {
            uint32_t v = i + 1u;
            memcpy(&packed[i * 5], &v, sizeof(v));
            packed[i * 5 + 4] = 0xaau;
        }

        output = workgraph_create_zeroed_output(&context, sizeof(values));
        memset(&dispatch_desc, 0, sizeof(dispatch_desc));
        dispatch_desc.Mode = D3D12_DISPATCH_MODE_NODE_CPU_INPUT;
        dispatch_desc.NodeCPUInput.EntrypointIndex = idx_stride5;
        dispatch_desc.NodeCPUInput.NumRecords = 20;
        dispatch_desc.NodeCPUInput.pRecords = packed;
        dispatch_desc.NodeCPUInput.RecordStrideInBytes = 5;

        workgraph_record_dispatch(&context, context.context.list, &ident, backing,
                reqs.MinSizeInBytes, output, &dispatch_desc);
        workgraph_read_output(&context, output, values, ARRAY_SIZE(values));
        ok(values[5] == 210u, "5-byte CPU stride got %u, expected 210.\n", values[5]);
        ID3D12Resource_Release(output);

        rec_buf = create_upload_buffer(context.context.device, sizeof(packed), packed);
        gpu_in.EntrypointIndex = idx_stride5;
        gpu_in.NumRecords = 20;
        gpu_in.Records.StartAddress = ID3D12Resource_GetGPUVirtualAddress(rec_buf);
        gpu_in.Records.StrideInBytes = 5;
        in_buf = create_upload_buffer(context.context.device, sizeof(gpu_in), &gpu_in);

        output = workgraph_create_zeroed_output(&context, sizeof(values));
        memset(&dispatch_desc, 0, sizeof(dispatch_desc));
        dispatch_desc.Mode = D3D12_DISPATCH_MODE_NODE_GPU_INPUT;
        dispatch_desc.NodeGPUInput = ID3D12Resource_GetGPUVirtualAddress(in_buf);

        workgraph_record_dispatch(&context, context.context.list, &ident, backing,
                reqs.MinSizeInBytes, output, &dispatch_desc);
        workgraph_read_output(&context, output, values, ARRAY_SIZE(values));
        ok(values[5] == 210u, "5-byte GPU stride got %u, expected 210.\n", values[5]);

        ID3D12Resource_Release(output);
        ID3D12Resource_Release(in_buf);
        ID3D12Resource_Release(rec_buf);
    }

    /* Case D: Double-submit command list reuse without re-recording. */
    {
        D3D12_DISPATCH_GRAPH_DESC dispatch_desc;
        ID3D12CommandList *cmd_list = (ID3D12CommandList *)context.context.list;
        ID3D12Resource *output;
        uint32_t rec = 1u, values[8];
        HRESULT hr;

        vkd3d_test_set_context("double-submit cmdlist reuse");
        output = workgraph_create_zeroed_output(&context, sizeof(values));

        memset(&dispatch_desc, 0, sizeof(dispatch_desc));
        dispatch_desc.Mode = D3D12_DISPATCH_MODE_NODE_CPU_INPUT;
        dispatch_desc.NodeCPUInput.EntrypointIndex = idx_rec31;
        dispatch_desc.NodeCPUInput.NumRecords = 1;
        dispatch_desc.NodeCPUInput.pRecords = &rec;
        dispatch_desc.NodeCPUInput.RecordStrideInBytes = sizeof(rec);

        workgraph_record_dispatch(&context, context.context.list, &ident, backing,
                reqs.MinSizeInBytes, output, &dispatch_desc);
        hr = ID3D12GraphicsCommandList_Close(context.context.list);
        ok(SUCCEEDED(hr), "Failed to close cmdlist, hr #%x.\n", (int)hr);

        ID3D12CommandQueue_ExecuteCommandLists(context.context.queue, 1, &cmd_list);
        wait_queue_idle(context.context.device, context.context.queue);
        ID3D12CommandQueue_ExecuteCommandLists(context.context.queue, 1, &cmd_list);
        wait_queue_idle(context.context.device, context.context.queue);

        reset_command_list(context.context.list, context.context.allocator);
        workgraph_read_output(&context, output, values, ARRAY_SIZE(values));
        ok(values[0] == 64u, "Double-submit got %u invocations, expected 64.\n", values[0]);
        ID3D12Resource_Release(output);
    }

    /* Case E: SetPredication(0) suppresses DispatchGraph without hanging. */
    {
        static const uint64_t zero_pred[8] = { 0 };
        D3D12_DISPATCH_GRAPH_DESC dispatch_desc;
        ID3D12Resource *pred_buf, *output;
        uint32_t rec = 1u, values[8];

        vkd3d_test_set_context("SetPredication(0)");
        pred_buf = create_default_buffer(context.context.device, sizeof(zero_pred),
                D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
        upload_buffer_data(pred_buf, 0, sizeof(zero_pred), zero_pred,
                context.context.queue, context.context.list);
        reset_command_list(context.context.list, context.context.allocator);
        output = workgraph_create_zeroed_output(&context, sizeof(values));

        transition_resource_state(context.context.list, pred_buf,
                D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PREDICATION);

        memset(&dispatch_desc, 0, sizeof(dispatch_desc));
        dispatch_desc.Mode = D3D12_DISPATCH_MODE_NODE_CPU_INPUT;
        dispatch_desc.NodeCPUInput.EntrypointIndex = idx_rec31;
        dispatch_desc.NodeCPUInput.NumRecords = 1;
        dispatch_desc.NodeCPUInput.pRecords = &rec;
        dispatch_desc.NodeCPUInput.RecordStrideInBytes = sizeof(rec);

        ID3D12GraphicsCommandList_SetPredication(context.context.list, pred_buf, 0,
                D3D12_PREDICATION_OP_EQUAL_ZERO);
        workgraph_record_dispatch(&context, context.context.list, &ident, backing,
                reqs.MinSizeInBytes, output, &dispatch_desc);
        ID3D12GraphicsCommandList_SetPredication(context.context.list, NULL, 0,
                D3D12_PREDICATION_OP_EQUAL_ZERO);

        workgraph_read_output(&context, output, values, ARRAY_SIZE(values));
        ok(values[0] == 0u, "Predicated dispatch got %u invocations, expected 0.\n", values[0]);

        ID3D12Resource_Release(output);
        ID3D12Resource_Release(pred_buf);
    }

    vkd3d_test_set_context(NULL);

done:
    if (backing)
        ID3D12Resource_Release(backing);
    if (wg_props)
        ID3D12WorkGraphProperties_Release(wg_props);
    if (pso)
        ID3D12StateObject_Release(pso);
    destroy_workgraph_test_context(&context);
}

void test_workgraph_v1_cpu_divider_and_fastpath(void)
{
#include "shaders/workgraph/headers/v1_cpu_divider.h"
    static const unsigned int divider_counts[] = { 32767u, 32768u, 32769u };
    D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS reqs;
    struct test_context_workgraph context;
    D3D12_PROGRAM_IDENTIFIER ident;
    ID3D12Resource *backing_min = NULL;
    ID3D12Resource *backing_fast = NULL;
    ID3D12StateObject *pso = NULL;
    uint32_t *recs = NULL;
    unsigned int i, c;

    if (!init_workgraph_test_context(&context))
        return;

    pso = workgraph_v1_create_program_pso(&context, v1_cpu_divider_dxil, u"CpuDivider", NULL, true);
    if (!pso || !workgraph_v1_query_program(pso, u"CpuDivider", &ident, &reqs, NULL, NULL))
        goto done;

    recs = malloc(32769u * sizeof(*recs));
    ok(recs != NULL, "OOM allocating CPU divider records.\n");
    for (i = 0; i < 32769u; i++)
        recs[i] = 1u;

    backing_min = workgraph_create_backing_memory(&context, &reqs);

    /* Case A: CPU divider boundary at 32767, 32768, 32769 records. */
    for (c = 0; c < ARRAY_SIZE(divider_counts); c++)
    {
        unsigned int n = divider_counts[c];
        D3D12_DISPATCH_GRAPH_DESC dispatch_desc;
        ID3D12Resource *output;
        uint32_t values[4];

        vkd3d_test_set_context("cpu-divider %u", n);
        output = workgraph_create_zeroed_output(&context, sizeof(values));

        memset(&dispatch_desc, 0, sizeof(dispatch_desc));
        dispatch_desc.Mode = D3D12_DISPATCH_MODE_NODE_CPU_INPUT;
        dispatch_desc.NodeCPUInput.EntrypointIndex = 0;
        dispatch_desc.NodeCPUInput.NumRecords = n;
        dispatch_desc.NodeCPUInput.pRecords = recs;
        dispatch_desc.NodeCPUInput.RecordStrideInBytes = sizeof(*recs);

        workgraph_record_dispatch(&context, context.context.list, &ident, backing_min,
                reqs.MinSizeInBytes, output, &dispatch_desc);
        workgraph_read_output(&context, output, values, ARRAY_SIZE(values));

        ok(values[0] == n && values[1] == n,
                "Divider %u: got broadcast=%u leaf=%u, expected %u/%u.\n",
                n, values[0], values[1], n, n);
        ID3D12Resource_Release(output);
    }

    /* Case B: Fast-path single-prologue dispatch at generous backing size and MinSizeInBytes. */
    {
        UINT64 fast_size = max(reqs.MinSizeInBytes, min(reqs.MaxSizeInBytes, (UINT64)(4 * 1024 * 1024)));
        D3D12_DISPATCH_GRAPH_DESC dispatch_desc;
        ID3D12Resource *output;
        uint32_t values[4];

        vkd3d_test_set_context("fastpath");
        backing_fast = create_default_buffer(context.context.device, fast_size,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
        output = workgraph_create_zeroed_output(&context, sizeof(values));

        memset(&dispatch_desc, 0, sizeof(dispatch_desc));
        dispatch_desc.Mode = D3D12_DISPATCH_MODE_NODE_CPU_INPUT;
        dispatch_desc.NodeCPUInput.EntrypointIndex = 0;
        dispatch_desc.NodeCPUInput.NumRecords = 16;
        dispatch_desc.NodeCPUInput.pRecords = recs;
        dispatch_desc.NodeCPUInput.RecordStrideInBytes = sizeof(*recs);

        workgraph_record_dispatch(&context, context.context.list, &ident, backing_fast,
                fast_size, output, &dispatch_desc);
        workgraph_read_output(&context, output, values, ARRAY_SIZE(values));

        ok(values[0] == 16u && values[1] == 16u,
                "Fastpath got broadcast=%u leaf=%u, expected 16/16.\n", values[0], values[1]);
        ID3D12Resource_Release(output);
    }

    vkd3d_test_set_context(NULL);

done:
    free(recs);
    if (backing_fast)
        ID3D12Resource_Release(backing_fast);
    if (backing_min)
        ID3D12Resource_Release(backing_min);
    if (pso)
        ID3D12StateObject_Release(pso);
    destroy_workgraph_test_context(&context);
}

struct workgraph_v1_sched_header_rb
{
    uint32_t pending;
    uint32_t selected_level;
    uint32_t l0_admit_indirect[3];
    uint32_t pad0;
    uint32_t rounds_executed;
    uint32_t flags;
    uint32_t expander_target_level;
    uint32_t no_progress_streak;
    uint32_t no_progress_abort;
    uint32_t pad1;
    uint64_t progress_seq;
    uint64_t prev_progress_seq;
};

static bool workgraph_v1_read_sched_header(struct test_context_workgraph *context,
        ID3D12Resource *backing, unsigned int num_pipelines,
        struct workgraph_v1_sched_header_rb *out_hdr)
{
    UINT64 counters_size = (2ull + num_pipelines) * 4ull;
    UINT64 empty_off = (counters_size + 63ull) & ~63ull;
    UINT64 trailer_off = (empty_off + 2ull * num_pipelines * 4ull + 31ull) & ~31ull;
    UINT64 sched_off = (trailer_off + 32ull + 63ull) & ~63ull;
    ID3D12CommandList *cmd_list = (ID3D12CommandList *)context->context.list;
    ID3D12Resource *rb_buf;
    D3D12_RANGE range;
    void *ptr = NULL;
    HRESULT hr;

    memset(out_hdr, 0, sizeof(*out_hdr));
    if (!workgraph_is_vkd3d_proton(context->device))
        return false;

    rb_buf = create_readback_buffer(context->context.device, sizeof(*out_hdr));
    ID3D12GraphicsCommandList_CopyBufferRegion(context->context.list,
            rb_buf, 0, backing, sched_off, sizeof(*out_hdr));
    hr = ID3D12GraphicsCommandList_Close(context->context.list);
    ok(SUCCEEDED(hr), "Failed to close sched_header readback cmdlist, hr #%x.\n", (int)hr);
    ID3D12CommandQueue_ExecuteCommandLists(context->context.queue, 1, &cmd_list);
    wait_queue_idle(context->context.device, context->context.queue);
    reset_command_list(context->context.list, context->context.allocator);

    range.Begin = 0;
    range.End = sizeof(*out_hdr);
    hr = ID3D12Resource_Map(rb_buf, 0, &range, &ptr);
    ok(SUCCEEDED(hr) && ptr != NULL, "Failed to map sched_header readback, hr #%x.\n", (int)hr);
    if (SUCCEEDED(hr) && ptr)
    {
        memcpy(out_hdr, ptr, sizeof(*out_hdr));
        range.End = 0;
        ID3D12Resource_Unmap(rb_buf, 0, &range);
    }
    ID3D12Resource_Release(rb_buf);
    return true;
}

static void workgraph_v1_check_clean_sched(const struct workgraph_v1_sched_header_rb *hdr,
        const char *tag, uint32_t expected_rounds, bool min_bound_only)
{
    ok(hdr->pending == 0u, "%s: pending=%u != 0.\n", tag, hdr->pending);
    ok(hdr->no_progress_abort == 0u, "%s: no_progress_abort=%u != 0.\n", tag, hdr->no_progress_abort);
    ok(hdr->no_progress_streak == 0u, "%s: no_progress_streak=%u != 0.\n", tag, hdr->no_progress_streak);
    if (min_bound_only)
        ok(hdr->rounds_executed >= expected_rounds, "%s: rounds_executed=%u < %u.\n",
                tag, hdr->rounds_executed, expected_rounds);
    else
        ok(hdr->rounds_executed == expected_rounds, "%s: rounds_executed=%u != expected %u.\n",
                tag, hdr->rounds_executed, expected_rounds);
}

void test_workgraph_v1_sparse_tails(void)
{
#include "shaders/workgraph/headers/v1_sparse_tails.h"
    static const D3D12_NODE_ID id_empty = { u"EntryEmpty", 0 };
    static const D3D12_NODE_ID id_stage = { u"EntryStage", 0 };
    static const D3D12_NODE_ID id_broad_l0 = { u"EntryBroadL0", 0 };
    static const D3D12_NODE_ID id_prod_l1 = { u"EntryProdL1", 0 };
    struct test_context_workgraph context;
    struct rec16
    {
        uint32_t id;
        uint32_t pad[3];
    };
    struct broad_rec
    {
        uint32_t gx, gy, gz;
        uint32_t tag;
    };
    struct prod_cfg
    {
        uint32_t zero_count;
        uint32_t has_valid;
    };
    struct workgraph_v1_sched_header_rb shdr;
    unsigned int i;

    if (!init_workgraph_test_context(&context))
        return;

    /* Case 1: Pure empty tail (4095/4096/4097/13000) + L0 zero-payload coalescing (Loop 1)
     * across 4095/4096/4097/13000 with AND without a trailing valid record. */
    {
        static const struct
        {
            unsigned int leading;
            unsigned int tail_zeros;
            unsigned int trailing;
            uint32_t exp_rounds;
        } cases[] = {
            { 0u, 4095u,  0u, 0u },
            { 0u, 4096u,  0u, 0u },
            { 0u, 4097u,  0u, 1u },
            { 0u, 13000u, 0u, 3u },
            { 3u, 4095u,  5u, 0u },
            { 3u, 4096u,  5u, 1u },
            { 3u, 4097u,  5u, 1u },
            { 3u, 13000u, 5u, 3u },
            { 3u, 13000u, 0u, 3u },
        };
        D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS reqs;
        D3D12_PROGRAM_IDENTIFIER ident;
        ID3D12StateObject *pso;
        ID3D12Resource *backing = NULL;
        size_t c;

        pso = workgraph_v1_create_program_pso(&context, v1_sparse_tails_dxil,
                u"SparseEmpty", &id_empty, false);
        if (pso && workgraph_v1_query_program(pso, u"SparseEmpty", &ident, &reqs, NULL, NULL))
        {
            backing = workgraph_create_backing_memory(&context, &reqs);
            for (c = 0; c < ARRAY_SIZE(cases); c++)
            {
                unsigned int has_lead = cases[c].leading ? 1u : 0u;
                unsigned int has_trail = cases[c].trailing ? 1u : 0u;
                unsigned int n = has_lead + cases[c].tail_zeros + has_trail;
                D3D12_DISPATCH_GRAPH_DESC dispatch_desc;
                D3D12_MULTI_NODE_GPU_INPUT hdr;
                D3D12_NODE_GPU_INPUT *nodes;
                ID3D12Resource *nodes_buf = NULL, *hdr_buf = NULL, *output = NULL;
                uint32_t values[16];

                vkd3d_test_set_context("sparse-l0-empty lead=%u tail=%u trail=%u",
                        cases[c].leading, cases[c].tail_zeros, cases[c].trailing);
                nodes = calloc(n, sizeof(*nodes));
                ok(nodes != NULL, "OOM allocating sparse empty inputs.\n");
                if (nodes)
                {
                    if (has_lead)
                    {
                        nodes[0].EntrypointIndex = 0;
                        nodes[0].NumRecords = cases[c].leading;
                    }
                    for (i = has_lead; i < has_lead + cases[c].tail_zeros; i++)
                    {
                        nodes[i].EntrypointIndex = (i & 1u) ? 0u : 0xdeadbeefu;
                        nodes[i].NumRecords = (i & 1u) ? 0u : 5u;
                    }
                    if (has_trail)
                    {
                        nodes[n - 1u].EntrypointIndex = 0;
                        nodes[n - 1u].NumRecords = cases[c].trailing;
                    }
                    nodes_buf = create_upload_buffer(context.context.device, (size_t)n * sizeof(*nodes), nodes);
                    free(nodes);

                    hdr.NumNodeInputs = n;
                    hdr.NodeInputs.StartAddress = ID3D12Resource_GetGPUVirtualAddress(nodes_buf);
                    hdr.NodeInputs.StrideInBytes = sizeof(D3D12_NODE_GPU_INPUT);
                    hdr_buf = create_upload_buffer(context.context.device, sizeof(hdr), &hdr);
                    output = workgraph_create_zeroed_output(&context, sizeof(values));

                    memset(&dispatch_desc, 0, sizeof(dispatch_desc));
                    dispatch_desc.Mode = D3D12_DISPATCH_MODE_MULTI_NODE_GPU_INPUT;
                    dispatch_desc.MultiNodeGPUInput = ID3D12Resource_GetGPUVirtualAddress(hdr_buf);

                    workgraph_record_dispatch(&context, context.context.list, &ident, backing,
                            reqs.MinSizeInBytes, output, &dispatch_desc);
                    workgraph_read_output(&context, output, values, ARRAY_SIZE(values));

                    ok(values[0] == cases[c].leading + cases[c].trailing,
                            "SparseEmpty got %u records, expected %u.\n",
                            values[0], cases[c].leading + cases[c].trailing);
                    ok(ID3D12Device_GetDeviceRemovedReason(context.context.device) == S_OK,
                            "SparseEmpty triggered device removal.\n");
                    if (workgraph_v1_read_sched_header(&context, backing, 1u, &shdr))
                        workgraph_v1_check_clean_sched(&shdr, "SparseEmpty", cases[c].exp_rounds, false);
                }
                if (output)
                    ID3D12Resource_Release(output);
                if (hdr_buf)
                    ID3D12Resource_Release(hdr_buf);
                if (nodes_buf)
                    ID3D12Resource_Release(nodes_buf);
            }
        }
        if (backing)
            ID3D12Resource_Release(backing);
        if (pso)
            ID3D12StateObject_Release(pso);
    }

    /* Case 2: L0 staging pack (Loop 2) across 4093/4094/4095/4096/4097/13000 with AND without
     * a trailing valid record. */
    {
        static const struct
        {
            unsigned int tail_zeros;
            bool trailing_valid;
            uint32_t exp_rounds;
        } cases[] = {
            { 4093u,  true,  0u },
            { 4094u,  true,  1u },
            { 4095u,  true,  1u },
            { 4096u,  true,  1u },
            { 4097u,  true,  1u },
            { 13000u, true,  3u },
            { 13000u, false, 3u },
        };
        D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS reqs;
        D3D12_PROGRAM_IDENTIFIER ident;
        ID3D12StateObject *pso;
        ID3D12Resource *backing = NULL, *rec_buf = NULL;
        struct rec16 recs[3];
        size_t c;

        memset(recs, 0, sizeof(recs));
        recs[0].id = 11u;
        recs[1].id = 22u;
        recs[2].id = 33u;

        pso = workgraph_v1_create_program_pso(&context, v1_sparse_tails_dxil,
                u"SparseStage", &id_stage, false);
        if (pso && workgraph_v1_query_program(pso, u"SparseStage", &ident, &reqs, NULL, NULL))
        {
            D3D12_GPU_VIRTUAL_ADDRESS rec_va;

            backing = workgraph_create_backing_memory(&context, &reqs);
            rec_buf = create_upload_buffer(context.context.device, sizeof(recs), recs);
            rec_va = ID3D12Resource_GetGPUVirtualAddress(rec_buf);

            for (c = 0; c < ARRAY_SIZE(cases); c++)
            {
                unsigned int n = 2u + cases[c].tail_zeros + (cases[c].trailing_valid ? 1u : 0u);
                D3D12_DISPATCH_GRAPH_DESC dispatch_desc;
                D3D12_MULTI_NODE_GPU_INPUT hdr;
                D3D12_NODE_GPU_INPUT *nodes;
                ID3D12Resource *nodes_buf = NULL, *hdr_buf = NULL, *output = NULL;
                uint32_t values[16];

                vkd3d_test_set_context("sparse-l0-staging tail=%u valid=%u",
                        cases[c].tail_zeros, (unsigned)cases[c].trailing_valid);
                nodes = calloc(n, sizeof(*nodes));
                ok(nodes != NULL, "OOM allocating sparse staging inputs.\n");
                if (nodes)
                {
                    nodes[0].EntrypointIndex = 0;
                    nodes[0].NumRecords = 1;
                    nodes[0].Records.StartAddress = rec_va;
                    nodes[0].Records.StrideInBytes = sizeof(struct rec16);
                    nodes[1].EntrypointIndex = 0;
                    nodes[1].NumRecords = 1;
                    nodes[1].Records.StartAddress = rec_va + sizeof(struct rec16);
                    nodes[1].Records.StrideInBytes = sizeof(struct rec16);
                    for (i = 2; i < 2u + cases[c].tail_zeros; i++)
                    {
                        nodes[i].EntrypointIndex = (i & 1u) ? 0u : 0xdeadbeefu;
                        nodes[i].NumRecords = (i & 1u) ? 0u : 3u;
                        nodes[i].Records.StartAddress = rec_va;
                        nodes[i].Records.StrideInBytes = sizeof(struct rec16);
                    }
                    if (cases[c].trailing_valid)
                    {
                        nodes[n - 1u].EntrypointIndex = 0;
                        nodes[n - 1u].NumRecords = 1;
                        nodes[n - 1u].Records.StartAddress = rec_va + 2u * sizeof(struct rec16);
                        nodes[n - 1u].Records.StrideInBytes = sizeof(struct rec16);
                    }

                    nodes_buf = create_upload_buffer(context.context.device, (size_t)n * sizeof(*nodes), nodes);
                    free(nodes);

                    hdr.NumNodeInputs = n;
                    hdr.NodeInputs.StartAddress = ID3D12Resource_GetGPUVirtualAddress(nodes_buf);
                    hdr.NodeInputs.StrideInBytes = sizeof(D3D12_NODE_GPU_INPUT);
                    hdr_buf = create_upload_buffer(context.context.device, sizeof(hdr), &hdr);
                    output = workgraph_create_zeroed_output(&context, sizeof(values));

                    memset(&dispatch_desc, 0, sizeof(dispatch_desc));
                    dispatch_desc.Mode = D3D12_DISPATCH_MODE_MULTI_NODE_GPU_INPUT;
                    dispatch_desc.MultiNodeGPUInput = ID3D12Resource_GetGPUVirtualAddress(hdr_buf);

                    workgraph_record_dispatch(&context, context.context.list, &ident, backing,
                            reqs.MinSizeInBytes, output, &dispatch_desc);
                    workgraph_read_output(&context, output, values, ARRAY_SIZE(values));

                    ok(values[1] == (cases[c].trailing_valid ? 3u : 2u),
                            "SparseStage got %u records, expected %u.\n",
                            values[1], cases[c].trailing_valid ? 3u : 2u);
                    ok(values[2] == (cases[c].trailing_valid ? 66u : 33u),
                            "SparseStage got payload sum %u, expected %u.\n",
                            values[2], cases[c].trailing_valid ? 66u : 33u);
                    ok(ID3D12Device_GetDeviceRemovedReason(context.context.device) == S_OK,
                            "SparseStage triggered device removal.\n");
                    if (workgraph_v1_read_sched_header(&context, backing, 1u, &shdr))
                        workgraph_v1_check_clean_sched(&shdr, "SparseStage", cases[c].exp_rounds, false);
                }
                if (output)
                    ID3D12Resource_Release(output);
                if (hdr_buf)
                    ID3D12Resource_Release(hdr_buf);
                if (nodes_buf)
                    ID3D12Resource_Release(nodes_buf);
            }
        }
        if (rec_buf)
            ID3D12Resource_Release(rec_buf);
        if (backing)
            ID3D12Resource_Release(backing);
        if (pso)
            ID3D12StateObject_Release(pso);
    }

    /* Case 3: Level-0 dynamic broadcast (Loop 3) across 4095/4096/4097/13000 with AND without
     * a trailing valid broadcast record. */
    {
        static const struct
        {
            unsigned int tail_zeros;
            bool trailing_valid;
            uint32_t exp_rounds;
        } cases[] = {
            { 4095u,  false, 0u },
            { 4096u,  false, 0u },
            { 4097u,  false, 1u },
            { 13000u, false, 3u },
            { 4095u,  true,  0u },
            { 4096u,  true,  2u },
            { 4097u,  true,  2u },
            { 13000u, true,  4u },
        };
        D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS reqs;
        D3D12_PROGRAM_IDENTIFIER ident;
        ID3D12StateObject *pso;
        ID3D12Resource *backing = NULL;
        size_t c;

        pso = workgraph_v1_create_program_pso(&context, v1_sparse_tails_dxil,
                u"SparseBroadL0", &id_broad_l0, false);
        if (pso && workgraph_v1_query_program(pso, u"SparseBroadL0", &ident, &reqs, NULL, NULL))
        {
            backing = workgraph_create_backing_memory(&context, &reqs);
            for (c = 0; c < ARRAY_SIZE(cases); c++)
            {
                unsigned int n = cases[c].tail_zeros + (cases[c].trailing_valid ? 1u : 0u);
                D3D12_DISPATCH_GRAPH_DESC dispatch_desc;
                D3D12_NODE_GPU_INPUT gpu_in;
                ID3D12Resource *rec_buf = NULL, *in_buf = NULL, *output = NULL;
                struct broad_rec *recs;
                uint32_t values[16];

                vkd3d_test_set_context("sparse-l0-broadcast tail=%u valid=%u",
                        cases[c].tail_zeros, (unsigned)cases[c].trailing_valid);
                recs = calloc(n, sizeof(*recs));
                ok(recs != NULL, "OOM allocating L0 broadcast records.\n");
                if (recs)
                {
                    for (i = 0; i < cases[c].tail_zeros; i++)
                    {
                        unsigned int pat = i & 3u;
                        recs[i].gx = (pat == 2u || pat == 3u) ? 1u : 0u;
                        recs[i].gy = (pat == 1u || pat == 3u) ? 1u : 0u;
                        recs[i].gz = (pat == 1u || pat == 2u) ? 1u : 0u;
                        recs[i].tag = 0xbadu;
                    }
                    if (cases[c].trailing_valid)
                    {
                        recs[cases[c].tail_zeros].gx = 3u;
                        recs[cases[c].tail_zeros].gy = 2u;
                        recs[cases[c].tail_zeros].gz = 1u;
                        recs[cases[c].tail_zeros].tag = 7u;
                    }

                    rec_buf = create_upload_buffer(context.context.device, (size_t)n * sizeof(*recs), recs);
                    free(recs);

                    gpu_in.EntrypointIndex = 0;
                    gpu_in.NumRecords = n;
                    gpu_in.Records.StartAddress = ID3D12Resource_GetGPUVirtualAddress(rec_buf);
                    gpu_in.Records.StrideInBytes = sizeof(struct broad_rec);
                    in_buf = create_upload_buffer(context.context.device, sizeof(gpu_in), &gpu_in);
                    output = workgraph_create_zeroed_output(&context, sizeof(values));

                    memset(&dispatch_desc, 0, sizeof(dispatch_desc));
                    dispatch_desc.Mode = D3D12_DISPATCH_MODE_NODE_GPU_INPUT;
                    dispatch_desc.NodeGPUInput = ID3D12Resource_GetGPUVirtualAddress(in_buf);

                    workgraph_record_dispatch(&context, context.context.list, &ident, backing,
                            reqs.MinSizeInBytes, output, &dispatch_desc);
                    workgraph_read_output(&context, output, values, ARRAY_SIZE(values));

                    ok(values[3] == 0u, "SparseBroadL0 ran %u zero-grid invocations, expected 0.\n", values[3]);
                    ok(values[4] == (cases[c].trailing_valid ? 6u : 0u),
                            "SparseBroadL0 ran %u valid groups, expected %u.\n",
                            values[4], cases[c].trailing_valid ? 6u : 0u);
                    ok(values[5] == (cases[c].trailing_valid ? 42u : 0u),
                            "SparseBroadL0 leaf sum %u, expected %u.\n",
                            values[5], cases[c].trailing_valid ? 42u : 0u);
                    ok(ID3D12Device_GetDeviceRemovedReason(context.context.device) == S_OK,
                            "SparseBroadL0 triggered device removal.\n");
                    if (workgraph_v1_read_sched_header(&context, backing, 2u, &shdr))
                        workgraph_v1_check_clean_sched(&shdr, "SparseBroadL0", cases[c].exp_rounds, false);
                }
                if (output)
                    ID3D12Resource_Release(output);
                if (in_buf)
                    ID3D12Resource_Release(in_buf);
                if (rec_buf)
                    ID3D12Resource_Release(rec_buf);
            }
        }
        if (backing)
            ID3D12Resource_Release(backing);
        if (pso)
            ID3D12StateObject_Release(pso);
    }

    /* Case 4: Interior-level (L >= 1) dynamic broadcast (Loop 4) across 4095/4096/4097/13000
     * pure zero-grid (NO trailing valid) + 13,000 with trailing valid (at 4 MiB single-pool
     * and at MinSizeInBytes). */
    {
        static const struct
        {
            uint32_t zero_count;
            uint32_t has_valid;
            uint32_t exp_rounds;
            bool min_bound_only;
        } cases[] = {
            { 4095u,  0u, 0u, false },
            { 4096u,  0u, 0u, false },
            { 4097u,  0u, 1u, false },
            { 13000u, 0u, 3u, false },
            { 13000u, 1u, 3u, true  },
        };
        D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS reqs;
        D3D12_PROGRAM_IDENTIFIER ident;
        ID3D12StateObject *pso;
        ID3D12Resource *backing_min = NULL, *backing_4m = NULL;
        size_t c;

        pso = workgraph_v1_create_program_pso(&context, v1_sparse_tails_dxil,
                u"SparseBroadL1", &id_prod_l1, false);
        if (pso && workgraph_v1_query_program(pso, u"SparseBroadL1", &ident, &reqs, NULL, NULL))
        {
            UINT64 size_4m = max(reqs.MinSizeInBytes, (UINT64)(4 * 1024 * 1024));

            backing_min = workgraph_create_backing_memory(&context, &reqs);
            backing_4m = create_default_buffer(context.context.device, size_4m,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);

            for (c = 0; c < ARRAY_SIZE(cases); c++)
            {
                D3D12_DISPATCH_GRAPH_DESC dispatch_desc;
                struct prod_cfg cfg;
                ID3D12Resource *output;
                uint32_t values[16];

                vkd3d_test_set_context("sparse-l1-broadcast(4M) zeros=%u valid=%u",
                        cases[c].zero_count, cases[c].has_valid);
                cfg.zero_count = cases[c].zero_count;
                cfg.has_valid = cases[c].has_valid;

                memset(&dispatch_desc, 0, sizeof(dispatch_desc));
                dispatch_desc.Mode = D3D12_DISPATCH_MODE_NODE_CPU_INPUT;
                dispatch_desc.NodeCPUInput.EntrypointIndex = 0;
                dispatch_desc.NodeCPUInput.NumRecords = 1;
                dispatch_desc.NodeCPUInput.pRecords = &cfg;
                dispatch_desc.NodeCPUInput.RecordStrideInBytes = sizeof(cfg);

                output = workgraph_create_zeroed_output(&context, sizeof(values));
                workgraph_record_dispatch(&context, context.context.list, &ident, backing_4m,
                        size_4m, output, &dispatch_desc);
                workgraph_read_output(&context, output, values, ARRAY_SIZE(values));

                ok(values[6] == 0u, "SparseBroadL1(4M) ran %u zero-grid invocations, expected 0.\n", values[6]);
                ok(values[7] == (cases[c].has_valid ? 8u : 0u),
                        "SparseBroadL1(4M) ran %u valid groups, expected %u.\n",
                        values[7], cases[c].has_valid ? 8u : 0u);
                ok(values[8] == (cases[c].has_valid ? 72u : 0u),
                        "SparseBroadL1(4M) leaf sum %u, expected %u.\n",
                        values[8], cases[c].has_valid ? 72u : 0u);
                ok(ID3D12Device_GetDeviceRemovedReason(context.context.device) == S_OK,
                        "SparseBroadL1(4M) triggered device removal.\n");
                if (workgraph_v1_read_sched_header(&context, backing_4m, 3u, &shdr))
                    workgraph_v1_check_clean_sched(&shdr, "SparseBroadL1(4M)",
                            cases[c].exp_rounds, cases[c].min_bound_only);
                ID3D12Resource_Release(output);
            }

            /* Subcase 4b: MinSizeInBytes chunked producer -> interior broadcast (13,000 + valid). */
            {
                D3D12_DISPATCH_GRAPH_DESC dispatch_desc;
                struct prod_cfg cfg = { 13000u, 1u };
                ID3D12Resource *output;
                uint32_t values[16];

                vkd3d_test_set_context("sparse-l1-broadcast(Min)");
                memset(&dispatch_desc, 0, sizeof(dispatch_desc));
                dispatch_desc.Mode = D3D12_DISPATCH_MODE_NODE_CPU_INPUT;
                dispatch_desc.NodeCPUInput.EntrypointIndex = 0;
                dispatch_desc.NodeCPUInput.NumRecords = 1;
                dispatch_desc.NodeCPUInput.pRecords = &cfg;
                dispatch_desc.NodeCPUInput.RecordStrideInBytes = sizeof(cfg);

                output = workgraph_create_zeroed_output(&context, sizeof(values));
                workgraph_record_dispatch(&context, context.context.list, &ident, backing_min,
                        reqs.MinSizeInBytes, output, &dispatch_desc);
                workgraph_read_output(&context, output, values, ARRAY_SIZE(values));
                ok(values[6] == 0u, "SparseBroadL1(Min) ran %u zero-grid invocations, expected 0.\n", values[6]);
                ok(values[7] == 8u, "SparseBroadL1(Min) ran %u valid groups, expected 8.\n", values[7]);
                ok(values[8] == 72u, "SparseBroadL1(Min) leaf sum %u, expected 72.\n", values[8]);
                ok(ID3D12Device_GetDeviceRemovedReason(context.context.device) == S_OK,
                        "SparseBroadL1(Min) triggered device removal.\n");
                if (workgraph_v1_read_sched_header(&context, backing_min, 3u, &shdr))
                    workgraph_v1_check_clean_sched(&shdr, "SparseBroadL1(Min)", 3u, true);
                ID3D12Resource_Release(output);
            }
        }
        if (backing_4m)
            ID3D12Resource_Release(backing_4m);
        if (backing_min)
            ID3D12Resource_Release(backing_min);
        if (pso)
            ID3D12StateObject_Release(pso);
    }

    vkd3d_test_set_context(NULL);
    destroy_workgraph_test_context(&context);
}
