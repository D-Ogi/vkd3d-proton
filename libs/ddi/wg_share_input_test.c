/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: LGPL-2.1-or-later
 * Offline host tests for the production Work Graphs parse-and-prepare phase
 * (d3d12_wg_state_object_parse_and_prepare / d3d12_wg_state_object_destroy_parsed_data):
 * - C ABI padding-hole placement for node_input_is_rw in dxil_spv_node_input_data
 *   and vkd3d_shader_node_input_data (unchanged struct size and record_size offset).
 * - Rejection (E_INVALIDARG) of sharing plain read-write input records
 *   (RWDispatchNodeInputRecord, RWThreadNodeInputRecord, RWGroupNodeInputRecords)
 *   without [NodeTrackRWInputSharing], whether as owner or reader and via HLSL
 *   [NodeShareInputOf] or API pShareInputOf overrides.
 * - Rejection (E_INVALIDARG) of sharing [NodeTrackRWInputSharing] RW input records,
 *   self-sharing overrides, and sharing an owner absent from the populated graph.
 * - Positive controls (S_OK from parse-and-prepare, confirming graph acceptance
 *   prior to module/pipeline compilation) for read-only / empty shared inputs,
 *   unshared plain RW and RW-tracked nodes, and clearing [NodeShareInputOf] on
 *   an RW node via override.
 * No GPU or Vulkan driver required.
 */
#define VKD3D_DBG_CHANNEL VKD3D_DBG_CHANNEL_API
#ifndef DXIL_SPV_ENABLE_EXPERIMENTAL_WORKGRAPHS
#define DXIL_SPV_ENABLE_EXPERIMENTAL_WORKGRAPHS
#endif

#include "../vkd3d/vkd3d_private.h"
#include "dxil_spirv_c.h"
#include "../../subprojects/dxil-spirv/tests/wg_rw_input_fixture.h"

#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned int g_checks;
static unsigned int g_failures;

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
    ++g_checks; \
    if (!(cond)) { \
        fprintf(stderr, "FAIL (%s:%d): ", __FILE__, __LINE__); \
        fprintf(stderr, __VA_ARGS__); \
        fprintf(stderr, "\n"); \
        ++g_failures; \
    } \
} while (0)

#if INTPTR_MAX == INT64_MAX
STATIC_ASSERT(sizeof(dxil_spv_node_input_data) == 120);
STATIC_ASSERT(offsetof(dxil_spv_node_input_data, is_program_entry) == 114);
STATIC_ASSERT(offsetof(dxil_spv_node_input_data, node_input_is_rw) == 115);
STATIC_ASSERT(offsetof(dxil_spv_node_input_data, record_size) == 116);
#else
STATIC_ASSERT(sizeof(dxil_spv_node_input_data) == 108);
STATIC_ASSERT(offsetof(dxil_spv_node_input_data, is_program_entry) == 102);
STATIC_ASSERT(offsetof(dxil_spv_node_input_data, node_input_is_rw) == 103);
STATIC_ASSERT(offsetof(dxil_spv_node_input_data, record_size) == 104);
#endif
STATIC_ASSERT(offsetof(struct vkd3d_shader_node_input_data, node_input_is_rw) ==
        offsetof(struct vkd3d_shader_node_input_data, is_program_entry) + 1);
STATIC_ASSERT(offsetof(struct vkd3d_shader_node_input_data, record_size) ==
        offsetof(struct vkd3d_shader_node_input_data, node_input_is_rw) + 1);

static HRESULT run_parse_and_prepare(const WCHAR *program_name,
        const D3D12_NODE_ID *entrypoints, UINT num_entrypoints,
        const D3D12_NODE *nodes, UINT num_nodes)
{
    struct d3d12_wg_state_object_data *parsed = NULL;
    struct d3d12_device *device;
    D3D12_DXIL_LIBRARY_DESC lib_desc;
    D3D12_WORK_GRAPH_DESC wg_desc;
    D3D12_STATE_SUBOBJECT subs[2];
    D3D12_STATE_OBJECT_DESC so_desc;
    HRESULT hr;

    device = calloc(1, sizeof(*device));
    if (!device)
        return E_OUTOFMEMORY;
    memset(&lib_desc, 0, sizeof(lib_desc));
    memset(&wg_desc, 0, sizeof(wg_desc));
    memset(subs, 0, sizeof(subs));
    memset(&so_desc, 0, sizeof(so_desc));

    lib_desc.DXILLibrary.pShaderBytecode = kWgRwInputDxil;
    lib_desc.DXILLibrary.BytecodeLength = sizeof(kWgRwInputDxil);

    wg_desc.ProgramName = program_name;
    wg_desc.Flags = D3D12_WORK_GRAPH_FLAG_NONE;
    wg_desc.NumEntrypoints = num_entrypoints;
    wg_desc.pEntrypoints = entrypoints;
    wg_desc.NumExplicitlyDefinedNodes = num_nodes;
    wg_desc.pExplicitlyDefinedNodes = nodes;

    subs[0].Type = D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY;
    subs[0].pDesc = &lib_desc;
    subs[1].Type = D3D12_STATE_SUBOBJECT_TYPE_WORK_GRAPH;
    subs[1].pDesc = &wg_desc;

    so_desc.Type = D3D12_STATE_OBJECT_TYPE_EXECUTABLE;
    so_desc.NumSubobjects = 2;
    so_desc.pSubobjects = subs;

    hr = d3d12_wg_state_object_parse_and_prepare(device, &so_desc, &parsed);
    if (SUCCEEDED(hr))
        CHECK(parsed != NULL, "parse_and_prepare returned S_OK with NULL parsed data");
    else
        CHECK(parsed == NULL, "parse_and_prepare returned %#x with non-NULL parsed data", (unsigned)hr);
    d3d12_wg_state_object_destroy_parsed_data(parsed, device);
    free(device);
    return hr;
}

static D3D12_NODE make_plain_node(const WCHAR *shader)
{
    D3D12_NODE n;
    memset(&n, 0, sizeof(n));
    n.NodeType = D3D12_NODE_TYPE_SHADER;
    n.Shader.Shader = shader;
    n.Shader.OverridesType = D3D12_NODE_OVERRIDES_TYPE_NONE;
    return n;
}

int main(void)
{
    HRESULT hr;

    /* 1. Negative: plain RWDispatchNodeInputRecord owner (no [NodeTrackRWInputSharing]) + RO reader. */
    {
        const D3D12_NODE_ID ep = { u"PlainRwBroadcast", 0 };
        D3D12_NODE nodes[2] = { make_plain_node(u"PlainRwBroadcast"), make_plain_node(u"SharePlainRwOwner") };
        hr = run_parse_and_prepare(u"SharePlainRwBroadcastOwner", &ep, 1, nodes, 2);
        CHECK(hr == E_INVALIDARG, "Plain RW broadcast owner shared: got %#x, expected E_INVALIDARG", (unsigned)hr);
    }

    /* 2. Negative: plain RWThreadNodeInputRecord owner + RO thread reader. */
    {
        const D3D12_NODE_ID ep = { u"PlainRwThread", 0 };
        D3D12_NODE nodes[2] = { make_plain_node(u"PlainRwThread"), make_plain_node(u"SharePlainRwThread") };
        hr = run_parse_and_prepare(u"SharePlainRwThreadOwner", &ep, 1, nodes, 2);
        CHECK(hr == E_INVALIDARG, "Plain RW thread owner shared: got %#x, expected E_INVALIDARG", (unsigned)hr);
    }

    /* 3. Negative: plain RWGroupNodeInputRecords owner + RO coalescing reader. */
    {
        const D3D12_NODE_ID ep = { u"PlainRwCoalescing", 0 };
        D3D12_NODE nodes[2] = { make_plain_node(u"PlainRwCoalescing"), make_plain_node(u"SharePlainRwCoalescing") };
        hr = run_parse_and_prepare(u"SharePlainRwCoalescingOwner", &ep, 1, nodes, 2);
        CHECK(hr == E_INVALIDARG, "Plain RW coalescing owner shared: got %#x, expected E_INVALIDARG", (unsigned)hr);
    }

    /* 4. Negative: read-only owner + plain RWDispatchNodeInputRecord reader. */
    {
        const D3D12_NODE_ID ep = { u"RoBroadcast", 0 };
        D3D12_NODE nodes[2] = { make_plain_node(u"RoBroadcast"), make_plain_node(u"SharePlainRwReader") };
        hr = run_parse_and_prepare(u"SharePlainRwReaderNode", &ep, 1, nodes, 2);
        CHECK(hr == E_INVALIDARG, "Plain RW reader sharing RO owner: got %#x, expected E_INVALIDARG", (unsigned)hr);
    }

    /* 5. Negative: plain RW owner shared via API pShareInputOf override. */
    {
        const D3D12_NODE_ID ep = { u"PlainRwBroadcast", 0 };
        const D3D12_NODE_ID share_target = { u"PlainRwBroadcast", 0 };
        D3D12_THREAD_LAUNCH_OVERRIDES ov;
        D3D12_NODE nodes[2] = { make_plain_node(u"PlainRwBroadcast"), make_plain_node(u"RoThread") };
        memset(&ov, 0, sizeof(ov));
        ov.pShareInputOf = &share_target;
        nodes[1].Shader.OverridesType = D3D12_NODE_OVERRIDES_TYPE_THREAD_LAUNCH;
        nodes[1].Shader.pThreadLaunchOverrides = &ov;
        hr = run_parse_and_prepare(u"SharePlainRwViaOverride", &ep, 1, nodes, 2);
        CHECK(hr == E_INVALIDARG, "Plain RW owner via pShareInputOf: got %#x, expected E_INVALIDARG", (unsigned)hr);
    }

    /* 6. Negative: [NodeTrackRWInputSharing] RW owner shared across nodes. */
    {
        const D3D12_NODE_ID ep = { u"TrackedRwBroadcast", 0 };
        D3D12_NODE nodes[2] = { make_plain_node(u"TrackedRwBroadcast"), make_plain_node(u"ShareTrackedRwOwner") };
        hr = run_parse_and_prepare(u"ShareTrackedRwOwner", &ep, 1, nodes, 2);
        CHECK(hr == E_INVALIDARG, "RW-tracked owner shared: got %#x, expected E_INVALIDARG", (unsigned)hr);
    }

    /* 7. Negative: self-sharing via pShareInputOf override. */
    {
        const D3D12_NODE_ID ep = { u"RoBroadcast", 0 };
        const D3D12_NODE_ID self_id = { u"RoBroadcast", 0 };
        D3D12_BROADCASTING_LAUNCH_OVERRIDES ov;
        D3D12_NODE nodes[1] = { make_plain_node(u"RoBroadcast") };
        memset(&ov, 0, sizeof(ov));
        ov.pShareInputOf = &self_id;
        nodes[0].Shader.OverridesType = D3D12_NODE_OVERRIDES_TYPE_BROADCASTING_LAUNCH;
        nodes[0].Shader.pBroadcastingLaunchOverrides = &ov;
        hr = run_parse_and_prepare(u"ShareBadSelfOverride", &ep, 1, nodes, 1);
        CHECK(hr == E_INVALIDARG, "Self-sharing override: got %#x, expected E_INVALIDARG", (unsigned)hr);
    }

    /* 8. Negative: shared-input owner absent from the populated work graph. */
    {
        const D3D12_NODE_ID ep = { u"RoThread", 0 };
        D3D12_NODE nodes[2] = { make_plain_node(u"RoThread"), make_plain_node(u"RoBroadcastReader") };
        hr = run_parse_and_prepare(u"ShareBadMissingOwner", &ep, 1, nodes, 2);
        CHECK(hr == E_INVALIDARG, "Shared owner outside graph: got %#x, expected E_INVALIDARG", (unsigned)hr);
    }

    /* 9. Positive control: read-only owner + read-only reader. */
    {
        const D3D12_NODE_ID ep = { u"RoBroadcast", 0 };
        D3D12_NODE nodes[2] = { make_plain_node(u"RoBroadcast"), make_plain_node(u"RoBroadcastReader") };
        hr = run_parse_and_prepare(u"ShareRoValid", &ep, 1, nodes, 2);
        CHECK(hr == S_OK, "Read-only owner + read-only reader: got %#x, expected S_OK", (unsigned)hr);
    }

    /* 10. Positive control: read-only owner + EmptyNodeInput reader. */
    {
        const D3D12_NODE_ID ep = { u"RoBroadcast", 0 };
        D3D12_NODE nodes[2] = { make_plain_node(u"RoBroadcast"), make_plain_node(u"EmptyReader") };
        hr = run_parse_and_prepare(u"ShareRoEmptyValid", &ep, 1, nodes, 2);
        CHECK(hr == S_OK, "Read-only owner + empty reader: got %#x, expected S_OK", (unsigned)hr);
    }

    /* 11. Positive control: read-only owner + read-only thread reader via API pShareInputOf override. */
    {
        const D3D12_NODE_ID ep = { u"RoBroadcast", 0 };
        const D3D12_NODE_ID share_target = { u"RoBroadcast", 0 };
        D3D12_THREAD_LAUNCH_OVERRIDES ov;
        D3D12_NODE nodes[2] = { make_plain_node(u"RoBroadcast"), make_plain_node(u"RoThread") };
        memset(&ov, 0, sizeof(ov));
        ov.pShareInputOf = &share_target;
        nodes[1].Shader.OverridesType = D3D12_NODE_OVERRIDES_TYPE_THREAD_LAUNCH;
        nodes[1].Shader.pThreadLaunchOverrides = &ov;
        hr = run_parse_and_prepare(u"ShareRoOverrideValid", &ep, 1, nodes, 2);
        CHECK(hr == S_OK, "Read-only owner via pShareInputOf: got %#x, expected S_OK", (unsigned)hr);
    }

    /* 12. Positive control: unshared plain RW nodes (broadcast, thread, coalescing). */
    {
        const D3D12_NODE_ID eps[3] = {
            { u"PlainRwBroadcast", 0 },
            { u"PlainRwThread", 0 },
            { u"PlainRwCoalescing", 0 },
        };
        D3D12_NODE nodes[3] = {
            make_plain_node(u"PlainRwBroadcast"),
            make_plain_node(u"PlainRwThread"),
            make_plain_node(u"PlainRwCoalescing"),
        };
        hr = run_parse_and_prepare(u"UnsharedPlainRwValid", eps, 3, nodes, 3);
        CHECK(hr == S_OK, "Unshared plain RW nodes: got %#x, expected S_OK", (unsigned)hr);
    }

    /* 13. Positive control: unshared [NodeTrackRWInputSharing] RW broadcast node. */
    {
        const D3D12_NODE_ID ep = { u"TrackedRwBroadcast", 0 };
        D3D12_NODE nodes[1] = { make_plain_node(u"TrackedRwBroadcast") };
        hr = run_parse_and_prepare(u"UnsharedTrackedRwValid", &ep, 1, nodes, 1);
        CHECK(hr == S_OK, "Unshared RW-tracked node: got %#x, expected S_OK", (unsigned)hr);
    }

    /* 14. Positive control: clearing [NodeShareInputOf] on a plain RW reader via empty pShareInputOf override. */
    {
        const D3D12_NODE_ID eps[2] = { { u"RoBroadcast", 0 }, { u"SharePlainRwReader", 0 } };
        const D3D12_NODE_ID clear_share = { u"", 0 };
        D3D12_BROADCASTING_LAUNCH_OVERRIDES ov;
        D3D12_NODE nodes[2] = { make_plain_node(u"RoBroadcast"), make_plain_node(u"SharePlainRwReader") };
        memset(&ov, 0, sizeof(ov));
        ov.pShareInputOf = &clear_share;
        nodes[1].Shader.OverridesType = D3D12_NODE_OVERRIDES_TYPE_BROADCASTING_LAUNCH;
        nodes[1].Shader.pBroadcastingLaunchOverrides = &ov;
        hr = run_parse_and_prepare(u"ClearPlainRwShareValid", eps, 2, nodes, 2);
        CHECK(hr == S_OK, "Cleared share on plain RW node: got %#x, expected S_OK", (unsigned)hr);
    }

    printf("wg_share_input_test: %u checks, %u failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
