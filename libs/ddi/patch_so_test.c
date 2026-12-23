/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: LGPL-2.1-or-later
 * Offline host tests for BD-480 (non-mesh IO signature validation) and
 * BD-482 (GS InputPatch<1..32> dxil-spirv lowering, synthetic TCS/TES SPIR-V,
 * and VS+StreamOut PATCHLIST classification). No GPU or Vulkan device required.
 */
#define VKD3D_DBG_CHANNEL VKD3D_DBG_CHANNEL_API

#include "../vkd3d/vkd3d_private.h"
#include "dxil_spirv_c.h"
#include "spirv/unified1/spirv.h"
#include "patch_so_test_shaders.h"

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned int failures;
static const char *dump_dir;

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
    if (!(cond)) { \
        fprintf(stderr, "FAIL (%s:%d): ", __FILE__, __LINE__); \
        fprintf(stderr, __VA_ARGS__); \
        fprintf(stderr, "\n"); \
        ++failures; \
    } \
} while (0)

static void maybe_dump_spirv(const char *name, const struct vkd3d_shader_code *code)
{
    char path[512];
    FILE *fp;

    if (!dump_dir || !code || !code->code || !code->size)
        return;
    snprintf(path, sizeof(path), "%s/%s.spv", dump_dir, name);
    fp = fopen(path, "wb");
    if (fp)
    {
        fwrite(code->code, 1, code->size, fp);
        fclose(fp);
    }
}

static void test_io_signatures(void)
{
    /* Case 1: HLSL VS paired with D3DAssemble PS (different semantics + 32-bit float/uint bit-cast). */
    static struct vkd3d_shader_signature_element vs_out_elems[] = {
        { "SV_Position", 0, 0, VKD3D_SV_POSITION, VKD3D_TYPE_FLOAT, 0, 0xf, VKD3D_SHADER_MINIMUM_PRECISION_NONE },
        { "TEXCOORD",    0, 0, VKD3D_SV_NONE,     VKD3D_TYPE_FLOAT, 1, 0xf, VKD3D_SHADER_MINIMUM_PRECISION_NONE },
        { "TEXCOORD",    1, 0, VKD3D_SV_NONE,     VKD3D_TYPE_UINT,  2, 0x3, VKD3D_SHADER_MINIMUM_PRECISION_NONE },
    };
    static struct vkd3d_shader_signature_element ps_in_d3dassemble[] = {
        { "POSITION", 0, 0, VKD3D_SV_POSITION, VKD3D_TYPE_FLOAT, 0, 0xf, VKD3D_SHADER_MINIMUM_PRECISION_NONE },
        { "",         0, 0, VKD3D_SV_NONE,     VKD3D_TYPE_UINT,  1, 0xf, VKD3D_SHADER_MINIMUM_PRECISION_NONE },
        { "FOO",      0, 0, VKD3D_SV_NONE,     VKD3D_TYPE_INT,   2, 0x3, VKD3D_SHADER_MINIMUM_PRECISION_NONE },
    };
    static struct vkd3d_shader_signature_element vs_split_elems[] = {
        { "A", 0, 0, VKD3D_SV_NONE, VKD3D_TYPE_FLOAT, 1, 0x3, VKD3D_SHADER_MINIMUM_PRECISION_NONE },
        { "B", 0, 0, VKD3D_SV_NONE, VKD3D_TYPE_UINT,  1, 0xc, VKD3D_SHADER_MINIMUM_PRECISION_NONE },
    };
    static struct vkd3d_shader_signature_element ps_merged_elems[] = {
        { "V", 0, 0, VKD3D_SV_NONE, VKD3D_TYPE_FLOAT, 1, 0xf, VKD3D_SHADER_MINIMUM_PRECISION_NONE },
    };
    static struct vkd3d_shader_signature_element vs_split_same_name_elems[] = {
        { "TEXCOORD", 0, 0, VKD3D_SV_NONE, VKD3D_TYPE_FLOAT, 1, 0x3, VKD3D_SHADER_MINIMUM_PRECISION_NONE },
        { "TEXCOORD", 1, 0, VKD3D_SV_NONE, VKD3D_TYPE_UINT,  1, 0xc, VKD3D_SHADER_MINIMUM_PRECISION_NONE },
    };
    static struct vkd3d_shader_signature_element ps_split_same_name_elems[] = {
        { "TEXCOORD", 0, 0, VKD3D_SV_NONE, VKD3D_TYPE_FLOAT, 1, 0xf, VKD3D_SHADER_MINIMUM_PRECISION_NONE },
    };
    static struct vkd3d_shader_signature_element ps_reassigned_reg_elems[] = {
        { "TEXCOORD", 1, 0, VKD3D_SV_NONE, VKD3D_TYPE_FLOAT, 1, 0xf, VKD3D_SHADER_MINIMUM_PRECISION_NONE },
    };
    static struct vkd3d_shader_signature_element ps_wrong_reg_elems[] = {
        { "TEXCOORD", 0, 0, VKD3D_SV_NONE, VKD3D_TYPE_FLOAT, 5, 0xf, VKD3D_SHADER_MINIMUM_PRECISION_NONE },
    };
    static struct vkd3d_shader_signature_element ps_overmask_elems[] = {
        { "OTHER", 0, 0, VKD3D_SV_NONE, VKD3D_TYPE_UINT, 2, 0x7, VKD3D_SHADER_MINIMUM_PRECISION_NONE },
    };
    static struct vkd3d_shader_signature_element ps_min16_elems[] = {
        { "TEXCOORD", 0, 0, VKD3D_SV_NONE, VKD3D_TYPE_FLOAT, 1, 0xf, VKD3D_SHADER_MINIMUM_PRECISION_FLOAT_16 },
    };
    static struct vkd3d_shader_signature_element hs_out_elems[] = {
        { "CP", 0, 0, VKD3D_SV_NONE, VKD3D_TYPE_FLOAT, 0, 0xf, VKD3D_SHADER_MINIMUM_PRECISION_NONE },
    };
    static struct vkd3d_shader_signature_element ds_in_subset_elems[] = {
        { "CP_ALT", 0, 0, VKD3D_SV_NONE, VKD3D_TYPE_FLOAT, 0, 0x3, VKD3D_SHADER_MINIMUM_PRECISION_NONE },
    };
    static struct vkd3d_shader_signature_element ds_in_exact_elems[] = {
        { "CP_ALT", 0, 0, VKD3D_SV_NONE, VKD3D_TYPE_UINT, 0, 0xf, VKD3D_SHADER_MINIMUM_PRECISION_NONE },
    };
    static struct vkd3d_shader_signature_element ps_primid_elems[] = {
        { "SV_PrimitiveID", 0, 0, VKD3D_SV_PRIMITIVE_ID, VKD3D_TYPE_UINT, 3, 0x1, VKD3D_SHADER_MINIMUM_PRECISION_NONE },
    };
    struct vkd3d_shader_signature vs_out = { vs_out_elems, ARRAY_SIZE(vs_out_elems) };
    struct vkd3d_shader_signature ps_in = { ps_in_d3dassemble, ARRAY_SIZE(ps_in_d3dassemble) };
    struct vkd3d_shader_signature vs_split = { vs_split_elems, ARRAY_SIZE(vs_split_elems) };
    struct vkd3d_shader_signature ps_merged = { ps_merged_elems, ARRAY_SIZE(ps_merged_elems) };
    struct vkd3d_shader_signature vs_split_same_name = { vs_split_same_name_elems, ARRAY_SIZE(vs_split_same_name_elems) };
    struct vkd3d_shader_signature ps_split_same_name = { ps_split_same_name_elems, ARRAY_SIZE(ps_split_same_name_elems) };
    struct vkd3d_shader_signature ps_reassigned_reg = { ps_reassigned_reg_elems, ARRAY_SIZE(ps_reassigned_reg_elems) };
    struct vkd3d_shader_signature ps_wrong_reg = { ps_wrong_reg_elems, ARRAY_SIZE(ps_wrong_reg_elems) };
    struct vkd3d_shader_signature ps_overmask = { ps_overmask_elems, ARRAY_SIZE(ps_overmask_elems) };
    struct vkd3d_shader_signature ps_min16 = { ps_min16_elems, ARRAY_SIZE(ps_min16_elems) };
    struct vkd3d_shader_signature hs_out = { hs_out_elems, ARRAY_SIZE(hs_out_elems) };
    struct vkd3d_shader_signature ds_in_subset = { ds_in_subset_elems, ARRAY_SIZE(ds_in_subset_elems) };
    struct vkd3d_shader_signature ds_in_exact = { ds_in_exact_elems, ARRAY_SIZE(ds_in_exact_elems) };
    struct vkd3d_shader_signature ps_primid = { ps_primid_elems, ARRAY_SIZE(ps_primid_elems) };

    CHECK(vkd3d_validate_shader_io_signatures(VK_SHADER_STAGE_VERTEX_BIT, &vs_out,
            VK_SHADER_STAGE_FRAGMENT_BIT, &ps_in),
            "HLSL VS -> D3DAssemble PS with different semantics and 32-bit bit-cast must pass");

    /* Case 2: Split output register (o1.xy + o1.zw) covered by single PS input (v1.xyzw). */
    CHECK(vkd3d_validate_shader_io_signatures(VK_SHADER_STAGE_VERTEX_BIT, &vs_split,
            VK_SHADER_STAGE_FRAGMENT_BIT, &ps_merged),
            "Split output register covering full input mask must pass");

    /* Case 2b: Same-name semantic on split register (o1.xy TEXCOORD0 + o1.zw TEXCOORD1 -> v1.xyzw TEXCOORD0). */
    CHECK(vkd3d_validate_shader_io_signatures(VK_SHADER_STAGE_VERTEX_BIT, &vs_split_same_name,
            VK_SHADER_STAGE_FRAGMENT_BIT, &ps_split_same_name),
            "Same-name split output register must fall through to register coverage and pass");

    /* Case 2c: Same-name semantic reassigned to a different produced register (o1 exists -> v1 TEXCOORD1). */
    CHECK(vkd3d_validate_shader_io_signatures(VK_SHADER_STAGE_VERTEX_BIT, &vs_out,
            VK_SHADER_STAGE_FRAGMENT_BIT, &ps_reassigned_reg),
            "Same-name semantic on another produced register must fall through to register matching and pass");

    /* Case 3: Unproduced register_index must fail even if semantic name matches another register. */
    CHECK(!vkd3d_validate_shader_io_signatures(VK_SHADER_STAGE_VERTEX_BIT, &vs_out,
            VK_SHADER_STAGE_FRAGMENT_BIT, &ps_wrong_reg),
            "Mismatched register_index must fail");

    /* Case 4: Unprovided mask bits must fail. */
    CHECK(!vkd3d_validate_shader_io_signatures(VK_SHADER_STAGE_VERTEX_BIT, &vs_out,
            VK_SHADER_STAGE_FRAGMENT_BIT, &ps_overmask),
            "Unprovided mask bits on register fallback must fail");

    /* Case 5: Min precision mismatch must fail. */
    CHECK(!vkd3d_validate_shader_io_signatures(VK_SHADER_STAGE_VERTEX_BIT, &vs_out,
            VK_SHADER_STAGE_FRAGMENT_BIT, &ps_min16),
            "Min-precision mismatch must fail");

    /* Case 6: TES exact-mask rule must reject subset mask, accept exact mask with renamed semantic. */
    CHECK(!vkd3d_validate_shader_io_signatures(VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT, &hs_out,
            VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT, &ds_in_subset),
            "TES subset mask must fail");
    CHECK(vkd3d_validate_shader_io_signatures(VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT, &hs_out,
            VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT, &ds_in_exact),
            "TES exact mask with renamed semantic and 32-bit bit-cast must pass");

    /* Case 7: SV_PrimitiveID generated for VS->PS, rejected for GS->PS when not output by GS. */
    CHECK(vkd3d_validate_shader_io_signatures(VK_SHADER_STAGE_VERTEX_BIT, &vs_out,
            VK_SHADER_STAGE_FRAGMENT_BIT, &ps_primid),
            "SV_PrimitiveID in PS after VS must pass");
    CHECK(!vkd3d_validate_shader_io_signatures(VK_SHADER_STAGE_GEOMETRY_BIT, &vs_out,
            VK_SHADER_STAGE_FRAGMENT_BIT, &ps_primid),
            "SV_PrimitiveID in PS after GS without GS export must fail");
}

static void inspect_spirv_structure(const char *label, const struct vkd3d_shader_code *code,
        bool expect_input_lines, unsigned int expect_output_vertices, bool expect_isolines,
        uint32_t expected_spec_ids_mask)
{
    const uint32_t *words = code->code;
    size_t word_count = code->size / sizeof(uint32_t);
    size_t off = 5;
    bool saw_input_lines = false, saw_isolines = false, saw_psb = false;
    unsigned int saw_output_vertices = 0, control_barriers = 0;
    uint32_t seen_spec_ids_mask = 0;
    uint32_t const_u32_val[512];
    bool const_u32_set[512];

    memset(const_u32_val, 0, sizeof(const_u32_val));
    memset(const_u32_set, 0, sizeof(const_u32_set));

    CHECK(words && code->size >= 20 && (code->size % 4) == 0, "%s: invalid SPIR-V size %zu", label, code->size);
    if (!words || word_count < 5)
        return;
    CHECK(words[0] == SpvMagicNumber, "%s: bad SPIR-V magic %#x", label, words[0]);

    while (off < word_count)
    {
        uint32_t hdr = words[off];
        uint32_t op = hdr & SpvOpCodeMask;
        uint32_t len = hdr >> SpvWordCountShift;
        CHECK(len >= 1 && off + len <= word_count, "%s: malformed instruction at word %zu (len %u)", label, off, len);
        if (len < 1 || off + len > word_count)
            break;

        if (op == SpvOpCapability && len == 2 && words[off + 1] == SpvCapabilityPhysicalStorageBufferAddresses)
            saw_psb = true;
        else if (op == SpvOpExecutionMode && len >= 3)
        {
            if (words[off + 2] == SpvExecutionModeInputLines)
                saw_input_lines = true;
            else if (words[off + 2] == SpvExecutionModeIsolines)
                saw_isolines = true;
            else if (words[off + 2] == SpvExecutionModeOutputVertices && len == 4)
                saw_output_vertices = words[off + 3];
        }
        else if (op == SpvOpConstant && len == 4)
        {
            uint32_t id = words[off + 2];
            uint32_t val = words[off + 3];
            if (id < ARRAY_SIZE(const_u32_val))
            {
                const_u32_val[id] = val;
                const_u32_set[id] = true;
            }
            if (val == 0xffffffffu)
                CHECK(!expect_input_lines, "%s: unexpected 0xffffffff constant in GS InputPatch SPIR-V", label);
        }
        else if (op == SpvOpControlBarrier && len == 4 && expect_output_vertices)
        {
            uint32_t exec_id = words[off + 1];
            uint32_t mem_id = words[off + 2];
            uint32_t sem_id = words[off + 3];
            uint32_t expected_sem = SpvMemorySemanticsAcquireReleaseMask | SpvMemorySemanticsOutputMemoryMask;
            CHECK(exec_id < ARRAY_SIZE(const_u32_set) && const_u32_set[exec_id] &&
                    const_u32_val[exec_id] == SpvScopeWorkgroup,
                    "%s: TCS OpControlBarrier execution scope %u != Workgroup(2)",
                    label, exec_id < ARRAY_SIZE(const_u32_val) ? const_u32_val[exec_id] : 0u);
            CHECK(mem_id < ARRAY_SIZE(const_u32_set) && const_u32_set[mem_id] &&
                    const_u32_val[mem_id] == SpvScopeWorkgroup,
                    "%s: TCS OpControlBarrier memory scope %u != Workgroup(2)",
                    label, mem_id < ARRAY_SIZE(const_u32_val) ? const_u32_val[mem_id] : 0u);
            CHECK(sem_id < ARRAY_SIZE(const_u32_set) && const_u32_set[sem_id] &&
                    const_u32_val[sem_id] == expected_sem,
                    "%s: TCS OpControlBarrier semantics %#x != AcquireRelease|OutputMemory(%#x)",
                    label, sem_id < ARRAY_SIZE(const_u32_val) ? const_u32_val[sem_id] : 0u, expected_sem);
            control_barriers++;
        }
        else if (op == SpvOpDecorate && len == 4 && words[off + 2] == SpvDecorationSpecId)
        {
            uint32_t sid = words[off + 3];
            if (sid >= 1020 && sid <= 1023)
                seen_spec_ids_mask |= 1u << (sid - 1020);
        }

        off += len;
    }

    CHECK(off == word_count, "%s: did not terminate cleanly on SPIR-V word boundary", label);
    if (expect_input_lines)
        CHECK(saw_input_lines, "%s: missing ExecutionModeInputLines", label);
    if (expect_output_vertices)
    {
        CHECK(saw_output_vertices == expect_output_vertices,
                "%s: OutputVertices %u != expected %u", label, saw_output_vertices, expect_output_vertices);
        CHECK(control_barriers == 2u, "%s: expected 2 TCS OpControlBarrier ops, got %u", label, control_barriers);
    }
    if (expect_isolines)
        CHECK(saw_isolines, "%s: missing ExecutionModeIsolines", label);
    if (expected_spec_ids_mask)
    {
        CHECK(saw_psb, "%s: missing PhysicalStorageBufferAddresses capability", label);
        CHECK((seen_spec_ids_mask & expected_spec_ids_mask) == expected_spec_ids_mask,
                "%s: spec id mask %#x missing expected %#x", label, seen_spec_ids_mask, expected_spec_ids_mask);
    }
}

static void test_gs_input_patch_compile(const char *name, const void *bytecode, size_t size, unsigned int expected_cp)
{
    struct vkd3d_shader_resource_binding cbv_binding = { 0 };
    struct vkd3d_shader_interface_info iface = { 0 };
    struct vkd3d_shader_compile_arguments args = { 0 };
    struct vkd3d_shader_code in = { bytecode, size };
    struct vkd3d_shader_code out = { 0 };
    int ret;

    cbv_binding.type = VKD3D_SHADER_DESCRIPTOR_TYPE_CBV;
    cbv_binding.register_space = 0;
    cbv_binding.register_index = 0;
    cbv_binding.register_count = 1;
    cbv_binding.shader_visibility = VKD3D_SHADER_VISIBILITY_ALL;
    cbv_binding.flags = VKD3D_SHADER_BINDING_FLAG_BUFFER;
    cbv_binding.binding.set = 0;
    cbv_binding.binding.binding = 0;

    iface.stage = VK_SHADER_STAGE_GEOMETRY_BIT;
    iface.bindings = &cbv_binding;
    iface.binding_count = 1;
    args.target = VKD3D_SHADER_TARGET_SPIRV_VULKAN_1_0;
    ret = vkd3d_shader_compile_dxbc(&in, &out, NULL, 0, &iface, &args);
    CHECK(ret == VKD3D_OK, "%s: vkd3d_shader_compile_dxbc failed with %d", name, ret);
    if (ret == VKD3D_OK)
    {
        CHECK((out.meta.flags & VKD3D_SHADER_META_FLAG_GS_INPUT_PATCH) != 0,
                "%s: missing VKD3D_SHADER_META_FLAG_GS_INPUT_PATCH", name);
        CHECK(out.meta.patch_vertex_count == expected_cp,
                "%s: patch_vertex_count %u != expected %u", name, out.meta.patch_vertex_count, expected_cp);
        CHECK(out.meta.gs_input_topology == VK_PRIMITIVE_TOPOLOGY_PATCH_LIST,
                "%s: gs_input_topology %u != PATCH_LIST", name, out.meta.gs_input_topology);
        inspect_spirv_structure(name, &out, true, 0, false, 0x7u /* SpecIds 1020..1022 */);
        maybe_dump_spirv(name, &out);
        vkd3d_shader_free_shader_code(&out);
    }
}

static void test_synthetic_tcs_tes(void)
{
    struct vkd3d_shader_code tes_code = { 0 };
    struct vkd3d_shader_signature_element vs_elems[] = {
        { "SV_Position",     0, 0, VKD3D_SV_POSITION,      VKD3D_TYPE_FLOAT, 0, 0xf, VKD3D_SHADER_MINIMUM_PRECISION_NONE },
        { "DATA",            0, 0, VKD3D_SV_NONE,          VKD3D_TYPE_UINT,  1, 0x1, VKD3D_SHADER_MINIMUM_PRECISION_NONE },
        { "PACKED",          0, 0, VKD3D_SV_NONE,          VKD3D_TYPE_INT,   1, 0x6, VKD3D_SHADER_MINIMUM_PRECISION_NONE },
        { "SV_ClipDistance", 0, 0, VKD3D_SV_CLIP_DISTANCE, VKD3D_TYPE_FLOAT, 2, 0x5, VKD3D_SHADER_MINIMUM_PRECISION_NONE },
        { "SV_CullDistance", 0, 0, VKD3D_SV_CULL_DISTANCE, VKD3D_TYPE_FLOAT, 3, 0xa, VKD3D_SHADER_MINIMUM_PRECISION_NONE },
    };
    struct vkd3d_shader_signature vs_sig = { vs_elems, ARRAY_SIZE(vs_elems) };
    static const unsigned int cps[] = { 1, 2, 7, 16, 32 };
    unsigned int i;

    CHECK(vkd3d_patch_so_build_tes_spirv(&tes_code) == S_OK, "vkd3d_patch_so_build_tes_spirv failed");
    inspect_spirv_structure("synthetic_tes", &tes_code, false, 0, true, 0);
    maybe_dump_spirv("synthetic_tes", &tes_code);
    vkd3d_shader_free_shader_code(&tes_code);

    for (i = 0; i < ARRAY_SIZE(cps); i++)
    {
        struct vkd3d_shader_code tcs_code = { 0 };
        unsigned int stride_dwords = 0;
        char label[64];

        snprintf(label, sizeof(label), "synthetic_tcs_%u", cps[i]);
        CHECK(vkd3d_patch_so_build_tcs_spirv(&vs_sig, NULL, cps[i], &stride_dwords, &tcs_code) == S_OK,
                "%s: build failed", label);
        CHECK(stride_dwords == 28u, "%s: expected stride_dwords 28, got %u", label, stride_dwords);
        inspect_spirv_structure(label, &tcs_code, false, cps[i], false, 0xfu /* SpecIds 1020..1023 */);
        maybe_dump_spirv(label, &tcs_code);
        vkd3d_shader_free_shader_code(&tcs_code);
    }
}

static void test_vs_patch_stream_output_helper(void)
{
    struct d3d12_graphics_pipeline_state g;

    memset(&g, 0, sizeof(g));
    g.primitive_topology_type = D3D12_PRIMITIVE_TOPOLOGY_TYPE_PATCH;
    g.stage_flags = VK_SHADER_STAGE_VERTEX_BIT;
    g.xfb_buffer_count = 1;
    CHECK(d3d12_graphics_pipeline_is_vs_patch_stream_output(&g),
            "VS+SO with PATCH topology must be recognized");

    g.stage_flags |= VK_SHADER_STAGE_GEOMETRY_BIT;
    CHECK(!d3d12_graphics_pipeline_is_vs_patch_stream_output(&g),
            "VS+GS+SO with PATCH topology must NOT use VS-only patch SO path");

    g.stage_flags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT;
    CHECK(!d3d12_graphics_pipeline_is_vs_patch_stream_output(&g),
            "VS+HS+SO with PATCH topology must NOT use VS-only patch SO path");

    g.stage_flags = VK_SHADER_STAGE_VERTEX_BIT;
    g.xfb_buffer_count = 0;
    CHECK(!d3d12_graphics_pipeline_is_vs_patch_stream_output(&g),
            "VS without SO must NOT use VS-only patch SO path");
}

static void test_partial_linking_attach(void)
{
    struct d3d12_pipeline_state *state = calloc(1, sizeof(*state));
    struct d3d12_device *dummy_device = calloc(1, sizeof(*dummy_device));
    HRESULT hr;

    CHECK(state && dummy_device, "failed to allocate partial linking test structs");
    if (!state || !dummy_device)
    {
        free(state);
        free(dummy_device);
        return;
    }

    state->graphics.partial_pipeline = true;
    state->graphics.partial_linking = true;
    state->graphics.partial_library_count = 0; /* Not yet assigned when handle_meta() runs. */
    state->graphics.primitive_topology_type = D3D12_PRIMITIVE_TOPOLOGY_TYPE_PATCH;
    state->graphics.stage_flags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_GEOMETRY_BIT;
    state->graphics.stage_count = 2;
    state->graphics.code[1].meta.flags = VKD3D_SHADER_META_FLAG_GS_INPUT_PATCH;
    state->graphics.code[1].meta.patch_vertex_count = 7;

    hr = vkd3d_patch_so_attach_gs_input_patch(state, dummy_device, 1);
    CHECK(hr == S_OK, "partial_linking attach returned %#x, expected S_OK", (unsigned int)hr);
    CHECK(state->graphics.stage_count == 2, "partial_linking must not synthesize duplicate TCS/TES stages");
    CHECK(state->graphics.patch_vertex_count == 7, "partial_linking patch_vertex_count %u != 7",
            state->graphics.patch_vertex_count);
    CHECK((state->graphics.stage_flags & (VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT |
            VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT)) ==
            (VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT | VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT),
            "partial_linking must record synthetic TCS+TES stage flags");
    CHECK(state->graphics.gs_input_patch_synthetic_tess,
            "partial_linking must mark gs_input_patch_synthetic_tess");

    free(state);
    free(dummy_device);
}

static void test_multistream_gs_compile(const char *name, const void *bytecode, size_t size,
        unsigned int num_streams, unsigned int regs_per_stream)
{
    struct vkd3d_shader_transform_feedback_element xfb_elems[128];
    struct vkd3d_shader_transform_feedback_info xfb_info = { 0 };
    struct vkd3d_shader_interface_info iface = { 0 };
    struct vkd3d_shader_compile_arguments args = { 0 };
    struct vkd3d_shader_code in = { bytecode, size };
    struct vkd3d_shader_code out = { 0 };
    char semantic_names[128][16];
    unsigned int strides[4] = { 0, 0, 0, 0 };
    unsigned int s, r, elem_idx = 0;
    const uint32_t *words;
    size_t word_count, off;
    unsigned int max_loc = 0, loc_count = 0;
    unsigned int stream_counts[4] = { 0, 0, 0, 0 };
    bool saw_geom_streams = false, saw_xfb = false;
    int ret;

    memset(xfb_elems, 0, sizeof(xfb_elems));
    for (s = 0; s < num_streams; s++)
    {
        strides[s] = regs_per_stream * 16u;
        for (r = 0; r < regs_per_stream; r++)
        {
            snprintf(semantic_names[elem_idx], sizeof(semantic_names[elem_idx]), "S%uA", s);
            xfb_elems[elem_idx].stream_index = s;
            xfb_elems[elem_idx].semantic_name = semantic_names[elem_idx];
            xfb_elems[elem_idx].semantic_index = r;
            xfb_elems[elem_idx].component_index = 0;
            xfb_elems[elem_idx].component_count = 4;
            xfb_elems[elem_idx].output_slot = s;
            elem_idx++;
        }
    }

    xfb_info.elements = xfb_elems;
    xfb_info.element_count = elem_idx;
    xfb_info.buffer_strides = strides;
    xfb_info.buffer_stride_count = num_streams;

    iface.stage = VK_SHADER_STAGE_GEOMETRY_BIT;
    iface.xfb_info = &xfb_info;
    args.target = VKD3D_SHADER_TARGET_SPIRV_VULKAN_1_0;

    ret = vkd3d_shader_compile_dxbc(&in, &out, NULL, 0, &iface, &args);
    CHECK(ret == VKD3D_OK, "%s: vkd3d_shader_compile_dxbc failed with %d", name, ret);
    if (ret != VKD3D_OK)
        return;

    words = out.code;
    word_count = out.size / sizeof(uint32_t);
    off = 5;
    while (off < word_count)
    {
        uint32_t hdr = words[off];
        uint32_t op = hdr & SpvOpCodeMask;
        uint32_t len = hdr >> SpvWordCountShift;
        CHECK(len >= 1 && off + len <= word_count, "%s: malformed SPIR-V at word %zu", name, off);
        if (!len || off + len > word_count)
            break;

        if (op == SpvOpCapability && len >= 2 && words[off + 1] == SpvCapabilityGeometryStreams)
            saw_geom_streams = true;
        else if (op == SpvOpExecutionMode && len >= 3 && words[off + 2] == SpvExecutionModeXfb)
            saw_xfb = true;
        else if (op == SpvOpDecorate && len >= 4 && words[off + 2] == SpvDecorationLocation)
        {
            uint32_t loc = words[off + 3];
            CHECK(loc < 32u, "%s: DecorationLocation %u >= 32 (cross-stream overflow!)", name, loc);
            if (loc > max_loc)
                max_loc = loc;
            loc_count++;
        }
        else if (op == SpvOpDecorate && len >= 4 && words[off + 2] == SpvDecorationStream)
        {
            uint32_t st = words[off + 3];
            CHECK(st < num_streams, "%s: unexpected DecorationStream %u", name, st);
            if (st < 4)
                stream_counts[st]++;
        }
        off += len;
    }

    CHECK(saw_geom_streams, "%s: missing CapabilityGeometryStreams", name);
    CHECK(saw_xfb, "%s: missing ExecutionModeXfb", name);
    CHECK(max_loc == regs_per_stream - 1u, "%s: max DecorationLocation %u != expected %u",
            name, max_loc, regs_per_stream - 1u);
    CHECK(loc_count >= num_streams * regs_per_stream, "%s: expected >= %u locations, got %u",
            name, num_streams * regs_per_stream, loc_count);
    for (s = 1; s < num_streams; s++)
        CHECK(stream_counts[s] == regs_per_stream, "%s: stream %u count %u != %u",
                name, s, stream_counts[s], regs_per_stream);

    maybe_dump_spirv(name, &out);
    vkd3d_shader_free_shader_code(&out);
}

static void test_uav_resinfo_compile(const char *name, const void *bytecode, size_t size,
        unsigned int uav_count, const uint32_t *uav_flags, bool has_cbv0, bool has_srv0,
        bool expect_u32_one, bool expect_select, bool expect_bound_check)
{
    struct vkd3d_shader_resource_binding bindings[16];
    struct vkd3d_shader_interface_info iface = { 0 };
    struct vkd3d_shader_compile_arguments args = { 0 };
    struct vkd3d_shader_code in = { bytecode, size };
    struct vkd3d_shader_code out = { 0 };
    const uint32_t *words;
    size_t word_count, off;
    uint32_t undef_ids[64];
    unsigned int undef_count = 0, binding_count = 0, i, j;
    bool saw_u32_one = false, saw_select = false, saw_inot_equal = false, saw_undef_in_construct = false;
    uint32_t u32_type_id = 0;
    int ret;

    memset(bindings, 0, sizeof(bindings));
    if (has_cbv0)
    {
        bindings[binding_count].type = VKD3D_SHADER_DESCRIPTOR_TYPE_CBV;
        bindings[binding_count].register_space = 0;
        bindings[binding_count].register_index = 0;
        bindings[binding_count].register_count = 1;
        bindings[binding_count].shader_visibility = VKD3D_SHADER_VISIBILITY_ALL;
        bindings[binding_count].flags = VKD3D_SHADER_BINDING_FLAG_BUFFER;
        bindings[binding_count].binding.set = 0;
        bindings[binding_count].binding.binding = binding_count;
        binding_count++;
    }
    if (has_srv0)
    {
        bindings[binding_count].type = VKD3D_SHADER_DESCRIPTOR_TYPE_SRV;
        bindings[binding_count].register_space = 0;
        bindings[binding_count].register_index = 0;
        bindings[binding_count].register_count = 1;
        bindings[binding_count].shader_visibility = VKD3D_SHADER_VISIBILITY_ALL;
        bindings[binding_count].flags = VKD3D_SHADER_BINDING_FLAG_IMAGE;
        bindings[binding_count].binding.set = 0;
        bindings[binding_count].binding.binding = binding_count;
        binding_count++;
    }
    for (i = 0; i < uav_count; i++)
    {
        bindings[binding_count].type = VKD3D_SHADER_DESCRIPTOR_TYPE_UAV;
        bindings[binding_count].register_space = 0;
        bindings[binding_count].register_index = i;
        bindings[binding_count].register_count = 1;
        bindings[binding_count].shader_visibility = VKD3D_SHADER_VISIBILITY_ALL;
        bindings[binding_count].flags = uav_flags[i];
        bindings[binding_count].binding.set = 0;
        bindings[binding_count].binding.binding = binding_count;
        binding_count++;
    }

    iface.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    iface.bindings = bindings;
    iface.binding_count = binding_count;
    args.target = VKD3D_SHADER_TARGET_SPIRV_VULKAN_1_0;

    ret = vkd3d_shader_compile_dxbc(&in, &out, NULL, 0, &iface, &args);
    CHECK(ret == VKD3D_OK, "%s: vkd3d_shader_compile_dxbc failed with %d", name, ret);
    if (ret != VKD3D_OK)
        return;

    words = out.code;
    word_count = out.size / sizeof(uint32_t);
    off = 5;
    while (off < word_count)
    {
        uint32_t hdr = words[off];
        uint32_t op = hdr & SpvOpCodeMask;
        uint32_t len = hdr >> SpvWordCountShift;
        CHECK(len >= 1 && off + len <= word_count, "%s: malformed SPIR-V at word %zu", name, off);
        if (!len || off + len > word_count)
            break;

        if (op == SpvOpTypeInt && len == 4 && words[off + 2] == 32u && words[off + 3] == 0u)
            u32_type_id = words[off + 1];
        else if (op == SpvOpConstant && len == 4 && u32_type_id && words[off + 1] == u32_type_id &&
                words[off + 3] == 1u)
            saw_u32_one = true;
        else if (op == SpvOpUndef && len == 3 && undef_count < ARRAY_SIZE(undef_ids))
            undef_ids[undef_count++] = words[off + 2];
        else if (op == SpvOpSelect)
            saw_select = true;
        else if (op == SpvOpINotEqual)
            saw_inot_equal = true;
        else if (op == SpvOpCompositeConstruct && len >= 4)
        {
            for (i = 3; i < len; i++)
                for (j = 0; j < undef_count; j++)
                    if (words[off + i] == undef_ids[j])
                        saw_undef_in_construct = true;
        }
        off += len;
    }

    CHECK(!saw_undef_in_construct, "%s: OpCompositeConstruct padded with OpUndef instead of 0", name);
    if (expect_u32_one)
        CHECK(saw_u32_one, "%s: missing uint32 constant 1 for texture UAV .w", name);
    if (expect_bound_check)
        CHECK(saw_inot_equal && saw_select,
                "%s: missing OpINotEqual + OpSelect for unbound texture UAV .w check", name);
    if (expect_select)
        CHECK(saw_select, "%s: missing OpSelect for non-zero UAV mipLevel bounds check", name);

    maybe_dump_spirv(name, &out);
    vkd3d_shader_free_shader_code(&out);
}

static void test_min_lod_clamp_null_descriptor(void)
{
    static const struct
    {
        VkImageViewType view_type;
        uint32_t layer_count;
    } dim_cases[] = {
        { VK_IMAGE_VIEW_TYPE_1D,         1 },
        { VK_IMAGE_VIEW_TYPE_1D_ARRAY,   1 },
        { VK_IMAGE_VIEW_TYPE_2D,         1 },
        { VK_IMAGE_VIEW_TYPE_2D_ARRAY,   1 },
        { VK_IMAGE_VIEW_TYPE_CUBE,       6 },
        { VK_IMAGE_VIEW_TYPE_CUBE_ARRAY, 6 },
        { VK_IMAGE_VIEW_TYPE_3D,         1 },
    };
    struct vkd3d_format fmt_float = { DXGI_FORMAT_R32_FLOAT, VK_FORMAT_R32_SFLOAT, 4, 1, 1, 4,
            VK_IMAGE_ASPECT_COLOR_BIT, 1, VKD3D_FORMAT_TYPE_OTHER };
    struct vkd3d_format fmt_uint = { DXGI_FORMAT_R32_UINT, VK_FORMAT_R32_UINT, 4, 1, 1, 4,
            VK_IMAGE_ASPECT_COLOR_BIT, 1, VKD3D_FORMAT_TYPE_UINT };
    struct d3d12_device *dummy_device = calloc(1, sizeof(*dummy_device));
    const VkImage real_image = (VkImage)(uintptr_t)0xdead0000u;
    struct vkd3d_texture_view_desc desc;
    struct vkd3d_texture_view_create_info info;
    const VkBaseInStructure *pnext;
    bool has_min_lod;
    unsigned int i;

    CHECK(dummy_device != NULL, "failed to allocate dummy_device for minLOD NULL descriptor test");
    if (!dummy_device)
        return;

    dummy_device->device_info.image_view_min_lod_features.minLod = VK_TRUE;

    /* 1. Bound 6-mip SRV clamped past max_level (5.1f, 5.2f, FLT_MAX, +INF) must bind NULL descriptor (return false). */
    for (i = 0; i < ARRAY_SIZE(dim_cases); i++)
    {
        static const float clamps[] = { 5.1f, 5.2f, FLT_MAX, INFINITY };
        unsigned int c;

        for (c = 0; c < ARRAY_SIZE(clamps); c++)
        {
            memset(&desc, 0, sizeof(desc));
            desc.image = real_image;
            desc.view_type = dim_cases[i].view_type;
            desc.aspect_mask = VK_IMAGE_ASPECT_COLOR_BIT;
            desc.image_usage = VK_IMAGE_USAGE_SAMPLED_BIT;
            desc.format = &fmt_float;
            desc.miplevel_idx = 0;
            desc.miplevel_count = 6;
            desc.layer_idx = 0;
            desc.layer_count = dim_cases[i].layer_count;
            desc.miplevel_clamp = clamps[c];
            desc.allowed_swizzle = true;

            CHECK(!vkd3d_setup_texture_view(dummy_device, &desc, &info),
                    "clamped-out SRV must return false (NULL descriptor) for view_type=%u clamp=%g",
                    dim_cases[i].view_type, clamps[c]);
        }
    }

    /* 2. Clamped-out UINT SRV and UAV also return false (NULL descriptor). */
    memset(&desc, 0, sizeof(desc));
    desc.image = real_image;
    desc.view_type = VK_IMAGE_VIEW_TYPE_2D;
    desc.aspect_mask = VK_IMAGE_ASPECT_COLOR_BIT;
    desc.image_usage = VK_IMAGE_USAGE_SAMPLED_BIT;
    desc.format = &fmt_uint;
    desc.miplevel_idx = 0;
    desc.miplevel_count = 6;
    desc.layer_count = 1;
    desc.miplevel_clamp = 6.0f;
    CHECK(!vkd3d_setup_texture_view(dummy_device, &desc, &info),
            "clamped-out UINT SRV must return false");

    desc.image_usage = VK_IMAGE_USAGE_STORAGE_BIT;
    CHECK(!vkd3d_setup_texture_view(dummy_device, &desc, &info),
            "clamped-out UAV must return false");

    /* 3. In-range minLOD (4.5 <= max_level=5) keeps real image + min_lod_desc. */
    desc.image_usage = VK_IMAGE_USAGE_SAMPLED_BIT;
    desc.format = &fmt_float;
    desc.miplevel_clamp = 4.5f;
    CHECK(vkd3d_setup_texture_view(dummy_device, &desc, &info) &&
            info.view_desc.image == real_image,
            "in-range minLOD must keep real image");
    has_min_lod = false;
    for (pnext = info.view_desc.pNext; pnext; pnext = pnext->pNext)
        if (pnext->sType == VK_STRUCTURE_TYPE_IMAGE_VIEW_MIN_LOD_CREATE_INFO_EXT)
            has_min_lod = true;
    CHECK(has_min_lod, "in-range minLOD must attach VkImageViewMinLodCreateInfoEXT");

    free(dummy_device);
}

static void test_clear_uav_waw_barrier(void)
{
    struct d3d12_command_list_clear_uav_tracking tracking;
    struct vkd3d_format color_fmt;
    struct d3d12_resource img_a, img_b, buf_a;
    struct d3d12_resource extra_imgs[VKD3D_CLEAR_UAV_TRACKING_MAX_CLEARS + 1];
    VkPipelineStageFlags2 shader_stages = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
            VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    VkMemoryBarrier2 mem_barrier;
    VkImageMemoryBarrier2 img_barrier;
    bool is_image = false;
    bool need_barrier;
    unsigned int i;

    memset(&color_fmt, 0, sizeof(color_fmt));
    color_fmt.dxgi_format = DXGI_FORMAT_NV12;
    color_fmt.vk_aspect_mask = VK_IMAGE_ASPECT_PLANE_0_BIT | VK_IMAGE_ASPECT_PLANE_1_BIT;

    memset(&img_a, 0, sizeof(img_a));
    img_a.desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    img_a.desc.MipLevels = 2;
    img_a.desc.DepthOrArraySize = 1;
    img_a.format = &color_fmt;
    img_a.res.vk_image = (VkImage)(uintptr_t)0xA001;

    memset(&img_b, 0, sizeof(img_b));
    img_b.desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    img_b.desc.MipLevels = 1;
    img_b.desc.DepthOrArraySize = 1;
    img_b.format = &color_fmt;
    img_b.res.vk_image = (VkImage)(uintptr_t)0xA002;

    memset(&buf_a, 0, sizeof(buf_a));
    buf_a.desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    buf_a.res.vk_buffer = (VkBuffer)(uintptr_t)0xB001;

    /* 1. Builtin clear -> compute clear on same image must emit image WAW barrier with COLOR aspect. */
    memset(&tracking, 0, sizeof(tracking));
    d3d12_command_list_register_clear_uav_pending(&tracking, &img_a, true);
    CHECK(tracking.num_pending_image_clears == 1 && tracking.has_clear_command && !tracking.has_shader_command,
            "pending builtin image clear must be tracked");

    need_barrier = d3d12_command_list_compute_clear_uav_waw_barrier(&tracking, &img_a,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT, shader_stages,
            &mem_barrier, &img_barrier, &is_image);
    CHECK(need_barrier && is_image, "builtin->compute on same image must emit per-image barrier");
    CHECK(img_barrier.image == img_a.res.vk_image &&
            img_barrier.srcStageMask == VK_PIPELINE_STAGE_2_CLEAR_BIT &&
            img_barrier.srcAccessMask == VK_ACCESS_2_TRANSFER_WRITE_BIT &&
            img_barrier.dstStageMask == VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT &&
            img_barrier.dstAccessMask == VK_ACCESS_2_SHADER_WRITE_BIT &&
            img_barrier.subresourceRange.aspectMask == VK_IMAGE_ASPECT_COLOR_BIT &&
            img_barrier.subresourceRange.levelCount == VK_REMAINING_MIP_LEVELS &&
            img_barrier.subresourceRange.layerCount == VK_REMAINING_ARRAY_LAYERS,
            "builtin->compute barrier masks/range mismatch");
    CHECK(tracking.num_pending_image_clears == 0 && !tracking.has_clear_command && !tracking.has_shader_command,
            "consuming only pending image must clear tracking flags");

    /* 2. Compute clear -> builtin clear on same image must also synchronize. */
    d3d12_command_list_register_clear_uav_pending(&tracking, &img_a, false);
    need_barrier = d3d12_command_list_compute_clear_uav_waw_barrier(&tracking, &img_a,
            VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, shader_stages,
            &mem_barrier, &img_barrier, &is_image);
    CHECK(need_barrier && is_image &&
            img_barrier.srcStageMask == VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT &&
            img_barrier.srcAccessMask == VK_ACCESS_2_SHADER_WRITE_BIT &&
            img_barrier.dstStageMask == VK_PIPELINE_STAGE_2_CLEAR_BIT &&
            img_barrier.dstAccessMask == VK_ACCESS_2_TRANSFER_WRITE_BIT &&
            img_barrier.subresourceRange.aspectMask == VK_IMAGE_ASPECT_COLOR_BIT,
            "compute->builtin on same image must emit per-image WAW barrier");

    /* 3. Disjoint image must NOT flush or stall. */
    d3d12_command_list_register_clear_uav_pending(&tracking, &img_a, true);
    need_barrier = d3d12_command_list_compute_clear_uav_waw_barrier(&tracking, &img_b,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT, shader_stages,
            &mem_barrier, &img_barrier, &is_image);
    CHECK(!need_barrier && tracking.num_pending_image_clears == 1,
            "disjoint image clear must not emit barrier or drop pending img_a");

    /* 4. Two tracked images (builtin img_a + compute img_b): consuming img_a preserves img_b flag. */
    d3d12_command_list_register_clear_uav_pending(&tracking, &img_b, false);
    CHECK(tracking.num_pending_image_clears == 2 && tracking.has_clear_command && tracking.has_shader_command,
            "tracking both builtin and compute clears must set both flags");
    need_barrier = d3d12_command_list_compute_clear_uav_waw_barrier(&tracking, &img_a,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT, shader_stages,
            &mem_barrier, &img_barrier, &is_image);
    CHECK(need_barrier && is_image && img_barrier.image == img_a.res.vk_image &&
            tracking.num_pending_image_clears == 1 && !tracking.has_clear_command && tracking.has_shader_command,
            "consuming img_a must recompute remaining flags from img_b");

    /* 5. Buffer clear sets global barrier and flushes while preserving full shader visibility. */
    d3d12_command_list_register_clear_uav_pending(&tracking, &buf_a, false);
    CHECK(tracking.has_global_barrier, "buffer clear must set has_global_barrier");
    need_barrier = d3d12_command_list_compute_clear_uav_waw_barrier(&tracking, &img_a,
            VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, shader_stages,
            &mem_barrier, &img_barrier, &is_image);
    CHECK(need_barrier && !is_image &&
            mem_barrier.srcStageMask == VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT &&
            mem_barrier.srcAccessMask == VK_ACCESS_2_SHADER_WRITE_BIT &&
            mem_barrier.dstStageMask == (VK_PIPELINE_STAGE_2_CLEAR_BIT | shader_stages) &&
            mem_barrier.dstAccessMask == (VK_ACCESS_2_TRANSFER_WRITE_BIT |
                    VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT) &&
            !tracking.has_global_barrier && tracking.num_pending_image_clears == 0,
            "global barrier flush must preserve shader stages and SHADER_READ|WRITE visibility");

    /* 6. Overflowing per-image tracking array must escalate to global barrier cleanly. */
    for (i = 0; i < ARRAY_SIZE(extra_imgs); i++)
    {
        memset(&extra_imgs[i], 0, sizeof(extra_imgs[i]));
        extra_imgs[i].desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        extra_imgs[i].desc.MipLevels = 1;
        extra_imgs[i].desc.DepthOrArraySize = 1;
        extra_imgs[i].format = &color_fmt;
        extra_imgs[i].res.vk_image = (VkImage)(uintptr_t)(0xC000 + i);
        d3d12_command_list_register_clear_uav_pending(&tracking, &extra_imgs[i], (i & 1) == 0);
    }
    CHECK(tracking.has_global_barrier && tracking.has_clear_command && tracking.has_shader_command,
            "exceeding tracked image limit must escalate to global barrier");
    need_barrier = d3d12_command_list_compute_clear_uav_waw_barrier(&tracking, &img_b,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT, shader_stages,
            &mem_barrier, &img_barrier, &is_image);
    CHECK(need_barrier && !is_image &&
            mem_barrier.srcStageMask == (VK_PIPELINE_STAGE_2_CLEAR_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT) &&
            mem_barrier.srcAccessMask == (VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_SHADER_WRITE_BIT) &&
            mem_barrier.dstStageMask == (VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | shader_stages) &&
            mem_barrier.dstAccessMask == (VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT),
            "escalated global barrier must include both CLEAR/COMPUTE sources and full shader dst visibility");
}

static void test_placed_footprint_copy_plan(void)
{
    struct vkd3d_format fmt_rgba8, fmt_r8, fmt_r8g8, fmt_bc1, fmt_bc3, fmt_rgba32u;
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT src_fp, dst_fp;
    struct vkd3d_placed_footprint_copy_plan plan;
    D3D12_BOX box;

    memset(&fmt_rgba8, 0, sizeof(fmt_rgba8));
    fmt_rgba8.dxgi_format = DXGI_FORMAT_R8G8B8A8_UNORM;
    fmt_rgba8.byte_count = 4;
    fmt_rgba8.block_width = 1;
    fmt_rgba8.block_height = 1;
    fmt_rgba8.block_byte_count = 1;

    memset(&fmt_r8, 0, sizeof(fmt_r8));
    fmt_r8.dxgi_format = DXGI_FORMAT_R8_UNORM;
    fmt_r8.byte_count = 1;
    fmt_r8.block_width = 1;
    fmt_r8.block_height = 1;
    fmt_r8.block_byte_count = 1;

    memset(&fmt_r8g8, 0, sizeof(fmt_r8g8));
    fmt_r8g8.dxgi_format = DXGI_FORMAT_R8G8_UNORM;
    fmt_r8g8.byte_count = 2;
    fmt_r8g8.block_width = 1;
    fmt_r8g8.block_height = 1;
    fmt_r8g8.block_byte_count = 1;

    memset(&fmt_bc1, 0, sizeof(fmt_bc1));
    fmt_bc1.dxgi_format = DXGI_FORMAT_BC1_UNORM;
    fmt_bc1.byte_count = 1;
    fmt_bc1.block_width = 4;
    fmt_bc1.block_height = 4;
    fmt_bc1.block_byte_count = 8;

    memset(&fmt_bc3, 0, sizeof(fmt_bc3));
    fmt_bc3.dxgi_format = DXGI_FORMAT_BC3_UNORM;
    fmt_bc3.byte_count = 1;
    fmt_bc3.block_width = 4;
    fmt_bc3.block_height = 4;
    fmt_bc3.block_byte_count = 16;

    memset(&fmt_rgba32u, 0, sizeof(fmt_rgba32u));
    fmt_rgba32u.dxgi_format = DXGI_FORMAT_R32G32B32A32_UINT;
    fmt_rgba32u.byte_count = 16;
    fmt_rgba32u.block_width = 1;
    fmt_rgba32u.block_height = 1;
    fmt_rgba32u.block_byte_count = 1;

    /* 1. Tight 2D RGBA8 full-footprint copy -> TIGHT fast path. */
    memset(&src_fp, 0, sizeof(src_fp));
    src_fp.Offset = 512;
    src_fp.Footprint.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    src_fp.Footprint.Width = 64;
    src_fp.Footprint.Height = 8;
    src_fp.Footprint.Depth = 1;
    src_fp.Footprint.RowPitch = 256;
    dst_fp = src_fp;
    dst_fp.Offset = 4096;

    CHECK(vkd3d_plan_placed_footprint_copy(&dst_fp, &fmt_rgba8, 8192, 0, 0, 0,
            &src_fp, &fmt_rgba8, 4096, NULL, &plan), "tight 2D copy must succeed");
    CHECK(plan.mode == VKD3D_PLACED_FOOTPRINT_COPY_TIGHT &&
            plan.src_base == 512 && plan.dst_base == 4096 &&
            plan.total_bytes == 2048 && plan.dst_span == 2048,
            "tight 2D copy plan values mismatch");

    /* 2. Strided 2D sub-box copy -> ROWS mode. */
    src_fp.Offset = 0;
    src_fp.Footprint.Width = 17;
    src_fp.Footprint.Height = 9;
    src_fp.Footprint.Depth = 1;
    src_fp.Footprint.RowPitch = 256;
    dst_fp = src_fp;
    dst_fp.Offset = 512;
    box.left = 2; box.top = 3; box.front = 0;
    box.right = 15; box.bottom = 8; box.back = 1;

    CHECK(vkd3d_plan_placed_footprint_copy(&dst_fp, &fmt_rgba8, 4096, 1, 2, 0,
            &src_fp, &fmt_rgba8, 4096, &box, &plan), "strided 2D sub-box copy must succeed");
    CHECK(plan.mode == VKD3D_PLACED_FOOTPRINT_COPY_ROWS &&
            plan.row_bytes == 52 && plan.copy_blocks_y == 5 && plan.copy_depth == 1 &&
            plan.src_base == (3u * 256u + 2u * 4u) &&
            plan.dst_base == (512u + 2u * 256u + 1u * 4u) &&
            plan.src_span == (4u * 256u + 52u) &&
            plan.dst_span == (4u * 256u + 52u),
            "strided 2D sub-box plan values mismatch");

    /* 3. 3D copy with tight rows but partial slice height -> SLICES mode. */
    src_fp.Offset = 0;
    src_fp.Footprint.Width = 64;
    src_fp.Footprint.Height = 4;
    src_fp.Footprint.Depth = 4;
    src_fp.Footprint.RowPitch = 256;
    dst_fp = src_fp;
    dst_fp.Offset = 256;
    box.left = 0; box.top = 1; box.front = 1;
    box.right = 64; box.bottom = 3; box.back = 4;

    CHECK(vkd3d_plan_placed_footprint_copy(&dst_fp, &fmt_rgba8, 8192, 0, 0, 1,
            &src_fp, &fmt_rgba8, 8192, &box, &plan), "3D slice copy must succeed");
    CHECK(plan.mode == VKD3D_PLACED_FOOTPRINT_COPY_SLICES &&
            plan.copy_depth == 3 && plan.slice_bytes == 512 &&
            plan.src_slice_pitch == 1024 && plan.dst_slice_pitch == 1024 &&
            plan.src_base == (1024u + 256u) && plan.dst_base == (256u + 1024u),
            "3D slice copy plan values mismatch");

    /* 4. BC1 compressed non-multiple-of-4 mip edge (6x6 -> 2x2 blocks, 16B/row). */
    src_fp.Offset = 0;
    src_fp.Footprint.Format = DXGI_FORMAT_BC1_UNORM;
    src_fp.Footprint.Width = 6;
    src_fp.Footprint.Height = 6;
    src_fp.Footprint.Depth = 1;
    src_fp.Footprint.RowPitch = 256;
    dst_fp = src_fp;

    CHECK(vkd3d_plan_placed_footprint_copy(&dst_fp, &fmt_bc1, 1024, 0, 0, 0,
            &src_fp, &fmt_bc1, 1024, NULL, &plan), "BC1 6x6 copy must succeed");
    CHECK(plan.mode == VKD3D_PLACED_FOOTPRINT_COPY_ROWS &&
            plan.row_bytes == 16 && plan.copy_blocks_y == 2 && plan.src_span == 272,
            "BC1 6x6 copy plan values mismatch");

    /* 5. Format-casted BC3 (16B/4x4) -> R32G32B32A32_UINT (16B/1x1). */
    src_fp.Offset = 0;
    src_fp.Footprint.Format = DXGI_FORMAT_BC3_UNORM;
    src_fp.Footprint.Width = 8;
    src_fp.Footprint.Height = 8;
    src_fp.Footprint.Depth = 1;
    src_fp.Footprint.RowPitch = 256;
    dst_fp.Offset = 512;
    dst_fp.Footprint.Format = DXGI_FORMAT_R32G32B32A32_UINT;
    dst_fp.Footprint.Width = 4;
    dst_fp.Footprint.Height = 4;
    dst_fp.Footprint.Depth = 1;
    dst_fp.Footprint.RowPitch = 256;

    CHECK(vkd3d_plan_placed_footprint_copy(&dst_fp, &fmt_rgba32u, 2048, 1, 1, 0,
            &src_fp, &fmt_bc3, 1024, NULL, &plan), "BC3 -> RGBA32U format-cast copy must succeed");
    CHECK(plan.row_bytes == 32 && plan.copy_blocks_y == 2 &&
            plan.dst_base == (512u + 256u + 16u),
            "BC3 -> RGBA32U format-cast plan values mismatch");

    /* 6. NV12 staging plane 0 (R8) and plane 1 (R8G8) sub-boxes. */
    src_fp.Offset = 0;
    src_fp.Footprint.Format = DXGI_FORMAT_R8_UNORM;
    src_fp.Footprint.Width = 32;
    src_fp.Footprint.Height = 16;
    src_fp.Footprint.Depth = 1;
    src_fp.Footprint.RowPitch = 256;
    dst_fp = src_fp;
    CHECK(vkd3d_plan_placed_footprint_copy(&dst_fp, &fmt_r8, 4096, 0, 0, 0,
            &src_fp, &fmt_r8, 4096, NULL, &plan) && plan.row_bytes == 32 && plan.copy_blocks_y == 16,
            "NV12 plane 0 R8 footprint copy must succeed");

    src_fp.Footprint.Format = DXGI_FORMAT_R8G8_UNORM;
    src_fp.Footprint.Width = 16;
    src_fp.Footprint.Height = 8;
    dst_fp = src_fp;
    CHECK(vkd3d_plan_placed_footprint_copy(&dst_fp, &fmt_r8g8, 2048, 0, 0, 0,
            &src_fp, &fmt_r8g8, 2048, NULL, &plan) && plan.row_bytes == 32 && plan.copy_blocks_y == 8,
            "NV12 plane 1 R8G8 footprint copy must succeed");

    /* 7. Negative controls: empty box, mismatched block bytes, pitch too small, OOB, overflow. */
    box.left = 4; box.right = 4; box.top = 0; box.bottom = 1; box.front = 0; box.back = 1;
    CHECK(!vkd3d_plan_placed_footprint_copy(&dst_fp, &fmt_r8g8, 2048, 0, 0, 0,
            &src_fp, &fmt_r8g8, 2048, &box, &plan), "empty box must be rejected");
    CHECK(!vkd3d_plan_placed_footprint_copy(&dst_fp, &fmt_bc3, 2048, 0, 0, 0,
            &src_fp, &fmt_bc1, 2048, NULL, &plan), "mismatched block byte size must be rejected");
    src_fp.Footprint.RowPitch = 16;
    CHECK(!vkd3d_plan_placed_footprint_copy(&dst_fp, &fmt_r8g8, 2048, 0, 0, 0,
            &src_fp, &fmt_r8g8, 2048, NULL, &plan), "row pitch smaller than row_bytes must be rejected");
    src_fp.Footprint.RowPitch = 256;
    CHECK(!vkd3d_plan_placed_footprint_copy(&dst_fp, &fmt_r8g8, 512, 0, 0, 0,
            &src_fp, &fmt_r8g8, 2048, NULL, &plan), "destination buffer OOB must be rejected");
    dst_fp.Offset = UINT64_MAX - 16;
    CHECK(!vkd3d_plan_placed_footprint_copy(&dst_fp, &fmt_r8g8, UINT64_MAX, 0, 1, 0,
            &src_fp, &fmt_r8g8, 2048, NULL, &plan), "uint64 offset overflow must be rejected");

    /* 8. Negative 3D slice overlap controls: y_blk + copy_blocks_y > rows_per_slice when copy_depth > 1. */
    src_fp.Offset = 0;
    src_fp.Footprint.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    src_fp.Footprint.Width = 64;
    src_fp.Footprint.Height = 4;
    src_fp.Footprint.Depth = 4;
    src_fp.Footprint.RowPitch = 256;
    dst_fp = src_fp;
    box.left = 0; box.right = 64; box.top = 2; box.bottom = 5; box.front = 0; box.back = 2;
    CHECK(!vkd3d_plan_placed_footprint_copy(&dst_fp, &fmt_rgba8, 16384, 0, 0, 0,
            &src_fp, &fmt_rgba8, 16384, &box, &plan),
            "3D copy with src_y + copy_h > src_rows_per_slice must be rejected");
    box.top = 0; box.bottom = 3;
    CHECK(!vkd3d_plan_placed_footprint_copy(&dst_fp, &fmt_rgba8, 16384, 0, 2, 0,
            &src_fp, &fmt_rgba8, 16384, &box, &plan),
            "3D copy with dst_y + copy_h > dst_rows_per_slice must be rejected");
}

static void test_d24_copy_view_type(void)
{
    struct vkd3d_meta_ops *meta_ops;
    struct vkd3d_format d24_fmt;
    struct vkd3d_copy_image_info info;

    CHECK(vkd3d_meta_get_copy_image_to_buffer_view_type(D3D12_RESOURCE_DIMENSION_TEXTURE1D) == VK_IMAGE_VIEW_TYPE_1D,
            "TEXTURE1D must select VK_IMAGE_VIEW_TYPE_1D");
    CHECK(vkd3d_meta_get_copy_image_to_buffer_view_type(D3D12_RESOURCE_DIMENSION_TEXTURE2D) == VK_IMAGE_VIEW_TYPE_2D,
            "TEXTURE2D must select VK_IMAGE_VIEW_TYPE_2D");

    meta_ops = calloc(1, sizeof(*meta_ops));
    CHECK(meta_ops != NULL, "meta_ops alloc");
    if (!meta_ops)
        return;

    meta_ops->copy_buffer_image_legacy.vk_pipeline_d24_1d_to_buffer = (VkPipeline)(uintptr_t)0xD241;
    meta_ops->copy_buffer_image_legacy.vk_pipeline_d24_to_buffer = (VkPipeline)(uintptr_t)0xD242;
    meta_ops->copy_buffer_image_legacy.vk_pipeline_layout_d24_to_buffer = (VkPipelineLayout)(uintptr_t)0xD240;

    memset(&d24_fmt, 0, sizeof(d24_fmt));
    d24_fmt.dxgi_format = DXGI_FORMAT_D24_UNORM_S8_UINT;
    d24_fmt.vk_aspect_mask = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
    d24_fmt.is_emulated = true;

    CHECK(SUCCEEDED(vkd3d_meta_get_copy_image_to_buffer_pipeline(meta_ops, &d24_fmt,
            VK_IMAGE_VIEW_TYPE_1D, &info, false)) &&
            info.vk_pipeline == (VkPipeline)(uintptr_t)0xD241,
            "1D view type must select 1D emulated D24 readback pipeline");
    CHECK(SUCCEEDED(vkd3d_meta_get_copy_image_to_buffer_pipeline(meta_ops, &d24_fmt,
            VK_IMAGE_VIEW_TYPE_2D, &info, false)) &&
            info.vk_pipeline == (VkPipeline)(uintptr_t)0xD242,
            "2D view type must select 2D emulated D24 readback pipeline");
    CHECK(vkd3d_meta_get_copy_image_to_buffer_pipeline(meta_ops, &d24_fmt,
            VK_IMAGE_VIEW_TYPE_3D, &info, false) == E_INVALIDARG,
            "3D view type must return E_INVALIDARG for D24 readback");

    free(meta_ops);
}

static void test_small_resource_alignment(void)
{
    D3D12_RESOURCE_DESC1 desc;
    struct vkd3d_format fmt_nv12, fmt_p010, fmt_rgba8, fmt_bc7;

    memset(&fmt_nv12, 0, sizeof(fmt_nv12));
    fmt_nv12.dxgi_format = DXGI_FORMAT_NV12;
    fmt_nv12.byte_count = 0;
    fmt_nv12.block_width = 1;
    fmt_nv12.block_height = 1;
    fmt_nv12.block_byte_count = 1;
    fmt_nv12.plane_count = 2;

    memset(&fmt_p010, 0, sizeof(fmt_p010));
    fmt_p010.dxgi_format = DXGI_FORMAT_P010;
    fmt_p010.byte_count = 0;
    fmt_p010.block_width = 1;
    fmt_p010.block_height = 1;
    fmt_p010.block_byte_count = 1;
    fmt_p010.plane_count = 2;

    memset(&fmt_rgba8, 0, sizeof(fmt_rgba8));
    fmt_rgba8.dxgi_format = DXGI_FORMAT_R8G8B8A8_UNORM;
    fmt_rgba8.byte_count = 4;
    fmt_rgba8.block_width = 1;
    fmt_rgba8.block_height = 1;
    fmt_rgba8.block_byte_count = 1;
    fmt_rgba8.plane_count = 1;

    memset(&fmt_bc7, 0, sizeof(fmt_bc7));
    fmt_bc7.dxgi_format = DXGI_FORMAT_BC7_UNORM;
    fmt_bc7.byte_count = 1;
    fmt_bc7.block_width = 4;
    fmt_bc7.block_height = 4;
    fmt_bc7.block_byte_count = 16;
    fmt_bc7.plane_count = 1;

    memset(&desc, 0, sizeof(desc));
    desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    desc.Width = 512;
    desc.Height = 512;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.SampleDesc.Count = 1;

    /* Planar NV12/P010 must return false (both large and small). */
    desc.Format = DXGI_FORMAT_NV12;
    CHECK(!d3d12_resource_supports_small_resource_alignment(&desc, &fmt_nv12),
            "512x512 NV12 must not qualify for 4K small resource alignment");
    desc.Width = 16;
    desc.Height = 16;
    CHECK(!d3d12_resource_supports_small_resource_alignment(&desc, &fmt_nv12),
            "16x16 planar NV12 must not qualify for 4K small resource alignment");
    desc.Format = DXGI_FORMAT_P010;
    CHECK(!d3d12_resource_supports_small_resource_alignment(&desc, &fmt_p010),
            "planar P010 must not qualify for 4K small resource alignment");

    /* Single-plane RGBA8 boundary checks (64 KiB slice cap). */
    desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    desc.Width = 64;
    desc.Height = 64;
    CHECK(d3d12_resource_supports_small_resource_alignment(&desc, &fmt_rgba8),
            "64x64 RGBA8 (16 KiB) must qualify for small resource alignment");
    desc.Width = 128;
    desc.Height = 128;
    CHECK(d3d12_resource_supports_small_resource_alignment(&desc, &fmt_rgba8),
            "128x128 RGBA8 (64 KiB) must qualify for small resource alignment");
    desc.Height = 129;
    CHECK(!d3d12_resource_supports_small_resource_alignment(&desc, &fmt_rgba8),
            "128x129 RGBA8 (>64 KiB) must not qualify for small resource alignment");

    /* BC7 boundary checks. */
    desc.Format = DXGI_FORMAT_BC7_UNORM;
    desc.Width = 256;
    desc.Height = 256;
    CHECK(d3d12_resource_supports_small_resource_alignment(&desc, &fmt_bc7),
            "256x256 BC7 (64 KiB) must qualify for small resource alignment");
    desc.Width = 257;
    CHECK(!d3d12_resource_supports_small_resource_alignment(&desc, &fmt_bc7),
            "257x256 BC7 (>64 KiB) must not qualify for small resource alignment");

    /* RTV, DSV, MSAA, NULL format, and overflow-prone Width must return false. */
    desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    desc.Width = 32;
    desc.Height = 32;
    desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    CHECK(!d3d12_resource_supports_small_resource_alignment(&desc, &fmt_rgba8),
            "RTV must not qualify for small resource alignment");
    desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
    CHECK(!d3d12_resource_supports_small_resource_alignment(&desc, &fmt_rgba8),
            "DSV must not qualify for small resource alignment");
    desc.Flags = D3D12_RESOURCE_FLAG_NONE;
    desc.SampleDesc.Count = 4;
    CHECK(!d3d12_resource_supports_small_resource_alignment(&desc, &fmt_rgba8),
            "MSAA must not qualify for small resource alignment");
    desc.SampleDesc.Count = 1;
    CHECK(!d3d12_resource_supports_small_resource_alignment(&desc, NULL),
            "NULL format must not qualify for small resource alignment");
    desc.Width = UINT64_MAX - 1;
    CHECK(!d3d12_resource_supports_small_resource_alignment(&desc, &fmt_rgba8),
            "overflow-prone Width must not qualify for small resource alignment");
}

static uint32_t f32_to_bits(float v)
{
    uint32_t bits;
    memcpy(&bits, &v, sizeof(bits));
    return bits;
}

static float bits_to_f32(uint32_t bits)
{
    float v;
    memcpy(&v, &bits, sizeof(v));
    return v;
}

static uint32_t emulated_d24_readback(float d)
{
    float clamped = d < 0.0f ? 0.0f : (d > 1.0f ? 1.0f : d);
    return (uint32_t)rintf(16777215.0f * clamped);
}

static void test_emulated_d24_upload_precision(void)
{
    const uint32_t *words = NULL;
    size_t size = 0, word_count, i;
    uint32_t no_contraction_ids[64];
    unsigned int no_contraction_count = 0;
    unsigned int fdiv_count = 0, fadd_count = 0, fadd_nocontract = 0;
    unsigned int fmul_count = 0, fmul_nocontract = 0;
    bool has_c_hi = false, has_c_lo = false;
    float c_hi = bits_to_f32(0x33800000u);
    float c_lo = bits_to_f32(0x27800001u);
    uint32_t bit_mismatches = 0, roundtrip_mismatches = 0, fma_mismatches = 0, range_errors = 0;
    uint32_t u;

    /* 1. Binary SPIR-V inspection of embedded cs_copy_buffer_to_emulated_d24. */
    vkd3d_meta_get_copy_buffer_to_emulated_d24_spirv(&words, &size);
    CHECK(words != NULL && size >= 20 && (size % 4) == 0 && words[0] == SpvMagicNumber,
            "cs_copy_buffer_to_emulated_d24 must be valid SPIR-V");
    word_count = size / 4;

    i = 5;
    while (i < word_count)
    {
        uint32_t w = words[i];
        uint32_t op = w & 0xffffu;
        uint32_t len = w >> 16;

        if (!len || i + len > word_count)
        {
            CHECK(false, "truncated SPIR-V instruction in cs_copy_buffer_to_emulated_d24");
            break;
        }

        if (op == SpvOpDecorate && len >= 3 && words[i + 2] == SpvDecorationNoContraction)
        {
            if (no_contraction_count < ARRAY_SIZE(no_contraction_ids))
                no_contraction_ids[no_contraction_count++] = words[i + 1];
        }
        else if (op == SpvOpConstant && len == 4)
        {
            if (words[i + 3] == 0x33800000u)
                has_c_hi = true;
            else if (words[i + 3] == 0x27800001u)
                has_c_lo = true;
        }
        else if (op == SpvOpFDiv)
        {
            fdiv_count++;
        }
        else if (op == SpvOpFAdd && len >= 3)
        {
            unsigned int j;
            fadd_count++;
            for (j = 0; j < no_contraction_count; j++)
            {
                if (no_contraction_ids[j] == words[i + 2])
                {
                    fadd_nocontract++;
                    break;
                }
            }
        }
        else if (op == SpvOpFMul && len >= 3)
        {
            unsigned int j;
            fmul_count++;
            for (j = 0; j < no_contraction_count; j++)
            {
                if (no_contraction_ids[j] == words[i + 2])
                {
                    fmul_nocontract++;
                    break;
                }
            }
        }

        i += len;
    }

    CHECK(fdiv_count == 0, "cs_copy_buffer_to_emulated_d24 must contain zero OpFDiv (got %u)", fdiv_count);
    CHECK(has_c_hi && has_c_lo, "cs_copy_buffer_to_emulated_d24 must embed 0x33800000 and 0x27800001 constants");
    CHECK(fadd_count >= 1 && fadd_nocontract == fadd_count,
            "cs_copy_buffer_to_emulated_d24 OpFAdd must carry NoContraction (%u/%u)",
            fadd_nocontract, fadd_count);
    CHECK(fmul_count >= 2 && fmul_nocontract == fmul_count,
            "cs_copy_buffer_to_emulated_d24 OpFMul must carry NoContraction (%u/%u)",
            fmul_nocontract, fmul_count);

    /* 2. Exhaustive 24-bit upload -> readback roundtrip and IEEE-754 bit equality. */
    for (u = 0; u <= 0xffffffu; u++)
    {
        float f = (float)u;
        float hi = f * c_hi;
        float lo = f * c_lo;
        float d = hi + lo;
        float d_fma = fmaf(f, c_lo, hi);
        float d_ref = f / 16777215.0f;

        if (f32_to_bits(d) != f32_to_bits(d_ref))
            bit_mismatches++;
        if (d < 0.0f || d > 1.0f)
            range_errors++;
        if (emulated_d24_readback(d) != u)
            roundtrip_mismatches++;
        if (emulated_d24_readback(d_fma) != u)
            fma_mismatches++;
    }

    CHECK(bit_mismatches == 0, "compensated sum must match IEEE-754 float(u)/16777215 bit-for-bit (%u mismatches)",
            bit_mismatches);
    CHECK(range_errors == 0, "compensated sum depth must stay within [0, 1] (%u errors)", range_errors);
    CHECK(roundtrip_mismatches == 0, "non-FMA D24 upload->readback roundtrip must have 0 mismatches (got %u)",
            roundtrip_mismatches);
    CHECK(fma_mismatches == 0, "FMA D24 upload->readback roundtrip must have 0 mismatches (got %u)",
            fma_mismatches);
}

static void test_s5x_double_dtoi_dfma(void)
{
    struct vkd3d_shader_resource_binding binding;
    struct vkd3d_shader_interface_info iface;
    struct vkd3d_shader_compile_arguments args;
    struct vkd3d_shader_code in = { cs_s5x_double_dxil_code, sizeof(cs_s5x_double_dxil_code) };
    struct vkd3d_shader_code out;
    const uint32_t *words;
    size_t word_count, off;
    uint32_t nocontract_ids[64];
    unsigned int nocontract_count = 0, i;
    unsigned int fma_count = 0, fma_nocontract = 0;
    unsigned int ford_eq_count = 0, select_count = 0, nclamp_count = 0;
    unsigned int ftos_count = 0, ftou_count = 0;
    int ret;

    memset(&binding, 0, sizeof(binding));
    binding.type = VKD3D_SHADER_DESCRIPTOR_TYPE_UAV;
    binding.register_space = 0;
    binding.register_index = 0;
    binding.register_count = 1;
    binding.shader_visibility = VKD3D_SHADER_VISIBILITY_ALL;
    binding.flags = VKD3D_SHADER_BINDING_FLAG_BUFFER;
    binding.binding.set = 0;
    binding.binding.binding = 0;

    memset(&iface, 0, sizeof(iface));
    iface.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    iface.bindings = &binding;
    iface.binding_count = 1;

    memset(&args, 0, sizeof(args));
    args.target = VKD3D_SHADER_TARGET_SPIRV_VULKAN_1_0;
    memset(&out, 0, sizeof(out));

    ret = vkd3d_shader_compile_dxbc(&in, &out, NULL, 0, &iface, &args);
    CHECK(ret == VKD3D_OK, "cs_s5x_double: compile failed with %d", ret);
    if (ret != VKD3D_OK)
        return;

    words = out.code;
    word_count = out.size / sizeof(uint32_t);
    off = 5;
    while (off < word_count)
    {
        uint32_t hdr = words[off];
        uint32_t op = hdr & SpvOpCodeMask;
        uint32_t len = hdr >> SpvWordCountShift;
        if (!len || off + len > word_count)
            break;

        if (op == SpvOpDecorate && len >= 3 && words[off + 2] == SpvDecorationNoContraction)
        {
            if (nocontract_count < ARRAY_SIZE(nocontract_ids))
                nocontract_ids[nocontract_count++] = words[off + 1];
        }
        else if (op == SpvOpExtInst && len >= 5)
        {
            uint32_t ext_op = words[off + 4];
            /* GLSLstd450Fma = 50, GLSLstd450NClamp = 81 */
            if (ext_op == 50u)
            {
                fma_count++;
                for (i = 0; i < nocontract_count; i++)
                {
                    if (nocontract_ids[i] == words[off + 2])
                    {
                        fma_nocontract++;
                        break;
                    }
                }
            }
            else if (ext_op == 81u)
            {
                nclamp_count++;
            }
        }
        else if (op == SpvOpFOrdEqual)
            ford_eq_count++;
        else if (op == SpvOpSelect)
            select_count++;
        else if (op == SpvOpConvertFToS)
            ftos_count++;
        else if (op == SpvOpConvertFToU)
            ftou_count++;

        off += len;
    }

    CHECK(fma_count >= 1 && fma_nocontract == fma_count,
            "cs_s5x_double: dfma GLSLstd450Fma must always carry NoContraction (%u/%u)",
            fma_nocontract, fma_count);
    CHECK(ftos_count >= 1 && ftou_count >= 1,
            "cs_s5x_double: expected both ConvertFToS (dtoi) and ConvertFToU (dtou)");
    CHECK(ford_eq_count >= 2 && select_count >= 2 && nclamp_count >= 2,
            "cs_s5x_double: expected OpFOrdEqual + OpSelect NaN->0 before NClamp for dtoi/dtou (eq=%u sel=%u nclamp=%u)",
            ford_eq_count, select_count, nclamp_count);

    maybe_dump_spirv("cs_s5x_double", &out);
    vkd3d_shader_free_shader_code(&out);
}

static void test_s5x_cycle_counter_one(const char *name, const void *bytecode, size_t size)
{
    struct vkd3d_shader_resource_binding binding;
    struct vkd3d_shader_interface_info iface;
    struct vkd3d_shader_compile_arguments args;
    struct vkd3d_shader_code in = { bytecode, size };
    struct vkd3d_shader_code out;
    const uint32_t *words;
    size_t word_count, off;
    uint32_t u32_type_id = 0, uvec2_type_id = 0, subgroup_scope_id = 0;
    bool saw_ext = false, saw_cap = false, saw_read_clock = false;
    bool clock_type_ok = false, clock_scope_ok = false;
    int ret;

    memset(&binding, 0, sizeof(binding));
    binding.type = VKD3D_SHADER_DESCRIPTOR_TYPE_UAV;
    binding.register_space = 0;
    binding.register_index = 0;
    binding.register_count = 1;
    binding.shader_visibility = VKD3D_SHADER_VISIBILITY_ALL;
    binding.flags = VKD3D_SHADER_BINDING_FLAG_BUFFER;
    binding.binding.set = 0;
    binding.binding.binding = 0;

    memset(&iface, 0, sizeof(iface));
    iface.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    iface.bindings = &binding;
    iface.binding_count = 1;

    memset(&args, 0, sizeof(args));
    args.target = VKD3D_SHADER_TARGET_SPIRV_VULKAN_1_0;
    memset(&out, 0, sizeof(out));

    ret = vkd3d_shader_compile_dxbc(&in, &out, NULL, 0, &iface, &args);
    CHECK(ret == VKD3D_OK, "%s: compile failed with %d", name, ret);
    if (ret != VKD3D_OK)
        return;

    words = out.code;
    word_count = out.size / sizeof(uint32_t);
    off = 5;
    while (off < word_count)
    {
        uint32_t hdr = words[off];
        uint32_t op = hdr & SpvOpCodeMask;
        uint32_t len = hdr >> SpvWordCountShift;
        if (!len || off + len > word_count)
            break;

        if (op == SpvOpExtension && len >= 2)
        {
            const char *ext_name = (const char *)&words[off + 1];
            if (!strcmp(ext_name, "SPV_KHR_shader_clock"))
                saw_ext = true;
        }
        else if (op == SpvOpCapability && len == 2 && words[off + 1] == SpvCapabilityShaderClockKHR)
            saw_cap = true;
        else if (op == SpvOpTypeInt && len == 4 && words[off + 2] == 32u && words[off + 3] == 0u)
            u32_type_id = words[off + 1];
        else if (op == SpvOpTypeVector && len == 4 && u32_type_id &&
                words[off + 2] == u32_type_id && words[off + 3] == 2u)
            uvec2_type_id = words[off + 1];
        else if (op == SpvOpConstant && len == 4 && u32_type_id &&
                words[off + 1] == u32_type_id && words[off + 3] == SpvScopeSubgroup)
            subgroup_scope_id = words[off + 2];
        else if (op == SpvOpReadClockKHR && len == 4)
        {
            saw_read_clock = true;
            if (uvec2_type_id && words[off + 1] == uvec2_type_id)
                clock_type_ok = true;
            if (subgroup_scope_id && words[off + 3] == subgroup_scope_id)
                clock_scope_ok = true;
        }

        off += len;
    }

    CHECK(saw_ext, "%s: missing OpExtension SPV_KHR_shader_clock", name);
    CHECK(saw_cap, "%s: missing OpCapability ShaderClockKHR", name);
    CHECK(saw_read_clock && clock_type_ok && clock_scope_ok,
            "%s: expected OpReadClockKHR(ScopeSubgroup) returning uvec2 (saw=%d type_ok=%d scope_ok=%d)",
            name, saw_read_clock, clock_type_ok, clock_scope_ok);

    maybe_dump_spirv(name, &out);
    vkd3d_shader_free_shader_code(&out);
}

static unsigned int g_mock_barrier_calls;
static unsigned int g_mock_copy_vis_calls;
static VkCommandBuffer g_mock_last_cmd;
static VkAccelerationStructureKHR g_mock_last_as;
static VkDeviceAddress g_mock_last_dst;

static void VKAPI_PTR mock_cmd_pipeline_barrier2(VkCommandBuffer cmd, const VkDependencyInfo *dep_info)
{
    (void)cmd;
    (void)dep_info;
    g_mock_barrier_calls++;
}

static void VKAPI_PTR mock_cmd_write_rtas_vis_size(VkCommandBuffer cmd,
        VkAccelerationStructureKHR as, VkDeviceAddress dst)
{
    g_mock_last_cmd = cmd;
    g_mock_last_as = as;
    g_mock_last_dst = dst;
}

static void VKAPI_PTR mock_cmd_copy_rtas_vis(VkCommandBuffer cmd,
        VkAccelerationStructureKHR as, VkDeviceAddress dst)
{
    g_mock_copy_vis_calls++;
    g_mock_last_cmd = cmd;
    g_mock_last_as = as;
    g_mock_last_dst = dst;
}

static void test_rtas_tools_visualization_abi(void)
{
    struct d3d12_device *device;
    struct d3d12_command_list *list;
    const VkCommandBuffer fake_cmd = (VkCommandBuffer)(uintptr_t)0x5151u;
    const VkAccelerationStructureKHR fake_as = (VkAccelerationStructureKHR)(uintptr_t)0x7777u;
    const VkDeviceAddress fake_dst = 0x10002000ull;

    /* 1. Shared C ABI layout check matching hosted RADV ICD. */
    CHECK(BC250_RTAS_TOOLS_VISUALIZATION_ABI_VERSION == 1u, "ABI version must be 1");
    CHECK(sizeof(Bc250RtasToolsVisualizationProcs) == 8u + 2u * sizeof(void *),
            "Bc250RtasToolsVisualizationProcs size must match ABI");
    CHECK(offsetof(Bc250RtasToolsVisualizationProcs, abi_version) == 0, "abi_version offset");
    CHECK(offsetof(Bc250RtasToolsVisualizationProcs, reserved) == 4, "reserved offset");
    CHECK(offsetof(Bc250RtasToolsVisualizationProcs, cmd_write_size) == 8, "cmd_write_size offset");
    CHECK(offsetof(Bc250RtasToolsVisualizationProcs, cmd_copy) == 8u + sizeof(void *), "cmd_copy offset");

    /* 2. VISUALIZATION_DECODE_FOR_TOOLS copy routing check (UAV buffer dst, pre+post barriers). */
    device = calloc(1, sizeof(*device));
    list = calloc(1, sizeof(*list));
    CHECK(device != NULL && list != NULL, "alloc mock device/list for RTAS tools vis test");
    if (device && list)
    {
        device->vk_procs.vkCmdPipelineBarrier2 = mock_cmd_pipeline_barrier2;
        device->rtas_tools_vis_procs.abi_version = BC250_RTAS_TOOLS_VISUALIZATION_ABI_VERSION;
        device->rtas_tools_vis_procs.cmd_write_size = mock_cmd_write_rtas_vis_size;
        device->rtas_tools_vis_procs.cmd_copy = mock_cmd_copy_rtas_vis;
        list->device = device;
        list->vk_queue_flags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
        list->cmd.vk_command_buffer = fake_cmd;

        g_mock_barrier_calls = 0;
        g_mock_copy_vis_calls = 0;
        g_mock_last_cmd = VK_NULL_HANDLE;
        g_mock_last_as = VK_NULL_HANDLE;
        g_mock_last_dst = 0;

        vkd3d_acceleration_structure_copy(list, fake_dst, fake_as,
                D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_VISUALIZATION_DECODE_FOR_TOOLS,
                VKD3D_RTAS_KIND_TLAS);

        CHECK(g_mock_copy_vis_calls == 1, "VISUALIZATION_DECODE_FOR_TOOLS must invoke cmd_copy once");
        CHECK(g_mock_barrier_calls == 2, "VISUALIZATION_DECODE_FOR_TOOLS must emit pre and post barriers");
        CHECK(g_mock_last_cmd == fake_cmd && g_mock_last_as == fake_as && g_mock_last_dst == fake_dst,
                "VISUALIZATION_DECODE_FOR_TOOLS must forward exact cmd/as/dst args");
    }
    free(list);
    free(device);
}

static void inspect_samplepos_spirv(const char *name, const void *bytecode, size_t size,
        VkShaderStageFlagBits stage, bool enable_center_ext, bool spec_constant, uint32_t sample_count_val,
        unsigned int expected_query_samples, unsigned int expected_mask_ffff, unsigned int expected_mask_10000)
{
    struct vkd3d_shader_resource_binding bindings[3];
    struct vkd3d_shader_interface_info iface;
    struct vkd3d_shader_compile_arguments args;
    struct vkd3d_shader_parameter param;
    enum vkd3d_shader_target_extension ext = VKD3D_SHADER_TARGET_EXTENSION_SAMPLE_COUNT_CENTER_PATTERN_BIT;
    struct vkd3d_shader_code in = { bytecode, size };
    struct vkd3d_shader_code out;
    const uint32_t *words;
    size_t word_count, off;
    uint32_t u32_type_id = 0, const_ffff_id = 0, const_10000_id = 0, const_0_id = 0;
    uint32_t center_and_ids[8];
    unsigned int center_and_count = 0;
    unsigned int query_samples_count = 0, mask_ffff_count = 0, mask_10000_count = 0;
    unsigned int center_eq_zero_count = 0, select_count = 0;
    bool saw_spec_id_999 = false;
    int ret;

    memset(bindings, 0, sizeof(bindings));
    bindings[0].type = VKD3D_SHADER_DESCRIPTOR_TYPE_SRV;
    bindings[0].register_space = 0;
    bindings[0].register_index = 0;
    bindings[0].register_count = 1;
    bindings[0].shader_visibility = VKD3D_SHADER_VISIBILITY_ALL;
    bindings[0].flags = VKD3D_SHADER_BINDING_FLAG_IMAGE;
    bindings[0].binding.set = 0;
    bindings[0].binding.binding = 0;

    bindings[1].type = VKD3D_SHADER_DESCRIPTOR_TYPE_CBV;
    bindings[1].register_space = 0;
    bindings[1].register_index = 0;
    bindings[1].register_count = 1;
    bindings[1].shader_visibility = VKD3D_SHADER_VISIBILITY_ALL;
    bindings[1].flags = VKD3D_SHADER_BINDING_FLAG_BUFFER;
    bindings[1].binding.set = 0;
    bindings[1].binding.binding = 1;

    bindings[2].type = VKD3D_SHADER_DESCRIPTOR_TYPE_UAV;
    bindings[2].register_space = 0;
    bindings[2].register_index = 0;
    bindings[2].register_count = 1;
    bindings[2].shader_visibility = VKD3D_SHADER_VISIBILITY_ALL;
    bindings[2].flags = VKD3D_SHADER_BINDING_FLAG_BUFFER;
    bindings[2].binding.set = 0;
    bindings[2].binding.binding = 2;

    memset(&iface, 0, sizeof(iface));
    iface.stage = stage;
    iface.bindings = bindings;
    iface.binding_count = stage == VK_SHADER_STAGE_COMPUTE_BIT ? 3 : 2;

    memset(&param, 0, sizeof(param));
    param.name = VKD3D_SHADER_PARAMETER_NAME_RASTERIZER_SAMPLE_COUNT;
    param.data_type = VKD3D_SHADER_PARAMETER_DATA_TYPE_UINT32;
    if (spec_constant)
    {
        param.type = VKD3D_SHADER_PARAMETER_TYPE_SPECIALIZATION_CONSTANT;
        param.specialization_constant.id = VKD3D_SHADER_RASTERIZER_SAMPLE_COUNT_SPEC_CONSTANT;
    }
    else
    {
        param.type = VKD3D_SHADER_PARAMETER_TYPE_IMMEDIATE_CONSTANT;
        param.immediate_constant.u32 = sample_count_val;
    }

    memset(&args, 0, sizeof(args));
    args.target = VKD3D_SHADER_TARGET_SPIRV_VULKAN_1_0;
    args.parameters = &param;
    args.parameter_count = 1;
    if (enable_center_ext)
    {
        args.target_extensions = &ext;
        args.target_extension_count = 1;
    }

    memset(&out, 0, sizeof(out));
    ret = vkd3d_shader_compile_dxbc(&in, &out, NULL, 0, &iface, &args);
    CHECK(ret == VKD3D_OK, "%s: compile failed with %d", name, ret);
    if (ret != VKD3D_OK)
        return;

    words = out.code;
    word_count = out.size / sizeof(uint32_t);
    off = 5;
    while (off < word_count)
    {
        uint32_t hdr = words[off];
        uint32_t op = hdr & SpvOpCodeMask;
        uint32_t len = hdr >> SpvWordCountShift;
        if (!len || off + len > word_count)
            break;

        if (op == SpvOpDecorate && len == 4 &&
                words[off + 2] == SpvDecorationSpecId &&
                words[off + 3] == VKD3D_SHADER_RASTERIZER_SAMPLE_COUNT_SPEC_CONSTANT)
        {
            saw_spec_id_999 = true;
        }
        else if (op == SpvOpTypeInt && len == 4 && words[off + 2] == 32u && words[off + 3] == 0u)
        {
            u32_type_id = words[off + 1];
        }
        else if (op == SpvOpConstant && len == 4 && u32_type_id && words[off + 1] == u32_type_id)
        {
            if (words[off + 3] == 0xffffu)
                const_ffff_id = words[off + 2];
            else if (words[off + 3] == 0x10000u)
                const_10000_id = words[off + 2];
            else if (words[off + 3] == 0u)
                const_0_id = words[off + 2];
        }
        else if (op == SpvOpImageQuerySamples && len == 4)
        {
            query_samples_count++;
        }
        else if (op == SpvOpBitwiseAnd && len == 5)
        {
            uint32_t op0 = words[off + 3];
            uint32_t op1 = words[off + 4];
            if (const_ffff_id && (op0 == const_ffff_id || op1 == const_ffff_id))
                mask_ffff_count++;
            if (const_10000_id && (op0 == const_10000_id || op1 == const_10000_id))
            {
                mask_10000_count++;
                if (center_and_count < ARRAY_SIZE(center_and_ids))
                    center_and_ids[center_and_count++] = words[off + 2];
            }
        }
        else if (op == SpvOpIEqual && len == 5 && const_0_id)
        {
            unsigned int j;
            uint32_t op0 = words[off + 3];
            uint32_t op1 = words[off + 4];
            for (j = 0; j < center_and_count; j++)
            {
                if ((op0 == center_and_ids[j] && op1 == const_0_id) ||
                        (op1 == center_and_ids[j] && op0 == const_0_id))
                {
                    center_eq_zero_count++;
                    break;
                }
            }
        }
        else if (op == SpvOpSelect)
        {
            select_count++;
        }

        off += len;
    }

    CHECK(query_samples_count >= expected_query_samples,
            "%s: expected >= %u OpImageQuerySamples, got %u",
            name, expected_query_samples, query_samples_count);
    if (enable_center_ext)
    {
        CHECK(mask_ffff_count >= expected_mask_ffff,
                "%s: expected >= %u (& 0xffff) masks, got %u",
                name, expected_mask_ffff, mask_ffff_count);
        CHECK(mask_10000_count >= expected_mask_10000,
                "%s: expected >= %u (& 0x10000) center-bit checks, got %u",
                name, expected_mask_10000, mask_10000_count);
        CHECK(center_eq_zero_count >= expected_mask_10000,
                "%s: expected >= %u OpIEqual(center_bit, 0), got %u",
                name, expected_mask_10000, center_eq_zero_count);
        CHECK(select_count >= expected_mask_10000,
                "%s: expected >= %u OpSelect for LUT index 0 fallback, got %u",
                name, expected_mask_10000, select_count);
        if (spec_constant)
            CHECK(saw_spec_id_999, "%s: expected SpecId %u on rasterizer sample count",
                    name, VKD3D_SHADER_RASTERIZER_SAMPLE_COUNT_SPEC_CONSTANT);
    }
    else
    {
        CHECK(mask_ffff_count == 0 && mask_10000_count == 0,
                "%s: legacy mode (extension OFF) must emit zero 0xffff/0x10000 masks (got %u/%u)",
                name, mask_ffff_count, mask_10000_count);
    }

    maybe_dump_spirv(name, &out);
    vkd3d_shader_free_shader_code(&out);
}

static void test_s5x_samplepos_spirv(void)
{
    /* PS: Texture2DMS.GetDimensions + Texture2DMS.GetSamplePosition +
     *     GetRenderTargetSamplePosition + GetRenderTargetSampleCount */
    inspect_samplepos_spirv("ps_s5x_samplepos_legacy",
            ps_s5x_samplepos_dxil_code, sizeof(ps_s5x_samplepos_dxil_code),
            VK_SHADER_STAGE_FRAGMENT_BIT, false, false, 4u, 2, 0, 0);
    inspect_samplepos_spirv("ps_s5x_samplepos_center_imm",
            ps_s5x_samplepos_dxil_code, sizeof(ps_s5x_samplepos_dxil_code),
            VK_SHADER_STAGE_FRAGMENT_BIT, true, false, 4u | 0x10000u, 2, 4, 2);
    inspect_samplepos_spirv("ps_s5x_samplepos_center_spec",
            ps_s5x_samplepos_dxil_code, sizeof(ps_s5x_samplepos_dxil_code),
            VK_SHADER_STAGE_FRAGMENT_BIT, true, true, 0u, 2, 4, 2);

    /* CS: Texture2DMSArray.GetDimensions + Texture2DMSArray.GetSamplePosition */
    inspect_samplepos_spirv("cs_s5x_samplepos_msarray_legacy",
            cs_s5x_samplepos_msarray_dxil_code, sizeof(cs_s5x_samplepos_msarray_dxil_code),
            VK_SHADER_STAGE_COMPUTE_BIT, false, false, 1u, 2, 0, 0);
    inspect_samplepos_spirv("cs_s5x_samplepos_msarray_center",
            cs_s5x_samplepos_msarray_dxil_code, sizeof(cs_s5x_samplepos_msarray_dxil_code),
            VK_SHADER_STAGE_COMPUTE_BIT, true, false, 1u, 2, 2, 1);
}

static bool pnext_has_center_sample_locations(const VkImageViewCreateInfo *view_desc, VkBool32 *out_flag)
{
    const VkBaseInStructure *node;

    for (node = view_desc->pNext; node; node = node->pNext)
    {
        if (node->sType == VK_STRUCTURE_TYPE_IMAGE_VIEW_CENTER_SAMPLE_LOCATIONS_INFO_MESA)
        {
            const VkImageViewCenterSampleLocationsInfoMESA *info =
                    (const VkImageViewCenterSampleLocationsInfoMESA *)node;
            if (out_flag)
                *out_flag = info->centerSampleLocations;
            return true;
        }
    }
    return false;
}

static void test_center_sample_locations_view_pnext(void)
{
    struct d3d12_device *device;
    struct vkd3d_format *formats;
    struct vkd3d_format *ds_formats;
    struct d3d12_resource resource;
    D3D12_SHADER_RESOURCE_VIEW_DESC srv_desc;
    struct vkd3d_texture_view_desc view_desc;
    struct vkd3d_texture_view_create_info create_info;
    VkBool32 flag = VK_FALSE;
    bool ok;

    device = calloc(1, sizeof(*device));
    formats = calloc(DXGI_FORMAT_B4G4R4A4_UNORM + 1, sizeof(*formats));
    ds_formats = calloc(DXGI_FORMAT_B4G4R4A4_UNORM + 1, sizeof(*ds_formats));
    CHECK(device && formats && ds_formats, "alloc mock device/formats for center sample locations test");
    if (!device || !formats || !ds_formats)
    {
        free(ds_formats);
        free(formats);
        free(device);
        return;
    }

    formats[DXGI_FORMAT_R8G8B8A8_UNORM].dxgi_format = DXGI_FORMAT_R8G8B8A8_UNORM;
    formats[DXGI_FORMAT_R8G8B8A8_UNORM].vk_format = VK_FORMAT_R8G8B8A8_UNORM;
    formats[DXGI_FORMAT_R8G8B8A8_UNORM].byte_count = 4;
    formats[DXGI_FORMAT_R8G8B8A8_UNORM].block_width = 1;
    formats[DXGI_FORMAT_R8G8B8A8_UNORM].block_height = 1;
    formats[DXGI_FORMAT_R8G8B8A8_UNORM].block_byte_count = 1;
    formats[DXGI_FORMAT_R8G8B8A8_UNORM].plane_count = 1;
    formats[DXGI_FORMAT_R8G8B8A8_UNORM].vk_aspect_mask = VK_IMAGE_ASPECT_COLOR_BIT;

    device->formats = formats;
    device->depth_stencil_formats = ds_formats;
    device->device_info.vulkan_1_2_properties.driverID = VK_DRIVER_ID_MESA_RADV;

    memset(&resource, 0, sizeof(resource));
    resource.device = device;
    resource.format = &formats[DXGI_FORMAT_R8G8B8A8_UNORM];
    resource.res.vk_image = (VkImage)(uintptr_t)0x9001u;
    resource.desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    resource.desc.Width = 64;
    resource.desc.Height = 64;
    resource.desc.DepthOrArraySize = 2;
    resource.desc.MipLevels = 1;
    resource.desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;

    /* 1. SampleCount=4 + D3D12_CENTER_MULTISAMPLE_PATTERN + TEXTURE2DMS on RADV -> attach 0x4D455303. */
    resource.desc.SampleDesc.Count = 4;
    resource.desc.SampleDesc.Quality = D3D12_CENTER_MULTISAMPLE_PATTERN;
    memset(&srv_desc, 0, sizeof(srv_desc));
    srv_desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    srv_desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DMS;
    srv_desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    ok = vkd3d_setup_texture_srv_view(device, &resource, &srv_desc, &view_desc);
    CHECK(ok && view_desc.center_sample_locations,
            "4x CENTER TEXTURE2DMS SRV must set center_sample_locations");
    ok = vkd3d_setup_texture_view(device, &view_desc, &create_info);
    flag = VK_FALSE;
    CHECK(ok && pnext_has_center_sample_locations(&create_info.view_desc, &flag) && flag == VK_TRUE,
            "4x CENTER TEXTURE2DMS on RADV must attach 0x4D455303 with VK_TRUE");

    /* 2. SampleCount=2 + D3D12_CENTER_MULTISAMPLE_PATTERN + TEXTURE2DMSARRAY on RADV -> attach 0x4D455303. */
    resource.desc.SampleDesc.Count = 2;
    srv_desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY;
    srv_desc.Texture2DMSArray.FirstArraySlice = 0;
    srv_desc.Texture2DMSArray.ArraySize = 2;
    ok = vkd3d_setup_texture_srv_view(device, &resource, &srv_desc, &view_desc);
    CHECK(ok && view_desc.center_sample_locations,
            "2x CENTER TEXTURE2DMSARRAY SRV must set center_sample_locations");
    ok = vkd3d_setup_texture_view(device, &view_desc, &create_info);
    flag = VK_FALSE;
    CHECK(ok && pnext_has_center_sample_locations(&create_info.view_desc, &flag) && flag == VK_TRUE,
            "2x CENTER TEXTURE2DMSARRAY on RADV must attach 0x4D455303 with VK_TRUE");

    /* 3. SampleCount=8 + D3D12_CENTER_MULTISAMPLE_PATTERN + NULL SRV desc on RADV -> attach 0x4D455303. */
    resource.desc.SampleDesc.Count = 8;
    ok = vkd3d_setup_texture_srv_view(device, &resource, NULL, &view_desc);
    CHECK(ok && view_desc.center_sample_locations,
            "8x CENTER default (NULL desc) SRV must set center_sample_locations");
    ok = vkd3d_setup_texture_view(device, &view_desc, &create_info);
    flag = VK_FALSE;
    CHECK(ok && pnext_has_center_sample_locations(&create_info.view_desc, &flag) && flag == VK_TRUE,
            "8x CENTER default SRV on RADV must attach 0x4D455303 with VK_TRUE");

    /* 4. Quality=0 must NOT attach. */
    resource.desc.SampleDesc.Count = 4;
    resource.desc.SampleDesc.Quality = 0;
    srv_desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DMS;
    ok = vkd3d_setup_texture_srv_view(device, &resource, &srv_desc, &view_desc);
    CHECK(ok && !view_desc.center_sample_locations, "Quality=0 must not set center_sample_locations");
    ok = vkd3d_setup_texture_view(device, &view_desc, &create_info);
    CHECK(ok && !pnext_has_center_sample_locations(&create_info.view_desc, NULL),
            "Quality=0 must not attach 0x4D455303");

    /* 5. D3D12_STANDARD_MULTISAMPLE_PATTERN must NOT attach. */
    resource.desc.SampleDesc.Quality = D3D12_STANDARD_MULTISAMPLE_PATTERN;
    ok = vkd3d_setup_texture_srv_view(device, &resource, &srv_desc, &view_desc);
    CHECK(ok && !view_desc.center_sample_locations, "STANDARD pattern must not set center_sample_locations");
    ok = vkd3d_setup_texture_view(device, &view_desc, &create_info);
    CHECK(ok && !pnext_has_center_sample_locations(&create_info.view_desc, NULL),
            "STANDARD pattern must not attach 0x4D455303");

    /* 6. SampleCount=1 with CENTER quality must NOT attach. */
    resource.desc.SampleDesc.Count = 1;
    resource.desc.SampleDesc.Quality = D3D12_CENTER_MULTISAMPLE_PATTERN;
    ok = vkd3d_setup_texture_srv_view(device, &resource, NULL, &view_desc);
    CHECK(ok && !view_desc.center_sample_locations, "SampleCount=1 must not set center_sample_locations");
    ok = vkd3d_setup_texture_view(device, &view_desc, &create_info);
    CHECK(ok && !pnext_has_center_sample_locations(&create_info.view_desc, NULL),
            "SampleCount=1 must not attach 0x4D455303");

    /* 7. Non-sampled usage (RTV) on RADV must NOT attach even if center_sample_locations is set. */
    resource.desc.SampleDesc.Count = 4;
    resource.desc.SampleDesc.Quality = D3D12_CENTER_MULTISAMPLE_PATTERN;
    ok = vkd3d_setup_texture_srv_view(device, &resource, &srv_desc, &view_desc);
    CHECK(ok && view_desc.center_sample_locations, "setup for non-sampled usage check");
    view_desc.image_usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    ok = vkd3d_setup_texture_view(device, &view_desc, &create_info);
    CHECK(ok && !pnext_has_center_sample_locations(&create_info.view_desc, NULL),
            "non-sampled view must not attach 0x4D455303");

    /* 8. Non-RADV driver must NOT attach 0x4D455303. */
    view_desc.image_usage = VK_IMAGE_USAGE_SAMPLED_BIT;
    device->device_info.vulkan_1_2_properties.driverID = VK_DRIVER_ID_NVIDIA_PROPRIETARY;
    ok = vkd3d_setup_texture_view(device, &view_desc, &create_info);
    CHECK(ok && !pnext_has_center_sample_locations(&create_info.view_desc, NULL),
            "non-RADV driver must not attach 0x4D455303");

    free(ds_formats);
    free(formats);
    free(device);
}

static void inspect_vs_pos_mirror_spirv(const char *name, const struct vkd3d_shader_code *spirv,
        bool expect_loc0_mirror)
{
    const uint32_t *words = spirv->code;
    size_t word_count = spirv->size / sizeof(uint32_t);
    size_t off = 5;
    uint32_t pos_builtin_var = 0;
    uint32_t loc0_out_var = 0;
    uint32_t loc1_out_var = 0;
    uint32_t out_vars[16];
    unsigned int out_var_count = 0;
    uint32_t loc_vars[16];
    uint32_t loc_vals[16];
    unsigned int loc_count = 0;
    uint32_t pos_chains[16], loc0_chains[16];
    unsigned int pos_chain_count = 0, loc0_chain_count = 0;
    unsigned int pos_stores = 0, loc0_stores = 0;
    unsigned int i;

    while (off < word_count)
    {
        uint32_t hdr = words[off];
        uint32_t op = hdr & SpvOpCodeMask;
        uint32_t len = hdr >> SpvWordCountShift;
        if (!len || off + len > word_count)
            break;

        if (op == SpvOpDecorate && len == 4)
        {
            uint32_t target = words[off + 1];
            uint32_t dec = words[off + 2];
            uint32_t val = words[off + 3];
            if (dec == SpvDecorationBuiltIn && val == SpvBuiltInPosition)
                pos_builtin_var = target;
            else if (dec == SpvDecorationLocation && loc_count < ARRAY_SIZE(loc_vars))
            {
                loc_vars[loc_count] = target;
                loc_vals[loc_count] = val;
                loc_count++;
            }
        }
        else if (op == SpvOpVariable && len >= 4 && words[off + 3] == SpvStorageClassOutput)
        {
            if (out_var_count < ARRAY_SIZE(out_vars))
                out_vars[out_var_count++] = words[off + 2];
        }
        else if (op == SpvOpAccessChain && len >= 4)
        {
            uint32_t res = words[off + 2];
            uint32_t base = words[off + 3];
            if (pos_builtin_var && base == pos_builtin_var && pos_chain_count < ARRAY_SIZE(pos_chains))
                pos_chains[pos_chain_count++] = res;
            if (!loc0_out_var)
            {
                for (i = 0; i < loc_count; i++)
                {
                    unsigned int k;
                    for (k = 0; k < out_var_count; k++)
                    {
                        if (loc_vars[i] == out_vars[k])
                        {
                            if (loc_vals[i] == 0u)
                                loc0_out_var = out_vars[k];
                            else if (loc_vals[i] == 1u)
                                loc1_out_var = out_vars[k];
                        }
                    }
                }
            }
            if (loc0_out_var && base == loc0_out_var && loc0_chain_count < ARRAY_SIZE(loc0_chains))
                loc0_chains[loc0_chain_count++] = res;
        }
        else if (op == SpvOpStore && len >= 3)
        {
            uint32_t ptr = words[off + 1];
            for (i = 0; i < pos_chain_count; i++)
                if (pos_chains[i] == ptr)
                    pos_stores++;
            for (i = 0; i < loc0_chain_count; i++)
                if (loc0_chains[i] == ptr)
                    loc0_stores++;
        }

        off += len;
    }

    if (!loc0_out_var || !loc1_out_var)
    {
        for (i = 0; i < loc_count; i++)
        {
            unsigned int k;
            for (k = 0; k < out_var_count; k++)
            {
                if (loc_vars[i] == out_vars[k])
                {
                    if (loc_vals[i] == 0u)
                        loc0_out_var = out_vars[k];
                    else if (loc_vals[i] == 1u)
                        loc1_out_var = out_vars[k];
                }
            }
        }
    }

    CHECK(pos_builtin_var != 0 && pos_stores == 4,
            "%s: expected BuiltInPosition output with 4 component stores (var=%u stores=%u)",
            name, pos_builtin_var, pos_stores);
    CHECK(loc1_out_var != 0, "%s: expected TEXCOORD0 output at Location 1", name);

    if (expect_loc0_mirror)
    {
        CHECK(loc0_out_var != 0 && loc0_out_var != pos_builtin_var && loc0_stores == 4,
                "%s: expected mirrored Location 0 output with 4 component stores (var=%u stores=%u)",
                name, loc0_out_var, loc0_stores);
    }
    else
    {
        CHECK(loc0_out_var == 0 && loc0_stores == 0,
                "%s: non-mirrored VS must NOT emit Location 0 output (var=%u stores=%u)",
                name, loc0_out_var, loc0_stores);
    }
}

static void test_s5x_position_location_mirror(void)
{
    struct vkd3d_shader_code vs_in = { vs_s5x_pos_mirror_dxil_code, sizeof(vs_s5x_pos_mirror_dxil_code) };
    struct vkd3d_shader_code gs_in = { gs_s5x_maskswizzle_dxil_code, sizeof(gs_s5x_maskswizzle_dxil_code) };
    struct vkd3d_shader_signature vs_out_sig, gs_in_sig;
    struct vkd3d_shader_signature_element uncovered_el, sv_pos_el, ds_in_els[2];
    struct vkd3d_shader_signature uncovered_sig, sv_pos_sig, ds_in_sig;
    struct vkd3d_shader_interface_info iface;
    struct vkd3d_shader_compile_arguments args;
    struct vkd3d_shader_code vs_spv_nomirror, vs_spv_mirror, gs_spv;
    vkd3d_shader_hash_t hash_nomirror, hash_mirror;
    int ret;

    memset(&vs_out_sig, 0, sizeof(vs_out_sig));
    memset(&gs_in_sig, 0, sizeof(gs_in_sig));
    CHECK(vkd3d_shader_parse_output_signature(&vs_in, &vs_out_sig) == VKD3D_OK,
            "parse VS output signature for BD-493");
    CHECK(vkd3d_shader_parse_input_signature(&gs_in, &gs_in_sig) == VKD3D_OK,
            "parse GS input signature for BD-493");

    /* 1. VS(SV_Position reg 0) -> GS(RAW0 uint reg 0): valid + requires position location mirror. */
    CHECK(vkd3d_validate_shader_io_signatures(VK_SHADER_STAGE_VERTEX_BIT, &vs_out_sig,
            VK_SHADER_STAGE_GEOMETRY_BIT, &gs_in_sig),
            "BD-493: VS SV_Position -> GS non-sysval reg 0 must validate");
    CHECK(vkd3d_shader_stage_needs_position_location_mirror(VK_SHADER_STAGE_VERTEX_BIT, &vs_out_sig,
            VK_SHADER_STAGE_GEOMETRY_BIT, &gs_in_sig),
            "BD-493: VS SV_Position -> GS non-sysval reg 0 must request position location mirror");

    /* 2. VS -> HS and HS -> DS non-sysval reg 0 also validate and request mirror. */
    CHECK(vkd3d_validate_shader_io_signatures(VK_SHADER_STAGE_VERTEX_BIT, &vs_out_sig,
            VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT, &gs_in_sig),
            "BD-493: VS SV_Position -> HS non-sysval reg 0 must validate");
    CHECK(vkd3d_shader_stage_needs_position_location_mirror(VK_SHADER_STAGE_VERTEX_BIT, &vs_out_sig,
            VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT, &gs_in_sig),
            "BD-493: VS SV_Position -> HS non-sysval reg 0 must request mirror");
    /* DS must consume all HS outputs (missing reg 1 must fail, consuming both reg 0+1 must pass). */
    CHECK(!vkd3d_validate_shader_io_signatures(VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT, &vs_out_sig,
            VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT, &gs_in_sig),
            "BD-493: HS -> DS missing TEXCOORD0 reg 1 must fail DS-consumes-all-HS check");
    memset(ds_in_els, 0, sizeof(ds_in_els));
    ds_in_els[0] = gs_in_sig.elements[0];
    ds_in_els[1].semantic_name = "TEXCOORD";
    ds_in_els[1].semantic_index = 0;
    ds_in_els[1].sysval_semantic = VKD3D_SV_NONE;
    ds_in_els[1].component_type = VKD3D_TYPE_FLOAT;
    ds_in_els[1].register_index = 1;
    ds_in_els[1].mask = 0xf;
    ds_in_sig.elements = ds_in_els;
    ds_in_sig.element_count = 2;
    CHECK(vkd3d_validate_shader_io_signatures(VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT, &vs_out_sig,
            VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT, &ds_in_sig),
            "BD-493: HS SV_Position -> DS non-sysval reg 0 (consuming all HS outputs) must validate");
    CHECK(vkd3d_shader_stage_needs_position_location_mirror(VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT, &vs_out_sig,
            VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT, &ds_in_sig),
            "BD-493: HS SV_Position -> DS non-sysval reg 0 must request mirror");

    /* 3. Fragment stage MUST stay strict (SV_Position is FragCoord, not a Location 0 varying). */
    CHECK(!vkd3d_validate_shader_io_signatures(VK_SHADER_STAGE_VERTEX_BIT, &vs_out_sig,
            VK_SHADER_STAGE_FRAGMENT_BIT, &gs_in_sig),
            "BD-493: VS SV_Position -> PS non-sysval reg 0 must remain rejected");
    CHECK(!vkd3d_shader_stage_needs_position_location_mirror(VK_SHADER_STAGE_VERTEX_BIT, &vs_out_sig,
            VK_SHADER_STAGE_FRAGMENT_BIT, &gs_in_sig),
            "BD-493: PS must never request position location mirror");

    /* 4. Uncovered register (reg 2) must still fail validation. */
    memset(&uncovered_el, 0, sizeof(uncovered_el));
    uncovered_el.semantic_name = "RAW";
    uncovered_el.semantic_index = 2;
    uncovered_el.sysval_semantic = VKD3D_SV_NONE;
    uncovered_el.component_type = VKD3D_TYPE_UINT;
    uncovered_el.register_index = 2;
    uncovered_el.mask = 0xf;
    uncovered_sig.elements = &uncovered_el;
    uncovered_sig.element_count = 1;
    CHECK(!vkd3d_validate_shader_io_signatures(VK_SHADER_STAGE_VERTEX_BIT, &vs_out_sig,
            VK_SHADER_STAGE_GEOMETRY_BIT, &uncovered_sig),
            "BD-493: uncovered reg 2 must still fail validation");

    /* 5. Normal VS(SV_Position) -> GS(SV_Position) must validate and NOT request mirror. */
    memset(&sv_pos_el, 0, sizeof(sv_pos_el));
    sv_pos_el.semantic_name = "SV_Position";
    sv_pos_el.semantic_index = 0;
    sv_pos_el.sysval_semantic = VKD3D_SV_POSITION;
    sv_pos_el.component_type = VKD3D_TYPE_FLOAT;
    sv_pos_el.register_index = 0;
    sv_pos_el.mask = 0xf;
    sv_pos_sig.elements = &sv_pos_el;
    sv_pos_sig.element_count = 1;
    CHECK(vkd3d_validate_shader_io_signatures(VK_SHADER_STAGE_VERTEX_BIT, &vs_out_sig,
            VK_SHADER_STAGE_GEOMETRY_BIT, &sv_pos_sig),
            "BD-493: VS SV_Position -> GS SV_Position must validate");
    CHECK(!vkd3d_shader_stage_needs_position_location_mirror(VK_SHADER_STAGE_VERTEX_BIT, &vs_out_sig,
            VK_SHADER_STAGE_GEOMETRY_BIT, &sv_pos_sig),
            "BD-493: VS SV_Position -> GS SV_Position must not request mirror");

    vkd3d_shader_free_shader_signature(&vs_out_sig);
    vkd3d_shader_free_shader_signature(&gs_in_sig);

    /* 6. Compile VS with mirror=false vs mirror=true: verify SPIR-V structure and distinct cache hashes. */
    memset(&iface, 0, sizeof(iface));
    iface.stage = VK_SHADER_STAGE_VERTEX_BIT;
    memset(&args, 0, sizeof(args));
    args.target = VKD3D_SHADER_TARGET_SPIRV_VULKAN_1_0;
    memset(&vs_spv_nomirror, 0, sizeof(vs_spv_nomirror));
    memset(&vs_spv_mirror, 0, sizeof(vs_spv_mirror));

    args.mirror_position_output_location = false;
    ret = vkd3d_shader_compile_dxbc(&vs_in, &vs_spv_nomirror, NULL, 0, &iface, &args);
    CHECK(ret == VKD3D_OK, "vs_s5x_pos_nomirror: compile failed with %d", ret);
    if (ret == VKD3D_OK)
    {
        inspect_vs_pos_mirror_spirv("vs_s5x_pos_nomirror", &vs_spv_nomirror, false);
        maybe_dump_spirv("vs_s5x_pos_nomirror", &vs_spv_nomirror);
    }

    args.mirror_position_output_location = true;
    ret = vkd3d_shader_compile_dxbc(&vs_in, &vs_spv_mirror, NULL, 0, &iface, &args);
    CHECK(ret == VKD3D_OK, "vs_s5x_pos_mirror: compile failed with %d", ret);
    if (ret == VKD3D_OK)
    {
        inspect_vs_pos_mirror_spirv("vs_s5x_pos_mirror", &vs_spv_mirror, true);
        maybe_dump_spirv("vs_s5x_pos_mirror", &vs_spv_mirror);
    }

    if (vs_spv_nomirror.code && vs_spv_mirror.code)
    {
        hash_nomirror = vkd3d_shader_hash(&vs_spv_nomirror);
        hash_mirror = vkd3d_shader_hash(&vs_spv_mirror);
        CHECK(hash_nomirror != hash_mirror,
                "BD-493: mirrored VS SPIR-V must produce a distinct cache hash from non-mirrored VS");
    }

    vkd3d_shader_free_shader_code(&vs_spv_nomirror);
    vkd3d_shader_free_shader_code(&vs_spv_mirror);

    /* 7. Compile GS fixture for spirv-val completeness. */
    memset(&iface, 0, sizeof(iface));
    iface.stage = VK_SHADER_STAGE_GEOMETRY_BIT;
    memset(&args, 0, sizeof(args));
    args.target = VKD3D_SHADER_TARGET_SPIRV_VULKAN_1_0;
    memset(&gs_spv, 0, sizeof(gs_spv));
    ret = vkd3d_shader_compile_dxbc(&gs_in, &gs_spv, NULL, 0, &iface, &args);
    CHECK(ret == VKD3D_OK, "gs_s5x_maskswizzle: compile failed with %d", ret);
    if (ret == VKD3D_OK)
    {
        maybe_dump_spirv("gs_s5x_maskswizzle", &gs_spv);
        vkd3d_shader_free_shader_code(&gs_spv);
    }
}

static void test_combined_ds_aspect_and_planes(void)
{
    static const struct
    {
        const char *name;
        DXGI_FORMAT dxgi_format;
        VkFormat vk_format;
        VkImageAspectFlags view_aspect_mask;
        unsigned int plane_count;
    } combined_ds_cases[] = {
        { "R24G8_TYPELESS",           DXGI_FORMAT_R24G8_TYPELESS,           VK_FORMAT_D24_UNORM_S8_UINT,  VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, 2 },
        { "D24_UNORM_S8_UINT",        DXGI_FORMAT_D24_UNORM_S8_UINT,        VK_FORMAT_D24_UNORM_S8_UINT,  VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, 2 },
        { "R24_UNORM_X8_TYPELESS",    DXGI_FORMAT_R24_UNORM_X8_TYPELESS,    VK_FORMAT_D24_UNORM_S8_UINT,  VK_IMAGE_ASPECT_DEPTH_BIT,                               2 },
        { "X24_TYPELESS_G8_UINT",     DXGI_FORMAT_X24_TYPELESS_G8_UINT,     VK_FORMAT_D24_UNORM_S8_UINT,  VK_IMAGE_ASPECT_STENCIL_BIT,                             2 },
        { "R32G8X24_TYPELESS",        DXGI_FORMAT_R32G8X24_TYPELESS,        VK_FORMAT_D32_SFLOAT_S8_UINT, VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, 2 },
        { "D32_FLOAT_S8X24_UINT",     DXGI_FORMAT_D32_FLOAT_S8X24_UINT,     VK_FORMAT_D32_SFLOAT_S8_UINT, VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, 2 },
        { "R32_FLOAT_X8X24_TYPELESS", DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS, VK_FORMAT_D32_SFLOAT_S8_UINT, VK_IMAGE_ASPECT_DEPTH_BIT,                               2 },
        { "X32_TYPELESS_G8X24_UINT",  DXGI_FORMAT_X32_TYPELESS_G8X24_UINT,  VK_FORMAT_D32_SFLOAT_S8_UINT, VK_IMAGE_ASPECT_STENCIL_BIT,                             2 },
    };
    struct d3d12_device *device;
    struct vkd3d_format *formats;
    struct vkd3d_format *ds_formats;
    struct vkd3d_format fmt_d32, fmt_d16, fmt_nv12, fmt_rgba8;
    struct d3d12_resource resource;
    D3D12_SHADER_RESOURCE_VIEW_DESC srv_desc;
    struct vkd3d_texture_view_desc view_desc;
    struct vkd3d_texture_view_create_info create_info;
    VkImageSubresource sub;
    unsigned int i, mip, layer;

    device = calloc(1, sizeof(*device));
    formats = calloc(DXGI_FORMAT_B4G4R4A4_UNORM + 1, sizeof(*formats));
    ds_formats = calloc(DXGI_FORMAT_B4G4R4A4_UNORM + 1, sizeof(*ds_formats));
    CHECK(device && formats && ds_formats, "alloc mock device/formats for BD-477 test");
    if (!device || !formats || !ds_formats)
    {
        free(ds_formats);
        free(formats);
        free(device);
        return;
    }

    device->formats = formats;
    device->depth_stencil_formats = ds_formats;

    /* 1. All 8 combined depth-stencil formats: plane 0 -> DEPTH, plane 1 -> STENCIL, all_aspects -> DEPTH|STENCIL. */
    for (i = 0; i < ARRAY_SIZE(combined_ds_cases); i++)
    {
        struct vkd3d_format *f = &ds_formats[combined_ds_cases[i].dxgi_format];
        unsigned int mips = 4, layers = 2;

        memset(f, 0, sizeof(*f));
        f->dxgi_format = combined_ds_cases[i].dxgi_format;
        f->vk_format = combined_ds_cases[i].vk_format;
        f->vk_aspect_mask = combined_ds_cases[i].view_aspect_mask;
        f->plane_count = combined_ds_cases[i].plane_count;
        f->block_width = 1;
        f->block_height = 1;
        f->block_byte_count = 1;
        f->byte_count = 4;

        CHECK(vkd3d_format_get_vk_image_aspect_mask(f) ==
                (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT),
                "BD-477 %s: full VkImage aspect mask must be DEPTH|STENCIL", combined_ds_cases[i].name);
        CHECK(vk_image_aspect_flags_from_d3d12(f, 0) == VK_IMAGE_ASPECT_DEPTH_BIT,
                "BD-477 %s: plane 0 must map to DEPTH_BIT", combined_ds_cases[i].name);
        CHECK(vk_image_aspect_flags_from_d3d12(f, 1) == VK_IMAGE_ASPECT_STENCIL_BIT,
                "BD-477 %s: plane 1 must map to STENCIL_BIT", combined_ds_cases[i].name);

        sub = vk_image_subresource_from_d3d12(f, 0, mips, layers, true);
        CHECK(sub.aspectMask == (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT),
                "BD-477 %s: all_aspects=true must return DEPTH|STENCIL", combined_ds_cases[i].name);

        for (layer = 0; layer < layers; layer++)
        {
            for (mip = 0; mip < mips; mip++)
            {
                uint32_t sr_depth = mip + layer * mips;
                uint32_t sr_stencil = sr_depth + mips * layers;

                sub = vk_image_subresource_from_d3d12(f, sr_depth, mips, layers, false);
                CHECK(sub.aspectMask == VK_IMAGE_ASPECT_DEPTH_BIT &&
                        sub.mipLevel == mip && sub.arrayLayer == layer,
                        "BD-477 %s: subresource %u must be DEPTH mip %u layer %u",
                        combined_ds_cases[i].name, sr_depth, mip, layer);

                sub = vk_image_subresource_from_d3d12(f, sr_stencil, mips, layers, false);
                CHECK(sub.aspectMask == VK_IMAGE_ASPECT_STENCIL_BIT &&
                        sub.mipLevel == mip && sub.arrayLayer == layer,
                        "BD-477 %s: subresource %u must be STENCIL mip %u layer %u",
                        combined_ds_cases[i].name, sr_stencil, mip, layer);
            }
        }

        /* Subresource count parity: d3d12_resource_get_sub_resource_count == d3d12_resource_desc_get_sub_resource_count. */
        memset(&resource, 0, sizeof(resource));
        resource.device = device;
        resource.format = f;
        resource.res.vk_image = (VkImage)(uintptr_t)(0xB4770u + i);
        resource.desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        resource.desc.Width = 64;
        resource.desc.Height = 64;
        resource.desc.DepthOrArraySize = (UINT16)layers;
        resource.desc.MipLevels = (UINT16)mips;
        resource.desc.SampleDesc.Count = 1;
        resource.desc.Format = f->dxgi_format;

        CHECK(d3d12_resource_get_sub_resource_count(&resource) == mips * layers * 2u,
                "BD-477 %s: resource subresource count must be %u (got %u)",
                combined_ds_cases[i].name, mips * layers * 2u,
                d3d12_resource_get_sub_resource_count(&resource));
        CHECK(d3d12_resource_get_sub_resource_count(&resource) ==
                d3d12_resource_desc_get_sub_resource_count(device, &resource.desc),
                "BD-477 %s: resource vs desc subresource count must match",
                combined_ds_cases[i].name);
    }

    /* 2. Single-aspect SRV defaults must remain untouched for R24_UNORM_X8, R32_FLOAT_X8X24, X24_G8, X32_G8X24. */
    {
        static const struct
        {
            const char *name;
            DXGI_FORMAT fmt;
            VkImageAspectFlags expected_aspect;
            UINT plane_slice;
        } srv_cases[] = {
            { "R24_UNORM_X8_TYPELESS",    DXGI_FORMAT_R24_UNORM_X8_TYPELESS,    VK_IMAGE_ASPECT_DEPTH_BIT,   0 },
            { "R32_FLOAT_X8X24_TYPELESS", DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS, VK_IMAGE_ASPECT_DEPTH_BIT,   0 },
            { "X24_TYPELESS_G8_UINT",     DXGI_FORMAT_X24_TYPELESS_G8_UINT,     VK_IMAGE_ASPECT_STENCIL_BIT, 1 },
            { "X32_TYPELESS_G8X24_UINT",  DXGI_FORMAT_X32_TYPELESS_G8X24_UINT,  VK_IMAGE_ASPECT_STENCIL_BIT, 1 },
        };

        for (i = 0; i < ARRAY_SIZE(srv_cases); i++)
        {
            memset(&resource, 0, sizeof(resource));
            resource.device = device;
            resource.format = &ds_formats[srv_cases[i].fmt];
            resource.res.vk_image = (VkImage)(uintptr_t)(0xB4780u + i);
            resource.desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
            resource.desc.Width = 64;
            resource.desc.Height = 64;
            resource.desc.DepthOrArraySize = 1;
            resource.desc.MipLevels = 4;
            resource.desc.SampleDesc.Count = 1;
            resource.desc.Format = srv_cases[i].fmt;

            /* Default NULL SRV desc keeps single aspect from format->vk_aspect_mask. */
            CHECK(vkd3d_setup_texture_srv_view(device, &resource, NULL, &view_desc) &&
                    view_desc.aspect_mask == srv_cases[i].expected_aspect &&
                    vkd3d_setup_texture_view(device, &view_desc, &create_info) &&
                    create_info.view_desc.subresourceRange.aspectMask == srv_cases[i].expected_aspect,
                    "BD-477 %s: default SRV must keep single aspect %#x",
                    srv_cases[i].name, srv_cases[i].expected_aspect);

            /* Explicit TEXTURE2D SRV with PlaneSlice selects exact single aspect. */
            memset(&srv_desc, 0, sizeof(srv_desc));
            srv_desc.Format = srv_cases[i].fmt;
            srv_desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
            srv_desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            srv_desc.Texture2D.MipLevels = 4;
            srv_desc.Texture2D.PlaneSlice = srv_cases[i].plane_slice;
            CHECK(vkd3d_setup_texture_srv_view(device, &resource, &srv_desc, &view_desc) &&
                    view_desc.aspect_mask == srv_cases[i].expected_aspect &&
                    vkd3d_setup_texture_view(device, &view_desc, &create_info) &&
                    create_info.view_desc.subresourceRange.aspectMask == srv_cases[i].expected_aspect,
                    "BD-477 %s: explicit TEXTURE2D SRV (PlaneSlice=%u) must use aspect %#x",
                    srv_cases[i].name, srv_cases[i].plane_slice, srv_cases[i].expected_aspect);
        }
    }

    /* 3. Control formats: D32_FLOAT, D16_UNORM, NV12, R8G8B8A8_UNORM remain exact. */
    memset(&fmt_d32, 0, sizeof(fmt_d32));
    fmt_d32.dxgi_format = DXGI_FORMAT_D32_FLOAT;
    fmt_d32.vk_format = VK_FORMAT_D32_SFLOAT;
    fmt_d32.vk_aspect_mask = VK_IMAGE_ASPECT_DEPTH_BIT;
    fmt_d32.plane_count = 1;
    CHECK(vkd3d_format_get_vk_image_aspect_mask(&fmt_d32) == VK_IMAGE_ASPECT_DEPTH_BIT &&
            vk_image_aspect_flags_from_d3d12(&fmt_d32, 0) == VK_IMAGE_ASPECT_DEPTH_BIT,
            "BD-477 control: D32_FLOAT must stay single DEPTH_BIT");

    memset(&fmt_d16, 0, sizeof(fmt_d16));
    fmt_d16.dxgi_format = DXGI_FORMAT_D16_UNORM;
    fmt_d16.vk_format = VK_FORMAT_D16_UNORM;
    fmt_d16.vk_aspect_mask = VK_IMAGE_ASPECT_DEPTH_BIT;
    fmt_d16.plane_count = 1;
    CHECK(vkd3d_format_get_vk_image_aspect_mask(&fmt_d16) == VK_IMAGE_ASPECT_DEPTH_BIT &&
            vk_image_aspect_flags_from_d3d12(&fmt_d16, 0) == VK_IMAGE_ASPECT_DEPTH_BIT,
            "BD-477 control: D16_UNORM must stay single DEPTH_BIT");

    memset(&fmt_nv12, 0, sizeof(fmt_nv12));
    fmt_nv12.dxgi_format = DXGI_FORMAT_NV12;
    fmt_nv12.vk_format = VK_FORMAT_G8_B8R8_2PLANE_420_UNORM;
    fmt_nv12.vk_aspect_mask = VK_IMAGE_ASPECT_PLANE_0_BIT | VK_IMAGE_ASPECT_PLANE_1_BIT;
    fmt_nv12.plane_count = 2;
    CHECK(vkd3d_format_get_vk_image_aspect_mask(&fmt_nv12) ==
            (VK_IMAGE_ASPECT_PLANE_0_BIT | VK_IMAGE_ASPECT_PLANE_1_BIT) &&
            vk_image_aspect_flags_from_d3d12(&fmt_nv12, 0) == VK_IMAGE_ASPECT_PLANE_0_BIT &&
            vk_image_aspect_flags_from_d3d12(&fmt_nv12, 1) == VK_IMAGE_ASPECT_PLANE_1_BIT,
            "BD-477 control: NV12 planes must stay PLANE_0 and PLANE_1");

    memset(&fmt_rgba8, 0, sizeof(fmt_rgba8));
    fmt_rgba8.dxgi_format = DXGI_FORMAT_R8G8B8A8_UNORM;
    fmt_rgba8.vk_format = VK_FORMAT_R8G8B8A8_UNORM;
    fmt_rgba8.vk_aspect_mask = VK_IMAGE_ASPECT_COLOR_BIT;
    fmt_rgba8.plane_count = 1;
    CHECK(vkd3d_format_get_vk_image_aspect_mask(&fmt_rgba8) == VK_IMAGE_ASPECT_COLOR_BIT &&
            vk_image_aspect_flags_from_d3d12(&fmt_rgba8, 0) == VK_IMAGE_ASPECT_COLOR_BIT,
            "BD-477 control: RGBA8 must stay COLOR_BIT");

    /* 4. Emulated D24 meta copy pipeline lookup must accept X24_TYPELESS_G8_UINT (Plane 0 depth). */
    {
        struct vkd3d_meta_ops meta_ops;
        struct vkd3d_copy_image_info copy_info;
        struct vkd3d_format fmt_x24_emulated;

        memset(&meta_ops, 0, sizeof(meta_ops));
        meta_ops.copy_buffer_image_legacy.vk_pipeline_d24_to_buffer = (VkPipeline)(uintptr_t)0xD241u;
        meta_ops.copy_buffer_image_legacy.vk_pipeline_d24_1d_to_buffer = (VkPipeline)(uintptr_t)0xD242u;
        meta_ops.copy_buffer_image_legacy.vk_pipeline_buffer_to_d24 = (VkPipeline)(uintptr_t)0xD243u;

        memset(&fmt_x24_emulated, 0, sizeof(fmt_x24_emulated));
        fmt_x24_emulated.dxgi_format = DXGI_FORMAT_X24_TYPELESS_G8_UINT;
        fmt_x24_emulated.vk_format = VK_FORMAT_D32_SFLOAT_S8_UINT;
        fmt_x24_emulated.vk_aspect_mask = VK_IMAGE_ASPECT_STENCIL_BIT;
        fmt_x24_emulated.plane_count = 2;
        fmt_x24_emulated.is_emulated = true;

        CHECK(vkd3d_meta_get_copy_image_to_buffer_pipeline(&meta_ops, &fmt_x24_emulated,
                VK_IMAGE_VIEW_TYPE_2D, &copy_info, false) == S_OK &&
                copy_info.vk_pipeline == (VkPipeline)(uintptr_t)0xD241u,
                "BD-477: emulated X24_TYPELESS_G8_UINT 2D image->buffer copy pipeline must succeed");
        CHECK(vkd3d_meta_get_copy_image_to_buffer_pipeline(&meta_ops, &fmt_x24_emulated,
                VK_IMAGE_VIEW_TYPE_1D, &copy_info, false) == S_OK &&
                copy_info.vk_pipeline == (VkPipeline)(uintptr_t)0xD242u,
                "BD-477: emulated X24_TYPELESS_G8_UINT 1D image->buffer copy pipeline must succeed");
        CHECK(vkd3d_meta_get_copy_buffer_to_scratch_pipeline(&meta_ops, &fmt_x24_emulated,
                &copy_info, false) == S_OK &&
                copy_info.vk_pipeline == (VkPipeline)(uintptr_t)0xD243u,
                "BD-477: emulated X24_TYPELESS_G8_UINT buffer->scratch copy pipeline must succeed");
    }

    free(ds_formats);
    free(formats);
    free(device);
}

int main(int argc, char **argv)
{
    static const uint32_t uav_all_flags[8] = {
        VKD3D_SHADER_BINDING_FLAG_IMAGE,
        VKD3D_SHADER_BINDING_FLAG_IMAGE,
        VKD3D_SHADER_BINDING_FLAG_IMAGE,
        VKD3D_SHADER_BINDING_FLAG_IMAGE,
        VKD3D_SHADER_BINDING_FLAG_IMAGE,
        VKD3D_SHADER_BINDING_FLAG_BUFFER,
        VKD3D_SHADER_BINDING_FLAG_BUFFER,
        VKD3D_SHADER_BINDING_FLAG_BUFFER,
    };
    static const uint32_t uav_wonly_flags[3] = {
        VKD3D_SHADER_BINDING_FLAG_IMAGE,
        VKD3D_SHADER_BINDING_FLAG_BUFFER,
        VKD3D_SHADER_BINDING_FLAG_BUFFER,
    };
    static const uint32_t uav_yz_flags[3] = {
        VKD3D_SHADER_BINDING_FLAG_IMAGE,
        VKD3D_SHADER_BINDING_FLAG_BUFFER,
        VKD3D_SHADER_BINDING_FLAG_BUFFER,
    };

    static const uint32_t uav_dynmip_flags[2] = {
        VKD3D_SHADER_BINDING_FLAG_IMAGE,
        VKD3D_SHADER_BINDING_FLAG_BUFFER,
    };

    static const uint32_t uav_dxilconv_flags[3] = {
        VKD3D_SHADER_BINDING_FLAG_IMAGE,
        VKD3D_SHADER_BINDING_FLAG_IMAGE,
        VKD3D_SHADER_BINDING_FLAG_BUFFER,
    };

    if (argc >= 3 && !strcmp(argv[1], "--dump-dir"))
        dump_dir = argv[2];

    test_io_signatures();
    test_gs_input_patch_compile("gs_patch1_dxbc", gs_patch1_dxbc_code, sizeof(gs_patch1_dxbc_code), 1);
    test_gs_input_patch_compile("gs_patch7_dxbc", gs_patch7_dxbc_code, sizeof(gs_patch7_dxbc_code), 7);
    test_gs_input_patch_compile("gs_patch32_dxbc", gs_patch32_dxbc_code, sizeof(gs_patch32_dxbc_code), 32);
    test_gs_input_patch_compile("gs_patch1_dxil", gs_patch1_dxil_code, sizeof(gs_patch1_dxil_code), 1);
    test_gs_input_patch_compile("gs_patch7_dxil", gs_patch7_dxil_code, sizeof(gs_patch7_dxil_code), 7);
    test_gs_input_patch_compile("gs_patch32_dxil", gs_patch32_dxil_code, sizeof(gs_patch32_dxil_code), 32);
    test_synthetic_tcs_tes();
    test_vs_patch_stream_output_helper();
    test_partial_linking_attach();
    test_multistream_gs_compile("gs_2stream_dxil", gs_2stream_dxil_code, sizeof(gs_2stream_dxil_code), 2, 20);
    test_multistream_gs_compile("gs_3stream_dxil", gs_3stream_dxil_code, sizeof(gs_3stream_dxil_code), 3, 16);
    test_multistream_gs_compile("gs_4stream_dxil", gs_4stream_dxil_code, sizeof(gs_4stream_dxil_code), 4, 16);
    test_uav_resinfo_compile("cs_uav_resinfo_all_xyzw", cs_uav_resinfo_all_xyzw_dxbc_code,
            sizeof(cs_uav_resinfo_all_xyzw_dxbc_code), 8, uav_all_flags, false, false, true, false, false);
    test_uav_resinfo_compile("cs_uav_resinfo_mip1", cs_uav_resinfo_mip1_dxbc_code,
            sizeof(cs_uav_resinfo_mip1_dxbc_code), 8, uav_all_flags, false, false, true, false, false);
    test_uav_resinfo_compile("cs_uav_resinfo_dynmip", cs_uav_resinfo_dynmip_dxbc_code,
            sizeof(cs_uav_resinfo_dynmip_dxbc_code), 2, uav_dynmip_flags, true, true, true, true, false);
    test_uav_resinfo_compile("cs_uav_resinfo_wonly", cs_uav_resinfo_wonly_dxbc_code,
            sizeof(cs_uav_resinfo_wonly_dxbc_code), 3, uav_wonly_flags, false, false, true, false, false);
    test_uav_resinfo_compile("cs_uav_resinfo_yz", cs_uav_resinfo_yz_dxbc_code,
            sizeof(cs_uav_resinfo_yz_dxbc_code), 3, uav_yz_flags, false, false, false, false, false);
    test_uav_resinfo_compile("cs_uav_resinfo_dxil", cs_uav_resinfo_dxil_code,
            sizeof(cs_uav_resinfo_dxil_code), 8, uav_all_flags, false, false, false, false, false);
    test_uav_resinfo_compile("cs_uav_resinfo_dxilconv", cs_uav_resinfo_dxilconv_dxil_code,
            sizeof(cs_uav_resinfo_dxilconv_dxil_code), 3, uav_dxilconv_flags, false, true, true, true, true);
    test_min_lod_clamp_null_descriptor();
    test_clear_uav_waw_barrier();
    test_placed_footprint_copy_plan();
    test_d24_copy_view_type();
    test_small_resource_alignment();
    test_emulated_d24_upload_precision();
    test_s5x_double_dtoi_dfma();
    test_s5x_cycle_counter_one("cs_s5x_cycle_counter", cs_s5x_cycle_counter_dxil_code,
            sizeof(cs_s5x_cycle_counter_dxil_code));
    test_s5x_cycle_counter_one("cs_s5x_cycle_counter_xonly", cs_s5x_cycle_counter_xonly_dxil_code,
            sizeof(cs_s5x_cycle_counter_xonly_dxil_code));
    test_rtas_tools_visualization_abi();
    test_s5x_samplepos_spirv();
    test_center_sample_locations_view_pnext();
    test_s5x_position_location_mirror();
    test_combined_ds_aspect_and_planes();

    if (failures)
    {
        fprintf(stderr, "patch_so_test: %u failure(s).\n", failures);
        return 1;
    }

    printf("patch_so_test: PASS (BD-477, BD-480..493: DS-planes + IO/resinfo/dtoi/dfma/clock/samplepos/pos-mirror + InputPatch + RTAS vis + ClearUAV/copy/D24).\n");
    return 0;
}
