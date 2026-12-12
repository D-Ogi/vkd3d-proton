/* SPDX-License-Identifier: MIT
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
        bool expect_u32_one, bool expect_select)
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
    bool saw_u32_one = false, saw_select = false, saw_undef_in_construct = false;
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
    if (expect_select)
        CHECK(saw_select, "%s: missing OpSelect for non-zero UAV mipLevel bounds check", name);

    maybe_dump_spirv(name, &out);
    vkd3d_shader_free_shader_code(&out);
}

static void test_zero_srv_min_lod_fallback(void)
{
    static const struct
    {
        VkImageViewType view_type;
        enum vkd3d_zero_srv_image_kind expected_kind;
        uint32_t expected_layers;
    } dim_cases[] = {
        { VK_IMAGE_VIEW_TYPE_1D,         VKD3D_ZERO_SRV_IMAGE_1D, 1 },
        { VK_IMAGE_VIEW_TYPE_1D_ARRAY,   VKD3D_ZERO_SRV_IMAGE_1D, 1 },
        { VK_IMAGE_VIEW_TYPE_2D,         VKD3D_ZERO_SRV_IMAGE_2D, 1 },
        { VK_IMAGE_VIEW_TYPE_2D_ARRAY,   VKD3D_ZERO_SRV_IMAGE_2D, 1 },
        { VK_IMAGE_VIEW_TYPE_CUBE,       VKD3D_ZERO_SRV_IMAGE_2D, 6 },
        { VK_IMAGE_VIEW_TYPE_CUBE_ARRAY, VKD3D_ZERO_SRV_IMAGE_2D, 6 },
        { VK_IMAGE_VIEW_TYPE_3D,         VKD3D_ZERO_SRV_IMAGE_3D, 1 },
    };
    struct vkd3d_format fmt_float = { DXGI_FORMAT_R32_FLOAT, VK_FORMAT_R32_SFLOAT, 4, 1, 1, 4,
            VK_IMAGE_ASPECT_COLOR_BIT, 1, VKD3D_FORMAT_TYPE_OTHER };
    struct vkd3d_format fmt_uint = { DXGI_FORMAT_R32_UINT, VK_FORMAT_R32_UINT, 4, 1, 1, 4,
            VK_IMAGE_ASPECT_COLOR_BIT, 1, VKD3D_FORMAT_TYPE_UINT };
    struct vkd3d_format fmt_sint = { DXGI_FORMAT_R32_SINT, VK_FORMAT_R32_SINT, 4, 1, 1, 4,
            VK_IMAGE_ASPECT_COLOR_BIT, 1, VKD3D_FORMAT_TYPE_SINT };
    struct vkd3d_format fmt_stencil = { DXGI_FORMAT_X24_TYPELESS_G8_UINT, VK_FORMAT_D24_UNORM_S8_UINT, 4, 1, 1, 4,
            VK_IMAGE_ASPECT_STENCIL_BIT, 1, VKD3D_FORMAT_TYPE_OTHER };
    struct d3d12_device *dummy_device = calloc(1, sizeof(*dummy_device));
    const VkImage real_image = (VkImage)(uintptr_t)0xdead0000u;
    struct vkd3d_texture_view_desc desc;
    struct vkd3d_texture_view_create_info info;
    const VkBaseInStructure *pnext;
    bool has_usage, has_min_lod;
    unsigned int i;

    CHECK(dummy_device != NULL, "failed to allocate dummy_device for zero SRV fallback test");
    if (!dummy_device)
        return;

    dummy_device->device_info.image_view_min_lod_features.minLod = VK_TRUE;
    for (i = 0; i < VKD3D_ZERO_SRV_IMAGE_COUNT; i++)
    {
        dummy_device->zero_srv.images[i].vk_image = (VkImage)(uintptr_t)(0x1001u + i);
        dummy_device->zero_srv.images[i].ready = 1;
    }

    /* 1. Bound 6-mip SRV clamped past max_level (5.1f, 5.2f, FLT_MAX, +INF) across all 7 view types. */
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
            desc.layer_count = dim_cases[i].expected_layers;
            desc.miplevel_clamp = clamps[c];
            desc.allowed_swizzle = true;

            CHECK(vkd3d_setup_texture_view(dummy_device, &desc, &info),
                    "zero SRV fallback failed for view_type=%u clamp=%g", dim_cases[i].view_type, clamps[c]);
            CHECK(info.is_zero_fallback, "expected is_zero_fallback=true for view_type=%u clamp=%g",
                    dim_cases[i].view_type, clamps[c]);
            CHECK(info.view_desc.image == dummy_device->zero_srv.images[dim_cases[i].expected_kind].vk_image,
                    "wrong zero_image for view_type=%u", dim_cases[i].view_type);
            CHECK(info.view_desc.viewType == dim_cases[i].view_type, "viewType mismatch");
            CHECK(info.view_desc.format == VK_FORMAT_R32G32B32A32_SFLOAT, "expected R32G32B32A32_SFLOAT");
            CHECK(info.view_desc.subresourceRange.aspectMask == VK_IMAGE_ASPECT_COLOR_BIT, "aspectMask mismatch");
            CHECK(info.view_desc.subresourceRange.baseMipLevel == 0 && info.view_desc.subresourceRange.levelCount == 1,
                    "expected mip 0..1");
            CHECK(info.view_desc.subresourceRange.baseArrayLayer == 0 &&
                    info.view_desc.subresourceRange.layerCount == dim_cases[i].expected_layers,
                    "layerCount mismatch for view_type=%u", dim_cases[i].view_type);
            CHECK(info.view_desc.components.r == VK_COMPONENT_SWIZZLE_IDENTITY &&
                    info.view_desc.components.g == VK_COMPONENT_SWIZZLE_IDENTITY &&
                    info.view_desc.components.b == VK_COMPONENT_SWIZZLE_IDENTITY &&
                    info.view_desc.components.a == VK_COMPONENT_SWIZZLE_IDENTITY,
                    "expected identity swizzle for zero fallback");

            has_usage = false;
            has_min_lod = false;
            for (pnext = info.view_desc.pNext; pnext; pnext = pnext->pNext)
            {
                if (pnext->sType == VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO)
                    has_usage = true;
                if (pnext->sType == VK_STRUCTURE_TYPE_IMAGE_VIEW_MIN_LOD_CREATE_INFO_EXT)
                    has_min_lod = true;
            }
            CHECK(has_usage && !has_min_lod, "expected usage pNext and no min_lod_desc on zero fallback");
        }
    }

    /* 2. Format classes: UINT, SINT, and STENCIL aspect. */
    memset(&desc, 0, sizeof(desc));
    desc.image = real_image;
    desc.view_type = VK_IMAGE_VIEW_TYPE_2D;
    desc.aspect_mask = VK_IMAGE_ASPECT_COLOR_BIT;
    desc.image_usage = VK_IMAGE_USAGE_SAMPLED_BIT;
    desc.miplevel_idx = 0;
    desc.miplevel_count = 6;
    desc.layer_count = 1;
    desc.miplevel_clamp = 6.0f;

    desc.format = &fmt_uint;
    CHECK(vkd3d_setup_texture_view(dummy_device, &desc, &info) &&
            info.view_desc.format == VK_FORMAT_R32G32B32A32_UINT,
            "UINT SRV zero fallback must use R32G32B32A32_UINT");

    desc.format = &fmt_sint;
    CHECK(vkd3d_setup_texture_view(dummy_device, &desc, &info) &&
            info.view_desc.format == VK_FORMAT_R32G32B32A32_SINT,
            "SINT SRV zero fallback must use R32G32B32A32_SINT");

    desc.format = &fmt_stencil;
    desc.aspect_mask = VK_IMAGE_ASPECT_STENCIL_BIT;
    CHECK(vkd3d_setup_texture_view(dummy_device, &desc, &info) &&
            info.view_desc.format == VK_FORMAT_R32G32B32A32_UINT &&
            info.view_desc.subresourceRange.aspectMask == VK_IMAGE_ASPECT_COLOR_BIT,
            "Stencil SRV zero fallback must use R32G32B32A32_UINT with COLOR aspect");

    /* 3. In-range minLOD (4.5 <= max_level=5) keeps real image + min_lod_desc. */
    desc.format = &fmt_float;
    desc.aspect_mask = VK_IMAGE_ASPECT_COLOR_BIT;
    desc.miplevel_clamp = 4.5f;
    CHECK(vkd3d_setup_texture_view(dummy_device, &desc, &info) &&
            !info.is_zero_fallback && info.view_desc.image == real_image,
            "in-range minLOD must keep real image");
    has_min_lod = false;
    for (pnext = info.view_desc.pNext; pnext; pnext = pnext->pNext)
        if (pnext->sType == VK_STRUCTURE_TYPE_IMAGE_VIEW_MIN_LOD_CREATE_INFO_EXT)
            has_min_lod = true;
    CHECK(has_min_lod, "in-range minLOD must attach VkImageViewMinLodCreateInfoEXT");

    /* 4. Non-SRV usage (STORAGE_BIT) clamped out must NOT use zero SRV fallback. */
    desc.image_usage = VK_IMAGE_USAGE_STORAGE_BIT;
    desc.miplevel_clamp = 6.0f;
    CHECK(!vkd3d_setup_texture_view(dummy_device, &desc, &info),
            "non-SRV view clamped past max_level must return false");

    free(dummy_device);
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
            sizeof(cs_uav_resinfo_all_xyzw_dxbc_code), 8, uav_all_flags, false, false, true, false);
    test_uav_resinfo_compile("cs_uav_resinfo_mip1", cs_uav_resinfo_mip1_dxbc_code,
            sizeof(cs_uav_resinfo_mip1_dxbc_code), 8, uav_all_flags, false, false, true, false);
    test_uav_resinfo_compile("cs_uav_resinfo_dynmip", cs_uav_resinfo_dynmip_dxbc_code,
            sizeof(cs_uav_resinfo_dynmip_dxbc_code), 2, uav_dynmip_flags, true, true, true, true);
    test_uav_resinfo_compile("cs_uav_resinfo_wonly", cs_uav_resinfo_wonly_dxbc_code,
            sizeof(cs_uav_resinfo_wonly_dxbc_code), 3, uav_wonly_flags, false, false, true, false);
    test_uav_resinfo_compile("cs_uav_resinfo_yz", cs_uav_resinfo_yz_dxbc_code,
            sizeof(cs_uav_resinfo_yz_dxbc_code), 3, uav_yz_flags, false, false, false, false);
    test_uav_resinfo_compile("cs_uav_resinfo_dxil", cs_uav_resinfo_dxil_code,
            sizeof(cs_uav_resinfo_dxil_code), 8, uav_all_flags, false, false, false, false);
    test_zero_srv_min_lod_fallback();

    if (failures)
    {
        fprintf(stderr, "patch_so_test: %u failure(s).\n", failures);
        return 1;
    }

    printf("patch_so_test: PASS (BD-480 IO/resinfo/minLOD + BD-482 InputPatch + BD-483 multi-stream GS).\n");
    return 0;
}
