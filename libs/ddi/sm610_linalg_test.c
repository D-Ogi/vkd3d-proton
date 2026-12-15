/* SPDX-License-Identifier: MIT
 *
 * Host test of the cooperative matrix capability cache that HLSL Linear Algebra and the FSR4 / AGS
 * WMMA gate both read (vkd3d_cooperative_matrix.h, Phase 2 Milestone 2B).
 * No GPU, no device. Prints PASSED or FAILED and returns 0 or 1.
 *
 *   amdgpu_wddm_vkd3d_sm610_linalg_test.exe [--negative-control]
 *
 * The FSR4 cases pin the verdict the engine gave before the cache existed, per synthetic per-IP
 * profile. No profile names a GPU: each is a set of Vulkan property entries and feature bits.
 */

#define VKD3D_DBG_CHANNEL VKD3D_DBG_CHANNEL_API

#include "../vkd3d/vkd3d_private.h"

#include <stdbool.h>
#include <stdio.h>
#include <string.h>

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

static unsigned int checks, failures;
static bool negative_control;

static void check_bool(const char *name, bool got, bool expected)
{
    const bool pass = (got == expected) != negative_control;

    ++checks;
    if (!pass)
        ++failures;
    printf("%s %s: got %d, expected %d\n", pass ? "PASS" : "FAIL", name, (int)got, (int)expected);
}

static void check_uint(const char *name, uint32_t got, uint32_t expected)
{
    const bool pass = (got == expected) != negative_control;

    ++checks;
    if (!pass)
        ++failures;
    printf("%s %s: got %u, expected %u\n", pass ? "PASS" : "FAIL", name, got, expected);
}

/* One synthetic Vulkan property entry, in the KHR form. */
static VkCooperativeMatrixPropertiesKHR make_props(VkComponentTypeKHR a, VkComponentTypeKHR b,
        VkComponentTypeKHR c, VkComponentTypeKHR result, uint32_t m, uint32_t n, uint32_t k, VkScopeKHR scope)
{
    VkCooperativeMatrixPropertiesKHR props;

    memset(&props, 0, sizeof(props));
    props.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
    props.AType = a;
    props.BType = b;
    props.CType = c;
    props.ResultType = result;
    props.MSize = m;
    props.NSize = n;
    props.KSize = k;
    props.scope = scope;
    return props;
}

static void add_props(struct vkd3d_cooperative_matrix_caps *caps,
        const VkCooperativeMatrixPropertiesKHR *props)
{
    struct vkd3d_cooperative_matrix_entry entry = vkd3d_cooperative_matrix_entry_from_properties(props);
    unsigned int subgroup;

    for (subgroup = 0; subgroup < VKD3D_COOPERATIVE_MATRIX_SUBGROUP_COUNT; subgroup++)
        vkd3d_cooperative_matrix_caps_add_entry(caps, subgroup, &entry);
}

static void add_multiply(struct vkd3d_cooperative_matrix_caps *caps, VkComponentTypeKHR a,
        VkComponentTypeKHR b, VkComponentTypeKHR acc)
{
    const VkCooperativeMatrixPropertiesKHR props = make_props(a, b, acc, acc, 16, 16, 16,
            VK_SCOPE_SUBGROUP_KHR);

    add_props(caps, &props);
}

/* No native 8-bit float: F16 -> F32, F16 -> F16 and the 8-bit integer dot products, which is what an
 * RDNA3 / RDNA3.5 class part exposes. */
static void profile_wmma_without_fp8(struct vkd3d_cooperative_matrix_caps *caps)
{
    vkd3d_cooperative_matrix_caps_reset(caps);
    caps->supported = true;
    caps->subgroup[VKD3D_COOPERATIVE_MATRIX_SUBGROUP_32].queried = true;
    caps->subgroup[VKD3D_COOPERATIVE_MATRIX_SUBGROUP_64].queried = true;

    add_multiply(caps, VK_COMPONENT_TYPE_FLOAT16_KHR, VK_COMPONENT_TYPE_FLOAT16_KHR,
            VK_COMPONENT_TYPE_FLOAT32_KHR);
    add_multiply(caps, VK_COMPONENT_TYPE_FLOAT16_KHR, VK_COMPONENT_TYPE_FLOAT16_KHR,
            VK_COMPONENT_TYPE_FLOAT16_KHR);
    add_multiply(caps, VK_COMPONENT_TYPE_UINT8_KHR, VK_COMPONENT_TYPE_UINT8_KHR,
            VK_COMPONENT_TYPE_UINT32_KHR);
    add_multiply(caps, VK_COMPONENT_TYPE_SINT8_KHR, VK_COMPONENT_TYPE_SINT8_KHR,
            VK_COMPONENT_TYPE_SINT32_KHR);
}

/* The above plus native E4M3 and E5M2, which an RDNA4 class part exposes. */
static void profile_wmma_with_fp8(struct vkd3d_cooperative_matrix_caps *caps, bool expose_8bit_accumulator)
{
    profile_wmma_without_fp8(caps);

    add_multiply(caps, VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT, VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT,
            VK_COMPONENT_TYPE_FLOAT32_KHR);
    add_multiply(caps, VK_COMPONENT_TYPE_FLOAT8_E5M2_EXT, VK_COMPONENT_TYPE_FLOAT8_E5M2_EXT,
            VK_COMPONENT_TYPE_FLOAT32_KHR);

    if (expose_8bit_accumulator)
    {
        add_multiply(caps, VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT, VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT,
                VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT);
    }
}

static void test_component_mapping(void)
{
    check_uint("map FLOAT16",
            vkd3d_cooperative_matrix_component_from_vk(VK_COMPONENT_TYPE_FLOAT16_KHR),
            VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT16);
    check_uint("map FLOAT32",
            vkd3d_cooperative_matrix_component_from_vk(VK_COMPONENT_TYPE_FLOAT32_KHR),
            VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT32);
    check_uint("map BFLOAT16",
            vkd3d_cooperative_matrix_component_from_vk(VK_COMPONENT_TYPE_BFLOAT16_KHR),
            VKD3D_COOPERATIVE_MATRIX_COMPONENT_BFLOAT16);
    check_uint("map FLOAT8_E4M3",
            vkd3d_cooperative_matrix_component_from_vk(VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT),
            VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT8_E4M3);
    check_uint("map FLOAT8_E5M2",
            vkd3d_cooperative_matrix_component_from_vk(VK_COMPONENT_TYPE_FLOAT8_E5M2_EXT),
            VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT8_E5M2);
    check_uint("map SINT8",
            vkd3d_cooperative_matrix_component_from_vk(VK_COMPONENT_TYPE_SINT8_KHR),
            VKD3D_COOPERATIVE_MATRIX_COMPONENT_SINT8);
    check_uint("map UINT8",
            vkd3d_cooperative_matrix_component_from_vk(VK_COMPONENT_TYPE_UINT8_KHR),
            VKD3D_COOPERATIVE_MATRIX_COMPONENT_UINT8);
    check_uint("map SINT16",
            vkd3d_cooperative_matrix_component_from_vk(VK_COMPONENT_TYPE_SINT16_KHR),
            VKD3D_COOPERATIVE_MATRIX_COMPONENT_SINT16);
    check_uint("map UINT16",
            vkd3d_cooperative_matrix_component_from_vk(VK_COMPONENT_TYPE_UINT16_KHR),
            VKD3D_COOPERATIVE_MATRIX_COMPONENT_UINT16);
    check_uint("map SINT32",
            vkd3d_cooperative_matrix_component_from_vk(VK_COMPONENT_TYPE_SINT32_KHR),
            VKD3D_COOPERATIVE_MATRIX_COMPONENT_SINT32);
    check_uint("map UINT32",
            vkd3d_cooperative_matrix_component_from_vk(VK_COMPONENT_TYPE_UINT32_KHR),
            VKD3D_COOPERATIVE_MATRIX_COMPONENT_UINT32);

    /* Vulkan types with no D3D12_LINEAR_ALGEBRA_DATATYPE. */
    check_uint("map FLOAT64 is UNKNOWN",
            vkd3d_cooperative_matrix_component_from_vk(VK_COMPONENT_TYPE_FLOAT64_KHR),
            VKD3D_COOPERATIVE_MATRIX_COMPONENT_UNKNOWN);
    check_uint("map SINT64 is UNKNOWN",
            vkd3d_cooperative_matrix_component_from_vk(VK_COMPONENT_TYPE_SINT64_KHR),
            VKD3D_COOPERATIVE_MATRIX_COMPONENT_UNKNOWN);
    check_uint("map UINT64 is UNKNOWN",
            vkd3d_cooperative_matrix_component_from_vk(VK_COMPONENT_TYPE_UINT64_KHR),
            VKD3D_COOPERATIVE_MATRIX_COMPONENT_UNKNOWN);
    check_uint("map UINT8_PACKED_NV is UNKNOWN",
            vkd3d_cooperative_matrix_component_from_vk(VK_COMPONENT_TYPE_UINT8_PACKED_NV),
            VKD3D_COOPERATIVE_MATRIX_COMPONENT_UNKNOWN);
    check_uint("map FLOAT6_E2M3 is UNKNOWN",
            vkd3d_cooperative_matrix_component_from_vk(VK_COMPONENT_TYPE_FLOAT6_E2M3_EXT),
            VKD3D_COOPERATIVE_MATRIX_COMPONENT_UNKNOWN);
}

static void test_entry_normalisation(void)
{
    VkCooperativeMatrixProperties2EXT props2;
    struct vkd3d_cooperative_matrix_entry entry;
    VkCooperativeMatrixPropertiesKHR props;

    /* The KHR form carries exact sizes and its own scope. */
    props = make_props(VK_COMPONENT_TYPE_FLOAT16_KHR, VK_COMPONENT_TYPE_FLOAT16_KHR,
            VK_COMPONENT_TYPE_FLOAT32_KHR, VK_COMPONENT_TYPE_FLOAT32_KHR, 16, 16, 16,
            VK_SCOPE_SUBGROUP_KHR);
    entry = vkd3d_cooperative_matrix_entry_from_properties(&props);
    check_uint("KHR entry M", entry.m, 16);
    check_uint("KHR entry N", entry.n, 16);
    check_uint("KHR entry K", entry.k, 16);
    check_bool("KHR entry subgroup scope", entry.subgroup_scope, true);

    props.scope = VK_SCOPE_WORKGROUP_KHR;
    entry = vkd3d_cooperative_matrix_entry_from_properties(&props);
    check_bool("KHR entry workgroup scope", entry.subgroup_scope, false);

    /* The properties2 form carries granularities, always in subgroup scope. A granularity that
     * divides 16 means a 16x16x16 matrix can be formed out of it. */
    memset(&props2, 0, sizeof(props2));
    props2.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_2_EXT;
    props2.AType = VK_COMPONENT_TYPE_FLOAT16_KHR;
    props2.BType = VK_COMPONENT_TYPE_FLOAT16_KHR;
    props2.CType = VK_COMPONENT_TYPE_FLOAT32_KHR;
    props2.ResultType = VK_COMPONENT_TYPE_FLOAT32_KHR;
    props2.MGranularity = 1;
    props2.NGranularity = 8;
    props2.KGranularity = 16;
    entry = vkd3d_cooperative_matrix_entry_from_properties2(&props2);
    check_uint("properties2 granularity 1 becomes 16", entry.m, 16);
    check_uint("properties2 granularity 8 becomes 16", entry.n, 16);
    check_uint("properties2 granularity 16 stays 16", entry.k, 16);
    check_bool("properties2 entry subgroup scope", entry.subgroup_scope, true);

    /* A granularity that does not divide 16 is kept as it is, and 0 stays 0. */
    props2.MGranularity = 3;
    props2.NGranularity = 0;
    props2.KGranularity = 32;
    entry = vkd3d_cooperative_matrix_entry_from_properties2(&props2);
    check_uint("properties2 granularity 3 is kept", entry.m, 3);
    check_uint("properties2 granularity 0 is kept", entry.n, 0);
    check_uint("properties2 granularity 32 is kept", entry.k, 32);
}

static void test_cache_recording(void)
{
    struct vkd3d_cooperative_matrix_caps caps;
    VkCooperativeMatrixPropertiesKHR props;

    /* A shape the engine does not use still proves the component type works, so it counts towards the
     * use mask, and it is not a 16x16x16 multiply. */
    vkd3d_cooperative_matrix_caps_reset(&caps);
    props = make_props(VK_COMPONENT_TYPE_UINT8_KHR, VK_COMPONENT_TYPE_UINT8_KHR,
            VK_COMPONENT_TYPE_UINT32_KHR, VK_COMPONENT_TYPE_UINT32_KHR, 16, 8, 16,
            VK_SCOPE_SUBGROUP_KHR);
    add_props(&caps, &props);
    check_uint("non-16 shape records use A|B",
            vkd3d_cooperative_matrix_caps_use_mask(&caps, VKD3D_COOPERATIVE_MATRIX_SUBGROUP_32,
                    VKD3D_COOPERATIVE_MATRIX_COMPONENT_UINT8),
            VKD3D_COOPERATIVE_MATRIX_USE_FLAG_A | VKD3D_COOPERATIVE_MATRIX_USE_FLAG_B);
    check_bool("non-16 shape records no multiply",
            vkd3d_cooperative_matrix_caps_has_multiply(&caps, VKD3D_COOPERATIVE_MATRIX_SUBGROUP_32,
                    VKD3D_COOPERATIVE_MATRIX_COMPONENT_UINT8, VKD3D_COOPERATIVE_MATRIX_COMPONENT_UINT8,
                    VKD3D_COOPERATIVE_MATRIX_COMPONENT_UINT32),
            false);

    /* Workgroup scope counts towards the use mask and records no subgroup multiply. */
    vkd3d_cooperative_matrix_caps_reset(&caps);
    props = make_props(VK_COMPONENT_TYPE_FLOAT16_KHR, VK_COMPONENT_TYPE_FLOAT16_KHR,
            VK_COMPONENT_TYPE_FLOAT32_KHR, VK_COMPONENT_TYPE_FLOAT32_KHR, 16, 16, 16,
            VK_SCOPE_WORKGROUP_KHR);
    add_props(&caps, &props);
    check_uint("workgroup scope records use C",
            vkd3d_cooperative_matrix_caps_use_mask(&caps, VKD3D_COOPERATIVE_MATRIX_SUBGROUP_32,
                    VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT32),
            VKD3D_COOPERATIVE_MATRIX_USE_FLAG_C | VKD3D_COOPERATIVE_MATRIX_USE_FLAG_RESULT);
    check_bool("workgroup scope records no subgroup multiply",
            vkd3d_cooperative_matrix_caps_has_multiply(&caps, VKD3D_COOPERATIVE_MATRIX_SUBGROUP_32,
                    VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT16, VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT16,
                    VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT32),
            false);

    /* An accumulator whose result type differs has no D3D12 form and is not recorded as a multiply. */
    vkd3d_cooperative_matrix_caps_reset(&caps);
    props = make_props(VK_COMPONENT_TYPE_FLOAT16_KHR, VK_COMPONENT_TYPE_FLOAT16_KHR,
            VK_COMPONENT_TYPE_FLOAT16_KHR, VK_COMPONENT_TYPE_FLOAT32_KHR, 16, 16, 16,
            VK_SCOPE_SUBGROUP_KHR);
    add_props(&caps, &props);
    check_bool("mismatched result type records no multiply (C)",
            vkd3d_cooperative_matrix_caps_has_multiply(&caps, VKD3D_COOPERATIVE_MATRIX_SUBGROUP_32,
                    VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT16, VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT16,
                    VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT16),
            false);
    check_bool("mismatched result type records no multiply (result)",
            vkd3d_cooperative_matrix_caps_has_multiply(&caps, VKD3D_COOPERATIVE_MATRIX_SUBGROUP_32,
                    VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT16, VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT16,
                    VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT32),
            false);

    /* A matching multiply is recorded for the component triple it names and for no other. */
    vkd3d_cooperative_matrix_caps_reset(&caps);
    add_multiply(&caps, VK_COMPONENT_TYPE_FLOAT16_KHR, VK_COMPONENT_TYPE_FLOAT16_KHR,
            VK_COMPONENT_TYPE_FLOAT32_KHR);
    check_bool("16x16x16 F16xF16 into F32 is recorded",
            vkd3d_cooperative_matrix_caps_has_multiply(&caps, VKD3D_COOPERATIVE_MATRIX_SUBGROUP_32,
                    VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT16, VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT16,
                    VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT32),
            true);
    check_bool("16x16x16 F16xF16 into F16 is not recorded",
            vkd3d_cooperative_matrix_caps_has_multiply(&caps, VKD3D_COOPERATIVE_MATRIX_SUBGROUP_32,
                    VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT16, VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT16,
                    VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT16),
            false);
    check_bool("16x16x16 BF16xBF16 into F32 is not recorded",
            vkd3d_cooperative_matrix_caps_has_multiply(&caps, VKD3D_COOPERATIVE_MATRIX_SUBGROUP_32,
                    VKD3D_COOPERATIVE_MATRIX_COMPONENT_BFLOAT16, VKD3D_COOPERATIVE_MATRIX_COMPONENT_BFLOAT16,
                    VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT32),
            false);

    check_uint("subgroup 32 size", vkd3d_cooperative_matrix_subgroup_size(
            VKD3D_COOPERATIVE_MATRIX_SUBGROUP_32), 32);
    check_uint("subgroup 64 size", vkd3d_cooperative_matrix_subgroup_size(
            VKD3D_COOPERATIVE_MATRIX_SUBGROUP_64), 64);
}

static void test_fsr4_gate(void)
{
    struct vkd3d_cooperative_matrix_caps caps;
    bool undeclared;

    /* No cooperative matrix at all: the verdict is no, whatever the driver is. This is the GFX10 /
     * gfx1013 answer. */
    vkd3d_cooperative_matrix_caps_reset(&caps);
    check_bool("empty cache refuses WMMA",
            vkd3d_cooperative_matrix_supports_fsr4_minimum(&caps, false, VK_DRIVER_ID_MESA_RADV,
                    &undeclared),
            false);
    check_bool("empty cache declares no undeclared accumulator", undeclared, false);

    /* A failed property query leaves the cache not supported even with entries in it. */
    profile_wmma_with_fp8(&caps, true);
    caps.supported = false;
    check_bool("failed query refuses WMMA",
            vkd3d_cooperative_matrix_supports_fsr4_minimum(&caps, true, VK_DRIVER_ID_MESA_RADV,
                    &undeclared),
            false);

    /* Native FP8, 8-bit accumulator exposed: yes, and nothing is assumed. */
    profile_wmma_with_fp8(&caps, true);
    check_bool("native FP8 with 8-bit accumulator exposes WMMA",
            vkd3d_cooperative_matrix_supports_fsr4_minimum(&caps, true, VK_DRIVER_ID_MESA_RADV,
                    &undeclared),
            true);
    check_bool("native FP8 with 8-bit accumulator assumes nothing", undeclared, false);

    /* Native FP8 without an exposed 8-bit accumulator: yes on AMD, and the caller is told it was
     * assumed; no on any other driver. */
    profile_wmma_with_fp8(&caps, false);
    check_bool("native FP8 without 8-bit accumulator exposes WMMA on RADV",
            vkd3d_cooperative_matrix_supports_fsr4_minimum(&caps, true, VK_DRIVER_ID_MESA_RADV,
                    &undeclared),
            true);
    check_bool("native FP8 without 8-bit accumulator reports the assumption", undeclared, true);
    check_bool("native FP8 without 8-bit accumulator exposes WMMA on amdvlk",
            vkd3d_cooperative_matrix_supports_fsr4_minimum(&caps, true, VK_DRIVER_ID_AMD_OPEN_SOURCE,
                    &undeclared),
            true);
    check_bool("native FP8 without 8-bit accumulator exposes WMMA on the AMD proprietary driver",
            vkd3d_cooperative_matrix_supports_fsr4_minimum(&caps, true, VK_DRIVER_ID_AMD_PROPRIETARY,
                    &undeclared),
            true);
    check_bool("native FP8 without 8-bit accumulator refuses WMMA on NVIDIA",
            vkd3d_cooperative_matrix_supports_fsr4_minimum(&caps, true, VK_DRIVER_ID_NVIDIA_PROPRIETARY,
                    &undeclared),
            false);
    check_bool("a refusal reports no assumption", undeclared, false);

    /* The FP8 feature bit without an E4M3 16x16x16 multiply: no. */
    profile_wmma_without_fp8(&caps);
    check_bool("FP8 feature without an E4M3 multiply refuses WMMA",
            vkd3d_cooperative_matrix_supports_fsr4_minimum(&caps, true, VK_DRIVER_ID_MESA_RADV,
                    &undeclared),
            false);

    /* No FP8 feature bit. The U8 fallback is built only with extended emulation, which official
     * builds do not enable, so an RDNA3 class profile gets no WMMA there. */
    profile_wmma_without_fp8(&caps);
#ifdef VKD3D_ENABLE_EXTENDED_EMULATION
    check_bool("without FP8 the U8 fallback exposes WMMA in an extended-emulation build",
            vkd3d_cooperative_matrix_supports_fsr4_minimum(&caps, false, VK_DRIVER_ID_MESA_RADV,
                    &undeclared),
            true);
#else
    check_bool("without FP8 an official build refuses WMMA",
            vkd3d_cooperative_matrix_supports_fsr4_minimum(&caps, false, VK_DRIVER_ID_MESA_RADV,
                    &undeclared),
            false);
#endif

    /* The mandatory F16 -> F32 multiply is missing: no, even with everything else in place. */
    profile_wmma_with_fp8(&caps, true);
    caps.subgroup[VKD3D_COOPERATIVE_MATRIX_SUBGROUP_32]
            .mul_16x16x16[VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT16][VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT16] &=
            ~(1u << VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT32);
    check_bool("a missing F16 into F32 multiply refuses WMMA",
            vkd3d_cooperative_matrix_supports_fsr4_minimum(&caps, true, VK_DRIVER_ID_MESA_RADV,
                    &undeclared),
            false);

    /* The 8-bit type exposed only in a shape the engine does not use still counts: the use mask is
     * collected over every shape. */
    profile_wmma_with_fp8(&caps, false);
    caps.subgroup[VKD3D_COOPERATIVE_MATRIX_SUBGROUP_32]
            .any_shape_use_mask[VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT8_E4M3] = 0;
    check_bool("E4M3 in no shape refuses WMMA",
            vkd3d_cooperative_matrix_supports_fsr4_minimum(&caps, true, VK_DRIVER_ID_MESA_RADV,
                    &undeclared),
            false);
    caps.subgroup[VKD3D_COOPERATIVE_MATRIX_SUBGROUP_32]
            .any_shape_use_mask[VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT8_E4M3] =
            VKD3D_COOPERATIVE_MATRIX_USE_FLAG_A | VKD3D_COOPERATIVE_MATRIX_USE_FLAG_B;
    check_bool("E4M3 as A and B alone exposes WMMA on RADV",
            vkd3d_cooperative_matrix_supports_fsr4_minimum(&caps, true, VK_DRIVER_ID_MESA_RADV,
                    &undeclared),
            true);

    /* The gate reads the Wave32 list alone: AMD's WMMA shaders use Wave32. A Wave64-only list is no. */
    profile_wmma_with_fp8(&caps, true);
    memset(&caps.subgroup[VKD3D_COOPERATIVE_MATRIX_SUBGROUP_32], 0,
            sizeof(caps.subgroup[VKD3D_COOPERATIVE_MATRIX_SUBGROUP_32]));
    check_bool("a Wave64-only list refuses WMMA",
            vkd3d_cooperative_matrix_supports_fsr4_minimum(&caps, true, VK_DRIVER_ID_MESA_RADV,
                    &undeclared),
            false);

    /* The out parameter is optional. */
    profile_wmma_with_fp8(&caps, false);
    check_bool("a NULL out parameter is accepted",
            vkd3d_cooperative_matrix_supports_fsr4_minimum(&caps, true, VK_DRIVER_ID_MESA_RADV, NULL),
            true);
}

/* The sizes the retail Agility SDK 1.621 d3d12.h fixes for these structures. The engine answers
 * CheckFeatureSupport by size, so a mismatch is an immediate E_INVALIDARG on every query. */
static void test_idl_contract(void)
{
    check_uint("sizeof MATRIX_CONSTRUCTION_ENUMERATION_ENTRY",
            (uint32_t)sizeof(D3D12_LINEAR_ALGEBRA_MATRIX_CONSTRUCTION_ENUMERATION_ENTRY), 36);
    check_uint("sizeof WAVE_MATRIX_MULTIPLY_ENUMERATION_ENTRY",
            (uint32_t)sizeof(D3D12_LINEAR_ALGEBRA_WAVE_MATRIX_MULTIPLY_ENUMERATION_ENTRY), 36);
    check_uint("sizeof THREADGROUP_MATRIX_MULTIPLY_ENUMERATION_ENTRY",
            (uint32_t)sizeof(D3D12_LINEAR_ALGEBRA_THREADGROUP_MATRIX_MULTIPLY_ENUMERATION_ENTRY), 48);
    check_uint("sizeof THREAD_VECTOR_MATRIX_MULTIPLY_ENUMERATION_ENTRY",
            (uint32_t)sizeof(D3D12_LINEAR_ALGEBRA_THREAD_VECTOR_MATRIX_MULTIPLY_ENUMERATION_ENTRY), 20);
    check_uint("sizeof THREAD_OUTER_PRODUCT_ENUMERATION_ENTRY",
            (uint32_t)sizeof(D3D12_LINEAR_ALGEBRA_THREAD_OUTER_PRODUCT_ENUMERATION_ENTRY), 8);
    check_uint("sizeof ATOMIC_ACCUMULATE_STORE_ENUMERATION_ENTRY",
            (uint32_t)sizeof(D3D12_LINEAR_ALGEBRA_ATOMIC_ACCUMULATE_STORE_ENUMERATION_ENTRY), 12);
    /* This one holds a pointer union, so its size follows the pointer: the engine also has an x86
     * (WoW64) build. */
    check_uint("sizeof FEATURE_DATA_LINEAR_ALGEBRA_OPERATION_ENUMERATION",
            (uint32_t)sizeof(D3D12_FEATURE_DATA_LINEAR_ALGEBRA_OPERATION_ENUMERATION),
            sizeof(void *) == 8 ? 16 : 12);
    check_uint("sizeof FEATURE_DATA_LINEAR_ALGEBRA_MATRIX_OPERATION_SUPPORT",
            (uint32_t)sizeof(D3D12_FEATURE_DATA_LINEAR_ALGEBRA_MATRIX_OPERATION_SUPPORT), 40);
    check_uint("sizeof MATRIX_CONVERSION_DEST_INFO",
            (uint32_t)sizeof(D3D12_LINEAR_ALGEBRA_MATRIX_CONVERSION_DEST_INFO), 24);
    check_uint("sizeof MATRIX_CONVERSION_DATA",
            (uint32_t)sizeof(D3D12_LINEAR_ALGEBRA_MATRIX_CONVERSION_DATA), 16);
    check_uint("sizeof MATRIX_CONVERSION_SRC_INFO",
            (uint32_t)sizeof(D3D12_LINEAR_ALGEBRA_MATRIX_CONVERSION_SRC_INFO), 16);
    check_uint("sizeof MATRIX_CONVERSION_INFO",
            (uint32_t)sizeof(D3D12_LINEAR_ALGEBRA_MATRIX_CONVERSION_INFO), 56);

    /* The feature ids and the barrier sync bit. */
    check_uint("D3D12_FEATURE_LINEAR_ALGEBRA_SUPPORT", D3D12_FEATURE_LINEAR_ALGEBRA_SUPPORT, 77);
    check_uint("D3D12_FEATURE_LINEAR_ALGEBRA_MATRIX_OPERATION_SUPPORT",
            D3D12_FEATURE_LINEAR_ALGEBRA_MATRIX_OPERATION_SUPPORT, 78);
    check_uint("D3D12_FEATURE_LINEAR_ALGEBRA_OPERATION_ENUMERATION",
            D3D12_FEATURE_LINEAR_ALGEBRA_OPERATION_ENUMERATION, 80);
    check_uint("D3D12_BARRIER_SYNC_CONVERT_LINEAR_ALGEBRA_MATRIX",
            D3D12_BARRIER_SYNC_CONVERT_LINEAR_ALGEBRA_MATRIX, 0x20000000u);
    check_uint("D3D12_LINEAR_ALGEBRA_TIER_1_0", D3D12_LINEAR_ALGEBRA_TIER_1_0, 0x10);
}

int main(int argc, char **argv)
{
    if (argc > 1 && strcmp(argv[1], "--negative-control") == 0)
        negative_control = true;

    test_component_mapping();
    test_entry_normalisation();
    test_cache_recording();
    test_fsr4_gate();
    test_idl_contract();

    printf("%s: %u checks, %u failures.\n", failures ? "FAILED" : "PASSED", checks, failures);
    return failures ? 1 : 0;
}
