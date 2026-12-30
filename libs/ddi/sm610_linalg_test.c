/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: LGPL-2.1-or-later
 *
 * Host test of the cooperative matrix capability cache that HLSL Linear Algebra and the FSR4 / AGS
 * WMMA gate both read (vkd3d_cooperative_matrix.h), and of the tier decision above it.
 * No GPU, no device. Prints PASSED or FAILED and returns 0 or 1.
 *
 *   amdgpu_wddm_vkd3d_sm610_linalg_test.exe [--negative-control]
 *
 * The FSR4 cases pin the verdict the engine gave before the cache existed, per synthetic per-IP
 * profile. No profile names a GPU: each is a set of Vulkan property entries and feature bits.
 *
 * Each later group of tests says in its own comment what it pins: the retail 1.621 IDL contract, the
 * tier decision and the two capability answers of linear_algebra.c, and the destination of a matrix
 * conversion.
 */

#define VKD3D_DBG_CHANNEL VKD3D_DBG_CHANNEL_API

#include "../vkd3d/vkd3d_private.h"
#include "bc250_vkd3d_engine.h"
#include "vkd3d_barrier_sync.h"
#include "vkd3d_linear_algebra_layout.h"
#include "vkd3d_coopmat_options.h"
#include "../../subprojects/dxil-spirv/tests/sm610_linalg_ops_fixture.h"

#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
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

static void add_multiply_at(struct vkd3d_cooperative_matrix_caps *caps, VkComponentTypeKHR a,
        VkComponentTypeKHR b, VkComponentTypeKHR acc, uint32_t m, uint32_t n, uint32_t k)
{
    const VkCooperativeMatrixPropertiesKHR props = make_props(a, b, acc, acc, m, n, k,
            VK_SCOPE_SUBGROUP_KHR);

    add_props(caps, &props);
}

static void add_multiply(struct vkd3d_cooperative_matrix_caps *caps, VkComponentTypeKHR a,
        VkComponentTypeKHR b, VkComponentTypeKHR acc)
{
    add_multiply_at(caps, a, b, acc, 16, 16, 16);
}

/* Take one multiply away from a device the mock built, in every shape and in both records, which is
 * what an implementation that does not perform it reports. A test that cleared one record only would
 * leave the other to answer, and would stop testing what its name says. */
static void drop_multiply(struct vkd3d_cooperative_matrix_caps *caps,
        enum vkd3d_cooperative_matrix_component a, enum vkd3d_cooperative_matrix_component b,
        enum vkd3d_cooperative_matrix_component acc)
{
    unsigned int subgroup, shape;

    for (subgroup = 0; subgroup < VKD3D_COOPERATIVE_MATRIX_SUBGROUP_COUNT; subgroup++)
    {
        caps->subgroup[subgroup].mul_16x16x16[a][b] &= ~(1u << acc);
        for (shape = 0; shape < VKD3D_COOPERATIVE_MATRIX_SHAPE_COUNT; shape++)
            caps->subgroup[subgroup].mul[shape][a][b] &= ~(1u << acc);
    }
}

/* Every multiply with these two input types, whatever the accumulator. */
static void drop_multiply_inputs(struct vkd3d_cooperative_matrix_caps *caps,
        enum vkd3d_cooperative_matrix_component a, enum vkd3d_cooperative_matrix_component b)
{
    unsigned int subgroup, shape;

    for (subgroup = 0; subgroup < VKD3D_COOPERATIVE_MATRIX_SUBGROUP_COUNT; subgroup++)
    {
        caps->subgroup[subgroup].mul_16x16x16[a][b] = 0;
        for (shape = 0; shape < VKD3D_COOPERATIVE_MATRIX_SHAPE_COUNT; shape++)
            caps->subgroup[subgroup].mul[shape][a][b] = 0;
    }
}

/* No native 8-bit float: F16 -> F32, F16 -> F16 and the 8-bit integer dot products, which is what an
 * RDNA3 / RDNA3.5 class part exposes.
 *
 * The integer rows follow what RADV enumerates (radv_physical_device.c, the asigned / bsigned / csigned
 * loop): every signedness of A and B against both a signed and an unsigned accumulator. So an unsigned
 * 8-bit input appears with a signed accumulator as well, which is the row the tier requires. */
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
    add_multiply(caps, VK_COMPONENT_TYPE_UINT8_KHR, VK_COMPONENT_TYPE_UINT8_KHR,
            VK_COMPONENT_TYPE_SINT32_KHR);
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

static void check_destination(const char *name, uint32_t layout, uint32_t datatype, uint32_t num_rows,
        uint32_t num_columns, uint32_t in_stride, bool expected_ok, uint32_t expected_stride,
        uint32_t expected_size)
{
    uint32_t stride = in_stride;
    uint32_t size = 0xdeadbeefu;
    bool ok;

    ok = vkd3d_linear_algebra_matrix_destination(layout, datatype, num_rows, num_columns, &stride, &size);
    check_bool(name, ok, expected_ok);
    if (!expected_ok)
    {
        /* A refusal writes nothing. */
        check_uint("  refusal keeps the stride", stride, in_stride);
        check_uint("  refusal keeps the size", size, 0xdeadbeefu);
        return;
    }
    check_uint("  stride", stride, expected_stride);
    check_uint("  size", size, expected_size);
}

static void test_destination_layout(void)
{
    /* Element sizes, which every size below is built out of. */
    check_uint("datatype size SINT8", vkd3d_linear_algebra_datatype_size(
            VKD3D_LINEAR_ALGEBRA_DATATYPE_SINT8), 1);
    check_uint("datatype size UINT8", vkd3d_linear_algebra_datatype_size(
            VKD3D_LINEAR_ALGEBRA_DATATYPE_UINT8), 1);
    check_uint("datatype size FLOAT8_E4M3FN", vkd3d_linear_algebra_datatype_size(
            VKD3D_LINEAR_ALGEBRA_DATATYPE_FLOAT8_E4M3FN), 1);
    check_uint("datatype size FLOAT8_E5M2", vkd3d_linear_algebra_datatype_size(
            VKD3D_LINEAR_ALGEBRA_DATATYPE_FLOAT8_E5M2), 1);
    check_uint("datatype size FLOAT16", vkd3d_linear_algebra_datatype_size(
            VKD3D_LINEAR_ALGEBRA_DATATYPE_FLOAT16), 2);
    check_uint("datatype size BFLOAT16", vkd3d_linear_algebra_datatype_size(
            VKD3D_LINEAR_ALGEBRA_DATATYPE_BFLOAT16), 2);
    check_uint("datatype size SINT16", vkd3d_linear_algebra_datatype_size(
            VKD3D_LINEAR_ALGEBRA_DATATYPE_SINT16), 2);
    check_uint("datatype size UINT16", vkd3d_linear_algebra_datatype_size(
            VKD3D_LINEAR_ALGEBRA_DATATYPE_UINT16), 2);
    check_uint("datatype size FLOAT32", vkd3d_linear_algebra_datatype_size(
            VKD3D_LINEAR_ALGEBRA_DATATYPE_FLOAT32), 4);
    check_uint("datatype size SINT32", vkd3d_linear_algebra_datatype_size(
            VKD3D_LINEAR_ALGEBRA_DATATYPE_SINT32), 4);
    check_uint("datatype size UINT32", vkd3d_linear_algebra_datatype_size(
            VKD3D_LINEAR_ALGEBRA_DATATYPE_UINT32), 4);
    check_uint("datatype size NONE", vkd3d_linear_algebra_datatype_size(
            VKD3D_LINEAR_ALGEBRA_DATATYPE_NONE), 0);
    check_uint("datatype size 1 is not a datatype", vkd3d_linear_algebra_datatype_size(1), 0);
    check_uint("datatype size 6 is not a datatype", vkd3d_linear_algebra_datatype_size(6), 0);
    check_uint("datatype size 23 is not a datatype", vkd3d_linear_algebra_datatype_size(23), 0);

    /* Row major: the stride spans a row of NumColumns elements, padded to 16, and there are NumRows of
     * them. 16 columns of FLOAT16 is exactly 32 bytes, so nothing is padded. */
    check_destination("row major 16x16 FLOAT16", VKD3D_LINEAR_ALGEBRA_MATRIX_LAYOUT_ROW_MAJOR,
            VKD3D_LINEAR_ALGEBRA_DATATYPE_FLOAT16, 16, 16, 0, true, 32, 512);
    /* 5 columns of FLOAT16 is 10 bytes, padded to 16. */
    check_destination("row major 4x5 FLOAT16 pads the row", VKD3D_LINEAR_ALGEBRA_MATRIX_LAYOUT_ROW_MAJOR,
            VKD3D_LINEAR_ALGEBRA_DATATYPE_FLOAT16, 4, 5, 0, true, 16, 64);
    /* 16 columns of FLOAT32 is 64 bytes. */
    check_destination("row major 3x16 FLOAT32", VKD3D_LINEAR_ALGEBRA_MATRIX_LAYOUT_ROW_MAJOR,
            VKD3D_LINEAR_ALGEBRA_DATATYPE_FLOAT32, 3, 16, 0, true, 64, 192);
    /* One column of UINT8 is 1 byte, padded to 16. */
    check_destination("row major 7x1 UINT8 pads the row", VKD3D_LINEAR_ALGEBRA_MATRIX_LAYOUT_ROW_MAJOR,
            VKD3D_LINEAR_ALGEBRA_DATATYPE_UINT8, 7, 1, 0, true, 16, 112);

    /* Column major: the stride spans a column of NumRows elements, and there are NumColumns of them. */
    check_destination("column major 4x5 FLOAT16", VKD3D_LINEAR_ALGEBRA_MATRIX_LAYOUT_COLUMN_MAJOR,
            VKD3D_LINEAR_ALGEBRA_DATATYPE_FLOAT16, 4, 5, 0, true, 16, 80);
    check_destination("column major 16x16 FLOAT32", VKD3D_LINEAR_ALGEBRA_MATRIX_LAYOUT_COLUMN_MAJOR,
            VKD3D_LINEAR_ALGEBRA_DATATYPE_FLOAT32, 16, 16, 0, true, 64, 1024);

    /* The two optimal layouts are laid out by row, as row major is. */
    check_destination("mul optimal 16x16 FLOAT16", VKD3D_LINEAR_ALGEBRA_MATRIX_LAYOUT_MUL_OPTIMAL,
            VKD3D_LINEAR_ALGEBRA_DATATYPE_FLOAT16, 16, 16, 0, true, 32, 512);
    check_destination("outer product optimal 2x8 FLOAT32",
            VKD3D_LINEAR_ALGEBRA_MATRIX_LAYOUT_OUTER_PRODUCT_OPTIMAL,
            VKD3D_LINEAR_ALGEBRA_DATATYPE_FLOAT32, 2, 8, 0, true, 32, 64);

    /* An optimal layout takes no stride from the caller. The specification documents DestStride for the
     * two major layouts alone, and its own conversion example passes zero because an optimal layout is
     * implementation dependent. So the implementation picks the stride whatever the caller left in the
     * field, and no caller value is refused for that reason. */
    check_destination("mul optimal ignores a wider caller stride",
            VKD3D_LINEAR_ALGEBRA_MATRIX_LAYOUT_MUL_OPTIMAL, VKD3D_LINEAR_ALGEBRA_DATATYPE_FLOAT16,
            16, 16, 64, true, 32, 512);
    check_destination("mul optimal ignores a caller stride below the minimum",
            VKD3D_LINEAR_ALGEBRA_MATRIX_LAYOUT_MUL_OPTIMAL, VKD3D_LINEAR_ALGEBRA_DATATYPE_FLOAT16,
            16, 16, 16, true, 32, 512);
    check_destination("mul optimal ignores a misaligned caller stride",
            VKD3D_LINEAR_ALGEBRA_MATRIX_LAYOUT_MUL_OPTIMAL, VKD3D_LINEAR_ALGEBRA_DATATYPE_FLOAT16,
            16, 16, 40, true, 32, 512);
    check_destination("outer product optimal ignores a wider caller stride",
            VKD3D_LINEAR_ALGEBRA_MATRIX_LAYOUT_OUTER_PRODUCT_OPTIMAL,
            VKD3D_LINEAR_ALGEBRA_DATATYPE_FLOAT32, 2, 8, 64, true, 32, 64);
    check_destination("outer product optimal ignores a misaligned caller stride",
            VKD3D_LINEAR_ALGEBRA_MATRIX_LAYOUT_OUTER_PRODUCT_OPTIMAL,
            VKD3D_LINEAR_ALGEBRA_DATATYPE_FLOAT32, 2, 8, 24, true, 32, 64);

    /* A stride the caller gives is kept when it is at least the minimum and a multiple of 16. */
    check_destination("row major with a wider caller stride",
            VKD3D_LINEAR_ALGEBRA_MATRIX_LAYOUT_ROW_MAJOR, VKD3D_LINEAR_ALGEBRA_DATATYPE_FLOAT16,
            16, 16, 64, true, 64, 1024);
    check_destination("row major with the minimum caller stride",
            VKD3D_LINEAR_ALGEBRA_MATRIX_LAYOUT_ROW_MAJOR, VKD3D_LINEAR_ALGEBRA_DATATYPE_FLOAT16,
            16, 16, 32, true, 32, 512);
    check_destination("row major refuses a stride below the minimum",
            VKD3D_LINEAR_ALGEBRA_MATRIX_LAYOUT_ROW_MAJOR, VKD3D_LINEAR_ALGEBRA_DATATYPE_FLOAT16,
            16, 16, 16, false, 0, 0);
    check_destination("row major refuses a misaligned stride",
            VKD3D_LINEAR_ALGEBRA_MATRIX_LAYOUT_ROW_MAJOR, VKD3D_LINEAR_ALGEBRA_DATATYPE_FLOAT16,
            16, 16, 40, false, 0, 0);

    /* Refusals. */
    check_destination("an unknown layout is refused", 4,
            VKD3D_LINEAR_ALGEBRA_DATATYPE_FLOAT16, 16, 16, 0, false, 0, 0);
    check_destination("datatype NONE is refused", VKD3D_LINEAR_ALGEBRA_MATRIX_LAYOUT_ROW_MAJOR,
            VKD3D_LINEAR_ALGEBRA_DATATYPE_NONE, 16, 16, 0, false, 0, 0);
    check_destination("zero rows are refused", VKD3D_LINEAR_ALGEBRA_MATRIX_LAYOUT_ROW_MAJOR,
            VKD3D_LINEAR_ALGEBRA_DATATYPE_FLOAT16, 0, 16, 0, false, 0, 0);
    check_destination("zero columns are refused", VKD3D_LINEAR_ALGEBRA_MATRIX_LAYOUT_ROW_MAJOR,
            VKD3D_LINEAR_ALGEBRA_DATATYPE_FLOAT16, 16, 0, 0, false, 0, 0);

    /* A shape that would leave 32 bits is refused, not wrapped. */
    check_destination("a row wider than 32 bits is refused", VKD3D_LINEAR_ALGEBRA_MATRIX_LAYOUT_ROW_MAJOR,
            VKD3D_LINEAR_ALGEBRA_DATATYPE_FLOAT32, 2, 0x40000000u, 0, false, 0, 0);
    check_destination("a matrix larger than 32 bits is refused",
            VKD3D_LINEAR_ALGEBRA_MATRIX_LAYOUT_ROW_MAJOR, VKD3D_LINEAR_ALGEBRA_DATATYPE_FLOAT32,
            0x10000000u, 16, 0, false, 0, 0);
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

/* The layout header mirrors the IDL values rather than including the generated header, so the two must
 * agree. */
static void test_layout_constants_mirror_the_idl(void)
{
    check_uint("mirrored datatype NONE", VKD3D_LINEAR_ALGEBRA_DATATYPE_NONE,
            D3D12_LINEAR_ALGEBRA_DATATYPE_NONE);
    check_uint("mirrored datatype SINT16", VKD3D_LINEAR_ALGEBRA_DATATYPE_SINT16,
            D3D12_LINEAR_ALGEBRA_DATATYPE_SINT16);
    check_uint("mirrored datatype UINT16", VKD3D_LINEAR_ALGEBRA_DATATYPE_UINT16,
            D3D12_LINEAR_ALGEBRA_DATATYPE_UINT16);
    check_uint("mirrored datatype SINT32", VKD3D_LINEAR_ALGEBRA_DATATYPE_SINT32,
            D3D12_LINEAR_ALGEBRA_DATATYPE_SINT32);
    check_uint("mirrored datatype UINT32", VKD3D_LINEAR_ALGEBRA_DATATYPE_UINT32,
            D3D12_LINEAR_ALGEBRA_DATATYPE_UINT32);
    check_uint("mirrored datatype FLOAT16", VKD3D_LINEAR_ALGEBRA_DATATYPE_FLOAT16,
            D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT16);
    check_uint("mirrored datatype FLOAT32", VKD3D_LINEAR_ALGEBRA_DATATYPE_FLOAT32,
            D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT32);
    check_uint("mirrored datatype SINT8", VKD3D_LINEAR_ALGEBRA_DATATYPE_SINT8,
            D3D12_LINEAR_ALGEBRA_DATATYPE_SINT8);
    check_uint("mirrored datatype UINT8", VKD3D_LINEAR_ALGEBRA_DATATYPE_UINT8,
            D3D12_LINEAR_ALGEBRA_DATATYPE_UINT8);
    check_uint("mirrored datatype FLOAT8_E4M3FN", VKD3D_LINEAR_ALGEBRA_DATATYPE_FLOAT8_E4M3FN,
            D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT8_E4M3FN);
    check_uint("mirrored datatype FLOAT8_E5M2", VKD3D_LINEAR_ALGEBRA_DATATYPE_FLOAT8_E5M2,
            D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT8_E5M2);
    check_uint("mirrored datatype BFLOAT16", VKD3D_LINEAR_ALGEBRA_DATATYPE_BFLOAT16,
            D3D12_LINEAR_ALGEBRA_DATATYPE_BFLOAT16);
    check_uint("mirrored layout ROW_MAJOR", VKD3D_LINEAR_ALGEBRA_MATRIX_LAYOUT_ROW_MAJOR,
            D3D12_LINEAR_ALGEBRA_MATRIX_LAYOUT_ROW_MAJOR);
    check_uint("mirrored layout COLUMN_MAJOR", VKD3D_LINEAR_ALGEBRA_MATRIX_LAYOUT_COLUMN_MAJOR,
            D3D12_LINEAR_ALGEBRA_MATRIX_LAYOUT_COLUMN_MAJOR);
    check_uint("mirrored layout MUL_OPTIMAL", VKD3D_LINEAR_ALGEBRA_MATRIX_LAYOUT_MUL_OPTIMAL,
            D3D12_LINEAR_ALGEBRA_MATRIX_LAYOUT_MUL_OPTIMAL);
    check_uint("mirrored layout OUTER_PRODUCT_OPTIMAL",
            VKD3D_LINEAR_ALGEBRA_MATRIX_LAYOUT_OUTER_PRODUCT_OPTIMAL,
            D3D12_LINEAR_ALGEBRA_MATRIX_LAYOUT_OUTER_PRODUCT_OPTIMAL);
}

/* Which barrier sync scopes the engine maps to the Vulkan compute shader stage, the matrix conversion
 * among them. The barrier mapping in command.c needs a command list, so the rule itself is a predicate
 * in a header; this pins the predicate and the three constants it mirrors. */
static void test_barrier_sync_compute_scopes(void)
{
    check_uint("mirrored sync COMPUTE_SHADING", VKD3D_BARRIER_SYNC_COMPUTE_SHADING,
            D3D12_BARRIER_SYNC_COMPUTE_SHADING);
    check_uint("mirrored sync CLEAR_UNORDERED_ACCESS_VIEW", VKD3D_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW,
            D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW);
    check_uint("mirrored sync CONVERT_LINEAR_ALGEBRA_MATRIX", VKD3D_BARRIER_SYNC_CONVERT_LINEAR_ALGEBRA_MATRIX,
            D3D12_BARRIER_SYNC_CONVERT_LINEAR_ALGEBRA_MATRIX);

    check_bool("compute shading is compute work",
            vkd3d_barrier_sync_covers_compute(D3D12_BARRIER_SYNC_COMPUTE_SHADING), true);
    check_bool("a UAV clear is compute work",
            vkd3d_barrier_sync_covers_compute(D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW), true);
    check_bool("the matrix conversion is compute work",
            vkd3d_barrier_sync_covers_compute(D3D12_BARRIER_SYNC_CONVERT_LINEAR_ALGEBRA_MATRIX), true);
    check_bool("the matrix conversion beside a graphics scope is still compute work",
            vkd3d_barrier_sync_covers_compute(D3D12_BARRIER_SYNC_RENDER_TARGET |
                    D3D12_BARRIER_SYNC_CONVERT_LINEAR_ALGEBRA_MATRIX), true);

    check_bool("no scope is no compute work",
            vkd3d_barrier_sync_covers_compute(D3D12_BARRIER_SYNC_NONE), false);
    check_bool("a copy is no compute work",
            vkd3d_barrier_sync_covers_compute(D3D12_BARRIER_SYNC_COPY), false);
    check_bool("pixel shading is no compute work",
            vkd3d_barrier_sync_covers_compute(D3D12_BARRIER_SYNC_PIXEL_SHADING), false);
    check_bool("a render target is no compute work",
            vkd3d_barrier_sync_covers_compute(D3D12_BARRIER_SYNC_RENDER_TARGET), false);
}

/* The FSR4 / AGS WMMA gate, exactly as vkd3d_init_device_caps() applies it: the same function, not a
 * copy of its list. A device that misses the minimum loses every cooperative matrix feature bit, so
 * anything after the gate sees a device without cooperative matrix at all. The tier predicate reads
 * those post-gate bits, which is why the profiles below must pass through this and not set the bits
 * directly. */
static bool apply_wmma_gate(struct d3d12_device *device)
{
    return vkd3d_physical_device_info_apply_wmma_gate(&device->device_info, &device->vk_info);
}

/* Every cooperative matrix feature bit and extension flag the gate decides over, set at once. The
 * capabilities are not touched: the caller fills them with a profile that passes or fails the gate. */
static void set_every_cooperative_matrix_feature(struct d3d12_device *device)
{
    struct vkd3d_physical_device_info *info = &device->device_info;

    info->cooperative_matrix_features.cooperativeMatrix = VK_TRUE;
    info->cooperative_matrix_features.cooperativeMatrixRobustBufferAccess = VK_TRUE;
    info->shader_float8_features.shaderFloat8 = VK_TRUE;
    info->shader_float8_features.shaderFloat8CooperativeMatrix = VK_TRUE;
    info->cooperative_matrix2_features_nv.cooperativeMatrixBlockLoads = VK_TRUE;
    info->cooperative_matrix2_features_nv.cooperativeMatrixConversions = VK_TRUE;
    info->cooperative_matrix2_features_nv.cooperativeMatrixFlexibleDimensions = VK_TRUE;
    info->cooperative_matrix2_features_nv.cooperativeMatrixPerElementOperations = VK_TRUE;
    info->cooperative_matrix2_features_nv.cooperativeMatrixReductions = VK_TRUE;
    info->cooperative_matrix2_features_nv.cooperativeMatrixTensorAddressing = VK_TRUE;
    info->cooperative_matrix2_features_nv.cooperativeMatrixWorkgroupScope = VK_TRUE;
    info->cooperative_matrix_maintenance1_features.cooperativeMatrixConversions = VK_TRUE;
    info->cooperative_matrix_maintenance1_features.cooperativeMatrixPerElementOperations = VK_TRUE;
    info->cooperative_matrix_maintenance1_features.cooperativeMatrixProperties2 = VK_TRUE;
    info->cooperative_matrix_maintenance1_features.cooperativeMatrixReductions = VK_TRUE;
    info->cooperative_matrix_maintenance1_features.cooperativeMatrixGetCoordinate = VK_TRUE;
    info->shader_bfloat16_features.shaderBFloat16CooperativeMatrix = VK_TRUE;
    device->vk_info.KHR_cooperative_matrix = true;
    device->vk_info.EXT_shader_float8 = true;
    device->vk_info.NV_cooperative_matrix2 = true;
    device->vk_info.EXT_cooperative_matrix_maintenance1 = true;
}

/* Each field the gate decides over, by name. One call per verdict: after a refusal every field is
 * false, after a pass every field keeps the value the device reported. A field dropped from the
 * engine's list fails here under its own name. */
static void check_every_cooperative_matrix_feature(const char *verdict, const struct d3d12_device *device,
        bool expected)
{
    const struct vkd3d_physical_device_info *info = &device->device_info;
    char name[160];

#define CHECK_FEATURE(text, value) \
    do { \
        snprintf(name, sizeof(name), "%s %s", verdict, (text)); \
        check_bool(name, (value) != 0, expected); \
    } while (0)

    CHECK_FEATURE("cooperativeMatrix", info->cooperative_matrix_features.cooperativeMatrix);
    CHECK_FEATURE("cooperativeMatrixRobustBufferAccess",
            info->cooperative_matrix_features.cooperativeMatrixRobustBufferAccess);
    CHECK_FEATURE("shaderFloat8", info->shader_float8_features.shaderFloat8);
    CHECK_FEATURE("shaderFloat8CooperativeMatrix", info->shader_float8_features.shaderFloat8CooperativeMatrix);
    CHECK_FEATURE("NV cooperativeMatrixBlockLoads",
            info->cooperative_matrix2_features_nv.cooperativeMatrixBlockLoads);
    CHECK_FEATURE("NV cooperativeMatrixConversions",
            info->cooperative_matrix2_features_nv.cooperativeMatrixConversions);
    CHECK_FEATURE("NV cooperativeMatrixFlexibleDimensions",
            info->cooperative_matrix2_features_nv.cooperativeMatrixFlexibleDimensions);
    CHECK_FEATURE("NV cooperativeMatrixPerElementOperations",
            info->cooperative_matrix2_features_nv.cooperativeMatrixPerElementOperations);
    CHECK_FEATURE("NV cooperativeMatrixReductions",
            info->cooperative_matrix2_features_nv.cooperativeMatrixReductions);
    CHECK_FEATURE("NV cooperativeMatrixTensorAddressing",
            info->cooperative_matrix2_features_nv.cooperativeMatrixTensorAddressing);
    CHECK_FEATURE("NV cooperativeMatrixWorkgroupScope",
            info->cooperative_matrix2_features_nv.cooperativeMatrixWorkgroupScope);
    CHECK_FEATURE("maintenance1 cooperativeMatrixConversions",
            info->cooperative_matrix_maintenance1_features.cooperativeMatrixConversions);
    CHECK_FEATURE("maintenance1 cooperativeMatrixPerElementOperations",
            info->cooperative_matrix_maintenance1_features.cooperativeMatrixPerElementOperations);
    CHECK_FEATURE("maintenance1 cooperativeMatrixProperties2",
            info->cooperative_matrix_maintenance1_features.cooperativeMatrixProperties2);
    CHECK_FEATURE("maintenance1 cooperativeMatrixReductions",
            info->cooperative_matrix_maintenance1_features.cooperativeMatrixReductions);
    CHECK_FEATURE("maintenance1 cooperativeMatrixGetCoordinate",
            info->cooperative_matrix_maintenance1_features.cooperativeMatrixGetCoordinate);
    CHECK_FEATURE("shaderBFloat16CooperativeMatrix",
            info->shader_bfloat16_features.shaderBFloat16CooperativeMatrix);
    CHECK_FEATURE("KHR_cooperative_matrix", device->vk_info.KHR_cooperative_matrix);
    CHECK_FEATURE("EXT_shader_float8", device->vk_info.EXT_shader_float8);
    CHECK_FEATURE("NV_cooperative_matrix2", device->vk_info.NV_cooperative_matrix2);
    CHECK_FEATURE("EXT_cooperative_matrix_maintenance1",
            device->vk_info.EXT_cooperative_matrix_maintenance1);

#undef CHECK_FEATURE
}

/* The gate's effect on a device, which is what every consumer after it reads.
 * A device without cooperative matrix or with a failed property query clears every cooperative
 * matrix feature and extension; a device with cooperative matrix but without native FP8 keeps
 * VK_KHR_cooperative_matrix and maintenance1 for Linear Algebra while leaving fsr4_wmma_supported
 * false and EXT_shader_float8 cleared. */
static void test_wmma_gate_clear_list(void)
{
    struct d3d12_device *device;

    if (!(device = vkd3d_calloc(1, sizeof(*device))))
    {
        check_bool("allocate the mock device", false, true);
        return;
    }

    /* Cooperative matrix declared, failed/empty capability cache: the gate refuses the device. */
    device->device_info.vulkan_1_2_properties.driverID = VK_DRIVER_ID_MESA_RADV;
    set_every_cooperative_matrix_feature(device);
    check_bool("a device with no capability entry fails the gate", apply_wmma_gate(device), false);
    check_every_cooperative_matrix_feature("a refused device clears", device, false);
    check_bool("a refused device clears fsr4_wmma_supported", device->device_info.fsr4_wmma_supported, false);

    /* The same bits on a part that meets the native FP8 minimum: keeps every feature and enables FSR4. */
    memset(device, 0, sizeof(*device));
    device->device_info.vulkan_1_2_properties.driverID = VK_DRIVER_ID_MESA_RADV;
    profile_wmma_with_fp8(&device->device_info.cooperative_matrix_caps, true);
    set_every_cooperative_matrix_feature(device);
    check_bool("a device with native FP8 passes the gate", apply_wmma_gate(device), true);
    check_every_cooperative_matrix_feature("a passing device keeps", device, true);
    check_bool("a device with native FP8 enables fsr4_wmma_supported",
            device->device_info.fsr4_wmma_supported, true);

    /* RDNA3 / GFX11 profile without native FP8: keeps VK_KHR_cooperative_matrix & maintenance1 for
     * Linear Algebra, clears EXT_shader_float8, and leaves fsr4_wmma_supported false. */
    memset(device, 0, sizeof(*device));
    device->device_info.vulkan_1_2_properties.driverID = VK_DRIVER_ID_MESA_RADV;
    profile_wmma_without_fp8(&device->device_info.cooperative_matrix_caps);
    set_every_cooperative_matrix_feature(device);
    device->device_info.shader_float8_features.shaderFloat8CooperativeMatrix = VK_FALSE;
    check_bool("a device without native FP8 keeps cooperative matrix", apply_wmma_gate(device), true);
    check_bool("a device without native FP8 keeps cooperativeMatrix",
            device->device_info.cooperative_matrix_features.cooperativeMatrix == VK_TRUE, true);
    check_bool("a device without native FP8 keeps KHR_cooperative_matrix",
            device->vk_info.KHR_cooperative_matrix, true);
    check_bool("a device without native FP8 keeps maintenance1 conversions",
            device->device_info.cooperative_matrix_maintenance1_features.cooperativeMatrixConversions == VK_TRUE, true);
    check_bool("a device without native FP8 clears EXT_shader_float8",
            device->vk_info.EXT_shader_float8, false);
    check_bool("a device without native FP8 clears shaderFloat8",
            device->device_info.shader_float8_features.shaderFloat8 == VK_TRUE, false);
#ifndef VKD3D_ENABLE_EXTENDED_EMULATION
    check_bool("a device without native FP8 leaves fsr4_wmma_supported false",
            device->device_info.fsr4_wmma_supported, false);
#endif

    /* The extension taken away before the gate runs, which is what VKD3D_DISABLE_EXTENSIONS does:
     * cooperativeMatrix reads false while bfloat16 and float8 extensions keep their cooperative
     * matrix bits. Those bits must go as well. */
    memset(device, 0, sizeof(*device));
    device->device_info.vulkan_1_2_properties.driverID = VK_DRIVER_ID_MESA_RADV;
    profile_wmma_with_fp8(&device->device_info.cooperative_matrix_caps, true);
    set_every_cooperative_matrix_feature(device);
    device->device_info.cooperative_matrix_features.cooperativeMatrix = VK_FALSE;
    device->vk_info.KHR_cooperative_matrix = false;
    check_bool("a device without the extension fails the gate", apply_wmma_gate(device), false);
    check_every_cooperative_matrix_feature("a device without the extension clears", device, false);
    check_bool("a device without the extension clears fsr4_wmma_supported",
            device->device_info.fsr4_wmma_supported, false);

    vkd3d_free(device);
}

/* A synthetic per-IP profile: only the fields the tier reads. No PCI id and no device name is ever
 * set, because nothing in the decision looks at one. The driver id is AMD, which is what the gate's
 * 8-bit accumulator allowance needs. */
static void init_mock_device(struct d3d12_device *device, bool coopmat, bool maintenance1_conversions,
        bool maintenance1_get_coordinate, bool long_vector, bool atomic_float_add, bool native_fp8,
        bool native_bfloat16)
{
    struct vkd3d_cooperative_matrix_caps *caps = &device->device_info.cooperative_matrix_caps;

    memset(device, 0, sizeof(*device));
    device->d3d12_caps.max_shader_model = D3D_SHADER_MODEL_6_10;
    device->device_info.vulkan_1_2_properties.driverID = VK_DRIVER_ID_MESA_RADV;
    device->device_info.vulkan_1_2_features.shaderFloat16 = VK_TRUE;
    device->device_info.features2.features.shaderInt16 = VK_TRUE;
    device->device_info.vulkan_1_1_features.storageBuffer16BitAccess = VK_TRUE;

    device->device_info.cooperative_matrix_features.cooperativeMatrix = coopmat ? VK_TRUE : VK_FALSE;
    device->device_info.cooperative_matrix_maintenance1_features.cooperativeMatrixConversions =
            maintenance1_conversions ? VK_TRUE : VK_FALSE;
    device->device_info.cooperative_matrix_maintenance1_features.cooperativeMatrixGetCoordinate =
            maintenance1_get_coordinate ? VK_TRUE : VK_FALSE;
    device->device_info.long_vector_features.longVector = long_vector ? VK_TRUE : VK_FALSE;
    device->device_info.shader_atomic_float_features.shaderBufferFloat32AtomicAdd =
            atomic_float_add ? VK_TRUE : VK_FALSE;
    device->device_info.shader_atomic_float_features.shaderSharedFloat32AtomicAdd =
            atomic_float_add ? VK_TRUE : VK_FALSE;
    device->device_info.vulkan_1_3_features.shaderIntegerDotProduct = coopmat ? VK_TRUE : VK_FALSE;
    device->device_info.shader_mixed_float_dot_product_features.shaderMixedFloatDotProductFloat16AccFloat16 =
            coopmat ? VK_TRUE : VK_FALSE;
    device->device_info.shader_mixed_float_dot_product_features.shaderMixedFloatDotProductFloat16AccFloat32 =
            coopmat ? VK_TRUE : VK_FALSE;
    device->device_info.shader_float8_features.shaderFloat8 = native_fp8 ? VK_TRUE : VK_FALSE;
    device->device_info.shader_float8_features.shaderFloat8CooperativeMatrix =
            native_fp8 ? VK_TRUE : VK_FALSE;
    device->device_info.shader_bfloat16_features.shaderBFloat16Type = VK_TRUE;
    device->device_info.shader_bfloat16_features.shaderBFloat16CooperativeMatrix =
            native_bfloat16 ? VK_TRUE : VK_FALSE;
    device->vk_info.KHR_cooperative_matrix = coopmat;
    device->vk_info.EXT_cooperative_matrix_maintenance1 = coopmat;
    device->vk_info.EXT_shader_float8 = native_fp8;

    if (!coopmat)
        return;

    caps->supported = true;
    profile_wmma_without_fp8(caps);
    if (native_fp8)
    {
        add_multiply(caps, VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT, VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT,
                VK_COMPONENT_TYPE_FLOAT32_KHR);
    }
    if (native_bfloat16)
    {
        add_multiply(caps, VK_COMPONENT_TYPE_BFLOAT16_KHR, VK_COMPONENT_TYPE_BFLOAT16_KHR,
                VK_COMPONENT_TYPE_FLOAT32_KHR);
    }

    apply_wmma_gate(device);
}

/* GFX10 / gfx1013 and GFX10_3: no cooperative matrix of any kind. */
static void init_mock_device_gfx10(struct d3d12_device *device)
{
    init_mock_device(device, false, false, false, false, false, false, false);
}

/* GFX10 RADV profile (longVector + shared F32 atomic add + scalar BF16, no WMMA / no buffer F32 atomic add). */
static void init_mock_device_gfx10_radv(struct d3d12_device *device)
{
    init_mock_device(device, false, false, false, true, false, false, false);
    device->device_info.shader_atomic_float_features.shaderSharedFloat32AtomicAdd = VK_TRUE;
    device->device_info.shader_bfloat16_features.shaderBFloat16Type = VK_TRUE;
}

/* GFX11 and GFX11_5: everything but native FP8 and native BF16. In the shipped build this profile does
 * not survive the FSR4 WMMA gate, which is what test_tier_per_ip() pins. */
static void init_mock_device_gfx11(struct d3d12_device *device)
{
    init_mock_device(device, true, true, true, true, true, false, false);
}

/* GFX11_7: the above plus native FP8. */
static void init_mock_device_gfx11_7(struct d3d12_device *device)
{
    init_mock_device(device, true, true, true, true, true, true, false);
}

/* GFX12, GFX12_1 and GFX13: the above plus native BF16. */
static void init_mock_device_gfx12(struct d3d12_device *device)
{
    init_mock_device(device, true, true, true, true, true, true, true);
}

/* A part that enumerates its 8-bit integer multiplies at one shape of its own. Everything else stays
 * where a GFX11_7 class part has it, so that the FSR4 / AGS gate is satisfied and the only thing the
 * tier decision sees is the shape of the two rows Tier 1 requires.
 *
 * The 8-bit float rows stay at 16x16x16 on purpose: the gate reads the E4M3 multiply at that exact
 * shape, so a part whose float rows moved would lose cooperative matrix at the gate and never reach
 * the decision. Hardware that serves 8-bit integer matrices at a longer K than its float matrices is
 * the case this covers. */
static void init_mock_device_8bit_integer_shape(struct d3d12_device *device,
        uint32_t m, uint32_t n, uint32_t k)
{
    struct vkd3d_cooperative_matrix_caps *caps = &device->device_info.cooperative_matrix_caps;

    memset(device, 0, sizeof(*device));
    device->d3d12_caps.max_shader_model = D3D_SHADER_MODEL_6_10;
    device->device_info.vulkan_1_2_properties.driverID = VK_DRIVER_ID_MESA_RADV;
    device->device_info.vulkan_1_2_features.shaderFloat16 = VK_TRUE;
    device->device_info.features2.features.shaderInt16 = VK_TRUE;
    device->device_info.vulkan_1_1_features.storageBuffer16BitAccess = VK_TRUE;
    device->device_info.cooperative_matrix_features.cooperativeMatrix = VK_TRUE;
    device->device_info.cooperative_matrix_maintenance1_features.cooperativeMatrixConversions = VK_TRUE;
    device->device_info.cooperative_matrix_maintenance1_features.cooperativeMatrixGetCoordinate = VK_TRUE;
    device->device_info.long_vector_features.longVector = VK_TRUE;
    device->device_info.shader_atomic_float_features.shaderBufferFloat32AtomicAdd = VK_TRUE;
    device->device_info.shader_atomic_float_features.shaderSharedFloat32AtomicAdd = VK_TRUE;
    device->device_info.vulkan_1_3_features.shaderIntegerDotProduct = VK_TRUE;
    device->device_info.shader_mixed_float_dot_product_features.shaderMixedFloatDotProductFloat16AccFloat16 = VK_TRUE;
    device->device_info.shader_mixed_float_dot_product_features.shaderMixedFloatDotProductFloat16AccFloat32 = VK_TRUE;
    device->device_info.shader_float8_features.shaderFloat8CooperativeMatrix = VK_TRUE;

    vkd3d_cooperative_matrix_caps_reset(caps);
    caps->supported = true;
    caps->subgroup[VKD3D_COOPERATIVE_MATRIX_SUBGROUP_32].queried = true;
    caps->subgroup[VKD3D_COOPERATIVE_MATRIX_SUBGROUP_64].queried = true;

    add_multiply(caps, VK_COMPONENT_TYPE_FLOAT16_KHR, VK_COMPONENT_TYPE_FLOAT16_KHR,
            VK_COMPONENT_TYPE_FLOAT32_KHR);
    add_multiply(caps, VK_COMPONENT_TYPE_FLOAT16_KHR, VK_COMPONENT_TYPE_FLOAT16_KHR,
            VK_COMPONENT_TYPE_FLOAT16_KHR);
    add_multiply(caps, VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT, VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT,
            VK_COMPONENT_TYPE_FLOAT32_KHR);

    add_multiply_at(caps, VK_COMPONENT_TYPE_UINT8_KHR, VK_COMPONENT_TYPE_UINT8_KHR,
            VK_COMPONENT_TYPE_SINT32_KHR, m, n, k);
    add_multiply_at(caps, VK_COMPONENT_TYPE_SINT8_KHR, VK_COMPONENT_TYPE_SINT8_KHR,
            VK_COMPONENT_TYPE_SINT32_KHR, m, n, k);

    apply_wmma_gate(device);
}

/* The shape the two required 8-bit rows are enumerated at.
 *
 * The specification guarantees one tile shape per type under Native Matrix Dimensions: at least one
 * reported shape has every component 16 or less for a type of 16 bits or more, and 32 elements or less
 * for an 8-bit type. An application shape is accepted when it is an integer multiple of a reported
 * shape in each dimension, and every component of a reported shape is a power of two. So the engine may
 * use a 32x32x32 matrix of an 8-bit type whenever the reported shape divides it, and the two required
 * rows must be read that way rather than at one fixed shape. */
static void test_tier_matrix_shapes(void)
{
    struct d3d12_device *device;

    if (!(device = vkd3d_calloc(1, sizeof(*device))))
    {
        check_bool("allocate the mock device", false, true);
        return;
    }

    /* The control: the shape RADV reports for every type. */
    init_mock_device_8bit_integer_shape(device, 16, 16, 16);
    check_bool("8-bit rows at 16x16x16 carry the capabilities",
            d3d12_device_supports_linear_algebra_vulkan_caps(device), true);

    /* The shape the specification guarantees for an 8-bit type. */
    init_mock_device_8bit_integer_shape(device, 32, 32, 32);
    check_bool("8-bit rows at 32x32x32 carry the capabilities",
            d3d12_device_supports_linear_algebra_vulkan_caps(device), true);

    /* Smaller than the engine's matrix, and a divisor of it in every dimension. */
    init_mock_device_8bit_integer_shape(device, 8, 8, 8);
    check_bool("8-bit rows at 8x8x8 carry the capabilities",
            d3d12_device_supports_linear_algebra_vulkan_caps(device), true);

    /* A shape that is not square. Every component divides 32, so the engine will be able to form the
     * matrix out of it. */
    init_mock_device_8bit_integer_shape(device, 32, 16, 32);
    check_bool("8-bit rows at 32x16x32 carry the capabilities",
            d3d12_device_supports_linear_algebra_vulkan_caps(device), true);

    /* Larger than the guaranteed shape in one dimension: no matrix of the guaranteed shape can be
     * formed out of it, and a conformant implementation reports a smaller shape as well. */
    init_mock_device_8bit_integer_shape(device, 32, 64, 32);
    check_bool("8-bit rows at 32x64x32 refuse the capabilities",
            d3d12_device_supports_linear_algebra_vulkan_caps(device), false);

    init_mock_device_8bit_integer_shape(device, 64, 64, 64);
    check_bool("8-bit rows at 64x64x64 refuse the capabilities",
            d3d12_device_supports_linear_algebra_vulkan_caps(device), false);

    /* A component that is not a power of two divides nothing the engine uses. */
    init_mock_device_8bit_integer_shape(device, 16, 24, 16);
    check_bool("8-bit rows at 16x24x16 refuse the capabilities",
            d3d12_device_supports_linear_algebra_vulkan_caps(device), false);

    /* The two records the cache keeps, read directly. The gate's record holds the one exact shape; the
     * other holds every shape the reported one divides. */
    {
        struct vkd3d_cooperative_matrix_caps caps;

        vkd3d_cooperative_matrix_caps_reset(&caps);
        add_multiply_at(&caps, VK_COMPONENT_TYPE_UINT8_KHR, VK_COMPONENT_TYPE_UINT8_KHR,
                VK_COMPONENT_TYPE_SINT32_KHR, 8, 8, 8);
        check_bool("an 8x8x8 entry is not an exact 16x16x16 multiply",
                vkd3d_cooperative_matrix_caps_has_multiply(&caps, VKD3D_COOPERATIVE_MATRIX_SUBGROUP_32,
                VKD3D_COOPERATIVE_MATRIX_COMPONENT_UINT8, VKD3D_COOPERATIVE_MATRIX_COMPONENT_UINT8,
                VKD3D_COOPERATIVE_MATRIX_COMPONENT_SINT32), false);
        check_bool("an 8x8x8 entry performs the multiply",
                vkd3d_cooperative_matrix_caps_performs_multiply(&caps, VKD3D_COOPERATIVE_MATRIX_SUBGROUP_32,
                VKD3D_COOPERATIVE_MATRIX_COMPONENT_UINT8, VKD3D_COOPERATIVE_MATRIX_COMPONENT_UINT8,
                VKD3D_COOPERATIVE_MATRIX_COMPONENT_SINT32), true);

        vkd3d_cooperative_matrix_caps_reset(&caps);
        add_multiply_at(&caps, VK_COMPONENT_TYPE_FLOAT16_KHR, VK_COMPONENT_TYPE_FLOAT16_KHR,
                VK_COMPONENT_TYPE_FLOAT16_KHR, 32, 32, 32);
        check_bool("a 32x32x32 entry does not perform a 16-bit multiply",
                vkd3d_cooperative_matrix_caps_performs_multiply(&caps, VKD3D_COOPERATIVE_MATRIX_SUBGROUP_32,
                VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT16, VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT16,
                VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT16), false);

        vkd3d_cooperative_matrix_caps_reset(&caps);
        add_multiply_at(&caps, VK_COMPONENT_TYPE_UINT8_KHR, VK_COMPONENT_TYPE_UINT8_KHR,
                VK_COMPONENT_TYPE_SINT32_KHR, 32, 32, 32);
        check_bool("a 32x32x32 entry performs an 8-bit multiply",
                vkd3d_cooperative_matrix_caps_performs_multiply(&caps, VKD3D_COOPERATIVE_MATRIX_SUBGROUP_32,
                VKD3D_COOPERATIVE_MATRIX_COMPONENT_UINT8, VKD3D_COOPERATIVE_MATRIX_COMPONENT_UINT8,
                VKD3D_COOPERATIVE_MATRIX_COMPONENT_SINT32), true);
    }

    /* The shape each type and each multiply is guaranteed at. */
    check_uint("shape size of SHAPE_16", vkd3d_cooperative_matrix_shape_size(
            VKD3D_COOPERATIVE_MATRIX_SHAPE_16), 16);
    check_uint("shape size of SHAPE_32", vkd3d_cooperative_matrix_shape_size(
            VKD3D_COOPERATIVE_MATRIX_SHAPE_32), 32);
    check_uint("FLOAT16 is guaranteed at 16", vkd3d_cooperative_matrix_component_shape(
            VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT16), VKD3D_COOPERATIVE_MATRIX_SHAPE_16);
    check_uint("FLOAT32 is guaranteed at 16", vkd3d_cooperative_matrix_component_shape(
            VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT32), VKD3D_COOPERATIVE_MATRIX_SHAPE_16);
    check_uint("SINT16 is guaranteed at 16", vkd3d_cooperative_matrix_component_shape(
            VKD3D_COOPERATIVE_MATRIX_COMPONENT_SINT16), VKD3D_COOPERATIVE_MATRIX_SHAPE_16);
    check_uint("UINT8 is guaranteed at 32", vkd3d_cooperative_matrix_component_shape(
            VKD3D_COOPERATIVE_MATRIX_COMPONENT_UINT8), VKD3D_COOPERATIVE_MATRIX_SHAPE_32);
    check_uint("SINT8 is guaranteed at 32", vkd3d_cooperative_matrix_component_shape(
            VKD3D_COOPERATIVE_MATRIX_COMPONENT_SINT8), VKD3D_COOPERATIVE_MATRIX_SHAPE_32);
    check_uint("FLOAT8_E4M3 is guaranteed at 32", vkd3d_cooperative_matrix_component_shape(
            VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT8_E4M3), VKD3D_COOPERATIVE_MATRIX_SHAPE_32);
    check_uint("FLOAT8_E5M2 is guaranteed at 32", vkd3d_cooperative_matrix_component_shape(
            VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT8_E5M2), VKD3D_COOPERATIVE_MATRIX_SHAPE_32);
    check_uint("an 8-bit input decides the shape of the multiply",
            vkd3d_cooperative_matrix_multiply_shape(VKD3D_COOPERATIVE_MATRIX_COMPONENT_UINT8,
            VKD3D_COOPERATIVE_MATRIX_COMPONENT_UINT8, VKD3D_COOPERATIVE_MATRIX_COMPONENT_SINT32),
            VKD3D_COOPERATIVE_MATRIX_SHAPE_32);
    check_uint("a 16-bit multiply stays at 16",
            vkd3d_cooperative_matrix_multiply_shape(VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT16,
            VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT16, VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT32),
            VKD3D_COOPERATIVE_MATRIX_SHAPE_16);
    check_uint("an 8-bit accumulator decides the shape as well",
            vkd3d_cooperative_matrix_multiply_shape(VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT8_E4M3,
            VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT8_E4M3, VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT8_E4M3),
            VKD3D_COOPERATIVE_MATRIX_SHAPE_32);

    /* The FSR4 gate is not loosened by any of this. It reads the 8-bit float multiply at exactly
     * 16x16x16, so a part that moved that row disables fsr4_wmma_supported while keeping cooperative
     * matrix available for Linear Algebra. */
    init_mock_device_gfx11_7(device);
    device->device_info.cooperative_matrix_caps.subgroup[VKD3D_COOPERATIVE_MATRIX_SUBGROUP_32]
            .mul_16x16x16[VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT8_E4M3]
            [VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT8_E4M3] = 0;
    apply_wmma_gate(device);
    check_bool("a part whose E4M3 row is not at 16x16x16 disables fsr4_wmma_supported",
            device->device_info.fsr4_wmma_supported, false);
    check_bool("a part whose E4M3 row is not at 16x16x16 still keeps cooperative matrix for Linear Algebra",
            !!device->device_info.cooperative_matrix_features.cooperativeMatrix, true);

    vkd3d_free(device);
}

static void test_tier_per_ip(void)
{
    struct d3d12_device *device;

    if (!(device = vkd3d_calloc(1, sizeof(*device))))
    {
        check_bool("allocate the mock device", false, true);
        return;
    }

    /* The Vulkan side of the decision, per profile. No part reaches it without passing the FSR4 WMMA
     * gate first, because the gate clears the feature bits the decision reads. */
    init_mock_device_gfx10(device);
    check_bool("GFX10 has no Linear Algebra Vulkan capabilities",
            d3d12_device_supports_linear_algebra_vulkan_caps(device), false);

    /* GFX11 and GFX11_5 serve no native FP8 cooperative matrix. With the FSR4 FP8 gate decoupled into
     * fsr4_wmma_supported, these parts keep VK_KHR_cooperative_matrix and carry Linear Algebra Tier 1.0
     * while FSR4 FP8 remains off. */
    init_mock_device_gfx11(device);
    check_bool("GFX11 keeps cooperative matrix through the decoupled gate",
            device->device_info.cooperative_matrix_features.cooperativeMatrix == VK_TRUE, true);
#ifndef VKD3D_ENABLE_EXTENDED_EMULATION
    check_bool("GFX11 leaves fsr4_wmma_supported false without native FP8",
            device->device_info.fsr4_wmma_supported, false);
#endif
    check_bool("GFX11 has the Linear Algebra Vulkan capabilities",
            d3d12_device_supports_linear_algebra_vulkan_caps(device), true);

    init_mock_device_gfx11_7(device);
    check_bool("GFX11_7 keeps cooperative matrix through the gate",
            device->device_info.cooperative_matrix_features.cooperativeMatrix == VK_TRUE, true);
    check_bool("GFX11_7 has the Linear Algebra Vulkan capabilities",
            d3d12_device_supports_linear_algebra_vulkan_caps(device), true);

    init_mock_device_gfx12(device);
    check_bool("GFX12 has the Linear Algebra Vulkan capabilities",
            d3d12_device_supports_linear_algebra_vulkan_caps(device), true);

    /* Each capability on its own is necessary. The profiles below carry native FP8 so that they pass
     * the gate, and the one dropped capability is the only reason for the answer. */
    init_mock_device(device, true, false, true, true, true, true, false);
    check_bool("no matrix conversions refuses the capabilities",
            d3d12_device_supports_linear_algebra_vulkan_caps(device), false);
    init_mock_device(device, true, true, false, true, true, true, false);
    check_bool("no get coordinate refuses the capabilities",
            d3d12_device_supports_linear_algebra_vulkan_caps(device), false);
    init_mock_device(device, true, true, true, false, true, true, false);
    check_bool("no long vector refuses the capabilities",
            d3d12_device_supports_linear_algebra_vulkan_caps(device), false);
    init_mock_device(device, true, true, true, true, false, true, false);
    check_bool("no float32 atomic add refuses the capabilities",
            d3d12_device_supports_linear_algebra_vulkan_caps(device), false);

    /* One atomic add of the pair is not enough. */
    init_mock_device_gfx11_7(device);
    device->device_info.shader_atomic_float_features.shaderSharedFloat32AtomicAdd = VK_FALSE;
    check_bool("no shared float32 atomic add refuses the capabilities",
            d3d12_device_supports_linear_algebra_vulkan_caps(device), false);
    init_mock_device_gfx11_7(device);
    device->device_info.shader_atomic_float_features.shaderBufferFloat32AtomicAdd = VK_FALSE;
    check_bool("no buffer float32 atomic add refuses the capabilities",
            d3d12_device_supports_linear_algebra_vulkan_caps(device), false);

    /* Hardware dot-product features for Thread Vector-Matrix are required for Tier 1.0. */
    init_mock_device_gfx11_7(device);
    device->device_info.vulkan_1_3_features.shaderIntegerDotProduct = VK_FALSE;
    check_bool("no shaderIntegerDotProduct refuses the capabilities",
            d3d12_device_supports_linear_algebra_vulkan_caps(device), false);
    check_uint("no shaderIntegerDotProduct drops tier to NOT_SUPPORTED",
            d3d12_device_determine_linear_algebra_tier(device),
            D3D12_LINEAR_ALGEBRA_TIER_NOT_SUPPORTED);

    init_mock_device_gfx11_7(device);
    device->device_info.shader_mixed_float_dot_product_features.shaderMixedFloatDotProductFloat16AccFloat16 =
            VK_FALSE;
    check_bool("no shaderMixedFloatDotProductFloat16AccFloat16 refuses the capabilities",
            d3d12_device_supports_linear_algebra_vulkan_caps(device), false);
    check_uint("no shaderMixedFloatDotProductFloat16AccFloat16 drops tier to NOT_SUPPORTED",
            d3d12_device_determine_linear_algebra_tier(device),
            D3D12_LINEAR_ALGEBRA_TIER_NOT_SUPPORTED);

    /* Shader Model 6.10 is the floor. */
    init_mock_device_gfx11_7(device);
    device->d3d12_caps.max_shader_model = D3D_SHADER_MODEL_6_9;
    check_bool("Shader Model 6.9 refuses the capabilities",
            d3d12_device_supports_linear_algebra_vulkan_caps(device), false);

    /* The multiplies the decision requires, each dropped from the cache after the gate has run, so that
     * the cache is the only thing that differs.
     *
     * The Tier 1 table of the Linear Algebra specification requires two of them natively for wave scope
     * matrix by matrix work: UInt8 by UInt8 into SInt32, and SInt8 by SInt8 into SInt32. The accumulator
     * of the unsigned row is signed in both, which is the row to test. Fp16 by Fp16 into Fp16 is the
     * third row of that table and is optional natively, but an implementation must still accept it; this
     * engine has no path that emulates a matrix multiply, so it requires that row natively too and says
     * so. Fp16 into Fp32 is in no row of the table and is not required.
     *
     * These checks are of the predicate alone. The FSR4 / AGS WMMA gate runs before it and demands Fp16
     * by Fp16 into Fp32 of its own, and clears the cooperative matrix features when a device does not
     * serve it. An implementation without that multiply is therefore still refused by the engine,
     * through the gate, and the Fp16 into Fp32 check below describes what this predicate answers once
     * the gate is split from the cache. The two 8-bit rows have no such second gate: the official
     * build asks the gate for an E4M3 multiply, not for an 8-bit integer one. */
    init_mock_device_gfx11_7(device);
    drop_multiply(&device->device_info.cooperative_matrix_caps, VKD3D_COOPERATIVE_MATRIX_COMPONENT_UINT8,
            VKD3D_COOPERATIVE_MATRIX_COMPONENT_UINT8, VKD3D_COOPERATIVE_MATRIX_COMPONENT_SINT32);
    check_bool("U8 into U32 without U8 into S32 refuses the capabilities",
            d3d12_device_supports_linear_algebra_vulkan_caps(device), false);

    init_mock_device_gfx11_7(device);
    drop_multiply(&device->device_info.cooperative_matrix_caps, VKD3D_COOPERATIVE_MATRIX_COMPONENT_UINT8,
            VKD3D_COOPERATIVE_MATRIX_COMPONENT_UINT8, VKD3D_COOPERATIVE_MATRIX_COMPONENT_UINT32);
    check_bool("U8 into S32 without U8 into U32 keeps the capabilities",
            d3d12_device_supports_linear_algebra_vulkan_caps(device), true);

    init_mock_device_gfx11_7(device);
    drop_multiply_inputs(&device->device_info.cooperative_matrix_caps,
            VKD3D_COOPERATIVE_MATRIX_COMPONENT_UINT8, VKD3D_COOPERATIVE_MATRIX_COMPONENT_UINT8);
    check_bool("no unsigned 8-bit multiply at all refuses the capabilities",
            d3d12_device_supports_linear_algebra_vulkan_caps(device), false);

    init_mock_device_gfx11_7(device);
    drop_multiply_inputs(&device->device_info.cooperative_matrix_caps,
            VKD3D_COOPERATIVE_MATRIX_COMPONENT_SINT8, VKD3D_COOPERATIVE_MATRIX_COMPONENT_SINT8);
    check_bool("no S8 into S32 multiply refuses the capabilities",
            d3d12_device_supports_linear_algebra_vulkan_caps(device), false);

    /* Fp16 into Fp32 is not a row of the table, so a part without it still carries the capabilities. */
    init_mock_device_gfx11_7(device);
    drop_multiply(&device->device_info.cooperative_matrix_caps, VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT16,
            VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT16, VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT32);
    check_bool("no F16 into F32 multiply keeps the capabilities",
            d3d12_device_supports_linear_algebra_vulkan_caps(device), true);

    /* Fp16 into Fp16 is a row of the table, and this engine cannot emulate it. */
    init_mock_device_gfx11_7(device);
    drop_multiply(&device->device_info.cooperative_matrix_caps, VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT16,
            VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT16, VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT16);
    check_bool("no F16 into F16 multiply refuses the capabilities",
            d3d12_device_supports_linear_algebra_vulkan_caps(device), false);

    /* The tier itself: linked dxil-spirv now implements DXIL 322..342 and reports true. */
    check_bool("linked dxil-spirv reports Linear Algebra translation support",
            vkd3d_shader_supports_linear_algebra_translation(), true);

    /* Fail-closed when the translator reports false, even on a full HW-WMMA GPU. */
    init_mock_device_gfx12(device);
    check_uint("GFX12 tier fails closed when translator reports false",
            d3d12_device_determine_linear_algebra_tier_with_translator(device, false),
            D3D12_LINEAR_ALGEBRA_TIER_NOT_SUPPORTED);

    /* Default config (emu=0): non-WMMA GPUs stay NOT_SUPPORTED; HW-WMMA GPUs get TIER_1_0. */
    init_mock_device_gfx10(device);
    check_uint("GFX10 tier (emu=0)", d3d12_device_determine_linear_algebra_tier(device),
            D3D12_LINEAR_ALGEBRA_TIER_NOT_SUPPORTED);
    init_mock_device_gfx10_radv(device);
    check_bool("GFX10 RADV has no Linear Algebra Vulkan capabilities",
            d3d12_device_supports_linear_algebra_vulkan_caps(device), false);
    check_bool("GFX10 RADV has no emu capabilities when emu=0",
            d3d12_device_supports_linear_algebra_emu_caps(device), false);
    check_uint("GFX10 RADV tier (emu=0)", d3d12_device_determine_linear_algebra_tier(device),
            D3D12_LINEAR_ALGEBRA_TIER_NOT_SUPPORTED);

    init_mock_device_gfx11(device);
    check_uint("GFX11 tier promotes to TIER_1_0 without native FP8",
            d3d12_device_determine_linear_algebra_tier(device),
            D3D12_LINEAR_ALGEBRA_TIER_1_0);
    init_mock_device_gfx11_7(device);
    check_uint("GFX11_7 tier promotes to TIER_1_0", d3d12_device_determine_linear_algebra_tier(device),
            D3D12_LINEAR_ALGEBRA_TIER_1_0);
    init_mock_device_gfx12(device);
    check_uint("GFX12 tier promotes to TIER_1_0", d3d12_device_determine_linear_algebra_tier(device),
            D3D12_LINEAR_ALGEBRA_TIER_1_0);

    /* Explicit opt-in emulation toggle (VKD3D_CONFIG=linear_algebra_emu / BC250_LINEAR_ALGEBRA_EMU=1). */
    vkd3d_config_flag_global_add(VKD3D_CONFIG_FLAG(LINEAR_ALGEBRA_EMU));

    /* On GPUs with hardware Linear Algebra caps (GFX11), linear_algebra_emu has zero effect. */
    init_mock_device_gfx11(device);
    check_bool("GFX11 emu predicate stays false even when emu=1",
            d3d12_device_supports_linear_algebra_emu_caps(device), false);

    init_mock_device_gfx10_radv(device);
    check_bool("GFX10 RADV Vulkan predicate stays false even when emu=1",
            d3d12_device_supports_linear_algebra_vulkan_caps(device), false);
    check_bool("GFX10 RADV emu predicate turns on when emu=1",
            d3d12_device_supports_linear_algebra_emu_caps(device), true);
    check_uint("GFX10 RADV tier promotes to TIER_1_0 when emu=1",
            d3d12_device_determine_linear_algebra_tier(device),
            D3D12_LINEAR_ALGEBRA_TIER_1_0);
    check_uint("GFX10 RADV tier fails closed when emu=1 and translator=false",
            d3d12_device_determine_linear_algebra_tier_with_translator(device, false),
            D3D12_LINEAR_ALGEBRA_TIER_NOT_SUPPORTED);

    /* Emulation still requires SM 6.10 and VK_EXT_shader_long_vector. */
    init_mock_device_gfx10(device);
    check_uint("GFX10 without longVector stays NOT_SUPPORTED even when emu=1",
            d3d12_device_determine_linear_algebra_tier(device),
            D3D12_LINEAR_ALGEBRA_TIER_NOT_SUPPORTED);
    init_mock_device_gfx10_radv(device);
    device->d3d12_caps.max_shader_model = D3D_SHADER_MODEL_6_9;
    check_uint("GFX10 RADV at SM 6.9 stays NOT_SUPPORTED even when emu=1",
            d3d12_device_determine_linear_algebra_tier(device),
            D3D12_LINEAR_ALGEBRA_TIER_NOT_SUPPORTED);

    vkd3d_config_flag_global_remove(VKD3D_CONFIG_FLAG(LINEAR_ALGEBRA_EMU));

    vkd3d_free(device);
}

static void test_feature_support(void)
{
    D3D12_FEATURE_DATA_LINEAR_ALGEBRA_MATRIX_OPERATION_SUPPORT support;
    D3D12_FEATURE_DATA_LINEAR_ALGEBRA_OPERATION_ENUMERATION enumeration;
    D3D12_FEATURE_DATA_LINEAR_ALGEBRA_SUPPORT tier;
    struct d3d12_device *device;
    unsigned int op;
    HRESULT hr;

    if (!(device = vkd3d_calloc(1, sizeof(*device))))
    {
        check_bool("allocate the mock device", false, true);
        return;
    }

    /* A part without Linear Algebra (GFX10, emu=0): every operation answers not supported / 0 entries. */
    init_mock_device_gfx10_radv(device);
    d3d12_device_caps_init_feature_linear_algebra_support(device);

    /* All three features are answered without a VkDevice, so QueryAdapterCaps answers them too. */
    check_bool("QueryAdapterCaps answers LINEAR_ALGEBRA_SUPPORT",
            vkd3d_adapter_caps_answers(D3D12_FEATURE_LINEAR_ALGEBRA_SUPPORT), true);
    check_bool("QueryAdapterCaps answers MATRIX_OPERATION_SUPPORT",
            vkd3d_adapter_caps_answers(D3D12_FEATURE_LINEAR_ALGEBRA_MATRIX_OPERATION_SUPPORT), true);
    check_bool("QueryAdapterCaps answers OPERATION_ENUMERATION",
            vkd3d_adapter_caps_answers(D3D12_FEATURE_LINEAR_ALGEBRA_OPERATION_ENUMERATION), true);

    memset(&tier, 0, sizeof(tier));
    hr = d3d12_device_check_feature_support(device, D3D12_FEATURE_LINEAR_ALGEBRA_SUPPORT,
            &tier, sizeof(tier));
    check_uint("feature 77 hr", (uint32_t)hr, (uint32_t)S_OK);
    check_uint("feature 77 tier", tier.LinearAlgebraTier, D3D12_LINEAR_ALGEBRA_TIER_NOT_SUPPORTED);

    /* Feature 78: every operation answers not supported, and an operation out of range is rejected. */
    for (op = 0; op <= D3D12_LINEAR_ALGEBRA_OPERATION_TYPE_ATOMIC_ACCUMULATE_STORE; op++)
    {
        memset(&support, 0xff, sizeof(support));
        support.OperationType = op;
        hr = d3d12_device_check_feature_support(device,
                D3D12_FEATURE_LINEAR_ALGEBRA_MATRIX_OPERATION_SUPPORT, &support, sizeof(support));
        check_uint("feature 78 hr", (uint32_t)hr, (uint32_t)S_OK);

        switch (op)
        {
            case D3D12_LINEAR_ALGEBRA_OPERATION_TYPE_MATRIX_CONSTRUCTION:
                check_uint("  construction is not supported",
                        (uint32_t)support.MatrixConstruction.Supported, 0);
                break;
            case D3D12_LINEAR_ALGEBRA_OPERATION_TYPE_WAVE_MATRIX_MULTIPLY:
                check_uint("  wave multiply has no support flags",
                        support.WaveMatrixMultiply.SupportFlags,
                        D3D12_LINEAR_ALGEBRA_MULTIPLICATION_SUPPORT_FLAG_NONE);
                break;
            case D3D12_LINEAR_ALGEBRA_OPERATION_TYPE_THREADGROUP_MATRIX_MULTIPLY:
                check_uint("  threadgroup multiply has no support flags",
                        support.ThreadGroupMatrixMultiply.SupportFlags,
                        D3D12_LINEAR_ALGEBRA_MULTIPLICATION_SUPPORT_FLAG_NONE);
                break;
            case D3D12_LINEAR_ALGEBRA_OPERATION_TYPE_THREAD_VECTOR_MATRIX_MULTIPLY:
                check_uint("  thread vector multiply has no support flags",
                        support.ThreadVectorMatrixMultiply.SupportFlags,
                        D3D12_LINEAR_ALGEBRA_MULTIPLICATION_SUPPORT_FLAG_NONE);
                break;
            case D3D12_LINEAR_ALGEBRA_OPERATION_TYPE_THREAD_OUTER_PRODUCT:
                check_uint("  outer product is not supported",
                        (uint32_t)support.ThreadOuterProductSupport.Supported, 0);
                break;
            case D3D12_LINEAR_ALGEBRA_OPERATION_TYPE_ATOMIC_ACCUMULATE_STORE:
                check_uint("  accumulate store into a buffer is not supported",
                        (uint32_t)support.AccumulateStore.RWByteAddressBufferSupported, 0);
                check_uint("  accumulate store into group shared is not supported",
                        (uint32_t)support.AccumulateStore.GroupSharedSupported, 0);
                break;
            default:
                break;
        }
    }

    memset(&support, 0, sizeof(support));
    support.OperationType = (D3D12_LINEAR_ALGEBRA_OPERATION_TYPE)6;
    hr = d3d12_device_check_feature_support(device,
            D3D12_FEATURE_LINEAR_ALGEBRA_MATRIX_OPERATION_SUPPORT, &support, sizeof(support));
    check_uint("feature 78 rejects operation 6", (uint32_t)hr, (uint32_t)E_INVALIDARG);

    /* The operation type is a C enum, which the Microsoft ABI makes a signed int. A value with the top
     * bit set must be refused, not read as a negative number below the first operation. */
    memset(&support, 0, sizeof(support));
    support.OperationType = (D3D12_LINEAR_ALGEBRA_OPERATION_TYPE)0xffffffffu;
    hr = d3d12_device_check_feature_support(device,
            D3D12_FEATURE_LINEAR_ALGEBRA_MATRIX_OPERATION_SUPPORT, &support, sizeof(support));
    check_uint("feature 78 rejects operation 0xffffffff", (uint32_t)hr, (uint32_t)E_INVALIDARG);

    memset(&support, 0, sizeof(support));
    support.OperationType = (D3D12_LINEAR_ALGEBRA_OPERATION_TYPE)0x80000000u;
    hr = d3d12_device_check_feature_support(device,
            D3D12_FEATURE_LINEAR_ALGEBRA_MATRIX_OPERATION_SUPPORT, &support, sizeof(support));
    check_uint("feature 78 rejects operation 0x80000000", (uint32_t)hr, (uint32_t)E_INVALIDARG);

    memset(&support, 0, sizeof(support));
    hr = d3d12_device_check_feature_support(device,
            D3D12_FEATURE_LINEAR_ALGEBRA_MATRIX_OPERATION_SUPPORT, &support, sizeof(support) - 1);
    check_uint("feature 78 rejects a short buffer", (uint32_t)hr, (uint32_t)E_INVALIDARG);

    /* Feature 80: every operation enumerates no entries, and the pointer is left alone. */
    for (op = 0; op <= D3D12_LINEAR_ALGEBRA_OPERATION_TYPE_ATOMIC_ACCUMULATE_STORE; op++)
    {
        memset(&enumeration, 0, sizeof(enumeration));
        enumeration.OperationType = op;
        enumeration.NumEntries = 123;
        hr = d3d12_device_check_feature_support(device,
                D3D12_FEATURE_LINEAR_ALGEBRA_OPERATION_ENUMERATION, &enumeration, sizeof(enumeration));
        check_uint("feature 80 hr", (uint32_t)hr, (uint32_t)S_OK);
        check_uint("  no entries", enumeration.NumEntries, 0);
    }

    memset(&enumeration, 0, sizeof(enumeration));
    enumeration.OperationType = (D3D12_LINEAR_ALGEBRA_OPERATION_TYPE)6;
    hr = d3d12_device_check_feature_support(device,
            D3D12_FEATURE_LINEAR_ALGEBRA_OPERATION_ENUMERATION, &enumeration, sizeof(enumeration));
    check_uint("feature 80 rejects operation 6", (uint32_t)hr, (uint32_t)E_INVALIDARG);

    memset(&enumeration, 0, sizeof(enumeration));
    enumeration.OperationType = (D3D12_LINEAR_ALGEBRA_OPERATION_TYPE)0xffffffffu;
    enumeration.NumEntries = 123;
    hr = d3d12_device_check_feature_support(device,
            D3D12_FEATURE_LINEAR_ALGEBRA_OPERATION_ENUMERATION, &enumeration, sizeof(enumeration));
    check_uint("feature 80 rejects operation 0xffffffff", (uint32_t)hr, (uint32_t)E_INVALIDARG);
    check_uint("  and writes no count", enumeration.NumEntries, 123);

    memset(&enumeration, 0, sizeof(enumeration));
    hr = d3d12_device_check_feature_support(device,
            D3D12_FEATURE_LINEAR_ALGEBRA_OPERATION_ENUMERATION, &enumeration, sizeof(enumeration) - 1);
    check_uint("feature 80 rejects a short buffer", (uint32_t)hr, (uint32_t)E_INVALIDARG);

    /* Feature 77/78/80 on a GFX11 (RDNA3, no native FP8, no BF16) HW-WMMA TIER_1_0 device. */
    init_mock_device_gfx11(device);
    d3d12_device_caps_init_feature_linear_algebra_support(device);

    memset(&tier, 0, sizeof(tier));
    hr = d3d12_device_check_feature_support(device, D3D12_FEATURE_LINEAR_ALGEBRA_SUPPORT,
            &tier, sizeof(tier));
    check_uint("GFX11 feature 77 hr", (uint32_t)hr, (uint32_t)S_OK);
    check_uint("GFX11 feature 77 tier", tier.LinearAlgebraTier, D3D12_LINEAR_ALGEBRA_TIER_1_0);

    {
        D3D12_LINEAR_ALGEBRA_WAVE_MATRIX_MULTIPLY_ENUMERATION_ENTRY muls[64];
        D3D12_LINEAR_ALGEBRA_THREAD_VECTOR_MATRIX_MULTIPLY_ENUMERATION_ENTRY tvs[128];
        unsigned int i;
        bool wave_transpose_clear = true;
        bool wave_i8_is_16 = false;
        bool wave_u8_is_16 = false;
        bool wave_f16_is_16 = false;
        bool saw_bf16 = false;
        bool saw_scalar_tv = false;
        bool saw_emulated_output = false;
        bool emulated_inputs_fp8_matrix_only = true;

        /* Op 1: Wave multiply on GFX11 */
        memset(&enumeration, 0, sizeof(enumeration));
        enumeration.OperationType = D3D12_LINEAR_ALGEBRA_OPERATION_TYPE_WAVE_MATRIX_MULTIPLY;
        hr = d3d12_device_check_feature_support(device,
                D3D12_FEATURE_LINEAR_ALGEBRA_OPERATION_ENUMERATION, &enumeration, sizeof(enumeration));
        check_uint("GFX11 op 1 count hr", (uint32_t)hr, (uint32_t)S_OK);
        check_bool("GFX11 op 1 enumerates >= 4 wave rows", enumeration.NumEntries >= 4 && enumeration.NumEntries <= 64, true);
        enumeration.WaveMatrixMultiply = muls;
        hr = d3d12_device_check_feature_support(device,
                D3D12_FEATURE_LINEAR_ALGEBRA_OPERATION_ENUMERATION, &enumeration, sizeof(enumeration));
        check_uint("GFX11 op 1 fill hr", (uint32_t)hr, (uint32_t)S_OK);

        for (i = 0; i < enumeration.NumEntries; i++)
        {
            if (muls[i].SupportFlags != D3D12_LINEAR_ALGEBRA_MULTIPLICATION_SUPPORT_FLAG_SUPPORTED)
                wave_transpose_clear = false;
            if (muls[i].MatrixAComponentType == D3D12_LINEAR_ALGEBRA_DATATYPE_BFLOAT16 ||
                    muls[i].MatrixBComponentType == D3D12_LINEAR_ALGEBRA_DATATYPE_BFLOAT16 ||
                    muls[i].AccumulatorComponentType == D3D12_LINEAR_ALGEBRA_DATATYPE_BFLOAT16)
                saw_bf16 = true;
            if (muls[i].MatrixAComponentType == D3D12_LINEAR_ALGEBRA_DATATYPE_SINT8 &&
                    muls[i].MatrixBComponentType == D3D12_LINEAR_ALGEBRA_DATATYPE_SINT8 &&
                    muls[i].AccumulatorComponentType == D3D12_LINEAR_ALGEBRA_DATATYPE_SINT32 &&
                    muls[i].Shape.M == 16 && muls[i].Shape.K == 16 && muls[i].Shape.N == 16)
                wave_i8_is_16 = true;
            if (muls[i].MatrixAComponentType == D3D12_LINEAR_ALGEBRA_DATATYPE_UINT8 &&
                    muls[i].MatrixBComponentType == D3D12_LINEAR_ALGEBRA_DATATYPE_UINT8 &&
                    muls[i].AccumulatorComponentType == D3D12_LINEAR_ALGEBRA_DATATYPE_SINT32 &&
                    muls[i].Shape.M == 16 && muls[i].Shape.K == 16 && muls[i].Shape.N == 16)
                wave_u8_is_16 = true;
            if (muls[i].MatrixAComponentType == D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT16 &&
                    muls[i].MatrixBComponentType == D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT16 &&
                    muls[i].AccumulatorComponentType == D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT16 &&
                    muls[i].Shape.M == 16 && muls[i].Shape.K == 16 && muls[i].Shape.N == 16)
                wave_f16_is_16 = true;
        }
        check_bool("GFX11 op 1 sets SUPPORTED only (TRANSPOSE clear)", wave_transpose_clear, true);
        check_bool("GFX11 op 1 native I8xI8->I32 shape is 16x16x16", wave_i8_is_16, true);
        check_bool("GFX11 op 1 native U8xU8->I32 shape is 16x16x16", wave_u8_is_16, true);
        check_bool("GFX11 op 1 native F16xF16->F16 shape is 16x16x16", wave_f16_is_16, true);
        check_bool("GFX11 op 1 excludes BFloat16", saw_bf16, false);

        /* WaveSize == 0, multiples of 16x16x16 accepted, sub-16 shapes rejected. */
        memset(&support, 0, sizeof(support));
        support.OperationType = D3D12_LINEAR_ALGEBRA_OPERATION_TYPE_WAVE_MATRIX_MULTIPLY;
        support.WaveMatrixMultiply.Inputs.WaveSize = 0;
        support.WaveMatrixMultiply.Inputs.MatrixAComponentType = D3D12_LINEAR_ALGEBRA_DATATYPE_SINT8;
        support.WaveMatrixMultiply.Inputs.MatrixBComponentType = D3D12_LINEAR_ALGEBRA_DATATYPE_SINT8;
        support.WaveMatrixMultiply.Inputs.AccumulatorComponentType = D3D12_LINEAR_ALGEBRA_DATATYPE_SINT32;
        support.WaveMatrixMultiply.Shape.M = 16;
        support.WaveMatrixMultiply.Shape.K = 16;
        support.WaveMatrixMultiply.Shape.N = 16;
        hr = d3d12_device_check_feature_support(device,
                D3D12_FEATURE_LINEAR_ALGEBRA_MATRIX_OPERATION_SUPPORT, &support, sizeof(support));
        check_uint("GFX11 WaveSize==0 16x16x16 I8 flags", support.WaveMatrixMultiply.SupportFlags,
                D3D12_LINEAR_ALGEBRA_MULTIPLICATION_SUPPORT_FLAG_SUPPORTED);

        support.WaveMatrixMultiply.Shape.M = 32;
        support.WaveMatrixMultiply.Shape.K = 32;
        support.WaveMatrixMultiply.Shape.N = 32;
        hr = d3d12_device_check_feature_support(device,
                D3D12_FEATURE_LINEAR_ALGEBRA_MATRIX_OPERATION_SUPPORT, &support, sizeof(support));
        check_uint("GFX11 WaveSize==0 32x32x32 I8 flags", support.WaveMatrixMultiply.SupportFlags,
                D3D12_LINEAR_ALGEBRA_MULTIPLICATION_SUPPORT_FLAG_SUPPORTED);

        support.WaveMatrixMultiply.Inputs.WaveSize = 64;
        support.WaveMatrixMultiply.Shape.M = 16;
        support.WaveMatrixMultiply.Shape.K = 32;
        support.WaveMatrixMultiply.Shape.N = 16;
        hr = d3d12_device_check_feature_support(device,
                D3D12_FEATURE_LINEAR_ALGEBRA_MATRIX_OPERATION_SUPPORT, &support, sizeof(support));
        check_uint("GFX11 Wave64 16x32x16 I8 flags", support.WaveMatrixMultiply.SupportFlags,
                D3D12_LINEAR_ALGEBRA_MULTIPLICATION_SUPPORT_FLAG_SUPPORTED);

        support.WaveMatrixMultiply.Shape.M = 8;
        support.WaveMatrixMultiply.Shape.K = 32;
        support.WaveMatrixMultiply.Shape.N = 16;
        hr = d3d12_device_check_feature_support(device,
                D3D12_FEATURE_LINEAR_ALGEBRA_MATRIX_OPERATION_SUPPORT, &support, sizeof(support));
        check_uint("GFX11 sub-16 8x32x16 rejected", support.WaveMatrixMultiply.SupportFlags,
                D3D12_LINEAR_ALGEBRA_MULTIPLICATION_SUPPORT_FLAG_NONE);

        support.WaveMatrixMultiply.Shape.M = 16;
        support.WaveMatrixMultiply.Shape.K = 16;
        support.WaveMatrixMultiply.Shape.N = 8;
        hr = d3d12_device_check_feature_support(device,
                D3D12_FEATURE_LINEAR_ALGEBRA_MATRIX_OPERATION_SUPPORT, &support, sizeof(support));
        check_uint("GFX11 sub-16 16x16x8 rejected", support.WaveMatrixMultiply.SupportFlags,
                D3D12_LINEAR_ALGEBRA_MULTIPLICATION_SUPPORT_FLAG_NONE);

        /* MatrixConstruction WaveSize==0 and sub-16 4x8 reject. */
        memset(&support, 0, sizeof(support));
        support.OperationType = D3D12_LINEAR_ALGEBRA_OPERATION_TYPE_MATRIX_CONSTRUCTION;
        support.MatrixConstruction.ComponentType = D3D12_LINEAR_ALGEBRA_DATATYPE_UINT8;
        support.MatrixConstruction.Use = D3D12_LINEAR_ALGEBRA_MATRIX_USE_A;
        support.MatrixConstruction.Scope = D3D12_LINEAR_ALGEBRA_MATRIX_SCOPE_WAVE;
        support.MatrixConstruction.WaveSize = 0;
        support.MatrixConstruction.Shape.M = 16;
        support.MatrixConstruction.Shape.N = 32;
        hr = d3d12_device_check_feature_support(device,
                D3D12_FEATURE_LINEAR_ALGEBRA_MATRIX_OPERATION_SUPPORT, &support, sizeof(support));
        check_bool("GFX11 construction WaveSize==0 16x32 U8 accepted",
                hr == S_OK && support.MatrixConstruction.Supported, true);

        support.MatrixConstruction.Shape.M = 4;
        support.MatrixConstruction.Shape.N = 8;
        hr = d3d12_device_check_feature_support(device,
                D3D12_FEATURE_LINEAR_ALGEBRA_MATRIX_OPERATION_SUPPORT, &support, sizeof(support));
        check_bool("GFX11 construction sub-16 4x8 rejected",
                hr == S_OK && !support.MatrixConstruction.Supported, true);

        /* Op 3: Thread Vector-Matrix on GFX11: zero scalar fallback rows, EMULATED_INPUTS on FP8 matrix only. */
        memset(&enumeration, 0, sizeof(enumeration));
        enumeration.OperationType = D3D12_LINEAR_ALGEBRA_OPERATION_TYPE_THREAD_VECTOR_MATRIX_MULTIPLY;
        hr = d3d12_device_check_feature_support(device,
                D3D12_FEATURE_LINEAR_ALGEBRA_OPERATION_ENUMERATION, &enumeration, sizeof(enumeration));
        check_uint("GFX11 op 3 count hr", (uint32_t)hr, (uint32_t)S_OK);
        check_bool("GFX11 op 3 enumerates hardware rows", enumeration.NumEntries > 0 && enumeration.NumEntries <= 128, true);
        enumeration.ThreadVectorMatrixMultiply = tvs;
        hr = d3d12_device_check_feature_support(device,
                D3D12_FEATURE_LINEAR_ALGEBRA_OPERATION_ENUMERATION, &enumeration, sizeof(enumeration));
        check_uint("GFX11 op 3 fill hr", (uint32_t)hr, (uint32_t)S_OK);

        for (i = 0; i < enumeration.NumEntries; i++)
        {
            D3D12_LINEAR_ALGEBRA_DATATYPE vi = tvs[i].VectorInputType;
            D3D12_LINEAR_ALGEBRA_DATATYPE mi = tvs[i].MatrixInputType;
            D3D12_LINEAR_ALGEBRA_DATATYPE vo = tvs[i].VectorResultType;
            bool mi_fp8 = (mi == D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT8_E4M3FN ||
                    mi == D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT8_E5M2);

            if (vi == D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT32 ||
                    vi == D3D12_LINEAR_ALGEBRA_DATATYPE_SINT16 ||
                    vi == D3D12_LINEAR_ALGEBRA_DATATYPE_UINT16 ||
                    vi == D3D12_LINEAR_ALGEBRA_DATATYPE_SINT32 ||
                    vi == D3D12_LINEAR_ALGEBRA_DATATYPE_UINT32 ||
                    mi == D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT32 ||
                    mi == D3D12_LINEAR_ALGEBRA_DATATYPE_SINT16 ||
                    mi == D3D12_LINEAR_ALGEBRA_DATATYPE_UINT16 ||
                    mi == D3D12_LINEAR_ALGEBRA_DATATYPE_SINT32 ||
                    mi == D3D12_LINEAR_ALGEBRA_DATATYPE_UINT32 ||
                    vo == D3D12_LINEAR_ALGEBRA_DATATYPE_SINT16 ||
                    vo == D3D12_LINEAR_ALGEBRA_DATATYPE_UINT16 ||
                    vo == D3D12_LINEAR_ALGEBRA_DATATYPE_UINT32)
                saw_scalar_tv = true;

            if (tvs[i].SupportFlags & D3D12_LINEAR_ALGEBRA_MULTIPLICATION_SUPPORT_FLAG_EMULATED_OUTPUTS)
                saw_emulated_output = true;

            if (!!(tvs[i].SupportFlags & D3D12_LINEAR_ALGEBRA_MULTIPLICATION_SUPPORT_FLAG_EMULATED_INPUTS) != mi_fp8)
                emulated_inputs_fp8_matrix_only = false;
        }
        check_bool("GFX11 op 3 strips all scalar fallback rows", saw_scalar_tv, false);
        check_bool("GFX11 op 3 never sets EMULATED_OUTPUTS", saw_emulated_output, false);
        check_bool("GFX11 op 3 sets EMULATED_INPUTS strictly on FP8 matrix inputs",
                emulated_inputs_fp8_matrix_only, true);

        /* Spot-check mandatory Thread MatVec rows on GFX11. */
        memset(&support, 0, sizeof(support));
        support.OperationType = D3D12_LINEAR_ALGEBRA_OPERATION_TYPE_THREAD_VECTOR_MATRIX_MULTIPLY;
        support.ThreadVectorMatrixMultiply.VectorInputType = D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT16;
        support.ThreadVectorMatrixMultiply.MatrixInputType = D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT16;
        support.ThreadVectorMatrixMultiply.BiasInputType = D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT16;
        support.ThreadVectorMatrixMultiply.VectorResultType = D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT16;
        hr = d3d12_device_check_feature_support(device,
                D3D12_FEATURE_LINEAR_ALGEBRA_MATRIX_OPERATION_SUPPORT, &support, sizeof(support));
        check_uint("GFX11 op 3 F16->F16 flags (no EMULATED_OUTPUTS)",
                support.ThreadVectorMatrixMultiply.SupportFlags,
                D3D12_LINEAR_ALGEBRA_MULTIPLICATION_SUPPORT_FLAG_SUPPORTED |
                D3D12_LINEAR_ALGEBRA_MULTIPLICATION_SUPPORT_FLAG_TRANSPOSE);

        support.ThreadVectorMatrixMultiply.VectorInputType = D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT8_E4M3FN;
        support.ThreadVectorMatrixMultiply.MatrixInputType = D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT8_E4M3FN;
        support.ThreadVectorMatrixMultiply.BiasInputType = D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT16;
        support.ThreadVectorMatrixMultiply.VectorResultType = D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT16;
        hr = d3d12_device_check_feature_support(device,
                D3D12_FEATURE_LINEAR_ALGEBRA_MATRIX_OPERATION_SUPPORT, &support, sizeof(support));
        check_uint("GFX11 op 3 FP8xFP8->F16 flags (EMULATED_INPUTS only)",
                support.ThreadVectorMatrixMultiply.SupportFlags,
                D3D12_LINEAR_ALGEBRA_MULTIPLICATION_SUPPORT_FLAG_SUPPORTED |
                D3D12_LINEAR_ALGEBRA_MULTIPLICATION_SUPPORT_FLAG_TRANSPOSE |
                D3D12_LINEAR_ALGEBRA_MULTIPLICATION_SUPPORT_FLAG_EMULATED_INPUTS);

        support.ThreadVectorMatrixMultiply.VectorInputType = D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT16;
        support.ThreadVectorMatrixMultiply.MatrixInputType = D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT16;
        support.ThreadVectorMatrixMultiply.BiasInputType = D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT8_E5M2;
        support.ThreadVectorMatrixMultiply.VectorResultType = D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT16;
        hr = d3d12_device_check_feature_support(device,
                D3D12_FEATURE_LINEAR_ALGEBRA_MATRIX_OPERATION_SUPPORT, &support, sizeof(support));
        check_uint("GFX11 op 3 F16xF16+FP8bias->F16 flags",
                support.ThreadVectorMatrixMultiply.SupportFlags,
                D3D12_LINEAR_ALGEBRA_MULTIPLICATION_SUPPORT_FLAG_SUPPORTED |
                D3D12_LINEAR_ALGEBRA_MULTIPLICATION_SUPPORT_FLAG_TRANSPOSE);

        support.ThreadVectorMatrixMultiply.VectorInputType = D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT32;
        support.ThreadVectorMatrixMultiply.MatrixInputType = D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT32;
        support.ThreadVectorMatrixMultiply.BiasInputType = D3D12_LINEAR_ALGEBRA_DATATYPE_NONE;
        support.ThreadVectorMatrixMultiply.VectorResultType = D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT32;
        hr = d3d12_device_check_feature_support(device,
                D3D12_FEATURE_LINEAR_ALGEBRA_MATRIX_OPERATION_SUPPORT, &support, sizeof(support));
        check_uint("GFX11 op 3 refuses scalar F32->F32",
                support.ThreadVectorMatrixMultiply.SupportFlags,
                D3D12_LINEAR_ALGEBRA_MULTIPLICATION_SUPPORT_FLAG_NONE);
    }

    /* Feature 77/78/80 on a HW-WMMA TIER_1_0 device (GFX12): verify enumeration and granular query agree. */
    init_mock_device_gfx12(device);
    d3d12_device_caps_init_feature_linear_algebra_support(device);

    memset(&tier, 0, sizeof(tier));
    hr = d3d12_device_check_feature_support(device, D3D12_FEATURE_LINEAR_ALGEBRA_SUPPORT,
            &tier, sizeof(tier));
    check_uint("GFX12 feature 77 hr", (uint32_t)hr, (uint32_t)S_OK);
    check_uint("GFX12 feature 77 tier", tier.LinearAlgebraTier, D3D12_LINEAR_ALGEBRA_TIER_1_0);

    {
        D3D12_LINEAR_ALGEBRA_MATRIX_CONSTRUCTION_ENUMERATION_ENTRY cons[64];
        D3D12_LINEAR_ALGEBRA_WAVE_MATRIX_MULTIPLY_ENUMERATION_ENTRY muls[64];
        D3D12_LINEAR_ALGEBRA_THREAD_OUTER_PRODUCT_ENUMERATION_ENTRY outers[16];
        D3D12_LINEAR_ALGEBRA_ATOMIC_ACCUMULATE_STORE_ENUMERATION_ENTRY atomics[8];
        unsigned int i;
        bool saw_bf16_mul = false;

        /* Op 0: Construction */
        memset(&enumeration, 0, sizeof(enumeration));
        enumeration.OperationType = D3D12_LINEAR_ALGEBRA_OPERATION_TYPE_MATRIX_CONSTRUCTION;
        hr = d3d12_device_check_feature_support(device,
                D3D12_FEATURE_LINEAR_ALGEBRA_OPERATION_ENUMERATION, &enumeration, sizeof(enumeration));
        check_uint("GFX12 op 0 count hr", (uint32_t)hr, (uint32_t)S_OK);
        check_bool("GFX12 op 0 enumerates entries", enumeration.NumEntries > 0 && enumeration.NumEntries <= 64, true);

        /* Too-small caller buffer must return E_INVALIDARG. */
        if (enumeration.NumEntries > 1)
        {
            D3D12_FEATURE_DATA_LINEAR_ALGEBRA_OPERATION_ENUMERATION undersized = enumeration;
            undersized.NumEntries = 1;
            undersized.MatrixConstruction = cons;
            hr = d3d12_device_check_feature_support(device,
                    D3D12_FEATURE_LINEAR_ALGEBRA_OPERATION_ENUMERATION, &undersized, sizeof(undersized));
            check_uint("GFX12 op 0 rejects undersized entry array", (uint32_t)hr, (uint32_t)E_INVALIDARG);
        }

        enumeration.MatrixConstruction = cons;
        hr = d3d12_device_check_feature_support(device,
                D3D12_FEATURE_LINEAR_ALGEBRA_OPERATION_ENUMERATION, &enumeration, sizeof(enumeration));
        check_uint("GFX12 op 0 fill hr", (uint32_t)hr, (uint32_t)S_OK);
        {
            bool all_cons_agree = enumeration.NumEntries > 0;
            for (i = 0; i < enumeration.NumEntries; i++)
            {
                memset(&support, 0, sizeof(support));
                support.OperationType = D3D12_LINEAR_ALGEBRA_OPERATION_TYPE_MATRIX_CONSTRUCTION;
                support.MatrixConstruction.ComponentType = cons[i].ComponentType;
                support.MatrixConstruction.Use = cons[i].Use;
                support.MatrixConstruction.Scope = cons[i].Scope;
                support.MatrixConstruction.WaveSize = cons[i].MinWaveSize;
                support.MatrixConstruction.ThreadGroupSize = cons[i].MinThreadGroupSize;
                support.MatrixConstruction.Shape = cons[i].Shape;
                hr = d3d12_device_check_feature_support(device,
                        D3D12_FEATURE_LINEAR_ALGEBRA_MATRIX_OPERATION_SUPPORT, &support, sizeof(support));
                if (hr != S_OK || !support.MatrixConstruction.Supported)
                    all_cons_agree = false;
            }
            check_bool("GFX12 op 0 feature 80 and feature 78 agree on every entry", all_cons_agree, true);
        }

        /* Op 1: Wave multiply */
        memset(&enumeration, 0, sizeof(enumeration));
        enumeration.OperationType = D3D12_LINEAR_ALGEBRA_OPERATION_TYPE_WAVE_MATRIX_MULTIPLY;
        hr = d3d12_device_check_feature_support(device,
                D3D12_FEATURE_LINEAR_ALGEBRA_OPERATION_ENUMERATION, &enumeration, sizeof(enumeration));
        check_uint("GFX12 op 1 count hr", (uint32_t)hr, (uint32_t)S_OK);
        check_bool("GFX12 op 1 enumerates entries", enumeration.NumEntries >= 4 && enumeration.NumEntries <= 64, true);
        enumeration.WaveMatrixMultiply = muls;
        hr = d3d12_device_check_feature_support(device,
                D3D12_FEATURE_LINEAR_ALGEBRA_OPERATION_ENUMERATION, &enumeration, sizeof(enumeration));
        check_uint("GFX12 op 1 fill hr", (uint32_t)hr, (uint32_t)S_OK);
        {
            bool all_mul_agree = enumeration.NumEntries > 0;
            for (i = 0; i < enumeration.NumEntries; i++)
            {
                if (muls[i].MatrixAComponentType == D3D12_LINEAR_ALGEBRA_DATATYPE_BFLOAT16)
                    saw_bf16_mul = true;
                memset(&support, 0, sizeof(support));
                support.OperationType = D3D12_LINEAR_ALGEBRA_OPERATION_TYPE_WAVE_MATRIX_MULTIPLY;
                support.WaveMatrixMultiply.Inputs.WaveSize = muls[i].MinWaveSize;
                support.WaveMatrixMultiply.Inputs.MatrixAComponentType = muls[i].MatrixAComponentType;
                support.WaveMatrixMultiply.Inputs.MatrixBComponentType = muls[i].MatrixBComponentType;
                support.WaveMatrixMultiply.Inputs.AccumulatorComponentType = muls[i].AccumulatorComponentType;
                support.WaveMatrixMultiply.Shape = muls[i].Shape;
                hr = d3d12_device_check_feature_support(device,
                        D3D12_FEATURE_LINEAR_ALGEBRA_MATRIX_OPERATION_SUPPORT, &support, sizeof(support));
                if (hr != S_OK || support.WaveMatrixMultiply.SupportFlags != muls[i].SupportFlags)
                    all_mul_agree = false;
            }
            check_bool("GFX12 op 1 feature 80 and feature 78 agree on every entry", all_mul_agree, true);
            check_bool("GFX12 op 1 enumerates BFloat16 multiply", saw_bf16_mul, true);
        }

        /* Op 4: Thread outer product (filtered by RWByteAddressBuffer atomic accumulate support) */
        memset(&enumeration, 0, sizeof(enumeration));
        enumeration.OperationType = D3D12_LINEAR_ALGEBRA_OPERATION_TYPE_THREAD_OUTER_PRODUCT;
        hr = d3d12_device_check_feature_support(device,
                D3D12_FEATURE_LINEAR_ALGEBRA_OPERATION_ENUMERATION, &enumeration, sizeof(enumeration));
        check_uint("GFX12 op 4 count (F32/S32/U32 outputs only, no F16 buffer atomic)", enumeration.NumEntries, 4);
        enumeration.ThreadOuterProduct = outers;
        hr = d3d12_device_check_feature_support(device,
                D3D12_FEATURE_LINEAR_ALGEBRA_OPERATION_ENUMERATION, &enumeration, sizeof(enumeration));
        check_uint("GFX12 op 4 fill hr", (uint32_t)hr, (uint32_t)S_OK);
        {
            bool all_outer_agree = enumeration.NumEntries == 4;
            for (i = 0; i < enumeration.NumEntries; i++)
            {
                memset(&support, 0, sizeof(support));
                support.OperationType = D3D12_LINEAR_ALGEBRA_OPERATION_TYPE_THREAD_OUTER_PRODUCT;
                support.ThreadOuterProductSupport.InputComponentType = outers[i].InputComponentType;
                support.ThreadOuterProductSupport.ResultComponentType = outers[i].ResultComponentType;
                hr = d3d12_device_check_feature_support(device,
                        D3D12_FEATURE_LINEAR_ALGEBRA_MATRIX_OPERATION_SUPPORT, &support, sizeof(support));
                if (hr != S_OK || !support.ThreadOuterProductSupport.Supported)
                    all_outer_agree = false;
            }
            check_bool("GFX12 op 4 feature 80 and feature 78 agree on every entry", all_outer_agree, true);

            memset(&support, 0, sizeof(support));
            support.OperationType = D3D12_LINEAR_ALGEBRA_OPERATION_TYPE_THREAD_OUTER_PRODUCT;
            support.ThreadOuterProductSupport.InputComponentType = D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT16;
            support.ThreadOuterProductSupport.ResultComponentType = D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT16;
            hr = d3d12_device_check_feature_support(device,
                    D3D12_FEATURE_LINEAR_ALGEBRA_MATRIX_OPERATION_SUPPORT, &support, sizeof(support));
            check_bool("GFX12 op 4 refuses FLOAT16 result (no buffer F16 atomic add)",
                    hr == S_OK && !support.ThreadOuterProductSupport.Supported, true);
        }

        /* Op 5: Atomic accumulate store */
        memset(&enumeration, 0, sizeof(enumeration));
        enumeration.OperationType = D3D12_LINEAR_ALGEBRA_OPERATION_TYPE_ATOMIC_ACCUMULATE_STORE;
        hr = d3d12_device_check_feature_support(device,
                D3D12_FEATURE_LINEAR_ALGEBRA_OPERATION_ENUMERATION, &enumeration, sizeof(enumeration));
        check_uint("GFX12 op 5 count", enumeration.NumEntries, 3);
        enumeration.AccumulateStore = atomics;
        hr = d3d12_device_check_feature_support(device,
                D3D12_FEATURE_LINEAR_ALGEBRA_OPERATION_ENUMERATION, &enumeration, sizeof(enumeration));
        check_uint("GFX12 op 5 fill hr", (uint32_t)hr, (uint32_t)S_OK);
        check_bool("GFX12 op 5 FLOAT32 supports both buffer and groupshared",
                atomics[0].ComponentType == D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT32 &&
                atomics[0].RWByteAddressBufferSupported && atomics[0].GroupSharedSupported, true);
    }

    /* GFX12 with native FP8 does not set EMULATED_INPUTS on FP8xFP8->F16. */
    memset(&support, 0, sizeof(support));
    support.OperationType = D3D12_LINEAR_ALGEBRA_OPERATION_TYPE_THREAD_VECTOR_MATRIX_MULTIPLY;
    support.ThreadVectorMatrixMultiply.VectorInputType = D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT8_E4M3FN;
    support.ThreadVectorMatrixMultiply.MatrixInputType = D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT8_E4M3FN;
    support.ThreadVectorMatrixMultiply.BiasInputType = D3D12_LINEAR_ALGEBRA_DATATYPE_NONE;
    support.ThreadVectorMatrixMultiply.VectorResultType = D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT16;
    hr = d3d12_device_check_feature_support(device,
            D3D12_FEATURE_LINEAR_ALGEBRA_MATRIX_OPERATION_SUPPORT, &support, sizeof(support));
    check_uint("GFX12 op 3 native FP8xFP8->F16 clears EMULATED_INPUTS",
            support.ThreadVectorMatrixMultiply.SupportFlags,
            D3D12_LINEAR_ALGEBRA_MULTIPLICATION_SUPPORT_FLAG_SUPPORTED |
            D3D12_LINEAR_ALGEBRA_MULTIPLICATION_SUPPORT_FLAG_TRANSPOSE);

    /* Feature 77/78/80 on a non-WMMA GFX10 RADV device with opt-in linear_algebra_emu=1. */
    vkd3d_config_flag_global_add(VKD3D_CONFIG_FLAG(LINEAR_ALGEBRA_EMU));
    init_mock_device_gfx10_radv(device);
    d3d12_device_caps_init_feature_linear_algebra_support(device);

    memset(&tier, 0, sizeof(tier));
    hr = d3d12_device_check_feature_support(device, D3D12_FEATURE_LINEAR_ALGEBRA_SUPPORT,
            &tier, sizeof(tier));
    check_uint("GFX10 RADV (emu=1) feature 77 tier", tier.LinearAlgebraTier, D3D12_LINEAR_ALGEBRA_TIER_1_0);

    memset(&enumeration, 0, sizeof(enumeration));
    enumeration.OperationType = D3D12_LINEAR_ALGEBRA_OPERATION_TYPE_WAVE_MATRIX_MULTIPLY;
    hr = d3d12_device_check_feature_support(device,
            D3D12_FEATURE_LINEAR_ALGEBRA_OPERATION_ENUMERATION, &enumeration, sizeof(enumeration));
    check_uint("GFX10 RADV (emu=1) op 1 reports 0 HW wave multiplies", enumeration.NumEntries, 0);

    memset(&support, 0, sizeof(support));
    support.OperationType = D3D12_LINEAR_ALGEBRA_OPERATION_TYPE_THREAD_VECTOR_MATRIX_MULTIPLY;
    support.ThreadVectorMatrixMultiply.VectorInputType = D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT32;
    support.ThreadVectorMatrixMultiply.MatrixInputType = D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT32;
    support.ThreadVectorMatrixMultiply.BiasInputType = D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT32;
    support.ThreadVectorMatrixMultiply.VectorResultType = D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT32;
    hr = d3d12_device_check_feature_support(device,
            D3D12_FEATURE_LINEAR_ALGEBRA_MATRIX_OPERATION_SUPPORT, &support, sizeof(support));
    check_uint("GFX10 RADV (emu=1) op 3 rejects scalar F32->F32",
            support.ThreadVectorMatrixMultiply.SupportFlags,
            D3D12_LINEAR_ALGEBRA_MULTIPLICATION_SUPPORT_FLAG_NONE);

    support.ThreadVectorMatrixMultiply.VectorInputType = D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT8_E4M3FN;
    support.ThreadVectorMatrixMultiply.MatrixInputType = D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT8_E4M3FN;
    support.ThreadVectorMatrixMultiply.BiasInputType = D3D12_LINEAR_ALGEBRA_DATATYPE_NONE;
    support.ThreadVectorMatrixMultiply.VectorResultType = D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT16;
    hr = d3d12_device_check_feature_support(device,
            D3D12_FEATURE_LINEAR_ALGEBRA_MATRIX_OPERATION_SUPPORT, &support, sizeof(support));
    check_uint("GFX10 RADV (emu=1) op 3 FP8xFP8->F16 reports SUPPORTED|TRANSPOSE|EMULATED_INPUTS",
            support.ThreadVectorMatrixMultiply.SupportFlags,
            D3D12_LINEAR_ALGEBRA_MULTIPLICATION_SUPPORT_FLAG_SUPPORTED |
            D3D12_LINEAR_ALGEBRA_MULTIPLICATION_SUPPORT_FLAG_TRANSPOSE |
            D3D12_LINEAR_ALGEBRA_MULTIPLICATION_SUPPORT_FLAG_EMULATED_INPUTS);

    {
        D3D12_LINEAR_ALGEBRA_THREAD_OUTER_PRODUCT_ENUMERATION_ENTRY emu_outers[8];
        unsigned int i;
        bool all_emu_outer_agree;

        memset(&enumeration, 0, sizeof(enumeration));
        enumeration.OperationType = D3D12_LINEAR_ALGEBRA_OPERATION_TYPE_THREAD_OUTER_PRODUCT;
        hr = d3d12_device_check_feature_support(device,
                D3D12_FEATURE_LINEAR_ALGEBRA_OPERATION_ENUMERATION, &enumeration, sizeof(enumeration));
        check_uint("GFX10 RADV (emu=1) op 4 count (S32/U32 only without buffer F32 atomic add)",
                enumeration.NumEntries, 2);
        enumeration.ThreadOuterProduct = emu_outers;
        hr = d3d12_device_check_feature_support(device,
                D3D12_FEATURE_LINEAR_ALGEBRA_OPERATION_ENUMERATION, &enumeration, sizeof(enumeration));
        check_uint("GFX10 RADV (emu=1) op 4 fill hr", (uint32_t)hr, (uint32_t)S_OK);
        all_emu_outer_agree = enumeration.NumEntries == 2;
        for (i = 0; i < enumeration.NumEntries; i++)
        {
            memset(&support, 0, sizeof(support));
            support.OperationType = D3D12_LINEAR_ALGEBRA_OPERATION_TYPE_THREAD_OUTER_PRODUCT;
            support.ThreadOuterProductSupport.InputComponentType = emu_outers[i].InputComponentType;
            support.ThreadOuterProductSupport.ResultComponentType = emu_outers[i].ResultComponentType;
            hr = d3d12_device_check_feature_support(device,
                    D3D12_FEATURE_LINEAR_ALGEBRA_MATRIX_OPERATION_SUPPORT, &support, sizeof(support));
            if (hr != S_OK || !support.ThreadOuterProductSupport.Supported)
                all_emu_outer_agree = false;
        }
        check_bool("GFX10 RADV (emu=1) op 4 feature 80 and feature 78 agree on every entry",
                all_emu_outer_agree, true);

        memset(&support, 0, sizeof(support));
        support.OperationType = D3D12_LINEAR_ALGEBRA_OPERATION_TYPE_THREAD_OUTER_PRODUCT;
        support.ThreadOuterProductSupport.InputComponentType = D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT32;
        support.ThreadOuterProductSupport.ResultComponentType = D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT32;
        hr = d3d12_device_check_feature_support(device,
                D3D12_FEATURE_LINEAR_ALGEBRA_MATRIX_OPERATION_SUPPORT, &support, sizeof(support));
        check_bool("GFX10 RADV (emu=1) op 4 refuses FLOAT32 result without buffer F32 atomic add",
                hr == S_OK && !support.ThreadOuterProductSupport.Supported, true);
    }

    memset(&support, 0, sizeof(support));
    support.OperationType = D3D12_LINEAR_ALGEBRA_OPERATION_TYPE_ATOMIC_ACCUMULATE_STORE;
    support.AccumulateStore.ComponentType = D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT32;
    hr = d3d12_device_check_feature_support(device,
            D3D12_FEATURE_LINEAR_ALGEBRA_MATRIX_OPERATION_SUPPORT, &support, sizeof(support));
    check_bool("GFX10 RADV (emu=1) op 5 FLOAT32 RWBuffer=FALSE, GroupShared=TRUE",
            !support.AccumulateStore.RWByteAddressBufferSupported &&
            support.AccumulateStore.GroupSharedSupported, true);

    /* Defensive NULL-argument guards on linear_algebra.c entry points. */
    check_uint("feature 78 rejects NULL device",
            (uint32_t)d3d12_device_check_linear_algebra_matrix_operation_support(NULL, &support),
            (uint32_t)E_INVALIDARG);
    check_uint("feature 78 rejects NULL data",
            (uint32_t)d3d12_device_check_linear_algebra_matrix_operation_support(device, NULL),
            (uint32_t)E_INVALIDARG);
    check_uint("feature 80 rejects NULL device",
            (uint32_t)d3d12_device_check_linear_algebra_operation_enumeration(NULL, &enumeration),
            (uint32_t)E_INVALIDARG);
    check_uint("feature 80 rejects NULL data",
            (uint32_t)d3d12_device_check_linear_algebra_operation_enumeration(device, NULL),
            (uint32_t)E_INVALIDARG);
    d3d12_device_get_linear_algebra_matrix_conversion_destination_info(NULL, NULL);
    d3d12_device_get_linear_algebra_matrix_conversion_destination_info(device, NULL);

    vkd3d_config_flag_global_remove(VKD3D_CONFIG_FLAG(LINEAR_ALGEBRA_EMU));

    vkd3d_free(device);
}

static void test_conversion_destination_info(void)
{
    D3D12_LINEAR_ALGEBRA_MATRIX_CONVERSION_DEST_INFO desc;
    struct d3d12_device *device;

    if (!(device = vkd3d_calloc(1, sizeof(*device))))
    {
        check_bool("allocate the mock device", false, true);
        return;
    }

    init_mock_device_gfx11_7(device);

    /* The entry point reports the size the shared layout rule gives. */
    memset(&desc, 0, sizeof(desc));
    desc.DestLayout = D3D12_LINEAR_ALGEBRA_MATRIX_LAYOUT_ROW_MAJOR;
    desc.DestDataType = D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT16;
    desc.NumRows = 16;
    desc.NumColumns = 16;
    d3d12_device_get_linear_algebra_matrix_conversion_destination_info(device, &desc);
    check_uint("destination info size of a 16x16 FLOAT16 row major matrix", desc.DestSize, 512);
    check_uint("destination info leaves the stride alone", desc.DestStride, 0);

    /* A description the engine cannot lay out reports a size of zero. */
    memset(&desc, 0, sizeof(desc));
    desc.DestLayout = D3D12_LINEAR_ALGEBRA_MATRIX_LAYOUT_ROW_MAJOR;
    desc.DestDataType = D3D12_LINEAR_ALGEBRA_DATATYPE_NONE;
    desc.NumRows = 16;
    desc.NumColumns = 16;
    desc.DestSize = 999;
    d3d12_device_get_linear_algebra_matrix_conversion_destination_info(device, &desc);
    check_uint("destination info of datatype NONE is zero", desc.DestSize, 0);

    memset(&desc, 0, sizeof(desc));
    desc.DestLayout = D3D12_LINEAR_ALGEBRA_MATRIX_LAYOUT_ROW_MAJOR;
    desc.DestDataType = D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT16;
    desc.NumRows = 0;
    desc.NumColumns = 16;
    desc.DestSize = 999;
    d3d12_device_get_linear_algebra_matrix_conversion_destination_info(device, &desc);
    check_uint("destination info of a matrix with no rows is zero", desc.DestSize, 0);

    /* A stride the caller gives is honoured. */
    memset(&desc, 0, sizeof(desc));
    desc.DestLayout = D3D12_LINEAR_ALGEBRA_MATRIX_LAYOUT_ROW_MAJOR;
    desc.DestDataType = D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT16;
    desc.NumRows = 16;
    desc.NumColumns = 16;
    desc.DestStride = 64;
    d3d12_device_get_linear_algebra_matrix_conversion_destination_info(device, &desc);
    check_uint("destination info honours a wider caller stride", desc.DestSize, 1024);

    memset(&desc, 0, sizeof(desc));
    desc.DestLayout = D3D12_LINEAR_ALGEBRA_MATRIX_LAYOUT_ROW_MAJOR;
    desc.DestDataType = D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT16;
    desc.NumRows = 16;
    desc.NumColumns = 16;
    desc.DestStride = 16;
    desc.DestSize = 999;
    d3d12_device_get_linear_algebra_matrix_conversion_destination_info(device, &desc);
    check_uint("destination info refuses a stride below the minimum", desc.DestSize, 0);

    vkd3d_free(device);
}

/* The engine gives dxil-spirv the cooperative matrix maintenance1 option only when a target extension
 * asked for one of its four sub-capabilities. This covers the predicate over all sixteen combinations
 * of the four fields.
 *
 * This is not a behavioural test of the call site. The converter in this tree accepts the option
 * whether or not anything asked for it, so no host test can see the difference until the option is
 * removed upstream, and the option set the engine builds is visible at no seam a test can reach. The
 * test pins the rule. It does not pin the call site in libs/vkd3d-shader/dxil.c. */
static void test_coopmat_maintenance1_option(void)
{
    static const char *const names[16] = {
        "nothing", "get_coordinate", "per_element_operations", "per_element_operations|get_coordinate",
        "conversions", "conversions|get_coordinate", "conversions|per_element_operations",
        "conversions|per_element_operations|get_coordinate",
        "reductions", "reductions|get_coordinate", "reductions|per_element_operations",
        "reductions|per_element_operations|get_coordinate",
        "reductions|conversions", "reductions|conversions|get_coordinate",
        "reductions|conversions|per_element_operations", "every field",
    };
    char name[128];
    unsigned int i;

    for (i = 0; i < 16; ++i)
    {
        snprintf(name, sizeof(name), "maintenance1 option is requested for %s", names[i]);
        check_bool(name, vkd3d_coopmat_maintenance1_option_is_requested(!!(i & 8), !!(i & 4),
                !!(i & 2), !!(i & 1)), i != 0);
    }

    check_bool("linear_algebra option is not requested when disabled",
            vkd3d_linear_algebra_option_is_requested(false), false);
    check_bool("linear_algebra option is requested when enabled",
            vkd3d_linear_algebra_option_is_requested(true), true);
    check_bool("bfloat16 option is not requested when linear_algebra disabled",
            vkd3d_bfloat16_option_is_requested(false, true), false);
    check_bool("bfloat16 option is not requested when bfloat16 unsupported",
            vkd3d_bfloat16_option_is_requested(true, false), false);
    check_bool("bfloat16 option is requested when both linear_algebra and bfloat16 enabled",
            vkd3d_bfloat16_option_is_requested(true, true), true);
}

static bool has_target_extension(const enum vkd3d_shader_target_extension *exts, unsigned int count,
        enum vkd3d_shader_target_extension needle)
{
    unsigned int i;

    for (i = 0; i < count; i++)
    {
        if (exts[i] == needle)
            return true;
    }
    return false;
}

static int compile_linalg_fixture_for_device(const struct d3d12_device *device,
        const uint8_t *blob, size_t size, struct vkd3d_shader_code *spirv)
{
    enum vkd3d_shader_target_extension exts[VKD3D_SHADER_TARGET_EXTENSION_COUNT];
    struct vkd3d_shader_resource_binding bindings[2];
    struct vkd3d_shader_interface_info iface;
    struct vkd3d_shader_compile_arguments args;
    struct vkd3d_shader_code dxbc;
    unsigned int ext_count = 0;

    memset(bindings, 0, sizeof(bindings));
    memset(&iface, 0, sizeof(iface));
    memset(&args, 0, sizeof(args));
    memset(spirv, 0, sizeof(*spirv));

    bindings[0].type = VKD3D_SHADER_DESCRIPTOR_TYPE_UAV;
    bindings[0].register_space = 0;
    bindings[0].register_index = 0;
    bindings[0].register_count = 16;
    bindings[0].shader_visibility = VKD3D_SHADER_VISIBILITY_ALL;
    bindings[0].flags = VKD3D_SHADER_BINDING_FLAG_BUFFER | VKD3D_SHADER_BINDING_FLAG_RAW_SSBO;
    bindings[0].binding.set = 0;
    bindings[0].binding.binding = 0;

    bindings[1].type = VKD3D_SHADER_DESCRIPTOR_TYPE_SRV;
    bindings[1].register_space = 0;
    bindings[1].register_index = 0;
    bindings[1].register_count = 16;
    bindings[1].shader_visibility = VKD3D_SHADER_VISIBILITY_ALL;
    bindings[1].flags = VKD3D_SHADER_BINDING_FLAG_BUFFER | VKD3D_SHADER_BINDING_FLAG_RAW_SSBO;
    bindings[1].binding.set = 0;
    bindings[1].binding.binding = 1;

    exts[ext_count++] = VKD3D_SHADER_TARGET_EXTENSION_SCALAR_BLOCK_LAYOUT;
    if (device->device_info.vulkan_1_3_features.shaderIntegerDotProduct)
        exts[ext_count++] = VKD3D_SHADER_TARGET_EXTENSION_SPV_KHR_INTEGER_DOT_PRODUCT;
    if (device->device_info.shader_mixed_float_dot_product_features.shaderMixedFloatDotProductFloat16AccFloat32)
        exts[ext_count++] = VKD3D_SHADER_TARGET_EXTENSION_MIXED_FLOAT_DOT_PRODUCT;
    if (device->device_info.shader_mixed_float_dot_product_features.shaderMixedFloatDotProductFloat16AccFloat16)
        exts[ext_count++] = VKD3D_SHADER_TARGET_EXTENSION_MIXED_FLOAT_DOT_PRODUCT_FP16_ACC;
    if (device->device_info.cooperative_matrix_maintenance1_features.cooperativeMatrixConversions)
        exts[ext_count++] = VKD3D_SHADER_TARGET_EXTENSION_COOPMAT_MAINTENANCE_1_CONVERSIONS;
    if (device->device_info.cooperative_matrix_maintenance1_features.cooperativeMatrixGetCoordinate)
        exts[ext_count++] = VKD3D_SHADER_TARGET_EXTENSION_COOPMAT_MAINTENANCE_1_GET_COORDINATE;
    d3d12_device_append_linear_algebra_shader_extensions(device, exts, &ext_count);

    iface.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    iface.min_ssbo_alignment = 16;
    iface.bindings = bindings;
    iface.binding_count = 2;

    args.target = VKD3D_SHADER_TARGET_SPIRV_VULKAN_1_0;
    args.target_extensions = exts;
    args.target_extension_count = ext_count;
    args.min_subgroup_size = 32;
    args.max_subgroup_size = 64;

    dxbc.code = blob;
    dxbc.size = size;
    return vkd3d_shader_compile_dxbc(&dxbc, spirv, NULL, 0, &iface, &args);
}

static void test_shader_options_and_end_to_end_compile(void)
{
    enum vkd3d_shader_target_extension exts[VKD3D_SHADER_TARGET_EXTENSION_COUNT];
    const struct vkd3d_debug_option *config_opts;
    struct vkd3d_shader_code spirv;
    struct d3d12_device *device;
    union vkd3d_config_flags parsed;
    unsigned int config_opt_count = 0;
    unsigned int ext_count;
    int ret;

    /* Silence fixtures from sm610_linalg_ops_fixture.h that are exercised in dxil-spirv's suite. */
    (void)linalg_matrix_memory_dxil;
    (void)linalg_matrix_multiply_dxil;
    (void)linalg_neg_thread_fill_dxil;
    (void)linalg_c1_f16_int_dxil;
    (void)linalg_c1_memory_tg_dxil;
    (void)linalg_c1_raw_u32_tgsm_dxil;
    (void)linalg_c1_sub32_fill_dxil;
    (void)linalg_neg_non_tgsm_load_dxil;
    (void)linalg_neg_non_tgsm_store_dxil;
    (void)linalg_neg_ps_stage_dxil;
    (void)linalg_neg_srv_store_dxil;
    (void)linalg_neg_tgsm_opt_layout_dxil;
    (void)linalg_neg_thread_load_mem_dxil;
    (void)linalg_neg_thread_store_desc_dxil;
    (void)linalg_c2_accumulate_dxil;
    (void)linalg_c2_convert_fast_dxil;
    (void)linalg_c2_convert_lds_transpose_dxil;
    (void)linalg_c2_mul_unsigned_u8_dxil;
    (void)linalg_neg_c2_acc_plus_acc_dxil;
    (void)linalg_neg_c2_convert_transpose_dim_dxil;
    (void)linalg_neg_c2_mul_k_mismatch_dxil;
    (void)linalg_neg_c2_scope_mismatch_dxil;
    (void)linalg_c3_f16_matvec_dxil;
    (void)linalg_c3_indexed_ssbo_338_dxil;
    (void)linalg_c3_large_matvec_16x16_dxil;
    (void)linalg_c3_packed_convert_and_matvec_dxil;
    (void)linalg_c3_pixel_thread_ops_dxil;
    (void)linalg_c3_wave_atomic_raw_u32_dxil;
    (void)linalg_neg_c3_convert_len_dxil;
    (void)linalg_neg_c3_raw_u32_vec4_tgsm_dxil;
    (void)linalg_neg_c3_thread_325_outer_layout_dxil;
    (void)linalg_neg_c3_thread_325_uav_dxil;
    (void)linalg_neg_c3_thread_325_use_b_dxil;
    (void)linalg_neg_c3_thread_338_layout_dxil;
    (void)linalg_neg_c3_thread_338_stride_dxil;
    (void)linalg_neg_c3_vs_wave_338_dxil;
    (void)linalg_neg_c3_wave_338_i8_dxil;

    /* Verify VKD3D_CONFIG=linear_algebra_emu parses into LINEAR_ALGEBRA_EMU and defaults off. */
    config_opts = vkd3d_config_get_options(&config_opt_count);
    parsed = vkd3d_parse_debug_options("", config_opts, config_opt_count);
    check_bool("VKD3D_CONFIG empty leaves linear_algebra_emu off",
            vkd3d_config_flag_overlaps(parsed, VKD3D_CONFIG_FLAG(LINEAR_ALGEBRA_EMU)), false);
    parsed = vkd3d_parse_debug_options("linear_algebra_emu", config_opts, config_opt_count);
    check_bool("VKD3D_CONFIG=linear_algebra_emu sets LINEAR_ALGEBRA_EMU",
            vkd3d_config_flag_overlaps(parsed, VKD3D_CONFIG_FLAG(LINEAR_ALGEBRA_EMU)), true);

    /* Verify BC250_LINEAR_ALGEBRA_EMU=1 env var turns on LINEAR_ALGEBRA_EMU and =0 leaves it off. */
    {
        union vkd3d_config_flags saved_flags = vkd3d_config_flags;
        char saved_env[64];
        bool had_env = vkd3d_get_env_var("BC250_LINEAR_ALGEBRA_EMU", saved_env, sizeof(saved_env));

        vkd3d_config_flags = (union vkd3d_config_flags)VKD3D_CONFIG_FLAGS_NONE;
#ifdef _WIN32
        _putenv_s("BC250_LINEAR_ALGEBRA_EMU", "0");
#else
        setenv("BC250_LINEAR_ALGEBRA_EMU", "0", 1);
#endif
        vkd3d_instance_deduce_config_flags_from_environment();
        check_bool("BC250_LINEAR_ALGEBRA_EMU=0 leaves LINEAR_ALGEBRA_EMU off",
                VKD3D_CONFIG_FLAG_IS_SET(LINEAR_ALGEBRA_EMU), false);

        vkd3d_config_flags = (union vkd3d_config_flags)VKD3D_CONFIG_FLAGS_NONE;
#ifdef _WIN32
        _putenv_s("BC250_LINEAR_ALGEBRA_EMU", "1");
#else
        setenv("BC250_LINEAR_ALGEBRA_EMU", "1", 1);
#endif
        vkd3d_instance_deduce_config_flags_from_environment();
        check_bool("BC250_LINEAR_ALGEBRA_EMU=1 sets LINEAR_ALGEBRA_EMU",
                VKD3D_CONFIG_FLAG_IS_SET(LINEAR_ALGEBRA_EMU), true);

#ifdef _WIN32
        _putenv_s("BC250_LINEAR_ALGEBRA_EMU", had_env ? saved_env : "");
#else
        if (had_env)
            setenv("BC250_LINEAR_ALGEBRA_EMU", saved_env, 1);
        else
            unsetenv("BC250_LINEAR_ALGEBRA_EMU");
#endif
        vkd3d_config_flags = saved_flags;
    }

    if (!(device = vkd3d_calloc(1, sizeof(*device))))
    {
        check_bool("allocate the mock device", false, true);
        return;
    }

    /* 1. GFX10 RADV (emu=0): zero shader extensions appended and Linear Algebra shaders refused. */
    init_mock_device_gfx10_radv(device);
    d3d12_device_caps_init_feature_linear_algebra_support(device);
    ext_count = 0;
    d3d12_device_append_linear_algebra_shader_extensions(device, exts, &ext_count);
    check_uint("GFX10 RADV (emu=0) appends zero Linear Algebra shader extensions", ext_count, 0);

    ret = compile_linalg_fixture_for_device(device, linalg_vector_ops_dxil, sizeof(linalg_vector_ops_dxil), &spirv);
    check_bool("GFX10 RADV (emu=0) refuses linalg-vector-ops compile", ret != VKD3D_OK, true);
    if (spirv.code)
        vkd3d_shader_free_shader_code(&spirv);

    /* 2. GFX10 RADV (emu=1): appends LINEAR_ALGEBRA only (not BFLOAT16), compiles Thread-scope ops cleanly,
     *    and still refuses Wave-scope coopmat shaders at device meta validation. */
    vkd3d_config_flag_global_add(VKD3D_CONFIG_FLAG(LINEAR_ALGEBRA_EMU));
    init_mock_device_gfx10_radv(device);
    d3d12_device_caps_init_feature_linear_algebra_support(device);
    ext_count = 0;
    d3d12_device_append_linear_algebra_shader_extensions(device, exts, &ext_count);
    check_uint("GFX10 RADV (emu=1) appends exactly 1 Linear Algebra shader extension", ext_count, 1);
    check_bool("GFX10 RADV (emu=1) appends LINEAR_ALGEBRA",
            has_target_extension(exts, ext_count, VKD3D_SHADER_TARGET_EXTENSION_LINEAR_ALGEBRA), true);
    check_bool("GFX10 RADV (emu=1) does not append BFLOAT16 without coopmat BF16",
            has_target_extension(exts, ext_count, VKD3D_SHADER_TARGET_EXTENSION_BFLOAT16), false);

    ret = compile_linalg_fixture_for_device(device, linalg_vector_ops_dxil, sizeof(linalg_vector_ops_dxil), &spirv);
    check_bool("GFX10 RADV (emu=1) compiles linalg-vector-ops cleanly", ret == VKD3D_OK && spirv.code != NULL, true);
    if (ret == VKD3D_OK)
    {
        check_bool("GFX10 RADV (emu=1) linalg-vector-ops sets no USES_COOPERATIVE_MATRIX",
                (spirv.meta.flags & VKD3D_SHADER_META_FLAG_USES_COOPERATIVE_MATRIX) == 0, true);
        check_bool("GFX10 RADV (emu=1) linalg-vector-ops passes device meta validation",
                d3d12_device_validate_shader_meta_for_stage(device, VK_SHADER_STAGE_COMPUTE_BIT, &spirv.meta), true);
        vkd3d_shader_free_shader_code(&spirv);
    }

    ret = compile_linalg_fixture_for_device(device, linalg_c2_mul_signed_i8_dxil,
            sizeof(linalg_c2_mul_signed_i8_dxil), &spirv);
    check_bool("GFX10 RADV (emu=1) Wave coopmat shader compiles with USES_COOPERATIVE_MATRIX",
            ret == VKD3D_OK && (spirv.meta.flags & VKD3D_SHADER_META_FLAG_USES_COOPERATIVE_MATRIX) != 0, true);
    if (ret == VKD3D_OK)
    {
        check_bool("GFX10 RADV (emu=1) refuses Wave coopmat shader at device meta validation (no HW WMMA)",
                d3d12_device_validate_shader_meta_for_stage(device, VK_SHADER_STAGE_COMPUTE_BIT, &spirv.meta), false);
        vkd3d_shader_free_shader_code(&spirv);
    }
    vkd3d_config_flag_global_remove(VKD3D_CONFIG_FLAG(LINEAR_ALGEBRA_EMU));

    /* 3. GFX11_7 (HW WMMA 16x16, no BF16): appends LINEAR_ALGEBRA only; 4x4 Wave DXIL fixture compiles,
     *    flags SUB16, and is rejected on 16x16-only GFX11_7 (and accepted if sub-16 is advertised);
     *    BF16 matrix shader is refused because BFLOAT16 option is not enabled. */
    init_mock_device_gfx11_7(device);
    d3d12_device_caps_init_feature_linear_algebra_support(device);
    ext_count = 0;
    d3d12_device_append_linear_algebra_shader_extensions(device, exts, &ext_count);
    check_uint("GFX11_7 appends exactly 1 Linear Algebra shader extension", ext_count, 1);
    check_bool("GFX11_7 appends LINEAR_ALGEBRA",
            has_target_extension(exts, ext_count, VKD3D_SHADER_TARGET_EXTENSION_LINEAR_ALGEBRA), true);
    check_bool("GFX11_7 does not append BFLOAT16",
            has_target_extension(exts, ext_count, VKD3D_SHADER_TARGET_EXTENSION_BFLOAT16), false);

    ret = compile_linalg_fixture_for_device(device, linalg_matrix_basic_dxil, sizeof(linalg_matrix_basic_dxil), &spirv);
    check_bool("GFX11_7 compiles sub-16 linalg-matrix-basic cleanly", ret == VKD3D_OK && spirv.code != NULL, true);
    if (ret == VKD3D_OK)
    {
        check_bool("GFX11_7 linalg-matrix-basic sets USES_COOPERATIVE_MATRIX",
                (spirv.meta.flags & VKD3D_SHADER_META_FLAG_USES_COOPERATIVE_MATRIX) != 0, true);
        check_bool("GFX11_7 linalg-matrix-basic (4x4) sets USES_COOPERATIVE_MATRIX_SUB16",
                (spirv.meta.flags & VKD3D_SHADER_META_FLAG_USES_COOPERATIVE_MATRIX_SUB16) != 0, true);
        check_bool("GFX11_7 rejects 4x4 linalg-matrix-basic at device meta validation",
                d3d12_device_validate_shader_meta_for_stage(device, VK_SHADER_STAGE_COMPUTE_BIT, &spirv.meta), false);
        device->device_info.cooperative_matrix_caps.subgroup[VKD3D_COOPERATIVE_MATRIX_SUBGROUP_32].has_sub16 = true;
        check_bool("sub-16 capable device accepts 4x4 linalg-matrix-basic at device meta validation",
                d3d12_device_validate_shader_meta_for_stage(device, VK_SHADER_STAGE_COMPUTE_BIT, &spirv.meta), true);
        device->device_info.cooperative_matrix_caps.subgroup[VKD3D_COOPERATIVE_MATRIX_SUBGROUP_32].has_sub16 = false;
        vkd3d_shader_free_shader_code(&spirv);
    }

    ret = compile_linalg_fixture_for_device(device, linalg_c2_mul_f16_bf16_dxil,
            sizeof(linalg_c2_mul_f16_bf16_dxil), &spirv);
    check_bool("GFX11_7 refuses BFloat16 matrix shader", ret != VKD3D_OK, true);
    if (spirv.code)
        vkd3d_shader_free_shader_code(&spirv);

    /* 4. GFX12 (HW WMMA + BF16): appends LINEAR_ALGEBRA + BFLOAT16; 4x4 BF16 matrix fixture compiles cleanly,
     *    flags SUB16, is rejected on 16x16-only GFX12, and passes when has_sub16 is advertised. */
    init_mock_device_gfx12(device);
    d3d12_device_caps_init_feature_linear_algebra_support(device);
    ext_count = 0;
    d3d12_device_append_linear_algebra_shader_extensions(device, exts, &ext_count);
    check_uint("GFX12 appends 2 Linear Algebra shader extensions", ext_count, 2);
    check_bool("GFX12 appends LINEAR_ALGEBRA",
            has_target_extension(exts, ext_count, VKD3D_SHADER_TARGET_EXTENSION_LINEAR_ALGEBRA), true);
    check_bool("GFX12 appends BFLOAT16",
            has_target_extension(exts, ext_count, VKD3D_SHADER_TARGET_EXTENSION_BFLOAT16), true);

    ret = compile_linalg_fixture_for_device(device, linalg_c2_mul_f16_bf16_dxil,
            sizeof(linalg_c2_mul_f16_bf16_dxil), &spirv);
    check_bool("GFX12 compiles BFloat16 matrix shader cleanly", ret == VKD3D_OK && spirv.code != NULL, true);
    if (ret == VKD3D_OK)
    {
        check_bool("GFX12 4x4 BFloat16 matrix shader sets USES_COOPERATIVE_MATRIX_SUB16",
                (spirv.meta.flags & VKD3D_SHADER_META_FLAG_USES_COOPERATIVE_MATRIX_SUB16) != 0, true);
        check_bool("GFX12 (16x16-only) rejects 4x4 BFloat16 matrix shader at device meta validation",
                d3d12_device_validate_shader_meta_for_stage(device, VK_SHADER_STAGE_COMPUTE_BIT, &spirv.meta), false);
        device->device_info.cooperative_matrix_caps.subgroup[VKD3D_COOPERATIVE_MATRIX_SUBGROUP_32].has_sub16 = true;
        check_bool("GFX12 with sub-16 support accepts 4x4 BFloat16 matrix shader",
                d3d12_device_validate_shader_meta_for_stage(device, VK_SHADER_STAGE_COMPUTE_BIT, &spirv.meta), true);
        device->device_info.cooperative_matrix_caps.subgroup[VKD3D_COOPERATIVE_MATRIX_SUBGROUP_32].has_sub16 = false;
        vkd3d_shader_free_shader_code(&spirv);
    }

    /* Missing shaderBFloat16Type prevents appending BFLOAT16 even if shaderBFloat16CooperativeMatrix is set. */
    device->device_info.shader_bfloat16_features.shaderBFloat16Type = VK_FALSE;
    ext_count = 0;
    d3d12_device_append_linear_algebra_shader_extensions(device, exts, &ext_count);
    check_bool("GFX12 without shaderBFloat16Type does not append BFLOAT16",
            has_target_extension(exts, ext_count, VKD3D_SHADER_TARGET_EXTENSION_BFLOAT16), false);

    /* 5. GFX11 compiles F16 matvec with MIXED_FLOAT_DOT_PRODUCT_FP16_ACC cleanly. */
    init_mock_device_gfx11(device);
    d3d12_device_caps_init_feature_linear_algebra_support(device);
    ret = compile_linalg_fixture_for_device(device, linalg_c3_f16_matvec_dxil,
            sizeof(linalg_c3_f16_matvec_dxil), &spirv);
    check_bool("GFX11 compiles F16 matvec with MIXED_FLOAT_DOT_PRODUCT_FP16_ACC",
            ret == VKD3D_OK && spirv.code != NULL, true);
    if (ret == VKD3D_OK)
        vkd3d_shader_free_shader_code(&spirv);

    vkd3d_free(device);
}

static void check_sub16_spirv(struct d3d12_device *device, const char *label,
        uint32_t rows, uint32_t cols, bool expect_sub16_flag, bool expect_valid)
{
    /* Minimal valid SPIR-V header + CooperativeMatrixKHR capability + TypeInt 32 + 2 constants +
     * OpTypeCooperativeMatrixKHR + OpFunction sentinel. */
    uint32_t words[] =
    {
        0x07230203u, 0x00010500u, 0u, 20u, 0u,
        (2u << 16) | 17u /* SpvOpCapability */, 6022u /* SpvCapabilityCooperativeMatrixKHR */,
        (4u << 16) | 21u /* SpvOpTypeInt */, 1u, 32u, 0u,
        (3u << 16) | 22u /* SpvOpTypeFloat */, 2u, 16u,
        (4u << 16) | 43u /* SpvOpConstant */, 1u, 3u, 3u /* Subgroup scope */,
        (4u << 16) | 43u /* SpvOpConstant */, 1u, 4u, rows,
        (4u << 16) | 43u /* SpvOpConstant */, 1u, 5u, cols,
        (4u << 16) | 43u /* SpvOpConstant */, 1u, 6u, 0u /* Use A */,
        (7u << 16) | 4456u /* SpvOpTypeCooperativeMatrixKHR */, 7u, 2u, 3u, 4u, 5u, 6u,
        (5u << 16) | 54u /* SpvOpFunction */, 0u, 8u, 0u, 0u,
    };
    struct vkd3d_shader_code code;
    char name[128];

    memset(&code, 0, sizeof(code));
    code.code = words;
    code.size = sizeof(words);
    vkd3d_shader_extract_feature_meta(&code);

    snprintf(name, sizeof(name), "meta sub16 flag for %s", label);
    check_bool(name, !!(code.meta.flags & VKD3D_SHADER_META_FLAG_USES_COOPERATIVE_MATRIX_SUB16),
            expect_sub16_flag);
    snprintf(name, sizeof(name), "device meta validation for %s", label);
    check_bool(name, d3d12_device_validate_shader_meta_for_stage(device,
            VK_SHADER_STAGE_COMPUTE_BIT, &code.meta), expect_valid);
}

static void test_sub16_shader_meta_validation(void)
{
    struct d3d12_device *device;

    if (!(device = vkd3d_calloc(1, sizeof(*device))))
    {
        check_bool("allocate the mock device", false, true);
        return;
    }

    init_mock_device_gfx11(device);
    check_sub16_spirv(device, "GFX11 16x16", 16, 16, false, true);
    check_sub16_spirv(device, "GFX11 32x32", 32, 32, false, true);
    check_sub16_spirv(device, "GFX11 16x32", 16, 32, false, true);
    check_sub16_spirv(device, "GFX11 sub-16 8x32", 8, 32, true, false);
    check_sub16_spirv(device, "GFX11 sub-16 16x8", 16, 8, true, false);
    check_sub16_spirv(device, "GFX11 sub-16 4x8", 4, 8, true, false);

    /* A hypothetical device advertising native 8x8x8 sets has_sub16 and admits 8x32. */
    add_multiply_at(&device->device_info.cooperative_matrix_caps,
            VK_COMPONENT_TYPE_FLOAT16_KHR, VK_COMPONENT_TYPE_FLOAT16_KHR,
            VK_COMPONENT_TYPE_FLOAT16_KHR, 8, 8, 8);
    check_sub16_spirv(device, "sub-16 capable device 8x32", 8, 32, true, true);

    /* Stress test: > 300 small constants (1..300) before OpTypeCooperativeMatrixKHR must never
     * evict 16-aligned dimensions while still rejecting sub-16 dimensions. */
    {
        uint32_t words[1600];
        uint32_t case_idx;

        init_mock_device_gfx11(device);
        for (case_idx = 0; case_idx < 2; case_idx++)
        {
            uint32_t rows = case_idx == 0 ? 16u : 8u;
            uint32_t cols = case_idx == 0 ? 16u : 32u;
            bool expect_sub16 = case_idx != 0;
            bool expect_valid = case_idx == 0;
            uint32_t pos = 0;
            uint32_t next_id = 10u;
            uint32_t scope_id, rows_id, cols_id, use_id, mat_id, fn_id, c;
            struct vkd3d_shader_code code;

            words[pos++] = 0x07230203u;
            words[pos++] = 0x00010500u;
            words[pos++] = 0u;
            words[pos++] = 400u;
            words[pos++] = 0u;
            words[pos++] = (2u << 16) | 17u;
            words[pos++] = 6022u;
            words[pos++] = (4u << 16) | 21u;
            words[pos++] = 1u;
            words[pos++] = 32u;
            words[pos++] = 0u;
            words[pos++] = (3u << 16) | 22u;
            words[pos++] = 2u;
            words[pos++] = 16u;

            for (c = 1u; c <= 300u; c++)
            {
                words[pos++] = (4u << 16) | 43u;
                words[pos++] = 1u;
                words[pos++] = next_id++;
                words[pos++] = c;
            }

            scope_id = next_id++;
            words[pos++] = (4u << 16) | 43u;
            words[pos++] = 1u;
            words[pos++] = scope_id;
            words[pos++] = 3u;

            rows_id = next_id++;
            words[pos++] = (4u << 16) | 43u;
            words[pos++] = 1u;
            words[pos++] = rows_id;
            words[pos++] = rows;

            cols_id = next_id++;
            words[pos++] = (4u << 16) | 43u;
            words[pos++] = 1u;
            words[pos++] = cols_id;
            words[pos++] = cols;

            use_id = next_id++;
            words[pos++] = (4u << 16) | 43u;
            words[pos++] = 1u;
            words[pos++] = use_id;
            words[pos++] = 0u;

            mat_id = next_id++;
            words[pos++] = (7u << 16) | 4456u;
            words[pos++] = mat_id;
            words[pos++] = 2u;
            words[pos++] = scope_id;
            words[pos++] = rows_id;
            words[pos++] = cols_id;
            words[pos++] = use_id;

            fn_id = next_id++;
            words[pos++] = (5u << 16) | 54u;
            words[pos++] = 0u;
            words[pos++] = fn_id;
            words[pos++] = 0u;
            words[pos++] = 0u;

            memset(&code, 0, sizeof(code));
            code.code = words;
            code.size = pos * sizeof(uint32_t);
            vkd3d_shader_extract_feature_meta(&code);

            check_bool(case_idx == 0
                    ? "meta sub16 flag for >300 consts + 16x16"
                    : "meta sub16 flag for >300 consts + 8x32",
                    !!(code.meta.flags & VKD3D_SHADER_META_FLAG_USES_COOPERATIVE_MATRIX_SUB16),
                    expect_sub16);
            check_bool(case_idx == 0
                    ? "device meta validation for >300 consts + 16x16"
                    : "device meta validation for >300 consts + 8x32",
                    d3d12_device_validate_shader_meta_for_stage(device,
                            VK_SHADER_STAGE_COMPUTE_BIT, &code.meta),
                    expect_valid);
        }
    }

    vkd3d_free(device);
}

static struct
{
    unsigned int bind_calls;
    unsigned int push_calls;
    unsigned int dispatch_calls;
    unsigned int barrier_calls;
    VkPipelineStageFlags2 last_barrier_src_stage;
    VkPipelineStageFlags2 last_barrier_dst_stage;
    VkPipeline last_pipeline;
    struct vkd3d_linear_algebra_convert_args last_args;
    uint32_t last_gx, last_gy, last_gz;
} g_convert_mock;

static void VKAPI_CALL mock_convert_cmd_bind_pipeline(VkCommandBuffer cmd,
        VkPipelineBindPoint bind_point, VkPipeline pipeline)
{
    (void)cmd;
    (void)bind_point;
    g_convert_mock.bind_calls++;
    g_convert_mock.last_pipeline = pipeline;
}

static void VKAPI_CALL mock_convert_cmd_push_constants(VkCommandBuffer cmd,
        VkPipelineLayout layout, VkShaderStageFlags stage_flags,
        uint32_t offset, uint32_t size, const void *values)
{
    (void)cmd;
    (void)layout;
    (void)stage_flags;
    (void)offset;
    g_convert_mock.push_calls++;
    if (size == sizeof(g_convert_mock.last_args))
        memcpy(&g_convert_mock.last_args, values, size);
}

static void VKAPI_CALL mock_convert_cmd_dispatch(VkCommandBuffer cmd,
        uint32_t gx, uint32_t gy, uint32_t gz)
{
    (void)cmd;
    g_convert_mock.dispatch_calls++;
    g_convert_mock.last_gx = gx;
    g_convert_mock.last_gy = gy;
    g_convert_mock.last_gz = gz;
}

static void VKAPI_CALL mock_convert_cmd_pipeline_barrier2(VkCommandBuffer cmd,
        const VkDependencyInfo *dep_info)
{
    (void)cmd;
    g_convert_mock.barrier_calls++;
    if (dep_info && dep_info->memoryBarrierCount && dep_info->pMemoryBarriers)
    {
        g_convert_mock.last_barrier_src_stage = dep_info->pMemoryBarriers[0].srcStageMask;
        g_convert_mock.last_barrier_dst_stage = dep_info->pMemoryBarriers[0].dstStageMask;
    }
}

static void test_source_layout_and_convert_dispatch(void)
{
    const uint32_t *spirv_code = NULL;
    size_t spirv_size = 0;
    uint32_t stride, min_size;
    struct d3d12_device *device;
    struct d3d12_command_list *list;
    D3D12_LINEAR_ALGEBRA_MATRIX_CONVERSION_INFO descs[2];
    HRESULT hr;

    /* Source layout helper checks: tight packing allowed for row/col major; optimal ignores caller stride. */
    stride = 0;
    min_size = 0;
    check_bool("source layout tight row major 4x5 F16",
            vkd3d_linear_algebra_matrix_source(VKD3D_LINEAR_ALGEBRA_MATRIX_LAYOUT_ROW_MAJOR,
                    VKD3D_LINEAR_ALGEBRA_DATATYPE_FLOAT16, 4, 5, &stride, &min_size), true);
    check_uint("  tight row major 4x5 F16 stride", stride, 10);
    check_uint("  tight row major 4x5 F16 min_size", min_size, 40);

    stride = 16;
    check_bool("source layout padded row major 4x5 F16",
            vkd3d_linear_algebra_matrix_source(VKD3D_LINEAR_ALGEBRA_MATRIX_LAYOUT_ROW_MAJOR,
                    VKD3D_LINEAR_ALGEBRA_DATATYPE_FLOAT16, 4, 5, &stride, &min_size), true);
    check_uint("  padded row major 4x5 F16 stride", stride, 16);
    check_uint("  padded row major 4x5 F16 min_size", min_size, 58);

    stride = 8;
    check_bool("source layout rejects stride < tight width",
            vkd3d_linear_algebra_matrix_source(VKD3D_LINEAR_ALGEBRA_MATRIX_LAYOUT_ROW_MAJOR,
                    VKD3D_LINEAR_ALGEBRA_DATATYPE_FLOAT16, 4, 5, &stride, &min_size), false);

    stride = 4;
    check_bool("source layout mul optimal ignores caller stride",
            vkd3d_linear_algebra_matrix_source(VKD3D_LINEAR_ALGEBRA_MATRIX_LAYOUT_MUL_OPTIMAL,
                    VKD3D_LINEAR_ALGEBRA_DATATYPE_FLOAT16, 4, 5, &stride, &min_size), true);
    check_uint("  mul optimal 4x5 F16 stride", stride, 16);
    check_uint("  mul optimal 4x5 F16 min_size", min_size, 64);

    /* Built-in convert compute shader SPIR-V check + float->int32 upper saturation constants. */
    vkd3d_meta_get_linear_algebra_convert_spirv(&spirv_code, &spirv_size);
    check_bool("convert SPIR-V blob is non-NULL with valid header",
            spirv_code != NULL && spirv_size >= 20 && (spirv_size % 4) == 0 && spirv_code[0] == 0x07230203u,
            true);
    {
        bool has_s32_max_bound = false, has_u32_max_bound = false;
        bool has_old_s32_bound = false, has_old_u32_bound = false;
        size_t word_count = spirv_size / sizeof(uint32_t);
        size_t w = 5;
        float f_s32_exact = 2147483520.0f;
        float f_s32_ovf = 2147483648.0f;
        float f_u32_exact = 4294967040.0f;
        float f_u32_ovf = 4294967296.0f;
        uint32_t s32_exact_res, s32_ovf_res, u32_exact_res, u32_ovf_res;

        while (w < word_count)
        {
            uint32_t wc = spirv_code[w] >> 16;
            uint32_t op = spirv_code[w] & 0xFFFFu;
            if (!wc || w + wc > word_count)
                break;
            if (op == 43u && wc == 4u)
            {
                uint32_t v = spirv_code[w + 3];
                if (v == 0x4F000000u)
                    has_s32_max_bound = true;
                else if (v == 0x4F800000u)
                    has_u32_max_bound = true;
                else if (v == 0x4EFFFFFFu)
                    has_old_s32_bound = true;
                else if (v == 0x4F7FFFFFu)
                    has_old_u32_bound = true;
            }
            w += wc;
        }
        check_bool("convert SPIR-V encodes SINT32 upper clamp 2147483648.0f (0x4F000000)",
                has_s32_max_bound && !has_old_s32_bound, true);
        check_bool("convert SPIR-V encodes UINT32 upper clamp 4294967296.0f (0x4F800000)",
                has_u32_max_bound && !has_old_u32_bound, true);

        s32_exact_res = (f_s32_exact >= 2147483648.0f) ? 0x7FFFFFFFu : (uint32_t)(int32_t)f_s32_exact;
        s32_ovf_res = (f_s32_ovf >= 2147483648.0f) ? 0x7FFFFFFFu : (uint32_t)(int32_t)f_s32_ovf;
        u32_exact_res = (f_u32_exact >= 4294967296.0f) ? 0xFFFFFFFFu : (uint32_t)f_u32_exact;
        u32_ovf_res = (f_u32_ovf >= 4294967296.0f) ? 0xFFFFFFFFu : (uint32_t)f_u32_ovf;
        check_uint("SINT32 exact float boundary 2147483520.0 -> 0x7FFFFF80", s32_exact_res, 0x7FFFFF80u);
        check_uint("SINT32 overflow float boundary 2147483648.0 -> 0x7FFFFFFF", s32_ovf_res, 0x7FFFFFFFu);
        check_uint("UINT32 exact float boundary 4294967040.0 -> 0xFFFFFF00", u32_exact_res, 0xFFFFFF00u);
        check_uint("UINT32 overflow float boundary 4294967296.0 -> 0xFFFFFFFF", u32_ovf_res, 0xFFFFFFFFu);
    }

    /* Command-list validation and Vulkan dispatch checks (offline mock, no GPU). */
    device = vkd3d_calloc(1, sizeof(*device));
    list = vkd3d_calloc(1, sizeof(*list));
    if (!device || !list)
    {
        vkd3d_free(device);
        vkd3d_free(list);
        check_bool("allocate mock device and command list", false, true);
        return;
    }

    init_mock_device_gfx11(device);
    device->meta_ops.device = device;
    pthread_mutex_init(&device->meta_ops.linear_algebra_convert.mutex, NULL);
    device->meta_ops.linear_algebra_convert.vk_pipeline_layout = (VkPipelineLayout)(uintptr_t)0x1001;
    device->meta_ops.linear_algebra_convert.vk_pipeline = (VkPipeline)(uintptr_t)0x2002;
    device->vk_procs.vkCmdBindPipeline = mock_convert_cmd_bind_pipeline;
    device->vk_procs.vkCmdPushConstants = mock_convert_cmd_push_constants;
    device->vk_procs.vkCmdDispatch = mock_convert_cmd_dispatch;
    device->vk_procs.vkCmdPipelineBarrier2 = mock_convert_cmd_pipeline_barrier2;

    list->device = device;
    list->cmd.vk_command_buffer = (VkCommandBuffer)(uintptr_t)0x3003;
    list->is_recording = true;

    /* Valid descriptor template: 4x16 F16 ROW_MAJOR (tight stride 32) -> F8_E4M3FN MUL_OPTIMAL (stride 16, size 64). */
    memset(descs, 0, sizeof(descs));
    descs[0].DestInfo.DestSize = 64;
    descs[0].DestInfo.DestLayout = D3D12_LINEAR_ALGEBRA_MATRIX_LAYOUT_MUL_OPTIMAL;
    descs[0].DestInfo.DestStride = 0;
    descs[0].DestInfo.NumRows = 4;
    descs[0].DestInfo.NumColumns = 16;
    descs[0].DestInfo.DestDataType = D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT8_E4M3FN;
    descs[0].SrcInfo.SrcSize = 128;
    descs[0].SrcInfo.SrcDataType = D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT16;
    descs[0].SrcInfo.SrcLayout = D3D12_LINEAR_ALGEBRA_MATRIX_LAYOUT_ROW_MAJOR;
    descs[0].SrcInfo.SrcStride = 32;
    descs[0].DataDesc.DestVA = 0x10000ull;
    descs[0].DataDesc.SrcVA = 0x20002ull; /* intentionally 2-byte aligned to exercise src_byte_bias */

    /* COPY and closed lists must be rejected. */
    list->type = D3D12_COMMAND_LIST_TYPE_COPY;
    hr = d3d12_command_list_convert_linear_algebra_matrix(list, &descs[0], 1);
    check_uint("ConvertLinearAlgebraMatrix rejects COPY list", (uint32_t)hr, (uint32_t)E_INVALIDARG);

    list->type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    list->is_recording = false;
    hr = d3d12_command_list_convert_linear_algebra_matrix(list, &descs[0], 1);
    check_uint("ConvertLinearAlgebraMatrix rejects closed list", (uint32_t)hr, (uint32_t)E_INVALIDARG);
    list->is_recording = true;

    /* 0 descs is a no-op S_OK; NULL descs with count > 0 is E_INVALIDARG. */
    hr = d3d12_command_list_convert_linear_algebra_matrix(list, NULL, 0);
    check_uint("ConvertLinearAlgebraMatrix 0 descs returns S_OK", (uint32_t)hr, (uint32_t)S_OK);
    hr = d3d12_command_list_convert_linear_algebra_matrix(list, NULL, 1);
    check_uint("ConvertLinearAlgebraMatrix NULL descs with count 1 returns E_INVALIDARG",
            (uint32_t)hr, (uint32_t)E_INVALIDARG);

    /* Atomic pre-validation: if desc[1] is invalid, zero commands are recorded for desc[0]. */
    descs[1] = descs[0];
    descs[1].DataDesc.DestVA = 0x30002ull; /* misaligned DestVA */
    memset(&g_convert_mock, 0, sizeof(g_convert_mock));
    hr = d3d12_command_list_convert_linear_algebra_matrix(list, descs, 2);
    check_uint("ConvertLinearAlgebraMatrix rejects misaligned DestVA in batch",
            (uint32_t)hr, (uint32_t)E_INVALIDARG);
    check_uint("  atomic pre-validation emits 0 dispatches on batch failure",
            g_convert_mock.dispatch_calls, 0);

    /* Intra-descriptor SrcVA/DestVA overlap must be rejected cleanly with 0 dispatches. */
    {
        D3D12_LINEAR_ALGEBRA_MATRIX_CONVERSION_INFO bad = descs[0];

        bad.DataDesc.SrcVA = bad.DataDesc.DestVA;
        memset(&g_convert_mock, 0, sizeof(g_convert_mock));
        hr = d3d12_command_list_convert_linear_algebra_matrix(list, &bad, 1);
        check_uint("ConvertLinearAlgebraMatrix rejects identical SrcVA == DestVA",
                (uint32_t)hr, (uint32_t)E_INVALIDARG);
        check_uint("  identical overlap emits 0 dispatches", g_convert_mock.dispatch_calls, 0);

        bad = descs[0];
        bad.DataDesc.SrcVA = bad.DataDesc.DestVA + 32ull;
        memset(&g_convert_mock, 0, sizeof(g_convert_mock));
        hr = d3d12_command_list_convert_linear_algebra_matrix(list, &bad, 1);
        check_uint("ConvertLinearAlgebraMatrix rejects partial overlap (SrcVA inside Dest)",
                (uint32_t)hr, (uint32_t)E_INVALIDARG);
        check_uint("  partial overlap (Src inside Dest) emits 0 dispatches", g_convert_mock.dispatch_calls, 0);

        bad = descs[0];
        bad.DataDesc.SrcVA = 0x20000ull;
        bad.DataDesc.DestVA = 0x20020ull;
        memset(&g_convert_mock, 0, sizeof(g_convert_mock));
        hr = d3d12_command_list_convert_linear_algebra_matrix(list, &bad, 1);
        check_uint("ConvertLinearAlgebraMatrix rejects partial overlap (DestVA inside Src)",
                (uint32_t)hr, (uint32_t)E_INVALIDARG);
        check_uint("  partial overlap (Dest inside Src) emits 0 dispatches", g_convert_mock.dispatch_calls, 0);

        /* 32-bit src_byte_bias overflow: src_min_size = 0xFFFFFFFE with SrcVA & 3 == 2. */
        memset(&bad, 0, sizeof(bad));
        bad.DestInfo.DestSize = 8;
        bad.DestInfo.DestLayout = D3D12_LINEAR_ALGEBRA_MATRIX_LAYOUT_ROW_MAJOR;
        bad.DestInfo.DestStride = 4;
        bad.DestInfo.NumRows = 2;
        bad.DestInfo.NumColumns = 1;
        bad.DestInfo.DestDataType = D3D12_LINEAR_ALGEBRA_DATATYPE_UINT8;
        bad.SrcInfo.SrcSize = 0xFFFFFFFEu;
        bad.SrcInfo.SrcDataType = D3D12_LINEAR_ALGEBRA_DATATYPE_UINT8;
        bad.SrcInfo.SrcLayout = D3D12_LINEAR_ALGEBRA_MATRIX_LAYOUT_ROW_MAJOR;
        bad.SrcInfo.SrcStride = 0xFFFFFFFDu;
        bad.DataDesc.DestVA = 0x100000000ull;
        bad.DataDesc.SrcVA = 0x200000002ull;
        memset(&g_convert_mock, 0, sizeof(g_convert_mock));
        hr = d3d12_command_list_convert_linear_algebra_matrix(list, &bad, 1);
        check_uint("ConvertLinearAlgebraMatrix rejects 32-bit src_byte_bias overflow",
                (uint32_t)hr, (uint32_t)E_INVALIDARG);
        check_uint("  src_byte_bias overflow emits 0 dispatches", g_convert_mock.dispatch_calls, 0);

        /* 64-bit DestVA range wrap must be rejected cleanly. */
        bad = descs[0];
        bad.DataDesc.DestVA = UINT64_MAX - 31ull;
        memset(&g_convert_mock, 0, sizeof(g_convert_mock));
        hr = d3d12_command_list_convert_linear_algebra_matrix(list, &bad, 1);
        check_uint("ConvertLinearAlgebraMatrix rejects 64-bit DestVA wrap",
                (uint32_t)hr, (uint32_t)E_INVALIDARG);
        check_uint("  DestVA wrap emits 0 dispatches", g_convert_mock.dispatch_calls, 0);
    }

    /* Valid DIRECT single-desc dispatch + deferred COPY_DEST -> RESOURCE RAW hazard flush
     * and shader_resource_execution_stages_are_idle clearing. */
    memset(&g_convert_mock, 0, sizeof(g_convert_mock));
    list->transfer_batch.read_after_write_hazard_stages = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    list->transfer_batch.shader_resource_execution_stages_are_idle = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    hr = d3d12_command_list_convert_linear_algebra_matrix(list, &descs[0], 1);
    check_uint("ConvertLinearAlgebraMatrix DIRECT returns S_OK", (uint32_t)hr, (uint32_t)S_OK);
    check_uint("  DIRECT flushes deferred transfer RAW hazard barrier", g_convert_mock.barrier_calls, 1);
    check_bool("  deferred RAW barrier srcStage is COPY_BIT",
            g_convert_mock.last_barrier_src_stage == VK_PIPELINE_STAGE_2_COPY_BIT, true);
    check_bool("  deferred RAW barrier dstStage is COMPUTE_SHADER_BIT",
            g_convert_mock.last_barrier_dst_stage == VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, true);
    check_bool("  DIRECT clears read_after_write_hazard_stages",
            list->transfer_batch.read_after_write_hazard_stages == 0, true);
    check_bool("  DIRECT clears shader_resource_execution_stages_are_idle",
            list->transfer_batch.shader_resource_execution_stages_are_idle == VK_PIPELINE_STAGE_NONE, true);
    check_uint("  DIRECT binds pipeline once", g_convert_mock.bind_calls, 1);
    check_uint("  DIRECT pushes constants once", g_convert_mock.push_calls, 1);
    check_uint("  DIRECT dispatches once", g_convert_mock.dispatch_calls, 1);
    check_uint("  DIRECT computes src_byte_bias=2", g_convert_mock.last_args.src_byte_bias, 2);
    check_uint("  DIRECT aligns src_va down to 4 bytes", (uint32_t)(g_convert_mock.last_args.src_va & 3ull), 0);
    check_uint("  DIRECT total_dst_words=16", g_convert_mock.last_args.total_dst_words, 16);
    check_uint("  DIRECT dispatch groups_x=1", g_convert_mock.last_gx, 1);

    /* COMPUTE non-overlapping 2-desc batch emits 0 inter-desc barriers. */
    list->type = D3D12_COMMAND_LIST_TYPE_COMPUTE;
    descs[1] = descs[0];
    descs[1].DataDesc.DestVA = 0x40000ull;
    descs[1].DataDesc.SrcVA = 0x50000ull;
    memset(&g_convert_mock, 0, sizeof(g_convert_mock));
    hr = d3d12_command_list_convert_linear_algebra_matrix(list, descs, 2);
    check_uint("ConvertLinearAlgebraMatrix COMPUTE non-overlapping batch returns S_OK",
            (uint32_t)hr, (uint32_t)S_OK);
    check_uint("  non-overlapping batch dispatches twice", g_convert_mock.dispatch_calls, 2);
    check_uint("  non-overlapping batch emits 0 inter-desc barriers", g_convert_mock.barrier_calls, 0);

    /* Overlapping 2-desc batch (desc[1] reads desc[0]'s destination) emits 1 compute barrier. */
    descs[1].DataDesc.SrcVA = descs[0].DataDesc.DestVA;
    descs[1].SrcInfo.SrcLayout = D3D12_LINEAR_ALGEBRA_MATRIX_LAYOUT_MUL_OPTIMAL;
    descs[1].SrcInfo.SrcDataType = D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT8_E4M3FN;
    descs[1].SrcInfo.SrcSize = 64;
    descs[1].SrcInfo.SrcStride = 0;
    memset(&g_convert_mock, 0, sizeof(g_convert_mock));
    hr = d3d12_command_list_convert_linear_algebra_matrix(list, descs, 2);
    check_uint("ConvertLinearAlgebraMatrix COMPUTE overlapping batch returns S_OK",
            (uint32_t)hr, (uint32_t)S_OK);
    check_uint("  overlapping batch dispatches twice", g_convert_mock.dispatch_calls, 2);
    check_uint("  overlapping batch emits 1 inter-desc barrier", g_convert_mock.barrier_calls, 1);

    pthread_mutex_destroy(&device->meta_ops.linear_algebra_convert.mutex);
    vkd3d_free(list);
    vkd3d_free(device);
}

static void test_abi_1_17_engine_table(const char *dll_path)
{
    check_uint("BC250_VKD3D_ENGINE_ABI_MINOR is 17", BC250_VKD3D_ENGINE_ABI_MINOR, 17u);
    check_uint("BC250_VKD3D_ENGINE_FUNCS_SIZE_1_17 extends 1.16 by 2 pointers",
            BC250_VKD3D_ENGINE_FUNCS_SIZE_1_17,
            BC250_VKD3D_ENGINE_FUNCS_SIZE_1_16 + 2u * (uint32_t)sizeof(void *));
    check_bool("vkd3d_shader_get_revision() is non-zero", vkd3d_shader_get_revision(NULL) != 0, true);

    if (!dll_path || !dll_path[0])
        return;

    {
        HMODULE dll = LoadLibraryA(dll_path);
        PFN_BC250_VKD3D_ENGINE_GET_FUNCS get_funcs;
        BC250_VKD3D_ENGINE_FUNCS funcs;
        D3D12_LINEAR_ALGEBRA_MATRIX_CONVERSION_DEST_INFO dest;
        size_t k;
        bool tail_untouched;

        check_bool("LoadLibraryA(amdgpu_wddm_vkd3d.dll)", dll != NULL, true);
        if (!dll)
            return;

        get_funcs = (PFN_BC250_VKD3D_ENGINE_GET_FUNCS)(void *)GetProcAddress(
                dll, BC250_VKD3D_ENGINE_GET_FUNCS_NAME);
        check_bool("GetProcAddress(Bc250Vkd3dEngineGetFuncs)", get_funcs != NULL, true);
        if (!get_funcs)
        {
            FreeLibrary(dll);
            return;
        }

        /* ABI 1.12..1.16 callers must see NULL for both 1.17 entries and untouched tail when passing SIZE_1_16. */
        memset(&funcs, 0xaa, sizeof(funcs));
        funcs.Size = sizeof(funcs);
        check_bool("ABI 1.12 caller gets NULL 1.17 entries",
                get_funcs((1u << 16) | 12u, &funcs) == S_OK &&
                funcs.QueryImageSurface != NULL &&
                funcs.GetLinearAlgebraMatrixConversionDestinationInfo == NULL &&
                funcs.ConvertLinearAlgebraMatrix == NULL, true);

        memset(&funcs, 0xaa, sizeof(funcs));
        funcs.Size = sizeof(funcs);
        check_bool("ABI 1.16 caller gets 1.16 entries and NULL 1.17 entries",
                get_funcs((1u << 16) | 16u, &funcs) == S_OK &&
                funcs.QueryQueueSubmissionState != NULL &&
                funcs.GetLinearAlgebraMatrixConversionDestinationInfo == NULL &&
                funcs.ConvertLinearAlgebraMatrix == NULL, true);

        memset(&funcs, 0x5a, sizeof(funcs));
        funcs.Size = BC250_VKD3D_ENGINE_FUNCS_SIZE_1_16;
        check_bool("ABI 1.17 caller with SIZE_1_16 succeeds",
                get_funcs((1u << 16) | 17u, &funcs) == S_OK &&
                funcs.Size == BC250_VKD3D_ENGINE_FUNCS_SIZE_1_16 &&
                funcs.QueryQueueSubmissionState != NULL, true);
        tail_untouched = true;
        for (k = BC250_VKD3D_ENGINE_FUNCS_SIZE_1_16; k < sizeof(funcs); k++)
            tail_untouched &= (((const BYTE *)&funcs)[k] == 0x5a);
        check_bool("ABI 1.17 with SIZE_1_16 leaves 1.17 tail bytes untouched", tail_untouched, true);

        /* ABI 1.17 caller with full table receives both entry points. */
        memset(&funcs, 0, sizeof(funcs));
        funcs.Size = sizeof(funcs);
        check_bool("ABI 1.17 caller receives both Linear Algebra entry points",
                get_funcs((1u << 16) | 17u, &funcs) == S_OK &&
                funcs.AbiVersion == BC250_VKD3D_ENGINE_ABI_VERSION &&
                funcs.GetLinearAlgebraMatrixConversionDestinationInfo != NULL &&
                funcs.ConvertLinearAlgebraMatrix != NULL, true);

        if (funcs.GetLinearAlgebraMatrixConversionDestinationInfo && funcs.ConvertLinearAlgebraMatrix)
        {
            memset(&dest, 0, sizeof(dest));
            dest.DestSize = 1234u;
            dest.DestLayout = D3D12_LINEAR_ALGEBRA_MATRIX_LAYOUT_MUL_OPTIMAL;
            dest.DestDataType = D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT16;
            dest.NumRows = 16;
            dest.NumColumns = 16;
            funcs.GetLinearAlgebraMatrixConversionDestinationInfo(NULL, &dest);
            check_uint("ABI 1.17 GetDestInfo(NULL device) zeroes DestSize", dest.DestSize, 0);

            check_uint("ABI 1.17 ConvertLinearAlgebraMatrix(NULL list) returns E_INVALIDARG",
                    (uint32_t)funcs.ConvertLinearAlgebraMatrix(NULL, NULL, 0), (uint32_t)E_INVALIDARG);
        }

        FreeLibrary(dll);
    }
}

int main(int argc, char **argv)
{
    const char *dll_path = NULL;
    int i;

    for (i = 1; i < argc; i++)
    {
        if (strcmp(argv[i], "--negative-control") == 0)
            negative_control = true;
        else
            dll_path = argv[i];
    }

    test_component_mapping();
    test_entry_normalisation();
    test_cache_recording();
    test_fsr4_gate();
    test_wmma_gate_clear_list();
    test_idl_contract();
    test_layout_constants_mirror_the_idl();
    test_barrier_sync_compute_scopes();
    test_destination_layout();
    test_tier_per_ip();
    test_tier_matrix_shapes();
    test_feature_support();
    test_conversion_destination_info();
    test_coopmat_maintenance1_option();
    test_shader_options_and_end_to_end_compile();
    test_sub16_shader_meta_validation();
    test_source_layout_and_convert_dispatch();
    test_abi_1_17_engine_table(dll_path);

    printf("%s: %u checks, %u failures.\n", failures ? "FAILED" : "PASSED", checks, failures);
    return failures ? 1 : 0;
}
