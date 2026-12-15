/* SPDX-License-Identifier: MIT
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
#include "vkd3d_barrier_sync.h"
#include "vkd3d_linear_algebra_layout.h"
#include "vkd3d_coopmat_options.h"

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

/* The gate's effect on a device, which is what every consumer after it reads. A part that fails the
 * gate must keep no cooperative matrix feature and no cooperative matrix extension: a bit left on
 * would reach vkCreateDevice without VK_KHR_cooperative_matrix beside it. */
static void test_wmma_gate_clear_list(void)
{
    struct d3d12_device *device;

    if (!(device = vkd3d_calloc(1, sizeof(*device))))
    {
        check_bool("allocate the mock device", false, true);
        return;
    }

    /* Cooperative matrix declared, nothing in the capability cache: the gate refuses the device. */
    device->device_info.vulkan_1_2_properties.driverID = VK_DRIVER_ID_MESA_RADV;
    set_every_cooperative_matrix_feature(device);
    check_bool("a device with no capability entry fails the gate", apply_wmma_gate(device), false);
    check_every_cooperative_matrix_feature("a refused device clears", device, false);

    /* The same bits on a part that meets the minimum: the gate keeps every one of them. */
    memset(device, 0, sizeof(*device));
    device->device_info.vulkan_1_2_properties.driverID = VK_DRIVER_ID_MESA_RADV;
    profile_wmma_with_fp8(&device->device_info.cooperative_matrix_caps, true);
    set_every_cooperative_matrix_feature(device);
    check_bool("a device with native FP8 passes the gate", apply_wmma_gate(device), true);
    check_every_cooperative_matrix_feature("a passing device keeps", device, true);

    /* The extension taken away before the gate runs, which is what VKD3D_DISABLE_EXTENSIONS does: the
     * cooperative matrix features are never chained into the query, so cooperativeMatrix reads false,
     * while the bfloat16 and float8 extensions are chained on their own and keep their cooperative
     * matrix bits. Those bits must go as well. A device that asks for a bfloat16 or float8 cooperative
     * matrix without VK_KHR_cooperative_matrix beside it is the same fault the refusal path closed.
     * The capability cache is filled with a profile that would pass, so that the only reason the gate
     * refuses is the missing extension. */
    memset(device, 0, sizeof(*device));
    device->device_info.vulkan_1_2_properties.driverID = VK_DRIVER_ID_MESA_RADV;
    profile_wmma_with_fp8(&device->device_info.cooperative_matrix_caps, true);
    set_every_cooperative_matrix_feature(device);
    device->device_info.cooperative_matrix_features.cooperativeMatrix = VK_FALSE;
    device->vk_info.KHR_cooperative_matrix = false;
    check_bool("a device without the extension fails the gate", apply_wmma_gate(device), false);
    check_every_cooperative_matrix_feature("a device without the extension clears", device, false);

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
    device->device_info.shader_float8_features.shaderFloat8CooperativeMatrix =
            native_fp8 ? VK_TRUE : VK_FALSE;
    device->device_info.shader_bfloat16_features.shaderBFloat16CooperativeMatrix =
            native_bfloat16 ? VK_TRUE : VK_FALSE;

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
    device->device_info.cooperative_matrix_features.cooperativeMatrix = VK_TRUE;
    device->device_info.cooperative_matrix_maintenance1_features.cooperativeMatrixConversions = VK_TRUE;
    device->device_info.cooperative_matrix_maintenance1_features.cooperativeMatrixGetCoordinate = VK_TRUE;
    device->device_info.long_vector_features.longVector = VK_TRUE;
    device->device_info.shader_atomic_float_features.shaderBufferFloat32AtomicAdd = VK_TRUE;
    device->device_info.shader_atomic_float_features.shaderSharedFloat32AtomicAdd = VK_TRUE;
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

    /* The gate is not loosened by any of this. It reads the 8-bit float multiply at exactly 16x16x16,
     * so a part that moved that row loses cooperative matrix before the decision is reached. */
    init_mock_device_gfx11_7(device);
    device->device_info.cooperative_matrix_caps.subgroup[VKD3D_COOPERATIVE_MATRIX_SUBGROUP_32]
            .mul_16x16x16[VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT8_E4M3]
            [VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT8_E4M3] = 0;
    apply_wmma_gate(device);
    check_bool("a part whose E4M3 row is not at 16x16x16 loses cooperative matrix at the gate",
            !!device->device_info.cooperative_matrix_features.cooperativeMatrix, false);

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

    /* GFX11 and GFX11_5 serve no native FP8 cooperative matrix. The gate needs an 8-bit A and B type,
     * which without native FP8 only the extended emulation build offers, so in the shipped build these
     * parts lose cooperative matrix at the gate and cannot carry the tier whatever else they serve.
     * This is the coupling the engine has today, not a property of the hardware. */
    init_mock_device_gfx11(device);
#ifdef VKD3D_ENABLE_EXTENDED_EMULATION
    check_bool("GFX11 passes the gate with the extended emulation and has the capabilities",
            d3d12_device_supports_linear_algebra_vulkan_caps(device), true);
#else
    check_bool("GFX11 loses cooperative matrix at the FSR4 gate in the shipped build",
            device->device_info.cooperative_matrix_features.cooperativeMatrix == VK_TRUE, false);
    check_bool("GFX11 therefore has no Linear Algebra Vulkan capabilities",
            d3d12_device_supports_linear_algebra_vulkan_caps(device), false);
#endif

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

    /* The tier itself. The shader translator cannot emit DXIL 322..342 yet, so every profile answers
     * NOT_SUPPORTED however complete its Vulkan capabilities are. These are the checks that flip when
     * the translator can emit those opcodes. */
    init_mock_device_gfx10(device);
    check_uint("GFX10 tier", d3d12_device_determine_linear_algebra_tier(device),
            D3D12_LINEAR_ALGEBRA_TIER_NOT_SUPPORTED);
    init_mock_device_gfx11(device);
    check_uint("GFX11 tier without a translator", d3d12_device_determine_linear_algebra_tier(device),
            D3D12_LINEAR_ALGEBRA_TIER_NOT_SUPPORTED);
    init_mock_device_gfx11_7(device);
    check_uint("GFX11_7 tier without a translator", d3d12_device_determine_linear_algebra_tier(device),
            D3D12_LINEAR_ALGEBRA_TIER_NOT_SUPPORTED);
    init_mock_device_gfx12(device);
    check_uint("GFX12 tier without a translator", d3d12_device_determine_linear_algebra_tier(device),
            D3D12_LINEAR_ALGEBRA_TIER_NOT_SUPPORTED);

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

    /* A part with every Vulkan capability the decision asks for: the answers below are what it gets,
     * and they are the answers of a device without the tier. */
    init_mock_device_gfx11_7(device);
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
}

int main(int argc, char **argv)
{
    if (argc > 1 && strcmp(argv[1], "--negative-control") == 0)
        negative_control = true;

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

    printf("%s: %u checks, %u failures.\n", failures ? "FAILED" : "PASSED", checks, failures);
    return failures ? 1 : 0;
}
