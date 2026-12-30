/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: LGPL-2.1-or-later
 *
 * Cooperative matrix capability cache.
 *
 * The Vulkan cooperative matrix property lists are queried once per physical device and distilled
 * here into a fixed-size, allocation-free form. Every consumer reads this cache instead of calling
 * Vulkan again: the FSR4 / AGS WMMA gate (vkd3d_cooperative_matrix_supports_fsr4_minimum) and the
 * HLSL Linear Algebra tier.
 *
 * Nothing here knows about a GPU vendor, a PCI id or a board. The caller gives Vulkan properties and
 * reads capability answers.
 */

#ifndef __VKD3D_COOPERATIVE_MATRIX_H
#define __VKD3D_COOPERATIVE_MATRIX_H

#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include <vulkan/vulkan_core.h>

/* The component types a D3D12 matrix can carry. Vulkan knows more (FLOAT64, the 64-bit integers, the
 * packed NV types, FP6 and FP4); those have no D3D12_LINEAR_ALGEBRA_DATATYPE and are recorded as
 * UNKNOWN, which no capability answer reads. */
enum vkd3d_cooperative_matrix_component
{
    VKD3D_COOPERATIVE_MATRIX_COMPONENT_UNKNOWN = 0,
    VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT16,
    VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT32,
    VKD3D_COOPERATIVE_MATRIX_COMPONENT_BFLOAT16,
    VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT8_E4M3,
    VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT8_E5M2,
    VKD3D_COOPERATIVE_MATRIX_COMPONENT_SINT8,
    VKD3D_COOPERATIVE_MATRIX_COMPONENT_UINT8,
    VKD3D_COOPERATIVE_MATRIX_COMPONENT_SINT16,
    VKD3D_COOPERATIVE_MATRIX_COMPONENT_UINT16,
    VKD3D_COOPERATIVE_MATRIX_COMPONENT_SINT32,
    VKD3D_COOPERATIVE_MATRIX_COMPONENT_UINT32,
    VKD3D_COOPERATIVE_MATRIX_COMPONENT_COUNT,
};

/* Where a component type was seen in a matrix of any shape. */
enum vkd3d_cooperative_matrix_use_flag
{
    VKD3D_COOPERATIVE_MATRIX_USE_FLAG_A      = 0x1u,
    VKD3D_COOPERATIVE_MATRIX_USE_FLAG_B      = 0x2u,
    VKD3D_COOPERATIVE_MATRIX_USE_FLAG_C      = 0x4u,
    VKD3D_COOPERATIVE_MATRIX_USE_FLAG_RESULT = 0x8u,
};

/* The square tile shapes the engine forms a matrix in. One per shape that
 * D3D12LinearAlgebraRuntimeFeatureSupport, the DirectX-Specs runtime document, guarantees under
 * Native Matrix Dimensions: an implementation reports at least one
 * shape whose every component is 16 or less for a type of 16 bits or more, and 32 elements or less for
 * a type narrower than 16 bits. Each component of a reported shape is a power of two, so a reported
 * shape divides the guaranteed shape of its type in every dimension, and an application matrix of that
 * shape is accepted. */
enum vkd3d_cooperative_matrix_shape
{
    VKD3D_COOPERATIVE_MATRIX_SHAPE_16 = 0,
    VKD3D_COOPERATIVE_MATRIX_SHAPE_32 = 1,
    VKD3D_COOPERATIVE_MATRIX_SHAPE_COUNT,
};

static inline uint32_t vkd3d_cooperative_matrix_shape_size(enum vkd3d_cooperative_matrix_shape shape)
{
    return shape == VKD3D_COOPERATIVE_MATRIX_SHAPE_32 ? 32u : 16u;
}

/* The shape the specification guarantees for one component type. A narrower type packs more elements
 * into the same register width, so its guaranteed tile is the larger one. */
static inline enum vkd3d_cooperative_matrix_shape vkd3d_cooperative_matrix_component_shape(
        enum vkd3d_cooperative_matrix_component component)
{
    switch (component)
    {
        case VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT8_E4M3:
        case VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT8_E5M2:
        case VKD3D_COOPERATIVE_MATRIX_COMPONENT_SINT8:
        case VKD3D_COOPERATIVE_MATRIX_COMPONENT_UINT8:
            return VKD3D_COOPERATIVE_MATRIX_SHAPE_32;

        default:
            return VKD3D_COOPERATIVE_MATRIX_SHAPE_16;
    }
}

/* The shape a whole multiply is guaranteed at. The guarantee of a type covers the shapes reported for
 * that type, so a row with an 8-bit input is guaranteed only at the 8-bit shape, whatever the width of
 * its accumulator. The engine therefore asks at the largest shape any of the row's types needs. */
static inline enum vkd3d_cooperative_matrix_shape vkd3d_cooperative_matrix_multiply_shape(
        enum vkd3d_cooperative_matrix_component a_type, enum vkd3d_cooperative_matrix_component b_type,
        enum vkd3d_cooperative_matrix_component acc_type)
{
    enum vkd3d_cooperative_matrix_shape shape = vkd3d_cooperative_matrix_component_shape(a_type);
    enum vkd3d_cooperative_matrix_shape b_shape = vkd3d_cooperative_matrix_component_shape(b_type);
    enum vkd3d_cooperative_matrix_shape acc_shape = vkd3d_cooperative_matrix_component_shape(acc_type);

    if (b_shape > shape)
        shape = b_shape;
    if (acc_shape > shape)
        shape = acc_shape;
    return shape;
}

/* The subgroup sizes the engine asks about. A Vulkan implementation without
 * VkPhysicalDeviceCooperativeMatrixMaintenance1FeaturesEXT::cooperativeMatrixProperties2 serves one
 * list that is not specific to a subgroup size, so that list fills every bucket. */
enum vkd3d_cooperative_matrix_subgroup
{
    VKD3D_COOPERATIVE_MATRIX_SUBGROUP_32 = 0,
    VKD3D_COOPERATIVE_MATRIX_SUBGROUP_64 = 1,
    VKD3D_COOPERATIVE_MATRIX_SUBGROUP_COUNT,
};

static inline uint32_t vkd3d_cooperative_matrix_subgroup_size(
        enum vkd3d_cooperative_matrix_subgroup subgroup)
{
    return subgroup == VKD3D_COOPERATIVE_MATRIX_SUBGROUP_64 ? 64u : 32u;
}

/* One Vulkan property entry, normalised: the two Vulkan property structures differ in field names and
 * in whether the shape is a size or a granularity, and nothing downstream needs to know which served
 * the list. */
struct vkd3d_cooperative_matrix_entry
{
    enum vkd3d_cooperative_matrix_component a_type;
    enum vkd3d_cooperative_matrix_component b_type;
    enum vkd3d_cooperative_matrix_component c_type;
    enum vkd3d_cooperative_matrix_component result_type;
    uint32_t m;
    uint32_t n;
    uint32_t k;
    bool subgroup_scope;
};

struct vkd3d_cooperative_matrix_subgroup_caps
{
    /* The list for this subgroup size was retrieved. A device can serve an empty list. */
    bool queried;
    /* Bit (1u << t) of mul_16x16x16[a][b] means: a 16x16x16 multiply in subgroup scope with matrix A
     * of component type a, matrix B of component type b, and the accumulator and the result both of
     * component type t. A Vulkan entry whose ResultType differs from its CType has no D3D12 form -
     * D3D12_LINEAR_ALGEBRA_WAVE_MATRIX_MULTIPLY_INPUTS carries one AccumulatorComponentType - and is
     * not recorded here.
     *
     * This record holds that one shape and no other. Only the FSR4 / AGS WMMA gate reads it, and it
     * goes with that gate's own capability input. Every other consumer reads mul below. */
    uint32_t mul_16x16x16[VKD3D_COOPERATIVE_MATRIX_COMPONENT_COUNT][VKD3D_COOPERATIVE_MATRIX_COMPONENT_COUNT];
    /* Bit (1u << t) of mul[s][a][b] means: the implementation reports a subgroup-scope multiply with
     * those three component types whose every component divides the size of shape s, so the engine
     * will be able to form a matrix of shape s out of it. A shape that divides 16 also divides 32, so
     * a multiply recorded at VKD3D_COOPERATIVE_MATRIX_SHAPE_16 is recorded at SHAPE_32 as well, and one
     * lookup at the shape the multiply is guaranteed at answers the question. */
    uint32_t mul[VKD3D_COOPERATIVE_MATRIX_SHAPE_COUNT][VKD3D_COOPERATIVE_MATRIX_COMPONENT_COUNT]
            [VKD3D_COOPERATIVE_MATRIX_COMPONENT_COUNT];
    /* Per component type, the vkd3d_cooperative_matrix_use_flag bits seen in a matrix of ANY shape and
     * ANY scope. The FSR4 gate reads it: a driver may expose an 8-bit type only in a shape the engine
     * does not use, and that still means the type works. */
    uint8_t any_shape_use_mask[VKD3D_COOPERATIVE_MATRIX_COMPONENT_COUNT];
    /* Whether any reported subgroup-scope multiply has a dimension smaller than 16. Devices whose
     * smallest native tile is 16x16x16 leave this false, so sub-16 shaders are rejected before driver
     * NIR lowering. */
    bool has_sub16;
};

struct vkd3d_cooperative_matrix_caps
{
    /* VK_KHR_cooperative_matrix is present and every property query succeeded. A failed query leaves
     * this false and every bucket empty, so each consumer refuses. */
    bool supported;
    /* The cooperativeMatrixProperties2 query served the lists, one per subgroup size. */
    bool properties2;
    struct vkd3d_cooperative_matrix_subgroup_caps subgroup[VKD3D_COOPERATIVE_MATRIX_SUBGROUP_COUNT];
};

static inline enum vkd3d_cooperative_matrix_component vkd3d_cooperative_matrix_component_from_vk(
        VkComponentTypeKHR vk_component)
{
    switch (vk_component)
    {
        case VK_COMPONENT_TYPE_FLOAT16_KHR:     return VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT16;
        case VK_COMPONENT_TYPE_FLOAT32_KHR:     return VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT32;
        case VK_COMPONENT_TYPE_BFLOAT16_KHR:    return VKD3D_COOPERATIVE_MATRIX_COMPONENT_BFLOAT16;
        case VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT: return VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT8_E4M3;
        case VK_COMPONENT_TYPE_FLOAT8_E5M2_EXT: return VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT8_E5M2;
        case VK_COMPONENT_TYPE_SINT8_KHR:       return VKD3D_COOPERATIVE_MATRIX_COMPONENT_SINT8;
        case VK_COMPONENT_TYPE_UINT8_KHR:       return VKD3D_COOPERATIVE_MATRIX_COMPONENT_UINT8;
        case VK_COMPONENT_TYPE_SINT16_KHR:      return VKD3D_COOPERATIVE_MATRIX_COMPONENT_SINT16;
        case VK_COMPONENT_TYPE_UINT16_KHR:      return VKD3D_COOPERATIVE_MATRIX_COMPONENT_UINT16;
        case VK_COMPONENT_TYPE_SINT32_KHR:      return VKD3D_COOPERATIVE_MATRIX_COMPONENT_SINT32;
        case VK_COMPONENT_TYPE_UINT32_KHR:      return VKD3D_COOPERATIVE_MATRIX_COMPONENT_UINT32;
        default:                                return VKD3D_COOPERATIVE_MATRIX_COMPONENT_UNKNOWN;
    }
}

static inline void vkd3d_cooperative_matrix_caps_reset(struct vkd3d_cooperative_matrix_caps *caps)
{
    memset(caps, 0, sizeof(*caps));
}

/* VkCooperativeMatrixPropertiesKHR gives exact sizes and its own scope. */
static inline struct vkd3d_cooperative_matrix_entry vkd3d_cooperative_matrix_entry_from_properties(
        const VkCooperativeMatrixPropertiesKHR *props)
{
    struct vkd3d_cooperative_matrix_entry entry;

    entry.a_type = vkd3d_cooperative_matrix_component_from_vk(props->AType);
    entry.b_type = vkd3d_cooperative_matrix_component_from_vk(props->BType);
    entry.c_type = vkd3d_cooperative_matrix_component_from_vk(props->CType);
    entry.result_type = vkd3d_cooperative_matrix_component_from_vk(props->ResultType);
    entry.m = props->MSize;
    entry.n = props->NSize;
    entry.k = props->KSize;
    entry.subgroup_scope = props->scope == VK_SCOPE_SUBGROUP_KHR;
    return entry;
}

/* VkCooperativeMatrixProperties2EXT gives granularities for one subgroup size, always in subgroup
 * scope. A granularity that divides 16 means the implementation can form a 16x16x16 matrix out of
 * that granularity, so the shape is reported as 16. */
static inline struct vkd3d_cooperative_matrix_entry vkd3d_cooperative_matrix_entry_from_properties2(
        const VkCooperativeMatrixProperties2EXT *props)
{
    struct vkd3d_cooperative_matrix_entry entry;

    entry.a_type = vkd3d_cooperative_matrix_component_from_vk(props->AType);
    entry.b_type = vkd3d_cooperative_matrix_component_from_vk(props->BType);
    entry.c_type = vkd3d_cooperative_matrix_component_from_vk(props->CType);
    entry.result_type = vkd3d_cooperative_matrix_component_from_vk(props->ResultType);
    entry.m = props->MGranularity && 16u % props->MGranularity == 0 ? 16u : props->MGranularity;
    entry.n = props->NGranularity && 16u % props->NGranularity == 0 ? 16u : props->NGranularity;
    entry.k = props->KGranularity && 16u % props->KGranularity == 0 ? 16u : props->KGranularity;
    entry.subgroup_scope = true;
    return entry;
}

static inline void vkd3d_cooperative_matrix_caps_add_entry(struct vkd3d_cooperative_matrix_caps *caps,
        enum vkd3d_cooperative_matrix_subgroup subgroup, const struct vkd3d_cooperative_matrix_entry *entry)
{
    struct vkd3d_cooperative_matrix_subgroup_caps *bucket = &caps->subgroup[subgroup];
    unsigned int shape;

    bucket->any_shape_use_mask[entry->a_type] |= VKD3D_COOPERATIVE_MATRIX_USE_FLAG_A;
    bucket->any_shape_use_mask[entry->b_type] |= VKD3D_COOPERATIVE_MATRIX_USE_FLAG_B;
    bucket->any_shape_use_mask[entry->c_type] |= VKD3D_COOPERATIVE_MATRIX_USE_FLAG_C;
    bucket->any_shape_use_mask[entry->result_type] |= VKD3D_COOPERATIVE_MATRIX_USE_FLAG_RESULT;

    if (!entry->subgroup_scope)
        return;
    if (entry->c_type == VKD3D_COOPERATIVE_MATRIX_COMPONENT_UNKNOWN || entry->c_type != entry->result_type)
        return;
    if (!entry->m || !entry->n || !entry->k)
        return;

    if (entry->m < 16u || entry->n < 16u || entry->k < 16u)
        bucket->has_sub16 = true;

    for (shape = 0; shape < VKD3D_COOPERATIVE_MATRIX_SHAPE_COUNT; shape++)
    {
        uint32_t size = vkd3d_cooperative_matrix_shape_size(shape);

        if (size % entry->m || size % entry->n || size % entry->k)
            continue;

        bucket->mul[shape][entry->a_type][entry->b_type] |= 1u << entry->c_type;
    }

    if (entry->m == 16 && entry->n == 16 && entry->k == 16)
        bucket->mul_16x16x16[entry->a_type][entry->b_type] |= 1u << entry->c_type;
}

/* Whether the implementation performs the multiply at exactly 16x16x16. The FSR4 / AGS WMMA gate asks
 * this and nothing else does: the shaders behind that gate are written for that one shape. */
static inline bool vkd3d_cooperative_matrix_caps_has_multiply(const struct vkd3d_cooperative_matrix_caps *caps,
        enum vkd3d_cooperative_matrix_subgroup subgroup, enum vkd3d_cooperative_matrix_component a_type,
        enum vkd3d_cooperative_matrix_component b_type, enum vkd3d_cooperative_matrix_component acc_type)
{
    return !!(caps->subgroup[subgroup].mul_16x16x16[a_type][b_type] & (1u << acc_type));
}

/* Whether the implementation performs the multiply at the shape the specification guarantees for it.
 * This is the question a capability answer asks: an application names the matrix shape, and the engine
 * may form any shape a reported shape divides. */
static inline bool vkd3d_cooperative_matrix_caps_performs_multiply(
        const struct vkd3d_cooperative_matrix_caps *caps, enum vkd3d_cooperative_matrix_subgroup subgroup,
        enum vkd3d_cooperative_matrix_component a_type, enum vkd3d_cooperative_matrix_component b_type,
        enum vkd3d_cooperative_matrix_component acc_type)
{
    enum vkd3d_cooperative_matrix_shape shape = vkd3d_cooperative_matrix_multiply_shape(a_type, b_type,
            acc_type);

    return !!(caps->subgroup[subgroup].mul[shape][a_type][b_type] & (1u << acc_type));
}

/* Smallest native square tile size (16 or 32) at which the subgroup supports the multiply, or 0 if
 * unsupported. Prefers 16x16x16 whenever a reported shape divides 16 (including 8-bit types on
 * hardware with native 16x16x16 tiles), falling back to 32x32x32 only for 8-bit rows that need a
 * 32-element tile. */
static inline uint32_t vkd3d_cooperative_matrix_caps_multiply_tile_size(
        const struct vkd3d_cooperative_matrix_caps *caps, enum vkd3d_cooperative_matrix_subgroup subgroup,
        enum vkd3d_cooperative_matrix_component a_type, enum vkd3d_cooperative_matrix_component b_type,
        enum vkd3d_cooperative_matrix_component acc_type)
{
    enum vkd3d_cooperative_matrix_shape max_shape = vkd3d_cooperative_matrix_multiply_shape(a_type, b_type,
            acc_type);

    if (!caps->subgroup[subgroup].queried)
        return 0u;
    if (caps->subgroup[subgroup].mul[VKD3D_COOPERATIVE_MATRIX_SHAPE_16][a_type][b_type] & (1u << acc_type))
        return 16u;
    if (max_shape == VKD3D_COOPERATIVE_MATRIX_SHAPE_32 &&
            (caps->subgroup[subgroup].mul[VKD3D_COOPERATIVE_MATRIX_SHAPE_32][a_type][b_type] & (1u << acc_type)))
        return 32u;
    return 0u;
}

static inline bool vkd3d_cooperative_matrix_subgroup_has_component_at_shape(
        const struct vkd3d_cooperative_matrix_subgroup_caps *bucket,
        enum vkd3d_cooperative_matrix_shape shape,
        enum vkd3d_cooperative_matrix_component comp, uint8_t use_mask)
{
    unsigned int a, b;

    if (comp == VKD3D_COOPERATIVE_MATRIX_COMPONENT_UNKNOWN || !use_mask)
        return false;

    if (use_mask & VKD3D_COOPERATIVE_MATRIX_USE_FLAG_A)
    {
        bool found = false;

        for (b = 0; b < VKD3D_COOPERATIVE_MATRIX_COMPONENT_COUNT && !found; b++)
        {
            if (bucket->mul[shape][comp][b])
                found = true;
        }
        if (!found)
            return false;
    }

    if (use_mask & VKD3D_COOPERATIVE_MATRIX_USE_FLAG_B)
    {
        bool found = false;

        for (a = 0; a < VKD3D_COOPERATIVE_MATRIX_COMPONENT_COUNT && !found; a++)
        {
            if (bucket->mul[shape][a][comp])
                found = true;
        }
        if (!found)
            return false;
    }

    if (use_mask & (VKD3D_COOPERATIVE_MATRIX_USE_FLAG_C | VKD3D_COOPERATIVE_MATRIX_USE_FLAG_RESULT))
    {
        uint32_t acc_bit = 1u << comp;
        bool found = false;

        for (a = 0; a < VKD3D_COOPERATIVE_MATRIX_COMPONENT_COUNT && !found; a++)
        {
            for (b = 0; b < VKD3D_COOPERATIVE_MATRIX_COMPONENT_COUNT && !found; b++)
            {
                if (bucket->mul[shape][a][b] & acc_bit)
                    found = true;
            }
        }
        if (!found)
            return false;
    }

    return true;
}

/* Smallest native square tile size (16 or 32) at which the subgroup supports constructing a matrix of
 * this component type and use, or 0 if unsupported. */
static inline uint32_t vkd3d_cooperative_matrix_caps_component_tile_size(
        const struct vkd3d_cooperative_matrix_caps *caps, enum vkd3d_cooperative_matrix_subgroup subgroup,
        enum vkd3d_cooperative_matrix_component comp, uint8_t use_mask)
{
    const struct vkd3d_cooperative_matrix_subgroup_caps *bucket = &caps->subgroup[subgroup];

    if (!bucket->queried)
        return 0u;
    if (vkd3d_cooperative_matrix_subgroup_has_component_at_shape(bucket,
            VKD3D_COOPERATIVE_MATRIX_SHAPE_16, comp, use_mask))
        return 16u;
    if (vkd3d_cooperative_matrix_component_shape(comp) == VKD3D_COOPERATIVE_MATRIX_SHAPE_32 &&
            vkd3d_cooperative_matrix_subgroup_has_component_at_shape(bucket,
                    VKD3D_COOPERATIVE_MATRIX_SHAPE_32, comp, use_mask))
        return 32u;
    return 0u;
}

static inline bool vkd3d_cooperative_matrix_caps_supports_sub16(
        const struct vkd3d_cooperative_matrix_caps *caps)
{
    unsigned int subgroup;

    if (!caps->supported)
        return false;
    for (subgroup = 0; subgroup < VKD3D_COOPERATIVE_MATRIX_SUBGROUP_COUNT; subgroup++)
    {
        if (caps->subgroup[subgroup].has_sub16)
            return true;
    }
    return false;
}

static inline uint8_t vkd3d_cooperative_matrix_caps_use_mask(const struct vkd3d_cooperative_matrix_caps *caps,
        enum vkd3d_cooperative_matrix_subgroup subgroup, enum vkd3d_cooperative_matrix_component component)
{
    return caps->subgroup[subgroup].any_shape_use_mask[component];
}

/* The minimum the FSR4 / AGS WMMA path needs, decided over the Wave32 list alone: AMD's WMMA shaders
 * use Wave32 only. fp8 is VkPhysicalDeviceShaderFloat8FeaturesEXT::shaderFloat8CooperativeMatrix, and
 * driver_id is VkPhysicalDeviceVulkan12Properties::driverID.
 *
 * On a driver that exposes no 8-bit accumulator type the answer is still yes for AMD: FSR4 needs it
 * and it works in practice there. Elsewhere it is out of spec and segfaults some drivers, and FSR4
 * matters on AMD GPUs only. *has_undeclared_8bit_accumulator tells the caller which answer it got, so
 * it can keep the warning that names it; it may be NULL. */
static inline bool vkd3d_cooperative_matrix_supports_fsr4_minimum(
        const struct vkd3d_cooperative_matrix_caps *caps, bool fp8, VkDriverId driver_id,
        bool *has_undeclared_8bit_accumulator)
{
    uint8_t eight_bit_use_mask = 0;

    if (has_undeclared_8bit_accumulator)
        *has_undeclared_8bit_accumulator = false;

    if (!caps->supported)
        return false;

    /* The 8-bit type the engine feeds WMMA with. With native FP8 it is E4M3. Without it, the fallback
     * uses U8 as an intermediate format; that path needs extra environment hacks on top before RDNA4
     * and is not exposed in official builds. */
    if (fp8)
    {
        eight_bit_use_mask = vkd3d_cooperative_matrix_caps_use_mask(caps,
                VKD3D_COOPERATIVE_MATRIX_SUBGROUP_32, VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT8_E4M3);
    }
#ifdef VKD3D_ENABLE_EXTENDED_EMULATION
    else
    {
        eight_bit_use_mask = vkd3d_cooperative_matrix_caps_use_mask(caps,
                VKD3D_COOPERATIVE_MATRIX_SUBGROUP_32, VKD3D_COOPERATIVE_MATRIX_COMPONENT_UINT8);
    }
#endif

    if (!vkd3d_cooperative_matrix_caps_has_multiply(caps, VKD3D_COOPERATIVE_MATRIX_SUBGROUP_32,
            VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT16, VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT16,
            VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT32))
        return false;

    if (!(eight_bit_use_mask & VKD3D_COOPERATIVE_MATRIX_USE_FLAG_A) ||
            !(eight_bit_use_mask & VKD3D_COOPERATIVE_MATRIX_USE_FLAG_B))
        return false;

    if (fp8 && !vkd3d_cooperative_matrix_caps_has_multiply(caps, VKD3D_COOPERATIVE_MATRIX_SUBGROUP_32,
            VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT8_E4M3, VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT8_E4M3,
            VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT32))
        return false;

    if (!(eight_bit_use_mask & VKD3D_COOPERATIVE_MATRIX_USE_FLAG_C))
    {
        switch (driver_id)
        {
            case VK_DRIVER_ID_MESA_RADV:
            case VK_DRIVER_ID_AMD_OPEN_SOURCE:
            case VK_DRIVER_ID_AMD_PROPRIETARY:
                if (has_undeclared_8bit_accumulator)
                    *has_undeclared_8bit_accumulator = true;
                break;

            default:
                return false;
        }
    }

    return true;
}

#endif /* __VKD3D_COOPERATIVE_MATRIX_H */
