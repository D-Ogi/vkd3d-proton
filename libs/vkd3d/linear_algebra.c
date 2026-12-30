/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: LGPL-2.1-or-later */
/*
 * Copyright 2026 the amdgpu-wddm authors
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

/* HLSL Linear Algebra (Shader Model 6.10): the tier decision, the two capability queries that go with
 * it, and the destination of a matrix conversion.
 *
 * Every answer here comes from Vulkan properties and features. Nothing reads a PCI id, a device name
 * or a board: a GPU that serves the Vulkan capabilities gets the tier, and one that does not gets
 * NOT_SUPPORTED.
 *
 * The feature bits read below are the ones left after vkd3d_physical_device_info_apply_wmma_gate() in
 * device.c, which evaluates the FSR4 / AGS FP8 WMMA gate independently into fsr4_wmma_supported and
 * leaves VK_KHR_cooperative_matrix intact for parts that support hardware cooperative matrices without
 * native FP8. */

#define VKD3D_DBG_CHANNEL VKD3D_DBG_CHANNEL_API

#include "vkd3d_private.h"
#include "vkd3d_linear_algebra_layout.h"

/* The Vulkan capabilities Tier 1.0 is built out of. GFX10 and GFX10_3 class parts serve no cooperative
 * matrix at all and stop at the first test; GFX11 and newer serve the rest to differing degrees. */
bool d3d12_device_supports_linear_algebra_vulkan_caps(const struct d3d12_device *device)
{
    const struct vkd3d_physical_device_info *info = &device->device_info;

    if (device->d3d12_caps.max_shader_model < D3D_SHADER_MODEL_6_10)
        return false;

    /* The wave level matrix multiply itself. */
    if (!info->cooperative_matrix_features.cooperativeMatrix)
        return false;

    /* Converting a matrix between uses, and addressing one element of it, which the HLSL interfaces of
     * Linear Algebra both expose. */
    if (!info->cooperative_matrix_maintenance1_features.cooperativeMatrixConversions ||
            !info->cooperative_matrix_maintenance1_features.cooperativeMatrixGetCoordinate)
        return false;

    /* The vector a thread multiplies a matrix by is a long vector. */
    if (!info->long_vector_features.longVector)
        return false;

    /* The atomic accumulate store, into a buffer and into group shared memory. */
    if (!info->shader_atomic_float_features.shaderBufferFloat32AtomicAdd ||
            !info->shader_atomic_float_features.shaderSharedFloat32AtomicAdd)
        return false;

    /* Hardware dot-product paths required by Thread Vector-Matrix Tier 1.0 (8-bit integer and FP16). */
    if (!info->vulkan_1_3_features.shaderIntegerDotProduct ||
            !info->shader_mixed_float_dot_product_features.shaderMixedFloatDotProductFloat16AccFloat16)
        return false;

    /* The multiplies Tier 1 requires, from the wave scope matrix by matrix table of the HLSL Linear
     * Algebra specification (D3D12LinearAlgebraRuntimeFeatureSupport, the Tier 1 table): UInt8 by UInt8
     * into SInt32 and SInt8 by SInt8 into SInt32 are Required, Fp16 by Fp16 into Fp16 is Optional. The
     * accumulator of both integer rows is signed; an unsigned accumulator is in no row.
     *
     * The engine also asks for the Optional Fp16 row. The contract lets an implementation emulate an
     * Optional format, but this engine has no emulation of a matrix multiply: it can only report what
     * the part performs. So the row is a hard input here, and that is an engine limit, not the
     * contract's.
     *
     * Each row is read at the shape the specification guarantees for it, which the cache answers per
     * multiply: 16x16x16 for a row of 16-bit and wider types, and 32x32x32 for a row with an 8-bit
     * input, as Native Matrix Dimensions requires. A reported shape that divides the guaranteed one
     * counts, so a part that reports 16x16x16 for its 8-bit rows is admitted as well. */
    if (!vkd3d_cooperative_matrix_caps_performs_multiply(&info->cooperative_matrix_caps,
            VKD3D_COOPERATIVE_MATRIX_SUBGROUP_32, VKD3D_COOPERATIVE_MATRIX_COMPONENT_UINT8,
            VKD3D_COOPERATIVE_MATRIX_COMPONENT_UINT8, VKD3D_COOPERATIVE_MATRIX_COMPONENT_SINT32))
        return false;
    if (!vkd3d_cooperative_matrix_caps_performs_multiply(&info->cooperative_matrix_caps,
            VKD3D_COOPERATIVE_MATRIX_SUBGROUP_32, VKD3D_COOPERATIVE_MATRIX_COMPONENT_SINT8,
            VKD3D_COOPERATIVE_MATRIX_COMPONENT_SINT8, VKD3D_COOPERATIVE_MATRIX_COMPONENT_SINT32))
        return false;
    if (!vkd3d_cooperative_matrix_caps_performs_multiply(&info->cooperative_matrix_caps,
            VKD3D_COOPERATIVE_MATRIX_SUBGROUP_32, VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT16,
            VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT16, VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT16))
        return false;

    return true;
}

/* The opt-in software emulation gate for GPUs without hardware cooperative matrix support.
 * Disabled by default (VKD3D_CONFIG=linear_algebra_emu or BC250_LINEAR_ALGEBRA_EMU=1), so non-WMMA
 * GPUs keep zero overhead and zero capability exposure unless explicitly opted in. */
bool d3d12_device_supports_linear_algebra_emu_caps(const struct d3d12_device *device)
{
    if (!VKD3D_CONFIG_FLAG_IS_SET(LINEAR_ALGEBRA_EMU))
        return false;

    if (d3d12_device_supports_linear_algebra_vulkan_caps(device))
        return false;

    if (device->d3d12_caps.max_shader_model < D3D_SHADER_MODEL_6_10)
        return false;

    if (!device->device_info.long_vector_features.longVector)
        return false;

    return true;
}

/* The second input to the tier: whether the linked DXIL translator implements DXIL 1.10 Linear Algebra
 * opcodes 322..342. Fails closed if the translator reports false. */
static bool d3d12_device_supports_linear_algebra_translation(const struct d3d12_device *device)
{
    (void)device;
    return vkd3d_shader_supports_linear_algebra_translation();
}

D3D12_LINEAR_ALGEBRA_TIER d3d12_device_determine_linear_algebra_tier_with_translator(
        const struct d3d12_device *device, bool translator_supported)
{
    if (!translator_supported)
        return D3D12_LINEAR_ALGEBRA_TIER_NOT_SUPPORTED;
    if (!d3d12_device_supports_linear_algebra_vulkan_caps(device) &&
            !d3d12_device_supports_linear_algebra_emu_caps(device))
        return D3D12_LINEAR_ALGEBRA_TIER_NOT_SUPPORTED;

    return D3D12_LINEAR_ALGEBRA_TIER_1_0;
}

D3D12_LINEAR_ALGEBRA_TIER d3d12_device_determine_linear_algebra_tier(const struct d3d12_device *device)
{
    return d3d12_device_determine_linear_algebra_tier_with_translator(device,
            d3d12_device_supports_linear_algebra_translation(device));
}

void d3d12_device_caps_init_feature_linear_algebra_support(struct d3d12_device *device)
{
    device->d3d12_caps.linear_algebra_support.LinearAlgebraTier =
            d3d12_device_determine_linear_algebra_tier(device);
}

void d3d12_device_append_linear_algebra_shader_extensions(const struct d3d12_device *device,
        enum vkd3d_shader_target_extension *extensions, unsigned int *extension_count)
{
    if (device->d3d12_caps.linear_algebra_support.LinearAlgebraTier ==
            D3D12_LINEAR_ALGEBRA_TIER_NOT_SUPPORTED)
        return;

    extensions[(*extension_count)++] = VKD3D_SHADER_TARGET_EXTENSION_LINEAR_ALGEBRA;

    if (device->device_info.shader_bfloat16_features.shaderBFloat16Type &&
            device->device_info.shader_bfloat16_features.shaderBFloat16CooperativeMatrix)
    {
        extensions[(*extension_count)++] = VKD3D_SHADER_TARGET_EXTENSION_BFLOAT16;
    }
}

/* The enum can be signed (it is in the MSVC ABI), and the caller fills the field. A signed compare
 * accepts every negative value, so the compare is unsigned: a negative value becomes a large unsigned
 * one and is refused with the values above the last operation. */
static bool d3d12_linear_algebra_operation_type_is_valid(D3D12_LINEAR_ALGEBRA_OPERATION_TYPE type)
{
    return (uint32_t)type <= (uint32_t)D3D12_LINEAR_ALGEBRA_OPERATION_TYPE_ATOMIC_ACCUMULATE_STORE;
}

static enum vkd3d_cooperative_matrix_component d3d12_linear_algebra_datatype_to_component(
        D3D12_LINEAR_ALGEBRA_DATATYPE datatype)
{
    switch (datatype)
    {
        case D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT16:       return VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT16;
        case D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT32:       return VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT32;
        case D3D12_LINEAR_ALGEBRA_DATATYPE_BFLOAT16:      return VKD3D_COOPERATIVE_MATRIX_COMPONENT_BFLOAT16;
        case D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT8_E4M3FN: return VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT8_E4M3;
        case D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT8_E5M2:   return VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT8_E5M2;
        case D3D12_LINEAR_ALGEBRA_DATATYPE_SINT8:         return VKD3D_COOPERATIVE_MATRIX_COMPONENT_SINT8;
        case D3D12_LINEAR_ALGEBRA_DATATYPE_UINT8:         return VKD3D_COOPERATIVE_MATRIX_COMPONENT_UINT8;
        case D3D12_LINEAR_ALGEBRA_DATATYPE_SINT16:        return VKD3D_COOPERATIVE_MATRIX_COMPONENT_SINT16;
        case D3D12_LINEAR_ALGEBRA_DATATYPE_UINT16:        return VKD3D_COOPERATIVE_MATRIX_COMPONENT_UINT16;
        case D3D12_LINEAR_ALGEBRA_DATATYPE_SINT32:        return VKD3D_COOPERATIVE_MATRIX_COMPONENT_SINT32;
        case D3D12_LINEAR_ALGEBRA_DATATYPE_UINT32:        return VKD3D_COOPERATIVE_MATRIX_COMPONENT_UINT32;
        default:                                          return VKD3D_COOPERATIVE_MATRIX_COMPONENT_UNKNOWN;
    }
}

static D3D12_LINEAR_ALGEBRA_DATATYPE d3d12_linear_algebra_component_to_datatype(
        enum vkd3d_cooperative_matrix_component component)
{
    switch (component)
    {
        case VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT16:     return D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT16;
        case VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT32:     return D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT32;
        case VKD3D_COOPERATIVE_MATRIX_COMPONENT_BFLOAT16:    return D3D12_LINEAR_ALGEBRA_DATATYPE_BFLOAT16;
        case VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT8_E4M3: return D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT8_E4M3FN;
        case VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT8_E5M2: return D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT8_E5M2;
        case VKD3D_COOPERATIVE_MATRIX_COMPONENT_SINT8:       return D3D12_LINEAR_ALGEBRA_DATATYPE_SINT8;
        case VKD3D_COOPERATIVE_MATRIX_COMPONENT_UINT8:       return D3D12_LINEAR_ALGEBRA_DATATYPE_UINT8;
        case VKD3D_COOPERATIVE_MATRIX_COMPONENT_SINT16:      return D3D12_LINEAR_ALGEBRA_DATATYPE_SINT16;
        case VKD3D_COOPERATIVE_MATRIX_COMPONENT_UINT16:      return D3D12_LINEAR_ALGEBRA_DATATYPE_UINT16;
        case VKD3D_COOPERATIVE_MATRIX_COMPONENT_SINT32:      return D3D12_LINEAR_ALGEBRA_DATATYPE_SINT32;
        case VKD3D_COOPERATIVE_MATRIX_COMPONENT_UINT32:      return D3D12_LINEAR_ALGEBRA_DATATYPE_UINT32;
        default:                                             return D3D12_LINEAR_ALGEBRA_DATATYPE_NONE;
    }
}

static bool d3d12_linear_algebra_wave_size_to_subgroups(UINT wave_size,
        enum vkd3d_cooperative_matrix_subgroup *subgroups, unsigned int *count)
{
    if (wave_size == 0u)
    {
        subgroups[0] = VKD3D_COOPERATIVE_MATRIX_SUBGROUP_32;
        subgroups[1] = VKD3D_COOPERATIVE_MATRIX_SUBGROUP_64;
        *count = 2u;
        return true;
    }
    if (wave_size == 32u)
    {
        subgroups[0] = VKD3D_COOPERATIVE_MATRIX_SUBGROUP_32;
        *count = 1u;
        return true;
    }
    if (wave_size == 64u)
    {
        subgroups[0] = VKD3D_COOPERATIVE_MATRIX_SUBGROUP_64;
        *count = 1u;
        return true;
    }
    *count = 0u;
    return false;
}

static uint8_t d3d12_linear_algebra_use_required_mask(D3D12_LINEAR_ALGEBRA_MATRIX_USE use)
{
    switch (use)
    {
        case D3D12_LINEAR_ALGEBRA_MATRIX_USE_A:
            return VKD3D_COOPERATIVE_MATRIX_USE_FLAG_A;
        case D3D12_LINEAR_ALGEBRA_MATRIX_USE_B:
            return VKD3D_COOPERATIVE_MATRIX_USE_FLAG_B;
        case D3D12_LINEAR_ALGEBRA_MATRIX_USE_ACCUMULATOR:
            return VKD3D_COOPERATIVE_MATRIX_USE_FLAG_C | VKD3D_COOPERATIVE_MATRIX_USE_FLAG_RESULT;
        default:
            return 0;
    }
}

static bool d3d12_linear_algebra_device_supports_bfloat16(const struct d3d12_device *device)
{
    return device->device_info.shader_bfloat16_features.shaderBFloat16Type == VK_TRUE &&
            device->device_info.shader_bfloat16_features.shaderBFloat16CooperativeMatrix == VK_TRUE;
}

static uint32_t d3d12_linear_algebra_construction_tile_for_subgroup(const struct d3d12_device *device,
        enum vkd3d_cooperative_matrix_subgroup subgroup, enum vkd3d_cooperative_matrix_component comp,
        D3D12_LINEAR_ALGEBRA_MATRIX_USE use)
{
    const struct vkd3d_cooperative_matrix_caps *caps = &device->device_info.cooperative_matrix_caps;
    uint8_t required = d3d12_linear_algebra_use_required_mask(use);

    if (!required || comp == VKD3D_COOPERATIVE_MATRIX_COMPONENT_UNKNOWN || !caps->subgroup[subgroup].queried)
        return 0u;
    if (comp == VKD3D_COOPERATIVE_MATRIX_COMPONENT_BFLOAT16 &&
            !d3d12_linear_algebra_device_supports_bfloat16(device))
        return 0u;
    if ((comp == VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT8_E4M3 ||
            comp == VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT8_E5M2) &&
            !device->device_info.shader_float8_features.shaderFloat8CooperativeMatrix)
        return 0u;

    return vkd3d_cooperative_matrix_caps_component_tile_size(caps, subgroup, comp, required);
}

static bool d3d12_linear_algebra_construction_supported(const struct d3d12_device *device,
        const D3D12_LINEAR_ALGEBRA_MATRIX_CONSTRUCTION_SUPPORT *query)
{
    enum vkd3d_cooperative_matrix_subgroup subgroups[2];
    enum vkd3d_cooperative_matrix_component comp;
    unsigned int count, i;

    if (!d3d12_device_supports_linear_algebra_vulkan_caps(device))
        return false;
    if (query->Scope != D3D12_LINEAR_ALGEBRA_MATRIX_SCOPE_WAVE || query->ThreadGroupSize != 0)
        return false;
    if (!query->Shape.M || !query->Shape.N)
        return false;
    if (!d3d12_linear_algebra_wave_size_to_subgroups(query->WaveSize, subgroups, &count))
        return false;

    comp = d3d12_linear_algebra_datatype_to_component(query->ComponentType);
    for (i = 0; i < count; i++)
    {
        uint32_t tile = d3d12_linear_algebra_construction_tile_for_subgroup(device, subgroups[i], comp, query->Use);

        if (tile && (query->Shape.M % tile) == 0 && (query->Shape.N % tile) == 0)
            return true;
    }

    return false;
}

static uint32_t d3d12_linear_algebra_wave_multiply_tile_for_subgroup(const struct d3d12_device *device,
        enum vkd3d_cooperative_matrix_subgroup subgroup, enum vkd3d_cooperative_matrix_component a,
        enum vkd3d_cooperative_matrix_component b, enum vkd3d_cooperative_matrix_component acc)
{
    const struct vkd3d_cooperative_matrix_caps *caps = &device->device_info.cooperative_matrix_caps;

    if (!caps->subgroup[subgroup].queried)
        return 0u;
    if ((a == VKD3D_COOPERATIVE_MATRIX_COMPONENT_BFLOAT16 ||
            b == VKD3D_COOPERATIVE_MATRIX_COMPONENT_BFLOAT16 ||
            acc == VKD3D_COOPERATIVE_MATRIX_COMPONENT_BFLOAT16) &&
            !d3d12_linear_algebra_device_supports_bfloat16(device))
        return 0u;
    if ((a == VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT8_E4M3 ||
            a == VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT8_E5M2 ||
            b == VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT8_E4M3 ||
            b == VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT8_E5M2 ||
            acc == VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT8_E4M3 ||
            acc == VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT8_E5M2) &&
            !device->device_info.shader_float8_features.shaderFloat8CooperativeMatrix)
        return 0u;

    return vkd3d_cooperative_matrix_caps_multiply_tile_size(caps, subgroup, a, b, acc);
}

static D3D12_LINEAR_ALGEBRA_MULTIPLICATION_SUPPORT_FLAGS d3d12_linear_algebra_wave_multiply_flags(
        const struct d3d12_device *device, const D3D12_LINEAR_ALGEBRA_WAVE_MATRIX_MULTIPLY_SUPPORT *query)
{
    enum vkd3d_cooperative_matrix_subgroup subgroups[2];
    enum vkd3d_cooperative_matrix_component a, b, acc;
    unsigned int count, i;

    if (!d3d12_device_supports_linear_algebra_vulkan_caps(device))
        return D3D12_LINEAR_ALGEBRA_MULTIPLICATION_SUPPORT_FLAG_NONE;
    if (!query->Shape.M || !query->Shape.K || !query->Shape.N)
        return D3D12_LINEAR_ALGEBRA_MULTIPLICATION_SUPPORT_FLAG_NONE;
    if (!d3d12_linear_algebra_wave_size_to_subgroups(query->Inputs.WaveSize, subgroups, &count))
        return D3D12_LINEAR_ALGEBRA_MULTIPLICATION_SUPPORT_FLAG_NONE;

    a = d3d12_linear_algebra_datatype_to_component(query->Inputs.MatrixAComponentType);
    b = d3d12_linear_algebra_datatype_to_component(query->Inputs.MatrixBComponentType);
    acc = d3d12_linear_algebra_datatype_to_component(query->Inputs.AccumulatorComponentType);
    if (a == VKD3D_COOPERATIVE_MATRIX_COMPONENT_UNKNOWN ||
            b == VKD3D_COOPERATIVE_MATRIX_COMPONENT_UNKNOWN ||
            acc == VKD3D_COOPERATIVE_MATRIX_COMPONENT_UNKNOWN)
        return D3D12_LINEAR_ALGEBRA_MULTIPLICATION_SUPPORT_FLAG_NONE;

    for (i = 0; i < count; i++)
    {
        uint32_t tile = d3d12_linear_algebra_wave_multiply_tile_for_subgroup(device, subgroups[i], a, b, acc);

        if (tile && (query->Shape.M % tile) == 0 && (query->Shape.K % tile) == 0 && (query->Shape.N % tile) == 0)
            return D3D12_LINEAR_ALGEBRA_MULTIPLICATION_SUPPORT_FLAG_SUPPORTED;
    }

    return D3D12_LINEAR_ALGEBRA_MULTIPLICATION_SUPPORT_FLAG_NONE;
}

static bool d3d12_linear_algebra_datatype_is_fp8(D3D12_LINEAR_ALGEBRA_DATATYPE dt)
{
    return dt == D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT8_E4M3FN ||
            dt == D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT8_E5M2;
}

static bool d3d12_linear_algebra_datatype_is_int8(D3D12_LINEAR_ALGEBRA_DATATYPE dt)
{
    return dt == D3D12_LINEAR_ALGEBRA_DATATYPE_SINT8 ||
            dt == D3D12_LINEAR_ALGEBRA_DATATYPE_UINT8;
}

static bool d3d12_linear_algebra_datatype_is_f16_or_fp8(D3D12_LINEAR_ALGEBRA_DATATYPE dt)
{
    return dt == D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT16 ||
            d3d12_linear_algebra_datatype_is_fp8(dt);
}

static D3D12_LINEAR_ALGEBRA_MULTIPLICATION_SUPPORT_FLAGS d3d12_linear_algebra_thread_matvec_flags(
        const struct d3d12_device *device, D3D12_LINEAR_ALGEBRA_DATATYPE vec_in,
        D3D12_LINEAR_ALGEBRA_DATATYPE mat_in, D3D12_LINEAR_ALGEBRA_DATATYPE bias_in,
        D3D12_LINEAR_ALGEBRA_DATATYPE vec_out)
{
    const struct vkd3d_physical_device_info *info = &device->device_info;
    const bool has_hw_coopmat = d3d12_device_supports_linear_algebra_vulkan_caps(device);
    const bool has_emu = d3d12_device_supports_linear_algebra_emu_caps(device);
    const bool has_int_dot = info->vulkan_1_3_features.shaderIntegerDotProduct == VK_TRUE;
    const bool has_f16_acc_f16 = info->shader_mixed_float_dot_product_features.shaderMixedFloatDotProductFloat16AccFloat16 == VK_TRUE;
    const bool has_f16_acc_f32 = info->shader_mixed_float_dot_product_features.shaderMixedFloatDotProductFloat16AccFloat32 == VK_TRUE;
    const bool has_native_fp8 = info->shader_float8_features.shaderFloat8CooperativeMatrix == VK_TRUE;
    D3D12_LINEAR_ALGEBRA_MULTIPLICATION_SUPPORT_FLAGS flags =
            D3D12_LINEAR_ALGEBRA_MULTIPLICATION_SUPPORT_FLAG_SUPPORTED |
            D3D12_LINEAR_ALGEBRA_MULTIPLICATION_SUPPORT_FLAG_TRANSPOSE;

    if (!has_hw_coopmat && !has_emu)
        return D3D12_LINEAR_ALGEBRA_MULTIPLICATION_SUPPORT_FLAG_NONE;

    if (vec_out == D3D12_LINEAR_ALGEBRA_DATATYPE_SINT32)
    {
        if (!d3d12_linear_algebra_datatype_is_int8(vec_in) ||
                !d3d12_linear_algebra_datatype_is_int8(mat_in))
            return D3D12_LINEAR_ALGEBRA_MULTIPLICATION_SUPPORT_FLAG_NONE;
        if (bias_in != D3D12_LINEAR_ALGEBRA_DATATYPE_NONE &&
                bias_in != D3D12_LINEAR_ALGEBRA_DATATYPE_SINT32)
            return D3D12_LINEAR_ALGEBRA_MULTIPLICATION_SUPPORT_FLAG_NONE;
        if (!has_int_dot && !has_emu)
            return D3D12_LINEAR_ALGEBRA_MULTIPLICATION_SUPPORT_FLAG_NONE;
        return flags;
    }

    if (vec_out == D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT32)
    {
        if (vec_in != D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT16 ||
                mat_in != D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT16)
            return D3D12_LINEAR_ALGEBRA_MULTIPLICATION_SUPPORT_FLAG_NONE;
        if (bias_in != D3D12_LINEAR_ALGEBRA_DATATYPE_NONE &&
                bias_in != D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT32)
            return D3D12_LINEAR_ALGEBRA_MULTIPLICATION_SUPPORT_FLAG_NONE;
        if (!has_f16_acc_f32 && !has_emu)
            return D3D12_LINEAR_ALGEBRA_MULTIPLICATION_SUPPORT_FLAG_NONE;
        return flags;
    }

    if (vec_out == D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT16)
    {
        bool uses_fp8;

        if (!d3d12_linear_algebra_datatype_is_f16_or_fp8(vec_in) ||
                !d3d12_linear_algebra_datatype_is_f16_or_fp8(mat_in))
            return D3D12_LINEAR_ALGEBRA_MULTIPLICATION_SUPPORT_FLAG_NONE;
        if (bias_in != D3D12_LINEAR_ALGEBRA_DATATYPE_NONE &&
                !d3d12_linear_algebra_datatype_is_f16_or_fp8(bias_in))
            return D3D12_LINEAR_ALGEBRA_MULTIPLICATION_SUPPORT_FLAG_NONE;

        uses_fp8 = d3d12_linear_algebra_datatype_is_fp8(vec_in) ||
                d3d12_linear_algebra_datatype_is_fp8(mat_in) ||
                d3d12_linear_algebra_datatype_is_fp8(bias_in);

        if (uses_fp8)
        {
            if (!has_native_fp8 && !has_f16_acc_f16 && !has_emu)
                return D3D12_LINEAR_ALGEBRA_MULTIPLICATION_SUPPORT_FLAG_NONE;
            if (!has_native_fp8 && d3d12_linear_algebra_datatype_is_fp8(mat_in))
                flags |= D3D12_LINEAR_ALGEBRA_MULTIPLICATION_SUPPORT_FLAG_EMULATED_INPUTS;
        }
        else if (!has_f16_acc_f16 && !has_emu)
        {
            return D3D12_LINEAR_ALGEBRA_MULTIPLICATION_SUPPORT_FLAG_NONE;
        }

        return flags;
    }

    return D3D12_LINEAR_ALGEBRA_MULTIPLICATION_SUPPORT_FLAG_NONE;
}

static void d3d12_linear_algebra_atomic_accumulate_support(const struct d3d12_device *device,
        D3D12_LINEAR_ALGEBRA_DATATYPE datatype, BOOL *rw_buffer_supported, BOOL *groupshared_supported)
{
    switch (datatype)
    {
        case D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT32:
            *rw_buffer_supported = device->device_info.shader_atomic_float_features.shaderBufferFloat32AtomicAdd == VK_TRUE;
            *groupshared_supported = device->device_info.shader_atomic_float_features.shaderSharedFloat32AtomicAdd == VK_TRUE;
            break;
        case D3D12_LINEAR_ALGEBRA_DATATYPE_SINT32:
        case D3D12_LINEAR_ALGEBRA_DATATYPE_UINT32:
            *rw_buffer_supported = TRUE;
            *groupshared_supported = TRUE;
            break;
        default:
            *rw_buffer_supported = FALSE;
            *groupshared_supported = FALSE;
            break;
    }
}

static const D3D12_LINEAR_ALGEBRA_THREAD_OUTER_PRODUCT_ENUMERATION_ENTRY
d3d12_linear_algebra_outer_product_entries[] =
{
    { D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT16, D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT16 },
    { D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT16, D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT32 },
    { D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT32, D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT16 },
    { D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT32, D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT32 },
    { D3D12_LINEAR_ALGEBRA_DATATYPE_SINT32,  D3D12_LINEAR_ALGEBRA_DATATYPE_SINT32  },
    { D3D12_LINEAR_ALGEBRA_DATATYPE_UINT32,  D3D12_LINEAR_ALGEBRA_DATATYPE_UINT32  },
};

static bool d3d12_linear_algebra_outer_product_supported(const struct d3d12_device *device,
        D3D12_LINEAR_ALGEBRA_DATATYPE input_type, D3D12_LINEAR_ALGEBRA_DATATYPE result_type)
{
    BOOL rw_buf = FALSE, gs = FALSE;
    unsigned int i;

    /* The only legal consumer of a thread-scope outer product is opcode 338[Thread], which atomically
     * accumulates ResultComponentType into a RWByteAddressBuffer. */
    d3d12_linear_algebra_atomic_accumulate_support(device, result_type, &rw_buf, &gs);
    if (!rw_buf)
        return false;

    for (i = 0; i < ARRAY_SIZE(d3d12_linear_algebra_outer_product_entries); i++)
    {
        if (d3d12_linear_algebra_outer_product_entries[i].InputComponentType == input_type &&
                d3d12_linear_algebra_outer_product_entries[i].ResultComponentType == result_type)
            return true;
    }
    return false;
}

/* D3D12_FEATURE_LINEAR_ALGEBRA_MATRIX_OPERATION_SUPPORT (78). The caller names an operation and fills
 * the inputs of the matching union member; the answer is whether this device performs it, and how.
 * Without the tier nothing is performed, so every answer is not supported with the inputs left as the
 * caller gave them. */
HRESULT d3d12_device_check_linear_algebra_matrix_operation_support(struct d3d12_device *device,
        D3D12_FEATURE_DATA_LINEAR_ALGEBRA_MATRIX_OPERATION_SUPPORT *data)
{
    if (!device || !data)
        return E_INVALIDARG;

    if (!d3d12_linear_algebra_operation_type_is_valid(data->OperationType))
    {
        WARN("Invalid operation type %u.\n", data->OperationType);
        return E_INVALIDARG;
    }

    if (device->d3d12_caps.linear_algebra_support.LinearAlgebraTier ==
            D3D12_LINEAR_ALGEBRA_TIER_NOT_SUPPORTED)
    {
        switch (data->OperationType)
        {
            case D3D12_LINEAR_ALGEBRA_OPERATION_TYPE_MATRIX_CONSTRUCTION:
                data->MatrixConstruction.Supported = FALSE;
                break;

            case D3D12_LINEAR_ALGEBRA_OPERATION_TYPE_WAVE_MATRIX_MULTIPLY:
                data->WaveMatrixMultiply.SupportFlags = D3D12_LINEAR_ALGEBRA_MULTIPLICATION_SUPPORT_FLAG_NONE;
                break;

            case D3D12_LINEAR_ALGEBRA_OPERATION_TYPE_THREADGROUP_MATRIX_MULTIPLY:
                data->ThreadGroupMatrixMultiply.SupportFlags = D3D12_LINEAR_ALGEBRA_MULTIPLICATION_SUPPORT_FLAG_NONE;
                break;

            case D3D12_LINEAR_ALGEBRA_OPERATION_TYPE_THREAD_VECTOR_MATRIX_MULTIPLY:
                data->ThreadVectorMatrixMultiply.SupportFlags = D3D12_LINEAR_ALGEBRA_MULTIPLICATION_SUPPORT_FLAG_NONE;
                break;

            case D3D12_LINEAR_ALGEBRA_OPERATION_TYPE_THREAD_OUTER_PRODUCT:
                data->ThreadOuterProductSupport.Supported = FALSE;
                break;

            case D3D12_LINEAR_ALGEBRA_OPERATION_TYPE_ATOMIC_ACCUMULATE_STORE:
                data->AccumulateStore.RWByteAddressBufferSupported = FALSE;
                data->AccumulateStore.GroupSharedSupported = FALSE;
                break;
        }

        TRACE("Operation %u is not supported: Linear Algebra tier is NOT_SUPPORTED.\n", data->OperationType);
        return S_OK;
    }

    switch (data->OperationType)
    {
        case D3D12_LINEAR_ALGEBRA_OPERATION_TYPE_MATRIX_CONSTRUCTION:
            data->MatrixConstruction.Supported =
                    d3d12_linear_algebra_construction_supported(device, &data->MatrixConstruction);
            break;

        case D3D12_LINEAR_ALGEBRA_OPERATION_TYPE_WAVE_MATRIX_MULTIPLY:
            data->WaveMatrixMultiply.SupportFlags =
                    d3d12_linear_algebra_wave_multiply_flags(device, &data->WaveMatrixMultiply);
            break;

        case D3D12_LINEAR_ALGEBRA_OPERATION_TYPE_THREADGROUP_MATRIX_MULTIPLY:
            data->ThreadGroupMatrixMultiply.SupportFlags =
                    D3D12_LINEAR_ALGEBRA_MULTIPLICATION_SUPPORT_FLAG_NONE;
            break;

        case D3D12_LINEAR_ALGEBRA_OPERATION_TYPE_THREAD_VECTOR_MATRIX_MULTIPLY:
            data->ThreadVectorMatrixMultiply.SupportFlags = d3d12_linear_algebra_thread_matvec_flags(device,
                    data->ThreadVectorMatrixMultiply.VectorInputType,
                    data->ThreadVectorMatrixMultiply.MatrixInputType,
                    data->ThreadVectorMatrixMultiply.BiasInputType,
                    data->ThreadVectorMatrixMultiply.VectorResultType);
            break;

        case D3D12_LINEAR_ALGEBRA_OPERATION_TYPE_THREAD_OUTER_PRODUCT:
            data->ThreadOuterProductSupport.Supported = d3d12_linear_algebra_outer_product_supported(
                    device,
                    data->ThreadOuterProductSupport.InputComponentType,
                    data->ThreadOuterProductSupport.ResultComponentType);
            break;

        case D3D12_LINEAR_ALGEBRA_OPERATION_TYPE_ATOMIC_ACCUMULATE_STORE:
            d3d12_linear_algebra_atomic_accumulate_support(device,
                    data->AccumulateStore.ComponentType,
                    &data->AccumulateStore.RWByteAddressBufferSupported,
                    &data->AccumulateStore.GroupSharedSupported);
            break;
    }

    return S_OK;
}

/* D3D12_FEATURE_LINEAR_ALGEBRA_OPERATION_ENUMERATION (80). NumEntries is in and out: the caller asks
 * how many entries the operation has (with a NULL entry pointer), then asks again with an array of at
 * least that many entries. Without the tier every operation has none. */
HRESULT d3d12_device_check_linear_algebra_operation_enumeration(struct d3d12_device *device,
        D3D12_FEATURE_DATA_LINEAR_ALGEBRA_OPERATION_ENUMERATION *data)
{
    static const D3D12_LINEAR_ALGEBRA_DATATYPE all_datatypes[] =
    {
        D3D12_LINEAR_ALGEBRA_DATATYPE_SINT16,
        D3D12_LINEAR_ALGEBRA_DATATYPE_UINT16,
        D3D12_LINEAR_ALGEBRA_DATATYPE_SINT32,
        D3D12_LINEAR_ALGEBRA_DATATYPE_UINT32,
        D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT16,
        D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT32,
        D3D12_LINEAR_ALGEBRA_DATATYPE_SINT8,
        D3D12_LINEAR_ALGEBRA_DATATYPE_UINT8,
        D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT8_E4M3FN,
        D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT8_E5M2,
        D3D12_LINEAR_ALGEBRA_DATATYPE_BFLOAT16,
    };
    static const D3D12_LINEAR_ALGEBRA_DATATYPE atomic_datatypes[] =
    {
        D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT32,
        D3D12_LINEAR_ALGEBRA_DATATYPE_SINT32,
        D3D12_LINEAR_ALGEBRA_DATATYPE_UINT32,
    };
    bool has_hw_coopmat;
    UINT capacity;
    UINT total = 0;

    if (!device || !data)
        return E_INVALIDARG;

    has_hw_coopmat = d3d12_device_supports_linear_algebra_vulkan_caps(device);
    capacity = data->NumEntries;

    if (!d3d12_linear_algebra_operation_type_is_valid(data->OperationType))
    {
        WARN("Invalid operation type %u.\n", data->OperationType);
        return E_INVALIDARG;
    }

    if (device->d3d12_caps.linear_algebra_support.LinearAlgebraTier ==
            D3D12_LINEAR_ALGEBRA_TIER_NOT_SUPPORTED)
    {
        data->NumEntries = 0;

        TRACE("Operation %u enumerates no entries: Linear Algebra tier is NOT_SUPPORTED.\n",
                data->OperationType);
        return S_OK;
    }

    switch (data->OperationType)
    {
        case D3D12_LINEAR_ALGEBRA_OPERATION_TYPE_MATRIX_CONSTRUCTION:
        {
            D3D12_LINEAR_ALGEBRA_MATRIX_CONSTRUCTION_ENUMERATION_ENTRY *out = data->MatrixConstruction;
            unsigned int comp, use;

            if (has_hw_coopmat)
            {
                for (comp = VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT16;
                        comp < VKD3D_COOPERATIVE_MATRIX_COMPONENT_COUNT; comp++)
                {
                    D3D12_LINEAR_ALGEBRA_DATATYPE dt = d3d12_linear_algebra_component_to_datatype(comp);

                    for (use = D3D12_LINEAR_ALGEBRA_MATRIX_USE_A;
                            use <= D3D12_LINEAR_ALGEBRA_MATRIX_USE_ACCUMULATOR; use++)
                    {
                        uint32_t tile32 = d3d12_linear_algebra_construction_tile_for_subgroup(device,
                                VKD3D_COOPERATIVE_MATRIX_SUBGROUP_32, comp, use);
                        uint32_t tile64 = d3d12_linear_algebra_construction_tile_for_subgroup(device,
                                VKD3D_COOPERATIVE_MATRIX_SUBGROUP_64, comp, use);

                        if (!tile32 && !tile64)
                            continue;
                        if (tile32 && tile64 && tile32 != tile64)
                        {
                            if (out && total < capacity)
                            {
                                out[total].ComponentType = dt;
                                out[total].Use = use;
                                out[total].Scope = D3D12_LINEAR_ALGEBRA_MATRIX_SCOPE_WAVE;
                                out[total].MinWaveSize = 32u;
                                out[total].MaxWaveSize = 32u;
                                out[total].MinThreadGroupSize = 0;
                                out[total].MaxThreadGroupSize = 0;
                                out[total].Shape.M = tile32;
                                out[total].Shape.N = tile32;
                            }
                            ++total;
                            if (out && total < capacity)
                            {
                                out[total].ComponentType = dt;
                                out[total].Use = use;
                                out[total].Scope = D3D12_LINEAR_ALGEBRA_MATRIX_SCOPE_WAVE;
                                out[total].MinWaveSize = 64u;
                                out[total].MaxWaveSize = 64u;
                                out[total].MinThreadGroupSize = 0;
                                out[total].MaxThreadGroupSize = 0;
                                out[total].Shape.M = tile64;
                                out[total].Shape.N = tile64;
                            }
                            ++total;
                        }
                        else
                        {
                            uint32_t dim = tile32 ? tile32 : tile64;

                            if (out && total < capacity)
                            {
                                out[total].ComponentType = dt;
                                out[total].Use = use;
                                out[total].Scope = D3D12_LINEAR_ALGEBRA_MATRIX_SCOPE_WAVE;
                                out[total].MinWaveSize = tile32 ? 32u : 64u;
                                out[total].MaxWaveSize = tile64 ? 64u : 32u;
                                out[total].MinThreadGroupSize = 0;
                                out[total].MaxThreadGroupSize = 0;
                                out[total].Shape.M = dim;
                                out[total].Shape.N = dim;
                            }
                            ++total;
                        }
                    }
                }
            }

            data->NumEntries = total;
            return (out && capacity < total) ? E_INVALIDARG : S_OK;
        }

        case D3D12_LINEAR_ALGEBRA_OPERATION_TYPE_WAVE_MATRIX_MULTIPLY:
        {
            D3D12_LINEAR_ALGEBRA_WAVE_MATRIX_MULTIPLY_ENUMERATION_ENTRY *out = data->WaveMatrixMultiply;
            unsigned int a, b, acc;

            if (has_hw_coopmat)
            {
                for (a = VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT16;
                        a < VKD3D_COOPERATIVE_MATRIX_COMPONENT_COUNT; a++)
                {
                    for (b = VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT16;
                            b < VKD3D_COOPERATIVE_MATRIX_COMPONENT_COUNT; b++)
                    {
                        for (acc = VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT16;
                                acc < VKD3D_COOPERATIVE_MATRIX_COMPONENT_COUNT; acc++)
                        {
                            uint32_t tile32 = d3d12_linear_algebra_wave_multiply_tile_for_subgroup(device,
                                    VKD3D_COOPERATIVE_MATRIX_SUBGROUP_32, a, b, acc);
                            uint32_t tile64 = d3d12_linear_algebra_wave_multiply_tile_for_subgroup(device,
                                    VKD3D_COOPERATIVE_MATRIX_SUBGROUP_64, a, b, acc);

                            if (!tile32 && !tile64)
                                continue;
                            if (tile32 && tile64 && tile32 != tile64)
                            {
                                if (out && total < capacity)
                                {
                                    out[total].MinWaveSize = 32u;
                                    out[total].MaxWaveSize = 32u;
                                    out[total].MatrixAComponentType = d3d12_linear_algebra_component_to_datatype(a);
                                    out[total].MatrixBComponentType = d3d12_linear_algebra_component_to_datatype(b);
                                    out[total].AccumulatorComponentType = d3d12_linear_algebra_component_to_datatype(acc);
                                    out[total].SupportFlags = D3D12_LINEAR_ALGEBRA_MULTIPLICATION_SUPPORT_FLAG_SUPPORTED;
                                    out[total].Shape.M = tile32;
                                    out[total].Shape.K = tile32;
                                    out[total].Shape.N = tile32;
                                }
                                ++total;
                                if (out && total < capacity)
                                {
                                    out[total].MinWaveSize = 64u;
                                    out[total].MaxWaveSize = 64u;
                                    out[total].MatrixAComponentType = d3d12_linear_algebra_component_to_datatype(a);
                                    out[total].MatrixBComponentType = d3d12_linear_algebra_component_to_datatype(b);
                                    out[total].AccumulatorComponentType = d3d12_linear_algebra_component_to_datatype(acc);
                                    out[total].SupportFlags = D3D12_LINEAR_ALGEBRA_MULTIPLICATION_SUPPORT_FLAG_SUPPORTED;
                                    out[total].Shape.M = tile64;
                                    out[total].Shape.K = tile64;
                                    out[total].Shape.N = tile64;
                                }
                                ++total;
                            }
                            else
                            {
                                uint32_t dim = tile32 ? tile32 : tile64;

                                if (out && total < capacity)
                                {
                                    out[total].MinWaveSize = tile32 ? 32u : 64u;
                                    out[total].MaxWaveSize = tile64 ? 64u : 32u;
                                    out[total].MatrixAComponentType = d3d12_linear_algebra_component_to_datatype(a);
                                    out[total].MatrixBComponentType = d3d12_linear_algebra_component_to_datatype(b);
                                    out[total].AccumulatorComponentType = d3d12_linear_algebra_component_to_datatype(acc);
                                    out[total].SupportFlags = D3D12_LINEAR_ALGEBRA_MULTIPLICATION_SUPPORT_FLAG_SUPPORTED;
                                    out[total].Shape.M = dim;
                                    out[total].Shape.K = dim;
                                    out[total].Shape.N = dim;
                                }
                                ++total;
                            }
                        }
                    }
                }
            }

            data->NumEntries = total;
            return (out && capacity < total) ? E_INVALIDARG : S_OK;
        }

        case D3D12_LINEAR_ALGEBRA_OPERATION_TYPE_THREADGROUP_MATRIX_MULTIPLY:
            data->NumEntries = 0;
            return S_OK;

        case D3D12_LINEAR_ALGEBRA_OPERATION_TYPE_THREAD_VECTOR_MATRIX_MULTIPLY:
        {
            D3D12_LINEAR_ALGEBRA_THREAD_VECTOR_MATRIX_MULTIPLY_ENUMERATION_ENTRY *out =
                    data->ThreadVectorMatrixMultiply;
            unsigned int vi, mi, ro, bi;

            for (vi = 0; vi < ARRAY_SIZE(all_datatypes); vi++)
            {
                for (mi = 0; mi < ARRAY_SIZE(all_datatypes); mi++)
                {
                    for (ro = 0; ro < ARRAY_SIZE(all_datatypes); ro++)
                    {
                        const D3D12_LINEAR_ALGEBRA_DATATYPE biases[4] =
                        {
                            D3D12_LINEAR_ALGEBRA_DATATYPE_NONE,
                            all_datatypes[ro],
                            D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT8_E4M3FN,
                            D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT8_E5M2,
                        };

                        for (bi = 0; bi < ARRAY_SIZE(biases); bi++)
                        {
                            D3D12_LINEAR_ALGEBRA_MULTIPLICATION_SUPPORT_FLAGS flags;

                            if (bi >= 2 && biases[bi] == all_datatypes[ro])
                                continue;
                            flags = d3d12_linear_algebra_thread_matvec_flags(device, all_datatypes[vi],
                                    all_datatypes[mi], biases[bi], all_datatypes[ro]);
                            if (!flags)
                                continue;
                            if (out && total < capacity)
                            {
                                out[total].VectorInputType = all_datatypes[vi];
                                out[total].MatrixInputType = all_datatypes[mi];
                                out[total].BiasInputType = biases[bi];
                                out[total].VectorResultType = all_datatypes[ro];
                                out[total].SupportFlags = flags;
                            }
                            ++total;
                        }
                    }
                }
            }

            data->NumEntries = total;
            return (out && capacity < total) ? E_INVALIDARG : S_OK;
        }

        case D3D12_LINEAR_ALGEBRA_OPERATION_TYPE_THREAD_OUTER_PRODUCT:
        {
            D3D12_LINEAR_ALGEBRA_THREAD_OUTER_PRODUCT_ENUMERATION_ENTRY *out = data->ThreadOuterProduct;
            unsigned int i;

            for (i = 0; i < ARRAY_SIZE(d3d12_linear_algebra_outer_product_entries); i++)
            {
                if (!d3d12_linear_algebra_outer_product_supported(device,
                        d3d12_linear_algebra_outer_product_entries[i].InputComponentType,
                        d3d12_linear_algebra_outer_product_entries[i].ResultComponentType))
                    continue;
                if (out && total < capacity)
                    out[total] = d3d12_linear_algebra_outer_product_entries[i];
                ++total;
            }

            data->NumEntries = total;
            return (out && capacity < total) ? E_INVALIDARG : S_OK;
        }

        case D3D12_LINEAR_ALGEBRA_OPERATION_TYPE_ATOMIC_ACCUMULATE_STORE:
        {
            D3D12_LINEAR_ALGEBRA_ATOMIC_ACCUMULATE_STORE_ENUMERATION_ENTRY *out = data->AccumulateStore;
            unsigned int i;

            for (i = 0; i < ARRAY_SIZE(atomic_datatypes); i++)
            {
                BOOL rw_buf = FALSE, gs = FALSE;

                d3d12_linear_algebra_atomic_accumulate_support(device, atomic_datatypes[i], &rw_buf, &gs);
                if (!rw_buf && !gs)
                    continue;
                if (out && total < capacity)
                {
                    out[total].ComponentType = atomic_datatypes[i];
                    out[total].RWByteAddressBufferSupported = rw_buf;
                    out[total].GroupSharedSupported = gs;
                }
                ++total;
            }

            data->NumEntries = total;
            return (out && capacity < total) ? E_INVALIDARG : S_OK;
        }
    }

    return E_INVALIDARG;
}

/* The answer to GetLinearAlgebraMatrixConversionDestinationInfo. The interface that carries the method
 * is not in this tree, so the host test is the only caller for now.
 *
 * DestSize is the only field written: everything else describes the destination the caller wants. A
 * description this engine cannot lay out leaves DestSize zero, which a conversion will refuse.
 *
 * The rule itself is in vkd3d_linear_algebra_layout.h, so that a conversion can write exactly what this
 * reports. */
void d3d12_device_get_linear_algebra_matrix_conversion_destination_info(struct d3d12_device *device,
        D3D12_LINEAR_ALGEBRA_MATRIX_CONVERSION_DEST_INFO *desc)
{
    uint32_t stride, size;

    if (!device || !desc)
        return;

    stride = desc->DestStride;
    if (!vkd3d_linear_algebra_matrix_destination(desc->DestLayout, desc->DestDataType,
            desc->NumRows, desc->NumColumns, &stride, &size))
    {
        WARN("Cannot lay out a %ux%u matrix of type %u in layout %u with stride %u.\n",
                desc->NumRows, desc->NumColumns, desc->DestDataType, desc->DestLayout, desc->DestStride);
        desc->DestSize = 0;
        return;
    }

    desc->DestSize = size;

    TRACE("%ux%u matrix of type %u in layout %u: stride %u, size %u.\n",
            desc->NumRows, desc->NumColumns, desc->DestDataType, desc->DestLayout, stride, size);
}

void vkd3d_device_get_linear_algebra_matrix_conversion_destination_info(ID3D12Device *device_iface,
        void *desc)
{
    D3D12_LINEAR_ALGEBRA_MATRIX_CONVERSION_DEST_INFO *dest = desc;
    struct d3d12_device *device;

    if (!dest)
        return;

    if (!device_iface)
    {
        dest->DestSize = 0;
        return;
    }

    device = impl_from_ID3D12Device((d3d12_device_iface *)device_iface);
    d3d12_device_get_linear_algebra_matrix_conversion_destination_info(device, dest);
}
