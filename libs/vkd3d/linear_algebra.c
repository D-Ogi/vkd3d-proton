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
 * The feature bits read below are the ones left after the FSR4 / AGS WMMA gate in device.c, which
 * clears every cooperative matrix feature on a part that serves no 8-bit matrix input type. In the
 * shipped build that is every part without native FP8, so such a part answers NOT_SUPPORTED here even
 * when it serves the matrix multiply itself. Reading the pre-gate capability cache instead would claim
 * a tier whose shaders the engine then refuses to compile, so this file reads the post-gate bits on
 * purpose. */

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
     * Every row is read at the 16x16x16 shape, which is the only shape the capability cache records.
     * The specification guarantees that shape for a type of 16 bits or more, and 32x32x32 for an 8-bit
     * type ("Native Matrix Dimensions"), so an implementation whose native 8-bit shape is 32x32x32 and
     * nothing smaller meets the tier and is refused here. No such implementation is known, and the
     * refusal is safe rather than wrong in the application's favour, but it is a refusal the engine has
     * no right to make. Reading the 8-bit rows at their guaranteed shape needs a second shape in the
     * cache, which is its own work. */
    if (!vkd3d_cooperative_matrix_caps_has_multiply(&info->cooperative_matrix_caps,
            VKD3D_COOPERATIVE_MATRIX_SUBGROUP_32, VKD3D_COOPERATIVE_MATRIX_COMPONENT_UINT8,
            VKD3D_COOPERATIVE_MATRIX_COMPONENT_UINT8, VKD3D_COOPERATIVE_MATRIX_COMPONENT_SINT32))
        return false;
    if (!vkd3d_cooperative_matrix_caps_has_multiply(&info->cooperative_matrix_caps,
            VKD3D_COOPERATIVE_MATRIX_SUBGROUP_32, VKD3D_COOPERATIVE_MATRIX_COMPONENT_SINT8,
            VKD3D_COOPERATIVE_MATRIX_COMPONENT_SINT8, VKD3D_COOPERATIVE_MATRIX_COMPONENT_SINT32))
        return false;
    if (!vkd3d_cooperative_matrix_caps_has_multiply(&info->cooperative_matrix_caps,
            VKD3D_COOPERATIVE_MATRIX_SUBGROUP_32, VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT16,
            VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT16, VKD3D_COOPERATIVE_MATRIX_COMPONENT_FLOAT16))
        return false;

    return true;
}

/* The second input to the tier: whether the shader translator can emit the Linear Algebra opcodes at
 * all. DXIL 1.10 opcodes 322..342 have no translation in dxil-spirv yet, so answering anything above
 * NOT_SUPPORTED would advertise shaders this engine refuses to compile. The Vulkan predicate above is
 * tested on its own and reads every type the tier requires, at the one shape the cache holds; when the
 * translator work lands, this is the one input that changes. */
static bool d3d12_device_supports_linear_algebra_translation(const struct d3d12_device *device)
{
    (void)device;
    return false;
}

D3D12_LINEAR_ALGEBRA_TIER d3d12_device_determine_linear_algebra_tier(const struct d3d12_device *device)
{
    if (!d3d12_device_supports_linear_algebra_vulkan_caps(device))
        return D3D12_LINEAR_ALGEBRA_TIER_NOT_SUPPORTED;
    if (!d3d12_device_supports_linear_algebra_translation(device))
        return D3D12_LINEAR_ALGEBRA_TIER_NOT_SUPPORTED;

    return D3D12_LINEAR_ALGEBRA_TIER_1_0;
}

void d3d12_device_caps_init_feature_linear_algebra_support(struct d3d12_device *device)
{
    device->d3d12_caps.linear_algebra_support.LinearAlgebraTier =
            d3d12_device_determine_linear_algebra_tier(device);
}

/* The enum is signed, and the caller fills the field. A signed compare accepts every negative value,
 * so the compare is unsigned: a negative value becomes a large unsigned one and is refused with the
 * values above the last operation. */
static bool d3d12_linear_algebra_operation_type_is_valid(D3D12_LINEAR_ALGEBRA_OPERATION_TYPE type)
{
    return (uint32_t)type <= (uint32_t)D3D12_LINEAR_ALGEBRA_OPERATION_TYPE_ATOMIC_ACCUMULATE_STORE;
}

/* D3D12_FEATURE_LINEAR_ALGEBRA_MATRIX_OPERATION_SUPPORT (78). The caller names an operation and fills
 * the inputs of the matching union member; the answer is whether this device performs it, and how.
 * Without the tier nothing is performed, so every answer is not supported with the inputs left as the
 * caller gave them. */
HRESULT d3d12_device_check_linear_algebra_matrix_operation_support(struct d3d12_device *device,
        D3D12_FEATURE_DATA_LINEAR_ALGEBRA_MATRIX_OPERATION_SUPPORT *data)
{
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

    /* Deriving the per-operation answers from the capability cache belongs with the tier that makes
     * them reachable, and no device reaches this today. */
    FIXME("Linear Algebra operation support for a device with the tier is not implemented.\n");
    return E_NOTIMPL;
}

/* D3D12_FEATURE_LINEAR_ALGEBRA_OPERATION_ENUMERATION (80). NumEntries is in and out: the caller asks
 * how many entries the operation has, then asks again with an array of that many. Without the tier
 * every operation has none. */
HRESULT d3d12_device_check_linear_algebra_operation_enumeration(struct d3d12_device *device,
        D3D12_FEATURE_DATA_LINEAR_ALGEBRA_OPERATION_ENUMERATION *data)
{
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

    FIXME("Linear Algebra operation enumeration for a device with the tier is not implemented.\n");
    return E_NOTIMPL;
}

/* The answer to GetLinearAlgebraMatrixConversionDestinationInfo. The interface that carries the method
 * is not in this tree, so the host test is the only caller for now.
 *
 * DestSize is the only field written: everything else describes the destination the caller wants. A
 * description this engine cannot lay out leaves DestSize zero, which no conversion accepts.
 *
 * The rule itself is in vkd3d_linear_algebra_layout.h, so that a conversion can write exactly what this
 * reports. */
void d3d12_device_get_linear_algebra_matrix_conversion_destination_info(struct d3d12_device *device,
        D3D12_LINEAR_ALGEBRA_MATRIX_CONVERSION_DEST_INFO *desc)
{
    uint32_t stride, size;

    (void)device;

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
