/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: LGPL-2.1-or-later
 *
 * The memory layout of a converted Linear Algebra matrix.
 *
 * The answer to GetLinearAlgebraMatrixConversionDestinationInfo and a matrix conversion that writes the
 * destination must agree byte for byte on where every element goes. Only the answer exists in this tree
 * so far; the rule is kept here, apart from it, so that a conversion reads the same rule rather than a
 * second copy of it. The layout is deterministic: it depends on the destination layout, the component
 * type and the shape, and on nothing about the GPU.
 *
 * The values below mirror D3D12_LINEAR_ALGEBRA_DATATYPE and D3D12_LINEAR_ALGEBRA_MATRIX_LAYOUT of the
 * retail Agility SDK 1.621 d3d12.h, as vkd3d_blend_no_alpha.h mirrors the DXGI formats it needs: a
 * header under include/private does not depend on the generated D3D12 header. The host test checks
 * each one against the IDL.
 */

#ifndef __VKD3D_LINEAR_ALGEBRA_LAYOUT_H
#define __VKD3D_LINEAR_ALGEBRA_LAYOUT_H

#include <stdbool.h>
#include <stdint.h>

#define VKD3D_LINEAR_ALGEBRA_DATATYPE_NONE          0u
#define VKD3D_LINEAR_ALGEBRA_DATATYPE_SINT16        2u
#define VKD3D_LINEAR_ALGEBRA_DATATYPE_UINT16        3u
#define VKD3D_LINEAR_ALGEBRA_DATATYPE_SINT32        4u
#define VKD3D_LINEAR_ALGEBRA_DATATYPE_UINT32        5u
#define VKD3D_LINEAR_ALGEBRA_DATATYPE_FLOAT16       7u
#define VKD3D_LINEAR_ALGEBRA_DATATYPE_FLOAT32       8u
#define VKD3D_LINEAR_ALGEBRA_DATATYPE_SINT8        18u
#define VKD3D_LINEAR_ALGEBRA_DATATYPE_UINT8        19u
#define VKD3D_LINEAR_ALGEBRA_DATATYPE_FLOAT8_E4M3FN 20u
#define VKD3D_LINEAR_ALGEBRA_DATATYPE_FLOAT8_E5M2  21u
#define VKD3D_LINEAR_ALGEBRA_DATATYPE_BFLOAT16     22u

#define VKD3D_LINEAR_ALGEBRA_MATRIX_LAYOUT_ROW_MAJOR            0u
#define VKD3D_LINEAR_ALGEBRA_MATRIX_LAYOUT_COLUMN_MAJOR         1u
#define VKD3D_LINEAR_ALGEBRA_MATRIX_LAYOUT_MUL_OPTIMAL          2u
#define VKD3D_LINEAR_ALGEBRA_MATRIX_LAYOUT_OUTER_PRODUCT_OPTIMAL 3u

/* Every row or column of a converted matrix starts on this boundary, so that a conversion shader can
 * address one with aligned vector stores and a multiply can read one without a straddling load. */
#define VKD3D_LINEAR_ALGEBRA_MATRIX_ALIGNMENT 16u

/* The bytes one element of this component type occupies, or 0 for NONE and for anything that is not a
 * D3D12_LINEAR_ALGEBRA_DATATYPE. */
static inline uint32_t vkd3d_linear_algebra_datatype_size(uint32_t datatype)
{
    switch (datatype)
    {
        case VKD3D_LINEAR_ALGEBRA_DATATYPE_SINT8:
        case VKD3D_LINEAR_ALGEBRA_DATATYPE_UINT8:
        case VKD3D_LINEAR_ALGEBRA_DATATYPE_FLOAT8_E4M3FN:
        case VKD3D_LINEAR_ALGEBRA_DATATYPE_FLOAT8_E5M2:
            return 1;

        case VKD3D_LINEAR_ALGEBRA_DATATYPE_SINT16:
        case VKD3D_LINEAR_ALGEBRA_DATATYPE_UINT16:
        case VKD3D_LINEAR_ALGEBRA_DATATYPE_FLOAT16:
        case VKD3D_LINEAR_ALGEBRA_DATATYPE_BFLOAT16:
            return 2;

        case VKD3D_LINEAR_ALGEBRA_DATATYPE_SINT32:
        case VKD3D_LINEAR_ALGEBRA_DATATYPE_UINT32:
        case VKD3D_LINEAR_ALGEBRA_DATATYPE_FLOAT32:
            return 4;

        default:
            return 0;
    }
}

static inline bool vkd3d_linear_algebra_matrix_layout_is_valid(uint32_t layout)
{
    return layout <= VKD3D_LINEAR_ALGEBRA_MATRIX_LAYOUT_OUTER_PRODUCT_OPTIMAL;
}

/* Whether the caller names the stride of the destination. The Linear Algebra specification defines
 * DestStride as the distance between two rows of a row major destination or two columns of a column
 * major one, and documents no meaning for it in an optimal layout, where the implementation decides the
 * arrangement. The specification's own conversion example passes zero for that reason. */
static inline bool vkd3d_linear_algebra_matrix_layout_has_caller_stride(uint32_t layout)
{
    return layout == VKD3D_LINEAR_ALGEBRA_MATRIX_LAYOUT_ROW_MAJOR ||
            layout == VKD3D_LINEAR_ALGEBRA_MATRIX_LAYOUT_COLUMN_MAJOR;
}

/* How many elements one stride spans: a row holds NumColumns elements, a column holds NumRows. The two
 * optimal layouts are the engine's own, and it lays them out by row, so a conversion shader will write
 * one row per workgroup whichever of the three it targets. */
static inline uint32_t vkd3d_linear_algebra_matrix_elements_per_stride(uint32_t layout,
        uint32_t num_rows, uint32_t num_columns)
{
    return layout == VKD3D_LINEAR_ALGEBRA_MATRIX_LAYOUT_COLUMN_MAJOR ? num_rows : num_columns;
}

static inline uint32_t vkd3d_linear_algebra_matrix_stride_count(uint32_t layout,
        uint32_t num_rows, uint32_t num_columns)
{
    return layout == VKD3D_LINEAR_ALGEBRA_MATRIX_LAYOUT_COLUMN_MAJOR ? num_columns : num_rows;
}

/* The smallest stride the layout admits: the elements of one row or column, padded to the alignment. */
static inline uint32_t vkd3d_linear_algebra_matrix_minimum_stride(uint32_t layout, uint32_t datatype,
        uint32_t num_rows, uint32_t num_columns)
{
    const uint32_t element_size = vkd3d_linear_algebra_datatype_size(datatype);
    const uint32_t elements = vkd3d_linear_algebra_matrix_elements_per_stride(layout, num_rows, num_columns);
    const uint32_t bytes = elements * element_size;

    return (bytes + VKD3D_LINEAR_ALGEBRA_MATRIX_ALIGNMENT - 1u) & ~(VKD3D_LINEAR_ALGEBRA_MATRIX_ALIGNMENT - 1u);
}

/* The destination a conversion needs. Returns false when the description does not describe a matrix
 * this engine can write, and then writes nothing. The caller turns that into its own refusal.
 *
 * stride is in and out, and what an input value means depends on the layout. A row major or column
 * major destination has a stride the caller may choose: zero asks for the layout's own, and any other
 * value must be at least the minimum and a multiple of the alignment. The two optimal layouts have no
 * caller stride at all, because the implementation decides how it lays them out, so whatever the caller
 * left in the field is replaced by the stride this engine uses.
 *
 * Overflow is refused rather than wrapped: a shape and a stride are both caller input, and
 * num_rows * stride can leave 32 bits. */
static inline bool vkd3d_linear_algebra_matrix_destination(uint32_t layout, uint32_t datatype,
        uint32_t num_rows, uint32_t num_columns, uint32_t *stride, uint32_t *size)
{
    uint32_t minimum_stride, stride_count, chosen_stride;

    if (!vkd3d_linear_algebra_matrix_layout_is_valid(layout))
        return false;
    if (!vkd3d_linear_algebra_datatype_size(datatype))
        return false;
    if (!num_rows || !num_columns)
        return false;

    /* The element count of one stride, in bytes, must stay within 32 bits before it is padded. */
    if (vkd3d_linear_algebra_matrix_elements_per_stride(layout, num_rows, num_columns) >
            UINT32_MAX / vkd3d_linear_algebra_datatype_size(datatype))
        return false;

    minimum_stride = vkd3d_linear_algebra_matrix_minimum_stride(layout, datatype, num_rows, num_columns);
    if (!minimum_stride)
        return false;

    if (vkd3d_linear_algebra_matrix_layout_has_caller_stride(layout))
    {
        chosen_stride = *stride ? *stride : minimum_stride;
        if (chosen_stride < minimum_stride)
            return false;
        if (chosen_stride % VKD3D_LINEAR_ALGEBRA_MATRIX_ALIGNMENT)
            return false;
    }
    else
    {
        chosen_stride = minimum_stride;
    }

    stride_count = vkd3d_linear_algebra_matrix_stride_count(layout, num_rows, num_columns);
    if (stride_count > UINT32_MAX / chosen_stride)
        return false;

    *stride = chosen_stride;
    *size = stride_count * chosen_stride;
    return true;
}

/* The source a conversion reads. Unlike a destination, a row major or column major source may be
 * tightly packed (not padded to 16 bytes), and zero asks for the tight row/column byte width.
 * Optimal layouts ignore the caller stride and use the engine's 16-byte-aligned row stride. */
static inline bool vkd3d_linear_algebra_matrix_source(uint32_t layout, uint32_t datatype,
        uint32_t num_rows, uint32_t num_columns, uint32_t *stride, uint32_t *min_size)
{
    uint32_t element_size, elements, tight_stride, chosen_stride, stride_count;

    if (!vkd3d_linear_algebra_matrix_layout_is_valid(layout))
        return false;
    element_size = vkd3d_linear_algebra_datatype_size(datatype);
    if (!element_size || !num_rows || !num_columns)
        return false;

    elements = vkd3d_linear_algebra_matrix_elements_per_stride(layout, num_rows, num_columns);
    if (elements > UINT32_MAX / element_size)
        return false;
    tight_stride = elements * element_size;

    if (vkd3d_linear_algebra_matrix_layout_has_caller_stride(layout))
    {
        chosen_stride = *stride ? *stride : tight_stride;
        if (chosen_stride < tight_stride)
            return false;
    }
    else
    {
        chosen_stride = vkd3d_linear_algebra_matrix_minimum_stride(layout, datatype, num_rows, num_columns);
        if (!chosen_stride)
            return false;
    }

    stride_count = vkd3d_linear_algebra_matrix_stride_count(layout, num_rows, num_columns);
    if (vkd3d_linear_algebra_matrix_layout_has_caller_stride(layout))
    {
        if (stride_count > 1u && (stride_count - 1u) > (UINT32_MAX - tight_stride) / chosen_stride)
            return false;
        *stride = chosen_stride;
        *min_size = (stride_count - 1u) * chosen_stride + tight_stride;
    }
    else
    {
        if (stride_count > UINT32_MAX / chosen_stride)
            return false;
        *stride = chosen_stride;
        *min_size = stride_count * chosen_stride;
    }
    return true;
}

#endif /* __VKD3D_LINEAR_ALGEBRA_LAYOUT_H */
