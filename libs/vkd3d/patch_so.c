/* SPDX-License-Identifier: LGPL-2.1-or-later */
/*
 * Copyright 2026 D-Ogi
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

#define VKD3D_DBG_CHANNEL VKD3D_DBG_CHANNEL_API

#include "vkd3d_private.h"
#include "spirv/unified1/spirv.h"

#define VKD3D_GS_PATCH_RING_HEADER_BYTES 64u
#define VKD3D_GS_PATCH_RING_HEADER_DWORDS (VKD3D_GS_PATCH_RING_HEADER_BYTES / sizeof(uint32_t))
#define VKD3D_GS_PATCH_RING_DATA_BYTES (32u * 1024u * 1024u)
#define VKD3D_GS_PATCH_MAX_CONTROL_POINTS 32u
#define VKD3D_GS_PATCH_MAX_REGS 32u
/* Per-control-point ring layout:
 *   dwords  0..3  : BuiltIn Position (vec4)
 *   dwords  4..11 : BuiltIn ClipDistance[0..7]
 *   dwords 12..19 : BuiltIn CullDistance[0..7]
 *   dwords 20 + location * 4 + component : User varyings (locations 0..31) */
#define VKD3D_GS_PATCH_CLIP_BASE_DWORDS 4u
#define VKD3D_GS_PATCH_CULL_BASE_DWORDS 12u
#define VKD3D_GS_PATCH_USER_BASE_DWORDS 20u

struct spv_buf
{
    uint32_t *words;
    size_t count;
    size_t capacity;
    bool oom;
};

static void spv_buf_init(struct spv_buf *b)
{
    memset(b, 0, sizeof(*b));
}

static void spv_buf_free(struct spv_buf *b)
{
    vkd3d_free(b->words);
    memset(b, 0, sizeof(*b));
}

static void spv_buf_push(struct spv_buf *b, uint32_t w)
{
    if (b->oom)
        return;
    if (b->count == b->capacity)
    {
        size_t new_cap = b->capacity ? b->capacity * 2 : 128;
        uint32_t *new_words = vkd3d_realloc(b->words, new_cap * sizeof(uint32_t));
        if (!new_words)
        {
            b->oom = true;
            return;
        }
        b->words = new_words;
        b->capacity = new_cap;
    }
    b->words[b->count++] = w;
}

static void spv_buf_append(struct spv_buf *dst, const struct spv_buf *src)
{
    size_t i;

    if (dst->oom || src->oom)
    {
        dst->oom = true;
        return;
    }
    for (i = 0; i < src->count; i++)
        spv_buf_push(dst, src->words[i]);
}

static void spv_op(struct spv_buf *b, SpvOp op, uint32_t word_count)
{
    spv_buf_push(b, ((word_count) << SpvWordCountShift) | (uint32_t)op);
}

static void spv_op0(struct spv_buf *b, SpvOp op)
{
    spv_op(b, op, 1);
}

static void spv_op1(struct spv_buf *b, SpvOp op, uint32_t a)
{
    spv_op(b, op, 2);
    spv_buf_push(b, a);
}

static void spv_op2(struct spv_buf *b, SpvOp op, uint32_t a, uint32_t c)
{
    spv_op(b, op, 3);
    spv_buf_push(b, a);
    spv_buf_push(b, c);
}

static void spv_op3(struct spv_buf *b, SpvOp op, uint32_t a, uint32_t c, uint32_t d)
{
    spv_op(b, op, 4);
    spv_buf_push(b, a);
    spv_buf_push(b, c);
    spv_buf_push(b, d);
}

static void spv_op4(struct spv_buf *b, SpvOp op, uint32_t a, uint32_t c, uint32_t d, uint32_t e)
{
    spv_op(b, op, 5);
    spv_buf_push(b, a);
    spv_buf_push(b, c);
    spv_buf_push(b, d);
    spv_buf_push(b, e);
}

static void spv_op5(struct spv_buf *b, SpvOp op, uint32_t a, uint32_t c, uint32_t d, uint32_t e, uint32_t f)
{
    spv_op(b, op, 6);
    spv_buf_push(b, a);
    spv_buf_push(b, c);
    spv_buf_push(b, d);
    spv_buf_push(b, e);
    spv_buf_push(b, f);
}

static void spv_op6(struct spv_buf *b, SpvOp op, uint32_t a, uint32_t c, uint32_t d, uint32_t e, uint32_t f, uint32_t g)
{
    spv_op(b, op, 7);
    spv_buf_push(b, a);
    spv_buf_push(b, c);
    spv_buf_push(b, d);
    spv_buf_push(b, e);
    spv_buf_push(b, f);
    spv_buf_push(b, g);
}

static void spv_entry_point(struct spv_buf *b, SpvExecutionModel model, uint32_t fn_id,
        const uint32_t *iface_ids, size_t iface_count)
{
    /* "main\0" packed into 2 words: 'm','a','i','n', then '\0',0,0,0. */
    size_t i;

    spv_op(b, SpvOpEntryPoint, (uint32_t)(5 + iface_count));
    spv_buf_push(b, (uint32_t)model);
    spv_buf_push(b, fn_id);
    spv_buf_push(b, 0x6e69616du);
    spv_buf_push(b, 0x00000000u);
    for (i = 0; i < iface_count; i++)
        spv_buf_push(b, iface_ids[i]);
}

HRESULT vkd3d_patch_so_build_tes_spirv(struct vkd3d_shader_code *out_code)
{
    struct spv_buf out;
    uint32_t next_id = 1;
    uint32_t id_void, id_fn_t, id_u32, id_f32, id_vec4;
    uint32_t id_f32_0, id_f32_1, id_pos_const;
    uint32_t id_ptr_in_u32, id_ptr_out_u32, id_ptr_out_vec4;
    uint32_t id_in_slot, id_out_slot, id_out_pos;
    uint32_t id_main, id_entry, id_val;
    uint32_t iface[3];

    memset(out_code, 0, sizeof(*out_code));
    spv_buf_init(&out);

    id_void = next_id++;
    id_fn_t = next_id++;
    id_u32 = next_id++;
    id_f32 = next_id++;
    id_vec4 = next_id++;
    id_f32_0 = next_id++;
    id_f32_1 = next_id++;
    id_pos_const = next_id++;
    id_ptr_in_u32 = next_id++;
    id_ptr_out_u32 = next_id++;
    id_ptr_out_vec4 = next_id++;
    id_in_slot = next_id++;
    id_out_slot = next_id++;
    id_out_pos = next_id++;
    id_main = next_id++;
    id_entry = next_id++;
    id_val = next_id++;

    /* SPIR-V 1.5 header */
    spv_buf_push(&out, SpvMagicNumber);
    spv_buf_push(&out, 0x00010500u);
    spv_buf_push(&out, 0u);
    spv_buf_push(&out, next_id);
    spv_buf_push(&out, 0u);

    /* Capabilities */
    spv_op1(&out, SpvOpCapability, SpvCapabilityShader);
    spv_op1(&out, SpvOpCapability, SpvCapabilityTessellation);

    /* MemoryModel */
    spv_op2(&out, SpvOpMemoryModel, SpvAddressingModelLogical, SpvMemoryModelGLSL450);

    /* EntryPoint */
    iface[0] = id_in_slot;
    iface[1] = id_out_slot;
    iface[2] = id_out_pos;
    spv_entry_point(&out, SpvExecutionModelTessellationEvaluation, id_main, iface, ARRAY_SIZE(iface));

    /* ExecutionModes: 1 isoline segment (Outer[0]=1, Outer[1]=1) -> 1 line primitive per patch */
    spv_op2(&out, SpvOpExecutionMode, id_main, SpvExecutionModeIsolines);
    spv_op2(&out, SpvOpExecutionMode, id_main, SpvExecutionModeSpacingEqual);
    spv_op2(&out, SpvOpExecutionMode, id_main, SpvExecutionModeVertexOrderCcw);

    /* Decorations */
    spv_op2(&out, SpvOpDecorate, id_in_slot, SpvDecorationPatch);
    spv_op3(&out, SpvOpDecorate, id_in_slot, SpvDecorationLocation, 0u);
    spv_op3(&out, SpvOpDecorate, id_out_slot, SpvDecorationLocation, 0u);
    spv_op3(&out, SpvOpDecorate, id_out_pos, SpvDecorationBuiltIn, SpvBuiltInPosition);

    /* Types, constants, globals */
    spv_op1(&out, SpvOpTypeVoid, id_void);
    spv_op2(&out, SpvOpTypeFunction, id_fn_t, id_void);
    spv_op3(&out, SpvOpTypeInt, id_u32, 32u, 0u);
    spv_op2(&out, SpvOpTypeFloat, id_f32, 32u);
    spv_op3(&out, SpvOpTypeVector, id_vec4, id_f32, 4u);

    spv_op3(&out, SpvOpConstant, id_f32, id_f32_0, 0x00000000u);
    spv_op3(&out, SpvOpConstant, id_f32, id_f32_1, 0x3f800000u);
    spv_op6(&out, SpvOpConstantComposite, id_vec4, id_pos_const, id_f32_0, id_f32_0, id_f32_0, id_f32_1);

    spv_op3(&out, SpvOpTypePointer, id_ptr_in_u32, SpvStorageClassInput, id_u32);
    spv_op3(&out, SpvOpTypePointer, id_ptr_out_u32, SpvStorageClassOutput, id_u32);
    spv_op3(&out, SpvOpTypePointer, id_ptr_out_vec4, SpvStorageClassOutput, id_vec4);

    spv_op3(&out, SpvOpVariable, id_ptr_in_u32, id_in_slot, SpvStorageClassInput);
    spv_op3(&out, SpvOpVariable, id_ptr_out_u32, id_out_slot, SpvStorageClassOutput);
    spv_op3(&out, SpvOpVariable, id_ptr_out_vec4, id_out_pos, SpvStorageClassOutput);

    /* Function main */
    spv_op4(&out, SpvOpFunction, id_void, id_main, SpvFunctionControlMaskNone, id_fn_t);
    spv_op1(&out, SpvOpLabel, id_entry);
    spv_op3(&out, SpvOpLoad, id_u32, id_val, id_in_slot);
    spv_op2(&out, SpvOpStore, id_out_slot, id_val);
    spv_op2(&out, SpvOpStore, id_out_pos, id_pos_const);
    spv_op0(&out, SpvOpReturn);
    spv_op0(&out, SpvOpFunctionEnd);

    if (out.oom)
    {
        spv_buf_free(&out);
        return E_OUTOFMEMORY;
    }

    out_code->code = out.words;
    out_code->size = out.count * sizeof(uint32_t);
    out_code->meta.hash = vkd3d_shader_hash(out_code);
    out_code->meta.flags = VKD3D_SHADER_META_FLAG_REPLACED;
    vkd3d_shader_extract_feature_meta(out_code);
    return S_OK;
}

enum tcs_scalar_kind
{
    TCS_SCALAR_F32 = 0,
    TCS_SCALAR_U32 = 1,
    TCS_SCALAR_I32 = 2,
};

struct tcs_user_input
{
    unsigned int reg;
    unsigned int start_col;
    unsigned int width;
    unsigned int mask;
    enum tcs_scalar_kind kind;
    uint32_t var_id;
};

struct tcs_clip_cull_elem
{
    unsigned int reg;
    unsigned int start_col;
    unsigned int mask;
    unsigned int flat_offset;
    bool is_cull;
};

static enum tcs_scalar_kind tcs_scalar_kind_from_component_type(enum vkd3d_component_type type)
{
    switch (type)
    {
        case VKD3D_TYPE_INT:
            return TCS_SCALAR_I32;
        case VKD3D_TYPE_UINT:
            return TCS_SCALAR_U32;
        default:
            return TCS_SCALAR_F32;
    }
}

static unsigned int tcs_signature_user_reg_count(const struct vkd3d_shader_signature *sig)
{
    unsigned int i, count = 0;

    if (!sig)
        return 0;

    for (i = 0; i < sig->element_count; i++)
    {
        const struct vkd3d_shader_signature_element *e = &sig->elements[i];
        if (e->sysval_semantic == VKD3D_SV_POSITION ||
                e->sysval_semantic == VKD3D_SV_CLIP_DISTANCE ||
                e->sysval_semantic == VKD3D_SV_CULL_DISTANCE ||
                e->sysval_semantic == VKD3D_SV_PRIMITIVE_ID)
            continue;
        if (e->register_index < VKD3D_GS_PATCH_MAX_REGS && e->register_index + 1u > count)
            count = e->register_index + 1u;
    }
    return count;
}

HRESULT vkd3d_patch_so_build_tcs_spirv(const struct vkd3d_shader_signature *vs_out_sig,
        const struct vkd3d_shader_signature *gs_in_sig, unsigned int control_points,
        unsigned int *out_stride_dwords, struct vkd3d_shader_code *out_code)
{
    struct spv_buf out, decs, types, body;
    struct tcs_user_input user_inputs[128];
    struct tcs_clip_cull_elem clip_cull_elems[16];
    uint32_t iface_ids[140];
    size_t iface_count = 0;
    unsigned int user_count = 0, clip_cull_count = 0;
    unsigned int clip_total = 0, cull_total = 0;
    bool has_pos = false;
    unsigned int pos_mask = 0xf;
    unsigned int num_user_regs, stride_dwords;
    uint32_t next_id = 1;
    uint32_t id_void, id_fn_t, id_bool, id_u32, id_i32, id_f32;
    uint32_t vec_types[3][5]; /* [kind][1..4] */
    uint32_t ptr_in_types[3][5];
    uint32_t arr32_types[3][5];
    uint32_t ptr_in_arr32_types[3][5];
    uint32_t id_u32_0, id_u32_1, id_u32_2, id_u32_4, id_u32_5, id_u32_16, id_u32_32, id_u32_n;
    uint32_t id_u32_out_sem, id_u32_buf_sem;
    uint32_t id_f32_1;
    uint32_t id_spec_va_lo, id_spec_va_hi, id_spec_va_uvec2, id_spec_stride, id_spec_slot_mask;
    uint32_t id_u32_rta, id_ring_block, id_ptr_psb_ring, id_ptr_psb_u32;
    uint32_t id_ptr_in_u32, id_ptr_out_u32, id_ptr_out_f32, id_arr_f32_4, id_ptr_out_tf;
    uint32_t id_inv_var, id_slot_var, id_tf_var;
    uint32_t id_pos_var = 0, id_clip_var = 0, id_cull_var = 0;
    uint32_t id_ptr_in_f32 = 0;
    uint32_t id_main, id_entry, id_alloc_blk, id_after_alloc, id_tess_blk, id_exit_blk;
    uint32_t id_ring_ptr, id_inv_id, id_is_zero, id_cursor_ptr, id_raw_slot, id_slot0;
    uint32_t id_slot, id_slot_x_n, id_vert_idx, id_vert_off, id_base;
    uint32_t id_tf0_ptr, id_tf1_ptr;
    uint32_t id_u32_const[160];
    unsigned int i, c;

    memset(out_code, 0, sizeof(*out_code));
    if (!vs_out_sig || control_points < 1 || control_points > VKD3D_GS_PATCH_MAX_CONTROL_POINTS)
        return E_INVALIDARG;

    num_user_regs = max(tcs_signature_user_reg_count(vs_out_sig), tcs_signature_user_reg_count(gs_in_sig));
    num_user_regs = min(num_user_regs, VKD3D_GS_PATCH_MAX_REGS);
    stride_dwords = VKD3D_GS_PATCH_USER_BASE_DWORDS + num_user_regs * 4u;
    if (out_stride_dwords)
        *out_stride_dwords = stride_dwords;

    for (i = 0; i < vs_out_sig->element_count; i++)
    {
        const struct vkd3d_shader_signature_element *e = &vs_out_sig->elements[i];
        unsigned int m = e->mask & 0xf;
        unsigned int start_col, end_col, width;

        if (e->register_index >= VKD3D_GS_PATCH_MAX_REGS || !m)
            continue;

        start_col = 0;
        while (start_col < 4 && !(m & (1u << start_col)))
            start_col++;
        end_col = 4;
        while (end_col > start_col && !(m & (1u << (end_col - 1))))
            end_col--;
        width = end_col - start_col;

        if (e->sysval_semantic == VKD3D_SV_POSITION)
        {
            has_pos = true;
            pos_mask = m;
        }
        else if (e->sysval_semantic == VKD3D_SV_CLIP_DISTANCE)
        {
            if (clip_cull_count >= ARRAY_SIZE(clip_cull_elems))
                return E_INVALIDARG;
            clip_cull_elems[clip_cull_count].reg = e->register_index;
            clip_cull_elems[clip_cull_count].start_col = start_col;
            clip_cull_elems[clip_cull_count].mask = m;
            clip_cull_elems[clip_cull_count].flat_offset = clip_total;
            clip_cull_elems[clip_cull_count].is_cull = false;
            clip_cull_count++;
            clip_total += width;
        }
        else if (e->sysval_semantic == VKD3D_SV_CULL_DISTANCE)
        {
            if (clip_cull_count >= ARRAY_SIZE(clip_cull_elems))
                return E_INVALIDARG;
            clip_cull_elems[clip_cull_count].reg = e->register_index;
            clip_cull_elems[clip_cull_count].start_col = start_col;
            clip_cull_elems[clip_cull_count].mask = m;
            clip_cull_elems[clip_cull_count].flat_offset = cull_total;
            clip_cull_elems[clip_cull_count].is_cull = true;
            clip_cull_count++;
            cull_total += width;
        }
        else
        {
            if (user_count >= ARRAY_SIZE(user_inputs))
                return E_INVALIDARG;
            user_inputs[user_count].reg = e->register_index;
            user_inputs[user_count].start_col = start_col;
            user_inputs[user_count].width = width;
            user_inputs[user_count].mask = m;
            user_inputs[user_count].kind = tcs_scalar_kind_from_component_type(e->component_type);
            user_inputs[user_count].var_id = 0;
            user_count++;
        }
    }

    spv_buf_init(&out);
    spv_buf_init(&decs);
    spv_buf_init(&types);
    spv_buf_init(&body);
    memset(vec_types, 0, sizeof(vec_types));
    memset(ptr_in_types, 0, sizeof(ptr_in_types));
    memset(arr32_types, 0, sizeof(arr32_types));
    memset(ptr_in_arr32_types, 0, sizeof(ptr_in_arr32_types));
    memset(id_u32_const, 0, sizeof(id_u32_const));

    /* Basic scalar and common types */
    id_void = next_id++;
    id_fn_t = next_id++;
    id_bool = next_id++;
    id_u32 = next_id++;
    id_i32 = next_id++;
    id_f32 = next_id++;

    spv_op1(&types, SpvOpTypeVoid, id_void);
    spv_op2(&types, SpvOpTypeFunction, id_fn_t, id_void);
    spv_op1(&types, SpvOpTypeBool, id_bool);
    spv_op3(&types, SpvOpTypeInt, id_u32, 32u, 0u);
    spv_op3(&types, SpvOpTypeInt, id_i32, 32u, 1u);
    spv_op2(&types, SpvOpTypeFloat, id_f32, 32u);

    vec_types[TCS_SCALAR_F32][1] = id_f32;
    vec_types[TCS_SCALAR_U32][1] = id_u32;
    vec_types[TCS_SCALAR_I32][1] = id_i32;

    /* Always emit uvec2 for BDA spec constant composite */
    vec_types[TCS_SCALAR_U32][2] = next_id++;
    spv_op3(&types, SpvOpTypeVector, vec_types[TCS_SCALAR_U32][2], id_u32, 2u);

    /* Core constants */
    id_u32_0 = next_id++;
    id_u32_1 = next_id++;
    id_u32_2 = next_id++;
    id_u32_4 = next_id++;
    id_u32_5 = next_id++;
    id_u32_16 = next_id++;
    id_u32_32 = next_id++;
    id_u32_out_sem = next_id++;
    id_u32_buf_sem = next_id++;
    id_f32_1 = next_id++;

    spv_op3(&types, SpvOpConstant, id_u32, id_u32_0, 0u);
    spv_op3(&types, SpvOpConstant, id_u32, id_u32_1, 1u);
    spv_op3(&types, SpvOpConstant, id_u32, id_u32_2, 2u);
    spv_op3(&types, SpvOpConstant, id_u32, id_u32_4, 4u);
    spv_op3(&types, SpvOpConstant, id_u32, id_u32_5, SpvScopeQueueFamily);
    spv_op3(&types, SpvOpConstant, id_u32, id_u32_16, VKD3D_GS_PATCH_RING_HEADER_DWORDS);
    spv_op3(&types, SpvOpConstant, id_u32, id_u32_32, VKD3D_GS_PATCH_MAX_CONTROL_POINTS);
    spv_op3(&types, SpvOpConstant, id_u32, id_u32_out_sem,
            SpvMemorySemanticsAcquireReleaseMask | SpvMemorySemanticsOutputMemoryMask);
    spv_op3(&types, SpvOpConstant, id_u32, id_u32_buf_sem,
            SpvMemorySemanticsAcquireReleaseMask | SpvMemorySemanticsUniformMemoryMask);
    spv_op3(&types, SpvOpConstant, id_f32, id_f32_1, 0x3f800000u);

    id_u32_const[0] = id_u32_0;
    id_u32_const[1] = id_u32_1;
    id_u32_const[2] = id_u32_2;
    id_u32_const[4] = id_u32_4;
    id_u32_const[5] = id_u32_5;
    id_u32_const[16] = id_u32_16;
    id_u32_const[32] = id_u32_32;

    if (control_points < ARRAY_SIZE(id_u32_const) && id_u32_const[control_points])
    {
        id_u32_n = id_u32_const[control_points];
    }
    else
    {
        id_u32_n = next_id++;
        spv_op3(&types, SpvOpConstant, id_u32, id_u32_n, control_points);
        if (control_points < ARRAY_SIZE(id_u32_const))
            id_u32_const[control_points] = id_u32_n;
    }

    /* Specialization constants for BDA ring */
    id_spec_va_lo = next_id++;
    id_spec_va_hi = next_id++;
    id_spec_va_uvec2 = next_id++;
    id_spec_stride = next_id++;
    id_spec_slot_mask = next_id++;

    spv_op3(&types, SpvOpSpecConstant, id_u32, id_spec_va_lo, 0u);
    spv_op3(&types, SpvOpSpecConstant, id_u32, id_spec_va_hi, 0u);
    spv_op4(&types, SpvOpSpecConstantComposite, vec_types[TCS_SCALAR_U32][2], id_spec_va_uvec2,
            id_spec_va_lo, id_spec_va_hi);
    spv_op3(&types, SpvOpSpecConstant, id_u32, id_spec_stride, stride_dwords);
    spv_op3(&types, SpvOpSpecConstant, id_u32, id_spec_slot_mask, 1023u);

    spv_op3(&decs, SpvOpDecorate, id_spec_va_lo, SpvDecorationSpecId, VKD3D_SHADER_GS_PATCH_RING_VA_LO_SPEC_CONSTANT);
    spv_op3(&decs, SpvOpDecorate, id_spec_va_hi, SpvDecorationSpecId, VKD3D_SHADER_GS_PATCH_RING_VA_HI_SPEC_CONSTANT);
    spv_op3(&decs, SpvOpDecorate, id_spec_stride, SpvDecorationSpecId, VKD3D_SHADER_GS_PATCH_RING_STRIDE_SPEC_CONSTANT);
    spv_op3(&decs, SpvOpDecorate, id_spec_slot_mask, SpvDecorationSpecId, VKD3D_SHADER_GS_PATCH_RING_SLOT_MASK_SPEC_CONSTANT);

    /* Coherent PhysicalStorageBuffer ring block: struct { uint words[]; } */
    id_u32_rta = next_id++;
    id_ring_block = next_id++;
    id_ptr_psb_ring = next_id++;
    id_ptr_psb_u32 = next_id++;

    spv_op2(&types, SpvOpTypeRuntimeArray, id_u32_rta, id_u32);
    spv_op2(&types, SpvOpTypeStruct, id_ring_block, id_u32_rta);
    spv_op3(&types, SpvOpTypePointer, id_ptr_psb_ring, SpvStorageClassPhysicalStorageBuffer, id_ring_block);
    spv_op3(&types, SpvOpTypePointer, id_ptr_psb_u32, SpvStorageClassPhysicalStorageBuffer, id_u32);

    spv_op3(&decs, SpvOpDecorate, id_u32_rta, SpvDecorationArrayStride, 4u);
    spv_op2(&decs, SpvOpDecorate, id_ring_block, SpvDecorationBlock);
    spv_op4(&decs, SpvOpMemberDecorate, id_ring_block, 0u, SpvDecorationOffset, 0u);

    /* Builtin / patch IO variables */
    id_ptr_in_u32 = next_id++;
    id_ptr_out_u32 = next_id++;
    id_ptr_out_f32 = next_id++;
    id_arr_f32_4 = next_id++;
    id_ptr_out_tf = next_id++;
    id_inv_var = next_id++;
    id_slot_var = next_id++;
    id_tf_var = next_id++;

    spv_op3(&types, SpvOpTypePointer, id_ptr_in_u32, SpvStorageClassInput, id_u32);
    spv_op3(&types, SpvOpTypePointer, id_ptr_out_u32, SpvStorageClassOutput, id_u32);
    spv_op3(&types, SpvOpTypePointer, id_ptr_out_f32, SpvStorageClassOutput, id_f32);
    spv_op3(&types, SpvOpTypeArray, id_arr_f32_4, id_f32, id_u32_4);
    spv_op3(&types, SpvOpTypePointer, id_ptr_out_tf, SpvStorageClassOutput, id_arr_f32_4);

    ptr_in_types[TCS_SCALAR_U32][1] = id_ptr_in_u32;

    spv_op3(&types, SpvOpVariable, id_ptr_in_u32, id_inv_var, SpvStorageClassInput);
    spv_op3(&types, SpvOpVariable, id_ptr_out_u32, id_slot_var, SpvStorageClassOutput);
    spv_op3(&types, SpvOpVariable, id_ptr_out_tf, id_tf_var, SpvStorageClassOutput);

    spv_op3(&decs, SpvOpDecorate, id_inv_var, SpvDecorationBuiltIn, SpvBuiltInInvocationId);
    spv_op2(&decs, SpvOpDecorate, id_slot_var, SpvDecorationPatch);
    spv_op3(&decs, SpvOpDecorate, id_slot_var, SpvDecorationLocation, 0u);
    spv_op3(&decs, SpvOpDecorate, id_tf_var, SpvDecorationBuiltIn, SpvBuiltInTessLevelOuter);
    spv_op2(&decs, SpvOpDecorate, id_tf_var, SpvDecorationPatch);

    iface_ids[iface_count++] = id_inv_var;
    iface_ids[iface_count++] = id_slot_var;
    iface_ids[iface_count++] = id_tf_var;

    /* Helper lambda-equivalent via macro for input type lookup */
#define ENSURE_INPUT_TYPE(kind_, width_) do { \
    if ((width_) > 1 && !vec_types[(kind_)][(width_)]) { \
        vec_types[(kind_)][(width_)] = next_id++; \
        spv_op3(&types, SpvOpTypeVector, vec_types[(kind_)][(width_)], vec_types[(kind_)][1], (width_)); \
    } \
    if (!ptr_in_types[(kind_)][(width_)]) { \
        ptr_in_types[(kind_)][(width_)] = next_id++; \
        spv_op3(&types, SpvOpTypePointer, ptr_in_types[(kind_)][(width_)], SpvStorageClassInput, vec_types[(kind_)][(width_)]); \
    } \
    if (!arr32_types[(kind_)][(width_)]) { \
        arr32_types[(kind_)][(width_)] = next_id++; \
        spv_op3(&types, SpvOpTypeArray, arr32_types[(kind_)][(width_)], vec_types[(kind_)][(width_)], id_u32_32); \
    } \
    if (!ptr_in_arr32_types[(kind_)][(width_)]) { \
        ptr_in_arr32_types[(kind_)][(width_)] = next_id++; \
        spv_op3(&types, SpvOpTypePointer, ptr_in_arr32_types[(kind_)][(width_)], SpvStorageClassInput, arr32_types[(kind_)][(width_)]); \
    } \
} while (0)

#define ENSURE_U32_CONST(val_) do { \
    if ((val_) < ARRAY_SIZE(id_u32_const) && !id_u32_const[(val_)]) { \
        id_u32_const[(val_)] = next_id++; \
        spv_op3(&types, SpvOpConstant, id_u32, id_u32_const[(val_)], (uint32_t)(val_)); \
    } \
} while (0)

    if (has_pos)
    {
        ENSURE_INPUT_TYPE(TCS_SCALAR_F32, 4);
        id_pos_var = next_id++;
        spv_op3(&types, SpvOpVariable, ptr_in_arr32_types[TCS_SCALAR_F32][4], id_pos_var, SpvStorageClassInput);
        spv_op3(&decs, SpvOpDecorate, id_pos_var, SpvDecorationBuiltIn, SpvBuiltInPosition);
        iface_ids[iface_count++] = id_pos_var;
    }

    if (clip_total || cull_total)
    {
        if (!ptr_in_types[TCS_SCALAR_F32][1])
        {
            ptr_in_types[TCS_SCALAR_F32][1] = next_id++;
            spv_op3(&types, SpvOpTypePointer, ptr_in_types[TCS_SCALAR_F32][1], SpvStorageClassInput, id_f32);
        }
        id_ptr_in_f32 = ptr_in_types[TCS_SCALAR_F32][1];
    }

    if (clip_total)
    {
        uint32_t id_arr_inner, id_arr_outer, id_ptr_outer;
        ENSURE_U32_CONST(clip_total);
        id_arr_inner = next_id++;
        id_arr_outer = next_id++;
        id_ptr_outer = next_id++;
        id_clip_var = next_id++;
        spv_op3(&types, SpvOpTypeArray, id_arr_inner, id_f32, id_u32_const[clip_total]);
        spv_op3(&types, SpvOpTypeArray, id_arr_outer, id_arr_inner, id_u32_32);
        spv_op3(&types, SpvOpTypePointer, id_ptr_outer, SpvStorageClassInput, id_arr_outer);
        spv_op3(&types, SpvOpVariable, id_ptr_outer, id_clip_var, SpvStorageClassInput);
        spv_op3(&decs, SpvOpDecorate, id_clip_var, SpvDecorationBuiltIn, SpvBuiltInClipDistance);
        iface_ids[iface_count++] = id_clip_var;
    }

    if (cull_total)
    {
        uint32_t id_arr_inner, id_arr_outer, id_ptr_outer;
        ENSURE_U32_CONST(cull_total);
        id_arr_inner = next_id++;
        id_arr_outer = next_id++;
        id_ptr_outer = next_id++;
        id_cull_var = next_id++;
        spv_op3(&types, SpvOpTypeArray, id_arr_inner, id_f32, id_u32_const[cull_total]);
        spv_op3(&types, SpvOpTypeArray, id_arr_outer, id_arr_inner, id_u32_32);
        spv_op3(&types, SpvOpTypePointer, id_ptr_outer, SpvStorageClassInput, id_arr_outer);
        spv_op3(&types, SpvOpVariable, id_ptr_outer, id_cull_var, SpvStorageClassInput);
        spv_op3(&decs, SpvOpDecorate, id_cull_var, SpvDecorationBuiltIn, SpvBuiltInCullDistance);
        iface_ids[iface_count++] = id_cull_var;
    }

    for (i = 0; i < user_count; i++)
    {
        struct tcs_user_input *u = &user_inputs[i];
        ENSURE_INPUT_TYPE(u->kind, u->width);
        u->var_id = next_id++;
        spv_op3(&types, SpvOpVariable, ptr_in_arr32_types[u->kind][u->width], u->var_id, SpvStorageClassInput);
        spv_op3(&decs, SpvOpDecorate, u->var_id, SpvDecorationLocation, u->reg);
        if (u->start_col != 0)
            spv_op3(&decs, SpvOpDecorate, u->var_id, SpvDecorationComponent, u->start_col);
        iface_ids[iface_count++] = u->var_id;
    }

    /* Emit function body */
    id_main = next_id++;
    id_entry = next_id++;
    id_alloc_blk = next_id++;
    id_after_alloc = next_id++;
    id_tess_blk = next_id++;
    id_exit_blk = next_id++;

    spv_op4(&body, SpvOpFunction, id_void, id_main, SpvFunctionControlMaskNone, id_fn_t);
    spv_op1(&body, SpvOpLabel, id_entry);

    id_ring_ptr = next_id++;
    id_inv_id = next_id++;
    id_is_zero = next_id++;
    spv_op3(&body, SpvOpBitcast, id_ptr_psb_ring, id_ring_ptr, id_spec_va_uvec2);
    spv_op3(&body, SpvOpLoad, id_u32, id_inv_id, id_inv_var);
    spv_op4(&body, SpvOpIEqual, id_bool, id_is_zero, id_inv_id, id_u32_0);
    spv_op2(&body, SpvOpSelectionMerge, id_after_alloc, SpvSelectionControlMaskNone);
    spv_op3(&body, SpvOpBranchConditional, id_is_zero, id_alloc_blk, id_after_alloc);

    spv_op1(&body, SpvOpLabel, id_alloc_blk);
    id_cursor_ptr = next_id++;
    id_raw_slot = next_id++;
    id_slot0 = next_id++;
    spv_op5(&body, SpvOpAccessChain, id_ptr_psb_u32, id_cursor_ptr, id_ring_ptr, id_u32_0, id_u32_0);
    spv_op6(&body, SpvOpAtomicIAdd, id_u32, id_raw_slot, id_cursor_ptr, id_u32_5, id_u32_0, id_u32_1);
    spv_op4(&body, SpvOpBitwiseAnd, id_u32, id_slot0, id_raw_slot, id_spec_slot_mask);
    spv_op2(&body, SpvOpStore, id_slot_var, id_slot0);
    spv_op1(&body, SpvOpBranch, id_after_alloc);

    spv_op1(&body, SpvOpLabel, id_after_alloc);
    spv_op3(&body, SpvOpControlBarrier, id_u32_2, id_u32_2, id_u32_out_sem);

    id_slot = next_id++;
    id_slot_x_n = next_id++;
    id_vert_idx = next_id++;
    id_vert_off = next_id++;
    id_base = next_id++;
    spv_op3(&body, SpvOpLoad, id_u32, id_slot, id_slot_var);
    spv_op4(&body, SpvOpIMul, id_u32, id_slot_x_n, id_slot, id_u32_n);
    spv_op4(&body, SpvOpIAdd, id_u32, id_vert_idx, id_slot_x_n, id_inv_id);
    spv_op4(&body, SpvOpIMul, id_u32, id_vert_off, id_vert_idx, id_spec_stride);
    spv_op4(&body, SpvOpIAdd, id_u32, id_base, id_vert_off, id_u32_16);

    /* Store helper macro: MakePointerAvailable + NonPrivatePointer at QueueFamily scope */
#define EMIT_STORE_DWORD(dword_off_, u32_val_id_) do { \
    uint32_t _idx_id = next_id++; \
    uint32_t _ptr_id = next_id++; \
    ENSURE_U32_CONST((dword_off_)); \
    spv_op4(&body, SpvOpIAdd, id_u32, _idx_id, id_base, id_u32_const[(dword_off_)]); \
    spv_op5(&body, SpvOpAccessChain, id_ptr_psb_u32, _ptr_id, id_ring_ptr, id_u32_0, _idx_id); \
    spv_op5(&body, SpvOpStore, _ptr_id, (u32_val_id_), \
            SpvMemoryAccessAlignedMask | SpvMemoryAccessMakePointerAvailableMask | \
            SpvMemoryAccessNonPrivatePointerMask, 4u, id_u32_5); \
} while (0)

    if (has_pos)
    {
        uint32_t ptr_id = next_id++;
        uint32_t vec_id = next_id++;
        spv_op4(&body, SpvOpAccessChain, ptr_in_types[TCS_SCALAR_F32][4], ptr_id, id_pos_var, id_inv_id);
        spv_op3(&body, SpvOpLoad, vec_types[TCS_SCALAR_F32][4], vec_id, ptr_id);
        for (c = 0; c < 4; c++)
        {
            uint32_t comp_id, bits_id;
            if (!(pos_mask & (1u << c)))
                continue;
            comp_id = next_id++;
            bits_id = next_id++;
            spv_op4(&body, SpvOpCompositeExtract, id_f32, comp_id, vec_id, c);
            spv_op3(&body, SpvOpBitcast, id_u32, bits_id, comp_id);
            EMIT_STORE_DWORD(c, bits_id);
        }
    }

    for (i = 0; i < clip_cull_count; i++)
    {
        const struct tcs_clip_cull_elem *cc = &clip_cull_elems[i];
        uint32_t var_id = cc->is_cull ? id_cull_var : id_clip_var;
        unsigned int ring_base = cc->is_cull ? VKD3D_GS_PATCH_CULL_BASE_DWORDS : VKD3D_GS_PATCH_CLIP_BASE_DWORDS;
        for (c = cc->start_col; c < 4; c++)
        {
            unsigned int flat_idx;
            if (!(cc->mask & (1u << c)))
                continue;
            flat_idx = cc->flat_offset + (c - cc->start_col);
            if (flat_idx < 8)
            {
                uint32_t ptr_id = next_id++;
                uint32_t fval_id = next_id++;
                uint32_t bits_id = next_id++;
                ENSURE_U32_CONST(flat_idx);
                spv_op5(&body, SpvOpAccessChain, id_ptr_in_f32, ptr_id, var_id, id_inv_id, id_u32_const[flat_idx]);
                spv_op3(&body, SpvOpLoad, id_f32, fval_id, ptr_id);
                spv_op3(&body, SpvOpBitcast, id_u32, bits_id, fval_id);
                EMIT_STORE_DWORD(ring_base + flat_idx, bits_id);
            }
        }
    }

    for (i = 0; i < user_count; i++)
    {
        const struct tcs_user_input *u = &user_inputs[i];
        uint32_t ptr_id = next_id++;
        uint32_t val_id = next_id++;
        spv_op4(&body, SpvOpAccessChain, ptr_in_types[u->kind][u->width], ptr_id, u->var_id, id_inv_id);
        spv_op3(&body, SpvOpLoad, vec_types[u->kind][u->width], val_id, ptr_id);

        for (c = 0; c < u->width; c++)
        {
            uint32_t scalar_id, bits_id;
            if (!(u->mask & (1u << (u->start_col + c))))
                continue;
            if (u->width == 1)
            {
                scalar_id = val_id;
            }
            else
            {
                scalar_id = next_id++;
                spv_op4(&body, SpvOpCompositeExtract, vec_types[u->kind][1], scalar_id, val_id, c);
            }
            if (u->kind == TCS_SCALAR_U32)
            {
                bits_id = scalar_id;
            }
            else
            {
                bits_id = next_id++;
                spv_op3(&body, SpvOpBitcast, id_u32, bits_id, scalar_id);
            }
            EMIT_STORE_DWORD(VKD3D_GS_PATCH_USER_BASE_DWORDS + u->reg * 4u + u->start_col + c, bits_id);
        }
    }

#undef EMIT_STORE_DWORD
#undef ENSURE_U32_CONST
#undef ENSURE_INPUT_TYPE

    /* Make ring stores visible at QueueFamily scope before all patch threads finish and emit tess factors */
    spv_op2(&body, SpvOpMemoryBarrier, id_u32_5, id_u32_buf_sem);
    spv_op3(&body, SpvOpControlBarrier, id_u32_2, id_u32_2, id_u32_out_sem);

    spv_op2(&body, SpvOpSelectionMerge, id_exit_blk, SpvSelectionControlMaskNone);
    spv_op3(&body, SpvOpBranchConditional, id_is_zero, id_tess_blk, id_exit_blk);

    spv_op1(&body, SpvOpLabel, id_tess_blk);
    id_tf0_ptr = next_id++;
    id_tf1_ptr = next_id++;
    spv_op4(&body, SpvOpAccessChain, id_ptr_out_f32, id_tf0_ptr, id_tf_var, id_u32_0);
    spv_op2(&body, SpvOpStore, id_tf0_ptr, id_f32_1);
    spv_op4(&body, SpvOpAccessChain, id_ptr_out_f32, id_tf1_ptr, id_tf_var, id_u32_1);
    spv_op2(&body, SpvOpStore, id_tf1_ptr, id_f32_1);
    spv_op1(&body, SpvOpBranch, id_exit_blk);

    spv_op1(&body, SpvOpLabel, id_exit_blk);
    spv_op0(&body, SpvOpReturn);
    spv_op0(&body, SpvOpFunctionEnd);

    /* Assemble final SPIR-V 1.5 binary in valid section order */
    spv_buf_push(&out, SpvMagicNumber);
    spv_buf_push(&out, 0x00010500u);
    spv_buf_push(&out, 0u);
    spv_buf_push(&out, next_id);
    spv_buf_push(&out, 0u);

    spv_op1(&out, SpvOpCapability, SpvCapabilityShader);
    spv_op1(&out, SpvOpCapability, SpvCapabilityTessellation);
    spv_op1(&out, SpvOpCapability, SpvCapabilityPhysicalStorageBufferAddresses);
    spv_op1(&out, SpvOpCapability, SpvCapabilityVulkanMemoryModel);
    if (clip_total)
        spv_op1(&out, SpvOpCapability, SpvCapabilityClipDistance);
    if (cull_total)
        spv_op1(&out, SpvOpCapability, SpvCapabilityCullDistance);

    spv_op2(&out, SpvOpMemoryModel, SpvAddressingModelPhysicalStorageBuffer64, SpvMemoryModelVulkan);

    spv_entry_point(&out, SpvExecutionModelTessellationControl, id_main, iface_ids, iface_count);
    spv_op3(&out, SpvOpExecutionMode, id_main, SpvExecutionModeOutputVertices, control_points);

    spv_buf_append(&out, &decs);
    spv_buf_append(&out, &types);
    spv_buf_append(&out, &body);

    spv_buf_free(&decs);
    spv_buf_free(&types);
    spv_buf_free(&body);

    if (out.oom)
    {
        spv_buf_free(&out);
        return E_OUTOFMEMORY;
    }

    out_code->code = out.words;
    out_code->size = out.count * sizeof(uint32_t);
    out_code->meta.hash = vkd3d_shader_hash(out_code);
    out_code->meta.flags = VKD3D_SHADER_META_FLAG_REPLACED;
    out_code->meta.patch_vertex_count = control_points;
    vkd3d_shader_extract_feature_meta(out_code);
    return S_OK;
}

HRESULT d3d12_device_init_gs_patch_ring(struct d3d12_device *device)
{
    memset(&device->gs_patch_ring, 0, sizeof(device->gs_patch_ring));
    if (pthread_mutex_init(&device->gs_patch_ring.mutex, NULL) != 0)
        return E_FAIL;
    device->gs_patch_ring.mutex_initialized = true;
    return S_OK;
}

void d3d12_device_destroy_gs_patch_ring(struct d3d12_device *device)
{
    const struct vkd3d_vk_device_procs *vk_procs = &device->vk_procs;
    struct vkd3d_gs_patch_ring *ring = &device->gs_patch_ring;

    if (ring->vk_buffer != VK_NULL_HANDLE)
    {
        vkd3d_free_device_memory(device, &ring->memory);
        VK_CALL(vkDestroyBuffer(device->vk_device, ring->vk_buffer, NULL));
        ring->vk_buffer = VK_NULL_HANDLE;
    }
    ring->va = 0;
    ring->data_size = 0;

    if (ring->mutex_initialized)
    {
        pthread_mutex_destroy(&ring->mutex);
        ring->mutex_initialized = false;
    }
}

static HRESULT d3d12_device_get_gs_patch_ring(struct d3d12_device *device,
        VkDeviceAddress *va, uint64_t *data_size)
{
    const struct vkd3d_vk_device_procs *vk_procs = &device->vk_procs;
    struct vkd3d_gs_patch_ring *ring = &device->gs_patch_ring;
    D3D12_RESOURCE_DESC1 resource_desc;
    D3D12_HEAP_PROPERTIES heap_properties;
    HRESULT hr = S_OK;

    pthread_mutex_lock(&ring->mutex);
    if (ring->vk_buffer == VK_NULL_HANDLE)
    {
        memset(&resource_desc, 0, sizeof(resource_desc));
        resource_desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        resource_desc.Width = VKD3D_GS_PATCH_RING_HEADER_BYTES + VKD3D_GS_PATCH_RING_DATA_BYTES;
        resource_desc.Height = 1;
        resource_desc.DepthOrArraySize = 1;
        resource_desc.MipLevels = 1;
        resource_desc.SampleDesc.Count = 1;
        resource_desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        resource_desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;

        memset(&heap_properties, 0, sizeof(heap_properties));
        heap_properties.Type = D3D12_HEAP_TYPE_DEFAULT;

        if (FAILED(hr = vkd3d_create_buffer(device, &heap_properties, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
                &resource_desc, "gs-patch-ring", &ring->vk_buffer)))
        {
            ERR("Failed to create GS patch ring buffer, hr %#x.\n", hr);
            goto done;
        }

        if (FAILED(hr = vkd3d_allocate_internal_buffer_memory(device, ring->vk_buffer,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, &ring->memory)))
        {
            ERR("Failed to allocate GS patch ring device memory, hr %#x.\n", hr);
            VK_CALL(vkDestroyBuffer(device->vk_device, ring->vk_buffer, NULL));
            ring->vk_buffer = VK_NULL_HANDLE;
            goto done;
        }

        ring->va = vkd3d_get_buffer_device_address(device, ring->vk_buffer);
        ring->data_size = VKD3D_GS_PATCH_RING_DATA_BYTES;
    }

    *va = ring->va;
    *data_size = ring->data_size;

done:
    pthread_mutex_unlock(&ring->mutex);
    return hr;
}

static bool vkd3d_spec_info_append_u32(struct vkd3d_shader_spec_info *info,
        const VkSpecializationInfo *existing, uint32_t constant_id, uint32_t value)
{
    uint32_t n, word_offset;

    if (existing && info->spec_info.pData != info->generic_u32)
    {
        /* Copy any existing specialization data (e.g. debug ring) into generic_u32 first. */
        size_t copy_words = (existing->dataSize + sizeof(uint32_t) - 1) / sizeof(uint32_t);
        if (existing->mapEntryCount >= VKD3D_SHADER_SPEC_INFO_MAP_ENTRIES ||
                copy_words >= VKD3D_SHADER_SPEC_INFO_MAP_ENTRIES)
            return false;
        if (existing->pData != info->generic_u32)
            memmove(info->generic_u32, existing->pData, existing->dataSize);
        if (existing->pMapEntries != info->map_entries)
            memmove(info->map_entries, existing->pMapEntries,
                    existing->mapEntryCount * sizeof(*info->map_entries));
        info->spec_info.pData = info->generic_u32;
        info->spec_info.dataSize = copy_words * sizeof(uint32_t);
        info->spec_info.pMapEntries = info->map_entries;
        info->spec_info.mapEntryCount = existing->mapEntryCount;
    }
    else if (!existing && !info->spec_info.pData)
    {
        memset(info, 0, sizeof(*info));
        info->spec_info.pData = info->generic_u32;
        info->spec_info.dataSize = 0;
        info->spec_info.pMapEntries = info->map_entries;
        info->spec_info.mapEntryCount = 0;
    }

    n = info->spec_info.mapEntryCount;
    word_offset = (uint32_t)(info->spec_info.dataSize / sizeof(uint32_t));
    if (n >= VKD3D_SHADER_SPEC_INFO_MAP_ENTRIES || word_offset >= VKD3D_SHADER_SPEC_INFO_MAP_ENTRIES)
        return false;

    info->generic_u32[word_offset] = value;
    info->map_entries[n].constantID = constant_id;
    info->map_entries[n].offset = word_offset * sizeof(uint32_t);
    info->map_entries[n].size = sizeof(uint32_t);
    info->spec_info.dataSize = (word_offset + 1u) * sizeof(uint32_t);
    info->spec_info.mapEntryCount = n + 1u;
    return true;
}

static uint32_t vkd3d_floor_pow2_u64(uint64_t v)
{
    uint32_t p = 1;

    if (v <= 1)
        return 1;
    while (((uint64_t)p << 1) <= v && (p < 0x80000000u))
        p <<= 1;
    return p;
}

HRESULT vkd3d_patch_so_attach_gs_input_patch(struct d3d12_pipeline_state *state,
        struct d3d12_device *device, unsigned int gs_stage_index)
{
    struct d3d12_graphics_pipeline_state *graphics = &state->graphics;
    const struct vkd3d_vk_device_procs *vk_procs = &device->vk_procs;
    struct vkd3d_shader_signature vs_out_sig = { 0 }, gs_in_sig = { 0 };
    struct vkd3d_shader_code tcs_code = { 0 }, tes_code = { 0 };
    VkShaderModuleCreateInfo module_info;
    VkShaderModule tcs_module = VK_NULL_HANDLE, tes_module = VK_NULL_HANDLE;
    VkDeviceAddress ring_va = 0, data_va = 0;
    uint64_t ring_data_size = 0, bytes_per_patch;
    unsigned int control_points, stride_dwords = 0, vs_idx = ~0u, i;
    unsigned int tcs_idx, tes_idx;
    uint32_t slot_count, slot_mask;
    VkResult vr;
    HRESULT hr;
    int ret;

    control_points = graphics->code[gs_stage_index].meta.patch_vertex_count;
    if (control_points < 1 || control_points > VKD3D_GS_PATCH_MAX_CONTROL_POINTS)
    {
        ERR("Invalid GS InputPatch control point count %u.\n", control_points);
        return E_INVALIDARG;
    }

    if (graphics->stage_flags & (VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT |
            VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT))
    {
        ERR("GS InputPatch cannot be combined with explicit hull or domain shaders.\n");
        return E_INVALIDARG;
    }

    if (graphics->primitive_topology_type != D3D12_PRIMITIVE_TOPOLOGY_TYPE_PATCH)
    {
        ERR("GS InputPatch requires D3D12_PRIMITIVE_TOPOLOGY_TYPE_PATCH (got %u).\n",
                graphics->primitive_topology_type);
        return E_INVALIDARG;
    }

    /* When linking pre-compiled partial pipeline libraries, the pre-raster library
     * already contains the synthetic TCS+TES modules and specialization constants. */
    if (graphics->partial_linking || graphics->partial_library_count)
    {
        graphics->stage_flags |= VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT |
                VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT;
        graphics->patch_vertex_count = control_points;
        graphics->gs_input_patch_synthetic_tess = true;
        return S_OK;
    }

    for (i = 0; i < graphics->stage_count; i++)
    {
        if (graphics->cached_desc.bytecode_stages[i] == VK_SHADER_STAGE_VERTEX_BIT)
        {
            vs_idx = i;
            break;
        }
    }
    if (vs_idx == ~0u || !graphics->cached_desc.bytecode[vs_idx].BytecodeLength)
    {
        ERR("GS InputPatch requires a vertex shader stage.\n");
        return E_INVALIDARG;
    }

    if (graphics->stage_count + 2 > VKD3D_MAX_SHADER_STAGES)
    {
        ERR("Insufficient shader stage slots for synthetic GS InputPatch tessellation.\n");
        return E_FAIL;
    }

    {
        const struct vkd3d_shader_code vs_dxbc = {
            graphics->cached_desc.bytecode[vs_idx].pShaderBytecode,
            graphics->cached_desc.bytecode[vs_idx].BytecodeLength,
        };
        if ((ret = vkd3d_shader_parse_output_signature(&vs_dxbc, &vs_out_sig)) < 0)
        {
            ERR("Failed to parse VS output signature for GS InputPatch, ret %d.\n", ret);
            return hresult_from_vkd3d_result(ret);
        }
    }

    if (graphics->cached_desc.bytecode[gs_stage_index].BytecodeLength)
    {
        const struct vkd3d_shader_code gs_dxbc = {
            graphics->cached_desc.bytecode[gs_stage_index].pShaderBytecode,
            graphics->cached_desc.bytecode[gs_stage_index].BytecodeLength,
        };
        vkd3d_shader_parse_input_signature(&gs_dxbc, &gs_in_sig);
    }

    if (FAILED(hr = d3d12_device_get_gs_patch_ring(device, &ring_va, &ring_data_size)))
        goto fail;

    if (FAILED(hr = vkd3d_patch_so_build_tcs_spirv(&vs_out_sig, &gs_in_sig, control_points,
            &stride_dwords, &tcs_code)))
        goto fail;

    if (FAILED(hr = vkd3d_patch_so_build_tes_spirv(&tes_code)))
        goto fail;

    bytes_per_patch = (uint64_t)control_points * stride_dwords * sizeof(uint32_t);
    if (!bytes_per_patch || bytes_per_patch > ring_data_size)
    {
        hr = E_OUTOFMEMORY;
        goto fail;
    }
    slot_count = vkd3d_floor_pow2_u64(ring_data_size / bytes_per_patch);
    slot_mask = slot_count - 1u;

    memset(&module_info, 0, sizeof(module_info));
    module_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    module_info.codeSize = tcs_code.size;
    module_info.pCode = tcs_code.code;
    if ((vr = VK_CALL(vkCreateShaderModule(device->vk_device, &module_info, NULL, &tcs_module))) < 0)
    {
        ERR("Failed to create synthetic TCS shader module, vr %d.\n", vr);
        hr = hresult_from_vk_result(vr);
        goto fail;
    }

    module_info.codeSize = tes_code.size;
    module_info.pCode = tes_code.code;
    if ((vr = VK_CALL(vkCreateShaderModule(device->vk_device, &module_info, NULL, &tes_module))) < 0)
    {
        ERR("Failed to create synthetic TES shader module, vr %d.\n", vr);
        hr = hresult_from_vk_result(vr);
        goto fail;
    }

    tcs_idx = (unsigned int)graphics->stage_count;
    tes_idx = tcs_idx + 1u;

    /* Populate TCS stage */
    memset(&graphics->stages[tcs_idx], 0, sizeof(graphics->stages[tcs_idx]));
    graphics->stages[tcs_idx].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    graphics->stages[tcs_idx].stage = VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT;
    graphics->stages[tcs_idx].module = tcs_module;
    graphics->stages[tcs_idx].pName = "main";
    graphics->code[tcs_idx] = tcs_code;
    graphics->cached_desc.bytecode_stages[tcs_idx] = VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT;
    graphics->cached_desc.bytecode[tcs_idx].pShaderBytecode = NULL;
    graphics->cached_desc.bytecode[tcs_idx].BytecodeLength = 0;

    if (!vkd3d_spec_info_append_u32(&graphics->spec_info[tcs_idx], NULL,
                VKD3D_SHADER_GS_PATCH_RING_VA_LO_SPEC_CONSTANT, (uint32_t)(ring_va & 0xffffffffu)) ||
            !vkd3d_spec_info_append_u32(&graphics->spec_info[tcs_idx], &graphics->spec_info[tcs_idx].spec_info,
                VKD3D_SHADER_GS_PATCH_RING_VA_HI_SPEC_CONSTANT, (uint32_t)(ring_va >> 32)) ||
            !vkd3d_spec_info_append_u32(&graphics->spec_info[tcs_idx], &graphics->spec_info[tcs_idx].spec_info,
                VKD3D_SHADER_GS_PATCH_RING_STRIDE_SPEC_CONSTANT, stride_dwords) ||
            !vkd3d_spec_info_append_u32(&graphics->spec_info[tcs_idx], &graphics->spec_info[tcs_idx].spec_info,
                VKD3D_SHADER_GS_PATCH_RING_SLOT_MASK_SPEC_CONSTANT, slot_mask))
    {
        hr = E_FAIL;
        goto fail_revert_stages;
    }
    graphics->stages[tcs_idx].pSpecializationInfo = &graphics->spec_info[tcs_idx].spec_info;

    /* Populate TES stage */
    memset(&graphics->stages[tes_idx], 0, sizeof(graphics->stages[tes_idx]));
    graphics->stages[tes_idx].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    graphics->stages[tes_idx].stage = VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT;
    graphics->stages[tes_idx].module = tes_module;
    graphics->stages[tes_idx].pName = "main";
    graphics->code[tes_idx] = tes_code;
    graphics->cached_desc.bytecode_stages[tes_idx] = VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT;
    graphics->cached_desc.bytecode[tes_idx].pShaderBytecode = NULL;
    graphics->cached_desc.bytecode[tes_idx].BytecodeLength = 0;

    /* Merge patch ring data BDA and stride into GS specialization constants */
    data_va = ring_va + VKD3D_GS_PATCH_RING_HEADER_BYTES;
    if (!vkd3d_spec_info_append_u32(&graphics->spec_info[gs_stage_index],
                graphics->stages[gs_stage_index].pSpecializationInfo,
                VKD3D_SHADER_GS_PATCH_RING_VA_LO_SPEC_CONSTANT, (uint32_t)(data_va & 0xffffffffu)) ||
            !vkd3d_spec_info_append_u32(&graphics->spec_info[gs_stage_index],
                &graphics->spec_info[gs_stage_index].spec_info,
                VKD3D_SHADER_GS_PATCH_RING_VA_HI_SPEC_CONSTANT, (uint32_t)(data_va >> 32)) ||
            !vkd3d_spec_info_append_u32(&graphics->spec_info[gs_stage_index],
                &graphics->spec_info[gs_stage_index].spec_info,
                VKD3D_SHADER_GS_PATCH_RING_STRIDE_SPEC_CONSTANT, stride_dwords))
    {
        hr = E_FAIL;
        goto fail_revert_stages;
    }
    graphics->stages[gs_stage_index].pSpecializationInfo = &graphics->spec_info[gs_stage_index].spec_info;

    graphics->stage_count += 2;
    graphics->stage_flags |= VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT |
            VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT;
    graphics->patch_vertex_count = control_points;
    graphics->gs_input_patch_synthetic_tess = true;

    vkd3d_shader_free_shader_signature(&vs_out_sig);
    vkd3d_shader_free_shader_signature(&gs_in_sig);
    return S_OK;

fail_revert_stages:
    memset(&graphics->stages[tcs_idx], 0, sizeof(graphics->stages[tcs_idx]));
    memset(&graphics->stages[tes_idx], 0, sizeof(graphics->stages[tes_idx]));
    memset(&graphics->code[tcs_idx], 0, sizeof(graphics->code[tcs_idx]));
    memset(&graphics->code[tes_idx], 0, sizeof(graphics->code[tes_idx]));
fail:
    if (tcs_module != VK_NULL_HANDLE)
        VK_CALL(vkDestroyShaderModule(device->vk_device, tcs_module, NULL));
    if (tes_module != VK_NULL_HANDLE)
        VK_CALL(vkDestroyShaderModule(device->vk_device, tes_module, NULL));
    vkd3d_shader_free_shader_code(&tcs_code);
    vkd3d_shader_free_shader_code(&tes_code);
    vkd3d_shader_free_shader_signature(&vs_out_sig);
    vkd3d_shader_free_shader_signature(&gs_in_sig);
    return hr;
}
