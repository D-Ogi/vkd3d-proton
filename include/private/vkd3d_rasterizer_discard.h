/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: LGPL-2.1-or-later */
/*
 * Copyright 2026 the amdgpu-wddm fork of vkd3d-proton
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

/* amdgpu-wddm fork: the decision whether a graphics pipeline discards its primitives before rasterization
 * (rasterizerDiscardEnable), without a device, so that a host test (libs/ddi/rasterizer_discard_test.c) can drive
 * it. d3d12_pipeline_state_init_graphics_create_info calls it.
 *
 * The D3D rule (D3D11.3 functional specification 15.2 and 16.9, kept by D3D12): rasterization is disabled when the
 * pixel shader is NULL and DepthEnable and StencilEnable are both FALSE, whatever views are bound. Then CInvocations
 * and CPrimitives of the pipeline statistics do not count, and no sample reaches the output merger.
 *
 * Before BD-433 the engine discarded only a pipeline with no fragment shader and no attachment (upstream vkd3d
 * fa0f6f58, an optimization). A null pixel shader with a render target format was rasterized, and the clipper
 * counted its primitives: HLK "WGF11 Pixel Shader", group PipelineStats, "CInvocation (3) is not the expected
 * value (0)".
 *
 * The rule here keeps that optimization and adds the D3D rule:
 * - It reads the application's DepthEnable and StencilEnable, not the state after the engine drops the tests that
 *   the DSV format cannot do. So only the D3D case changes; a pipeline that the application gave a test keeps its
 *   rasterization.
 * - A depth bounds test keeps rasterization. The D3D11 rule has no depth bounds test (it did not exist then), and an
 *   occlusion query counts the samples that pass it.
 * - A partial graphics program keeps the old rule. Its pre-rasterization library is compiled with rasterization on
 *   (d3d12_partial_graphics_library_create_single), and the link adds the empty fragment-shader library only when
 *   the linked state does not discard; a discard decided at the link would not match the library. */

#ifndef __VKD3D_RASTERIZER_DISCARD_H
#define __VKD3D_RASTERIZER_DISCARD_H

#include <stdbool.h>

struct vkd3d_rasterizer_discard_inputs
{
    /* The pipeline has a fragment shader. */
    bool fragment_shader;
    /* NumRenderTargets is not 0, or a depth-stencil format with a test or a depth bias, or an unknown depth-stencil
     * format with a test (have_attachment of d3d12_pipeline_state_init_graphics_create_info). */
    bool attachment;
    /* DepthEnable, StencilEnable and DepthBoundsTestEnable of the application's depth-stencil state. */
    bool depth_enable;
    bool stencil_enable;
    bool depth_bounds_test_enable;
    /* Stream output with D3D12_SO_NO_RASTERIZED_STREAM. */
    bool stream_output_only;
    /* The state of a partial graphics program (a library or its link). */
    bool partial_program;
};

static inline bool vkd3d_rasterizer_discard(const struct vkd3d_rasterizer_discard_inputs *in)
{
    if (in->stream_output_only)
        return true;
    if (in->fragment_shader)
        return false;
    if (!in->attachment)
        return true;
    if (in->partial_program)
        return false;
    return !in->depth_enable && !in->stencil_enable && !in->depth_bounds_test_enable;
}

#endif /* __VKD3D_RASTERIZER_DISCARD_H */
