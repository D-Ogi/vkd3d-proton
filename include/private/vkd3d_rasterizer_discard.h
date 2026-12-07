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
 * The rule: a pipeline with no fragment shader and no attachment discards (upstream vkd3d fa0f6f58, an
 * optimization), and so does a pipeline whose stream output has no rasterized stream. */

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
    return (!in->attachment && !in->fragment_shader) || in->stream_output_only;
}

#endif /* __VKD3D_RASTERIZER_DISCARD_H */
