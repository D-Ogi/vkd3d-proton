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

/* amdgpu-wddm fork: effective VkPipelineMultisampleStateCreateInfo::pSampleMask
 * decision for a D3D12 graphics pipeline (BD-474, BD-583), without a device, so
 * that a host test (libs/ddi/sample_mask_test.c) can drive it directly. */

#ifndef __VKD3D_SAMPLE_MASK_H
#define __VKD3D_SAMPLE_MASK_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* Returns true if any RTV slot in rtv_formats[0..min(num_render_targets, max_render_targets)-1]
 * holds a concrete format (non-zero, i.e., not DXGI_FORMAT_UNKNOWN). */
static inline bool vkd3d_rtv_formats_have_active(
        unsigned int num_render_targets,
        const uint32_t *rtv_formats,
        size_t max_render_targets)
{
    size_t count, i;

    if (!rtv_formats || !num_render_targets)
        return false;
    count = num_render_targets;
    if (count > max_render_targets)
        count = max_render_targets;
    for (i = 0; i < count; ++i)
    {
        if (rtv_formats[i] != 0u)
            return true;
    }
    return false;
}

static inline uint32_t vkd3d_effective_sample_mask(
        uint32_t api_sample_mask,
        bool has_active_rtv,
        bool has_dsv,
        unsigned int sample_count,
        unsigned int forced_sample_count)
{
    /* Per D3D11.3 section 3.5.6.4 (UAV-Only Rasterization with Multisampling) and
     * D3D12 VulkanOn12.md (sample counts with no outputs): when no active RTV or DSV
     * attachment is configured, SampleMask does not mask rasterizer or UAV coverage
     * for TIR (ForcedSampleCount > 0) or single-sample UAV-only rendering
     * (ForcedSampleCount == 0 && SampleDesc.Count <= 1, where 0 is equivalent to 1).
     * Attachment-free MSAA (SampleDesc.Count > 1 && ForcedSampleCount == 0) and
     * pipelines with an active RTV or DSV keep the application SampleMask. */
    if (!has_active_rtv && !has_dsv && (forced_sample_count > 0 || sample_count <= 1))
        return ~0u;
    return api_sample_mask;
}

#endif
