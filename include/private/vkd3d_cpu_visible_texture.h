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

/* amdgpu-wddm fork: where a texture on a CPU-visible heap lives, without a device, so that a host test
 * (libs/ddi/cpu_visible_texture_test.c) can drive the rule. resource.c asks it when it places a texture on a
 * CPU-visible heap. */

#ifndef __VKD3D_CPU_VISIBLE_TEXTURE_H
#define __VKD3D_CPU_VISIBLE_TEXTURE_H

#include <stdbool.h>

enum vkd3d_cpu_visible_texture
{
    /* A heap with memory of the engine's own: the image is in other memory of its own, and the heap holds a packed
     * linear copy that command lists keep in agreement with the image (upstream vkd3d-proton). */
    VKD3D_CPU_VISIBLE_TEXTURE_STAGING_COPY,
    /* A heap over the shell's memory: the image itself is bound to the heap's memory. */
    VKD3D_CPU_VISIBLE_TEXTURE_IN_PLACE,
    /* Refused. */
    VKD3D_CPU_VISIBLE_TEXTURE_REFUSED,
};

/* A texture of sample_count samples, depth_stencil for a depth or stencil format, on a CPU-visible heap;
 * borrowed_heap for a heap over the shell's memory (CreateHeapFromMemory, bc250_vkd3d_engine.h V10).
 * Rule V16: a borrowed heap has no memory of the engine's own for the image of a staging copy, so the image itself
 * is bound to the heap's memory, without compression, and the bytes the CPU sees through MapHeap are the image in
 * the device's tiling. Only a single-sample colour image has all of its state in those bytes: more than one sample
 * adds FMASK and CMASK, and depth or stencil adds HTILE, so these are refused. */
static inline enum vkd3d_cpu_visible_texture vkd3d_cpu_visible_texture_placement(bool borrowed_heap,
        unsigned int sample_count, bool depth_stencil)
{
    if (!borrowed_heap)
        return VKD3D_CPU_VISIBLE_TEXTURE_STAGING_COPY;
    if (sample_count > 1 || depth_stencil)
        return VKD3D_CPU_VISIBLE_TEXTURE_REFUSED;
    return VKD3D_CPU_VISIBLE_TEXTURE_IN_PLACE;
}

#endif
