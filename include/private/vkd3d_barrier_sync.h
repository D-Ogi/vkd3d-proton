/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: LGPL-2.1-or-later
 *
 * Which barrier sync scopes are compute work.
 *
 * The engine maps a D3D12 barrier to Vulkan pipeline stages in command.c, inside a function that needs
 * a command list for the queue flags, the ray tracing tier, the attachment shading rate feature and the
 * render pass resolve preference. The rule for the compute stage needs none of them, so it lives here
 * and a host test drives it.
 *
 * The values mirror the IDL (include/vkd3d_d3d12.idl), so that this header needs no D3D12 header of
 * its own. The test pins the mirror, as it does for the Linear Algebra layout constants.
 */

#ifndef __VKD3D_BARRIER_SYNC_H
#define __VKD3D_BARRIER_SYNC_H

#include <stdbool.h>
#include <stdint.h>

#define VKD3D_BARRIER_SYNC_COMPUTE_SHADING 0x80u
#define VKD3D_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW 0x8000u
#define VKD3D_BARRIER_SYNC_CONVERT_LINEAR_ALGEBRA_MATRIX 0x20000000u

/* Whether the sync scope covers the Vulkan compute shader stage.
 *
 * ConvertLinearAlgebraMatrix is one of the three: the conversion the specification defines is compute
 * work, so an application that sets the bit is synchronised against the compute work it did submit
 * rather than against nothing. This engine has no conversion of its own yet.
 *
 * The caller resolves the umbrella scopes before it asks: ALL_SHADING and NON_PIXEL_SHADING add
 * COMPUTE_SHADING to the scope set, so a scope that includes compute shading arrives here with that bit
 * set. ALL returns every stage without asking at all. */
static inline bool vkd3d_barrier_sync_covers_compute(uint32_t sync)
{
    return !!(sync & (VKD3D_BARRIER_SYNC_COMPUTE_SHADING | VKD3D_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW |
            VKD3D_BARRIER_SYNC_CONVERT_LINEAR_ALGEBRA_MATRIX));
}

#endif /* __VKD3D_BARRIER_SYNC_H */
