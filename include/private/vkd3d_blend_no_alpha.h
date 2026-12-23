/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: LGPL-2.1-or-later
 *
 * Blend factor rewrite for alpha-less DXGI B8G8R8X8_* formats backed by
 * alpha-bearing VK_FORMAT_B8G8R8A8_* formats (BD-457).
 */

#ifndef __VKD3D_BLEND_NO_ALPHA_H
#define __VKD3D_BLEND_NO_ALPHA_H

#include <stdbool.h>
#include <stdint.h>
#include <vulkan/vulkan_core.h>

#define VKD3D_DXGI_FORMAT_B8G8R8X8_UNORM      0x58u
#define VKD3D_DXGI_FORMAT_B8G8R8X8_TYPELESS   0x5cu
#define VKD3D_DXGI_FORMAT_B8G8R8X8_UNORM_SRGB 0x5du

static inline bool vkd3d_dxgi_format_is_no_alpha_bgra(uint32_t dxgi_format)
{
    return dxgi_format == VKD3D_DXGI_FORMAT_B8G8R8X8_UNORM ||
            dxgi_format == VKD3D_DXGI_FORMAT_B8G8R8X8_UNORM_SRGB ||
            dxgi_format == VKD3D_DXGI_FORMAT_B8G8R8X8_TYPELESS;
}

static inline enum VkBlendFactor vkd3d_blend_factor_rewrite_no_alpha(
        enum VkBlendFactor factor, bool is_alpha)
{
    switch (factor)
    {
        case VK_BLEND_FACTOR_DST_ALPHA:
            return VK_BLEND_FACTOR_ONE;
        case VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA:
            return VK_BLEND_FACTOR_ZERO;
        case VK_BLEND_FACTOR_SRC_ALPHA_SATURATE:
            return is_alpha ? VK_BLEND_FACTOR_ONE : VK_BLEND_FACTOR_ZERO;
        default:
            return factor;
    }
}

#endif /* __VKD3D_BLEND_NO_ALPHA_H */
