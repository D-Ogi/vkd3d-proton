/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: LGPL-2.1-or-later
 *
 * Pure inline checks for in-render-pass attachment clears (vkCmdClearAttachments):
 * 1. Containment of clamped clear rects inside VkRenderingInfo::renderArea
 *    (VUID-vkCmdClearAttachments-pRects-00016 and full-coverage correctness when
 *    a bound DSV or RTV is larger than the active renderArea).
 * 2. Active depth/stencil attachment view presence for depth-only, stencil-only,
 *    and combined depth-stencil clears.
 */

#ifndef __VKD3D_CLEAR_ATTACHMENT_H
#define __VKD3D_CLEAR_ATTACHMENT_H

#include <stdbool.h>
#include <stdint.h>
#include <vulkan/vulkan_core.h>

struct vkd3d_clear_rect_i32
{
    int32_t left;
    int32_t top;
    int32_t right;
    int32_t bottom;
};

/* Returns true if the D3D12 clear rect [left, right) x [top, bottom), after clamping
 * to the attachment view bounds [full_left, full_right) x [full_top, full_bottom)
 * (matching vk_rect_from_d3d12), is either empty (skipped without emitting
 * vkCmdClearAttachments) or completely contained inside render_area. */
static inline bool vkd3d_clear_rect_within_render_area(
        int32_t left, int32_t top, int32_t right, int32_t bottom,
        int32_t full_left, int32_t full_top, int32_t full_right, int32_t full_bottom,
        const VkRect2D *render_area)
{
    int64_t ra_left = (int64_t)render_area->offset.x;
    int64_t ra_top = (int64_t)render_area->offset.y;
    int64_t ra_right = ra_left + (int64_t)render_area->extent.width;
    int64_t ra_bottom = ra_top + (int64_t)render_area->extent.height;
    int32_t clamped_left = left > full_left ? left : full_left;
    int32_t clamped_right = right < full_right ? right : full_right;
    int32_t clamped_top = top > full_top ? top : full_top;
    int32_t clamped_bottom = bottom < full_bottom ? bottom : full_bottom;

    if (clamped_left >= clamped_right || clamped_top >= clamped_bottom)
        return true;

    return (int64_t)clamped_left >= ra_left &&
            (int64_t)clamped_top >= ra_top &&
            (int64_t)clamped_right <= ra_right &&
            (int64_t)clamped_bottom <= ra_bottom;
}

static inline bool vkd3d_clear_rects_i32_within_render_area(
        const struct vkd3d_clear_rect_i32 *full_rect,
        uint32_t rect_count, const struct vkd3d_clear_rect_i32 *rects,
        const VkRect2D *render_area)
{
    uint32_t i;

    if (!rect_count)
    {
        return vkd3d_clear_rect_within_render_area(
                full_rect->left, full_rect->top, full_rect->right, full_rect->bottom,
                full_rect->left, full_rect->top, full_rect->right, full_rect->bottom,
                render_area);
    }

    if (!rects)
        return false;

    for (i = 0; i < rect_count; ++i)
    {
        if (!vkd3d_clear_rect_within_render_area(
                rects[i].left, rects[i].top, rects[i].right, rects[i].bottom,
                full_rect->left, full_rect->top, full_rect->right, full_rect->bottom,
                render_area))
            return false;
    }

    return true;
}

static inline bool vkd3d_dsv_has_active_view(VkImageView depth_image_view, VkImageView stencil_image_view)
{
    return depth_image_view != VK_NULL_HANDLE || stencil_image_view != VK_NULL_HANDLE;
}

/* Returns true if every depth/stencil aspect requested in clear_aspects has a non-null
 * active rendering attachment image view in the current render pass. */
static inline bool vkd3d_dsv_clear_aspects_bound(VkImageAspectFlags clear_aspects,
        VkImageView depth_image_view, VkImageView stencil_image_view)
{
    if ((clear_aspects & VK_IMAGE_ASPECT_DEPTH_BIT) && depth_image_view == VK_NULL_HANDLE)
        return false;
    if ((clear_aspects & VK_IMAGE_ASPECT_STENCIL_BIT) && stencil_image_view == VK_NULL_HANDLE)
        return false;
    return (clear_aspects & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) != 0;
}

#endif /* __VKD3D_CLEAR_ATTACHMENT_H */
