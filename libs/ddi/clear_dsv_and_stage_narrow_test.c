/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: LGPL-2.1-or-later */
/*
 * Host unit tests for GPU-Bound Perf #5a:
 * 1. Explicit pre-rasterization stage expansion across all 16 feature-bit combinations
 *    (tessellationShader, geometryShader, meshShader, taskShader).
 * 2. Safe srcStageMask-only VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT gating before vs
 *    after atomic device->has_task_shader_pso latches to 1 (dstStageMask always keeps
 *    TASK_SHADER_BIT_EXT when enabled).
 * 3. renderArea containment check for inline ClearDepthStencilView / ClearRenderTargetView
 *    (VUID-vkCmdClearAttachments-pRects-00016 and mismatched RTV/DSV extents).
 * 4. Active depth/stencil view and aspect-bound checks (stencil-only, depth-only,
 *    combined, and unbound).
 *
 * No GPU, no device.
 */

#define VK_NO_PROTOTYPES

#include "vkd3d_windows.h"

#include <inttypes.h>
#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "vkd3d_atomic.h"
#include "vkd3d_barrier_sync.h"
#include "vkd3d_clear_attachment.h"

static unsigned int checks;
static unsigned int failures;

#define CHECK(cond, ...) do { \
    ++checks; \
    if (!(cond)) { \
        fprintf(stderr, "FAIL (%s:%d): ", __FILE__, __LINE__); \
        fprintf(stderr, __VA_ARGS__); \
        fprintf(stderr, "\n"); \
        ++failures; \
    } \
} while (0)

static void test_pre_rasterization_stage_expansion(void)
{
    unsigned int mask;

    for (mask = 0; mask < 16u; ++mask)
    {
        bool tess = !!(mask & 1u);
        bool geom = !!(mask & 2u);
        bool mesh = !!(mask & 4u);
        bool task = !!(mask & 8u);
        VkPipelineStageFlags2 got = vkd3d_compute_pre_rasterization_stages(tess, geom, mesh, task);
        VkPipelineStageFlags2 expected = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT;

        if (tess)
        {
            expected |= VK_PIPELINE_STAGE_2_TESSELLATION_CONTROL_SHADER_BIT |
                    VK_PIPELINE_STAGE_2_TESSELLATION_EVALUATION_SHADER_BIT;
        }
        if (geom)
            expected |= VK_PIPELINE_STAGE_2_GEOMETRY_SHADER_BIT;
        if (mesh)
            expected |= VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT;
        if (task)
            expected |= VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT;

        CHECK(got == expected,
                "mask=%u (tess=%d geom=%d mesh=%d task=%d): got=%#" PRIx64 " expected=%#" PRIx64,
                mask, tess, geom, mesh, task,
                (uint64_t)got, (uint64_t)expected);
        CHECK((got & VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT) == 0,
                "mask=%u: expanded mask must never contain meta PRE_RASTERIZATION_SHADERS_BIT",
                mask);
        CHECK((got & VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT) != 0,
                "mask=%u: VERTEX_SHADER_BIT must always be present", mask);
    }
}

static void test_task_stage_src_gating(void)
{
    uint32_t has_task_shader_pso = 0;
    VkPipelineStageFlags2 full = vkd3d_compute_pre_rasterization_stages(true, true, true, true);
    VkPipelineStageFlags2 no_task = full & ~VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT;
    VkPipelineStageFlags2 no_mesh_full = vkd3d_compute_pre_rasterization_stages(true, true, false, false);
    VkPipelineStageFlags2 no_mesh_no_task = no_mesh_full & ~VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT;
    VkPipelineStageFlags2 src, dst;
    bool latched;

    /* Before any task PSO exists (has_task_shader_pso == 0):
     * - srcStageMask MUST omit TASK_SHADER_BIT_EXT while keeping VS|TCS|TES|GS|MS
     * - dstStageMask MUST retain TASK_SHADER_BIT_EXT for concurrent/deferred CL safety. */
    vkd3d_atomic_uint32_store_explicit(&has_task_shader_pso, 0, vkd3d_memory_order_relaxed);
    latched = vkd3d_atomic_uint32_load_explicit(&has_task_shader_pso, vkd3d_memory_order_acquire) != 0;

    src = vkd3d_select_pre_rasterization_stages(full, no_task, latched, true);
    dst = vkd3d_select_pre_rasterization_stages(full, no_task, latched, false);

    CHECK(!latched, "has_task_shader_pso must start at 0");
    CHECK(src == no_task, "before latch: src must equal no_task (%#" PRIx64 " vs %#" PRIx64 ")",
            (uint64_t)src, (uint64_t)no_task);
    CHECK((src & VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT) == 0,
            "before latch: src must omit TASK_SHADER_BIT_EXT");
    CHECK((src & VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT) != 0,
            "before latch: src must keep MESH_SHADER_BIT_EXT when enabled");
    CHECK(dst == full, "before latch: dst must retain full stages (%#" PRIx64 " vs %#" PRIx64 ")",
            (uint64_t)dst, (uint64_t)full);
    CHECK((dst & VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT) != 0,
            "before latch: dst must retain TASK_SHADER_BIT_EXT");

    /* After first task PSO latches has_task_shader_pso to 1 (release/acquire):
     * BOTH srcStageMask and dstStageMask MUST include TASK_SHADER_BIT_EXT. */
    vkd3d_atomic_uint32_store_explicit(&has_task_shader_pso, 1, vkd3d_memory_order_release);
    latched = vkd3d_atomic_uint32_load_explicit(&has_task_shader_pso, vkd3d_memory_order_acquire) != 0;

    src = vkd3d_select_pre_rasterization_stages(full, no_task, latched, true);
    dst = vkd3d_select_pre_rasterization_stages(full, no_task, latched, false);

    CHECK(latched, "has_task_shader_pso must read 1 after latch");
    CHECK(src == full, "after latch: src must equal full (%#" PRIx64 " vs %#" PRIx64 ")",
            (uint64_t)src, (uint64_t)full);
    CHECK((src & VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT) != 0,
            "after latch: src must include TASK_SHADER_BIT_EXT");
    CHECK(dst == full, "after latch: dst must equal full (%#" PRIx64 " vs %#" PRIx64 ")",
            (uint64_t)dst, (uint64_t)full);

    /* Device without taskShader feature: neither src nor dst may ever set TASK_SHADER_BIT_EXT. */
    src = vkd3d_select_pre_rasterization_stages(no_mesh_full, no_mesh_no_task, true, true);
    dst = vkd3d_select_pre_rasterization_stages(no_mesh_full, no_mesh_no_task, true, false);
    CHECK((src & VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT) == 0 &&
            (dst & VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT) == 0,
            "device without taskShader must never emit TASK_SHADER_BIT_EXT");

    /* Submit-time TASK_SHADER_BIT_EXT barrier decision across all 4 (omitted, has_task_pso) pairs. */
    CHECK(!vkd3d_needs_task_src_submit_barrier(false, false),
            "(omitted=0, has_task=0) must not emit submit barrier");
    CHECK(!vkd3d_needs_task_src_submit_barrier(true, false),
            "(omitted=1, has_task=0) must not emit submit barrier on non-task workloads");
    CHECK(!vkd3d_needs_task_src_submit_barrier(false, true),
            "(omitted=0, has_task=1) must not emit submit barrier for CLs recorded after first task PSO");
    CHECK(vkd3d_needs_task_src_submit_barrier(true, true),
            "(omitted=1, has_task=1) must prepend submit barrier for pre-task-PSO / reused CLs");
}

static void test_render_area_containment(void)
{
    const struct vkd3d_clear_rect_i32 full_1024 = { 0, 0, 1024, 1024 };
    const struct vkd3d_clear_rect_i32 full_512 = { 0, 0, 512, 512 };
    const VkRect2D ra_512 = { { 0, 0 }, { 512, 512 } };
    const VkRect2D ra_1024 = { { 0, 0 }, { 1024, 1024 } };
    const VkRect2D ra_offset = { { 50, 60 }, { 400, 300 } };
    const VkRect2D ra_neg_cover = { { -16, -16 }, { 528, 528 } };
    const VkRect2D ra_neg_disjoint = { { -100, -100 }, { 50, 50 } };
    const VkRect2D ra_zero = { { 0, 0 }, { 0, 0 } };
    const VkRect2D ra_high = { { INT32_MAX - 10, INT32_MAX - 10 }, { 100u, 100u } };

    /* 1. Full clear (rect_count == 0) vs renderArea sizes. */
    CHECK(vkd3d_clear_rects_i32_within_render_area(&full_512, 0, NULL, &ra_512),
            "full 512x512 inside 512x512 renderArea must pass");
    CHECK(vkd3d_clear_rects_i32_within_render_area(&full_512, 0, NULL, &ra_1024),
            "full 512x512 inside 1024x1024 renderArea must pass");
    CHECK(!vkd3d_clear_rects_i32_within_render_area(&full_1024, 0, NULL, &ra_512),
            "full 1024x1024 DSV inside smaller 512x512 renderArea must fall back");
    CHECK(!vkd3d_clear_rects_i32_within_render_area(&full_512, 0, NULL, &ra_zero),
            "full 512x512 inside zero renderArea must fall back");
    CHECK(!vkd3d_clear_rects_i32_within_render_area(&full_512, 1, NULL, &ra_512),
            "rect_count > 0 with NULL rects pointer must return false safely");
    CHECK(!vkd3d_clear_rects_i32_within_render_area(&full_512, 3, NULL, &ra_1024),
            "rect_count == 3 with NULL rects pointer must return false safely");

    /* 2. Partial rects inside vs overflowing renderArea on each edge. */
    {
        const struct vkd3d_clear_rect_i32 r_inside = { 10, 20, 512, 512 };
        const struct vkd3d_clear_rect_i32 r_over_right = { 10, 20, 513, 512 };
        const struct vkd3d_clear_rect_i32 r_over_bottom = { 10, 20, 512, 513 };
        const struct vkd3d_clear_rect_i32 r_neg_clamped_in = { -32, -32, 256, 256 };
        const struct vkd3d_clear_rect_i32 r_neg_clamped_over = { -32, -32, 600, 256 };
        const struct vkd3d_clear_rect_i32 r_empty_outside_view = { 1200, 1200, 1400, 1400 };
        const struct vkd3d_clear_rect_i32 r_empty_inverted = { 400, 400, 200, 200 };
        const struct vkd3d_clear_rect_i32 r_multi_ok[2] = {
            { 0, 0, 100, 100 },
            { 200, 200, 512, 512 },
        };
        const struct vkd3d_clear_rect_i32 r_multi_overflow[2] = {
            { 0, 0, 100, 100 },
            { 200, 200, 600, 512 },
        };

        CHECK(vkd3d_clear_rects_i32_within_render_area(&full_1024, 1, &r_inside, &ra_512),
                "partial rect within 512x512 renderArea must pass");
        CHECK(!vkd3d_clear_rects_i32_within_render_area(&full_1024, 1, &r_over_right, &ra_512),
                "partial rect overflowing right edge must fall back");
        CHECK(!vkd3d_clear_rects_i32_within_render_area(&full_1024, 1, &r_over_bottom, &ra_512),
                "partial rect overflowing bottom edge must fall back");
        CHECK(vkd3d_clear_rects_i32_within_render_area(&full_1024, 1, &r_neg_clamped_in, &ra_512),
                "negative-origin rect clamped to [0..256) must pass inside 512x512");
        CHECK(!vkd3d_clear_rects_i32_within_render_area(&full_1024, 1, &r_neg_clamped_over, &ra_512),
                "negative-origin rect clamped to [0..600) must fall back for 512x512");
        CHECK(vkd3d_clear_rects_i32_within_render_area(&full_1024, 1, &r_empty_outside_view, &ra_512),
                "rect empty after clamping to view bounds is skipped and passes");
        CHECK(vkd3d_clear_rects_i32_within_render_area(&full_1024, 1, &r_empty_inverted, &ra_512),
                "inverted empty rect is skipped and passes");
        CHECK(vkd3d_clear_rects_i32_within_render_area(&full_1024, 2, r_multi_ok, &ra_512),
                "all partial rects inside renderArea must pass");
        CHECK(!vkd3d_clear_rects_i32_within_render_area(&full_1024, 2, r_multi_overflow, &ra_512),
                "multi-rect array with one overflowing rect must fall back");
    }

    /* 3. Positive-offset and negative-offset renderArea, plus int32+uint32 overflow safety. */
    {
        const struct vkd3d_clear_rect_i32 r_exact = { 50, 60, 450, 360 };
        const struct vkd3d_clear_rect_i32 r_left_under = { 49, 60, 450, 360 };
        const struct vkd3d_clear_rect_i32 r_top_under = { 50, 59, 450, 360 };
        const struct vkd3d_clear_rect_i32 r_right_over = { 50, 60, 451, 360 };
        const struct vkd3d_clear_rect_i32 r_bottom_over = { 50, 60, 450, 361 };
        const struct vkd3d_clear_rect_i32 full_high = { 0, 0, INT32_MAX, INT32_MAX };
        const struct vkd3d_clear_rect_i32 r_high_in = { INT32_MAX - 5, INT32_MAX - 5, INT32_MAX, INT32_MAX };

        CHECK(vkd3d_clear_rects_i32_within_render_area(&full_512, 1, &r_exact, &ra_offset),
                "exact match to positive-offset renderArea must pass");
        CHECK(!vkd3d_clear_rects_i32_within_render_area(&full_512, 1, &r_left_under, &ra_offset),
                "rect left of offset renderArea must fall back");
        CHECK(!vkd3d_clear_rects_i32_within_render_area(&full_512, 1, &r_top_under, &ra_offset),
                "rect above offset renderArea must fall back");
        CHECK(!vkd3d_clear_rects_i32_within_render_area(&full_512, 1, &r_right_over, &ra_offset),
                "rect right of offset renderArea must fall back");
        CHECK(!vkd3d_clear_rects_i32_within_render_area(&full_512, 1, &r_bottom_over, &ra_offset),
                "rect below offset renderArea must fall back");
        CHECK(!vkd3d_clear_rects_i32_within_render_area(&full_512, 0, NULL, &ra_offset),
                "full clear starting at (0,0) with positive-offset renderArea must fall back");

        CHECK(vkd3d_clear_rects_i32_within_render_area(&full_512, 0, NULL, &ra_neg_cover),
                "full 512x512 inside negative-offset [-16,512) renderArea must pass");
        CHECK(!vkd3d_clear_rects_i32_within_render_area(&full_512, 0, NULL, &ra_neg_disjoint),
                "full 512x512 outside disjoint negative renderArea must fall back");

        CHECK(vkd3d_clear_rects_i32_within_render_area(&full_high, 1, &r_high_in, &ra_high),
                "high-coordinate int32+uint32 renderArea bound must not overflow 32-bit");
    }
}

static void test_dsv_active_views_and_aspects(void)
{
    const VkImageView valid_depth = (VkImageView)(uintptr_t)0x1001u;
    const VkImageView valid_stencil = (VkImageView)(uintptr_t)0x1002u;
    const VkImageAspectFlags depth_bit = VK_IMAGE_ASPECT_DEPTH_BIT;
    const VkImageAspectFlags stencil_bit = VK_IMAGE_ASPECT_STENCIL_BIT;
    const VkImageAspectFlags both_bits = depth_bit | stencil_bit;

    /* Neither depth nor stencil active. */
    CHECK(!vkd3d_dsv_has_active_view(VK_NULL_HANDLE, VK_NULL_HANDLE),
            "neither view bound must report inactive");
    CHECK(!vkd3d_dsv_clear_aspects_bound(depth_bit, VK_NULL_HANDLE, VK_NULL_HANDLE),
            "depth clear with no views must fail");
    CHECK(!vkd3d_dsv_clear_aspects_bound(stencil_bit, VK_NULL_HANDLE, VK_NULL_HANDLE),
            "stencil clear with no views must fail");
    CHECK(!vkd3d_dsv_clear_aspects_bound(both_bits, VK_NULL_HANDLE, VK_NULL_HANDLE),
            "combined clear with no views must fail");

    /* Stencil-only active rendering (depth == VK_NULL_HANDLE, stencil != VK_NULL_HANDLE). */
    CHECK(vkd3d_dsv_has_active_view(VK_NULL_HANDLE, valid_stencil),
            "stencil-only rendering must report active DSV view");
    CHECK(vkd3d_dsv_clear_aspects_bound(stencil_bit, VK_NULL_HANDLE, valid_stencil),
            "stencil clear in stencil-only rendering must pass");
    CHECK(!vkd3d_dsv_clear_aspects_bound(depth_bit, VK_NULL_HANDLE, valid_stencil),
            "depth clear in stencil-only rendering must fall back");
    CHECK(!vkd3d_dsv_clear_aspects_bound(both_bits, VK_NULL_HANDLE, valid_stencil),
            "combined clear in stencil-only rendering must fall back");

    /* Depth-only active rendering (depth != VK_NULL_HANDLE, stencil == VK_NULL_HANDLE). */
    CHECK(vkd3d_dsv_has_active_view(valid_depth, VK_NULL_HANDLE),
            "depth-only rendering must report active DSV view");
    CHECK(vkd3d_dsv_clear_aspects_bound(depth_bit, valid_depth, VK_NULL_HANDLE),
            "depth clear in depth-only rendering must pass");
    CHECK(!vkd3d_dsv_clear_aspects_bound(stencil_bit, valid_depth, VK_NULL_HANDLE),
            "stencil clear in depth-only rendering must fall back");
    CHECK(!vkd3d_dsv_clear_aspects_bound(both_bits, valid_depth, VK_NULL_HANDLE),
            "combined clear in depth-only rendering must fall back");

    /* Combined depth+stencil active rendering. */
    CHECK(vkd3d_dsv_has_active_view(valid_depth, valid_stencil),
            "combined rendering must report active DSV view");
    CHECK(vkd3d_dsv_clear_aspects_bound(depth_bit, valid_depth, valid_stencil),
            "depth clear in combined rendering must pass");
    CHECK(vkd3d_dsv_clear_aspects_bound(stencil_bit, valid_depth, valid_stencil),
            "stencil clear in combined rendering must pass");
    CHECK(vkd3d_dsv_clear_aspects_bound(both_bits, valid_depth, valid_stencil),
            "combined clear in combined rendering must pass");
    CHECK(!vkd3d_dsv_clear_aspects_bound(0, valid_depth, valid_stencil),
            "empty aspect mask must not pass");
}

int main(void)
{
    test_pre_rasterization_stage_expansion();
    test_task_stage_src_gating();
    test_render_area_containment();
    test_dsv_active_views_and_aspects();

    printf("clear_dsv_and_stage_narrow_test: %u checks, %u failures\n", checks, failures);
    return failures ? 1 : 0;
}
