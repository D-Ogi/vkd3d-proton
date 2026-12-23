/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: LGPL-2.1-or-later
 *
 * Host test of the B8G8R8X8_* destination-alpha blend factor rewrite (vkd3d_blend_no_alpha.h, BD-457).
 * No GPU, no device. Prints PASSED or FAILED and returns 0 or 1.
 *
 *   amdgpu_wddm_vkd3d_blend_no_alpha_test.exe [--negative-control]
 */

#include <stdbool.h>
#include <stdio.h>
#include <string.h>

#include "vkd3d_blend_no_alpha.h"

static unsigned int checks, failures;
static bool negative_control;

static void check_bool(const char *name, bool got, bool expected)
{
    const bool pass = (got == expected) != negative_control;

    ++checks;
    if (!pass)
        ++failures;
    printf("%s %s: got %d, expected %d\n", pass ? "PASS" : "FAIL", name, (int)got, (int)expected);
}

static void check_factor(const char *name, enum VkBlendFactor got, enum VkBlendFactor expected)
{
    const bool pass = (got == expected) != negative_control;

    ++checks;
    if (!pass)
        ++failures;
    printf("%s %s: got %d, expected %d\n", pass ? "PASS" : "FAIL", name, (int)got, (int)expected);
}

int main(int argc, char **argv)
{
    if (argc > 1 && strcmp(argv[1], "--negative-control") == 0)
        negative_control = true;

    /* Format classification: B8G8R8X8_* matches; B8G8R8A8_* and R8G8B8A8_* do not. */
    check_bool("B8G8R8X8_UNORM", vkd3d_dxgi_format_is_no_alpha_bgra(0x58u), true);
    check_bool("B8G8R8X8_TYPELESS", vkd3d_dxgi_format_is_no_alpha_bgra(0x5cu), true);
    check_bool("B8G8R8X8_UNORM_SRGB", vkd3d_dxgi_format_is_no_alpha_bgra(0x5du), true);
    check_bool("B8G8R8A8_UNORM (negative)", vkd3d_dxgi_format_is_no_alpha_bgra(0x57u), false);
    check_bool("B8G8R8A8_TYPELESS (negative)", vkd3d_dxgi_format_is_no_alpha_bgra(0x5au), false);
    check_bool("B8G8R8A8_UNORM_SRGB (negative)", vkd3d_dxgi_format_is_no_alpha_bgra(0x5bu), false);
    check_bool("R8G8B8A8_UNORM (negative)", vkd3d_dxgi_format_is_no_alpha_bgra(0x1cu), false);

    /* Destination-alpha factors assume dst alpha == 1.0 on B8G8R8X8_*. */
    check_factor("DEST_ALPHA color",
            vkd3d_blend_factor_rewrite_no_alpha(VK_BLEND_FACTOR_DST_ALPHA, false),
            VK_BLEND_FACTOR_ONE);
    check_factor("DEST_ALPHA alpha",
            vkd3d_blend_factor_rewrite_no_alpha(VK_BLEND_FACTOR_DST_ALPHA, true),
            VK_BLEND_FACTOR_ONE);
    check_factor("INV_DEST_ALPHA color",
            vkd3d_blend_factor_rewrite_no_alpha(VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA, false),
            VK_BLEND_FACTOR_ZERO);
    check_factor("INV_DEST_ALPHA alpha",
            vkd3d_blend_factor_rewrite_no_alpha(VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA, true),
            VK_BLEND_FACTOR_ZERO);
    check_factor("SRC_ALPHA_SAT color",
            vkd3d_blend_factor_rewrite_no_alpha(VK_BLEND_FACTOR_SRC_ALPHA_SATURATE, false),
            VK_BLEND_FACTOR_ZERO);
    check_factor("SRC_ALPHA_SAT alpha",
            vkd3d_blend_factor_rewrite_no_alpha(VK_BLEND_FACTOR_SRC_ALPHA_SATURATE, true),
            VK_BLEND_FACTOR_ONE);

    /* Unrelated factors pass through untouched. */
    check_factor("SRC_ALPHA passthrough",
            vkd3d_blend_factor_rewrite_no_alpha(VK_BLEND_FACTOR_SRC_ALPHA, false),
            VK_BLEND_FACTOR_SRC_ALPHA);
    check_factor("ONE_MINUS_SRC_ALPHA passthrough",
            vkd3d_blend_factor_rewrite_no_alpha(VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, true),
            VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA);
    check_factor("DST_COLOR passthrough",
            vkd3d_blend_factor_rewrite_no_alpha(VK_BLEND_FACTOR_DST_COLOR, false),
            VK_BLEND_FACTOR_DST_COLOR);

    printf("%s (%u checks, %u failures)\n", failures ? "FAILED" : "PASSED", checks, failures);
    return failures ? 1 : 0;
}
