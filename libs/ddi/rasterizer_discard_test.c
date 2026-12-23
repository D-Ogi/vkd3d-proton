/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: LGPL-2.1-or-later
 *
 * Host test of the rasterizer discard decision (vkd3d_rasterizer_discard.h, BD-433). No GPU, no device. Prints one
 * PASS or FAIL line per check, then PASSED or FAILED, and returns 0 or 1.
 *
 *   amdgpu_wddm_vkd3d_rasterizer_discard_test.exe [--negative-control]
 *
 * --negative-control inverts every expectation: then every check must fail, which shows that the checks can fail.
 */

#include <stdbool.h>
#include <stdio.h>
#include <string.h>

#include "vkd3d_rasterizer_discard.h"

static unsigned int checks, failures;
static bool negative_control;

static void expect(const char *name, const struct vkd3d_rasterizer_discard_inputs *in, bool discard)
{
    const bool got = vkd3d_rasterizer_discard(in);
    const bool pass = (got == discard) != negative_control;

    ++checks;
    if (!pass)
        ++failures;
    printf("%s %s: fs=%d attachment=%d depth=%d stencil=%d bounds=%d so_only=%d partial=%d: got %s, expected %s\n",
            pass ? "PASS" : "FAIL", name, in->fragment_shader, in->attachment, in->depth_enable, in->stencil_enable,
            in->depth_bounds_test_enable, in->stream_output_only, in->partial_program,
            got ? "discard" : "rasterize", discard ? "discard" : "rasterize");
}

static struct vkd3d_rasterizer_discard_inputs inputs(unsigned int bits)
{
    struct vkd3d_rasterizer_discard_inputs in;

    in.fragment_shader = bits & 1;
    in.attachment = bits & 2;
    in.depth_enable = bits & 4;
    in.stencil_enable = bits & 8;
    in.depth_bounds_test_enable = bits & 16;
    in.stream_output_only = bits & 32;
    in.partial_program = bits & 64;
    return in;
}

/* D3D11.3 15.2 and 16.9: a null pixel shader with DepthEnable and StencilEnable FALSE disables rasterization,
 * whatever views are bound. The HLK PipelineStats case: a render target is bound. */
static void test_d3d_rule(void)
{
    struct vkd3d_rasterizer_discard_inputs in = inputs(0);

    in.attachment = true;
    expect("null PS, render target, no test", &in, true);
    in.depth_enable = true;
    expect("null PS, render target, depth test", &in, false);
    in.depth_enable = false;
    in.stencil_enable = true;
    expect("null PS, render target, stencil test", &in, false);
}

/* Design: a depth bounds test keeps rasterization (an occlusion query counts the samples that pass it). */
static void test_depth_bounds(void)
{
    struct vkd3d_rasterizer_discard_inputs in = inputs(0);

    in.attachment = true;
    in.depth_bounds_test_enable = true;
    expect("null PS, attachment, depth bounds test only", &in, false);
}

/* The old optimization stays: no fragment shader and no attachment discards. */
static void test_no_output(void)
{
    unsigned int bits;

    for (bits = 0; bits < 128; ++bits)
    {
        struct vkd3d_rasterizer_discard_inputs in = inputs(bits);

        if (in.fragment_shader || in.attachment || in.stream_output_only)
            continue;
        expect("null PS, no attachment", &in, true);
    }
}

/* A fragment shader always rasterizes, unless only stream output is used. Stream output without a rasterized
 * stream always discards. */
static void test_shader_and_stream_output(void)
{
    unsigned int bits;

    for (bits = 0; bits < 128; ++bits)
    {
        struct vkd3d_rasterizer_discard_inputs in = inputs(bits);

        if (in.stream_output_only)
            expect("stream output only", &in, true);
        else if (in.fragment_shader)
            expect("fragment shader", &in, false);
    }
}

/* A partial graphics program keeps the old rule: its pre-rasterization library rasterizes. */
static void test_partial_program(void)
{
    struct vkd3d_rasterizer_discard_inputs in = inputs(0);

    in.attachment = true;
    in.partial_program = true;
    expect("partial program, null PS, attachment, no test", &in, false);
    in.attachment = false;
    expect("partial program, null PS, no attachment", &in, true);
}

int main(int argc, char **argv)
{
    if (argc > 1 && !strcmp(argv[1], "--negative-control"))
        negative_control = true;

    test_d3d_rule();
    test_depth_bounds();
    test_no_output();
    test_shader_and_stream_output();
    test_partial_program();

    printf("%s: %u of %u checks failed%s\n", failures ? "FAILED" : "PASSED", failures, checks,
            negative_control ? " (negative control: every check must fail)" : "");
    if (negative_control)
        return failures == checks ? 0 : 1;
    return failures ? 1 : 0;
}
