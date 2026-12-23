/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: LGPL-2.1-or-later */
/*
 * Copyright 2026 the amdgpu-wddm fork of vkd3d-proton
 *
 * Host test of the effective SampleMask rule for attachment-free UAV-only and TIR
 * graphics pipelines (vkd3d_sample_mask.h, BD-474, BD-583). No GPU, no device.
 */

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "vkd3d_sample_mask.h"

struct sample_mask_case
{
    const char *name;
    uint32_t api_sample_mask;
    bool has_active_rtv;
    bool has_dsv;
    unsigned int sample_count;
    unsigned int forced_sample_count;
    uint32_t expected;
    bool expect_pre_bd583_fail;
};

static const struct sample_mask_case cases[] =
{
    /* BD-583: HLK SRVSwizzle (50bec227) & StaticSamplersBasic (e83378bb): zero-initialized
     * SampleDesc.Count=0, SampleMask=0, NumRenderTargets=0, DSVFormat=UNKNOWN, Forced=0. */
    { "uav_only_count0_mask0",        0x00000000u, false, false, 0, 0, ~0u, true  },
    { "uav_only_count0_mask2",        0x00000002u, false, false, 0, 0, ~0u, true  },
    /* Single-sample UAV-only (Count=1, Forced=0) ignores SampleMask. */
    { "uav_only_count1_mask0",        0x00000000u, false, false, 1, 0, ~0u, true  },
    { "uav_only_count1_mask2",        0x00000002u, false, false, 1, 0, ~0u, true  },
    { "uav_only_count1_mask_all",     0xffffffffu, false, false, 1, 0, ~0u, false },
    /* BD-474: TIR attachment-free (ForcedSampleCount > 0) ignores SampleMask. */
    { "tir_no_att_count1_forced1",    0x00000000u, false, false, 1, 1, ~0u, false },
    { "tir_no_att_count1_forced4_m0", 0x00000000u, false, false, 1, 4, ~0u, false },
    { "tir_no_att_count1_forced4_m4", 0x00000004u, false, false, 1, 4, ~0u, false },
    { "tir_no_att_count4_forced1_m0", 0x00000000u, false, false, 4, 1, ~0u, false },
    { "tir_no_att_count0_forced8_m0", 0x00000000u, false, false, 0, 8, ~0u, false },
    /* Attachment-free MSAA (SampleDesc.Count > 1, ForcedSampleCount == 0): MUST keep SampleMask
     * (protects HLK MSAA-with-no-outputs / a1f6be74). */
    { "msaa_no_att_count2_mask0",     0x00000000u, false, false, 2, 0, 0x00000000u, false },
    { "msaa_no_att_count4_mask0",     0x00000000u, false, false, 4, 0, 0x00000000u, false },
    { "msaa_no_att_count4_mask2",     0x00000002u, false, false, 4, 0, 0x00000002u, false },
    { "msaa_no_att_count8_mask5a",    0x0000005au, false, false, 8, 0, 0x0000005au, false },
    /* Pipelines with an active RTV keep SampleMask across all sample counts / forced counts. */
    { "rtv_count1_mask0",             0x00000000u, true,  false, 1, 0, 0x00000000u, false },
    { "rtv_count1_mask2",             0x00000002u, true,  false, 1, 0, 0x00000002u, false },
    { "rtv_count1_forced4_mask5",     0x00000005u, true,  false, 1, 4, 0x00000005u, false },
    { "rtv_count4_mask3",             0x00000003u, true,  false, 4, 0, 0x00000003u, false },
    /* Pipelines with a DSV (known format or unknown format with depth/stencil test) keep SampleMask. */
    { "dsv_count1_mask0",             0x00000000u, false, true,  1, 0, 0x00000000u, false },
    { "dsv_count1_mask2",             0x00000002u, false, true,  1, 0, 0x00000002u, false },
    { "dsv_count0_forced4_mask0",     0x00000000u, false, true,  0, 4, 0x00000000u, false },
    { "rtv_and_dsv_count4_maska",     0x0000000au, true,  true,  4, 0, 0x0000000au, false },
};

static size_t test_rtv_format_scan(size_t *out_failed)
{
    static const uint32_t all_unknown[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    static const uint32_t mixed_last[8]  = { 0, 0, 0, 0, 0, 0, 0, 28 };
    static const uint32_t concrete_first[8] = { 28, 0, 0, 0, 0, 0, 0, 0 };
    static const uint32_t over_max[10]   = { 0, 0, 0, 0, 0, 0, 0, 0, 28, 28 };
    size_t passed = 0, failed = 0;

    if (!vkd3d_rtv_formats_have_active(0, concrete_first, 8)) ++passed; else ++failed;
    if (!vkd3d_rtv_formats_have_active(4, NULL, 8)) ++passed; else ++failed;
    if (!vkd3d_rtv_formats_have_active(8, all_unknown, 8)) ++passed; else ++failed;
    if (vkd3d_rtv_formats_have_active(1, concrete_first, 8)) ++passed; else ++failed;
    if (!vkd3d_rtv_formats_have_active(7, mixed_last, 8)) ++passed; else ++failed;
    if (vkd3d_rtv_formats_have_active(8, mixed_last, 8)) ++passed; else ++failed;
    /* Clamps num_render_targets > max_render_targets (8), never reading indices 8..9. */
    if (!vkd3d_rtv_formats_have_active(10, over_max, 8)) ++passed; else ++failed;
    if (vkd3d_rtv_formats_have_active(99, mixed_last, 8)) ++passed; else ++failed;
    /* End-to-end with all-UNKNOWN RTV array: single-sample UAV-only still gets ~0u. */
    if (vkd3d_effective_sample_mask(0x0u, vkd3d_rtv_formats_have_active(1, all_unknown, 8),
            false, 1, 0) == ~0u)
        ++passed;
    else
        ++failed;
    /* End-to-end with mixed RTV array: concrete slot 7 preserves SampleMask. */
    if (vkd3d_effective_sample_mask(0x2u, vkd3d_rtv_formats_have_active(8, mixed_last, 8),
            false, 1, 0) == 0x2u)
        ++passed;
    else
        ++failed;

    *out_failed += failed;
    return passed;
}

int main(int argc, char **argv)
{
    bool negative_control = argc > 1 && strcmp(argv[1], "--negative-control") == 0;
    size_t i, passed = 0, failed = 0, expected_neg_fails = 0, unexpected_neg = 0;

    for (i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i)
    {
        const struct sample_mask_case *c = &cases[i];
        uint32_t got;

        if (negative_control)
        {
            /* Pre-BD-583 rule: only ForcedSampleCount > 0 ignored SampleMask. */
            got = (!c->has_active_rtv && !c->has_dsv && c->forced_sample_count > 0)
                    ? ~0u : c->api_sample_mask;
            if (c->expect_pre_bd583_fail)
                ++expected_neg_fails;
            if ((got != c->expected) != c->expect_pre_bd583_fail)
            {
                ++unexpected_neg;
                fprintf(stderr, "FAIL negative-control %s: got 0x%08x, expected_match=%d\n",
                        c->name, got, !c->expect_pre_bd583_fail);
            }
            if (got != c->expected)
                ++failed;
            else
                ++passed;
        }
        else
        {
            got = vkd3d_effective_sample_mask(c->api_sample_mask, c->has_active_rtv,
                    c->has_dsv, c->sample_count, c->forced_sample_count);
            if (got == c->expected)
            {
                ++passed;
            }
            else
            {
                ++failed;
                fprintf(stderr, "FAIL %s: got 0x%08x, expected 0x%08x\n",
                        c->name, got, c->expected);
            }
        }
    }

    if (negative_control)
    {
        if (unexpected_neg != 0 || failed != expected_neg_fails || expected_neg_fails != 4)
        {
            fprintf(stderr, "FAIL negative-control: failed=%zu expected=%zu unexpected=%zu\n",
                    failed, expected_neg_fails, unexpected_neg);
            return 1;
        }
        printf("sample_mask_test (--negative-control): pre-BD-583 rule failed exact %zu/%zu cases as expected\n",
                failed, passed + failed);
        return 0;
    }

    passed += test_rtv_format_scan(&failed);
    printf("sample_mask_test: %zu/%zu passed\n", passed, passed + failed);
    return failed ? 1 : 0;
}
