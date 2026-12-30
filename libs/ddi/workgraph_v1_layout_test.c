/*
 * Copyright (c) 2026 D-Ogi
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

#define VKD3D_DBG_CHANNEL VKD3D_DBG_CHANNEL_API

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../vkd3d/vkd3d_private.h"
#include "../vkd3d/vkd3d_wg_v1_layout.h"
#include <dxil_spirv_c.h>

STATIC_ASSERT(offsetof(struct vkd3d_shader_node_input_push_signature, node_broadcast_slice_bda) ==
        DXIL_SPV_NODE_BROADCAST_SLICE_OFFSET);
STATIC_ASSERT(sizeof(struct vkd3d_shader_node_input_push_signature) ==
        DXIL_SPV_NODE_BROADCAST_SLICE_OFFSET + sizeof(VkDeviceAddress));
STATIC_ASSERT(sizeof(struct vkd3d_wg_broadcast_slice) == 16);
STATIC_ASSERT(sizeof(struct vkd3d_wg_v1_sched_header) == 64);
STATIC_ASSERT(offsetof(struct vkd3d_wg_v1_sched_header, progress_seq) == 48);
STATIC_ASSERT(offsetof(struct vkd3d_wg_v1_sched_header, prev_progress_seq) == 56);
STATIC_ASSERT(sizeof(struct vkd3d_wg_v1_abort_status) == 16);

static int g_failures;

#define CHECK(cond, fmt, ...) \
    do { \
        if (!(cond)) { \
            fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
            g_failures++; \
        } \
    } while (0)

static void test_abi_constants(void)
{
    struct vkd3d_shader_node_input_push_signature push_zero;
    const uint8_t *raw;
    uint64_t bda_readback = 0;
    size_t i;

    CHECK(VK_AMDGPU_CONDITIONAL_LOOP_SPEC_VERSION == 1u, "spec version mismatch");
    CHECK(VK_AMDGPU_CONDITIONAL_LOOP_IB_HDR == 0xC0023F00u, "IB hdr mismatch");
    CHECK(VK_AMDGPU_CONDITIONAL_LOOP_IB_CHAIN_VALID == 0x00900000u, "chain/valid flag mismatch");
    CHECK(DXIL_SPV_NODE_BROADCAST_SLICE_OFFSET == 80u,
            "DXIL_SPV_NODE_BROADCAST_SLICE_OFFSET %u != 80", DXIL_SPV_NODE_BROADCAST_SLICE_OFFSET);
    CHECK(offsetof(struct vkd3d_shader_node_input_push_signature, node_broadcast_slice_bda) ==
            DXIL_SPV_NODE_BROADCAST_SLICE_OFFSET,
            "node_broadcast_slice_bda offset %zu != %u",
            offsetof(struct vkd3d_shader_node_input_push_signature, node_broadcast_slice_bda),
            DXIL_SPV_NODE_BROADCAST_SLICE_OFFSET);
    CHECK(sizeof(struct vkd3d_shader_node_input_push_signature) ==
            DXIL_SPV_NODE_BROADCAST_SLICE_OFFSET + sizeof(VkDeviceAddress),
            "push signature size %zu != %zu", sizeof(struct vkd3d_shader_node_input_push_signature),
            (size_t)(DXIL_SPV_NODE_BROADCAST_SLICE_OFFSET + sizeof(VkDeviceAddress)));
    CHECK(sizeof(struct vkd3d_wg_broadcast_slice) == 16,
            "broadcast slice size %zu != 16", sizeof(struct vkd3d_wg_broadcast_slice));
    CHECK(sizeof(struct vkd3d_workgraph_output_guard) == 32,
            "output guard size %zu != 32", sizeof(struct vkd3d_workgraph_output_guard));
    CHECK(offsetof(struct vkd3d_workgraph_output_guard, empty_counts_word_offset) == 12,
            "empty_counts_word_offset %zu != 12",
            offsetof(struct vkd3d_workgraph_output_guard, empty_counts_word_offset));

    /* Verify zero-initialized push data keeps node_broadcast_slice_bda == 0 across all 88 bytes,
     * and writing a BDA lands strictly at bytes [80..87]. */
    memset(&push_zero, 0, sizeof(push_zero));
    CHECK(push_zero.node_broadcast_slice_bda == 0, "zero-init broadcast slice BDA != 0");
    raw = (const uint8_t *)&push_zero;
    for (i = 0; i < sizeof(push_zero); i++)
        CHECK(raw[i] == 0, "zero-init push byte %zu != 0", i);

    push_zero.node_broadcast_slice_bda = 0x123456789abcdef0ull;
    memcpy(&bda_readback, raw + DXIL_SPV_NODE_BROADCAST_SLICE_OFFSET, sizeof(bda_readback));
    CHECK(bda_readback == 0x123456789abcdef0ull, "broadcast slice BDA not at offset 80");
}

static void test_empty_records_zero_demand_and_min_size(void)
{
    /* Case 1: Private [MaxRecords(1<<30)] EmptyNodeOutput on a 2-level graph -> MinSizeInBytes < 1 MiB. */
    struct vkd3d_wg_v1_output_desc out_huge_empty;
    struct vkd3d_wg_v1_output_desc shared_empty[2];
    uint64_t w_total[VKD3D_WG_V1_COMP_COUNT];
    uint64_t w_per_target[VKD3D_WG_V1_MAX_LEVELS][VKD3D_WG_V1_COMP_COUNT];
    struct vkd3d_wg_v1_fixed_params fp;
    struct vkd3d_wg_v1_requirements req;
    uint64_t p_min[VKD3D_WG_V1_MAX_LEVELS] = { 0 };
    uint64_t e_min[VKD3D_WG_V1_MAX_LEVELS] = { 0 };
    uint64_t o_min[VKD3D_WG_V1_MAX_LEVELS] = { 0 };

    memset(&out_huge_empty, 0, sizeof(out_huge_empty));
    out_huge_empty.max_records = 1u << 30;
    out_huge_empty.max_target_stride = 0;
    out_huge_empty.shared_owner = UINT32_MAX;
    out_huge_empty.target_level = 1;
    out_huge_empty.has_live_target = true;

    CHECK(vkd3d_wg_v1_compute_slot_w(&out_huge_empty, 1, w_total, w_per_target), "huge empty W failed");
    CHECK(w_total[VKD3D_WG_V1_COMP_PAYLOAD] == 0, "empty payload demand %"PRIu64" != 0", w_total[0]);
    CHECK(w_total[VKD3D_WG_V1_COMP_ENTRIES] == 0, "empty entries demand %"PRIu64" != 0", w_total[1]);
    CHECK(w_total[VKD3D_WG_V1_COMP_OFFSETS] == 0, "empty offsets demand %"PRIu64" != 0", w_total[2]);

    /* Case 2: MaxRecordsSharedWith of two EmptyNodeOutputs with MaxRecords(65536) -> (0, 0, 0). */
    memset(shared_empty, 0, sizeof(shared_empty));
    shared_empty[0].max_records = 65536;
    shared_empty[0].max_target_stride = 0;
    shared_empty[0].shared_owner = UINT32_MAX;
    shared_empty[0].target_level = 1;
    shared_empty[0].has_live_target = true;
    shared_empty[1].max_records = 65536;
    shared_empty[1].max_target_stride = 0;
    shared_empty[1].shared_owner = 0;
    shared_empty[1].shared_budget = true;
    shared_empty[1].target_level = 1;
    shared_empty[1].has_live_target = true;

    CHECK(vkd3d_wg_v1_compute_slot_w(shared_empty, 2, w_total, w_per_target), "shared empty W failed");
    CHECK(w_total[VKD3D_WG_V1_COMP_PAYLOAD] == 0 && w_total[VKD3D_WG_V1_COMP_ENTRIES] == 0 &&
            w_total[VKD3D_WG_V1_COMP_OFFSETS] == 0, "shared empty must demand (0,0,0)");

    memset(&fp, 0, sizeof(fp));
    fp.num_levels = 2;
    fp.num_pipelines = 2;
    fp.total_occurrences = 2;
    fp.total_owners = 2;
    fp.level_owner_counts[0] = 1;
    fp.level_owner_counts[1] = 1;
    fp.level_empty_counts[1] = 1;

    CHECK(vkd3d_wg_v1_compute_requirements(&fp, p_min, e_min, o_min, 0, &req), "2-level empty req failed");
    CHECK(req.valid, "2-level empty req invalid");
    CHECK(req.min_backing_size < 1024ull * 1024ull,
            "2-level empty MinSizeInBytes %"PRIu64" >= 1 MiB", req.min_backing_size);
    CHECK(req.fixed.empty_counts_word_offset == (req.fixed.empty_staging_offset - 8) / 4,
            "empty_counts_word_offset mismatch");
    CHECK(req.fixed.output_guard_offset + 32 == req.fixed.fixed_size,
            "output_guard must sit strictly at end of fixed bookkeeping");
}

static void test_shared_mixed_and_skip_level_edges(void)
{
    /* Mixed MaxRecordsSharedWith group: empty + 20 B (align16=32) + 52 B (align16=64), M=16. */
    struct vkd3d_wg_v1_output_desc mixed[3];
    uint64_t w_total[VKD3D_WG_V1_COMP_COUNT];
    uint64_t w_per_target[VKD3D_WG_V1_MAX_LEVELS][VKD3D_WG_V1_COMP_COUNT];

    memset(mixed, 0, sizeof(mixed));
    mixed[0].max_records = 16;
    mixed[0].max_target_stride = 0; /* empty owner */
    mixed[0].shared_owner = UINT32_MAX;
    mixed[0].target_level = 1;
    mixed[0].has_live_target = true;

    mixed[1].max_records = 16;
    mixed[1].max_target_stride = 20; /* align16 = 32 */
    mixed[1].shared_owner = 0;
    mixed[1].shared_budget = true;
    mixed[1].target_level = 1;
    mixed[1].has_live_target = true;

    mixed[2].max_records = 16;
    mixed[2].max_target_stride = 52; /* align16 = 64 */
    mixed[2].shared_owner = 0;
    mixed[2].shared_budget = true;
    mixed[2].target_level = 2; /* skip-level edge L=0 -> T=2 */
    mixed[2].has_live_target = true;

    CHECK(vkd3d_wg_v1_compute_slot_w(mixed, 3, w_total, w_per_target), "mixed shared W failed");
    /* Total group charged ONCE at max stride 64 * 16 = 1024. */
    CHECK(w_total[VKD3D_WG_V1_COMP_PAYLOAD] == 16 * 64,
            "mixed payload %"PRIu64" != 1024", w_total[VKD3D_WG_V1_COMP_PAYLOAD]);
    CHECK(w_total[VKD3D_WG_V1_COMP_ENTRIES] == 16,
            "mixed entries %"PRIu64" != 16", w_total[VKD3D_WG_V1_COMP_ENTRIES]);
    CHECK(w_total[VKD3D_WG_V1_COMP_OFFSETS] == 16,
            "mixed offsets %"PRIu64" != 16", w_total[VKD3D_WG_V1_COMP_OFFSETS]);
    /* Per-target aggregation: T=1 sees 16*32=512, skip-level T=2 sees 16*64=1024. */
    CHECK(w_per_target[1][VKD3D_WG_V1_COMP_PAYLOAD] == 16 * 32,
            "T=1 payload %"PRIu64" != 512", w_per_target[1][VKD3D_WG_V1_COMP_PAYLOAD]);
    CHECK(w_per_target[2][VKD3D_WG_V1_COMP_PAYLOAD] == 16 * 64,
            "T=2 skip-level payload %"PRIu64" != 1024", w_per_target[2][VKD3D_WG_V1_COMP_PAYLOAD]);
}

static void test_8byte_start_address_and_scaling(void)
{
    struct vkd3d_wg_v1_fixed_params fp;
    struct vkd3d_wg_v1_requirements req;
    struct vkd3d_wg_v1_backing_layout lay_min, lay_mid, lay_max;
    uint64_t p_min[VKD3D_WG_V1_MAX_LEVELS] = { 0 };
    uint64_t e_min[VKD3D_WG_V1_MAX_LEVELS] = { 0 };
    uint64_t o_min[VKD3D_WG_V1_MAX_LEVELS] = { 0 };
    const uint64_t start_addrs[] = { 0x100000ull, 0x100008ull, 0x100018ull, 0x100038ull };
    size_t i;

    memset(&fp, 0, sizeof(fp));
    fp.num_levels = 3;
    fp.num_pipelines = 4;
    fp.total_occurrences = 5;
    fp.total_owners = 4;
    fp.total_readers = 1;
    fp.level_owner_counts[0] = 1;
    fp.level_owner_counts[1] = 2;
    fp.level_owner_counts[2] = 1;

    p_min[1] = 32768; e_min[1] = 256; o_min[1] = 256;
    p_min[2] = 16384; e_min[2] = 128; o_min[2] = 128;

    CHECK(vkd3d_wg_v1_compute_requirements(&fp, p_min, e_min, o_min, 256, &req), "3-level req failed");
    CHECK(req.valid && req.max_backing_size > req.min_backing_size, "scaling range expected");

    /* Reject unaligned (<8 B) StartAddress and < MinSizeInBytes. */
    CHECK(!vkd3d_wg_v1_compute_layout(&req, 0x100004ull, req.min_backing_size, &lay_min),
            "4-byte StartAddress must fail");
    CHECK(!vkd3d_wg_v1_compute_layout(&req, 0x100008ull, req.min_backing_size - 64, &lay_min),
            "< MinSizeInBytes must fail");

    for (i = 0; i < ARRAY_SIZE(start_addrs); i++)
    {
        uint64_t sa = start_addrs[i];
        CHECK(vkd3d_wg_v1_compute_layout(&req, sa, req.min_backing_size, &lay_min),
                "layout failed at StartAddress %#"PRIx64, sa);
        CHECK((lay_min.base_va & 63ull) == 0, "base_va not 64-byte aligned");
        CHECK((lay_min.trailer_va & 31ull) == 0, "trailer_va not 32-byte aligned");
        CHECK(lay_min.base_va >= sa && lay_min.align_pad <= VKD3D_WG_V1_START_ALIGN_PAD,
                "align_pad out of range");
        CHECK(lay_min.packed_entries.offset == lay_min.fixed.size,
                "packed_entries does not immediately follow output_guard");
        CHECK(lay_min.sink[1].offset == lay_min.payload[1].offset + lay_min.payload[1].size,
                "sink[1] not contiguous with payload[1]");
        CHECK(lay_min.sink[2].offset == lay_min.payload[2].offset + lay_min.payload[2].size,
                "sink[2] not contiguous with payload[2]");
        CHECK(lay_min.align_pad + lay_min.staging.offset + lay_min.staging.size <= req.min_backing_size,
                "layout overflows BackingMemory.SizeInBytes");
    }

    /* Proportional scaling: mid and max sizes grow pools monotonically. */
    CHECK(vkd3d_wg_v1_compute_layout(&req, 0x100008ull, req.min_backing_size, &lay_min), "min layout failed");
    CHECK(vkd3d_wg_v1_compute_layout(&req, 0x100008ull, req.min_backing_size + 16ull * 1024 * 1024, &lay_mid),
            "mid layout failed");
    CHECK(vkd3d_wg_v1_compute_layout(&req, 0x100008ull, req.max_backing_size + 1024ull * 1024, &lay_max),
            "max layout failed");
    CHECK(lay_mid.payload[1].size > lay_min.payload[1].size, "mid payload[1] did not scale");
    CHECK(lay_max.payload[1].size > lay_mid.payload[1].size, "max payload[1] did not scale");
    CHECK(lay_max.staging.size > lay_min.staging.size, "staging did not scale");
    CHECK(lay_max.align_pad + lay_max.staging.offset + lay_max.staging.size <= req.max_backing_size,
            "max layout exceeded max_backing_size");
}

static void test_overflow_rejection(void)
{
    struct vkd3d_wg_v1_output_desc bad[2];
    uint64_t w_total[VKD3D_WG_V1_COMP_COUNT];
    struct vkd3d_wg_v1_fixed_params fp;
    struct vkd3d_wg_v1_requirements req;
    uint64_t p_min[VKD3D_WG_V1_MAX_LEVELS] = { 0 };
    uint64_t e_min[VKD3D_WG_V1_MAX_LEVELS] = { 0 };
    uint64_t o_min[VKD3D_WG_V1_MAX_LEVELS] = { 0 };

    /* Stride > UINT32_MAX - 15 rejected in align16. */
    memset(bad, 0, sizeof(bad));
    bad[0].max_records = 1;
    bad[0].max_target_stride = UINT32_MAX;
    bad[0].shared_owner = UINT32_MAX;
    bad[0].target_level = 1;
    bad[0].has_live_target = true;
    CHECK(!vkd3d_wg_v1_compute_slot_w(bad, 1, w_total, NULL), "stride overflow must fail");

    /* Payload + 64 KiB sink > UINT32_MAX rejected in requirements. */
    memset(&fp, 0, sizeof(fp));
    fp.num_levels = 2;
    fp.num_pipelines = 2;
    fp.total_occurrences = 2;
    fp.total_owners = 2;
    fp.level_owner_counts[0] = 1;
    fp.level_owner_counts[1] = 1;
    p_min[1] = (uint64_t)UINT32_MAX;
    e_min[1] = 1;
    o_min[1] = 1;
    CHECK(!vkd3d_wg_v1_compute_requirements(&fp, p_min, e_min, o_min, 0, &req),
            "32-bit payload+sink overflow must fail");
}

static void test_64bit_broadcast_slice_and_empty_carry(void)
{
    /* 1. 64-bit broadcasting slice math with group_start >= (1ull << 32):
     * grid = (65535, 65535, 2) -> total = 8,589,672,450 > UINT32_MAX. */
    const uint32_t gx = 65535u, gy = 65535u, gz = 2u;
    const uint64_t xy = (uint64_t)gx * (uint64_t)gy;
    const uint64_t total = xy * (uint64_t)gz;
    const uint64_t max_units = 100000ull;
    const uint64_t starts[] = {
        0ull,
        0xfffffff0ull,
        0xffffffffull,
        0x100000000ull,
        xy - 1ull,
        xy,
        xy + 1ull,
        total - 5ull,
        total - 1ull,
        total,
    };
    size_t i;

    CHECK(total == 8589672450ull && total > (uint64_t)UINT32_MAX,
            "expected > 2^32 broadcast grid total");

    /* Empty grid (0, 65535, 2) must yield total == 0 with no div/mod. */
    CHECK((uint64_t)0u * (uint64_t)gy * (uint64_t)gz == 0ull, "empty grid total != 0");

    for (i = 0; i < ARRAY_SIZE(starts); i++)
    {
        uint64_t group_start = starts[i];
        uint64_t rem = (group_start < total) ? (total - group_start) : 0ull;
        uint64_t lim = rem < max_units ? rem : max_units;
        uint32_t dispatch_x = (uint32_t)(lim < 65535ull ? lim : 65535ull);
        uint32_t sample_offsets[4];
        size_t s, sample_count = 0;

        if (group_start == total)
        {
            CHECK(rem == 0ull && lim == 0ull && dispatch_x == 0u,
                    "completed cursor must emit 0 groups");
            continue;
        }

        CHECK(rem > 0ull && dispatch_x >= 1u && dispatch_x <= 65535u,
                "invalid slice dispatch_x=%u at group_start=%#"PRIx64, dispatch_x, group_start);
        CHECK((uint64_t)dispatch_x <= rem, "slice overruns total grid");

        sample_offsets[sample_count++] = 0u;
        if (dispatch_x > 1u)
            sample_offsets[sample_count++] = dispatch_x - 1u;
        if (group_start < (1ull << 32) && group_start + dispatch_x > (1ull << 32))
            sample_offsets[sample_count++] = (uint32_t)((1ull << 32) - group_start);
        if (dispatch_x > 2u)
            sample_offsets[sample_count++] = dispatch_x / 2u;

        for (s = 0; s < sample_count; s++)
        {
            uint64_t linear = group_start + (uint64_t)sample_offsets[s];
            uint32_t wg_x = (uint32_t)(linear % (uint64_t)gx);
            uint64_t tmp = linear / (uint64_t)gx;
            uint32_t wg_y = (uint32_t)(tmp % (uint64_t)gy);
            uint32_t wg_z = (uint32_t)(tmp / (uint64_t)gy);
            uint64_t rebuilt = (uint64_t)wg_z * xy + (uint64_t)wg_y * (uint64_t)gx + (uint64_t)wg_x;

            CHECK(wg_x < gx && wg_y < gy && wg_z < gz,
                    "decoded wg (%u,%u,%u) out of bounds at linear=%#"PRIx64, wg_x, wg_y, wg_z, linear);
            CHECK(rebuilt == linear,
                    "64-bit broadcast decode mismatch: rebuilt %#"PRIx64" != linear %#"PRIx64,
                    rebuilt, linear);
        }
    }

    /* 2. 64-bit empty_count lo/hi atomic carry math across 0xFFFFFFFFu -> 0x100000000ull
     * and drain arithmetic (empty_count - record_cursor) above 2^32. */
    {
        struct
        {
            uint32_t old_lo;
            uint32_t old_hi;
            uint32_t add_count;
            uint32_t exp_lo;
            uint32_t exp_hi;
        } carry_cases[] = {
            { 0xfffffff0u, 0u, 0x00000020u, 0x00000010u, 1u },
            { 0xffffffffu, 0u, 0x00000001u, 0x00000000u, 1u },
            { 0xfffffff0u, 0u, 0xfffffff0u, 0xffffffe0u, 1u },
            { 0x80000000u, 3u, 0x80000000u, 0x00000000u, 4u },
            { 0x00000010u, 1u, 0x00000020u, 0x00000030u, 1u },
        };

        for (i = 0; i < ARRAY_SIZE(carry_cases); i++)
        {
            uint32_t lo = carry_cases[i].old_lo;
            uint32_t hi = carry_cases[i].old_hi;
            uint32_t new_lo = lo + carry_cases[i].add_count;
            uint32_t carry = (new_lo < lo) ? 1u : 0u;
            uint32_t new_hi = hi + carry;
            uint64_t combined = (uint64_t)new_lo | ((uint64_t)new_hi << 32);
            uint64_t expected = ((uint64_t)lo | ((uint64_t)hi << 32)) + (uint64_t)carry_cases[i].add_count;

            CHECK(new_lo == carry_cases[i].exp_lo && new_hi == carry_cases[i].exp_hi,
                    "empty carry case %zu: got (%#x,%#x), expected (%#x,%#x)",
                    i, new_lo, new_hi, carry_cases[i].exp_lo, carry_cases[i].exp_hi);
            CHECK(combined == expected,
                    "empty carry case %zu: combined %#"PRIx64" != %#"PRIx64, i, combined, expected);
        }

        /* Simulate multi-round finalize accumulation + empty_count - record_cursor drain above 2^32. */
        {
            uint64_t empty_count = 0xfffffff0ull;
            uint64_t record_cursor = 0xffffff00ull;
            uint64_t drained = 0ull;
            const uint32_t batches[] = { 0x20u, 0x10000u, 0xffffffffu, 0x55u };
            uint32_t st_lo = 0u, st_hi = 0u;

            for (i = 0; i < ARRAY_SIZE(batches); i++)
            {
                uint32_t prev_lo = st_lo;
                st_lo = prev_lo + batches[i];
                if (st_lo < prev_lo)
                    st_hi += 1u;
            }
            empty_count += (uint64_t)st_lo | ((uint64_t)st_hi << 32);

            CHECK(st_hi == 1u && st_lo == 0x10074u,
                    "staging carry mismatch: got (%#x,%#x)", st_lo, st_hi);
            CHECK(empty_count == 0x200010064ull,
                    "accumulated 64-bit empty_count %#"PRIx64" != 0x200010064", empty_count);

            while (record_cursor < empty_count)
            {
                uint64_t rem = empty_count - record_cursor;
                uint64_t step = rem > 0x40000000ull ? 0x40000000ull : (rem > 65535ull ? 65535ull : rem);
                record_cursor += step;
                drained += step;
            }
            CHECK(record_cursor == empty_count, "empty drain stopped early");
            CHECK(drained == empty_count - 0xffffff00ull,
                    "drained %"PRIu64" != expected %"PRIu64, drained, empty_count - 0xffffff00ull);
        }
    }
}

static void test_tier10_capability_gate(void)
{
    /* Strict Tier 1.0 gate: native AMDX_shader_enqueue OR BOTH AMDGPU_conditional_loop and
     * EXT_conditional_rendering. Missing either PM4 loop or conditional rendering must report
     * D3D12_WORK_GRAPHS_TIER_NOT_SUPPORTED (no silent bounded fallback). */
    CHECK(!vkd3d_wg_v1_supports_scheduler_caps(false, false, false), "0,0,0 must be unsupported");
    CHECK(!vkd3d_wg_v1_supports_scheduler_caps(false, false, true),  "cond_render without PM4 loop must be unsupported");
    CHECK(!vkd3d_wg_v1_supports_scheduler_caps(false, true,  false), "PM4 loop without cond_render must be unsupported");
    CHECK( vkd3d_wg_v1_supports_scheduler_caps(false, true,  true),  "PM4 loop + cond_render must be supported");
    CHECK( vkd3d_wg_v1_supports_scheduler_caps(true,  false, false), "native AMDX_shader_enqueue must be supported");
    CHECK( vkd3d_wg_v1_supports_scheduler_caps(true,  false, true),  "native AMDX + cond_render must be supported");
    CHECK( vkd3d_wg_v1_supports_scheduler_caps(true,  true,  false), "native AMDX + PM4 must be supported");
    CHECK( vkd3d_wg_v1_supports_scheduler_caps(true,  true,  true),  "all caps must be supported");
}

static void test_no_progress_safety_guard(void)
{
    struct vkd3d_wg_v1_sched_header hdr;
    struct vkd3d_wg_v1_abort_status abort_st;
    uint32_t guard_flags = 0;
    uint32_t r;
    bool cont;

    /* 1. Valid advancing graph across 12,000 rounds (including recursion, empty nodes, and
     * shallower-node drain): progress_seq advances every round -> zero false aborts. */
    memset(&hdr, 0, sizeof(hdr));
    memset(&abort_st, 0, sizeof(abort_st));
    hdr.progress_seq = 1ull;
    hdr.prev_progress_seq = 1ull;
    for (r = 0; r < 12000u; r++)
    {
        hdr.selected_level = r % 32u;
        hdr.progress_seq += (r % 3u) + 1ull;
        cont = vkd3d_wg_v1_step_no_progress_guard(&hdr, &guard_flags, &abort_st, true, 1u << (r % 32u));
        CHECK(cont, "valid round %u unexpectedly exited", r);
        CHECK(hdr.no_progress_streak == 0u, "valid round %u streak %u != 0", r, hdr.no_progress_streak);
        CHECK(hdr.no_progress_abort == 0u, "valid round %u aborted", r);
        CHECK(abort_st.abort_flag == 0u, "valid round %u set host abort_flag", r);
    }
    cont = vkd3d_wg_v1_step_no_progress_guard(&hdr, &guard_flags, &abort_st, false, 0u);
    CHECK(!cont && hdr.pending == 0u && hdr.no_progress_abort == 0u && abort_st.abort_flag == 0u,
            "clean exit after valid rounds failed");

    /* 2. Negative stall test: pending == true with zero progress_seq advance across 2 consecutive
     * rounds must latch no_progress_abort, set output_guard flag, populate host-visible
     * abort_status (for DXGI_ERROR_DEVICE_HUNG), and exit cleanly (return false -> exit_va). */
    memset(&hdr, 0, sizeof(hdr));
    memset(&abort_st, 0, sizeof(abort_st));
    guard_flags = 0u;
    hdr.selected_level = 3u;
    hdr.progress_seq = 42ull;
    hdr.prev_progress_seq = 42ull;

    /* Round 1 with zero progress: streak becomes 1, still allows one retry round. */
    cont = vkd3d_wg_v1_step_no_progress_guard(&hdr, &guard_flags, &abort_st, true, 0x09u);
    CHECK(cont, "first zero-progress round should still retry once");
    CHECK(hdr.no_progress_streak == 1u, "streak after round 1 %u != 1", hdr.no_progress_streak);
    CHECK(hdr.no_progress_abort == 0u && abort_st.abort_flag == 0u, "round 1 aborted prematurely");

    /* Round 2 with zero progress: streak reaches 2 -> trips abort and exits to exit_va. */
    cont = vkd3d_wg_v1_step_no_progress_guard(&hdr, &guard_flags, &abort_st, true, 0x09u);
    CHECK(!cont, "second consecutive zero-progress round must exit loop");
    CHECK(hdr.pending == 0u, "aborted round must clear pending");
    CHECK(hdr.no_progress_streak == VKD3D_WG_V1_NO_PROGRESS_LIMIT,
            "streak after abort %u != %u", hdr.no_progress_streak, VKD3D_WG_V1_NO_PROGRESS_LIMIT);
    CHECK(hdr.no_progress_abort == 1u, "no_progress_abort not latched");
    CHECK((hdr.flags & VKD3D_WG_V1_SCHED_FLAG_NO_PROGRESS_ABORT) != 0u, "sched flag missing");
    CHECK((guard_flags & VKD3D_WG_OUTPUT_GUARD_FLAG_NO_PROGRESS_ABORT) != 0u, "guard flag missing");
    CHECK(abort_st.abort_flag == 1u, "host-visible abort_flag not set");
    CHECK(abort_st.abort_round == 2u, "abort_round %u != 2", abort_st.abort_round);
    CHECK(abort_st.active_level == 3u, "active_level %u != 3", abort_st.active_level);
    CHECK(abort_st.pending_mask == 0x09u, "pending_mask %#x != 0x09", abort_st.pending_mask);
}

static void test_worst_case_quantitative_model(void)
{
    struct vkd3d_wg_v1_fixed_params fp;
    struct vkd3d_wg_v1_requirements req;
    struct vkd3d_wg_v1_backing_layout lay_min, lay_max;
    uint64_t p_min[VKD3D_WG_V1_MAX_LEVELS];
    uint64_t e_min[VKD3D_WG_V1_MAX_LEVELS];
    uint64_t o_min[VKD3D_WG_V1_MAX_LEVELS];
    uint32_t t;

    /* (a) 2-level empty [MaxRecords(1<<30)] graph. */
    memset(&fp, 0, sizeof(fp));
    memset(p_min, 0, sizeof(p_min));
    memset(e_min, 0, sizeof(e_min));
    memset(o_min, 0, sizeof(o_min));
    fp.num_levels = 2;
    fp.num_pipelines = 2;
    fp.total_occurrences = 2;
    fp.total_owners = 2;
    fp.level_owner_counts[0] = 1;
    fp.level_owner_counts[1] = 1;
    fp.level_empty_counts[1] = 1;
    CHECK(vkd3d_wg_v1_compute_requirements(&fp, p_min, e_min, o_min, 0, &req), "model (a) failed");
    CHECK(req.min_backing_size < 1024ull * 1024ull, "model (a) MinSize >= 1 MiB");
    printf("MODEL(a) 2-lvl empty: Min=%"PRIu64" Max=%"PRIu64" Fixed=%"PRIu64"\n",
            req.min_backing_size, req.max_backing_size, req.fixed.fixed_size);

    /* (b) WG-01 4097 x 256 x 128 B overflow graph (single 2-level non-empty producer->consumer). */
    memset(&fp, 0, sizeof(fp));
    memset(p_min, 0, sizeof(p_min));
    memset(e_min, 0, sizeof(e_min));
    memset(o_min, 0, sizeof(o_min));
    fp.num_levels = 2;
    fp.num_pipelines = 2;
    fp.total_occurrences = 2;
    fp.total_owners = 2;
    fp.level_owner_counts[0] = 1;
    fp.level_owner_counts[1] = 1;
    p_min[1] = 256ull * 128ull; /* 32 KiB per producer unit */
    e_min[1] = 256ull;
    o_min[1] = 256ull;
    CHECK(vkd3d_wg_v1_compute_requirements(&fp, p_min, e_min, o_min, 128ull, &req), "model (b) failed");
    CHECK(vkd3d_wg_v1_compute_layout(&req, 0x100000ull, req.min_backing_size, &lay_min), "model (b) lay_min");
    CHECK(vkd3d_wg_v1_compute_layout(&req, 0x100000ull, req.max_backing_size, &lay_max), "model (b) lay_max");
    printf("MODEL(b) WG-01: Min=%"PRIu64" Max=%"PRIu64" P1_min=%"PRIu64" P1_max=%"PRIu64" E_min=%"PRIu64" E_max=%"PRIu64" O1_min=%"PRIu64" O1_max=%"PRIu64"\n",
            req.min_backing_size, req.max_backing_size,
            lay_min.payload[1].size, lay_max.payload[1].size,
            lay_min.packed_entries.size / 8ull, lay_max.packed_entries.size / 8ull,
            lay_min.unrolled_offsets[1].size / 4ull, lay_max.unrolled_offsets[1].size / 4ull);

    /* (c) Worst-case recursive graph: D = 32 (MaxRecursionDepth = 31), 32 KiB non-empty per unit
     * (256 records x 128 B) across all 31 interior levels + 64 KiB sinks + packed + offsets + staging. */
    memset(&fp, 0, sizeof(fp));
    memset(p_min, 0, sizeof(p_min));
    memset(e_min, 0, sizeof(e_min));
    memset(o_min, 0, sizeof(o_min));
    fp.num_levels = VKD3D_WG_V1_MAX_LEVELS;
    fp.num_pipelines = VKD3D_WG_V1_MAX_LEVELS;
    fp.total_occurrences = VKD3D_WG_V1_MAX_LEVELS;
    fp.total_owners = VKD3D_WG_V1_MAX_LEVELS;
    fp.level_owner_counts[0] = 1;
    for (t = 1; t < VKD3D_WG_V1_MAX_LEVELS; t++)
    {
        fp.level_owner_counts[t] = 1;
        p_min[t] = 32768ull; /* 256 x 128 B = 32 KiB DX12 max per-group output */
        e_min[t] = 256ull;
        o_min[t] = 256ull;
    }
    CHECK(vkd3d_wg_v1_compute_requirements(&fp, p_min, e_min, o_min, 128ull, &req), "model (c) failed");
    CHECK(req.min_backing_size <= 8ull * 1024ull * 1024ull,
            "model (c) D=32 worst-case MinSize %"PRIu64" unexpectedly large", req.min_backing_size);
    CHECK(vkd3d_wg_v1_compute_layout(&req, 0x100000ull, req.min_backing_size, &lay_min), "model (c) lay_min");
    printf("MODEL(c) D=32 max-rec: Min=%"PRIu64" Max=%"PRIu64" Fixed=%"PRIu64" Packed=%"PRIu64" Staging=%"PRIu64" P1=%"PRIu64" O1=%"PRIu64"\n",
            req.min_backing_size, req.max_backing_size, req.fixed.fixed_size,
            lay_min.packed_entries.size, lay_min.staging.size,
            lay_min.payload[1].size, lay_min.unrolled_offsets[1].size);
}

int main(void)
{
    test_abi_constants();
    test_empty_records_zero_demand_and_min_size();
    test_shared_mixed_and_skip_level_edges();
    test_8byte_start_address_and_scaling();
    test_overflow_rejection();
    test_64bit_broadcast_slice_and_empty_carry();
    test_tier10_capability_gate();
    test_no_progress_safety_guard();
    test_worst_case_quantitative_model();

    if (g_failures)
    {
        fprintf(stderr, "workgraph_v1_layout_test: %d failures\n", g_failures);
        return 1;
    }
    printf("workgraph_v1_layout_test: ALL PASS\n");
    return 0;
}
