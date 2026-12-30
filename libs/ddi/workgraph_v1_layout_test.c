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
#include "../vkd3d/shaders/cs_workgraph_v1_dispatch_limit.h"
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

bool vkd3d_debug_control_is_test_suite(void) { return false; }
bool vkd3d_debug_control_explode_on_vvl_error(void) { return false; }
bool vkd3d_debug_control_has_out_of_spec_test_behavior(VKD3D_DEBUG_CONTROL_OUT_OF_SPEC_BEHAVIOR behavior)
{
    (void)behavior;
    return false;
}
VKD3D_DEBUG_CONTROL_BEHAVIOR_FLAGS vkd3d_debug_control_get_behavior_flags(void) { return 0; }
bool vkd3d_debug_control_mute_message_id(const char *vuid)
{
    (void)vuid;
    return false;
}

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

static void test_indirect_dispatch_batch_bound(void)
{
    static const uint64_t group_counts[] = {
        0ull, 1ull, 0xfffffeull, 0xffffffull, 0x1000000ull,
        0x7fffffffull, 0x80000000ull, 0xffffffffull,
    };
    static const uint32_t records_per_group[] = { 1u, 32u, 256u, UINT32_MAX };
    const uint64_t total = 0x100000000ull;
    size_t i, j;

    CHECK(V1_WG_DIVIDER == 32768u, "indirect split divider changed");
    CHECK(v1_div_round_up_u64(0ull, 2ull) == 0ull,
            "u64 ceil-div failed for zero records");
    CHECK(v1_div_round_up_u64(UINT64_MAX - 1ull, 2ull) == 0x7fffffffffffffffull,
            "u64 ceil-div failed immediately below the overflow boundary");
    CHECK(v1_div_round_up_u64(UINT64_MAX, 2ull) == 0x8000000000000000ull,
            "u64 ceil-div wrapped at UINT64_MAX/cf=2");
    CHECK(v1_limit_indirect_groups(v1_div_round_up_u64(UINT64_MAX, 2ull)) == 0xffffffull,
            "coalescing failed to admit a bounded batch at UINT64_MAX/cf=2");
    for (i = 0; i < ARRAY_SIZE(group_counts); i++)
    {
        uint64_t bounded = v1_limit_indirect_groups(group_counts[i]);
        uint64_t y = v1_indirect_primary_y(bounded);
        uint64_t secondary_x = v1_indirect_secondary_x(bounded);

        CHECK(bounded <= VKD3D_WORKGRAPH_MAX_WGX_NO_PRIMARY_EXECUTION_THRESHOLD,
                "unsplit indirect X=%"PRIu64" exceeds portable threshold", bounded);
        CHECK(y <= 65535ull && secondary_x < V1_WG_DIVIDER,
                "split indirect groups=%"PRIu64" produce Y=%"PRIu64", secondary X=%"PRIu64,
                bounded, y, secondary_x);
        CHECK(y * V1_WG_DIVIDER + secondary_x == bounded,
                "split indirect commands do not conserve groups=%"PRIu64, bounded);
        CHECK(bounded == (group_counts[i] < 0xffffffull ? group_counts[i] : 0xffffffull),
                "unexpected admitted group count for requested=%"PRIu64": got %"PRIu64,
                group_counts[i], bounded);
    }

    /* Each launch type limits its group count before advancing the record cursor.
     * Exercise both the L0-sized UINT32 batch and a 64-bit inner empty pool. */
    for (j = 0; j < ARRAY_SIZE(records_per_group); j++)
    {
        uint64_t cursor = 0ull;
        uint64_t rounds = 0ull;
        uint64_t cf = records_per_group[j];
        uint64_t l0_fast_groups = (V1_MAX_INDIRECT_GROUPS + cf - 1ull) / cf;

        CHECK(l0_fast_groups <= V1_MAX_INDIRECT_GROUPS,
                "L0 fast reader cf=%"PRIu64" groups=%"PRIu64" exceed the batch cap",
                cf, l0_fast_groups);

        while (cursor < total)
        {
            uint64_t remaining = total - cursor;
            uint64_t admitted = v1_limit_indirect_records(remaining, cf);
            uint64_t groups;

            if (admitted > UINT32_MAX)
                admitted = UINT32_MAX;
            groups = admitted / cf + !!(admitted % cf);
            CHECK(admitted != 0ull && groups <= V1_MAX_INDIRECT_GROUPS,
                    "cf=%"PRIu64" admitted=%"PRIu64" groups=%"PRIu64,
                    cf, admitted, groups);
            CHECK(groups == v1_limit_indirect_groups(groups),
                    "cf=%"PRIu64" group count not bounded", cf);
            cursor += admitted;
            rounds++;
            if (rounds > 4096ull)
            {
                CHECK(false, "cf=%"PRIu64" did not make bounded progress", cf);
                break;
            }
        }
        CHECK(cursor == total && rounds > 1ull,
                "cf=%"PRIu64" lost records: cursor=%"PRIu64" rounds=%"PRIu64,
                cf, cursor, rounds);
    }

    /* Fixed broadcasting can resume with a 64-bit record cursor past 2^31. */
    {
        uint64_t cursor = 0x80000000ull - 3ull;
        uint64_t end = total + 7ull;
        uint64_t rounds = 0ull;

        while (cursor < end)
        {
            uint64_t admitted = v1_limit_indirect_groups(end - cursor);
            CHECK(admitted > 0ull && admitted <= 0xffffffull,
                    "fixed broadcast admitted %"PRIu64" records", admitted);
            cursor += admitted;
            if (++rounds > 4096ull)
                break;
        }
        CHECK(cursor == end, "fixed broadcast record cursor lost work at %"PRIu64, cursor);
    }
}

static void test_tier10_capability_gate(void)
{
    struct d3d12_device *dev;
    D3D12_STATE_OBJECT_DESC so_desc;
    struct d3d12_wg_state_object *so = NULL;
    union vkd3d_config_flags saved_config = vkd3d_config_flags;
    HRESULT hr;

    /* 1. Pure cap helper truth table across all 8 combinations. */
    CHECK(!vkd3d_wg_v1_supports_scheduler_caps(false, false, false), "0,0,0 must be unsupported");
    CHECK(!vkd3d_wg_v1_supports_scheduler_caps(false, false, true),  "cond_render without PM4 loop must be unsupported");
    CHECK(!vkd3d_wg_v1_supports_scheduler_caps(false, true,  false), "PM4 loop without cond_render must be unsupported");
    CHECK( vkd3d_wg_v1_supports_scheduler_caps(false, true,  true),  "PM4 loop + cond_render must be supported");
    CHECK( vkd3d_wg_v1_supports_scheduler_caps(true,  false, false), "native AMDX_shader_enqueue must be supported");
    CHECK( vkd3d_wg_v1_supports_scheduler_caps(true,  false, true),  "native AMDX + cond_render must be supported");
    CHECK( vkd3d_wg_v1_supports_scheduler_caps(true,  true,  false), "native AMDX + PM4 must be supported");
    CHECK( vkd3d_wg_v1_supports_scheduler_caps(true,  true,  true),  "all caps must be supported");

    /* 2. Runtime d3d12_device_supports_workgraphs() + d3d12_wg_state_object_create() refusal. */
    dev = calloc(1, sizeof(*dev));
    CHECK(dev != NULL, "alloc synthetic d3d12_device failed");
    if (!dev)
        return;

    vkd3d_config_flag_global_add(VKD3D_CONFIG_FLAG(WORKGRAPHS));
    dev->caps_only = true;
    dev->bindless_state.flags = VKD3D_BINDLESS_HEAP;
    dev->device_info.shader_maximal_reconvergence_features.shaderMaximalReconvergence = VK_TRUE;
    dev->device_info.vulkan_1_2_features.vulkanMemoryModel = VK_TRUE;
    dev->device_info.vulkan_1_3_features.subgroupSizeControl = VK_TRUE;
    dev->device_info.vulkan_1_3_properties.requiredSubgroupSizeStages = VK_SHADER_STAGE_COMPUTE_BIT;
    dev->device_info.vulkan_1_3_properties.minSubgroupSize = 32;

    memset(&so_desc, 0, sizeof(so_desc));
    so_desc.Type = D3D12_STATE_OBJECT_TYPE_EXECUTABLE;

    /* Missing both PM4 loop and conditional rendering -> unsupported & CreateStateObject refused. */
    dev->vk_info.AMDGPU_conditional_loop = false;
    dev->vk_info.EXT_conditional_rendering = false;
    dev->device_info.conditional_rendering_features.conditionalRendering = VK_FALSE;
    CHECK(!d3d12_device_supports_workgraphs(dev), "missing both must report unsupported");
    hr = d3d12_wg_state_object_create(dev, &so_desc, &so);
    CHECK(hr == DXGI_ERROR_UNSUPPORTED && so == NULL,
            "missing both CreateStateObject hr=%#x != DXGI_ERROR_UNSUPPORTED", (unsigned)hr);

    /* Has EXT_conditional_rendering but missing AMDGPU_conditional_loop -> refused. */
    dev->vk_info.AMDGPU_conditional_loop = false;
    dev->vk_info.EXT_conditional_rendering = true;
    dev->device_info.conditional_rendering_features.conditionalRendering = VK_TRUE;
    CHECK(!d3d12_device_supports_workgraphs(dev), "missing AMDGPU_conditional_loop must report unsupported");
    hr = d3d12_wg_state_object_create(dev, &so_desc, &so);
    CHECK(hr == DXGI_ERROR_UNSUPPORTED && so == NULL,
            "missing PM4 loop CreateStateObject hr=%#x != DXGI_ERROR_UNSUPPORTED", (unsigned)hr);

    /* Has AMDGPU_conditional_loop but missing EXT_conditional_rendering -> refused. */
    dev->vk_info.AMDGPU_conditional_loop = true;
    dev->vk_info.EXT_conditional_rendering = false;
    dev->device_info.conditional_rendering_features.conditionalRendering = VK_FALSE;
    CHECK(!d3d12_device_supports_workgraphs(dev), "missing EXT_conditional_rendering must report unsupported");
    hr = d3d12_wg_state_object_create(dev, &so_desc, &so);
    CHECK(hr == DXGI_ERROR_UNSUPPORTED && so == NULL,
            "missing cond_render CreateStateObject hr=%#x != DXGI_ERROR_UNSUPPORTED", (unsigned)hr);

    /* Both AMDGPU_conditional_loop + EXT_conditional_rendering present -> Tier 1.0 advertised. */
    dev->vk_info.AMDGPU_conditional_loop = true;
    dev->vk_info.EXT_conditional_rendering = true;
    dev->device_info.conditional_rendering_features.conditionalRendering = VK_TRUE;
    CHECK(d3d12_device_supports_workgraphs(dev), "PM4 loop + cond_render must report Tier 1.0 supported");

    vkd3d_config_flags = saved_config;
    free(dev);
}

static void test_no_progress_safety_guard(void)
{
    struct vkd3d_wg_v1_sched_header hdr;
    struct vkd3d_wg_v1_abort_status abort_st;
    struct d3d12_device *dev;
    uint32_t guard_flags = 0;
    uint32_t r;
    bool cont;

    dev = calloc(1, sizeof(*dev));
    CHECK(dev != NULL, "alloc synthetic d3d12_device failed");
    if (!dev)
        return;

    /* 1. Full-buffer / MinSize progress test across recursive + shallower-node + empty drain
     * (12,000 rounds): progress_seq advances every round -> 0 no-progress rounds, S_OK. */
    memset(&hdr, 0, sizeof(hdr));
    memset(&abort_st, 0, sizeof(abort_st));
    dev->removed_reason = S_OK;
    dev->wg_abort_status_ptr = &abort_st;
    hdr.progress_seq = 1ull;
    hdr.prev_progress_seq = 1ull;
    for (r = 0; r < 12000u; r++)
    {
        /* Simulate deepest-first recursion (level 31->1) alternating with shallower drain (level 0). */
        uint32_t lvl = (r % 5u == 0u) ? 0u : (31u - (r % 31u));
        uint64_t consumed = (r % 3u == 0u) ? 1ull : 256ull; /* empty or full MinSize chunk */
        hdr.selected_level = lvl;
        hdr.progress_seq += consumed;
        cont = vkd3d_wg_v1_step_no_progress_guard(&hdr, &guard_flags, &abort_st, true, 1u << lvl);
        CHECK(cont, "valid round %u unexpectedly exited", r);
        CHECK(hdr.no_progress_streak == 0u, "valid round %u streak %u != 0", r, hdr.no_progress_streak);
        CHECK(hdr.no_progress_abort == 0u, "valid round %u aborted", r);
        CHECK(abort_st.abort_flag == 0u, "valid round %u set host abort_flag", r);
    }
    cont = vkd3d_wg_v1_step_no_progress_guard(&hdr, &guard_flags, &abort_st, false, 0u);
    CHECK(!cont && hdr.pending == 0u && hdr.no_progress_abort == 0u && abort_st.abort_flag == 0u,
            "clean exit after valid rounds failed");
    CHECK(d3d12_device_removed_reason(dev) == S_OK, "valid rounds must leave device S_OK");

    /* 2. Negative zero-progress stall test: pending == true with zero progress_seq advance across
     * 2 consecutive rounds must: (a) exit loop cleanly (exit_va) with no_progress_abort == 1,
     * and (b) surface DXGI_ERROR_DEVICE_HUNG via d3d12_device_removed_reason() (NEVER silent S_OK). */
    memset(&hdr, 0, sizeof(hdr));
    memset(&abort_st, 0, sizeof(abort_st));
    dev->removed_reason = S_OK;
    dev->wg_abort_status_ptr = &abort_st;
    guard_flags = 0u;
    hdr.selected_level = 3u;
    hdr.progress_seq = 42ull;
    hdr.prev_progress_seq = 42ull;

    /* Round 1 with zero progress: streak becomes 1, allows 1 retry, device still S_OK. */
    cont = vkd3d_wg_v1_step_no_progress_guard(&hdr, &guard_flags, &abort_st, true, 0x09u);
    CHECK(cont, "first zero-progress round should still retry once");
    CHECK(hdr.no_progress_streak == 1u, "streak after round 1 %u != 1", hdr.no_progress_streak);
    CHECK(hdr.no_progress_abort == 0u && abort_st.abort_flag == 0u, "round 1 aborted prematurely");
    CHECK(d3d12_device_removed_reason(dev) == S_OK, "round 1 should not mark device hung yet");

    /* Round 2 with zero progress: streak reaches 2 -> exits to exit_va AND marks DEVICE_HUNG. */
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
    CHECK(d3d12_device_removed_reason(dev) == DXGI_ERROR_DEVICE_HUNG,
            "GetDeviceRemovedReason %#x != DXGI_ERROR_DEVICE_HUNG",
            (unsigned)d3d12_device_removed_reason(dev));

    free(dev);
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

struct sim_gpu_input
{
    uint32_t entry_point_index;
    uint32_t num_records;
    uint32_t payload_id;
    bool aligned;
};

struct sim_broadcast_rec
{
    uint32_t gx, gy, gz;
    uint32_t tag;
};

static uint64_t sim_broadcast_groups(struct sim_broadcast_rec r)
{
    if (!r.gx || !r.gy || !r.gz)
        return 0ull;
    return (uint64_t)r.gx * (uint64_t)r.gy * (uint64_t)r.gz;
}

static void test_bounded_sparse_tail_scans(void)
{
    const uint32_t max_scan = VKD3D_WG_V1_MAX_SCAN_PER_PASS;
    const uint32_t owner_count = 1u;
    struct vkd3d_wg_v1_sched_header hdr;
    struct vkd3d_wg_v1_entry_cursor ec;
    struct vkd3d_wg_v1_level_cursor lcur;
    struct vkd3d_wg_v1_abort_status abort_st;
    uint32_t guard_flags = 0u;
    uint32_t i;

    CHECK(max_scan == 4096u, "VKD3D_WG_V1_MAX_SCAN_PER_PASS %u != 4096", max_scan);

    /* (0) Pure all-empty tail (NO valid records at all): 4095 / 4096 / 4097 boundary + 13,000.
     * Mirrors cs_workgraph_v1_l0_admit.comp initial skip loop + prologue/PM4 loop_tail. */
    {
        static const struct { uint32_t count; uint32_t exp_rounds; } cases[] = {
            { 4095u,  0u },
            { 4096u,  0u },
            { 4097u,  1u },
            { 13000u, 3u },
        };
        size_t c;

        for (c = 0; c < ARRAY_SIZE(cases); c++)
        {
            const uint32_t num_inputs = cases[c].count;
            struct sim_gpu_input *inputs = calloc(num_inputs, sizeof(*inputs));
            bool in_prologue = true, cont = true;

            CHECK(inputs != NULL, "OOM alloc pure-empty inputs");
            if (!inputs)
                continue;

            for (i = 0u; i < num_inputs; i++)
            {
                inputs[i].entry_point_index = (i & 1u) ? 0u : owner_count + 5u;
                inputs[i].num_records = (i & 1u) ? 0u : 7u;
            }

            memset(&hdr, 0, sizeof(hdr));
            memset(&ec, 0, sizeof(ec));
            memset(&abort_st, 0, sizeof(abort_st));
            guard_flags = 0u;

            while (cont)
            {
                uint32_t idx = ec.next_input;
                uint64_t rec_off = ec.next_record;
                uint32_t skipped = 0u;
                uint64_t prev_seq = hdr.progress_seq;
                bool pending;

                while (idx < num_inputs && skipped < max_scan)
                {
                    if (inputs[idx].entry_point_index < owner_count &&
                            (uint64_t)inputs[idx].num_records > rec_off)
                        break;
                    idx += 1u;
                    rec_off = 0ull;
                    skipped += 1u;
                }
                CHECK(skipped <= max_scan, "pure-empty skipped %u > %u", skipped, max_scan);
                ec.next_input = idx;
                ec.next_record = rec_off;
                if (skipped != 0u)
                    hdr.progress_seq += (uint64_t)skipped;
                CHECK(hdr.progress_seq > prev_seq, "pure-empty pass made zero progress");

                pending = (ec.flags != 0u) || (ec.next_input < num_inputs);
                if (in_prologue)
                {
                    hdr.pending = pending ? 1u : 0u;
                    hdr.prev_progress_seq = hdr.progress_seq;
                    hdr.no_progress_streak = 0u;
                    hdr.no_progress_abort = 0u;
                    cont = pending;
                    in_prologue = false;
                }
                else
                {
                    cont = vkd3d_wg_v1_step_no_progress_guard(&hdr, &guard_flags, &abort_st,
                            pending, pending ? 1u : 0u);
                }
            }

            CHECK(hdr.rounds_executed == cases[c].exp_rounds,
                    "pure-empty count=%u rounds=%u != expected %u",
                    num_inputs, hdr.rounds_executed, cases[c].exp_rounds);
            CHECK(hdr.pending == 0u && hdr.no_progress_streak == 0u &&
                    hdr.no_progress_abort == 0u && abort_st.abort_flag == 0u,
                    "pure-empty count=%u dirty exit state", num_inputs);
            free(inputs);
        }
    }

    /* (1) L0 zero-payload coalescing (Loop 1): 4095 / 4096 / 4097 boundary + 13,000 with AND
     * without a trailing valid record. */
    {
        static const struct
        {
            uint32_t tail_zeros;
            bool trailing_valid;
            uint32_t exp_rounds;
            uint64_t exp_dispatched;
        } cases[] = {
            { 4095u,  true,  0u, 8ull },
            { 4096u,  true,  1u, 8ull },
            { 4097u,  true,  1u, 8ull },
            { 13000u, true,  3u, 8ull },
            { 13000u, false, 3u, 3ull },
        };
        size_t c;

        for (c = 0; c < ARRAY_SIZE(cases); c++)
        {
            const uint32_t num_inputs = 1u + cases[c].tail_zeros + (cases[c].trailing_valid ? 1u : 0u);
            struct sim_gpu_input *inputs = calloc(num_inputs, sizeof(*inputs));
            uint64_t total_dispatched = 0ull;
            bool in_prologue = true, cont = true;

            CHECK(inputs != NULL, "OOM alloc zero-payload inputs");
            if (!inputs)
                continue;

            inputs[0].entry_point_index = 0u;
            inputs[0].num_records = 3u;
            for (i = 1u; i <= cases[c].tail_zeros; i++)
            {
                inputs[i].entry_point_index = (i & 1u) ? 0u : owner_count + 5u;
                inputs[i].num_records = (i & 1u) ? 0u : 7u;
            }
            if (cases[c].trailing_valid)
            {
                inputs[num_inputs - 1u].entry_point_index = 0u;
                inputs[num_inputs - 1u].num_records = 5u;
            }

            memset(&hdr, 0, sizeof(hdr));
            memset(&ec, 0, sizeof(ec));
            memset(&abort_st, 0, sizeof(abort_st));
            guard_flags = 0u;

            while (cont)
            {
                uint32_t examined = 0u;
                uint64_t prev_seq = hdr.progress_seq;
                bool pending;

                if (ec.flags == 0u)
                {
                    uint32_t idx = ec.next_input;
                    uint64_t rec_off = ec.next_record;
                    uint32_t skipped = 0u;

                    while (idx < num_inputs && skipped < max_scan)
                    {
                        if (inputs[idx].entry_point_index < owner_count &&
                                (uint64_t)inputs[idx].num_records > rec_off)
                            break;
                        idx += 1u;
                        rec_off = 0ull;
                        skipped += 1u;
                    }
                    examined += skipped;
                    ec.next_input = idx;
                    ec.next_record = rec_off;
                    if (skipped != 0u)
                        hdr.progress_seq += (uint64_t)skipped;

                    if (idx < num_inputs && inputs[idx].entry_point_index < owner_count &&
                            (uint64_t)inputs[idx].num_records > rec_off)
                    {
                        uint32_t e = inputs[idx].entry_point_index;
                        uint64_t sum = (uint64_t)inputs[idx].num_records - rec_off;
                        uint32_t k = idx + 1u;
                        uint32_t scanned = 0u, skipped_empty = 0u;
                        uint64_t done_rec = 0ull;

                        while (k < num_inputs && sum < 0xffffffffull && scanned < max_scan)
                        {
                            scanned += 1u;
                            if (inputs[k].entry_point_index >= owner_count || inputs[k].num_records == 0u)
                            {
                                k += 1u;
                                skipped_empty += 1u;
                                continue;
                            }
                            if (inputs[k].entry_point_index != e)
                                break;
                            sum += inputs[k].num_records;
                            k += 1u;
                        }
                        examined += scanned;
                        if (skipped_empty != 0u)
                            hdr.progress_seq += (uint64_t)skipped_empty;

                        ec.active_entry = e;
                        ec.flags = 1u;
                        ec.batch_num_records = (uint32_t)sum;
                        ec.batch_done_input = k;
                        ec.batch_done_record = done_rec;
                    }
                }

                if (ec.flags != 0u)
                {
                    uint32_t idx = ec.batch_done_input;
                    uint64_t rec_off = ec.batch_done_record;
                    uint32_t skipped = 0u;

                    total_dispatched += ec.batch_num_records;
                    while (idx < num_inputs && skipped < 256u)
                    {
                        if (inputs[idx].entry_point_index < owner_count &&
                                (uint64_t)inputs[idx].num_records > rec_off)
                            break;
                        idx += 1u;
                        rec_off = 0ull;
                        skipped += 1u;
                    }
                    ec.next_input = idx;
                    ec.next_record = rec_off;
                    ec.flags = 0u;
                    hdr.progress_seq += (ec.batch_num_records ? (uint64_t)ec.batch_num_records : 1ull) +
                            (uint64_t)skipped;
                }

                CHECK(examined <= max_scan, "L0 zero-payload case %zu examined %u > %u",
                        c, examined, max_scan);
                CHECK(hdr.progress_seq > prev_seq, "L0 zero-payload case %zu made zero progress", c);

                pending = (ec.flags != 0u) || (ec.next_input < num_inputs);
                if (in_prologue)
                {
                    hdr.pending = pending ? 1u : 0u;
                    hdr.prev_progress_seq = hdr.progress_seq;
                    hdr.no_progress_streak = 0u;
                    hdr.no_progress_abort = 0u;
                    cont = pending;
                    in_prologue = false;
                }
                else
                {
                    cont = vkd3d_wg_v1_step_no_progress_guard(&hdr, &guard_flags, &abort_st,
                            pending, pending ? 1u : 0u);
                }
            }

            CHECK(total_dispatched == cases[c].exp_dispatched,
                    "L0 zero-payload case %zu dispatched %"PRIu64" != %"PRIu64,
                    c, total_dispatched, cases[c].exp_dispatched);
            CHECK(hdr.rounds_executed == cases[c].exp_rounds,
                    "L0 zero-payload case %zu (tail=%u, valid=%d) rounds=%u != expected %u",
                    c, cases[c].tail_zeros, (int)cases[c].trailing_valid,
                    hdr.rounds_executed, cases[c].exp_rounds);
            CHECK(hdr.pending == 0u && hdr.no_progress_streak == 0u &&
                    hdr.no_progress_abort == 0u && abort_st.abort_flag == 0u,
                    "L0 zero-payload case %zu dirty exit state", c);
            free(inputs);
        }
    }

    /* (2) L0 staging pack (Loop 2): 4093 / 4094 / 4095 / 4096 / 4097 boundary + 13,000 with AND
     * without a trailing valid input (pack_scanned tracked outside the 64-entry sub-batch loop). */
    {
        static const struct
        {
            uint32_t tail_zeros;
            bool trailing_valid;
            uint32_t exp_rounds;
            uint64_t exp_dispatched;
            uint64_t exp_sum;
        } cases[] = {
            { 4093u,  true,  0u, 3ull, 66ull },
            { 4094u,  true,  1u, 3ull, 66ull },
            { 4095u,  true,  1u, 3ull, 66ull },
            { 4096u,  true,  1u, 3ull, 66ull },
            { 4097u,  true,  1u, 3ull, 66ull },
            { 13000u, true,  3u, 3ull, 66ull },
            { 13000u, false, 3u, 2ull, 33ull },
        };
        size_t c;

        for (c = 0; c < ARRAY_SIZE(cases); c++)
        {
            const uint32_t num_inputs = 2u + cases[c].tail_zeros + (cases[c].trailing_valid ? 1u : 0u);
            struct sim_gpu_input *inputs = calloc(num_inputs, sizeof(*inputs));
            uint64_t total_dispatched = 0ull, payload_sum = 0ull;
            uint32_t staging_passes = 0u, staging_examined = 0u;
            bool in_prologue = true, cont = true;

            CHECK(inputs != NULL, "OOM alloc staging inputs");
            if (!inputs)
                continue;

            inputs[0].entry_point_index = 0u;
            inputs[0].num_records = 1u;
            inputs[0].payload_id = 11u;
            inputs[0].aligned = true;
            inputs[1].entry_point_index = 0u;
            inputs[1].num_records = 1u;
            inputs[1].payload_id = 22u;
            inputs[1].aligned = true;
            for (i = 2u; i < 2u + cases[c].tail_zeros; i++)
            {
                inputs[i].entry_point_index = (i & 1u) ? 0u : owner_count + 3u;
                inputs[i].num_records = (i & 1u) ? 0u : 4u;
                inputs[i].aligned = true;
            }
            if (cases[c].trailing_valid)
            {
                inputs[num_inputs - 1u].entry_point_index = 0u;
                inputs[num_inputs - 1u].num_records = 1u;
                inputs[num_inputs - 1u].payload_id = 33u;
                inputs[num_inputs - 1u].aligned = true;
            }

            memset(&hdr, 0, sizeof(hdr));
            memset(&ec, 0, sizeof(ec));
            memset(&abort_st, 0, sizeof(abort_st));
            guard_flags = 0u;

            while (cont)
            {
                uint32_t staged_sum = 0u;
                uint64_t prev_seq = hdr.progress_seq;
                bool pending;

                if (ec.flags == 0u)
                {
                    uint32_t idx = ec.next_input;
                    uint64_t rec_off = ec.next_record;
                    uint32_t skipped = 0u;

                    while (idx < num_inputs && skipped < max_scan)
                    {
                        if (inputs[idx].entry_point_index < owner_count &&
                                (uint64_t)inputs[idx].num_records > rec_off)
                            break;
                        idx += 1u;
                        rec_off = 0ull;
                        skipped += 1u;
                    }
                    ec.next_input = idx;
                    ec.next_record = rec_off;
                    if (skipped != 0u)
                        hdr.progress_seq += (uint64_t)skipped;

                    if (idx < num_inputs && inputs[idx].entry_point_index < owner_count &&
                            (uint64_t)inputs[idx].num_records > rec_off)
                    {
                        uint32_t e = inputs[idx].entry_point_index;
                        bool can_stage = inputs[idx].aligned && rec_off == 0ull && (idx + 1u < num_inputs) &&
                                inputs[idx + 1u].entry_point_index == e &&
                                inputs[idx + 1u].num_records != 0u &&
                                inputs[idx + 1u].aligned;

                        if (can_stage)
                        {
                            uint32_t pack_scan_idx = idx;
                            uint32_t pack_total_recs = 0u;
                            uint32_t pack_scanned = 0u;
                            uint32_t pack_skipped = 0u;
                            bool copy_done = false;

                            staging_passes++;
                            while (!copy_done)
                            {
                                uint32_t bcnt = 0u;
                                while (pack_scan_idx < num_inputs && bcnt < 64u &&
                                        pack_total_recs < 65536u && pack_scanned < max_scan)
                                {
                                    const struct sim_gpu_input *in = &inputs[pack_scan_idx];
                                    pack_scanned += 1u;
                                    if (in->entry_point_index >= owner_count || in->num_records == 0u)
                                    {
                                        pack_scan_idx += 1u;
                                        pack_skipped += 1u;
                                        continue;
                                    }
                                    if (in->entry_point_index != e || !in->aligned)
                                        break;
                                    staged_sum += in->payload_id;
                                    pack_total_recs += in->num_records;
                                    pack_scan_idx += 1u;
                                    bcnt += 1u;
                                }
                                if (bcnt == 0u)
                                {
                                    copy_done = true;
                                    CHECK(pack_total_recs >= 2u, "staging committed < 2 records (%u)",
                                            pack_total_recs);
                                    ec.active_entry = e;
                                    ec.flags = 1u;
                                    ec.batch_num_records = pack_total_recs;
                                    ec.batch_done_input = pack_scan_idx;
                                    ec.batch_done_record = 0ull;
                                    if (pack_skipped != 0u)
                                        hdr.progress_seq += (uint64_t)pack_skipped;
                                }
                            }
                            staging_examined = pack_scanned;
                            CHECK(pack_scanned <= max_scan, "staging examined %u > %u", pack_scanned, max_scan);
                        }
                        else
                        {
                            staged_sum = inputs[idx].payload_id;
                            ec.active_entry = e;
                            ec.flags = 1u;
                            ec.batch_num_records = inputs[idx].num_records;
                            ec.batch_done_input = idx + 1u;
                            ec.batch_done_record = 0ull;
                        }
                    }
                }

                if (ec.flags != 0u)
                {
                    uint32_t idx = ec.batch_done_input;
                    uint64_t rec_off = ec.batch_done_record;
                    uint32_t skipped = 0u;

                    total_dispatched += ec.batch_num_records;
                    payload_sum += staged_sum;
                    while (idx < num_inputs && skipped < 256u)
                    {
                        if (inputs[idx].entry_point_index < owner_count &&
                                (uint64_t)inputs[idx].num_records > rec_off)
                            break;
                        idx += 1u;
                        rec_off = 0ull;
                        skipped += 1u;
                    }
                    ec.next_input = idx;
                    ec.next_record = rec_off;
                    ec.flags = 0u;
                    hdr.progress_seq += (ec.batch_num_records ? (uint64_t)ec.batch_num_records : 1ull) +
                            (uint64_t)skipped;
                }

                CHECK(hdr.progress_seq > prev_seq, "L0 staging case %zu made zero progress", c);
                pending = (ec.flags != 0u) || (ec.next_input < num_inputs);
                if (in_prologue)
                {
                    hdr.pending = pending ? 1u : 0u;
                    hdr.prev_progress_seq = hdr.progress_seq;
                    hdr.no_progress_streak = 0u;
                    hdr.no_progress_abort = 0u;
                    cont = pending;
                    in_prologue = false;
                }
                else
                {
                    cont = vkd3d_wg_v1_step_no_progress_guard(&hdr, &guard_flags, &abort_st,
                            pending, pending ? 1u : 0u);
                }
            }

            CHECK(staging_passes == 1u && staging_examined == max_scan,
                    "L0 staging case %zu pass=%u examined=%u expected 1/%u",
                    c, staging_passes, staging_examined, max_scan);
            CHECK(total_dispatched == cases[c].exp_dispatched && payload_sum == cases[c].exp_sum,
                    "L0 staging case %zu got recs=%"PRIu64" sum=%"PRIu64", expected %"PRIu64"/%"PRIu64,
                    c, total_dispatched, payload_sum, cases[c].exp_dispatched, cases[c].exp_sum);
            CHECK(hdr.rounds_executed == cases[c].exp_rounds,
                    "L0 staging case %zu (tail=%u, valid=%d) rounds=%u != expected %u",
                    c, cases[c].tail_zeros, (int)cases[c].trailing_valid,
                    hdr.rounds_executed, cases[c].exp_rounds);
            CHECK(hdr.pending == 0u && hdr.no_progress_streak == 0u &&
                    hdr.no_progress_abort == 0u && abort_st.abort_flag == 0u,
                    "L0 staging case %zu dirty exit state", c);
            free(inputs);
        }
    }

    /* (3) Level-0 dynamic broadcast (Loop 3): 4095 / 4096 / 4097 boundary + 13,000, both pure
     * zero-grid (NO trailing valid) and with a trailing valid broadcast record. */
    {
        static const struct
        {
            uint32_t tail_zeros;
            bool trailing_valid;
            uint32_t exp_rounds;
        } cases[] = {
            { 4095u,  false, 0u },
            { 4096u,  false, 0u },
            { 4097u,  false, 1u },
            { 13000u, false, 3u },
            { 4095u,  true,  0u },
            { 4096u,  true,  1u },
            { 4097u,  true,  1u },
            { 13000u, true,  3u },
        };
        size_t c;

        for (c = 0; c < ARRAY_SIZE(cases); c++)
        {
            const uint32_t num_recs = cases[c].tail_zeros + (cases[c].trailing_valid ? 1u : 0u);
            struct sim_broadcast_rec *recs = calloc(num_recs, sizeof(*recs));
            uint64_t dispatched_groups = 0ull, bad_dispatches = 0ull;
            uint32_t zero_dispatch_passes = 0u;
            bool in_prologue = true, cont = true;

            CHECK(recs != NULL, "OOM alloc L0 broadcast records");
            if (!recs)
                continue;

            for (i = 0u; i < cases[c].tail_zeros; i++)
            {
                uint32_t pat = i & 3u;
                recs[i].gx = (pat == 2u || pat == 3u) ? 1u : 0u;
                recs[i].gy = (pat == 1u || pat == 3u) ? 1u : 0u;
                recs[i].gz = (pat == 1u || pat == 2u) ? 1u : 0u;
                recs[i].tag = 0xbadu;
            }
            if (cases[c].trailing_valid)
            {
                recs[cases[c].tail_zeros].gx = 3u;
                recs[cases[c].tail_zeros].gy = 2u;
                recs[cases[c].tail_zeros].gz = 1u;
                recs[cases[c].tail_zeros].tag = 7u;
            }

            memset(&hdr, 0, sizeof(hdr));
            memset(&ec, 0, sizeof(ec));
            memset(&abort_st, 0, sizeof(abort_st));
            guard_flags = 0u;

            ec.flags = 1u;
            ec.batch_num_records = num_recs;
            ec.batch_done_input = 1u;
            ec.batch_done_record = 0ull;

            while (cont)
            {
                uint32_t cur_rec = ec.batch_record_cursor;
                uint64_t gcur = ec.group_cursor;
                uint64_t rec_groups = 0ull, l0_prog = 0ull;
                uint32_t zero_grid_scanned = 0u;
                bool found_nonzero = false, pending;
                uint64_t prev_seq = hdr.progress_seq;

                while (cur_rec < ec.batch_num_records && zero_grid_scanned < max_scan)
                {
                    rec_groups = sim_broadcast_groups(recs[cur_rec]);
                    zero_grid_scanned += 1u;
                    if (rec_groups > gcur)
                    {
                        found_nonzero = true;
                        break;
                    }
                    cur_rec += 1u;
                    gcur = 0ull;
                    l0_prog += 1ull;
                }
                CHECK(zero_grid_scanned <= max_scan, "L0 broadcast examined %u > %u",
                        zero_grid_scanned, max_scan);

                if (found_nonzero)
                {
                    uint64_t rem_g = rec_groups - gcur;
                    uint64_t kg = rem_g < 1024ull ? rem_g : 1024ull;

                    if (recs[cur_rec].tag == 0xbadu)
                        bad_dispatches += kg;
                    dispatched_groups += kg;
                    gcur += kg;
                    l0_prog += kg;
                    if (gcur >= rec_groups)
                    {
                        gcur = 0ull;
                        cur_rec += 1u;
                    }
                }
                else
                {
                    zero_dispatch_passes++;
                }

                ec.group_cursor = gcur;
                ec.batch_record_cursor = cur_rec;
                if (cur_rec >= ec.batch_num_records)
                {
                    ec.batch_record_cursor = 0u;
                    ec.group_cursor = 0ull;
                    ec.next_input = ec.batch_done_input;
                    ec.next_record = ec.batch_done_record;
                    ec.flags = 0u;
                    l0_prog += 1ull;
                }
                if (l0_prog != 0ull)
                    hdr.progress_seq += l0_prog;

                CHECK(hdr.progress_seq > prev_seq, "L0 broadcast case %zu made zero progress", c);
                pending = (ec.flags != 0u) || (ec.next_input < 1u);
                if (in_prologue)
                {
                    hdr.pending = pending ? 1u : 0u;
                    hdr.prev_progress_seq = hdr.progress_seq;
                    hdr.no_progress_streak = 0u;
                    hdr.no_progress_abort = 0u;
                    cont = pending;
                    in_prologue = false;
                }
                else
                {
                    cont = vkd3d_wg_v1_step_no_progress_guard(&hdr, &guard_flags, &abort_st,
                            pending, pending ? 1u : 0u);
                }
            }

            CHECK(bad_dispatches == 0ull, "L0 broadcast case %zu ran %"PRIu64" zero-grid records",
                    c, bad_dispatches);
            CHECK(dispatched_groups == (cases[c].trailing_valid ? 6ull : 0ull),
                    "L0 broadcast case %zu groups %"PRIu64" != %u",
                    c, dispatched_groups, cases[c].trailing_valid ? 6u : 0u);
            CHECK(hdr.rounds_executed == cases[c].exp_rounds,
                    "L0 broadcast case %zu (tail=%u, valid=%d) rounds=%u != expected %u",
                    c, cases[c].tail_zeros, (int)cases[c].trailing_valid,
                    hdr.rounds_executed, cases[c].exp_rounds);
            if (cases[c].tail_zeros >= 13000u)
                CHECK(zero_dispatch_passes >= 3u, "L0 broadcast 13k skip passes %u < 3", zero_dispatch_passes);
            CHECK(hdr.pending == 0u && hdr.no_progress_streak == 0u &&
                    hdr.no_progress_abort == 0u && abort_st.abort_flag == 0u,
                    "L0 broadcast case %zu dirty exit state", c);
            free(recs);
        }
    }

    /* (4) Interior-level (L >= 1) dynamic broadcast (Loop 4): 4095 / 4096 / 4097 boundary +
     * 13,000 pure zero-grid (NO trailing valid) + 13,000 with trailing valid + multi-owner span. */
    {
        static const struct
        {
            uint32_t owner0_zeros;
            bool owner0_valid;
            uint32_t owner1_zeros;
            uint32_t exp_rounds;
        } cases[] = {
            { 4095u,  false, 0u,    0u },
            { 4096u,  false, 0u,    0u },
            { 4097u,  false, 0u,    1u },
            { 13000u, false, 0u,    3u },
            { 13000u, true,  0u,    3u },
            { 10000u, true,  3000u, 3u },
        };
        size_t c;

        for (c = 0; c < ARRAY_SIZE(cases); c++)
        {
            const uint32_t owner_cnt = cases[c].owner1_zeros ? 2u : 1u;
            const uint32_t owner_totals[2] = {
                cases[c].owner0_zeros + (cases[c].owner0_valid ? 1u : 0u),
                cases[c].owner1_zeros,
            };
            const uint32_t total_pool = owner_totals[0] + owner_totals[1];
            struct sim_broadcast_rec *pool_recs = calloc(total_pool, sizeof(*pool_recs));
            uint64_t dispatched_groups = 0ull, bad_dispatches = 0ull;
            bool in_prologue = true, cont = true;

            CHECK(pool_recs != NULL, "OOM alloc L1 broadcast records");
            if (!pool_recs)
                continue;

            for (i = 0u; i < total_pool; i++)
            {
                uint32_t pat = i & 3u;
                pool_recs[i].gx = (pat == 2u || pat == 3u) ? 1u : 0u;
                pool_recs[i].gy = (pat == 1u || pat == 3u) ? 1u : 0u;
                pool_recs[i].gz = (pat == 1u || pat == 2u) ? 1u : 0u;
                pool_recs[i].tag = 0xbadu;
            }
            if (cases[c].owner0_valid)
            {
                pool_recs[cases[c].owner0_zeros].gx = 4u;
                pool_recs[cases[c].owner0_zeros].gy = 2u;
                pool_recs[cases[c].owner0_zeros].gz = 1u;
                pool_recs[cases[c].owner0_zeros].tag = 9u;
            }

            memset(&hdr, 0, sizeof(hdr));
            memset(&lcur, 0, sizeof(lcur));
            memset(&abort_st, 0, sizeof(abort_st));
            guard_flags = 0u;
            lcur.active = 1u;
            hdr.selected_level = 1u;

            while (cont)
            {
                uint64_t lvl_prog = 0ull;
                uint32_t zero_grid_scanned = 0u;
                uint64_t prev_seq = hdr.progress_seq;
                bool pending;

                while (lcur.node_idx < owner_cnt)
                {
                    uint32_t linear_base = (lcur.node_idx == 0u) ? 0u : owner_totals[0];
                    uint64_t total_records = owner_totals[lcur.node_idx];
                    uint64_t rec_groups = 0ull;
                    bool found_nonzero = false;
                    bool partial = false;

                    while (lcur.record_cursor < total_records && zero_grid_scanned < max_scan)
                    {
                        rec_groups = sim_broadcast_groups(pool_recs[linear_base + (uint32_t)lcur.record_cursor]);
                        zero_grid_scanned += 1u;
                        if (rec_groups > lcur.group_cursor)
                        {
                            found_nonzero = true;
                            break;
                        }
                        lcur.record_cursor += 1ull;
                        lcur.group_cursor = 0ull;
                        lvl_prog += 1ull;
                    }

                    if (found_nonzero)
                    {
                        uint64_t rem_g = rec_groups - lcur.group_cursor;
                        uint64_t kg = rem_g < 1024ull ? rem_g : 1024ull;
                        const struct sim_broadcast_rec *r =
                                &pool_recs[linear_base + (uint32_t)lcur.record_cursor];

                        if (r->tag == 0xbadu)
                            bad_dispatches += kg;
                        dispatched_groups += kg;
                        lcur.group_cursor += kg;
                        lvl_prog += kg;
                        if (lcur.group_cursor >= rec_groups)
                        {
                            lcur.group_cursor = 0ull;
                            lcur.record_cursor += 1ull;
                        }
                        partial = true;
                    }
                    else if (lcur.record_cursor < total_records)
                    {
                        partial = true;
                    }

                    if (lcur.record_cursor >= total_records)
                    {
                        lcur.record_cursor = 0ull;
                        lcur.group_cursor = 0ull;
                        lcur.node_idx += 1u;
                        lvl_prog += 1ull;
                    }
                    if (partial || zero_grid_scanned >= max_scan)
                        break;
                }

                if (lcur.node_idx >= owner_cnt)
                {
                    lcur.active = 0u;
                    lvl_prog += 1ull;
                }
                if (lvl_prog != 0ull)
                    hdr.progress_seq += lvl_prog;

                CHECK(zero_grid_scanned <= max_scan, "L1 broadcast case %zu examined %u > %u",
                        c, zero_grid_scanned, max_scan);
                CHECK(hdr.progress_seq > prev_seq, "L1 broadcast case %zu made zero progress", c);

                pending = (lcur.active != 0u);
                if (in_prologue)
                {
                    hdr.pending = pending ? 1u : 0u;
                    hdr.prev_progress_seq = hdr.progress_seq;
                    hdr.no_progress_streak = 0u;
                    hdr.no_progress_abort = 0u;
                    cont = pending;
                    in_prologue = false;
                }
                else
                {
                    cont = vkd3d_wg_v1_step_no_progress_guard(&hdr, &guard_flags, &abort_st,
                            pending, pending ? (1u << 1) : 0u);
                }
            }

            CHECK(bad_dispatches == 0ull, "L1 broadcast case %zu ran %"PRIu64" zero-grid records",
                    c, bad_dispatches);
            CHECK(dispatched_groups == (cases[c].owner0_valid ? 8ull : 0ull),
                    "L1 broadcast case %zu dispatched %"PRIu64" != %u groups",
                    c, dispatched_groups, cases[c].owner0_valid ? 8u : 0u);
            CHECK(hdr.rounds_executed == cases[c].exp_rounds,
                    "L1 broadcast case %zu rounds=%u != expected %u",
                    c, hdr.rounds_executed, cases[c].exp_rounds);
            CHECK(hdr.pending == 0u && hdr.no_progress_streak == 0u &&
                    hdr.no_progress_abort == 0u && abort_st.abort_flag == 0u,
                    "L1 broadcast case %zu dirty exit state", c);
            free(pool_recs);
        }
    }
}

int main(void)
{
    test_abi_constants();
    test_empty_records_zero_demand_and_min_size();
    test_shared_mixed_and_skip_level_edges();
    test_8byte_start_address_and_scaling();
    test_overflow_rejection();
    test_64bit_broadcast_slice_and_empty_carry();
    test_indirect_dispatch_batch_bound();
    test_tier10_capability_gate();
    test_no_progress_safety_guard();
    test_worst_case_quantitative_model();
    test_bounded_sparse_tail_scans();

    if (g_failures)
    {
        fprintf(stderr, "workgraph_v1_layout_test: %d failures\n", g_failures);
        return 1;
    }
    printf("workgraph_v1_layout_test: ALL PASS\n");
    return 0;
}
