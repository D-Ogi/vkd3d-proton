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

#ifndef __VKD3D_WG_V1_LAYOUT_H
#define __VKD3D_WG_V1_LAYOUT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define VKD3D_WG_V1_MAX_LEVELS           32u
#define VKD3D_WG_V1_START_ALIGN          64ull
#define VKD3D_WG_V1_START_ALIGN_PAD      56ull /* worst-case pad from 8-byte StartAddress to 64-byte base */
#define VKD3D_WG_V1_PAYLOAD_SINK_SIZE    (64ull * 1024ull)
#define VKD3D_WG_V1_STAGING_MIN_BASE     (64ull * 1024ull)
#define VKD3D_WG_V1_STAGING_MAX_CAP      (32ull * 1024ull * 1024ull)
#define VKD3D_WG_V1_BACKING_GRANULARITY  (64ull * 1024ull)
#define VKD3D_WG_V1_TRAILER_IB_SIZE      32u
#define VKD3D_WG_V1_PAYLOAD_LIMIT        ((uint64_t)UINT32_MAX)
#define VKD3D_WG_V1_DEFAULT_MAX_BACKING  (256ull * 1024ull * 1024ull)
#define VKD3D_WG_V1_NO_PROGRESS_LIMIT    2u
#define VKD3D_WG_V1_MAX_SCAN_PER_PASS    4096u

#define VKD3D_WG_V1_SCHED_FLAG_NO_PROGRESS_ABORT      0x1u
#define VKD3D_WG_OUTPUT_GUARD_FLAG_NO_PROGRESS_ABORT  0x2u

enum vkd3d_wg_v1_component
{
    VKD3D_WG_V1_COMP_PAYLOAD = 0,
    VKD3D_WG_V1_COMP_ENTRIES = 1,
    VKD3D_WG_V1_COMP_OFFSETS = 2,
    VKD3D_WG_V1_COMP_COUNT   = 3,
};

/* 16-byte GPU BDA broadcast sub-grid slice (dxil-spirv NodeBroadcastSliceBDA at push offset 80). */
struct vkd3d_wg_broadcast_slice
{
    uint64_t group_start;
    uint32_t group_count;
    uint32_t flags;
};

/* 64-byte scheduler header in BackingMemory; offset 0 is the conditional rendering predicate.
 * progress_seq is a 64-bit monotonic counter incremented across EVERY node and EVERY level
 * (payload records, empty records, broadcast slices, bounded <= 4096 input/zero-grid scans,
 * owner skips, and level completion). */
struct vkd3d_wg_v1_sched_header
{
    uint32_t pending;
    uint32_t selected_level;
    uint32_t l0_admit_indirect[3];
    uint32_t pad0;
    uint32_t rounds_executed;
    uint32_t flags;
    uint32_t expander_target_level;
    uint32_t no_progress_streak;
    uint32_t no_progress_abort;
    uint32_t pad1;
    uint64_t progress_seq;
    uint64_t prev_progress_seq;
};

/* 16-byte host-visible abort status written by v1_loop_tail ONLY when no_progress_abort fires. */
struct vkd3d_wg_v1_abort_status
{
    uint32_t abort_flag;
    uint32_t abort_round;
    uint32_t active_level;
    uint32_t pending_mask;
};

/* 128-byte Level 0 entry cursor + active D3D12_NODE_GPU_INPUT slot in BackingMemory. */
struct vkd3d_wg_v1_entry_cursor
{
    uint32_t next_input;
    uint32_t active_entry;
    uint32_t active_reader;
    uint32_t flags;
    uint64_t next_record;
    uint64_t group_cursor;
    /* Active D3D12_NODE_GPU_INPUT slot (24 bytes, 8-byte aligned at offset 32). */
    uint32_t slot_entry_point;
    uint32_t slot_num_records;
    uint64_t slot_records_va;
    uint64_t slot_records_stride;
    /* Active batch state for direct or staging-merged inputs (offset 56). */
    uint32_t batch_record_cursor;
    uint32_t batch_num_records;
    uint64_t batch_records_va;
    uint64_t batch_records_stride;
    uint32_t batch_done_input;
    uint32_t pad0;
    uint64_t batch_done_record;
    uint32_t pad1[8];
};

/* 32-byte per-level cursor in BackingMemory for interior levels 1..D-1. */
struct vkd3d_wg_v1_level_cursor
{
    uint32_t node_idx;
    uint32_t reader_idx;
    uint64_t record_cursor;
    uint64_t group_cursor;
    uint32_t active;
    uint32_t pad;
};

/* 64-byte static per-slot metadata uploaded to BackingMemory during initialize_scratch. */
struct vkd3d_wg_v1_slot_meta
{
    uint32_t launch_type;
    uint32_t coalesce_factor;
    uint32_t payload_stride;
    uint32_t record_size;
    uint32_t grid_x;
    uint32_t grid_y;
    uint32_t grid_z;
    uint32_t grid_flags; /* bit 0: is_upper_bound; bits 1..2: components; bit 3: u32_grid */
    uint32_t grid_offset;
    uint32_t pad0;
    uint64_t w_payload;
    uint64_t w_entries;
    uint64_t w_offsets;
};

/* 32-byte static per-level descriptor uploaded to BackingMemory during initialize_scratch. */
struct vkd3d_wg_v1_level_desc
{
    uint32_t owner_table_offset;
    uint32_t owner_count;
    uint32_t empty_count;
    uint32_t occ_base;
    uint32_t occ_count;
    uint32_t pool_state_byte_off;
    uint32_t pad[2];
};

/* 24-byte static per-owner entry at a level. */
struct vkd3d_wg_v1_owner_entry
{
    uint32_t slot;
    uint32_t occ_idx;
    uint32_t reader_table_offset;
    uint32_t reader_count;
    uint32_t empty_local_idx;
    uint32_t pad;
};

/* 8-byte static per-shared-reader entry. */
struct vkd3d_wg_v1_reader_entry
{
    uint32_t slot;
    uint32_t occ_idx;
};

/* 32-byte per-level dynamic pool capabilities uploaded per DispatchGraph. */
struct vkd3d_wg_v1_pool_caps
{
    uint64_t payload_va;
    uint64_t unrolled_offsets_va;
    uint32_t payload_cap;
    uint32_t entries_cap;
    uint32_t offsets_cap;
    uint32_t pad;
};

/* 32-byte PM4 loop target table in upload scratch (read by v1_loop_tail). */
struct vkd3d_wg_v1_loop_targets
{
    uint64_t loop_va;
    uint32_t loop_cdw;
    uint32_t chain_flags;
    uint64_t exit_va;
    uint32_t exit_cdw;
    uint32_t pad;
};

/* 208-byte per-dispatch Variant 1 GPU context uploaded once per DispatchGraph. */
struct vkd3d_wg_v1_dispatch_ctx
{
    uint64_t atomics_va;
    uint64_t empty_staging_va;
    uint64_t trailer_pkt_va;
    uint64_t sched_header_va;
    uint64_t expander_dispatch_va;
    uint64_t entry_cursor_va;
    uint64_t level_cursors_va;
    uint64_t pool_states_va;
    uint64_t expander_commands_va;
    uint64_t level_exec_indirects_va;
    uint64_t broadcast_slices_va;
    uint64_t slot_meta_va;
    uint64_t level_desc_va;
    uint64_t level_owners_va;
    uint64_t owner_readers_va;
    uint64_t output_guard_va;
    uint64_t pool_caps_va;
    uint64_t multi_input_va;
    uint64_t staging_va;
    uint64_t staging_size;
    uint64_t lost_records_va;
    uint64_t loop_targets_va;
    uint64_t abort_status_va;
    uint32_t num_levels;
    uint32_t num_pipelines;
    uint32_t total_occurrences;
    uint32_t empty_counts_word_offset;
    uint32_t pool_states_words;
    uint32_t pad0;
};

enum vkd3d_wg_v1_mode
{
    VKD3D_WG_V1_MODE_PROLOGUE = 0,
    VKD3D_WG_V1_MODE_LOOP     = 1,
};

enum vkd3d_wg_v1_tail_mode
{
    VKD3D_WG_V1_TAIL_INIT           = 0,
    VKD3D_WG_V1_TAIL_PROLOGUE_CHECK = 1,
    VKD3D_WG_V1_TAIL_LOOP_PM4       = 2,
};

struct vkd3d_wg_v1_region
{
    uint64_t offset;
    uint64_t size;
};

/* Input descriptor of one output declaration for checked 64-bit W_unit calculation. */
struct vkd3d_wg_v1_output_desc
{
    uint32_t max_records;
    uint32_t max_target_stride;   /* 0 if all live targets are empty or skipped leaf recursion */
    uint32_t shared_owner;        /* UINT32_MAX if private or unknown DXIL owner */
    uint32_t target_level;        /* destination level T > producer_level */
    bool shared_budget;
    bool has_live_target;
};

/* Summary of per-level static counts used to size Variant 1 fixed bookkeeping. */
struct vkd3d_wg_v1_fixed_params
{
    uint32_t num_levels;
    uint32_t num_pipelines;
    uint32_t total_occurrences;
    uint32_t total_owners;
    uint32_t total_readers;
    uint32_t level_owner_counts[VKD3D_WG_V1_MAX_LEVELS];
    uint32_t level_empty_counts[VKD3D_WG_V1_MAX_LEVELS];
};

/* Offsets (relative to 64-byte aligned base_va) of Variant 1 fixed bookkeeping. */
struct vkd3d_wg_v1_fixed_layout
{
    uint64_t counters_offset;
    uint64_t counters_size;
    uint64_t empty_staging_offset;
    uint64_t empty_staging_size;
    uint32_t empty_counts_word_offset;
    uint64_t trailer_ib_offset;
    uint64_t trailer_ib_size;
    uint64_t sched_header_offset;
    uint64_t sched_header_size;
    uint64_t expander_dispatch_cmds_offset;
    uint64_t expander_dispatch_cmds_size;
    uint64_t entry_cursor_offset;
    uint64_t entry_cursor_size;
    uint64_t level_cursors_offset;
    uint64_t level_cursors_size;
    uint64_t pool_states_offset;
    uint64_t pool_states_size;
    uint32_t pool_state_level_offset[VKD3D_WG_V1_MAX_LEVELS];
    uint64_t expander_commands_offset;
    uint64_t expander_commands_size;
    uint64_t level_exec_indirects_offset;
    uint64_t level_exec_indirects_size;
    uint64_t broadcast_slices_offset;
    uint64_t broadcast_slices_size;
    uint64_t payload_expander_meta_offset;
    uint64_t payload_expander_meta_size;
    uint64_t slot_meta_offset;
    uint64_t slot_meta_size;
    uint64_t level_desc_offset;
    uint64_t level_desc_size;
    uint64_t level_owners_offset;
    uint64_t level_owners_size;
    uint64_t owner_readers_offset;
    uint64_t owner_readers_size;
    uint64_t output_guard_offset;
    uint64_t output_guard_size;
    uint64_t fixed_size; /* ends immediately after output_guard; packed_entries starts here */
};

/* Program-level Variant 1 memory requirements and per-level minimum bounds. */
struct vkd3d_wg_v1_requirements
{
    uint32_t num_levels;
    struct vkd3d_wg_v1_fixed_layout fixed;
    uint64_t p_min[VKD3D_WG_V1_MAX_LEVELS]; /* align16(max W_payload(n, T)) */
    uint64_t e_min[VKD3D_WG_V1_MAX_LEVELS]; /* max W_entries(n, T) */
    uint64_t o_min[VKD3D_WG_V1_MAX_LEVELS]; /* max(max W_offsets(n, T), ceil(p_min[T] / 4)) */
    uint64_t max_e_min;
    uint64_t staging_min;
    uint64_t staging_max;
    uint64_t min_backing_size;
    uint64_t max_backing_size;
    bool valid;
};

/* Concrete Variant 1 BackingMemory layout for a given (StartAddress, SizeInBytes). */
struct vkd3d_wg_v1_backing_layout
{
    uint64_t raw_start_va;
    uint64_t base_va;
    uint64_t align_pad;
    uint64_t usable_size;
    uint64_t trailer_va;
    struct vkd3d_wg_v1_region fixed;
    struct vkd3d_wg_v1_region packed_entries;
    struct vkd3d_wg_v1_region payload[VKD3D_WG_V1_MAX_LEVELS];
    struct vkd3d_wg_v1_region sink[VKD3D_WG_V1_MAX_LEVELS];
    struct vkd3d_wg_v1_region unrolled_offsets[VKD3D_WG_V1_MAX_LEVELS];
    struct vkd3d_wg_v1_region staging;
};

static inline uint64_t vkd3d_wg_v1_align64(uint64_t value, uint64_t alignment)
{
    return (value + alignment - 1ull) & ~(alignment - 1ull);
}

static inline bool vkd3d_wg_v1_add_u64(uint64_t *sum, uint64_t value)
{
    if (value > UINT64_MAX - *sum)
        return false;
    *sum += value;
    return true;
}

static inline bool vkd3d_wg_v1_mul_u64(uint64_t a, uint64_t b, uint64_t *product)
{
    if (a && b > UINT64_MAX / a)
        return false;
    *product = a * b;
    return true;
}

/* floor(a * b / c) for 0 < c < 2^63 and b <= c using exact 128-bit intermediate math. */
static inline uint64_t vkd3d_wg_v1_mul_div_u64(uint64_t a, uint64_t b, uint64_t c)
{
    uint64_t p0, p1, p2, p3, mid, lo, hi, q = 0, r = 0;
    int i;

    if (!c || !a || !b)
        return 0;

    p0 = (a & 0xffffffffull) * (b & 0xffffffffull);
    p1 = (a & 0xffffffffull) * (b >> 32);
    p2 = (a >> 32) * (b & 0xffffffffull);
    p3 = (a >> 32) * (b >> 32);
    mid = (p0 >> 32) + (p1 & 0xffffffffull) + (p2 & 0xffffffffull);
    lo = (mid << 32) | (p0 & 0xffffffffull);
    hi = p3 + (p1 >> 32) + (p2 >> 32) + (mid >> 32);

    for (i = 127; i >= 0; i--)
    {
        r = (r << 1) | ((i >= 64 ? hi >> (i - 64) : lo >> i) & 1ull);
        q <<= 1;
        if (r >= c)
        {
            r -= c;
            q |= 1ull;
        }
    }
    return q;
}

/*
 * Checked 64-bit worst-case per-unit demand W_unit(slot) across all target levels T > producer_level.
 *
 * Rules (P026.1 r5):
 * - EmptyNodeOutput (max_target_stride == 0) contributes (0, 0, 0) to (payload, entries, offsets).
 * - Explicit MaxRecordsSharedWith group S rooted at owner charges ONCE:
 *     (0, 0, 0) if all live members of S are empty,
 *     else (M_S * max_{nonempty i in S} align16(S_i), M_S, M_S).
 * - DXIL-only MaxRecordsSharedWith (shared_budget && shared_owner == UINT32_MAX):
 *     (0, 0, 0) if this output is empty,
 *     else conservatively charges max private budget * align16(S_i).
 * - w_total[3] receives the total per-unit demand across all target levels; if w_per_target is
 *   non-NULL, w_per_target[T][3] accumulates per-target-level demand (supporting skip-level edges).
 */
static inline bool vkd3d_wg_v1_compute_slot_w(const struct vkd3d_wg_v1_output_desc *outputs,
        uint32_t output_count, uint64_t w_total[VKD3D_WG_V1_COMP_COUNT],
        uint64_t (*w_per_target)[VKD3D_WG_V1_COMP_COUNT])
{
    uint32_t i, j, c, largest_budget = 0;

    for (c = 0; c < VKD3D_WG_V1_COMP_COUNT; c++)
        w_total[c] = 0;
    if (w_per_target)
        memset(w_per_target, 0, VKD3D_WG_V1_MAX_LEVELS * VKD3D_WG_V1_COMP_COUNT * sizeof(uint64_t));

    for (i = 0; i < output_count; i++)
    {
        if (!outputs[i].shared_budget && outputs[i].max_records > largest_budget)
            largest_budget = outputs[i].max_records;
    }

    for (i = 0; i < output_count; i++)
    {
        uint64_t stride, records, payload;
        uint32_t target_level;

        if (outputs[i].shared_budget && outputs[i].shared_owner != UINT32_MAX)
            continue; /* Charged once with its owner group below. */

        if (!outputs[i].shared_budget)
        {
            /* Private output (possibly the owner of a MaxRecordsSharedWith group). */
            uint64_t group_max_stride = 0;
            uint32_t group_targets_mask = 0;

            if (outputs[i].has_live_target && outputs[i].max_target_stride)
            {
                if (outputs[i].max_target_stride > UINT32_MAX - 15u)
                    return false;
                group_max_stride = vkd3d_wg_v1_align64(outputs[i].max_target_stride, 16);
                if (outputs[i].target_level < VKD3D_WG_V1_MAX_LEVELS)
                    group_targets_mask |= 1u << outputs[i].target_level;
            }

            for (j = 0; j < output_count; j++)
            {
                if (j == i || !outputs[j].shared_budget || outputs[j].shared_owner != i)
                    continue;
                if (!outputs[j].has_live_target || !outputs[j].max_target_stride)
                    continue;
                if (outputs[j].max_target_stride > UINT32_MAX - 15u)
                    return false;
                stride = vkd3d_wg_v1_align64(outputs[j].max_target_stride, 16);
                if (stride > group_max_stride)
                    group_max_stride = stride;
                if (outputs[j].target_level < VKD3D_WG_V1_MAX_LEVELS)
                    group_targets_mask |= 1u << outputs[j].target_level;
            }

            /* Pure-empty private output or pure-empty MaxRecordsSharedWith group -> (0, 0, 0). */
            if (!group_max_stride)
                continue;

            records = outputs[i].max_records;
            if (!vkd3d_wg_v1_mul_u64(records, group_max_stride, &payload))
                return false;

            if (!vkd3d_wg_v1_add_u64(&w_total[VKD3D_WG_V1_COMP_PAYLOAD], payload) ||
                    !vkd3d_wg_v1_add_u64(&w_total[VKD3D_WG_V1_COMP_ENTRIES], records) ||
                    !vkd3d_wg_v1_add_u64(&w_total[VKD3D_WG_V1_COMP_OFFSETS], records))
                return false;

            if (w_per_target)
            {
                for (target_level = 1; target_level < VKD3D_WG_V1_MAX_LEVELS; target_level++)
                {
                    uint64_t lvl_max_stride = 0, lvl_payload;
                    if (!(group_targets_mask & (1u << target_level)))
                        continue;
                    if (outputs[i].has_live_target && outputs[i].max_target_stride &&
                            outputs[i].target_level == target_level)
                        lvl_max_stride = vkd3d_wg_v1_align64(outputs[i].max_target_stride, 16);
                    for (j = 0; j < output_count; j++)
                    {
                        if (j == i || !outputs[j].shared_budget || outputs[j].shared_owner != i)
                            continue;
                        if (outputs[j].has_live_target && outputs[j].max_target_stride &&
                                outputs[j].target_level == target_level)
                        {
                            stride = vkd3d_wg_v1_align64(outputs[j].max_target_stride, 16);
                            if (stride > lvl_max_stride)
                                lvl_max_stride = stride;
                        }
                    }
                    if (!lvl_max_stride)
                        continue;
                    if (!vkd3d_wg_v1_mul_u64(records, lvl_max_stride, &lvl_payload))
                        return false;
                    if (!vkd3d_wg_v1_add_u64(&w_per_target[target_level][VKD3D_WG_V1_COMP_PAYLOAD], lvl_payload) ||
                            !vkd3d_wg_v1_add_u64(&w_per_target[target_level][VKD3D_WG_V1_COMP_ENTRIES], records) ||
                            !vkd3d_wg_v1_add_u64(&w_per_target[target_level][VKD3D_WG_V1_COMP_OFFSETS], records))
                        return false;
                }
            }
        }
        else
        {
            /* DXIL-only MaxRecordsSharedWith without known owner index. */
            if (!outputs[i].has_live_target || !outputs[i].max_target_stride)
                continue;
            if (outputs[i].max_target_stride > UINT32_MAX - 15u)
                return false;
            stride = vkd3d_wg_v1_align64(outputs[i].max_target_stride, 16);
            records = outputs[i].max_records ? outputs[i].max_records : largest_budget;
            if (!vkd3d_wg_v1_mul_u64(records, stride, &payload))
                return false;
            if (!vkd3d_wg_v1_add_u64(&w_total[VKD3D_WG_V1_COMP_PAYLOAD], payload) ||
                    !vkd3d_wg_v1_add_u64(&w_total[VKD3D_WG_V1_COMP_ENTRIES], records) ||
                    !vkd3d_wg_v1_add_u64(&w_total[VKD3D_WG_V1_COMP_OFFSETS], records))
                return false;
            if (w_per_target && outputs[i].target_level > 0 && outputs[i].target_level < VKD3D_WG_V1_MAX_LEVELS)
            {
                target_level = outputs[i].target_level;
                if (!vkd3d_wg_v1_add_u64(&w_per_target[target_level][VKD3D_WG_V1_COMP_PAYLOAD], payload) ||
                        !vkd3d_wg_v1_add_u64(&w_per_target[target_level][VKD3D_WG_V1_COMP_ENTRIES], records) ||
                        !vkd3d_wg_v1_add_u64(&w_per_target[target_level][VKD3D_WG_V1_COMP_OFFSETS], records))
                    return false;
            }
        }
    }

    return true;
}

static inline uint64_t vkd3d_wg_v1_pool_state_bytes(uint32_t owner_count, uint32_t empty_count)
{
    uint64_t size = 16ull; /* header: total_nonempty, has_empty, active, pad */
    size += (uint64_t)owner_count * 2ull * sizeof(uint32_t); /* nonempty_count[] + linear_base[] */
    size = vkd3d_wg_v1_align64(size, 8);
    size += (uint64_t)empty_count * sizeof(uint64_t); /* 8 B per empty target at this level */
    return vkd3d_wg_v1_align64(size, 16);
}

static inline bool vkd3d_wg_v1_compute_fixed_layout(const struct vkd3d_wg_v1_fixed_params *p,
        struct vkd3d_wg_v1_fixed_layout *f)
{
    uint64_t off = 0, pool_off = 0, sz;
    uint32_t level, num_pipelines, num_levels;

    memset(f, 0, sizeof(*f));
    if (!p || p->num_levels == 0 || p->num_levels > VKD3D_WG_V1_MAX_LEVELS)
        return false;

    num_levels = p->num_levels;
    num_pipelines = p->num_pipelines ? p->num_pipelines : 1u;

#define V1_ALLOC(field, align_bytes, byte_size) \
    do { \
        off = vkd3d_wg_v1_align64(off, (align_bytes)); \
        f->field##_offset = off; \
        f->field##_size = (byte_size); \
        if (!vkd3d_wg_v1_add_u64(&off, f->field##_size)) \
            return false; \
    } while (0)

    /* 1. NodeAtomics at offset 0 (payload_atomic, fused_atomic, per_node_total[N]). */
    V1_ALLOC(counters, 64, (2ull + num_pipelines) * sizeof(uint32_t));

    /* 2. empty_staging (align 64): uint32_t lo_hi[2 * N]. */
    V1_ALLOC(empty_staging, 64, 2ull * num_pipelines * sizeof(uint32_t));
    if (f->empty_staging_offset < 8 || ((f->empty_staging_offset - 8ull) / 4ull) > UINT32_MAX)
        return false;
    f->empty_counts_word_offset = (uint32_t)((f->empty_staging_offset - 8ull) / 4ull);

    /* 3. trailer_ib (align 32, 32 B = 8-dw IB for VK_AMDGPU_conditional_loop). */
    V1_ALLOC(trailer_ib, 32, VKD3D_WG_V1_TRAILER_IB_SIZE);

    /* 4. sched_header (align 64, 64 B). */
    V1_ALLOC(sched_header, 64, sizeof(struct vkd3d_wg_v1_sched_header));

    /* 5. expander_dispatch_cmds (align 64, num_levels * 16 B). */
    V1_ALLOC(expander_dispatch_cmds, 64, (uint64_t)num_levels * 16ull);

    /* 6. entry_cursor (align 64, 128 B). */
    V1_ALLOC(entry_cursor, 64, sizeof(struct vkd3d_wg_v1_entry_cursor));

    /* 7. level_cursors[D] (align 64, D * 32 B). */
    V1_ALLOC(level_cursors, 64, (uint64_t)num_levels * sizeof(struct vkd3d_wg_v1_level_cursor));

    /* 8. pool_states[1..D-1] (align 64): per-level isolated counts + 8 B per empty target. */
    pool_off = 0;
    for (level = 1; level < num_levels; level++)
    {
        if (pool_off > UINT32_MAX)
            return false;
        f->pool_state_level_offset[level] = (uint32_t)pool_off;
        sz = vkd3d_wg_v1_pool_state_bytes(p->level_owner_counts[level], p->level_empty_counts[level]);
        if (!vkd3d_wg_v1_add_u64(&pool_off, sz))
            return false;
    }
    V1_ALLOC(pool_states, 64, pool_off ? pool_off : 16ull);

    /* 9. expander_commands (16 + N * 48 B, matching cs_workgraph_distribute_payload_offsets.comp). */
    V1_ALLOC(expander_commands, 64, 16ull + (uint64_t)num_pipelines * 48ull);

    /* 10. level_exec_indirects (48 B per (level, node/shared_node) occurrence). */
    V1_ALLOC(level_exec_indirects, 64,
            (uint64_t)(p->total_occurrences ? p->total_occurrences : 1u) * 48ull);

    /* 11. broadcast_slices[N] (16 B per slot). */
    V1_ALLOC(broadcast_slices, 64, (uint64_t)num_pipelines * sizeof(struct vkd3d_wg_broadcast_slice));

    /* 12. Static program tables. */
    V1_ALLOC(payload_expander_meta, 64, (uint64_t)num_pipelines * 12ull);
    V1_ALLOC(slot_meta, 64, (uint64_t)num_pipelines * sizeof(struct vkd3d_wg_v1_slot_meta));
    V1_ALLOC(level_desc, 64, (uint64_t)num_levels * sizeof(struct vkd3d_wg_v1_level_desc));
    V1_ALLOC(level_owners, 64,
            (uint64_t)(p->total_owners ? p->total_owners : 1u) * sizeof(struct vkd3d_wg_v1_owner_entry));
    V1_ALLOC(owner_readers, 64,
            (uint64_t)(p->total_readers ? p->total_readers : 1u) * sizeof(struct vkd3d_wg_v1_reader_entry));

    /* 13. output_guard (align 16, 32 B, strictly last so packed_entries starts at fixed_size). */
    V1_ALLOC(output_guard, 16, 32ull);
#undef V1_ALLOC

    /* AllocationOffset = fixed_size / 4 - 2 must fit in uint32_t. */
    if (off < 32ull || (off & 15ull) != 0 || (off / 4ull) > UINT32_MAX)
        return false;

    f->fixed_size = off;
    return true;
}

static inline bool vkd3d_wg_v1_place_region(uint64_t *cursor, uint64_t alignment, uint64_t size,
        uint64_t limit, struct vkd3d_wg_v1_region *region)
{
    uint64_t offset;

    if (*cursor > limit || limit > UINT64_MAX / 2ull)
        return false;
    offset = vkd3d_wg_v1_align64(*cursor, alignment);
    if (offset > limit || size > limit - offset)
        return false;
    region->offset = offset;
    region->size = size;
    *cursor = offset + size;
    return true;
}

static inline bool vkd3d_wg_v1_place_dynamic(const struct vkd3d_wg_v1_requirements *req,
        uint64_t entries_bytes, const uint64_t *payload_bytes, const uint64_t *offsets_bytes,
        uint64_t staging_bytes, uint64_t limit, uint64_t *cursor_out,
        struct vkd3d_wg_v1_backing_layout *layout)
{
    uint64_t cursor = 0;
    uint32_t t;

    if (entries_bytes > (uint64_t)UINT32_MAX * 8ull)
        return false;
    if (!vkd3d_wg_v1_place_region(&cursor, 64, req->fixed.fixed_size, limit, &layout->fixed))
        return false;
    if (!vkd3d_wg_v1_place_region(&cursor, 8, entries_bytes, limit, &layout->packed_entries))
        return false;
    if (layout->packed_entries.offset != layout->fixed.offset + layout->fixed.size)
        return false;

    for (t = 1; t < req->num_levels; t++)
    {
        if (payload_bytes[t] > VKD3D_WG_V1_PAYLOAD_LIMIT - VKD3D_WG_V1_PAYLOAD_SINK_SIZE)
            return false;
        if (offsets_bytes[t] > (uint64_t)UINT32_MAX * 4ull)
            return false;
        if (!vkd3d_wg_v1_place_region(&cursor, 16, payload_bytes[t], limit, &layout->payload[t]) ||
                !vkd3d_wg_v1_place_region(&cursor, 16, VKD3D_WG_V1_PAYLOAD_SINK_SIZE, limit, &layout->sink[t]) ||
                !vkd3d_wg_v1_place_region(&cursor, 4, offsets_bytes[t], limit, &layout->unrolled_offsets[t]))
            return false;
        if (layout->sink[t].offset != layout->payload[t].offset + layout->payload[t].size)
            return false;
    }

    if (!vkd3d_wg_v1_place_region(&cursor, 16, staging_bytes, limit, &layout->staging))
        return false;

    if (cursor_out)
        *cursor_out = cursor;
    return true;
}

static inline bool vkd3d_wg_v1_compute_requirements(const struct vkd3d_wg_v1_fixed_params *fixed_params,
        const uint64_t p_min_raw[VKD3D_WG_V1_MAX_LEVELS],
        const uint64_t e_min_raw[VKD3D_WG_V1_MAX_LEVELS],
        const uint64_t o_min_raw[VKD3D_WG_V1_MAX_LEVELS],
        uint64_t max_l0_record_size,
        struct vkd3d_wg_v1_requirements *req)
{
    uint64_t payload_bytes[VKD3D_WG_V1_MAX_LEVELS];
    uint64_t offsets_bytes[VKD3D_WG_V1_MAX_LEVELS];
    struct vkd3d_wg_v1_backing_layout probe;
    uint64_t entries_bytes, cursor, total_min, max_target;
    uint32_t t;

    memset(req, 0, sizeof(*req));
    memset(payload_bytes, 0, sizeof(payload_bytes));
    memset(offsets_bytes, 0, sizeof(offsets_bytes));

    if (!vkd3d_wg_v1_compute_fixed_layout(fixed_params, &req->fixed))
        return false;
    req->num_levels = fixed_params->num_levels;

    if (max_l0_record_size > UINT64_MAX - 15ull)
        return false;
    req->staging_min = vkd3d_wg_v1_align64(max_l0_record_size, 16);
    if (req->staging_min < VKD3D_WG_V1_STAGING_MIN_BASE)
        req->staging_min = VKD3D_WG_V1_STAGING_MIN_BASE;
    req->staging_max = req->staging_min > VKD3D_WG_V1_STAGING_MAX_CAP ?
            req->staging_min : VKD3D_WG_V1_STAGING_MAX_CAP;

    req->max_e_min = 0;
    for (t = 1; t < req->num_levels; t++)
    {
        uint64_t p_aligned, o_from_p, o_req;

        if (p_min_raw[t] > VKD3D_WG_V1_PAYLOAD_LIMIT - VKD3D_WG_V1_PAYLOAD_SINK_SIZE)
            return false;
        p_aligned = vkd3d_wg_v1_align64(p_min_raw[t], 16);
        if (p_aligned > VKD3D_WG_V1_PAYLOAD_LIMIT - VKD3D_WG_V1_PAYLOAD_SINK_SIZE)
            return false;

        o_from_p = p_aligned ? (p_aligned + 3ull) / 4ull : 0ull;
        o_req = o_min_raw[t] > o_from_p ? o_min_raw[t] : o_from_p;
        if (o_req > UINT32_MAX || e_min_raw[t] > UINT32_MAX)
            return false;

        req->p_min[t] = p_aligned;
        req->e_min[t] = e_min_raw[t];
        req->o_min[t] = o_req;
        if (e_min_raw[t] > req->max_e_min)
            req->max_e_min = e_min_raw[t];

        payload_bytes[t] = p_aligned;
        offsets_bytes[t] = o_req * 4ull;
    }

    if (!vkd3d_wg_v1_mul_u64(req->max_e_min, 8ull, &entries_bytes))
        return false;

    memset(&probe, 0, sizeof(probe));
    if (!vkd3d_wg_v1_place_dynamic(req, entries_bytes, payload_bytes, offsets_bytes,
            req->staging_min, UINT64_MAX / 4ull, &cursor, &probe))
        return false;

    total_min = cursor;
    if (!vkd3d_wg_v1_add_u64(&total_min, VKD3D_WG_V1_START_ALIGN_PAD))
        return false;
    if (total_min > UINT64_MAX / 4ull)
        return false;

    req->min_backing_size = vkd3d_wg_v1_align64(total_min, VKD3D_WG_V1_BACKING_GRANULARITY);

    if (req->num_levels == 1)
    {
        uint64_t single_max = req->fixed.fixed_size + VKD3D_WG_V1_START_ALIGN_PAD + req->staging_max;
        max_target = vkd3d_wg_v1_align64(single_max, VKD3D_WG_V1_BACKING_GRANULARITY);
    }
    else
    {
        max_target = VKD3D_WG_V1_DEFAULT_MAX_BACKING;
    }
    req->max_backing_size = max_target > req->min_backing_size ? max_target : req->min_backing_size;
    req->valid = true;
    return true;
}

/*
 * Computes concrete BackingMemory layout for (raw_start_va, backing_size).
 * Handles 8-byte StartAddress alignment internally and scales pools proportionally
 * above MinSizeInBytes up to MaxSizeInBytes to maximize admitted units per round.
 */
static inline bool vkd3d_wg_v1_compute_layout(const struct vkd3d_wg_v1_requirements *req,
        uint64_t raw_start_va, uint64_t backing_size, struct vkd3d_wg_v1_backing_layout *layout)
{
    uint64_t payload_bytes[VKD3D_WG_V1_MAX_LEVELS];
    uint64_t offsets_bytes[VKD3D_WG_V1_MAX_LEVELS];
    uint64_t weights_payload[VKD3D_WG_V1_MAX_LEVELS];
    uint64_t weights_offsets[VKD3D_WG_V1_MAX_LEVELS];
    uint64_t base_va, align_pad, used, avail, cursor, arena;
    uint64_t entries_bytes, staging_bytes, weight_entries, total_weight;
    uint64_t staging_extra, pool_arena, reserve_align;
    uint32_t t, active_dynamic = 0;

    memset(layout, 0, sizeof(*layout));
    if (!req || !req->valid || backing_size < req->min_backing_size)
        return false;
    if ((raw_start_va & 7ull) != 0)
        return false;

    base_va = vkd3d_wg_v1_align64(raw_start_va, VKD3D_WG_V1_START_ALIGN);
    if (base_va < raw_start_va)
        return false;
    align_pad = base_va - raw_start_va;
    if (align_pad > VKD3D_WG_V1_START_ALIGN_PAD)
        return false;

    /* Clamp to MaxSizeInBytes and round down above MinSizeInBytes to granularity. */
    used = req->min_backing_size +
            ((backing_size - req->min_backing_size) / VKD3D_WG_V1_BACKING_GRANULARITY) *
            VKD3D_WG_V1_BACKING_GRANULARITY;
    if (used > req->max_backing_size)
        used = req->max_backing_size;
    if (used <= align_pad)
        return false;
    avail = used - align_pad;

    memset(payload_bytes, 0, sizeof(payload_bytes));
    memset(offsets_bytes, 0, sizeof(offsets_bytes));
    entries_bytes = req->max_e_min * 8ull;
    staging_bytes = req->staging_min;
    for (t = 1; t < req->num_levels; t++)
    {
        payload_bytes[t] = req->p_min[t];
        offsets_bytes[t] = req->o_min[t] * 4ull;
    }

    if (!vkd3d_wg_v1_place_dynamic(req, entries_bytes, payload_bytes, offsets_bytes,
            staging_bytes, avail, &cursor, layout))
        return false;

    arena = avail > cursor ? avail - cursor : 0ull;
    reserve_align = 64ull * (2ull + 3ull * (uint64_t)(req->num_levels > 1 ? req->num_levels - 1 : 0));
    arena = arena > reserve_align ? arena - reserve_align : 0ull;

    if (arena > 0)
    {
        /* Share extra arena between staging (up to staging_max) and interior pools. */
        uint64_t staging_room = req->staging_max > staging_bytes ? req->staging_max - staging_bytes : 0ull;
        if (req->num_levels == 1)
            staging_extra = arena < staging_room ? arena : staging_room;
        else
            staging_extra = (arena / 4ull) < staging_room ? (arena / 4ull) : staging_room;
        staging_extra &= ~15ull;
        staging_bytes += staging_extra;
        pool_arena = arena - staging_extra;

        if (req->num_levels > 1 && pool_arena > 0)
        {
            memset(weights_payload, 0, sizeof(weights_payload));
            memset(weights_offsets, 0, sizeof(weights_offsets));
            total_weight = 0;

            for (t = 1; t < req->num_levels; t++)
            {
                if (req->p_min[t] > 0)
                {
                    weights_payload[t] = req->p_min[t] > (64ull * 1024ull) ? req->p_min[t] : (64ull * 1024ull);
                    weights_offsets[t] = (req->o_min[t] * 4ull) > (16ull * 1024ull) ?
                            (req->o_min[t] * 4ull) : (16ull * 1024ull);
                    total_weight += weights_payload[t] + weights_offsets[t];
                    active_dynamic++;
                }
            }

            if (active_dynamic > 0)
            {
                weight_entries = entries_bytes > (16ull * 1024ull) ? entries_bytes : (16ull * 1024ull);
                total_weight += weight_entries;

                if (total_weight > 0)
                {
                    uint64_t max_entries = (uint64_t)UINT32_MAX * 8ull;
                    uint64_t max_offsets = (uint64_t)UINT32_MAX * 4ull;
                    uint64_t max_payload = (VKD3D_WG_V1_PAYLOAD_LIMIT - VKD3D_WG_V1_PAYLOAD_SINK_SIZE) & ~15ull;
                    uint64_t add;

                    add = vkd3d_wg_v1_mul_div_u64(pool_arena, weight_entries, total_weight) & ~15ull;
                    entries_bytes = (entries_bytes + add) < max_entries ? (entries_bytes + add) : max_entries;

                    for (t = 1; t < req->num_levels; t++)
                    {
                        if (!weights_payload[t])
                            continue;
                        add = vkd3d_wg_v1_mul_div_u64(pool_arena, weights_payload[t], total_weight) & ~15ull;
                        payload_bytes[t] = (payload_bytes[t] + add) < max_payload ?
                                (payload_bytes[t] + add) : max_payload;
                        add = vkd3d_wg_v1_mul_div_u64(pool_arena, weights_offsets[t], total_weight) & ~15ull;
                        offsets_bytes[t] = (offsets_bytes[t] + add) < max_offsets ?
                                (offsets_bytes[t] + add) : max_offsets;
                    }
                }
            }
        }

        if (!vkd3d_wg_v1_place_dynamic(req, entries_bytes, payload_bytes, offsets_bytes,
                staging_bytes, avail, &cursor, layout))
            return false;
    }

    layout->raw_start_va = raw_start_va;
    layout->base_va = base_va;
    layout->align_pad = align_pad;
    layout->usable_size = avail;
    layout->trailer_va = base_va + req->fixed.trailer_ib_offset;
    return true;
}

/* Strict Tier 1.0 capability gate: unbounded work graph execution requires either native
 * VK_AMDX_shader_enqueue OR BOTH VK_AMDGPU_conditional_loop and VK_EXT_conditional_rendering.
 * Devices lacking these extensions return D3D12_WORK_GRAPHS_TIER_NOT_SUPPORTED. */
static inline bool vkd3d_wg_v1_supports_scheduler_caps(bool has_amdx_shader_enqueue,
        bool has_amdgpu_conditional_loop, bool has_conditional_rendering)
{
    return has_amdx_shader_enqueue || (has_amdgpu_conditional_loop && has_conditional_rendering);
}

/* Reference CPU mirror of v1_loop_tail.comp PM4 no-progress safety exit guard.
 * Returns true if the PM4 loop should continue (patch trailer -> loop_va), or false to exit
 * (patch trailer -> exit_va, either because pending == 0 or because no_progress_abort tripped). */
static inline bool vkd3d_wg_v1_step_no_progress_guard(struct vkd3d_wg_v1_sched_header *hdr,
        uint32_t *guard_flags, struct vkd3d_wg_v1_abort_status *abort_status,
        bool pending, uint32_t pending_mask)
{
    hdr->rounds_executed += 1u;

    if (!pending)
    {
        hdr->pending = 0u;
        hdr->no_progress_streak = 0u;
        hdr->prev_progress_seq = hdr->progress_seq;
        return false;
    }

    if (hdr->progress_seq != hdr->prev_progress_seq)
    {
        hdr->prev_progress_seq = hdr->progress_seq;
        hdr->no_progress_streak = 0u;
        hdr->pending = 1u;
        return true;
    }

    hdr->no_progress_streak += 1u;
    if (hdr->no_progress_streak >= VKD3D_WG_V1_NO_PROGRESS_LIMIT)
    {
        hdr->no_progress_abort = 1u;
        hdr->flags |= VKD3D_WG_V1_SCHED_FLAG_NO_PROGRESS_ABORT;
        if (guard_flags)
            *guard_flags |= VKD3D_WG_OUTPUT_GUARD_FLAG_NO_PROGRESS_ABORT;
        if (abort_status)
        {
            abort_status->abort_round = hdr->rounds_executed;
            abort_status->active_level = hdr->selected_level;
            abort_status->pending_mask = pending_mask;
            abort_status->abort_flag |= 1u;
        }
        hdr->pending = 0u;
        return false;
    }

    hdr->pending = 1u;
    return true;
}

#endif /* __VKD3D_WG_V1_LAYOUT_H */
