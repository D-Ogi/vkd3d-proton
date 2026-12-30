// Copyright (c) 2026 D-Ogi
// SPDX-License-Identifier: LGPL-2.1-or-later

#ifndef CS_WORKGRAPH_V1_COMMON_H_
#define CS_WORKGRAPH_V1_COMMON_H_

#include "cs_workgraph_data_structures.h"
#define VKD3D_WG_V1_GLSL
#include "cs_workgraph_v1_dispatch_limit.h"
#undef VKD3D_WG_V1_GLSL

const uint V1_LAUNCH_BROADCASTING = 1u;
const uint V1_LAUNCH_COALESCING   = 2u;
const uint V1_LAUNCH_THREAD       = 3u;
const uint V1_MAX_AMP             = 1024u;
const uint V1_AMP_EXTRA_SHIFT     = 2u;

const uint V1_MODE_PROLOGUE       = 0u;
const uint V1_MODE_LOOP           = 1u;

const uint V1_TAIL_INIT           = 0u;
const uint V1_TAIL_PROLOGUE_CHECK = 1u;
const uint V1_TAIL_LOOP_PM4       = 2u;

const uint V1_NO_PROGRESS_LIMIT             = 2u;
const uint V1_MAX_SCAN_PER_PASS             = 4096u;
const uint V1_SCHED_FLAG_NO_PROGRESS_ABORT  = 0x1u;
const uint V1_GUARD_FLAG_NO_PROGRESS_ABORT  = 0x2u;

struct V1DispatchCtx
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
	uint num_levels;
	uint num_pipelines;
	uint total_occurrences;
	uint empty_counts_word_offset;
	uint pool_states_words;
	uint pad0;
};

layout(buffer_reference, buffer_reference_align = 8, std430) readonly buffer V1DispatchCtxRef
{
	V1DispatchCtx ctx;
};

layout(buffer_reference, buffer_reference_align = 4, std430) buffer U32Ref
{
	uint val;
};

layout(buffer_reference, buffer_reference_align = 4, std430) buffer U32Arr
{
	uint data[];
};

layout(buffer_reference, buffer_reference_align = 8, std430) buffer U32PairArr
{
	uvec2 data[];
};

layout(buffer_reference, buffer_reference_align = 16, std430) buffer UVec4Arr
{
	uvec4 data[];
};

layout(buffer_reference, buffer_reference_align = 8, std430) buffer NodeAtomics
{
	uint payload_atomic;
	uint fused_atomic;
	uint node_counts[];
};

layout(buffer_reference, buffer_reference_align = 16, std430) buffer OutputGuard
{
	uint payload_capacity;
	uint packed_capacity;
	uint flags;
	uint empty_counts_word_offset;
	uint dropped_records_lo;
	uint dropped_records_hi;
	uvec2 sink;
};

layout(buffer_reference, buffer_reference_align = 16, std430) buffer LostRecords
{
	uint events;
	uint records_lo;
	uint records_hi;
	uint flags;
};

layout(buffer_reference, buffer_reference_align = 16, std430) buffer SchedHeader
{
	uint pending;
	uint selected_level;
	uint l0_admit_x;
	uint l0_admit_y;
	uint l0_admit_z;
	uint pad0;
	uint rounds_executed;
	uint flags;
	uint expander_target_level;
	uint no_progress_streak;
	uint no_progress_abort;
	uint pad1;
	uint64_t progress_seq;
	uint64_t prev_progress_seq;
};

layout(buffer_reference, buffer_reference_align = 16, std430) coherent buffer AbortStatus
{
	uint abort_flag;
	uint abort_round;
	uint active_level;
	uint pending_mask;
};

struct GPUInput
{
	uint entry_point_index;
	uint num_records;
	uint64_t records_va;
	uint64_t records_stride;
};

layout(buffer_reference, buffer_reference_align = 8, std430) readonly buffer MultiInput
{
	uint num_node_inputs;
	uint padding;
	uint64_t inputs_va;
	uint64_t inputs_stride;
};

layout(buffer_reference, buffer_reference_align = 8, std430) readonly buffer GPUInputRef
{
	GPUInput val;
};

layout(buffer_reference, buffer_reference_align = 16, std430) buffer EntryCursor
{
	uint next_input;
	uint active_entry;
	uint active_reader;
	uint flags;
	uint64_t next_record;
	uint64_t group_cursor;
	uint slot_entry_point;
	uint slot_num_records;
	uint64_t slot_records_va;
	uint64_t slot_records_stride;
	uint batch_record_cursor;
	uint batch_num_records;
	uint64_t batch_records_va;
	uint64_t batch_records_stride;
	uint batch_done_input;
	uint pad0;
	uint64_t batch_done_record;
	uint pad1[8];
};

struct LevelCursor
{
	uint node_idx;
	uint reader_idx;
	uint64_t record_cursor;
	uint64_t group_cursor;
	uint is_active;
	uint pad;
};

layout(buffer_reference, buffer_reference_align = 16, std430) buffer LevelCursorArr
{
	LevelCursor data[];
};

struct BroadcastSlice
{
	uint64_t group_start;
	uint group_count;
	uint flags;
};

layout(buffer_reference, buffer_reference_align = 16, std430) buffer BroadcastSliceArr
{
	BroadcastSlice data[];
};

struct SlotMeta
{
	uint launch_type;
	uint coalesce_factor;
	uint payload_stride;
	uint record_size;
	uint grid_x;
	uint grid_y;
	uint grid_z;
	uint grid_flags;
	uint grid_offset;
	uint pad0;
	uint64_t w_payload;
	uint64_t w_entries;
	uint64_t w_offsets;
};

layout(buffer_reference, buffer_reference_align = 16, std430) readonly buffer SlotMetaArr
{
	SlotMeta data[];
};

struct LevelDesc
{
	uint owner_table_offset;
	uint owner_count;
	uint empty_count;
	uint occ_base;
	uint occ_count;
	uint pool_state_byte_off;
	uint pad0;
	uint pad1;
};

layout(buffer_reference, buffer_reference_align = 16, std430) readonly buffer LevelDescArr
{
	LevelDesc data[];
};

struct OwnerEntry
{
	uint slot;
	uint occ_idx;
	uint reader_table_offset;
	uint reader_count;
	uint empty_local_idx;
	uint pad;
};

layout(buffer_reference, buffer_reference_align = 8, std430) readonly buffer OwnerEntryArr
{
	OwnerEntry data[];
};

struct ReaderEntry
{
	uint slot;
	uint occ_idx;
};

layout(buffer_reference, buffer_reference_align = 8, std430) readonly buffer ReaderEntryArr
{
	ReaderEntry data[];
};

struct PoolCaps
{
	uint64_t payload_va;
	uint64_t unrolled_offsets_va;
	uint payload_cap;
	uint entries_cap;
	uint offsets_cap;
	uint pad;
};

layout(buffer_reference, buffer_reference_align = 16, std430) readonly buffer PoolCapsArr
{
	PoolCaps data[];
};

layout(buffer_reference, buffer_reference_align = 16, std430) buffer ExpanderCommandsBuf
{
	uvec4 expander_execute_total_elements;
	IndirectCommands indirect_commands[];
};

layout(buffer_reference, buffer_reference_align = 16, std430) buffer ExecIndirectArr
{
	IndirectCommands data[];
};

layout(buffer_reference, buffer_reference_align = 16, std430) readonly buffer LoopTargets
{
	uint64_t loop_va;
	uint loop_cdw;
	uint chain_flags;
	uint64_t exit_va;
	uint exit_cdw;
	uint pad;
};

layout(buffer_reference, buffer_reference_align = 4, std430) coherent buffer TrailerBuf
{
	uint words[];
};

uint v1_div_round_up_u32(uint a, uint b)
{
	return a == 0u ? 0u : ((a - 1u) / b + 1u);
}

bool v1_has_demand(SlotMeta m)
{
	return (m.w_payload != 0ul) || (m.w_entries != 0ul) || (m.w_offsets != 0ul);
}

uint64_t v1_max_units_fit(SlotMeta m, uint64_t fp, uint64_t fe, uint64_t fo)
{
	uint64_t best = 0xfffffffffffffffful;
	if (m.w_payload != 0ul)
		best = min(best, fp / m.w_payload);
	if (m.w_entries != 0ul)
		best = min(best, fe / m.w_entries);
	if (m.w_offsets != 0ul)
		best = min(best, fo / m.w_offsets);
	return best;
}

bool v1_has_record_defined_grid(SlotMeta m)
{
	return m.launch_type == V1_LAUNCH_BROADCASTING &&
			(m.grid_flags & 1u) != 0u && ((m.grid_flags >> 1u) & 3u) != 0u;
}

uint v1_read_u16_unaligned(uint64_t addr)
{
	uint64_t aligned = addr & ~3ul;
	uint shift = uint(addr & 3ul) * 8u;
	uint w0 = U32Ref(aligned).val;
	if (shift <= 16u)
		return (w0 >> shift) & 0xffffu;
	uint w1 = U32Ref(aligned + 4ul).val;
	return ((w0 >> 24u) | (w1 << 8u)) & 0xffffu;
}

uint v1_read_u32_unaligned(uint64_t addr)
{
	uint64_t aligned = addr & ~3ul;
	uint shift = uint(addr & 3ul) * 8u;
	uint w0 = U32Ref(aligned).val;
	if (shift == 0u)
		return w0;
	uint w1 = U32Ref(aligned + 4ul).val;
	return (w0 >> shift) | (w1 << (32u - shift));
}

uint64_t v1_read_broadcast_grid(SlotMeta m, uint64_t record_va)
{
	uint comps = (m.grid_flags >> 1u) & 3u;
	bool is_u32 = (m.grid_flags & 8u) != 0u;
	uint gx = m.grid_x;
	uint gy = m.grid_y;
	uint gz = m.grid_z;

	if (v1_has_record_defined_grid(m))
	{
		uint64_t base = record_va + uint64_t(m.grid_offset);
		gx = is_u32 ? v1_read_u32_unaligned(base) : v1_read_u16_unaligned(base);
		gy = comps >= 2u ? (is_u32 ? v1_read_u32_unaligned(base + 4ul) : v1_read_u16_unaligned(base + 2ul)) : 1u;
		gz = comps >= 3u ? (is_u32 ? v1_read_u32_unaligned(base + 8ul) : v1_read_u16_unaligned(base + 4ul)) : 1u;
	}

	if (gx == 0u || gy == 0u || gz == 0u)
		return 0ul;
	return uint64_t(gx) * uint64_t(gy) * uint64_t(gz);
}

IndirectCommands v1_zero_indirect()
{
	IndirectCommands cmd;
	cmd.primary_execute = uvec3(0u);
	cmd.primary_linear_offset = 0u;
	cmd.secondary_execute = uvec3(0u);
	cmd.secondary_linear_offset = 0u;
	cmd.end_elements = 0u;
	cmd.linear_offset_atomic = 0u;
	cmd.expander_total_groups = 0u;
	cmd.padding0 = 0u;
	return cmd;
}

IndirectCommands v1_make_indirect(uint wg_count, uint linear_base, uint end_elems,
		uint coalesce_mult, uint amp, bool require_divider)
{
	IndirectCommands cmd = v1_zero_indirect();
	if (wg_count == 0u)
	{
		cmd.primary_linear_offset = linear_base;
		cmd.secondary_linear_offset = linear_base;
		cmd.end_elements = end_elems;
		return cmd;
	}

	if (require_divider)
	{
		uint py = uint(v1_indirect_primary_y(uint64_t(wg_count)));
		uint spilled = uint(v1_indirect_secondary_x(uint64_t(wg_count)));
		cmd.primary_execute = py != 0u ? uvec3(V1_WG_DIVIDER, py, amp) : uvec3(0u);
		cmd.secondary_execute = spilled != 0u ? uvec3(spilled, 1u, amp) : uvec3(0u);
		cmd.primary_linear_offset = linear_base;
		cmd.secondary_linear_offset = linear_base + py * V1_WG_DIVIDER * coalesce_mult;
	}
	else
	{
		cmd.primary_execute = uvec3(0u);
		cmd.primary_linear_offset = linear_base;
		cmd.secondary_execute = uvec3(wg_count, 1u, amp);
		cmd.secondary_linear_offset = linear_base;
	}
	cmd.end_elements = end_elems;
	return cmd;
}

uint v1_pool_nonempty_byte_off(uint local_idx)
{
	return 16u + local_idx * 4u;
}

uint v1_pool_linear_base_byte_off(uint owner_count, uint local_idx)
{
	return 16u + (owner_count + local_idx) * 4u;
}

uint v1_pool_empty_count_byte_off(uint owner_count, uint empty_local_idx)
{
	uint off = (16u + owner_count * 8u + 7u) & ~7u;
	return off + empty_local_idx * 8u;
}

#endif
