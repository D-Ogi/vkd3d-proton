/*
 * Copyright 2024 Hans-Kristian Arntzen for Valve Corporation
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
/* Changes for Nagi (amdgpu-wddm), 2026-10-15 to 2026-12-14: Copyright (c) 2026 D-Ogi. GNU LGPL 2.1 or later, see NOTICE. */

#define VKD3D_DBG_CHANNEL VKD3D_DBG_CHANNEL_API
#include "vkd3d_private.h"
#include "vkd3d_string.h"
#include "vkd3d_wg_v1_layout.h"

STATIC_ASSERT(offsetof(struct vkd3d_shader_node_input_push_signature, node_broadcast_slice_bda) == 80);
STATIC_ASSERT(sizeof(struct vkd3d_shader_node_input_push_signature) == 88);
STATIC_ASSERT(sizeof(struct vkd3d_wg_broadcast_slice) == 16);
STATIC_ASSERT(sizeof(struct vkd3d_wg_v1_sched_header) == 64);
STATIC_ASSERT(sizeof(struct vkd3d_wg_v1_entry_cursor) == 128);
STATIC_ASSERT(offsetof(struct vkd3d_wg_v1_entry_cursor, slot_entry_point) == 32);
STATIC_ASSERT(sizeof(struct vkd3d_wg_v1_level_cursor) == 32);
STATIC_ASSERT(sizeof(struct vkd3d_wg_v1_slot_meta) == 64);
STATIC_ASSERT(sizeof(struct vkd3d_wg_v1_level_desc) == 32);
STATIC_ASSERT(sizeof(struct vkd3d_wg_v1_owner_entry) == 24);
STATIC_ASSERT(sizeof(struct vkd3d_wg_v1_reader_entry) == 8);
STATIC_ASSERT(sizeof(struct vkd3d_wg_v1_pool_caps) == 32);
STATIC_ASSERT(sizeof(struct vkd3d_wg_v1_loop_targets) == 32);
STATIC_ASSERT(sizeof(struct vkd3d_wg_v1_dispatch_ctx) == 208);
STATIC_ASSERT(sizeof(struct vkd3d_workgraph_output_guard) == 32);
STATIC_ASSERT(offsetof(struct vkd3d_workgraph_output_guard, empty_counts_word_offset) == 12);
STATIC_ASSERT(sizeof(D3D12_NODE_GPU_INPUT) == 24);
STATIC_ASSERT(sizeof(D3D12_MULTI_NODE_GPU_INPUT) == 24);
STATIC_ASSERT(offsetof(D3D12_MULTI_NODE_GPU_INPUT, NodeInputs.StartAddress) == 8);
STATIC_ASSERT(offsetof(D3D12_MULTI_NODE_GPU_INPUT, NodeInputs.StrideInBytes) == 16);

#define WG_TRACE TRACE

#define MAX_WORKGRAPH_LEVELS 32
#define WG_DIVIDER (32u * 1024u)

/* In thread nodes, there's a maximum of 8 output records per thread,
 * and the internal implementation supports 256 outputs per wave, so we should clamp
 * number of threads to 32 to guarantee it works. Alternatively, we can of course
 * check dynamically, but that becomes very messy, very quickly. */
#define THREAD_COALESCE_COUNT 32u
/* Size of each payload ring of a work graph state object. */
#define VKD3D_WORKGRAPH_PAYLOAD_RING_SIZE (128ull * 1024 * 1024)
/* amdgpu-wddm fork: after each payload ring, the sink for the records of an allocation that does not fit
 * (struct vkd3d_workgraph_output_guard). One allocation is at most L records and 64 KiB - 15 bytes, with
 * L = min((64 KiB - 15) / stride, 256) (dxil-spirv, build_allocate_node_records), and the record addressing clamps
 * the record index to L - 1 (emit_build_output_payload_offset). A dropped allocation writes from the start of the
 * sink, so it ends at most L x stride after it. An allocation that fits ends at or before the capacity; the records
 * of a lane start at or before the capacity (a trailing lane with count 0 starts at it), so a write with an index
 * past the count (which the application must not do) ends at most L x stride after the capacity. Both are at most
 * 64 KiB - 15 bytes. This holds for validated record types and layouts, not for malformed shader metadata. */
#define VKD3D_WORKGRAPH_PAYLOAD_SINK_SIZE (64ull * 1024)
/* The node output allocator computes payload offsets in 32 bits. */
STATIC_ASSERT(VKD3D_WORKGRAPH_PAYLOAD_RING_SIZE + VKD3D_WORKGRAPH_PAYLOAD_SINK_SIZE <= UINT32_MAX);
STATIC_ASSERT(sizeof(struct vkd3d_workgraph_lost_records) <= VKD3D_WORKGRAPH_ABANDONED_OFFSET);
STATIC_ASSERT(sizeof(struct vkd3d_workgraph_drain_control) == 76 * sizeof(uint32_t));
STATIC_ASSERT(sizeof(struct vkd3d_workgraph_pool_level_args) == 144);
STATIC_ASSERT(sizeof(struct vkd3d_workgraph_pool_admission) == 32);
STATIC_ASSERT(sizeof(struct vkd3d_workgraph_workgroups_args) <= 64 && sizeof(struct vkd3d_workgraph_drain_args) <= 64);
STATIC_ASSERT(sizeof(struct vkd3d_workgraph_abandoned) == 20 * sizeof(uint32_t));
/* The packed offsets of the payloads, after the required scratch memory: their size with MinSizeInBytes and with
 * MaxSizeInBytes of backing memory. The sizes are arbitrary. */
#define VKD3D_WORKGRAPH_PACKED_OFFSETS_MIN_SIZE (64ull * 1024 * 1024)
#define VKD3D_WORKGRAPH_PACKED_OFFSETS_MAX_SIZE (256ull * 1024 * 1024)
/* 64k is arbitrary, but reasonable. */
#define VKD3D_WORKGRAPH_BACKING_GRANULARITY D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT

/* amdgpu-wddm fork: the components of a record pool of the draining scheduler: payload bytes, then packed entries and
 * unrolled offsets, which W counts in records. Pool L (1 <= L < num_levels) holds the input records of level L, which
 * level L - 1 writes. A record is retained as a whole, so there is no record header yet. The pools are computed at state
 * object creation; execution does not use them yet. */
enum d3d12_wg_pool_component
{
    D3D12_WG_POOL_PAYLOAD,
    D3D12_WG_POOL_ENTRIES,
    D3D12_WG_POOL_OFFSETS,
    D3D12_WG_POOL_COMPONENT_COUNT,
};

struct d3d12_wg_state_object_program;

/* amdgpu-wddm fork, lab flavour only: AMDGPU_WDDM_WG_FAIL=<point> makes the creation of a work graph state object
 * fail at that point, as if an allocation failed there, so that a test can run the cleanup of a partly built
 * program. The points are "slots" (the recursion depth slots), "program" (the per-slot arrays of a program) and
 * "pipeline:<n>" (before the pipelines of slot n of a program are created; the slots of the
 * earlier levels have their pipelines then). */
#ifdef AMDGPU_WDDM_LAB_FLAVOUR
static bool d3d12_wg_fault_injected(const char *point, unsigned int index)
{
    char value[64], expected[64];

    if (!vkd3d_get_env_var("AMDGPU_WDDM_WG_FAIL", value, sizeof(value)))
        return false;
    if (index == UINT_MAX)
        snprintf(expected, sizeof(expected), "%s", point);
    else
        snprintf(expected, sizeof(expected), "%s:%u", point, index);
    if (strcmp(value, expected))
        return false;

    ERR("Work graph fault injection at %s.\n", expected);
    return true;
}
#else
static inline bool d3d12_wg_fault_injected(const char *point, unsigned int index)
{
    return false;
}
#endif

#ifdef AMDGPU_WDDM_LAB_FLAVOUR
/* amdgpu-wddm fork, lab flavour only: GetPrivateData of a work graph state object with this GUID gives two UINT64:
 * the DispatchGraph calls that lost records, and the lost records (test_workgraph_multi_gpu_input_lost_records).
 * With a data size of three UINT64 or more, the third is 1 if the lost record count is a lower bound. */
static const GUID amdgpu_wddm_wg_status_guid =
        { 0x5c2e9a41, 0x7d3b, 0x4f0e, { 0x9a, 0x61, 0x2b, 0x8e, 0x4d, 0x17, 0xc3, 0x05 } };

/* amdgpu-wddm fork, lab flavour only: GetPrivateData with this GUID gives struct amdgpu_wddm_wg_canaries of the
 * first program, for test_workgraph_output_bounds. The ranges exist only with AMDGPU_WDDM_WG_LIMITS=canary=1. */
static const GUID amdgpu_wddm_wg_canary_guid =
        { 0x5c2e9a41, 0x7d3b, 0x4f0e, { 0x9a, 0x61, 0x2b, 0x8e, 0x4d, 0x17, 0xc3, 0x06 } };

/* amdgpu-wddm fork, lab flavour only: GetPrivateData with this GUID gives struct amdgpu_wddm_wg_drain of the first
 * program, for test_workgraph_drain_rounds. control_offset is the offset of struct vkd3d_workgraph_drain_control in
 * the backing memory, valid only if rounds is not 0. The last byte is the version of the struct (7: the round frame,
 * 10: with abandoned_records, 11: with the pool states). */
static const GUID amdgpu_wddm_wg_drain_guid =
        { 0x5c2e9a41, 0x7d3b, 0x4f0e, { 0x9a, 0x61, 0x2b, 0x8e, 0x4d, 0x17, 0xc3, 0x0b } };

struct amdgpu_wddm_wg_drain
{
    uint32_t rounds;
    uint32_t pending_rounds;
    uint64_t control_offset;
    uint32_t abandoned_events;
    uint32_t abandoned_reasons;
    uint32_t abandoned_last_reason;
    uint32_t abandoned_flags;
    uint32_t hook_calls;
    uint32_t violations;
    /* The records that the record pools held at close, for all executions (whole records, struct
     * vkd3d_workgraph_abandoned). Entry losses are in the lost records, not here. */
    uint64_t abandoned_records;
    /* The pool states in the backing memory: pool_states of struct vkd3d_workgraph_pool_state, one for each level,
     * pool_state_stride bytes apart. Valid only if rounds is not 0. */
    uint64_t pool_state_offset;
    uint32_t pool_state_stride;
    uint32_t pool_states;
};

/* amdgpu-wddm fork, lab flavour only: GetPrivateData with this GUID gives struct amdgpu_wddm_wg_pools of the first
 * program, for test_workgraph_drain_layout: W and the record bound of each pool, Min and Max of the pool layout, and
 * the layouts with Min - 16 bytes (none), Min, Min + one granule + 8 bytes, Max and Max + one granule of backing
 * memory. The empty-record state has no size yet, so Min is not the final Min of the scheduler. The last byte is the
 * version of the struct (8: the layout of P2, 9: one payload region per pool half, shared entries and offsets). */
static const GUID amdgpu_wddm_wg_pool_guid =
        { 0x5c2e9a41, 0x7d3b, 0x4f0e, { 0x9a, 0x61, 0x2b, 0x8e, 0x4d, 0x17, 0xc3, 0x09 } };

struct amdgpu_wddm_wg_region
{
    uint64_t offset;
    uint64_t size;
};

struct amdgpu_wddm_wg_pools
{
    uint32_t valid;
    uint32_t pools; /* The number of levels: pool L for 1 <= L < pools. */
    uint32_t execution; /* 1 if DispatchGraph uses the pool layout. */
    uint32_t padding;
    uint64_t fixed_size;
    uint64_t staging_size;
    uint64_t sink_size;
    uint64_t min_size;
    uint64_t max_size;
    uint64_t w[MAX_WORKGRAPH_LEVELS][D3D12_WG_POOL_COMPONENT_COUNT];
    uint64_t bound[MAX_WORKGRAPH_LEVELS][D3D12_WG_POOL_COMPONENT_COUNT];
    struct
    {
        uint64_t size; /* The backing size asked for. */
        uint64_t used; /* The backing size that the layout uses, or 0 if there is no layout for that size. */
        struct amdgpu_wddm_wg_region fixed;
        struct amdgpu_wddm_wg_region entries;
        struct amdgpu_wddm_wg_region offsets;
        struct amdgpu_wddm_wg_region empty_state;
        struct amdgpu_wddm_wg_region payload[MAX_WORKGRAPH_LEVELS][2];
        struct amdgpu_wddm_wg_region sink[MAX_WORKGRAPH_LEVELS][2];
        struct amdgpu_wddm_wg_region staging;
    } layouts[5];
};

/* amdgpu-wddm fork, lab flavour only: GetPrivateData with this GUID gives struct amdgpu_wddm_wg_slots of the first
 * program, for tests that put nodes at given slots of the distributor. With data NULL, it gives the size only. The
 * distributor runs one subgroup of subgroup_size invocations (the required subgroup size of its pipeline) and goes
 * through the slots in chunks of subgroup_size. wg_divider is 1 if the distributor splits the workgroups of each node
 * (VKD3D_WORKGRAPH_MAX_WGX_NO_PRIMARY_EXECUTION_THRESHOLD, or AMDGPU_WDDM_WG_DIVIDER=1 at device creation): the
 * shader specialization and the CPU side use the same value. node[i] is the node of node index i (GetNodeIndex): its
 * slot in the distributor and in the pool states, and the slot of the node whose input it shares, or ~0. The last byte
 * is the version of the struct (12). */
static const GUID amdgpu_wddm_wg_slot_guid =
        { 0x5c2e9a41, 0x7d3b, 0x4f0e, { 0x9a, 0x61, 0x2b, 0x8e, 0x4d, 0x17, 0xc3, 0x0c } };

struct amdgpu_wddm_wg_slots
{
    uint32_t subgroup_size;
    uint32_t wg_divider;
    uint32_t slots; /* The slots of the distributor: one for each node and recursion depth. */
    uint32_t nodes; /* The entries of node[]. */
    struct
    {
        uint32_t slot;
        uint32_t share_slot;
    } node[];
};
#endif

/* amdgpu-wddm fork, lab flavour: the canary ranges of a program, offsets from the start of the backing memory.
 * Initialization fills them with VKD3D_WORKGRAPH_CANARY_PATTERN. Nothing writes them after that, so a test that
 * reads the backing memory back finds a write past a sink or past the unrolled offsets. sinks[] are the two payload
 * sinks (the sink of payload ring 0 and of payload ring 1), so that a test can see which sink got the writes of the
 * allocations that did not fit. */
#define VKD3D_WORKGRAPH_CANARY_SIZE (4096u)
#define VKD3D_WORKGRAPH_CANARY_PATTERN (0xc4a7c0deu)
#define VKD3D_WORKGRAPH_CANARY_COUNT 3
struct amdgpu_wddm_wg_canaries
{
    uint32_t count;
    uint32_t pattern;
    struct
    {
        uint64_t offset;
        uint64_t size;
    } ranges[VKD3D_WORKGRAPH_CANARY_COUNT], sinks[2];
};

/* amdgpu-wddm fork, lab flavour only:
 * AMDGPU_WDDM_WG_MULTI_INPUT=staging=<bytes>,staging_max=<bytes>,large=<bytes>,groups=<n> sets the staging size with
 * MinSizeInBytes and with MaxSizeInBytes of backing memory, the large input size and the number of classify and copy
 * workgroups of D3D12_DISPATCH_MODE_MULTI_NODE_GPU_INPUT for the work graphs created after it is set. Each part is
 * optional. Small values let a test cross every limit of these passes with a few thousand records. */
struct d3d12_wg_multi_input_config
{
    VkDeviceSize staging_size;
    VkDeviceSize staging_max_size;
    /* AMDGPU_WDDM_WG_LIMITS=ring=<bytes>,packed=<entries> (lab flavour): the size of the payload rings and of the
     * unrolled offsets, and a smaller limit for the packed offset entries of a level. */
    VkDeviceSize ring_size;
    uint32_t packed_limit;
    /* canary=1: a canary range after each payload sink and after the unrolled offsets. */
    bool canaries;
    /* rounds=<n> (0 to VKD3D_WORKGRAPH_DRAIN_MAX_ROUNDS): the extra rounds of the draining scheduler.
     * pending=<k> (test hook): the pending dispatches of the rounds below k report waiting work. */
    uint32_t drain_rounds;
    uint32_t drain_pending;
    /* pool_records=<n>, pool_stride=<bytes> (test hook): each output with a payload counts n records of that stride in
     * the record pools, so that a test reaches the 64-bit bounds and Max = Min. Execution does not use the pools. */
    uint32_t pool_records;
    uint32_t pool_stride;
    /* pools=0: the extra rounds run on the payload rings, also if the record pools are valid. */
    bool pools;
    uint32_t large_size;
    uint32_t groups;
};

static void d3d12_wg_get_multi_input_config(struct d3d12_wg_multi_input_config *config)
{
#ifdef AMDGPU_WDDM_LAB_FLAVOUR
    char value[128], *p, *next;
    unsigned long long n;
#endif

    config->staging_size = VKD3D_WORKGRAPH_MULTI_INPUT_STAGING_SIZE;
    config->staging_max_size = VKD3D_WORKGRAPH_MULTI_INPUT_STAGING_MAX_SIZE;
    config->ring_size = VKD3D_WORKGRAPH_PAYLOAD_RING_SIZE;
    config->packed_limit = UINT32_MAX;
    config->canaries = false;
    config->drain_rounds = 0;
    config->drain_pending = 0;
    config->pool_records = 0;
    config->pool_stride = 0;
    config->pools = true;
    config->large_size = VKD3D_WORKGRAPH_MULTI_INPUT_LARGE_SIZE;
    config->groups = VKD3D_WORKGRAPH_MULTI_INPUT_GROUPS;

#ifdef AMDGPU_WDDM_LAB_FLAVOUR
    if (vkd3d_get_env_var("AMDGPU_WDDM_WG_LIMITS", value, sizeof(value)))
    {
        for (p = value; p && *p; p = next)
        {
            if ((next = strchr(p, ',')))
                *next++ = '\0';

            /* The payload offsets are 16-byte aligned. Values out of range keep the default. */
            if (!strncmp(p, "ring=", 5) && (n = strtoull(p + 5, NULL, 0)) >= 64
                    && n <= VKD3D_WORKGRAPH_PAYLOAD_RING_SIZE)
                config->ring_size = n & ~15ull;
            else if (!strncmp(p, "packed=", 7) && (n = strtoull(p + 7, NULL, 0)) <= UINT32_MAX)
                config->packed_limit = n;
            else if (!strcmp(p, "canary=1"))
                config->canaries = true;
            else if (!strncmp(p, "rounds=", 7) && (n = strtoull(p + 7, NULL, 0)) <= VKD3D_WORKGRAPH_DRAIN_MAX_ROUNDS)
                config->drain_rounds = n;
            else if (!strncmp(p, "pending=", 8) && (n = strtoull(p + 8, NULL, 0)) <= VKD3D_WORKGRAPH_DRAIN_MAX_ROUNDS + 1)
                config->drain_pending = n;
            else if (!strncmp(p, "pool_records=", 13) && (n = strtoull(p + 13, NULL, 0)) <= UINT32_MAX)
                config->pool_records = n;
            else if (!strncmp(p, "pool_stride=", 12) && (n = strtoull(p + 12, NULL, 0)) <= UINT32_MAX)
                config->pool_stride = n;
            else if (!strcmp(p, "pools=0"))
                config->pools = false;
            else
                WARN("Ignoring %s in AMDGPU_WDDM_WG_LIMITS.\n", p);
        }

        WARN("Work graph limits: payload ring %"PRIu64" bytes, packed offset limit %u, canaries %u, "
                "extra rounds %u, pending hook %u, pool records %u, pool stride %u, pools %u.\n", config->ring_size,
                config->packed_limit, config->canaries, config->drain_rounds, config->drain_pending, config->pool_records,
                config->pool_stride, config->pools);
    }

    if (!vkd3d_get_env_var("AMDGPU_WDDM_WG_MULTI_INPUT", value, sizeof(value)))
        return;

    for (p = value; p && *p; p = next)
    {
        if ((next = strchr(p, ',')))
            *next++ = '\0';

        /* The merge slots start at 16-byte offsets. Values out of range keep the default. */
        if (!strncmp(p, "staging=", 8) && (n = strtoull(p + 8, NULL, 0)) >= 16
                && n <= VKD3D_WORKGRAPH_MULTI_INPUT_STAGING_SIZE)
            config->staging_size = n & ~15ull;
        else if (!strncmp(p, "staging_max=", 12) && (n = strtoull(p + 12, NULL, 0)) >= 16
                && n <= VKD3D_WORKGRAPH_MULTI_INPUT_STAGING_MAX_SIZE)
            config->staging_max_size = n & ~15ull;
        else if (!strncmp(p, "large=", 6) && (n = strtoull(p + 6, NULL, 0)) >= 4
                && n <= VKD3D_WORKGRAPH_MULTI_INPUT_LARGE_SIZE)
            config->large_size = n;
        else if (!strncmp(p, "groups=", 7) && (n = strtoull(p + 7, NULL, 0)) >= 1
                && n <= VKD3D_WORKGRAPH_MULTI_INPUT_GROUPS)
            config->groups = n;
        else
            WARN("Ignoring %s in AMDGPU_WDDM_WG_MULTI_INPUT.\n", p);
    }

    /* The staging range does not get smaller with more backing memory. */
    if (config->staging_max_size < config->staging_size)
        config->staging_max_size = config->staging_size;

    WARN("Multi GPU input: staging %"PRIu64" to %"PRIu64" bytes, large %u bytes, %u groups.\n",
            config->staging_size, config->staging_max_size, config->large_size, config->groups);
#endif
}

/* amdgpu-wddm fork: "scratch:<n>" fails scratch allocation n (counted from 0) of a DispatchGraph call. Fault injection
 * is for tests that record on one thread, so one counter for all command lists is enough. */
#ifdef AMDGPU_WDDM_LAB_FLAVOUR
static unsigned int d3d12_wg_scratch_ordinal;
#define d3d12_wg_scratch_fault_reset() (d3d12_wg_scratch_ordinal = 0)
#define d3d12_wg_scratch_fault_injected() d3d12_wg_fault_injected("scratch", d3d12_wg_scratch_ordinal++)
#else
#define d3d12_wg_scratch_fault_reset() ((void)0)
#define d3d12_wg_scratch_fault_injected() false
#endif

/* amdgpu-wddm fork: a failed scratch allocation marks the command list as out of memory, so that Close fails with
 * E_OUTOFMEMORY and the partly recorded graph never executes. */
static bool d3d12_command_list_workgraph_allocate_scratch(struct d3d12_command_list *list,
        enum vkd3d_scratch_pool_kind kind, VkDeviceSize size, VkDeviceSize alignment,
        struct vkd3d_scratch_allocation *allocation)
{
    if (d3d12_wg_scratch_fault_injected() ||
            !d3d12_command_allocator_allocate_scratch_memory(list->allocator, kind, size, alignment, ~0u, allocation))
    {
        d3d12_command_list_mark_out_of_memory(list, "work graph scratch memory");
        return false;
    }

    return true;
}

/* This is arbitrary, but we have a trade-off to make.
 * If amplification count is low, we spawn very few redundant threads,
 * but occupancy might be too low if number of records is low.
 * If number of records is very high however, it's probably okay to have a single workgroup
 * per record looping over the amplification grid, and having too large of an amplifcation
 * will hurt us. The shader emitting amplification rate can dynamically adjust between 1 and 1024 rate as needed. */
#define MAX_AMPLIFICATION_RATE 1024u

/* 48 bytes per node. */
struct d3d12_workgraph_indirect_command
{
    uint32_t primary_execute[3];
    uint32_t primary_linear_offset; /* Read by node as input metadata. */
    uint32_t secondary_execute[3];
    uint32_t secondary_linear_offset; /* Read by node as input metadata. */
    uint32_t end_elements; /* Read by node as input metadata in coalesce / thread mode. */
    uint32_t linear_offset_atomic; /* Used by expander to write unrolled data. */
    uint32_t padding[2];
};

/* The first 16 bytes are reserved for payload expander execution. */
#define WG_INDIRECT_COMMAND_OFFSET 16

struct d3d12_workgraph_node_shared_execution
{
    unsigned int node_pipeline_index;
    unsigned int node_payload_index;
};

struct d3d12_workgraph_level_execution
{
    unsigned int *nodes;
    size_t nodes_size;
    size_t nodes_count;

    struct d3d12_workgraph_node_shared_execution *shared_nodes;
    size_t shared_nodes_size;
    size_t shared_nodes_count;
};

struct d3d12_wg_state_object_pipeline
{
    /* This matters for entry point, otherwise, not. */
    VkPipeline vk_static_cpu_node_entry_pipeline;
    VkPipeline vk_cpu_node_entry_pipeline;
    VkPipeline vk_gpu_node_entry_pipeline;
    VkPipeline vk_non_entry_pipeline;
    /* layout is part of modules array */

    /* These can be overridden per graph in theory. */
    const WCHAR *name;
    UINT array_index;
};

struct d3d12_wg_payload_expander_meta
{
    uint8_t group_components;
    uint8_t group_components_u32;
    uint8_t rw_group_tracking;
    uint8_t group_compact_broadcast;
    uint16_t payload_stride;
    uint16_t grid_is_upper_bound;
    uint32_t grid_offset_or_count;
};

STATIC_ASSERT(sizeof(struct d3d12_wg_payload_expander_meta) == 12);
STATIC_ASSERT(offsetof(struct d3d12_wg_payload_expander_meta, payload_stride) == 4);
STATIC_ASSERT(offsetof(struct d3d12_wg_payload_expander_meta, grid_is_upper_bound) == 6);
STATIC_ASSERT(offsetof(struct d3d12_wg_payload_expander_meta, grid_offset_or_count) == 8);

/* Many similarities to ray-tracing state objects, but the implementations are vastly different
 * to the point that there will just be more of a headache to try merging the two implementations into one.
 * This object represents a single work graph. A state object may hold many work graphs. */
/* Half-open slice of one padded node family, in entry point (not public node) order.
 * The declared DXIL size stays intact, including UINT32_MAX for unbounded outputs. */
struct d3d12_wg_output_range
{
    uint32_t base, span, max_records, shared_owner;
    bool sparse, missing_tail, shared_budget, overridden;
};

struct d3d12_wg_node_broadcast
{
    uint32_t grid[3];
    bool is_upper_bound;
};

struct d3d12_wg_node_link
{
    struct d3d12_wg_output_range *outputs;
    uint32_t local_root_arguments_table_index;
    uint32_t share_input_node;
    bool is_entry;
};

struct d3d12_wg_state_object_program
{
    const WCHAR *name;
    /* Need to add nodes with all the overrides as well. */
    struct d3d12_workgraph_level_execution levels[MAX_WORKGRAPH_LEVELS];
    unsigned int num_levels;

    struct d3d12_wg_state_object_pipeline *pipelines;
    /* size is equal to number of entry points. */
    unsigned int num_pipelines;

    /* Meta shaders. */
    struct vkd3d_workgraph_meta_pipeline_info payload_offset_expander;
    struct vkd3d_workgraph_meta_pipeline_info v1_l0_admit;
    struct vkd3d_workgraph_meta_pipeline_info v1_admit;
    struct vkd3d_workgraph_meta_pipeline_info v1_finalize;
    struct vkd3d_workgraph_meta_pipeline_info v1_loop_tail;

    bool compact_broadcast_nodes_with_max_grid;

    VkDeviceSize counters_scratch_offset;
    VkDeviceSize counters_scratch_size;
    VkDeviceSize indirect_commands_scratch_base_offset;
    VkDeviceSize indirect_commands_scratch_node_offset;
    VkDeviceSize indirect_commands_scratch_base_size;
    VkDeviceSize dividers_scratch_offset;
    VkDeviceSize dividers_scratch_size;
    VkDeviceSize share_mapping_scratch_offset;
    VkDeviceSize share_mapping_scratch_size;
    VkDeviceSize payload_expander_scratch_offset;
    VkDeviceSize payload_expander_scratch_size;
    /* amdgpu-wddm fork: the staging range of D3D12_DISPATCH_MODE_MULTI_NODE_GPU_INPUT, with MinSizeInBytes and with
     * MaxSizeInBytes of backing memory. It is at the end of the backing memory, so each execution context has its
     * own (d3d12_command_list_workgraph_multi_input_staging). */
    VkDeviceSize multi_input_staging_min_size;
    VkDeviceSize multi_input_staging_max_size;
    /* amdgpu-wddm fork: MinSizeInBytes and MaxSizeInBytes of D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS. */
    VkDeviceSize min_backing_size;
    VkDeviceSize max_backing_size;
    /* amdgpu-wddm fork: the two payload rings and the unrolled offsets of the levels. They are in the backing
     * memory, so that each execution context has its own (WorkGraphs.md, Backing memory). Before, the state
     * object had one set, which executions of the graph on parallel queues shared. */
    VkDeviceSize payload0_scratch_offset;
    VkDeviceSize payload0_scratch_size;
    VkDeviceSize payload1_scratch_offset;
    VkDeviceSize payload1_scratch_size;
    VkDeviceSize unrolled_offsets_scratch_offset;
    VkDeviceSize unrolled_offsets_scratch_size;
    /* amdgpu-wddm fork: struct vkd3d_workgraph_drain_control (retained for lab ABI structs). */
    VkDeviceSize drain_control_scratch_offset;
    VkDeviceSize drain_control_scratch_size;
    uint32_t drain_rounds;
    uint32_t drain_pending;
    bool pool_valid;
    bool pool_ignored_overrides;
    bool pool_execution;
    struct vkd3d_workgraph_pool_admission *pool_admission;
    VkDeviceSize pool_state_scratch_offset;
    VkDeviceSize pool_state_scratch_size;
    VkDeviceSize pool_admit_scratch_offset;
    VkDeviceSize pool_admit_scratch_size;
    uint32_t pool_state_stride;
    uint32_t pool_test_records;
    uint32_t pool_test_stride;
    uint64_t pool_w[MAX_WORKGRAPH_LEVELS][D3D12_WG_POOL_COMPONENT_COUNT];
    uint64_t pool_bound[MAX_WORKGRAPH_LEVELS][D3D12_WG_POOL_COMPONENT_COUNT];
    VkDeviceSize pool_fixed_size;
    VkDeviceSize pool_staging_size;
    VkDeviceSize pool_sink_size;
    VkDeviceSize pool_min_size;
    VkDeviceSize pool_max_size;
    /* amdgpu-wddm fork: struct vkd3d_workgraph_output_guard, the last range of the required scratch memory. */
    VkDeviceSize output_guard_scratch_offset;
    VkDeviceSize output_guard_scratch_size;
    VkDeviceSize payload_ring_size;
    uint32_t packed_limit;
    /* amdgpu-wddm fork, lab flavour: the canary ranges (AMDGPU_WDDM_WG_LIMITS=canary=1), offsets in the backing
     * memory. canary_count is 0 without them. */
    uint32_t canary_count;
    VkDeviceSize canary_offsets[VKD3D_WORKGRAPH_CANARY_COUNT];
    uint32_t multi_input_large_size;
    uint32_t multi_input_groups;
    VkDeviceSize required_scratch_size;

    int32_t *coalesce_dividers_or_amp;
    uint32_t *share_mapping;
    struct d3d12_wg_payload_expander_meta *payload_expander_meta;

    const D3D12_NODE_ID *explicit_entry_points;
    size_t explicit_entry_point_count;

    const D3D12_NODE *explicit_defined_nodes;
    size_t explicit_defined_nodes_count;

    /* A program owns the ordering of its nodes. DXIL metadata and Vulkan
     * shader modules remain shared by the state object. */
    struct vkd3d_shader_library_entry_point *entry_points;
    size_t entry_points_count;
    const struct vkd3d_shader_node_input_data **export_order;
    size_t export_order_count;
    uint32_t *module_indices;

    /* amdgpu-wddm fork: local root arguments table index per slot, after auto-assignment. */
    uint32_t *local_root_table_indices;

    /* amdgpu-wddm fork: recursion depth slots. Slot i < num_nodes is entry point i at recursion depth 0.
     * A node with [NodeMaxRecursionDepth(R)] gets R more slots, for depth 1 to R, from recursion_slot_base.
     * A record of a recursive node goes to the slot of its depth, so that one dispatch of a slot holds
     * records of one depth only, also when the node is reached at different levels of the graph.
     * num_pipelines is the number of slots. */
    unsigned int num_nodes;
    uint32_t *slot_entry;
    uint32_t *slot_depth;
    uint32_t *recursion_slot_base;

    /* amdgpu-wddm fork: the nodes of the graph (entry point indices) in the order of population, which is the
     * node index of GetNodeID and GetNodeIndex. node_in_graph has one entry per entry point. */
    D3D12_WORK_GRAPH_FLAGS flags;
    unsigned int *node_order;
    unsigned int node_order_count;
    bool *node_in_graph;
    struct d3d12_wg_node_broadcast *node_broadcast;
    struct d3d12_wg_node_link *links;
    bool needs_presence_table;
    VkDeviceAddress presence_va;

    /* Variant 1 single-buffered deepest-first scheduler metadata and layout requirements. */
    struct vkd3d_wg_v1_requirements v1_req;
    struct vkd3d_wg_v1_slot_meta *v1_slot_meta;
    struct vkd3d_wg_v1_level_desc v1_level_desc[MAX_WORKGRAPH_LEVELS];
    struct vkd3d_wg_v1_owner_entry *v1_level_owners;
    uint32_t v1_level_owners_count;
    struct vkd3d_wg_v1_reader_entry *v1_owner_readers;
    uint32_t v1_owner_readers_count;
    uint32_t v1_total_occurrences;
};

struct d3d12_wg_state_object_module
{
    VkShaderModule vk_module;
    struct d3d12_root_signature *root_signature;
    struct vkd3d_fused_root_signature_mappings *mappings;
    struct vkd3d_shader_meta meta;
};

struct d3d12_wg_state_object_data
{
    D3D12_STATE_OBJECT_FLAGS flags;
    struct d3d12_wg_state_object_program *programs;
    size_t programs_size;
    size_t programs_count;

    struct d3d12_state_object_association *associations;
    size_t associations_size;
    size_t associations_count;

    struct d3d12_root_signature **subobject_root_signatures;
    size_t subobject_root_signatures_size;
    size_t subobject_root_signatures_count;

    /* Used to finalize compilation later. */
    const struct D3D12_DXIL_LIBRARY_DESC **dxil_libraries;
    size_t dxil_libraries_size;
    size_t dxil_libraries_count;

    /* Map 1:1 with VkShaderModule. */
    struct vkd3d_shader_library_entry_point *entry_points;
    size_t entry_points_size;
    size_t entry_points_count;

    struct vkd3d_shader_library_subobject *subobjects;
    size_t subobjects_size;
    size_t subobjects_count;

    /* amdgpu-wddm fork: node inputs in export order, recorded before the entry points are sorted. */
    const struct vkd3d_shader_node_input_data **export_order;
    size_t export_order_count;
};

static void d3d12_wg_free_links(struct d3d12_wg_state_object_program *program)
{
    size_t i;
    if (!program->links)
        return;
    for (i = 0; i < program->num_nodes; i++)
        vkd3d_free(program->links[i].outputs);
    vkd3d_free(program->links);
    program->links = NULL;
}

static void d3d12_wg_state_object_free_programs(
        struct d3d12_wg_state_object_program *programs, size_t count, struct d3d12_device *device)
{
    const struct vkd3d_vk_device_procs *vk_procs = &device->vk_procs;

    size_t i, j;
    for (i = 0; i < count; i++)
    {
        vkd3d_free((void *)programs[i].name);
        for (j = 0; j < programs[i].num_levels; j++)
        {
            vkd3d_free(programs[i].levels[j].nodes);
            vkd3d_free(programs[i].levels[j].shared_nodes);
        }

        /* amdgpu-wddm fork: num_pipelines is set before the pipelines are allocated, and the creation of a
         * state object can fail between the two. Every other per-slot array is freed without a look at it. */
        for (j = 0; programs[i].pipelines && j < programs[i].num_pipelines; j++)
        {
            VK_CALL(vkDestroyPipeline(device->vk_device, programs[i].pipelines[j].vk_non_entry_pipeline, NULL));
            VK_CALL(vkDestroyPipeline(device->vk_device, programs[i].pipelines[j].vk_cpu_node_entry_pipeline, NULL));
            VK_CALL(vkDestroyPipeline(device->vk_device, programs[i].pipelines[j].vk_static_cpu_node_entry_pipeline, NULL));
            VK_CALL(vkDestroyPipeline(device->vk_device, programs[i].pipelines[j].vk_gpu_node_entry_pipeline, NULL));
            vkd3d_free((void *)programs[i].pipelines[j].name);
        }
        vkd3d_free(programs[i].pipelines);
        vkd3d_free(programs[i].coalesce_dividers_or_amp);
        vkd3d_free(programs[i].share_mapping);
        vkd3d_free(programs[i].payload_expander_meta);
        vkd3d_free(programs[i].pool_admission);
        vkd3d_free(programs[i].entry_points);
        vkd3d_free(programs[i].export_order);
        vkd3d_free(programs[i].module_indices);
        vkd3d_free(programs[i].local_root_table_indices);
        vkd3d_free(programs[i].slot_entry);
        vkd3d_free(programs[i].slot_depth);
        vkd3d_free(programs[i].recursion_slot_base);
        vkd3d_free(programs[i].node_order);
        vkd3d_free(programs[i].node_in_graph);
        vkd3d_free(programs[i].node_broadcast);
        vkd3d_free(programs[i].v1_slot_meta);
        vkd3d_free(programs[i].v1_level_owners);
        vkd3d_free(programs[i].v1_owner_readers);
        d3d12_wg_free_links(&programs[i]);
    }
    vkd3d_free(programs);
}

static void d3d12_wg_state_object_cleanup_data(
        struct d3d12_wg_state_object_data *data, struct d3d12_device *device)
{
    size_t i;

    d3d12_wg_state_object_free_programs(data->programs, data->programs_count, device);

    vkd3d_shader_dxil_free_library_entry_points(data->entry_points, data->entry_points_count);
    vkd3d_shader_dxil_free_library_subobjects(data->subobjects, data->subobjects_count);
    vkd3d_free(data->dxil_libraries);

    for (i = 0; i < data->associations_count; i++)
    {
        if ((data->associations[i].kind == VKD3D_SHADER_SUBOBJECT_KIND_GLOBAL_ROOT_SIGNATURE ||
                data->associations[i].kind == VKD3D_SHADER_SUBOBJECT_KIND_LOCAL_ROOT_SIGNATURE) &&
                data->associations[i].root_signature)
        {
            d3d12_root_signature_dec_ref(data->associations[i].root_signature);
        }

        /* Should only free export if we have deep duplication of associations. */
    }

    for (i = 0; i < data->subobject_root_signatures_count; i++)
        d3d12_root_signature_dec_ref(data->subobject_root_signatures[i]);
    vkd3d_free(data->subobject_root_signatures);

    vkd3d_free(data->associations);
    vkd3d_free(data->export_order);
}

/* amdgpu-wddm fork: a work graph flag of the system D3D12 driver (bc250-win, engine-ddi/work-graphs.cpp), which
 * D3D12 does not define. The DDI gives the driver the final graph (WorkGraphs.md, D3D12DDI_WORK_GRAPH_DESC_0108):
 * every node with its final properties, and the entry points in the order of their entry point indices. The driver
 * passes every node as an explicitly defined node with overrides, and the entry points in that order. With the flag:
 * - the entry points are pEntrypoints, in that order, so that the entry point indices of DispatchGraph, also those
 *   in GPU memory, are the indices of the runtime;
 * - a node that the engine makes an entry point, but that pEntrypoints does not list, is refused;
 * - no local root arguments table index is assigned automatically, because the runtime assigned them;
 * - resolve outputs against the listed nodes only, respecting output names and sparse overrides.
 *   Input renames and changed input sharing are still unsupported. */
#define VKD3D_WORK_GRAPH_FLAG_DDI_ORDER_AMDGPU_WDDM 0x80000000u

static HRESULT d3d12_wg_state_object_parse_subobject(
        struct d3d12_wg_state_object_data *data, struct d3d12_device *device,
        const D3D12_STATE_SUBOBJECT *obj, unsigned int association_priority)
{
    unsigned int i;

    switch (obj->Type)
    {
        case D3D12_STATE_SUBOBJECT_TYPE_WORK_GRAPH:
        {
            const D3D12_WORK_GRAPH_DESC *wg_desc = obj->pDesc;
            struct d3d12_wg_state_object_program *program;

            /* amdgpu-wddm fork: a graph can also have only the listed and explicitly defined nodes. */
            if (wg_desc->Flags & ~(D3D12_WORK_GRAPH_FLAG_INCLUDE_ALL_AVAILABLE_NODES |
                    VKD3D_WORK_GRAPH_FLAG_DDI_ORDER_AMDGPU_WDDM))
            {
                FIXME("Unsupported work graph flags %#x.\n", wg_desc->Flags);
                return E_NOTIMPL;
            }

            /* amdgpu-wddm fork: a graph of the DDI lists every node and every entry point. */
            if ((wg_desc->Flags & VKD3D_WORK_GRAPH_FLAG_DDI_ORDER_AMDGPU_WDDM) &&
                    ((wg_desc->Flags & D3D12_WORK_GRAPH_FLAG_INCLUDE_ALL_AVAILABLE_NODES) ||
                    !wg_desc->NumEntrypoints || !wg_desc->NumExplicitlyDefinedNodes))
            {
                ERR("Work graph %s of the DDI without its entry points and nodes, flags %#x.\n",
                        debugstr_w(wg_desc->ProgramName), wg_desc->Flags);
                return E_INVALIDARG;
            }

            vkd3d_array_reserve((void **)&data->programs, &data->programs_size,
                    data->programs_count + 1, sizeof(*data->programs));
            program = &data->programs[data->programs_count++];
            memset(program, 0, sizeof(*program));

            if (wg_desc->NumEntrypoints != 0)
            {
                program->explicit_entry_points = wg_desc->pEntrypoints;
                program->explicit_entry_point_count = wg_desc->NumEntrypoints;
            }

            if (wg_desc->NumExplicitlyDefinedNodes != 0)
            {
                program->explicit_defined_nodes = wg_desc->pExplicitlyDefinedNodes;
                program->explicit_defined_nodes_count = wg_desc->NumExplicitlyDefinedNodes;
            }

            program->name = vkd3d_wstrdup(wg_desc->ProgramName);
            program->flags = wg_desc->Flags;
            break;
        }

        case D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE:
        case D3D12_STATE_SUBOBJECT_TYPE_LOCAL_ROOT_SIGNATURE:
        {
            /* LOCAL_ROOT_SIGNATURE and GLOBAL_ROOT_SIGNATURE alias. */
            const D3D12_LOCAL_ROOT_SIGNATURE *rs = obj->pDesc;

            /* This is only chosen as default if there is nothing else.
             * Conflicting definitions seem to cause runtime to choose something
             * arbitrary. Just override the low priority default.
             * A high priority default association takes precedence if it exists. */
            vkd3d_array_reserve((void **)&data->associations, &data->associations_size,
                    data->associations_count + 1,
                    sizeof(*data->associations));

            /* Root signatures being exported to NULL takes priority as the default local RS.
             * They do however, take precedence over DXIL exported subobjects ... */
            data->associations[data->associations_count].export = NULL;
            data->associations[data->associations_count].kind =
                    obj->Type == D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE ?
                            VKD3D_SHADER_SUBOBJECT_KIND_GLOBAL_ROOT_SIGNATURE :
                            VKD3D_SHADER_SUBOBJECT_KIND_LOCAL_ROOT_SIGNATURE;
            data->associations[data->associations_count].root_signature =
                    impl_from_ID3D12RootSignature(rs->pLocalRootSignature);
            data->associations[data->associations_count].priority = association_priority;

            /* Hold reference in case we need to duplicate the data structure due to compile defer. */
            if (data->associations[data->associations_count].root_signature)
                d3d12_root_signature_inc_ref(data->associations[data->associations_count].root_signature);
            data->associations_count++;
            break;
        }

        case D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY:
        {
            const D3D12_DXIL_LIBRARY_DESC *lib = obj->pDesc;
            if (vkd3d_shader_dxil_append_library_entry_points_and_subobjects(lib, data->dxil_libraries_count,
                    &data->entry_points, &data->entry_points_size,
                    &data->entry_points_count,
                    &data->subobjects, &data->subobjects_size,
                    &data->subobjects_count) != VKD3D_OK)
            {
                ERR("Failed to parse DXIL library.\n");
                return E_OUTOFMEMORY;
            }
            vkd3d_array_reserve((void**)&data->dxil_libraries, &data->dxil_libraries_size,
                    data->dxil_libraries_count + 1, sizeof(*data->dxil_libraries));
            data->dxil_libraries[data->dxil_libraries_count++] = lib;
            break;
        }

        case D3D12_STATE_SUBOBJECT_TYPE_STATE_OBJECT_CONFIG:
        {
            /* amdgpu-wddm fork: the dependency flags change nothing for an executable work graph. Additions to a
             * work graph state object are not implemented, so a state object that allows them is refused. */
            const D3D12_STATE_OBJECT_CONFIG *config = obj->pDesc;
            enum vkd3d_shader_debug_break_behavior debug_break_behavior;

            if (config->Flags & ~(D3D12_STATE_OBJECT_FLAG_ALLOW_LOCAL_DEPENDENCIES_ON_EXTERNAL_DEFINITIONS |
                    D3D12_STATE_OBJECT_FLAG_ALLOW_EXTERNAL_DEPENDENCIES_ON_LOCAL_DEFINITIONS |
                    D3D12_STATE_OBJECT_FLAG_DEBUG_BREAK_ALWAYS_BREAK |
                    D3D12_STATE_OBJECT_FLAG_DEBUG_BREAK_FORCE_NOP))
            {
                ERR("Unsupported state object flags %#x for a work graph.\n", config->Flags);
                return E_NOTIMPL;
            }
            data->flags |= config->Flags;
            if (!vkd3d_debug_break_behavior_from_state_object_flags(data->flags, &debug_break_behavior))
            {
                WARN("Conflicting debug break flags %#x for a work graph.\n", data->flags);
                return E_INVALIDARG;
            }
            break;
        }

        case D3D12_STATE_SUBOBJECT_TYPE_NODE_MASK:
        {
            /* amdgpu-wddm fork: the device has one node, so a node mask changes nothing. */
            const D3D12_NODE_MASK *mask = obj->pDesc;

            if (mask->NodeMask > 1)
            {
                ERR("Node mask %#x for a work graph on a device with one node.\n", mask->NodeMask);
                return E_INVALIDARG;
            }
            break;
        }

        case D3D12_STATE_SUBOBJECT_TYPE_SUBOBJECT_TO_EXPORTS_ASSOCIATION:
        {
            /* amdgpu-wddm fork: an association to a root signature subobject of the description. The system D3D12
             * driver gives one for each root signature that the runtime associates with an export. */
            const D3D12_SUBOBJECT_TO_EXPORTS_ASSOCIATION *association = obj->pDesc;
            const D3D12_STATE_SUBOBJECT *target = association->pSubobjectToAssociate;
            unsigned int num_associations = max(association->NumExports, 1);
            struct d3d12_state_object_association *entry;
            const D3D12_LOCAL_ROOT_SIGNATURE *rs;

            if (!target || (target->Type != D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE &&
                    target->Type != D3D12_STATE_SUBOBJECT_TYPE_LOCAL_ROOT_SIGNATURE))
            {
                ERR("Association with subobject type %d is not supported for a work graph.\n",
                        target ? (int)target->Type : -1);
                return E_NOTIMPL;
            }

            /* LOCAL_ROOT_SIGNATURE and GLOBAL_ROOT_SIGNATURE alias. */
            rs = target->pDesc;
            if (!vkd3d_array_reserve((void **)&data->associations, &data->associations_size,
                    data->associations_count + num_associations, sizeof(*data->associations)))
                return E_OUTOFMEMORY;

            for (i = 0; i < num_associations; i++)
            {
                entry = &data->associations[data->associations_count++];
                entry->kind = target->Type == D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE ?
                        VKD3D_SHADER_SUBOBJECT_KIND_GLOBAL_ROOT_SIGNATURE :
                        VKD3D_SHADER_SUBOBJECT_KIND_LOCAL_ROOT_SIGNATURE;
                entry->root_signature = impl_from_ID3D12RootSignature(rs->pLocalRootSignature);
                if (entry->root_signature)
                    d3d12_root_signature_inc_ref(entry->root_signature);
                entry->export = association->NumExports ? association->pExports[i] : NULL;
                entry->priority = association->NumExports ?
                        VKD3D_ASSOCIATION_PRIORITY_EXPLICIT : VKD3D_ASSOCIATION_PRIORITY_EXPLICIT_DEFAULT;
            }
            break;
        }

        case D3D12_STATE_SUBOBJECT_TYPE_DXIL_SUBOBJECT_TO_EXPORTS_ASSOCIATION:
        {
            const D3D12_DXIL_SUBOBJECT_TO_EXPORTS_ASSOCIATION *association = obj->pDesc;
            unsigned int num_associations = max(association->NumExports, 1);
            const struct vkd3d_shader_library_subobject *subobject;
            unsigned int root_signature_index = 0;
            for (i = 0; i < data->subobjects_count; i++)
            {
                if (vkd3d_export_strequal(association->SubobjectToAssociate, data->subobjects[i].name))
                    break;

                if (data->subobjects[i].kind == VKD3D_SHADER_SUBOBJECT_KIND_GLOBAL_ROOT_SIGNATURE ||
                        data->subobjects[i].kind == VKD3D_SHADER_SUBOBJECT_KIND_LOCAL_ROOT_SIGNATURE)
                {
                    root_signature_index++;
                }
            }

            if (i == data->subobjects_count)
            {
                ERR("Cannot find subobject %s.\n", debugstr_w(association->SubobjectToAssociate));
                return E_INVALIDARG;
            }

            subobject = &data->subobjects[i];
            vkd3d_array_reserve((void **)&data->associations, &data->associations_size,
                    data->associations_count + num_associations,
                    sizeof(*data->associations));

            for (i = 0; i < num_associations; i++)
            {
                switch (subobject->kind)
                {
                    case VKD3D_SHADER_SUBOBJECT_KIND_GLOBAL_ROOT_SIGNATURE:
                    case VKD3D_SHADER_SUBOBJECT_KIND_LOCAL_ROOT_SIGNATURE:
                        data->associations[data->associations_count].root_signature =
                                data->subobject_root_signatures[root_signature_index];
                        if (data->associations[data->associations_count].root_signature)
                            d3d12_root_signature_inc_ref(data->associations[data->associations_count].root_signature);
                        break;

                    default:
                        ERR("Unexpected type %u for DXIL -> object association.\n", subobject->kind);
                        return E_INVALIDARG;
                }

                data->associations[data->associations_count].kind = subobject->kind;
                data->associations[data->associations_count].export =
                        association->NumExports ? association->pExports[i] : NULL;

                if (association_priority == VKD3D_ASSOCIATION_PRIORITY_DECLARED_STATE_OBJECT &&
                        association->NumExports)
                {
                    data->associations[data->associations_count].priority = VKD3D_ASSOCIATION_PRIORITY_EXPLICIT;
                }
                else if (association_priority == VKD3D_ASSOCIATION_PRIORITY_DECLARED_STATE_OBJECT)
                {
                    data->associations[data->associations_count].priority = VKD3D_ASSOCIATION_PRIORITY_EXPLICIT_DEFAULT;
                }
                else if (association->NumExports)
                {
                    data->associations[data->associations_count].priority =
                            VKD3D_ASSOCIATION_PRIORITY_DXIL_SUBOBJECT_ASSIGNMENT_EXPLICIT;
                }
                else
                {
                    data->associations[data->associations_count].priority =
                            VKD3D_ASSOCIATION_PRIORITY_DXIL_SUBOBJECT_ASSIGNMENT_DEFAULT;
                }

                TRACE("  Export: %s (prio %u)\n",
                        association->NumExports ? debugstr_w(association->pExports[i]) : "NULL",
                        data->associations[data->associations_count].priority);

                data->associations_count++;
            }

            break;
        }

        default:
            FIXME("Unimplemented workgraph subobject type %u.\n", obj->Type);
            return E_NOTIMPL;
    }

    return S_OK;
}

/* Find the end of the family once. Rearrangement pads even the leading holes,
 * so a nonzero NodeID base requires no search per element or speculative ID addition. */
static HRESULT d3d12_wg_resolve_output(const struct d3d12_wg_state_object_data *data,
        const struct vkd3d_shader_node_output_data *output, const D3D12_NODE_OUTPUT_OVERRIDES *override,
        struct d3d12_wg_output_range *range)
{
    const D3D12_NODE_ID *name = override ? override->pNewName : NULL;
    uint32_t first = name ? name->ArrayIndex : output->node_array_index;
    uint32_t size = output->node_array_size ? output->node_array_size : 1;
    const struct vkd3d_shader_node_input_data *input;
    size_t i;

    if (name ? !name->Name : !output->node_id)
        return E_INVALIDARG;

    range->max_records = output->max_records;
    range->shared_owner = UINT32_MAX;
    /* DXIL reflection gives us zero for MaxRecordsSharedWith, without an owner index. */
    range->shared_budget = !output->max_records;
    range->sparse = output->sparse_array || size == UINT32_MAX;
    if (override && override->pAllowSparseNodes)
    {
        range->sparse = !!*override->pAllowSparseNodes;
        if (!range->sparse && size == UINT32_MAX)
            return E_INVALIDARG;
    }

    range->base = range->span = 0;
    for (i = data->entry_points_count; i; i--)
    {
        input = data->entry_points[i - 1].node_input;
        if (!input || (name ? !vkd3d_export_strequal_mixed(name->Name, input->node_id)
                : strcmp(output->node_id, input->node_id)))
            continue;
        if (input->node_array_index >= first)
        {
            if (input->node_array_index >= i)
                return E_INVALIDARG;
            range->base = (uint32_t)(i - 1) - (input->node_array_index - first);
            range->span = min(size, (uint32_t)i - range->base);
        }
        break;
    }
    /* A missing dense target matters only when the producer belongs to this graph. */
    range->missing_tail = !range->sparse && range->span < size;
    return S_OK;
}

static uint32_t d3d12_work_graph_find_node_by_id(
        const struct vkd3d_shader_library_entry_point *entries,
        size_t entry_count, const char *node_id, UINT node_array_index)
{
    size_t i;

    for (i = 0; i < entry_count; i++)
    {
        if (entries[i].node_input &&
                entries[i].node_input->node_array_index == node_array_index &&
                strcmp(entries[i].node_input->node_id, node_id) == 0)
        {
            return (uint32_t)i;
        }
    }

    return UINT32_MAX;
}

static uint32_t d3d12_work_graph_find_node_by_id_wchar(
        const struct vkd3d_shader_library_entry_point *entries,
        size_t entry_count, LPCWSTR node_id, UINT node_array_index)
{
    size_t i;

    for (i = 0; i < entry_count; i++)
    {
        if (entries[i].node_input &&
                entries[i].node_input->node_array_index == node_array_index &&
                vkd3d_export_strequal_mixed(node_id, entries[i].node_input->node_id))
        {
            return (uint32_t)i;
        }
    }

    return UINT32_MAX;
}

static HRESULT d3d12_wg_init_links(const struct d3d12_wg_state_object_data *data,
        struct d3d12_wg_state_object_program *program)
{
    const struct vkd3d_shader_library_entry_point *entry;
    struct d3d12_wg_node_link *link;
    size_t i, j;
    HRESULT hr;

    if (!(program->links = vkd3d_calloc(max(program->num_nodes, 1u), sizeof(*program->links))))
        return E_OUTOFMEMORY;
    if (!(program->node_broadcast = vkd3d_calloc(max(program->num_nodes, 1u), sizeof(*program->node_broadcast))))
        return E_OUTOFMEMORY;

    for (i = 0; i < program->num_nodes; i++)
    {
        link = &program->links[i];
        link->share_input_node = UINT32_MAX;
        entry = &data->entry_points[i];
        if (!entry->node_input)
            continue;
        memcpy(program->node_broadcast[i].grid, entry->node_input->broadcast_grid,
                sizeof(program->node_broadcast[i].grid));
        program->node_broadcast[i].is_upper_bound = entry->node_input->dispatch_grid_is_upper_bound;
        link->is_entry = entry->node_input->is_program_entry;
        link->local_root_arguments_table_index = entry->node_input->local_root_arguments_table_index;
        if (entry->node_input->node_share_input_id && *entry->node_input->node_share_input_id != '\0')
        {
            link->share_input_node = d3d12_work_graph_find_node_by_id(
                    data->entry_points, data->entry_points_count,
                    entry->node_input->node_share_input_id,
                    entry->node_input->node_share_input_array_index);
        }
        if (!entry->node_outputs_count)
            continue;
        if (!(link->outputs = vkd3d_calloc(entry->node_outputs_count, sizeof(*link->outputs))))
            return E_OUTOFMEMORY;
        for (j = 0; j < entry->node_outputs_count; j++)
            if (FAILED(hr = d3d12_wg_resolve_output(data, &entry->node_outputs[j], NULL, &link->outputs[j])))
                return hr;
    }
    return S_OK;
}

static HRESULT d3d12_wg_state_object_program_add_node_to_level(
        struct d3d12_wg_state_object_program *program,
        struct d3d12_wg_state_object_data *data,
        unsigned int entry_point_index,
        unsigned int level,
        bool is_recursing);

static HRESULT d3d12_wg_state_object_program_add_outputs_to_level(
        struct d3d12_wg_state_object_program *program,
        struct d3d12_wg_state_object_data *data,
        unsigned int entry_point_index,
        unsigned int level)
{
    const struct d3d12_wg_output_range *range;
    struct vkd3d_shader_library_entry_point *entry;
    uint32_t node_index;
    unsigned int i, j;
    HRESULT hr;

    entry = &data->entry_points[program->slot_entry[entry_point_index]];

    for (i = 0; i < entry->node_outputs_count; i++)
    {
        range = &program->links[program->slot_entry[entry_point_index]].outputs[i];
        if (range->missing_tail)
            return E_INVALIDARG;
        for (j = 0; j < range->span; j++)
        {
            node_index = range->base + j;
            if (node_index == program->slot_entry[entry_point_index])
                continue;
            if (!program->node_in_graph[node_index])
            {
                if (range->sparse)
                    continue;
                return E_INVALIDARG;
            }

            if (FAILED(hr = d3d12_wg_state_object_program_add_node_to_level(
                    program, data, node_index, level, false)))
            {
                return hr;
            }
        }
    }

    return S_OK;
}

static HRESULT d3d12_wg_state_object_program_add_node_to_level(
        struct d3d12_wg_state_object_program *program,
        struct d3d12_wg_state_object_data *data,
        unsigned int entry_point_index,
        unsigned int level,
        bool is_recursing)
{
    struct vkd3d_shader_library_entry_point *entry;
    struct d3d12_workgraph_level_execution *exec;
    unsigned int i, j;
    HRESULT hr;

    if (level >= MAX_WORKGRAPH_LEVELS)
    {
        /* amdgpu-wddm fork: ERR, because the release flavour removes FIXME lines. */
        ERR("Work graph is deeper than %u nodes.\n", MAX_WORKGRAPH_LEVELS);
        return E_INVALIDARG;
    }

    entry = &data->entry_points[program->slot_entry[entry_point_index]];

    exec = &program->levels[level];
    for (i = 0; i < exec->nodes_count; i++)
        if (exec->nodes[i] == entry_point_index)
            return S_OK;

    if (!vkd3d_array_reserve((void **)&exec->nodes, &exec->nodes_size,
            exec->nodes_count + 1, sizeof(*exec->nodes)))
        return E_OUTOFMEMORY;
    exec->nodes[exec->nodes_count++] = entry_point_index;
    program->num_levels = max(program->num_levels, level + 1);

    if (!is_recursing && program->recursion_slot_base[entry_point_index] != UINT32_MAX)
    {
        /* amdgpu-wddm fork: depth i + 1 of this chain runs from its own slot. */
        for (i = 0; i < entry->node_input->recursion_factor; i++)
        {
            if (FAILED(hr = d3d12_wg_state_object_program_add_node_to_level(
                    program, data, program->recursion_slot_base[entry_point_index] + i,
                    level + 1 + i, true)))
            {
                return hr;
            }
        }
    }

    if (FAILED(hr = d3d12_wg_state_object_program_add_outputs_to_level(program, data, entry_point_index, level + 1)))
        return hr;

    for (i = 0; i < data->entry_points_count; i++)
    {
        /* Fish for shared inputs. */
        const struct vkd3d_shader_node_input_data *candidate = data->entry_points[i].node_input;
        if (!candidate || !program->node_in_graph[i])
            continue;

        if (program->links[i].share_input_node == program->slot_entry[entry_point_index])
        {
            for (j = 0; j < exec->shared_nodes_count; j++)
                if (exec->shared_nodes[j].node_pipeline_index == i)
                    break;

            if (j == exec->shared_nodes_count)
            {
                if (!vkd3d_array_reserve((void **)&exec->shared_nodes, &exec->shared_nodes_size,
                        exec->shared_nodes_count + 1, sizeof(*exec->shared_nodes)))
                    return E_OUTOFMEMORY;
                exec->shared_nodes[exec->shared_nodes_count].node_pipeline_index = i;
                exec->shared_nodes[exec->shared_nodes_count].node_payload_index = entry_point_index;
                exec->shared_nodes_count++;

                /* A shared input node may also have its own outputs. */
                if (FAILED(hr = d3d12_wg_state_object_program_add_outputs_to_level(program, data, i, level + 1)))
                    return hr;
            }
        }
    }

    return S_OK;
}

static int entry_point_compare_func(const void *a_, const void *b_)
{
    const struct vkd3d_shader_library_entry_point *a = a_;
    const struct vkd3d_shader_library_entry_point *b = b_;
    const char *a_name, *b_name;
    uint32_t a_index;
    uint32_t b_index;
    int sort_key;

    a_name = (a->node_input && a->node_input->node_id) ? a->node_input->node_id : "";
    b_name = (b->node_input && b->node_input->node_id) ? b->node_input->node_id : "";
    a_index = a->node_input ? a->node_input->node_array_index : 0;
    b_index = b->node_input ? b->node_input->node_array_index : 0;

    sort_key = strcmp(a_name, b_name);
    if (sort_key != 0)
        return sort_key;
    else if (a_index != b_index)
        return a_index < b_index ? -1 : 1;
    else
        return 0;
}

/* amdgpu-wddm fork: the export order. The libraries are in subobject order, and the node shaders of one library are
 * in the order of its RDAT function table. The entry points of a library come in dx.entryPoints order, which DXC
 * sorts by name. */
struct d3d12_wg_export_rank
{
    const struct vkd3d_shader_library_entry_point *entry;
    size_t position;
};

static int d3d12_wg_export_rank_compare(const void *a_, const void *b_)
{
    const struct d3d12_wg_export_rank *a = a_;
    const struct d3d12_wg_export_rank *b = b_;

    if (a->entry->identifier != b->entry->identifier)
        return a->entry->identifier < b->entry->identifier ? -1 : 1;
    if (a->entry->export_index != b->entry->export_index)
        return a->entry->export_index < b->entry->export_index ? -1 : 1;
    if (a->position != b->position)
        return a->position < b->position ? -1 : 1;
    return 0;
}

static HRESULT d3d12_wg_state_object_rearrange_entry_points(struct d3d12_wg_state_object_data *data)
{
    struct d3d12_wg_export_rank *ranks;
    struct vkd3d_shader_library_entry_point *new_entries;
    const struct vkd3d_shader_library_entry_point *entry;
    const struct vkd3d_shader_library_entry_point *next;
    uint64_t padded_entry_points = 0;
    size_t padded_entry_offset = 0;
    size_t i;

    /* amdgpu-wddm fork: the sort loses the export order, which the default local root
     * arguments table indices need (WorkGraphs.md, D3D12_WORK_GRAPH_DESC). */
    if (!(data->export_order = vkd3d_calloc(max(data->entry_points_count, 1), sizeof(*data->export_order))))
        return E_OUTOFMEMORY;
    if (!(ranks = vkd3d_calloc(max(data->entry_points_count, 1), sizeof(*ranks))))
        return E_OUTOFMEMORY;
    for (i = 0; i < data->entry_points_count; i++)
    {
        ranks[i].entry = &data->entry_points[i];
        ranks[i].position = i;
    }
    qsort(ranks, data->entry_points_count, sizeof(*ranks), d3d12_wg_export_rank_compare);
    for (i = 0; i < data->entry_points_count; i++)
        if (ranks[i].entry->node_input)
            data->export_order[data->export_order_count++] = ranks[i].entry->node_input;
    vkd3d_free(ranks);

    /* Rearrange and figure out how large unbounded arrays are, and place arrayed entry points
     * in order so that we can index linearly. */
    qsort(data->entry_points, data->entry_points_count, sizeof(*data->entry_points), entry_point_compare_func);

    for (i = 0; i < data->entry_points_count; i++)
    {
        if (i + 1 == data->entry_points_count)
        {
            if (data->entry_points[i].node_input)
                padded_entry_points += (uint64_t)data->entry_points[i].node_input->node_array_index + 1;
        }
        else
        {
            entry = &data->entry_points[i];
            next = &data->entry_points[i + 1];

            if (entry->node_input && next->node_input)
            {
                if (strcmp(entry->node_input->node_id, next->node_input->node_id) != 0)
                    padded_entry_points += (uint64_t)entry->node_input->node_array_index + 1;
                else if (entry->node_input->node_array_index == next->node_input->node_array_index)
                    return E_INVALIDARG;
            }
        }
    }

    if (padded_entry_points > 0xffffff || padded_entry_points > SIZE_MAX / sizeof(*new_entries))
        return E_INVALIDARG;

    /* Non-node exports must not cancel out leading holes. */
    if (padded_entry_points == data->entry_points_count && data->export_order_count == data->entry_points_count)
        return S_OK;

    if (!(new_entries = vkd3d_malloc(sizeof(*new_entries) * (size_t)padded_entry_points)))
        return E_OUTOFMEMORY;

    for (i = 0; i < data->entry_points_count; i++)
    {
        const struct vkd3d_shader_node_input_data *node_input = data->entry_points[i].node_input;
        const struct vkd3d_shader_node_input_data *prev_input = NULL;
        size_t pad_count = 0;

        if (!node_input)
            continue;

        if (padded_entry_offset)
            prev_input = new_entries[padded_entry_offset - 1].node_input;

        if (!prev_input || strcmp(node_input->node_id, prev_input->node_id) != 0)
            pad_count = node_input->node_array_index;
        else
            pad_count = node_input->node_array_index - prev_input->node_array_index - 1;

        if (pad_count)
        {
            memset(&new_entries[padded_entry_offset], 0, pad_count * sizeof(*new_entries));
            padded_entry_offset += pad_count;
        }

        new_entries[padded_entry_offset++] = data->entry_points[i];
        memset(&data->entry_points[i], 0, sizeof(data->entry_points[i]));
    }

    assert(padded_entry_offset == padded_entry_points);

    /* The program view borrows all DXIL metadata from the source entries. */
    vkd3d_free(data->entry_points);
    data->entry_points = new_entries;
    data->entry_points_count = (size_t)padded_entry_points;
    data->entry_points_size = (size_t)padded_entry_points;

    return S_OK;
}

static bool d3d12_wg_same_node_id(const struct vkd3d_shader_node_input_data *a,
        const struct vkd3d_shader_node_input_data *b)
{
    return a && b && a->node_array_index == b->node_array_index && !strcmp(a->node_id, b->node_id);
}

static HRESULT d3d12_wg_state_object_init_program_view(
        const struct d3d12_wg_state_object_data *source,
        struct d3d12_wg_state_object_program *program)
{
    const bool ddi = !!(program->flags & VKD3D_WORK_GRAPH_FLAG_DDI_ORDER_AMDGPU_WDDM);
    struct d3d12_wg_state_object_data view = *source;
    uint32_t *module_indices = NULL;
    uint32_t *chosen = NULL;
    size_t count = ddi ? program->explicit_defined_nodes_count : source->entry_points_count;
    size_t i, j, selected;
    HRESULT hr;

    if (!count || source->entry_points_count > UINT32_MAX ||
            (program->explicit_defined_nodes_count && !program->explicit_defined_nodes) ||
            (!ddi && count > SIZE_MAX / sizeof(*chosen)))
        return E_INVALIDARG;

    view.entry_points = vkd3d_calloc(count, sizeof(*view.entry_points));
    if (!view.entry_points)
        return E_OUTOFMEMORY;
    view.entry_points_count = count;
    view.entry_points_size = count;
    view.export_order = NULL;
    view.export_order_count = 0;

    if (ddi)
    {
        for (i = 0; i < count; i++)
        {
            const D3D12_NODE *node = &program->explicit_defined_nodes[i];
            if (node->NodeType != D3D12_NODE_TYPE_SHADER || !node->Shader.Shader)
            {
                hr = E_INVALIDARG;
                goto fail;
            }
            selected = SIZE_MAX;
            for (j = 0; j < source->entry_points_count; j++)
            {
                if (!vkd3d_export_equal(node->Shader.Shader, &source->entry_points[j]))
                    continue;
                if (selected != SIZE_MAX)
                {
                    hr = E_INVALIDARG;
                    goto fail;
                }
                selected = j;
            }
            if (selected == SIZE_MAX || !source->entry_points[selected].node_input)
            {
                hr = E_INVALIDARG;
                goto fail;
            }
            for (j = 0; j < i; j++)
                if (view.entry_points[j].node_input == source->entry_points[selected].node_input)
                {
                    hr = E_INVALIDARG;
                    goto fail;
                }
            view.entry_points[i] = source->entry_points[selected];
        }
    }
    else
    {
        /* Explicit public nodes take precedence over other exports with the
         * same NodeID. Keep all unambiguous exports available for entrypoint
         * and output traversal, but choose the explicit shader per program. */
        if (program->explicit_defined_nodes_count)
        {
            if (!(chosen = vkd3d_malloc(count * sizeof(*chosen))))
            {
                hr = E_OUTOFMEMORY;
                goto fail;
            }
            for (i = 0; i < count; i++)
                chosen[i] = UINT32_MAX;

            for (i = 0; i < program->explicit_defined_nodes_count; i++)
            {
                const D3D12_NODE *node = &program->explicit_defined_nodes[i];
                const struct vkd3d_shader_node_input_data *input;
                if (node->NodeType != D3D12_NODE_TYPE_SHADER || !node->Shader.Shader)
                {
                    hr = E_INVALIDARG;
                    goto fail;
                }
                selected = SIZE_MAX;
                for (j = 0; j < count; j++)
                {
                    if (!vkd3d_export_equal(node->Shader.Shader, &source->entry_points[j]))
                        continue;
                    if (selected != SIZE_MAX)
                    {
                        hr = E_INVALIDARG;
                        goto fail;
                    }
                    selected = j;
                }
                if (selected == SIZE_MAX || !(input = source->entry_points[selected].node_input))
                {
                    hr = E_INVALIDARG;
                    goto fail;
                }
                for (j = 0; j < count; j++)
                {
                    const struct vkd3d_shader_node_input_data *candidate = source->entry_points[j].node_input;
                    if (!d3d12_wg_same_node_id(candidate, input))
                        continue;
                    if (chosen[j] != UINT32_MAX && chosen[j] != (uint32_t)selected)
                    {
                        hr = E_INVALIDARG;
                        goto fail;
                    }
                    chosen[j] = (uint32_t)selected;
                }
            }
        }

        view.entry_points_count = 0;
        for (i = 0; i < count; i++)
        {
            if (chosen && chosen[i] != UINT32_MAX && chosen[i] != (uint32_t)i)
                continue;
            if (!chosen || chosen[i] == UINT32_MAX)
            {
                /* An implicit duplicate may not belong to this graph at all.
                 * Retain the first export in library/function order. The
                 * public INCLUDE_ALL flag selects this first export. */
                for (j = 0; j < count; j++)
                {
                    struct d3d12_wg_export_rank candidate = { &source->entry_points[j], j };
                    struct d3d12_wg_export_rank current = { &source->entry_points[i], i };
                    if (j != i && d3d12_wg_same_node_id(source->entry_points[i].node_input,
                            source->entry_points[j].node_input) &&
                            d3d12_wg_export_rank_compare(&candidate, &current) < 0)
                        break;
                }
                if (j != count)
                    continue;
            }
            view.entry_points[view.entry_points_count++] = source->entry_points[i];
        }
        view.entry_points_size = view.entry_points_count;
        vkd3d_free(chosen);
        chosen = NULL;
    }

    if (FAILED(hr = d3d12_wg_state_object_rearrange_entry_points(&view)))
        goto fail;

    if (!(module_indices = vkd3d_malloc(view.entry_points_count * sizeof(*module_indices))))
    {
        hr = E_OUTOFMEMORY;
        goto fail;
    }
    for (i = 0; i < view.entry_points_count; i++)
    {
        const struct vkd3d_shader_node_input_data *input = view.entry_points[i].node_input;
        module_indices[i] = UINT32_MAX;
        if (!input)
            continue;
        for (j = 0; j < source->entry_points_count; j++)
            if (source->entry_points[j].node_input == input)
                break;
        if (j == source->entry_points_count)
        {
            hr = E_INVALIDARG;
            goto fail;
        }
        module_indices[i] = (uint32_t)j;
    }

    program->entry_points = view.entry_points;
    program->entry_points_count = view.entry_points_count;
    program->export_order = view.export_order;
    program->export_order_count = view.export_order_count;
    program->module_indices = module_indices;
    return S_OK;

fail:
    vkd3d_free(chosen);
    vkd3d_free(module_indices);
    vkd3d_free(view.export_order);
    vkd3d_free(view.entry_points);
    return hr;
}

static void d3d12_wg_state_object_program_data_view(
        const struct d3d12_wg_state_object_data *source,
        const struct d3d12_wg_state_object_program *program,
        struct d3d12_wg_state_object_data *view)
{
    *view = *source;
    view->entry_points = program->entry_points;
    view->entry_points_count = program->entry_points_count;
    view->entry_points_size = program->entry_points_count;
    view->export_order = program->export_order;
    view->export_order_count = program->export_order_count;
}

static const struct vkd3d_shader_library_entry_point *
d3d12_wg_state_object_find_exported_entry_point(
        struct d3d12_wg_state_object_data *data, LPCWSTR shader)
{
    size_t i;
    for (i = 0; i < data->entry_points_count; i++)
        if (vkd3d_export_equal(shader, &data->entry_points[i]))
            return &data->entry_points[i];
    return NULL;
}

/* amdgpu-wddm fork: the node ID of an override against the ID that the shader declares. */
static bool d3d12_wg_node_id_equal(const D3D12_NODE_ID *id, const char *name, uint32_t array_index)
{
    return name && *name && id->Name && vkd3d_export_strequal_mixed(id->Name, name) &&
            id->ArrayIndex == array_index;
}

/* Input renaming must still match the original shader in the DDI path. */
static HRESULT d3d12_wg_state_object_check_ddi_overrides(const struct vkd3d_shader_library_entry_point *entry,
        const D3D12_NODE_ID *new_name)
{
    const struct vkd3d_shader_node_input_data *input = entry->node_input;

    if (new_name && !d3d12_wg_node_id_equal(new_name, input->node_id, input->node_array_index))
    {
        ERR("Node %s[%u] is renamed to %s[%u], which is not implemented.\n", input->node_id,
                input->node_array_index, debugstr_w(new_name->Name), new_name->ArrayIndex);
        return E_NOTIMPL;
    }

    return S_OK;
}

static HRESULT d3d12_wg_apply_share_input_override(const struct d3d12_wg_state_object_data *data,
        uint32_t self_index, struct d3d12_wg_node_link *link,
        const D3D12_NODE_ID *share_input_of, bool ddi)
{
    uint32_t target;

    if (!share_input_of)
    {
        /* DDI supplies the final sharing state for every node: NULL clears any shader declaration.
         * Direct API leaves the shader declaration intact when pShareInputOf is NULL. */
        if (ddi)
            link->share_input_node = UINT32_MAX;
        return S_OK;
    }

    if (!share_input_of->Name || !*share_input_of->Name)
    {
        link->share_input_node = UINT32_MAX;
        return S_OK;
    }

    target = d3d12_work_graph_find_node_by_id_wchar(data->entry_points, data->entry_points_count,
            share_input_of->Name, share_input_of->ArrayIndex);
    if (target == UINT32_MAX || target == self_index)
        return E_INVALIDARG;

    link->share_input_node = target;
    return S_OK;
}

static HRESULT d3d12_wg_apply_output_overrides(const struct d3d12_wg_state_object_data *data,
        const struct vkd3d_shader_library_entry_point *entry, struct d3d12_wg_node_link *link,
        UINT count, const D3D12_NODE_OUTPUT_OVERRIDES *overrides)
{
    struct d3d12_wg_output_range *range;
    const D3D12_NODE_OUTPUT_OVERRIDES *o;
    HRESULT hr;
    UINT i, owner;

    if (count > entry->node_outputs_count || (count && !overrides))
        return E_INVALIDARG;
    for (i = 0; i < count; i++)
    {
        o = &overrides[i];
        if (o->OutputIndex >= entry->node_outputs_count || (o->pMaxRecords && o->pMaxRecordsSharedWithOutputIndex))
            return E_INVALIDARG;
        range = &link->outputs[o->OutputIndex];
        if (range->overridden)
            return E_INVALIDARG;
        if (FAILED(hr = d3d12_wg_resolve_output(data, &entry->node_outputs[o->OutputIndex], o, range)))
            return hr;
        range->overridden = true;
        if (o->pMaxRecords)
        {
            range->max_records = *o->pMaxRecords;
            range->shared_budget = false;
            range->shared_owner = UINT32_MAX;
        }
        else if (o->pMaxRecordsSharedWithOutputIndex)
        {
            range->shared_budget = true;
            range->shared_owner = *o->pMaxRecordsSharedWithOutputIndex;
        }
    }

    /* A shared budget must refer directly to a private budget. Resolve it only
     * after the owner has received its final MaxRecords, in either array order. */
    for (i = 0; i < count; i++)
    {
        o = &overrides[i];
        if (!o->pMaxRecordsSharedWithOutputIndex)
            continue;
        owner = *o->pMaxRecordsSharedWithOutputIndex;
        if (owner >= entry->node_outputs_count || link->outputs[owner].shared_budget)
            return E_INVALIDARG;
        link->outputs[o->OutputIndex].max_records = link->outputs[owner].max_records;
        link->outputs[o->OutputIndex].shared_owner = owner;
    }
    return S_OK;
}

static bool d3d12_wg_validate_broadcast_grid(const UINT grid[3])
{
    if (!grid[0] || !grid[1] || !grid[2])
        return false;
    if (grid[0] > UINT16_MAX || grid[1] > UINT16_MAX || grid[2] > UINT16_MAX)
        return false;
    return (uint64_t)grid[0] * grid[1] * grid[2] <= 0xffffffull;
}

static HRESULT d3d12_wg_state_object_apply_node_overrides(
        struct d3d12_wg_state_object_data *data,
        struct d3d12_wg_state_object_program *program)
{
    const bool ddi = !!(program->flags & VKD3D_WORK_GRAPH_FLAG_DDI_ORDER_AMDGPU_WDDM);
    const struct vkd3d_shader_library_entry_point *entry;
    HRESULT hr;
    size_t i;

    for (i = 0; i < program->explicit_defined_nodes_count; i++)
    {
        struct d3d12_wg_node_link *link;
        const D3D12_SHADER_NODE *shader_node;
        const D3D12_NODE *node;

        node = &program->explicit_defined_nodes[i];
        if (node->NodeType != D3D12_NODE_TYPE_SHADER)
        {
            /* Not supported in current workgraph spec. Would be app error to try this. */
            WARN("Attempting to use non-supported D3D12_NODE_TYPE_PROGRAM.\n");
            return E_INVALIDARG;
        }

        shader_node = &node->Shader;

        TRACE("Adding overrides for export %s.\n", debugstr_w(shader_node->Shader));

        entry = d3d12_wg_state_object_find_exported_entry_point(data, shader_node->Shader);
        if (!entry)
        {
            FIXME("Could not find shader with export name %s.\n", debugstr_w(shader_node->Shader));
            return E_INVALIDARG;
        }

        if (!entry->node_input)
        {
            FIXME("Override node does not have a node input structure associated with it.\n");
            return E_INVALIDARG;
        }

        link = &program->links[entry - data->entry_points];
        switch (shader_node->OverridesType)
        {
            case D3D12_NODE_OVERRIDES_TYPE_BROADCASTING_LAUNCH:
            {
                const D3D12_BROADCASTING_LAUNCH_OVERRIDES *override = shader_node->pBroadcastingLaunchOverrides;
                struct d3d12_wg_node_broadcast *broadcast = &program->node_broadcast[entry - data->entry_points];
                if (FAILED(hr = d3d12_wg_apply_output_overrides(data, entry, link,
                        override->NumOutputOverrides, override->pOutputOverrides)))
                    return hr;
                if (ddi)
                {
                    if (FAILED(hr = d3d12_wg_state_object_check_ddi_overrides(entry, override->pNewName)))
                        return hr;
                }
                else
                {
                    if (override->pNewName)
                    {
                        program->pool_ignored_overrides = true;
                        FIXME("NameView overrides not supported yet.\n");
                    }
                }
                if (FAILED(hr = d3d12_wg_apply_share_input_override(data, entry - data->entry_points, link,
                        override->pShareInputOf, ddi)))
                    return hr;

                if (override->pDispatchGrid && override->pMaxDispatchGrid)
                {
                    ERR("Both dispatch grid and max dispatch grid overrides on export %s.\n",
                            debugstr_w(shader_node->Shader));
                    return E_INVALIDARG;
                }

                if (override->pDispatchGrid)
                {
                    if (entry->node_input->dispatch_grid_is_upper_bound)
                    {
                        ERR("Fixed dispatch grid override on dynamic-grid export %s.\n",
                                debugstr_w(shader_node->Shader));
                        return E_INVALIDARG;
                    }
                    if (!d3d12_wg_validate_broadcast_grid(override->pDispatchGrid))
                    {
                        ERR("Invalid fixed dispatch grid [%u, %u, %u] on export %s.\n",
                                override->pDispatchGrid[0], override->pDispatchGrid[1],
                                override->pDispatchGrid[2], debugstr_w(shader_node->Shader));
                        return E_INVALIDARG;
                    }
                    memcpy(broadcast->grid, override->pDispatchGrid, sizeof(UINT) * 3);
                    broadcast->is_upper_bound = false;
                    TRACE("Overriding export %s dispatch grid [%u, %u, %u]\n",
                            debugstr_w(shader_node->Shader),
                            broadcast->grid[0],
                            broadcast->grid[1],
                            broadcast->grid[2]);
                }

                if (override->pMaxDispatchGrid)
                {
                    if (!entry->node_input->dispatch_grid_is_upper_bound)
                    {
                        ERR("Max dispatch grid override on fixed-grid export %s.\n",
                                debugstr_w(shader_node->Shader));
                        return E_INVALIDARG;
                    }
                    if (!d3d12_wg_validate_broadcast_grid(override->pMaxDispatchGrid))
                    {
                        ERR("Invalid max dispatch grid [%u, %u, %u] on export %s.\n",
                                override->pMaxDispatchGrid[0], override->pMaxDispatchGrid[1],
                                override->pMaxDispatchGrid[2], debugstr_w(shader_node->Shader));
                        return E_INVALIDARG;
                    }
                    memcpy(broadcast->grid, override->pMaxDispatchGrid, sizeof(UINT) * 3);
                    broadcast->is_upper_bound = true;
                    TRACE("Overriding export %s max dispatch grid [%u, %u, %u]\n",
                            debugstr_w(shader_node->Shader),
                            broadcast->grid[0],
                            broadcast->grid[1],
                            broadcast->grid[2]);
                }

                if (override->pProgramEntry)
                {
                    link->is_entry = !!*override->pProgramEntry;
                    TRACE("Overriding export %s IsProgramEntry %u\n",
                            debugstr_w(shader_node->Shader), link->is_entry);
                }

                if (override->pLocalRootArgumentsTableIndex)
                {
                    link->local_root_arguments_table_index = *override->pLocalRootArgumentsTableIndex;
                    TRACE("Overriding export %s LocalRootArgumentsTableIndex %u\n",
                            debugstr_w(shader_node->Shader), link->local_root_arguments_table_index);
                }

                break;
            }

            /* These three are exactly the same.
             * It's a union of pointers, so should be no issue. */
            case D3D12_NODE_OVERRIDES_TYPE_COALESCING_LAUNCH:
            case D3D12_NODE_OVERRIDES_TYPE_THREAD_LAUNCH:
            case D3D12_NODE_OVERRIDES_TYPE_COMMON_COMPUTE:
            {
                const D3D12_COALESCING_LAUNCH_OVERRIDES *override = shader_node->pCoalescingLaunchOverrides;
                if (FAILED(hr = d3d12_wg_apply_output_overrides(data, entry, link,
                        override->NumOutputOverrides, override->pOutputOverrides)))
                    return hr;
                if (ddi)
                {
                    if (FAILED(hr = d3d12_wg_state_object_check_ddi_overrides(entry, override->pNewName)))
                        return hr;
                }
                else
                {
                    if (override->pNewName)
                    {
                        program->pool_ignored_overrides = true;
                        FIXME("NameView overrides not supported yet.\n");
                    }
                }
                if (FAILED(hr = d3d12_wg_apply_share_input_override(data, entry - data->entry_points, link,
                        override->pShareInputOf, ddi)))
                    return hr;

                if (override->pProgramEntry)
                {
                    link->is_entry = !!*override->pProgramEntry;
                    TRACE("Overriding export %s IsProgramEntry %u\n",
                            debugstr_w(shader_node->Shader), link->is_entry);
                }

                if (override->pLocalRootArgumentsTableIndex)
                {
                    link->local_root_arguments_table_index = *override->pLocalRootArgumentsTableIndex;
                    TRACE("Overriding export %s LocalRootArgumentsTableIndex %u\n",
                            debugstr_w(shader_node->Shader), link->local_root_arguments_table_index);
                }

                break;
            }

            case D3D12_NODE_OVERRIDES_TYPE_NONE:
                break;

            default:
                FIXME("Unrecognized node override type %u.\n", shader_node->OverridesType);
                return E_INVALIDARG;
        }
    }

    return S_OK;
}

/* amdgpu-wddm fork: see the recursion depth slots in struct d3d12_wg_state_object_program. */
static HRESULT d3d12_wg_state_object_program_init_slots(
        struct d3d12_wg_state_object_program *program,
        const struct d3d12_wg_state_object_data *data)
{
    unsigned int num_slots, slot, depth;
    uint64_t total;
    uint32_t factor;
    size_t i;

    /* A graph has at most 0xffffff node slots, recursion depths included, and a chain of at most 32 nodes
     * (WorkGraphs.md, Node count limits). Reject other values before the slot arrays are sized from them. */
    total = data->entry_points_count;
    for (i = 0; i < data->entry_points_count; i++)
    {
        if (!data->entry_points[i].node_input)
            continue;
        factor = data->entry_points[i].node_input->recursion_factor;
        if (factor > MAX_WORKGRAPH_LEVELS)
        {
            ERR("Node recursion depth %u is above %u.\n", factor, MAX_WORKGRAPH_LEVELS);
            return E_INVALIDARG;
        }
        total += factor;
    }
    if (total > 0xffffff)
    {
        ERR("Work graph has %"PRIu64" node slots, more than 0xffffff.\n", total);
        return E_INVALIDARG;
    }
    num_slots = total;

    program->num_nodes = data->entry_points_count;
    program->num_pipelines = num_slots;
    program->slot_entry = vkd3d_malloc(max(num_slots, 1) * sizeof(*program->slot_entry));
    program->slot_depth = vkd3d_malloc(max(num_slots, 1) * sizeof(*program->slot_depth));
    program->recursion_slot_base = vkd3d_malloc(max(data->entry_points_count, 1) *
            sizeof(*program->recursion_slot_base));
    if (d3d12_wg_fault_injected("slots", UINT_MAX))
    {
        vkd3d_free(program->slot_depth);
        program->slot_depth = NULL;
    }
    if (!program->slot_entry || !program->slot_depth || !program->recursion_slot_base)
        return E_OUTOFMEMORY;

    for (i = 0; i < data->entry_points_count; i++)
    {
        program->slot_entry[i] = i;
        program->slot_depth[i] = 0;
        program->recursion_slot_base[i] = UINT32_MAX;
    }

    slot = data->entry_points_count;
    for (i = 0; i < data->entry_points_count; i++)
    {
        factor = data->entry_points[i].node_input ? data->entry_points[i].node_input->recursion_factor : 0;
        if (!factor)
            continue;

        program->recursion_slot_base[i] = slot;
        for (depth = 1; depth <= factor; depth++, slot++)
        {
            program->slot_entry[slot] = i;
            program->slot_depth[slot] = depth;
        }
    }

    return S_OK;
}

/* amdgpu-wddm fork: the slot that holds the records of entry point entry_index at recursion depth depth. */
static uint32_t d3d12_wg_state_object_program_depth_slot(
        const struct d3d12_wg_state_object_program *program, uint32_t entry_index, uint32_t depth)
{
    return depth ? program->recursion_slot_base[entry_index] + depth - 1 : entry_index;
}

/* amdgpu-wddm fork: graph population (WorkGraphs.md, D3D12_WORK_GRAPH_DESC). The order in which the nodes are
 * added is the node order of GetNodeID and GetNodeIndex, and the entry points keep it. A node is added once. */
static void d3d12_wg_state_object_population_add(struct d3d12_wg_state_object_program *program,
        unsigned int entry_index)
{
    if (program->node_in_graph[entry_index])
        return;

    program->node_in_graph[entry_index] = true;
    program->node_order[program->node_order_count++] = entry_index;
}

/* Adds the node, then its outputs, depth first, in the order the shader declares them. An array output adds
 * its elements in index order; a sparse array can have missing elements. The outputs of a node are added only
 * once, also when the node was in the graph before (an explicitly defined node that is not an entry point). */
static HRESULT d3d12_wg_state_object_population_expand(const struct d3d12_wg_state_object_data *data,
        struct d3d12_wg_state_object_program *program, bool *expanded, unsigned int entry_index)
{
    const struct vkd3d_shader_library_entry_point *entry = &data->entry_points[entry_index];
    const struct d3d12_wg_output_range *range;
    uint32_t node_index;
    HRESULT hr;
    size_t i, j;

    d3d12_wg_state_object_population_add(program, entry_index);
    if (expanded[entry_index])
        return S_OK;
    expanded[entry_index] = true;

    for (i = 0; i < entry->node_outputs_count; i++)
    {
        range = &program->links[entry_index].outputs[i];
        if (range->missing_tail)
            return E_INVALIDARG;
        for (j = 0; j < range->span; j++)
        {
            node_index = range->base + j;
            if (!data->entry_points[node_index].node_input)
            {
                if (range->sparse)
                    continue;
                return E_INVALIDARG;
            }

            if (FAILED(hr = d3d12_wg_state_object_population_expand(data, program, expanded, node_index)))
                return hr;
        }
    }

    return S_OK;
}

static bool d3d12_wg_state_object_program_node_in_levels(const struct d3d12_wg_state_object_program *program,
        unsigned int entry_index)
{
    unsigned int i, j;

    for (i = 0; i < program->num_levels; i++)
    {
        for (j = 0; j < program->levels[i].nodes_count; j++)
            if (program->slot_entry[program->levels[i].nodes[j]] == entry_index)
                return true;
        for (j = 0; j < program->levels[i].shared_nodes_count; j++)
            if (program->levels[i].shared_nodes[j].node_pipeline_index == entry_index)
                return true;
    }

    return false;
}

/* amdgpu-wddm fork: the nodes are added first from pExplicitlyDefinedNodes, then from pEntrypoints, then with
 * D3D12_WORK_GRAPH_FLAG_INCLUDE_ALL_AVAILABLE_NODES from every node shader in export order. An explicitly defined
 * node adds its outputs only if it is an entry point. The entry points are the listed nodes, the nodes that are
 * entry points in the shader or in an override, and the nodes that no other node in the graph writes to. Without
 * the flag, such an unwritten node must be a listed node or an entry point. The levels are then built from the
 * entry points in the node order. */
static HRESULT d3d12_wg_state_object_populate_program(struct d3d12_wg_state_object_data *data,
        struct d3d12_wg_state_object_program *program)
{
    const struct vkd3d_shader_node_input_data *node_input;
    const struct vkd3d_shader_library_entry_point *defined;
    size_t count = data->entry_points_count;
    const bool ddi = !!(program->flags & VKD3D_WORK_GRAPH_FLAG_DDI_ORDER_AMDGPU_WDDM);
    const struct d3d12_wg_output_range *range;
    bool *expanded = NULL, *listed = NULL;
    unsigned int *share_counts = NULL;
    uint32_t node_index;
    bool *written = NULL;
    unsigned int entry;
    HRESULT hr = S_OK;
    size_t i, j, k;

    program->node_order = vkd3d_calloc(max(count, 1), sizeof(*program->node_order));
    program->node_in_graph = vkd3d_calloc(max(count, 1), sizeof(*program->node_in_graph));
    expanded = vkd3d_calloc(max(count, 1), sizeof(*expanded));
    listed = vkd3d_calloc(max(count, 1), sizeof(*listed));
    written = vkd3d_calloc(max(count, 1), sizeof(*written));
    share_counts = vkd3d_calloc(max(count, 1), sizeof(*share_counts));
    if (!program->node_order || !program->node_in_graph || !expanded || !listed || !written || !share_counts)
    {
        hr = E_OUTOFMEMORY;
        goto out;
    }

    for (i = 0; i < program->explicit_defined_nodes_count; i++)
    {
        /* d3d12_wg_state_object_apply_node_overrides() checked the node type and the export. */
        defined = d3d12_wg_state_object_find_exported_entry_point(data,
                program->explicit_defined_nodes[i].Shader.Shader);
        entry = defined - data->entry_points;
        if (!ddi && program->links[entry].is_entry)
            hr = d3d12_wg_state_object_population_expand(data, program, expanded, entry);
        else
            d3d12_wg_state_object_population_add(program, entry);
        if (FAILED(hr))
            goto out;
    }

    for (i = 0; i < program->explicit_entry_point_count; i++)
    {
        node_index = d3d12_work_graph_find_node_by_id_wchar(data->entry_points, data->entry_points_count,
                program->explicit_entry_points[i].Name, program->explicit_entry_points[i].ArrayIndex);
        if (node_index == UINT32_MAX)
        {
            WARN("Couldn't find node index for %s[%u].\n", debugstr_w(program->explicit_entry_points[i].Name),
                    program->explicit_entry_points[i].ArrayIndex);
            hr = E_INVALIDARG;
            goto out;
        }

        /* DDI supplies final membership. Do not pull a sparse target back in
         * from another program just because both use the same DXIL library. */
        if (ddi && !program->node_in_graph[node_index])
        {
            hr = E_INVALIDARG;
            goto out;
        }
        listed[node_index] = true;
        if (!ddi && FAILED(hr = d3d12_wg_state_object_population_expand(data, program, expanded, node_index)))
            goto out;
    }

    if (program->flags & D3D12_WORK_GRAPH_FLAG_INCLUDE_ALL_AVAILABLE_NODES)
    {
        for (i = 0; i < data->export_order_count; i++)
        {
            for (j = 0; j < count; j++)
            {
                if (data->entry_points[j].node_input == data->export_order[i])
                {
                    if (FAILED(hr = d3d12_wg_state_object_population_expand(data, program, expanded, j)))
                        goto out;
                    break;
                }
            }
        }
    }

    if (!program->node_order_count)
    {
        WARN("Work graph %s has no nodes.\n", debugstr_w(program->name));
        hr = E_INVALIDARG;
        goto out;
    }

    /* A declaration reserves slots, but only a surviving self-edge enables
     * recursion. Keep that decision in the program, since links are freed
     * after pipeline creation and DXIL metadata is shared by programs. */
    for (i = 0; i < count; i++)
    {
        bool recursive = false;
        if (!program->node_in_graph[i])
            continue;

        for (j = 0; j < data->entry_points[i].node_outputs_count; j++)
        {
            range = &program->links[i].outputs[j];
            for (k = 0; k < range->span; k++)
            {
                node_index = range->base + k;
                if (!program->node_in_graph[node_index])
                    continue;
                if (program->links[node_index].share_input_node != UINT32_MAX)
                {
                    WARN("Node %s[%u] shares input and cannot be directly targeted by an output.\n",
                            data->entry_points[node_index].node_input->node_id,
                            data->entry_points[node_index].node_input->node_array_index);
                    hr = E_INVALIDARG;
                    goto out;
                }
                if (node_index == i)
                    recursive = true;
                else
                {
                    /* One member of a node array may not target a sibling. */
                    if (!strcmp(data->entry_points[i].node_input->node_id,
                            data->entry_points[node_index].node_input->node_id))
                    {
                        hr = E_INVALIDARG;
                        goto out;
                    }
                    written[node_index] = true;
                }
            }
        }
        if (!recursive)
            program->recursion_slot_base[i] = UINT32_MAX;
        else if (program->recursion_slot_base[i] == UINT32_MAX)
        {
            hr = E_INVALIDARG;
            goto out;
        }
    }

    /* A node that shares the input of another node receives records whenever its owner does:
     * from upstream writers, or as a graph entry point. */
    for (i = 0; i < count; i++)
    {
        const struct vkd3d_shader_node_input_data *owner_input;

        if (!program->node_in_graph[i])
            continue;

        node_index = program->links[i].share_input_node;
        if (node_index == UINT32_MAX)
            continue;

        node_input = data->entry_points[i].node_input;
        if (program->links[i].is_entry || listed[i])
        {
            WARN("Node %s[%u] shares input and cannot be a program entry point.\n",
                    node_input->node_id, node_input->node_array_index);
            hr = E_INVALIDARG;
            goto out;
        }

        if (!program->node_in_graph[node_index])
        {
            WARN("Node %s[%u] shares input of a node not in the work graph.\n",
                    node_input->node_id, node_input->node_array_index);
            hr = E_INVALIDARG;
            goto out;
        }

        if (node_index == i || program->links[node_index].share_input_node != UINT32_MAX)
        {
            WARN("Node %s[%u] cannot self-share or chain input sharing.\n",
                    node_input->node_id, node_input->node_array_index);
            hr = E_INVALIDARG;
            goto out;
        }

        if (program->recursion_slot_base[node_index] != UINT32_MAX)
        {
            WARN("Node %s[%u] cannot share input of recursive node %s[%u].\n",
                    node_input->node_id, node_input->node_array_index,
                    data->entry_points[node_index].node_input->node_id,
                    data->entry_points[node_index].node_input->node_array_index);
            hr = E_INVALIDARG;
            goto out;
        }

        if (written[node_index] && (listed[node_index] || program->links[node_index].is_entry))
        {
            WARN("Node %s[%u] cannot share input of node %s[%u] fed by both entry and upstream.\n",
                    node_input->node_id, node_input->node_array_index,
                    data->entry_points[node_index].node_input->node_id,
                    data->entry_points[node_index].node_input->node_array_index);
            hr = E_INVALIDARG;
            goto out;
        }

        owner_input = data->entry_points[node_index].node_input;
        /* Read-write input records (with or without [NodeTrackRWInputSharing]) cannot be shared across nodes. */
        if (node_input->node_input_is_rw || owner_input->node_input_is_rw ||
                node_input->node_track_rw_input_sharing || owner_input->node_track_rw_input_sharing)
        {
            WARN("Node %s[%u] cannot share read-write input with %s[%u].\n",
                    node_input->node_id, node_input->node_array_index,
                    owner_input->node_id, owner_input->node_array_index);
            hr = E_INVALIDARG;
            goto out;
        }

        if (node_input->record_size && node_input->record_size != owner_input->record_size)
        {
            WARN("Node %s[%u] record size %u does not match shared owner %s[%u] record size %u.\n",
                    node_input->node_id, node_input->node_array_index, node_input->record_size,
                    owner_input->node_id, owner_input->node_array_index, owner_input->record_size);
            hr = E_INVALIDARG;
            goto out;
        }

        /* At most 256 nodes (1 owner + 255 readers) may share an input. */
        if (++share_counts[node_index] >= 256)
        {
            WARN("More than 256 nodes share input of %s[%u].\n",
                    owner_input->node_id, owner_input->node_array_index);
            hr = E_INVALIDARG;
            goto out;
        }

        written[i] = written[node_index] || listed[node_index] ||
                program->links[node_index].is_entry ||
                (!ddi && (program->flags & D3D12_WORK_GRAPH_FLAG_INCLUDE_ALL_AVAILABLE_NODES));
    }

    /* amdgpu-wddm fork: a graph of the DDI has the entry points of pEntrypoints, in that order (the entry point
     * indices of the runtime, also in GPU memory). Every other node of the graph must be a node that is written and
     * not an entry point, or the runtime and the engine disagree about the graph. */
    if (program->flags & VKD3D_WORK_GRAPH_FLAG_DDI_ORDER_AMDGPU_WDDM)
    {
        for (i = 0; i < program->node_order_count; i++)
        {
            entry = program->node_order[i];
            node_input = data->entry_points[entry].node_input;
            if (!listed[entry] && (program->links[entry].is_entry || !written[entry]))
            {
                ERR("Node %s[%u] is an entry point that the DDI does not list.\n",
                        node_input->node_id, node_input->node_array_index);
                hr = E_INVALIDARG;
                goto out;
            }
        }

        for (i = 0; i < program->explicit_entry_point_count; i++)
        {
            node_index = d3d12_work_graph_find_node_by_id_wchar(data->entry_points, data->entry_points_count,
                    program->explicit_entry_points[i].Name, program->explicit_entry_points[i].ArrayIndex);
            if (FAILED(hr = d3d12_wg_state_object_program_add_node_to_level(program, data, node_index, 0, false)))
                goto out;
        }

        if (program->levels[0].nodes_count != program->explicit_entry_point_count)
        {
            ERR("Work graph %s lists an entry point twice.\n", debugstr_w(program->name));
            hr = E_INVALIDARG;
            goto out;
        }
    }

    for (i = 0; i < program->node_order_count && !(program->flags & VKD3D_WORK_GRAPH_FLAG_DDI_ORDER_AMDGPU_WDDM); i++)
    {
        entry = program->node_order[i];
        node_input = data->entry_points[entry].node_input;
        if (!listed[entry] && !program->links[entry].is_entry && written[entry])
            continue;

        if (!listed[entry] && !program->links[entry].is_entry &&
                !(program->flags & D3D12_WORK_GRAPH_FLAG_INCLUDE_ALL_AVAILABLE_NODES))
        {
            WARN("Node %s[%u] is not an entry point, and no node writes to it.\n",
                    node_input->node_id, node_input->node_array_index);
            hr = E_INVALIDARG;
            goto out;
        }

        if (FAILED(hr = d3d12_wg_state_object_program_add_node_to_level(program, data, entry, 0, false)))
            goto out;
    }

    for (i = 0; i < program->node_order_count; i++)
    {
        entry = program->node_order[i];
        if (!d3d12_wg_state_object_program_node_in_levels(program, entry))
        {
            WARN("Node %s[%u] cannot be reached from an entry point.\n",
                    data->entry_points[entry].node_input->node_id,
                    data->entry_points[entry].node_input->node_array_index);
            hr = E_INVALIDARG;
            goto out;
        }
    }

out:
    vkd3d_free(expanded);
    vkd3d_free(listed);
    vkd3d_free(written);
    vkd3d_free(share_counts);
    return hr;
}

/* amdgpu-wddm fork: a node with a local root signature and no table index gets the lowest unused
 * index 0, 1, 2 and so on, in the order the node is added to the graph (WorkGraphs.md,
 * [NodeLocalRootArgumentsTableIndex(index)] and D3D12_WORK_GRAPH_DESC). Explicit indices stay. */
static HRESULT d3d12_wg_state_object_assign_local_root_table_indices(
        struct d3d12_wg_state_object_data *data,
        struct d3d12_wg_state_object_program *program)
{
    const struct d3d12_state_object_association *local_rs_assoc;
    size_t count = data->entry_points_count;
    uint32_t *indices, candidate;
    const unsigned int *order;
    const bool *in_program;
    uint32_t node_index;
    size_t order_count;
    size_t i, j;
    bool used;

    if (!(indices = vkd3d_malloc(max(program->num_pipelines, 1) * sizeof(*indices))))
        return E_OUTOFMEMORY;
    program->local_root_table_indices = indices;
    for (i = 0; i < program->num_pipelines; i++)
        indices[i] = UINT32_MAX;

    /* The population order, see d3d12_wg_state_object_populate_program(). */
    in_program = program->node_in_graph;
    order = program->node_order;
    order_count = program->node_order_count;

    for (i = 0; i < count; i++)
        if (in_program[i] && data->entry_points[i].node_input)
            indices[i] = program->links[i].local_root_arguments_table_index;

    /* The runtime assigned the indices of a graph of the DDI: a node without one has no local root signature. */
    if (program->flags & VKD3D_WORK_GRAPH_FLAG_DDI_ORDER_AMDGPU_WDDM)
        order_count = 0;

    for (i = 0; i < order_count; i++)
    {
        node_index = order[i];
        if (indices[node_index] != UINT32_MAX)
            continue;

        local_rs_assoc = d3d12_state_object_find_association(VKD3D_SHADER_SUBOBJECT_KIND_LOCAL_ROOT_SIGNATURE,
                data->associations, data->associations_count, NULL, 0, &data->entry_points[node_index], NULL);
        if (!local_rs_assoc || !local_rs_assoc->root_signature)
            continue;

        for (candidate = 0; candidate != UINT32_MAX; candidate++)
        {
            used = false;
            for (j = 0; j < count && !used; j++)
                used = in_program[j] && indices[j] == candidate;
            if (!used)
                break;
        }

        indices[node_index] = candidate;
        TRACE("Node %s[%u] gets local root arguments table index %u.\n",
                data->entry_points[node_index].node_input->node_id,
                data->entry_points[node_index].node_input->node_array_index, candidate);
    }

    /* A depth slot uses the table entry of its node. */
    for (i = count; i < program->num_pipelines; i++)
        indices[i] = indices[program->slot_entry[i]];

    return S_OK;
}

static HRESULT d3d12_wg_state_object_parse_subobjects(
        struct d3d12_wg_state_object_data *data, struct d3d12_device *device,
        const D3D12_STATE_OBJECT_DESC *desc)
{
    struct d3d12_root_signature *root_signature;
    unsigned int i;
    HRESULT hr;

    for (i = 0; i < desc->NumSubobjects; i++)
    {
        const D3D12_STATE_SUBOBJECT *obj = &desc->pSubobjects[i];
        if (obj->Type != D3D12_STATE_SUBOBJECT_TYPE_DXIL_SUBOBJECT_TO_EXPORTS_ASSOCIATION &&
                obj->Type != D3D12_STATE_SUBOBJECT_TYPE_NODE_MASK)
        {
            if (FAILED(hr = d3d12_wg_state_object_parse_subobject(data, device, obj,
                    VKD3D_ASSOCIATION_PRIORITY_DECLARED_STATE_OBJECT)))
                return hr;
        }
    }

    /* Make sure all child state has been parsed. */
    for (i = 0; i < data->subobjects_count; i++)
    {
        D3D12_GLOBAL_ROOT_SIGNATURE obj_root_signature;
        D3D12_STATE_SUBOBJECT obj;
        obj.pDesc = NULL;

        switch (data->subobjects[i].kind)
        {
            case VKD3D_SHADER_SUBOBJECT_KIND_STATE_OBJECT_CONFIG:
                obj.Type = D3D12_STATE_SUBOBJECT_TYPE_STATE_OBJECT_CONFIG;
                obj.pDesc = &data->subobjects[i].data.object_config;
                break;

            case VKD3D_SHADER_SUBOBJECT_KIND_GLOBAL_ROOT_SIGNATURE:
            case VKD3D_SHADER_SUBOBJECT_KIND_LOCAL_ROOT_SIGNATURE:
                /* No DXBC header here, just raw root signature binary. */
                if (FAILED(hr = d3d12_root_signature_create_raw(device,
                        data->subobjects[i].data.payload.data,
                        data->subobjects[i].data.payload.size, &root_signature)))
                    return hr;

                d3d12_root_signature_inc_ref(root_signature);
                ID3D12RootSignature_Release(&root_signature->ID3D12RootSignature_iface);

                obj_root_signature.pGlobalRootSignature = &root_signature->ID3D12RootSignature_iface;
                obj.Type = data->subobjects[i].kind == VKD3D_SHADER_SUBOBJECT_KIND_GLOBAL_ROOT_SIGNATURE ?
                        D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE :
                        D3D12_STATE_SUBOBJECT_TYPE_LOCAL_ROOT_SIGNATURE;
                obj.pDesc = &obj_root_signature;

                vkd3d_array_reserve((void**)&data->subobject_root_signatures, &data->subobject_root_signatures_size,
                        data->subobject_root_signatures_count + 1, sizeof(*data->subobject_root_signatures));
                data->subobject_root_signatures[data->subobject_root_signatures_count++] = root_signature;
                break;

            default:
                break;
        }

        if (obj.pDesc && FAILED(hr = d3d12_wg_state_object_parse_subobject(
                data, device, &obj, VKD3D_ASSOCIATION_PRIORITY_DXIL_SUBOBJECT)))
            return hr;
    }

    for (i = 0; i < desc->NumSubobjects; i++)
    {
        const D3D12_STATE_SUBOBJECT *obj = &desc->pSubobjects[i];
        /* Now we can parse DXIL subobject -> export associations. */
        if (obj->Type == D3D12_STATE_SUBOBJECT_TYPE_DXIL_SUBOBJECT_TO_EXPORTS_ASSOCIATION)
        {
            if (FAILED(hr = d3d12_wg_state_object_parse_subobject(data, device, obj,
                    VKD3D_ASSOCIATION_PRIORITY_DECLARED_STATE_OBJECT)))
                return hr;
        }
    }

    /* Finally, parse subobject version of DXIL subobject to export. */
    for (i = 0; i < data->subobjects_count; i++)
    {
        if (data->subobjects[i].kind == VKD3D_SHADER_SUBOBJECT_KIND_SUBOBJECT_TO_EXPORTS_ASSOCIATION)
        {
            D3D12_STATE_SUBOBJECT obj;
            obj.Type = D3D12_STATE_SUBOBJECT_TYPE_DXIL_SUBOBJECT_TO_EXPORTS_ASSOCIATION;
            obj.pDesc = &data->subobjects[i].data.association;
            if (FAILED(hr = d3d12_wg_state_object_parse_subobject(data, device, &obj,
                    VKD3D_ASSOCIATION_PRIORITY_DXIL_SUBOBJECT)))
                return hr;
        }
    }

    return S_OK;
}

static HRESULT STDMETHODCALLTYPE d3d12_wg_state_object_QueryInterface(ID3D12StateObject *iface,
        REFIID riid, void **object)
{
    TRACE("iface %p, riid %s, object %p.\n", iface, debugstr_guid(riid), object);

    if (!object)
        return E_POINTER;

    if (IsEqualGUID(riid, &IID_ID3D12StateObject)
            || IsEqualGUID(riid, &IID_ID3D12DeviceChild)
            || IsEqualGUID(riid, &IID_ID3D12Object)
            || IsEqualGUID(riid, &IID_IUnknown))
    {
        ID3D12StateObject_AddRef(iface);
        *object = iface;
        return S_OK;
    }

    if (IsEqualGUID(riid, &IID_ID3D12StateObjectProperties) || IsEqualGUID(riid, &IID_ID3D12StateObjectProperties1))
    {
        struct d3d12_wg_state_object *state_object = wg_impl_from_ID3D12StateObject(iface);
        ID3D12StateObjectProperties1_AddRef(&state_object->ID3D12StateObjectProperties1_iface);
        *object = &state_object->ID3D12StateObjectProperties1_iface;
        return S_OK;
    }

    if (IsEqualGUID(riid, &IID_ID3D12WorkGraphProperties))
    {
        struct d3d12_wg_state_object *state_object = wg_impl_from_ID3D12StateObject(iface);
        ID3D12WorkGraphProperties_AddRef(&state_object->ID3D12WorkGraphProperties_iface);
        *object = &state_object->ID3D12WorkGraphProperties_iface;
        return S_OK;
    }

    WARN("%s not implemented, returning E_NOINTERFACE.\n", debugstr_guid(riid));

    *object = NULL;
    return E_NOINTERFACE;
}

static inline struct d3d12_wg_state_object *impl_from_ID3D12StateObjectProperties(d3d12_state_object_properties_iface *iface)
{
    return CONTAINING_RECORD(iface, struct d3d12_wg_state_object, ID3D12StateObjectProperties1_iface);
}

static inline struct d3d12_wg_state_object *impl_from_ID3D12WorkGraphProperties(d3d12_work_graph_properties_iface *iface)
{
    return CONTAINING_RECORD(iface, struct d3d12_wg_state_object, ID3D12WorkGraphProperties_iface);
}

static HRESULT STDMETHODCALLTYPE d3d12_wg_state_object_properties_QueryInterface(d3d12_state_object_properties_iface *iface,
        REFIID riid, void **object)
{
    struct d3d12_wg_state_object *state_object = impl_from_ID3D12StateObjectProperties(iface);
    TRACE("iface %p, riid %s, object %p.\n", iface, debugstr_guid(riid), object);
    return d3d12_wg_state_object_QueryInterface(&state_object->ID3D12StateObject_iface, riid, object);
}

static HRESULT STDMETHODCALLTYPE d3d12_work_graph_properties_QueryInterface(d3d12_work_graph_properties_iface *iface,
        REFIID riid, void **object)
{
    struct d3d12_wg_state_object *state_object = impl_from_ID3D12WorkGraphProperties(iface);
    TRACE("iface %p, riid %s, object %p.\n", iface, debugstr_guid(riid), object);
    return d3d12_wg_state_object_QueryInterface(&state_object->ID3D12StateObject_iface, riid, object);
}

static ULONG STDMETHODCALLTYPE d3d12_wg_state_object_AddRef(ID3D12StateObject *iface)
{
    struct d3d12_wg_state_object *state_object = wg_impl_from_ID3D12StateObject(iface);
    unsigned int refcount = InterlockedIncrement(&state_object->refcount);

    TRACE("%p increasing refcount to %u.\n", state_object, refcount);

    return refcount;
}

static ULONG STDMETHODCALLTYPE d3d12_wg_state_object_properties_AddRef(d3d12_state_object_properties_iface *iface)
{
    struct d3d12_wg_state_object *state_object = impl_from_ID3D12StateObjectProperties(iface);
    unsigned int refcount = InterlockedIncrement(&state_object->refcount);

    TRACE("%p increasing refcount to %u.\n", state_object, refcount);

    return refcount;
}

static ULONG STDMETHODCALLTYPE d3d12_work_graph_properties_AddRef(d3d12_work_graph_properties_iface *iface)
{
    struct d3d12_wg_state_object *state_object = impl_from_ID3D12WorkGraphProperties(iface);
    unsigned int refcount = InterlockedIncrement(&state_object->refcount);

    TRACE("%p increasing refcount to %u.\n", state_object, refcount);

    return refcount;
}

static void d3d12_wg_state_object_cleanup_allocation(struct d3d12_wg_state_object_ring *ring, struct d3d12_device *device)
{
    const struct vkd3d_vk_device_procs *vk_procs = &device->vk_procs;
    if (ring->allocation.vk_memory)
        vkd3d_free_device_memory(device, &ring->allocation);
    VK_CALL(vkDestroyBuffer(device->vk_device, ring->vk_buffer, NULL));
}

static void d3d12_wg_state_object_cleanup(struct d3d12_wg_state_object *state_object)
{
    const struct vkd3d_vk_device_procs *vk_procs = &state_object->device->vk_procs;
    unsigned int i;

    d3d12_wg_state_object_free_programs(state_object->programs, state_object->programs_count, state_object->device);
    vkd3d_shader_dxil_free_library_entry_points(state_object->entry_points, state_object->entry_points_count);

    for (i = 0; i < state_object->modules_count; i++)
    {
        VK_CALL(vkDestroyShaderModule(state_object->device->vk_device, state_object->modules[i].vk_module, NULL));
        vkd3d_free(state_object->modules[i].mappings);
        if (state_object->modules[i].root_signature)
            d3d12_root_signature_dec_ref(state_object->modules[i].root_signature);
    }
    vkd3d_free(state_object->modules);

    d3d12_wg_state_object_cleanup_allocation(&state_object->lost_records, state_object->device);
}

/* amdgpu-wddm fork: reads the lost record counts that the GPU wrote. The executions can still run. */
static void d3d12_wg_state_object_read_lost_records(struct d3d12_wg_state_object *state_object,
        uint64_t *events, uint64_t *records, bool *lower_bound)
{
    volatile struct vkd3d_workgraph_lost_records *lost = state_object->lost_records_host;
    uint32_t hi, lo;

    *events = 0;
    *records = 0;
    *lower_bound = false;
    if (!lost)
        return;

    do
    {
        hi = lost->records_hi;
        lo = lost->records_lo;
    } while (hi != lost->records_hi);

    *events = lost->events;
    *records = ((uint64_t)hi << 32) | lo;
    *lower_bound = !!(lost->flags & VKD3D_WORKGRAPH_LOST_RECORDS_LOWER_BOUND);
}

/* amdgpu-wddm fork: an ERR line when more records were lost since the last line. This runs when the
 * application records the next DispatchGraph with the state object and when it releases the state object, so it
 * is late, but the loss is in the log, and with the debugger log of the system route also in the debugger. */
static void d3d12_wg_state_object_report_lost_records(struct d3d12_wg_state_object *state_object)
{
    uint64_t events, records;
    uint32_t reported;
    bool lower_bound;

    d3d12_wg_state_object_read_lost_records(state_object, &events, &records, &lower_bound);
    reported = vkd3d_atomic_uint32_load_explicit(&state_object->lost_events_reported, vkd3d_memory_order_relaxed);
    if ((uint32_t)events == reported)
        return;
    if (vkd3d_atomic_uint32_compare_exchange(&state_object->lost_events_reported, reported, (uint32_t)events,
            vkd3d_memory_order_relaxed, vkd3d_memory_order_relaxed) != reported)
        return;

    ERR("Work graph %p: %"PRIu64" times records did not fit, %s%"PRIu64" records were not launched in total. The "
            "merged inputs of D3D12_DISPATCH_MODE_MULTI_NODE_GPU_INPUT did not fit in the staging range, or the node "
            "outputs of a level did not fit in the payload memory.%s\n",
            (void *)state_object, events, lower_bound ? "at least " : "", records,
            lower_bound ? " A thread asked for more records than one allocation can hold, which is not valid, so "
            "the count is a lower bound." : "");
}

/* amdgpu-wddm fork: an ERR line when close abandoned work since the last line, at the same points as the lost
 * records. The item counts are 128-bit, printed in hexadecimal, so that they are exact. */
static void d3d12_wg_state_object_report_abandoned(struct d3d12_wg_state_object *state_object)
{
    volatile struct vkd3d_workgraph_abandoned *abandoned = state_object->abandoned_host;
    static const char * const kinds[] = { "groups", "coalescing slots", "threads" };
    uint32_t events, reported, reasons;
    bool exhausted, fault;
    char items[3][64];
    unsigned int i;

    if (!abandoned)
        return;
    events = abandoned->events;
    reported = vkd3d_atomic_uint32_load_explicit(&state_object->abandoned_events_reported, vkd3d_memory_order_relaxed);
    if (events == reported)
        return;
    if (vkd3d_atomic_uint32_compare_exchange(&state_object->abandoned_events_reported, reported, events,
            vkd3d_memory_order_relaxed, vkd3d_memory_order_relaxed) != reported)
        return;

    reasons = abandoned->reasons;
    for (i = 0; i < ARRAY_SIZE(items); i++)
    {
        snprintf(items[i], sizeof(items[i]), "%s 0x%08x%08x%08x%08x", kinds[i], abandoned->items[i][3],
                abandoned->items[i][2], abandoned->items[i][1], abandoned->items[i][0]);
    }
    exhausted = !!(reasons & (1u << VKD3D_WORKGRAPH_DRAIN_REASON_EXHAUSTED));
    fault = !!(reasons & (1u << VKD3D_WORKGRAPH_DRAIN_REASON_FAULT));
    ERR("Work graph %p: %u times work was abandoned when the rounds ended (%s%s%s). Waiting work: %s, %s, %s, "
            "input records not taken %"PRIu64", abandoned %"PRIu64" records in the record pools.\n", (void *)state_object,
            events, exhausted ? "the last round had waiting work" : "", exhausted && fault ? ", " : "",
            fault ? "a round made no progress" : "",
            items[0], items[1], items[2], ((uint64_t)abandoned->inputs_hi << 32) | abandoned->inputs_lo,
            ((uint64_t)abandoned->records_hi << 32) | abandoned->records_lo);
}

static void d3d12_wg_state_object_dec_ref(struct d3d12_wg_state_object *state_object)
{
    unsigned int refcount = InterlockedDecrement(&state_object->internal_refcount);

    TRACE("%p decreasing internal refcount to %u.\n", state_object, refcount);

    if (!refcount)
    {
        struct d3d12_device *device = state_object->device;
        d3d12_wg_state_object_report_lost_records(state_object);
        d3d12_wg_state_object_report_abandoned(state_object);
        vkd3d_private_store_destroy(&state_object->private_store);
        d3d12_wg_state_object_cleanup(state_object);
        vkd3d_free(state_object);
        d3d12_device_release(device);
    }
}

static ULONG d3d12_wg_state_object_release(struct d3d12_wg_state_object *state_object)
{
    unsigned int refcount = InterlockedDecrement(&state_object->refcount);

    TRACE("%p decreasing refcount to %u.\n", state_object, refcount);

    if (!refcount)
        d3d12_wg_state_object_dec_ref(state_object);
    return refcount;
}

static ULONG STDMETHODCALLTYPE d3d12_wg_state_object_Release(ID3D12StateObject *iface)
{
    struct d3d12_wg_state_object *state_object = wg_impl_from_ID3D12StateObject(iface);
    return d3d12_wg_state_object_release(state_object);
}

static ULONG STDMETHODCALLTYPE d3d12_wg_state_object_properties_Release(d3d12_state_object_properties_iface *iface)
{
    struct d3d12_wg_state_object *state_object = impl_from_ID3D12StateObjectProperties(iface);
    return d3d12_wg_state_object_release(state_object);
}

static ULONG STDMETHODCALLTYPE d3d12_work_graph_properties_Release(d3d12_work_graph_properties_iface *iface)
{
    struct d3d12_wg_state_object *state_object = impl_from_ID3D12WorkGraphProperties(iface);
    return d3d12_wg_state_object_release(state_object);
}

static HRESULT STDMETHODCALLTYPE d3d12_wg_state_object_GetPrivateData(ID3D12StateObject *iface,
        REFGUID guid, UINT *data_size, void *data)
{
    struct d3d12_wg_state_object *state_object = wg_impl_from_ID3D12StateObject(iface);

    TRACE("iface %p, guid %s, data_size %p, data %p.\n", iface, debugstr_guid(guid), data_size, data);

#ifdef AMDGPU_WDDM_LAB_FLAVOUR
    /* amdgpu-wddm fork, lab flavour: the lost record counts, for tests. */
    if (IsEqualGUID(guid, &amdgpu_wddm_wg_status_guid))
    {
        uint64_t counts[3];
        bool lower_bound;
        UINT size;

        if (!data_size)
            return E_INVALIDARG;
        if (data && *data_size < 2 * sizeof(counts[0]))
            return E_INVALIDARG;
        size = data && *data_size < sizeof(counts) ? 2 * sizeof(counts[0]) : sizeof(counts);
        if (data)
        {
            d3d12_wg_state_object_read_lost_records(state_object, &counts[0], &counts[1], &lower_bound);
            counts[2] = lower_bound;
            memcpy(data, counts, size);
        }
        *data_size = size;
        return S_OK;
    }

    /* amdgpu-wddm fork, lab flavour: the canary ranges of the first program, for tests. */
    if (IsEqualGUID(guid, &amdgpu_wddm_wg_canary_guid))
    {
        struct amdgpu_wddm_wg_canaries canaries;
        unsigned int i;

        if (!data_size)
            return E_INVALIDARG;
        if (data && *data_size < sizeof(canaries))
            return E_INVALIDARG;
        if (data)
        {
            memset(&canaries, 0, sizeof(canaries));
            canaries.pattern = VKD3D_WORKGRAPH_CANARY_PATTERN;
            if (state_object->programs_count)
            {
                canaries.count = state_object->programs[0].canary_count;
                for (i = 0; i < canaries.count; i++)
                {
                    canaries.ranges[i].offset = state_object->programs[0].canary_offsets[i];
                    canaries.ranges[i].size = VKD3D_WORKGRAPH_CANARY_SIZE;
                }
                canaries.sinks[0].offset = state_object->programs[0].payload0_scratch_offset +
                        state_object->programs[0].payload_ring_size;
                canaries.sinks[1].offset = state_object->programs[0].payload1_scratch_offset +
                        state_object->programs[0].payload_ring_size;
                canaries.sinks[0].size = canaries.sinks[1].size = VKD3D_WORKGRAPH_PAYLOAD_SINK_SIZE;
            }
            memcpy(data, &canaries, sizeof(canaries));
        }
        *data_size = sizeof(canaries);
        return S_OK;
    }

    /* amdgpu-wddm fork, lab flavour: the round frame of the first program, for tests. */
    if (IsEqualGUID(guid, &amdgpu_wddm_wg_drain_guid))
    {
        volatile struct vkd3d_workgraph_abandoned *abandoned = state_object->abandoned_host;
        struct amdgpu_wddm_wg_drain drain;

        if (!data_size)
            return E_INVALIDARG;
        if (data && *data_size < sizeof(drain))
            return E_INVALIDARG;
        if (data)
        {
            memset(&drain, 0, sizeof(drain));
            if (state_object->programs_count)
            {
                drain.rounds = state_object->programs[0].drain_rounds;
                drain.pending_rounds = state_object->programs[0].drain_pending;
                drain.control_offset = state_object->programs[0].drain_control_scratch_offset;
                drain.pool_state_offset = state_object->programs[0].pool_state_scratch_offset;
                drain.pool_state_stride = state_object->programs[0].pool_state_stride;
                drain.pool_states = state_object->programs[0].num_levels;
            }
            if (abandoned)
            {
                drain.abandoned_events = abandoned->events;
                drain.abandoned_reasons = abandoned->reasons;
                drain.abandoned_last_reason = abandoned->last_reason;
                drain.abandoned_flags = abandoned->flags;
                drain.abandoned_records = ((uint64_t)abandoned->records_hi << 32) | abandoned->records_lo;
            }
            drain.hook_calls = vkd3d_atomic_uint32_load_explicit(&state_object->drain_hook_calls,
                    vkd3d_memory_order_relaxed);
            drain.violations = vkd3d_atomic_uint32_load_explicit(&state_object->drain_violations,
                    vkd3d_memory_order_relaxed);
            memcpy(data, &drain, sizeof(drain));
        }
        *data_size = sizeof(drain);
        return S_OK;
    }

    /* amdgpu-wddm fork, lab flavour: legacy 2-half pool query replaced by Variant 1 scheduler. */
    if (IsEqualGUID(guid, &amdgpu_wddm_wg_pool_guid))
    {
        struct amdgpu_wddm_wg_pools *pools;

        if (!data_size)
            return E_INVALIDARG;
        if (data && *data_size < sizeof(*pools))
            return E_INVALIDARG;
        if (data)
            memset(data, 0, sizeof(*pools));
        *data_size = sizeof(*pools);
        return S_OK;
    }

    /* amdgpu-wddm fork, lab flavour: the slots of the nodes of the first program, for tests. */
    if (IsEqualGUID(guid, &amdgpu_wddm_wg_slot_guid))
    {
        const struct d3d12_wg_state_object_program *program;
        struct amdgpu_wddm_wg_slots *slots;
        unsigned int i, entry, nodes;
        size_t size;

        if (!data_size)
            return E_INVALIDARG;
        program = state_object->programs_count ? &state_object->programs[0] : NULL;
        nodes = program ? program->node_order_count : 0;
        size = sizeof(*slots) + (size_t)nodes * sizeof(slots->node[0]);
        if (size > UINT_MAX)
            return E_INVALIDARG;
        if (data && *data_size < size)
            return E_INVALIDARG;
        if (data)
        {
            slots = data;
            memset(slots, 0, size);
            slots->subgroup_size = state_object->device->device_info.vulkan_1_3_properties.maxSubgroupSize;
            slots->wg_divider = state_object->device->meta_ops.workgraph.require_wg_divider;
            slots->slots = program ? program->num_pipelines : 0;
            slots->nodes = nodes;
            for (i = 0; i < nodes; i++)
            {
                entry = program->node_order[i];
                slots->node[i].slot = entry;
                slots->node[i].share_slot = entry < program->num_pipelines && program->share_mapping ?
                        program->share_mapping[entry] : UINT32_MAX;
            }
        }
        *data_size = size;
        return S_OK;
    }
#endif

    return vkd3d_get_private_data(&state_object->private_store, guid, data_size, data);
}

static HRESULT STDMETHODCALLTYPE d3d12_wg_state_object_SetPrivateData(ID3D12StateObject *iface,
        REFGUID guid, UINT data_size, const void *data)
{
    struct d3d12_wg_state_object *state_object = wg_impl_from_ID3D12StateObject(iface);

    TRACE("iface %p, guid %s, data_size %u, data %p.\n", iface, debugstr_guid(guid), data_size, data);

    return vkd3d_set_private_data(&state_object->private_store, guid, data_size, data,
            NULL, NULL);
}

static HRESULT STDMETHODCALLTYPE d3d12_wg_state_object_SetPrivateDataInterface(ID3D12StateObject *iface,
        REFGUID guid, const IUnknown *data)
{
    struct d3d12_wg_state_object *state_object = wg_impl_from_ID3D12StateObject(iface);

    TRACE("iface %p, guid %s, data %p.\n", iface, debugstr_guid(guid), data);

    return vkd3d_set_private_data_interface(&state_object->private_store, guid, data,
            NULL, NULL);
}

static HRESULT STDMETHODCALLTYPE d3d12_wg_state_object_GetDevice(ID3D12StateObject *iface,
        REFIID iid, void **device)
{
    struct d3d12_wg_state_object *state_object = wg_impl_from_ID3D12StateObject(iface);

    TRACE("iface %p, iid %s, device %p.\n", iface, debugstr_guid(iid), device);

    return d3d12_device_query_interface(state_object->device, iid, device);
}

static CONST_VTBL struct ID3D12StateObjectVtbl d3d12_wg_state_object_vtbl =
{
    /* IUnknown methods */
    d3d12_wg_state_object_QueryInterface,
    d3d12_wg_state_object_AddRef,
    d3d12_wg_state_object_Release,
    /* ID3D12Object methods */
    d3d12_wg_state_object_GetPrivateData,
    d3d12_wg_state_object_SetPrivateData,
    d3d12_wg_state_object_SetPrivateDataInterface,
    (void *)d3d12_object_SetName,
    /* ID3D12DeviceChild methods */
    d3d12_wg_state_object_GetDevice,
};

/* These only apply to RT PSOs. */
static void * STDMETHODCALLTYPE d3d12_wg_state_object_properties_GetShaderIdentifier(d3d12_state_object_properties_iface *iface,
        LPCWSTR export_name)
{
    TRACE("iface %p, export_name %s.\n", iface, debugstr_w(export_name));
    return NULL;
}

static UINT64 STDMETHODCALLTYPE d3d12_wg_state_object_properties_GetShaderStackSize(d3d12_state_object_properties_iface *iface,
        LPCWSTR export_name)
{
    TRACE("iface %p, export_name %s.\n", iface, debugstr_w(export_name));
    return UINT32_MAX;
}

static UINT64 STDMETHODCALLTYPE d3d12_wg_state_object_properties_GetPipelineStackSize(d3d12_state_object_properties_iface *iface)
{
    TRACE("iface %p\n", iface);
    return UINT32_MAX;
}

static void STDMETHODCALLTYPE d3d12_wg_state_object_properties_SetPipelineStackSize(d3d12_state_object_properties_iface *iface,
        UINT64 stack_size_in_bytes)
{
    TRACE("iface %p, stack_size_in_bytes %llu!\n", iface, (unsigned long long)stack_size_in_bytes);
}

static D3D12_PROGRAM_IDENTIFIER * STDMETHODCALLTYPE d3d12_wg_state_object_properties_GetProgramIdentifier(
        d3d12_state_object_properties_iface *iface,
        D3D12_PROGRAM_IDENTIFIER *ret,
        LPCWSTR pProgramName)
{
    struct d3d12_wg_state_object *state_object = impl_from_ID3D12StateObjectProperties(iface);
    size_t i;

    TRACE("iface %p, ret %p, pProgramName %s!\n", iface, ret, debugstr_w(pProgramName));

    memset(ret, 0, sizeof(*ret));
    for (i = 0; i < state_object->programs_count; i++)
    {
        if (vkd3d_export_strequal(state_object->programs[i].name, pProgramName))
        {
            ret->OpaqueData[0] = i;
            ret->OpaqueData[1] = (UINT64)(uintptr_t)state_object; /* Allows sanity checking. */
            break;
        }
    }

    return ret;
}

static CONST_VTBL struct ID3D12StateObjectProperties1Vtbl d3d12_wg_state_object_properties_vtbl =
{
    /* IUnknown methods */
    d3d12_wg_state_object_properties_QueryInterface,
    d3d12_wg_state_object_properties_AddRef,
    d3d12_wg_state_object_properties_Release,
    /* ID3D12StateObjectProperties methods */
    d3d12_wg_state_object_properties_GetShaderIdentifier,
    d3d12_wg_state_object_properties_GetShaderStackSize,
    d3d12_wg_state_object_properties_GetPipelineStackSize,
    d3d12_wg_state_object_properties_SetPipelineStackSize,
    /* ID3D12StateObjectProperties1 methods */
    d3d12_wg_state_object_properties_GetProgramIdentifier,
};

static UINT STDMETHODCALLTYPE d3d12_work_graph_properties_GetNumWorkGraphs(
        d3d12_work_graph_properties_iface *iface)
{
    struct d3d12_wg_state_object *object = impl_from_ID3D12WorkGraphProperties(iface);
    TRACE("iface %p\n", iface);
    return object->programs_count;
}

static LPCWSTR STDMETHODCALLTYPE d3d12_work_graph_properties_GetProgramName(
        d3d12_work_graph_properties_iface *iface,
        UINT WorkGraphIndex)
{
    struct d3d12_wg_state_object *object = impl_from_ID3D12WorkGraphProperties(iface);
    TRACE("iface %p, WorkGraphIndex %u\n", iface, WorkGraphIndex);
    if (WorkGraphIndex >= object->programs_count)
    {
        ERR("WorkGraphIndex %u is out of bound.\n", WorkGraphIndex);
        return NULL;
    }

    return object->programs[WorkGraphIndex].name;
}

static UINT STDMETHODCALLTYPE d3d12_work_graph_properties_GetWorkGraphIndex(
        d3d12_work_graph_properties_iface *iface,
        LPCWSTR pProgramName)
{
    struct d3d12_wg_state_object *object = impl_from_ID3D12WorkGraphProperties(iface);
    size_t i;

    TRACE("iface %p, pProgramName %s\n", iface, debugstr_w(pProgramName));

    for (i = 0; i < object->programs_count; i++)
        if (vkd3d_export_strequal(object->programs[i].name, pProgramName))
            return (UINT)i;

    return -1;
}

static UINT STDMETHODCALLTYPE d3d12_work_graph_properties_GetNumNodes(
        d3d12_work_graph_properties_iface *iface,
        UINT WorkGraphIndex)
{
    struct d3d12_wg_state_object *object = impl_from_ID3D12WorkGraphProperties(iface);
    const struct d3d12_wg_state_object_program *program;
    TRACE("iface %p, WorkGraphIndex %u\n", iface, WorkGraphIndex);

    if (WorkGraphIndex >= object->programs_count)
    {
        ERR("WorkGraphIndex %u is out of bound.\n", WorkGraphIndex);
        return -1u;
    }

    /* amdgpu-wddm fork: the nodes in the order of population (WorkGraphs.md, GetNodeID). */
    program = &object->programs[WorkGraphIndex];
    return program->node_order_count;
}

static unsigned int d3d12_work_graph_properties_node_index_to_entry(
        const struct d3d12_wg_state_object_program *program, UINT NodeIndex)
{
    return NodeIndex < program->node_order_count ? program->node_order[NodeIndex] : -1u;
}

static const struct d3d12_wg_state_object_pipeline *d3d12_work_graph_properties_node_index_pipeline(
        const struct d3d12_wg_state_object_program *program, UINT NodeIndex)
{
    unsigned int index = d3d12_work_graph_properties_node_index_to_entry(program, NodeIndex);
    if (index == -1u)
        return NULL;
    else
        return &program->pipelines[index];
}

static D3D12_NODE_ID * STDMETHODCALLTYPE d3d12_work_graph_properties_GetNodeID(
        d3d12_work_graph_properties_iface *iface,
        D3D12_NODE_ID *ret,
        UINT WorkGraphIndex,
        UINT NodeIndex)
{
    struct d3d12_wg_state_object *object = impl_from_ID3D12WorkGraphProperties(iface);
    const struct d3d12_wg_state_object_pipeline *pipeline;
    TRACE("iface %p, ret %p, WorkGraphIndex %u, NodeIndex %u\n", iface, ret, WorkGraphIndex, NodeIndex);

    if (WorkGraphIndex >= object->programs_count)
    {
        ERR("WorkGraphIndex %u is out of bound.\n", WorkGraphIndex);
        ret->Name = NULL;
        ret->ArrayIndex = 0;
        return ret;
    }

    pipeline = d3d12_work_graph_properties_node_index_pipeline(&object->programs[WorkGraphIndex], NodeIndex);

    if (pipeline)
    {
        ret->Name = pipeline->name;
        ret->ArrayIndex = pipeline->array_index;
    }
    else
    {
        ret->Name = NULL;
        ret->ArrayIndex = 0;
    }

    return ret;
}

static UINT STDMETHODCALLTYPE d3d12_work_graph_properties_GetNodeIndex(
        d3d12_work_graph_properties_iface *iface,
        UINT WorkGraphIndex,
        D3D12_NODE_ID NodeID)
{
    struct d3d12_wg_state_object *object = impl_from_ID3D12WorkGraphProperties(iface);
    const struct d3d12_wg_state_object_program *program;
    unsigned int entry, i;
    TRACE("iface %p, WorkGraphIndex %u, NodeID.Name %s, NodeID.ArrayIndex %u\n",
            iface, WorkGraphIndex, debugstr_w(NodeID.Name), NodeID.ArrayIndex);

    if (WorkGraphIndex >= object->programs_count)
    {
        ERR("WorkGraphIndex %u is out of bound.\n", WorkGraphIndex);
        return -1u;
    }

    /* amdgpu-wddm fork: the inverse of GetNodeID. */
    program = &object->programs[WorkGraphIndex];
    for (i = 0; i < program->node_order_count; i++)
    {
        entry = program->node_order[i];
        if (vkd3d_export_strequal(NodeID.Name, program->pipelines[entry].name) &&
                NodeID.ArrayIndex == program->pipelines[entry].array_index)
        {
            return i;
        }
    }

    return -1u;
}

static UINT STDMETHODCALLTYPE d3d12_work_graph_properties_GetNodeLocalRootArgumentsTableIndex(
        d3d12_work_graph_properties_iface *iface,
        UINT WorkGraphIndex,
        UINT NodeIndex)
{
    struct d3d12_wg_state_object *object = impl_from_ID3D12WorkGraphProperties(iface);
    unsigned int entry;
    TRACE("iface %p, WorkGraphIndex %u, NodeIndex %u\n", iface, WorkGraphIndex, NodeIndex);

    if (WorkGraphIndex >= object->programs_count)
    {
        ERR("WorkGraphIndex %u is out of bound.\n", WorkGraphIndex);
        return -1u;
    }

    entry = d3d12_work_graph_properties_node_index_to_entry(&object->programs[WorkGraphIndex], NodeIndex);

    if (entry == -1u)
        return -1u;
    else
        return object->programs[WorkGraphIndex].local_root_table_indices[entry];
}

static UINT STDMETHODCALLTYPE d3d12_work_graph_properties_GetNumEntrypoints(
        d3d12_work_graph_properties_iface *iface,
        UINT WorkGraphIndex)
{
    struct d3d12_wg_state_object *object = impl_from_ID3D12WorkGraphProperties(iface);
    const struct d3d12_wg_state_object_program *program;
    TRACE("iface %p, WorkGraphIndex %u\n", iface, WorkGraphIndex);

    if (WorkGraphIndex >= object->programs_count)
    {
        ERR("WorkGraphIndex %u is out of bound.\n", WorkGraphIndex);
        return -1u;
    }

    program = &object->programs[WorkGraphIndex];
    return program->levels[0].nodes_count;
}

static D3D12_NODE_ID * STDMETHODCALLTYPE d3d12_work_graph_properties_GetEntrypointID(
        d3d12_work_graph_properties_iface *iface,
        D3D12_NODE_ID *ret,
        UINT WorkGraphIndex,
        UINT EntrypointIndex)
{
    struct d3d12_wg_state_object *object = impl_from_ID3D12WorkGraphProperties(iface);
    const struct d3d12_wg_state_object_program *program;
    TRACE("iface %p, ret %p, WorkGraphIndex %u, EntrypointIndex %u\n", iface, ret, WorkGraphIndex, EntrypointIndex);

    if (WorkGraphIndex >= object->programs_count)
    {
        /* amdgpu-wddm fork: {NULL, 0}, not a NULL pointer, which the caller dereferences. */
        ERR("WorkGraphIndex %u is out of bound.\n", WorkGraphIndex);
        ret->Name = NULL;
        ret->ArrayIndex = 0;
        return ret;
    }

    program = &object->programs[WorkGraphIndex];
    if (EntrypointIndex >= program->levels[0].nodes_count)
    {
        ERR("EntrypointIndex %u out of range.\n", EntrypointIndex);
        ret->Name = NULL;
        ret->ArrayIndex = 0;
        return ret;
    }

    ret->Name = program->pipelines[program->levels[0].nodes[EntrypointIndex]].name;
    ret->ArrayIndex = program->pipelines[program->levels[0].nodes[EntrypointIndex]].array_index;
    return ret;
}

static UINT STDMETHODCALLTYPE d3d12_work_graph_properties_GetEntrypointIndex(
        d3d12_work_graph_properties_iface *iface,
        UINT WorkGraphIndex,
        D3D12_NODE_ID NodeID)
{
    struct d3d12_wg_state_object *object = impl_from_ID3D12WorkGraphProperties(iface);
    const struct d3d12_wg_state_object_program *program;
    unsigned int i;

    TRACE("iface %p, WorkGraphIndex %u, NodeID.Name %s, NodeID.ArrayIndex %u!\n",
            iface, WorkGraphIndex, debugstr_w(NodeID.Name), NodeID.ArrayIndex);

    if (WorkGraphIndex >= object->programs_count)
    {
        ERR("WorkGraphIndex %u is out of bound.\n", WorkGraphIndex);
        return -1u;
    }

    program = &object->programs[WorkGraphIndex];

    for (i = 0; i < program->levels[0].nodes_count; i++)
    {
        unsigned int node_index = program->levels[0].nodes[i];
        if (vkd3d_export_strequal(program->pipelines[node_index].name, NodeID.Name) &&
                program->pipelines[node_index].array_index == NodeID.ArrayIndex)
        {
            return i;
        }
    }

    return -1;
}

static UINT STDMETHODCALLTYPE d3d12_work_graph_properties_GetEntrypointRecordSizeInBytes(
        d3d12_work_graph_properties_iface *iface,
        UINT WorkGraphIndex,
        UINT EntrypointIndex)
{
    struct d3d12_wg_state_object *object = impl_from_ID3D12WorkGraphProperties(iface);
    const struct d3d12_wg_state_object_program *program;
    unsigned int node_index;
    TRACE("iface %p, WorkGraphIndex %u, EntrypointIndex %u!\n", iface, WorkGraphIndex, EntrypointIndex);

    if (WorkGraphIndex >= object->programs_count)
    {
        ERR("WorkGraphIndex %u is out of bound.\n", WorkGraphIndex);
        return -1u;
    }

    program = &object->programs[WorkGraphIndex];

    if (EntrypointIndex >= program->levels[0].nodes_count)
    {
        ERR("EntrypointIndex %u out of range.\n", EntrypointIndex);
        return -1u;
    }

    node_index = program->levels[0].nodes[EntrypointIndex];
    /* amdgpu-wddm fork: the application record size, not the internal stride. */
    return program->entry_points[node_index].node_input->record_size;
}

static void STDMETHODCALLTYPE d3d12_work_graph_properties_GetWorkGraphMemoryRequirements(
        d3d12_work_graph_properties_iface *iface,
        UINT WorkGraphIndex,
        D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS *pWorkGraphMemoryRequirements)
{
    struct d3d12_wg_state_object *object = impl_from_ID3D12WorkGraphProperties(iface);
    TRACE("iface %p, WorkGraphIndex %u, pWorkGraphMemoryRequirements %p\n", iface, WorkGraphIndex, pWorkGraphMemoryRequirements);
    if (WorkGraphIndex >= object->programs_count)
    {
        ERR("WorkGraphIndex %u is out of bound.\n", WorkGraphIndex);
        memset(pWorkGraphMemoryRequirements, 0, sizeof(*pWorkGraphMemoryRequirements));
        return;
    }

    pWorkGraphMemoryRequirements->MinSizeInBytes = object->programs[WorkGraphIndex].min_backing_size;
    pWorkGraphMemoryRequirements->MaxSizeInBytes = object->programs[WorkGraphIndex].max_backing_size;
    pWorkGraphMemoryRequirements->SizeGranularityInBytes = VKD3D_WORKGRAPH_BACKING_GRANULARITY;
    TRACE("Required scratch size: %"PRIu64" bytes.\n", pWorkGraphMemoryRequirements->MinSizeInBytes);
}

static UINT STDMETHODCALLTYPE d3d12_work_graph_properties_GetEntrypointRecordAlignmentInBytes(
        d3d12_work_graph_properties_iface *iface,
        UINT WorkGraphIndex,
        UINT EntrypointIndex)
{
    FIXME("iface %p, WorkGraphIndex %u, EntrypointIndex %u, stub!\n", iface, WorkGraphIndex, EntrypointIndex);
    /* Do we need to be more specific? */
    return 16;
}

static CONST_VTBL struct ID3D12WorkGraphPropertiesVtbl d3d12_work_graph_properties_vtbl =
{
    /* IUnknown methods */
    d3d12_work_graph_properties_QueryInterface,
    d3d12_work_graph_properties_AddRef,
    d3d12_work_graph_properties_Release,
    /* ID3D12WorkGraphProperties methods */
    d3d12_work_graph_properties_GetNumWorkGraphs,
    d3d12_work_graph_properties_GetProgramName,
    d3d12_work_graph_properties_GetWorkGraphIndex,
    d3d12_work_graph_properties_GetNumNodes,
    d3d12_work_graph_properties_GetNodeID,
    d3d12_work_graph_properties_GetNodeIndex,
    d3d12_work_graph_properties_GetNodeLocalRootArgumentsTableIndex,
    d3d12_work_graph_properties_GetNumEntrypoints,
    d3d12_work_graph_properties_GetEntrypointID,
    d3d12_work_graph_properties_GetEntrypointIndex,
    d3d12_work_graph_properties_GetEntrypointRecordSizeInBytes,
    d3d12_work_graph_properties_GetWorkGraphMemoryRequirements,
    d3d12_work_graph_properties_GetEntrypointRecordAlignmentInBytes,
};

struct d3d12_wg_state_object_spec_constant_tmp
{
    VkSpecializationMapEntry *map_entries;
    uint32_t *spec_data;
    size_t map_entries_size;
    size_t spec_data_count;
    size_t spec_data_size;
};

static void d3d12_wg_set_spec(struct d3d12_wg_state_object_spec_constant_tmp *tmp,
        uint32_t *index, uint32_t id, uint32_t value)
{
    uint32_t i = (*index)++;
    tmp->map_entries[i].constantID = id;
    tmp->map_entries[i].offset = i * sizeof(uint32_t);
    tmp->map_entries[i].size = sizeof(uint32_t);
    tmp->spec_data[i] = value;
}

/* Routing may use an unrolled depth slot. Presence always refers to the original
 * graph, and a recursive output has no target on its last invocation. */
static HRESULT d3d12_wg_specialize_outputs(struct d3d12_wg_state_object_program *program,
        const struct d3d12_wg_state_object_data *data, uint32_t slot,
        struct d3d12_wg_state_object_spec_constant_tmp *tmp, uint32_t *index)
{
    uint32_t source = program->slot_entry[slot], depth = program->slot_depth[slot];
    const struct vkd3d_shader_library_entry_point *entry = &data->entry_points[source];
    const struct vkd3d_shader_node_output_data *output;
    const struct d3d12_wg_output_range *range;
    uint32_t i, j, route, mask, span;
    bool wide;

    *index = 0;
    for (i = 0; i < entry->node_outputs_count; i++)
    {
        output = &entry->node_outputs[i];
        range = &program->links[source].outputs[i];
        wide = output->node_array_size > 32;
        route = range->base;
        span = range->span;
        mask = 0;
        if (range->missing_tail)
            return E_INVALIDARG;
        for (j = 0; j < range->span; j++)
        {
            uint32_t target = range->base + j;
            if (!program->node_in_graph[target])
            {
                if (!range->sparse)
                    return E_INVALIDARG;
                continue;
            }
            if (target == source)
            {
                if (depth >= entry->node_input->recursion_factor)
                {
                    span = 0;
                    continue;
                }
                route = d3d12_wg_state_object_program_depth_slot(program, source, depth + 1) - j;
            }
            if (!wide)
                mask |= 1u << j;
        }

        d3d12_wg_set_spec(tmp, index, output->node_index_spec_constant_id, route);
        d3d12_wg_set_spec(tmp, index, output->node_presence_spec_constant_id, wide ? range->base : mask);
        if (wide)
        {
            d3d12_wg_set_spec(tmp, index, output->node_span_spec_constant_id, span);
            program->needs_presence_table = true;
        }
    }
    return S_OK;
}

enum d3d12_wg_spec_offset
{
    WG_SPEC_IS_ENTRY_POINT = 0,
    WG_SPEC_IS_INDIRECT_BDA_STRIDE,
    WG_SPEC_COUNT_NON_BROADCAST,
    WG_SPEC_IS_STATIC_BROADCAST = WG_SPEC_COUNT_NON_BROADCAST,
    WG_SPEC_IS_GRID_IS_UPPER_BOUND,
    WG_SPEC_COUNT_BROADCAST
};

static HRESULT d3d12_wg_prepare_spec(struct d3d12_wg_state_object_program *program,
        const struct d3d12_wg_state_object_data *data, uint32_t slot,
        struct d3d12_wg_state_object_spec_constant_tmp *tmp, VkSpecializationInfo *info,
        uint32_t *mode_offset)
{
    const struct vkd3d_shader_library_entry_point *entry = &data->entry_points[program->slot_entry[slot]];
    const struct vkd3d_shader_node_input_data *input = entry->node_input;
    bool is_broadcast = input->launch_type == VKD3D_SHADER_NODE_LAUNCH_TYPE_BROADCASTING;
    uint32_t i, index;
    HRESULT hr;

    if (entry->node_outputs_count > (UINT32_MAX / sizeof(uint32_t) - WG_SPEC_COUNT_BROADCAST - 4) / 3)
        return E_INVALIDARG;
    tmp->spec_data_count = 2 * entry->node_outputs_count;
    for (i = 0; i < entry->node_outputs_count; i++)
        tmp->spec_data_count += entry->node_outputs[i].node_array_size > 32;

    /* Workgroup size is also a spec constant. */
    if (entry->node_input->launch_type == VKD3D_SHADER_NODE_LAUNCH_TYPE_THREAD)
        tmp->spec_data_count += 1;

    if (is_broadcast)
    {
        for (i = 0; i < 3; i++)
        {
            if (input->max_broadcast_grid_spec_id[i] != UINT32_MAX)
                tmp->spec_data_count += 1;
        }
    }

    tmp->spec_data_count += is_broadcast ? WG_SPEC_COUNT_BROADCAST : WG_SPEC_COUNT_NON_BROADCAST;

    if (tmp->spec_data_count > SIZE_MAX / sizeof(*tmp->map_entries) ||
            !vkd3d_array_reserve((void **)&tmp->spec_data, &tmp->spec_data_size,
                    tmp->spec_data_count, sizeof(*tmp->spec_data)) ||
            !vkd3d_array_reserve((void **)&tmp->map_entries, &tmp->map_entries_size,
                    tmp->spec_data_count, sizeof(*tmp->map_entries)))
        return E_OUTOFMEMORY;

    if (FAILED(hr = d3d12_wg_specialize_outputs(program, data, slot, tmp, &index)))
        return hr;
    if (input->launch_type == VKD3D_SHADER_NODE_LAUNCH_TYPE_THREAD)
        d3d12_wg_set_spec(tmp, &index, input->thread_group_size_spec_id[0], THREAD_COALESCE_COUNT);
    if (is_broadcast)
    {
        const struct d3d12_wg_node_broadcast *broadcast = &program->node_broadcast[program->slot_entry[slot]];
        for (i = 0; i < 3; i++)
        {
            if (input->max_broadcast_grid_spec_id[i] != UINT32_MAX)
                d3d12_wg_set_spec(tmp, &index, input->max_broadcast_grid_spec_id[i], broadcast->grid[i]);
        }
    }

    /* Each pipeline variant changes only the trailing mode values. */
    *mode_offset = index;
    d3d12_wg_set_spec(tmp, &index, input->is_entry_point_spec_id, 0);
    d3d12_wg_set_spec(tmp, &index, input->is_indirect_bda_stride_program_entry_spec_id, 0);
    if (is_broadcast)
    {
        d3d12_wg_set_spec(tmp, &index, input->is_static_broadcast_node_spec_id, 0);
        d3d12_wg_set_spec(tmp, &index, input->dispatch_grid_is_upper_bound_spec_id, 0);
    }
    assert(index == tmp->spec_data_count);
    info->pData = tmp->spec_data;
    info->dataSize = index * sizeof(uint32_t);
    info->pMapEntries = tmp->map_entries;
    info->mapEntryCount = index;
    return S_OK;
}

static void d3d12_wg_configure_stage_subgroup_size(struct d3d12_device *device,
        const struct vkd3d_shader_meta *meta, enum vkd3d_shader_node_launch_type launch_type,
        VkPipelineShaderStageCreateInfo *stage_desc,
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo *required_subgroup_size_info)
{
    bool override_subgroup_size = false;
    uint32_t subgroup_size_alignment;
    uint32_t effective_wg_x;

    if (!((meta->flags & VKD3D_SHADER_META_FLAG_USES_SUBGROUP_OPERATIONS) || meta->cs_wave_size_min))
        return;

    subgroup_size_alignment = device->d3d12_caps.options1.WaveLaneCountMax;
    stage_desc->flags |= VK_PIPELINE_SHADER_STAGE_CREATE_ALLOW_VARYING_SUBGROUP_SIZE_BIT;

    memset(required_subgroup_size_info, 0, sizeof(*required_subgroup_size_info));
    required_subgroup_size_info->sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;

    if (VKD3D_CONFIG_FLAG_IS_SET(DEBUG_WAVE64_SIMULATION) ||
            ((meta->cs_wave_size_min <= 64 || vkd3d_application_has_broken_wave128()) &&
             device->d3d12_caps.options1.WaveLaneCountMin == 64 &&
             device->d3d12_caps.options1.WaveLaneCountMax > 64 &&
             d3d12_device_supports_required_subgroup_size_for_stage(device, VK_SHADER_STAGE_COMPUTE_BIT)))
    {
        subgroup_size_alignment = 64;
        override_subgroup_size = true;
    }
    else if (meta->cs_wave_size_preferred &&
            meta->cs_wave_size_preferred >= device->d3d12_caps.options1.WaveLaneCountMin &&
            meta->cs_wave_size_preferred <= device->d3d12_caps.options1.WaveLaneCountMax)
    {
        subgroup_size_alignment = meta->cs_wave_size_preferred;
        override_subgroup_size = true;
    }
    else if (meta->cs_wave_size_max &&
            meta->cs_wave_size_max < device->d3d12_caps.options1.WaveLaneCountMin)
    {
        assert(meta->flags & VKD3D_SHADER_META_FLAG_ALLOW_WAVE32);
    }
    else if (meta->cs_wave_size_min && (
            meta->cs_wave_size_min > device->d3d12_caps.options1.WaveLaneCountMin ||
            meta->cs_wave_size_max < device->d3d12_caps.options1.WaveLaneCountMax))
    {
        if (device->device_info.properties2.properties.vendorID == VKD3D_VENDOR_ID_INTEL)
            subgroup_size_alignment = max(meta->cs_wave_size_min, device->d3d12_caps.options1.WaveLaneCountMin);
        else
            subgroup_size_alignment = min(meta->cs_wave_size_max, device->d3d12_caps.options1.WaveLaneCountMax);
        override_subgroup_size = true;
    }
    else if (VKD3D_CONFIG_FLAG_IS_SET(FORCE_MINIMUM_SUBGROUP_SIZE) &&
            d3d12_device_supports_required_subgroup_size_for_stage(device, VK_SHADER_STAGE_COMPUTE_BIT))
    {
        subgroup_size_alignment = device->d3d12_caps.options1.WaveLaneCountMin;
        override_subgroup_size = true;
    }

    required_subgroup_size_info->requiredSubgroupSize = subgroup_size_alignment;

    effective_wg_x = launch_type == VKD3D_SHADER_NODE_LAUNCH_TYPE_THREAD ?
            THREAD_COALESCE_COUNT : meta->cs_workgroup_size[0];
    if (effective_wg_x && !(effective_wg_x % subgroup_size_alignment))
        stage_desc->flags |= VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;

    if (override_subgroup_size)
    {
        if (device->device_info.vulkan_1_3_properties.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT)
            vk_prepend_struct(stage_desc, required_subgroup_size_info);
        stage_desc->flags &= ~VK_PIPELINE_SHADER_STAGE_CREATE_ALLOW_VARYING_SUBGROUP_SIZE_BIT;
    }
}

static HRESULT d3d12_wg_state_object_compile_pipeline(
        struct d3d12_wg_state_object *object,
        struct d3d12_wg_state_object_data *data,
        struct d3d12_wg_state_object_program *program,
        unsigned int entry_point_index,
        struct d3d12_wg_state_object_spec_constant_tmp *tmp)
{
    const struct vkd3d_vk_device_procs *vk_procs = &object->device->vk_procs;
    const struct vkd3d_shader_library_entry_point *entry;
    const struct d3d12_wg_state_object_module *module;
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo required_subgroup_size_info;
    VkComputePipelineCreateInfo pipeline_info;
    VkPipelineCreateFlags2CreateInfo flags2;
    VkSpecializationInfo spec_info;
    uint32_t spec_constant_index;
    bool is_broadcast;
    HRESULT hr;
    VkResult vr;

    /* Already compiled PSO. */
    if (program->pipelines[entry_point_index].vk_non_entry_pipeline != VK_NULL_HANDLE)
        return S_OK;

    memset(&pipeline_info, 0, sizeof(pipeline_info));
    pipeline_info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pipeline_info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    pipeline_info.stage.pSpecializationInfo = &spec_info;
    pipeline_info.stage.pName = "main";
    pipeline_info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;

    entry = &data->entry_points[program->slot_entry[entry_point_index]];
    module = &object->modules[program->module_indices[program->slot_entry[entry_point_index]]];
    is_broadcast = entry->node_input->launch_type == VKD3D_SHADER_NODE_LAUNCH_TYPE_BROADCASTING;

    /* TODO: These can be overridden during compilation. */
    program->pipelines[entry_point_index].name = vkd3d_dup_entry_point(entry->node_input->node_id);
    program->pipelines[entry_point_index].array_index = entry->node_input->node_array_index;

    if (FAILED(hr = d3d12_wg_prepare_spec(program, data, entry_point_index, tmp, &spec_info, &spec_constant_index)))
        return hr;

    pipeline_info.stage.module = module->vk_module;
    if (module->mappings)
        pipeline_info.stage.pNext = &module->mappings->mapping_info;

    d3d12_wg_configure_stage_subgroup_size(object->device, &module->meta,
            entry->node_input->launch_type, &pipeline_info.stage, &required_subgroup_size_info);

    memset(&flags2, 0, sizeof(flags2));
    flags2.sType = VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO;
    flags2.flags = VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT | pipeline_info.flags;
    pipeline_info.flags = 0;
    vk_prepend_struct(&pipeline_info, &flags2);

    /* CPU node entry, static payload. */
    if (is_broadcast)
    {
        tmp->spec_data[spec_constant_index + WG_SPEC_IS_ENTRY_POINT] = 1;
        tmp->spec_data[spec_constant_index + WG_SPEC_IS_INDIRECT_BDA_STRIDE] = 0;
        tmp->spec_data[spec_constant_index + WG_SPEC_IS_GRID_IS_UPPER_BOUND] = 0;
        tmp->spec_data[spec_constant_index + WG_SPEC_IS_STATIC_BROADCAST] = 1;

        vr = VK_CALL(vkCreateComputePipelines(object->device->vk_device,
                VK_NULL_HANDLE, 1, &pipeline_info, NULL,
                &program->pipelines[entry_point_index].vk_static_cpu_node_entry_pipeline));

        if (vr < 0)
        {
            ERR("Failed to create pipeline, vr %d\n", vr);
            return hresult_from_vk_result(vr);
        }
    }

    /* CPU node entry, multiple payloads. */
    tmp->spec_data[spec_constant_index + WG_SPEC_IS_INDIRECT_BDA_STRIDE] = 0;
    tmp->spec_data[spec_constant_index + WG_SPEC_IS_ENTRY_POINT] = 1;

    if (is_broadcast)
    {
        tmp->spec_data[spec_constant_index +
                WG_SPEC_IS_GRID_IS_UPPER_BOUND] = program->node_broadcast[program->slot_entry[entry_point_index]].is_upper_bound;
        tmp->spec_data[spec_constant_index + WG_SPEC_IS_STATIC_BROADCAST] = 0;
    }

    vr = VK_CALL(vkCreateComputePipelines(object->device->vk_device,
            VK_NULL_HANDLE, 1, &pipeline_info, NULL,
            &program->pipelines[entry_point_index].vk_cpu_node_entry_pipeline));
    if (vr < 0)
    {
        ERR("Failed to create pipeline, vr %d\n", vr);
        return hresult_from_vk_result(vr);
    }

    /* GPU entry */
    tmp->spec_data[spec_constant_index + WG_SPEC_IS_INDIRECT_BDA_STRIDE] = 1;
    tmp->spec_data[spec_constant_index + WG_SPEC_IS_ENTRY_POINT] = 1;

    if (is_broadcast)
    {
        tmp->spec_data[spec_constant_index +
                WG_SPEC_IS_GRID_IS_UPPER_BOUND] = program->node_broadcast[program->slot_entry[entry_point_index]].is_upper_bound;
        tmp->spec_data[spec_constant_index + WG_SPEC_IS_STATIC_BROADCAST] = 0;
    }

    vr = VK_CALL(vkCreateComputePipelines(object->device->vk_device,
            VK_NULL_HANDLE, 1, &pipeline_info, NULL,
            &program->pipelines[entry_point_index].vk_gpu_node_entry_pipeline));
    if (vr < 0)
    {
        ERR("Failed to create pipeline, vr %d\n", vr);
        return hresult_from_vk_result(vr);
    }

    /* Non-entry node */
    tmp->spec_data[spec_constant_index + WG_SPEC_IS_ENTRY_POINT] = 0;
    tmp->spec_data[spec_constant_index + WG_SPEC_IS_INDIRECT_BDA_STRIDE] = 0;

    if (is_broadcast)
    {
        tmp->spec_data[spec_constant_index +
                WG_SPEC_IS_GRID_IS_UPPER_BOUND] = program->node_broadcast[program->slot_entry[entry_point_index]].is_upper_bound;
        tmp->spec_data[spec_constant_index + WG_SPEC_IS_STATIC_BROADCAST] = 0;
    }

    vr = VK_CALL(vkCreateComputePipelines(object->device->vk_device,
            VK_NULL_HANDLE, 1, &pipeline_info, NULL,
            &program->pipelines[entry_point_index].vk_non_entry_pipeline));
    if (vr < 0)
    {
        ERR("Failed to create pipeline, vr %d\n", vr);
        return hresult_from_vk_result(vr);
    }

    assert(spec_constant_index + (is_broadcast ? WG_SPEC_COUNT_BROADCAST : WG_SPEC_COUNT_NON_BROADCAST) == tmp->spec_data_count);

    return S_OK;
}

static bool d3d12_wg_add_u64(uint64_t *sum, uint64_t value)
{
    if (value > UINT64_MAX - *sum)
        return false;
    *sum += value;
    return true;
}

static bool d3d12_wg_state_object_program_compute_v1_slot_w(
        const struct d3d12_wg_state_object_program *program,
        const struct d3d12_wg_state_object_data *data,
        unsigned int slot, unsigned int producer_level,
        uint64_t w_total[VKD3D_WG_V1_COMP_COUNT],
        uint64_t (*w_per_target)[VKD3D_WG_V1_COMP_COUNT])
{
    const struct vkd3d_shader_library_entry_point *entry = &data->entry_points[program->slot_entry[slot]];
    struct vkd3d_wg_v1_output_desc stack_outputs[16], *outputs = stack_outputs;
    const struct vkd3d_shader_node_input_data *target;
    const struct d3d12_wg_output_range *range;
    unsigned int i, j;
    bool ok;

    if (!entry->node_input || !entry->node_outputs_count)
        return vkd3d_wg_v1_compute_slot_w(NULL, 0, w_total, w_per_target);

    if (entry->node_outputs_count > ARRAY_SIZE(stack_outputs))
    {
        if (!(outputs = vkd3d_calloc(entry->node_outputs_count, sizeof(*outputs))))
            return false;
    }
    else
    {
        memset(outputs, 0, entry->node_outputs_count * sizeof(*outputs));
    }

    for (i = 0; i < entry->node_outputs_count; i++)
    {
        uint32_t max_stride = 0;
        bool has_live = false;

        range = &program->links[program->slot_entry[slot]].outputs[i];
        for (j = 0; j < range->span; j++)
        {
            uint32_t node_index = range->base + j;
            if (!program->node_in_graph[node_index])
                continue;
            target = data->entry_points[node_index].node_input;
            if (node_index == program->slot_entry[slot] && program->slot_depth[slot] >= target->recursion_factor)
                continue;
            has_live = true;
            if (target->payload_stride > max_stride)
                max_stride = target->payload_stride;
        }

        outputs[i].max_records = range->max_records;
        outputs[i].max_target_stride = max_stride;
        outputs[i].shared_owner = range->shared_owner;
        outputs[i].target_level = producer_level + 1;
        outputs[i].shared_budget = range->shared_budget;
        outputs[i].has_live_target = has_live;
    }

    ok = vkd3d_wg_v1_compute_slot_w(outputs, entry->node_outputs_count, w_total, w_per_target);
    if (outputs != stack_outputs)
        vkd3d_free(outputs);
    return ok;
}

/* This layout sizes the physical backing for shared-input owners and readers.
 * It does not enforce the separate D3D12 node-output definition limit that
 * multiplies an output's cost by the number of nodes sharing its target input. */
static HRESULT d3d12_wg_state_object_program_build_v1_layout(
        struct d3d12_wg_state_object_program *program,
        const struct d3d12_wg_state_object_data *data)
{
    uint64_t p_min[VKD3D_WG_V1_MAX_LEVELS], e_min[VKD3D_WG_V1_MAX_LEVELS], o_min[VKD3D_WG_V1_MAX_LEVELS];
    uint64_t w_per_target[VKD3D_WG_V1_MAX_LEVELS][VKD3D_WG_V1_COMP_COUNT];
    uint64_t w_total[VKD3D_WG_V1_COMP_COUNT];
    struct vkd3d_wg_v1_fixed_params fixed_params;
    uint32_t level, i, j, t, occ_cursor = 0, owner_cursor = 0, reader_cursor = 0;
    uint64_t max_l0_record_size = 0;

    memset(&fixed_params, 0, sizeof(fixed_params));
    memset(p_min, 0, sizeof(p_min));
    memset(e_min, 0, sizeof(e_min));
    memset(o_min, 0, sizeof(o_min));
    memset(program->v1_level_desc, 0, sizeof(program->v1_level_desc));

    fixed_params.num_levels = program->num_levels;
    fixed_params.num_pipelines = program->num_pipelines;

    for (level = 0; level < program->num_levels; level++)
    {
        const struct d3d12_workgraph_level_execution *exec = &program->levels[level];
        uint32_t empty_cnt = 0;

        fixed_params.level_owner_counts[level] = (uint32_t)exec->nodes_count;
        fixed_params.total_owners += (uint32_t)exec->nodes_count;
        fixed_params.total_readers += (uint32_t)exec->shared_nodes_count;
        fixed_params.total_occurrences += (uint32_t)(exec->nodes_count + exec->shared_nodes_count);

        for (i = 0; i < exec->nodes_count; i++)
        {
            const struct vkd3d_shader_node_input_data *inp =
                    data->entry_points[program->slot_entry[exec->nodes[i]]].node_input;
            if (inp && !inp->payload_stride)
                empty_cnt++;
            if (level == 0 && inp && inp->record_size > max_l0_record_size)
                max_l0_record_size = inp->record_size;
        }
        fixed_params.level_empty_counts[level] = empty_cnt;
    }

    program->v1_slot_meta = vkd3d_calloc(max(program->num_pipelines, 1u), sizeof(*program->v1_slot_meta));
    program->v1_level_owners = vkd3d_calloc(max(fixed_params.total_owners, 1u), sizeof(*program->v1_level_owners));
    program->v1_owner_readers = vkd3d_calloc(max(fixed_params.total_readers, 1u), sizeof(*program->v1_owner_readers));
    if (!program->v1_slot_meta || !program->v1_level_owners || !program->v1_owner_readers)
        return E_OUTOFMEMORY;

    program->v1_level_owners_count = fixed_params.total_owners;
    program->v1_owner_readers_count = fixed_params.total_readers;
    program->v1_total_occurrences = fixed_params.total_occurrences;

    for (i = 0; i < program->num_pipelines; i++)
    {
        const struct vkd3d_shader_node_input_data *inp = data->entry_points[program->slot_entry[i]].node_input;
        const struct d3d12_wg_node_broadcast *bc = &program->node_broadcast[program->slot_entry[i]];
        struct vkd3d_wg_v1_slot_meta *meta = &program->v1_slot_meta[i];

        if (!inp)
            continue;

        meta->launch_type = inp->launch_type;
        if (inp->launch_type == VKD3D_SHADER_NODE_LAUNCH_TYPE_COALESCING)
            meta->coalesce_factor = max(inp->coalesce_factor, 1u);
        else if (inp->launch_type == VKD3D_SHADER_NODE_LAUNCH_TYPE_THREAD)
            meta->coalesce_factor = THREAD_COALESCE_COUNT;
        else
            meta->coalesce_factor = 1u;

        meta->payload_stride = inp->payload_stride;
        meta->record_size = inp->record_size;
        meta->grid_x = bc->grid[0] ? bc->grid[0] : 1u;
        meta->grid_y = bc->grid[1] ? bc->grid[1] : 1u;
        meta->grid_z = bc->grid[2] ? bc->grid[2] : 1u;
        meta->grid_flags = (bc->is_upper_bound ? 1u : 0u) |
                ((inp->dispatch_grid_components & 3u) << 1) |
                (inp->dispatch_grid_type_bits == 32 ? 8u : 0u);
        meta->grid_offset = inp->dispatch_grid_offset;

        if (!d3d12_wg_state_object_program_compute_v1_slot_w(program, data, i, 0, w_total, NULL))
            return E_INVALIDARG;
        meta->w_payload = w_total[VKD3D_WG_V1_COMP_PAYLOAD];
        meta->w_entries = w_total[VKD3D_WG_V1_COMP_ENTRIES];
        meta->w_offsets = w_total[VKD3D_WG_V1_COMP_OFFSETS];
    }

    for (level = 0; level < program->num_levels; level++)
    {
        const struct d3d12_workgraph_level_execution *exec = &program->levels[level];
        struct vkd3d_wg_v1_level_desc *ld = &program->v1_level_desc[level];
        uint32_t empty_local = 0;

        ld->owner_table_offset = owner_cursor;
        ld->owner_count = (uint32_t)exec->nodes_count;
        ld->empty_count = fixed_params.level_empty_counts[level];
        ld->occ_base = occ_cursor;
        ld->occ_count = (uint32_t)(exec->nodes_count + exec->shared_nodes_count);

        for (i = 0; i < exec->nodes_count; i++)
        {
            uint32_t slot = exec->nodes[i];
            const struct vkd3d_shader_node_input_data *inp = data->entry_points[program->slot_entry[slot]].node_input;
            struct vkd3d_wg_v1_owner_entry *oe = &program->v1_level_owners[owner_cursor++];

            oe->slot = slot;
            oe->occ_idx = occ_cursor + i;
            oe->reader_table_offset = reader_cursor;
            oe->reader_count = 0;
            oe->empty_local_idx = (inp && !inp->payload_stride) ? empty_local++ : UINT32_MAX;

            for (j = 0; j < exec->shared_nodes_count; j++)
            {
                if (exec->shared_nodes[j].node_payload_index == slot)
                {
                    struct vkd3d_wg_v1_reader_entry *re = &program->v1_owner_readers[reader_cursor++];
                    re->slot = exec->shared_nodes[j].node_pipeline_index;
                    re->occ_idx = occ_cursor + (uint32_t)exec->nodes_count + j;
                    oe->reader_count++;
                }
            }
        }

        occ_cursor += ld->occ_count;

        for (i = 0; i < exec->nodes_count + exec->shared_nodes_count; i++)
        {
            uint32_t slot = i < exec->nodes_count ?
                    exec->nodes[i] : exec->shared_nodes[i - exec->nodes_count].node_pipeline_index;

            if (!d3d12_wg_state_object_program_compute_v1_slot_w(program, data, slot, level, w_total, w_per_target))
                return E_INVALIDARG;

            for (t = level + 1; t < program->num_levels; t++)
            {
                p_min[t] = max(p_min[t], w_per_target[t][VKD3D_WG_V1_COMP_PAYLOAD]);
                e_min[t] = max(e_min[t], w_per_target[t][VKD3D_WG_V1_COMP_ENTRIES]);
                o_min[t] = max(o_min[t], w_per_target[t][VKD3D_WG_V1_COMP_OFFSETS]);
            }
        }
    }

    if (!vkd3d_wg_v1_compute_requirements(&fixed_params, p_min, e_min, o_min, max_l0_record_size, &program->v1_req))
        return E_INVALIDARG;

    for (level = 1; level < program->num_levels; level++)
        program->v1_level_desc[level].pool_state_byte_off = program->v1_req.fixed.pool_state_level_offset[level];

    return S_OK;
}

static HRESULT d3d12_wg_state_object_compile_program(
        struct d3d12_wg_state_object *object,
        struct d3d12_wg_state_object_data *data,
        struct d3d12_wg_state_object_program *program)
{
    struct d3d12_wg_multi_input_config multi_input_config;
    struct d3d12_wg_state_object_spec_constant_tmp tmp;
    unsigned int level;
    HRESULT hr = S_OK;
    unsigned int i;

    memset(&tmp, 0, sizeof(tmp));
    program->pipelines = vkd3d_calloc(program->num_pipelines, sizeof(*program->pipelines));
    program->coalesce_dividers_or_amp = vkd3d_calloc(program->num_pipelines, sizeof(int32_t));
    program->share_mapping = vkd3d_malloc(program->num_pipelines * sizeof(uint32_t));
    program->payload_expander_meta = vkd3d_calloc(program->num_pipelines, sizeof(struct d3d12_wg_payload_expander_meta));
    if (d3d12_wg_fault_injected("program", UINT_MAX))
    {
        vkd3d_free(program->share_mapping);
        program->share_mapping = NULL;
    }
    if (!program->pipelines || !program->coalesce_dividers_or_amp ||
            !program->share_mapping || !program->payload_expander_meta)
        return E_OUTOFMEMORY;

    for (i = 0; i < program->num_pipelines; i++)
        program->share_mapping[i] = UINT32_MAX;

    d3d12_wg_get_multi_input_config(&multi_input_config);

    /* Variant 1 uses non-compacting linear payload offset expansion per level. */
    program->compact_broadcast_nodes_with_max_grid = false;

    for (i = 0; i < program->num_pipelines; i++)
    {
        const struct vkd3d_shader_node_input_data *node_input = data->entry_points[program->slot_entry[i]].node_input;
        const struct d3d12_wg_node_broadcast *broadcast = &program->node_broadcast[program->slot_entry[i]];
        struct d3d12_wg_payload_expander_meta *meta;

        if (!node_input)
            continue;

        switch (node_input->launch_type)
        {
            case VKD3D_SHADER_NODE_LAUNCH_TYPE_BROADCASTING:
            {
                uint32_t max_amplification = broadcast->grid[0] * broadcast->grid[1] * broadcast->grid[2];
                max_amplification = min(max_amplification, MAX_AMPLIFICATION_RATE);
                if (!broadcast->is_upper_bound)
                    max_amplification |= 1u << 30;
                program->coalesce_dividers_or_amp[i] = -(int)max_amplification;
                break;
            }

            case VKD3D_SHADER_NODE_LAUNCH_TYPE_THREAD:
                program->coalesce_dividers_or_amp[i] = THREAD_COALESCE_COUNT;
                break;

            case VKD3D_SHADER_NODE_LAUNCH_TYPE_COALESCING:
                program->coalesce_dividers_or_amp[i] = (int)node_input->coalesce_factor;
                break;

            default:
                return E_INVALIDARG;
        }

        meta = &program->payload_expander_meta[i];
        meta->payload_stride = node_input->payload_stride;
        meta->grid_is_upper_bound = broadcast->is_upper_bound ? 1 : 0;

        if (broadcast->is_upper_bound)
        {
            meta->grid_offset_or_count = node_input->dispatch_grid_offset;
        }
        else
        {
            uint32_t total_wgs = broadcast->grid[0] *
                    broadcast->grid[1] *
                    broadcast->grid[2];
            meta->grid_offset_or_count = total_wgs;
        }

        if (node_input->node_track_rw_input_sharing)
        {
            meta->group_components_u32 = node_input->dispatch_grid_type_bits == 32;
            meta->group_components = node_input->dispatch_grid_components;
        }

        meta->rw_group_tracking = node_input->node_track_rw_input_sharing;
        meta->group_compact_broadcast = 0;

        if (i < program->num_nodes && program->links[i].share_input_node != UINT32_MAX &&
                program->node_in_graph[program->links[i].share_input_node])
        {
            program->share_mapping[i] = program->links[i].share_input_node;
        }
    }

    vkd3d_meta_get_workgraph_payload_offset_pipeline(&object->device->meta_ops,
            &program->payload_offset_expander);
    vkd3d_meta_get_workgraph_v1_pipelines(&object->device->meta_ops,
            &program->v1_l0_admit, &program->v1_admit,
            &program->v1_finalize, &program->v1_loop_tail);

    if (FAILED(hr = d3d12_wg_state_object_program_build_v1_layout(program, data)))
        goto fail;

    program->required_scratch_size = program->v1_req.fixed.fixed_size;
    program->min_backing_size = program->v1_req.min_backing_size;
    program->max_backing_size = program->v1_req.max_backing_size;
    program->packed_limit = multi_input_config.packed_limit;

    for (level = 0; level < program->num_levels; level++)
    {
        const struct d3d12_workgraph_level_execution *exec = &program->levels[level];
        for (i = 0; i < exec->nodes_count; i++)
        {
            if (d3d12_wg_fault_injected("pipeline", exec->nodes[i]))
            {
                hr = E_OUTOFMEMORY;
                goto fail;
            }
            if (FAILED(hr = d3d12_wg_state_object_compile_pipeline(object, data, program, exec->nodes[i], &tmp)))
                goto fail;
        }

        for (i = 0; i < exec->shared_nodes_count; i++)
            if (FAILED(hr = d3d12_wg_state_object_compile_pipeline(object, data, program, exec->shared_nodes[i].node_pipeline_index, &tmp)))
                goto fail;
    }

fail:
    vkd3d_free(tmp.map_entries);
    vkd3d_free(tmp.spec_data);
    return hr;
}

static HRESULT d3d12_wg_state_object_convert_entry_point(
        struct d3d12_wg_state_object *object,
        struct d3d12_wg_state_object_data *data,
        struct d3d12_wg_state_object_module *module,
        struct vkd3d_shader_library_entry_point *entry)
{
    struct vkd3d_nv_shader_extn nv_shader_extn = d3d12_device_get_nv_shader_extn(object->device);
    struct vkd3d_shader_interface_local_info shader_interface_local_info;
    const struct d3d12_state_object_association *global_rs_assoc;
    const struct d3d12_state_object_association *local_rs_assoc;
    struct vkd3d_shader_interface_info shader_interface_info;
    struct vkd3d_shader_descriptor_binding push_ubo_binding;
    struct vkd3d_shader_compile_arguments compile_args;
    struct vkd3d_shader_code dxil, spirv;
    HRESULT hr;
    int ret;

    memset(&compile_args, 0, sizeof(compile_args));
    compile_args.target_extensions = object->device->vk_info.shader_extensions;
    compile_args.target_extension_count = object->device->vk_info.shader_extension_count;
    compile_args.target = VKD3D_SHADER_TARGET_SPIRV_VULKAN_1_0;
    compile_args.min_subgroup_size = object->device->d3d12_caps.options1.WaveLaneCountMin;
    compile_args.max_subgroup_size = object->device->d3d12_caps.options1.WaveLaneCountMax;
    /* Don't care about wave size promotion in RT. */
    compile_args.quirks = &object->device->workarounds.quirks;
    compile_args.nv_shader_extn_uav_slot = nv_shader_extn.uav_slot;
    compile_args.nv_shader_extn_uav_space = nv_shader_extn.uav_space;
    vkd3d_debug_break_behavior_from_state_object_flags(object->flags, &compile_args.debug_break_behavior);
    compile_args.max_group_shared_memory_bytes =
            d3d12_device_get_max_group_shared_memory_bytes(object->device, VK_SHADER_STAGE_COMPUTE_BIT);

    if (VKD3D_CONFIG_FLAG_IS_SET(DRIVER_VERSION_SENSITIVE_SHADERS))
    {
        compile_args.driver_id = object->device->device_info.vulkan_1_2_properties.driverID;
        compile_args.driver_version = object->device->device_info.properties2.properties.driverVersion;
    }

    memset(&shader_interface_info, 0, sizeof(shader_interface_info));
    memset(&shader_interface_local_info, 0, sizeof(shader_interface_local_info));

    shader_interface_info.min_ssbo_alignment = d3d12_device_get_ssbo_alignment(object->device);
    shader_interface_info.ssbo_robustness_size_alignment =
            object->device->device_info.robustness2_properties.robustStorageBufferAccessSizeAlignment;
    shader_interface_info.ssbo_exact_size_metadata_offset =
            (object->device->bindless_state.flags & VKD3D_BINDLESS_MUTABLE_EMBEDDED_PACKED_METADATA) ?
            object->device->bindless_state.packed_metadata_offset +
            offsetof(struct vkd3d_descriptor_metadata_view, info.buffer.range) : 0;
    vkd3d_bindless_state_find_binding(&object->device->bindless_state,
            VKD3D_BINDLESS_SET_EXTRA_RAW_VA_AUX_BUFFER, &shader_interface_info.exact_size_metadata_binding);

    shader_interface_info.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    shader_interface_info.xfb_info = NULL;

    shader_interface_info.descriptor_size_cbv_srv_uav = d3d12_device_get_descriptor_handle_increment_size(
            object->device, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    shader_interface_info.descriptor_size_sampler = d3d12_device_get_descriptor_handle_increment_size(
            object->device, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);

    global_rs_assoc = d3d12_state_object_find_association(VKD3D_SHADER_SUBOBJECT_KIND_GLOBAL_ROOT_SIGNATURE,
            data->associations, data->associations_count,
            NULL, 0, entry, NULL);

    local_rs_assoc = d3d12_state_object_find_association(VKD3D_SHADER_SUBOBJECT_KIND_LOCAL_ROOT_SIGNATURE,
            data->associations, data->associations_count,
            NULL, 0, entry, NULL);

    /* Since we're dispatching shaders one by one, we can be very lenient with pipeline layout compat.
     * Just rebind descriptors for each dispatch. It should be fine, at least for now. */

    if (!global_rs_assoc)
    {
        struct d3d12_root_signature *global_root_signature;
        if (FAILED(hr = d3d12_root_signature_create_empty(object->device, &global_root_signature)))
            return E_OUTOFMEMORY;
        d3d12_root_signature_inc_ref(global_root_signature);
        ID3D12RootSignature_Release(&global_root_signature->ID3D12RootSignature_iface);
        module->root_signature = global_root_signature;
    }
    else
    {
        d3d12_root_signature_inc_ref(module->root_signature = global_rs_assoc->root_signature);
    }

    if (module->root_signature)
    {
        struct d3d12_root_signature *rs = module->root_signature;
        /* We might have different bindings per PSO, even if they are considered pipeline layout compatible.
         * Register/space declaration could differ, but those don't change the Vulkan pipeline layout. */
        shader_interface_info.flags = d3d12_root_signature_get_shader_interface_flags(rs, VKD3D_PIPELINE_TYPE_COMPUTE);
        shader_interface_info.descriptor_tables.offset = rs->descriptor_table_offset;
        shader_interface_info.descriptor_tables.count = rs->descriptor_table_count;
        shader_interface_info.bindings = rs->bindings;
        shader_interface_info.binding_count = rs->binding_count;
        shader_interface_info.push_constant_buffers = rs->root_constants;
        shader_interface_info.push_constant_buffer_count = rs->root_constant_count;
        /* TODO: EXTENDED_DEBUG_UTILS mapping. */
        shader_interface_info.push_constant_ubo_binding = &rs->push_constant_ubo_binding;
        shader_interface_info.offset_buffer_binding = &rs->offset_buffer_binding;
#ifdef VKD3D_ENABLE_DESCRIPTOR_QA
        shader_interface_info.descriptor_qa_payload_binding = &rs->descriptor_qa_payload_binding;
        shader_interface_info.descriptor_qa_control_binding = &rs->descriptor_qa_control_binding;
#endif

        /* We map the root parameters as a PUSH_ADDRESS_EXT. */
        push_ubo_binding.set = VKD3D_SHADER_ROOT_CONSTANTS_VIRTUAL_DESCRIPTOR_SET;
        push_ubo_binding.binding = 0;
        shader_interface_info.push_constant_ubo_binding = &push_ubo_binding;
        shader_interface_info.flags |= VKD3D_ROOT_SIGNATURE_USE_PUSH_CONSTANT_UNIFORM_BLOCK;
    }

    if (local_rs_assoc)
    {
        struct d3d12_root_signature *rs = local_rs_assoc->root_signature;
        shader_interface_local_info.local_root_parameters = rs->parameters;
        shader_interface_local_info.local_root_parameter_count = rs->parameter_count;
        shader_interface_local_info.shader_record_constant_buffers = rs->root_constants;
        shader_interface_local_info.shader_record_buffer_count = rs->root_constant_count;
        shader_interface_local_info.bindings = rs->bindings;
        shader_interface_local_info.binding_count = rs->binding_count;

        /* Promote state which might only be active in local root signature. */
        shader_interface_info.flags |= d3d12_root_signature_get_shader_interface_flags(rs, VKD3D_PIPELINE_TYPE_COMPUTE);
    }

    /* Just fallback to normal heap descriptor if needed. */
    shader_interface_info.flags &= ~VKD3D_SHADER_INTERFACE_INLINE_REDZONE_CBV;

    if (module->root_signature)
    {
        module->mappings = d3d12_state_object_build_workgraph_root_signature_mappings(module->root_signature,
            local_rs_assoc ? local_rs_assoc->root_signature : NULL);
    }
    else if (local_rs_assoc)
    {
        module->mappings = d3d12_state_object_build_workgraph_root_signature_mappings(NULL,
            local_rs_assoc->root_signature);
    }
    else
    {
        module->mappings = NULL;
    }

    memset(&dxil, 0, sizeof(dxil));
    memset(&spirv, 0, sizeof(spirv));

    /* TODO: If we're exporting multiple entry points from one DXIL library,
     * we can amortize the parsing cost. */
    dxil.code = data->dxil_libraries[entry->identifier]->DXILLibrary.pShaderBytecode;
    dxil.size = data->dxil_libraries[entry->identifier]->DXILLibrary.BytecodeLength;

    if ((ret = vkd3d_shader_compile_dxil_export(&dxil, entry->real_entry_point, entry->debug_entry_point,
            &spirv, NULL,
            &shader_interface_info, &shader_interface_local_info, &compile_args)) != VKD3D_OK)
    {
        ERR("Failed to convert DXIL export: %s (%s), ret %d\n",
                entry->real_entry_point, entry->debug_entry_point, ret);
        return hresult_from_vkd3d_result(ret);
    }

    if (!d3d12_device_validate_shader_meta_for_stage(object->device, VK_SHADER_STAGE_COMPUTE_BIT, &spirv.meta))
    {
        hr = E_INVALIDARG;
    }
    else
    {
        module->meta = spirv.meta;
        hr = d3d12_pipeline_state_create_shader_module(object->device, &module->vk_module,
                &spirv, VK_SHADER_STAGE_COMPUTE_BIT);
    }

    vkd3d_shader_free_shader_code(&spirv);
    return hr;
}

/* Tables follow the two status counters in the existing coherent state-object allocation.
 * They are immutable after linking. No upload or descriptor allocation per DispatchGraph. */
static VkDeviceSize d3d12_wg_presence_bytes(const struct d3d12_wg_state_object_program *program)
{
    return program->needs_presence_table ? max(1u, (program->num_nodes + 31) / 32) * sizeof(uint32_t) : 0;
}

static void d3d12_wg_write_presence(const struct d3d12_wg_state_object_program *program, uint32_t *words)
{
    uint32_t i;

    memset(words, 0, d3d12_wg_presence_bytes(program));
    for (i = 0; i < program->num_nodes; i++)
        if (program->node_in_graph[i])
            words[i >> 5] |= 1u << (i & 31);
}

static HRESULT d3d12_wg_state_object_allocate_lost_records(struct d3d12_wg_state_object *object)
{
    const struct vkd3d_vk_device_procs *vk_procs = &object->device->vk_procs;
    struct d3d12_wg_state_object_ring *ring = &object->lost_records;
    VkDeviceSize offset = align64(VKD3D_WORKGRAPH_ABANDONED_OFFSET +
            sizeof(struct vkd3d_workgraph_abandoned), sizeof(uint32_t));
    VkDeviceSize size = offset;
    size_t i;
    void *ptr;
    HRESULT hr;
    VkResult vr;

    for (i = 0; i < object->programs_count; i++)
        if (!d3d12_wg_add_u64(&size, d3d12_wg_presence_bytes(&object->programs[i])) || size > SIZE_MAX)
            return E_OUTOFMEMORY;
    if (FAILED(hr = vkd3d_create_buffer_explicit_usage(object->device,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            size, "workgraph-lost-records",
            &ring->vk_buffer)))
        return hr;

    if (FAILED(hr = vkd3d_allocate_internal_buffer_memory(object->device, ring->vk_buffer,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0, &ring->allocation)))
        return hr;

    if ((vr = VK_CALL(vkMapMemory(object->device->vk_device, ring->allocation.vk_memory, 0, VK_WHOLE_SIZE, 0, &ptr))))
        return hresult_from_vk_result(vr);

    object->lost_records_host = ptr;
    object->abandoned_host = (void *)((uint8_t *)ptr + VKD3D_WORKGRAPH_ABANDONED_OFFSET);
    memset(ptr, 0, VKD3D_WORKGRAPH_ABANDONED_OFFSET + sizeof(struct vkd3d_workgraph_abandoned));
    ring->va = vkd3d_get_buffer_device_address(object->device, ring->vk_buffer);
    object->abandoned_va = ring->va + VKD3D_WORKGRAPH_ABANDONED_OFFSET;
    for (i = 0; i < object->programs_count; i++)
    {
        struct d3d12_wg_state_object_program *program = &object->programs[i];
        if (!program->needs_presence_table)
            continue;
        program->presence_va = ring->va + offset;
        d3d12_wg_write_presence(program, (uint32_t *)((uint8_t *)ptr + offset));
        offset += d3d12_wg_presence_bytes(program);
    }
    assert(offset == size);
    return S_OK;
}

void d3d12_wg_state_object_destroy_parsed_data(struct d3d12_wg_state_object_data *data,
        struct d3d12_device *device)
{
    if (!data)
        return;
    d3d12_wg_state_object_cleanup_data(data, device);
    vkd3d_free(data);
}

HRESULT d3d12_wg_state_object_parse_and_prepare(struct d3d12_device *device,
        const D3D12_STATE_OBJECT_DESC *desc, struct d3d12_wg_state_object_data **out_data)
{
    struct d3d12_wg_state_object_data *data;
    HRESULT hr;
    size_t i;

    *out_data = NULL;
    if (!(data = vkd3d_calloc(1, sizeof(*data))))
        return E_OUTOFMEMORY;

    if (FAILED(hr = d3d12_wg_state_object_parse_subobjects(data, device, desc)))
        goto fail;

    /* Build up a tree of executions. Level 0 are entry points which may receive work.
     * First we run all nodes in level 0, then we figure out how to distribute work, run every node in level 1,
     * etc, etc. */
    for (i = 0; i < data->programs_count; i++)
    {
        struct d3d12_wg_state_object_program *program = &data->programs[i];
        struct d3d12_wg_state_object_data view;

        if (FAILED(hr = d3d12_wg_state_object_init_program_view(data, program)))
            goto fail;
        d3d12_wg_state_object_program_data_view(data, program, &view);

        /* Node order, links, overrides and local root indices belong to this program. */
        if (FAILED(hr = d3d12_wg_state_object_program_init_slots(program, &view)))
            goto fail;
        if (FAILED(hr = d3d12_wg_init_links(&view, program)))
            goto fail;
        if (FAILED(hr = d3d12_wg_state_object_apply_node_overrides(&view, program)))
            goto fail;
        if (FAILED(hr = d3d12_wg_state_object_populate_program(&view, program)))
            goto fail;
        if (FAILED(hr = d3d12_wg_state_object_assign_local_root_table_indices(&view, program)))
            goto fail;
    }

    *out_data = data;
    return S_OK;

fail:
    d3d12_wg_state_object_destroy_parsed_data(data, device);
    return hr;
}

static HRESULT d3d12_wg_state_object_compile_programs(
        struct d3d12_wg_state_object *object, struct d3d12_wg_state_object_data *data)
{
    HRESULT hr;
    size_t i;

    object->programs = data->programs;
    object->programs_count = data->programs_count;
    data->programs = NULL;
    data->programs_count = 0;

    /* Convert modules separately, per-program.
     * We will combine them with spec constants later when resolving the programs.
     * It's possible we'll have to compile multiple variants for cases where a node can be used as both
     * an entry point and non-entry point and there are overrides for dispatch parameters.
     * Many things can hopefully be resolved through spec constants of course, but we'll have to see
     * as the implementation comes together. */
    if (!(object->modules = vkd3d_calloc(data->entry_points_count, sizeof(*object->modules))))
        return E_OUTOFMEMORY;
    object->modules_count = data->entry_points_count;

    for (i = 0; i < data->entry_points_count; i++)
    {
        if (data->entry_points[i].node_input)
        {
            if (FAILED(hr = d3d12_wg_state_object_convert_entry_point(object, data, &object->modules[i],
                    &data->entry_points[i])))
                return hr;
        }
    }

    /* Create pipelines. Every program can have different overrides like node assignments, so we'll have to
     * assume we have to compile pipelines like this. For duplicated spec constant setups, we can fortunately
     * rely on caching to get us most of the way. */
    for (i = 0; i < object->programs_count; i++)
    {
        struct d3d12_wg_state_object_program *program = &object->programs[i];
        struct d3d12_wg_state_object_data view;
        d3d12_wg_state_object_program_data_view(data, program, &view);
        if (FAILED(hr = d3d12_wg_state_object_compile_program(object, &view, program)))
            return hr;
        d3d12_wg_free_links(program);
    }

    if (FAILED(hr = d3d12_wg_state_object_allocate_lost_records(object)))
        return hr;

    return S_OK;
}

static HRESULT d3d12_wg_state_object_init(struct d3d12_wg_state_object *object, struct d3d12_device *device,
        const D3D12_STATE_OBJECT_DESC *desc)
{
    struct d3d12_wg_state_object_data *data = NULL;
    HRESULT hr = S_OK;

    object->device = device;

    if (FAILED(hr = d3d12_wg_state_object_parse_and_prepare(device, desc, &data)))
        goto fail;

    object->ID3D12StateObject_iface.lpVtbl = &d3d12_wg_state_object_vtbl;
    object->ID3D12StateObjectProperties1_iface.lpVtbl = &d3d12_wg_state_object_properties_vtbl;
    object->ID3D12WorkGraphProperties_iface.lpVtbl = &d3d12_work_graph_properties_vtbl;
    object->refcount = 1;
    object->internal_refcount = 1;
    object->type = desc->Type;
    object->flags = data->flags;

    if (FAILED(hr = d3d12_wg_state_object_compile_programs(object, data)))
        goto fail;
    if (FAILED(hr = vkd3d_private_store_init(&object->private_store)))
        goto fail;
    d3d12_device_add_ref(object->device);

    object->entry_points = data->entry_points;
    object->entry_points_count = data->entry_points_count;
    data->entry_points = NULL;
    data->entry_points_count = 0;

fail:
    d3d12_wg_state_object_destroy_parsed_data(data, device);
    if (FAILED(hr))
        d3d12_wg_state_object_cleanup(object);
    return hr;
}

HRESULT d3d12_wg_state_object_create(struct d3d12_device *device, const D3D12_STATE_OBJECT_DESC *desc,
        struct d3d12_wg_state_object **state_object)
{
    struct d3d12_wg_state_object *object;
    HRESULT hr;

    if (!d3d12_device_supports_workgraphs(device))
    {
        WARN("Work graphs are not supported on this device (requires VK_AMDGPU_conditional_loop and VK_EXT_conditional_rendering).\n");
        return DXGI_ERROR_UNSUPPORTED;
    }

    if (FAILED(hr = d3d12_device_ensure_workgraph_abort_status(device)))
        return hr;

    if (!(object = vkd3d_calloc(1, sizeof(*object))))
        return E_OUTOFMEMORY;

    hr = d3d12_wg_state_object_init(object, device, desc);

    if (FAILED(hr))
    {
        vkd3d_free(object);
        return hr;
    }

    *state_object = object;
    return S_OK;
}

static void d3d12_command_list_update_buffer(struct d3d12_command_list *list,
        VkBuffer vk_buffer, VkDeviceSize vk_offset, VkDeviceSize size,
        const void *data_)
{
    const struct vkd3d_vk_device_procs *vk_procs = &list->device->vk_procs;
    const uint8_t *data = data_;
    VkDeviceSize to_update;
    VkDeviceSize i;

    /* 64 KiB limit in the API. We don't expect significant spill over the limits. */
    for (i = 0; i < size; i += 64 * 1024)
    {
        to_update = min(size - i, 64 * 1024);
        VK_CALL(vkCmdUpdateBuffer(list->cmd.vk_command_buffer, vk_buffer,
                vk_offset + i, to_update, data + i));
    }
}

static void d3d12_command_list_workgraph_barrier(struct d3d12_command_list *list,
        VkPipelineStageFlags2 vk_dst_stages, VkAccessFlags2 vk_dst_access)
{
    const struct vkd3d_vk_device_procs *vk_procs = &list->device->vk_procs;
    VkMemoryBarrier2 vk_barrier;
    VkDependencyInfo dep_info;

    memset(&dep_info, 0, sizeof(dep_info));
    memset(&vk_barrier, 0, sizeof(vk_barrier));
    dep_info.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dep_info.memoryBarrierCount = 1;
    dep_info.pMemoryBarriers = &vk_barrier;

    vk_barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    vk_barrier.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    vk_barrier.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    vk_barrier.dstStageMask = vk_dst_stages;
    vk_barrier.dstAccessMask = vk_dst_access;
    VK_CALL(vkCmdPipelineBarrier2(list->cmd.vk_command_buffer, &dep_info));
}

void d3d12_command_list_workgraph_initialize_scratch(struct d3d12_command_list *list)
{
    const struct vkd3d_vk_device_procs *vk_procs = &list->device->vk_procs;
    const struct d3d12_wg_state_object_program *program;
    const struct vkd3d_wg_v1_fixed_layout *fixed;
    const struct vkd3d_unique_resource *resource;
    struct vkd3d_workgraph_output_guard guard;
    struct d3d12_wg_state_object *wg_state;
    uint32_t wg_state_program_index;
    VkDeviceAddress raw_va, base_va;
    VkDeviceSize vk_base;
    VkMemoryBarrier2 vk_barrier;
    VkDependencyInfo dep_info;

    wg_state = (struct d3d12_wg_state_object *)(uintptr_t)list->wg_state.ProgramIdentifier.OpaqueData[1];
    wg_state_program_index = (uint32_t)list->wg_state.ProgramIdentifier.OpaqueData[0];

    if (!wg_state)
    {
        WARN("WG state is not set.\n");
        return;
    }

    raw_va = list->wg_state.BackingMemory.StartAddress;
    if (!raw_va)
        return;

    program = &wg_state->programs[wg_state_program_index];
    fixed = &program->v1_req.fixed;

    d3d12_command_list_end_current_render_pass(list, false);
    d3d12_command_list_debug_mark_begin_region(list, "WGInitScratch");

    memset(&dep_info, 0, sizeof(dep_info));
    memset(&vk_barrier, 0, sizeof(vk_barrier));
    dep_info.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dep_info.memoryBarrierCount = 1;
    dep_info.pMemoryBarriers = &vk_barrier;

    vk_barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    vk_barrier.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    vk_barrier.dstStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT | VK_PIPELINE_STAGE_2_COPY_BIT;
    vk_barrier.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    VK_CALL(vkCmdPipelineBarrier2(list->cmd.vk_command_buffer, &dep_info));

    if ((raw_va & 7ull) != 0 || list->wg_state.BackingMemory.SizeInBytes < program->v1_req.min_backing_size)
    {
        ERR("Backing memory invalid (va %#"PRIx64", size %"PRIu64" < %"PRIu64").\n",
                raw_va, list->wg_state.BackingMemory.SizeInBytes, program->v1_req.min_backing_size);
        d3d12_command_list_debug_mark_end_region(list);
        return;
    }

    resource = vkd3d_va_map_deref(&list->device->memory_allocator.va_map, raw_va);
    if (resource)
    {
        base_va = vkd3d_wg_v1_align64(raw_va, VKD3D_WG_V1_START_ALIGN);
        vk_base = base_va - resource->va;

        /* Zero all dynamic bookkeeping preceding the immutable static program tables. */
        VK_CALL(vkCmdFillBuffer(list->cmd.vk_command_buffer, resource->vk_buffer,
                vk_base, fixed->payload_expander_meta_offset, 0));

        /* Upload static tables once on initialize. */
        d3d12_command_list_update_buffer(list, resource->vk_buffer,
                vk_base + fixed->payload_expander_meta_offset,
                program->num_pipelines * sizeof(*program->payload_expander_meta),
                program->payload_expander_meta);

        d3d12_command_list_update_buffer(list, resource->vk_buffer,
                vk_base + fixed->slot_meta_offset,
                program->num_pipelines * sizeof(*program->v1_slot_meta),
                program->v1_slot_meta);

        d3d12_command_list_update_buffer(list, resource->vk_buffer,
                vk_base + fixed->level_desc_offset,
                program->num_levels * sizeof(program->v1_level_desc[0]),
                program->v1_level_desc);

        d3d12_command_list_update_buffer(list, resource->vk_buffer,
                vk_base + fixed->level_owners_offset,
                max(program->v1_level_owners_count, 1u) * sizeof(*program->v1_level_owners),
                program->v1_level_owners);

        d3d12_command_list_update_buffer(list, resource->vk_buffer,
                vk_base + fixed->owner_readers_offset,
                max(program->v1_owner_readers_count, 1u) * sizeof(*program->v1_owner_readers),
                program->v1_owner_readers);

        memset(&guard, 0, sizeof(guard));
        guard.empty_counts_word_offset = fixed->empty_counts_word_offset;
        d3d12_command_list_update_buffer(list, resource->vk_buffer,
                vk_base + fixed->output_guard_offset, sizeof(guard), &guard);
    }

    vk_barrier.srcStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT | VK_PIPELINE_STAGE_2_COPY_BIT;
    vk_barrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    vk_barrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    vk_barrier.dstAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_SHADER_READ_BIT;
    VK_CALL(vkCmdPipelineBarrier2(list->cmd.vk_command_buffer, &dep_info));
    d3d12_command_list_debug_mark_end_region(list);
}

static unsigned int d3d12_command_list_workgraph_remaining_levels(
        const struct d3d12_wg_state_object_program *program,
        unsigned int node_index)
{
    const struct vkd3d_shader_node_input_data *node_input;

    if (program->recursion_slot_base[program->slot_entry[node_index]] == UINT32_MAX)
        return 0;
    node_input = program->entry_points[program->slot_entry[node_index]].node_input;
    return node_input->recursion_factor - program->slot_depth[node_index];
}

static bool d3d12_wg_requires_primary_execution(const struct d3d12_wg_state_object *state)
{
    return state->device->meta_ops.workgraph.require_wg_divider;
}

/* Convert any D3D12_DISPATCH_GRAPH_DESC mode into a unified D3D12_MULTI_NODE_GPU_INPUT VA. */
static bool d3d12_command_list_workgraph_prepare_multi_input(
        struct d3d12_command_list *list,
        const struct d3d12_wg_state_object *wg_state,
        const struct d3d12_wg_state_object_program *program,
        const D3D12_DISPATCH_GRAPH_DESC *desc,
        VkDeviceAddress *multi_input_va)
{
    struct vkd3d_scratch_allocation header_scratch, payload_scratch;
    D3D12_MULTI_NODE_GPU_INPUT *multi;
    D3D12_NODE_GPU_INPUT *gpu_inputs;
    const D3D12_NODE_CPU_INPUT *cpu_in;
    uint32_t i, count = 0, valid = 0;

    *multi_input_va = 0;

    switch (desc->Mode)
    {
        case D3D12_DISPATCH_MODE_MULTI_NODE_GPU_INPUT:
            *multi_input_va = desc->MultiNodeGPUInput;
            return true;

        case D3D12_DISPATCH_MODE_NODE_GPU_INPUT:
            if (!d3d12_command_list_workgraph_allocate_scratch(list,
                    VKD3D_SCRATCH_POOL_KIND_UNIFORM_UPLOAD, sizeof(*multi), 16, &header_scratch))
                return false;
            multi = header_scratch.host_ptr;
            memset(multi, 0, sizeof(*multi));
            multi->NumNodeInputs = 1;
            multi->NodeInputs.StartAddress = desc->NodeGPUInput;
            multi->NodeInputs.StrideInBytes = sizeof(D3D12_NODE_GPU_INPUT);
            *multi_input_va = header_scratch.va;
            return true;

        case D3D12_DISPATCH_MODE_NODE_CPU_INPUT:
        case D3D12_DISPATCH_MODE_MULTI_NODE_CPU_INPUT:
        {
            count = desc->Mode == D3D12_DISPATCH_MODE_NODE_CPU_INPUT ?
                    1u : desc->MultiNodeCPUInput.NumNodeInputs;
            if (!d3d12_command_list_workgraph_allocate_scratch(list,
                    VKD3D_SCRATCH_POOL_KIND_UNIFORM_UPLOAD,
                    sizeof(*multi) + (VkDeviceSize)max(count, 1u) * sizeof(*gpu_inputs),
                    16, &header_scratch))
                return false;

            multi = header_scratch.host_ptr;
            gpu_inputs = (D3D12_NODE_GPU_INPUT *)((uint8_t *)header_scratch.host_ptr + sizeof(*multi));
            memset(multi, 0, sizeof(*multi));

            for (i = 0; i < count; i++)
            {
                VkDeviceSize payload_size;
                uint32_t node_index, record_size;

                if (desc->Mode == D3D12_DISPATCH_MODE_NODE_CPU_INPUT)
                    cpu_in = &desc->NodeCPUInput;
                else
                    cpu_in = (const void *)((const uint8_t *)desc->MultiNodeCPUInput.pNodeInputs +
                            desc->MultiNodeCPUInput.NodeInputStrideInBytes * i);

                if (cpu_in->NumRecords == 0)
                    continue;
                if (cpu_in->EntrypointIndex >= program->levels[0].nodes_count)
                {
                    ERR("EntryPointIndex %u is out of bounds.\n", cpu_in->EntrypointIndex);
                    continue;
                }

                node_index = program->levels[0].nodes[cpu_in->EntrypointIndex];
                record_size = program->entry_points[node_index].node_input->record_size;

                gpu_inputs[valid].EntrypointIndex = cpu_in->EntrypointIndex;
                gpu_inputs[valid].NumRecords = cpu_in->NumRecords;
                if (!record_size)
                {
                    gpu_inputs[valid].Records.StartAddress = 0;
                    gpu_inputs[valid].Records.StrideInBytes = 0;
                }
                else
                {
                    if (cpu_in->RecordStrideInBytes == 0)
                        payload_size = record_size;
                    else
                        payload_size = (VkDeviceSize)(cpu_in->NumRecords - 1u) *
                                cpu_in->RecordStrideInBytes + record_size;

                    if (!d3d12_command_list_workgraph_allocate_scratch(list,
                            VKD3D_SCRATCH_POOL_KIND_UNIFORM_UPLOAD, max(payload_size, 4), 64, &payload_scratch))
                        return false;
                    memcpy(payload_scratch.host_ptr, cpu_in->pRecords, payload_size);
                    gpu_inputs[valid].Records.StartAddress = payload_scratch.va;
                    gpu_inputs[valid].Records.StrideInBytes = cpu_in->RecordStrideInBytes;
                }
                valid++;
            }

            multi->NumNodeInputs = valid;
            multi->NodeInputs.StartAddress = valid ? (header_scratch.va + sizeof(*multi)) : 0;
            multi->NodeInputs.StrideInBytes = sizeof(*gpu_inputs);
            *multi_input_va = header_scratch.va;
            return true;
        }

        default:
            ERR("Unimplemented mode %u, the graph does not run.\n", desc->Mode);
            return false;
    }
}

static void d3d12_command_list_workgraph_v1_set_pipeline_query_suspended(
        struct d3d12_command_list *list, VkBool32 suspended)
{
    PFN_bc250_cmd_set_pipeline_query_suspended set_suspended =
            list->device->pipeline_query_suspend_procs.cmd_set_pipeline_query_suspended;

    if (set_suspended)
        set_suspended(list->cmd.vk_command_buffer, suspended);
}

static void d3d12_command_list_workgraph_v1_emit_meta(struct d3d12_command_list *list,
        const struct vkd3d_workgraph_meta_pipeline_info *pipe,
        VkDeviceAddress ctx_va, uint32_t mode, uint32_t arg0, const char *tag)
{
    const struct vkd3d_vk_device_procs *vk_procs = &list->device->vk_procs;
    struct vkd3d_workgraph_v1_push_args args;

    args.ctx_va = ctx_va;
    args.mode = mode;
    args.arg0 = arg0;

    VK_CALL(vkCmdBindPipeline(list->cmd.vk_command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->vk_pipeline));
    d3d12_command_list_meta_push_data(list, list->cmd.vk_command_buffer,
            pipe->vk_pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, sizeof(args), &args);

    if (list->device->vk_info.EXT_debug_utils)
        d3d12_command_list_debug_mark_label(list, tag, 1.0f, 0.8f, 0.8f, 1.0f);

    d3d12_command_list_workgraph_v1_set_pipeline_query_suspended(list, VK_TRUE);
    VK_CALL(vkCmdDispatch(list->cmd.vk_command_buffer, 1, 1, 1));
    d3d12_command_list_workgraph_v1_set_pipeline_query_suspended(list, VK_FALSE);
    VKD3D_BREADCRUMB_TAG(tag);
    VKD3D_BREADCRUMB_COMMAND(WORKGRAPH_META);
}

static void d3d12_command_list_workgraph_v1_execute_expander(struct d3d12_command_list *list,
        const struct d3d12_wg_state_object_program *program,
        const struct vkd3d_wg_v1_backing_layout *layout,
        const struct vkd3d_unique_resource *backing, uint32_t target_level)
{
    const struct vkd3d_vk_device_procs *vk_procs = &list->device->vk_procs;
    const struct vkd3d_wg_v1_fixed_layout *fixed = &program->v1_req.fixed;
    struct vkd3d_workgraph_payload_offsets_args args;
    VkDeviceSize vk_offset;

    VK_CALL(vkCmdBindPipeline(list->cmd.vk_command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
            program->payload_offset_expander.vk_pipeline));

    args.packed_offset_counts = layout->base_va + layout->packed_entries.offset;
    args.unrolled_offsets = layout->base_va + layout->unrolled_offsets[target_level].offset;
    args.commands = layout->base_va + fixed->expander_commands_offset;
    args.payload = layout->base_va + layout->payload[target_level].offset;
    args.meta = layout->base_va + fixed->payload_expander_meta_offset;

    d3d12_command_list_meta_push_data(list, list->cmd.vk_command_buffer,
            program->payload_offset_expander.vk_pipeline_layout,
            VK_SHADER_STAGE_COMPUTE_BIT, sizeof(args), &args);

    if (list->device->vk_info.EXT_debug_utils)
    {
        char buf[64];
        snprintf(buf, sizeof(buf), "V1 Payload Expand - level %u", target_level);
        d3d12_command_list_debug_mark_label(list, buf, 1.0f, 0.8f, 0.8f, 1.0f);
    }

    vk_offset = (layout->base_va - backing->va) + fixed->expander_dispatch_cmds_offset +
            (VkDeviceSize)target_level * 16u;
    d3d12_command_list_workgraph_v1_set_pipeline_query_suspended(list, VK_TRUE);
    VK_CALL(vkCmdDispatchIndirect(list->cmd.vk_command_buffer, backing->vk_buffer, vk_offset));
    d3d12_command_list_workgraph_v1_set_pipeline_query_suspended(list, VK_FALSE);
    VKD3D_BREADCRUMB_TAG("v1-expand");
    VKD3D_BREADCRUMB_COMMAND(WORKGRAPH_META);
}

static void d3d12_command_list_workgraph_v1_execute_occ(struct d3d12_command_list *list,
        const struct d3d12_wg_state_object *state,
        const struct d3d12_wg_state_object_program *program,
        const struct vkd3d_wg_v1_backing_layout *layout,
        const struct vkd3d_unique_resource *backing,
        uint32_t level, uint32_t node_index, uint32_t occ_idx,
        VkDeviceAddress root_param_va)
{
    const struct vkd3d_vk_device_procs *vk_procs = &list->device->vk_procs;
    const struct vkd3d_wg_v1_fixed_layout *fixed = &program->v1_req.fixed;
    const struct vkd3d_shader_node_input_data *node_input;
    struct vkd3d_shader_node_input_push_signature push;
    VkDeviceAddress ind_va, primary_lin_va, secondary_lin_va;
    VkDeviceSize vk_primary_off, vk_secondary_off;
    VkPushDataInfoEXT push_info;
    uint32_t table_index;

    memset(&push, 0, sizeof(push));
    node_input = program->entry_points[program->slot_entry[node_index]].node_input;

    d3d12_command_list_update_global_descriptor_heap(list);
    push.root_parameter_bda = root_param_va;
    push.node_presence_bda = program->presence_va;
    if (node_input->launch_type == VKD3D_SHADER_NODE_LAUNCH_TYPE_BROADCASTING)
        push.node_broadcast_slice_bda = layout->base_va + fixed->broadcast_slices_offset +
                (VkDeviceSize)node_index * sizeof(struct vkd3d_wg_broadcast_slice);

    push.node_payload_output_bda = (level + 1u < program->num_levels) ?
            (layout->base_va + layout->payload[level + 1u].offset) : 0;
    push.node_payload_output_atomic_bda = layout->base_va + fixed->counters_offset;
    push.node_payload_output_offset = (uint32_t)(fixed->fixed_size / sizeof(uint32_t) - 2u);
    push.node_remaining_recursion_levels =
            d3d12_command_list_workgraph_remaining_levels(program, node_index);

    ind_va = layout->base_va + fixed->level_exec_indirects_offset +
            (VkDeviceSize)occ_idx * sizeof(struct d3d12_workgraph_indirect_command);
    primary_lin_va = ind_va + offsetof(struct d3d12_workgraph_indirect_command, primary_linear_offset);
    secondary_lin_va = ind_va + offsetof(struct d3d12_workgraph_indirect_command, secondary_linear_offset);
    push.node_total_nodes_bda = ind_va + offsetof(struct d3d12_workgraph_indirect_command, end_elements);

    vk_primary_off = (ind_va - backing->va) + offsetof(struct d3d12_workgraph_indirect_command, primary_execute);
    vk_secondary_off = (ind_va - backing->va) + offsetof(struct d3d12_workgraph_indirect_command, secondary_execute);

    if (level == 0)
    {
        VkDeviceAddress ec_va = layout->base_va + fixed->entry_cursor_offset;
        push.node_payload_bda = ec_va + offsetof(struct vkd3d_wg_v1_entry_cursor, slot_records_va);
        push.node_payload_stride_or_offsets_bda = ec_va + offsetof(struct vkd3d_wg_v1_entry_cursor, slot_records_stride);
        VK_CALL(vkCmdBindPipeline(list->cmd.vk_command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                program->pipelines[node_index].vk_gpu_node_entry_pipeline));
    }
    else
    {
        push.node_payload_bda = layout->base_va + layout->payload[level].offset;
        push.node_payload_stride_or_offsets_bda = layout->base_va + layout->unrolled_offsets[level].offset;
        VK_CALL(vkCmdBindPipeline(list->cmd.vk_command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                program->pipelines[node_index].vk_non_entry_pipeline));
    }

    table_index = program->local_root_table_indices[node_index];
    if (table_index != UINT32_MAX)
    {
        push.local_root_signature_bda =
                list->wg_state.NodeLocalRootArgumentsTable.StartAddress + table_index *
                list->wg_state.NodeLocalRootArgumentsTable.StrideInBytes;
    }

    push.node_linear_offset_bda = primary_lin_va;
    memset(&push_info, 0, sizeof(push_info));
    push_info.sType = VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT;
    push_info.data.address = &push;
    push_info.data.size = sizeof(push);
    push_info.offset = 0;
    VK_CALL(vkCmdPushDataEXT(list->cmd.vk_command_buffer, &push_info));

    if (list->device->vk_info.EXT_debug_utils)
    {
        char buf[256];
        snprintf(buf, sizeof(buf), "V1 Node - level %u - %s[%u]", level,
                node_input->node_id, node_input->node_array_index);
        d3d12_command_list_debug_mark_label(list, buf, 1.0f, 0.8f, 0.8f, 1.0f);
    }

    if (d3d12_wg_requires_primary_execution(state))
        VK_CALL(vkCmdDispatchIndirect(list->cmd.vk_command_buffer, backing->vk_buffer, vk_primary_off));

    push.node_linear_offset_bda = secondary_lin_va;
    VK_CALL(vkCmdPushDataEXT(list->cmd.vk_command_buffer, &push_info));
    VK_CALL(vkCmdDispatchIndirect(list->cmd.vk_command_buffer, backing->vk_buffer, vk_secondary_off));

    VKD3D_BREADCRUMB_AUX32(level);
    VKD3D_BREADCRUMB_AUX32(node_index);
    VKD3D_BREADCRUMB_TAG(node_input->node_id);
    VKD3D_BREADCRUMB_AUX32(node_input->node_array_index);
    VKD3D_BREADCRUMB_COMMAND(WORKGRAPH_NODE);
}

static void d3d12_command_list_workgraph_v1_dispatch_level_nodes(struct d3d12_command_list *list,
        const struct d3d12_wg_state_object *state,
        const struct d3d12_wg_state_object_program *program,
        const struct vkd3d_wg_v1_backing_layout *layout,
        const struct vkd3d_unique_resource *backing,
        uint32_t level, VkDeviceAddress root_param_va)
{
    const struct d3d12_workgraph_level_execution *exec = &program->levels[level];
    uint32_t occ_base = program->v1_level_desc[level].occ_base;
    uint32_t i;

    for (i = 0; i < exec->nodes_count; i++)
    {
        d3d12_command_list_workgraph_v1_execute_occ(list, state, program, layout, backing,
                level, exec->nodes[i], occ_base + i, root_param_va);
    }
    for (i = 0; i < exec->shared_nodes_count; i++)
    {
        d3d12_command_list_workgraph_v1_execute_occ(list, state, program, layout, backing,
                level, exec->shared_nodes[i].node_pipeline_index,
                occ_base + (uint32_t)exec->nodes_count + i, root_param_va);
    }
}

struct d3d12_wg_drain_predication
{
    bool was_active;
    bool enabled_on_command_buffer;
    bool block_resume;
};

static void d3d12_command_list_workgraph_drain_suppress(struct d3d12_command_list *list,
        struct d3d12_wg_drain_predication *saved)
{
    saved->was_active = list->predication.current_enabled;
    d3d12_command_list_workgraph_update_predication(list, true);
    saved->enabled_on_command_buffer = list->predication.enabled_on_command_buffer;
    saved->block_resume = list->cmd.suspend_resume.block_resume;
    list->predication.enabled_on_command_buffer = false;
}

static void d3d12_command_list_workgraph_drain_restore(struct d3d12_command_list *list,
        const struct d3d12_wg_drain_predication *saved)
{
    list->predication.enabled_on_command_buffer = saved->enabled_on_command_buffer;
    list->cmd.suspend_resume.block_resume = saved->block_resume;
    if (saved->was_active)
        d3d12_command_list_workgraph_update_predication(list, false);
}

static void d3d12_command_list_workgraph_drain_barrier(struct d3d12_command_list *list)
{
    d3d12_command_list_workgraph_barrier(list,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
            VK_PIPELINE_STAGE_2_CONDITIONAL_RENDERING_BIT_EXT,
            VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
            VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_CONDITIONAL_RENDERING_READ_BIT_EXT);
}

static void d3d12_command_list_workgraph_drain_begin(struct d3d12_command_list *list,
        struct d3d12_wg_state_object *state, VkBuffer vk_buffer, VkDeviceSize offset)
{
    const struct vkd3d_vk_device_procs *vk_procs = &list->device->vk_procs;
    VkConditionalRenderingBeginInfoEXT begin_info;

    if (d3d12_wg_fault_injected("drain-hook", UINT_MAX))
    {
        vkd3d_atomic_uint32_increment(&state->drain_hook_calls, vkd3d_memory_order_relaxed);
        d3d12_command_list_workgraph_update_predication(list, false);
    }

    if (list->predication.current_enabled)
    {
        ERR("The predicate of SetPredication is active in a work graph round, ending it.\n");
        vkd3d_atomic_uint32_increment(&state->drain_violations, vkd3d_memory_order_relaxed);
        d3d12_command_list_workgraph_update_predication(list, true);
    }

    begin_info.sType = VK_STRUCTURE_TYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT;
    begin_info.pNext = NULL;
    begin_info.buffer = vk_buffer;
    begin_info.offset = offset;
    begin_info.flags = 0;
    VK_CALL(vkCmdBeginConditionalRenderingEXT(list->cmd.vk_command_buffer, &begin_info));
}

static void d3d12_command_list_workgraph_drain_end(struct d3d12_command_list *list)
{
    const struct vkd3d_vk_device_procs *vk_procs = &list->device->vk_procs;
    VK_CALL(vkCmdEndConditionalRenderingEXT(list->cmd.vk_command_buffer));
}

/* One generic deepest-first Variant 1 PM4 loop iteration. */
static void d3d12_command_list_workgraph_v1_emit_loop_body(struct d3d12_command_list *list,
        const struct d3d12_wg_state_object *state,
        const struct d3d12_wg_state_object_program *program,
        const struct vkd3d_wg_v1_backing_layout *layout,
        const struct vkd3d_unique_resource *backing,
        VkDeviceAddress ctx_va, VkDeviceAddress root_param_va)
{
    const struct vkd3d_vk_device_procs *vk_procs = &list->device->vk_procs;
    const struct vkd3d_wg_v1_fixed_layout *fixed = &program->v1_req.fixed;
    uint32_t level;

    /* 1. Select deepest active L* and admit k >= 1 units (or enable l0_admit_indirect if L* == 0). */
    d3d12_command_list_workgraph_v1_emit_meta(list, &program->v1_admit, ctx_va,
            VKD3D_WG_V1_MODE_LOOP, 0, "v1-admit-loop");
    d3d12_command_list_workgraph_barrier(list,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
            VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
            VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);

    /* 2. Run Level 0 cursor admission indirectly (0 workgroups whenever L* != 0). */
    if (program->levels[0].nodes_count > 0)
    {
        struct vkd3d_workgraph_v1_push_args l0_args;
        VkDeviceSize l0_ind_off = (layout->base_va - backing->va) + fixed->sched_header_offset +
                offsetof(struct vkd3d_wg_v1_sched_header, l0_admit_indirect);

        l0_args.ctx_va = ctx_va;
        l0_args.mode = VKD3D_WG_V1_MODE_LOOP;
        l0_args.arg0 = 0;

        VK_CALL(vkCmdBindPipeline(list->cmd.vk_command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                program->v1_l0_admit.vk_pipeline));
        d3d12_command_list_meta_push_data(list, list->cmd.vk_command_buffer,
                program->v1_l0_admit.vk_pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                sizeof(l0_args), &l0_args);
        d3d12_command_list_workgraph_v1_set_pipeline_query_suspended(list, VK_TRUE);
        VK_CALL(vkCmdDispatchIndirect(list->cmd.vk_command_buffer, backing->vk_buffer, l0_ind_off));
        d3d12_command_list_workgraph_v1_set_pipeline_query_suspended(list, VK_FALSE);

        d3d12_command_list_workgraph_barrier(list,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
                VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
    }

    /* 3. Dispatch all levels' occurrences; only L == L* has non-zero indirect workgroup counts. */
    for (level = 0; level < program->num_levels; level++)
        d3d12_command_list_workgraph_v1_dispatch_level_nodes(list, state, program, layout, backing, level, root_param_va);

    /* 4. Full producer-to-distributor barrier BEFORE v1_finalize reads (lo, hi) empty_staging. */
    d3d12_command_list_workgraph_barrier(list,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

    /* 5. Commit produced records into Pool[L* + 1] and expand packed_entries -> unrolled_offsets[L* + 1]. */
    if (program->num_levels > 1)
    {
        d3d12_command_list_workgraph_v1_emit_meta(list, &program->v1_finalize, ctx_va,
                VKD3D_WG_V1_MODE_LOOP, 0, "v1-finalize-loop");
        d3d12_command_list_workgraph_barrier(list,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
                VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);

        for (level = 1; level < program->num_levels; level++)
            d3d12_command_list_workgraph_v1_execute_expander(list, program, layout, backing, level);

        d3d12_command_list_workgraph_barrier(list,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    }

    /* 6. Check remaining work, run no-progress guard, and patch trailer_va + 16. */
    d3d12_command_list_workgraph_v1_emit_meta(list, &program->v1_loop_tail, ctx_va,
            VKD3D_WG_V1_TAIL_LOOP_PM4, 0, "v1-loop-tail-pm4");
}

void d3d12_command_list_workgraph_dispatch(struct d3d12_command_list *list, const D3D12_DISPATCH_GRAPH_DESC *desc)
{
    const struct vkd3d_vk_device_procs *vk_procs = &list->device->vk_procs;
    struct d3d12_wg_drain_predication drain_predication;
    const struct vkd3d_unique_resource *backing = NULL;
    const struct d3d12_wg_state_object_program *program;
    const struct vkd3d_wg_v1_fixed_layout *fixed;
    struct vkd3d_wg_v1_backing_layout layout;
    struct vkd3d_scratch_allocation root_param_scratch;
    struct vkd3d_scratch_allocation pool_caps_scratch;
    struct vkd3d_scratch_allocation loop_targets_scratch;
    struct vkd3d_scratch_allocation ctx_scratch;
    struct vkd3d_wg_v1_pool_caps *pool_caps;
    struct vkd3d_wg_v1_dispatch_ctx *ctx;
    struct d3d12_wg_state_object *wg_state;
    VkDeviceAddress multi_input_va = 0;
    VkDeviceSize pending_offset;
    uint32_t wg_state_program_index, i;
    bool pred_suppressed = false, block = false;

    memset(&drain_predication, 0, sizeof(drain_predication));
    memset(&loop_targets_scratch, 0, sizeof(loop_targets_scratch));

    wg_state = (struct d3d12_wg_state_object *)(uintptr_t)list->wg_state.ProgramIdentifier.OpaqueData[1];
    wg_state_program_index = (uint32_t)list->wg_state.ProgramIdentifier.OpaqueData[0];

    if (!wg_state)
    {
        WARN("WG state is not set.\n");
        return;
    }

    d3d12_wg_scratch_fault_reset();
    d3d12_device_check_workgraph_abort(list->device);
    d3d12_wg_state_object_report_lost_records(wg_state);
    d3d12_wg_state_object_report_abandoned(wg_state);

    if (!d3d12_device_supports_workgraphs(list->device) ||
            FAILED(d3d12_device_ensure_workgraph_abort_status(list->device)))
    {
        ERR("Work graph dispatch requires VK_AMDGPU_conditional_loop and VK_EXT_conditional_rendering.\n");
        return;
    }

    d3d12_command_list_end_current_render_pass(list, false);
    d3d12_command_list_debug_mark_begin_region(list, "WGDispatch");

    d3d12_command_list_invalidate_current_pipeline(list, true);
    d3d12_command_list_update_global_descriptor_heap(list);

    d3d12_command_list_workgraph_barrier(list,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

    program = &wg_state->programs[wg_state_program_index];
    fixed = &program->v1_req.fixed;

    if (!vkd3d_wg_v1_compute_layout(&program->v1_req,
            list->wg_state.BackingMemory.StartAddress,
            list->wg_state.BackingMemory.SizeInBytes, &layout))
    {
        ERR("Backing memory invalid (va %#"PRIx64", size %"PRIu64" < %"PRIu64"), the graph does not run.\n",
                list->wg_state.BackingMemory.StartAddress,
                list->wg_state.BackingMemory.SizeInBytes,
                program->v1_req.min_backing_size);
        goto out;
    }

    backing = vkd3d_va_map_deref(&list->device->memory_allocator.va_map,
            list->wg_state.BackingMemory.StartAddress);
    if (!backing)
    {
        ERR("No resource at backing memory %#"PRIx64", the graph does not run.\n",
                list->wg_state.BackingMemory.StartAddress);
        goto out;
    }

    if (!d3d12_command_list_workgraph_allocate_scratch(list,
            VKD3D_SCRATCH_POOL_KIND_UNIFORM_UPLOAD,
            sizeof(union vkd3d_root_parameter_data), D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT,
            &root_param_scratch))
        goto out;

    d3d12_command_list_fetch_root_parameter_data(list, &list->compute_bindings, root_param_scratch.host_ptr);

    if (!d3d12_command_list_workgraph_prepare_multi_input(list, wg_state, program, desc, &multi_input_va))
        goto out;

    if (!d3d12_command_list_workgraph_allocate_scratch(list,
            VKD3D_SCRATCH_POOL_KIND_UNIFORM_UPLOAD,
            (VkDeviceSize)program->num_levels * sizeof(*pool_caps), 64, &pool_caps_scratch))
        goto out;

    pool_caps = pool_caps_scratch.host_ptr;
    memset(pool_caps, 0, (VkDeviceSize)program->num_levels * sizeof(*pool_caps));
    for (i = 1; i < program->num_levels; i++)
    {
        pool_caps[i].payload_va = layout.base_va + layout.payload[i].offset;
        pool_caps[i].unrolled_offsets_va = layout.base_va + layout.unrolled_offsets[i].offset;
        pool_caps[i].payload_cap = (uint32_t)min(layout.payload[i].size, (uint64_t)UINT32_MAX) & ~15u;
        pool_caps[i].entries_cap = (uint32_t)min(
                min(layout.packed_entries.size / 8ull, (uint64_t)program->packed_limit),
                (uint64_t)UINT32_MAX);
        pool_caps[i].offsets_cap = (uint32_t)min(layout.unrolled_offsets[i].size / 4ull, (uint64_t)UINT32_MAX);
    }

    if (!d3d12_command_list_workgraph_allocate_scratch(list,
            VKD3D_SCRATCH_POOL_KIND_UNIFORM_UPLOAD,
            sizeof(struct vkd3d_wg_v1_loop_targets), 32, &loop_targets_scratch))
        goto out;
    memset(loop_targets_scratch.host_ptr, 0, sizeof(struct vkd3d_wg_v1_loop_targets));

    if (!d3d12_command_list_workgraph_allocate_scratch(list,
            VKD3D_SCRATCH_POOL_KIND_UNIFORM_UPLOAD,
            sizeof(*ctx), 64, &ctx_scratch))
        goto out;

    ctx = ctx_scratch.host_ptr;
    memset(ctx, 0, sizeof(*ctx));
    ctx->atomics_va = layout.base_va + fixed->counters_offset;
    ctx->empty_staging_va = layout.base_va + fixed->empty_staging_offset;
    ctx->trailer_pkt_va = layout.trailer_va + 16ull;
    ctx->sched_header_va = layout.base_va + fixed->sched_header_offset;
    ctx->expander_dispatch_va = layout.base_va + fixed->expander_dispatch_cmds_offset;
    ctx->entry_cursor_va = layout.base_va + fixed->entry_cursor_offset;
    ctx->level_cursors_va = layout.base_va + fixed->level_cursors_offset;
    ctx->pool_states_va = layout.base_va + fixed->pool_states_offset;
    ctx->expander_commands_va = layout.base_va + fixed->expander_commands_offset;
    ctx->level_exec_indirects_va = layout.base_va + fixed->level_exec_indirects_offset;
    ctx->broadcast_slices_va = layout.base_va + fixed->broadcast_slices_offset;
    ctx->slot_meta_va = layout.base_va + fixed->slot_meta_offset;
    ctx->level_desc_va = layout.base_va + fixed->level_desc_offset;
    ctx->level_owners_va = layout.base_va + fixed->level_owners_offset;
    ctx->owner_readers_va = layout.base_va + fixed->owner_readers_offset;
    ctx->output_guard_va = layout.base_va + fixed->output_guard_offset;
    ctx->pool_caps_va = pool_caps_scratch.va;
    ctx->multi_input_va = multi_input_va;
    ctx->staging_va = layout.base_va + layout.staging.offset;
    ctx->staging_size = layout.staging.size;
    ctx->lost_records_va = wg_state->lost_records.va;
    ctx->loop_targets_va = loop_targets_scratch.va;
    ctx->abort_status_va = list->device->wg_abort_status_va;
    ctx->num_levels = program->num_levels;
    ctx->num_pipelines = program->num_pipelines;
    ctx->total_occurrences = program->v1_total_occurrences;
    ctx->empty_counts_word_offset = fixed->empty_counts_word_offset;
    ctx->pool_states_words = (uint32_t)(fixed->pool_states_size / sizeof(uint32_t));

    d3d12_command_list_workgraph_drain_suppress(list, &drain_predication);
    pred_suppressed = true;

    /* Reset per-dispatch mutable state outside application predication so pending == 0 if predicated off. */
    d3d12_command_list_workgraph_v1_emit_meta(list, &program->v1_loop_tail, ctx_scratch.va,
            VKD3D_WG_V1_TAIL_INIT, 0, "v1-init");
    d3d12_command_list_workgraph_barrier(list,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
            VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
            VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);

    if (pred_suppressed && drain_predication.enabled_on_command_buffer)
    {
        d3d12_command_list_workgraph_drain_begin(list, wg_state, list->predication.vk_buffer,
                list->predication.vk_buffer_offset);
        block = true;
    }

    /* Fast-path prologue: forward sweep L = 0 .. D - 1 (0 loop rounds when everything fits). */
    d3d12_command_list_workgraph_v1_emit_meta(list, &program->v1_l0_admit, ctx_scratch.va,
            VKD3D_WG_V1_MODE_PROLOGUE, 0, "v1-l0-admit-prologue");
    d3d12_command_list_workgraph_barrier(list,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
            VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
            VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);

    d3d12_command_list_workgraph_v1_dispatch_level_nodes(list, wg_state, program, &layout, backing,
            0, root_param_scratch.va);

    if (program->num_levels > 1)
    {
        d3d12_command_list_workgraph_barrier(list,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        d3d12_command_list_workgraph_v1_emit_meta(list, &program->v1_finalize, ctx_scratch.va,
                VKD3D_WG_V1_MODE_PROLOGUE, 1, "v1-finalize-prologue");
        d3d12_command_list_workgraph_barrier(list,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
                VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
        d3d12_command_list_workgraph_v1_execute_expander(list, program, &layout, backing, 1);
        d3d12_command_list_workgraph_barrier(list,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    }

    for (i = 1; i < program->num_levels; i++)
    {
        d3d12_command_list_workgraph_v1_emit_meta(list, &program->v1_admit, ctx_scratch.va,
                VKD3D_WG_V1_MODE_PROLOGUE, i, "v1-admit-prologue");
        d3d12_command_list_workgraph_barrier(list,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
                VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);

        d3d12_command_list_workgraph_v1_dispatch_level_nodes(list, wg_state, program, &layout, backing,
                i, root_param_scratch.va);

        if (i + 1u < program->num_levels)
        {
            d3d12_command_list_workgraph_barrier(list,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
            d3d12_command_list_workgraph_v1_emit_meta(list, &program->v1_finalize, ctx_scratch.va,
                    VKD3D_WG_V1_MODE_PROLOGUE, i + 1u, "v1-finalize-prologue");
            d3d12_command_list_workgraph_barrier(list,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
                    VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                    VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
            d3d12_command_list_workgraph_v1_execute_expander(list, program, &layout, backing, i + 1u);
            d3d12_command_list_workgraph_barrier(list,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        }
    }

    d3d12_command_list_workgraph_barrier(list,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    d3d12_command_list_workgraph_v1_emit_meta(list, &program->v1_loop_tail, ctx_scratch.va,
            VKD3D_WG_V1_TAIL_PROLOGUE_CHECK, 0, "v1-prologue-check");

    if (block)
    {
        d3d12_command_list_workgraph_drain_end(list);
        block = false;
    }

    /* Unbounded PM4 overflow loop: skipped completely when pending == 0 (fast-path or SetPredication(0)). */
    pending_offset = (layout.base_va - backing->va) + fixed->sched_header_offset;
    {
        struct vkd3d_wg_v1_loop_targets *lt = loop_targets_scratch.host_ptr;
        VkDeviceAddress loop_va = 0, exit_va = 0;
        uint32_t loop_cdw = 0, exit_cdw = 0;

        d3d12_command_list_workgraph_drain_barrier(list);
        d3d12_command_list_workgraph_drain_begin(list, wg_state, backing->vk_buffer, pending_offset);
        VK_CALL(vkCmdBeginConditionalLoopAMDGPU(list->cmd.vk_command_buffer,
                layout.trailer_va, VKD3D_WG_V1_TRAILER_IB_SIZE));
        d3d12_command_list_invalidate_current_pipeline(list, true);

        d3d12_command_list_workgraph_v1_emit_loop_body(list, wg_state, program, &layout, backing,
                ctx_scratch.va, root_param_scratch.va);

        VK_CALL(vkCmdEndConditionalLoopAMDGPU(list->cmd.vk_command_buffer,
                &loop_va, &loop_cdw, &exit_va, &exit_cdw));
        d3d12_command_list_invalidate_current_pipeline(list, true);
        d3d12_command_list_workgraph_drain_end(list);

        lt->loop_va = loop_va;
        lt->loop_cdw = loop_cdw;
        lt->chain_flags = VK_AMDGPU_CONDITIONAL_LOOP_IB_CHAIN_VALID;
        lt->exit_va = exit_va;
        lt->exit_cdw = exit_cdw;
        lt->pad = 0;

        d3d12_command_list_workgraph_drain_barrier(list);
        /* Ensure host observes any no-progress abort_status write deterministically on fence completion. */
        d3d12_command_list_workgraph_barrier(list,
                VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
    }

out:
    if (block)
        d3d12_command_list_workgraph_drain_end(list);
    if (pred_suppressed)
        d3d12_command_list_workgraph_drain_restore(list, &drain_predication);
    d3d12_command_list_debug_mark_end_region(list);
}
