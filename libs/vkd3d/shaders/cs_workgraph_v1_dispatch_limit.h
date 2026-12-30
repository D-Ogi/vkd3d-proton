// Copyright (c) 2026 D-Ogi
// SPDX-License-Identifier: LGPL-2.1-or-later

#ifndef CS_WORKGRAPH_V1_DISPATCH_LIMIT_H_
#define CS_WORKGRAPH_V1_DISPATCH_LIMIT_H_

#ifndef VKD3D_WG_V1_GLSL
#include <stdint.h>
#define V1_DISPATCH_FN static inline
#else
#define V1_DISPATCH_FN
#endif

/* The unsplit path is selected only when device X supports this count.
 * With the divider, the primary Y is at most 511 and the secondary X 32767.
 * Bound admission before advancing a record or group cursor. */
#define V1_MAX_INDIRECT_GROUPS 0xfffffful
#define V1_WG_DIVIDER 32768u

V1_DISPATCH_FN uint64_t v1_limit_indirect_groups(uint64_t groups)
{
    return groups < V1_MAX_INDIRECT_GROUPS ? groups : V1_MAX_INDIRECT_GROUPS;
}

V1_DISPATCH_FN uint64_t v1_limit_indirect_records(uint64_t records, uint64_t records_per_group)
{
    uint64_t limit = V1_MAX_INDIRECT_GROUPS * records_per_group;
    return records < limit ? records : limit;
}

V1_DISPATCH_FN uint64_t v1_div_round_up_u64(uint64_t records, uint64_t records_per_group)
{
    return records == 0ul ? 0ul : ((records - 1ul) / records_per_group + 1ul);
}

V1_DISPATCH_FN uint64_t v1_indirect_primary_y(uint64_t groups)
{
    return groups / V1_WG_DIVIDER;
}

V1_DISPATCH_FN uint64_t v1_indirect_secondary_x(uint64_t groups)
{
    return groups % V1_WG_DIVIDER;
}

#undef V1_DISPATCH_FN

#endif
