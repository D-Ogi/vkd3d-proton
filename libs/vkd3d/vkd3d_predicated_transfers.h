/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: LGPL-2.1-or-later
 * Private hosted-driver contract for D3D12 predicated transfer and resolve commands (BD-456).
 * This is not a Vulkan extension and is used only after the named query succeeds.
 */
#ifndef VKD3D_PREDICATED_TRANSFERS_H
#define VKD3D_PREDICATED_TRANSFERS_H

#include <stdbool.h>
#include <stdint.h>
#include <vulkan/vulkan_core.h>

#define BC250_PREDICATED_TRANSFERS_QUERY_NAME "bc250GetPredicatedTransfersContract"
#define BC250_PREDICATED_TRANSFERS_REVISION 1u
#define BC250_STRUCTURE_TYPE_PREDICATED_TRANSFERS ((VkStructureType)0x7fbc2505)
#define BC250_PREDICATED_TRANSFERS_ENABLE_BIT 0x1u

struct bc250_predicated_transfers_begin_info
{
    VkStructureType sType;
    const void *pNext;
    uint32_t revision;
    uint32_t flags;
};

typedef VkResult (VKAPI_PTR *PFN_bc250_predicated_transfers_query)(VkPhysicalDevice physical_device,
        uint32_t revision, uint32_t structure_size);

static inline bool bc250_predicated_transfers_query_supported(PFN_vkGetInstanceProcAddr get,
        VkPhysicalDevice physical_device)
{
    PFN_bc250_predicated_transfers_query query;
    if (!get || !physical_device)
        return false;
    query = (PFN_bc250_predicated_transfers_query)get(VK_NULL_HANDLE, BC250_PREDICATED_TRANSFERS_QUERY_NAME);
    if (!query)
        return false;
    return query(physical_device, BC250_PREDICATED_TRANSFERS_REVISION,
            sizeof(struct bc250_predicated_transfers_begin_info)) == VK_SUCCESS;
}

#endif /* VKD3D_PREDICATED_TRANSFERS_H */
