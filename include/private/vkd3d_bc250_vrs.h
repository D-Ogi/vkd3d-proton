/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: LGPL-2.1-or-later
 *
 * amdgpu-wddm fork: private hosted-driver VRS provenance query contract
 * (matching Mesa radv_bc250_vrs.h). Resolved via vkGetInstanceProcAddr(VK_NULL_HANDLE,
 * BC250_VRS_PROVENANCE_QUERY_NAME). Generic ICDs without this entry point return NULL,
 * in which case vkd3d treats VK_KHR_fragment_shading_rate as native hardware VRS.
 */
#ifndef __VKD3D_BC250_VRS_H
#define __VKD3D_BC250_VRS_H

#include <stdint.h>
#include <vulkan/vulkan_core.h>

#ifdef __cplusplus
extern "C" {
#endif

#define BC250_VRS_PROVENANCE_QUERY_NAME "bc250QueryVrsProvenance"

enum bc250_vrs_mode
{
    BC250_VRS_MODE_NONE = 0,
    BC250_VRS_MODE_NATIVE_HW = 1,
    BC250_VRS_MODE_SOFTWARE_TIER1 = 2,
    BC250_VRS_MODE_NOOP_STUB = 3,
    BC250_VRS_MODE_SOFTWARE_TIER2 = 4,
};

typedef enum bc250_vrs_mode (VKAPI_PTR *PFN_bc250_query_vrs_provenance)(VkPhysicalDevice physical_device);

#ifdef __cplusplus
}
#endif

#endif /* __VKD3D_BC250_VRS_H */
