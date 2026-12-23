/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: LGPL-2.1-or-later
 * Private hosted-driver contract for suspending active pipeline statistics
 * queries around internal meta compute dispatches (BD-500).
 * This is not a Vulkan extension and is used only after the named query succeeds.
 */
#ifndef VKD3D_PIPELINE_QUERY_SUSPEND_H
#define VKD3D_PIPELINE_QUERY_SUSPEND_H

#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include <vulkan/vulkan_core.h>

#define BC250_PIPELINE_QUERY_SUSPEND_QUERY_NAME "vkGetPipelineQuerySuspendProcsBC250"
#define BC250_PIPELINE_QUERY_SUSPEND_ABI_VERSION 1u

typedef void (VKAPI_PTR *PFN_bc250_cmd_set_pipeline_query_suspended)(
        VkCommandBuffer commandBuffer, VkBool32 suspended);

typedef struct Bc250PipelineQuerySuspendProcs
{
    uint32_t abi_version;
    uint32_t reserved;
    PFN_bc250_cmd_set_pipeline_query_suspended cmd_set_pipeline_query_suspended;
} Bc250PipelineQuerySuspendProcs;

typedef VkBool32 (VKAPI_PTR *PFN_bc250_get_pipeline_query_suspend_procs)(
        VkDevice device, Bc250PipelineQuerySuspendProcs *out_procs);

static inline bool bc250_pipeline_query_suspend_query_procs(
        PFN_vkGetInstanceProcAddr get_proc_addr, VkDevice vk_device,
        Bc250PipelineQuerySuspendProcs *out_procs)
{
    PFN_bc250_get_pipeline_query_suspend_procs query;
    Bc250PipelineQuerySuspendProcs procs;

    if (!out_procs)
        return false;

    memset(out_procs, 0, sizeof(*out_procs));

    if (!get_proc_addr || vk_device == VK_NULL_HANDLE)
        return false;

    query = (PFN_bc250_get_pipeline_query_suspend_procs)
            get_proc_addr(VK_NULL_HANDLE, BC250_PIPELINE_QUERY_SUSPEND_QUERY_NAME);
    if (!query)
        return false;

    memset(&procs, 0, sizeof(procs));
    procs.abi_version = BC250_PIPELINE_QUERY_SUSPEND_ABI_VERSION;
    if (query(vk_device, &procs) != VK_TRUE ||
            procs.abi_version != BC250_PIPELINE_QUERY_SUSPEND_ABI_VERSION ||
            !procs.cmd_set_pipeline_query_suspended)
        return false;

    *out_procs = procs;
    return true;
}

#endif /* VKD3D_PIPELINE_QUERY_SUSPEND_H */
