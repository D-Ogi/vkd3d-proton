/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: LGPL-2.1-or-later
 *
 * amdgpu-wddm fork: private hosted-driver per-VkQueue inter-submit pipeline sync contract
 * (matching Mesa radv_bc250_pipeline_sync.h). bc250QueryPipelineSyncSupport is resolved ONLY
 * via vkGetInstanceProcAddr(VK_NULL_HANDLE, ...) (matching other private VkPhysicalDevice
 * queries) so a Vulkan loader (vulkan-1.dll) safely returns NULL and never passes a loader
 * trampoline VkPhysicalDevice into the ICD. Generic ICDs without these entry points return
 * NULL, in which case vkd3d keeps its existing barrier command buffer or serializing
 * semaphore behavior.
 */
#ifndef __VKD3D_BC250_PIPELINE_SYNC_H
#define __VKD3D_BC250_PIPELINE_SYNC_H

#include <stdbool.h>
#include <stdint.h>
#include <vulkan/vulkan_core.h>

#ifdef __cplusplus
extern "C" {
#endif

#define BC250_PIPELINE_SYNC_SUPPORT_QUERY_NAME "bc250QueryPipelineSyncSupport"
#define BC250_SET_QUEUE_PIPELINE_SYNC_NAME     "bc250SetQueuePipelineSync"

typedef VkResult (VKAPI_PTR *PFN_bc250_query_pipeline_sync_support)(
        VkPhysicalDevice physical_device, uint32_t *pSupported);
typedef VkResult (VKAPI_PTR *PFN_bc250_set_queue_pipeline_sync)(
        VkQueue queue, VkBool32 enable);

static inline PFN_vkVoidFunction vkd3d_bc250_resolve_queue_pipeline_sync_proc(
        PFN_vkGetInstanceProcAddr get_instance_proc_addr, VkInstance vk_instance,
        PFN_vkGetDeviceProcAddr get_device_proc_addr, VkDevice vk_device, const char *name)
{
    PFN_vkVoidFunction fn = NULL;

    if (get_instance_proc_addr)
    {
        fn = get_instance_proc_addr(VK_NULL_HANDLE, name);
        if (!fn && vk_instance != VK_NULL_HANDLE)
            fn = get_instance_proc_addr(vk_instance, name);
    }
    if (!fn && get_device_proc_addr && vk_device != VK_NULL_HANDLE)
        fn = get_device_proc_addr(vk_device, name);

    return fn;
}

static inline bool vkd3d_bc250_pipeline_sync_query_procs(
        PFN_vkGetInstanceProcAddr get_instance_proc_addr, VkInstance vk_instance,
        PFN_vkGetDeviceProcAddr get_device_proc_addr, VkDevice vk_device,
        VkPhysicalDevice vk_physical_device,
        PFN_bc250_set_queue_pipeline_sync *out_set_queue_pipeline_sync)
{
    PFN_bc250_query_pipeline_sync_support query_support;
    PFN_bc250_set_queue_pipeline_sync set_queue_sync;
    uint32_t supported = 0;

    if (out_set_queue_pipeline_sync)
        *out_set_queue_pipeline_sync = NULL;

    if (!get_instance_proc_addr || vk_physical_device == VK_NULL_HANDLE || !out_set_queue_pipeline_sync)
        return false;

    /* Resolve the VkPhysicalDevice query strictly via VK_NULL_HANDLE: under a Vulkan loader
     * (vulkan-1.dll) this returns NULL rather than resolving through the ICD with a loader
     * trampoline VkPhysicalDevice handle. */
    query_support = (PFN_bc250_query_pipeline_sync_support)get_instance_proc_addr(
            VK_NULL_HANDLE, BC250_PIPELINE_SYNC_SUPPORT_QUERY_NAME);
    if (!query_support)
        return false;

    set_queue_sync = (PFN_bc250_set_queue_pipeline_sync)vkd3d_bc250_resolve_queue_pipeline_sync_proc(
            get_instance_proc_addr, vk_instance, get_device_proc_addr, vk_device,
            BC250_SET_QUEUE_PIPELINE_SYNC_NAME);
    if (!set_queue_sync)
        return false;

    if (query_support(vk_physical_device, &supported) != VK_SUCCESS || !supported)
        return false;

    *out_set_queue_pipeline_sync = set_queue_sync;
    return true;
}

#ifdef __cplusplus
}
#endif

#endif /* __VKD3D_BC250_PIPELINE_SYNC_H */
