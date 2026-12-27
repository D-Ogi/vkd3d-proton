/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: LGPL-2.1-or-later
 *
 * Which barrier sync scopes are compute work.
 *
 * The engine maps a D3D12 barrier to Vulkan pipeline stages in command.c, inside a function that needs
 * a command list for the queue flags, the ray tracing tier, the attachment shading rate feature and the
 * render pass resolve preference. The rule for the compute stage needs none of them, so it lives here
 * and a host test drives it.
 *
 * The values mirror the IDL (include/vkd3d_d3d12.idl), so that this header needs no D3D12 header of
 * its own. The test pins the mirror, as it does for the Linear Algebra layout constants.
 */

#ifndef __VKD3D_BARRIER_SYNC_H
#define __VKD3D_BARRIER_SYNC_H

#include <stdbool.h>
#include <stdint.h>
#include <vulkan/vulkan_core.h>

#define VKD3D_BARRIER_SYNC_COMPUTE_SHADING 0x80u
#define VKD3D_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW 0x8000u
#define VKD3D_BARRIER_SYNC_CONVERT_LINEAR_ALGEBRA_MATRIX 0x20000000u

/* Whether the sync scope covers the Vulkan compute shader stage.
 *
 * ConvertLinearAlgebraMatrix is one of the three: the conversion the specification defines is compute
 * work, so an application that sets the bit is synchronised against the compute work it did submit
 * rather than against nothing. This engine has no conversion of its own yet.
 *
 * The caller resolves the umbrella scopes before it asks: ALL_SHADING and NON_PIXEL_SHADING add
 * COMPUTE_SHADING to the scope set, so a scope that includes compute shading arrives here with that bit
 * set. ALL returns every stage without asking at all. */
static inline bool vkd3d_barrier_sync_covers_compute(uint32_t sync)
{
    return !!(sync & (VKD3D_BARRIER_SYNC_COMPUTE_SHADING | VKD3D_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW |
            VKD3D_BARRIER_SYNC_CONVERT_LINEAR_ALGEBRA_MATRIX));
}

/* Expand VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT into the explicit enabled
 * pre-rasterization stages for a device so barriers never carry disabled-feature stage
 * bits and srcStageMask can omit TASK_SHADER_BIT_EXT before any task PSO exists. */
static inline VkPipelineStageFlags2 vkd3d_compute_pre_rasterization_stages(
        bool tessellation_shader, bool geometry_shader,
        bool mesh_shader, bool task_shader)
{
    VkPipelineStageFlags2 stages = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT;

    if (tessellation_shader)
    {
        stages |= VK_PIPELINE_STAGE_2_TESSELLATION_CONTROL_SHADER_BIT |
                VK_PIPELINE_STAGE_2_TESSELLATION_EVALUATION_SHADER_BIT;
    }
    if (geometry_shader)
        stages |= VK_PIPELINE_STAGE_2_GEOMETRY_SHADER_BIT;
    if (mesh_shader)
        stages |= VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT;
    if (task_shader)
        stages |= VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT;

    return stages;
}

/* Select pre-rasterization stages for srcStageMask (is_src == true) or dstStageMask
 * (is_src == false). Only srcStageMask may omit VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT
 * while has_task_shader_pso is false; dstStageMask always keeps the full enabled mask
 * so concurrent command list recording, bundles, and cross-CL task barriers stay valid. */
static inline VkPipelineStageFlags2 vkd3d_select_pre_rasterization_stages(
        VkPipelineStageFlags2 full_stages, VkPipelineStageFlags2 no_task_stages,
        bool has_task_shader_pso, bool is_src)
{
    if (is_src && !has_task_shader_pso)
        return no_task_stages;
    return full_stages;
}

/* Whether ExecuteCommandLists must prepend a TASK_SHADER_BIT_EXT -> ALL_COMMANDS_BIT
 * barrier before a command list whose recording-time srcStageMask omitted an enabled
 * TASK_SHADER_BIT_EXT before any task shader PSO existed on the device. */
static inline bool vkd3d_needs_task_src_submit_barrier(
        bool omitted_task_src_stage, bool has_task_shader_pso)
{
    return omitted_task_src_stage && has_task_shader_pso;
}

#endif /* __VKD3D_BARRIER_SYNC_H */
