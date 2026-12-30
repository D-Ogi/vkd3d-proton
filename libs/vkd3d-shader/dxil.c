/*
 * Copyright 2020 Hans-Kristian Arntzen for Valve Corporation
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
/* Changes for Nagi (amdgpu-wddm), 2026-09-28 to 2026-12-18: Copyright (c) 2026 D-Ogi. GNU LGPL 2.1 or later, see NOTICE. */

#define VKD3D_DBG_CHANNEL VKD3D_DBG_CHANNEL_SHADER

#define DXIL_SPV_ENABLE_EXPERIMENTAL_WORKGRAPHS
#define DXIL_SPV_ENABLE_EXPERIMENTAL_MULTIVIEW
#include "vkd3d_shader_private.h"
#include "vkd3d_pgp_view.h"
#include "vkd3d_utf8.h"
#include "vkd3d_string.h"
#include "vkd3d_shader_diagnostics.h"
#include "vkd3d_coopmat_options.h"
#include <inttypes.h>
#include <stdio.h>
#include <dxil_spirv_c.h>

STATIC_ASSERT(offsetof(struct vkd3d_shader_node_input_push_signature, node_broadcast_slice_bda) ==
        DXIL_SPV_NODE_BROADCAST_SLICE_OFFSET);
STATIC_ASSERT(sizeof(struct vkd3d_shader_node_input_push_signature) ==
        DXIL_SPV_NODE_BROADCAST_SLICE_OFFSET + sizeof(uint64_t));

static bool dxil_match_shader_visibility(enum vkd3d_shader_visibility visibility,
                                         dxil_spv_shader_stage stage)
{
    if (visibility == VKD3D_SHADER_VISIBILITY_ALL)
        return true;

    switch (stage)
    {
        case DXIL_SPV_STAGE_VERTEX:
            return visibility == VKD3D_SHADER_VISIBILITY_VERTEX;
        case DXIL_SPV_STAGE_HULL:
            return visibility == VKD3D_SHADER_VISIBILITY_HULL;
        case DXIL_SPV_STAGE_DOMAIN:
            return visibility == VKD3D_SHADER_VISIBILITY_DOMAIN;
        case DXIL_SPV_STAGE_GEOMETRY:
            return visibility == VKD3D_SHADER_VISIBILITY_GEOMETRY;
        case DXIL_SPV_STAGE_PIXEL:
            return visibility == VKD3D_SHADER_VISIBILITY_PIXEL;
        case DXIL_SPV_STAGE_COMPUTE:
            return visibility == VKD3D_SHADER_VISIBILITY_COMPUTE;
        case DXIL_SPV_STAGE_AMPLIFICATION:
            return visibility == VKD3D_SHADER_VISIBILITY_AMPLIFICATION;
        case DXIL_SPV_STAGE_MESH:
            return visibility == VKD3D_SHADER_VISIBILITY_MESH;
        default:
            return false;
    }
}

static unsigned dxil_resource_flags_from_kind(dxil_spv_resource_kind kind, bool ssbo)
{
    switch (kind)
    {
        case DXIL_SPV_RESOURCE_KIND_RAW_BUFFER:
        case DXIL_SPV_RESOURCE_KIND_STRUCTURED_BUFFER:
            if (ssbo)
                return VKD3D_SHADER_BINDING_FLAG_BUFFER | VKD3D_SHADER_BINDING_FLAG_RAW_SSBO;
            else
                return VKD3D_SHADER_BINDING_FLAG_BUFFER;

        case DXIL_SPV_RESOURCE_KIND_TYPED_BUFFER:
            return VKD3D_SHADER_BINDING_FLAG_BUFFER;

        case DXIL_SPV_RESOURCE_KIND_RT_ACCELERATION_STRUCTURE:
            /* Acceleration structures use aux buffer to store raw AS pointers.
             * As root descriptors, we should check for buffer flag instead. */
            if (ssbo)
                return VKD3D_SHADER_BINDING_FLAG_AUX_BUFFER;
            else
                return VKD3D_SHADER_BINDING_FLAG_BUFFER;

        default:
            return VKD3D_SHADER_BINDING_FLAG_IMAGE;
    }
}

static bool dxil_resource_is_global_heap(const dxil_spv_d3d_binding *d3d_binding)
{
    return d3d_binding->register_index == UINT32_MAX &&
            d3d_binding->register_space == UINT32_MAX &&
            d3d_binding->range_size == UINT32_MAX;
}

static bool vkd3d_shader_resource_binding_is_global_heap(const struct vkd3d_shader_resource_binding *binding)
{
    return binding->register_index == UINT32_MAX &&
            binding->register_space == UINT32_MAX &&
            binding->register_count == UINT32_MAX;
}

static bool dxil_resource_is_in_range(const struct vkd3d_shader_resource_binding *binding,
                                      const dxil_spv_d3d_binding *d3d_binding)
{
    uint32_t available_bindings;
    bool is_inside_range;

    /* Global-heap sentinel (UINT32_MAX, UINT32_MAX, UINT32_MAX) must only match another global-heap
     * sentinel; otherwise an SM 6.6 heap query would falsely match an unbounded table in the
     * OS-reserved register space 0xFFFFFFFF (used by D3D12 Debug Layer GBV). */
    if (vkd3d_shader_resource_binding_is_global_heap(binding) || dxil_resource_is_global_heap(d3d_binding))
        return vkd3d_shader_resource_binding_is_global_heap(binding) && dxil_resource_is_global_heap(d3d_binding);

    if (binding->register_space != d3d_binding->register_space)
        return false;
    if (d3d_binding->register_index < binding->register_index)
        return false;

    /* Unbounded in root signature, so it's always in bounds. */
    if (binding->register_count == UINT_MAX)
        return true;

    is_inside_range = (d3d_binding->register_index - binding->register_index) < binding->register_count;
    if (!is_inside_range)
        return false;

    /* The DXIL binding is unbounded, so it consumes whatever it can consume.
     * In some cases, this means 1 descriptor, which trivializes the unsized array.
     * This is normally benign, however, as a special case we need to demote unsized array or static descriptors
     * in some cases. dxil-spirv will retry the binding query with range of 1. */
    if (d3d_binding->range_size == UINT32_MAX)
        return (binding->flags & VKD3D_SHADER_BINDING_FLAG_BINDLESS) || binding->register_count != 1;

    available_bindings = binding->register_count - (d3d_binding->register_index - binding->register_index);
    return d3d_binding->range_size <= available_bindings;
}

static bool vkd3d_shader_binding_is_root_descriptor(const struct vkd3d_shader_resource_binding *binding)
{
    const uint32_t relevant_flags = VKD3D_SHADER_BINDING_FLAG_RAW_VA |
                                    VKD3D_SHADER_BINDING_FLAG_AUX_BUFFER;
    const uint32_t expected_flags = VKD3D_SHADER_BINDING_FLAG_RAW_VA;
    return (binding->flags & relevant_flags) == expected_flags;
}

struct vkd3d_dxil_remap_userdata
{
    const struct vkd3d_shader_interface_info *shader_interface_info;
    const struct vkd3d_shader_interface_local_info *shader_interface_local_info;
    vkd3d_shader_quirks_t quirks;
    unsigned int num_root_descriptors;
    bool skip_heap_lowering;
};

struct vkd3d_dxil_remap_info
{
    const struct vkd3d_shader_resource_binding *bindings;
    unsigned int shader_interface_flags;
    unsigned int binding_count;
    unsigned int num_root_descriptors;
    unsigned int descriptor_table_offset_words;
    vkd3d_shader_quirks_t quirks;
    bool skip_heap_lowering;
    bool local_root_signature;
};

static dxil_spv_bool dxil_remap_inner(
        const struct vkd3d_dxil_remap_info *remap,
        enum vkd3d_shader_descriptor_type descriptor_type,
        const dxil_spv_d3d_binding *d3d_binding,
        dxil_spv_vulkan_binding *vk_binding,
        uint32_t resource_flags)
{
    unsigned int root_descriptor_index = 0;
    unsigned int i;

    for (i = 0; i < remap->binding_count; i++)
    {
        const struct vkd3d_shader_resource_binding *binding = &remap->bindings[i];
        const uint32_t mask = ~(VKD3D_SHADER_BINDING_FLAG_BINDLESS |
                VKD3D_SHADER_BINDING_FLAG_RAW_VA |
                VKD3D_SHADER_BINDING_FLAG_SAMPLER_POINT_XY |
                VKD3D_SHADER_BINDING_FLAG_SAMPLER_POINT_U_CLAMP |
                VKD3D_SHADER_BINDING_FLAG_SAMPLER_POINT_V_CLAMP);
        uint32_t match_flags = binding->flags & mask;

        if (binding->type == descriptor_type &&
            dxil_resource_is_in_range(binding, d3d_binding) &&
            (match_flags & resource_flags) == resource_flags &&
            dxil_match_shader_visibility(binding->shader_visibility, d3d_binding->stage))
        {
            memset(vk_binding, 0, sizeof(*vk_binding));

            if (vkd3d_shader_binding_is_root_descriptor(binding))
            {
                /* Can happen if dxil-spirv attempts to get a texel buffer fallback when sparse feedback is used.
                 * If we map to a root descriptor, feedback is undefined, so reject the fallback. */
                if (d3d_binding->kind == DXIL_SPV_RESOURCE_KIND_TYPED_BUFFER)
                    return DXIL_SPV_FALSE;

                /* With heap lowering, a root SRV or UAV is not an SSBO at a set and binding:
                 * VK_EXT_descriptor_heap would map that SSBO from a push address
                 * (VK_DESCRIPTOR_MAPPING_SOURCE_PUSH_ADDRESS_EXT), and a buffer mapped from an
                 * address has no length. dxil-spirv reads the length of an SSBO with
                 * OpArrayLength for GetDimensions and for the bounds of 16-bit structured
                 * accesses, which VUID-VkPipelineShaderStageCreateInfo-pNext-11378 forbids
                 * on an address mapping. A D3D12 root descriptor has no size, so a BDA
                 * pointer is the exact equivalent: it is also the path without heap
                 * lowering and the path for alignments that an SSBO cannot meet. */
                if ((remap->shader_interface_flags & VKD3D_SHADER_INTERFACE_HEAP_LOWERING) &&
                    (descriptor_type == VKD3D_SHADER_DESCRIPTOR_TYPE_CBV ||
                        d3d_binding->kind == DXIL_SPV_RESOURCE_KIND_RT_ACCELERATION_STRUCTURE))
                {
                    if (d3d_binding->kind == DXIL_SPV_RESOURCE_KIND_RT_ACCELERATION_STRUCTURE)
                        vk_binding->descriptor_type = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_IDENTITY;
                    else
                        vk_binding->descriptor_type = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_UBO;

                    vk_binding->set = binding->binding.set;
                    vk_binding->binding = binding->binding.binding;
                }
                else
                {
                    vk_binding->descriptor_type = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_BUFFER_DEVICE_ADDRESS;
                    vk_binding->root_constant_index = root_descriptor_index;
                }
            }
            else if (binding->flags & VKD3D_SHADER_BINDING_FLAG_BINDLESS)
            {
                vk_binding->bindless.use_heap = DXIL_SPV_TRUE;
                vk_binding->set = binding->binding.set;
                vk_binding->binding = binding->binding.binding;

                if (dxil_resource_is_global_heap(d3d_binding))
                {
                    vk_binding->bindless.heap_root_offset = 0; /* No constant offset. */
                    vk_binding->root_constant_index = UINT32_MAX; /* No push offset. */
                }
                else
                {
                    bool can_lower;

                    vk_binding->bindless.heap_root_offset = binding->descriptor_offset +
                            d3d_binding->register_index - binding->register_index;
                    vk_binding->root_constant_index = binding->descriptor_table + remap->descriptor_table_offset_words;

                    /* Non-arrayed resources do not hit robustness paths and should use tables as much as possible.
                     * SBT descriptors are always considered bindless despite them being plain descriptors.
                     * When emitting RT exports, we fall back to SM 6.6 style lowering everywhere. */
                    can_lower = !(remap->quirks & VKD3D_SHADER_QUIRK_DESCRIPTOR_HEAP_ROBUSTNESS) ||
                            (d3d_binding->range_size == 1 && !remap->local_root_signature);

                    /* If we can, lower push address + offset into a plain binding to aid readability and
                     * potentially better optimization for drivers. */
                    if ((remap->shader_interface_flags & VKD3D_SHADER_INTERFACE_HEAP_LOWERING) &&
                        can_lower && !remap->skip_heap_lowering &&
                        !(binding->flags & VKD3D_SHADER_BINDING_FLAG_RAW_VA))
                    {
                        vk_binding->bindless.use_heap = DXIL_SPV_FALSE;
                        if (remap->local_root_signature)
                            vk_binding->set = VKD3D_SHADER_LOCAL_TABLES_VIRTUAL_DESCRIPTOR_SET_BASE;
                        else
                            vk_binding->set = VKD3D_SHADER_TABLES_VIRTUAL_DESCRIPTOR_SET_BASE;
                        vk_binding->set += binding->descriptor_table;
                        vk_binding->binding = vk_binding->bindless.heap_root_offset;
                    }
                    else
                    {
                        if (vk_binding->root_constant_index < 2 * remap->num_root_descriptors)
                        {
                            ERR("Bindless push constant table offset is impossible. %u < 2 * %u\n",
                                    vk_binding->root_constant_index, remap->num_root_descriptors);
                            return DXIL_SPV_FALSE;
                        }
                        vk_binding->root_constant_index -= 2 * remap->num_root_descriptors;
                    }
                }

                if (d3d_binding->kind == DXIL_SPV_RESOURCE_KIND_RT_ACCELERATION_STRUCTURE)
                {
                    if (remap->shader_interface_flags & VKD3D_SHADER_INTERFACE_HEAP_LOWERING)
                    {
                        /* We use proper RTAS descriptors in heap. */
                        vk_binding->descriptor_type = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_IDENTITY;
                    }
                    else
                    {
                        /* Acceleration structures are mapped to SSBO uvec2[] array instead of normal heap. */
                        vk_binding->descriptor_type = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_SSBO;
                    }
                }
                else if (descriptor_type == VKD3D_SHADER_DESCRIPTOR_TYPE_UAV &&
                        (binding->flags & VKD3D_SHADER_BINDING_FLAG_AUX_BUFFER) &&
                        !(binding->flags & VKD3D_SHADER_BINDING_FLAG_RAW_VA))
                {
                    /* Force texel buffer path for UAV counters if we need to. */
                    vk_binding->descriptor_type = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_TEXEL_BUFFER;
                }
            }
            else
            {
                vk_binding->set = binding->binding.set;
                vk_binding->binding = binding->binding.binding + d3d_binding->register_index - binding->register_index;

                if (descriptor_type == VKD3D_SHADER_DESCRIPTOR_TYPE_SAMPLER &&
                    (binding->flags & VKD3D_SHADER_BINDING_FLAG_SAMPLER_POINT_XY))
                {
                    bool u_clamp = !!(binding->flags & VKD3D_SHADER_BINDING_FLAG_SAMPLER_POINT_U_CLAMP);
                    bool v_clamp = !!(binding->flags & VKD3D_SHADER_BINDING_FLAG_SAMPLER_POINT_V_CLAMP);

                    assert(vk_binding->descriptor_type == DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_IDENTITY);
                    if (u_clamp && v_clamp)
                        vk_binding->descriptor_type = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_SAMPLER_POINT_CLAMP_CLAMP;
                    else if (u_clamp)
                        vk_binding->descriptor_type = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_SAMPLER_POINT_CLAMP_WRAP;
                    else if (v_clamp)
                        vk_binding->descriptor_type = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_SAMPLER_POINT_WRAP_CLAMP;
                    else
                        vk_binding->descriptor_type = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_SAMPLER_POINT_WRAP_WRAP;
                }
            }

            return DXIL_SPV_TRUE;
        }

        if (vkd3d_shader_binding_is_root_descriptor(binding))
            root_descriptor_index++;
    }

    return DXIL_SPV_FALSE;
}

static dxil_spv_bool dxil_remap(const struct vkd3d_dxil_remap_userdata *remap,
        enum vkd3d_shader_descriptor_type descriptor_type, const struct dxil_spv_d3d_binding *d3d_binding,
        struct dxil_spv_vulkan_binding *vk_binding, unsigned int resource_flags)
{
    const struct vkd3d_shader_interface_local_info *shader_interface_local_info;
    const struct vkd3d_shader_interface_info *shader_interface_info;
    struct vkd3d_dxil_remap_info remap_info;

    shader_interface_info = remap->shader_interface_info;
    shader_interface_local_info = remap->shader_interface_local_info;

    remap_info.bindings = shader_interface_info->bindings;
    remap_info.binding_count = shader_interface_info->binding_count;
    remap_info.descriptor_table_offset_words = shader_interface_info->descriptor_tables.offset / sizeof(uint32_t);
    remap_info.num_root_descriptors = remap->num_root_descriptors;
    remap_info.shader_interface_flags = shader_interface_info->flags;
    remap_info.quirks = remap->quirks;
    remap_info.skip_heap_lowering = remap->skip_heap_lowering ||
            (shader_interface_info->ssbo_exact_size_metadata_offset &&
             d3d_binding->kind == DXIL_SPV_RESOURCE_KIND_STRUCTURED_BUFFER &&
             d3d_binding->alignment < shader_interface_info->ssbo_robustness_size_alignment);
    remap_info.local_root_signature = false;

    if (!dxil_remap_inner(&remap_info, descriptor_type, d3d_binding, vk_binding, resource_flags))
    {
        if (shader_interface_local_info)
        {
            /* This fallback is relevant only so that we can report
             * set/binding for bindless record buffer TABLE descriptor.
             * Root descriptor and constants are resolved internally in dxil-spirv. */
            remap_info.bindings = shader_interface_local_info->bindings;
            remap_info.binding_count = shader_interface_local_info->binding_count;
            /* Not relevant. */
            remap_info.descriptor_table_offset_words = 0;
            remap_info.num_root_descriptors = 0;
            remap_info.local_root_signature = true;

            /* For local table UAVs, we have to be conservative since we globally
             * opted into legacy-style remapping. */
            if (descriptor_type == VKD3D_SHADER_DESCRIPTOR_TYPE_UAV &&
                shader_interface_info->raw_uav_counter_offset != 0)
            {
                remap_info.skip_heap_lowering = true;
            }

            return dxil_remap_inner(&remap_info, descriptor_type, d3d_binding, vk_binding, resource_flags);
        }
        else
            return DXIL_SPV_FALSE;
    }
    else
        return DXIL_SPV_TRUE;
}

static dxil_spv_bool dxil_srv_remap(void *userdata, const dxil_spv_d3d_binding *d3d_binding,
                                    dxil_spv_srv_vulkan_binding *vk_binding)
{
    const struct vkd3d_shader_interface_info *shader_interface_info;
    const struct vkd3d_dxil_remap_userdata *remap = userdata;
    unsigned int resource_flags, resource_flags_ssbo;
    bool use_ssbo;

    shader_interface_info = remap->shader_interface_info;
    resource_flags_ssbo = dxil_resource_flags_from_kind(d3d_binding->kind, true);
    resource_flags = dxil_resource_flags_from_kind(d3d_binding->kind, false);
    use_ssbo = resource_flags_ssbo != resource_flags;

    /* For heap, we have the option to dynamically fall back to texel buffers. */
    if ((shader_interface_info->flags & VKD3D_SHADER_INTERFACE_HEAP_LOWERING) &&
        d3d_binding->kind == DXIL_SPV_RESOURCE_KIND_STRUCTURED_BUFFER &&
        d3d_binding->alignment < shader_interface_info->min_ssbo_alignment)
    {
        use_ssbo = false;
    }

    if (use_ssbo && dxil_remap(remap, VKD3D_SHADER_DESCRIPTOR_TYPE_SRV,
            d3d_binding, &vk_binding->buffer_binding, resource_flags_ssbo))
    {
        /* A root SRV is a BDA pointer (dxil_remap_inner). */
        if (vk_binding->buffer_binding.descriptor_type != DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_BUFFER_DEVICE_ADDRESS)
            vk_binding->buffer_binding.descriptor_type = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_SSBO;

        if (shader_interface_info->flags & VKD3D_SHADER_INTERFACE_SSBO_OFFSET_BUFFER)
        {
            vk_binding->offset_binding.set = shader_interface_info->offset_buffer_binding->set;
            vk_binding->offset_binding.binding = shader_interface_info->offset_buffer_binding->binding;
        }
        return DXIL_SPV_TRUE;
    }
    else
    {
        vk_binding->buffer_binding.descriptor_type = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_TEXEL_BUFFER;
        if (shader_interface_info->flags & VKD3D_SHADER_INTERFACE_TYPED_OFFSET_BUFFER)
        {
            vk_binding->offset_binding.set = shader_interface_info->offset_buffer_binding->set;
            vk_binding->offset_binding.binding = shader_interface_info->offset_buffer_binding->binding;
        }
    }

    return dxil_remap(remap, VKD3D_SHADER_DESCRIPTOR_TYPE_SRV,
            d3d_binding, &vk_binding->buffer_binding, resource_flags);
}

static dxil_spv_bool dxil_sampler_remap(void *userdata, const dxil_spv_d3d_binding *d3d_binding,
                                        dxil_spv_vulkan_binding *vk_binding)
{
    const struct vkd3d_dxil_remap_userdata *remap = userdata;
    return dxil_remap(remap, VKD3D_SHADER_DESCRIPTOR_TYPE_SAMPLER,
            d3d_binding, vk_binding, VKD3D_SHADER_BINDING_FLAG_IMAGE);
}

static dxil_spv_bool dxil_input_remap(void *userdata, const dxil_spv_d3d_vertex_input *d3d_input,
                                      dxil_spv_vulkan_vertex_input *vk_input)
{
    (void)userdata;
    vk_input->location = d3d_input->start_row;
    return DXIL_SPV_TRUE;
}

static dxil_spv_bool dxil_output_remap(void *userdata, const dxil_spv_d3d_stream_output *d3d_output,
                                       dxil_spv_vulkan_stream_output *vk_output)
{
    const struct vkd3d_shader_transform_feedback_info *xfb_info = userdata;
    const struct vkd3d_shader_transform_feedback_element *xfb_element;
    unsigned int buffer_offsets[D3D12_SO_BUFFER_SLOT_COUNT];
    unsigned int i, stride;

    memset(buffer_offsets, 0, sizeof(buffer_offsets));
    xfb_element = NULL;

    for (i = 0; i < xfb_info->element_count; ++i)
    {
        const struct vkd3d_shader_transform_feedback_element *e = &xfb_info->elements[i];

        if (e->semantic_name && e->stream_index == d3d_output->stream &&
                !ascii_strcasecmp(e->semantic_name, d3d_output->semantic) &&
                e->semantic_index == d3d_output->semantic_index)
        {
            xfb_element = e;
            break;
        }

        buffer_offsets[e->output_slot] += 4 * e->component_count;
    }

    if (!xfb_element)
    {
        vk_output->enable = DXIL_SPV_FALSE;
        return DXIL_SPV_TRUE;
    }

    if (xfb_element->output_slot < xfb_info->buffer_stride_count)
    {
        stride = xfb_info->buffer_strides[xfb_element->output_slot];
    }
    else
    {
        stride = 0;
        for (i = 0; i < xfb_info->element_count; ++i)
        {
            const struct vkd3d_shader_transform_feedback_element *e = &xfb_info->elements[i];

            if (e->stream_index == xfb_element->stream_index && e->output_slot == xfb_element->output_slot)
                stride += 4 * e->component_count;
        }
    }

    vk_output->enable = DXIL_SPV_TRUE;
    vk_output->offset = buffer_offsets[xfb_element->output_slot];
    vk_output->stride = stride;
    vk_output->buffer_index = xfb_element->output_slot;
    return DXIL_SPV_TRUE;
}

static dxil_spv_bool dxil_shader_stage_output_capture(void *userdata, const dxil_spv_d3d_shader_stage_io *d3d_input,
                                                      dxil_spv_vulkan_shader_stage_io *vk_input)
{
    struct vkd3d_shader_stage_io_map *io_map = userdata;
    struct vkd3d_shader_stage_io_entry *e;

    if (!(e = vkd3d_shader_stage_io_map_append(io_map, d3d_input->semantic, d3d_input->semantic_index)))
    {
        ERR("Duplicate semantic %s (%u).\n", d3d_input->semantic, d3d_input->semantic_index);
        return false;
    }

    e->vk_location = vk_input->location;
    e->vk_component = vk_input->component;
    e->vk_flags = vk_input->flags;
    return true;
}

int vkd3d_shader_scan_mesh_output_map(const struct vkd3d_shader_code *code,
        const char *entry, struct vkd3d_shader_stage_io_map *map)
{
    struct vkd3d_shader_stage_io_map captured = {0};
    dxil_spv_parsed_blob blob = NULL;
    int ret = VKD3D_ERROR_INVALID_ARGUMENT;

    if (!code || !code->code || !code->size || !map)
        return ret;
    dxil_spv_begin_thread_allocator_context();
    if (dxil_spv_parse_dxil_blob(code->code, code->size, &blob) != DXIL_SPV_SUCCESS)
        goto end;
    if (dxil_spv_parsed_blob_scan_mesh_outputs(blob, entry,
            dxil_shader_stage_output_capture, &captured) != DXIL_SPV_SUCCESS)
        goto end;

    vkd3d_shader_stage_io_map_free(map);
    *map = captured;
    memset(&captured, 0, sizeof(captured));
    ret = VKD3D_OK;
end:
    vkd3d_shader_stage_io_map_free(&captured);
    if (blob)
        dxil_spv_parsed_blob_free(blob);
    dxil_spv_end_thread_allocator_context();
    return ret;
}

static dxil_spv_bool dxil_shader_stage_input_remap(void *userdata, const dxil_spv_d3d_shader_stage_io *d3d_input,
                                                   dxil_spv_vulkan_shader_stage_io *vk_input)
{
    const struct vkd3d_shader_stage_io_map *io_map = userdata;
    const struct vkd3d_shader_stage_io_entry *e;

    if (!(e = vkd3d_shader_stage_io_map_find(io_map, d3d_input->semantic, d3d_input->semantic_index)))
    {
        ERR("Undefined semantic %s (%u).\n", d3d_input->semantic, d3d_input->semantic_index);
        return false;
    }

    vk_input->location = e->vk_location;
    vk_input->component = e->vk_component;
    vk_input->flags = e->vk_flags;
    return true;
}

static dxil_spv_bool dxil_uav_remap(void *userdata, const dxil_spv_uav_d3d_binding *d3d_binding,
                                    dxil_spv_uav_vulkan_binding *vk_binding)
{
    const struct vkd3d_shader_interface_info *shader_interface_info;
    const struct vkd3d_dxil_remap_userdata *remap = userdata;
    unsigned int resource_flags, resource_flags_ssbo;
    struct vkd3d_dxil_remap_userdata tmp_remap;
    bool use_ssbo;

    shader_interface_info = remap->shader_interface_info;
    resource_flags_ssbo = dxil_resource_flags_from_kind(d3d_binding->d3d_binding.kind, true);
    resource_flags = dxil_resource_flags_from_kind(d3d_binding->d3d_binding.kind, false);
    use_ssbo = resource_flags != resource_flags_ssbo;

    /* For heap, we have the option to dynamically fall back to texel buffers. */
    if ((shader_interface_info->flags & VKD3D_SHADER_INTERFACE_HEAP_LOWERING) &&
        d3d_binding->d3d_binding.kind == DXIL_SPV_RESOURCE_KIND_STRUCTURED_BUFFER &&
        d3d_binding->d3d_binding.alignment < shader_interface_info->min_ssbo_alignment)
    {
        use_ssbo = false;
    }

    /* We'll need to use explicit heap lowering here since we cannot mix and match these in dxil-spirv. */
    if (d3d_binding->has_counter && shader_interface_info->raw_uav_counter_offset)
    {
        tmp_remap = *remap;
        tmp_remap.skip_heap_lowering = true;
        remap = &tmp_remap;
    }

    if (use_ssbo)
    {
        if (dxil_remap(remap, VKD3D_SHADER_DESCRIPTOR_TYPE_UAV, &d3d_binding->d3d_binding,
                &vk_binding->buffer_binding, resource_flags_ssbo))
        {
            /* A root UAV is a BDA pointer (dxil_remap_inner). */
            if (vk_binding->buffer_binding.descriptor_type != DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_BUFFER_DEVICE_ADDRESS)
                vk_binding->buffer_binding.descriptor_type = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_SSBO;

            if (shader_interface_info->flags & VKD3D_SHADER_INTERFACE_SSBO_OFFSET_BUFFER)
            {
                vk_binding->offset_binding.set = shader_interface_info->offset_buffer_binding->set;
                vk_binding->offset_binding.binding = shader_interface_info->offset_buffer_binding->binding;
            }
        }
        else if (!dxil_remap(remap, VKD3D_SHADER_DESCRIPTOR_TYPE_UAV, &d3d_binding->d3d_binding,
                &vk_binding->buffer_binding, resource_flags))
        {
            return DXIL_SPV_FALSE;
        }
        else if (vk_binding->buffer_binding.descriptor_type != DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_BUFFER_DEVICE_ADDRESS)
        {
            /* By default, we use TEXEL_BUFFER unless dxil_remap remaps it to BDA.
             * We won't trigger SSBO path when using pure BDA (legacy model).
             * In heap model, we may start checking for SSBO first, which could fallback to BDA. */
            vk_binding->buffer_binding.descriptor_type = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_TEXEL_BUFFER;
            if (shader_interface_info->flags & VKD3D_SHADER_INTERFACE_TYPED_OFFSET_BUFFER)
            {
                vk_binding->offset_binding.set = shader_interface_info->offset_buffer_binding->set;
                vk_binding->offset_binding.binding = shader_interface_info->offset_buffer_binding->binding;
            }
        }
    }
    else
    {
        vk_binding->buffer_binding.descriptor_type = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_TEXEL_BUFFER;
        if (!dxil_remap(remap, VKD3D_SHADER_DESCRIPTOR_TYPE_UAV, &d3d_binding->d3d_binding,
                &vk_binding->buffer_binding, resource_flags))
        {
            return DXIL_SPV_FALSE;
        }

        if (shader_interface_info->flags & VKD3D_SHADER_INTERFACE_TYPED_OFFSET_BUFFER)
        {
            vk_binding->offset_binding.set = shader_interface_info->offset_buffer_binding->set;
            vk_binding->offset_binding.binding = shader_interface_info->offset_buffer_binding->binding;
        }
    }

    if (d3d_binding->has_counter)
    {
        if (!dxil_remap(remap, VKD3D_SHADER_DESCRIPTOR_TYPE_UAV, &d3d_binding->d3d_binding,
                &vk_binding->counter_binding, VKD3D_SHADER_BINDING_FLAG_AUX_BUFFER))
        {
            return DXIL_SPV_FALSE;
        }
    }

    return DXIL_SPV_TRUE;
}

static dxil_spv_bool dxil_cbv_remap(void *userdata, const dxil_spv_d3d_binding *d3d_binding,
                                    dxil_spv_cbv_vulkan_binding *vk_binding)
{
    const struct vkd3d_shader_interface_info *shader_interface_info;
    const struct vkd3d_dxil_remap_userdata *remap = userdata;
    unsigned int i;

    shader_interface_info = remap->shader_interface_info;

    /* Try to map to root constant -> push constant. */
    for (i = 0; i < shader_interface_info->push_constant_buffer_count; i++)
    {
        const struct vkd3d_shader_push_constant_buffer *push = &shader_interface_info->push_constant_buffers[i];
        if (push->register_space == d3d_binding->register_space &&
            push->register_index == d3d_binding->register_index &&
            dxil_match_shader_visibility(push->shader_visibility, d3d_binding->stage))
        {
            memset(vk_binding, 0, sizeof(*vk_binding));
            vk_binding->push_constant = DXIL_SPV_TRUE;
            vk_binding->vulkan.push_constant.offset_in_words = push->offset / sizeof(uint32_t);
            if (vk_binding->vulkan.push_constant.offset_in_words < remap->num_root_descriptors * 2)
            {
                ERR("Root descriptor offset of %u is impossible with %u root descriptors.\n",
                    vk_binding->vulkan.push_constant.offset_in_words, remap->num_root_descriptors);
                return DXIL_SPV_FALSE;
            }
            vk_binding->vulkan.push_constant.offset_in_words -= remap->num_root_descriptors * 2;
            return DXIL_SPV_TRUE;
        }
    }

    vk_binding->push_constant = DXIL_SPV_FALSE;
    return dxil_remap(remap, VKD3D_SHADER_DESCRIPTOR_TYPE_CBV,
            d3d_binding, &vk_binding->vulkan.uniform_binding,
            VKD3D_SHADER_BINDING_FLAG_BUFFER);
}

static void vkd3d_dxil_log_callback(void *userdata, dxil_spv_log_level level, const char *msg)
{
    /* msg already has a newline. */
    (void)userdata;
    switch (level)
    {
    case DXIL_SPV_LOG_LEVEL_ERROR:
        ERR("dxil-spirv: %s", msg);
        break;

    case DXIL_SPV_LOG_LEVEL_WARN:
        WARN("dxil-spirv: %s", msg);
        break;

    default:
    case DXIL_SPV_LOG_LEVEL_DEBUG:
        TRACE("dxil-spirv: %s", msg);
        break;
    }
}

static bool dxil_match_shader_stage(dxil_spv_shader_stage blob_stage, VkShaderStageFlagBits expected)
{
    VkShaderStageFlagBits stage;

    switch (blob_stage)
    {
        case DXIL_SPV_STAGE_VERTEX: stage = VK_SHADER_STAGE_VERTEX_BIT; break;
        case DXIL_SPV_STAGE_HULL: stage = VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT; break;
        case DXIL_SPV_STAGE_DOMAIN: stage = VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT; break;
        case DXIL_SPV_STAGE_GEOMETRY: stage = VK_SHADER_STAGE_GEOMETRY_BIT; break;
        case DXIL_SPV_STAGE_PIXEL: stage = VK_SHADER_STAGE_FRAGMENT_BIT; break;
        case DXIL_SPV_STAGE_COMPUTE: stage = VK_SHADER_STAGE_COMPUTE_BIT; break;
        case DXIL_SPV_STAGE_AMPLIFICATION: stage = VK_SHADER_STAGE_TASK_BIT_EXT; break;
        case DXIL_SPV_STAGE_MESH: stage = VK_SHADER_STAGE_MESH_BIT_EXT; break;
        default: return false;
    }

    if (stage != expected)
    {
        ERR("Expected VkShaderStage #%x, but got VkShaderStage #%x.\n", expected, stage);
        return false;
    }

    return true;
}

static const struct vkd3d_quirk_to_dxil_mapping
{
    vkd3d_shader_quirks_t vkd3d_quirk;
    dxil_spv_shader_quirk dxil_quirk;
} vkd3d_quirk_mapping[] = {
    { VKD3D_SHADER_QUIRK_FORCE_DEVICE_MEMORY_BARRIER_THREAD_GROUP_COHERENCY,
            DXIL_SPV_SHADER_QUIRK_FORCE_DEVICE_MEMORY_BARRIERS_THREAD_GROUP_COHERENCE },
    { VKD3D_SHADER_QUIRK_ASSUME_BROKEN_SUB_8x8_CUBE_MIPS, DXIL_SPV_SHADER_QUIRK_ASSUME_BROKEN_SUB_8x8_CUBE_MIPS },
    { VKD3D_SHADER_QUIRK_FORCE_ROBUST_PHYSICAL_CBV_LOAD_FORWARDING, DXIL_SPV_SHADER_QUIRK_ROBUST_PHYSICAL_CBV_FORWARDING },
    { VKD3D_SHADER_QUIRK_AGGRESSIVE_NONUNIFORM, DXIL_SPV_SHADER_QUIRK_AGGRESSIVE_NONUNIFORM },
    { VKD3D_SHADER_QUIRK_PROMOTE_GROUP_TO_DEVICE_MEMORY_BARRIER, DXIL_SPV_SHADER_QUIRK_PROMOTE_GROUP_TO_DEVICE_MEMORY_BARRIER },
    { VKD3D_SHADER_QUIRK_FIXUP_LOOP_HEADER_UNDEF_PHIS, DXIL_SPV_SHADER_QUIRK_FIXUP_LOOP_HEADER_UNDEF_PHIS },
    { VKD3D_SHADER_QUIRK_FIXUP_RSQRT_INF_NAN, DXIL_SPV_SHADER_QUIRK_FIXUP_RSQRT_INF_NAN },
    { VKD3D_SHADER_QUIRK_IGNORE_PRIMITIVE_SHADING_RATE, DXIL_SPV_SHADER_QUIRK_IGNORE_PRIMITIVE_SHADING_RATE },
    { VKD3D_SHADER_QUIRK_FORCE_TGSM_BARRIERS, DXIL_SPV_SHADER_QUIRK_GROUP_SHARED_AUTO_BARRIER },
    { VKD3D_SHADER_QUIRK_ROBUST_COMPUTE_QUAD_BROADCAST, DXIL_SPV_SHADER_QUIRK_ROBUST_COMPUTE_QUAD_BROADCAST },
    { VKD3D_SHADER_QUIRK_CLAMP_WAVE_SIZE_TO_THREAD_GROUP32, DXIL_SPV_SHADER_QUIRK_CLAMP_WAVE_SIZE_TO_THREAD_GROUP_32 },
    { VKD3D_SHADER_QUIRK_ENABLE_FAIR_SCHEDULING, DXIL_SPV_SHADER_QUIRK_NON_SEMANTIC_SIGNAL_CONCURRENT_WORKGROUP },
    { VKD3D_SHADER_QUIRK_FORCE_NONUNIFORM_RT, DXIL_SPV_SHADER_QUIRK_FORCE_NONUNIFORM },
    { VKD3D_SHADER_QUIRK_FORCE_DENORM_LEGACY_FP16_CONVERSIONS, DXIL_SPV_SHADER_QUIRK_FORCE_DENORM_PRESERVE_FP16_CONVERSIONS },
    { VKD3D_SHADER_QUIRK_LEGACY_MEMORY_MODEL_COHERENT_IMAGES, DXIL_SPV_SHADER_QUIRK_FORCE_LEGACY_MEMORY_MODEL_COHERENT_IMAGES },
};

static bool vkd3d_dxil_converter_set_quirks(dxil_spv_converter converter,
        const struct vkd3d_shader_interface_info *shader_interface_info,
        vkd3d_shader_quirks_t quirks)
{
    unsigned int i;

    for (i = 0; i < ARRAY_SIZE(vkd3d_quirk_mapping); i++)
    {
        if (quirks & vkd3d_quirk_mapping[i].vkd3d_quirk)
        {
            const dxil_spv_option_shader_quirk helper =
                    { { DXIL_SPV_OPTION_SHADER_QUIRK }, vkd3d_quirk_mapping[i].dxil_quirk };
            if (dxil_spv_converter_add_option(converter, &helper.base) != DXIL_SPV_SUCCESS)
                return false;
        }
    }

    if (quirks & VKD3D_SHADER_QUIRK_FORCE_LOOP)
    {
        struct dxil_spv_option_branch_control helper = { { DXIL_SPV_OPTION_BRANCH_CONTROL } };
        helper.force_loop = DXIL_SPV_TRUE;
        if (dxil_spv_converter_add_option(converter, &helper.base) != DXIL_SPV_SUCCESS)
        {
            WARN("dxil-spirv does not support BRANCH_CONTROL.\n");
            return false;
        }
    }

    if (quirks & VKD3D_SHADER_QUIRK_INVARIANT_POSITION)
    {
        const dxil_spv_option_invariant_position helper =
                { { DXIL_SPV_OPTION_INVARIANT_POSITION }, DXIL_SPV_TRUE };
        if (dxil_spv_converter_add_option(converter, &helper.base) != DXIL_SPV_SUCCESS)
        {
            ERR("dxil-spirv does not support INVARIANT_POSITION.\n");
            return false;
        }
    }

    if (quirks & VKD3D_SHADER_QUIRK_FORCE_SUBGROUP_SIZE_1)
    {
        const dxil_spv_option_force_subgroup_size helper =
                { { DXIL_SPV_OPTION_FORCE_SUBGROUP_SIZE }, 1, DXIL_SPV_FALSE };
        if (dxil_spv_converter_add_option(converter, &helper.base) != DXIL_SPV_SUCCESS)
        {
            ERR("dxil-spirv does not support FORCE_SUBGROUP_SIZE_1.\n");
            return false;
        }
    }

    if (quirks & VKD3D_SHADER_QUIRK_REWRITE_GRAD_TO_BIAS)
    {
        const dxil_spv_option_sample_grad_optimization_control helper =
                { { DXIL_SPV_OPTION_SAMPLE_GRAD_OPTIMIZATION_CONTROL }, DXIL_SPV_TRUE, DXIL_SPV_TRUE };
        if (dxil_spv_converter_add_option(converter, &helper.base) != DXIL_SPV_SUCCESS)
        {
            ERR("dxil-spirv does not support SAMPLE_GRAD_OPTIMIZATION_CONTROL.\n");
            return false;
        }
    }

    if ((quirks & VKD3D_SHADER_QUIRK_DESCRIPTOR_HEAP_ROBUSTNESS) &&
            (shader_interface_info->flags & VKD3D_SHADER_INTERFACE_RAW_VA_ALIAS_DESCRIPTOR_BUFFER))
    {
        /* Checking for RAW_VA_ALIAS_DESCRIPTOR_BUFFER is technically not needed,
         * but only RADV is affected here and NV miscompiles shaders if you only query OpArrayLength
         * from a descriptor buffer SSBO. */
        struct dxil_spv_option_descriptor_heap_robustness helper = { { DXIL_SPV_OPTION_DESCRIPTOR_HEAP_ROBUSTNESS },
                DXIL_SPV_TRUE };

        if (dxil_spv_converter_add_option(converter, &helper.base) != DXIL_SPV_SUCCESS)
        {
            WARN("dxil-spirv does not support DESCRIPTOR_HEAP_ROBUSTNESS.\n");
            return false;
        }
    }

    return true;
}

static bool vkd3d_dxil_converter_can_use_soft_float_fp16_conv(
        const struct vkd3d_shader_compile_arguments *compiler_args)
{
    /* Only enter this path if we can determine that fp16 denorms are explicitly not supported.
     * This is a bit quirky since we should be able key off the plain preserve extension,
     * but we need to avoid hitting NVIDIA's weird cases here where we *assume* FP16 denorms
     * without explicitly declare it in the shader (_DEFAULT).
     * NVIDIA doesn't really expose denorm control in a useful way, and
     * we rely on the default behavior instead to avoid leaking FP16 denorm state into FP32. */

    unsigned int i;
    for (i = 0; i < compiler_args->target_extension_count; i++)
        if (compiler_args->target_extensions[i] == VKD3D_SHADER_TARGET_EXTENSION_SUPPORT_FP16_DENORM_PRESERVE ||
            compiler_args->target_extensions[i] == VKD3D_SHADER_TARGET_EXTENSION_SUPPORT_FP16_DENORM_PRESERVE_DEFAULT)
            return false;

    return true;
}

static int vkd3d_dxil_converter_set_options(dxil_spv_converter converter,
        const struct vkd3d_shader_interface_info *shader_interface_info,
        const struct vkd3d_shader_compile_arguments *compiler_args,
        vkd3d_shader_quirks_t quirks, vkd3d_shader_hash_t hash, const char *export, bool bda)
{
    dxil_spv_option_compute_shader_derivatives compute_shader_derivatives = {{ DXIL_SPV_OPTION_COMPUTE_SHADER_DERIVATIVES }};
    dxil_spv_option_denorm_preserve_support denorm_preserve = {{ DXIL_SPV_OPTION_DENORM_PRESERVE_SUPPORT }};
    dxil_spv_option_float8_support float8 = {{ DXIL_SPV_OPTION_FLOAT8_SUPPORT }};
    /* One option carries every cooperative matrix maintenance1 sub-capability, so the target
     * extensions accumulate into it and it is added once, as float8 above is. */
    dxil_spv_option_cooperative_matrix_maintenance1_support coopmat_maintenance1 =
            {{ DXIL_SPV_OPTION_COOPERATIVE_MATRIX_MAINTENANCE_1_SUPPORT }};
    dxil_spv_option_mixed_float_dot_product mixed_float_dot =
            {{ DXIL_SPV_OPTION_MIXED_FLOAT_DOT_PRODUCT }};
    bool linear_algebra_requested = false;
    bool bfloat16_requested = false;
    unsigned int i, j, max_tess_factor;

    if (!vkd3d_dxil_converter_can_use_soft_float_fp16_conv(compiler_args))
        quirks &= ~VKD3D_SHADER_QUIRK_FORCE_DENORM_LEGACY_FP16_CONVERSIONS;

    if (!vkd3d_dxil_converter_set_quirks(converter, shader_interface_info, quirks))
    {
        ERR("dxil-spirv does not support SHADER_QUIRK.\n");
        return VKD3D_ERROR_NOT_IMPLEMENTED;
    }

    {
        struct dxil_spv_option_ssbo_alignment helper =
                { { DXIL_SPV_OPTION_SSBO_ALIGNMENT }, shader_interface_info->min_ssbo_alignment };

        /* If we don't have an offset buffer, never enter a situation where it may be used by dxil-spirv.
         * This is relevant for e.g. 16-bit structured buffers with awkward alignments. */
        if ((shader_interface_info->flags & VKD3D_SHADER_INTERFACE_SSBO_OFFSET_BUFFER) == 0)
            helper.alignment = 1;

        if (dxil_spv_converter_add_option(converter, &helper.base) != DXIL_SPV_SUCCESS)
        {
            ERR("dxil-spirv does not support SSBO_ALIGNMENT.\n");
            return VKD3D_ERROR_NOT_IMPLEMENTED;
        }
    }

    {
        struct dxil_spv_option_ssbo_robustness_size_alignment helper =
                { { DXIL_SPV_OPTION_SSBO_ROBUSTNESS_SIZE_ALIGNMENT },
                    max(1u, shader_interface_info->ssbo_robustness_size_alignment) };
        if (dxil_spv_converter_add_option(converter, &helper.base) != DXIL_SPV_SUCCESS)
        {
            ERR("dxil-spirv does not support SSBO_ROBUSTNESS_SIZE_ALIGNMENT.\n");
            return VKD3D_ERROR_NOT_IMPLEMENTED;
        }
    }

    if (shader_interface_info->ssbo_exact_size_metadata_offset)
    {
        struct dxil_spv_option_ssbo_exact_size_metadata helper =
                {{DXIL_SPV_OPTION_SSBO_EXACT_SIZE_METADATA}, shader_interface_info->ssbo_exact_size_metadata_offset};
        if (dxil_spv_converter_add_option(converter, &helper.base) != DXIL_SPV_SUCCESS)
            return VKD3D_ERROR_NOT_IMPLEMENTED;
    }

    if (shader_interface_info->flags & VKD3D_SHADER_INTERFACE_PUSH_CONSTANTS_AS_UNIFORM_BUFFER)
    {
        const struct dxil_spv_option_root_constant_inline_uniform_block helper =
                { { DXIL_SPV_OPTION_ROOT_CONSTANT_INLINE_UNIFORM_BLOCK },
                        shader_interface_info->push_constant_ubo_binding->set,
                        shader_interface_info->push_constant_ubo_binding->binding,
                        DXIL_SPV_TRUE };
        if (dxil_spv_converter_add_option(converter, &helper.base) != DXIL_SPV_SUCCESS)
        {
            ERR("dxil-spirv does not support PUSH_CONSTANTS_AS_UNIFORM_BUFFER.\n");
            return VKD3D_ERROR_NOT_IMPLEMENTED;
        }
    }

    if (shader_interface_info->flags & VKD3D_SHADER_INTERFACE_BINDLESS_CBV_AS_STORAGE_BUFFER)
    {
        static const struct dxil_spv_option_bindless_cbv_ssbo_emulation helper =
                { { DXIL_SPV_OPTION_BINDLESS_CBV_SSBO_EMULATION },
                    DXIL_SPV_TRUE };
        if (dxil_spv_converter_add_option(converter, &helper.base) != DXIL_SPV_SUCCESS)
        {
            ERR("dxil-spirv does not support BINDLESS_CBV_AS_STORAGE_BUFFER.\n");
            return VKD3D_ERROR_NOT_IMPLEMENTED;
        }
    }

    if (bda)
    {
        const struct dxil_spv_option_physical_storage_buffer helper =
                { { DXIL_SPV_OPTION_PHYSICAL_STORAGE_BUFFER }, DXIL_SPV_TRUE };
        if (dxil_spv_converter_add_option(converter, &helper.base) != DXIL_SPV_SUCCESS)
        {
            ERR("dxil-spirv does not support PHYSICAL_STORAGE_BUFFER.\n");
            return VKD3D_ERROR_NOT_IMPLEMENTED;
        }
    }

    if (shader_interface_info->flags & VKD3D_SHADER_INTERFACE_TYPED_OFFSET_BUFFER)
    {
        const struct dxil_spv_option_bindless_typed_buffer_offsets helper =
                { { DXIL_SPV_OPTION_BINDLESS_TYPED_BUFFER_OFFSETS },
                    DXIL_SPV_TRUE };
        if (dxil_spv_converter_add_option(converter, &helper.base) != DXIL_SPV_SUCCESS)
        {
            ERR("dxil-spirv does not support BINDLESS_TYPED_BUFFER_OFFSETS.\n");
            return VKD3D_ERROR_NOT_IMPLEMENTED;
        }
    }

#ifdef VKD3D_ENABLE_DESCRIPTOR_QA
    if (shader_interface_info->descriptor_qa_control_binding &&
            shader_interface_info->descriptor_qa_payload_binding)
    {
        if (shader_interface_info->flags & VKD3D_SHADER_INTERFACE_DESCRIPTOR_QA_BUFFER)
        {
            struct dxil_spv_option_descriptor_qa helper;
            helper.base.type = DXIL_SPV_OPTION_DESCRIPTOR_QA;
            helper.enabled = DXIL_SPV_TRUE;
            helper.version = DXIL_SPV_DESCRIPTOR_QA_INTERFACE_VERSION;
            helper.shader_hash = hash;
            helper.global_desc_set = shader_interface_info->descriptor_qa_payload_binding->set;
            helper.global_binding = shader_interface_info->descriptor_qa_payload_binding->binding;
            helper.heap_desc_set = shader_interface_info->descriptor_qa_control_binding->set;
            helper.heap_binding = shader_interface_info->descriptor_qa_control_binding->binding;

            if (dxil_spv_converter_add_option(converter, &helper.base) != DXIL_SPV_SUCCESS)
            {
                ERR("dxil-spirv does not support DESCRIPTOR_QA_BUFFER.\n");
                return VKD3D_ERROR_NOT_IMPLEMENTED;
            }
        }
        else if (shader_interface_info->flags & VKD3D_SHADER_INTERFACE_INSTRUCTION_QA_BUFFER)
        {
            struct dxil_spv_option_instruction_instrumentation helper;
            helper.base.type = DXIL_SPV_OPTION_INSTRUCTION_INSTRUMENTATION;
            helper.enabled = DXIL_SPV_TRUE;
            helper.version = DXIL_SPV_INSTRUCTION_INSTRUMENTATION_INTERFACE_VERSION;
            helper.shader_hash = hash;
            helper.payload_desc_set = shader_interface_info->descriptor_qa_payload_binding->set;
            helper.payload_binding = shader_interface_info->descriptor_qa_payload_binding->binding;
            helper.control_desc_set = shader_interface_info->descriptor_qa_control_binding->set;
            helper.control_binding = shader_interface_info->descriptor_qa_control_binding->binding;
            helper.type = DXIL_SPV_INSTRUCTION_INSTRUMENTATION_INT_MAX;

            if (shader_interface_info->flags & VKD3D_SHADER_INTERFACE_INSTRUCTION_QA_BUFFER_FULL)
                helper.type = DXIL_SPV_INSTRUCTION_INSTRUMENTATION_TYPE_FULL_NAN_INF;
            else if (shader_interface_info->flags & VKD3D_SHADER_INTERFACE_INSTRUCTION_QA_BUFFER_FLUSH_NAN)
                helper.type = DXIL_SPV_INSTRUCTION_INSTRUMENTATION_TYPE_FLUSH_NAN_TO_ZERO;
            else if (shader_interface_info->flags & VKD3D_SHADER_INTERFACE_INSTRUCTION_QA_BUFFER_EXPECT_ASSUME)
                helper.type = DXIL_SPV_INSTRUCTION_INSTRUMENTATION_TYPE_EXPECT_ASSUME;
            else if (shader_interface_info->flags & VKD3D_SHADER_INTERFACE_INSTRUCTION_QA_BUFFER_SYNC)
                helper.type = DXIL_SPV_INSTRUCTION_INSTRUMENTATION_TYPE_BUFFER_SYNCHRONIZATION_VALIDATION;
            else if (shader_interface_info->flags & VKD3D_SHADER_INTERFACE_INSTRUCTION_QA_BUFFER_SYNC_COMPUTE)
            {
                if (shader_interface_info->stage == VK_SHADER_STAGE_COMPUTE_BIT)
                    helper.type = DXIL_SPV_INSTRUCTION_INSTRUMENTATION_TYPE_BUFFER_SYNCHRONIZATION_VALIDATION;
            }
            else
                helper.type = DXIL_SPV_INSTRUCTION_INSTRUMENTATION_TYPE_EXTERNALLY_VISIBLE_WRITE_NAN_INF;

            if (helper.type != DXIL_SPV_INSTRUCTION_INSTRUMENTATION_INT_MAX)
            {
                if (dxil_spv_converter_add_option(converter, &helper.base) != DXIL_SPV_SUCCESS)
                {
                    ERR("dxil-spirv does not support INSTRUCTION_INSTRUMENTATION.\n");
                    return VKD3D_ERROR_NOT_IMPLEMENTED;
                }
            }
        }
    }
#endif

    {
        const struct dxil_spv_option_sbt_descriptor_size_log2 helper =
                { { DXIL_SPV_OPTION_SBT_DESCRIPTOR_SIZE_LOG2 },
                        vkd3d_bitmask_tzcnt32(shader_interface_info->descriptor_size_cbv_srv_uav),
                        vkd3d_bitmask_tzcnt32(shader_interface_info->descriptor_size_sampler) };
        if (dxil_spv_converter_add_option(converter, &helper.base) != DXIL_SPV_SUCCESS)
        {
            ERR("dxil-spirv does not support SBT_DESCRIPTOR_SIZE_LOG2.\n");
            return VKD3D_ERROR_NOT_IMPLEMENTED;
        }
    }

    if (shader_interface_info->flags & VKD3D_SHADER_INTERFACE_RAW_VA_ALIAS_DESCRIPTOR_BUFFER)
    {
        const struct dxil_spv_option_physical_address_descriptor_indexing helper =
                { { DXIL_SPV_OPTION_PHYSICAL_ADDRESS_DESCRIPTOR_INDEXING },
                    shader_interface_info->descriptor_size_cbv_srv_uav / sizeof(VkDeviceAddress),
                    shader_interface_info->raw_uav_counter_offset / sizeof(VkDeviceAddress) };

        if (dxil_spv_converter_add_option(converter, &helper.base) != DXIL_SPV_SUCCESS)
        {
            ERR("dxil-spirv does not support PHYSICAL_ADDRESS_DESCRIPTOR_INDEXING.\n");
            return VKD3D_ERROR_NOT_IMPLEMENTED;
        }
    }

    {
        const struct dxil_spv_option_bindless_offset_buffer_layout helper =
                { { DXIL_SPV_OPTION_BINDLESS_OFFSET_BUFFER_LAYOUT },
                    0, 1, 2 };
        if (dxil_spv_converter_add_option(converter, &helper.base) != DXIL_SPV_SUCCESS)
        {
            ERR("dxil-spirv does not support BINDLESS_OFFSET_BUFFER_LAYOUT.\n");
            return VKD3D_ERROR_NOT_IMPLEMENTED;
        }
    }

    {
        bool force_nocontract =
                (quirks & VKD3D_SHADER_QUIRK_FORCE_NOCONTRACT_MATH) ||
                ((quirks & VKD3D_SHADER_QUIRK_FORCE_NOCONTRACT_MATH_VS) &&
                shader_interface_info->stage == VK_SHADER_STAGE_VERTEX_BIT);

        const struct dxil_spv_option_precise_control helper =
                { { DXIL_SPV_OPTION_PRECISE_CONTROL },
                    force_nocontract ? DXIL_SPV_TRUE : DXIL_SPV_FALSE,
                    DXIL_SPV_FALSE };

        if (dxil_spv_converter_add_option(converter, &helper.base) != DXIL_SPV_SUCCESS)
        {
            WARN("dxil-spirv does not support PRECISE_CONTROL.\n");
            return VKD3D_ERROR_NOT_IMPLEMENTED;
        }
    }

    {
        char buffer[1024];
        const struct dxil_spv_option_shader_source_file helper =
                { { DXIL_SPV_OPTION_SHADER_SOURCE_FILE }, buffer };

        if (export)
            snprintf(buffer, sizeof(buffer), "%016"PRIx64".%s.dxil", hash, export);
        else
            sprintf(buffer, "%016"PRIx64".dxil", hash);

        if (dxil_spv_converter_add_option(converter, &helper.base) != DXIL_SPV_SUCCESS)
            WARN("dxil-spirv does not support SHADER_SOURCE_FILE.\n");
    }

    {
        const struct dxil_spv_option_precise_control helper =
                { { DXIL_SPV_OPTION_PRECISE_CONTROL },
                    (quirks & VKD3D_SHADER_QUIRK_FORCE_NOCONTRACT_MATH) ? DXIL_SPV_TRUE : DXIL_SPV_FALSE,
                    DXIL_SPV_FALSE };
        if (dxil_spv_converter_add_option(converter, &helper.base) != DXIL_SPV_SUCCESS)
        {
            WARN("dxil-spirv does not support PRECISE_CONTROL.\n");
            return VKD3D_ERROR_NOT_IMPLEMENTED;
        }
    }

    {
        const struct dxil_spv_option_subgroup_properties helper =
                { { DXIL_SPV_OPTION_SUBGROUP_PROPERTIES },
                        compiler_args->min_subgroup_size,
                        compiler_args->max_subgroup_size };
        if (dxil_spv_converter_add_option(converter, &helper.base) != DXIL_SPV_SUCCESS)
        {
            WARN("dxil-spirv does not support SUBGROUP_PROPERTIES.\n");
            return VKD3D_ERROR_NOT_IMPLEMENTED;
        }
    }

    if (compiler_args)
    {
        for (i = 0; i < compiler_args->target_extension_count; i++)
        {
            if (compiler_args->target_extensions[i] == VKD3D_SHADER_TARGET_EXTENSION_SPV_EXT_DEMOTE_TO_HELPER_INVOCATION)
            {
                static const dxil_spv_option_shader_demote_to_helper helper =
                        { { DXIL_SPV_OPTION_SHADER_DEMOTE_TO_HELPER }, DXIL_SPV_TRUE };
                if (dxil_spv_converter_add_option(converter, &helper.base) != DXIL_SPV_SUCCESS)
                {
                    WARN("dxil-spirv does not support DEMOTE_TO_HELPER. Slower path will be used.\n");
                }
            }
            else if (compiler_args->target_extensions[i] == VKD3D_SHADER_TARGET_EXTENSION_READ_STORAGE_IMAGE_WITHOUT_FORMAT)
            {
                static const dxil_spv_option_typed_uav_read_without_format helper =
                        { { DXIL_SPV_OPTION_TYPED_UAV_READ_WITHOUT_FORMAT }, DXIL_SPV_TRUE };
                if (dxil_spv_converter_add_option(converter, &helper.base) != DXIL_SPV_SUCCESS)
                {
                    ERR("dxil-spirv does not support TYPED_UAV_READ_WITHOUT_FORMAT.\n");
                    return VKD3D_ERROR_NOT_IMPLEMENTED;
                }
            }
            else if (compiler_args->target_extensions[i] == VKD3D_SHADER_TARGET_EXTENSION_SPV_KHR_INTEGER_DOT_PRODUCT)
            {
                static const dxil_spv_option_shader_i8_dot helper =
                        { { DXIL_SPV_OPTION_SHADER_I8_DOT }, DXIL_SPV_TRUE };
                if (dxil_spv_converter_add_option(converter, &helper.base) != DXIL_SPV_SUCCESS)
                {
                    ERR("dxil-spirv does not support SHADER_I8_DOT.\n");
                    return VKD3D_ERROR_NOT_IMPLEMENTED;
                }
            }
            else if (compiler_args->target_extensions[i] == VKD3D_SHADER_TARGET_EXTENSION_SCALAR_BLOCK_LAYOUT)
            {
                dxil_spv_option_scalar_block_layout helper =
                        { { DXIL_SPV_OPTION_SCALAR_BLOCK_LAYOUT }, DXIL_SPV_TRUE };

                for (j = 0; j < compiler_args->target_extension_count; j++)
                {
                    if (compiler_args->target_extensions[j] ==
                            VKD3D_SHADER_TARGET_EXTENSION_ASSUME_PER_COMPONENT_SSBO_ROBUSTNESS)
                    {
                        helper.supports_per_component_robustness = DXIL_SPV_TRUE;
                        break;
                    }
                }

                if (dxil_spv_converter_add_option(converter, &helper.base) != DXIL_SPV_SUCCESS)
                {
                    ERR("dxil-spirv does not support SCALAR_BLOCK_LAYOUT.\n");
                    return VKD3D_ERROR_NOT_IMPLEMENTED;
                }
            }
            else if (compiler_args->target_extensions[i] == VKD3D_SHADER_TARGET_EXTENSION_BARYCENTRIC_KHR)
            {
                static const dxil_spv_option_barycentric_khr helper =
                        { { DXIL_SPV_OPTION_BARYCENTRIC_KHR }, DXIL_SPV_TRUE };

                if (dxil_spv_converter_add_option(converter, &helper.base) != DXIL_SPV_SUCCESS)
                {
                    ERR("dxil-spirv does not support BARYCENTRIC_KHR.\n");
                    return VKD3D_ERROR_NOT_IMPLEMENTED;
                }
            }
            else if (compiler_args->target_extensions[i] == VKD3D_SHADER_TARGET_EXTENSION_COMPUTE_SHADER_DERIVATIVES_NV)
            {
                compute_shader_derivatives.supports_nv = DXIL_SPV_TRUE;
            }
            else if (compiler_args->target_extensions[i] == VKD3D_SHADER_TARGET_EXTENSION_COMPUTE_SHADER_DERIVATIVES_KHR)
            {
                compute_shader_derivatives.supports_khr = DXIL_SPV_TRUE;
            }
            else if (compiler_args->target_extensions[i] == VKD3D_SHADER_TARGET_EXTENSION_RAY_TRACING_PRIMITIVE_CULLING)
            {
                /* Only relevant for ray tracing pipelines. Ray query requires support for PrimitiveCulling feature,
                 * and the SPIR-V capability is implicitly enabled. */
                static const dxil_spv_option_shader_ray_tracing_primitive_culling helper =
                        { { DXIL_SPV_OPTION_SHADER_RAY_TRACING_PRIMITIVE_CULLING }, DXIL_SPV_TRUE };
                if (dxil_spv_converter_add_option(converter, &helper.base) != DXIL_SPV_SUCCESS)
                {
                    ERR("dxil-spirv does not support RAY_TRACING_PRIMITIVE_CULLING.\n");
                    return VKD3D_ERROR_NOT_IMPLEMENTED;
                }
            }
            else if (compiler_args->target_extensions[i] == VKD3D_SHADER_TARGET_EXTENSION_MIN_PRECISION_IS_NATIVE_16BIT)
            {
                if (!(quirks & VKD3D_SHADER_QUIRK_FORCE_MIN16_AS_32BIT))
                {
                    static const dxil_spv_option_min_precision_native_16bit helper =
                            { { DXIL_SPV_OPTION_MIN_PRECISION_NATIVE_16BIT }, DXIL_SPV_TRUE };

                    if (dxil_spv_converter_add_option(converter, &helper.base) != DXIL_SPV_SUCCESS)
                    {
                        ERR("dxil-spirv does not support MIN_PRECISION_NATIVE_16BIT.\n");
                        return VKD3D_ERROR_NOT_IMPLEMENTED;
                    }
                }
            }
            else if (compiler_args->target_extensions[i] == VKD3D_SHADER_TARGET_EXTENSION_MIN_PRECISION_IS_RELAXED)
            {
                static const dxil_spv_option_arithmetic_relaxed_precision helper =
                    { { DXIL_SPV_OPTION_ARITHMETIC_RELAXED_PRECISION }, DXIL_SPV_TRUE };

                if (dxil_spv_converter_add_option(converter, &helper.base) != DXIL_SPV_SUCCESS)
                {
                    ERR("dxil-spirv does not support MIN_PRECISION_IS_RELAXED.\n");
                    return VKD3D_ERROR_NOT_IMPLEMENTED;
                }
            }
            else if (compiler_args->target_extensions[i] == VKD3D_SHADER_TARGET_EXTENSION_SUPPORT_FP16_DENORM_PRESERVE)
                denorm_preserve.supports_float16_denorm_preserve = DXIL_SPV_TRUE;
            else if (compiler_args->target_extensions[i] == VKD3D_SHADER_TARGET_EXTENSION_SUPPORT_FP64_DENORM_PRESERVE)
                denorm_preserve.supports_float64_denorm_preserve = DXIL_SPV_TRUE;
            else if (compiler_args->target_extensions[i] == VKD3D_SHADER_TARGET_EXTENSION_SUPPORT_SUBGROUP_PARTITIONED_NV)
            {
                static const dxil_spv_option_subgroup_partitioned_nv helper =
                        { { DXIL_SPV_OPTION_SUBGROUP_PARTITIONED_NV }, DXIL_SPV_TRUE };
                if (dxil_spv_converter_add_option(converter, &helper.base) != DXIL_SPV_SUCCESS)
                {
                    ERR("dxil-spirv does not support SUBGROUP_PARTITIONED_NV.\n");
                    return VKD3D_ERROR_NOT_IMPLEMENTED;
                }
            }
            else if (compiler_args->target_extensions[i] == VKD3D_SHADER_TARGET_EXTENSION_QUAD_CONTROL_RECONVERGENCE)
            {
                dxil_spv_option_quad_control_reconvergence helper = { { DXIL_SPV_OPTION_QUAD_CONTROL_RECONVERGENCE } };
                helper.supports_maximal_reconvergence = DXIL_SPV_TRUE;
                helper.supports_quad_control = DXIL_SPV_TRUE;

                if (dxil_spv_converter_add_option(converter, &helper.base) != DXIL_SPV_SUCCESS)
                {
                    ERR("dxil-spirv does not support QUAD_CONTROL_RECONVERGENCE.\n");
                    return VKD3D_ERROR_NOT_IMPLEMENTED;
                }
            }
            else if (compiler_args->target_extensions[i] == VKD3D_SHADER_TARGET_EXTENSION_RAW_ACCESS_CHAINS_NV)
            {
                static const dxil_spv_option_raw_access_chains_nv chain = {
                        { DXIL_SPV_OPTION_RAW_ACCESS_CHAINS_NV }, DXIL_SPV_TRUE };

                if (dxil_spv_converter_add_option(converter, &chain.base) != DXIL_SPV_SUCCESS)
                {
                    ERR("dxil-spirv does not support RAW_ACCESS_CHAINS_NV.\n");
                    return VKD3D_ERROR_NOT_IMPLEMENTED;
                }
            }
            else if (compiler_args->target_extensions[i] == VKD3D_SHADER_TARGET_EXTENSION_OPACITY_MICROMAP)
            {
                dxil_spv_option_opacity_micromap helper = { { DXIL_SPV_OPTION_OPACITY_MICROMAP } };
                helper.trace_ray_enabled =
                        (shader_interface_info->flags & VKD3D_SHADER_INTERFACE_RAYTRACING_OPACITY_MICROMAP)
                                ? DXIL_SPV_TRUE : DXIL_SPV_FALSE;
                helper.ray_query_force_omm_execution_mode_in_legacy_sm =
                        (shader_interface_info->flags & VKD3D_SHADER_INTERFACE_RAY_QUERY_OMM_DEVICE_GLOBAL)
                                ? DXIL_SPV_TRUE : DXIL_SPV_FALSE;
                if (dxil_spv_converter_add_option(converter, &helper.base) != DXIL_SPV_SUCCESS)
                {
                    ERR("dxil-spirv does not support OPACITY_MICROMAP.\n");
                    return VKD3D_ERROR_NOT_IMPLEMENTED;
                }
            }
            else if (compiler_args->target_extensions[i] == VKD3D_SHADER_TARGET_EXTENSION_WMMA_FP8)
            {
                float8.wmma_fp8 = DXIL_SPV_TRUE;
            }
            else if (compiler_args->target_extensions[i] == VKD3D_SHADER_TARGET_EXTENSION_NV_COOPMAT2_CONVERSIONS)
            {
                float8.nv_cooperative_matrix2_conversions = DXIL_SPV_TRUE;
            }
            else if (compiler_args->target_extensions[i] == VKD3D_SHADER_TARGET_EXTENSION_EXTENDED_NON_SEMANTIC)
            {
                static const dxil_spv_option_extended_non_semantic non_semantic = {
                        { DXIL_SPV_OPTION_EXTENDED_NON_SEMANTIC }, DXIL_SPV_TRUE };

                if (dxil_spv_converter_add_option(converter, &non_semantic.base) != DXIL_SPV_SUCCESS)
                {
                    ERR("dxil-spirv does not support EXTENDED_NON_SEMANTIC.\n");
                    return VKD3D_ERROR_NOT_IMPLEMENTED;
                }

                for (j = 0; j < shader_interface_info->root_parameter_mapping_count; j++)
                {
                    const struct vkd3d_shader_root_parameter_mapping *mapping =
                            &shader_interface_info->root_parameter_mappings[j];

                    if (mapping->descriptor)
                    {
                        dxil_spv_converter_add_root_descriptor_mapping(
                                converter, mapping->root_parameter, mapping->vk_set, mapping->vk_binding);
                    }
                    else
                    {
                        dxil_spv_converter_add_root_parameter_mapping(
                                converter, mapping->root_parameter, mapping->offset);
                    }
                }

                if (shader_interface_info->root_signature_blob_size)
                {
                    dxil_spv_converter_add_non_semantic_debug_info(converter,
                            "RootSignature",
                            shader_interface_info->root_signature_blob,
                            shader_interface_info->root_signature_blob_size);
                }
            }
            else if (compiler_args->target_extensions[i] == VKD3D_SHADER_TARGET_EXTENSION_MIXED_FLOAT_DOT_PRODUCT)
            {
                mixed_float_dot.fp16_fp16_fp32 = DXIL_SPV_TRUE;
            }
            else if (compiler_args->target_extensions[i] == VKD3D_SHADER_TARGET_EXTENSION_MIXED_FLOAT_DOT_PRODUCT_FP16_ACC)
            {
                mixed_float_dot.fp16_fp16_fp16 = DXIL_SPV_TRUE;
            }
            else if (compiler_args->target_extensions[i] == VKD3D_SHADER_TARGET_EXTENSION_COMPUTE_SHADER_DERIVATIVES_QUAD)
            {
                static const dxil_spv_option_compute_shader_derivatives_quad quad = {
                    { DXIL_SPV_OPTION_COMPUTE_SHADER_DERIVATIVES_QUAD }, DXIL_SPV_TRUE
                };

                if (dxil_spv_converter_add_option(converter, &quad.base) != DXIL_SPV_SUCCESS)
                {
                    ERR("dxil-spirv does not support COMPUTE_SHADER_DERIVATIVES_QUAD.\n");
                    return VKD3D_ERROR_NOT_IMPLEMENTED;
                }
            }
            else if (compiler_args->target_extensions[i] == VKD3D_SHADER_TARGET_EXTENSION_ASSUME_SSBO_32BIT_WRAPPING)
            {
                /* raw_access_chains works the same way as normal SSBO on NVIDIA for now.
                 * Revisit if we need to split the behavior. */
                static const dxil_spv_option_ssbo_addressing_behavior behavior = {
                    { DXIL_SPV_OPTION_SSBO_ADDRESSING_BEHAVIOR }, DXIL_SPV_TRUE, DXIL_SPV_TRUE,
                };

                if (dxil_spv_converter_add_option(converter, &behavior.base) != DXIL_SPV_SUCCESS)
                {
                    ERR("dxil-spirv does not support SSBO_ADDRESSING_BEHAVIOR.\n");
                    return VKD3D_ERROR_NOT_IMPLEMENTED;
                }
            }
            else if (compiler_args->target_extensions[i] == VKD3D_SHADER_TARGET_EXTENSION_FLOAT_CONTROLS_2)
            {
                static const dxil_spv_options_float_controls_2 fc2 = {
                    { DXIL_SPV_OPTION_FLOAT_CONTROLS_2 }, DXIL_SPV_TRUE,
                };

                if (dxil_spv_converter_add_option(converter, &fc2.base) != DXIL_SPV_SUCCESS)
                {
                    ERR("dxil-spirv does not support FLOAT_CONTROLS_2.\n");
                    return VKD3D_ERROR_NOT_IMPLEMENTED;
                }
            }
            else if (compiler_args->target_extensions[i] == VKD3D_SHADER_TARGET_EXTENSION_SHADER_ABORT)
            {
                static const dxil_spv_option_shader_abort shader_abort = {
                    { DXIL_SPV_OPTION_SHADER_ABORT }, DXIL_SPV_TRUE,
                };

                if (dxil_spv_converter_add_option(converter, &shader_abort.base) != DXIL_SPV_SUCCESS)
                {
                    ERR("dxil-spirv does not support SHADER_ABORT.\n");
                    return VKD3D_ERROR_NOT_IMPLEMENTED;
                }
            }
            else if (compiler_args->target_extensions[i] == VKD3D_SHADER_TARGET_EXTENSION_SHADER_IMPLIED_SSBO_ALIGNMENT)
            {
                static const dxil_spv_option_conservative_ssbo_vectorization conservative = {
                    { DXIL_SPV_OPTION_CONSERVATIVE_SSBO_VECTORIZATION }, DXIL_SPV_TRUE,
                };

                if (dxil_spv_converter_add_option(converter, &conservative.base) != DXIL_SPV_SUCCESS)
                {
                    ERR("dxil-spirv does not support CONSERVATIVE_SSBO_VECTORIZATION.\n");
                    return VKD3D_ERROR_NOT_IMPLEMENTED;
                }
            }
            else if (compiler_args->target_extensions[i] == VKD3D_SHADER_TARGET_EXTENSION_COOPMAT_MAINTENANCE_1_CONVERSIONS)
            {
                coopmat_maintenance1.conversions = DXIL_SPV_TRUE;
            }
            else if (compiler_args->target_extensions[i] == VKD3D_SHADER_TARGET_EXTENSION_COOPMAT_MAINTENANCE_1_GET_COORDINATE)
            {
                coopmat_maintenance1.get_coordinate = DXIL_SPV_TRUE;
            }
            else if (compiler_args->target_extensions[i] == VKD3D_SHADER_TARGET_EXTENSION_LINEAR_ALGEBRA)
            {
                linear_algebra_requested = true;
            }
            else if (compiler_args->target_extensions[i] == VKD3D_SHADER_TARGET_EXTENSION_BFLOAT16)
            {
                bfloat16_requested = true;
            }
            else if (compiler_args->target_extensions[i] == VKD3D_SHADER_TARGET_EXTENSION_SAMPLE_COUNT_CENTER_PATTERN_BIT)
            {
                static const dxil_spv_option_sample_count_center_pattern_bit center_pattern = {
                    { DXIL_SPV_OPTION_SAMPLE_COUNT_CENTER_PATTERN_BIT }, DXIL_SPV_TRUE,
                };

                if (dxil_spv_converter_add_option(converter, &center_pattern.base) != DXIL_SPV_SUCCESS)
                {
                    ERR("dxil-spirv does not support SAMPLE_COUNT_CENTER_PATTERN_BIT.\n");
                    return VKD3D_ERROR_NOT_IMPLEMENTED;
                }
            }
        }

        if (compiler_args->driver_version)
        {
            const dxil_spv_option_driver_version version = {
                    { DXIL_SPV_OPTION_DRIVER_VERSION },
                    compiler_args->driver_id, compiler_args->driver_version };

            if (dxil_spv_converter_add_option(converter, &version.base) != DXIL_SPV_SUCCESS)
            {
                ERR("dxil-spirv does not support DRIVER_VERSION.\n");
                return VKD3D_ERROR_NOT_IMPLEMENTED;
            }
        }

        if (compiler_args->nv_shader_extn_uav_slot != UINT32_MAX)
        {
            const dxil_spv_option_nvapi helper =
                    { { DXIL_SPV_OPTION_NVAPI },
                    DXIL_SPV_TRUE, compiler_args->nv_shader_extn_uav_slot, compiler_args->nv_shader_extn_uav_space };
            if (dxil_spv_converter_add_option(converter, &helper.base) != DXIL_SPV_SUCCESS)
            {
                ERR("dxil-spirv does not support NVAPI.\n");
                return VKD3D_ERROR_NOT_IMPLEMENTED;
            }
        }

        if (compiler_args->dual_source_blending)
        {
            static const dxil_spv_option_dual_source_blending helper =
                    { { DXIL_SPV_OPTION_DUAL_SOURCE_BLENDING }, DXIL_SPV_TRUE };
            if (dxil_spv_converter_add_option(converter, &helper.base) != DXIL_SPV_SUCCESS)
            {
                ERR("dxil-spirv does not support DUAL_SOURCE_BLENDING.\n");
                return VKD3D_ERROR_NOT_IMPLEMENTED;
            }
        }

        if (compiler_args->output_swizzle_count != 0)
        {
            const dxil_spv_option_output_swizzle helper =
                    { { DXIL_SPV_OPTION_OUTPUT_SWIZZLE }, compiler_args->output_swizzles, compiler_args->output_swizzle_count };
            if (dxil_spv_converter_add_option(converter, &helper.base) != DXIL_SPV_SUCCESS)
            {
                ERR("dxil-spirv does not support OUTPUT_SWIZZLE.\n");
                return VKD3D_ERROR_NOT_IMPLEMENTED;
            }
        }

        for (i = 0; i < compiler_args->parameter_count; i++)
        {
            const struct vkd3d_shader_parameter *argument = &compiler_args->parameters[i];
            if (argument->name == VKD3D_SHADER_PARAMETER_NAME_RASTERIZER_SAMPLE_COUNT)
            {
                bool spec_constant = argument->type == VKD3D_SHADER_PARAMETER_TYPE_SPECIALIZATION_CONSTANT;
                const dxil_spv_option_rasterizer_sample_count helper =
                        { { DXIL_SPV_OPTION_RASTERIZER_SAMPLE_COUNT },
                            spec_constant ? argument->specialization_constant.id : argument->immediate_constant.u32,
                            spec_constant ? DXIL_SPV_TRUE : DXIL_SPV_FALSE };
                if (dxil_spv_converter_add_option(converter, &helper.base) != DXIL_SPV_SUCCESS)
                {
                    ERR("dxil-spirv does not support RASTERIZER_SAMPLE_COUNT.\n");
                    return VKD3D_ERROR_NOT_IMPLEMENTED;
                }
            }
        }

        dxil_spv_converter_set_can_feed_rasterizer(converter,
            compiler_args->last_pre_rasterization ? DXIL_SPV_TRUE : DXIL_SPV_FALSE);

        if (compiler_args->mirror_position_output_location)
        {
            static const dxil_spv_option_mirror_position_output_location mirror = {
                { DXIL_SPV_OPTION_MIRROR_POSITION_OUTPUT_LOCATION }, DXIL_SPV_TRUE,
            };

            if (dxil_spv_converter_add_option(converter, &mirror.base) != DXIL_SPV_SUCCESS)
            {
                ERR("dxil-spirv does not support MIRROR_POSITION_OUTPUT_LOCATION.\n");
                return VKD3D_ERROR_NOT_IMPLEMENTED;
            }
        }

        if (compiler_args->multiview.enable)
        {
            struct dxil_spv_option_view_instancing helper = {{ DXIL_SPV_OPTION_VIEW_INSTANCING }};
            helper.enabled = DXIL_SPV_TRUE;
            /* Kinda obsolete now. */
            helper.last_pre_rasterization_stage = compiler_args->last_pre_rasterization ?
                    DXIL_SPV_TRUE : DXIL_SPV_FALSE;
            /* TODO: If we have forced view instancing, we need to set this to UINT32_MAX. */
            /* TODO: If we dynamically cannot do view instancing, we need to set meta descriptors. */
            helper.view_index_to_view_instance_spec_id = UINT32_MAX;
            helper.view_instance_to_viewport_spec_id = UINT32_MAX;

            for (i = 0; i < compiler_args->parameter_count; i++)
            {
                const struct vkd3d_shader_parameter *argument = &compiler_args->parameters[i];
                if (argument->type != VKD3D_SHADER_PARAMETER_TYPE_SPECIALIZATION_CONSTANT)
                    continue;

                if (argument->name == VKD3D_SHADER_PARAMETER_NAME_VIEW_INDEX_TO_VIEW_ID)
                    helper.view_index_to_view_instance_spec_id = argument->specialization_constant.id;
                else if (argument->name == VKD3D_SHADER_PARAMETER_NAME_VIEW_ID_TO_VIEWPORT)
                    helper.view_instance_to_viewport_spec_id = argument->specialization_constant.id;
            }

            if (dxil_spv_converter_add_option(converter, &helper.base) != DXIL_SPV_SUCCESS)
            {
                WARN("dxil-spirv does not support VIEW_INSTANCING.\n");
                return VKD3D_ERROR_NOT_IMPLEMENTED;
            }

            if (compiler_args->multiview.dynamic_data)
            {
                struct dxil_spv_option_view_instancing_dynamic_data dynamic =
                        {{ DXIL_SPV_OPTION_VIEW_INSTANCING_DYNAMIC_DATA }, BC250_PGP_VIEW_REVISION};
                if (dxil_spv_converter_add_option(converter, &dynamic.base) != DXIL_SPV_SUCCESS)
                    return VKD3D_ERROR_NOT_IMPLEMENTED;
            }
            else if (compiler_args->multiview.draw_loop)
            {
                struct dxil_spv_option_view_instancing_draw_loop loop = {{ DXIL_SPV_OPTION_VIEW_INSTANCING_DRAW_LOOP }};
                loop.base_spec_id = VKD3D_SHADER_VIEW_DRAW_LOOP_BASE_SPEC_CONSTANT;
                if (dxil_spv_converter_add_option(converter, &loop.base) != DXIL_SPV_SUCCESS)
                    return VKD3D_ERROR_NOT_IMPLEMENTED;
            }

            /* Set a dummy meta descriptor so that dxil-spirv doesn't assert. */
            dxil_spv_converter_set_meta_descriptor(converter, DXIL_SPV_META_DESCRIPTOR_DYNAMIC_VIEW_INSTANCING_OFFSETS,
                    DXIL_SPV_META_DESCRIPTOR_KIND_UBO_CONTAINING_CONSTANT,
                    compiler_args->multiview.dynamic_data ? BC250_PGP_VIEW_DESCRIPTOR_SET : 0,
                    compiler_args->multiview.dynamic_data ? BC250_PGP_VIEW_DESCRIPTOR_BINDING : 0);
        }
    }

    {
        struct dxil_spv_option_gs_patch_ring patch_ring = { { DXIL_SPV_OPTION_GS_PATCH_RING } };
        patch_ring.va_lo_spec_id = VKD3D_SHADER_GS_PATCH_RING_VA_LO_SPEC_CONSTANT;
        patch_ring.va_hi_spec_id = VKD3D_SHADER_GS_PATCH_RING_VA_HI_SPEC_CONSTANT;
        patch_ring.stride_dwords_spec_id = VKD3D_SHADER_GS_PATCH_RING_STRIDE_SPEC_CONSTANT;
        if (dxil_spv_converter_add_option(converter, &patch_ring.base) != DXIL_SPV_SUCCESS)
            WARN("dxil-spirv does not support GS_PATCH_RING.\n");
    }

    /* For legacy reasons, COMPUTE_SHADER_DERIVATIVES_NV is default true in dxil-spirv,
     * so we have to override it to false as needed. */
    if (dxil_spv_converter_add_option(converter, &compute_shader_derivatives.base) != DXIL_SPV_SUCCESS)
    {
        ERR("dxil-spirv does not support COMPUTE_SHADER_DERIVATIVES.\n");
        return VKD3D_ERROR_NOT_IMPLEMENTED;
    }

    if (dxil_spv_converter_add_option(converter, &denorm_preserve.base) != DXIL_SPV_SUCCESS)
    {
        ERR("dxil-spirv does not support DENORM_PRESERVE_SUPPORT.\n");
        return VKD3D_ERROR_NOT_IMPLEMENTED;
    }

    if (dxil_spv_converter_add_option(converter, &float8.base) != DXIL_SPV_SUCCESS)
    {
        ERR("dxil-spirv does not support FLOAT8_SUPPORT.\n");
        return VKD3D_ERROR_NOT_IMPLEMENTED;
    }

    if ((mixed_float_dot.fp16_fp16_fp32 || mixed_float_dot.fp16_fp16_fp16) &&
            dxil_spv_converter_add_option(converter, &mixed_float_dot.base) != DXIL_SPV_SUCCESS)
    {
        ERR("dxil-spirv does not support MIXED_FLOAT_DOT_PRODUCT.\n");
        return VKD3D_ERROR_NOT_IMPLEMENTED;
    }

    if (vkd3d_coopmat_maintenance1_option_is_requested(coopmat_maintenance1.reductions,
            coopmat_maintenance1.conversions, coopmat_maintenance1.per_element_operations,
            coopmat_maintenance1.get_coordinate) &&
            dxil_spv_converter_add_option(converter, &coopmat_maintenance1.base) != DXIL_SPV_SUCCESS)
    {
        ERR("dxil-spirv does not support COOPERATIVE_MATRIX_MAINTENANCE_1_SUPPORT.\n");
        return VKD3D_ERROR_NOT_IMPLEMENTED;
    }

    if (vkd3d_linear_algebra_option_is_requested(linear_algebra_requested))
    {
        const dxil_spv_option_linear_algebra_support linear_algebra =
                { { DXIL_SPV_OPTION_LINEAR_ALGEBRA_SUPPORT }, DXIL_SPV_TRUE };

        if (dxil_spv_converter_add_option(converter, &linear_algebra.base) != DXIL_SPV_SUCCESS)
        {
            ERR("dxil-spirv does not support LINEAR_ALGEBRA_SUPPORT.\n");
            return VKD3D_ERROR_NOT_IMPLEMENTED;
        }
    }

    if (vkd3d_bfloat16_option_is_requested(linear_algebra_requested, bfloat16_requested))
    {
        const dxil_spv_option_bfloat16_support bfloat16 =
                { { DXIL_SPV_OPTION_BFLOAT16_SUPPORT }, DXIL_SPV_TRUE };

        if (dxil_spv_converter_add_option(converter, &bfloat16.base) != DXIL_SPV_SUCCESS)
        {
            ERR("dxil-spirv does not support BFLOAT16_SUPPORT.\n");
            return VKD3D_ERROR_NOT_IMPLEMENTED;
        }
    }

    if ((max_tess_factor = vkd3d_shader_quirk_to_tess_factor_limit(quirks)))
    {
        const dxil_spv_option_max_tess_factor helper =
                { { DXIL_SPV_OPTION_MAX_TESS_FACTOR }, max_tess_factor };
        if (dxil_spv_converter_add_option(converter, &helper.base) != DXIL_SPV_SUCCESS)
        {
            ERR("dxil-spirv does not support MAX_TESS_FACTOR.\n");
            return VKD3D_ERROR_NOT_IMPLEMENTED;
        }
    }

    {
        dxil_spv_option_debug_break_behavior debug_break =
                { { DXIL_SPV_OPTION_DEBUG_BREAK_BEHAVIOR }, DXIL_SPV_DEBUG_BREAK_BEHAVIOR_DEFAULT };

        if (compiler_args)
        {
            switch (compiler_args->debug_break_behavior)
            {
                case VKD3D_SHADER_DEBUG_BREAK_BEHAVIOR_ALWAYS_BREAK:
                    debug_break.behavior = DXIL_SPV_DEBUG_BREAK_BEHAVIOR_ALWAYS_BREAK;
                    break;
                case VKD3D_SHADER_DEBUG_BREAK_BEHAVIOR_FORCE_NOP:
                    debug_break.behavior = DXIL_SPV_DEBUG_BREAK_BEHAVIOR_FORCE_NOP;
                    break;
                case VKD3D_SHADER_DEBUG_BREAK_BEHAVIOR_DEFAULT:
                default:
                    debug_break.behavior = DXIL_SPV_DEBUG_BREAK_BEHAVIOR_DEFAULT;
                    break;
            }
        }

        if (dxil_spv_converter_add_option(converter, &debug_break.base) != DXIL_SPV_SUCCESS)
        {
            ERR("dxil-spirv does not support DEBUG_BREAK_BEHAVIOR.\n");
            return VKD3D_ERROR_NOT_IMPLEMENTED;
        }
    }

    if (shader_interface_info->flags & VKD3D_SHADER_INTERFACE_HEAP_LOWERING)
    {
        /* We use special sauce for meta descriptors in heap. */
        if (shader_interface_info->flags & VKD3D_SHADER_INTERFACE_INLINE_REDZONE_CBV)
        {
            /* Redirect these through PUSH_DATA CBV. */
            dxil_spv_converter_set_meta_descriptor(converter,
                DXIL_SPV_META_DESCRIPTOR_RESOURCE_DESCRIPTOR_HEAP_SIZE,
                DXIL_SPV_META_DESCRIPTOR_KIND_UBO_CONTAINING_CONSTANT,
                VKD3D_SHADER_GLOBAL_HEAP_VIRTUAL_DESCRIPTOR_SET,
                VKD3D_SHADER_GLOBAL_HEAP_SIZE_BINDING);

            dxil_spv_converter_set_meta_descriptor(converter,
                DXIL_SPV_META_DESCRIPTOR_RAW_DESCRIPTOR_HEAP_VIEW,
                DXIL_SPV_META_DESCRIPTOR_KIND_UBO_CONTAINING_BDA,
                VKD3D_SHADER_GLOBAL_HEAP_VIRTUAL_DESCRIPTOR_SET,
                VKD3D_SHADER_RAW_VIEW_GLOBAL_HEAP_BINDING);
        }
        else
        {
            dxil_spv_converter_set_meta_descriptor(converter,
                DXIL_SPV_META_DESCRIPTOR_RAW_DESCRIPTOR_HEAP_VIEW,
                DXIL_SPV_META_DESCRIPTOR_KIND_READONLY_SSBO,
                VKD3D_SHADER_GLOBAL_HEAP_VIRTUAL_DESCRIPTOR_SET,
                VKD3D_SHADER_RAW_VIEW_GLOBAL_HEAP_BINDING);
        }
    }

    else if (shader_interface_info->ssbo_exact_size_metadata_offset)
    {
        /* The embedded descriptor-buffer path already binds the raw heap as
         * its VA auxiliary SSBO, even when no RTAS range appears in the shader. */
        dxil_spv_converter_set_meta_descriptor(converter,
                DXIL_SPV_META_DESCRIPTOR_RAW_DESCRIPTOR_HEAP_VIEW,
                DXIL_SPV_META_DESCRIPTOR_KIND_READONLY_SSBO,
                shader_interface_info->exact_size_metadata_binding.set,
                shader_interface_info->exact_size_metadata_binding.binding);
    }

    return VKD3D_OK;
}

int vkd3d_shader_compile_dxil(const struct vkd3d_shader_code *dxbc,
        struct vkd3d_shader_code *spirv,
        struct vkd3d_shader_code_debug *spirv_debug,
        const struct vkd3d_shader_interface_info *shader_interface_info,
        const struct vkd3d_shader_compile_arguments *compiler_args, bool is_dxil)
{
    uint32_t wave_size_min, wave_size_max, wave_size_preferred;
    struct vkd3d_dxil_remap_userdata remap_userdata;
    unsigned int raw_va_binding_count = 0;
    unsigned int num_root_descriptors = 0;
    unsigned int root_constant_words = 0;
    unsigned int heuristic_min_wave_size;
    unsigned int heuristic_max_wave_size;
    dxil_spv_converter converter = NULL;
    unsigned int cs_workgroup_size[3];
    dxil_spv_parsed_blob blob = NULL;
    dxil_spv_compiled_spirv compiled;
    vkd3d_shader_quirks_t quirks;
    dxil_spv_shader_stage stage;
    unsigned int i, max_size;
    vkd3d_shader_hash_t hash;
    const char *quirk_entry;
    int ret = VKD3D_OK;
    void *code;

    dxil_spv_set_thread_log_callback(vkd3d_dxil_log_callback, NULL);

    hash = spirv->meta.hash == 0 ? vkd3d_shader_hash(dxbc) : spirv->meta.hash;
    memset(&spirv->meta, 0, sizeof(spirv->meta));
    spirv->meta.hash = hash;

    /* Cannot replace mesh shaders until we have reflected the IO layout. */
    if (shader_interface_info->stage != VK_SHADER_STAGE_MESH_BIT_EXT &&
            vkd3d_shader_replace(hash, &spirv->code, &spirv->size))
    {
        spirv->meta.flags |= VKD3D_SHADER_META_FLAG_REPLACED;
        return ret;
    }

    dxil_spv_begin_thread_allocator_context();

    vkd3d_shader_dump_shader(hash, dxbc, is_dxil ? "dxil" : "dxbc");

    if (dxil_spv_parse_dxil_blob(dxbc->code, dxbc->size, &blob) != DXIL_SPV_SUCCESS)
    {
#ifdef AMDGPU_WDDM_LAB_FLAVOUR
        WARN("Shader parse-blob failed: format %s, stage %#x, bytecode bytes %zu, bytecode fnv1a64 %016"PRIx64".\n",
                is_dxil ? "DXIL" : "DXBC", shader_interface_info->stage, dxbc->size,
                vkd3d_shader_diagnostic_fnv1a64(dxbc->code, dxbc->size));
#endif
        ret = VKD3D_ERROR_INVALID_SHADER;
        goto end;
    }

    if (dxil_spv_parsed_blob_get_entry_point_demangled_name(blob, 0, &quirk_entry) != DXIL_SPV_SUCCESS)
    {
        unsigned int entry_count;

        /* dxilconv can omit the hull control-point function while keeping its patch-constant
         * function. The converter supports that representation, but entry enumeration omits
         * null functions. A name is optional for quirks; keep every other validation below. */
        if (shader_interface_info->stage != VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT ||
                dxil_spv_parsed_blob_get_shader_stage(blob) != DXIL_SPV_STAGE_HULL ||
                dxil_spv_parsed_blob_get_num_entry_points(blob, &entry_count) != DXIL_SPV_SUCCESS || entry_count)
        {
#ifdef AMDGPU_WDDM_LAB_FLAVOUR
            WARN("Shader entry-point failed: format %s, stage %#x, bytecode bytes %zu, bytecode fnv1a64 %016"PRIx64".\n",
                    is_dxil ? "DXIL" : "DXBC", shader_interface_info->stage, dxbc->size,
                    vkd3d_shader_diagnostic_fnv1a64(dxbc->code, dxbc->size));
#endif
            ret = VKD3D_ERROR_INVALID_SHADER;
            goto end;
        }
        quirk_entry = NULL;
    }

    quirks = vkd3d_shader_compile_arguments_select_quirks(compiler_args, hash, quirk_entry);
    /* amdgpu-wddm fork: keyed by the DXIL part, which the D3D12 shell's rebuilt container keeps unchanged. */
    quirks |= vkd3d_shader_select_builtin_quirks(dxbc, hash);
    if (quirks & VKD3D_SHADER_QUIRK_FORCE_COMPUTE_BARRIER)
        spirv->meta.flags |= VKD3D_SHADER_META_FLAG_FORCE_COMPUTE_BARRIER_AFTER_DISPATCH;
    if (quirks & VKD3D_SHADER_QUIRK_FORCE_PRE_COMPUTE_BARRIER)
        spirv->meta.flags |= VKD3D_SHADER_META_FLAG_FORCE_COMPUTE_BARRIER_BEFORE_DISPATCH;
    if (quirks & VKD3D_SHADER_QUIRK_FORCE_PRE_RASTERIZATION_BARRIER)
        spirv->meta.flags |= VKD3D_SHADER_META_FLAG_FORCE_PRE_RASTERIZATION_BEFORE_DISPATCH;
    if (quirks & VKD3D_SHADER_QUIRK_FORCE_GRAPHICS_BARRIER)
        spirv->meta.flags |= VKD3D_SHADER_META_FLAG_FORCE_GRAPHICS_BEFORE_DISPATCH;
    if (quirks & VKD3D_SHADER_QUIRK_DISABLE_OPTIMIZATIONS)
        spirv->meta.flags |= VKD3D_SHADER_META_FLAG_DISABLE_OPTIMIZATIONS;
    if (quirks & VKD3D_SHADER_QUIRK_FORCE_GRAPHICS_BARRIER_BEFORE_RENDER_PASS)
        spirv->meta.flags |= VKD3D_SHADER_META_FLAG_FORCE_GRAPHICS_BARRIER_BEFORE_RENDER_PASS;
    if (quirks & VKD3D_SHADER_QUIRK_FORCE_GRAPHICS_BARRIER_BEFORE_DRAW)
        spirv->meta.flags |= VKD3D_SHADER_META_FLAG_FORCE_GRAPHICS_BARRIER_BEFORE_DRAW;
    if (quirks & VKD3D_SHADER_QUIRK_FORCE_FEEDBACK_LOOP)
        spirv->meta.flags |= VKD3D_SHADER_META_FLAG_FEEDBACK_LOOP;

    /* This quirk should only apply to exports. */
    quirks &= ~VKD3D_SHADER_QUIRK_FORCE_NONUNIFORM_RT;

    stage = dxil_spv_parsed_blob_get_shader_stage(blob);
    if (!dxil_match_shader_stage(stage, shader_interface_info->stage))
    {
        ret = VKD3D_ERROR_INVALID_ARGUMENT;
        goto end;
    }

    if (dxil_spv_create_converter(blob, &converter) != DXIL_SPV_SUCCESS)
    {
        ret = VKD3D_ERROR_INVALID_ARGUMENT;
        goto end;
    }

    /* Figure out how many words we need for push constants. */
    for (i = 0; i < shader_interface_info->push_constant_buffer_count; i++)
    {
        max_size = shader_interface_info->push_constant_buffers[i].offset +
                                shader_interface_info->push_constant_buffers[i].size;
        max_size = (max_size + 3) / 4;
        if (max_size > root_constant_words)
            root_constant_words = max_size;
    }

    max_size = shader_interface_info->descriptor_tables.offset / sizeof(uint32_t) +
               shader_interface_info->descriptor_tables.count;
    if (max_size > root_constant_words)
        root_constant_words = max_size;

    for (i = 0; i < shader_interface_info->binding_count; i++)
    {
        if (shader_interface_info->bindings[i].flags & VKD3D_SHADER_BINDING_FLAG_RAW_VA)
            raw_va_binding_count++;

        if (vkd3d_shader_binding_is_root_descriptor(&shader_interface_info->bindings[i]))
            num_root_descriptors++;
    }

    /* Root constants come after root descriptors. Offset the counts. */
    if (root_constant_words < num_root_descriptors * 2)
        root_constant_words = num_root_descriptors * 2;
    root_constant_words -= num_root_descriptors * 2;

    if ((ret = vkd3d_dxil_converter_set_options(converter, shader_interface_info, compiler_args, quirks,
            spirv->meta.hash, NULL, raw_va_binding_count || num_root_descriptors)))
        goto end;

    remap_userdata.shader_interface_info = shader_interface_info;
    remap_userdata.shader_interface_local_info = NULL;
    remap_userdata.num_root_descriptors = num_root_descriptors;
    remap_userdata.quirks = quirks;
    remap_userdata.skip_heap_lowering = false;

    dxil_spv_converter_set_root_constant_word_count(converter, root_constant_words);
    dxil_spv_converter_set_root_descriptor_count(converter, num_root_descriptors);
    dxil_spv_converter_set_srv_remapper(converter, dxil_srv_remap, &remap_userdata);
    dxil_spv_converter_set_sampler_remapper(converter, dxil_sampler_remap, &remap_userdata);
    dxil_spv_converter_set_uav_remapper(converter, dxil_uav_remap, &remap_userdata);
    dxil_spv_converter_set_cbv_remapper(converter, dxil_cbv_remap, &remap_userdata);

    dxil_spv_converter_set_vertex_input_remapper(converter, dxil_input_remap, (void *)shader_interface_info);

    if (shader_interface_info->xfb_info)
        dxil_spv_converter_set_stream_output_remapper(converter, dxil_output_remap, (void *)shader_interface_info->xfb_info);

    if (shader_interface_info->stage_input_map)
        dxil_spv_converter_set_stage_input_remapper(converter, dxil_shader_stage_input_remap, (void *)shader_interface_info->stage_input_map);

    if (shader_interface_info->stage_output_map)
        dxil_spv_converter_set_stage_output_remapper(converter, dxil_shader_stage_output_capture, (void *)shader_interface_info->stage_output_map);

    if (stage == DXIL_SPV_STAGE_DOMAIN)
        dxil_spv_converter_set_patch_location_offset(converter, shader_interface_info->patch_location_offset);

    if (dxil_spv_converter_run(converter) != DXIL_SPV_SUCCESS)
    {
        WARN("dxil-spirv: the conversion of the shader failed.\n");
        ret = VKD3D_ERROR_INVALID_ARGUMENT;
        goto end;
    }

    {
        unsigned int group_shared_limit_bytes = 0;

        if (dxil_spv_converter_get_group_shared_limit_bytes(converter, &group_shared_limit_bytes) == DXIL_SPV_SUCCESS &&
                group_shared_limit_bytes)
        {
            if (compiler_args && compiler_args->max_group_shared_memory_bytes &&
                    group_shared_limit_bytes > compiler_args->max_group_shared_memory_bytes)
            {
                WARN("Shader %016"PRIx64" requested GroupSharedLimit %u bytes, exceeding limit %u bytes.\n",
                        hash, group_shared_limit_bytes, compiler_args->max_group_shared_memory_bytes);
                ret = VKD3D_ERROR_INVALID_ARGUMENT;
                goto end;
            }

            if (stage == DXIL_SPV_STAGE_COMPUTE || stage == DXIL_SPV_STAGE_AMPLIFICATION || stage == DXIL_SPV_STAGE_MESH)
            {
                spirv->meta.group_shared_limit_bytes = group_shared_limit_bytes;
                spirv->meta.flags |= VKD3D_SHADER_META_FLAG_HAS_GROUP_SHARED_LIMIT;
            }
        }
    }

    {
        /* For now, we cannot support view instancing with fallback paths, but that's not a dxil-spirv issue,
         * but rather a vkd3d-proton issue. */
        dxil_spv_bool compatible = DXIL_SPV_FALSE;
        if (compiler_args && compiler_args->multiview.enable && !compiler_args->multiview.draw_loop &&
            (dxil_spv_converter_is_multiview_compatible(converter, &compatible) != DXIL_SPV_SUCCESS ||
            compatible == DXIL_SPV_FALSE))
        {
            ret = VKD3D_ERROR_NOT_IMPLEMENTED;
            goto end;
        }
    }

    if (dxil_spv_converter_get_compiled_spirv(converter, &compiled) != DXIL_SPV_SUCCESS)
    {
        ret = VKD3D_ERROR_INVALID_ARGUMENT;
        goto end;
    }

    /* Late replacement for mesh shaders. */
    if (shader_interface_info->stage == VK_SHADER_STAGE_MESH_BIT_EXT &&
            vkd3d_shader_replace(hash, &spirv->code, &spirv->size))
    {
        spirv->meta.flags |= VKD3D_SHADER_META_FLAG_REPLACED;
    }
    else
    {
        if (!(code = vkd3d_malloc(compiled.size)))
        {
            ret = VKD3D_ERROR_OUT_OF_MEMORY;
            goto end;
        }

        memcpy(code, compiled.data, compiled.size);
        spirv->code = code;
        spirv->size = compiled.size;
    }

    if (spirv_debug)
    {
        dxil_spv_converter_get_compiled_entry_point(converter, &spirv_debug->debug_entry_point_name);
        /* A null hull control-point function also has no DXIL debug name. The converter
         * emits the single-stage SPIR-V entry as "main"; use it only for this diagnostic. */
        if (!quirk_entry && (!spirv_debug->debug_entry_point_name || !spirv_debug->debug_entry_point_name[0]))
            spirv_debug->debug_entry_point_name = "main";
        spirv_debug->debug_entry_point_name = vkd3d_strdup(spirv_debug->debug_entry_point_name);
    }

    dxil_spv_converter_get_compute_workgroup_dimensions(converter,
            &cs_workgroup_size[0], &cs_workgroup_size[1], &cs_workgroup_size[2]);
    for (i = 0; i < 3; i++)
        spirv->meta.cs_workgroup_size[i] = (uint16_t)cs_workgroup_size[i];
    if (stage == DXIL_SPV_STAGE_HULL)
    {
        unsigned int offset;
        dxil_spv_converter_get_patch_vertex_count(converter, &spirv->meta.patch_vertex_count);
        dxil_spv_converter_get_patch_location_offset(converter, &offset);
        spirv->meta.patch_location_offset = offset;
    }

    dxil_spv_converter_get_compute_wave_size_range(converter,
            &wave_size_min, &wave_size_max, &wave_size_preferred);

    /* Ensure that the maximum wave size is always valid */
    if (!wave_size_max)
        wave_size_max = wave_size_min;

    if ((stage == DXIL_SPV_STAGE_COMPUTE || stage == DXIL_SPV_STAGE_MESH || stage == DXIL_SPV_STAGE_AMPLIFICATION) &&
        wave_size_max == 32 &&
        (quirks & VKD3D_SHADER_QUIRK_CLAMP_WAVE_SIZE_TO_THREAD_GROUP32) &&
        spirv->meta.cs_workgroup_size[0] *
        spirv->meta.cs_workgroup_size[1] *
        spirv->meta.cs_workgroup_size[2] == 32)
    {
        spirv->meta.flags |= VKD3D_SHADER_META_FLAG_ALLOW_WAVE32;
    }

    if (compiler_args->promote_wave_size_heuristics)
    {
        dxil_spv_converter_get_compute_heuristic_min_wave_size(converter, &heuristic_min_wave_size);
        dxil_spv_converter_get_compute_heuristic_max_wave_size(converter, &heuristic_max_wave_size);

        if (quirks & VKD3D_SHADER_QUIRK_FORCE_MAX_WAVE32)
            heuristic_max_wave_size = 32;
        if (quirks & VKD3D_SHADER_QUIRK_FORCE_MIN_WAVE32)
            heuristic_min_wave_size = 32;

        if (!wave_size_min)
        {
            /* We don't expect min and max heuristics to have conflicting ideas. */
            if (heuristic_max_wave_size &&
                    compiler_args->max_subgroup_size > heuristic_max_wave_size &&
                    compiler_args->min_subgroup_size <= heuristic_max_wave_size)
            {
                wave_size_preferred = heuristic_max_wave_size;
            }
            else if (heuristic_min_wave_size &&
                    compiler_args->max_subgroup_size >= heuristic_min_wave_size &&
                    compiler_args->min_subgroup_size < heuristic_min_wave_size)
            {
                wave_size_preferred = heuristic_min_wave_size;
            }
        }
    }

    if (quirks & VKD3D_SHADER_QUIRK_DEBUG_FORCE_MIN_WAVE64)
    {
        /* Force it when we use the debug quirk. */
        wave_size_min = 64;
        wave_size_max = 64;
        wave_size_preferred = 64;
    }

    spirv->meta.cs_wave_size_min = wave_size_min;
    spirv->meta.cs_wave_size_max = wave_size_max;
    spirv->meta.cs_wave_size_preferred = wave_size_preferred;

    vkd3d_shader_extract_feature_meta(spirv);
    if (stage == DXIL_SPV_STAGE_GEOMETRY)
    {
        unsigned int gs_patch_cp = 0;
        if (dxil_spv_converter_get_gs_input_patch_control_points(converter, &gs_patch_cp) == DXIL_SPV_SUCCESS &&
                gs_patch_cp >= 1 && gs_patch_cp <= 32)
        {
            spirv->meta.flags |= VKD3D_SHADER_META_FLAG_GS_INPUT_PATCH;
            spirv->meta.patch_vertex_count = gs_patch_cp;
            spirv->meta.gs_input_topology = (uint8_t)VK_PRIMITIVE_TOPOLOGY_PATCH_LIST;
        }
    }
    vkd3d_shader_dump_spirv_shader(hash, spirv);

end:
    dxil_spv_converter_free(converter);
    dxil_spv_parsed_blob_free(blob);
    dxil_spv_end_thread_allocator_context();
    return ret;
}

struct vkd3d_dxil_parsed_ext_blob
{
    const void *code;
    size_t size;
    vkd3d_shader_hash_t hash;
    dxil_spv_parsed_blob parsed;
    bool owned;
};

static inline vkd3d_shader_hash_t vkd3d_dxil_hash_mix_u64(vkd3d_shader_hash_t h, uint64_t v)
{
    h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
    return h;
}

static inline vkd3d_shader_hash_t vkd3d_dxil_hash_mix_str(vkd3d_shader_hash_t h, const char *s)
{
    uint64_t acc = 0xcbf29ce484222325ull;
    if (s)
    {
        while (*s)
        {
            acc ^= (uint8_t)*s++;
            acc *= 0x100000001b3ull;
        }
    }
    return vkd3d_dxil_hash_mix_u64(h, acc);
}

int vkd3d_shader_compile_dxil_export_ex(const struct vkd3d_shader_code *dxil,
        const char *export, const char *demangled_export,
        const struct vkd3d_shader_external_function *external_functions,
        size_t external_function_count,
        struct vkd3d_shader_code *spirv, struct vkd3d_shader_code_debug *spirv_debug,
        const struct vkd3d_shader_interface_info *shader_interface_info,
        const struct vkd3d_shader_interface_local_info *shader_interface_local_info,
        const struct vkd3d_shader_compile_arguments *compiler_args)
{
    const struct vkd3d_shader_push_constant_buffer *record_constant_buffer;
    const struct vkd3d_shader_resource_binding *resource_binding;
    const struct vkd3d_shader_root_parameter *root_parameter;
    struct vkd3d_dxil_parsed_ext_blob *ext_blobs = NULL;
    struct vkd3d_dxil_remap_userdata remap_userdata;
    unsigned int num_root_descriptors = 0;
    unsigned int root_constant_words = 0;
    dxil_spv_converter converter = NULL;
    dxil_spv_parsed_blob blob = NULL;
    dxil_spv_compiled_spirv compiled;
    size_t ext_blobs_count = 0;
    size_t ext_blobs_size = 0;
    bool root_desc_heap_lowering;
    vkd3d_shader_quirks_t quirks;
    unsigned int i, j, max_size;
    bool table_heap_lowering;
    vkd3d_shader_hash_t hash;
    int ret = VKD3D_OK;
    void *code;

    dxil_spv_set_thread_log_callback(vkd3d_dxil_log_callback, NULL);

    memset(&spirv->meta, 0, sizeof(spirv->meta));
    hash = vkd3d_shader_hash(dxil);
    spirv->meta.hash = hash;

    /* For user provided (not mangled) export names, just inherit that name. */
    if (!demangled_export)
        demangled_export = export;

    if (demangled_export && vkd3d_shader_replace_export(hash, &spirv->code, &spirv->size, demangled_export))
    {
        spirv->meta.flags |= VKD3D_SHADER_META_FLAG_REPLACED;
        return ret;
    }

    quirks = vkd3d_shader_compile_arguments_select_quirks(compiler_args, hash, demangled_export);
    if (quirks & VKD3D_SHADER_QUIRK_FORCE_COMPUTE_BARRIER)
        spirv->meta.flags |= VKD3D_SHADER_META_FLAG_FORCE_COMPUTE_BARRIER_AFTER_DISPATCH;
    if (quirks & VKD3D_SHADER_QUIRK_FORCE_PRE_COMPUTE_BARRIER)
        spirv->meta.flags |= VKD3D_SHADER_META_FLAG_FORCE_COMPUTE_BARRIER_BEFORE_DISPATCH;
    if (quirks & VKD3D_SHADER_QUIRK_FORCE_PRE_RASTERIZATION_BARRIER)
        spirv->meta.flags |= VKD3D_SHADER_META_FLAG_FORCE_PRE_RASTERIZATION_BEFORE_DISPATCH;
    if (quirks & VKD3D_SHADER_QUIRK_FORCE_GRAPHICS_BARRIER)
        spirv->meta.flags |= VKD3D_SHADER_META_FLAG_FORCE_GRAPHICS_BEFORE_DISPATCH;
    if (quirks & VKD3D_SHADER_QUIRK_DISABLE_OPTIMIZATIONS)
        spirv->meta.flags |= VKD3D_SHADER_META_FLAG_DISABLE_OPTIMIZATIONS;

    dxil_spv_begin_thread_allocator_context();

    vkd3d_shader_dump_shader(hash, dxil, "lib.dxil");

    if (dxil_spv_parse_dxil_blob(dxil->code, dxil->size, &blob) != DXIL_SPV_SUCCESS)
    {
        ret = VKD3D_ERROR_INVALID_SHADER;
        goto end;
    }

    if (dxil_spv_create_converter(blob, &converter) != DXIL_SPV_SUCCESS)
    {
        ret = VKD3D_ERROR_INVALID_ARGUMENT;
        goto end;
    }

    if (external_function_count > 0 && external_functions &&
            dxil_spv_parsed_blob_entry_has_external_calls(blob, export) == DXIL_SPV_TRUE)
    {
        size_t e, b;

        for (e = 0; e < external_function_count; e++)
        {
            const struct vkd3d_shader_external_function *ext = &external_functions[e];
            dxil_spv_parsed_blob ext_parsed = NULL;
            dxil_spv_external_function spv_ext;
            vkd3d_shader_hash_t ext_hash;

            if (!ext->dxil || !ext->dxil->code || !ext->dxil->size || !ext->defined_name || !ext->defined_name[0])
                continue;

            if (ext->dxil->size == dxil->size &&
                    (ext->dxil->code == dxil->code || memcmp(ext->dxil->code, dxil->code, dxil->size) == 0))
            {
                ext_parsed = blob;
                ext_hash = hash;
            }
            else
            {
                ext_hash = vkd3d_shader_hash(ext->dxil);
                for (b = 0; b < ext_blobs_count; b++)
                {
                    if (ext_blobs[b].size == ext->dxil->size &&
                            (ext_blobs[b].code == ext->dxil->code ||
                             (ext_blobs[b].hash == ext_hash &&
                              memcmp(ext_blobs[b].code, ext->dxil->code, ext->dxil->size) == 0)))
                    {
                        ext_parsed = ext_blobs[b].parsed;
                        break;
                    }
                }

                if (!ext_parsed)
                {
                    if (dxil_spv_parse_dxil_blob(ext->dxil->code, ext->dxil->size, &ext_parsed) != DXIL_SPV_SUCCESS)
                    {
                        ERR("Failed to parse external DXIL library blob (size %zu).\n", ext->dxil->size);
                        ret = VKD3D_ERROR_INVALID_SHADER;
                        goto end;
                    }

                    if (!vkd3d_array_reserve((void **)&ext_blobs, &ext_blobs_size,
                            ext_blobs_count + 1, sizeof(*ext_blobs)))
                    {
                        dxil_spv_parsed_blob_free(ext_parsed);
                        ret = VKD3D_ERROR_OUT_OF_MEMORY;
                        goto end;
                    }

                    ext_blobs[ext_blobs_count].code = ext->dxil->code;
                    ext_blobs[ext_blobs_count].size = ext->dxil->size;
                    ext_blobs[ext_blobs_count].hash = ext_hash;
                    ext_blobs[ext_blobs_count].parsed = ext_parsed;
                    ext_blobs[ext_blobs_count].owned = true;
                    ext_blobs_count++;
                }
            }

            memset(&spv_ext, 0, sizeof(spv_ext));
            spv_ext.blob = ext_parsed;
            spv_ext.defined_name = ext->defined_name;
            spv_ext.exported_mangled_name = ext->exported_mangled_name;
            spv_ext.exported_plain_name = ext->exported_plain_name;

            if (dxil_spv_converter_add_external_function(converter, &spv_ext) != DXIL_SPV_SUCCESS)
            {
                ret = VKD3D_ERROR_INVALID_ARGUMENT;
                goto end;
            }

            spirv->meta.hash = vkd3d_dxil_hash_mix_u64(spirv->meta.hash, ext_hash);
            spirv->meta.hash = vkd3d_dxil_hash_mix_str(spirv->meta.hash, ext->defined_name);
            spirv->meta.hash = vkd3d_dxil_hash_mix_str(spirv->meta.hash, ext->exported_mangled_name);
            spirv->meta.hash = vkd3d_dxil_hash_mix_str(spirv->meta.hash, ext->exported_plain_name);
        }
    }

    /* Figure out how many words we need for push constants. */
    for (i = 0; i < shader_interface_info->push_constant_buffer_count; i++)
    {
        max_size = shader_interface_info->push_constant_buffers[i].offset +
                   shader_interface_info->push_constant_buffers[i].size;
        max_size = (max_size + 3) / 4;
        if (max_size > root_constant_words)
            root_constant_words = max_size;
    }

    max_size = shader_interface_info->descriptor_tables.offset / sizeof(uint32_t) +
               shader_interface_info->descriptor_tables.count;
    if (max_size > root_constant_words)
        root_constant_words = max_size;

    for (i = 0; i < shader_interface_info->binding_count; i++)
        if (vkd3d_shader_binding_is_root_descriptor(&shader_interface_info->bindings[i]))
            num_root_descriptors++;

    table_heap_lowering =
            !!(shader_interface_info->flags & VKD3D_SHADER_INTERFACE_HEAP_LOWERING) &&
            !(quirks & VKD3D_SHADER_QUIRK_DESCRIPTOR_HEAP_ROBUSTNESS);
    root_desc_heap_lowering =
            !!(shader_interface_info->flags & VKD3D_SHADER_INTERFACE_HEAP_LOWERING);

    /* Push local root parameters. We cannot rely on callbacks here
     * since the local root signature has a physical layout in ShaderRecordKHR
     * which needs to be precisely specified up front. */
    for (i = 0; i < shader_interface_local_info->local_root_parameter_count; i++)
    {
        root_parameter = &shader_interface_local_info->local_root_parameters[i];
        switch (root_parameter->parameter_type)
        {
            case D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS:
                /* Always lower to shader record buffer for these. Concerns about OOB behavior on root CBVs. */
                record_constant_buffer =
                        &shader_interface_local_info->shader_record_constant_buffers[root_parameter->constant.constant_index];
                dxil_spv_converter_add_local_root_constants(converter,
                        record_constant_buffer->register_space, record_constant_buffer->register_index,
                        root_parameter->constant.constant_count);
                break;

            case D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE:
            {
                bool has_entry = false;

                if (dxil_spv_converter_begin_local_root_descriptor_table(converter) != DXIL_SPV_SUCCESS)
                {
                    ret = VKD3D_ERROR_INVALID_ARGUMENT;
                    goto end;
                }

                for (j = 0; j < root_parameter->descriptor_table.binding_count; j++)
                {
                    dxil_spv_resource_class resource_class;
                    resource_binding = &root_parameter->descriptor_table.first_binding[j];

                    if (resource_binding->type == VKD3D_SHADER_DESCRIPTOR_TYPE_UAV)
                    {
                        /* For bindless UAV counters we risk having to force lowering.
                         * If that lowering means raw VA shenanigans, we have to force shader record
                         * table path for all UAVs just in case. */
                        if (table_heap_lowering && shader_interface_info->raw_uav_counter_offset == 0)
                            continue;
                    }
                    else
                    {
                        if (table_heap_lowering)
                            continue;
                    }

                    switch (resource_binding->type)
                    {
                        case VKD3D_SHADER_DESCRIPTOR_TYPE_CBV:
                            resource_class = DXIL_SPV_RESOURCE_CLASS_CBV;
                            break;

                        case VKD3D_SHADER_DESCRIPTOR_TYPE_SRV:
                            resource_class = DXIL_SPV_RESOURCE_CLASS_SRV;
                            break;

                        case VKD3D_SHADER_DESCRIPTOR_TYPE_UAV:
                            resource_class = DXIL_SPV_RESOURCE_CLASS_UAV;
                            break;

                        case VKD3D_SHADER_DESCRIPTOR_TYPE_SAMPLER:
                            resource_class = DXIL_SPV_RESOURCE_CLASS_SAMPLER;
                            break;

                        default:
                            ret = VKD3D_ERROR_INVALID_ARGUMENT;
                            goto end;
                    }

                    dxil_spv_converter_add_local_root_descriptor_table(converter,
                            resource_class,
                            resource_binding->register_space, resource_binding->register_index,
                            resource_binding->register_count, resource_binding->descriptor_offset);

                    has_entry = true;
                }

                if (!has_entry)
                {
                    /* Dummy parameters to make dxil-spirv happy. These are mapped with proper API elsewhere. */
                    dxil_spv_converter_add_local_root_descriptor_table(converter,
                            DXIL_SPV_RESOURCE_CLASS_UAV, UINT32_MAX, 0, 0, 0);
                }

                if (dxil_spv_converter_end_local_root_descriptor_table(converter) != DXIL_SPV_SUCCESS)
                {
                    ret = VKD3D_ERROR_INVALID_ARGUMENT;
                    goto end;
                }
                break;
            }

            case D3D12_ROOT_PARAMETER_TYPE_CBV:
                if (root_desc_heap_lowering)
                {
                    /* Dummy parameters to make dxil-spirv happy. These are mapped with proper API elsewhere. */
                    dxil_spv_converter_add_local_root_descriptor(converter,
                            DXIL_SPV_RESOURCE_CLASS_SAMPLER, UINT32_MAX, UINT32_MAX);
                }
                else
                {
                    dxil_spv_converter_add_local_root_descriptor(converter,
                            DXIL_SPV_RESOURCE_CLASS_CBV, root_parameter->descriptor.binding->register_space,
                            root_parameter->descriptor.binding->register_index);
                }
                break;

            /* A local root SRV or UAV is always the pointer that dxil-spirv reads from the shader record,
             * also with heap lowering. As an SSBO it would be mapped from the shader record address
             * (VK_DESCRIPTOR_MAPPING_SOURCE_SHADER_RECORD_ADDRESS_EXT), which has no length for
             * OpArrayLength (see dxil_remap_inner for global root descriptors). */
            case D3D12_ROOT_PARAMETER_TYPE_SRV:
                dxil_spv_converter_add_local_root_descriptor(converter,
                        DXIL_SPV_RESOURCE_CLASS_SRV, root_parameter->descriptor.binding->register_space,
                        root_parameter->descriptor.binding->register_index);
                break;

            case D3D12_ROOT_PARAMETER_TYPE_UAV:
                dxil_spv_converter_add_local_root_descriptor(converter,
                        DXIL_SPV_RESOURCE_CLASS_UAV, root_parameter->descriptor.binding->register_space,
                        root_parameter->descriptor.binding->register_index);
                break;

            default:
                ret = VKD3D_ERROR_INVALID_ARGUMENT;
                goto end;
        }
    }

    /* Root constants come after root descriptors. Offset the counts. */
    if (root_constant_words < num_root_descriptors * 2)
        root_constant_words = num_root_descriptors * 2;
    root_constant_words -= num_root_descriptors * 2;

    if ((ret = vkd3d_dxil_converter_set_options(converter, shader_interface_info, compiler_args, quirks,
            spirv->meta.hash, export, true)))
        goto end;

    dxil_spv_converter_set_entry_point(converter, export);

    remap_userdata.shader_interface_info = shader_interface_info;
    remap_userdata.shader_interface_local_info = shader_interface_local_info;
    remap_userdata.num_root_descriptors = num_root_descriptors;
    remap_userdata.quirks = quirks;
    remap_userdata.skip_heap_lowering = false;

    dxil_spv_converter_set_root_constant_word_count(converter, root_constant_words);
    dxil_spv_converter_set_root_descriptor_count(converter, num_root_descriptors);
    dxil_spv_converter_set_srv_remapper(converter, dxil_srv_remap, &remap_userdata);
    dxil_spv_converter_set_sampler_remapper(converter, dxil_sampler_remap, &remap_userdata);
    dxil_spv_converter_set_uav_remapper(converter, dxil_uav_remap, &remap_userdata);
    dxil_spv_converter_set_cbv_remapper(converter, dxil_cbv_remap, &remap_userdata);

    if (dxil_spv_converter_run(converter) != DXIL_SPV_SUCCESS)
    {
        ret = VKD3D_ERROR_INVALID_ARGUMENT;
        goto end;
    }

    {
        unsigned int group_shared_limit_bytes = 0;

        if (dxil_spv_converter_get_group_shared_limit_bytes(converter, &group_shared_limit_bytes) == DXIL_SPV_SUCCESS &&
                group_shared_limit_bytes)
        {
            if (compiler_args && compiler_args->max_group_shared_memory_bytes &&
                    group_shared_limit_bytes > compiler_args->max_group_shared_memory_bytes)
            {
                WARN("Shader export %s (%016"PRIx64") requested GroupSharedLimit %u bytes, exceeding limit %u bytes.\n",
                        demangled_export ? demangled_export : export, hash,
                        group_shared_limit_bytes, compiler_args->max_group_shared_memory_bytes);
                ret = VKD3D_ERROR_INVALID_ARGUMENT;
                goto end;
            }

            spirv->meta.group_shared_limit_bytes = group_shared_limit_bytes;
            spirv->meta.flags |= VKD3D_SHADER_META_FLAG_HAS_GROUP_SHARED_LIMIT;
        }
    }

    if (dxil_spv_converter_get_compiled_spirv(converter, &compiled) != DXIL_SPV_SUCCESS)
    {
        ret = VKD3D_ERROR_INVALID_ARGUMENT;
        goto end;
    }

    if (!(code = vkd3d_malloc(compiled.size)))
    {
        ret = VKD3D_ERROR_OUT_OF_MEMORY;
        goto end;
    }

    memcpy(code, compiled.data, compiled.size);
    spirv->code = code;
    spirv->size = compiled.size;

    if (shader_interface_info->stage == VK_SHADER_STAGE_COMPUTE_BIT)
    {
        uint32_t wave_size_min = 0, wave_size_max = 0, wave_size_preferred = 0;
        unsigned int cs_workgroup_size[3] = { 0, 0, 0 };

        dxil_spv_converter_get_compute_workgroup_dimensions(converter,
                &cs_workgroup_size[0], &cs_workgroup_size[1], &cs_workgroup_size[2]);
        for (i = 0; i < 3; i++)
            spirv->meta.cs_workgroup_size[i] = (uint16_t)cs_workgroup_size[i];

        dxil_spv_converter_get_compute_wave_size_range(converter,
                &wave_size_min, &wave_size_max, &wave_size_preferred);

        if (!wave_size_max)
            wave_size_max = wave_size_min;

        if (wave_size_max == 32 &&
                (quirks & VKD3D_SHADER_QUIRK_CLAMP_WAVE_SIZE_TO_THREAD_GROUP32) &&
                spirv->meta.cs_workgroup_size[0] *
                spirv->meta.cs_workgroup_size[1] *
                spirv->meta.cs_workgroup_size[2] == 32)
        {
            spirv->meta.flags |= VKD3D_SHADER_META_FLAG_ALLOW_WAVE32;
        }

        if (quirks & VKD3D_SHADER_QUIRK_DEBUG_FORCE_MIN_WAVE64)
        {
            wave_size_min = 64;
            wave_size_max = 64;
            wave_size_preferred = 64;
        }

        spirv->meta.cs_wave_size_min = wave_size_min;
        spirv->meta.cs_wave_size_max = wave_size_max;
        spirv->meta.cs_wave_size_preferred = wave_size_preferred;
    }

    /* Nothing useful here for now. */
    if (spirv_debug)
        memset(spirv_debug, 0, sizeof(*spirv_debug));

    vkd3d_shader_extract_feature_meta(spirv);

    if (demangled_export)
        vkd3d_shader_dump_spirv_shader_export(hash, spirv, demangled_export);

end:
    dxil_spv_converter_free(converter);
    for (i = 0; i < ext_blobs_count; i++)
    {
        if (ext_blobs[i].owned && ext_blobs[i].parsed)
            dxil_spv_parsed_blob_free(ext_blobs[i].parsed);
    }
    vkd3d_free(ext_blobs);
    dxil_spv_parsed_blob_free(blob);
    dxil_spv_end_thread_allocator_context();
    return ret;
}

int vkd3d_shader_compile_dxil_export(const struct vkd3d_shader_code *dxil,
        const char *export, const char *demangled_export,
        struct vkd3d_shader_code *spirv, struct vkd3d_shader_code_debug *spirv_debug,
        const struct vkd3d_shader_interface_info *shader_interface_info,
        const struct vkd3d_shader_interface_local_info *shader_interface_local_info,
        const struct vkd3d_shader_compile_arguments *compiler_args)
{
    return vkd3d_shader_compile_dxil_export_ex(dxil, export, demangled_export,
            NULL, 0, spirv, spirv_debug,
            shader_interface_info, shader_interface_local_info, compiler_args);
}

static void vkd3d_shader_dxil_free_node_meta(struct vkd3d_shader_library_entry_point *entry_point)
{
    size_t i;

    if (entry_point->node_input)
    {
        vkd3d_free((void *)entry_point->node_input->node_id);
        vkd3d_free((void *)entry_point->node_input->node_share_input_id);
        vkd3d_free(entry_point->node_input);
    }

    for (i = 0; i < entry_point->node_outputs_count; i++)
        vkd3d_free((void *)entry_point->node_outputs[i].node_id);
    vkd3d_free(entry_point->node_outputs);
}

void vkd3d_shader_dxil_free_library_entry_points(struct vkd3d_shader_library_entry_point *entry_points, size_t count)
{
    size_t i;
    for (i = 0; i < count; i++)
    {
        vkd3d_free(entry_points[i].mangled_entry_point);
        vkd3d_free(entry_points[i].plain_entry_point);
        vkd3d_free(entry_points[i].real_entry_point);
        vkd3d_free(entry_points[i].debug_entry_point);
        vkd3d_shader_dxil_free_node_meta(&entry_points[i]);
    }

    vkd3d_free(entry_points);
}

static void vkd3d_shader_dxil_free_library_subobject(struct vkd3d_shader_library_subobject *subobject)
{
    size_t j;
    if (!subobject->borrowed_payloads)
    {
        if (subobject->kind == VKD3D_SHADER_SUBOBJECT_KIND_SUBOBJECT_TO_EXPORTS_ASSOCIATION)
        {
            for (j = 0; j < subobject->data.association.NumExports; j++)
                vkd3d_free((void *) subobject->data.association.pExports[j]);
            vkd3d_free((void *) subobject->data.association.pExports);
            vkd3d_free((void *) subobject->data.association.SubobjectToAssociate);
        }
        else if (subobject->kind == VKD3D_SHADER_SUBOBJECT_KIND_HIT_GROUP)
        {
            vkd3d_free((void *) subobject->data.hit_group.HitGroupExport);
            vkd3d_free((void *) subobject->data.hit_group.AnyHitShaderImport);
            vkd3d_free((void *) subobject->data.hit_group.ClosestHitShaderImport);
            vkd3d_free((void *) subobject->data.hit_group.IntersectionShaderImport);
        }
        else if (subobject->kind == VKD3D_SHADER_SUBOBJECT_KIND_GLOBAL_ROOT_SIGNATURE ||
                subobject->kind == VKD3D_SHADER_SUBOBJECT_KIND_LOCAL_ROOT_SIGNATURE)
        {
            vkd3d_free(subobject->data.payload.data);
        }
    }

    vkd3d_free(subobject->name);
}

void vkd3d_shader_dxil_free_library_subobjects(struct vkd3d_shader_library_subobject *subobjects, size_t count)
{
    size_t i;
    for (i = 0; i < count; i++)
        vkd3d_shader_dxil_free_library_subobject(&subobjects[i]);
    vkd3d_free(subobjects);
}

static VkShaderStageFlagBits convert_stage(dxil_spv_shader_stage stage)
{
    /* RT entry point + workgraph, which is compute (and maybe mesh / fragment later). */
    switch (stage)
    {
        case DXIL_SPV_STAGE_RAY_GENERATION:
            return VK_SHADER_STAGE_RAYGEN_BIT_KHR;
        case DXIL_SPV_STAGE_CLOSEST_HIT:
            return VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR;
        case DXIL_SPV_STAGE_MISS:
            return VK_SHADER_STAGE_MISS_BIT_KHR;
        case DXIL_SPV_STAGE_CALLABLE:
            return VK_SHADER_STAGE_CALLABLE_BIT_KHR;
        case DXIL_SPV_STAGE_INTERSECTION:
            return VK_SHADER_STAGE_INTERSECTION_BIT_KHR;
        case DXIL_SPV_STAGE_ANY_HIT:
            return VK_SHADER_STAGE_ANY_HIT_BIT_KHR;
        case DXIL_SPV_STAGE_COMPUTE:
            return VK_SHADER_STAGE_COMPUTE_BIT;
        default:
            return VK_SHADER_STAGE_ALL;
    }
}

static void vkd3d_shader_dxil_dup_node_input(struct vkd3d_shader_library_entry_point *entry,
        const dxil_spv_node_input_data *node_input)
{
    struct vkd3d_shader_node_input_data *input;

    /* A regular compute export in a mixed library also returns a successful
     * metadata query, but has no node launch type. */
    if (node_input->launch_type == DXIL_SPV_NODE_LAUNCH_TYPE_INVALID)
        return;

    input = vkd3d_calloc(1, sizeof(*input));
    entry->node_input = input;

    if (node_input->node_id)
        input->node_id = vkd3d_strdup(node_input->node_id);
    input->payload_stride = node_input->payload_stride;
    input->launch_type = (enum vkd3d_shader_node_launch_type)node_input->launch_type;
    input->node_array_index = node_input->node_array_index;
    input->dispatch_grid_offset = node_input->dispatch_grid_offset;
    input->dispatch_grid_type_bits = node_input->dispatch_grid_type_bits;
    input->dispatch_grid_components = node_input->dispatch_grid_components;
    memcpy(input->broadcast_grid, node_input->broadcast_grid, sizeof(input->broadcast_grid));
    memcpy(input->thread_group_size_spec_id, node_input->thread_group_size_spec_id, sizeof(input->thread_group_size_spec_id));
    memcpy(input->max_broadcast_grid_spec_id, node_input->max_broadcast_grid_spec_id, sizeof(input->max_broadcast_grid_spec_id));
    input->recursion_factor = node_input->recursion_factor;
    input->coalesce_factor = node_input->coalesce_factor;
    input->is_entry_point_spec_id = node_input->is_entry_point_spec_id;
    input->is_static_broadcast_node_spec_id = node_input->is_static_broadcast_node_spec_id;
    input->dispatch_grid_is_upper_bound_spec_id = node_input->dispatch_grid_is_upper_bound_spec_id;
    if (node_input->node_share_input_id)
        input->node_share_input_id = vkd3d_strdup(node_input->node_share_input_id);
    input->node_share_input_array_index = node_input->node_share_input_array_index;
    input->local_root_arguments_table_index = node_input->local_root_arguments_table_index;
    input->is_indirect_bda_stride_program_entry_spec_id = node_input->is_indirect_bda_stride_program_entry_spec_id;
    input->dispatch_grid_is_upper_bound = node_input->dispatch_grid_is_upper_bound == DXIL_SPV_TRUE;
    input->node_track_rw_input_sharing = node_input->node_track_rw_input_sharing == DXIL_SPV_TRUE;
    input->is_program_entry = node_input->is_program_entry == DXIL_SPV_TRUE;
    input->node_input_is_rw = node_input->node_input_is_rw == DXIL_SPV_TRUE;
    input->record_size = node_input->record_size;
}

STATIC_ASSERT(offsetof(struct vkd3d_shader_node_input_push_signature, node_presence_bda) == DXIL_SPV_NODE_PRESENCE_OFFSET);

static void vkd3d_shader_dxil_dup_node_output(struct vkd3d_shader_library_entry_point *entry,
        const dxil_spv_node_output_data *node_output)
{
    struct vkd3d_shader_node_output_data *output;
    vkd3d_array_reserve((void **)&entry->node_outputs, &entry->node_outputs_size,
            entry->node_outputs_count + 1, sizeof(*entry->node_outputs));

    output = &entry->node_outputs[entry->node_outputs_count++];
    if (node_output->node_id)
        output->node_id = vkd3d_strdup(node_output->node_id);
    output->node_array_index = node_output->node_array_index;
    output->node_array_size = node_output->node_array_size;
    output->node_index_spec_constant_id = node_output->node_index_spec_constant_id;
    output->node_presence_spec_constant_id = DXIL_SPV_NODE_PRESENCE_ID(node_output->node_index_spec_constant_id);
    output->node_span_spec_constant_id = DXIL_SPV_NODE_SPAN_ID(node_output->node_index_spec_constant_id);
    output->max_records = node_output->max_records;
    output->sparse_array = node_output->sparse_array == DXIL_SPV_TRUE;
}

static bool vkd3d_dxil_build_entry(struct vkd3d_shader_library_entry_point *entry,
        unsigned int identifier,
        const char *mangled_name, const char *demangled_name,
        dxil_spv_shader_stage stage)
{
    entry->identifier = identifier;
    entry->mangled_entry_point = vkd3d_dup_entry_point(mangled_name);
    if (!entry->mangled_entry_point)
        return false;

    entry->plain_entry_point = vkd3d_dup_entry_point(demangled_name);
    if (!entry->plain_entry_point)
    {
        vkd3d_free(entry->mangled_entry_point);
        entry->mangled_entry_point = NULL;
        return false;
    }

    entry->real_entry_point = vkd3d_strdup(mangled_name);
    entry->debug_entry_point = vkd3d_strdup(demangled_name);
    entry->stage = convert_stage(stage);
    entry->pipeline_variant_index = UINT32_MAX;
    entry->stage_index = UINT32_MAX;
    entry->export_index = UINT32_MAX;
    entry->helper_scope_id = 0;
    return true;
}

static bool vkd3d_shader_dxil_copy_subobject(unsigned int identifier,
        struct vkd3d_shader_library_subobject *subobject,
        const dxil_spv_rdat_subobject *dxil_subobject)
{
    unsigned int i;

    memset(subobject, 0, sizeof(*subobject));

    /* Reuse same enums as DXIL. */
    subobject->kind = (enum vkd3d_shader_subobject_kind)dxil_subobject->kind;
    subobject->name = vkd3d_dup_entry_point(dxil_subobject->subobject_name);
    if (!subobject->name)
        goto fail;
    subobject->borrowed_payloads = false;

    switch (dxil_subobject->kind)
    {
        case DXIL_SPV_RDAT_SUBOBJECT_KIND_GLOBAL_ROOT_SIGNATURE:
        case DXIL_SPV_RDAT_SUBOBJECT_KIND_LOCAL_ROOT_SIGNATURE:
            if (dxil_subobject->payload_size)
            {
                if (!(subobject->data.payload.data = vkd3d_malloc(dxil_subobject->payload_size)))
                    goto fail;
                memcpy(subobject->data.payload.data, dxil_subobject->payload, dxil_subobject->payload_size);
            }
            subobject->data.payload.size = dxil_subobject->payload_size;
            break;

        case DXIL_SPV_RDAT_SUBOBJECT_KIND_RAYTRACING_PIPELINE_CONFIG:
            /* Normalize the kind. */
            subobject->kind = VKD3D_SHADER_SUBOBJECT_KIND_RAYTRACING_PIPELINE_CONFIG1;
            subobject->data.pipeline_config.MaxTraceRecursionDepth = dxil_subobject->args[0];
            subobject->data.pipeline_config.Flags = 0;
            break;

        case DXIL_SPV_RDAT_SUBOBJECT_KIND_RAYTRACING_PIPELINE_CONFIG1:
            subobject->kind = VKD3D_SHADER_SUBOBJECT_KIND_RAYTRACING_PIPELINE_CONFIG1;
            subobject->data.pipeline_config.MaxTraceRecursionDepth = dxil_subobject->args[0];
            subobject->data.pipeline_config.Flags = dxil_subobject->args[1];
            break;

        case DXIL_SPV_RDAT_SUBOBJECT_KIND_RAYTRACING_SHADER_CONFIG:
            subobject->data.shader_config.MaxPayloadSizeInBytes = dxil_subobject->args[0];
            subobject->data.shader_config.MaxAttributeSizeInBytes = dxil_subobject->args[1];
            break;

        case DXIL_SPV_RDAT_SUBOBJECT_KIND_HIT_GROUP:
            /* Enum aliases. */
            subobject->data.hit_group.Type = (D3D12_HIT_GROUP_TYPE)dxil_subobject->hit_group_type;
            assert(dxil_subobject->num_exports == 3);
            /* Implementation simplifies a lot if we can reuse the D3D12 type here. */
            subobject->data.hit_group.HitGroupExport = vkd3d_dup_entry_point(dxil_subobject->subobject_name);
            subobject->data.hit_group.AnyHitShaderImport = dxil_subobject->exports[0] && *dxil_subobject->exports[0] != '\0' ?
                    vkd3d_dup_entry_point(dxil_subobject->exports[0]) : NULL;
            subobject->data.hit_group.ClosestHitShaderImport = dxil_subobject->exports[1] && *dxil_subobject->exports[1] != '\0' ?
                    vkd3d_dup_entry_point(dxil_subobject->exports[1]) : NULL;
            subobject->data.hit_group.IntersectionShaderImport = dxil_subobject->exports[2] && *dxil_subobject->exports[2] != '\0' ?
                    vkd3d_dup_entry_point(dxil_subobject->exports[2]) : NULL;
            if (!subobject->data.hit_group.HitGroupExport ||
                    (dxil_subobject->exports[0] && *dxil_subobject->exports[0] && !subobject->data.hit_group.AnyHitShaderImport) ||
                    (dxil_subobject->exports[1] && *dxil_subobject->exports[1] && !subobject->data.hit_group.ClosestHitShaderImport) ||
                    (dxil_subobject->exports[2] && *dxil_subobject->exports[2] && !subobject->data.hit_group.IntersectionShaderImport))
                goto fail;
            break;

        case DXIL_SPV_RDAT_SUBOBJECT_KIND_STATE_OBJECT_CONFIG:
            subobject->data.object_config.Flags = dxil_subobject->args[0];
            break;

        case DXIL_SPV_RDAT_SUBOBJECT_KIND_SUBOBJECT_TO_EXPORTS_ASSOCIATION:
            assert(dxil_subobject->num_exports >= 1);
            subobject->data.association.SubobjectToAssociate = vkd3d_dup_entry_point(dxil_subobject->exports[0]);
            if (!subobject->data.association.SubobjectToAssociate)
                goto fail;
            if (dxil_subobject->num_exports > 1 && !(subobject->data.association.pExports =
                    vkd3d_calloc(dxil_subobject->num_exports - 1, sizeof(LPCWSTR))))
                goto fail;
            subobject->data.association.NumExports = dxil_subobject->num_exports - 1;
            for (i = 1; i < dxil_subobject->num_exports; i++)
                if (!(subobject->data.association.pExports[i - 1] = vkd3d_dup_entry_point(dxil_subobject->exports[i])))
                    goto fail;
            break;

        default:
            FIXME("Unrecognized RDAT subobject type: %u.\n", dxil_subobject->kind);
            break;
    }
    return true;

fail:
    vkd3d_shader_dxil_free_library_subobject(subobject);
    memset(subobject, 0, sizeof(*subobject));
    return false;
}

int vkd3d_shader_dxil_find_global_root_signature_subobject(const void *dxbc, size_t size,
        struct vkd3d_shader_code *code)
{
    dxil_spv_parsed_blob blob = NULL;
    dxil_spv_rdat_subobject rdat;
    unsigned int i, rdat_count;
    int found_index = -1;
    int ret = VKD3D_OK;

    dxil_spv_set_thread_log_callback(vkd3d_dxil_log_callback, NULL);
    dxil_spv_begin_thread_allocator_context();

    if (dxil_spv_parse_dxil_blob(dxbc, size, &blob) != DXIL_SPV_SUCCESS)
    {
        ret = VKD3D_ERROR_INVALID_ARGUMENT;
        goto end;
    }

    rdat_count = dxil_spv_parsed_blob_get_num_rdat_subobjects(blob);

    for (i = 0; i < rdat_count; i++)
    {
        dxil_spv_parsed_blob_get_rdat_subobject(blob, i, &rdat);
        if (rdat.kind == DXIL_SPV_RDAT_SUBOBJECT_KIND_GLOBAL_ROOT_SIGNATURE)
        {
            if (found_index >= 0)
            {
                /* Ambiguous. Must fail. */
                ret = VKD3D_ERROR_INVALID_ARGUMENT;
                goto end;
            }

            found_index = (int)i;
        }
    }

    if (found_index < 0)
    {
        ret = VKD3D_ERROR_INVALID_ARGUMENT;
        goto end;
    }

    dxil_spv_parsed_blob_get_rdat_subobject(blob, found_index, &rdat);
    memset(code, 0, sizeof(*code));

    /* These point directly to blob. */
    code->code = rdat.payload;
    code->size = rdat.payload_size;

end:
    if (blob)
        dxil_spv_parsed_blob_free(blob);
    dxil_spv_end_thread_allocator_context();
    return ret;
}

static const char *vkd3d_dxil_strip_mangled_prefix(const char *s)
{
    return (s && s[0] == '\x01') ? s + 1 : s;
}

static bool vkd3d_dxil_is_mangled_name(const char *s)
{
    const char *q;

    if (!s)
        return false;
    q = strchr(s, '?');
    return q && strchr(q + 1, '@') != NULL;
}

static bool vkd3d_dxil_entry_matches(const char *mangled_entry,
        const char *demangled_entry, const char *query)
{
    if (vkd3d_dxil_is_mangled_name(query))
        return strcmp(vkd3d_dxil_strip_mangled_prefix(mangled_entry),
                vkd3d_dxil_strip_mangled_prefix(query)) == 0;
    return strcmp(demangled_entry, query) == 0;
}

/* Construct MSVC-mangled alias "\x01?<Func>@<Inner>@<Outer>@<sig>" from orig_mangled when renaming an
 * unmangled export (supporting optional "::" namespace scopes).
 * Returns false only on OOM; sets *out_name = NULL if orig_mangled has no MSVC qualified-name terminator. */
bool vkd3d_shader_dxil_remangle_name(const char *orig_mangled, const char *new_name, WCHAR **out_name)
{
    const char *q, *p, *suffix, *seg;
    const char *seg_starts[32];
    size_t seg_lens[32];
    size_t seg_count = 0;
    size_t suffix_len, qual_len = 0, alloc_len, idx;
    char *buf, *dst;
    WCHAR *wide;

    *out_name = NULL;

    if (!orig_mangled || !new_name || !*new_name || vkd3d_dxil_is_mangled_name(new_name))
        return true;

    q = strchr(orig_mangled, '?');
    if (!q)
        return true;

    p = q + 1;
    suffix = NULL;
    while (*p)
    {
        if (*p == '@')
        {
            suffix = p;
            break;
        }
        if (*p >= '0' && *p <= '9')
        {
            p++;
            continue;
        }
        p = strchr(p, '@');
        if (!p)
            break;
        p++;
    }

    if (!suffix)
        return true;

    /* Split optional "Outer::Inner::Func" into segments; emit in reverse MSVC order "Func@Inner@Outer@". */
    seg = new_name;
    while (*seg)
    {
        const char *sep = strstr(seg, "::");
        size_t len = sep ? (size_t)(sep - seg) : strlen(seg);
        if (len)
        {
            if (seg_count >= ARRAY_SIZE(seg_starts))
                return true;
            seg_starts[seg_count] = seg;
            seg_lens[seg_count] = len;
            qual_len += len + 1;
            seg_count++;
        }
        if (!sep)
            break;
        seg = sep + 2;
    }
    if (!seg_count)
        return true;

    suffix_len = strlen(suffix);
    alloc_len = 2 + qual_len + suffix_len + 1;
    if (!(buf = vkd3d_malloc(alloc_len)))
        return false;

    dst = buf;
    *dst++ = '\x01';
    *dst++ = '?';
    for (idx = seg_count; idx > 0; idx--)
    {
        memcpy(dst, seg_starts[idx - 1], seg_lens[idx - 1]);
        dst += seg_lens[idx - 1];
        *dst++ = '@';
    }
    memcpy(dst, suffix, suffix_len + 1);

    wide = vkd3d_dup_entry_point(buf);
    vkd3d_free(buf);
    if (!wide)
        return false;

    *out_name = wide;
    return true;
}

void vkd3d_shader_dxil_free_library_functions(struct vkd3d_shader_library_function *functions, size_t count)
{
    size_t i;

    for (i = 0; i < count; i++)
    {
        vkd3d_free(functions[i].mangled_export);
        vkd3d_free(functions[i].plain_export);
        vkd3d_free(functions[i].real_name);
    }
    vkd3d_free(functions);
}

static bool vkd3d_dxil_is_entry_point_name(dxil_spv_parsed_blob blob, unsigned int ep_count, const char *mangled_func)
{
    const char *ep_mangled;
    unsigned int i;

    for (i = 0; i < ep_count; i++)
    {
        if (dxil_spv_parsed_blob_get_entry_point_name(blob, i, &ep_mangled) == DXIL_SPV_SUCCESS &&
                strcmp(vkd3d_dxil_strip_mangled_prefix(ep_mangled),
                        vkd3d_dxil_strip_mangled_prefix(mangled_func)) == 0)
            return true;
    }
    return false;
}

int vkd3d_shader_dxil_append_library_entry_points_and_subobjects_ex(
        const D3D12_DXIL_LIBRARY_DESC *library_desc,
        unsigned int identifier,
        struct vkd3d_shader_library_entry_point **entry_points,
        size_t *entry_point_size, size_t *entry_point_count,
        struct vkd3d_shader_library_subobject **subobjects,
        size_t *subobjects_size, size_t *subobjects_count,
        struct vkd3d_shader_library_function **functions,
        size_t *functions_size, size_t *functions_count)
{
    struct vkd3d_shader_library_entry_point new_entry;
    struct vkd3d_shader_library_function new_func;
    struct vkd3d_shader_library_subobject *subobject;
    dxil_spv_parsed_blob blob = NULL;
    struct vkd3d_shader_code code;
    dxil_spv_rdat_subobject sub;
    dxil_spv_shader_stage stage;
    const char *demangled_entry;
    const char *mangled_entry;
    char *ascii_entry = NULL;
    char *name_utf8 = NULL;
    vkd3d_shader_hash_t hash;
    unsigned int count, func_count = 0, i, j;
    unsigned int rdat_count;
    int ret = VKD3D_OK;

    dxil_spv_set_thread_log_callback(vkd3d_dxil_log_callback, NULL);

    memset(&new_entry, 0, sizeof(new_entry));
    memset(&new_func, 0, sizeof(new_func));
    dxil_spv_begin_thread_allocator_context();

    memset(&code, 0, sizeof(code));
    code.code = library_desc->DXILLibrary.pShaderBytecode;
    code.size = library_desc->DXILLibrary.BytecodeLength;
    hash = vkd3d_shader_hash(&code);
    vkd3d_shader_dump_shader(hash, &code, "lib.dxil");

    if (dxil_spv_parse_dxil_blob(
            library_desc->DXILLibrary.pShaderBytecode,
            library_desc->DXILLibrary.BytecodeLength,
            &blob) != DXIL_SPV_SUCCESS)
    {
        ERR("Failed to parse DXIL blob (size %zu).\n", library_desc->DXILLibrary.BytecodeLength);
        ret = VKD3D_ERROR_INVALID_ARGUMENT;
        goto end;
    }

    rdat_count = dxil_spv_parsed_blob_get_num_rdat_subobjects(blob);

    if (dxil_spv_parsed_blob_get_num_entry_points(blob, &count) != DXIL_SPV_SUCCESS)
    {
        ERR("Failed to query DXIL library entry point count.\n");
        ret = VKD3D_ERROR_INVALID_ARGUMENT;
        goto end;
    }

    if (dxil_spv_parsed_blob_get_num_functions(blob, &func_count) != DXIL_SPV_SUCCESS)
        func_count = 0;

    if (library_desc->NumExports)
    {
        for (i = 0; i < library_desc->NumExports; i++)
        {
            const D3D12_EXPORT_DESC *export_desc = &library_desc->pExports[i];
            bool has_rename = export_desc->ExportToRename != NULL;
            unsigned int matched_entries = 0;
            unsigned int matched_functions = 0;
            unsigned int k;

            if (has_rename)
                ascii_entry = vkd3d_strdup_w_utf8(export_desc->ExportToRename, 0);
            else
                ascii_entry = vkd3d_strdup_w_utf8(export_desc->Name, 0);
            if (!ascii_entry)
            {
                ret = VKD3D_ERROR_OUT_OF_MEMORY;
                goto end;
            }

            /* An export can point to a subobject or an entry point. */
            for (j = 0; j < rdat_count; j++)
            {
                dxil_spv_parsed_blob_get_rdat_subobject(blob, j, &sub);
                /* Subobject names are not mangled. */
                if (strcmp(sub.subobject_name, ascii_entry) == 0)
                    break;
            }

            if (j < rdat_count)
            {
                if (!vkd3d_array_reserve((void**)subobjects, subobjects_size,
                        *subobjects_count + 1, sizeof(**subobjects)))
                {
                    ret = VKD3D_ERROR_OUT_OF_MEMORY;
                    goto end;
                }
                subobject = &(*subobjects)[*subobjects_count];
                if (!vkd3d_shader_dxil_copy_subobject(identifier, subobject, &sub))
                {
                    ret = VKD3D_ERROR_OUT_OF_MEMORY;
                    goto end;
                }
                if (has_rename)
                {
                    WCHAR *renamed = vkd3d_wstrdup(export_desc->Name);
                    if (!renamed)
                    {
                        vkd3d_shader_dxil_free_library_subobject(subobject);
                        ret = VKD3D_ERROR_OUT_OF_MEMORY;
                        goto end;
                    }
                    vkd3d_free(subobject->name);
                    subobject->name = renamed;

                    if (subobject->kind == VKD3D_SHADER_SUBOBJECT_KIND_HIT_GROUP)
                    {
                        WCHAR *hg_renamed = vkd3d_wstrdup(export_desc->Name);
                        if (!hg_renamed)
                        {
                            vkd3d_shader_dxil_free_library_subobject(subobject);
                            ret = VKD3D_ERROR_OUT_OF_MEMORY;
                            goto end;
                        }
                        vkd3d_free((void *)subobject->data.hit_group.HitGroupExport);
                        subobject->data.hit_group.HitGroupExport = hg_renamed;
                    }
                }
                *subobjects_count += 1;
                vkd3d_free(ascii_entry);
                ascii_entry = NULL;
                continue;
            }

            if (has_rename)
            {
                name_utf8 = vkd3d_strdup_w_utf8(export_desc->Name, 0);
                if (!name_utf8)
                {
                    ret = VKD3D_ERROR_OUT_OF_MEMORY;
                    goto end;
                }
            }

            {
                const char *export_name_utf8 = has_rename ? name_utf8 : ascii_entry;
                bool export_name_is_mangled = vkd3d_dxil_is_mangled_name(export_name_utf8);

                for (k = 0; k < count; k++)
                {
                    dxil_spv_parsed_blob_get_entry_point_name(blob, k, &mangled_entry);
                    dxil_spv_parsed_blob_get_entry_point_demangled_name(blob, k, &demangled_entry);

                    if (!vkd3d_dxil_entry_matches(mangled_entry, demangled_entry, ascii_entry))
                        continue;

                    stage = dxil_spv_parsed_blob_get_shader_stage_for_entry(blob, mangled_entry);
                    if (stage == DXIL_SPV_STAGE_UNKNOWN)
                        continue;

                    memset(&new_entry, 0, sizeof(new_entry));
                    new_entry.real_entry_point = vkd3d_strdup(mangled_entry);
                    new_entry.debug_entry_point = vkd3d_strdup(has_rename ? export_name_utf8 : demangled_entry);
                    if (!new_entry.real_entry_point || !new_entry.debug_entry_point)
                    {
                        ret = VKD3D_ERROR_OUT_OF_MEMORY;
                        goto end;
                    }

                    if (export_name_is_mangled)
                    {
                        new_entry.plain_entry_point = NULL;
                        new_entry.mangled_entry_point = has_rename
                                ? vkd3d_wstrdup(export_desc->Name)
                                : vkd3d_dup_entry_point(mangled_entry);
                        if (!new_entry.mangled_entry_point)
                        {
                            ret = VKD3D_ERROR_OUT_OF_MEMORY;
                            goto end;
                        }
                    }
                    else
                    {
                        new_entry.plain_entry_point = vkd3d_wstrdup(export_desc->Name);
                        if (!new_entry.plain_entry_point)
                        {
                            ret = VKD3D_ERROR_OUT_OF_MEMORY;
                            goto end;
                        }

                        if (has_rename)
                        {
                            if (vkd3d_dxil_is_mangled_name(mangled_entry) &&
                                    !vkd3d_shader_dxil_remangle_name(mangled_entry, export_name_utf8,
                                            &new_entry.mangled_entry_point))
                            {
                                ret = VKD3D_ERROR_OUT_OF_MEMORY;
                                goto end;
                            }
                        }
                        else
                        {
                            new_entry.mangled_entry_point = vkd3d_dup_entry_point(mangled_entry);
                            if (!new_entry.mangled_entry_point)
                            {
                                ret = VKD3D_ERROR_OUT_OF_MEMORY;
                                goto end;
                            }
                        }
                    }

                    new_entry.identifier = identifier;
                    new_entry.stage = convert_stage(stage);
                    new_entry.pipeline_variant_index = UINT32_MAX;
                    new_entry.stage_index = UINT32_MAX;
                    new_entry.export_index = UINT32_MAX;

                    if (stage == DXIL_SPV_STAGE_COMPUTE)
                    {
                        /* Parse node information as well. */
                        dxil_spv_node_output_data node_output_data;
                        dxil_spv_node_input_data node_input_data;
                        unsigned int num_outputs;

                        if (dxil_spv_parsed_blob_get_entry_point_export_index(blob, k,
                                &new_entry.export_index) != DXIL_SPV_SUCCESS)
                            new_entry.export_index = UINT32_MAX;

                        if (dxil_spv_parsed_blob_get_entry_point_node_input(blob, k, &node_input_data) == DXIL_SPV_SUCCESS)
                            vkd3d_shader_dxil_dup_node_input(&new_entry, &node_input_data);

                        if (dxil_spv_parsed_blob_get_entry_point_num_node_outputs(blob, k, &num_outputs) == DXIL_SPV_SUCCESS)
                            for (j = 0; j < num_outputs; j++)
                                if (dxil_spv_parsed_blob_get_entry_point_node_output(blob, k, j, &node_output_data) == DXIL_SPV_SUCCESS)
                                    vkd3d_shader_dxil_dup_node_output(&new_entry, &node_output_data);
                    }

                    if (!vkd3d_array_reserve((void**)entry_points, entry_point_size,
                            *entry_point_count + 1, sizeof(new_entry)))
                    {
                        ret = VKD3D_ERROR_OUT_OF_MEMORY;
                        goto end;
                    }
                    (*entry_points)[(*entry_point_count)++] = new_entry;
                    memset(&new_entry, 0, sizeof(new_entry));
                    matched_entries++;
                }

                for (k = 0; k < func_count; k++)
                {
                    const char *mangled_func = NULL;
                    const char *demangled_func = NULL;

                    dxil_spv_parsed_blob_get_function_name(blob, k, &mangled_func);
                    dxil_spv_parsed_blob_get_function_demangled_name(blob, k, &demangled_func);
                    if (!mangled_func || !demangled_func)
                        continue;

                    if (vkd3d_dxil_is_entry_point_name(blob, count, mangled_func))
                        continue;

                    if (!vkd3d_dxil_entry_matches(mangled_func, demangled_func, ascii_entry))
                        continue;

                    matched_functions++;
                    if (!functions)
                        continue;

                    memset(&new_func, 0, sizeof(new_func));
                    new_func.identifier = identifier;
                    new_func.real_name = vkd3d_strdup(mangled_func);
                    if (!new_func.real_name)
                    {
                        ret = VKD3D_ERROR_OUT_OF_MEMORY;
                        goto end;
                    }

                    if (export_name_is_mangled)
                    {
                        new_func.plain_export = NULL;
                        new_func.mangled_export = has_rename
                                ? vkd3d_wstrdup(export_desc->Name)
                                : vkd3d_dup_entry_point(mangled_func);
                        if (!new_func.mangled_export)
                        {
                            ret = VKD3D_ERROR_OUT_OF_MEMORY;
                            goto end;
                        }
                    }
                    else
                    {
                        new_func.plain_export = vkd3d_wstrdup(export_desc->Name);
                        if (!new_func.plain_export)
                        {
                            ret = VKD3D_ERROR_OUT_OF_MEMORY;
                            goto end;
                        }

                        if (has_rename)
                        {
                            if (vkd3d_dxil_is_mangled_name(mangled_func) &&
                                    !vkd3d_shader_dxil_remangle_name(mangled_func, export_name_utf8,
                                            &new_func.mangled_export))
                            {
                                ret = VKD3D_ERROR_OUT_OF_MEMORY;
                                goto end;
                            }
                        }
                        else
                        {
                            new_func.mangled_export = vkd3d_dup_entry_point(mangled_func);
                            if (!new_func.mangled_export)
                            {
                                ret = VKD3D_ERROR_OUT_OF_MEMORY;
                                goto end;
                            }
                        }
                    }

                    if (!vkd3d_array_reserve((void **)functions, functions_size,
                            *functions_count + 1, sizeof(new_func)))
                    {
                        ret = VKD3D_ERROR_OUT_OF_MEMORY;
                        goto end;
                    }
                    (*functions)[(*functions_count)++] = new_func;
                    memset(&new_func, 0, sizeof(new_func));
                }
            }

            if (!matched_entries && !matched_functions)
            {
                ERR("Failed to resolve DXIL library export %u/%u '%s'.\n",
                        i, library_desc->NumExports, ascii_entry);
                ret = VKD3D_ERROR_INVALID_ARGUMENT;
                goto end;
            }

            vkd3d_free(name_utf8);
            name_utf8 = NULL;
            vkd3d_free(ascii_entry);
            ascii_entry = NULL;
        }
    }
    else
    {
        for (i = 0; i < count; i++)
        {
            dxil_spv_parsed_blob_get_entry_point_name(blob, i, &mangled_entry);
            dxil_spv_parsed_blob_get_entry_point_demangled_name(blob, i, &demangled_entry);
            stage = dxil_spv_parsed_blob_get_shader_stage_for_entry(blob, mangled_entry);
            if (stage == DXIL_SPV_STAGE_UNKNOWN)
            {
                ERR("Invalid shader stage for %s.\n", mangled_entry);
                ret = VKD3D_ERROR_INVALID_ARGUMENT;
                goto end;
            }

            if (!vkd3d_dxil_build_entry(&new_entry, identifier, mangled_entry, demangled_entry, stage))
            {
                ret = VKD3D_ERROR_INVALID_ARGUMENT;
                goto end;
            }

            if (stage == DXIL_SPV_STAGE_COMPUTE)
            {
                /* Parse node information as well. */
                dxil_spv_node_output_data node_output_data;
                dxil_spv_node_input_data node_input_data;
                unsigned int num_outputs;

                if (dxil_spv_parsed_blob_get_entry_point_export_index(blob, i,
                        &new_entry.export_index) != DXIL_SPV_SUCCESS)
                    new_entry.export_index = UINT32_MAX;

                if (dxil_spv_parsed_blob_get_entry_point_node_input(blob, i, &node_input_data) == DXIL_SPV_SUCCESS)
                    vkd3d_shader_dxil_dup_node_input(&new_entry, &node_input_data);

                if (dxil_spv_parsed_blob_get_entry_point_num_node_outputs(blob, i, &num_outputs) == DXIL_SPV_SUCCESS)
                    for (j = 0; j < num_outputs; j++)
                        if (dxil_spv_parsed_blob_get_entry_point_node_output(blob, i, j, &node_output_data) == DXIL_SPV_SUCCESS)
                            vkd3d_shader_dxil_dup_node_output(&new_entry, &node_output_data);
            }

            if (!vkd3d_array_reserve((void**)entry_points, entry_point_size,
                    *entry_point_count + 1, sizeof(new_entry)))
            {
                ret = VKD3D_ERROR_OUT_OF_MEMORY;
                goto end;
            }
            (*entry_points)[(*entry_point_count)++] = new_entry;
            memset(&new_entry, 0, sizeof(new_entry));
        }

        if (functions && func_count)
        {
            for (i = 0; i < func_count; i++)
            {
                const char *mangled_func = NULL;
                const char *demangled_func = NULL;

                dxil_spv_parsed_blob_get_function_name(blob, i, &mangled_func);
                dxil_spv_parsed_blob_get_function_demangled_name(blob, i, &demangled_func);
                if (!mangled_func || !demangled_func)
                    continue;

                if (vkd3d_dxil_is_entry_point_name(blob, count, mangled_func))
                    continue;

                memset(&new_func, 0, sizeof(new_func));
                new_func.identifier = identifier;
                new_func.real_name = vkd3d_strdup(mangled_func);
                new_func.mangled_export = vkd3d_dup_entry_point(mangled_func);
                new_func.plain_export = vkd3d_dup_entry_point(demangled_func);
                if (!new_func.real_name || !new_func.mangled_export || !new_func.plain_export)
                {
                    ret = VKD3D_ERROR_OUT_OF_MEMORY;
                    goto end;
                }

                if (!vkd3d_array_reserve((void **)functions, functions_size,
                        *functions_count + 1, sizeof(new_func)))
                {
                    ret = VKD3D_ERROR_OUT_OF_MEMORY;
                    goto end;
                }
                (*functions)[(*functions_count)++] = new_func;
                memset(&new_func, 0, sizeof(new_func));
            }
        }

        if (rdat_count)
        {
            /* All subobjects are also exported. */
            if (!vkd3d_array_reserve((void**)subobjects, subobjects_size,
                    *subobjects_count + rdat_count, sizeof(**subobjects)))
            {
                ret = VKD3D_ERROR_OUT_OF_MEMORY;
                goto end;
            }

            for (i = 0; i < rdat_count; i++)
            {
                dxil_spv_parsed_blob_get_rdat_subobject(blob, i, &sub);
                subobject = &(*subobjects)[*subobjects_count];
                if (!vkd3d_shader_dxil_copy_subobject(identifier, subobject, &sub))
                {
                    ret = VKD3D_ERROR_OUT_OF_MEMORY;
                    goto end;
                }
                *subobjects_count += 1;
            }
        }
    }

end:
    vkd3d_free(name_utf8);
    vkd3d_free(ascii_entry);
    vkd3d_free(new_func.mangled_export);
    vkd3d_free(new_func.plain_export);
    vkd3d_free(new_func.real_name);
    vkd3d_free(new_entry.mangled_entry_point);
    vkd3d_free(new_entry.plain_entry_point);
    vkd3d_free(new_entry.real_entry_point);
    vkd3d_free(new_entry.debug_entry_point);
    vkd3d_shader_dxil_free_node_meta(&new_entry);
    if (blob)
        dxil_spv_parsed_blob_free(blob);
    dxil_spv_end_thread_allocator_context();
    return ret;
}

int vkd3d_shader_dxil_append_library_entry_points_and_subobjects(
        const D3D12_DXIL_LIBRARY_DESC *library_desc,
        unsigned int identifier,
        struct vkd3d_shader_library_entry_point **entry_points,
        size_t *entry_point_size, size_t *entry_point_count,
        struct vkd3d_shader_library_subobject **subobjects,
        size_t *subobjects_size, size_t *subobjects_count)
{
    return vkd3d_shader_dxil_append_library_entry_points_and_subobjects_ex(library_desc, identifier,
            entry_points, entry_point_size, entry_point_count,
            subobjects, subobjects_size, subobjects_count,
            NULL, NULL, NULL);
}

bool vkd3d_shader_supports_linear_algebra_translation(void)
{
    return dxil_spv_supports_linear_algebra_translation() == DXIL_SPV_TRUE;
}
