/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: LGPL-2.1-or-later
 *
 * amdgpu-wddm fork: the engine's copy of the private surface queries of the hosted ICD (radv_bc250_surface.h of the
 * Mesa fork, BD-430). This is not a Vulkan extension. The names, the revision and the layouts are the contract; the
 * layouts have no pointer and no padding, so they are the same for x86 and x64 (the static asserts below).
 *
 * bc250GetSurfaceEquations(physical_device, info, equations): the address equations of the device's addrlib.
 *   VK_SUCCESS, VK_INCOMPLETE (capacity smaller than count; capacity equations copied),
 *   VK_ERROR_FEATURE_NOT_PRESENT (not GFX10 or GFX10.3; count 0),
 *   VK_ERROR_INITIALIZATION_FAILED (a bad argument; nothing written).
 * bc250GetImageSurface(device, image, out): the main surface of an image as addrlib lays it out.
 *   VK_SUCCESS, VK_ERROR_FEATURE_NOT_PRESENT (an image or a device outside the query; outputs 0),
 *   VK_ERROR_INITIALIZATION_FAILED (a bad argument; nothing written).
 *
 * The engine resolves both with the embedder's vkGetInstanceProcAddr and a NULL instance (bc250_vkd3d_engine.h V16,
 * 1.12). An ICD without them gives NULL; the engine then answers E_NOTIMPL and checks nothing at create.
 */
#ifndef __VKD3D_BC250_SURFACE_H
#define __VKD3D_BC250_SURFACE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <vulkan/vulkan_core.h>

#define BC250_SURFACE_EQUATIONS_QUERY_NAME   "bc250GetSurfaceEquations"
#define BC250_IMAGE_SURFACE_QUERY_NAME       "bc250GetImageSurface"
#define BC250_IMAGE_PLANE_SURFACE_QUERY_NAME "bc250GetImagePlaneSurface"
#define BC250_SURFACE_REVISION               1u
#define BC250_SURFACE_EQUATION_BITS          20u
#define BC250_SURFACE_EQUATION_TERMS         5u
#define BC250_SURFACE_MAX_LEVELS             17u
#define BC250_SURFACE_MAX_PLANES             3u
#define BC250_SURFACE_NO_EQUATION            0xffffffffu

#define BC250_SURFACE_EQUATION_STACKED_DEPTH_SLICES 0x1u

#define BC250_SURFACE_METADATA_DCC   0x1u
#define BC250_SURFACE_METADATA_CMASK 0x2u
#define BC250_SURFACE_METADATA_FMASK 0x4u
#define BC250_SURFACE_METADATA_HTILE 0x8u

struct bc250_surface_term
{
    uint8_t valid;
    uint8_t channel;
    uint8_t index;
    uint8_t reserved;
};

struct bc250_surface_equation
{
    uint32_t num_bits;
    uint32_t flags;
    struct bc250_surface_term terms[BC250_SURFACE_EQUATION_TERMS][BC250_SURFACE_EQUATION_BITS];
};

struct bc250_surface_equations
{
    uint32_t revision;
    uint32_t size;
    uint32_t capacity;
    uint32_t count;
};

struct bc250_surface_level
{
    uint64_t offset;
    uint64_t macro_block_offset;
    uint32_t pitch;
    uint32_t height;
    uint32_t depth;
    uint32_t mip_tail_offset;
    uint32_t mip_tail_x;
    uint32_t mip_tail_y;
    uint32_t mip_tail_z;
    uint32_t reserved;
};

struct bc250_image_surface
{
    uint32_t revision;
    uint32_t size;
    uint32_t swizzle_mode;
    uint32_t resource_type;
    uint32_t bpe;
    uint32_t element_width;
    uint32_t element_height;
    uint32_t equation_index;
    uint32_t tile_swizzle;
    uint32_t block_width;
    uint32_t block_height;
    uint32_t block_slices;
    uint32_t first_mip_in_tail;
    uint32_t level_count;
    uint32_t slice_count;
    uint32_t metadata;
    uint64_t surface_size;
    uint64_t slice_size;
    uint64_t surface_offset;
    struct bc250_surface_level levels[BC250_SURFACE_MAX_LEVELS];
};

#define BC250_SURFACE_STATIC_ASSERT(name, e) typedef char BC250_SURFACE_STATIC_ASSERT_##name[(e) ? 1 : -1]
BC250_SURFACE_STATIC_ASSERT(term, sizeof(struct bc250_surface_term) == 4);
BC250_SURFACE_STATIC_ASSERT(equation, sizeof(struct bc250_surface_equation) == 408);
BC250_SURFACE_STATIC_ASSERT(equations, sizeof(struct bc250_surface_equations) == 16);
BC250_SURFACE_STATIC_ASSERT(level, sizeof(struct bc250_surface_level) == 48);
BC250_SURFACE_STATIC_ASSERT(surface, offsetof(struct bc250_image_surface, surface_size) == 64
        && offsetof(struct bc250_image_surface, levels) == 88 && sizeof(struct bc250_image_surface) == 904);
#undef BC250_SURFACE_STATIC_ASSERT

typedef VkResult (VKAPI_PTR *PFN_bc250_get_surface_equations)(VkPhysicalDevice physical_device,
        struct bc250_surface_equations *info, struct bc250_surface_equation *equations);
typedef VkResult (VKAPI_PTR *PFN_bc250_get_image_surface)(VkDevice device, VkImage image,
        struct bc250_image_surface *out);
typedef VkResult (VKAPI_PTR *PFN_bc250_get_image_plane_surface)(VkDevice device, VkImage image,
        uint32_t plane, uint32_t *out_plane_count, struct bc250_image_surface *out);

/* An answer before the query: the revision and size of this contract, everything else zero. */
static inline void vkd3d_bc250_surface_init(struct bc250_image_surface *surface)
{
    memset(surface, 0, sizeof(*surface));
    surface->revision = BC250_SURFACE_REVISION;
    surface->size = sizeof(*surface);
}

/* The create-time check of rule V16 (1.12): a texture on a CPU-visible borrowed heap is the image in place, and the
 * D3D12 runtime finds its bytes with the layout the shell reported for the description, which the shell computed
 * from the surface of the description (described, from an unbound image). */
enum vkd3d_bc250_surface_check
{
    /* The image is the surface the shell described. */
    VKD3D_BC250_SURFACE_SAME,
    /* The surface of the bound image differs from the described one: the layout the runtime has is not the image's. */
    VKD3D_BC250_SURFACE_DIFFERS,
    /* The image has DCC, FMASK or HTILE: state outside the bytes the CPU sees. CMASK alone is admitted: on a
     * single-sample image it serves only fast clears, which RADV does not do in VK_IMAGE_LAYOUT_GENERAL without
     * DCC, the one layout of such an image. */
    VKD3D_BC250_SURFACE_METADATA,
};

#define VKD3D_BC250_SURFACE_REFUSED_METADATA \
        (BC250_SURFACE_METADATA_DCC | BC250_SURFACE_METADATA_FMASK | BC250_SURFACE_METADATA_HTILE)

static inline enum vkd3d_bc250_surface_check vkd3d_bc250_surface_check(const struct bc250_image_surface *described,
        const struct bc250_image_surface *bound)
{
    if (bound->metadata & VKD3D_BC250_SURFACE_REFUSED_METADATA)
        return VKD3D_BC250_SURFACE_METADATA;
    /* The structure has no padding (the static asserts above), and both answers are complete: every byte counts. */
    if (memcmp(described, bound, sizeof(*bound)))
        return VKD3D_BC250_SURFACE_DIFFERS;
    return VKD3D_BC250_SURFACE_SAME;
}

static inline enum vkd3d_bc250_surface_check vkd3d_bc250_planes_check(uint32_t described_planes,
        const struct bc250_image_surface *described, uint32_t bound_planes,
        const struct bc250_image_surface *bound)
{
    uint32_t i;

    if (!described_planes || described_planes > BC250_SURFACE_MAX_PLANES || described_planes != bound_planes)
        return VKD3D_BC250_SURFACE_DIFFERS;
    for (i = 0; i < described_planes; ++i)
    {
        if (bound[i].metadata & VKD3D_BC250_SURFACE_REFUSED_METADATA)
            return VKD3D_BC250_SURFACE_METADATA;
    }
    for (i = 0; i < described_planes; ++i)
    {
        if (memcmp(&described[i], &bound[i], sizeof(bound[i])))
            return VKD3D_BC250_SURFACE_DIFFERS;
    }
    return VKD3D_BC250_SURFACE_SAME;
}

#endif
