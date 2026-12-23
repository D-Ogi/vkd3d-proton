/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: LGPL-2.1-or-later
 *
 * Host test of the placement rule of a texture on a CPU-visible heap (vkd3d_cpu_visible_texture.h, engine ABI V16 of
 * bc250_vkd3d_engine.h). No GPU, no device. Prints PASSED or FAILED and returns 0 or 1.
 *
 * The GPU half of V16 needs an adapter whose optimal images accept a host-visible memory type (RADV does, the
 * NVIDIA driver does not): amdgpu_wddm_vkd3d_engine_test.exe --cpu-visible-textures.
 */

#include <stdio.h>

#include "vkd3d_bc250_surface.h"
#include "vkd3d_cpu_visible_texture.h"

static unsigned int failures;

#define CHECK(x) do { if (!(x)) { ++failures; printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); } } while (0)

/* A 2D surface of 3 levels in a 64 KiB mode with a mip tail, as bc250GetImageSurface gives it. */
static struct bc250_image_surface surface_fixture(void)
{
    struct bc250_image_surface s;
    unsigned int i;

    memset(&s, 0, sizeof(s));
    s.revision = BC250_SURFACE_REVISION;
    s.size = sizeof(s);
    s.swizzle_mode = 27;
    s.resource_type = 1;
    s.bpe = 4;
    s.element_width = 1;
    s.element_height = 1;
    s.equation_index = 12;
    s.block_width = 128;
    s.block_height = 128;
    s.block_slices = 1;
    s.first_mip_in_tail = 2;
    s.level_count = 3;
    s.slice_count = 1;
    s.surface_size = 0x30000;
    s.slice_size = 0x30000;
    for (i = 0; i < s.level_count; ++i)
    {
        s.levels[i].pitch = 256 >> i;
        s.levels[i].height = 256 >> i;
        s.levels[i].depth = 1;
        s.levels[i].macro_block_offset = i < 2 ? 0x10000 * i : 0x20000;
    }
    s.levels[2].mip_tail_x = 64;
    return s;
}

/* The create-time check of V16 1.12: the bound image must be the described surface and hold no metadata that keeps
 * state outside its bytes. */
static void surface_check(void)
{
    const struct bc250_image_surface described = surface_fixture();
    struct bc250_image_surface bound;

    bound = described;
    CHECK(vkd3d_bc250_surface_check(&described, &bound) == VKD3D_BC250_SURFACE_SAME);

    /* CMASK alone: fast clears only, none in VK_IMAGE_LAYOUT_GENERAL without DCC. The described surface has it too,
     * from the same create info. */
    {
        struct bc250_image_surface with_cmask = described;
        with_cmask.metadata = BC250_SURFACE_METADATA_CMASK;
        bound = with_cmask;
        CHECK(vkd3d_bc250_surface_check(&with_cmask, &bound) == VKD3D_BC250_SURFACE_SAME);
    }

    bound = described;
    bound.metadata = BC250_SURFACE_METADATA_DCC;
    CHECK(vkd3d_bc250_surface_check(&described, &bound) == VKD3D_BC250_SURFACE_METADATA);
    bound.metadata = BC250_SURFACE_METADATA_FMASK;
    CHECK(vkd3d_bc250_surface_check(&described, &bound) == VKD3D_BC250_SURFACE_METADATA);
    bound.metadata = BC250_SURFACE_METADATA_HTILE;
    CHECK(vkd3d_bc250_surface_check(&described, &bound) == VKD3D_BC250_SURFACE_METADATA);
    /* Metadata wins over a difference: the reason is the state outside the bytes. */
    bound.metadata = BC250_SURFACE_METADATA_DCC | BC250_SURFACE_METADATA_CMASK;
    bound.swizzle_mode = 25;
    CHECK(vkd3d_bc250_surface_check(&described, &bound) == VKD3D_BC250_SURFACE_METADATA);

    /* Every field counts: a mode, an XOR, a place, one level's value. */
    bound = described;
    bound.swizzle_mode = 25;
    CHECK(vkd3d_bc250_surface_check(&described, &bound) == VKD3D_BC250_SURFACE_DIFFERS);
    bound = described;
    bound.tile_swizzle = 1;
    CHECK(vkd3d_bc250_surface_check(&described, &bound) == VKD3D_BC250_SURFACE_DIFFERS);
    bound = described;
    bound.surface_offset = 0x100;
    CHECK(vkd3d_bc250_surface_check(&described, &bound) == VKD3D_BC250_SURFACE_DIFFERS);
    bound = described;
    bound.levels[1].pitch = 192;
    CHECK(vkd3d_bc250_surface_check(&described, &bound) == VKD3D_BC250_SURFACE_DIFFERS);
    bound = described;
    bound.levels[2].mip_tail_x = 0;
    CHECK(vkd3d_bc250_surface_check(&described, &bound) == VKD3D_BC250_SURFACE_DIFFERS);
    bound = described;
    bound.metadata = BC250_SURFACE_METADATA_CMASK;
    CHECK(vkd3d_bc250_surface_check(&described, &bound) == VKD3D_BC250_SURFACE_DIFFERS);
}

static void planar_surface_check(void)
{
    struct bc250_image_surface described[BC250_SURFACE_MAX_PLANES];
    struct bc250_image_surface bound[BC250_SURFACE_MAX_PLANES];

    /* 2-plane NV12 fixture: plane 0 (Y, 1 bpe at offset 0) + plane 1 (UV, 2 bpe at offset 0x40000). */
    described[0] = surface_fixture();
    described[0].bpe = 1;
    described[0].surface_offset = 0;
    described[1] = surface_fixture();
    described[1].bpe = 2;
    described[1].equation_index = 14;
    described[1].surface_offset = 0x40000;
    described[2] = surface_fixture();
    described[2].bpe = 1;
    described[2].surface_offset = 0x80000;

    memcpy(bound, described, sizeof(bound));
    CHECK(vkd3d_bc250_planes_check(1, described, 1, bound) == VKD3D_BC250_SURFACE_SAME);
    CHECK(vkd3d_bc250_planes_check(2, described, 2, bound) == VKD3D_BC250_SURFACE_SAME);
    CHECK(vkd3d_bc250_planes_check(3, described, 3, bound) == VKD3D_BC250_SURFACE_SAME);

    /* Plane count mismatches and out-of-range counts fail closed. */
    CHECK(vkd3d_bc250_planes_check(0, described, 0, bound) == VKD3D_BC250_SURFACE_DIFFERS);
    CHECK(vkd3d_bc250_planes_check(4, described, 4, bound) == VKD3D_BC250_SURFACE_DIFFERS);
    CHECK(vkd3d_bc250_planes_check(2, described, 1, bound) == VKD3D_BC250_SURFACE_DIFFERS);
    CHECK(vkd3d_bc250_planes_check(1, described, 2, bound) == VKD3D_BC250_SURFACE_DIFFERS);

    /* Plane 1 difference (offset, equation, tile_swizzle, pitch) fails closed. */
    memcpy(bound, described, sizeof(bound));
    bound[1].surface_offset += 0x10000;
    CHECK(vkd3d_bc250_planes_check(2, described, 2, bound) == VKD3D_BC250_SURFACE_DIFFERS);

    memcpy(bound, described, sizeof(bound));
    bound[1].equation_index = 15;
    CHECK(vkd3d_bc250_planes_check(2, described, 2, bound) == VKD3D_BC250_SURFACE_DIFFERS);

    memcpy(bound, described, sizeof(bound));
    bound[1].tile_swizzle = 2;
    CHECK(vkd3d_bc250_planes_check(2, described, 2, bound) == VKD3D_BC250_SURFACE_DIFFERS);

    memcpy(bound, described, sizeof(bound));
    bound[1].levels[0].pitch += 64;
    CHECK(vkd3d_bc250_planes_check(2, described, 2, bound) == VKD3D_BC250_SURFACE_DIFFERS);

    /* Plane 1 refused metadata (DCC/FMASK/HTILE) wins over plane 0 difference. */
    memcpy(bound, described, sizeof(bound));
    bound[0].swizzle_mode = 25;
    bound[1].metadata = BC250_SURFACE_METADATA_DCC;
    CHECK(vkd3d_bc250_planes_check(2, described, 2, bound) == VKD3D_BC250_SURFACE_METADATA);

    memcpy(bound, described, sizeof(bound));
    bound[2].metadata = BC250_SURFACE_METADATA_HTILE;
    CHECK(vkd3d_bc250_planes_check(3, described, 3, bound) == VKD3D_BC250_SURFACE_METADATA);

    /* CMASK alone on both described and bound plane 1 is admitted. */
    {
        struct bc250_image_surface cmask_desc[BC250_SURFACE_MAX_PLANES];
        memcpy(cmask_desc, described, sizeof(cmask_desc));
        cmask_desc[1].metadata = BC250_SURFACE_METADATA_CMASK;
        memcpy(bound, cmask_desc, sizeof(bound));
        CHECK(vkd3d_bc250_planes_check(2, cmask_desc, 2, bound) == VKD3D_BC250_SURFACE_SAME);
    }
}

int main(void)
{
    surface_check();
    planar_surface_check();

    /* A heap of the engine's own keeps the upstream staging copy, whatever the texture. */
    CHECK(vkd3d_cpu_visible_texture_placement(false, 1, false) == VKD3D_CPU_VISIBLE_TEXTURE_STAGING_COPY);
    CHECK(vkd3d_cpu_visible_texture_placement(false, 4, false) == VKD3D_CPU_VISIBLE_TEXTURE_STAGING_COPY);
    CHECK(vkd3d_cpu_visible_texture_placement(false, 1, true) == VKD3D_CPU_VISIBLE_TEXTURE_STAGING_COPY);

    /* A heap over the shell's memory (V16): a single-sample colour texture is the image itself, in the heap's
     * memory; the runtime reads and writes its bytes through MapHeap. */
    CHECK(vkd3d_cpu_visible_texture_placement(true, 1, false) == VKD3D_CPU_VISIBLE_TEXTURE_IN_PLACE);
    CHECK(vkd3d_cpu_visible_texture_placement(true, 0, false) == VKD3D_CPU_VISIBLE_TEXTURE_IN_PLACE);

    /* Refused there: more than one sample (FMASK and CMASK hold state the CPU cannot read), and depth or stencil
     * (HTILE; the image create refuses it on every CPU-accessible heap as well). */
    CHECK(vkd3d_cpu_visible_texture_placement(true, 2, false) == VKD3D_CPU_VISIBLE_TEXTURE_REFUSED);
    CHECK(vkd3d_cpu_visible_texture_placement(true, 8, false) == VKD3D_CPU_VISIBLE_TEXTURE_REFUSED);
    CHECK(vkd3d_cpu_visible_texture_placement(true, 1, true) == VKD3D_CPU_VISIBLE_TEXTURE_REFUSED);

    printf("%s\n", failures ? "FAILED" : "PASSED");
    return failures ? 1 : 0;
}
