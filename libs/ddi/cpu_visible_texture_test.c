/* SPDX-License-Identifier: MIT
 *
 * Host test of the placement rule of a texture on a CPU-visible heap (vkd3d_cpu_visible_texture.h, engine ABI V16 of
 * bc250_vkd3d_engine.h). No GPU, no device. Prints PASSED or FAILED and returns 0 or 1.
 *
 * The GPU half of V16 needs an adapter whose optimal images accept a host-visible memory type (RADV does, the
 * NVIDIA driver does not): amdgpu_wddm_vkd3d_engine_test.exe --cpu-visible-textures.
 */

#include <stdio.h>

#include "vkd3d_cpu_visible_texture.h"

static unsigned int failures;

#define CHECK(x) do { if (!(x)) { ++failures; printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); } } while (0)

int main(void)
{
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
