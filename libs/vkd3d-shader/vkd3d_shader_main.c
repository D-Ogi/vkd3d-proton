/*
 * Copyright 2017 Józef Kucia for CodeWeavers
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
/* Changes for Nagi (amdgpu-wddm), 2026-10-14 to 2026-12-14: Copyright (c) 2026 D-Ogi. GNU LGPL 2.1 or later, see NOTICE. */

#define VKD3D_DBG_CHANNEL VKD3D_DBG_CHANNEL_SHADER

#include "vkd3d_shader_private.h"
#include "vkd3d_string.h"
#include "vkd3d_threads.h"

#include "vkd3d_platform.h"

#include <stdio.h>
#include <inttypes.h>

#include "spirv/unified1/spirv.h"

static void vkd3d_shader_dump_blob(const char *path, vkd3d_shader_hash_t hash, const void *data, size_t size, const char *ext)
{
    char filename[1024];
    FILE *f;

    snprintf(filename, ARRAY_SIZE(filename), "%s/%016"PRIx64".%s", path, hash, ext);

    INFO("Dumping blob to %s.\n", filename);

    /* Exclusive open to avoid multiple threads spamming out the same shader module, and avoids race condition. */
    if ((f = fopen(filename, "wbx")))
    {
        if (fwrite(data, 1, size, f) != size)
            ERR("Failed to write shader to %s.\n", filename);
        if (fclose(f))
            ERR("Failed to close stream %s.\n", filename);
    }
}

static bool vkd3d_shader_replace_path(const char *filename, vkd3d_shader_hash_t hash, const void **data, size_t *size)
{
    void *buffer = NULL;
    FILE *f = NULL;
    size_t len;

    if ((f = fopen(filename, "rb")))
    {
        if (fseek(f, 0, SEEK_END) < 0)
            goto err;
        len = ftell(f);
        if (len < 16)
            goto err;
        rewind(f);
        buffer = vkd3d_malloc(len);
        if (!buffer)
            goto err;
        if (fread(buffer, 1, len, f) != len)
            goto err;
    }
    else
        goto err;

    *data = buffer;
    *size = len;
    INFO("Overriding shader hash %016"PRIx64" with alternative SPIR-V module from %s!\n", hash, filename);
    fclose(f);
    return true;

err:
    if (f)
        fclose(f);
    vkd3d_free(buffer);
    return false;
}

/* BD-167: the amdgpu-wddm release flavour (meson -Damdgpu-wddm-release=true) has no shader override or dump
 * directory. The variable names are compiled out, not ignored, so both lookups answer "not set" there. */
static bool vkd3d_shader_override_path(char *path, size_t size)
{
#ifdef AMDGPU_WDDM_LAB_FLAVOUR
    return vkd3d_get_env_var("VKD3D_SHADER_OVERRIDE", path, size);
#else
    (void)path;
    (void)size;
    return false;
#endif
}

static bool vkd3d_shader_dump_path(char *path, size_t size)
{
#ifdef AMDGPU_WDDM_LAB_FLAVOUR
    return vkd3d_get_env_var("VKD3D_SHADER_DUMP_PATH", path, size);
#else
    (void)path;
    (void)size;
    return false;
#endif
}

bool vkd3d_shader_replace(vkd3d_shader_hash_t hash, const void **data, size_t *size)
{
    static bool enabled = true;
    char path[VKD3D_PATH_MAX];
    char filename[1024];

    if (!enabled)
        return false;

    if (!vkd3d_shader_override_path(path, sizeof(path)))
    {
        enabled = false;
        return false;
    }

    snprintf(filename, ARRAY_SIZE(filename), "%s/%016"PRIx64".spv", path, hash);
    return vkd3d_shader_replace_path(filename, hash, data, size);
}

bool vkd3d_shader_replace_export(vkd3d_shader_hash_t hash, const void **data, size_t *size, const char *export)
{
    static bool enabled = true;
    char path[VKD3D_PATH_MAX];
    char filename[1024];

    if (!enabled)
        return false;

    if (!vkd3d_shader_override_path(path, sizeof(path)))
    {
        enabled = false;
        return false;
    }

    snprintf(filename, ARRAY_SIZE(filename), "%s/%016"PRIx64".lib.%s.spv", path, hash, export);
    return vkd3d_shader_replace_path(filename, hash, data, size);
}

void vkd3d_shader_dump_shader(vkd3d_shader_hash_t hash, const struct vkd3d_shader_code *shader, const char *ext)
{
    static bool enabled = true;
    char path[VKD3D_PATH_MAX];

    if (!enabled)
        return;

    if (!vkd3d_shader_dump_path(path, sizeof(path)))
    {
        enabled = false;
        return;
    }

    vkd3d_shader_dump_blob(path, hash, shader->code, shader->size, ext);
}

void vkd3d_shader_dump_spirv_shader(vkd3d_shader_hash_t hash, const struct vkd3d_shader_code *shader)
{
    static bool enabled = true;
    char path[VKD3D_PATH_MAX];

    if (!enabled)
        return;

    if (!vkd3d_shader_dump_path(path, sizeof(path)))
    {
        enabled = false;
        return;
    }

    vkd3d_shader_dump_blob(path, hash, shader->code, shader->size, "spv");
}

void vkd3d_shader_dump_spirv_shader_export(vkd3d_shader_hash_t hash, const struct vkd3d_shader_code *shader,
        const char *export)
{
    static bool enabled = true;
    char path[VKD3D_PATH_MAX];
    char tag[1024];

    if (!enabled)
        return;

    if (!vkd3d_shader_dump_path(path, sizeof(path)))
    {
        enabled = false;
        return;
    }

    snprintf(tag, sizeof(tag), "lib.%s.spv", export);
    vkd3d_shader_dump_blob(path, hash, shader->code, shader->size, tag);
}

static int vkd3d_shader_validate_compile_args(const struct vkd3d_shader_compile_arguments *compile_args)
{
    if (!compile_args)
        return VKD3D_OK;

    switch (compile_args->target)
    {
        case VKD3D_SHADER_TARGET_SPIRV_VULKAN_1_0:
            break;
        default:
            WARN("Invalid shader target %#x.\n", compile_args->target);
            return VKD3D_ERROR_INVALID_ARGUMENT;
    }

    return VKD3D_OK;
}

int vkd3d_shader_compile_dxbc(const struct vkd3d_shader_code *dxbc,
        struct vkd3d_shader_code *spirv,
        struct vkd3d_shader_code_debug *spirv_debug,
        unsigned int compiler_options,
        const struct vkd3d_shader_interface_info *shader_interface_info,
        const struct vkd3d_shader_compile_arguments *compile_args)
{
    bool is_dxil;
    int ret;

    TRACE("dxbc {%p, %zu}, spirv %p, compiler_options %#x, shader_interface_info %p, compile_args %p.\n",
            dxbc->code, dxbc->size, spirv, compiler_options, shader_interface_info, compile_args);

    if ((ret = vkd3d_shader_validate_compile_args(compile_args)) < 0)
        return ret;

    is_dxil = shader_is_dxil(dxbc->code, dxbc->size);
    /* Shader models 4 through 6.x are handled externally through dxil-spirv. */
    spirv->meta.hash = 0;
    return vkd3d_shader_compile_dxil(dxbc, spirv, spirv_debug, shader_interface_info, compile_args, is_dxil);
}

void vkd3d_shader_free_shader_code(struct vkd3d_shader_code *shader_code)
{
    if (!shader_code)
        return;

    vkd3d_free((void *)shader_code->code);
}

void vkd3d_shader_free_shader_code_debug(struct vkd3d_shader_code_debug *shader_code)
{
    if (!shader_code)
        return;

    vkd3d_free((void *)shader_code->debug_entry_point_name);
}

static void vkd3d_shader_free_root_signature_v_1_0(struct vkd3d_root_signature_desc *root_signature)
{
    unsigned int i;

    for (i = 0; i < root_signature->parameter_count; ++i)
    {
        const struct vkd3d_root_parameter *parameter = &root_signature->parameters[i];

        if (parameter->parameter_type == VKD3D_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE)
            vkd3d_free((void *)parameter->descriptor_table.descriptor_ranges);
    }
    vkd3d_free((void *)root_signature->parameters);
    vkd3d_free((void *)root_signature->static_samplers);

    memset(root_signature, 0, sizeof(*root_signature));
}

static void vkd3d_shader_free_root_signature_v_1_1(struct vkd3d_root_signature_desc1 *root_signature)
{
    unsigned int i;

    for (i = 0; i < root_signature->parameter_count; ++i)
    {
        const struct vkd3d_root_parameter1 *parameter = &root_signature->parameters[i];

        if (parameter->parameter_type == VKD3D_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE)
            vkd3d_free((void *)parameter->descriptor_table.descriptor_ranges);
    }
    vkd3d_free((void *)root_signature->parameters);
    vkd3d_free((void *)root_signature->static_samplers);

    memset(root_signature, 0, sizeof(*root_signature));
}

static void vkd3d_shader_free_root_signature_v_1_2(struct vkd3d_root_signature_desc2 *root_signature)
{
    unsigned int i;

    for (i = 0; i < root_signature->parameter_count; ++i)
    {
        const struct vkd3d_root_parameter1 *parameter = &root_signature->parameters[i];

        if (parameter->parameter_type == VKD3D_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE)
            vkd3d_free((void *)parameter->descriptor_table.descriptor_ranges);
    }
    vkd3d_free((void *)root_signature->parameters);
    vkd3d_free((void *)root_signature->static_samplers);

    memset(root_signature, 0, sizeof(*root_signature));
}

void vkd3d_shader_free_root_signature(struct vkd3d_versioned_root_signature_desc *desc)
{
    if (desc->version == VKD3D_ROOT_SIGNATURE_VERSION_1_0)
    {
        vkd3d_shader_free_root_signature_v_1_0(&desc->v_1_0);
    }
    else if (desc->version == VKD3D_ROOT_SIGNATURE_VERSION_1_1)
    {
        vkd3d_shader_free_root_signature_v_1_1(&desc->v_1_1);
    }
    else if (desc->version == VKD3D_ROOT_SIGNATURE_VERSION_1_2)
    {
        vkd3d_shader_free_root_signature_v_1_2(&desc->v_1_2);
    }
    else if (desc->version)
    {
        FIXME("Unknown version %#x.\n", desc->version);
        return;
    }

    desc->version = 0;
}

int vkd3d_shader_parse_input_signature(const struct vkd3d_shader_code *dxbc,
        struct vkd3d_shader_signature *signature)
{
    TRACE("dxbc {%p, %zu}, signature %p.\n", dxbc->code, dxbc->size, signature);

    return shader_parse_input_signature(dxbc->code, dxbc->size, signature);
}

int vkd3d_shader_parse_output_signature(const struct vkd3d_shader_code *dxbc,
        struct vkd3d_shader_signature *signature)
{
    TRACE("dxbc {%p, %zu}, signature %p.\n", dxbc->code, dxbc->size, signature);

    return shader_parse_output_signature(dxbc->code, dxbc->size, signature);
}

int vkd3d_shader_parse_patch_constant_signature(const struct vkd3d_shader_code *dxbc,
        struct vkd3d_shader_signature *signature)
{
    TRACE("dxbc {%p, %zu}, signature %p.\n", dxbc->code, dxbc->size, signature);

    return shader_parse_patch_constant_signature(dxbc->code, dxbc->size, signature);
}

struct vkd3d_shader_signature_element *vkd3d_shader_find_signature_element(
        const struct vkd3d_shader_signature *signature, const char *semantic_name,
        unsigned int semantic_index, unsigned int stream_index)
{
    struct vkd3d_shader_signature_element *e;
    unsigned int i;

    TRACE("signature %p, semantic_name %s, semantic_index %u, stream_index %u.\n",
            signature, debugstr_a(semantic_name), semantic_index, stream_index);

    e = signature->elements;
    for (i = 0; i < signature->element_count; ++i)
    {
        if (!ascii_strcasecmp(e[i].semantic_name, semantic_name)
                && e[i].semantic_index == semantic_index
                && e[i].stream_index == stream_index)
            return &e[i];
    }

    return NULL;
}

void vkd3d_shader_free_shader_signature(struct vkd3d_shader_signature *signature)
{
    TRACE("signature %p.\n", signature);

    vkd3d_free(signature->elements);
    signature->elements = NULL;
}

vkd3d_shader_hash_t vkd3d_shader_hash(const struct vkd3d_shader_code *shader)
{
    vkd3d_shader_hash_t h = hash_fnv1_init();
    const uint8_t *code = shader->code;
    size_t i, n;

    for (i = 0, n = shader->size; i < n; i++)
        h = hash_fnv1_iterate_u8(h, code[i]);

    return h;
}

struct vkd3d_shader_quirk_entry
{
    vkd3d_shader_hash_t lo;
    vkd3d_shader_hash_t hi;
    vkd3d_shader_quirks_t quirks;
};

static struct vkd3d_shader_quirk_entry *vkd3d_shader_quirk_entries;
size_t vkd3d_shader_quirk_entry_count;

/* amdgpu-wddm fork: built-in per-shader quirks for every application. Any game can load the library that these
 * shaders come from, so the table is keyed by shader hash only, not by executable name.
 *
 * AMD FSR 4.1.2, RDNA 2 model of the upscaler DLL. Each conv pass (the prepass and pass1 to pass12) is followed by
 * a _post pass that zeroes the border of the same tensor in the same scratch buffer. The DLL records no UAV barrier
 * between the two dispatches; it records one only after each _post pass. In the shader set with 4K maximum tensor
 * sizes, the conv threads exit only past the compiled maximum, not past the actual size. At 1920-wide outputs
 * taller than 1080, the spare threads of the quarter and eighth resolution passes store into the border columns
 * that the _post pass zeroes. The two writes are not ordered, so the padding that the next conv pass reads changes
 * from run to run and gives a band at the right edge of the image. A barrier after each conv pass orders the
 * writes. Both compiled shader sets are listed: the 1080p set does not overlap today, but has the same missing
 * barrier.
 *
 * The key is vkd3d_shader_hash() of the DXIL part alone (its payload, without the part header), not of the whole
 * container. On the installed D3D12 route the DDI gives the driver only the DXIL part, and the D3D12 shell writes a
 * new container around it (engine-ddi shader-container, BuildContainer): other parts, another checksum, so another
 * vkd3d_shader_hash() of the container. The DXIL part is the same bytes in the DLL's container and in the rebuilt
 * one, so this key matches on both routes. The DXIL part hashes of these 26 passes select no other shader of the
 * DLL. */
static const struct vkd3d_shader_builtin_quirk
{
    vkd3d_shader_hash_t dxil_part_hash;
    vkd3d_shader_quirks_t quirks;
} vkd3d_shader_fsr4_post_barrier_hashes[] = {
    /* Shader set with 4K maximum tensor sizes. */
    { 0x0a2cf36e9a267dbcull, VKD3D_SHADER_QUIRK_FORCE_COMPUTE_BARRIER }, /* prepass */
    { 0xf6a627fe621f2ecaull, VKD3D_SHADER_QUIRK_FORCE_COMPUTE_BARRIER }, /* pass1 */
    { 0xb80be06cbf660f5full, VKD3D_SHADER_QUIRK_FORCE_COMPUTE_BARRIER }, /* pass2 */
    { 0xac8621a7509d92f5ull, VKD3D_SHADER_QUIRK_FORCE_COMPUTE_BARRIER }, /* pass3 */
    { 0x539bdf3943318ae1ull, VKD3D_SHADER_QUIRK_FORCE_COMPUTE_BARRIER }, /* pass4 */
    { 0x38e117464cb90a26ull, VKD3D_SHADER_QUIRK_FORCE_COMPUTE_BARRIER }, /* pass5 */
    { 0x856803dfb52462b8ull, VKD3D_SHADER_QUIRK_FORCE_COMPUTE_BARRIER }, /* pass6 */
    { 0xc98e37733b65770dull, VKD3D_SHADER_QUIRK_FORCE_COMPUTE_BARRIER }, /* pass7 */
    { 0xf6b6ff1f520da32cull, VKD3D_SHADER_QUIRK_FORCE_COMPUTE_BARRIER }, /* pass8 */
    { 0xe08e83c7aa16ff62ull, VKD3D_SHADER_QUIRK_FORCE_COMPUTE_BARRIER }, /* pass9 */
    { 0x3e8dab2e67c83f6bull, VKD3D_SHADER_QUIRK_FORCE_COMPUTE_BARRIER }, /* pass10 */
    { 0xa650d84f380d5435ull, VKD3D_SHADER_QUIRK_FORCE_COMPUTE_BARRIER }, /* pass11 */
    { 0x46f48307cce37f93ull, VKD3D_SHADER_QUIRK_FORCE_COMPUTE_BARRIER }, /* pass12 */
    /* Shader set with 1080p maximum tensor sizes. */
    { 0xb41306fbe32af591ull, VKD3D_SHADER_QUIRK_FORCE_COMPUTE_BARRIER }, /* prepass */
    { 0xf583f1bcc34310d1ull, VKD3D_SHADER_QUIRK_FORCE_COMPUTE_BARRIER }, /* pass1 */
    { 0xc0532fda75f90acfull, VKD3D_SHADER_QUIRK_FORCE_COMPUTE_BARRIER }, /* pass2 */
    { 0xd26bdd22c83fa6e1ull, VKD3D_SHADER_QUIRK_FORCE_COMPUTE_BARRIER }, /* pass3 */
    { 0xd5582283674bec12ull, VKD3D_SHADER_QUIRK_FORCE_COMPUTE_BARRIER }, /* pass4 */
    { 0x2a1c8509970fcadfull, VKD3D_SHADER_QUIRK_FORCE_COMPUTE_BARRIER }, /* pass5 */
    { 0xeeceb55864a63a69ull, VKD3D_SHADER_QUIRK_FORCE_COMPUTE_BARRIER }, /* pass6 */
    { 0x7b25e192737f244bull, VKD3D_SHADER_QUIRK_FORCE_COMPUTE_BARRIER }, /* pass7 */
    { 0x3c5c88452c25177cull, VKD3D_SHADER_QUIRK_FORCE_COMPUTE_BARRIER }, /* pass8 */
    { 0x9ffa7a11946b6f2dull, VKD3D_SHADER_QUIRK_FORCE_COMPUTE_BARRIER }, /* pass9 */
    { 0x22e436abd5bbb8e4ull, VKD3D_SHADER_QUIRK_FORCE_COMPUTE_BARRIER }, /* pass10 */
    { 0xbaa8999b14c1d737ull, VKD3D_SHADER_QUIRK_FORCE_COMPUTE_BARRIER }, /* pass11 */
    { 0xc1c54a540edcfbd0ull, VKD3D_SHADER_QUIRK_FORCE_COMPUTE_BARRIER }, /* pass12 */
};

#define ENTRY(x) { #x, VKD3D_SHADER_QUIRK_ ## x }
static const struct vkd3d_shader_quirk_mapping
{
    const char *name;
    vkd3d_shader_quirks_t quirk;
} vkd3d_shader_quirk_mappings[] = {
    ENTRY(FORCE_EXPLICIT_LOD_IN_CONTROL_FLOW),
    ENTRY(FORCE_TGSM_BARRIERS),
    ENTRY(INVARIANT_POSITION),
    ENTRY(FORCE_NOCONTRACT_MATH),
    ENTRY(LIMIT_TESS_FACTORS_32),
    ENTRY(LIMIT_TESS_FACTORS_16),
    ENTRY(LIMIT_TESS_FACTORS_12),
    ENTRY(LIMIT_TESS_FACTORS_8),
    ENTRY(LIMIT_TESS_FACTORS_4),
    ENTRY(FORCE_SUBGROUP_SIZE_1),
    ENTRY(FORCE_MAX_WAVE32),
    ENTRY(FORCE_MIN16_AS_32BIT),
    ENTRY(REWRITE_GRAD_TO_BIAS),
    ENTRY(FORCE_LOOP),
    ENTRY(FORCE_COMPUTE_BARRIER),
    ENTRY(FORCE_PRE_COMPUTE_BARRIER),
    ENTRY(DESCRIPTOR_HEAP_ROBUSTNESS),
    ENTRY(FORCE_PRE_RASTERIZATION_BARRIER),
    ENTRY(FORCE_GRAPHICS_BARRIER),
    ENTRY(DISABLE_OPTIMIZATIONS),
    ENTRY(FORCE_NOCONTRACT_MATH_VS),
    ENTRY(FORCE_DEVICE_MEMORY_BARRIER_THREAD_GROUP_COHERENCY),
    ENTRY(ASSUME_BROKEN_SUB_8x8_CUBE_MIPS),
    ENTRY(FORCE_ROBUST_PHYSICAL_CBV_LOAD_FORWARDING),
    ENTRY(AGGRESSIVE_NONUNIFORM),
    ENTRY(HOIST_DERIVATIVES),
    ENTRY(FIXUP_LOOP_HEADER_UNDEF_PHIS),
    ENTRY(FORCE_MIN_WAVE32),
    ENTRY(PROMOTE_GROUP_TO_DEVICE_MEMORY_BARRIER),
    ENTRY(FORCE_GRAPHICS_BARRIER_BEFORE_RENDER_PASS),
    ENTRY(FIXUP_RSQRT_INF_NAN),
    ENTRY(ROBUST_COMPUTE_QUAD_BROADCAST),
    ENTRY(IGNORE_PRIMITIVE_SHADING_RATE),
    ENTRY(CLAMP_WAVE_SIZE_TO_THREAD_GROUP32),
    ENTRY(ENABLE_FAIR_SCHEDULING),
    ENTRY(FORCE_NONUNIFORM_RT),
    ENTRY(FORCE_GRAPHICS_BARRIER_BEFORE_DRAW),
    ENTRY(FORCE_FEEDBACK_LOOP),
    ENTRY(DEBUG_FORCE_MIN_WAVE64),
    ENTRY(FORCE_DENORM_LEGACY_FP16_CONVERSIONS),
    ENTRY(LEGACY_MEMORY_MODEL_COHERENT_IMAGES),
};
#undef ENTRY

static void vkd3d_shader_init_quirk_table(void)
{
#ifdef AMDGPU_WDDM_LAB_FLAVOUR
    struct vkd3d_shader_quirk_entry entry;
    size_t size = 0;
    char env[128];
    char *trail;
    FILE *file;
    size_t i;

    if (!vkd3d_get_env_var("VKD3D_SHADER_QUIRKS", env, sizeof(env)))
        return;

    file = fopen(env, "r");
    if (!file)
    {
        INFO("Failed to open VKD3D_SHADER_QUIRKS file \"%s\".\n", env);
        return;
    }

    while (fgets(env, sizeof(env), file))
    {
        entry.quirks = 0;
        if (!vkd3d_shader_hash_range_parse_line(env, &entry.lo, &entry.hi, &trail))
            continue;

        if (*trail == '\0')
            continue;

        for (i = 0; i < ARRAY_SIZE(vkd3d_shader_quirk_mappings); i++)
        {
            if (strcmp(trail, vkd3d_shader_quirk_mappings[i].name) == 0)
            {
                entry.quirks = vkd3d_shader_quirk_mappings[i].quirk;
                INFO("Parsed shader quirk entry: [%016"PRIx64", %016"PRIx64"] -> %s\n",
                        entry.lo, entry.hi, trail);
                break;
            }
        }

        if (i == ARRAY_SIZE(vkd3d_shader_quirk_mappings))
        {
            INFO("Parsed shader quirk entry: [%016"PRIx64", %016"PRIx64"], but no quirk for %s was found.\n",
                    entry.lo, entry.hi, trail);
            continue;
        }

        vkd3d_array_reserve((void **)&vkd3d_shader_quirk_entries, &size,
                vkd3d_shader_quirk_entry_count + 1, sizeof(*vkd3d_shader_quirk_entries));
        vkd3d_shader_quirk_entries[vkd3d_shader_quirk_entry_count++] = entry;
    }

    fclose(file);
#else
    /* BD-167: the release flavour reads no per-shader quirk file; the built-in quirks of
     * vkd3d_shader_compile_arguments_select_quirks stay. */
#endif
}

static pthread_once_t vkd3d_shader_quirk_once = PTHREAD_ONCE_INIT;

vkd3d_shader_quirks_t vkd3d_shader_compile_arguments_select_quirks(
        const struct vkd3d_shader_compile_arguments *compile_args,
        vkd3d_shader_hash_t shader_hash, const char *entry)
{
    vkd3d_shader_quirks_t quirks = 0;
    unsigned int i;

    pthread_once(&vkd3d_shader_quirk_once, vkd3d_shader_init_quirk_table);

    for (i = 0; i < vkd3d_shader_quirk_entry_count; i++)
    {
        if (vkd3d_shader_quirk_entries[i].lo <= shader_hash && vkd3d_shader_quirk_entries[i].hi >= shader_hash)
        {
            quirks |= vkd3d_shader_quirk_entries[i].quirks;
            INFO("Adding shader quirks #%"PRIx64" for hash %016"PRIx64".\n",
                    vkd3d_shader_quirk_entries[i].quirks, shader_hash);
        }
    }

    if (compile_args && compile_args->quirks)
    {
        for (i = 0; i < compile_args->quirks->num_entry_points; i++)
        {
            const char *quirk_entry = compile_args->quirks->entry_points[i].entry;
            if (compile_args->quirks->entry_points[i].shader_hash == shader_hash ||
                (entry && quirk_entry && !strcmp(entry, quirk_entry)))
            {
                return quirks | compile_args->quirks->entry_points[i].quirks | compile_args->quirks->global_quirks;
            }
        }

        return quirks | compile_args->quirks->default_quirks | compile_args->quirks->global_quirks;
    }
    else
        return quirks;
}

vkd3d_shader_quirks_t vkd3d_shader_builtin_quirks_for_dxil_part(vkd3d_shader_hash_t dxil_part_hash)
{
    vkd3d_shader_quirks_t quirks = 0;
    unsigned int i;

    for (i = 0; i < ARRAY_SIZE(vkd3d_shader_fsr4_post_barrier_hashes); i++)
    {
        if (vkd3d_shader_fsr4_post_barrier_hashes[i].dxil_part_hash == dxil_part_hash)
            quirks |= vkd3d_shader_fsr4_post_barrier_hashes[i].quirks;
    }
    return quirks;
}

bool vkd3d_shader_hash_dxil_part(const struct vkd3d_shader_code *dxbc, vkd3d_shader_hash_t *hash)
{
    struct vkd3d_shader_code part;

    memset(&part, 0, sizeof(part));
    if (!shader_find_dxil_part(dxbc->code, dxbc->size, &part))
        return false;
    *hash = vkd3d_shader_hash(&part);
    return true;
}

vkd3d_shader_quirks_t vkd3d_shader_select_builtin_quirks(const struct vkd3d_shader_code *dxbc,
        vkd3d_shader_hash_t shader_hash)
{
    vkd3d_shader_hash_t part_hash;
    vkd3d_shader_quirks_t quirks;

    if (!vkd3d_shader_hash_dxil_part(dxbc, &part_hash))
        return 0;
    if ((quirks = vkd3d_shader_builtin_quirks_for_dxil_part(part_hash)))
    {
        INFO("Adding built-in shader quirks #%"PRIx64" for hash %016"PRIx64", DXIL part %016"PRIx64".\n",
                quirks, shader_hash, part_hash);
    }
    return quirks;
}

uint64_t vkd3d_shader_get_revision(vkd3d_shader_quirks_t *aux_quirks)
{
    vkd3d_shader_quirks_t quirks = 0;
    uint64_t quirk_hash = 0;
    size_t i;

    pthread_once(&vkd3d_shader_quirk_once, vkd3d_shader_init_quirk_table);

    /* amdgpu-wddm fork: the built-in table changes the shader metadata, so it is part of the revision (and of the
     * shader interface key that holds it). Its quirks stay out of aux_quirks, which lists the quirks of the
     * VKD3D_SHADER_QUIRKS file only. */
    quirk_hash = hash_fnv1_init();
    for (i = 0; i < ARRAY_SIZE(vkd3d_shader_fsr4_post_barrier_hashes); i++)
    {
        quirk_hash = hash_fnv1_iterate_u64(quirk_hash, vkd3d_shader_fsr4_post_barrier_hashes[i].dxil_part_hash);
        quirk_hash = hash_fnv1_iterate_u64(quirk_hash, vkd3d_shader_fsr4_post_barrier_hashes[i].quirks);
    }

    if (vkd3d_shader_quirk_entry_count)
    {
        for (i = 0; i < vkd3d_shader_quirk_entry_count; i++)
        {
            quirk_hash = hash_fnv1_iterate_u64(quirk_hash, vkd3d_shader_quirk_entries[i].lo);
            quirk_hash = hash_fnv1_iterate_u64(quirk_hash, vkd3d_shader_quirk_entries[i].hi);
            quirk_hash = hash_fnv1_iterate_u64(quirk_hash, vkd3d_shader_quirk_entries[i].quirks);
            quirks |= vkd3d_shader_quirk_entries[i].quirks;
        }
    }

    /* This is meant to be bumped every time a change is made to the shader compiler.
     * Might get nuked later ...
     * It's not immediately useful for invalidating pipeline caches, since that would mostly be covered
     * by vkd3d-proton Git hash. */
    if (aux_quirks)
        *aux_quirks = quirks;

    return quirk_hash ^ 2;
}

struct vkd3d_shader_stage_io_entry *vkd3d_shader_stage_io_map_append(struct vkd3d_shader_stage_io_map *map,
        const char *semantic_name, unsigned int semantic_index)
{
    struct vkd3d_shader_stage_io_entry *e;
    char *name;

    if (vkd3d_shader_stage_io_map_find(map, semantic_name, semantic_index))
        return NULL;

    if (!(name = vkd3d_strdup(semantic_name)))
        return NULL;

    if (!vkd3d_array_reserve((void **)&map->entries, &map->entries_size,
            map->entry_count + 1, sizeof(*map->entries)))
    {
        vkd3d_free(name);
        return NULL;
    }

    e = &map->entries[map->entry_count++];
    memset(e, 0, sizeof(*e));
    e->semantic_name = name;
    e->semantic_index = semantic_index;
    return e;
}

const struct vkd3d_shader_stage_io_entry *vkd3d_shader_stage_io_map_find(const struct vkd3d_shader_stage_io_map *map,
        const char *semantic_name, unsigned int semantic_index)
{
    unsigned int i;

    for (i = 0; i < map->entry_count; i++)
    {
        struct vkd3d_shader_stage_io_entry *e = &map->entries[i];

        if (!strcmp(e->semantic_name, semantic_name) && e->semantic_index == semantic_index)
            return e;
    }

    return NULL;
}

void vkd3d_shader_stage_io_map_free(struct vkd3d_shader_stage_io_map *map)
{
    unsigned int i;

    for (i = 0; i < map->entry_count; i++)
        vkd3d_free((void *)map->entries[i].semantic_name);

    vkd3d_free(map->entries);
    memset(map, 0, sizeof(*map));
}

bool vkd3d_shader_stage_io_map_copy(struct vkd3d_shader_stage_io_map *dst,
        const struct vkd3d_shader_stage_io_map *src)
{
    struct vkd3d_shader_stage_io_map copy = {0};
    struct vkd3d_shader_stage_io_entry *entry;
    size_t i;

    if (dst == src)
        return true;

    for (i = 0; i < src->entry_count; ++i)
    {
        if (!(entry = vkd3d_shader_stage_io_map_append(&copy,
                src->entries[i].semantic_name, src->entries[i].semantic_index)))
        {
            vkd3d_shader_stage_io_map_free(&copy);
            return false;
        }
        entry->vk_location = src->entries[i].vk_location;
        entry->vk_component = src->entries[i].vk_component;
        entry->vk_flags = src->entries[i].vk_flags;
    }

    vkd3d_shader_stage_io_map_free(dst);
    *dst = copy;
    return true;
}

void vkd3d_shader_mesh_linkage_free(struct vkd3d_shader_mesh_linkage *linkage)
{
    vkd3d_shader_free_shader_signature(&linkage->vertex);
    vkd3d_shader_free_shader_signature(&linkage->primitive);
    vkd3d_shader_stage_io_map_free(&linkage->map);
    vkd3d_free((void *)linkage->representative.code);
    memset(linkage, 0, sizeof(*linkage));
}

int vkd3d_shader_mesh_linkage_prepare(const struct vkd3d_shader_code *code,
        struct vkd3d_shader_mesh_linkage *linkage)
{
    struct vkd3d_shader_mesh_linkage prepared = {0};
    void *bytes;
    int ret;

    if (!code || !code->code || !code->size || !linkage)
        return VKD3D_ERROR_INVALID_ARGUMENT;
    if (!(bytes = vkd3d_malloc(code->size)))
        return VKD3D_ERROR_OUT_OF_MEMORY;
    memcpy(bytes, code->code, code->size);
    prepared.representative = *code;
    prepared.representative.code = bytes;

    if ((ret = vkd3d_shader_parse_output_signature(&prepared.representative, &prepared.vertex)) < 0 ||
            (ret = vkd3d_shader_parse_patch_constant_signature(&prepared.representative, &prepared.primitive)) < 0 ||
            (ret = vkd3d_shader_scan_mesh_output_map(&prepared.representative, NULL, &prepared.map)) < 0)
    {
        vkd3d_shader_mesh_linkage_free(&prepared);
        return ret;
    }

    vkd3d_shader_mesh_linkage_free(linkage);
    *linkage = prepared;
    return VKD3D_OK;
}

static int vkd3d_shader_parse_root_signature_for_version(const struct vkd3d_shader_code *dxbc,
        struct vkd3d_versioned_root_signature_desc *out_desc,
        enum vkd3d_root_signature_version target_version,
        bool raw_payload,
        vkd3d_shader_hash_t *compatibility_hash)
{
    struct vkd3d_versioned_root_signature_desc desc, converted_desc;
    int ret;

    if (raw_payload)
    {
        if ((ret = vkd3d_shader_parse_root_signature_raw(dxbc->code, dxbc->size, &desc, compatibility_hash)) < 0)
        {
            WARN("Failed to parse root signature, vkd3d result %d.\n", ret);
            return ret;
        }
    }
    else
    {
        if ((ret = vkd3d_shader_parse_root_signature(dxbc, &desc, compatibility_hash)) < 0)
        {
            WARN("Failed to parse root signature, vkd3d result %d.\n", ret);
            return ret;
        }
    }

    if (desc.version == target_version)
    {
        *out_desc = desc;
    }
    else
    {
        ret = vkd3d_shader_convert_root_signature(&converted_desc, target_version, &desc);
        vkd3d_shader_free_root_signature(&desc);
        if (ret < 0)
        {
            WARN("Failed to convert from version %#x, vkd3d result %d.\n", desc.version, ret);
            return ret;
        }

        *out_desc = converted_desc;
    }

    return ret;
}

int vkd3d_shader_parse_root_signature_v_1_0(const struct vkd3d_shader_code *dxbc,
        struct vkd3d_versioned_root_signature_desc *out_desc,
        vkd3d_shader_hash_t *compatibility_hash)
{
    return vkd3d_shader_parse_root_signature_for_version(dxbc, out_desc, VKD3D_ROOT_SIGNATURE_VERSION_1_0, false,
            compatibility_hash);
}

int vkd3d_shader_parse_root_signature_v_1_2(const struct vkd3d_shader_code *dxbc,
        struct vkd3d_versioned_root_signature_desc *out_desc,
        vkd3d_shader_hash_t *compatibility_hash)
{
    return vkd3d_shader_parse_root_signature_for_version(dxbc, out_desc, VKD3D_ROOT_SIGNATURE_VERSION_1_2, false,
            compatibility_hash);
}

int vkd3d_shader_parse_root_signature_v_1_2_from_raw_payload(const struct vkd3d_shader_code *dxbc,
        struct vkd3d_versioned_root_signature_desc *out_desc,
        vkd3d_shader_hash_t *compatibility_hash)
{
    return vkd3d_shader_parse_root_signature_for_version(dxbc, out_desc, VKD3D_ROOT_SIGNATURE_VERSION_1_2, true,
            compatibility_hash);
}

vkd3d_shader_hash_t vkd3d_root_signature_v_1_2_compute_layout_compat_hash(
        const struct vkd3d_root_signature_desc2 *desc)
{
    vkd3d_shader_hash_t hash = hash_fnv1_init();
    uint32_t i;

    hash = hash_fnv1_iterate_u32(hash, desc->static_sampler_count);
    hash = hash_fnv1_iterate_u32(hash, desc->parameter_count);
    hash = hash_fnv1_iterate_u32(hash, desc->flags & D3D12_ROOT_SIGNATURE_FLAG_LOCAL_ROOT_SIGNATURE);

    for (i = 0; i < desc->parameter_count; i++)
    {
        hash = hash_fnv1_iterate_u32(hash, desc->parameters[i].parameter_type);
        if (desc->parameters[i].parameter_type == VKD3D_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS)
            hash = hash_fnv1_iterate_u32(hash, desc->parameters[i].constants.value_count);
        else
            hash = hash_fnv1_iterate_u32(hash, 0);
    }

    for (i = 0; i < desc->static_sampler_count; i++)
    {
        const struct vkd3d_static_sampler_desc1 *sampler = &desc->static_samplers[i];
        /* Ignore space / register since those don't affect VkPipelineLayout. */
        hash = hash_fnv1_iterate_u32(hash, sampler->flags);
        hash = hash_fnv1_iterate_u32(hash, sampler->shader_visibility);
        hash = hash_fnv1_iterate_u32(hash, sampler->max_anisotropy);
        hash = hash_fnv1_iterate_u32(hash, sampler->border_color);
        hash = hash_fnv1_iterate_u32(hash, sampler->comparison_func);
        hash = hash_fnv1_iterate_u32(hash, sampler->address_u);
        hash = hash_fnv1_iterate_u32(hash, sampler->address_v);
        hash = hash_fnv1_iterate_u32(hash, sampler->address_w);
        hash = hash_fnv1_iterate_u32(hash, sampler->filter);
        hash = hash_fnv1_iterate_f32(hash, sampler->min_lod);
        hash = hash_fnv1_iterate_f32(hash, sampler->max_lod);
        hash = hash_fnv1_iterate_f32(hash, sampler->mip_lod_bias);
    }

    return hash;
}

bool vkd3d_shader_hash_range_parse_line(char *line,
        vkd3d_shader_hash_t *lo, vkd3d_shader_hash_t *hi,
        char **trail)
{
    vkd3d_shader_hash_t lo_hash;
    vkd3d_shader_hash_t hi_hash;
    char *old_end_ptr;
    char *end_ptr;

    /* Look for either a single number, or lohash-hihash format. */
    if (!isalnum(*line))
        return false;
    lo_hash = strtoull(line, &end_ptr, 16);

    while (*end_ptr != '\0' && !isalnum(*end_ptr))
        end_ptr++;

    old_end_ptr = end_ptr;
    hi_hash = strtoull(end_ptr, &end_ptr, 16);

    /* If we didn't fully consume a hex number here, back up. */
    if (*end_ptr != '\0' && *end_ptr != '\n' && *end_ptr != ' ')
    {
        end_ptr = old_end_ptr;
        hi_hash = 0;
    }

    while (*end_ptr != '\0' && !isalpha(*end_ptr))
        end_ptr++;

    if (!hi_hash)
        hi_hash = lo_hash;

    *lo = lo_hash;
    *hi = hi_hash;
    *trail = end_ptr;

    if (*end_ptr != '\0')
    {
        char *stray_newline = end_ptr + (strlen(end_ptr) - 1);
        if (*stray_newline == '\n')
            *stray_newline = '\0';
    }

    return true;
}

void vkd3d_shader_extract_feature_meta(struct vkd3d_shader_code *code)
{
    SpvExecutionModel execution_model = SpvExecutionModelMax;
    size_t spirv_words = code->size / sizeof(uint32_t);
    unsigned int i, tracked_builtin_count = 0;
    vkd3d_shader_meta_flags_t meta = 0;
    const uint32_t *spirv = code->code;
    SpvExecutionMode execution_mode;
    SpvStorageClass storage_class;
    SpvCapability capability;
    SpvDecoration decoration;
    SpvBuiltIn builtin;
    size_t offset = 5;
    uint32_t var_id;

    /* This array must be large enough to hold all variable IDs that may
     * be decorated with relevant built-ins in a valid SPIR-V module */
    struct vkd3d_tracked_builtin
    {
        uint32_t var_id;
        SpvBuiltIn builtin;
    }
    tracked_builtins[4];
    uint32_t int32_type_ids[8];
    unsigned int int32_type_count = 0;
    struct vkd3d_tracked_u32_const
    {
        uint32_t id;
        uint32_t value;
    }
    tracked_consts[128];
    unsigned int tracked_const_count = 0;

    while (offset < spirv_words)
    {
        unsigned count = (spirv[offset] >> 16) & 0xffff;
        SpvOp op = spirv[offset] & 0xffff;

        if (count == 0 || offset + count > spirv_words)
            break;

        if (op == SpvOpCapability && count == 2)
        {
            capability = spirv[offset + 1];
            switch (capability)
            {
                case SpvCapabilityShaderViewportIndexLayerEXT:
                    meta |= VKD3D_SHADER_META_FLAG_USES_SHADER_VIEWPORT_INDEX_LAYER;
                    break;

                case SpvCapabilitySparseResidency:
                    meta |= VKD3D_SHADER_META_FLAG_USES_SPARSE_RESIDENCY;
                    break;

                case SpvCapabilityFragmentFullyCoveredEXT:
                    meta |= VKD3D_SHADER_META_FLAG_USES_FRAGMENT_FULLY_COVERED;
                    break;

                case SpvCapabilityInt64:
                    meta |= VKD3D_SHADER_META_FLAG_USES_INT64;
                    break;

                case SpvCapabilityStencilExportEXT:
                    meta |= VKD3D_SHADER_META_FLAG_USES_STENCIL_EXPORT;
                    break;

                case SpvCapabilityFloat64:
                    meta |= VKD3D_SHADER_META_FLAG_USES_FP64;
                    break;

                case SpvCapabilityStorageUniform16:
                case SpvCapabilityStorageUniformBufferBlock16:
                case SpvCapabilityStorageInputOutput16:
                case SpvCapabilityFloat16:
                    /* Int16 is hard requirement, and should not affect this check. */
                    meta |= VKD3D_SHADER_META_FLAG_USES_NATIVE_16BIT_OPERATIONS;
                    break;

                case SpvCapabilityInt64Atomics:
                    meta |= VKD3D_SHADER_META_FLAG_USES_INT64_ATOMICS;
                    break;

                case SpvCapabilityInt64ImageEXT:
                    meta |= VKD3D_SHADER_META_FLAG_USES_INT64_ATOMICS_IMAGE;
                    break;

                case SpvCapabilityFragmentBarycentricKHR:
                    meta |= VKD3D_SHADER_META_FLAG_USES_FRAGMENT_BARYCENTRIC;
                    break;

                case SpvCapabilitySampleRateShading:
                    meta |= VKD3D_SHADER_META_FLAG_USES_SAMPLE_RATE_SHADING;
                    break;

                case SpvCapabilityFragmentShaderPixelInterlockEXT:
                case SpvCapabilityFragmentShaderSampleInterlockEXT:
                    meta |= VKD3D_SHADER_META_FLAG_USES_RASTERIZER_ORDERED_VIEWS;
                    break;

                case SpvCapabilityGroupNonUniform:
                case SpvCapabilityGroupNonUniformVote:
                case SpvCapabilityGroupNonUniformArithmetic:
                case SpvCapabilityGroupNonUniformBallot:
                case SpvCapabilityGroupNonUniformShuffle:
                case SpvCapabilityGroupNonUniformShuffleRelative:
                case SpvCapabilityGroupNonUniformClustered:
                case SpvCapabilityGroupNonUniformQuad:
                    meta |= VKD3D_SHADER_META_FLAG_USES_SUBGROUP_OPERATIONS;
                    break;

                case SpvCapabilityCooperativeMatrixKHR:
                    meta |= VKD3D_SHADER_META_FLAG_USES_COOPERATIVE_MATRIX;
                    /* Semi-correct, since we use subgroup scope. We need this for wave size fixups. */
                    meta |= VKD3D_SHADER_META_FLAG_USES_SUBGROUP_OPERATIONS;
                    break;

                case SpvCapabilityFloat8CooperativeMatrixEXT:
                    meta |= VKD3D_SHADER_META_FLAG_USES_COOPERATIVE_MATRIX_FP8;
                    break;

                case SpvCapabilityRayQueryKHR:
                    meta |= VKD3D_SHADER_META_FLAG_USES_RAY_QUERY;
                    break;

                case SpvCapabilityRayTracingPositionFetchKHR:
                case SpvCapabilityRayQueryPositionFetchKHR:
                    meta |= VKD3D_SHADER_META_FLAG_USES_RAY_TRACING_POSITION_FETCH;
                    break;

                default:
                    break;
            }
        }
        else if (op == SpvOpEntryPoint && count >= 2)
        {
            /* Assume only one entry point per module */
            execution_model = spirv[offset + 1];
        }
        else if (op == SpvOpExecutionMode && count == 3)
        {
            execution_mode = spirv[offset + 2];
            switch (execution_mode)
            {
                case SpvExecutionModeIsolines:
                case SpvExecutionModeOutputLineStrip:
                case SpvExecutionModeOutputLinesEXT:
                    meta |= VKD3D_SHADER_META_FLAG_EMITS_LINES;
                    break;

                case SpvExecutionModeInputPoints:
                    if (execution_model == SpvExecutionModelGeometry)
                        code->meta.gs_input_topology = (uint8_t)VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
                    break;

                case SpvExecutionModeInputLines:
                    if (execution_model == SpvExecutionModelGeometry)
                        code->meta.gs_input_topology = (uint8_t)VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
                    break;

                case SpvExecutionModeInputLinesAdjacency:
                    if (execution_model == SpvExecutionModelGeometry)
                        code->meta.gs_input_topology = (uint8_t)VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY;
                    break;

                case SpvExecutionModeTriangles:
                    /* For GS, this defines the input topology since the corresponding output
                     * topology would have to be TriangleStrip instead. For TES, this actually
                     * declares the output topology. */
                    if (execution_model == SpvExecutionModelGeometry)
                        code->meta.gs_input_topology = (uint8_t)VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
                    else
                        meta |= VKD3D_SHADER_META_FLAG_EMITS_TRIANGLES;
                    break;

                case SpvExecutionModeInputTrianglesAdjacency:
                    if (execution_model == SpvExecutionModelGeometry)
                        code->meta.gs_input_topology = (uint8_t)VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY;
                    break;

                case SpvExecutionModeQuads:
                case SpvExecutionModeOutputTriangleStrip:
                case SpvExecutionModeOutputTrianglesEXT:
                    meta |= VKD3D_SHADER_META_FLAG_EMITS_TRIANGLES;
                    break;

                case SpvExecutionModeDepthGreater:
                case SpvExecutionModeDepthLess:
                case SpvExecutionModeDepthReplacing:
                case SpvExecutionModeDepthUnchanged:
                case SpvExecutionModeStencilRefReplacingEXT:
                    meta |= VKD3D_SHADER_META_FLAG_USES_DEPTH_STENCIL_WRITE;
                    break;

                case SpvExecutionModePointMode:
                    meta |= VKD3D_SHADER_META_FLAG_POINT_MODE_TESSELLATION;
                    break;

                default:
                    break;
            }
        }
        else if ((op == SpvOpDecorate && count == 4) ||
                (op == SpvOpMemberDecorate && count == 5))
        {
            unsigned int delta = op == SpvOpMemberDecorate ? 1 : 0;
            decoration = spirv[offset + delta + 2];

            if (decoration == SpvDecorationBuiltIn)
            {
                builtin = spirv[offset + delta + 3];

                if (builtin == SpvBuiltInSampleMask || builtin == SpvBuiltInViewportIndex)
                {
                    if (tracked_builtin_count < ARRAY_SIZE(tracked_builtins))
                    {
                        struct vkd3d_tracked_builtin *entry = &tracked_builtins[tracked_builtin_count++];
                        entry->var_id = spirv[offset + 1];
                        entry->builtin = builtin;
                    }
                    else
                        ERR("Too many tracked built-in variables.\n");
                }
                else if (builtin == SpvBuiltInBaryCoordSmoothAMD || builtin == SpvBuiltInBaryCoordNoPerspAMD)
                {
                    meta |= VKD3D_SHADER_META_FLAG_USES_FRAGMENT_BARYCENTRIC;
                }
            }
            else if (decoration == SpvDecorationExplicitInterpAMD)
            {
                meta |= VKD3D_SHADER_META_FLAG_USES_FRAGMENT_BARYCENTRIC;
            }
        }
        else if (op == SpvOpVariable && count >= 4)
        {
            storage_class = spirv[offset + 3];

            if (storage_class == SpvStorageClassOutput || storage_class == SpvStorageClassInput)
            {
                var_id = spirv[offset + 2];

                for (i = 0; i < tracked_builtin_count; i++)
                {
                    const struct vkd3d_tracked_builtin *entry = &tracked_builtins[i];

                    if (entry->var_id != var_id)
                        continue;

                    switch (entry->builtin)
                    {
                        case SpvBuiltInSampleMask:
                            if (storage_class == SpvStorageClassOutput)
                                meta |= VKD3D_SHADER_META_FLAG_EXPORTS_SAMPLE_MASK;
                            break;

                        case SpvBuiltInViewportIndex:
                            if (storage_class == SpvStorageClassOutput)
                                meta |= VKD3D_SHADER_META_FLAG_EXPORTS_VIEWPORT_INDEX;
                            break;

                        default:;
                    }
                }
            }
        }
        else if (op == SpvOpTypeInt && count == 4)
        {
            if (spirv[offset + 2] == 32 && int32_type_count < ARRAY_SIZE(int32_type_ids))
                int32_type_ids[int32_type_count++] = spirv[offset + 1];
        }
        else if ((op == SpvOpConstant || op == SpvOpSpecConstant) && count == 4)
        {
            uint32_t type_id = spirv[offset + 1];
            uint32_t value = spirv[offset + 3];

            /* Track only positive multiples of 16 in [16, 1024] (at most 64 distinct values).
             * Non-multiple constants can never fill the table and evict valid dimensions, while
             * any sub-16 or non-multiple dimension stays untracked and fails lookup below. */
            if (value != 0u && value <= 1024u && (value % 16u) == 0u &&
                    tracked_const_count < ARRAY_SIZE(tracked_consts))
            {
                for (i = 0; i < int32_type_count; i++)
                {
                    if (int32_type_ids[i] == type_id)
                    {
                        tracked_consts[tracked_const_count].id = spirv[offset + 2];
                        tracked_consts[tracked_const_count].value = value;
                        tracked_const_count++;
                        break;
                    }
                }
            }
        }
        else if (op == SpvOpTypeCooperativeMatrixKHR && count == 7)
        {
            uint32_t rows_id = spirv[offset + 4];
            uint32_t cols_id = spirv[offset + 5];
            uint32_t rows = 0, cols = 0;
            bool rows_ok = false, cols_ok = false;

            for (i = 0; i < tracked_const_count; i++)
            {
                if (tracked_consts[i].id == rows_id)
                {
                    rows = tracked_consts[i].value;
                    rows_ok = true;
                }
                if (tracked_consts[i].id == cols_id)
                {
                    cols = tracked_consts[i].value;
                    cols_ok = true;
                }
            }

            if (!rows_ok || !cols_ok || !rows || !cols || (rows % 16u) != 0 || (cols % 16u) != 0)
                meta |= VKD3D_SHADER_META_FLAG_USES_COOPERATIVE_MATRIX_SUB16;
        }
        else if (op == SpvOpFunction)
        {
            /* We're now declaring code, so just stop parsing, there cannot be any capability ops after this. */
            break;
        }

        offset += count;
    }

    code->meta.flags |= meta;
}
