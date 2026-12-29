/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: LGPL-2.1-or-later
 * Offline test: static POINT sampler feedback per-axis WRAP/CLAMP SPIR-V specialization and
 * PSO cache isolation. No GPU.
 *
 * Verifies on both VK_EXT_descriptor_heap and legacy descriptor set paths that compiling the exact
 * same Sampler Feedback MinMip DXIL pixel shader against root signatures differing only in static
 * sampler s0.Filter / AddressU / AddressV:
 *   - produces distinct root-signature pso_compatibility_hash (and layout_compatibility_hash on
 *     legacy) and distinct condensed pipeline cache compatibility keys across filter and address
 *     modes;
 *   - emits distinct SPIR-V for all 4 static POINT {WRAP,CLAMP}x{WRAP,CLAMP} combinations with
 *     exact per-axis Fract/FClamp ops, 0x3f7fffff upper-clamp constant, FrexpStruct == 0, and
 *     preserved OpImageQueryLod (and identical SPIR-V for MIN_MAG_POINT_MIP_LINEAR);
 *   - keeps byte-identical conservative SPIR-V for LINEAR, mixed MIN_LINEAR_MAG_MIP_POINT,
 *     ANISOTROPIC, static POINT with MIRROR/BORDER/MIRROR_ONCE, and dynamic sampler-heap tables;
 *   - rejects a cached CLAMP/CLAMP POINT PSO blob when validated against LINEAR, mixed, ANISO,
 *     MIRROR, or any other static POINT address-mode combination (E_INVALIDARG).
 */
#define VKD3D_DBG_CHANNEL VKD3D_DBG_CHANNEL_API

#include "root_signature_test_device.h"
#include "static_sampler_feedback_shaders.h"

#define SPV_MAGIC_NUMBER 0x07230203u
#define SPV_OP_EXT_INST 12u
#define SPV_OP_CONSTANT 43u
#define SPV_OP_IMAGE_QUERY_LOD 103u
#define GLSL_STD_450_FRACT 10u
#define GLSL_STD_450_FCLAMP 43u
#define GLSL_STD_450_FREXP_STRUCT 52u
#define FLOAT_BITS_ONE_MINUS_ULP 0x3f7fffffu

static VkResult VKAPI_CALL sf_test_vkCreateSampler(VkDevice device,
        const VkSamplerCreateInfo *create_info, const VkAllocationCallbacks *allocator,
        VkSampler *sampler)
{
    (void)device;
    (void)create_info;
    (void)allocator;
    *sampler = (VkSampler)(uintptr_t)rs_test_next_handle++;
    return VK_SUCCESS;
}

static void VKAPI_CALL sf_test_vkDestroySampler(VkDevice device, VkSampler sampler,
        const VkAllocationCallbacks *allocator)
{
    (void)device;
    (void)sampler;
    (void)allocator;
}

static VkResult VKAPI_CALL sf_test_vkCreateDescriptorPool(VkDevice device,
        const VkDescriptorPoolCreateInfo *create_info, const VkAllocationCallbacks *allocator,
        VkDescriptorPool *pool)
{
    (void)device;
    (void)create_info;
    (void)allocator;
    *pool = (VkDescriptorPool)(uintptr_t)rs_test_next_handle++;
    return VK_SUCCESS;
}

static void VKAPI_CALL sf_test_vkDestroyDescriptorPool(VkDevice device, VkDescriptorPool pool,
        const VkAllocationCallbacks *allocator)
{
    (void)device;
    (void)pool;
    (void)allocator;
}

static VkResult VKAPI_CALL sf_test_vkAllocateDescriptorSets(VkDevice device,
        const VkDescriptorSetAllocateInfo *alloc_info, VkDescriptorSet *sets)
{
    uint32_t i;

    (void)device;
    for (i = 0; i < alloc_info->descriptorSetCount; ++i)
        sets[i] = (VkDescriptorSet)(uintptr_t)rs_test_next_handle++;
    return VK_SUCCESS;
}

static VkResult VKAPI_CALL sf_test_vkFreeDescriptorSets(VkDevice device, VkDescriptorPool pool,
        uint32_t count, const VkDescriptorSet *sets)
{
    (void)device;
    (void)pool;
    (void)count;
    (void)sets;
    return VK_SUCCESS;
}

static struct d3d12_device *sf_test_create_device(enum rs_test_binding_model model)
{
    struct d3d12_device *device = rs_test_create_device(model);
    HRESULT hr;

    if (!device)
        return NULL;

    device->vk_procs.vkCreateSampler = sf_test_vkCreateSampler;
    device->vk_procs.vkDestroySampler = sf_test_vkDestroySampler;
    device->vk_procs.vkCreateDescriptorPool = sf_test_vkCreateDescriptorPool;
    device->vk_procs.vkDestroyDescriptorPool = sf_test_vkDestroyDescriptorPool;
    device->vk_procs.vkAllocateDescriptorSets = sf_test_vkAllocateDescriptorSets;
    device->vk_procs.vkFreeDescriptorSets = sf_test_vkFreeDescriptorSets;

    /* rs_test_create_device initializes only sampler_state.mutex; initialize the full
     * sampler state map so legacy static samplers can be created and cleaned up cleanly. */
    pthread_mutex_destroy(&device->sampler_state.mutex);
    hr = vkd3d_sampler_state_init(&device->sampler_state, device);
    CHECK(SUCCEEDED(hr), "vkd3d_sampler_state_init: hr %#x", (unsigned int)hr);
    if (FAILED(hr))
    {
        rs_test_destroy_device(device);
        return NULL;
    }

    device->device_info.properties2.properties.deviceID = 0x13fe;
    device->shader_interface_key = vkd3d_shader_get_revision(NULL);
    return device;
}

static void sf_test_destroy_device(struct d3d12_device *device)
{
    if (!device)
        return;
    vkd3d_sampler_state_cleanup(&device->sampler_state, device);
    pthread_mutex_init(&device->sampler_state.mutex, NULL);
    rs_test_destroy_device(device);
}

static HRESULT create_sf_root_signature(struct d3d12_device *device, bool dynamic_sampler,
        D3D12_FILTER filter, D3D12_TEXTURE_ADDRESS_MODE address_u, D3D12_TEXTURE_ADDRESS_MODE address_v,
        UINT max_anisotropy, struct d3d12_root_signature **out_rs)
{
    D3D12_DESCRIPTOR_RANGE1 srv_range = {
        D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0, 0,
        D3D12_DESCRIPTOR_RANGE_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE, 0,
    };
    D3D12_DESCRIPTOR_RANGE1 uav_range = {
        D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 0, 0,
        D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE, 0,
    };
    D3D12_DESCRIPTOR_RANGE1 samp_range = {
        D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER, 1, 0, 0,
        D3D12_DESCRIPTOR_RANGE_FLAG_NONE, 0,
    };
    D3D12_ROOT_PARAMETER1 params[4];
    D3D12_STATIC_SAMPLER_DESC static_sampler;
    D3D12_ROOT_SIGNATURE_DESC1 desc;

    memset(params, 0, sizeof(params));
    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    params[0].DescriptorTable.NumDescriptorRanges = 1;
    params[0].DescriptorTable.pDescriptorRanges = &srv_range;
    params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    params[1].DescriptorTable.NumDescriptorRanges = 1;
    params[1].DescriptorTable.pDescriptorRanges = &uav_range;
    params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    params[2].Constants.ShaderRegister = 0;
    params[2].Constants.RegisterSpace = 0;
    params[2].Constants.Num32BitValues = 4;
    params[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_VERTEX;

    params[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    params[3].DescriptorTable.NumDescriptorRanges = 1;
    params[3].DescriptorTable.pDescriptorRanges = &samp_range;
    params[3].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    memset(&static_sampler, 0, sizeof(static_sampler));
    static_sampler.Filter = filter;
    static_sampler.AddressU = address_u;
    static_sampler.AddressV = address_v;
    static_sampler.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    static_sampler.MipLODBias = 0.0f;
    static_sampler.MaxAnisotropy = max_anisotropy;
    static_sampler.ComparisonFunc = D3D12_COMPARISON_FUNC_NEVER;
    static_sampler.BorderColor = D3D12_STATIC_BORDER_COLOR_TRANSPARENT_BLACK;
    static_sampler.MinLOD = 0.0f;
    static_sampler.MaxLOD = D3D12_FLOAT32_MAX;
    static_sampler.ShaderRegister = 0;
    static_sampler.RegisterSpace = 0;
    static_sampler.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    memset(&desc, 0, sizeof(desc));
    desc.NumParameters = dynamic_sampler ? 4u : 3u;
    desc.pParameters = params;
    desc.NumStaticSamplers = dynamic_sampler ? 0u : 1u;
    desc.pStaticSamplers = dynamic_sampler ? NULL : &static_sampler;
    desc.Flags = D3D12_ROOT_SIGNATURE_FLAG_NONE;

    return rs_test_create_root_signature(device, &desc, out_rs);
}

struct sf_spirv_stats
{
    uint64_t hash;
    size_t size;
    unsigned int frexp_struct_count;
    unsigned int fract_count;
    unsigned int fclamp_count;
    unsigned int image_query_lod_count;
    unsigned int fract_clamp_const_count;
};

static bool compile_sf_ps(struct d3d12_device *device, const struct d3d12_root_signature *rs,
        const char *label, struct vkd3d_shader_code *out_spirv, struct sf_spirv_stats *stats)
{
    static const enum vkd3d_shader_target_extension extensions[] = {
        VKD3D_SHADER_TARGET_EXTENSION_SCALAR_BLOCK_LAYOUT,
        VKD3D_SHADER_TARGET_EXTENSION_SPV_EXT_DEMOTE_TO_HELPER_INVOCATION,
    };
    struct vkd3d_shader_interface_info shader_interface;
    struct vkd3d_shader_compile_arguments arguments;
    struct vkd3d_shader_code dxbc;
    const uint32_t *words;
    size_t word_count, i;
    int ret;

    memset(out_spirv, 0, sizeof(*out_spirv));
    memset(stats, 0, sizeof(*stats));

    memset(&shader_interface, 0, sizeof(shader_interface));
    shader_interface.flags = d3d12_root_signature_get_shader_interface_flags(rs, VKD3D_PIPELINE_TYPE_GRAPHICS);
    shader_interface.min_ssbo_alignment = d3d12_device_get_ssbo_alignment(device);
    shader_interface.ssbo_robustness_size_alignment =
            device->device_info.robustness2_properties.robustStorageBufferAccessSizeAlignment;
    shader_interface.descriptor_tables.offset = rs->descriptor_table_offset;
    shader_interface.descriptor_tables.count = rs->descriptor_table_count;
    shader_interface.bindings = rs->bindings;
    shader_interface.binding_count = rs->binding_count;
    shader_interface.push_constant_buffers = rs->root_constants;
    shader_interface.push_constant_buffer_count = rs->root_constant_count;
    shader_interface.root_parameter_mappings = rs->root_parameter_mappings;
    shader_interface.root_parameter_mapping_count = rs->root_parameter_mappings_count;
    shader_interface.push_constant_ubo_binding = &rs->push_constant_ubo_binding;
    shader_interface.offset_buffer_binding = &rs->offset_buffer_binding;
    shader_interface.stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    shader_interface.descriptor_size_cbv_srv_uav = d3d12_device_get_descriptor_handle_increment_size(
            device, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    shader_interface.descriptor_size_sampler = d3d12_device_get_descriptor_handle_increment_size(
            device, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);

    memset(&arguments, 0, sizeof(arguments));
    arguments.target = VKD3D_SHADER_TARGET_SPIRV_VULKAN_1_0;
    arguments.target_extension_count = ARRAY_SIZE(extensions);
    arguments.target_extensions = extensions;
    arguments.min_subgroup_size = 32;
    arguments.max_subgroup_size = 64;
    arguments.quirks = &device->workarounds.quirks;
    arguments.nv_shader_extn_uav_slot = UINT32_MAX;

    dxbc.code = sf_minmip_ps_dxil;
    dxbc.size = sizeof(sf_minmip_ps_dxil);

    ret = vkd3d_shader_compile_dxbc(&dxbc, out_spirv, NULL, 0, &shader_interface, &arguments);
    CHECK(ret == VKD3D_OK, "%s: vkd3d_shader_compile_dxbc failed (%d)", label, ret);
    if (ret != VKD3D_OK)
        return false;

    words = out_spirv->code;
    word_count = out_spirv->size / sizeof(uint32_t);
    CHECK(word_count >= 5 && (out_spirv->size % sizeof(uint32_t)) == 0 && words[0] == SPV_MAGIC_NUMBER,
            "%s: invalid SPIR-V header (size=%zu, magic=0x%08x)", label, out_spirv->size,
            word_count ? words[0] : 0u);
    if (word_count < 5 || words[0] != SPV_MAGIC_NUMBER)
        return false;

    for (i = 5; i < word_count;)
    {
        uint32_t op = words[i] & 0xffffu;
        uint32_t count = words[i] >> 16;

        if (!count || i + count > word_count)
        {
            CHECK(false, "%s: malformed SPIR-V instruction at word %zu", label, i);
            return false;
        }
        if (op == SPV_OP_EXT_INST && count >= 5)
        {
            if (words[i + 4] == GLSL_STD_450_FREXP_STRUCT)
                ++stats->frexp_struct_count;
            else if (words[i + 4] == GLSL_STD_450_FRACT)
                ++stats->fract_count;
            else if (words[i + 4] == GLSL_STD_450_FCLAMP)
                ++stats->fclamp_count;
        }
        else if (op == SPV_OP_IMAGE_QUERY_LOD)
        {
            ++stats->image_query_lod_count;
        }
        else if (op == SPV_OP_CONSTANT && count == 4 && words[i + 3] == FLOAT_BITS_ONE_MINUS_ULP)
        {
            ++stats->fract_clamp_const_count;
        }
        i += count;
    }

    stats->size = out_spirv->size;
    stats->hash = vkd3d_shader_hash(out_spirv);
    printf("%s: spirv_size=%zu hash=0x%016llx Frexp=%u Fract=%u FClamp=%u QueryLod=%u MaxUV=%u\n",
            label, stats->size, (unsigned long long)stats->hash,
            stats->frexp_struct_count, stats->fract_count, stats->fclamp_count,
            stats->image_query_lod_count, stats->fract_clamp_const_count);
    return true;
}

static void build_pso_compat(const struct d3d12_root_signature *rs,
        struct vkd3d_pipeline_cache_compatibility *compat)
{
    struct d3d12_pipeline_state_desc desc;

    memset(&desc, 0, sizeof(desc));
    memset(compat, 0, sizeof(*compat));

    desc.ps.pShaderBytecode = sf_minmip_ps_dxil;
    desc.ps.BytecodeLength = sizeof(sf_minmip_ps_dxil);
    desc.rtv_formats.NumRenderTargets = 1;
    desc.rtv_formats.RTFormats[0] = DXGI_FORMAT_R32G32B32A32_FLOAT;
    desc.blend_state.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
    desc.sample_mask = 0xffffffffu;
    desc.rasterizer_state.FillMode = D3D12_FILL_MODE_SOLID;
    desc.rasterizer_state.CullMode = D3D12_CULL_MODE_NONE;
    desc.primitive_topology_type = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    desc.sample_desc.Count = 1;

    vkd3d_pipeline_cache_compat_from_state_desc(compat, &desc);
    compat->root_signature_compat_hash = rs->pso_compatibility_hash;
}

static bool spirv_equal(const struct vkd3d_shader_code *a, const struct vkd3d_shader_code *b)
{
    return a->size == b->size && a->code && b->code && memcmp(a->code, b->code, a->size) == 0;
}

static void run_model_suite(enum rs_test_binding_model model, const char *model_name)
{
    enum
    {
        IDX_POINT_CLAMP_CLAMP = 0,
        IDX_POINT_MIPLINEAR_CLAMP_CLAMP,
        IDX_POINT_WRAP_WRAP,
        IDX_POINT_WRAP_CLAMP,
        IDX_POINT_CLAMP_WRAP,
        IDX_LINEAR,
        IDX_MIXED,
        IDX_ANISO,
        IDX_POINT_MIRROR,
        IDX_POINT_BORDER,
        IDX_POINT_MIRROR_ONCE,
        IDX_DYNAMIC,
        IDX_COUNT
    };
    static const struct
    {
        const char *name;
        bool dynamic_sampler;
        D3D12_FILTER filter;
        D3D12_TEXTURE_ADDRESS_MODE address_u;
        D3D12_TEXTURE_ADDRESS_MODE address_v;
        UINT max_anisotropy;
    } specs[IDX_COUNT] = {
        { "point_clamp_clamp",           false, D3D12_FILTER_MIN_MAG_MIP_POINT,        D3D12_TEXTURE_ADDRESS_MODE_CLAMP,       D3D12_TEXTURE_ADDRESS_MODE_CLAMP,       1u  },
        { "point_miplinear_clamp_clamp", false, D3D12_FILTER_MIN_MAG_POINT_MIP_LINEAR, D3D12_TEXTURE_ADDRESS_MODE_CLAMP,       D3D12_TEXTURE_ADDRESS_MODE_CLAMP,       1u  },
        { "point_wrap_wrap",             false, D3D12_FILTER_MIN_MAG_MIP_POINT,        D3D12_TEXTURE_ADDRESS_MODE_WRAP,        D3D12_TEXTURE_ADDRESS_MODE_WRAP,        1u  },
        { "point_wrap_clamp",            false, D3D12_FILTER_MIN_MAG_MIP_POINT,        D3D12_TEXTURE_ADDRESS_MODE_WRAP,        D3D12_TEXTURE_ADDRESS_MODE_CLAMP,       1u  },
        { "point_clamp_wrap",            false, D3D12_FILTER_MIN_MAG_MIP_POINT,        D3D12_TEXTURE_ADDRESS_MODE_CLAMP,       D3D12_TEXTURE_ADDRESS_MODE_WRAP,        1u  },
        { "linear",                      false, D3D12_FILTER_MIN_MAG_MIP_LINEAR,       D3D12_TEXTURE_ADDRESS_MODE_CLAMP,       D3D12_TEXTURE_ADDRESS_MODE_CLAMP,       1u  },
        { "mixed",                       false, D3D12_FILTER_MIN_LINEAR_MAG_MIP_POINT, D3D12_TEXTURE_ADDRESS_MODE_CLAMP,       D3D12_TEXTURE_ADDRESS_MODE_CLAMP,       1u  },
        { "aniso",                       false, D3D12_FILTER_ANISOTROPIC,              D3D12_TEXTURE_ADDRESS_MODE_CLAMP,       D3D12_TEXTURE_ADDRESS_MODE_CLAMP,       16u },
        { "point_mirror",                false, D3D12_FILTER_MIN_MAG_MIP_POINT,        D3D12_TEXTURE_ADDRESS_MODE_MIRROR,      D3D12_TEXTURE_ADDRESS_MODE_CLAMP,       1u  },
        { "point_border",                false, D3D12_FILTER_MIN_MAG_MIP_POINT,        D3D12_TEXTURE_ADDRESS_MODE_CLAMP,       D3D12_TEXTURE_ADDRESS_MODE_BORDER,      1u  },
        { "point_mirror_once",           false, D3D12_FILTER_MIN_MAG_MIP_POINT,        D3D12_TEXTURE_ADDRESS_MODE_MIRROR_ONCE, D3D12_TEXTURE_ADDRESS_MODE_MIRROR_ONCE, 1u  },
        { "dynamic_table",               true,  D3D12_FILTER_MIN_MAG_MIP_POINT,        D3D12_TEXTURE_ADDRESS_MODE_CLAMP,       D3D12_TEXTURE_ADDRESS_MODE_CLAMP,       1u  },
    };
    static const unsigned int point_modes[4] = {
        IDX_POINT_WRAP_WRAP,
        IDX_POINT_WRAP_CLAMP,
        IDX_POINT_CLAMP_WRAP,
        IDX_POINT_CLAMP_CLAMP,
    };
    static const unsigned int conservative_static_indices[] = {
        IDX_MIXED,
        IDX_ANISO,
        IDX_POINT_MIRROR,
        IDX_POINT_BORDER,
        IDX_POINT_MIRROR_ONCE,
    };
    struct vkd3d_pipeline_cache_compatibility compat[IDX_COUNT];
    struct d3d12_root_signature *rs[IDX_COUNT];
    struct vkd3d_shader_code spirv[IDX_COUNT];
    struct sf_spirv_stats stats[IDX_COUNT];
    uint64_t condensed[IDX_COUNT];
    struct d3d12_device *device;
    struct d3d12_pipeline_state fake_pso;
    struct d3d12_cached_pipeline_state cached_point;
    size_t blob_size = 0;
    void *blob_buf = NULL;
    VkResult vr;
    HRESULT hr;
    unsigned int i, j;

    printf("=== %s ===\n", model_name);
    memset(rs, 0, sizeof(rs));
    memset(spirv, 0, sizeof(spirv));
    memset(stats, 0, sizeof(stats));
    memset(condensed, 0, sizeof(condensed));

    device = sf_test_create_device(model);
    if (!device)
        return;

    for (i = 0; i < IDX_COUNT; ++i)
    {
        char label[96];

        hr = create_sf_root_signature(device, specs[i].dynamic_sampler,
                specs[i].filter, specs[i].address_u, specs[i].address_v,
                specs[i].max_anisotropy, &rs[i]);
        CHECK(SUCCEEDED(hr) && rs[i], "%s/%s: create RS failed hr=%#x",
                model_name, specs[i].name, (unsigned int)hr);
        if (!rs[i])
            goto cleanup;

        build_pso_compat(rs[i], &compat[i]);
        condensed[i] = vkd3d_pipeline_cache_compatibility_condense(&compat[i]);

        snprintf(label, sizeof(label), "%s/%s", model_name, specs[i].name);
        compile_sf_ps(device, rs[i], label, &spirv[i], &stats[i]);
    }

    /* 1. Root signature and pipeline cache compatibility hashes must isolate all static
     * filter and address-mode variants. */
    for (i = 0; i < IDX_COUNT; ++i)
    {
        CHECK(rs[i]->pso_compatibility_hash != 0, "%s/%s: pso_compatibility_hash is 0",
                model_name, specs[i].name);
        for (j = i + 1; j < IDX_COUNT; ++j)
        {
            CHECK(rs[i]->pso_compatibility_hash != rs[j]->pso_compatibility_hash,
                    "%s: pso_compatibility_hash collision between %s and %s",
                    model_name, specs[i].name, specs[j].name);
            CHECK(condensed[i] != condensed[j],
                    "%s: condensed cache compat collision between %s and %s",
                    model_name, specs[i].name, specs[j].name);
            if (model == RS_TEST_LEGACY)
            {
                CHECK(rs[i]->layout_compatibility_hash != rs[j]->layout_compatibility_hash,
                        "%s: layout_compatibility_hash collision between %s and %s",
                        model_name, specs[i].name, specs[j].name);
            }
        }
        if (model == RS_TEST_DESCRIPTOR_HEAP)
        {
            CHECK(rs[i]->layout_compatibility_hash == UINT64_MAX,
                    "%s/%s: expected UINT64_MAX layout_compatibility_hash sentinel on descriptor heap",
                    model_name, specs[i].name);
        }
    }

    /* 2. All 4 static POINT {WRAP,CLAMP}x{WRAP,CLAMP} combinations must produce mutually distinct
     * SPIR-V, distinct from LINEAR, with exact per-axis Fract/FClamp ops. */
    for (i = 0; i < ARRAY_SIZE(point_modes); ++i)
    {
        unsigned int idx_a = point_modes[i];

        CHECK(!spirv_equal(&spirv[idx_a], &spirv[IDX_LINEAR]),
                "%s/%s: emitted identical SPIR-V to LINEAR", model_name, specs[idx_a].name);
        CHECK(stats[idx_a].frexp_struct_count == 0,
                "%s/%s: contains %u FrexpStruct ops", model_name, specs[idx_a].name,
                stats[idx_a].frexp_struct_count);
        CHECK(stats[idx_a].fract_clamp_const_count >= 1,
                "%s/%s: missing 0x3f7fffff upper-clamp constant", model_name, specs[idx_a].name);
        for (j = i + 1; j < ARRAY_SIZE(point_modes); ++j)
        {
            unsigned int idx_b = point_modes[j];

            CHECK(!spirv_equal(&spirv[idx_a], &spirv[idx_b]),
                    "%s: %s and %s emitted identical SPIR-V",
                    model_name, specs[idx_a].name, specs[idx_b].name);
            CHECK(stats[idx_a].hash != stats[idx_b].hash,
                    "%s: %s and %s SPIR-V hashes collided",
                    model_name, specs[idx_a].name, specs[idx_b].name);
        }
    }

    CHECK(spirv_equal(&spirv[IDX_POINT_CLAMP_CLAMP], &spirv[IDX_POINT_MIPLINEAR_CLAMP_CLAMP]),
            "%s: point_clamp_clamp and point_miplinear_clamp_clamp SPIR-V diverged", model_name);

    /* Per-axis Fract vs FClamp assertions: */
    CHECK(stats[IDX_POINT_CLAMP_CLAMP].fract_count == 0 && stats[IDX_POINT_CLAMP_CLAMP].fclamp_count >= 1,
            "%s/point_clamp_clamp: expected Fract==0 FClamp>=1, got Fract=%u FClamp=%u",
            model_name, stats[IDX_POINT_CLAMP_CLAMP].fract_count, stats[IDX_POINT_CLAMP_CLAMP].fclamp_count);
    CHECK(stats[IDX_POINT_WRAP_WRAP].fract_count >= 1 && stats[IDX_POINT_WRAP_WRAP].fclamp_count == 0,
            "%s/point_wrap_wrap: expected Fract>=1 FClamp==0, got Fract=%u FClamp=%u",
            model_name, stats[IDX_POINT_WRAP_WRAP].fract_count, stats[IDX_POINT_WRAP_WRAP].fclamp_count);
    CHECK(stats[IDX_POINT_WRAP_CLAMP].fract_count >= 1 && stats[IDX_POINT_WRAP_CLAMP].fclamp_count >= 1,
            "%s/point_wrap_clamp: expected Fract>=1 FClamp>=1, got Fract=%u FClamp=%u",
            model_name, stats[IDX_POINT_WRAP_CLAMP].fract_count, stats[IDX_POINT_WRAP_CLAMP].fclamp_count);
    CHECK(stats[IDX_POINT_CLAMP_WRAP].fract_count >= 1 && stats[IDX_POINT_CLAMP_WRAP].fclamp_count >= 1,
            "%s/point_clamp_wrap: expected Fract>=1 FClamp>=1, got Fract=%u FClamp=%u",
            model_name, stats[IDX_POINT_CLAMP_WRAP].fract_count, stats[IDX_POINT_CLAMP_WRAP].fclamp_count);

    /* 3. Conservative static samplers (LINEAR, MIXED, ANISO, MIRROR, BORDER, MIRROR_ONCE) must be
     * byte-for-byte identical, and dynamic sampler-heap tables must stay conservative. */
    CHECK(stats[IDX_LINEAR].frexp_struct_count >= 2 && stats[IDX_LINEAR].fract_clamp_const_count == 0,
            "%s/linear: unexpected conservative SPIR-V stats (Frexp=%u MaxUV=%u)",
            model_name, stats[IDX_LINEAR].frexp_struct_count, stats[IDX_LINEAR].fract_clamp_const_count);
    for (i = 0; i < ARRAY_SIZE(conservative_static_indices); ++i)
    {
        unsigned int idx = conservative_static_indices[i];

        CHECK(spirv_equal(&spirv[IDX_LINEAR], &spirv[idx]),
                "%s/%s: diverged from conservative LINEAR SPIR-V", model_name, specs[idx].name);
    }
    CHECK(stats[IDX_DYNAMIC].frexp_struct_count >= 2 && stats[IDX_DYNAMIC].fract_clamp_const_count == 0,
            "%s/dynamic_table: unexpected dynamic SPIR-V stats (Frexp=%u MaxUV=%u)",
            model_name, stats[IDX_DYNAMIC].frexp_struct_count, stats[IDX_DYNAMIC].fract_clamp_const_count);

    for (i = 0; i < IDX_COUNT; ++i)
    {
        CHECK(stats[i].image_query_lod_count >= 1,
                "%s/%s: OpImageQueryLod missing (%u)",
                model_name, specs[i].name, stats[i].image_query_lod_count);
    }

    /* 4. Serialize a genuine VKB5 cached PSO blob for CLAMP/CLAMP POINT and verify
     * d3d12_cached_pipeline_state_validate accepts CLAMP/CLAMP and rejects every other variant. */
    memset(&fake_pso, 0, sizeof(fake_pso));
    fake_pso.device = device;
    fake_pso.pipeline_cache_compat = compat[IDX_POINT_CLAMP_CLAMP];
    fake_pso.pso_is_loaded_from_cached_blob = true;

    vr = vkd3d_serialize_pipeline_state(NULL, &fake_pso, &blob_size, NULL);
    CHECK(vr == VK_SUCCESS && blob_size > 0, "%s: serialize size failed vr=%d size=%zu",
            model_name, vr, blob_size);
    if (vr == VK_SUCCESS && blob_size > 0)
    {
        blob_buf = calloc(1, blob_size);
        CHECK(blob_buf != NULL, "%s: out of memory allocating blob", model_name);
        if (blob_buf)
        {
            vr = vkd3d_serialize_pipeline_state(NULL, &fake_pso, &blob_size, blob_buf);
            CHECK(vr == VK_SUCCESS, "%s: serialize data failed vr=%d", model_name, vr);

            memset(&cached_point, 0, sizeof(cached_point));
            cached_point.blob.pCachedBlob = blob_buf;
            cached_point.blob.CachedBlobSizeInBytes = blob_size;

            hr = d3d12_cached_pipeline_state_validate(device, &cached_point, &compat[IDX_POINT_CLAMP_CLAMP]);
            CHECK(hr == S_OK, "%s: validate(point_clamp_clamp) = %#x (want S_OK)",
                    model_name, (unsigned int)hr);

            for (i = 1; i < IDX_COUNT; ++i)
            {
                hr = d3d12_cached_pipeline_state_validate(device, &cached_point, &compat[i]);
                CHECK(hr == E_INVALIDARG, "%s: validate(point_clamp_clamp vs %s) = %#x (want E_INVALIDARG)",
                        model_name, specs[i].name, (unsigned int)hr);
            }
        }
    }

cleanup:
    free(blob_buf);
    for (i = 0; i < IDX_COUNT; ++i)
    {
        vkd3d_shader_free_shader_code(&spirv[i]);
        rs_test_release_root_signature(rs[i]);
    }
    sf_test_destroy_device(device);
}

int main(void)
{
    run_model_suite(RS_TEST_DESCRIPTOR_HEAP, "descriptor-heap");
    run_model_suite(RS_TEST_LEGACY, "legacy");

    if (failures)
    {
        fprintf(stderr, "static_sampler_feedback_cache_test: %u failure(s)\n", failures);
        return 1;
    }

    printf("static_sampler_feedback_cache_test: PASS\n");
    return 0;
}
