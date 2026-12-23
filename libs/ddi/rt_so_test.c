/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: LGPL-2.1-or-later
 * Offline host tests for BD-496: State Object Creation collections, optional configs,
 * deferred import renaming / hit-group closure, compiled collection find_entry with
 * num_exports > 0, uncompiled hit-group deferral, and NULL guards.
 * No GPU or Vulkan driver required.
 */
#define VKD3D_DBG_CHANNEL VKD3D_DBG_CHANNEL_API

#include "../vkd3d/vkd3d_private.h"
#include "../../tests/shaders/rt/headers/default.h"
#include "../../tests/shaders/rt/headers/collection_handle_invariance.h"
#include "../../tests/shaders/rt/headers/embedded_subobject.h"
#include "rt_so_exports_fixture.h"
#include "rt_so_link_fixture.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned int failures;

bool vkd3d_debug_control_is_test_suite(void) { return false; }
bool vkd3d_debug_control_explode_on_vvl_error(void) { return false; }
bool vkd3d_debug_control_has_out_of_spec_test_behavior(VKD3D_DEBUG_CONTROL_OUT_OF_SPEC_BEHAVIOR behavior)
{
    (void)behavior;
    return false;
}
VKD3D_DEBUG_CONTROL_BEHAVIOR_FLAGS vkd3d_debug_control_get_behavior_flags(void) { return 0; }
bool vkd3d_debug_control_mute_message_id(const char *vuid)
{
    (void)vuid;
    return false;
}

#define CHECK(cond, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL (%s:%d): ", __FILE__, __LINE__); \
        fprintf(stderr, __VA_ARGS__); \
        fprintf(stderr, "\n"); \
        ++failures; \
    } \
} while (0)

struct mock_pipeline_record
{
    VkPipeline handle;
    uint32_t group_count;
    uint32_t group_tags[32];
};

static struct
{
    uint64_t next_handle;
    uint32_t next_group_tag;
    unsigned int create_rt_pipeline_calls;
    uint32_t last_stage_count;
    uint32_t last_group_count;
    uint32_t last_library_count;
    uint32_t last_max_recursion_depth;
    uint32_t last_max_payload_size;
    uint32_t last_max_attr_size;
    VkRayTracingShaderGroupCreateInfoKHR last_groups[16];
    struct mock_pipeline_record pipelines[64];
    unsigned int pipelines_count;
    unsigned int destruction_cb_calls;
} g_mock;

static void mock_reset(void)
{
    memset(&g_mock, 0, sizeof(g_mock));
    g_mock.next_handle = 0x2000u;
    g_mock.next_group_tag = 0xA5000000u;
}

static VkResult VKAPI_CALL mock_vkCreateShaderModule(VkDevice device,
        const VkShaderModuleCreateInfo *pCreateInfo, const VkAllocationCallbacks *pAllocator,
        VkShaderModule *pShaderModule)
{
    (void)device;
    (void)pCreateInfo;
    (void)pAllocator;
    *pShaderModule = (VkShaderModule)(uintptr_t)(g_mock.next_handle++);
    return VK_SUCCESS;
}

static void VKAPI_CALL mock_vkDestroyShaderModule(VkDevice device, VkShaderModule module,
        const VkAllocationCallbacks *pAllocator)
{
    (void)device;
    (void)module;
    (void)pAllocator;
}

static VkResult VKAPI_CALL mock_vkCreatePipelineLayout(VkDevice device,
        const VkPipelineLayoutCreateInfo *pCreateInfo, const VkAllocationCallbacks *pAllocator,
        VkPipelineLayout *pPipelineLayout)
{
    (void)device;
    (void)pCreateInfo;
    (void)pAllocator;
    *pPipelineLayout = (VkPipelineLayout)(uintptr_t)(g_mock.next_handle++);
    return VK_SUCCESS;
}

static void VKAPI_CALL mock_vkDestroyPipelineLayout(VkDevice device, VkPipelineLayout layout,
        const VkAllocationCallbacks *pAllocator)
{
    (void)device;
    (void)layout;
    (void)pAllocator;
}

static VkResult VKAPI_CALL mock_vkCreateDescriptorSetLayout(VkDevice device,
        const VkDescriptorSetLayoutCreateInfo *pCreateInfo, const VkAllocationCallbacks *pAllocator,
        VkDescriptorSetLayout *pSetLayout)
{
    (void)device;
    (void)pCreateInfo;
    (void)pAllocator;
    *pSetLayout = (VkDescriptorSetLayout)(uintptr_t)(g_mock.next_handle++);
    return VK_SUCCESS;
}

static void VKAPI_CALL mock_vkDestroyDescriptorSetLayout(VkDevice device, VkDescriptorSetLayout layout,
        const VkAllocationCallbacks *pAllocator)
{
    (void)device;
    (void)layout;
    (void)pAllocator;
}

static VkResult VKAPI_CALL mock_vkCreateRayTracingPipelinesKHR(VkDevice device,
        VkDeferredOperationKHR deferredOp, VkPipelineCache cache,
        uint32_t createInfoCount, const VkRayTracingPipelineCreateInfoKHR *pCreateInfos,
        const VkAllocationCallbacks *pAllocator, VkPipeline *pPipelines)
{
    uint32_t i, g;
    (void)device;
    (void)deferredOp;
    (void)cache;
    (void)pAllocator;

    for (i = 0; i < createInfoCount; i++)
    {
        g_mock.last_stage_count = pCreateInfos[i].stageCount;
        g_mock.last_group_count = pCreateInfos[i].groupCount;
        g_mock.last_library_count = pCreateInfos[i].pLibraryInfo ? pCreateInfos[i].pLibraryInfo->libraryCount : 0;
        g_mock.last_max_recursion_depth = pCreateInfos[i].maxPipelineRayRecursionDepth;
        if (pCreateInfos[i].pLibraryInterface)
        {
            g_mock.last_max_payload_size = pCreateInfos[i].pLibraryInterface->maxPipelineRayPayloadSize;
            g_mock.last_max_attr_size = pCreateInfos[i].pLibraryInterface->maxPipelineRayHitAttributeSize;
        }
        for (g = 0; g < pCreateInfos[i].groupCount && g < ARRAY_SIZE(g_mock.last_groups); g++)
            g_mock.last_groups[g] = pCreateInfos[i].pGroups[g];
        pPipelines[i] = (VkPipeline)(uintptr_t)(g_mock.next_handle++);
        if (g_mock.pipelines_count < ARRAY_SIZE(g_mock.pipelines))
        {
            struct mock_pipeline_record *rec = &g_mock.pipelines[g_mock.pipelines_count++];
            uint32_t l, p;
            memset(rec, 0, sizeof(*rec));
            rec->handle = pPipelines[i];
            for (g = 0; g < pCreateInfos[i].groupCount && rec->group_count < ARRAY_SIZE(rec->group_tags); g++)
                rec->group_tags[rec->group_count++] = g_mock.next_group_tag++;
            if (pCreateInfos[i].pLibraryInfo)
            {
                for (l = 0; l < pCreateInfos[i].pLibraryInfo->libraryCount; l++)
                {
                    VkPipeline lib = pCreateInfos[i].pLibraryInfo->pLibraries[l];
                    for (p = 0; p < g_mock.pipelines_count; p++)
                    {
                        if (g_mock.pipelines[p].handle == lib)
                        {
                            for (g = 0; g < g_mock.pipelines[p].group_count &&
                                    rec->group_count < ARRAY_SIZE(rec->group_tags); g++)
                                rec->group_tags[rec->group_count++] = g_mock.pipelines[p].group_tags[g];
                            break;
                        }
                    }
                }
            }
        }
    }
    g_mock.create_rt_pipeline_calls += createInfoCount;
    return VK_SUCCESS;
}

static void VKAPI_CALL mock_vkDestroyPipeline(VkDevice device, VkPipeline pipeline,
        const VkAllocationCallbacks *pAllocator)
{
    (void)device;
    (void)pipeline;
    (void)pAllocator;
}

static VkResult VKAPI_CALL mock_vkGetRayTracingShaderGroupHandlesKHR(VkDevice device,
        VkPipeline pipeline, uint32_t firstGroup, uint32_t groupCount, size_t dataSize, void *pData)
{
    const struct mock_pipeline_record *rec = NULL;
    uint8_t *dst = pData;
    uint32_t i, p;
    (void)device;
    for (p = 0; p < g_mock.pipelines_count; p++)
    {
        if (g_mock.pipelines[p].handle == pipeline)
        {
            rec = &g_mock.pipelines[p];
            break;
        }
    }
    memset(dst, 0, dataSize);
    for (i = 0; i < groupCount && (i + 1) * 32u <= dataSize; i++)
    {
        uint32_t idx = firstGroup + i;
        uint32_t tag = (rec && idx < rec->group_count) ? rec->group_tags[idx] : (0xA5000000u | idx);
        memcpy(dst + i * 32u, &tag, sizeof(tag));
    }
    return VK_SUCCESS;
}

static VkDeviceSize VKAPI_CALL mock_vkGetRayTracingShaderGroupStackSizeKHR(VkDevice device,
        VkPipeline pipeline, uint32_t group, VkShaderGroupShaderKHR groupShader)
{
    (void)device;
    (void)pipeline;
    (void)group;
    (void)groupShader;
    return 64;
}

static void STDMETHODCALLTYPE mock_destruction_cb(void *ctx)
{
    (void)ctx;
    g_mock.destruction_cb_calls++;
}

static struct d3d12_device *create_mock_device(void)
{
    struct d3d12_device *device = calloc(1, sizeof(*device));
    CHECK(device != NULL, "Failed to allocate mock device");
    if (!device)
        return NULL;

    device->refcount = 1;
    device->vk_device = (VkDevice)(uintptr_t)0xCAFEu;
    device->device_info.properties2.properties.limits.maxPushConstantsSize = 256;
    device->device_info.properties2.properties.limits.maxBoundDescriptorSets = 8;
    device->vk_info.device_limits.maxPushConstantsSize = 256;
    device->vk_info.device_limits.maxBoundDescriptorSets = 8;
    device->device_info.push_descriptor_properties.maxPushDescriptors = 32;
    device->device_info.ray_tracing_pipeline_properties.maxRayRecursionDepth = 31;
    device->device_info.ray_tracing_pipeline_properties.shaderGroupHandleSize = 32;
    device->device_info.acceleration_structure_features.accelerationStructure = VK_TRUE;
    device->device_info.ray_tracing_pipeline_features.rayTracingPipeline = VK_TRUE;
    device->device_info.pipeline_library_group_handles_features.pipelineLibraryGroupHandles = VK_TRUE;
    device->d3d12_caps.options5.RaytracingTier = D3D12_RAYTRACING_TIER_1_1;
    device->d3d12_caps.options1.WaveLaneCountMin = 32;
    device->d3d12_caps.options1.WaveLaneCountMax = 64;

    device->vk_procs.vkCreateShaderModule = mock_vkCreateShaderModule;
    device->vk_procs.vkDestroyShaderModule = mock_vkDestroyShaderModule;
    device->vk_procs.vkCreatePipelineLayout = mock_vkCreatePipelineLayout;
    device->vk_procs.vkDestroyPipelineLayout = mock_vkDestroyPipelineLayout;
    device->vk_procs.vkCreateDescriptorSetLayout = mock_vkCreateDescriptorSetLayout;
    device->vk_procs.vkDestroyDescriptorSetLayout = mock_vkDestroyDescriptorSetLayout;
    device->vk_procs.vkCreateRayTracingPipelinesKHR = mock_vkCreateRayTracingPipelinesKHR;
    device->vk_procs.vkDestroyPipeline = mock_vkDestroyPipeline;
    device->vk_procs.vkGetRayTracingShaderGroupHandlesKHR = mock_vkGetRayTracingShaderGroupHandlesKHR;
    device->vk_procs.vkGetRayTracingShaderGroupStackSizeKHR = mock_vkGetRayTracingShaderGroupStackSizeKHR;
    return device;
}

static void destroy_mock_device(struct d3d12_device *device)
{
    free(device);
}

static void init_mock_rs(struct d3d12_root_signature *rs, struct d3d12_device *device, uint64_t hash,
        struct vkd3d_shader_resource_binding *bindings, unsigned int binding_count,
        struct vkd3d_shader_root_parameter *params, unsigned int param_count,
        struct vkd3d_shader_push_constant_buffer *consts, unsigned int const_count)
{
    extern CONST_VTBL struct ID3D12RootSignatureVtbl d3d12_root_signature_vtbl;

    memset(rs, 0, sizeof(*rs));
    rs->ID3D12RootSignature_iface.lpVtbl = &d3d12_root_signature_vtbl;
    rs->device = device;
    rs->refcount = 1;
    rs->internal_refcount = 1;
    rs->pso_compatibility_hash = hash;
    rs->layout_compatibility_hash = hash;
    rs->raygen.vk_pipeline_layout = (VkPipelineLayout)(uintptr_t)(0x6000u + (hash & 0xFFu));
    rs->bindings = bindings;
    rs->binding_count = binding_count;
    rs->parameters = params;
    rs->parameter_count = param_count;
    rs->root_constants = consts;
    rs->root_constant_count = const_count;
}

static void test_null_guards(void)
{
    struct d3d12_device *device = create_mock_device();
    struct d3d12_root_signature local_rs;
    struct d3d12_state_object_association assocs[1];
    D3D12_HIT_GROUP_DESC hg;
    const D3D12_HIT_GROUP_DESC *hit_groups[1] = { &hg };
    struct vkd3d_shader_library_entry_point entry;
    const struct d3d12_state_object_association *found;
    D3D12_GLOBAL_ROOT_SIGNATURE null_global_rs = { NULL };
    D3D12_LOCAL_ROOT_SIGNATURE null_local_rs = { NULL };
    D3D12_STATE_SUBOBJECT subobjects[2];
    D3D12_STATE_OBJECT_DESC desc;
    struct d3d12_rt_state_object *obj = NULL;
    HRESULT hr;

    /* 1. state_object_common.c:194 NULL guard when entry has NO direct/default association
     *    and only its owning hit group has an explicit association. */
    init_mock_rs(&local_rs, device, 0x1111u, NULL, 0, NULL, 0, NULL, 0);
    memset(&hg, 0, sizeof(hg));
    hg.HitGroupExport = u"MyHitGroup";
    hg.Type = D3D12_HIT_GROUP_TYPE_TRIANGLES;
    hg.ClosestHitShaderImport = u"MyCHS";

    memset(&entry, 0, sizeof(entry));
    entry.stage = VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR;
    entry.plain_entry_point = u"MyCHS";

    memset(assocs, 0, sizeof(assocs));
    assocs[0].kind = VKD3D_SHADER_SUBOBJECT_KIND_LOCAL_ROOT_SIGNATURE;
    assocs[0].priority = VKD3D_ASSOCIATION_PRIORITY_EXPLICIT;
    assocs[0].root_signature = &local_rs;
    assocs[0].export = u"MyHitGroup";

    found = d3d12_state_object_find_association(
            VKD3D_SHADER_SUBOBJECT_KIND_LOCAL_ROOT_SIGNATURE,
            assocs, ARRAY_SIZE(assocs), hit_groups, 1, &entry, NULL);
    CHECK(found == &assocs[0], "Expected hit-group explicit association when entry association is NULL");

    /* 2. raytracing_pipeline.c:1173-1180 NULL root signature guard in parse_subobject. */
    subobjects[0].Type = D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE;
    subobjects[0].pDesc = &null_global_rs;
    subobjects[1].Type = D3D12_STATE_SUBOBJECT_TYPE_LOCAL_ROOT_SIGNATURE;
    subobjects[1].pDesc = &null_local_rs;

    desc.Type = D3D12_STATE_OBJECT_TYPE_COLLECTION;
    desc.NumSubobjects = ARRAY_SIZE(subobjects);
    desc.pSubobjects = subobjects;

    hr = d3d12_rt_state_object_create(device, &desc, NULL, &obj);
    CHECK(hr == S_OK && obj != NULL, "Expected S_OK for NULL global/local RS subobjects, got %#x", (unsigned)hr);
    if (obj)
        ID3D12StateObject_Release(&obj->ID3D12StateObject_iface);

    destroy_mock_device(device);
}

static void test_empty_and_partial_config_collections(void)
{
    struct d3d12_device *device = create_mock_device();
    struct d3d12_rt_state_object *empty_col = NULL, *empty_rtpso = NULL;
    struct d3d12_rt_state_object *shader_cfg_col = NULL, *pipe_cfg_col = NULL;
    struct d3d12_rt_state_object *merged_col = NULL, *conflict_col = NULL;
    struct d3d12_rt_state_object *assoc_only_col = NULL;
    D3D12_RAYTRACING_SHADER_CONFIG scfg = { 32, 16 };
    D3D12_RAYTRACING_SHADER_CONFIG scfg_bad = { 64, 16 };
    D3D12_RAYTRACING_PIPELINE_CONFIG pcfg = { 4 };
    D3D12_RAYTRACING_PIPELINE_CONFIG pcfg_bad = { 2 };
    D3D12_STATE_OBJECT_CONFIG local_cfg = { D3D12_STATE_OBJECT_FLAG_ALLOW_LOCAL_DEPENDENCIES_ON_EXTERNAL_DEFINITIONS };
    D3D12_STATE_OBJECT_CONFIG ext_cfg = { D3D12_STATE_OBJECT_FLAG_ALLOW_EXTERNAL_DEPENDENCIES_ON_LOCAL_DEFINITIONS };
    struct d3d12_root_signature global_rs;
    D3D12_GLOBAL_ROOT_SIGNATURE grs_desc;
    D3D12_STATE_SUBOBJECT subs[4];
    D3D12_EXISTING_COLLECTION_DESC ec[2];
    D3D12_EXISTING_COLLECTION_DESC ec_empty;
    D3D12_STATE_OBJECT_DESC desc;
    HRESULT hr;

    mock_reset();

    /* 1. Completely empty COLLECTION and empty RTPSO both succeed. */
    desc.Type = D3D12_STATE_OBJECT_TYPE_COLLECTION;
    desc.NumSubobjects = 0;
    desc.pSubobjects = NULL;
    hr = d3d12_rt_state_object_create(device, &desc, NULL, &empty_col);
    CHECK(hr == S_OK && empty_col && !empty_col->has_pipeline_config && !empty_col->has_shader_config,
            "Empty COLLECTION must succeed with has_*_config == false");

    desc.Type = D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE;
    hr = d3d12_rt_state_object_create(device, &desc, NULL, &empty_rtpso);
    CHECK(hr == S_OK && empty_rtpso, "Empty RTPSO (no shaders) must succeed");

    /* 2. Shader-config-only COLLECTION and pipeline-config-only COLLECTION. */
    subs[0].Type = D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_SHADER_CONFIG;
    subs[0].pDesc = &scfg;
    desc.Type = D3D12_STATE_OBJECT_TYPE_COLLECTION;
    desc.NumSubobjects = 1;
    desc.pSubobjects = subs;
    hr = d3d12_rt_state_object_create(device, &desc, NULL, &shader_cfg_col);
    CHECK(hr == S_OK && shader_cfg_col && shader_cfg_col->has_shader_config && !shader_cfg_col->has_pipeline_config &&
            shader_cfg_col->shader_config.MaxPayloadSizeInBytes == 32 &&
            shader_cfg_col->pipeline_config.MaxTraceRecursionDepth == 0,
            "Shader-config-only COLLECTION mismatch");

    subs[0].Type = D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG;
    subs[0].pDesc = &pcfg;
    hr = d3d12_rt_state_object_create(device, &desc, NULL, &pipe_cfg_col);
    CHECK(hr == S_OK && pipe_cfg_col && pipe_cfg_col->has_pipeline_config && !pipe_cfg_col->has_shader_config &&
            pipe_cfg_col->pipeline_config.MaxTraceRecursionDepth == 4 &&
            pipe_cfg_col->shader_config.MaxPayloadSizeInBytes == 0,
            "Pipeline-config-only COLLECTION mismatch");

    /* 3. Importing both config-only collections + empty collection must inherit both without conflict! */
    memset(ec, 0, sizeof(ec));
    ec[0].pExistingCollection = &shader_cfg_col->ID3D12StateObject_iface;
    ec[1].pExistingCollection = &pipe_cfg_col->ID3D12StateObject_iface;
    subs[0].Type = D3D12_STATE_SUBOBJECT_TYPE_EXISTING_COLLECTION;
    subs[0].pDesc = &ec[0];
    subs[1].Type = D3D12_STATE_SUBOBJECT_TYPE_EXISTING_COLLECTION;
    subs[1].pDesc = &ec[1];
    memset(&ec_empty, 0, sizeof(ec_empty));
    ec_empty.pExistingCollection = &empty_col->ID3D12StateObject_iface;
    subs[2].Type = D3D12_STATE_SUBOBJECT_TYPE_EXISTING_COLLECTION;
    subs[2].pDesc = &ec_empty;

    desc.Type = D3D12_STATE_OBJECT_TYPE_COLLECTION;
    desc.NumSubobjects = 3;
    desc.pSubobjects = subs;
    hr = d3d12_rt_state_object_create(device, &desc, NULL, &merged_col);
    CHECK(hr == S_OK && merged_col &&
            merged_col->has_shader_config && merged_col->shader_config.MaxPayloadSizeInBytes == 32 &&
            merged_col->has_pipeline_config && merged_col->pipeline_config.MaxTraceRecursionDepth == 4,
            "Merged config-only collections must inherit both configs without conflict (hr=%#x)", (unsigned)hr);

    /* 4. Conflicting pipeline_config on zero-entry-point collection must fail with E_INVALIDARG! */
    subs[0].Type = D3D12_STATE_SUBOBJECT_TYPE_EXISTING_COLLECTION;
    subs[0].pDesc = &ec[1];
    subs[1].Type = D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG;
    subs[1].pDesc = &pcfg_bad;
    desc.NumSubobjects = 2;
    hr = d3d12_rt_state_object_create(device, &desc, NULL, &conflict_col);
    CHECK(hr == E_INVALIDARG && !conflict_col,
            "Conflicting pipeline_config on zero-entry-point collection must return E_INVALIDARG, got %#x", (unsigned)hr);

    /* 4b. Two conflicting declared PIPELINE_CONFIG subobjects on a 0-entry-point COLLECTION (even with ALLOW_LOCAL!)
     *     must fail with E_INVALIDARG (never silently succeed or defer). */
    subs[0].Type = D3D12_STATE_SUBOBJECT_TYPE_STATE_OBJECT_CONFIG;
    subs[0].pDesc = &local_cfg;
    subs[1].Type = D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG;
    subs[1].pDesc = &pcfg;
    subs[2].Type = D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG;
    subs[2].pDesc = &pcfg_bad;
    desc.Type = D3D12_STATE_OBJECT_TYPE_COLLECTION;
    desc.NumSubobjects = 3;
    hr = d3d12_rt_state_object_create(device, &desc, NULL, &conflict_col);
    CHECK(hr == E_INVALIDARG && !conflict_col,
            "Two conflicting declared PIPELINE_CONFIGs on 0-entry-point COLLECTION must return E_INVALIDARG, got %#x",
            (unsigned)hr);

    /* 4c. Two conflicting declared SHADER_CONFIG subobjects on a 0-entry-point RTPSO must fail with E_INVALIDARG. */
    subs[0].Type = D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_SHADER_CONFIG;
    subs[0].pDesc = &scfg;
    subs[1].Type = D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_SHADER_CONFIG;
    subs[1].pDesc = &scfg_bad;
    desc.Type = D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE;
    desc.NumSubobjects = 2;
    hr = d3d12_rt_state_object_create(device, &desc, NULL, &conflict_col);
    CHECK(hr == E_INVALIDARG && !conflict_col,
            "Two conflicting declared SHADER_CONFIGs on 0-entry-point RTPSO must return E_INVALIDARG, got %#x",
            (unsigned)hr);

    /* 5. Associations-only COLLECTION with ALLOW_EXTERNAL_DEPENDENCIES_ON_LOCAL_DEFINITIONS preserves deferred_data. */
    init_mock_rs(&global_rs, device, 0x2222u, NULL, 0, NULL, 0, NULL, 0);
    grs_desc.pGlobalRootSignature = &global_rs.ID3D12RootSignature_iface;
    subs[0].Type = D3D12_STATE_SUBOBJECT_TYPE_STATE_OBJECT_CONFIG;
    subs[0].pDesc = &ext_cfg;
    subs[1].Type = D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE;
    subs[1].pDesc = &grs_desc;
    desc.Type = D3D12_STATE_OBJECT_TYPE_COLLECTION;
    desc.NumSubobjects = 2;
    desc.pSubobjects = subs;
    hr = d3d12_rt_state_object_create(device, &desc, NULL, &assoc_only_col);
    CHECK(hr == S_OK && assoc_only_col && assoc_only_col->deferred_data != NULL,
            "Associations-only ALLOW_EXTERNAL collection must preserve deferred_data");

    if (assoc_only_col)
        ID3D12StateObject_Release(&assoc_only_col->ID3D12StateObject_iface);
    if (merged_col)
        ID3D12StateObject_Release(&merged_col->ID3D12StateObject_iface);
    if (pipe_cfg_col)
        ID3D12StateObject_Release(&pipe_cfg_col->ID3D12StateObject_iface);
    if (shader_cfg_col)
        ID3D12StateObject_Release(&shader_cfg_col->ID3D12StateObject_iface);
    if (empty_rtpso)
        ID3D12StateObject_Release(&empty_rtpso->ID3D12StateObject_iface);
    if (empty_col)
        ID3D12StateObject_Release(&empty_col->ID3D12StateObject_iface);
    destroy_mock_device(device);
}

static void test_uncompiled_hitgroup_deferral_and_destruction_notifier(void)
{
    struct d3d12_device *device = create_mock_device();
    struct d3d12_rt_state_object *col_partial = NULL, *col_full = NULL;
    D3D12_STATE_OBJECT_CONFIG cfg_local = { D3D12_STATE_OBJECT_FLAG_ALLOW_LOCAL_DEPENDENCIES_ON_EXTERNAL_DEFINITIONS };
    D3D12_STATE_OBJECT_CONFIG cfg_both = {
        D3D12_STATE_OBJECT_FLAG_ALLOW_LOCAL_DEPENDENCIES_ON_EXTERNAL_DEFINITIONS |
        D3D12_STATE_OBJECT_FLAG_ALLOW_EXTERNAL_DEPENDENCIES_ON_LOCAL_DEFINITIONS
    };
    D3D12_HIT_GROUP_DESC hg = { u"UnresolvedHG", D3D12_HIT_GROUP_TYPE_TRIANGLES, NULL, u"MissingCHS", NULL };
    D3D12_STATE_SUBOBJECT subs[2];
    D3D12_STATE_OBJECT_DESC desc;
    ID3DDestructionNotifier *notifier = NULL;
    UINT cb_id = 0;
    HRESULT hr;

    mock_reset();

    /* Case A: defer_failed_entries == true -> uncompiled hit group increments deferred_entries_count. */
    subs[0].Type = D3D12_STATE_SUBOBJECT_TYPE_STATE_OBJECT_CONFIG;
    subs[0].pDesc = &cfg_local;
    subs[1].Type = D3D12_STATE_SUBOBJECT_TYPE_HIT_GROUP;
    subs[1].pDesc = &hg;
    desc.Type = D3D12_STATE_OBJECT_TYPE_COLLECTION;
    desc.NumSubobjects = 2;
    desc.pSubobjects = subs;

    hr = d3d12_rt_state_object_create(device, &desc, NULL, &col_partial);
    CHECK(hr == S_OK && col_partial && col_partial->deferred_data != NULL,
            "Uncompiled hit group in ALLOW_LOCAL collection must preserve deferred_data");
    if (col_partial)
        ID3D12StateObject_Release(&col_partial->ID3D12StateObject_iface);

    /* Case B: ALLOW_LOCAL | ALLOW_EXTERNAL with pipelineLibraryGroupHandles == VK_TRUE -> partial deferral path.
     * Case C: pipelineLibraryGroupHandles == VK_FALSE -> hits fail: full deferral path.
     * Verify d3d_destruction_notifier_init ran on BOTH paths! */
    subs[0].pDesc = &cfg_both;
    hr = d3d12_rt_state_object_create(device, &desc, NULL, &col_full);
    CHECK(hr == S_OK && col_full && col_full->deferred_data != NULL,
            "Uncompiled hit group in ALLOW_LOCAL|ALLOW_EXTERNAL collection must defer cleanly");
    if (col_full)
    {
        hr = ID3D12StateObject_QueryInterface(&col_full->ID3D12StateObject_iface,
                &IID_ID3DDestructionNotifier, (void **)&notifier);
        CHECK(hr == S_OK && notifier != NULL, "Expected ID3DDestructionNotifier on deferred collection");
        if (notifier)
        {
            hr = ID3DDestructionNotifier_RegisterDestructionCallback(notifier, mock_destruction_cb, NULL, &cb_id);
            CHECK(hr == S_OK, "Expected RegisterDestructionCallback to succeed");
            ID3DDestructionNotifier_Release(notifier);
            notifier = NULL;
        }
        ID3D12StateObject_Release(&col_full->ID3D12StateObject_iface);
        col_full = NULL;
        CHECK(g_mock.destruction_cb_calls == 1,
                "Expected destruction callback to fire once on deferred collection release, got %u",
                g_mock.destruction_cb_calls);
    }

    device->device_info.pipeline_library_group_handles_features.pipelineLibraryGroupHandles = VK_FALSE;
    hr = d3d12_rt_state_object_create(device, &desc, NULL, &col_full);
    CHECK(hr == S_OK && col_full && col_full->deferred_data != NULL,
            "Uncompiled hit group without pipelineLibraryGroupHandles must hit fail: deferral cleanly");
    if (col_full)
    {
        hr = ID3D12StateObject_QueryInterface(&col_full->ID3D12StateObject_iface,
                &IID_ID3DDestructionNotifier, (void **)&notifier);
        CHECK(hr == S_OK && notifier != NULL, "Expected ID3DDestructionNotifier on fail:-deferred collection");
        if (notifier)
        {
            hr = ID3DDestructionNotifier_RegisterDestructionCallback(notifier, mock_destruction_cb, NULL, &cb_id);
            CHECK(hr == S_OK, "Expected RegisterDestructionCallback to succeed on fail:-deferred collection");
            ID3DDestructionNotifier_Release(notifier);
            notifier = NULL;
        }
        ID3D12StateObject_Release(&col_full->ID3D12StateObject_iface);
        CHECK(g_mock.destruction_cb_calls == 2,
                "Expected destruction callback to fire twice total after fail:-deferred release, got %u",
                g_mock.destruction_cb_calls);
    }

    destroy_mock_device(device);
}

static void test_collection_shader_config_optional_pipeline_config_and_rename(void)
{
    struct d3d12_device *device = create_mock_device();
    struct d3d12_root_signature global_rs, local_rs;
    struct vkd3d_shader_resource_binding global_bindings[4];
    struct vkd3d_shader_resource_binding local_bindings[2];
    struct vkd3d_shader_root_parameter local_params[2];
    struct vkd3d_shader_push_constant_buffer local_consts[2];
    struct d3d12_rt_state_object *col_no_pcfg = NULL;
    struct d3d12_rt_state_object *col_no_scfg_fail = NULL;
    struct d3d12_rt_state_object *col_conflict_shaders = NULL;
    struct d3d12_rt_state_object *col_deferred = NULL;
    struct d3d12_rt_state_object *col_compiled_ext = NULL;
    struct d3d12_rt_state_object *col_wrapper_ext = NULL;
    struct d3d12_rt_state_object *rtpso_from_no_pcfg = NULL;
    struct d3d12_rt_state_object *rtpso_no_pcfg = NULL;
    struct d3d12_rt_state_object *rtpso_renamed = NULL;
    struct d3d12_rt_state_object *rtpso_compiled_rename = NULL;
    struct d3d12_rt_state_object *col_mangled = NULL;
    struct d3d12_rt_state_object *rtpso_mangled = NULL;
    struct d3d12_rt_state_object *col_leak_src = NULL;
    struct d3d12_rt_state_object *rtpso_no_leak = NULL;
    struct d3d12_rt_state_object *col_rdat_hg = NULL;
    struct d3d12_rt_state_object *rtpso_rdat_hg = NULL;
    struct d3d12_root_signature local_rs_empty;
    D3D12_RAYTRACING_SHADER_CONFIG scfg = { 8, 8 };
    D3D12_RAYTRACING_PIPELINE_CONFIG pcfg = { 2 };
    D3D12_RAYTRACING_PIPELINE_CONFIG pcfg_other = { 4 };
    D3D12_RAYTRACING_PIPELINE_CONFIG1 pcfg1 = { 2, D3D12_RAYTRACING_PIPELINE_FLAG_SKIP_TRIANGLES };
    D3D12_STATE_OBJECT_CONFIG cfg_local = { D3D12_STATE_OBJECT_FLAG_ALLOW_LOCAL_DEPENDENCIES_ON_EXTERNAL_DEFINITIONS };
    D3D12_STATE_OBJECT_CONFIG cfg_ext = { D3D12_STATE_OBJECT_FLAG_ALLOW_EXTERNAL_DEPENDENCIES_ON_LOCAL_DEFINITIONS };
    D3D12_DXIL_LIBRARY_DESC lib_inv, lib_default, lib_embedded;
    D3D12_EXPORT_DESC lib_exports[6];
    D3D12_HIT_GROUP_DESC hg_src = { u"SrcHitGroup", D3D12_HIT_GROUP_TYPE_TRIANGLES, u"RayAnyTriangle", u"RayClosest", NULL };
    D3D12_GLOBAL_ROOT_SIGNATURE grs_desc;
    D3D12_LOCAL_ROOT_SIGNATURE lrs_desc, lrs_empty_desc;
    LPCWSTR assoc_exports[1] = { u"SrcHitGroup" };
    D3D12_SUBOBJECT_TO_EXPORTS_ASSOCIATION lrs_assoc;
    D3D12_STATE_SUBOBJECT subs[10];
    D3D12_STATE_OBJECT_DESC desc;
    HRESULT hr;

    /* Global RS matching default.lib_6_3.hlsl: t0 (AS), t1 (SRV), u0 (UAV), b0 (CBV). */
    memset(global_bindings, 0, sizeof(global_bindings));
    global_bindings[0].type = VKD3D_SHADER_DESCRIPTOR_TYPE_SRV;
    global_bindings[0].register_space = 0;
    global_bindings[0].register_index = 0;
    global_bindings[0].register_count = 1;
    global_bindings[0].flags = VKD3D_SHADER_BINDING_FLAG_BUFFER | VKD3D_SHADER_BINDING_FLAG_RAW_VA;
    global_bindings[0].shader_visibility = VKD3D_SHADER_VISIBILITY_ALL;
    global_bindings[0].binding.set = 0;
    global_bindings[0].binding.binding = 0;

    global_bindings[1].type = VKD3D_SHADER_DESCRIPTOR_TYPE_SRV;
    global_bindings[1].register_space = 0;
    global_bindings[1].register_index = 1;
    global_bindings[1].register_count = 1;
    global_bindings[1].flags = VKD3D_SHADER_BINDING_FLAG_BUFFER;
    global_bindings[1].shader_visibility = VKD3D_SHADER_VISIBILITY_ALL;
    global_bindings[1].binding.set = 0;
    global_bindings[1].binding.binding = 1;

    global_bindings[2].type = VKD3D_SHADER_DESCRIPTOR_TYPE_UAV;
    global_bindings[2].register_space = 0;
    global_bindings[2].register_index = 0;
    global_bindings[2].register_count = 1;
    global_bindings[2].flags = VKD3D_SHADER_BINDING_FLAG_BUFFER;
    global_bindings[2].shader_visibility = VKD3D_SHADER_VISIBILITY_ALL;
    global_bindings[2].binding.set = 0;
    global_bindings[2].binding.binding = 2;

    global_bindings[3].type = VKD3D_SHADER_DESCRIPTOR_TYPE_CBV;
    global_bindings[3].register_space = 0;
    global_bindings[3].register_index = 0;
    global_bindings[3].register_count = 1;
    global_bindings[3].flags = VKD3D_SHADER_BINDING_FLAG_BUFFER;
    global_bindings[3].shader_visibility = VKD3D_SHADER_VISIBILITY_ALL;
    global_bindings[3].binding.set = 0;
    global_bindings[3].binding.binding = 3;

    init_mock_rs(&global_rs, device, 0x3333u, global_bindings, ARRAY_SIZE(global_bindings), NULL, 0, NULL, 0);

    /* Local RS matching default.lib_6_3.hlsl: b0 space1, b1 space1 as shader record constants. */
    memset(local_bindings, 0, sizeof(local_bindings));
    memset(local_params, 0, sizeof(local_params));
    memset(local_consts, 0, sizeof(local_consts));

    local_consts[0].register_space = 1;
    local_consts[0].register_index = 0;
    local_consts[0].offset = 0;
    local_consts[0].size = sizeof(uint32_t);
    local_consts[0].shader_visibility = VKD3D_SHADER_VISIBILITY_ALL;

    local_consts[1].register_space = 1;
    local_consts[1].register_index = 1;
    local_consts[1].offset = sizeof(uint32_t);
    local_consts[1].size = sizeof(uint32_t);
    local_consts[1].shader_visibility = VKD3D_SHADER_VISIBILITY_ALL;

    local_params[0].parameter_type = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    local_params[0].constant.constant_index = 0;
    local_params[0].constant.constant_count = 1;
    local_params[1].parameter_type = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    local_params[1].constant.constant_index = 1;
    local_params[1].constant.constant_count = 1;

    init_mock_rs(&local_rs, device, 0x4444u, local_bindings, 0, local_params, 2, local_consts, 2);
    init_mock_rs(&local_rs_empty, device, 0x5555u, NULL, 0, NULL, 0, NULL, 0);

    grs_desc.pGlobalRootSignature = &global_rs.ID3D12RootSignature_iface;
    lrs_desc.pLocalRootSignature = &local_rs.ID3D12RootSignature_iface;
    lrs_empty_desc.pLocalRootSignature = &local_rs_empty.ID3D12RootSignature_iface;

    memset(&lib_inv, 0, sizeof(lib_inv));
    lib_inv.DXILLibrary.pShaderBytecode = collection_handle_invariance_code_dxil;
    lib_inv.DXILLibrary.BytecodeLength = sizeof(collection_handle_invariance_code_dxil);

    /* 1. COLLECTION with shaders + shader_config and NO pipeline_config (and NO ALLOW_LOCAL) MUST defer
     *    (no synthetic depth-0 pipeline_library!), then compile cleanly when linked into RTPSO with depth >= 1. */
    mock_reset();
    subs[0].Type = D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY;
    subs[0].pDesc = &lib_inv;
    subs[1].Type = D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_SHADER_CONFIG;
    subs[1].pDesc = &scfg;
    subs[2].Type = D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE;
    subs[2].pDesc = &grs_desc;
    desc.Type = D3D12_STATE_OBJECT_TYPE_COLLECTION;
    desc.NumSubobjects = 3;
    desc.pSubobjects = subs;

    hr = d3d12_rt_state_object_create(device, &desc, NULL, &col_no_pcfg);
    CHECK(hr == S_OK && col_no_pcfg && col_no_pcfg->has_shader_config && !col_no_pcfg->has_pipeline_config &&
            col_no_pcfg->deferred_data != NULL && col_no_pcfg->pipelines_count == 0 &&
            g_mock.create_rt_pipeline_calls == 0,
            "COLLECTION without pipeline_config must defer without creating depth-0 library (hr=%#x calls=%u)",
            (unsigned)hr, g_mock.create_rt_pipeline_calls);

    if (col_no_pcfg)
    {
        D3D12_EXISTING_COLLECTION_DESC ec_no_pcfg = { &col_no_pcfg->ID3D12StateObject_iface, 0, NULL };
        ID3D12StateObjectProperties *props = NULL;
        void *id_rg;

        subs[0].Type = D3D12_STATE_SUBOBJECT_TYPE_EXISTING_COLLECTION;
        subs[0].pDesc = &ec_no_pcfg;
        subs[1].Type = D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG1;
        subs[1].pDesc = &pcfg1;
        desc.Type = D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE;
        desc.NumSubobjects = 2;
        desc.pSubobjects = subs;

        mock_reset();
        hr = d3d12_rt_state_object_create(device, &desc, NULL, &rtpso_from_no_pcfg);
        CHECK(hr == S_OK && rtpso_from_no_pcfg &&
                g_mock.create_rt_pipeline_calls == 1 && g_mock.last_max_recursion_depth == 2 &&
                g_mock.last_library_count == 0 && g_mock.last_group_count == 3,
                "RTPSO importing deferred pipeline-config-less collection must compile with depth 2 (hr=%#x depth=%u)",
                (unsigned)hr, g_mock.last_max_recursion_depth);
        if (rtpso_from_no_pcfg)
        {
            hr = ID3D12StateObject_QueryInterface(&rtpso_from_no_pcfg->ID3D12StateObject_iface,
                    &IID_ID3D12StateObjectProperties, (void **)&props);
            if (hr == S_OK && props)
            {
                id_rg = ID3D12StateObjectProperties_GetShaderIdentifier(props, u"RayGen");
                CHECK(id_rg != NULL, "Expected RayGen shader identifier from deferred pipeline-config-less collection");
                ID3D12StateObjectProperties_Release(props);
            }
            ID3D12StateObject_Release(&rtpso_from_no_pcfg->ID3D12StateObject_iface);
        }
    }

    /* 1b. COLLECTION with shaders and NO shader_config (and NO ALLOW_LOCAL) MUST fail with E_INVALIDARG. */
    subs[0].Type = D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY;
    subs[0].pDesc = &lib_inv;
    subs[1].Type = D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE;
    subs[1].pDesc = &grs_desc;
    desc.Type = D3D12_STATE_OBJECT_TYPE_COLLECTION;
    desc.NumSubobjects = 2;
    hr = d3d12_rt_state_object_create(device, &desc, NULL, &col_no_scfg_fail);
    CHECK(hr == E_INVALIDARG && !col_no_scfg_fail,
            "COLLECTION with shaders and no shader_config (without ALLOW_LOCAL) must return E_INVALIDARG, got %#x",
            (unsigned)hr);

    /* 1c. COLLECTION with shaders and TWO conflicting PIPELINE_CONFIGs MUST fail with E_INVALIDARG (never defer). */
    subs[0].Type = D3D12_STATE_SUBOBJECT_TYPE_STATE_OBJECT_CONFIG;
    subs[0].pDesc = &cfg_local;
    subs[1].Type = D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY;
    subs[1].pDesc = &lib_inv;
    subs[2].Type = D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_SHADER_CONFIG;
    subs[2].pDesc = &scfg;
    subs[3].Type = D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG;
    subs[3].pDesc = &pcfg;
    subs[4].Type = D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG;
    subs[4].pDesc = &pcfg_other;
    desc.Type = D3D12_STATE_OBJECT_TYPE_COLLECTION;
    desc.NumSubobjects = 5;
    hr = d3d12_rt_state_object_create(device, &desc, NULL, &col_conflict_shaders);
    CHECK(hr == E_INVALIDARG && !col_conflict_shaders,
            "COLLECTION with shaders and conflicting PIPELINE_CONFIGs must return E_INVALIDARG, got %#x",
            (unsigned)hr);

    /* 2. RTPSO with shaders and NO pipeline_config MUST fail with E_INVALIDARG. */
    subs[0].Type = D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY;
    subs[0].pDesc = &lib_inv;
    subs[1].Type = D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_SHADER_CONFIG;
    subs[1].pDesc = &scfg;
    subs[2].Type = D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE;
    subs[2].pDesc = &grs_desc;
    desc.Type = D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE;
    desc.NumSubobjects = 3;
    hr = d3d12_rt_state_object_create(device, &desc, NULL, &rtpso_no_pcfg);
    CHECK(hr == E_INVALIDARG && !rtpso_no_pcfg,
            "RTPSO with shaders and no pipeline_config must return E_INVALIDARG, got %#x", (unsigned)hr);

    /* 3. Deferred COLLECTION (missing shader_config + ALLOW_LOCAL) with a hit group + component shaders +
     *    explicit local RS association on SrcHitGroup, imported into RTPSO with multi-rename of SrcHitGroup
     *    (HG_One, HG_Two) WITHOUT listing RayClosest/RayAnyTriangle in pExports (tests hit-group closure,
     *    multi-rename, and explicit association renaming!). */
    mock_reset();
    memset(&lib_default, 0, sizeof(lib_default));
    lib_default.DXILLibrary.pShaderBytecode = default_code_dxil;
    lib_default.DXILLibrary.BytecodeLength = sizeof(default_code_dxil);
    memset(lib_exports, 0, sizeof(lib_exports));
    lib_exports[0].Name = u"RayGen";
    lib_exports[1].Name = u"RayClosest";
    lib_exports[2].Name = u"RayAnyTriangle";
    lib_default.NumExports = 3;
    lib_default.pExports = lib_exports;

    subs[0].Type = D3D12_STATE_SUBOBJECT_TYPE_STATE_OBJECT_CONFIG;
    subs[0].pDesc = &cfg_local;
    subs[1].Type = D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY;
    subs[1].pDesc = &lib_default;
    subs[2].Type = D3D12_STATE_SUBOBJECT_TYPE_HIT_GROUP;
    subs[2].pDesc = &hg_src;
    subs[3].Type = D3D12_STATE_SUBOBJECT_TYPE_LOCAL_ROOT_SIGNATURE;
    subs[3].pDesc = &lrs_desc;
    lrs_assoc.pSubobjectToAssociate = &subs[3];
    lrs_assoc.NumExports = 1;
    lrs_assoc.pExports = assoc_exports;
    subs[4].Type = D3D12_STATE_SUBOBJECT_TYPE_SUBOBJECT_TO_EXPORTS_ASSOCIATION;
    subs[4].pDesc = &lrs_assoc;

    desc.Type = D3D12_STATE_OBJECT_TYPE_COLLECTION;
    desc.NumSubobjects = 5;
    desc.pSubobjects = subs;
    hr = d3d12_rt_state_object_create(device, &desc, NULL, &col_deferred);
    CHECK(hr == S_OK && col_deferred && col_deferred->deferred_data != NULL,
            "Deferred collection (no shader_config + ALLOW_LOCAL) must succeed (hr=%#x)", (unsigned)hr);

    if (col_deferred)
    {
        D3D12_EXPORT_DESC ec_exports[3];
        D3D12_EXISTING_COLLECTION_DESC ec_desc;
        ID3D12StateObjectProperties *props = NULL;
        void *id_rg, *id_hg1, *id_hg2;

        memset(ec_exports, 0, sizeof(ec_exports));
        ec_exports[0].Name = u"RayGenRenamed";
        ec_exports[0].ExportToRename = u"RayGen";
        ec_exports[1].Name = u"HG_One";
        ec_exports[1].ExportToRename = u"SrcHitGroup";
        ec_exports[2].Name = u"HG_Two";
        ec_exports[2].ExportToRename = u"SrcHitGroup";

        ec_desc.pExistingCollection = &col_deferred->ID3D12StateObject_iface;
        ec_desc.NumExports = 3;
        ec_desc.pExports = ec_exports;

        subs[0].Type = D3D12_STATE_SUBOBJECT_TYPE_EXISTING_COLLECTION;
        subs[0].pDesc = &ec_desc;
        subs[1].Type = D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE;
        subs[1].pDesc = &grs_desc;
        subs[2].Type = D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_SHADER_CONFIG;
        subs[2].pDesc = &scfg;
        subs[3].Type = D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG;
        subs[3].pDesc = &pcfg;

        desc.Type = D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE;
        desc.NumSubobjects = 4;
        desc.pSubobjects = subs;

        mock_reset();
        hr = d3d12_rt_state_object_create(device, &desc, NULL, &rtpso_renamed);
        CHECK(hr == S_OK && rtpso_renamed,
                "RTPSO importing deferred collection with multi-renamed hit group + closure must succeed (hr=%#x)",
                (unsigned)hr);
        if (rtpso_renamed)
        {
            CHECK(g_mock.create_rt_pipeline_calls == 1 && g_mock.last_group_count == 3,
                    "Expected 3 groups (RayGenRenamed, HG_One, HG_Two), got calls=%u groups=%u",
                    g_mock.create_rt_pipeline_calls, g_mock.last_group_count);
            hr = ID3D12StateObject_QueryInterface(&rtpso_renamed->ID3D12StateObject_iface,
                    &IID_ID3D12StateObjectProperties, (void **)&props);
            CHECK(hr == S_OK && props, "Expected StateObjectProperties QI");
            if (props)
            {
                id_rg = ID3D12StateObjectProperties_GetShaderIdentifier(props, u"RayGenRenamed");
                id_hg1 = ID3D12StateObjectProperties_GetShaderIdentifier(props, u"HG_One");
                id_hg2 = ID3D12StateObjectProperties_GetShaderIdentifier(props, u"HG_Two");
                CHECK(id_rg != NULL && id_hg1 != NULL && id_hg2 != NULL,
                        "Expected non-NULL shader identifiers for RayGenRenamed (%p), HG_One (%p), HG_Two (%p)",
                        id_rg, id_hg1, id_hg2);
                ID3D12StateObjectProperties_Release(props);
            }
            ID3D12StateObject_Release(&rtpso_renamed->ID3D12StateObject_iface);
        }
    }

    /* 4. Compiled collection with ALLOW_EXTERNAL_DEPENDENCIES_ON_LOCAL_DEFINITIONS (with pipeline_config so it
     *    compiles a real Vulkan pipeline_library) imported with num_exports > 0 renaming RayClosest -> AliasedCHS,
     *    consumed by a hit group in the RTPSO! Also tests MUST-FIX #5 (wrapper ALLOW_EXTERNAL collection importing
     *    compiled sub-collection does not set deferred_data and drop pipeline_library). */
    mock_reset();
    memset(&lib_default, 0, sizeof(lib_default));
    lib_default.DXILLibrary.pShaderBytecode = default_code_dxil;
    lib_default.DXILLibrary.BytecodeLength = sizeof(default_code_dxil);
    memset(lib_exports, 0, sizeof(lib_exports));
    lib_exports[0].Name = u"RayClosest";
    lib_default.NumExports = 1;
    lib_default.pExports = lib_exports;

    subs[0].Type = D3D12_STATE_SUBOBJECT_TYPE_STATE_OBJECT_CONFIG;
    subs[0].pDesc = &cfg_ext;
    subs[1].Type = D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY;
    subs[1].pDesc = &lib_default;
    subs[2].Type = D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE;
    subs[2].pDesc = &grs_desc;
    subs[3].Type = D3D12_STATE_SUBOBJECT_TYPE_LOCAL_ROOT_SIGNATURE;
    subs[3].pDesc = &lrs_desc;
    subs[4].Type = D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_SHADER_CONFIG;
    subs[4].pDesc = &scfg;
    subs[5].Type = D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG;
    subs[5].pDesc = &pcfg;

    desc.Type = D3D12_STATE_OBJECT_TYPE_COLLECTION;
    desc.NumSubobjects = 6;
    desc.pSubobjects = subs;
    hr = d3d12_rt_state_object_create(device, &desc, NULL, &col_compiled_ext);
    CHECK(hr == S_OK && col_compiled_ext && col_compiled_ext->deferred_data == NULL &&
            col_compiled_ext->entry_points_count == 1 && g_mock.create_rt_pipeline_calls == 1,
            "Compiled ALLOW_EXTERNAL collection with RayClosest must compile pipeline_library (hr=%#x)", (unsigned)hr);

    if (col_compiled_ext)
    {
        D3D12_EXPORT_DESC ec_rename = { u"AliasedCHS", u"RayClosest", D3D12_EXPORT_FLAG_NONE };
        D3D12_EXISTING_COLLECTION_DESC ec_desc = { &col_compiled_ext->ID3D12StateObject_iface, 1, &ec_rename };
        D3D12_EXISTING_COLLECTION_DESC ec_wrap = { &col_compiled_ext->ID3D12StateObject_iface, 0, NULL };
        D3D12_HIT_GROUP_DESC hg_ext = { u"ExtHitGroup", D3D12_HIT_GROUP_TYPE_TRIANGLES, NULL, u"AliasedCHS", NULL };
        ID3D12StateObjectProperties *props = NULL;
        void *id_hg;

        /* MUST-FIX #5: ALLOW_EXTERNAL collection importing compiled sub-collection (0 local entry_points,
         * 0 exports, associations > 0, collections_count == 1) must NOT set deferred_data and drop pipeline_library. */
        mock_reset();
        subs[0].Type = D3D12_STATE_SUBOBJECT_TYPE_STATE_OBJECT_CONFIG;
        subs[0].pDesc = &cfg_ext;
        subs[1].Type = D3D12_STATE_SUBOBJECT_TYPE_EXISTING_COLLECTION;
        subs[1].pDesc = &ec_wrap;
        subs[2].Type = D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE;
        subs[2].pDesc = &grs_desc;
        desc.Type = D3D12_STATE_OBJECT_TYPE_COLLECTION;
        desc.NumSubobjects = 3;
        desc.pSubobjects = subs;
        hr = d3d12_rt_state_object_create(device, &desc, NULL, &col_wrapper_ext);
        CHECK(hr == S_OK && col_wrapper_ext && col_wrapper_ext->deferred_data == NULL &&
                g_mock.create_rt_pipeline_calls == 1 && g_mock.last_library_count == 1,
                "ALLOW_EXTERNAL collection importing compiled sub-collection must preserve pipeline_library (hr=%#x)",
                (unsigned)hr);
        if (col_wrapper_ext)
            ID3D12StateObject_Release(&col_wrapper_ext->ID3D12StateObject_iface);

        subs[0].Type = D3D12_STATE_SUBOBJECT_TYPE_EXISTING_COLLECTION;
        subs[0].pDesc = &ec_desc;
        subs[1].Type = D3D12_STATE_SUBOBJECT_TYPE_HIT_GROUP;
        subs[1].pDesc = &hg_ext;
        subs[2].Type = D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE;
        subs[2].pDesc = &grs_desc;
        subs[3].Type = D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG;
        subs[3].pDesc = &pcfg;

        desc.Type = D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE;
        desc.NumSubobjects = 4;
        desc.pSubobjects = subs;

        mock_reset();
        hr = d3d12_rt_state_object_create(device, &desc, NULL, &rtpso_compiled_rename);
        CHECK(hr == S_OK && rtpso_compiled_rename,
                "RTPSO resolving hit group from compiled collection with renamed export must succeed (hr=%#x)",
                (unsigned)hr);
        if (rtpso_compiled_rename)
        {
            CHECK(g_mock.create_rt_pipeline_calls == 1 && g_mock.last_library_count == 1 &&
                    g_mock.last_group_count == 1 &&
                    g_mock.last_groups[0].closestHitShader != VK_SHADER_UNUSED_KHR,
                    "Expected ExtHitGroup to resolve AliasedCHS from compiled collection library");
            hr = ID3D12StateObject_QueryInterface(&rtpso_compiled_rename->ID3D12StateObject_iface,
                    &IID_ID3D12StateObjectProperties, (void **)&props);
            if (hr == S_OK && props)
            {
                id_hg = ID3D12StateObjectProperties_GetShaderIdentifier(props, u"ExtHitGroup");
                CHECK(id_hg != NULL, "Expected non-NULL shader identifier for ExtHitGroup");
                ID3D12StateObjectProperties_Release(props);
            }
            ID3D12StateObject_Release(&rtpso_compiled_rename->ID3D12StateObject_iface);
        }
        ID3D12StateObject_Release(&col_compiled_ext->ID3D12StateObject_iface);
    }

    /* 5. SHOULD-FIX #1: Deferred collection imported with num_exports > 0 without rename (ExportToRename == NULL)
     *    preserves mangled_entry_point so a hit group referencing the mangled name still resolves. */
    mock_reset();
    memset(&lib_default, 0, sizeof(lib_default));
    lib_default.DXILLibrary.pShaderBytecode = default_code_dxil;
    lib_default.DXILLibrary.BytecodeLength = sizeof(default_code_dxil);
    subs[0].Type = D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY;
    subs[0].pDesc = &lib_default;
    subs[1].Type = D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_SHADER_CONFIG;
    subs[1].pDesc = &scfg;
    subs[2].Type = D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE;
    subs[2].pDesc = &grs_desc;
    subs[3].Type = D3D12_STATE_SUBOBJECT_TYPE_LOCAL_ROOT_SIGNATURE;
    subs[3].pDesc = &lrs_desc;
    desc.Type = D3D12_STATE_OBJECT_TYPE_COLLECTION;
    desc.NumSubobjects = 4;
    desc.pSubobjects = subs;
    hr = d3d12_rt_state_object_create(device, &desc, NULL, &col_mangled);
    CHECK(hr == S_OK && col_mangled && col_mangled->deferred_data != NULL,
            "Deferred collection for mangled-name test must succeed");
    if (col_mangled)
    {
        D3D12_EXPORT_DESC ec_unrenamed = { u"RayClosest", NULL, D3D12_EXPORT_FLAG_NONE };
        D3D12_EXISTING_COLLECTION_DESC ec_desc = { &col_mangled->ID3D12StateObject_iface, 1, &ec_unrenamed };
        D3D12_HIT_GROUP_DESC hg_mangled = {
            u"MangledHG", D3D12_HIT_GROUP_TYPE_TRIANGLES, NULL,
            u"\x01?RayClosest@@YAXURayPayload@@UBuiltInTriangleIntersectionAttributes@@@Z", NULL
        };
        subs[0].Type = D3D12_STATE_SUBOBJECT_TYPE_EXISTING_COLLECTION;
        subs[0].pDesc = &ec_desc;
        subs[1].Type = D3D12_STATE_SUBOBJECT_TYPE_HIT_GROUP;
        subs[1].pDesc = &hg_mangled;
        subs[2].Type = D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG;
        subs[2].pDesc = &pcfg;
        desc.Type = D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE;
        desc.NumSubobjects = 3;
        mock_reset();
        hr = d3d12_rt_state_object_create(device, &desc, NULL, &rtpso_mangled);
        CHECK(hr == S_OK && rtpso_mangled && g_mock.last_group_count == 1 &&
                g_mock.last_groups[0].closestHitShader != VK_SHADER_UNUSED_KHR,
                "Un-renamed deferred export must preserve mangled_entry_point for hit group lookup (hr=%#x)",
                (unsigned)hr);
        if (rtpso_mangled)
            ID3D12StateObject_Release(&rtpso_mangled->ID3D12StateObject_iface);
        ID3D12StateObject_Release(&col_mangled->ID3D12StateObject_iface);
    }

    /* 6. SHOULD-FIX #2: Filtered/renamed explicit association in a deferred collection must NOT leak under
     *    the old export name onto an unrelated parent export with the same name. */
    mock_reset();
    memset(&lib_default, 0, sizeof(lib_default));
    lib_default.DXILLibrary.pShaderBytecode = default_code_dxil;
    lib_default.DXILLibrary.BytecodeLength = sizeof(default_code_dxil);
    memset(lib_exports, 0, sizeof(lib_exports));
    lib_exports[0].Name = u"RayMiss";
    lib_exports[1].Name = u"RayClosest";
    lib_default.NumExports = 2;
    lib_default.pExports = lib_exports;
    {
        LPCWSTR bad_chs_export[1] = { u"RayClosest" };
        LPCWSTR good_miss_export[1] = { u"RayMiss" };
        D3D12_SUBOBJECT_TO_EXPORTS_ASSOCIATION bad_chs_assoc;
        D3D12_SUBOBJECT_TO_EXPORTS_ASSOCIATION good_miss_assoc;

        subs[0].Type = D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY;
        subs[0].pDesc = &lib_default;
        subs[1].Type = D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_SHADER_CONFIG;
        subs[1].pDesc = &scfg;
        subs[2].Type = D3D12_STATE_SUBOBJECT_TYPE_LOCAL_ROOT_SIGNATURE;
        subs[2].pDesc = &lrs_empty_desc;
        bad_chs_assoc.pSubobjectToAssociate = &subs[2];
        bad_chs_assoc.NumExports = 1;
        bad_chs_assoc.pExports = bad_chs_export;
        subs[3].Type = D3D12_STATE_SUBOBJECT_TYPE_SUBOBJECT_TO_EXPORTS_ASSOCIATION;
        subs[3].pDesc = &bad_chs_assoc;
        subs[4].Type = D3D12_STATE_SUBOBJECT_TYPE_LOCAL_ROOT_SIGNATURE;
        subs[4].pDesc = &lrs_desc;
        good_miss_assoc.pSubobjectToAssociate = &subs[4];
        good_miss_assoc.NumExports = 1;
        good_miss_assoc.pExports = good_miss_export;
        subs[5].Type = D3D12_STATE_SUBOBJECT_TYPE_SUBOBJECT_TO_EXPORTS_ASSOCIATION;
        subs[5].pDesc = &good_miss_assoc;
        desc.Type = D3D12_STATE_OBJECT_TYPE_COLLECTION;
        desc.NumSubobjects = 6;
        desc.pSubobjects = subs;
        hr = d3d12_rt_state_object_create(device, &desc, NULL, &col_leak_src);
        CHECK(hr == S_OK && col_leak_src && col_leak_src->deferred_data != NULL,
                "Deferred collection for no-leak test must succeed");
    }
    if (col_leak_src)
    {
        /* Import ONLY RayMiss from col_leak_src (filtering RayClosest out), while the parent RTPSO defines
         * its own RayClosest with lrs_desc (requires b0/b1 space1). If col_leak_src leaked lrs_empty_desc ->
         * RayClosest, the conflict would drop RayClosest's local RS to NULL and fail DXIL compile! */
        D3D12_EXPORT_DESC ec_only_miss = { u"RayMiss", NULL, D3D12_EXPORT_FLAG_NONE };
        D3D12_EXISTING_COLLECTION_DESC ec_desc = { &col_leak_src->ID3D12StateObject_iface, 1, &ec_only_miss };
        D3D12_EXPORT_DESC parent_chs_export = { u"RayClosest", NULL, D3D12_EXPORT_FLAG_NONE };
        D3D12_DXIL_LIBRARY_DESC parent_lib = { { default_code_dxil, sizeof(default_code_dxil) }, 1, &parent_chs_export };
        LPCWSTR parent_chs_names[1] = { u"RayClosest" };
        D3D12_SUBOBJECT_TO_EXPORTS_ASSOCIATION parent_chs_assoc;

        subs[0].Type = D3D12_STATE_SUBOBJECT_TYPE_EXISTING_COLLECTION;
        subs[0].pDesc = &ec_desc;
        subs[1].Type = D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY;
        subs[1].pDesc = &parent_lib;
        subs[2].Type = D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE;
        subs[2].pDesc = &grs_desc;
        subs[3].Type = D3D12_STATE_SUBOBJECT_TYPE_LOCAL_ROOT_SIGNATURE;
        subs[3].pDesc = &lrs_desc;
        parent_chs_assoc.pSubobjectToAssociate = &subs[3];
        parent_chs_assoc.NumExports = 1;
        parent_chs_assoc.pExports = parent_chs_names;
        subs[4].Type = D3D12_STATE_SUBOBJECT_TYPE_SUBOBJECT_TO_EXPORTS_ASSOCIATION;
        subs[4].pDesc = &parent_chs_assoc;
        subs[5].Type = D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG;
        subs[5].pDesc = &pcfg;
        desc.Type = D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE;
        desc.NumSubobjects = 6;
        desc.pSubobjects = subs;

        mock_reset();
        hr = d3d12_rt_state_object_create(device, &desc, NULL, &rtpso_no_leak);
        CHECK(hr == S_OK && rtpso_no_leak,
                "Filtered deferred export explicit association must not leak onto parent RayClosest (hr=%#x)",
                (unsigned)hr);
        if (rtpso_no_leak)
            ID3D12StateObject_Release(&rtpso_no_leak->ID3D12StateObject_iface);
        ID3D12StateObject_Release(&col_leak_src->ID3D12StateObject_iface);
    }

    /* 7. SHOULD-FIX #3: DXIL RDAT hit-group subobject (thg in embedded_subobject.lib_6_3.hlsl) must not be
     *    duplicated by the deferred->subobjects loop when imported with a rename. */
    mock_reset();
    memset(&lib_embedded, 0, sizeof(lib_embedded));
    lib_embedded.DXILLibrary.pShaderBytecode = embedded_subobject_code_dxil;
    lib_embedded.DXILLibrary.BytecodeLength = sizeof(embedded_subobject_code_dxil);
    memset(lib_exports, 0, sizeof(lib_exports));
    lib_exports[0].Name = u"thg";
    lib_exports[1].Name = u"RayClosestHit";
    lib_exports[2].Name = u"config";
    lib_exports[3].Name = u"grs";
    lib_exports[4].Name = u"lrs_other1";
    lib_exports[5].Name = u"exports3";
    lib_embedded.NumExports = 6;
    lib_embedded.pExports = lib_exports;
    subs[0].Type = D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY;
    subs[0].pDesc = &lib_embedded;
    desc.Type = D3D12_STATE_OBJECT_TYPE_COLLECTION;
    desc.NumSubobjects = 1;
    desc.pSubobjects = subs;
    hr = d3d12_rt_state_object_create(device, &desc, NULL, &col_rdat_hg);
    CHECK(hr == S_OK && col_rdat_hg && col_rdat_hg->deferred_data != NULL,
            "Deferred collection with RDAT hit group (no pipeline_config) must succeed (hr=%#x)", (unsigned)hr);
    if (col_rdat_hg)
    {
        D3D12_EXPORT_DESC ec_rdat_rename = { u"thg_renamed", u"thg", D3D12_EXPORT_FLAG_NONE };
        D3D12_EXISTING_COLLECTION_DESC ec_desc = { &col_rdat_hg->ID3D12StateObject_iface, 1, &ec_rdat_rename };
        ID3D12StateObjectProperties *props = NULL;
        void *id_renamed, *id_old;

        subs[0].Type = D3D12_STATE_SUBOBJECT_TYPE_EXISTING_COLLECTION;
        subs[0].pDesc = &ec_desc;
        subs[1].Type = D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG;
        subs[1].pDesc = &pcfg;
        desc.Type = D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE;
        desc.NumSubobjects = 2;
        desc.pSubobjects = subs;

        mock_reset();
        hr = d3d12_rt_state_object_create(device, &desc, NULL, &rtpso_rdat_hg);
        CHECK(hr == S_OK && rtpso_rdat_hg && g_mock.last_group_count == 1,
                "Renamed RDAT hit group must emit exactly 1 group without duplication (hr=%#x groups=%u)",
                (unsigned)hr, g_mock.last_group_count);
        if (rtpso_rdat_hg)
        {
            hr = ID3D12StateObject_QueryInterface(&rtpso_rdat_hg->ID3D12StateObject_iface,
                    &IID_ID3D12StateObjectProperties, (void **)&props);
            if (hr == S_OK && props)
            {
                id_renamed = ID3D12StateObjectProperties_GetShaderIdentifier(props, u"thg_renamed");
                id_old = ID3D12StateObjectProperties_GetShaderIdentifier(props, u"thg");
                CHECK(id_renamed != NULL && id_old == NULL,
                        "Expected thg_renamed (%p) present and original thg (%p) absent", id_renamed, id_old);
                ID3D12StateObjectProperties_Release(props);
            }
            ID3D12StateObject_Release(&rtpso_rdat_hg->ID3D12StateObject_iface);
        }
        ID3D12StateObject_Release(&col_rdat_hg->ID3D12StateObject_iface);
    }

    if (col_deferred)
        ID3D12StateObject_Release(&col_deferred->ID3D12StateObject_iface);
    if (col_no_pcfg)
        ID3D12StateObject_Release(&col_no_pcfg->ID3D12StateObject_iface);
    destroy_mock_device(device);
}

static void test_dxil_library_exports_overloads_mangling_and_helpers(void)
{
    struct d3d12_device *device = create_mock_device();
    D3D12_RAYTRACING_SHADER_CONFIG scfg = { 16, 8 };
    D3D12_RAYTRACING_PIPELINE_CONFIG pcfg = { 1 };
    D3D12_STATE_SUBOBJECT subs[4];
    D3D12_STATE_OBJECT_DESC desc;
    D3D12_DXIL_LIBRARY_DESC lib;
    struct vkd3d_shader_library_entry_point *entries = NULL;
    struct vkd3d_shader_library_subobject *subobjects = NULL;
    size_t entries_size = 0, entries_count = 0;
    size_t subobjects_size = 0, subobjects_count = 0;
    struct d3d12_rt_state_object *rtpso = NULL;
    ID3D12StateObjectProperties *props = NULL;
    HRESULT hr;
    int ret;

    /* 1. Mangled-only exports with and without leading 0x01: plain_entry_point == NULL,
     *    mangled_entry_point populated, GetShaderIdentifier matches with and without 0x01. */
    {
        D3D12_EXPORT_DESC exports[2] = {
            { u"?RayGen@@YAXXZ", NULL, D3D12_EXPORT_FLAG_NONE },
            { u"\x01?OverloadedMiss@@YAXUPayloadA@@@Z", NULL, D3D12_EXPORT_FLAG_NONE },
        };
        memset(&lib, 0, sizeof(lib));
        lib.DXILLibrary.pShaderBytecode = rt_so_exports_fixture_code;
        lib.DXILLibrary.BytecodeLength = sizeof(rt_so_exports_fixture_code);
        lib.NumExports = 2;
        lib.pExports = exports;

        ret = vkd3d_shader_dxil_append_library_entry_points_and_subobjects(&lib, 0,
                &entries, &entries_size, &entries_count,
                &subobjects, &subobjects_size, &subobjects_count);
        CHECK(ret == VKD3D_OK && entries_count == 2,
                "Mangled exports (with/without 0x01) must resolve 2 entries (ret=%d count=%zu)",
                ret, entries_count);
        if (entries_count == 2)
        {
            CHECK(entries[0].plain_entry_point == NULL && entries[0].mangled_entry_point != NULL,
                    "Mangled-only RayGen must have NULL plain_entry_point and non-NULL mangled_entry_point");
            CHECK(entries[1].plain_entry_point == NULL && entries[1].mangled_entry_point != NULL,
                    "Mangled-only OverloadedMiss must have NULL plain_entry_point and non-NULL mangled_entry_point");
        }
        vkd3d_shader_dxil_free_library_entry_points(entries, entries_count);
        vkd3d_shader_dxil_free_library_subobjects(subobjects, subobjects_count);
        entries = NULL; entries_size = 0; entries_count = 0;
        subobjects = NULL; subobjects_size = 0; subobjects_count = 0;

        subs[0].Type = D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY;
        subs[0].pDesc = &lib;
        subs[1].Type = D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_SHADER_CONFIG;
        subs[1].pDesc = &scfg;
        subs[2].Type = D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG;
        subs[2].pDesc = &pcfg;
        desc.Type = D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE;
        desc.NumSubobjects = 3;
        desc.pSubobjects = subs;

        mock_reset();
        hr = d3d12_rt_state_object_create(device, &desc, NULL, &rtpso);
        CHECK(hr == S_OK && rtpso && g_mock.last_group_count == 2,
                "RTPSO with mangled-only exports must succeed with 2 groups (hr=%#x groups=%u)",
                (unsigned)hr, g_mock.last_group_count);
        if (rtpso)
        {
            hr = ID3D12StateObject_QueryInterface(&rtpso->ID3D12StateObject_iface,
                    &IID_ID3D12StateObjectProperties, (void **)&props);
            if (hr == S_OK && props)
            {
                void *id_rg_01 = ID3D12StateObjectProperties_GetShaderIdentifier(props, u"\x01?RayGen@@YAXXZ");
                void *id_rg_no01 = ID3D12StateObjectProperties_GetShaderIdentifier(props, u"?RayGen@@YAXXZ");
                void *id_rg_plain = ID3D12StateObjectProperties_GetShaderIdentifier(props, u"RayGen");
                void *id_miss_01 = ID3D12StateObjectProperties_GetShaderIdentifier(props, u"\x01?OverloadedMiss@@YAXUPayloadA@@@Z");
                void *id_miss_no01 = ID3D12StateObjectProperties_GetShaderIdentifier(props, u"?OverloadedMiss@@YAXUPayloadA@@@Z");
                CHECK(id_rg_01 != NULL && id_rg_01 == id_rg_no01 && id_rg_plain == NULL,
                        "Mangled-only RayGen must resolve with/without 0x01 and not by plain name");
                CHECK(id_miss_01 != NULL && id_miss_01 == id_miss_no01 && id_miss_01 != id_rg_01,
                        "Mangled-only OverloadedMiss must resolve with/without 0x01");
                ID3D12StateObjectProperties_Release(props);
                props = NULL;
            }
            ID3D12StateObject_Release(&rtpso->ID3D12StateObject_iface);
            rtpso = NULL;
        }
    }

    /* 2. Multi-overload unmangled export: Name = OverloadedMiss emits BOTH overloads. */
    {
        D3D12_EXPORT_DESC exports[1] = {
            { u"OverloadedMiss", NULL, D3D12_EXPORT_FLAG_NONE },
        };
        memset(&lib, 0, sizeof(lib));
        lib.DXILLibrary.pShaderBytecode = rt_so_exports_fixture_code;
        lib.DXILLibrary.BytecodeLength = sizeof(rt_so_exports_fixture_code);
        lib.NumExports = 1;
        lib.pExports = exports;

        ret = vkd3d_shader_dxil_append_library_entry_points_and_subobjects(&lib, 0,
                &entries, &entries_size, &entries_count,
                &subobjects, &subobjects_size, &subobjects_count);
        CHECK(ret == VKD3D_OK && entries_count == 2,
                "Unmangled OverloadedMiss must emit both overloads (ret=%d count=%zu)",
                ret, entries_count);
        if (entries_count == 2)
        {
            CHECK(vkd3d_export_strequal(entries[0].plain_entry_point, u"OverloadedMiss") &&
                    vkd3d_export_strequal(entries[1].plain_entry_point, u"OverloadedMiss") &&
                    entries[0].mangled_entry_point && entries[1].mangled_entry_point &&
                    !vkd3d_export_strequal(entries[0].mangled_entry_point, entries[1].mangled_entry_point),
                    "Both OverloadedMiss entries must share plain name and keep distinct mangled names");
        }
        vkd3d_shader_dxil_free_library_entry_points(entries, entries_count);
        vkd3d_shader_dxil_free_library_subobjects(subobjects, subobjects_count);
        entries = NULL; entries_size = 0; entries_count = 0;
        subobjects = NULL; subobjects_size = 0; subobjects_count = 0;

        subs[0].Type = D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY;
        subs[0].pDesc = &lib;
        subs[1].Type = D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_SHADER_CONFIG;
        subs[1].pDesc = &scfg;
        subs[2].Type = D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG;
        subs[2].pDesc = &pcfg;
        desc.Type = D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE;
        desc.NumSubobjects = 3;
        desc.pSubobjects = subs;

        mock_reset();
        hr = d3d12_rt_state_object_create(device, &desc, NULL, &rtpso);
        CHECK(hr == S_OK && rtpso && g_mock.last_group_count == 2,
                "RTPSO with overloaded miss export must emit 2 groups (hr=%#x groups=%u)",
                (unsigned)hr, g_mock.last_group_count);
        if (rtpso)
        {
            hr = ID3D12StateObject_QueryInterface(&rtpso->ID3D12StateObject_iface,
                    &IID_ID3D12StateObjectProperties, (void **)&props);
            if (hr == S_OK && props)
            {
                void *id_a = ID3D12StateObjectProperties_GetShaderIdentifier(props, u"?OverloadedMiss@@YAXUPayloadA@@@Z");
                void *id_b = ID3D12StateObjectProperties_GetShaderIdentifier(props, u"\x01?OverloadedMiss@@YAXUPayloadB@@@Z");
                CHECK(id_a != NULL && id_b != NULL && id_a != id_b,
                        "OverloadedMiss must yield distinct identifiers for PayloadA (%p) and PayloadB (%p)",
                        id_a, id_b);
                ID3D12StateObjectProperties_Release(props);
                props = NULL;
            }
            ID3D12StateObject_Release(&rtpso->ID3D12StateObject_iface);
            rtpso = NULL;
        }
    }

    /* 3. ExportToRename re-mangling: both unmangled multi-overload rename and specific mangled rename. */
    {
        D3D12_EXPORT_DESC exports[2] = {
            { u"RenamedMiss", u"OverloadedMiss", D3D12_EXPORT_FLAG_NONE },
            { u"SingleMiss", u"?OverloadedMiss@@YAXUPayloadB@@@Z", D3D12_EXPORT_FLAG_NONE },
        };
        memset(&lib, 0, sizeof(lib));
        lib.DXILLibrary.pShaderBytecode = rt_so_exports_fixture_code;
        lib.DXILLibrary.BytecodeLength = sizeof(rt_so_exports_fixture_code);
        lib.NumExports = 2;
        lib.pExports = exports;

        ret = vkd3d_shader_dxil_append_library_entry_points_and_subobjects(&lib, 0,
                &entries, &entries_size, &entries_count,
                &subobjects, &subobjects_size, &subobjects_count);
        CHECK(ret == VKD3D_OK && entries_count == 3,
                "Renamed multi-overload + single mangled rename must emit 3 entries (ret=%d count=%zu)",
                ret, entries_count);
        if (entries_count == 3)
        {
            bool saw_ren_a = false, saw_ren_b = false, saw_single_b = false;
            size_t i;
            for (i = 0; i < entries_count; i++)
            {
                if (vkd3d_export_strequal(entries[i].plain_entry_point, u"RenamedMiss") &&
                        vkd3d_export_strequal(entries[i].mangled_entry_point, u"\x01?RenamedMiss@@YAXUPayloadA@@@Z"))
                    saw_ren_a = true;
                if (vkd3d_export_strequal(entries[i].plain_entry_point, u"RenamedMiss") &&
                        vkd3d_export_strequal(entries[i].mangled_entry_point, u"\x01?RenamedMiss@@YAXUPayloadB@@@Z"))
                    saw_ren_b = true;
                if (vkd3d_export_strequal(entries[i].plain_entry_point, u"SingleMiss") &&
                        vkd3d_export_strequal(entries[i].mangled_entry_point, u"\x01?SingleMiss@@YAXUPayloadB@@@Z"))
                    saw_single_b = true;
            }
            CHECK(saw_ren_a && saw_ren_b && saw_single_b,
                    "Expected remangled aliases RenamedMiss(A=%d,B=%d) and SingleMiss(B=%d)",
                    saw_ren_a, saw_ren_b, saw_single_b);
        }
        vkd3d_shader_dxil_free_library_entry_points(entries, entries_count);
        vkd3d_shader_dxil_free_library_subobjects(subobjects, subobjects_count);
        entries = NULL; entries_size = 0; entries_count = 0;
        subobjects = NULL; subobjects_size = 0; subobjects_count = 0;

        subs[0].Type = D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY;
        subs[0].pDesc = &lib;
        subs[1].Type = D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_SHADER_CONFIG;
        subs[1].pDesc = &scfg;
        subs[2].Type = D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG;
        subs[2].pDesc = &pcfg;
        desc.Type = D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE;
        desc.NumSubobjects = 3;
        desc.pSubobjects = subs;

        mock_reset();
        hr = d3d12_rt_state_object_create(device, &desc, NULL, &rtpso);
        CHECK(hr == S_OK && rtpso && g_mock.last_group_count == 3,
                "RTPSO with renamed overloads must succeed with 3 groups (hr=%#x groups=%u)",
                (unsigned)hr, g_mock.last_group_count);
        if (rtpso)
        {
            hr = ID3D12StateObject_QueryInterface(&rtpso->ID3D12StateObject_iface,
                    &IID_ID3D12StateObjectProperties, (void **)&props);
            if (hr == S_OK && props)
            {
                void *id_s = ID3D12StateObjectProperties_GetShaderIdentifier(props, u"SingleMiss");
                void *id_sm = ID3D12StateObjectProperties_GetShaderIdentifier(props, u"?SingleMiss@@YAXUPayloadB@@@Z");
                void *id_ra = ID3D12StateObjectProperties_GetShaderIdentifier(props, u"\x01?RenamedMiss@@YAXUPayloadA@@@Z");
                void *id_rb = ID3D12StateObjectProperties_GetShaderIdentifier(props, u"?RenamedMiss@@YAXUPayloadB@@@Z");
                CHECK(id_s != NULL && id_s == id_sm && id_ra != NULL && id_rb != NULL && id_ra != id_rb,
                        "Remangled renamed exports must resolve via GetShaderIdentifier");
                ID3D12StateObjectProperties_Release(props);
                props = NULL;
            }
            ID3D12StateObject_Release(&rtpso->ID3D12StateObject_iface);
            rtpso = NULL;
        }
    }

    /* 4. Non-shader exported helper functions (plain, namespaced, nested, back-ref, mangled with/without 0x01)
     *    are skipped cleanly; namespaced shader NS::NsMiss resolves via GetShaderIdentifier; missing export fails. */
    {
        D3D12_EXPORT_DESC exports[9] = {
            { u"RayGen", NULL, D3D12_EXPORT_FLAG_NONE },
            { u"NS::NsMiss", NULL, D3D12_EXPORT_FLAG_NONE },
            { u"ExportHelper", NULL, D3D12_EXPORT_FLAG_NONE },
            { u"NS::NsHelper", NULL, D3D12_EXPORT_FLAG_NONE },
            { u"Outer::Inner::NestedHelper", NULL, D3D12_EXPORT_FLAG_NONE },
            { u"Foo::Foo", NULL, D3D12_EXPORT_FLAG_NONE },
            { u"?ExportHelper@@YAMM@Z", NULL, D3D12_EXPORT_FLAG_NONE },
            { u"\x01?NsHelper@NS@@YAMM@Z", NULL, D3D12_EXPORT_FLAG_NONE },
            { u"?Foo@0@YAMM@Z", NULL, D3D12_EXPORT_FLAG_NONE },
        };
        memset(&lib, 0, sizeof(lib));
        lib.DXILLibrary.pShaderBytecode = rt_so_exports_fixture_code;
        lib.DXILLibrary.BytecodeLength = sizeof(rt_so_exports_fixture_code);
        lib.NumExports = 9;
        lib.pExports = exports;

        ret = vkd3d_shader_dxil_append_library_entry_points_and_subobjects(&lib, 0,
                &entries, &entries_size, &entries_count,
                &subobjects, &subobjects_size, &subobjects_count);
        CHECK(ret == VKD3D_OK && entries_count == 2,
                "Non-shader helpers (including NS::, Outer::Inner::, Foo::Foo) must skip cleanly leaving 2 shaders (ret=%d count=%zu)",
                ret, entries_count);
        vkd3d_shader_dxil_free_library_entry_points(entries, entries_count);
        vkd3d_shader_dxil_free_library_subobjects(subobjects, subobjects_count);
        entries = NULL; entries_size = 0; entries_count = 0;
        subobjects = NULL; subobjects_size = 0; subobjects_count = 0;

        subs[0].Type = D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY;
        subs[0].pDesc = &lib;
        subs[1].Type = D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_SHADER_CONFIG;
        subs[1].pDesc = &scfg;
        subs[2].Type = D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG;
        subs[2].pDesc = &pcfg;
        desc.Type = D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE;
        desc.NumSubobjects = 3;
        desc.pSubobjects = subs;

        mock_reset();
        hr = d3d12_rt_state_object_create(device, &desc, NULL, &rtpso);
        CHECK(hr == S_OK && rtpso && g_mock.last_group_count == 2,
                "RTPSO with skipped helpers and NS::NsMiss must succeed (hr=%#x groups=%u)",
                (unsigned)hr, g_mock.last_group_count);
        if (rtpso)
        {
            hr = ID3D12StateObject_QueryInterface(&rtpso->ID3D12StateObject_iface,
                    &IID_ID3D12StateObjectProperties, (void **)&props);
            if (hr == S_OK && props)
            {
                void *id_ns = ID3D12StateObjectProperties_GetShaderIdentifier(props, u"NS::NsMiss");
                CHECK(id_ns != NULL,
                        "Namespaced shader NS::NsMiss must resolve via GetShaderIdentifier (not split as subtype)");
                ID3D12StateObjectProperties_Release(props);
                props = NULL;
            }
            ID3D12StateObject_Release(&rtpso->ID3D12StateObject_iface);
            rtpso = NULL;
        }
    }

    /* 5. Genuinely missing export name must still fail with VKD3D_ERROR_INVALID_ARGUMENT / E_INVALIDARG. */
    {
        D3D12_EXPORT_DESC bad_export = { u"DefinitelyMissingFunction", NULL, D3D12_EXPORT_FLAG_NONE };
        memset(&lib, 0, sizeof(lib));
        lib.DXILLibrary.pShaderBytecode = rt_so_exports_fixture_code;
        lib.DXILLibrary.BytecodeLength = sizeof(rt_so_exports_fixture_code);
        lib.NumExports = 1;
        lib.pExports = &bad_export;

        ret = vkd3d_shader_dxil_append_library_entry_points_and_subobjects(&lib, 0,
                &entries, &entries_size, &entries_count,
                &subobjects, &subobjects_size, &subobjects_count);
        CHECK(ret == VKD3D_ERROR_INVALID_ARGUMENT,
                "Missing export must fail with VKD3D_ERROR_INVALID_ARGUMENT (got %d)", ret);
        vkd3d_shader_dxil_free_library_entry_points(entries, entries_count);
        vkd3d_shader_dxil_free_library_subobjects(subobjects, subobjects_count);
        entries = NULL; entries_size = 0; entries_count = 0;
        subobjects = NULL; subobjects_size = 0; subobjects_count = 0;
    }

    /* 6. RDAT subobject rename via D3D12_DXIL_LIBRARY_DESC::pExports. */
    {
        D3D12_EXPORT_DESC rdat_exports[6] = {
            { u"thg_from_dxil_rename", u"thg", D3D12_EXPORT_FLAG_NONE },
            { u"RayClosestHit", NULL, D3D12_EXPORT_FLAG_NONE },
            { u"config", NULL, D3D12_EXPORT_FLAG_NONE },
            { u"grs", NULL, D3D12_EXPORT_FLAG_NONE },
            { u"lrs_other1", NULL, D3D12_EXPORT_FLAG_NONE },
            { u"exports3", NULL, D3D12_EXPORT_FLAG_NONE },
        };
        memset(&lib, 0, sizeof(lib));
        lib.DXILLibrary.pShaderBytecode = embedded_subobject_code_dxil;
        lib.DXILLibrary.BytecodeLength = sizeof(embedded_subobject_code_dxil);
        lib.NumExports = 6;
        lib.pExports = rdat_exports;

        subs[0].Type = D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY;
        subs[0].pDesc = &lib;
        subs[1].Type = D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG;
        subs[1].pDesc = &pcfg;
        desc.Type = D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE;
        desc.NumSubobjects = 2;
        desc.pSubobjects = subs;

        mock_reset();
        hr = d3d12_rt_state_object_create(device, &desc, NULL, &rtpso);
        CHECK(hr == S_OK && rtpso && g_mock.last_group_count == 1,
                "RDAT hit group renamed in DXIL_LIBRARY_DESC must succeed (hr=%#x groups=%u)",
                (unsigned)hr, g_mock.last_group_count);
        if (rtpso)
        {
            hr = ID3D12StateObject_QueryInterface(&rtpso->ID3D12StateObject_iface,
                    &IID_ID3D12StateObjectProperties, (void **)&props);
            if (hr == S_OK && props)
            {
                void *id_new = ID3D12StateObjectProperties_GetShaderIdentifier(props, u"thg_from_dxil_rename");
                void *id_old = ID3D12StateObjectProperties_GetShaderIdentifier(props, u"thg");
                CHECK(id_new != NULL && id_old == NULL,
                        "Renamed RDAT hit group must expose thg_from_dxil_rename (%p) and hide thg (%p)",
                        id_new, id_old);
                ID3D12StateObjectProperties_Release(props);
                props = NULL;
            }
            ID3D12StateObject_Release(&rtpso->ID3D12StateObject_iface);
            rtpso = NULL;
        }
    }

    destroy_mock_device(device);
}

static void test_cross_library_function_linking(void)
{
    D3D12_RAYTRACING_PIPELINE_CONFIG pcfg = { 1 };
    D3D12_RAYTRACING_SHADER_CONFIG scfg = { 16, 16 };
    D3D12_STATE_OBJECT_CONFIG add_cfg = { D3D12_STATE_OBJECT_FLAG_ALLOW_STATE_OBJECT_ADDITIONS };
    struct d3d12_device *device = create_mock_device();

    /* 1. Direct sibling DXIL_LIBRARY linking + ExportToRename (including namespace remangling NS::NsCalc -> NS2::RenamedCalc). */
    {
        D3D12_EXPORT_DESC helper_exports[4] = {
            { u"ComputeCubeHit0", NULL, D3D12_EXPORT_FLAG_NONE },
            { u"ComputeRayOrigin1", NULL, D3D12_EXPORT_FLAG_NONE },
            { u"ComputeRayOriginA", u"ComputeRayOrigin0", D3D12_EXPORT_FLAG_NONE },
            { u"NS2::RenamedCalc", u"NS::NsCalc", D3D12_EXPORT_FLAG_NONE },
        };
        D3D12_DXIL_LIBRARY_DESC lib_helpers = { { rt_link_helpers_dxil, sizeof(rt_link_helpers_dxil) }, 4, helper_exports };
        D3D12_DXIL_LIBRARY_DESC lib_callers = { { rt_link_callers_dxil, sizeof(rt_link_callers_dxil) }, 0, NULL };
        D3D12_HIT_GROUP_DESC hg = { u"hg0", D3D12_HIT_GROUP_TYPE_PROCEDURAL_PRIMITIVE, NULL, u"cs0", u"is0" };
        D3D12_HIT_GROUP_DESC hg_ren = { u"hg_ren", D3D12_HIT_GROUP_TYPE_PROCEDURAL_PRIMITIVE, NULL, u"cs_renamed", u"is0" };
        D3D12_STATE_SUBOBJECT subs[6] = {
            { D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY, &lib_helpers },
            { D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY, &lib_callers },
            { D3D12_STATE_SUBOBJECT_TYPE_HIT_GROUP, &hg },
            { D3D12_STATE_SUBOBJECT_TYPE_HIT_GROUP, &hg_ren },
            { D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_SHADER_CONFIG, &scfg },
            { D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG, &pcfg },
        };
        D3D12_STATE_OBJECT_DESC desc = { D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE, 6, subs };
        struct d3d12_rt_state_object *rtpso = NULL;
        ID3D12StateObjectProperties *props = NULL;
        HRESULT hr;

        mock_reset();
        hr = d3d12_rt_state_object_create(device, &desc, NULL, &rtpso);
        CHECK(hr == S_OK && rtpso != NULL,
                "BD-497 sibling DXIL_LIBRARY with helper ExportToRename & NS remangle must succeed (hr=%#x)",
                (unsigned)hr);
        if (rtpso)
        {
            if (ID3D12StateObject_QueryInterface(&rtpso->ID3D12StateObject_iface,
                    &IID_ID3D12StateObjectProperties, (void **)&props) == S_OK && props)
            {
                CHECK(ID3D12StateObjectProperties_GetShaderIdentifier(props, u"hg0") != NULL,
                        "BD-497 hg0 shader identifier must resolve");
                CHECK(ID3D12StateObjectProperties_GetShaderIdentifier(props, u"hg_ren") != NULL,
                        "BD-497 hg_ren shader identifier must resolve");
                CHECK(ID3D12StateObjectProperties_GetShaderIdentifier(props, u"ms_ns_renamed") != NULL,
                        "BD-497 ms_ns_renamed shader identifier must resolve");
                ID3D12StateObjectProperties_Release(props);
            }
            ID3D12StateObject_Release(&rtpso->ID3D12StateObject_iface);
        }
    }

    /* 2. Negative control: missing external helper must fail with E_INVALIDARG. */
    {
        D3D12_EXPORT_DESC caller_export = { u"cs0", NULL, D3D12_EXPORT_FLAG_NONE };
        D3D12_DXIL_LIBRARY_DESC lib_callers = { { rt_link_callers_dxil, sizeof(rt_link_callers_dxil) }, 1, &caller_export };
        D3D12_HIT_GROUP_DESC hg = { u"hg0", D3D12_HIT_GROUP_TYPE_TRIANGLES, NULL, u"cs0", NULL };
        D3D12_STATE_SUBOBJECT subs[4] = {
            { D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY, &lib_callers },
            { D3D12_STATE_SUBOBJECT_TYPE_HIT_GROUP, &hg },
            { D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_SHADER_CONFIG, &scfg },
            { D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG, &pcfg },
        };
        D3D12_STATE_OBJECT_DESC desc = { D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE, 4, subs };
        struct d3d12_rt_state_object *rtpso = NULL;
        HRESULT hr;

        mock_reset();
        hr = d3d12_rt_state_object_create(device, &desc, NULL, &rtpso);
        CHECK(hr == E_INVALIDARG && !rtpso,
                "BD-497 missing external helper must fail with E_INVALIDARG (hr=%#x)", (unsigned)hr);
    }

    /* 3. Helper-only COLLECTION (0 shaders, no configs) + EXISTING_COLLECTION rename (ComputeRayOrigin0 -> ComputeRayOriginA). */
    {
        D3D12_DXIL_LIBRARY_DESC lib_helpers = { { rt_link_helpers_dxil, sizeof(rt_link_helpers_dxil) }, 0, NULL };
        D3D12_STATE_SUBOBJECT col_subs[1] = {
            { D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY, &lib_helpers },
        };
        D3D12_STATE_OBJECT_DESC col_desc = { D3D12_STATE_OBJECT_TYPE_COLLECTION, 1, col_subs };
        struct d3d12_rt_state_object *helper_col = NULL;
        HRESULT hr;

        mock_reset();
        hr = d3d12_rt_state_object_create(device, &col_desc, NULL, &helper_col);
        CHECK(hr == S_OK && helper_col && helper_col->helper_functions_count == 4 && !helper_col->deferred_data,
                "BD-497 helper-only COLLECTION must succeed and retain 4 helpers (hr=%#x count=%zu)",
                (unsigned)hr, helper_col ? helper_col->helper_functions_count : 0);

        if (helper_col)
        {
            D3D12_EXPORT_DESC col_exports[2] = {
                { u"ComputeCubeHit0", NULL, D3D12_EXPORT_FLAG_NONE },
                { u"ComputeRayOriginA", u"ComputeRayOrigin0", D3D12_EXPORT_FLAG_NONE },
            };
            D3D12_EXISTING_COLLECTION_DESC ec = { &helper_col->ID3D12StateObject_iface, 2, col_exports };
            D3D12_EXPORT_DESC caller_exports[2] = {
                { u"is0", NULL, D3D12_EXPORT_FLAG_NONE },
                { u"cs_renamed", NULL, D3D12_EXPORT_FLAG_NONE },
            };
            D3D12_DXIL_LIBRARY_DESC lib_callers = { { rt_link_callers_dxil, sizeof(rt_link_callers_dxil) }, 2, caller_exports };
            D3D12_HIT_GROUP_DESC hg = { u"hg_col_ren", D3D12_HIT_GROUP_TYPE_PROCEDURAL_PRIMITIVE, NULL, u"cs_renamed", u"is0" };
            D3D12_STATE_SUBOBJECT rt_subs[5] = {
                { D3D12_STATE_SUBOBJECT_TYPE_EXISTING_COLLECTION, &ec },
                { D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY, &lib_callers },
                { D3D12_STATE_SUBOBJECT_TYPE_HIT_GROUP, &hg },
                { D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_SHADER_CONFIG, &scfg },
                { D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG, &pcfg },
            };
            D3D12_STATE_OBJECT_DESC rt_desc = { D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE, 5, rt_subs };
            struct d3d12_rt_state_object *rtpso = NULL;

            mock_reset();
            hr = d3d12_rt_state_object_create(device, &rt_desc, NULL, &rtpso);
            CHECK(hr == S_OK && rtpso != NULL,
                    "BD-497 RTPSO importing helper-only COLLECTION with ExportToRename must succeed (hr=%#x)",
                    (unsigned)hr);
            if (rtpso)
                ID3D12StateObject_Release(&rtpso->ID3D12StateObject_iface);

            ID3D12StateObject_Release(&helper_col->ID3D12StateObject_iface);
        }
    }

    /* 4. Filtered deferred COLLECTION carry-over without downstream leak:
     *    - Deferred collection C has cs0 + helper ComputeRayOrigin1 (no pipeline config -> deferred).
     *    - Compiled collection M imports C with pExports = { "cs0" } (filtering out ComputeRayOrigin1).
     *      M must still compile cs0 via reexport=false carry-over.
     *    - Downstream RTPSO imports M + a new shader calling ComputeRayOrigin1; must FAIL because
     *      ComputeRayOrigin1 did not leak downstream. */
    {
        D3D12_EXPORT_DESC c_caller_exp = { u"cs0", NULL, D3D12_EXPORT_FLAG_NONE };
        D3D12_EXPORT_DESC c_helper_exp = { u"ComputeRayOrigin1", NULL, D3D12_EXPORT_FLAG_NONE };
        D3D12_DXIL_LIBRARY_DESC lib_c_caller = { { rt_link_callers_dxil, sizeof(rt_link_callers_dxil) }, 1, &c_caller_exp };
        D3D12_DXIL_LIBRARY_DESC lib_c_helper = { { rt_link_helpers_dxil, sizeof(rt_link_helpers_dxil) }, 1, &c_helper_exp };
        D3D12_STATE_SUBOBJECT c_subs[3] = {
            { D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY, &lib_c_caller },
            { D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY, &lib_c_helper },
            { D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_SHADER_CONFIG, &scfg },
        };
        D3D12_STATE_OBJECT_DESC c_desc = { D3D12_STATE_OBJECT_TYPE_COLLECTION, 3, c_subs };
        struct d3d12_rt_state_object *col_c = NULL;
        HRESULT hr;

        mock_reset();
        hr = d3d12_rt_state_object_create(device, &c_desc, NULL, &col_c);
        CHECK(hr == S_OK && col_c && col_c->deferred_data && col_c->helper_functions_count == 1,
                "BD-497 deferred collection C must defer and retain 1 helper (hr=%#x)", (unsigned)hr);

        if (col_c)
        {
            D3D12_EXPORT_DESC m_filter = { u"cs0", NULL, D3D12_EXPORT_FLAG_NONE };
            D3D12_EXISTING_COLLECTION_DESC ec_c = { &col_c->ID3D12StateObject_iface, 1, &m_filter };
            D3D12_HIT_GROUP_DESC hg_m = { u"hg_m", D3D12_HIT_GROUP_TYPE_TRIANGLES, NULL, u"cs0", NULL };
            D3D12_STATE_SUBOBJECT m_subs[4] = {
                { D3D12_STATE_SUBOBJECT_TYPE_EXISTING_COLLECTION, &ec_c },
                { D3D12_STATE_SUBOBJECT_TYPE_HIT_GROUP, &hg_m },
                { D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_SHADER_CONFIG, &scfg },
                { D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG, &pcfg },
            };
            D3D12_STATE_OBJECT_DESC m_desc = { D3D12_STATE_OBJECT_TYPE_COLLECTION, 4, m_subs };
            struct d3d12_rt_state_object *col_m = NULL;

            mock_reset();
            hr = d3d12_rt_state_object_create(device, &m_desc, NULL, &col_m);
            CHECK(hr == S_OK && col_m && !col_m->deferred_data,
                    "BD-497 filtered deferred collection M must compile cs0 via sibling helper carry-over (hr=%#x)",
                    (unsigned)hr);

            if (col_m)
            {
                D3D12_EXISTING_COLLECTION_DESC ec_m = { &col_m->ID3D12StateObject_iface, 0, NULL };
                D3D12_EXPORT_DESC probe_exp = { u"cs0_probe", u"cs0", D3D12_EXPORT_FLAG_NONE };
                D3D12_DXIL_LIBRARY_DESC lib_probe = { { rt_link_callers_dxil, sizeof(rt_link_callers_dxil) }, 1, &probe_exp };
                D3D12_HIT_GROUP_DESC hg_p = { u"hg_probe", D3D12_HIT_GROUP_TYPE_TRIANGLES, NULL, u"cs0_probe", NULL };
                D3D12_STATE_SUBOBJECT p_subs[5] = {
                    { D3D12_STATE_SUBOBJECT_TYPE_EXISTING_COLLECTION, &ec_m },
                    { D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY, &lib_probe },
                    { D3D12_STATE_SUBOBJECT_TYPE_HIT_GROUP, &hg_p },
                    { D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_SHADER_CONFIG, &scfg },
                    { D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG, &pcfg },
                };
                D3D12_STATE_OBJECT_DESC p_desc = { D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE, 5, p_subs };
                struct d3d12_rt_state_object *rtpso = NULL;

                mock_reset();
                hr = d3d12_rt_state_object_create(device, &p_desc, NULL, &rtpso);
                CHECK(hr == E_INVALIDARG && !rtpso,
                        "BD-497 carried-over unexported helper must NOT leak downstream from compiled collection M (hr=%#x)",
                        (unsigned)hr);
                if (rtpso)
                    ID3D12StateObject_Release(&rtpso->ID3D12StateObject_iface);

                ID3D12StateObject_Release(&col_m->ID3D12StateObject_iface);
            }

            ID3D12StateObject_Release(&col_c->ID3D12StateObject_iface);
        }
    }

    /* 5. Diamond MakeSharedCollection graph: shared helper collection S imported via BOTH A and B into RTPSO. */
    {
        D3D12_DXIL_LIBRARY_DESC lib_s = { { rt_link_helpers_dxil, sizeof(rt_link_helpers_dxil) }, 0, NULL };
        D3D12_STATE_SUBOBJECT s_subs[1] = { { D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY, &lib_s } };
        D3D12_STATE_OBJECT_DESC s_desc = { D3D12_STATE_OBJECT_TYPE_COLLECTION, 1, s_subs };
        struct d3d12_rt_state_object *col_s = NULL, *col_a = NULL, *col_b = NULL, *rtpso = NULL;
        HRESULT hr;

        hr = d3d12_rt_state_object_create(device, &s_desc, NULL, &col_s);
        CHECK(hr == S_OK && col_s != NULL, "BD-497 diamond shared collection S creation (hr=%#x)", (unsigned)hr);

        if (col_s)
        {
            D3D12_EXISTING_COLLECTION_DESC ec_s = { &col_s->ID3D12StateObject_iface, 0, NULL };
            D3D12_STATE_SUBOBJECT ab_subs[1] = { { D3D12_STATE_SUBOBJECT_TYPE_EXISTING_COLLECTION, &ec_s } };
            D3D12_STATE_OBJECT_DESC ab_desc = { D3D12_STATE_OBJECT_TYPE_COLLECTION, 1, ab_subs };

            hr = d3d12_rt_state_object_create(device, &ab_desc, NULL, &col_a);
            CHECK(hr == S_OK && col_a != NULL, "BD-497 diamond branch collection A creation (hr=%#x)", (unsigned)hr);
            hr = d3d12_rt_state_object_create(device, &ab_desc, NULL, &col_b);
            CHECK(hr == S_OK && col_b != NULL, "BD-497 diamond branch collection B creation (hr=%#x)", (unsigned)hr);

            if (col_a && col_b)
            {
                D3D12_EXISTING_COLLECTION_DESC ec_a = { &col_a->ID3D12StateObject_iface, 0, NULL };
                D3D12_EXISTING_COLLECTION_DESC ec_b = { &col_b->ID3D12StateObject_iface, 0, NULL };
                D3D12_EXPORT_DESC c_exps[2] = {
                    { u"is0", NULL, D3D12_EXPORT_FLAG_NONE },
                    { u"cs0", NULL, D3D12_EXPORT_FLAG_NONE },
                };
                D3D12_DXIL_LIBRARY_DESC lib_callers = { { rt_link_callers_dxil, sizeof(rt_link_callers_dxil) }, 2, c_exps };
                D3D12_HIT_GROUP_DESC hg = { u"hg_diamond", D3D12_HIT_GROUP_TYPE_PROCEDURAL_PRIMITIVE, NULL, u"cs0", u"is0" };
                D3D12_STATE_SUBOBJECT rt_subs[6] = {
                    { D3D12_STATE_SUBOBJECT_TYPE_EXISTING_COLLECTION, &ec_a },
                    { D3D12_STATE_SUBOBJECT_TYPE_EXISTING_COLLECTION, &ec_b },
                    { D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY, &lib_callers },
                    { D3D12_STATE_SUBOBJECT_TYPE_HIT_GROUP, &hg },
                    { D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_SHADER_CONFIG, &scfg },
                    { D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG, &pcfg },
                };
                D3D12_STATE_OBJECT_DESC rt_desc = { D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE, 6, rt_subs };

                mock_reset();
                hr = d3d12_rt_state_object_create(device, &rt_desc, NULL, &rtpso);
                CHECK(hr == S_OK && rtpso != NULL,
                        "BD-497 diamond MakeSharedCollection import must deduplicate helpers cleanly (hr=%#x)",
                        (unsigned)hr);
                if (rtpso)
                    ID3D12StateObject_Release(&rtpso->ID3D12StateObject_iface);
            }

            if (col_a)
                ID3D12StateObject_Release(&col_a->ID3D12StateObject_iface);
            if (col_b)
                ID3D12StateObject_Release(&col_b->ID3D12StateObject_iface);
            ID3D12StateObject_Release(&col_s->ID3D12StateObject_iface);
        }
    }

    /* 6. AddToStateObject parent helper call: parent RTPSO with ALLOW_STATE_OBJECT_ADDITIONS provides helpers,
     *    child RTPSO adds shaders calling parent's helpers. */
    {
        D3D12_DXIL_LIBRARY_DESC lib_base = { { rt_link_base_rgs_dxil, sizeof(rt_link_base_rgs_dxil) }, 0, NULL };
        D3D12_DXIL_LIBRARY_DESC lib_helpers = { { rt_link_helpers_dxil, sizeof(rt_link_helpers_dxil) }, 0, NULL };
        D3D12_STATE_SUBOBJECT p_subs[5] = {
            { D3D12_STATE_SUBOBJECT_TYPE_STATE_OBJECT_CONFIG, &add_cfg },
            { D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY, &lib_base },
            { D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY, &lib_helpers },
            { D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_SHADER_CONFIG, &scfg },
            { D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG, &pcfg },
        };
        D3D12_STATE_OBJECT_DESC p_desc = { D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE, 5, p_subs };
        struct d3d12_rt_state_object *parent = NULL, *child = NULL;
        HRESULT hr;

        mock_reset();
        hr = d3d12_rt_state_object_create(device, &p_desc, NULL, &parent);
        CHECK(hr == S_OK && parent && parent->helper_functions_count == 4,
                "BD-497 parent RTPSO with ALLOW_STATE_OBJECT_ADDITIONS must retain 4 helpers (hr=%#x count=%zu)",
                (unsigned)hr, parent ? parent->helper_functions_count : 0);

        if (parent)
        {
            D3D12_EXPORT_DESC c_exps[2] = {
                { u"is0", NULL, D3D12_EXPORT_FLAG_NONE },
                { u"cs0", NULL, D3D12_EXPORT_FLAG_NONE },
            };
            D3D12_DXIL_LIBRARY_DESC lib_callers = { { rt_link_callers_dxil, sizeof(rt_link_callers_dxil) }, 2, c_exps };
            D3D12_HIT_GROUP_DESC hg = { u"hg_child", D3D12_HIT_GROUP_TYPE_PROCEDURAL_PRIMITIVE, NULL, u"cs0", u"is0" };
            D3D12_STATE_SUBOBJECT ch_subs[3] = {
                { D3D12_STATE_SUBOBJECT_TYPE_STATE_OBJECT_CONFIG, &add_cfg },
                { D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY, &lib_callers },
                { D3D12_STATE_SUBOBJECT_TYPE_HIT_GROUP, &hg },
            };
            D3D12_STATE_OBJECT_DESC ch_desc = { D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE, 3, ch_subs };

            hr = d3d12_rt_state_object_add(device, &ch_desc, parent, &child);
            CHECK(hr == S_OK && child != NULL,
                    "BD-497 AddToStateObject child calling parent helpers must succeed (hr=%#x)",
                    (unsigned)hr);
            if (child)
            {
                ID3D12StateObjectProperties *p_props = NULL, *c_props = NULL;
                if (ID3D12StateObject_QueryInterface(&parent->ID3D12StateObject_iface,
                        &IID_ID3D12StateObjectProperties, (void **)&p_props) == S_OK &&
                        ID3D12StateObject_QueryInterface(&child->ID3D12StateObject_iface,
                        &IID_ID3D12StateObjectProperties, (void **)&c_props) == S_OK)
                {
                    void *id_parent_rgs = ID3D12StateObjectProperties_GetShaderIdentifier(p_props, u"rgs_base");
                    void *id_child_rgs = ID3D12StateObjectProperties_GetShaderIdentifier(c_props, u"rgs_base");
                    void *id_child_hg = ID3D12StateObjectProperties_GetShaderIdentifier(c_props, u"hg_child");
                    CHECK(id_parent_rgs != NULL && id_parent_rgs == id_child_rgs,
                            "BD-497 AddToStateObject must preserve parent rgs_base identifier (%p vs %p)",
                            id_parent_rgs, id_child_rgs);
                    CHECK(id_child_hg != NULL,
                            "BD-497 AddToStateObject child hg_child identifier must resolve");
                }
                if (p_props)
                    ID3D12StateObjectProperties_Release(p_props);
                if (c_props)
                    ID3D12StateObjectProperties_Release(c_props);
                ID3D12StateObject_Release(&child->ID3D12StateObject_iface);
            }
            ID3D12StateObject_Release(&parent->ID3D12StateObject_iface);
        }
    }

    /* 7. Regression (MUST-FIX #3a): same-RTPSO outer DXIL_LIBRARY shader must NOT see a filtered-out
     *    deferred collection's private carried-over helper. */
    {
        D3D12_EXPORT_DESC c_caller_exp = { u"cs0", NULL, D3D12_EXPORT_FLAG_NONE };
        D3D12_EXPORT_DESC c_helper_exp = { u"ComputeRayOrigin1", NULL, D3D12_EXPORT_FLAG_NONE };
        D3D12_DXIL_LIBRARY_DESC lib_c_caller = { { rt_link_callers_dxil, sizeof(rt_link_callers_dxil) }, 1, &c_caller_exp };
        D3D12_DXIL_LIBRARY_DESC lib_c_helper = { { rt_link_helpers_dxil, sizeof(rt_link_helpers_dxil) }, 1, &c_helper_exp };
        D3D12_STATE_SUBOBJECT c_subs[3] = {
            { D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY, &lib_c_caller },
            { D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY, &lib_c_helper },
            { D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_SHADER_CONFIG, &scfg },
        };
        D3D12_STATE_OBJECT_DESC c_desc = { D3D12_STATE_OBJECT_TYPE_COLLECTION, 3, c_subs };
        struct d3d12_rt_state_object *col_c = NULL;
        HRESULT hr;

        mock_reset();
        hr = d3d12_rt_state_object_create(device, &c_desc, NULL, &col_c);
        CHECK(hr == S_OK && col_c && col_c->deferred_data,
                "BD-497 scope-isolation deferred collection C must defer (hr=%#x)", (unsigned)hr);

        if (col_c)
        {
            D3D12_EXPORT_DESC ec_filter = { u"cs0", NULL, D3D12_EXPORT_FLAG_NONE };
            D3D12_EXISTING_COLLECTION_DESC ec_c = { &col_c->ID3D12StateObject_iface, 1, &ec_filter };
            D3D12_EXPORT_DESC outer_exp = { u"cs0_outer", u"cs0", D3D12_EXPORT_FLAG_NONE };
            D3D12_DXIL_LIBRARY_DESC lib_outer = { { rt_link_callers_dxil, sizeof(rt_link_callers_dxil) }, 1, &outer_exp };
            D3D12_HIT_GROUP_DESC hg_c = { u"hg_c", D3D12_HIT_GROUP_TYPE_TRIANGLES, NULL, u"cs0", NULL };
            D3D12_HIT_GROUP_DESC hg_outer = { u"hg_outer", D3D12_HIT_GROUP_TYPE_TRIANGLES, NULL, u"cs0_outer", NULL };
            D3D12_STATE_SUBOBJECT rt_subs[6] = {
                { D3D12_STATE_SUBOBJECT_TYPE_EXISTING_COLLECTION, &ec_c },
                { D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY, &lib_outer },
                { D3D12_STATE_SUBOBJECT_TYPE_HIT_GROUP, &hg_c },
                { D3D12_STATE_SUBOBJECT_TYPE_HIT_GROUP, &hg_outer },
                { D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_SHADER_CONFIG, &scfg },
                { D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG, &pcfg },
            };
            D3D12_STATE_OBJECT_DESC rt_desc = { D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE, 6, rt_subs };
            struct d3d12_rt_state_object *rtpso = NULL;

            mock_reset();
            hr = d3d12_rt_state_object_create(device, &rt_desc, NULL, &rtpso);
            CHECK(hr == E_INVALIDARG && !rtpso,
                    "BD-497 outer DXIL_LIBRARY shader must NOT link against filtered-out deferred collection helper (hr=%#x)",
                    (unsigned)hr);
            if (rtpso)
                ID3D12StateObject_Release(&rtpso->ID3D12StateObject_iface);

            /* 8. Regression (MUST-FIX #3b): sibling DXIL_LIBRARY defining its OWN distinct ComputeRayOrigin1
             *    (ComputeRayOrigin0 renamed -> ComputeRayOrigin1) alongside filtered/renamed deferred collection C
             *    (ComputeRayOrigin1 renamed -> ComputeRayOriginA) must compile with ZERO false ambiguity,
             *    including across nested deferral (col_c -> deferred col_mid -> RTPSO). */
            {
                D3D12_EXPORT_DESC mid_exps[2] = {
                    { u"cs0", NULL, D3D12_EXPORT_FLAG_NONE },
                    { u"ComputeRayOriginA", u"ComputeRayOrigin1", D3D12_EXPORT_FLAG_NONE },
                };
                D3D12_EXISTING_COLLECTION_DESC ec_c_rename = { &col_c->ID3D12StateObject_iface, 2, mid_exps };
                D3D12_STATE_SUBOBJECT mid_subs[2] = {
                    { D3D12_STATE_SUBOBJECT_TYPE_EXISTING_COLLECTION, &ec_c_rename },
                    { D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_SHADER_CONFIG, &scfg },
                };
                D3D12_STATE_OBJECT_DESC mid_desc = { D3D12_STATE_OBJECT_TYPE_COLLECTION, 2, mid_subs };
                struct d3d12_rt_state_object *col_mid = NULL;

                mock_reset();
                hr = d3d12_rt_state_object_create(device, &mid_desc, NULL, &col_mid);
                CHECK(hr == S_OK && col_mid && col_mid->deferred_data,
                        "BD-497 nested deferred collection col_mid must defer with preserved scope table (hr=%#x)",
                        (unsigned)hr);

                if (col_mid)
                {
                    D3D12_EXISTING_COLLECTION_DESC ec_mid = { &col_mid->ID3D12StateObject_iface, 0, NULL };
                    D3D12_EXPORT_DESC sib_helper_exp = { u"ComputeRayOrigin1", u"ComputeRayOrigin0", D3D12_EXPORT_FLAG_NONE };
                    D3D12_DXIL_LIBRARY_DESC lib_sib_helper = {
                        { rt_link_helpers_dxil, sizeof(rt_link_helpers_dxil) }, 1, &sib_helper_exp
                    };
                    D3D12_EXPORT_DESC sib_caller_exps[2] = {
                        { u"cs0_outer", u"cs0", D3D12_EXPORT_FLAG_NONE },
                        { u"cs_renamed", NULL, D3D12_EXPORT_FLAG_NONE },
                    };
                    D3D12_DXIL_LIBRARY_DESC lib_sib_callers = {
                        { rt_link_callers_dxil, sizeof(rt_link_callers_dxil) }, 2, sib_caller_exps
                    };
                    D3D12_HIT_GROUP_DESC hg_ren = { u"hg_ren", D3D12_HIT_GROUP_TYPE_TRIANGLES, NULL, u"cs_renamed", NULL };
                    D3D12_STATE_SUBOBJECT rt2_subs[8] = {
                        { D3D12_STATE_SUBOBJECT_TYPE_EXISTING_COLLECTION, &ec_mid },
                        { D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY, &lib_sib_helper },
                        { D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY, &lib_sib_callers },
                        { D3D12_STATE_SUBOBJECT_TYPE_HIT_GROUP, &hg_c },
                        { D3D12_STATE_SUBOBJECT_TYPE_HIT_GROUP, &hg_outer },
                        { D3D12_STATE_SUBOBJECT_TYPE_HIT_GROUP, &hg_ren },
                        { D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_SHADER_CONFIG, &scfg },
                        { D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG, &pcfg },
                    };
                    D3D12_STATE_OBJECT_DESC rt2_desc = { D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE, 8, rt2_subs };
                    struct d3d12_rt_state_object *rtpso2 = NULL;

                    mock_reset();
                    hr = d3d12_rt_state_object_create(device, &rt2_desc, NULL, &rtpso2);
                    CHECK(hr == S_OK && rtpso2 != NULL,
                            "BD-497 sibling helper with same name as filtered/renamed deferred helper must have zero false ambiguity (hr=%#x)",
                            (unsigned)hr);
                    if (rtpso2)
                        ID3D12StateObject_Release(&rtpso2->ID3D12StateObject_iface);

                    ID3D12StateObject_Release(&col_mid->ID3D12StateObject_iface);
                }
            }

            ID3D12StateObject_Release(&col_c->ID3D12StateObject_iface);
        }
    }

    /* 9. Regression (SHOULD-FIX #2): vkd3d_shader_dxil_remangle_name guards. */
    {
        WCHAR *remangled = NULL;
        bool ok;

        ok = vkd3d_shader_dxil_remangle_name("\x01?NsCalc@NS@@YAMM@Z", "\x01?AlreadyMangled@@YAMM@Z", &remangled);
        CHECK(ok && remangled == NULL,
                "BD-497 remangle must return NULL (fallback) when new_name is already mangled");
        vkd3d_free(remangled);

        ok = vkd3d_shader_dxil_remangle_name("\x01?NsCalc@NS@@YAMM@Z",
                "S0::S1::S2::S3::S4::S5::S6::S7::S8::S9::S10::S11::S12::S13::S14::S15::"
                "S16::S17::S18::S19::S20::S21::S22::S23::S24::S25::S26::S27::S28::S29::S30::S31::Fn",
                &remangled);
        CHECK(ok && remangled == NULL,
                "BD-497 remangle must return NULL (fallback) on >32 namespace segments without truncating");
        vkd3d_free(remangled);

        ok = vkd3d_shader_dxil_remangle_name("\x01?NsCalc@NS@@YAMM@Z", "NS2::RenamedCalc", &remangled);
        CHECK(ok && remangled != NULL && wcscmp(remangled, u"\x01?RenamedCalc@NS2@@YAMM@Z") == 0,
                "BD-497 remangle must reverse-mangle NS2::RenamedCalc cleanly");
        vkd3d_free(remangled);
    }

    destroy_mock_device(device);
}

static void test_partial_compile_allow_both_flags(void)
{
    D3D12_RAYTRACING_PIPELINE_CONFIG pcfg = { 1 };
    D3D12_RAYTRACING_SHADER_CONFIG scfg = { 16, 16 };
    D3D12_STATE_OBJECT_CONFIG cfg_both = {
        D3D12_STATE_OBJECT_FLAG_ALLOW_LOCAL_DEPENDENCIES_ON_EXTERNAL_DEFINITIONS |
        D3D12_STATE_OBJECT_FLAG_ALLOW_EXTERNAL_DEPENDENCIES_ON_LOCAL_DEFINITIONS
    };
    struct d3d12_device *device = create_mock_device();

    /* 1. Partially-compiled COLLECTION with BOTH ALLOW_LOCAL and ALLOW_EXTERNAL:
     *    - rgs_base (global RGS) compiles -> GetShaderIdentifier on collection MUST be non-NULL and match RTPSO.
     *    - cs0 (CHS, calling local ComputeRayOrigin1) compiles -> exposed via collection->entry_points.
     *    - ms_ns_renamed (global MS, calling external NS2::RenamedCalc) defers -> NULL on collection, valid on RTPSO.
     *    - is0 (IS, calling external ComputeCubeHit0) defers -> NOT in collection->entry_points, compiled in RTPSO.
     *    - Containing RTPSO uses BOTH compiled cs0 AND deferred is0 in external hit groups. */
    {
        D3D12_EXPORT_DESC local_helper_exp = { u"ComputeRayOrigin1", NULL, D3D12_EXPORT_FLAG_NONE };
        D3D12_EXPORT_DESC caller_exps[3] = {
            { u"cs0", NULL, D3D12_EXPORT_FLAG_NONE },
            { u"is0", NULL, D3D12_EXPORT_FLAG_NONE },
            { u"ms_ns_renamed", NULL, D3D12_EXPORT_FLAG_NONE },
        };
        D3D12_DXIL_LIBRARY_DESC lib_base = { { rt_link_base_rgs_dxil, sizeof(rt_link_base_rgs_dxil) }, 0, NULL };
        D3D12_DXIL_LIBRARY_DESC lib_local_helper = { { rt_link_helpers_dxil, sizeof(rt_link_helpers_dxil) }, 1, &local_helper_exp };
        D3D12_DXIL_LIBRARY_DESC lib_callers = { { rt_link_callers_dxil, sizeof(rt_link_callers_dxil) }, 3, caller_exps };
        D3D12_STATE_SUBOBJECT col_subs[6] = {
            { D3D12_STATE_SUBOBJECT_TYPE_STATE_OBJECT_CONFIG, &cfg_both },
            { D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY, &lib_base },
            { D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY, &lib_local_helper },
            { D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY, &lib_callers },
            { D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_SHADER_CONFIG, &scfg },
            { D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG, &pcfg },
        };
        D3D12_STATE_OBJECT_DESC col_desc = { D3D12_STATE_OBJECT_TYPE_COLLECTION, 6, col_subs };
        struct d3d12_rt_state_object *col = NULL, *rtpso = NULL;
        ID3D12StateObjectProperties *col_props = NULL, *rt_props = NULL;
        void *id_rgs_col = NULL, *id_ms_col = NULL;
        size_t i;
        HRESULT hr;

        mock_reset();
        hr = d3d12_rt_state_object_create(device, &col_desc, NULL, &col);
        CHECK(hr == S_OK && col && col->exports_count == 1 && col->deferred_data != NULL,
                "BD-497 ALLOW_LOCAL|ALLOW_EXTERNAL partial collection must compile 1 export and defer rest (hr=%#x exports=%zu deferred=%p)",
                (unsigned)hr, col ? col->exports_count : 0, col ? (void *)col->deferred_data : NULL);

        if (col)
        {
            CHECK(col->entry_points_count == 2,
                    "BD-497 partial collection must retain only 2 compiled entry points (rgs_base, cs0), got %zu",
                    col->entry_points_count);
            for (i = 0; i < col->entry_points_count; i++)
            {
                CHECK(col->entry_points[i].pipeline_variant_index != UINT32_MAX &&
                        col->entry_points[i].stage_index != UINT32_MAX,
                        "BD-497 collection->entry_points[%zu] must never contain uncompiled entry points", i);
            }

            if (ID3D12StateObject_QueryInterface(&col->ID3D12StateObject_iface,
                    &IID_ID3D12StateObjectProperties, (void **)&col_props) == S_OK && col_props)
            {
                id_rgs_col = ID3D12StateObjectProperties_GetShaderIdentifier(col_props, u"rgs_base");
                id_ms_col = ID3D12StateObjectProperties_GetShaderIdentifier(col_props, u"ms_ns_renamed");
                CHECK(id_rgs_col != NULL, "BD-497 compiled rgs_base must have non-NULL identifier on collection");
                CHECK(id_ms_col == NULL, "BD-497 deferred ms_ns_renamed must have NULL identifier on collection");
            }

            {
                D3D12_EXISTING_COLLECTION_DESC ec_col = { &col->ID3D12StateObject_iface, 0, NULL };
                D3D12_EXPORT_DESC ext_helpers[2] = {
                    { u"ComputeCubeHit0", NULL, D3D12_EXPORT_FLAG_NONE },
                    { u"NS2::RenamedCalc", u"NS::NsCalc", D3D12_EXPORT_FLAG_NONE },
                };
                D3D12_DXIL_LIBRARY_DESC lib_ext_helpers = { { rt_link_helpers_dxil, sizeof(rt_link_helpers_dxil) }, 2, ext_helpers };
                D3D12_HIT_GROUP_DESC hg_compiled = { u"hg_ext_compiled_chs", D3D12_HIT_GROUP_TYPE_TRIANGLES, NULL, u"cs0", NULL };
                D3D12_HIT_GROUP_DESC hg_deferred = { u"hg_ext_deferred_is", D3D12_HIT_GROUP_TYPE_PROCEDURAL_PRIMITIVE, NULL, u"cs0", u"is0" };
                D3D12_STATE_SUBOBJECT rt_subs[6] = {
                    { D3D12_STATE_SUBOBJECT_TYPE_EXISTING_COLLECTION, &ec_col },
                    { D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY, &lib_ext_helpers },
                    { D3D12_STATE_SUBOBJECT_TYPE_HIT_GROUP, &hg_compiled },
                    { D3D12_STATE_SUBOBJECT_TYPE_HIT_GROUP, &hg_deferred },
                    { D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_SHADER_CONFIG, &scfg },
                    { D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG, &pcfg },
                };
                D3D12_STATE_OBJECT_DESC rt_desc = { D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE, 6, rt_subs };

                hr = d3d12_rt_state_object_create(device, &rt_desc, NULL, &rtpso);
                CHECK(hr == S_OK && rtpso != NULL,
                        "BD-497 RTPSO linking partial ALLOW_LOCAL|ALLOW_EXTERNAL collection must succeed (hr=%#x)",
                        (unsigned)hr);

                if (rtpso)
                {
                    if (ID3D12StateObject_QueryInterface(&rtpso->ID3D12StateObject_iface,
                            &IID_ID3D12StateObjectProperties, (void **)&rt_props) == S_OK && rt_props)
                    {
                        void *id_rgs_rt = ID3D12StateObjectProperties_GetShaderIdentifier(rt_props, u"rgs_base");
                        void *id_ms_rt = ID3D12StateObjectProperties_GetShaderIdentifier(rt_props, u"ms_ns_renamed");
                        void *id_hg_c = ID3D12StateObjectProperties_GetShaderIdentifier(rt_props, u"hg_ext_compiled_chs");
                        void *id_hg_d = ID3D12StateObjectProperties_GetShaderIdentifier(rt_props, u"hg_ext_deferred_is");

                        CHECK(id_rgs_rt != NULL && id_rgs_col != NULL &&
                                memcmp(id_rgs_col, id_rgs_rt, D3D12_SHADER_IDENTIFIER_SIZE_IN_BYTES) == 0,
                                "BD-497 rgs_base identifier must be bit-exact between collection and RTPSO (%p vs %p)",
                                id_rgs_col, id_rgs_rt);
                        CHECK(id_ms_rt != NULL, "BD-497 deferred ms_ns_renamed must resolve in RTPSO");
                        CHECK(id_hg_c != NULL, "BD-497 external hit group using compiled cs0 must resolve in RTPSO");
                        CHECK(id_hg_d != NULL, "BD-497 external hit group using compiled cs0 + deferred is0 must resolve in RTPSO");
                        ID3D12StateObjectProperties_Release(rt_props);
                    }
                    ID3D12StateObject_Release(&rtpso->ID3D12StateObject_iface);
                }
            }

            if (col_props)
                ID3D12StateObjectProperties_Release(col_props);
            ID3D12StateObject_Release(&col->ID3D12StateObject_iface);
        }
    }

    /* 2. All-entries-deferred case (exports_count == 0, entry_points_count == 0, deferred_data != NULL). */
    {
        D3D12_EXPORT_DESC caller_exps[2] = {
            { u"is0", NULL, D3D12_EXPORT_FLAG_NONE },
            { u"ms_ns_renamed", NULL, D3D12_EXPORT_FLAG_NONE },
        };
        D3D12_DXIL_LIBRARY_DESC lib_callers = { { rt_link_callers_dxil, sizeof(rt_link_callers_dxil) }, 2, caller_exps };
        D3D12_STATE_SUBOBJECT col_subs[4] = {
            { D3D12_STATE_SUBOBJECT_TYPE_STATE_OBJECT_CONFIG, &cfg_both },
            { D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY, &lib_callers },
            { D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_SHADER_CONFIG, &scfg },
            { D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG, &pcfg },
        };
        D3D12_STATE_OBJECT_DESC col_desc = { D3D12_STATE_OBJECT_TYPE_COLLECTION, 4, col_subs };
        struct d3d12_rt_state_object *col = NULL, *rtpso = NULL;
        HRESULT hr;

        mock_reset();
        hr = d3d12_rt_state_object_create(device, &col_desc, NULL, &col);
        CHECK(hr == S_OK && col && col->exports_count == 0 && col->entry_points_count == 0 &&
                col->deferred_data != NULL && g_mock.create_rt_pipeline_calls == 0,
                "BD-497 all-entries-deferred collection must succeed with 0 exports/entry_points and deferred_data (hr=%#x)",
                (unsigned)hr);

        if (col)
        {
            D3D12_EXISTING_COLLECTION_DESC ec_col = { &col->ID3D12StateObject_iface, 0, NULL };
            D3D12_EXPORT_DESC ext_helpers[2] = {
                { u"ComputeCubeHit0", NULL, D3D12_EXPORT_FLAG_NONE },
                { u"NS2::RenamedCalc", u"NS::NsCalc", D3D12_EXPORT_FLAG_NONE },
            };
            D3D12_DXIL_LIBRARY_DESC lib_ext_helpers = { { rt_link_helpers_dxil, sizeof(rt_link_helpers_dxil) }, 2, ext_helpers };
            D3D12_HIT_GROUP_DESC hg = { u"hg_all_deferred", D3D12_HIT_GROUP_TYPE_PROCEDURAL_PRIMITIVE, NULL, NULL, u"is0" };
            D3D12_STATE_SUBOBJECT rt_subs[5] = {
                { D3D12_STATE_SUBOBJECT_TYPE_EXISTING_COLLECTION, &ec_col },
                { D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY, &lib_ext_helpers },
                { D3D12_STATE_SUBOBJECT_TYPE_HIT_GROUP, &hg },
                { D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_SHADER_CONFIG, &scfg },
                { D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG, &pcfg },
            };
            D3D12_STATE_OBJECT_DESC rt_desc = { D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE, 5, rt_subs };

            hr = d3d12_rt_state_object_create(device, &rt_desc, NULL, &rtpso);
            CHECK(hr == S_OK && rtpso && rtpso->exports_count == 2,
                    "BD-497 RTPSO from all-entries-deferred collection must succeed with 2 exports (hr=%#x exports=%zu)",
                    (unsigned)hr, rtpso ? rtpso->exports_count : 0);
            if (rtpso)
                ID3D12StateObject_Release(&rtpso->ID3D12StateObject_iface);
            ID3D12StateObject_Release(&col->ID3D12StateObject_iface);
        }
    }

    /* 3. Compiled non-global shader (cs0) + deferred non-global shader (is0) with 0 compiled global groups
     *    (exports_count == 0, entry_points_count == 1, deferred_data != NULL). */
    {
        D3D12_EXPORT_DESC local_helper_exp = { u"ComputeRayOrigin1", NULL, D3D12_EXPORT_FLAG_NONE };
        D3D12_EXPORT_DESC caller_exps[2] = {
            { u"cs0", NULL, D3D12_EXPORT_FLAG_NONE },
            { u"is0", NULL, D3D12_EXPORT_FLAG_NONE },
        };
        D3D12_DXIL_LIBRARY_DESC lib_local_helper = { { rt_link_helpers_dxil, sizeof(rt_link_helpers_dxil) }, 1, &local_helper_exp };
        D3D12_DXIL_LIBRARY_DESC lib_callers = { { rt_link_callers_dxil, sizeof(rt_link_callers_dxil) }, 2, caller_exps };
        D3D12_STATE_SUBOBJECT col_subs[5] = {
            { D3D12_STATE_SUBOBJECT_TYPE_STATE_OBJECT_CONFIG, &cfg_both },
            { D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY, &lib_local_helper },
            { D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY, &lib_callers },
            { D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_SHADER_CONFIG, &scfg },
            { D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG, &pcfg },
        };
        D3D12_STATE_OBJECT_DESC col_desc = { D3D12_STATE_OBJECT_TYPE_COLLECTION, 5, col_subs };
        struct d3d12_rt_state_object *col = NULL, *rtpso = NULL;
        HRESULT hr;

        mock_reset();
        hr = d3d12_rt_state_object_create(device, &col_desc, NULL, &col);
        CHECK(hr == S_OK && col && col->exports_count == 0 && col->entry_points_count == 1 &&
                col->deferred_data != NULL,
                "BD-497 non-global partial collection must succeed with 0 exports, 1 compiled entry point, deferred_data (hr=%#x)",
                (unsigned)hr);

        if (col)
        {
            D3D12_EXISTING_COLLECTION_DESC ec_col = { &col->ID3D12StateObject_iface, 0, NULL };
            D3D12_EXPORT_DESC ext_helper = { u"ComputeCubeHit0", NULL, D3D12_EXPORT_FLAG_NONE };
            D3D12_DXIL_LIBRARY_DESC lib_ext_helper = { { rt_link_helpers_dxil, sizeof(rt_link_helpers_dxil) }, 1, &ext_helper };
            D3D12_HIT_GROUP_DESC hg = { u"hg_zero_exp_partial", D3D12_HIT_GROUP_TYPE_PROCEDURAL_PRIMITIVE, NULL, u"cs0", u"is0" };
            D3D12_STATE_SUBOBJECT rt_subs[5] = {
                { D3D12_STATE_SUBOBJECT_TYPE_EXISTING_COLLECTION, &ec_col },
                { D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY, &lib_ext_helper },
                { D3D12_STATE_SUBOBJECT_TYPE_HIT_GROUP, &hg },
                { D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_SHADER_CONFIG, &scfg },
                { D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG, &pcfg },
            };
            D3D12_STATE_OBJECT_DESC rt_desc = { D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE, 5, rt_subs };

            mock_reset();
            hr = d3d12_rt_state_object_create(device, &rt_desc, NULL, &rtpso);
            CHECK(hr == S_OK && rtpso && rtpso->exports_count == 1 && g_mock.last_library_count == 0,
                    "BD-497 RTPSO from 0-export partial collection must recompile cleanly with 0 linked libraries (hr=%#x libs=%u)",
                    (unsigned)hr, g_mock.last_library_count);
            if (rtpso)
                ID3D12StateObject_Release(&rtpso->ID3D12StateObject_iface);
            ID3D12StateObject_Release(&col->ID3D12StateObject_iface);
        }
    }

    destroy_mock_device(device);
}

static void test_add_to_state_object_reimport_collection(void)
{
    D3D12_RAYTRACING_PIPELINE_CONFIG pcfg = { 1 };
    D3D12_RAYTRACING_SHADER_CONFIG scfg = { 16, 16 };
    D3D12_STATE_OBJECT_CONFIG add_cfg = { D3D12_STATE_OBJECT_FLAG_ALLOW_STATE_OBJECT_ADDITIONS };
    D3D12_STATE_OBJECT_CONFIG ext_cfg = { D3D12_STATE_OBJECT_FLAG_ALLOW_EXTERNAL_DEPENDENCIES_ON_LOCAL_DEFINITIONS };
    struct d3d12_device *device = create_mock_device();

    /* 1. Helper-only SharedCol imported by parent RTPSO, then re-imported in AddToStateObject alongside ColB
     *    whose shader calls SharedCol's helper and whose hit group reuses parent's cs0. */
    {
        D3D12_DXIL_LIBRARY_DESC lib_helpers = { { rt_link_helpers_dxil, sizeof(rt_link_helpers_dxil) }, 0, NULL };
        D3D12_STATE_SUBOBJECT sh_subs[1] = { { D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY, &lib_helpers } };
        D3D12_STATE_OBJECT_DESC sh_desc = { D3D12_STATE_OBJECT_TYPE_COLLECTION, 1, sh_subs };
        struct d3d12_rt_state_object *shared_col = NULL, *parent = NULL, *child = NULL;
        HRESULT hr;

        hr = d3d12_rt_state_object_create(device, &sh_desc, NULL, &shared_col);
        CHECK(hr == S_OK && shared_col != NULL, "BD-497 helper SharedCol creation (hr=%#x)", (unsigned)hr);

        if (shared_col)
        {
            D3D12_EXISTING_COLLECTION_DESC ec_sh = { &shared_col->ID3D12StateObject_iface, 0, NULL };
            D3D12_DXIL_LIBRARY_DESC lib_base = { { rt_link_base_rgs_dxil, sizeof(rt_link_base_rgs_dxil) }, 0, NULL };
            D3D12_EXPORT_DESC cs0_exp = { u"cs0", NULL, D3D12_EXPORT_FLAG_NONE };
            D3D12_DXIL_LIBRARY_DESC lib_cs0 = { { rt_link_callers_dxil, sizeof(rt_link_callers_dxil) }, 1, &cs0_exp };
            D3D12_HIT_GROUP_DESC hg_parent = { u"hg_parent", D3D12_HIT_GROUP_TYPE_TRIANGLES, NULL, u"cs0", NULL };
            D3D12_STATE_SUBOBJECT p_subs[7] = {
                { D3D12_STATE_SUBOBJECT_TYPE_STATE_OBJECT_CONFIG, &add_cfg },
                { D3D12_STATE_SUBOBJECT_TYPE_EXISTING_COLLECTION, &ec_sh },
                { D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY, &lib_base },
                { D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY, &lib_cs0 },
                { D3D12_STATE_SUBOBJECT_TYPE_HIT_GROUP, &hg_parent },
                { D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_SHADER_CONFIG, &scfg },
                { D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG, &pcfg },
            };
            D3D12_STATE_OBJECT_DESC p_desc = { D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE, 7, p_subs };

            mock_reset();
            hr = d3d12_rt_state_object_create(device, &p_desc, NULL, &parent);
            CHECK(hr == S_OK && parent && parent->exports_count == 2,
                    "BD-497 parent RTPSO with helper SharedCol must succeed (hr=%#x exports=%zu)",
                    (unsigned)hr, parent ? parent->exports_count : 0);

            if (parent)
            {
                D3D12_EXPORT_DESC is0_exp = { u"is0", NULL, D3D12_EXPORT_FLAG_NONE };
                D3D12_DXIL_LIBRARY_DESC lib_is0 = { { rt_link_callers_dxil, sizeof(rt_link_callers_dxil) }, 1, &is0_exp };
                D3D12_HIT_GROUP_DESC hg_delta = { u"hg_delta", D3D12_HIT_GROUP_TYPE_PROCEDURAL_PRIMITIVE, NULL, u"cs0", u"is0" };
                D3D12_STATE_SUBOBJECT d_subs[4] = {
                    { D3D12_STATE_SUBOBJECT_TYPE_STATE_OBJECT_CONFIG, &add_cfg },
                    { D3D12_STATE_SUBOBJECT_TYPE_EXISTING_COLLECTION, &ec_sh },
                    { D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY, &lib_is0 },
                    { D3D12_STATE_SUBOBJECT_TYPE_HIT_GROUP, &hg_delta },
                };
                D3D12_STATE_OBJECT_DESC d_desc = { D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE, 4, d_subs };

                hr = d3d12_rt_state_object_add(device, &d_desc, parent, &child);
                CHECK(hr == S_OK && child && child->exports_count == 3 && g_mock.last_library_count == 1,
                        "BD-497 AddToStateObject re-importing helper SharedCol must succeed with 3 exports and 1 library (hr=%#x exports=%zu libs=%u)",
                        (unsigned)hr, child ? child->exports_count : 0, g_mock.last_library_count);

                if (child)
                {
                    ID3D12StateObjectProperties *p_props = NULL, *c_props = NULL;
                    if (ID3D12StateObject_QueryInterface(&parent->ID3D12StateObject_iface,
                            &IID_ID3D12StateObjectProperties, (void **)&p_props) == S_OK &&
                            ID3D12StateObject_QueryInterface(&child->ID3D12StateObject_iface,
                            &IID_ID3D12StateObjectProperties, (void **)&c_props) == S_OK)
                    {
                        void *p_rgs = ID3D12StateObjectProperties_GetShaderIdentifier(p_props, u"rgs_base");
                        void *c_rgs = ID3D12StateObjectProperties_GetShaderIdentifier(c_props, u"rgs_base");
                        void *p_hg = ID3D12StateObjectProperties_GetShaderIdentifier(p_props, u"hg_parent");
                        void *c_hg = ID3D12StateObjectProperties_GetShaderIdentifier(c_props, u"hg_parent");
                        void *c_new = ID3D12StateObjectProperties_GetShaderIdentifier(c_props, u"hg_delta");
                        CHECK(p_rgs && p_rgs == c_rgs, "BD-497 rgs_base identifier must be preserved verbatim");
                        CHECK(p_hg && p_hg == c_hg, "BD-497 hg_parent identifier must be preserved verbatim");
                        CHECK(c_new != NULL, "BD-497 new hg_delta (using parent cs0 + SharedCol helper) must resolve");
                    }
                    if (p_props) ID3D12StateObjectProperties_Release(p_props);
                    if (c_props) ID3D12StateObjectProperties_Release(c_props);
                    ID3D12StateObject_Release(&child->ID3D12StateObject_iface);
                }
                ID3D12StateObject_Release(&parent->ID3D12StateObject_iface);
            }
            ID3D12StateObject_Release(&shared_col->ID3D12StateObject_iface);
        }
    }

    /* 2. Compiled shader-bearing SharedCol (with ALLOW_EXTERNAL) imported by parent, then re-imported in
     *    AddToStateObject alongside a new shader and a new hit group referencing SharedCol's cs0.
     *    Must NOT duplicate exports or vk_libraries and MUST preserve parent shader identifiers verbatim. */
    {
        D3D12_EXPORT_DESC sh_exps[2] = {
            { u"RayGen", NULL, D3D12_EXPORT_FLAG_NONE },
            { u"NS::NsMiss", NULL, D3D12_EXPORT_FLAG_NONE },
        };
        D3D12_EXPORT_DESC h_exp = { u"ComputeRayOrigin1", NULL, D3D12_EXPORT_FLAG_NONE };
        D3D12_EXPORT_DESC c_exp = { u"cs0", NULL, D3D12_EXPORT_FLAG_NONE };
        D3D12_DXIL_LIBRARY_DESC lib_sh = { { rt_so_exports_fixture_code, sizeof(rt_so_exports_fixture_code) }, 2, sh_exps };
        D3D12_DXIL_LIBRARY_DESC lib_h = { { rt_link_helpers_dxil, sizeof(rt_link_helpers_dxil) }, 1, &h_exp };
        D3D12_DXIL_LIBRARY_DESC lib_c = { { rt_link_callers_dxil, sizeof(rt_link_callers_dxil) }, 1, &c_exp };
        D3D12_STATE_SUBOBJECT sh_subs[6] = {
            { D3D12_STATE_SUBOBJECT_TYPE_STATE_OBJECT_CONFIG, &ext_cfg },
            { D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY, &lib_sh },
            { D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY, &lib_h },
            { D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY, &lib_c },
            { D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_SHADER_CONFIG, &scfg },
            { D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG, &pcfg },
        };
        D3D12_STATE_OBJECT_DESC sh_desc = { D3D12_STATE_OBJECT_TYPE_COLLECTION, 6, sh_subs };
        struct d3d12_rt_state_object *shared_col = NULL, *parent = NULL, *child = NULL;
        HRESULT hr;

        mock_reset();
        hr = d3d12_rt_state_object_create(device, &sh_desc, NULL, &shared_col);
        CHECK(hr == S_OK && shared_col && !shared_col->deferred_data && shared_col->exports_count == 2,
                "BD-497 compiled shader-bearing SharedCol must succeed (hr=%#x exports=%zu)",
                (unsigned)hr, shared_col ? shared_col->exports_count : 0);

        if (shared_col)
        {
            D3D12_EXISTING_COLLECTION_DESC ec_sh = { &shared_col->ID3D12StateObject_iface, 0, NULL };
            D3D12_STATE_SUBOBJECT p_subs[2] = {
                { D3D12_STATE_SUBOBJECT_TYPE_STATE_OBJECT_CONFIG, &add_cfg },
                { D3D12_STATE_SUBOBJECT_TYPE_EXISTING_COLLECTION, &ec_sh },
            };
            D3D12_STATE_OBJECT_DESC p_desc = { D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE, 2, p_subs };

            hr = d3d12_rt_state_object_create(device, &p_desc, NULL, &parent);
            CHECK(hr == S_OK && parent && parent->exports_count == 2,
                    "BD-497 parent importing compiled SharedCol must succeed with 2 exports (hr=%#x exports=%zu)",
                    (unsigned)hr, parent ? parent->exports_count : 0);

            if (parent)
            {
                D3D12_DXIL_LIBRARY_DESC lib_delta = { { rt_link_base_rgs_dxil, sizeof(rt_link_base_rgs_dxil) }, 0, NULL };
                D3D12_HIT_GROUP_DESC hg_ext = { u"hg_reuses_shared_cs0", D3D12_HIT_GROUP_TYPE_TRIANGLES, NULL, u"cs0", NULL };
                D3D12_STATE_SUBOBJECT d_subs[4] = {
                    { D3D12_STATE_SUBOBJECT_TYPE_STATE_OBJECT_CONFIG, &add_cfg },
                    { D3D12_STATE_SUBOBJECT_TYPE_EXISTING_COLLECTION, &ec_sh },
                    { D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY, &lib_delta },
                    { D3D12_STATE_SUBOBJECT_TYPE_HIT_GROUP, &hg_ext },
                };
                D3D12_STATE_OBJECT_DESC d_desc = { D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE, 4, d_subs };

                hr = d3d12_rt_state_object_add(device, &d_desc, parent, &child);
                CHECK(hr == S_OK && child && child->exports_count == 4 && g_mock.last_library_count == 1,
                        "BD-497 AddToStateObject re-importing compiled SharedCol must have 4 exports (no dupes) and 1 library (hr=%#x exports=%zu libs=%u)",
                        (unsigned)hr, child ? child->exports_count : 0, g_mock.last_library_count);

                if (child)
                {
                    ID3D12StateObjectProperties *p_props = NULL, *c_props = NULL;
                    if (ID3D12StateObject_QueryInterface(&parent->ID3D12StateObject_iface,
                            &IID_ID3D12StateObjectProperties, (void **)&p_props) == S_OK &&
                            ID3D12StateObject_QueryInterface(&child->ID3D12StateObject_iface,
                            &IID_ID3D12StateObjectProperties, (void **)&c_props) == S_OK)
                    {
                        void *p_rg = ID3D12StateObjectProperties_GetShaderIdentifier(p_props, u"RayGen");
                        void *c_rg = ID3D12StateObjectProperties_GetShaderIdentifier(c_props, u"RayGen");
                        void *p_ms = ID3D12StateObjectProperties_GetShaderIdentifier(p_props, u"NS::NsMiss");
                        void *c_ms = ID3D12StateObjectProperties_GetShaderIdentifier(c_props, u"NS::NsMiss");
                        void *c_base = ID3D12StateObjectProperties_GetShaderIdentifier(c_props, u"rgs_base");
                        void *c_hg = ID3D12StateObjectProperties_GetShaderIdentifier(c_props, u"hg_reuses_shared_cs0");
                        CHECK(p_rg && p_rg == c_rg, "BD-497 compiled SharedCol RayGen identifier must be preserved verbatim");
                        CHECK(p_ms && p_ms == c_ms, "BD-497 compiled SharedCol NS::NsMiss identifier must be preserved verbatim");
                        CHECK(c_base != NULL, "BD-497 new rgs_base must resolve");
                        CHECK(c_hg != NULL, "BD-497 new hit group referencing SharedCol cs0 must resolve");
                    }
                    if (p_props) ID3D12StateObjectProperties_Release(p_props);
                    if (c_props) ID3D12StateObjectProperties_Release(c_props);
                    ID3D12StateObject_Release(&child->ID3D12StateObject_iface);
                }
                ID3D12StateObject_Release(&parent->ID3D12StateObject_iface);
            }
            ID3D12StateObject_Release(&shared_col->ID3D12StateObject_iface);
        }
    }

    /* 3. Deferred shader-bearing SharedCol re-imported across chained AddToStateObject (parent -> child1 -> child2):
     *    Must NOT recompile SharedCol shaders or shadow parent identifiers. */
    {
        D3D12_EXPORT_DESC sh_exps[2] = {
            { u"RayGen", NULL, D3D12_EXPORT_FLAG_NONE },
            { u"NS::NsMiss", NULL, D3D12_EXPORT_FLAG_NONE },
        };
        D3D12_DXIL_LIBRARY_DESC lib_sh = { { rt_so_exports_fixture_code, sizeof(rt_so_exports_fixture_code) }, 2, sh_exps };
        D3D12_STATE_SUBOBJECT sh_subs[2] = {
            { D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY, &lib_sh },
            { D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_SHADER_CONFIG, &scfg },
        };
        D3D12_STATE_OBJECT_DESC sh_desc = { D3D12_STATE_OBJECT_TYPE_COLLECTION, 2, sh_subs };
        struct d3d12_rt_state_object *def_col = NULL, *parent = NULL, *child1 = NULL, *child2 = NULL;
        HRESULT hr;

        mock_reset();
        hr = d3d12_rt_state_object_create(device, &sh_desc, NULL, &def_col);
        CHECK(hr == S_OK && def_col && def_col->deferred_data != NULL,
                "BD-497 deferred shader-bearing SharedCol must defer (hr=%#x)", (unsigned)hr);

        if (def_col)
        {
            D3D12_EXISTING_COLLECTION_DESC ec_def = { &def_col->ID3D12StateObject_iface, 0, NULL };
            D3D12_STATE_SUBOBJECT p_subs[3] = {
                { D3D12_STATE_SUBOBJECT_TYPE_STATE_OBJECT_CONFIG, &add_cfg },
                { D3D12_STATE_SUBOBJECT_TYPE_EXISTING_COLLECTION, &ec_def },
                { D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG, &pcfg },
            };
            D3D12_STATE_OBJECT_DESC p_desc = { D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE, 3, p_subs };

            hr = d3d12_rt_state_object_create(device, &p_desc, NULL, &parent);
            CHECK(hr == S_OK && parent && parent->exports_count == 2,
                    "BD-497 parent importing deferred SharedCol must succeed (hr=%#x exports=%zu)",
                    (unsigned)hr, parent ? parent->exports_count : 0);

            if (parent)
            {
                D3D12_EXPORT_DESC c1_exp = { u"rgs_c1", u"rgs_base", D3D12_EXPORT_FLAG_NONE };
                D3D12_DXIL_LIBRARY_DESC lib_c1 = { { rt_link_base_rgs_dxil, sizeof(rt_link_base_rgs_dxil) }, 1, &c1_exp };
                D3D12_STATE_SUBOBJECT d1_subs[3] = {
                    { D3D12_STATE_SUBOBJECT_TYPE_STATE_OBJECT_CONFIG, &add_cfg },
                    { D3D12_STATE_SUBOBJECT_TYPE_EXISTING_COLLECTION, &ec_def },
                    { D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY, &lib_c1 },
                };
                D3D12_STATE_OBJECT_DESC d1_desc = { D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE, 3, d1_subs };

                hr = d3d12_rt_state_object_add(device, &d1_desc, parent, &child1);
                CHECK(hr == S_OK && child1 && child1->exports_count == 3 && g_mock.last_library_count == 1,
                        "BD-497 AddToStateObject child1 re-importing deferred SharedCol must have 3 exports (hr=%#x exports=%zu libs=%u)",
                        (unsigned)hr, child1 ? child1->exports_count : 0, g_mock.last_library_count);

                if (child1)
                {
                    D3D12_EXPORT_DESC c2_exp = { u"rgs_c2", u"rgs_base", D3D12_EXPORT_FLAG_NONE };
                    D3D12_DXIL_LIBRARY_DESC lib_c2 = { { rt_link_base_rgs_dxil, sizeof(rt_link_base_rgs_dxil) }, 1, &c2_exp };
                    D3D12_STATE_SUBOBJECT d2_subs[3] = {
                        { D3D12_STATE_SUBOBJECT_TYPE_STATE_OBJECT_CONFIG, &add_cfg },
                        { D3D12_STATE_SUBOBJECT_TYPE_EXISTING_COLLECTION, &ec_def },
                        { D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY, &lib_c2 },
                    };
                    D3D12_STATE_OBJECT_DESC d2_desc = { D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE, 3, d2_subs };

                    hr = d3d12_rt_state_object_add(device, &d2_desc, child1, &child2);
                    CHECK(hr == S_OK && child2 && child2->exports_count == 4 && g_mock.last_library_count == 1,
                            "BD-497 chained AddToStateObject child2 re-importing deferred SharedCol must have 4 exports (hr=%#x exports=%zu libs=%u)",
                            (unsigned)hr, child2 ? child2->exports_count : 0, g_mock.last_library_count);

                    if (child2)
                    {
                        ID3D12StateObjectProperties *p_props = NULL, *c2_props = NULL;
                        if (ID3D12StateObject_QueryInterface(&parent->ID3D12StateObject_iface,
                                &IID_ID3D12StateObjectProperties, (void **)&p_props) == S_OK &&
                                ID3D12StateObject_QueryInterface(&child2->ID3D12StateObject_iface,
                                &IID_ID3D12StateObjectProperties, (void **)&c2_props) == S_OK)
                        {
                            void *p_rg = ID3D12StateObjectProperties_GetShaderIdentifier(p_props, u"RayGen");
                            void *c2_rg = ID3D12StateObjectProperties_GetShaderIdentifier(c2_props, u"RayGen");
                            CHECK(p_rg && p_rg == c2_rg,
                                    "BD-497 deferred SharedCol RayGen identifier must stay invariant across chained AddToStateObject (%p vs %p)",
                                    p_rg, c2_rg);
                            CHECK(ID3D12StateObjectProperties_GetShaderIdentifier(c2_props, u"rgs_c1") != NULL,
                                    "BD-497 rgs_c1 must resolve in child2");
                            CHECK(ID3D12StateObjectProperties_GetShaderIdentifier(c2_props, u"rgs_c2") != NULL,
                                    "BD-497 rgs_c2 must resolve in child2");
                        }
                        if (p_props) ID3D12StateObjectProperties_Release(p_props);
                        if (c2_props) ID3D12StateObjectProperties_Release(c2_props);
                        ID3D12StateObject_Release(&child2->ID3D12StateObject_iface);
                    }
                    ID3D12StateObject_Release(&child1->ID3D12StateObject_iface);
                }
                ID3D12StateObject_Release(&parent->ID3D12StateObject_iface);
            }
            ID3D12StateObject_Release(&def_col->ID3D12StateObject_iface);
        }
    }

    /* 4. Subset pExports exact match and partial overlap in AddToStateObject. */
    {
        D3D12_EXPORT_DESC sh_exps[2] = {
            { u"RayGen", NULL, D3D12_EXPORT_FLAG_NONE },
            { u"NS::NsMiss", NULL, D3D12_EXPORT_FLAG_NONE },
        };
        D3D12_DXIL_LIBRARY_DESC lib_sh = { { rt_so_exports_fixture_code, sizeof(rt_so_exports_fixture_code) }, 2, sh_exps };
        D3D12_STATE_SUBOBJECT sh_subs[3] = {
            { D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY, &lib_sh },
            { D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_SHADER_CONFIG, &scfg },
            { D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG, &pcfg },
        };
        D3D12_STATE_OBJECT_DESC sh_desc = { D3D12_STATE_OBJECT_TYPE_COLLECTION, 3, sh_subs };
        struct d3d12_rt_state_object *col = NULL, *parent = NULL, *child_same = NULL, *child_overlap = NULL;
        HRESULT hr;

        mock_reset();
        hr = d3d12_rt_state_object_create(device, &sh_desc, NULL, &col);
        CHECK(hr == S_OK && col != NULL, "BD-497 subset SharedCol creation (hr=%#x)", (unsigned)hr);

        if (col)
        {
            D3D12_EXPORT_DESC sub1[1] = { { u"RayGen", NULL, D3D12_EXPORT_FLAG_NONE } };
            D3D12_EXISTING_COLLECTION_DESC ec_sub1 = { &col->ID3D12StateObject_iface, 1, sub1 };
            D3D12_EXISTING_COLLECTION_DESC ec_sub2 = { &col->ID3D12StateObject_iface, 2, sh_exps };
            D3D12_STATE_SUBOBJECT p_subs[2] = {
                { D3D12_STATE_SUBOBJECT_TYPE_STATE_OBJECT_CONFIG, &add_cfg },
                { D3D12_STATE_SUBOBJECT_TYPE_EXISTING_COLLECTION, &ec_sub1 },
            };
            D3D12_STATE_OBJECT_DESC p_desc = { D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE, 2, p_subs };

            hr = d3d12_rt_state_object_create(device, &p_desc, NULL, &parent);
            CHECK(hr == S_OK && parent && parent->exports_count == 1,
                    "BD-497 parent with subset export must have 1 export (hr=%#x)", (unsigned)hr);

            if (parent)
            {
                D3D12_STATE_SUBOBJECT d_same_subs[2] = {
                    { D3D12_STATE_SUBOBJECT_TYPE_STATE_OBJECT_CONFIG, &add_cfg },
                    { D3D12_STATE_SUBOBJECT_TYPE_EXISTING_COLLECTION, &ec_sub1 },
                };
                D3D12_STATE_OBJECT_DESC d_same_desc = { D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE, 2, d_same_subs };
                D3D12_STATE_SUBOBJECT d_ov_subs[2] = {
                    { D3D12_STATE_SUBOBJECT_TYPE_STATE_OBJECT_CONFIG, &add_cfg },
                    { D3D12_STATE_SUBOBJECT_TYPE_EXISTING_COLLECTION, &ec_sub2 },
                };
                D3D12_STATE_OBJECT_DESC d_ov_desc = { D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE, 2, d_ov_subs };

                hr = d3d12_rt_state_object_add(device, &d_same_desc, parent, &child_same);
                CHECK(hr == S_OK && child_same && child_same->exports_count == 1 && g_mock.last_library_count == 1,
                        "BD-497 AddToStateObject with identical subset pExports must have 1 export and 1 library (hr=%#x exports=%zu libs=%u)",
                        (unsigned)hr, child_same ? child_same->exports_count : 0, g_mock.last_library_count);
                if (child_same)
                    ID3D12StateObject_Release(&child_same->ID3D12StateObject_iface);

                hr = d3d12_rt_state_object_add(device, &d_ov_desc, parent, &child_overlap);
                CHECK(hr == S_OK && child_overlap && child_overlap->exports_count == 2,
                        "BD-497 AddToStateObject with overlapping subset pExports must emit 2 unique exports (hr=%#x exports=%zu)",
                        (unsigned)hr, child_overlap ? child_overlap->exports_count : 0);
                if (child_overlap)
                {
                    ID3D12StateObjectProperties *p_props = NULL, *c_props = NULL;
                    if (ID3D12StateObject_QueryInterface(&parent->ID3D12StateObject_iface,
                            &IID_ID3D12StateObjectProperties, (void **)&p_props) == S_OK &&
                            ID3D12StateObject_QueryInterface(&child_overlap->ID3D12StateObject_iface,
                            &IID_ID3D12StateObjectProperties, (void **)&c_props) == S_OK)
                    {
                        void *p_rg = ID3D12StateObjectProperties_GetShaderIdentifier(p_props, u"RayGen");
                        void *c_rg = ID3D12StateObjectProperties_GetShaderIdentifier(c_props, u"RayGen");
                        void *c_ms = ID3D12StateObjectProperties_GetShaderIdentifier(c_props, u"NS::NsMiss");
                        CHECK(p_rg && p_rg == c_rg, "BD-497 overlapping subset must preserve parent RayGen identifier");
                        CHECK(c_ms != NULL, "BD-497 overlapping subset must add NS::NsMiss");
                    }
                    if (p_props) ID3D12StateObjectProperties_Release(p_props);
                    if (c_props) ID3D12StateObjectProperties_Release(c_props);
                    ID3D12StateObject_Release(&child_overlap->ID3D12StateObject_iface);
                }

                /* Identity rename { RayGen, RayGen } must deduplicate against { RayGen, NULL },
                 * whereas distinct renames { RayGenAliasB, RayGen } and { RayGenAliasC, RayGen } must NOT. */
                {
                    D3D12_EXPORT_DESC id_ren[1] = { { u"RayGen", u"RayGen", D3D12_EXPORT_FLAG_NONE } };
                    D3D12_EXPORT_DESC dist_ren[2] = {
                        { u"RayGenAliasB", u"RayGen", D3D12_EXPORT_FLAG_NONE },
                        { u"RayGenAliasC", u"RayGen", D3D12_EXPORT_FLAG_NONE },
                    };
                    D3D12_EXISTING_COLLECTION_DESC ec_id_ren = { &col->ID3D12StateObject_iface, 1, id_ren };
                    D3D12_EXISTING_COLLECTION_DESC ec_dist_ren = { &col->ID3D12StateObject_iface, 2, dist_ren };
                    D3D12_STATE_SUBOBJECT d_id_subs[2] = {
                        { D3D12_STATE_SUBOBJECT_TYPE_STATE_OBJECT_CONFIG, &add_cfg },
                        { D3D12_STATE_SUBOBJECT_TYPE_EXISTING_COLLECTION, &ec_id_ren },
                    };
                    D3D12_STATE_SUBOBJECT d_dist_subs[2] = {
                        { D3D12_STATE_SUBOBJECT_TYPE_STATE_OBJECT_CONFIG, &add_cfg },
                        { D3D12_STATE_SUBOBJECT_TYPE_EXISTING_COLLECTION, &ec_dist_ren },
                    };
                    D3D12_STATE_OBJECT_DESC d_id_desc = { D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE, 2, d_id_subs };
                    D3D12_STATE_OBJECT_DESC d_dist_desc = { D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE, 2, d_dist_subs };
                    struct d3d12_rt_state_object *child_id = NULL, *child_dist = NULL;

                    hr = d3d12_rt_state_object_add(device, &d_id_desc, parent, &child_id);
                    CHECK(hr == S_OK && child_id && child_id->exports_count == 1 && g_mock.last_library_count == 1,
                            "BD-497 identity rename {RayGen, RayGen} must deduplicate cleanly (hr=%#x exports=%zu libs=%u)",
                            (unsigned)hr, child_id ? child_id->exports_count : 0, g_mock.last_library_count);
                    if (child_id)
                        ID3D12StateObject_Release(&child_id->ID3D12StateObject_iface);

                    hr = d3d12_rt_state_object_add(device, &d_dist_desc, parent, &child_dist);
                    CHECK(hr == S_OK && child_dist && child_dist->exports_count == 3,
                            "BD-497 distinct renames {RayGenAliasB, RayGen} and {RayGenAliasC, RayGen} must both export (hr=%#x exports=%zu)",
                            (unsigned)hr, child_dist ? child_dist->exports_count : 0);
                    if (child_dist)
                    {
                        ID3D12StateObjectProperties *c_props = NULL;
                        if (ID3D12StateObject_QueryInterface(&child_dist->ID3D12StateObject_iface,
                                &IID_ID3D12StateObjectProperties, (void **)&c_props) == S_OK && c_props)
                        {
                            CHECK(ID3D12StateObjectProperties_GetShaderIdentifier(c_props, u"RayGen") != NULL &&
                                    ID3D12StateObjectProperties_GetShaderIdentifier(c_props, u"RayGenAliasB") != NULL &&
                                    ID3D12StateObjectProperties_GetShaderIdentifier(c_props, u"RayGenAliasC") != NULL,
                                    "BD-497 parent RayGen and both distinct aliases must resolve");
                            ID3D12StateObjectProperties_Release(c_props);
                        }
                        ID3D12StateObject_Release(&child_dist->ID3D12StateObject_iface);
                    }
                }

                /* Widening: parent imported subset { RayGen }, AddToStateObject imports full collection (NumExports=0). */
                {
                    D3D12_EXISTING_COLLECTION_DESC ec_full = { &col->ID3D12StateObject_iface, 0, NULL };
                    D3D12_STATE_SUBOBJECT d_wide_subs[2] = {
                        { D3D12_STATE_SUBOBJECT_TYPE_STATE_OBJECT_CONFIG, &add_cfg },
                        { D3D12_STATE_SUBOBJECT_TYPE_EXISTING_COLLECTION, &ec_full },
                    };
                    D3D12_STATE_OBJECT_DESC d_wide_desc = { D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE, 2, d_wide_subs };
                    struct d3d12_rt_state_object *child_wide = NULL;

                    hr = d3d12_rt_state_object_add(device, &d_wide_desc, parent, &child_wide);
                    CHECK(hr == S_OK && child_wide && child_wide->exports_count == 2,
                            "BD-497 AddToStateObject widening subset to NumExports=0 must emit 2 unique exports (hr=%#x exports=%zu)",
                            (unsigned)hr, child_wide ? child_wide->exports_count : 0);
                    if (child_wide)
                    {
                        ID3D12StateObjectProperties *p_props = NULL, *c_props = NULL;
                        if (ID3D12StateObject_QueryInterface(&parent->ID3D12StateObject_iface,
                                &IID_ID3D12StateObjectProperties, (void **)&p_props) == S_OK &&
                                ID3D12StateObject_QueryInterface(&child_wide->ID3D12StateObject_iface,
                                &IID_ID3D12StateObjectProperties, (void **)&c_props) == S_OK)
                        {
                            void *p_rg = ID3D12StateObjectProperties_GetShaderIdentifier(p_props, u"RayGen");
                            void *c_rg = ID3D12StateObjectProperties_GetShaderIdentifier(c_props, u"RayGen");
                            void *c_ms = ID3D12StateObjectProperties_GetShaderIdentifier(c_props, u"NS::NsMiss");
                            CHECK(p_rg && p_rg == c_rg, "BD-497 widening must preserve parent RayGen identifier");
                            CHECK(c_ms != NULL, "BD-497 widening must add NS::NsMiss");
                        }
                        if (p_props) ID3D12StateObjectProperties_Release(p_props);
                        if (c_props) ID3D12StateObjectProperties_Release(c_props);
                        ID3D12StateObject_Release(&child_wide->ID3D12StateObject_iface);
                    }
                }
                ID3D12StateObject_Release(&parent->ID3D12StateObject_iface);
            }
            ID3D12StateObject_Release(&col->ID3D12StateObject_iface);
        }
    }

    /* 5. Associations-only SharedCol (GLOBAL_ROOT_SIGNATURE with ALLOW_EXTERNAL) re-imported in AddToStateObject. */
    {
        struct d3d12_root_signature global_rs;
        D3D12_GLOBAL_ROOT_SIGNATURE grs_desc;
        D3D12_STATE_SUBOBJECT assoc_subs[2];
        D3D12_STATE_OBJECT_DESC assoc_desc = { D3D12_STATE_OBJECT_TYPE_COLLECTION, 2, assoc_subs };
        struct d3d12_rt_state_object *assoc_col = NULL, *parent = NULL, *child = NULL;
        HRESULT hr;

        init_mock_rs(&global_rs, device, 0x7777u, NULL, 0, NULL, 0, NULL, 0);
        grs_desc.pGlobalRootSignature = &global_rs.ID3D12RootSignature_iface;
        assoc_subs[0].Type = D3D12_STATE_SUBOBJECT_TYPE_STATE_OBJECT_CONFIG;
        assoc_subs[0].pDesc = &ext_cfg;
        assoc_subs[1].Type = D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE;
        assoc_subs[1].pDesc = &grs_desc;

        mock_reset();
        hr = d3d12_rt_state_object_create(device, &assoc_desc, NULL, &assoc_col);
        CHECK(hr == S_OK && assoc_col && assoc_col->deferred_data != NULL,
                "BD-497 associations-only SharedCol creation (hr=%#x)", (unsigned)hr);

        if (assoc_col)
        {
            D3D12_EXISTING_COLLECTION_DESC ec_assoc = { &assoc_col->ID3D12StateObject_iface, 0, NULL };
            D3D12_DXIL_LIBRARY_DESC lib_base = { { rt_link_base_rgs_dxil, sizeof(rt_link_base_rgs_dxil) }, 0, NULL };
            D3D12_STATE_SUBOBJECT p_subs[5] = {
                { D3D12_STATE_SUBOBJECT_TYPE_STATE_OBJECT_CONFIG, &add_cfg },
                { D3D12_STATE_SUBOBJECT_TYPE_EXISTING_COLLECTION, &ec_assoc },
                { D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY, &lib_base },
                { D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_SHADER_CONFIG, &scfg },
                { D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG, &pcfg },
            };
            D3D12_STATE_OBJECT_DESC p_desc = { D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE, 5, p_subs };

            hr = d3d12_rt_state_object_create(device, &p_desc, NULL, &parent);
            CHECK(hr == S_OK && parent && parent->exports_count == 1,
                    "BD-497 parent with associations-only SharedCol must succeed (hr=%#x)", (unsigned)hr);

            if (parent)
            {
                D3D12_EXPORT_DESC d_exp = { u"rgs_assoc_delta", u"rgs_base", D3D12_EXPORT_FLAG_NONE };
                D3D12_DXIL_LIBRARY_DESC lib_d = { { rt_link_base_rgs_dxil, sizeof(rt_link_base_rgs_dxil) }, 1, &d_exp };
                D3D12_STATE_SUBOBJECT d_subs[3] = {
                    { D3D12_STATE_SUBOBJECT_TYPE_STATE_OBJECT_CONFIG, &add_cfg },
                    { D3D12_STATE_SUBOBJECT_TYPE_EXISTING_COLLECTION, &ec_assoc },
                    { D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY, &lib_d },
                };
                D3D12_STATE_OBJECT_DESC d_desc = { D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE, 3, d_subs };

                hr = d3d12_rt_state_object_add(device, &d_desc, parent, &child);
                CHECK(hr == S_OK && child && child->exports_count == 2 && g_mock.last_library_count == 1,
                        "BD-497 AddToStateObject re-importing associations-only SharedCol must succeed (hr=%#x exports=%zu libs=%u)",
                        (unsigned)hr, child ? child->exports_count : 0, g_mock.last_library_count);
                if (child)
                    ID3D12StateObject_Release(&child->ID3D12StateObject_iface);
                ID3D12StateObject_Release(&parent->ID3D12StateObject_iface);
            }
            ID3D12StateObject_Release(&assoc_col->ID3D12StateObject_iface);
        }
    }

    destroy_mock_device(device);
}

int main(void)
{
    test_null_guards();
    test_empty_and_partial_config_collections();
    test_uncompiled_hitgroup_deferral_and_destruction_notifier();
    test_collection_shader_config_optional_pipeline_config_and_rename();
    test_dxil_library_exports_overloads_mangling_and_helpers();
    test_cross_library_function_linking();
    test_partial_compile_allow_both_flags();
    test_add_to_state_object_reimport_collection();

    if (failures)
    {
        fprintf(stderr, "rt_so_test: %u failure(s).\n", failures);
        return 1;
    }

    printf("rt_so_test: PASS (BD-496/BD-497 NULL guards, optional configs, deferral, multi-rename, hit-group closure, compiled find_entry, cross-library DXIL function linking, partial compile ALLOW_LOCAL|ALLOW_EXTERNAL, AddToStateObject duplicate collection dedup).\n");
    return 0;
}
