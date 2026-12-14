/* SPDX-License-Identifier: MIT
 * Offline host tests for Phase 2 Milestone 2A (Shader Model 6.10 baseline & Agility SDK 1.621):
 * - Retail 1.621 IDL enum values, struct sizes, PSO/SO DebugBreak flags, and vkd3d_shader_meta layout.
 * - Multi-GPU SM 6.10 capability derivation (GFX10 without WMMA, GFX11+ with WMMA, GPUs without
 *   VK_KHR_ray_tracing_position_fetch, GPUs without mesh shaders) with zero PCI-ID hardcoding.
 * - CheckFeatureSupport & QueryAdapterCaps allowlisting for features 72, 74, 77, 81 and SHADER_MODEL.
 * - Automatic BLAS VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_DATA_ACCESS_BIT_KHR gating.
 * - End-to-end DXIL 1.10 -> SPIR-V compilation via vkd3d_shader_compile_dxbc for DebugBreak
 *   (Default / ForceNop / AlwaysBreak), GroupSharedLimit admission/rejection, RayQuery position fetch,
 *   and per-stage shader meta validation.
 * No GPU or Vulkan driver required.
 */
#define VKD3D_DBG_CHANNEL VKD3D_DBG_CHANNEL_API

#include "../vkd3d/vkd3d_private.h"
#include <spirv/unified1/spirv.h>
#include "../../subprojects/dxil-spirv/tests/sm610_baseline_fixture.h"

#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned int failures;
static unsigned int checks;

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
    ++checks; \
    if (!(cond)) { \
        fprintf(stderr, "FAIL (%s:%d): ", __FILE__, __LINE__); \
        fprintf(stderr, __VA_ARGS__); \
        fprintf(stderr, "\n"); \
        ++failures; \
    } \
} while (0)

static void init_mock_sm69_device(struct d3d12_device *device, bool position_fetch,
        bool coopmat, bool mesh_shaders, uint32_t cs_shared, uint32_t as_shared, uint32_t ms_shared)
{
    memset(device, 0, sizeof(*device));

    device->device_info.vulkan_1_1_properties.subgroupSize = 64;
    device->device_info.vulkan_1_1_properties.subgroupSupportedOperations =
            VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
            VK_SUBGROUP_FEATURE_BASIC_BIT |
            VK_SUBGROUP_FEATURE_BALLOT_BIT |
            VK_SUBGROUP_FEATURE_SHUFFLE_BIT |
            VK_SUBGROUP_FEATURE_QUAD_BIT |
            VK_SUBGROUP_FEATURE_VOTE_BIT;
    device->device_info.vulkan_1_1_properties.subgroupSupportedStages =
            VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

    device->device_info.vulkan_1_2_properties.driverID = VK_DRIVER_ID_MESA_RADV;
    device->device_info.vulkan_1_2_properties.denormBehaviorIndependence =
            VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_ALL;
    device->device_info.vulkan_1_2_properties.shaderDenormFlushToZeroFloat32 = VK_TRUE;
    device->device_info.vulkan_1_2_properties.shaderDenormPreserveFloat32 = VK_TRUE;

    device->device_info.vulkan_1_2_features.scalarBlockLayout = VK_TRUE;
    device->device_info.vulkan_1_2_features.shaderBufferInt64Atomics = VK_TRUE;
    device->device_info.vulkan_1_2_features.shaderInt8 = VK_TRUE;

    device->device_info.vulkan_1_3_features.subgroupSizeControl = VK_TRUE;
    device->device_info.vulkan_1_3_features.computeFullSubgroups = VK_TRUE;
    device->device_info.vulkan_1_3_properties.requiredSubgroupSizeStages = VK_SHADER_STAGE_COMPUTE_BIT;
    device->device_info.vulkan_1_3_properties.minSubgroupSize = 32;
    device->device_info.vulkan_1_3_properties.maxSubgroupSize = 64;

    device->device_info.features2.features.shaderInt16 = VK_TRUE;
    device->device_info.compute_shader_derivatives_features_khr.computeDerivativeGroupLinear = VK_TRUE;
    device->device_info.shader_maximal_reconvergence_features.shaderMaximalReconvergence = VK_TRUE;
    device->device_info.shader_quad_control_features.shaderQuadControl = VK_TRUE;
    device->device_info.maintenance_9_features.maintenance9 = VK_TRUE;
    device->device_info.long_vector_features.longVector = VK_TRUE;
    device->device_info.long_vector_properties.maxVectorComponents = 1024;
    device->device_info.invocation_reorder_features.rayTracingInvocationReorder = VK_TRUE;

    device->device_info.ray_tracing_position_fetch_features.rayTracingPositionFetch =
            position_fetch ? VK_TRUE : VK_FALSE;
    device->device_info.cooperative_matrix_features.cooperativeMatrix = coopmat ? VK_TRUE : VK_FALSE;

    device->device_info.properties2.properties.limits.maxComputeSharedMemorySize = cs_shared;
    device->device_info.mesh_shader_properties.maxTaskSharedMemorySize = as_shared;
    device->device_info.mesh_shader_properties.maxMeshSharedMemorySize = ms_shared;

    device->d3d12_caps.options5.RaytracingTier = D3D12_RAYTRACING_TIER_1_1;
    device->d3d12_caps.options7.MeshShaderTier = mesh_shaders ?
            D3D12_MESH_SHADER_TIER_1 : D3D12_MESH_SHADER_TIER_NOT_SUPPORTED;
}

static void init_all_sm610_caps(struct d3d12_device *device)
{
    d3d12_device_caps_init_shader_model(device);
    d3d12_device_caps_init_feature_variable_groupshared_limits(device);
    d3d12_device_caps_init_feature_debug_break(device);
    d3d12_device_caps_init_feature_linear_algebra_support(device);
    d3d12_device_caps_init_feature_uav_of_depth_stencil(device);
}

static void test_abi_layouts(void)
{
    CHECK(D3D_SHADER_MODEL_6_10 == 0x6a, "D3D_SHADER_MODEL_6_10 = %#x", D3D_SHADER_MODEL_6_10);
    CHECK(D3D12_FEATURE_VARIABLE_GROUPSHARED_LIMITS == 72, "feature 72 mismatch");
    CHECK(D3D12_FEATURE_DEBUG_BREAK == 74, "feature 74 mismatch");
    CHECK(D3D12_FEATURE_LINEAR_ALGEBRA_SUPPORT == 77, "feature 77 mismatch");
    CHECK(D3D12_FEATURE_LINEAR_ALGEBRA_MATRIX_OPERATION_SUPPORT == 78, "feature 78 mismatch");
    CHECK(D3D12_FEATURE_LINEAR_ALGEBRA_OPERATION_ENUMERATION == 80, "feature 80 mismatch");
    CHECK(D3D12_FEATURE_UAV_OF_DEPTH_STENCIL == 81, "feature 81 mismatch");

    CHECK(sizeof(D3D12_FEATURE_DATA_VARIABLE_GROUPSHARED_LIMITS) == 12, "var groupshared size %zu",
            sizeof(D3D12_FEATURE_DATA_VARIABLE_GROUPSHARED_LIMITS));
    CHECK(sizeof(D3D12_FEATURE_DATA_DEBUG_BREAK) == 12, "debug break size %zu",
            sizeof(D3D12_FEATURE_DATA_DEBUG_BREAK));
    CHECK(sizeof(D3D12_FEATURE_DATA_LINEAR_ALGEBRA_SUPPORT) == 4, "linalg support size %zu",
            sizeof(D3D12_FEATURE_DATA_LINEAR_ALGEBRA_SUPPORT));
    CHECK(sizeof(D3D12_FEATURE_DATA_UAV_OF_DEPTH_STENCIL) == 8, "uav of ds size %zu",
            sizeof(D3D12_FEATURE_DATA_UAV_OF_DEPTH_STENCIL));

    CHECK(D3D12_LINEAR_ALGEBRA_TIER_NOT_SUPPORTED == 0x00, "linalg tier 0 mismatch");
    CHECK(D3D12_LINEAR_ALGEBRA_TIER_1_0 == 0x10, "linalg tier 1.0 mismatch");

    CHECK(D3D12_PIPELINE_STATE_FLAG_DEBUG_BREAK_ALWAYS_BREAK == 0x20, "pso always_break flag mismatch");
    CHECK(D3D12_PIPELINE_STATE_FLAG_DEBUG_BREAK_FORCE_NOP == 0x40, "pso force_nop flag mismatch");
    CHECK(D3D12_STATE_OBJECT_FLAG_DEBUG_BREAK_ALWAYS_BREAK == 0x80, "so always_break flag mismatch");
    CHECK(D3D12_STATE_OBJECT_FLAG_DEBUG_BREAK_FORCE_NOP == 0x100, "so force_nop flag mismatch");
    CHECK(sizeof(struct vkd3d_shader_meta) == 32, "vkd3d_shader_meta size %zu", sizeof(struct vkd3d_shader_meta));
}

static void test_sm610_caps_derivation(void)
{
    D3D12_FEATURE_DATA_VARIABLE_GROUPSHARED_LIMITS vgs;
    D3D12_FEATURE_DATA_LINEAR_ALGEBRA_SUPPORT linalg;
    D3D12_FEATURE_DATA_UAV_OF_DEPTH_STENCIL uav_ds;
    D3D12_FEATURE_DATA_SHADER_MODEL sm;
    D3D12_FEATURE_DATA_DEBUG_BREAK dbg;
    struct d3d12_device *device;
    HRESULT hr;

    device = vkd3d_calloc(1, sizeof(*device));
    CHECK(device != NULL, "alloc device");
    if (!device)
        return;

    /* Case 1: GFX10 / GFX10_3 profile (position fetch YES, WMMA NO, mesh YES, RADV 64K/64K/28K LDS). */
    init_mock_sm69_device(device, true, false, true, 65536u, 65536u, 28672u);
    init_all_sm610_caps(device);
    CHECK(device->d3d12_caps.max_shader_model == D3D_SHADER_MODEL_6_10,
            "GFX10 should promote to SM 6.10, got %#x", device->d3d12_caps.max_shader_model);

    sm.HighestShaderModel = D3D_SHADER_MODEL_6_10;
    hr = d3d12_device_check_feature_support(device, D3D12_FEATURE_SHADER_MODEL, &sm, sizeof(sm));
    CHECK(hr == S_OK && sm.HighestShaderModel == D3D_SHADER_MODEL_6_10,
            "SHADER_MODEL query returned hr=%#x sm=%#x", (unsigned)hr, sm.HighestShaderModel);

    sm.HighestShaderModel = D3D_SHADER_MODEL_6_8;
    hr = d3d12_device_check_feature_support(device, D3D12_FEATURE_SHADER_MODEL, &sm, sizeof(sm));
    CHECK(hr == S_OK && sm.HighestShaderModel == D3D_SHADER_MODEL_6_8,
            "SHADER_MODEL clamping failed: hr=%#x sm=%#x", (unsigned)hr, sm.HighestShaderModel);

    memset(&vgs, 0xaa, sizeof(vgs));
    hr = d3d12_device_check_feature_support(device, D3D12_FEATURE_VARIABLE_GROUPSHARED_LIMITS, &vgs, sizeof(vgs));
    CHECK(hr == S_OK && vgs.MaxGroupSharedMemoryPerGroupCS == 65536u &&
            vgs.MaxGroupSharedMemoryPerGroupAS == 65536u &&
            vgs.MaxGroupSharedMemoryPerGroupMS == 28672u,
            "GFX10 var groupshared hr=%#x CS=%u AS=%u MS=%u",
            (unsigned)hr, vgs.MaxGroupSharedMemoryPerGroupCS,
            vgs.MaxGroupSharedMemoryPerGroupAS, vgs.MaxGroupSharedMemoryPerGroupMS);

    memset(&dbg, 0xaa, sizeof(dbg));
    hr = d3d12_device_check_feature_support(device, D3D12_FEATURE_DEBUG_BREAK, &dbg, sizeof(dbg));
    CHECK(hr == S_OK && !dbg.HaltSupported && !dbg.LiveDebuggingSupported && !dbg.CpuSupported,
            "DebugBreak hr=%#x halt=%d live=%d cpu=%d",
            (unsigned)hr, dbg.HaltSupported, dbg.LiveDebuggingSupported, dbg.CpuSupported);

    memset(&linalg, 0xaa, sizeof(linalg));
    hr = d3d12_device_check_feature_support(device, D3D12_FEATURE_LINEAR_ALGEBRA_SUPPORT, &linalg, sizeof(linalg));
    CHECK(hr == S_OK && linalg.LinearAlgebraTier == D3D12_LINEAR_ALGEBRA_TIER_NOT_SUPPORTED,
            "GFX10 LinearAlgebra hr=%#x tier=%#x", (unsigned)hr, linalg.LinearAlgebraTier);

    memset(&uav_ds, 0xaa, sizeof(uav_ds));
    hr = d3d12_device_check_feature_support(device, D3D12_FEATURE_UAV_OF_DEPTH_STENCIL, &uav_ds, sizeof(uav_ds));
    CHECK(hr == S_OK && !uav_ds.UAVOfDepthStencilSupported && !uav_ds.D32S8Interleaved,
            "UAVOfDepthStencil hr=%#x sup=%d inter=%d",
            (unsigned)hr, uav_ds.UAVOfDepthStencilSupported, uav_ds.D32S8Interleaved);

    /* Invalid payload sizes must return E_INVALIDARG. */
    CHECK(d3d12_device_check_feature_support(device, D3D12_FEATURE_VARIABLE_GROUPSHARED_LIMITS, &vgs, 4) == E_INVALIDARG,
            "bad size for VARIABLE_GROUPSHARED_LIMITS");
    CHECK(d3d12_device_check_feature_support(device, D3D12_FEATURE_DEBUG_BREAK, &dbg, 4) == E_INVALIDARG,
            "bad size for DEBUG_BREAK");
    CHECK(d3d12_device_check_feature_support(device, D3D12_FEATURE_LINEAR_ALGEBRA_SUPPORT, &linalg, 8) == E_INVALIDARG,
            "bad size for LINEAR_ALGEBRA_SUPPORT");
    CHECK(d3d12_device_check_feature_support(device, D3D12_FEATURE_UAV_OF_DEPTH_STENCIL, &uav_ds, 4) == E_INVALIDARG,
            "bad size for UAV_OF_DEPTH_STENCIL");

    /* QueryAdapterCaps allowlist must include all Milestone 2A features. */
    CHECK(vkd3d_adapter_caps_answers(D3D12_FEATURE_SHADER_MODEL), "adapter caps answers SHADER_MODEL");
    CHECK(vkd3d_adapter_caps_answers(D3D12_FEATURE_VARIABLE_GROUPSHARED_LIMITS), "adapter caps answers 72");
    CHECK(vkd3d_adapter_caps_answers(D3D12_FEATURE_DEBUG_BREAK), "adapter caps answers 74");
    CHECK(vkd3d_adapter_caps_answers(D3D12_FEATURE_LINEAR_ALGEBRA_SUPPORT), "adapter caps answers 77");
    CHECK(vkd3d_adapter_caps_answers(D3D12_FEATURE_UAV_OF_DEPTH_STENCIL), "adapter caps answers 81");

    /* Case 2: GFX11+ profile (position fetch YES, WMMA YES) -> SM 6.10, M2A LinearAlgebraTier still NOT_SUPPORTED. */
    init_mock_sm69_device(device, true, true, true, 65536u, 65536u, 28672u);
    init_all_sm610_caps(device);
    CHECK(device->d3d12_caps.max_shader_model == D3D_SHADER_MODEL_6_10,
            "GFX11+ should promote to SM 6.10, got %#x", device->d3d12_caps.max_shader_model);
    CHECK(device->d3d12_caps.linear_algebra_support.LinearAlgebraTier == D3D12_LINEAR_ALGEBRA_TIER_NOT_SUPPORTED,
            "M2A GFX11+ LinearAlgebraTier should stay NOT_SUPPORTED until M2B");

    /* Case 3: GPU without VK_KHR_ray_tracing_position_fetch -> stays at SM 6.9, var groupshared = {0,0,0}. */
    init_mock_sm69_device(device, false, true, true, 65536u, 65536u, 28672u);
    init_all_sm610_caps(device);
    CHECK(device->d3d12_caps.max_shader_model == D3D_SHADER_MODEL_6_9,
            "GPU without position fetch must stay SM 6.9, got %#x", device->d3d12_caps.max_shader_model);
    CHECK(device->d3d12_caps.variable_groupshared_limits.MaxGroupSharedMemoryPerGroupCS == 0 &&
            device->d3d12_caps.variable_groupshared_limits.MaxGroupSharedMemoryPerGroupAS == 0 &&
            device->d3d12_caps.variable_groupshared_limits.MaxGroupSharedMemoryPerGroupMS == 0,
            "SM 6.9 var groupshared must be zero");
    CHECK(d3d12_device_get_max_group_shared_memory_bytes(device, VK_SHADER_STAGE_COMPUTE_BIT) == 32768u,
            "SM 6.9 CS limit must clamp to 32768");
    CHECK(d3d12_device_get_max_group_shared_memory_bytes(device, VK_SHADER_STAGE_MESH_BIT_EXT) == 28672u,
            "SM 6.9 MS limit must clamp to 28672");

    /* Case 4: SM 6.10 GPU without mesh shaders -> CS populated, AS/MS zero. */
    init_mock_sm69_device(device, true, false, false, 65536u, 65536u, 28672u);
    init_all_sm610_caps(device);
    CHECK(device->d3d12_caps.max_shader_model == D3D_SHADER_MODEL_6_10, "no-mesh GPU SM 6.10");
    CHECK(device->d3d12_caps.variable_groupshared_limits.MaxGroupSharedMemoryPerGroupCS == 65536u &&
            device->d3d12_caps.variable_groupshared_limits.MaxGroupSharedMemoryPerGroupAS == 0 &&
            device->d3d12_caps.variable_groupshared_limits.MaxGroupSharedMemoryPerGroupMS == 0,
            "no-mesh GPU var groupshared CS=%u AS=%u MS=%u",
            device->d3d12_caps.variable_groupshared_limits.MaxGroupSharedMemoryPerGroupCS,
            device->d3d12_caps.variable_groupshared_limits.MaxGroupSharedMemoryPerGroupAS,
            device->d3d12_caps.variable_groupshared_limits.MaxGroupSharedMemoryPerGroupMS);

    vkd3d_free(device);
}

static void test_blas_position_fetch_flag(void)
{
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS inputs;
    VkAccelerationStructureBuildGeometryInfoKHR build_info;
    VkAccelerationStructureGeometryKHR geom_info;
    D3D12_RAYTRACING_GEOMETRY_DESC geom_desc;
    struct d3d12_device *device;
    uint32_t prim_count = 0;

    device = vkd3d_calloc(1, sizeof(*device));
    CHECK(device != NULL, "alloc device");
    if (!device)
        return;

    memset(&geom_desc, 0, sizeof(geom_desc));
    geom_desc.Type = D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS;
    geom_desc.AABBs.AABBCount = 1;
    geom_desc.AABBs.AABBs.StartAddress = 0x1000;
    geom_desc.AABBs.AABBs.StrideInBytes = 24;

    /* BLAS with rayTracingPositionFetch enabled automatically sets ALLOW_DATA_ACCESS_BIT_KHR. */
    init_mock_sm69_device(device, true, false, true, 65536u, 65536u, 28672u);
    memset(&inputs, 0, sizeof(inputs));
    inputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;
    inputs.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_NONE;
    inputs.NumDescs = 1;
    inputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
    inputs.pGeometryDescs = &geom_desc;
    CHECK(vkd3d_acceleration_structure_convert_inputs(device, &inputs, &build_info,
            &geom_info, NULL, NULL, &prim_count), "convert BLAS inputs");
    CHECK((build_info.flags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_DATA_ACCESS_BIT_KHR) != 0,
            "BLAS with position fetch must set ALLOW_DATA_ACCESS_BIT_KHR");

    /* TLAS must never set ALLOW_DATA_ACCESS_BIT_KHR even if preview flag 0x100 is passed. */
    inputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
    inputs.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_DATA_ACCESS_SM_6_10_PREVIEW;
    inputs.InstanceDescs = 0x2000;
    CHECK(vkd3d_acceleration_structure_convert_inputs(device, &inputs, &build_info,
            &geom_info, NULL, NULL, &prim_count), "convert TLAS inputs");
    CHECK((build_info.flags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_DATA_ACCESS_BIT_KHR) == 0,
            "TLAS must not set ALLOW_DATA_ACCESS_BIT_KHR");

    /* BLAS without rayTracingPositionFetch must strip ALLOW_DATA_ACCESS_BIT_KHR. */
    init_mock_sm69_device(device, false, false, true, 65536u, 65536u, 28672u);
    inputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;
    inputs.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_DATA_ACCESS_SM_6_10_PREVIEW;
    inputs.pGeometryDescs = &geom_desc;
    CHECK(vkd3d_acceleration_structure_convert_inputs(device, &inputs, &build_info,
            &geom_info, NULL, NULL, &prim_count), "convert BLAS inputs without position fetch");
    CHECK((build_info.flags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_DATA_ACCESS_BIT_KHR) == 0,
            "BLAS without position fetch must not set ALLOW_DATA_ACCESS_BIT_KHR");

    vkd3d_free(device);
}

static void test_debug_break_flag_helpers(void)
{
    enum vkd3d_shader_debug_break_behavior behavior = VKD3D_SHADER_DEBUG_BREAK_BEHAVIOR_ALWAYS_BREAK;

    CHECK(vkd3d_debug_break_behavior_from_pso_flags(D3D12_PIPELINE_STATE_FLAG_NONE, &behavior) &&
            behavior == VKD3D_SHADER_DEBUG_BREAK_BEHAVIOR_DEFAULT, "PSO NONE -> DEFAULT");
    CHECK(vkd3d_debug_break_behavior_from_pso_flags(D3D12_PIPELINE_STATE_FLAG_DEBUG_BREAK_ALWAYS_BREAK, &behavior) &&
            behavior == VKD3D_SHADER_DEBUG_BREAK_BEHAVIOR_ALWAYS_BREAK, "PSO ALWAYS_BREAK");
    CHECK(vkd3d_debug_break_behavior_from_pso_flags(D3D12_PIPELINE_STATE_FLAG_DEBUG_BREAK_FORCE_NOP, &behavior) &&
            behavior == VKD3D_SHADER_DEBUG_BREAK_BEHAVIOR_FORCE_NOP, "PSO FORCE_NOP");
    CHECK(!vkd3d_debug_break_behavior_from_pso_flags(
            D3D12_PIPELINE_STATE_FLAG_DEBUG_BREAK_ALWAYS_BREAK | D3D12_PIPELINE_STATE_FLAG_DEBUG_BREAK_FORCE_NOP,
            &behavior), "PSO conflicting debug break flags must fail");

    CHECK(vkd3d_debug_break_behavior_from_state_object_flags(D3D12_STATE_OBJECT_FLAG_NONE, &behavior) &&
            behavior == VKD3D_SHADER_DEBUG_BREAK_BEHAVIOR_DEFAULT, "SO NONE -> DEFAULT");
    CHECK(vkd3d_debug_break_behavior_from_state_object_flags(D3D12_STATE_OBJECT_FLAG_DEBUG_BREAK_ALWAYS_BREAK, &behavior) &&
            behavior == VKD3D_SHADER_DEBUG_BREAK_BEHAVIOR_ALWAYS_BREAK, "SO ALWAYS_BREAK");
    CHECK(vkd3d_debug_break_behavior_from_state_object_flags(D3D12_STATE_OBJECT_FLAG_DEBUG_BREAK_FORCE_NOP, &behavior) &&
            behavior == VKD3D_SHADER_DEBUG_BREAK_BEHAVIOR_FORCE_NOP, "SO FORCE_NOP");
    CHECK(!vkd3d_debug_break_behavior_from_state_object_flags(
            D3D12_STATE_OBJECT_FLAG_DEBUG_BREAK_ALWAYS_BREAK | D3D12_STATE_OBJECT_FLAG_DEBUG_BREAK_FORCE_NOP,
            &behavior), "SO conflicting debug break flags must fail");
}

static bool spirv_contains_string_op(const struct vkd3d_shader_code *spirv, SpvOp target_op,
        unsigned int string_word_offset, const char *needle)
{
    const uint32_t *words = spirv->code;
    size_t word_count = spirv->size / sizeof(uint32_t);
    size_t offset = 5;

    if (!words || word_count < 5)
        return false;

    while (offset < word_count)
    {
        unsigned int count = (words[offset] >> 16) & 0xffff;
        SpvOp op = (SpvOp)(words[offset] & 0xffff);

        if (!count || offset + count > word_count)
            break;

        if (op == target_op && count > string_word_offset)
        {
            const char *str = (const char *)&words[offset + string_word_offset];
            size_t max_len = (count - string_word_offset) * sizeof(uint32_t);
            if (strncmp(str, needle, max_len) == 0)
                return true;
        }
        else if (op == SpvOpFunction)
        {
            break;
        }

        offset += count;
    }

    return false;
}

static void init_compile_env(struct vkd3d_shader_interface_info *iface,
        struct vkd3d_shader_resource_binding *bindings,
        struct vkd3d_shader_compile_arguments *args)
{
    memset(iface, 0, sizeof(*iface));
    memset(bindings, 0, sizeof(*bindings) * 2);
    memset(args, 0, sizeof(*args));

    /* Bindless UAV + SRV ranges so compute fixtures with u0 / t0 convert cleanly. */
    bindings[0].type = VKD3D_SHADER_DESCRIPTOR_TYPE_UAV;
    bindings[0].register_space = 0;
    bindings[0].register_index = 0;
    bindings[0].register_count = 16;
    bindings[0].shader_visibility = VKD3D_SHADER_VISIBILITY_ALL;
    bindings[0].flags = VKD3D_SHADER_BINDING_FLAG_BUFFER | VKD3D_SHADER_BINDING_FLAG_RAW_SSBO;
    bindings[0].binding.set = 0;
    bindings[0].binding.binding = 0;

    bindings[1].type = VKD3D_SHADER_DESCRIPTOR_TYPE_SRV;
    bindings[1].register_space = 0;
    bindings[1].register_index = 0;
    bindings[1].register_count = 16;
    bindings[1].shader_visibility = VKD3D_SHADER_VISIBILITY_ALL;
    bindings[1].flags = VKD3D_SHADER_BINDING_FLAG_BUFFER | VKD3D_SHADER_BINDING_FLAG_RAW_VA;
    bindings[1].binding.set = 0;
    bindings[1].binding.binding = 1;

    iface->stage = VK_SHADER_STAGE_COMPUTE_BIT;
    iface->min_ssbo_alignment = 16;
    iface->bindings = bindings;
    iface->binding_count = 2;

    args->target = VKD3D_SHADER_TARGET_SPIRV_VULKAN_1_0;
    args->min_subgroup_size = 32;
    args->max_subgroup_size = 64;
}

static void test_dxil_debug_break_and_groupshared(void)
{
    struct vkd3d_shader_resource_binding bindings[2];
    struct vkd3d_shader_interface_info iface;
    struct vkd3d_shader_compile_arguments args;
    struct vkd3d_shader_code dxbc, spirv;
    struct d3d12_device *device;
    int ret;

    /* Silence unused fixture arrays that are tested in dxil-spirv's own suite. */
    (void)cs_group_wave_index_dxil;
    (void)cs_var_groupshared_misaligned_dxil;
    (void)cs_var_groupshared_bad_type_dxil;
    (void)cs_var_groupshared_overflow_dxil;
    (void)lib_rt_hit_pos_cluster_dxil;
    (void)lib_hitobject_pos_cluster_dxil;
    (void)cs_linalg_refuse_dxil;

    /* 1. DebugBreak behavior wire-up: DEFAULT & FORCE_NOP -> no NonSemantic.DebugBreak; ALWAYS_BREAK -> emitted. */
    init_compile_env(&iface, bindings, &args);
    dxbc.code = cs_debug_break_dxil;
    dxbc.size = sizeof(cs_debug_break_dxil);

    memset(&spirv, 0, sizeof(spirv));
    args.debug_break_behavior = VKD3D_SHADER_DEBUG_BREAK_BEHAVIOR_DEFAULT;
    ret = vkd3d_shader_compile_dxbc(&dxbc, &spirv, NULL, 0, &iface, &args);
    CHECK(ret == VKD3D_OK && spirv.code && spirv.size, "DebugBreak DEFAULT compile failed (%d)", ret);
    if (ret == VKD3D_OK)
    {
        CHECK(!spirv_contains_string_op(&spirv, SpvOpExtInstImport, 2, "NonSemantic.DebugBreak"),
                "DEFAULT must not emit NonSemantic.DebugBreak");
        vkd3d_shader_free_shader_code(&spirv);
    }

    memset(&spirv, 0, sizeof(spirv));
    args.debug_break_behavior = VKD3D_SHADER_DEBUG_BREAK_BEHAVIOR_FORCE_NOP;
    ret = vkd3d_shader_compile_dxbc(&dxbc, &spirv, NULL, 0, &iface, &args);
    CHECK(ret == VKD3D_OK && spirv.code && spirv.size, "DebugBreak FORCE_NOP compile failed (%d)", ret);
    if (ret == VKD3D_OK)
    {
        CHECK(!spirv_contains_string_op(&spirv, SpvOpExtInstImport, 2, "NonSemantic.DebugBreak"),
                "FORCE_NOP must not emit NonSemantic.DebugBreak");
        vkd3d_shader_free_shader_code(&spirv);
    }

    memset(&spirv, 0, sizeof(spirv));
    args.debug_break_behavior = VKD3D_SHADER_DEBUG_BREAK_BEHAVIOR_ALWAYS_BREAK;
    ret = vkd3d_shader_compile_dxbc(&dxbc, &spirv, NULL, 0, &iface, &args);
    CHECK(ret == VKD3D_OK && spirv.code && spirv.size, "DebugBreak ALWAYS_BREAK compile failed (%d)", ret);
    if (ret == VKD3D_OK)
    {
        CHECK(spirv_contains_string_op(&spirv, SpvOpExtension, 1, "SPV_KHR_non_semantic_info"),
                "ALWAYS_BREAK must emit SPV_KHR_non_semantic_info");
        CHECK(spirv_contains_string_op(&spirv, SpvOpExtInstImport, 2, "NonSemantic.DebugBreak"),
                "ALWAYS_BREAK must emit NonSemantic.DebugBreak");
        vkd3d_shader_free_shader_code(&spirv);
    }

    /* 2. GroupSharedLimit (65536 bytes): accepted at 65536, rejected at 32768 and 65532. */
    init_compile_env(&iface, bindings, &args);
    dxbc.code = cs_var_groupshared_dxil;
    dxbc.size = sizeof(cs_var_groupshared_dxil);

    memset(&spirv, 0, sizeof(spirv));
    args.max_group_shared_memory_bytes = 65536u;
    ret = vkd3d_shader_compile_dxbc(&dxbc, &spirv, NULL, 0, &iface, &args);
    CHECK(ret == VKD3D_OK && spirv.code && spirv.size, "GroupSharedLimit=65536 compile failed (%d)", ret);
    if (ret == VKD3D_OK)
    {
        CHECK((spirv.meta.flags & VKD3D_SHADER_META_FLAG_HAS_GROUP_SHARED_LIMIT) != 0,
                "HAS_GROUP_SHARED_LIMIT meta flag must be set");
        CHECK(spirv.meta.group_shared_limit_bytes == 65536u,
                "meta.group_shared_limit_bytes = %u, expected 65536", spirv.meta.group_shared_limit_bytes);

        /* Validate cached-blob stage checks against a mock RADV device (CS=65536, AS=65536, MS=28672). */
        device = vkd3d_calloc(1, sizeof(*device));
        if (device)
        {
            init_mock_sm69_device(device, true, false, true, 65536u, 65536u, 28672u);
            init_all_sm610_caps(device);
            CHECK(d3d12_device_validate_shader_meta_for_stage(device, VK_SHADER_STAGE_COMPUTE_BIT, &spirv.meta),
                    "CS 65536 <= 65536 should validate");
            CHECK(d3d12_device_validate_shader_meta_for_stage(device, VK_SHADER_STAGE_TASK_BIT_EXT, &spirv.meta),
                    "AS 65536 <= 65536 should validate");
            CHECK(!d3d12_device_validate_shader_meta_for_stage(device, VK_SHADER_STAGE_MESH_BIT_EXT, &spirv.meta),
                    "MS 65536 > 28672 must be rejected");
            vkd3d_free(device);
        }
        vkd3d_shader_free_shader_code(&spirv);
    }

    memset(&spirv, 0, sizeof(spirv));
    args.max_group_shared_memory_bytes = 32768u;
    ret = vkd3d_shader_compile_dxbc(&dxbc, &spirv, NULL, 0, &iface, &args);
    CHECK(ret == VKD3D_ERROR_INVALID_ARGUMENT,
            "GroupSharedLimit=65536 with max=32768 must fail with INVALID_ARGUMENT, got %d", ret);
    if (spirv.code)
        vkd3d_shader_free_shader_code(&spirv);

    memset(&spirv, 0, sizeof(spirv));
    args.max_group_shared_memory_bytes = 65532u;
    ret = vkd3d_shader_compile_dxbc(&dxbc, &spirv, NULL, 0, &iface, &args);
    CHECK(ret == VKD3D_ERROR_INVALID_ARGUMENT,
            "GroupSharedLimit=65536 with max=65532 must fail with INVALID_ARGUMENT, got %d", ret);
    if (spirv.code)
        vkd3d_shader_free_shader_code(&spirv);

    /* 3. RayQuery TriangleObjectPosition: sets USES_RAY_TRACING_POSITION_FETCH and gates on device feature. */
    init_compile_env(&iface, bindings, &args);
    dxbc.code = cs_rayquery_pos_cluster_dxil;
    dxbc.size = sizeof(cs_rayquery_pos_cluster_dxil);
    memset(&spirv, 0, sizeof(spirv));
    ret = vkd3d_shader_compile_dxbc(&dxbc, &spirv, NULL, 0, &iface, &args);
    CHECK(ret == VKD3D_OK && spirv.code && spirv.size, "RayQuery position fetch compile failed (%d)", ret);
    if (ret == VKD3D_OK)
    {
        CHECK((spirv.meta.flags & VKD3D_SHADER_META_FLAG_USES_RAY_QUERY) != 0,
                "USES_RAY_QUERY meta flag must be set");
        CHECK((spirv.meta.flags & VKD3D_SHADER_META_FLAG_USES_RAY_TRACING_POSITION_FETCH) != 0,
                "USES_RAY_TRACING_POSITION_FETCH meta flag must be set");

        device = vkd3d_calloc(1, sizeof(*device));
        if (device)
        {
            init_mock_sm69_device(device, true, false, true, 65536u, 65536u, 28672u);
            init_all_sm610_caps(device);
            CHECK(d3d12_device_validate_shader_meta_for_stage(device, VK_SHADER_STAGE_COMPUTE_BIT, &spirv.meta),
                    "position fetch meta must pass when rayTracingPositionFetch=TRUE");

            device->device_info.ray_tracing_position_fetch_features.rayTracingPositionFetch = VK_FALSE;
            CHECK(!d3d12_device_validate_shader_meta_for_stage(device, VK_SHADER_STAGE_COMPUTE_BIT, &spirv.meta),
                    "position fetch meta must fail when rayTracingPositionFetch=FALSE");
            vkd3d_free(device);
        }
        vkd3d_shader_free_shader_code(&spirv);
    }
}

int main(void)
{
    test_abi_layouts();
    test_sm610_caps_derivation();
    test_blas_position_fetch_flag();
    test_debug_break_flag_helpers();
    test_dxil_debug_break_and_groupshared();

    if (failures)
    {
        fprintf(stderr, "FAIL: sm610_m2a_test (%u/%u failed)\n", failures, checks);
        return 1;
    }

    printf("PASS: sm610_m2a_test (%u checks, 0 failures)\n", checks);
    return 0;
}
