/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: LGPL-2.1-or-later
 * Offline test: root descriptor accesses that need a buffer size, with VK_EXT_descriptor_heap. No GPU.
 *
 * On the descriptor heap path a root SRV or UAV is a raw virtual address in the push data, and a local one is an
 * address in the shader record. A resource that a pipeline maps from an address (PUSH_ADDRESS,
 * SHADER_RECORD_ADDRESS or INDIRECT_ADDRESS) has no size: OpArrayLength must not be used on it
 * (VUID-VkPipelineShaderStageCreateInfo-pNext-11378, Vulkan-Docs
 * chapters/commonvalidity/shader_descriptor_heap_common.adoc). The Mesa heap lowering has no case for it, and RADV
 * then reads a set layout that does not exist. A D3D12 root descriptor has no size either (DirectX-Specs
 * d3d/ResourceBinding.md, "Using Descriptors Directly in the Root Arguments").
 *
 * The test creates root signatures through the engine entry on devices with the RADV GFX10 limits, translates
 * DXC and FXC shaders that need the size of root descriptors (GetDimensions, and the bounds of a 16-bit structured
 * access), and a ray generation shader with an acceleration structure in a local root descriptor, with the shader
 * interface that the pipeline gets, and checks the SPIR-V:
 * - against the mappings of the root signatures: every descriptor variable has a mapping, and no OpArrayLength
 *   reads a variable that is mapped from an address;
 * - against the translation on the legacy descriptor set path of the same device: the same number of
 *   OpArrayLength instructions, and root descriptors read through PhysicalStorageBuffer pointers in both.
 */
#define VKD3D_DBG_CHANNEL VKD3D_DBG_CHANNEL_API

#include "root_signature_test_device.h"
#include "root_descriptor_size_query_shaders.h"

#define SPV_OP_TYPE_POINTER 32
#define SPV_OP_VARIABLE 59
#define SPV_OP_ACCESS_CHAIN 65
#define SPV_OP_IN_BOUNDS_ACCESS_CHAIN 66
#define SPV_OP_PTR_ACCESS_CHAIN 67
#define SPV_OP_ARRAY_LENGTH 68
#define SPV_OP_DECORATE 71
#define SPV_OP_COPY_OBJECT 83
#define SPV_OP_CONVERT_U_TO_ACCELERATION_STRUCTURE 4447
#define SPV_DECORATION_BINDING 33
#define SPV_DECORATION_DESCRIPTOR_SET 34
#define SPV_STORAGE_CLASS_PUSH_CONSTANT 9
#define SPV_STORAGE_CLASS_SHADER_RECORD_BUFFER 5343
#define SPV_STORAGE_CLASS_PHYSICAL_STORAGE_BUFFER 5349

#define STORAGE_BUFFER_RESOURCE_TYPES (VK_SPIRV_RESOURCE_TYPE_READ_ONLY_STORAGE_BUFFER_BIT_EXT | \
        VK_SPIRV_RESOURCE_TYPE_READ_WRITE_STORAGE_BUFFER_BIT_EXT)

struct spirv_check_result
{
    unsigned int array_length_count;
    unsigned int address_array_length_count;
    unsigned int unmapped_variable_count;
    unsigned int physical_pointer_type_count;
    unsigned int push_constant_variable_count;
    unsigned int shader_record_variable_count;
    unsigned int address_to_acceleration_structure_count;
};

struct shader_fixture
{
    const char *name;
    const uint8_t *code;
    size_t size;
    /* The export of a DXIL library, or NULL for a compute shader. */
    const char *export;
};

static bool mapping_source_is_address(VkDescriptorMappingSourceEXT source)
{
    return source == VK_DESCRIPTOR_MAPPING_SOURCE_PUSH_ADDRESS_EXT ||
            source == VK_DESCRIPTOR_MAPPING_SOURCE_INDIRECT_ADDRESS_EXT ||
            source == VK_DESCRIPTOR_MAPPING_SOURCE_SHADER_RECORD_ADDRESS_EXT;
}

static const VkDescriptorSetAndBindingMappingEXT *find_mapping(const VkDescriptorSetAndBindingMappingEXT *mappings,
        size_t mapping_count, uint32_t set, uint32_t binding, VkSpirvResourceTypeFlagsEXT resource_types)
{
    size_t i;

    for (i = 0; i < mapping_count; ++i)
    {
        if (mappings[i].descriptorSet == set && binding >= mappings[i].firstBinding &&
                binding - mappings[i].firstBinding < mappings[i].bindingCount &&
                (mappings[i].resourceMask & resource_types))
            return &mappings[i];
    }
    return NULL;
}

/* Resolves each OpArrayLength operand to its variable and the variable to its set and binding. With mappings
 * (the descriptor heap path), looks the pair up in the mappings that the pipeline passes to Vulkan, and checks
 * that every variable with a descriptor set has a mapping. */
static void check_spirv(const char *name, const uint32_t *words, size_t word_count,
        const VkDescriptorSetAndBindingMappingEXT *mappings, size_t mapping_count,
        struct spirv_check_result *result)
{
    bool *has_set, *has_binding, *is_variable;
    uint32_t *base, *set, *binding;
    uint32_t bound, id, root;
    size_t i;

    memset(result, 0, sizeof(*result));
    if (word_count < 5 || words[0] != 0x07230203u)
    {
        CHECK(false, "%s: no SPIR-V", name);
        return;
    }

    bound = words[3];
    base = calloc(bound, sizeof(*base));
    set = calloc(bound, sizeof(*set));
    binding = calloc(bound, sizeof(*binding));
    has_set = calloc(bound, sizeof(*has_set));
    has_binding = calloc(bound, sizeof(*has_binding));
    is_variable = calloc(bound, sizeof(*is_variable));
    if (!base || !set || !binding || !has_set || !has_binding || !is_variable)
    {
        CHECK(false, "%s: out of memory", name);
        goto done;
    }

    /* First pass: decorations, variables and the base of each pointer. */
    for (i = 5; i < word_count;)
    {
        uint32_t op = words[i] & 0xffffu, count = words[i] >> 16;

        if (!count || i + count > word_count)
        {
            CHECK(false, "%s: malformed instruction at word %zu", name, i);
            goto done;
        }

        if (op == SPV_OP_DECORATE && count >= 4 && words[i + 1] < bound)
        {
            if (words[i + 2] == SPV_DECORATION_DESCRIPTOR_SET)
            {
                set[words[i + 1]] = words[i + 3];
                has_set[words[i + 1]] = true;
            }
            else if (words[i + 2] == SPV_DECORATION_BINDING)
            {
                binding[words[i + 1]] = words[i + 3];
                has_binding[words[i + 1]] = true;
            }
        }
        else if (op == SPV_OP_VARIABLE && count >= 4 && words[i + 2] < bound)
        {
            is_variable[words[i + 2]] = true;
            if (words[i + 3] == SPV_STORAGE_CLASS_PUSH_CONSTANT)
                ++result->push_constant_variable_count;
            else if (words[i + 3] == SPV_STORAGE_CLASS_SHADER_RECORD_BUFFER)
                ++result->shader_record_variable_count;
        }
        else if ((op == SPV_OP_ACCESS_CHAIN || op == SPV_OP_IN_BOUNDS_ACCESS_CHAIN ||
                op == SPV_OP_PTR_ACCESS_CHAIN || op == SPV_OP_COPY_OBJECT) && count >= 4 && words[i + 2] < bound)
        {
            base[words[i + 2]] = words[i + 3];
        }
        else if (op == SPV_OP_TYPE_POINTER && count == 4 && words[i + 2] == SPV_STORAGE_CLASS_PHYSICAL_STORAGE_BUFFER)
        {
            ++result->physical_pointer_type_count;
        }
        else if (op == SPV_OP_CONVERT_U_TO_ACCELERATION_STRUCTURE)
        {
            ++result->address_to_acceleration_structure_count;
        }
        i += count;
    }

    /* Every variable with a descriptor set needs a mapping; without one the driver lowers it as a set
     * binding of a pipeline that has no set layouts. */
    for (id = 1; mappings && id < bound; ++id)
    {
        if (!is_variable[id] || !has_set[id])
            continue;
        if (!find_mapping(mappings, mapping_count, set[id], binding[id], VK_SPIRV_RESOURCE_TYPE_ALL_EXT))
        {
            fprintf(stderr, "%s: variable %%%u (set %u, binding %u) has no mapping\n", name, id, set[id], binding[id]);
            ++result->unmapped_variable_count;
        }
    }

    for (i = 5; i < word_count; i += words[i] >> 16)
    {
        const VkDescriptorSetAndBindingMappingEXT *mapping;

        if ((words[i] & 0xffffu) != SPV_OP_ARRAY_LENGTH || (words[i] >> 16) < 5)
            continue;

        ++result->array_length_count;
        root = words[i + 3];
        while (root < bound && base[root])
            root = base[root];
        if (root >= bound || !is_variable[root] || !has_set[root] || !has_binding[root])
        {
            CHECK(false, "%s: OpArrayLength %%%u does not resolve to a descriptor variable", name, words[i + 2]);
            continue;
        }

        if (!mappings)
            continue;
        mapping = find_mapping(mappings, mapping_count, set[root], binding[root], STORAGE_BUFFER_RESOURCE_TYPES);
        printf("%s: OpArrayLength on set %u binding %u, mapping source %d\n", name, set[root], binding[root],
                mapping ? (int)mapping->source : -1);
        if (mapping && mapping_source_is_address(mapping->source))
            ++result->address_array_length_count;
    }

done:
    free(base);
    free(set);
    free(binding);
    free(has_set);
    free(has_binding);
    free(is_variable);
}

/* The fields of the shader interface that a pipeline takes from its root signature and the device:
 * d3d12_pipeline_state_init_shader_interface() (state.c) for compute, and the ray tracing pipeline compiler
 * (raytracing_pipeline.c), which also adds the flags of the local root signature. */
static void init_shader_interface(struct d3d12_device *device, const struct d3d12_root_signature *global,
        const struct d3d12_root_signature *local, struct vkd3d_shader_interface_info *shader_interface,
        struct vkd3d_shader_interface_local_info *local_interface)
{
    memset(shader_interface, 0, sizeof(*shader_interface));
    memset(local_interface, 0, sizeof(*local_interface));

    shader_interface->flags = d3d12_root_signature_get_shader_interface_flags(global,
            local ? VKD3D_PIPELINE_TYPE_RAY_TRACING : VKD3D_PIPELINE_TYPE_COMPUTE);
    shader_interface->min_ssbo_alignment = d3d12_device_get_ssbo_alignment(device);
    shader_interface->ssbo_robustness_size_alignment =
            device->device_info.robustness2_properties.robustStorageBufferAccessSizeAlignment;
    shader_interface->ssbo_exact_size_metadata_offset =
            (device->bindless_state.flags & VKD3D_BINDLESS_MUTABLE_EMBEDDED_PACKED_METADATA) ?
            device->bindless_state.packed_metadata_offset +
            offsetof(struct vkd3d_descriptor_metadata_view, info.buffer.range) : 0;
    vkd3d_bindless_state_find_binding(&device->bindless_state,
            VKD3D_BINDLESS_SET_EXTRA_RAW_VA_AUX_BUFFER, &shader_interface->exact_size_metadata_binding);
    shader_interface->descriptor_tables.offset = global->descriptor_table_offset;
    shader_interface->descriptor_tables.count = global->descriptor_table_count;
    shader_interface->bindings = global->bindings;
    shader_interface->binding_count = global->binding_count;
    shader_interface->push_constant_buffers = global->root_constants;
    shader_interface->push_constant_buffer_count = global->root_constant_count;
    shader_interface->root_parameter_mappings = global->root_parameter_mappings;
    shader_interface->root_parameter_mapping_count = global->root_parameter_mappings_count;
    shader_interface->root_signature_blob = global->root_signature_blob;
    shader_interface->root_signature_blob_size = global->root_signature_blob_size;
    shader_interface->push_constant_ubo_binding = &global->push_constant_ubo_binding;
    shader_interface->offset_buffer_binding = &global->offset_buffer_binding;
    shader_interface->stage = local ? VK_SHADER_STAGE_ALL : VK_SHADER_STAGE_COMPUTE_BIT;
    shader_interface->descriptor_size_cbv_srv_uav = d3d12_device_get_descriptor_handle_increment_size(
            device, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    shader_interface->descriptor_size_sampler = d3d12_device_get_descriptor_handle_increment_size(
            device, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);
    shader_interface->raw_uav_counter_offset = device->bindless_state.heap.uav_counter_embedded_offset;

    if (local)
    {
        local_interface->local_root_parameters = local->parameters;
        local_interface->local_root_parameter_count = local->parameter_count;
        local_interface->shader_record_constant_buffers = local->root_constants;
        local_interface->shader_record_buffer_count = local->root_constant_count;
        local_interface->bindings = local->bindings;
        local_interface->binding_count = local->binding_count;
        shader_interface->flags |= d3d12_root_signature_get_shader_interface_flags(local,
                VKD3D_PIPELINE_TYPE_RAY_TRACING);
    }
}

/* Translates the shader with the interface of the root signatures and checks the SPIR-V. On the descriptor heap
 * path the mappings are those of the pipeline: the global ones, then the local ones. */
static bool translate(struct d3d12_device *device, const struct d3d12_root_signature *global,
        const struct d3d12_root_signature *local, const struct shader_fixture *fixture, const char *name,
        struct spirv_check_result *result)
{
    static const enum vkd3d_shader_target_extension extensions[] =
    {
        VKD3D_SHADER_TARGET_EXTENSION_SCALAR_BLOCK_LAYOUT,
    };
    struct vkd3d_shader_interface_local_info local_interface;
    VkDescriptorSetAndBindingMappingEXT *mappings = NULL;
    struct vkd3d_shader_interface_info shader_interface;
    struct vkd3d_shader_compile_arguments arguments;
    struct vkd3d_shader_code dxbc, spirv;
    size_t mapping_count = 0;
    int ret;

    memset(result, 0, sizeof(*result));
    init_shader_interface(device, global, local, &shader_interface, &local_interface);

    memset(&arguments, 0, sizeof(arguments));
    arguments.target = VKD3D_SHADER_TARGET_SPIRV_VULKAN_1_0;
    arguments.target_extension_count = ARRAY_SIZE(extensions);
    arguments.target_extensions = extensions;
    arguments.min_subgroup_size = 32;
    arguments.max_subgroup_size = 64;
    arguments.quirks = &device->workarounds.quirks;
    /* No NVAPI extension UAV: u0 of space 0 is an ordinary register. */
    arguments.nv_shader_extn_uav_slot = UINT32_MAX;

    dxbc.code = fixture->code;
    dxbc.size = fixture->size;
    memset(&spirv, 0, sizeof(spirv));
    if (fixture->export)
        ret = vkd3d_shader_compile_dxil_export(&dxbc, fixture->export, fixture->export, &spirv, NULL,
                &shader_interface, &local_interface, &arguments);
    else
        ret = vkd3d_shader_compile_dxbc(&dxbc, &spirv, NULL, 0, &shader_interface, &arguments);
    CHECK(ret == VKD3D_OK, "%s: translation failed, vkd3d result %d", name, ret);
    if (ret != VKD3D_OK)
        return false;

    if (d3d12_device_use_descriptor_heap(device))
    {
        mapping_count = global->heap.mappings_count + (local ? local->heap.mappings_count : 0);
        if (!(mappings = calloc(mapping_count, sizeof(*mappings))))
        {
            CHECK(false, "%s: out of memory", name);
            vkd3d_shader_free_shader_code(&spirv);
            return false;
        }
        memcpy(mappings, global->heap.mappings, global->heap.mappings_count * sizeof(*mappings));
        if (local)
            memcpy(mappings + global->heap.mappings_count, local->heap.mappings,
                    local->heap.mappings_count * sizeof(*mappings));
    }

    check_spirv(name, spirv.code, spirv.size / sizeof(uint32_t), mappings, mapping_count, result);
    printf("%s: %zu bytes, OpArrayLength %u (on an address mapping %u), unmapped variables %u, "
            "PhysicalStorageBuffer pointer types %u, PushConstant variables %u, ShaderRecordBuffer variables %u, "
            "OpConvertUToAccelerationStructureKHR %u\n",
            name, spirv.size, result->array_length_count, result->address_array_length_count,
            result->unmapped_variable_count, result->physical_pointer_type_count,
            result->push_constant_variable_count, result->shader_record_variable_count,
            result->address_to_acceleration_structure_count);

    free(mappings);
    vkd3d_shader_free_shader_code(&spirv);
    return true;
}

/* The check itself must see a violation: a storage buffer variable in set 3, binding 1, mapped from a push
 * address, with an OpArrayLength through an access chain. */
static void test_checker_positive_control(void)
{
    static const uint32_t words[] =
    {
        0x07230203u, 0x00010000u, 0, 20, 0,
        (4u << 16) | SPV_OP_DECORATE, 10, SPV_DECORATION_DESCRIPTOR_SET, 3,
        (4u << 16) | SPV_OP_DECORATE, 10, SPV_DECORATION_BINDING, 1,
        (4u << 16) | SPV_OP_VARIABLE, 5, 10, 12,
        (5u << 16) | SPV_OP_ACCESS_CHAIN, 6, 11, 10, 7,
        (5u << 16) | SPV_OP_ARRAY_LENGTH, 8, 12, 11, 0,
    };
    VkDescriptorSetAndBindingMappingEXT mapping;
    struct spirv_check_result result;

    memset(&mapping, 0, sizeof(mapping));
    mapping.descriptorSet = 3;
    mapping.firstBinding = 1;
    mapping.bindingCount = 1;
    mapping.resourceMask = VK_SPIRV_RESOURCE_TYPE_ALL_EXT;
    mapping.source = VK_DESCRIPTOR_MAPPING_SOURCE_PUSH_ADDRESS_EXT;

    check_spirv("checker control", words, ARRAY_SIZE(words), &mapping, 1, &result);
    CHECK(result.array_length_count == 1 && result.address_array_length_count == 1 && !result.unmapped_variable_count,
            "checker control: OpArrayLength %u, on an address %u, unmapped %u", result.array_length_count,
            result.address_array_length_count, result.unmapped_variable_count);

    mapping.source = VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_PUSH_INDEX_EXT;
    check_spirv("checker control, heap index", words, ARRAY_SIZE(words), &mapping, 1, &result);
    CHECK(result.array_length_count == 1 && !result.address_array_length_count,
            "checker control, heap index: OpArrayLength %u, on an address %u", result.array_length_count,
            result.address_array_length_count);

    mapping.descriptorSet = 4;
    check_spirv("checker control, no mapping", words, ARRAY_SIZE(words), &mapping, 1, &result);
    CHECK(result.unmapped_variable_count == 1, "checker control, no mapping: unmapped %u",
            result.unmapped_variable_count);
}

static void init_root_descriptor(D3D12_ROOT_PARAMETER1 *parameter, D3D12_ROOT_PARAMETER_TYPE type,
        unsigned int reg, unsigned int space)
{
    memset(parameter, 0, sizeof(*parameter));
    parameter->ParameterType = type;
    parameter->Descriptor.ShaderRegister = reg;
    parameter->Descriptor.RegisterSpace = space;
    parameter->ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
}

/* The root signatures of the fixtures. Compute: u0 in space 1, t0 and u1 as root descriptors. Ray generation: u0
 * in space 1 in the global root signature, t0, u1 and t2 (the acceleration structure) in space 2 in the local
 * one. */
static bool create_root_signatures(struct d3d12_device *device, bool ray_tracing,
        struct d3d12_root_signature **global, struct d3d12_root_signature **local)
{
    D3D12_ROOT_PARAMETER1 global_parameters[3], local_parameters[3];
    D3D12_ROOT_SIGNATURE_DESC1 desc;
    HRESULT hr;

    *global = *local = NULL;
    init_root_descriptor(&global_parameters[0], D3D12_ROOT_PARAMETER_TYPE_UAV, 0, 1);
    init_root_descriptor(&global_parameters[1], D3D12_ROOT_PARAMETER_TYPE_SRV, 0, 0);
    init_root_descriptor(&global_parameters[2], D3D12_ROOT_PARAMETER_TYPE_UAV, 1, 0);

    memset(&desc, 0, sizeof(desc));
    desc.NumParameters = ray_tracing ? 1 : ARRAY_SIZE(global_parameters);
    desc.pParameters = global_parameters;
    hr = rs_test_create_root_signature(device, &desc, global);
    CHECK(hr == S_OK, "global root signature: hr %#x", (unsigned int)hr);
    if (FAILED(hr) || !ray_tracing)
        return SUCCEEDED(hr);

    init_root_descriptor(&local_parameters[0], D3D12_ROOT_PARAMETER_TYPE_SRV, 0, 2);
    init_root_descriptor(&local_parameters[1], D3D12_ROOT_PARAMETER_TYPE_UAV, 1, 2);
    init_root_descriptor(&local_parameters[2], D3D12_ROOT_PARAMETER_TYPE_SRV, 2, 2);
    desc.NumParameters = ARRAY_SIZE(local_parameters);
    desc.pParameters = local_parameters;
    desc.Flags = D3D12_ROOT_SIGNATURE_FLAG_LOCAL_ROOT_SIGNATURE;
    hr = rs_test_create_root_signature(device, &desc, local);
    CHECK(hr == S_OK, "local root signature: hr %#x", (unsigned int)hr);
    if (FAILED(hr))
    {
        rs_test_release_root_signature(*global);
        *global = NULL;
    }
    return SUCCEEDED(hr);
}

static const struct shader_fixture fixtures[] =
{
    {"DXC cs_6_0", root_size_query_dxc_plain, sizeof(root_size_query_dxc_plain), NULL},
    {"DXC cs_6_0 unbounded arrays", root_size_query_dxc_array, sizeof(root_size_query_dxc_array), NULL},
    {"DXC cs_6_2 16-bit structured", root_size_query_dxc_half, sizeof(root_size_query_dxc_half), NULL},
    {"FXC cs_5_1", root_size_query_fxc_plain, sizeof(root_size_query_fxc_plain), NULL},
    {"FXC cs_5_1 unbounded arrays", root_size_query_fxc_array, sizeof(root_size_query_fxc_array), NULL},
    {"DXC lib_6_3 local root descriptors", root_size_query_dxc_raygen, sizeof(root_size_query_dxc_raygen),
            "main_rgen"},
    {"DXC lib_6_3 local acceleration structure", root_size_query_dxc_raygen_as,
            sizeof(root_size_query_dxc_raygen_as), "main_rgen_as"},
};

/* Translates every fixture on one binding model. On the descriptor heap path, d3d12core turns heap robustness on
 * for every shader and the DDI engine turns it off (no_default_heap_robustness): both are translated. */
static void translate_fixtures(enum rs_test_binding_model model, unsigned int robust,
        struct spirv_check_result *results, bool *translated)
{
    struct d3d12_root_signature *global, *local;
    struct d3d12_device *device;
    char name[128];
    unsigned int i;

    for (i = 0; i < ARRAY_SIZE(fixtures); ++i)
        translated[i] = false;

    if (!(device = rs_test_create_device(model)))
        return;

    if (robust)
        device->workarounds.quirks.global_quirks |= VKD3D_SHADER_QUIRK_DESCRIPTOR_HEAP_ROBUSTNESS;
    else
        device->workarounds.quirks.global_quirks &= ~VKD3D_SHADER_QUIRK_DESCRIPTOR_HEAP_ROBUSTNESS;

    for (i = 0; i < ARRAY_SIZE(fixtures); ++i)
    {
        if (!create_root_signatures(device, !!fixtures[i].export, &global, &local))
            continue;
        snprintf(name, sizeof(name), "%s, %s", fixtures[i].name, model == RS_TEST_LEGACY ? "legacy" :
                robust ? "descriptor heap, heap robustness" : "descriptor heap");
        translated[i] = translate(device, global, local, &fixtures[i], name, &results[i]);
        rs_test_release_root_signature(local);
        rs_test_release_root_signature(global);
    }

    rs_test_destroy_device(device);
}

static void test_root_descriptor_size_query(void)
{
    struct spirv_check_result legacy[ARRAY_SIZE(fixtures)], heap[ARRAY_SIZE(fixtures)];
    bool legacy_ok[ARRAY_SIZE(fixtures)], heap_ok[ARRAY_SIZE(fixtures)];
    unsigned int i, robust;

    translate_fixtures(RS_TEST_LEGACY, 0, legacy, legacy_ok);

    for (robust = 0; robust < 2; ++robust)
    {
        translate_fixtures(RS_TEST_DESCRIPTOR_HEAP, robust, heap, heap_ok);

        for (i = 0; i < ARRAY_SIZE(fixtures); ++i)
        {
            const char *name = fixtures[i].name;

            if (!heap_ok[i])
                continue;

            CHECK(!heap[i].address_array_length_count, "%s, heap robustness %u: %u OpArrayLength on a root "
                    "descriptor mapped from an address", name, robust, heap[i].address_array_length_count);
            CHECK(!heap[i].unmapped_variable_count, "%s, heap robustness %u: %u descriptor variables without a "
                    "mapping", name, robust, heap[i].unmapped_variable_count);
            if (fixtures[i].export)
                CHECK(heap[i].shader_record_variable_count, "%s, heap robustness %u: the local root descriptors "
                        "are not read from the shader record", name, robust);

            if (!legacy_ok[i])
                continue;
            /* The legacy path reads root descriptors through BDA pointers and has no size query on them. An
             * acceleration structure in a root descriptor is an address that the shader converts. */
            if (legacy[i].address_to_acceleration_structure_count)
                CHECK(!legacy[i].array_length_count, "%s, legacy: OpArrayLength %u", name,
                        legacy[i].array_length_count);
            else
                CHECK(!legacy[i].array_length_count && legacy[i].physical_pointer_type_count,
                        "%s, legacy: OpArrayLength %u, PhysicalStorageBuffer pointer types %u", name,
                        legacy[i].array_length_count, legacy[i].physical_pointer_type_count);
            CHECK(heap[i].address_to_acceleration_structure_count ==
                    legacy[i].address_to_acceleration_structure_count,
                    "%s, heap robustness %u: OpConvertUToAccelerationStructureKHR %u, legacy %u", name, robust,
                    heap[i].address_to_acceleration_structure_count,
                    legacy[i].address_to_acceleration_structure_count);
            CHECK(heap[i].array_length_count == legacy[i].array_length_count,
                    "%s, heap robustness %u: OpArrayLength %u, legacy %u", name, robust,
                    heap[i].array_length_count, legacy[i].array_length_count);
            CHECK(!!heap[i].physical_pointer_type_count == !!legacy[i].physical_pointer_type_count,
                    "%s, heap robustness %u: PhysicalStorageBuffer pointer types %u, legacy %u", name, robust,
                    heap[i].physical_pointer_type_count, legacy[i].physical_pointer_type_count);
        }
    }
}

/* The compute shaders with t0 and u1 in a descriptor table: a table resource comes from the heap and has a size,
 * so this shape keeps its size queries; every variable must still have a mapping. */
static void test_table_size_query(void)
{
    struct d3d12_root_signature *root_signature;
    D3D12_ROOT_PARAMETER1 parameters[2];
    struct spirv_check_result result;
    D3D12_DESCRIPTOR_RANGE1 ranges[2];
    D3D12_ROOT_SIGNATURE_DESC1 desc;
    struct d3d12_device *device;
    HRESULT hr;

    if (!(device = rs_test_create_device(RS_TEST_DESCRIPTOR_HEAP)))
        return;

    memset(ranges, 0, sizeof(ranges));
    ranges[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
    ranges[0].NumDescriptors = 1;
    ranges[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
    ranges[1].NumDescriptors = 1;
    ranges[1].BaseShaderRegister = 1;
    ranges[1].OffsetInDescriptorsFromTableStart = D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND;

    init_root_descriptor(&parameters[0], D3D12_ROOT_PARAMETER_TYPE_UAV, 0, 1);
    memset(&parameters[1], 0, sizeof(parameters[1]));
    parameters[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    parameters[1].DescriptorTable.NumDescriptorRanges = ARRAY_SIZE(ranges);
    parameters[1].DescriptorTable.pDescriptorRanges = ranges;

    memset(&desc, 0, sizeof(desc));
    desc.NumParameters = ARRAY_SIZE(parameters);
    desc.pParameters = parameters;

    hr = rs_test_create_root_signature(device, &desc, &root_signature);
    CHECK(hr == S_OK, "table root signature: hr %#x", (unsigned int)hr);
    if (SUCCEEDED(hr))
    {
        if (translate(device, root_signature, NULL, &fixtures[0], "DXC cs_6_0, table", &result))
            CHECK(result.array_length_count == 2 && !result.address_array_length_count &&
                    !result.unmapped_variable_count, "DXC cs_6_0, table: OpArrayLength %u, on an address %u, "
                    "unmapped %u", result.array_length_count, result.address_array_length_count,
                    result.unmapped_variable_count);
        rs_test_release_root_signature(root_signature);
    }

    rs_test_destroy_device(device);
}

int main(void)
{
    test_checker_positive_control();
    test_root_descriptor_size_query();
    test_table_size_query();

    if (failures)
    {
        fprintf(stderr, "root_descriptor_size_query_test: %u failure(s).\n", failures);
        return 1;
    }
    printf("root_descriptor_size_query_test: PASS\n");
    return 0;
}
