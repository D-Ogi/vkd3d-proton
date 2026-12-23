/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: LGPL-2.1-or-later
 * Offline test: the root signature cost limit of the API and of the DDI. No GPU.
 *
 * An application root signature costs at most D3D12_MAX_ROOT_COST (64 DWORDs). The runtime can pass a driver a
 * root signature of up to D3D12DDI_MAX_ROOT_COST (128 DWORDs, d3d12umddi.h of the WDK): debug instrumentation,
 * for example the GPU-based validation of the debug layer, adds root arguments of its own to the application's
 * root signature (DirectX-Specs d3d/ResourceBinding.md, "Additional Root Argument Capacity For System
 * Instrumentation"). In the DDI engine each root signature comes from the runtime, so the engine takes the DDI
 * limit; as the D3D12 API (d3d12core) it keeps the API limit.
 *
 * The devices report the RADV GFX10 values. The legacy descriptor set path moves root arguments that do not fit
 * maxPushConstantsSize to a uniform buffer. With VK_EXT_descriptor_heap the root arguments are push data, one
 * DWORD for each unit of cost, and a root signature must fit maxPushDataSize: 256 bytes on RADV, the cost of a
 * 64-DWORD root signature. A second heap device reports 512 bytes, the size of the DDI limit, and a third one
 * 384 bytes, so that the push data limit and the cost limit are tested apart. Each mapping of an accepted root
 * signature must stay inside maxPushDataSize. The test prints the accepted and the refused costs of each device.
 *
 * Each accepted root signature must keep the kind of each root parameter in the parameter masks, also above
 * parameter index 63, and the command list must read the root arguments of each parameter into the root argument
 * block (d3d12_command_list_fetch_root_parameter_data).
 */
#define VKD3D_DBG_CHANNEL VKD3D_DBG_CHANNEL_API

#include "root_signature_test_device.h"

/* The values of amdgpu_wddm_vkd3d.dll (ddi_engine.c); any non-empty value marks the DDI embedder. */
#define DDI_EMBEDDER_DEFAULTS "workgraphs,fail_unsupported_state_template,no_default_heap_robustness"

/* d3d12umddi.h: D3D12DDI_MAX_ROOT_COST. */
#define TEST_DDI_MAX_ROOT_COST 128u

/* A register space that no application uses, for the root arguments that the test adds as the debug layer does. */
#define TEST_VALIDATION_REGISTER_SPACE 0xfffffff0u

#define TEST_MAX_PARAMETERS (TEST_DDI_MAX_ROOT_COST + 1)

enum root_shape
{
    /* One SRV descriptor table per DWORD: the most root parameters for a cost. */
    ROOT_SHAPE_TABLES,
    /* One root constant parameter: the cost is all root constants. */
    ROOT_SHAPE_CONSTANTS,
    /* Root SRVs, two DWORDs each (an odd cost adds one table). */
    ROOT_SHAPE_DESCRIPTORS,
    /* Parameter i is a table, one root constant or a root SRV by i % 3, so parameters i and i + 64 are of
     * different kinds. */
    ROOT_SHAPE_MIXED,
    /* One CBV descriptor table per DWORD: tables that the engine can hoist to root descriptors. */
    ROOT_SHAPE_CBV_TABLES,
    /* The 60-DWORD root signature of the failing test, then root UAVs in a validation space. */
    ROOT_SHAPE_GBV,
};

static const char *root_shape_name(enum root_shape shape)
{
    switch (shape)
    {
        case ROOT_SHAPE_TABLES: return "tables";
        case ROOT_SHAPE_CONSTANTS: return "constants";
        case ROOT_SHAPE_DESCRIPTORS: return "root descriptors";
        case ROOT_SHAPE_MIXED: return "mixed parameters";
        case ROOT_SHAPE_CBV_TABLES: return "CBV tables";
        case ROOT_SHAPE_GBV: return "application root signature with validation arguments";
    }
    return "?";
}

struct root_desc_builder
{
    D3D12_ROOT_PARAMETER1 parameters[TEST_MAX_PARAMETERS];
    D3D12_DESCRIPTOR_RANGE1 ranges[TEST_MAX_PARAMETERS];
    D3D12_STATIC_SAMPLER_DESC samplers[5];
    D3D12_ROOT_SIGNATURE_DESC1 desc;
    unsigned int cost;
};

static void add_table(struct root_desc_builder *b, D3D12_DESCRIPTOR_RANGE_TYPE type,
        D3D12_SHADER_VISIBILITY visibility, unsigned int space)
{
    unsigned int i = b->desc.NumParameters++;

    b->ranges[i].RangeType = type;
    b->ranges[i].NumDescriptors = 1;
    b->ranges[i].BaseShaderRegister = i;
    b->ranges[i].RegisterSpace = space;
    b->parameters[i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    b->parameters[i].DescriptorTable.NumDescriptorRanges = 1;
    b->parameters[i].DescriptorTable.pDescriptorRanges = &b->ranges[i];
    b->parameters[i].ShaderVisibility = visibility;
    b->cost += 1;
}

static void add_root_descriptor(struct root_desc_builder *b, D3D12_ROOT_PARAMETER_TYPE type,
        unsigned int reg, unsigned int space, D3D12_SHADER_VISIBILITY visibility)
{
    unsigned int i = b->desc.NumParameters++;

    b->parameters[i].ParameterType = type;
    b->parameters[i].Descriptor.ShaderRegister = reg;
    b->parameters[i].Descriptor.RegisterSpace = space;
    b->parameters[i].ShaderVisibility = visibility;
    b->cost += 2;
}

static void add_constants(struct root_desc_builder *b, unsigned int count, unsigned int reg)
{
    unsigned int i = b->desc.NumParameters++;

    b->parameters[i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    b->parameters[i].Constants.ShaderRegister = reg;
    b->parameters[i].Constants.Num32BitValues = count;
    b->parameters[i].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    b->cost += count;
}

/* The root signature of the failing GBV test case before the debug layer adds to it: version 1.0, 37
 * parameters, 5 static samplers, cost 60. A root CBV and 8 root constants for all stages, and for each of
 * VS, HS, DS, GS and PS a root UAV, a root SRV, a root CBV and 4 tables. */
static void build_application_root_signature(struct root_desc_builder *b)
{
    static const D3D12_SHADER_VISIBILITY stages[] =
    {
        D3D12_SHADER_VISIBILITY_VERTEX,
        D3D12_SHADER_VISIBILITY_HULL,
        D3D12_SHADER_VISIBILITY_DOMAIN,
        D3D12_SHADER_VISIBILITY_GEOMETRY,
        D3D12_SHADER_VISIBILITY_PIXEL,
    };
    unsigned int i, j;

    add_root_descriptor(b, D3D12_ROOT_PARAMETER_TYPE_CBV, 0, 0, D3D12_SHADER_VISIBILITY_ALL);
    add_constants(b, 8, 1);
    for (i = 0; i < ARRAY_SIZE(stages); ++i)
    {
        add_root_descriptor(b, D3D12_ROOT_PARAMETER_TYPE_UAV, 0, 0, stages[i]);
        add_root_descriptor(b, D3D12_ROOT_PARAMETER_TYPE_SRV, 0, 0, stages[i]);
        add_root_descriptor(b, D3D12_ROOT_PARAMETER_TYPE_CBV, 0, 1, stages[i]);
        for (j = 0; j < 4; ++j)
            add_table(b, D3D12_DESCRIPTOR_RANGE_TYPE_SRV, stages[i], 2);
    }

    for (i = 0; i < ARRAY_SIZE(b->samplers); ++i)
    {
        b->samplers[i].Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
        b->samplers[i].AddressU = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
        b->samplers[i].AddressV = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
        b->samplers[i].AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
        b->samplers[i].MaxLOD = D3D12_FLOAT32_MAX;
        b->samplers[i].ShaderRegister = i;
        b->samplers[i].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    }
    b->desc.NumStaticSamplers = ARRAY_SIZE(b->samplers);
    b->desc.pStaticSamplers = b->samplers;
}

static void build_root_signature(struct root_desc_builder *b, enum root_shape shape, unsigned int cost)
{
    unsigned int i;

    memset(b, 0, sizeof(*b));
    b->desc.pParameters = b->parameters;

    switch (shape)
    {
        case ROOT_SHAPE_TABLES:
            while (b->cost < cost)
                add_table(b, D3D12_DESCRIPTOR_RANGE_TYPE_SRV, D3D12_SHADER_VISIBILITY_ALL, 0);
            break;

        case ROOT_SHAPE_CONSTANTS:
            add_constants(b, cost, 0);
            break;

        case ROOT_SHAPE_DESCRIPTORS:
            for (i = 0; b->cost + 2 <= cost; ++i)
                add_root_descriptor(b, D3D12_ROOT_PARAMETER_TYPE_SRV, i, 0, D3D12_SHADER_VISIBILITY_ALL);
            if (b->cost < cost)
                add_table(b, D3D12_DESCRIPTOR_RANGE_TYPE_SRV, D3D12_SHADER_VISIBILITY_ALL, 1);
            break;

        case ROOT_SHAPE_MIXED:
            while (b->cost < cost)
            {
                i = b->desc.NumParameters;
                if (i % 3 == 1)
                    add_constants(b, 1, i);
                else if (i % 3 == 2 && b->cost + 2 <= cost)
                    add_root_descriptor(b, D3D12_ROOT_PARAMETER_TYPE_SRV, i, 3, D3D12_SHADER_VISIBILITY_ALL);
                else
                    add_table(b, D3D12_DESCRIPTOR_RANGE_TYPE_SRV, D3D12_SHADER_VISIBILITY_ALL, 0);
            }
            break;

        case ROOT_SHAPE_CBV_TABLES:
            while (b->cost < cost)
                add_table(b, D3D12_DESCRIPTOR_RANGE_TYPE_CBV, D3D12_SHADER_VISIBILITY_ALL, 0);
            break;

        case ROOT_SHAPE_GBV:
            build_application_root_signature(b);
            for (i = 0; b->cost + 2 <= cost; ++i)
                add_root_descriptor(b, D3D12_ROOT_PARAMETER_TYPE_UAV, i, TEST_VALIDATION_REGISTER_SPACE,
                        D3D12_SHADER_VISIBILITY_ALL);
            if (b->cost < cost)
                add_constants(b, cost - b->cost, 0x100);
            break;
    }
}

static bool root_descriptor_is_raw_va(const struct d3d12_device *device, D3D12_ROOT_PARAMETER_TYPE type)
{
    return !!(device->bindless_state.flags & (type == D3D12_ROOT_PARAMETER_TYPE_CBV ?
            VKD3D_RAW_VA_ROOT_DESCRIPTOR_CBV : VKD3D_RAW_VA_ROOT_DESCRIPTOR_SRV_UAV));
}

/* Each root parameter is in the mask of its kind and in no other mask, by its own index. Indices that no
 * parameter has are in no mask. */
static void check_parameter_masks(const char *name, const struct d3d12_root_signature *rs,
        const D3D12_ROOT_SIGNATURE_DESC1 *desc)
{
    bool table, constants, raw_va, push, is_table, is_constants, is_raw_va, is_push;
    unsigned int i, tables = 0, wrong = 0;

    CHECK(rs->parameter_count == desc->NumParameters + rs->hoist_info.num_desc,
            "%s: %u parameters, %u in the description, %u hoisted", name, rs->parameter_count,
            desc->NumParameters, rs->hoist_info.num_desc);

    for (i = 0; i < VKD3D_MAX_ROOT_PARAMETERS; ++i)
    {
        is_table = is_constants = is_raw_va = is_push = false;
        if (i < desc->NumParameters)
        {
            switch (desc->pParameters[i].ParameterType)
            {
                case D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE:
                    is_table = true;
                    ++tables;
                    break;
                case D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS:
                    is_constants = true;
                    break;
                default:
                    if (root_descriptor_is_raw_va(rs->device, desc->pParameters[i].ParameterType))
                        is_raw_va = true;
                    else
                        is_push = true;
                    break;
            }
        }
        else if (i < rs->parameter_count)
        {
            /* A hoisted CBV is a push descriptor. */
            is_push = true;
        }

        table = vkd3d_root_parameter_mask_test(&rs->descriptor_table_mask, i);
        constants = vkd3d_root_parameter_mask_test(&rs->root_constant_mask, i);
        raw_va = vkd3d_root_parameter_mask_test(&rs->root_descriptor_raw_va_mask, i);
        push = vkd3d_root_parameter_mask_test(&rs->root_descriptor_push_mask, i);
        if (table != is_table || constants != is_constants || raw_va != is_raw_va || push != is_push)
        {
            if (++wrong <= 4)
                CHECK(false, "%s: parameter %u: table %u/%u, constants %u/%u, raw VA %u/%u, push %u/%u "
                        "(mask/expected)", name, i, table, is_table, constants, is_constants, raw_va, is_raw_va,
                        push, is_push);
        }
    }
    CHECK(!wrong, "%s: %u parameter indices with a wrong mask", name, wrong);
    CHECK(rs->descriptor_table_count == tables, "%s: %u tables, count %u", name, tables, rs->descriptor_table_count);
}

/* VK_EXT_descriptor_heap: every mapping that reads push data stays inside maxPushDataSize
 * (VkPushDataInfoEXT, VkDescriptorMappingSourcePushAddressEXT). The root constant UBO reads the whole root
 * argument block when it is push data. */
static void check_push_data_layout(const char *name, const struct d3d12_root_signature *rs)
{
    const VkDeviceSize max_push = rs->device->device_info.descriptor_heap_properties.maxPushDataSize;
    const VkDescriptorSetAndBindingMappingEXT *mapping;
    uint32_t end = 0, i;

    for (i = 0; i < rs->root_constant_count; ++i)
        end = max(end, rs->root_constants[i].offset + rs->root_constants[i].size);
    end = max(end, rs->descriptor_table_offset + rs->descriptor_table_count * (uint32_t)sizeof(uint32_t));

    for (i = 0; i < rs->heap.mappings_count; ++i)
    {
        mapping = &rs->heap.mappings[i];
        switch (mapping->source)
        {
            case VK_DESCRIPTOR_MAPPING_SOURCE_PUSH_DATA_EXT:
                CHECK(mapping->sourceData.pushDataOffset < max_push, "%s: set %u binding %u push data offset %u",
                        name, mapping->descriptorSet, mapping->firstBinding, mapping->sourceData.pushDataOffset);
                if (mapping->descriptorSet == VKD3D_SHADER_ROOT_CONSTANTS_VIRTUAL_DESCRIPTOR_SET)
                    CHECK(mapping->sourceData.pushDataOffset + end <= max_push,
                            "%s: root arguments end at %u bytes of push data, limit %u", name,
                            mapping->sourceData.pushDataOffset + end, (unsigned int)max_push);
                break;

            case VK_DESCRIPTOR_MAPPING_SOURCE_PUSH_ADDRESS_EXT:
                CHECK(mapping->sourceData.pushAddressOffset + sizeof(VkDeviceAddress) <= max_push,
                        "%s: set %u binding %u push address at %u bytes, limit %u", name, mapping->descriptorSet,
                        mapping->firstBinding, mapping->sourceData.pushAddressOffset, (unsigned int)max_push);
                break;

            case VK_DESCRIPTOR_MAPPING_SOURCE_INDIRECT_ADDRESS_EXT:
                CHECK(mapping->sourceData.indirectAddress.pushOffset + sizeof(VkDeviceAddress) <= max_push,
                        "%s: set %u binding %u indirect address at %u bytes, limit %u", name,
                        mapping->descriptorSet, mapping->firstBinding,
                        mapping->sourceData.indirectAddress.pushOffset, (unsigned int)max_push);
                break;

            case VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_PUSH_INDEX_EXT:
                CHECK(mapping->sourceData.pushIndex.pushOffset + sizeof(uint32_t) <= max_push,
                        "%s: set %u binding %u push index at %u bytes, limit %u", name, mapping->descriptorSet,
                        mapping->firstBinding, mapping->sourceData.pushIndex.pushOffset, (unsigned int)max_push);
                break;

            case VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_INDIRECT_INDEX_EXT:
                CHECK(mapping->sourceData.indirectIndex.pushOffset + sizeof(VkDeviceAddress) <= max_push,
                        "%s: set %u binding %u indirect index at %u bytes, limit %u", name,
                        mapping->descriptorSet, mapping->firstBinding,
                        mapping->sourceData.indirectIndex.pushOffset, (unsigned int)max_push);
                break;

            case VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_INDIRECT_INDEX_ARRAY_EXT:
                CHECK(mapping->sourceData.indirectIndexArray.pushOffset + sizeof(VkDeviceAddress) <= max_push,
                        "%s: set %u binding %u indirect index array at %u bytes, limit %u", name,
                        mapping->descriptorSet, mapping->firstBinding,
                        mapping->sourceData.indirectIndexArray.pushOffset, (unsigned int)max_push);
                break;

            default:
                break;
        }
    }
}

static uint32_t test_table_value(unsigned int parameter)
{
    return 0x1000u + parameter;
}

static uint32_t test_constant_value(unsigned int dword)
{
    return 0x20000u + dword;
}

static VkDeviceAddress test_root_va(unsigned int parameter)
{
    return 0x100000000ull + parameter * 0x10000ull;
}

/* The command list reads the root arguments of every parameter into the root argument block: the raw VA root
 * descriptors in parameter order, then the root constants, then one offset per descriptor table. The block of
 * the descriptions holds the root descriptors that are push descriptors outside of it. */
static void check_root_argument_block(const char *name, const struct d3d12_root_signature *rs,
        const D3D12_ROOT_SIGNATURE_DESC1 *desc, unsigned int cost)
{
    unsigned int i, j, va_count = 0, dwords = 0, wrong = 0;
    const struct vkd3d_shader_root_parameter *parameter;
    struct vkd3d_pipeline_bindings *bindings;
    union vkd3d_root_parameter_data *data;

    bindings = calloc(1, sizeof(*bindings));
    data = malloc(sizeof(*data));
    if (!bindings || !data)
    {
        CHECK(false, "%s: out of memory", name);
        free(bindings);
        free(data);
        return;
    }

    bindings->root_signature = rs;
    for (i = 0; i < VKD3D_MAX_ROOT_PARAMETERS; ++i)
    {
        bindings->descriptor_tables[i] = test_table_value(i);
        bindings->root_descriptors[i].info.va = test_root_va(i);
    }
    for (i = 0; i < VKD3D_MAX_ROOT_COST; ++i)
        bindings->root_constants[i] = test_constant_value(i);
    memset(data, 0xcd, sizeof(*data));

    d3d12_command_list_fetch_root_parameter_data(NULL, bindings, data);

    for (i = 0; i < desc->NumParameters; ++i)
    {
        D3D12_ROOT_PARAMETER_TYPE type = desc->pParameters[i].ParameterType;

        if (type == D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE || type == D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS
                || !root_descriptor_is_raw_va(rs->device, type))
            continue;
        if (data->root_descriptor_vas[va_count] != test_root_va(i) && ++wrong <= 4)
            CHECK(false, "%s: raw VA %u is %#"PRIx64", parameter %u has %#"PRIx64, name, va_count,
                    data->root_descriptor_vas[va_count], i, test_root_va(i));
        ++va_count;
    }
    dwords = va_count * 2;

    for (i = 0; i < desc->NumParameters; ++i)
    {
        parameter = &rs->parameters[i];
        if (desc->pParameters[i].ParameterType == D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS)
        {
            for (j = 0; j < parameter->constant.constant_count; ++j)
            {
                unsigned int dword = parameter->constant.constant_index + j;

                if (data->root_constants[dword] != test_constant_value(dword) && ++wrong <= 4)
                    CHECK(false, "%s: parameter %u constant %u at DWORD %u is %#x", name, i, j, dword,
                            data->root_constants[dword]);
            }
            dwords += parameter->constant.constant_count;
        }
        else if (desc->pParameters[i].ParameterType == D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE)
        {
            unsigned int dword = rs->descriptor_table_offset / sizeof(uint32_t) + parameter->descriptor_table.table_index;

            if (data->root_constants[dword] != test_table_value(i) && ++wrong <= 4)
                CHECK(false, "%s: parameter %u table offset at DWORD %u is %#x", name, i, dword,
                        data->root_constants[dword]);
            dwords += 1;
        }
    }

    CHECK(!wrong, "%s: %u root arguments missing from the root argument block", name, wrong);
    CHECK(rs->descriptor_table_offset / sizeof(uint32_t) + rs->descriptor_table_count == dwords,
            "%s: the root argument block has %u DWORDs, the parameters %u", name,
            (unsigned int)(rs->descriptor_table_offset / sizeof(uint32_t) + rs->descriptor_table_count), dwords);
    if (d3d12_device_use_descriptor_heap(rs->device))
        CHECK(dwords == cost, "%s: the root argument block has %u DWORDs, cost %u", name, dwords, cost);

    free(bindings);
    free(data);
}

/* With VK_EXT_descriptor_heap the root arguments are push data, one DWORD for each unit of cost. */
static HRESULT expected_result(const struct d3d12_device *device, bool ddi, unsigned int cost)
{
    if (cost > (ddi ? TEST_DDI_MAX_ROOT_COST : D3D12_MAX_ROOT_COST))
        return E_INVALIDARG;
    if (d3d12_device_use_descriptor_heap(device) &&
            cost * sizeof(uint32_t) > device->device_info.descriptor_heap_properties.maxPushDataSize)
        return E_INVALIDARG;
    return S_OK;
}

static void device_name(const struct d3d12_device *device, char *name, size_t size)
{
    if (d3d12_device_use_descriptor_heap(device))
        snprintf(name, size, "descriptor heap (%u bytes of push data)",
                (unsigned int)device->device_info.descriptor_heap_properties.maxPushDataSize);
    else
        snprintf(name, size, "legacy (%u bytes of push constants%s)",
                device->device_info.properties2.properties.limits.maxPushConstantsSize,
                (device->bindless_state.flags & VKD3D_HOIST_STATIC_TABLE_CBV) ? ", CBV hoisting" : "");
}

/* Creates the root signature and checks the result against the expected one. Returns the result. */
static HRESULT test_cost(struct d3d12_device *device, bool ddi, enum root_shape shape, unsigned int cost)
{
    HRESULT expected = expected_result(device, ddi, cost);
    unsigned int expected_hoist;
    struct d3d12_root_signature *rs;
    struct root_desc_builder b;
    char name[192], dev[64];
    HRESULT hr;

    build_root_signature(&b, shape, cost);
    device_name(device, dev, sizeof(dev));
    snprintf(name, sizeof(name), "%s, %s, %s, cost %u", dev, ddi ? "DDI" : "API", root_shape_name(shape), cost);
    CHECK(b.cost == cost, "%s: the builder made cost %u", name, b.cost);

    hr = rs_test_create_root_signature(device, &b.desc, &rs);
    CHECK(hr == expected, "%s: hr %#x, expected %#x", name, (unsigned int)hr, (unsigned int)expected);
    if (FAILED(hr))
        return hr;

    check_parameter_masks(name, rs, &b.desc);
    check_root_argument_block(name, rs, &b.desc, cost);
    if (d3d12_device_use_descriptor_heap(device))
        check_push_data_layout(name, rs);

    /* Hoisting uses the room that a root signature leaves within the API cost: two DWORDs for each CBV. The shape
     * has one hoistable CBV table for each DWORD of cost. */
    if (shape == ROOT_SHAPE_CBV_TABLES && (device->bindless_state.flags & VKD3D_HOIST_STATIC_TABLE_CBV))
    {
        expected_hoist = cost < D3D12_MAX_ROOT_COST ? min(min(cost, VKD3D_MAX_HOISTED_DESCRIPTORS),
                (D3D12_MAX_ROOT_COST - cost) / 2) : 0;
        CHECK(rs->hoist_info.num_desc == expected_hoist, "%s: %u CBVs hoisted, expected %u", name,
                rs->hoist_info.num_desc, expected_hoist);
    }

    rs_test_release_root_signature(rs);
    return hr;
}

/* Creates root signatures of each shape and cost as the API and as the DDI engine, and prints the costs that the
 * device accepts for every shape and the costs that it refuses for every shape. */
static void test_cost_limits(struct d3d12_device *device, const enum root_shape *shapes, unsigned int shape_count)
{
    static const unsigned int costs[] = {1, 40, 63, 64, 65, 66, 96, 97, 127, 128, 129};
    unsigned int accepted[2][ARRAY_SIZE(costs)], refused[2][ARRAY_SIZE(costs)];
    char line[256], dev[64];
    unsigned int i, j, mode;
    size_t length;

    memset(accepted, 0, sizeof(accepted));
    memset(refused, 0, sizeof(refused));
    for (i = 0; i < shape_count; ++i)
    {
        for (j = 0; j < ARRAY_SIZE(costs); ++j)
        {
            if (shapes[i] == ROOT_SHAPE_GBV && costs[j] < 60)
                continue;

            /* Mode 0, the D3D12 API; mode 1, the DDI engine. */
            for (mode = 0; mode < 2; ++mode)
            {
                vkd3d_config_set_embedder_defaults(mode ? DDI_EMBEDDER_DEFAULTS : "");
                if (SUCCEEDED(test_cost(device, mode, shapes[i], costs[j])))
                    ++accepted[mode][j];
                else
                    ++refused[mode][j];
            }
        }
    }
    vkd3d_config_set_embedder_defaults("");

    device_name(device, dev, sizeof(dev));
    for (mode = 0; mode < 2; ++mode)
    {
        length = snprintf(line, sizeof(line), "%s, %s: accepted cost", dev, mode ? "DDI" : "API");
        for (j = 0; j < ARRAY_SIZE(costs); ++j)
        {
            if (accepted[mode][j] && !refused[mode][j] && length < sizeof(line))
                length += snprintf(line + length, sizeof(line) - length, " %u", costs[j]);
        }
        if (length < sizeof(line))
            length += snprintf(line + length, sizeof(line) - length, "; refused cost");
        for (j = 0; j < ARRAY_SIZE(costs); ++j)
        {
            if (refused[mode][j] && !accepted[mode][j] && length < sizeof(line))
                length += snprintf(line + length, sizeof(line) - length, " %u", costs[j]);
        }
        printf("%s\n", line);
    }
}

/* The application root signature without additions is a valid API root signature (cost 60). */
static void test_application_root_signature(void)
{
    struct d3d12_root_signature *rs;
    struct d3d12_device *device;
    struct root_desc_builder b;
    HRESULT hr;

    if (!(device = rs_test_create_device(RS_TEST_DESCRIPTOR_HEAP)))
        return;

    memset(&b, 0, sizeof(b));
    b.desc.pParameters = b.parameters;
    build_application_root_signature(&b);
    CHECK(b.cost == 60 && b.desc.NumParameters == 37, "application root signature: cost %u, %u parameters",
            b.cost, b.desc.NumParameters);
    hr = rs_test_create_root_signature(device, &b.desc, &rs);
    CHECK(hr == S_OK, "application root signature: hr %#x", (unsigned int)hr);
    if (SUCCEEDED(hr))
    {
        check_parameter_masks("application root signature", rs, &b.desc);
        check_root_argument_block("application root signature", rs, &b.desc, b.cost);
        check_push_data_layout("application root signature", rs);
        rs_test_release_root_signature(rs);
    }

    rs_test_destroy_device(device);
}

/* A constants parameter with no values costs nothing, so the cost does not limit the count of root parameters:
 * the tables of root parameters do. Hoisted CBVs are root parameters too and stay within them. */
static void test_parameter_count(struct d3d12_device *device, bool ddi)
{
    struct d3d12_root_signature *rs;
    unsigned int i, expected_hoist;
    struct root_desc_builder b;
    char name[160];
    HRESULT hr;

    vkd3d_config_set_embedder_defaults(ddi ? DDI_EMBEDDER_DEFAULTS : "");
    snprintf(name, sizeof(name), "%s, %s", d3d12_device_use_descriptor_heap(device) ? "descriptor heap" : "legacy",
            ddi ? "DDI" : "API");

    /* The limit: every second parameter has no values, every other one is a CBV table (cost 64). */
    memset(&b, 0, sizeof(b));
    b.desc.pParameters = b.parameters;
    for (i = 0; i < VKD3D_MAX_ROOT_PARAMETERS; ++i)
    {
        if (i % 2)
            add_table(&b, D3D12_DESCRIPTOR_RANGE_TYPE_CBV, D3D12_SHADER_VISIBILITY_ALL, 0);
        else
            add_constants(&b, 0, i);
    }
    hr = rs_test_create_root_signature(device, &b.desc, &rs);
    CHECK(hr == S_OK, "%s: %u parameters of cost %u: hr %#x", name, b.desc.NumParameters, b.cost, (unsigned int)hr);
    if (SUCCEEDED(hr))
    {
        CHECK(!rs->hoist_info.num_desc, "%s: %u parameters: %u CBVs hoisted", name, b.desc.NumParameters,
                rs->hoist_info.num_desc);
        check_parameter_masks(name, rs, &b.desc);
        check_root_argument_block(name, rs, &b.desc, b.cost);
        rs_test_release_root_signature(rs);
    }

    /* One parameter more. */
    add_constants(&b, 0, VKD3D_MAX_ROOT_PARAMETERS);
    hr = rs_test_create_root_signature(device, &b.desc, &rs);
    CHECK(hr == E_INVALIDARG, "%s: %u parameters: hr %#x", name, b.desc.NumParameters, (unsigned int)hr);
    rs_test_release_root_signature(SUCCEEDED(hr) ? rs : NULL);

    /* 8 CBV tables after parameters without values: hoisting fills the tables of root parameters and no more. */
    for (i = 0; i < 2; ++i)
    {
        unsigned int before = i ? VKD3D_MAX_ROOT_PARAMETERS - 8 - 3 : VKD3D_MAX_ROOT_PARAMETERS - 8;
        unsigned int j;

        memset(&b, 0, sizeof(b));
        b.desc.pParameters = b.parameters;
        for (j = 0; j < before; ++j)
            add_constants(&b, 0, j);
        for (j = 0; j < 8; ++j)
            add_table(&b, D3D12_DESCRIPTOR_RANGE_TYPE_CBV, D3D12_SHADER_VISIBILITY_ALL, 0);

        hr = rs_test_create_root_signature(device, &b.desc, &rs);
        CHECK(hr == S_OK, "%s: %u parameters, 8 CBV tables: hr %#x", name, b.desc.NumParameters, (unsigned int)hr);
        if (FAILED(hr))
            continue;
        expected_hoist = (device->bindless_state.flags & VKD3D_HOIST_STATIC_TABLE_CBV) ?
                VKD3D_MAX_ROOT_PARAMETERS - b.desc.NumParameters : 0;
        CHECK(rs->hoist_info.num_desc == expected_hoist, "%s: %u parameters, 8 CBV tables: %u hoisted, expected %u",
                name, b.desc.NumParameters, rs->hoist_info.num_desc, expected_hoist);
        check_parameter_masks(name, rs, &b.desc);
        check_root_argument_block(name, rs, &b.desc, b.cost);
        rs_test_release_root_signature(rs);
    }

    vkd3d_config_set_embedder_defaults("");
}

/* The mask helpers keep each index in its own bit, also across the 64-bit words. */
static void test_parameter_mask(void)
{
    struct vkd3d_root_parameter_mask a, b;
    unsigned int i, count = 0, last = 0;

    vkd3d_root_parameter_mask_clear(&a);
    CHECK(vkd3d_root_parameter_mask_is_empty(&a), "mask: a cleared mask is not empty");
    vkd3d_root_parameter_mask_set(&a, 3);
    vkd3d_root_parameter_mask_set(&a, 64 + 3);
    vkd3d_root_parameter_mask_set(&a, VKD3D_MAX_ROOT_PARAMETERS - 1);
    CHECK(vkd3d_root_parameter_mask_test(&a, 3) && vkd3d_root_parameter_mask_test(&a, 67) &&
            vkd3d_root_parameter_mask_test(&a, VKD3D_MAX_ROOT_PARAMETERS - 1) &&
            !vkd3d_root_parameter_mask_test(&a, 4) && !vkd3d_root_parameter_mask_test(&a, 64) &&
            !vkd3d_root_parameter_mask_test(&a, VKD3D_MAX_ROOT_PARAMETERS), "mask: set and test");

    vkd3d_root_parameter_mask_clear(&b);
    vkd3d_root_parameter_mask_set(&b, 64 + 3);
    CHECK(vkd3d_root_parameter_mask_intersects(&a, &b), "mask: 67 in both masks");
    vkd3d_root_parameter_mask_and(&b, &a);
    CHECK(vkd3d_root_parameter_mask_test(&b, 67) && !vkd3d_root_parameter_mask_test(&b, 3), "mask: and");
    vkd3d_root_parameter_mask_or(&b, &a);

    while (!vkd3d_root_parameter_mask_is_empty(&b))
    {
        i = vkd3d_root_parameter_mask_iter(&b);
        CHECK(!count || i > last, "mask: iteration order %u after %u", i, last);
        last = i;
        ++count;
    }
    CHECK(count == 3 && last == VKD3D_MAX_ROOT_PARAMETERS - 1, "mask: %u indices, last %u", count, last);

    vkd3d_root_parameter_mask_fill(&a);
    for (i = 0, count = 0; i < VKD3D_MAX_ROOT_PARAMETERS; ++i)
        count += vkd3d_root_parameter_mask_test(&a, i);
    CHECK(count == VKD3D_MAX_ROOT_PARAMETERS, "mask: a filled mask holds %u indices", count);
}

int main(void)
{
    static const enum root_shape heap_shapes[] =
    {
        ROOT_SHAPE_TABLES, ROOT_SHAPE_CONSTANTS, ROOT_SHAPE_DESCRIPTORS, ROOT_SHAPE_MIXED, ROOT_SHAPE_GBV,
    };
    /* The legacy path creates Vulkan samplers for static samplers; the shapes without them cover its limits. */
    static const enum root_shape legacy_shapes[] =
    {
        ROOT_SHAPE_TABLES, ROOT_SHAPE_CONSTANTS, ROOT_SHAPE_DESCRIPTORS, ROOT_SHAPE_MIXED, ROOT_SHAPE_CBV_TABLES,
    };
    struct d3d12_device *device;

    test_parameter_mask();
    test_application_root_signature();

    if ((device = rs_test_create_device(RS_TEST_DESCRIPTOR_HEAP)))
    {
        test_cost_limits(device, heap_shapes, ARRAY_SIZE(heap_shapes));
        test_parameter_count(device, false);
        test_parameter_count(device, true);
        rs_test_destroy_device(device);
    }

    /* A device with push data for the DDI limit. */
    if ((device = rs_test_create_device(RS_TEST_DESCRIPTOR_HEAP)))
    {
        device->device_info.descriptor_heap_properties.maxPushDataSize = TEST_DDI_MAX_ROOT_COST * sizeof(uint32_t);
        test_cost_limits(device, heap_shapes, ARRAY_SIZE(heap_shapes));
        rs_test_destroy_device(device);
    }

    /* A device whose push data ends inside the DDI range, 96 DWORDs: the push data limit alone refuses cost 97. */
    if ((device = rs_test_create_device(RS_TEST_DESCRIPTOR_HEAP)))
    {
        device->device_info.descriptor_heap_properties.maxPushDataSize = 96 * sizeof(uint32_t);
        test_cost_limits(device, heap_shapes, ARRAY_SIZE(heap_shapes));
        rs_test_destroy_device(device);
    }

    if ((device = rs_test_create_device(RS_TEST_LEGACY)))
    {
        test_cost_limits(device, legacy_shapes, ARRAY_SIZE(legacy_shapes));
        test_parameter_count(device, false);
        test_parameter_count(device, true);
        rs_test_destroy_device(device);
    }

    /* The legacy path with CBV hoisting (VKD3D_HOIST_STATIC_TABLE_CBV, which vkd3d_bindless_state_init() sets
     * for NVIDIA). */
    if ((device = rs_test_create_device(RS_TEST_LEGACY)))
    {
        device->bindless_state.flags |= VKD3D_HOIST_STATIC_TABLE_CBV;
        test_cost_limits(device, legacy_shapes, ARRAY_SIZE(legacy_shapes));
        test_parameter_count(device, false);
        test_parameter_count(device, true);
        rs_test_destroy_device(device);
    }

    if (failures)
    {
        fprintf(stderr, "root_cost_test: %u failure(s).\n", failures);
        return 1;
    }
    printf("root_cost_test: PASS\n");
    return 0;
}
