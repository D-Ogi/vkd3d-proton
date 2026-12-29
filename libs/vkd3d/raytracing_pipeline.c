/*
 * Copyright 2021 Hans-Kristian Arntzen for Valve Corporation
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
/* Changes for Nagi (amdgpu-wddm), 2026-09-30 to 2026-12-14: Copyright (c) 2026 D-Ogi. GNU LGPL 2.1 or later, see NOTICE. */

#define VKD3D_DBG_CHANNEL VKD3D_DBG_CHANNEL_API
#include "vkd3d_private.h"
#include "vkd3d_string.h"
#include "vkd3d_descriptor_debug.h"

#define RT_TRACE TRACE

static inline struct d3d12_rt_state_object *impl_from_ID3D12StateObjectProperties(d3d12_state_object_properties_iface *iface)
{
    return CONTAINING_RECORD(iface, struct d3d12_rt_state_object, ID3D12StateObjectProperties1_iface);
}

static HRESULT STDMETHODCALLTYPE d3d12_state_object_QueryInterface(ID3D12StateObject *iface,
        REFIID riid, void **object)
{
    struct d3d12_rt_state_object *state_object = rt_impl_from_ID3D12StateObject(iface);

    TRACE("iface %p, riid %s, object %p.\n", iface, debugstr_guid(riid), object);

    if (!object)
        return E_POINTER;

    if (IsEqualGUID(riid, &IID_ID3D12StateObject)
        || IsEqualGUID(riid, &IID_ID3D12DeviceChild)
        || IsEqualGUID(riid, &IID_ID3D12Object)
        || IsEqualGUID(riid, &IID_IUnknown))
    {
        ID3D12StateObject_AddRef(iface);
        *object = iface;
        return S_OK;
    }

    if (IsEqualGUID(riid, &IID_ID3D12StateObjectProperties) || IsEqualGUID(riid, &IID_ID3D12StateObjectProperties1))
    {
        ID3D12StateObjectProperties1_AddRef(&state_object->ID3D12StateObjectProperties1_iface);
        *object = &state_object->ID3D12StateObjectProperties1_iface;
        return S_OK;
    }

    if (IsEqualGUID(riid, &IID_ID3DDestructionNotifier))
    {
        ID3DDestructionNotifier_AddRef(&state_object->destruction_notifier.ID3DDestructionNotifier_iface);
        *object = &state_object->destruction_notifier.ID3DDestructionNotifier_iface;
        return S_OK;
    }

    WARN("%s not implemented, returning E_NOINTERFACE.\n", debugstr_guid(riid));

    *object = NULL;
    return E_NOINTERFACE;
}

static HRESULT STDMETHODCALLTYPE d3d12_state_object_properties_QueryInterface(d3d12_state_object_properties_iface *iface,
        REFIID riid, void **object)
{
    struct d3d12_rt_state_object *state_object = impl_from_ID3D12StateObjectProperties(iface);
    TRACE("iface %p, riid %s, object %p.\n", iface, debugstr_guid(riid), object);
    return d3d12_state_object_QueryInterface(&state_object->ID3D12StateObject_iface, riid, object);
}

static ULONG STDMETHODCALLTYPE d3d12_state_object_AddRef(ID3D12StateObject *iface)
{
    struct d3d12_rt_state_object *state_object = rt_impl_from_ID3D12StateObject(iface);
    unsigned int refcount = InterlockedIncrement(&state_object->refcount);

    TRACE("%p increasing refcount to %u.\n", state_object, refcount);

    return refcount;
}

static ULONG STDMETHODCALLTYPE d3d12_state_object_properties_AddRef(d3d12_state_object_properties_iface *iface)
{
    struct d3d12_rt_state_object *state_object = impl_from_ID3D12StateObjectProperties(iface);
    unsigned int refcount = InterlockedIncrement(&state_object->refcount);

    TRACE("%p increasing refcount to %u.\n", state_object, refcount);

    return refcount;
}

static struct d3d12_rt_dxil_blob *d3d12_rt_dxil_blob_create(const void *code, size_t size)
{
    struct d3d12_rt_dxil_blob *blob;
    struct vkd3d_shader_code shader_code;

    if (!code || !size)
        return NULL;

    if (!(blob = vkd3d_calloc(1, sizeof(*blob))))
        return NULL;

    if (!(blob->code = vkd3d_malloc(size)))
    {
        vkd3d_free(blob);
        return NULL;
    }

    memcpy(blob->code, code, size);
    blob->size = size;
    memset(&shader_code, 0, sizeof(shader_code));
    shader_code.code = blob->code;
    shader_code.size = blob->size;
    blob->hash = vkd3d_shader_hash(&shader_code);
    blob->refcount = 1;
    return blob;
}

static void d3d12_rt_dxil_blob_inc_ref(struct d3d12_rt_dxil_blob *blob)
{
    if (blob)
        InterlockedIncrement(&blob->refcount);
}

static void d3d12_rt_dxil_blob_dec_ref(struct d3d12_rt_dxil_blob *blob)
{
    if (blob && InterlockedDecrement(&blob->refcount) == 0)
    {
        vkd3d_free(blob->code);
        vkd3d_free(blob);
    }
}

static bool d3d12_rt_dxil_blobs_equal(const struct d3d12_rt_dxil_blob *a, const struct d3d12_rt_dxil_blob *b)
{
    if (a == b)
        return true;
    if (!a || !b)
        return false;
    return a->size == b->size && a->hash == b->hash && memcmp(a->code, b->code, a->size) == 0;
}

static void d3d12_rt_free_helpers(struct d3d12_rt_dxil_blob **blobs, size_t blobs_count,
        struct d3d12_rt_helper_function *funcs, size_t funcs_count)
{
    size_t i;

    for (i = 0; i < funcs_count; i++)
    {
        d3d12_rt_dxil_blob_dec_ref(funcs[i].blob);
        vkd3d_free(funcs[i].real_name);
        vkd3d_free(funcs[i].mangled_export);
        vkd3d_free(funcs[i].plain_export);
    }
    vkd3d_free(funcs);

    for (i = 0; i < blobs_count; i++)
        d3d12_rt_dxil_blob_dec_ref(blobs[i]);
    vkd3d_free(blobs);
}

static void d3d12_state_object_cleanup(struct d3d12_rt_state_object *object);

static void d3d12_state_object_inc_ref(struct d3d12_rt_state_object *state_object);
static void d3d12_state_object_dec_ref(struct d3d12_rt_state_object *state_object);

static void d3d12_rt_free_imported_collections(struct d3d12_rt_imported_collection *items, size_t count)
{
    size_t i;
    unsigned int j;

    for (i = 0; i < count; i++)
    {
        for (j = 0; j < items[i].num_exports; j++)
        {
            vkd3d_free((void *)items[i].exports[j].Name);
            vkd3d_free((void *)items[i].exports[j].ExportToRename);
        }
        vkd3d_free(items[i].exports);
        if (items[i].collection)
            d3d12_state_object_dec_ref(items[i].collection);
    }
    vkd3d_free(items);
}

static void d3d12_state_object_inc_ref(struct d3d12_rt_state_object *state_object)
{
    InterlockedIncrement(&state_object->internal_refcount);
}

static void d3d12_state_object_dec_ref(struct d3d12_rt_state_object *state_object)
{
    unsigned int refcount = InterlockedDecrement(&state_object->internal_refcount);

    TRACE("%p decreasing internal refcount to %u.\n", state_object, refcount);

    if (!refcount)
    {
        struct d3d12_device *device = state_object->device;
        d3d_destruction_notifier_free(&state_object->destruction_notifier);
        vkd3d_private_store_destroy(&state_object->private_store);
        d3d12_state_object_cleanup(state_object);
        vkd3d_free(state_object);
        d3d12_device_release(device);
    }
}

static void d3d12_state_object_pipeline_data_cleanup(struct d3d12_rt_state_object_pipeline_data *data,
        struct d3d12_device *device);

static void d3d12_state_object_cleanup(struct d3d12_rt_state_object *object)
{
    const struct vkd3d_vk_device_procs *vk_procs = &object->device->vk_procs;
    struct d3d12_rt_state_object_variant *variant;
    size_t i;

    for (i = 0; i < object->exports_count; i++)
    {
        vkd3d_free(object->exports[i].mangled_export);
        vkd3d_free(object->exports[i].plain_export);
    }
    vkd3d_free(object->exports);
    object->exports = NULL;
    object->exports_count = 0;
    object->exports_size = 0;

    vkd3d_shader_dxil_free_library_entry_points(object->entry_points, object->entry_points_count);
    object->entry_points = NULL;
    object->entry_points_count = 0;
    /* This is pilfered from data struct, and we don't copy the size. */

    d3d12_rt_free_helpers(object->helper_blobs, object->helper_blobs_count,
            object->helper_functions, object->helper_functions_count);
    object->helper_blobs = NULL;
    object->helper_blobs_count = 0;
    object->helper_functions = NULL;
    object->helper_functions_count = 0;
    vkd3d_free(object->helper_scope_parents);
    object->helper_scope_parents = NULL;
    object->helper_scope_count = 0;

    d3d12_rt_free_imported_collections(object->imported_collections, object->imported_collections_count);
    object->imported_collections = NULL;
    object->imported_collections_count = 0;

    for (i = 0; i < object->collections_count; i++)
        d3d12_state_object_dec_ref(object->collections[i]);
    vkd3d_free(object->collections);
    object->collections = NULL;
    object->collections_count = 0;
    /* This is pilfered from data struct, and we don't copy the size. */

    for (i = 0; i < object->pipelines_count; i++)
    {
        variant = &object->pipelines[i];
        VK_CALL(vkDestroyPipeline(object->device->vk_device, variant->pipeline, NULL));
        VK_CALL(vkDestroyPipeline(object->device->vk_device, variant->pipeline_library, NULL));
        if (variant->global_root_signature)
            d3d12_root_signature_dec_ref(variant->global_root_signature);

        if (variant->local_static_sampler.owned_handles)
        {
            VK_CALL(vkDestroyPipelineLayout(object->device->vk_device,
                    variant->local_static_sampler.pipeline_layout, NULL));
            VK_CALL(vkDestroyDescriptorSetLayout(object->device->vk_device,
                    variant->local_static_sampler.set_layout, NULL));
            if (variant->local_static_sampler.desc_set)
            {
                vkd3d_sampler_state_free_descriptor_set(&object->device->sampler_state, object->device,
                        variant->local_static_sampler.desc_set, variant->local_static_sampler.desc_pool);
            }
        }
    }
    vkd3d_free(object->pipelines);
    object->pipelines = NULL;
    object->pipelines_count = 0;
    object->pipelines_size = 0;

    if (object->deferred_data)
    {
        d3d12_state_object_pipeline_data_cleanup(object->deferred_data, object->device);
        vkd3d_free(object->deferred_data);
        object->deferred_data = NULL;
    }

#ifdef VKD3D_ENABLE_BREADCRUMBS
    vkd3d_free(object->breadcrumb_shaders);
    object->breadcrumb_shaders = NULL;
    object->breadcrumb_shaders_count = 0;
    object->breadcrumb_shaders_size = 0;
#endif
}

static ULONG d3d12_state_object_release(struct d3d12_rt_state_object *state_object)
{
    unsigned int refcount = InterlockedDecrement(&state_object->refcount);

    TRACE("%p decreasing refcount to %u.\n", state_object, refcount);

    if (!refcount)
        d3d12_state_object_dec_ref(state_object);
    return refcount;
}

static ULONG STDMETHODCALLTYPE d3d12_state_object_Release(ID3D12StateObject *iface)
{
    struct d3d12_rt_state_object *state_object = rt_impl_from_ID3D12StateObject(iface);
    return d3d12_state_object_release(state_object);
}

static ULONG STDMETHODCALLTYPE d3d12_state_object_properties_Release(d3d12_state_object_properties_iface *iface)
{
    struct d3d12_rt_state_object *state_object = impl_from_ID3D12StateObjectProperties(iface);
    return d3d12_state_object_release(state_object);
}

static HRESULT STDMETHODCALLTYPE d3d12_state_object_GetPrivateData(ID3D12StateObject *iface,
        REFGUID guid, UINT *data_size, void *data)
{
    struct d3d12_rt_state_object *state_object = rt_impl_from_ID3D12StateObject(iface);

    TRACE("iface %p, guid %s, data_size %p, data %p.\n", iface, debugstr_guid(guid), data_size, data);

    return vkd3d_get_private_data(&state_object->private_store, guid, data_size, data);
}

static HRESULT STDMETHODCALLTYPE d3d12_state_object_SetPrivateData(ID3D12StateObject *iface,
        REFGUID guid, UINT data_size, const void *data)
{
    struct d3d12_rt_state_object *state_object = rt_impl_from_ID3D12StateObject(iface);

    TRACE("iface %p, guid %s, data_size %u, data %p.\n", iface, debugstr_guid(guid), data_size, data);

    return vkd3d_set_private_data(&state_object->private_store, guid, data_size, data,
            NULL, NULL);
}

static HRESULT STDMETHODCALLTYPE d3d12_state_object_SetPrivateDataInterface(ID3D12StateObject *iface,
        REFGUID guid, const IUnknown *data)
{
    struct d3d12_rt_state_object *state_object = rt_impl_from_ID3D12StateObject(iface);

    TRACE("iface %p, guid %s, data %p.\n", iface, debugstr_guid(guid), data);

    return vkd3d_set_private_data_interface(&state_object->private_store, guid, data,
            NULL, NULL);
}

static HRESULT STDMETHODCALLTYPE d3d12_state_object_GetDevice(ID3D12StateObject *iface,
        REFIID iid, void **device)
{
    struct d3d12_rt_state_object *state_object = rt_impl_from_ID3D12StateObject(iface);

    TRACE("iface %p, iid %s, device %p.\n", iface, debugstr_guid(iid), device);

    return d3d12_device_query_interface(state_object->device, iid, device);
}

static bool vkd3d_export_is_mangled_w(const WCHAR *name)
{
    size_t i;
    bool seen_q = false;

    if (!name)
        return false;

    for (i = 0; name[i] != 0; i++)
    {
        if (!seen_q)
        {
            if (name[i] == '?')
                seen_q = true;
        }
        else if (name[i] == '@')
        {
            return true;
        }
    }

    return false;
}

static const WCHAR *vkd3d_export_find_hitgroup_subtype(const WCHAR *export_name, size_t len)
{
    static const WCHAR suffix_intersection[] = u"::intersection";
    static const WCHAR suffix_anyhit[] = u"::anyhit";
    static const WCHAR suffix_closesthit[] = u"::closesthit";
    const WCHAR *suffixes[3] = { suffix_intersection, suffix_anyhit, suffix_closesthit };
    size_t i;

    for (i = 0; i < ARRAY_SIZE(suffixes); i++)
    {
        size_t slen = vkd3d_wcslen(suffixes[i]);
        if (len >= slen && vkd3d_export_strequal(export_name + (len - slen), suffixes[i]))
            return export_name + (len - slen);
    }

    return NULL;
}

static uint32_t d3d12_state_object_get_export_index(struct d3d12_rt_state_object *object,
        const WCHAR *export_name, const WCHAR **out_subtype)
{
    const WCHAR *subtype = NULL;
    size_t i, full_len, n;

    if (!export_name)
        return UINT32_MAX;

    full_len = vkd3d_wcslen(export_name);

    /* Try exact full-name match first so namespaced exports (e.g. NS::Func) are never split. */
    for (i = 0; i < object->exports_count; i++)
    {
        if (vkd3d_export_strequal_substr(export_name, full_len, object->exports[i].mangled_export) ||
                vkd3d_export_strequal_substr(export_name, full_len, object->exports[i].plain_export))
        {
            *out_subtype = NULL;
            return i;
        }
    }

    /* Fall back to hitgroup::{closesthit,anyhit,intersection} suffix lookup. */
    subtype = vkd3d_export_find_hitgroup_subtype(export_name, full_len);
    if (!subtype)
        return UINT32_MAX;

    n = (size_t)(subtype - export_name);
    for (i = 0; i < object->exports_count; i++)
    {
        if (vkd3d_export_strequal_substr(export_name, n, object->exports[i].mangled_export) ||
                vkd3d_export_strequal_substr(export_name, n, object->exports[i].plain_export))
        {
            *out_subtype = subtype;
            return i;
        }
    }

    return UINT32_MAX;
}

static void * STDMETHODCALLTYPE d3d12_state_object_properties_GetShaderIdentifier(d3d12_state_object_properties_iface *iface,
        LPCWSTR export_name)
{
    struct d3d12_rt_state_object *object = impl_from_ID3D12StateObjectProperties(iface);
    struct d3d12_rt_state_object_identifier *export;
    const WCHAR *subtype = NULL;
    uint32_t index;

    RT_TRACE("iface %p, export_name %s.\n", iface, debugstr_w(export_name));

    if (object->type == D3D12_STATE_OBJECT_TYPE_COLLECTION &&
            !object->device->device_info.pipeline_library_group_handles_features.pipelineLibraryGroupHandles)
    {
        FIXME("Cannot query identifiers from COLLECTIONs.\n");
        return NULL;
    }

    index = d3d12_state_object_get_export_index(object, export_name, &subtype);

    /* Cannot query shader identifier for non-group names. */
    if (!subtype && index != UINT32_MAX)
    {
        export = &object->exports[index];
        /* Need to return the parent SBT pointer if it exists */
        while (export->inherited_collection_index >= 0)
        {
            RT_TRACE("  chaining into collection %d.\n", export->inherited_collection_index);
            object = object->collections[export->inherited_collection_index];
            export = &object->exports[export->inherited_collection_export_index];
        }
        RT_TRACE("  identifier { %016"PRIx64", %016"PRIx64", %016"PRIx64", %016"PRIx64 " }\n",
                *(const uint64_t*)(export->identifier + 0), *(const uint64_t*)(export->identifier + 8),
                *(const uint64_t*)(export->identifier + 16), *(const uint64_t*)(export->identifier + 24));
        return export->identifier;
    }
    else
    {
        ERR("Could not find entry point.\n");
        return NULL;
    }
}

static UINT64 STDMETHODCALLTYPE d3d12_state_object_properties_GetShaderStackSize(d3d12_state_object_properties_iface *iface,
        LPCWSTR export_name)
{
    struct d3d12_rt_state_object *object = impl_from_ID3D12StateObjectProperties(iface);
    const WCHAR *subtype = NULL;
    uint32_t index;

    TRACE("iface %p, export_name %p!\n", iface, export_name);

    index = d3d12_state_object_get_export_index(object, export_name, &subtype);
    if (index == UINT32_MAX)
        return UINT32_MAX;

    if (subtype)
    {
        if (vkd3d_export_strequal(subtype, u"::intersection"))
            return object->exports[index].stack_size_intersection;
        else if (vkd3d_export_strequal(subtype, u"::anyhit"))
            return object->exports[index].stack_size_any;
        else if (vkd3d_export_strequal(subtype, u"::closesthit"))
            return object->exports[index].stack_size_closest;
        else
            return UINT32_MAX;
    }
    else
    {
        return object->exports[index].stack_size_general;
    }
}

static UINT64 STDMETHODCALLTYPE d3d12_state_object_properties_GetPipelineStackSize(d3d12_state_object_properties_iface *iface)
{
    struct d3d12_rt_state_object *object = impl_from_ID3D12StateObjectProperties(iface);
    TRACE("iface %p\n", iface);
    return object->pipeline_stack_size;
}

static void STDMETHODCALLTYPE d3d12_state_object_properties_SetPipelineStackSize(d3d12_state_object_properties_iface *iface,
        UINT64 stack_size_in_bytes)
{
    struct d3d12_rt_state_object *object = impl_from_ID3D12StateObjectProperties(iface);
    TRACE("iface %p, stack_size_in_bytes %llu!\n", iface, (unsigned long long)stack_size_in_bytes);

    /* This behavior seems to match what I'm seeing on NV Windows driver. */
    object->pipeline_stack_size = stack_size_in_bytes;
}

static D3D12_PROGRAM_IDENTIFIER * STDMETHODCALLTYPE d3d12_state_object_properties_GetProgramIdentifier(
        d3d12_state_object_properties_iface *iface,
        D3D12_PROGRAM_IDENTIFIER *ret,
        LPCWSTR pProgramName)
{
    TRACE("iface %p, ret %p, pProgramName %s!\n", iface, ret, debugstr_w(pProgramName));
    memset(ret, 0, sizeof(*ret));
    return ret;
}

static CONST_VTBL struct ID3D12StateObjectVtbl d3d12_state_object_vtbl =
{
    /* IUnknown methods */
    d3d12_state_object_QueryInterface,
    d3d12_state_object_AddRef,
    d3d12_state_object_Release,
    /* ID3D12Object methods */
    d3d12_state_object_GetPrivateData,
    d3d12_state_object_SetPrivateData,
    d3d12_state_object_SetPrivateDataInterface,
    (void *)d3d12_object_SetName,
    /* ID3D12DeviceChild methods */
    d3d12_state_object_GetDevice,
};

static CONST_VTBL struct ID3D12StateObjectProperties1Vtbl d3d12_state_object_properties_vtbl =
{
    /* IUnknown methods */
    d3d12_state_object_properties_QueryInterface,
    d3d12_state_object_properties_AddRef,
    d3d12_state_object_properties_Release,
    /* ID3D12StateObjectProperties methods */
    d3d12_state_object_properties_GetShaderIdentifier,
    d3d12_state_object_properties_GetShaderStackSize,
    d3d12_state_object_properties_GetPipelineStackSize,
    d3d12_state_object_properties_SetPipelineStackSize,
    /* ID3D12StateObjectProperties1 methods */
    d3d12_state_object_properties_GetProgramIdentifier,
};

struct d3d12_state_object_collection
{
    struct d3d12_rt_state_object *object;
    unsigned int num_exports;
    const D3D12_EXPORT_DESC *exports;
    bool deduplicate_existing_exports;
};

struct d3d12_rt_state_object_pipeline_data
{
    /* Map 1:1 with VkShaderModule. */
    struct vkd3d_shader_library_entry_point *entry_points;
    size_t entry_points_size;
    size_t entry_points_count;

    struct vkd3d_shader_library_subobject *subobjects;
    size_t subobjects_size;
    size_t subobjects_count;

    struct d3d12_root_signature **subobject_root_signatures;
    size_t subobject_root_signatures_size;
    size_t subobject_root_signatures_count;

    /* Resolve these to group + export name later. */
    const struct D3D12_HIT_GROUP_DESC **hit_groups;
    size_t hit_groups_size;
    size_t hit_groups_count;

    /* Used to finalize compilation later. */
    const struct D3D12_DXIL_LIBRARY_DESC **dxil_libraries;
    size_t dxil_libraries_size;
    size_t dxil_libraries_count;

    /* Maps 1:1 to groups. */
    struct d3d12_rt_state_object_identifier *exports;
    size_t exports_size;
    size_t exports_count;

    /* Each group in Vulkan is either a generic group or hit group. */
    VkRayTracingShaderGroupCreateInfoKHR *groups;
    size_t groups_size;
    size_t groups_count;

    struct d3d12_state_object_association *associations;
    size_t associations_size;
    size_t associations_count;

    VkPipelineShaderStageCreateInfo *stages;
    size_t stages_size;
    size_t stages_count;

    void **scratch_allocs;
    size_t scratch_allocs_size;
    size_t scratch_allocs_count;

    D3D12_HIT_GROUP_DESC **renamed_hit_groups;
    size_t renamed_hit_groups_size;
    size_t renamed_hit_groups_count;

    struct d3d12_state_object_collection *collections;
    size_t collections_size;
    size_t collections_count;

    VkPipeline *vk_libraries;
    size_t vk_libraries_size;
    size_t vk_libraries_count;

    struct vkd3d_shader_spec_info *spec_info_buffer;

    /* Imported deferred payloads can survive another deferral. Keep their
     * collection owners until the final data cleanup, not just compilation. */
    struct d3d12_rt_state_object **deferred_collections;
    size_t deferred_collections_size;
    size_t deferred_collections_count;
    bool has_deep_duplication;

    /* amdgpu-wddm fork (BD-231): a COLLECTION with ALLOW_LOCAL_DEPENDENCIES_ON_EXTERNAL_DEFINITIONS compiles
     * every export it can and defers only the entry points whose DXIL conversion fails, as native drivers do
     * (DXR spec, GetShaderIdentifier: only a shader with unresolved references answers nullptr). */
    bool defer_failed_entries;
    size_t deferred_entries_count;

    /* BD-497: Immutable refcounted DXIL bytecode buffers and exported non-shader helper functions. */
    struct d3d12_rt_dxil_blob **helper_blobs;
    size_t helper_blobs_size;
    size_t helper_blobs_count;

    struct d3d12_rt_helper_function *helper_functions;
    size_t helper_functions_size;
    size_t helper_functions_count;

    /* Parent pointer table for private deferred-collection helper scopes (index 0 = public root). */
    unsigned int *helper_scope_parents;
    size_t helper_scope_size;
    size_t helper_scope_count;

    /* BD-497: Compiled non-global entry points inherited from linked collections, with stage_index
     * already offset into this object's pipeline library. */
    struct vkd3d_shader_library_entry_point *inherited_entry_points;
    size_t inherited_entry_points_size;
    size_t inherited_entry_points_count;

    /* BD-497: Imported collection records (direct and transitive full imports) for deduplicating
     * identical EXISTING_COLLECTION subobjects, notably across AddToStateObject(). */
    struct d3d12_rt_imported_collection *imported_collections;
    size_t imported_collections_size;
    size_t imported_collections_count;
};

static void d3d12_state_object_pipeline_data_cleanup_modules(struct d3d12_rt_state_object_pipeline_data *data,
        struct d3d12_device *device)
{
    unsigned int i;
    for (i = 0; i < data->stages_count; i++)
    {
        const struct vkd3d_vk_device_procs *vk_procs = &device->vk_procs;
        VK_CALL(vkDestroyShaderModule(device->vk_device, data->stages[i].module, NULL));
    }
    data->stages_count = 0;

    for (i = 0; i < data->scratch_allocs_count; i++)
        vkd3d_free(data->scratch_allocs[i]);
    data->scratch_allocs_count = 0;
}

static void d3d12_state_object_pipeline_data_cleanup_compile_temporaries(struct d3d12_rt_state_object_pipeline_data *data,
        struct d3d12_device *device)
{
    unsigned int i;

    for (i = 0; i < data->subobject_root_signatures_count; i++)
        d3d12_root_signature_dec_ref(data->subobject_root_signatures[i]);
    vkd3d_free(data->subobject_root_signatures);
    data->subobject_root_signatures = NULL;
    data->subobject_root_signatures_count = 0;
    data->subobject_root_signatures_size = 0;

    for (i = 0; i < data->exports_count; i++)
    {
        vkd3d_free(data->exports[i].mangled_export);
        vkd3d_free(data->exports[i].plain_export);
    }
    vkd3d_free(data->exports);
    data->exports = NULL;
    data->exports_count = 0;
    data->exports_size = 0;

    vkd3d_free(data->groups);
    data->groups = NULL;
    data->groups_count = 0;
    data->groups_size = 0;

    d3d12_state_object_pipeline_data_cleanup_modules(data, device);
    vkd3d_free(data->stages);
    data->stages = 0;
    data->stages_count = 0;
    data->stages_size = 0;

    vkd3d_free(data->scratch_allocs);
    data->scratch_allocs = NULL;
    data->scratch_allocs_size = 0;

    for (i = 0; i < data->renamed_hit_groups_count; i++)
        vkd3d_free(data->renamed_hit_groups[i]);
    vkd3d_free(data->renamed_hit_groups);
    data->renamed_hit_groups = NULL;
    data->renamed_hit_groups_count = 0;
    data->renamed_hit_groups_size = 0;

    vkd3d_free(data->collections);
    data->collections = NULL;
    data->collections_count = 0;
    data->collections_size = 0;

    vkd3d_free(data->vk_libraries);
    data->vk_libraries = NULL;
    data->vk_libraries_count = 0;
    data->vk_libraries_size = 0;

    vkd3d_free(data->spec_info_buffer);
    data->spec_info_buffer = NULL;

    vkd3d_shader_dxil_free_library_entry_points(data->inherited_entry_points, data->inherited_entry_points_count);
    data->inherited_entry_points = NULL;
    data->inherited_entry_points_size = 0;
    data->inherited_entry_points_count = 0;
}

static void d3d12_state_object_pipeline_data_cleanup(struct d3d12_rt_state_object_pipeline_data *data,
        struct d3d12_device *device)
{
    unsigned int i;

    vkd3d_shader_dxil_free_library_entry_points(data->entry_points, data->entry_points_count);
    vkd3d_shader_dxil_free_library_subobjects(data->subobjects, data->subobjects_count);

    if (data->has_deep_duplication)
    {
        /* TODO: Should consider a linear allocator here so we can just yoink,
         * but only one known game hits this case, so ... eh. */
        for (i = 0; i < data->hit_groups_count; i++)
        {
            vkd3d_free((void*)data->hit_groups[i]->AnyHitShaderImport);
            vkd3d_free((void*)data->hit_groups[i]->ClosestHitShaderImport);
            vkd3d_free((void*)data->hit_groups[i]->IntersectionShaderImport);
            vkd3d_free((void*)data->hit_groups[i]->HitGroupExport);
            vkd3d_free((void*)data->hit_groups[i]);
        }

        for (i = 0; i < data->dxil_libraries_count; i++)
        {
            vkd3d_free((void*)data->dxil_libraries[i]->DXILLibrary.pShaderBytecode);
            vkd3d_free((void*)data->dxil_libraries[i]);
        }
    }
    vkd3d_free((void*)data->hit_groups);
    vkd3d_free((void*)data->dxil_libraries);

    for (i = 0; i < data->associations_count; i++)
    {
        if ((data->associations[i].kind == VKD3D_SHADER_SUBOBJECT_KIND_GLOBAL_ROOT_SIGNATURE ||
                data->associations[i].kind == VKD3D_SHADER_SUBOBJECT_KIND_LOCAL_ROOT_SIGNATURE) &&
                data->associations[i].root_signature)
        {
            d3d12_root_signature_dec_ref(data->associations[i].root_signature);
        }

        if (data->has_deep_duplication)
            vkd3d_free((void*)data->associations[i].export);
    }

    vkd3d_free(data->associations);

    d3d12_state_object_pipeline_data_cleanup_compile_temporaries(data, device);
    for (i = 0; i < data->deferred_collections_count; i++)
        d3d12_state_object_dec_ref(data->deferred_collections[i]);
    vkd3d_free(data->deferred_collections);
    data->deferred_collections = NULL;
    data->deferred_collections_size = data->deferred_collections_count = 0;

    d3d12_rt_free_helpers(data->helper_blobs, data->helper_blobs_count,
            data->helper_functions, data->helper_functions_count);
    data->helper_blobs = NULL;
    data->helper_blobs_size = data->helper_blobs_count = 0;
    data->helper_functions = NULL;
    data->helper_functions_size = data->helper_functions_count = 0;
    vkd3d_free(data->helper_scope_parents);
    data->helper_scope_parents = NULL;
    data->helper_scope_size = data->helper_scope_count = 0;

    d3d12_rt_free_imported_collections(data->imported_collections, data->imported_collections_count);
    data->imported_collections = NULL;
    data->imported_collections_size = data->imported_collections_count = 0;
}

static bool d3d12_rt_optional_export_equal(const WCHAR *a, const WCHAR *b)
{
    if (!a && !b)
        return true;
    if (!a || !b)
        return false;
    return vkd3d_export_strequal(a, b);
}

static struct d3d12_rt_dxil_blob *d3d12_state_object_pipeline_data_intern_helper_blob(
        struct d3d12_rt_state_object_pipeline_data *data,
        struct d3d12_rt_dxil_blob *existing_blob,
        const void *code, size_t size)
{
    struct d3d12_rt_dxil_blob *blob = NULL;
    struct vkd3d_shader_code shader_code;
    vkd3d_shader_hash_t hash;
    size_t i;

    if (existing_blob)
    {
        code = existing_blob->code;
        size = existing_blob->size;
        hash = existing_blob->hash;
    }
    else
    {
        if (!code || !size)
            return NULL;
        memset(&shader_code, 0, sizeof(shader_code));
        shader_code.code = code;
        shader_code.size = size;
        hash = vkd3d_shader_hash(&shader_code);
    }

    for (i = 0; i < data->helper_blobs_count; i++)
    {
        struct d3d12_rt_dxil_blob *cur = data->helper_blobs[i];
        if (cur == existing_blob ||
                (cur->size == size && cur->hash == hash && memcmp(cur->code, code, size) == 0))
            return cur;
    }

    if (!vkd3d_array_reserve((void **)&data->helper_blobs, &data->helper_blobs_size,
            data->helper_blobs_count + 1, sizeof(*data->helper_blobs)))
        return NULL;

    if (existing_blob)
    {
        blob = existing_blob;
        d3d12_rt_dxil_blob_inc_ref(blob);
    }
    else
    {
        blob = d3d12_rt_dxil_blob_create(code, size);
        if (!blob)
            return NULL;
    }

    data->helper_blobs[data->helper_blobs_count++] = blob;
    return blob;
}

static HRESULT d3d12_state_object_pipeline_data_alloc_helper_scopes(
        struct d3d12_rt_state_object_pipeline_data *data,
        const struct d3d12_rt_state_object *collection,
        unsigned int *out_base_scope)
{
    size_t sub_count = collection->helper_scope_count > 1 ? collection->helper_scope_count : 1;
    unsigned int base_scope;
    size_t k;

    if (data->helper_scope_count == 0)
    {
        if (!vkd3d_array_reserve((void **)&data->helper_scope_parents, &data->helper_scope_size,
                1, sizeof(*data->helper_scope_parents)))
            return E_OUTOFMEMORY;
        data->helper_scope_parents[0] = 0;
        data->helper_scope_count = 1;
    }

    if (!vkd3d_array_reserve((void **)&data->helper_scope_parents, &data->helper_scope_size,
            data->helper_scope_count + sub_count, sizeof(*data->helper_scope_parents)))
        return E_OUTOFMEMORY;

    base_scope = (unsigned int)data->helper_scope_count;
    data->helper_scope_parents[base_scope] = 0;
    for (k = 1; k < sub_count; k++)
    {
        unsigned int parent_in_coll = collection->helper_scope_parents[k];
        data->helper_scope_parents[base_scope + k] =
                parent_in_coll < sub_count ? base_scope + parent_in_coll : base_scope;
    }
    data->helper_scope_count += sub_count;
    *out_base_scope = base_scope;
    return S_OK;
}

static HRESULT d3d12_state_object_pipeline_data_add_helper_function(
        struct d3d12_rt_state_object_pipeline_data *data,
        struct d3d12_rt_dxil_blob *blob,
        const char *real_name,
        const WCHAR *mangled_export,
        const WCHAR *plain_export,
        unsigned int helper_scope_id)
{
    struct d3d12_rt_dxil_blob *interned;
    struct d3d12_rt_helper_function hf;
    size_t i;

    if (!blob || !real_name || !real_name[0])
        return S_OK;

    if (!(interned = d3d12_state_object_pipeline_data_intern_helper_blob(data, blob, NULL, 0)))
        return E_OUTOFMEMORY;

    /* Deduplicate identical helper registrations within the same visibility scope
     * (e.g. diamond MakeSharedCollection graphs). */
    for (i = 0; i < data->helper_functions_count; i++)
    {
        struct d3d12_rt_helper_function *cur = &data->helper_functions[i];
        if (cur->helper_scope_id == helper_scope_id &&
                d3d12_rt_dxil_blobs_equal(cur->blob, interned) &&
                strcmp(cur->real_name, real_name) == 0 &&
                d3d12_rt_optional_export_equal(cur->mangled_export, mangled_export) &&
                d3d12_rt_optional_export_equal(cur->plain_export, plain_export))
            return S_OK;
    }

    if (!vkd3d_array_reserve((void **)&data->helper_functions, &data->helper_functions_size,
            data->helper_functions_count + 1, sizeof(*data->helper_functions)))
        return E_OUTOFMEMORY;

    memset(&hf, 0, sizeof(hf));
    hf.real_name = vkd3d_strdup(real_name);
    if (!hf.real_name)
        return E_OUTOFMEMORY;
    if (mangled_export && !(hf.mangled_export = vkd3d_wstrdup(mangled_export)))
    {
        vkd3d_free(hf.real_name);
        return E_OUTOFMEMORY;
    }
    if (plain_export && !(hf.plain_export = vkd3d_wstrdup(plain_export)))
    {
        vkd3d_free(hf.mangled_export);
        vkd3d_free(hf.real_name);
        return E_OUTOFMEMORY;
    }

    d3d12_rt_dxil_blob_inc_ref(interned);
    hf.blob = interned;
    hf.helper_scope_id = helper_scope_id;
    data->helper_functions[data->helper_functions_count++] = hf;
    return S_OK;
}

static void d3d12_state_object_retain_helpers(struct d3d12_rt_state_object *object,
        struct d3d12_rt_state_object_pipeline_data *data)
{
    d3d12_rt_free_helpers(object->helper_blobs, object->helper_blobs_count,
            object->helper_functions, object->helper_functions_count);
    vkd3d_free(object->helper_scope_parents);

    object->helper_blobs = data->helper_blobs;
    object->helper_blobs_count = data->helper_blobs_count;
    object->helper_functions = data->helper_functions;
    object->helper_functions_count = data->helper_functions_count;
    object->helper_scope_parents = data->helper_scope_parents;
    object->helper_scope_count = data->helper_scope_count;

    data->helper_blobs = NULL;
    data->helper_blobs_size = 0;
    data->helper_blobs_count = 0;
    data->helper_functions = NULL;
    data->helper_functions_size = 0;
    data->helper_functions_count = 0;
    data->helper_scope_parents = NULL;
    data->helper_scope_size = 0;
    data->helper_scope_count = 0;
}

static bool d3d12_rt_export_is_unrenamed(const D3D12_EXPORT_DESC *exp)
{
    return !exp->ExportToRename ||
            (exp->Name && vkd3d_export_strequal(exp->Name, exp->ExportToRename));
}

static bool d3d12_rt_export_desc_equal(const D3D12_EXPORT_DESC *a, const D3D12_EXPORT_DESC *b)
{
    if (a->Flags != b->Flags || !d3d12_rt_optional_export_equal(a->Name, b->Name))
        return false;
    if (d3d12_rt_export_is_unrenamed(a) && d3d12_rt_export_is_unrenamed(b))
        return true;
    return d3d12_rt_optional_export_equal(a->ExportToRename, b->ExportToRename);
}

static bool d3d12_rt_imported_collection_covers_export(
        const struct d3d12_rt_imported_collection *rec,
        const D3D12_EXPORT_DESC *exp)
{
    unsigned int k;

    if (rec->num_exports == 0)
        return d3d12_rt_export_is_unrenamed(exp);

    for (k = 0; k < rec->num_exports; k++)
    {
        if (d3d12_rt_export_desc_equal(&rec->exports[k], exp))
            return true;
    }

    return false;
}

static bool d3d12_state_object_pipeline_data_export_is_covered(
        const struct d3d12_rt_state_object_pipeline_data *data,
        const struct d3d12_rt_state_object *collection,
        const D3D12_EXPORT_DESC *exp)
{
    size_t i;

    for (i = 0; i < data->imported_collections_count; i++)
    {
        if (data->imported_collections[i].collection == collection &&
                d3d12_rt_imported_collection_covers_export(&data->imported_collections[i], exp))
            return true;
    }

    return false;
}

static bool d3d12_state_object_pipeline_data_collection_is_covered(
        const struct d3d12_rt_state_object_pipeline_data *data,
        const struct d3d12_rt_state_object *collection,
        const D3D12_EXPORT_DESC *exports, unsigned int num_exports)
{
    size_t i;
    unsigned int j;

    if (num_exports == 0)
    {
        for (i = 0; i < data->imported_collections_count; i++)
        {
            if (data->imported_collections[i].collection == collection &&
                    data->imported_collections[i].num_exports == 0)
                return true;
        }
        return false;
    }

    for (j = 0; j < num_exports; j++)
    {
        if (!d3d12_state_object_pipeline_data_export_is_covered(data, collection, &exports[j]))
            return false;
    }

    return true;
}

static bool d3d12_state_object_pipeline_data_has_prior_subset(
        const struct d3d12_rt_state_object_pipeline_data *data,
        const struct d3d12_rt_state_object *collection)
{
    size_t i;

    for (i = 0; i < data->imported_collections_count; i++)
    {
        if (data->imported_collections[i].collection == collection &&
                data->imported_collections[i].num_exports > 0)
            return true;
    }

    return false;
}

static bool d3d12_state_object_pipeline_data_prior_subset_covers_name(
        const struct d3d12_rt_state_object_pipeline_data *data,
        size_t prior_count,
        const struct d3d12_rt_state_object *collection,
        const WCHAR *plain_name, const WCHAR *mangled_name)
{
    size_t i;
    unsigned int k;

    for (i = 0; i < prior_count; i++)
    {
        const struct d3d12_rt_imported_collection *rec = &data->imported_collections[i];
        if (rec->collection != collection || rec->num_exports == 0)
            continue;
        for (k = 0; k < rec->num_exports; k++)
        {
            if (!d3d12_rt_export_is_unrenamed(&rec->exports[k]))
                continue;
            if ((plain_name && vkd3d_export_strequal(rec->exports[k].Name, plain_name)) ||
                    (mangled_name && vkd3d_export_strequal(rec->exports[k].Name, mangled_name)))
                return true;
        }
    }

    return false;
}

static HRESULT d3d12_state_object_pipeline_data_append_imported_collection(
        struct d3d12_rt_state_object_pipeline_data *data,
        struct d3d12_rt_state_object *collection,
        const D3D12_EXPORT_DESC *exports, unsigned int num_exports,
        const D3D12_EXPORT_DESC **out_stored_exports)
{
    D3D12_EXPORT_DESC *dup_exports = NULL;
    unsigned int j;

    if (out_stored_exports)
        *out_stored_exports = NULL;

    if (num_exports)
    {
        if (!(dup_exports = vkd3d_calloc(num_exports, sizeof(*dup_exports))))
            return E_OUTOFMEMORY;

        for (j = 0; j < num_exports; j++)
        {
            dup_exports[j].Flags = exports[j].Flags;
            if (exports[j].Name && !(dup_exports[j].Name = vkd3d_wstrdup(exports[j].Name)))
                goto fail;
            if (exports[j].ExportToRename && !(dup_exports[j].ExportToRename = vkd3d_wstrdup(exports[j].ExportToRename)))
                goto fail;
        }
    }

    if (!vkd3d_array_reserve((void **)&data->imported_collections, &data->imported_collections_size,
            data->imported_collections_count + 1, sizeof(*data->imported_collections)))
        goto fail;

    d3d12_state_object_inc_ref(collection);
    data->imported_collections[data->imported_collections_count].collection = collection;
    data->imported_collections[data->imported_collections_count].exports = dup_exports;
    data->imported_collections[data->imported_collections_count].num_exports = num_exports;
    data->imported_collections_count++;

    if (out_stored_exports)
        *out_stored_exports = dup_exports;
    return S_OK;

fail:
    if (dup_exports)
    {
        for (j = 0; j < num_exports; j++)
        {
            vkd3d_free((void *)dup_exports[j].Name);
            vkd3d_free((void *)dup_exports[j].ExportToRename);
        }
        vkd3d_free(dup_exports);
    }
    return E_OUTOFMEMORY;
}

static HRESULT d3d12_state_object_pipeline_data_record_imported_collection(
        struct d3d12_rt_state_object_pipeline_data *data,
        struct d3d12_rt_state_object *collection,
        const D3D12_EXPORT_DESC *exports, unsigned int num_exports,
        const D3D12_EXPORT_DESC **out_stored_exports)
{
    HRESULT hr;
    size_t i;

    if (FAILED(hr = d3d12_state_object_pipeline_data_append_imported_collection(data,
            collection, exports, num_exports, out_stored_exports)))
        return hr;

    /* A full import (NumExports == 0, including parent in AddToStateObject) transitively carries all
     * collections whose contents this collection actually contributes to the containing object. */
    if (num_exports == 0)
    {
        bool links_library = !collection->deferred_data || collection->exports_count > 0;

        for (i = 0; i < collection->imported_collections_count; i++)
        {
            const struct d3d12_rt_imported_collection *sub = &collection->imported_collections[i];
            if (!links_library && (sub->collection->exports_count > 0 ||
                    (!sub->collection->deferred_data && sub->collection->pipelines_count > 0)))
                continue;
            if (d3d12_state_object_pipeline_data_collection_is_covered(data,
                    sub->collection, sub->exports, sub->num_exports))
                continue;
            if (FAILED(hr = d3d12_state_object_pipeline_data_append_imported_collection(data,
                    sub->collection, sub->exports, sub->num_exports, NULL)))
                return hr;
        }
    }

    return S_OK;
}

static void d3d12_state_object_retain_imported_collections(struct d3d12_rt_state_object *object,
        struct d3d12_rt_state_object_pipeline_data *data)
{
    d3d12_rt_free_imported_collections(object->imported_collections, object->imported_collections_count);

    object->imported_collections = data->imported_collections;
    object->imported_collections_count = data->imported_collections_count;

    data->imported_collections = NULL;
    data->imported_collections_size = 0;
    data->imported_collections_count = 0;
}

static void *dup_memory(const void *data, size_t size)
{
    /* TODO: Should consider a linear allocator here so we can just yoink,
     * but only one known game hits this case, so ... eh. */
    void *new_data = vkd3d_malloc(size);
    if (new_data)
        memcpy(new_data, data, size);
    return new_data;
}

static struct d3d12_rt_state_object_pipeline_data *d3d12_state_object_pipeline_data_defer(
        struct d3d12_rt_state_object_pipeline_data *old_data,
        struct d3d12_device *device)
{
    struct d3d12_rt_state_object_pipeline_data *data;
    const D3D12_HIT_GROUP_DESC **hit_groups;
    const D3D12_DXIL_LIBRARY_DESC **dxil_libraries;
    struct d3d12_state_object_association *associations;
    unsigned int i;

    /* Build only owned copies until every allocation succeeds. The old arrays
     * remain intact on failure, so the caller can use its normal cleanup. */
    assert(!old_data->has_deep_duplication);
    if (!(data = vkd3d_calloc(1, sizeof(*data))))
        return NULL;
    data->has_deep_duplication = true;
    if (old_data->hit_groups_count && !(data->hit_groups = vkd3d_calloc(
            old_data->hit_groups_count, sizeof(*data->hit_groups))))
        goto fail;
    if (old_data->dxil_libraries_count && !(data->dxil_libraries = vkd3d_calloc(
            old_data->dxil_libraries_count, sizeof(*data->dxil_libraries))))
        goto fail;
    if (old_data->associations_count && !(data->associations = vkd3d_calloc(
            old_data->associations_count, sizeof(*data->associations))))
        goto fail;

    for (i = 0; i < old_data->hit_groups_count; i++)
    {
        const D3D12_HIT_GROUP_DESC *src = old_data->hit_groups[i];
        D3D12_HIT_GROUP_DESC *dst;
        if (!(dst = vkd3d_calloc(1, sizeof(*dst))))
            goto fail;
        data->hit_groups[data->hit_groups_count++] = dst;
        dst->Type = src->Type;
        if (src->HitGroupExport && !(dst->HitGroupExport = vkd3d_wstrdup(src->HitGroupExport)))
            goto fail;
        if (src->AnyHitShaderImport && !(dst->AnyHitShaderImport = vkd3d_wstrdup(src->AnyHitShaderImport)))
            goto fail;
        if (src->ClosestHitShaderImport && !(dst->ClosestHitShaderImport = vkd3d_wstrdup(src->ClosestHitShaderImport)))
            goto fail;
        if (src->IntersectionShaderImport && !(dst->IntersectionShaderImport = vkd3d_wstrdup(src->IntersectionShaderImport)))
            goto fail;
    }
    for (i = 0; i < old_data->dxil_libraries_count; i++)
    {
        const D3D12_DXIL_LIBRARY_DESC *src = old_data->dxil_libraries[i];
        D3D12_DXIL_LIBRARY_DESC *dst;
        if (!(dst = vkd3d_calloc(1, sizeof(*dst))))
            goto fail;
        data->dxil_libraries[data->dxil_libraries_count++] = dst;
        dst->DXILLibrary.BytecodeLength = src->DXILLibrary.BytecodeLength;
        if (src->DXILLibrary.BytecodeLength && !(dst->DXILLibrary.pShaderBytecode =
                dup_memory(src->DXILLibrary.pShaderBytecode, src->DXILLibrary.BytecodeLength)))
            goto fail;
        /* Entry points and RDAT subobjects have already been parsed. */
    }
    for (i = 0; i < old_data->associations_count; i++)
    {
        struct d3d12_state_object_association *dst = &data->associations[i];
        *dst = old_data->associations[i];
        dst->export = NULL;
        if (dst->kind == VKD3D_SHADER_SUBOBJECT_KIND_GLOBAL_ROOT_SIGNATURE ||
                dst->kind == VKD3D_SHADER_SUBOBJECT_KIND_LOCAL_ROOT_SIGNATURE)
            dst->root_signature = NULL; /* reference transfers only on success */
        ++data->associations_count;
        if (old_data->associations[i].export && !(dst->export = vkd3d_wstrdup(old_data->associations[i].export)))
            goto fail;
    }

    /* Commit: transfer all other allocations and root references exactly once. */
    hit_groups = data->hit_groups;
    dxil_libraries = data->dxil_libraries;
    associations = data->associations;
    for (i = 0; i < old_data->associations_count; i++)
        if (associations[i].kind == VKD3D_SHADER_SUBOBJECT_KIND_GLOBAL_ROOT_SIGNATURE ||
                associations[i].kind == VKD3D_SHADER_SUBOBJECT_KIND_LOCAL_ROOT_SIGNATURE)
            associations[i].root_signature = old_data->associations[i].root_signature;
    *data = *old_data;
    vkd3d_free(data->hit_groups);
    vkd3d_free(data->dxil_libraries);
    vkd3d_free(data->associations);
    data->hit_groups = hit_groups;
    data->hit_groups_size = data->hit_groups_count;
    data->dxil_libraries = dxil_libraries;
    data->dxil_libraries_size = data->dxil_libraries_count;
    data->associations = associations;
    data->associations_size = data->associations_count;
    data->has_deep_duplication = true;
    memset(old_data, 0, sizeof(*old_data));
    d3d12_state_object_pipeline_data_cleanup_compile_temporaries(data, device);
    return data;

fail:
    d3d12_state_object_pipeline_data_cleanup(data, device);
    vkd3d_free(data);
    return NULL;
}

static HRESULT d3d12_state_object_add_collection_library(
        struct d3d12_rt_state_object *collection,
        struct d3d12_rt_state_object_pipeline_data *data,
        const D3D12_EXPORT_DESC *exports, unsigned int num_exports,
        bool deduplicate_existing_exports)
{
    VKD3D_UNUSED size_t i;
    size_t new_associations;

    if (!vkd3d_array_reserve((void **)&data->collections, &data->collections_size,
            data->collections_count + 1, sizeof(*data->collections)))
        return E_OUTOFMEMORY;

    new_associations = (collection->has_pipeline_config ? 1u : 0u) +
            (collection->has_shader_config ? 1u : 0u);
    if (new_associations && !vkd3d_array_reserve((void **)&data->associations, &data->associations_size,
            data->associations_count + new_associations, sizeof(*data->associations)))
        return E_OUTOFMEMORY;

    RT_TRACE("EXISTING_COLLECTION %p (library):\n", (void *)collection);
    for (i = 0; i < collection->exports_count; i++)
    {
        if (collection->exports[i].plain_export)
            RT_TRACE("  Plain export: %s\n", debugstr_w(collection->exports[i].plain_export));
        if (collection->exports[i].mangled_export)
            RT_TRACE("  Mangled export: %s\n", debugstr_w(collection->exports[i].mangled_export));
    }

    if (collection->has_pipeline_config)
    {
        data->associations[data->associations_count].kind = VKD3D_SHADER_SUBOBJECT_KIND_RAYTRACING_PIPELINE_CONFIG1;
        data->associations[data->associations_count].pipeline_config = collection->pipeline_config;
        data->associations[data->associations_count].priority = VKD3D_ASSOCIATION_PRIORITY_INHERITED_COLLECTION;
        data->associations[data->associations_count].export = NULL;
        data->associations_count++;
    }

    if (collection->has_shader_config)
    {
        data->associations[data->associations_count].kind = VKD3D_SHADER_SUBOBJECT_KIND_RAYTRACING_SHADER_CONFIG;
        data->associations[data->associations_count].shader_config = collection->shader_config;
        data->associations[data->associations_count].priority = VKD3D_ASSOCIATION_PRIORITY_INHERITED_COLLECTION;
        data->associations[data->associations_count].export = NULL;
        data->associations_count++;
    }

    data->collections[data->collections_count].object = collection;
    data->collections[data->collections_count].num_exports = num_exports;
    data->collections[data->collections_count].exports = exports;
    data->collections[data->collections_count].deduplicate_existing_exports = deduplicate_existing_exports;

    data->collections_count += 1;
    return S_OK;
}

static bool vkd3d_stage_is_global_group(VkShaderStageFlagBits stage);

/* amdgpu-wddm fork (BD-231): whether a partially compiled COLLECTION has a compiled export of this name. */
static bool d3d12_state_object_has_compiled_export(struct d3d12_rt_state_object *compiled, const WCHAR *name)
{
    const WCHAR *subtype = NULL;

    return compiled && name && d3d12_state_object_get_export_index(compiled, name, &subtype) != UINT32_MAX && !subtype;
}

/* amdgpu-wddm fork (BD-231/BD-497): whether an entry point of a partially compiled COLLECTION has to be compiled from
 * source by the containing object. A ray generation, miss or callable shader has to when the collection did not compile
 * it. A hit group stage has to when a hit group that the collection did not compile imports it, or when the collection
 * allows external dependencies on local definitions and did not compile that stage into its pipeline library. */
static bool d3d12_state_object_deferred_entry_is_needed(struct d3d12_rt_state_object *compiled,
        const struct d3d12_rt_state_object_pipeline_data *deferred,
        const struct vkd3d_shader_library_entry_point *entry)
{
    const D3D12_HIT_GROUP_DESC *hit_group;
    size_t i;

    if (!compiled)
        return true;

    if (vkd3d_stage_is_global_group(entry->stage))
    {
        return !d3d12_state_object_has_compiled_export(compiled, entry->plain_entry_point) &&
                !d3d12_state_object_has_compiled_export(compiled, entry->mangled_entry_point);
    }

    if ((compiled->flags & D3D12_STATE_OBJECT_FLAG_ALLOW_EXTERNAL_DEPENDENCIES_ON_LOCAL_DEFINITIONS) &&
            (entry->stage_index == UINT32_MAX || entry->pipeline_variant_index == UINT32_MAX))
        return true;

    for (i = 0; i < deferred->hit_groups_count; i++)
    {
        hit_group = deferred->hit_groups[i];
        if (d3d12_state_object_has_compiled_export(compiled, hit_group->HitGroupExport))
            continue;
        if (vkd3d_export_equal(hit_group->ClosestHitShaderImport, entry) ||
                vkd3d_export_equal(hit_group->AnyHitShaderImport, entry) ||
                vkd3d_export_equal(hit_group->IntersectionShaderImport, entry))
            return true;
    }

    return false;
}

static HRESULT d3d12_state_object_append_deferred_entry_point(
        const struct d3d12_rt_state_object_pipeline_data *deferred,
        struct d3d12_rt_state_object_pipeline_data *data,
        const struct vkd3d_shader_library_entry_point *entry,
        const D3D12_EXPORT_DESC *export_desc,
        unsigned int deferred_base_scope)
{
    struct vkd3d_shader_library_entry_point *dup_entry;

    if (!vkd3d_array_reserve((void **)&data->entry_points, &data->entry_points_size,
            data->entry_points_count + 1, sizeof(*data->entry_points)))
        return E_OUTOFMEMORY;

    if (!vkd3d_array_reserve((void **)&data->dxil_libraries, &data->dxil_libraries_size,
            data->dxil_libraries_count + 1, sizeof(*data->dxil_libraries)))
        return E_OUTOFMEMORY;

    data->dxil_libraries[data->dxil_libraries_count] = deferred->dxil_libraries[entry->identifier];

    dup_entry = &data->entry_points[data->entry_points_count];
    *dup_entry = *entry;
    dup_entry->identifier = data->dxil_libraries_count;
    dup_entry->helper_scope_id = deferred_base_scope + entry->helper_scope_id;

    /* Reset these values so that they get compiled properly. They might have been clobbered
     * while attempting to compile the old COLLECTION. */
    dup_entry->pipeline_variant_index = UINT32_MAX;
    dup_entry->stage_index = UINT32_MAX;

    /* Publish only owned strings, including on partial failure. The
     * caller releases the data and its retained source collection. */
    dup_entry->real_entry_point = NULL;
    dup_entry->debug_entry_point = NULL;
    dup_entry->plain_entry_point = NULL;
    dup_entry->mangled_entry_point = NULL;
    data->dxil_libraries_count++;
    data->entry_points_count++;
    if (entry->real_entry_point && !(dup_entry->real_entry_point = vkd3d_strdup(entry->real_entry_point)))
        return E_OUTOFMEMORY;
    if (entry->debug_entry_point && !(dup_entry->debug_entry_point = vkd3d_strdup(entry->debug_entry_point)))
        return E_OUTOFMEMORY;

    if (export_desc && export_desc->ExportToRename)
    {
        if (vkd3d_export_is_mangled_w(export_desc->Name))
        {
            if (!(dup_entry->mangled_entry_point = vkd3d_wstrdup(export_desc->Name)))
                return E_OUTOFMEMORY;
        }
        else
        {
            if (!(dup_entry->plain_entry_point = vkd3d_wstrdup(export_desc->Name)))
                return E_OUTOFMEMORY;
        }
    }
    else
    {
        if (entry->plain_entry_point && !(dup_entry->plain_entry_point = vkd3d_wstrdup(entry->plain_entry_point)))
            return E_OUTOFMEMORY;
        if (entry->mangled_entry_point && !(dup_entry->mangled_entry_point = vkd3d_wstrdup(entry->mangled_entry_point)))
            return E_OUTOFMEMORY;
    }

    return S_OK;
}

static bool d3d12_state_object_deferred_export_matches(
        const struct d3d12_rt_state_object_pipeline_data *deferred,
        const WCHAR *a, const WCHAR *b)
{
    size_t k;

    if (vkd3d_export_strequal(a, b))
        return true;

    for (k = 0; k < deferred->entry_points_count; k++)
    {
        if (vkd3d_export_equal(a, &deferred->entry_points[k]) &&
                vkd3d_export_equal(b, &deferred->entry_points[k]))
            return true;
    }

    return false;
}

static bool d3d12_state_object_deferred_export_kept_unrenamed(
        const struct d3d12_rt_state_object_pipeline_data *deferred,
        const struct d3d12_rt_state_object_pipeline_data *data,
        size_t initial_hit_groups_count,
        const D3D12_EXPORT_DESC *exports, unsigned int num_exports,
        const WCHAR *export_name)
{
    size_t j, k;

    for (j = 0; j < num_exports; j++)
    {
        if (!exports[j].ExportToRename &&
                d3d12_state_object_deferred_export_matches(deferred, exports[j].Name, export_name))
            return true;
    }

    for (k = initial_hit_groups_count; k < data->hit_groups_count; k++)
    {
        const D3D12_HIT_GROUP_DESC *hit_group = data->hit_groups[k];

        if ((hit_group->ClosestHitShaderImport &&
                d3d12_state_object_deferred_export_matches(deferred, hit_group->ClosestHitShaderImport, export_name)) ||
                (hit_group->AnyHitShaderImport &&
                d3d12_state_object_deferred_export_matches(deferred, hit_group->AnyHitShaderImport, export_name)) ||
                (hit_group->IntersectionShaderImport &&
                d3d12_state_object_deferred_export_matches(deferred, hit_group->IntersectionShaderImport, export_name)))
            return true;
    }

    return false;
}

static HRESULT d3d12_state_object_retain_deferred_collection(
        struct d3d12_rt_state_object_pipeline_data *data,
        struct d3d12_rt_state_object *collection)
{
    size_t i;

    for (i = 0; i < data->deferred_collections_count; i++)
    {
        if (data->deferred_collections[i] == collection)
            return S_OK;
    }

    if (!vkd3d_array_reserve((void **)&data->deferred_collections, &data->deferred_collections_size,
            data->deferred_collections_count + 1, sizeof(*data->deferred_collections)))
        return E_OUTOFMEMORY;

    d3d12_state_object_inc_ref(collection);
    data->deferred_collections[data->deferred_collections_count++] = collection;
    return S_OK;
}

static HRESULT d3d12_state_object_import_deferred_associations(
        const struct d3d12_rt_state_object_pipeline_data *deferred,
        struct d3d12_rt_state_object_pipeline_data *data,
        size_t initial_hit_groups_count,
        const D3D12_EXPORT_DESC *exports, unsigned int num_exports)
{
    size_t i, j;

    /* We will inherit all associations. There shouldn't be any problem here since
     * adding associations do not imply more exports being made, we'll just have associations that lead nowhere.
     * However, if an association was considered non-explicit in the collection, consider it INHERITED_COLLECTION here.
     * This way, we ensure that unrelated associations that were made in the COLLECTION don't conflict with
     * any DEFAULT association in the proper RTPSO. Explicit associations only apply to
     * specific exports and should not be able to cause conflicts. */
    for (i = 0; i < deferred->associations_count; i++)
    {
        struct d3d12_state_object_association base = deferred->associations[i];
        struct d3d12_state_object_association *dup;
        bool is_explicit = base.priority == VKD3D_ASSOCIATION_PRIORITY_EXPLICIT ||
                base.priority == VKD3D_ASSOCIATION_PRIORITY_DXIL_SUBOBJECT_ASSIGNMENT_EXPLICIT;
        bool keep_original = true;

        if (!is_explicit)
            base.priority = VKD3D_ASSOCIATION_PRIORITY_INHERITED_COLLECTION;

        if (is_explicit && base.export && num_exports)
        {
            keep_original = d3d12_state_object_deferred_export_kept_unrenamed(
                    deferred, data, initial_hit_groups_count, exports, num_exports, base.export);
        }

        if (keep_original)
        {
            if (!vkd3d_array_reserve((void **)&data->associations, &data->associations_size,
                    data->associations_count + 1, sizeof(*data->associations)))
                return E_OUTOFMEMORY;

            dup = &data->associations[data->associations_count++];
            *dup = base;

            if ((dup->kind == VKD3D_SHADER_SUBOBJECT_KIND_LOCAL_ROOT_SIGNATURE ||
                    dup->kind == VKD3D_SHADER_SUBOBJECT_KIND_GLOBAL_ROOT_SIGNATURE) &&
                    dup->root_signature)
            {
                d3d12_root_signature_inc_ref(dup->root_signature);
            }
        }

        if (is_explicit && base.export && num_exports)
        {
            for (j = 0; j < num_exports; j++)
            {
                if (!exports[j].ExportToRename)
                    continue;
                if (!d3d12_state_object_deferred_export_matches(deferred, exports[j].ExportToRename, base.export))
                    continue;

                if (!vkd3d_array_reserve((void **)&data->associations, &data->associations_size,
                        data->associations_count + 1, sizeof(*data->associations)))
                    return E_OUTOFMEMORY;

                dup = &data->associations[data->associations_count++];
                *dup = base;
                dup->export = exports[j].Name;

                if ((dup->kind == VKD3D_SHADER_SUBOBJECT_KIND_LOCAL_ROOT_SIGNATURE ||
                        dup->kind == VKD3D_SHADER_SUBOBJECT_KIND_GLOBAL_ROOT_SIGNATURE) &&
                        dup->root_signature)
                {
                    d3d12_root_signature_inc_ref(dup->root_signature);
                }
            }
        }
    }

    return S_OK;
}

/* compiled: NULL when the whole COLLECTION was deferred. Otherwise the collection itself, whose compiled exports
 * the caller links as a library (d3d12_state_object_add_collection); only what it did not compile is taken here. */
static HRESULT d3d12_state_object_add_collection_deferred(
        struct d3d12_rt_state_object_pipeline_data *deferred,
        struct d3d12_rt_state_object *compiled,
        struct d3d12_rt_state_object *source_collection,
        struct d3d12_rt_state_object_pipeline_data *data,
        const D3D12_EXPORT_DESC *exports, unsigned int num_exports,
        unsigned int deferred_base_scope,
        size_t prior_subset_imported_count)
{
    size_t initial_hit_groups_count = data->hit_groups_count;
    size_t i, j, k;
    HRESULT hr;

    /* Unlike with library linking, we have to only include objects that are exported,
     * since they will be considered part of the main object, and we'll have no way of "hiding"
     * unwanted exports unless we filter them here.
     * For libraries, we filter them by using data->collections[] export list. */

    for (i = 0; i < deferred->hit_groups_count; i++)
    {
        if (d3d12_state_object_has_compiled_export(compiled, deferred->hit_groups[i]->HitGroupExport))
            continue;

        if (!num_exports)
        {
            if (prior_subset_imported_count &&
                    d3d12_state_object_pipeline_data_prior_subset_covers_name(data,
                            prior_subset_imported_count, source_collection,
                            deferred->hit_groups[i]->HitGroupExport, NULL))
                continue;

            if (!vkd3d_array_reserve((void **)&data->hit_groups, &data->hit_groups_size,
                    data->hit_groups_count + 1, sizeof(*data->hit_groups)))
                return E_OUTOFMEMORY;

            data->hit_groups[data->hit_groups_count++] = deferred->hit_groups[i];
        }
        else
        {
            for (j = 0; j < num_exports; j++)
            {
                const D3D12_HIT_GROUP_DESC *hit_group = deferred->hit_groups[i];

                if (!vkd3d_export_strequal(
                        exports[j].ExportToRename ? exports[j].ExportToRename : exports[j].Name,
                        hit_group->HitGroupExport))
                    continue;

                if (exports[j].ExportToRename)
                {
                    D3D12_HIT_GROUP_DESC *renamed_hit_group;

                    if (!(renamed_hit_group = vkd3d_malloc(sizeof(*renamed_hit_group))))
                        return E_OUTOFMEMORY;

                    *renamed_hit_group = *hit_group;
                    renamed_hit_group->HitGroupExport = exports[j].Name;

                    if (!vkd3d_array_reserve((void **)&data->renamed_hit_groups, &data->renamed_hit_groups_size,
                            data->renamed_hit_groups_count + 1, sizeof(*data->renamed_hit_groups)))
                    {
                        vkd3d_free(renamed_hit_group);
                        return E_OUTOFMEMORY;
                    }

                    data->renamed_hit_groups[data->renamed_hit_groups_count++] = renamed_hit_group;
                    hit_group = renamed_hit_group;
                }

                if (!vkd3d_array_reserve((void **)&data->hit_groups, &data->hit_groups_size,
                        data->hit_groups_count + 1, sizeof(*data->hit_groups)))
                    return E_OUTOFMEMORY;

                data->hit_groups[data->hit_groups_count++] = hit_group;
            }
        }
    }

    for (i = 0; i < deferred->entry_points_count; i++)
    {
        const struct vkd3d_shader_library_entry_point *entry = &deferred->entry_points[i];

        if (!d3d12_state_object_deferred_entry_is_needed(compiled, deferred, entry))
            continue;

        if (!num_exports)
        {
            if (prior_subset_imported_count &&
                    vkd3d_stage_is_global_group(entry->stage) &&
                    d3d12_state_object_pipeline_data_prior_subset_covers_name(data,
                            prior_subset_imported_count, source_collection,
                            entry->plain_entry_point, entry->mangled_entry_point))
                continue;

            if (FAILED(hr = d3d12_state_object_append_deferred_entry_point(deferred, data, entry, NULL,
                    deferred_base_scope)))
                return hr;
        }
        else
        {
            bool matched_internal_name = false;

            for (j = 0; j < num_exports; j++)
            {
                if (!vkd3d_export_equal(
                        exports[j].ExportToRename ? exports[j].ExportToRename : exports[j].Name, entry))
                    continue;

                if (FAILED(hr = d3d12_state_object_append_deferred_entry_point(deferred, data, entry, &exports[j],
                        deferred_base_scope)))
                    return hr;

                if (!exports[j].ExportToRename || vkd3d_export_equal(exports[j].Name, entry))
                    matched_internal_name = true;
            }

            /* Keep component shaders referenced by any accepted hit group under their internal
             * collection name so the hit group compiles cleanly even when only the hit group is listed. */
            if (!matched_internal_name)
            {
                for (k = initial_hit_groups_count; k < data->hit_groups_count; k++)
                {
                    const D3D12_HIT_GROUP_DESC *hit_group = data->hit_groups[k];

                    if (vkd3d_export_equal(hit_group->ClosestHitShaderImport, entry) ||
                            vkd3d_export_equal(hit_group->AnyHitShaderImport, entry) ||
                            vkd3d_export_equal(hit_group->IntersectionShaderImport, entry))
                    {
                        if (FAILED(hr = d3d12_state_object_append_deferred_entry_point(deferred, data, entry, NULL,
                                deferred_base_scope)))
                            return hr;
                        break;
                    }
                }
            }
        }
    }

    for (i = 0; i < deferred->subobjects_count; i++)
    {
        /* Hit group subobjects from DXIL RDAT are already materialized in deferred->hit_groups. */
        if (deferred->subobjects[i].kind == VKD3D_SHADER_SUBOBJECT_KIND_HIT_GROUP)
            continue;

        if (!num_exports)
        {
            struct vkd3d_shader_library_subobject *dup;
            if (!vkd3d_array_reserve((void **)&data->subobjects, &data->subobjects_size,
                    data->subobjects_count + 1, sizeof(*data->subobjects)))
                return E_OUTOFMEMORY;

            dup = &data->subobjects[data->subobjects_count];
            *dup = deferred->subobjects[i];
            if (!(dup->name = vkd3d_wstrdup(dup->name)))
                return E_OUTOFMEMORY;
            dup->borrowed_payloads = true;
            data->subobjects_count++;
        }
        else
        {
            for (j = 0; j < num_exports; j++)
            {
                struct vkd3d_shader_library_subobject *dup;

                if (!vkd3d_export_strequal(
                        exports[j].ExportToRename ? exports[j].ExportToRename : exports[j].Name,
                        deferred->subobjects[i].name))
                    continue;

                if (!vkd3d_array_reserve((void **)&data->subobjects, &data->subobjects_size,
                        data->subobjects_count + 1, sizeof(*data->subobjects)))
                    return E_OUTOFMEMORY;

                dup = &data->subobjects[data->subobjects_count];
                *dup = deferred->subobjects[i];
                if (!(dup->name = vkd3d_wstrdup(exports[j].Name)))
                    return E_OUTOFMEMORY;
                dup->borrowed_payloads = true;
                data->subobjects_count++;
            }
        }
    }

    if (FAILED(hr = d3d12_state_object_import_deferred_associations(deferred, data,
            initial_hit_groups_count, exports, num_exports)))
        return hr;

    /* The caller retains the source collection for borrowed subobject payloads
     * and library descriptors, including when this data is deferred again. */
    return S_OK;
}

static HRESULT d3d12_state_object_import_collection_helpers(
        struct d3d12_rt_state_object *collection,
        struct d3d12_rt_state_object_pipeline_data *data,
        const D3D12_EXPORT_DESC *exports, unsigned int num_exports,
        unsigned int deferred_base_scope)
{
    bool has_deferred = deferred_base_scope != 0;
    size_t i, j;
    HRESULT hr;

    if (!collection->helper_functions_count)
        return S_OK;

    if (!num_exports)
    {
        for (i = 0; i < collection->helper_functions_count; i++)
        {
            const struct d3d12_rt_helper_function *h = &collection->helper_functions[i];
            unsigned int dst_scope;

            if (h->helper_scope_id == 0)
                dst_scope = 0;
            else if (has_deferred)
                dst_scope = deferred_base_scope + h->helper_scope_id;
            else
                continue;

            if (FAILED(hr = d3d12_state_object_pipeline_data_add_helper_function(data, h->blob,
                    h->real_name, h->mangled_export, h->plain_export, dst_scope)))
                return hr;
        }
        return S_OK;
    }

    for (i = 0; i < collection->helper_functions_count; i++)
    {
        const struct d3d12_rt_helper_function *h = &collection->helper_functions[i];
        bool exported_under_original = false;

        if (h->helper_scope_id == 0)
        {
            for (j = 0; j < num_exports; j++)
            {
                const WCHAR *src_name = exports[j].ExportToRename ? exports[j].ExportToRename : exports[j].Name;
                const WCHAR *new_mangled = NULL;
                const WCHAR *new_plain = NULL;
                WCHAR *remangled = NULL;

                if (!vkd3d_export_strequal(src_name, h->mangled_export) &&
                        !vkd3d_export_strequal(src_name, h->plain_export))
                    continue;

                if (!exports[j].ExportToRename)
                {
                    bool select_mangled_only = vkd3d_export_is_mangled_w(exports[j].Name);
                    new_plain = (!select_mangled_only && h->plain_export) ? h->plain_export : NULL;
                    new_mangled = h->mangled_export ? h->mangled_export : (select_mangled_only ? exports[j].Name : NULL);
                    exported_under_original = true;
                }
                else if (vkd3d_export_is_mangled_w(exports[j].Name))
                {
                    new_plain = NULL;
                    new_mangled = exports[j].Name;
                    if (vkd3d_export_strequal(exports[j].Name, h->mangled_export))
                        exported_under_original = true;
                }
                else
                {
                    char *name_utf8 = vkd3d_strdup_w_utf8(exports[j].Name, 0);
                    if (!name_utf8)
                        return E_OUTOFMEMORY;
                    if (!vkd3d_shader_dxil_remangle_name(h->real_name, name_utf8, &remangled))
                    {
                        vkd3d_free(name_utf8);
                        return E_OUTOFMEMORY;
                    }
                    vkd3d_free(name_utf8);
                    new_plain = exports[j].Name;
                    new_mangled = remangled;
                    if (vkd3d_export_strequal(exports[j].Name, h->plain_export))
                        exported_under_original = true;
                }

                hr = d3d12_state_object_pipeline_data_add_helper_function(data, h->blob,
                        h->real_name, new_mangled, new_plain, 0);
                vkd3d_free(remangled);
                if (FAILED(hr))
                    return hr;
            }

            /* Carry over unexported/renamed sibling helpers from filtered deferred collections under
             * this collection's private scope so its deferred shaders still link cleanly without
             * leaking to outer shaders or colliding with sibling collections/libraries. */
            if (has_deferred && !exported_under_original)
            {
                if (FAILED(hr = d3d12_state_object_pipeline_data_add_helper_function(data, h->blob,
                        h->real_name, h->mangled_export, h->plain_export, deferred_base_scope)))
                    return hr;
            }
        }
        else if (has_deferred)
        {
            if (FAILED(hr = d3d12_state_object_pipeline_data_add_helper_function(data, h->blob,
                    h->real_name, h->mangled_export, h->plain_export,
                    deferred_base_scope + h->helper_scope_id)))
                return hr;
        }
    }

    return S_OK;
}

static HRESULT d3d12_state_object_add_collection(
        struct d3d12_rt_state_object *collection,
        struct d3d12_rt_state_object_pipeline_data *data,
        const D3D12_EXPORT_DESC *exports, unsigned int num_exports)
{
    size_t prior_subset_imported_count = 0;
    unsigned int deferred_base_scope = 0;
    bool prior_subset = false;
    HRESULT hr;

    /* BD-497: D3D12 ignores duplicate identical EXISTING_COLLECTION subobjects (notably when
     * AddToStateObject re-imports a collection already present in the parent state object). */
    if (d3d12_state_object_pipeline_data_collection_is_covered(data, collection, exports, num_exports))
    {
        RT_TRACE("Skipping duplicate EXISTING_COLLECTION %p already imported with matching exports.\n",
                (void *)collection);
        if (collection->deferred_data && collection->deferred_data->associations_count)
        {
            if (FAILED(hr = d3d12_state_object_retain_deferred_collection(data, collection)))
                return hr;
            if (FAILED(hr = d3d12_state_object_import_deferred_associations(collection->deferred_data,
                    data, data->hit_groups_count, exports, num_exports)))
                return hr;
        }
        return S_OK;
    }

    if (num_exports > 0)
    {
        unsigned int uncovered = 0, j;

        for (j = 0; j < num_exports; j++)
        {
            if (!d3d12_state_object_pipeline_data_export_is_covered(data, collection, &exports[j]))
                uncovered++;
        }

        if (uncovered < num_exports)
        {
            const D3D12_EXPORT_DESC *stored_exports = NULL;
            D3D12_EXPORT_DESC *filtered;
            unsigned int dst = 0;

            if (!(filtered = vkd3d_malloc(uncovered * sizeof(*filtered))))
                return E_OUTOFMEMORY;

            for (j = 0; j < num_exports; j++)
            {
                if (!d3d12_state_object_pipeline_data_export_is_covered(data, collection, &exports[j]))
                    filtered[dst++] = exports[j];
            }

            hr = d3d12_state_object_pipeline_data_record_imported_collection(data,
                    collection, filtered, uncovered, &stored_exports);
            vkd3d_free(filtered);
            if (FAILED(hr))
                return hr;

            exports = stored_exports;
            num_exports = uncovered;
        }
        else if (FAILED(hr = d3d12_state_object_pipeline_data_record_imported_collection(data,
                collection, exports, num_exports, NULL)))
        {
            return hr;
        }
    }
    else
    {
        prior_subset = d3d12_state_object_pipeline_data_has_prior_subset(data, collection);
        if (prior_subset)
            prior_subset_imported_count = data->imported_collections_count;

        if (FAILED(hr = d3d12_state_object_pipeline_data_record_imported_collection(data,
                collection, NULL, 0, NULL)))
            return hr;
    }

    if (collection->deferred_data)
    {
        if (FAILED(hr = d3d12_state_object_pipeline_data_alloc_helper_scopes(data, collection,
                &deferred_base_scope)))
            return hr;
    }

    if (FAILED(hr = d3d12_state_object_import_collection_helpers(collection, data, exports, num_exports,
            deferred_base_scope)))
        return hr;

    if (collection->deferred_data)
    {
        if (FAILED(hr = d3d12_state_object_retain_deferred_collection(data, collection)))
            return hr;

        /* amdgpu-wddm fork (BD-231): a partially compiled COLLECTION. Its compiled exports come from its pipeline
         * library, so their shader identifiers stay the same as in the collection (pipelineLibraryGroupHandles).
         * Only the deferred entry points and hit groups are compiled from source. */
        if (collection->exports_count)
        {
            if (FAILED(hr = d3d12_state_object_add_collection_library(collection, data, exports, num_exports,
                    prior_subset)))
                return hr;
            return d3d12_state_object_add_collection_deferred(collection->deferred_data, collection,
                    collection, data, exports, num_exports, deferred_base_scope, prior_subset_imported_count);
        }

        return d3d12_state_object_add_collection_deferred(collection->deferred_data, NULL,
                collection, data, exports, num_exports, deferred_base_scope, prior_subset_imported_count);
    }
    else
        return d3d12_state_object_add_collection_library(collection, data, exports, num_exports, prior_subset);
}

static void d3d12_state_object_set_association_data(struct d3d12_state_object_association *association,
        const D3D12_STATE_SUBOBJECT *object)
{
    union
    {
        const D3D12_RAYTRACING_PIPELINE_CONFIG1 *pipeline_config1;
        const D3D12_GLOBAL_ROOT_SIGNATURE *global_root_signature;
        const D3D12_RAYTRACING_PIPELINE_CONFIG *pipeline_config;
        const D3D12_LOCAL_ROOT_SIGNATURE *local_root_signature;
        const D3D12_RAYTRACING_SHADER_CONFIG *shader_config;
    } types;

    switch (object->Type)
    {
        case D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE:
            association->kind = VKD3D_SHADER_SUBOBJECT_KIND_GLOBAL_ROOT_SIGNATURE;
            types.global_root_signature = object->pDesc;
            association->root_signature =
                    impl_from_ID3D12RootSignature(types.global_root_signature->pGlobalRootSignature);
            if (association->root_signature)
                d3d12_root_signature_inc_ref(association->root_signature);
            break;

        case D3D12_STATE_SUBOBJECT_TYPE_LOCAL_ROOT_SIGNATURE:
            association->kind = VKD3D_SHADER_SUBOBJECT_KIND_LOCAL_ROOT_SIGNATURE;
            types.local_root_signature = object->pDesc;
            association->root_signature =
                    impl_from_ID3D12RootSignature(types.local_root_signature->pLocalRootSignature);
            if (association->root_signature)
                d3d12_root_signature_inc_ref(association->root_signature);
            break;

        case D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_SHADER_CONFIG:
            association->kind = VKD3D_SHADER_SUBOBJECT_KIND_RAYTRACING_SHADER_CONFIG;
            types.shader_config = object->pDesc;
            association->shader_config = *types.shader_config;
            break;

        case D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG1:
            association->kind = VKD3D_SHADER_SUBOBJECT_KIND_RAYTRACING_PIPELINE_CONFIG1;
            types.pipeline_config1 = object->pDesc;
            association->pipeline_config = *types.pipeline_config1;
            break;

        case D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG:
            association->kind = VKD3D_SHADER_SUBOBJECT_KIND_RAYTRACING_PIPELINE_CONFIG1;
            types.pipeline_config = object->pDesc;
            association->pipeline_config.MaxTraceRecursionDepth = types.pipeline_config->MaxTraceRecursionDepth;
            association->pipeline_config.Flags = 0;
            break;

        default:
            assert(0 && "Unreachable.");
            break;
    }
}

static HRESULT d3d12_state_object_parse_subobject(struct d3d12_rt_state_object *object,
        const D3D12_STATE_SUBOBJECT *obj,
        struct d3d12_rt_state_object_pipeline_data *data,
        unsigned int association_priority)
{
    unsigned int i;
    HRESULT hr;

    switch (obj->Type)
    {
        case D3D12_STATE_SUBOBJECT_TYPE_STATE_OBJECT_CONFIG:
        {
            /* TODO: We might have to do global object assignment similar to SHADER_CONFIG / PIPELINE_CONFIG,
             * but STATE_OBJECT_CONFIG doesn't change any functionality or compatibility rules really,
             * so just append flags. */
            const uint32_t supported_flags =
                    D3D12_STATE_OBJECT_FLAG_ALLOW_LOCAL_DEPENDENCIES_ON_EXTERNAL_DEFINITIONS |
                    D3D12_STATE_OBJECT_FLAG_ALLOW_EXTERNAL_DEPENDENCIES_ON_LOCAL_DEFINITIONS |
                    D3D12_STATE_OBJECT_FLAG_ALLOW_STATE_OBJECT_ADDITIONS |
                    D3D12_STATE_OBJECT_FLAG_DEBUG_BREAK_ALWAYS_BREAK |
                    D3D12_STATE_OBJECT_FLAG_DEBUG_BREAK_FORCE_NOP;
            const D3D12_STATE_OBJECT_CONFIG *object_config = obj->pDesc;
            enum vkd3d_shader_debug_break_behavior debug_break_behavior;
            uint32_t new_flags = object->flags | object_config->Flags;

            if (new_flags & ~supported_flags)
            {
                FIXME("Object config flag #%x is not supported.\n", new_flags);
                return E_INVALIDARG;
            }
            if (!vkd3d_debug_break_behavior_from_state_object_flags(new_flags, &debug_break_behavior))
            {
                WARN("Conflicting debug break flags %#x in state object config.\n", new_flags);
                return E_INVALIDARG;
            }
            object->flags = new_flags;

            /* Need to ignore these flags on RTPSOs to avoid us doing funny things. */
            if (object->type == D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE)
            {
                object->flags &= ~(D3D12_STATE_OBJECT_FLAG_ALLOW_LOCAL_DEPENDENCIES_ON_EXTERNAL_DEFINITIONS |
                        D3D12_STATE_OBJECT_FLAG_ALLOW_EXTERNAL_DEPENDENCIES_ON_LOCAL_DEFINITIONS);
            }

            RT_TRACE("%p || STATE_OBJECT_CONFIG: #%x.\n", obj->pDesc, object_config->Flags);
            break;
        }

        case D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE:
        case D3D12_STATE_SUBOBJECT_TYPE_LOCAL_ROOT_SIGNATURE:
        {
            /* LOCAL_ROOT_SIGNATURE and GLOBAL_ROOT_SIGNATURE alias. */
            const D3D12_LOCAL_ROOT_SIGNATURE *rs = obj->pDesc;

            /* This is only chosen as default if there is nothing else.
             * Conflicting definitions seem to cause runtime to choose something
             * arbitrary. Just override the low priority default.
             * A high priority default association takes precedence if it exists. */
            vkd3d_array_reserve((void **)&data->associations, &data->associations_size,
                    data->associations_count + 1,
                    sizeof(*data->associations));

            /* Root signatures being exported to NULL takes priority as the default local RS.
             * They do however, take precedence over DXIL exported subobjects ... */
            data->associations[data->associations_count].export = NULL;
            data->associations[data->associations_count].kind =
                    obj->Type == D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE ?
                            VKD3D_SHADER_SUBOBJECT_KIND_GLOBAL_ROOT_SIGNATURE :
                            VKD3D_SHADER_SUBOBJECT_KIND_LOCAL_ROOT_SIGNATURE;
            data->associations[data->associations_count].root_signature =
                    impl_from_ID3D12RootSignature(rs->pLocalRootSignature);
            data->associations[data->associations_count].priority = association_priority;

            RT_TRACE("%p || %s (hash %016"PRIx64") (layout hash %016"PRIx64") (prio %u).\n",
                    obj->pDesc,
                    obj->Type == D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE ?
                            "GLOBAL_ROOT_SIGNATURE" : "LOCAL_ROOT_SIGNATURE",
                    data->associations[data->associations_count].root_signature ?
                            data->associations[data->associations_count].root_signature->pso_compatibility_hash : 0,
                    data->associations[data->associations_count].root_signature ?
                            data->associations[data->associations_count].root_signature->layout_compatibility_hash : 0,
                    association_priority);

            /* Hold reference in case we need to duplicate the data structure due to compile defer. */
            if (data->associations[data->associations_count].root_signature)
                d3d12_root_signature_inc_ref(data->associations[data->associations_count].root_signature);
            data->associations_count++;
            break;
        }

        case D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY:
        {
            const D3D12_DXIL_LIBRARY_DESC *lib = obj->pDesc;
            struct vkd3d_shader_library_function *parsed_funcs = NULL;
            size_t parsed_funcs_size = 0, parsed_funcs_count = 0;
            VKD3D_UNUSED size_t old_obj_count, old_count, j;
            int parse_ret;

            old_count = data->entry_points_count;
            old_obj_count = data->subobjects_count;

            parse_ret = vkd3d_shader_dxil_append_library_entry_points_and_subobjects_ex(lib, data->dxil_libraries_count,
                    &data->entry_points, &data->entry_points_size,
                    &data->entry_points_count,
                    &data->subobjects, &data->subobjects_size,
                    &data->subobjects_count,
                    &parsed_funcs, &parsed_funcs_size,
                    &parsed_funcs_count);
            if (parse_ret != VKD3D_OK)
            {
                vkd3d_shader_dxil_free_library_functions(parsed_funcs, parsed_funcs_count);
                ERR("Failed to parse DXIL library.\n");
                return parse_ret == VKD3D_ERROR_OUT_OF_MEMORY ? E_OUTOFMEMORY : E_INVALIDARG;
            }

            if (parsed_funcs_count)
            {
                struct d3d12_rt_dxil_blob *blob = d3d12_state_object_pipeline_data_intern_helper_blob(data, NULL,
                        lib->DXILLibrary.pShaderBytecode, lib->DXILLibrary.BytecodeLength);
                if (!blob)
                {
                    vkd3d_shader_dxil_free_library_functions(parsed_funcs, parsed_funcs_count);
                    return E_OUTOFMEMORY;
                }

                for (j = 0; j < parsed_funcs_count; j++)
                {
                    hr = d3d12_state_object_pipeline_data_add_helper_function(data, blob,
                            parsed_funcs[j].real_name,
                            parsed_funcs[j].mangled_export,
                            parsed_funcs[j].plain_export, 0);
                    if (FAILED(hr))
                    {
                        vkd3d_shader_dxil_free_library_functions(parsed_funcs, parsed_funcs_count);
                        return hr;
                    }
                }
                vkd3d_shader_dxil_free_library_functions(parsed_funcs, parsed_funcs_count);
            }

            if (!vkd3d_array_reserve((void**)&data->dxil_libraries, &data->dxil_libraries_size,
                    data->dxil_libraries_count + 1, sizeof(*data->dxil_libraries)))
                return E_OUTOFMEMORY;
            data->dxil_libraries[data->dxil_libraries_count++] = lib;

            RT_TRACE("Adding DXIL library:\n");
            for (j = old_count; j < data->entry_points_count; j++)
            {
                RT_TRACE("  Entry point: %s (%s) (stage #%x).\n",
                        data->entry_points[j].real_entry_point,
                        data->entry_points[j].debug_entry_point,
                        data->entry_points[j].stage);
            }

            for (j = old_obj_count; j < data->subobjects_count; j++)
                RT_TRACE("  RDAT subobject: %s (type #%x).\n", debugstr_w(data->subobjects[j].name), data->subobjects[j].kind);
            break;
        }

        case D3D12_STATE_SUBOBJECT_TYPE_HIT_GROUP:
        {
            const D3D12_HIT_GROUP_DESC *group = obj->pDesc;
            vkd3d_array_reserve((void**)&data->hit_groups, &data->hit_groups_size,
                    data->hit_groups_count + 1, sizeof(*data->hit_groups));
            data->hit_groups[data->hit_groups_count++] = group;
            RT_TRACE("Adding HIT_GROUP:\n");
            RT_TRACE("  Type: %s\n", group->Type == D3D12_HIT_GROUP_TYPE_TRIANGLES ? "Triangle" : "Procedural");
            RT_TRACE("  Name: %s\n", debugstr_w(group->HitGroupExport));
            RT_TRACE("  AnyHit: %s\n", debugstr_w(group->AnyHitShaderImport));
            RT_TRACE("  ClosestHit: %s\n", debugstr_w(group->ClosestHitShaderImport));
            RT_TRACE("  Intersection: %s\n", debugstr_w(group->IntersectionShaderImport));
            break;
        }

        case D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_SHADER_CONFIG:
        {
            const D3D12_RAYTRACING_SHADER_CONFIG *config = obj->pDesc;

            vkd3d_array_reserve((void **)&data->associations, &data->associations_size,
                    data->associations_count + 1,
                    sizeof(*data->associations));

            data->associations[data->associations_count].kind = VKD3D_SHADER_SUBOBJECT_KIND_RAYTRACING_SHADER_CONFIG;
            data->associations[data->associations_count].priority = association_priority;
            data->associations[data->associations_count].shader_config = *config;
            data->associations[data->associations_count].export = NULL;
            RT_TRACE("%p || Adding SHADER_CONFIG: MaxPayloadSize = %u, MaxAttributeSize = %u\n",
                    obj->pDesc,
                    config->MaxPayloadSizeInBytes, config->MaxAttributeSizeInBytes);
            data->associations_count++;
            break;
        }

        case D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG:
        {
            const D3D12_RAYTRACING_PIPELINE_CONFIG *pipeline_config = obj->pDesc;

            vkd3d_array_reserve((void **)&data->associations, &data->associations_size,
                    data->associations_count + 1,
                    sizeof(*data->associations));

            data->associations[data->associations_count].kind = VKD3D_SHADER_SUBOBJECT_KIND_RAYTRACING_PIPELINE_CONFIG1;
            data->associations[data->associations_count].priority = association_priority;
            data->associations[data->associations_count].pipeline_config.MaxTraceRecursionDepth =
                    pipeline_config->MaxTraceRecursionDepth;
            data->associations[data->associations_count].pipeline_config.Flags = 0;
            data->associations[data->associations_count].export = NULL;
            RT_TRACE("%p || Adding PIPELINE_CONFIG: MaxRecursion = %u\n", obj->pDesc, pipeline_config->MaxTraceRecursionDepth);
            data->associations_count++;
            break;
        }

        case D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG1:
        {
            const D3D12_RAYTRACING_PIPELINE_CONFIG1 *pipeline_config = obj->pDesc;

            vkd3d_array_reserve((void **)&data->associations, &data->associations_size,
                    data->associations_count + 1,
                    sizeof(*data->associations));

            data->associations[data->associations_count].kind = VKD3D_SHADER_SUBOBJECT_KIND_RAYTRACING_PIPELINE_CONFIG1;
            data->associations[data->associations_count].priority = association_priority;
            data->associations[data->associations_count].pipeline_config = *pipeline_config;
            data->associations[data->associations_count].export = NULL;
            RT_TRACE("%p || Adding PIPELINE_CONFIG1: MaxRecursion = %u, Flags = #%x\n",
                    obj->pDesc,
                    pipeline_config->MaxTraceRecursionDepth, pipeline_config->Flags);
            data->associations_count++;
            break;
        }

        case D3D12_STATE_SUBOBJECT_TYPE_DXIL_SUBOBJECT_TO_EXPORTS_ASSOCIATION:
        {
            const D3D12_DXIL_SUBOBJECT_TO_EXPORTS_ASSOCIATION *association = obj->pDesc;
            unsigned int num_associations = max(association->NumExports, 1);
            const struct vkd3d_shader_library_subobject *subobject;
            unsigned int root_signature_index = 0;

            RT_TRACE("Adding DXIL_SUBOBJECT_TO_EXPORTS: %s\n", debugstr_w(association->SubobjectToAssociate));

            for (i = 0; i < data->subobjects_count; i++)
            {
                if (vkd3d_export_strequal(association->SubobjectToAssociate, data->subobjects[i].name))
                    break;

                if (data->subobjects[i].kind == VKD3D_SHADER_SUBOBJECT_KIND_GLOBAL_ROOT_SIGNATURE ||
                        data->subobjects[i].kind == VKD3D_SHADER_SUBOBJECT_KIND_LOCAL_ROOT_SIGNATURE)
                {
                    root_signature_index++;
                }
            }

            if (i == data->subobjects_count)
            {
                ERR("Cannot find subobject %s.\n", debugstr_w(association->SubobjectToAssociate));
                return E_INVALIDARG;
            }

            subobject = &data->subobjects[i];

            vkd3d_array_reserve((void **)&data->associations, &data->associations_size,
                    data->associations_count + num_associations,
                    sizeof(*data->associations));

            for (i = 0; i < num_associations; i++)
            {
                switch (subobject->kind)
                {
                    case VKD3D_SHADER_SUBOBJECT_KIND_GLOBAL_ROOT_SIGNATURE:
                    case VKD3D_SHADER_SUBOBJECT_KIND_LOCAL_ROOT_SIGNATURE:
                        data->associations[data->associations_count].root_signature =
                                data->subobject_root_signatures[root_signature_index];
                        if (data->associations[data->associations_count].root_signature)
                            d3d12_root_signature_inc_ref(data->associations[data->associations_count].root_signature);
                        break;

                    case VKD3D_SHADER_SUBOBJECT_KIND_RAYTRACING_PIPELINE_CONFIG1:
                        data->associations[data->associations_count].pipeline_config = subobject->data.pipeline_config;
                        break;

                    case VKD3D_SHADER_SUBOBJECT_KIND_RAYTRACING_SHADER_CONFIG:
                        data->associations[data->associations_count].shader_config = subobject->data.shader_config;
                        break;

                    default:
                        ERR("Unexpected type %u for DXIL -> object association.\n", subobject->kind);
                        return E_INVALIDARG;
                }

                data->associations[data->associations_count].kind = subobject->kind;
                data->associations[data->associations_count].export =
                        association->NumExports ? association->pExports[i] : NULL;

                if (association_priority == VKD3D_ASSOCIATION_PRIORITY_DECLARED_STATE_OBJECT &&
                        association->NumExports)
                {
                    data->associations[data->associations_count].priority = VKD3D_ASSOCIATION_PRIORITY_EXPLICIT;
                }
                else if (association_priority == VKD3D_ASSOCIATION_PRIORITY_DECLARED_STATE_OBJECT)
                {
                    data->associations[data->associations_count].priority = VKD3D_ASSOCIATION_PRIORITY_EXPLICIT_DEFAULT;
                }
                else if (association->NumExports)
                {
                    data->associations[data->associations_count].priority =
                            VKD3D_ASSOCIATION_PRIORITY_DXIL_SUBOBJECT_ASSIGNMENT_EXPLICIT;
                }
                else
                {
                    data->associations[data->associations_count].priority =
                            VKD3D_ASSOCIATION_PRIORITY_DXIL_SUBOBJECT_ASSIGNMENT_DEFAULT;
                }

                RT_TRACE("  Export: %s (prio %u)\n",
                        association->NumExports ? debugstr_w(association->pExports[i]) : "NULL",
                        data->associations[data->associations_count].priority);

                data->associations_count++;
            }

            break;
        }

        case D3D12_STATE_SUBOBJECT_TYPE_SUBOBJECT_TO_EXPORTS_ASSOCIATION:
        {
            const D3D12_SUBOBJECT_TO_EXPORTS_ASSOCIATION *association = obj->pDesc;
            unsigned int num_associations = max(association->NumExports, 1);

            vkd3d_array_reserve((void **)&data->associations, &data->associations_size,
                    data->associations_count + num_associations,
                    sizeof(*data->associations));

            RT_TRACE("SUBOBJECT_TO_EXPORTS: %p (type %u):\n",
                    association->pSubobjectToAssociate->pDesc,
                    association->pSubobjectToAssociate->Type);

            switch (association->pSubobjectToAssociate->Type)
            {
                case D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_SHADER_CONFIG:
                case D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG:
                case D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG1:
                case D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE:
                case D3D12_STATE_SUBOBJECT_TYPE_LOCAL_ROOT_SIGNATURE:
                {
                    for (i = 0; i < num_associations; i++)
                    {
                        data->associations[data->associations_count].export =
                                association->NumExports ? association->pExports[i] : NULL;
                        d3d12_state_object_set_association_data(&data->associations[data->associations_count],
                                association->pSubobjectToAssociate);
                        data->associations[data->associations_count].priority = association->NumExports ?
                                VKD3D_ASSOCIATION_PRIORITY_EXPLICIT :
                                VKD3D_ASSOCIATION_PRIORITY_EXPLICIT_DEFAULT;

                        RT_TRACE("  Export: %s (priority %u):\n",
                                association->NumExports ? debugstr_w(association->pExports[i]) : "NULL",
                                data->associations[data->associations_count].priority);

                        data->associations_count++;
                    }
                    break;
                }

                default:
                    FIXME("Got unsupported subobject association type %u.\n", association->pSubobjectToAssociate->Type);
                    return E_INVALIDARG;
            }
            break;
        }

        case D3D12_STATE_SUBOBJECT_TYPE_EXISTING_COLLECTION:
        {
            const D3D12_EXISTING_COLLECTION_DESC *collection = obj->pDesc;
            struct d3d12_rt_state_object *library_state;
            library_state = rt_impl_from_ID3D12StateObject(collection->pExistingCollection);
            if (FAILED(hr = d3d12_state_object_add_collection(library_state, data,
                    collection->pExports, collection->NumExports)))
            {
                return hr;
            }
            break;
        }

        case D3D12_STATE_SUBOBJECT_TYPE_NODE_MASK:
            /* Just ignore this. It's irrelevant for us. */
            break;

        default:
            FIXME("Unrecognized subobject type: %u.\n", obj->Type);
            return E_INVALIDARG;
    }

    return S_OK;
}

static HRESULT d3d12_state_object_parse_subobjects(struct d3d12_rt_state_object *object,
        const D3D12_STATE_OBJECT_DESC *desc,
        struct d3d12_rt_state_object *parent,
        struct d3d12_rt_state_object_pipeline_data *data)
{
    struct d3d12_root_signature *root_signature;
    unsigned int i;
    HRESULT hr;

    if (parent && FAILED(hr = d3d12_state_object_add_collection(parent, data, NULL, 0)))
        return hr;

    /* Make sure all state has been parsed. Ignore DXIL subobject associations for now.
     * We'll have to parse subobjects first. */
    for (i = 0; i < desc->NumSubobjects; i++)
    {
        const D3D12_STATE_SUBOBJECT *obj = &desc->pSubobjects[i];
        if (obj->Type != D3D12_STATE_SUBOBJECT_TYPE_DXIL_SUBOBJECT_TO_EXPORTS_ASSOCIATION &&
                obj->Type != D3D12_STATE_SUBOBJECT_TYPE_NODE_MASK)
        {
            if (FAILED(hr = d3d12_state_object_parse_subobject(object, obj, data,
                    VKD3D_ASSOCIATION_PRIORITY_DECLARED_STATE_OBJECT)))
                return hr;
        }
    }

    /* Make sure all child state has been parsed. */
    for (i = 0; i < data->subobjects_count; i++)
    {
        D3D12_GLOBAL_ROOT_SIGNATURE obj_root_signature;
        D3D12_STATE_SUBOBJECT obj;
        obj.pDesc = NULL;

        switch (data->subobjects[i].kind)
        {
            case VKD3D_SHADER_SUBOBJECT_KIND_STATE_OBJECT_CONFIG:
                obj.Type = D3D12_STATE_SUBOBJECT_TYPE_STATE_OBJECT_CONFIG;
                obj.pDesc = &data->subobjects[i].data.object_config;
                break;

            case VKD3D_SHADER_SUBOBJECT_KIND_RAYTRACING_SHADER_CONFIG:
                obj.Type = D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_SHADER_CONFIG;
                obj.pDesc = &data->subobjects[i].data.shader_config;
                break;

            case VKD3D_SHADER_SUBOBJECT_KIND_RAYTRACING_PIPELINE_CONFIG1:
                obj.Type = D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG1;
                obj.pDesc = &data->subobjects[i].data.pipeline_config;
                break;

            case VKD3D_SHADER_SUBOBJECT_KIND_HIT_GROUP:
                obj.Type = D3D12_STATE_SUBOBJECT_TYPE_HIT_GROUP;
                obj.pDesc = &data->subobjects[i].data.hit_group;
                break;

            case VKD3D_SHADER_SUBOBJECT_KIND_GLOBAL_ROOT_SIGNATURE:
            case VKD3D_SHADER_SUBOBJECT_KIND_LOCAL_ROOT_SIGNATURE:
                /* No DXBC header here, just raw root signature binary. */
                if (FAILED(hr = d3d12_root_signature_create_raw(object->device,
                        data->subobjects[i].data.payload.data,
                        data->subobjects[i].data.payload.size, &root_signature)))
                    return hr;

                d3d12_root_signature_inc_ref(root_signature);
                ID3D12RootSignature_Release(&root_signature->ID3D12RootSignature_iface);

                obj_root_signature.pGlobalRootSignature = &root_signature->ID3D12RootSignature_iface;
                obj.Type = data->subobjects[i].kind == VKD3D_SHADER_SUBOBJECT_KIND_GLOBAL_ROOT_SIGNATURE ?
                        D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE :
                        D3D12_STATE_SUBOBJECT_TYPE_LOCAL_ROOT_SIGNATURE;
                obj.pDesc = &obj_root_signature;

                vkd3d_array_reserve((void**)&data->subobject_root_signatures, &data->subobject_root_signatures_size,
                        data->subobject_root_signatures_count + 1, sizeof(*data->subobject_root_signatures));
                data->subobject_root_signatures[data->subobject_root_signatures_count++] = root_signature;
                break;

            default:
                break;
        }

        if (obj.pDesc && FAILED(hr = d3d12_state_object_parse_subobject(
                object, &obj, data, VKD3D_ASSOCIATION_PRIORITY_DXIL_SUBOBJECT)))
            return hr;
    }

    for (i = 0; i < desc->NumSubobjects; i++)
    {
        const D3D12_STATE_SUBOBJECT *obj = &desc->pSubobjects[i];
        /* Now we can parse DXIL subobject -> export associations. */
        if (obj->Type == D3D12_STATE_SUBOBJECT_TYPE_DXIL_SUBOBJECT_TO_EXPORTS_ASSOCIATION)
        {
            if (FAILED(hr = d3d12_state_object_parse_subobject(object, obj, data,
                    VKD3D_ASSOCIATION_PRIORITY_DECLARED_STATE_OBJECT)))
                return hr;
        }
    }

    /* Finally, parse subobject version of DXIL subobject to export. */
    for (i = 0; i < data->subobjects_count; i++)
    {
        if (data->subobjects[i].kind == VKD3D_SHADER_SUBOBJECT_KIND_SUBOBJECT_TO_EXPORTS_ASSOCIATION)
        {
            D3D12_STATE_SUBOBJECT obj;
            obj.Type = D3D12_STATE_SUBOBJECT_TYPE_DXIL_SUBOBJECT_TO_EXPORTS_ASSOCIATION;
            obj.pDesc = &data->subobjects[i].data.association;
            if (FAILED(hr = d3d12_state_object_parse_subobject(object, &obj, data,
                    VKD3D_ASSOCIATION_PRIORITY_DXIL_SUBOBJECT)))
                return hr;
        }
    }

    return S_OK;
}

static uint32_t d3d12_state_object_pipeline_data_find_entry_inner(
        const struct vkd3d_shader_library_entry_point *entry_points,
        size_t count, const WCHAR *import)
{
    uint32_t i;

    if (!import)
        return VK_SHADER_UNUSED_KHR;

    for (i = 0; i < count; i++)
        if (vkd3d_export_equal(import, &entry_points[i]))
            return i;

    return VK_SHADER_UNUSED_KHR;
}

static uint32_t d3d12_state_object_find_collection_variant(const struct d3d12_rt_state_object_variant *variant,
        const struct d3d12_rt_state_object *collection)
{
    uint32_t i;

    for (i = 0; i < collection->pipelines_count; i++)
    {
        if (d3d12_root_signature_is_layout_compatible(
                variant->global_root_signature, collection->pipelines[i].global_root_signature))
        {
            return i;
        }
    }

    return UINT32_MAX;
}

static uint32_t d3d12_state_object_pipeline_data_find_entry(
        const struct d3d12_rt_state_object_pipeline_data *data,
        const struct d3d12_rt_state_object_variant *variant,
        unsigned int pipeline_variant_index,
        const WCHAR *import)
{
    const struct vkd3d_shader_library_entry_point *entry_point;
    uint32_t variant_index;
    uint32_t offset = 0;
    uint32_t index;
    char *duped;
    size_t i;

    if (!import)
        return VK_SHADER_UNUSED_KHR;

    index = d3d12_state_object_pipeline_data_find_entry_inner(data->entry_points, data->entry_points_count, import);
    if (index != VK_SHADER_UNUSED_KHR)
    {
        entry_point = &data->entry_points[index];
        if (entry_point->pipeline_variant_index == pipeline_variant_index)
            return entry_point->stage_index;
        else
            return VK_SHADER_UNUSED_KHR;
    }

    offset += data->stages_count;

    /* Try to look in collections. We'll only find something in the ALLOW_EXTERNAL_DEPENDENCIES_ON_LOCAL
     * situation. Otherwise, entry_points will be NULL. */
    for (i = 0; i < data->collections_count; i++)
    {
        const struct d3d12_state_object_collection *collection = &data->collections[i];

        variant_index = d3d12_state_object_find_collection_variant(variant, collection->object);
        if (variant_index == UINT32_MAX)
            continue;

        if (!collection->object->pipelines[variant_index].pipeline_library)
            continue;

        if (collection->num_exports > 0)
        {
            unsigned int j;

            index = VK_SHADER_UNUSED_KHR;
            for (j = 0; j < collection->num_exports; j++)
            {
                if (vkd3d_export_strequal(import, collection->exports[j].Name))
                {
                    const WCHAR *source_name = collection->exports[j].ExportToRename ?
                            collection->exports[j].ExportToRename : collection->exports[j].Name;
                    index = d3d12_state_object_pipeline_data_find_entry_inner(
                            collection->object->entry_points,
                            collection->object->entry_points_count,
                            source_name);
                    if (index != VK_SHADER_UNUSED_KHR)
                        break;
                }
            }
        }
        else
        {
            index = d3d12_state_object_pipeline_data_find_entry_inner(
                    collection->object->entry_points,
                    collection->object->entry_points_count,
                    import);
        }

        if (index != VK_SHADER_UNUSED_KHR)
        {
            entry_point = &collection->object->entry_points[index];
            if (entry_point->pipeline_variant_index == variant_index)
                return offset + entry_point->stage_index;
            else
                return VK_SHADER_UNUSED_KHR;
        }

        offset += collection->object->pipelines[variant_index].stages_count;
    }

    duped = vkd3d_strdup_w_utf8(import, 0);
    ERR("Failed to find DXR entry point: %s.\n", duped);
    vkd3d_free(duped);
    return VK_SHADER_UNUSED_KHR;
}

static bool vkd3d_stage_is_global_group(VkShaderStageFlagBits stage)
{
    switch (stage)
    {
        case VK_SHADER_STAGE_CALLABLE_BIT_KHR:
        case VK_SHADER_STAGE_MISS_BIT_KHR:
        case VK_SHADER_STAGE_RAYGEN_BIT_KHR:
            return true;

        default:
            return false;
    }
}

static VkDeviceSize get_shader_stack_size(struct d3d12_rt_state_object *object,
        uint32_t pipeline_variant_index, uint32_t index, VkShaderGroupShaderKHR shader)
{
    const struct d3d12_rt_state_object_variant *variant = &object->pipelines[pipeline_variant_index];
    const struct vkd3d_vk_device_procs *vk_procs = &object->device->vk_procs;
    return VK_CALL(vkGetRayTracingShaderGroupStackSizeKHR(object->device->vk_device,
            variant->pipeline ? variant->pipeline : variant->pipeline_library,
            index, shader));
}

static VkDeviceSize d3d12_state_object_pipeline_data_compute_default_stack_size(
        const struct d3d12_rt_state_object_pipeline_data *data,
        struct d3d12_rt_state_object_stack_info *stack_info, uint32_t recursion_depth)
{
    const struct d3d12_rt_state_object_identifier *export;
    struct d3d12_rt_state_object_stack_info stack;
    VkDeviceSize pipeline_stack_size = 0;
    size_t i;

    memset(&stack, 0, sizeof(stack));

    for (i = 0; i < data->exports_count; i++)
    {
        export = &data->exports[i];
        if (export->general_stage_index != UINT32_MAX)
        {
            switch (export->general_stage)
            {
                case VK_SHADER_STAGE_RAYGEN_BIT_KHR:
                    stack.max_raygen = max(stack.max_raygen, export->stack_size_general);
                    break;

                case VK_SHADER_STAGE_CALLABLE_BIT_KHR:
                    stack.max_callable = max(stack.max_callable, export->stack_size_general);
                    break;

                case VK_SHADER_STAGE_MISS_BIT_KHR:
                    stack.max_miss = max(stack.max_miss, export->stack_size_general);
                    break;

                default:
                    ERR("Unexpected stage #%x.\n", export->general_stage);
                    return 0;
            }
        }

        if (export->stack_size_closest != UINT32_MAX)
            stack.max_closest = max(stack.max_closest, export->stack_size_closest);
        if (export->stack_size_intersection != UINT32_MAX)
            stack.max_intersect = max(stack.max_intersect, export->stack_size_intersection);
        if (export->stack_size_any != UINT32_MAX)
            stack.max_anyhit = max(stack.max_anyhit, export->stack_size_any);
    }

    for (i = 0; i < data->collections_count; i++)
    {
        const struct d3d12_rt_state_object_stack_info *info = &data->collections[i].object->stack;
        stack.max_closest = max(stack.max_closest, info->max_closest);
        stack.max_callable = max(stack.max_callable, info->max_callable);
        stack.max_miss = max(stack.max_miss, info->max_miss);
        stack.max_anyhit = max(stack.max_anyhit, info->max_anyhit);
        stack.max_intersect = max(stack.max_intersect, info->max_intersect);
        stack.max_raygen = max(stack.max_raygen, info->max_raygen);
    }

    *stack_info = stack;

    /* Vulkan and DXR specs outline this same formula. We will use this as the default pipeline stack size. */
    pipeline_stack_size += stack.max_raygen;
    pipeline_stack_size += 2 * stack.max_callable;
    pipeline_stack_size += (max(1, recursion_depth) - 1) * max(stack.max_closest, stack.max_miss);
    pipeline_stack_size += recursion_depth * max(max(stack.max_closest, stack.max_miss),
            stack.max_intersect + stack.max_anyhit);
    return pipeline_stack_size;
}

static struct d3d12_root_signature *d3d12_state_object_pipeline_data_get_root_signature(
        enum vkd3d_shader_subobject_kind kind,
        struct d3d12_rt_state_object_pipeline_data *data,
        const struct vkd3d_shader_library_entry_point *entry)
{
    const struct d3d12_state_object_association *association;
    association = d3d12_state_object_find_association(kind,
            data->associations, data->associations_count,
            data->hit_groups, data->hit_groups_count,
            entry, NULL);
    return association ? association->root_signature : NULL;
}

static HRESULT d3d12_state_object_get_group_handles(struct d3d12_rt_state_object *object,
        const struct d3d12_rt_state_object_pipeline_data *data)
{
    const struct vkd3d_vk_device_procs *vk_procs = &object->device->vk_procs;
    const struct d3d12_rt_state_object_variant *variant;
    unsigned int pipeline_variant_index;
    uint32_t collection_export;
    VkPipeline vk_pipeline;
    int collection_index;
    uint32_t group_index;
    VkResult vr;
    size_t i;

    for (i = 0; i < data->exports_count; i++)
    {
        pipeline_variant_index = data->exports[i].pipeline_variant_index;
        variant = &object->pipelines[pipeline_variant_index];
        group_index = data->exports[i].per_variant_group_index;

        if (variant->pipeline)
            vk_pipeline = variant->pipeline;
        else if (object->device->device_info.pipeline_library_group_handles_features.pipelineLibraryGroupHandles)
            vk_pipeline = variant->pipeline_library;
        else
            vk_pipeline = VK_NULL_HANDLE;

        if (vk_pipeline)
        {
            vr = VK_CALL(vkGetRayTracingShaderGroupHandlesKHR(object->device->vk_device,
                    vk_pipeline, group_index, 1,
                    sizeof(data->exports[i].identifier),
                    data->exports[i].identifier));
        }
        else
        {
            memset(data->exports[i].identifier, 0, sizeof(data->exports[i].identifier));
            vr = VK_SUCCESS;
        }

        if (vr)
            return hresult_from_vk_result(vr);

        RT_TRACE("Queried export %zu, variant %u, group handle %u -> { %016"PRIx64", %016"PRIx64", %016"PRIx64", %016"PRIx64" }\n",
                i, pipeline_variant_index, group_index,
                *(const uint64_t *)(data->exports[i].identifier + 0),
                *(const uint64_t *)(data->exports[i].identifier + 8),
                *(const uint64_t *)(data->exports[i].identifier + 16),
                *(const uint64_t *)(data->exports[i].identifier + 24));

        collection_export = data->exports[i].inherited_collection_export_index;
        collection_index = data->exports[i].inherited_collection_index;

        if (collection_index >= 0)
        {
            const uint8_t *parent_identifier;
            const uint8_t *child_identifier;

            parent_identifier = data->collections[collection_index].object->exports[collection_export].identifier;
            child_identifier = data->exports[i].identifier;

            /* Validate that we get an exact match for SBT handle.
             * It appears to work just fine on NV. */
            if (memcmp(parent_identifier, child_identifier, D3D12_SHADER_IDENTIFIER_SIZE_IN_BYTES) != 0)
            {
                if (object->device->device_info.pipeline_library_group_handles_features.pipelineLibraryGroupHandles)
                {
                    ERR("Driver bug, SBT identifiers do not match for parent and child pipelines. "
                        "This is supposed to be guaranteed with VK_EXT_pipeline_library_group_handles.\n");
                }
                else
                {
                    FIXME("SBT identifiers do not match for parent and child pipelines. "
                          "Vulkan does not guarantee this, but DXR 1.1 requires this. Cannot use pipeline.\n");
                }
                return E_NOTIMPL;
            }
        }

        /* We can still query shader stack sizes even if we cannot get identifiers.
         * There is no VU against using this on pipeline libraries and DXR spec says
         * we can call it on COLLECTION objects as well. */
        data->exports[i].stack_size_general = UINT32_MAX;
        data->exports[i].stack_size_any = UINT32_MAX;
        data->exports[i].stack_size_closest = UINT32_MAX;
        data->exports[i].stack_size_intersection = UINT32_MAX;

        if (data->exports[i].general_stage_index != VK_SHADER_UNUSED_KHR)
        {
            data->exports[i].stack_size_general = get_shader_stack_size(object,
                    pipeline_variant_index, group_index,
                    VK_SHADER_GROUP_SHADER_GENERAL_KHR);
        }
        else
        {
            if (data->exports[i].anyhit_stage_index != VK_SHADER_UNUSED_KHR)
            {
                data->exports[i].stack_size_any = get_shader_stack_size(object,
                        pipeline_variant_index, group_index,
                        VK_SHADER_GROUP_SHADER_ANY_HIT_KHR);
            }

            if (data->exports[i].closest_stage_index != VK_SHADER_UNUSED_KHR)
            {
                data->exports[i].stack_size_closest = get_shader_stack_size(object,
                        pipeline_variant_index, group_index,
                        VK_SHADER_GROUP_SHADER_CLOSEST_HIT_KHR);
            }

            if (data->exports[i].intersection_stage_index != VK_SHADER_UNUSED_KHR)
            {
                data->exports[i].stack_size_intersection = get_shader_stack_size(object,
                        pipeline_variant_index, group_index,
                        VK_SHADER_GROUP_SHADER_INTERSECTION_KHR);
            }
        }
    }

    return S_OK;
}

static void d3d12_state_object_build_group_create_info(
        VkRayTracingShaderGroupCreateInfoKHR *group_create,
        VkRayTracingShaderGroupTypeKHR group_type,
        const struct d3d12_rt_state_object_identifier *export)
{
    group_create->sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR;
    group_create->pNext = NULL;
    group_create->type = group_type;
    /* Index into pStages. */
    group_create->generalShader = export->general_stage_index;
    group_create->closestHitShader = export->closest_stage_index;
    group_create->intersectionShader = export->intersection_stage_index;
    group_create->anyHitShader = export->anyhit_stage_index;
    group_create->pShaderGroupCaptureReplayHandle = NULL;
}

static void d3d12_state_object_append_local_static_samplers(
        struct d3d12_rt_state_object_variant *variant,
        VkDescriptorSetLayoutBinding **out_vk_bindings, size_t *out_vk_bindings_size, size_t *out_vk_bindings_count,
        struct vkd3d_shader_resource_binding *local_bindings,
        const D3D12_STATIC_SAMPLER_DESC1 *sampler_desc, const VkSampler *vk_samplers,
        unsigned int sampler_count)
{
    VkDescriptorSetLayoutBinding *vk_bindings = *out_vk_bindings;
    size_t vk_bindings_count = *out_vk_bindings_count;
    size_t vk_bindings_size = *out_vk_bindings_size;
    unsigned int i, j;

    for (i = 0; i < sampler_count; i++)
    {
        for (j = 0; j < vk_bindings_count; j++)
            if (*vk_bindings[j].pImmutableSamplers == vk_samplers[i])
                break;

        /* Allocate a new sampler if unique so far. */
        if (j == vk_bindings_count)
        {
            vk_bindings_count++;
            vkd3d_array_reserve((void**)&vk_bindings, &vk_bindings_size, vk_bindings_count, sizeof(*vk_bindings));
            vk_bindings[j].stageFlags = vkd3d_vk_stage_flags_from_visibility(sampler_desc[i].ShaderVisibility);
            vk_bindings[j].pImmutableSamplers = &vk_samplers[i];
            vk_bindings[j].binding = j;
            vk_bindings[j].descriptorCount = 1;
            vk_bindings[j].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
        }

        local_bindings[i].type = VKD3D_SHADER_DESCRIPTOR_TYPE_SAMPLER;
        local_bindings[i].register_space = sampler_desc[i].RegisterSpace;
        local_bindings[i].register_index = sampler_desc[i].ShaderRegister;
        local_bindings[i].register_count = 1;
        local_bindings[i].descriptor_table = 0; /* ignored */
        local_bindings[i].descriptor_offset = 0; /* ignored */
        local_bindings[i].shader_visibility = vkd3d_shader_visibility_from_d3d12(sampler_desc[i].ShaderVisibility);
        local_bindings[i].flags = VKD3D_SHADER_BINDING_FLAG_IMAGE |
                d3d12_static_sampler_point_binding_flags(&sampler_desc[i]);
        local_bindings[i].binding.binding = j;
        local_bindings[i].binding.set = variant->local_static_sampler.set_index;
    }

    *out_vk_bindings = vk_bindings;
    *out_vk_bindings_size = vk_bindings_size;
    *out_vk_bindings_count = vk_bindings_count;
}

static bool d3d12_state_object_pipeline_data_find_global_state_object(
        struct d3d12_rt_state_object_pipeline_data *data,
        enum vkd3d_shader_subobject_kind kind,
        const struct d3d12_state_object_association **out_association)
{
    const struct d3d12_state_object_association *association = NULL;
    const struct d3d12_state_object_association *candidate;
    size_t i;

    /* All inherited associations have to agree. */
    for (i = 0; i < data->associations_count; i++)
    {
        if (data->associations[i].kind == kind &&
                data->associations[i].priority == VKD3D_ASSOCIATION_PRIORITY_INHERITED_COLLECTION)
        {
            if (!association)
                association = &data->associations[i];
            else if (!d3d12_state_object_association_data_equal(association, &data->associations[i]))
            {
                ERR("Mismatch in inherited associations for kind %u.\n", kind);
                return false;
            }
        }
    }

    if (data->entry_points_count == 0)
    {
        bool conflict = false;

        candidate = d3d12_state_object_find_association_ex(kind,
                data->associations, data->associations_count,
                NULL, 0, NULL, NULL, &conflict);
        if (conflict)
            return false;

        if (!association)
        {
            association = candidate;
        }
        else if (!d3d12_state_object_association_data_equal(association, candidate))
        {
            ERR("Mismatch in inherited associations for kind %u.\n", kind);
            return false;
        }
    }

    for (i = 0; i < data->entry_points_count; i++)
    {
        bool conflict = false;

        candidate = d3d12_state_object_find_association_ex(kind,
                data->associations, data->associations_count,
                data->hit_groups, data->hit_groups_count,
                &data->entry_points[i], NULL, &conflict);
        if (conflict)
            return false;

        if (!association)
        {
            association = candidate;
        }
        else if (!d3d12_state_object_association_data_equal(association, candidate))
        {
            /* To hypothetically support this for global root signatures,
             * we'd have to partition any RTPSO into N VkPipelines and select
             * the appropriate pipeline at DispatchRays() time based on the currently bound root signature ...
             * Leave this as a TODO until we observe that applications rely on this esoteric behavior. */
            ERR("Mismatch in inherited associations for kind %u.\n", kind);
            return false;
        }
    }

    *out_association = association;
    return true;
}

static HRESULT d3d12_state_object_pipeline_data_find_global_state_objects(
        struct d3d12_rt_state_object *object,
        struct d3d12_rt_state_object_pipeline_data *data,
        bool *out_defer_collection,
        bool *out_config_conflict)
{
    const struct d3d12_state_object_association *pipeline_config = NULL;
    const struct d3d12_state_object_association *shader_config = NULL;
    bool has_shaders = data->entry_points_count > 0;
    size_t i, j;

    *out_defer_collection = false;
    *out_config_conflict = false;

    if (!d3d12_state_object_pipeline_data_find_global_state_object(data,
            VKD3D_SHADER_SUBOBJECT_KIND_RAYTRACING_PIPELINE_CONFIG1, &pipeline_config))
    {
        *out_config_conflict = true;
        return E_INVALIDARG;
    }

    if (!d3d12_state_object_pipeline_data_find_global_state_object(data,
            VKD3D_SHADER_SUBOBJECT_KIND_RAYTRACING_SHADER_CONFIG, &shader_config))
    {
        *out_config_conflict = true;
        return E_INVALIDARG;
    }

    object->has_pipeline_config = pipeline_config != NULL;
    object->has_shader_config = shader_config != NULL;
    if (pipeline_config)
        object->pipeline_config = pipeline_config->pipeline_config;
    else
        memset(&object->pipeline_config, 0, sizeof(object->pipeline_config));

    if (shader_config)
        object->shader_config = shader_config->shader_config;
    else
        memset(&object->shader_config, 0, sizeof(object->shader_config));

    for (i = 0; !has_shaders && i < data->collections_count; i++)
    {
        const struct d3d12_rt_state_object *collection = data->collections[i].object;
        if (collection->exports_count > 0)
        {
            has_shaders = true;
            break;
        }
        for (j = 0; j < collection->pipelines_count; j++)
        {
            if (collection->pipelines[j].pipeline_library)
            {
                has_shaders = true;
                break;
            }
        }
    }

    if (!has_shaders)
        return S_OK;

    if (!shader_config)
    {
        ERR("No shader config was declared or inherited. This is required state.\n");
        return E_INVALIDARG;
    }

    if (!pipeline_config)
    {
        if (object->type == D3D12_STATE_OBJECT_TYPE_COLLECTION)
        {
            /* Do not compile a Vulkan pipeline library with synthetic recursion depth 0 or zeroed
             * pipeline flags; defer until link time so the consuming RTPSO supplies real pipeline config. */
            *out_defer_collection = true;
            return S_OK;
        }

        ERR("No pipeline config was declared or inherited. This is required state.\n");
        return E_INVALIDARG;
    }

    return S_OK;
}

static bool d3d12_rt_helper_shadows(const struct d3d12_rt_helper_function *inner,
        const struct d3d12_rt_helper_function *outer)
{
    if (inner->mangled_export && outer->mangled_export)
        return vkd3d_export_strequal(inner->mangled_export, outer->mangled_export);
    if (inner->plain_export && outer->plain_export)
        return vkd3d_export_strequal(inner->plain_export, outer->plain_export);
    return false;
}

static size_t d3d12_state_object_select_scoped_helpers(
        const struct d3d12_rt_state_object_pipeline_data *data,
        const struct vkd3d_shader_external_function *all_ext_funcs,
        size_t all_ext_funcs_count,
        unsigned int entry_scope_id,
        struct vkd3d_shader_external_function *out_ext_funcs,
        size_t *scratch_indices)
{
    unsigned int scope = entry_scope_id;
    size_t out_count = 0;

    if (!all_ext_funcs_count)
        return 0;

    for (;;)
    {
        size_t inner_end = out_count;
        size_t k, m;

        for (k = 0; k < all_ext_funcs_count; k++)
        {
            const struct d3d12_rt_helper_function *hf = &data->helper_functions[k];
            bool shadowed = false;

            if (hf->helper_scope_id != scope)
                continue;

            for (m = 0; m < inner_end; m++)
            {
                if (d3d12_rt_helper_shadows(&data->helper_functions[scratch_indices[m]], hf))
                {
                    shadowed = true;
                    break;
                }
            }

            if (!shadowed)
            {
                scratch_indices[out_count] = k;
                out_ext_funcs[out_count] = all_ext_funcs[k];
                out_count++;
            }
        }

        if (scope == 0)
            break;

        if (scope < data->helper_scope_count)
            scope = data->helper_scope_parents[scope];
        else
            scope = 0;
    }

    return out_count;
}

static bool d3d12_state_object_export_name_exists(
        const struct d3d12_rt_state_object_pipeline_data *data,
        const WCHAR *plain_name, const WCHAR *mangled_name)
{
    size_t i;

    for (i = 0; i < data->exports_count; i++)
    {
        if (plain_name && (vkd3d_export_strequal(plain_name, data->exports[i].plain_export) ||
                vkd3d_export_strequal(plain_name, data->exports[i].mangled_export)))
            return true;
        if (mangled_name && (vkd3d_export_strequal(mangled_name, data->exports[i].plain_export) ||
                vkd3d_export_strequal(mangled_name, data->exports[i].mangled_export)))
            return true;
    }

    return false;
}

static HRESULT d3d12_rt_clone_entry_point(
        struct vkd3d_shader_library_entry_point *dst,
        const struct vkd3d_shader_library_entry_point *src,
        uint32_t pipeline_variant_index, uint32_t stage_index,
        const D3D12_EXPORT_DESC *export_desc)
{
    memset(dst, 0, sizeof(*dst));
    dst->identifier = src->identifier;
    dst->stage = src->stage;
    dst->pipeline_variant_index = pipeline_variant_index;
    dst->stage_index = stage_index;
    dst->export_index = src->export_index;
    dst->helper_scope_id = src->helper_scope_id;

    if (src->real_entry_point && !(dst->real_entry_point = vkd3d_strdup(src->real_entry_point)))
        goto fail;
    if (src->debug_entry_point && !(dst->debug_entry_point = vkd3d_strdup(src->debug_entry_point)))
        goto fail;

    if (export_desc && export_desc->ExportToRename)
    {
        if (vkd3d_export_is_mangled_w(export_desc->Name))
        {
            if (!(dst->mangled_entry_point = vkd3d_wstrdup(export_desc->Name)))
                goto fail;
        }
        else
        {
            if (!(dst->plain_entry_point = vkd3d_wstrdup(export_desc->Name)))
                goto fail;
        }
    }
    else if (export_desc)
    {
        bool select_mangled_only = vkd3d_export_is_mangled_w(export_desc->Name);
        if (!select_mangled_only && src->plain_entry_point &&
                !(dst->plain_entry_point = vkd3d_wstrdup(src->plain_entry_point)))
            goto fail;
        if (src->mangled_entry_point)
        {
            if (!(dst->mangled_entry_point = vkd3d_wstrdup(src->mangled_entry_point)))
                goto fail;
        }
        else if (select_mangled_only && !(dst->mangled_entry_point = vkd3d_wstrdup(export_desc->Name)))
            goto fail;
    }
    else
    {
        if (src->plain_entry_point && !(dst->plain_entry_point = vkd3d_wstrdup(src->plain_entry_point)))
            goto fail;
        if (src->mangled_entry_point && !(dst->mangled_entry_point = vkd3d_wstrdup(src->mangled_entry_point)))
            goto fail;
    }

    return S_OK;

fail:
    vkd3d_free(dst->real_entry_point);
    vkd3d_free(dst->debug_entry_point);
    vkd3d_free(dst->plain_entry_point);
    vkd3d_free(dst->mangled_entry_point);
    memset(dst, 0, sizeof(*dst));
    return E_OUTOFMEMORY;
}

static HRESULT d3d12_state_object_collect_inherited_entry_points(
        struct d3d12_rt_state_object_pipeline_data *data,
        const struct d3d12_state_object_collection *collection,
        uint32_t collection_variant_index,
        unsigned int dst_variant_index,
        uint32_t pstage_offset)
{
    size_t k;
    unsigned int j;
    HRESULT hr;

    for (k = 0; k < collection->object->entry_points_count; k++)
    {
        const struct vkd3d_shader_library_entry_point *src = &collection->object->entry_points[k];

        if (src->pipeline_variant_index != collection_variant_index || src->stage_index == UINT32_MAX)
            continue;
        if (vkd3d_stage_is_global_group(src->stage))
            continue;

        if (collection->num_exports == 0)
        {
            if (!vkd3d_array_reserve((void **)&data->inherited_entry_points, &data->inherited_entry_points_size,
                    data->inherited_entry_points_count + 1, sizeof(*data->inherited_entry_points)))
                return E_OUTOFMEMORY;

            if (FAILED(hr = d3d12_rt_clone_entry_point(
                    &data->inherited_entry_points[data->inherited_entry_points_count],
                    src, dst_variant_index, pstage_offset + src->stage_index, NULL)))
                return hr;

            data->inherited_entry_points_count++;
        }
        else
        {
            for (j = 0; j < collection->num_exports; j++)
            {
                const WCHAR *source_name = collection->exports[j].ExportToRename
                        ? collection->exports[j].ExportToRename
                        : collection->exports[j].Name;

                if (!vkd3d_export_equal(source_name, src))
                    continue;

                if (!vkd3d_array_reserve((void **)&data->inherited_entry_points, &data->inherited_entry_points_size,
                        data->inherited_entry_points_count + 1, sizeof(*data->inherited_entry_points)))
                    return E_OUTOFMEMORY;

                if (FAILED(hr = d3d12_rt_clone_entry_point(
                        &data->inherited_entry_points[data->inherited_entry_points_count],
                        src, dst_variant_index, pstage_offset + src->stage_index, &collection->exports[j])))
                    return hr;

                data->inherited_entry_points_count++;
            }
        }
    }

    return S_OK;
}

static HRESULT d3d12_state_object_retain_compiled_entry_points(
        struct d3d12_rt_state_object *object,
        struct d3d12_rt_state_object_pipeline_data *data,
        bool keep_data_entry_points)
{
    bool allow_external = !!(object->flags & D3D12_STATE_OBJECT_FLAG_ALLOW_EXTERNAL_DEPENDENCIES_ON_LOCAL_DEFINITIONS);
    bool allow_additions = !!(object->flags & D3D12_STATE_OBJECT_FLAG_ALLOW_STATE_OBJECT_ADDITIONS);
    struct vkd3d_shader_library_entry_point *entries = NULL;
    size_t own_count = 0, total_count, i, dst = 0;
    HRESULT hr;

    if (!allow_external && !allow_additions)
        return S_OK;

    for (i = 0; i < data->entry_points_count; i++)
    {
        const struct vkd3d_shader_library_entry_point *src = &data->entry_points[i];
        if (src->pipeline_variant_index == UINT32_MAX || src->stage_index == UINT32_MAX)
            continue;
        if (!allow_external && vkd3d_stage_is_global_group(src->stage))
            continue;
        own_count++;
    }

    if (!keep_data_entry_points && data->inherited_entry_points_count == 0 &&
            own_count == data->entry_points_count)
    {
        object->entry_points = data->entry_points;
        object->entry_points_count = data->entry_points_count;
        data->entry_points = NULL;
        data->entry_points_count = 0;
        return S_OK;
    }

    total_count = own_count + data->inherited_entry_points_count;
    if (!total_count)
        return S_OK;

    if (!(entries = vkd3d_calloc(total_count, sizeof(*entries))))
        return E_OUTOFMEMORY;

    for (i = 0; i < data->entry_points_count; i++)
    {
        const struct vkd3d_shader_library_entry_point *src = &data->entry_points[i];
        if (src->pipeline_variant_index == UINT32_MAX || src->stage_index == UINT32_MAX)
            continue;
        if (!allow_external && vkd3d_stage_is_global_group(src->stage))
            continue;

        if (FAILED(hr = d3d12_rt_clone_entry_point(&entries[dst], src,
                src->pipeline_variant_index, src->stage_index, NULL)))
        {
            vkd3d_shader_dxil_free_library_entry_points(entries, dst);
            return hr;
        }
        dst++;
    }

    if (data->inherited_entry_points_count)
    {
        memcpy(&entries[dst], data->inherited_entry_points,
                data->inherited_entry_points_count * sizeof(*entries));
        dst += data->inherited_entry_points_count;
        vkd3d_free(data->inherited_entry_points);
        data->inherited_entry_points = NULL;
        data->inherited_entry_points_size = 0;
        data->inherited_entry_points_count = 0;
    }

    object->entry_points = entries;
    object->entry_points_count = dst;
    return S_OK;
}

static HRESULT d3d12_state_object_compile_pipeline_variant_inner(struct d3d12_rt_state_object *object,
        unsigned pipeline_variant_index,
        struct d3d12_rt_state_object_pipeline_data *data,
        const struct vkd3d_shader_external_function *ext_funcs,
        size_t ext_funcs_count,
        struct vkd3d_shader_external_function *scoped_ext_funcs,
        size_t *scoped_indices)
{
    struct vkd3d_nv_shader_extn nv_shader_extn = d3d12_device_get_nv_shader_extn(object->device);
    const struct vkd3d_vk_device_procs *vk_procs = &object->device->vk_procs;
    struct vkd3d_shader_interface_local_info shader_interface_local_info;
    VkRayTracingPipelineInterfaceCreateInfoKHR interface_create_info;
    VkDescriptorSetLayoutBinding *local_static_sampler_bindings;
    struct d3d12_root_signature *default_global_root_signature;
    struct vkd3d_shader_interface_info shader_interface_info;
    VkRayTracingPipelineCreateInfoKHR pipeline_create_info;
    struct d3d12_root_signature *compat_global_signature;
    struct vkd3d_shader_resource_binding *local_bindings;
    struct vkd3d_shader_compile_arguments compile_args;
    struct d3d12_state_object_collection *collection;
    struct d3d12_rt_state_object_identifier *export;
    VkPipelineDynamicStateCreateInfo dynamic_state;
    struct vkd3d_shader_library_entry_point *entry;
    struct d3d12_rt_state_object_variant *variant;
    const struct D3D12_HIT_GROUP_DESC *hit_group;
    VkPipelineCreateFlags2 global_rt_create_flags;
    VkPipelineLibraryCreateInfoKHR library_info;
    size_t local_static_sampler_bindings_count;
    size_t local_static_sampler_bindings_size;
    VkPipelineCreateFlags2CreateInfo flags2;
    VkPipelineShaderStageCreateInfo *stage;
    uint32_t pgroup_offset, pstage_offset;
    unsigned int num_groups_to_export;
    struct vkd3d_shader_code spirv;
    struct vkd3d_shader_code dxil;
    const VkPipelineShaderStageCreateInfo *probe_stages;
    struct vkd3d_driver_cache_probe probe;
    struct vkd3d_compile_slot slot;
    uint32_t probe_stage_count;
    bool creating_library;
    bool rtpso_has_omm;
    size_t i, j;
    int compile_ret;
    VkResult vr;
    HRESULT hr;

    static const VkDynamicState dynamic_states[] = { VK_DYNAMIC_STATE_RAY_TRACING_PIPELINE_STACK_SIZE_KHR };

    variant = &object->pipelines[pipeline_variant_index];

    memset(&compile_args, 0, sizeof(compile_args));
    compile_args.target_extensions = object->device->vk_info.shader_extensions;
    compile_args.target_extension_count = object->device->vk_info.shader_extension_count;
    compile_args.target = VKD3D_SHADER_TARGET_SPIRV_VULKAN_1_0;
    compile_args.min_subgroup_size = object->device->d3d12_caps.options1.WaveLaneCountMin;
    compile_args.max_subgroup_size = object->device->d3d12_caps.options1.WaveLaneCountMax;
    /* Don't care about wave size promotion in RT. */
    compile_args.quirks = &object->device->workarounds.quirks;

    if (VKD3D_CONFIG_FLAG_IS_SET(DRIVER_VERSION_SENSITIVE_SHADERS))
    {
        compile_args.driver_id = object->device->device_info.vulkan_1_2_properties.driverID;
        compile_args.driver_version = object->device->device_info.properties2.properties.driverVersion;
    }

    compile_args.nv_shader_extn_uav_slot = nv_shader_extn.uav_slot;
    compile_args.nv_shader_extn_uav_space = nv_shader_extn.uav_space;
    vkd3d_debug_break_behavior_from_state_object_flags(object->flags, &compile_args.debug_break_behavior);
    compile_args.max_group_shared_memory_bytes =
            d3d12_device_get_max_group_shared_memory_bytes(object->device, VK_SHADER_STAGE_COMPUTE_BIT);

    memset(&shader_interface_info, 0, sizeof(shader_interface_info));
    shader_interface_info.min_ssbo_alignment = d3d12_device_get_ssbo_alignment(object->device);
    shader_interface_info.ssbo_robustness_size_alignment =
            object->device->device_info.robustness2_properties.robustStorageBufferAccessSizeAlignment;
    shader_interface_info.ssbo_exact_size_metadata_offset =
            (object->device->bindless_state.flags & VKD3D_BINDLESS_MUTABLE_EMBEDDED_PACKED_METADATA) ?
            object->device->bindless_state.packed_metadata_offset +
            offsetof(struct vkd3d_descriptor_metadata_view, info.buffer.range) : 0;
    vkd3d_bindless_state_find_binding(&object->device->bindless_state,
            VKD3D_BINDLESS_SET_EXTRA_RAW_VA_AUX_BUFFER, &shader_interface_info.exact_size_metadata_binding);

    /* Effectively ignored. */
    shader_interface_info.stage = VK_SHADER_STAGE_ALL;
    shader_interface_info.xfb_info = NULL;

    shader_interface_info.descriptor_size_cbv_srv_uav = d3d12_device_get_descriptor_handle_increment_size(
            object->device, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    shader_interface_info.raw_uav_counter_offset = object->device->bindless_state.heap.uav_counter_embedded_offset;
    shader_interface_info.descriptor_size_sampler = d3d12_device_get_descriptor_handle_increment_size(
            object->device, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);

    compat_global_signature = variant->global_root_signature;

    if (!compat_global_signature)
    {
        /* We have to create a dummy root signature in this scenario.
         * Add a special entry point for this since otherwise we have to serialize root signatures
         * to dummy blobs and stuff which is only defined in d3d12.dll and the outer modules that
         * we shouldn't have access to. */
        if (FAILED(hr = d3d12_root_signature_create_empty(object->device, &default_global_root_signature)))
            return E_OUTOFMEMORY;
        compat_global_signature = default_global_root_signature;
        d3d12_root_signature_inc_ref(variant->global_root_signature = compat_global_signature);
        ID3D12RootSignature_Release(&default_global_root_signature->ID3D12RootSignature_iface);
    }

    RT_TRACE("Compiling for Global Root Signature (hash %016"PRIx64") (layout hash %016"PRIx64").\n",
            compat_global_signature->pso_compatibility_hash,
            compat_global_signature->layout_compatibility_hash);

    local_static_sampler_bindings = NULL;
    local_static_sampler_bindings_count = 0;
    local_static_sampler_bindings_size = 0;
    variant->local_static_sampler.set_index = compat_global_signature ?
            compat_global_signature->raygen.num_set_layouts : 0;

    if (object->device->debug_ring.active)
        data->spec_info_buffer = vkd3d_calloc(data->entry_points_count, sizeof(*data->spec_info_buffer));

    global_rt_create_flags = vkd3d_atomic_uint64_load_explicit(
            &object->device->vendor_hacks.global_ray_tracing_pipeline_create_flags,
            vkd3d_memory_order_relaxed);
    rtpso_has_omm =
            (object->pipeline_config.Flags & D3D12_RAYTRACING_PIPELINE_FLAG_ALLOW_OPACITY_MICROMAPS) ||
            (global_rt_create_flags & VK_PIPELINE_CREATE_2_RAY_TRACING_OPACITY_MICROMAP_BIT_KHR);

    for (i = 0; i < data->entry_points_count; i++)
    {
        struct d3d12_root_signature *per_entry_global_signature;
        struct d3d12_root_signature *local_signature;

        entry = &data->entry_points[i];

        /* We have already compiled this entry point. */
        if (entry->pipeline_variant_index != UINT32_MAX)
            continue;

        /* Skip any entry point that is incompatible, we'll compile it another iteration. */
        per_entry_global_signature = d3d12_state_object_pipeline_data_get_root_signature(
                VKD3D_SHADER_SUBOBJECT_KIND_GLOBAL_ROOT_SIGNATURE, data, entry);
        if (!d3d12_root_signature_is_layout_compatible(variant->global_root_signature, per_entry_global_signature))
            continue;

        RT_TRACE("Compiling entry point: %s (stage = #%x).\n",
                debugstr_w(entry->plain_entry_point ? entry->plain_entry_point : entry->mangled_entry_point),
                entry->stage);

        local_signature = d3d12_state_object_pipeline_data_get_root_signature(
                VKD3D_SHADER_SUBOBJECT_KIND_LOCAL_ROOT_SIGNATURE, data, entry);
        local_bindings = NULL;

        if (per_entry_global_signature)
        {
            /* We might have different bindings per PSO, even if they are considered pipeline layout compatible.
             * Register/space declaration could differ, but those don't change the Vulkan pipeline layout. */
            shader_interface_info.flags = d3d12_root_signature_get_shader_interface_flags(
                    per_entry_global_signature, VKD3D_PIPELINE_TYPE_RAY_TRACING);
            shader_interface_info.descriptor_tables.offset = per_entry_global_signature->descriptor_table_offset;
            shader_interface_info.descriptor_tables.count = per_entry_global_signature->descriptor_table_count;
            shader_interface_info.bindings = per_entry_global_signature->bindings;
            shader_interface_info.binding_count = per_entry_global_signature->binding_count;
            shader_interface_info.push_constant_buffers = per_entry_global_signature->root_constants;
            shader_interface_info.push_constant_buffer_count = per_entry_global_signature->root_constant_count;
            /* TODO: EXTENDED_DEBUG_UTILS mapping. */
            shader_interface_info.push_constant_ubo_binding = &per_entry_global_signature->push_constant_ubo_binding;
            shader_interface_info.offset_buffer_binding = &per_entry_global_signature->offset_buffer_binding;
#ifdef VKD3D_ENABLE_DESCRIPTOR_QA
            shader_interface_info.descriptor_qa_payload_binding = &per_entry_global_signature->descriptor_qa_payload_binding;
            shader_interface_info.descriptor_qa_control_binding = &per_entry_global_signature->descriptor_qa_control_binding;
#endif
        }
        else
        {
            shader_interface_info.flags = 0;
            shader_interface_info.push_constant_buffer_count = 0;
            shader_interface_info.binding_count = 0;
        }

        if (rtpso_has_omm)
            shader_interface_info.flags |= VKD3D_SHADER_INTERFACE_RAYTRACING_OPACITY_MICROMAP;

        if (local_signature)
        {
            RT_TRACE("  Local root signature: (hash %016"PRIx64") (compat hash %016"PRIx64").\n",
                    local_signature->pso_compatibility_hash,
                    local_signature->layout_compatibility_hash);

            shader_interface_local_info.local_root_parameters = local_signature->parameters;
            shader_interface_local_info.local_root_parameter_count = local_signature->parameter_count;
            shader_interface_local_info.shader_record_constant_buffers = local_signature->root_constants;
            shader_interface_local_info.shader_record_buffer_count = local_signature->root_constant_count;

            if (!d3d12_device_use_descriptor_heap(object->device) && local_signature->static_sampler_count)
            {
                /* If we have static samplers, we need to add additional bindings. */
                shader_interface_local_info.binding_count = local_signature->binding_count + local_signature->static_sampler_count;
                local_bindings = vkd3d_malloc(sizeof(*local_bindings) * shader_interface_local_info.binding_count);
                shader_interface_local_info.bindings = local_bindings;

                d3d12_state_object_append_local_static_samplers(variant,
                        &local_static_sampler_bindings,
                        &local_static_sampler_bindings_size, &local_static_sampler_bindings_count,
                        local_bindings,
                        local_signature->static_samplers_desc, local_signature->static_samplers,
                        local_signature->static_sampler_count);

                memcpy(local_bindings + local_signature->static_sampler_count, local_signature->bindings,
                        sizeof(*local_bindings) * local_signature->binding_count);
            }
            else
            {
                /* Heap already bakes in static sampler binding information at root signature time. */
                shader_interface_local_info.bindings = local_signature->bindings;
                shader_interface_local_info.binding_count = local_signature->binding_count;
            }

            /* Promote state which might only be active in local root signature. */
            shader_interface_info.flags |= d3d12_root_signature_get_shader_interface_flags(local_signature, VKD3D_PIPELINE_TYPE_RAY_TRACING);

            if (!per_entry_global_signature)
            {
                /* We won't have any root signature with push descriptors.
                 * This is a potential hole, but ray tracing shaders without a global root
                 * signature is questionable at best.
                 * The outer raygen shader will usually be the one with true side effects. */
                shader_interface_info.flags &= ~VKD3D_SHADER_INTERFACE_INSTRUCTION_QA_BUFFER;
            }

            if (local_signature->raygen.flags & (VKD3D_ROOT_SIGNATURE_USE_SSBO_OFFSET_BUFFER | VKD3D_ROOT_SIGNATURE_USE_TYPED_OFFSET_BUFFER))
                shader_interface_info.offset_buffer_binding = &local_signature->offset_buffer_binding;
        }
        else
        {
            RT_TRACE("  Local root signature: N/A\n");
            memset(&shader_interface_local_info, 0, sizeof(shader_interface_local_info));
        }

        if (vkd3d_stage_is_global_group(entry->stage))
        {
            /* Directly export this as a group. */
            vkd3d_array_reserve((void **) &data->exports, &data->exports_size,
                    data->exports_count + 1, sizeof(*data->exports));

            export = &data->exports[data->exports_count];

            if (object->flags & D3D12_STATE_OBJECT_FLAG_ALLOW_LOCAL_DEPENDENCIES_ON_EXTERNAL_DEFINITIONS)
            {
                /* Cannot pilfer since we might have to keep entry[] alive. */
                export->mangled_export = entry->mangled_entry_point ? vkd3d_wstrdup(entry->mangled_entry_point) : NULL;
                export->plain_export = entry->plain_entry_point ? vkd3d_wstrdup(entry->plain_entry_point) : NULL;
            }
            else
            {
                /* Pilfer */
                export->mangled_export = entry->mangled_entry_point;
                export->plain_export = entry->plain_entry_point;
                entry->mangled_entry_point = NULL;
                entry->plain_entry_point = NULL;
            }

            export->pipeline_variant_index = pipeline_variant_index;
            export->per_variant_group_index = data->groups_count;
            export->general_stage_index = data->stages_count;
            export->closest_stage_index = VK_SHADER_UNUSED_KHR;
            export->anyhit_stage_index = VK_SHADER_UNUSED_KHR;
            export->intersection_stage_index = VK_SHADER_UNUSED_KHR;
            export->inherited_collection_index = -1;
            export->inherited_collection_export_index = 0;
            export->general_stage = entry->stage;

            vkd3d_array_reserve((void **) &data->groups, &data->groups_size,
                    data->groups_count + 1, sizeof(*data->groups));

            d3d12_state_object_build_group_create_info(&data->groups[data->groups_count],
                    VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR,
                    export);

            data->exports_count++;
            data->groups_count++;
        }

        entry->pipeline_variant_index = pipeline_variant_index;
        entry->stage_index = data->stages_count;

        vkd3d_array_reserve((void **)&data->stages, &data->stages_size,
                data->stages_count + 1, sizeof(*data->stages));
        stage = &data->stages[data->stages_count];
        stage->sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stage->pNext = NULL;
        stage->flags = 0;
        stage->stage = entry->stage;
        stage->module = VK_NULL_HANDLE;
        stage->pName = "main";
        stage->pSpecializationInfo = NULL;

        if (d3d12_device_use_descriptor_heap(object->device))
        {
            /* Need mapping structs. This is rather rare, so don't refactor a bunch of stuff
             * to support inline append these mappings. */
            struct d3d12_root_signature *empty_rs = NULL;
            if (!per_entry_global_signature && local_signature)
                if (FAILED(d3d12_root_signature_create_empty(object->device, &empty_rs)))
                    return E_OUTOFMEMORY;

            if (local_signature)
            {
                /* Need a fused mapping table. */
                struct vkd3d_fused_root_signature_mappings *fused =
                        d3d12_state_object_fuse_root_signature_mappings(
                            empty_rs ? empty_rs : per_entry_global_signature, local_signature);
                vk_prepend_struct(stage, &fused->mapping_info);
                vkd3d_array_reserve((void **)&data->scratch_allocs, &data->scratch_allocs_size,
                    data->scratch_allocs_count + 1, sizeof(*data->scratch_allocs));
                data->scratch_allocs[data->scratch_allocs_count++] = fused;
            }
            else if (per_entry_global_signature)
            {
                stage->pNext = &per_entry_global_signature->heap.mapping_info;
            }

            if (empty_rs)
                ID3D12RootSignature_Release(&empty_rs->ID3D12RootSignature_iface);
        }

        memset(&dxil, 0, sizeof(dxil));
        memset(&spirv, 0, sizeof(spirv));

        /* TODO: If we're exporting multiple entry points from one DXIL library,
         * we can amortize the parsing cost. */
        dxil.code = data->dxil_libraries[entry->identifier]->DXILLibrary.pShaderBytecode;
        dxil.size = data->dxil_libraries[entry->identifier]->DXILLibrary.BytecodeLength;

        shader_interface_info.flags |= vkd3d_descriptor_debug_get_shader_interface_flags(
                object->device->descriptor_qa_global_info,
                dxil.code, dxil.size);

        {
            size_t entry_ext_count = d3d12_state_object_select_scoped_helpers(data,
                    ext_funcs, ext_funcs_count, entry->helper_scope_id,
                    scoped_ext_funcs, scoped_indices);
            compile_ret = vkd3d_shader_compile_dxil_export_ex(&dxil, entry->real_entry_point, entry->debug_entry_point,
                    entry_ext_count ? scoped_ext_funcs : NULL, entry_ext_count,
                    &spirv, NULL,
                    &shader_interface_info, &shader_interface_local_info, &compile_args);
        }
        if (compile_ret != VKD3D_OK)
        {
            vkd3d_free(local_bindings);

            /* amdgpu-wddm fork (BD-231): in a COLLECTION that allows local dependencies on external definitions,
             * an export that does not convert (usually a binding that only the containing pipeline provides) is
             * left out of this collection's pipeline and compiled from source at the link. Every other export
             * keeps its compiled group and its shader identifier. A hit group that imports this entry point is
             * left out too (its stage index is VK_SHADER_UNUSED_KHR below). */
            if (data->defer_failed_entries && compile_ret != VKD3D_ERROR_OUT_OF_MEMORY)
            {
                WARN("Deferring DXIL export %s (%s) of COLLECTION to the containing state object.\n",
                        entry->real_entry_point, entry->debug_entry_point);
                if (vkd3d_stage_is_global_group(entry->stage))
                {
                    /* Take back the group and the export that were added for this entry point above. */
                    data->exports_count--;
                    vkd3d_free(data->exports[data->exports_count].mangled_export);
                    vkd3d_free(data->exports[data->exports_count].plain_export);
                    data->exports[data->exports_count].mangled_export = NULL;
                    data->exports[data->exports_count].plain_export = NULL;
                    data->groups_count--;
                }
                entry->pipeline_variant_index = UINT32_MAX;
                entry->stage_index = UINT32_MAX;
                data->deferred_entries_count++;
                continue;
            }

            ERR("Failed to convert DXIL export: %s (%s)\n",
                    entry->real_entry_point, entry->debug_entry_point);
            /* Deviation from upstream, which answers E_OUTOFMEMORY for every conversion failure: only an
             * allocation failure is E_OUTOFMEMORY. A binding that no root signature of the object meets
             * (an unresolved local dependency) fails the conversion too, and d3d12_state_object_init defers
             * a COLLECTION with ALLOW_LOCAL_DEPENDENCIES_ON_EXTERNAL_DEFINITIONS for every failure except
             * E_OUTOFMEMORY (BD-231). */
            return compile_ret == VKD3D_ERROR_OUT_OF_MEMORY ? E_OUTOFMEMORY : E_INVALIDARG;
        }

        if ((spirv.meta.flags & VKD3D_SHADER_META_FLAG_REPLACED) && data->spec_info_buffer)
        {
            vkd3d_shader_debug_ring_init_spec_constant(object->device, &data->spec_info_buffer[i], spirv.meta.hash);
            stage->pSpecializationInfo = &data->spec_info_buffer[i].spec_info;
        }

        RT_TRACE("  DXIL hash: %016"PRIx64".\n", spirv.meta.hash);

#ifdef VKD3D_ENABLE_BREADCRUMBS
        vkd3d_array_reserve((void**)&object->breadcrumb_shaders, &object->breadcrumb_shaders_size,
                object->breadcrumb_shaders_count + 1, sizeof(*object->breadcrumb_shaders));
        object->breadcrumb_shaders[object->breadcrumb_shaders_count].hash = spirv.meta.hash;
        object->breadcrumb_shaders[object->breadcrumb_shaders_count].stage = entry->stage;
        snprintf(object->breadcrumb_shaders[object->breadcrumb_shaders_count].name,
                sizeof(object->breadcrumb_shaders[object->breadcrumb_shaders_count].name),
                "%s", entry->debug_entry_point);
        object->breadcrumb_shaders_count++;
#endif

        vkd3d_free(local_bindings);
        if (!d3d12_device_validate_shader_meta_for_stage(object->device, stage->stage, &spirv.meta))
        {
            vkd3d_shader_free_shader_code(&spirv);
            return E_INVALIDARG;
        }

        if (FAILED(hr = d3d12_pipeline_state_create_shader_module(object->device, &stage->module, &spirv, stage->stage)))
        {
            vkd3d_shader_free_shader_code(&spirv);
            return hr;
        }

        if (spirv.meta.flags & VKD3D_SHADER_META_FLAG_USES_SUBGROUP_OPERATIONS)
        {
            stage->flags |= VK_PIPELINE_SHADER_STAGE_CREATE_ALLOW_VARYING_SUBGROUP_SIZE_BIT;
        }

        vkd3d_shader_free_shader_code(&spirv);
        if (!stage->module)
            return E_OUTOFMEMORY;

        data->stages_count++;
    }

    for (i = 0; i < data->hit_groups_count; i++)
    {
        hit_group = data->hit_groups[i];

        /* Directly export this as a group. */
        vkd3d_array_reserve((void **) &data->exports, &data->exports_size,
                data->exports_count + 1, sizeof(*data->exports));

        export = &data->exports[data->exports_count];
        export->mangled_export = NULL;
        export->per_variant_group_index = data->groups_count;
        export->general_stage = VK_SHADER_STAGE_ALL; /* ignored */

        export->general_stage_index = VK_SHADER_UNUSED_KHR;
        export->closest_stage_index =
                d3d12_state_object_pipeline_data_find_entry(data, variant,
                        pipeline_variant_index, hit_group->ClosestHitShaderImport);
        export->intersection_stage_index =
                d3d12_state_object_pipeline_data_find_entry(data, variant,
                        pipeline_variant_index, hit_group->IntersectionShaderImport);
        export->anyhit_stage_index =
                d3d12_state_object_pipeline_data_find_entry(data, variant,
                        pipeline_variant_index, hit_group->AnyHitShaderImport);

        /* If this hit group does not belong to this global root signature,
         * we'll get VK_SHADER_UNUSED_KHR for the shader references. */
        if ((hit_group->ClosestHitShaderImport && export->closest_stage_index == VK_SHADER_UNUSED_KHR) ||
                (hit_group->IntersectionShaderImport && export->intersection_stage_index == VK_SHADER_UNUSED_KHR) ||
                (hit_group->AnyHitShaderImport && export->anyhit_stage_index == VK_SHADER_UNUSED_KHR))
        {
            continue;
        }

        export->plain_export = vkd3d_wstrdup(hit_group->HitGroupExport);

        vkd3d_array_reserve((void **) &data->groups, &data->groups_size,
                data->groups_count + 1, sizeof(*data->groups));

        d3d12_state_object_build_group_create_info(&data->groups[data->groups_count],
                hit_group->Type == D3D12_HIT_GROUP_TYPE_TRIANGLES ?
                        VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR :
                        VK_RAY_TRACING_SHADER_GROUP_TYPE_PROCEDURAL_HIT_GROUP_KHR,
                export);

        export->pipeline_variant_index = pipeline_variant_index;
        export->per_variant_group_index = data->groups_count;

        export->inherited_collection_index = -1;
        export->inherited_collection_export_index = 0;
        data->exports_count += 1;
        data->groups_count += 1;
    }

    /* Adding libraries will implicitly consume indices.
     * Need to keep track of this so we can assign the correct export.
     * This is relevant when querying shader group handles. */
    pstage_offset = data->stages_count;
    pgroup_offset = data->groups_count;

    for (i = 0; i < data->collections_count; i++)
    {
        const struct d3d12_rt_state_object_variant *collection_variant;
        uint32_t collection_variant_index;
        collection = &data->collections[i];

        /* Only include pipeline libraries which are compatible with current global root signature. */
        collection_variant_index = d3d12_state_object_find_collection_variant(variant, collection->object);
        if (collection_variant_index == UINT32_MAX)
            continue;

        collection_variant = &collection->object->pipelines[collection_variant_index];

        /* Skip degenerates. */
        if (!collection_variant->pipeline_library)
            continue;

        if (collection->num_exports)
            num_groups_to_export = collection->num_exports;
        else
            num_groups_to_export = collection->object->exports_count;

        for (j = 0; j < num_groups_to_export; j++)
        {
            size_t match_begin, match_end, k;

            if (collection->num_exports == 0)
            {
                match_begin = j;
                match_end = j + 1;
            }
            else
            {
                match_begin = 0;
                match_end = collection->object->exports_count;
            }

            for (k = match_begin; k < match_end; k++)
            {
                const struct d3d12_rt_state_object_identifier *input_export = &collection->object->exports[k];

                if (collection->num_exports != 0)
                {
                    const WCHAR *original_export = collection->exports[j].ExportToRename
                            ? collection->exports[j].ExportToRename
                            : collection->exports[j].Name;

                    if (!vkd3d_export_strequal(original_export, input_export->mangled_export) &&
                            !vkd3d_export_strequal(original_export, input_export->plain_export))
                        continue;
                }

                /* An export might not be compatible with this global root signature. */
                if (input_export->pipeline_variant_index != collection_variant_index)
                    continue;

                if (collection->deduplicate_existing_exports &&
                        collection->num_exports == 0 &&
                        d3d12_state_object_export_name_exists(data,
                                input_export->plain_export, input_export->mangled_export))
                    continue;

                if (!vkd3d_array_reserve((void **)&data->exports, &data->exports_size,
                        data->exports_count + 1, sizeof(*data->exports)))
                    return E_OUTOFMEMORY;

                export = &data->exports[data->exports_count];
                memset(export, 0, sizeof(*export));

                if (collection->num_exports == 0 || !collection->exports[j].ExportToRename)
                {
                    bool select_mangled_only = collection->num_exports != 0 &&
                            vkd3d_export_is_mangled_w(collection->exports[j].Name);

                    if (!select_mangled_only && input_export->plain_export)
                        export->plain_export = vkd3d_wstrdup(input_export->plain_export);
                    if (input_export->mangled_export)
                        export->mangled_export = vkd3d_wstrdup(input_export->mangled_export);
                    else if (select_mangled_only)
                        export->mangled_export = vkd3d_wstrdup(collection->exports[j].Name);
                }
                else if (vkd3d_export_is_mangled_w(collection->exports[j].Name))
                {
                    export->plain_export = NULL;
                    export->mangled_export = vkd3d_wstrdup(collection->exports[j].Name);
                }
                else
                {
                    export->plain_export = vkd3d_wstrdup(collection->exports[j].Name);
                    export->mangled_export = NULL;
                }

                export->general_stage_index = input_export->general_stage_index;
                export->closest_stage_index = input_export->closest_stage_index;
                export->anyhit_stage_index = input_export->anyhit_stage_index;
                export->intersection_stage_index = input_export->intersection_stage_index;
                export->general_stage = input_export->general_stage;

                if (export->general_stage_index != VK_SHADER_UNUSED_KHR)
                    export->general_stage_index += pstage_offset;
                if (export->closest_stage_index != VK_SHADER_UNUSED_KHR)
                    export->closest_stage_index += pstage_offset;
                if (export->anyhit_stage_index != VK_SHADER_UNUSED_KHR)
                    export->anyhit_stage_index += pstage_offset;
                if (export->intersection_stage_index != VK_SHADER_UNUSED_KHR)
                    export->intersection_stage_index += pstage_offset;

                /* If we inherited from a real pipeline, we must observe the rules of AddToStateObject().
                 * SBT pointer must be invariant as well as its contents.
                 * Vulkan does not guarantee this without VK_EXT_pipeline_library_group_handles,
                 * but we can validate and accept the pipeline if implementation happens to satisfy this rule. */
                if (collection->object->type == D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE ||
                        object->device->device_info.pipeline_library_group_handles_features.pipelineLibraryGroupHandles)
                {
                    export->inherited_collection_index = (int)i;
                }
                else
                    export->inherited_collection_index = -1;
                export->inherited_collection_export_index = (uint32_t)k;

                export->pipeline_variant_index = pipeline_variant_index;
                export->per_variant_group_index = pgroup_offset + input_export->per_variant_group_index;

                data->exports_count += 1;
            }
        }

        if ((object->flags & (D3D12_STATE_OBJECT_FLAG_ALLOW_EXTERNAL_DEPENDENCIES_ON_LOCAL_DEFINITIONS |
                D3D12_STATE_OBJECT_FLAG_ALLOW_STATE_OBJECT_ADDITIONS)) &&
                collection->object->entry_points_count)
        {
            if (FAILED(hr = d3d12_state_object_collect_inherited_entry_points(data, collection,
                    collection_variant_index, pipeline_variant_index, pstage_offset)))
                return hr;
        }

        vkd3d_array_reserve((void **)&data->vk_libraries, &data->vk_libraries_size,
                data->vk_libraries_count + 1, sizeof(*data->vk_libraries));
        data->vk_libraries[data->vk_libraries_count++] = collection_variant->pipeline_library;

        /* Including a library implicitly adds all their pStages[] and pGroups[]. */
        pgroup_offset += collection_variant->groups_count;
        pstage_offset += collection_variant->stages_count;
    }

    /* Descriptor heaps deal with local root signature samplers entirely through mappings. */
    if (!d3d12_device_use_descriptor_heap(object->device) && local_static_sampler_bindings_count)
    {
        uint64_t hash = hash_fnv1_init();
        hash = hash_fnv1_iterate_u32(hash, local_static_sampler_bindings_count);
        for (i = 0; i < local_static_sampler_bindings_count; i++)
        {
            /* Immutable samplers are deduplicated, so this is fine. */
            hash = hash_fnv1_iterate_u64(hash, (uint64_t)local_static_sampler_bindings[i].pImmutableSamplers[0]);
            hash = hash_fnv1_iterate_u32(hash, local_static_sampler_bindings[i].binding);
            hash = hash_fnv1_iterate_u32(hash, local_static_sampler_bindings[i].stageFlags);
        }

        variant->local_static_sampler.compatibility_hash = hash;
        variant->local_static_sampler.owned_handles = true;

        if (FAILED(hr = vkd3d_create_descriptor_set_layout(object->device, 0, local_static_sampler_bindings_count,
                local_static_sampler_bindings,
                VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT |
                        VK_DESCRIPTOR_SET_LAYOUT_CREATE_EMBEDDED_IMMUTABLE_SAMPLERS_BIT_EXT,
                &variant->local_static_sampler.set_layout)))
        {
            vkd3d_free(local_static_sampler_bindings);
            return hr;
        }

        vkd3d_free(local_static_sampler_bindings);

        if (compat_global_signature)
        {
            if (FAILED(hr = d3d12_root_signature_create_local_static_samplers_layout(compat_global_signature,
                    variant->local_static_sampler.set_layout, &variant->local_static_sampler.pipeline_layout)))
                return hr;
        }
        else
        {
            if (FAILED(hr = vkd3d_create_pipeline_layout(object->device, 1, &variant->local_static_sampler.set_layout,
                    0, NULL, &variant->local_static_sampler.pipeline_layout)))
                return hr;
        }

        /* Implicitly allocated and bound if we have descriptor buffer support. */
        if (!d3d12_device_uses_descriptor_buffers(object->device))
        {
            if (FAILED(hr = vkd3d_sampler_state_allocate_descriptor_set(&object->device->sampler_state,
                    object->device, variant->local_static_sampler.set_layout,
                    &variant->local_static_sampler.desc_set, &variant->local_static_sampler.desc_pool)))
                return hr;
        }
    }

    /* If we have collections, we need to make sure that every pipeline layout is compatible.
     * We validate that global root signature is compatible, so we only need to ensure the
     * local root signature is either unused (compatible with appended local sampler sets)
     * or the same compat hash. */
    for (i = 0; i < data->collections_count; i++)
    {
        struct d3d12_rt_state_object *child = data->collections[i].object;
        const struct d3d12_rt_state_object_variant *collection_variant;
        uint32_t collection_variant_index;

        /* Only include pipeline libraries which are compatible with current global root signature. */
        collection_variant_index = d3d12_state_object_find_collection_variant(variant, child);
        if (collection_variant_index == UINT32_MAX)
            continue;

        collection_variant = &child->pipelines[collection_variant_index];

        /* All of this is irrelevant in descriptor heap since it's all layout-less. */

        if (collection_variant->local_static_sampler.pipeline_layout && !variant->local_static_sampler.pipeline_layout)
        {
            /* Borrow these handles. */
            variant->local_static_sampler.pipeline_layout = collection_variant->local_static_sampler.pipeline_layout;
            variant->local_static_sampler.desc_set = collection_variant->local_static_sampler.desc_set;
            variant->local_static_sampler.set_layout = collection_variant->local_static_sampler.set_layout;
            variant->local_static_sampler.compatibility_hash = collection_variant->local_static_sampler.compatibility_hash;
        }

        if (collection_variant->local_static_sampler.pipeline_layout)
        {
            if (collection_variant->local_static_sampler.compatibility_hash !=
                    variant->local_static_sampler.compatibility_hash)
            {
                FIXME("COLLECTION and RTPSO declares local static sampler set layouts with different definitions. "
                      "This is unsupported.\n");
                return E_NOTIMPL;
            }
        }
    }

    memset(&flags2, 0, sizeof(flags2));
    flags2.sType = VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO;

    memset(&pipeline_create_info, 0, sizeof(pipeline_create_info));
    pipeline_create_info.sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR;

    /* If we allow state object additions, we must first lower this pipeline to a library, and
     * then link it to itself so we can use it a library in subsequent PSO creations, but we
     * must also be able to trace rays from the library. */
    if (object->type == D3D12_STATE_OBJECT_TYPE_COLLECTION ||
            (object->flags & D3D12_STATE_OBJECT_FLAG_ALLOW_STATE_OBJECT_ADDITIONS))
        flags2.flags |= VK_PIPELINE_CREATE_2_LIBRARY_BIT_KHR;

    if (variant->local_static_sampler.pipeline_layout)
        pipeline_create_info.layout = variant->local_static_sampler.pipeline_layout;
    else
        pipeline_create_info.layout = compat_global_signature->raygen.vk_pipeline_layout;

    pipeline_create_info.basePipelineHandle = VK_NULL_HANDLE;
    pipeline_create_info.basePipelineIndex = -1;
    pipeline_create_info.pGroups = data->groups;
    pipeline_create_info.groupCount = data->groups_count;
    pipeline_create_info.pStages = data->stages;
    pipeline_create_info.stageCount = data->stages_count;
    pipeline_create_info.pLibraryInfo = &library_info;
    pipeline_create_info.pLibraryInterface = &interface_create_info;
    pipeline_create_info.pDynamicState = &dynamic_state;
    pipeline_create_info.maxPipelineRayRecursionDepth = object->pipeline_config.MaxTraceRecursionDepth;

    if (object->pipeline_config.Flags & D3D12_RAYTRACING_PIPELINE_FLAG_SKIP_TRIANGLES)
        flags2.flags |= VK_PIPELINE_CREATE_2_RAY_TRACING_SKIP_TRIANGLES_BIT_KHR;
    if (object->pipeline_config.Flags & D3D12_RAYTRACING_PIPELINE_FLAG_SKIP_PROCEDURAL_PRIMITIVES)
        flags2.flags |= VK_PIPELINE_CREATE_2_RAY_TRACING_SKIP_AABBS_BIT_KHR;
    if (object->pipeline_config.Flags & D3D12_RAYTRACING_PIPELINE_FLAG_ALLOW_OPACITY_MICROMAPS)
        flags2.flags |= VK_PIPELINE_CREATE_2_RAY_TRACING_OPACITY_MICROMAP_BIT_KHR;

    flags2.flags |= global_rt_create_flags;

    library_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR;
    library_info.pNext = NULL;
    library_info.libraryCount = data->vk_libraries_count;
    library_info.pLibraries = data->vk_libraries;

    /* Degenerate RTPSO. Eliminate it.
     * Can happen if we add a global root signature that is never referenced.
     * No group is okay if we're exposing individual entry points with
     * ALLOW_EXTERNAL_DEPENDENCIES_ON_LOCAL_DEFINITIONS. */
    if (pstage_offset == 0)
        return S_OK;

    interface_create_info.sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_INTERFACE_CREATE_INFO_KHR;
    interface_create_info.pNext = NULL;
    interface_create_info.maxPipelineRayPayloadSize = object->shader_config.MaxPayloadSizeInBytes;
    interface_create_info.maxPipelineRayHitAttributeSize = object->shader_config.MaxAttributeSizeInBytes;

    if (object->pipeline_config.MaxTraceRecursionDepth >
            object->device->device_info.ray_tracing_pipeline_properties.maxRayRecursionDepth)
    {
        /* We cannot do anything about this, since we let sub-minspec devices through,
         * and this content actually tries to use recursion. */
        ERR("MaxTraceRecursionDepth %u exceeds device limit of %u.\n",
                object->pipeline_config.MaxTraceRecursionDepth,
                object->device->device_info.ray_tracing_pipeline_properties.maxRayRecursionDepth);
        return E_INVALIDARG;
    }

    dynamic_state.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dynamic_state.pNext = NULL;
    dynamic_state.flags = 0;
    dynamic_state.dynamicStateCount = 1;
    dynamic_state.pDynamicStates = dynamic_states;

    creating_library = !!(flags2.flags & VK_PIPELINE_CREATE_2_LIBRARY_BIT_KHR);

    if (d3d12_device_use_descriptor_heap(object->device))
        flags2.flags |= VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT;
    else if (d3d12_device_uses_descriptor_buffers(object->device))
        flags2.flags |= VK_PIPELINE_CREATE_2_DESCRIPTOR_BUFFER_BIT_EXT;

    if (flags2.flags)
        vk_prepend_struct(&pipeline_create_info, &flags2);

    TRACE("Calling vkCreateRayTracingPipelinesKHR.\n");

    /* amdgpu-wddm fork: the device's persisted driver cache (VK_NULL_HANDLE when there is none). */
    probe_stage_count = pipeline_create_info.stageCount;
    probe_stages = pipeline_create_info.pStages;
    /* amdgpu-wddm fork: admit only a few driver compiles at once (struct vkd3d_pipeline_compile_limiter). Ray
     * tracing pipelines are few and heavy, so this one takes a slot without a cache probe first. */
    vkd3d_compile_slot_begin(&slot, object->device, false);
    vkd3d_driver_cache_probe_begin(&object->device->disk_cache, &probe, &pipeline_create_info);
    vr = VK_CALL(vkCreateRayTracingPipelinesKHR(object->device->vk_device, VK_NULL_HANDLE,
            object->device->disk_cache.vk_pipeline_cache, 1, &pipeline_create_info, NULL,
            creating_library ? &variant->pipeline_library : &variant->pipeline));
    vkd3d_compile_slot_end(&slot);
    vkd3d_driver_cache_probe_end(&object->device->disk_cache, &probe, creating_library ? "rt-lib" : "rt",
            object->device->disk_cache.vk_pipeline_cache, vr, pipeline_create_info.groupCount,
            NULL, probe_stage_count, probe_stages);

    if (vr == VK_SUCCESS && (object->flags & D3D12_STATE_OBJECT_FLAG_ALLOW_STATE_OBJECT_ADDITIONS) &&
            object->type == D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE)
    {
        /* It is valid to inherit pipeline libraries into other pipeline libraries. */
        flags2.flags &= ~VK_PIPELINE_CREATE_2_LIBRARY_BIT_KHR;

        pipeline_create_info.pStages = NULL;
        pipeline_create_info.pGroups = NULL;
        pipeline_create_info.stageCount = 0;
        pipeline_create_info.groupCount = 0;
        library_info.libraryCount = 1;
        library_info.pLibraries = &variant->pipeline_library;

        /* Self-link the pipeline library. */
        vkd3d_compile_slot_begin(&slot, object->device, false);
        vkd3d_driver_cache_probe_begin(&object->device->disk_cache, &probe, &pipeline_create_info);
        vr = VK_CALL(vkCreateRayTracingPipelinesKHR(object->device->vk_device, VK_NULL_HANDLE,
                object->device->disk_cache.vk_pipeline_cache, 1, &pipeline_create_info, NULL, &variant->pipeline));
        vkd3d_compile_slot_end(&slot);
        vkd3d_driver_cache_probe_end(&object->device->disk_cache, &probe, "rt-selflink",
                object->device->disk_cache.vk_pipeline_cache, vr, 0, NULL, probe_stage_count, probe_stages);
    }

    if (vr == VK_SUCCESS)
        vkd3d_pipeline_library_driver_cache_notify(&object->device->disk_cache);
    TRACE("Completed vkCreateRayTracingPipelinesKHR.\n");

    if (vr)
        return hresult_from_vk_result(vr);

    /* Always set this, since parent needs to be able to offset pStages[] and pGroups[]. */
    variant->stages_count = pstage_offset;
    variant->groups_count = pgroup_offset;

    return S_OK;
}

static HRESULT d3d12_state_object_compile_pipeline_variant(struct d3d12_rt_state_object *object,
        unsigned pipeline_variant_index,
        struct d3d12_rt_state_object_pipeline_data *data)
{
    struct vkd3d_shader_external_function *scoped_ext_funcs = NULL;
    struct vkd3d_shader_external_function *ext_funcs = NULL;
    struct vkd3d_shader_code *ext_dxil_codes = NULL;
    size_t *scoped_indices = NULL;
    char **ext_strings = NULL;
    size_t ext_strings_count = 0;
    size_t ext_funcs_count = data->helper_functions_count;
    HRESULT hr = S_OK;
    size_t i;

    if (ext_funcs_count)
    {
        if (!(ext_funcs = vkd3d_calloc(ext_funcs_count, sizeof(*ext_funcs))) ||
                !(scoped_ext_funcs = vkd3d_calloc(ext_funcs_count, sizeof(*scoped_ext_funcs))) ||
                !(scoped_indices = vkd3d_calloc(ext_funcs_count, sizeof(*scoped_indices))) ||
                !(ext_dxil_codes = vkd3d_calloc(ext_funcs_count, sizeof(*ext_dxil_codes))) ||
                !(ext_strings = vkd3d_calloc(ext_funcs_count * 2, sizeof(*ext_strings))))
        {
            hr = E_OUTOFMEMORY;
            goto cleanup;
        }

        for (i = 0; i < ext_funcs_count; i++)
        {
            const struct d3d12_rt_helper_function *hf = &data->helper_functions[i];

            ext_dxil_codes[i].code = hf->blob->code;
            ext_dxil_codes[i].size = hf->blob->size;
            ext_funcs[i].dxil = &ext_dxil_codes[i];
            ext_funcs[i].defined_name = hf->real_name;

            if (hf->mangled_export)
            {
                char *utf8 = vkd3d_strdup_w_utf8(hf->mangled_export, 0);
                if (!utf8)
                {
                    hr = E_OUTOFMEMORY;
                    goto cleanup;
                }
                ext_strings[ext_strings_count++] = utf8;
                ext_funcs[i].exported_mangled_name = utf8;
            }
            if (hf->plain_export)
            {
                char *utf8 = vkd3d_strdup_w_utf8(hf->plain_export, 0);
                if (!utf8)
                {
                    hr = E_OUTOFMEMORY;
                    goto cleanup;
                }
                ext_strings[ext_strings_count++] = utf8;
                ext_funcs[i].exported_plain_name = utf8;
            }
        }
    }

    hr = d3d12_state_object_compile_pipeline_variant_inner(object, pipeline_variant_index, data,
            ext_funcs, ext_funcs_count, scoped_ext_funcs, scoped_indices);

cleanup:
    for (i = 0; i < ext_strings_count; i++)
        vkd3d_free(ext_strings[i]);
    vkd3d_free(ext_strings);
    vkd3d_free(ext_dxil_codes);
    vkd3d_free(scoped_indices);
    vkd3d_free(scoped_ext_funcs);
    vkd3d_free(ext_funcs);
    return hr;
}

static void d3d12_state_object_add_global_root_signature_variant(
        struct d3d12_rt_state_object *object, struct d3d12_root_signature *rs)
{
    unsigned int i;
    for (i = 0; i < object->pipelines_count; i++)
        if (d3d12_root_signature_is_layout_compatible(object->pipelines[i].global_root_signature, rs))
            return;

    vkd3d_array_reserve((void **)&object->pipelines, &object->pipelines_size,
            object->pipelines_count + 1, sizeof(*object->pipelines));
    memset(&object->pipelines[object->pipelines_count], 0, sizeof(object->pipelines[object->pipelines_count]));
    assert(rs);
    d3d12_root_signature_inc_ref(object->pipelines[object->pipelines_count].global_root_signature = rs);
    object->pipelines_count++;
}

static void d3d12_state_object_collect_variants(struct d3d12_rt_state_object *object,
        const struct d3d12_rt_state_object_pipeline_data *data)
{
    const struct d3d12_rt_state_object_variant *variant;
    unsigned int i, j;

    /* Always allocate an entry for NULL global root signature.
     * If an entry point happens to be associated with NULL due to conflicts,
     * we have a fallback. Usually, this variant will be eliminated after parsing. */
    object->pipelines_count = 1;
    vkd3d_array_reserve((void **)&object->pipelines, &object->pipelines_size,
            object->pipelines_count, sizeof(*object->pipelines));
    memset(&object->pipelines[0], 0, sizeof(object->pipelines[0]));

    for (i = 0; i < data->associations_count; i++)
        if (data->associations[i].kind == VKD3D_SHADER_SUBOBJECT_KIND_GLOBAL_ROOT_SIGNATURE)
            d3d12_state_object_add_global_root_signature_variant(object, data->associations[i].root_signature);

    /* Forward any global root signatures we pulled from a collection. */
    for (i = 0; i < data->collections_count; i++)
    {
        for (j = 0; j < data->collections[i].object->pipelines_count; j++)
        {
            variant = &data->collections[i].object->pipelines[j];

            /* Skip degenerates. */
            if (variant->pipeline_library)
            {
                d3d12_state_object_add_global_root_signature_variant(
                        object, variant->global_root_signature);
            }
        }
    }
}

static HRESULT d3d12_state_object_init(struct d3d12_rt_state_object *object,
        struct d3d12_device *device,
        const D3D12_STATE_OBJECT_DESC *desc,
        struct d3d12_rt_state_object *parent)
{
    struct d3d12_rt_state_object_pipeline_data data;
    bool preserve_deferred_associations = false;
    bool defer_collection = false;
    bool config_conflict = false;
    HRESULT hr = S_OK;
    unsigned int i;

    object->ID3D12StateObject_iface.lpVtbl = &d3d12_state_object_vtbl;
    object->ID3D12StateObjectProperties1_iface.lpVtbl = &d3d12_state_object_properties_vtbl;
    object->refcount = 1;
    object->internal_refcount = 1;
    object->device = device;
    object->type = desc->Type;

    if (object->type == D3D12_STATE_OBJECT_TYPE_COLLECTION &&
            VKD3D_CONFIG_FLAG_IS_SET(ALLOW_SBT_COLLECTION) &&
            !device->device_info.pipeline_library_group_handles_features.pipelineLibraryGroupHandles)
    {
        /* It seems to be valid to query shader identifiers from a COLLECTION which is pure insanity.
         * We can fake this behavior if we pretend we have ALLOW_STATE_OBJECT_ADDITIONS and RTPSO.
         * We will validate that the "COLLECTION" matches the consuming RTPSO.
         * If the collection does not contain an RGEN shader, we're technically out of spec here. */

        /* If we have pipeline library group handles feature however,
         * we can ignore this workaround and do it properly. */
        INFO("Promoting COLLECTION to RAYTRACING_PIPELINE as workaround.\n");
        object->type = D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE;
        object->flags |= D3D12_STATE_OBJECT_FLAG_ALLOW_STATE_OBJECT_ADDITIONS;
    }

    memset(&data, 0, sizeof(data));

    if (FAILED(hr = d3d12_state_object_parse_subobjects(object, desc, parent, &data)))
    {
        config_conflict = true;
        goto fail;
    }

    if (FAILED(hr = d3d12_state_object_pipeline_data_find_global_state_objects(object, &data,
            &defer_collection, &config_conflict)))
        goto fail;

    if (defer_collection)
    {
        WARN("Deferring compilation of COLLECTION without pipeline config until link time.\n");
        d3d12_state_object_retain_helpers(object, &data);
        d3d12_state_object_retain_imported_collections(object, &data);
        object->deferred_data = d3d12_state_object_pipeline_data_defer(&data, object->device);
        if (!object->deferred_data)
        {
            d3d12_state_object_pipeline_data_cleanup(&data, object->device);
            d3d12_state_object_cleanup(object);
            return E_OUTOFMEMORY;
        }
        if (FAILED(hr = vkd3d_private_store_init(&object->private_store)))
        {
            d3d12_state_object_cleanup(object);
            return hr;
        }
        d3d_destruction_notifier_init(&object->destruction_notifier,
                (IUnknown *)&object->ID3D12StateObject_iface);
        d3d12_device_add_ref(object->device);
        return S_OK;
    }

    /* amdgpu-wddm fork (BD-231/BD-497): partial compilation needs the group handles of a COLLECTION
     * (pipelineLibraryGroupHandles; without it the COLLECTION was promoted above). When
     * ALLOW_EXTERNAL_DEPENDENCIES_ON_LOCAL_DEFINITIONS is also set, only compiled entry points are
     * cloned into object->entry_points while data.entry_points stays intact for deferral. */
    data.defer_failed_entries = object->type == D3D12_STATE_OBJECT_TYPE_COLLECTION &&
            (object->flags & D3D12_STATE_OBJECT_FLAG_ALLOW_LOCAL_DEPENDENCIES_ON_EXTERNAL_DEFINITIONS) &&
            device->device_info.pipeline_library_group_handles_features.pipelineLibraryGroupHandles;

    /* Figure out how many variants we need. We'll need one pipeline variant
     * for every unique global root signature. */
    d3d12_state_object_collect_variants(object, &data);

    for (i = 0; i < object->pipelines_count; i++)
    {
        if (FAILED(hr = d3d12_state_object_compile_pipeline_variant(object, i, &data)))
            goto fail;

        d3d12_state_object_pipeline_data_cleanup_modules(&data, object->device);
        data.groups_count = 0;
        data.vk_libraries_count = 0;
    }

    if (object->type == D3D12_STATE_OBJECT_TYPE_COLLECTION &&
            (object->flags & D3D12_STATE_OBJECT_FLAG_ALLOW_LOCAL_DEPENDENCIES_ON_EXTERNAL_DEFINITIONS))
    {
        size_t k, m;

        for (k = 0; k < data.hit_groups_count; k++)
        {
            const WCHAR *hit_group_export = data.hit_groups[k]->HitGroupExport;
            bool exported = false;

            for (m = 0; m < data.exports_count; m++)
            {
                if (vkd3d_export_strequal(hit_group_export, data.exports[m].plain_export) ||
                        vkd3d_export_strequal(hit_group_export, data.exports[m].mangled_export))
                {
                    exported = true;
                    break;
                }
            }

            if (!exported)
            {
                if (data.defer_failed_entries)
                {
                    data.deferred_entries_count++;
                }
                else
                {
                    hr = E_INVALIDARG;
                    goto fail;
                }
            }
        }
    }

    preserve_deferred_associations = object->type == D3D12_STATE_OBJECT_TYPE_COLLECTION &&
            (object->flags & D3D12_STATE_OBJECT_FLAG_ALLOW_EXTERNAL_DEPENDENCIES_ON_LOCAL_DEFINITIONS) &&
            !data.exports_count && !data.entry_points_count && !data.collections_count &&
            data.associations_count;

    if (FAILED(hr = d3d12_state_object_get_group_handles(object, &data)))
        goto fail;

    if (object->type == D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE)
    {
        object->pipeline_stack_size = d3d12_state_object_pipeline_data_compute_default_stack_size(&data,
                &object->stack, object->pipeline_config.MaxTraceRecursionDepth);
    }
    else
    {
        /* This should be 0 for COLLECTION objects. */
        object->pipeline_stack_size = 0;
    }

    /* Spec says we need to hold a reference to the collection object, but it doesn't show up in API,
     * so we must assume private reference. */
    if (data.collections_count)
    {
        object->collections = vkd3d_malloc(data.collections_count * sizeof(*object->collections));
        object->collections_count = data.collections_count;
        for (i = 0; i < data.collections_count; i++)
        {
            object->collections[i] = data.collections[i].object;
            d3d12_state_object_inc_ref(object->collections[i]);

#ifdef VKD3D_ENABLE_BREADCRUMBS
            vkd3d_array_reserve((void**)&object->breadcrumb_shaders, &object->breadcrumb_shaders_size,
                    object->breadcrumb_shaders_count + object->collections[i]->breadcrumb_shaders_count,
                    sizeof(*object->breadcrumb_shaders));
            memcpy(object->breadcrumb_shaders + object->breadcrumb_shaders_count,
                    object->collections[i]->breadcrumb_shaders,
                    object->collections[i]->breadcrumb_shaders_count * sizeof(*object->breadcrumb_shaders));
            object->breadcrumb_shaders_count += object->collections[i]->breadcrumb_shaders_count;
#endif
        }
    }

    /* Pilfer the export table. */
    object->exports = data.exports;
    object->exports_size = data.exports_size;
    object->exports_count = data.exports_count;
    data.exports = NULL;
    data.exports_size = 0;
    data.exports_count = 0;

    /* If parent object can depend on individual shaders (or grow via AddToStateObject), keep
     * compiled entry points around. When deferred_data is also retained, clone only compiled entries
     * so data.entry_points stays intact for deferral and uncompiled entries are never exposed. */
    if (FAILED(hr = d3d12_state_object_retain_compiled_entry_points(object, &data,
            data.deferred_entries_count || preserve_deferred_associations)))
        goto fail;

    if (FAILED(hr = vkd3d_private_store_init(&object->private_store)))
        goto fail;

    /* Retain exported helper functions and imported collection records unconditionally for COLLECTIONs
     * (including helper-only collections) and for ALLOW_STATE_OBJECT_ADDITIONS parent RTPSOs. */
    if (object->type == D3D12_STATE_OBJECT_TYPE_COLLECTION ||
            (object->flags & D3D12_STATE_OBJECT_FLAG_ALLOW_STATE_OBJECT_ADDITIONS))
    {
        d3d12_state_object_retain_helpers(object, &data);
        d3d12_state_object_retain_imported_collections(object, &data);
    }

    if (data.deferred_entries_count || preserve_deferred_associations)
    {
        if (data.deferred_entries_count)
        {
            /* amdgpu-wddm fork (BD-231): some exports were deferred. Keep the parsed source for the containing
             * state object, which links the compiled exports from this collection's pipeline library and compiles
             * only the deferred ones (d3d12_state_object_add_collection). */
            WARN("COLLECTION compiled %zu exports and deferred %zu entry points to the containing state object.\n",
                    object->exports_count, data.deferred_entries_count);
        }
        if (!(object->deferred_data = d3d12_state_object_pipeline_data_defer(&data, object->device)))
        {
            vkd3d_private_store_destroy(&object->private_store);
            d3d12_state_object_pipeline_data_cleanup(&data, object->device);
            d3d12_state_object_cleanup(object);
            return E_OUTOFMEMORY;
        }
    }
    else
        d3d12_state_object_pipeline_data_cleanup(&data, object->device);
    d3d_destruction_notifier_init(&object->destruction_notifier, (IUnknown*)&object->ID3D12StateObject_iface);
    d3d12_device_add_ref(object->device);
    return S_OK;

fail:
    if (!config_conflict && hr != E_OUTOFMEMORY &&
            (object->flags & D3D12_STATE_OBJECT_FLAG_ALLOW_LOCAL_DEPENDENCIES_ON_EXTERNAL_DEFINITIONS))
    {
        /* If we allow local dependencies on external definitions, it's very plausible we'll fail
         * a compilation. Defer this compilation. Need to keep alive what we parsed,
         * and hand that over to any pipeline that includes the collection.
         * Native drivers tend to compile what they can up-front, but partially compiling a pipeline
         * will be too painful and there seems to be no spec requirement to do that, so
         * we'll do the easiest thing. If we can compile everything, go for it. Otherwise, punt to link time. */
        WARN("Deferring compilation of COLLECTION due to ALLOW_LOCAL_DEPENDENCIES_ON_EXTERNAL_DEFINITIONS.\n");
        d3d12_state_object_cleanup(object);
        d3d12_state_object_retain_helpers(object, &data);
        d3d12_state_object_retain_imported_collections(object, &data);
        object->deferred_data = d3d12_state_object_pipeline_data_defer(&data, object->device);
        if (!object->deferred_data)
        {
            d3d12_state_object_pipeline_data_cleanup(&data, object->device);
            d3d12_state_object_cleanup(object);
            return E_OUTOFMEMORY;
        }
        if (FAILED(hr = vkd3d_private_store_init(&object->private_store)))
            d3d12_state_object_cleanup(object);
        else
        {
            d3d_destruction_notifier_init(&object->destruction_notifier,
                    (IUnknown *)&object->ID3D12StateObject_iface);
            d3d12_device_add_ref(object->device);
        }
    }
    else
    {
        d3d12_state_object_pipeline_data_cleanup(&data, object->device);
        d3d12_state_object_cleanup(object);
    }

    return hr;
}

HRESULT d3d12_rt_state_object_create(struct d3d12_device *device, const D3D12_STATE_OBJECT_DESC *desc,
        struct d3d12_rt_state_object *parent,
        struct d3d12_rt_state_object **state_object)
{
    struct d3d12_rt_state_object *object;
    HRESULT hr;

    if (!(object = vkd3d_calloc(1, sizeof(*object))))
        return E_OUTOFMEMORY;

    RT_TRACE("==== Create %s ====\n",
            desc->Type == D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE ? "RTPSO" : "Collection");
    hr = d3d12_state_object_init(object, device, desc, parent);
    RT_TRACE("==== Done %p (hr = #%x) ====\n", (void *)object, (int)hr);

    if (FAILED(hr))
    {
        vkd3d_free(object);
        return hr;
    }

    *state_object = object;
    return S_OK;
}

HRESULT d3d12_rt_state_object_add(struct d3d12_device *device, const D3D12_STATE_OBJECT_DESC *desc,
        struct d3d12_rt_state_object *parent, struct d3d12_rt_state_object **object)
{
    unsigned int i;
    HRESULT hr;

    if (!parent)
        return E_INVALIDARG;
    if (!(parent->flags & D3D12_STATE_OBJECT_FLAG_ALLOW_STATE_OBJECT_ADDITIONS))
        return E_INVALIDARG;
    if (desc->Type != D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE)
        return E_INVALIDARG;

    /* Addition must also allow this scenario. */
    for (i = 0; i < desc->NumSubobjects; i++)
    {
        if (desc->pSubobjects[i].Type == D3D12_STATE_SUBOBJECT_TYPE_STATE_OBJECT_CONFIG)
        {
            const D3D12_STATE_OBJECT_CONFIG *config = desc->pSubobjects[i].pDesc;
            if (config->Flags & D3D12_STATE_OBJECT_FLAG_ALLOW_STATE_OBJECT_ADDITIONS)
                break;
        }
    }

    if (i == desc->NumSubobjects)
        return E_INVALIDARG;

    hr = d3d12_rt_state_object_create(device, desc, parent, object);
    return hr;
}
