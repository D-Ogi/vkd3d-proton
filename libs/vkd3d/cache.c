/*
 * Copyright 2020 Philip Rebohle for Valve Corporation
 * Copyright 2022 Hans-Kristian Arntzen for Valve Corporation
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
/* Changes for Nagi (amdgpu-wddm), 2026-09-30 to 2026-12-21: Copyright (c) 2026 D-Ogi. GNU LGPL 2.1 or later, see NOTICE. */

#define VKD3D_DBG_CHANNEL VKD3D_DBG_CHANNEL_API

#include "vkd3d_private.h"
#include "vkd3d_shader.h"

struct vkd3d_cached_pipeline_key
{
    size_t name_length;
    const void *name;
    uint64_t internal_key_hash; /* Used for internal keys which are just hashes. Used if name_length is 0. */
};

struct vkd3d_cached_pipeline_data
{
    const void *blob;
    size_t blob_length;
    size_t is_new; /* Avoid padding issues. */
    /* Need to internally hold a PSO and hand out the same one on subsequent LoadLibrary.
     * This is a good performance boost for applications which load PSOs from library directly
     * multiple times throughout the lifetime of an application. */
    struct d3d12_pipeline_state *state;
};

struct vkd3d_cached_pipeline_entry
{
    struct hash_map_entry entry;
    struct vkd3d_cached_pipeline_key key;
    struct vkd3d_cached_pipeline_data data;
};

/* The stream format is used for internal magic cache.
 * In this scheme, we optimize for append performance rather than read performance.
 * TODO: This is a stepping stone for Fossilize integration, which would allow e.g. Steam to provide us with
 * pre-primed caches. */
enum vkd3d_serialized_pipeline_stream_entry_type
{
    VKD3D_SERIALIZED_PIPELINE_STREAM_ENTRY_SPIRV = 0,
    VKD3D_SERIALIZED_PIPELINE_STREAM_ENTRY_DRIVER_CACHE = 1,
    VKD3D_SERIALIZED_PIPELINE_STREAM_ENTRY_PIPELINE = 2,
    VKD3D_SERIALIZED_PIPELINE_STREAM_MAX_INT = 0x7fffffff,
};

#define VKD3D_PIPELINE_BLOB_CHUNK_SIZE(type) \
    align(sizeof(struct vkd3d_pipeline_blob_chunk) + sizeof(struct vkd3d_pipeline_blob_chunk_##type), \
    VKD3D_PIPELINE_BLOB_CHUNK_ALIGN)
#define VKD3D_PIPELINE_BLOB_CHUNK_SIZE_RAW(extra) \
    align(sizeof(struct vkd3d_pipeline_blob_chunk) + (extra), \
    VKD3D_PIPELINE_BLOB_CHUNK_ALIGN)
#define VKD3D_PIPELINE_BLOB_CHUNK_SIZE_VARIABLE(type, extra) \
    align(sizeof(struct vkd3d_pipeline_blob_chunk) + sizeof(struct vkd3d_pipeline_blob_chunk_##type) + (extra), \
    VKD3D_PIPELINE_BLOB_CHUNK_ALIGN)

#define CAST_CHUNK_BASE(blob) ((struct vkd3d_pipeline_blob_chunk *)((blob)->data))
#define CONST_CAST_CHUNK_BASE(blob) ((const struct vkd3d_pipeline_blob_chunk *)((blob)->data))
#define CAST_CHUNK_DATA(chunk, type) ((struct vkd3d_pipeline_blob_chunk_##type *)((chunk)->data))
#define CONST_CAST_CHUNK_DATA(chunk, type) ((const struct vkd3d_pipeline_blob_chunk_##type *)((chunk)->data))

#define VKD3D_PIPELINE_BLOB_ALIGN 8
#define VKD3D_PIPELINE_BLOB_CHUNK_ALIGN 8

static size_t vkd3d_compute_size_varint(const uint32_t *words, size_t word_count)
{
    size_t size = 0;
    uint32_t w;
    size_t i;

    for (i = 0; i < word_count; i++)
    {
        w = words[i];
        if (w < (1u << 7))
            size += 1;
        else if (w < (1u << 14))
            size += 2;
        else if (w < (1u << 21))
            size += 3;
        else if (w < (1u << 28))
            size += 4;
        else
            size += 5;
    }
    return size;
}

static uint8_t *vkd3d_encode_varint(uint8_t *buffer, const uint32_t *words, size_t word_count)
{
    uint32_t w;
    size_t i;
    for (i = 0; i < word_count; i++)
    {
        w = words[i];
        if (w < (1u << 7))
            *buffer++ = w;
        else if (w < (1u << 14))
        {
            *buffer++ = 0x80u | ((w >> 0) & 0x7f);
            *buffer++ = (w >> 7) & 0x7f;
        }
        else if (w < (1u << 21))
        {
            *buffer++ = 0x80u | ((w >> 0) & 0x7f);
            *buffer++ = 0x80u | ((w >> 7) & 0x7f);
            *buffer++ = (w >> 14) & 0x7f;
        }
        else if (w < (1u << 28))
        {
            *buffer++ = 0x80u | ((w >> 0) & 0x7f);
            *buffer++ = 0x80u | ((w >> 7) & 0x7f);
            *buffer++ = 0x80u | ((w >> 14) & 0x7f);
            *buffer++ = (w >> 21) & 0x7f;
        }
        else
        {
            *buffer++ = 0x80u | ((w >> 0) & 0x7f);
            *buffer++ = 0x80u | ((w >> 7) & 0x7f);
            *buffer++ = 0x80u | ((w >> 14) & 0x7f);
            *buffer++ = 0x80u | ((w >> 21) & 0x7f);
            *buffer++ = (w >> 28) & 0x7f;
        }
    }

    return buffer;
}

static bool vkd3d_decode_varint(uint32_t *words, size_t words_size, const uint8_t *buffer, size_t buffer_size)
{
    size_t offset = 0;
    uint32_t shift;
    uint32_t *w;
    size_t i;

    for (i = 0; i < words_size; i++)
    {
        w = &words[i];
        *w = 0;

        shift = 0;
        do
        {
            if (offset >= buffer_size || shift >= 32u)
                return false;

            *w |= (buffer[offset] & 0x7f) << shift;
            shift += 7;
        } while (buffer[offset++] & 0x80);
    }

    return buffer_size == offset;
}

VkResult vkd3d_create_pipeline_cache(struct d3d12_device *device,
        size_t size, const void *data, VkPipelineCache *cache)
{
    const struct vkd3d_vk_device_procs *vk_procs = &device->vk_procs;

    VkPipelineCacheCreateInfo info;
    info.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
    info.pNext = NULL;
    info.flags = 0;
    info.initialDataSize = size;
    info.pInitialData = data;

    return VK_CALL(vkCreatePipelineCache(device->vk_device, &info, NULL, cache));
}

#define VKD3D_CACHE_BLOB_VERSION MAKE_MAGIC('V','K','B',5)

enum vkd3d_pipeline_blob_chunk_type
{
    /* VkPipelineCache blob data. */
    VKD3D_PIPELINE_BLOB_CHUNK_TYPE_PIPELINE_CACHE = 0,
    /* VkShaderStage is stored in upper 16 bits. */
    VKD3D_PIPELINE_BLOB_CHUNK_TYPE_VARINT_SPIRV = 1,
    /* For when a blob is stored inside a pipeline library, we can reference blobs by hash instead
     * to achieve de-dupe. We'll need to maintain the older path as well however since we need to support GetCachedBlob()
     * as a standalone thing as well. */
    VKD3D_PIPELINE_BLOB_CHUNK_TYPE_PIPELINE_CACHE_LINK = 2,
    /* VkShaderStage is stored in upper 16 bits. */
    VKD3D_PIPELINE_BLOB_CHUNK_TYPE_VARINT_SPIRV_LINK = 3,
    /* VkShaderStage is stored in upper 16 bits. */
    VKD3D_PIPELINE_BLOB_CHUNK_TYPE_SHADER_META = 4,
    VKD3D_PIPELINE_BLOB_CHUNK_TYPE_PSO_COMPAT = 5,
    /* VkShaderStage is stored in upper 16 bits. */
    VKD3D_PIPELINE_BLOB_CHUNK_TYPE_SHADER_IDENTIFIER = 6,
    VKD3D_PIPELINE_BLOB_CHUNK_TYPE_MASK = 0xffff,
    VKD3D_PIPELINE_BLOB_CHUNK_INDEX_SHIFT = 16,
};

struct vkd3d_pipeline_blob_chunk
{
    uint32_t type; /* vkd3d_pipeline_blob_chunk_type with extra data in upper bits. */
    uint32_t size; /* size of data. Does not include size of header. */
    uint8_t data[] vkd3d_counted_by(size); /* struct vkd3d_pipeline_blob_chunk_*. */
};

struct vkd3d_pipeline_blob_chunk_spirv
{
    uint32_t decompressed_spirv_size;
    uint32_t compressed_spirv_size; /* Size of data[]. */
    uint8_t data[] vkd3d_counted_by(compressed_spirv_size);
};

struct vkd3d_pipeline_blob_chunk_link
{
    uint64_t hash;
};

struct vkd3d_pipeline_blob_chunk_shader_meta
{
    struct vkd3d_shader_meta meta;
};

struct vkd3d_pipeline_blob_chunk_pso_compat
{
    struct vkd3d_pipeline_cache_compatibility compat;
};

STATIC_ASSERT(sizeof(struct vkd3d_pipeline_blob_chunk) == 8);
STATIC_ASSERT(offsetof(struct vkd3d_pipeline_blob_chunk, data) == 8);
STATIC_ASSERT(sizeof(struct vkd3d_pipeline_blob_chunk_spirv) == 8);
STATIC_ASSERT(sizeof(struct vkd3d_pipeline_blob_chunk_spirv) == offsetof(struct vkd3d_pipeline_blob_chunk_spirv, data));

struct vkd3d_pipeline_blob
{
    uint32_t version;
    uint32_t vendor_id;
    uint32_t device_id;
    uint32_t checksum; /* Simple checksum for data[] as a sanity check. uint32_t because it conveniently packs here. */
    uint64_t vkd3d_build;
    uint64_t vkd3d_shader_interface_key;
    uint8_t cache_uuid[VK_UUID_SIZE];
    uint8_t data[]; /* vkd3d_pipeline_blob_chunks laid out one after the other with u64 alignment. */
};

/* Used for de-duplicated pipeline cache and SPIR-V hashmaps. */
struct vkd3d_pipeline_blob_internal
{
    uint32_t checksum; /* Simple checksum for data[] as a sanity check. */
    uint8_t data[]; /* Either raw uint8_t for pipeline cache, or vkd3d_pipeline_blob_chunk_spirv. */
};

STATIC_ASSERT(offsetof(struct vkd3d_pipeline_blob, data) == (32 + VK_UUID_SIZE));
STATIC_ASSERT(offsetof(struct vkd3d_pipeline_blob, data) == sizeof(struct vkd3d_pipeline_blob));

struct vkd3d_serialized_pipeline_stream_entry
{
    uint64_t hash;
    uint64_t checksum; /* Checksum of the rest of this header + data. */
    uint32_t size;
    enum vkd3d_serialized_pipeline_stream_entry_type type;
    uint8_t data[];
};
STATIC_ASSERT(sizeof(struct vkd3d_serialized_pipeline_stream_entry) ==
        offsetof(struct vkd3d_serialized_pipeline_stream_entry, data));
STATIC_ASSERT(sizeof(struct vkd3d_serialized_pipeline_stream_entry) == 24);

static uint32_t vkd3d_pipeline_blob_compute_data_checksum(const uint8_t *data, size_t size)
{
    const struct vkd3d_shader_code code = { data, size };
    vkd3d_shader_hash_t h;

    h = vkd3d_shader_hash(&code);
    return hash_uint64(h);
}

static uint64_t vkd3d_serialized_pipeline_stream_entry_compute_checksum(const uint8_t *data,
        const struct vkd3d_serialized_pipeline_stream_entry *entry)
{
    const struct vkd3d_shader_code code = { data, entry->size };
    vkd3d_shader_hash_t h;

    h = vkd3d_shader_hash(&code);
    h = hash_fnv1_iterate_u64(h, entry->hash);
    h = hash_fnv1_iterate_u32(h, entry->size);
    h = hash_fnv1_iterate_u32(h, entry->type);
    return h;
}

static bool vkd3d_serialized_pipeline_stream_entry_validate(const uint8_t *data,
        const struct vkd3d_serialized_pipeline_stream_entry *entry)
{
    uint64_t checksum = vkd3d_serialized_pipeline_stream_entry_compute_checksum(data, entry);
    return checksum == entry->checksum;
}

static const struct vkd3d_pipeline_blob_chunk *find_blob_chunk_masked(const struct vkd3d_pipeline_blob_chunk *chunk,
        size_t size, uint32_t type, uint32_t mask)
{
    size_t aligned_chunk_size;

    while (size >= sizeof(struct vkd3d_pipeline_blob_chunk))
    {
        aligned_chunk_size = align(chunk->size + sizeof(struct vkd3d_pipeline_blob_chunk),
                VKD3D_PIPELINE_BLOB_CHUNK_ALIGN);
        if (aligned_chunk_size > size)
            return NULL;
        if ((chunk->type & mask) == type)
            return chunk;

        chunk = (const struct vkd3d_pipeline_blob_chunk *)&chunk->data[align(chunk->size, VKD3D_PIPELINE_BLOB_CHUNK_ALIGN)];
        size -= aligned_chunk_size;
    }

    return NULL;
}

static const struct vkd3d_pipeline_blob_chunk *find_blob_chunk(const struct vkd3d_pipeline_blob_chunk *chunk,
        size_t size, uint32_t type)
{
    return find_blob_chunk_masked(chunk, size, type, ~0u);
}

static uint32_t d3d12_cached_pipeline_state_to_flags(const struct d3d12_cached_pipeline_state *state)
{
    uint32_t pipeline_library_flags;

    if (state->library)
        pipeline_library_flags = state->library->flags;
    else if (VKD3D_CONFIG_FLAG_IS_SET(GLOBAL_PIPELINE_CACHE))
        pipeline_library_flags = 0;
    else
    {
        pipeline_library_flags = VKD3D_PIPELINE_LIBRARY_FLAG_USE_PIPELINE_CACHE_UUID |
                VKD3D_PIPELINE_LIBRARY_FLAG_SAVE_PSO_BLOB;
    }

    return pipeline_library_flags;
}

HRESULT d3d12_cached_pipeline_state_validate(struct d3d12_device *device,
        const struct d3d12_cached_pipeline_state *state,
        const struct vkd3d_pipeline_cache_compatibility *compat)
{
    const VkPhysicalDeviceProperties *device_properties = &device->device_info.properties2.properties;
    const struct vkd3d_pipeline_blob *blob = state->blob.pCachedBlob;
    const struct vkd3d_pipeline_blob_chunk_pso_compat *pso_compat;
    const struct vkd3d_pipeline_blob_chunk *chunk;
    uint32_t pipeline_library_flags;
    size_t payload_size;
    uint32_t checksum;

    pipeline_library_flags = d3d12_cached_pipeline_state_to_flags(state);

    /* Avoid E_INVALIDARG with an invalid header size, since that may confuse some games */
    if (state->blob.CachedBlobSizeInBytes < sizeof(*blob) || blob->version != VKD3D_CACHE_BLOB_VERSION)
    {
        if (VKD3D_CONFIG_FLAG_IS_SET(PIPELINE_LIBRARY_LOG))
            INFO("Invalid PSO blob detected, returning D3D12_ERROR_DRIVER_VERSION_MISMATCH.\n");
        return D3D12_ERROR_DRIVER_VERSION_MISMATCH;
    }

    payload_size = state->blob.CachedBlobSizeInBytes - offsetof(struct vkd3d_pipeline_blob, data);

    /* Indicate that the cached data is not useful if we're running on a different device or driver */
    if (blob->vendor_id != device_properties->vendorID || blob->device_id != device_properties->deviceID)
    {
        if (VKD3D_CONFIG_FLAG_IS_SET(PIPELINE_LIBRARY_LOG))
            INFO("Unexpected vendor detected, returning D3D12_ERROR_ADAPTER_NOT_FOUND.\n");
        return D3D12_ERROR_ADAPTER_NOT_FOUND;
    }

    /* Check the vkd3d-proton build since the shader compiler itself may change,
     * and the driver since that will affect the generated pipeline cache.
     * Based on global configuration flags, which extensions are available, etc,
     * the generated shaders may also change, so key on that as well. */
    if (blob->vkd3d_build != vkd3d_build ||
            blob->vkd3d_shader_interface_key != device->shader_interface_key)
    {
        if (VKD3D_CONFIG_FLAG_IS_SET(PIPELINE_LIBRARY_LOG))
        {
            if (blob->vkd3d_build != vkd3d_build)
            {
                INFO("Unexpected build version (got %"PRIx64", expected %"PRIx64"), returning D3D12_ERROR_DRIVER_VERSION_MISMATCH.\n",
                        blob->vkd3d_build, vkd3d_build);
            }

            if (blob->vkd3d_shader_interface_key != device->shader_interface_key)
            {
                INFO("Unexpected shader interface key (got %"PRIx64", expected %"PRIx64"), returning D3D12_ERROR_DRIVER_VERSION_MISMATCH.\n",
                        blob->vkd3d_shader_interface_key, device->shader_interface_key);
            }
        }
        return D3D12_ERROR_DRIVER_VERSION_MISMATCH;
    }

    /* Only verify pipeline cache UUID if we're going to read anything from it. */
    if (pipeline_library_flags & VKD3D_PIPELINE_LIBRARY_FLAG_USE_PIPELINE_CACHE_UUID)
    {
        if (memcmp(blob->cache_uuid, device_properties->pipelineCacheUUID, VK_UUID_SIZE) != 0)
        {
            if (VKD3D_CONFIG_FLAG_IS_SET(PIPELINE_LIBRARY_LOG))
                INFO("Unexpected pipelineCacheUUID, returning D3D12_ERROR_DRIVER_VERSION_MISMATCH.\n");
            return D3D12_ERROR_DRIVER_VERSION_MISMATCH;
        }
    }

    if (pipeline_library_flags & VKD3D_PIPELINE_LIBRARY_FLAG_SHADER_IDENTIFIER)
    {
        if (memcmp(blob->cache_uuid,
                device->device_info.shader_module_identifier_properties.shaderModuleIdentifierAlgorithmUUID,
                VK_UUID_SIZE) != 0)
        {
            if (VKD3D_CONFIG_FLAG_IS_SET(PIPELINE_LIBRARY_LOG))
                INFO("Unexpected shaderModuleIdentifierAlgorithmUUID, returning D3D12_ERROR_DRIVER_VERSION_MISMATCH.\n");
            return D3D12_ERROR_DRIVER_VERSION_MISMATCH;
        }
    }

    /* In stream archives, we perform checksums ahead of time before accepting a stream blob into internal cache.
     * No need to do redundant work. */
    if (!(pipeline_library_flags & VKD3D_PIPELINE_LIBRARY_FLAG_STREAM_ARCHIVE))
    {
        checksum = vkd3d_pipeline_blob_compute_data_checksum(blob->data, payload_size);

        if (checksum != blob->checksum)
        {
            ERR("Corrupt PSO cache blob entry found!\n");
            /* Same rationale as above, avoid E_INVALIDARG, since that may confuse some games */
            return D3D12_ERROR_DRIVER_VERSION_MISMATCH;
        }
    }

    /* Fetch compat info. */
    chunk = find_blob_chunk(CONST_CAST_CHUNK_BASE(blob), payload_size, VKD3D_PIPELINE_BLOB_CHUNK_TYPE_PSO_COMPAT);
    if (!chunk || chunk->size != sizeof(*pso_compat))
    {
        ERR("Corrupt PSO cache blob entry found! Invalid PSO compat blob size.\n");
        /* Same rationale as above, avoid E_INVALIDARG, since that may confuse some games */
        return D3D12_ERROR_DRIVER_VERSION_MISMATCH;
    }

    /* Beyond this point, we are required to validate that input descriptions match the pipeline blob,
     * and we are required to return E_INVALIDARG if we find errors. */

    pso_compat = CONST_CAST_CHUNK_DATA(chunk, pso_compat);

    /* Verify the expected PSO state that was used. This must match, or we have to fail compilation as per API spec. */
    if (compat->state_desc_compat_hash != pso_compat->compat.state_desc_compat_hash)
    {
        if (VKD3D_CONFIG_FLAG_IS_SET(PIPELINE_LIBRARY_LOG))
            INFO("PSO compatibility hash mismatch.\n");
        else
            WARN("PSO compatibility hash mismatch.\n");
        return E_INVALIDARG;
    }

    /* Verify the expected root signature that was used to generate the SPIR-V. */
    if (compat->root_signature_compat_hash != pso_compat->compat.root_signature_compat_hash)
    {
        if (VKD3D_CONFIG_FLAG_IS_SET(PIPELINE_LIBRARY_LOG))
            INFO("Root signature compatibility hash mismatch.\n");
        else
            WARN("Root signature compatibility hash mismatch.\n");
        return E_INVALIDARG;
    }

    /* Verify that DXBC shader blobs match. */
    if (memcmp(compat->dxbc_blob_hashes, pso_compat->compat.dxbc_blob_hashes, sizeof(compat->dxbc_blob_hashes)) != 0)
    {
        if (VKD3D_CONFIG_FLAG_IS_SET(PIPELINE_LIBRARY_LOG))
            INFO("DXBC blob hash mismatch.\n");
        else
            WARN("DXBC blob hash mismatch.\n");
        return E_INVALIDARG;
    }

    return S_OK;
}

bool d3d12_cached_pipeline_state_is_dummy(const struct d3d12_cached_pipeline_state *state)
{
    const struct vkd3d_pipeline_blob *blob = state->blob.pCachedBlob;
    const struct vkd3d_pipeline_blob_chunk *chunk;
    size_t payload_size;

    if (!state->blob.CachedBlobSizeInBytes)
        return true;

    if (state->blob.CachedBlobSizeInBytes < sizeof(*blob) || blob->version != VKD3D_CACHE_BLOB_VERSION)
        return true;
    payload_size = state->blob.CachedBlobSizeInBytes - offsetof(struct vkd3d_pipeline_blob, data);

    chunk = CONST_CAST_CHUNK_BASE(blob);

    /* Try to find any PSO cache or SPIR-V entry. If they exist, this is not a dummy blob. */
    if (find_blob_chunk(chunk, payload_size, VKD3D_PIPELINE_BLOB_CHUNK_TYPE_PIPELINE_CACHE))
        return false;

    if (find_blob_chunk(chunk, payload_size, VKD3D_PIPELINE_BLOB_CHUNK_TYPE_PIPELINE_CACHE_LINK))
        return false;

    if (find_blob_chunk_masked(chunk, payload_size,
            VKD3D_PIPELINE_BLOB_CHUNK_TYPE_VARINT_SPIRV,
            VKD3D_PIPELINE_BLOB_CHUNK_TYPE_MASK))
        return false;

    if (find_blob_chunk_masked(chunk, payload_size,
            VKD3D_PIPELINE_BLOB_CHUNK_TYPE_VARINT_SPIRV_LINK,
            VKD3D_PIPELINE_BLOB_CHUNK_TYPE_MASK))
        return false;

    if (find_blob_chunk_masked(chunk, payload_size,
            VKD3D_PIPELINE_BLOB_CHUNK_TYPE_SHADER_IDENTIFIER,
            VKD3D_PIPELINE_BLOB_CHUNK_TYPE_MASK))
        return false;

    return true;
}

static struct vkd3d_pipeline_blob_chunk *finish_and_iterate_blob_chunk(struct vkd3d_pipeline_blob_chunk *chunk)
{
    uint32_t aligned_size = align(chunk->size, VKD3D_PIPELINE_BLOB_CHUNK_ALIGN);
    /* Ensure we get stable hashes if we need to pad. */
    memset(&chunk->data[chunk->size], 0, aligned_size - chunk->size);
    return (struct vkd3d_pipeline_blob_chunk *)&chunk->data[aligned_size];
}

static bool d3d12_pipeline_library_find_internal_blob(struct d3d12_pipeline_library *pipeline_library,
        const struct hash_map *map, uint64_t hash, const void **data, size_t *size)
{
    const struct vkd3d_pipeline_blob_internal *internal;
    const struct vkd3d_cached_pipeline_entry *entry;
    struct vkd3d_cached_pipeline_key key;
    uint32_t checksum;
    bool ret = false;

    /* We are called from within D3D12 PSO creation, and we won't have read locks active here. */
    if (rwlock_lock_read(&pipeline_library->internal_hashmap_mutex))
        return false;

    key.name_length = 0;
    key.name = NULL;
    key.internal_key_hash = hash;
    entry = (const struct vkd3d_cached_pipeline_entry *)hash_map_find(map, &key);

    if (entry)
    {
        internal = entry->data.blob;
        if (entry->data.blob_length < sizeof(*internal))
        {
            FIXME("Internal blob length is too small.\n");
            goto out;
        }

        *data = internal->data;
        *size = entry->data.blob_length - sizeof(*internal);

        /* In stream archives, checksums are handled at the outer layer, just ignore them here. */
        if (!(pipeline_library->flags & VKD3D_PIPELINE_LIBRARY_FLAG_STREAM_ARCHIVE))
        {
            checksum = vkd3d_pipeline_blob_compute_data_checksum(*data, *size);
            if (checksum != internal->checksum)
            {
                FIXME("Checksum mismatch.\n");
                goto out;
            }
        }

        ret = true;
    }

out:
    rwlock_unlock_read(&pipeline_library->internal_hashmap_mutex);
    return ret;
}

HRESULT vkd3d_create_pipeline_cache_from_d3d12_desc(struct d3d12_device *device,
        const struct d3d12_cached_pipeline_state *state, VkPipelineCache *cache)
{
    const struct vkd3d_pipeline_blob *blob = state->blob.pCachedBlob;
    const struct vkd3d_pipeline_blob_chunk_link *link;
    const struct vkd3d_pipeline_blob_chunk *chunk;
    uint32_t pipeline_library_flags;
    size_t payload_size;
    const void *data;
    size_t size;
    VkResult vr;

    pipeline_library_flags = d3d12_cached_pipeline_state_to_flags(state);

    if (!(pipeline_library_flags & VKD3D_PIPELINE_LIBRARY_FLAG_SAVE_PSO_BLOB))
    {
        vr = vkd3d_create_pipeline_cache(device, 0, NULL, cache);
        return hresult_from_vk_result(vr);
    }

    if (!state->blob.CachedBlobSizeInBytes)
    {
        if (VKD3D_CONFIG_FLAG_IS_SET(PIPELINE_LIBRARY_LOG))
            INFO("No PSO cache was provided, creating empty pipeline cache.\n");
        vr = vkd3d_create_pipeline_cache(device, 0, NULL, cache);
        return hresult_from_vk_result(vr);
    }

    payload_size = state->blob.CachedBlobSizeInBytes - offsetof(struct vkd3d_pipeline_blob, data);
    chunk = find_blob_chunk(CONST_CAST_CHUNK_BASE(blob), payload_size, VKD3D_PIPELINE_BLOB_CHUNK_TYPE_PIPELINE_CACHE);

    /* Try to find embedded cache first, then attempt to find link references. */

    if (chunk)
    {
        data = chunk->data;
        size = chunk->size;
    }
    else if (state->library && (chunk = find_blob_chunk(CONST_CAST_CHUNK_BASE(blob), payload_size,
            VKD3D_PIPELINE_BLOB_CHUNK_TYPE_PIPELINE_CACHE_LINK)))
    {
        link = CONST_CAST_CHUNK_DATA(chunk, link);

        if (!d3d12_pipeline_library_find_internal_blob(state->library,
                &state->library->driver_cache_map, link->hash, &data, &size))
        {
            if (VKD3D_CONFIG_FLAG_IS_SET(PIPELINE_LIBRARY_LOG))
                INFO("Did not find internal PSO cache reference %016"PRIx64".\n", link->hash);

            data = NULL;
            size = 0;
        }
    }
    else
    {
        data = NULL;
        size = 0;
    }

    vr = vkd3d_create_pipeline_cache(device, size, data, cache);
    return hresult_from_vk_result(vr);
}

HRESULT vkd3d_get_cached_spirv_code_from_d3d12_desc(
        const struct d3d12_cached_pipeline_state *state,
        VkShaderStageFlagBits stage,
        struct vkd3d_shader_code *spirv_code,
        VkPipelineShaderStageModuleIdentifierCreateInfoEXT *identifier)
{
    const struct vkd3d_pipeline_blob *blob = state->blob.pCachedBlob;
    const struct vkd3d_pipeline_blob_chunk_shader_meta *meta;
    const struct vkd3d_pipeline_blob_chunk_spirv *spirv;
    const struct vkd3d_pipeline_blob_chunk_link *link;
    const struct vkd3d_pipeline_blob_chunk *chunk;
    size_t internal_blob_size;
    size_t payload_size;
    void *duped_code;

    if (!state->blob.CachedBlobSizeInBytes)
        return E_FAIL;

    payload_size = state->blob.CachedBlobSizeInBytes - offsetof(struct vkd3d_pipeline_blob, data);

    /* Fetch and validate shader meta. */
    chunk = find_blob_chunk(CONST_CAST_CHUNK_BASE(blob), payload_size,
            VKD3D_PIPELINE_BLOB_CHUNK_TYPE_SHADER_META | (stage << VKD3D_PIPELINE_BLOB_CHUNK_INDEX_SHIFT));
    if (!chunk || chunk->size != sizeof(*meta))
        return E_FAIL;
    meta = CONST_CAST_CHUNK_DATA(chunk, shader_meta);
    memcpy(&spirv_code->meta, &meta->meta, sizeof(meta->meta));

    if (state->library && (state->library->flags & VKD3D_PIPELINE_LIBRARY_FLAG_SHADER_IDENTIFIER))
    {
        /* Only return identifier if we can use it. */
        chunk = find_blob_chunk(CONST_CAST_CHUNK_BASE(blob), payload_size,
                VKD3D_PIPELINE_BLOB_CHUNK_TYPE_SHADER_IDENTIFIER | (stage << VKD3D_PIPELINE_BLOB_CHUNK_INDEX_SHIFT));

        if (chunk && chunk->size <= VK_MAX_SHADER_MODULE_IDENTIFIER_SIZE_EXT)
        {
            identifier->identifierSize = chunk->size;
            identifier->pIdentifier = chunk->data;
            spirv_code->size = 0;
            spirv_code->code = NULL;
            return S_OK;
        }
    }

    /* Aim to pull SPIR-V either from inlined chunk, or a link. */
    chunk = find_blob_chunk(CONST_CAST_CHUNK_BASE(blob), payload_size,
            VKD3D_PIPELINE_BLOB_CHUNK_TYPE_VARINT_SPIRV | (stage << VKD3D_PIPELINE_BLOB_CHUNK_INDEX_SHIFT));

    if (chunk)
    {
        spirv = CONST_CAST_CHUNK_DATA(chunk, spirv);
    }
    else if (state->library && (chunk = find_blob_chunk(CONST_CAST_CHUNK_BASE(blob), payload_size,
            VKD3D_PIPELINE_BLOB_CHUNK_TYPE_VARINT_SPIRV_LINK | (stage << VKD3D_PIPELINE_BLOB_CHUNK_INDEX_SHIFT))))
    {
        link = CONST_CAST_CHUNK_DATA(chunk, link);
        if (!d3d12_pipeline_library_find_internal_blob(state->library, &state->library->spirv_cache_map,
                link->hash, (const void **)&spirv, &internal_blob_size))
        {
            FIXME("Did not find internal SPIR-V reference %016"PRIx64".\n", link->hash);
            spirv = NULL;
        }

        if (spirv)
        {
            if (internal_blob_size < sizeof(struct vkd3d_pipeline_blob_chunk_spirv) + spirv->compressed_spirv_size)
            {
                FIXME("Unexpected low internal blob size.\n");
                spirv = NULL;
            }
        }
    }
    else
        spirv = NULL;

    if (!spirv)
        return E_FAIL;

    duped_code = vkd3d_malloc(spirv->decompressed_spirv_size);
    if (!duped_code)
        return E_OUTOFMEMORY;

    if (!vkd3d_decode_varint(duped_code,
            spirv->decompressed_spirv_size / sizeof(uint32_t),
            spirv->data, spirv->compressed_spirv_size))
    {
        FIXME("Failed to decode VARINT.\n");
        vkd3d_free(duped_code);
        return E_INVALIDARG;
    }

    spirv_code->code = duped_code;
    spirv_code->size = spirv->decompressed_spirv_size;

    return S_OK;
}

static uint32_t d3d12_cached_pipeline_entry_name_table_size(const struct vkd3d_cached_pipeline_entry *entry)
{
    if (entry->key.name_length)
        return entry->key.name_length;
    else
        return sizeof(entry->key.internal_key_hash);
}

static bool d3d12_pipeline_library_insert_hash_map_blob_locked(struct d3d12_pipeline_library *pipeline_library,
        struct hash_map *map, const struct vkd3d_cached_pipeline_entry *entry)
{
    const struct vkd3d_cached_pipeline_entry *new_entry;
    if ((new_entry = (const struct vkd3d_cached_pipeline_entry*)hash_map_insert(map, &entry->key, &entry->entry)) &&
            new_entry->data.blob == entry->data.blob)
    {
        pipeline_library->total_name_table_size += d3d12_cached_pipeline_entry_name_table_size(entry);
        pipeline_library->total_blob_size += align(entry->data.blob_length, VKD3D_PIPELINE_BLOB_ALIGN);
        return true;
    }
    else
        return false;
}

static bool d3d12_pipeline_library_insert_hash_map_blob_internal(struct d3d12_pipeline_library *pipeline_library,
        struct hash_map *map, const struct vkd3d_cached_pipeline_entry *entry)
{
    /* Used for internal hashmap updates. We expect reasonable amount of duplicates,
     * prefer read -> write promotion. */
    const struct vkd3d_cached_pipeline_entry *new_entry;
    bool ret;
    int rc;

    if ((rc = rwlock_lock_read(&pipeline_library->internal_hashmap_mutex)))
    {
        ERR("Failed to lock mutex, rc %d.\n", rc);
        return false;
    }

    if (hash_map_find(map, &entry->key))
    {
        rwlock_unlock_read(&pipeline_library->internal_hashmap_mutex);
        return false;
    }

    rwlock_unlock_read(&pipeline_library->internal_hashmap_mutex);
    if ((rc = rwlock_lock_write(&pipeline_library->internal_hashmap_mutex)))
    {
        ERR("Failed to lock mutex, rc %d.\n", rc);
        return false;
    }

    if ((new_entry = (const struct vkd3d_cached_pipeline_entry*)hash_map_insert(map, &entry->key, &entry->entry)) &&
            new_entry->data.blob == entry->data.blob)
    {
        pipeline_library->total_name_table_size += d3d12_cached_pipeline_entry_name_table_size(entry);
        pipeline_library->total_blob_size += align(entry->data.blob_length, VKD3D_PIPELINE_BLOB_ALIGN);
        ret = true;
    }
    else
        ret = false;

    rwlock_unlock_write(&pipeline_library->internal_hashmap_mutex);
    return ret;
}

static size_t vkd3d_shader_code_compute_serialized_size(const struct vkd3d_shader_code *code,
        size_t *out_varint_size, bool inline_spirv)
{
    size_t varint_size = 0;
    size_t blob_size = 0;

    if (code->size && !(code->meta.flags & VKD3D_SHADER_META_FLAG_REPLACED))
    {
        if (out_varint_size || inline_spirv)
            varint_size = vkd3d_compute_size_varint(code->code, code->size / sizeof(uint32_t));

        /* If we have a pipeline library, we will store a reference to the SPIR-V instead. */
        if (inline_spirv)
            blob_size += VKD3D_PIPELINE_BLOB_CHUNK_SIZE_VARIABLE(spirv, varint_size);
        else
            blob_size += VKD3D_PIPELINE_BLOB_CHUNK_SIZE(link);

        blob_size += VKD3D_PIPELINE_BLOB_CHUNK_SIZE(shader_meta);
    }

    if (out_varint_size)
        *out_varint_size = varint_size;
    return blob_size;
}

static void vkd3d_shader_code_serialize_inline(const struct vkd3d_shader_code *code,
        VkShaderStageFlagBits stage, size_t varint_size,
        struct vkd3d_pipeline_blob_chunk **inout_chunk)
{
    struct vkd3d_pipeline_blob_chunk *chunk = *inout_chunk;
    struct vkd3d_pipeline_blob_chunk_shader_meta *meta;
    struct vkd3d_pipeline_blob_chunk_spirv *spirv;

    if (code->size && !(code->meta.flags & VKD3D_SHADER_META_FLAG_REPLACED))
    {
        chunk->type = VKD3D_PIPELINE_BLOB_CHUNK_TYPE_VARINT_SPIRV | (stage << VKD3D_PIPELINE_BLOB_CHUNK_INDEX_SHIFT);
        chunk->size = sizeof(struct vkd3d_pipeline_blob_chunk_spirv) + varint_size;

        spirv = CAST_CHUNK_DATA(chunk, spirv);
        spirv->compressed_spirv_size = varint_size;
        spirv->decompressed_spirv_size = code->size;

        vkd3d_encode_varint(spirv->data, code->code, code->size / sizeof(uint32_t));
        chunk = finish_and_iterate_blob_chunk(chunk);

        /* Store meta information for SPIR-V. */
        chunk->type = VKD3D_PIPELINE_BLOB_CHUNK_TYPE_SHADER_META | (stage << VKD3D_PIPELINE_BLOB_CHUNK_INDEX_SHIFT);
        chunk->size = sizeof(*meta);
        meta = CAST_CHUNK_DATA(chunk, shader_meta);
        meta->meta = code->meta;
        chunk = finish_and_iterate_blob_chunk(chunk);
    }

    *inout_chunk = chunk;
}

static void vkd3d_shader_code_serialize_identifier(struct d3d12_pipeline_library *pipeline_library,
        const struct vkd3d_shader_code *code,
        const VkShaderModuleIdentifierEXT *identifier, VkShaderStageFlagBits stage,
        struct vkd3d_pipeline_blob_chunk **inout_chunk)
{
    struct vkd3d_pipeline_blob_chunk *chunk = *inout_chunk;
    struct vkd3d_pipeline_blob_chunk_shader_meta *meta;

    if (!identifier->identifierSize)
        return;

    /* Store identifier. */
    chunk->type = VKD3D_PIPELINE_BLOB_CHUNK_TYPE_SHADER_IDENTIFIER | (stage << VKD3D_PIPELINE_BLOB_CHUNK_INDEX_SHIFT);
    chunk->size = identifier->identifierSize;
    memcpy(chunk->data, identifier->identifier, chunk->size);
    chunk = finish_and_iterate_blob_chunk(chunk);

    /* Store meta information for SPIR-V. */
    chunk->type = VKD3D_PIPELINE_BLOB_CHUNK_TYPE_SHADER_META | (stage << VKD3D_PIPELINE_BLOB_CHUNK_INDEX_SHIFT);
    chunk->size = sizeof(*meta);
    meta = CAST_CHUNK_DATA(chunk, shader_meta);
    meta->meta = code->meta;
    chunk = finish_and_iterate_blob_chunk(chunk);

    *inout_chunk = chunk;
}

static void vkd3d_shader_code_serialize_referenced(struct d3d12_pipeline_library *pipeline_library,
        const struct vkd3d_shader_code *code,
        VkShaderStageFlagBits stage, size_t varint_size,
        struct vkd3d_pipeline_blob_chunk **inout_chunk)
{
    struct vkd3d_pipeline_blob_chunk *chunk = *inout_chunk;
    struct vkd3d_pipeline_blob_chunk_shader_meta *meta;
    struct vkd3d_pipeline_blob_chunk_spirv *spirv;
    struct vkd3d_pipeline_blob_internal *internal;
    struct vkd3d_pipeline_blob_chunk_link *link;
    struct vkd3d_cached_pipeline_entry entry;
    struct vkd3d_shader_code blob;
    size_t wrapped_varint_size;

    if (code->size && !(code->meta.flags & VKD3D_SHADER_META_FLAG_REPLACED))
    {
        entry.key.name_length = 0;
        entry.key.name = NULL;
        entry.data.is_new = 1;
        entry.data.state = NULL;

        wrapped_varint_size = sizeof(struct vkd3d_pipeline_blob_chunk_spirv) + varint_size;
        entry.data.blob_length = sizeof(*internal) + wrapped_varint_size;
        internal = vkd3d_malloc(entry.data.blob_length);

        spirv = CAST_CHUNK_DATA(internal, spirv);
        spirv->compressed_spirv_size = varint_size;
        spirv->decompressed_spirv_size = code->size;
        vkd3d_encode_varint(spirv->data, code->code, code->size / sizeof(uint32_t));

        entry.data.blob = internal;
        blob.code = spirv->data;
        blob.size = varint_size;
        entry.key.internal_key_hash = vkd3d_shader_hash(&blob);

        /* In stream archives, checksums are handled at the outer layer, just ignore them here. */
        if (!pipeline_library || !(pipeline_library->flags & VKD3D_PIPELINE_LIBRARY_FLAG_STREAM_ARCHIVE))
            internal->checksum = vkd3d_pipeline_blob_compute_data_checksum(internal->data, wrapped_varint_size);
        else
            internal->checksum = 0;

        /* For duplicate, we won't insert. Just free the blob. */
        if (!d3d12_pipeline_library_insert_hash_map_blob_internal(pipeline_library,
                &pipeline_library->spirv_cache_map, &entry))
        {
            vkd3d_free(internal);
        }
        else if (pipeline_library->disk_cache_listener)
        {
            vkd3d_pipeline_library_disk_cache_notify_blob_insert(pipeline_library->disk_cache_listener,
                    entry.key.internal_key_hash,
                    VKD3D_SERIALIZED_PIPELINE_STREAM_ENTRY_SPIRV,
                    entry.data.blob, entry.data.blob_length);
        }

        chunk->type = VKD3D_PIPELINE_BLOB_CHUNK_TYPE_VARINT_SPIRV_LINK | (stage << VKD3D_PIPELINE_BLOB_CHUNK_INDEX_SHIFT);
        chunk->size = sizeof(*link);

        link = CAST_CHUNK_DATA(chunk, link);
        link->hash = entry.key.internal_key_hash;
        chunk = finish_and_iterate_blob_chunk(chunk);

        /* Store meta information for SPIR-V. */
        chunk->type = VKD3D_PIPELINE_BLOB_CHUNK_TYPE_SHADER_META | (stage << VKD3D_PIPELINE_BLOB_CHUNK_INDEX_SHIFT);
        chunk->size = sizeof(*meta);
        meta = CAST_CHUNK_DATA(chunk, shader_meta);
        meta->meta = code->meta;
        chunk = finish_and_iterate_blob_chunk(chunk);
    }

    *inout_chunk = chunk;
}

static VkResult vkd3d_serialize_pipeline_state_inline(const struct d3d12_pipeline_state *state,
        struct vkd3d_pipeline_blob_chunk *chunk, size_t vk_pipeline_cache_size, const size_t *varint_size)
{
    const struct vkd3d_vk_device_procs *vk_procs = &state->device->vk_procs;
    size_t reference_size;
    unsigned int i;
    VkResult vr;

    if (state->vk_pso_cache)
    {
        /* Store PSO cache, or link to it if using pipeline cache. */
        chunk->type = VKD3D_PIPELINE_BLOB_CHUNK_TYPE_PIPELINE_CACHE;
        chunk->size = vk_pipeline_cache_size;
        reference_size = vk_pipeline_cache_size;
        /* In case driver leaves uninitialized memory for blob data. */
        memset(chunk->data, 0, vk_pipeline_cache_size);
        if ((vr = VK_CALL(vkGetPipelineCacheData(state->device->vk_device, state->vk_pso_cache,
                &reference_size, chunk->data))))
        {
            FIXME("Failed to serialize pipeline cache data, vr %d.\n", vr);
            return vr;
        }

        if (reference_size != vk_pipeline_cache_size)
        {
            FIXME("Mismatch in size for pipeline cache data %u != %u.\n",
                    (unsigned int)reference_size,
                    (unsigned int)vk_pipeline_cache_size);
        }

        chunk = finish_and_iterate_blob_chunk(chunk);
    }

    if (!state->pso_is_loaded_from_cached_blob)
    {
        if (d3d12_pipeline_state_is_graphics(state))
        {
            for (i = 0; i < state->graphics.stage_count; i++)
            {
                vkd3d_shader_code_serialize_inline(&state->graphics.code[i], state->graphics.stages[i].stage,
                        varint_size[i], &chunk);
            }
        }
        else if (d3d12_pipeline_state_is_compute(state))
        {
            vkd3d_shader_code_serialize_inline(&state->compute.code, VK_SHADER_STAGE_COMPUTE_BIT,
                    varint_size[0], &chunk);
        }
    }

    return VK_SUCCESS;
}

static VkResult vkd3d_serialize_pipeline_state_referenced(struct d3d12_pipeline_library *pipeline_library,
        const struct d3d12_pipeline_state *state, struct vkd3d_pipeline_blob_chunk *chunk,
        size_t vk_pipeline_cache_size, const size_t *varint_size)
{
    const struct vkd3d_vk_device_procs *vk_procs = &state->device->vk_procs;
    struct vkd3d_pipeline_blob_internal *internal;
    struct vkd3d_pipeline_blob_chunk_link *link;
    struct vkd3d_cached_pipeline_entry entry;
    struct vkd3d_shader_code blob;
    size_t reference_size;
    unsigned int i;
    VkResult vr;

    entry.key.name_length = 0;
    entry.key.name = NULL;
    entry.data.is_new = 1;
    entry.data.state = NULL;

    if (state->vk_pso_cache && (pipeline_library->flags & VKD3D_PIPELINE_LIBRARY_FLAG_SAVE_PSO_BLOB))
    {
        entry.data.blob_length = sizeof(*internal) + vk_pipeline_cache_size;
        internal = vkd3d_malloc(entry.data.blob_length);
        entry.data.blob = internal;

        reference_size = vk_pipeline_cache_size;
        /* In case driver leaves uninitialized memory for blob data. */
        memset(internal->data, 0, vk_pipeline_cache_size);
        if ((vr = VK_CALL(vkGetPipelineCacheData(state->device->vk_device, state->vk_pso_cache,
                &reference_size, internal->data))))
        {
            FIXME("Failed to serialize pipeline cache data, vr %d.\n", vr);
            return vr;
        }

        if (reference_size != vk_pipeline_cache_size)
        {
            FIXME("Mismatch in size for pipeline cache data %u != %u.\n",
                    (unsigned int)reference_size,
                    (unsigned int)vk_pipeline_cache_size);
        }

        blob.code = internal->data;
        blob.size = vk_pipeline_cache_size;
        entry.key.internal_key_hash = vkd3d_shader_hash(&blob);

        /* In stream archives, checksums are handled at the outer layer, just ignore them here. */
        if (!pipeline_library || !(pipeline_library->flags & VKD3D_PIPELINE_LIBRARY_FLAG_STREAM_ARCHIVE))
            internal->checksum = vkd3d_pipeline_blob_compute_data_checksum(blob.code, blob.size);
        else
            internal->checksum = 0;

        /* For duplicate, we won't insert. Just free the blob. */
        if (!d3d12_pipeline_library_insert_hash_map_blob_internal(pipeline_library,
                &pipeline_library->driver_cache_map, &entry))
        {
            vkd3d_free(internal);
        }
        else if (pipeline_library->disk_cache_listener)
        {
            vkd3d_pipeline_library_disk_cache_notify_blob_insert(pipeline_library->disk_cache_listener,
                    entry.key.internal_key_hash,
                    VKD3D_SERIALIZED_PIPELINE_STREAM_ENTRY_DRIVER_CACHE,
                    entry.data.blob, entry.data.blob_length);
        }

        /* Store PSO cache, or link to it if using pipeline cache. */
        chunk->type = VKD3D_PIPELINE_BLOB_CHUNK_TYPE_PIPELINE_CACHE_LINK;
        chunk->size = sizeof(*link);
        link = CAST_CHUNK_DATA(chunk, link);
        link->hash = entry.key.internal_key_hash;

        chunk = finish_and_iterate_blob_chunk(chunk);
    }

    if ((pipeline_library->flags & VKD3D_PIPELINE_LIBRARY_FLAG_SAVE_FULL_SPIRV) &&
            !state->pso_is_loaded_from_cached_blob)
    {
        if (d3d12_pipeline_state_is_graphics(state))
        {
            for (i = 0; i < state->graphics.stage_count; i++)
            {
                vkd3d_shader_code_serialize_referenced(pipeline_library,
                        &state->graphics.code[i], state->graphics.stages[i].stage,
                        varint_size[i], &chunk);
            }
        }
        else if (d3d12_pipeline_state_is_compute(state))
        {
            vkd3d_shader_code_serialize_referenced(pipeline_library,
                    &state->compute.code, VK_SHADER_STAGE_COMPUTE_BIT,
                    varint_size[0], &chunk);
        }
    }

    if (pipeline_library->flags & VKD3D_PIPELINE_LIBRARY_FLAG_SHADER_IDENTIFIER)
    {
        if (d3d12_pipeline_state_is_graphics(state))
        {
            for (i = 0; i < state->graphics.stage_count; i++)
            {
                vkd3d_shader_code_serialize_identifier(pipeline_library,
                        &state->graphics.code[i],
                        &state->graphics.identifiers[i], state->graphics.stages[i].stage,
                        &chunk);
            }
        }
        else if (d3d12_pipeline_state_is_compute(state))
        {
            vkd3d_shader_code_serialize_identifier(pipeline_library,
                    &state->compute.code,
                    &state->compute.identifier, VK_SHADER_STAGE_COMPUTE_BIT,
                    &chunk);
        }
    }

    return VK_SUCCESS;
}

VkResult vkd3d_serialize_pipeline_state(struct d3d12_pipeline_library *pipeline_library,
        const struct d3d12_pipeline_state *state, size_t *size, void *data)
{
    const VkPhysicalDeviceProperties *device_properties = &state->device->device_info.properties2.properties;
    const struct vkd3d_vk_device_procs *vk_procs = &state->device->vk_procs;
    struct vkd3d_pipeline_blob_chunk_pso_compat *pso_compat;
    size_t varint_size[VKD3D_MAX_SHADER_STAGES];
    struct vkd3d_pipeline_blob *blob = data;
    struct vkd3d_pipeline_blob_chunk *chunk;
    size_t vk_blob_size_pipeline_cache = 0;
    size_t total_size = sizeof(*blob);
    size_t vk_blob_size = 0;
    bool need_blob_sizes;
    unsigned int i;
    VkResult vr;

    need_blob_sizes = !pipeline_library || data;

    /* PSO compatibility information is global to a PSO. */
    vk_blob_size += VKD3D_PIPELINE_BLOB_CHUNK_SIZE(pso_compat);

    if (state->vk_pso_cache && (!pipeline_library || (pipeline_library->flags & VKD3D_PIPELINE_LIBRARY_FLAG_SAVE_PSO_BLOB)))
    {
        if (need_blob_sizes)
        {
            if ((vr = VK_CALL(vkGetPipelineCacheData(state->device->vk_device, state->vk_pso_cache, &vk_blob_size_pipeline_cache, NULL))))
            {
                ERR("Failed to retrieve pipeline cache size, vr %d.\n", vr);
                return vr;
            }
        }

        if (pipeline_library)
            vk_blob_size += VKD3D_PIPELINE_BLOB_CHUNK_SIZE(link);
        else
            vk_blob_size += VKD3D_PIPELINE_BLOB_CHUNK_SIZE_RAW(vk_blob_size_pipeline_cache);
    }

    if ((!pipeline_library || (pipeline_library->flags & VKD3D_PIPELINE_LIBRARY_FLAG_SAVE_FULL_SPIRV)) &&
            !state->pso_is_loaded_from_cached_blob)
    {
        if (d3d12_pipeline_state_is_graphics(state))
        {
            for (i = 0; i < state->graphics.stage_count; i++)
            {
                vk_blob_size += vkd3d_shader_code_compute_serialized_size(&state->graphics.code[i],
                        need_blob_sizes ? &varint_size[i] : NULL, !pipeline_library);
            }
        }
        else if (d3d12_pipeline_state_is_compute(state))
        {
            vk_blob_size += vkd3d_shader_code_compute_serialized_size(&state->compute.code,
                    need_blob_sizes ? &varint_size[0] : NULL, !pipeline_library);
        }
    }

    if (pipeline_library && (pipeline_library->flags & VKD3D_PIPELINE_LIBRARY_FLAG_SHADER_IDENTIFIER))
    {
        if (d3d12_pipeline_state_is_graphics(state))
        {
            for (i = 0; i < state->graphics.stage_count; i++)
            {
                if (state->graphics.identifiers[i].identifierSize)
                {
                    vk_blob_size += VKD3D_PIPELINE_BLOB_CHUNK_SIZE_RAW(state->graphics.identifiers[i].identifierSize);
                    vk_blob_size += VKD3D_PIPELINE_BLOB_CHUNK_SIZE(shader_meta);
                }
            }
        }
        else if (d3d12_pipeline_state_is_compute(state))
        {
            if (state->compute.identifier.identifierSize)
            {
                vk_blob_size += VKD3D_PIPELINE_BLOB_CHUNK_SIZE_RAW(state->compute.identifier.identifierSize);
                vk_blob_size += VKD3D_PIPELINE_BLOB_CHUNK_SIZE(shader_meta);
            }
        }
    }

    total_size += vk_blob_size;

    if (blob && *size < total_size)
        return VK_INCOMPLETE;

    if (blob)
    {
        blob->version = VKD3D_CACHE_BLOB_VERSION;
        blob->vendor_id = device_properties->vendorID;
        blob->device_id = device_properties->deviceID;
        blob->vkd3d_shader_interface_key = state->device->shader_interface_key;
        blob->vkd3d_build = vkd3d_build;

        if (pipeline_library && (pipeline_library->flags & VKD3D_PIPELINE_LIBRARY_FLAG_SHADER_IDENTIFIER))
        {
            memcpy(blob->cache_uuid,
                    pipeline_library->device->device_info.shader_module_identifier_properties.shaderModuleIdentifierAlgorithmUUID,
                    VK_UUID_SIZE);
        }
        else if (!pipeline_library || (pipeline_library->flags & VKD3D_PIPELINE_LIBRARY_FLAG_USE_PIPELINE_CACHE_UUID))
            memcpy(blob->cache_uuid, device_properties->pipelineCacheUUID, VK_UUID_SIZE);
        else
            memset(blob->cache_uuid, 0, VK_UUID_SIZE);

        chunk = CAST_CHUNK_BASE(blob);

        chunk->type = VKD3D_PIPELINE_BLOB_CHUNK_TYPE_PSO_COMPAT;
        chunk->size = sizeof(*pso_compat);
        pso_compat = CAST_CHUNK_DATA(chunk, pso_compat);
        pso_compat->compat = state->pipeline_cache_compat;
        chunk = finish_and_iterate_blob_chunk(chunk);

        if (pipeline_library)
        {
            vkd3d_serialize_pipeline_state_referenced(pipeline_library, state, chunk,
                    vk_blob_size_pipeline_cache, varint_size);
        }
        else
        {
            vkd3d_serialize_pipeline_state_inline(state, chunk,
                    vk_blob_size_pipeline_cache, varint_size);
        }

        /* In stream archives, checksums are handled at the outer layer, just ignore them here. */
        if (!pipeline_library || !(pipeline_library->flags & VKD3D_PIPELINE_LIBRARY_FLAG_STREAM_ARCHIVE))
            blob->checksum = vkd3d_pipeline_blob_compute_data_checksum(blob->data, vk_blob_size);
        else
            blob->checksum = 0;
    }

    *size = total_size;
    return VK_SUCCESS;
}

static uint32_t vkd3d_cached_pipeline_hash_name(const void *key)
{
    const struct vkd3d_cached_pipeline_key *k = key;
    uint32_t hash = 0;
    size_t i;

    for (i = 0; i < k->name_length; i += 4)
    {
        uint32_t accum = 0;
        memcpy(&accum, (const char*)k->name + i,
                min(k->name_length - i, sizeof(accum)));
        hash = hash_combine(hash, accum);
    }

    return hash;
}

static uint32_t vkd3d_cached_pipeline_hash_internal(const void *key)
{
    const struct vkd3d_cached_pipeline_key *k = key;
    return hash_uint64(k->internal_key_hash);
}

static bool vkd3d_cached_pipeline_compare_name(const void *key, const struct hash_map_entry *entry)
{
    const struct vkd3d_cached_pipeline_entry *e = (const struct vkd3d_cached_pipeline_entry*)entry;
    const struct vkd3d_cached_pipeline_key *k = key;

    return k->name_length == e->key.name_length &&
            !memcmp(k->name, e->key.name, k->name_length);
}

static bool vkd3d_cached_pipeline_compare_internal(const void *key, const struct hash_map_entry *entry)
{
    const struct vkd3d_cached_pipeline_entry *e = (const struct vkd3d_cached_pipeline_entry*)entry;
    const struct vkd3d_cached_pipeline_key *k = key;
    return k->internal_key_hash == e->key.internal_key_hash;
}

struct vkd3d_serialized_pipeline_toc_entry
{
    uint64_t blob_offset;
    uint32_t name_length;
    uint32_t blob_length;
};
STATIC_ASSERT(sizeof(struct vkd3d_serialized_pipeline_toc_entry) == 16);

#define VKD3D_PIPELINE_LIBRARY_VERSION_TOC MAKE_MAGIC('V','K','L',4)
#define VKD3D_PIPELINE_LIBRARY_VERSION_STREAM MAKE_MAGIC('V','K','S',4)

struct vkd3d_serialized_pipeline_library_toc
{
    uint32_t version;
    uint32_t vendor_id;
    uint32_t device_id;
    uint32_t spirv_count;
    uint32_t driver_cache_count;
    uint32_t pipeline_count;
    uint64_t vkd3d_build;
    uint64_t vkd3d_shader_interface_key;
    /* Refers to pipelineCacheUUID if we're using VkPipelineCache blobs,
     * or shaderModuleIdentifierAlgorithmUUID if using shader module identifiers.
     * With the nature of UUIDs, we don't risk random mismatches if
     * a blob cache UUID is consumed by shader module identifiers and vice versa. */
    uint8_t cache_uuid[VK_UUID_SIZE];
    struct vkd3d_serialized_pipeline_toc_entry entries[];
};
STATIC_ASSERT(sizeof(struct vkd3d_serialized_pipeline_library_toc) ==
        offsetof(struct vkd3d_serialized_pipeline_library_toc, entries));
STATIC_ASSERT(sizeof(struct vkd3d_serialized_pipeline_library_toc) == 40 + VK_UUID_SIZE);

/* Binary layout:
 * - Header
 * - spirv_count x toc_entries [Varint compressed SPIR-V]
 * - driver_cache_count x toc_entries [VkPipelineCache data]
 * - pipeline_count x toc_entries [Contains references to SPIR-V and VkPipelineCache blobs]
 * - After toc entries, raw data is placed. TOC entries refer to keys (names) and values by offsets into this buffer.
 * - TOC entry offsets for names are implicit. The name lengths are tightly packed from the start of the raw data buffer.
 *   Name lengths of 0 are treated as u64 hashes. Used for SPIR-V cache and VkPipelineCache cache.
 *   Name entries are allocated in toc_entry order.
 * - For blobs, a u64 offset + u32 size pair is added.
 * - After toc entries, we have the name table.
 */

/*
 * A raw blob is treated as a vkd3d_pipeline_blob or vkd3d_pipeline_blob_internal.
 * The full blob type is used for D3D12 PSOs. These contain:
 * - Versioning of various kinds. If there is a mismatch we return the appropriate error.
 * - Checksum is used as sanity check in case we have a corrupt archive.
 * - Chunked data[].
 * - This chunked data is a typical stream of { type, length, data }. A D3D12 PSO stores various information here, such as
 *   - Root signature compatibility
 *   - SPIR-V shader hash references per stage
 *   - SPIR-V shader meta information, which is reflection data that we would otherwise get from vkd3d-shader
 *   - Hash of the VkPipelineCache data
 */

/*
 * An internal blob is just checksum + data.
 * This data does not need versioning information since it's fully internal to the library implementation and is only
 * referenced after the D3D12 blob header is validated.
 */

/* Rationale for this split format is:
 * - It is implied that the pipeline library can be used directly from an mmap-ed on-disk file,
 *   since users cannot free the pointer to library once created.
 *   In this situation, we should scan through just the TOC to begin with to avoid page faulting on potentially 100s of MBs.
 *   It is also more cache friendly this way.
 * - Having a more split TOC structure like this makes it easier to add SPIR-V deduplication and PSO cache deduplication.
 */

/* The stream variant. Blobs are emitted one after the other with header + data. */

/* It's possible to just make this header into a bucket hash for e.g. Fossilize. */
struct vkd3d_serialized_pipeline_library_stream
{
    uint32_t version;
    uint32_t vendor_id;
    uint32_t device_id;
    uint32_t reserved;
    uint64_t vkd3d_build;
    uint64_t vkd3d_shader_interface_key;
    /* Mostly irrelevant since we use GLOBAL_PIPELINE_CACHE by default for stream archives. */
    uint8_t cache_uuid[VK_UUID_SIZE];
    uint8_t entries[];
};
STATIC_ASSERT(sizeof(struct vkd3d_serialized_pipeline_library_stream) ==
        offsetof(struct vkd3d_serialized_pipeline_library_stream, entries));
STATIC_ASSERT(sizeof(struct vkd3d_serialized_pipeline_library_stream) == 32 + VK_UUID_SIZE);

/* ID3D12PipelineLibrary */
static inline struct d3d12_pipeline_library *impl_from_ID3D12PipelineLibrary(d3d12_pipeline_library_iface *iface)
{
    return CONTAINING_RECORD(iface, struct d3d12_pipeline_library, ID3D12PipelineLibrary_iface);
}

static void d3d12_pipeline_library_serialize_entry(
        const struct vkd3d_cached_pipeline_entry *entry,
        struct vkd3d_serialized_pipeline_toc_entry *header,
        uint8_t *data, size_t name_offset, size_t blob_offset)
{
    header->blob_offset = blob_offset;
    header->name_length = entry->key.name_length;
    header->blob_length = entry->data.blob_length;

    if (entry->key.name_length)
        memcpy(data + name_offset, entry->key.name, entry->key.name_length);
    else
        memcpy(data + name_offset, &entry->key.internal_key_hash, sizeof(entry->key.internal_key_hash));

    memcpy(data + blob_offset, entry->data.blob, entry->data.blob_length);
}

static void d3d12_pipeline_library_cleanup_map(struct hash_map *map)
{
    size_t i;

    for (i = 0; i < map->entry_count; i++)
    {
        struct vkd3d_cached_pipeline_entry *e = (struct vkd3d_cached_pipeline_entry*)hash_map_get_entry(map, i);

        if (e->entry.flags & HASH_MAP_ENTRY_OCCUPIED)
        {
            if (e->data.is_new)
            {
                vkd3d_free((void*)e->key.name);
                vkd3d_free((void*)e->data.blob);
            }

            if (e->data.state)
                d3d12_pipeline_state_dec_ref(e->data.state);
        }
    }

    hash_map_free(map);
}

static void d3d12_pipeline_library_cleanup(struct d3d12_pipeline_library *pipeline_library, struct d3d12_device *device)
{
    d3d12_pipeline_library_cleanup_map(&pipeline_library->pso_map);
    d3d12_pipeline_library_cleanup_map(&pipeline_library->driver_cache_map);
    d3d12_pipeline_library_cleanup_map(&pipeline_library->spirv_cache_map);

    d3d_destruction_notifier_free(&pipeline_library->destruction_notifier);
    vkd3d_private_store_destroy(&pipeline_library->private_store);
    rwlock_destroy(&pipeline_library->mutex);
    rwlock_destroy(&pipeline_library->internal_hashmap_mutex);
}

static HRESULT STDMETHODCALLTYPE d3d12_pipeline_library_QueryInterface(d3d12_pipeline_library_iface *iface,
        REFIID riid, void **object)
{
    struct d3d12_pipeline_library *pipeline_library = impl_from_ID3D12PipelineLibrary(iface);

    TRACE("iface %p, riid %s, object %p.\n", iface, debugstr_guid(riid), object);

    if (!object)
        return E_POINTER;

    if (IsEqualGUID(riid, &IID_ID3D12PipelineLibrary)
            || IsEqualGUID(riid, &IID_ID3D12PipelineLibrary1)
            || IsEqualGUID(riid, &IID_ID3D12DeviceChild)
            || IsEqualGUID(riid, &IID_ID3D12Object)
            || IsEqualGUID(riid, &IID_IUnknown))
    {
        ID3D12PipelineLibrary1_AddRef(iface);
        *object = iface;
        return S_OK;
    }

    if (IsEqualGUID(riid, &IID_ID3DDestructionNotifier))
    {
        ID3DDestructionNotifier_AddRef(&pipeline_library->destruction_notifier.ID3DDestructionNotifier_iface);
        *object = &pipeline_library->destruction_notifier.ID3DDestructionNotifier_iface;
        return S_OK;
    }

    WARN("%s not implemented, returning E_NOINTERFACE.\n", debugstr_guid(riid));

    *object = NULL;
    return E_NOINTERFACE;
}

void d3d12_pipeline_library_inc_ref(struct d3d12_pipeline_library *pipeline_library)
{
    InterlockedIncrement(&pipeline_library->internal_refcount);
}

void d3d12_pipeline_library_dec_ref(struct d3d12_pipeline_library *pipeline_library)
{
    ULONG refcount = InterlockedDecrement(&pipeline_library->internal_refcount);
    if (!refcount)
    {
        d3d12_pipeline_library_cleanup(pipeline_library, pipeline_library->device);
        vkd3d_free(pipeline_library);
    }
}

ULONG d3d12_pipeline_library_inc_public_ref(struct d3d12_pipeline_library *pipeline_library)
{
    unsigned int refcount = InterlockedIncrement(&pipeline_library->refcount);
    if (refcount == 1)
        d3d12_device_add_ref(pipeline_library->device);
    TRACE("%p increasing refcount to %u.\n", pipeline_library, refcount);
    return refcount;
}

ULONG d3d12_pipeline_library_dec_public_ref(struct d3d12_pipeline_library *pipeline_library)
{
    struct d3d12_device *device = pipeline_library->device;
    unsigned int refcount = InterlockedDecrement(&pipeline_library->refcount);
    TRACE("%p decreasing refcount to %u.\n", pipeline_library, refcount);
    if (!refcount)
    {
        d3d_destruction_notifier_notify(&pipeline_library->destruction_notifier);

        d3d12_pipeline_library_dec_ref(pipeline_library);
        d3d12_device_release(device);
    }
    return refcount;
}

static ULONG STDMETHODCALLTYPE d3d12_pipeline_library_AddRef(d3d12_pipeline_library_iface *iface)
{
    struct d3d12_pipeline_library *pipeline_library = impl_from_ID3D12PipelineLibrary(iface);
    return d3d12_pipeline_library_inc_public_ref(pipeline_library);
}

static ULONG STDMETHODCALLTYPE d3d12_pipeline_library_Release(d3d12_pipeline_library_iface *iface)
{
    struct d3d12_pipeline_library *pipeline_library = impl_from_ID3D12PipelineLibrary(iface);
    return d3d12_pipeline_library_dec_public_ref(pipeline_library);
}

static HRESULT STDMETHODCALLTYPE d3d12_pipeline_library_GetPrivateData(d3d12_pipeline_library_iface *iface,
        REFGUID guid, UINT *data_size, void *data)
{
    struct d3d12_pipeline_library *pipeline_library = impl_from_ID3D12PipelineLibrary(iface);

    TRACE("iface %p, guid %s, data_size %p, data %p.\n", iface, debugstr_guid(guid), data_size, data);

    return vkd3d_get_private_data(&pipeline_library->private_store, guid, data_size, data);
}

static HRESULT STDMETHODCALLTYPE d3d12_pipeline_library_SetPrivateData(d3d12_pipeline_library_iface *iface,
        REFGUID guid, UINT data_size, const void *data)
{
    struct d3d12_pipeline_library *pipeline_library = impl_from_ID3D12PipelineLibrary(iface);

    TRACE("iface %p, guid %s, data_size %u, data %p.\n", iface, debugstr_guid(guid), data_size, data);

    return vkd3d_set_private_data(&pipeline_library->private_store, guid, data_size, data,
            NULL, NULL);
}

static HRESULT STDMETHODCALLTYPE d3d12_pipeline_library_SetPrivateDataInterface(d3d12_pipeline_library_iface *iface,
        REFGUID guid, const IUnknown *data)
{
    struct d3d12_pipeline_library *pipeline_library = impl_from_ID3D12PipelineLibrary(iface);

    TRACE("iface %p, guid %s, data %p.\n", iface, debugstr_guid(guid), data);

    return vkd3d_set_private_data_interface(&pipeline_library->private_store, guid, data,
            NULL, NULL);
}

static HRESULT STDMETHODCALLTYPE d3d12_pipeline_library_GetDevice(d3d12_pipeline_library_iface *iface,
        REFIID iid, void **device)
{
    struct d3d12_pipeline_library *pipeline_library = impl_from_ID3D12PipelineLibrary(iface);

    TRACE("iface %p, iid %s, device %p.\n", iface, debugstr_guid(iid), device);

    return d3d12_device_query_interface(pipeline_library->device, iid, device);
}

static HRESULT STDMETHODCALLTYPE d3d12_pipeline_library_StorePipeline(d3d12_pipeline_library_iface *iface,
        LPCWSTR name, ID3D12PipelineState *pipeline)
{
    struct d3d12_pipeline_library *pipeline_library = impl_from_ID3D12PipelineLibrary(iface);
    struct d3d12_pipeline_state *pipeline_state = impl_from_ID3D12PipelineState(pipeline);
    struct vkd3d_cached_pipeline_entry entry;
    void *new_name, *new_blob;
    VkResult vr;
    HRESULT hr;
    int rc;

    TRACE("iface %p, name %s, pipeline %p.\n", iface, debugstr_w(name), pipeline);

    if (VKD3D_CONFIG_FLAG_IS_SET(PIPELINE_LIBRARY_LOG))
        INFO("Serializing pipeline to library.\n");

    if ((rc = rwlock_lock_read(&pipeline_library->mutex)))
    {
        ERR("Failed to lock mutex, rc %d.\n", rc);
        return hresult_from_errno(rc);
    }

    entry.key.name_length = vkd3d_wcslen(name) * sizeof(WCHAR);
    entry.key.name = name;
    entry.key.internal_key_hash = 0;

    if (hash_map_find(&pipeline_library->pso_map, &entry.key))
    {
        WARN("Pipeline %s already exists.\n", debugstr_w(name));
        rwlock_unlock_read(&pipeline_library->mutex);
        return E_INVALIDARG;
    }

    /* We need to allocate persistent storage for the name */
    if (!(new_name = vkd3d_malloc(entry.key.name_length)))
    {
        rwlock_unlock_read(&pipeline_library->mutex);
        return E_OUTOFMEMORY;
    }

    memcpy(new_name, name, entry.key.name_length);
    entry.key.name = new_name;

    if (FAILED(vr = vkd3d_serialize_pipeline_state(pipeline_library, pipeline_state, &entry.data.blob_length, NULL)))
    {
        vkd3d_free(new_name);
        rwlock_unlock_read(&pipeline_library->mutex);
        return hresult_from_vk_result(vr);
    }

    if (!(new_blob = vkd3d_malloc(entry.data.blob_length)))
    {
        vkd3d_free(new_name);
        rwlock_unlock_read(&pipeline_library->mutex);
        return E_OUTOFMEMORY;
    }

    if (FAILED(vr = vkd3d_serialize_pipeline_state(pipeline_library, pipeline_state, &entry.data.blob_length, new_blob)))
    {
        vkd3d_free(new_name);
        vkd3d_free(new_blob);
        rwlock_unlock_read(&pipeline_library->mutex);
        return hresult_from_vk_result(vr);
    }

    rwlock_unlock_read(&pipeline_library->mutex);

    entry.data.blob = new_blob;
    entry.data.is_new = 1;
    entry.data.state = pipeline_state;

    /* Now is the time to promote to a writer lock. */
    if ((rc = rwlock_lock_write(&pipeline_library->mutex)))
    {
        ERR("Failed to lock mutex, rc %d.\n", rc);
        vkd3d_free(new_name);
        vkd3d_free(new_blob);
        return hresult_from_errno(rc);
    }

    /* Detected duplicate late, but be accurate in how we report this. */
    if (hash_map_find(&pipeline_library->pso_map, &entry.key))
    {
        WARN("Pipeline %s already exists.\n", debugstr_w(name));
        hr = E_INVALIDARG;
    }
    else if (!d3d12_pipeline_library_insert_hash_map_blob_locked(pipeline_library, &pipeline_library->pso_map, &entry))
    {
        /* This path shouldn't happen unless there are OOM scenarios. */
        hr = E_OUTOFMEMORY;
    }
    else
    {
        /* If we get a subsequent LoadLibrary, we have to hand it back out again.
         * API tests inform us that we need internal ref-count here. */
        d3d12_pipeline_state_inc_ref(pipeline_state);
        hr = S_OK;
    }

    rwlock_unlock_write(&pipeline_library->mutex);

    if (FAILED(hr))
    {
        vkd3d_free(new_name);
        vkd3d_free(new_blob);
    }

    return hr;
}

static HRESULT d3d12_pipeline_library_load_pipeline(struct d3d12_pipeline_library *pipeline_library, LPCWSTR name,
        VkPipelineBindPoint bind_point, struct d3d12_pipeline_state_desc *desc, struct d3d12_pipeline_state **state)
{
    struct vkd3d_pipeline_cache_compatibility pipeline_cache_compat;
    const struct vkd3d_cached_pipeline_entry *e;
    struct d3d12_pipeline_state *existing_state;
    struct d3d12_root_signature *root_signature;
    struct d3d12_pipeline_state *cached_state;
    struct vkd3d_cached_pipeline_key key;
    HRESULT hr;
    int rc;

    if ((rc = rwlock_lock_read(&pipeline_library->mutex)))
    {
        ERR("Failed to lock mutex, rc %d.\n", rc);
        return hresult_from_errno(rc);
    }

    key.name_length = vkd3d_wcslen(name) * sizeof(WCHAR);
    key.name = name;

    if (!(e = (const struct vkd3d_cached_pipeline_entry*)hash_map_find(&pipeline_library->pso_map, &key)))
    {
        WARN("Pipeline %s does not exist.\n", debugstr_w(name));
        rwlock_unlock_read(&pipeline_library->mutex);
        return E_INVALIDARG;
    }

    /* Docs say that applications have to consider thread safety here:
     * https://docs.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12device1-createpipelinelibrary#thread-safety.
     * However, it seems questionable to rely on that, so just do cmpxchg replacements. */
    cached_state = vkd3d_atomic_ptr_load_explicit(&e->data.state, vkd3d_memory_order_acquire);

    if (cached_state)
    {
        rwlock_unlock_read(&pipeline_library->mutex);

        /* If we have handed out the PSO once, just need to do a quick validation. */
        memset(&pipeline_cache_compat, 0, sizeof(pipeline_cache_compat));
        vkd3d_pipeline_cache_compat_from_state_desc(&pipeline_cache_compat, desc);

        if (desc->root_signature)
        {
            root_signature = impl_from_ID3D12RootSignature(desc->root_signature);
            if (root_signature)
                pipeline_cache_compat.root_signature_compat_hash = root_signature->pso_compatibility_hash;
        }
        else if (cached_state->root_signature_compat_hash_is_dxbc_derived)
        {
            /* If we have no explicit root signature and the existing PSO didn't either,
             * just inherit the compat hash from PSO to avoid comparing them.
             * The hash depends entirely on the DXBC blob either way. */
            pipeline_cache_compat.root_signature_compat_hash = cached_state->pipeline_cache_compat.root_signature_compat_hash;
        }

        if (memcmp(&pipeline_cache_compat, &cached_state->pipeline_cache_compat, sizeof(pipeline_cache_compat)) != 0)
        {
            if (VKD3D_CONFIG_FLAG_IS_SET(PIPELINE_LIBRARY_LOG))
                INFO("Attempt to load existing PSO from library, but failed argument validation.\n");
            return E_INVALIDARG;
        }

        if (VKD3D_CONFIG_FLAG_IS_SET(PIPELINE_LIBRARY_LOG))
            INFO("Handing out existing pipeline state object.\n");

        *state = cached_state;
        d3d12_pipeline_state_inc_public_ref(cached_state);
        return S_OK;
    }
    else
    {
        desc->cached_pso.blob.CachedBlobSizeInBytes = e->data.blob_length;
        desc->cached_pso.blob.pCachedBlob = e->data.blob;
        desc->cached_pso.library = pipeline_library;
        rwlock_unlock_read(&pipeline_library->mutex);

        /* Don't hold locks while creating pipeline, it takes *some* time to validate and decompress stuff,
         * and in heavily multi-threaded scenarios we want to go as wide as we can. */
        if (FAILED(hr = d3d12_pipeline_state_create(pipeline_library->device, bind_point, desc, &cached_state)))
            return hr;

        /* These really should not fail ... */
        rwlock_lock_read(&pipeline_library->mutex);
        e = (const struct vkd3d_cached_pipeline_entry*)hash_map_find(&pipeline_library->pso_map, &key);
        existing_state = vkd3d_atomic_ptr_compare_exchange(&e->data.state, NULL, cached_state,
                vkd3d_memory_order_acq_rel, vkd3d_memory_order_acquire);
        rwlock_unlock_read(&pipeline_library->mutex);

        if (!existing_state)
        {
            /* Successfully replaced. */
            d3d12_pipeline_state_inc_ref(cached_state);
            *state = cached_state;
        }
        else
        {
            /* Other thread ended up winning while we were creating the PSO.
             * This shouldn't be legal D3D12 API usage according to docs, but be safe ... */
            WARN("Race condition detected.\n");
            d3d12_pipeline_state_dec_ref(cached_state);
            d3d12_pipeline_state_inc_public_ref(existing_state);
            *state = existing_state;
        }
        return S_OK;
    }
}

static HRESULT STDMETHODCALLTYPE d3d12_pipeline_library_LoadGraphicsPipeline(d3d12_pipeline_library_iface *iface,
        LPCWSTR name, const D3D12_GRAPHICS_PIPELINE_STATE_DESC *desc, REFIID iid, void **pipeline_state)
{
    struct d3d12_pipeline_library *pipeline_library = impl_from_ID3D12PipelineLibrary(iface);
    struct d3d12_pipeline_state_desc pipeline_desc;
    struct d3d12_pipeline_state *object;
    HRESULT hr;

    TRACE("iface %p, name %s, desc %p, iid %s, pipeline_state %p.\n", iface,
            debugstr_w(name), desc, debugstr_guid(iid), pipeline_state);

    if (VKD3D_CONFIG_FLAG_IS_SET(PIPELINE_LIBRARY_LOG))
        INFO("Attempting LoadGraphicsPipeline.\n");

    if (FAILED(hr = vkd3d_pipeline_state_desc_from_d3d12_graphics_desc(&pipeline_desc, desc)))
        return hr;

    if (FAILED(hr = d3d12_pipeline_library_load_pipeline(pipeline_library,
            name, VK_PIPELINE_BIND_POINT_GRAPHICS, &pipeline_desc, &object)))
        return hr;

    return return_interface(&object->ID3D12PipelineState_iface,
            &IID_ID3D12PipelineState, iid, pipeline_state);
}

static HRESULT STDMETHODCALLTYPE d3d12_pipeline_library_LoadComputePipeline(d3d12_pipeline_library_iface *iface,
        LPCWSTR name, const D3D12_COMPUTE_PIPELINE_STATE_DESC *desc, REFIID iid, void **pipeline_state)
{
    struct d3d12_pipeline_library *pipeline_library = impl_from_ID3D12PipelineLibrary(iface);
    struct d3d12_pipeline_state_desc pipeline_desc;
    struct d3d12_pipeline_state *object;
    HRESULT hr;

    TRACE("iface %p, name %s, desc %p, iid %s, pipeline_state %p.\n", iface,
            debugstr_w(name), desc, debugstr_guid(iid), pipeline_state);

    if (VKD3D_CONFIG_FLAG_IS_SET(PIPELINE_LIBRARY_LOG))
        INFO("Attempting LoadComputePipeline.\n");

    if (FAILED(hr = vkd3d_pipeline_state_desc_from_d3d12_compute_desc(&pipeline_desc, desc)))
        return hr;

    if (FAILED(hr = d3d12_pipeline_library_load_pipeline(pipeline_library,
            name, VK_PIPELINE_BIND_POINT_COMPUTE, &pipeline_desc, &object)))
        return hr;

    return return_interface(&object->ID3D12PipelineState_iface,
            &IID_ID3D12PipelineState, iid, pipeline_state);
}

static size_t d3d12_pipeline_library_get_aligned_name_table_size(struct d3d12_pipeline_library *pipeline_library)
{
    return align(pipeline_library->total_name_table_size, VKD3D_PIPELINE_BLOB_ALIGN);
}

static size_t d3d12_pipeline_library_get_serialized_size(struct d3d12_pipeline_library *pipeline_library)
{
    size_t total_size = 0;

    /* Stream archives are not serialized as a monolithic blob. */
    if (pipeline_library->flags & VKD3D_PIPELINE_LIBRARY_FLAG_STREAM_ARCHIVE)
        return 0;

    total_size += sizeof(struct vkd3d_serialized_pipeline_library_toc);
    total_size += sizeof(struct vkd3d_serialized_pipeline_toc_entry) * pipeline_library->pso_map.used_count;
    total_size += sizeof(struct vkd3d_serialized_pipeline_toc_entry) * pipeline_library->spirv_cache_map.used_count;
    total_size += sizeof(struct vkd3d_serialized_pipeline_toc_entry) * pipeline_library->driver_cache_map.used_count;
    total_size += d3d12_pipeline_library_get_aligned_name_table_size(pipeline_library);
    total_size += pipeline_library->total_blob_size;

    return total_size;
}

static SIZE_T STDMETHODCALLTYPE d3d12_pipeline_library_GetSerializedSize(d3d12_pipeline_library_iface *iface)
{
    struct d3d12_pipeline_library *pipeline_library = impl_from_ID3D12PipelineLibrary(iface);
    size_t total_size;
    int rc;

    TRACE("iface %p.\n", iface);

    if ((rc = rwlock_lock_read(&pipeline_library->mutex)))
    {
        ERR("Failed to lock mutex, rc %d.\n", rc);
        return 0;
    }

    if ((rc = rwlock_lock_read(&pipeline_library->internal_hashmap_mutex)))
    {
        ERR("Failed to lock mutex, rc %d.\n", rc);
        rwlock_unlock_read(&pipeline_library->mutex);
        return 0;
    }

    total_size = d3d12_pipeline_library_get_serialized_size(pipeline_library);

    rwlock_unlock_read(&pipeline_library->mutex);
    rwlock_unlock_read(&pipeline_library->internal_hashmap_mutex);
    return total_size;
}

static void d3d12_pipeline_library_serialize_hash_map(const struct hash_map *map,
        struct vkd3d_serialized_pipeline_toc_entry **inout_toc_entries, uint8_t *serialized_data,
        size_t *inout_name_offset, size_t *inout_blob_offset)
{
    struct vkd3d_serialized_pipeline_toc_entry *toc_entries = *inout_toc_entries;
    size_t name_offset = *inout_name_offset;
    size_t blob_offset = *inout_blob_offset;
    uint32_t i;

    for (i = 0; i < map->entry_count; i++)
    {
        struct vkd3d_cached_pipeline_entry *e = (struct vkd3d_cached_pipeline_entry*)hash_map_get_entry(map, i);

        if (e->entry.flags & HASH_MAP_ENTRY_OCCUPIED)
        {
            d3d12_pipeline_library_serialize_entry(e, toc_entries, serialized_data, name_offset, blob_offset);
            toc_entries++;
            name_offset += e->key.name_length ? e->key.name_length : sizeof(e->key.internal_key_hash);
            blob_offset += align(e->data.blob_length, VKD3D_PIPELINE_BLOB_ALIGN);
        }
    }

    *inout_toc_entries = toc_entries;
    *inout_name_offset = name_offset;
    *inout_blob_offset = blob_offset;
}

static void d3d12_pipeline_library_serialize_stream_archive_header(struct d3d12_pipeline_library *pipeline_library,
        struct vkd3d_serialized_pipeline_library_stream *header)
{
    const VkPhysicalDeviceProperties *device_properties = &pipeline_library->device->device_info.properties2.properties;
    header->version = VKD3D_PIPELINE_LIBRARY_VERSION_STREAM;
    header->vendor_id = device_properties->vendorID;
    header->device_id = device_properties->deviceID;
    header->reserved = 0;
    header->vkd3d_build = vkd3d_build;
    header->vkd3d_shader_interface_key = pipeline_library->device->shader_interface_key;

    if (pipeline_library->flags & VKD3D_PIPELINE_LIBRARY_FLAG_SHADER_IDENTIFIER)
    {
        memcpy(header->cache_uuid,
                pipeline_library->device->device_info.shader_module_identifier_properties.shaderModuleIdentifierAlgorithmUUID,
                VK_UUID_SIZE);
    }
    else if (pipeline_library->flags & VKD3D_PIPELINE_LIBRARY_FLAG_USE_PIPELINE_CACHE_UUID)
        memcpy(header->cache_uuid, device_properties->pipelineCacheUUID, VK_UUID_SIZE);
    else
        memset(header->cache_uuid, 0, VK_UUID_SIZE);
}

static HRESULT d3d12_pipeline_library_serialize(struct d3d12_pipeline_library *pipeline_library,
        void *data, size_t data_size)
{
    const VkPhysicalDeviceProperties *device_properties = &pipeline_library->device->device_info.properties2.properties;
    struct vkd3d_serialized_pipeline_library_toc *header = data;
    struct vkd3d_serialized_pipeline_toc_entry *toc_entries;
    uint64_t driver_cache_size;
    uint8_t *serialized_data;
    size_t total_toc_entries;
    size_t required_size;
    uint64_t spirv_size;
    size_t name_offset;
    size_t blob_offset;
    uint64_t pso_size;
    void *output_data;

    /* Stream archives are not serialized as a monolithic blob. */
    if (pipeline_library->flags & VKD3D_PIPELINE_LIBRARY_FLAG_STREAM_ARCHIVE)
        return E_INVALIDARG;

    required_size = d3d12_pipeline_library_get_serialized_size(pipeline_library);
    if (data_size < required_size)
        return E_INVALIDARG;

    output_data = NULL;

    if (pipeline_library->input_blob_length)
    {
        /* Check if we need a workaround.
         * FF XVI unserializes a pipeline library with pointer A, but then re-serializes it back to pointer A.
         * We read straight from pointer A when unserializing since the pointer has to remain alive.
         * https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12device1-createpipelinelibrary
         * > The pointer provided as input to this method must remain valid for the lifetime of the object returned.
         * > For efficiency reasons, the data is not copied.
         * However, this game seems to rely on re-serialized data to remain bit-exact in same order,
         * which our implementation does not guarantee, and we end up generating a corrupt name table.
         * If there is memory overlap, serialize to a temp buffer instead.
         * */
        uintptr_t overlap_lo, overlap_hi;
        uintptr_t output_lo, output_hi;
        uintptr_t input_lo, input_hi;

        input_lo = (uintptr_t)pipeline_library->input_blob;
        input_hi = input_lo + pipeline_library->input_blob_length - 1;

        output_lo = (uintptr_t)data;
        output_hi = output_lo + data_size - 1;

        overlap_lo = max(input_lo, output_lo);
        overlap_hi = min(input_hi, output_hi);

        if (overlap_lo <= overlap_hi)
        {
            WARN("Invalid API usage. Application attempts to serialize to memory owned by this pipeline library. Falling back.\n");
            output_data = data;
            data = vkd3d_malloc(required_size);
            header = data;
        }
    }

    header->version = VKD3D_PIPELINE_LIBRARY_VERSION_TOC;
    header->vendor_id = device_properties->vendorID;
    header->device_id = device_properties->deviceID;
    header->pipeline_count = pipeline_library->pso_map.used_count;
    header->spirv_count = pipeline_library->spirv_cache_map.used_count;
    header->driver_cache_count = pipeline_library->driver_cache_map.used_count;
    header->vkd3d_build = vkd3d_build;
    header->vkd3d_shader_interface_key = pipeline_library->device->shader_interface_key;

    if (pipeline_library->flags & VKD3D_PIPELINE_LIBRARY_FLAG_SHADER_IDENTIFIER)
    {
        memcpy(header->cache_uuid,
                pipeline_library->device->device_info.shader_module_identifier_properties.shaderModuleIdentifierAlgorithmUUID,
                VK_UUID_SIZE);
    }
    else if (pipeline_library->flags & VKD3D_PIPELINE_LIBRARY_FLAG_USE_PIPELINE_CACHE_UUID)
        memcpy(header->cache_uuid, device_properties->pipelineCacheUUID, VK_UUID_SIZE);
    else
        memset(header->cache_uuid, 0, VK_UUID_SIZE);

    total_toc_entries = header->pipeline_count + header->spirv_count + header->driver_cache_count;

    toc_entries = header->entries;
    serialized_data = (uint8_t *)&toc_entries[total_toc_entries];
    name_offset = 0;
    blob_offset = d3d12_pipeline_library_get_aligned_name_table_size(pipeline_library);

    spirv_size = blob_offset;
    d3d12_pipeline_library_serialize_hash_map(&pipeline_library->spirv_cache_map, &toc_entries,
            serialized_data, &name_offset, &blob_offset);
    spirv_size = blob_offset - spirv_size;

    driver_cache_size = blob_offset;
    d3d12_pipeline_library_serialize_hash_map(&pipeline_library->driver_cache_map, &toc_entries,
            serialized_data, &name_offset, &blob_offset);
    driver_cache_size = blob_offset - driver_cache_size;

    pso_size = blob_offset;
    d3d12_pipeline_library_serialize_hash_map(&pipeline_library->pso_map, &toc_entries,
            serialized_data, &name_offset, &blob_offset);
    pso_size = blob_offset - pso_size;

    if (VKD3D_CONFIG_FLAG_IS_SET(PIPELINE_LIBRARY_LOG))
    {
        INFO("Serializing pipeline library (%"PRIu64" bytes):\n"
            "  TOC overhead: %"PRIu64" bytes\n"
            "  Name table overhead: %"PRIu64" bytes\n"
            "  D3D12 PSO count: %u (%"PRIu64" bytes)\n"
            "  Unique SPIR-V count: %u (%"PRIu64" bytes)\n"
            "  Unique VkPipelineCache count: %u (%"PRIu64" bytes)\n",
            (uint64_t)data_size,
            (uint64_t)(serialized_data - (const uint8_t*)data),
            (uint64_t)name_offset,
            header->pipeline_count, pso_size,
            header->spirv_count, spirv_size,
            header->driver_cache_count, driver_cache_size);
    }

    if (output_data)
    {
        memcpy(output_data, data, required_size);
        vkd3d_free(data);
    }

    return S_OK;
}

static HRESULT STDMETHODCALLTYPE d3d12_pipeline_library_Serialize(d3d12_pipeline_library_iface *iface,
        void *data, SIZE_T data_size)
{
    struct d3d12_pipeline_library *pipeline_library = impl_from_ID3D12PipelineLibrary(iface);
    HRESULT hr;
    int rc;

    TRACE("iface %p.\n", iface);

    if ((rc = rwlock_lock_read(&pipeline_library->mutex)))
    {
        ERR("Failed to lock mutex, rc %d.\n", rc);
        return E_FAIL;
    }

    if ((rc = rwlock_lock_read(&pipeline_library->internal_hashmap_mutex)))
    {
        ERR("Failed to lock mutex, rc %d.\n", rc);
        rwlock_unlock_read(&pipeline_library->mutex);
        return E_FAIL;
    }

    hr = d3d12_pipeline_library_serialize(pipeline_library, data, data_size);
    rwlock_unlock_read(&pipeline_library->mutex);
    rwlock_unlock_read(&pipeline_library->internal_hashmap_mutex);
    return hr;
}

static HRESULT STDMETHODCALLTYPE d3d12_pipeline_library_LoadPipeline(d3d12_pipeline_library_iface *iface,
        LPCWSTR name, const D3D12_PIPELINE_STATE_STREAM_DESC *desc, REFIID iid, void **pipeline_state)
{
    struct d3d12_pipeline_library *pipeline_library = impl_from_ID3D12PipelineLibrary(iface);
    struct d3d12_pipeline_state_desc pipeline_desc;
    struct d3d12_pipeline_state *object;
    VkPipelineBindPoint pipeline_type;
    HRESULT hr;

    TRACE("iface %p, name %s, desc %p, iid %s, pipeline_state %p.\n", iface,
            debugstr_w(name), desc, debugstr_guid(iid), pipeline_state);

    if (VKD3D_CONFIG_FLAG_IS_SET(PIPELINE_LIBRARY_LOG))
        INFO("Attempting LoadPipeline.\n");

    if (FAILED(hr = vkd3d_pipeline_state_desc_from_d3d12_stream_desc(&pipeline_desc, desc, &pipeline_type)))
        return hr;

    if (FAILED(hr = d3d12_pipeline_library_load_pipeline(pipeline_library,
            name, pipeline_type, &pipeline_desc, &object)))
        return hr;

    return return_interface(&object->ID3D12PipelineState_iface,
            &IID_ID3D12PipelineState, iid, pipeline_state);
}

static CONST_VTBL struct ID3D12PipelineLibrary1Vtbl d3d12_pipeline_library_vtbl =
{
    /* IUnknown methods */
    d3d12_pipeline_library_QueryInterface,
    d3d12_pipeline_library_AddRef,
    d3d12_pipeline_library_Release,
    /* ID3D12Object methods */
    d3d12_pipeline_library_GetPrivateData,
    d3d12_pipeline_library_SetPrivateData,
    d3d12_pipeline_library_SetPrivateDataInterface,
    (void *)d3d12_object_SetName,
    /* ID3D12DeviceChild methods */
    d3d12_pipeline_library_GetDevice,
    /* ID3D12PipelineLibrary methods */
    d3d12_pipeline_library_StorePipeline,
    d3d12_pipeline_library_LoadGraphicsPipeline,
    d3d12_pipeline_library_LoadComputePipeline,
    d3d12_pipeline_library_GetSerializedSize,
    d3d12_pipeline_library_Serialize,
    /* ID3D12PipelineLibrary1 methods */
    d3d12_pipeline_library_LoadPipeline,
};

static HRESULT d3d12_pipeline_library_unserialize_hash_map(
        struct d3d12_pipeline_library *pipeline_library,
        const struct vkd3d_serialized_pipeline_toc_entry *entries,
        size_t entries_count, struct hash_map *map,
        const uint8_t *serialized_data_base, size_t serialized_data_size,
        const uint8_t **inout_name_table)
{
    const uint8_t *name_table = *inout_name_table;
    uint32_t i;

    /* The application is not allowed to free the blob, so we
     * can safely use pointers without copying the data first. */
    for (i = 0; i < entries_count; i++)
    {
        const struct vkd3d_serialized_pipeline_toc_entry *toc_entry = &entries[i];
        struct vkd3d_cached_pipeline_entry entry;

        entry.key.name_length = toc_entry->name_length;

        if (entry.key.name_length)
        {
            entry.key.name = name_table;
            entry.key.internal_key_hash = 0;
            /* Verify that name table entry does not overflow. */
            if (name_table + entry.key.name_length > serialized_data_base + serialized_data_size)
                return E_INVALIDARG;
            name_table += entry.key.name_length;
        }
        else
        {
            entry.key.name = NULL;
            entry.key.internal_key_hash = 0;
            /* Verify that name table entry does not overflow. */
            if (name_table + sizeof(entry.key.internal_key_hash) > serialized_data_base + serialized_data_size)
                return E_INVALIDARG;
            memcpy(&entry.key.internal_key_hash, name_table, sizeof(entry.key.internal_key_hash));
            name_table += sizeof(entry.key.internal_key_hash);
        }

        /* Verify that blob entry does not overflow. */
        if (toc_entry->blob_offset + toc_entry->blob_length > serialized_data_size)
            return E_INVALIDARG;

        entry.data.blob_length = toc_entry->blob_length;
        entry.data.blob = serialized_data_base + toc_entry->blob_offset;
        entry.data.is_new = 0;
        entry.data.state = NULL;

        if (!d3d12_pipeline_library_insert_hash_map_blob_locked(pipeline_library, map, &entry))
            return E_OUTOFMEMORY;
    }

    *inout_name_table = name_table;
    return S_OK;
}

static HRESULT d3d12_pipeline_library_validate_stream_format_header(struct d3d12_pipeline_library *pipeline_library,
        struct d3d12_device *device, const void *blob, size_t blob_length)
{
    const VkPhysicalDeviceProperties *device_properties = &device->device_info.properties2.properties;
    const struct vkd3d_serialized_pipeline_library_stream *header = blob;

    if (blob_length < sizeof(*header) || header->version != VKD3D_PIPELINE_LIBRARY_VERSION_STREAM)
        return D3D12_ERROR_DRIVER_VERSION_MISMATCH;

    if (header->device_id != device_properties->deviceID || header->vendor_id != device_properties->vendorID)
        return D3D12_ERROR_ADAPTER_NOT_FOUND;

    if (header->vkd3d_build != vkd3d_build)
        return D3D12_ERROR_DRIVER_VERSION_MISMATCH;

    if (header->vkd3d_shader_interface_key != device->shader_interface_key)
        return D3D12_ERROR_DRIVER_VERSION_MISMATCH;

    /* If we never store pipeline caches, we don't have to care about pipeline cache UUID. */
    if (pipeline_library->flags & VKD3D_PIPELINE_LIBRARY_FLAG_USE_PIPELINE_CACHE_UUID)
        if (memcmp(header->cache_uuid, device_properties->pipelineCacheUUID, VK_UUID_SIZE) != 0)
            return D3D12_ERROR_DRIVER_VERSION_MISMATCH;

    if (pipeline_library->flags & VKD3D_PIPELINE_LIBRARY_FLAG_SHADER_IDENTIFIER)
    {
        if (memcmp(header->cache_uuid,
                device->device_info.shader_module_identifier_properties.shaderModuleIdentifierAlgorithmUUID,
                VK_UUID_SIZE) != 0)
        {
            return D3D12_ERROR_DRIVER_VERSION_MISMATCH;
        }
    }

    return S_OK;
}

static HRESULT d3d12_pipeline_library_read_blob_stream_format(struct d3d12_pipeline_library *pipeline_library,
        struct d3d12_device *device, const void *blob, size_t blob_length)
{
    const struct vkd3d_serialized_pipeline_library_stream *header = blob;
    const struct vkd3d_serialized_pipeline_stream_entry *entries;
    struct vkd3d_cached_pipeline_entry entry;
    uint64_t blob_length_saved = blob_length;
    uint32_t driver_cache_count = 0;
    uint32_t pipeline_count = 0;
    bool early_teardown = false;
    uint32_t spirv_count = 0;
    uint32_t aligned_size;
    struct hash_map *map;
    HRESULT hr;

    if (FAILED(hr = d3d12_pipeline_library_validate_stream_format_header(pipeline_library, device, blob, blob_length)))
        return hr;

    entries = (const struct vkd3d_serialized_pipeline_stream_entry *)header->entries;
    blob_length -= offsetof(struct vkd3d_serialized_pipeline_library_stream, entries);

    while (blob_length >= sizeof(*entries))
    {
        /* Parsing this can take a long time. Tear down as quick as we can. */
        if (vkd3d_atomic_uint32_load_explicit(&pipeline_library->stream_archive_cancellation_point,
                vkd3d_memory_order_relaxed))
        {
            INFO("Device teardown request received, stopping parse early.\n");
            early_teardown = true;
            break;
        }

        blob_length -= sizeof(*entries);
        aligned_size = align(entries->size, VKD3D_PIPELINE_BLOB_ALIGN);

        /* Sliced files are expected to work since application may terminate in the middle of writing. */
        if (blob_length < aligned_size)
        {
            INFO("Sliced stream cache entry detected. Ignoring rest of archive.\n");
            break;
        }

        if (!vkd3d_serialized_pipeline_stream_entry_validate(entries->data, entries))
        {
            INFO("Corrupt stream cache entry detected. Ignoring rest of archive.\n");
            break;
        }

        entry.key.name_length = 0;
        entry.key.name = NULL;
        entry.key.internal_key_hash = entries->hash;
        entry.data.blob_length = entries->size;
        entry.data.blob = entries->data;
        /* The read-only portion of the stream archive is backed by mmap so we avoid committing too much memory.
         * Similar idea as normal application pipeline libraries. */
        entry.data.is_new = 0;
        entry.data.state = NULL;

        switch (entries->type)
        {
            case VKD3D_SERIALIZED_PIPELINE_STREAM_ENTRY_SPIRV:
                map = &pipeline_library->spirv_cache_map;
                spirv_count++;
                break;

            case VKD3D_SERIALIZED_PIPELINE_STREAM_ENTRY_DRIVER_CACHE:
                map = &pipeline_library->driver_cache_map;
                driver_cache_count++;
                break;

            case VKD3D_SERIALIZED_PIPELINE_STREAM_ENTRY_PIPELINE:
                map = &pipeline_library->pso_map;
                pipeline_count++;
                break;

            default:
                FIXME("Unrecognized type %u.\n", entries->type);
                map = NULL;
                break;
        }

        if (map)
        {
            /* If async flag is set it means we're parsing from a thread, and we must lock since application
             * might be busy trying to create pipelines at this time.
             * If we're parsing at device init, we don't need to lock. */
            if (pipeline_library->flags & VKD3D_PIPELINE_LIBRARY_FLAG_STREAM_ARCHIVE_PARSE_ASYNC)
            {
                if (entries->type == VKD3D_SERIALIZED_PIPELINE_STREAM_ENTRY_PIPELINE)
                {
                    /* Pipeline entries are handled with the main mutex. */
                    rwlock_lock_write(&pipeline_library->mutex);
                    d3d12_pipeline_library_insert_hash_map_blob_locked(pipeline_library, map, &entry);
                    rwlock_unlock_write(&pipeline_library->mutex);
                }
                else
                {
                    /* Non-PSO caches use the internal lock implicitly here. */
                    d3d12_pipeline_library_insert_hash_map_blob_internal(pipeline_library, map, &entry);
                }
            }
            else
                d3d12_pipeline_library_insert_hash_map_blob_locked(pipeline_library, map, &entry);
        }

        blob_length -= aligned_size;
        entries = (const struct vkd3d_serialized_pipeline_stream_entry *)&entries->data[aligned_size];
    }

    if (!early_teardown && VKD3D_CONFIG_FLAG_IS_SET(PIPELINE_LIBRARY_LOG))
    {
        INFO("Loading stream pipeline library (%"PRIu64" bytes):\n"
                "  D3D12 PSO count: %u\n"
                "  Unique SPIR-V count: %u\n"
                "  Unique VkPipelineCache count: %u\n",
                blob_length_saved,
                pipeline_count,
                spirv_count,
                driver_cache_count);
    }

    return S_OK;
}

static HRESULT d3d12_pipeline_library_read_blob_toc_format(struct d3d12_pipeline_library *pipeline_library,
        struct d3d12_device *device, const void *blob, size_t blob_length)
{
    const VkPhysicalDeviceProperties *device_properties = &device->device_info.properties2.properties;
    const struct vkd3d_serialized_pipeline_library_toc *header = blob;
    const uint8_t *serialized_data_base;
    size_t serialized_data_size;
    const uint8_t *name_table;
    size_t header_entry_size;
    size_t total_toc_entries;
    uint32_t i;
    HRESULT hr;

    /* For reference later when we serialize. Need a workaround. */
    pipeline_library->input_blob = blob;
    pipeline_library->input_blob_length = blob_length;

    /* Same logic as for pipeline blobs, indicate that the app needs
     * to rebuild the pipeline library in case vkd3d itself or the
     * underlying device/driver changed */
    if (blob_length < sizeof(*header) || header->version != VKD3D_PIPELINE_LIBRARY_VERSION_TOC)
    {
        if (VKD3D_CONFIG_FLAG_IS_SET(PIPELINE_LIBRARY_LOG))
            INFO("Rejecting pipeline library due to invalid header version.\n");
        return D3D12_ERROR_DRIVER_VERSION_MISMATCH;
    }

    if (header->device_id != device_properties->deviceID || header->vendor_id != device_properties->vendorID)
    {
        if (VKD3D_CONFIG_FLAG_IS_SET(PIPELINE_LIBRARY_LOG))
            INFO("Rejecting pipeline library due to vendorID/deviceID mismatch.\n");
        return D3D12_ERROR_ADAPTER_NOT_FOUND;
    }

    if (header->vkd3d_build != vkd3d_build)
    {
        if (VKD3D_CONFIG_FLAG_IS_SET(PIPELINE_LIBRARY_LOG))
            INFO("Rejecting pipeline library due to vkd3d-proton build mismatch.\n");
        return D3D12_ERROR_DRIVER_VERSION_MISMATCH;
    }

    if (header->vkd3d_shader_interface_key != device->shader_interface_key)
    {
        if (VKD3D_CONFIG_FLAG_IS_SET(PIPELINE_LIBRARY_LOG))
            INFO("Rejecting pipeline library due to vkd3d-proton shader interface key mismatch.\n");
        return D3D12_ERROR_DRIVER_VERSION_MISMATCH;
    }

    /* If we never store pipeline caches, we don't have to care about pipeline cache UUID. */
    if (pipeline_library->flags & VKD3D_PIPELINE_LIBRARY_FLAG_USE_PIPELINE_CACHE_UUID)
    {
        if (memcmp(header->cache_uuid, device_properties->pipelineCacheUUID, VK_UUID_SIZE) != 0)
        {
            if (VKD3D_CONFIG_FLAG_IS_SET(PIPELINE_LIBRARY_LOG))
                INFO("Rejecting pipeline library due to pipelineCacheUUID mismatch.\n");
            return D3D12_ERROR_DRIVER_VERSION_MISMATCH;
        }
    }

    if (pipeline_library->flags & VKD3D_PIPELINE_LIBRARY_FLAG_SHADER_IDENTIFIER)
    {
        if (memcmp(header->cache_uuid,
                device->device_info.shader_module_identifier_properties.shaderModuleIdentifierAlgorithmUUID,
                VK_UUID_SIZE) != 0)
        {
            if (VKD3D_CONFIG_FLAG_IS_SET(PIPELINE_LIBRARY_LOG))
                INFO("Rejecting pipeline library due to shaderModuleIdentifierAlgorithmUUID mismatch.\n");
            return D3D12_ERROR_DRIVER_VERSION_MISMATCH;
        }
    }

    total_toc_entries = header->pipeline_count + header->spirv_count + header->driver_cache_count;

    header_entry_size = offsetof(struct vkd3d_serialized_pipeline_library_toc, entries) +
            total_toc_entries * sizeof(struct vkd3d_serialized_pipeline_toc_entry);

    if (blob_length < header_entry_size)
    {
        if (VKD3D_CONFIG_FLAG_IS_SET(PIPELINE_LIBRARY_LOG))
            INFO("Rejecting pipeline library due to too small blob length compared to expected size.\n");
        return D3D12_ERROR_DRIVER_VERSION_MISMATCH;
    }

    serialized_data_size = blob_length - header_entry_size;
    serialized_data_base = (const uint8_t *)&header->entries[total_toc_entries];
    name_table = serialized_data_base;

    i = 0;

    if (FAILED(hr = d3d12_pipeline_library_unserialize_hash_map(pipeline_library,
            &header->entries[i], header->spirv_count,
            &pipeline_library->spirv_cache_map, serialized_data_base, serialized_data_size,
            &name_table)))
        return hr;
    i += header->spirv_count;

    if (FAILED(hr = d3d12_pipeline_library_unserialize_hash_map(pipeline_library,
            &header->entries[i], header->driver_cache_count,
            &pipeline_library->driver_cache_map, serialized_data_base, serialized_data_size,
            &name_table)))
        return hr;
    i += header->driver_cache_count;

    if (FAILED(hr = d3d12_pipeline_library_unserialize_hash_map(pipeline_library,
            &header->entries[i], header->pipeline_count,
            &pipeline_library->pso_map, serialized_data_base, serialized_data_size,
            &name_table)))
        return hr;
    i += header->pipeline_count;

    if (VKD3D_CONFIG_FLAG_IS_SET(PIPELINE_LIBRARY_LOG))
    {
        INFO("Loading pipeline library (%"PRIu64" bytes):\n"
                "  D3D12 PSO count: %u\n"
                "  Unique SPIR-V count: %u\n"
                "  Unique VkPipelineCache count: %u\n",
                (uint64_t)blob_length,
                header->pipeline_count,
                header->spirv_count,
                header->driver_cache_count);
    }

    return S_OK;
}

static HRESULT d3d12_pipeline_library_read_blob(struct d3d12_pipeline_library *pipeline_library,
        struct d3d12_device *device, const void *blob, size_t blob_length)
{
    /* For stream archives, we are expected to call the appropriate parsing function after creation. */
    if (pipeline_library->flags & VKD3D_PIPELINE_LIBRARY_FLAG_STREAM_ARCHIVE)
        return E_INVALIDARG;

    /* For app-visible pipeline library, this format moves all TOC information to beginning of blob
     * which optimizes for parsing speed. */
    return d3d12_pipeline_library_read_blob_toc_format(pipeline_library, device, blob, blob_length);
}

static HRESULT d3d12_pipeline_library_init(struct d3d12_pipeline_library *pipeline_library,
        struct d3d12_device *device, const void *blob, size_t blob_length, uint32_t flags)
{
    bool internal_keys;
    HRESULT hr;
    int rc;

    memset(pipeline_library, 0, sizeof(*pipeline_library));
    pipeline_library->ID3D12PipelineLibrary_iface.lpVtbl = &d3d12_pipeline_library_vtbl;
    pipeline_library->refcount = 1;
    pipeline_library->internal_refcount = 1;
    pipeline_library->flags = flags;

    /* Mutually exclusive features. */
    if ((flags & VKD3D_PIPELINE_LIBRARY_FLAG_USE_PIPELINE_CACHE_UUID) &&
            (flags & VKD3D_PIPELINE_LIBRARY_FLAG_SHADER_IDENTIFIER))
        return E_INVALIDARG;

    /* Mutually exclusive features. */
    if ((flags & VKD3D_PIPELINE_LIBRARY_FLAG_SAVE_FULL_SPIRV) &&
            (flags & VKD3D_PIPELINE_LIBRARY_FLAG_SHADER_IDENTIFIER))
        return E_INVALIDARG;

    if (!blob_length && blob)
        return E_INVALIDARG;

    if ((rc = rwlock_init(&pipeline_library->mutex)))
        return hresult_from_errno(rc);

    if ((rc = rwlock_init(&pipeline_library->internal_hashmap_mutex)))
    {
        rwlock_destroy(&pipeline_library->mutex);
        return hresult_from_errno(rc);
    }

    internal_keys = !!(flags & VKD3D_PIPELINE_LIBRARY_FLAG_INTERNAL_KEYS);

    hash_map_init(&pipeline_library->spirv_cache_map, vkd3d_cached_pipeline_hash_internal,
            vkd3d_cached_pipeline_compare_internal, sizeof(struct vkd3d_cached_pipeline_entry));
    hash_map_init(&pipeline_library->driver_cache_map, vkd3d_cached_pipeline_hash_internal,
            vkd3d_cached_pipeline_compare_internal, sizeof(struct vkd3d_cached_pipeline_entry));
    hash_map_init(&pipeline_library->pso_map,
            internal_keys ? vkd3d_cached_pipeline_hash_internal : vkd3d_cached_pipeline_hash_name,
            internal_keys ? vkd3d_cached_pipeline_compare_internal : vkd3d_cached_pipeline_compare_name,
            sizeof(struct vkd3d_cached_pipeline_entry));

    if (blob_length)
    {
        hr = d3d12_pipeline_library_read_blob(pipeline_library, device, blob, blob_length);

        if (VKD3D_CONFIG_FLAG_IS_SET(PIPELINE_LIBRARY_IGNORE_MISMATCH_DRIVER) &&
                (hr == D3D12_ERROR_ADAPTER_NOT_FOUND || hr == D3D12_ERROR_DRIVER_VERSION_MISMATCH))
        {
            /* Sigh ... Otherwise, certain games might never create a replacement
             * pipeline library and never serialize out pipeline libraries. */
            INFO("Application provided a pipeline library which does not match with what we expect.\n"
                 "Creating an empty pipeline library instead as a workaround.\n");
            hr = S_OK;
        }

        if (FAILED(hr))
            goto cleanup_hash_map;
    }
    else if (VKD3D_CONFIG_FLAG_IS_SET(PIPELINE_LIBRARY_LOG))
        INFO("Creating empty pipeline library.\n");

    if (FAILED(hr = vkd3d_private_store_init(&pipeline_library->private_store)))
        goto cleanup_mutex;

    d3d_destruction_notifier_init(&pipeline_library->destruction_notifier, (IUnknown*)&pipeline_library->ID3D12PipelineLibrary_iface);
    d3d12_device_add_ref(pipeline_library->device = device);
    return hr;

cleanup_hash_map:
    hash_map_free(&pipeline_library->pso_map);
    hash_map_free(&pipeline_library->spirv_cache_map);
    hash_map_free(&pipeline_library->driver_cache_map);
cleanup_mutex:
    rwlock_destroy(&pipeline_library->mutex);
    return hr;
}

HRESULT d3d12_pipeline_library_create(struct d3d12_device *device, const void *blob,
        size_t blob_length, uint32_t flags, struct d3d12_pipeline_library **pipeline_library)
{
    struct d3d12_pipeline_library *object;
    HRESULT hr;

    if (!(object = vkd3d_malloc(sizeof(*object))))
        return E_OUTOFMEMORY;

    if (FAILED(hr = d3d12_pipeline_library_init(object, device, blob, blob_length, flags)))
    {
        if (hr == E_OUTOFMEMORY)
            ERR("d3d12_pipeline_library_init failed with E_OUTOFMEMORY. This is likely a symptom of corrupt blob.\n");
        vkd3d_free(object);
        return hr;
    }

    TRACE("Created pipeline library %p.\n", object);

    *pipeline_library = object;
    return S_OK;
}

void vkd3d_pipeline_cache_compat_from_state_desc(struct vkd3d_pipeline_cache_compatibility *compat,
        const struct d3d12_pipeline_state_desc *desc)
{
    const D3D12_SHADER_BYTECODE *code_list[] = {
        &desc->vs,
        &desc->as,
        &desc->ms,
        &desc->hs,
        &desc->ds,
        &desc->gs,
        &desc->ps,
        &desc->cs,
    };
    unsigned int output_index = 0;
    uint64_t state_hash;
    unsigned int i;

    state_hash = hash_fnv1_init();

    /* Combined, all this information should serve as a unique key for a PSO.
     * TODO: Use this to look up cached PSOs in on-disk caches. */
#define H8(v) state_hash = hash_fnv1_iterate_u8(state_hash, v)
#define H32(v) state_hash = hash_fnv1_iterate_u32(state_hash, v)
#define HF32(v) state_hash = hash_fnv1_iterate_f32(state_hash, v)
#define HS(v) state_hash = hash_fnv1_iterate_string(state_hash, v)
    if (!desc->cs.BytecodeLength)
    {
        H32(desc->stream_output.RasterizedStream);
        H32(desc->stream_output.NumEntries);
        H32(desc->stream_output.NumStrides);
        for (i = 0; i < desc->stream_output.NumStrides; i++)
            H32(desc->stream_output.pBufferStrides[i]);
        for (i = 0; i < desc->stream_output.NumEntries; i++)
        {
            H32(desc->stream_output.pSODeclaration[i].ComponentCount);
            H32(desc->stream_output.pSODeclaration[i].OutputSlot);
            H32(desc->stream_output.pSODeclaration[i].SemanticIndex);
            H32(desc->stream_output.pSODeclaration[i].StartComponent);
            H32(desc->stream_output.pSODeclaration[i].Stream);
            HS(desc->stream_output.pSODeclaration[i].SemanticName);
        }
        H32(desc->blend_state.IndependentBlendEnable);
        H32(desc->blend_state.AlphaToCoverageEnable);

        /* Per-RT state */
        H32(desc->rtv_formats.NumRenderTargets);
        for (i = 0; i < desc->rtv_formats.NumRenderTargets; i++)
        {
            H32(desc->blend_state.RenderTarget[i].RenderTargetWriteMask);
            H32(desc->blend_state.RenderTarget[i].BlendEnable);
            H32(desc->blend_state.RenderTarget[i].LogicOpEnable);
            H32(desc->blend_state.RenderTarget[i].DestBlend);
            H32(desc->blend_state.RenderTarget[i].DestBlendAlpha);
            H32(desc->blend_state.RenderTarget[i].SrcBlend);
            H32(desc->blend_state.RenderTarget[i].SrcBlendAlpha);
            H32(desc->blend_state.RenderTarget[i].BlendOp);
            H32(desc->blend_state.RenderTarget[i].BlendOpAlpha);
            H32(desc->blend_state.RenderTarget[i].LogicOpEnable);
            H32(desc->blend_state.RenderTarget[i].LogicOp);
            H32(desc->rtv_formats.RTFormats[i]);
        }

        H32(desc->sample_mask);

        /* Raster state */
        H32(desc->rasterizer_state.FillMode);
        H32(desc->rasterizer_state.CullMode);
        H32(desc->rasterizer_state.FrontCounterClockwise);
        H32(desc->rasterizer_state.DepthBias);
        HF32(desc->rasterizer_state.DepthBiasClamp);
        HF32(desc->rasterizer_state.SlopeScaledDepthBias);
        H32(desc->rasterizer_state.DepthClipEnable);
        H32(desc->rasterizer_state.LineRasterizationMode);
        H32(desc->rasterizer_state.ForcedSampleCount);
        H32(desc->rasterizer_state.ConservativeRaster);

        /* Depth-stencil state. */
        H32(desc->depth_stencil_state.DepthEnable);
        H32(desc->depth_stencil_state.DepthWriteMask);
        H32(desc->depth_stencil_state.DepthFunc);
        H32(desc->depth_stencil_state.StencilEnable);
        H32(desc->depth_stencil_state.FrontFace.StencilFailOp);
        H32(desc->depth_stencil_state.FrontFace.StencilDepthFailOp);
        H32(desc->depth_stencil_state.FrontFace.StencilPassOp);
        H32(desc->depth_stencil_state.FrontFace.StencilFunc);
        H32(desc->depth_stencil_state.FrontFace.StencilReadMask);
        H32(desc->depth_stencil_state.FrontFace.StencilWriteMask);
        H32(desc->depth_stencil_state.BackFace.StencilFailOp);
        H32(desc->depth_stencil_state.BackFace.StencilDepthFailOp);
        H32(desc->depth_stencil_state.BackFace.StencilPassOp);
        H32(desc->depth_stencil_state.BackFace.StencilFunc);
        H32(desc->depth_stencil_state.BackFace.StencilReadMask);
        H32(desc->depth_stencil_state.BackFace.StencilWriteMask);
        H32(desc->depth_stencil_state.DepthBoundsTestEnable);

        /* Input layout. */
        H32(desc->input_layout.NumElements);
        for (i = 0; i < desc->input_layout.NumElements; i++)
        {
            HS(desc->input_layout.pInputElementDescs[i].SemanticName);
            H32(desc->input_layout.pInputElementDescs[i].SemanticIndex);
            H32(desc->input_layout.pInputElementDescs[i].Format);
            H32(desc->input_layout.pInputElementDescs[i].InputSlot);
            H32(desc->input_layout.pInputElementDescs[i].AlignedByteOffset);
            H32(desc->input_layout.pInputElementDescs[i].InputSlotClass);
            H32(desc->input_layout.pInputElementDescs[i].InstanceDataStepRate);
        }

        H32(desc->strip_cut_value);
        H32(desc->primitive_topology_type);
        H32(desc->dsv_format);

        /* Sample desc */
        H32(desc->sample_desc.Count);
        H32(desc->sample_desc.Quality);

        /* View instancing */
        H32(desc->view_instancing_desc.ViewInstanceCount);
        for (i = 0; i < desc->view_instancing_desc.ViewInstanceCount; i++)
        {
            H32(desc->view_instancing_desc.pViewInstanceLocations[i].RenderTargetArrayIndex);
            H32(desc->view_instancing_desc.pViewInstanceLocations[i].ViewportArrayIndex);
        }
        H32(desc->view_instancing_desc.Flags);
        if (desc->view_instancing_desc.ViewInstanceCount)
        {
            /* Translator/location ABI revision; old blobs must not bypass it. */
            H32(0x56494c31);
            H32(desc->force_view_draw_loop);
        }
    }
    H32(desc->node_mask);
    H32(desc->flags);
#undef H8
#undef H32
#undef HF32
#undef HS

    compat->state_desc_compat_hash = state_hash;

    for (i = 0; i < ARRAY_SIZE(code_list) && output_index < ARRAY_SIZE(compat->dxbc_blob_hashes); i++)
    {
        if (code_list[i]->BytecodeLength)
        {
            const struct vkd3d_shader_code dxbc = { code_list[i]->pShaderBytecode, code_list[i]->BytecodeLength };
            compat->dxbc_blob_hashes[output_index] = vkd3d_shader_hash(&dxbc);
            if (VKD3D_CONFIG_FLAG_IS_SET(PIPELINE_LIBRARY_LOG))
                INFO("Shader hash: %016"PRIx64".\n", compat->dxbc_blob_hashes[output_index]);
            compat->dxbc_blob_hashes[output_index] = hash_fnv1_iterate_u8(compat->dxbc_blob_hashes[output_index], i);
            output_index++;
        }
    }
}

uint64_t vkd3d_pipeline_cache_compatibility_condense(const struct vkd3d_pipeline_cache_compatibility *compat)
{
    unsigned int i;
    uint64_t h;

    h = hash_fnv1_init();
    h = hash_fnv1_iterate_u64(h, compat->state_desc_compat_hash);
    h = hash_fnv1_iterate_u64(h, compat->root_signature_compat_hash);
    for (i = 0; i < ARRAY_SIZE(compat->dxbc_blob_hashes); i++)
        h = hash_fnv1_iterate_u64(h, compat->dxbc_blob_hashes[i]);
    return h;
}

static HRESULT vkd3d_pipeline_library_disk_cache_save_pipeline_state(struct vkd3d_pipeline_library_disk_cache *cache,
        const struct vkd3d_pipeline_library_disk_cache_item *item)
{
    struct d3d12_pipeline_library *library = cache->library;
    struct vkd3d_cached_pipeline_entry entry;
    void *new_blob;
    VkResult vr;
    int rc;

    /* Try to avoid taking writer locks until we're absolutely forced to.
     * It's fairly likely we'll see duplicates here, so we should avoid stalling
     * when multiple threads are hammering us with PSO creation. */

    entry.key.name_length = 0;
    entry.key.name = NULL;
    entry.key.internal_key_hash = vkd3d_pipeline_cache_compatibility_condense(&item->state->pipeline_cache_compat);

    if ((rc = rwlock_lock_read(&library->mutex)))
    {
        ERR("Failed to lock mutex, rc %d.\n", rc);
        return hresult_from_errno(rc);
    }

    if (hash_map_find(&library->pso_map, &entry.key))
    {
        /* This could happen if a parallel thread tried to create the same PSO.
         * In a single threaded scenario we would find the PSO when creating the PSO,
         * and we would never try to enter this path. */
        rwlock_unlock_read(&library->mutex);
        return E_INVALIDARG;
    }

    if (FAILED(vr = vkd3d_serialize_pipeline_state(library, item->state, &entry.data.blob_length, NULL)))
    {
        rwlock_unlock_read(&library->mutex);
        return hresult_from_vk_result(vr);
    }

    if (!(new_blob = vkd3d_malloc(entry.data.blob_length)))
    {
        rwlock_unlock_read(&library->mutex);
        return E_OUTOFMEMORY;
    }

    if (FAILED(vr = vkd3d_serialize_pipeline_state(library, item->state, &entry.data.blob_length, new_blob)))
    {
        vkd3d_free(new_blob);
        rwlock_unlock_read(&library->mutex);
        return hresult_from_vk_result(vr);
    }

    entry.data.blob = new_blob;
    entry.data.is_new = 1;
    /* We cannot hand the same object out again, since this is not part of the ID3D12PipelineLibrary interface. */
    entry.data.state = NULL;

    /* Now is the time to promote to a writer lock. */
    rwlock_unlock_read(&library->mutex);

    if ((rc = rwlock_lock_write(&library->mutex)))
    {
        ERR("Failed to lock mutex, rc %d.\n", rc);
        vkd3d_free(new_blob);
        return hresult_from_errno(rc);
    }

    if (!d3d12_pipeline_library_insert_hash_map_blob_locked(library, &library->pso_map, &entry))
    {
        /* Found duplicate. */
        vkd3d_free(new_blob);
        rwlock_unlock_write(&library->mutex);
        return E_OUTOFMEMORY;
    }

    rwlock_unlock_write(&library->mutex);

    if (library->disk_cache_listener)
    {
        vkd3d_pipeline_library_disk_cache_notify_blob_insert(library->disk_cache_listener,
                entry.key.internal_key_hash,
                VKD3D_SERIALIZED_PIPELINE_STREAM_ENTRY_PIPELINE,
                entry.data.blob, entry.data.blob_length);
    }

    return S_OK;
}

/* amdgpu-wddm fork: ShaderCacheControl turned the disk cache off (disabled) or cleared it for this process. */
static bool vkd3d_pipeline_library_disk_cache_blocked(struct vkd3d_pipeline_library_disk_cache *cache)
{
    return vkd3d_atomic_uint32_load_explicit(&cache->control_disabled, vkd3d_memory_order_relaxed) ||
            vkd3d_atomic_uint32_load_explicit(&cache->control_cleared, vkd3d_memory_order_relaxed);
}

HRESULT vkd3d_pipeline_library_store_pipeline_to_disk_cache(
        struct vkd3d_pipeline_library_disk_cache *cache,
        struct d3d12_pipeline_state *state)
{
    struct vkd3d_pipeline_library_disk_cache_item item;
    HRESULT hr;

    if (vkd3d_pipeline_library_disk_cache_blocked(cache))
        return S_OK;

    /* amdgpu-wddm fork: without a disk thread, the creating thread serializes the pipeline while it still holds
     * the only reference, so no other thread can run its destructor. Serializing makes no Vulkan call: the disk
     * cache library saves no PSO blob, and shader identifiers were queried at creation. The blobs go to the write
     * archive under cache->lock (notify_blob_insert), and the archive is flushed after each new pipeline, so a
     * process that is killed keeps what it compiled. */
    if (cache->threadless)
    {
        item.state = state;
        if (FAILED(hr = vkd3d_pipeline_library_disk_cache_save_pipeline_state(cache, &item)))
        {
            /* INVALIDARG is expected for duplicates. */
            if (hr != E_INVALIDARG)
                ERR("Failed to serialize pipeline to disk cache, hr #%x.\n", (int)hr);
            return S_OK;
        }

        pthread_mutex_lock(&cache->lock);
        if (cache->stream_archive_write_file)
            fflush(cache->stream_archive_write_file);
        pthread_mutex_unlock(&cache->lock);
        return S_OK;
    }

    /* Push new work to disk cache thread. */
    d3d12_pipeline_state_inc_ref(state);
    pthread_mutex_lock(&cache->lock);
    vkd3d_array_reserve((void**)&cache->items, &cache->items_size,
            cache->items_count + 1, sizeof(*cache->items));
    cache->items[cache->items_count].state = state;
    cache->items_count++;
    condvar_reltime_signal(&cache->cond);
    pthread_mutex_unlock(&cache->lock);

    return S_OK;
}

HRESULT vkd3d_pipeline_library_find_cached_blob_from_disk_cache(struct vkd3d_pipeline_library_disk_cache *cache,
        const struct vkd3d_pipeline_cache_compatibility *compat,
        struct d3d12_cached_pipeline_state *cached_state)
{
    struct d3d12_pipeline_library *library = cache->library;
    const struct vkd3d_cached_pipeline_entry *e;
    struct vkd3d_cached_pipeline_key key;
    int rc;

    if (vkd3d_pipeline_library_disk_cache_blocked(cache))
        return E_INVALIDARG;

    if ((rc = rwlock_lock_read(&library->mutex)))
    {
        ERR("Failed to lock mutex, rc %d.\n", rc);
        return hresult_from_errno(rc);
    }

    key.name_length = 0;
    key.name = NULL;
    key.internal_key_hash = vkd3d_pipeline_cache_compatibility_condense(compat);

    if (!(e = (const struct vkd3d_cached_pipeline_entry*)hash_map_find(&library->pso_map, &key)))
    {
        rwlock_unlock_read(&library->mutex);
        return E_INVALIDARG;
    }

    cached_state->blob.CachedBlobSizeInBytes = e->data.blob_length;
    cached_state->blob.pCachedBlob = e->data.blob;
    cached_state->library = library;
    rwlock_unlock_read(&library->mutex);
    return S_OK;
}

static void *vkd3d_pipeline_library_disk_thread_main(void *userarg);

struct disk_cache_entry_key
{
    uint64_t hash;
    enum vkd3d_serialized_pipeline_stream_entry_type type;
};

struct disk_cache_entry
{
    struct hash_map_entry entry;
    struct disk_cache_entry_key key;
};

static uint32_t disk_cache_entry_key_cb(const void *key_)
{
    const struct disk_cache_entry_key *key = key_;
    return hash_combine(hash_uint64(key->hash), key->type);
}

static bool disk_cache_entry_compare_cb(const void *key, const struct hash_map_entry *entry)
{
    const struct disk_cache_entry_key *new_key = key;
    const struct disk_cache_entry_key *old_key = &((const struct disk_cache_entry *)entry)->key;
    return new_key->hash == old_key->hash && new_key->type == old_key->type;
}

static void vkd3d_pipeline_library_disk_cache_merge(struct vkd3d_pipeline_library_disk_cache *cache,
        const char *read_path, const char *write_path)
{
    const struct vkd3d_serialized_pipeline_library_stream *write_cache_header;
    const struct vkd3d_serialized_pipeline_stream_entry *write_entries;
    struct vkd3d_serialized_pipeline_stream_entry stream_entry;
    struct vkd3d_serialized_pipeline_library_stream header;
    struct vkd3d_memory_mapped_file mapped_write_cache;
    char merge_path[VKD3D_PATH_MAX];
    unsigned int existing_entries;
    struct disk_cache_entry entry;
    uint8_t *tmp_buffer = NULL;
    size_t tmp_buffer_size = 0;
    unsigned int new_entries;
    size_t write_cache_size;
    struct hash_map map;
    size_t aligned_size;
    FILE *merge_file;
    int64_t off;
    HRESULT hr;

    memset(&mapped_write_cache, 0, sizeof(mapped_write_cache));
    snprintf(merge_path, sizeof(merge_path), "%s.merge", read_path);
    hash_map_init(&map, disk_cache_entry_key_cb, disk_cache_entry_compare_cb, sizeof(struct disk_cache_entry));
    merge_file = NULL;

    /* If we only have a write-only cache, but no read-only one, this will succeed.
     * We're done. */
    if (vkd3d_file_rename_no_replace(write_path, read_path))
    {
        INFO("Promoting write cache to read cache. No need to merge any disk caches.\n");
        goto out;
    }

    /* We're going to fwrite the mapped data directly. */
    if (!vkd3d_file_map_read_only(write_path, &mapped_write_cache))
    {
        INFO("No write cache exists. No need to merge any disk caches.\n");
        goto out;
    }

    /* If the write cache is out of date, just nuke it and move on. Nothing to do. */
    if (FAILED(hr = d3d12_pipeline_library_validate_stream_format_header(cache->library,
            cache->library->device, mapped_write_cache.mapped, mapped_write_cache.mapped_size)))
    {
        INFO("Write cache is invalid (hr #%x), nuking it.\n", (int)hr);
        goto out;
    }

    /* If we fail here, there is either a stale merge file lying around (which we will clean up at the end),
     * or some other process is merging caches concurrently.
     * It is somewhat unpredictable what will happen with all the atomic renames and deletions in flight,
     * but we'll end up in a consistent state either way.
     * The expectation is that games are loaded with one instance. */
    if (vkd3d_file_rename_no_replace(read_path, merge_path))
    {
        INFO("Merging disk caches.\n");
        merge_file = vkd3d_file_open(merge_path, "rb+");

        /* Shouldn't happen, but can happen if another process races us and deletes the merge file
         * in the interim. */
        if (!merge_file)
        {
            INFO("Cannot re-open merge cache. Likely a race condition with multiple processes.\n");
            goto out;
        }

        existing_entries = 0;
        new_entries = 0;

        /* If we have a read-only cache, atomically move to the merge path.
         * If we win, the merge-only file is "owned" by this thread, and we consider it safe to append to it.
         * Here, we will open the file in append mode, seek to the last whole blob entry,
         * and then append the write-only portion. */

        if (fread(&header, sizeof(header), 1, merge_file) != 1 ||
                FAILED(hr = d3d12_pipeline_library_validate_stream_format_header(cache->library,
                        cache->library->device, &header, sizeof(header))))
        {
            INFO("Read-only cache is out of date, discarding it.\n");
            /* Just promote the write cache to read cache and call it a day. */
            fclose(merge_file);
            merge_file = NULL;
            vkd3d_file_delete(merge_path);
            if (vkd3d_file_rename_overwrite(write_path, read_path))
                INFO("Successfully promoted write cache to read cache.\n");
        }
        else
        {
            /* Find the end of the read cache which contains whole and sane entries.
             * At the same time, add entries to the hash map, so that we don't insert duplicates. */
            off = _ftelli64(merge_file);

            /* From a cold disk cache, this can be quite slow. Poll the teardown atomic. */
            while (fread(&stream_entry, sizeof(stream_entry), 1, merge_file) == 1)
            {
                /* Don't want to throw away the disk caches here. Try again next time. */
                if (vkd3d_atomic_uint32_load_explicit(&cache->library->stream_archive_cancellation_point,
                        vkd3d_memory_order_relaxed))
                {
                    INFO("Device teardown request received, stopping parse early.\n");
                    /* Move the file back, don't delete anything. */
                    fclose(merge_file);
                    merge_file = NULL;
                    vkd3d_file_rename_overwrite(merge_path, read_path);
                    goto out_cancellation;
                }

                aligned_size = align(stream_entry.size, VKD3D_PIPELINE_BLOB_ALIGN);

                /* Before accepting this as a valid entry, ensure checksums are correct.
                 * Ideally we'd have mmap going here, but appending while mmaping a file is ... dubious :) */
                if (!vkd3d_array_reserve((void**)&tmp_buffer, &tmp_buffer_size,
                        aligned_size, 1))
                    break;

                if (fread(tmp_buffer, 1, aligned_size, merge_file) != aligned_size)
                {
                    INFO("Read-only archive entry is sliced. Ignoring rest of archive.\n");
                    break;
                }

                if (!vkd3d_serialized_pipeline_stream_entry_validate(tmp_buffer, &stream_entry))
                {
                    INFO("Found corrupt entry in read-only archive. Ignoring rest of archive.\n");
                    break;
                }

                entry.key.hash = stream_entry.hash;
                entry.key.type = stream_entry.type;
                if (!hash_map_find(&map, &entry.key) && hash_map_insert(&map, &entry.key, &entry.entry))
                    existing_entries++;
                off = _ftelli64(merge_file);
            }

            if (_fseeki64(merge_file, off, SEEK_SET) == 0)
            {
                /* Merge entries. */
                write_cache_header = mapped_write_cache.mapped;
                write_cache_size = mapped_write_cache.mapped_size;
                write_entries = (const struct vkd3d_serialized_pipeline_stream_entry *)write_cache_header->entries;
                write_cache_size -= sizeof(*write_cache_header);

                while (write_cache_size >= sizeof(*write_entries))
                {
                    /* Don't want to throw away the disk caches here. Try again next time. */
                    if (vkd3d_atomic_uint32_load_explicit(&cache->library->stream_archive_cancellation_point,
                            vkd3d_memory_order_relaxed))
                    {
                        INFO("Device teardown request received, stopping parse early.\n");
                        /* Move the file back, don't delete anything. */
                        fclose(merge_file);
                        merge_file = NULL;
                        vkd3d_file_rename_overwrite(merge_path, read_path);
                        goto out_cancellation;
                    }

                    write_cache_size -= sizeof(*write_entries);
                    aligned_size = align(write_entries->size, VKD3D_PIPELINE_BLOB_ALIGN);

                    if (write_cache_size < aligned_size)
                    {
                        INFO("Write-only archive entry is sliced. Ignoring rest of archive.\n");
                        break;
                    }

                    if (!vkd3d_serialized_pipeline_stream_entry_validate(write_entries->data, write_entries))
                    {
                        INFO("Found corrupt entry in write-only archive. Ignoring rest of archive.\n");
                        break;
                    }

                    entry.key.hash = write_entries->hash;
                    entry.key.type = write_entries->type;
                    if (!hash_map_find(&map, &entry.key) && hash_map_insert(&map, &entry.key, &entry.entry))
                    {
                        if (fwrite(write_entries, sizeof(*write_entries), 1, merge_file) != 1 ||
                                fwrite(write_entries->data, 1, aligned_size, merge_file) != aligned_size)
                        {
                            ERR("Failed to append blob to read-cache.\n");
                            break;
                        }
                        new_entries++;
                    }

                    write_cache_size -= aligned_size;
                    write_entries = (const struct vkd3d_serialized_pipeline_stream_entry *)&write_entries->data[aligned_size];
                }
            }

            INFO("Done merging shader caches, existing entries: %u, new entries: %u.\n",
                    existing_entries, new_entries);

            fclose(merge_file);
            merge_file = NULL;
            if (vkd3d_file_rename_overwrite(merge_path, read_path))
                INFO("Successfully replaced shader cache with merged cache.\n");
            else
                INFO("Failed to replace shader cache.\n");
        }
    }

out:
    /* There shouldn't be any write cache left after merging. */
    vkd3d_file_unmap(&mapped_write_cache);
    vkd3d_file_delete(write_path);

    /* If we have a stale merge file lying around, we might have been killed at some point
     * when we tried to merge the read-only cache earlier.
     * We might lose cache data this way, but this shouldn't happen except in extreme circumstances.
     * We need to ensure that some thread will eventually be able exclusively create the merge file,
     * otherwise, we'll never be able to promote new blobs to the read-only cache.
     * In a normal situation, merge_path will never exist at this point. */
    vkd3d_file_delete(merge_path);

out_cancellation:
    vkd3d_file_unmap(&mapped_write_cache);
    if (merge_file)
        fclose(merge_file);
    hash_map_free(&map);
    vkd3d_free(tmp_buffer);
}

static void vkd3d_pipeline_library_disk_cache_initial_setup(struct vkd3d_pipeline_library_disk_cache *cache)
{
    uint64_t begin_ts;
    uint64_t end_ts;
    HRESULT hr;

    begin_ts = vkd3d_get_current_time_ns();

    /* Fairly complex operation. Ideally, Steam handles this.
     * After this operation, only read_path should remain, and write_path (and temporary merge path) is deleted. */
    vkd3d_pipeline_library_disk_cache_merge(cache, cache->read_path, cache->write_path);

    end_ts = vkd3d_get_current_time_ns();

    INFO("Merging pipeline libraries took %.3f ms.\n", 1e-6 * (double)(end_ts - begin_ts));

    begin_ts = vkd3d_get_current_time_ns();

    if (!vkd3d_file_map_read_only(cache->read_path, &cache->mapped_file))
    {
        INFO("Failed to map read-only cache: %s.\n", cache->read_path);
    }
    else
    {
        end_ts = vkd3d_get_current_time_ns();
        INFO("Mapping read-only cache took %.3f ms.\n", 1e-6 * (double)(end_ts - begin_ts));

        begin_ts = vkd3d_get_current_time_ns();
        hr = d3d12_pipeline_library_read_blob_stream_format(cache->library, cache->library->device,
                cache->mapped_file.mapped, cache->mapped_file.mapped_size);
        end_ts = vkd3d_get_current_time_ns();
        INFO("Parsing stream archive took %.3f ms.\n", 1e-6 * (double)(end_ts - begin_ts));

        if (hr == D3D12_ERROR_DRIVER_VERSION_MISMATCH)
            INFO("Cannot load existing on-disk cache due to driver version mismatch.\n");
        else if (hr == D3D12_ERROR_ADAPTER_NOT_FOUND)
            INFO("Cannot load existing on-disk cache due to driver version mismatch.\n");
        else if (FAILED(hr))
            INFO("Failed to load driver cache with hr #%x, falling back to empty cache.\n", (int)hr);
    }

    /* When we add new internal blobs from this point,
     * we'll be notified where we can write out a stream blob to disk.
     * This all happens within the disk$ thread. */
    cache->library->disk_cache_listener = cache;
}

/* Directory used when VKD3D_SHADER_CACHE_PATH is not set, given once by an embedding module before its first
 * device (amdgpu_wddm_vkd3d.dll: a per-user directory, since a system driver's working directory is the
 * application's and often read-only). Empty: vkd3d-proton's own default, the working directory. The embedder also
 * says whether the driver lacks a disk cache of its own. */
static char vkd3d_embedder_cache_path[VKD3D_PATH_MAX];
/* The driver keeps no pipeline binaries across processes (Mesa has no disk cache on Windows). The archive then keeps
 * SPIR-V instead of shader module identifiers, which name pipelines in the driver's cache that a later process
 * cannot find, and the device persists one VkPipelineCache of its own next to the archive (driver_path). */
static bool vkd3d_embedder_cache_for_driver;

void vkd3d_set_embedder_shader_cache_path(const char *path, bool driver_without_disk_cache)
{
    vkd3d_strlcpy(vkd3d_embedder_cache_path, sizeof(vkd3d_embedder_cache_path), path ? path : "");
    vkd3d_embedder_cache_for_driver = driver_without_disk_cache;
}

/* The driver cache file: this header, then vkGetPipelineCacheData's data. A new driver build (pipelineCacheUUID),
 * driver version or GPU discards it. A new engine build does not: the driver keys each pipeline by everything its
 * creation passes (SPIR-V, layout, state), so a pipeline the new build creates differently is a miss, never a wrong
 * hit, while the SPIR-V the new build produces unchanged still hits although its stream archive starts over.
 * vkd3d_build is written for the record only. */
#define VKD3D_DRIVER_CACHE_MAGIC MAKE_MAGIC('V','K','P','C')
#define VKD3D_DRIVER_CACHE_VERSION 1
#define VKD3D_DRIVER_CACHE_MAX_SIZE (512u << 20)
#define VKD3D_DRIVER_CACHE_SAVE_PIPELINES 64
#define VKD3D_DRIVER_CACHE_SAVE_INTERVAL_NS (2ull * 1000000000ull)
#define VKD3D_DRIVER_CACHE_IDLE_NS (2ull * 1000000000ull)
/* The pipeline log's pending lines are queued for writing once this much is pending, or on a submission once the
 * oldest of them is this old. */
#define VKD3D_DRIVER_CACHE_LOG_FLUSH_SIZE (64u << 10)
#define VKD3D_DRIVER_CACHE_LOG_FLUSH_NS (1000000000ull)

struct vkd3d_driver_cache_header
{
    uint32_t magic;
    uint32_t version;
    uint32_t vendor_id;
    uint32_t device_id;
    uint32_t driver_version;
    uint32_t driver_id;
    uint64_t vkd3d_build;
    uint8_t cache_uuid[VK_UUID_SIZE];
    uint64_t data_size;
    uint64_t checksum;
};

static uint64_t vkd3d_driver_cache_checksum(const uint8_t *data, size_t size)
{
    uint64_t h = hash_fnv1_init();
    uint64_t word;
    size_t i;

    for (i = 0; i + sizeof(word) <= size; i += sizeof(word))
    {
        memcpy(&word, data + i, sizeof(word));
        h = (h ^ word) * 0x100000001b3ull;
    }
    for (; i < size; i++)
        h = hash_fnv1_iterate_u8(h, data[i]);
    return h;
}

static void vkd3d_driver_cache_fill_header(struct vkd3d_driver_cache_header *header, struct d3d12_device *device,
        size_t data_size, uint64_t checksum)
{
    const VkPhysicalDeviceProperties *properties = &device->device_info.properties2.properties;

    memset(header, 0, sizeof(*header));
    header->magic = VKD3D_DRIVER_CACHE_MAGIC;
    header->version = VKD3D_DRIVER_CACHE_VERSION;
    header->vendor_id = properties->vendorID;
    header->device_id = properties->deviceID;
    header->driver_version = properties->driverVersion;
    header->driver_id = device->device_info.vulkan_1_2_properties.driverID;
    header->vkd3d_build = vkd3d_build;
    memcpy(header->cache_uuid, properties->pipelineCacheUUID, VK_UUID_SIZE);
    header->data_size = data_size;
    header->checksum = checksum;
}

/* Reads the header of an open driver cache file; true when its data is for the driver, driver version and GPU of
 * expected (a header of vkd3d_driver_cache_fill_header). The engine build, data size and checksum are the file's.
 * Needs no device, so that a job (vkd3d_driver_cache_run_save) can check a file after the device is gone. */
static bool vkd3d_driver_cache_read_header(FILE *file, const struct vkd3d_driver_cache_header *expected,
        struct vkd3d_driver_cache_header *header)
{
    struct vkd3d_driver_cache_header match;

    if (fread(header, sizeof(*header), 1, file) != 1)
        return false;
    match = *expected;
    match.vkd3d_build = header->vkd3d_build;
    match.data_size = header->data_size;
    match.checksum = header->checksum;
    return !memcmp(header, &match, sizeof(*header)) &&
            header->data_size >= sizeof(VkPipelineCacheHeaderVersionOne) &&
            header->data_size <= VKD3D_DRIVER_CACHE_MAX_SIZE;
}

/* The data size of the file at path when it is for the driver and GPU of expected, else 0. */
static size_t vkd3d_driver_cache_file_size(const char *path, const struct vkd3d_driver_cache_header *expected)
{
    struct vkd3d_driver_cache_header header;
    size_t size = 0;
    FILE *file;

    if ((file = vkd3d_file_open(path, "rb")))
    {
        if (vkd3d_driver_cache_read_header(file, expected, &header))
            size = header.data_size;
        fclose(file);
    }
    return size;
}

/* The saved data, or NULL when there is none this device may use. */
static void *vkd3d_driver_cache_read(const char *path, struct d3d12_device *device, size_t *size)
{
    struct vkd3d_driver_cache_header header, expected;
    VkPipelineCacheHeaderVersionOne vk_header;
    void *data = NULL;
    FILE *file;

    if (!(file = vkd3d_file_open(path, "rb")))
        return NULL;

    vkd3d_driver_cache_fill_header(&expected, device, 0, 0);
    if (!vkd3d_driver_cache_read_header(file, &expected, &header))
    {
        INFO("Driver cache %s is from another driver or GPU, ignoring it.\n", path);
        goto out;
    }
    if (!(data = vkd3d_malloc(header.data_size)) || fread(data, 1, header.data_size, file) != header.data_size ||
            vkd3d_driver_cache_checksum(data, header.data_size) != header.checksum)
    {
        INFO("Driver cache %s is truncated or corrupt, ignoring it.\n", path);
        goto fail;
    }
    memcpy(&vk_header, data, sizeof(vk_header));
    if (vk_header.headerVersion != VK_PIPELINE_CACHE_HEADER_VERSION_ONE ||
            vk_header.vendorID != expected.vendor_id || vk_header.deviceID != expected.device_id ||
            memcmp(vk_header.pipelineCacheUUID, expected.cache_uuid, VK_UUID_SIZE))
    {
        INFO("Driver cache %s has a foreign Vulkan header, ignoring it.\n", path);
        goto fail;
    }
    *size = header.data_size;
    goto out;

fail:
    vkd3d_free(data);
    data = NULL;
out:
    fclose(file);
    return data;
}

static unsigned long vkd3d_driver_cache_pid(void)
{
#ifdef _WIN32
    return GetCurrentProcessId();
#else
    return getpid();
#endif
}

/* The driver cache's file work, off the engine caller's thread. The caller does what needs the device
 * (vkGetPipelineCacheData, the expected header) and queues a job that owns copies of all it needs. A job makes no
 * Vulkan call and holds no reference to the device, which may be gone, and this module released by the embedder's
 * FreeLibrary, before the job runs. On Windows one work item of the process thread pool at a time runs the queued
 * jobs in order. It holds a reference to this module until it returns (FreeLibraryWhenCallbackReturns), so neither
 * a device's final Release nor FreeLibrary waits for the disk, and the module is never unmapped under a job. A
 * process that exits first loses the queued jobs, as it would lose a save it never reached: the file is only ever
 * replaced by a rename, never left half written. Without a work item (not Windows, or a failed submission) the jobs
 * run on the calling thread. The device starts no thread of its own for this (V7): the work item belongs to the
 * process's thread pool. */
struct vkd3d_driver_cache_job
{
    struct vkd3d_driver_cache_job *next;
    /* A save when data is set: header and data go to path unless the file there holds at least as much. A drop
     * deletes path. */
    char path[VKD3D_PATH_MAX];
    struct vkd3d_driver_cache_header header;
    void *data;
    bool drop;
    uint32_t sequence;
    uint64_t save_begin_ns;
    double caller_ms;
    /* Pipeline log lines to append to log_path, then a line on the save when log_save is set. */
    char log_path[VKD3D_PATH_MAX + 32];
    char *log_text;
    size_t log_size;
    bool log_save;
    uint64_t log_begin_ns;
};

/* Zero is SRWLOCK_INIT. pending_saves counts saves queued and not yet run, of every device in the process. */
static struct
{
#ifdef _WIN32
    SRWLOCK lock;
    struct vkd3d_driver_cache_job *head, *tail;
    bool draining;
#endif
    uint32_t pending_saves;
    uint32_t sequence;
} vkd3d_driver_cache_jobs;

static void vkd3d_driver_cache_free_job(struct vkd3d_driver_cache_job *job)
{
    vkd3d_free(job->data);
    vkd3d_free(job->log_text);
    vkd3d_free(job);
}

/* Writes the data to a temporary file and renames it over the path, unless the file there already holds at least
 * as much (another process, or an earlier job of this one, may have saved more meanwhile). So a device that created
 * nothing new, such as a short-lived probe device, never replaces a warm file. */
static void vkd3d_driver_cache_run_save(struct vkd3d_driver_cache_job *job, char *outcome, size_t outcome_size)
{
    size_t size = job->header.data_size;
    char tmp_path[VKD3D_PATH_MAX + 48];
    bool ok = false;
    size_t on_disk;
    FILE *file;

    if (job->drop)
    {
        vkd3d_file_delete(job->path);
        snprintf(outcome, outcome_size, "dropped at %zu bytes", size);
        return;
    }
    if ((on_disk = vkd3d_driver_cache_file_size(job->path, &job->header)) >= size)
    {
        snprintf(outcome, outcome_size, "kept %zu bytes on disk over %zu", on_disk, size);
        return;
    }
    job->header.checksum = vkd3d_driver_cache_checksum(job->data, size);
    snprintf(tmp_path, sizeof(tmp_path), "%s.%lu.%u.tmp", job->path, vkd3d_driver_cache_pid(), job->sequence);
    if ((file = vkd3d_file_open(tmp_path, "wb")))
    {
        ok = fwrite(&job->header, sizeof(job->header), 1, file) == 1 && fwrite(job->data, 1, size, file) == size;
        ok = !fclose(file) && ok;
        ok = ok && vkd3d_file_rename_overwrite(tmp_path, job->path);
        if (!ok)
            vkd3d_file_delete(tmp_path);
    }
    snprintf(outcome, outcome_size, "%s %zu bytes", ok ? "saved" : "save failed", size);
}

static void vkd3d_driver_cache_run_job(struct vkd3d_driver_cache_job *job)
{
    uint64_t begin_ns = 0, end_ns = 0;
    char outcome[96] = "";
    FILE *log;

    if (job->data || job->drop)
    {
        begin_ns = vkd3d_get_current_time_ns();
        vkd3d_driver_cache_run_save(job, outcome, sizeof(outcome));
        end_ns = vkd3d_get_current_time_ns();
        INFO("Driver cache %s: %s, %.3f ms on the calling thread, %.3f ms in a job.\n", job->path, outcome,
                job->caller_ms, 1e-6 * (double)(end_ns - begin_ns));
        vkd3d_atomic_uint32_decrement(&vkd3d_driver_cache_jobs.pending_saves, vkd3d_memory_order_release);
    }
    if ((!job->log_size && !job->log_save) || !(log = vkd3d_file_open(job->log_path, "a")))
        return;
    if (job->log_size)
        fwrite(job->log_text, 1, job->log_size, log);
    /* Starts like the line of the synchronous save ("# ms saved N bytes in T ms"), T now the calling thread's. */
    if (job->log_save)
        fprintf(log, "# %.3f %s in %.3f ms, written in %.3f ms by a job\n",
                1e-6 * (double)(job->save_begin_ns - job->log_begin_ns), outcome, job->caller_ms,
                1e-6 * (double)(end_ns - begin_ns));
    fclose(log);
}

#ifdef _WIN32
/* Runs the queued jobs in order until there are none. */
static void vkd3d_driver_cache_drain(void)
{
    struct vkd3d_driver_cache_job *job;

    for (;;)
    {
        AcquireSRWLockExclusive(&vkd3d_driver_cache_jobs.lock);
        if (!(job = vkd3d_driver_cache_jobs.head))
            vkd3d_driver_cache_jobs.draining = false;
        else if (!(vkd3d_driver_cache_jobs.head = job->next))
            vkd3d_driver_cache_jobs.tail = NULL;
        ReleaseSRWLockExclusive(&vkd3d_driver_cache_jobs.lock);
        if (!job)
            return;
        vkd3d_driver_cache_run_job(job);
        vkd3d_driver_cache_free_job(job);
    }
}

static void CALLBACK vkd3d_driver_cache_work(PTP_CALLBACK_INSTANCE instance, void *module)
{
    /* The reference taken at submission goes once this returns, not before. */
    FreeLibraryWhenCallbackReturns(instance, module);
    vkd3d_driver_cache_drain();
}
#endif

/* Takes ownership of job. Never waits for the disk, unless no work item can be had. */
static void vkd3d_driver_cache_queue_job(struct vkd3d_driver_cache_job *job)
{
#ifdef _WIN32
    HMODULE module;
    bool start;
#endif

    if (job->data || job->drop)
        vkd3d_atomic_uint32_increment(&vkd3d_driver_cache_jobs.pending_saves, vkd3d_memory_order_relaxed);
#ifdef _WIN32
    job->next = NULL;
    AcquireSRWLockExclusive(&vkd3d_driver_cache_jobs.lock);
    if (vkd3d_driver_cache_jobs.tail)
        vkd3d_driver_cache_jobs.tail->next = job;
    else
        vkd3d_driver_cache_jobs.head = job;
    vkd3d_driver_cache_jobs.tail = job;
    start = !vkd3d_driver_cache_jobs.draining;
    vkd3d_driver_cache_jobs.draining = true;
    ReleaseSRWLockExclusive(&vkd3d_driver_cache_jobs.lock);
    if (!start)
        return;
    /* A reference to the module that holds this code, named by an address in it. */
    if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, (LPCWSTR)&vkd3d_driver_cache_jobs, &module))
    {
        if (TrySubmitThreadpoolCallback(vkd3d_driver_cache_work, module, NULL))
            return;
        FreeLibrary(module);
    }
    WARN("No thread pool work item, writing the driver cache on this thread.\n");
    vkd3d_driver_cache_drain();
#else
    vkd3d_driver_cache_run_job(job);
    vkd3d_driver_cache_free_job(job);
#endif
}

/* Moves the pending pipeline log lines into job. */
static void vkd3d_driver_cache_take_log(struct vkd3d_pipeline_library_disk_cache *cache,
        struct vkd3d_driver_cache_job *job)
{
    vkd3d_strlcpy(job->log_path, sizeof(job->log_path), cache->driver_log_path);
    job->log_begin_ns = cache->driver_log_begin_ns;
    pthread_mutex_lock(&cache->driver_log_lock);
    job->log_text = cache->driver_log_text;
    job->log_size = cache->driver_log_size;
    cache->driver_log_text = NULL;
    cache->driver_log_size = 0;
    cache->driver_log_capacity = 0;
    pthread_mutex_unlock(&cache->driver_log_lock);
}

/* Queues the pending pipeline log lines on their own. */
static void vkd3d_driver_cache_flush_log(struct vkd3d_pipeline_library_disk_cache *cache)
{
    struct vkd3d_driver_cache_job *job;

    if (!(job = vkd3d_calloc(1, sizeof(*job))))
        return;
    vkd3d_driver_cache_take_log(cache, job);
    if (job->log_size)
        vkd3d_driver_cache_queue_job(job);
    else
        vkd3d_driver_cache_free_job(job);
}

/* Adds a line to the pipeline log; queues the pending lines once VKD3D_DRIVER_CACHE_LOG_FLUSH_SIZE are pending. */
static void vkd3d_driver_cache_log(struct vkd3d_pipeline_library_disk_cache *cache, const char *line)
{
    size_t length = strlen(line);
    bool flush;

    pthread_mutex_lock(&cache->driver_log_lock);
    if (vkd3d_array_reserve((void **)&cache->driver_log_text, &cache->driver_log_capacity,
            cache->driver_log_size + length, 1))
    {
        if (!cache->driver_log_size)
            cache->driver_log_pending_ns = vkd3d_get_current_time_ns();
        memcpy(cache->driver_log_text + cache->driver_log_size, line, length);
        cache->driver_log_size += length;
    }
    flush = cache->driver_log_size >= VKD3D_DRIVER_CACHE_LOG_FLUSH_SIZE;
    pthread_mutex_unlock(&cache->driver_log_lock);
    if (flush)
        vkd3d_driver_cache_flush_log(cache);
}

/* Takes the whole VkPipelineCache on the calling thread, when it grew since it was loaded or last queued for
 * saving (the cache only grows), and queues its write (vkd3d_driver_cache_run_save). A write that then fails is
 * tried again only once the cache grows further. Returns whether a job was queued. */
static bool vkd3d_driver_cache_save(struct vkd3d_pipeline_library_disk_cache *cache, struct d3d12_device *device)
{
    const struct vkd3d_vk_device_procs *vk_procs = &device->vk_procs;
    struct vkd3d_driver_cache_job *job;
    size_t size = 0, capacity;
    uint64_t begin_ns;
    VkResult vr;

    if (vkd3d_pipeline_library_disk_cache_blocked(cache))
        return false;
    begin_ns = vkd3d_get_current_time_ns();
    if ((vr = VK_CALL(vkGetPipelineCacheData(device->vk_device, cache->vk_pipeline_cache, &size, NULL))) ||
            size <= max(cache->driver_saved_size, sizeof(VkPipelineCacheHeaderVersionOne)))
        return false;
    if (!(job = vkd3d_calloc(1, sizeof(*job))))
        return false;
    if (size > VKD3D_DRIVER_CACHE_MAX_SIZE)
    {
        /* Start over next time rather than keep a cache that can no longer be saved. */
        WARN("Driver cache of %zu bytes exceeds the bound, dropping %s.\n", size, cache->driver_path);
        job->drop = true;
    }
    else
    {
        /* Other threads may add pipelines between the two calls. */
        capacity = size + size / 8 + (1u << 20);
        if (!(job->data = vkd3d_malloc(capacity)))
            goto fail;
        size = capacity;
        if ((vr = VK_CALL(vkGetPipelineCacheData(device->vk_device, cache->vk_pipeline_cache, &size, job->data))))
        {
            WARN("vkGetPipelineCacheData failed, vr %d.\n", vr);
            goto fail;
        }
    }
    cache->driver_saved_size = size;
    /* The checksum is the job's. */
    vkd3d_driver_cache_fill_header(&job->header, device, size, 0);
    vkd3d_strlcpy(job->path, sizeof(job->path), cache->driver_path);
    job->sequence = vkd3d_atomic_uint32_increment(&vkd3d_driver_cache_jobs.sequence, vkd3d_memory_order_relaxed);
    job->save_begin_ns = begin_ns;
    job->caller_ms = 1e-6 * (double)(vkd3d_get_current_time_ns() - begin_ns);
    if (cache->driver_log)
    {
        vkd3d_driver_cache_take_log(cache, job);
        job->log_save = true;
    }
    vkd3d_driver_cache_queue_job(job);
    return true;

fail:
    vkd3d_driver_cache_free_job(job);
    return false;
}

#ifdef _WIN32
static void CALLBACK vkd3d_driver_cache_save_work(PTP_CALLBACK_INSTANCE instance, void *context, PTP_WORK work);
#endif

static void vkd3d_driver_cache_init(struct vkd3d_pipeline_library_disk_cache *cache, struct d3d12_device *device)
{
    const struct vkd3d_vk_device_procs *vk_procs = &device->vk_procs;
    VkPipelineCacheCreateInfo info;
#ifdef AMDGPU_WDDM_LAB_FLAVOUR
    char line[160];
#endif
    size_t size = 0;
    uint64_t begin_ns;
    void *data;
    VkResult vr;

    if (!vkd3d_embedder_cache_for_driver || !VKD3D_CONFIG_FLAG_IS_SET(GLOBAL_PIPELINE_CACHE))
        return;

    begin_ns = vkd3d_get_current_time_ns();
    snprintf(cache->driver_path, sizeof(cache->driver_path), "%s.driver", cache->read_path);
    data = vkd3d_driver_cache_read(cache->driver_path, device, &size);

    memset(&info, 0, sizeof(info));
    info.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
    info.initialDataSize = data ? size : 0;
    info.pInitialData = data;
    if ((vr = VK_CALL(vkCreatePipelineCache(device->vk_device, &info, NULL, &cache->vk_pipeline_cache))) && data)
    {
        WARN("Driver cache %s refused, vr %d; starting empty.\n", cache->driver_path, vr);
        info.initialDataSize = 0;
        info.pInitialData = NULL;
        vr = VK_CALL(vkCreatePipelineCache(device->vk_device, &info, NULL, &cache->vk_pipeline_cache));
        size = 0;
    }
    vkd3d_free(data);
    if (vr)
    {
        cache->vk_pipeline_cache = VK_NULL_HANDLE;
        return;
    }

    cache->driver_saved_size = size;
    cache->driver_last_save_ns = vkd3d_get_current_time_ns();
#ifdef _WIN32
    /* Without it, saves take their snapshot on the thread that finds them due. */
    if (!(cache->driver_save_work = CreateThreadpoolWork(vkd3d_driver_cache_save_work, cache, NULL)))
        WARN("No thread pool work for driver cache saves, error %lu.\n", GetLastError());
#endif
    INFO("Driver cache %s: %zu bytes loaded in %.3f ms.\n", cache->driver_path, size,
            1e-6 * (double)(cache->driver_last_save_ns - begin_ns));

    /* The pipeline log is opt-in. Without it no creation feedback is chained and each creation costs one clock
     * read. With it the file is opened by the jobs only. BD-167: the log writes a file next to the cache, so only a
     * lab build (AMDGPU_WDDM_LAB_FLAVOUR) reads AMDGPU_WDDM_VKD3D_PSO_LOG; the release flavour keeps driver_log
     * false, as with the variable unset. */
#ifdef AMDGPU_WDDM_LAB_FLAVOUR
    if (!vkd3d_env_var_as_uint("AMDGPU_WDDM_VKD3D_PSO_LOG", 0) || pthread_mutex_init(&cache->driver_log_lock, NULL))
        return;
    snprintf(cache->driver_log_path, sizeof(cache->driver_log_path), "%s.pso-log.txt", cache->read_path);
    cache->driver_log_begin_ns = begin_ns;
    cache->driver_log = true;
    snprintf(line, sizeof(line), "# pid %lu, driver cache %zu bytes loaded; ms tid path outcome vr driver_us "
            "wall_us pso stages key\n", vkd3d_driver_cache_pid(), size);
    vkd3d_driver_cache_log(cache, line);
#endif
}

/* Decides on the calling thread whether a save is due; the snapshot is taken by the device's work item
 * (vkd3d_driver_cache_save_work, or on the calling thread when there is none) and the file written by a job. During a burst (idle_ns 0) only when at
 * least VKD3D_DRIVER_CACHE_SAVE_INTERVAL_NS passed since the last save, so a long burst is not slowed by a snapshot
 * every few pipelines. After a burst as soon as no pipeline was created for idle_ns, however recent the last save:
 * a game killed by its harness loses only what it created in its last idle_ns. (A game in a lab trial created 18
 * pipelines in the 2.4 s after a save and was killed some 20 s later, before the interval allowed the next save;
 * the next run compiled them again.) One saver at a time; the others go on. While a save of any device of the
 * process is still queued, the next one waits for a later call, so a slow disk never piles up copies of the
 * cache in memory. */
/* One save by the holder of driver_saving, which it releases. */
static void vkd3d_driver_cache_save_now(struct vkd3d_pipeline_library_disk_cache *cache)
{
    /* Only a save that queued data restarts the interval: a check that found only cache hits must not hold
     * back the save of the burst that follows it. */
    if (vkd3d_driver_cache_save(cache, cache->library->device))
        cache->driver_last_save_ns = vkd3d_get_current_time_ns();
    vkd3d_atomic_uint32_store_explicit(&cache->driver_saving, 0, vkd3d_memory_order_release);
}

#ifdef _WIN32
static void CALLBACK vkd3d_driver_cache_save_work(PTP_CALLBACK_INSTANCE instance, void *context, PTP_WORK work)
{
    /* The device's final Release waits for this callback (vkd3d_driver_cache_cleanup) before it destroys the
     * VkPipelineCache, so the device and this module outlive it. */
    vkd3d_driver_cache_save_now(context);
}
#endif

static void vkd3d_driver_cache_try_save(struct vkd3d_pipeline_library_disk_cache *cache, uint64_t idle_ns)
{
    uint64_t now_ns;
    bool due;

    if (vkd3d_atomic_uint32_load_explicit(&vkd3d_driver_cache_jobs.pending_saves, vkd3d_memory_order_acquire) ||
            vkd3d_atomic_uint32_compare_exchange(&cache->driver_saving, 0, 1,
            vkd3d_memory_order_acquire, vkd3d_memory_order_relaxed) != 0)
        return;
    now_ns = vkd3d_get_current_time_ns();
    if (idle_ns)
        due = now_ns - vkd3d_atomic_uint64_load_explicit(&cache->driver_last_pipeline_ns,
                vkd3d_memory_order_relaxed) >= idle_ns;
    else
        due = now_ns - cache->driver_last_save_ns >= VKD3D_DRIVER_CACHE_SAVE_INTERVAL_NS;
    if (!due)
    {
        vkd3d_atomic_uint32_store_explicit(&cache->driver_saving, 0, vkd3d_memory_order_release);
        return;
    }
    vkd3d_atomic_uint32_store_explicit(&cache->driver_new_pipelines, 0, vkd3d_memory_order_relaxed);
#ifdef _WIN32
    /* The snapshot (vkGetPipelineCacheData, which copies the whole cache under the driver's cache lock) runs in the
     * device's work item, not on this creating or submitting thread. driver_saving stays set until it is done. */
    if (cache->driver_save_work)
    {
        SubmitThreadpoolWork(cache->driver_save_work);
        return;
    }
#endif
    vkd3d_driver_cache_save_now(cache);
}

void vkd3d_pipeline_library_driver_cache_notify(struct vkd3d_pipeline_library_disk_cache *cache)
{
    /* Every pipeline counts: one the archive knew may still be missing from the driver cache. The save itself
     * checks for new data. */
    if (!cache->vk_pipeline_cache)
        return;
    vkd3d_atomic_uint64_store_explicit(&cache->driver_last_pipeline_ns, vkd3d_get_current_time_ns(),
            vkd3d_memory_order_relaxed);
    if (vkd3d_atomic_uint32_increment(&cache->driver_new_pipelines, vkd3d_memory_order_relaxed) <
            VKD3D_DRIVER_CACHE_SAVE_PIPELINES)
        return;
    /* During a long burst of creation: the snapshot is taken on this, the creating, thread. */
    vkd3d_driver_cache_try_save(cache, 0);
}

/* Whether the oldest pending pipeline log line is VKD3D_DRIVER_CACHE_LOG_FLUSH_NS old. */
static bool vkd3d_driver_cache_log_due(struct vkd3d_pipeline_library_disk_cache *cache)
{
    bool due;

    pthread_mutex_lock(&cache->driver_log_lock);
    due = cache->driver_log_size &&
            vkd3d_get_current_time_ns() - cache->driver_log_pending_ns >= VKD3D_DRIVER_CACHE_LOG_FLUSH_NS;
    pthread_mutex_unlock(&cache->driver_log_lock);
    return due;
}

void vkd3d_pipeline_library_driver_cache_idle(struct vkd3d_pipeline_library_disk_cache *cache)
{
    if (!cache->vk_pipeline_cache)
        return;
    /* After a burst: a game that is killed rather than closed never reaches the final Release, and a burst of
     * fewer than VKD3D_DRIVER_CACHE_SAVE_PIPELINES, or the tail of a longer one, would otherwise never be saved.
     * A save that finds no growth (only cache hits since the last one) costs a size query. */
    if (vkd3d_atomic_uint32_load_explicit(&cache->driver_new_pipelines, vkd3d_memory_order_relaxed))
        vkd3d_driver_cache_try_save(cache, VKD3D_DRIVER_CACHE_IDLE_NS);
    if (cache->driver_log && vkd3d_driver_cache_log_due(cache))
        vkd3d_driver_cache_flush_log(cache);
}

static const void *vkd3d_driver_cache_find_struct(const void *chain, VkStructureType type)
{
    const VkBaseInStructure *s;

    for (s = chain; s; s = s->pNext)
        if (s->sType == type)
            return s;
    return NULL;
}

void vkd3d_driver_cache_probe_begin(struct vkd3d_pipeline_library_disk_cache *cache,
        struct vkd3d_driver_cache_probe *probe, void *create_info)
{
    const VkPipelineCreationFeedbackCreateInfo *chained;

    probe->result = NULL;
    probe->begin_ns = vkd3d_get_current_time_ns();
    if (!cache->driver_log)
        return;
    if ((chained = vkd3d_driver_cache_find_struct(((VkBaseInStructure *)create_info)->pNext,
            VK_STRUCTURE_TYPE_PIPELINE_CREATION_FEEDBACK_CREATE_INFO)))
    {
        probe->result = chained->pPipelineCreationFeedback;
        return;
    }
    memset(&probe->info, 0, sizeof(probe->info));
    memset(&probe->feedback, 0, sizeof(probe->feedback));
    probe->info.sType = VK_STRUCTURE_TYPE_PIPELINE_CREATION_FEEDBACK_CREATE_INFO;
    probe->info.pPipelineCreationFeedback = &probe->feedback;
    vk_prepend_struct(create_info, &probe->info);
    probe->result = &probe->feedback;
}

/* What names a stage across processes: the SPIR-V (by the driver's module identifier), entry point, specialization
 * and required subgroup size. Pipeline layouts and fixed-function state are not in it. */
static uint64_t vkd3d_driver_cache_hash_stages(struct d3d12_device *device,
        uint32_t stage_count, const VkPipelineShaderStageCreateInfo *stages)
{
    const struct vkd3d_vk_device_procs *vk_procs = &device->vk_procs;
    const VkPipelineShaderStageRequiredSubgroupSizeCreateInfo *subgroup;
    const VkPipelineShaderStageModuleIdentifierCreateInfoEXT *ident;
    VkShaderModuleIdentifierEXT module_ident;
    const VkShaderModuleCreateInfo *module;
    uint64_t h = hash_fnv1_init();
    uint32_t i, j;

    for (i = 0; i < stage_count; i++)
    {
        h = hash_fnv1_iterate_u32(h, stages[i].stage);
        h = hash_fnv1_iterate_string(h, stages[i].pName);
        if (stages[i].module && device->device_info.shader_module_identifier_features.shaderModuleIdentifier)
        {
            memset(&module_ident, 0, sizeof(module_ident));
            module_ident.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_IDENTIFIER_EXT;
            VK_CALL(vkGetShaderModuleIdentifierEXT(device->vk_device, stages[i].module, &module_ident));
            for (j = 0; j < module_ident.identifierSize; j++)
                h = hash_fnv1_iterate_u8(h, module_ident.identifier[j]);
        }
        else if ((ident = vkd3d_driver_cache_find_struct(stages[i].pNext,
                VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_MODULE_IDENTIFIER_CREATE_INFO_EXT)))
        {
            for (j = 0; j < ident->identifierSize; j++)
                h = hash_fnv1_iterate_u8(h, ident->pIdentifier[j]);
        }
        else if ((module = vkd3d_driver_cache_find_struct(stages[i].pNext,
                VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO)))
        {
            for (j = 0; j < module->codeSize / sizeof(uint32_t); j++)
                h = hash_fnv1_iterate_u32(h, module->pCode[j]);
        }
        if (stages[i].pSpecializationInfo)
        {
            for (j = 0; j < stages[i].pSpecializationInfo->mapEntryCount; j++)
            {
                h = hash_fnv1_iterate_u32(h, stages[i].pSpecializationInfo->pMapEntries[j].constantID);
                h = hash_fnv1_iterate_u32(h, stages[i].pSpecializationInfo->pMapEntries[j].offset);
            }
            for (j = 0; j < stages[i].pSpecializationInfo->dataSize; j++)
                h = hash_fnv1_iterate_u8(h, ((const uint8_t *)stages[i].pSpecializationInfo->pData)[j]);
        }
        if ((subgroup = vkd3d_driver_cache_find_struct(stages[i].pNext,
                VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO)))
            h = hash_fnv1_iterate_u32(h, subgroup->requiredSubgroupSize);
        h = hash_fnv1_iterate_u32(h, stages[i].flags);
    }
    return h;
}

/* One line per creation: ms since device creation, thread, path, outcome (hit or miss in the driver cache, nocache
 * when created without one, nofb when the driver gave no feedback), VkResult, driver and wall microseconds, PSO
 * compatibility hash, stage hash and the variant key (topology/dsv format/samples/view mask/dynamic topology). */
void vkd3d_driver_cache_probe_end(struct vkd3d_pipeline_library_disk_cache *cache,
        const struct vkd3d_driver_cache_probe *probe, const char *path, VkPipelineCache vk_cache, VkResult vr,
        uint64_t pso_hash, const struct vkd3d_pipeline_key *key,
        uint32_t stage_count, const VkPipelineShaderStageCreateInfo *stages)
{
    uint64_t end_ns = vkd3d_get_current_time_ns();
    const char *outcome;
    char key_text[64];
    char line[384];

    if (!cache->driver_log || !probe->result)
        return;
    if (!vk_cache)
        outcome = "nocache";
    else if (!(probe->result->flags & VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT))
        outcome = "nofb";
    else if (probe->result->flags & VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT)
        outcome = "hit";
    else
        outcome = "miss";
    if (key)
        snprintf(key_text, sizeof(key_text), "%u/%u/%u/%#x/%u", key->topology, key->dsv_format,
                key->rasterization_samples, key->view_mask, key->dynamic_topology);
    else
        vkd3d_strlcpy(key_text, sizeof(key_text), "-");
    snprintf(line, sizeof(line), "%.3f %u %s %s %d %"PRIu64" %"PRIu64" %016"PRIx64" %016"PRIx64" %s\n",
            1e-6 * (double)(probe->begin_ns - cache->driver_log_begin_ns), vkd3d_get_current_thread_id(),
            path, outcome, vr, probe->result->duration / 1000, (end_ns - probe->begin_ns) / 1000, pso_hash,
            vkd3d_driver_cache_hash_stages(cache->library->device, stage_count, stages), key_text);
    /* The lines reach the file in order through the driver cache's jobs: once VKD3D_DRIVER_CACHE_LOG_FLUSH_SIZE are
     * pending, on a submission once the oldest is VKD3D_DRIVER_CACHE_LOG_FLUSH_NS old, with a save, and at the final
     * Release. A killed game loses the lines since then. */
    vkd3d_driver_cache_log(cache, line);
}

/* amdgpu-wddm fork: the bound on concurrent pipeline compiles. See struct
 * vkd3d_pipeline_compile_limiter in vkd3d_private.h for why it exists, and vkd3d_compile_admission.h for the
 * admission rules. */

#define VKD3D_COMPILE_LIMITER_DEFAULT_SLOTS 2
/* One line per this many waits, so a burst leaves a trace without a line per pipeline. */
#define VKD3D_COMPILE_LIMITER_LOG_WAITS 256
/* The periodic time-split line: at most one per this period, and only when a counter moved since the last one. A
 * game that is killed (every lab trial and most player sessions) never reaches the line of the device's end. */
#define VKD3D_COMPILE_LIMITER_PERIOD_NS (30ull * 1000000000ull)

/* The thermal band, in millidegrees C of the KMD's die reading (aligned with the KMD's 84 C raw / 86 C
 * extrapolated soft zone and 82 C soft release; the lab runner stops a game at 87 C): enter 1 slot at
 * ONE_SLOT_MC (84 C), return to all slots below EXIT_MC (82 C) for 2 C hysteresis without 250 ms flapping. */
#define VKD3D_COMPILE_THERMAL_ONE_SLOT_MC 84000
#define VKD3D_COMPILE_THERMAL_EXIT_MC     82000
/* A reading is reused for this long; waiters the band delays look again this often. */
#define VKD3D_COMPILE_THERMAL_READ_MS 250

/* The compile scope this thread is in, if any (vkd3d_compile_scope_begin). */
static VKD3D_THREAD_LOCAL struct vkd3d_compile_scope *vkd3d_compile_scope_thread;

void vkd3d_pipeline_compile_limiter_init(struct vkd3d_pipeline_compile_limiter *limiter,
        struct d3d12_device *device)
{
    uint32_t slots;

    memset(limiter, 0, sizeof(*limiter));
#ifdef AMDGPU_WDDM_LAB_FLAVOUR
    slots = vkd3d_env_var_as_uint("AMDGPU_WDDM_VKD3D_COMPILE_THREADS", VKD3D_COMPILE_LIMITER_DEFAULT_SLOTS);
    if (!slots)
    {
        INFO("Pipeline compile limiter off (AMDGPU_WDDM_VKD3D_COMPILE_THREADS=0).\n");
        return;
    }
#else
    /* BD-167: the release flavour has no limiter switches; it keeps the default slots and the thermal band. */
    slots = VKD3D_COMPILE_LIMITER_DEFAULT_SLOTS;
#endif
    if (pthread_mutex_init(&limiter->lock, NULL))
    {
        ERR("Failed to initialise the compile limiter lock; compiles stay unbounded.\n");
        return;
    }
    if (pthread_cond_init(&limiter->cond, NULL))
    {
        ERR("Failed to initialise the compile limiter condition; compiles stay unbounded.\n");
        pthread_mutex_destroy(&limiter->lock);
        return;
    }
    vkd3d_compile_admission_init(&limiter->admission, slots);
    limiter->log = device->disk_cache.driver_log;
#ifdef AMDGPU_WDDM_LAB_FLAVOUR
    limiter->thermal = !!vkd3d_env_var_as_uint("AMDGPU_WDDM_VKD3D_COMPILE_THERMAL", 1);
#else
    limiter->thermal = true;
#endif
    limiter->adapter_luid = device->adapter_luid;
    limiter->thermal_max_mc = INT32_MIN;
    limiter->period_begin_ns = vkd3d_get_current_time_ns();
    limiter->active = true;
#ifdef AMDGPU_WDDM_LAB_FLAVOUR
    INFO("Pipeline compile limiter: %u concurrent compiles, cache hits without a slot, thermal band %s, "
            "urgent creations at once.\n", slots,
            limiter->thermal ? "on" : "off (AMDGPU_WDDM_VKD3D_COMPILE_THERMAL=0)");
#else
    INFO("Pipeline compile limiter: %u concurrent compiles, cache hits without a slot, thermal band on, "
            "urgent creations at once.\n", slots);
#endif
}

/* Under the lock. The time split and the urgent creations, for the periodic line and the line of the device's end. */
static void vkd3d_compile_limiter_format_time(const struct vkd3d_pipeline_compile_limiter *limiter, char *text,
        size_t size)
{
    snprintf(text, size, "identifier probes %"PRIu64" hits, %"PRIu64" misses in %"PRIu64" ms; driver calls %"PRIu64
            " answered from a cache in %"PRIu64" ms, %"PRIu64" compiles in %"PRIu64" ms; %"PRIu64" conversions to "
            "SPIR-V in %"PRIu64" ms; %"PRIu64" waits for a slot in %"PRIu64" ms; %"PRIu64" admitted (%"PRIu64
            " draw-time, %"PRIu64" urgent, %"PRIu64" urgent past the bound), %"PRIu64" urgent marks",
            limiter->identifier_hits, limiter->identifier_misses, limiter->identifier_ns / 1000000,
            limiter->cache_hits, limiter->cache_hit_ns / 1000000, limiter->compiles, limiter->compile_ns / 1000000,
            limiter->conversions, limiter->conversion_ns / 1000000, limiter->waits, limiter->wait_ns / 1000000,
            limiter->admitted, limiter->exempt_admitted, limiter->urgent_admitted, limiter->urgent_over_bound,
            limiter->urgent_marks);
}

/* Under the lock, after a counted event. Formats the periodic line into text when one is due, and returns whether it
 * did; the caller writes it after it drops the lock. A quiet period writes no line. */
static bool vkd3d_compile_limiter_tick_locked(struct vkd3d_pipeline_compile_limiter *limiter, char *text,
        size_t size)
{
    uint64_t now_ns = vkd3d_get_current_time_ns();

    if (now_ns - limiter->period_begin_ns < VKD3D_COMPILE_LIMITER_PERIOD_NS)
        return false;
    limiter->period_begin_ns = now_ns;
    vkd3d_compile_limiter_format_time(limiter, text, size);
    return true;
}

/* Adds one driver call to a time counter and writes the periodic line when it is due. */
static void vkd3d_compile_limiter_count(struct vkd3d_pipeline_compile_limiter *limiter, uint64_t *count,
        uint64_t *total_ns, uint64_t ns)
{
    char text[512];
    bool due;

    pthread_mutex_lock(&limiter->lock);
    ++*count;
    *total_ns += ns;
    due = vkd3d_compile_limiter_tick_locked(limiter, text, sizeof(text));
    pthread_mutex_unlock(&limiter->lock);
    if (due)
        INFO("Pipeline compile limiter time (periodic): %s.\n", text);
}

void vkd3d_pipeline_compile_limiter_cleanup(struct vkd3d_pipeline_compile_limiter *limiter)
{
    uint64_t band_ns;
    char text[512];

    if (!limiter->active)
        return;
    INFO("Pipeline compile limiter: %"PRIu64" admitted (%"PRIu64" draw-time, %"PRIu64" of them past the bound), "
            "%"PRIu64" waited, %"PRIu64" ms waited, at most %u waiting; driver calls: %"PRIu64" cache hits without a "
            "slot, %"PRIu64" compiles.\n",
            limiter->admitted, limiter->exempt_admitted, limiter->exempt_over_bound, limiter->waits,
            limiter->wait_ns / 1000000, limiter->max_waiting, limiter->cache_hits, limiter->compiles);
    vkd3d_compile_limiter_format_time(limiter, text, sizeof(text));
    INFO("Pipeline compile limiter time (the device's end): %s.\n", text);
    if (limiter->thermal)
    {
        band_ns = limiter->thermal_band_ns;
        if (limiter->one_slot)
            band_ns += vkd3d_get_current_time_ns() - limiter->one_slot_begin_ns;
        INFO("Pipeline compile limiter thermal: %"PRIu64" one-slot bands, %"PRIu64" ms in them, %"PRIu64" admissions "
                "delayed, %"PRIu64" failed readings, hottest %d mC.\n", limiter->thermal_bands, band_ns / 1000000,
                limiter->thermal_waits, limiter->thermal_read_failures,
                limiter->thermal_max_mc == INT32_MIN ? 0 : limiter->thermal_max_mc);
    }
    limiter->active = false;
    pthread_cond_destroy(&limiter->cond);
    pthread_mutex_destroy(&limiter->lock);
}

/* Under the lock. How many compiles the temperature allows now, never fewer than one; reads the KMD when the last
 * reading is VKD3D_COMPILE_THERMAL_READ_MS old. A failed reading counts as cool. */
static uint32_t vkd3d_compile_limiter_thermal_slots(struct vkd3d_pipeline_compile_limiter *limiter, uint64_t now_ns)
{
    bool one_slot;
    int32_t mc = 0;

    if (!limiter->thermal)
        return limiter->admission.slots;
    if (!limiter->read_ns || now_ns - limiter->read_ns >= VKD3D_COMPILE_THERMAL_READ_MS * 1000000ull)
    {
        limiter->read_ns = now_ns;
        limiter->temperature_valid = vkd3d_kmd_read_temperature(limiter->adapter_luid, &mc);
        if (limiter->temperature_valid)
        {
            limiter->temperature_mc = mc;
            if (mc > limiter->thermal_max_mc)
                limiter->thermal_max_mc = mc;
        }
        else
            limiter->thermal_read_failures++;

        if (!limiter->temperature_valid)
            one_slot = false;
        else if (limiter->one_slot)
            one_slot = mc >= VKD3D_COMPILE_THERMAL_EXIT_MC;
        else
            one_slot = mc >= VKD3D_COMPILE_THERMAL_ONE_SLOT_MC;
        if (one_slot && !limiter->one_slot)
        {
            limiter->one_slot_begin_ns = now_ns;
            limiter->thermal_bands++;
            if (limiter->log)
                INFO("Pipeline compile limiter: thermal band 1 slot at %d mC.\n", mc);
        }
        else if (!one_slot && limiter->one_slot)
        {
            limiter->thermal_band_ns += now_ns - limiter->one_slot_begin_ns;
            if (limiter->log)
                INFO("Pipeline compile limiter: thermal band %u slots after %"PRIu64" ms (%s).\n",
                        limiter->admission.slots, (now_ns - limiter->one_slot_begin_ns) / 1000000,
                        limiter->temperature_valid ? "cooler" : "reading failed");
        }
        limiter->one_slot = one_slot;
    }
    return limiter->one_slot ? 1 : limiter->admission.slots;
}

static uint32_t vkd3d_compile_limiter_thermal_now(void *ctx)
{
    return vkd3d_compile_limiter_thermal_slots(ctx, vkd3d_get_current_time_ns());
}

/* Under the lock: may this caller go now? An exempt caller (a variant inside a draw of the thread that records the
 * frame) and an urgent one (a creation the frame waits for, V14) go at once, past the fixed bound: a slot that a
 * pool compile holds for hundreds of milliseconds would make the draw or the frame wait that long (Clair Obscur:
 * Expedition 33 drew 65 to 81 ms inside DrawIndexedInstanced with both slots taken, and its render thread waited up
 * to 831 ms for one pool compile, BD-226). Otherwise only the oldest ticket can go, within the fixed bound and the
 * thermal band. */
static enum vkd3d_compile_decision vkd3d_compile_limiter_decide(struct vkd3d_pipeline_compile_limiter *limiter,
        bool exempt, uint32_t thread_id, bool has_ticket, uint64_t ticket)
{
    return vkd3d_compile_admission_decide(&limiter->admission, exempt,
            vkd3d_compile_admission_is_urgent(&limiter->admission, thread_id), has_ticket, ticket,
            vkd3d_compile_limiter_thermal_now, limiter);
}

static void vkd3d_compile_limiter_wait(struct vkd3d_pipeline_compile_limiter *limiter)
{
    /* With the band a waiter must look again without being woken: the die cools on its own. */
    if (!limiter->thermal)
    {
        pthread_cond_wait(&limiter->cond, &limiter->lock);
        return;
    }
#ifdef _WIN32
    SleepConditionVariableSRW(&limiter->cond.cond, &limiter->lock.lock, VKD3D_COMPILE_THERMAL_READ_MS, 0);
#else
    {
        struct timespec ts;

        clock_gettime(CLOCK_REALTIME, &ts);
        ts.tv_nsec += VKD3D_COMPILE_THERMAL_READ_MS * 1000000l;
        ts.tv_sec += ts.tv_nsec / 1000000000l;
        ts.tv_nsec %= 1000000000l;
        pthread_cond_timedwait(&limiter->cond, &limiter->lock, &ts);
    }
#endif
}

static void vkd3d_compile_limiter_acquire(struct vkd3d_compile_slot *slot,
        struct vkd3d_pipeline_compile_limiter *limiter, bool exempt)
{
    uint64_t begin_ns, ticket = 0, waits = 0, wait_ns = 0;
    const uint32_t thread_id = vkd3d_get_current_thread_id();
    enum vkd3d_compile_decision decision;
    bool thermal_delayed = false;
    bool has_ticket = false;
    uint32_t waiting;

    slot->limiter = limiter;
    slot->held = false;
    slot->exempt = exempt;
    if (!limiter->active)
        return;

    begin_ns = vkd3d_get_current_time_ns();
    pthread_mutex_lock(&limiter->lock);
    /* Tickets admit the ordinary callers in the order they came: a thread that waits is never passed by a later
     * one, only by a draw-time variant or an urgent creation. */
    if (!exempt && !vkd3d_compile_admission_is_urgent(&limiter->admission, thread_id))
    {
        ticket = vkd3d_compile_admission_take_ticket(&limiter->admission);
        has_ticket = true;
    }
    decision = vkd3d_compile_limiter_decide(limiter, exempt, thread_id, has_ticket, ticket);
    if (!vkd3d_compile_decision_admits(decision))
    {
        waiting = (uint32_t)(limiter->admission.next_ticket - limiter->admission.next_admit);
        if (waiting > limiter->max_waiting)
            limiter->max_waiting = waiting;
        do
        {
            if (decision == VKD3D_COMPILE_WAIT_THERMAL)
                thermal_delayed = true;
            vkd3d_compile_limiter_wait(limiter);
            decision = vkd3d_compile_limiter_decide(limiter, exempt, thread_id, has_ticket, ticket);
        } while (!vkd3d_compile_decision_admits(decision));
        limiter->waits++;
        limiter->wait_ns += vkd3d_get_current_time_ns() - begin_ns;
        if (limiter->log && limiter->waits - limiter->logged_waits >= VKD3D_COMPILE_LIMITER_LOG_WAITS)
        {
            limiter->logged_waits = limiter->waits;
            waits = limiter->waits;
            wait_ns = limiter->wait_ns;
        }
    }
    if (thermal_delayed)
        limiter->thermal_waits++;
    if (decision == VKD3D_COMPILE_ADMIT_EXEMPT)
    {
        limiter->exempt_admitted++;
        if (limiter->admission.in_flight >= limiter->admission.slots)
            limiter->exempt_over_bound++;
    }
    else if (decision == VKD3D_COMPILE_ADMIT_URGENT)
    {
        limiter->urgent_admitted++;
        if (limiter->admission.in_flight >= limiter->admission.slots)
            limiter->urgent_over_bound++;
    }
    vkd3d_compile_admission_admit(&limiter->admission, decision, has_ticket, ticket);
    limiter->admitted++;
    /* The next ticket may now be admitted too, if a slot is free. */
    if (vkd3d_compile_admission_has_waiters(&limiter->admission))
        pthread_cond_broadcast(&limiter->cond);
    pthread_mutex_unlock(&limiter->lock);
    slot->held = true;
    if (waits)
        INFO("Pipeline compile limiter: %"PRIu64" waits, %"PRIu64" ms waited in total.\n",
                waits, wait_ns / 1000000);
}

static void vkd3d_compile_limiter_release(struct vkd3d_compile_slot *slot)
{
    struct vkd3d_pipeline_compile_limiter *limiter = slot->limiter;

    if (!slot->held)
        return;
    slot->held = false;
    pthread_mutex_lock(&limiter->lock);
    vkd3d_compile_admission_release(&limiter->admission);
    /* Every waiter checks whether it may go; only the oldest ticket can. */
    if (vkd3d_compile_admission_has_waiters(&limiter->admission))
        pthread_cond_broadcast(&limiter->cond);
    pthread_mutex_unlock(&limiter->lock);
}

void vkd3d_compile_limiter_mark_urgent(struct vkd3d_pipeline_compile_limiter *limiter, uint32_t thread_id,
        bool urgent)
{
    bool changed;

    if (!limiter->active)
        return;
    pthread_mutex_lock(&limiter->lock);
    changed = vkd3d_compile_admission_mark(&limiter->admission, thread_id, urgent);
    if (changed && urgent)
        limiter->urgent_marks++;
    vkd3d_atomic_uint32_store_explicit(&limiter->urgent_hint, limiter->admission.urgent_count,
            vkd3d_memory_order_relaxed);
    /* A marked thread that already waits looks again now. */
    if (changed && urgent)
        pthread_cond_broadcast(&limiter->cond);
    pthread_mutex_unlock(&limiter->lock);
}

/* A creation on this thread ended: its urgent mark, if any, ends with it. The hint keeps the lock out of the
 * thousands of creations that nobody marked. */
static void vkd3d_compile_limiter_end_creation(struct vkd3d_pipeline_compile_limiter *limiter)
{
    if (!limiter->active || !vkd3d_atomic_uint32_load_explicit(&limiter->urgent_hint, vkd3d_memory_order_relaxed))
        return;
    vkd3d_compile_limiter_mark_urgent(limiter, vkd3d_get_current_thread_id(), false);
}

void vkd3d_compile_limiter_note_conversion(struct vkd3d_pipeline_compile_limiter *limiter, uint64_t ns)
{
    if (limiter->active)
        vkd3d_compile_limiter_count(limiter, &limiter->conversions, &limiter->conversion_ns, ns);
}

void vkd3d_compile_slot_begin(struct vkd3d_compile_slot *slot, struct d3d12_device *device, bool exempt)
{
    struct vkd3d_compile_scope *scope = vkd3d_compile_scope_thread;

    if (scope)
    {
        /* The scope holds the slot to the end of the creation; this call holds nothing. */
        if (!scope->slot.held)
            vkd3d_compile_limiter_acquire(&scope->slot, &scope->device->compile_limiter, false);
        slot->limiter = scope->slot.limiter;
        slot->held = false;
        slot->exempt = false;
        return;
    }
    vkd3d_compile_limiter_acquire(slot, &device->compile_limiter, exempt);
}

void vkd3d_compile_slot_end(struct vkd3d_compile_slot *slot)
{
    vkd3d_compile_limiter_release(slot);
    /* Outside a scope the slot is the whole creation (a draw-time variant, a ray tracing pipeline). */
    if (!vkd3d_compile_scope_thread && slot->limiter)
        vkd3d_compile_limiter_end_creation(slot->limiter);
}

void vkd3d_compile_scope_begin(struct vkd3d_compile_scope *scope, struct d3d12_device *device)
{
    scope->device = device;
    scope->slot.limiter = &device->compile_limiter;
    scope->slot.held = false;
    scope->slot.exempt = false;
    /* A creation inside a creation on the same thread stays in the outer scope. */
    scope->active = !vkd3d_compile_scope_thread;
    if (scope->active)
        vkd3d_compile_scope_thread = scope;
}

void vkd3d_compile_scope_end(struct vkd3d_compile_scope *scope)
{
    if (!scope->active)
        return;
    vkd3d_compile_scope_thread = NULL;
    scope->active = false;
    vkd3d_compile_limiter_release(&scope->slot);
    vkd3d_compile_limiter_end_creation(&scope->device->compile_limiter);
}

void vkd3d_compile_scope_need(void)
{
    struct vkd3d_compile_scope *scope = vkd3d_compile_scope_thread;

    if (scope && !scope->slot.held)
        vkd3d_compile_limiter_acquire(&scope->slot, &scope->device->compile_limiter, false);
}

VkResult vkd3d_compile_pipeline(struct d3d12_device *device, VkPipelineCreateFlags2CreateInfo *flags2, bool exempt,
        VkResult (*call)(void *ctx), void *ctx)
{
    struct vkd3d_pipeline_compile_limiter *limiter = &device->compile_limiter;
    struct vkd3d_compile_slot slot;
    uint64_t begin_ns, end_ns;
    VkResult vr;

    if (!limiter->active)
        return call(ctx);

    begin_ns = vkd3d_get_current_time_ns();
    /* The caller probes itself (an application's shader identifier, or the identifier route of the disk cache): one
     * call, no slot. A miss is not an error: the caller then compiles the stages and calls again. */
    if (flags2->flags & VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT)
    {
        vr = call(ctx);
        end_ns = vkd3d_get_current_time_ns();
        if (vr == VK_SUCCESS)
            vkd3d_compile_limiter_count(limiter, &limiter->identifier_hits, &limiter->identifier_ns,
                    end_ns - begin_ns);
        else if (vr == VK_PIPELINE_COMPILE_REQUIRED)
            vkd3d_compile_limiter_count(limiter, &limiter->identifier_misses, &limiter->identifier_ns,
                    end_ns - begin_ns);
        return vr;
    }

    /* A cache lookup first, without a slot. */
    flags2->flags |= VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
    vr = call(ctx);
    flags2->flags &= ~VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
    if (vr != VK_PIPELINE_COMPILE_REQUIRED)
    {
        if (vr == VK_SUCCESS)
            vkd3d_compile_limiter_count(limiter, &limiter->cache_hits, &limiter->cache_hit_ns,
                    vkd3d_get_current_time_ns() - begin_ns);
        return vr;
    }

    vkd3d_compile_slot_begin(&slot, device, exempt);
    /* The compile alone: the wait for the slot is in wait_ns. */
    begin_ns = vkd3d_get_current_time_ns();
    vr = call(ctx);
    end_ns = vkd3d_get_current_time_ns();
    vkd3d_compile_slot_end(&slot);
    vkd3d_compile_limiter_count(limiter, &limiter->compiles, &limiter->compile_ns, end_ns - begin_ns);
    return vr;
}

/* The device's final Release: no pipeline creation is in flight. It queues the last save and log lines and waits
 * for neither, nor for any job still queued; the jobs own their data. */
static void vkd3d_driver_cache_cleanup(struct vkd3d_pipeline_library_disk_cache *cache)
{
    const struct vkd3d_vk_device_procs *vk_procs;
    struct d3d12_device *device;

    if (!cache->vk_pipeline_cache)
        return;
    device = cache->library->device;
    vk_procs = &device->vk_procs;
#ifdef _WIN32
    if (cache->driver_save_work)
    {
        /* A snapshot in flight finishes first; it uses the VkPipelineCache destroyed below. */
        WaitForThreadpoolWorkCallbacks(cache->driver_save_work, FALSE);
        CloseThreadpoolWork(cache->driver_save_work);
        cache->driver_save_work = NULL;
    }
#endif
    if (cache->driver_new_pipelines)
        vkd3d_driver_cache_save(cache, device);
    VK_CALL(vkDestroyPipelineCache(device->vk_device, cache->vk_pipeline_cache, NULL));
    cache->vk_pipeline_cache = VK_NULL_HANDLE;
    if (cache->driver_log)
    {
        vkd3d_driver_cache_flush_log(cache);
        vkd3d_free(cache->driver_log_text);
        cache->driver_log_text = NULL;
        pthread_mutex_destroy(&cache->driver_log_lock);
        cache->driver_log = false;
    }
}

HRESULT vkd3d_pipeline_library_init_disk_cache(struct vkd3d_pipeline_library_disk_cache *cache,
        struct d3d12_device *device)
{
    const char *app_name_str = NULL;
    char path_buf[VKD3D_PATH_MAX];
    char app_name[VKD3D_PATH_MAX];
    VKD3D_UNUSED size_t i, n;
    const char *separator;
    const char *path;
    uint32_t flags;
    HRESULT hr;
    int rc;

    memset(cache, 0, sizeof(*cache));

    if (VKD3D_CONFIG_FLAG_IS_SET(PIPELINE_LIBRARY_APP_CACHE_ONLY))
        return S_OK;

    /* Match DXVK style here. The environment variable is a directory.
     * If not set, it is in current working directory. */
#ifdef AMDGPU_WDDM_LAB_FLAVOUR
    vkd3d_get_env_var("VKD3D_SHADER_CACHE_PATH", path_buf, sizeof(path_buf));
#else
    path_buf[0] = '\0';   /* BD-167: no cache path variable in the release flavour; the embedder's path stays */
#endif
    if (*path_buf == '\0')
        vkd3d_strlcpy(path_buf, sizeof(path_buf), vkd3d_embedder_cache_path);
    path = *path_buf != '\0' ? path_buf : NULL;

    if (path)
    {
        separator = &path[strlen(path) - 1];
        separator = (*separator == '/' || *separator == '\\') ? "" : "/";

        /* If we're using explicit cache directory, multiple games are likely pointing to it,
         * so split the caches up by name. */
        if (vkd3d_get_program_name(app_name))
            app_name_str = app_name;
    }
    else
        separator = "";

#ifdef _WIN32
    /* Wine has some curious bugs when it comes to MoveFileA, DeleteFileA and RenameFileA.
     * RenameFileA only works if we use Windows style paths with back-slashes (not forward slashes) for whatever reason.
     * Seems to be related to drive detection (Rename fails with drive mismatch in some cases for example).
     * Manually remap Unix style paths to conservative Win32.
     * Normally Wine accepts Unix style paths, but not here for whatever reason. */

    if (path && path[0] == '/')
        snprintf(cache->read_path, sizeof(cache->read_path), "Z:\\%s%svkd3d-proton", path + 1, separator);
    else if (path)
        snprintf(cache->read_path, sizeof(cache->read_path), "%s%svkd3d-proton", path, separator);
    else
        strcpy(cache->read_path, "vkd3d-proton");

    for (i = 0, n = strlen(cache->read_path); i < n; i++)
        if (cache->read_path[i] == '/')
            cache->read_path[i] = '\\';
#else
    if (path)
        snprintf(cache->read_path, sizeof(cache->read_path), "%s%svkd3d-proton", path, separator);
    else
        strcpy(cache->read_path, "vkd3d-proton");
#endif

    if (app_name_str)
    {
        vkd3d_strlcat(cache->read_path, sizeof(cache->read_path), ".");
        vkd3d_strlcat(cache->read_path, sizeof(cache->read_path), app_name_str);
    }
    vkd3d_strlcat(cache->read_path, sizeof(cache->read_path), ".cache");

#ifdef _WIN32
    INFO("Remapping VKD3D_SHADER_CACHE to: %s.\n", cache->read_path);
#endif

    INFO("Attempting to load disk cache from: %s.\n", cache->read_path);

    /* Split the reader and writer. */
    snprintf(cache->write_path, sizeof(cache->write_path), "%s.write", cache->read_path);

    flags = VKD3D_PIPELINE_LIBRARY_FLAG_INTERNAL_KEYS | VKD3D_PIPELINE_LIBRARY_FLAG_STREAM_ARCHIVE;

    /* This flag is mostly for debug. Normally we want to do shader cache management in disk thread.
     * amdgpu-wddm fork: the inline queue mode starts no thread (d3d12_device_validate_inline_mode), so the
     * archive is merged and parsed here, as with SHADER_CACHE_SYNC. */
    if (!VKD3D_CONFIG_FLAG_IS_SET(SHADER_CACHE_SYNC) && !device->inline_queues)
        flags |= VKD3D_PIPELINE_LIBRARY_FLAG_STREAM_ARCHIVE_PARSE_ASYNC;

    if (device->device_info.shader_module_identifier_features.shaderModuleIdentifier &&
            !vkd3d_embedder_cache_for_driver)
        flags |= VKD3D_PIPELINE_LIBRARY_FLAG_SHADER_IDENTIFIER;
    else if (!VKD3D_CONFIG_FLAG_IS_SET(PIPELINE_LIBRARY_NO_SERIALIZE_SPIRV))
        flags |= VKD3D_PIPELINE_LIBRARY_FLAG_SAVE_FULL_SPIRV;

    /* For internal caches, we're mostly just concerned with caching SPIR-V.
     * We expect the driver cache deals with PSO blobs. */
    hr = d3d12_pipeline_library_create(device, NULL, 0, flags, &cache->library);

    /* Start with an empty pipeline library, we'll parse stream archive and append. */

    if (SUCCEEDED(hr))
    {
        /* This is held internally, so make sure it's held alive by private references. */
        d3d12_pipeline_library_inc_ref(cache->library);
        d3d12_pipeline_library_dec_public_ref(cache->library);

        if (!(flags & VKD3D_PIPELINE_LIBRARY_FLAG_STREAM_ARCHIVE_PARSE_ASYNC))
            vkd3d_pipeline_library_disk_cache_initial_setup(cache);

        if (device->inline_queues)
        {
            if ((rc = pthread_mutex_init(&cache->lock, NULL)) < 0)
                goto mutex_fail;
            cache->threadless = true;
            vkd3d_driver_cache_init(cache, device);
            return hr;
        }

        cache->thread_active = true;
        if ((rc = pthread_mutex_init(&cache->lock, NULL)) < 0)
            goto mutex_fail;
        if ((rc = condvar_reltime_init(&cache->cond)) < 0)
            goto cond_fail;
        if ((rc = pthread_create(&cache->thread, NULL, vkd3d_pipeline_library_disk_thread_main, cache)) < 0)
            goto thread_fail;
        vkd3d_driver_cache_init(cache, device);
    }

    return hr;

thread_fail:
    condvar_reltime_destroy(&cache->cond);
cond_fail:
    pthread_mutex_destroy(&cache->lock);
mutex_fail:
    ERR("Failed to start pipeline library disk thread.\n");
    if (cache->library)
        d3d12_pipeline_library_dec_ref(cache->library);
    cache->library = NULL;
    cache->thread_active = false;
    return hr;
}

void vkd3d_pipeline_library_flush_disk_cache(struct vkd3d_pipeline_library_disk_cache *cache)
{
    vkd3d_driver_cache_cleanup(cache);

    /* Ask disk thread to tear down as quick as possible if it's busy parsing stuff
     * in the disk$ thread. */
    if (cache->library)
    {
        vkd3d_atomic_uint32_store_explicit(&cache->library->stream_archive_cancellation_point, 1,
                vkd3d_memory_order_relaxed);
    }

    if (cache->thread_active)
    {
        pthread_mutex_lock(&cache->lock);
        cache->thread_active = false;
        condvar_reltime_signal(&cache->cond);
        pthread_mutex_unlock(&cache->lock);

        pthread_join(cache->thread, NULL);
        condvar_reltime_destroy(&cache->cond);
        pthread_mutex_destroy(&cache->lock);
    }
    else if (cache->threadless)
    {
        /* The device's final Release: no pipeline creation is in flight. */
        if (cache->stream_archive_write_file)
        {
            fclose(cache->stream_archive_write_file);
            cache->stream_archive_write_file = NULL;
        }
        pthread_mutex_destroy(&cache->lock);
        cache->threadless = false;
    }

    vkd3d_free(cache->items);
    cache->items = NULL;
    cache->items_count = 0;
    cache->items_size = 0;

    if (cache->library)
    {
        cache->library->stream_archive_cancellation_point = 0;
        d3d12_pipeline_library_dec_ref(cache->library);
    }

    vkd3d_file_unmap(&cache->mapped_file);

    /* amdgpu-wddm fork: a file that a CLEAR could not delete while it was open (the write archive of the disk
     * thread, a read archive that another process held) goes now. */
    if (vkd3d_atomic_uint32_load_explicit(&cache->control_cleared, vkd3d_memory_order_relaxed))
    {
        vkd3d_file_delete(cache->write_path);
        vkd3d_file_delete(cache->read_path);
    }
}

bool vkd3d_pipeline_library_disk_cache_configured(void)
{
    return !VKD3D_CONFIG_FLAG_IS_SET(PIPELINE_LIBRARY_APP_CACHE_ONLY);
}

/* amdgpu-wddm fork: ID3D12Device9::ShaderCacheControl for D3D12_SHADER_CACHE_KIND_FLAG_IMPLICIT_DRIVER_MANAGED, which
 * the shell's pfnImplicitShaderCacheControl forwards (developer mode only; the runtime gives the flags as hints).
 * The cache it controls is this device's stream archive (read_path, write_path) and, when the device persists one,
 * the driver cache file (driver_path). The Vulkan driver's own disk cache (hosted RADV: %LOCALAPPDATA%\
 * mesa_shader_cache, shared by all processes and keyed by the whole pipeline) is outside the reach of the engine:
 * after DISABLE or CLEAR a pipeline is translated again and created from SPIR-V, and the driver may still find its
 * binary there.
 * DISABLE: no lookup and no store until ENABLE. Pipelines that the device already holds stay valid.
 * CLEAR: the files are deleted now where the system lets them go, the rest at the device's final Release, and the
 * process neither looks up nor stores for the rest of its life, so that the next process starts from nothing. */
HRESULT vkd3d_pipeline_library_disk_cache_control(struct vkd3d_pipeline_library_disk_cache *cache,
        D3D12_SHADER_CACHE_CONTROL_FLAGS control)
{
    struct vkd3d_driver_cache_job *job;

    if ((control & D3D12_SHADER_CACHE_CONTROL_FLAG_DISABLE) && (control & D3D12_SHADER_CACHE_CONTROL_FLAG_ENABLE))
        return E_INVALIDARG;
    if (control & ~(D3D12_SHADER_CACHE_CONTROL_FLAG_DISABLE | D3D12_SHADER_CACHE_CONTROL_FLAG_ENABLE |
            D3D12_SHADER_CACHE_CONTROL_FLAG_CLEAR))
        return E_INVALIDARG;
    /* No disk cache: nothing to control. */
    if (!cache->library)
        return S_OK;

    if (control & D3D12_SHADER_CACHE_CONTROL_FLAG_DISABLE)
        vkd3d_atomic_uint32_store_explicit(&cache->control_disabled, 1, vkd3d_memory_order_relaxed);
    if (control & D3D12_SHADER_CACHE_CONTROL_FLAG_ENABLE)
        vkd3d_atomic_uint32_store_explicit(&cache->control_disabled, 0, vkd3d_memory_order_relaxed);
    INFO("Shader cache control %#x: lookups and stores %s.\n", control,
            (control & D3D12_SHADER_CACHE_CONTROL_FLAG_CLEAR) ||
            vkd3d_atomic_uint32_load_explicit(&cache->control_disabled, vkd3d_memory_order_relaxed) ? "off" : "on");

    if (!(control & D3D12_SHADER_CACHE_CONTROL_FLAG_CLEAR))
        return S_OK;

    vkd3d_atomic_uint32_store_explicit(&cache->control_cleared, 1, vkd3d_memory_order_relaxed);
    if (cache->threadless)
    {
        /* Pipeline creation appends under this lock; the next append finds control_cleared and writes nothing. */
        pthread_mutex_lock(&cache->lock);
        cache->stream_archive_attempted_write = true;
        if (cache->stream_archive_write_file)
        {
            fclose(cache->stream_archive_write_file);
            cache->stream_archive_write_file = NULL;
        }
        vkd3d_file_delete(cache->write_path);
        pthread_mutex_unlock(&cache->lock);
    }
    /* The read archive is mapped with FILE_SHARE_DELETE, so it goes while this process still reads it. */
    vkd3d_file_delete(cache->read_path);

    /* The driver cache file goes through the job queue, after any save queued before it. */
    if (cache->vk_pipeline_cache && (job = vkd3d_calloc(1, sizeof(*job))))
    {
        vkd3d_strlcpy(job->path, sizeof(job->path), cache->driver_path);
        job->drop = true;
        vkd3d_driver_cache_queue_job(job);
    }
    return S_OK;
}

void vkd3d_pipeline_library_disk_cache_notify_blob_insert(struct vkd3d_pipeline_library_disk_cache *disk_cache,
        uint64_t hash, uint32_t type /* vkd3d_serialized_pipeline_stream_entry_type */,
        const void *data, size_t size)
{
    /* Always called from disk$ thread, so we don't have to consider thread safety.
     * amdgpu-wddm fork: without the disk thread, any thread that creates a pipeline calls this; cache->lock keeps
     * each entry whole in the archive. */
    struct vkd3d_serialized_pipeline_library_stream header;
    struct vkd3d_serialized_pipeline_stream_entry entry;
    uint8_t zero_array[VKD3D_PIPELINE_BLOB_ALIGN];
    uint32_t padding_size;

    if (disk_cache->threadless)
        pthread_mutex_lock(&disk_cache->lock);

    /* amdgpu-wddm fork: a cleared cache takes nothing more (the disk thread may still hold queued pipelines). */
    if (vkd3d_atomic_uint32_load_explicit(&disk_cache->control_cleared, vkd3d_memory_order_relaxed))
    {
        if (disk_cache->threadless)
            pthread_mutex_unlock(&disk_cache->lock);
        return;
    }

    /* On first write (new blob), create a new file. */
    if (!disk_cache->stream_archive_attempted_write)
    {
        disk_cache->stream_archive_attempted_write = true;

        /* Fails if multiple processes run the same application, but this doesn't really happen in practice. */
        disk_cache->stream_archive_write_file = vkd3d_file_open_exclusive_write(disk_cache->write_path);
        if (disk_cache->stream_archive_write_file)
        {
            d3d12_pipeline_library_serialize_stream_archive_header(disk_cache->library, &header);
            if (fwrite(&header, sizeof(header), 1, disk_cache->stream_archive_write_file) != 1)
            {
                ERR("Failed to write stream archive header.\n");
                fclose(disk_cache->stream_archive_write_file);
                disk_cache->stream_archive_write_file = NULL;
            }
        }
        else
            ERR("Failed to open stream archive write file exclusively: %s.\n", disk_cache->write_path);
    }

    if (disk_cache->stream_archive_write_file)
    {
        entry.hash = hash;
        entry.type = type;
        entry.size = size;
        entry.checksum = vkd3d_serialized_pipeline_stream_entry_compute_checksum(data, &entry);

        if (fwrite(&entry, sizeof(entry), 1, disk_cache->stream_archive_write_file) != 1)
            ERR("Failed to write entry header.\n");
        if (fwrite(data, 1, size, disk_cache->stream_archive_write_file) != size)
            ERR("Failed to write blob data.\n");

        /* Write padding data. */
        padding_size = align(size, VKD3D_PIPELINE_BLOB_ALIGN) - size;
        if (padding_size)
        {
            memset(zero_array, 0, padding_size);
            if (fwrite(zero_array, 1, padding_size, disk_cache->stream_archive_write_file) != padding_size)
                ERR("Failed to write padding.\n");
        }

        /* Defer fflush until things quiet down. No need to spam fflush 1000s of times per second. */
    }

    if (disk_cache->threadless)
        pthread_mutex_unlock(&disk_cache->lock);
}

static void *vkd3d_pipeline_library_disk_thread_main(void *userarg)
{
    struct vkd3d_pipeline_library_disk_cache_item *tmp_items = NULL;
    struct vkd3d_pipeline_library_disk_cache *cache = userarg;
    unsigned int wakeup_counter = 0;
    size_t tmp_items_count = 0;
    size_t tmp_items_size = 0;
    bool active = true;
    bool dirty = false;
    HRESULT hr;
    size_t i;
    int rc;

    vkd3d_set_thread_name("vkd3d-disk$");

    if (cache->library->flags & VKD3D_PIPELINE_LIBRARY_FLAG_STREAM_ARCHIVE_PARSE_ASYNC)
    {
        /* If device is nuked while parsing, we will return early since we poll an atomic. */
        INFO("Performing async setup of stream archive ...\n");
        vkd3d_pipeline_library_disk_cache_initial_setup(cache);
        INFO("Done performing async setup of stream archive.\n");
    }

    while (active)
    {
        pthread_mutex_lock(&cache->lock);

        /* If new pipelines haven't been queued up for a while, flush out the disk cache. */
        active = cache->thread_active;

        if (active)
            rc = condvar_reltime_wait_timeout_seconds(&cache->cond, &cache->lock, 1);
        else
            rc = 0;

        /* For debug purposes, it's useful to know how hard we're being hammered. */
        wakeup_counter++;

        /* Should have a local array so we can serialize without being in a lock. */
        if (cache->items_count > 0)
        {
            vkd3d_array_reserve((void**)&tmp_items, &tmp_items_size,
                    tmp_items_count + cache->items_count, sizeof(*tmp_items));
            memcpy(tmp_items + tmp_items_count, cache->items, cache->items_count * sizeof(*cache->items));
            tmp_items_count += cache->items_count;
            cache->items_count = 0;
        }

        pthread_mutex_unlock(&cache->lock);

        for (i = 0; i < tmp_items_count; i++)
        {
            if (FAILED(hr = vkd3d_pipeline_library_disk_cache_save_pipeline_state(cache, &tmp_items[i])))
            {
                /* INVALIDARG is expected for duplicates. */
                if (hr != E_INVALIDARG)
                    ERR("Failed to serialize pipeline to disk cache, hr #%x.\n", (int)hr);
            }
            else if (!dirty)
            {
                dirty = true;
                INFO("Pipeline cache marked dirty. Flush is scheduled.\n");
            }

            d3d12_pipeline_state_dec_ref(tmp_items[i].state);
        }
        tmp_items_count = 0;

        if (rc > 0)
        {
            /* Timeout, try to flush. */
            if (dirty)
            {
                INFO("Flushing disk cache (wakeup counter since last flush = %u). "
                     "It seems like application has stopped creating new PSOs for the time being.\n",
                     wakeup_counter);

                if (cache->stream_archive_write_file)
                    fflush(cache->stream_archive_write_file);
                wakeup_counter = 0;
                dirty = false;
            }
        }
        else if (rc < 0)
        {
            ERR("Error waiting for condition variable in library disk thread.\n");
            break;
        }
    }

    /* Teardown path. */
    for (i = 0; i < tmp_items_count; i++)
    {
        if (FAILED(hr = vkd3d_pipeline_library_disk_cache_save_pipeline_state(cache, &tmp_items[i])))
        {
            /* INVALIDARG is expected for duplicates. */
            if (hr != E_INVALIDARG)
                ERR("Failed to serialize pipeline to disk cache, hr #%x.\n", (int)hr);
        }
        else
            dirty = true;

        d3d12_pipeline_state_dec_ref(tmp_items[i].state);
    }

    for (i = 0; i < cache->items_count; i++)
    {
        if (FAILED(hr = vkd3d_pipeline_library_disk_cache_save_pipeline_state(cache, &cache->items[i])))
        {
            /* INVALIDARG is expected for duplicates. */
            if (hr != E_INVALIDARG)
                ERR("Failed to serialize pipeline to disk cache, hr #%x.\n", (int)hr);
        }
        else
            dirty = true;

        d3d12_pipeline_state_dec_ref(cache->items[i].state);
    }

    if (cache->stream_archive_write_file)
    {
        fclose(cache->stream_archive_write_file);
        cache->stream_archive_write_file = NULL;
    }

    vkd3d_free(tmp_items);
    return NULL;
}
