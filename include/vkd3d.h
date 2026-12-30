/*
 * Copyright 2016 Józef Kucia for CodeWeavers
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
/* Changes for Nagi (amdgpu-wddm), 2026-09-28 to 2026-12-21: Copyright (c) 2026 D-Ogi. GNU LGPL 2.1 or later, see NOTICE. */

#ifndef __VKD3D_H
#define __VKD3D_H

#include <vkd3d_types.h>

#ifndef VKD3D_NO_WIN32_TYPES
# define COBJMACROS
# include <vkd3d_windows.h>

# define WIDL_C_INLINE_WRAPPERS

# ifdef __MINGW32__
/* Workaround for MinGW-tools WIDL when using inline wrappers.
 * FORCEINLINE is extern which conflicts. It is okay to override it here.
 * All relevant system headers have been included. */
#  undef FORCEINLINE
#  define FORCEINLINE inline
# endif

# include <vkd3d_d3d12.h>
# include <vkd3d_core_interface.h>
# undef WIDL_C_INLINE_WRAPPERS
#endif  /* VKD3D_NO_WIN32_TYPES */

#ifndef VKD3D_NO_VULKAN_H
# ifdef _WIN32
#  define VK_USE_PLATFORM_WIN32_KHR
# endif
# include <vulkan/vulkan.h>
# include "private/vulkan_private_extensions.h"
#endif  /* VKD3D_NO_VULKAN_H */

#include <stdbool.h>

#define VKD3D_MIN_API_VERSION VK_API_VERSION_1_3
#define VKD3D_MAX_API_VERSION VK_API_VERSION_1_3

#ifdef __cplusplus
extern "C" {
#endif  /* __cplusplus */

struct vkd3d_instance;

/* Inline queue mode (amdgpu-wddm fork, used by libs/ddi; see rule V7 of libs/ddi/bc250_vkd3d_engine.h).
 * The device starts no threads: every queue operation runs on the caller's thread, and every
 * D3D12 queue owns one VkQueue. The embedder binds each VkQueue before the device first submits
 * to it (queue_cookie is NULL for the device's internal queue) and gets it back once it is idle.
 * The calling convention matches the embedder's ABI, so it can pass its own callbacks through. */
typedef HRESULT (WINAPI *PFN_vkd3d_bind_queue)(void *userdata, void *queue_cookie, VkQueue vk_queue);
typedef void (WINAPI *PFN_vkd3d_unbind_queue)(void *userdata, void *queue_cookie, VkQueue vk_queue);

struct vkd3d_inline_queue_callbacks
{
    void *userdata;
    PFN_vkd3d_bind_queue pfn_bind_queue;
    PFN_vkd3d_unbind_queue pfn_unbind_queue;
};

/* Inline queue mode: the longest a CPU wait for the GPU may take. A wait that runs out marks the device
 * removed with DXGI_ERROR_DEVICE_HUNG and fails; after that, waits only poll. */
#define VKD3D_INLINE_QUEUE_WAIT_TIMEOUT_MS 10000u

/* Inline queue mode: the fewest usable VkQueues the graphics family must give the device, the internal queue
 * and two DIRECT queues; the out-of-band queue of NV_low_latency2 does not count. Below it,
 * vkd3d_create_device() and vkd3d_create_adapter_caps() fail with DXGI_ERROR_UNSUPPORTED. */
#define VKD3D_INLINE_QUEUE_MIN_GRAPHICS_QUEUES 3u

struct vkd3d_instance_create_info
{
    /* If set to NULL, libvkd3d loads libvulkan. */
    PFN_vkGetInstanceProcAddr pfn_vkGetInstanceProcAddr;

    const char * const *instance_extensions;
    uint32_t instance_extension_count;

    const char * const *optional_instance_extensions;
    uint32_t optional_instance_extension_count;

    /* amdgpu-wddm fork: a new instance of the caller's own. vkd3d_create_instance() then neither returns the
     * instance that live devices share nor makes the new one that shared instance; it is destroyed with its last
     * reference. For an embedder whose vkGetInstanceProcAddr binds per-caller state to each VkInstance
     * (libs/ddi). */
    bool private_instance;
};

struct vkd3d_device_create_info
{
    D3D_FEATURE_LEVEL minimum_feature_level;

    struct vkd3d_instance *instance;
    const struct vkd3d_instance_create_info *instance_create_info;

    VkPhysicalDevice vk_physical_device;

    const char * const *device_extensions;
    uint32_t device_extension_count;

    const char * const *optional_device_extensions;
    uint32_t optional_device_extension_count;

    IUnknown *parent;
    LUID adapter_luid;

    D3D12_DEVICE_FACTORY_FLAGS device_factory_flags;
    bool independent;

    /* Non-NULL selects the inline queue mode (amdgpu-wddm fork); the device keeps a copy.
     * Requires independent. */
    const struct vkd3d_inline_queue_callbacks *inline_queue_callbacks;
};

struct vkd3d_image_resource_create_info
{
    VkImage vk_image;
    D3D12_RESOURCE_DESC desc;
    unsigned int flags;
    D3D12_RESOURCE_STATES present_state;
};

HRESULT vkd3d_create_instance(const struct vkd3d_instance_create_info *create_info,
        struct vkd3d_instance **instance);
ULONG vkd3d_instance_decref(struct vkd3d_instance *instance);
VkInstance vkd3d_instance_get_vk_instance(struct vkd3d_instance *instance);
ULONG vkd3d_instance_incref(struct vkd3d_instance *instance);

HRESULT vkd3d_create_device(const struct vkd3d_device_create_info *create_info,
        REFIID iid, void **device);
IUnknown *vkd3d_get_device_parent(ID3D12Device *device);
VkDevice vkd3d_get_vk_device(ID3D12Device *device);
VkPhysicalDevice vkd3d_get_vk_physical_device(ID3D12Device *device);
struct vkd3d_instance *vkd3d_instance_from_device(ID3D12Device *device);
/* amdgpu-wddm fork: the Vulkan queue family of the device's DIRECT queues (and of its internal queue in the
 * inline queue mode). */
uint32_t vkd3d_get_vk_direct_queue_family_index(ID3D12Device *device);

/* Adapter capabilities (amdgpu-wddm fork, engine ABI 1.2 QueryAdapterCaps). vkd3d_create_adapter_caps() takes
 * the create info of vkd3d_create_device() and runs the device's capability decisions through the same code,
 * stopping short of everything that needs a VkDevice: it creates no VkDevice and no queues and allocates no GPU
 * memory (an instance from instance_create_info is temporary). It refuses what vkd3d_create_device() refuses
 * before creating the Vulkan device, E_INVALIDARG below minimum_feature_level included. A device created with
 * the same create info answers CheckFeatureSupport exactly as vkd3d_adapter_caps_check_feature_support() does,
 * for the features the latter answers; the others give DXGI_ERROR_UNSUPPORTED. The resource heap tier comes from
 * the physical device, and CreateDevice fails with DXGI_ERROR_UNSUPPORTED when the memory types do not back it. */
struct vkd3d_adapter_caps;
HRESULT vkd3d_create_adapter_caps(const struct vkd3d_device_create_info *create_info,
        struct vkd3d_adapter_caps **caps);
HRESULT vkd3d_adapter_caps_check_feature_support(struct vkd3d_adapter_caps *caps,
        D3D12_FEATURE feature, void *feature_data, UINT feature_data_size);
void vkd3d_destroy_adapter_caps(struct vkd3d_adapter_caps *caps);

/* Surfaces of textures on CPU-visible heaps (amdgpu-wddm fork, engine ABI 1.12; rule V16 of
 * libs/ddi/bc250_vkd3d_engine.h), from the private queries of the hosted ICD (include/private/vkd3d_bc250_surface.h).
 * The address equations of the adapter: at most capacity of them go to equations, and *count receives the number
 * the adapter has. S_OK; S_FALSE when *count is larger than capacity; E_NOTIMPL, with *count 0, when the ICD has no
 * such query or no equations for the adapter; E_INVALIDARG for no count, or no equations for a capacity. */
struct bc250_surface_equation;
HRESULT vkd3d_adapter_caps_get_surface_equations(struct vkd3d_adapter_caps *caps, uint32_t capacity,
        struct bc250_surface_equation *equations, uint32_t *count);

/* Native Vulkan VRS provenance contract (amdgpu-wddm fork, engine ABI 1.13 rev 2; M922 guard).
 * Answered strictly from VK_KHR_fragment_shading_rate physical-device features/properties
 * and the optional ICD bc250QueryVrsProvenance query before any VKD3D_FEATURE_LEVEL override. */
#define VKD3D_VRS_PROVENANCE_FLAG_SOFTWARE_TIER1 (1u << 0)
#define VKD3D_VRS_PROVENANCE_FLAG_NOOP_STUB      (1u << 1)
#define VKD3D_VRS_PROVENANCE_FLAG_SOFTWARE_TIER2 (1u << 2)

struct vkd3d_vrs_contract
{
    uint32_t native_pipeline_shading_rate;
    uint32_t native_primitive_shading_rate;
    uint32_t native_attachment_shading_rate;
    uint32_t non_trivial_combiner_ops;
    uint32_t shading_rate_image_tile_size;
    uint32_t emulated_vrs;
    uint32_t provenance_flags;
};
HRESULT vkd3d_adapter_caps_get_vrs_contract(struct vkd3d_adapter_caps *caps,
        struct vkd3d_vrs_contract *contract);

uint32_t vkd3d_get_vk_queue_family_index(ID3D12CommandQueue *queue);
uint32_t vkd3d_get_vk_queue_index(ID3D12CommandQueue *queue);
uint32_t vkd3d_get_vk_queue_flags(ID3D12CommandQueue *queue);
VkQueue vkd3d_acquire_vk_queue(ID3D12CommandQueue *queue);
void vkd3d_release_vk_queue(ID3D12CommandQueue *queue);
VkQueue vkd3d_lock_vk_queue(ID3D12CommandQueue *queue);
void vkd3d_unlock_vk_queue(ID3D12CommandQueue *queue);
void vkd3d_enqueue_initial_transition(ID3D12CommandQueue *queue, ID3D12Resource *resource);
/* Inline queue mode (amdgpu-wddm fork): the only way to create a queue of such a device. */
HRESULT vkd3d_create_inline_command_queue(ID3D12Device *device, const D3D12_COMMAND_QUEUE_DESC *desc,
        void *queue_cookie, REFIID iid, void **command_queue);

/* Borrowed memory (amdgpu-wddm fork, engine ABI 1.2 CreateHeapFromMemory; rule V10 of
 * libs/ddi/bc250_vkd3d_engine.h). The heap uses the embedder's VkDeviceMemory, which must be a
 * non-dedicated allocation on the device's VkDevice that the embedder has not mapped. The library
 * never frees it: it unmaps its own mapping, if any, in the release that destroys the heap, which is
 * the last of the heap's final Release and the final Releases of the resources placed on it. */
struct vkd3d_borrowed_memory_info
{
    VkDeviceMemory vk_memory;
    VkDeviceSize size;
    uint32_t vk_memory_type_index;
    /* Allocated with VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT; required when the heap allows buffers. */
    bool device_address;
};

HRESULT vkd3d_create_heap_from_memory(ID3D12Device *device, const struct vkd3d_borrowed_memory_info *memory,
        const D3D12_HEAP_DESC *desc, REFIID iid, void **heap);
/* Embedding bridge for independently compiled graphics libraries. Handles are
 * opaque, engine-owned objects from this instance; they must remain live for
 * the call. A successful PSO retains the parts, independently of the caller.
 * This is not yet an entry in the versioned DDI engine function table. */
struct d3d12_partial_graphics_library;
struct vkd3d_shader_signature;
struct vkd3d_shader_stage_io_map;
/* Borrowed for the call only. A mesh pixel library can instead supply the
 * representative bytecode below; the engine derives both signatures and map. */
struct vkd3d_partial_graphics_linkage
{
    VkShaderStageFlagBits producer_stage;
    const struct vkd3d_shader_signature *output_signature;
    const struct vkd3d_shader_signature *primitive_signature;
    const struct vkd3d_shader_stage_io_map *mesh_map;
};
HRESULT vkd3d_create_partial_graphics_library(ID3D12Device *device,
        const D3D12_PIPELINE_STATE_STREAM_DESC *desc, VkGraphicsPipelineLibraryFlagsEXT subsets,
        bool exclude_pixel_shader, const struct vkd3d_partial_graphics_linkage *linkage,
        const D3D12_SHADER_BYTECODE *representative_mesh, bool late_sample_desc, bool dual_source_blend,
        struct d3d12_partial_graphics_library **library);
/* NULL is permitted; otherwise the handle must be live and from this engine. */
void vkd3d_partial_graphics_library_add_ref(struct d3d12_partial_graphics_library *library);
void vkd3d_partial_graphics_library_release(struct d3d12_partial_graphics_library *library);
HRESULT vkd3d_create_linked_graphics_pipeline(ID3D12Device *device,
        const D3D12_PIPELINE_STATE_STREAM_DESC *desc,
        struct d3d12_partial_graphics_library *const *parts, unsigned int count,
        bool optimize, REFIID iid, void **pipeline);
/* amdgpu-wddm fork (engine ABI 1.2 MapHeap and UnmapHeap): the CPU address of heap offset 0, which a
 * placed buffer at offset X maps at plus X. Only heaps whose memory the library keeps mapped have one;
 * anything else, including an object that is not a heap of this library, gives E_INVALIDARG. Map and
 * unmap are counted; an unmap without a map gives E_INVALIDARG. For memory that is not host-coherent,
 * map invalidates and unmap flushes the heap's range. The address stays valid until the heap is
 * destroyed, whatever the count. */
HRESULT vkd3d_heap_map(ID3D12Heap *heap, void **cpu_address);
HRESULT vkd3d_heap_unmap(ID3D12Heap *heap);

/* Linear images (amdgpu-wddm fork, engine ABI 1.3 QueryLinearImage and CreateLinearPlacedResource; rule V13 of
 * libs/ddi/bc250_vkd3d_engine.h). An image with VK_IMAGE_TILING_LINEAR that the embedder asks for by calling
 * these functions; a resource description never selects it. 2D colour images with one mip level, one layer
 * and one sample only, on heaps without CPU access. The three sizes are different things: layout_size is the
 * subresource's, memory_size and memory_alignment are the image's memory requirements. */
struct vkd3d_linear_image_info
{
    uint64_t offset;
    uint64_t row_pitch;
    uint64_t layout_size;
    uint64_t memory_size;
    uint64_t memory_alignment;
    uint32_t memory_type_bits;
    /* V15: the image's VkImageCreateInfo format, flags and usage. */
    uint32_t vk_format;
    uint32_t create_flags;
    uint32_t create_usage;
};

/* What an image of desc would be, from an image that is created unbound and destroyed before the call returns.
 * E_INVALIDARG for a description outside the rule, E_NOTIMPL when the device does not support the format with
 * linear tiling and the usage the description implies. */
HRESULT vkd3d_query_linear_image(ID3D12Device *device, const D3D12_RESOURCE_DESC1 *desc,
        struct vkd3d_linear_image_info *info);
/* CreatePlacedResource1 with a linear image. info receives the layout and requirements of the bound image. */
HRESULT vkd3d_create_linear_placed_resource(ID3D12Device *device, ID3D12Heap *heap, UINT64 heap_offset,
        const D3D12_RESOURCE_DESC1 *desc, D3D12_RESOURCE_STATES initial_state,
        const D3D12_CLEAR_VALUE *optimized_clear_value, REFIID iid, void **resource,
        struct vkd3d_linear_image_info *info);

/* Linear mip chains and arrays (amdgpu-wddm fork, engine ABI 1.11 QueryLinearImageLayouts and
 * CreateLinearPlacedResource2; rule V15). The same as the two functions above, but the image may have mip levels
 * and array layers, and layouts receives the VkSubresourceLayout of every subresource, layer-major then mip:
 * layouts[layer * desc->MipLevels + mip]. layout_count must be desc->MipLevels * desc->DepthOrArraySize, and
 * desc->MipLevels must not be 0; otherwise E_INVALIDARG. info->vk_format, create_flags and create_usage are those of
 * the image's VkImageCreateInfo. On failure info and the layouts are zero. */
struct vkd3d_linear_subresource_layout
{
    uint64_t offset;
    uint64_t size;
    uint64_t row_pitch;
    uint64_t array_pitch;
    uint64_t depth_pitch;
};

HRESULT vkd3d_query_linear_image_layouts(ID3D12Device *device, const D3D12_RESOURCE_DESC1 *desc,
        struct vkd3d_linear_image_info *info, uint32_t layout_count, struct vkd3d_linear_subresource_layout *layouts);
HRESULT vkd3d_create_linear_placed_resource_layouts(ID3D12Device *device, ID3D12Heap *heap, UINT64 heap_offset,
        const D3D12_RESOURCE_DESC1 *desc, D3D12_RESOURCE_STATES initial_state,
        const D3D12_CLEAR_VALUE *optimized_clear_value, REFIID iid, void **resource,
        struct vkd3d_linear_image_info *info, uint32_t layout_count, struct vkd3d_linear_subresource_layout *layouts);

/* The surface of the image that CreatePlacedResource1 of desc (no castable formats) on a CPU-visible borrowed heap
 * binds (amdgpu-wddm fork, engine ABI 1.12 QueryImageSurface; rule V16), from an image that is created unbound and
 * destroyed before the call returns. The caller sets surface->revision and surface->size, which must be the
 * contract's (E_INVALIDARG otherwise, nothing written); on every other failure the rest of *surface is zero.
 * E_INVALIDARG for a description outside V16 (a buffer, more than one sample, depth or stencil), E_NOTIMPL when the
 * ICD has no bc250GetImageSurface or gives no surface for the image. */
struct bc250_image_surface;
HRESULT vkd3d_query_image_surface(ID3D12Device *device, const D3D12_RESOURCE_DESC1 *desc,
        struct bc250_image_surface *surface);

/* Per-plane surface query for 1..BC250_SURFACE_MAX_PLANES contiguous colour planes (amdgpu-wddm fork, engine
 * ABI 1.14 QueryImagePlanes; supports planar YUV NV12/P010/P016 as well as single-plane formats). Caller sets
 * revision and size on every surfaces[0..capacity-1] entry. Returns S_OK when all planes fit, S_FALSE when
 * *plane_count exceeds capacity (capacity planes copied), E_INVALIDARG on bad arguments or unsupported shape,
 * and E_NOTIMPL when the hosted ICD does not report the image's planes. */
HRESULT vkd3d_query_image_planes(ID3D12Device *device, const D3D12_RESOURCE_DESC1 *desc,
        uint32_t capacity, uint32_t *plane_count, struct bc250_image_surface *surfaces);

/* Engine ABI 1.15 (BD-506): top-of-pipe/end-of-pipe timestamps, bundle timestamp replay, and
 * annotated ExecuteCommandLists carrying BC250_SUBMIT_MARKERS_STYPE in VkSubmitInfo2.pNext. */
#define BC250_SUBMIT_MARKERS_STYPE   0x42434839u
#define BC250_SUBMIT_MARKERS_VERSION 1u

struct bc250_submit_batched_marker
{
    void *rt_command_list;
    const uint32_t *completed_seq_low;
    uint32_t first_api_seq_high;
    uint32_t completed_seq_low_size;
};

struct bc250_submit_markers_info
{
    uint32_t sType;
    const void *pNext;
    uint32_t version;
    uint32_t size;
    uint32_t marker_log_type;
    uint32_t batched_marker_count;
    const struct bc250_submit_batched_marker *batched_markers;
    VkDeviceMemory history_memory;
    uint32_t *history_header_seq;
};

HRESULT vkd3d_command_list_write_timestamp(ID3D12GraphicsCommandList *command_list,
        ID3D12QueryHeap *query_heap, UINT32 index, bool top_of_pipe);
HRESULT vkd3d_command_list_execute_bundle_with_timestamps(ID3D12GraphicsCommandList *parent_list,
        ID3D12GraphicsCommandList *bundle_list, ID3D12QueryHeap *parent_query_heap, UINT32 base_slot);
HRESULT vkd3d_command_queue_execute_command_lists_with_markers(ID3D12CommandQueue *command_queue,
        UINT32 command_list_count, ID3D12CommandList * const *command_lists,
        const struct bc250_submit_markers_info *markers);

/* Inline queue submission timeline (amdgpu-wddm fork, engine ABI 1.16). */
HRESULT vkd3d_command_queue_get_submission_timeline(ID3D12CommandQueue *command_queue,
        VkSemaphore *out_semaphore, UINT64 *out_current_value);
HRESULT vkd3d_command_queue_query_submission_state(ID3D12CommandQueue *command_queue,
        UINT64 *out_last_submitted_value);

/* Linear Algebra matrix conversion (amdgpu-wddm fork, engine ABI 1.17). */
void vkd3d_device_get_linear_algebra_matrix_conversion_destination_info(ID3D12Device *device,
        void *desc);
HRESULT vkd3d_command_list_convert_linear_algebra_matrix(ID3D12GraphicsCommandList *command_list,
        const void *descs, UINT32 desc_count);

ULONG vkd3d_resource_decref(ID3D12Resource *resource);
ULONG vkd3d_resource_incref(ID3D12Resource *resource);

HRESULT vkd3d_serialize_root_signature(const D3D12_ROOT_SIGNATURE_DESC *desc,
        D3D_ROOT_SIGNATURE_VERSION version, ID3DBlob **blob, ID3DBlob **error_blob);
HRESULT vkd3d_create_root_signature_deserializer(const void *data, SIZE_T data_size,
        REFIID iid, void **deserializer);

VkFormat vkd3d_get_vk_format(DXGI_FORMAT format);

DXGI_FORMAT vkd3d_get_dxgi_format(VkFormat format);

HRESULT vkd3d_serialize_versioned_root_signature(const D3D12_VERSIONED_ROOT_SIGNATURE_DESC *desc,
        ID3DBlob **blob, ID3DBlob **error_blob);
HRESULT vkd3d_create_versioned_root_signature_deserializer(const void *data, SIZE_T data_size,
        REFIID iid, void **deserializer);
HRESULT vkd3d_create_versioned_root_signature_deserializer_for_subobject(const void *data, SIZE_T data_size,
        LPCWSTR subobject_name, REFIID iid, void **deserializer);

#ifdef __cplusplus
}
#endif  /* __cplusplus */

#endif  /* __VKD3D_H */
