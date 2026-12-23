// Copyright (c) 2026 D-Ogi
/* SPDX-License-Identifier: LGPL-2.1-or-later
 * Root descriptor accesses that need a buffer size (root_descriptor_size_query_test.c).
 *
 * u0 in space 1 is a root UAV for the results. A root descriptor is a GPU virtual address without a size.
 * - Default: GetDimensions on t0 (root SRV) and u1 (root UAV), compute shader.
 * - ARRAY: the same on unbounded arrays at t0 and u1, indexed dynamically. The runtime binds element 0
 *   of each array to the root descriptor.
 * - HALF: a native 16-bit structured access with a 6-byte stride on u1 (root UAV). A shader translator
 *   bounds such an access with the buffer size when the stride is not a multiple of the robustness
 *   size alignment.
 * - RAYGEN: GetDimensions on t0 and u1 in space 2, which a local root signature binds as root
 *   descriptors in the shader record.
 * - RAYGEN_AS: TraceRay on an acceleration structure at t2 in space 2, which a local root signature
 *   binds as a root SRV in the shader record. It has no size query; it shows that the shader record
 *   path also takes acceleration structures.
 *
 * Compiled with:
 *   dxc -Qstrip_reflect -Qstrip_debug -Vd -T cs_6_0 -E main [-D ARRAY] -Fo <out> root_descriptor_size_query.hlsl
 *   dxc -Qstrip_reflect -Qstrip_debug -Vd -T cs_6_2 -E main -enable-16bit-types -D HALF -Fo <out> root_descriptor_size_query.hlsl
 *   dxc -Qstrip_reflect -Qstrip_debug -Vd -T lib_6_3 -D RAYGEN|RAYGEN_AS -Fo <out> root_descriptor_size_query.hlsl
 *   fxc /nologo /T cs_5_1 /E main [/D ARRAY /enable_unbounded_descriptor_tables] /Fo <out> root_descriptor_size_query.hlsl
 * (dxc 1.8.2502.11 and fxc 10.0.26100.6584 of the Windows SDK 10.0.26100.0)
 */
RWByteAddressBuffer output : register(u0, space1);

#if defined(RAYGEN)

ByteAddressBuffer local_srv : register(t0, space2);
RWStructuredBuffer<uint2> local_uav : register(u1, space2);

[shader("raygeneration")]
void main_rgen()
{
    uint srv_size, uav_count, uav_stride;

    local_srv.GetDimensions(srv_size);
    local_uav.GetDimensions(uav_count, uav_stride);
    output.Store3(4, uint3(srv_size, uav_count, uav_stride));
}

#elif defined(RAYGEN_AS)

struct ray_payload
{
    uint hit;
};

RaytracingAccelerationStructure local_scene : register(t2, space2);

[shader("raygeneration")]
void main_rgen_as()
{
    ray_payload p;
    RayDesc ray;

    ray.Origin = float3(0.0, 0.0, 0.0);
    ray.Direction = float3(0.0, 0.0, 1.0);
    ray.TMin = 0.0;
    ray.TMax = 1.0;
    p.hit = 0;
    TraceRay(local_scene, RAY_FLAG_NONE, 0xff, 0, 1, 0, ray, p);
    output.Store(16, p.hit);
}

#elif defined(HALF)

RWStructuredBuffer<float16_t3> half_buffer : register(u1);

[numthreads(1, 1, 1)]
void main()
{
    uint index = output.Load(0);

    half_buffer[index] = half_buffer[index + 1] + (float16_t)1.0;
}

#else

#ifdef ARRAY
ByteAddressBuffer srv_buffers[] : register(t0);
RWStructuredBuffer<uint2> uav_buffers[] : register(u1);
#else
ByteAddressBuffer srv_buffer : register(t0);
RWStructuredBuffer<uint2> uav_buffer : register(u1);
#endif

[numthreads(1, 1, 1)]
void main()
{
    uint srv_size, uav_count, uav_stride;
#ifdef ARRAY
    uint index = output.Load(0);
    srv_buffers[index].GetDimensions(srv_size);
    uav_buffers[index].GetDimensions(uav_count, uav_stride);
#else
    srv_buffer.GetDimensions(srv_size);
    uav_buffer.GetDimensions(uav_count, uav_stride);
#endif
    output.Store3(4, uint3(srv_size, uav_count, uav_stride));
}

#endif
