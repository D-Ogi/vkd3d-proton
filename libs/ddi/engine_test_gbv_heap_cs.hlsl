// Copyright (c) 2026 D-Ogi
/* SPDX-License-Identifier: LGPL-2.1-or-later
 * SM 6.6 compute shader combining an unbounded descriptor table in the D3D12
 * OS-reserved register space 0xFFFFFFFF (D3D12_OS_RESERVED_REGISTER_SPACE_VALUES_END,
 * used by Debug Layer GBV) with an SM 6.6 ResourceDescriptorHeap lookup.
 *
 * Compiled with:
 *   dxc -Qstrip_reflect -Qstrip_debug -Vd -T cs_6_6 -E main -Fo sm66_gbv_heap.dxil engine_test_gbv_heap_cs.hlsl
 */
ByteAddressBuffer GbvTable[] : register(t0, space4294967295);
RWByteAddressBuffer Out : register(u0, space0);

[numthreads(1, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    ByteAddressBuffer HeapBuf = ResourceDescriptorHeap[tid.x];
    uint a = GbvTable[0].Load(0);
    uint b = HeapBuf.Load(0);
    Out.Store(0, a + b);
}
