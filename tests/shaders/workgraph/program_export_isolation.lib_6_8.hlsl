#ifndef ISOLATION_MARKER
#error ISOLATION_MARKER must be defined for this shader fixture.
#endif

RWStructuredBuffer<uint> result : register(u0);

[Shader("node")]
[NodeIsProgramEntry]
[NodeLaunch("broadcasting")]
[NodeDispatchGrid(2, 1, 1)]
[NumThreads(1, 1, 1)]
void Launch(uint3 gid : SV_GroupID)
{
    InterlockedAdd(result[0], 1);
    InterlockedOr(result[1], 1u << gid.x);
    InterlockedAdd(result[2], ISOLATION_MARKER);
}
