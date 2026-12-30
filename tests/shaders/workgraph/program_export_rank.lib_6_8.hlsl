RWStructuredBuffer<uint> result : register(u0);

[Shader("node")]
[NodeID("Launch")]
[NodeIsProgramEntry]
[NodeLaunch("broadcasting")]
[NodeDispatchGrid(1, 1, 1)]
[NumThreads(1, 1, 1)]
void Alpha(uint3 gid : SV_GroupID)
{
    InterlockedAdd(result[0], 1);
}

[Shader("node")]
[NodeID("Launch")]
[NodeIsProgramEntry]
[NodeLaunch("broadcasting")]
[NodeDispatchGrid(1, 1, 1)]
[NumThreads(1, 1, 1)]
void Zeta(uint3 gid : SV_GroupID)
{
    InterlockedAdd(result[0], 2);
}
