struct DynRecord
{
    uint3 grid : SV_DispatchGrid;
};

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
}

[Shader("node")]
[NodeLaunch("broadcasting")]
[NodeMaxDispatchGrid(2, 1, 1)]
[NumThreads(1, 1, 1)]
void LaunchDyn(DispatchNodeInputRecord<DynRecord> rec, uint3 gid : SV_GroupID)
{
    InterlockedAdd(result[0], 1);
}
