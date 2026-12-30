struct Rec256
{
    uint id;
    uint tag;
    uint pad[62];
};

struct Rec16
{
    uint id;
    uint pad[3];
};

RWStructuredBuffer<uint> out_uav : register(u0);

[Shader("node")]
[NodeLaunch("coalescing")]
[NodeIsProgramEntry]
[NumThreads(64, 1, 1)]
void Entry256([MaxRecords(64)] GroupNodeInputRecords<Rec256> recs, uint tid : SV_GroupIndex)
{
    if (tid < recs.Count())
    {
        InterlockedAdd(out_uav[0], 1u);
        InterlockedAdd(out_uav[1], recs[tid].id + recs[tid].tag);
    }
}

[Shader("node")]
[NodeLaunch("coalescing")]
[NodeIsProgramEntry]
[NumThreads(64, 1, 1)]
void Entry16([MaxRecords(64)] GroupNodeInputRecords<Rec16> recs, uint tid : SV_GroupIndex)
{
    if (tid < recs.Count())
    {
        InterlockedAdd(out_uav[2], 1u);
        InterlockedAdd(out_uav[3], recs[tid].id);
    }
}
