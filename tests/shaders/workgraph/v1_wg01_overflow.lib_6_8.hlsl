struct Rec128
{
    uint val[32];
};

RWStructuredBuffer<uint> out_uav : register(u0);

[Shader("node")]
[NodeLaunch("broadcasting")]
[NodeIsProgramEntry]
[NodeDispatchGrid(4097, 1, 1)]
[NumThreads(1, 1, 1)]
void Producer(uint3 gid : SV_GroupID, [MaxRecords(256)] NodeOutput<Rec128> Consumer)
{
    GroupNodeOutputRecords<Rec128> recs = Consumer.GetGroupNodeOutputRecords(256);
    for (uint i = 0; i < 256; i++)
    {
        recs[i].val[0] = 1u;
        recs[i].val[1] = (gid.x & 0xffu) + i;
        for (uint k = 2; k < 32; k++)
            recs[i].val[k] = 0u;
    }
    recs.OutputComplete();
    InterlockedAdd(out_uav[2], 1u);
}

[Shader("node")]
[NodeLaunch("coalescing")]
[NumThreads(64, 1, 1)]
void Consumer([MaxRecords(64)] GroupNodeInputRecords<Rec128> recs, uint tid : SV_GroupIndex)
{
    if (tid < recs.Count())
    {
        InterlockedAdd(out_uav[0], recs[tid].val[0]);
        InterlockedAdd(out_uav[1], recs[tid].val[1]);
    }
}
