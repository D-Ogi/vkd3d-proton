struct [NodeTrackRWInputSharing] BroadRec
{
    uint3 grid : SV_DispatchGrid;
    uint tag;
};

struct LeafRec
{
    uint data[16];
};

RWStructuredBuffer<uint> out_uav : register(u0);

[Shader("node")]
[NodeLaunch("broadcasting")]
[NodeIsProgramEntry]
[NodeDispatchGrid(1, 1, 1)]
[NumThreads(1, 1, 1)]
void Entry([MaxRecords(2)] NodeOutput<BroadRec> Broad)
{
    GroupNodeOutputRecords<BroadRec> recs = Broad.GetGroupNodeOutputRecords(2);
    recs[0].grid = uint3(0, 4, 1);
    recs[0].tag = 0xbadu;
    recs[1].grid = uint3(65535, 4, 1);
    recs[1].tag = 1u;
    recs.OutputComplete();
}

[Shader("node")]
[NodeLaunch("broadcasting")]
[NodeMaxDispatchGrid(65535, 4, 1)]
[NumThreads(1, 1, 1)]
void Broad(RWDispatchNodeInputRecord<BroadRec> inp,
           [MaxRecords(1)] NodeOutput<LeafRec> Sink)
{
    if (inp.Get().tag == 0xbadu)
    {
        InterlockedAdd(out_uav[3], 1u);
        return;
    }

    InterlockedAdd(out_uav[0], 1u);

    GroupNodeOutputRecords<LeafRec> r = Sink.GetGroupNodeOutputRecords(1);
    r[0].data[0] = 1u;
    for (uint i = 1; i < 16; i++)
        r[0].data[i] = 0u;
    r.OutputComplete();

    if (inp.FinishedCrossGroupSharing())
        InterlockedAdd(out_uav[1], 1u);
}

[Shader("node")]
[NodeLaunch("coalescing")]
[NumThreads(64, 1, 1)]
void Sink([MaxRecords(64)] GroupNodeInputRecords<LeafRec> recs, uint tid : SV_GroupIndex)
{
    if (tid < recs.Count())
        InterlockedAdd(out_uav[2], recs[tid].data[0]);
}
