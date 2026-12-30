struct DepthRec
{
    uint val;
};

struct SmallRec
{
    uint v;
};

RWStructuredBuffer<uint> out_uav : register(u0);

[Shader("node")]
[NodeLaunch("broadcasting")]
[NodeIsProgramEntry]
[NodeDispatchGrid(1, 1, 1)]
[NodeMaxRecursionDepth(31)]
[NumThreads(1, 1, 1)]
void Rec31(DispatchNodeInputRecord<DepthRec> inp,
           [MaxRecords(1)] NodeOutput<DepthRec> Rec31)
{
    InterlockedAdd(out_uav[0], 1u);
    if (GetRemainingRecursionLevels() > 0)
    {
        GroupNodeOutputRecords<DepthRec> r = Rec31.GetGroupNodeOutputRecords(1);
        r[0].val = inp.Get().val + 1u;
        r.OutputComplete();
    }
}

[Shader("node")]
[NodeLaunch("broadcasting")]
[NodeIsProgramEntry]
[NodeDispatchGrid(1, 1, 1)]
[NumThreads(1, 1, 1)]
void SharedProd([MaxRecords(40)] NodeOutput<SmallRec> CoalOwner,
                [MaxRecordsSharedWith(CoalOwner)] EmptyNodeOutput EmptySide)
{
    GroupNodeOutputRecords<SmallRec> r = CoalOwner.GetGroupNodeOutputRecords(37);
    for (uint i = 0; i < 37; i++)
        r[i].v = i + 1u;
    r.OutputComplete();
    EmptySide.GroupIncrementOutputCount(3);
}

[Shader("node")]
[NodeLaunch("coalescing")]
[NumThreads(16, 1, 1)]
void CoalOwner([MaxRecords(16)] GroupNodeInputRecords<SmallRec> recs, uint tid : SV_GroupIndex)
{
    if (tid == 0 && recs.Count() == 5u)
        InterlockedAdd(out_uav[4], 1u);
    if (tid < recs.Count())
        InterlockedAdd(out_uav[1], recs[tid].v);
}

[Shader("node")]
[NodeLaunch("thread")]
[NodeShareInputOf("CoalOwner")]
void SharedTap(ThreadNodeInputRecord<SmallRec> r)
{
    InterlockedAdd(out_uav[2], r.Get().v);
}

[Shader("node")]
[NodeLaunch("thread")]
void EmptySide()
{
    InterlockedAdd(out_uav[3], 1u);
}

[Shader("node")]
[NodeLaunch("thread")]
[NodeIsProgramEntry]
void Stride5Entry(ThreadNodeInputRecord<SmallRec> r)
{
    InterlockedAdd(out_uav[5], r.Get().v);
}
