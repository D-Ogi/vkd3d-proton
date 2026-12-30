struct SmallRec
{
    uint val;
};

struct WideRec
{
    uint a;
    uint b;
};

RWStructuredBuffer<uint> hits : register(u0);

[Shader("node")]
[NodeLaunch("broadcasting")]
[NodeIsProgramEntry]
[NodeMaxRecursionDepth(1)]
[NodeDispatchGrid(1, 1, 1)]
[NumThreads(1, 1, 1)]
void RecOwner(DispatchNodeInputRecord<SmallRec> r,
        [MaxRecords(1)] [NodeID("RecOwner")] NodeOutput<SmallRec> self_out)
{
    InterlockedAdd(hits[0], r.Get().val);
    if (GetRemainingRecursionLevels() > 0)
    {
        ThreadNodeOutputRecords<SmallRec> out_rec = self_out.GetThreadNodeOutputRecords(1);
        out_rec.Get().val = r.Get().val;
        out_rec.OutputComplete();
    }
}

[Shader("node")]
[NodeLaunch("broadcasting")]
[NodeShareInputOf("RecOwner")]
[NodeDispatchGrid(1, 1, 1)]
[NumThreads(1, 1, 1)]
void RecReader(DispatchNodeInputRecord<SmallRec> r)
{
    InterlockedAdd(hits[1], r.Get().val);
}

[Shader("node")]
[NodeLaunch("broadcasting")]
[NodeDispatchGrid(1, 1, 1)]
[NumThreads(1, 1, 1)]
void PlainOwner(DispatchNodeInputRecord<SmallRec> r)
{
    InterlockedAdd(hits[2], r.Get().val);
}

[Shader("node")]
[NodeLaunch("broadcasting")]
[NodeDispatchGrid(1, 1, 1)]
[NumThreads(1, 1, 1)]
void WideReader(DispatchNodeInputRecord<WideRec> r)
{
    InterlockedAdd(hits[3], r.Get().a + r.Get().b);
}
