struct SimpleRec
{
    uint v;
};

RWStructuredBuffer<uint> out_uav : register(u0);

[Shader("node")]
[NodeLaunch("broadcasting")]
[NodeIsProgramEntry]
[NodeDispatchGrid(1, 1, 1)]
[NumThreads(1, 1, 1)]
void DivBroadcast(DispatchNodeInputRecord<SimpleRec> r, [MaxRecords(1)] NodeOutput<SimpleRec> FastLeaf)
{
    InterlockedAdd(out_uav[0], r.Get().v);
    GroupNodeOutputRecords<SimpleRec> o = FastLeaf.GetGroupNodeOutputRecords(1);
    o[0].v = r.Get().v;
    o.OutputComplete();
}

[Shader("node")]
[NodeLaunch("thread")]
void FastLeaf(ThreadNodeInputRecord<SimpleRec> r)
{
    InterlockedAdd(out_uav[1], r.Get().v);
}
