struct Record
{
    uint grid : SV_DispatchGrid;
};

RWStructuredBuffer<uint> hits : register(u0);

[Shader("node")]
[NodeLaunch("broadcasting")]
[NodeIsProgramEntry]
[NodeDispatchGrid(1, 1, 1)]
[NumThreads(1, 1, 1)]
void Launch([MaxRecords(1)] [NodeID("Owner")] NodeOutput<Record> owner_out,
        [MaxRecords(1)] [NodeID("Dynamic")] NodeOutput<Record> dynamic_out)
{
    ThreadNodeOutputRecords<Record> a = owner_out.GetThreadNodeOutputRecords(1);
    a.Get().grid = 7;
    a.OutputComplete();

    ThreadNodeOutputRecords<Record> b = dynamic_out.GetThreadNodeOutputRecords(1);
    b.Get().grid = 1;
    b.OutputComplete();
}

[Shader("node")]
[NodeLaunch("broadcasting")]
[NodeDispatchGrid(1, 1, 1)]
[NumThreads(1, 1, 1)]
void Owner(DispatchNodeInputRecord<Record> r)
{
    InterlockedAdd(hits[0], r.Get().grid);
}

[Shader("node")]
[NodeLaunch("broadcasting")]
[NodeShareInputOf("Owner")]
[NodeMaxDispatchGrid(7, 1, 1)]
[NumThreads(1, 1, 1)]
void Tap(DispatchNodeInputRecord<Record> r)
{
    InterlockedAdd(hits[1], 1);
}

[Shader("node")]
[NodeLaunch("broadcasting")]
[NodeMaxDispatchGrid(7, 1, 1)]
[NumThreads(1, 1, 1)]
void Dynamic(DispatchNodeInputRecord<Record> r)
{
    InterlockedAdd(hits[2], 1);
}
