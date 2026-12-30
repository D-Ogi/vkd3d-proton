struct Record
{
    uint val;
};

RWStructuredBuffer<uint> hits : register(u0);

[Shader("node")]
[NodeLaunch("broadcasting")]
[NodeIsProgramEntry]
[NodeDispatchGrid(1, 1, 1)]
[NumThreads(1, 1, 1)]
void Launch([MaxRecords(1)] [NodeID("Child")] NodeOutput<Record> child_out)
{
    ThreadNodeOutputRecords<Record> r = child_out.GetThreadNodeOutputRecords(1);
    r.Get().val = 42;
    r.OutputComplete();
}

[Shader("node")]
[NodeLaunch("broadcasting")]
[NodeDispatchGrid(1, 1, 1)]
[NumThreads(1, 1, 1)]
void Child(DispatchNodeInputRecord<Record> r)
{
    InterlockedAdd(hits[0], r.Get().val);
}

[Shader("node")]
[NodeLaunch("broadcasting")]
[NodeDispatchGrid(1, 1, 1)]
[NumThreads(1, 1, 1)]
void Reader(DispatchNodeInputRecord<Record> r)
{
    InterlockedAdd(hits[1], r.Get().val);
}

[Shader("node")]
[NodeLaunch("broadcasting")]
[NodeShareInputOf("Child")]
[NodeDispatchGrid(1, 1, 1)]
[NumThreads(1, 1, 1)]
void Tap(DispatchNodeInputRecord<Record> r)
{
    InterlockedAdd(hits[2], r.Get().val);
}
