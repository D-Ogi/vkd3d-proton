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
void Launch(DispatchNodeInputRecord<Record> r)
{
    InterlockedAdd(hits[0], r.Get().val);
}

[Shader("node")]
[NodeLaunch("broadcasting")]
[NodeShareInputOf("Launch")]
[NodeDispatchGrid(1, 1, 1)]
[NumThreads(1, 1, 1)]
void Tap(DispatchNodeInputRecord<Record> r)
{
    InterlockedAdd(hits[1], r.Get().val);
}
