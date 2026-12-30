struct Rec
{
    uint idx;
};

RWStructuredBuffer<uint> result : register(u0);

[Shader("node")]
[NodeIsProgramEntry]
[NodeLaunch("thread")]
void ThreadEmpty()
{
    InterlockedAdd(result[0], 1);
}

[Shader("node")]
[NodeIsProgramEntry]
[NodeLaunch("thread")]
void ThreadRec(ThreadNodeInputRecord<Rec> input)
{
    InterlockedAdd(result[0], 1);
    InterlockedAdd(result[1], input.Get().idx);
}

[Shader("node")]
[NodeIsProgramEntry]
[NodeLaunch("coalescing")]
[NumThreads(4, 1, 1)]
void CoalesceEmpty([MaxRecords(4)] EmptyNodeInput input, uint tid : SV_GroupIndex)
{
    if (tid < input.Count())
        InterlockedAdd(result[0], 1);
}

[Shader("node")]
[NodeIsProgramEntry]
[NodeLaunch("coalescing")]
[NumThreads(4, 1, 1)]
void CoalesceRec([MaxRecords(4)] GroupNodeInputRecords<Rec> input, uint tid : SV_GroupIndex)
{
    if (tid < input.Count())
    {
        InterlockedAdd(result[0], 1);
        InterlockedAdd(result[1], input.Get(tid).idx);
    }
}
