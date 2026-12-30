RWStructuredBuffer<uint> out_uav : register(u0);

[Shader("node")]
[NodeLaunch("broadcasting")]
[NodeIsProgramEntry]
[NodeDispatchGrid(1024, 1, 1)]
[NumThreads(1, 1, 1)]
void EntryHugeEmpty([MaxRecords(1073741824)] EmptyNodeOutput EmptyLeaf)
{
    EmptyLeaf.GroupIncrementOutputCount(1);
}

[Shader("node")]
[NodeLaunch("thread")]
void EmptyLeaf()
{
    InterlockedAdd(out_uav[0], 1u);
}

[Shader("node")]
[NodeLaunch("broadcasting")]
[NodeIsProgramEntry]
[NodeDispatchGrid(64, 1, 1)]
[NumThreads(1, 1, 1)]
void EntrySharedEmpty([MaxRecords(65536)] EmptyNodeOutput EmptyA,
                      [MaxRecordsSharedWith(EmptyA)] EmptyNodeOutput EmptyB)
{
    EmptyA.GroupIncrementOutputCount(300);
    EmptyB.GroupIncrementOutputCount(700);
}

[Shader("node")]
[NodeLaunch("thread")]
void EmptyA()
{
    InterlockedAdd(out_uav[0], 1u);
}

[Shader("node")]
[NodeLaunch("thread")]
void EmptyB()
{
    InterlockedAdd(out_uav[1], 1u);
}
