RWStructuredBuffer<uint> output : register(u0);

struct InputRecord
{
    uint3 grid : SV_DispatchGrid;
};

struct ChildRecord
{
    uint3 grid : SV_DispatchGrid;
    uint offset;
};

[Shader("node")]
[NodeLaunch("broadcasting")]
[NodeMaxDispatchGrid(1, 1, 1)]
[NumThreads(8, 1, 1)]
void ExactEntry(DispatchNodeInputRecord<InputRecord> input,
        uint thread_index : SV_GroupIndex,
        [MaxRecords(8)] [NodeID("ExactChild")] NodeOutput<ChildRecord> child)
{
    ThreadNodeOutputRecords<ChildRecord> record = child.GetThreadNodeOutputRecords(1);
    record.Get().grid = uint3(1, 1, 1);
    record.Get().offset = 8u * thread_index;
    record.OutputComplete();
    InterlockedAdd(output[64u + thread_index], 1u);
}

[Shader("node")]
[NodeLaunch("broadcasting")]
[NodeMaxDispatchGrid(1, 1, 1)]
[NumThreads(8, 1, 1)]
void ExactChild(DispatchNodeInputRecord<ChildRecord> input, uint thread_index : SV_GroupIndex)
{
    InterlockedAdd(output[input.Get().offset + thread_index], 1u);
}
