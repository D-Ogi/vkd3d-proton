RWStructuredBuffer<uint> output : register(u0);

struct InputRecord
{
    uint3 grid : SV_DispatchGrid;
};

[Shader("node")]
[NodeLaunch("broadcasting")]
[NodeMaxDispatchGrid(1, 1, 1)]
[NumThreads(24, 1, 1)]
void ExactOne(DispatchNodeInputRecord<InputRecord> input, uint thread_index : SV_GroupIndex)
{
    InterlockedAdd(output[thread_index], 1u);
}
