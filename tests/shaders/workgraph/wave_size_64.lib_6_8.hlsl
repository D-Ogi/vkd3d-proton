RWStructuredBuffer<uint> outputBuffer : register(u0);

[Shader("node")]
[NodeLaunch("broadcasting")]
[NodeIsProgramEntry]
[NodeDispatchGrid(1, 1, 1)]
[NumThreads(64, 1, 1)]
[WaveSize(64)]
void Launch(uint tid : SV_GroupIndex)
{
    outputBuffer[2 * tid] = WaveGetLaneCount();
    outputBuffer[2 * tid + 1] = WaveActiveCountBits(true);
}
