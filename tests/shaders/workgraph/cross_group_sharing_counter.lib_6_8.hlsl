RWStructuredBuffer<uint> result : register(u0);

struct [NodeTrackRWInputSharing] SharedPayloadFixed
{
    uint value;
};

struct [NodeTrackRWInputSharing] SharedPayloadField
{
    uint value : SV_DispatchGrid;
};

[Shader("node")]
[NodeIsProgramEntry]
[NodeLaunch("thread")]
void ProducerFixed([MaxRecords(1)] NodeOutput<SharedPayloadFixed> LaunchFixed)
{
    ThreadNodeOutputRecords<SharedPayloadFixed> records = LaunchFixed.GetThreadNodeOutputRecords(1);
    records.Get().value = 0;
    records.OutputComplete();
}

[Shader("node")]
[NodeLaunch("broadcasting")]
[NodeDispatchGrid(4, 1, 1)]
[NumThreads(1, 1, 1)]
void LaunchFixed(globallycoherent RWDispatchNodeInputRecord<SharedPayloadFixed> payload)
{
    InterlockedAdd(result[1], 1);
    Barrier(payload, DEVICE_SCOPE | GROUP_SYNC);
    if (payload.FinishedCrossGroupSharing())
        InterlockedAdd(result[0], 1);
}

[Shader("node")]
[NodeIsProgramEntry]
[NodeLaunch("thread")]
void ProducerField([MaxRecords(1)] NodeOutput<SharedPayloadField> LaunchField)
{
    ThreadNodeOutputRecords<SharedPayloadField> records = LaunchField.GetThreadNodeOutputRecords(1);
    records.Get().value = 0;
    records.OutputComplete();
}

[Shader("node")]
[NodeLaunch("broadcasting")]
[NodeDispatchGrid(4, 1, 1)]
[NumThreads(1, 1, 1)]
void LaunchField(globallycoherent RWDispatchNodeInputRecord<SharedPayloadField> payload)
{
    InterlockedAdd(result[1], 1);
    Barrier(payload, DEVICE_SCOPE | GROUP_SYNC);
    if (payload.FinishedCrossGroupSharing())
        InterlockedAdd(result[0], 1);
}

[Shader("node")]
[NodeIsProgramEntry]
[NodeLaunch("thread")]
void ProducerBig([MaxRecords(1)] NodeOutput<SharedPayloadFixed> LaunchBig)
{
    ThreadNodeOutputRecords<SharedPayloadFixed> records = LaunchBig.GetThreadNodeOutputRecords(1);
    records.Get().value = 0;
    records.OutputComplete();
}

[Shader("node")]
[NodeLaunch("broadcasting")]
[NodeDispatchGrid(256, 256, 1)]
[NumThreads(1, 1, 1)]
void LaunchBig(globallycoherent RWDispatchNodeInputRecord<SharedPayloadFixed> payload)
{
    InterlockedAdd(result[1], 1);
    Barrier(payload, DEVICE_SCOPE | GROUP_SYNC);
    if (payload.FinishedCrossGroupSharing())
        InterlockedAdd(result[0], 1);
}

[Shader("node")]
[NodeIsProgramEntry]
[NodeLaunch("thread")]
void ProducerBigField([MaxRecords(1)] NodeOutput<SharedPayloadField> LaunchBigField)
{
    ThreadNodeOutputRecords<SharedPayloadField> records = LaunchBigField.GetThreadNodeOutputRecords(1);
    records.Get().value = 0;
    records.OutputComplete();
}

[Shader("node")]
[NodeLaunch("broadcasting")]
[NodeDispatchGrid(256, 256, 1)]
[NumThreads(1, 1, 1)]
void LaunchBigField(globallycoherent RWDispatchNodeInputRecord<SharedPayloadField> payload)
{
    InterlockedAdd(result[1], 1);
    Barrier(payload, DEVICE_SCOPE | GROUP_SYNC);
    if (payload.FinishedCrossGroupSharing())
        InterlockedAdd(result[0], 1);
}
