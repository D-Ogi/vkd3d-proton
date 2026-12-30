RWStructuredBuffer<uint> result : register(u0);

[Shader("node")]
[NodeLaunch("thread")]
[NodeIsProgramEntry]
void Launch(
    [MaxRecords(1)] [NodeID("Child")] [NodeArraySize(4)] [AllowSparseNodes] EmptyNodeOutputArray children,
    [MaxRecords(1)] [NodeID("Large", 5)] [NodeArraySize(66)] [AllowSparseNodes] EmptyNodeOutputArray bounded,
    [MaxRecords(1)] [NodeID("Large", 5)] [UnboundedSparseNodes] EmptyNodeOutputArray dynamic,
    [MaxRecords(1)] [NodeID("Missing")] [AllowSparseNodes] EmptyNodeOutput absent,
    [MaxRecords(1)] [NodeID("Child", 3)] EmptyNodeOutput present,
    [MaxRecords(1)] [NodeID("None", 2)] [UnboundedSparseNodes] EmptyNodeOutputArray empty,
    [MaxRecords(1)] [NodeID("Large", 5)] [NodeArraySize(32)] [AllowSparseNodes] EmptyNodeOutputArray small)
{
    uint mask = 0;
    [unroll] for (uint j = 0; j < 4; ++j)
        mask |= uint(children[j].IsValid()) << j;
    result[0] = mask;
    result[1] = uint(absent.IsValid()) | (uint(present.IsValid()) << 1)
              | (uint(empty[0].IsValid()) << 2) | (uint(empty[0xffffffff].IsValid()) << 3)
              | (uint(dynamic[66].IsValid()) << 4) | (uint(dynamic[0xffffffff].IsValid()) << 5)
              | (uint(dynamic[67].IsValid()) << 6);
    uint3 b = 0, u = 0;
    uint s = 0;
    [loop] for (uint i = 0; i < 66; ++i)
    {
        uint bit = 1u << (i & 31);
        if (bounded[i].IsValid()) b[i >> 5] |= bit;
        if (dynamic[i].IsValid()) u[i >> 5] |= bit;
        if (i < 32)
            if (small[i].IsValid()) s |= bit;
    }
    result[2] = b.x;
    result[3] = b.y;
    result[4] = b.z;
    result[5] = u.x;
    result[6] = u.y;
    result[7] = u.z;
    result[8] = s;
}

#define CHILD(name, index, function) \
    [Shader("node")] [NodeLaunch("thread")] [NodeID(name, index)] \
    void function() { result[15] = 0xbad; }

CHILD("Child", 1, Child1)
CHILD("Child", 3, Child3)
CHILD("Large", 5, Large5)
CHILD("Large", 36, Large36)
CHILD("Large", 37, Large37)
CHILD("Large", 68, Large68)
CHILD("Large", 69, Large69)
CHILD("Large", 70, Large70)
