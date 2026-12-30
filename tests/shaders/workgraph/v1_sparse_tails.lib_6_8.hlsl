struct Rec16
{
    uint id;
    uint pad[3];
};

struct BroadRec
{
    uint3 grid : SV_DispatchGrid;
    uint tag;
};

struct LeafRec
{
    uint val;
    uint pad[15];
};

struct ProdCfg
{
    uint zero_count;
    uint has_valid;
};

RWStructuredBuffer<uint> out_uav : register(u0);

[Shader("node")]
[NodeLaunch("thread")]
[NodeIsProgramEntry]
void EntryEmpty()
{
    InterlockedAdd(out_uav[0], 1u);
}

[Shader("node")]
[NodeLaunch("coalescing")]
[NodeIsProgramEntry]
[NumThreads(64, 1, 1)]
void EntryStage([MaxRecords(64)] GroupNodeInputRecords<Rec16> recs, uint tid : SV_GroupIndex)
{
    if (tid < recs.Count())
    {
        InterlockedAdd(out_uav[1], 1u);
        InterlockedAdd(out_uav[2], recs[tid].id);
    }
}

[Shader("node")]
[NodeLaunch("broadcasting")]
[NodeIsProgramEntry]
[NodeMaxDispatchGrid(65535, 16, 1)]
[NumThreads(1, 1, 1)]
void EntryBroadL0(DispatchNodeInputRecord<BroadRec> inp,
                  [MaxRecords(1)] NodeOutput<LeafRec> LeafL0)
{
    BroadRec r = inp.Get();
    if (r.tag == 0xbadu)
    {
        InterlockedAdd(out_uav[3], 1u);
        return;
    }

    InterlockedAdd(out_uav[4], 1u);

    GroupNodeOutputRecords<LeafRec> o = LeafL0.GetGroupNodeOutputRecords(1);
    o[0].val = r.tag;
    for (uint i = 0; i < 15; i++)
        o[0].pad[i] = 0u;
    o.OutputComplete();
}

[Shader("node")]
[NodeLaunch("coalescing")]
[NumThreads(64, 1, 1)]
void LeafL0([MaxRecords(64)] GroupNodeInputRecords<LeafRec> recs, uint tid : SV_GroupIndex)
{
    if (tid < recs.Count())
        InterlockedAdd(out_uav[5], recs[tid].val);
}

[Shader("node")]
[NodeLaunch("broadcasting")]
[NodeIsProgramEntry]
[NodeDispatchGrid(64, 1, 1)]
[NumThreads(1, 1, 1)]
void EntryProdL1(DispatchNodeInputRecord<ProdCfg> cfg_in,
                 uint3 gid : SV_DispatchThreadID,
                 [MaxRecords(256)] NodeOutput<BroadRec> BroadL1)
{
    ProdCfg cfg = cfg_in.Get();
    uint total = cfg.zero_count + (cfg.has_valid != 0u ? 1u : 0u);
    uint base = gid.x * 250u;
    uint count = (base < total) ? min(250u, total - base) : 0u;
    GroupNodeOutputRecords<BroadRec> recs = BroadL1.GetGroupNodeOutputRecords(count);
    for (uint i = 0; i < count; i++)
    {
        uint idx = base + i;
        if (cfg.has_valid != 0u && idx == cfg.zero_count)
        {
            recs[i].grid = uint3(4, 2, 1);
            recs[i].tag = 9u;
        }
        else
        {
            uint pat = idx & 3u;
            if (pat == 0u)
                recs[i].grid = uint3(0, 0, 0);
            else if (pat == 1u)
                recs[i].grid = uint3(0, 1, 1);
            else if (pat == 2u)
                recs[i].grid = uint3(1, 0, 1);
            else
                recs[i].grid = uint3(1, 1, 0);
            recs[i].tag = 0xbadu;
        }
    }
    recs.OutputComplete();
}

[Shader("node")]
[NodeLaunch("broadcasting")]
[NodeMaxDispatchGrid(65535, 256, 1)]
[NumThreads(1, 1, 1)]
void BroadL1(DispatchNodeInputRecord<BroadRec> inp,
             [MaxRecords(1)] NodeOutput<LeafRec> LeafL1)
{
    BroadRec r = inp.Get();
    if (r.tag == 0xbadu)
    {
        InterlockedAdd(out_uav[6], 1u);
        return;
    }

    InterlockedAdd(out_uav[7], 1u);

    GroupNodeOutputRecords<LeafRec> o = LeafL1.GetGroupNodeOutputRecords(1);
    o[0].val = r.tag;
    for (uint i = 0; i < 15; i++)
        o[0].pad[i] = 0u;
    o.OutputComplete();
}

[Shader("node")]
[NodeLaunch("coalescing")]
[NumThreads(64, 1, 1)]
void LeafL1([MaxRecords(64)] GroupNodeInputRecords<LeafRec> recs, uint tid : SV_GroupIndex)
{
    if (tid < recs.Count())
        InterlockedAdd(out_uav[8], recs[tid].val);
}
