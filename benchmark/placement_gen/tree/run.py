# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tree-study timer: per cell, the placement-verdict legs of one paged d128 GQA causal prefill graph, S12 paired-clock ABBA.

Legs
  auto   default dispatch (heur A + FALLBACK, FROST eligible): what develop runs
  frost  FROST's own first plan (heur OPENSOURCE): what a LEAD verdict runs
  be0/1  i-th backend plan with every FROST engine deselected: what a TRAIL verdict runs
Timing (S12): build every leg, then time them in order L1..Ln, Ln..L1. Each attempt warms ~0.3 s of back-to-back replays (synced
per replay), then 20 timed CUDA-graph replays of CALLS executes each, reading the NVML SM clock after each replay. Paired-clock
clause: an attempt whose min clock is more than 3% below the cell's median attempt min clock is re-timed (up to 2 more times;
all attempts kept). Facts are read off the built graph (graph_analyzer) with the cell's class key and verdict.
Usage: run.py <cells.json> <out.jsonl> <shard> <nshards>   (resumable; one JSON line per cell)
"""

import gc, json, os, sys, time
from statistics import median

import torch
import cudnn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cells as C

CALLS = 10
LEGS = ("auto", "frost", "be0", "be1")
UID = dict(q=1, k=2, v=3, o=4, q_off=5, o_off=6, seq_q=7, seq_kv=8, k_tab=9, v_tab=10)
DT = {"bf16": (torch.bfloat16, cudnn.data_type.BFLOAT16), "f16": (torch.float16, cudnn.data_type.HALF)}


class Cell:
    """Device buffers for one cell, shared by every leg (same data, same live lengths)."""

    def __init__(self, c):
        self.c = c
        tdt, _ = DT[c["dtype"]]
        q_lens, kv_lens = C.live_lens(c)
        self.q_lens, self.kv_lens = q_lens, kv_lens
        self.B, self.SQ, self.SKV, self.total, self.override = C.declared(c)
        b, hq, hkv, d, ps = c["b"], c["h_kv"] * c["g"], c["h_kv"], 128, c["page"]
        self.hq = hq
        thd = c["qlay"] == "thd"
        g = torch.Generator(device="cuda").manual_seed(0)
        rows = sum(q_lens) if thd else b * c["s_q"]
        shape_q = (rows, hq, d) if thd else (b, c["s_q"], hq, d)
        self.q = torch.randn(*shape_q, device="cuda", dtype=tdt, generator=g) * 0.1
        self.o = torch.empty(*shape_q, device="cuda", dtype=tdt)
        if not thd:
            self.q, self.o = self.q.transpose(1, 2), self.o.transpose(1, 2)
        pages = [-(-n // ps) for n in kv_lens]
        total_pages = sum(pages)
        shape = (total_pages, hkv, ps, d) if c["pool"] == "hnd" else (total_pages, ps, hkv, d)
        k = torch.randn(*shape, device="cuda", dtype=tdt, generator=g) * 0.1
        v = torch.randn(*shape, device="cuda", dtype=tdt, generator=g) * 0.1
        self.k, self.v = (k, v) if c["pool"] == "hnd" else (k.permute(0, 2, 1, 3), v.permute(0, 2, 1, 3))
        perm = torch.randperm(total_pages, generator=torch.Generator().manual_seed(1)).to(torch.int32)
        per_seq = -(-self.SKV // ps)
        table = torch.zeros(self.B, 1, per_seq, 1, dtype=torch.int32)  # declared batch; a bounded execute overrides it to the live b
        self.per_seq = per_seq
        s = 0
        for i, n in enumerate(pages):
            table[i, 0, :n, 0] = perm[s : s + n]
            s += n
        self.table = table.cuda()
        seq_kv = torch.zeros(self.B, 1, 1, 1, dtype=torch.int32)  # declared batch; a bounded execute overrides it to the live b
        seq_kv[:b, 0, 0, 0] = torch.tensor(kv_lens, dtype=torch.int32)
        self.seq_kv = seq_kv.cuda()
        self.seq_q = torch.tensor(q_lens, dtype=torch.int32).view(b, 1, 1, 1).cuda()
        tok = [0]
        for n in q_lens:
            tok.append(tok[-1] + n)
        # element offsets: int32 overflows past 2**31 (tok * h_q * d), which reads out of bounds rather than failing
        self.off_dt = torch.int64 if tok[-1] * hq * d >= 2**31 else torch.int32
        self.q_off = (torch.tensor(tok, dtype=torch.int64) * hq * d).to(self.off_dt).view(b + 1, 1, 1, 1).cuda() if thd else None
        self.o_off = self.q_off

    def graph(self, leg):
        c, b, hq, d = self.c, self.c["b"], self.hq, 128
        _, cdt = DT[c["dtype"]]
        thd = c["qlay"] == "thd"
        kw = dict(io_data_type=cdt, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
        if self.override:
            kw["is_override_shape_enabled"] = True
        g = cudnn.pygraph(**kw)
        B, SQ = (self.B, self.SQ)
        q_stride = [SQ * hq * d, d, hq * d, 1]
        Q = g.tensor(name="q", dim=[B, hq, SQ, d], stride=q_stride, data_type=cdt).set_uid(UID["q"])
        K = g.tensor_like(self.k).set_uid(UID["k"])
        V = g.tensor_like(self.v).set_uid(UID["v"])
        seq_q = g.tensor(name="seq_q", dim=[b, 1, 1, 1] if not self.override else [B, 1, 1, 1], stride=[1, 1, 1, 1], data_type=cudnn.data_type.INT32).set_uid(
            UID["seq_q"]
        )
        seq_kv = g.tensor_like(self.seq_kv).set_uid(UID["seq_kv"])
        k_tab = g.tensor_like(self.table).set_uid(UID["k_tab"])
        v_tab = g.tensor_like(self.table.clone()).set_uid(UID["v_tab"])
        if thd:
            odt = cudnn.data_type.INT64 if self.off_dt == torch.int64 else cudnn.data_type.INT32
            q_off = g.tensor(name="q_off", dim=[B + 1, 1, 1, 1], stride=[1, 1, 1, 1], data_type=odt).set_uid(UID["q_off"])
            o_off = g.tensor(name="o_off", dim=[B + 1, 1, 1, 1], stride=[1, 1, 1, 1], data_type=odt).set_uid(UID["o_off"])
            Q.set_ragged_offset(q_off)
        kwargs = dict(
            name="sdpa",
            q=Q,
            k=K,
            v=V,
            generate_stats=False,
            attn_scale=1.0 / 128**0.5,
            use_padding_mask=True,
            seq_len_q=seq_q,
            seq_len_kv=seq_kv,
            paged_attention_k_table=k_tab,
            paged_attention_v_table=v_tab,
            paged_attention_max_seq_len_kv=self.SKV,
            diagonal_band_right_bound=0,
            diagonal_alignment=cudnn.diagonal_alignment.BOTTOM_RIGHT,
        )
        if self.total is not None:
            kwargs["max_total_seq_len_q"] = self.total
        O, _ = g.sdpa(**kwargs)
        O.set_output(True).set_dim([B, hq, SQ, d]).set_stride(q_stride).set_uid(UID["o"])
        if thd:
            O.set_ragged_offset(o_off)
        g.validate()
        facts = facts_of(g)
        g.build_operation_graph()
        if leg == "frost":
            modes = [cudnn.heur_mode.OPENSOURCE]
        else:
            modes = [cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK]
            if leg.startswith("be"):
                from cudnn.engines.manifest import MANIFEST

                g.deselect_engines([n for fam in MANIFEST if fam.name in ("frost_sdpa_fwd", "frost_sdpa_bwd") for n in fam.slots])
        g.create_execution_plans(modes)
        g.check_support()
        if leg.startswith("be"):
            i = int(leg[2:])
            eng = [j for j in range(g.get_execution_plan_count()) if g.get_plan_name_at_index(j).startswith("eng")]
            if i >= len(eng):
                raise LookupError(f"no backend plan {i} ({len(eng)} eng plans)")
            g.select_plan(eng[i])
        g.build_plans()
        pack = {
            UID["q"]: self.q,
            UID["k"]: self.k,
            UID["v"]: self.v,
            UID["o"]: self.o,
            UID["seq_q"]: self.seq_q,
            UID["seq_kv"]: self.seq_kv,
            UID["k_tab"]: self.table,
            UID["v_tab"]: self.table,
        }
        if thd:
            pack[UID["q_off"]] = self.q_off
            pack[UID["o_off"]] = self.o_off
        ov = {}
        if self.override:
            live_sq = c["s_q"]
            P = self.per_seq
            uids = [UID["q"], UID["o"], UID["seq_q"], UID["seq_kv"], UID["k_tab"], UID["v_tab"]] + ([UID["q_off"], UID["o_off"]] if thd else [])
            shapes = [[b, hq, live_sq, d], [b, hq, live_sq, d], [b, 1, 1, 1], [b, 1, 1, 1], [b, 1, P, 1], [b, 1, P, 1]] + (
                [[b + 1, 1, 1, 1]] * 2 if thd else []
            )
            strides = [[live_sq * hq * d, d, hq * d, 1]] * 2 + [[1, 1, 1, 1]] * 2 + [[P, P, 1, 1]] * 2 + [[1, 1, 1, 1]] * (2 if thd else 0)
            ov = dict(override_uids=uids, override_shapes=shapes, override_strides=strides)
        return g, pack, ov, facts


def facts_of(g):
    from dataclasses import replace

    from cudnn.sdpa.graph_analyzer import analyze

    f = analyze(g)
    p = torch.cuda.get_device_properties(torch.cuda.current_device())
    return replace(f, device_cc=(p.major, p.minor), device_sm_count=p.multi_processor_count)


def plan_name(g):
    try:
        name = g.get_plan_name_at_index(g._plan_index)
        comp = getattr(g._compiled_plans.get(g._plan_index), "_compiled", None)
        res = getattr(comp, "implementation_config", None)
        return name + (" resolved=" + ";".join(f"{k}:{v}" for k, v in res.items()) if res else "")
    except Exception:  # noqa: BLE001
        return "unknown"


def capture(cell, leg):
    g, pack, ov, facts = cell.graph(leg)
    ws = torch.empty(max(1, g.get_workspace_size(**ov) if ov else g.get_workspace_size()), device="cuda", dtype=torch.uint8)
    handle = cudnn.create_handle()
    s = torch.cuda.Stream()
    cudnn.set_stream(handle, s.cuda_stream)

    def fn():
        g.execute(pack, ws, handle=handle, **ov)

    with torch.cuda.stream(s):
        cell.o.zero_()
        for _ in range(3):
            fn()
        s.synchronize()
        out = cell.o.float().clone()
        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg, stream=s):
            for _ in range(CALLS):
                fn()
    return dict(cg=cg, s=s, fn=fn, ws=ws, g=g, handle=handle, plan=plan_name(g), facts=facts, out=out)  # fn/ws/g own what the replay reads


def attempt(L, nv, warm_s=0.3, iters=20):
    import pynvml

    cg, s = L["cg"], L["s"]
    with torch.cuda.stream(s):
        t0 = time.time()
        while time.time() - t0 < warm_s:
            cg.replay()
            s.synchronize()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ms, clk = [], []
        for _ in range(iters):
            a.record(s)
            cg.replay()
            b.record(s)
            b.synchronize()
            ms.append(a.elapsed_time(b) / CALLS)
            clk.append(pynvml.nvmlDeviceGetClockInfo(nv, pynvml.NVML_CLOCK_SM))
    return dict(ms=median(ms), minclk=min(clk))


def placement_record(facts):
    from cudnn.sdpa import placement_table as pt
    from cudnn.sdpa.fwd import placement as pl
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS
    from cudnn.sdpa.fwd.heuristics import paged_thd_split_choice

    spec = next(s for s in ENGINE_SPECS if s.name == "sdpa_fwd_prefill_sm100")
    key = pt.class_key(spec.name, facts)
    return dict(key=None if key is None else repr(key), place=pl.place(spec, facts), split=paged_thd_split_choice(spec.capabilities, facts)[0])


def run_cell(c, nv, maxclk):
    cell = Cell(c)
    built, err = {}, {}
    for leg in LEGS:
        try:
            built[leg] = capture(cell, leg)
        except Exception as ex:  # noqa: BLE001
            err[leg] = (type(ex).__name__ + ": " + str(ex)).replace("\n", " ")[:300]
    rec = dict(plan={k: v["plan"] for k, v in built.items()}, err=err)
    if built:
        # every leg computes the same function on the live rows: a leg that ignored an override or a length disagrees
        ref = next(iter(built.values()))["out"]
        rec["omax"] = float(ref.abs().max())  # nonzero: the reference leg wrote O
        rec["odiff"] = {k: float((v.pop("out") - ref).abs().max()) for k, v in built.items()}
    if built:
        rec["placement"] = placement_record(next(iter(built.values()))["facts"])
    order = list(built) + list(reversed(list(built)))
    t = {k: [] for k in built}
    for leg in order:
        t[leg].append(attempt(built[leg], nv))
    # paired-clock clause: re-time attempts whose min clock sits > 3% below the cell's median attempt
    for _ in range(2):
        ref = median(a["minclk"] for v in t.values() for a in v)
        low = [(k, i) for k, v in t.items() for i, a in enumerate(v) if a["minclk"] < 0.97 * ref and not a.get("superseded")]
        if not low:
            break
        for k, i in low:
            t[k][i]["superseded"] = True
            t[k].append(dict(attempt(built[k], nv), retime_of=i))
    rec["t"] = t
    rec["ms"] = {} if not t else {k: median(a["ms"] for a in v if not a.get("superseded")) for k, v in t.items()}
    rec["maxclk"] = maxclk
    del built
    return rec


def main():
    import pynvml

    cells_file, out_file, shard, nshards = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    cases = json.load(open(cells_file))
    pynvml.nvmlInit()
    nv = pynvml.nvmlDeviceGetHandleByIndex(int(os.environ.get("NVML_INDEX", "0")))
    maxclk = pynvml.nvmlDeviceGetMaxClockInfo(nv, pynvml.NVML_CLOCK_SM)
    done = set()
    if os.path.exists(out_file):
        done = {json.loads(l)["idx"] for l in open(out_file)}
    for idx, c in enumerate(cases):
        if idx % nshards != shard or idx in done:
            continue
        t0 = time.time()
        try:
            rec = run_cell(c, nv, maxclk)
        except Exception as ex:  # noqa: BLE001
            rec = dict(fatal=(type(ex).__name__ + ": " + str(ex)).replace("\n", " ")[:300])
        rec.update(idx=idx, cell=c, wall_s=round(time.time() - t0, 1))
        gc.collect()
        torch.cuda.empty_cache()
        with open(out_file, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(idx, rec.get("fatal") or {k: round(v * 1e3, 1) for k, v in rec["ms"].items()}, rec.get("err") or "", flush=True)


if __name__ == "__main__":
    main()
