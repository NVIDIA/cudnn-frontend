# Explicit KDA context parallelism on SM100

Split a token-packed THD stream into equal contiguous slabs across an NCCL group. Group rank order is token order. Every member supplies the same global CPU document offsets and options, calls prepare collectively, and issues forward and backward in matching order. Set the process's current CUDA device before preparing the plan. Preparation finishes with a collective readiness check. The same device and CuTeDSL runtime gate used by the FROST engines runs during prepare. If a rank raises during input validation or local route construction, it keeps its original exception and the other ranks receive a preparation error. Each participant needs a working CUDA context and enough memory to allocate one int32 device scalar for the readiness vote. A rank that cannot allocate that scalar cannot notify peers through NCCL. Configure a finite process-group timeout and have the job supervisor propagate a rank failure and restart the group. The same recovery applies to process loss or communicator failure. Keep inputs unmodified until their backward completes. Backward waits for the completion event of its saved forward. If a separate producer computes the upstream gradient, order the backward stream after that producer before calling backward.

```python
import torch
from cudnn.ops import prepare_kda_cp, kda_cp_forward, kda_cp_backward

# group is an initialized NCCL process group; lengths are global, positive integers.
bounds = torch.tensor([0, *lengths], dtype=torch.int64).cumsum(0)
plan = prepare_kda_cp(bounds, group)
out, saved = kda_cp_forward(q, k, v, log_gates, beta, plan=plan, checkpoint_every_n_tokens=16)
dq, dk, dv, dg, dbeta = kda_cp_backward(dout, saved)
plan.close()
```

Both direction functions return a `TupleDict`. Forward keys are `output` and `saved`. Backward keys are `dq`, `dk`, `dv`, `dg` and `dbeta`, in positional unpacking order. Use explicit backward for this eager API.

Q/K/V are half precision, with 128-wide heads. For grouped heads, the larger of `Hq` and `Hv` must be a multiple of the smaller, and `Hk` must equal either `Hq` or `Hv`. The upstream gradient has the same head count as the output. Log gates have shape `[T, Hout, 128]`, activated beta has shape `[T, Hout]`, and the output has shape `[T, Hout, 128]`, with `Hout = max(Hq, Hv)`. Each rank supplies its local tokens. Forward binds Q/K/V/log-gate views directly when the base address is 16-byte aligned, the inner stride is one element, all strides are nonzero, and every non-singleton outer stride is a multiple of 16 bytes. A BF16 row pitch of 136 elements satisfies the alignment requirement, while a pitch of 129 elements requires a copy. Contiguous beta retains its storage. Before posting communication, the eager wrapper copies each incompatible operand into a dense tensor. Each copy adds the full local byte size of that operand and stays live through its backward. Supply aligned THD tensors and contiguous beta to avoid those allocations. Backward accepts broadcast, strided and misaligned upstream gradients, materializing a dense aligned copy when needed. Reuse a plan for a fixed layout. Its KDA graph cache follows the plan lifetime and is released by `close()`. On highly fragmented local runs, each batch holds up to 256 documents. A batch containing only single-chunk documents omits periodic checkpoints. A mixed batch stays together when its interval-16 checkpoint capacity is at most twice that of its longer documents. Otherwise, contiguous single-chunk runs are processed separately. Both directions use the same batches. Each forward returns its own saved state and supports a later explicit backward. Call `close()` after the last backward. A rank-local forward or backward error can strand peers even if that rank fails validation or allocation before its first communication. Peers may already be waiting or may subsequently post a matching call. The preparation vote only covers preparation. Abandon the plan on all ranks and recover or restart the process group together before preparing another plan. Retrying only the failing rank can hang its peers. The measured configuration uses BF16 Q/K/V, FP32 gates and beta, and a checkpoint every 16 tokens.

| Preparation option | Work and communication |
| --- | --- |
| Default or `strategy="auto"` | Choose two-piece AllGather when either end of any crossing document occupies more than half a slab. Otherwise use neighbor exchange with adaptive interior pieces. Inspect `plan.strategy` for the selected route. |
| `strategy="baseline"` | Gather one boundary summary per rank and direction. |
| `strategy="pieces", pieces_per_rank=2` | Add a chunk-aligned cut within each slab, run parallel per-piece summaries, gather them and fold within each document. Save each local transition for backward. If rank padding would make a matrix gather larger per head than a local activation slab, process crossing documents separately and keep local documents off the wire. |
| `strategy="doc_boundary"` | Run wholly local documents together. A document's first rank sends its ordinary forward final state, its last rank sends the ordinary backward initial-state gradient. Only interior ranks compute independent summaries. |

For a fragment with forward update `H`, reverse update `G` and stored transition `M`, the exit state is `X_out = X_in @ M + H`. Backward applies the transpose of the same linear map, `D_in = D_out @ M.T + G`. Interior ranks can send the composed state or gradient before finishing their token scan. The saved transition stays on its own rank. Neighbor exchange sends one FP32 state per crossed edge in each direction, or 4 MiB per message at 64 heads. The two-piece route overlaps work on long fragments where neighbor dependencies would serialize ranks.

When each document spans at most two ranks, a rank that crosses both boundaries receives and sends states for different documents. It computes the outgoing state first and submits both messages together with `torch.distributed.batch_isend_irecv`. This allows independent progress on the existing NCCL group. A receive-only rank posts its receive immediately. Backward reverses the directions. The KDA calls, fragment boundaries and FP32 state payloads are the same as with separate sends and receives. If any document has an interior shard, explicit neighbor exchange posts receives before forwarding the dependent states.

The selector runs once on CPU using document lengths. Local interior selection uses tensor shape metadata on each forward. Each rank supplies different local tokens with the same head geometry and dtypes. All ranks must agree on the global offsets, plan options and execution order so that messages match. The explicit wrapper is intended for eager distributed execution.

### Rank-local pieces on interior shards

An interior shard is a full local slab whose document continues on both sides.
For `strategy="doc_boundary"`, set `pieces_per_rank=P` to split only these shards.
Interior cuts are multiples of 16 tokens. One local forward scan of the per-piece
summaries produces both the piece entry states and the exit state sent to the
right neighbor. Backward scans the saved local transitions in reverse order with
their transpose and sends one gradient to the left. Each forward owns its piece
seeds, transitions and checkpoints. Changing the cuts can change rounding.

The default takes the output head count directly from the shapes of Q and V.
Prepare creates small offset tables for the eligible counts on each interior rank.
Forward selects the largest power of two up to eight that fits both one wave of
output head tiles and 1,024 tokens per piece, with a minimum of one. Backward uses
the geometry of its own forward, including when forwards with different head
counts share a plan. Explicit neighbor exchange uses the same local selection.
Use `strategy="doc_boundary", pieces_per_rank=1` to pin uncut interiors.

With explicit `strategy="auto", pieces_per_rank=P`, FE chooses the route and uses P on that route. On a neighbor route this pins only interior shards. On an AllGather route P=1 uses rank summaries.

A piece count supplied alone retains the explicit AllGather shorthand. One means
rank summaries and larger counts select per-piece gathering. Real document boundaries are always kept. A pinned count targets at least that many segments per slab when enough 16-token chunk boundaries exist. Short fragments can exhaust the available cuts early. Explicit `"pieces"`
defaults to two. NCCL communication follows the chosen route. Callers migrating
from the earlier experimental signature can still pass `engine="frost"` and
an explicit `transport="allgather"` or `"nccl_p2p"` for a matching fixed
strategy. The optional legacy hint `num_heads_out` is accepted. Actual tensor
shapes determine the adaptive piece count. Use `strategy="baseline"` to
reproduce the earlier default.

## Reproduce the comparison

From `benchmark/linear_attention`, run the following commands on four SM100 GPUs. Replace `five` with a case listed by `--help`. The ten packed layouts cover 5–500 documents. `single` is an additional control.

```bash
torchrun --standalone --nproc-per-node=4 benchmark_kimi_cp_boundary.py --auto --case five --output timing.json
torchrun --standalone --nproc-per-node=4 check_kimi_cp_boundary.py --auto --small --case five --output small-accuracy.json
torchrun --standalone --nproc-per-node=4 check_kimi_cp_boundary.py --auto --case five --output full-accuracy.json
```

The default benchmark uses 1,048,576 global tokens, 64 heads and K=V=128. It alternates measurement order across three rounds of 30 forward-plus-backward steps per strategy, with three warmups per round and strategy. Take the maximum elapsed CUDA-event time across ranks at each step before computing quantiles. Omit `--auto` to force neighbor exchange against the same two-piece baseline. Both correctness runs compare every output and gradient with the baseline. The reduced shape checks a full FP64 recurrence and reverse-order backward across streams. The timed-size run checks FP64 on the first two heads at sampled rank and document boundaries.

To isolate the communication change on the same automatic route and global layouts, use four or eight ranks. The benchmark compares separate P2P calls with batched P2P. This comparison requires a batched neighbor layout with at least one crossed edge. Use `--compare-middle` for AllGather and aligned controls.

```bash
torchrun --standalone --nproc-per-node=8 benchmark_kimi_cp_boundary.py --compare-p2p --case head32 --output p2p.json
torchrun --standalone --nproc-per-node=8 check_kimi_cp_boundary.py --compare-p2p --case head32 --output p2p-check.json
```

## Calibrate a recurring layout

For recurring packed batches, measure several explicit schedules offline and reuse the selected options. Automatic selection uses geometry and incurs no timing probes. Different recipes can change the floating-point association. Pin the chosen options consistently on every rank and verify accuracy before use.

With `strategy="doc_boundary"`, an optional `boundary_split` float strictly between zero and one targets that fraction of each local slab. Each participating rank picks the nearest real document boundary, choosing the earlier boundary on a tie. Whole documents join the crossing ends on either side. Only the first sequence can inherit a forward state and only the last can inherit a terminal gradient. Other rows of these temporary FP32 buffers are zero. Only the one crossing row travels over each edge. Checkpoints stay with the original forward. Ranks without a usable cut, without a neighbor or with more than `max(16, local_tokens // 256)` fragments keep ordinary runs. Omit the split to compute the end fragments separately.

```bash
torchrun --standalone --nproc-per-node=8 benchmark_kimi_cp_boundary.py --tune --case head32 --output timing.json
torchrun --standalone --nproc-per-node=8 check_kimi_cp_boundary.py --recipe timing.json --output accuracy.json
```

For other layouts replace `--case` with `--offsets bounds.json`, a JSON array of global offsets. Set `--tokens` to the last offset and `--heads` to the common head count. This harness uses synthetic BF16 inputs, FP32 gates and beta, 128-wide equal heads and interval-16 checkpoints.

The search includes rank summaries, 2 / 4 / 8 pieces per rank and neighbor exchange with separate runs or splits at 25%, 37.5%, 50%, 62.5% and 75%. For layouts with an interior slab of at least 2,048 tokens, the search also measures head-aware interior splitting. The resulting recipe records `pieces_per_rank=None` to replay adaptive splitting. Identical end groupings are timed once. All schedules run on the same data. An extra first round selects the smallest worst relative gap to the fastest p50 and fastest p95. Three subsequent rounds independently evaluate that selection. For each percentile, `gap_pct` is the percentage by which the selected latency exceeds the fastest measured latency in those validation rounds. The two reference minima can come from different schedules. `worst_round_gap_pct` reports the largest gap to the fastest candidate in any individual validation round. The 3% threshold applies to both percentiles, pooled and in each round. Check `tuning.within_3pct`, the maximum allocated GPU memory across ranks in `tuning.peak_GiB`, and the accuracy report. The timing report contains raw per-rank durations. Peak memory includes shared inputs and metadata for all candidate plans, which stay live across measurement rounds. For deployment capacity planning, measure the chosen recipe in isolation. Calibration cost is separate from the reported steady-state times.

After validation, index recipes by exact layout and hardware/software configuration. For a fixed configuration matching the benchmark, a caller can select options on the CPU.

```python
# reports contains validated timing reports for this device, software and dtype.
recipes = {}
for r in reports:
    if r["tuning"]["within_3pct"]:
        options = dict(r["tuning"]["options"])
        if options.get("strategy") == "doc_boundary":
            options.setdefault("pieces_per_rank", 1)  # Replay uncut interiors from older reports.
        recipes[(r["cp_size"], r["heads"], tuple(r["offsets"]))] = options
key = (torch.distributed.get_world_size(group), heads, tuple(bounds.tolist()))
plan = prepare_kda_cp(bounds, group, **recipes.get(key, {"strategy": "auto"}))
```

A lookup miss uses the default automatic policy. The measured gap only applies to tested layouts and candidates. Recalibrate when the shape, group topology, head geometry, precision or checkpoint interval changes.

Use `--compare-middle` in the timing harness to compare the head-aware schedule with rank summaries, two-piece AllGather and uncut neighbor exchange. The report maps identical schedules to one measurement and records actual middle piece counts per rank. Use `--middle` in the accuracy harness for the split-versus-uncut comparison.
