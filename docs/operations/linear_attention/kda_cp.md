# Explicit KDA context parallelism on SM100

Split a token-packed THD stream into equal contiguous slabs across an NCCL group. Group rank order is token order. Every member supplies the same global CPU document offsets and options, calls prepare collectively, and issues forward and backward in matching order. Set the process's current CUDA device before preparing the plan. Keep inputs unmodified until their backward completes.

```python
import torch
from cudnn.ops import prepare_kda_cp, kda_cp_forward, kda_cp_backward

# group is an initialized NCCL process group; lengths are global, positive integers.
bounds = torch.tensor([0, *lengths], dtype=torch.int64).cumsum(0)
plan = prepare_kda_cp(bounds, group, strategy="auto")
out, saved = kda_cp_forward(q, k, v, log_gates, beta, plan=plan, checkpoint_every_n_tokens=16)
dq, dk, dv, dg, dbeta = kda_cp_backward(dout, saved)
plan.close()
```

Q/K/V are half precision, with 128-wide heads. For grouped heads, the larger of `Hq` and `Hv` must be a multiple of the smaller, and `Hk` must equal either `Hq` or `Hv`. The upstream gradient has the same head count as the output. Log gates have shape `[T, Hout, 128]`, activated beta has shape `[T, Hout]`, and the output has shape `[T, Hout, 128]`, with `Hout = max(Hq, Hv)`. Each rank supplies its local tokens. Backward materializes a contiguous upstream gradient for broadcast or non-unit inner strides. Reuse a plan for a fixed layout. Each forward returns its own saved state and supports a later explicit backward. Call `close()` after the last backward. The measured configuration uses BF16 Q/K/V, FP32 gates and beta, and a checkpoint every 16 tokens.

| Preparation option | Work and communication |
| --- | --- |
| Default | Gather one boundary summary per rank and direction. |
| `pieces_per_rank=2` | Add a chunk-aligned cut within each slab, run parallel per-piece summaries, gather them and fold within each document. Save each local transition for backward. If rank padding would make a matrix gather larger per head than a local activation slab, process crossing documents separately and keep local documents off the wire. |
| `strategy="doc_boundary"` | Run wholly local documents together. A document's first rank sends its ordinary forward final state, its last rank sends the ordinary backward initial-state gradient. Only interior ranks compute independent summaries. |
| `strategy="auto"` | Use two-piece gathering if any document touches three or more ranks, or either end of a crossing document occupies more than half a slab. Otherwise use neighbor exchange. Inspect `plan.strategy` after preparation. |

For a fragment with forward update `H`, reverse update `G` and stored transition `M`, the exit state is `X_out = X_in @ M + H`. Backward applies the transpose of the same linear map, `D_in = D_out @ M.T + G`. Interior ranks can send the composed state or gradient before finishing their token scan. The saved transition stays on its own rank. Neighbor exchange sends one FP32 state per crossed edge in each direction, or 4 MiB per message at 64 heads. The two-piece route overlaps work on long fragments where neighbor dependencies would serialize ranks.

When each document spans at most two ranks, a rank that crosses both boundaries receives and sends states for different documents. It computes the outgoing state first and submits both messages together with `torch.distributed.batch_isend_irecv`. This allows independent progress on the existing NCCL group. A receive-only rank posts its receive immediately. Backward reverses the directions. The KDA calls, fragment boundaries and FP32 state payloads are the same as with separate sends and receives. If any document has an interior shard, explicit neighbor exchange posts receives before forwarding the dependent states.

The selector runs once on CPU using document lengths. Its threshold is calibrated for the four-rank training shape below. Each rank supplies different local tokens with the same head geometry and dtypes. All ranks must agree on the global offsets, plan options and execution order so that messages match. The explicit wrapper is intended for eager distributed execution.

## Reproduce the comparison

From `benchmark/linear_attention`, run the following commands on four SM100 GPUs. Replace `five` with a case listed by `--help`. The ten packed layouts cover 5–500 documents. `single` is an additional control.

```bash
torchrun --standalone --nproc-per-node=4 benchmark_kimi_cp_boundary.py --auto --case five --output timing.json
torchrun --standalone --nproc-per-node=4 check_kimi_cp_boundary.py --auto --small --case five --output accuracy.json
```

The default benchmark uses 1,048,576 global tokens, 64 heads and K=V=128. It alternates measurement order across three rounds of 30 forward-plus-backward steps per strategy, with three warmups per round and strategy. Take the maximum elapsed CUDA-event time across ranks at each step before computing quantiles. Omit `--auto` to force neighbor exchange against the same two-piece baseline. The correctness harness compares every output and gradient, checks independent FP64 recurrences, and exercises reverse-order backward across CUDA streams.

To isolate the communication change on the same automatic route and global layouts, use four or eight ranks. The benchmark compares separate P2P calls with batched P2P. Layouts routed to two-piece gathering run the same computation in both modes.

```bash
torchrun --standalone --nproc-per-node=8 benchmark_kimi_cp_boundary.py --compare-p2p --case head32 --output p2p.json
torchrun --standalone --nproc-per-node=8 check_kimi_cp_boundary.py --compare-p2p --case head32 --output p2p-check.json
```

## Calibrate a recurring layout

For recurring packed batches, measure several explicit schedules offline and reuse the selected options. The default and `strategy="auto"` retain their original arithmetic and incur no timing probes. Different recipes can change the floating-point association. Pin the chosen options consistently on every rank and verify accuracy before use.

With `strategy="doc_boundary"`, an optional `boundary_split` float strictly between zero and one targets that fraction of each local slab. Each participating rank picks the nearest real document boundary, choosing the earlier boundary on a tie. Whole documents join the crossing ends on either side. Only the first sequence can inherit a forward state and only the last can inherit a terminal gradient. Other rows of these temporary FP32 buffers are zero. Only the one crossing row travels over each edge. Checkpoints stay with the original forward. Ranks without a usable cut, without a neighbor or with more than `max(16, local_tokens // 256)` fragments keep ordinary runs. Omit the split to compute the end fragments separately.

```bash
torchrun --standalone --nproc-per-node=8 benchmark_kimi_cp_boundary.py --tune --case head32 --output timing.json
torchrun --standalone --nproc-per-node=8 check_kimi_cp_boundary.py --recipe timing.json --output accuracy.json
```

For other layouts replace `--case` with `--offsets bounds.json`, a JSON array of global offsets. Set `--tokens` to the last offset and `--heads` to the common head count. This harness uses synthetic BF16 inputs, FP32 gates and beta, 128-wide equal heads and interval-16 checkpoints.

The search includes rank summaries, 2 / 4 / 8 pieces per rank and neighbor exchange with separate runs or splits at 25%, 37.5%, 50%, 62.5% and 75%. Identical neighbor groupings are timed once. All schedules run on the same data. An extra first round selects the smallest worst relative gap to the fastest p50 and fastest p95. Three subsequent rounds independently evaluate that selection. For each percentile, `gap_pct` is the percentage by which the selected latency exceeds the fastest measured latency in those validation rounds. The two reference minima can come from different schedules. `worst_round_gap_pct` reports the largest gap to the fastest candidate in any individual validation round. The 3% threshold applies to both percentiles, pooled and in each round. Check `tuning.within_3pct`, the maximum allocated GPU memory across ranks in `tuning.peak_GiB`, and the accuracy report. The timing report contains raw per-rank durations. Calibration cost is separate from the reported steady-state times.

After validation, index recipes by exact layout and hardware/software configuration. For a fixed configuration matching the benchmark, a caller can select options on the CPU.

```python
# reports contains validated timing reports for this device, software and dtype.
recipes = {
    (r["cp_size"], r["heads"], tuple(r["offsets"])): r["tuning"]["options"]
    for r in reports if r["tuning"]["within_3pct"]
}
key = (torch.distributed.get_world_size(group), heads, tuple(bounds.tolist()))
plan = prepare_kda_cp(bounds, group, **recipes.get(key, {"strategy": "auto"}))
```

A lookup miss uses the existing heuristic. The measured gap only applies to tested layouts and candidates. Recalibrate when the shape, group topology, head geometry, precision or checkpoint interval changes.
