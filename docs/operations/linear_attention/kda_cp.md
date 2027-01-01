# Explicit KDA context parallelism on SM90 and SM100

Split a token-packed THD stream into equal contiguous slabs across an NCCL group. Group rank order is token order. Each member supplies the same global CPU document offsets, prepares collectively and issues forward and backward in matching order. All ranks use the same output head count (`Hout`) so the boundary states and gradients have matching shapes. Set the process's current CUDA device before preparing the plan.

Preparation checks the device and CuTeDSL runtime required for the FP32 state scan, and on SM90 also checks NVRTC and CUDA toolkit headers. The readiness digest includes the local engine family, so all participants must use the same family. In one NCCL AllGather, each rank submits a 17-byte record containing a readiness byte and a 16-byte digest of its normalized document offsets and preparation options. All participants check that every rank is ready and the digests agree before execution. If local validation or construction fails, that rank keeps its original exception and the other ranks receive a preparation error. Inconsistent digests also fail preparation on every rank.

Each participant needs a working CUDA context and `17 × (group_size + 1)` bytes of device buffers for this exchange. If a rank cannot allocate those buffers or establish the communicator, the exchange cannot report its failure. Configure a finite process-group timeout and have the job supervisor propagate the failure and restart the group. The same recovery applies to process loss or communicator failure. Keep inputs unmodified until their backward completes. Backward waits for the completion event of its saved forward. If a separate producer computes the upstream gradient, order the backward stream after that producer before calling backward.

```python
import torch
from cudnn.ops import prepare_kda_cp, kda_cp_forward, kda_cp_backward

# group is an initialized NCCL process group; lengths are global, positive integers.
bounds = torch.tensor([0, *lengths], dtype=torch.int64).cumsum(0)
plan = prepare_kda_cp(bounds, group, head_exchange=True)
out, saved = kda_cp_forward(q, k, v, gate_logits, beta, plan=plan, safe_gate=True, use_qk_l2norm=True)
dq, dk, dv, dg, dbeta = kda_cp_backward(dout, saved)
plan.close()
```

The [SM100 distributed sample](https://github.com/NVIDIA/cudnn-frontend/blob/develop/samples/frost/linear_attention/31_kda_packed_cp.py) runs three packed layouts with `torchrun` and checks the output and all five gradients against unsplit KDA. Keep the global offsets on the host when packing the batch. Preparation creates the local device offsets used by forward and backward. Reuse the plan across layers that share the same layout and process group.

For raw Q and K, set `use_qk_l2norm=True`. Each token and head is normalized independently as `x / sqrt(sum(x²) + 1e-6)` in FP32 and rounded to the input dtype before computing summaries and local attention. Backward differentiates the normalization using the original inputs. Leave this option at its default of `False` for caller-normalized Q and K.

| Feature | SM90 | SM100 |
| --- | --- | --- |
| Q/K/V | BF16, equal head counts up to 65,535 | FP16 or BF16, grouped heads supported |
| Periodic checkpoints | Disabled. Pass `None` or `0` | Default 16 tokens. Pass a multiple of 16 or `0` to disable |
| Crossing documents | Compact AllGather or opt-in head exchange | Automatic scheduling, including neighbor exchange and opt-in head exchange |

SM90 uses the Hopper CUDA forward, backward and summary engines with a shared CuTeDSL state scan. It requires NVRTC and CUDA toolkit headers. The wrapper computes log gates once and promotes activated beta to FP32. Both directions consume the same prepared inputs. The raw logits remain live for the gate derivative. Input gradients are returned in the original dtypes.

Forward computes the state update and transition in FP32. Because backward reuses that transition, it only needs the reverse update. On SM90 both communication routes request the state-only scan used by the ordinary Hopper backward. It stops before computing token gradients. This scan uses extra workspace and can round differently from the direct FP32 reverse recurrence. The latter remains available as a fallback when the scan does not support the grid.

The public CP forward defaults to `safe_gate=True`. Supply raw gate logits `g`. The operation computes the per-channel log decay as `gate_lower_bound * sigmoid(exp(a_log) * (g + dt_bias))`. The lower bound defaults to −5.0, and omitted parameters have value zero. Optional replicated `a_log` and `dt_bias` must be contiguous FP32 tensors on the input device with shapes `[Hout]` and `[Hout, 128]`. A bias view with a misaligned base address is packed once per forward. Supply identical gate settings and replicated parameter values on all ranks. For callers that already compute log decay, pass `safe_gate=False` explicitly. In both modes beta is already activated.

Both direction functions return a `TupleDict`. Forward keys are `output` and `saved`. Backward keys are `dq`, `dk`, `dv`, `dg` and `dbeta`, in positional unpacking order. `dg` differentiates the supplied logits or log decay. Supplying either gate parameter appends its rank-local gradient under `d_a_log` or `d_dt_bias`, respectively, in that order. Sum those contributions across the CP group once when reducing replicated parameter gradients. Use explicit backward for this eager API.

Q/K/V are half precision, with 128-wide heads. For grouped heads on SM100, the larger of `Hq` and `Hv` must be a multiple of the smaller, and `Hk` must equal either `Hq` or `Hv`. The upstream gradient has the same head count as the output. Gate inputs have shape `[T, Hout, 128]`, activated beta has shape `[T, Hout]`, and the output has shape `[T, Hout, 128]`, with `Hout = max(Hq, Hv)`. Each rank supplies its local tokens. The eager wrapper resolves lazy negative views of inputs, gate parameters and upstream gradients before communication. On SM90, the Hopper kernels and reverse scan use packed Q, K, V, log gates and upstream gradients. The wrapper makes these contiguous even when a padded row satisfies the alignment rules. On SM100, forward can bind Q/K/V/gate views directly when the base address is 16-byte aligned, the inner stride is one element, all strides are nonzero, and every outer stride, including a singleton dimension’s stride, is a multiple of 16 bytes. A BF16 row pitch of 136 elements satisfies the alignment requirement, while a pitch of 129 elements requires a copy. Before communication, the eager wrapper makes dense copies of incompatible THD operands. Each copy adds the local byte size of that operand and stays live through its backward.

On SM100, beta retains its storage when contiguous with no lazy negative bit, with a four-byte aligned base address and a row pitch divisible by four bytes. An incompatible view is packed before communication. For FP16 or BF16 beta with odd `Hout`, the packed input occupies `4 × T × Hout` bytes in FP32. This keeps both beta and its gradient aligned at arbitrary token cuts. Backward casts the gradient to the original beta dtype.

Backward accepts broadcast, strided and misaligned upstream gradients, materializing a dense aligned copy when needed. Reuse a plan for a fixed layout. Its KDA graph cache follows the plan lifetime and is released by `close()`. On highly fragmented local runs, each batch holds up to 256 documents. On SM90 the backward grid requires at most 65,535 sequence and head pairs per launch. The planner splits larger local batches and keeps adjacent crossing fragments separate when they would exceed this limit. A batch containing only single-chunk documents omits periodic checkpoints. A mixed batch stays together when its interval-16 checkpoint capacity is at most twice that of its longer documents. Otherwise, contiguous single-chunk runs are processed separately. Both directions use the same batches. Each forward returns its own saved state and supports a later explicit backward. Call `close()` after the last backward. A rank-local forward or backward error can strand peers even if that rank fails validation or allocation before its first communication. Peers may already be waiting or may subsequently post a matching call. The collective readiness check covers preparation. Abandon the plan on all ranks and recover or restart the process group together before preparing another plan. Retrying only the failing rank can hang its peers. The benchmark uses BF16 Q/K/V and FP32 gate inputs and beta. It uses the default checkpoint cadence for each architecture. Select the gate mode explicitly when comparing runs.

### What the plan owns

For a global stream of `T` tokens and `P` ranks, rank `r` owns `[r*T/P, (r+1)*T/P)`. Preparation intersects the real document boundaries with that slab. It records the local offsets starting at zero, the ranks that share its first and last document, and device offset tensors for the KDA calls. It also prepares any local batches or piece cuts for its communication route. For example, with offsets `[0, 96, 128, 256]` and CP4, rank 1 owns tokens `[64,128)`. Its local offsets are `[0,32,64]`. Its first 32 tokens continue the document from rank 0, and its last 32 tokens form a complete document. There is no dependency on rank 2.

The plan owns the NCCL group reference, peer/stream information for neighbor exchange, a readiness event, cumulative communication counters, and a cache populated as local KDA graph specializations are used. The eager forward chooses among prepared schedules using the output head count. The gate values, input tensors, checkpoint cadence, entry states, checkpoints and any saved local transitions belong to the individual forward invocation. Reusing a plan across layers with the same packing amortizes preparation while allowing outstanding forwards to have different gate settings.

### Automatic scheduling

On SM90, `head_exchange=True` selects head exchange for a crossing document when the group has at least two ranks and at least one output head per rank. Smaller head counts use compact AllGather. A pack with no crossing documents needs no state communication.

On SM100, preparation chooses a default route on all ranks from the global document offsets. An isolated crossing document no longer than one rank's slab uses neighbor exchange. For other layouts, an end fragment longer than half a slab selects an AllGather route. If the padded summary rows for the actual chunk-aligned cuts exceed the state budget and multiple distinct documents cross rank boundaries, the planner avoids a collective round per crossing document. It uses neighbor exchange when the first and last fragments of each crossing document together fit in one rank slab, unless the slab has at least 16,384 tokens and a document spanning three or more ranks ends with a tail longer than 35% of the slab. Otherwise it uses crossing-only compact piece exchange on slabs of at least 4,096 tokens (or whenever padded matrix gathers exceed the budget), and full-slab two-piece AllGather on smaller slabs. Rank-summary AllGather remains available as an internal baseline route for comparisons. The remaining layouts use neighbor exchange. The selector uses layout geometry without timing the training step. Inspect `plan.strategy_for_heads(Hout)` for the route used by a forward. `plan.strategy` reports the layout-only selection.

On SM100 with 64 output heads, a compact piece plan can also prepare neighbor exchange for short chains. The longest chain is the maximum number of rank boundaries crossed by any one document, computed from the supplied offsets including any padding. With 32 ranks the limits are four crossings for an 8,192-token slab and two for a 16,384-token slab. With 64 ranks the limit is ten for either 4,096 or 8,192 tokens per slab. Other slab sizes, group sizes and head counts keep the existing selection. These limits are experimental. Communication costs depend on the interconnect, and switching routes can change floating-point rounding.

| Internal route | Work and communication |
| --- | --- |
| Rank-summary AllGather | Each rank summarizes its last fragment in forward and its first in backward. All ranks gather one update and one transition in each direction, independent of the number of crossing documents. |
| Two-piece AllGather | Add chunk-aligned cuts within slabs, run parallel summaries, pack `[H, M]` into one forward `all_gather_into_tensor`, fold within each document, and retain gathered transitions so backward performs one `G`-only gather. In crossing-only compact exchange, each rank contributes one row per direction. When two crossing documents meet on a rank, forward uses the right fragment and backward uses the left. Ranks with no crossing work send padding. The scan removes these padding rows before folding, so the saved transition tensor has one row per participating rank. |
| Head exchange (opt-in) | Shard the compact crossing summaries by whole output heads. Each rank scans all crossing documents for its heads, then returns the entry states to the corresponding token ranks. Repeat in reverse using the saved shard of transitions. |
| Neighbor exchange | Run wholly local documents together. A document's first rank sends its forward final state and its last rank sends its backward initial-state gradient. Only interior ranks compute independent summaries. |

Pass `head_exchange=True` to `prepare_kda_cp` on every rank to enable this route. It applies only to crossing-only compact plans with more than one rank and `Hout` at least the CP size. On SM100, short-chain neighbor selection takes precedence. All other plans retain their original route. Check for `plan.strategy_for_heads(Hout) == "head_exchange"` before attributing a timing change to the exchange.

When the head count does not divide evenly, rank `r` owns the half-open range `[floor(r * Hout / P), floor((r + 1) * Hout / P))` for CP size `P`. With 96 heads and 64 ranks, ranks alternate between one and two heads. The collectives use variable split sizes without padding or splitting a head. The scan order within each head is unchanged.

Each rank sends its outgoing update and transition by head in one AllToAll, preserving rank order within each document. A second AllToAll returns the incoming states. Backward sends the gradient updates and returns the incoming state gradients. Even a rank with only local documents participates and retains the transition shard for its heads. At a junction only one fragment needs a remote entry state per direction. The other fragment starts at zero.

For a full FP32 state row of `B` bytes and `P` ranks, the group average of the logical remote receive volume per rank for forward plus backward changes from `3 B (P − 1)` to `5 B (P − 1) / P`. A rank owning `h` heads receives `[3 h (P − 1) + 2 (Hout − h)] B / Hout` bytes. These counts exclude local copies and protocol overhead. The extra collective per direction and the cost of scanning all crossing documents on every rank can outweigh the byte savings.

For a fragment with forward update `H`, reverse update `G` and stored transition `M`, the exit state is `X_out = X_in @ M + H`. Backward applies the transpose of the same linear map, `D_in = D_out @ M.T + G`. Interior ranks can send the composed state or gradient before finishing their token scan. On neighbor exchange, each interior rank keeps its own saved transition locally. On the AllGather piece routes, forward packs `[H, M]` into one collective so backward gathers only `G`: full-slab piece exchange retains the gathered piece transitions on every rank, whereas crossing-only compact exchange keeps each rank's local multi-piece transitions locally, retains the gathered fragment transitions only on ranks that participate in at least one crossing document, and releases the gathered transitions after forward on ranks with no crossing work. Neighbor exchange sends one FP32 state per crossed edge in each direction, or 4 MiB per message at 64 heads. The two-piece route overlaps work on long fragments where neighbor dependencies would serialize ranks.

When a document crosses a single boundary with one end at least twice the length of the other, the batched neighbor schedule can group local documents with the crossing ends. Each rank picks the nearest real document boundary to a quarter of the slab, or half the slab for layouts averaging at most four documents per rank. This combines KDA calls while keeping a shorter first group for the outgoing backward gradient in denser packs. With balanced ends, the plan also uses quarter-slab grouping when every rank boundary is crossed, both ends at each boundary fit within a quarter-slab, and the pack averages at most eight documents per rank. This keeps short crossing fragments from requiring separate launches across the whole group. A rank keeps the separate runs if it averages fewer than 1,024 tokens per local fragment, limiting temporary FP32 state rows, or on slabs of at least 16,384 tokens if the nearest cut would expand a crossing fragment shorter than half a slab beyond 80% of the rank's tokens.

When each document spans at most two ranks, a rank that crosses both boundaries receives and sends states for different documents. It computes the outgoing state first and submits both messages together with `torch.distributed.batch_isend_irecv`. This allows independent progress on the existing NCCL group. A receive-only rank posts its receive immediately. Backward reverses the directions. The KDA calls, fragment boundaries and FP32 state payloads are the same as with separate sends and receives. If any document has an interior shard, neighbor exchange posts receives before forwarding the dependent states.

For 64 output heads, short crossing fragments can fit alongside much longer independent local work. In eligible adjacent-rank packs, preparation compares the time to make both outgoing messages ready, the local work that can overlap those messages, and the wait before each dependent computation. It estimates head-tile waves from real document lengths in both directions. If parallel scans can repay their summary and padded communication costs, the plan places a chunk-aligned cut near the middle of the longest fragment on each rank. Otherwise it can leave crossing ends on their own so their neighbors can start earlier. When the two neighbor schedules have similar estimated cost, balanced ends favor early sends. The planner scales this preference by the smaller-to-larger fragment length ratio on its least balanced edge. Only ranks crossing a document exchange messages on the neighbor route.

The selector runs once on CPU using document lengths. Local interior selection uses tensor shape metadata on each forward. Each rank supplies different local tokens with the same head geometry and dtypes. All ranks must agree on the global offsets and execution order so that messages match. The explicit wrapper is intended for eager distributed execution.

### Rank-local pieces on interior shards

An interior shard is a full local slab whose document continues on both sides.
Interior cuts are multiples of 16 tokens. One local forward scan of the per-piece
summaries produces both the piece entry states and the exit state sent to the
right neighbor. Backward scans the saved local transitions in reverse order with
their transpose and sends one gradient to the left. Each forward owns its piece
seeds, transitions and checkpoints. Changing the cuts can change rounding.

The default takes the output head count directly from the shapes of Q and V.
Prepare creates small offset tables for the eligible counts on each interior rank.
Forward selects an integer piece count from 1 to 8 (capped at 4 for 64 or more
output heads, at `tokens // 1,024`, and at two waves of SM head tiles) that
maximizes SM wave efficiency—splitting only when efficiency improves by more
than 5% over a single piece and skipping multi-wave counts with fewer than
4,096 tokens per piece. Backward uses the geometry of its own forward,
including when forwards with different head counts share a plan.

## Reproduce the comparison

From `benchmark/linear_attention`, run the following commands on four SM100 GPUs. Replace `five` with a case listed by `--help`. The ten packed layouts cover 5–500 documents. `single` is an additional control.

```bash
torchrun --standalone --nproc-per-node=4 benchmark_kimi_cp_boundary.py --reference --case five --output timing.json
torchrun --standalone --nproc-per-node=4 check_kimi_cp_boundary.py --auto --small --case five --output small-accuracy.json
torchrun --standalone --nproc-per-node=4 check_kimi_cp_boundary.py --auto --case five --output full-accuracy.json
```

Pass `--gate safe` to benchmark the public default on raw FP32 logits sampled uniformly from [−7, −5]. Use `--gate safe-learned` to supply zero-valued FP32 `a_log` and `dt_bias`. This preserves the same decay while backward computes two additional rank-local gradients. The timings include those gradients. The caller reduces replicated parameters outside the measured step. Use `--gate matched-log` to precompute `-5 * sigmoid(g)` from the same logits before timing. Its `dg` differentiates log decay, so this isolates native gate cost and excludes the cost of an external activation and its backward. The historical default, `--gate log`, retains its original activated input distribution. Each comparison uses identical tensors on the two schedules and records the gate mode in its JSON output.

The default benchmark uses 1,048,576 global tokens, 64 heads and K=V=128. It alternates measurement order across three rounds of 30 forward-plus-backward steps per strategy, with three warmups per round and strategy. Take the maximum elapsed CUDA-event time across ranks at each step before computing quantiles. The timing command measures the develop rank-summary algorithm with real NCCL AllGather and the public automatic plan independently. The correctness harness uses a fixed two-piece AllGather reference to check every output and gradient. The reduced shape checks a full FP64 recurrence and reverse-order backward across streams. The timed-size run checks FP64 on the first two heads at sampled rank and document boundaries.

To compare compact AllGather and head exchange on the same layout, use `--compare-head-exchange` on 4, 8, 16, 32 or 64 ranks. This mode requires a layout and head count that select head exchange. Run the following from `benchmark/linear_attention` on eight SM90 or SM100 ranks. The `--use-qk-l2norm` option supplies raw Q/K to both routes and includes normalization and its derivative in the timing. Omit it for pre-normalized inputs.

```bash
torchrun --standalone --nproc-per-node=8 benchmark_kimi_cp_boundary.py --compare-head-exchange --case single --tokens 262144 --heads 64 --gate safe-learned --use-qk-l2norm --output heads.json
```

On SM100, to compare neighbor communication on the same automatic route and global layouts, use four or eight ranks. The benchmark compares separate P2P calls with batched P2P. This comparison requires a batched neighbor layout with at least one crossed edge. Use `--compare-middle` for distributed routes including AllGather. For ordinary local KDA on aligned shards, run `--local-control --case equal16` separately.

```bash
torchrun --standalone --nproc-per-node=8 benchmark_kimi_cp_boundary.py --compare-p2p --case head32 --output p2p.json
torchrun --standalone --nproc-per-node=8 check_kimi_cp_boundary.py --compare-p2p --case head32 --output p2p-check.json
```

## Compare internal schedules

The `--tune` run times fixed AllGather schedules and neighbor groupings. Its `within_3pct` field compares the selected recipe with the other timed recipes. Use `--auto` to measure the public automatic schedule against two-piece AllGather, or `--compare-middle` to include the other reference paths. For timing reports produced with `--gate log`, `matched-log` or `safe`, run `check_kimi_cp_boundary.py --report timing.json --output accuracy.json` to check the public plan against example 22 and FP64 with the recorded layout, head count and gate inputs. The same gate modes are supported by `--recipe`. For `--gate safe-learned`, use the grouped-KV FP64 tests in `test_kimi_cp_exchange.py` to check the native gate and both parameter gradients. Changing cuts or document grouping can change floating-point association.

```bash
torchrun --standalone --nproc-per-node=8 benchmark_kimi_cp_boundary.py --tune --case head32 --output timing.json
torchrun --standalone --nproc-per-node=8 check_kimi_cp_boundary.py --recipe timing.json --output accuracy.json
```

For a custom layout, pass `--offsets bounds.json` to `benchmark_kimi_cp_boundary.py` in place of `--case`. Supply the global offsets as a JSON array, set `--tokens` to its last offset and `--heads` to the common head count. Generate the report with `--tune --gate log`, then pass that report to `check_kimi_cp_boundary.py --recipe` to check the same layout and head count. This harness uses synthetic BF16 inputs, FP32 gates and beta, 128-wide equal heads and interval-16 checkpoints.

The search includes rank summaries, 2 / 4 / 8 pieces per rank and neighbor exchange with separate runs or splits at 25%, 37.5%, 50%, 62.5% and 75%. For layouts with an interior slab of at least 2,048 tokens, the search also measures head-aware interior splitting. The resulting recipe records `pieces_per_rank=None` to replay adaptive splitting. Identical end groupings are timed once. All schedules run on the same data. An extra first round selects the smallest worst relative gap to the fastest p50 and fastest p95. Three subsequent rounds independently evaluate that selection. For each percentile, `gap_pct` is the percentage by which the selected latency exceeds the fastest measured latency in those validation rounds. The two reference minima can come from different schedules. `worst_round_gap_pct` reports the largest gap to the fastest candidate in any individual validation round. The 3% threshold applies to both percentiles, pooled and in each round. Check `tuning.within_3pct`, the maximum allocated GPU memory across ranks in `tuning.peak_GiB`, and the accuracy report. The timing report contains raw per-rank durations. Peak memory includes shared inputs and metadata for all candidate plans, which stay live across measurement rounds. For deployment capacity planning, measure the chosen recipe in isolation. Calibration cost is separate from the reported steady-state times.

Use `--compare-middle` in the timing harness to compare the head-aware schedule with rank summaries, two-piece AllGather and uncut neighbor exchange. The report maps identical schedules to one measurement and records actual middle piece counts per rank. Use `--middle` in the accuracy harness for the split-versus-uncut comparison. At least one interior rank must actually select two or more pieces for the requested head count. Standalone `--profile` in the timing harness records the fixed document-boundary route.
