# SDPA Backward (SM90)

**This is an experimental API and subject to change.**

## Overview

**SDPA backward** for Hopper (`SM90`, cc 9.0), implemented with CuTe DSL primitives: TMA loads, a
producer warp, a Stats loader warp, a relay warp and two WGMMA consumer warpgroups per CTA. It
consumes the forward activations (`Q/K/V/O`), the loss gradient `dO` and the forward `Stats` (LSE) and
produces `dQ/dK/dV`.

The engine (`sdpa_bwd_sm90`, see `cudnn.sdpa.bwd.engines`) serves single-node `sdpa_backward()` graphs
built with `cudnn.pygraph`. It is offered by default and ranked after the backend's plans, so the default dispatch takes it
only when no backend plan builds; set `CUDNN_FRONTEND_ENABLE_FROST_ENGINES=1` to rank it first, or
select it from the ranked plan list (`graph.plans` / `graph.select_plan(i)`). The standalone adapter is
`cudnn.sdpa.bwd.api_dsl_sm90.SdpaBwdDslSm90`.

The kernel lives in `python/cudnn/sdpa/bwd/kernels/sm90/bprop_f16.py`; the pointer entry that chains
the launches is `prepared_host.py` beside it.

## The chain

Three launches serve every graph, five when the query-head group is split:

1. the row delta `sum_d O * dO`, which also zeroes the fp32 dQ accumulator, the turn counters and the
   key-tile tickets (shared with the SM100 chain);
2. the **key-owner kernel**: a CTA claims a 128-row key tile from its head's ticket and streams 64-row
   Q / dO tiles through a three-stage TMA ring (two stages at `D_QK = 192`, one at `D_QK = 256`) while the loader warp stages the tiles' `Stats` and delta
   rows. Its two consumer warpgroups recompute `S^T` and `dP^T`, keep `P^T` and `dS^T` in registers as the
   A operands of `dV += P^T dO` and `dK += dS^T Q`, and stage `dS^T` in shared memory. Once both halves are
   staged, each warpgroup contracts all 128 key rows into whole 64-column slabs of the step's fp32 `dQ`
   (slab `s` goes to warpgroup `s % 2`), so no partial is folded. A relay warp adds the step's dQ into the fp32 accumulator with a TMA reduction; under
   `use_deterministic_algorithm=True` it first waits until the query tile's turn counter reaches the key tile index,
   so every query tile accumulates its key tiles in index order. Tickets hand out key tiles in CTA start order, so a CTA only
   ever waits for CTAs that are already running; causal CTAs walk the query tiles from the sequence end
   down to their diagonal, unmasked CTAs walk them upward, and the query heads of a group interleave
   inside the walk. Consecutive CTAs take consecutive key tiles of one head, so the CTAs resident together share
   that head's Q, dO and dQ lines in L2. dK and dV accumulate in registers and are stored once. At `(D_QK, D_V) = (192, 128)` each
   64-row query step is recomputed in two 32-column halves, which keeps the dK accumulator and the resident tiles inside the register and
   shared-memory budget. At `(D_QK, D_V) = (256, 256)` every key tile becomes two work items, one per 128-column
   head-dim half: each recomputes `S^T` and `dP^T` over the whole head and owns its half's columns of dK, dV and dQ, so
   its accumulators match D128's. The halves add into disjoint dQ columns and keep separate turn counters and tickets,
   so the deterministic order holds per half.

   **Split query-head group (default request only).** A GQA grid of `B * H_kv * ceil(S_kv / 128)` CTAs (twice that
   at D256) can leave most of the SMs idle when `H_kv` is small. A default request then splits every key tile's group
   of `H_q / H_kv` query heads across `splits` CTAs: a divisor of the ratio, picked by a greedy schedule of the grid
   (`d128_contract.relay_group_splits`) and only when it is predicted to save at least 10%. Each CTA walks its share of
   the heads and stores fp32 dK and dV partials in its own plane instead of the outputs. The split follows the batch
   count and sets the dK / dV summation order, so a deterministic request never splits. The ticket hands out key tiles
   key-tile-major, so a query head's key tiles are still claimed in index order;
3. the **dQ cast** from the fp32 accumulator to the output type;
4. with a split group, one **fold** each for dK and dV that sums the partial planes in plane order and converts.

With `use_deterministic_algorithm=True` every reduction has a fixed summation order, so repeated executions
return identical bits. The default request adds each step's dQ as soon as it is staged, without the turn wait, as the
backend's default does: dK and dV still repeat bitwise (each key tile owns its rows), dQ's last bits may vary between
runs. The workspace holds the
fp32 dQ accumulator and the fp32 delta rows over the 128-row-rounded `S_q`, then one int32 turn counter
per (batch, query head, 64-row query tile) and one ticket per (batch, query head), both doubled at D256 (one set per half),
and with a split group the fp32 dK and dV partial planes, `(B * splits, S_kv rounded to 128, H_kv, D)` each
(`d128_contract.relay_workspace_layout`); always query the plan's size. Repeatability and batch
invariance are recorded in `docs/operations/determinism.md`.

## Supported declarations

* cc 9.0 only, `nvidia-cutlass-dsl >= 4.8`;
* dense `Q/K/V/O/dO/dQ/dK/dV` in any non-overlapping B/H/S stride order with the head dimension contiguous and
  16-byte outer pitches, so TransformerEngine's packed `bs3hd`, `sb3hd` and `bs2hd` views bind as they are (gradients
  may interleave in one buffer); contiguous FP32 `Stats` of shape `(B, H_q, S_q, 1)`;
* `(D_QK, D_V)` in {(64, 64), (128, 128), (192, 128), (256, 256)}; BF16 or FP16 throughout;
* MHA, or GQA / MQA with an integral head ratio (a CTA walks the group's query heads, or its share of them when the group is split);
* positive sequence lengths with unmasked or top-left causal attention, or bottom-right causal attention when `S_q <= S_kv`. For bottom-right alignment query `i` sees keys through `i + S_kv - S_q`, including partial tiles;
* batch and query-head counts of at most 65535;
* any finite `attn_scale`, zero and negative included, declared on the graph or as a pass-by-value FP32
  `(1, 1, 1, 1)` tensor read at every execute.

Declined by name: packed THD / ragged offsets, padding masks, sliding windows,
bias / dBias, sinks / dSink, dropout, larger batch or query-head counts, other head dimensions and dtypes.

A second engine on this part, `sdpa_bwd_sm90_f16_two_subgroup`, lists after this one and serves eight-aligned head
pairs (any pair up to `(256, 256)`; `256 < D_QK <= 576` with `D_V <= min(D_QK, 512)`), packed THD graphs, padding
masks and windows. Up to `(256, 256)` it also serves sinks / dSink, and bias / dBias on dense graphs; see the
[SM90 support page](https://github.com/NVIDIA/cudnn-frontend/blob/develop/python/cudnn/sdpa/frost/support/sm90.md).

## Execution contract

Inputs, outputs and workspace must stay on the declared CUDA device; gradient outputs must not share an
address with each other or any input, and the workspace must not overlap any operand. Execution binds the current
buffers and stream, initializes its scratch each time, performs no allocation, layout copy or
device-to-host read, and supports CUDA-graph capture and replay.
