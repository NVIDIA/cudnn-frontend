# MegaMoE backend

The private backend implements [`cudnn.MoeEp`](../../../../docs/operations/moe_ep.md).
`MoeEpConfig.batch_invariant=True` selects the vendored
`BatchInvariantMegaMoE` factory. `MoeEp.__call__` runs rollout without
training stores. Where supported, `MoeEp.training_forward` uses the same
forward arithmetic and saves auxiliary tensors for training.

## Capability

This matrix describes the vendored backend. Training with
`compute_format=MoeFormat.NVFP4` uses a separate implementation in
`_nvfp4_training.py`, including the optional TRT-derived fused forward.
Its EP1/EP8 contract is independent of the Rubin MXFP8 dispatch limits.

### Batch-invariant execution

The [public format table](../../../../docs/operations/moe_ep.md#batch-invariant-formats)
uses `operand_format` for the weights. `activation_format=None` uses the same
format for activations. The table below gives the required multiples of
`hidden_size` (H) and `intermediate_size` (I) and the maximum EP group size.
All rows use BF16 combine and default to BF16 output on Blackwell SM100/SM103
and Rubin SM107 unless indicated. `MXFP8` denotes E4M3.

| Weight format | Activation format | H | I | Max EP | Supported calls |
| --- | --- | --- | --- | --- | --- |
| `MXFP8` or `MXFP8_E5M2` | Same as weights | 128 | 256 | 256 | Rollout, training forward and backward |
| `BF16` | `BF16` | 32 | 64 | 256 | Rollout and training forward |
| `NVFP4` | `NVFP4` | 64 | 64 | 256 | Rollout |
| `MXFP4` | `MXFP4` | 128 | 128 | 256 | Rollout on SM107 only |
| `MXFP4` | `MXFP8` | 128 | 128 | 256 | Rollout |
| `NVFP4` | `BF16` | 32 | 64 | 32 | Rollout (W4A16) |
| `MXFP8` or `MXFP8_E5M2` | `BF16` | 32 | 64 | 32 | Rollout (W8A16) |

- Matching MXFP8 means both operands use E4M3 or both use E5M2. Matching
  MXFP8, W8A16 and BF16 pointwise experts require `apply_topk_in_fc1=True`.
- [BF16 pointwise experts](../../../../docs/operations/moe_ep.md#bf16-pointwise-experts)
  use a single FC1 projection without gate/up interleaving. Only these experts
  accept `output_format=MoeFormat.FP32` for the final ordered sum.
- All rows require 128-row token and scale padding and room for every
  route. BF16, FP4 and mixed formats require `physical_recv_pool_rows=None`,
  default forward tuning and `GATE_THEN_UP` FC1 weights.
- W4A16 and W8A16 require a single NVLink domain and a CuTe DSL CUDA
  compiler of at least 13.2 and 13.0, respectively. The Int32 route table
  byte offsets require `4 * max_tokens_per_rank * top_k * num_experts <= 2**31`.

### Shared limits

- Use equal, contiguous expert shards. `num_experts` must be divisible by
  the EP size and `1 <= top_k <= min(32, num_experts)`.
- Set `max_tokens_per_rank` in `[1, 65536]`. The routing record reserves 16
  bits for the source token index and 8 bits for the source rank. The
  256-rank limit describes the metadata capacity. EP2+ also needs NVSHMEM
  and direct peer access between every pair of ranks.
- Every active routing index must be a global expert ID in
  `[0, num_experts)`. Private capacity-tail staging reserves `-1`.
- Use the GPU exclusively. The persistent kernels size their launch from
  device occupancy and can deadlock if fewer clusters are resident.

### Matching MXFP8 only

The `mxfp8` package handles these formats. W8A16 uses the mixed-format
backend even when its weights are MXFP8.

- With batch invariance, use static scheduling, `epi_warps`, no mixed CGA
  or FC2 bulk stores, `token_in_flag_batch=1` and `epi_flag_batch` of
  `(1, 1)` or `(4, 2)`. Leave `group_hint` unset or use the resident cluster
  count. An explicit receive pool must fit all routes including padding.
- With `batch_invariant=False`, only matching E4M3 (and Blackwell W4A8
  `MXFP4_MXFP8`) is supported. SM107 supports inference and training, while
  Blackwell SM100 and SM103 support training. The same H, I, EP and top-k
  placement limits apply. Combine may use BF16 or MXFP8 with BF16 output.
- SM107 with E4M3 supports `training_wgrad` and
  [fused Combine–WGrad](#rubin-fused-backward-and-wgrad). Blackwell SM100 and SM103
  support `training_wgrad` for MXFP8 E4M3 and W4A8 operands via the Blackwell
  grouped WGrad kernel, plus W4A8 `enable_inline_wgrad`.
- Rubin Shared Expert training forward accepts EP4 or EP32
  in a direct NVLink domain, including EP4 across hosts. It requires public
  CuTe DSL 4.8.1 or 4.9.0 with the CUDA 13 compiler, mixed CGA with
  fallback clusters, contiguous E4M3 weights, BF16 combine,
  `hidden_size % 256 == 0` and `batch_invariant=False`. No backward,
  WGrad or Combine consumer is prepared. Dual-output tests with default
  token-back tuning passed on EP4 (one host with four workers or two
  hosts with two workers each) with both versions. EP32 (eight hosts
  with four workers each) was tested with 4.8.1 only.
- Rubin SM107 training backward supports epilogue and standalone combine and
  independent rank input deduplication with the baseline and rolling profiles.
  The DS3 preset requires epilogue combine and rank deduplication.
- Experimental Rubin SM dispatch requires a full training receive pool
  for both off and rank. Ordinary backward uses external push and reduction
  with a symmetric landing buffer. Fused backward uses the existing WGrad
  consumer. Both paths passed tests at EP1, EP2, EP4, EP8 and EP16.
- Blackwell backward uses epilogue combine. Rank deduplication uses the
  `"rank_dedup"` preset (alias `"ds3_ep4_pattern"`), supporting BF16 and
  MXFP8 combine on SM100 and SM103 when `intermediate_size <= 3840`.
- For rank input deduplication, the frontend requires a receive pool that
  fits all padded routes and contains fewer than `2**22` rows.
- Forward `fc2_bulk_store` requires `hidden_size % 256 == 0`. Explicit
  depths are limited to 4 stages for BF16 combine or 2 for MXFP8 combine
  under `epi_warps`, and 8 under dispatch token-back. SM100 requires MXFP8
  combine for bulk stores.

Keep the upstream `Sm107MegaMoEMxfp8GluKernel` tuning parameters compatible
when syncing the vendor sources. These include `load_balance_mode`,
`schedule_mode`, `fc2_use_bulk`, `fc2_tma_stages`, `fallback_cluster_shape_mn`,
`preferred_cluster_count` and `fallback_cluster_count`.

## Receive capacity

All four MegaMoE kernels receive the exact physical row count as
`data_token_capacity`. The raw route count in the plan identifies the
topology. The deterministic router checks the sum of actual padded expert
sizes against the complete token blocks in the pool. Batch invariance and
rank input deduplication still require a full pool. Scale-factor and ready
storage follow the kernel's physical bounds.

Routed Rubin training keeps the same router CTA geometry in forward and
backward. The backward router reuses saved FC1 rows by position within an
expert. A different CTA split can permute those rows even when forward
output is unchanged. Ordinary rollout retains automatic router tuning.

## Execution state

Rollout prepares its resources lazily. Training requires a collective
`MoeEp.prepare_training()` before the first `training_forward()`. One
instance can run both roles sequentially. Rollout returns a fresh tensor,
BF16 by default. BF16 pointwise experts can request FP32 output.
Training returns the active rows of the instance's symmetric output,
which a later training call can overwrite.

### BF16, FP4 and mixed formats

`BatchInvariantForwardBackend` in `_bi_forward.py` creates a separate
`_ForwardPlan` for each role. Only BF16 has a training plan. Each plan
owns a compiled kernel, a runtime handle, local and symmetric workspace,
peer mappings and a `BiWeights` cache. The EP ranks agree on the kernel
configuration and workspace requirements before allocating symmetric
storage. Preparing one role leaves the other role's storage intact.

Multi-rank training uses a fresh namespace in the EP process group's
host store for each preparation. The final rendezvous follows local
stream synchronization so that every peer has finished zeroing its
symmetric root before the first launch. It can report a local stream
error without issuing another CUDA collective. The same rendezvous
reports rollback status if preparation fails earlier. Each rank records
its local result, then uses the store's atomic compare_set to settle the
attempt. Only matching successful results from all ranks permit a commit.
A timeout proposes an abort. The first decision is final, even if the last
arrival races the timeout. The last reader can remove the decision and
votes. Missing readers may leave keys under an unused prefix. A failed state
can be retained for teardown only. Close releases the workspace before
the runtime lease and keeps the owner of an incomplete cleanup.

Opt-in shared forward prepares the Rubin CTA-Sp entry with forward resources
only. The shared GEMM reuses the local activation payload and binds the
caller's blocked E8M0 scale tensor directly. The shared column quantizer
reads compact tiles with H/32 columns. The transport may pad its row
stride to 16 scale bytes. Never pass the transport scale buffer as blocked
storage. The caller must keep both encodings consistent across replays.

Bind the local BF16 FC2 destination directly to `out.shared_output`.
Its 256-bit stores require a 32-byte aligned destination. The routed
output retains its separate 16-byte alignment requirement.
The routed Top-K tail writes only `out.output`. The caller controls any
addition or gating. Avoid inserting a scale conversion or output add in
the frontend. Profile caller-side packing and combination separately. Keep the two destinations and all saved tensors
disjoint. Verify each branch separately, including overflow and empty ranks.

For EP2+, rollout and BF16 training forward have independent first-launch
preflights. The API coordinates request validation across ranks. The plan
then coordinates weight packing and input staging. Only after every rank
completes both stages does the plan set `ep_launch_ready` and launch the
kernel. The backend's `inference_launch_ready` reflects only the rollout
plan. Later calls for a ready role skip the one-time host coordination.

After a coordinated preflight rejection, correct the inputs and retry
the same call on every rank. Even if packing failed after successful
request validation, the affected role coordinates request validation
again on retry. This guarantee excludes collective failures, failed
cleanup and errors after peer-visible execution starts.

### Matching MXFP8 state

`Mxfp8Backend` keeps its inference adapter and workspace separate from
`_Mxfp8TrainingState`. On the first distributed inference launch, ranks
exchange local preparation errors with the configuration signature. They
coordinate workspace allocation, staging and compilation before writing
to peers. A failed first pack leaves the inference request preflight
active for retries.
The training state owns prepared forward and backward
kernels, compile caches, runtime handles, local and symmetric workspace
and fixed-capacity transport and routing scratch. Callers retain the
native weights, output bundles, saved forward state, WGrad operands,
weight gradients and staging bundles.

## BF16, FP4 and mixed-format inputs and outputs

Rollout accepts logical FC1 weights of shape `(E_local, H, 2I)` for gated
experts or `(E_local, H, I)` for pointwise experts. FC2 weights have shape
`(E_local, I, H)`. Use plain BF16 tensors for BF16 weights and
`BlockScaledTensor(axis=1)` in the configured format for quantized
weights. `_bi_weights.py` packs gated FC1 into alternating 16-column gate and up
strips and applies the same permutation to the scales.

- NVFP4 uses one E4M3 scale per 16 values. Block scales carry the full
  dequantization factor. Global multipliers are fixed at one.
- MXFP4 and MXFP8 use one E8M0 scale per 32 values. Both FP4 formats pack
  two E2M1 values per byte along axis 1, low nibble first.
- BF16 activation paths consume a plain BF16 tensor. Quantized activation
  paths quantize a plain BF16 input internally or copy the payload and
  scales of a matching axis-1 `BlockScaledTensor`.
- Rollout and BF16 training accept Int32 or Int64 indices and floating
  routing weights. Staging uses Int64 indices and FP32 weights. Ranks
  with zero tokens still participate in the launch.

BF16 training requires `training_weight_storage_mode=CONTIGUOUS` and
`enable_combine_wgrad=False`. Pass the logical tensors in
`MoeEpForwardWeights(fc1, fc2)`. The forward output bundle has three
required fields. Bind `output` to `training_symmetric_buffers()["output"]`
and allocate two non-overlapping BF16 tensors using the requirements
returned by `prepare_training()`. `fc1_preact` holds raw FC1 values in
gate/up strips of 16 for gated experts or in projection order for pointwise
experts. `fc1_a` holds dispatched activations. Both use
padded expert segments. Leave `fc1_sfa`, `valid_route_counts` and
`expert_offsets` unset.

## Matching MXFP8

### Native weights

Inference accepts plain BF16, FP16 or FP32 tensors or matching MXFP8
operands. `GATE_UP_INTERLEAVED_32` requires a prequantized FC1 weight.
Training and native packing require `GATE_UP_INTERLEAVED_32`.

Contiguous training accepts `MoeEpNativeForwardWeights` and
`MoeEpNativeBackwardWeights`. Validation checks the exact versioned
`layout_id`, shape, stride, dtype, alignment, and device.

Discrete execution accepts `MoeEpNativeDiscreteForwardWeights` and
`MoeEpNativeDiscreteBackwardWeights`. Each role supplies caller-owned CUDA
`int64[E_local]` payload and scale pointer tables. The launch adapter passes
their addresses directly to the specialized kernel without allocation, copy,
refresh, or persistent binding. Pointee shape/stride/extent and table/pointee
lifetime remain caller contracts. Discrete backward uses dedicated layout IDs
because upstream consumes physical row-major GEMM `(N, K)` payloads rather
than the contiguous ABI's transposed tensor layouts.

`materialize_forward` and `materialize_backward` are allocation-free fallback
transforms. They write only caller-provided staging bundles and return native
packs that alias those destinations.

### Training inputs and outputs

Training accepts contiguous Int32 routing indices and contiguous FP32
routing weights. `Mxfp8TrainingStager` quantizes contiguous BF16 or FP32
activation and grad-output tensors. Matching MXFP8 `BlockScaledTensor`
inputs bypass quantization and copy their payload and scales into the
symmetric transport plane required for peer addressing.

Callers bind the primary output, grad-activation and dprob to stable views
of the instance's symmetric storage because remote ranks address that
plane. The kernels use the caller's FC1 preactivation, WGrad payloads and
scales, and route metadata directly. Keep those tensors alive through
their last consumer.

Standalone top-k reduction uses persistent pre-reduction data and scale
planes without clearing them between launches. Dense, non-overflow routing
must completely overwrite every active `(token, top-k slot)` before reduction.
Capacity-tail rows are unspecified and never copied to caller outputs.

The producing kernels already expose the final grouped-WGrad scale carriers
when token and scale-factor padding are both 128. Caller E8M0 matrices are
viewed through the producer's flat or matrix signature, so no scale expansion
kernel is launched. FC1-B remains gate/up-interleaved, and FC1-A/FC2-A use
legal transpose views without physical transpose copies. Every in-segment
padding row the producers write has a zero payload and finite scales.

### Training WGrad

Blackwell uses the grouped CuTe DSL WGrad kernels for MXFP8 E4M3 and W4A8.
Contiguous W4A8 can keep the operands in the plan with
[`enable_inline_wgrad=True`](../../../../docs/operations/moe_ep.md#w4a8-inline-wgrad).

#### Rubin WGrad

`mxfp8/_wgrad_compile.py` runs the vendored Rubin MXFP8 WGrad kernel
(`BlockScaledMoeWgradKernel`) over those operands in place, one launch per
GEMM.

- dW1 reads `fc1_a` and `fc1_b`, both token-major with each expert one
  contiguous block, through the `tensor_ragged` input order (per-expert TMA
  bounds).
- dW2 reads `fc2_b`, which is K-major with the global pool pitch `(1, P)`.
  Only the `tensor2d` input order addresses that layout, and it lets an
  expert's last K tile run past the segment. The K tile is therefore fixed at
  the 128-row token padding.
- Each scale carrier is passed as a zero-copy `(round_up(rows, 128), P / 32)`
  view of its leading storage.
- The tile is the largest of 512x256, 256x256, 256x128 and 128x128 that
  divides M and N, so no TMA box is clipped and the kernel needs no readable
  tail after any plane.

The plan, its 128-byte-aligned local workspace region and its ABI facts are
created in `prepare_training()` only when the installed DSL has Rubin TMA
descriptor overrides (`_cutedsl.rubin_wgrad_cutedsl_error`). Kernels compile
lazily per output specialization through `aot_compile()` (dynamic token
extent), and a first compile during capture raises.

### Rubin fused backward and WGrad

`training_backward_with_wgrad` requires CuTe DSL Rubin TMA overrides, a
CUDA 13.4 or newer compiler, contiguous native E4M3 weights,
`drop_on_overflow=False`, H and I divisible by 512, and direct peer access across
the EP group in one NVLink domain. Use the default `token_back_mode` with
`baseline + off`, `rolling + rank` or `sm_specialized` with off or rank
deduplication. The SM and rank-deduplicated modes require a full pool.

`prepare_training(enable_combine_wgrad=True)` checks mode agreement across
the EP group and compiles the fused consumer. The workspace keeps stable
landing and counter storage in the symmetric slab and the device work state
and dW2 boundaries in the local slab. After the group allocates the symmetric
root, ranks coordinate peer mapping and bindings before publishing the
prepared state. A recoverable rank-local mapping failure releases the root
in the same order across the group and permits the same instance to retry.

Standalone and fused WGrad both read MN-major dW1 A. Standalone dW1 uses
`tensor_ragged`. The upstream `CombineWgradKernel` builds both `tensor2d`
GEMMs from one problem with a global expert count and explicit MN layout.
FE checks the producer regions, pool padding and device counter bounds
before ranks compare their training ABI. Dynamic AOT binds the EP-sized
mapper as one tuple. Only the dX view is sliced to the local token count.
The peer-visible landing buffer retains the maximum per-rank capacity,
including when the local rank has no tokens.

`training_backward_with_wgrad()` launches producer-only dGLU on the caller's
stream. The fused kernel reads its local row pool, shared route metadata,
and counts. It binds dW1 A through an MN-major view and uses the saved dW1
boundaries and this backward call's computed dW2 boundaries. The group-wide
overflow check follows the fused launch. Warm each input geometry before
Graph capture. The fused consumer can reuse its compiled callable across
active token counts within the prepared capacity.

## Overflow and distributed ordering

Matching MXFP8 and BF16 keep overflow state private and apply the configured
policy before returning. The transport derives the group-wide overflow bit
from the route totals exchanged by the kernel, without a separate scalar
collective. FP4 and mixed-format rollout use a full receive pool.

`TokenCommDeterministic.token_back` drains pending bulk writes to peer ranks
before the enclosing kernel reaches its CTA tail barrier. The current vendor
also includes dedicated communication CTA support. MoeEP uses fused placement
and its existing routing defaults.

Run one instance sequentially on one CUDA stream. Consume or copy shared
results before the next call can overwrite them. With multiple instances,
use CUDA events to enforce the same device execution order on every EP
rank. Matching host submission order alone cannot enforce that order.

Close instances explicitly outside capture after the last GPU use. Release
workspace and peer mappings before their runtime handles. The default
runtime manager retains the idle process binding. Keep the EP group alive
until coordinated runtime shutdown. If owned runtime finalization fails
during explicit shutdown, the failing process blocks reuse and repeated
shutdown. The guard is process-local. The caller must stop the affected
group and restart its workers before reuse, even on ranks that returned
successfully. Do not retry finalization or start a new collective to
diagnose a failed shutdown.

## CUDA Graph

Prepare and warm up each role and specialization eagerly before capture.
Bind the instance-owned symmetric views and supply the remaining training
destinations from `prepare_training()`. Keep all captured addresses stable
for the graph's lifetime. Replay skips Python validation, so updated route
values must remain dense and valid.

Rollout and BF16 training forward cache packed weights independently. A
change of source tensors or versions triggers eager repacking. Weights
without PyTorch version counters require repacking on every eager call
and cannot be captured. Warm up with the same versioned tensors and keep
them unchanged through replay. Each distinct captured pack stays alive
until `MoeEp.close()`, even if eager calls replace the current pack or the
graph is destroyed. Matching MXFP8 training uses caller-owned native packs.

Capture and replay multiple graphs for one instance sequentially on the
same stream. Graphs for the same role share workspace and can overwrite
the same symmetric results. Finish all replays before closing the instance.
