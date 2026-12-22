# MegaMoE backend

The private backend provides MXFP8 execution for `cudnn.moe_ep` on Rubin
SM107 and Blackwell SM100/SM103.

## Capability

- Rubin Shared Expert training forward accepts single-host EP4 or EP32
  in a direct NVLink domain. It requires CuTe DSL 4.8.1, CUDA 13, mixed CGA
  with fallback clusters, contiguous E4M3 weights, BF16 combine,
  `hidden_size % 256 == 0` and `batch_invariant=False`. No backward,
  WGrad or Combine consumer is prepared. The EP32 test uses eight nodes
  with four GPUs each. Dual-output tests passed on single-host EP4 and
  on this EP32 topology with default token-back tuning.
- On SM100, SM103 and SM107, `batch_invariant=True` selects the same MXFP8
  forward arithmetic for rollout and training. Each rank must select the
  same operand format (E4M3 or E5M2), BF16 combine, static scheduling and
  a full receive pool. SM103 requires this mode, as does SM100 inference.
- Rubin SM107 supports inference and training. Both `training_wgrad` and
  fused Combine–WGrad require E4M3 operands.
- Rubin SM107 also supports opt-in `training_backward_with_wgrad` with CuTe
  DSL Rubin TMA overrides and a CUDA 13.4 or newer compiler. The fused path
  requires contiguous native weights, `drop_on_overflow=False`, hidden and
  intermediate sizes divisible by 512, and up to eight EP ranks in one
  NVLink domain. It accepts `baseline + off`, `rolling + rank`, or Rubin `sm_specialized` (off/rank) backward
  tuning with the default `token_back_mode`.
- Blackwell SM100 supports training forward and backward. Grouped WGrad can
  consume the resulting operands.
- Rubin SM107 training backward supports epilogue and standalone combine and
  independent rank input deduplication with the baseline and rolling profiles.
  The DS3 preset requires epilogue combine and rank deduplication.
- Experimental Rubin SM dispatch requires a full training receive pool
  for both off and rank. Ordinary backward uses external push and reduction
  with a symmetric landing buffer. Fused backward uses the existing WGrad
  consumer. Both paths passed tests at EP1, EP2, EP4 and EP8.
- Blackwell backward uses epilogue combine. Rank deduplication requires
  the DS3 preset on SM100 with the qualified EP4 workload, MXFP8 combine
  and `batch_invariant=False`. SM103 requires BF16 combine and cannot use DS3.
- Rank input deduplication requires a full-topology receive pool and fewer
  than `2**22` required padded rows.
- BF16 output with BF16 or MXFP8 combine
- `hidden_size % 128 == 0`
- `intermediate_size % 256 == 0`
- `top_k <= min(32, num_experts)`
- positive `max_tokens_per_rank`, at most 65536 (the vendored routing metadata
  stores the source token index in 16 bits)
- expert-parallel group size at most 256 (the same record stores the source
  rank in 8 bits)
- on Rubin SM107, forward `fc2_bulk_store` requires `hidden_size % 256 == 0` and an explicit
  stage count within the store path's limit (4 for BF16 and 2 for MXFP8 combine
  under `epi_warps`, 8 under dispatch token-back); the vendored epilogue only
  checks these at compile time, after workspace allocation
- exclusive use of the GPU: the persistent kernels size their launch from the
  device's occupancy and deadlock when fewer clusters are resident

Forward-kernel tuning maps onto these upstream `Sm107MegaMoEMxfp8GluKernel`
parameters, which a vendor sync must keep compatible: `load_balance_mode`,
`schedule_mode`, `fc2_use_bulk`, `fc2_tma_stages`, `fallback_cluster_shape_mn`,
`preferred_cluster_count`, and `fallback_cluster_count`.
- `apply_topk_in_fc1=True`

Inference accepts BF16/FP16/FP32 or MXFP8 operands. Training accepts
BF16/FP32 or MXFP8 activation and grad-output, contiguous Int32 routing
indices, contiguous FP32 routing weights, and independent native forward and
backward weight packs. Every active routing index is a valid global expert ID;
the `-1` sentinel is reserved for private capacity-tail staging.

## Receive capacity

All four MegaMoE kernels receive the exact physical row count as
`data_token_capacity`. The raw route count in the plan identifies the
topology. The deterministic router checks the sum of actual padded expert
sizes against the complete token blocks in the pool. Batch invariance and
rank input deduplication still require a full pool. Scale-factor and ready
storage follow the kernel's physical bounds.

## Execution state

`MoeEp.prepare_training` creates one private `Mxfp8TrainingState`, which owns
only:

- prepared forward/backward kernels and compile caches;
- NVSHMEM/runtime handles;
- one local and symmetric scratch slab for the instance;
- private fixed-capacity transport and routing scratch used only during a call.

It does not own or retain caller weights, output bundles, saved forward state,
WGrad operands, weight gradients, or weight-staging bundles. No slot is
exposed by the public API.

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

## Native weights

Training has explicit contiguous and discrete native-weight specializations.
Contiguous execution accepts `MoeEpNativeForwardWeights` and
`MoeEpNativeBackwardWeights`; validation checks the exact versioned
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

## Inputs and outputs

Plain training inputs use `Mxfp8TrainingStager`. MXFP8
`BlockScaledTensor` inputs bypass quantization and copy their payload/scales
only into the symmetric transport plane required for peer addressing.

Caller outputs are borrowed for one launch:

- required FC1 preactivation is passed directly to forward and backward
  kernels;
- all forward and backward WGrad payloads, scales, and route metadata are
  required after `prepare_training()` and passed directly to the kernels;
- primary forward output, grad-activation, and dprob are stable views of the
  instance-owned symmetric storage because remote ranks address that plane;
- callers bind those exposed views into the required output bundles.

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

## Training WGrad

`mxfp8/_wgrad_compile.py` runs the vendored Rubin MXFP8 WGrad kernel
(`BlockScaledMoeWgradKernel`) over those operands in place, one launch per
GEMM:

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

## Fused backward and WGrad

`prepare_training(enable_combine_wgrad=True)` checks mode agreement across
the EP group and compiles the fused consumer. The workspace keeps stable
landing and counter storage in the symmetric slab and the device work state
and dW2 boundaries in the local slab. After the group allocates the symmetric
root, ranks coordinate peer mapping and bindings before publishing the
prepared state. A recoverable rank-local mapping failure releases the root
in the same order across the group and permits the same instance to retry.

Standalone and fused WGrad share the GEMM problem builder. Both read
MN-major dW1 A. The standalone dW1 uses `tensor_ragged` while the fused
entry requires `tensor2d` for both GEMMs. The entry validates the pair
before planning preferred and fallback clusters, reports storage sizes
and constructs the AOT signature. Preparation checks the producer layout
and regions before ranks compare their training ABI.

`training_backward_with_wgrad()` launches producer-only dGLU on the caller's
stream. The fused kernel reads its local row pool, shared route metadata,
and counts. It binds dW1 A through an MN-major view and uses the saved dW1
boundaries and this backward call's computed dW2 boundaries. The group-wide
overflow check follows the fused launch. Warm each input geometry before
Graph capture. The fused consumer can reuse its compiled callable across
active token counts within the prepared capacity.

## Overflow and distributed ordering

Each phase keeps overflow state private and applies the configured policy
before returning. The transport always truncates safely and derives the same
group-wide overflow bit on every rank from the route totals already exchanged
by the kernel, without a separate scalar collective. There is no public
`finalize_overflow`.

`TokenCommDeterministic.token_back` drains pending bulk writes to peer ranks
before the enclosing kernel reaches its CTA tail barrier. The current vendor
also includes dedicated communication CTA support. MoeEP uses fused placement
and its existing routing defaults.

One `MoeEp` instance supports only sequential work on one CUDA stream. The
implementation does not bind or validate that stream, and stable symmetric
addresses do not retain results across calls. A later call may overwrite
earlier output, grad-activation, dprob, routing, and finalizer contents.
Applications needing parallel resource isolation use multiple instances and
must still submit distributed forward/backward launches in the same instance
order with the required caller-owned CUDA-event dependencies on every EP rank.

## CUDA Graph

Preparation and first-time compilation happen before capture. Training calls
require every destination advertised by `prepare_training()` to be
caller-owned. Every input, output, saved-state, native weight, and staging
address referenced by a graph remains stable until that graph executable is
destroyed. Routing values remain dense and valid on every replay; replay adds
no value-validation work. Eager calls may change addresses between
invocations. Multiple graphs for one instance must be captured sequentially
and replayed sequentially on the same stream; they share and may overwrite the
same symmetric results.
