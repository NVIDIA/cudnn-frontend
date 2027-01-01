<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Convolution graph engines

`frost_conv_fprop` serves rank-5 SM100 dense/block-scale convolution. `conv_depthwise`
adds plain 2D depthwise convolution in slot 1 of the same engine family.
`conv_small_dense` adds small-spatial dense 2D convolution in opt-in slot 2.


`conv_low_channel` adds low-channel 2D convolution in opt-in slot 3 (20803).
Enable available engines with `CUDNN_FRONTEND_ENABLE_FROST_ENGINES=1`.

Dense convolution needs 16-byte channel rows: C must be a multiple of 8 for
FP16/BF16 input, 4 for FP32 and 16 for FP8, and K likewise for the output
dtype. C need not fill the 128-byte mainloop channel tile: TMA zero-fills the
rest of a partial final tile, and the compiled artifact reuses across aligned
and partial-tile channel counts. BF16 C96 with K96 or K192 stays limited to
its qualified causal geometry.

## Dense forward scaling and residual fusion

`frost_conv_fprop` recognizes optional FP32 accumulator scaling and residual
addition on rank-5 dense convolutions, optionally followed by one supported
unary epilogue:

```text
X ───┐
     CONV_FPROP ── [MUL/SCALE alpha] ──┐
W ───┘                                 │
                                     [ADD] ── [UNARY] ── Y
C ──────────────── [MUL/SCALE beta] ───┘
```

All six combinations (`conv`, `alpha * conv`, `conv + C`, `conv + beta * C`,
`alpha * conv + C`, `alpha * conv + beta * C`) are admitted with either `mul`
or `scale` and either binary operand order. Compilation specializes only on
coefficient presence `(has_alpha, has_beta)` — four variants total — so
`conv + C` (implicit `beta = 1.0`) shares the explicit-beta artifact, and
changing scalar values, declaration types, or `C`/`Y` aliasing causes zero
recompilation.

- **FP32 host scalars (`alpha`, `beta`)**: Materialized, pass-by-value,
  singleton rank 1–5 scalars with effective FP32 (`FLOAT`) descriptor dtype and
  no ragged offset or reordering. Supported declaration forms are explicit
  `tensor(..., is_pass_by_value=True)` (caller binding required),
  `tensor_scalar(float_value, RUNTIME_PARAM)` (reads the normalized binding or
  graph-owned default; an explicitly supplied empty buffer raises `ValueError`
  instead of substituting the default), and
  `tensor_scalar(float_value, COMPILE_TIME_CONST)` (uses the declared float
  value and ignores caller overrides). When graph I/O is BF16/FP16/FP8, call
  `.set_data_type(cudnn.data_type.FLOAT)` on `tensor_scalar`. Integer embedded
  values and device-resident scalars decline.
- **Layouts and precision**: `X`, `W`, `Y`, and residual `C` must be
  materialized rank-5 compact channels-last device tensors with 16-byte address
  and channel-row alignment and no ragged offsets or reordering. `C` must match
  `Y`'s declared shape, dtype, and stride. Convolution, binary pointwise, and
  unary epilogue compute and all virtual intermediates must be FP32.
- **Zero-beta semantics**: When a residual is present, `beta * C` always loads
  and multiplies `C`, including runtime `beta == 0.0`, preserving IEEE NaN
  propagation (`0 * NaN` and `0 * Inf`) before the unary epilogue. When no
  residual is present, the source-load path is compiled out and `Y`'s prior
  contents are unread.
- **Aliasing and overlap**: `C` and `Y` may use completely disjoint storage or
  alias identically (same address, shape, dtype, and stride) via distinct graph
  tensor descriptors. Partial overlap between `C` and `Y`, any overlap between
  `Y` and `X`/`W`, and any overlap between used workspace and device operands
  raise `ValueError` before launch. Read-only operands (`X`, `W`, `C`) may
  share storage, and disjoint views of one allocation are allowed.
- **CUDA Graph capture**: Host scalars are read directly from host memory at
  enqueue/capture time with no device-to-host copies or synchronization and
  passed by value into the kernel. Captured graphs keep the host scalar values
  observed at capture time; eager execution reads updated host bindings on
  every call.
- **Architecture and unsupported variants**: Dense scaling and residual fusion
  targets SM100 and SM103 with `nvidia-cutlass-dsl >= 4.9`. BF16 C96/K96 and
  C96/K192 causal 3x3x3 convolutions remain SM100-only and permit scaling and
  residual addition while continuing to decline unary epilogues. Block-scale
  (NVFP4) convolutions, terminal block-scale quantization, activation before
  residual addition, materialized or fanned-out intermediates, broadcast
  residuals, and execute-time shape/stride overrides decline cleanly so cuDNN
  remains eligible.

## Depthwise support

`conv_depthwise` uses FP32 accumulation with FP16 or BF16 input, weight and
output. It requires compact channels-last storage, channel multiplier one,
square 3x3 or 5x5 filters, cross-correlation, equal spatial strides of 1 or 2,
dilation one, and symmetric pre/post padding of 0, 1 or 2 per spatial axis.
The initial size envelope is N=1..32, C=32..1152, H=7..384, W=7..640;
rounded launch and halo arithmetic must also fit signed 32-bit indexing.
Vector configurations require channels divisible by their vector width.

The supported GPU targets are SM100, SM103 and SM107. The installed DSL is
checked before kernel import: DSL 4.8.0 or later, a CUDA 13 compiler, and the
`sm_107a` target with a compatible compiler on SM107. The support check
reports unmet compiler requirements. Unsupported requests remain available to cuDNN.
SM103 uses SM100 placement thresholds; current-backend SM103 correctness,
determinism and placement requalification remain follow-ups.

Depthwise serves plain convolution. Bias, residual add and ReLU decline.

## Small-spatial dense support

`conv_small_dense` serves forward cross-correlation with groups one and compact
channels-last FP16 or BF16 operands. Accumulation and virtual intermediates are
FP32; only the final output is converted to the operand dtype. The accepted
suffix is optional channel bias, then optional full-output residual, then
optional default ReLU. Auxiliary operands have the same dtype as the image.
Observable intermediates, other operation orders, activation attributes and
mixed precision decline.

Direct and vectorized-direct recipes skip weights at out-of-image taps, so a
NaN or Inf weight can leave padded-edge outputs finite where other recipes
and the reference produce NaN. Finite inputs are unaffected.

The size envelope is N=1..8, H/W=4..16, Ci=64..512, Co=4..160, square 1x1 or
3x3 filters, equal spatial strides of 1 or 2, dilation one and symmetric
pre/post padding of 0 or 1 per axis. Vector kernels additionally require input
channels divisible by their vector width. All rounded launch and halo offsets
must fit signed 32-bit indexing.

The direct kernels target SM100, SM103 and SM107. The register-MMA split-K
kernel additionally targets SM90 and requires even output channels and at
least one reduction tile per split. Native compiler and target checks run
before importing any kernel. On SM90 and SM103, default placement keeps cuDNN first for
every graph; the engine remains available through explicit engine/knob selection
or autotune. SM103 is admitted without native local runs; native compile/execute
evidence comes from the PR's FE GPU CI SM103 convolution lane.

Explicit replay supplies `KERNEL_CFG` plus every tuning axis for that module.
Only the following eleven combinations are admitted; other combinations of
individually in-range values decline. The tuple columns follow the listed axes.

| KERNEL_CFG | Module | Public axes | Admitted tuples |
| --- | --- | --- | --- |
| 0 | `tree_reduction` | TILE_ROWS, BLOCK_SIZE, LOAD_SIZE, ARRAY_SIZE_PER_THREAD | (16,32,4,4), (16,32,8,4), (8,32,8,4) |
| 1 | `direct_reduction` | TILE_ROWS, BLOCK_SIZE | (16,64), (32,128), (32,32) |
| 2 | `vectorized_direct_reduction` | TILE_ROWS, BLOCK_SIZE, LOAD_SIZE | (32,32,8) |
| 3 | `implicit_gemm_split_k` | WARPS_M, WARPS_N, TILE_ROWS, TILE_COLS, SPLIT_K, LOAD_SIZE, BLOCK_SIZE | (1,1,16,32,16,1,128), (1,2,16,16,8,2,128) |
| 4 | `pointwise_prefetch` | TILE_ROWS, BLOCK_SIZE, LOAD_SIZE | (16,128,4), (4,128,8) |

For reductions, TILE_ROWS is the lanes reducing one output, BLOCK_SIZE the
CTA threads, LOAD_SIZE the input vector width and ARRAY_SIZE_PER_THREAD the
independent accumulator count. For split-K, WARPS_M/N give the warp grid,
TILE_ROWS/COLS each warp's output tile, SPLIT_K the partial count, LOAD_SIZE
the epilogue vector width and BLOCK_SIZE the epilogue CTA threads. All five
modules use the `SmallDense` entry class.

Variant 1 handles scalar input-channel tails; other direct variants require
Ci divisible by LOAD_SIZE. Variant 4 requires 1x1/stride1/padding0. Variant 3
requires even Co and at least SPLIT_K reduction tiles of sixteen elements.
Leading placement is restricted to the preferred complete configuration inside
the public training envelope: the size ranges above, eight-aligned Ci and equal
spatial padding. Other supported declarations and alternate knobs trail cuDNN.

Automatic recipe choice uses per-sample geometry, independent of N throughout
the supported batch range. Placement evaluates the former total-work limits at
the maximum supported batch of eight: Co below 128 and at most 8192 output
elements per sample for 1x1/stride1/padding0, or 2048 otherwise. Legal shapes
outside these measured regions remain available explicitly and through autotune.

The knobs retain the declared convolution, suffix order and FP32 compute
precision. Like ordinary graph FROST GEMM's `SPLIT_K_SLC`, they can reassociate
FP32 sums, so choosing a different complete knob record can change output bits.
Fixed-recipe repeatability and batch invariance do not promise byte equality
across autotuned recipes or backend fallback plans. A caller needing identical
bytes across plan retuning must retain the complete engine/knob record.

Direct configurations use zero workspace. Split-K configurations reserve
`4 * splits * N * Ho * Wo * Co` bytes, rounded to 128 bytes, in caller-provided
workspace. Every partial is overwritten before the final reduction on the
caller stream. Build and execution allocate no device storage, perform no
copies or synchronization, and bind current input/output addresses. Pointers
must be 16-byte aligned, scratch 128-byte aligned; output cannot overlap any
input or scratch. Runtime shape/stride overrides decline.

The public training, hold-out and validation grids are disjoint by geometry.
Seed 2088001 generated 32/12/16 geometries respectively, each mirrored in
FP16/BF16. The generator reserves six N/Co boundary neighborhoods per split,
then samples the supported ranges with long-reduction coverage for split-K;
geometry deduplication spans all three splits. The frozen JSON files are the
reproducible inputs, and only the 64-case training grid fits the selector.
The benchmark measures actual automatic opt-in off/on, including fallback and
losses, with explicit configurations reported separately. Run it from the
repository root:

```bash
python benchmark/conv/frost/benchmark_small_dense.py \
  --grid benchmark/conv/frost/small_dense_validation.json \
  --mode captured --samples 11 --iterations 50 --warmup 10 \
  --output small_dense_results.json
```

Timing uses external CUDA events in captured replay, with warm caches and
512 MiB eviction outside the measured interval. All arms check numerical
output and changed-input replay. `--sweep-configs` is restricted to the public
training grid. On SM100/107, selection and placement use size rules fitted
on that grid; only the preferred measured configuration can lead cuDNN. Other candidates
and unqualified regions trail, retaining backend fallback.

## Placement and measurement

Placement uses broad size rules in `placement.py`, fitted from public
synthetic CUDA-graph timings. Small outputs and BF16 5x5 stride-1 regions with
measured losses trail cuDNN. Only the first measured candidate can lead;
unmeasured regions and alternate candidates trail. An independent public
validation grid checks automatic opt-in off/on without refitting the rules.
Aggregate replay gains do not promise a gain on every shape or faster eager
execution; Python execution overhead remains follow-up work.

Run the shipped public benchmark from the repository root:

```bash
python benchmark/conv/frost/benchmark_depthwise.py --output depthwise_results.json
```

It measures automatic opt-in off/on and explicit depthwise, using eager wall
time and CUDA-graph GPU replay with warm and 512 MiB-flushed caches. Each arm
checks numerical output and changed-input replay. The default is a 45-cell
public hold-out; the independent 120-cell grid (seed 208791812) is
`benchmark/conv/frost/depthwise_validation.json`. Pass its path with `--grid`
to reproduce the automatic-routing qualification.
Use `--case <id> --samples 3 --iterations 5` for a smoke run. Results retain
per-shape identities, selected configurations and runtime information. There
is no original-kernel or tuned-backend arm. Compare ratios within one GPU
allocation; absolute times from different boards are not comparable.

## Execution contract

The engine uses zero workspace and binds the current caller-owned storage on
the caller's stream, including raw default stream zero. Every pointer must be
16-byte aligned; output storage must not overlap either input. Build uses
storage-free declarations, and execute performs no copies, allocations,
compilation or synchronization. Fixed declarations support changed input
values and storage rebinding; runtime shape overrides decline.

`KERNEL_CFG` variants 0 and 1 are register reuse with half and FP32 operand
storage respectively, variant 2 is paired FP32 reuse, and variant 3 is scalar.
All accumulate in FP32. Reuse variants expose `TILE_ROWS`, `TILE_COLS`,
`BLOCK_SIZE` and `LOAD_SIZE`; scalar exposes `BLOCK_SIZE` and
`ARRAY_SIZE_PER_THREAD`. Explicit replay supplies every axis. The fast
configuration `(rows=8, columns=2, threads=64, vector=4)` is always excluded.

## Low-channel support and measurement

`conv_low_channel` serves fixed rank-4, groups-one 2D cross-correlation with
compact channels-last FP16 or BF16 X, W and Y and FP32 accumulation. Its
support envelope is N=1..512, H/W=32..1024, Ci=1..32, even Co=4..64,
square 3x3 or 7x7 filters, equal spatial stride 1 or 2, dilation one, and
symmetric spatial padding 0 or 1. Native configuration alignment, launch
and indexing bounds further restrict admission. Targets are SM100/103/107;
DSL and compiler checks run before importing or compiling a kernel.
SM103 is unverified locally and always trails; native compile/execute evidence
comes from the PR's FE GPU CI SM103 convolution lane. If that lane fails,
SM103 admission must be removed before merge.

Plain convolution, optional same-dtype channel bias, and optional ReLU are
supported in that order. ReLU propagates NaNs. Padded input taps still multiply
their weights, so a NaN or Inf weight produces NaN at those taps as in the
reference convolution. Fused intermediates must be FP32. Residual addition,
other activations, mixed storage dtypes and grouped convolution decline.
The dynamic shape flag alone permits a plan specialized to the declared
dimensions and strides. Graphs that enable shape overrides decline, and
execution rejects shape or stride overrides. The family uses zero workspace and
the common current-buffer and caller-stream execution contract above.

Nine finite configurations across five kernel variants reuse public knob
types. Get an offered engine/knob record with
`graph.get_engine_and_knobs_at_index(index)` and replay it with
`graph.create_execution_plan(engine_id, knobs)`; explicit records must supply
the complete native configuration. Register-prefetch, register-window and
tcgen05 unsigned-address modules lead measured regions; the scalar and
row-padded register modules serve even output-channel tails not divisible by
eight. Retired variant IDs are refused during explicit replay.

For register MMA, `WARPS_M` and `WARPS_N` give the warp grid along the
output-position and output-channel axes of the block tile. In the window
kernel, `STAGES` counts the 16-term reduction steps prefetched into registers
per window (three). For tcgen05, `IDX_MODE` flattens output positions (0)
or tiles each output row separately (1).

The first fitted legal candidate can lead cuDNN only within the per-sample
training envelope: H/W=48..288, Ci=4..16 divisible by four and Co=16..64
divisible by sixteen. Ranking and promotion are independent of batch size;
batch-dependent address and launch limits still apply. The training sampled
N=1..8, so this projection does not establish performance at every admitted N.
Upper-channel, unmeasured and alternate candidates
trail. The same broad rule serves both dtypes on SM100 and SM107. SM103
always trails pending native qualification, while explicit replay remains available.
Public training, validation and hold-out geometries are disjoint; qualification
does not refit the selector. Aggregate gains do not promise a gain per shape.

Run from an installed checkout on one GPU:

```bash
python benchmark/conv/frost/benchmark_low_channel.py \
  --grid benchmark/conv/frost/low_channel_validation.json --output low_channel_validation_results.json
python benchmark/conv/frost/benchmark_low_channel.py \
  --grid benchmark/conv/frost/low_channel_holdout.json --output low_channel_holdout_results.json
```

Each grid has 32 cells. The benchmark measures actual automatic opt-in off/on,
an explicitly pinned low-channel plan, and the best numerically valid backend
plan from a bounded search: up to 32 distinct configurations from modes
A/B/FALLBACK with a 1 GiB workspace cap. Only eligible `backend_*` arms
compete, even when one matches the automatic baseline. If none survive,
the winner and both ratios against it are null. Summaries count cases with
a winner and omit missing ratios. A metric with no observations is null.
Optional candidates failing the numerical reference are recorded and
excluded. Every automatic and low-channel arm must pass.
Results retain selected identities, losses, all timing samples and exclusions.
Timing uses 11 samples of 50 captured GPU replays, 10 warmups, and warm or
512 MiB-flushed caches. Independent FP64 numerics, poisoned outputs and
changed-input capture are checked before and after timing. Use
`--case <id> --samples 3 --iterations 5` for a smoke run; `--all-configs`
measures every legal configuration for offline training.

## Shared family lifecycle

`fprop_heuristics.analyze_facts` uses upstream's dense analyzer for rank-5 graphs
and a private 2D reader for rank-4 graphs. Frozen 2D records share FE's fact
cache; mutable support probes recompute. Dense engine analysis is independent:
there is no dense/shared cache-identity or cross-reader exception-isolation
guarantee. Dense analysis keeps upstream's exception behavior. A 2D decline
retains its reason without retaining an exception traceback. The 2D description
accepts compact channels-last fp16/bf16 plain forward convolution and inferred
groups (including depthwise). It records padding, stride, dilation and
convolution mode, and the ordered optional bias/residual/ReLU suffix. Each
intermediate must be virtual and single-use; only the final output is
materialized. A family further limits the
geometry and precision to what its kernels serve natively.

To add a family, supply a `FamilySelector` with a `ConfigSchema`, a short rule
over graph sizes and a native legality predicate. A rule normally returns two
to four distinct legal candidates for automatic ranking. Support and default
selection use the first schema-valid legal choice independently of that count.
An explicit legal pin can therefore work when automatic ranking declines a
declaration with only one legal choice. Candidate validation and
rank-preserving deduplication live in `selector.py`. Expose that selector on
the engine's `selector` attribute; add its append-only manifest slot when a real
kernel is ready. `fprop_heuristics.propose` transports offered configurations and
one cuDNN marker. Depthwise placement follows the measured size rules above.
A fitted configuration alone does not qualify a shape to lead cuDNN. Dense ranking builds on
upstream's hook. Channel tails, including BF16 C96, stay behind cuDNN;
channel counts that fill whole mainloop tiles keep the ordinary dense preference.
FE owns mode assembly, filtering and deduplication across modes.

Configuration records are immutable and use the existing public
`cudnn.knob_type` vocabulary. `KERNEL_CFG` names a stable variant; each variant
declares the performance axes it actually uses. Explicit knob assignments
must be complete, in range, and contain no unknown axes. An empty assignment
asks for a legal default. Variant ids and public knob meanings must never be
renumbered or reused. Numerical behavior belongs to graph attributes, rather
than tuning knobs.

Subclass `ConvFamilyEngine`, declare supported SMs and implement
`compile(facts, config, layout)`. Support gates run before kernel imports: DSL
4.8.0 is the common floor and SM107 also requires the real `sm_107a` target.
Compilation runs on the selected device using storage-free declarations. Use
`frost.compiled_cache`, with a key covering the declaration, configuration and
kernel source, to reuse artifacts across plans and contexts safely. Reserve
scratch through `WorkspaceLayout`; return a callable taking current operand
views, a `Workspace` carver and the caller's raw stream handle.

The shared plan reports scratch bytes through `get_workspace_size()`. At each
execute it validates current storage, device, shape, strides and dtype, rejects
runtime shape/stride overrides, validates caller scratch, and launches on
`ExecutionContext.stream`. It neither compiles nor allocates, converts, copies,
synchronizes or owns a cuDNN handle. A family launchable must obey the same
contract. Use the ordinary FE graph preparation and execution API for both
cuDNN and these engines. Shared contract tests under `test/python/conv/frost/`
use a temporary one-channel 1x1 test engine that is never in the manifest.

## Follow-ups

- Reduce Python execute overhead while preserving the common backend/FROST
  graph contract and current-buffer validation.
- Complete current-backend SM103 correctness, determinism and placement
  qualification with published framework packages.
- Improve first-pick selector quality on independent public grids.

Graphs declared with `is_override_shape_enabled=True` decline at support
checking, so FE can select a provider that serves those override requests.
