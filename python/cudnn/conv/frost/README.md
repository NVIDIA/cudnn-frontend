<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Convolution graph engines

`frost_conv_fprop` serves rank-5 SM100 dense/block-scale convolution. `conv_depthwise`
adds plain 2D depthwise convolution in slot 1 of the same engine family.
Enable available engines with `CUDNN_FRONTEND_ENABLE_FROST_ENGINES=1`.

## Depthwise support

`conv_depthwise` uses FP32 accumulation with FP16 or BF16 input, weight and
output. It requires compact channels-last storage, channel multiplier one,
square 3x3 or 5x5 filters, cross-correlation, equal spatial strides of 1 or 2,
dilation one, and symmetric pre/post padding of 0, 1 or 2 per spatial axis.
The initial size envelope is N=1..32, C=32..1152, H=7..384, W=7..640;
rounded launch and halo arithmetic must also fit signed 32-bit indexing.
Vector configurations require channels divisible by their vector width.

The supported GPU targets are SM100, SM103 and SM107. SM103 runs the same
thresholds as SM100, not re-measured. Historical November 18–19 native SM103
qualification used
Torch 2.16.0.dev20261118+cu132 and CuTe DSL 4.8.0; stable Torch on SM103
has not been qualified. Fresh SM103 correctness and determinism qualification
on cuDNN 9.29.0.41 is pending as a follow-up. The engine checks the
installed DSL before importing any depthwise kernel. It requires DSL 4.8.0
or later and the CUDA 13 compiler flavor; SM107 additionally requires the
DSL's `sm_107a` target (present in 4.8). CUDA 12 DSL builds are unqualified
and are declined before JIT. Unsupported requests remain available to cuDNN.

**Current limitation:** depthwise kernels serve the plain convolution only.
Graphs containing bias, residual add or ReLU decline; cuDNN runs them.
Whether fused bias/residual/ReLU is required is an open design question.

On the original 45-shape public selector hold-out, the first-pick setting reaches 85% (B200) / 89%
(Rubin) of the best setting per shape; the best of the offered candidates
reaches 90% / 95%. These are offline selector-quality estimates;
improving the selector toward the 95% first-pick target is planned follow-up work.

## GPU execution timing limits

A separate November 20 original-kernel/port/tuned-cuDNN comparison is not
published here because its harness and original-kernel selection inputs are
not included in this tree. The shipped benchmark below measures automatic
opt-in off/on and explicit depthwise, without an original-kernel or tuned
backend arm. Those comparisons have different execution boundaries and must
not be used interchangeably.

The single-execution external-event method used in the separate comparison
also has limited resolution: SM100 flushed intervals are quantized at about
2.048 us; four of five observed matched-configuration gaps above 10% are
approximately one such step. These differences alone do not establish a
kernel regression. Replay results do not establish an eager speedup.

## Placement and automatic-routing qualification

Placement uses the broad size rules in `placement.py`, fitted from 240 public
warm/flushed graph-replay training cells (seed 208791811). Small outputs and
BF16 5x5 stride-1 regions with measured losses trail; the remaining measured
domain leads. The exceptions include some winning cells to keep the rules
broad. Only the first measured candidate can lead; unmeasured regions and
alternate candidates trail. A separate 120-cell validation grid (seed
208791812, disjoint geometry) was frozen before the original November 18
measurement. The December 2 rerun below qualifies the unchanged rules on the
updated backend.

### December 2: cuDNN 9.29.0.41

December 2 qualification after the upstream rebase uses cuDNN **9.29.0.41**
(CUDA 13.5 build), CuTe DSL 4.8.0 (CUDA 13.4 DSL compiler) and Torch 2.14.1+cu130. The unchanged
120-cell public validation grid (seed 208791812) was measured once per GPU
with the existing frozen placement rules. Every cell includes numerical and
changed-input replay checks. CUDA-graph GPU time uses 11 samples of 50
executions per arm, with warm and 512 MiB L2-flushed caches. Ratios compare
opt-in-off time with automatic opt-in-on or explicitly pinned depthwise time.

| GPU | Automatic warm GM / minimum | Automatic flushed GM / minimum | Explicit warm GM / minimum | Explicit flushed GM / minimum |
| --- | --- | --- | --- | --- |
| B200, 148 SMs, driver 615.71.10 | 1.449x / 0.927x | 1.369x / 0.800x | 1.683x / 0.697x | 1.560x / 0.690x |
| SM107, 208 SMs, driver 615.71.09 | 1.519x / 0.961x | 1.477x / 0.951x | 1.660x / 0.611x | 1.602x / 0.603x |

Automatic routing selects depthwise on 79/120 B200 and 86/120 SM107 cells.
Both cache states clear the 1.05x automatic geomean gate on both GPUs;
individual regressions remain visible in the minima. These ratios compare
arms inside one allocation; absolute timings should not be compared across
boards. Graphics-clock locking was refused on both allocations; these are
observed unlocked runs. Power telemetry was unavailable on the SM100 board.
Explicit depthwise is the first selected configuration, not an oracle
across every legal configuration. No placement refitting or validation rerun
was used to improve these results.

An oracle choosing the faster of cuDNN and the first explicit depthwise
configuration per measured cell gives warm/flushed geomeans of 1.688x/1.569x
on B200 and 1.687x/1.632x on SM107. This is perfect routing between those two
measured choices, not a search over every legal kernel configuration.

Eager wall-time automatic geomeans on this same grid are 1.075x / 1.069x
(B200 / SM107), with minima 0.336x / 0.354x. Explicit depthwise eager
geomeans are 0.819x / 0.897x. GPU replay gains do not promise faster eager
execution for every shape. Host execution overhead remains follow-up work.

### Historical November 18 validation

The original November 18 validation passes the automatic replay geomean
gate of 1.05x on both GPUs:

| GPU | Automatic warm geomean / minimum | Automatic flushed geomean / minimum | Explicit warm / flushed geomean |
| --- | --- | --- | --- |
| B200 | 1.420x / 0.825x | 1.351x / 0.801x | 1.655x / 1.539x |
| SM107 | 1.453x / 0.950x | 1.404x / 0.953x | 1.613x / 1.536x |

These historical results are aggregate improvements, with individual regressions retained in
the minima. The worst automatic replay cases use the same backend plan
off/on; their measured time differences remain in the results. Depthwise is
selected automatically on 79/120 B200 and 86/120 SM107 cells. On those cells,
automatic warm/flushed minima are 1.048x/1.000x and 1.108x/1.018x respectively.
This does not promise that every interpolated declaration wins.

## Eager execution and reproduction

November 17 eager measurements on the original 45-shape public hold-out
used 11 samples of 50 full executions per arm, cuDNN 9.29, Torch
2.14.1+cu130 and CuTe DSL 4.9.0.dev1 (CUDA 13 compiler). These runs used the
earlier placement policy that always put depthwise after cuDNN, so automatic
off/on selected the same cuDNN plan on every shape. Speedup is opt-in-off time
divided by comparison-arm time, using per-shape median wall times:

| GPU | Historical automatic on geomean (depthwise always trailing) | Explicit depthwise median / minimum / geomean | cuDNN wins vs explicit |
| --- | --- | --- | --- |
| B200, 148 SMs, driver 615.71.10 | 0.996x | 0.424x / 0.406x / 0.664x | 30 / 45 |
| SM107, 216 SMs, driver 615.71.09 | 0.994x | 0.483x / 0.413x / 0.639x | 35 / 45 |

These eager wall times include FE execution and GPU completion. Clock
locking was refused on both devices. The table is historical evidence from
the 45-shape grid, separate from the November 18 120-cell replay validation
above; neither grid was used to refit placement after validation.

The current placement rule instead puts the first depthwise candidate ahead
of cuDNN on 21/45 SM100 and 24/45 SM107 declarations in this grid, as determined
from the rule. The historical automatic column is not a measurement of that
policy; no automatic eager result for the current policy on this 45-shape
grid is reported here. The explicit depthwise column is unaffected by ordering.

Replay results do not establish an eager speedup. The measured Python execute
path adds about 18–21 us per call over cuDNN's plan on the B200
and 11–16 us on the SM107 host. These are separate host-call measurements,
not differences between GPU and wall times. On the November 18 validation
grid, automatic eager geomeans are 1.016x / 0.975x (B200 / SM107), with minima
0.429x / 0.439x; explicit depthwise eager geomeans are 0.807x / 0.823x.
Reducing execute overhead remains follow-up work.

The public FE benchmark runs automatic opt-in off/on and explicit depthwise
on its 45-cell public hold-out (seed 2087902), with eager and replay modes.
It uses the current placement policy, so it does not reproduce the historical
always-trailing automatic column above:

```bash
python benchmark/conv/frost/benchmark_depthwise.py --output depthwise_results.json
```

The benchmark retains per-shape identities and numerical/replay controls.
It has no original-kernel or tuned-backend arm. The earlier 45-cell
hold-out was not used to adjust the current placement rules.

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

## Shared family lifecycle

`fprop_heuristics.analyze_facts` uses upstream's dense analyzer for rank-5 graphs
and a private 2D reader for rank-4 graphs. Frozen 2D records share FE's fact
cache; mutable support probes recompute. Dense engine analysis is independent:
there is no dense/shared cache-identity or cross-reader exception-isolation
guarantee. Dense analysis keeps upstream's exception behavior. A 2D decline
retains its reason without retaining an exception traceback. The 2D description accepts compact channels-last fp16/bf16 forward
convolutions, inferred groups (including depthwise), and optional channel bias,
output-shaped residual and plain ReLU, in that order. It records padding,
stride, dilation, convolution mode and each intermediate's precision. This is
a graph grammar; a family must further decline anything its kernel cannot
address natively or compute with the declared rounding steps.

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
upstream's hook from #2089, keeping its BF16 C96 backend-first rule unchanged
and its ordinary dense preference.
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
  graph contract and current-buffer validation; the measurements above do not
  include such an optimization.
- Qualify stable Torch on SM103 and investigate native binding teardown
  reference notices. The qualified nightly runtime passes GPU sanitizers;
  matched controls reproduce the notices before the SM103 admission change.
  This does not establish leak-free process teardown.

Graphs declared with `is_override_shape_enabled=True` decline at support
checking, so FE can select a provider that serves those override requests.
