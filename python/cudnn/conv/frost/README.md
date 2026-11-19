<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Convolution graph engines

`frost_conv` serves rank-5 SM100 dense/block-scale convolution. `conv_depthwise`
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
thresholds as SM100, not re-measured. Native SM103 qualification used
Torch 2.16.0.dev20261118+cu132 and CuTe DSL 4.8.0; stable Torch on SM103
has not been qualified. The engine checks the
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

Reproduce full FE execution measurements with:

```bash
python benchmark/conv/frost/benchmark_depthwise.py --output depthwise_results.json
```

The benchmark ships the same 45 public hold-out shapes, generated with seed
2087902. It compares automatic opt-in off/on planning on identical inputs and
also measures the first offered depthwise candidate by explicit selection.
The explicit arm is reported separately: it can measure depthwise while the
automatic placement follows cuDNN. Samples alternate arm order in one process.
Eager wall time covers the full FE `graph.execute` calls and completion of
GPU work; eager CUDA-event intervals include host enqueue gaps. Setup, compilation,
allocation and independent FP32 reference checks are outside timing. JSON
records every selected plan, per-shape times and speedups, median/minimum/
geomean speedups, cuDNN wins, and source/software/hardware identities.
Placement and the automatic on/off performance gate use CUDA-graph replay
GPU time, excluding host enqueue, following
[`sdpa/fwd/placement.py`](../../sdpa/fwd/placement.py). Both warm and
512 MiB L2-flushed measurements qualify placement. Eager execution is a
separate use case: the Python execute path adds about 18–21 us per call over
cuDNN's plan on the measured B200 host and 11–16 us on the SM107 host, so
small shapes are slower eagerly. These are isolated host-call measurements,
not a subtraction of GPU time from the batched eager times below.

November 17 eager measurements used 11 samples of 50 full executions per arm on
cuDNN 9.29, Torch 2.14.1+cu130 and CuTe DSL 4.9.0.dev1 (CUDA 13 compiler).
Automatic off/on selected the same cuDNN plan on every shape. Ratios below
use per-shape median wall time, with speedup defined as off / compared arm:

| GPU | Automatic on geomean | Explicit depthwise median / minimum / geomean | cuDNN wins vs explicit |
| --- | --- | --- | --- |
| B200, 148 SMs, driver 615.71.10 | 0.996x | 0.424x / 0.406x / 0.664x | 30 / 45 |
| SM107, 216 SMs, driver 615.71.09 | 0.994x | 0.483x / 0.413x / 0.639x | 35 / 45 |

These eager observations include FE execution overhead. Results are specific to these devices and software;
clock locking was refused on both devices, so fixed clocks are not claimed.
The benchmark JSON retains all per-shape samples and identities. Placement
uses the broad size rules in `placement.py`, fitted from 240 public
warm/flushed graph-replay training cells (seed 208791811). Small outputs and
BF16 5x5 stride-1 regions with measured losses trail; the remaining measured
domain leads. The exceptions include some winning cells to keep the rules
broad. Only the first measured candidate can lead; unmeasured regions and
alternate candidates trail. A separate 120-cell validation grid (seed
208791812, disjoint geometry) was frozen before measurement and measured once
after the rules were frozen. November 18 validation on the same software
versions passes the automatic replay geomean gate of 1.05x on both GPUs:

| GPU | Automatic warm geomean / minimum | Automatic flushed geomean / minimum | Explicit warm / flushed geomean |
| --- | --- | --- | --- |
| B200 | 1.420x / 0.825x | 1.351x / 0.801x | 1.655x / 1.539x |
| SM107 | 1.453x / 0.950x | 1.404x / 0.953x | 1.613x / 1.536x |

These are aggregate improvements, with individual regressions retained in
the minima. The worst automatic replay cases use the same backend plan
off/on; their measured time differences remain in the results. Depthwise is
selected automatically on 79/120 B200 and 86/120 SM107 cells. On those cells,
automatic warm/flushed minima are 1.048x/1.000x and 1.108x/1.018x respectively.
This does not promise that every interpolated declaration wins.

On this validation grid, automatic eager geomeans are 1.016x on B200 and
0.975x on SM107, with minima 0.429x and 0.439x. Explicit depthwise eager
geomeans are 0.807x and 0.823x, with minima 0.395x and 0.432x. Replay results
do not establish an eager speedup. The earlier 45-shape results above remain
historical evidence; they were not used to adjust the new rules.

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

`heuristics.analyze_facts` uses upstream's dense analyzer for rank-5 graphs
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
kernel is ready. `heuristics.propose` transports offered configurations and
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
