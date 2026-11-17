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

The supported GPU targets are SM100 and SM107. GB300 (SM103): not yet
supported; native qualification is planned follow-up work. The engine checks the
installed DSL before importing any depthwise kernel. It requires DSL 4.8.0
or later and the CUDA 13 compiler flavor; SM107 additionally requires the
DSL's `sm_107a` target (present in 4.8). CUDA 12 DSL builds are unqualified
and are declined before JIT. Unsupported requests remain available to cuDNN.

**Current limitation:** depthwise kernels serve the plain convolution only.
Graphs containing bias, residual add or ReLU decline; cuDNN runs them.
Whether fused bias/residual/ReLU is required is an open design question.

On 45 unseen public shapes, the first-pick setting reaches 85% (B200) / 89%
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
Reported wall time covers the full FE `graph.execute` calls and completion of
GPU work; CUDA-event times are recorded alongside it. Setup, compilation,
allocation and independent FP32 reference checks are outside timing. JSON
records every selected plan, per-shape times and speedups, median/minimum/
geomean speedups, cuDNN wins, and source/software/hardware identities.
November 17 measurements used 11 samples of 50 full executions per arm on
cuDNN 9.29, Torch 2.14.1+cu130 and CuTe DSL 4.9.0.dev1 (CUDA 13 compiler).
Automatic off/on selected the same cuDNN plan on every shape. Ratios below
use per-shape median wall time, with speedup defined as off / compared arm:

| GPU | Automatic on geomean | Explicit depthwise median / minimum / geomean | cuDNN wins vs explicit |
| --- | --- | --- | --- |
| B200, 148 SMs, driver 615.71.10 | 0.997x | 0.435x / 0.413x / 0.685x | 29 / 45 |
| SM107, 208 SMs, driver 620.72 | 0.993x | 0.510x / 0.431x / 0.680x | 31 / 45 |

These observations include FE execution overhead and do not support broad
depthwise-first placement. Results are specific to these devices and software;
clock locking was refused on both devices, so fixed clocks are not claimed.
The benchmark JSON retains all per-shape samples and identities. Placement
remains TRAIL for every shape; isolated winning measurements do not yet define
a qualified rule over shapes, configurations and architectures.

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
one cuDNN marker. Depthwise candidates currently follow cuDNN: full FE
measurements do not qualify broad depthwise-first placement. A fitted configuration alone does not
qualify a shape to lead cuDNN. Dense ranking builds on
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

- Native GB300 (SM103) qualification of conv_depthwise, then admit SM103.

Graphs declared with `is_override_shape_enabled=True` decline at support
checking, so FE can select a provider that serves those override requests.
