<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Convolution graph engines

`frost_conv_fprop` serves rank-5 SM100 dense/block-scale convolution. `conv_depthwise`
adds plain 2D depthwise convolution in slot 1 of the same engine family.
Enable available engines with `CUDNN_FRONTEND_ENABLE_FROST_ENGINES=1`.

Dense convolution needs 16-byte channel rows: C must be a multiple of 8 for
FP16/BF16 input, 4 for FP32 and 16 for FP8, and K likewise for the output
dtype. C need not fill the 128-byte mainloop
channel tile. TMA zero-fills the rest of a partial final tile, and such graphs
compile a separate channel-tail artifact. BF16 C96 with K96 or K192 stays
limited to its qualified causal geometry.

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

## Shared family lifecycle

`fprop_heuristics.analyze_facts` uses upstream's dense analyzer for rank-5 graphs
and a private 2D reader for rank-4 graphs. Frozen 2D records share FE's fact
cache; mutable support probes recompute. Dense engine analysis is independent:
there is no dense/shared cache-identity or cross-reader exception-isolation
guarantee. Dense analysis keeps upstream's exception behavior. A 2D decline
retains its reason without retaining an exception traceback. The 2D description
accepts compact channels-last fp16/bf16 plain forward convolution and inferred
groups (including depthwise). It records padding, stride, dilation and
convolution mode, and declines suffix graphs. A family further limits the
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
- Add the 2D bias/residual/ReLU grammar with the small-spatial dense family.
- Improve first-pick selector quality on independent public grids.

Graphs declared with `is_override_shape_enabled=True` decline at support
checking, so FE can select a provider that serves those override requests.
