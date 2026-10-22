<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Convolution graph engines

`frost_conv` remains the only registered convolution engine. Its rank-5,
SM100 dense/block-scale support and opt-in behavior are unchanged. The shared
2D framework below does not register a kernel or promise additional coverage.
Enable available engines with `CUDNN_FRONTEND_ENABLE_FROST_ENGINES=1`.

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
to four distinct legal candidates. Candidate validation and
rank-preserving deduplication live in `selector.py`. Expose that selector on
the engine's `selector` attribute; add its append-only manifest slot when a real
kernel is ready. `heuristics.propose` transports offered configurations and
one cuDNN marker. `placement.RULES` is empty: unmeasured new candidates follow
cuDNN, while dense placement uses upstream's hook from #2089, including BF16 C96
backend-first ordering.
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

Graphs declared with `is_override_shape_enabled=True` decline at support
checking, so FE can select a provider that serves those override requests.
