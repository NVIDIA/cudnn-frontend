# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The batch-invariant attention class behind ``pygraph.sdpa`` and the ``BATCH_INVARIANT`` note on SM100 / SM103 / SM107.

The class is FlashInfer's ``attn-bf16-d<D>`` (head dims 64 / 128 / 256): 128-key tiles inside absolute 512-key chunks, an
online softmax whose rescale is exactly 1.0 when the row maximum does not move, a fixed chunk-merge order, and
``ex2.approx.ftz`` / ``max.f32`` as its only opaque scalar primitives. A row's output and Stats bits depend on its own
query, keys, values, position, window and head alone -- not on the batch, the layout of the ports, the page table, the
plan or the SM count -- so prefill, chunked prefill, decode and multi-token decode of one token agree, and they agree
with FlashInfer's batch-invariant paged decode, paged prefill and ragged prefill wrappers.

Modules: the specification (``spec``, ``mma_fold``) over FlashInfer's canonical reduction engine (``canon``) and
floating-point interface (``fp_interface``), the table layout (``plan``), the kernel bodies (``blocks``: the row body; ``swaps``: the swap-AB body of decode-sized units),
the split-KV fixup (``fixup``), the LSE member (``lse``), the device-side planner (``device_plan``), the fixed launch
(``launch``), the graph matcher (``_match``), the CuTe DSL gate (``dsl``) and the engine (``engine``). Light imports
only: the CuTe DSL modules load when a plan is built.
"""
