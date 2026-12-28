# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""How the layers of the dense Qwen 3.5 architecture are called: every block call of every pass, in order.

``call(block, layer, *operands)`` runs one block and hands back its result.  A block is named by what it computes; the
kernel that serves it on a stack and a GPU class is a row of ``configs.py`` beside this file, and a run prints the row it
took.  The second argument says where the call stands: in a step the number of the layer (-1 for a block outside the
layers, the number of layers for the last norm), in the drafter the number of the pass.  Read ``layer`` and ``head``
first.

============ =========== ============================== ===================================================================
pass         function    rows                           what differs
============ =========== ============================== ===================================================================
decode step  step        one per sequence               ``slots``: the slot of every row; ``states``: token 0 of every layer
verify step  step        ``T`` per sequence             ``slots``: the slot table of the step; ``states``: every token's
prompt pass  prompt_pass ``C`` per sequence, a chunk of  ``slots``: the slot of every SEQUENCE; ``states``: token 0 of every
                         a prompt; the head on the last layer; one block for a linear-attention layer's ``C`` steps and
                         row of every sequence          one for a whole attention layer; the position moves on by ``C``
draft pass   draft_pass  the rows a step hands over,    the drafter's own layer, on the drafter's own cache; ``draft`` is the
                         then one per sequence          passes of one step
draft write  draft_write the rows of a prompt pass but  the calls of a draft pass up to its cache write: the keys and the
                         the last of every sequence     values of the part's positions; a prompt position has no proposal
============ =========== ============================== ===================================================================

Not in this file: geometry, tensor list and load (``model.py``, ``drafter.py``); which kernel serves a block
(``configs.py``); what a pass refuses and what it leaves on the state (the classes of ``model.py`` and ``drafter.py``,
which call these functions); the loop over steps, the recorded step, the checks and the report (the program ``run.py`` and
the helper layer this folder sits in).  A function of this file calls blocks and takes views (``draft`` also puts the
proposals of its passes side by side): it reads nothing back from the device, branches on no tensor value, refuses
nothing and names no kernel.  Widths in the comments are the published model's; ``rows`` = sequences x tokens per
sequence.  ``m``, ``w`` and ``d`` are weights as a load fills them: the model's, one layer's and the drafter's.

A prompt pass extends every sequence by a chunk of ``C`` tokens at once, from the position the state stands at: what it
leaves -- state, history, cache, final-norm row and next id of every sequence -- is what ``C`` decode steps over the same
tokens leave.  Its rows stand sequence by sequence, row ``t`` of a sequence at ``position + t``.
"""

from __future__ import annotations

import torch

from ..providers import ROW_QUANT, split_qkvz

#: the call sites of the add + norm + quantise block, by what the normed rows feed; ``FIRST`` behind the site of the first
#: call of a step, which has no residual stream to add to
NORM_SITES = ("linear_attention", "full_attention", "mlp", "output_head")
FIRST = ".first"
#: the call sites of the two projections, by the layer's kind: a provider row names the form of each, or hands it on
IN_PROJECTION_SITES = {"linear_attention": "linear_attention.qkvz", "full_attention": "full_attention.qkv"}
OUT_PROJECTION_SITES = {"linear_attention": "linear_attention.out", "full_attention": "full_attention.out"}


# ---------------------------------------------------------------------- a decode step and a verify step
def layer(call, i, w, state, slots, position, branch, residual):
    """Layer ``i`` of a step: the branch the layer in front wrote and the residual stream in, the same pair out.  ``w``: the
    layer's weights; ``state``: its state -- a pool of recurrent states, which the step moves on, or an attention cache,
    into which the preparation writes the key and the value of every row."""
    site = w.kind if residual is not None else w.kind + FIRST  # the first norm of a step starts the residual stream
    q, normed, residual = call("add_norm_quantize", i, branch, residual, w.input_norm, w.in_quant, site)  # 8-bit and bf16 [rows, 5120]
    row = call("projection.fp8.in", i, q, w.in_proj, IN_PROJECTION_SITES[w.kind])  # bf16 [rows, 16384 | 14336]
    if w.kind == "linear_attention":  # three layers of four
        x, z = split_qkvz(row, w.gdn.qkv_channels, w.gdn.value_heads, w.gdn.head_dim)  # views: [rows, 10240], [rows, 48, 128]
        mixed = call("linear_attention.step", i, x, z, normed, slots, w.gdn, state)  # 8-bit [rows, 6144]; the state moves on
    else:  # the fourth
        qh, gate = call("attention.prepare", i, row, state, position, w.attn)  # bf16 [rows, 24, 256], [rows, 6144]; writes the cache
        attended = call("attention.core", i, qh, state, position)  # bf16 [rows, 6144]
        mixed = call("attention.gate_quantize", i, attended, gate, w.out_quant)  # 8-bit [rows, 6144]
    branch = call("projection.fp8.out", i, mixed, w.out_proj, OUT_PROJECTION_SITES[w.kind])  # bf16 [rows, 5120]
    q, _, residual = call("add_norm_quantize", i, branch, residual, w.post_norm, w.mlp_quant, "mlp")  # 4-bit [rows, 5120]
    q = call("mlp.gate_up", i, q, w.gate_up, w.down_quant)  # 4-bit [rows, 17408]: multiply, SiLU(gate) x up, quantise
    return call("mlp.down", i, q, w.down), residual  # bf16 [rows, 5120]


def head(call, m, normed):
    """The output head on the final-norm rows -> ``(ids [rows] int32, logits [rows, vocabulary] bf16)``."""
    q = call("output_head.quantize", -1, normed, m.head_quant)  # 4-bit [rows, 5120]
    logits = call("output_head", -1, q, m.head)  # bf16 [rows, 248320]
    return call("token_choice", -1, logits), logits  # int32 [rows]


def step(call, m, states, slots, position, ids):
    """One step, ``ids`` ``[rows]`` int32 on the device -> ``(next ids, logits, final-norm rows [rows, 5120] bf16)``.  The decode
    step and the verify step are these calls in this order; the table at the top says what each hands in.  ``states``:
    the state of every layer; ``position``: where the first row of a sequence stands in the attention caches, its row
    ``t`` at ``position + t``.  The last norm is handed no quantisation: the head forms its 4-bit operand itself."""
    branch, residual = call("embedding", -1, ids, m.embedding), None  # bf16 [rows, 5120]
    for i, w in enumerate(m.layers):
        branch, residual = layer(call, i, w, states[i], slots, position, branch, residual)
    _, normed, _ = call("add_norm_quantize", len(m.layers), branch, residual, m.final_norm, None, "output_head")  # bf16 [rows, 5120]
    next_ids, logits = head(call, m, normed)
    return next_ids, logits, normed


# ---------------------------------------------------------------------- a prompt pass
def prompt_layer(call, i, w, state, slots, position, tokens, branch, residual):
    """Layer ``i`` of a prompt pass of ``tokens`` tokens per sequence: the pair of ``layer`` in, the same pair out.  The
    row-wise blocks are the step's, at the rows of the pass.  A linear-attention layer is one block for its ``tokens``
    steps: every sequence's state and history move on by that many tokens, in its slot.  An attention layer is one
    block from its 8-bit operand to its branch: in-projection, preparation, core, gate and out-projection, and the
    cache rows ``position`` to ``position + tokens - 1`` of every sequence."""
    site = w.kind if residual is not None else w.kind + FIRST  # the first norm of a pass starts the residual stream
    q, normed, residual = call("add_norm_quantize", i, branch, residual, w.input_norm, w.in_quant, site)  # 8-bit and bf16 [rows, 5120]
    if w.kind == "linear_attention":  # three layers of four
        row = call("projection.fp8.in", i, q, w.in_proj, IN_PROJECTION_SITES[w.kind])  # bf16 [rows, 16384]
        x, z = split_qkvz(row, w.gdn.qkv_channels, w.gdn.value_heads, w.gdn.head_dim)  # views: [rows, 10240], [rows, 48, 128]
        mixed = call("linear_attention.prompt", i, x, z, normed, slots, w.gdn, state, tokens)  # 8-bit [rows, 6144]; the state moves on
        branch = call("projection.fp8.out", i, mixed, w.out_proj, OUT_PROJECTION_SITES[w.kind])  # bf16 [rows, 5120]
    else:  # the fourth
        branch = call("attention.prompt", i, q, w.in_proj, w.attn, w.out_quant, w.out_proj, state, position, tokens)  # bf16 [rows, 5120]; writes the cache
    q, _, residual = call("add_norm_quantize", i, branch, residual, w.post_norm, w.mlp_quant, "mlp")  # 4-bit [rows, 5120]
    q = call("mlp.gate_up", i, q, w.gate_up, w.down_quant)  # 4-bit [rows, 17408]
    return call("mlp.down", i, q, w.down), residual  # bf16 [rows, 5120]


def prompt_pass(call, m, states, slots, position, ids, tokens):
    """One prompt pass, ``ids`` ``[sequences x tokens]`` int32 on the device, sequence by sequence -> ``(the id behind the last
    token of every sequence [sequences] int32, its logits, the final-norm rows of every row of the pass [rows, 5120]
    bf16)``.  ``position``: where the first token of the chunk stands; ``slots``: the slot of every sequence;
    ``states``: the state of every layer, as a decode step takes it.  The head runs on the last row of every sequence
    alone, a view of the final-norm rows: no other row's logits are formed."""
    branch, residual = call("embedding", -1, ids, m.embedding), None  # bf16 [rows, 5120]
    for i, w in enumerate(m.layers):
        branch, residual = prompt_layer(call, i, w, states[i], slots, position, tokens, branch, residual)
    _, normed, _ = call("add_norm_quantize", len(m.layers), branch, residual, m.final_norm, None, "output_head")  # bf16 [rows, 5120]
    last = normed.unflatten(0, (-1, tokens))[:, -1]  # a view [sequences, 5120]: the row of the last token of every sequence
    next_ids, logits = head(call, m, last)
    return next_ids, logits, normed


# ---------------------------------------------------------------------- the drafter
def draft_pass(call, d, cache, params, hidden, ids, position, index=0):
    """The body of draft pass ``index``: ``hidden`` ``[rows, 5120]`` bf16 and ``ids`` ``[rows]`` int32 -> the final-norm rows
    ``[rows, 5120]`` bf16.  Row ``t`` of a sequence stands at ``position + t`` of the drafter's ``cache``; ``params``: the
    operands of its attention layer."""
    view = cache.for_pass(hidden.shape[0] // cache.sequences)  # how many positions a pass inserts is the pass's
    embedded = call("draft.embedding", index, ids, d.embedding)  # bf16 [rows, 5120]
    q = call("draft.pre_fc_norm", index, embedded, hidden, d.pre_fc_norm_embedding, d.pre_fc_norm_hidden, ROW_QUANT)  # 8-bit [rows, 10240]
    stream = call("draft.projection", index, q, d.copies["fc"], "fc")  # bf16 [rows, 5120]: the residual stream of the pass
    q, _, residual = call("draft.norm_quantize", index, stream, None, d.input_norm, ROW_QUANT, "input")  # 8-bit [rows, 5120]; no add
    row = call("draft.projection", index, q, d.copies["qkv"], "qkv")  # bf16 [rows, 14336]
    qh, gate = call("draft.attention.prepare", index, row, view, position, params)  # bf16 [rows, 24, 256], [rows, 6144]; writes the cache
    attended = call("draft.attention.core", index, qh, view, position)  # bf16 [rows, 6144]
    q = call("draft.gate_quantize", index, attended, gate, ROW_QUANT)  # 8-bit [rows, 6144]
    branch = call("draft.projection", index, q, d.copies["o"], "o")  # bf16 [rows, 5120]
    q, _, residual = call("draft.norm_quantize", index, branch, residual, d.post_norm, ROW_QUANT, "mlp")  # 8-bit [rows, 5120]
    gate_up = call("draft.projection", index, q, d.copies["gate_up"], "gate_up")  # bf16 [rows, 34816]: gate, then up
    product = call("draft.silu_mul", index, gate_up)  # bf16 [rows, 17408]
    q = call("draft.activation_quantize", index, product, ROW_QUANT)  # 8-bit [rows, 17408]
    branch = call("draft.projection", index, q, d.copies["down"], "down")  # bf16 [rows, 5120]
    _, normed, _ = call("draft.final_norm", index, branch, residual, d.final_norm, None)  # bf16 [rows, 5120]; no quantise
    return normed


def draft_write(call, d, cache, params, hidden, ids, position):
    """The drafter's call behind a prompt pass, the calls of a draft pass up to its cache write: ``hidden`` ``[rows, 5120]``
    bf16 -- the model's final-norm rows at the positions of a part but the last of every sequence -- and ``ids``
    ``[rows]`` int32, the prompt token that follows each.  Row ``t`` of a sequence stands at ``position + t`` of the
    drafter's ``cache`` and has its key and its value there behind the last call.  Nothing is handed back: what a pass
    computes behind the write is its proposal, and a prompt position has none.  The calls are made under pass 0.  The
    cache is taken as a call takes it that writes through its accessors (``for_write``): at any row count, in either
    layout."""
    view = cache.for_write(hidden.shape[0] // cache.sequences)  # how many positions the call inserts is the call's
    embedded = call("draft.embedding", 0, ids, d.embedding)  # bf16 [rows, 5120]
    q = call("draft.pre_fc_norm", 0, embedded, hidden, d.pre_fc_norm_embedding, d.pre_fc_norm_hidden, ROW_QUANT)  # 8-bit [rows, 10240]
    stream = call("draft.projection", 0, q, d.copies["fc"], "fc")  # bf16 [rows, 5120]
    q, _, _ = call("draft.norm_quantize", 0, stream, None, d.input_norm, ROW_QUANT, "input")  # 8-bit [rows, 5120]; no add
    row = call("draft.projection", 0, q, d.copies["qkv"], "qkv")  # bf16 [rows, 14336]
    call("draft.attention.prepare", 0, row, view, position, params)  # writes the cache; the query and the gate rows are let go


def draft_head(call, d, normed, index=0):
    """The head of draft pass ``index`` on its final-norm rows, one per sequence -> the proposed token of every sequence
    ``[sequences]`` int32."""
    q = call("draft.head.quantize", index, normed, d.head_quant)  # 4-bit [sequences, 5120]
    logits = call("draft.head", index, q, d.copies["head"])  # bf16 [sequences, listed ids]
    return call("draft.token_choice", index, logits, d.head_ids)  # int32 [sequences]


def draft(call, d, cache, params, hidden, ids, position, kept, passes):
    """The passes of one step of speculative decoding -> the proposals ``[sequences, passes]`` int32 on the device.  Pass 0
    reads the rows the model's last step left; of its output the row ``kept`` of every sequence goes on -- the row of the
    last token the run kept -- and every later pass reads the pass before it, one position further."""
    sequences, tokens = cache.sequences, hidden.shape[0] // cache.sequences
    row = draft_pass(call, d, cache, params, hidden, ids, position).unflatten(0, (sequences, tokens))[:, kept]  # a view
    drafts = [draft_head(call, d, row)]
    for index in range(1, passes):
        row = draft_pass(call, d, cache, params, row, drafts[-1], position + kept + index, index)
        drafts.append(draft_head(call, d, row, index))
    return torch.stack(drafts, dim=1)


# ---------------------------------------------------------------------- the same order as data
# What the model's and the drafter's ``wiring()`` and ``sites()`` hand the plan and the kernel check.  A host test runs the
# functions above on recording blocks and holds their calls to these lists.
MLP = ("add_norm_quantize", "mlp.gate_up", "mlp.down")
ATTENTION = ("attention.prepare", "attention.core", "attention.gate_quantize")
#: the blocks ``layer`` calls for a layer of each kind
STEP_LAYER = {
    "linear_attention": ("add_norm_quantize", "projection.fp8.in", "linear_attention.step", "projection.fp8.out", *MLP),
    "full_attention": ("add_norm_quantize", "projection.fp8.in", *ATTENTION, "projection.fp8.out", *MLP),
}
#: the blocks ``prompt_layer`` calls for a layer of each kind
PROMPT_LAYER = {
    "linear_attention": ("add_norm_quantize", "projection.fp8.in", "linear_attention.prompt", "projection.fp8.out", *MLP),
    "full_attention": ("add_norm_quantize", "attention.prompt", *MLP),
}
#: the block calls of one draft pass, each with its call site (``""`` for a block that is called once): the body, then the head
DRAFT_BODY = (
    ("draft.embedding", ""),
    ("draft.pre_fc_norm", ""),
    ("draft.projection", "fc"),
    ("draft.norm_quantize", "input"),
    ("draft.projection", "qkv"),
    ("draft.attention.prepare", ""),
    ("draft.attention.core", ""),
    ("draft.gate_quantize", ""),
    ("draft.projection", "o"),
    ("draft.norm_quantize", "mlp"),
    ("draft.projection", "gate_up"),
    ("draft.silu_mul", ""),
    ("draft.activation_quantize", ""),
    ("draft.projection", "down"),
    ("draft.final_norm", ""),
)
DRAFT_HEAD = (("draft.head.quantize", ""), ("draft.head", ""), ("draft.token_choice", ""))
#: the block calls of ``draft_write``: those of the body from its first to the one that writes the drafter's cache
DRAFT_WRITE = DRAFT_BODY[: DRAFT_BODY.index(("draft.attention.prepare", "")) + 1]


def _calls(kinds, per_kind):
    calls = [("embedding", -1)]
    for i, kind in enumerate(kinds):
        calls += [(block, i) for block in per_kind.get(kind, per_kind["full_attention"])]
    calls += [("add_norm_quantize", len(kinds)), ("output_head.quantize", -1), ("output_head", -1), ("token_choice", -1)]
    return tuple(calls)


def step_calls(kinds):
    """``(block, layer)`` of every call of ``step`` over layers of ``kinds``, in order.  A block outside the layers has layer
    -1; the last norm is the call after the last layer.  A kind that is neither of the two is listed as an attention
    layer, the branch ``layer`` takes for it; it has no call site, so ``layer`` itself and the model's ``sites()`` raise
    ``KeyError``."""
    return _calls(kinds, STEP_LAYER)


def pass_calls(kinds):
    """``(block, layer)`` of every call of ``prompt_pass`` over layers of ``kinds``, in order: the layers are those of a pass
    (``PROMPT_LAYER``), the calls in front of and behind them the step's."""
    return _calls(kinds, PROMPT_LAYER)
