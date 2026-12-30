# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Adapters to cuDNN Frontend entries.

``fe.gdn_decode_fused`` calls ``cudnn.GdnDecodeFused``, the fused decode step of a gated delta-rule linear-attention layer
(``docs/operations/linear_attention/gdn_decode_flashinfer_backend.md``): one launch per layer and step.  The entry takes the
layer's head counts and hidden width as a geometry, so one adapter serves every family; the state and conv-history pools are
the session's and are updated in place.  Only the public API is used, and ``cudnn`` is imported when the block is asked
whether it serves, never at module import.

The entry compiles once per (rows, operand strides) per process; ``compile`` builds operands with the layout the session uses
(``split_qkvz`` and ``state.RecurrentSlots``) and launches the compiled form once on them, so the first step of a run finds the
kernel compiled and launched.  That first launch is measured: on some GPU classes it reserves device memory outside PyTorch's
allocator (``first_launch``), which the plan's memory sentence allows for per class before anything is loaded.

``fe.gdn_verify_fused`` calls ``cudnn.GdnVerifyFused``, the fused VERIFY step of the same layer (the same page): one launch
per layer and step for ``T`` tokens per sequence at once, the recurrent state after every token written to a slot of its
own.  The step shape is the entry's compile-time fact, so the row names the tokens per sequence as a field of the form
(``TOKENS``) beside the two launch knobs, one row per count; the adapter passes the knobs to the entry and holds the slot
table of every call to the row's ``TOKENS`` (a table of another count is a ``ValueError``: the wiring hands the block a
step its row does not name), and the call log states the form for the step shape of the table the call handed the entry,
never for the row's.  It is handed the step's slot table (``state.TokenSlots``: the slot of every (sequence,
token), the first row of every sequence, the tokens the last step kept) and the pools in the layout of
``state.RecurrentSlots`` at that many tokens.  The output is a buffer of the call's own.  The entry's facts take the step
shape ``(sequences, tokens)``; the name of its kernel carries neither the launch knobs nor the tokens (they sit behind
the cut of the symbol), so the form on the objects is what shows them.  Its determinism row says that one sequence alone
is not byte-equal to the same sequence among several (``batch_note``): a run prints it, and gates no batch invariance
on this row.

``fe.attention_gate_quant_decode`` calls ``cudnn.AttentionGateQuantDecode``, the output gate of an attention layer fused with
the static 8-bit quantisation of the out-projection's input (``docs/operations/attention/gate_quant_decode.md``): one launch
per attention layer and step.  One compiled kernel serves every row count and layer.  The adapter hands the entry an output
buffer of its own per call: the entry's own buffer is one for every row count and is overwritten by its next call.  Its
kernel rounds the gated value at other points than the reference chain does, so the adapter names the reference block it is
compared with (``twin``): the gate written at the kernel's rounding points.

``fe.add_norm_quant_decode`` calls ``cudnn.AddNormQuantDecode``, the residual add, the RMSNorm and the quantisation of the
next block's operand in one launch (``docs/operations/normalizations/add_norm_quant_decode.md``): one launch per call of the
norm block.  The entry is one compiled kernel per FORM -- which residual mode, which outputs -- and a step calls the block
at several sites, each in a form of its own: the row names them (``ProviderRow.sites``), the family's step hands the site
over as the block's last operand, and the adapter holds one entry instance per form and serves each call with the instance
of its site.  It decides nothing: a call whose operands do not fit the form the table names for its site (a residual where
the form starts the stream, codes of another format than the consumer reads) is a ``ValueError``.  The kernel updates the
residual stream in place, as the form says; the adapter hands it buffers of its own for everything else it writes, per
call.  What a consumer on a fallback row needs beyond the kernel's bytes is that consumer's to launch: the block scales
stay in the kernel's 128 x 4 layout (``weights.TiledBlockScaledTensor``).  Where the form of a site ends at the bf16 rows
the call returns no quantised operand, and a step that asks for one there is a ``ValueError``.  The kernel normalises in
fp32 and rounds once, so the adapter names its twin: the norm at the kernel's rounding points.  A site whose form
writes 8-bit codes with ONE SCALE PER ROW (``QUANT "e4m3_row"``: a drafter's two norms) is handed no scale: the kernel
forms each row's scale from the row it normed, and the call returns the codes with the fp32 scales of its rows
(``weights.ScaledTensor`` with a scale per row), which is what the multiply behind it reads.

``fe.norm_pair_quant_decode`` calls ``cudnn.NormPairQuantDecode``, the two norms in front of a drafter's first multiply and
the quantisation of the pair in one launch (``docs/operations/normalizations/norm_pair_quant_decode.md``): the embedding
rows and the hidden rows, each normed with its own weight and rounded once to bf16, laid side by side -- the embedding
half first -- and quantised with ONE scale per row over both halves.  The row's form is the entry's two launch knobs;
the codes and the row scales are buffers of the call's own.  The kernel normalises in fp32 and rounds once, so the
adapter names its twin: the two norms at the kernel's rounding points.

``fe.attention_gate_row_quant_decode`` calls ``cudnn.AttentionGateRowQuantDecode``, a drafter's gate
(``docs/operations/attention/gate_row_quant_decode.md``): ``attn * sigmoid(gate)`` rounded once to bf16, then each row
quantised at a scale formed from it, one launch.  The model's gate (``fe.attention_gate_quant_decode``) is another
function -- a quotient, a static scale -- and another entry.  The row's form is the entry's two launch knobs.  The kernel
forms the sigmoid through two approximate instructions, so the adapter names its twin: the product in fp64 with the margin
of the entry's contract.

``fe.fp8_projection_decode`` calls ``cudnn.Fp8ProjectionDecode``, the multiply of an 8-bit activation by an 8-bit weight on
the stored codes of both (``docs/operations/gemm_fusions/fp8_projection_decode.md``): one launch per call.  An entry is one
weight shape at one split, and the in-projection of a layer has another shape in each kind of layer: the row names the
shape per call site, and the adapter holds one entry instance per site.  A row of it may serve one call site of its
block and hand the other on (the out-projection of a step of several tokens per sequence: the linear-attention layers'
call is this entry's, the attention layers' the next row's): the adapter then builds and serves the sites its row
serves, and is never called at the other.  The split is fixed per entry instance and the token tile follows the row
count, so a block whose kernel changes its split with the rows of a step has one row per range, each an adapter and an
entry of its own; a row that names the token tile passes it as the entry's floor, which is the tile of every row count
in its range.  The row's form is the whole kernel -- the split,
the weight tile, the ring depth, the tensor-memory columns and their release, the launch knobs -- and the adapter passes
it as given, so the entry never runs on its own pick.  The weight is the merged codes the loader kept for this block
(``weights.Dequantized.stored``; ``stored_weights`` asks the loader for them, and where no other block of the run reads
the weight's bf16 copy the loader makes none), the scale the fp32 product of the two static scales as one element on the
device, formed on the host once per pair of values, and the output a buffer of the call's own.  The kernel accumulates
in fp32 in a fixed order and rounds once, as the reference multiply does in its own precision: the reference block of
the same name is its twin.  A row whose form names ``SCALE_FORM "per_channel_row"`` is the entry's other scale form (a
drafter's five multiplies): the weight keeps one fp32 scale per row and the operand comes with one per row of the step
(the block in front formed them), and the kernel reads both vectors on the device -- the weight's as the loader holds
it, the operand's as the kernel in front wrote it; nothing is multiplied on the host and nothing is merged.  The two
forms never serve each other's operands: a call whose weight or operand has the other kind of scale is a ``ValueError``.

``fe.swiglu_fp4_decode`` calls ``cudnn.SwigluFp4Decode``, the merged gate / up multiply of an MLP on the packed 4-bit codes
of both operands with ``SiLU(gate) * up`` and the 4-bit quantisation of the result in its epilogue
(``docs/operations/gemm_fusions/swiglu_fp4_decode.md``): one launch per call, and nothing of the product is stored.  The
row's form is the whole kernel -- the token tile of its row count, the weight stages issued ahead of the wait, the L2
policy of the weight stream, the cap of the persistent grid, the launch attribute -- and the adapter passes it as one
config, so the entry never runs on its own default; the token tile follows the row count, so the table has one row per
tile and the adapter one entry instance per row.  The kernel reads the weight in a layout of its own, the rows in tiles
of 64 gate + 64 up channels with the block scales in the 128 x 4 layout: the adapter builds it once per weight at load
with the entry's own helper (``stored_layout``, which the loader calls for a block that says ``stored_weights``), and
that tensor is the one form of the stored weight the load keeps.  The operand is the norm's 4-bit output: from the
norm's kernel it comes in the layout this kernel reads and is handed over as it is; from a block that is not a kernel
(a reference chain, or one row of a batch in a check) the block scales come row by row, and bringing them into the
layout is this block's own launch, made when it reads its operand.  The two scalars are one fp32 element each on the
device, formed on the host once per value: the fp32 product of the two static scales, and the global scale of the
output (the fp32 reciprocal of the consumer's static scale).  The outputs are buffers of the call's own and stay in the
kernel's layout (``weights.TiledBlockScaledTensor``): a consumer on a fallback row gathers when it reads them.  The
kernel accumulates in fp32 over the whole input width and rounds three times, so the adapter names its twin: the
reference pair of the block evaluated in fp64 with the entry's error bound.

``fe.attention_prepare_decode`` calls ``cudnn.AttentionPrepareDecode``, the preparation of an attention layer's operands for
the rows of a step in one launch (``docs/operations/attention/attention_prepare_decode.md``): the RMSNorm of every query
and key head row, the rotation of its rotary part by the row's position, the gate rows copied beside the queries, and the
keys and values written into the layer's cache -- a POOL OF PAGES, at the slot of each row.  The adapter says which
layout it needs (``cache_page``), and a session whose plan has this row builds its state that way
(``state.PagedKvCache``).  A call converts nothing: the entry reads four views of the in-projection's row, the layer's two
norm weights as the loader holds them, the cos / sin table and the position and slot rows of the step -- taken from the
cache it is handed (``cache.at(position)``) and from nowhere else, so the position reaches the kernel as device memory
that was built with the state -- and writes the two halves of the cache's pool and two output buffers of the call's own.
The row's form is the whole statement of the kernel -- the position form with its sections, the page, the two integer
dtypes, the two launch knobs -- and the adapter refuses a row that leaves one of them out; the norm's epsilon is the
model's and a compile key of the entry, so an entry instance is one (device, geometry, epsilon, form).  The kernel
normalises in fp32 and rounds a rotated value once where the reference chain rounds it three times, so the adapter names
its twin: the preparation at the kernel's rounding points.  Its first use has two steps: the build, which is handed
nothing of this adapter's (a typed decline there is the entry's answer about the installation), and one call on scratch
operands, where the entry imports the contract of the paged pools and launches its kernel once.

``fe.row_quantize_fp4_decode`` calls ``cudnn.RowQuantizeFp4Decode``, the 4-bit quantisation of bf16 rows under a static
global scale (``docs/operations/block_scaling/row_quantize_fp4_decode.md``): the packed codes and the block scales a
block-scaled 4-bit multiply reads next, in that multiply's 128 x 4 layout, in one launch per call.  The row's form is the
entry's whole config -- the row width, which the adapter holds to the model's hidden width, and the two launch knobs, each
passed by name -- and the adapter refuses a row that leaves one of them out.  A call converts nothing: the rows are the
tensor it is handed, the scale is one fp32 element on the device -- the fp32 reciprocal of the consumer's static scale,
formed on the host once per value -- and the outputs are buffers of the call's own (the entry's own pair is one per row
count and is overwritten by its next call), handed on as the kernel wrote them (``weights.TiledBlockScaledTensor``).  The
scale buffer takes whole bands of 128 rows and is not initialised: the kernel writes the bytes of the live rows, a fill
would be a launch of its own between two kernels, and nothing reads the other rows.  The entry's build takes no operand,
so every typed decline of it is the entry's answer about the installation where this adapter can name an unmet
requirement, and a fault of the table otherwise.  The reference chain divides where the kernel multiplies by reciprocals
and drops the sign of a zero the kernel keeps, so the adapter names its twin: the quantisation at the kernel's rounding
points.

``fe.row_quantize_fp8_decode`` calls ``cudnn.RowQuantizeFp8Decode``, the 8-bit quantisation of bf16 rows each under a scale
formed from the row (``docs/operations/pointwise/row_quantize_fp8_decode.md``): the codes and the fp32 scale of every
row, the operand of an 8-bit multiply whose activation scale is no constant of the checkpoint, in one launch per call.
The row's form is the entry's whole config -- the row width, which the adapter holds to the one width its row names of the
model's geometry, and the two launch knobs, each passed by name.  The outputs are buffers of the call's own, handed on as
``weights.ScaledTensor``: the codes as bytes, the scales as one fp32 element per row.  The entry's three fp32 operations
are the reference's (``weights.quantize_fp8_per_row``), so its band is bytes -- of the codes AND of the scales: the
adapter names a twin that hands the comparison both (a quantised operand otherwise shows its codes alone).

``fe.row_argmax_decode`` calls ``cudnn.RowArgmaxDecode``, the greedy choice over the logits of a head cut to listed rows
(``docs/operations/pointwise/row_argmax_decode.md``): per bf16 row the lowest column of its largest value and the id the
table holds for that column, in one ordinary launch per call -- the entry has no launch knob.  The row's form is the
entry's whole config, the row width, which the adapter holds to the one width its row names of the model: the ids its
head is cut to.  The result is a vector of the call's own, in the id table's dtype.  The entry compares and copies
bits, so its band is bytes against the reference's reduction and indexed read on every row that holds no NaN.

``fe.gated_delta_net+torch_ref.gdn_chains`` calls ``cudnn.linear_attention.gated_delta_net``, the public gated
delta-rule operation (``docs/operations/LinearAttention.md``), for the linear-attention layer of a PROMPT PASS: the
recurrence of every token of every sequence of the pass in ONE call a layer, on the layer's state pool.  The operation
is the recurrence alone, so the block is that call between the reference chain's own functions: the causal conv with
its history and the beta / alpha projection in front of it, token by token at the decode step's shapes
(``torch_ref.gdn_conv``, ``torch_ref.gdn_gates``), and the gated RMSNorm with the 8-bit quantisation behind it
(``torch_ref.gdn_norm_quantize``).  The last rounding to bf16 of those two functions alone is not made token by token:
it is elementwise, so a pass collects the values of its tokens in front of it, in the accumulation precision, and
rounds them in one call for every ``ROUNDING_GROUP_ROWS`` rows of the pass (``_RoundedByGroup``) -- the bytes of the
rounding token by token, at one call of it a group in place of one a token.  The adapter decides nothing about the
operation's launches: it imports nothing
below the public function, passes no plan and no batch-invariance switch, and hands over the whole call -- the conv's
rows as contiguous queries, keys and values, the alpha and beta logits, one ``cu_seqlens`` row of the pass's tokens
per sequence, the session's pool in the decode slot layout (slot 0 the null slot, sequence ``i`` at slot ``i + 1``)
with the slot ids, and the layer's ``A_log`` and ``dt_bias`` -- so the operation's engine plans from the whole shape
and writes the state of every sequence into its slot, where the fused decode step and the verify step read it next.
A row may name ONE field of a form, ``PLAN``, which is passed as the operation's own ``plan_name=``; the default row
names none, so a run never pins a plan, and a plan of the operation that its own ranking does not put first is one
value in one row.  A plan the installation does not offer is a SKIP in the operation's words only where the operation
takes the same operands in its default form; any other decline is an ERROR -- then the operands are this adapter's.
The operation states no launch: its kernels are the engine's plan for the call (``census``: an ``engine`` entry --
held by name, printed, never counted).  The operation accumulates the state over the tokens of a call in its own
order, so the adapter names its twin: the reference chain of a pass, which keeps the rows in front of the gated norm
and makes the chain's codes of handed rows (``torch_ref.GdnPromptRecurrence``; band ``gdn_prompt_op``).  The key names
both parts of the block; ``torch_ref.gdn_chains`` in it stands for the three functions of the chain around the call
and is no name of ``torch_ref`` itself.

``fe.gated_delta_net+fe.causal_conv1d+fe.gated_norm_quant_prefill+torch_ref.gdn_gates`` is the same block with two more of
its parts on entries of the package, one call each for the whole pass: the causal conv on ``cudnn.ops.causal_conv1d``
(``docs/operations/causal_conv1d/causal_conv1d.md``) and the gated RMSNorm with the static 8-bit quantisation on
``cudnn.GatedNormQuantPrefill`` (``docs/operations/normalizations/gated_norm_quant_prefill.md``).  The conv is handed the
rows of the pass as channel-last storage of its own -- one copy, this adapter's launch: the rows it is handed are a
slice of the in-projection's rows -- with the history of every sequence as the initial state, and returns the conv's
rows and the history the pass leaves, which the adapter writes into the slots.  The norm reads the operation's rows and
the gate rows where they stand (the rows of the wider in-projection row bind as they are), the layer's norm weight and
static scale on the device, and writes the bf16 rows and the codes into buffers of the call's own.  The beta / alpha
projection has no entry and stays the chain's function (``torch_ref.gdn_gates``), in ONE call for every row of the
pass where the chain calls it once a token: the function is row-wise and keeps no state, so the adapter hands it the
rows of the pass as they stand.  That a row's value is the same bf16 value at both row counts is the multiply's
doing and no statement of the function, so a checked pass holds the values of that one call to the chain's, byte for
byte, on a line of its own (``tie_out``: ``gate values``).  It holds where the run accumulates in fp64, the default:
there the two sums of a row are far closer than a bf16 step.  Under fp32 accumulation (``reference_precision``
``ieee-fp32``) they are not -- a few values in ten thousand come out on the other side of a rounding -- so there the
adapter keeps the chain's calls, one a token, with their rounding once a group of tokens as in the block above.  The
conv sums its
four products in fp32 without a rounding in between, where the chain rounds every product to bf16, and the norm
normalises in fp32 and rounds once: the adapter names its twin, the chain of a pass that also keeps each part at the
entry's rounding points and the gate values token by token (``torch_ref.GdnPromptEntries``; band ``gdn_prompt_entries``).

``fe.gated_delta_net+fe.causal_conv1d+fe.gated_norm_quant_prefill+fe.batch_invariant_matmul_bf16`` is that block with its
fourth part on the package as well: the beta / alpha projection is ONE call of a bf16 multiply this sample builds with
the public graph API under the numerical note ``BATCH_INVARIANT`` (``fe_graph.MatmulBf16Graph``,
``fe_graph.GdnPromptGraphGatesBlock``).  Its adapter differs from the block above in the statements it overrides and
in nothing else.  The gate values are the graph's, on the normed rows and the stored bf16 weight where they stand,
whatever precision the reference accumulates in -- the kernel sums in fp32 and rounds once, so a checked pass holds them
to the chain's values in the band of that multiply and no longer byte for byte (``gate_values_band``; ``tie_out``:
``gate values``).  The recurrence is handed its operands where they stand, with no copy: the queries, keys and values
as the columns of the conv's rows where the conv entry wrote them, and the alpha and beta logits as the two column
ranges of the multiply's rows.  The operation documents that its operands may be strided views
(``docs/operations/LinearAttention.md``, "Operands may be strided views"): that sentence is what the logits rest on,
``[rows, V]`` operands the kernels do not move through TMA.  For the rank-3 operands they do move through TMA -- the
queries, keys and values -- the document goes on to a column slice of a wider per-token buffer whose token pitch and
column offset are multiples of 16 bytes, and the head counts the row names give that.  ``cu_seqlens`` is a row of the
plan: made at the block's first call for a pass size and kept.  And the history is read and written where the session
keeps it: the slots of
the pass are one slice of the pool -- the session made them a range and hands that range down as host integers beside
the tensor (``state.SequenceSlots``), so no value of the tensor is read --, the slice's contiguous copy is the initial
state and the slice itself what the conv entry writes the history into (its keyword ``final_states_out``).  With other
slot ids than the session's own tensor, with that tensor once it has been written in place, and with a package whose
conv has no such keyword, the history is read and written as the block above does it: the same bytes by an index.
The bytes do not say which of the two a call took, so the block does (``history_by``: ``"pool"`` or ``"index"``, of
its last call).  The scratch call of the plan's first use is a call as any other and leaves its word: behind planning
on a CUDA device ``history_by`` is already set -- to ``"pool"`` where the installed conv takes ``final_states_out``,
the scratch operands carry a pair as a state makes it -- whatever way the calls of the run then take.  So a run that
times or counts a call of this row reads the word BEHIND that call, for every call it counts.

**Launch order of a call of that row.**  A call does without six launches of the block above: the cast of the slot
ids, the gather and the scatter of the history, the copies of the two logits and ``cu_seqlens``.  Launches of PyTorch's
are left only in front of the multiply: two statements of this block -- the copy of the rows of the pass and the copy
of the history that is the conv's initial state -- and those the conv operation makes itself around its kernels, the
copy of the history it leaves into the pool among them.  The block's two, against the eight of the block above, are
counted by a test of a call on the host
(``test_a_call_of_the_row_of_the_multiply_writes_values_in_two_statements_of_its_own``); which launches the conv makes
is its own choice for the call, and the launches of a traced call on a GPU are the count of record.  What orders the
launches is each launch's own wait, and no launch of PyTorch's stands between the multiply and the recurrence any more:

* up to the conv entry -- the copy of the rows of the pass, the copy of the history, the conv's own launches and the
  copy of the history it leaves into the pool -- no launch carries the dependent-launch attribute, and none releases
  its dependents: each starts when the launch in front of it has ended.  The last item in front of the multiply, the
  conv operation's copy of the history into the slice of the pool, need not be a kernel: on a state of one token per
  sequence, where the slice is one dense block, it is a device-to-device memory copy on the stream.  Kernel or
  memory copy, it requests no overlap, and the toolkit lets a dependent launch overlap only with a KERNEL in front
  of it in the stream that requests it: the multiply starts when that copy has ended;
* the multiply carries the attribute where the package launches so, and waits in front of its first read.  It releases
  its dependents: at its entry in a pass of few rows (its engine's choice: 64 rows at most on some GPU classes), at
  its end otherwise;
* the first launch of the recurrence may therefore START while the multiply still runs.  It carries the attribute and
  its first statement is its wait, which returns when the multiply has ended -- and it reads the queries and keys,
  which the conv wrote, not what the multiply writes.  The multiply allocates its tensor memory BEHIND that release,
  so a dependent that held tensor memory while it waits could keep the multiply from ever ending: this one
  allocates no tensor memory, no shared memory and no barrier, it holds nothing the multiply still needs.  A first
  launch of the recurrence that allocates tensor memory in front of its wait may not stand here;
* each further launch of the recurrence waits, in front of its first read of memory, for the launch directly in
  front of it, and none of them releases its dependents -- the first launch included, so no further launch starts
  before the multiply has ended.  So the kernel that reads the logits passes its wait when
  the set-up launch has ended, which was not before the first launch had, which was not before the multiply had:
  the multiply's rows are complete when they are read;
* the gated norm + quantise carries no attribute: it starts when the recurrence has ended.

The copy of the rows of the pass in front of the conv stays: this block hands the conv its rows as the block above
does, on channel-last storage of the call's own.  The operation also reads token rows that stand at a pitch in a wider
buffer, for inference (``docs/operations/causal_conv1d/causal_conv1d.md``); neither block hands it such rows.

A provider row says in which form its entry is called (``row.form``: fields of the entry's own form, under the entry's names).
An adapter passes exactly those to the entry and nothing else that fixes the kernel, so the row is the whole statement;
``launch_facts`` hands the kernel check the entry's own answers for a row count -- the symbols of the kernels it compiled, its
form and its launch shape (the entry's ``kernel_symbols_for`` / ``form_for`` / ``launch_shape_for``).  ``serving`` says what
served the last call: the entry instance ``__call__`` launched and the row's fields as that instance states them.  On a real
device an adapter asks its entry, while the run is planned, for the launch of the run's row count: an entry that declines what its row claims is a
``ValueError`` -- the provider table is wrong, which a sample reports as an ``ERROR``, never as a ``SKIP``.

**First use is part of the plan.**  An entry gates the installed toolchain where it builds its kernel (the CuTe DSL's target
list, on some GPU classes its compiler), not where it is constructed.  So on a CUDA device an adapter builds the kernel of
the run's row count on scratch operands while the run is planned (``first_use``), before anything is loaded: what the
entry needs of the installation is then a ``SKIP`` that names the fix, in the entry's own words, and the build after the
load finds its kernel built.  A decline at that point is the installation's only where this adapter can name a
requirement the installation does not meet (``_unmet``: the part's target by cuDNN Frontend's public probe, and what the
entry's page states beyond it); any other decline is of the operands this adapter built -- a ``ValueError``, an ``ERROR``
before the load, because a faulty adapter must not read as an unsupported GPU.  The fused gate / up entry is built from
the row count alone, and its row count is held in front of the build (the entry states a launch for it, or the table
is wrong): there the adapter has built nothing a decline could be about, and one of that entry's requirements -- the
names its kernel is written on -- has no public probe this adapter could ask.  Every typed decline of that build is
therefore the entry's answer about the installation, and the ``SKIP``.

**The memory sentence comes first.**  The scratch operands of a first use are as large as the run's own (rows + 1 slots of
recurrent state for the fused step), so the first use is not made where a block is asked whether it serves
(``check_support`` allocates nothing): a plan makes it as a step of its own (``Plan.first_use``), after the memory
sentence has said that the run fits and before anything is loaded.  A run that does not fit is a ``SKIP`` with its
estimate, and nothing was allocated for it.
"""

from __future__ import annotations

import re
import struct

from ..census import Facts, Kernel, RecordingOnly
from ..state import PagedKvCache, RecurrentSlots, SequenceSlots, TokenSlots
from ..weights import (
    BLOCK,
    TILE_COLUMNS,
    TILE_ROWS,
    BandOrderRows,
    BandOrderWeight,
    BlockScaledTensor,
    InterleavedBlockScaledTensor,
    ScaledTensor,
    TiledBlockScaledTensor,
    tile_scales,
)
from . import FP8_ROW, PYTORCH_CHAIN, PYTORCH_CHAIN_WITH_MULTIPLY, BlockBase, GdnParams, attention_rows, split_qkvz

#: the files of the package this adapter runs, relative to the ``cudnn`` package: the source hash of ``check_environment``.
#: The list is closed under one rule, to its fixed point: a module under ``frost/``, ``_torch_stream.py``, ``cpp_launcher.py``,
#: ``_tupledict.py`` or ``_cutlass_*`` that a file of the list imports at module level is in the list, and so is the
#: ``__init__.py`` of every package such an import runs.  The rule names one module more, without its packages:
#: ``linear_attention/frost/gdn_tickets.py``, beside the two recurrence entries.  The kernels are built from those modules and
#: launched through them: an edit of one of them changes what a run launches, and the hash a run prints says so.  What a listed
#: file imports under none of these names is outside the hash.  At module level one kernel module is among those, and stays
#: outside by the same reading: ``gated_attention_block/kernels/quantize_mxfp8.py``, from which the listed
#: ``qk_norm_rope_tma.py`` takes the layout of the scale factors of its block-scaled epilogue.  The forward block this adapter
#: declares compiles that kernel without the epilogue -- the backward of the block-scaled format alone traces it.  Two other
#: listed files import the module inside functions, ``gated_attention_block/kernels/proj_gemm.py`` and
#: ``gated_attention_block/api.py``: every one of those functions is called by the block-scaled forms of the block alone, and
#: the form a row of this adapter calls the block in -- 8-bit projections around a bf16 attention -- is none of them.  So no
#: edit of the file changes what a run of this adapter launches; it joins the list with the first row whose block reaches one
#: of these uses.  A host test forms the fixed point again from the files
SOURCE_FILES = (
    "__init__.py",
    "linear_attention/frost/gdn_decode_fused.py",
    "linear_attention/frost/kernel/gdn_decode_fused_config.py",
    "linear_attention/frost/kernel/gdn_decode_fused_f16.py",
    "linear_attention/frost/kernel/gdn_geometry.py",
    "linear_attention/frost/gdn_verify_fused.py",
    "linear_attention/frost/kernel/gdn_verify_fused_config.py",
    "linear_attention/frost/kernel/gdn_verify_fused_f16.py",
    "linear_attention/frost/gdn_tickets.py",  # the reader tickets of the two recurrence entries: an operand of every launch of theirs
    "frost/launch_facts.py",
    "frost/init_order.py",  # what a call of the gate, the preparation and the norm entry runs in front of its launch
    "frost/capture.py",  # what that module asks in front of a launch: whether the stream is being captured into a CUDA graph
    "_torch_stream.py",  # ... and the stream and the device context it puts the launch behind
    "frost/pdl.py",  # the process-wide PDL opt-out every entry clears its launch knobs through
    "cpp_launcher.py",  # the launch of the two recurrence entries (``launch``): the call of the compiled kernel, or its record while a call is recorded
    "_tupledict.py",  # ... and the result type that module imports: it builds a recorded call's results of that type again
    "attention_gate/frost/gate_quant_decode.py",
    "attention_gate/frost/kernel/gate_quant_decode_config.py",
    "attention_gate/frost/kernel/gate_quant_decode_f16.py",
    "attention_gate/frost/gate_row_quant_decode.py",
    "attention_gate/frost/kernel/gate_row_quant_decode_config.py",
    "attention_gate/frost/kernel/gate_row_quant_decode_f16.py",
    "attention_prepare/frost/prepare_decode.py",
    "attention_prepare/frost/kernel/prepare_decode_config.py",
    "attention_prepare/frost/kernel/prepare_decode_f16.py",
    "gated_attention_block/cache_write_contract.py",  # the contract of the paged pools, which a call of the attention preparation runs
    # ``cudnn.GatedAttentionBlockFwd`` in its EXTEND form with 8-bit projections: the block and its own kernels -- the multiply of
    # the two projections, the norm and rotation, the cache write, the gate, the 8-bit cast.  Its attention is cuDNN
    # Frontend's attention forward, whose files are not listed: the version of the package and the hash of the extension name them
    "gated_attention_block/__init__.py",
    "gated_attention_block/api.py",
    "gated_attention_block/kernels/__init__.py",
    "gated_attention_block/kernels/proj_gemm.py",
    "gated_attention_block/kernels/qk_norm_rope.py",
    "gated_attention_block/kernels/qk_norm_rope_tma.py",
    "gated_attention_block/kernels/cache_write.py",
    "gated_attention_block/kernels/elementwise.py",
    "gated_attention_block/kernels/quantize.py",
    "norm/frost/add_norm_quant_decode.py",
    "norm/frost/kernel/add_norm_quant_decode_config.py",
    "norm/frost/kernel/add_norm_quant_decode_f16.py",
    "norm/frost/norm_pair_quant_decode.py",
    "norm/frost/kernel/norm_pair_quant_decode_config.py",
    "norm/frost/kernel/norm_pair_quant_decode_f16.py",
    "norm/frost/gated_norm_quant_prefill.py",
    "norm/frost/kernel/gated_norm_quant_prefill_config.py",
    "norm/frost/kernel/gated_norm_quant_prefill_f16.py",
    "gemm/frost/projection_decode/fp8_projection_decode.py",
    "gemm/frost/projection_decode/kernel/fp8_projection_decode_config.py",
    "gemm/frost/projection_decode/kernel/fp8_projection_decode_e4m3.py",
    "gemm/frost/swiglu_decode/swiglu_fp4_decode.py",
    "gemm/frost/swiglu_decode/kernel/swiglu_fp4_decode_config.py",
    "gemm/frost/swiglu_decode/kernel/swiglu_fp4_decode_nvfp4.py",
    "row_quantize/frost/row_quantize_fp4_decode.py",
    "row_quantize/frost/kernel/row_quantize_fp4_decode_config.py",
    "row_quantize/frost/kernel/row_quantize_fp4_decode_f16.py",
    "row_quantize/frost/row_quantize_fp8_decode.py",
    "row_quantize/frost/kernel/row_quantize_fp8_decode_config.py",
    "row_quantize/frost/kernel/row_quantize_fp8_decode_f16.py",
    "row_argmax/frost/row_argmax_decode.py",
    "row_argmax/frost/kernel/row_argmax_decode_config.py",
    "row_argmax/frost/kernel/row_argmax_decode_f16.py",
    # what the files above import at module level, to the fixed point: the package with its probe of the installed CuTe DSL,
    # the buffers an entry exchanges with its kernel, the tile primitives the kernels are written on, and the two helpers of
    # the multiply kernels
    "frost/__init__.py",
    "frost/buffers.py",
    "frost/compiled_cache.py",
    "frost/device.py",
    "frost/tile_dsl/__init__.py",
    "frost/tile_dsl/barrier.py",
    "frost/tile_dsl/handles.py",
    "frost/tile_dsl/pointwise.py",
    "frost/tile_dsl/regtile.py",
    "frost/tile_dsl/requirements.py",
    "frost/tile_dsl/rowwise.py",
    "frost/tile_dsl/sf_layout.py",
    "frost/tile_dsl/swizzle.py",
    "frost/tile_dsl/tma.py",
    "_cutlass_compat.py",
    "_cutlass_helpers/__init__.py",
    "_cutlass_helpers/static_persistent_tile_scheduler.py",
)
#: a field of the entry's form a provider row may name -> the constructor argument of ``cudnn.GdnDecodeFused`` that sets it
FORM_ARGUMENTS = {"PDL": "pdl", "PDL_RELEASE": "pdl_release"}
#: a field of the form a row of the public gated delta-rule operation may name -> the operation's own argument that sets
#: it: the name of ONE execution plan of the operation.  The default row names none: the operation's own ranking serves it
GDN_OP_ARGUMENTS = {"PLAN": "plan_name"}
#: the kernel by which PyTorch fills an int32 tensor (``torch.zeros``): how ``cudnn.GdnDecodeFused`` initialises its reader
#: tickets.  The pattern reads the kernel's name in both spellings a run meets: as the profiler records the launch
#: (``FillFunctor<int>``) and as the CUDA runtime states the node of a recorded sequence (mangled, ``FillFunctorIiE``)
TICKET_FILL = r"\bat::native::FillFunctor<int>|^_ZN2at6native\w*11FillFunctorIiE"
#: the field of the form of ``cudnn.GdnVerifyFused`` that is the step's shape and no constructor argument: the tokens per
#: sequence.  A row of that entry names it (the entry compiles one kernel per count, and the kernel's name does not say
#: which); the adapter holds every call's slot table to it
VERIFY_TOKENS = "TOKENS"
#: the fields of the form of ``cudnn.AttentionGateQuantDecode`` a provider row may name: ``THREADS`` goes into the entry's
#: config (``cfg=Cfg(THREADS=...)``), ``PDL_RELEASE`` is its launch knob ``pdl_release=``
GATE_FORM_FIELDS = ("THREADS", "PDL_RELEASE")
#: a field of the form of ``cudnn.AddNormQuantDecode`` a provider row may name -> the constructor argument that sets it; the
#: entry has no default for the first three (its forms are peers), so every call site of a row names them
NORM_FORM_ARGUMENTS = {"ADD": "add", "BF16_OUT": "bf16", "QUANT": "quant", "STORE_RESIDUAL": "store_residual", "PDL": "pdl", "PDL_RELEASE": "pdl_release"}
NORM_FORM_REQUIRED = ("ADD", "BF16_OUT", "QUANT")
#: the quantisation of a consumer's operand (``providers.Quant.fmt``) -> the entry's name for the codes that serve it
NORM_QUANT = {"fp8": "e4m3_static", "nvfp4": "nvfp4", "fp8_row": "e4m3_row"}
#: the codes the entry writes from a static scale it is handed; ``"e4m3_row"`` forms each row's scale from the row
NORM_STATIC = ("e4m3_static", "nvfp4")
#: the fields of the form of ``cudnn.Fp8ProjectionDecode`` a provider row may name, by how the adapter passes them: the
#: constructor arguments (``SPLIT_K`` is a numerics attribute of the entry, the other two its launch knobs), the fields of
#: its performance form (``form=ProjectionForm(...)``, passed as a whole: the entry then never takes its own pick) and the
#: weight's shape (``geometry=ProjectionGeometry(...)``), which a row names per call site.  A row names at least the split,
#: the weight tile, the ring depth and the shape: the entry is called on an explicit kernel, never on a default
PROJECTION_ARGUMENTS = {"SPLIT_K": "split_k", "SCALE_FORM": "scale_form", "PDL": "pdl", "PDL_RELEASE": "pdl_release"}
#: the value of ``SCALE_FORM`` under which the entry reads one scale per weight row and one per row of the step; a row
#: that does not name the field is the entry's default, one scale element per call
PER_CHANNEL_ROW = "per_channel_row"
PROJECTION_FORM_FIELDS = ("MMA_M", "STAGES", "TMEM_COLS", "TOKEN_TILE", "PREWAIT_WEIGHTS", "HOLD_TMEM")
PROJECTION_GEOMETRY = ("OUT_FEATURES", "IN_FEATURES")
PROJECTION_REQUIRED = ("SPLIT_K", "MMA_M", "STAGES", *PROJECTION_GEOMETRY)
#: the fields of the form of ``cudnn.SwigluFp4Decode`` a provider row names, by how the adapter passes them: the fields of
#: its config (``cfg=Cfg(...)``, passed as a whole: the entry then never takes a default of its own) and its launch knob
#: (``pdl=``).  A row names every one of them: the token tile of its row count, the weight stages ahead of the wait, the
#: L2 policy of the weight stream, the cap of the persistent grid, the launch attribute
SWIGLU_CONFIG_FIELDS = ("TOKEN_TILE", "PREWAIT_STAGES", "L2_EVICT_FIRST", "MAX_CLUSTERS")
SWIGLU_ARGUMENTS = {"PDL": "pdl"}
SWIGLU_REQUIRED = (*SWIGLU_CONFIG_FIELDS, *SWIGLU_ARGUMENTS)
#: a field of the form of ``cudnn.AttentionPrepareDecode`` a provider row names -> the constructor argument that sets it.  A row
#: names every one of them: the entry has no default for the first five, and its two launch knobs are stated, never left
PREPARE_ARGUMENTS = {
    "POSITIONS": "positions",
    "SECTION": "mrope_section",
    "PAGE_SIZE": "page_size",
    "POSITION_DTYPE": "position_dtype",
    "SLOT_DTYPE": "slot_dtype",
    "PDL": "pdl",
    "PDL_RELEASE": "pdl_release",
}
#: the fields of the form of ``cudnn.GatedAttentionBlockFwd`` a provider row names, under the block's own names: the layout
#: of its rows, of its lengths and of its attention cache, the page of that cache, and the precision -- the constructor of
#: the block's ``QuantSpec`` that takes a layer's four scales.  A row names every one of them
BLOCK_ARGUMENTS = ("thd", "cu_seqlens", "kv_source", "paged_kv_page_size", "quant")
#: a field of the form of ``cudnn.RowQuantizeFp4Decode`` -- and of ``cudnn.RowQuantizeFp8Decode``, whose config has the same
#: three fields -- a provider row names -> the constructor argument that sets it.  A row names all three: the row width, and
#: the two launch knobs each by itself -- the release is never left to follow the wait
ROW_QUANTIZE_ARGUMENTS = {"WIDTH": "width", "PDL": "pdl", "PDL_RELEASE": "pdl_release"}
#: the field of a row of the row argmax entry and the constructor argument it is passed as: the entry's whole config
ROW_ARGMAX_ARGUMENTS = {"WIDTH": "width"}
#: the entry's three launch facts: what the kernel check reads
LAUNCH_FACTS = ("kernel_symbols_for", "form_for", "launch_shape_for")
#: the first cuDNN Frontend version that carries an entry of this module, unless its adapter names a later one
#: (``EntryBlock.first_version``), and the CuTe DSL floor their pages state
FIRST_VERSION = "1.33.0"
DSL_FLOOR = (4, 8, 0)


def serves_floor(installed: str, floor: tuple) -> bool:
    """Whether a version string is at or above ``floor`` (three numbers).  The first three fields are read by their leading
    digits, so "4.8.1rc1" is 4.8.1 and serves a floor of 4.8.0; a pre-release or development build of the floor itself
    ("4.8.0rc1", "4.8.0.dev3") is below it."""
    public = installed.split("+")[0]
    numbers = [int(digits.group()) if (digits := re.match(r"\d+", field)) else 0 for field in public.split(".")[:3]]
    release = tuple(numbers + [0] * (3 - len(numbers)))
    before = re.match(r"\.?(a|b|rc|dev)", re.sub(r"^\d+(\.\d+)*", "", public), re.IGNORECASE)
    return release > tuple(floor) or (release == tuple(floor) and not before)


#: the entries of the process, one per (entry, device, geometry, form): an entry compiles once per form, and every session shares it
_ENTRIES: dict = {}
#: rows -> device bytes the first launch of that form took outside PyTorch's allocator in this process, as measured
_FIRST_LAUNCH: dict = {}
#: the (sequences, tokens) step shapes of the fused verify step that were launched in this process
_VERIFY_LAUNCHED: set = set()


def _outside_pool(device, launch) -> int:
    """Device bytes one launch took outside PyTorch's allocator: what the device reports as newly used across it, less what
    PyTorch's pool grew by.  Other processes on the GPU count in the first term."""
    import torch

    torch.cuda.synchronize(device)
    free, pool = torch.cuda.mem_get_info(device)[0], torch.cuda.memory_reserved(device)
    launch()
    torch.cuda.synchronize(device)
    return (free - torch.cuda.mem_get_info(device)[0]) - (torch.cuda.memory_reserved(device) - pool)


class EntryBlock(BlockBase):
    """An adapter to a cuDNN Frontend entry that states its launch: what such adapters share.  A subclass names the entry
    (``name``), builds it from the row's form (``_build``) and notes in ``__call__`` the entry object it launched and the
    row count (``_served``); the call log and the kernel check read the rest from here."""

    provider = "cuDNN FE"
    compiles = True
    captures = True  # one launch per call on the operands it is handed: a recorded launch sequence holds it
    name = ""  # the entry, as ``cudnn`` exports it
    what = ""  # what the entry is, for the sentence of an older package
    first_version = FIRST_VERSION  # the first cuDNN Frontend version that carries the entry, for that sentence
    _served = None  # (entry instance, rows) of the last call -- in place of ``rows`` the step shape, where an entry's form follows one
    _answer = None  # (entry instance, rows, what ``serving`` says of them): asked of an instance once, not once per call

    def _cudnn(self):
        import cudnn  # before torch in a sample's own imports; here torch is already loaded by the sample

        return cudnn

    def _build(self, device, site: str = ""):  # ``site``: the call site, for an entry that has one form per site
        raise NotImplementedError

    def _check_package(self) -> None:
        """The declines of the installed packages, each a ``NotImplementedError`` (a SKIP) that names the fix: a cuDNN
        Frontend without the entry, one whose entry states no launch facts where the run checks its kernels, a CuTe DSL
        below the entry's floor."""
        cudnn = self._cudnn()
        entry = getattr(cudnn, self.name, None)
        if entry is None:
            raise NotImplementedError(
                f"needs nvidia-cudnn-frontend with {self.what} (>= {self.first_version}); this is {cudnn.__version__}: install from the checkout (see README)"
            )
        if self.options.get("check_kernels") and not all(hasattr(entry, fact) for fact in LAUNCH_FACTS):
            raise NotImplementedError(
                f"the kernel check needs the launch facts of {self.entry} ({', '.join(LAUNCH_FACTS)}); this nvidia-cudnn-frontend "
                f"{cudnn.__version__} has none: install from the checkout (see README), or run without --check-kernels"
            )
        import importlib.metadata as metadata

        try:
            installed = metadata.version("nvidia-cutlass-dsl")
        except metadata.PackageNotFoundError:
            installed = None
        floor = ".".join(str(n) for n in DSL_FLOOR)
        if installed is None or not serves_floor(installed, DSL_FLOOR):
            raise NotImplementedError(f"{self.entry} needs nvidia-cutlass-dsl >= {floor}; this is {installed or 'not installed'}")

    def _check_claim(self, entry, rows: int) -> None:
        """On a real device: the row claims this run, so the entry must state a launch for its row count.  One that declines
        is a wrong table -- a ``ValueError``, which a sample reports as an ``ERROR`` and never as a ``SKIP``."""
        if not hasattr(entry, "launch_shape_for"):
            return
        try:
            entry.launch_shape_for(*self._step_of(rows))
        except (ValueError, NotImplementedError) as error:
            cc = self.facts.cc
            raise ValueError(
                f"the provider table is wrong: the row of {self.row.key} claims this run ({rows} row{'s' if rows != 1 else ''} on compute "
                f"capability {cc[0]}.{cc[1]}), and {self.entry} declines it: {error}"
            ) from None

    def _step_of(self, rows: int) -> tuple:
        """What the entry's launch facts are asked with for a run of ``rows`` rows: the row count.  An adapter whose entry
        states its launch per step shape says which shape that is."""
        return (rows,)

    #: the device types on which the plan makes the entry's first use: a kernel can be built for a CUDA device only (a host
    #: test names its own device here to run the step on a stand-in entry)
    first_use_devices = ("cuda",)

    def _scratch(self, sequences: int, tokens: int):
        """``(entry, operands)``: the entry of this row and scratch operands in the layout a step hands it."""
        raise NotImplementedError

    def _unmet(self) -> bool:
        """Whether the installation lacks something the entry needs on this GPU class, as far as this adapter can tell without
        the entry: the CuTe DSL's target of the part, by cuDNN Frontend's public probe.  A subclass adds what its entry's
        page states beyond that."""
        from cudnn.frost import cutedsl_runtime_available

        return not cutedsl_runtime_available(tuple(self.facts.cc))

    def _unmet_compiler_on_cc107(self) -> bool:
        """What the pages of several entries ask for beyond the part's target: on compute capability 10.7 a CuTe DSL whose
        compiler is CUDA 13.4 or later (the CUDA 12 flavour lists the target and cannot assemble it).  For the ``_unmet`` of
        an adapter whose entry's page says so."""
        if tuple(self.facts.cc) != (10, 7):
            return False
        from cutlass.base_dsl.version_info import CUDA_VERSION  # the compiler the installed CuTe DSL bound

        return (int(CUDA_VERSION.major), int(CUDA_VERSION.minor)) < (13, 4)

    def _sites(self) -> tuple:
        """The call sites the row serves that the model's wiring has (every such site for a model that names none): the
        forms a run builds.  A row without sites is called in its one form."""
        named = getattr(self.model, "sites", None)
        called = set(named()) if callable(named) else None
        return tuple(site for site in self.row.served if called is None or site in called) if self.row.sites else ("",)

    def _named(self) -> list:
        """The call sites the row serves (``ProviderRow.served``: not those it hands on to the next row), or the one
        unnamed site of a row that names none: every form the table states for this adapter."""
        return list(self.row.served) or [""]

    def _stated(self, entry, rows: int) -> dict:
        """The form an entry instance states for ``rows``, as the row's fields are looked up in it: the entry's own
        ``form_for``.  An adapter whose row names fields the entry states one level down says where."""
        return entry.form_for(*self._step_of(rows))

    def _declined(self, error, what: str) -> str:
        """The sentence for a typed decline of the entry at ``what``: the installation's where this adapter can name an unmet
        requirement, else the operands this adapter built."""
        if self._unmet():
            return f"{self.entry} declines this installation at {what}: {error}"
        return f"{self.entry} declined the operands this adapter built for {what}: {error}"

    def first_use(self, sequences: int, tokens: int) -> None:
        """While the run is planned, on a real CUDA device: build the entry's kernel for the run's row count on scratch operands.
        The entry gates the installed toolchain there, so its decline comes before the load: a ``NotImplementedError`` (a
        SKIP, in the entry's own words) where the installation does not meet a requirement this adapter can name
        (``_unmet``), a ``ValueError`` (an ERROR) for any other decline -- then the operands are this adapter's.

        The scratch operands are the size of the run (the fused step's recurrent state at 65,535 rows is 192 GiB), so this
        is not part of ``check_support``: a plan makes it after its memory sentence has held (``Plan.first_use``), and a
        run that does not fit the GPU is a SKIP with its estimate before anything is allocated for it."""
        import torch

        if not self.facts.total_bytes or "device" not in self.options:  # a plan on stated device facts builds nothing
            return
        if torch.device(self.options["device"]).type not in self.first_use_devices:
            return
        entry, operands = self._scratch(sequences, tokens)
        try:
            entry.compile(*operands)
        except NotImplementedError as error:
            if self._unmet():
                raise
            raise ValueError(self._declined(error, "its first use")) from None

    def serving(self):
        """What served the last call of this block: the entry instance ``__call__`` launched (its place among the entries of
        its kind in this process: one per device, geometry and form) and the fields of the row's form as THAT instance states
        them for the call's row count (its ``form_for``; for the call's step shape, where its form follows one).  Read from
        the object that was called, never from the row: an entry built without the row's knobs, or a call served from
        another instance, shows here.  Before the first call nothing has served and nothing was passed."""
        if self._served is None:
            return self.entry, ()
        entry, rows = self._served
        if self._answer is None or self._answer[0] is not entry or self._answer[1] != rows:
            place = next((n for n, built in enumerate((e for e in _ENTRIES.values() if type(e) is type(entry)), 1) if built is entry), 0)
            try:
                stated = self._served_stated(entry, rows)
            except (ValueError, NotImplementedError):  # no form stated for rows it has just served: the log shows none
                stated = {}
            form = tuple((name, stated[name]) for name, _ in self._served_form() if name in stated)
            self._answer = (entry, rows, (f"{self.entry} #{place}" if place else self.entry, form))
        return self._answer[2]

    def _served_stated(self, entry, call) -> dict:
        """The form the instance that served the last call states for THAT call, as the call log reads it: asked with what
        ``__call__`` kept of the call beside the instance (``_served``) -- its row count.  An adapter whose entry states its
        form per step shape keeps the shape of the operands it handed the entry and asks with that: what the log then
        shows is the call, whatever the row says."""
        return self._stated(entry, call)

    def _served_form(self) -> tuple:
        """The fields the call log reads from the instance that served the last call: those of the row's form.  An adapter
        whose row names call sites answers with the form of the last call's site."""
        return tuple(self.row.form)

    def launch_facts(self, rows: int, site: str = "") -> Facts:
        """The entry's own answers for ``rows``: the symbols of the kernels it has compiled for that row count, its form as plain
        data and its launch shape.  The entry's typed declines pass through: a row that claims a row count the entry does not
        serve is a wrong table."""
        entry = self._build(self.options.get("device", "cuda"))
        step = self._step_of(rows)
        return Facts(tuple(entry.kernel_symbols_for(*step)), self._stated(entry, rows), tuple(entry.launch_shape_for(*step)))


class GdnDecodeFusedBlock(EntryBlock):
    name = "GdnDecodeFused"
    what = "the fused linear-attention decode step"
    kernels = (Kernel("gdn_decode_fused", "cuDNN FE", "exact", launches=1, shape="entry"),)  # one launch per layer and step
    per_row = (0, 1, 2, 3)
    state_args = (5,)

    def _arguments(self) -> dict:
        """The constructor arguments the row's form stands for.  A field this adapter cannot pass is a wrong table."""
        unknown = [name for name, _ in self.row.form if name not in FORM_ARGUMENTS]
        if unknown:
            raise ValueError(
                f"provider row {self.row.key}: its form names {', '.join(unknown)}; this adapter passes {', '.join(FORM_ARGUMENTS)} to cudnn.GdnDecodeFused"
            )
        return {FORM_ARGUMENTS[name]: value for name, value in self.row.form}

    def check_support(self, sequences: int, tokens: int) -> None:
        self._check_package()
        self._arguments()
        if tokens != 1:
            raise NotImplementedError(f"cudnn.GdnDecodeFused is the one-token decode step; this run has {tokens} tokens per sequence")
        if self.facts.total_bytes and "device" in self.options:
            # on a real device: the entry's own typed decline (a part that holds no form) is a SKIP; once it is built, a row
            # count it does not serve is a wrong table.  Its first use, where it gates the installed toolchain, allocates
            # scratch operands of the run's size and is made after the memory sentence has held (``first_use``)
            self._check_claim(self._build(self.options["device"]), sequences * tokens)

    def reserve_bytes(self) -> int:
        """Device memory the kernel's first launch reserves outside PyTorch's allocator: the family's allowance for the GPU
        class, until a form was launched in this process (the reservation is then part of what the device reports as used)."""
        if _FIRST_LAUNCH:
            return 0
        reserve = getattr(self.model, "first_launch_reserve", {})
        return int(reserve.get(f"cc{self.facts.cc[0]}.x", 0))

    def first_launch(self) -> dict:
        return dict(_FIRST_LAUNCH)

    def recording_only(self, rows: int, site: str = "") -> tuple:
        """What a recording of a step holds for this entry beside its one launch per call: the initialisation of its reader
        tickets.  The entry keeps them per stream inside a graph capture and zeroes them on first use there, as it
        documents with its buffers (``cudnn.GdnDecodeFused.outputs``, ``counts``).  So a recording holds one fill of
        ``rows * TICKET_STRIDE`` int32 (the stride is the entry's geometry's), issued where the entry instance binds the
        tickets for its first launch of the recording; every later call that instance serves at this row count finds
        them, so the calls of a step share the one fill (``RecordingOnly.scratch``: the instance's tickets and their
        size).  A step launched from Python finds the tickets of its stream, made at the entry's first launch on it.
        An entry without ``reader_tickets`` keeps none per recording and states nothing."""
        entry = self._build(self.options.get("device", "cuda"))
        tickets = getattr(entry, "reader_tickets", None)
        if tickets is None:
            return ()
        size = rows * entry.geometry.TICKET_STRIDE
        # one launch: the entry zeroes the tickets of one size with one ``torch.zeros``, once per stream of a capture
        return (RecordingOnly(f"the fill of the reader tickets of {self.entry}", TICKET_FILL, (self.entry, id(tickets), size), launches=1),)

    def _build(self, device):
        import torch

        g = self.model.geometry
        device = torch.device(device)
        key = (str(device), g.la_key_heads, g.la_value_heads, g.hidden, self.model.norm_eps, tuple(self.row.form))
        if key not in _ENTRIES:
            cudnn = self._cudnn()
            from cudnn.linear_attention.frost import GdnGeometry

            geometry = GdnGeometry(g.la_key_heads, g.la_value_heads, g.hidden)
            _ENTRIES[key] = cudnn.GdnDecodeFused(device, eps=self.model.norm_eps, geometry=geometry, **self._arguments())
        return _ENTRIES[key]

    def _scratch(self, sequences: int, tokens: int):
        import torch

        g = self.model.geometry
        device = torch.device(self.options.get("device", "cuda"))
        rows, D, NV = sequences * tokens, g.la_head_dim, g.la_value_heads
        qkv = (2 * g.la_key_heads + NV) * D
        bf16 = dict(dtype=torch.bfloat16, device=device)
        x, z = split_qkvz(torch.zeros((rows, qkv + NV * D), **bf16), qkv, NV, D)
        several = self._state_tokens()
        pool = torch.zeros((rows * several + 1, NV, D, D), dtype=torch.float32, device=device)
        slots = RecurrentSlots(pool, torch.zeros((rows + 1, g.la_conv_width - 2 + several, qkv), **bf16), several)
        if several > 1:  # the prompt of a session that verifies behind it: token 0 of a pool of several tokens, as the state hands it out
            slots = slots.first_token()
        params = GdnParams(
            g.la_key_heads,
            NV,
            D,
            torch.zeros((qkv, g.la_conv_width), **bf16),
            torch.zeros(NV, dtype=torch.float32, device=device),
            torch.zeros(NV, **bf16),
            torch.ones(D, **bf16),
            torch.zeros((2 * NV, g.hidden), **bf16),
            torch.ones(1, dtype=torch.float32, device=device),
            1.0,
        )
        slot_ids = torch.arange(1, rows + 1, dtype=torch.int32, device=device)
        return self._build(device), self._operands(x, z, torch.zeros((rows, g.hidden), **bf16), slot_ids, params, slots)

    def _state_tokens(self) -> int:
        """The tokens per sequence of the state this plan's steps run on (the plan's option ``state_tokens``; 1 where it
        names none).  More than one: the steps of this plan are the decode steps of a prompt on token 0 of a state of
        several tokens per sequence -- the history operand then has that pool's slot stride, which is another compiled
        form of the entry, so the scratch operands are built in that layout."""
        return int(self.options.get("state_tokens", 1))

    def compile(self, sequences: int, tokens: int) -> None:
        import torch

        device, rows = torch.device(self.options.get("device", "cuda")), sequences * tokens
        entry, operands = self._scratch(sequences, tokens)
        try:
            entry.compile(*operands)  # built while the run was planned (``first_use``): the entry finds its kernel
            if rows not in _FIRST_LAUNCH:
                _FIRST_LAUNCH[rows] = _outside_pool(device, lambda: entry(*operands))
            elif self._state_tokens() > 1:  # the form of another layout at a row count that has launched: launched once here too
                entry(*operands)
        except NotImplementedError as error:  # after the plan nothing skips: the sentence says whose the decline is
            raise RuntimeError(self._declined(error, "its first launch")) from error

    @staticmethod
    def _operands(x, z, hidden, slot_ids, p, slots):
        """The entry's positional operands: ``(rows, x, conv_state, conv_weight, a_log, dt_bias, state, slot_ids, z, norm_weight,
        out_scale, hidden, ba_weight)``."""
        return (x.shape[0], x, slots.conv, p.conv_weight, p.a_log, p.dt_bias, slots.state, slot_ids, z, p.norm_weight, p.out_scale, hidden, p.ba_weight)

    def __call__(self, x, z, hidden, slot_ids, params, slots):
        import torch

        entry = self._build(x.device)
        self._served = (entry, int(x.shape[0]))  # what the call log of a traced step reads back (``serving``)
        try:
            qout = entry(*self._operands(x, z, hidden, slot_ids, params, slots))
        except NotImplementedError as error:
            raise RuntimeError(f"cudnn.GdnDecodeFused declined the operands of this step: {error}") from error
        return ScaledTensor(qout.view(torch.uint8).view(x.shape[0], -1), params.out_scale_value)


#: the rows of a pass (sequences x tokens) one call of the chain's last rounding takes at most, where a pass rounds the
#: values of its tokens together (``_RoundedByGroup``): what a pass holds in the accumulation precision in front of that
#: rounding is bounded by it, however long the prompt
ROUNDING_GROUP_ROWS = 1024


class _RoundedByGroup:
    """The values of one function of the reference chain for the tokens of a pass, rounded to bf16 where the function
    rounds them last -- by the function's own rounding (``torch_ref.round_bf16``), in one call for a group of tokens in
    place of one call a token.  The rounding is elementwise, and so are the two casts behind it -- to the accumulation
    precision, in which the function returns its rounded values, and to bf16, in which a pass hands them on: an element
    of a group goes through what it went through token by token, and has those bytes.  ``take`` is handed the values of
    the next token as the function leaves them in front of that rounding, ``[sequences, width]`` in the accumulation
    precision (``rounded=False``); a group is the tokens whose rows are ``ROUNDING_GROUP_ROWS`` at most, and one token
    at least.  ``rows`` -> ``[rows, width]`` bf16, sequence by sequence."""

    def __init__(self, sequences: int):
        self.tokens = max(1, ROUNDING_GROUP_ROWS // sequences)  # of a group
        self.group, self.rounded = [], []

    def take(self, values) -> None:
        self.group.append(values)
        if len(self.group) == self.tokens:
            self._round()

    def _round(self) -> None:
        import torch

        from .torch_ref import round_bf16

        values = torch.stack(self.group, dim=1)  # [sequences, tokens of the group, width]
        self.group = []  # the tokens' own tensors go before the rounding makes its temporaries
        self.rounded.append(round_bf16(values).to(values.dtype).to(torch.bfloat16))  # the function's cast of its rounded values, then the pass's

    def rows(self):
        import torch

        if self.group:  # the last group of a pass, where it is a part of one
            self._round()
        return torch.cat(self.rounded, dim=1).flatten(0, 1)


class GatedDeltaNetPromptBlock(BlockBase):
    """The linear-attention layer of a prompt pass with its recurrence on ``cudnn.linear_attention.gated_delta_net``, the
    public operation in its default form: one call a layer for every token of every sequence of the pass, in place on
    the layer's state pool.  The conv, the beta / alpha projection and the gated norm + quantise around it are the
    reference chain's own functions (the module's docstring)."""

    provider = "cuDNN FE + PyTorch"
    compiles = True
    #: the operation's kernels are its engine's plan for the call; around them the chains' families
    kernels = (Kernel("gdn_forward", "cuDNN FE", "engine"), *PYTORCH_CHAIN_WITH_MULTIPLY)
    per_row = (0, 1, 2)
    state_args = (5,)
    #: the device types on which the plan makes the operation's first use (a host test names its own to run it on a stand-in)
    first_use_devices = ("cuda",)
    rows = None  # of the last call: what the operation returned, ``[rows, V, D]`` bf16 -- what the block check compares

    def __init__(self, row, model, facts, options):
        from . import acc_dtype

        super().__init__(row, model, facts, options)
        self.acc = acc_dtype(options)
        self.eps = float(getattr(model, "norm_eps", 1e-6))

    def _arguments(self) -> dict:
        """The operation's arguments the row's form stands for.  A field this adapter cannot pass is a wrong table."""
        unknown = [name for name, _ in self.row.form if name not in GDN_OP_ARGUMENTS]
        if unknown:
            raise ValueError(
                f"provider row {self.row.key}: its form names {', '.join(unknown)}; this adapter passes {', '.join(GDN_OP_ARGUMENTS)} to "
                "cudnn.linear_attention.gated_delta_net"
            )
        return {GDN_OP_ARGUMENTS[name]: value for name, value in self.row.form}

    def _operation(self):
        """The public operation, or ``None`` where the installed package has none that takes a state pool."""
        import inspect

        try:  # a subpackage of cudnn: imported here, where torch is already loaded by the sample
            from cudnn.linear_attention import gated_delta_net as operation
        except ImportError:
            return None
        if "state_indices" not in inspect.signature(operation).parameters:
            return None
        return operation

    def _unmet(self) -> bool:
        """Whether the installation lacks what the operation's engine needs on this GPU class, as far as this adapter can
        tell without the operation: the CuTe DSL's target of the part, by cuDNN Frontend's public probe."""
        from cudnn.frost import cutedsl_runtime_available

        return not cutedsl_runtime_available(tuple(self.facts.cc))

    @staticmethod
    def _declines() -> tuple:
        """The operation's typed declines: an engine's ``NotImplementedError`` and the graph's own "not supported" -- no
        engine admits the call, or the graph offers no plan of the name it was handed."""
        import cudnn

        return (NotImplementedError, cudnn.cudnnGraphNotSupportedError)

    def check_support(self, sequences: int, tokens: int) -> None:
        self._arguments()
        if tokens < 2:
            raise NotImplementedError(
                "cudnn.linear_attention.gated_delta_net serves a prompt pass of two tokens per sequence or more; a part of one is a decode step"
            )
        self._installed()

    def _installed(self) -> None:
        """A ``NotImplementedError`` (a SKIP) where the installation has not what the row needs: the public operation with a
        state pool, and the CuTe DSL its engine builds its kernels with."""
        import cudnn

        if self._operation() is None:
            raise NotImplementedError(
                "needs nvidia-cudnn-frontend whose cudnn.linear_attention.gated_delta_net takes a state pool (state_indices); this is "
                f"{cudnn.__version__}: install from the checkout (see README)"
            )
        import importlib.metadata as metadata

        try:
            installed = metadata.version("nvidia-cutlass-dsl")
        except metadata.PackageNotFoundError:
            installed = None
        if installed is None or not serves_floor(installed, DSL_FLOOR):
            floor = ".".join(str(n) for n in DSL_FLOOR)
            raise NotImplementedError(f"{self.entry} needs nvidia-cutlass-dsl >= {floor}; this is {installed or 'not installed'}")

    def _scratch(self, sequences: int, tokens: int) -> tuple:
        """Scratch operands of a pass in the layout the wiring hands the block: zero rows, a zero pool, the weights' shapes."""
        import torch

        g = self.model.geometry
        device = torch.device(self.options.get("device", "cuda"))
        rows, D, NV = sequences * tokens, g.la_head_dim, g.la_value_heads
        qkv = (2 * g.la_key_heads + NV) * D
        bf16 = dict(dtype=torch.bfloat16, device=device)
        x, z = split_qkvz(torch.zeros((rows, qkv + NV * D), **bf16), qkv, NV, D)
        said = SequenceSlots.made(1, sequences, device)  # as a state makes them: the tensor, and the same slots as host integers
        slot_ids = said.ids
        slots = RecurrentSlots(
            torch.zeros((sequences + 1, NV, D, D), dtype=torch.float32, device=device),
            torch.zeros((sequences + 1, g.la_conv_width - 1, qkv), **bf16),
            sequence_slots=said,
        )
        params = GdnParams(
            g.la_key_heads,
            NV,
            D,
            torch.zeros((qkv, g.la_conv_width), **bf16),
            torch.zeros(NV, dtype=torch.float32, device=device),
            torch.zeros(NV, **bf16),
            torch.ones(D, **bf16),
            torch.zeros((2 * NV, g.hidden), **bf16),
            torch.ones(1, dtype=torch.float32, device=device),
            1.0,
        )
        return x, z, torch.zeros((rows, g.hidden), **bf16), slot_ids, params, slots, tokens

    def first_use(self, sequences: int, tokens: int) -> None:
        """While the run is planned, on a real CUDA device: one call of the block on scratch operands of the pass's shape.
        The operation builds the kernels of its plan for that shape there and gates the installed toolchain, so its
        decline comes before the load: a ``NotImplementedError`` (a SKIP, in the operation's own words) where the
        installation does not meet a requirement this adapter can name (``_unmet``), or where the row names a field
        and the operation takes the same operands without it (``_default_form_serves``: it then declines what the row
        passes -- no plan of that name here); a ``ValueError`` (an ERROR) for any other decline -- then the operands
        are this adapter's, whatever the row names.  Made after the memory sentence has held (``Plan.first_use``)."""
        import torch

        if not self.facts.total_bytes or "device" not in self.options:  # a plan on stated device facts launches nothing
            return
        if torch.device(self.options["device"]).type not in self.first_use_devices:
            return
        try:
            self(*self._scratch(sequences, tokens))
        except RuntimeError as error:
            declined = error.__cause__
            if not isinstance(declined, self._declines()):
                raise
            name = self._declining()
            if self._unmet():
                raise NotImplementedError(f"{name} declines this installation at its first use: {declined}") from None
            if self.row.form and self._default_form_serves(sequences, tokens):
                raise NotImplementedError(f"{name} declines what the row passes at its first use ({form_of(self.row.form)}): {declined}") from None
            raise ValueError(f"{name} declined the operands this adapter built for its first use: {declined}") from None

    def _declining(self) -> str:
        """The entry a decline of the last call is the answer of, as a sentence names it: the operation."""
        return self.entry.split(" ")[0]

    def _default_form_serves(self, sequences: int, tokens: int) -> bool:
        """Whether the operation takes the scratch operands of the pass's shape in its default form -- the row's form left
        out.  It then declined what the row names, not the operands."""
        import dataclasses

        plain = type(self)(dataclasses.replace(self.row, form=()), self.model, self.facts, self.options)
        plain.check_support(sequences, tokens)  # a block of the plan of this pass, as the plan checked this one: what it holds a call to is that plan's
        try:
            plain(*plain._scratch(sequences, tokens))
        except RuntimeError as error:
            if not isinstance(error.__cause__, self._declines()):
                raise
            return False
        return True

    def _recurrence(self, q, k, v, g, beta, cu_seqlens, pool, slot_ids, a_log, dt_bias):
        """The one place this adapter reaches cuDNN Frontend: the public operation in the form of a prompt with a state pool
        -- queries and keys normalised and the write gate formed in the kernel, the decay from ``A_log`` and ``dt_bias``,
        the pool read at ``slot_ids`` and written back there -- with the row's form and nothing else that selects a
        launch.  Returns the rows ``[rows, V, D]``."""
        o, _ = self._operation()(
            q,
            k,
            v,
            g,
            beta,
            cu_seqlens,
            initial_state=pool,
            state_indices=slot_ids,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            safe_gate=True,
            a_log=a_log,
            dt_bias=dt_bias,
            **self._arguments(),
        )
        return o

    def compared(self, out):
        """What the block check compares with the twin: the rows the operation returned, in front of the chain the block
        shares with the reference, and the codes that chain made of them (printed, never gated)."""
        return (self.rows, out.codes)

    def twin(self, reference):
        """The reference chain of a pass, which keeps its rows in front of the gated norm."""
        from .torch_ref import GdnPromptRecurrence

        return GdnPromptRecurrence(reference.row, reference.model, reference.facts, reference.options)

    def __call__(self, x, z, hidden, slot_ids, params, slots, tokens):
        import torch

        from .torch_ref import gdn_conv, gdn_gates, gdn_norm_quantize

        p, sequences = params, int(slot_ids.shape[0])
        K0, V0 = p.key_heads * p.head_dim, 2 * p.key_heads * p.head_dim
        xs, hs = x.unflatten(0, (sequences, tokens)), hidden.unflatten(0, (sequences, tokens))
        conv, gates = _RoundedByGroup(sequences), _RoundedByGroup(sequences)
        for t in range(tokens):  # the chains in front of the operation, at the decode step's shapes: the history moves on with every token
            conv.take(gdn_conv(xs[:, t], slot_ids, p, slots, self.acc, rounded=False))
            gates.take(gdn_gates(hs[:, t], p, self.acc, rounded=False))
        c = conv.rows()  # [rows, channels], sequence by sequence: every value the chain's bf16 value, rounded once a group of tokens
        ba = gates.rows()  # [rows, 2 V]: the beta logits first, then the alpha logits
        q = c[:, :K0].unflatten(1, (p.key_heads, p.head_dim)).contiguous()
        k = c[:, K0:V0].unflatten(1, (p.key_heads, p.head_dim)).contiguous()
        v = c[:, V0:].unflatten(1, (p.value_heads, p.head_dim)).contiguous()
        g, beta = ba[:, p.value_heads :].contiguous(), ba[:, : p.value_heads].contiguous()
        cu_seqlens = torch.arange(0, (sequences + 1) * tokens, tokens, dtype=torch.int32, device=x.device)  # the rows of a pass: tokens per sequence
        try:
            self.rows = self._recurrence(q, k, v, g, beta, cu_seqlens, slots.state, slot_ids, p.a_log, p.dt_bias)
        except self._declines() as error:
            raise RuntimeError(f"cudnn.linear_attention.gated_delta_net declined the operands of this pass: {error}") from error
        return gdn_norm_quantize(self.rows, z, p, self.eps, self.acc)


class GdnPromptEntriesBlock(GatedDeltaNetPromptBlock):
    """The linear-attention layer of a prompt pass with three of its four parts on entries of cuDNN Frontend, each ONE call
    a layer for every token of every sequence of the pass: the causal conv (``cudnn.ops.causal_conv1d``, the history of
    every sequence in and out), the recurrence (``cudnn.linear_attention.gated_delta_net``, in place on the layer's state
    pool, as the block above calls it) and the gated RMSNorm with the static 8-bit quantisation
    (``cudnn.GatedNormQuantPrefill``).  The beta / alpha projection has no entry: the chain's function, ONE call a layer
    for every row of the pass as well where the run accumulates in fp64 (``_gate_values``), and the chain's calls
    token by token where it accumulates in fp32 (``_gate_values_by_token``)."""

    #: the conv's kernels are the operation's route for the call and the recurrence's its engine's plan; the norm's entry is
    #: one launch a call; around them the chains' families (the beta / alpha projection, the copies and gathers of this adapter)
    kernels = (
        Kernel("causal_conv1d", "cuDNN FE", "engine"),
        Kernel("gdn_forward", "cuDNN FE", "engine"),
        Kernel("gated_norm_quant_prefill", "cuDNN FE", "exact", 1),
        *PYTORCH_CHAIN_WITH_MULTIPLY,
    )
    #: set around a call a check of the pass compares (``tie_out.PassTap``); every other call keeps none of the three below
    #: (``conv``, ``normed``, ``gate_values``), so a plan a session caches for a pass size holds none of these comparison
    #: tensors of the pass it last ran.  ``rows`` is none of the three: what the recurrence last returned stays with the
    #: block, compared or not, until a later call replaces it
    comparing = False
    conv = None  # of a compared call: the conv's rows ``[rows, channels]`` bf16, as the entry returned them
    normed = None  # of a compared call: the gated norm's rows ``[rows, V * D]`` bf16, as the entry wrote them
    gate_values = None  # of a compared call: the beta / alpha logits ``[rows, 2 V]`` bf16, as the one call of the chain's function made them
    #: how a checked pass holds those values to the chain's token by token, by the name of a band (``tie_out.BANDS``):
    #: byte for byte where they are the chain's own function in one call; an adapter whose values a kernel makes names that kernel's band
    gate_values_band = "bitwise"
    #: how the last call of this block took the history of its sequences: ``"index"`` -- the cast of the slot ids, the
    #: gather and the scatter, the one way of this block --, ``"pool"`` on a row that takes it as one slice of the session's
    #: pool (``fe_graph.GdnPromptGraphGatesBlock``), ``None`` until the block's first call.  Where a plan makes a first
    #: use (``first_use``: a real CUDA device) that first call is its scratch call, so behind planning the word is
    #: already set, by a call that is none of the run's.  The two ways leave the same bytes, so nothing else of a run
    #: says which was taken: whoever times or counts a call of a row that has both reads it here BEHIND that call, for
    #: every call it counts
    history_by = None
    _asked = "cudnn.linear_attention.gated_delta_net"  # the entry the last call reached last: whose answer a decline is

    def _declining(self) -> str:
        return self._asked

    def release(self) -> None:
        """Drops the three tensors a compared call kept for the comparison alone: ``conv``, ``normed`` and
        ``gate_values``.  Behind the comparison the block holds none of these.  It still holds ``rows``, what the
        recurrence last returned, until a later call replaces it."""
        self.conv = self.normed = self.gate_values = None

    def _causal_conv(self):
        """The public conv, or ``None`` where the installed package has none that takes and returns a history."""
        import inspect

        try:
            from cudnn.ops import causal_conv1d as operation
        except ImportError:
            return None
        named = inspect.signature(operation).parameters
        return operation if "initial_states" in named and "return_final_states" in named else None

    def _norm_entry(self):
        """The class of the gated norm + quantise entry, or ``None`` where the installed package has none."""
        import cudnn

        try:
            return cudnn.GatedNormQuantPrefill
        except (AttributeError, ImportError):
            return None

    def _installed(self) -> None:
        import cudnn

        super()._installed()
        for found, what in (
            (self._causal_conv(), "cudnn.ops.causal_conv1d with a history (initial_states)"),
            (self._norm_entry(), "cudnn.GatedNormQuantPrefill"),
        ):
            if found is None:
                raise NotImplementedError(f"needs nvidia-cudnn-frontend with {what}; this is {cudnn.__version__}: install from the checkout (see README)")

    def _norm(self, device, heads: int):
        """The entry of the gated norm for ``heads`` value heads on ``device``, in the form that writes the bf16 rows beside
        the codes, built once."""
        key = ("GatedNormQuantPrefill", str(device), heads, self.eps)
        if key not in _ENTRIES:
            entry = self._norm_entry()(device, heads, self.eps, bf16=True, quant="e4m3_static")
            entry.compile()
            _ENTRIES[key] = entry
        return _ENTRIES[key]

    def _conv_rows(self, x, slot_ids, p, slots, sequences: int, tokens: int):
        """The conv of every token of the pass in one call -> ``[rows, channels]`` bf16, sequence by sequence.  The entry
        reads channel-last rows of its own: the rows of the pass are copied once into ``[sequences, tokens, channels]``.
        The history of every sequence goes in as the initial state and what the entry returns for it is written back
        into the slots: the last columns of the old history and the rows of the pass, as that many decode steps leave it."""
        self.history_by = "index"
        idx = slot_ids.long()
        rows = x.unflatten(0, (sequences, tokens)).contiguous()
        weight = p.conv_weight if p.conv_weight.is_contiguous() else p.conv_weight.contiguous()
        history = slots.conv_storage[idx].transpose(1, 2).contiguous()  # [sequences, channels, taps]: a block of the call's own
        out, history = self._causal_conv()(rows.transpose(1, 2), weight, None, "silu", initial_states=history, return_final_states=True)
        slots.conv_storage[idx] = history.transpose(1, 2)
        return out.transpose(1, 2).flatten(0, 1)

    def _gated_norm(self, o, z, p):
        """The gated norm and the codes of every row of the pass in one call -> ``(rows [rows, V * D] bf16, codes [rows,
        V * D] uint8)``, buffers of the call's own."""
        import torch

        rows, width = o.shape[0], p.value_heads * p.head_dim
        normed = torch.empty((rows, width), dtype=torch.bfloat16, device=o.device)
        codes = torch.empty((rows, width), dtype=torch.float8_e4m3fn, device=o.device)
        self._norm(o.device, p.value_heads)(o if o.is_contiguous() else o.contiguous(), z, p.norm_weight, p.out_scale, codes, normed)
        return normed, codes.view(torch.uint8)

    def _gate_values(self, hidden, p):
        """The beta / alpha logits of every row of the pass -> ``[rows, 2 V]`` bf16, the beta logits first: ONE call of
        the chain's function over the rows of the pass, in the run's accumulation precision.  The chain calls that
        function once a token, with one row a sequence; a checked pass holds these values to the chain's byte for
        byte (``compared``, ``tie_out``: the line ``gate values``)."""
        import torch

        from .torch_ref import gdn_gates

        return gdn_gates(hidden, p, self.acc).to(torch.bfloat16)

    def _gate_values_by_token(self, hidden, p, sequences: int, tokens: int):
        """The same logits as the chain makes them -> ``[rows, 2 V]`` bf16: the chain's function once a token, one row a
        sequence, in the pass's row order, with its rounding once a group of tokens (``_RoundedByGroup``: the bytes of
        the rounding token by token).  The way of a run that accumulates in fp32: there the multiply does not sum a
        row's products to the same bf16 value at both row counts, and one call over the rows of the pass gives other
        bytes than the chain's calls."""
        from .torch_ref import gdn_gates

        hs, gates = hidden.unflatten(0, (sequences, tokens)), _RoundedByGroup(sequences)
        for t in range(tokens):  # the chain's function, at the decode step's shapes
            gates.take(gdn_gates(hs[:, t], p, self.acc, rounded=False))
        return gates.rows()  # every value the chain's bf16 value, rounded once a group of tokens

    def _logits(self, hidden, p, sequences: int, tokens: int):
        """The beta / alpha logits a call feeds its recurrence -> ``[rows, 2 V]`` bf16.  The projection has no entry on
        this row: the chain's function -- one call for the rows of the pass where the run accumulates in fp64
        (``_gate_values``), the chain's calls token by token, rounded once a group of tokens, where it accumulates in
        fp32 (``_gate_values_by_token``)."""
        import torch

        if self.acc == torch.float64:
            return self._gate_values(hidden, p)
        return self._gate_values_by_token(hidden, p, sequences, tokens)

    def _heads(self, columns, heads: int, dim: int):
        """Columns of the conv's rows as an operand of the recurrence -> ``[rows, heads, dim]``: a contiguous copy of the
        call's own."""
        return columns.unflatten(1, (heads, dim)).contiguous()

    def _gate_operands(self, ba, heads: int):
        """The logits of a call as the two operands of the recurrence -> ``(g, beta)``, ``[rows, V]`` each: the alpha
        logits (the second half of a row) and the beta logits (the first), as contiguous copies of the call's own."""
        return ba[:, heads:].contiguous(), ba[:, :heads].contiguous()

    def _cu_seqlens(self, sequences: int, tokens: int, device):
        """The first row of every sequence among the rows of a pass, and the row count -> ``[sequences + 1]`` int32 on
        ``device``: made in every call."""
        import torch

        return torch.arange(0, (sequences + 1) * tokens, tokens, dtype=torch.int32, device=device)

    def compared(self, out):
        """What the block check compares with the twin: the rows the operation returned and the codes of the call, as the
        block above hands them, then the conv's rows and the gated norm's rows -- each as its entry wrote it -- and the
        gate values the one call of the chain's function made.  The last three are those of a call made while
        ``comparing`` was set; of any other call they are ``None``."""
        return (self.rows, out.codes, self.conv, self.normed, self.gate_values)

    def twin(self, reference):
        """The reference chain of a pass, which also keeps each part at its entry's rounding points and its own gate
        values, token by token; it is handed this block, whose conv rows of the same call its recurrence is fed for
        the band of the operation."""
        from .torch_ref import GdnPromptEntries

        return GdnPromptEntries(reference.row, reference.model, reference.facts, reference.options, block=self)

    def __call__(self, x, z, hidden, slot_ids, params, slots, tokens):
        p, sequences = params, int(slot_ids.shape[0])
        K0, V0 = p.key_heads * p.head_dim, 2 * p.key_heads * p.head_dim
        declines = self._declines()
        try:
            self._asked = "cudnn.ops.causal_conv1d"
            c = self._conv_rows(x, slot_ids, p, slots, sequences, tokens)
            ba = self._logits(hidden, p, sequences, tokens)  # the beta / alpha logits, as the row makes them
            q = self._heads(c[:, :K0], p.key_heads, p.head_dim)
            k = self._heads(c[:, K0:V0], p.key_heads, p.head_dim)
            v = self._heads(c[:, V0:], p.value_heads, p.head_dim)
            g, beta = self._gate_operands(ba, p.value_heads)
            cu_seqlens = self._cu_seqlens(sequences, tokens, x.device)
            self._asked = "cudnn.linear_attention.gated_delta_net"
            self.rows = self._recurrence(q, k, v, g, beta, cu_seqlens, slots.state, slot_ids, p.a_log, p.dt_bias)
            self._asked = "cudnn.GatedNormQuantPrefill"
            normed, codes = self._gated_norm(self.rows, z, p)
        except declines as error:
            raise RuntimeError(f"{self._asked} declined the operands of this pass: {error}") from error
        if self.comparing:  # the twin of this call reads the conv's rows, the comparison all three
            self.conv, self.normed, self.gate_values = c, normed, ba
        return ScaledTensor(codes, p.out_scale_value)


def form_of(form) -> str:
    """The fields of a row's form as a sentence names them: ``PLAN='name'``."""
    return ", ".join(f"{name}={value!r}" for name, value in form)


class GdnVerifyFusedBlock(EntryBlock):
    """``cudnn.GdnVerifyFused``: the fused linear-attention step for ``T`` tokens per sequence in one launch per layer -- the
    conv, the recurrence and the gated norm of every token in turn, the state after token ``t`` written to the slot of
    (sequence, ``t``), the conv history shifted by the step's rows; in the form the row names, ``TOKENS`` included."""

    name = "GdnVerifyFused"
    what = "the fused linear-attention verify step"
    kernels = (Kernel("gdn_verify_fused", "cuDNN FE", "exact", launches=1, shape="entry"),)  # one launch per layer and step
    per_row = (0, 1, 2, 3)
    state_args = (5,)
    batch_note = (
        "cudnn.GdnVerifyFused states replay-identical bytes and no batch invariance between one sequence and several: one sequence takes "
        "another association of the gated norm's sum than two and more, so the last bits of its output differ by design "
        '(docs/operations/determinism.md: "Replay only")'
    )

    def _arguments(self) -> dict:
        """The constructor arguments the row's form stands for.  A field this adapter cannot pass, or a form that does not
        name the tokens per sequence, is a wrong table."""
        unknown = [name for name, _ in self.row.form if name not in FORM_ARGUMENTS and name != VERIFY_TOKENS]
        if unknown or VERIFY_TOKENS not in dict(self.row.form):
            what = f"names {', '.join(unknown)}" if unknown else f"does not name {VERIFY_TOKENS}"
            raise ValueError(
                f"provider row {self.row.key}: its form {what}; this adapter passes {', '.join(FORM_ARGUMENTS)} to cudnn.GdnVerifyFused "
                f"and holds every step to the row's {VERIFY_TOKENS}, the tokens per sequence"
            )
        return {FORM_ARGUMENTS[name]: value for name, value in self.row.form if name in FORM_ARGUMENTS}

    def _tokens(self) -> int:
        return int(dict(self.row.form)[VERIFY_TOKENS])

    def _step_of(self, rows: int) -> tuple:
        """The step shape the entry's facts take: ``(sequences, tokens)`` of a run of ``rows`` rows at the row's tokens."""
        return (rows // self._tokens(), self._tokens())

    def check_support(self, sequences: int, tokens: int) -> None:
        self._check_package()
        self._arguments()
        if tokens != self._tokens():  # the row's tokens range selected a run its form does not name
            raise ValueError(
                f"the provider table is wrong: the row of {self.row.key} says {VERIFY_TOKENS} {self._tokens()} and was selected for a run of {tokens} tokens per sequence"
            )
        if self.facts.total_bytes and "device" in self.options:
            # on a real device: the entry's own typed decline (a part that holds no form) is a SKIP; once it is built, a step
            # shape it does not serve is a wrong table.  Its first use follows the memory sentence (``first_use``)
            self._check_claim(self._build(self.options["device"]), sequences * tokens)

    def reserve_bytes(self) -> int:
        """Device memory the kernel's first launch reserves outside PyTorch's allocator: the family's allowance for the GPU
        class, until a fused step was launched in this process."""
        if _FIRST_LAUNCH or _VERIFY_LAUNCHED:
            return 0
        reserve = getattr(self.model, "first_launch_reserve", {})
        return int(reserve.get(f"cc{self.facts.cc[0]}.x", 0))

    def recording_only(self, rows: int, site: str = "") -> tuple:
        """What a recording of a verify step holds for this entry beside its one launch per call: the initialisation of its
        reader tickets, as for the decode entry (``GdnDecodeFusedBlock.recording_only``).  The entry sizes them by its
        requests -- the sequences of the step, not its rows -- so a recording holds one fill of ``sequences *
        TICKET_STRIDE`` int32, issued where the entry instance binds the tickets for its first launch of the recording
        and shared by the calls of the step.  An entry without ``reader_tickets`` keeps none and states nothing."""
        entry = self._build(self.options.get("device", "cuda"))
        tickets = getattr(entry, "reader_tickets", None)
        if tickets is None:
            return ()
        size = self._step_of(rows)[0] * entry.geometry.TICKET_STRIDE
        return (RecordingOnly(f"the fill of the reader tickets of {self.entry}", TICKET_FILL, (self.entry, id(tickets), size), launches=1),)

    def _build(self, device, site: str = ""):  # one form per row: the call site is not read
        import torch

        g = self.model.geometry
        device = torch.device(device)
        key = ("gdn_verify_fused", str(device), g.la_key_heads, g.la_value_heads, g.hidden, self.model.norm_eps, tuple(self.row.form))
        if key not in _ENTRIES:
            cudnn = self._cudnn()
            from cudnn.linear_attention.frost import GdnGeometry

            geometry = GdnGeometry(g.la_key_heads, g.la_value_heads, g.hidden)
            _ENTRIES[key] = cudnn.GdnVerifyFused(device, eps=self.model.norm_eps, geometry=geometry, **self._arguments())
        return _ENTRIES[key]

    def _scratch(self, sequences: int, tokens: int):
        import torch

        g = self.model.geometry
        device = torch.device(self.options.get("device", "cuda"))
        rows, D, NV = sequences * tokens, g.la_head_dim, g.la_value_heads
        qkv = (2 * g.la_key_heads + NV) * D
        bf16 = dict(dtype=torch.bfloat16, device=device)
        x, z = split_qkvz(torch.zeros((rows, qkv + NV * D), **bf16), qkv, NV, D)
        slots = RecurrentSlots(
            torch.zeros((rows + 1, NV, D, D), dtype=torch.float32, device=device),
            torch.zeros((sequences + 1, g.la_conv_width - 2 + tokens, qkv), **bf16),
            tokens,
        )
        params = GdnParams(
            g.la_key_heads,
            NV,
            D,
            torch.zeros((qkv, g.la_conv_width), **bf16),
            torch.zeros(NV, dtype=torch.float32, device=device),
            torch.zeros(NV, **bf16),
            torch.ones(D, **bf16),
            torch.zeros((2 * NV, g.hidden), **bf16),
            torch.ones(1, dtype=torch.float32, device=device),
            1.0,
        )
        table = TokenSlots.build(sequences, tokens, device)
        return self._build(device), self._operands(x, z, torch.zeros((rows, g.hidden), **bf16), table, params, slots)

    def compile(self, sequences: int, tokens: int) -> None:
        entry, operands = self._scratch(sequences, tokens)
        try:
            entry.compile(*operands)  # built while the run was planned (``first_use``): the entry finds its kernel
            entry(*operands)  # the first launch of the compiled kernel, before the first step
            _VERIFY_LAUNCHED.add((sequences, tokens))
        except NotImplementedError as error:  # after the plan nothing skips: the sentence says whose the decline is
            raise RuntimeError(self._declined(error, "its first launch")) from error

    @staticmethod
    def _operands(x, z, hidden, table, p, slots):
        """The entry's positional operands: ``(qkv, z, hidden, ba_weight, A_log, dt_bias, ssm_state, state_indices, cu_seqlens,
        num_accepted_tokens, norm_weight, out_scale, conv_state, conv_weight)``."""
        return (
            x,
            z,
            hidden,
            p.ba_weight,
            p.a_log,
            p.dt_bias,
            slots.state,
            table.indices,
            table.cu_seqlens,
            table.accepted,
            p.norm_weight,
            p.out_scale,
            slots.conv,
            p.conv_weight,
        )

    def _served_stated(self, entry, call) -> dict:
        """The form the instance states for the step shape of the slot table the last call handed it (``_served``): the
        ``TOKENS`` of the call log is the tokens per sequence of that table -- read from the call, where the row's own
        field asked back would say nothing about it."""
        return entry.form_for(*call)

    def _held(self, table) -> None:
        """A call's slot table against the row, before anything is launched: the table of a step of several tokens per
        sequence, at the row's ``TOKENS``.  Anything else is a ``ValueError``: the wiring hands the block a step its row
        does not name."""
        if not isinstance(table, TokenSlots):
            raise ValueError(
                f"cudnn.GdnVerifyFused takes the slot table of a step of several tokens per sequence; this block is handed {type(table).__name__}: "
                "the session's state was built for one token per sequence"
            )
        if table.tokens != self._tokens():
            raise ValueError(
                f"provider row {self.row.key}: its form says {VERIFY_TOKENS} {self._tokens()}; the step hands it a slot table of {table.tokens} tokens per sequence"
            )

    def __call__(self, x, z, hidden, table, params, slots):
        import torch

        self._held(table)
        entry, rows = self._build(x.device), int(x.shape[0])
        # what the call log of a traced step reads back (``serving``): the instance, and the step shape of the slot table it is
        # handed with this call -- its ``state_indices`` operand, [sequences, tokens] -- not the row's
        self._served = (entry, tuple(int(n) for n in table.indices.shape))
        out = torch.empty((rows, params.value_heads, params.head_dim), dtype=torch.float8_e4m3fn, device=x.device)  # this call's own
        try:
            entry(*self._operands(x, z, hidden, table, params, slots), out)
        except NotImplementedError as error:
            raise RuntimeError(f"cudnn.GdnVerifyFused declined the operands of this step: {error}") from error
        return ScaledTensor(out.view(torch.uint8).view(rows, -1), params.out_scale_value)


def attention_block_geometry(model):
    """The geometry ``cudnn.GatedAttentionBlockFwd`` is declared with for an attention layer of ``model``: its widths, the
    rotary width, and the causal mask of a chunk that attends to the positions its sequence already holds."""
    from cudnn.gated_attention_block import GatedAttentionBlockGeometry

    g = model.geometry
    return GatedAttentionBlockGeometry(
        d_model=g.hidden,
        h_q=g.attn_heads,
        h_kv=g.attn_kv_heads,
        d_head=g.attn_head_dim,
        rope_dim=g.rotary_dim,
        qk_norm_eps=float(getattr(model, "norm_eps", 1e-6)),
        causal_bottom_right=True,
    )


def attention_band_order(merged, model) -> BandOrderWeight:
    """The merged stored in-projection of an attention layer of ``model`` -- 8-bit codes with their one scale, ``[q | gate]``
    per query head, then the keys, then the values -- in the band order ``cudnn.GatedAttentionBlockFwd`` multiplies on:
    the queries of every head, the gates, the keys, the values.  Built once per weight, at load, by the block's own
    helper (``cudnn.gated_attention_block.qkvg_from_vllm``: a permutation of the rows of code bytes, under the same
    scale); nothing of a call lays a weight out.  The result states its way back to the checkpoint's order
    (``BandOrderWeight.back``), which the load holds it to byte for byte before it keeps it."""
    import torch
    from cudnn.gated_attention_block import qkvg_from_vllm

    if not isinstance(merged, ScaledTensor) or isinstance(merged.scale, torch.Tensor):
        has = "one scale per weight row" if isinstance(merged, ScaledTensor) else type(merged).__name__
        raise ValueError(f"cudnn.GatedAttentionBlockFwd multiplies on the merged 8-bit in-projection with its one scale; this weight has {has}")
    g, device = model.geometry, merged.codes.device
    H, HK, D = g.attn_heads, g.attn_kv_heads, g.attn_head_dim
    unused = torch.zeros(D, dtype=torch.bfloat16, device=device)  # the helper also forms the two norm weights; the adapter makes its own, per layer
    banded, _, _ = qkvg_from_vllm(merged.codes.view(torch.float8_e4m3fn), unused, unused, attention_block_geometry(model))
    row = torch.arange(2 * H * D, dtype=torch.int64, device=device)
    head, within = row // (2 * D), row % (2 * D)
    back = torch.cat(
        [
            torch.where(within < D, head * D + within, H * D + head * D + within - D),  # a query row; a gate row
            torch.arange(2 * H * D, 2 * (H + HK) * D, dtype=torch.int64, device=device),  # the keys and the values stay where they are
        ]
    )
    return BandOrderWeight(banded.contiguous().view(torch.uint8), merged.scale, back)


class AttentionPrepareDecodeBlock(EntryBlock):
    """``cudnn.AttentionPrepareDecode``: per row of a step ``q_out = rot(n(q, q_weight))``, the gate rows copied, and ``rot(n(k,
    k_weight))`` and the value row written into the two halves of the cache's pool at the row's slot -- ``n`` the RMSNorm of
    a head row rounded once to bf16, ``rot`` the rotation of its rotary part by the row's position; one launch per
    attention layer and step, in the form the row names."""

    name = "AttentionPrepareDecode"
    what = "the attention preparation decode step"
    kernels = (Kernel("attention_prepare", "cuDNN FE", "exact", launches=1, shape="entry"),)  # one launch per attention layer and step
    per_row = (0, 1)
    state_args = (1,)  # the layer's cache: the kernel writes the keys and values of the step's rows into its pool
    cache_page = 64  # the positions of a page of the pool this adapter hands its entry: the session builds its state in that layout
    _twin = None

    def _arguments(self) -> dict:
        """The constructor arguments the row's form stands for.  A field this adapter cannot pass, or a form that leaves one
        of them to the entry, is a wrong table."""
        form = dict(self.row.form)
        unknown = [name for name in form if name not in PREPARE_ARGUMENTS]
        missing = [name for name in PREPARE_ARGUMENTS if name not in form]
        if unknown or missing:
            what = f"names {', '.join(unknown)}" if unknown else f"does not name {', '.join(missing)}"
            raise ValueError(
                f"provider row {self.row.key}: its form {what}; this adapter passes {', '.join(PREPARE_ARGUMENTS)} to cudnn.AttentionPrepareDecode, "
                "and never leaves one of them to the entry's own default"
            )
        return {PREPARE_ARGUMENTS[name]: value for name, value in form.items()}

    def check_support(self, sequences: int, tokens: int) -> None:
        self._check_package()
        self._arguments()
        if self.facts.total_bytes and "device" in self.options:
            self._check_claim(self._build(self.options["device"]), sequences * tokens)  # the first use follows the memory sentence

    def _unmet(self) -> bool:
        """Beyond the part's target: what the entry's page asks of the compiler on compute capability 10.7."""
        return super()._unmet() or self._unmet_compiler_on_cc107()

    def _build(self, device, site: str = ""):  # one form per row: the call site is not read
        import torch

        device, g, eps = torch.device(device), self.model.geometry, self.model.norm_eps
        widths = (g.attn_heads, g.attn_kv_heads, g.attn_head_dim, g.rotary_dim)
        key = ("attention_prepare_decode", str(device), widths, eps, tuple(self.row.form))
        if key not in _ENTRIES:
            arguments = self._arguments()
            cudnn = self._cudnn()
            from cudnn.attention_prepare import AttentionPrepareGeometry

            try:
                _ENTRIES[key] = cudnn.AttentionPrepareDecode(device, AttentionPrepareGeometry(*widths), eps, **arguments)
            except (NotImplementedError, TypeError, ValueError) as error:  # the entry declines the widths or the form the table hands it
                raise ValueError(f"the provider table is wrong: {self.entry} declines the geometry or the form of the row of {self.row.key}: {error}") from None
        return _ENTRIES[key]

    def twin(self, reference):
        """The reference block this adapter is compared with: the preparation at the kernel's rounding points, in the position
        form of the row."""
        from . import torch_ref

        if self._twin is None:
            self._twin = torch_ref.AttentionPrepareRounded(reference.row, self.model, self.facts, self.options)
            self._twin.order = dict(self.row.form)["POSITIONS"]
        return self._twin

    def _operands(self, qkv, q_weight, k_weight, cos_sin, positions, k_pool, v_pool, slots) -> tuple:
        """The entry's operands for the rows ``qkv`` ``[rows, 2 heads x D + 2 key / value heads x D]`` of an in-projection --
        per query head its row and its gate row side by side, then the key rows, then the value rows, or the four bands
        one after another where the rows say so (``attention_rows``): four VIEWS of them either way, nothing copied,
        and the entry takes their strides per launch -- and the outputs of this call, which are its own: never the
        entry's pair, which its next call of that row count overwrites.  A row of one position row is handed the first
        of the table's three."""
        import torch

        g = self.model.geometry
        rows, H, D = int(qkv.shape[0]), g.attn_heads, g.attn_head_dim
        q, gate, k, v = attention_rows(qkv, H, g.attn_kv_heads, D)
        if dict(self.row.form)["POSITIONS"] != "3d":
            positions = positions[0]
        q_out = torch.empty((rows, H, D), dtype=torch.bfloat16, device=qkv.device)
        gate_out = torch.empty((rows, H, D), dtype=torch.bfloat16, device=qkv.device)
        return (q, gate, k, v, q_weight, k_weight, cos_sin, positions, k_pool, v_pool, slots, q_out, gate_out)

    def _scratch(self, sequences: int, tokens: int):
        """``(entry, operands)`` on scratch tensors of the run's row count: rows of zeros, a pool of ONE page, the table of one
        position.  Row ``n`` has slot ``n``: the rows past the page name no row of the pool, and write none."""
        import torch

        g, device = self.model.geometry, torch.device(self.options.get("device", "cuda"))
        rows, bf16 = sequences * tokens, dict(dtype=torch.bfloat16, device=device)
        qkv = torch.zeros((rows, 2 * g.attn_out + 2 * g.attn_kv_heads * g.attn_head_dim), **bf16)
        weight = torch.zeros(g.attn_head_dim, **bf16)
        pool = torch.zeros((1, g.attn_kv_heads, self.cache_page, 2 * g.attn_head_dim), **bf16)
        cos_sin = torch.zeros((1, g.rotary_dim), **bf16)
        positions = torch.zeros((3, rows), dtype=torch.int64, device=device)
        slots = torch.arange(rows, dtype=torch.int64, device=device)
        halves = (pool[..., : g.attn_head_dim], pool[..., g.attn_head_dim :])
        return self._build(device), self._operands(qkv, weight, weight, cos_sin, positions, *halves, slots)

    def first_use(self, sequences: int, tokens: int) -> None:
        """While the run is planned, on a real CUDA device, in two steps.  The entry's build is handed nothing of this
        adapter's -- its compile key is its construction -- so every typed decline of it is the entry's answer about the
        installation and passes through as it is: a ``NotImplementedError``, the SKIP in the entry's own words.  Then ONE
        call on scratch operands of the run's row count: the entry imports the contract of the paged pools and launches
        its kernel there, not in the first step.  A decline of that call is of the operands this adapter built -- a
        ``ValueError``, an ERROR -- unless it was raised from an ``ImportError``: what the call needs of the installation
        could not be imported, which is the installation's again."""
        import torch

        if not self.facts.total_bytes or "device" not in self.options:  # a plan on stated device facts builds nothing
            return
        if torch.device(self.options["device"]).type not in self.first_use_devices:
            return
        self._build(self.options["device"]).compile()  # handed nothing: a decline is the entry's own sentence, before an operand is made
        entry, operands = self._scratch(sequences, tokens)
        try:
            entry(*operands)
        except NotImplementedError as error:
            if isinstance(error.__cause__, ImportError):
                raise
            raise ValueError(f"{self.entry} declined the operands this adapter built for its first use: {error}") from None
        except (TypeError, ValueError) as error:
            raise ValueError(f"{self.entry} declined the operands this adapter built for its first use: {error}") from None

    def compile(self, sequences: int, tokens: int) -> None:
        entry, operands = self._scratch(sequences, tokens)
        try:
            entry.compile()  # built while the run was planned (``first_use``): the entry finds its kernel
            entry(*operands)  # a launch of the compiled kernel at the run's row count, before the first step
        except NotImplementedError as error:  # after the plan nothing skips: the sentence says whose the decline is
            raise RuntimeError(self._declined(error, "its first launch")) from error

    def __call__(self, qkv, cache, position, params):
        if not isinstance(cache, PagedKvCache) or cache.page != self.cache_page:
            has = f"pages of {cache.page} positions" if isinstance(cache, PagedKvCache) else type(cache).__name__
            raise ValueError(
                f"cudnn.AttentionPrepareDecode writes an attention cache that is a pool of pages of {self.cache_page} positions; this block is handed {has}: "
                "the session's state was built for another plan"
            )
        entry, rows = self._build(qkv.device), int(qkv.shape[0])
        self._served = (entry, rows)  # what the call log of a traced step reads back (``serving``)
        cos_sin, positions, slots = cache.at(position)  # the position reaches the kernel as rows of the state's tables, through the cache alone
        operands = self._operands(qkv, params.q_norm, params.k_norm, cos_sin, positions, cache.k_pool, cache.v_pool, slots)
        try:
            entry(*operands)
        except NotImplementedError as error:
            raise RuntimeError(f"cudnn.AttentionPrepareDecode declined the operands of this step: {error}") from error
        q_out, gate_out = operands[-2:]
        return q_out, gate_out.view(rows, -1)  # the tensors the entry wrote: the gates as the rows the gate block reads


#: the declarations of ``cudnn.GatedAttentionBlockFwd`` of the process, one per (device ordinal, form, widths, sequences,
#: tokens per sequence, layout of the pool and of the page table, launch stream): each with the workspace, the constant
#: row starts and the buffers of the operands the adapter forms per call.  A declaration compiles once, and every
#: session that launches on its stream shares it.  It holds what its launches write -- the workspace, the buffers, the
#: scales of the layer it was last called for -- so it is ONE stream's: a stream runs the launches of its sessions in
#: the order they were issued, and nothing orders the launches of two streams
_BLOCKS: dict = {}


def _ordinal(device) -> tuple:
    """A device as the key of a cache of the process: its type and its ordinal -- of ``cuda`` without one, the current
    device's, so ``cuda`` and ``cuda:0`` are one key."""
    import torch

    device = torch.device(device)
    index = device.index
    if index is None and device.type == "cuda":
        index = torch.cuda.current_device()
    return device.type, index


def _stream(device):
    """The stream a call on ``device`` launches on, as the key of a cache of the process: the handle of PyTorch's current
    stream of the calling thread on that device; ``None`` off CUDA, where nothing is launched."""
    import torch

    device = torch.device(device)
    return torch.cuda.current_stream(device).cuda_stream if device.type == "cuda" else None


class GatedAttentionExtendBlock(EntryBlock):
    """``cudnn.GatedAttentionBlockFwd`` in its EXTEND form with 8-bit projections and bf16 attention: an attention layer of
    a prompt pass in ONE call, from the 8-bit operand of its in-projection to its branch ``[rows, hidden]`` bf16 -- the
    in-projection on the stored codes, the norm and the rotation of queries and keys, the keys and values of the chunk
    written into the layer's pool of pages, the attention of every token over the positions its sequence holds up to
    its own, the gate, its 8-bit cast and the out-projection on the stored codes.  The rows of a call stand sequence
    by sequence, ``tokens`` per sequence; behind it the pool holds ``tokens`` positions more per sequence, where the
    decode step's preparation and attention read them next.

    The block is called in the form its row names (``BLOCK_ARGUMENTS``) and declared for the exact shape of a call --
    ``sequences x tokens`` rows, no pad row -- on the session's own pool and page table, once per shape, layout and
    launch stream (``_BLOCKS``); a plan makes the declaration and compiles it before the load, on scratch operands in
    the layout the session's state will have: the pages of its capacity and the page-table row of the run's maximum
    length (``first_use``, ``_layout``), so the first pass finds the declaration its plan made.  The scales of a
    layer are the block's four per-tensor scalars, written before every call (``update_quant_scales``: three fills on
    the launch stream).

    A declaration is mutable -- its workspace, at several sequences the buffers of a call's rows, the scales it holds
    -- so sessions share one only on ONE launch stream, PyTorch's current stream where the block is declared and
    called (``_stream``): there a call's writes and its launches run in the order the calls were issued, one after
    another.  Sessions on two streams have a declaration each, and a pass on another stream than its plan's declares
    its own at its first call.

    What the adapter hands the block beside the tensors of the call: the in-projection in the block's band order,
    which the load keeps for it (``stored_operands``), and the out-projection's stored codes; per layer the two norm
    weights as ``1 + w``, formed in fp32 and rounded to bf16 once; the cos / sin rows of the chunk's positions with
    their halves side by side, from the state's table; the slots of the chunk's rows, the page table and the positions
    every sequence holds behind the chunk, from the state's tables.  At one sequence the cos / sin rows and the slots
    are views; at several the rows of the tables are copied sequence by sequence into buffers of the declaration,
    one launch each."""

    name = "GatedAttentionBlockFwd"
    what = "the gated attention block with its paged EXTEND form and 8-bit projections"
    #: one call of the block: eight launches, in this order -- the in-projection, the norm and rotation, the cache write, the
    #: attention's setup, the attention, the gate, the 8-bit cast, the out-projection (the multiply's kernel a second time).
    #: Held by name and place: the block states no symbols and no launch shape, and nothing is launched between the eight.
    #: Beside them the adapter's own preparation of a call, PyTorch's: a layer's norm weights and the cos / sin rows of a
    #: table once each, at several sequences the rows of the state's tables
    kernels = (
        Kernel("attention_block_fp8_matmul", "cuDNN FE", "exact", launches=1),
        Kernel("attention_block_qk_norm_rope", "cuDNN FE", "exact", launches=1),
        Kernel("attention_block_cache_write", "cuDNN FE", "exact", launches=1),
        Kernel("attention_block_attention_setup", "cuDNN FE", "exact", launches=1),
        Kernel("attention_block_attention", "cuDNN FE", "exact", launches=1),
        Kernel("attention_block_gate", "cuDNN FE", "exact", launches=1),
        Kernel("attention_block_quantize_fp8", "cuDNN FE", "exact", launches=1),
        Kernel("attention_block_fp8_matmul", "cuDNN FE", "exact", launches=1),
        *PYTORCH_CHAIN,
    )
    first_version = "1.36.0"
    cache_page = 64  # the block writes and reads a pool of pages of that many positions
    attended_tables = True  # ... through the state's page table and lengths
    state_args = (5,)
    captures = False  # a pass is never recorded: the adapter writes the layer's scales and, at several sequences, its operand rows per call
    _twin = None
    _last = None  # the declaration that served the last call
    _rotary = None  # (the state's cos / sin table, cos rows, sin rows): the rows with their halves side by side, built once per table
    _norms = None  # id of a layer's parameters -> (the parameters, 1 + q norm, 1 + k norm)

    def __init__(self, row, model, facts, options):
        super().__init__(row, model, facts, options)
        handed = getattr(model, "layer_weights", lambda block: {})("attention.prompt")
        if set(handed) != {"in_proj", "out_proj"}:
            raise ValueError(
                f"provider row {row.key}: {self.entry} takes the two projections of an attention layer; this model names {sorted(handed) or 'none'}"
            )
        #: the stored weights the block multiplies on: the in-projection in its band order, the out-projection as the checkpoint has it
        self.stored_operands = {handed["in_proj"]: lambda merged: attention_band_order(merged, self.model), handed["out_proj"]: None}

    # ------------------------------------------------------------------ what the installation and the table must hold
    def _check_package(self) -> None:
        """As for every entry of this module, without the launch facts: the block states none, and the kernel check of a
        pass holds its kernels by name, count and place."""
        cudnn = self._cudnn()
        if getattr(cudnn, self.name, None) is None:
            raise NotImplementedError(
                f"needs nvidia-cudnn-frontend with {self.what} (>= {self.first_version}); this is {cudnn.__version__}: install from the checkout (see README)"
            )
        import importlib.metadata as metadata

        try:
            installed = metadata.version("nvidia-cutlass-dsl")
        except metadata.PackageNotFoundError:
            installed = None
        floor = ".".join(str(n) for n in DSL_FLOOR)
        if installed is None or not serves_floor(installed, DSL_FLOOR):
            raise NotImplementedError(f"{self.entry} needs nvidia-cutlass-dsl >= {floor}; this is {installed or 'not installed'}")

    def _arguments(self) -> dict:
        """The form the row names, as the block's constructor takes it.  A field this adapter cannot pass, a form that
        leaves one of them to the block's own default, and a page other than the one this adapter tells the session to
        build its state in are wrong tables."""
        form = dict(self.row.form)
        unknown = [name for name in form if name not in BLOCK_ARGUMENTS]
        missing = [name for name in BLOCK_ARGUMENTS if name not in form]
        if unknown or missing:
            what = f"names {', '.join(unknown)}" if unknown else f"does not name {', '.join(missing)}"
            raise ValueError(
                f"provider row {self.row.key}: its form {what}; this adapter passes {', '.join(BLOCK_ARGUMENTS)} to {self.entry}, "
                "and never leaves one of them to the block's own default"
            )
        if form["paged_kv_page_size"] != self.cache_page:
            raise ValueError(
                f"provider row {self.row.key}: its form says paged_kv_page_size {form['paged_kv_page_size']!r}; this adapter has the session build "
                f"its attention cache in pages of {self.cache_page} positions"
            )
        return form

    def _quant(self, scales: tuple):
        """The block's precision for a layer's four scales: the constructor of its ``QuantSpec`` the row's form names."""
        from cudnn.gated_attention_block import QuantSpec

        make = getattr(QuantSpec, str(self._arguments()["quant"]), None)
        if make is None:
            raise ValueError(
                f"provider row {self.row.key}: its form says quant {self._arguments()['quant']!r}, which is no constructor of the block's QuantSpec"
            )
        return make(*scales)

    def check_support(self, sequences: int, tokens: int) -> None:
        self._arguments()
        self._check_package()
        if tokens < 2:
            raise ValueError(
                f"the provider table is wrong: the row of {self.row.key} claims a call of {tokens} token per sequence; the block's EXTEND form starts at 2"
            )

    def twin(self, reference):
        """The reference chain of a pass's attention layer, kept stage by stage: the block is judged at its branch, at the
        gated attention output and at the pool rows it wrote (``tie_out``: ``attention_block_extend``)."""
        from . import torch_ref

        if self._twin is None:
            self._twin = torch_ref.AttentionPromptStages(self.row if reference is None else reference.row, self.model, self.facts, self.options)
        return self._twin

    def serving(self):
        """What served the last call: the fields of the row's form as the declaration that was called states them -- read
        from that object, never from the row.  Before the first call nothing has served."""
        import torch

        if self._last is None:
            return self.entry, ()
        block = self._last.block
        stated = {name: getattr(block, name, None) for name in BLOCK_ARGUMENTS}
        held = stated["quant"]  # the QuantSpec of the declaration: its attention dtype says which constructor makes it
        stated["quant"] = "bf16_attention" if getattr(held, "attention_dtype", None) is torch.bfloat16 else type(held).__name__
        return self.entry, tuple(stated.items())

    def launch_facts(self, rows: int, site: str = ""):
        return None  # the block states no launch facts: its kernels are held by name

    # ------------------------------------------------------------------ the declaration
    def _layout(self, sequences: int, tokens: int) -> tuple:
        """``(pages a sequence owns, entries of a page-table row)`` of the state the session of this plan builds, by the
        state's own two rules (``state.PageTable``): the pages of the session's capacity (``options["capacity"]``) and
        the page-table row of the run's maximum length (``options["max_model_len"]``).  A plan no session made states
        neither: the layout of a state of ``tokens`` positions."""
        from ..state import PageTable

        capacity = int(self.options.get("capacity") or self.options.get("max_model_len") or tokens)
        pages = PageTable.pages(self.cache_page, capacity)
        return pages, PageTable.width(self.cache_page, pages, int(self.options.get("max_model_len") or capacity))

    def _declared(self, device, sequences: int, tokens: int, k_pool, v_pool, blocks, scales: tuple):
        """The declaration for ``sequences x tokens`` rows on a pool and a page table of this layout, for the stream the
        caller launches on, compiled; built at its first use.  ``scales`` are those of the layer that asks first: every
        call writes its own."""
        import torch

        g = self.model.geometry
        form = self._arguments()
        key = (
            _ordinal(device),
            tuple(form.items()),
            (g.hidden, g.attn_heads, g.attn_kv_heads, g.attn_head_dim, g.rotary_dim, float(getattr(self.model, "norm_eps", 1e-6))),
            sequences,
            tokens,
            (tuple(k_pool.shape), tuple(k_pool.stride()), tuple(v_pool.stride())),
            (tuple(blocks.shape), tuple(blocks.stride())),
            _stream(device),
        )
        made = _BLOCKS.get(key)
        if made is not None:
            return made
        from types import SimpleNamespace

        from cudnn.gated_attention_block import GatedAttentionBlockFwd

        rows, bf16 = sequences * tokens, dict(dtype=torch.bfloat16, device=device)
        codes = dict(dtype=torch.float8_e4m3fn, device=device)
        width = 2 * (g.attn_heads + g.attn_kv_heads) * g.attn_head_dim
        norm = torch.ones(g.attn_head_dim, **bf16)
        samples = (  # read for their shape, dtype and strides alone
            torch.empty((rows, g.hidden), **codes),
            torch.empty((width, g.hidden), **codes),
            norm,
            norm,
            torch.empty((rows, g.rotary_dim), **bf16),
            torch.empty((rows, g.rotary_dim), **bf16),
            torch.empty((g.hidden, g.attn_out), **codes),
            torch.empty((rows, g.hidden), **bf16),
        )
        block = GatedAttentionBlockFwd(
            *samples,
            attention_block_geometry(self.model),
            num_sequences=sequences,
            max_seq_len=rows,
            token_capacity=rows,
            sample_k_cache=k_pool,
            sample_v_cache=v_pool,
            sample_block_table=blocks,
            **{**form, "quant": self._quant(scales)},  # the form the row names, and nothing else that fixes the block's kernels
        )
        block.check_support()
        block.compile()
        made = SimpleNamespace(
            block=block,
            rows=rows,
            workspace=torch.zeros(block.get_workspace_size(), dtype=torch.uint8, device=device),  # zeroed once, as the block's page asks
            starts=(torch.arange(sequences + 1, dtype=torch.int32) * tokens).to(device),  # where the rows of each sequence start: constant
            # at several sequences: the cos / sin rows and the slots of a call, sequence by sequence
            cos=None if sequences == 1 else torch.empty((rows, g.rotary_dim), **bf16),
            sin=None if sequences == 1 else torch.empty((rows, g.rotary_dim), **bf16),
            slots=None if sequences == 1 else torch.empty(rows, dtype=torch.int64, device=device),
            scales=None,  # of the layer whose scales the block holds
        )
        _BLOCKS[key] = made
        return made

    def _scratch(self, sequences: int, tokens: int):
        """``(declaration, operands of one call)`` on scratch tensors in the layout of the run's state: rows of zeros, a pool
        of zeros, the page table of ``state.PageTable`` and the slots of a chunk at position 0."""
        import torch

        from ..state import PageTable

        g, device = self.model.geometry, torch.device(self.options.get("device", "cuda"))
        pages, width = self._layout(sequences, tokens)
        rows, bf16 = sequences * tokens, dict(dtype=torch.bfloat16, device=device)
        pool = torch.zeros((sequences * pages, g.attn_kv_heads, self.cache_page, 2 * g.attn_head_dim), **bf16)
        k_pool, v_pool = pool[..., : g.attn_head_dim], pool[..., g.attn_head_dim :]
        column = torch.arange(width, dtype=torch.int32).clamp(max=pages - 1)
        blocks = (torch.arange(sequences, dtype=torch.int32)[:, None] * pages + column).contiguous().to(device)
        made = self._declared(device, sequences, tokens, k_pool, v_pool, blocks, (1.0, 1.0, 1.0, 1.0))
        codes = dict(dtype=torch.float8_e4m3fn, device=device)
        norm = torch.ones(g.attn_head_dim, **bf16)
        slots = (torch.arange(sequences, dtype=torch.int64)[:, None] * (pages * self.cache_page) + torch.arange(tokens, dtype=torch.int64)).reshape(-1)
        operands = (
            torch.zeros((rows, g.hidden), **codes),
            torch.zeros((2 * (g.attn_heads + g.attn_kv_heads) * g.attn_head_dim, g.hidden), **codes),
            norm,
            norm,
            torch.ones((rows, g.rotary_dim), **bf16),
            torch.zeros((rows, g.rotary_dim), **bf16),
            torch.zeros((g.hidden, g.attn_out), **codes),
            torch.empty((rows, g.hidden), **bf16),
            made.workspace,
        )
        tables = dict(
            seq_lens=made.starts,
            k_cache=k_pool,
            v_cache=v_pool,
            slot_mapping=slots.to(device),
            block_table=blocks,
            kv_lens=torch.full((sequences,), tokens, dtype=torch.int32, device=device),
        )
        return made, operands, tables

    def first_use(self, sequences: int, tokens: int) -> None:
        """While the run is planned, on a real CUDA device: declare the block for the run's shape on scratch operands in the
        layout of the run's state, and compile it.  The block gates the installed toolchain and the GPU there, so its
        decline comes before the load: a ``NotImplementedError`` (a SKIP, in the block's own words) where the
        installation does not meet a requirement this adapter can name (``_unmet``), a ``ValueError`` (an ERROR) for
        any other decline -- then the declaration is this adapter's."""
        import torch

        if not self.facts.total_bytes or "device" not in self.options:  # a plan on stated device facts builds nothing
            return
        if torch.device(self.options["device"]).type not in self.first_use_devices:
            return
        try:
            self._scratch(sequences, tokens)
        except NotImplementedError as error:
            if self._unmet():
                raise
            raise ValueError(self._declined(error, "its first use")) from None

    def compile(self, sequences: int, tokens: int) -> None:
        try:
            made, operands, tables = self._scratch(sequences, tokens)  # declared while the run was planned (``first_use``): found, not built
            if tokens > self._layout(sequences, tokens)[0] * self.cache_page:
                # a chunk longer than the pages a sequence of this session owns: the session refuses it past its capacity, so
                # no pass calls this declaration, and a launch of it would hand the block slots and lengths past its pool
                return
            made.block.execute(*operands, **tables)  # a launch of the compiled kernels at the run's shape, before the first pass
            made.scales = None
        except NotImplementedError as error:  # after the plan nothing skips: the sentence says whose the decline is
            raise RuntimeError(self._declined(error, "its first launch")) from error

    # ------------------------------------------------------------------ a call
    def _scales(self, q, in_proj, out_quant, out_proj) -> tuple:
        """The block's four per-tensor scales for a layer: what a code of the operand, of the in-projection and of the
        out-projection stands for, and the fp32 reciprocal of the out-projection's input scale -- formed on the host as
        the reference chain forms it, correctly rounded."""
        import torch

        reciprocal = torch.ones(1, dtype=torch.float32) / torch.tensor([float(out_quant.scale)], dtype=torch.float32)
        return float(q.scale), float(in_proj.scale), float(out_proj.scale), float(reciprocal)

    def _norm_weights(self, params) -> tuple:
        """``1 + w`` of a layer's two norm weights, formed in fp32 and rounded to bf16 once: the form the block multiplies
        by (its helper's rule for a weight stored as an offset).  Built once per layer."""
        import torch

        if self._norms is None:
            self._norms = {}
        held = self._norms.get(id(params))
        if held is None or held[0] is not params:
            held = self._norms[id(params)] = (params, *((1.0 + weight.float()).to(torch.bfloat16) for weight in (params.q_norm, params.k_norm)))
        return held[1:]

    def _rotary_rows(self, table) -> tuple:
        """The state's cos / sin table as the block reads it: ``(cos, sin)`` ``[positions, rotary width]`` bf16, each row its
        cosines (sines) twice, side by side -- the bytes of the state's table, which holds the cosines then the sines
        of a position once.  Built once per table."""
        import torch

        if self._rotary is None or self._rotary[0] is not table.cos_sin:
            half = table.cos_sin.shape[1] // 2
            cos, sin = table.cos_sin[:, :half], table.cos_sin[:, half:]
            self._rotary = (table.cos_sin, torch.cat([cos, cos], dim=1), torch.cat([sin, sin], dim=1))
        return self._rotary[1:]

    def __call__(self, q, in_proj, params, out_quant, out_proj, cache, position, tokens):
        import torch

        other = "the weights of this session were loaded for another plan (plan every session of a run before the first load: Session.plan_table)"
        if not isinstance(cache, PagedKvCache) or cache.page != self.cache_page or cache.table.blocks is None:
            has = (
                f"pages of {cache.page} positions" + ("" if cache.table.blocks is not None else " without a page table")
                if isinstance(cache, PagedKvCache)
                else type(cache).__name__
            )
            raise ValueError(
                f"{self.entry} writes and reads an attention cache that is a pool of pages of {self.cache_page} positions with its page table; this block "
                f"is handed {has}: the session's state was built for another plan"
            )
        banded, stored = getattr(in_proj, "stored", None), getattr(out_proj, "stored", None)
        if not isinstance(banded, BandOrderWeight):
            raise ValueError(f"{self.entry} multiplies on the stored in-projection in its band order, and the load kept none: {other}")
        if not isinstance(stored, ScaledTensor) or isinstance(stored, BandOrderWeight) or isinstance(stored.scale, torch.Tensor):
            raise ValueError(f"{self.entry} multiplies on the stored out-projection with its one scale, and the load kept none: {other}")
        if not isinstance(q, ScaledTensor) or isinstance(q.scale, torch.Tensor) or out_quant is None or out_quant.scale is None:
            raise ValueError(f"{self.entry} takes static 8-bit codes with one scale for its operand and for the out-projection's input")
        table = cache.table.first_token()
        rows, device = int(q.codes.shape[0]), q.codes.device
        sequences = rows // tokens
        if tokens < 2 or rows != sequences * tokens or (cache.first, cache.sequences) != (0, sequences) or sequences != table.sequences:
            raise ValueError(
                f"{self.entry} is handed {rows} rows for {tokens} tokens per sequence of a cache of {cache.sequences} sequences: a call is a chunk of every sequence"
            )
        if not 0 <= position <= int(table.slots.shape[0]) - tokens:
            raise IndexError(f"a chunk of {tokens} tokens at position {position} ends past the {int(table.slots.shape[0])} positions the state's tables hold")
        blocks, lengths = table.blocks[:sequences], table.lengths[position + tokens - 1, :sequences]
        scales = self._scales(q, banded, out_quant, stored)
        try:
            made = self._declared(device, sequences, tokens, cache.k_pool, cache.v_pool, blocks, scales)
        except NotImplementedError as error:
            raise RuntimeError(self._declined(error, "the declaration of this call")) from error
        if made.scales != scales:  # another layer's: three fills on the launch stream, in front of the block's kernels
            made.block.update_quant_scales(self._quant(scales))
            made.scales = scales
        cos, sin = self._rotary_rows(table)
        if sequences == 1:  # the rows of the tables as they are: views
            cos, sin, slots = cos[position : position + tokens], sin[position : position + tokens], table.slots[position : position + tokens, 0]
        else:  # sequence by sequence: one copy each, into the declaration's buffers
            made.cos.view(sequences, tokens, -1).copy_(cos[position : position + tokens])
            made.sin.view(sequences, tokens, -1).copy_(sin[position : position + tokens])
            made.slots.view(sequences, tokens).copy_(table.slots[position : position + tokens].t())
            cos, sin, slots = made.cos, made.sin, made.slots
        q_norm, k_norm = self._norm_weights(params)
        out = torch.empty((rows, self.model.geometry.hidden), dtype=torch.bfloat16, device=device)  # this call's own
        self._last = made
        try:
            made.block.execute(
                q.codes.view(torch.float8_e4m3fn),
                banded.codes.view(torch.float8_e4m3fn),
                q_norm,
                k_norm,
                cos,
                sin,
                stored.codes.view(torch.float8_e4m3fn),
                out,
                made.workspace,
                seq_lens=made.starts,
                k_cache=cache.k_pool,
                v_cache=cache.v_pool,
                slot_mapping=slots,
                block_table=blocks,
                kv_lens=lengths,
            )
        except NotImplementedError as error:
            raise RuntimeError(f"{self.entry} declined the operands of this pass: {error}") from error
        return out

    def compared(self, out):
        """What the tie-out holds of a call: the branch, and the stages the block left in its workspace -- the gated attention
        output, its 8-bit cast, and the key and value rows of the chunk as the attention read them (views; the tie-out
        copies them before the next call)."""
        import torch

        views = self._last.block.stage_views(self._last.workspace)
        return (out, views["gated"].flatten(1), views["gated_quantized"].view(torch.uint8).flatten(1), views["k"], views["v"])


class AttentionGateQuantDecodeBlock(EntryBlock):
    """``cudnn.AttentionGateQuantDecode``: ``code = e4m3(bf16(attn / (1 + exp(-gate))) * (1 / scale))`` per element of the
    attention output, one launch per attention layer and step."""

    name = "AttentionGateQuantDecode"
    what = "the attention gate + quantise decode step"
    kernels = (Kernel("gate_quant", "cuDNN FE", "exact", launches=1, shape="entry"),)  # one launch per attention layer and step
    per_row = (0, 1)
    _twin = None
    _scales = None  # scale value -> the one-element fp32 tensor the kernel reads: built once per value, never inside a later step

    def _width(self) -> int:
        g = self.model.geometry
        return g.attn_heads * g.attn_head_dim

    def _arguments(self) -> dict:
        """The constructor arguments the row's form stands for.  A field this adapter cannot pass is a wrong table."""
        unknown = [name for name, _ in self.row.form if name not in GATE_FORM_FIELDS]
        if unknown:
            raise ValueError(
                f"provider row {self.row.key}: its form names {', '.join(unknown)}; this adapter passes {', '.join(GATE_FORM_FIELDS)} "
                "to cudnn.AttentionGateQuantDecode"
            )
        form, arguments = dict(self.row.form), {}
        if "THREADS" in form:
            from cudnn.attention_gate.frost import Cfg

            arguments["cfg"] = Cfg(THREADS=form["THREADS"])
        if "PDL_RELEASE" in form:
            arguments["pdl_release"] = form["PDL_RELEASE"]
        return arguments

    def check_support(self, sequences: int, tokens: int) -> None:
        self._check_package()
        self._arguments()
        if self.facts.total_bytes and "device" in self.options:
            self._check_claim(self._build(self.options["device"]), sequences * tokens)  # the first use follows the memory sentence

    def _unmet(self) -> bool:
        """Beyond the part's target: on compute capability 10.7 the entry's page asks for the CUDA 13 flavour of the CuTe DSL
        (the CUDA 12 flavour lists the target and cannot assemble it)."""
        if super()._unmet():
            return True
        if tuple(self.facts.cc) != (10, 7):
            return False
        from cutlass.base_dsl.version_info import CUDA_VERSION  # the compiler the installed CuTe DSL bound; the entry has imported the DSL by now

        return int(CUDA_VERSION.major) < 13

    def _build(self, device):
        import torch

        device = torch.device(device)
        key = ("attention_gate_quant_decode", str(device), self._width(), tuple(self.row.form))
        if key not in _ENTRIES:
            try:
                _ENTRIES[key] = self._cudnn().AttentionGateQuantDecode(device, self._width(), **self._arguments())
            except NotImplementedError as error:  # the entry declines the width the family's table hands it
                raise ValueError(f"the provider table is wrong: {self.entry} declines the geometry of the row of {self.row.key}: {error}") from None
        return _ENTRIES[key]

    def _scale(self, value: float, device):
        import torch

        if self._scales is None:
            self._scales = {}
        key = (float(value), str(device))
        if key not in self._scales:
            self._scales[key] = torch.tensor([float(value)], dtype=torch.float32, device=device)
        return self._scales[key]

    def twin(self, reference):
        """The reference block this adapter is compared with: the gate at the kernel's rounding points (the gated value as a
        quotient, rounded once to bf16), not the reference chain's product of a rounded sigmoid."""
        from . import torch_ref

        if self._twin is None:
            self._twin = torch_ref.GateQuantizeQuotient(reference.row, self.model, self.facts, self.options)
        return self._twin

    def _scratch(self, sequences: int, tokens: int):
        import torch

        device = torch.device(self.options.get("device", "cuda"))
        rows, width = sequences * tokens, self._width()
        attn = torch.zeros((rows, width), dtype=torch.bfloat16, device=device)
        out = torch.empty((rows, width), dtype=torch.float8_e4m3fn, device=device)
        return self._build(device), (attn, torch.zeros_like(attn), self._scale(1.0, device), out)

    def compile(self, sequences: int, tokens: int) -> None:
        entry, operands = self._scratch(sequences, tokens)
        try:
            entry.compile(*operands)  # built while the run was planned (``first_use``): the entry finds its kernel
            entry(*operands)  # the first launch of the compiled kernel, before the first step
        except NotImplementedError as error:  # after the plan nothing skips: the sentence says whose the decline is
            raise RuntimeError(self._declined(error, "its first launch")) from error

    def __call__(self, o, gate, quant):
        import torch

        if quant.fmt != "fp8":
            raise ValueError(f"cudnn.AttentionGateQuantDecode writes static 8-bit codes; this block is asked for {quant.fmt!r}")
        entry, rows = self._build(o.device), int(o.shape[0])
        self._served = (entry, rows)  # what the call log of a traced step reads back (``serving``)
        out = torch.empty((rows, o.shape[1]), dtype=torch.float8_e4m3fn, device=o.device)  # this call's own: never the entry's one buffer
        try:
            entry(o, gate, self._scale(quant.scale, o.device), out)
        except NotImplementedError as error:
            raise RuntimeError(f"cudnn.AttentionGateQuantDecode declined the operands of this step: {error}") from error
        return ScaledTensor(out.view(torch.uint8), float(quant.scale))


class _RowScaledBlock(EntryBlock):
    """What the adapters of the two entries share that take bf16 rows and write, per row, 8-bit codes and the fp32 scale they
    formed from the row (``cudnn.NormPairQuantDecode``, ``cudnn.AttentionGateRowQuantDecode``): a form of the two launch
    knobs, one entry instance per device and width, one compiled kernel for every row count, output buffers of the call's
    own.  A subclass names the entry, its constructor's geometry (``_geometry``), the width of a row of codes
    (``_code_width``) and the scratch operands of a first launch (``_inputs``)."""

    first_version = "1.36.0"
    per_row = (0, 1)
    _twin = None

    def _geometry(self) -> tuple:
        raise NotImplementedError

    def _code_width(self) -> int:
        raise NotImplementedError

    def _inputs(self, rows: int, device) -> tuple:
        raise NotImplementedError

    def _arguments(self) -> dict:
        """The constructor arguments the row's form stands for.  A field this adapter cannot pass is a wrong table."""
        unknown = [name for name, _ in self.row.form if name not in FORM_ARGUMENTS]
        if unknown:
            raise ValueError(
                f"provider row {self.row.key}: its form names {', '.join(unknown)}; this adapter passes {', '.join(FORM_ARGUMENTS)} to {self.entry}"
            )
        return {FORM_ARGUMENTS[name]: value for name, value in self.row.form}

    def check_support(self, sequences: int, tokens: int) -> None:
        self._check_package()
        self._arguments()
        if self.facts.total_bytes and "device" in self.options:  # the first use follows the memory sentence
            self._check_claim(self._build(self.options["device"]), sequences * tokens)

    def _unmet(self) -> bool:
        """Beyond the part's target: what the entries' pages ask of the compiler on compute capability 10.7."""
        return super()._unmet() or self._unmet_compiler_on_cc107()

    def _build(self, device, site: str = ""):  # one form per row: the call site is not read
        import torch

        device = torch.device(device)
        key = (self.name, str(device), self._geometry(), tuple(self.row.form))
        if key not in _ENTRIES:
            try:
                _ENTRIES[key] = getattr(self._cudnn(), self.name)(device, *self._geometry(), **self._arguments())
            except (NotImplementedError, TypeError, ValueError) as error:  # the entry declines the width or the form the table hands it
                raise ValueError(f"the provider table is wrong: {self.entry} declines the geometry or the form of the row of {self.row.key}: {error}") from None
        return _ENTRIES[key]

    def _outputs(self, rows: int, device) -> dict:
        """This call's own buffers: the codes of its rows and one fp32 scale per row.  Never the entry's, which are one set
        per row count and are overwritten by its next call."""
        import torch

        return {
            "codes": torch.empty((rows, self._code_width()), dtype=torch.float8_e4m3fn, device=device),
            "scales": torch.empty((rows, 1), dtype=torch.float32, device=device),
        }

    def first_use(self, sequences: int, tokens: int) -> None:
        """While the run is planned, on a real CUDA device: build the entry's kernel (one for every row count; the build
        takes no operand).  Declines as ``EntryBlock.first_use``."""
        import torch

        if not self.facts.total_bytes or "device" not in self.options:  # a plan on stated device facts builds nothing
            return
        if torch.device(self.options["device"]).type not in self.first_use_devices:
            return
        try:
            self._build(self.options["device"]).compile()
        except NotImplementedError as error:
            if self._unmet():
                raise
            raise ValueError(self._declined(error, "its first use")) from None

    def compile(self, sequences: int, tokens: int) -> None:
        import torch

        device, rows = torch.device(self.options.get("device", "cuda")), sequences * tokens
        entry = self._build(device)
        try:
            entry.compile()  # built while the run was planned (``first_use``): the entry finds its kernel
            entry(*self._inputs(rows, device), **self._outputs(rows, device))  # the first launch, before the first step
        except NotImplementedError as error:  # after the plan nothing skips: the sentence says whose the decline is
            raise RuntimeError(self._declined(error, "its first launch")) from error

    def compared(self, out):
        """What a check compares of a call: the codes, and behind them the scales of their rows."""
        from . import torch_ref

        return torch_ref.with_row_scales(out)

    def _launch(self, quant, *operands):
        """One call: the entry's launch on ``operands`` (bf16 rows first) into buffers of the call's own -> the codes with the
        fp32 scale of each row.  A quantisation other than the per-row 8-bit one is not this entry's: a ``ValueError``."""
        import torch

        if quant is None or quant.fmt != "fp8_row":
            asked = "no quantised operand" if quant is None else f"{quant.fmt!r}"
            raise ValueError(f"{self.entry} writes 8-bit codes with one scale per row, formed from the row; this block is asked for {asked}")
        device, rows = operands[0].device, int(operands[0].shape[0])
        entry = self._build(device)
        self._served = (entry, rows)  # what the call log of a traced step reads back (``serving``)
        try:
            codes, scales = entry(*operands, **self._outputs(rows, device))
        except NotImplementedError as error:
            raise RuntimeError(f"{self.entry} declined the operands of this step: {error}") from error
        return ScaledTensor(codes.view(torch.uint8), scales.view(-1))


class NormPairQuantDecodeBlock(_RowScaledBlock):
    """``cudnn.NormPairQuantDecode``: per row the RMSNorm of the embedding half and of the hidden half, each with its own
    weight and rounded once to bf16, side by side -- the embedding half first -- and the 8-bit codes of the pair under ONE
    scale formed from the row; one launch per call."""

    name = "NormPairQuantDecode"
    what = "the norm pair + quantise decode step"
    kernels = (Kernel("norm_pair_quant", "cuDNN FE", "exact", launches=1, shape="entry"),)  # one launch per call of the block

    def _geometry(self) -> tuple:
        return (self.model.geometry.hidden, self.model.norm_eps)

    def _code_width(self) -> int:
        return 2 * self.model.geometry.hidden

    def _inputs(self, rows: int, device) -> tuple:
        import torch

        hidden = self.model.geometry.hidden
        half, weight = torch.zeros((rows, hidden), dtype=torch.bfloat16, device=device), torch.zeros(hidden, dtype=torch.bfloat16, device=device)
        return half, torch.zeros_like(half), weight, torch.zeros_like(weight)

    def twin(self, reference):
        """The reference block this adapter is compared with: the two norms at the kernel's rounding points."""
        from . import torch_ref

        if self._twin is None:
            self._twin = torch_ref.PreFcNormQuantizeBracket(reference.row, self.model, self.facts, self.options)
        return self._twin

    def __call__(self, embedding, hidden, weight_embedding, weight_hidden, quant):
        return self._launch(quant, embedding, hidden, weight_embedding, weight_hidden)


class AttentionGateRowQuantDecodeBlock(_RowScaledBlock):
    """``cudnn.AttentionGateRowQuantDecode``: per element ``bf16(attn * sigmoid(gate))``, then per row the 8-bit codes under a
    scale formed from the row; one launch per call.  Not ``cudnn.AttentionGateQuantDecode`` (a quotient, a static scale)."""

    name = "AttentionGateRowQuantDecode"
    what = "the attention gate + row quantise decode step"
    kernels = (Kernel("gate_row_quant", "cuDNN FE", "exact", launches=1, shape="entry"),)  # one launch per call of the block

    def _geometry(self) -> tuple:
        g = self.model.geometry
        return (g.attn_heads * g.attn_head_dim,)

    def _code_width(self) -> int:
        return self._geometry()[0]

    def _inputs(self, rows: int, device) -> tuple:
        import torch

        attn = torch.zeros((rows, self._code_width()), dtype=torch.bfloat16, device=device)
        return attn, torch.zeros_like(attn)

    def twin(self, reference):
        """The reference block this adapter is compared with: the product in fp64 with the margin of the entry's contract."""
        from . import torch_ref

        if self._twin is None:
            self._twin = torch_ref.GateRowQuantizeBracket(reference.row, self.model, self.facts, self.options)
        return self._twin

    def __call__(self, o, gate, quant):
        return self._launch(quant, o, gate)


class AddNormQuantDecodeBlock(EntryBlock):
    """``cudnn.AddNormQuantDecode``: per row ``y = bf16(v * rsqrt(mean(v^2) + eps) * (1 + weight))`` with ``v = branch +
    residual`` (the residual updated in place) or ``v = branch`` (the residual stream started from it), and the codes of
    quantising ``y``; one launch per call, in the form the row names for the call's site."""

    name = "AddNormQuantDecode"
    what = "the add + RMSNorm + quantise decode step"
    kernels = (Kernel("add_norm_quant", "cuDNN FE", "exact", launches=1, shape="entry"),)  # one launch per call of the block
    per_row = (0, 1)
    state_args = (1,)  # the residual stream: updated in place where the form adds to it
    _twin = None
    _scales = None  # (value, reciprocal, device) -> the one-element fp32 tensor the kernel reads: built once, never inside a later step
    _site = ""  # of the last call

    def _arguments(self, site: str) -> dict:
        """The constructor arguments the form of ``site`` stands for.  A field this adapter cannot pass, or a form without
        one the entry has no default for, is a wrong table."""
        form = self.row.site_form(site)
        unknown = [name for name, _ in form if name not in NORM_FORM_ARGUMENTS]
        missing = [name for name in NORM_FORM_REQUIRED if name not in dict(form)]
        if unknown or missing:
            what = f"names {', '.join(unknown)}" if unknown else f"does not name {', '.join(missing)}"
            raise ValueError(
                f"provider row {self.row.key}: its form at {site or 'its one call site'} {what}; this adapter passes "
                f"{', '.join(NORM_FORM_ARGUMENTS)} to cudnn.AddNormQuantDecode, which has no default for {', '.join(NORM_FORM_REQUIRED)}"
            )
        return {NORM_FORM_ARGUMENTS[name]: value for name, value in form}

    def check_support(self, sequences: int, tokens: int) -> None:
        self._check_package()
        for site in self._named():
            self._arguments(site)
        if self.facts.total_bytes and "device" in self.options:
            for site in self._sites():  # the first use, where the entry gates the toolchain, follows the memory sentence
                self._check_claim(self._build(self.options["device"], site), sequences * tokens)

    def _unmet(self) -> bool:
        """Beyond the part's target: what the entry's page asks of the compiler on compute capability 10.7."""
        return super()._unmet() or self._unmet_compiler_on_cc107()

    def _build(self, device, site: str = ""):
        import torch

        device = torch.device(device)
        hidden, eps = self.model.geometry.hidden, self.model.norm_eps
        key = ("add_norm_quant_decode", str(device), hidden, eps, tuple(self.row.site_form(site)))
        if key not in _ENTRIES:
            arguments = self._arguments(site)
            try:
                _ENTRIES[key] = self._cudnn().AddNormQuantDecode(device, hidden, eps, **arguments)
            except (NotImplementedError, TypeError, ValueError) as error:  # the entry declines the width or the form the table hands it
                where = f" at {site}" if site else ""
                raise ValueError(
                    f"the provider table is wrong: {self.entry} declines the geometry or the form of the row of {self.row.key}{where}: {error}"
                ) from None
        return _ENTRIES[key]

    def _scale(self, value: float, device, reciprocal: bool = False):
        """The one-element fp32 tensor the kernel reads its scale from: ``value``, or -- for 4-bit codes, whose kernel takes
        the global scale a consumer divides by -- its fp32 reciprocal, correctly rounded.  Formed on the host."""
        import torch

        if self._scales is None:
            self._scales = {}
        key = (float(value), reciprocal, str(device))
        if key not in self._scales:
            scale = torch.tensor([float(value)], dtype=torch.float32)
            self._scales[key] = (torch.ones(1, dtype=torch.float32) / scale if reciprocal else scale).to(device)
        return self._scales[key]

    def _outputs(self, form: dict, rows: int, device) -> dict:
        """This call's own buffers for what the form writes: never the entry's, which are one set per row count and are
        overwritten by its next call.  The block scales of 4-bit codes take whole tiles of 128 rows; the kernel writes
        the bytes of the live rows, and nothing else of that buffer is read."""
        import torch

        from ..weights import BLOCK, TILE_ROWS

        hidden, outputs = self.model.geometry.hidden, {}
        if form.get("BF16_OUT"):
            outputs["out"] = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)
        if form.get("QUANT") == "e4m3_static":
            outputs["codes"] = torch.empty((rows, hidden), dtype=torch.float8_e4m3fn, device=device)
        elif form.get("QUANT") == "nvfp4":
            outputs["codes"] = torch.empty((rows, hidden // 2), dtype=torch.uint8, device=device)
            outputs["scales"] = torch.empty((-(-rows // TILE_ROWS) * TILE_ROWS, hidden // BLOCK), dtype=torch.float8_e4m3fn, device=device)
        elif form.get("QUANT") == "e4m3_row":  # the codes of every row and the fp32 scale the kernel forms from it
            outputs["codes"] = torch.empty((rows, hidden), dtype=torch.float8_e4m3fn, device=device)
            outputs["scales"] = torch.empty((rows, 1), dtype=torch.float32, device=device)
        return outputs

    def compared(self, out):
        """What a check compares of a call: its result, with the scales of a row-scaled operand behind its codes."""
        from . import torch_ref

        return torch_ref.with_row_scales(out)

    def twin(self, reference):
        """The reference block this adapter is compared with: the norm at the kernel's rounding points, writing what the
        form of each call site writes."""
        from . import torch_ref

        if self._twin is None:
            self._twin = torch_ref.AddNormQuantizeBracket(reference.row, self.model, self.facts, self.options)
            self._twin.forms = {site: dict(self.row.site_form(site)) for site in self._named()}
        return self._twin

    def first_use(self, sequences: int, tokens: int) -> None:
        """While the run is planned, on a real CUDA device: build the kernel of every form the run calls (the entry's build
        takes no operand).  Declines as ``EntryBlock.first_use``."""
        import torch

        if not self.facts.total_bytes or "device" not in self.options:  # a plan on stated device facts builds nothing
            return
        if torch.device(self.options["device"]).type not in self.first_use_devices:
            return
        for site in self._sites():
            try:
                self._build(self.options["device"], site).compile()
            except NotImplementedError as error:
                if self._unmet():
                    raise
                raise ValueError(self._declined(error, "its first use")) from None

    def compile(self, sequences: int, tokens: int) -> None:
        import torch

        device, rows, hidden = torch.device(self.options.get("device", "cuda")), sequences * tokens, self.model.geometry.hidden
        for site in self._sites():
            entry, form = self._build(device, site), dict(self.row.site_form(site))
            x = torch.zeros((rows, hidden), dtype=torch.bfloat16, device=device)
            residual = torch.zeros_like(x) if form.get("ADD") or form.get("STORE_RESIDUAL") else None
            scale = self._scale(1.0, device) if form.get("QUANT") in NORM_STATIC else None
            try:
                entry.compile()  # built while the run was planned (``first_use``): the entry finds its kernel
                entry(x, residual, torch.zeros(hidden, dtype=torch.bfloat16, device=device), scale, **self._outputs(form, rows, device))
            except NotImplementedError as error:  # after the plan nothing skips: the sentence says whose the decline is
                raise RuntimeError(self._declined(error, "its first launch")) from error

    def launch_facts(self, rows: int, site: str = "") -> Facts:
        """The answers of the entry instance of ``site`` for ``rows``: the symbol of the kernel of that form (one per form,
        whatever the row count), the form and the launch shape."""
        entry = self._build(self.options.get("device", "cuda"), site)
        return Facts(tuple(entry.kernel_symbols_for(rows)), entry.form_for(rows), tuple(entry.launch_shape_for(rows)))

    def _served_form(self) -> tuple:
        return tuple(self.row.site_form(self._site))

    def __call__(self, branch, residual, weight, quant, site=""):
        import torch

        from ..weights import TiledBlockScaledTensor

        entry, form = self._build(branch.device, site), dict(self.row.site_form(site))
        rows, device, where = int(branch.shape[0]), branch.device, f" at {site}" if site else ""
        self._served, self._site = (entry, rows), site  # what the call log of a traced step reads back (``serving``)
        if quant is not None and quant.fmt not in NORM_QUANT:
            raise ValueError(
                f"cudnn.AddNormQuantDecode writes 8-bit codes (a static scale, or one per row) or 4-bit codes; this block is asked for {quant.fmt!r}"
            )
        if (form["QUANT"] is None) != (quant is None) or (quant is not None and NORM_QUANT[quant.fmt] != form["QUANT"]):
            asked = "no quantised operand" if quant is None else f"a {quant.fmt} operand"
            writes = f"{form['QUANT']} codes" if form["QUANT"] is not None else "no codes"
            raise ValueError(f"provider row {self.row.key}: its form{where} writes {writes}; the step asks for {asked} there")
        starts = residual is None
        if bool(form["ADD"]) == starts or (starts and not form.get("STORE_RESIDUAL")):
            has = "no residual stream yet" if starts else "a residual stream"
            raise ValueError(
                f"provider row {self.row.key}: its form{where} is ADD {form['ADD']}, STORE_RESIDUAL {form.get('STORE_RESIDUAL', False)}; the step has {has} there"
            )
        if starts:
            residual = torch.empty_like(branch)  # the stream starts here: the kernel writes the branch into it
        scale = None
        if form["QUANT"] in NORM_STATIC:  # a row-scaled form is handed none: the kernel forms each row's scale from the row
            scale = self._scale(quant.scale, device, reciprocal=form["QUANT"] == "nvfp4")
        try:
            out, codes, scales = entry(branch, residual, weight, scale, **self._outputs(form, rows, device))
        except NotImplementedError as error:
            raise RuntimeError(f"cudnn.AddNormQuantDecode declined the operands of this step: {error}") from error
        if form["QUANT"] == "e4m3_static":
            q = ScaledTensor(codes.view(torch.uint8), float(quant.scale))
        elif form["QUANT"] == "e4m3_row":
            q = ScaledTensor(codes.view(torch.uint8), scales.view(-1))  # one fp32 scale per row, as the kernel wrote them
        elif form["QUANT"] == "nvfp4":
            q = TiledBlockScaledTensor(codes, scales.view(torch.uint8), float(quant.scale))
        else:  # the form ends at the bf16 rows: no quantised operand
            q = None
        return q, out, residual


class RowQuantizeFp4DecodeBlock(EntryBlock):
    """``cudnn.RowQuantizeFp4Decode``: per block of sixteen elements of a bf16 row the E4M3 block scale ``e4m3(global * (max |x|
    * fp32(1 / 6)))`` and the E2M1 codes of its elements under that scale, ``global`` the fp32 reciprocal of the consumer's
    static scale; one launch per call, in the form the row names."""

    name = "RowQuantizeFp4Decode"
    what = "the 4-bit row quantise decode step"
    first_version = "1.34.0"
    kernels = (Kernel("row_quantize_fp4", "cuDNN FE", "exact", launches=1, shape="entry"),)  # one launch per call of the block
    _twin = None
    _scales = None  # (value, device) -> the one-element fp32 tensor the kernel reads: built once per value, never inside a later step

    def _arguments(self) -> dict:
        """The constructor arguments the row's form stands for.  A field this adapter cannot pass, a form that leaves one of
        the three to the entry, or a row width that is not the model's hidden width is a wrong table."""
        form = dict(self.row.form)
        unknown = [name for name in form if name not in ROW_QUANTIZE_ARGUMENTS]
        missing = [name for name in ROW_QUANTIZE_ARGUMENTS if name not in form]
        if unknown or missing:
            what = f"names {', '.join(unknown)}" if unknown else f"does not name {', '.join(missing)}"
            raise ValueError(
                f"provider row {self.row.key}: its form {what}; this adapter passes {', '.join(ROW_QUANTIZE_ARGUMENTS)} to cudnn.RowQuantizeFp4Decode, "
                "and never leaves one of them to the entry's own default"
            )
        hidden = self.model.geometry.hidden
        if form["WIDTH"] != hidden:
            raise ValueError(
                f"provider row {self.row.key}: its form names WIDTH {form['WIDTH']}; the rows this block quantises have the model's hidden width, {hidden}"
            )
        return {ROW_QUANTIZE_ARGUMENTS[name]: value for name, value in form.items()}

    def check_support(self, sequences: int, tokens: int) -> None:
        self._check_package()
        self._arguments()
        if self.facts.total_bytes and "device" in self.options:
            self._check_claim(self._build(self.options["device"]), sequences * tokens)  # the first use follows the memory sentence

    def _unmet(self) -> bool:
        """Beyond the part's target: what the entry's page asks of the compiler on compute capability 10.7."""
        return super()._unmet() or self._unmet_compiler_on_cc107()

    def _build(self, device, site: str = ""):  # one form per row: the call site is not read
        import torch

        device = torch.device(device)
        key = ("row_quantize_fp4_decode", str(device), tuple(self.row.form))
        if key not in _ENTRIES:
            arguments = self._arguments()
            try:
                _ENTRIES[key] = self._cudnn().RowQuantizeFp4Decode(device, arguments.pop("width"), **arguments)
            except (NotImplementedError, TypeError, ValueError) as error:  # the entry declines the width or the form the table hands it
                raise ValueError(f"the provider table is wrong: {self.entry} declines the width or the form of the row of {self.row.key}: {error}") from None
        return _ENTRIES[key]

    def _scale(self, value: float, device):
        """The one-element fp32 tensor the kernel reads its global scale from: the fp32 reciprocal of the consumer's static
        scale ``value``, correctly rounded.  Formed on the host, once per value and device: a constant no launch writes."""
        import torch

        if self._scales is None:
            self._scales = {}
        key = (float(value), str(device))
        if key not in self._scales:
            self._scales[key] = (torch.ones(1, dtype=torch.float32) / torch.tensor([float(value)], dtype=torch.float32)).to(device)
        return self._scales[key]

    def _outputs(self, rows: int, device) -> tuple:
        """This call's own buffers for the packed codes and the block scales: never the entry's pair, which is one per row
        count and is overwritten by its next call.  The block scales take whole bands of 128 rows; the kernel writes the
        bytes of the live rows, and nothing else of that buffer is read."""
        import torch

        hidden = self.model.geometry.hidden
        codes = torch.empty((rows, hidden // 2), dtype=torch.uint8, device=device)
        scales = torch.empty((-(-rows // TILE_ROWS) * TILE_ROWS, hidden // BLOCK), dtype=torch.float8_e4m3fn, device=device)
        return codes, scales

    def twin(self, reference):
        """The reference block this adapter is compared with: the quantisation at the kernel's rounding points."""
        from . import torch_ref

        if self._twin is None:
            self._twin = torch_ref.QuantizeBracket(reference.row, self.model, self.facts, self.options)
        return self._twin

    def first_use(self, sequences: int, tokens: int) -> None:
        """While the run is planned, on a real CUDA device: build the entry's kernel (the build takes no operand).  Declines
        as ``EntryBlock.first_use``."""
        import torch

        if not self.facts.total_bytes or "device" not in self.options:  # a plan on stated device facts builds nothing
            return
        if torch.device(self.options["device"]).type not in self.first_use_devices:
            return
        try:
            self._build(self.options["device"]).compile()
        except NotImplementedError as error:
            if self._unmet():
                raise
            raise ValueError(self._declined(error, "its first use")) from None

    def compile(self, sequences: int, tokens: int) -> None:
        import torch

        device, rows = torch.device(self.options.get("device", "cuda")), sequences * tokens
        entry = self._build(device)
        x = torch.zeros((rows, self.model.geometry.hidden), dtype=torch.bfloat16, device=device)
        try:
            entry.compile()  # built while the run was planned (``first_use``): the entry finds its kernel
            entry(x, self._scale(1.0, device), *self._outputs(rows, device))  # a launch at the run's row count, before the first step
        except NotImplementedError as error:  # after the plan nothing skips: the sentence says whose the decline is
            raise RuntimeError(self._declined(error, "its first launch")) from error

    def __call__(self, rows, quant):
        import torch

        if quant is None or quant.fmt != "nvfp4":
            asked = "no quantised operand" if quant is None else f"{quant.fmt!r}"
            raise ValueError(f"cudnn.RowQuantizeFp4Decode writes 4-bit codes under a static global scale; this block is asked for {asked}")
        entry, count = self._build(rows.device), int(rows.shape[0])
        self._served = (entry, count)  # what the call log of a traced step reads back (``serving``)
        codes, scales = self._outputs(count, rows.device)
        try:
            entry(rows, self._scale(quant.scale, rows.device), codes, scales)
        except NotImplementedError as error:
            raise RuntimeError(f"cudnn.RowQuantizeFp4Decode declined the operands of this step: {error}") from error
        return TiledBlockScaledTensor(codes, scales.view(torch.uint8), float(quant.scale))  # what the entry wrote, in its layout


class RowQuantizeFp8DecodeBlock(EntryBlock):
    """``cudnn.RowQuantizeFp8Decode``: per bf16 row the fp32 scale ``max(max |x| / 448, 1 / (448 * 512))`` and the E4M3 codes
    of its elements times the fp32 reciprocal of that scale; one launch per call, in the form the row names.  The three
    fp32 operations are those of ``weights.quantize_fp8_per_row``: the codes and the scales are that function's bytes."""

    name = "RowQuantizeFp8Decode"
    what = "the per-row 8-bit row quantise decode step"
    first_version = "1.34.0"
    kernels = (Kernel("row_quantize_fp8", "cuDNN FE", "exact", launches=1, shape="entry"),)  # one launch per call of the block
    _twin = None

    def _width(self) -> int:
        """The width of the rows this block quantises: the one field of the model's geometry its row names (``widths``).  The
        entry serves three widths and a block is handed rows of one: a row that names none, or several, is a wrong table."""
        if len(self.row.widths) != 1:
            raise ValueError(
                f"provider row {self.row.key}: it names {len(self.row.widths)} widths of the model's geometry; this adapter quantises rows of one "
                "width and reads which from the row"
            )
        return int(getattr(self.model.geometry, self.row.widths[0][0]))

    def _arguments(self) -> dict:
        """The constructor arguments the row's form stands for.  A field this adapter cannot pass, a form that leaves one of
        the three to the entry, or a form width that is not the width of the rows of this block is a wrong table."""
        form = dict(self.row.form)
        unknown = [name for name in form if name not in ROW_QUANTIZE_ARGUMENTS]
        missing = [name for name in ROW_QUANTIZE_ARGUMENTS if name not in form]
        if unknown or missing:
            what = f"names {', '.join(unknown)}" if unknown else f"does not name {', '.join(missing)}"
            raise ValueError(
                f"provider row {self.row.key}: its form {what}; this adapter passes {', '.join(ROW_QUANTIZE_ARGUMENTS)} to cudnn.RowQuantizeFp8Decode, "
                "and never leaves one of them to the entry's own default"
            )
        width = self._width()
        if form["WIDTH"] != width:
            raise ValueError(
                f"provider row {self.row.key}: its form names WIDTH {form['WIDTH']}; the rows this block quantises have the width "
                f"{self.row.widths[0][0]} of the model, {width}"
            )
        return {ROW_QUANTIZE_ARGUMENTS[name]: value for name, value in form.items()}

    def check_support(self, sequences: int, tokens: int) -> None:
        self._check_package()
        self._arguments()
        if self.facts.total_bytes and "device" in self.options:
            self._check_claim(self._build(self.options["device"]), sequences * tokens)  # the first use follows the memory sentence

    def _unmet(self) -> bool:
        """Beyond the part's target: what the entry's page asks of the compiler on compute capability 10.7."""
        return super()._unmet() or self._unmet_compiler_on_cc107()

    def _build(self, device, site: str = ""):  # one form per row: the call site is not read
        import torch

        device = torch.device(device)
        key = ("row_quantize_fp8_decode", str(device), tuple(self.row.form))
        if key not in _ENTRIES:
            arguments = self._arguments()
            try:
                _ENTRIES[key] = self._cudnn().RowQuantizeFp8Decode(device, arguments.pop("width"), **arguments)
            except (NotImplementedError, TypeError, ValueError) as error:  # the entry declines the width or the form the table hands it
                raise ValueError(f"the provider table is wrong: {self.entry} declines the width or the form of the row of {self.row.key}: {error}") from None
        return _ENTRIES[key]

    def _outputs(self, rows: int, device) -> tuple:
        """This call's own buffers for the codes and the scales: never the entry's pair, which is one per row count and is
        overwritten by its next call.  Neither is initialised: the kernel writes every byte of both."""
        import torch

        codes = torch.empty((rows, self._width()), dtype=torch.float8_e4m3fn, device=device)
        scales = torch.empty((rows, 1), dtype=torch.float32, device=device)
        return codes, scales

    def twin(self, reference):
        """The reference block this adapter is compared with: the reference chain's own quantisation, which hands the
        comparison the scales beside the codes."""
        from . import torch_ref

        if self._twin is None:
            self._twin = torch_ref.QuantizePerRow(reference.row, self.model, self.facts, self.options)
        return self._twin

    def compared(self, out):
        """The codes and the scale of every row: the consumer reads ``code * scale``, so both are held to the reference."""
        return out.codes, out.scale

    def first_use(self, sequences: int, tokens: int) -> None:
        """While the run is planned, on a real CUDA device: build the entry's kernel (the build takes no operand).  Declines
        as ``EntryBlock.first_use``."""
        import torch

        if not self.facts.total_bytes or "device" not in self.options:  # a plan on stated device facts builds nothing
            return
        if torch.device(self.options["device"]).type not in self.first_use_devices:
            return
        try:
            self._build(self.options["device"]).compile()
        except NotImplementedError as error:
            if self._unmet():
                raise
            raise ValueError(self._declined(error, "its first use")) from None

    def compile(self, sequences: int, tokens: int) -> None:
        import torch

        device, rows = torch.device(self.options.get("device", "cuda")), sequences * tokens
        entry = self._build(device)
        x = torch.zeros((rows, self._width()), dtype=torch.bfloat16, device=device)
        try:
            entry.compile()  # built while the run was planned (``first_use``): the entry finds its kernel
            entry(x, *self._outputs(rows, device))  # a launch at the run's row count, before the first step
        except NotImplementedError as error:  # after the plan nothing skips: the sentence says whose the decline is
            raise RuntimeError(self._declined(error, "its first launch")) from error

    def __call__(self, rows, quant):
        import torch

        if quant is None or quant.fmt != FP8_ROW:
            asked = "no quantised operand" if quant is None else f"{quant.fmt!r}"
            raise ValueError(f"cudnn.RowQuantizeFp8Decode writes 8-bit codes under a scale formed from each row; this block is asked for {asked}")
        entry, count = self._build(rows.device), int(rows.shape[0])
        self._served = (entry, count)  # what the call log of a traced step reads back (``serving``)
        codes, scales = self._outputs(count, rows.device)
        try:
            entry(rows, codes, scales)
        except NotImplementedError as error:
            raise RuntimeError(f"cudnn.RowQuantizeFp8Decode declined the operands of this step: {error}") from error
        return ScaledTensor(codes.view(torch.uint8), scales.view(count))  # what the entry wrote: the codes as bytes, one scale per row


class RowArgmaxDecodeBlock(EntryBlock):
    """``cudnn.RowArgmaxDecode``: per bf16 row of logits the lowest column of its largest value, and the id the table it is
    handed holds for that column; one launch per call, an ordinary one (the entry has no launch knob).  Compares and bit
    copies alone, so on every row without a NaN the result is that of ``torch_ref.listed_argmax``, byte for byte."""

    name = "RowArgmaxDecode"
    what = "the row argmax decode step"
    first_version = "1.34.0"
    kernels = (Kernel("row_argmax", "cuDNN FE", "exact", launches=1, shape="entry"),)  # one launch per call of the block

    def _width(self) -> int:
        """The width of the rows this block reduces: the one width of the model its row names (``widths``) -- the ids a
        drafter's head is cut to.  A row that names none, or several, is a wrong table."""
        from ..blocks import width_of

        if len(self.row.widths) != 1:
            raise ValueError(
                f"provider row {self.row.key}: it names {len(self.row.widths)} widths of the model; this adapter reduces rows of one width and "
                "reads which from the row"
            )
        width = width_of(self.model, self.row.widths[0][0])
        if width is None:
            raise ValueError(f"provider row {self.row.key}: it names the width {self.row.widths[0][0]}, which the model of this plan does not have")
        return int(width)

    def _arguments(self) -> dict:
        """The constructor arguments the row's form stands for.  A field this adapter cannot pass, a form that leaves the
        width to the entry, or a form width that is not the width of the rows of this block is a wrong table."""
        form = dict(self.row.form)
        unknown = [name for name in form if name not in ROW_ARGMAX_ARGUMENTS]
        missing = [name for name in ROW_ARGMAX_ARGUMENTS if name not in form]
        if unknown or missing:
            what = f"names {', '.join(unknown)}" if unknown else f"does not name {', '.join(missing)}"
            raise ValueError(
                f"provider row {self.row.key}: its form {what}; this adapter passes {', '.join(ROW_ARGMAX_ARGUMENTS)} to cudnn.RowArgmaxDecode "
                "and nothing else"
            )
        width = self._width()
        if form["WIDTH"] != width:
            raise ValueError(
                f"provider row {self.row.key}: its form names WIDTH {form['WIDTH']}; the rows this block reduces have the width "
                f"{self.row.widths[0][0]} of the model, {width}"
            )
        return {ROW_ARGMAX_ARGUMENTS[name]: value for name, value in form.items()}

    def check_support(self, sequences: int, tokens: int) -> None:
        self._check_package()
        self._arguments()
        if self.facts.total_bytes and "device" in self.options:
            self._check_claim(self._build(self.options["device"]), sequences * tokens)  # the first use follows the memory sentence

    def _unmet(self) -> bool:
        """Beyond the part's target: what the entry's page asks of the compiler on compute capability 10.7."""
        return super()._unmet() or self._unmet_compiler_on_cc107()

    def _build(self, device, site: str = ""):  # one form per row: the call site is not read
        import torch

        device = torch.device(device)
        key = ("row_argmax_decode", str(device), tuple(self.row.form))
        if key not in _ENTRIES:
            arguments = self._arguments()
            try:
                _ENTRIES[key] = self._cudnn().RowArgmaxDecode(device, arguments.pop("width"))
            except (NotImplementedError, TypeError, ValueError) as error:  # the entry declines the width the table hands it
                raise ValueError(f"the provider table is wrong: {self.entry} declines the width of the row of {self.row.key}: {error}") from None
        return _ENTRIES[key]

    def first_use(self, sequences: int, tokens: int) -> None:
        """While the run is planned, on a real CUDA device: build the entry's kernels (the build takes no operand; it builds
        one per kind of id table, so that no call of a step builds whatever table it is handed).  Declines as
        ``EntryBlock.first_use``."""
        import torch

        if not self.facts.total_bytes or "device" not in self.options:  # a plan on stated device facts builds nothing
            return
        if torch.device(self.options["device"]).type not in self.first_use_devices:
            return
        try:
            self._build(self.options["device"]).compile()
        except NotImplementedError as error:
            if self._unmet():
                raise
            raise ValueError(self._declined(error, "its first use")) from None

    def compile(self, sequences: int, tokens: int) -> None:
        import torch

        device, rows = torch.device(self.options.get("device", "cuda")), sequences * tokens
        entry, width = self._build(device), self._width()
        x = torch.zeros((rows, width), dtype=torch.bfloat16, device=device)
        ids = torch.zeros((width,), dtype=torch.int32, device=device)
        try:
            entry.compile()  # built while the run was planned (``first_use``): the entry finds its kernels
            entry(x, ids, torch.empty((rows,), dtype=torch.int32, device=device))  # a launch at the run's row count, before the first step
        except NotImplementedError as error:  # after the plan nothing skips: the sentence says whose the decline is
            raise RuntimeError(self._declined(error, "its first launch")) from error

    def __call__(self, logits, ids):
        import torch

        entry, count = self._build(logits.device), int(logits.shape[0])
        self._served = (entry, count)  # what the call log of a traced step reads back (``serving``)
        # this call's own vector, in the table's dtype: never the entry's, which is one per row count and is overwritten by
        # its next call.  Not initialised: the kernel writes every element
        out = torch.empty((count,), dtype=ids.dtype, device=logits.device)
        try:
            entry(logits, ids, out)
        except NotImplementedError as error:
            raise RuntimeError(f"cudnn.RowArgmaxDecode declined the operands of this step: {error}") from error
        return out


class Fp8ProjectionDecodeBlock(EntryBlock):
    """``cudnn.Fp8ProjectionDecode``: ``out[t, n] = bf16(scale * sum_k activation[t, k] * weight[n, k])`` on the 8-bit codes
    of both operands, fp32 accumulation in a fixed order; one launch per call, from the entry instance of the call's site
    (one per weight shape), in the form the row names.  An output column is the product with one weight row, wherever that
    row stands: the block multiplies on the codes in the row order the load kept, and rows written on a provider's band
    order carry it to their reader (``weights.BandOrderRows``)."""

    name = "Fp8ProjectionDecode"
    what = "the FP8 projection decode step at these weight shapes"
    kernels = (Kernel("fp8_projection", "cuDNN FE", "exact", launches=1, shape="entry"),)  # one launch per call of the block
    stored_weights = True  # the weight is multiplied on its stored 8-bit codes: the loader keeps them for this block
    any_row_order = True  # ... in the row order the load kept them: nothing of the kernel names a weight row
    _scales = None  # (activation scale, weight scale, device) -> the one-element fp32 tensor the kernel reads: built once per pair
    _site = ""  # of the last call

    def _per_row(self) -> bool:
        """Whether the row names the entry's scale form of one scale per weight row and one per row of the step."""
        return dict(self.row.form).get("SCALE_FORM") == PER_CHANNEL_ROW

    def _arguments(self, site: str) -> dict:
        """The constructor arguments the form of ``site`` stands for.  A field this adapter cannot pass, or a form that
        leaves the split, the weight tile, the ring depth or the weight's shape to the entry, is a wrong table."""
        form = self.row.site_form(site)
        known = (*PROJECTION_ARGUMENTS, *PROJECTION_FORM_FIELDS, *PROJECTION_GEOMETRY)
        unknown = [name for name, _ in form if name not in known]
        missing = [name for name in PROJECTION_REQUIRED if name not in dict(form)]
        if unknown or missing:
            what = f"names {', '.join(unknown)}" if unknown else f"does not name {', '.join(missing)}"
            raise ValueError(
                f"provider row {self.row.key}: its form at {site or 'its one call site'} {what}; this adapter passes {', '.join(known)} to "
                f"cudnn.Fp8ProjectionDecode, and never leaves {', '.join(PROJECTION_REQUIRED)} to the entry's own pick"
            )
        from cudnn.gemm import ProjectionForm, ProjectionGeometry

        fields = dict(form)
        arguments = {PROJECTION_ARGUMENTS[name]: value for name, value in form if name in PROJECTION_ARGUMENTS}
        arguments["geometry"] = ProjectionGeometry(*(fields[name] for name in PROJECTION_GEOMETRY))
        arguments["form"] = ProjectionForm(**{name: fields[name] for name in PROJECTION_FORM_FIELDS if name in fields})
        return arguments

    def check_support(self, sequences: int, tokens: int) -> None:
        self._check_package()
        for site in self._named():
            self._arguments(site)
        rule = self.options.get("merge_rule", "largest_scale")
        # the entry reads ONE scale element per call: a weight merged with a scale per row is not its operand.  Which weights
        # a merge rule gives one scale per row is the family's to say, per call site (``scale_per_row``): a weight that is
        # one stored tensor has one scale under every rule.  A family that does not say is asked for the default rule
        per_row = getattr(self.model, "scale_per_row", None)
        # ... and a row of the per-channel-row form reads the scale of every weight row: no merge rule is asked of it
        if not self._per_row() and rule != "largest_scale" and (not callable(per_row) or any(per_row(site, rule) for site in self._named())):
            raise NotImplementedError(
                f"cudnn.Fp8ProjectionDecode takes one scale per weight; the merge rule {rule!r} keeps one per weight row: load with the merge "
                f'rule "largest_scale", or select another declared row of the block with --provider'
            )
        if self.facts.total_bytes and "device" in self.options:
            for site in self._sites():  # the first use, where the entry gates the toolchain, follows the memory sentence
                self._check_claim(self._build(self.options["device"], site), sequences * tokens)

    def _unmet(self) -> bool:
        """Beyond the part's target: the entry's page asks for a CuTe DSL that has the layer its kernel is written on and,
        on compute capability 10.7, one whose compiler is CUDA 13.4 or later.  A CuTe DSL that does not say which compiler
        it bound is not unmet by that: the entry declines nothing on a value it could not read, and neither does this."""
        if super()._unmet():
            return True
        import importlib.util

        try:
            if importlib.util.find_spec("cutlass.cute.experimental") is None:
                return True
        except (ImportError, ValueError):
            return True
        try:
            return self._unmet_compiler_on_cc107()
        except Exception:  # noqa: BLE001 -- whatever keeps the value from being read: no statement about the compiler
            return False

    def _build(self, device, site: str = ""):
        import torch

        device = torch.device(device)
        key = ("fp8_projection_decode", str(device), tuple(self.row.site_form(site)))
        if key not in _ENTRIES:
            arguments = self._arguments(site)
            try:
                _ENTRIES[key] = self._cudnn().Fp8ProjectionDecode(device, **arguments)
            except (NotImplementedError, TypeError, ValueError) as error:  # the entry declines the shape, the split or the form the table hands it
                where = f" at {site}" if site else ""
                raise ValueError(
                    f"the provider table is wrong: {self.entry} declines the weight shape or the form of the row of {self.row.key}{where}: {error}"
                ) from None
        return _ENTRIES[key]

    def _stated(self, entry, rows: int) -> dict:
        """The entry's form for ``rows`` with the two fields of its geometry beside the others: a row names the weight's
        shape per call site (``OUT_FEATURES``, ``IN_FEATURES``), and the entry states them one level down (``GEOM``)."""
        form = entry.form_for(rows)
        return {**form, **form.get("GEOM", {})}

    def _served_form(self) -> tuple:
        return tuple(self.row.site_form(self._site))

    def launch_facts(self, rows: int, site: str = "") -> Facts:
        """The answers of the entry instance of ``site`` for ``rows``: the symbol of the kernel it compiled for that row
        count, its form and its launch shape (one thread block per weight tile: the grid follows the weight's shape)."""
        entry = self._build(self.options.get("device", "cuda"), site)
        return Facts(tuple(entry.kernel_symbols_for(rows)), self._stated(entry, rows), tuple(entry.launch_shape_for(rows)))

    def _scale(self, activation: float, weight: float, device):
        """The one fp32 element the kernel reads its scale from: the fp32 product of the activation's static scale and the
        weight's scale, formed on the host once per pair of values and never inside a later step."""
        import torch

        if self._scales is None:
            self._scales = {}
        key = (float(activation), float(weight), str(device))
        if key not in self._scales:
            product = torch.tensor([float(activation)], dtype=torch.float32) * torch.tensor([float(weight)], dtype=torch.float32)
            self._scales[key] = product.to(device)
        return self._scales[key]

    def first_use(self, sequences: int, tokens: int) -> None:
        """While the run is planned, on a real CUDA device: build the kernel of the run's row count at every weight shape
        the run calls (the entry's build takes no operand).  Declines as ``EntryBlock.first_use``."""
        import torch

        if not self.facts.total_bytes or "device" not in self.options:  # a plan on stated device facts builds nothing
            return
        if torch.device(self.options["device"]).type not in self.first_use_devices:
            return
        for site in self._sites():
            try:
                self._build(self.options["device"], site).compile(sequences * tokens)
            except NotImplementedError as error:
                if self._unmet():
                    raise
                raise ValueError(self._declined(error, "its first use")) from None

    def compile(self, sequences: int, tokens: int) -> None:
        import torch

        device, rows = torch.device(self.options.get("device", "cuda")), sequences * tokens
        for site in self._sites():
            entry, fields = self._build(device, site), dict(self.row.site_form(site))
            n, k = (fields[name] for name in PROJECTION_GEOMETRY)
            weight = torch.zeros((n, k), dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)
            activation = torch.zeros((rows, k), dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)
            out = torch.empty((rows, n), dtype=torch.bfloat16, device=device)
            scale = self._scale(1.0, 1.0, device)
            if self._per_row():  # one scale per weight row, one per row of the step
                scale = (torch.ones(n, dtype=torch.float32, device=device), torch.ones(rows, dtype=torch.float32, device=device))
            try:
                entry.compile(rows)  # built while the run was planned (``first_use``): the entry finds its kernel
                entry(weight, activation, scale, out)  # the first launch of the compiled kernel, before the first step
            except NotImplementedError as error:  # after the plan nothing skips: the sentence says whose the decline is
                raise RuntimeError(self._declined(error, "its first launch")) from error

    def _row_scales(self, qx, stored) -> tuple:
        """The two scale vectors of a call in the per-channel-row form, as the device holds them: the weight's fp32 scale per
        row (the loader's) and the operand's per row of the step (the block in front formed them).  A weight or an operand
        with ONE scale is the other form's: a ``ValueError`` that names which."""
        import torch

        weight_rows = isinstance(stored, ScaledTensor) and isinstance(stored.scale, torch.Tensor)
        operand_rows = isinstance(qx, ScaledTensor) and isinstance(qx.scale, torch.Tensor)
        if not weight_rows or not operand_rows:
            which = "weight" if not weight_rows else "operand"
            raise ValueError(
                f"provider row {self.row.key}: its form is SCALE_FORM {PER_CHANNEL_ROW!r}, one scale per weight row and one per row of the step; "
                f"the {which} of this call has no scale per row"
            )
        return stored.scale, qx.scale

    def __call__(self, qx, weight, site=""):
        import torch

        stored = getattr(weight, "stored", None)
        if self._per_row():
            scale = self._row_scales(qx, stored)
        elif not isinstance(stored, ScaledTensor) or isinstance(stored.scale, torch.Tensor):
            has = "one scale per weight row" if isinstance(stored, ScaledTensor) else "no stored 8-bit codes"
            raise ValueError(
                f"cudnn.Fp8ProjectionDecode multiplies on the stored 8-bit weight with its one scale; the weight of this call has {has}: "
                "the weights of this session were loaded for another plan (plan every session of a run before the first load: Session.plan_table)"
            )
        elif not isinstance(qx, ScaledTensor) or isinstance(qx.scale, torch.Tensor):
            has = "one scale per row" if isinstance(qx, ScaledTensor) else type(qx).__name__
            raise ValueError(f"cudnn.Fp8ProjectionDecode multiplies static 8-bit codes; this block is handed {has}")
        device, rows = qx.codes.device, int(qx.codes.shape[0])
        entry = self._build(device, site)
        self._served, self._site = (entry, rows), site  # what the call log of a traced step reads back (``serving``)
        out = torch.empty((rows, stored.codes.shape[0]), dtype=torch.bfloat16, device=device)  # this call's own
        if not self._per_row():
            scale = self._scale(qx.scale, stored.scale, device)
        try:
            entry(stored.codes.view(torch.float8_e4m3fn), qx.codes.view(torch.float8_e4m3fn), scale, out)
        except NotImplementedError as error:
            raise RuntimeError(f"cudnn.Fp8ProjectionDecode declined the operands of this step: {error}") from error
        return stored.written(out) if isinstance(stored, BandOrderWeight) else out  # the rows say whose order their columns stand in

    def compared(self, out):
        """The rows with their columns in the checkpoint's order -- the order of the reference's rows, a multiply over the
        bf16 copy: the rows themselves, unless they were written on codes in a provider's band order."""
        return out.row_major() if isinstance(out, BandOrderRows) else out


_FP32 = struct.Struct("<f")


def _fp32(value: float) -> float:
    """``value`` rounded once to fp32 (to nearest, ties to even), as the Python number that fp32 value is: no tensor."""
    return _FP32.unpack(_FP32.pack(value))[0]


class SwigluFp4DecodeBlock(EntryBlock):
    """``cudnn.SwigluFp4Decode``: ``gate`` and ``up`` = ``bf16(alpha * sum_k activation[t, k] * weight[row, k])`` on the packed
    4-bit codes of both operands, ``v = bf16(silu(gate) * up)``, and per block of 16 channels the block scale and the
    4-bit codes of ``v``; one launch per call, in the form the row names, on the weight in the kernel's own layout."""

    name = "SwigluFp4Decode"
    what = "the fused 4-bit gate / up decode step"
    kernels = (Kernel("swiglu_fp4", "cuDNN FE", "exact", launches=1, shape="entry"),)  # one launch per call of the block
    stored_weights = True  # the weight is multiplied on its stored 4-bit codes: the loader keeps them for this block, in ``stored_layout``
    # the operand is the quantised row of the norm in front of the MLP: from that block's kernel in the layout (the decode
    # step's pair: one launch), from its reference chain row by row -- a prompt pass today -- and then ``_operand`` brings
    # the block scales into the layout by launches of PyTorch's, which the census of such a plan names (``kernels_in``)
    operand_block = "add_norm_quantize"
    layout_kernels = (Kernel("pytorch", "PyTorch"),)
    scale_elements = True  # the two scalars of a call are fp32 elements formed from its static scales: made before the first call, never in one
    _twin = None

    def _geometry(self):
        from cudnn.gemm import SwigluGeometry

        return SwigluGeometry(self.model.geometry.hidden, self.model.geometry.mlp)

    def _arguments(self) -> dict:
        """The constructor arguments the row's form stands for: the config as a whole and the launch knob.  A field this
        adapter cannot pass, or a form that leaves one of them to the entry's default, is a wrong table."""
        form = dict(self.row.form)
        unknown = [name for name in form if name not in SWIGLU_REQUIRED]
        missing = [name for name in SWIGLU_REQUIRED if name not in form]
        if unknown or missing:
            what = f"names {', '.join(unknown)}" if unknown else f"does not name {', '.join(missing)}"
            raise ValueError(
                f"provider row {self.row.key}: its form {what}; this adapter passes {', '.join(SWIGLU_REQUIRED)} to cudnn.SwigluFp4Decode, "
                "and never leaves one of them to the entry's own default"
            )
        from cudnn.gemm.frost.swiglu_decode import Cfg

        cfg = Cfg(GEOM=self._geometry(), **{name: form[name] for name in SWIGLU_CONFIG_FIELDS})
        return {"cfg": cfg, **{SWIGLU_ARGUMENTS[name]: form[name] for name in SWIGLU_ARGUMENTS}}

    def check_support(self, sequences: int, tokens: int) -> None:
        self._check_package()
        self._arguments()
        if self.facts.total_bytes and "device" in self.options:
            self._check_claim(self._build(self.options["device"]), sequences * tokens)  # the first use follows the memory sentence

    def _unmet(self) -> bool:
        """Beyond the part's target: the entry's page asks for a CuTe DSL whose compiler is CUDA 13.4 or later, on every
        class it serves (its bytes were qualified with that compiler).  A CuTe DSL that does not say which compiler it
        bound is not unmet by that: the entry declines nothing on a value it could not read, and neither does this."""
        if super()._unmet():
            return True
        try:
            from cutlass.base_dsl.version_info import CUDA_VERSION  # the compiler the installed CuTe DSL bound; the entry has imported the DSL by now

            compiler = (int(CUDA_VERSION.major), int(CUDA_VERSION.minor))
        except Exception:  # noqa: BLE001 -- whatever keeps the value from being read: no statement about the compiler
            return False
        return compiler < (13, 4)

    def _build(self, device):
        import torch

        device = torch.device(device)
        g = self.model.geometry
        key = ("swiglu_fp4_decode", str(device), g.hidden, g.mlp, tuple(self.row.form))
        if key not in _ENTRIES:
            arguments = self._arguments()
            try:
                _ENTRIES[key] = self._cudnn().SwigluFp4Decode(device, self._geometry(), **arguments)
            except (NotImplementedError, TypeError, ValueError) as error:  # the entry declines the widths or the form the table hands it
                raise ValueError(f"the provider table is wrong: {self.entry} declines the geometry or the form of the row of {self.row.key}: {error}") from None
        return _ENTRIES[key]

    def stored_layout(self, merged):
        """The merged gate / up weight (every gate row, then every up row; block scales row by row) in the layout the
        kernel multiplies on, built once per weight at load by the entry's own helper: the rows in tiles of 64 gate + 64 up
        channels, the block scales of those rows in the 128 x 4 layout.  A permutation of bytes: nothing is requantised.
        The loader keeps what this returns as the stored form of the weight, and nothing else of it."""
        from cudnn.gemm.frost.swiglu_decode import interleave_gate_up

        if not isinstance(merged, BlockScaledTensor):
            raise ValueError(f"cudnn.SwigluFp4Decode multiplies on a merged 4-bit gate / up weight; the loader handed its layout {type(merged).__name__}")
        try:
            codes, scales = interleave_gate_up(merged.codes, tile_scales(merged.block_scales))
        except (TypeError, ValueError) as error:  # a weight whose shape the kernel's layout cannot hold
            raise ValueError(f"the provider table is wrong: {self.entry} cannot lay out the weight of the row of {self.row.key}: {error}") from None
        return InterleavedBlockScaledTensor(codes, scales.view(merged.block_scales.shape), float(merged.scale))

    def twin(self, reference):
        """The reference block this adapter is compared with: the block's reference pair evaluated in fp64 with the error
        bound of the entry's contract, not the pair's own bf16 product."""
        from . import torch_ref

        if self._twin is None:
            self._twin = torch_ref.GateUpFp4Bound(reference.row, self.model, self.facts, self.options)
        return self._twin

    @staticmethod
    def _alpha(operand: float, weight: float) -> float:
        """The value the kernel reads as ``alpha`` for an operand and a weight of these static scales: their fp32 product,
        as a Python number.  Both scales are rounded to fp32; the fp64 product of two fp32 values is exact, so its one
        rounding to fp32 is the fp32 multiplication's."""
        return _fp32(_fp32(operand) * _fp32(weight))

    @staticmethod
    def _global_scale(written: float) -> float:
        """The value the kernel reads as the global scale of 4-bit codes whose consumer reads ``code * block scale *
        written``: the fp32 reciprocal of that static scale, correctly rounded, as a Python number.  The fp64 quotient of
        1 by the fp32 value, rounded to fp32, is the fp32 quotient."""
        return _fp32(1.0 / _fp32(written))

    def make_scale_elements(self, block: str, calls) -> None:
        """Before the first call: the two elements the kernel reads in every call of ``calls`` -- per call ``(the scale of
        the 4-bit operand, the scale of the weight, the scale of the codes the call writes)``, as the family states them
        for this block (``static_scales``).  The elements are not the scales themselves: ``alpha`` is the fp32 product of
        the first two and the global scale the fp32 reciprocal of the third, each formed on the host in fp32 -- one
        rounding, the kernel's operand bit for bit -- and kept under that value (``weights.ScaleElements``).  A call
        forms the same two values from the scales of its operands, with no tensor, and looks their elements up."""
        values = [value for operand, weight, written in calls for value in (self._alpha(operand, weight), self._global_scale(written))]
        super().make_scale_elements(block, [values])

    def _outputs(self, rows: int, device):
        """This call's own buffers: the packed codes of the rows, and whole bands and tiles of the 128 x 4 layout for their
        block scales (the kernel writes the bytes of the live rows; nothing else of that buffer is read)."""
        import torch

        width = self.model.geometry.mlp
        out = torch.empty((rows, width // 2), dtype=torch.uint8, device=device)
        scales = torch.empty((-(-rows // TILE_ROWS) * TILE_ROWS, -(-(width // BLOCK) // TILE_COLUMNS) * TILE_COLUMNS), dtype=torch.uint8, device=device)
        return out, scales

    def first_use(self, sequences: int, tokens: int) -> None:
        """While the run is planned, on a real CUDA device: build the kernel of the run's row count.  The entry's build is
        handed that row count and nothing else, and the row count is held in front of it (``_check_claim``: an entry that
        states no launch for it is a wrong table).  Nothing of this adapter's is then left for the build to decline, so
        every typed decline of it is the entry's answer about the installation -- its compiler, the part's target, the
        names the kernel is written on -- and passes through as it is: a ``NotImplementedError``, the SKIP in the entry's
        own words.  (``EntryBlock.first_use`` turns a decline no requirement explains into an ERROR about the operands
        the adapter built; this adapter builds none here, and one of this entry's requirements has no public probe.)"""
        import torch

        if not self.facts.total_bytes or "device" not in self.options:  # a plan on stated device facts builds nothing
            return
        if torch.device(self.options["device"]).type not in self.first_use_devices:
            return
        entry, rows = self._build(self.options["device"]), sequences * tokens
        self._check_claim(entry, rows)
        entry.compile(rows)

    def compile(self, sequences: int, tokens: int) -> None:
        import torch

        device, rows, g = torch.device(self.options.get("device", "cuda")), sequences * tokens, self.model.geometry
        entry = self._build(device)
        weight = torch.zeros((2 * g.mlp, g.hidden // 2), dtype=torch.uint8, device=device)
        weight_scale = torch.zeros((2 * g.mlp, g.hidden // BLOCK), dtype=torch.uint8, device=device)
        activation = torch.zeros((rows, g.hidden // 2), dtype=torch.uint8, device=device)
        activation_scale = torch.zeros((-(-rows // TILE_ROWS) * TILE_ROWS, g.hidden // BLOCK), dtype=torch.uint8, device=device)
        one = torch.ones(1, dtype=torch.float32, device=device)  # of this launch alone: no element of a call's scales
        try:
            entry.compile(rows)  # built while the run was planned (``first_use``): the entry finds its kernel
            entry(weight, weight_scale, activation, activation_scale, one, one, *self._outputs(rows, device))  # the first launch, before the first step
        except NotImplementedError as error:  # after the plan nothing skips: the sentence says whose the decline is
            raise RuntimeError(self._declined(error, "its first launch")) from error

    @staticmethod
    def _operand(qx):
        """The 4-bit operand as the kernel reads it: ``(packed codes, block scales in the 128 x 4 layout)``.  From a kernel
        on the stored formats it comes that way and is handed over as it is.  From a block that is not a kernel -- a
        reference chain, or one row of a batch in a check -- the block scales come row by row, and this block brings
        them into the layout when it reads them: its own launch, never the producer's."""
        if isinstance(qx, TiledBlockScaledTensor):
            return qx.codes, qx.tiled_scales
        if isinstance(qx, BlockScaledTensor):
            return qx.codes, tile_scales(qx.block_scales)
        raise ValueError(f"cudnn.SwigluFp4Decode multiplies packed 4-bit codes with their block scales; this block is handed {type(qx).__name__}")

    def __call__(self, qx, weight, quant):
        stored = getattr(weight, "stored", None)
        if not isinstance(stored, InterleavedBlockScaledTensor):
            has = "it in the checkpoint's row order" if isinstance(stored, BlockScaledTensor) else "no stored 4-bit codes"
            raise ValueError(
                f"cudnn.SwigluFp4Decode multiplies on the stored 4-bit gate / up weight in its own row order; the weight of this call has {has}: "
                "the weights of this session were loaded for another plan (plan every session of a run before the first load: Session.plan_table)"
            )
        if quant is None or quant.fmt != "nvfp4":
            asked = "no quantised operand" if quant is None else repr(quant.fmt)
            raise ValueError(f"cudnn.SwigluFp4Decode writes 4-bit codes with their block scales; this block is asked for {asked}")
        codes, scales = self._operand(qx)
        device, rows = codes.device, int(codes.shape[0])
        entry = self._build(device)
        # the two elements were made before the call, from the scales the family states for it: a call makes none.  One that is
        # missing is an error of the hand-over: the lookup names the value, this the scales of the call the value is formed from
        product, reciprocal = self._alpha(qx.scale, stored.scale), self._global_scale(quant.scale)
        try:
            alpha, scale = self.scale_element(product, device), self.scale_element(reciprocal, device)
        except ValueError as error:
            raise ValueError(
                f"{error}. The values of this call: alpha = fp32({qx.scale!r} x {stored.scale!r}) = {product!r}, the operand's scale times the "
                f"weight's; the global scale = fp32(1 / {quant.scale!r}) = {reciprocal!r}, of the codes it writes"
            ) from None
        self._served = (entry, rows)  # what the call log of a traced step reads back (``serving``)
        out, out_scales = self._outputs(rows, device)
        try:
            entry(stored.codes, stored.tiled_scales, codes, scales, alpha, scale, out, out_scales)
        except NotImplementedError as error:
            raise RuntimeError(f"cudnn.SwigluFp4Decode declined the operands of this step: {error}") from error
        return TiledBlockScaledTensor(out, out_scales, float(quant.scale))
