# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The provider table and the regime table of the dense Qwen family, as data.

For every block the rows are ordered; the first row whose GPU classes, sequence range, tokens-per-sequence range and stack
contain the run serves the block.  A row whose entry serves some layer widths only names them (``widths``): a model of the
family with another width is not that row's, and the next row is asked.  The whole table is printed before every run.  A row with a ``fallback`` reason is a
reference chain or a multiply over a dequantised copy; ``band`` is the tie-out band of the row against the reference block
(``model_samples.tie_out.BANDS``) and is never widened in place.  ``form`` is what the row's adapter passes to its entry: fields
of the entry's own form, which the kernel check compares with the entry's answer.  A row whose entry a step calls in several
forms names them by call site (``sites``; the call sites of this family's wiring: ``QwenDense.sites``).  A row may serve
some call sites of its block only: it names every other site without fields, and the calls there are served by the next
row of the stack that serves the run -- the plan then prints the block once per call site.  A stack adds its rows here;
it removes none.

The stacks:

* ``fe-cublas`` -- the reference path: the fused linear-attention step on its entry's own pick, every multiply on cuBLAS over
  a bf16 copy, the rest in PyTorch;
* ``native`` -- every block on a kernel that works on the stored formats: an entry of cuDNN Frontend, or a call of a
  library (``LIBRARY_ROWS``: FlashInfer's multiplies on the stored weights and its attention over the paged attention
  cache).  A block no kernel serves for the run stays on its fallback row.  On the classes of the library's rows the
  stack needs the library's package and, for the attention, its kernel-binary package;
* ``fe-entries`` -- every cuDNN Frontend row of ``native``, with every block a library serves there on its fallback row:
  no package beyond cuDNN Frontend and PyTorch, so the rows of the entries stay verified wherever the area's GPU test
  runs;
* ``reference`` -- every block in plain PyTorch.

A plan is resolved for a number of tokens per sequence.  One is the decode step.  More is the verify step of speculative
decoding (``Session(tokens=T)``): the linear-attention block is then the fused verify entry's row of that count, and every
other block is the row its own ranges give at ``sequences x T`` rows -- a row that does not hold the count falls to the
next one, as at any other row count.  One block has rows for such a step alone: the out-projection, whose
linear-attention call is the FP8 projection entry's in a verify step, in a split that follows the rows of the step
(``VERIFY_OUT_ROWS``).

``readme_table()`` renders the tables of the decode step as the family README shows them; a host test keeps the two in
agreement.  The table of a prompt pass is rendered with the pass model's own count of the tokens a block is called with
(``tokens_of``), so that it shows the rows a plan of that pass selects.

The checkpoint's drafter has a table of its own, ``DRAFTER_PROVIDERS``: the blocks of its draft pass, each with a last
row that serves every stack at any row count.  The blocks whose table entry has two rows have a kernel in front of that
row.  On the two checked stacks an entry of the package -- on compute capability 10.x the attention preparation
(``cudnn.AttentionPrepareDecode``, in the form of the model's row), the activation quantise
(``cudnn.RowQuantizeFp8Decode``), the final norm (``cudnn.AddNormQuantDecode``, in the form of the model's final norm),
the head's quantise (``cudnn.RowQuantizeFp4Decode``) and the token choice over a list of 65,536 ids
(``cudnn.RowArgmaxDecode``); on the classes of ``DRAFT_ROW_SCALED_CLASSES`` also the entries that take or
form one scale per row: the norm pair (``cudnn.NormPairQuantDecode``), the five multiplies (``cudnn.Fp8ProjectionDecode``),
the two norm + quantise calls (``cudnn.AddNormQuantDecode``) and the gate (``cudnn.AttentionGateRowQuantDecode``).  On
``native`` a library call as well, each in the form of the model's row: the attention core (the paged decode attention,
on the drafter's own pool of pages) and the head (the 4-bit multiply, on the listed head rows).  Three blocks are
PyTorch's own launches in every stack and no reference chain -- the embedding lookup, SiLU x up, and the token choice
over a list of any other size: launches on the device with nothing formed on the host, which a recorded step can hold.
Every other block is its reference chain.  A pass calls its multiply at five sites and its norm + quantise at two
(``DRAFT_PROJECTION_SITES``, ``DRAFT_NORM_SITES``: the names ``QwenDenseDrafter.sites()`` hands
the blocks); a kernel row names the form of its entry at each of them (``DRAFT_PROJECTION_FORMS``,
``DRAFT_NORM_FORMS``), and a reference chain names none, because it is called in none.

A prompt pass has a table of its own as well, ``PROMPT_PROVIDERS``: one row per block of the pass (``wiring.prompt_pass``),
in every stack.  A pass feeds a chunk of a prompt, ``C`` tokens per sequence at once, at up to ``PASS_ROWS`` rows; its
row-wise blocks are the step's blocks at those rows, a linear-attention layer is one block for its ``C`` steps and an
attention layer one block from its 8-bit operand to its branch.  Every block of it has a reference chain in every
stack, and the table says so on that row; the decode steps behind a pass run on the rows of ``PROVIDERS``.  Five blocks
have rows above their chain, on the GPU classes of ``PASS_KERNEL_CLASSES``.  A linear-attention layer over a whole pass has three.  On the first, the default of a pass where the
row serves, which is compute capability 10.0 alone (``fe.gated_delta_net+fe.causal_conv1d+fe.gated_norm_quant_prefill+fe.batch_invariant_matmul_bf16``), the conv, the
recurrence and the gated norm + quantise are one call each of their own entries of cuDNN Frontend -- the recurrence is
the public gated delta-rule operation in its default form -- and the beta / alpha projection is one call of a bf16
multiply this sample builds with the public graph API under the numerical note ``BATCH_INVARIANT``: its values are
held to the chain's calls token by token in the band of that multiply in a checked pass, and the recurrence reads the
conv's rows where they stand.  On the second
(``fe.gated_delta_net+fe.causal_conv1d+fe.gated_norm_quant_prefill+torch_ref.gdn_gates``), which serves where the first
does not, the three entries are called alike and the beta / alpha projection stays the chain's function: one call for
the rows of the pass, held byte for byte to the chain's calls token by token
in a checked pass.  On the third (``fe.gated_delta_net+torch_ref.gdn_chains``) the recurrence alone is that call of
the operation, between the chain's own conv, beta / alpha projection and gated norm: it serves where the rows above do
not, and by an override of the block.  An override of the block (``linear_attention.prompt=torch_ref.gdn_prompt``)
puts the pass back on the chain.  The two projections of a
linear-attention layer have two rows each above their chain, one row count of a pass on exactly one of them.  At few rows
the decode step's own row at the rows of a pass (``_step_rows``): the in-projection on ``cudnn.Fp8ProjectionDecode``
(``fe.fp8_projection_decode``, 2 to 32 rows), the out-projection on the library's 8-bit multiply
(``flashinfer.bmm_fp8``, stack ``native``, 2 rows to the row in front of the graph's first).  Above them a graph this
sample builds with the public graph API under the numerical note ``BATCH_INVARIANT``
(``fe.batch_invariant_matmul_fp8``, ``_graph_row``), to ``PASS_ROWS`` rows: from ``GRAPH_IN_FIRST`` rows for the
in-projection and from ``GRAPH_OUT_FIRST`` rows for the out-projection, where the graph was timed against what
served the row count before it.  The graph reads one scale per operand: its rows name the call site whose weight
they multiply on (``one_scale``), and under a merge rule that keeps one scale per weight row the chain behind them
serves.
The residual add + RMSNorm +
quantise is the decode step's kernel row at the rows of a pass (``_step_rows``): ``cudnn.AddNormQuantDecode``, one
launch per call in the form of the call's site, at 2 to ``PASS_ROWS`` rows.
The attention layer runs on
``cudnn.GatedAttentionBlockFwd`` at the model's widths (``_block_row``: the classes of ``PASS_KERNEL_CLASSES``, the
stacks ``native`` and ``fe-entries``, one sequence and four); an override of the block
(``attention.prompt=torch_ref.attention_prompt``) puts the layer back on its chain.  Four more blocks have the decode
step's own kernel rows above their chains on the same classes (``_step_rows``): the gate / up entry at 2 to 64
rows of a pass and the head's quantise entry for one sequence (``native``, ``fe-entries``), and the library's 4-bit
multiply for the down projection at every row count of a pass and for the head (``native``).  The head of a pass runs
on the last row of every sequence: a plan of a pass resolves its blocks at one row per sequence
(``model.PromptPass.tokens_of``).  Above 64 rows the gate / up of a pass has an INTERIM row, ``GATE_UP_INTERIM_ROW``:
the same entry in one launch, 65 to ``PASS_ROWS`` rows, in place of the chain -- the decode step's kernel over a grid
of its token tiles, which a kernel written for the rows of a pass replaces by a change of that one row.

The drafter's call behind a prompt pass has a table of its own too, ``DRAFT_WRITE_PROVIDERS``: one row per block of the
call (``wiring.draft_write``: the calls of a draft pass up to its cache write), in every stack, at up to
``DRAFT_WRITE_ROWS`` rows -- the rows of the largest pass but the last.  Every block of it is its reference chain and
the table says so on that row; the lookup is PyTorch's own launch, as in every table, and names no fallback.  The rows
of ``DRAFTER_PROVIDERS`` serve a pass of the drafter at the row counts of a step and say nothing of this call, which
runs at the rows of a part of a prompt.
"""

from __future__ import annotations

from dataclasses import replace

from ..blocks import GIB, ProviderRow, Regime
from ..census import form_text

ANY = (("any",), (1, None), (1, None))
BOTH = ("fe-cublas", "reference")
#: the stacks whose rows are kernels on the stored formats; a run of one always checks its kernels
CHECKED_STACKS = ("native", "fe-entries")
#: every stack with provider rows (all but the reference), and every stack
PROVIDER_STACKS = ("fe-cublas", *CHECKED_STACKS)
#: the positions of one page of the paged attention cache that the attention core of ``native`` reads.  Where the
#: attention preparation runs on its entry (``PREPARE_FORM``: ``native`` and ``fe-entries`` on compute capability 10.x)
#: the state's attention cache is that pool of pages; everywhere else the attention blocks read one
#: contiguous cache.  The performance mode of a sample judges the two positions on either side of the first page boundary
#: inside its timed steps on every stack, so that its judged positions are the same whichever cache a stack has
ATTENTION_PAGE = 64
EVERY = (*BOTH, *CHECKED_STACKS)

#: the forms the add + RMSNorm + quantise kernel is called in, by call site of the wiring: the residual mode (the first
#: call of a step starts the residual stream from its operand, every other call adds to it in place) and the outputs the
#: next block reads.  A layer's input norm writes the 8-bit operand of the in-projection, and the normed bf16 rows too where
#: the mixer reads them (the linear-attention step does, the attention layer does not); the norm in front of an MLP writes
#: 4-bit codes alone; the final norm writes bf16 rows alone, and the output head's 4-bit operand is quantised from them by a
#: launch of its own (the block ``output_head.quantize``).  Six forms; a model of 48 + 16 layers calls five of them,
#: 1 / 47 / 16 / 64 / 1 times a step
NORM_FORMS = (
    ("linear_attention.first", (("ADD", False), ("STORE_RESIDUAL", True), ("BF16_OUT", True), ("QUANT", "e4m3_static"))),
    ("full_attention.first", (("ADD", False), ("STORE_RESIDUAL", True), ("BF16_OUT", False), ("QUANT", "e4m3_static"))),
    ("linear_attention", (("ADD", True), ("STORE_RESIDUAL", False), ("BF16_OUT", True), ("QUANT", "e4m3_static"))),
    ("full_attention", (("ADD", True), ("STORE_RESIDUAL", False), ("BF16_OUT", False), ("QUANT", "e4m3_static"))),
    ("mlp", (("ADD", True), ("STORE_RESIDUAL", False), ("BF16_OUT", False), ("QUANT", "nvfp4"))),
    ("output_head", (("ADD", True), ("STORE_RESIDUAL", False), ("BF16_OUT", True), ("QUANT", None))),
)

#: the in-projection of a layer, by call site of the wiring: the shape of its merged weight (out features x in features) --
#: ``qkv`` and ``z`` of a linear-attention layer; the query with its gate half, the key and the value projection of an
#: attention layer.  The FP8 projection entry is one weight shape per instance, so a row of it names both; the form of
#: the kernel is the row's and the same at both sites.  A model of 48 + 16 layers calls them 48 and 16 times a step
PROJECTION_SITES = (
    ("linear_attention.qkvz", (("OUT_FEATURES", 16384), ("IN_FEATURES", 5120))),
    ("full_attention.qkv", (("OUT_FEATURES", 14336), ("IN_FEATURES", 5120))),
)

#: the rows of the FP8 projection entry at the in-projection, by row count: (first row count, last row count, tokens per
#: sequence, the GPU classes of the row, those of them on which a sequence alone against the sequence among the others is
#: a gate, the call sites whose merged weight the row names under ``one_scale``).  A row names a class once its form
#: has run there at both weight shapes: the first row at every row count,
#: each a kernel of its own; the second in its one rendering, which is the kernel of all its row counts.  The entry's
#: own cells run that rendering at 33 and 64 rows, and in the row's form at 33, on each class the second row names; this
#: sample ran it at 33, 48 and 64 sequences on compute capability 10.0 and 10.7.  On a class a row leaves out, the block
#: is on its multiply over a copy at that row's counts.  Up to 32 rows a call is one token tile of the entry, its kernel
#: specialised on the row count, in a decode step and in a step of several tokens per sequence.  A decode step of 33 to
#: 64 sequences is ONE launch as well: the entry's one rendering for every row count above a tile, a grid of 32-row
#: token tiles, each the thread blocks of a call of 32 rows -- nothing is reduced across tiles, so a row's bytes are
#: those it has in a call of one tile and the gate is the first row's.  That grid always releases the tensor memory
#: late, which the form of both rows states.  The second row is a decode step's alone: a step of several tokens per
#: sequence and a prompt pass keep the ranges they had.  The entry reads ONE scale per weight.  The second row names
#: both call sites for it: under a merge rule that keeps one scale per weight row the plan passes that row over, and a
#: decode step of 33 to 64 sequences is on the multiply over a copy below, which applies a scale per row -- the table
#: says why in that row.  The first row names none: up to 32 sequences the plan takes it under every rule, and its
#: entry declines such a load by name before anything is loaded
IN_PROJECTION_ROWS = (
    (1, 32, (1, None), ("cc10.0", "cc10.3", "cc10.7"), ("cc10.0", "cc10.3", "cc10.7"), ()),
    (33, 64, (1, 1), ("cc10.0", "cc10.3", "cc10.7"), ("cc10.0", "cc10.3", "cc10.7"), tuple(site for site, _ in PROJECTION_SITES)),
)

#: the out-projection of a layer, by call site of the wiring: the layer's kind.  Both kinds multiply by a weight of one
#: shape, 5120 x 6144.  In a step of several tokens per sequence the FP8 projection kernel serves the linear-attention
#: layers' call and a library multiply the attention layers': a row of that kernel names the weight's
#: shape at the first site and hands the second on to the next row of its stack (``None`` in place of the fields)
OUT_PROJECTION_SITES = (
    ("linear_attention.out", (("OUT_FEATURES", 5120), ("IN_FEATURES", 6144))),
    ("full_attention.out", None),
)

#: the out-projection of a linear-attention layer in a step of several tokens per sequence, by the rows of the step
#: (sequences x tokens): (GPU classes, first row count, last row count, K slices, weight tile, ring stages, token tile).
#: The split follows the row count on compute capability 10.0 -- two K slices and a ring of 11 stages up to 8 rows, four
#: slices and 7 stages from 9 to 16, and the library multiply from 17 -- and is four slices at every row count from 2 to
#: 32 on the other 10.x classes.  These limits are kept as they are until a row is run beyond them: widening one is
#: kernel work of its own.  A split is a numerics attribute of the entry and fixed per
#: entry instance, so each range is a row of its own, and the rows of two splits are two byte classes: the bytes of a
#: step change where its rows cross from one range into the next, by design.  The token tile follows the row count in
#: the entry (the smallest of 8 / 16 / 32 that holds the rows); the entry takes it as a floor of its
#: form, so a row names the tile of its range and the call log of a step shows it for the row count of each call
VERIFY_OUT_ROWS = (
    (("cc10.0",), 2, 8, 2, 64, 11, 8),
    (("cc10.0",), 9, 16, 4, 64, 7, 16),
    (("cc10.3", "cc10.7"), 2, 8, 4, 64, 7, 8),
    (("cc10.3", "cc10.7"), 9, 16, 4, 64, 7, 16),
    (("cc10.3", "cc10.7"), 17, 32, 4, 64, 7, 32),
)

#: the form the attention preparation kernel is called in, stated whole: three position rows in the sections of the
#: published model's rotary width (a text position is one number, so the three rows the state's table hands over are equal),
#: pages of 64 rows in both pools, 64-bit positions and slots, an ordinary launch -- no wait for its predecessor and no
#: early release of its successor.  The entry has no default for the first five; the last two are its own defaults, named
PREPARE_FORM = (
    ("POSITIONS", "3d"),
    ("SECTION", (11, 11, 10)),
    ("PAGE_SIZE", ATTENTION_PAGE),
    ("POSITION_DTYPE", "int64"),
    ("SLOT_DTYPE", "int64"),
    ("PDL", False),
    ("PDL_RELEASE", False),
)

#: the form the 4-bit quantise in front of the output head is called in, stated whole: the row width (the model's
#: hidden width), launched as a dependent of its predecessor, releasing its successor directly behind its own wait.  The
#: three fields are the entry's whole config; its kernel's symbol carries them
HEAD_QUANTIZE_FORM = (("WIDTH", 5120), ("PDL", True), ("PDL_RELEASE", True))

#: the fused gate / up kernel of the MLP by row count: a step runs the narrowest of its four token tiles that holds its
#: rows, so the token tile is a field of the form and the block has one row per tile: (first row count, last
#: row count, token tile).  A launch record does not show the tile -- the grid and the block are the same at all four,
#: the shared memory at three -- so it is held on the objects and in the kernel's symbol
GATE_UP_TILES = ((1, 8, 8), (9, 16, 16), (17, 32, 32), (33, 64, 64))

#: the fused verify step of a linear-attention layer by tokens per sequence: the step shape is a compile-time fact of its
#: kernel and a field of the form (``TOKENS``), so the block has one row per count: (tokens per sequence, last sequence
#: count).  The rows hold up to 16 sequences, and up to 4 from six tokens per sequence -- limits kept as they are until a
#: wider step shape is run; eight tokens is what every form of the entry holds on the classes it serves.  A step shape
#: beyond these has no row: the plan declines it by name
VERIFY_STEPS = tuple((tokens, 16 if tokens < 6 else 4) for tokens in range(2, 9))


#: the blocks of ``native`` a library serves: block -> (provider key, what the row serves, the layer widths the operand
#: layout of the call was run with -- the published model's; another width keeps the block on its fallback row).  The
#: rows are for every 10.x class, at every row count.  Nothing here is gated on batch invariance: the
#: library states none for these calls, the kernel of the 4-bit multiply follows the row count, and the kernel of the
#: attention the sequences, the tokens per sequence and the run's maximum length
LIBRARY_ROWS = {
    "mlp.down": ("flashinfer.mm_fp4", "any row count, hidden 5120, intermediate 17408", (("hidden", 5120), ("mlp", 17408))),
    "output_head": ("flashinfer.mm_fp4_head", "any row count, hidden 5120", (("hidden", 5120),)),
    "projection.fp8.out": (
        "flashinfer.bmm_fp8",
        "any row count, weight 5120 x 6144",
        (("hidden", 5120), ("la_value_heads", 48), ("la_head_dim", 128), ("attn_heads", 24), ("attn_head_dim", 256)),
    ),
    "attention.core": (
        "flashinfer.decode_attention",
        "rows 1-1,024, 24 heads of width 256 on 4 key / value heads, a cache in pages of 64",
        (("attn_heads", 24), ("attn_kv_heads", 4), ("attn_head_dim", 256)),
    ),
}
#: the form of a row of the library's 4-bit multiply: its CuTe DSL backend, called outside any tuning context -- the
#: kernel class and the launch shape are then the library's untuned pick for the call, which a run prints -- and
#: of its 8-bit multiply: the backend the library chooses itself (its tuner's pick where one has run: never a row)
MM_FP4_FORM = (("BACKEND", "cute-dsl"), ("TUNED", False))
BMM_FP8_FORM = (("BACKEND", "auto"),)
#: the form of the row of the library's paged decode attention: on pools whose pages hold the
#: heads first.  The call names the library's own backend for these GPU classes, whose kernels are precompiled binaries:
#: a constant of the adapter, no field of the row.  The row claims this call, never a launch shape: which kernel of the
#: set a call launches is the library's function of the run's maximum length, the sequences, the tokens per sequence and
#: the GPU, and a run prints the kernel that was launched
DECODE_ATTENTION_FORM = (("KV_LAYOUT", "HND"),)


def _library_row(block: str, form, band: str = "bf16_rounding", last=None, more=(), serving: str = "") -> ProviderRow:
    """The row of ``native`` that serves ``block`` with a library call on the stored weight (:data:`LIBRARY_ROWS`).  Its launch
    order: the library launches its own kernels as dependents of the launch before them (the adapters pass nothing that changes
    it), so behind a launch that releases early -- the fused step or the gate in front of the out-projection, the gate / up
    kernel in front of the down multiply -- the kernel starts early and must wait before it reads that launch's codes.  The
    kernels of the validated version wait in front of their first load.  The 4-bit multiply reads its one scalar in front of
    that wait (both kernel classes of the validated version on compute capability 10.0): the fp32 product of the two global
    scales, which the adapter forms on the host once per pair of values -- a constant no launch writes.  A launch behind one
    that carries the attribute must wait before it reads the product (the norm: its row).  In front of the head stands the
    quantise of its operand, a block of its own: where its entry serves, a launch that releases early, and the head's kernel
    waits before it reads the codes and the block scales; on its reference chain PyTorch's launches, none of which releases
    early.
    ``band``: the row's band against the reference; ``last``: the last row count the row claims (left out: any);
    ``more``: widths the row names beside the block's own, and ``serving``: what its text says of them."""
    key, serves, widths = LIBRARY_ROWS[block]
    widths = widths + tuple(more)
    # no test of this repository's own lanes runs a row that needs the library's package: printed as unverified in CI
    return ProviderRow(("cc10.x",), (1, last), (1, None), key, "native", serves=serves + serving, band=band, ci=False, form=form, rows=(1, last), widths=widths)


def _verify_out_rows(stack):
    """The rows of the FP8 projection entry for the out-projection of a step of several tokens per sequence in ``stack``, one
    per range of :data:`VERIFY_OUT_ROWS`: the linear-attention layers' call on the entry, the attention layers' call
    handed on to the next row."""
    return [
        ProviderRow(
            classes,
            (1, None),
            (2, None),  # a step of several tokens per sequence: at one token a library multiply serves this block
            "fe.fp8_projection_decode",
            stack,
            # every row of a class names the range of all of them, so a decline says what the entry serves there, not one range of it
            serves=f"rows {first}-{last} of 2-{max(end for group, _, end, *_ in VERIFY_OUT_ROWS if group == classes)} of a step of several tokens per sequence, "
            "the linear-attention layers' weight 5120 x 6144",
            band="bf16_rounding",
            # the class the entry's determinism row verifies this geometry on (compute capability 10.0; admitted and
            # unverified on the other 10.x classes, where the verify cells of the tests run it and the gate is not set)
            batch_invariant=tuple(c for c in classes if c == "cc10.0"),
            # the kernel of this call, stated whole and never left to the entry's pick: the K slices and the ring
            # depth of the row range, the weight tile of 64 rows, the token tile of the range, the weight stream issued
            # ahead of the wait; launched as a dependent of its predecessor -- the fused verify step, which releases its
            # successor at entry: this kernel starts under it, streams its weight and waits for it right before it reads the
            # 8-bit codes -- and releasing its successor after its last weight issue.  The two performance fields of the
            # entry are stated like the others: 32 tensor-memory columns, released after the values read from them are
            # consumed.  The launch before it must not write the
            # weight or the scale: both are constants of the layer.  The launch after it reads its rows: the norm in
            # front of the MLP carries the attribute and waits first (its row says so)
            form=(
                ("SPLIT_K", split),
                ("MMA_M", tile),
                ("STAGES", stages),
                ("TOKEN_TILE", token_tile),
                ("TMEM_COLS", 32),
                ("PREWAIT_WEIGHTS", True),
                ("HOLD_TMEM", True),
                ("PDL", True),
                ("PDL_RELEASE", True),
            ),
            rows=(first, last),
            sites=OUT_PROJECTION_SITES,
            # the layer widths the weight's shape follows from (the published model's).  A checkpoint of the family with
            # another width keeps the block on the multiply over a copy below
            widths=(("hidden", 5120), ("la_value_heads", 48), ("la_head_dim", 128)),
        )
        for classes, first, last, split, tile, stages, token_tile in VERIFY_OUT_ROWS
    ]


def _verify_rows(stack, form, batch_invariant=()):
    """The rows of the fused verify entry for ``stack``, one per tokens count of :data:`VERIFY_STEPS`, in the launch form
    ``form`` (the two launch knobs; the row adds its ``TOKENS``)."""
    return [
        ProviderRow(
            ("cc10.x", "cc12.x"),
            (1, last),
            (tokens, tokens),
            "fe.gdn_verify_fused",
            stack,
            serves=f"{tokens} tokens per sequence of 2-8, sequences 1-{last}",
            band="gdn_step",
            # no class is listed: the entry states replay-identical bytes and no batch invariance between one sequence
            # and several (its adapter carries the statement, and a run prints it)
            batch_invariant=batch_invariant,
            form=(*form, ("TOKENS", tokens)),
        )
        for tokens, last in VERIFY_STEPS
    ]


PROVIDERS = {
    "embedding": [ProviderRow(*ANY, "torch.index_select", EVERY, serves="any")],
    "add_norm_quantize": [
        ProviderRow(
            ("cc10.x",),
            (1, 1024),
            (1, None),
            "fe.add_norm_quant_decode",
            CHECKED_STACKS,
            serves="rows 1-1,024, hidden 5120",
            band="add_norm_quant",
            batch_invariant=("cc10.0",),
            # the launch form at every call site: the kernel waits for its predecessor after it has loaded the norm
            # weight and the scale and before it reads the rows, and releases its successor directly behind that wait.  The
            # launch after a layer's input norm is the in-projection's: where that row is the FP8 projection entry it carries
            # the dependent-launch attribute, starts on this release and waits for this kernel before it reads the 8-bit
            # operand; every other launch after a norm in this stack carries none, and the release changes nothing there.
            # The launch before it must not write the norm weight or the scale, which are constants of the layer
            form=(("PDL", True), ("PDL_RELEASE", True)),
            rows=(1, 1024),
            sites=NORM_FORMS,
            # the row width the entry serves (its page: 5120, the published model's).  A checkpoint of the family with another
            # hidden width keeps the block on the reference chain below
            widths=(("hidden", 5120),),
        ),
        ProviderRow(*ANY, "torch_ref.add_norm_quantize", EVERY, serves="any", fallback="reference chain"),
    ],
    "projection.fp8.in": [
        *(
            ProviderRow(
                classes,
                (first, last),
                tokens,
                "fe.fp8_projection_decode",
                CHECKED_STACKS,
                # every row names the range of all of them and the step its rows above a tile are for: a decline says what the entry serves
                serves=f"rows {first}-{last} of 1-64 (33-64: a step of one token per sequence), weights 16384 x 5120 and 14336 x 5120",
                band="bf16_rounding",
                batch_invariant=invariant,
                # the kernel, stated whole and never left to the entry's pick: one K slice per weight tile of 128 rows, a
                # ring of 8 stages, the weight stream issued ahead of the wait; launched as a dependent of its predecessor (it
                # waits for the norm's kernel right before it reads the 8-bit operand) and releasing its successor after its last
                # weight issue.  The two performance fields of the entry are stated like the others: 32 tensor-memory
                # columns, released after the values read from them are consumed.  The launch before it
                # must not write the weight or the scale: both are constants of the layer.  The launch after it reads its rows:
                # the fused linear-attention step of this stack carries the attribute and waits first (its row says so), and
                # the chain behind it in an attention layer carries none
                form=(
                    ("SPLIT_K", 1),
                    ("MMA_M", 128),
                    ("STAGES", 8),
                    ("TMEM_COLS", 32),
                    ("PREWAIT_WEIGHTS", True),
                    ("HOLD_TMEM", True),
                    ("PDL", True),
                    ("PDL_RELEASE", True),
                ),
                rows=(first, last),
                sites=PROJECTION_SITES,
                # the layer widths the two weight shapes follow from (the published model's).  A checkpoint of the family with
                # another width keeps the block on the multiply over a copy below
                widths=(
                    ("hidden", 5120),
                    ("la_key_heads", 16),
                    ("la_value_heads", 48),
                    ("la_head_dim", 128),
                    ("attn_heads", 24),
                    ("attn_kv_heads", 4),
                    ("attn_head_dim", 256),
                ),
                # the weights the entry multiplies on with one scale, where the row names them: a load that keeps one scale per
                # weight row is then no load of this row, and the multiply over a copy below serves it
                one_scale=one_scale,
            )
            for first, last, tokens, classes, invariant, one_scale in IN_PROJECTION_ROWS
        ),
        ProviderRow(*ANY, "cublas.bf16_dequantized", PROVIDER_STACKS, serves="any", fallback="bf16 copy of 8-bit weights", band="bf16_rounding"),
        ProviderRow(*ANY, "torch_ref.linear", "reference", serves="any", fallback="reference"),
    ],
    "linear_attention.step": [
        ProviderRow(
            ("cc10.x", "cc12.x"),
            (1, 65535),
            (1, 1),
            "fe.gdn_decode_fused",
            "fe-cublas",
            serves="rows 1-65,535",
            measured=("cc 10.0, 1 row",),
            band="gdn_step",
            batch_invariant=("cc10.0", "cc10.3", "cc12.0"),
            # the entry's own pick per rows, launched without a wait on its predecessor and without an early release of its
            # successor.  Both are what the entry does when nothing is passed; the row says so, and the kernel check holds it
            form=(("PDL", False), ("PDL_RELEASE", False)),
        ),
        ProviderRow(
            ("cc10.x", "cc12.x"),
            (1, 65535),
            (1, 1),
            "fe.gdn_decode_fused",
            CHECKED_STACKS,
            serves="rows 1-65,535",
            measured=("cc 10.0, 1 row",),
            band="gdn_step",
            batch_invariant=("cc10.0",),  # the class this form is gated on (it has run on 10.3 and 10.7 too: printed); the row above lists its form's
            # the form of these stacks: the entry's own pick per rows, launched as a dependent of its predecessor (it waits
            # for it only before it reads the in-projection's rows) and releasing its successor at entry.  The launch before
            # it must not write this layer's state: in this stack that launch is the in-projection's
            form=(("PDL", True), ("PDL_RELEASE", True)),
        ),
        # a step of several tokens per sequence (the verify step of speculative decoding): the fused verify entry, in the
        # launch form of the stack's decode row above -- launched without a wait and without an early release in the
        # reference path; as a dependent of the in-projection that releases its successor at entry in the form of the
        # other two stacks (the launch before it must not write this layer's state, its history or the slot table: in
        # these stacks it is the in-projection's).  The reference chain below serves both kinds of step
        *_verify_rows("fe-cublas", (("PDL", False), ("PDL_RELEASE", False))),
        *_verify_rows(CHECKED_STACKS, (("PDL", True), ("PDL_RELEASE", True))),
        ProviderRow(*ANY, "torch_ref.gdn_decode_step", "reference", serves="any", fallback="reference"),
    ],
    "projection.fp8.out": [
        # a step of several tokens per sequence (the verify step of speculative decoding): the linear-attention layers'
        # call on the FP8 projection entry, in the split of the step's rows; the attention layers' call is the next
        # row's.  A step of one token per sequence, a step of more rows than the ranges hold, another class and another
        # width are the multiply over a copy below, at both call sites
        *_verify_out_rows(CHECKED_STACKS),
        # the library's 8-bit multiply on the stored codes: both call sites of a step of one token
        # per sequence, and in a step of several the attention layers' site and every call beyond the rows above.
        # Launch order: a dependent of the fused step or of the gate, which release early; it waits before its first load
        _library_row("projection.fp8.out", BMM_FP8_FORM),
        ProviderRow(*ANY, "cublas.bf16_dequantized", PROVIDER_STACKS, serves="any", fallback="bf16 copy of 8-bit weights", band="bf16_rounding"),
        ProviderRow(*ANY, "torch_ref.linear", "reference", serves="any", fallback="reference"),
    ],
    "mlp.gate_up": [
        *(
            ProviderRow(
                ("cc10.x",),
                (1, last),
                (1, None),
                "fe.swiglu_fp4_decode",
                CHECKED_STACKS,
                serves=f"rows {first}-{last} of 1-64, hidden 5120, intermediate 17408",
                band="swiglu_fp4",
                batch_invariant=("cc10.0",),
                # the kernel, stated whole and never left to the entry's default: the token tile of the row count, two
                # weight stages issued ahead of the wait, the weight stream loaded with the evict-first L2 policy, at most 148
                # thread blocks, launched as a dependent of its predecessor.  It waits for that launch -- the norm in front of
                # the MLP, which releases at its own wait -- before it reads the 4-bit operand, its block scales and the two
                # scalars; only weight tiles are read ahead of the wait.  The launch before it must not write the weight or
                # its block scales: both are constants of the layer.  It signals the launch after it before its last output
                # tile is written: a launch behind it that carries the attribute must wait before it reads the codes; the
                # multiply behind it carries it where it is the library's (``native``: its row), a multiply over a copy none
                form=(("TOKEN_TILE", tile), ("PREWAIT_STAGES", 2), ("L2_EVICT_FIRST", True), ("MAX_CLUSTERS", 148), ("PDL", True)),
                rows=(first, last),
                # the widths the entry serves (its page: hidden 5120, intermediate 17408, the published model's).  A checkpoint of
                # the family with another width keeps the block on the multiply over a copy below
                widths=(("hidden", 5120), ("mlp", 17408)),
            )
            for first, last, tile in GATE_UP_TILES
        ),
        ProviderRow(
            *ANY,
            "cublas.bf16_dequantized+torch_ref.silu_mul_quantize",
            PROVIDER_STACKS,
            serves="any",
            fallback="bf16 copy of 4-bit weights",
            band="bf16_rounding",
        ),
        ProviderRow(*ANY, "torch_ref.linear+torch_ref.silu_mul_quantize", "reference", serves="any", fallback="reference"),
    ],
    "mlp.down": [
        # the library's 4-bit multiply on the stored codes.  The operand is the fused gate / up kernel's output, in the layout
        # this kernel reads: nothing is launched between the two.  Launch order: a dependent of that kernel, which releases
        # early; it waits before its first load
        _library_row("mlp.down", MM_FP4_FORM),
        ProviderRow(*ANY, "cublas.bf16_dequantized", PROVIDER_STACKS, serves="any", fallback="bf16 copy of 4-bit weights", band="bf16_rounding"),
        ProviderRow(*ANY, "torch_ref.linear", "reference", serves="any", fallback="reference"),
    ],
    "attention.prepare": [
        ProviderRow(
            ("cc10.x",),  # the classes of the row; the entry has run on a device of compute capability 10.0
            (1, 1024),
            (1, None),
            "fe.attention_prepare_decode",
            CHECKED_STACKS,
            serves="rows 1-1,024, 24 heads of width 256 on 4 key / value heads, rotary width 64 in the sections 11 + 11 + 10",
            band="attention_prepare",
            batch_invariant=("cc10.0",),
            # the form of the row (``PREPARE_FORM``).  The kernel is an ordinary launch: it starts when the in-projection's kernel
            # has ended, reads that kernel's rows through four views and writes the queries, the gates and the two halves of
            # the layer's pool; nothing is launched between the two.  The launch after it is the attention core's, which reads
            # the pool and the queries: the library's kernel in ``native`` (its row), a reference chain in ``fe-entries``.
            # The entry writes a pool of pages, so a session whose plan has this row builds its attention cache as one
            # (the adapter says so: ``cache_page``), with the cos / sin table and the position and slot rows the kernel reads
            form=PREPARE_FORM,
            rows=(1, 1024),
            # the widths the entry serves (its page: the published model's attention widths) and the rotary sections the row's
            # form names.  A checkpoint of the family with another one keeps the block on the reference chain below, on a
            # plain cache
            widths=(("attn_heads", 24), ("attn_kv_heads", 4), ("attn_head_dim", 256), ("rotary_dim", 64), ("rotary_section", (11, 11, 10))),
        ),
        ProviderRow(*ANY, "torch_ref.attention_prepare", EVERY, serves="any", fallback="reference chain"),
    ],
    # the chain reads the layer's cache through its accessors.  On the two reference stacks that is one run of positions per
    # sequence; on ``native`` and ``fe-entries`` it is the pool of pages the preparation's kernel writes wherever the row above serves,
    # and the reason of their row holds for either layout
    "attention.core": [
        ProviderRow(*ANY, "torch_ref.attention", BOTH, serves="any", fallback="reference chain over a plain per-layer cache"),
        # the library's paged decode attention on the pool the preparation's kernel wrote, through the page table and the
        # lengths the state holds for the run's maximum length; the rows of the preparation's row.  The library documents no
        # numerics contract for this kernel, so the band is the bound of a stated model against the reference chain, and
        # nothing is gated on batch invariance: the kernel, and with it the bytes of a sequence, follow the batch.
        # Launch order: with the library's default the launch is a dependent of the launch before it, the preparation's,
        # which is an ordinary launch and releases nothing early; the kernel waits before it reads the queries and the
        # pool.  A wait in front of its read of the page table and the lengths is not established, so those two are
        # constants of the state that no launch writes.  The launch after it, the gate's, is an ordinary launch
        _library_row("attention.core", DECODE_ATTENTION_FORM, band="attention_bf16_weights", last=1024),
        ProviderRow(*ANY, "torch_ref.attention", CHECKED_STACKS, serves="any", fallback="reference chain over the attention cache"),
    ],
    "attention.gate_quantize": [
        ProviderRow(
            ("cc10.x",),
            (1, 160),
            (1, None),
            "fe.attention_gate_quant_decode",
            CHECKED_STACKS,
            serves="rows 1-160",
            band="gate_fp8",
            batch_invariant=("cc10.0",),
            # the form of the row: 256 threads per thread block, an ordinary launch that releases its successor at entry.  The
            # launch after it carries the attribute where it is the library's out-projection (``native``: its row), else none
            form=(("THREADS", 256), ("PDL_RELEASE", True)),
            rows=(1, 160),
        ),
        ProviderRow(*ANY, "torch_ref.gate_quantize", EVERY, serves="any", fallback="reference chain"),
    ],
    # the 4-bit operand of the output head, from the final norm's bf16 rows: formed by a launch of its own
    "output_head.quantize": [
        ProviderRow(
            ("cc10.x",),  # the classes of the row; the entry has run on a device of compute capability 10.0
            (1, 1024),
            (1, None),
            "fe.row_quantize_fp4_decode",
            CHECKED_STACKS,
            serves="rows 1-1,024, hidden 5120",
            band="row_quantize_fp4",
            batch_invariant=("cc10.0",),
            # the form of the row (``HEAD_QUANTIZE_FORM``).  Launch order: the launch in front is the final norm's, which waits and
            # releases directly behind its own wait, so this kernel can start while the norm still runs: it loads its one
            # scale, waits, and only then reads the rows.  The launch before it must not write the scale: the adapter forms
            # it on the host once per value, a constant no launch writes.  The kernel releases directly behind its own wait,
            # so the launch behind it can start before the codes are written: the library's head multiply in ``native``, a
            # dependent launch that waits in front of its first load of the codes and the block scales (its row); in
            # ``fe-entries`` PyTorch's launches of the multiply over a copy, which carry no attribute and start when this
            # kernel has ended
            form=HEAD_QUANTIZE_FORM,
            rows=(1, 1024),
            # the row width the entry serves (its page: 5120, the published model's).  A checkpoint of the family with another
            # hidden width keeps the block on the reference chain below
            widths=(("hidden", 5120),),
        ),
        ProviderRow(*ANY, "torch_ref.quantize", EVERY, serves="any", fallback="reference chain"),
    ],
    "output_head": [
        # the same multiply, on the vocabulary's weight.  Its operand is what the quantise block in front of it hands over, in
        # the layout that block wrote.  Launch order: a dependent of that block's last launch; it waits before its first load
        # of the codes, the block scales and the weight.  In front of that wait it reads its one scalar, which the launch
        # before it must not write: the adapter forms it on the host once per pair of values, a constant no launch writes
        _library_row("output_head", MM_FP4_FORM),
        ProviderRow(*ANY, "cublas.bf16_dequantized", PROVIDER_STACKS, serves="any", fallback="bf16 copy of 4-bit weights", band="bf16_rounding"),
        ProviderRow(*ANY, "torch_ref.linear", "reference", serves="any", fallback="reference"),
    ],
    "token_choice": [ProviderRow(*ANY, "torch.argmax", EVERY, serves="any")],
}

#: the call sites of the drafter's multiply, by the loader's name of the weight (``drafter.MULTIPLIES``), each with the shape
#: of that weight at the published widths (out features x in features).  A kernel that is one weight shape per instance
#: takes them as the sites of its row; the reference chain of today is one function at all five
DRAFT_PROJECTION_SITES = (
    ("fc", (("OUT_FEATURES", 5120), ("IN_FEATURES", 10240))),
    ("qkv", (("OUT_FEATURES", 14336), ("IN_FEATURES", 5120))),
    ("o", (("OUT_FEATURES", 5120), ("IN_FEATURES", 6144))),
    ("gate_up", (("OUT_FEATURES", 34816), ("IN_FEATURES", 5120))),
    ("down", (("OUT_FEATURES", 5120), ("IN_FEATURES", 17408))),
)
#: the call sites of the drafter's norm + quantise, by what the codes feed: the layer's in-projection -- the rows it norms
#: ARE the residual stream of the pass, nothing is added -- and the MLP, in front of which the attention branch is added
#: to the stream.  (The final norm of a pass adds too and writes bf16 rows and no codes: a block of its own.)
DRAFT_NORM_SITES = (
    ("input", (("ADD", False),)),
    ("mlp", (("ADD", True),)),
)

#: the kernel of the drafter's multiply at each call site, stated whole and never left to the entry's pick: the weight's
#: shape, the split (a numerics attribute: each of the five is one served byte class of the entry's per-channel-row scale
#: form), the weight rows per thread block and the depth of the operand ring -- the entry's own table for 1 to 32 rows
DRAFT_PROJECTION_FORMS = (
    ("fc", (("OUT_FEATURES", 5120), ("IN_FEATURES", 10240), ("SPLIT_K", 2), ("MMA_M", 64), ("STAGES", 11))),
    ("qkv", (("OUT_FEATURES", 14336), ("IN_FEATURES", 5120), ("SPLIT_K", 1), ("MMA_M", 128), ("STAGES", 8))),
    ("o", (("OUT_FEATURES", 5120), ("IN_FEATURES", 6144), ("SPLIT_K", 2), ("MMA_M", 64), ("STAGES", 11))),
    ("gate_up", (("OUT_FEATURES", 34816), ("IN_FEATURES", 5120), ("SPLIT_K", 4), ("MMA_M", 64), ("STAGES", 7))),
    ("down", (("OUT_FEATURES", 5120), ("IN_FEATURES", 17408), ("SPLIT_K", 2), ("MMA_M", 64), ("STAGES", 11))),
)
#: the forms the add + RMSNorm + quantise kernel is called in by the drafter, by call site: the residual mode (the layer's
#: input norm starts the residual stream of the pass from its rows, the norm in front of the MLP adds to it in place) and
#: what it writes -- 8-bit codes with one scale per row, formed from the row, and no bf16 rows: the multiply behind each
#: reads the codes and the scales
DRAFT_NORM_FORMS = (
    ("input", (("ADD", False), ("STORE_RESIDUAL", True), ("BF16_OUT", False), ("QUANT", "e4m3_row"))),
    ("mlp", (("ADD", True), ("STORE_RESIDUAL", False), ("BF16_OUT", False), ("QUANT", "e4m3_row"))),
)
#: the launch form of the drafter's kernels that take or form one scale per row: an ordinary launch.  A neighbour in a pass
#: is a reference chain or another ordinary launch, which wait for nothing and release nothing -- but for the final norm
#: behind the down multiply, which waits for the end of the launch in front of it; neither knob changes a byte
DRAFT_LAUNCH = (("PDL", False), ("PDL_RELEASE", False))
#: the published widths the drafter's kernels serve: its hidden width, its MLP and its attention heads.  A checkpoint of
#: the family with another width keeps the block on the reference chain below its kernel row
DRAFT_WIDTHS = (("hidden", 5120), ("mlp", 17408), ("attn_heads", 24), ("attn_head_dim", 256), ("attn_kv_heads", 4))
#: the form the drafter's final norm is called in: the add + RMSNorm + quantise kernel in the form of the model's own final
#: norm -- it adds the MLP branch to the stream and writes bf16 rows and no codes -- with that row's launch form in front,
#: field for field, so a run builds one kernel for both
DRAFT_FINAL_NORM_FORM = (("PDL", True), ("PDL_RELEASE", True), ("ADD", True), ("STORE_RESIDUAL", False), ("BF16_OUT", True), ("QUANT", None))
#: the form of the drafter's activation quantise: the per-row 8-bit row quantise at the MLP's inner width, as a plain launch
DRAFT_ACTIVATION_QUANTIZE_FORM = (("WIDTH", 17408), ("PDL", False), ("PDL_RELEASE", False))
#: the ids of a draft vocabulary the row argmax entry serves, and the form of the drafter's token choice on it: the entry's
#: whole config is that width
DRAFT_LISTED_IDS = 65536
DRAFT_TOKEN_CHOICE_FORM = (("WIDTH", DRAFT_LISTED_IDS),)
#: the rows of a weight the library's 4-bit multiply takes: a multiple of this (its CuTe DSL backend, in the validated
#: version, refuses another count where it is first used).  The rows of the drafter's head are the ids its draft vocabulary
#: keeps -- each once: fewer than the entries of a list that names an id twice -- so the library's row of ``draft.head``
#: serves a drafter whose count of ids is such a multiple (``QwenDenseDrafter.listed_ids_modulo_8``: 0), and a list of
#: any other count keeps the block on its reference multiply
DRAFT_HEAD_IDS_MULTIPLE = 8
#: the GPU classes the drafter's kernel rows of the entries that take or form one scale per row name -- the norm pair, the
#: five multiplies, the two norm + quantise calls and the gate.  Each class stands here by its name, never as ``cc10.x``
#: for the classes in between: a kernel row names a class it has been run on, not one its entry would accept
DRAFT_ROW_SCALED_CLASSES = ("cc10.0", "cc10.3", "cc10.7")

#: the blocks of one pass of the checkpoint's drafter.  The first pass of a step behind a verify step runs at sequences x
#: tokens rows and every other pass at one row per sequence, and one row of this table serves a block at both row counts: a
#: session resolves the table once at each and holds the two answers to one another, and a block whose kernel row does not
#: serve the rows of the first pass is on the chain below it in every pass.  A block whose kernel is in the package has the
#: row of that entry in front, for the classes, stacks and widths the entry was run with here -- the classes of
#: ``DRAFT_ROW_SCALED_CLASSES`` for the rows of the entries that take or form one scale per row (the two norms in front of
#: the first multiply, the five multiplies, the two norm + quantise calls and the gate) --, and a
#: block that a library call serves on ``native`` the row of that call; the row behind it serves every stack, every GPU
#: class and any row count: the reference chain, or -- for the three blocks that are launches of PyTorch's own with
#: nothing formed on the host (the lookup, SiLU x up, the token choice) -- those launches, which name no fallback
#: because they are none.  The other blocks have that last row alone.  No row of this table gates batch invariance
#: (``batch_invariant``): a session with a drafter serves one sequence, so no run compares a sequence alone with the
#: sequence in a batch on these rows
DRAFTER_PROVIDERS = {
    "draft.embedding": [ProviderRow(*ANY, "torch.index_select", EVERY, serves="any")],
    "draft.pre_fc_norm": [
        ProviderRow(
            DRAFT_ROW_SCALED_CLASSES,
            (1, 1024),
            (1, None),
            "fe.norm_pair_quant_decode",
            CHECKED_STACKS,
            serves="rows 1-1,024, hidden 5120",
            band="norm_row_fp8",
            form=DRAFT_LAUNCH,
            rows=(1, 1024),
            widths=DRAFT_WIDTHS,
        ),
        ProviderRow(*ANY, "torch_ref.pre_fc_norm_quantize", EVERY, serves="any", fallback="reference chain"),
    ],
    "draft.projection": [
        ProviderRow(
            DRAFT_ROW_SCALED_CLASSES,
            (1, 32),
            (1, None),
            "fe.fp8_projection_decode",
            CHECKED_STACKS,
            serves="rows 1-32, the drafter's five weights, a scale per weight row and per row of the step",
            # the operand carries a scale per row of the step, so every row is judged as a call of its own: the unit's floor is the row's
            band="bf16_rounding_row",
            # the entry's other scale form: the weight's fp32 scale per row and the operand's per row of the step are both
            # read on the device; the tensor memory is released late, which is the one release this scale form takes
            form=(("SCALE_FORM", "per_channel_row"), ("TMEM_COLS", 32), ("PREWAIT_WEIGHTS", True), ("HOLD_TMEM", True), *DRAFT_LAUNCH),
            rows=(1, 32),
            sites=DRAFT_PROJECTION_FORMS,
            widths=DRAFT_WIDTHS,
        ),
        ProviderRow(*ANY, "torch_ref.linear", EVERY, serves="any", fallback="reference chain"),
    ],
    "draft.norm_quantize": [
        ProviderRow(
            DRAFT_ROW_SCALED_CLASSES,
            (1, 1024),
            (1, None),
            "fe.add_norm_quant_decode",
            CHECKED_STACKS,
            serves="rows 1-1,024, hidden 5120",
            band="norm_row_fp8",
            form=DRAFT_LAUNCH,
            rows=(1, 1024),
            sites=DRAFT_NORM_FORMS,
            widths=DRAFT_WIDTHS,
        ),
        ProviderRow(*ANY, "torch_ref.add_norm_quantize", EVERY, serves="any", fallback="reference chain"),
    ],
    # the queries and gates of a pass's rows, and their keys and values into the drafter's own cache
    "draft.attention.prepare": [
        ProviderRow(
            ("cc10.x",),  # the classes of the row; the entry has run on a device of compute capability 10.0
            (1, 1024),
            (1, None),
            "fe.attention_prepare_decode",
            CHECKED_STACKS,
            serves="rows 1-1,024, 24 heads of width 256 on 4 key / value heads, rotary width 64 in the sections 11 + 11 + 10",
            band="attention_prepare",
            # the form of the model's row (``PREPARE_FORM``), so a run builds one kernel for both.  An ordinary launch: the
            # launch in front is the QKV multiply's -- the last of its chain, PyTorch's, or its kernel row's, itself an
            # ordinary launch -- and the launch behind the first of the attention core's chain, PyTorch's: no
            # dependent-launch attribute on either side; the kernel neither waits nor releases.  The entry writes a pool
            # of pages, so a session whose drafter's plans have this row builds the
            # drafter's cache as one (the adapter says so: ``cache_page``), with tables of its own for the two row counts
            # of a pass
            form=PREPARE_FORM,
            rows=(1, 1024),
            # the widths the entry serves and the rotary sections the row's form names.  A drafter of other widths keeps the
            # block on the reference chain below, on a plain cache
            widths=(("attn_heads", 24), ("attn_kv_heads", 4), ("attn_head_dim", 256), ("rotary_dim", 64), ("rotary_section", (11, 11, 10))),
        ),
        ProviderRow(*ANY, "torch_ref.attention_prepare", EVERY, serves="any", fallback="reference chain"),
    ],
    "draft.attention.core": [
        # the library's paged decode attention on the drafter's own pool of pages, which the preparation's kernel wrote: the
        # row of the model's attention core (its form, its band, its widths), through the page table and the lengths the
        # drafter's cache holds for the run's maximum length (the adapter says it reads them: ``attended_tables``).  The
        # library states no equality between the kernels it launches at two row counts, and the body of the first pass
        # behind a verify step runs at that step's rows: the two lines that write a run's passes out again therefore make
        # that pass in one call of the same rows (``tie_out._Shadow``).  Launch order: with the library's default the
        # launch is a dependent of the launch before it, the preparation's, which is an ordinary launch and releases
        # nothing early; the kernel waits before it reads the queries and the pool; the page table and the lengths are
        # constants of the cache that no launch writes.  The launch behind it is the gate's: the first of its chain,
        # PyTorch's, or its kernel row's, an ordinary launch
        _library_row("attention.core", DECODE_ATTENTION_FORM, band="attention_bf16_weights", last=1024),
        # the chain reads the drafter's cache through its accessors, in whichever layout the session built it: one run of
        # positions per sequence, or the pool of pages wherever the preparation's entry row above serves
        ProviderRow(*ANY, "torch_ref.attention", EVERY, serves="any", fallback="reference chain over the drafter's own attention cache"),
    ],
    "draft.gate_quantize": [
        ProviderRow(
            DRAFT_ROW_SCALED_CLASSES,
            (1, 160),
            (1, None),
            "fe.attention_gate_row_quant_decode",
            CHECKED_STACKS,
            serves="rows 1-160, width 6144",
            band="gate_row_fp8",
            form=DRAFT_LAUNCH,
            rows=(1, 160),
            widths=DRAFT_WIDTHS,
        ),
        ProviderRow(*ANY, "torch_ref.gate_row_quantize", EVERY, serves="any", fallback="reference chain"),
    ],
    # SiLU x up on the two halves of the gate / up multiply's row: PyTorch's elementwise launches, with the chain's two bf16
    # roundings.  No fallback: nothing of the call is formed on the host, so a recorded step holds it as it is
    "draft.silu_mul": [ProviderRow(*ANY, "torch_ref.silu_mul", EVERY, serves="any")],
    # the 8-bit operand of the down multiply, each row under a scale formed from the row
    "draft.activation_quantize": [
        ProviderRow(
            ("cc10.x",),  # the classes of the row; the entry has run on a device of compute capability 10.0
            (1, 1024),
            (1, None),
            "fe.row_quantize_fp8_decode",
            CHECKED_STACKS,
            serves="rows 1-1,024, mlp 17408",
            band="bitwise",  # the entry's three fp32 operations are the reference's: the codes and the scales, byte for byte
            # the form of the row (``DRAFT_ACTIVATION_QUANTIZE_FORM``).  Launch order: the launch in front is the last of
            # the SiLU chain's, PyTorch's, and the launch behind is the down multiply's -- the first of its chain,
            # PyTorch's, or its kernel row's, an ordinary launch -- without the dependent-launch attribute on either side.
            # The kernel therefore neither waits nor releases: a wait would add nothing to the order the stream already
            # gives, and nothing behind it could start on a release
            form=DRAFT_ACTIVATION_QUANTIZE_FORM,
            rows=(1, 1024),
            # the row width the row names (the entry's page lists it: 17408, the published model's MLP width).  A checkpoint
            # of the family with another width keeps the block on the reference chain below
            widths=(("mlp", 17408),),
        ),
        ProviderRow(*ANY, "torch_ref.quantize", EVERY, serves="any", fallback="reference chain"),
    ],
    # the final norm of a pass: it adds the MLP branch to the stream and writes the bf16 rows the head -- and the next pass --
    # reads; no codes
    "draft.final_norm": [
        ProviderRow(
            ("cc10.x",),
            (1, 1024),
            (1, None),
            "fe.add_norm_quant_decode",
            CHECKED_STACKS,
            serves="rows 1-1,024, hidden 5120",
            band="add_norm_quant",
            # the form of the row (``DRAFT_FINAL_NORM_FORM``).  Launch order: the launch in front is the down multiply's --
            # the last of its chain, PyTorch's, or its kernel row's, an ordinary launch: either ends before a waiting
            # kernel reads -- and the kernel waits for it after it has loaded the norm weight, which no launch of a pass
            # writes.  It releases directly behind its own wait.  The
            # launch behind it is the head quantise's where that row is the entry below, which waits in front of its first
            # read of these rows; behind the body of a pass that is not followed by the head (a pass over the prompt) and
            # on every other row of this table it is a launch of PyTorch's, which carries no attribute and starts when this
            # kernel has ended
            form=DRAFT_FINAL_NORM_FORM,
            rows=(1, 1024),
            widths=(("hidden", 5120),),
        ),
        ProviderRow(*ANY, "torch_ref.add_norm_quantize", EVERY, serves="any", fallback="reference chain"),
    ],
    # the 4-bit operand of the drafter's head, from the final norm's bf16 row of every sequence
    "draft.head.quantize": [
        ProviderRow(
            ("cc10.x",),
            (1, 1024),
            (1, None),
            "fe.row_quantize_fp4_decode",
            CHECKED_STACKS,
            serves="rows 1-1,024, hidden 5120",
            band="row_quantize_fp4",
            # the form of the model's head quantise (``HEAD_QUANTIZE_FORM``).  Launch order: the launch in front is the final
            # norm's -- where that row is the entry above it waits and releases directly behind its own wait, so this kernel
            # can start while the norm still runs: it loads its one scale, waits, and only then reads the rows -- and the
            # scale is a constant the adapter forms on the host, which no launch writes.  The kernel releases directly
            # behind its own wait; the launch behind it is the first of the head multiply's chain, PyTorch's, which
            # carries no attribute and starts when this kernel has ended
            form=HEAD_QUANTIZE_FORM,
            rows=(1, 1024),
            widths=(("hidden", 5120),),
        ),
        ProviderRow(*ANY, "torch_ref.quantize", EVERY, serves="any", fallback="reference chain"),
    ],
    "draft.head": [
        # the library's 4-bit multiply on the listed head rows, in the form of the model's head: the rows of the model's
        # stored head at the draft vocabulary's ids, in the layout the kernel multiplies on (the drafter's load makes it
        # for a session whose plans have this row).  Launch order: a dependent of the head quantise's launch, which
        # releases directly behind its own wait where that row is the entry above; the kernel waits before its first load
        # of the codes, the block scales and the weight, and reads its one scalar in front of that wait -- the product of
        # the two global scales, which the adapter forms on the host once per pair of values and no launch writes.  The
        # launch behind it is the token choice's: the entry's below, an ordinary launch, or PyTorch's.  The row serves
        # a list whose count of ids is a multiple of 8, the rows that multiply takes in a weight
        # (``DRAFT_HEAD_IDS_MULTIPLE``); a list of another count keeps the block on the row below
        _library_row("output_head", MM_FP4_FORM, more=(("listed_ids_modulo_8", 0),), serving=", a draft vocabulary of a multiple of 8 ids"),
        ProviderRow(*ANY, "torch_ref.linear", EVERY, serves="any", fallback="reference chain"),
    ],
    "draft.token_choice": [
        ProviderRow(
            ("cc10.x",),  # the classes of the row; the entry has run on a device of compute capability 10.0
            (1, 1024),
            (1, None),
            "fe.row_argmax_decode",
            CHECKED_STACKS,
            serves="rows 1-1,024, a draft vocabulary of 65,536 ids",
            band="bitwise",  # compares and bit copies: the reference's reduction and indexed read, byte for byte
            # no test of this repository launches this row from the sample: the reduced model's list is smaller than the
            # row's width, so a checkpoint run is its first launch (the entry's own tests run the entry at this width)
            ci=False,
            # the form of the row (``DRAFT_TOKEN_CHOICE_FORM``).  Launch order: an ordinary launch -- the entry has no
            # launch knob: the kernel neither waits nor releases.  The launch in front is the head multiply's last (the
            # library's kernel or the chain's, neither of which releases early), so the stream's order is the whole
            # order; the launch behind it is PyTorch's, the embedding lookup of the next pass or the stack of the proposals
            form=DRAFT_TOKEN_CHOICE_FORM,
            rows=(1, 1024),
            # the one width the entry serves: the ids the drafter's head is cut to (``QwenDenseDrafter.listed_ids``, the
            # drafter's own width and no layer's).  A list of any other size keeps the block on the row below
            widths=(("listed_ids", DRAFT_LISTED_IDS),),
        ),
        # the reduction over a row and the read of the chosen column's id, on the device: PyTorch's own launches, with
        # nothing formed on the host -- no fallback, and a recorded step holds them
        ProviderRow(*ANY, "torch.argmax+lookup", EVERY, serves="any"),
    ],
}

#: the rows of a prompt pass at most (sequences x tokens per sequence): the largest pass the reference chains of a pass are
#: held at -- a prompt of 8,192 tokens of one sequence is ONE pass.  With the page of the attention cache it gives the chunks
#: a prompt is fed in: whole pages of ``ATTENTION_PAGE`` positions, ``ATTENTION_PAGE * (PASS_ROWS // (ATTENTION_PAGE *
#: sequences))`` tokens per sequence at most -- 8,192 at one sequence, 2,048 at four, 512 at sixteen, 64 at 128, and no pass
#: above 128 sequences.  A session may feed in smaller passes (``Session(pass_rows=)``), never in larger ones
PASS_ROWS = 8192
PASS_RANGE = (("any",), (1, None), (1, None))  # the classes, sequences and tokens of a row of a pass; its rows are a range of their own
#: the GPU classes the kernel rows of a prompt pass name: every row above a chain in ``PROMPT_PROVIDERS`` but the first of a
#: linear-attention layer, which names the one class its bf16 multiply of the gate values has run on in a pass.  Each class
#: stands here by its name, never as ``cc10.x`` for the classes in between.  The rows were decided on compute capability
#: 10.0 -- their row ranges, and the row counts at which a graph takes a multiply over, are the ones run and timed
#: there.  10.7 is named because a pass has run on the rows there: runs with the 27B checkpoint on the stack ``native``,
#: each of one sequence with a prompt of 8,192 tokens fed as one pass, and the GPU cells of the two projections and of the
#: graph (the entries serve that class with a CuTe DSL whose compiler is CUDA 13.4 or later, which the adapters ask for
#: where the plan makes its first use).  10.3 is not named: no row of a pass has been held on a device of that class, so a pass there
#: is on its chains, as on every class in between.  The GPU cells of the pass rows follow this table on the device they
#: run on: on a class named here they hold the kernel rows, on any other the chains.  The date, the versions and the part
#: of each run are the family README's to say
PASS_KERNEL_CLASSES = ("cc10.0", "cc10.7")
#: the first row count of a pass at which the graph of a multiply (``fe.batch_invariant_matmul_fp8``) serves it, to
#: ``PASS_ROWS``: the in-projection's behind the last row count of the decode entry's row, and the out-projection's per
#: stack.  Each is where the graph was run and timed against what served the row before it; a row count below it keeps
#: that row -- the decode entry or the library's multiply -- or the chain
GRAPH_IN_FIRST = 33
GRAPH_OUT_FIRST = {"native": 64, "fe-entries": 64}


def _pass_row(key: str, how: str = "reference chain") -> ProviderRow:
    """A row of a prompt pass: the reference chain ``key`` in every stack, at up to ``PASS_ROWS`` rows."""
    return ProviderRow(*PASS_RANGE, key, EVERY, serves=f"up to {PASS_ROWS:,} rows", fallback=how, rows=(1, PASS_ROWS))


#: the widths ``cudnn.GatedAttentionBlockFwd`` serves an attention layer of a prompt pass at: the published model's.  A
#: checkpoint of the family with other widths keeps the layer on its reference chain
BLOCK_WIDTHS = (("hidden", 5120), ("attn_heads", 24), ("attn_kv_heads", 4), ("attn_head_dim", 256), ("rotary_dim", 64))


#: the form ``cudnn.GatedAttentionBlockFwd`` is called in, under the block's own names: token rows of several sequences
#: with their row starts, the attention cache a pool of pages of ``ATTENTION_PAGE`` positions read through a page table
#: (the block's EXTEND form), 8-bit projections around a bf16 attention (the constructor of the block's ``QuantSpec``)
BLOCK_FORM = (("thd", True), ("cu_seqlens", True), ("kv_source", "paged"), ("paged_kv_page_size", ATTENTION_PAGE), ("quant", "bf16_attention"))


def _block_row(sequences: int, tokens: int) -> ProviderRow:
    """A row of the attention layer of a prompt pass on ``cudnn.GatedAttentionBlockFwd``: its EXTEND form with 8-bit
    projections and bf16 attention, one call per attention layer over a chunk of ``2`` to ``tokens`` tokens of each of
    ``sequences`` sequences.  One row per sequence count the block has run at with these widths, on the classes of
    ``PASS_KERNEL_CLASSES``; every other shape stays on the reference chain below.  The block multiplies on the merged in-projection with its one
    scale (``one_scale``): a load whose merge rule keeps one scale per weight row stays on the chain too."""
    return ProviderRow(
        PASS_KERNEL_CLASSES,  # the block's own gate serves each of them at these widths and shapes
        (sequences, sequences),
        (2, tokens),
        "fe.gated_attention_block_extend",
        CHECKED_STACKS,
        serves=(
            f"{sequences} sequence{'s' if sequences > 1 else ''} x 2-{tokens:,} tokens, 24 heads of width 256 on 4 key / value heads, rotary width 64, "
            f"pages of {ATTENTION_PAGE}"
        ),
        band="attention_block_extend",
        form=BLOCK_FORM,
        rows=(2, PASS_ROWS),
        widths=BLOCK_WIDTHS,
        one_scale=("full_attention.qkv",),
    )


def _step_rows(
    block: str, last=None, first: int = 2, sequences=(1, None), tokens=(2, None), classes=PASS_KERNEL_CLASSES, keep=lambda row: True, beyond=None
) -> list[ProviderRow]:
    """The decode step's kernel rows of ``block`` as rows of a prompt pass, in the step's order: each is its row of
    ``PROVIDERS`` in key, stack, band, form, call sites and widths, so a pass calls the entry as the step does and is held
    to the step's band.  A fallback row of the step is no row of a pass: the chain of a pass is :func:`_pass_row`'s.

    What a row of a pass states for itself: the GPU ``classes`` it names at the rows of a pass (``PASS_KERNEL_CLASSES``:
    fewer than a row of the step that names ``cc10.x``, and each by its name), its ``sequences`` and
    ``tokens`` per sequence (the defaults: every pass, which has two tokens per sequence or more) and its rows.  Every row
    keeps ITS OWN range, from ``first`` and to ``PASS_ROWS`` at most -- a plan takes the first row that holds the run and
    does not ask the next one when that row's entry declines, so the rows of a block with one row per token tile must not
    overlap.  ``last``: the last row count of the row, where the entry serves another count of rows than its row of the
    step claims; only for a block with ONE kernel row.  ``keep``: which kernel rows of the step a pass takes.  No record
    of the step is one of a pass, and no row of a pass is gated on batch invariance.

    ``beyond``: a row count above the last kernel row's own, up to which a pass is served by ONE ROW MORE behind the
    step's -- that last row once more, in key, stack, band, form and widths, for the row counts above its own.  It is
    for an entry that runs more rows than its last row of the step claims on the form of that row and in one launch
    (the gate / up entry: a grid of its widest token tile); the row is the last of the list, its range starts one row
    above the step's last and overlaps none, what it serves says ``one launch``, and it is marked an interim row
    (``ProviderRow.interim``): the entry's form is not measured at those rows, so no time of a pass on it is a figure
    of record.

    ``ValueError`` for a wrong table: ``last`` where the block has not exactly one kernel row, a row that is left
    without a row count, and ``beyond`` at or below the last row count of the step's rows."""
    kept = [row for row in PROVIDERS[block] if not row.fallback and keep(row)]
    if last is not None and len(kept) != 1:
        raise ValueError(f"{block}: a last row count is for a block with exactly one kernel row, found {len(kept)}")
    spans = [(max(first, row.rows[0]), min(last or row.rows[1] or PASS_ROWS, PASS_ROWS)) for row in kept]
    lifted = len(kept) if beyond is not None else None  # the index of the one row more
    if beyond is not None:
        if not kept or beyond <= spans[-1][1]:
            raise ValueError(f"{block}: a row beyond the step's rows starts above their last row count, found {beyond:,}")
        kept, spans = [*kept, kept[-1]], [*spans, (spans[-1][1] + 1, min(beyond, PASS_ROWS))]
    few, most = sequences
    among = "" if (few, most) == (1, None) else f", sequences {few:,}" + ("" if most == few else " or more" if most is None else f"-{most:,}")
    rows = []
    for index, (row, (low, high)) in enumerate(zip(kept, spans)):
        if low > high:
            raise ValueError(f"{block}: the row of {row.key} ends at {high:,} rows and is left without a row count where a pass row starts at {low:,}")
        # as the step's rows say it: one row of several of an entry names the range of all of them, so a decline says what
        # the entry serves in a pass, not one range of it
        entry = [span for other, span in zip(kept, spans) if other.key == row.key]
        whole = f" of {min(start for start, _ in entry):,}-{max(end for _, end in entry):,}" if len(entry) > 1 else ""
        rows.append(
            replace(
                row,
                classes=tuple(classes),
                sequences=(few, most),
                tokens=tuple(tokens),
                rows=(low, high),
                serves=f"rows {low:,}-{high:,}{whole}{among}" + (", one launch" if index == lifted else ""),
                measured=(),
                batch_invariant=(),
                interim=index == lifted,
            )
        )
    return rows


#: the add + RMSNorm + quantise of a pass on the decode step's entry (``cudnn.AddNormQuantDecode``), in the step's six site forms
#: and the step's band: one launch per call at the rows of the pass.  The one lifted ceiling of the table: the step's row stops at
#: the rows of a step (1,024), the entry serves ``PASS_ROWS`` rows a launch, and the row is held at those rows by the GPU cells
#: of the pass rows.  It keeps the step's early release at every site.  Behind a norm of a pass the next launch is the first
#: of the block the wiring calls next -- the in-projection of a linear-attention layer, the block of an attention layer, the
#: gate / up multiply, the head's quantise -- and where that block is a reference chain it is a launch of PyTorch, which
#: carries no dependent-launch attribute and starts once this kernel has ended.  So does the kernel of the graph's row of the
#: in-projection (``_IN_PROJECTION_GRAPH_ROWS``, a pass of 33 rows or more), which states that it carries no such attribute
#: either.  Any other kernel row for one of those blocks has to
#: state, as the step's rows do for their pairs, that its kernel waits in front of its first read of what the norm wrote.
#: Four such rows stand here.  ``_IN_PROJECTION_PASS_ROWS`` below, in a pass of 2 to 32 rows: there the in-projection is no
#: chain but the step's own pair with this kernel, a dependent launch that waits for it right before it reads the 8-bit
#: operand.  The rows of the gated attention block (``attention.prompt``, one sequence and four): the first kernel of a
#: call is the block's multiply of the in-projection on that operand, a kernel of the package's matrix-multiply engine
#: which, where the engine launches it as a dependent launch, waits at the head of every role that reads or writes global
#: memory; what the adapter launches of PyTorch's in front of a call stands between the two where it runs.
#: ``_GATE_UP_PASS_ROWS`` and ``GATE_UP_INTERIM_ROW`` below, at every row count of a pass (above 64 rows the interim
#: row: the kernel of 33 to 64 rows over a grid of token tiles): the step's own pair with the norm in front of the MLP
#: -- the entry takes the 4-bit operand in its own layout, in one launch, and every role of its kernel waits in front
#: of its first read of the operand and of its scales and in front of every store; what it loads above a wait is its
#: own weight.
#: And ``_HEAD_QUANTIZE_PASS_ROWS`` below, at one sequence: the step's pair with the final norm -- the entry waits in
#: front of its first read of the row; the one load in front of that wait is the layer's constant scale
_NORM_PASS_ROWS = _step_rows("add_norm_quantize", last=PASS_ROWS)
#: the in-projection of a linear-attention layer in a pass of 2 to 32 rows: the decode step's row of the FP8 projection
#: entry, at the one call site a pass has (the attention layers' in-projection is inside ``attention.prompt``).  A pass
#: of more rows is the graph's row below: the entry's kernel of record is one token tile of 32 rows, and the step's row
#: of 33 to 64 sequences -- the entry's grid of token tiles -- is a decode step's and no row of a pass (``keep``: the
#: step's rows that end in front of the graph's first row count).  Launch order: the row keeps
#: the step's form -- a dependent of the norm in front, which it waits for right before it reads the 8-bit operand, and
#: an early release of its successor.  Behind it stands the first launch of ``linear_attention.prompt``: on every one of that
#: block's rows a launch of PyTorch's own (the conv of the reference chain over the split rows, or the copy of those rows in
#: front of the conv's entry), which carries no dependent-launch attribute and so starts when this kernel has ended -- the
#: release changes nothing there
_IN_PROJECTION_PASS_ROWS = _step_rows("projection.fp8.in", keep=lambda row: row.rows[1] < GRAPH_IN_FIRST)
#: the out-projection of a linear-attention layer in a pass: the library's 8-bit multiply of the decode step, at the
#: row counts of a pass in front of the graph's first (``native``).  The step's rows of the FP8 projection entry for a
#: verify step are not rows of a pass: no run picks them at these rows, so the other stacks keep the chain there.
#: Launch order: as the step's row says --
#: the library's kernel waits in front of its first load; in front of it stands the gated norm + quantise of the
#: recurrence, PyTorch's own launches
_OUT_PROJECTION_PASS_ROWS = _step_rows("projection.fp8.out", keep=lambda row: row.key == "flashinfer.bmm_fp8", last=GRAPH_OUT_FIRST["native"] - 1)


def _graph_row(site, stacks, first: int, widths) -> ProviderRow:
    """A row of a prompt pass on a graph the sample builds with cuDNN Frontend's public graph API
    (``fe.batch_invariant_matmul_fp8``: the multiply and the product of the two static scales under the numerical note
    ``BATCH_INVARIANT``), from ``first`` rows to ``PASS_ROWS``: ``site`` is the block's one call site of a pass with the
    weight's shape there, which the graph is built for with the rows of the pass.  The row names nothing else: the
    engine that serves the graph and its kernel are the package's own choice under the note.  The band is the decode
    entry's of the same multiply -- fp32 accumulation, one rounding to bf16 -- and the classes those of
    ``PASS_KERNEL_CLASSES``, on each of which the package's engine under the note serves the graph.
    The graph reads ONE scale per operand, so the row names the call site whose weight it multiplies on with that one
    scale (``one_scale``): a load whose merge rule keeps one scale per weight row is not the row's, and the chain behind
    it serves."""
    return ProviderRow(
        PASS_KERNEL_CLASSES,
        (1, None),
        (2, None),
        "fe.batch_invariant_matmul_fp8",
        stacks,
        serves=f"rows {first:,}-{PASS_ROWS:,}",
        band="bf16_rounding",
        rows=(first, PASS_ROWS),
        sites=(site,),
        widths=widths,
        one_scale=(site[0],),
    )


#: the in-projection of a linear-attention layer in a pass of more rows than the decode entry's row holds: the graph, on
#: the stored codes the decode entry reads.  Launch order: the graph's kernel carries no dependent-launch attribute; in
#: front of it stands the norm of the layer -- on its kernel row (``_NORM_PASS_ROWS``) a kernel that releases early, which
#: changes nothing for a launch without the attribute: it starts when that kernel has ended; on its chain PyTorch's own
#: launches -- and behind it the conv of
#: the recurrence's chain.  A call launches the kernels of the graph's engine and nothing else: the two scales it binds
#: are elements the session made before the pass, from the scales of the call site (``QwenDense.static_scales``)
_IN_PROJECTION_GRAPH_ROWS = [
    _graph_row(PROJECTION_SITES[0], CHECKED_STACKS, GRAPH_IN_FIRST, (("hidden", 5120), ("la_key_heads", 16), ("la_value_heads", 48), ("la_head_dim", 128)))
]
#: the out-projection of a linear-attention layer in a pass on the graph, from the first row count of each stack
#: (``GRAPH_OUT_FIRST``); below it the stack's row of the step or the chain serves.  Launch order and the elements of
#: the two scales: as the row above
_OUT_PROJECTION_GRAPH_ROWS = [
    _graph_row(
        OUT_PROJECTION_SITES[0],
        tuple(stack for stack, at in GRAPH_OUT_FIRST.items() if at == first),  # the stacks that start at one row count share a row
        first,
        (("hidden", 5120), ("la_value_heads", 48), ("la_head_dim", 128)),
    )
    for first in dict.fromkeys(GRAPH_OUT_FIRST.values())
]
#: the MLP of a pass on the decode step's rows.  The gate / up entry serves a pass whose rows are one token tile at most
#: on its four rows of the step, each with its own range and token tile, from two rows.  The down multiply is the
#: library's at every row count of a pass (stack ``native``), on the 4-bit operand the entry hands it in the kernel's
#: layout or the chain row by row.  Launch order: the entry signals early and the library's kernel waits in front of
#: its first load, the decode step's pair.  In front of the entry stands the norm of the MLP: on its kernel row
#: (``_NORM_PASS_ROWS``) the step's pair, in which the entry waits for the norm's kernel in front of its first read of
#: the operand; on its chain launches of PyTorch's, which carry no attribute.  Behind the down multiply stands the norm
#: of the next layer or the final norm: on its kernel row a dependent launch that waits in front of its first read of
#: the rows, on its chain a launch of PyTorch's.
#:
#: ``GATE_UP_INTERIM_ROW`` -- INTERIM.  Above ``GATE_UP_TILES[-1][1]`` rows, up to ``PASS_ROWS``, a pass runs the same
#: entry in ONE launch: the entry's own grid of 64-token tiles, on the form of the step's last row -- nothing of the
#: form, the band, the twin or the stored layout of the weight is another one, and every row count of a pass is on
#: exactly one row.  It is the decode step's kernel at the rows of a pass and no kernel written for them: its grid
#: reads the whole weight once per token tile, and the entry states that its form is measured for 64 rows and for no
#: more.  The row is here so that a long pass does not run the block on its reference chain until a kernel written
#: for the rows of a pass exists; THAT KERNEL'S ROW REPLACES THIS ONE: a change of this one name in
#: ``PROMPT_PROVIDERS`` (and no ``beyond`` below), with the four rows of the step and the chain as they are.  Until
#: then the row says of itself that it is an interim (``ProviderRow.interim``), and a run that has a pass on it says
#: that its time to first token is no figure of record (``loop.pass_interim``, ``perf.PASS_INTERIM_ROWS``).  Launch
#: order at these rows: as below 65 -- it is the same compiled kernel, a dependent launch that waits in front of its
#: first read of the operand, behind the norm's kernel row as behind its chain, and signals early; the library's
#: multiply behind it waits in front of its first load (``native``), a chain behind it is PyTorch's launches, which
#: start when the kernel has ended (``fe-entries``)
*_GATE_UP_PASS_ROWS, GATE_UP_INTERIM_ROW = _step_rows("mlp.gate_up", beyond=PASS_ROWS)
_DOWN_PASS_ROWS = _step_rows("mlp.down")
#: the head of a pass on the decode step's rows.  A plan of a pass resolves the head at one row per sequence, the rows it
#: is called with (``model.PromptPass.tokens_of``).  The quantise entry reads one block of memory and makes no copy: the
#: last row of ONE sequence is that, the last rows of several sequences are a strided view of the final-norm rows -- so
#: its row names one sequence, and the chain serves two or more.  The head multiply is the library's at every sequence
#: count of a pass (stack ``native``), on the codes of the entry or of the chain.  Launch order: the decode step's own
#: (the quantise entry releases early behind the final norm's chain or entry; the library's kernel waits)
_HEAD_QUANTIZE_PASS_ROWS = _step_rows("output_head.quantize", first=1, sequences=(1, 1), tokens=(1, None))
_HEAD_PASS_ROWS = _step_rows("output_head", first=1, last=PASS_ROWS // ATTENTION_PAGE, tokens=(1, None))

#: the blocks of one prompt pass, in the order a pass over the published layers first calls them.  Every block has a row that serves every stack and every
#: GPU class: a reference chain, named as one in the table a run prints.  The two blocks a pass has and a step has not
#: run the step's chains token by token at the step's own shapes, so what a pass leaves on the reference stack is what
#: its tokens leave as decode steps, byte for byte.  A row above a chain is a kernel row: it comes with its band, its
#: twin and its lines in the checks of a pass (``tie_out.prompt_checks``)
PROMPT_PROVIDERS = {
    "embedding": [ProviderRow(*ANY, "torch.index_select", EVERY, serves="any")],
    "add_norm_quantize": [*_NORM_PASS_ROWS, _pass_row("torch_ref.add_norm_quantize")],
    "projection.fp8.in": [*_IN_PROJECTION_PASS_ROWS, *_IN_PROJECTION_GRAPH_ROWS, _pass_row("torch_ref.linear")],
    "linear_attention.prompt": [
        # the row below with its fourth part on cuDNN Frontend as well: the beta / alpha projection is one call of a bf16 multiply this
        # sample builds with the public graph API under the numerical note ``BATCH_INVARIANT`` (``fe_graph.MatmulBf16Graph``), and the
        # recurrence reads the queries, keys and values as columns of the conv's rows where they stand.  The class is the one that
        # multiply has run on in a pass; the widths are the row's below and the hidden width, which with the value heads is the shape
        # of the multiply's weight (96 x 5,120).  The first row: the default of a pass where it serves.  Where it does not -- another
        # class, another width -- the row below serves the pass with the chain's function, and the table a run prints names that row
        ProviderRow(
            ("cc10.0",),  # the class the bf16 multiply of the gate values has run on in a pass
            (1, None),
            (2, None),
            "fe.gated_delta_net+fe.causal_conv1d+fe.gated_norm_quant_prefill+fe.batch_invariant_matmul_bf16",
            PROVIDER_STACKS,
            serves=f"2 to {PASS_ROWS:,} rows, two tokens per sequence or more",
            band="gdn_prompt_entries",
            rows=(2, PASS_ROWS),
            widths=(("hidden", 5120), ("la_key_heads", 16), ("la_value_heads", 48), ("la_head_dim", 128), ("la_conv_width", 4)),
        ),
        # a linear-attention layer of a whole pass on entries of cuDNN Frontend, one call each for the pass: the causal conv with its
        # history (``cudnn.ops.causal_conv1d``), the recurrence (the public gated delta-rule operation in its default form: the
        # row names no field, so the operation's own ranking serves the call and a later default of it reaches the sample with no
        # change here; ``PLAN`` is the one field a row may name, the operation's ``plan_name``) and the gated norm + quantise
        # (``cudnn.GatedNormQuantPrefill``).  The beta / alpha projection has no entry and stays the chain's function, one call
        # for the pass.  The head counts and the conv width are the published model's.  Below the row above: reached where
        # that row does not serve, or by an override of the block
        ProviderRow(
            PASS_KERNEL_CLASSES,  # each by its name: the operation's own range is wider, and so are the conv's and the gated norm's
            (1, None),
            (2, None),
            "fe.gated_delta_net+fe.causal_conv1d+fe.gated_norm_quant_prefill+torch_ref.gdn_gates",
            PROVIDER_STACKS,
            serves=f"2 to {PASS_ROWS:,} rows, two tokens per sequence or more, where the row above does not serve",
            band="gdn_prompt_entries",
            rows=(2, PASS_ROWS),
            widths=(("la_key_heads", 16), ("la_value_heads", 48), ("la_head_dim", 128), ("la_conv_width", 4)),
        ),
        # the recurrence alone in that ONE call of the operation, between the reference chain's conv, beta / alpha projection
        # and gated norm + quantise.  Below the row above: a plan takes the first row that serves, so this one is reached
        # where the row above does not serve (another conv width) or by an override of the block
        ProviderRow(
            PASS_KERNEL_CLASSES,
            (1, None),
            (2, None),
            "fe.gated_delta_net+torch_ref.gdn_chains",
            PROVIDER_STACKS,
            serves=f"2 to {PASS_ROWS:,} rows, two tokens per sequence or more, where the row above does not serve",
            band="gdn_prompt_op",
            rows=(2, PASS_ROWS),
            widths=(("la_key_heads", 16), ("la_value_heads", 48), ("la_head_dim", 128)),
        ),
        _pass_row("torch_ref.gdn_prompt", "reference chain, the decode step's token by token"),
    ],
    "projection.fp8.out": [*_OUT_PROJECTION_PASS_ROWS, *_OUT_PROJECTION_GRAPH_ROWS, _pass_row("torch_ref.linear")],
    "mlp.gate_up": [*_GATE_UP_PASS_ROWS, GATE_UP_INTERIM_ROW, _pass_row("torch_ref.linear+torch_ref.silu_mul_quantize")],
    "mlp.down": [*_DOWN_PASS_ROWS, _pass_row("torch_ref.linear")],
    # the layer in one call of the block where it has run: a full chunk at one sequence and at four.  The block writes the
    # chunk's keys and values into the pool of pages the decode step's preparation and attention read next, and multiplies
    # the in-projection in its own band order: the adapter asks the load for that (``Block.stored_operands``)
    "attention.prompt": [
        _block_row(1, PASS_ROWS),
        _block_row(4, PASS_ROWS // 4),
        _pass_row("torch_ref.attention_prompt", "reference chain, its preparation and core token by token"),
    ],
    "output_head.quantize": [*_HEAD_QUANTIZE_PASS_ROWS, _pass_row("torch_ref.quantize")],
    "output_head": [*_HEAD_PASS_ROWS, _pass_row("torch_ref.linear")],
    "token_choice": [ProviderRow(*ANY, "torch.argmax", EVERY, serves="any")],
}

#: the rows of the drafter's call behind a prompt pass at most: those of the largest pass but the last of its one sequence
DRAFT_WRITE_ROWS = PASS_ROWS - 1
_UP_TO_WRITE_ROWS = f"up to {DRAFT_WRITE_ROWS:,} rows"


def _write_row(key: str) -> ProviderRow:
    """A row of the drafter's call behind a prompt pass: the reference chain ``key`` in every stack, at up to ``DRAFT_WRITE_ROWS`` rows."""
    return ProviderRow(*PASS_RANGE, key, EVERY, serves=_UP_TO_WRITE_ROWS, fallback="reference chain", rows=(1, DRAFT_WRITE_ROWS))


#: the blocks of the drafter's call behind a prompt pass (``wiring.draft_write``: the calls of a draft pass up to its cache
#: write), in the order of the call and under the names they have in a pass.  The call runs once behind a pass, at the
#: rows of the part but the last of every sequence -- 1 to ``DRAFT_WRITE_ROWS`` -- where a pass of the drafter runs at
#: the row counts of a step: a row of ``DRAFTER_PROVIDERS`` says nothing of this call, and a row here nothing of a pass.
#: Every block is its reference chain, in every stack and on every GPU class, named as one in the table a run prints;
#: the lookup is PyTorch's own launch, which is no chain and names no fallback.  The chains are those of a pass and give
#: the same bytes at any row count, so the call leaves in the drafter's cache what one pass per position leaves.  A
#: row above a chain would be a kernel row: it comes with its band, its twin and its lines in the comparison of the
#: two routes (``tie_out.drafted_prompt_checks``)
DRAFT_WRITE_PROVIDERS = {
    "draft.embedding": [ProviderRow(*PASS_RANGE, "torch.index_select", EVERY, serves=_UP_TO_WRITE_ROWS, rows=(1, DRAFT_WRITE_ROWS))],
    "draft.pre_fc_norm": [_write_row("torch_ref.pre_fc_norm_quantize")],
    "draft.projection": [_write_row("torch_ref.linear")],
    "draft.norm_quantize": [_write_row("torch_ref.add_norm_quantize")],
    "draft.attention.prepare": [_write_row("torch_ref.attention_prepare")],
}

REGIMES = [
    Regime(
        ("any",),
        (1, None),
        "launch-bound",
        "a step is one launch or more per block, issued from Python or replayed as one recorded sequence; no byte-bound form is "
        "declared, and the sequence count at which one would win is not measured on any class",
    ),
]

#: how each block is named in text
BLOCK_TITLES = {
    "embedding": "token embedding lookup",
    "add_norm_quantize": "residual add + RMSNorm + quantise",
    "projection.fp8.in": "8-bit in-projection (linear attention QKVZ / attention QKV)",
    "linear_attention.step": "linear-attention step",
    "projection.fp8.out": "8-bit out-projection",
    "mlp.gate_up": "MLP gate / up + SiLU x up + quantise",
    "mlp.down": "MLP down",
    "attention.prepare": "attention preparation",
    "attention.core": "attention core",
    "attention.gate_quantize": "gate + quantise",
    "output_head.quantize": "4-bit quantise of the output head's operand",
    "output_head": "output head",
    "token_choice": "token choice",
}

#: how each block of the drafter's pass is named in text (``BLOCK_TITLES`` stays the model's)
DRAFTER_BLOCK_TITLES = {
    "draft.embedding": "token embedding lookup",
    "draft.pre_fc_norm": "RMSNorm of the embedding rows and of the hidden rows + one quantisation per row over both",
    "draft.projection": "8-bit multiply, a scale per weight row and per row of the step",
    "draft.norm_quantize": "(residual add +) RMSNorm + quantise per row",
    "draft.attention.prepare": "attention preparation",
    "draft.attention.core": "attention core",
    "draft.gate_quantize": "gate + quantise per row",
    "draft.silu_mul": "SiLU x up",
    "draft.activation_quantize": "quantise per row",
    "draft.final_norm": "residual add + RMSNorm",
    "draft.head.quantize": "4-bit quantisation of the head's operand",
    "draft.head": "output head over the listed rows",
    "draft.token_choice": "token choice over the listed rows",
}

#: how each block of a prompt pass is named in text: the step's titles for the step's blocks, as far as they hold in a
#: pass (its in- and out-projection calls are those of the linear-attention layers alone)
PROMPT_BLOCK_TITLES = {
    "embedding": BLOCK_TITLES["embedding"],
    "add_norm_quantize": BLOCK_TITLES["add_norm_quantize"],
    "projection.fp8.in": "8-bit in-projection (linear attention QKVZ)",
    "linear_attention.prompt": "linear-attention layer over the tokens of a pass",
    "projection.fp8.out": "8-bit out-projection (linear attention)",
    "mlp.gate_up": BLOCK_TITLES["mlp.gate_up"],
    "mlp.down": BLOCK_TITLES["mlp.down"],
    "attention.prompt": "attention layer over the tokens of a pass: in-projection, preparation, core, gate + quantise, out-projection",
    "output_head.quantize": BLOCK_TITLES["output_head.quantize"],
    "output_head": BLOCK_TITLES["output_head"],
    "token_choice": BLOCK_TITLES["token_choice"],
}

#: device memory the first launch of the fused linear-attention step reserves outside PyTorch's allocator, per GPU class: an
#: allowance for the memory sentence of the plan, which is printed before anything is launched.  The run then measures the
#: launch and prints what it took (this sample on one compute capability 12.0 GPU: 3,124 MiB at the first form, none after)
FIRST_LAUNCH_RESERVE = {"cc12.x": 3 * GIB}


#: the logits band of the token check, declared here and not taken from a run: the logits of the provider stack and of the
#: reference stack, each run end to end on its own state, may differ by this many bf16 units of the run's largest reference
#: logit.  It is declared for the reduced seeded model (measured by this sample: 1.0 unit with two layers, 1.2 with four, 1.4
#: with eight); a real checkpoint declares its own
LOGITS_BAND_UNITS = 4.0
#: the deepest reduced seeded model for which that band is a gate: the layer count it is validated at.  The distance of two
#: correct stacks grows with the depth -- every layer's quantisers carry the rounding of the layers in front on -- and the
#: band is held only as deep as correct stacks were measured inside it.  Measured by this sample on compute capability 10.0
#: (the GB200 class), functional runs, one sequence, against the fp64-accumulated reference.  With 8 layers the largest
#: reading is 2.57 units: behind a prompt pass on its kernel rows 2.57 with a prompt of 16 tokens and 2.41 with one of 1,024;
#: the same tokens through decode steps, at the largest step, 1.30 and 1.50 for a provider stack and 1.05 and 1.38 for the
#: reference stack with IEEE fp32 accumulation (4 layers: 0.89 behind the pass, 1.05 and 1.00 over the 16 steps).  With 16
#: layers the short runs were inside the band as well, 3.50 units at most (a provider stack's 16 decode steps), but a run of 1,024 decode steps of the provider
#: stack read 4.28 units against the band of 4, every greedy token equal, and the fp32-accumulated reference 4.00: the band
#: would fail a correct run of that length, so 16 layers are reported, not gated.  With 32 layers the provider stack's
#: decode steps were 4.40 units away over 16 steps, and with 48 and 64 layers all three readings of the 16-token prompt
#: were outside the band (5.03 to 6.11 units), every greedy token equal.  Above this depth the number stays what it is and
#: is not held: a line of the token check prints the distance as REPORTED beside the band, and keeps its gate on the greedy
#: tokens (``tie_out.logits_band``, ``tie_out.token_check``)
LOGITS_BAND_VALIDATED_LAYERS = 8
#: the logits band for a checkpoint read from local disk (the published depth, trained weights): none.  The token line of
#: such a run is REPORTED and gated on finite logits only (``tie_out.token_check`` with ``band_units=None``).
#: The model quantises its MLP inputs to 4 bits per element and its projection inputs to 8, so a difference of one bf16
#: rounding in a multiply becomes a different code in the next quantiser, 64 layers deep.  Measured by this sample on the
#: published 27B-class checkpoint: two REFERENCE stacks that differ only in their accumulation precision (fp64 against IEEE
#: fp32) were up to 52 units (13.0 logits) apart over 80 steps and chose another greedy token at 13 of them; the provider
#: stack was up to 54 units (13.5 logits) from the fp64 reference over the same steps.  In three 16-step windows of the
#: kind a run checks, the provider stack was 8.7 to 10.3 logits from the reference and a second reference 7.5 to 11.4.
#: No band separates a correct stack from a failed one here.  In bf16 units of the largest logit a band is 8, 16 or 32
#: logits wide by that logit's binade, and the distance of two correct stacks does not follow the binade: 128 units --
#: beyond which a stack that returns zeros passes -- are 8 logits where a window's largest logit is below 16, less than
#: two correct stacks were apart.  And a greedy token is decidable only where its margin exceeds twice the band, which no
#: step of those runs reached.  What verifies a provider on a checkpoint is the per-block check, teacher-forced; the run
#: prints the distance, the count of equal greedy tokens and the same for a second reference, to be read side by side
CHECKPOINT_LOGITS_BAND_UNITS = None


def readme_table(
    calls: dict, stack: str = "fe-cublas", cc=(10, 0), table=None, titles=None, per: str = "step (64 layers)", tokens: int = 1, tokens_of=None
) -> str:
    """The block table of the family README (markdown) for ``stack`` on compute capability ``cc``, with ``calls`` per step of
    the full model: per block the first row of the stack that serves the class in a step of one token per sequence -- the
    decode step -- with the form its entry is called in.  ``table`` and ``titles`` name another provider table of the
    family and its block titles (the drafter's: ``DRAFTER_PROVIDERS``, ``DRAFTER_BLOCK_TITLES``), and ``per`` what its
    calls are counted over (``"pass"``).  ``tokens``: the tokens per sequence of the call the table is of, where it is
    not a decode step -- a prompt pass of one sequence of that many (a row is of the table where its tokens range holds
    them and it serves a pass of those rows: a block with one row per range of row counts shows the row of that pass).
    ``tokens_of``: the model's own count of the tokens a block is called with in such a pass (``PromptPass.tokens_of``:
    the head of a pass runs on one row per sequence, whatever the rows of the pass), so that the table shows for every
    block the row a plan of that pass selects; without it every block is asked at ``tokens``."""
    from ..providers import ENTRY_NAMES

    table, titles = PROVIDERS if table is None else table, BLOCK_TITLES if titles is None else titles
    lines = [f"| block | calls per {per} | provider key | entry [form] |", "|---|---|---|---|"]
    for block, rows in table.items():
        at = tokens_of(block, tokens) if tokens_of is not None else tokens  # the head of a pass: one row per sequence
        of_call = [r for r in rows if stack in r.stacks and r.serves_class(cc) and r.tokens[0] <= at and (r.tokens[1] is None or at <= r.tokens[1])]
        row = next(r for r in of_call if tokens == 1 or r.serves_run(1, at))
        # a row with several call sites names how many forms it is called in; one with a single site, that site's form
        one_site = len(row.served) == 1
        forms = f" + one of {len(row.served)} forms, by call site" if row.sites and not one_site else ""
        form = row.site_form(row.served[0]) if one_site else row.form
        entry = ENTRY_NAMES[row.key] + form_text(form) + forms + (f", fallback: {row.fallback}" if row.fallback else "")
        lines.append(f"| {titles[block]} | {calls[block]} | `{row.key}` | {entry} |")
    return "\n".join(lines)


def readme_draft_sites() -> str:
    """The call-site table of the drafter in the family README (markdown): the five sites of its multiply with the shape
    of the weight there at the published widths, and the two of its norm + quantise with whether the call adds the
    branch to the residual stream."""
    lines = ["| block | call site | what differs there |", "|---|---|---|"]
    for site, fields in DRAFT_PROJECTION_SITES:
        shape = dict(fields)
        lines.append(f"| {DRAFTER_BLOCK_TITLES['draft.projection']} | `{site}` | weight {shape['OUT_FEATURES']} x {shape['IN_FEATURES']} |")
    for site, fields in DRAFT_NORM_SITES:
        added = "the branch is added to the residual stream first" if dict(fields)["ADD"] else "no add: its rows are the residual stream"
        lines.append(f"| {DRAFTER_BLOCK_TITLES['draft.norm_quantize']} | `{site}` | {added} |")
    return "\n".join(lines)


def readme_sites(model, stack: str = "native", cc=(10, 0)) -> str:
    """The call-site table of the family README (markdown): for every row of ``stack`` on ``cc`` that names call sites in a
    step of one token per sequence, the form of each site and how many calls of a step of ``model`` are made there."""
    from collections import Counter

    calls = Counter(zip((block for block, _ in model.wiring()), model.sites()))
    lines = ["| block | call site | calls per step (64 layers) | form of the entry there |", "|---|---|---|---|"]
    for block, rows in PROVIDERS.items():
        row = next(r for r in rows if stack in r.stacks and r.serves_class(cc) and r.tokens[0] <= 1)
        for site, fields in row.sites:
            if fields is None:  # a call site the row hands on to the next row: no form of this row there
                continue
            lines.append(f"| {BLOCK_TITLES[block]} | `{site}` | {calls[(block, site)]} | {form_text(fields).strip()} |")
    return "\n".join(lines)


def readme_regimes() -> str:
    lines = ["| GPU classes | sequences | regime | note |", "|---|---|---|---|"]
    for r in REGIMES:
        upper = "and more" if r.sequences[1] is None else f"to {r.sequences[1]}"
        lines.append(f"| {', '.join(r.classes)} | {r.sequences[0]} {upper} | {r.name} | {r.note} |")
    return "\n".join(lines)
