# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The checks of a sample run against the plain-PyTorch reference.

Four checks, run after the timed loop on the ids the loop produced:

1. **replay** -- the same inputs from a fresh state (new allocations) give byte-identical ids and logits.
2. **blocks** -- teacher-forced: every provider block that is not the reference chain itself is compared, call by call, with
   the reference block on the SAME operands and the same state, so an error cannot accumulate and a wiring error is told apart
   from rounding.  The band of a block is named in its provider row (``BANDS``) and is never widened here.  Every band is
   judged element by element and asks for finite values first: a NaN is a failure of the block that produced it, never a tie.
   A run in which no block is a provider's (every judged block selected onto its reference row) has nothing to judge: the
   line is then REPORTED, ``Checks.judged`` is 0, and a sample does not print ``PASS`` for it.
3. **tokens** -- end to end: the reference stack runs the same inputs with its own state.  The largest distance between the
   logits of the two stacks must be finite and inside the logits band, which the family declares beforehand in bf16 units of
   the run's largest reference logit (``logits_band_units``); and the greedy token must equal the reference's at every step
   whose reference margin (largest minus second largest logit) exceeds ``LOGITS_FACTOR`` times that band.  Steps below it are
   counted and printed as near-ties; they are not failures and not hidden.  The band is declared, not taken from the run: a
   band that follows the run's own distance can never fail.  The check cannot be sharper than the two stacks are close: a
   chain of 8-bit and 4-bit quantisers turns a one-unit rounding difference into different codes, so the logits of two
   correct stacks differ by more than one rounding, and the block check above is what verifies each provider.  Where a
   family can declare no band for a model -- none that passes two correct stacks and fails a wrong one -- it declares
   ``None``: the line is then REPORTED, prints the distance and the count of equal tokens, and fails only on a logit that
   is not finite.  A line that cannot fail on a finite value is not printed as PASS.  A band is a gate as deep as the
   family validated it (``logits_band``): for a deeper model the distance is printed beside the band and held to nothing,
   the line is REPORTED where it holds, and it still fails on a logit that is not finite and on a token that differs from
   the reference's at a step the band's margin decides.  The number is never widened for depth.
4. **batch invariance** -- with more than one sequence, every block is run again on ONE sequence alone, on the same operands
   and state; the bytes of that sequence must be equal.  The sequence that runs alone rotates with the step (step ``t``:
   sequence ``t`` modulo the count), so every row of the batch is covered at no extra launch.  A gate for a block whose
   provider row lists the GPU class under ``batch_invariant``; a printed fact for the rest.

A block whose calls several provider rows serve by call site (``blocks.BySite``) is judged per call site, under ``<block>
at <call site>``: each part against its own twin, in its own row's band, with its own row's batch-invariance statement.

A fifth check, asked for by the run (``run_checks(..., kernels=True)``; a sample's ``--check-kernels``), is not against the
reference but against the plan: **kernels** -- every launch of the traced steps is held against the census entries of the
blocks (``model_samples.census``: the form on the objects, attribution, count, order, launch record, copies).  It reads what
the traced pass kept (``Session.traced``).  Where the profiler's records cannot be had it is neither PASS nor FAIL: the line
says ``NOT OBSERVED`` with the reason, ``Checks.unobserved`` carries it, and a sample then ends in ``RAN``, never in ``PASS``.

**Where the reference's weights come from.**  The reference blocks multiply bf16 copies of the weights' code values.  A
run keeps such a copy of every weight that a block of its plans reads as one; a weight that every plan multiplies on its
stored format has none (``Session.uncopied_weights``).  For those the checks make the copy themselves, for one call
at a time, and drop it after the call (``weights.OnDemand``): in the teacher-forced pass for the twin's call, and in
the reference stack's own passes for every call (``Session(on_demand=...)``).  Such a copy is made from the stored
bytes as they are at the call: bit for bit the copy a load would have kept as long as no block has written into its
weight, and then no check line depends on which of the two a run has.  A block that did write would move its own
reference with it and pass its band, so that condition is itself a check, **stored weights**: the loader takes a
checksum of every weight it keeps on its stored format alone, and the checks take it again before their first pass and
after their last.  A weight whose stored bytes are no longer those of the load fails the run, named by block and layer,
whatever the block lines say.  What the copies cost is printed under the checks (``on demand``: how many copies, the
largest, their bytes in all, the seconds), and the largest one is part of the run's memory sentence.  A run that keeps
every weight as a copy prints neither line.

**A session whose step feeds several tokens per sequence** (the verify step; ``Session(tokens=T)``) is checked by the same
five checks on its own steps: the rows of a step are sequences x T, the reference stack runs the same verify steps, the
reference of the fused verify block is T reference decode steps, each started from the state the kernel left for the
token before it -- so its line says, token by token, that the state the kernel wrote is one decode step on from the state
it wrote before, in the band of the decode step and with that band's meaning (a rounding on the other side of a midpoint
is seen at its token, once; a cell is one value head of one sequence over the tokens of its steps) -- and the one
sequence that runs alone runs with its T rows.  Where an entry itself states that one sequence alone is not byte-equal to the sequence among several
(``Block.batch_note``), the batch line carries that statement and gates nothing on the block.  ``verify_checks`` then holds
such a session against the decode steps of a second session on the same weights: the same token stream through verify
steps that keep every possible number of tokens once, the greedy tokens of both, and after every step the state the
verify run stands on against the state of the decode steps of the kept tokens.

**A session that feeds its prompt through decode steps and verifies behind it** (``Session(draft_tokens=k)``) has two
kinds of step on one state.  Its own checks replay the whole recorded run from a zero state -- the prompt's decode steps
under the block check of the decode plan, the verify steps under the block check of the verify plan -- and print
``blocks`` and ``batch invariance`` once per kind of step.  ``speculative_checks`` holds such a run against decode steps of
the same tokens: beside the tokens and the kept state, three lines that no rounding can fail -- the position (an
integer), the prompt (what every layer stands on behind it, byte for byte: both runs made the same decode steps) and the
rejected rows (a second replay with other tokens behind the kept ones leaves every kept row as it was) -- and ``bytes``,
gated where a verify step is that many decode steps of one chain (the reference stack) and REPORTED elsewhere.  A
comparison of greedy tokens alone does not see a position that is off by one or a kept row that read a rejected token
where a model's token does not follow its state; those three lines are there for that.  For a session with a drafter
the comparison also writes the drafter's passes out a second time from books of its own, at the row counts the session
launches them at, and holds
the session's passes to them: ``drafter cache`` and ``draft proposals`` -- what a step hands its passes, not the
arithmetic of a block, which both runs share.

**A session with a drafter that feeds its prompt in prompt passes** (``Session(draft_tokens=k, drafter=,
prefill="prompt-pass")``) fills the drafter's cache of a part by ONE call of the drafter behind the pass, where the
default route makes one pass of the drafter per prompt token.  ``drafted_prompt_checks`` holds such a session against a
session of the same draft tokens and drafter on the default route: the same prompt, then the same steps of speculative
decoding.  Behind the prompt the model's state, the last rows, the first new token and the drafter's cache -- every
position in front of the last prompt position byte for byte, every position from there on against the zeros of a reset
cache --, and of every step the window, the greedy ids, the kept count and the drafter's proposals, then the drafter's
cache at the end.  The two runs call the drafter by two functions of the wiring (the six calls up to the cache write
over the rows of a part, the body of a pass at one row), so the lines hold the call behind a pass to the passes it
stands for.  With a second session on the route on its other side, built for fewer rows a pass, the same lines hold a
larger pass and its one call to smaller passes with theirs.  The checks above feed the prompt of such a session by its
route on both of their sides -- the parts it recorded, the drafter's rows written out a second time at the launch
shapes of the route -- and so hold no call behind a pass against passes behind decode steps: ``draft_pass_checks``
does, for the verdict of a run, with a session on the default route that it builds on the run's load.

Bands: ``bf16_rounding`` / ``bf16_unit`` = every element finite and within one bf16 unit of the reference, the unit taken at
the larger magnitude and not below 2**-8 of the tensor's largest value (a multiply that rounds its unscaled sum to bf16 and the
scaled result again differs from the once-rounded reference by one unit on a share of its elements); ``bf16_rounding_row`` =
the same, row by row of the step -- the unit not below 2**-8 of the ROW's largest value: the band of a multiply whose operand
carries a scale per row, so that every row is judged as a call of its own and a row far below another one of its call is not
judged by that one's size; ``gdn_step`` = see below;
``gate_fp8`` = see below; ``add_norm_quant`` = see below; ``swiglu_fp4`` = see below; ``attention_prepare`` = see below;
``row_quantize_fp4`` = see below; ``same`` = the provider is the reference chain, nothing to compare.
``attention_bf16_weights`` = see below: the bound of a stated model, for a library kernel that documents no contract.

**What a provider block is compared with.**  The reference block of the same name -- unless the provider's kernel rounds at
other points than the reference chain: then the block names its twin (``Block.twin``), a reference block written at the
kernel's rounding points, and is compared with that.  The reference is matched to the kernel's documented arithmetic; a
band is never widened to cover a chain that rounds elsewhere.  **A band is judged per output**: it names the outputs it
applies to and what it needs of the twin; an output it does not name is compared by its dtype (bf16: within one bf16
unit; anything else: bytes), and state a call updates is compared byte for byte unless the band has a rule for it.

**The one exception to a twin at the kernel's rounding points** is a library kernel that documents no numerics contract
and whose rounding points are not established: its twin is the reference chain itself, which also keeps the operand
terms of a bound, and its band is that bound -- derived from a stated model of the kernel's arithmetic, declared with
that model before any run of the row, and never taken from a measured distance (``attention_bf16_weights`` below).

``gate_fp8``, the band of the attention gate + quantise entry, is that entry's documented numerics contract, not a share.
Its kernel forms the gated value as the quotient ``attn / (1 + exp(-gate))`` in fp32, rounds it once to bf16 and once to an
8-bit code.  The twin forms the same quotient in the reference's accumulation precision and keeps the two bf16 values
around it.  The band: every byte is the code of one of those two bf16 values, and the code of the nearest one wherever the
quotient is more than 2.5 fp32 units from their midpoint; every value finite.  Inside that margin the fp32 quotient may
fall on the other side of the midpoint, which is the kernel's own arithmetic; the line prints how many bytes did.

``add_norm_quant``, the band of the add + RMSNorm + quantise entry, is that entry's documented numerics contract too
(``docs/operations/normalizations/add_norm_quant_decode.md``).  Its kernel normalises in fp32, rounds the normed value
once to bf16 and forms its codes from that bf16 value; the twin evaluates the same value in fp64 and keeps the two bf16
values around it.  Per output of a call, whatever the form of its call site writes:

* the residual stream: byte for byte ``bf16(fp32(branch) + fp32(residual))``;
* the normed rows: every element one of the two bf16 values around the normalised value, and the nearest one wherever
  that value is more than 20 fp32 units from their midpoint (the entry's page: its fp32 value is within 20 x 2**-24 of
  the fp64 one);
* 8-bit codes: where the form also writes the normed rows, byte for byte the static quantisation of THOSE rows; where
  it writes codes alone, every byte the code of one of the two bf16 values, the nearest one's beyond the margin;
* 4-bit codes: every block scale ``e4m3(global * (largest * fp32(1/6)))`` of a block maximum the two bf16 values admit;
  and, under the block scale the kernel stored, every code inside the bracket of its two approximate reciprocals
  around the code of an admitted bf16 value (``torch_ref.nvfp4_code_bracket``: two adjacent codes at most).

Every value finite.  The line prints how many elements took the other bf16 value, and how many codes are not the ones
of the nearest value; anything outside these sets is a failure, never a share.

``row_quantize_fp4``, the band of the 4-bit row quantise entry, is that entry's documented numerics contract
(``docs/operations/block_scaling/row_quantize_fp4_decode.md``).  Its kernel scales a block of sixteen by ``fp32(1 / 6)`` of
its largest magnitude under the global scale, rounds that once to E4M3, and encodes every element through two approximate
reciprocals; the twin writes the block-scale byte of that rule and keeps, per element, the two adjacent codes the
reciprocals' bound admits under it (``torch_ref.nvfp4_code_bracket``).  Per call:

* every block-scale byte is the twin's byte;
* every code is one of the two codes of its element's bracket, under the twin's block scale.

Every block scale finite.  The line prints how many block scales and codes were judged and how many codes are the second
code of their bracket (printed, not gated); anything else is outside and a failure, never a share.  Where the bracket
holds one code the judge is byte for byte.  One thing this band cannot see: at an exact rounding tie the
bracket holds the two codes around the midpoint, also where the scale and the block scale are powers of two and the
page states the even code: there the band takes either, and the tie rule is the entry's own suite's to hold.

``swiglu_fp4``, the band of the fused 4-bit gate / up entry, is that entry's documented numerics contract as well
(``docs/operations/gemm_fusions/swiglu_fp4_decode.md``), and it is an interval, not a bracket.  The kernel accumulates the
gate and the up product in fp32 over the whole input width, rounds each once to bf16, forms ``silu(gate) * up`` with an
approximate exponential and division, rounds the product to bf16 and writes 4-bit codes under block scales it forms from
that value; nothing of the product is stored.  An fp32 sum of thousands of products is not within a few units of the
fp64 one, so the twin keeps no two bf16 values: it evaluates the chain in fp64 on the exactly dequantised operands and
propagates the entry's error bound to every element (``torch_ref.gate_up_bound``: the terms the entry's own suite
derives).  Per call:

* every block-scale byte lies in the interval of bytes that bound admits: between the bytes of ``global * (largest -
  error) / 6`` and of ``global * (largest + error) / 6``, each rounded to nearest even, with the relative slack of the
  kernel's three fp32 multiplications;
* every 4-bit code, read under the block scale the kernel stored, is within half a code step of the fp64 value plus
  that element's error bound (and what a saturating block clips).

Every value finite.  The line prints how many block scales and codes are not those of the fp64 chain rounded at the
kernel's points, and the largest share of its bound a code used; anything outside is a failure, never a share.  What
this band cannot see is the entry's to hold: one bf16 unit of the product hides behind half a 4-bit code step, which
the exact cells of the entry's own suite cover.

``attention_prepare``, the band of the attention preparation entry, is that entry's documented numerics contract
(``docs/operations/attention/attention_prepare_decode.md``).  Its kernel normalises a head row in fp32 with an approximate
division and reciprocal root, rounds the normalised value once to bf16, rotates the rotary part of it with one fp32 product
and one fused sum per element and rounds once more; the gate rows and the value rows are bit copies; and it writes the
keys and values of a step's rows into the cache's pool in the same launch.  The twin has the same rounding points with
the mean and the root evaluated in fp64, and writes the cache through its accessor at the positions of the call, which
it is handed as a host integer.  Per call:

* a query element that is not rotated: within one bf16 unit of the twin's, the unit taken at the larger magnitude;
* a rotated one: inside that unit plus ``|cos|`` times one unit of the normalised operand the cosine multiplies and
  ``|sin|`` times one unit of the one the sine multiplies -- the two operands change places between the rotary halves
  -- (each may be one unit off in the kernel; the twin keeps that part per element, ``torch_ref.prepare_rows``);
* the gate rows: the twin's bytes;
* the cache: the key rows at the positions of the call held as the query rows are, against the key rows the twin wrote;
  their value rows the twin's bytes; and every other byte of the pool the byte the twin's pool has -- a row the kernel
  wrote at another slot, or a row no position of the call names, fails here.  Which rows of the pool the positions of
  the call are is formed from host integers: the position, the tokens per sequence and the shape of the pool.

Every value a call wrote must be finite: the queries, the gate rows, and the key and the value rows at the positions of
the call.  The gate rows and the value rows are held finite beside their bytes: the twin copies them from the same
operand, so a NaN or an infinity there is the twin's byte too.  The line prints how many query and key elements are not
the twin's byte -- the approximate root moves a few by a unit, inside their band; the entry's page states no share for
them, and none is gated -- and how many of them are outside their band.

``attention_bf16_weights``, the band of an attention kernel of a library that documents no numerics contract, is not a
contract of that kernel: it is the bound of a stated model of the kernel's arithmetic, declared here before any run of a
row that names it.  Which values such a kernel rounds is not established, so no twin can be written at its rounding
points.  The twin is the reference chain itself (``torch_ref.AttentionBound``), which also keeps, per output element, the
two operand terms of the bound -- in fp64, whatever precision the run's reference accumulates in.  With ``p_j`` the
softmax weight of the attended row ``j`` and ``v_j`` that row's value::

    chain  = sum_j p_j v_j        (the reference attention before its rounding to bf16)
    spread = sum_j p_j |v_j|

The model: every softmax weight carries one rounding to nearest at eight significant bits, ``p_j (1 + d_j)`` with ``|d_j|
<= u`` and ``u = 2**-8 / (1 + 2**-8)``; the number the weighted sum is divided by carries one of its own, ``1 + e`` with
``|e| <= u``; and the output is rounded to bf16 once.  Before that last rounding the model's output is ``(sum_j p_j (1 +
d_j) v_j) / (1 + e)``, so its distance from the chain is ``|sum_j p_j d_j v_j - e chain| / (1 + e)``, at most ``u (spread +
|chain|) / (1 - u)`` -- and ``u / (1 - u)`` is exactly ``2**-8``.  The output's own rounding adds half a spacing of bf16
values at the output.  The band, element by element::

    out is finite and |out - chain| <= 1 x [ 2**-8 x (spread + |chain|) + 1 x spacing ]

``spacing`` is the distance between two neighbouring bf16 values at the magnitude of the chain (at the smallest normal
fp32 value where the chain is below it): the chain's alone, neither the output's nor the tensor's largest value's.  The
coefficient, the weight term and the count of spacings are ``ATTENTION_BAND_COEFFICIENT``, ``ATTENTION_WEIGHT_TERM`` and
``ATTENTION_SPACINGS``.  An element whose chain or spread is not finite is outside, whatever the output is.  The call
writes nothing, so the cache it reads is held byte for byte.  The line prints how many
elements are not the reference chain's byte, how many are outside their bound, and the largest share of its bound an
element used with the chain and the spread of that element; the share is printed, not gated.

What this band is and is not.  It is derived from a model and from no measured distance, and it states nothing about
what the kernel rounds.  It is the model's bound to first order: one spacing at the chain covers the output's rounding
wherever the chain is not far below its bound, and where it is, half a spacing at the output is more than one spacing at
the chain -- there an output of the model itself can use up to ``1 + 2**-8`` of its bound.  So an element outside is a
finding, read with its share, its chain and its spread; it is never a reason for another coefficient, a further term or
a shape left out.  A block in this band is not within one bf16 unit of the chain: the band's term is the weighted
magnitude of the attended values, not the output's.  And what the band cannot see is the row's to say: one wrong,
missing or extra attended row whose softmax weight is below the band's term.

``gdn_step``, the band of the fused linear-attention step, is judged twice.  Over the whole run: more than 99.9 % of the 8-bit
output bytes equal, more than 99.9 % of the recurrent state's elements within 1e-4, none farther than two bf16 units (2**-6)
of the state's largest value (of 1 when that is larger), every value finite, the conv history byte-identical and the null
slot untouched.  And per cell -- one value head of one sequence in one layer, which is one block of the step's launch grid
and so its natural unit of failure: over the run, more than 99 % of the cell's output bytes equal and more than 99.9 % of
the cell's state within 1e-4.  The null slot is in no share.
The per-cell shares are taken over the token steps the checks judge, so what a bar lets through follows the length of the
run: where a value head is 128 output bytes wide, a run of 2 judged decode steps lets 2 differing bytes of a cell through,
fewer than one move of a head at one step (below) can be, and so can fail a correct kernel, while a run of 15 lets 19
through. The check applies to shorter runs too; use at least 15 judged decode steps to interpret the result of the
per-cell bar.

Why the state band has a share and a cap: the fused step rounds its beta / alpha projection, its conv taps and its SiLU to
bf16 as the reference chain does, and it accumulates them in fp32 in its own order.  Against an fp64-accumulated reference a few of
those roundings fall on the other side of a midpoint; one such unit moves one head's write gate, its decay or one key column,
and with it that head's state, by up to a few 1e-3 of the state's largest value, while every other element agrees to fp32
rounding.  A state "within 1e-4 everywhere" therefore does not hold against this reference (measured by this sample: the
largest distance of a default run is a few 1e-4 to a few 1e-3), and it is not what a wiring error looks like: that moves every
element.  The cap is one unit for each of the two gates of a head.

What the band tolerates: such a move of one head at one step.  It is an event, not a state of the head: the reference starts
every call from the provider's state, so the move is seen once.  Measured on runs of this sample with four layers and
with one and four sequences, the worst cell of a run had up to about 0.5 % of its output bytes different, half of what
the band allows, and under 0.01 % of its state outside 1e-4, less than a tenth of it.
What it still catches: a value head of one sequence that is wrong at every step, from two of its 128
output bytes or 0.1 % of its state's elements on; a NaN anywhere; any error of the wiring or of an operand's layout (with the
beta and alpha rows exchanged, 23 % of the output bytes were equal, a tenth of the state was within 1e-4 and the largest
distance was 0.99); a write to the null slot; and any element beyond the cap.  One wrong output byte of one head at every
step stays inside the band.  The line of the step also prints the state's rms ratio -- the rms of the difference over the rms
of the reference state, at the worst call -- as a second, averaged view of the same comparison: one flipped head barely moves
it, an error of the wiring moves it to order one.  It is printed, not gated.

``gdn_prompt_op``, the band of the recurrence of a whole prompt pass in one call of cuDNN Frontend's gated delta-rule
operation (``cudnn.linear_attention.gated_delta_net``), is the band that operation's own tests hold it to for bf16
operands (``test/python/linear_attention/test_la.py``: ``FWD_TOL``, ``STATE_TOL``): the rms of the difference over the rms
of the reference, under 2e-2 -- for the rows the call returns, and for the state it leaves in the slots of the call's
sequences -- here against the reference chain run token by token from the same state.  It is the operation's band and
no tolerance of this sample: ``GDN_OP_BAND`` moves only with those tests.  Around it the line holds byte for byte what
that band says nothing about: every slot of the pool the call did not address, the null slot included; the conv
history, which the adapter's own chain writes; and the 8-bit codes the block returns, which are those the chain's own
gated norm and quantisation make of the rows the block's recurrence returned -- that part of the block is the chain,
so it has the chain's bytes on the block's own rows.  The share of bytes equal to the chain's own codes is printed,
not gated: the two stand on rows that differ inside the band.

What the band tolerates: the operation accumulates the state over the tokens of a call in its own order and precision,
where the chain rounds it to fp32 token by token.  What it still catches: a value that is not finite; an error in the
layout of an operand -- exchanged gates, the rows of one sequence at the slot of another -- which moves the ratio to
order one; a write to a slot of no sequence; a history that is not the chain's; a code that is not the chain's of the
block's rows.  What it cannot see: the ratio is an average over a call -- the form of the operation's own tests --, so
one value head of one sequence, or one row among many, can be wrong under it.  The line therefore prints beside it the
largest ratio of one (sequence, value head) of a call, for its rows and for its state, and of one single row: printed,
not gated, since no band is declared for a cell.  The hand-over line of ``prompt_checks`` is another feed and no
finer band: the pass as the run makes it, the row's own results going on layer after layer, by the rule of the run's
token line.

``gdn_prompt_entries``, the band of a linear-attention layer of a prompt pass whose conv, recurrence and gated norm +
quantise each run on an entry of cuDNN Frontend, one call a layer for the whole pass, holds every part to its own
entry's band, on the operands that entry was handed in the call:

* the conv (``cudnn.ops.causal_conv1d``) sums its four products in fp32 without rounding them and rounds once, where
  the chain rounds every product to bf16: its bytes are not the chain's, by its arithmetic.  Its rows are held to
  the band its own tests hold it to for bf16 operands
  (``test/python/causal_conv1d/cutedsl/test_causal_conv1d_bulk_sm100.py``): every element within ``CONV_OP_ATOL +
  CONV_OP_RTOL x |reference|`` of the conv with one rounding (``torch_ref.gdn_conv_rows``).  Not a tolerance of this
  sample: the two move only with those tests.  The history it returns is the chain's, byte for byte;
* the recurrence (``cudnn.linear_attention.gated_delta_net``) is held to ``GDN_OP_BAND`` as under ``gdn_prompt_op``
  -- against the chain's recurrence token by token ON THE BLOCK'S OWN CONV ROWS, from the same state: the operation's
  band is a statement on its own operands, and the conv's distance is not charged to it;
* the gated norm (``cudnn.GatedNormQuantPrefill``) documents a rounding chain and no tolerance: fp32 arithmetic and
  ONE rounding to bf16.  Every element of its bf16 rows is held within one bf16 unit of the chain's gated norm of
  the block's own rows, row by row -- the two bf16 values around the normalised value are that close --, and its
  codes, byte for byte, to the static rule on the bf16 rows the entry itself wrote (``weights.quantize_fp8``: the
  reciprocal of the scale formed in fp32, one multiplication), which is the entry's documented last step.  The chain
  divides by the scale, so its codes of the same rows are a printed share.

What the band tolerates: per part, what that part's own band tolerates.  What it still catches: a value that is not
finite; a conv element outside the conv's band (a wrong tap order moves most of them); a history that is not the
chain's; an error in the layout of an operand of the recurrence; a write to a slot of no sequence; a normed element
beyond one unit; a code that is not the rule's of the entry's rows.  What it cannot see: the ratio of the
recurrence is an average over a call, as under ``gdn_prompt_op``, and the part-by-part comparison does not hold the
distance of the whole block from the chain.  The line therefore prints, never gated: the ratios against the chain's
own rows and state -- the conv's distance included --, the shares of bytes equal to the chain's, and the largest
ratio of one (sequence, value head) and of one row.

The gate values of that row -- the beta / alpha logits the recurrence is fed -- are no part of its band: no entry
serves them, so the adapter calls the chain's own function, once for every row of a pass where the chain calls it
once a token.  The function is row-wise and keeps no state; that the multiply inside it sums a row's products to the
same bf16 value at both row counts is the library's doing and stated nowhere.  So every checked feed compares the
values of the one call, element for element, with the values the twin's chain made token by token in the same call,
on a line of its own, ``gate values``: the count compared and the count that differ, gated at zero and on finite
values.  It is a line of bytes -- no band stands behind it and none was moved for it -- and it is the only thing that
sees a single value on the other side of a rounding: the recurrence such a value feeds stays far inside the
operation's band.  A plain pass makes the one call alone.  The one call is the adapter's way where the run
accumulates in fp64; under fp32 accumulation one call gives other bytes than the chain's calls, so there the adapter
keeps the chain's calls and the line says so.  A call that hands the check values of another shape or dtype than the
chain's -- none at all included -- fails the line by the count of the chain's values: a count of what was handed
alone would read an empty tensor as nothing to judge.

A row whose gate values a KERNEL makes -- the bf16 multiply of a graph of cuDNN Frontend, which sums in fp32 and rounds
once -- says so (the adapter's ``gate_values_band``, a name of ``BANDS``), and the same line then holds those values to
the chain's in that kernel's band, ``bf16_rounding`` as defined above for every multiply that rounds once: every value
finite and within one bf16 unit of the chain's value of the same token (``bf16_units``, the function and the limit
the band's own judge uses).  The values are the kernel's and no longer a second call of the chain's function, so
their bytes are the kernel's arithmetic and not the chain's: the line prints how many are another byte and the
largest distance in units, and gates the count outside the band, at zero.  The chain's side is unchanged and
independent of the kernel: the twin makes its own values with its own function, token by token, in the run's
accumulation.  It is ONE line that changed its rule for ONE kind of row; a row on the chain's function is held byte
for byte as before, and no other line, band or number moved.  The recurrence of such a row reads the kernel's
values, so the chain's recurrence its band is taken against is fed those values as it is fed the block's conv rows
(``torch_ref.GdnPromptEntries``): the operation's band stays a statement on its own operands, and the distance of
the gate values is not charged to it -- it is this line's, and what it adds up to behind the block the hand-over's.
"""

from __future__ import annotations

import contextlib
import itertools
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from . import census
from .blocks import GIB, call_site, scoped
from .loop import DRAFT_ROW, DRAFT_ROWS, PROMPT_PASS, REFERENCE, Session, off_reference, parts_text
from .sampling import accepted, margin, without
from .timing import trace_steps
from .weights import OnDemand

LOGITS_FACTOR = 2.0
GDN_EQUAL_BYTES = 0.999
GDN_CELL_BYTES = 0.99
GDN_STATE_BAND = 1e-4
GDN_STATE_SHARE = 0.999
GDN_CELL_STATE = 0.999
GDN_STATE_CAP = 2.0**-6
#: the gate entry's contract: beyond this many fp32 units from the midpoint of the two bf16 values around the gated value, the
#: byte is the code of the nearest one (``docs/operations/attention/gate_quant_decode.md``: measured over every operand
#: pair at five scales, doubled).  Not a tolerance of this sample: it moves only with that page
GATE_MARGIN_ULP32 = 2.5
#: the norm entry's contract: its fp32 value before the one rounding to bf16 is within 20 x 2**-24 of the fp64 value
#: (``docs/operations/normalizations/add_norm_quant_decode.md``), which is at most 20 fp32 units; beyond that distance
#: from the midpoint of the two bf16 values around it the kernel rounds to the nearest one.  It moves only with that page
NORM_MARGIN_ULP32 = 20.0
#: the band of a library attention kernel that documents no numerics contract (``attention_bf16_weights``): an element is
#: inside where ``|out - chain| <= COEFFICIENT * (WEIGHT_TERM * (spread + |chain|) + SPACINGS * spacing(|chain|))``.  The
#: bound of a stated model of the kernel's arithmetic (the module's docstring), declared before any run of a row that
#: names the band and never taken from a measured distance: an element outside is a finding, and none of the three
#: moves to make a run pass
ATTENTION_BAND_COEFFICIENT = 1.0
ATTENTION_WEIGHT_TERM = 2.0**-8
ATTENTION_SPACINGS = 1.0
#: the band cuDNN Frontend's gated delta-rule operation is held to by its own tests for bf16 operands -- the rms of the
#: difference over the rms of the reference, for its output and for its final state (``test/python/linear_attention/test_la.py``:
#: ``FWD_TOL``, ``STATE_TOL``).  Not a tolerance of this sample: it moves only with those tests
GDN_OP_BAND = 2e-2
#: the band cuDNN Frontend's causal conv is held to by its own tests for bf16 operands: every element of its output within
#: ``CONV_OP_ATOL + CONV_OP_RTOL x |reference|`` of a reference that sums the taps without rounding them
#: (``test/python/causal_conv1d/cutedsl/test_causal_conv1d_bulk_sm100.py``; the history it returns byte for byte).  Not a
#: tolerance of this sample: the two move only with those tests
CONV_OP_ATOL = 3e-2
CONV_OP_RTOL = 3e-2
#: the bars of an attention layer of a prompt pass on the gated attention block, against the reference chain of the layer
#: (``attention_block_extend``).  Gated: ``BLOCK_COSINE``, the cosine of a sequence's rows, of the branch and of the gated
#: attention output -- the bar the block's own tests hold at these widths; it does not move to make a run pass.  The same
#: bar holds every key row and every value row a call wrote into the cache -- one position of one key / value head --
#: against the chain's row: those rows are not the chain's bytes, and a row the block made wrongly, wrote and read is
#: seen by no bitwise hold (a row of zeros is at cosine 0, on either side).  Printed
#: with every line and gating nothing: the distance of a gated element against ``BLOCK_ABSOLUTE`` where the chain's
#: magnitude is below ``BLOCK_SCOPE`` (the one pair of bf16 neighbours across it, ``BLOCK_ACROSS`` apart, counted with the
#: elements from ``BLOCK_SCOPE`` on).  That is the scope and the bar of the block's own tests against THEIR twin, which
#: rounds where the block rounds; this sample's chain rounds its keys elsewhere and is not within that bar element by
#: element (the family README).  The bar is asserted nowhere here.  Printed under every line and gating nothing as well:
#: the smallest cosine of ONE row of a call -- a position of a sequence -- of the gated output and of the branch, with
#: the row's layer, sequence and position.  The gated cosine is taken over all rows of a sequence at once, so one wrong
#: row of a long call stays inside it; no bar is declared for one row, whose margin on real weights is not established
BLOCK_COSINE = 0.999
BLOCK_ABSOLUTE = 2e-2
BLOCK_SCOPE = 2.0
BLOCK_ACROSS = 2.0**-7 + 2.0**-6
#: the bars of a row-wise block of a prompt pass on a kernel row, beside the band of its row (``ROW_WISE_BANDS``: the
#: decode step's rows at the rows of a pass).  Gated: ``BLOCK_COSINE``, the cosine of every row of every bf16 output of
#: a call against the same row of the block's twin.  A bar beside the band, which is the tighter statement element by
#: element and stays the row's gate; it does not move to make a run pass.  Printed with every line and gating nothing:
#: the largest distance of an element of those outputs against ``BLOCK_ABSOLUTE`` -- no page validates that number for
#: these rows at the rows of a pass, and one bf16 step of a value from 4 on is wider than it
#: (``BLOCK_COSINE`` and ``BLOCK_ABSOLUTE`` are the two names above: one value each, for every kernel row of a pass they hold)
ROW_WISE_BANDS = ("bf16_rounding", "row_quantize_fp4", "swiglu_fp4", "add_norm_quant")
#: the bands of ``CODE_ROW_BANDS`` (below) whose twin returns ONE code of a bracket of two and keeps the other one per element
#: (``second_code``: ``torch_ref.GateUpFp4Bound``).  Where the twin's own scaled value is within the bound of the encode
#: scale of a rounding midpoint (``torch_ref.NVFP4_ENCODE_BOUND``, relative; the midpoint itself included) a kernel's
#: encode may write either code, and the twin's rows hold the first.  The bar of a pass reads the twin's rows through that
#: bracket (``_at_ties``): an element stands at the kernel's code where that code is the second code of the twin's
#: bracket and its block has the twin's scale byte -- a code is comparable only under its scale --, and at the code the
#: twin returned everywhere else.  The bracket is formed from the twin's values alone, with nothing of the kernel's output
#: in it.  The bar is ``BLOCK_COSINE`` as for every other row, the band of the row is judged as it is, and the block's line
#: prints how many codes the bar read so.  One thing this reading cannot see: at an exact rounding tie the bracket holds
#: the two codes around the midpoint, also where the scale and the block scale are powers of two and the entry's page
#: states the even code: there the bar takes either, and the tie rule is the entry's own suite's to hold
TIE_BRACKET_BANDS = ("swiglu_fp4",)
#: the bands of ``ROW_WISE_BANDS`` whose calls write 4-bit codes with their block scales and no bf16 output.  The bar of a
#: pass is the same one, ``BLOCK_COSINE``, held on the rows the codes stand for (``_code_rows``): the cosine of every
#: dequantised row against the same row of the twin's.  The distance of an element is the band's own statement there,
#: code by code under the block scale the kernel stored, and is not printed a second time
CODE_ROW_BANDS = ("row_quantize_fp4", "swiglu_fp4")
#: how the line ``gate values`` of a checked pass holds the beta / alpha logits a kernel row fed its recurrence to the chain's
#: values token by token, by the band the row's adapter names (``gate_values_band``): ``bitwise`` where they are the chain's own
#: function in one call, ``bf16_rounding`` where a kernel that sums in fp32 and rounds once makes them.  Names of ``BANDS``, each
#: judged as that band is judged everywhere else; no band of the line's own
GATE_VALUE_BANDS = ("bitwise", "bf16_rounding")
BANDS = {
    "same": "the provider is the reference chain",
    "bitwise": "byte-identical",
    "bf16_rounding": "finite and within one bf16 rounding",
    "bf16_rounding_row": "finite and within one bf16 rounding, row by row: the unit not below 2**-8 of the largest value of the element's own row",
    "bf16_unit": "finite and within one bf16 unit",
    "gdn_step": (
        f"8-bit bytes: more than {GDN_EQUAL_BYTES:.1%} equal over the run and more than {GDN_CELL_BYTES:.0%} in every cell (layer, sequence, value head); "
        f"state: more than {GDN_STATE_SHARE:.1%} within {GDN_STATE_BAND:g} over the run and more than {GDN_CELL_STATE:.1%} in every cell, "
        "all of it finite and within two bf16 units; conv history equal; null slot untouched"
    ),
    "gate_fp8": (
        "8-bit bytes against the gate at the kernel's rounding points: every byte the code of one of the two bf16 values around the gated value "
        f"attn / (1 + exp(-gate)), and the code of the nearest one wherever that value is more than {GATE_MARGIN_ULP32:g} fp32 units from their midpoint; "
        "every value finite"
    ),
    "add_norm_quant": (
        "against the norm at the kernel's rounding points: the residual stream byte for byte; every normed element one of the two bf16 values around "
        f"the normalised value, the nearest one wherever that value is more than {NORM_MARGIN_ULP32:g} fp32 units from their midpoint; 8-bit codes those of "
        "the normed rows the kernel wrote, or of one of the two bf16 values where it wrote codes alone; 4-bit block scales those of a block maximum the "
        "two values admit, 4-bit codes inside the bracket of the kernel's two approximate reciprocals under its own block scale; every value finite"
    ),
    "norm_row_fp8": (
        "against the norm at the kernel's rounding points (the fp64 normalised value and the two bf16 values around it): the residual stream byte for "
        "byte; every row's scale that of the per-row rule on a row maximum the two values admit; under the kernel's own scale every 8-bit code the code "
        f"of one of the two values, the nearest one wherever the normalised value is more than {NORM_MARGIN_ULP32:g} fp32 units from their midpoint; "
        "every code and scale finite"
    ),
    "gate_row_fp8": (
        "against the gate at the kernel's rounding points (attn x sigmoid(gate) in fp64 and the two bf16 values around it): every row's scale that of "
        "the per-row rule on a row maximum the two values admit; under the kernel's own scale every 8-bit code the code of one of the two values, the "
        "nearest one wherever the gated value is more than 2 (|gate| + 5) fp32 units from their midpoint (the entry's contract; exactly the zero of "
        "attn's sign from a gate of -89 down); every code and scale finite"
    ),
    "row_quantize_fp4": (
        "against the quantisation at the kernel's rounding points: every block-scale byte that of e4m3(global x (largest x fp32(1/6))) for the largest "
        "magnitude of its block, every 4-bit code one of the two adjacent codes the kernel's two approximate reciprocals admit under that block scale; "
        "every block scale finite"
    ),
    "swiglu_fp4": (
        "against the gate / up multiply with SiLU x up evaluated in fp64 on the dequantised operands, with the error bound of the kernel's contract: "
        "every block-scale byte inside the interval of bytes that bound admits for the largest magnitude of its block, every 4-bit code within half "
        "a code step of the fp64 value under the kernel's own block scale plus that bound; every value finite"
    ),
    "attention_prepare": (
        "against the preparation at the kernel's rounding points (the norm's mean and root in fp64): every query element that is not rotated within one "
        "bf16 unit at the larger magnitude, every rotated one inside that unit plus |cos| times one unit of the normalised operand the cosine multiplies "
        "and |sin| times one unit of the one the sine multiplies; the gate rows bitwise; in the cache, the key rows at the positions of the call held as "
        "the query rows, their value rows and every other byte of the pool bitwise; every value finite"
    ),
    "attention_bf16_weights": (
        "against the reference chain before its rounding to bf16 (chain = sum p v over the attended rows under their softmax weights p, spread = sum p |v|, "
        f"both in fp64): every element finite and within {ATTENTION_BAND_COEFFICIENT:g} x [2**{math.log2(ATTENTION_WEIGHT_TERM):g} x (spread + |chain|) + "
        f"{ATTENTION_SPACINGS:g} spacing of bf16 values at |chain|] -- the bound of a stated model of the kernel's arithmetic (every weight one rounding at "
        "eight significant bits, the divisor one of its own, the output one), declared before any run and never taken from a measured distance; the cache "
        "bitwise"
    ),
    "attention_block_extend": (
        f"against the reference chain of the layer, per call: the branch and the gated attention output of every sequence at a cosine above "
        f"{BLOCK_COSINE:g}; in the cache, the rows of the call's positions those the block's attention read, bitwise, every key row and every "
        f"value row of them (a position of a key / value head) at a cosine above {BLOCK_COSINE:g} against the chain's row, and every other byte "
        "of the pool untouched; the 8-bit operand of the out-projection the cast of the block's own gated output, bitwise; every value finite.  The "
        f"distance of a gated element is printed against {BLOCK_ABSOLUTE:g}, below magnitude {BLOCK_SCOPE:g} and from it on, and gates nothing; "
        "nor does the smallest cosine of one row of the gated output and of the branch, printed under the line with the row's place"
    ),
    "gdn_prompt_op": (
        "against the reference chain token by token from the same state, in every call: the rms of the difference of the rows in front of the gated "
        f"norm under {GDN_OP_BAND:g} of the rms of the chain's rows, and of the state in the slots of the call's sequences under {GDN_OP_BAND:g} of the "
        "rms of the chain's state there (the band the operation's own tests hold it to for bf16 operands: a ratio over the whole call); every value "
        "finite; every other slot of the pool, the null slot included, and the conv history bitwise; the 8-bit codes behind the gated norm bitwise those "
        "the chain makes of the block's own rows; printed, not gated: the share of bytes equal to the chain's own codes, and the largest ratio of one "
        "(sequence, value head) and of one row"
    ),
    "gdn_prompt_entries": (
        "every part against the reference chain on the operands its entry was handed, in every call: every element of the conv's rows within "
        f"{CONV_OP_ATOL:g} + {CONV_OP_RTOL:g} x |reference| of the conv with one rounding (the band the conv's own tests hold it to) and its history bitwise "
        f"the chain's; the rms of the difference of the rows in front of the gated norm, and of the state in the slots of the call's sequences, under "
        f"{GDN_OP_BAND:g} of the rms of the chain's recurrence token by token on the block's own conv rows (the band the operation's own tests hold it to); "
        "every other slot of the pool, the null slot included, bitwise; every element of the gated norm's rows within one bf16 unit, row by row, of the "
        "chain's gated norm of the block's own rows; the 8-bit codes bitwise those of the static rule on the gated norm's rows the entry wrote; every value "
        "finite; printed, not gated: the shares of bytes equal to the chain's, the ratios against the chain's own rows and state, and the largest ratio of "
        "one (sequence, value head) and of one row"
    ),
}


def _tensors(obj) -> tuple:
    if obj is None:
        return ()
    if isinstance(obj, torch.Tensor):
        return (obj,)
    if isinstance(obj, (tuple, list)):
        return tuple(t for o in obj for t in _tensors(o))
    return tuple(obj.tensors())


def _rows(obj, start: int, stop: int):
    if obj is None:
        return None
    if isinstance(obj, torch.Tensor):
        return obj[start:stop]
    if isinstance(obj, (tuple, list)):
        return tuple(_rows(o, start, stop) for o in obj)
    return obj.rows(start, stop)


def bytes_equal(a, b) -> bool:
    ta, tb = _tensors(a), _tensors(b)
    return len(ta) == len(tb) and all(
        x.shape == y.shape and torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8)) for x, y in zip(ta, tb)
    )


def bf16_units(out: torch.Tensor, ref: torch.Tensor, by_row: bool = False) -> torch.Tensor:
    """``|out - ref|`` in bf16 units at the larger magnitude of the two (not below 2**-8 of the reference's largest value).
    ``by_row``: that floor is taken per row of the leading dimension, from the row's own largest value -- every row is
    judged as a call of its own (the band ``bf16_rounding_row``)."""
    a, r = out.float(), ref.float()
    largest = r.abs().flatten(1).amax(dim=1).reshape(-1, *([1] * (r.dim() - 1))) if by_row and r.dim() > 1 else r.abs().amax()
    floor = (largest * 2.0**-8).clamp_min(torch.finfo(torch.float32).tiny)
    exponent = torch.frexp(torch.maximum(torch.maximum(a.abs(), r.abs()), floor)).exponent
    return (a - r).abs() / torch.pow(2.0, exponent.float() - 8)  # not torch.exp2: that one is compiled at first use on the GPU


def rms_ratio(out: torch.Tensor, ref: torch.Tensor) -> float:
    """The rms of ``out - ref`` over the rms of ``ref``, both accumulated in fp64."""
    out, ref = out.double(), ref.double()
    return float((out - ref).square().mean().sqrt() / ref.square().mean().sqrt().clamp_min(1e-12))


def _largest(so_far: float, value: float) -> float:
    """The larger of the two, and NaN as soon as one of them is: Python's ``max(x, nan)`` returns ``x``."""
    if math.isnan(so_far) or math.isnan(value):
        return float("nan")
    return max(so_far, value)


def _least(so_far: float, value: float) -> float:
    """The smaller of the two, and NaN as soon as one of them is: Python's ``min(x, nan)`` returns ``x``."""
    if math.isnan(so_far) or math.isnan(value):
        return float("nan")
    return min(so_far, value)


def _least_row(so_far: Optional[Tuple[float, str]], rows: torch.Tensor, where) -> Tuple[float, str]:
    """``so_far`` or the smallest of ``rows`` -- one cosine per row of a call -- with ``where(row)``, the words for that row's
    place: whichever is smaller.  A NaN counts as the smallest, and the first one found stays."""
    least, at = rows.min(dim=0)  # a NaN among the rows is what torch returns, with its row
    least = float(least)
    if so_far is not None and (math.isnan(so_far[0]) or (not math.isnan(least) and least >= so_far[0])):
        return so_far
    return least, where(int(at))


@dataclass
class _Cells:
    """One layer's (sequence, value head) cells over the run: equal output bytes and state elements inside the band."""

    equal: torch.Tensor  # [rows, value heads]
    inside: torch.Tensor  # [slots - 1, value heads]
    calls: int = 0


@dataclass
class BlockStats:
    band: str
    calls: int = 0
    ok: bool = True
    finite: bool = True
    elements: int = 0
    off_by_one: int = 0
    worst_units: float = 0.0
    equal_bytes: int = 0
    total_bytes: int = 0
    worst_call: float = 1.0
    state_error: float = 0.0
    state_rms: float = 0.0
    state_inside: int = 0
    state_elements: int = 0
    within_cap: bool = True
    conv_equal: bool = True
    null_equal: bool = True
    state_equal: bool = True  # of a band without a rule for state: what the call updated, byte for byte
    #: of a band without a judge of its own: the elements of the tensors one side of a call handed the comparison beyond the other side's
    #: count.  Nothing was compared with them, and they fail the block
    unpaired: int = 0
    unpaired_tensors: int = 0  # ... and those tensors: one of no element adds nothing to ``unpaired`` and fails the block all the same
    #: gate_fp8, add_norm_quant: bytes (elements) that are the code of neither bf16 value around the judged value; row_quantize_fp4: block
    #: scales that are not the twin's byte and codes outside their bracket
    outside: int = 0
    off_nearest: int = 0  # gate_fp8, add_norm_quant: bytes off the nearest value's code although the judged value is beyond the margin
    other_value: int = 0  # add_norm_quant: normed elements that are the other bf16 value around the normalised value (inside the margin)
    not_of_out: int = 0  # add_norm_quant: 8-bit codes that are not those of the normed rows the same call wrote
    #: swiglu_fp4: block scales judged, and those of them that are the byte of the fp64 chain; row_quantize_fp4: of the twin; norm_row_fp8,
    #: gate_row_fp8: row scales judged, and those of them that are the scale of the nearest values
    blocks: int = 0
    blocks_equal: int = 0
    second_codes: int = 0  # row_quantize_fp4: codes that are the second code of their bracket and not its first
    worst_share: float = 0.0  # swiglu_fp4: the largest distance of a code's value from the fp64 value, as a share of its bound
    keys_outside: int = 0  # attention_prepare: key elements at the positions of a call outside their band (``outside``: query elements)
    gates_equal: bool = True  # attention_prepare: the gate rows, byte for byte
    values_equal: bool = True  # attention_prepare: the value rows at the positions of a call, byte for byte (``state_equal``: the rest of the pool)
    #: attention_bf16_weights: the chain and the spread of the element that used the largest share of its bound (``worst_share``, for this band the
    #: largest distance of an element from the chain as a share of its bound)
    worst_at: Tuple[float, float] = (0.0, 0.0)
    rows_rms: float = 0.0  # gdn_prompt_op: the rms ratio of the rows in front of the gated norm at the worst call (``state_rms``: of the state)
    #: gdn_prompt_op, printed and never gated: the largest rms ratio of one (sequence, value head) of a call -- of its rows over the call's tokens, and
    #: of its state -- and of one single row, each with the place it was found at
    cell_rows_rms: Tuple[float, str] = (0.0, "")
    cell_state_rms: Tuple[float, str] = (0.0, "")
    row_rms: Tuple[float, str] = (0.0, "")
    #: gdn_prompt_entries: the conv's elements judged and those of them outside the conv's band; printed and never gated: its bytes equal to
    #: the conv with one rounding and to the chain's own conv, and its largest distance from the conv with one rounding in bf16 units
    conv_elements: int = 0
    conv_outside: int = 0
    conv_twin_equal: int = 0
    conv_chain_equal: int = 0
    conv_units: float = 0.0
    #: gdn_prompt_entries, printed and never gated: the rms ratios against the chain's OWN rows and state at the worst call (the conv's
    #: distance included), and the 8-bit codes equal to the chain's codes of the block's own rows (``equal_bytes``: to the chain's own codes)
    chain_rows_rms: float = 0.0
    chain_state_rms: float = 0.0
    own_equal_bytes: int = 0
    #: of a row that makes the gate values of a layer in one call, of the chain's function or of a kernel (gdn_prompt_entries): the values compared with the
    #: chain's token by token, those of them that are another byte, and whether all of both sides were finite; and the values the chain
    #: made in the calls whose own are of another shape or dtype -- a call that hands none is such a call.  No part of the band and of
    #: ``ok``: the line ``gate values`` of a checked feed gates them (``_gate_value_lines``)
    gate_values: int = 0
    gate_values_differ: int = 0
    gate_values_finite: bool = True
    gate_values_unmatched: int = 0
    #: of those values, the ones of calls whose row makes them with a kernel and names that kernel's band (``GATE_VALUE_BANDS``; the
    #: adapter's ``gate_values_band``): how many, how many of them are another byte than the chain's (printed), how many lie outside
    #: the band (gated at zero) and the largest distance of one in bf16 units (NaN as soon as one is not a number)
    gate_values_banded: int = 0
    gate_values_banded_differ: int = 0
    gate_values_outside: int = 0
    gate_values_units: float = 0.0
    cells: Dict[int, _Cells] = field(default_factory=dict)
    cell_bytes: Dict[int, Tuple[float, str]] = field(default_factory=dict)  # layer -> (the smallest share of a cell, which cell)
    cell_state: Dict[int, Tuple[float, str]] = field(default_factory=dict)
    batch_calls: int = 0
    batch_equal: int = 0
    notes: List[str] = field(default_factory=list)
    #: attention_block_extend: the smallest cosine of a sequence's rows against the chain, of the branch and of the gated output; the largest
    #: distance of a gated element below the scope's magnitude (``worst_units``, in the values' own unit) and those of them beyond the
    #: printed bar (``inside_over``); the gated elements from that magnitude on, those of them beyond the bar and their largest distance;
    #: whether the pool rows of a call are the rows its attention read and the 8-bit operand the cast of its own gated output; the smallest
    #: cosine of a key row and of a value row a call wrote (a position of a key / value head) against the chain's row; and, printed
    #: alone, the key and value elements and the 8-bit codes that are not the chain's byte (``keys_outside`` / ``other_value`` / ``second_codes``)
    #: with the largest distance of a key and of a value element from the chain's, in bf16 units
    cosine: float = 1.0
    gated_cosine: float = 1.0
    key_cosine: float = 1.0
    value_cosine: float = 1.0
    #: attention_block_extend, printed on a line of its own and never gated (``rows_line``): the smallest cosine of ONE row of a call -- a
    #: position of a sequence -- against the chain's row, of the gated output and of the branch, each with the place of that row
    gated_row: Optional[Tuple[float, str]] = None
    branch_row: Optional[Tuple[float, str]] = None
    inside_over: int = 0
    beyond: int = 0
    beyond_over: int = 0
    beyond_worst: float = 0.0
    pool_equal: bool = True
    cast_equal: bool = True
    key_units: float = 0.0
    value_units: float = 0.0
    #: a row-wise block of a prompt pass (``PassTap``, ``ROW_WISE_BANDS``): the bf16 outputs its calls were held in, the smallest cosine
    #: of one row of them against the twin's row (gated above ``BLOCK_COSINE``), the largest distance of an element and the elements
    #: beyond ``BLOCK_ABSOLUTE`` (printed, never gated).  No call of a decode step counts here
    row_outputs: int = 0
    row_cosine: float = 1.0
    row_distance: float = 0.0
    row_beyond: int = 0
    #: ... of a band of ``TIE_BRACKET_BANDS``: the codes of its calls that are the second code of the twin's bracket, under the
    #: twin's block scale, where the twin returned the first -- the cosine was formed with the twin's row at that code
    row_ties: int = 0
    #: ... and the bf16 outputs of the twin that no row of the block was held to: the call handed none in their place, or a tensor of
    #: another shape or dtype.  They fail the bar
    row_unheld: int = 0

    def worst_cell(self, of: Dict[int, Tuple[float, str]]) -> Tuple[float, str]:
        return min(of.values(), default=(1.0, "no cell"))

    def rows_line(self) -> str:
        """Of the band ``attention_block_extend``, the line under the block's own: the smallest cosine of one row of a call against
        the chain's row, of the gated output and of the branch, each with the row's layer, sequence and position.  Printed,
        never gated: no bar is declared for one row.  ``""`` for every other band."""
        if self.band != "attention_block_extend":
            return ""
        gated, branch = (f"{row[0]:.6f} at {row[1]}" if row is not None else "no row was judged" for row in (self.gated_row, self.branch_row))
        return f"rows: the smallest cosine of one row against the chain's row: gated output {gated}; branch {branch} (printed, not gated)"

    def line(self) -> str:
        """The line of the band, and behind it the bars of a row-wise block of a prompt pass where a call was held in them."""
        unheld = ""
        if self.row_unheld:
            unheld = f"; of a pass: {self.row_unheld:,} OUTPUT{'S' if self.row_unheld != 1 else ''} OF THE TWIN HELD TO NO ROW OF THE BLOCK"
        if not self.row_outputs:
            return self._band_line() + unheld
        if self.band in CODE_ROW_BANDS:  # 4-bit codes with their block scales: the bar is held on the rows they stand for
            ties = ""
            if self.band in TIE_BRACKET_BANDS:  # how much of the pass the bar read through the twin's bracket
                ties = (
                    f", with {self.row_ties:,} code{'s' if self.row_ties != 1 else ''} at a rounding tie of the fp64 chain read as the chain's: "
                    f"the second code of its own bracket, under its block scale"
                )
            return f"{self._band_line()}; of a pass: the cosine of a dequantised row >= {self.row_cosine:.9f} (gated above {BLOCK_COSINE:g}){ties}{unheld}"
        return (
            f"{self._band_line()}; of a pass: the cosine of a row of a bf16 output >= {self.row_cosine:.9f} (gated above {BLOCK_COSINE:g}), the largest "
            f"distance of an element {self.row_distance:.4g}, {self.row_beyond:,} beyond {BLOCK_ABSOLUTE:g} (printed, not gated){unheld}"
        )

    def _band_line(self) -> str:
        loud = "" if self.finite else "; NON-FINITE VALUES"
        if self.band == "gdn_step":
            share = self.equal_bytes / max(self.total_bytes, 1)
            inside = self.state_inside / max(self.state_elements, 1)
            (cell_bytes, bytes_at), (cell_state, state_at) = self.worst_cell(self.cell_bytes), self.worst_cell(self.cell_state)
            return (
                f"{share:.3%} of 8-bit bytes equal (worst call {self.worst_call:.3%}; worst cell {cell_bytes:.3%}: {bytes_at}); "
                f"{inside:.4%} of the state within {GDN_STATE_BAND:g} (worst cell {cell_state:.4%}: {state_at}), largest distance {self.state_error:.1e}, "
                f"rms ratio {self.state_rms:.1e} at the worst call (printed, not gated); conv history {'equal' if self.conv_equal else 'DIFFERS'}; "
                f"null slot {'untouched' if self.null_equal else 'WRITTEN'}{loud}"
            )
        if self.band == "gate_fp8":
            other = self.total_bytes - self.equal_bytes - self.outside
            return (
                f"{self.equal_bytes / max(self.total_bytes, 1):.4%} of 8-bit bytes are the code of the nearest bf16 value; {other:,} of {self.total_bytes:,} "
                f"the code of the other one around the gated value, {self.off_nearest:,} of them more than {GATE_MARGIN_ULP32:g} fp32 units from the "
                f"midpoint; {self.outside:,} the code of neither{loud}"
            )
        if self.band == "add_norm_quant":
            loose = self.total_bytes - self.equal_bytes
            return (
                f"residual stream {'equal' if self.state_equal else 'DIFFERS'}; {self.elements:,} normed elements, {self.other_value:,} of them the other "
                f"bf16 value around the normalised value; {self.total_bytes:,} codes and block scales, {loose:,} of them not those of the nearest value; "
                f"{self.not_of_out:,} 8-bit codes not those of the normed rows of their call; {self.off_nearest:,} off the nearest value more than "
                f"{NORM_MARGIN_ULP32:g} fp32 units from the midpoint; {self.outside:,} outside{loud}"
            )
        if self.band in ROW_SCALED_BANDS:
            stream = "" if self.state_equal else "residual stream DIFFERS; "
            return (
                f"{stream}{self.blocks:,} row scales, {self.blocks - self.blocks_equal:,} of them not that of the nearest values; {self.total_bytes:,} codes, "
                f"{self.total_bytes - self.equal_bytes:,} of them not those of the nearest value; {self.off_nearest:,} off the nearest value beyond the margin; "
                f"{self.outside:,} outside{loud}"
            )
        if self.band == "row_quantize_fp4":
            return (
                f"{self.blocks:,} block scales, {self.blocks - self.blocks_equal:,} of them not the twin's byte; {self.total_bytes:,} codes, "
                f"{self.second_codes:,} of them the second code of their bracket (printed, not gated); {self.outside:,} outside{loud}"
            )
        if self.band == "swiglu_fp4":
            return (
                f"{self.blocks:,} block scales, {self.blocks - self.blocks_equal:,} of them another byte than the fp64 chain's; {self.total_bytes:,} codes, "
                f"{self.total_bytes - self.equal_bytes:,} of them another code than the fp64 chain's; the largest distance of a code from the fp64 value "
                f"{self.worst_share:.0%} of its bound; {self.outside:,} outside their bounds{loud}"
            )
        if self.band == "attention_prepare":
            return (
                f"{self.elements:,} query and key elements, {self.other_value:,} of them not the twin's byte; "
                f"{self.outside:,} query and {self.keys_outside:,} key elements outside their band; gate rows {'equal' if self.gates_equal else 'DIFFER'}; "
                f"value rows {'equal' if self.values_equal else 'DIFFER'}; the rest of the pool {'untouched' if self.state_equal else 'WRITTEN'}{loud}"
            )
        if self.band == "attention_bf16_weights":
            chain, spread = self.worst_at
            return (
                f"{self.elements:,} elements, {self.other_value:,} of them not the reference chain's byte; {self.outside:,} outside their bound; the largest "
                f"distance {self.worst_share:.3f} of its bound, at a chain of {chain:.4g} with a spread of {spread:.4g} (printed, not gated); "
                f"the cache {'untouched' if self.state_equal else 'WRITTEN'}{loud}"
            )
        if self.band == "attention_block_extend":
            pool = max(self.total_bytes, 1)
            return (
                f"branch cosine >= {self.cosine:.6f}, gated output cosine >= {self.gated_cosine:.6f}, key row cosine >= {self.key_cosine:.6f}, "
                f"value row cosine >= {self.value_cosine:.6f}; {self.elements:,} gated elements below magnitude "
                f"{BLOCK_SCOPE:g}, {self.inside_over:,} of them beyond {BLOCK_ABSOLUTE:g}, largest distance {self.worst_units:.6f}; {self.beyond:,} from "
                f"that magnitude on, {self.beyond_over:,} of them beyond {BLOCK_ABSOLUTE:g}, largest {self.beyond_worst:.6f} (printed, not gated); the pool rows of a call "
                f"{'those its attention read' if self.pool_equal else 'NOT THOSE ITS ATTENTION READ'}; the rest of the pool "
                f"{'untouched' if self.state_equal else 'WRITTEN'}; the 8-bit operand {'the cast of the gated output' if self.cast_equal else 'NOT THE CAST OF THE GATED OUTPUT'}; "
                f"against the chain {self.keys_outside / pool:.3%} of the key elements (at most {self.key_units:.2f} bf16 units away), "
                f"{self.other_value / pool:.3%} of the value elements (at most {self.value_units:.2f}) and "
                f"{self.second_codes / max(self.blocks, 1):.3%} of the 8-bit codes another byte (printed, not gated){loud}"
            )
        if self.band == "gdn_prompt_op":
            codes = (
                "the chain's of the block's own rows, byte for byte"
                if not self.not_of_out
                else f"NOT THE CHAIN'S OF THE BLOCK'S OWN ROWS in {self.not_of_out} bytes"
            )
            (rows, rows_at), (state, state_at), (row, row_at) = self.cell_rows_rms, self.cell_state_rms, self.row_rms
            return (
                f"rows in front of the gated norm: rms ratio {self.rows_rms:.2e} at the worst call; state in the slots of the sequences: rms ratio "
                f"{self.state_rms:.2e} at the worst call; every other slot {'untouched' if self.null_equal else 'WRITTEN'}; conv history "
                f"{'equal' if self.conv_equal else 'DIFFERS'}; the codes behind the gated norm {codes}; "
                f"{self.equal_bytes / max(self.total_bytes, 1):.3%} of 8-bit bytes equal to the chain's own codes (printed, not gated); the largest ratio of "
                f"one (sequence, value head): rows {rows:.2e} ({rows_at or 'no call'}), state {state:.2e} ({state_at or 'no call'}); of one row: {row:.2e} "
                f"({row_at or 'no call'}) (printed, not gated){loud}"
            )
        if self.band == "gdn_prompt_entries":
            codes = (
                "the static rule's of the entry's own rows, byte for byte"
                if not self.not_of_out
                else f"NOT THE STATIC RULE'S OF THE ENTRY'S OWN ROWS in {self.not_of_out} bytes"
            )
            (rows, rows_at), (state, state_at), (row, row_at) = self.cell_rows_rms, self.cell_state_rms, self.row_rms
            conv, total = max(self.conv_elements, 1), max(self.total_bytes, 1)
            return (
                f"conv: {self.conv_outside:,} of {self.conv_elements:,} elements outside the conv's band, {self.conv_twin_equal / conv:.3%} of them the "
                f"bytes of the conv with one rounding and {self.conv_chain_equal / conv:.3%} the chain's, largest distance {self.conv_units:.2f} bf16 units "
                f"(printed, not gated); conv history {'equal' if self.conv_equal else 'DIFFERS'}; rows in front of the gated norm: rms ratio "
                f"{self.rows_rms:.2e} at the worst call; state in the slots of the sequences: rms ratio {self.state_rms:.2e} at the worst call (both "
                f"against the chain's recurrence on the block's own conv rows); every other slot {'untouched' if self.null_equal else 'WRITTEN'}; gated "
                f"norm: {self.outside:,} of {self.elements:,} elements beyond one bf16 unit of the chain's gated norm of the block's own rows, "
                f"{self.other_value:,} another bf16 value than the chain's, largest distance {self.worst_units:.2f} units (printed, not gated); the codes "
                f"{codes}; {self.own_equal_bytes / total:.3%} of 8-bit bytes equal to the chain's codes of the block's own rows and "
                f"{self.equal_bytes / total:.3%} to the chain's own codes (printed, not gated); against the chain's own rows: rms ratio "
                f"{self.chain_rows_rms:.2e}, state {self.chain_state_rms:.2e} (printed, not gated); the largest ratio of one (sequence, value head): rows "
                f"{rows:.2e} ({rows_at or 'no call'}), state {state:.2e} ({state_at or 'no call'}); of one row: {row:.2e} ({row_at or 'no call'}) "
                f"(printed, not gated){loud}"
            )
        share = self.off_by_one / max(self.elements, 1)
        state = "" if self.state_equal else "; STATE DIFFERS"
        if self.unpaired_tensors:  # also where they hold no element: the block failed for them, and its line says so
            state += f"; {self.unpaired:,} ELEMENT{'S' if self.unpaired != 1 else ''} OF TENSORS THAT ONE SIDE ALONE HANDED OVER"
        if self.band == "bitwise":  # a band of bytes: how many of the compared outputs' bytes are not the reference's
            return f"{self.total_bytes:,} bytes, {self.total_bytes - self.equal_bytes:,} of them not the reference's{state}{loud}"
        return f"largest distance {self.worst_units:.2f} bf16 units; {share:.1%} of elements differ by one unit{state}{loud}"


def _smallest(counts: torch.Tensor, total: int, layer: int) -> Tuple[float, str]:
    """The cell with the fewest counted elements of ``counts`` ``[sequences, value heads]``: its share of ``total`` and its name."""
    at = int(counts.argmin())
    sequence, head = divmod(at, counts.shape[1])
    return float(counts.flatten()[at]) / max(total, 1), f"layer {layer}, sequence {sequence}, value head {head}"


def _release(twin) -> None:
    """Behind a judged call: a twin that keeps tensors of the call for its band and says how to drop them (``release``)
    drops them.  A twin is kept by its block and the block by the plan of its step or of its pass size, so what it
    kept would stay allocated as long as the session has that plan -- once per pass size a prompt was fed in."""
    release = getattr(twin, "release", None)
    if release is not None:
        release()


class BlockTap:
    """The hook of a checked pass: runs the provider block, then the reference block and -- with more than one sequence -- the
    provider block on one sequence alone (sequence ``step`` modulo the count), each from the same state, and restores the
    provider's results before it returns them.  The reference block reads a bf16 copy of its weight: where the run keeps
    none, ``on_demand`` (``weights.OnDemand``) makes it for that one call; the provider block is always handed the run's
    own weight."""

    def __init__(self, plan, reference, on_demand=None):
        self.plan, self.reference, self.on_demand = plan, reference, on_demand
        self.stats: Dict[str, BlockStats] = {}
        self.rows: Dict[str, object] = {}  # the provider row behind every entry of ``stats``
        self.names: Dict[str, str] = {}  # and the name of its block: an entry of a block several rows serve is named by call site
        self.blocks: Dict[str, object] = {}  # and the block: for a block several rows serve, the part of that call site
        self.step = 0  # set by the checked pass before every step
        self.calls = 0  # the block calls this tap was handed: none where no step of its plan ran under the check

    def _part(self, name, block, operands) -> tuple:
        """``(label, row, block)`` of what serves this call: the block and its row, or -- for a block whose calls several
        rows serve by call site -- the part of the call's site, judged and counted under ``<block> at <call site>``: each
        part has the band, the twin and the batch-invariance statement of its own row."""
        if getattr(block, "of", None) is None:
            return name, self.plan.rows[name], block
        site = call_site(operands)
        row, part = block.of(site)
        return scoped(name, site), row, part

    def judged(self) -> Tuple[str, ...]:
        """The blocks a call of which this tap judged against the reference: in the order of their first call."""
        return tuple(dict.fromkeys(self.names[label] for label, stats in self.stats.items() if stats.band != "same" and stats.calls))

    @staticmethod
    def _state(block, operands):
        return [operands[i] for i in block.state_args]

    @staticmethod
    def _save(holders):  # a holder is a state object, a plain tensor a call updates in place, or nothing (``None``)
        return [tuple(t.clone() for t in _tensors(h)) for h in holders]

    @staticmethod
    def _load(holders, saved):
        for h, s in zip(holders, saved):
            for t, c in zip(_tensors(h), s):
                t.copy_(c)

    def _own(self, holder, sequence: int) -> tuple:
        """Where ``sequence`` lives in each tensor of a state holder: a pool or a cache says so itself (``of``); a plain tensor
        a call updates in place holds one row per row of the step, the rows of a sequence together."""
        if hasattr(holder, "of"):
            return holder.of(sequence)
        tokens = self.plan.tokens
        return (slice(sequence * tokens, (sequence + 1) * tokens),) * len(_tensors(holder))

    def __call__(self, name, layer, block, operands):
        self.calls += 1
        label, row, block = self._part(name, block, operands)
        ref = block.twin(self.reference[name])  # the reference block, or the block's own twin
        independent = type(ref) is not type(block)
        alone = self.plan.sequences > 1
        if not independent and not alone:
            return block(*operands)
        stats = self.stats.setdefault(label, BlockStats(row.band if independent else "same"))
        self.rows[label], self.blocks[label], self.names[label] = row, block, name
        stats.calls += 1
        holders = self._state(block, operands)
        before = self._save(holders)
        out = block(*operands)
        compared = tuple(t.clone() for t in _tensors(block.compared(out)))
        after = self._save(holders)
        if independent:
            self._load(holders, before)
            if hasattr(ref, "anchor"):  # a reference block that follows a kernel through a step of several tokens: handed what the kernel left
                ref.anchor = after
            try:
                ref_out = ref(*(operands if self.on_demand is None else self.on_demand.operands(operands)))  # a copy made now is dropped here
                self._judge(stats, compared, _tensors(ref.compared(ref_out)), after, self._save(holders), layer, ref)
            finally:  # also where the comparison raises
                _release(ref)
        if alone:
            s = self.step % self.plan.sequences
            first, last = s * self.plan.tokens, (s + 1) * self.plan.tokens  # the rows of sequence s in a step: one per token it is fed
            self._load(holders, before)
            single = [(_rows(o, first, last) if i in block.per_row else o) for i, o in enumerate(operands)]
            alone_out = block(*single)
            same = bytes_equal(tuple(t[first:last] for t in compared), block.compared(alone_out))
            for holder, full, one in zip(holders, after, self._save(holders)):
                at = self._own(holder, s)  # a slot pool keeps sequence s in slot s + 1 (and in a slot per further token), a cache in row s
                same = same and bytes_equal(tuple(t[i] for t, i in zip(full, at)), tuple(t[i] for t, i in zip(one, at)))
            stats.batch_calls += 1
            stats.batch_equal += int(same)
        self._load(holders, after)
        return out

    @staticmethod
    def _judge(stats: BlockStats, out, ref, state, ref_state, layer: int = 0, twin=None) -> None:
        """One call of a provider block against its twin: ``out`` / ``ref`` are the compared outputs of the two, ``state`` /
        ``ref_state`` what each left in the state the call updates, ``twin`` the block ``ref`` came from (a band reads from
        it what it needs beyond the outputs).  The band of the row decides per output."""
        if stats.band == "gate_fp8":  # output 0: the 8-bit codes, against the twin's bracket of the gated value
            if getattr(twin, "bracket", None) is None:  # a table that names this band for a block whose twin is another chain
                raise ValueError(
                    "the band gate_fp8 is judged against the gate at the kernel's rounding points: the block's twin keeps no bracket of the gated value"
                )
            codes, nearest = out[0], ref[0]
            other, margin = twin.bracket
            if codes.shape != nearest.shape:  # codes of other rows than the twin's are held to none of its bytes: no row against one is no byte at all
                stats.total_bytes += nearest.numel()  # the twin's bytes, each counted as the code of neither value
                stats.outside += nearest.numel()
                stats.ok = False
                return
            same = codes == nearest
            stats.equal_bytes += int(same.sum())
            stats.total_bytes += codes.numel()
            stats.outside += int((~same & (codes != other)).sum())
            stats.off_nearest += int((~same & (margin > GATE_MARGIN_ULP32)).sum())
            stats.finite = stats.finite and bool(((codes & 0x7F) != 0x7F).all())  # E4M3 has no infinity; these two codes are its NaN
            stats.state_equal = stats.state_equal and bytes_equal(state, ref_state)
            stats.ok = stats.finite and stats.outside == 0 and stats.off_nearest == 0 and stats.state_equal
            return
        if stats.band == "add_norm_quant":
            _judge_norm(stats, out, ref, twin)
            return
        if stats.band in ROW_SCALED_BANDS:
            _judge_row_scaled(stats, out, ref, twin)
            return
        if stats.band == "row_quantize_fp4":
            _judge_row_quantize(stats, out, ref, twin)
            stats.state_equal = stats.state_equal and bytes_equal(state, ref_state)  # the call updates nothing
            stats.ok = stats.ok and stats.state_equal
            return
        if stats.band == "swiglu_fp4":
            _judge_swiglu(stats, out, ref, twin)
            stats.state_equal = stats.state_equal and bytes_equal(state, ref_state)
            stats.ok = stats.ok and stats.state_equal
            return
        if stats.band == "attention_prepare":
            _judge_prepare(stats, out, ref, state, ref_state, twin)
            return
        if stats.band == "attention_block_extend":
            _judge_block_extend(stats, out, ref, state, ref_state, layer, twin)
            return
        if stats.band == "attention_bf16_weights":
            _judge_attention_core(stats, out, ref, twin)
            stats.state_equal = stats.state_equal and bytes_equal(state, ref_state)  # the call writes nothing: what it reads, byte for byte
            stats.ok = stats.ok and stats.state_equal
            return
        if stats.band == "gdn_prompt_op":
            _judge_prompt_op(stats, out, ref, state, ref_state, twin, layer)
            return
        if stats.band == "gdn_prompt_entries":
            _judge_prompt_entries(stats, out, ref, state, ref_state, twin, layer)
            return
        if stats.band == "gdn_step":
            codes, ref_codes = out[0], ref[0]
            (recurrent, conv), (ref_recurrent, ref_conv) = state[0], ref_state[0]
            heads, dim = recurrent.shape[1], recurrent.shape[2]
            same = codes == ref_codes
            equal = int(same.sum())
            stats.equal_bytes += equal
            stats.total_bytes += codes.numel()
            stats.worst_call = min(stats.worst_call, equal / codes.numel())
            # slot 0 is the null slot (model_samples.state): it is in no share and must be left as it was
            live, ref_live = recurrent[1:], ref_recurrent[1:]
            distance = (live - ref_live).abs() / max(1.0, float(ref_recurrent.abs().amax()))
            inside = distance <= GDN_STATE_BAND  # False for a NaN
            stats.state_error = _largest(stats.state_error, float(distance.amax()))
            stats.state_rms = _largest(stats.state_rms, rms_ratio(recurrent, ref_recurrent))
            stats.state_inside += int(inside.sum())
            stats.state_elements += distance.numel()
            stats.conv_equal = stats.conv_equal and bytes_equal(conv, ref_conv)
            stats.null_equal = stats.null_equal and bytes_equal(recurrent[0], ref_recurrent[0])
            stats.within_cap = stats.within_cap and bool((distance <= GDN_STATE_CAP).all())  # element by element: False for a NaN
            stats.finite = (
                stats.finite
                and bool(((codes & 0x7F) != 0x7F).all())  # E4M3 has no infinity; these two codes are its NaN
                and bool(torch.isfinite(recurrent).all())
                and bool(torch.isfinite(conv).all())
            )
            equal_cells, inside_cells = same.view(-1, heads, dim).sum(-1), inside.flatten(2).sum(-1)
            # a step of several tokens per sequence (the twin says how many its last call had): a cell is still one value head
            # of one sequence -- one block of the launch grid -- over the tokens of the step; the output rows are sequence by
            # sequence, the state slots token by token
            tokens = getattr(twin, "tokens", 1)
            if tokens > 1:
                equal_cells, inside_cells = equal_cells.view(-1, tokens, heads).sum(1), inside_cells.view(tokens, -1, heads).sum(0)
            cells = stats.cells.get(layer)
            if cells is None:
                cells = stats.cells[layer] = _Cells(torch.zeros_like(equal_cells), torch.zeros_like(inside_cells))
            cells.equal += equal_cells
            cells.inside += inside_cells
            cells.calls += tokens  # token steps: a call of a step of several tokens is that many
            stats.cell_bytes[layer] = _smallest(cells.equal, cells.calls * dim, layer)
            stats.cell_state[layer] = _smallest(cells.inside, cells.calls * dim * dim, layer)
            stats.ok = (
                stats.finite
                and stats.equal_bytes > GDN_EQUAL_BYTES * stats.total_bytes
                and stats.state_inside > GDN_STATE_SHARE * stats.state_elements
                and stats.worst_cell(stats.cell_bytes)[0] > GDN_CELL_BYTES
                and stats.worst_cell(stats.cell_state)[0] > GDN_CELL_STATE
                and stats.within_cap
                and stats.conv_equal
                and stats.null_equal
            )
            return
        if len(out) != len(ref):  # one side handed the comparison fewer tensors: none may go unjudged, whatever the band
            stats.ok = False
            stats.unpaired_tensors += abs(len(out) - len(ref))
            stats.unpaired += sum(t.numel() for t in (*out[len(ref) :], *ref[len(out) :]))
        for o, r in zip(out, ref):
            if o.is_floating_point():
                stats.finite = stats.finite and bool(torch.isfinite(o).all())
            if stats.band == "bitwise" or o.dtype != torch.bfloat16:
                stats.ok = stats.ok and bytes_equal(o, r)
                if stats.band == "bitwise":  # counted for the line: the bytes of this output, and those that are the reference's
                    alike = o.shape == r.shape and o.dtype == r.dtype
                    stats.total_bytes += o.numel() * o.element_size()
                    stats.equal_bytes += int((o.contiguous().view(torch.uint8) == r.contiguous().view(torch.uint8)).sum()) if alike else 0
                continue
            units = bf16_units(o, r, by_row=stats.band == "bf16_rounding_row")
            stats.elements += units.numel()
            stats.off_by_one += int((units >= 0.5).sum())
            stats.worst_units = _largest(stats.worst_units, float(units.amax()))
            stats.ok = stats.ok and bool((units <= 1.0).all())  # element by element: False for a NaN
        stats.state_equal = stats.state_equal and bytes_equal(state, ref_state)  # no rule of this band for state: byte for byte
        stats.ok = stats.ok and stats.finite and stats.state_equal


def _pool_rows(pool: torch.Tensor, terms) -> torch.Tensor:
    """Where the rows of one call of a block of a pass lie in a pool of pages: ``[rows, 2]``, the page and the row of that page
    of every row of the call, in the call's order.  Formed from host integers -- the position, the tokens per sequence
    and the sequences the twin keeps of the call; sequence ``i`` owns the pages ``i * pages .. (i + 1) * pages - 1`` --
    and from no table and no accessor of the cache."""
    page, pages = int(pool.shape[2]), int(pool.shape[0]) // terms.sequences
    at = [
        (sequence * pages + (terms.position + token) // page, (terms.position + token) % page)
        for sequence in range(terms.sequences)
        for token in range(terms.tokens)
    ]
    return torch.tensor(at, dtype=torch.long, device=pool.device)


def _judge_block_extend(stats: BlockStats, out, ref, state, ref_state, layer: int, twin) -> None:
    """One call of the gated attention block of a prompt pass against its twin (band ``attention_block_extend``): ``out`` is
    the block's branch, its gated attention output, the code bytes of its 8-bit cast and the key and value rows its
    attention read; ``ref`` the chain's branch, gated output and codes; ``state`` / ``ref_state`` the pool of the
    layer's cache as each left it.  The twin keeps the position, the tokens per sequence and the sequences of the
    call, and the scale of the cast.  The rows of the pool the call's positions name are formed here from host
    integers, and from no table and no accessor of the cache.  ``layer`` names the call in the printed line of the
    smallest cosine of one row."""
    from .providers import torch_ref
    from .weights import quantize_fp8

    terms = getattr(twin, "terms", None)
    if terms is None or getattr(terms, "gated", None) is None:  # a table that names this band for a block whose twin is another chain
        raise ValueError("the band attention_block_extend is judged against the layer's reference chain kept stage by stage: the block's twin keeps no stages")
    pools = [tensors[0] for tensors in (*state, *ref_state) if len(tensors) == 1 and tensors[0].dim() == 4]
    shaped = len(out) == 5 and len(ref) == 3 and all(o.shape == r.shape for o, r in zip(out, ref)) and len(pools) == 2 and pools[0].shape == pools[1].shape
    if not shaped:  # other outputs than the five, or a cache that is no pool of pages: nothing can be compared
        stats.outside += 1
        stats.ok = False
        return
    (branch, gated, codes, keys, values), (ref_branch, ref_gated, ref_codes) = out, ref
    sequences, tokens = terms.sequences, terms.tokens
    stats.finite = stats.finite and all(bool(torch.isfinite(t.float()).all()) for t in (branch, gated, keys, values))

    def cosine(a, b) -> float:
        return float(torch.nn.functional.cosine_similarity(a.double().flatten(), b.double().flatten(), dim=0))

    for sequence in range(sequences):
        rows = slice(sequence * tokens, (sequence + 1) * tokens)
        stats.cosine = _least(stats.cosine, cosine(branch[rows], ref_branch[rows]))
        stats.gated_cosine = _least(stats.gated_cosine, cosine(gated[rows], ref_gated[rows]))

    # printed alone: the smallest cosine of ONE row of the call with its place -- a sequence's cosine does not see one wrong row of many
    def where(row: int) -> str:
        return f"layer {layer}, sequence {row // tokens}, position {terms.position + row % tokens}"

    stats.gated_row = _least_row(stats.gated_row, torch.nn.functional.cosine_similarity(gated.double(), ref_gated.double(), dim=-1), where)
    stats.branch_row = _least_row(stats.branch_row, torch.nn.functional.cosine_similarity(branch.double(), ref_branch.double(), dim=-1), where)
    got, want = gated.float(), ref_gated.float()
    distance = (got - want).abs()
    across = (
        (got.abs() >= BLOCK_SCOPE) & (want.abs() > BLOCK_SCOPE - BLOCK_ABSOLUTE) & (distance <= BLOCK_ACROSS)
    )  # the chain's bf16 neighbour across the scope
    beyond = (want.abs() >= BLOCK_SCOPE) | across
    count = int(beyond.sum())
    stats.elements += distance.numel() - count
    stats.beyond += count
    if count < distance.numel():
        stats.worst_units = _largest(stats.worst_units, float(distance[~beyond].amax()))
        stats.inside_over += int((distance[~beyond] > BLOCK_ABSOLUTE).sum())
    if count:
        stats.beyond_over += int((distance[beyond] > BLOCK_ABSOLUTE).sum())
        stats.beyond_worst = _largest(stats.beyond_worst, float(distance[beyond].amax()))
    # the cache: the rows of the call's positions, and every other byte of the pool
    pool, ref_pool = pools
    page, width = int(pool.shape[2]), int(pool.shape[-1]) // 2
    index = _pool_rows(pool, terms)  # the row of the pool of every row of the call, in the call's order
    written, ref_written = pool[index[:, 0], :, index[:, 1]], ref_pool[index[:, 0], :, index[:, 1]]  # [rows, key / value heads, 2 * head width]
    stats.pool_equal = stats.pool_equal and bytes_equal(written[..., :width], keys) and bytes_equal(written[..., width:], values)
    # ... and against the chain's rows, a position of a key / value head at a time: a row the block made wrongly, wrote AND read
    halves = (2, width)  # of a row of the pool: its key, its value
    rows_cosine = torch.nn.functional.cosine_similarity(written.double().unflatten(-1, halves), ref_written.double().unflatten(-1, halves), dim=-1)
    stats.key_cosine = _least(stats.key_cosine, float(rows_cosine[..., 0].min()))
    stats.value_cosine = _least(stats.value_cosine, float(rows_cosine[..., 1].min()))
    other = torch.ones((int(pool.shape[0]), page), dtype=torch.bool, device=pool.device)
    other[index[:, 0], index[:, 1]] = False
    stats.state_equal = stats.state_equal and bytes_equal(pool.transpose(1, 2)[other], ref_pool.transpose(1, 2)[other])
    stats.cast_equal = stats.cast_equal and bytes_equal(codes, quantize_fp8(gated, terms.scale).codes)
    # printed alone: how far the block's rows and codes are from the chain's bytes
    stats.total_bytes += written[..., :width].numel()
    stats.keys_outside += int((torch_ref._bf16_bits(written[..., :width]) != torch_ref._bf16_bits(ref_written[..., :width])).sum())
    stats.other_value += int((torch_ref._bf16_bits(written[..., width:]) != torch_ref._bf16_bits(ref_written[..., width:])).sum())
    stats.key_units = _largest(stats.key_units, float(bf16_units(written[..., :width], ref_written[..., :width]).amax()))
    stats.value_units = _largest(stats.value_units, float(bf16_units(written[..., width:], ref_written[..., width:]).amax()))
    stats.blocks += codes.numel()
    stats.second_codes += int((codes != ref_codes).sum())
    bars = all(least > BLOCK_COSINE for least in (stats.cosine, stats.gated_cosine, stats.key_cosine, stats.value_cosine))  # False for a NaN
    stats.ok = stats.ok and stats.finite and bars and stats.pool_equal and stats.state_equal and stats.cast_equal


def _worst_ratio(out: torch.Tensor, ref: torch.Tensor, keep: int) -> Tuple[float, Tuple[int, ...]]:
    """The largest rms ratio among the cells of the first ``keep`` axes of ``out`` / ``ref`` -- per cell the rms of the
    difference over the rms of the reference, each over the cell's other axes, accumulated in fp64 -- and the index of
    that cell.  A ratio that is not a number is the largest."""
    cells = ref.shape[:keep]
    a, r = out.double().flatten(keep).flatten(0, keep - 1), ref.double().flatten(keep).flatten(0, keep - 1)
    ratio = (a - r).square().mean(-1).sqrt() / r.square().mean(-1).sqrt().clamp_min(1e-12)
    bad = torch.isnan(ratio)
    flat = int(bad.nonzero()[0]) if bool(bad.any()) else int(ratio.argmax())
    worst, index = float(ratio[flat]), []
    for size in reversed(cells):
        index.append(flat % size)
        flat //= size
    return worst, tuple(reversed(index))


def _worse(so_far: Tuple[float, str], value: float, where: str) -> Tuple[float, str]:
    """``(value, where)`` where it is the first one, the larger ratio or not a number, else ``so_far``: a NaN, once seen,
    stays."""
    if so_far[1] and (math.isnan(so_far[0]) or (not math.isnan(value) and value <= so_far[0])):
        return so_far
    return value, where


def _judge_prompt_op(stats: BlockStats, out, ref, state, ref_state, twin, layer: int = 0) -> None:
    """One call of the recurrence of a prompt pass on cuDNN Frontend's operation against the reference chain token by token
    (band ``gdn_prompt_op``): ``out`` / ``ref`` are ``(the rows in front of the gated norm, the 8-bit codes behind it)`` of
    the two, ``state`` / ``ref_state`` what each left in the pool and the history, ``twin`` the chain -- it keeps the
    slots its call addressed and makes the codes of handed rows (``codes_of``).  The ratios are those of the worst
    call so far; a ratio that is not a number is outside.  The block's codes are held byte for byte to the codes the
    chain makes of the BLOCK'S rows: what the block returns is then held, where the band of the rows holds an average.
    The ratios of one (sequence, value head) and of one row are kept for the line and gate nothing."""
    if getattr(twin, "slot_ids", None) is None or not hasattr(twin, "codes_of"):  # a table that names this band for a block whose twin is another chain
        raise ValueError(
            "the band gdn_prompt_op is judged against the chain that keeps the rows in front of its gated norm and the slots of its call: "
            "the block's twin keeps neither"
        )
    (rows, codes), (ref_rows, ref_codes) = out, ref
    (recurrent, conv), (ref_recurrent, ref_conv) = state[0], ref_state[0]
    slots = twin.slot_ids.long()
    live = torch.zeros(recurrent.shape[0], dtype=torch.bool, device=recurrent.device)
    live[slots] = True
    stats.rows_rms = _largest(stats.rows_rms, rms_ratio(rows, ref_rows))
    stats.state_rms = _largest(stats.state_rms, rms_ratio(recurrent[live], ref_recurrent[live]))
    stats.equal_bytes += int((codes == ref_codes).sum())
    stats.total_bytes += codes.numel()
    stats.not_of_out += int((codes != twin.codes_of(rows)).sum())  # the chain's own function on the rows the block's recurrence returned
    stats.null_equal = stats.null_equal and bytes_equal(recurrent[~live], ref_recurrent[~live])
    stats.conv_equal = stats.conv_equal and bytes_equal(conv, ref_conv)
    stats.finite = (
        stats.finite
        and bool(torch.isfinite(rows.float()).all())
        and bool(torch.isfinite(recurrent).all())
        and bool(((codes & 0x7F) != 0x7F).all())  # E4M3 has no infinity; these two codes are its NaN
    )
    # printed, never gated: one (sequence, value head) of the call -- its rows over the call's tokens, its state -- and one row
    sequences = int(slots.shape[0])
    worst, (s, h) = _worst_ratio(rows.unflatten(0, (sequences, -1)).transpose(1, 2), ref_rows.unflatten(0, (sequences, -1)).transpose(1, 2), 2)
    stats.cell_rows_rms = _worse(stats.cell_rows_rms, worst, f"layer {layer}, sequence {s}, value head {h}")
    worst, (s, h) = _worst_ratio(recurrent[slots], ref_recurrent[slots], 2)
    stats.cell_state_rms = _worse(stats.cell_state_rms, worst, f"layer {layer}, sequence {s}, value head {h}")
    worst, (row,) = _worst_ratio(rows, ref_rows, 1)
    stats.row_rms = _worse(stats.row_rms, worst, f"layer {layer}, row {row}")
    # ``<``: False for a ratio that is not a number
    stats.ok = (
        stats.finite and stats.rows_rms < GDN_OP_BAND and stats.state_rms < GDN_OP_BAND and stats.null_equal and stats.conv_equal and stats.not_of_out == 0
    )


def _judge_prompt_entries(stats: BlockStats, out, ref, state, ref_state, twin, layer: int = 0) -> None:
    """One call of the linear-attention layer of a prompt pass on three entries of cuDNN Frontend (band
    ``gdn_prompt_entries``): ``out`` is ``(the rows in front of the gated norm, the 8-bit codes, the conv's rows, the gated
    norm's bf16 rows, the gate values)`` of the block, ``ref`` ``(rows, codes)`` of the reference chain, ``state`` /
    ``ref_state`` what each left in the pool and the history, ``twin`` the chain -- it keeps every part at its entry's
    rounding points on the operands that entry was handed, and the gate values it made token by token
    (``torch_ref.GdnPromptEntries``).  Each part is held to its own entry's band; the figures against the chain's own
    results, and those of one (sequence, value head) and of one row, are kept for the line and gate nothing.  The gate
    values -- one call for the pass, of the chain's function or of a kernel -- are counted against the twin's for the
    line ``gate values`` (``_gate_value_lines``), byte for byte or in the band of the kernel that made them, as the
    block's adapter names it (``gate_values_band``, one of ``GATE_VALUE_BANDS``): they are no part of the band of the
    row and do not move its verdict."""
    if getattr(twin, "forced_rows", None) is None or not hasattr(twin, "normed_of"):  # a table that names this band for a block whose twin is another chain
        raise ValueError(
            "the band gdn_prompt_entries is judged against the chain that keeps every part at its entry's rounding points: the block's twin keeps none"
        )
    if len(out) != 5 or getattr(twin, "gate_values", None) is None:  # none may go unjudged: the gate values of both sides are part of the call
        raise ValueError(
            "a block of the band gdn_prompt_entries hands the check its rows, codes, conv rows, gated norm's rows and gate values, and its twin "
            f"keeps the chain's gate values: the block handed {len(out)} tensors and the twin keeps "
            f"{'them' if getattr(twin, 'gate_values', None) is not None else 'none'}"
        )
    from .weights import quantize_fp8

    (rows, codes, conv_rows, normed, gate_values), (ref_rows, ref_codes) = out, ref
    # the gate values: the one call's against the chain's token by token, byte for byte; values of another shape or dtype all differ, and
    # the chain's own are counted beside them: a call that hands none has nothing to count, and must not read as nothing to judge
    chain_gates = twin.gate_values
    held_in = getattr(getattr(twin, "block", None), "gate_values_band", "bitwise")  # the adapter says what made its values
    if held_in not in GATE_VALUE_BANDS:
        raise ValueError(
            f"the gate values of a row are held byte for byte or in a kernel's band ({', '.join(GATE_VALUE_BANDS)}); its adapter names {held_in!r}"
        )
    alike = gate_values.shape == chain_gates.shape and gate_values.dtype == chain_gates.dtype == torch.bfloat16
    differ = int((gate_values.view(torch.int16) != chain_gates.view(torch.int16)).sum()) if alike else gate_values.numel()
    stats.gate_values += gate_values.numel()
    stats.gate_values_differ += differ
    stats.gate_values_unmatched += 0 if alike else chain_gates.numel()
    if held_in != "bitwise":  # a kernel made them: its band, element by element -- ``<=`` is False for a value that is not a number
        stats.gate_values_banded += gate_values.numel()
        stats.gate_values_banded_differ += differ
        if alike and gate_values.numel():
            units = bf16_units(gate_values, chain_gates)
            stats.gate_values_outside += int((~(units <= 1.0)).sum())
            stats.gate_values_units = _largest(stats.gate_values_units, float(units.amax()))
        else:
            stats.gate_values_outside += gate_values.numel()
    stats.gate_values_finite = stats.gate_values_finite and bool(torch.isfinite(gate_values.float()).all()) and bool(torch.isfinite(chain_gates.float()).all())
    (recurrent, conv), (ref_recurrent, ref_conv) = state[0], ref_state[0]
    slots = twin.slot_ids.long()
    live = torch.zeros(recurrent.shape[0], dtype=torch.bool, device=recurrent.device)
    live[slots] = True
    # the conv: its own tests' band against the conv with one rounding, element by element (False for a value that is not a number)
    one_rounding = twin.conv_rows.float()
    stats.conv_elements += conv_rows.numel()
    stats.conv_outside += int((~((conv_rows.float() - one_rounding).abs() <= CONV_OP_ATOL + CONV_OP_RTOL * one_rounding.abs())).sum())
    stats.conv_twin_equal += int((conv_rows.view(torch.int16) == twin.conv_rows.view(torch.int16)).sum())
    stats.conv_chain_equal += int((conv_rows.view(torch.int16) == twin.chain_conv.view(torch.int16)).sum())
    stats.conv_units = _largest(stats.conv_units, float(bf16_units(conv_rows, twin.conv_rows).amax()))
    stats.conv_equal = stats.conv_equal and bytes_equal(conv, ref_conv)
    # the recurrence: the operation's band against the chain's recurrence on the block's own conv rows (and gate values, where a kernel made them)
    stats.rows_rms = _largest(stats.rows_rms, rms_ratio(rows, twin.forced_rows))
    stats.state_rms = _largest(stats.state_rms, rms_ratio(recurrent[slots], twin.forced_state))
    stats.chain_rows_rms = _largest(stats.chain_rows_rms, rms_ratio(rows, ref_rows))
    stats.chain_state_rms = _largest(stats.chain_state_rms, rms_ratio(recurrent[live], ref_recurrent[live]))
    stats.null_equal = stats.null_equal and bytes_equal(recurrent[~live], ref_recurrent[~live])
    # the gated norm: one bf16 unit, row by row, from the chain's gated norm of the block's own rows; the codes the static rule's of the entry's rows
    chain_normed = twin.normed_of(rows)
    units = bf16_units(normed, chain_normed, by_row=True)
    stats.elements += normed.numel()
    stats.outside += int((~(units <= 1.0)).sum())  # element by element: outside for a value that is not a number
    stats.other_value += int((normed.view(torch.int16) != chain_normed.view(torch.int16)).sum())
    stats.worst_units = _largest(stats.worst_units, float(units.amax()))
    stats.not_of_out += int((codes != quantize_fp8(normed, twin.params.out_scale_value).codes).sum())
    stats.total_bytes += codes.numel()
    stats.own_equal_bytes += int((codes == twin.codes_of(rows)).sum())
    stats.equal_bytes += int((codes == ref_codes).sum())
    stats.finite = (
        stats.finite
        and bool(torch.isfinite(conv_rows.float()).all())
        and bool(torch.isfinite(rows.float()).all())
        and bool(torch.isfinite(recurrent).all())
        and bool(torch.isfinite(normed.float()).all())
        and bool(((codes & 0x7F) != 0x7F).all())  # E4M3 has no infinity; these two codes are its NaN
    )
    # printed, never gated: one (sequence, value head) of the call -- its rows over the call's tokens, its state -- and one row
    sequences = int(slots.shape[0])
    forced = twin.forced_rows
    worst, (s, h) = _worst_ratio(rows.unflatten(0, (sequences, -1)).transpose(1, 2), forced.unflatten(0, (sequences, -1)).transpose(1, 2), 2)
    stats.cell_rows_rms = _worse(stats.cell_rows_rms, worst, f"layer {layer}, sequence {s}, value head {h}")
    worst, (s, h) = _worst_ratio(recurrent[slots], twin.forced_state, 2)
    stats.cell_state_rms = _worse(stats.cell_state_rms, worst, f"layer {layer}, sequence {s}, value head {h}")
    worst, (row,) = _worst_ratio(rows, forced, 1)
    stats.row_rms = _worse(stats.row_rms, worst, f"layer {layer}, row {row}")
    # ``<``: False for a ratio that is not a number
    stats.ok = (
        stats.finite
        and stats.conv_outside == 0
        and stats.conv_equal
        and stats.rows_rms < GDN_OP_BAND
        and stats.state_rms < GDN_OP_BAND
        and stats.null_equal
        and stats.outside == 0
        and stats.not_of_out == 0
    )


class PassTap:
    """The hook of a checked prompt pass (``Session.pass_tap``).  A block call of a pass whose row is a kernel row -- the
    plan of the pass that is running serves the block with a row that has a band of its own against the block's
    chain -- is made twice from the same state, by the block and by its twin, and judged in the band of that row
    (``BlockTap._judge``).  Which calls those are is read from the plan of every pass, never from the name of the
    session's stack: every session can be handed the hook, and one whose passes are chains alone is judged nowhere.
    ``forced`` says what the pass goes on with:

    * ``"provider"`` -- the block's own output and state, as in the run: the pass is the run's pass, and every call of
      a kernel row in it is judged from the state the pass itself left (teacher-forced);
    * ``"reference"`` -- the chain's: the pass goes on as a pass of reference chains alone.  What it leaves can then be
      held to reference decode steps byte for byte, while the kernel row is still called, and judged, at every layer
      -- from the chain's own state.  Where the twin is the chain itself, or says that it returns the chain's bytes
      (``returns_chain``), its result goes on; a twin written at a kernel's rounding points returns other bytes than
      the chain (the decode step's twins: ``torch_ref.AddNormQuantizeBracket``), so the chain is called once more
      from the same state and ITS result goes on.

    ``reference(tokens)`` is the plan of a pass of that chunk size on the reference stack.  A block on its chain's row, or
    on PyTorch's own (band ``same``), is called as it is and counted nowhere.  One sequence alone is not run here:
    no row of a pass names a class on which its entry is batch-invariant.

    A row-wise block of a pass (``ROW_WISE_BANDS``) is held in two bars beside its band: every row of every bf16 output
    of a call at a cosine above ``BLOCK_COSINE`` against the twin's row (gated), and the largest distance of an
    element against ``BLOCK_ABSOLUTE`` (printed).  A call that writes 4-bit codes is held at that cosine on the rows
    its codes stand for (``CODE_ROW_BANDS``), the twin's read through the twin's own bracket where the band's twin
    keeps one (``TIE_BRACKET_BANDS``).

    ``wrote`` keeps, per judged call that writes a pool of pages -- an attention layer in one call, whose twin keeps
    the position, the tokens per sequence and the sequences of the call (``terms``) --, the layer, the cache, and
    ONE copy of the rows the call's positions name, as the pass goes on with them.  A pass that goes on with the
    reference's results keeps them, the chain's rows: the comparison holds the end of the prompt to them, every
    byte, on its line **attention cache** (``_left_lines``).  A pass that goes on with the provider's keeps them
    where it is asked to (``rows=True``), the block's own rows: the checks of a run hold the end of the prompt to
    them, every byte, on their line **cache rows** (``_wrote_line``); asked for nothing it keeps none, and no line
    reads them.  The whole-cache copies a call is judged with are dropped when it returns: a checked prompt keeps
    its own rows once per attention layer, whatever the capacity of the session."""

    def __init__(self, session, reference, forced: str = "provider", on_demand=None, rows: Optional[bool] = None):
        if forced not in ("provider", "reference"):
            raise ValueError(f"a checked pass goes on with the provider's results or the reference's; got forced={forced!r}")
        self.session, self.reference, self.forced, self.on_demand = session, reference, forced, on_demand
        self.keeps = forced == "reference" if rows is None else bool(rows)  # whether ``wrote`` is filled
        self.stats: Dict[str, BlockStats] = {}
        self.rows: Dict[str, object] = {}
        self.blocks: Dict[str, object] = {}
        self.calls = 0
        self.wrote: List[tuple] = []

    def __call__(self, name, layer, block, operands):
        self.calls += 1
        plan = self.session._running
        row = plan.rows[name]
        if row.band == "same":  # the plan serves this block with its chain
            return block(*operands)
        with _comparing(block):
            return self._compared(name, layer, block, operands, plan, row)

    def _compared(self, name, layer, block, operands, plan, row):
        """One call of a kernel row and of its twin from the same state, judged in the band of the row -> what the pass
        goes on with (``forced``)."""
        chain = self.reference(plan.tokens)[name]
        ref = block.twin(chain)
        stats = self.stats.setdefault(name, BlockStats(row.band))
        self.rows[name], self.blocks[name] = row, block
        stats.calls += 1
        holders = BlockTap._state(block, operands)
        before = BlockTap._save(holders)
        out = block(*operands)
        compared = tuple(t.clone() for t in _tensors(block.compared(out)))
        after = BlockTap._save(holders)
        BlockTap._load(holders, before)
        handed = operands if self.on_demand is None else self.on_demand.operands(operands)
        try:
            ref_out = ref(*handed)
            ref_compared = _tensors(ref.compared(ref_out))
            BlockTap._judge(stats, compared, ref_compared, after, BlockTap._save(holders), layer, ref)
            if row.band in ROW_WISE_BANDS:
                _judge_rows(stats, compared, ref_compared)
            if row.band in CODE_ROW_BANDS:  # no bf16 output: the same bar on the rows the codes of the two stand for
                _judge_code_rows(stats, compared, ref_compared, ref)
        finally:  # every bar of the call is judged, or the comparison raised: what the twin kept for it has the rows of the pass
            _release(ref)
        if self.forced != "reference":  # the pass goes on from what the block left; with the reference's, from what the chain left
            BlockTap._load(holders, after)
        elif not (ref is chain or getattr(ref, "returns_chain", False)):  # a twin at the kernel's rounding points: the chain itself, from the same state
            BlockTap._load(holders, before)
            ref_out = chain(*handed)
        terms = getattr(ref, "terms", None)  # of the twin of a whole attention layer: the position, the tokens per sequence, the sequences of the call
        for holder in holders if self.keeps and getattr(terms, "sequences", None) is not None else ():
            for number, pool in enumerate(_tensors(holder)):
                if hasattr(holder, "keys") and pool.dim() == 4:  # the attention cache of the layer, a pool of pages: a position is written once
                    index = _pool_rows(pool, terms)
                    self.wrote.append((layer, holder, number, index, pool[index[:, 0], :, index[:, 1]].clone()))
        return ref_out if self.forced == "reference" else out


def _wrote_line(wrote: Sequence[tuple]) -> Tuple[bool, str]:
    """The line **cache rows** of a run's checks: the rows that the judged calls of the passes fed again wrote into a pool of
    pages (``PassTap.wrote``: one copy per call, as the pass went on with them -- the kernel row's own results) against
    the same rows of the same pool as they stand now, byte for byte.  The caller reads it behind the prompt and in
    front of the first step: a row that anything behind its call changed -- a later call, a later pass, the wiring
    of a pass -- fails the line, which names the layer of the first such row.  -> ``(ok, the line)``."""
    moved = [layer for layer, holder, number, index, left in wrote if not bytes_equal(_tensors(holder)[number][index[:, 0], :, index[:, 1]], left)]
    layers = len({layer for layer, *_ in wrote})
    kept = f"{sum(int(left.shape[0]) for *_, left in wrote):,} pool rows of {layers} attention layer{'s' if layers != 1 else ''}"
    if moved:
        text = f"a row a pass wrote is no longer as its call left it, at layer {moved[0]} ({kept} read behind the prompt)"
    else:
        text = f"every row a judged call wrote into the cache of its layer is, behind the prompt, byte for byte what the call left there ({kept})"
    return not moved, f"  cache rows        the prompt's passes: {text}    {_verdict(not moved)}"


@contextlib.contextmanager
def _comparing(block):
    """Around a call a check compares: a block that keeps tensors of a call for the comparison alone (``comparing`` /
    ``release``: ``fe.GdnPromptEntriesBlock``) keeps them inside and holds none behind it, whether the call and the
    comparison ended or raised.  Any other block is called as it is."""
    release = getattr(block, "release", None)
    if release is None:
        yield
        return
    block.comparing = True
    try:
        yield
    finally:
        block.comparing = False
        release()


def _judge_rows(stats: BlockStats, out, ref) -> None:
    """The bars of a row-wise block of a prompt pass beside its band: of every bf16 output of a call, the smallest cosine of
    one row against the same row of the twin, in fp64 -- gated above ``BLOCK_COSINE`` -- and the largest distance of an
    element with the count of those beyond ``BLOCK_ABSOLUTE``, which are printed and gate nothing.  A row that is the
    twin's byte for byte is at 1: a row of zeros has no angle.  A cosine that is not a number fails the bar and stays
    the block's figure: no later output or call that holds replaces it.  A bf16 output of the twin with nothing of the
    call in its place, or with a tensor of another shape or dtype there, is held to no row: it is counted and fails
    the bar too."""
    for index, r in enumerate(ref):
        if r.dtype != torch.bfloat16:
            continue
        o = out[index] if index < len(out) else None
        if o is None or o.dtype != torch.bfloat16 or o.shape != r.shape:  # no row of this output of the twin is held to anything
            stats.row_unheld += 1
            continue
        a, b = o.double().flatten(1), r.double().flatten(1)
        cosine = (a * b).sum(-1) / (a.square().sum(-1).sqrt() * b.square().sum(-1).sqrt())
        cosine = torch.where((a == b).all(-1), torch.ones_like(cosine), cosine)
        smallest = float("nan") if bool(torch.isnan(cosine).any()) else float(cosine.min())
        distance = (a - b).abs()
        stats.row_outputs += 1
        stats.row_cosine = float("nan") if math.isnan(smallest) or math.isnan(stats.row_cosine) else min(stats.row_cosine, smallest)
        stats.row_distance = _largest(stats.row_distance, float(distance.amax()))
        stats.row_beyond += int((distance > BLOCK_ABSOLUTE).sum())
    stats.ok = stats.ok and stats.row_cosine > BLOCK_COSINE and not stats.row_unheld  # False for a NaN


def _judge_code_rows(stats: BlockStats, out, ref, twin) -> None:
    """The cosine bar of a pass on a call that writes 4-bit codes with their block scales and no bf16 output
    (``CODE_ROW_BANDS``): the rows the codes of ``out`` stand for against the rows the twin's stand for (``_code_rows``,
    ``_judge_rows``).  In a band of ``TIE_BRACKET_BANDS`` the twin's codes are read through the twin's own bracket first
    (``_at_ties``); in every other band they are the bytes the twin returned."""
    if stats.band in TIE_BRACKET_BANDS:
        ref = _at_ties(stats, out, ref, twin)
    _judge_rows(stats, _code_rows(out), _code_rows(ref))


def _at_ties(stats: BlockStats, out, ref, twin) -> tuple:
    """The twin's packed codes and block scales of a call as the cosine bar of a pass reads them where the twin lists two
    codes for an element (``TIE_BRACKET_BANDS``).  ``twin.second_code`` is, per element, the second code of the twin's
    bracket under the block scales the twin returned; the twin returned the first, and where its scaled value is not
    within the encode scale's bound of a rounding midpoint the two are one code.  An element stands at the code of
    ``out`` where all three hold: that code is the twin's second code, the twin returned another one, and the
    element's block has the twin's scale byte in ``out``.  Such codes are counted (``row_ties``), call by call of a
    pass.  Every other element stands at the code the twin returned -- under the twin's block scales, whatever
    ``out`` holds in their place: a code
    outside the bracket is held to that code, and so is every code of a block whose scale byte is not the twin's --
    under another scale the same nibble is another value.  A call without such an element is handed the twin's bytes
    themselves, so its figure is the one of the bytes alone.  So are a twin that keeps no second code and outputs
    that are not two pairs of one shape: the band has failed such a call."""
    from .weights import BLOCK

    second = getattr(twin, "second_code", None)
    if second is None or len(out) != 2 or len(ref) != 2 or any(o.shape != r.shape or o.dtype != r.dtype for o, r in zip(out, ref)):
        return ref
    (packed, scales), (ref_packed, ref_scales) = out, ref
    if packed.dim() != 2 or scales.dim() != 2 or tuple(second.shape) != (packed.shape[0], 2 * packed.shape[1]) or second.shape[1] != BLOCK * scales.shape[1]:
        return ref
    codes, first = (torch.stack((p & 0xF, p >> 4), dim=-1).flatten(-2) for p in (packed, ref_packed))  # one code per element, the even element first
    taken = (codes == second) & (codes != first) & (scales == ref_scales).repeat_interleave(BLOCK, dim=-1)
    count = int(taken.sum())
    if not count:
        return ref
    stats.row_ties += count
    read = torch.where(taken, codes, first)
    return (read[..., 0::2] | (read[..., 1::2] << 4), ref_scales)


def _code_rows(out) -> tuple:
    """The rows the 4-bit output of a call stands for, as the bars of a pass are handed them (``CODE_ROW_BANDS``): ``out`` is
    the packed codes and their block scales, row by row; -> one bf16 tensor ``[rows, width]``, every code times the scale
    of its block of sixteen -- exact in bf16 (``weights.dequantize``).  The static scale of the call is left out: it
    multiplies every element of the block's rows and of its twin's alike, so the cosine of a row is the same with it.
    A block scale that is no finite value gives rows that are not numbers, and the bar fails them.  Anything else than
    such a pair gives no rows: the band of the row has failed that call."""
    from .weights import BLOCK, _block_values

    if len(out) != 2 or any(t.dtype != torch.uint8 or t.dim() != 2 for t in out) or 2 * out[0].shape[1] != BLOCK * out[1].shape[1]:
        return ()
    packed, scales = out
    return (_block_values(packed, scales),)


class _CallMarks:
    """The hook of a traced prompt pass: every block call is ended by a host read of ``census.CALL_MARK_BYTES`` bytes, so
    that the launch records of the pass can be cut into its calls (``census.split_calls``)."""

    def __init__(self, device):
        self.mark = torch.zeros(census.CALL_MARK_BYTES, dtype=torch.uint8, device=device)

    def __call__(self, name, layer, block, operands):
        out = block(*operands)
        self.mark.cpu()
        return out


#: the rows x layers of the pass a kernel check traces, at most.  The chains of a pass launch token by token, and the profiler keeps a record of
#: every launch: about 44 a row and layer in a two-layer pass of 8,192 rows.  32,768 is a pass of 8,192 rows at four layers, the largest a GPU
#: cell has traced; the published 64 layers at 8,192 rows would be sixteen times that
TRACED_PASS_ROW_LAYERS = 32_768


def pass_kernel_check(session: Session, prompt: Optional[torch.Tensor] = None, parts: Optional[Sequence[tuple]] = None) -> Tuple[str, str, List[str]]:
    """The kernel check of ONE prompt pass of ``session``, traced on its own: ``(PASS | FAIL | NOT OBSERVED, why not
    observed, lines)``.  ``prompt`` ``[sequences, tokens]`` and the ``parts`` it was fed in default to those the session
    kept.  The session is reset, the first part of the prompt that is a pass -- two tokens per sequence or more -- is
    fed once under the profiler, from position 0 and with every block call ended by a host read of the check's own,
    and its launch records are held call by call to the rows of the pass's plan (``census.TracedPass``): every kernel
    one a pattern names and one of its call's block, every call of an operation with an engine of its own at least
    one kernel of that engine -- named and counted on the lines below, printed and never gated.  A prompt whose first
    part is a decode step has no pass at position 0, and nothing is observed.  Leaves the session reset.

    The traced pass has ``TRACED_PASS_ROW_LAYERS`` rows x layers at most: of a longer part its first tokens are traced,
    as a pass of their own from position 0, and the line names both counts.  What the check holds is the wiring of a
    pass -- which kernels each block call launches -- and that is the same at every size; which kernels the engine of
    an operation plans for a call's shape is printed, never gated, so the lines of a shortened pass are those of its
    own shape.  Of a session with a drafter the pass is traced alone: the drafter's call behind a pass runs on a plan of
    its own, and its launches are no launches of a block of the pass."""
    record = session.prompt_record
    prompt = record.prompt if prompt is None else prompt
    parts = list(record.parts if parts is None else parts)
    label = "  kernels, a pass   "

    def unobserved(reason: str) -> Tuple[str, str, List[str]]:
        return census.NOT_OBSERVED, reason, [f"{label}of a prompt pass not observed: {reason}    {census.NOT_OBSERVED}"]

    if prompt is None or not parts or parts[0][0] != 0 or parts[0][1] < 2:
        return unobserved("the first part of the prompt is no pass at position 0")
    most = max(2, TRACED_PASS_ROW_LAYERS // (session.sequences * len(session.model.geometry.layer_kinds)))
    tokens = min(parts[0][1], most)
    traced_of = (
        "" if tokens == parts[0][1] else f", the first of the {parts[0][1]:,} of the part: a traced pass has {TRACED_PASS_ROW_LAYERS:,} rows x layers at most"
    )
    ids = prompt[:, :tokens].contiguous()
    session.reset(fresh=True)
    plan = session.pass_plan(tokens)  # its first use, where this size has not run, comes before the traced window
    launches: list = []
    session.pass_tap = _CallMarks(session.device)

    def traced_pass(_) -> None:
        if session.drafter is None:
            session._feed_parts(ids, [(0, tokens)], python=True)
        else:  # the pass alone: the drafter's call behind it is no block of the pass's plan, and none of its launches is held to that plan
            session._running = plan
            session.model.prompt_pass(session._pass_call, session.weights, session.state, ids.reshape(-1), tokens)

    try:
        _, reason = trace_steps(traced_pass, 1, session.device, records=launches)
    finally:
        session.pass_tap = None
        session.reset(fresh=True)
    traced = census.TracedPass.of(census.expected(plan, session.pass_model), launches, "" if launches else reason)
    status, sentences = traced.judge()
    lines = [f"{label}{traced.summary()} ({session.sequences} x {tokens} tokens{traced_of})    {status}"]
    lines += [f"    kernels of a pass: {sentence}" for sentence in sentences]
    lines += [f"    {detail}" for detail in traced.details()]
    return status, traced.missing if status == census.NOT_OBSERVED else "", lines


def _judge_norm(stats: BlockStats, out, ref, twin) -> None:
    """One call of the add + RMSNorm + quantise entry against its twin (band ``add_norm_quant``): ``out`` / ``ref`` are the
    compared outputs of the two in the order the twin names (``twin.outputs``); the twin keeps the bf16 bracket of the
    normalised value and the quantisation of the call.  The residual stream the call updated in place is one of the
    outputs, so the state is not judged a second time."""
    from .providers import torch_ref
    from .weights import BLOCK, quantize_fp8

    if getattr(twin, "bracket", None) is None:  # a table that names this band for a block whose twin is another chain
        raise ValueError("the band add_norm_quant is judged against the norm at the kernel's rounding points: the block's twin keeps no bracket")
    names = tuple(twin.outputs)
    if len(out) != len(names) or len(ref) != len(names):
        stats.outside += 1  # the call wrote other outputs than the form of its site names: nothing can be compared
        stats.ok = False
        return
    got, quant = dict(zip(names, out)), twin.quant
    nearest, other, margin = twin.bracket
    loose = margin <= NORM_MARGIN_ULP32  # where the kernel's fp32 value may lie on the other side of the midpoint
    stats.state_equal = stats.state_equal and bytes_equal(got["residual"], dict(zip(names, ref))["residual"])
    unheld = sum(r.numel() for name, o, r in zip(names, out, ref) if name != "residual" and o.shape != r.shape)
    if unheld:  # an output of other rows than the twin's is held to none of its elements: no row against one is no element at all
        stats.outside += unheld  # the elements of the twin's outputs the call was not held to
        stats.ok = False
        return
    if "normed" in got:
        y = got["normed"]
        bits, at_nearest, at_other = torch_ref._bf16_bits(y), torch_ref._bf16_bits(nearest), torch_ref._bf16_bits(other)
        same, second = bits == at_nearest, bits == at_other
        stats.finite = stats.finite and bool(torch.isfinite(y).all())
        stats.elements += y.numel()
        stats.other_value += int((~same & second).sum())
        stats.outside += int((~same & ~second).sum())
        stats.off_nearest += int((~same & second & ~loose).sum())
    if "codes" in got and "scales" not in got:  # 8-bit codes
        codes, of_nearest, of_other = got["codes"], quantize_fp8(nearest, quant.scale).codes, quantize_fp8(other, quant.scale).codes
        same, second = codes == of_nearest, codes == of_other
        stats.finite = stats.finite and bool(((codes & 0x7F) != 0x7F).all())  # E4M3 has no infinity; these two codes are its NaN
        stats.total_bytes += codes.numel()
        stats.equal_bytes += int(same.sum())
        stats.outside += int((~same & ~second).sum())
        stats.off_nearest += int((~same & second & ~loose).sum())
        if "normed" in got:  # the codes are those of the bf16 rows the same launch wrote
            stats.not_of_out += int((codes != quantize_fp8(got["normed"], quant.scale).codes).sum())
    if "scales" in got:  # 4-bit codes with their block scales, row by row
        packed, scales = got["codes"], got["scales"]
        a, b = nearest.float().abs(), other.float().abs()
        firm = torch.where(loose, torch.minimum(a, b), a).unflatten(-1, (-1, BLOCK)).amax(-1)  # the smallest and the largest block
        high = torch.where(loose, torch.maximum(a, b), a).unflatten(-1, (-1, BLOCK)).amax(-1)  # maximum the bracket admits
        low_scale, high_scale = torch_ref.nvfp4_block_scales(firm, quant.scale), torch_ref.nvfp4_block_scales(high, quant.scale)
        of_nearest = torch_ref.nvfp4_block_scales(a.unflatten(-1, (-1, BLOCK)).amax(-1), quant.scale)
        stats.finite = stats.finite and bool(((scales & 0x7F) != 0x7F).all())
        stats.total_bytes += scales.numel()
        stats.equal_bytes += int((scales == of_nearest).sum())
        stats.outside += int(((scales != low_scale) & (scales != high_scale)).sum())
        codes = torch.stack((packed & 0xF, packed >> 4), dim=-1).flatten(-2)  # one nibble per element, the even element first
        low, top = torch_ref.nvfp4_code_bracket(nearest, scales, quant.scale)  # under the block scales the kernel stored
        low_other, top_other = torch_ref.nvfp4_code_bracket(other, scales, quant.scale)
        same, second = (codes == low) | (codes == top), (codes == low_other) | (codes == top_other)
        stats.total_bytes += codes.numel()
        stats.equal_bytes += int(same.sum())
        stats.outside += int((~same & ~second).sum())
        stats.off_nearest += int((~same & second & ~loose).sum())
    stats.ok = stats.finite and stats.outside == 0 and stats.off_nearest == 0 and stats.not_of_out == 0 and stats.state_equal


#: the bands of a kernel that writes 8-bit codes with one scale per row, formed from the row, behind ONE rounding to bf16
ROW_SCALED_BANDS = ("norm_row_fp8", "gate_row_fp8")


def _judge_row_scaled(stats: BlockStats, out, ref, twin) -> None:
    """One call of an entry that rounds its rows ONCE to bf16 and writes, per row, the 8-bit codes and the fp32 scale it
    formed from the row, against its twin (bands ``norm_row_fp8``, ``gate_row_fp8``).  ``out`` / ``ref`` are the compared
    outputs of the two in the order the twin names (``twin.outputs``: the codes, the row scales and, for a call that
    updates the residual stream, that stream).  The twin keeps the bf16 bracket of every value; the distance from the
    midpoint beyond which the kernel's contract names the nearest value is the twin's where it keeps one per element
    (``twin.limit``: the gate's, which grows with the gate), else the norm's.

    The kernel's bf16 rows are not stored, so the statement is made on what is: a row's scale is the rule's scale of the
    smallest or of the largest row maximum the bracket admits (the two are equal or adjacent bf16 values), and under the
    kernel's OWN scale every code is that of the nearest value, or of the other one where the value is inside the margin."""
    from .providers import torch_ref

    if getattr(twin, "bracket", None) is None:  # a table that names this band for a block whose twin is another chain
        raise ValueError(f"the band {stats.band} is judged against the block at the kernel's rounding points: the block's twin keeps no bracket")
    names = tuple(twin.outputs)
    got, want = dict(zip(names, out)), dict(zip(names, ref))
    # other outputs than the twin names, or codes or scales of other rows than the twin's (a scale per row, in either shape): nothing can be compared
    if len(out) != len(names) or len(ref) != len(names) or out[0].shape != ref[0].shape or got["scales"].numel() != want["scales"].numel():
        stats.outside += 1
        stats.ok = False
        return
    nearest, other, margin = twin.bracket
    limit = getattr(twin, "limit", None)
    loose = margin <= (NORM_MARGIN_ULP32 if limit is None else limit)  # where the kernel's fp32 value may lie on the other side of the midpoint
    codes, scales = got["codes"], got["scales"].reshape(-1)
    a, b = nearest.float().abs(), other.float().abs()
    low = torch_ref.fp8_row_scale(torch.where(loose, torch.minimum(a, b), a).amax(dim=1))  # of the smallest row maximum the bracket admits
    high = torch_ref.fp8_row_scale(torch.where(loose, torch.maximum(a, b), a).amax(dim=1))  # ... and of the largest
    admitted = (scales == low) | (scales == high)
    of_nearest, of_other = torch_ref.fp8_row_codes(nearest, scales), torch_ref.fp8_row_codes(other, scales)  # under the scales the kernel stored
    same, second = codes == of_nearest, codes == of_other
    stats.finite = stats.finite and bool(((codes & 0x7F) != 0x7F).all()) and bool(torch.isfinite(scales).all())  # E4M3 has no infinity
    stats.blocks += scales.numel()
    stats.blocks_equal += int((scales == want["scales"].reshape(-1)).sum())
    stats.total_bytes += codes.numel()
    stats.equal_bytes += int(same.sum())
    stats.outside += int((~admitted).sum()) + int((~same & ~second).sum())
    stats.off_nearest += int((~same & second & ~loose).sum())
    if "residual" in got:
        stats.state_equal = stats.state_equal and bytes_equal(got["residual"], want["residual"])
    stats.ok = stats.finite and stats.outside == 0 and stats.off_nearest == 0 and stats.state_equal


def _judge_row_quantize(stats: BlockStats, out, ref, twin) -> None:
    """One call of the 4-bit row quantise entry against its twin (band ``row_quantize_fp4``): ``out`` / ``ref`` are the packed
    codes and the block scales of the two, row by row; the twin keeps the two codes of every element's bracket under its
    own block scales.  A block scale is the twin's byte or outside; a code is one of the two of its bracket or outside."""
    bracket = getattr(twin, "bracket", None)
    if bracket is None:  # a table that names this band for a block whose twin is another chain
        raise ValueError("the band row_quantize_fp4 is judged against the quantisation at the kernel's rounding points: the block's twin keeps no bracket")
    low, high = bracket
    if len(out) != 2 or len(ref) != 2 or out[1].shape != ref[1].shape or 2 * out[0].numel() != low.numel():
        stats.outside += 1  # other outputs than the packed codes and the block scales of the call's rows: nothing can be compared
        stats.ok = False
        return
    (packed, scales), of_twin = out, ref[1]
    codes = torch.stack((packed & 0xF, packed >> 4), dim=-1).flatten(-2)  # one nibble per element, the even element first
    first, second = codes == low, codes == high
    stats.finite = stats.finite and bool(((scales & 0x7F) != 0x7F).all())  # E4M3 has no infinity; these two codes are its NaN
    stats.blocks += scales.numel()
    stats.blocks_equal += int((scales == of_twin).sum())
    stats.total_bytes += codes.numel()
    stats.equal_bytes += int(first.sum())
    stats.second_codes += int((~first & second).sum())
    stats.outside += int((scales != of_twin).sum()) + int((~first & ~second).sum())
    stats.ok = stats.finite and stats.outside == 0


def _judge_prepare(stats: BlockStats, out, ref, state, ref_state, twin) -> None:
    """One call of the attention preparation entry against its twin (band ``attention_prepare``): ``out`` / ``ref`` are the
    queries and the gates of the two, ``state`` / ``ref_state`` the pool of the layer's cache as each left it; the twin
    keeps the band of every rotated element, the key rows it wrote and the position of the call.  The rows of the pool
    the call's positions name are formed here from host integers -- the position and the tokens per sequence of the
    call, the sequences of the step and the shape of the pool -- and from no table and no accessor of the cache."""
    from .providers import torch_ref

    terms = getattr(twin, "terms", None)
    if terms is None:  # a table that names this band for a block whose twin is another chain
        raise ValueError(
            "the band attention_prepare is judged against the preparation at the kernel's rounding points: the block's twin keeps no band of its rotated elements"
        )
    pools = [tensors[0] for tensors in (*state, *ref_state) if len(tensors) == 1 and tensors[0].dim() == 4]
    if len(out) != 2 or len(ref) != 2 or any(o.shape != r.shape for o, r in zip(out, ref)) or len(pools) != 2 or pools[0].shape != pools[1].shape:
        stats.outside += 1  # other outputs than the queries and the gates, or a cache that is no pool of pages: nothing can be compared
        stats.ok = False
        return

    def held(got, want, band) -> int:
        """The elements of ``got`` outside ``|got - want| <= unit(the larger magnitude) + band``; a value that is not finite is outside."""
        g, w = got.double(), want.double()
        stats.finite = stats.finite and bool(torch.isfinite(g).all())
        stats.elements += g.numel()
        stats.other_value += int((torch_ref._bf16_bits(got) != torch_ref._bf16_bits(want)).sum())
        return int((~((g - w).abs() <= torch_ref.bf16_unit(torch.maximum(g.abs(), w.abs())) + band)).sum())  # element by element: outside for a NaN

    (q, gate), (q_ref, gate_ref) = out, ref
    stats.outside += held(q, q_ref, terms.q_band)
    stats.gates_equal = stats.gates_equal and bytes_equal(gate, gate_ref)
    pool, ref_pool = pools
    tokens, page, width = terms.tokens, int(pool.shape[2]), int(pool.shape[-1]) // 2
    sequences = int(q.shape[0]) // tokens
    pages = int(pool.shape[0]) // sequences  # of one sequence: sequence i owns the pages i * pages .. (i + 1) * pages - 1
    at = [(sequence * pages + (terms.position + token) // page, (terms.position + token) % page) for sequence in range(sequences) for token in range(tokens)]
    index = torch.tensor(at, dtype=torch.long, device=pool.device)  # the row of the pool of every row of the step, in the step's order
    written = pool[index[:, 0], :, index[:, 1]]  # [rows, key / value heads, 2 * head width]
    stats.keys_outside += held(written[..., :width], terms.k, terms.k_band)
    stats.values_equal = stats.values_equal and bytes_equal(written[..., width:], terms.v)
    # the gate rows and the value rows are bit copies of the call's operand, which the twin copies too: a NaN or an infinity
    # there is the twin's byte, so the two comparisons above do not see it
    stats.finite = stats.finite and bool(torch.isfinite(gate).all()) and bool(torch.isfinite(written[..., width:]).all())
    rest = torch.ones(pool.shape[0], page, dtype=torch.bool, device=pool.device)
    rest[index[:, 0], index[:, 1]] = False
    stats.state_equal = stats.state_equal and bytes_equal(pool.transpose(1, 2)[rest], ref_pool.transpose(1, 2)[rest])
    stats.ok = stats.finite and stats.outside == 0 and stats.keys_outside == 0 and stats.gates_equal and stats.values_equal and stats.state_equal


def _judge_attention_core(stats: BlockStats, out, ref, twin) -> None:
    """One call of a library attention kernel that documents no numerics contract against its twin (band
    ``attention_bf16_weights``): ``out`` is the kernel's output and ``ref`` the reference chain's bytes, ``[rows, heads *
    D]`` bf16 each; the twin keeps the chain of every element before its rounding to bf16 and the weighted magnitude of
    the values it attends to, both in fp64.  The bound, the distance and the comparison are formed in fp64, element by
    element; the spacing is the chain's own.  The largest share of its bound an element used is kept with the chain and
    the spread of that element: printed, not gated."""
    from .providers import torch_ref

    if getattr(twin, "bound", None) is None:  # a table that names this band for a block whose twin is another chain
        raise ValueError(
            "the band attention_bf16_weights is judged against the reference chain with the operand terms of its bound: the block's twin keeps no such terms"
        )
    chain, spread = twin.bound
    if len(out) != 1 or len(ref) != 1 or out[0].dtype != torch.bfloat16 or out[0].shape != ref[0].shape or out[0].shape != chain.shape:
        stats.outside += 1  # other outputs than the one bf16 tensor of the chain's shape: nothing can be compared
        stats.ok = False
        return
    got = out[0].double()
    spacing = torch_ref.bf16_unit(chain.abs().clamp_min(torch.finfo(torch.float32).tiny))  # of two neighbouring bf16 values at |chain|
    bound = ATTENTION_BAND_COEFFICIENT * (ATTENTION_WEIGHT_TERM * (spread + chain.abs()) + ATTENTION_SPACINGS * spacing)
    distance = (got - chain).abs()
    stats.finite = stats.finite and bool(torch.isfinite(got).all())
    stats.elements += got.numel()
    stats.other_value += int((torch_ref._bf16_bits(out[0]) != torch_ref._bf16_bits(ref[0])).sum())
    inside = (distance <= bound) & torch.isfinite(bound)  # element by element: a NaN is outside, and so is an element whose chain is not finite
    stats.outside += int((~inside).sum())
    share = (distance / bound).flatten()
    at = int(torch.where(torch.isnan(share), torch.full_like(share, float("inf")), share).argmax())  # an element that is no number comes first
    worst = float(share[at])
    if math.isnan(worst) or worst > stats.worst_share or stats.elements == got.numel():  # (a NaN stays; the first judged call's element is kept at any share)
        stats.worst_share, stats.worst_at = worst, (float(chain.flatten()[at]), float(spread.flatten()[at]))
    stats.ok = stats.finite and stats.outside == 0


def _judge_swiglu(stats: BlockStats, out, ref, twin) -> None:
    """One call of the fused 4-bit gate / up entry against its twin (band ``swiglu_fp4``): ``out`` are the packed codes and
    the block scales the kernel wrote, row by row; ``ref`` the same of the fp64 chain at the kernel's rounding points; the
    twin keeps the fp64 value of every element with its error bound and the quantisation of the call."""
    from .providers import torch_ref
    from .weights import BLOCK, E2M1_MAX, _e2m1_values, _e4m3_values

    if getattr(twin, "bound", None) is None:  # a table that names this band for a block whose twin is another chain
        raise ValueError("the band swiglu_fp4 is judged against the gate / up step with its error bound: the block's twin keeps no bound")
    if len(out) != 2 or len(ref) != 2 or any(o.shape != r.shape for o, r in zip(out, ref)):
        stats.outside += 1  # the call wrote other outputs than packed codes with their block scales: nothing can be compared
        stats.ok = False
        return
    (packed, scales), (ref_packed, ref_scales) = out, ref
    value, error = twin.bound
    scale = torch_ref.nvfp4_global_scale(twin.quant.scale, value.device).double()  # the one element the kernel reads
    largest, spread = (t.unflatten(-1, (-1, BLOCK)).amax(-1) for t in (value.abs(), error))
    slack = torch_ref.SWIGLU_SCALE_SLACK
    low = torch_ref.e4m3_nearest(scale * (largest - spread).clamp(min=0) / E2M1_MAX * (1.0 - slack))
    high = torch_ref.e4m3_nearest(scale * (largest + spread) / E2M1_MAX * (1.0 + slack))
    stats.finite = stats.finite and bool(((scales & 0x7F) != 0x7F).all())  # E4M3 has no infinity; these two codes are its NaN
    stats.blocks += scales.numel()
    stats.blocks_equal += int((scales == ref_scales).sum())
    stats.outside += int(((scales < low) | (scales > high)).sum())
    step = (_e4m3_values(scales, torch.float64) / scale).repeat_interleave(BLOCK, dim=-1)  # of the block scale the kernel stored
    nibbles = torch.stack((packed & 0xF, packed >> 4), dim=-1).flatten(-2)  # one code per element, the even element first
    codes = _e2m1_values(nibbles, torch.float64)
    half = torch.where(codes.abs() < 2, 0.25, torch.where(codes.abs() < 4, 0.5, 1.0))  # half the step between two codes there
    bound = half * step + (value.abs() + error - E2M1_MAX * step).clamp(min=0) + error
    distance = (codes * step - value).abs()
    stats.total_bytes += nibbles.numel()
    stats.equal_bytes += int((nibbles == torch.stack((ref_packed & 0xF, ref_packed >> 4), dim=-1).flatten(-2)).sum())
    stats.outside += int((~(distance <= bound)).sum())  # element by element: outside for a NaN
    stats.worst_share = _largest(stats.worst_share, float((distance / bound).amax()))
    stats.ok = stats.finite and stats.outside == 0


def logits_band(model) -> Tuple[Optional[float], str]:
    """The logits band of ``model`` as ``token_check`` takes it: ``(band_units, reported)``.

    ``band_units`` is what the family declares for the model, in bf16 units of the largest reference logit
    (``model.logits_band_units``; ``None``: no band).  ``reported`` is empty where that band is a gate.  A family
    validates its band up to a layer count (``model.logits_band_layers``; a family that names none holds its band at
    every depth): for a deeper model ``reported`` is the clause that says so, the distance is printed beside the band
    and held to nothing, and the greedy tokens stay gated by the band's margin rule."""
    units = model.logits_band_units
    if units is None:
        return None, ""
    validated, layers = getattr(model, "logits_band_layers", None), len(model.geometry.layer_kinds)
    if validated is None or layers <= validated:
        return float(units), ""
    return float(units), f"a gate up to {validated} layers: at {layers} layers the distance is reported and the greedy tokens stay gated"


def token_check(
    logits: torch.Tensor,
    ref_logits: torch.Tensor,
    ids: torch.Tensor,
    ref_ids: torch.Tensor,
    band_units: Optional[float],
    reported: str = "",
    kept_out: Optional[tuple] = None,
) -> Tuple[bool, str]:
    """The end-to-end check of a run's greedy tokens against the reference stack's: ``(held, the text of its line)``.

    ``band_units`` is the declared logits band in bf16 units of the largest reference logit of the run.  The check holds when
    every logit is finite, the largest distance between the two stacks' logits is inside the band, and the token equals the
    reference's at every step whose reference margin exceeds ``LOGITS_FACTOR`` times the band.

    ``band_units=None`` is a model whose family declares no band: the line is then a reported one.  It holds when every
    logit of both stacks is finite; the distance is printed and judged against nothing.

    ``reported`` (``logits_band``) is a model deeper than its family validated the band at: the distance is printed beside
    the band and judged against nothing, with ``reported`` as the reason.  Every logit must still be finite and the token
    must still equal the reference's at every step the band's margin decides: a wrong token fails the line at any depth.

    ``kept_out`` (``Session.kept_out``) is a run that keeps the end tokens out of its token choice, on both stacks: the
    margin that decides a step is then the reference's among the ids a token was chosen from (``sampling.without``),
    not between an end token and the token behind it.  The logits themselves are held as the heads wrote them."""
    a, r = logits.float(), ref_logits.float()
    finite = bool(torch.isfinite(a).all()) and bool(torch.isfinite(r).all())
    top = float(r.abs().amax()) if finite else float("nan")
    unit = 2.0 ** (math.frexp(top)[1] - 8) if top > 0.0 else float("nan")  # False for a NaN
    distance = float((a - r).abs().amax())
    measured = f"largest logit distance {distance:.4g} = {distance / unit:.2f} bf16 units of the largest logit"
    if band_units is None:
        return finite, measured + "  [no band is declared for this model: reported, gated on finite logits]" + ("" if finite else "; NON-FINITE LOGITS")
    band = band_units * unit
    decidable = margin(without(ref_logits, kept_out)) > LOGITS_FACTOR * band  # nowhere when the band is not a number
    wrong = int((decidable & ~(ids == ref_ids)).sum())
    count, near = int(decidable.sum()), int((~decidable).sum())
    held = finite and (bool(reported) or distance <= band) and wrong == 0
    text = (
        f"{count - wrong} of {count} decidable greedy tokens equal to the reference; {near} near-ties (margin not above {LOGITS_FACTOR:g} x the band); "
        f"{measured}  [band: {band_units:g} units = {band:.4g}, declared{'; ' + reported if reported else ''}]"
    )
    return held, text + ("" if finite else "; NON-FINITE LOGITS")


def _token_verdict(held: bool, band_units: Optional[float], reported: str) -> str:
    """The word a line that stands on ``token_check`` ends in: ``REPORTED`` where it held and its distance was held to no band
    -- the family declares none, or the model is deeper than the band is validated at (``logits_band``) --, else ``PASS``
    or ``FAIL``.  A distance that is judged against nothing is never printed as ``PASS``."""
    return "REPORTED" if held and (band_units is None or reported) else _verdict(held)


@dataclass
class Checks:
    lines: List[str]
    ok: bool
    judged: int = 0  # provider blocks compared with the reference; 0: every block of the run was the reference chain itself
    kernels: str = ""  # the kernel check, when it was asked for: PASS | FAIL | NOT OBSERVED
    unobserved: str = ""  # why the kernels were not observed
    on_demand: Optional[OnDemand] = None  # what the reference's copies of the weights the run keeps no copy of cost
    positions: Tuple[int, ...] = ()  # of a run with judged positions: the steps at which its blocks were held against the reference
    #: of a run whose steps were replays: the verdict of its ``recorded step`` lines as one word (``PASS``, or ``FAIL`` with
    #: what failed), how many steps were launched again from Python, and what ``digest`` gave of the state behind them
    recorded: str = ""
    recomputed: int = 0
    end_state: Optional[str] = None
    #: of a session with a drafter: the blocks of the drafter's plan a call of which was judged against its reference chain.
    #: What a run says was compared is read from here, never from the plan
    drafter_judged: Tuple[str, ...] = ()

    def text(self) -> str:
        return "\n".join(self.lines)


def _verdict(ok: bool) -> str:
    return "PASS" if ok else "FAIL"


#: ``run_checks(kernels=DEFERRED)``: the kernel check of this run is made later, by its caller, behind a traced request that has
#: not run yet (``kernel_check``); ``Checks.kernels`` then holds this word and the caller prints no verdict before that check
DEFERRED = "DEFERRED"


#: what a check that feeds the prompt of a session with draft tokens through decode steps says of one that fed it in passes
#: what ``speculative_checks`` answers a pair of sessions that would not feed the prompt the same way
OTHER_ROUTE = (
    "speculative_checks feeds the prompt of both sessions by the route of the session with draft tokens, in the parts its run fed: that session "
    "is on route {mine} and the session of one token per sequence on route {theirs} (tie_out.drafted_prompt_checks and "
    "tie_out.prompt_checks are the comparisons of the two routes)"
)
#: under ``replay`` and ``tokens`` of a run whose prompt was fed in prompt passes: what those two lines did not look at
PASSES_NOT_HELD = (
    "the prompt's passes: fed again by the route in the replay and by the reference stack, so a pass is not held to decode steps here "
    "(tie_out.prompt_checks holds it)"
)


def positions_text(positions: Sequence[int]) -> str:
    """Step positions as a run prints them: in ascending order, three or more consecutive ones as ``first-last``
    (``0-15, 63, 64, 312, 313``)."""
    runs: List[List[int]] = []
    for position in sorted(set(positions)):
        if runs and position == runs[-1][-1] + 1:
            runs[-1].append(position)
        else:
            runs.append([position])
    return ", ".join(f"{run[0]}-{run[-1]}" if len(run) > 2 else ", ".join(str(position) for position in run) for run in runs)


def changed_weights(weights) -> List[str]:
    """The weights a load keeps on their stored format alone (``alone`` of a family's weights: ``(block, layer, weight)``)
    whose stored bytes are no longer those of the load, each named by its block and layer: the loader's checksum of the
    weight against the same checksum taken now (``weights.Dequantized.intact``)."""
    return [block if layer is None else f"{block} of layer {layer}" for block, layer, weight in getattr(weights, "alone", ()) if not weight.intact()]


def stored_weights_line(count: int, before: List[str], after: List[str]) -> str:
    """The line of the checks about the ``count`` weights the run keeps on their stored format alone: whether each still
    holds the bytes of its load -- ``before`` and ``after`` name those that did not before the first checked pass and
    after the last reference pass.  The reference's copy of such a weight is made from these bytes, so a change fails the
    run and says what the block lines of the named weights are worth."""
    changed = list(dict.fromkeys((*before, *after)))
    text = f"  stored weights    {count - len(changed)} of {count} weights this run keeps on their stored format alone hold the bytes of their load"
    if not changed:
        return f"{text}, before the checks and after them: the reference's copies were made from what was loaded    PASS"
    when = [f"{name} ({'before the checks' if name in before else 'during the checks'})" for name in changed]
    return (
        f"{text}; written to since: {', '.join(when)}.  The reference's copy of such a weight was made from the changed bytes: "
        "its block was compared with a reference that moved with it    FAIL"
    )


def on_demand_line(cost: OnDemand, blocks=()) -> str:
    """The line of the checks that says what the reference's own copies cost (``weights.OnDemand``): how many were made of
    the weights of ``blocks`` -- those the run keeps on their stored format alone -- the largest one, which is what is held
    at a time, their bytes in all and the seconds they took.  It carries no verdict: it is a cost, in GiB (2^30 bytes)."""
    kept = ", ".join(blocks) or "some weights"
    return (
        f"  on demand         the reference read {cost.copies:,} bf16 copies of weights this run keeps on their stored format alone ({kept}): "
        f"each made for one call and dropped after it; the largest {cost.largest / GIB:.2f} GiB, {cost.bytes / GIB:.1f} GiB in all, "
        f"{cost.seconds:.1f} s of the checks (orientation only)"
    )


def recomputed_text(steps: int, prompt_tokens: int, page: Optional[int] = None, first: int = 0) -> str:
    """What the ``recorded step`` line of a replayed run says was recomputed: the replayed steps at positions 0 to ``steps -
    1`` launched again from Python from a fresh state, with what those positions are -- the prompt positions among them,
    the steps behind the prompt, which feed on their own token, and whether they cross the first page boundary of the
    attention cache (``page``: its positions; ``None``: a cache without pages).  ``first``: of a run whose prompt was
    fed in prompt passes, the tokens of that prompt -- the replayed steps are then those behind it, at the positions
    ``first`` to ``first + steps - 1``, launched again behind the prompt fed again by its route, and the boundary
    named is the first one a step of them begins a page at."""
    prompt = min(prompt_tokens, steps)
    parts = [f"behind a prompt of {first} tokens fed in prompt passes"] if first else [f"{prompt} prompt position{'s' if prompt != 1 else ''}"]
    if steps > prompt:
        own = steps - prompt
        parts.append(f"{own} step{'s' if own != 1 else ''} that feed{'s' if own == 1 else ''} on {'its' if own == 1 else 'their'} own token")
    border = None if page is None else -(-max(first, 1) // page) * page  # the first position at or behind ``first`` that begins a page behind page 0
    if border is not None and first + steps > border:
        parts.append(f"across the page boundary at position {border}")
    return f"the replayed steps at positions {positions_text(range(first, first + steps))} ({', '.join(parts)}) launched again from Python from a fresh state"


def tail_line(tail: Optional[tuple]) -> Tuple[bool, str]:
    """The line under ``recorded step``: what ``Session.read_tail`` read behind the replayed request -- ``(held, text)``.  A
    request whose tail was not read holds nothing: the part of a recorded step no recomputation from Python sees was
    then not looked at, and the line fails."""
    if tail is None:
        return False, "the step's own tail was not read behind the request (Session.read_tail): the ids buffer and the position rows were not held"
    ids, rows, position = tail
    buffer = "held the last chosen ids" if ids else "did NOT hold the last chosen ids"
    stood = (
        f"stood at position {position}, where the request left the state" if rows else f"did NOT stand at position {position}, where the request left the state"
    )
    return bool(ids and rows), f"behind the request the ids buffer {buffer} and the position rows {stood}"


def kernel_check(session: Session) -> Tuple[str, str, List[str]]:
    """The kernel check on what the session's traced pass kept: ``(PASS | FAIL | NOT OBSERVED, why not observed, lines)``.  A
    session whose traced pass kept no launch records (it was not asked to) has observed nothing."""
    traced = session.traced
    if traced is None:
        reason = "the traced pass kept no launch records"
        return census.NOT_OBSERVED, reason, [f"  kernels           not observed: {reason}    {census.NOT_OBSERVED}"]
    status, sentences = traced.judge()
    lines = [f"  kernels           {traced.summary()}    {status}"]
    lines += [f"    kernels: {sentence}" for sentence in sentences]
    recorded, text = traced.recorded_step()  # of a session that replays its step: the replayed steps against those launched from Python
    if recorded:
        lines.append(f"    {text}    {recorded}")
        if recorded == census.FAIL:
            status = census.FAIL
    lines += [f"    {detail}" for detail in traced.details()]
    return status, traced.unobserved if status == census.NOT_OBSERVED else "", lines


def _block_lines(tap: BlockTap, precision: str, what: str = "") -> Tuple[bool, int, List[str]]:
    """The ``blocks`` line of a checked pass and one line per judged block: ``(held, provider blocks judged, lines)``.
    ``what`` names the kind of step where a run has two (``"the prompt's decode steps: "``).  Behind them, for a row of
    a prompt pass that makes the gate values of a layer in one call, the line ``gate values`` (``_gate_value_lines``):
    ``held`` is of both."""
    if what and not tap.calls:  # a run of two kinds of step, and no step of this kind ran under the check: nothing was judged
        return True, 0, [f"  blocks            {what}no step of this kind was judged    REPORTED"]
    judged = {n: s for n, s in tap.stats.items() if s.band != "same"}
    blocks_ok = all(s.ok for s in judged.values())
    inside = sum(s.ok for s in judged.values())
    if judged:
        lines = [
            f"  blocks            {what}{inside} of {len(judged)} provider blocks inside their bands against the {precision}-accumulated "
            f"reference, teacher-forced    {_verdict(blocks_ok)}"
        ]
    else:  # a line that compares nothing cannot fail: it is not printed as a pass
        lines = [f"  blocks            {what}no provider block to judge: every block of this run is the reference chain itself    REPORTED"]
    for name, s in judged.items():
        lines.append(f"    {name:<22} {s.calls:>4} calls  {s.line()}  [band: {s.band}]  {_verdict(s.ok)}")
    for band in dict.fromkeys(s.band for s in judged.values()):  # each band's text once, on a line of its own
        lines.append(f"    band {band}: {BANDS[band]}")
    gates_ok, gate_lines = _gate_value_lines(judged, precision, what)  # of a row of a pass that makes its gate values in one call a layer
    return blocks_ok and gates_ok, len(judged), lines + gate_lines


def _batch_lines(tap: BlockTap, sequences: int, facts, what: str = "") -> Tuple[bool, List[str]]:
    """The ``batch invariance`` line of a checked pass of several sequences, and what an entry states beside it: ``(held,
    lines)``.  ``what`` names the kind of step where a run has two."""
    if what and not tap.calls:  # as for the blocks: no step of this kind ran under the check
        return True, [f"  batch invariance  {what}no step of this kind was judged    REPORTED"]
    cls = f"cc{facts.cc[0]}.{facts.cc[1]}"
    batch_ok, differs, gated = True, [], []
    for name, s in tap.stats.items():
        is_gate = cls in tap.rows[name].batch_invariant
        if is_gate:
            gated.append(f"{name} {'equal' if s.batch_equal == s.batch_calls else 'DIFFERS'} (gated)")
            batch_ok = batch_ok and s.batch_equal == s.batch_calls
        if s.batch_equal != s.batch_calls:
            differs.append(f"{name} ({s.batch_calls - s.batch_equal} of {s.batch_calls} calls)")
    gate_text = "; ".join(gated) if gated else f"no block is gated on {facts.class_text}"
    rest = f"{len(tap.stats) - len(differs)} of {len(tap.stats)} blocks equal" + (f"; differs: {', '.join(differs)}" if differs else "")
    verdict = _verdict(batch_ok) if gated else "REPORTED"
    rotation = f"one sequence alone vs among {sequences} (step t: sequence t mod {sequences})"
    lines = [f"  batch invariance  {what}{rotation}: {gate_text}; {rest}    {verdict}"]
    for name in tap.stats:  # what an entry itself states about one sequence alone and among several: printed beside the line
        note = getattr(tap.blocks[name], "batch_note", "")
        if note:
            lines.append(f"    {name}: {note}")
    return batch_ok, lines


def run_checks(
    session: Session,
    prompt_tokens: int,
    max_steps: Optional[int] = None,
    second_reference: bool = False,
    kernels: Optional[object] = None,  # True | False | DEFERRED; None: the session's own decision
    max_prompt_steps: Optional[int] = None,
    positions: Optional[Sequence[int]] = None,
    reach: Optional[int] = None,
    digest=None,
) -> Checks:
    """Replay, blocks, tokens and batch invariance for the run ``session`` has just recorded: its recorded steps, or the first
    ``max_steps`` of them (a long run of a deep model is checked on its first steps).  Leaves the session reset.

    ``kernels`` adds the kernel check on the traced pass the session made before this call (``Session.trace`` with launch
    records): a failure fails the run; kernels that could not be observed are reported, and ``Checks.unobserved`` says why.
    Left out, it is the session's own decision (``Session.check_kernels``): a session of a stack that always checks its
    kernels (the family's ``checked_stacks``) is checked without being asked, so no caller can print a verdict for such a run that never looked at its
    kernels.  For such a session ``kernels=False`` is refused.  ``kernels=DEFERRED`` is for a caller that traces after
    these checks (the performance mode: no profiler pass comes before its last timed request): no kernel line is printed
    here, ``Checks.kernels`` says ``DEFERRED``, and the caller makes the check itself behind its traced request
    (``kernel_check``) before it prints a verdict.

    ``positions`` are judged positions: steps of the recorded run, counted from 0, at which the blocks are held against
    the reference.  The run is then replayed up to the last of them -- past ``max_steps``, which stays the bound of the
    reference stack's own pass (``tokens``) -- with the block check and the batch-invariance check on at the judged
    positions alone and off at every other step; ``replay`` holds the ids and logits of every replayed step.  The first
    line of the checks then names the positions, and ``Checks.positions`` holds them: what was judged, for a caller that
    says so.  A position the run did not record is a ``ValueError``, never left out; so is a session built with
    ``draft_tokens=``.

    ``reach`` is for a run whose steps were replays of a recorded step (``Session.replays``): the recorded run is launched
    again from Python up to that step (exclusive) -- past ``max_steps``, which stays the bound of the block check and
    of the reference stack's own pass -- and every step of it is held to what the replay left, ids and logits, byte
    for byte.  So the recomputation can reach steps that feed on their own token and a page boundary of the attention
    cache where the block check covers the first steps alone; it ends at the last recorded step where the run
    recorded fewer.  Behind the prompt (``prompt_tokens``) a step is launched again as the loop launched it, on the
    ids the step in front of it chose, and the ids every step was fed are held with its logits and the ids it chose:
    a replayed step that was fed other ids than the step in front of it chose differs at that step.

    **A run that replayed its steps** has another first check line, named for what it is: ``recorded step``, the replayed
    steps launched again from Python from a fresh state, with the positions that were recomputed and, where it fails,
    the first step that differs; and under it the step's own tail, read behind the request (``Session.read_tail``):
    the ids buffer held the last chosen ids and the position rows stood where the request left the state.  A recorded
    step that does not compute what the same steps compute from Python fails the run.  The recomputation, the block
    check, the reference passes and the traced steps the kernel check judges are all launched from Python.

    ``digest`` (a function of a decode state) is called on the state the recomputation from Python leaves, where it
    recomputed every step the run recorded: ``Checks.end_state`` then holds what it returned, for a caller that holds
    the end state of a replayed request against it.

    ``second_reference`` runs the reference stack once more with the other accumulation precision (IEEE fp32 where the
    reference accumulates in fp64) and prints, beside the token check, how far that second reference is from the first and
    on how many greedy tokens the two agree.  It is a scale, printed and not gated: on a trained checkpoint with 4-bit
    activations two stacks that differ only in rounding end up tens of bf16 units apart (see the family's logits band).

    **A session built with ``draft_tokens=``** has two kinds of step, and its verify steps began on the state its prompt
    left: the whole recorded run is replayed from a zero state -- the prompt's decode steps (all of them, from the kept
    prompt), then the recorded verify steps with their kept counts.  The prompt's decode steps run under the block check
    of the decode plan (the first ``max_prompt_steps`` of them judged, the rest replayed; default: all), the verify steps
    under the block check of the verify plan; the reference sessions are built with the session's ``draft_tokens`` and
    replay the same run; ``replay`` and ``tokens`` cover the recorded prompt steps and the verify steps; the lines
    ``blocks`` and ``batch invariance`` are printed once per kind of step.  ``prompt_tokens`` is not read for such a
    session: its prompt is the one it kept.

    **With a drafter** the replay runs the drafter's passes again -- over the prompt, and in front of every verify step,
    which is fed the recorded window -- and ``replay`` holds the drafter's proposals of every recorded step beside the
    ids and logits.  The reference sessions have no drafter: they are fed the recorded windows.

    **A session built with ``draft_tokens=`` on route ``prompt-pass``** is both: its recorded verify steps stand behind a
    prompt that every replay feeds again by the route, in the parts the run fed it in.  The session's own replay feeds
    it as its run did -- with a drafter, the drafter's pass in front of every part and its one call behind every
    pass -- under :class:`PassTap`, as below; the drafter's blocks of the passes in front of the parts are judged
    with those of the steps, against the drafter's reference plan, and its call behind a pass, which runs on
    reference chains alone, has no block to judge.  The reference sessions are built with the session's
    ``draft_tokens`` on the same route and without a drafter -- the one kind of session with draft tokens and no
    drafter the route serves (``Session(on_demand=)``) -- and feed the same parts: their part of one token is the
    decode step of the prompt.  The first line names the verify steps and the parts; the line ``blocks`` of the
    prompt's decode steps is not printed (a part of one token is not judged here: the ``tokens`` line holds it), and
    the line under ``tokens`` says that no pass is held to decode steps here.

    **A session that fed its prompt in prompt passes** (route ``prompt-pass``) records the steps behind its prompt alone:
    ``max_steps``, ``positions`` and ``reach`` count those steps from 0, and ``prompt_tokens`` is not read -- the prompt
    is the one the session kept.  Every replay first feeds that prompt again by the route, in the parts the run fed
    it in and launched from Python: the session's own, and the reference stack's, whose session is built on the
    same route.  ``replay`` and ``tokens`` cover the row of every part with the steps.  Both sides then ran the same
    passes, so these checks do NOT hold a pass against decode steps -- a pass that is wrong is wrong alike on both
    -- and a line under ``tokens`` says so; :func:`prompt_checks` is the comparison that does.  Where a kernel row
    serves a block of the passes, the passes fed again run under :class:`PassTap`: every call of that block is
    judged in the band of its row against its twin, from the state the pass left, on ``blocks`` lines of their own
    (``the prompt's passes:``); a kernel row of the plan of a pass that was fed again, of a block the pass calls, and of
    which no call was judged fails the run on such a line, by the block's name (``_unjudged``).  That count is of
    block names over all the passes fed again: one judged call of a block pays for its name, whatever the layer and
    the size of its pass, and a row of band ``same`` and a part of one token owe nothing (``_unjudged`` states the
    reach); it is asked of a session of the route that kept a prompt, and of no other.  Where such a call
    writes a pool of pages -- an attention layer in one call, on the
    gated attention block -- the rows of its positions are kept once, as the call left them, and read again behind
    the prompt, in front of the first step: the line **cache rows** holds them byte for byte in these passes, which
    go on with the block's own results as the run's do, names the layer of a row that is no longer as its call left
    it, and fails the run (``_wrote_line``; it does not count in ``Checks.judged``).  A run without such a call
    prints no such line.  And with the kernel check one pass is traced on its own behind the steps' check
    (:func:`pass_kernel_check`, the lines ``kernels, a pass``) -- a kernel of it that is not its block's fails the
    run, and a pass that could not be observed makes the run's kernels not observed."""
    if kernels is None:
        kernels = session.check_kernels
    elif not kernels and session.stack in getattr(session.model, "checked_stacks", ()):
        raise ValueError(f"stack {session.stack} always checks its kernels: the check cannot be switched off")
    if positions is not None and session.draft_tokens is not None:
        raise ValueError("judged positions are steps of a decode run; a session built with draft_tokens= has two kinds of step")
    session._closed("run_checks")
    main = session.record
    steps = last = min(main.count, main.inputs.shape[0])  # ``steps``: of the reference stack's own pass; ``last``: the steps replayed here
    if max_steps is not None:
        steps = min(steps, max_steps)
    judged_at = None if positions is None else frozenset(positions)
    if judged_at and not 0 <= min(judged_at) <= max(judged_at) < last:  # a position that was asked for is judged, or the run says no
        raise ValueError(f"judged positions {positions_text(judged_at)}: the run recorded {last} steps, the positions 0 to {last - 1}")
    last = steps if judged_at is None else max(steps, max(judged_at, default=-1) + 1)
    if reach is not None:  # the recomputation of a replayed run reaches further than its block check; never past what was recorded
        last = max(last, min(int(reach), main.count, main.inputs.shape[0]))
    replays, tail = session.replays, session.tail  # read now: the session is reset below
    inputs, logits, ids = main.inputs[:last].clone(), main.logits[:last].clone(), main.outputs[:last].clone()
    accepted = list(main.accepted[:last])  # per step the tokens behind the first that the run kept: 0 for a decode step
    proposals = None if main.proposals is None else main.proposals[:steps].clone()  # of a session with a drafter: what it proposed
    # a session built with draft_tokens=: the prompt its verify steps stand on, whole, and what it recorded of the prompt's steps
    drafted = session.draft_tokens is not None
    # a session that fed its prompt in passes (route prompt-pass): the prompt, the parts it was fed in and one row per part.
    # Its record holds the steps behind the prompt alone, so no row of it is a prompt token
    routed = session.prefill_route == PROMPT_PASS
    with_prompt = drafted or routed  # the session keeps its prompt, and rows of what it was fed as
    prompt = session.prompt_record.prompt if with_prompt else None
    parts = list(session.prompt_record.parts) if routed else []
    if routed:  # no step of its record is a prompt token
        prompt_tokens = 0
    fed = 0 if prompt is None else int(prompt.shape[1])
    judged_prompt = fed if max_prompt_steps is None else min(fed, max_prompt_steps)
    recorded = min(session.prompt_record.count, session.prompt_record.inputs.shape[0]) if with_prompt else 0
    prompt_logits = session.prompt_record.logits[:recorded].clone() if with_prompt else None
    prompt_ids = session.prompt_record.outputs[:recorded].clone() if with_prompt else None
    kind = {"draft_tokens": session.draft_tokens} if drafted else {"tokens": session.tokens}  # the reference runs the same kinds of step
    if routed:
        # ... on the run's route, built for the run's rows of a pass.  The replays feed the run's RECORDED parts whatever that
        # number is; it makes the reference session the run's size -- its chunk, the rows of its prompt record and the
        # working memory of a pass -- so the checks of a run built for smaller passes never plan a larger one
        kind["prefill"], kind["pass_rows"] = session.prefill_route, session.pass_rows
    facts = session.plan.facts
    # the weights this run keeps on their stored format alone: the reference's copies are made from their stored bytes, so
    # those must be the bytes of the load -- now, after the run's own steps, and again after the last reference pass
    alone = len(getattr(session.weights, "alone", ()))
    changed_before = changed_weights(session.weights)
    cost = OnDemand()  # the reference's bf16 copies of these weights: one per call
    reference = Session(
        session.model,
        session.text,
        session.sequences,
        stack="reference",
        device=session.device,
        reference_precision=session.reference_precision,
        capacity=session.capacity,
        share=session,
        record_steps=max(steps, recorded, 1),
        on_demand=cost,
        **kind,
    )
    reference.load()

    def replayed(other: Session) -> Tuple[torch.Tensor, torch.Tensor]:
        """The recorded run on another session, from a fresh state of its own: ``(logits, ids)`` of what was recorded."""
        other.reset(fresh=True)
        if routed and fed:  # by the run's route, in the parts the run fed it in
            other._feed_parts(prompt, parts, python=True)
        for t in range(0 if routed else fed):
            other._feed(prompt[:, t].contiguous())
        for t in range(steps):
            other._advance(inputs[t], accepted[t])
        if not with_prompt:
            return other.record.logits[:steps], other.record.outputs[:steps]
        return (
            torch.cat([other.prompt_record.logits[:recorded].flatten(0, 1), other.record.logits[:steps].flatten(0, 1)]),
            torch.cat([other.prompt_record.outputs[:recorded].flatten(), other.record.outputs[:steps].flatten()]),
        )

    tap = BlockTap(session.plan, reference.plan, cost)
    prompt_tap = BlockTap(session.prefill_plan, reference.prefill_plan, cost) if drafted and not routed else None
    # a drafter's passes run in front of the steps they belong to, and their blocks are judged with those steps: against the
    # drafter's own plan on the reference stack (the reference session has no drafter).  A plan of chains alone is not tapped
    draft_tap = None
    if session.drafter is not None and session.draft_plan.provider_parts():
        draft_tap = BlockTap(session.draft_plan, session.draft_reference_plan(), cost)
    # the passes of a routed run, fed again: a kernel row of a pass is judged there against its twin, from the state the pass left
    # ... and the rows such a call wrote into a pool of pages are kept, as the pass goes on with them: read again behind the prompt
    pass_tap = PassTap(session, reference.pass_plan, "provider", cost, rows=True) if routed else None  # every session: the hook reads the plan of each pass
    session.reset(fresh=True)
    wrote_ok, wrote_line = True, None  # of the passes fed again: the cache rows their judged calls wrote, read behind the prompt
    try:
        own = None  # of a replayed run: the ids the step in front chose, as this pass computed them
        if routed and fed:  # the prompt again by the run's route, in its parts and launched from Python: the steps stand on what it leaves
            session.pass_tap = pass_tap
            session.draft_tap = draft_tap  # with a drafter: its passes in front of the parts, judged with those of the steps
            own = session._feed_parts(prompt, parts, python=True)  # ... and the first of them feeds on the ids behind it
            session.pass_tap = session.draft_tap = None
            if pass_tap.wrote:  # a judged call wrote a pool of pages: its rows now, behind the prompt and in front of the first step
                wrote_ok, wrote_line = _wrote_line(pass_tap.wrote)
        for t in range(0 if routed else fed):  # the prompt's decode steps, on the decode plan: the first of them under its block check
            session.tap = prompt_tap if t < judged_prompt else None
            session.draft_tap = draft_tap if t < judged_prompt else None
            prompt_tap.step = t
            session._feed(prompt[:, t].contiguous())
        for t in range(last):  # every step again, from Python; the blocks judged at the first ``steps``, or at the judged positions alone
            session.tap = tap if (t < steps if judged_at is None else t in judged_at) else None
            session.draft_tap = draft_tap if session.tap is not None else None
            tap.step = t
            # a step of a replayed run behind its prompt is launched again as the loop launched it: on the ids the step in front
            # of it chose.  A replayed step that was fed anything else -- an ids buffer that did not hold them -- differs from here on
            feeds = own if replays and own is not None and not drafted and t >= prompt_tokens else inputs[t]
            own = session._advance(feeds, accepted[t])
    finally:
        session.tap = session.draft_tap = session.pass_tap = None
    compared = [(session.record.logits, logits), (session.record.outputs, ids)]
    if replays:  # ... and the ids every step was fed, with the logits and the ids it chose
        compared.append((session.record.inputs, inputs))
    replay_ok = all(bytes_equal(mine[:last], theirs[:last]) for mine, theirs in compared)
    # of a replayed run, the first step whose recomputation from Python is not what the replay left
    first_wrong = None
    if replays and not replay_ok:
        first_wrong = next(t for t in range(last) if not all(bytes_equal(mine[t], theirs[t]) for mine, theirs in compared))
    end_state = digest(session.state) if digest is not None and last == main.count else None  # behind every recorded step, launched from Python
    logits, ids = logits[:steps], ids[:steps]  # the reference stack's own pass stays on the first ``steps``
    if proposals is not None:  # ... and what the drafter proposed in front of every step
        replay_ok = replay_ok and bytes_equal(session.record.proposals[:steps], proposals)
    if with_prompt:  # ... and the prompt's steps, which the verify steps stand on -- or the parts of a prompt that was fed in passes
        again = session.prompt_record
        replay_ok = replay_ok and bytes_equal(again.logits[:recorded], prompt_logits) and bytes_equal(again.outputs[:recorded], prompt_ids)
        logits, ids = torch.cat([prompt_logits.flatten(0, 1), logits.flatten(0, 1)]), torch.cat([prompt_ids.flatten(), ids.flatten()])

    # declared by the family, in its configs.py; None: the token line is reported.  ``reported``: the model is deeper than the band is validated at
    band_units, reported = logits_band(session.model)
    ref_logits, ref_ids = replayed(reference)
    tokens_ok, tokens_text = token_check(logits, ref_logits, ids, ref_ids, band_units, reported, session.kept_out)
    tokens_text = f"{int((ids == ref_ids).sum())} of {ids.numel()} greedy tokens equal to the reference stack's; " + tokens_text
    if second_reference:
        other = "ieee-fp32" if session.reference_precision == "fp64" else "fp64"
        second = Session(
            session.model,
            session.text,
            session.sequences,
            stack="reference",
            device=session.device,
            reference_precision=other,
            capacity=session.capacity,
            share=session,
            record_steps=max(steps, recorded, 1),
            on_demand=cost,
            **kind,
        )
        matmul = torch.backends.cuda.matmul
        kept = getattr(matmul, "fp32_precision", None)  # a session with IEEE fp32 accumulation sets it for the process
        try:
            second.load()
            second_logits, second_ids = replayed(second)
        finally:
            if kept is not None:
                matmul.fp32_precision = kept
        _, scale_text = token_check(second_logits, ref_logits, second_ids, ref_ids, band_units, reported, session.kept_out)
        distance = scale_text.split("largest logit distance ", 1)[1].split("  [", 1)[0]
        tokens_text += (
            f"; for scale, the reference stack with {other} accumulation is {distance} from the one with {session.reference_precision} "
            f"and agrees with it on {int((second_ids == ref_ids).sum())} of {ids.numel()} greedy tokens (printed, not gated)"
        )

    changed_after = changed_weights(session.weights)  # after the last pass that read a copy made on demand
    stored_ok = not changed_before and not changed_after
    lines = [
        f"checks ({session.sequences} sequence{'s' if session.sequences > 1 else ''}, {'the first ' if steps < main.count else ''}{steps} steps: "
        f"{min(prompt_tokens, steps)} prompt + {max(steps - prompt_tokens, 0)} decode)"
    ]
    if judged_at is not None:  # judged positions: what was replayed, where the blocks were judged, what the token line covers
        lines = [
            f"checks ({session.sequences} sequence{'s' if session.sequences > 1 else ''}, {last} steps replayed: {min(prompt_tokens, last)} prompt + "
            f"{max(last - prompt_tokens, 0)} decode; blocks judged at positions {positions_text(judged_at)}; tokens on the first {steps} steps)"
        ]
    if session.tokens > 1:  # the steps of this session are verify steps: no prompt goes through them one token at a time
        lines = [
            f"checks ({session.sequences} sequence{'s' if session.sequences > 1 else ''} x {session.tokens} tokens per sequence, "
            f"{'the first ' if steps < main.count else ''}{steps} verify steps; tokens kept behind the first: {', '.join(str(count) for count in accepted)})"
        ]
    # the kinds of step of the run, each with the tap of its plan: one, or -- behind a prompt -- the prompt's decode steps first
    taps = [("", tap)]
    if drafted and routed:  # verify steps behind a prompt fed again by its route: the parts' rows are in ``replay``, a pass is judged below
        lines[0] = lines[0][:-1] + f"; behind a prompt of {fed} tokens fed as {parts_text(parts)})"
        taps = [("the verify steps: ", tap)]
    elif drafted:
        some = f", the first {judged_prompt} of them judged" if judged_prompt < fed else ""
        lines[0] = lines[0][:-1] + f"; behind a prompt of {fed} decode steps{some})"
        taps = [("the prompt's decode steps: ", prompt_tap), ("the verify steps: ", tap)]
    if draft_tap is not None:  # the blocks of the passes a provider serves, over the passes of every judged step
        taps.append(("the drafter's passes: ", draft_tap))
    if routed and not drafted:  # the steps are those behind the prompt; the prompt was fed again by its route, and its parts' rows are in ``replay``
        said = f"{'the first ' if steps < main.count else ''}{steps} steps: {steps} decode"
        if judged_at is not None:  # a judged position is a step of the record: the position of the sequence it stands at is said beside it
            said = (
                f"{last} steps replayed: {last} decode; blocks judged at steps {positions_text(judged_at)} behind the prompt (positions "
                f"{positions_text([fed + step for step in judged_at])}); tokens on the first {steps} steps"
            )
        lines = [
            f"checks ({session.sequences} sequence{'s' if session.sequences > 1 else ''}, {said}; behind a prompt of {fed} tokens fed as {parts_text(parts)})"
        ]
    what = "ids and logits" if proposals is None else "ids, logits and the drafter's proposals"
    tail_ok = True
    if replays:  # the record came out of replays: the line says what it holds, and the step's own tail stands under it
        page = session.cache_page()
        lines.append(
            f"  recorded step     {recomputed_text(last, prompt_tokens, page, fed if routed else 0)}: ids and logits byte-identical    {_verdict(replay_ok)}"
            + ("" if replay_ok else f" (first at step {first_wrong})")
        )
        tail_ok, text = tail_line(tail)
        lines.append(f"                    {text}    {_verdict(tail_ok)}")
    else:
        lines.append(f"  replay            {what} byte-identical on a second run from a fresh state    {_verdict(replay_ok)}")
    blocks_ok, judged = True, 0
    in_passes = pass_tap is not None and bool(pass_tap.stats)  # a kernel row served a block of the prompt's passes: judged in them, on lines of its own
    for what, each in taps + ([("the prompt's passes: ", pass_tap)] if in_passes else []):
        held, count, block_lines = _block_lines(each, session.reference_precision, what)
        blocks_ok, judged, lines = blocks_ok and held, judged + count, lines + block_lines
    unheld = _unjudged(session, parts, pass_tap) if routed and fed else ""  # of the passes fed again: a kernel row of their plans without a judged call
    if unheld:
        lines.append(f"  blocks            the prompt's passes: {unheld}    {_verdict(False)}")
        blocks_ok = False
    if wrote_line is not None:  # the passes fed again went on with rows a kernel row wrote into a pool of pages: held from each call to the end of the prompt
        lines.append(wrote_line)
    # what the drafter's plan serves on a provider, against what a call of was judged: the two are read apart, from the plan
    # and from the tap, so that a pass that ran untapped fails here and no line of a run says its blocks were compared.  A
    # block is owed a judged call where a pass ran it in front of a step the check held: the body of a pass runs in front of
    # every prompt step but the first and in front of every verify step, its head in front of a verify step alone -- a
    # request that ended at its first new token ran the head of no pass.  Where the check held no such step there was
    # nothing to judge, which the line above reports
    drafter_judged = draft_tap.judged() if draft_tap is not None else ()
    on_providers = [name for name, row in session.draft_plan.rows.items() if row.band != "same"] if session.drafter is not None else []
    owed = []  # the blocks of a pass, in its wiring order: all of them behind a verify step, the body's behind prompt steps alone
    # a pass of the drafter ran in front of a judged prompt step but the first; on route prompt-pass in front of every part but the first
    in_prompt = len(parts) > 1 if routed else judged_prompt > 1
    if on_providers and (in_prompt or steps > 0):
        owed = [block for block, _ in session.drafter.wiring()]
        if not steps:
            owed = owed[: session.drafter.body_calls()]
    unjudged = [name for name in on_providers if name in owed and name not in drafter_judged]
    if unjudged:
        lines.append(
            f"  blocks            the drafter's passes: no call of {', '.join(unjudged)} was judged against its reference block, and the drafter's plan "
            f"serves {'it' if len(unjudged) == 1 else 'them'} on a provider    FAIL"
        )
        blocks_ok = False
    lines.append(f"  tokens            {tokens_text}    {_token_verdict(tokens_ok, band_units, reported)}")
    if routed:  # what the two lines above did not look at, said beside their verdicts
        lines.append(f"    {PASSES_NOT_HELD}")
    batch_ok = True
    if session.sequences > 1:
        for what, each in taps:
            held, batch_lines = _batch_lines(each, session.sequences, facts, what)
            batch_ok, lines = batch_ok and held, lines + batch_lines
    else:
        lines.append("  batch invariance  not applicable at 1 sequence")
    if in_passes and session.sequences > 1:  # said, not left out: no row of a pass names a class for that gate
        whose = "its row names no class on which it is" if len(pass_tap.stats) == 1 else "their rows name no class on which they are"
        lines.append(f"    the prompt's passes: one sequence alone is not run ({', '.join(pass_tap.stats)}: {whose} batch-invariant)")
    if alone:  # said only where the run keeps a weight without its bf16 copy: whether the reference's copies were made from the load's bytes
        lines.append(stored_weights_line(alone, changed_before, changed_after))
    if cost.copies:  # what the checks cost beyond the run: said only where a copy was made on demand
        lines.append(on_demand_line(cost, getattr(session.weights, "uncopied", ())))
    status, unobserved = "", ""
    if kernels is DEFERRED:  # the caller's, behind its traced request
        status = DEFERRED
    elif kernels:
        status, unobserved, kernel_lines = kernel_check(session)
        lines += kernel_lines
        if routed:  # the traced window holds the steps behind the prompt: what this check did not look at is said beside its verdict
            lines.append(f"    the prompt's passes: {fed} tokens fed as {parts_text(parts)} in front of the traced window, their kernels not observed")
            if in_passes:  # ... and a pass with a kernel row is traced on its own, behind the checks of the steps: its first pass
                of_pass, why, pass_lines = pass_kernel_check(session, prompt, parts)
                lines += pass_lines
                if of_pass == census.FAIL or (of_pass == census.NOT_OBSERVED and status == census.PASS):
                    status, unobserved = of_pass, why
        if drafted and not routed:  # the traced window holds the verify steps alone: what this check did not look at is said beside its verdict
            lines.append(
                f"    the prompt's decode steps: {fed} replayed in front of the traced window, their kernels not observed (the check is of the verify steps)"
            )
    session.reset(fresh=True)
    ok = replay_ok and tail_ok and blocks_ok and wrote_ok and tokens_ok and batch_ok and stored_ok and status != census.FAIL
    recorded = ""
    if replays:
        recorded = "PASS" if replay_ok and tail_ok else (f"FAIL (first at step {first_wrong})" if not replay_ok else "FAIL (the step's own tail)")
    return Checks(lines, ok, judged, status, unobserved, cost, tuple(sorted(judged_at or ())), recorded, last if replays else 0, end_state, drafter_judged)


def _parts_of(calls: Sequence[int], chunk: int, page: int) -> List[tuple]:
    """The parts a prompt that came in ``calls`` (tokens per sequence of each ``prefill`` call) is fed in, from position 0,
    by the rule of the route written out a second time: a call that starts off a page border first runs to the next
    border, or to its own end; then full chunks; then what is left."""
    parts, position = [], 0
    for tokens in calls:
        end = position + tokens
        while position < end:
            to_border = (page - position % page) % page
            size = min(to_border or chunk, end - position)
            parts.append((position, size))
            position += size
    return parts


def _positions_held(cache) -> int:
    """The positions of one sequence an attention cache has rows for: the capacity of a plain cache, the whole pages of a
    paged one (its last page may end past the capacity of the session)."""
    return int(cache.pages * cache.page) if hasattr(cache, "pool") else int(cache.k.shape[2])


def _held(pairs, what: str, on_kernels: str, held=()) -> Tuple[bool, str]:
    """One line of a comparison of two feeds of a prompt, over ``pairs`` of (one side's tensor, the other side's, where):
    ``(ok, text with its verdict)``.  ``on_kernels`` names what of the two feeds ran on kernels.  Where it names nothing
    both ran reference chains alone and the line is gated byte for byte.  Where it names something no band is declared
    for the distance: the line is gated on shapes and on finite values alone and REPORTED with its largest distance
    and that reason -- it never prints PASS, equal bytes included.  On every stack, and in front of every PASS, the
    line fails where a tensor it compares is not there on one side (it counts as a tensor of another shape), is of
    another shape, or holds a value that is not finite on either side: the same NaN on both sides is equal bytes and
    no pass.  ``held``: pairs of bytes that no kernel's rounding moves, gated where the line is reported."""

    def first(named) -> str:
        return f" at {named[0]}" if named[0] else ""

    # a tensor one side does not hold at all (a pass that kept none) is of another shape: it fails its line by name
    misshapen = [where for a, b, where in pairs if a is None or b is None or a.shape != b.shape]
    if misshapen:
        return False, f"{what} differ{first(misshapen)}    FAIL"
    wrong = [where for a, b, where in pairs if not bytes_equal(a, b)]
    if not on_kernels and wrong:
        return False, f"{what} differ{first(wrong)}    FAIL"
    # on every stack, in front of every PASS: the same value that is not finite on both sides is equal bytes and no pass
    astray = [where for a, b, where in pairs if not all(bool(torch.isfinite(t).all()) for t in (a, b) if t.is_floating_point())]
    if astray:
        return False, f"{what} hold a value that is not finite{first(astray)}    FAIL"
    moved = [where for a, b, where in held if not bytes_equal(a, b)]
    if moved:
        return False, f"{what} differ{first(moved)}    FAIL"
    if not on_kernels:
        return True, f"{what} byte-identical    PASS"
    if not wrong:
        return True, f"{what} byte-identical (not gated: {on_kernels})    REPORTED"
    far = [float((a.double() - b.double()).abs().max()) for a, b, _ in pairs if a.is_floating_point() and a.numel()]
    distance = f"largest distance {max(far):.3g}; " if far else ""
    return True, f"{what} differ{first(wrong)} ({distance}{on_kernels})    REPORTED"


_CACHE_HALVES = (lambda cache, count: cache.keys(count, torch.bfloat16), lambda cache, count: cache.values(count, torch.bfloat16))


def _rows_behind(state, other, layers: Sequence[int], at: int) -> list:
    """The rows behind a prompt of ``at`` tokens in the attention caches of ``layers``, of one state against another's: pairs for
    ``_held`` (one side's tensor, the other side's, where).  A feed of the prompt leaves those rows untouched, so the
    two sides hold the same bytes there whatever served the blocks.  The caches are read position by position, which
    two layouts (a paged cache against a plain one) allow too: the keys and the values of every position both hold,
    and what one of them holds past the other's end against the zeros of its own reset state."""
    both = min([_positions_held(cache) for i in layers for cache in (state.layers[i], other.layers[i])], default=0)
    pairs = [
        (half(state.layers[i], both)[:, :, at:], half(other.layers[i], both)[:, :, at:], f"layer {i} (a row behind the prompt)")
        for i in layers
        for half in _CACHE_HALVES
    ]
    for i, cache in ((i, cache) for i in layers for cache in (state.layers[i], other.layers[i]) if _positions_held(cache) > both):
        for half in _CACHE_HALVES:
            past = half(cache, _positions_held(cache))[:, :, both:].clone()
            pairs.append((past, torch.zeros_like(past), f"layer {i} (a row behind the prompt, past the end of the other cache)"))
    return pairs


def _left_lines(session: Session, state, other, on_kernels: str, tap=None) -> Tuple[bool, List[str]]:
    """What a prompt leaves on the state of ``session`` against what the same prompt, fed another way, leaves on ``other``: the
    lines **recurrent state**, **history**, **attention cache** and **last rows** of a comparison of two feeds, each
    judged by ``_held``.  The attention cache is held on every row, those behind the prompt included: with caches of
    one layout every byte of them; with a paged cache against a plain one every position both hold, position by
    position, and what one holds past the other's end against the zeros of its own reset state (``prompt_checks``
    states the lines).  ``tap``: the hook of the checked feed of ``session`` (:class:`PassTap`); where it judged a call
    that writes a pool of pages -- an attention layer in one call -- the cache line also gates two kinds of byte of
    that feed's own cache, on every stack and where the line is reported too: a row behind the prompt is the zeros of
    the reset state, and the rows a judged call's positions name are, byte for byte, what the pass went on with
    there.  -> ``(all four hold, the four lines)``."""
    kinds = session.model.geometry.layer_kinds
    recurrent = [i for i, kind in enumerate(kinds) if kind == "linear_attention"]
    caches = [i for i in range(len(kinds)) if i not in recurrent]
    at = other.position  # what the other side holds: the rows the comparison reads on both sides
    slots = state.slot_ids.long()
    pairs = [(state.layers[i].state[slots], other.layers[i].state[slots], f"layer {i}") for i in recurrent]
    pairs += [(state.layers[i].state, other.layers[i].state, f"layer {i} (a slot of no sequence)") for i in recurrent if state.tokens == other.tokens]
    state_ok, text = _held(
        pairs, f"the states of {len(recurrent)} linear-attention layer{'s' if len(recurrent) != 1 else ''}, the null slot included,", on_kernels
    )
    lines = [f"  recurrent state   {text}"]
    pairs = [(state.layers[i].conv_storage[1:, :3], other.layers[i].conv_storage[1:, :3], f"layer {i}") for i in recurrent]
    history_ok, text = _held(pairs, "the three history taps of every sequence", on_kernels)
    lines.append(f"  history           {text}")
    # caches of two layouts (a paged one against a plain one) have no bytes to compare whole: every position both hold is read position
    # by position, and what one of them holds past the other's end is held to the zeros of its own reset state
    two = [i for i in caches if type(state.layers[i]) is not type(other.layers[i])]
    pairs = [(half(state.layers[i], at), half(other.layers[i], at), f"layer {i}") for i in caches for half in _CACHE_HALVES]
    pairs += [
        (a, b, f"layer {i} (a row behind the prompt)") for i in caches if i not in two for a, b in zip(state.layers[i].tensors(), other.layers[i].tensors())
    ]
    pairs += _rows_behind(state, other, two, at)
    # a judged call of the feed wrote a pool of pages: two kinds of byte of the feed's own cache are gated whatever the other side ran
    # on, because no rounding moves them -- a row behind the prompt is the zeros of the reset state, and the rows of a judged call's
    # positions are, byte for byte, what the pass went on with there (a byte written with the value it found is held like every other)
    held = []
    if tap is not None and tap.wrote:
        for i in caches:
            for half in _CACHE_HALVES:
                behind = half(state.layers[i], _positions_held(state.layers[i]))[:, :, at:].clone()
                held.append((behind, torch.zeros_like(behind), f"layer {i} (a row behind the prompt)"))
        for layer, holder, number, index, left in tap.wrote:
            now = _tensors(holder)[number][index[:, 0], :, index[:, 1]]
            held.append((now, left, f"layer {layer} (a row a pass wrote, no longer as its call left it)"))
    cache_ok, text = _held(
        pairs,
        f"the rows of positions 0 to {at - 1} of {len(caches)} attention layer{'s' if len(caches) != 1 else ''}, and every row behind them,",
        on_kernels,
        held,
    )
    lines.append(f"  attention cache   {text}")
    shaped = all(side.hidden is not None and tuple(side.hidden.shape[:1]) == (session.sequences,) for side in (state, other))
    hidden_ok, text = _held(
        [(state.hidden, other.hidden, "")] if shaped else [(torch.zeros(1), torch.zeros(2), "its rows: one per sequence")],
        "the final-norm row of every sequence",
        on_kernels,
    )
    lines.append(f"  last rows         {text}")
    return state_ok and history_ok and cache_ok and hidden_ok, lines


#: the bands whose kernel row of a pass holds the ids of the run's own feed to the other side's exactly, on the line **next token**
#: (an attention layer on the gated attention block: the row came with that gate)
EXACT_IDS_BANDS = ("attention_block_extend",)


def _ids_line(pairs, what: str, theirs: str) -> Tuple[bool, str]:
    """The line **next token** of a comparison in which a kernel row of ``EXACT_IDS_BANDS`` served a block of a pass: the
    integer tensors among ``pairs`` -- the ids of the prompt fed as the run feeds it, the kernel rows' own results going
    on (the feed of the line **hand-over**) -- are, byte for byte, those of the other feed (``theirs``), whatever that
    feed ran on.  A tensor one side does not hold (a pass that kept no chosen ids) fails the line by its name, as it
    fails its byte line."""
    differing = [where for a, b, where in pairs if a is None or b is None or (not a.is_floating_point() and not bytes_equal(a, b))]
    said = f"differ at {differing[0]}" if differing else f"are those of {theirs}"
    return not differing, f"  next token        {what} {said}    {_verdict(not differing)}"


def _unjudged(session: Session, parts: Sequence[tuple], held: PassTap) -> str:
    """What a checked feed of ``session`` owed a judged call and judged no call of, as the text of a line that fails; ``""``
    where it owed nothing more.  A block that a prompt pass calls (the wiring of the pass) and that the plan of a pass
    among ``parts`` serves with a kernel row -- the hook's own rule, a row with a band of its own; a part of two tokens
    or more is one pass -- is owed a judged call of the hook (``held.stats``).  The two are read apart, from the plans
    and from the hook: a pass whose calls did not reach the hook is held to nothing, and prints no line of a block.

    **The reach of the count.**  It counts block NAMES over one feed, the parts ``parts`` under the hook ``held``: the
    kernel rows of the plans the session keeps for the sizes of those parts, each name once, and ONE call of a block
    that the hook judged, in any pass of the feed, pays for its name.  It ends there, and does not count how many
    calls of a block were judged, at which layers, in which passes or at which size of pass: a block whose calls were
    judged in the passes of one size and in no pass of another is not named, nor is one judged at one layer of
    several -- the count of calls on the block's line is lower then, and no line of these checks holds it to a
    number.  Owed nothing: a row of band ``same``, whatever serves it (the hook calls that block as it is); a row
    the plan keeps for a block that no pass of the model calls; a part of one token, a decode step, which reads no
    plan of a pass; a plan of a size this feed did not feed, and a size of which the session keeps no plan.  Whether
    a judged call is inside its band is the verdict of the block's own line, not of this count."""
    called = {block for block, _ in session.pass_model.wiring()}
    plans = [session.pass_plans[tokens] for tokens in dict.fromkeys(tokens for _, tokens in parts if tokens > 1) if tokens in session.pass_plans]
    owed = dict.fromkeys(name for plan in plans for name, row in plan.rows.items() if name in called and row.band != "same")
    unjudged = [name for name in owed if name not in held.stats]
    them = "it" if len(unjudged) == 1 else "them"
    return f"no call of {', '.join(unjudged)} was judged against its twin, and the plan of a pass serves {them} on a kernel row" if unjudged else ""


def _pass_block_lines(session: Session, held: PassTap, of: str = "", above: str = "the lines above are of that held pass") -> Tuple[bool, List[str]]:
    """The line **blocks of a pass** of a held feed of ``session`` (:class:`PassTap` with the reference's results going on) and
    under it the line of every kernel row the feed called, as a run prints them, with what its band prints of single
    rows on a line of its own (``BlockStats.rows_line``).  ``of`` says whose passes they are where a comparison holds
    two feeds.  -> ``(every row inside its band, the lines)``; the text of a band is the caller's to print, once."""
    inside = sum(stats.ok for stats in held.stats.values())
    lines = [
        f"  blocks of a pass  {inside} of {len(held.stats)} kernel row{'s' if len(held.stats) != 1 else ''} of the passes{of} inside their bands against the "
        f"{session.reference_precision}-accumulated reference chain, every call from the chain's own state ({above})    "
        f"{_verdict(inside == len(held.stats))}"
    ]
    for name, stats in held.stats.items():
        lines.append(f"    {name:<22} {stats.calls:>4} calls  {stats.line()}  [band: {stats.band}]  {_verdict(stats.ok)}")
        if stats.rows_line():  # what the band prints of single rows, under the line of its block: printed, never gated
            lines.append(f"      {stats.rows_line()}")
    return inside == len(held.stats), lines


def _gate_value_lines(stats: Dict[str, BlockStats], precision: str, what: str = "") -> Tuple[bool, List[str]]:
    """The line **gate values** of a checked feed, one for every kernel row of its passes that makes the gate values of
    a layer in ONE call of the chain's function (``stats``: the judged rows of a :class:`PassTap`): the values of every
    judged call against the values the twin's chain made token by token in the same call, element for element --
    the count compared and the count that differ.  Gated at zero differing values and on finite values; no band
    stands behind it.  A call whose values are not of the shape and dtype of the chain's fails the line by the count
    of the chain's values -- also a call that hands none, where nothing was compared and nothing differs.
    ``precision`` is the run's: under fp32 accumulation such a row keeps the chain's calls, and
    the line says so.  ``what`` names the feed where a comparison prints several.  -> ``(held, the lines)``: no line
    where no row of the feed makes its gate values so.

    The values of a row that makes them with a KERNEL (``BlockStats.gate_values_banded``: the bf16 multiply of a graph
    of cuDNN Frontend) are held in that kernel's band, ``bf16_rounding`` -- every value finite and within one bf16
    unit of the chain's value of the same token.  Gated at zero values outside the band and on finite values; the
    count that is another byte than the chain's and the largest distance in units are printed and gate nothing."""
    held, lines = True, []
    for name, each in stats.items():
        if not each.gate_values and not each.gate_values_unmatched:
            continue
        by_bytes = each.gate_values - each.gate_values_banded  # the values of the chain's own function in one call: byte for byte
        bytes_differ = each.gate_values_differ - each.gate_values_banded_differ
        ok = bytes_differ == 0 and each.gate_values_outside == 0 and each.gate_values_finite and each.gate_values_unmatched == 0
        held = held and ok
        said = []
        if by_bytes or not each.gate_values_banded:
            made = "from ONE call of the chain's function over the rows of its pass"
            if precision != "fp64":  # the adapter's own rule: one call gives the chain's bytes where the sums are fp64
                made = "from the chain's function token by token as well (under this accumulation ONE call over the rows of a pass gives other bytes)"
            said.append(
                f"each call's {made}, against that function token by token at the decode step's shapes "
                f"({precision}-accumulated): {by_bytes:,} values compared byte for byte, {bytes_differ:,} differ"
            )
        if each.gate_values_banded:
            said.append(
                "each call's from ONE call of cuDNN Frontend's bf16 multiply over the rows of its pass (fp32 sums, one rounding), against the "
                f"chain's function token by token at the decode step's shapes ({precision}-accumulated): {each.gate_values_banded:,} values "
                f"compared in the band bf16_rounding ({BANDS['bf16_rounding']}), {each.gate_values_outside:,} outside it; "
                f"{each.gate_values_banded_differ:,} are another byte than the chain's, the largest distance {each.gate_values_units:.3g} bf16 units"
            )
        lines.append(
            f"  gate values       {what}{name}: the beta / alpha logits of {each.calls} call{'s' if each.calls != 1 else ''}, "
            + "; ".join(said)
            + ("" if each.gate_values_finite else "; NON-FINITE VALUES")
            + (f"; THE CHAIN MADE {each.gate_values_unmatched:,} VALUES OF ANOTHER SHAPE OR DTYPE" if each.gate_values_unmatched else "")
            + f"    {_verdict(ok)}"
        )
    return held, lines


def _handed_line(
    session: Session,
    calls: Sequence[Sequence[torch.Tensor]],
    parts: Sequence[tuple],
    rows: Sequence[int],
    ref_logits: torch.Tensor,
    ref_ids: torch.Tensor,
    other,
    against: str = "the decode steps",
    counted: str = "parts",
    theirs: str = "the decode steps'",
    returned: Optional[list] = None,
) -> Tuple[bool, str]:
    """The line **hand-over** of a comparison whose passes have a kernel row: ``calls`` fed to ``session`` once more from a fresh
    state as the run feeds them -- no hook, the kernel rows' own results going on -- against the other side of the
    comparison, which still stands: its state ``other`` and, for the rows ``rows`` of this feed's record, its logits
    ``ref_logits`` and ids ``ref_ids``.  Gated: those rows by the rule of a run's token line (``token_check``; reported
    where the family declares no band; for a model deeper than the band is validated at, ``logits_band``, the distance
    is reported and the ids stay gated wherever the reference's margin decides them), finite recurrent states, and the
    rows behind the prompt of every attention cache byte for byte.  The distance of the recurrent states is printed
    and never gated.  ``parts`` are the parts the held feed had: another prompt than that one fails the line.
    -> ``(ok, the line)``; ``session`` is left behind the prompt, and ``returned``, where a list is handed, gains what
    the last ``prefill`` of this feed returned (``_handed_ids_line``)."""
    session.reset(fresh=True)
    for call in calls:
        mine = session.prefill(call)
    if returned is not None:
        returned.append(mine)
    record, state = session.prompt_record, session.state
    kinds = session.model.geometry.layer_kinds
    recurrent = [i for i, kind in enumerate(kinds) if kind == "linear_attention"]
    slots = state.slot_ids.long()
    if list(record.parts) != list(parts) or state.position != other.position:  # another prompt than the held pass fed: nothing to compare row by row
        text = f"the same prompt fed again stands at {state.position} in {parts_text(list(record.parts))}: not the parts of the held pass"
        return False, f"  hand-over         {text}    FAIL"
    logits, ids = record.logits[list(rows)], record.outputs[list(rows)]
    band_units, reported = logits_band(session.model)
    tokens_ok, tokens_text = token_check(logits, ref_logits, ids, ref_ids, band_units, reported, session.kept_out)
    far = max((rms_ratio(state.layers[i].state[slots], other.layers[i].state[slots]), i) for i in recurrent) if recurrent else (0.0, -1)
    finite = all(bool(torch.isfinite(state.layers[i].state).all()) for i in recurrent)
    # the rows behind the prompt of every attention cache: this feed leaves them untouched too, so they are the other side's bytes
    caches = [i for i in range(len(kinds)) if i not in recurrent]
    written = [where for a, b, where in _rows_behind(state, other, caches, state.position) if a.shape != b.shape or not bytes_equal(a, b)]
    handed_ok = tokens_ok and finite and not written
    verdict = _token_verdict(handed_ok, band_units, reported)
    text = (
        f"the same prompt as the run feeds it, the kernel rows' own results going on, against {against}: the ids behind "
        f"{int((ids == ref_ids).all(dim=-1).sum())} of {len(rows)} {counted} equal; {tokens_text}; recurrent states: rms ratio {far[0]:.2e} at the worst "
        f"layer ({far[1]}), printed and not gated: no band is declared for it (the state a kernel row leaves is judged in the band of its block, above)"
        + ("" if finite else "; NON-FINITE STATE")
        + "; attention caches: "
        + (f"WRITTEN behind the prompt at {written[0]}" if written else f"every row behind the prompt byte-identical to {theirs}")
    )
    return handed_ok, f"  hand-over         {text}    {verdict}"


def _handed_ids_line(
    session: Session, returned: Sequence, parts: Sequence[tuple], rows: Sequence[tuple], theirs_returned, other, what: str, whose: str
) -> Tuple[bool, str]:
    """The line **next token** behind the line **hand-over** (``_ids_line``): of ``session`` as ``_handed_line`` left it -- the
    prompt fed as the run feeds it, the kernel rows' own results going on -- the ids its last ``prefill`` returned
    (``returned``), the ids its state keeps, and for every ``(row of its record, the other side's ids of the last
    token, the other side's ids behind it)`` of ``rows`` the two ids of that row, against the other side's
    (``theirs_returned``, the state ``other``).  A feed with other parts than ``parts`` has no such rows and fails
    the line.  -> ``(ok, the line)``."""
    record, state = session.prompt_record, session.state
    if list(record.parts) != list(parts):
        return False, f"  next token        {what} are not there: the same prompt fed again has other parts than the held pass    FAIL"
    pairs = [(returned[-1] if returned else None, theirs_returned, "the ids prefill returned"), (state.greedy, other.greedy, "the ids the state keeps")]
    for row, ids_fed, ids_behind in rows:
        position, size = parts[row]
        where = f"part {row} (positions {position} to {position + size - 1})"
        pairs.append((record.inputs[row], ids_fed, f"the ids of the last token of {where}"))
        pairs.append((record.outputs[row], ids_behind, f"the ids behind {where}"))
    return _ids_line(pairs, what, whose)


def prompt_checks(session: Session, decode: Session, prompts: Sequence[torch.Tensor], kernels: bool = False) -> Checks:
    """A prompt fed in prompt passes against the same prompt fed through decode steps: ``session`` on route ``prompt-pass``,
    ``decode`` on route ``decode-step``, for the same sequences on one load (``share=``), both loaded.  Both are fed
    ``prompts`` from a fresh state -- ``session`` in ``prefill`` calls of ``prompts`` as it is handed them: one list of
    one prompt per sequence, or several such lists, a prompt in several calls -- and what the passes leave is held to
    what the decode steps leave, each item on a line of its own:

    * **parts** -- the parts the prompt was fed in are those of the route's rule for its calls, written out here a second
      time from host integers: contiguous from position 0, a call that starts off a page border first runs to the
      next border, then full chunks, then the rest.
    * **position** -- the state stands behind the prompt.
    * **recurrent state**, **history** -- of every linear-attention layer: the state in the slot of every sequence, and
      its three history taps (the last three rows the layer was fed); with states of one layout, the whole pool,
      the null slot included.
    * **attention cache** -- of every attention layer: the rows of the prompt's positions, and every row behind them, which
      a pass leaves untouched.  With caches of one layout that is every byte of them.  With caches of two layouts (a
      paged one against a plain one) every position both hold is read position by position, and what one of them
      holds past the other's end (the rest of a last page) is held to the zeros of its own reset state: a write
      behind the prompt fails the line wherever it lands.
    * **last rows** -- the final-norm row of the last token of every sequence, as the state holds it behind the prompt:
      the last part's.  It is a pass's own where the last part is a pass.
    * **first new token** -- the ids behind the prompt, as ``prefill`` returned them and as the state keeps them, and the
      row of EVERY part against the decode steps' record at the part's last position: the ids of its last token, the
      ids behind it and their logits.  The last part's row is the first new token.

    The integer lines (parts, position) are gated on every stack.  The others are byte for byte, and gated, where
    both sides ran reference chains alone: a pass's blocks are then the decode step's chains at other row counts, or
    token by token at the step's own.  That is read from the plans the two sessions resolved, not from the names of
    their stacks (``Session.step_kernels``): it is so where no block of the decode step of ``decode`` is on a
    kernel, and ``session`` either fed its prompt in passes alone or has no block of its own decode step on a kernel
    -- a provider stack whose overrides put every block on its reference row is gated like the reference stack.
    A pass is held to the bytes of decode steps whatever serves its blocks: a pass that is held here computes on
    every stack what a pass of reference chains computes (below: a kernel row is judged beside it, and the chain's
    result goes on).  Where the decode steps of ``decode``, or
    a part of one token of ``session``, run on kernels, the two runs differ by what those
    kernels round otherwise, and no band is declared for that distance: such a line is REPORTED with its largest
    distance and the reason, gated on finite values alone -- a value that is not finite on either side, or a tensor
    of another shape, fails it -- and never prints PASS, equal bytes included.  ``Checks.judged`` is the number of
    lines that were gated byte for byte or by their integers.  Both sessions are left reset.

    On every stack, and in front of every PASS, a line fails by its own name where a tensor it compares is not there on
    one side (a pass that kept none: it counts as a tensor of another shape), is of another shape, or holds a value
    that is not finite on either side: the same NaN on both sides is equal bytes and no pass.  The floating-point
    tensors that gate reads: the states (recurrent state), the taps (history), the keys and values in bf16 and the
    stored tensors of a cache that are floating point (attention cache), the final-norm rows (last rows) and the
    logits behind every part (first new token); ids and stored integers are compared by their bytes alone.

    ``decode`` keeps a row of every step of the prompt (``record_steps``): one whose record is shorter than the prompt
    is refused, since the logits behind a part would then be compared with nothing.  The two sessions are built with
    the same ``draft_tokens=``: both without -- plain sessions, one token per sequence a step -- or both with the same
    count.  A session with draft tokens feeds its prompt on token 0 of a state of several tokens per sequence, so
    the two states are then of one layout and the lines above compare them whole; the rows of the prompt of such a
    ``decode`` are read from the record of its prompt (``prompt_record``), and what the drafter of either session
    does with the prompt is no line here (``drafted_prompt_checks`` holds it).  Sessions of two counts, and a
    ``decode`` built with ``tokens=``, which feeds no prompt, are refused by name.  The refusals come in front
    of the first reset: the sessions stand where they stood.  What ``prefill`` itself refuses -- prompts of two lengths,
    a prompt of no token -- is refused behind it: the sessions are reset by then.

    **Where a kernel row serves a block of a pass** (a row above the block's chain: the recurrence of a linear-attention
    layer on cuDNN Frontend's operation, an attention layer on the gated attention block) the seven lines above are of a
    HELD pass: the prompt is fed under :class:`PassTap` with the
    reference's results going on, so the kernel row is called, and judged, at every layer -- from the chain's own
    state -- and every other call of the pass computes what a pass of reference chains computes: the byte lines keep
    their gate.  More lines follow:

    * **blocks of a pass** -- every kernel row of the passes inside the band of its row against its twin, with one
      line per block and the band's text, as a run prints them.  Under the line of an attention layer on the gated
      attention block: the smallest cosine of one row of a call against the chain's row, with its place
      (``BlockStats.rows_line``; printed, never gated).  A kernel row of the plan of a pass, of a block the pass calls,
      of which the hook judged no call fails the comparison on a line of this name, by the block's (``_unjudged``):
      counted by block name over all the passes of the held feed, so one judged call of a block pays for its name
      at every layer and every size of pass (``_unjudged`` states the reach).
    * **gate values** -- only where a row makes the gate values of a linear-attention layer in ONE call for the rows
      of a pass: those values against the chain's, token by token, element for element, with the count compared
      (``_gate_value_lines``).  Of the chain's function: a line of bytes, zero values may differ.  Of a kernel (the
      bf16 multiply of cuDNN Frontend's graph): that kernel's band, ``bf16_rounding`` -- zero values may lie outside it.
    * **hand-over** -- the same prompt once more, fed as the run feeds it (the kernel rows' own results go on), against
      the decode steps: the row of every part by the rule of the run's token line (``token_check``: the logits inside
      the family's band, the ids equal wherever the reference's margin decides them; reported where the family
      declares no band; with more layers than the band is validated at the distance is reported and the ids stay
      gated, so the line is REPORTED where it holds and fails on a wrong token), with the count of equal ids, and
      the distance of the recurrent states -- the rms of the difference over the rms of the decode steps' state
      at the worst layer -- which is printed and never gated: no band is declared for it, and the line says that
      the state a kernel row leaves is judged in the band of its block.  The rows behind the prompt of every
      attention cache are gated byte for byte against the decode steps': this feed leaves them untouched too,
      whatever serves its blocks, and a write there fails the line.
    * **next token** -- where a row of ``EXACT_IDS_BANDS`` served a block (an attention layer on the gated attention
      block): of the same feed as **hand-over**, the ids ``prefill`` returned, the ids the state keeps, and the ids of
      the last token of every part and behind it are those of the decode steps, byte for byte, whatever ``decode``
      runs on and whether or not the family declares a band for its logits.  It counts in ``Checks.judged``.
    * **kernels, a pass** -- with ``kernels``: one pass traced on its own (:func:`pass_kernel_check`).  A failure
      fails the checks; ``Checks.kernels`` and ``Checks.unobserved`` say what was observed.

    Where the held feed judged an attention layer in one call, the line **attention cache** also gates two kinds of
    byte of the held pass's own cache, on every stack and where the line is reported too (the decode steps of
    ``decode`` on kernels): a row behind the prompt is the zeros of the reset state, wherever it lies, and a row of
    a judged call's positions is, at the end of the prompt, byte for byte what the pass went on with there
    (``PassTap.wrote``).  A row that a part of one token wrote is held by neither."""
    if session.prefill_route != PROMPT_PASS or decode.prefill_route == PROMPT_PASS:
        raise ValueError(f"prompt_checks compares a session on route {PROMPT_PASS} with a session on route decode-step")
    if decode.sequences != session.sequences or decode.weights is not session.weights or decode.weights is None:
        raise ValueError("prompt_checks compares two sessions of the same sequences on one load (share=), both loaded")
    if decode.tokens != 1 and decode.draft_tokens is None:
        built = f"with tokens={decode.tokens} ({decode.tokens} tokens per sequence a step): it feeds no prompt through decode steps"
        raise ValueError(
            f"prompt_checks compares with a session that feeds its prompt through decode steps, one token per sequence a step; this one is built {built}"
        )
    if decode.draft_tokens != session.draft_tokens:
        raise ValueError(
            "prompt_checks compares two sessions built with the same draft_tokens=, whose states are of one layout; got draft_tokens="
            f"{session.draft_tokens!r} on route {PROMPT_PASS} and draft_tokens={decode.draft_tokens!r} on route decode-step"
        )
    calls = [list(prompts)] if isinstance(prompts[0], torch.Tensor) else [list(call) for call in prompts]
    asked = sum(int(call[0].numel()) for call in calls)
    if decode.record_steps < asked:
        raise ValueError(
            f"prompt_checks holds the logits behind every part against the record of the decode steps: the session on route decode-step keeps "
            f"{decode.record_steps} steps (record_steps) and the prompt has {asked} tokens"
        )
    session.reset(fresh=True)
    decode.reset(fresh=True)
    # a pass with a kernel row is held with the reference's results going on: judged at every call, and a pass of chains behind it.
    # Every session is fed under the hook, whatever its stack is called: which calls are a kernel row's is read from the plan of each pass
    # the twin of a kernel row that multiplies on a stored weight reads a bf16 copy: where the load kept none it is made for that call
    held = PassTap(session, session.reference_pass_plan, "reference", OnDemand())
    session.pass_tap = held
    try:
        for call in calls:
            mine = session.prefill(call)
    finally:
        session.pass_tap = None
    for call in calls:
        theirs = decode.prefill(call)
    record, state, other = session.prompt_record, session.state, decode.state
    # the rows of the decode steps of the prompt: of a session with draft tokens they are in the record of its prompt
    stepped = decode.record if decode.draft_tokens is None else decode.prompt_record
    tokens, parts = int(record.prompt.shape[1]), list(record.parts)
    on_kernels = ""  # what of the two runs ran on kernels, by the plans they resolved: the byte lines are then reported, not gated
    if decode.step_kernels():
        on_kernels = "the decode steps run on kernels"
    elif any(size == 1 for _, size in parts) and session.step_kernels():
        on_kernels = "a part of one token is a decode step on kernels"
    lines = [
        f"prompt passes against decode steps ({session.sequences} sequence{'s' if session.sequences > 1 else ''}, a prompt of {tokens} tokens fed as "
        f"{parts_text(parts)}; {len(session.model.geometry.layer_kinds)} layers)"
    ]
    wanted = _parts_of([int(call[0].numel()) for call in calls], session.pass_chunk, session.pass_model.page)
    parts_ok = parts == wanted and list(record.calls) == [int(call[0].numel()) for call in calls]
    lines.append(
        f"  parts             the parts are those of the route's rule for {len(calls)} call{'s' if len(calls) > 1 else ''}, from host integers    {_verdict(parts_ok)}"
    )
    position_ok = state.position == other.position == tokens
    lines.append(
        f"  position          the pass's state stands at {state.position}, the decode steps' at {other.position}, behind {tokens} tokens    {_verdict(position_ok)}"
    )
    left_ok, left = _left_lines(session, state, other, on_kernels, held)
    lines += left
    # the row of every part against the decode steps' record at the part's last position: a pass in front of the last part is held too
    pairs = [(mine, theirs, "the ids prefill returned"), (state.greedy, other.greedy, "the ids the state keeps")]
    for index, (position, size) in enumerate(parts):
        last, where = position + size - 1, f"part {index} (positions {position} to {position + size - 1})"
        pairs.append((record.inputs[index], stepped.inputs[last], f"the ids of the last token of {where}"))
        pairs.append((record.outputs[index], stepped.outputs[last], f"the ids behind {where}"))
        pairs.append((record.logits[index], stepped.logits[last], f"the logits behind {where}"))
    token_ok, text = _held(
        pairs,
        f"the ids behind the prompt and the row of each of its {len(parts)} part{'s' if len(parts) != 1 else ''} (the ids of its last token, the ids "
        "behind it, their logits)",
        on_kernels,
    )
    lines.append(f"  first new token   {text}")
    gated = 2 + (0 if on_kernels else 5)  # the integer lines, and where both sides ran reference chains alone the byte lines
    ok = parts_ok and position_ok and left_ok and token_ok
    status, unobserved = "", ""
    unheld = _unjudged(session, parts, held)  # a kernel row of the plans of the passes without a judged call: its calls did not reach the hook
    if unheld:
        lines.append(f"  blocks of a pass  {unheld}    {_verdict(False)}")
        ok = False
    if held.stats:  # a kernel row served a block of the passes: its band, the pass as the run makes it, its kernels
        blocks_ok, block_lines = _pass_block_lines(session, held)
        lines += block_lines
        for band in dict.fromkeys(stats.band for stats in held.stats.values()):
            lines.append(f"    band {band}: {BANDS[band]}")
        gates_ok, gate_lines = _gate_value_lines(held.stats, session.reference_precision)  # of a row that makes them in one call a layer
        lines += gate_lines
        # the same prompt as the run feeds it: the kernel rows' own results go on.  The decode steps' state and record still stand
        last = [position + size - 1 for position, size in parts]
        returned: list = []
        handed_ok, handed = _handed_line(session, calls, parts, list(range(len(parts))), stepped.logits[last], stepped.outputs[last], other, returned=returned)
        lines.append(handed)
        ok = ok and blocks_ok and gates_ok and handed_ok
        if any(stats.band in EXACT_IDS_BANDS for stats in held.stats.values()):
            # an attention layer of the passes is on the block: the ids of that feed are a gate of their own, whatever the decode steps
            # run on -- the tokens behind the prompt and behind every part of it are those the decode steps chose
            ids_ok, text = _handed_ids_line(
                session,
                returned,
                parts,
                [(index, stepped.inputs[at], stepped.outputs[at]) for index, at in enumerate(last)],
                theirs,
                other,
                f"the ids behind the prompt and behind each of its {len(parts)} part{'s' if len(parts) != 1 else ''}",
                "the decode steps",
            )
            lines.append(text)
            ok, gated = ok and ids_ok, gated + 1
        if kernels:
            status, unobserved, kernel_lines = pass_kernel_check(session)
            lines += kernel_lines
            ok = ok and status != census.FAIL
    session.reset(fresh=True)
    decode.reset(fresh=True)
    return Checks(lines, ok, gated, status, unobserved)


def pass_held(session: Session, tokens: int, max_tokens: Optional[int] = None) -> Tuple[int, str]:
    """``(held, what)``: how many tokens of a prompt of ``tokens`` tokens per sequence the pass check of ``session`` holds, and
    the words that say so -- those of the check's first line, and of the line of a run that announces the check.  The
    whole prompt, or its first ``max_tokens`` tokens fed as a prompt of their own.  Where the last part of what is
    held is one token (the route's own parts: ``Session.prompt_parts``) and a block of the session's decode step is
    not the reference chain itself -- by the plan it resolved (``Session.step_kernels``), not by the name of its
    stack -- the prompt is held without that token: such a part is a decode step on kernels, behind which
    ``prompt_checks`` gates no byte."""
    held = tokens if max_tokens is None else min(tokens, int(max_tokens))
    what = f"the first {held:,} of {tokens:,} prompt tokens, fed as a prompt of their own"
    if held == tokens:
        what = f"the whole prompt of {tokens:,} token{'s' if tokens != 1 else ''}"
    if held > 1 and session.prompt_parts(held)[-1][1] == 1 and session.step_kernels():
        held -= 1
        what += f", without token {held}: a part of one token, a decode step of stack {session.stack} that the tokens line of the run's checks holds"
    return held, what


def pass_checks(session: Session, prompts: Sequence[torch.Tensor], max_tokens: Optional[int] = None) -> Checks:
    """The prompt passes of a run against decode steps of the reference stack, for the run's own verdict.  ``session`` is the
    run's session on route ``prompt-pass``, loaded; ``prompts`` the prompt it was fed, one per sequence.  ``run_checks``
    feeds both of its sides by the route and so holds no pass against decode steps (``PASSES_NOT_HELD``); this is the
    check of a run that does.  A session of the reference stack on route ``decode-step`` is built here on the run's
    load (``share=``; a weight the run keeps on its stored format alone -- the library's multiplies of a pass and of the
    step -- has no bf16 copy for the decode steps of the reference stack: they make theirs per call,
    ``weights.OnDemand``), recording a row of every held prompt token, and ``prompt_checks`` feeds both from a
    fresh state: its lines come back under one line that says what was held.  It runs on every stack, the reference
    stack included: the passes of that stack are held to its own decode steps.  Leaves the session reset; the
    session it built goes with the call.

    What is held (``pass_held``): the whole prompt, or its first ``max_tokens`` tokens fed as a prompt of their own (a
    decode step of the reference stack per held token and sequence is what the comparison costs, so a run of a deep
    model bounds it; the line names both counts).  Where a block of the session's decode step is not the reference
    chain itself -- by its plan, not by the name of its stack -- a last part of one token is a decode step on
    kernels, behind which ``prompt_checks`` gates no byte: the prompt is then held without that token -- its
    passes, byte for byte -- and the line says so.  That step is fed in front of the steps whose blocks
    ``run_checks`` judges, so of the run's checks the ``tokens`` line alone holds it: inside the band the family
    declares for its logits, and on finite values where it declares none (``logits_band``).  A prompt of one token
    has no pass: nothing is fed, one line says so, and ``Checks.judged`` is 0.

    For a session built with ``draft_tokens=`` the session built here has the same draft tokens and no drafter: it
    feeds the prompt through the decode steps of such a session, on token 0 of a state of the run's layout, and
    ``prompt_checks`` reads the rows of those steps from the record of its prompt.  The passes of a run with a
    drafter are held like those of a plain run; what its drafter did with the prompt is held by
    ``draft_pass_checks``."""
    if session.prefill_route != PROMPT_PASS:
        raise ValueError(f"pass_checks holds the prompt passes of a session on route {PROMPT_PASS}; this session feeds its prompt on route decode-step")
    held, what = pass_held(session, int(prompts[0].numel()), max_tokens)
    head = f"pass check ({what}; the passes of stack {session.stack} against decode steps of the reference stack)"
    if held < 2:
        return Checks([head, "  passes            a prompt of one token is a decode step: no pass was fed and none is held    REPORTED"], True, 0)
    # a kernel row of a pass that multiplies on a stored weight which the decode step multiplies on too leaves the load without a bf16
    # copy of it: the decode steps of the reference stack then make theirs per call, as the reference of a run's checks does
    uncopied = bool(getattr(session.weights, "uncopied", ()))
    decode = Session(
        session.model,
        session.text,
        session.sequences,
        stack=REFERENCE,
        device=session.device,
        reference_precision=session.reference_precision,
        capacity=session.capacity,
        share=session,
        record_steps=held,
        on_demand=OnDemand() if uncopied else None,
        **({} if session.draft_tokens is None else {"draft_tokens": session.draft_tokens}),  # the decode steps of such a session's prompt
    )
    decode.load()
    checks = prompt_checks(session, decode, [prompt[:held] for prompt in prompts])
    return Checks([head, *checks.lines], checks.ok, checks.judged)


def draft_pass_checks(
    session: Session, prompts: Sequence[torch.Tensor], new: int, max_tokens: Optional[int] = None, stream: Optional[Sequence[int]] = None
) -> Checks:
    """The draft tokens of a run behind its prompt passes against draft tokens behind decode steps, for the run's own
    verdict.  ``session`` is the run's session with a drafter on route ``prompt-pass``, loaded; ``prompts`` the prompt it
    was fed.  The checks that replay a run feed both of their sides by the route (``speculative_checks``,
    ``run_checks``) and so hold no call of the drafter behind a pass against the drafter's passes behind decode
    steps; this is the check of a run that does.  A session on route ``decode-step`` is built here on the run's load
    (``share=``): the run's own stack with the run's overrides of its steps and of its drafter (one that names a block
    only a prompt pass has selects no row of a session that feeds decode steps, and is left out), its draft tokens
    and its drafter -- the session a run with draft tokens builds on the default route -- recording no step as a
    launch sequence.  The drafter's
    weights are the run's too, handed over before its load, where both sessions keep them in the same layouts;
    else the session reads its own.  Its state and its drafter's cache are its own: one sequence of the run's capacity.
    ``drafted_prompt_checks`` then runs both from a fresh state, and its lines come back under one line that says
    what was held.  Leaves the session reset; the session it built goes with the call.

    What is held: the whole prompt, or its first ``max_tokens`` tokens fed as a prompt of their own (a decode step
    and a pass of the drafter per held token is what the other side costs, so a run with a long prompt bounds it;
    the line names both counts), and behind it ``new`` new tokens of each side, the prompt's first among them --
    fewer where the capacity or the record of the run's session does not hold as many, and the line names the count.
    ``stream`` (the new tokens a plain run produced behind the WHOLE prompt) schedules the drafted tokens of the
    steps, as in ``drafted_prompt_checks``; it is not read where the prompt is held in part, since no plain run
    stands behind those tokens.

    The byte lines are gated where every block both sessions ran is a reference chain, read from their plans, and
    REPORTED elsewhere, with what is equal and the count over every step: on a provider stack the drafter's cache
    behind a pass is written by reference chains and behind decode steps by the rows of the drafter's table, and
    no band is declared between the two.  The integer lines are gated on every stack.  Where no step fits -- fewer
    than two new tokens -- nothing is fed, one line says so, and ``Checks.judged`` is 0."""
    if session.prefill_route != PROMPT_PASS or session.drafter is None:
        raise ValueError(
            f"draft_pass_checks holds the draft tokens of a session with a drafter on route {PROMPT_PASS}; this session "
            + ("has no drafter" if session.drafter is None else f"feeds its prompt on route {session.prefill_route}")
        )
    tokens, drafted = int(prompts[0].numel()), session.draft_tokens
    held = tokens if max_tokens is None else min(tokens, int(max_tokens))
    what = f"the whole prompt of {tokens:,} token{'s' if tokens != 1 else ''}"
    if held < tokens:
        what = f"the first {held:,} of {tokens:,} prompt tokens, fed as a prompt of their own"
    # the new tokens of each side: what the run asked for, inside the positions and the recorded steps of the run's session
    most = min(int(new), session.capacity - held - drafted + 1, session.record_steps + 1)
    said = f"{most} new tokens" if most == int(new) else f"{most} of {int(new)} new tokens, which the capacity and the record of the run's session hold"
    head = f"draft check ({what}, then {said}; draft tokens behind the passes of stack {session.stack} against draft tokens behind its decode steps)"
    if most < 2:
        return Checks([head, "  steps             fewer than two new tokens fit behind the held prompt: no step was run and none is held    REPORTED"], True, 0)
    of_passes = session._overrides(of_pass=True)  # the overrides of blocks a pass alone has: no block of a session on route decode-step
    decode = Session(
        session.model,
        session.text,
        session.sequences,
        stack=session.stack,
        device=session.device,
        overrides={block: key for block, key in session.overrides.items() if block not in of_passes},
        reference_precision=session.reference_precision,
        capacity=session.capacity,
        share=session,
        record_steps=most - 1,
        draft_tokens=drafted,
        drafter=session.drafter,
        max_model_len=session.max_model_len,
    )
    decode.resolve()
    if tuple(decode._draft_layouts()) == tuple(session._draft_layouts()):  # the same drafter, its weights in the same layouts: read once
        decode.draft_weights = session.draft_weights
    decode.load()
    scheduled = stream if held == tokens else None  # a plain run's tokens stand behind the whole prompt alone
    if scheduled is not None and len(scheduled) < most + drafted - 1:
        scheduled = None
    checks = drafted_prompt_checks(session, decode, [prompt[:held] for prompt in prompts], most, scheduled)
    return Checks([head, *checks.lines], checks.ok, checks.judged)


@dataclass
class Stream:
    """The token stream of a run of decode steps, kept for a comparison: per step the ids fed, the logits and the greedy
    ids of every sequence."""

    inputs: torch.Tensor  # [steps, sequences] int32
    logits: torch.Tensor  # [steps, sequences, vocabulary] bf16
    outputs: torch.Tensor  # [steps, sequences] int32

    @classmethod
    def of(cls, decode: Session, max_steps: Optional[int] = None) -> "Stream":
        """What ``decode`` -- a session of one token per sequence -- has recorded of its run so far: copies, so that the
        session can go on (its own checks reset it)."""
        if decode.tokens != 1:
            raise ValueError("a token stream is the record of decode steps: of a session of one token per sequence")
        if decode.prefill_route == PROMPT_PASS:  # its record starts behind its prompt: a stream is fed again from position 0
            raise ValueError(
                f"a token stream is the record of a run from its first token, fed again from a fresh state; the record of a session on route {PROMPT_PASS} "
                "holds the steps behind its prompt alone: take the stream of a session on route decode-step"
            )
        record = decode.record
        steps = min(record.count, record.inputs.shape[0], *(() if max_steps is None else (max_steps,)))
        return cls(record.inputs[:steps].clone(), record.logits[:steps].clone(), record.outputs[:steps].clone())

    @property
    def steps(self) -> int:
        return int(self.inputs.shape[0])


def accept_schedule(tokens: int, steps: int) -> List[Tuple[int, int]]:
    """The verify steps that cover a token stream of ``steps`` decode steps at ``tokens`` tokens per sequence, as ``(first
    token of the step in the stream, tokens kept behind the first)``: the kept counts go 0, 1, .., tokens - 1 and round
    again, each step starting where the kept tokens of the one before it end, for as long as a whole step fits.
    ``ValueError`` for a stream too short to keep every count once."""
    schedule, start = [], 0
    while start + tokens <= steps:
        kept = len(schedule) % tokens
        schedule.append((start, kept))
        start += kept + 1
    if len(schedule) < tokens:
        need = tokens * (tokens - 1) // 2 + tokens
        raise ValueError(
            f"a comparison that keeps every count of tokens from 0 to {tokens - 1} once needs a stream of {need} decode steps at {tokens} tokens "
            f"per sequence; this one has {steps}"
        )
    return schedule


#: the blocks in front of a model's first mixer: where each is the same row of the table in two plans and that row states that
#: a row alone is the row in a batch on the GPU class (``batch_invariant``), the two plans feed that mixer the same bytes
FRONT_BLOCKS = ("embedding", "add_norm_quantize", "projection.fp8.in")


def _first_layer_fed_alike(session: Session, decode: Session) -> bool:
    """Whether the first layer's mixer is fed the same bytes by both sessions by the table's own statements: every block in
    front of it is the same provider row in both plans, and -- unless it is the embedding lookup -- a row that gates batch
    invariance on this GPU class (its bytes do not move with the row count)."""
    cc = session.plan.facts.cc
    cls = f"cc{cc[0]}.{cc[1]}"
    for name in FRONT_BLOCKS:
        mine, theirs = session.plan.rows.get(name), decode.plan.rows.get(name)
        if mine is None or theirs is None or mine.key != theirs.key or mine.fallback != theirs.fallback:
            return False
        if name != FRONT_BLOCKS[0] and not (cls in mine.batch_invariant and cls in theirs.batch_invariant):
            return False
    return True


class _KeptState:
    """What a run of verify steps stands on against the decode steps of the kept tokens, compared after every step
    (``DecodeState.standing`` of both): the rule of the line ``kept state``.  A linear-attention layer whose three history
    taps were the same bytes at every comparison was fed the same rows by both runs, and its recurrent state is gated by
    the state rule of band ``gdn_step``; a layer whose taps differ is printed, and so are the attention layers' caches."""

    def __init__(self, layer_kinds):
        self.linear = [i for i, kind in enumerate(layer_kinds) if kind == "linear_attention"]
        self.same_rows = {i: True for i in self.linear}  # the layers whose history taps were byte-equal at every comparison so far
        # per layer and comparison: (elements inside the band, elements, largest distance, within the cap, finite, kept)
        self.compared = {i: [] for i in self.linear}
        self.cache_equal, self.cache_units = {}, 0.0
        self.equal = {}  # layer -> byte-equal at every comparison so far, state and cache alike

    def add(self, mine, theirs, kept: int) -> None:
        """One comparison: ``mine`` / ``theirs`` are ``standing()`` of the two runs, ``kept`` the count the step kept."""
        for i, (own, other) in enumerate(zip(mine, theirs)):
            equal = bytes_equal(own, other)
            self.equal[i] = self.equal.get(i, True) and equal
            if i in self.compared:
                (state, taps), (ref_state, ref_taps) = own, other
                self.same_rows[i] = self.same_rows[i] and bytes_equal(taps, ref_taps)
                distance = (state - ref_state).abs() / max(1.0, float(ref_state.abs().amax()))
                inside = distance <= GDN_STATE_BAND  # False for a NaN
                finite = bool(torch.isfinite(state).all())
                self.compared[i].append((int(inside.sum()), distance.numel(), float(distance.amax()), bool((distance <= GDN_STATE_CAP).all()), finite, kept))
            else:
                self.cache_equal[i] = self.cache_equal.get(i, True) and equal
                if not equal:  # caches of two lengths: the two runs do not stand at the same position
                    units = [float(bf16_units(a, b).amax()) if a.shape == b.shape else float("inf") for a, b in zip(own, other)]
                    self.cache_units = _largest(self.cache_units, max(units))

    def line(self, first_layer_fed_alike: bool) -> Tuple[bool, str, int, str]:
        """``(held, the text of the line, linear-attention layers gated, its verdict)``.  ``first_layer_fed_alike``: the
        table itself says that both runs feed the first layer the same bytes -- other taps there are no rounding."""
        linear, compared, same_rows = self.linear, self.compared, self.same_rows

        def worst(layers_of) -> Tuple[float, str]:
            found = [(largest, f"layer {i}, after keeping {kept}") for i in layers_of for _, _, largest, _, _, kept in compared[i]]
            return max(found, key=lambda item: (math.isnan(item[0]), item[0]), default=(0.0, "no layer"))

        gated = [i for i in linear if same_rows[i]]
        loose = [i for i in linear if not same_rows[i]]
        # the first layer, where the table itself says that both runs feed it the same bytes: other taps there are no rounding
        astray = bool(linear) and linear[0] == 0 and not same_rows[0] and first_layer_fed_alike
        inside = sum(count for i in gated for count, *_ in compared[i])
        elements = sum(total for i in gated for _, total, *_ in compared[i])
        # with no layer gated nothing is judged here: the line is then REPORTED and fails nothing
        state_ok = not gated or (all(within and finite for i in gated for _, _, _, within, finite, _ in compared[i]) and inside > GDN_STATE_SHARE * elements)
        state_ok = state_ok and not astray
        text = (
            f"after each step, the state of the kept tokens against the state of that many decode steps: {len(gated)} of {len(linear)} linear-attention "
            f"layers were fed the same rows by both runs (their history taps byte-equal at every comparison)"
        )
        if gated:
            text += f": recurrent state {inside / max(elements, 1):.4%} within {GDN_STATE_BAND:g}, largest distance {worst(gated)[0]:.1e} ({worst(gated)[1]})"
        if loose:
            text += f"; in the {len(loose)} fed other rows, largest distance {worst(loose)[0]:.1e} ({worst(loose)[1]}; printed, not gated)"
        if astray:
            text += (
                "; LAYER 0 IS FED THE SAME BYTES BY BOTH RUNS (the same row-wise kernels in front of it) AND ITS HISTORY TAPS DIFFER: "
                "the verify run does not stand where its kept tokens end"
            )
        if self.cache_equal:
            text += f"; cached keys and values byte-equal in {sum(self.cache_equal.values())} of {len(self.cache_equal)} attention layers"
            text += f", largest distance {self.cache_units:.2f} bf16 units (printed, not gated)" if not all(self.cache_equal.values()) else ""
        return state_ok, text, len(gated), (_verdict(state_ok) if gated or astray else "REPORTED")


def verify_checks(session: Session, decode: Session, stream: Optional[Stream] = None) -> Checks:
    """The verify steps of ``session`` (several tokens per sequence) against the decode steps of ``decode``: a session of
    one token per sequence, for the same sequences, on the same weights, whose run is the token stream both are fed
    (``stream``; default: what ``decode`` has recorded).

    The stream goes through ``session`` in verify steps (:func:`accept_schedule`): each is fed ``tokens`` tokens of the
    stream per sequence and keeps 0, 1, .., ``tokens - 1`` of them behind the first in turn, so every count is kept at
    least once and every step after the first starts from a state a partial keep left.  Every row of every step is a
    token of the stream given the stream in front of it, so each is compared with the decode step of the same token:

    * **tokens** -- the greedy token and the logits of every row against the decode step's, by the family's declared logits
      band (:func:`token_check`; REPORTED where the family declares none or the model is deeper than the band is
      validated at, the tokens then still gated: :func:`logits_band`).  The two runs are not byte-equal by
      construction: a block that is called at another row count may take another kernel, and the entry of the verify
      step states its own difference (below).
    * **kept state** -- after every step, what the verify run stands on (``DecodeState.standing``) against the state of
      the decode steps of the kept tokens.  A linear-attention layer whose three history taps are the same bytes in both
      runs at every comparison was fed the same rows by both, so there the two kernels are what is compared: its
      recurrent state is gated by the state rule of band ``gdn_step`` (the share within the band, the cap, finite).
      A layer whose taps differ was fed other rows -- a block in front of it rounds otherwise at another row count --
      and its distance is printed, not gated: that every token's state is the state of that many decode steps on the
      SAME rows is the block line of the session's own checks, in every layer.  The caches of the attention layers
      are printed likewise.  With no layer gated the line is REPORTED, never PASS.  One layer cannot be excused that
      way: where the model's first layer is a linear-attention layer and every block in front of it is the same
      row-wise kernel in both plans (the same provider row, gated on batch invariance on this GPU class), both runs
      feed it the same bytes by the table's own statements -- taps that differ there mean that the verify run does
      not stand where its kept tokens end, and the line FAILS.
    * what the entry of the verify block states about one sequence alone and among several (``Block.batch_note``), where
      it states something.

    The verify session keeps the steps of the schedule as its record -- its own checks (``run_checks``) and its traced
    pass then run on them -- and ``decode`` is left reset."""
    tokens, sequences = session.tokens, session.sequences
    if tokens == 1 or decode.tokens != 1:
        raise ValueError("verify_checks compares a session of several tokens per sequence (tokens=) with a session of one token per sequence")
    if decode.sequences != sequences or decode.weights is not session.weights or decode.weights is None:
        raise ValueError("verify_checks compares two sessions of the same sequences on one load (share=), both loaded")
    stream = Stream.of(decode) if stream is None else stream
    schedule = accept_schedule(tokens, stream.steps)
    if len(schedule) > session.record_steps:
        raise ValueError(f"the verify session records {session.record_steps} steps; this comparison makes {len(schedule)} (record_steps=)")
    session.reset(fresh=True)
    decode.reset(fresh=True)
    standing, layers = _KeptState(session.model.geometry.layer_kinds), len(session.model.geometry.layer_kinds)
    verify_logits, decode_logits, verify_ids, decode_ids = [], [], [], []
    for start, kept in schedule:
        ids = stream.inputs[start : start + tokens].t().contiguous()  # [sequences, tokens]: the stream's tokens of this step
        verify_ids.append(session.verify(ids, kept))
        verify_logits.append(session.record.logits[session.record.count - 1].clone())
        steps = stream.logits[start : start + tokens]  # [tokens, sequences, vocabulary] -> the step's row order, sequence by sequence
        decode_logits.append(steps.transpose(0, 1).reshape(sequences * tokens, -1))
        decode_ids.append(stream.outputs[start : start + tokens].t())
        while decode.state.position < start + kept + 1:
            decode._advance(stream.inputs[decode.state.position])
        standing.add(session.state.standing(), decode.state.standing(), kept)
    a, r = torch.cat(verify_logits), torch.cat(decode_logits)
    ids_a, ids_r = torch.cat([ids.reshape(-1) for ids in verify_ids]), torch.cat([ids.reshape(-1) for ids in decode_ids])
    band_units, reported = logits_band(session.model)
    tokens_ok, tokens_text = token_check(a, r, ids_a, ids_r, band_units, reported, session.kept_out)
    tokens_text = tokens_text.replace("equal to the reference;", "equal;")  # of this comparison: the decode steps, named in front
    tokens_text = f"{int((ids_a == ids_r).sum())} of {ids_a.numel()} greedy tokens equal to those of the decode steps of the same tokens; " + tokens_text

    state_ok, text, gated, state_verdict = standing.line(_first_layer_fed_alike(session, decode))
    counts = ", ".join(str(kept) for _, kept in schedule)
    lines = [
        f"verify against decode ({sequences} sequence{'s' if sequences > 1 else ''} x {tokens} tokens per sequence, {len(schedule)} verify steps over "
        f"{schedule[-1][0] + tokens} tokens of a run of {stream.steps} decode steps; tokens kept behind the first: {counts}; {layers} layers)"
    ]
    lines.append(f"  tokens            {tokens_text}    {_token_verdict(tokens_ok, band_units, reported)}")
    lines.append(f"  kept state        {text}    {state_verdict}")
    for name, block in session.plan.items():
        if getattr(block, "batch_note", ""):
            lines.append(f"    {name}: {block.batch_note}")
    decode.reset(fresh=True)
    return Checks(lines, tokens_ok and state_ok, gated)


class _Shadow:
    """The drafter's passes of a run written out a second time, for the two lines ``speculative_checks`` adds for a session
    with a drafter.  It keeps a cache of its own and its own books: the kept tokens of the run in order -- the prompt, then
    the tokens of the rows every step kept -- and, for every kept position, the model's final-norm row of it.  A position
    gets its pass when the token that follows it is known.  The positions of the prompt get theirs at ONE row each, as the
    session's -- or, of a prompt that was fed in prompt passes, at the launch shapes of that route (``over_prompt``): the
    position in front of every part at one row, the positions of a part but the last in ONE call of the drafter, of
    that many rows, on the plan of that call.  The positions a verify step kept get theirs in ONE call of that step's
    rows -- the kept rows from these
    books, each with the token that follows it, and behind them the rows the step did not keep (``keep(.., rest=)``) --
    because a kernel of the drafter's plan may be another at another row count (a library's attention states no equality
    between the two), and the lines hold bytes: the launch shape is the session's, and which rows are kept, which
    position the call starts at and which of its rows goes on are still decided here.  The passes of a step are then
    the head on the last kept row and, for every later draft, ``body`` on the row and the proposal of the pass before,
    one position further, and the head.  It never calls the drafter's ``draft``: that function is what the lines hold.
    Both sides run the same blocks, so the lines hold which rows, tokens and positions a step's passes are handed -- not
    the arithmetic of a block."""

    def __init__(self, session: Session):
        self.drafter, self.weights, self.call, self.passes = session.drafter, session.draft_weights, session._draft_call, session.draft_tokens
        self.cache = session.draft_cache()  # in the layout of the session's: the blocks of its plans are handed either
        self.tokens: List[torch.Tensor] = []  # the kept token of every position, [sequences] each
        self.rows: List[torch.Tensor] = []  # the model's final-norm row of every kept position, [sequences, hidden] each
        self.done = 0  # the positions whose pass has run
        self.last = None  # the output row of the last of them
        self.rest = None  # behind the rows a verify step kept: the rows it did not keep and the greedy id after each
        self.cache_steps = self.proposal_steps = 0  # the steps whose cache / whose proposals were the session's

    def keep(self, tokens: torch.Tensor, hidden: torch.Tensor, rest: Optional[tuple] = None) -> None:
        """``tokens`` ``[sequences, n]`` were kept at the next ``n`` positions; ``hidden`` ``[sequences, n, hidden]`` are
        the model's final-norm rows of the steps that fed them (copied: the model's next step may write its buffer).
        ``rest``, of a verify step: ``(rows [sequences, m, hidden], ids [sequences, m])`` of the rows behind its kept
        ones, which fill the call of its pass to the step's row count and are never kept."""
        for t in range(tokens.shape[1]):
            self.tokens.append(tokens[:, t].clone())
            self.rows.append(hidden[:, t].clone())
        self.rest = None if rest is None else (rest[0].clone(), rest[1].clone())

    def over_prompt(self, parts: Sequence[tuple], writing) -> None:
        """The prompt in these books was fed on route ``prompt-pass`` in ``parts`` -- ``(position, tokens)`` each, from
        position 0: its positions get their passes at the launch shapes of that route, by the route's rule written out
        here from the books.  In front of every part but the first, the position in front of it: one row, with the
        first token of the part.  Behind a part of two tokens or more, ONE call of the drafter over the positions of
        the part but the last -- the rows these books hold of them, each with the token that follows it -- from the
        position the part begins at, inside ``writing(rows per sequence)``, which names the plan of that call to the
        session's block calls (``Session._writing``).  The last position of the prompt is left to the first step."""
        for position, tokens in parts:
            if position:  # the pass in front of the part: it must be the next position without one
                if self.done != position - 1:
                    raise ValueError(
                        f"the parts of the prompt are not contiguous from position 0: a part begins at {position} behind {self.done + 1} positions"
                    )
                self.last = self.drafter.body(self.call, self.weights, self.cache, self.rows[position - 1], self.tokens[position], position - 1)
                self.done = position
            if tokens > 1:
                rows = torch.stack(self.rows[position : position + tokens - 1], dim=1).flatten(0, 1)  # sequence by sequence
                following = torch.stack(self.tokens[position + 1 : position + tokens], dim=1).reshape(-1).contiguous()
                with writing(tokens - 1):
                    self.drafter.write(self.call, self.weights, self.cache, rows, following, position)
                self.done = position + tokens - 1

    def step(self, first: torch.Tensor) -> torch.Tensor:
        """The passes of the step whose window starts with ``first`` ``[sequences]``, the token that follows the last kept
        position -> the proposals ``[sequences, passes]``."""
        following = [*self.tokens[1:], first]
        if self.rest is not None and self.done < len(self.rows):  # the positions a verify step kept: one call of that step's rows
            kept = len(self.rows) - self.done
            rows = torch.cat([torch.stack(self.rows[self.done :], dim=1), self.rest[0]], dim=1)  # [sequences, tokens, hidden]
            ids = torch.cat([torch.stack(following[self.done :], dim=1), self.rest[1]], dim=1)  # [sequences, tokens]
            out = self.drafter.body(self.call, self.weights, self.cache, rows.flatten(0, 1), ids.reshape(-1).contiguous(), self.done)
            self.last = out.unflatten(0, tuple(rows.shape[:2]))[:, kept - 1]  # the row of the last kept position goes on
            self.done, self.rest = len(self.rows), None
        while self.done < len(self.rows):  # every kept position of the prompt that has not had its pass: one row, the token that follows it
            self.last = self.drafter.body(self.call, self.weights, self.cache, self.rows[self.done], following[self.done], self.done)
            self.done += 1
        row, drafts = self.last, [self.drafter.propose(self.call, self.weights, self.last)]
        for index in range(1, self.passes):
            row = self.drafter.body(self.call, self.weights, self.cache, row, drafts[-1], self.done - 1 + index, index)
            drafts.append(self.drafter.propose(self.call, self.weights, row, index))
        return torch.stack(drafts, dim=1)

    def compare(self, session: Session, recorded: torch.Tensor, proposals: torch.Tensor) -> None:
        """After the passes of a step on both sides: the session's cache up to the last kept position against this one's, and
        the proposals the session's own run recorded for the step against this one's."""
        mine, theirs = session.state.draft, self.cache
        upto, bf16 = self.done, torch.bfloat16  # positions 0 .. Q - 1: what the first pass of the step and the prompt's passes wrote from the model's rows
        held = [(cache.keys(upto, bf16), cache.values(upto, bf16)) for cache in (mine, theirs)]  # through the accessors: either layout
        self.cache_steps += int(bytes_equal(*held))
        self.proposal_steps += int(torch.equal(recorded, proposals))


def forced_drafts(following: Sequence[int], length: int, k: int, vocab: int, variant: int = 0) -> List[int]:
    """The ``k`` drafted tokens of a scheduled verify step, for a run that schedules how many tokens its steps keep.
    ``following`` are the tokens a plain run produced behind the token kept last.  The first ``length`` drafted tokens are
    ``following[:length]``, the next is another token than ``following[length]``, and the rest are filler that differs
    with ``variant`` -- so a step that is correct keeps exactly ``length`` drafted tokens by the greedy rule, and two
    variants of a step differ behind its kept tokens alone.  ``ValueError`` for a length outside ``0 .. k`` or a
    ``following`` too short to say which token the first rejected draft must not be."""
    if not 0 <= length <= k or len(following) < min(length + 1, k):
        raise ValueError(
            f"a step of {k} drafted tokens keeps 0 to {k} of them and needs the tokens behind the kept one; got length={length}, {len(following)} tokens"
        )
    drafts = [int(token) for token in following[:length]]
    if length < k:
        wrong = (int(following[length]) + 1) % vocab  # another token than the one the plain run produced there
        drafts += [wrong, *((wrong + 1 + variant + index) % vocab for index in range(k - length - 1))]
    return drafts


def recorded_speculative(session: Session) -> Tuple[bool, List[str]]:
    """The lines of a request whose verify steps were replays of the recorded verify step (``Session.mixed``), for what no
    recomputation from Python sees -- ``(held, lines)``, read behind the request and before the session is reset:

    * **recorded step** -- the pair the host read of every step, which the sequence's own two copies wrote, against the
      record of the same step: the window as it was fed -- copied in front of the replay -- and the ids the replay
      chose.  (That record is what the comparisons with steps launched from Python hold, logits included.)
    * under it the step's own last launches, read behind the request (``Session.read_tail``): the window's token 0, the
      kept-count row, the kept rows, the position rows -- each against arithmetic from host integers.  Behind a last
      step launched from Python those buffers hold what the last replay left: the line is then REPORTED;
    * what the one writer outside a recording wrote (``Session.handed``): in front of the first step of the request
      and of its prompt, and nothing behind -- a writer that wrote in front of every replay would repair a wrong tail.
      Where the drafter's passes were replays too (``Session.drafted``) the rows of their first pass at the rows of a
      verify step are written in front of the SECOND step, the first that has such a pass, and nothing behind it;
    * and the window's token 0 at EVERY step, which the tail reads behind the last one alone: by the pairs the host
      read, token 0 of a window is the greedy id of the row the step in front kept by the greedy rule (of the prompt's
      last step, for the first window, where the prompt's record holds it).  Integers of reads the run made already:
      gated on every model, also where the family declares no logits band."""
    record, pairs = session.record, session.pairs_read
    held = min(record.count, record.inputs.shape[0], len(pairs))
    windows, chosen = record.inputs[:held].tolist(), record.outputs[:held].tolist()

    def rows(pair, which):
        return [token for sequence in pair for token in sequence[which]]

    wrong = [step for step in range(held) if rows(pairs[step], 0) != windows[step] or rows(pairs[step], 1) != chosen[step]]
    pair_ok = len(pairs) == record.count and not wrong
    steps = "every step" if held == record.count else f"the first {held} steps"
    first = f" (first at step {wrong[0]})" if wrong else ("" if pair_ok else f" (the session read {len(pairs)} pairs)")
    passes = "each behind ONE replay of the drafter's recorded passes" if session.drafted else "behind passes of the drafter launched from Python"
    lines = [
        f"  recorded step     the {record.count} verify steps were replays of the recorded verify step, {passes}"
        f": the pair the host read of {steps} is the window the step was fed and the ids it chose    {_verdict(pair_ok)}{first}"
    ]
    parts = session.tail_parts
    if session.tail is None or parts is None:
        tail_ok, text = False, "the step's own last launches were not read behind the request (Session.read_tail)"
    else:
        tail_ok, off = all(parts.values()), [name for name, ok in parts.items() if not ok]
        drafter = ", and the rows of the drafter's cache where its passes left them," if DRAFT_ROW in parts else ""
        text = (
            f"behind the request the window's token 0, the kept-count row, the kept rows and the position rows{drafter} " f"stood at position {session.tail[2]}"
        )
        if off:
            text = f"behind the request, at position {session.tail[2]}, these did NOT hold what the request left: {', '.join(off)}"
        elif session.tail[0] is None:  # nothing of the verify step was judged: its buffers hold what the last replay left
            text = (
                f"the last step of the request was launched from Python: the window's token 0, the kept-count row, the kept rows and the position "
                f"rows hold what the last replay left and are not judged behind it (position {session.tail[2]})"
            )
    reported = session.tail is not None and parts is not None and tail_ok and session.tail[0] is None
    lines.append(f"                    {text}    {'REPORTED' if reported else _verdict(tail_ok)}")
    second = ("draft", 1, DRAFT_ROWS)  # the first pass at the rows of a verify step: the second step is the first that has one
    late = [f"{what} in front of {kind} step {step}" for kind, step, what in session.handed if step > 0 and (kind, step, what) != second]
    wrote = ", ".join(f"{what} ({kind} step {step})" for kind, step, what in session.handed) or "nothing"
    behind = "the second step" if second in session.handed else "the first step"
    text = f"in front of the replays the session wrote {wrote}" + (f"; behind {behind}: {', '.join(late)}" if late else f", and nothing behind {behind}")
    lines.append(f"                    {text}    {_verdict(not late)}")
    # the window's token 0 of every step, by the pairs the host read: the greedy id of the row the step in front kept
    fed = session.prompt_record
    prompted = fed is not None and 0 < fed.count <= fed.outputs.shape[0]  # the prompt's record holds the prompt's last step
    front = fed.outputs[fed.count - 1].tolist() if prompted else None  # the ids that step chose
    strays = []
    for step, pair in enumerate(pairs):
        if step:
            before = pairs[step - 1]
            count = accepted([sequence[0] for sequence in before], [sequence[1] for sequence in before])
            front = [sequence[1][count] for sequence in before]
        if front is not None and [sequence[0][0] for sequence in pair] != front:
            strays.append(step)
    whole = len(pairs) == record.count  # the pairs are those of consecutive steps
    if whole:
        windows = "every window" if prompted else "every window behind the first"
        text = f"by the pairs the host read, token 0 of {windows} is the greedy id of the row the step in front kept" + (
            " (of the prompt's last step, for the first window)" if prompted else ""
        )
    else:
        text = f"token 0 of the windows is not judged: the session read {len(pairs)} pairs of {record.count} verify steps"
    token_ok = whole and not strays
    lines.append(f"                    {text}    {_verdict(token_ok)}{f' (first at step {strays[0]})' if whole and strays else ''}")
    return pair_ok and tail_ok and not late and token_ok, lines


def kept_schedule(k: int, steps: int, seed: int = 0) -> List[int]:
    """How many drafted tokens each of ``steps`` verify steps is drafted to keep (:func:`forced_drafts`), at ``k`` draft
    tokens a step, for a test that holds a recorded verify step to the step launched from Python: ``0 0 k k 0 k`` --
    none behind none, all behind all, none behind all and all behind none --, then every count ``0 .. k``, then counts
    drawn from ``seed``.  A schedule that cycles through the counts, as the forced run of the program does, holds one
    of those four orders at most."""
    head = [0, 0, k, k, 0, k, *range(k + 1)]
    more = max(steps - len(head), 0)
    drawn = torch.randint(0, k + 1, (more,), generator=torch.Generator().manual_seed(seed)).tolist()
    return (head + drawn)[:steps]


def speculative_checks(session: Session, decode: Session, scheduled: Optional[Sequence[int]] = None) -> Checks:
    """The run of ``session`` -- built with ``draft_tokens=``: a prompt through decode steps, then verify steps on the same
    state -- against decode steps of the same tokens on ``decode``, a session of one token per sequence for the same
    sequences on the same weights.

    What the session recorded is replayed from a zero state: its prompt, the windows it verified, the counts it kept.
    ``decode`` is fed the same kept tokens -- the prompt, then per verify step the tokens of the kept rows -- so every
    kept row is a token given the same tokens in front of it in both runs.  Rows behind the kept ones follow a token the
    kept run never had and are not compared.  The lines:

    * **tokens** -- every kept row against the decode step of the same position, by the family's declared logits band
      (:func:`token_check`); and the greedy rule of the loop itself: the first token of every window is the greedy token
      of the row the step before kept last (of the prompt's last step, for the first window), and every kept drafted
      token is the greedy token of the row in front of it -- a loop that keeps a count it did not compare, or emits a
      drafted token, fails here.  Where the family declares no band the line is REPORTED: how many kept tokens equal
      the decode step's choice, the first that differs, and how many are greedy tokens of the session's own steps.
      For a model deeper than the band is validated at (:func:`logits_band`) the distance alone is reported: the
      tokens and the greedy rule stay gated.
    * **kept state** -- after every verify step, what the session stands on against the decode session's state, by the
      rule of :func:`verify_checks` (gated in the linear-attention layers both runs fed the same rows).
    * **position** -- after the prompt and after every verify step the session's position is the decode session's and
      the count of the prompt's tokens and the kept ones, and its state stands on the token the step kept; and the
      session's OWN run ended at that position on the token its last step kept (read before the first replay; held when
      every step it ran is in its record).  Integers: no rounding is involved, on any stack.
    * **prompt** -- after the prompt, what every layer stands on (the attention caches included) and the logits and ids
      of every prompt step are the decode session's bytes.  Both ran the same decode rows at the same row count, on the
      same kernels: gated on every stack.  On route ``prompt-pass`` the rows are those of the prompt's parts: both
      sessions were fed the same parts, a pass on the same rows of its plan.
    * **recorded** -- the ids and logits of every step the session recorded of its own run, the prompt's decode steps
      and the verify steps, are the bytes of the first replay.  The replays here are driven by this comparison (the
      family's step on the session's plans and state); this line and the own run's position hold that what they judge
      is the run the session's own methods ran.  Two runs of the same kernels on the same rows: gated on every stack.
      On route ``prompt-pass`` the rows of the prompt are those of its parts, and the line also holds that the replay
      fed the parts the run recorded: a replay that feeds the prompt another way fails here by name.
    * **bytes** -- the logits of every kept row and what every layer stands on after every verify step are the decode
      session's bytes.  Gated on the reference stack, where a verify step is that many decode steps of the same chain;
      REPORTED on a provider stack, where the two kinds of step launch other kernels for some blocks.
    * **rejected rows** -- the verify steps are replayed a second time with other tokens behind the kept ones: the ids
      and logits of every kept row and what the session stands on after every step are byte-identical to the first
      replay.  A kept row does not read what a rejected token wrote; no rounding separates the two replays on any stack.
    * **acceptance** -- with ``scheduled`` (the count each step was scheduled to keep, as :func:`forced_drafts` drafts
      it): every step in front of the first near-tie among the compared rows kept its scheduled count, and every count
      from 0 to ``draft_tokens`` was kept at least once.  Where the first step holds such a near-tie no step was held
      to its schedule: the line is then REPORTED, never PASS, and still fails on a count that was never kept.

    For a session with a drafter the first replay runs the drafter's passes as the session runs them, and a shadow run
    beside it writes them out from books of its own, at the row counts the session launches them at (:class:`_Shadow`).
    Two more lines:

    * **drafter cache** -- after the passes of every step, the session's drafter cache up to the last kept position is
      the shadow's, byte for byte.  It sees the rows, tokens and positions of the first pass of a step and of the passes
      over the prompt: a pass one position off, a prompt position without its pass, a drafted token where the kept one
      belongs, the rows of an older step.  It does not see which row the step goes on from, nor the later passes.
    * **draft proposals** -- the proposals the session's own run recorded for every step are the shadow's.  It sees the
      row a step goes on from and what every later pass is handed.

    Both sides call the same blocks: neither line is a check of a block's arithmetic.

    **A session on route ``prompt-pass``** fed its prompt in parts, and so does everything here that feeds it again: both
    replays, and the session of one token per sequence beside the first, which is on the route too -- another pair
    of sessions is refused by name in front of the first reset (``OTHER_ROUTE``).  Each replay feeds the parts the
    run recorded, launched from Python, as the run fed them: with a drafter the drafter's pass in front of every
    part and its one call behind every pass.  The shadow keeps the
    final-norm rows every pass hands over (``Session.rows_tap``) and writes the drafter's passes over the prompt out
    from them at the launch shapes of the route (``_Shadow.over_prompt``).  Both sides then ran the same passes, so no
    line here holds a pass against decode steps: ``prompt_checks`` holds the model's side of the two routes and
    ``drafted_prompt_checks`` the drafter's.

    Both sessions are left reset; ``session`` keeps its records, so its traced pass and its own checks (``run_checks``)
    run on them afterwards -- a new prompt set starts with ``Session.reset``, as always.  The comparison is made once
    per run, on the session as its run left it: a session that stands behind no verify step and holds recorded ones was
    reset since (by this comparison), and is a ``ValueError``.  The comparison keeps what the session stands on after
    every replayed step until the second replay has ended."""
    if session.draft_tokens is None or decode.tokens != 1:
        raise ValueError("speculative_checks compares a session built with draft_tokens= with a session of one token per sequence")
    if decode.sequences != session.sequences or decode.weights is not session.weights or decode.weights is None:
        raise ValueError("speculative_checks compares two sessions of the same sequences on one load (share=), both loaded")
    session._closed("speculative_checks")
    routed = session.prefill_route == PROMPT_PASS  # the prompt was fed in parts: both sides feed it again in those parts
    if routed and decode.prefill_route != PROMPT_PASS:
        raise ValueError(OTHER_ROUTE.format(mine=session.prefill_route, theirs=decode.prefill_route))
    S, T, vocab = session.sequences, session.tokens, session.model.geometry.vocab
    ran, ran_prompt = session.record, session.prompt_record  # the session's own run: what it recorded of its steps
    steps = min(ran.count, ran.inputs.shape[0])
    if steps < 1:
        raise ValueError("speculative_checks compares the verify steps a session recorded behind its prompt; this session recorded none")
    # ... and where that run left the session, read before the first replay resets it: the position, the token it stands on
    own_position, own_kept = session.state.position, session.state.accepted
    if not session.state.verify_steps:
        raise ValueError(
            f"speculative_checks holds a session where its run left it; this session recorded {steps} verify step{'s' if steps > 1 else ''} and stands "
            "behind none: it was reset since (the comparison leaves a session reset with its records, so it is made once per run)"
        )
    windows = session.record.inputs[:steps].clone().view(steps, S, T)
    counts = list(session.record.accepted[:steps])
    prompt = ran_prompt.prompt
    prompt = torch.zeros((S, 0), dtype=torch.int32, device=session.device) if prompt is None else prompt
    fed, layers = int(prompt.shape[1]), len(session.model.geometry.layer_kinds)
    if scheduled is not None and len(scheduled) != steps:
        raise ValueError(f"the schedule names {len(scheduled)} steps; the session recorded {steps}")

    def held(state) -> list:
        return [tuple(t.clone() for t in layer) for layer in state.standing()]

    # ---- the first replay, with the decode session beside it (and, with a drafter, the shadow of its passes)
    session.reset(fresh=True)
    decode.reset(fresh=True)
    shadow = _Shadow(session) if session.drafter is not None else None
    prompt_steps = layers_alike = greedy_kept = greedy_all = as_ran = 0
    recorded = min(fed, ran_prompt.inputs.shape[0])  # the prompt steps whose ids and logits a run keeps
    last = None  # the greedy ids of the row the run kept last: what the next window starts with
    parts = list(ran_prompt.parts) if routed else []  # of a prompt fed in prompt passes: the parts the run fed it in
    as_fed = True  # ... and whether this replay fed those parts
    if routed:  # one row per part: the ids of its last token, the logits and the ids behind it
        recorded = min(len(parts), ran_prompt.count, ran_prompt.inputs.shape[0])
    if routed and fed:
        handed = []  # of the pass that ran last: the final-norm rows it handed to the drafter's call behind it
        session.rows_tap = (lambda position, tokens, rows: handed.append(rows.clone())) if shadow is not None else None
        try:
            for position, tokens in parts:  # both sides by the route, part by part as the run fed them, launched from Python
                chunk = prompt[:, position : position + tokens]
                last = session._feed_parts(chunk, [(position, tokens)], python=True)  # with a drafter: its passes as the run made them
                decode._feed_parts(chunk, [(position, tokens)], python=True)
                if shadow is not None:  # the books: the token and the final-norm row of every position of the part
                    shadow.keep(chunk, handed.pop().unflatten(0, (S, tokens)) if tokens > 1 else session.state.hidden[:, None])
        finally:
            session.rows_tap = None
        mine, theirs = session.prompt_record, decode.prompt_record
        as_fed = list(mine.parts) == parts
        for index in range(len(parts)):  # the row of every part on both sides, and against what the run recorded of it
            row = (mine.outputs[index], mine.logits[index]) if index < mine.inputs.shape[0] else None
            other = (theirs.outputs[index], theirs.logits[index]) if index < theirs.inputs.shape[0] else None
            prompt_steps += int(row is not None and other is not None and bytes_equal(row, other))
            if row is not None and index < recorded:
                same_ids = torch.equal(mine.inputs[index], ran_prompt.inputs[index])
                as_ran += int(same_ids and bytes_equal(row, (ran_prompt.outputs[index], ran_prompt.logits[index])))
        if shadow is not None:  # the drafter's passes over the prompt, at the launch shapes of the route, from the shadow's books
            shadow.over_prompt(parts, session._writing)
    for t in range(0 if routed else fed):
        ids = prompt[:, t].contiguous()
        session._fill(ids)  # with a drafter: its pass over the position in front, as ``prefill`` runs it
        mine, theirs = session._run(session.prefill_plan, 1, ids), decode._run(decode.plan, 1, ids)
        if shadow is not None:
            shadow.keep(ids[:, None], session.state.hidden[:, None])
        prompt_steps += int(bytes_equal(mine, theirs))  # the next ids and the logits of the step
        if t < min(recorded, ran_prompt.count):  # the step as the session's own run recorded it: the ids fed, the ids chosen, the logits
            as_ran += int(torch.equal(ids, ran_prompt.inputs[t]) and bytes_equal(mine, (ran_prompt.outputs[t], ran_prompt.logits[t])))
        last = mine[0]
    for mine, theirs in zip(session.state.standing(), decode.state.standing()):
        layers_alike += int(bytes_equal(mine, theirs))
    expected = fed
    positions = [(session.state.position, decode.state.position, expected)]
    standing = _KeptState(session.model.geometry.layer_kinds)
    first, kept_logits, kept_ids, ref_logits, ref_ids, margins = [], [], [], [], [], []
    stands, ordinals = [], []  # per step the token the state stands on with the count the step kept; per kept row (its number behind the prompt, its sequence)
    for j in range(steps):
        a = counts[j]
        if shadow is not None:  # the passes of this step on both sides, then what they left and what the run recorded of them
            session._draft()
            shadow.compare(session, ran.proposals[j], shadow.step(windows[j][:, 0]))
        ids, logits = session._run(session.plan, T, windows[j].reshape(-1))
        session.state.accept(a)
        if shadow is not None:  # the rows this step kept, each with its token; behind them the rows it did not keep, which fill the next first pass
            rows = session.state.hidden.view(S, T, -1)
            shadow.keep(windows[j][:, : a + 1], rows[:, : a + 1], rest=(rows[:, a + 1 :], ids.view(S, T)[:, a + 1 :]))
        as_ran += int(bytes_equal((ids, logits), (ran.outputs[j], ran.logits[j])))
        stands.append((session.state.accepted, a))
        ordinals += [(expected - fed + t + 1, i) for i in range(S) for t in range(a + 1)]
        rows = logits.view(S, T, -1)[:, : a + 1].reshape(S * (a + 1), -1)  # the kept rows, sequence by sequence
        chosen = ids.view(S, T)[:, : a + 1].reshape(-1)
        # the greedy rule: the window starts with the greedy token kept last, and a kept drafted token is the greedy token in front of it
        greedy_kept += int((windows[j][:, 1 : a + 1] == ids.view(S, T)[:, :a]).sum()) + (S if last is None else int((windows[j][:, 0] == last).sum()))
        greedy_all += S * (a + 1)
        last = ids.view(S, T)[:, a].clone()
        decoded = [decode._run(decode.plan, 1, windows[j][:, t].contiguous()) for t in range(a + 1)]
        ref_rows = torch.stack([each[1] for each in decoded], dim=1).reshape(S * (a + 1), -1)
        ref_chosen = torch.stack([each[0] for each in decoded], dim=1).reshape(-1)
        expected += a + 1
        positions.append((session.state.position, decode.state.position, expected))
        own = held(session.state)
        standing.add(own, decode.state.standing(), a)
        first.append((chosen.clone(), rows.clone(), own))
        kept_logits.append(rows)
        kept_ids.append(chosen)
        ref_logits.append(ref_rows)
        ref_ids.append(ref_chosen)
        margins.append(margin(without(ref_rows, session.kept_out)))

    # ---- the second replay: other tokens behind the kept ones
    other = windows.clone()
    for j in range(steps):
        other[j][:, counts[j] + 1 :] = (other[j][:, counts[j] + 1 :] + 1) % vocab
    replaced = sum(S * (T - 1 - count) for count in counts)
    session.reset(fresh=True)
    if routed and fed:  # by the route again, in the run's parts
        session._feed_parts(prompt, parts, python=True)
    for t in range(0 if routed else fed):
        session._run(session.prefill_plan, 1, prompt[:, t].contiguous())
    untouched = 0  # the steps whose kept rows and standing state did not move with the tokens behind them
    for j in range(steps):
        a = counts[j]
        ids, logits = session._run(session.plan, T, other[j].reshape(-1))
        session.state.accept(a)
        again = (ids.view(S, T)[:, : a + 1].reshape(-1), logits.view(S, T, -1)[:, : a + 1].reshape(S * (a + 1), -1), held(session.state))
        untouched += int(bytes_equal(again, first[j]))

    # ---- the lines
    band_units, reported = logits_band(session.model)
    plural = "s" if S > 1 else ""
    as_parts = f" fed as {parts_text(parts)}" if routed and fed else ""
    lines = [
        f"speculative against decode ({S} sequence{plural} x {T} tokens per sequence, {steps} speculative steps behind a prompt of {fed} tokens{as_parts}; "
        f"tokens kept behind the first: {', '.join(str(count) for count in counts)}; {layers} layers)"
    ]
    near = [False] * steps
    a, r, ids_a, ids_r = torch.cat(kept_logits), torch.cat(ref_logits), torch.cat(kept_ids), torch.cat(ref_ids)
    tokens_ok, tokens_text = token_check(a, r, ids_a, ids_r, band_units, reported, session.kept_out)
    tokens_text = tokens_text.replace("equal to the reference;", "equal;")  # of this comparison: the decode steps, named in front
    # the kept rows of a step stand sequence by sequence: the first that differs is the one with the smallest number behind the prompt
    differs = [ordinals[index] for index in (ids_a != ids_r).nonzero().flatten().tolist()]
    token, sequence = min(differs, default=(0, 0))
    where = f"the first that differs is kept token {token}" + (f" of sequence {sequence}" if S > 1 else "") if differs else "none differs"
    tokens_text = (
        f"{int((ids_a == ids_r).sum())} of {ids_a.numel()} kept tokens equal to those of the decode steps of the same tokens ({where}); "
        f"{greedy_kept} of {greedy_all} are the greedy token of the session's own step in front of them; " + tokens_text
    )
    if band_units is not None:  # a loop that kept a token its steps did not choose is no rounding
        tokens_ok = tokens_ok and greedy_kept == greedy_all
        # ... and the steps with a near-tie among their compared rows: what the acceptance line stops at
        unit = 2.0 ** (math.frexp(float(r.float().abs().amax()))[1] - 8)
        near = [bool((each <= LOGITS_FACTOR * band_units * unit).any()) for each in margins]
    lines.append(f"  tokens            {tokens_text}    {_token_verdict(tokens_ok, band_units, reported)}")
    _, text, gated, state_verdict = standing.line(_first_layer_fed_alike(session, decode))
    lines.append(f"  kept state        {text}    {state_verdict}")
    astray = next((index for index, (mine, theirs, own) in enumerate(positions) if not mine == theirs == own), None)
    off = next((index for index, (stood, kept) in enumerate(stands) if stood != kept), None)  # the state not on the token the step kept
    whole = ran.count == steps  # every verify step the session ran is in its record: where its own run ended is then known
    own_ok = not whole or (own_position, own_kept) == (expected, counts[-1])
    position_ok = astray is None and off is None and own_ok
    if astray is not None:
        mine, theirs, own = positions[astray]
        at = "after the prompt" if astray == 0 else f"after step {astray}"
        position_text = f"{at} the session stands at position {mine}, the decode steps at {theirs}; the prompt's tokens and the kept ones are {own}"
    elif off is not None:
        position_text = f"after step {off + 1} the state stands on token {stands[off][0]} of the step; the step kept {stands[off][1]} tokens behind the first"
    elif not own_ok:
        position_text = (
            f"the session's own run ended at position {own_position} on token {own_kept} of its last step; the prompt's tokens and the kept ones "
            f"are {expected}, and its last step kept {counts[-1]} tokens behind the first"
        )
    else:
        ended = (
            "the session's own run ended there"
            if whole
            else f"where the session's own run ended is not held (it ran {ran.count} verify steps and recorded {steps})"
        )
        position_text = (
            f"after the prompt and after each of the {steps} steps the session stands at the decode steps' position, on the token the step kept: "
            f"{fed} prompt tokens + the kept ones = {expected}; {ended}"
        )
    lines.append(f"  position          {position_text}    {_verdict(position_ok)}")
    prompt_ok = prompt_steps == (len(parts) if routed else fed) and layers_alike == layers
    if fed:
        rows_of = f"the rows of {prompt_steps} of {len(parts)} parts of the prompt" if routed else f"{prompt_steps} of {fed} prompt steps"
        lines.append(
            f"  prompt            after the prompt, what the session stands on is the decode session's bytes in {layers_alike} of {layers} layers "
            f"(states and caches); ids and logits of {rows_of} byte-equal    {_verdict(prompt_ok)}"
        )
    else:  # a line that compares nothing is not printed as a pass
        lines.append("  prompt            no prompt was fed: the verify steps of this run began on a zero state    REPORTED")
    if routed:  # the rows of the prompt are those of its parts, and the replay fed the parts the run recorded
        fed_as = "this replay fed the parts the run recorded" if as_fed else "THIS REPLAY DID NOT FEED THE PARTS THE RUN RECORDED"
        lines.append(
            f"  recorded          ids and logits of {as_ran} of {recorded + steps} rows the session recorded of its own run ({recorded} of the parts "
            f"of its prompt, {steps} verify steps) are this replay's bytes; {fed_as} ({parts_text(parts) if parts else 'no part'})    "
            f"{_verdict(as_ran == recorded + steps and as_fed and recorded == len(parts))}"
        )
    else:
        lines.append(
            f"  recorded          ids and logits of {as_ran} of {recorded + steps} steps the session recorded of its own run ({recorded} of its prompt, "
            f"{steps} verify steps) are this replay's bytes    {_verdict(as_ran == recorded + steps)}"
        )
    rows_equal = sum(int(bytes_equal(mine[n], theirs[n])) for mine, theirs in zip(kept_logits, ref_logits) for n in range(mine.shape[0]))
    rows_all = sum(int(mine.shape[0]) for mine in kept_logits)
    layers_equal = sum(standing.equal.values())
    bytes_ok = rows_equal == rows_all and layers_equal == layers
    gate_bytes = session.stack == "reference"
    bytes_text = (
        f"the logits of {rows_equal} of {rows_all} kept rows are the decode steps' bytes; after every step {layers_equal} of {layers} layers "
        "stand on the decode steps' bytes"
    )
    if not gate_bytes:
        bytes_text += f" (reported: on stack {session.stack} the two kinds of step may launch other kernels for a block)"
    lines.append(f"  bytes             {bytes_text}    {_verdict(bytes_ok) if gate_bytes else 'REPORTED'}")
    rejected_ok = untouched == steps
    rejected_text = (
        f"a second replay with other tokens in the {replaced} rows behind the kept ones: ids and logits of the kept rows and the standing "
        f"state byte-identical to the first replay after {untouched} of {steps} steps"
    )
    lines.append(f"  rejected rows     {rejected_text}    {_verdict(rejected_ok) if replaced else 'REPORTED'}")
    if shadow is not None:
        lines.append(
            f"  drafter cache     after the passes of {shadow.cache_steps} of {steps} steps the drafter's cache up to the last kept position is the "
            f"bytes of the passes written out a second time at the session's row counts    {_verdict(shadow.cache_steps == steps)}"
        )
        lines.append(
            f"  draft proposals   the {session.draft_tokens} proposals the run recorded are those of the passes written out a second time, "
            f"in {shadow.proposal_steps} of {steps} steps    {_verdict(shadow.proposal_steps == steps)}"
        )
    if scheduled is not None:
        stop = next((index for index, tie in enumerate(near) if tie), steps)  # a near-tie ends what a schedule can say
        as_scheduled = sum(int(counts[j] == scheduled[j]) for j in range(stop))
        never = [str(count) for count in range(T) if count not in counts]
        acceptance_ok = as_scheduled == stop and not never
        text = f"{as_scheduled} of {stop} steps kept the count they were scheduled to keep"
        if stop < steps:
            text += f" (the comparison ends at step {stop + 1}: a near-tie among its compared rows)"
        text += f"; every count from 0 to {T - 1} was kept at least once" if not never else f"; never kept: {', '.join(never)}"
        # a near-tie in the first step: no step was held to its schedule, so the half that was checked is no pass of the line
        lines.append(f"  acceptance        {text}    {'REPORTED' if acceptance_ok and stop == 0 else _verdict(acceptance_ok)}")
    for name, block in session.plan.items():
        if getattr(block, "batch_note", ""):
            lines.append(f"    {name}: {block.batch_note}")
    session.reset(fresh=True)
    session.record, session.prompt_record = ran, ran_prompt
    decode.reset(fresh=True)
    # a line that fails fails the comparison: the verdict each line prints is the one that counts, a REPORTED line gates nothing
    return Checks(lines, not any(line.endswith(f"    {_verdict(False)}") for line in lines), gated)


# ---------------------------------------------------------------------- a pass of one size against smaller passes
def pass_size_checks(session: Session, smaller: Session, prompts: Sequence[torch.Tensor]) -> Checks:
    """A prompt fed in prompt passes of one size against the same prompt fed in smaller passes: ``session`` and ``smaller``
    both on route ``prompt-pass``, for the same sequences on one load (``share=``), both loaded, ``smaller`` built for
    fewer rows a pass (``Session(pass_rows=)``).  It is the form in which a pass is held where the decode steps of its
    tokens cost too much -- the largest pass of the published layers: ``prompt_checks`` holds a pass of a size whose
    decode steps are affordable to the bytes of those steps, and this comparison holds a larger pass to passes of
    that size.  What it sees is everything that depends on the SIZE of a pass: a row-wise chain whose rows depend on
    the row count, a buffer or an index that ends below the pass, the hand-over between two passes, the row of a
    part, the head on the last row.  What it cannot see is an error both sizes share; ``prompt_checks`` at the
    smaller size is what holds that.

    Both are fed ``prompts`` from a fresh state, as ``prompt_checks`` feeds them -- one list of one prompt per
    sequence, or several such lists -- and what the larger passes leave is held to what the smaller ones leave, on
    the lines of ``prompt_checks``: **parts** (each side's are those of the route's rule for its own chunk, written
    out a second time), **position**, **recurrent state**, **history**, **attention cache**, **last rows** and
    **first new token** -- the ids ``prefill`` returned, the ids the state keeps, and the row of every part of
    ``session`` whose last position is the last position of a part of ``smaller`` too: the ids of its last token, the
    ids behind it and their logits.  The last part of either side ends with the prompt; where the two records do
    not say so, the row behind the prompt is not among the rows compared and the line fails by that name.

    A prompt the rule cuts into the same parts for both sessions -- one no longer than a pass of ``smaller`` -- would
    hold a pass to itself: it is refused by name, in front of the first call.

    The integer lines (parts, position) are gated on every stack.  The others are byte for byte, and gated, where
    both sides ran reference chains alone: every block of every pass plan of both sessions is a reference chain or
    plain PyTorch -- read from the rows of the plans -- and no part of one token ran as a decode step on kernels, which
    is read from the plan of that step and not from the name of a stack (``Session.step_kernels``).
    Where a block of a pass runs on a kernel whose row claims the chain's bytes, or such a decode step does, no band is
    declared here for the distance between two pass sizes: a byte line is then REPORTED with its largest distance
    and the reason, gated on finite values and on shapes alone, and never prints PASS.  ``Checks.judged`` is the
    number of lines that were gated.  Both sessions are left reset.

    **Where a kernel row with a band of its own serves a block of a pass** (the recurrence of a linear-attention layer on
    cuDNN Frontend's operation, an attention layer on the gated attention block) the bar of that block is on the
    block's own line, as in ``prompt_checks``: both
    sides are fed under :class:`PassTap` with the reference's results going on, so the row is called, and judged in
    its band, at every layer of every pass of both sizes -- from the chain's own state -- and the passes the seven
    lines compare are passes of reference chains: the byte lines keep their gate.  Behind them:

    * **blocks of a pass** -- one line per side that called a kernel row, with the line of every block, and the band's
      text once; and a line that fails per side whose plans have a kernel row of which no call was judged.  That line
      starts with the size of the side's passes (``the passes of up to N tokens per sequence:``), and its count is
      the side's own: by block name over all the passes of that side, whatever their sizes (``_unjudged`` states
      the reach).
    * **gate values** -- one line per side whose row makes the gate values of a layer in one call: against the
      chain's token by token, byte for byte or in the band of the kernel that made them, as in ``prompt_checks``.
    * **hand-over** -- the same prompt once more in the larger passes as the run feeds it (the kernel rows' own results
      go on), against the smaller passes as they are held above: the row of every part end both sides share by the
      rule of a run's token line (``token_check``; the row behind the prompt is one of them), finite recurrent
      states, and the rows behind the prompt of every attention cache byte for byte; the distance of the recurrent
      states is printed and never gated.  The smaller passes as a run feeds them are held by ``prompt_checks`` at
      their size.
    * **next token** -- where a row of ``EXACT_IDS_BANDS`` served a block of either side (an attention layer on the
      gated attention block): of the same feed as **hand-over**, the ids ``prefill`` returned, the ids the state keeps
      and the ids at every part end both sides share are those of the smaller passes as they are held above, byte
      for byte.  It counts in ``Checks.judged``.

    The line **attention cache** also gates, on every stack, the two kinds of byte of the larger held passes' own cache
    that ``prompt_checks`` names: a row behind the prompt, a row of a judged call's positions (``PassTap.wrote``)."""
    if session.prefill_route != PROMPT_PASS or smaller.prefill_route != PROMPT_PASS:
        raise ValueError(f"pass_size_checks compares two sessions on route {PROMPT_PASS}")
    if smaller.sequences != session.sequences or smaller.weights is not session.weights or smaller.weights is None:
        raise ValueError("pass_size_checks compares two sessions of the same sequences on one load (share=), both loaded")
    if not smaller.pass_chunk < session.pass_chunk:
        raise ValueError(
            f"pass_size_checks holds the passes of a session to SMALLER passes: the first feeds up to {session.pass_chunk:,} tokens per sequence a "
            f"pass and the second up to {smaller.pass_chunk:,} (build the second with a smaller pass_rows=)"
        )
    calls = [list(prompts)] if isinstance(prompts[0], torch.Tensor) else [list(call) for call in prompts]
    asked = [int(call[0].numel()) for call in calls]
    # the parts of either side by the route's rule, written out a second time: what each must feed, and what the two must not share
    wanted, other_wanted = (_parts_of(asked, side.pass_chunk, side.pass_model.page) for side in (session, smaller))
    if wanted == other_wanted:
        raise ValueError(
            f"pass_size_checks holds the passes of a session to SMALLER passes: a prompt of {sum(asked)} tokens per sequence is fed as "
            f"{parts_text(wanted)} by both sessions, so a pass would be held to itself (feed a longer prompt, or build the second with a smaller pass_rows=)"
        )
    session.reset(fresh=True)
    smaller.reset(fresh=True)
    # both sides are fed under the hook with the reference's results going on, whatever their stacks are called: a kernel row of a pass is
    # called and judged at every call, and the passes that are compared are passes of chains (the hook reads the plan of each pass)
    held, other_held = (PassTap(side, side.reference_pass_plan, "reference", OnDemand()) for side in (session, smaller))
    session.pass_tap, smaller.pass_tap = held, other_held
    try:
        for call in calls:
            mine = session.prefill(call)
            theirs = smaller.prefill(call)
    finally:
        session.pass_tap = smaller.pass_tap = None
    record, state, parts = session.prompt_record, session.state, list(session.prompt_record.parts)
    other_record, other, other_parts = smaller.prompt_record, smaller.state, list(smaller.prompt_record.parts)
    tokens = int(record.prompt.shape[1])

    def on_kernels_of(side: Session, fed) -> str:
        """What of a side's feed ran on kernels and went on with their results, by the plans it resolved; nothing where the feed went on with
        reference chains and plain PyTorch alone.  A kernel row with a band of its own is no such thing here: the hook judges it and the
        chain's result goes on."""
        if any(size == 1 for _, size in fed) and side.step_kernels():
            return "a part of one token is a decode step on kernels"
        for plan in side.pass_plans.values():
            for label, _, _, row, _ in plan.parts():
                if row.band == "same" and not row.key.startswith(("torch_ref.", "torch.")):
                    return f"{label} of a pass runs on {row.key}"
        return ""

    on_kernels = on_kernels_of(session, parts) or on_kernels_of(smaller, other_parts)  # the byte lines are then reported, not gated
    lines = [
        f"prompt passes against smaller prompt passes ({session.sequences} sequence{'s' if session.sequences > 1 else ''}, a prompt of {tokens} tokens "
        f"fed as {parts_text(parts)} against {parts_text(other_parts)}; {len(session.model.geometry.layer_kinds)} layers)"
    ]
    parts_ok = all(fed == rule and list(kept.calls) == asked for fed, rule, kept in ((parts, wanted, record), (other_parts, other_wanted, other_record)))
    lines.append(
        f"  parts             the parts of both sides are those of the route's rule for {len(calls)} call{'s' if len(calls) > 1 else ''}, at up to "
        f"{session.pass_chunk:,} and up to {smaller.pass_chunk:,} tokens per sequence a pass, from host integers    {_verdict(parts_ok)}"
    )
    position_ok = state.position == other.position == tokens
    lines.append(
        f"  position          the larger passes' state stands at {state.position}, the smaller passes' at {other.position}, behind {tokens} tokens    "
        f"{_verdict(position_ok)}"
    )
    left_ok, left = _left_lines(session, state, other, on_kernels, held)
    lines += left
    # the row of every part of the larger passes that ends where a part of the smaller ones ends: the last part's does, behind the prompt
    pairs = [(mine, theirs, "the ids prefill returned"), (state.greedy, other.greedy, "the ids the state keeps")]
    ends = {position + size: index for index, (position, size) in enumerate(other_parts)}
    shared = [(index, ends[position + size], position + size) for index, (position, size) in enumerate(parts) if position + size in ends]
    for index, other_index, end in shared:
        where = f"the part that ends at position {end - 1}"
        pairs.append((record.inputs[index], other_record.inputs[other_index], f"the ids of the last token of {where}"))
        pairs.append((record.outputs[index], other_record.outputs[other_index], f"the ids behind {where}"))
        pairs.append((record.logits[index], other_record.logits[other_index], f"the logits behind {where}"))
    token_ok, text = _held(
        pairs,
        f"the ids behind the prompt and the row of every part end both sides share, {len(shared)} of {len(parts)} (the ids of its last token, the ids "
        "behind it, their logits)",
        on_kernels,
    )
    if not shared or shared[-1][2] != tokens:  # the two records do not both end with the prompt: its row is not among the rows compared
        fed_to = [fed[-1][0] + fed[-1][1] if fed else 0 for fed in (parts, other_parts)]
        token_ok, text = False, (
            f"the row behind the prompt is not a row of both sides: the parts of the larger passes end behind {fed_to[0]} tokens, those of the smaller "
            f"ones behind {fed_to[1]}, the prompt has {tokens}    FAIL"
        )
    lines.append(f"  first new token   {text}")
    gated = 2 + (0 if on_kernels else 5)  # the integer lines, and where both sides ran reference chains alone the byte lines
    ok = parts_ok and position_ok and left_ok and token_ok
    for side, tap, fed, size in ((session, held, parts, session.pass_chunk), (smaller, other_held, other_parts, smaller.pass_chunk)):
        unheld = _unjudged(side, fed, tap)  # a kernel row of the plans of that side's passes without a judged call
        if unheld:
            lines.append(f"  blocks of a pass  the passes of up to {size:,} tokens per sequence: {unheld}    {_verdict(False)}")
            ok = False
    # a kernel row served a block of the passes of either side: its band at both sizes, the larger passes as the run makes them
    if held.stats or other_held.stats:
        above = "the lines above are of those held passes"
        for side, tap, size in ((session, held, session.pass_chunk), (smaller, other_held, smaller.pass_chunk)):
            if tap.stats:
                blocks_ok, block_lines = _pass_block_lines(side, tap, f" of up to {size:,} tokens per sequence", above)
                lines += block_lines
                ok = ok and blocks_ok
        for band in dict.fromkeys(stats.band for tap in (held, other_held) for stats in tap.stats.values()):
            lines.append(f"    band {band}: {BANDS[band]}")
        for side, tap, size in ((session, held, session.pass_chunk), (smaller, other_held, smaller.pass_chunk)):
            gates_ok, gate_lines = _gate_value_lines(tap.stats, side.reference_precision, f"the passes of up to {size:,} tokens per sequence: ")
            lines += gate_lines
            ok = ok and gates_ok
        # the same prompt as the run feeds it in the larger passes: the kernel rows' own results go on.  The smaller passes' state and record still stand
        rows, other_rows = [index for index, _, _ in shared], [other_index for _, other_index, _ in shared]
        returned: list = []  # what the last ``prefill`` of that feed returned: the line of the ids reads it
        if shared and token_ok:
            handed_ok, handed = _handed_line(
                session,
                calls,
                parts,
                rows,
                other_record.logits[other_rows],
                other_record.outputs[other_rows],
                other,
                "the smaller passes as they are held above",
                "part ends both sides share",
                "the smaller passes'",
                returned,
            )
        else:  # the rows of the two records are not the prompt's (the line above says so, or failed): nothing to hand over against
            handed_ok, handed = (
                False,
                "  hand-over         not fed: the line `first new token` above failed, so the smaller passes are no reference for it    FAIL",
            )
        lines.append(handed)
        ok = ok and handed_ok
        if shared and token_ok and any(stats.band in EXACT_IDS_BANDS for tap in (held, other_held) for stats in tap.stats.values()):
            # an attention layer of the passes is on the block: the ids of the larger passes as the run feeds them are a gate of their own
            ids_ok, text = _handed_ids_line(
                session,
                returned,
                parts,
                [(index, other_record.inputs[other_index], other_record.outputs[other_index]) for index, other_index, _ in shared],
                theirs,
                other,
                f"the ids behind the prompt and behind every part end both sides share, {len(shared)} of {len(parts)},",
                "the smaller passes",
            )
            lines.append(text)
            ok, gated = ok and ids_ok, gated + 1
    session.reset(fresh=True)
    smaller.reset(fresh=True)
    return Checks(lines, ok, gated)


# ---------------------------------------------------------------------- draft tokens behind a prompt fed in passes
@dataclass
class _DraftedRun:
    """One side of ``drafted_prompt_checks``: what its prompt left, as copies, and the steps it ran behind it."""

    parts: list  # the parts the prompt was fed in, and the tokens of the calls it came in (route prompt-pass; else empty)
    calls: list
    position: int  # behind the prompt
    kept: int
    standing: list  # per layer what the next step starts from (``DecodeState.standing``)
    hidden: Optional[torch.Tensor]  # the final-norm row of the last prompt token of every sequence
    greedy: torch.Tensor  # the ids behind the prompt as the state keeps them, and as ``prefill`` returned them
    first: torch.Tensor
    logits: Optional[torch.Tensor]  # ... and their logits, where the prompt's record holds its last row
    cache: tuple  # the keys and the values of every position of the drafter's cache, behind the prompt
    block_calls: int  # the block calls of the prompt
    steps: list = field(default_factory=list)  # per step: (window, greedy ids, kept count, the drafter's proposals)
    scheduled: list = field(default_factory=list)  # per step the count it was scheduled to keep
    end: tuple = ()  # the drafter's cache behind the last step


def _whole_cache(cache) -> tuple:
    """Copies of the keys and the values of every position of a drafter's cache, through its accessors: either layout."""
    return (cache.keys(cache.capacity, torch.bfloat16).clone(), cache.values(cache.capacity, torch.bfloat16).clone())


def _drafted_run(session: Session, calls: Sequence[Sequence[torch.Tensor]], new: int, stream: Optional[Sequence[int]]) -> _DraftedRun:
    """One side of ``drafted_prompt_checks``, by the session's own methods: ``calls`` fed from a fresh state (``prefill``),
    what the prompt left, and steps of speculative decoding (``speculate``, the host read, ``sampling.accepted``,
    ``accept``) until the run has ``new`` new tokens, the prompt's first among them.  ``stream``: the drafted tokens
    of every step are scheduled from it (``forced_drafts``), the lengths 0, 1, .., ``draft_tokens`` in turn."""
    session.reset(fresh=True)
    for call in calls:
        first = session.prefill(call)
    state, record = session.state, session.prompt_record
    last = record.count - 1
    run = _DraftedRun(
        list(record.parts),
        list(record.calls),
        state.position,
        state.accepted,
        [tuple(t.clone() for t in layer) for layer in state.standing()],
        None if state.hidden is None else state.hidden.clone(),
        state.greedy.clone(),
        first.clone(),
        record.logits[last].clone() if 0 <= last < record.logits.shape[0] else None,
        _whole_cache(state.draft),
        session._calls,
    )
    drafted, vocab, done = session.draft_tokens, session.model.geometry.vocab, 1
    while done < new:
        force = None
        if stream is not None:
            run.scheduled.append(len(run.scheduled) % (drafted + 1))
            force = torch.tensor([forced_drafts(stream[done:], run.scheduled[-1], drafted, vocab)], dtype=torch.int32, device=session.device)
        ((window, greedy),) = session.read(session.speculate(force))
        kept = accepted(window, greedy)
        session.accept(kept)
        run.steps.append((window, greedy, kept, session.record.proposals[session.record.count - 1].flatten().tolist()))
        done += kept + 1
    run.end = _whole_cache(session.state.draft)
    return run


def _off_chains(session: Session, route: str) -> str:
    """What of a session with a drafter ran off the reference chains, by the plans it resolved: ``""`` where every block of
    its verify step, of its prompt's decode step, of its drafter's passes, of the passes it fed and of the drafter's
    calls behind them is the chain itself, else the first block that is not, with its plan."""
    plans = [("the verify step", session.plan), ("the prompt's decode step", session.prefill_plan), ("the drafter's passes", session.draft_plan)]
    plans += [("the drafter's first pass behind a verify step", session.draft_first_plan)] if session.draft_first_plan is not None else []
    plans += [(f"a prompt pass of {tokens:,} tokens", plan) for tokens, plan in session.pass_plans.items()]
    plans += [(f"the drafter's call behind a prompt pass of {rows + 1:,} tokens", plan) for rows, plan in session.write_plans.items()]
    for whose, plan in plans:
        off = off_reference(plan)
        if off:
            return f"{off[0]} of {whose} of the session on {route} is not a reference chain"
    return ""


def _alike(pairs, what: str, on_kernels: str) -> Tuple[bool, str]:
    """One byte line of ``drafted_prompt_checks`` over ``pairs`` of (the routed side's tensor, the other side's, where):
    ``(ok, the text with its verdict)``.  Where ``on_kernels`` names nothing both runs were reference chains alone and
    the line is gated byte for byte; where it names a block the line is REPORTED with that reason and never prints
    PASS.  On every stack a tensor that is not there on one side, is of another shape or dtype, or holds a value that
    is not finite fails the line by name."""

    def at(named) -> str:
        return f" at {named[0]}" if named[0] else ""

    misshapen = [where for a, b, where in pairs if a is None or b is None or a.shape != b.shape or a.dtype != b.dtype]
    if misshapen:
        return False, f"{what} are not of one shape{at(misshapen)}    FAIL"
    astray = [where for a, b, where in pairs if any(t.is_floating_point() and not bool(torch.isfinite(t).all()) for t in (a, b))]
    if astray:
        return False, f"{what} hold a value that is not finite{at(astray)}    FAIL"
    wrong = [where for a, b, where in pairs if not bytes_equal(a, b)]
    if on_kernels:
        return True, f"{what} {f'differ{at(wrong)}' if wrong else 'byte-identical'} (not gated: {on_kernels})    REPORTED"
    if wrong:
        return False, f"{what} differ{at(wrong)}    FAIL"
    return True, f"{what} byte-identical    PASS"


def _written_behind(cache: tuple, position: int) -> Optional[int]:
    """The first position from ``position`` on at which a drafter's cache (its keys and its values, ``_whole_cache``) holds
    a byte that is not zero; ``None`` where it holds the zeros of a reset cache there."""
    found = [int(index) for half in cache for index in (half[:, :, position:].contiguous().view(torch.int16) != 0).any(-1).any(1).any(0).nonzero()[:1]]
    return position + min(found) if found else None


def drafted_prompt_checks(session: Session, decode: Session, prompts: Sequence[torch.Tensor], new: int, stream: Optional[Sequence[int]] = None) -> Checks:
    """Draft tokens behind a prompt fed in prompt passes against draft tokens behind the same prompt fed through decode
    steps: ``session`` on route ``prompt-pass``, ``decode`` on route ``decode-step``, both built with the same
    ``draft_tokens=`` and with a drafter, for the same one sequence on one load (``share=``), both loaded.  Each is
    fed ``prompts`` from a fresh state by its own ``prefill`` -- as ``prompt_checks`` takes them: one list of one
    prompt per sequence, or several such lists, a prompt in several calls -- and then runs steps of speculative
    decoding by its own methods (``speculate``, the one host read, ``sampling.accepted``, ``accept``) until it has
    ``new`` new tokens, the first of them the prompt's.  What the session on the route leaves and does is held to
    the other's, each item on a line of its own:

    * **parts** -- the parts the prompt was fed in are those of the route's rule for its calls, written out a second
      time from host integers (as in ``prompt_checks``).
    * **position** -- behind the prompt both states stand at the prompt's length, on token 0 of their state.
    * **model state** -- behind the prompt, what every layer stands on (``DecodeState.standing``): the recurrent state
      and the history taps of a linear-attention layer, the keys and the values of an attention layer up to the
      position, read position by position -- a paged cache is held to a plain one.
    * **last rows** -- the final-norm row of the last prompt token of every sequence, which the first pass of the first
      step reads: a pass's own where the last part is a pass.
    * **first new token** -- the ids behind the prompt, as ``prefill`` returned them and as the state keeps them, and
      their logits where both prompt records hold their last row.
    * **drafter cache, prompt** -- behind the prompt and in front of the first step: the keys and the values of the
      positions in front of the last prompt position, through the accessors of the cache; and every position from
      the last prompt position on against the zeros of a reset cache, on both sides -- the pass over the last prompt
      position is the first pass of the first step, so a write behind the prompt fails the line wherever it lands,
      on every stack.  The line sees what the drafter's call behind a pass and its pass in front of a part were
      handed: which rows, which tokens, which positions, and which calls were made on them.
    * **windows**, **greedy ids**, **kept counts**, **draft proposals** -- of every step behind the prompt, by the host
      reads of the two runs and by their records: the window that was verified, the greedy id behind each of its
      tokens, the count the greedy rule kept, the drafter's own proposals.  A proposal reads the drafter's whole
      cache of its sequence.  On seeded weights the tokens and the kept counts do not move with a wrong cache -- a
      seeded drafter's tokens are rarely kept -- and the proposals do: that line and the two of the cache are the
      ones that hold the drafter's side of a prompt.
    * **drafter cache, end** -- behind the last step, the keys and the values of every position.
    * **acceptance** -- with ``stream``: every step of both runs kept the count it was scheduled to keep, and every
      count from 0 to ``draft_tokens`` was kept at least once.
    * **block calls** -- REPORTED: the block calls each run made for the prompt.

    ``stream``: the new tokens a plain run of the same prompt produced, the first new token first, ``new + draft_tokens
    - 1`` of them or more.  With it the drafted tokens of every step are scheduled as the seeded run of the sample
    schedules them (:func:`forced_drafts` on the tokens behind those the run has; the lengths 0, 1, ..,
    ``draft_tokens`` in turn), so the steps keep every count; the drafter proposes all the same, and its proposals
    are what the line holds.  Without it the drafted tokens are the drafter's own.

    The integer lines (parts, position) are gated on every stack.  The others are gated -- byte for byte, id for id --
    where both sessions ran reference chains alone, which is read from the plans they resolved (the verify step's,
    the prompt's decode step's, the drafter's, the passes') and not from the name of a stack; elsewhere they are
    REPORTED with what is equal and the reason, and never print PASS: no band is declared for a drafter's cache or
    for a draft across the two routes, and none is taken from a run.  On every stack a line fails by its own name
    where a tensor it compares is of another shape on the two sides or holds a value that is not finite.
    ``Checks.judged`` is the number of gated lines.  Both sessions are left reset.

    **Against smaller passes.**  ``decode`` may be on route ``prompt-pass`` too, built for fewer rows a pass
    (``Session(pass_rows=)``): the same lines then hold the passes of ``session``, each with its one call of the
    drafter, to the smaller passes of ``decode`` with theirs -- the form in which the largest pass is held where the
    decode steps of its tokens cost too much (``pass_size_checks`` is that form for a session without a drafter).
    The line ``parts`` holds the parts of both sides to the route's rule for their own chunk, and the lines name the
    larger and the smaller passes.  What this form sees is what depends on the SIZE of a pass and of the drafter's
    call behind it -- a buffer or an index that ends below the rows of the call -- and what the call does otherwise
    than the drafter's pass in front of a part, which writes the last position of every smaller pass.  What it
    cannot see is an error both sizes share, as rows a pass hands on wrong alike at every size; the comparison
    against decode steps at the smaller size holds that.

    Refused, each a ``ValueError`` in front of the first reset: sessions on other routes than the two, or a second
    session on route ``prompt-pass`` whose passes are not smaller, or a prompt the rule cuts into the same parts for
    both (a pass would be held to itself); sessions without a drafter or of two draft-token counts, of other
    sequences or on two loads; fewer than two new tokens (no step would run); a run that would verify past the
    capacity of either session; a record of either that keeps fewer steps than the run takes at most (the proposals
    are read from it); a ``stream`` too short for the schedule."""
    smaller = decode.prefill_route == PROMPT_PASS  # the other side on the route too: the same prompt in smaller passes
    if session.prefill_route != PROMPT_PASS or (smaller and not decode.pass_chunk < session.pass_chunk):
        raise ValueError(
            f"drafted_prompt_checks compares a session on route {PROMPT_PASS} with a session on route decode-step, or with one on route {PROMPT_PASS} "
            "that feeds SMALLER passes (build that one with a smaller pass_rows=)"
        )
    # how the lines name the two sides, their routes and what fed their prompts
    their_route = f"route {PROMPT_PASS} in smaller passes" if smaller else "route decode-step"
    mine_fed, theirs_fed = ("the larger passes", "the smaller passes") if smaller else ("the passes", "the decode steps")
    if session.drafter is None or decode.drafter is None or session.draft_tokens != decode.draft_tokens:
        raise ValueError(
            "drafted_prompt_checks compares two sessions with a drafter (drafter=) built with the same draft_tokens=; got "
            f"draft_tokens={session.draft_tokens!r}{'' if session.drafter is not None else ' without a drafter'} on route {PROMPT_PASS} and "
            f"draft_tokens={decode.draft_tokens!r}{'' if decode.drafter is not None else ' without a drafter'} on {their_route}"
        )
    if decode.sequences != session.sequences or decode.weights is not session.weights or decode.weights is None:
        raise ValueError("drafted_prompt_checks compares two sessions of the same sequences on one load (share=), both loaded")
    if isinstance(new, bool) or not isinstance(new, int) or new < 2:
        raise ValueError(
            f"drafted_prompt_checks holds the steps behind the prompt: new is the new tokens of each run, the prompt's first among them, from 2; got {new!r}"
        )
    calls = [list(prompts)] if isinstance(prompts[0], torch.Tensor) else [list(call) for call in prompts]
    asked, drafted = sum(int(call[0].numel()) for call in calls), session.draft_tokens
    # the parts of either side on the route by its rule, written out a second time: what each must feed, and what the two must not share
    tokens_of_calls = [int(call[0].numel()) for call in calls]
    wanted = _parts_of(tokens_of_calls, session.pass_chunk, session.pass_model.page)
    other_wanted = _parts_of(tokens_of_calls, decode.pass_chunk, decode.pass_model.page) if smaller else None
    if wanted == other_wanted:
        raise ValueError(
            f"drafted_prompt_checks holds the passes of a session to SMALLER passes: a prompt of {asked} tokens is fed as {parts_text(wanted)} by both "
            "sessions, so a pass would be held to itself (feed a longer prompt, or build the second with a smaller pass_rows=)"
        )
    reach = asked + new + drafted - 1  # the last step starts at position asked + new - 2 at most and feeds draft_tokens + 1 tokens
    for side, route in ((session, f"route {PROMPT_PASS}"), (decode, their_route)):
        if side.capacity < reach:
            raise ValueError(
                f"drafted_prompt_checks runs {new} new tokens behind a prompt of {asked} tokens at {drafted} draft tokens a step, up to position "
                f"{reach - 1}; the session on {route} was built for {side.capacity} positions per sequence"
            )
        if side.record_steps < new - 1:
            raise ValueError(
                f"drafted_prompt_checks reads the drafter's proposals of every step from the record: a run of {new} new tokens takes up to "
                f"{new - 1} steps and the session on {route} keeps {side.record_steps} (record_steps)"
            )
    if stream is not None and len(stream) < new + drafted - 1:
        raise ValueError(
            f"drafted_prompt_checks schedules the drafted tokens of every step from the tokens a plain run produced behind those the run has: "
            f"{new} new tokens at {drafted} draft tokens a step need a stream of {new + drafted - 1} tokens; this one has {len(stream)}"
        )
    mine = _drafted_run(session, calls, new, stream)
    theirs = _drafted_run(decode, calls, new, stream)
    on_kernels = _off_chains(session, f"route {PROMPT_PASS}") or _off_chains(decode, their_route)
    layers, steps = len(session.model.geometry.layer_kinds), len(theirs.steps)
    said = "scheduled to keep 0, 1, .. in turn" if stream is not None else "on the drafter's own proposals"
    lines = [
        f"draft tokens behind prompt passes against draft tokens behind {'smaller prompt passes' if smaller else 'decode steps'} "
        f"({session.sequences} sequence{'s' if session.sequences > 1 else ''}, "
        f"a prompt of {asked:,} tokens fed as {parts_text(mine.parts)}{f' against {parts_text(theirs.parts)}' if smaller else ''}; "
        f"{drafted} draft tokens a step, {new} new tokens in {steps} steps {said}; {layers} layers)"
    ]

    def line(name: str, text: str) -> None:
        lines.append(f"  {name:<24}{text}")

    parts_ok = mine.parts == wanted and mine.calls == tokens_of_calls
    of_rule = f"the parts are those of the route's rule for {len(calls)} call{'s' if len(calls) > 1 else ''}, from host integers"
    if smaller:  # each side's parts are those of the rule for its own chunk
        parts_ok = parts_ok and theirs.parts == other_wanted and theirs.calls == tokens_of_calls
        of_rule = (
            f"the parts of both sides are those of the route's rule for {len(calls)} call{'s' if len(calls) > 1 else ''}, at up to {session.pass_chunk:,} "
            f"and up to {decode.pass_chunk:,} tokens per sequence a pass, from host integers"
        )
    line("parts", f"{of_rule}    {_verdict(parts_ok)}")
    position_ok = mine.position == theirs.position == asked and mine.kept == theirs.kept == 0
    line(
        "position",
        f"behind {asked:,} prompt tokens the state of {mine_fed} stands at {mine.position:,} on token {mine.kept} of its state, {theirs_fed}' at "
        f"{theirs.position:,} on token {theirs.kept}    {_verdict(position_ok)}",
    )
    pairs = []  # every layer of the model and every tensor either side stands on: one that a side does not hand over is ``None`` and fails the line
    for i in range(max(layers, len(mine.standing), len(theirs.standing))):
        own, other = (side.standing[i] if i < len(side.standing) else () for side in (mine, theirs))
        pairs += [(a, b, f"layer {i}") for a, b in itertools.zip_longest(own, other)] or [(None, None, f"layer {i}")]
    state_ok, text = _alike(
        pairs, f"what the {layers} layers stand on behind the prompt (states, history taps, cached keys and values up to the position)", on_kernels
    )
    line("model state", text)
    hidden_ok, text = _alike([(mine.hidden, theirs.hidden, "")], "the final-norm row of the last prompt token of every sequence", on_kernels)
    line("last rows", text)
    pairs = [(mine.first, theirs.first, "the ids prefill returned"), (mine.greedy, theirs.greedy, "the ids the state keeps")]
    if mine.logits is not None and theirs.logits is not None:
        pairs.append((mine.logits, theirs.logits, "the logits of the ids"))
    token_ok, text = _alike(pairs, "the ids behind the prompt, as prefill returned them and as the state keeps them,", on_kernels)
    line("first new token", text)
    # the drafter's cache behind the prompt: the positions in front of the last prompt position, then the zeros behind them
    front = max(asked - 1, 0)
    pairs = [(a[:, :, :front], b[:, :, :front], f"a {half}") for half, a, b in zip(("key", "value"), mine.cache, theirs.cache)]
    cache_ok, text = _alike(pairs, f"the keys and the values of the {front:,} positions in front of the last prompt position", on_kernels)
    written = [
        (route, at)
        for route, at in ((f"route {PROMPT_PASS}", _written_behind(mine.cache, front)), (their_route, _written_behind(theirs.cache, front)))
        if at is not None
    ]
    if cache_ok and written:  # on every stack: the pass over the last prompt position is the first pass of the first step
        cache_ok, text = False, f"the drafter's cache was WRITTEN behind the prompt, at position {written[0][1]:,} on {written[0][0]}    FAIL"
    elif cache_ok:
        verdict = text.rsplit("    ", 1)[1]
        text = f"{text.rsplit('    ', 1)[0]}; every position from {front:,} on holds the zeros of a reset cache    {verdict}"
    line("drafter cache, prompt", text)

    def of_steps(index: int, what: str) -> Tuple[bool, str]:
        """The line of one item of every step: the routed run's against the other's, step by step."""
        equal = sum(int(a[index] == b[index]) for a, b in zip(mine.steps, theirs.steps))
        differs = next((j for j, (a, b) in enumerate(zip(mine.steps, theirs.steps)) if a[index] != b[index]), None)
        ok = len(mine.steps) == steps and equal == steps
        text = f"{what} of {equal} of {steps} steps equal to those behind {theirs_fed}"
        if len(mine.steps) != steps:
            text += f" (the run behind {mine_fed} took {len(mine.steps)} steps)"
        elif differs is not None:
            text += f" (the first that differs is step {differs})"
        if on_kernels:
            return True, f"{text} (not gated: {on_kernels})    REPORTED"
        return ok, f"{text}    {_verdict(ok)}"

    stepped = []
    for name, index, what in (
        ("windows", 0, "the windows"),
        ("greedy ids", 1, "the greedy ids"),
        ("kept counts", 2, "the kept counts"),
        ("draft proposals", 3, f"the {drafted} proposals of the drafter"),
    ):
        ok, text = of_steps(index, what)
        stepped.append(ok)
        line(name, text)
    pairs = [(a, b, f"a {half}") for half, a, b in zip(("key", "value"), mine.end, theirs.end)]
    end_ok, text = _alike(pairs, "behind the last step the keys and the values of every position of the drafter's cache", on_kernels)
    line("drafter cache, end", text)
    ok = parts_ok and position_ok and state_ok and hidden_ok and token_ok and cache_ok and all(stepped) and end_ok
    gated = 2 + (0 if on_kernels else 9)
    if stream is not None:
        counts = [[step[2] for step in run.steps] for run in (mine, theirs)]
        as_scheduled = all(kept == run.scheduled for kept, run in zip(counts, (mine, theirs)))
        never = [str(count) for count in range(drafted + 1) if any(count not in kept for kept in counts)]
        text = f"the steps of both runs kept the counts they were scheduled to keep ({', '.join(str(count) for count in counts[1])})"
        if not as_scheduled:
            text = "a step did not keep the count it was scheduled to keep: " + "; ".join(
                f"{route} kept {', '.join(str(count) for count in kept)}" for route, kept in zip((f"route {PROMPT_PASS}", their_route), counts)
            )
        text += f"; every count from 0 to {drafted} was kept at least once" if not never else f"; never kept: {', '.join(never)}"
        acceptance_ok = as_scheduled and not never
        if on_kernels:
            line("acceptance", f"{text} (not gated: {on_kernels})    REPORTED")
        else:
            line("acceptance", f"{text}    {_verdict(acceptance_ok)}")
            ok, gated = ok and acceptance_ok, gated + 1
    fed_in, fed_through = ("fed in the larger passes", "in the smaller passes") if smaller else ("fed in passes", "through decode steps")
    line("block calls", f"the prompt took {mine.block_calls:,} block calls {fed_in} and {theirs.block_calls:,} {fed_through}    REPORTED")
    session.reset(fresh=True)
    decode.reset(fresh=True)
    return Checks(lines, ok, gated)
