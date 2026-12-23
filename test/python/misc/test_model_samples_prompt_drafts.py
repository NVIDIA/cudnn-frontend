# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-only tests of draft tokens behind a prompt that is fed in prompt passes (``samples/models``): a session with a
drafter on route ``prompt-pass`` (``Session(prefill="prompt-pass", draft_tokens=, drafter=)``).

Such a session feeds its prompt part by part.  In front of every part the drafter runs one pass over the position in
front of it; a part of two tokens or more is ONE prompt pass, which hands over the final-norm rows of all its rows,
and ONE call of the drafter behind it -- the calls of a draft pass up to its cache write -- over the positions of the
part but the last; a part of one token is the decode step of the prompt.  On the reference stack, and on the host,
every block is a reference chain, so the gate of these tests is exact: the session leaves, byte for byte, what a
session leaves that feeds the same prompt through decode steps, each behind one pass of the drafter -- on the model's
side, in the drafter's cache, and in every step of speculative decoding behind the prompt.

* the comparison (``tie_out.drafted_prompt_checks``) over prompts in one pass, in two and three parts, with a part of
  one token at the end, at the start and in the middle, in several ``prefill`` calls, at a drafter call of exactly the
  rows of a verify step, with the steps scheduled to keep every count and on the drafter's own proposals; the same
  with the model's attention cache in pages on the routed side, and with the drafter's own cache a pool of pages
  there -- at calls of the drafter of 1, 2, 63, 64, 65 and 8,191 rows, held to the plain cache of the other side;
* ONE pass of 8,192 rows with ONE call of the drafter of 8,191 rows against 8,192 decode steps and 8,191 passes of the
  drafter at one row, and the same prompt in passes of 1,024 rows;
* the same comparison with a second session on the route on its other side, one that feeds SMALLER passes: the form the
  GPU cell of the largest pass with a drafter runs (``test_model_sample_qwen_dense_prompt_rows.py``), here on the CPU
  -- the call of that cell at the tiny widths, what the form sees (a call of the drafter that ends below its rows, a
  call that is not what the drafter's pass in front of a part is) and what it leaves to the comparison against decode
  steps (rows a pass hands on wrong alike at every size);
* what the session calls for a prompt, in order, and on which plan;
* what a session WITHOUT a drafter runs in front of a pass: nothing -- no tensor is made between the entry of the
  route's loop and the first block call of the pass, where the kernel check of a traced pass would count a launch;
* a wrong loop for each thing the drafter is handed: it fails the line of the drafter's cache, and the model's lines
  stay as they were;
* a layer, or a tensor of a layer, that one side does not hand the comparison: it fails the line of the model's state;
* what the route refuses of a session with draft tokens, by name: no drafter, a block of the drafter's call behind a
  pass that is not a reference chain -- and what it refused before and still does; what it serves on the rows of the
  tables: a kernel row of a pass, provider rows of the decode step of a part of one token and of the drafter's
  passes; a drafter's cache in pages;
* the drafter's call behind a pass on a plan of its own: one per part size, the full chunk's resolved with the session's,
  printed under the drafter's table and first launched with the load; the call served by that plan at the two row
  counts of a pass of the drafter, read from the call log; a plan of the call, and of a pass, kept once the route
  holds -- a part's once it has also made its first use --, so a lookup behind a refusal, or behind the decline of
  a part's first use, raises it again; the plan of a pass of a full chunk built once where a lookup of it comes in
  front of the session's plans, its first use left to the table or the load, where a decline of it is raised;
  the rows a pass hands over to that call in the memory sentence, as arithmetic and against the tensor that is
  handed over;
* what the comparison refuses, and where its lines are reported and not gated.  (The checks of a run on such a
  session: ``test_model_samples_prompt_draft_checks.py``.)

No GPU, no weights on disk, no profiler."""

import contextlib
import re
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("cudnn")

# the helpers of the prompt-pass cells beside this module (the directory of a test module is on ``sys.path`` while it is collected):
# the stand-in that asks for a paged cache, the reader of a comparison's lines, a decode step on provider rows, the stand-in for the
# operation a kernel row of a pass calls -- and ``helper_layer``, the fixture that puts ``samples/models`` on ``sys.path`` for a
# module, here for this one
from test_model_samples_prompt import (  # noqa: E402, F401
    FA,
    LA,
    PAGE,
    ROUTE,
    _a_block_asks_for_a_page,
    _line,
    _on_provider_rows,
    helper_layer,
)
from test_model_samples_prompt_op import BLOCK, KEY, _recurrence, _the_operation_is  # noqa: E402

pytestmark = [pytest.mark.L0, pytest.mark.cpu_only_test]

NEW = 24  # the new tokens of a run behind its prompt, the prompt's first among them
#: the lines of a comparison that hold the model's side of a prompt, and those that hold what the drafter was handed
MODEL_LINES = ["parts", "position", "model state", "last rows", "first new token"]
DRAFTER_LINES = ["drafter cache, prompt", "draft proposals", "drafter cache, end"]
STEP_LINES = ["windows", "greedy ids", "kept counts"]
#: name -> (layer kinds, the tokens of the prompt's calls, draft tokens a step, the rows of a pass at most (None: the family's
#: 8,192), the parts the route's rule feeds the calls in -- written out from host integers)
CASES = {
    "70 tokens in one pass": ((LA, FA, LA), (70,), 3, None, [(0, 70)]),
    "64 + 6": ((LA, FA, LA), (70,), 3, 64, [(0, 64), (64, 6)]),
    "64 + a part of one token": ((LA, FA, LA), (65,), 5, 64, [(0, 64), (64, 1)]),
    "two calls of 40 and 30": ((LA, FA, LA), (40, 30), 3, None, [(0, 40), (40, 24), (64, 6)]),
    "64 + 64 + a part of one token": ((LA, FA, LA), (129,), 3, 64, [(0, 64), (64, 64), (128, 1)]),
    "200 tokens in one pass, four layers": ((LA, LA, LA, FA), (200,), 5, None, [(0, 200)]),
    "7 tokens: a drafter call of the rows of a verify step": ((LA, FA, LA), (7,), 5, None, [(0, 7)]),
    "64 + 7: the second drafter call of the rows of a verify step": ((LA, FA, LA), (71,), 5, 64, [(0, 64), (64, 7)]),
    "a first call of one token": ((LA, FA, LA), (1, 69), 3, None, [(0, 1), (1, 63), (64, 6)]),
    "a call of one token in the middle": ((LA, FA, LA), (64, 1, 5), 3, None, [(0, 64), (64, 1), (65, 5)]),
    # the rows of the drafter's call a pool of pages is held to the plain cache at: 2, a count the tables of a pool have no rows
    # for; 63, 64 and 65, around a page of 64 positions; and one row, behind a part of two tokens
    "3 tokens: a drafter call of 2 rows": ((LA, FA, LA), (3,), 3, None, [(0, 3)]),
    "64 tokens: a drafter call of 63 rows": ((LA, FA, LA), (64,), 3, None, [(0, 64)]),
    "65 tokens: a drafter call of 64 rows": ((LA, FA, LA), (65,), 3, None, [(0, 65)]),
    "66 tokens: a drafter call of 65 rows": ((LA, FA, LA), (66,), 3, None, [(0, 66)]),
    "64 + 2: a second drafter call of one row": ((LA, FA, LA), (66,), 3, 64, [(0, 64), (64, 2)]),
}
FIRST_SIX = list(CASES)[:6]
#: the cases whose routed side is run a second time on a pool of pages of the drafter's own
POOL_CASES = [name for name in CASES if name in FIRST_SIX or "drafter call" in name]


def _model(kinds=(LA, FA, LA)):
    from model_samples.qwen_dense import Geometry, QwenDense

    geometry = Geometry(
        layer_kinds=kinds,
        hidden=64,
        vocab=272,
        mlp=96,
        la_key_heads=1,
        la_value_heads=2,
        la_head_dim=8,
        attn_heads=2,
        attn_kv_heads=1,
        attn_head_dim=8,
        rotary_dim=4,
    )
    return QwenDense(geometry, reductions=("tiny geometry",))


def _paged_model_cache(session):
    """Every plan of ``session`` -- not yet planned -- but its drafter's, of the passes and of the call behind a prompt pass,
    is resolved with a block that asks for an attention cache in pages: the model's cache is a pool of pages with its
    tables, the drafter's stays one buffer per sequence."""
    resolve = session._resolve

    def paged(tokens, model=None, *rest, **more):
        if model is not None and (model is session.drafter or model is session.write_model):
            return resolve(tokens, model, *rest, **more)
        with _a_block_asks_for_a_page():
            return resolve(tokens, model, *rest, **more)

    session._resolve = paged


def _paged_drafter_cache(session):
    """Every plan of the drafter of ``session`` -- not yet planned -- is resolved with a block that asks for an attention
    cache in pages and reads its page table and lengths: the drafter's cache is a pool of pages with its tables, and
    the model's state stays as its own plans ask."""
    resolve = session._resolve

    def paged(tokens, model=None, *rest, **more):
        if model is None or "draft.attention.prepare" not in model.provider_table:
            return resolve(tokens, model, *rest, **more)
        with _a_block_asks_for_a_page():
            return resolve(tokens, model, *rest, **more)

    session._resolve = paged


def _sessions(kinds, pieces, drafted, pass_rows=None, new=NEW, paged=False, plain_route="decode-step", prepare=None, **more):
    """Three sessions of the tiny model on one load, the reference stack on the CPU, one sequence: a plain one, and two with
    ``drafted`` draft tokens a step and a seeded drafter each -- ``decode`` feeds its prompt through decode steps,
    ``routed`` in prompt passes of ``pass_rows`` rows at most (``more``: further arguments of that one).  ``paged``:
    the model's attention cache of ``routed`` is a pool of pages.  The prompt is ``sum(pieces)`` seeded tokens, in
    ``calls`` of ``pieces`` tokens; ``stream`` is what the plain session produces behind it, the first new token
    first, ``new + drafted - 1`` tokens: what the steps of a run are scheduled from.  ``plain_route``: the route the
    plain session feeds its prompt by.  ``prepare(decode, routed)`` is called in front of the plans."""
    from model_samples import Session, TextIO
    from model_samples.qwen_dense import QwenDenseDrafter

    model = _model(kinds)
    text = TextIO.synthetic(model.geometry.vocab)
    asked = sum(pieces)
    common = dict(sequences=1, stack="reference", device="cpu", capacity=asked + new + drafted)
    plain = Session(model, text, prefill=plain_route, **common)
    drafts = dict(share=plain, draft_tokens=drafted)
    decode = Session(model, text, drafter=QwenDenseDrafter.seeded(model), **drafts, **common)
    routed = Session(model, text, drafter=QwenDenseDrafter.seeded(model), prefill=ROUTE, pass_rows=pass_rows, **drafts, **{**common, **more})
    if paged:
        _paged_model_cache(routed)
    if prepare is not None:
        prepare(decode, routed)
    plain.plan_table([decode, routed])
    plain.load()
    decode.load()
    routed.load()
    prompt = torch.randint(0, model.geometry.vocab, (asked,), generator=torch.Generator().manual_seed(7))
    calls = [[piece] for piece in torch.split(prompt, list(pieces))]
    ids = plain.prefill([prompt])
    stream = plain.read(ids)
    for _ in range(new + drafted - 2):
        ids = plain.step(ids)
        stream += plain.read(ids)
    return SimpleNamespace(plain=plain, decode=decode, routed=routed, prompt=prompt, calls=calls, stream=stream, drafted=drafted, asked=asked)


def _case(name, **more):
    kinds, pieces, drafted, pass_rows, parts = CASES[name]
    built = _sessions(kinds, pieces, drafted, pass_rows, **more)
    built.parts = parts
    return built


def _verdicts(checks):
    """Line name -> the verdict the line ends in, for every line of a comparison behind its first."""
    return {line[2:26].strip(): line.rsplit("    ", 1)[-1] for line in checks.lines[1:]}


def _failing(checks):
    return [name for name, verdict in _verdicts(checks).items() if verdict == "FAIL"]


def _all_pass(checks, scheduled=True):
    """Every gated line of a comparison printed PASS, and the count of block calls is the one line that is reported."""
    names = [*MODEL_LINES, "drafter cache, prompt", *STEP_LINES, "draft proposals", "drafter cache, end", *(["acceptance"] if scheduled else [])]
    said = _verdicts(checks)
    assert checks.ok and list(said) == [*names, "block calls"], checks.lines
    assert all(said[name] == "PASS" for name in names) and said["block calls"] == "REPORTED", checks.lines
    assert checks.judged == len(names)


# ---------------------------------------------------------------------- the comparison
@pytest.mark.parametrize("name", list(CASES))
def test_draft_tokens_behind_prompt_passes_are_those_behind_decode_steps(name):
    """A prompt fed in prompt passes, with one call of the drafter behind every pass, against the same prompt fed through
    decode steps, each behind one pass of the drafter: every layer's state, the last row, the first new token and the
    position; the drafter's whole cache behind the prompt, with the zeros from the last prompt position on; and, with
    the steps scheduled as the seeded run of the sample schedules them, the window, the greedy ids, the kept count
    and the drafter's proposals of every step and the drafter's cache at the end -- every count from 0 to the draft
    tokens of a step kept at least once.  The first six also on the drafter's own proposals: 23 steps of 23.

    The cases: one pass; parts on either side of a page of the attention cache; a part of one token at the end, at
    the start and in the middle of a prompt; a prompt in several calls; a call of the drafter of exactly the rows of
    a verify step, which the drafter's plan of those rows serves; four layers at five draft tokens."""
    from model_samples import loop, tie_out

    built = _case(name)
    checks = tie_out.drafted_prompt_checks(built.routed, built.decode, built.calls, NEW, built.stream)
    _all_pass(checks)
    steps = {3: 10, 5: 8}[built.drafted]  # the steps keep 0, 1, .., N in turn and each adds the kept tokens and one: 24 new tokens with the prompt's
    assert f"fed as {loop.parts_text(built.parts)}; {built.drafted} draft tokens a step, {NEW} new tokens in {steps} steps scheduled" in checks.lines[0]
    assert f"every count from 0 to {built.drafted} was kept at least once" in _line(checks, "acceptance")
    assert f"at {built.asked} on token 0 of its state, the decode steps' at {built.asked} on token 0" in _line(checks, "position")
    assert f"every position from {built.asked - 1} on holds the zeros of a reset cache" in _line(checks, "drafter cache, prompt")
    assert f"the {built.drafted} proposals of the drafter of {steps} of {steps} steps equal" in _line(checks, "draft proposals")
    assert built.routed.state.position == 0 and built.decode.state.position == 0, "both sessions are left reset"
    if name in FIRST_SIX:
        own = tie_out.drafted_prompt_checks(built.routed, built.decode, built.calls, NEW)
        _all_pass(own, scheduled=False)
        assert "on the drafter's own proposals" in own.lines[0]
        assert f"the {built.drafted} proposals of the drafter of {NEW - 1} of {NEW - 1} steps equal" in _line(own, "draft proposals")


@pytest.mark.parametrize("name", FIRST_SIX)
def test_draft_tokens_behind_prompt_passes_on_a_paged_cache_of_the_model(name):
    """The same comparison with the model's attention cache of the routed session in pages -- the layout a kernel stack
    keeps it in, with the tables of the tokens of a verify step and of one --, and plain on the other side: a pass
    is handed the token-0 form of a state of several tokens per sequence, and leaves what the decode steps leave.
    The drafter's cache of both sessions is one buffer per sequence."""
    from model_samples import tie_out
    from model_samples.state import KvCache, PagedKvCache

    built = _case(name, paged=True)
    attention = built.routed.model.geometry.layer_kinds.index(FA)
    layouts = [(type(side.state.layers[attention]), type(side.state.draft), side.state.tokens) for side in (built.decode, built.routed)]
    assert layouts == [(KvCache, KvCache, built.drafted + 1), (PagedKvCache, KvCache, built.drafted + 1)]
    _all_pass(tie_out.drafted_prompt_checks(built.routed, built.decode, built.calls, NEW, built.stream))


@pytest.mark.parametrize("name", POOL_CASES)
def test_draft_tokens_behind_prompt_passes_on_a_pool_of_pages_of_the_drafter(name):
    """The same comparison with the DRAFTER's cache of the routed session a pool of pages -- the layout a kernel that
    writes the drafter's cache keeps it in, with the position and slot rows of a verify step's tokens and of one --
    and one buffer per sequence on the other side.  The call behind a pass has the rows of the part but one: 1, 2,
    63, 64, 65 and more, the row counts of the tables among them, and the pool takes each through its accessors
    (``PagedKvCache.for_write``).  Read through the accessors, the pool holds behind the prompt and behind the last
    step what the plain cache of the decode steps holds, and every proposal is the same; the model's state stays in
    the layout its own plans ask for."""
    from model_samples import tie_out
    from model_samples.state import KvCache, PagedKvCache

    built = _case(name, prepare=lambda decode, routed: _paged_drafter_cache(routed))
    routed, decode = built.routed, built.decode
    assert isinstance(routed.state.draft, PagedKvCache) and isinstance(decode.state.draft, KvCache)
    assert (routed.cache_page(drafter=True), routed.cache_page(), decode.cache_page(drafter=True)) == (PAGE, None, None)
    assert (routed.state.draft.tokens, routed.state.draft.table.tokens, routed.state.draft.page) == (built.drafted + 1, built.drafted + 1, PAGE)
    assert all(isinstance(layer, KvCache) for layer, kind in zip(routed.state.layers, routed.model.geometry.layer_kinds) if kind == FA)
    written = _calls_of_the_drafter(routed)
    _all_pass(tie_out.drafted_prompt_checks(routed, decode, built.calls, NEW, built.stream))
    assert written == [(position, tokens - 1) for position, tokens in built.parts if tokens > 1], "one call behind every pass, of its rows but one"


@pytest.mark.parametrize("pass_rows, fed", [(None, "8,192 tokens"), (1024, "8 x 1,024 tokens")], ids=["one pass of 8,192 rows", "eight passes of 1,024 rows"])
def test_the_largest_pass_and_its_one_call_of_the_drafter_leave_what_8192_decode_steps_leave(pass_rows, fed):
    """A prompt of 8,192 tokens of one sequence.  As ONE pass of 8,192 rows with ONE call of the drafter of 8,191 rows behind
    it, against 8,192 decode steps and the 8,191 passes of the drafter at one row in front of them: the one direct
    cell of the largest pass with a drafter, and the only one that sees an error of the drafter's call that every
    size shares.  And as eight passes of 1,024 rows, each behind the drafter's pass over the position in front of it
    and in front of its call of 1,023 rows: the same lines against the same decode steps.  Every line is exact.  (The
    plain run the steps are scheduled from feeds its prompt in passes: a pass of a plain session is held to its
    decode steps in ``test_model_samples_prompt_rows.py``, and a stream that is not the decode steps' fails the line
    ``acceptance``.)"""
    from model_samples import tie_out

    built = _sessions((LA, FA, LA), (8192,), 3, pass_rows, new=12, plain_route=ROUTE)
    written = []
    write = built.routed.drafter.write
    built.routed.drafter.write = lambda call, weights, cache, hidden, ids, position: (
        written.append((position, hidden.shape[0])),
        write(call, weights, cache, hidden, ids, position),
    )[1]
    checks = tie_out.drafted_prompt_checks(built.routed, built.decode, built.calls, 12, built.stream)
    _all_pass(checks)
    assert f"a prompt of 8,192 tokens fed as {fed}; 3 draft tokens a step, 12 new tokens in 5 steps" in checks.lines[0]
    assert "kept the counts they were scheduled to keep (0, 1, 2, 3, 0); every count from 0 to 3 was kept at least once" in _line(checks, "acceptance")
    assert "every position from 8,191 on holds the zeros of a reset cache" in _line(checks, "drafter cache, prompt")
    rows = 8192 if pass_rows is None else pass_rows
    assert written == [(position, rows - 1) for position in range(0, 8192, rows)], "one call of the drafter behind every pass, of its rows but one"


# ---------------------------------------------------------------------- the comparison against smaller passes
#: name -> (layer kinds, the tokens of the prompt's calls, draft tokens a step, the rows of a pass at most of the two sides (None: the
#: family's 8,192), the parts the route's rule feeds the calls in on either side -- written out from host integers)
SIZES = {
    "70 tokens in one pass against 64 + 6": ((LA, FA, LA), (70,), 3, (None, 64), ([(0, 70)], [(0, 64), (64, 6)])),
    "65 tokens in one pass against 64 + a part of one token": ((LA, FA, LA), (65,), 5, (None, 64), ([(0, 65)], [(0, 64), (64, 1)])),
    "128 + 72 against 3 x 64 + 8": ((LA, FA, LA), (200,), 3, (128, 64), ([(0, 128), (128, 72)], [(0, 64), (64, 64), (128, 64), (192, 8)])),
    "two calls of 100 and 50, four layers": (
        (LA, LA, LA, FA),
        (100, 50),
        5,
        (None, 64),
        ([(0, 100), (100, 28), (128, 22)], [(0, 64), (64, 36), (100, 28), (128, 22)]),
    ),
}


def _beside(built, pass_rows):
    """One more session with a seeded drafter on the route, on the load of ``built`` and loaded: it feeds its prompt in passes
    of ``pass_rows`` rows at most (None: the family's 8,192)."""
    from model_samples import Session, TextIO
    from model_samples.qwen_dense import QwenDenseDrafter

    model, drafts = built.routed.model, dict(share=built.plain, draft_tokens=built.drafted)
    common = dict(sequences=1, stack="reference", device="cpu", capacity=built.routed.capacity)
    session = Session(
        model, TextIO.synthetic(model.geometry.vocab), drafter=QwenDenseDrafter.seeded(model), prefill=ROUTE, pass_rows=pass_rows, **drafts, **common
    )
    session.load()
    return session


def _calls_of_the_drafter(session):
    """What the drafter of ``session`` is called for behind its passes from here on: a list of (position, rows)."""
    written, write = [], session.drafter.write
    session.drafter.write = lambda call, weights, cache, hidden, ids, position: (
        written.append((position, hidden.shape[0])),
        write(call, weights, cache, hidden, ids, position),
    )[1]
    return written


@pytest.mark.parametrize("name", list(SIZES))
def test_draft_tokens_behind_prompt_passes_are_those_behind_smaller_prompt_passes(name):
    """The comparison with a session on the route on both sides: the passes of one, each with its one call of the drafter,
    against the SMALLER passes of the other with theirs -- every line of the comparison against decode steps, exact, the
    parts of both sides held to the route's rule for their own rows.  One pass against two; against a pass and a part
    of one token, where the last row is a pass's own on one side and a decode step's on the other; two passes against
    four; a prompt in two calls.  The smaller passes are then held to the decode steps: what the larger are held to
    through them."""
    from model_samples import loop, tie_out

    kinds, pieces, drafted, (rows, smaller_rows), (parts, smaller_parts) = SIZES[name]
    built = _sessions(kinds, pieces, drafted, rows)
    smaller = _beside(built, smaller_rows)
    checks = tie_out.drafted_prompt_checks(built.routed, smaller, built.calls, NEW, built.stream)
    _all_pass(checks)
    steps = {3: 10, 5: 8}[drafted]
    assert checks.lines[0] == (
        f"draft tokens behind prompt passes against draft tokens behind smaller prompt passes (1 sequence, a prompt of {built.asked} tokens fed as "
        f"{loop.parts_text(parts)} against {loop.parts_text(smaller_parts)}; {drafted} draft tokens a step, {NEW} new tokens in {steps} steps "
        f"scheduled to keep 0, 1, .. in turn; {len(kinds)} layers)"
    )
    calls = f"{len(pieces)} call{'s' if len(pieces) > 1 else ''}"
    assert f"the parts of both sides are those of the route's rule for {calls}, at up to {rows or 8192:,} and up to 64 tokens" in _line(checks, "parts")
    stands = f"the state of the larger passes stands at {built.asked} on token 0 of its state, the smaller passes' at {built.asked} on token 0"
    assert stands in _line(checks, "position")
    assert f"every position from {built.asked - 1} on holds the zeros of a reset cache" in _line(checks, "drafter cache, prompt")
    assert f"the {drafted} proposals of the drafter of {steps} of {steps} steps equal to those behind the smaller passes" in _line(checks, "draft proposals")
    assert " block calls fed in the larger passes and " in _line(checks, "block calls") and " in the smaller passes    REPORTED" in _line(checks, "block calls")
    assert built.routed.state.position == 0 and smaller.state.position == 0, "both sessions are left reset"
    own = tie_out.drafted_prompt_checks(built.routed, smaller, built.calls, NEW)
    _all_pass(own, scheduled=False)
    assert " steps on the drafter's own proposals; " in own.lines[0]
    _all_pass(tie_out.drafted_prompt_checks(smaller, built.decode, built.calls, NEW, built.stream))


@pytest.mark.parametrize("pool", [False, True], ids=["one buffer per sequence", "a pool of pages"])
def test_the_largest_pass_and_its_one_call_of_the_drafter_leave_what_eight_passes_of_1024_rows_leave(pool):
    """The call the GPU cell of the largest pass with a drafter makes (``test_model_sample_qwen_dense_prompt_rows.py``), here
    on the CPU at the tiny widths: a prompt of 8,192 tokens of one sequence as ONE pass of 8,192 rows with ONE call of
    the drafter of 8,191 rows behind it, against the same prompt in eight passes of 1,024 rows of a second session on
    the load, each behind the drafter's pass over the position in front of it and in front of its call of 1,023 rows.
    Every line is exact; no decode step of the prompt runs on either side, which is what lets the cell run where the
    8,192 decode steps of the test above cost too much.  ``pool``: the drafter's cache of the session that feeds the
    one pass is a pool of pages, the other's stays one buffer per sequence -- the call of 8,191 rows writes 128 pages
    of the pool but one position, and the steps behind it write the last page."""
    from model_samples import tie_out
    from model_samples.state import KvCache, PagedKvCache

    built = _sessions((LA, FA, LA), (8192,), 3, new=12, plain_route=ROUTE, prepare=(lambda decode, routed: _paged_drafter_cache(routed)) if pool else None)
    smaller = _beside(built, 1024)
    assert (type(built.routed.state.draft), type(smaller.state.draft)) == (PagedKvCache if pool else KvCache, KvCache)
    written, written_smaller = _calls_of_the_drafter(built.routed), _calls_of_the_drafter(smaller)
    checks = tie_out.drafted_prompt_checks(built.routed, smaller, built.calls, 12, built.stream)
    _all_pass(checks)
    assert checks.lines[0] == (
        "draft tokens behind prompt passes against draft tokens behind smaller prompt passes (1 sequence, a prompt of 8,192 tokens fed as 8,192 tokens "
        "against 8 x 1,024 tokens; 3 draft tokens a step, 12 new tokens in 5 steps scheduled to keep 0, 1, .. in turn; 3 layers)"
    )
    assert "at up to 8,192 and up to 1,024 tokens per sequence a pass, from host integers" in _line(checks, "parts")
    assert "kept the counts they were scheduled to keep (0, 1, 2, 3, 0); every count from 0 to 3 was kept at least once" in _line(checks, "acceptance")
    assert "every position from 8,191 on holds the zeros of a reset cache" in _line(checks, "drafter cache, prompt")
    assert written == [(0, 8191)], "one call of the drafter behind the one pass, of its rows but one"
    assert written_smaller == [(position, 1023) for position in range(0, 8192, 1024)], "one call behind every smaller pass, of its rows but one"


# ---------------------------------------------------------------------- what the session calls for a prompt
EVENTS = {
    # the calls a session makes for the prompt of a case, in order: the drafter's pass in front of a part (position, rows), the
    # prompt pass (position, tokens), the drafter's call behind it (position, rows), the decode step of a part of one token (position)
    "two calls of 40 and 30": [
        ("pass", 0, 40),
        ("write", 0, 39),
        ("body", 39, 1),
        ("pass", 40, 24),
        ("write", 40, 23),
        ("body", 63, 1),
        ("pass", 64, 6),
        ("write", 64, 5),
    ],
    "a first call of one token": [("step", 0), ("body", 0, 1), ("pass", 1, 63), ("write", 1, 62), ("body", 63, 1), ("pass", 64, 6), ("write", 64, 5)],
    "a call of one token in the middle": [("pass", 0, 64), ("write", 0, 63), ("body", 63, 1), ("step", 64), ("body", 64, 1), ("pass", 65, 5), ("write", 65, 4)],
    "7 tokens: a drafter call of the rows of a verify step": [("pass", 0, 7), ("write", 0, 6)],
}


@pytest.mark.parametrize("name", list(EVENTS))
def test_the_calls_of_a_prompt_in_passes_of_a_session_with_a_drafter(name, monkeypatch):
    """What ``prefill`` calls on the route for a session with a drafter, in order.  In front of every part but the first of
    the prompt, the drafter's pass over the position in front of it: the row the part before left -- read in front of
    the pass, which writes the buffer it stands in -- and the first token of the part.  A part of two tokens or more:
    one prompt pass, then ONE call of the drafter over the part's positions but the last, on the final-norm rows the
    pass handed back and, for each, the prompt token that follows it.  A part of one token: one decode step on the
    plan of the prompt's decode steps -- never on the session's own plan, which is its verify step's.  The positions
    the drafter wrote are those in front of the last prompt position, each once."""
    built = _case(name)
    session, prompt = built.routed, built.prompt.to(torch.int32)
    state, events, handed = session.state, [], {}
    body, write, prompt_pass, run = session.drafter.body, session.drafter.write, session.model.prompt_pass, session._run

    def a_body(call, weights, cache, hidden, ids, position, index=0):
        assert cache is state.draft and tuple(hidden.shape) == (1, 64) and ids.tolist() == [int(prompt[position + 1])]
        assert hidden is state.hidden and torch.equal(hidden, handed["left"]) and position == state.position - 1, "the row the part in front left"
        events.append(("body", position, int(hidden.shape[0])))
        return body(call, weights, cache, hidden, ids, position, index)

    def a_write(call, weights, cache, hidden, ids, position):
        rows = int(hidden.shape[0])
        assert cache is state.draft and torch.equal(hidden, handed["normed"][:-1]) and ids.tolist() == prompt[position + 1 : position + rows + 1].tolist()
        events.append(("write", position, rows))
        return write(call, weights, cache, hidden, ids, position)

    def a_pass(call, weights, of, ids, tokens, every_row=False):
        assert every_row and of is state and ids.tolist() == prompt[state.position : state.position + tokens].tolist()
        events.append(("pass", state.position, tokens))
        out = prompt_pass(call, weights, of, ids, tokens, every_row)
        handed["normed"], handed["left"] = out[2], state.hidden.clone()
        assert torch.equal(state.hidden, out[2][-1:]) and tuple(out[2].shape) == (tokens, 64)
        return out

    def a_step(plan, tokens, ids):
        assert plan is session.prefill_plan and plan is not session.plan and tokens == 1 and ids.tolist() == [int(prompt[state.position])]
        events.append(("step", state.position))
        out = run(plan, tokens, ids)
        handed["left"] = state.hidden.clone()
        return out

    def not_this(*arguments, **more):
        raise AssertionError("a part of one token of a session with a drafter is the decode step of the prompt, not a step of the session's own plan")

    monkeypatch.setattr(session.drafter, "body", a_body)
    monkeypatch.setattr(session.drafter, "write", a_write)
    monkeypatch.setattr(session.model, "prompt_pass", a_pass)
    monkeypatch.setattr(session, "_run", a_step)
    monkeypatch.setattr(session, "_prompt_step", not_this)
    for call in built.calls:
        session.prefill(call)
    assert events == EVENTS[name]
    wrote = sorted(position + row for kind, position, rows in (e for e in events if e[0] in ("body", "write")) for row in range(rows))
    assert wrote == list(range(built.asked - 1)) and state.position == built.asked and session.prompt_record.parts == built.parts
    cache = state.draft
    assert bool(cache.k[:, :, : built.asked - 1].float().abs().sum(-1).ne(0).all()) and not cache.k[:, :, built.asked - 1 :].any()


def test_the_table_of_a_session_with_a_drafter_on_the_route_says_what_its_prompt_runs():
    """The table of a session with a drafter that feeds its prompt in passes: under its verify step's rows, the line of a
    part of one token above the rows of the prompt's decode step; the drafter's line above the drafter's rows; under
    them the line of the drafter's call behind a pass -- its six block calls, its rows behind a full chunk -- above
    the table of that call, as its plan prints it; then the table of a pass.  The session on route ``decode-step``
    prints the two lines it printed, and no table of such a call."""
    from model_samples import loop

    built = _case("64 + 6")
    routed, decode = built.routed._tables(), built.decode._tables()
    line = loop.DRAFTER_PASS_ROWS.format(calls=18)
    assert line.endswith("the pass in front of every part of the prompt at S rows; every row of this table serves both row counts of this run")
    call = loop.DRAFTER_WRITE_ROWS.format(calls=6, rows=63)
    assert call == (
        "behind a prompt pass the drafter is called once, 6 block calls -- those of a pass up to its cache write --, at the rows of the part but the "
        "last of every sequence: up to 63 a sequence, behind a pass of a full chunk.  That call runs on these rows:"
    )
    passes = "the prompt of this session goes through prompt passes of up to 64 tokens per sequence"
    for said in (loop.PART_ROWS, line, call, passes):
        assert routed.count(said) == 1 and said not in decode
    assert routed.index(loop.PART_ROWS) < routed.index(line) < routed.index(call) < routed.index(passes)
    for said in (loop.PROMPT_ROWS, loop.DRAFTER_ROWS.format(calls=18)):
        assert decode.count(said) == 1 and said not in routed
    assert built.routed.drafter.write_calls() == 6 and built.routed.drafter.calls_per_pass() == 18
    # the drafter's table, the line of the call, the table of the call behind a full chunk, the line of a pass: in this order, nothing between
    lines, session = routed.splitlines(), built.routed
    of_drafter, of_call = session.draft_plan.table().splitlines(), session.write_plans[63].table().splitlines()
    at = lines.index(call)
    assert lines[at - len(of_drafter) : at] == of_drafter and lines[at + 1 : at + 1 + len(of_call)] == of_call
    assert lines[at + 1 + len(of_call)].startswith(passes)
    assert (
        of_call[0]
        == "served by (decided before the load from model_samples/qwen_dense/configs.py; stack reference, 1 sequence x 63 tokens per sequence, cc 0.0)"
    )
    served = {row.split()[0]: row.split()[1:] for row in of_call[2:7]}
    assert list(served) == ["draft.embedding", "draft.pre_fc_norm", "draft.projection", "draft.norm_quantize", "draft.attention.prepare"]
    assert served["draft.embedding"] == ["1", "PyTorch", "torch.index_select", "up", "to", "8,191", "rows", "none"]
    assert served["draft.projection"] == ["2", "PyTorch", "torch_ref.linear", "up", "to", "8,191", "rows", "fallback:", "reference", "chain"]
    assert all(row[-3:] == ["fallback:", "reference", "chain"] for block, row in served.items() if block != "draft.embedding")
    assert of_call[7] == "  by provider: fallbacks 4 (PyTorch chains 4) | PyTorch 1" and len(of_call) == 9
    assert decode.count("served by (") == 3 and routed.count("served by (") == 5, "the step, the prompt's step, the drafter -- and the call, and a pass"

    # the figure of that line is the call's behind a pass of a full chunk, whose table stands under it, and the line says so: a
    # session built for fewer positions than a full chunk makes no call of that size, and its line does not say that it does
    short = _routed(capacity=40)
    said = short._tables().splitlines()
    of_short = loop.DRAFTER_WRITE_ROWS.format(calls=6, rows=8191)
    assert (short.pass_chunk, short.capacity) == (8192, 40) and said.count(of_short) == 1
    assert of_short.endswith("up to 8,191 a sequence, behind a pass of a full chunk.  That call runs on these rows:")
    assert not any("in this session" in text for text in said if text.startswith("behind a prompt pass the drafter is called once"))
    assert said[said.index(of_short) + 1].endswith("stack reference, 1 sequence x 8191 tokens per sequence, cc 0.0)")


# ---------------------------------------------------------------------- the drafter's call behind a pass: a plan of its own
@contextlib.contextmanager
def _a_block_compiles(seen, key="torch_ref.linear"):
    """Inside: a plan that is resolved serves the block of ``key`` with a stand-in that runs the reference chain under another
    type and says that it compiles -- what an adapter to an entry says.  ``seen`` gets every first use and every compile
    it is asked for, with the sequences and the tokens per sequence it is told."""
    from model_samples import providers

    registry = providers.factories
    served = registry()[key]

    class Compiles(served):
        compiles = True

        def first_use(self, sequences, tokens):
            seen.append(("first use", sequences, tokens))

        def compile(self, sequences, tokens):
            seen.append(("compile", sequences, tokens))

    providers.factories = lambda: dict(registry(), **{key: Compiles})
    try:
        yield Compiles
    finally:
        providers.factories = registry


@contextlib.contextmanager
def _a_block_declines_its_first_use(seen, key="torch_ref.linear"):
    """Inside: a plan that is resolved serves the block of ``key`` with a stand-in whose first use declines as an entry
    declines what its adapter built, a ``ValueError``.  ``seen`` gets the sequences and the tokens per sequence of
    every first use it is asked for."""
    from model_samples import providers

    registry = providers.factories
    served = registry()[key]

    class Declines(served):
        def first_use(self, sequences, tokens):
            seen.append((sequences, tokens))
            raise ValueError(f"the stand-in entry declines its first use at {sequences} x {tokens} rows")

    providers.factories = lambda: dict(registry(), **{key: Declines})
    try:
        yield Declines
    finally:
        providers.factories = registry


def test_the_drafters_call_behind_a_pass_has_a_plan_per_part_size_and_its_first_launches_with_the_load():
    """The drafter's call behind a prompt pass runs on plans of its own table, one per size of the call -- the tokens of a
    part but the last -- as a pass has one per chunk size.  The plan of the call behind a full chunk is resolved with
    the session's plans, with no override, and builds nothing there; it is one of the plans that make their first
    use for the session, and ``load`` compiles its blocks at those rows, a stage named with them.  The plan of a
    part of another size is resolved in front of the first launch of the ``prefill`` call that meets it and makes its
    first use there.  Here the multiply of the call is a stand-in that says it compiles, in the plans of the call
    alone.  A session on route ``decode-step`` has no such plan, and the plans of its drafter are those it had."""
    from model_samples.qwen_dense import DraftWrite, configs

    session = _routed(pass_rows=64, overrides={"draft.projection": "torch_ref.linear"})
    assert isinstance(session.write_model, DraftWrite) and session.write_model.drafter is session.drafter and session.write_plans == {}
    seen, asked, resolve = [], [], session._resolve

    def the_multiply_compiles(tokens, model=None, overrides=None, *rest, **more):
        if model is not session.write_model:
            return resolve(tokens, model, overrides, *rest, **more)
        asked.append((tokens, overrides))
        with _a_block_compiles(seen):
            return resolve(tokens, model, overrides, *rest, **more)

    session._resolve = the_multiply_compiles
    session.resolve()
    full = session.write_plans[63]
    assert list(session.write_plans) == [63] and asked == [(63, {})] and seen == [], "resolved with the session's plans: nothing is built"
    assert (full.sequences, full.tokens, full.stack, full.overridden) == (1, 63, "reference", ()) and list(full) == list(configs.DRAFT_WRITE_PROVIDERS)
    assert session.draft_plan.overridden == ("draft.projection",), "an override of a block of the drafter selects its row in the drafter's passes"
    assert session._draft_kinds() == [(session.draft_first_plan, 4), (session.draft_plan, 1)] and session._write_kinds() == [(full, 63)]
    assert session._first_used()[-3:] == [session.draft_first_plan, session.draft_plan, full]
    assert all(full[name] is not plan[name] for plan in (session.draft_plan, session.draft_first_plan) for name in full), "blocks of its own"
    session.load()
    assert seen == [("first use", 1, 63), ("compile", 1, 63)], "the first launches of the call behind a full chunk: with the load, at its rows"
    assert [name for name in session.stages.seconds if name.startswith("compile")] == ["compile and first launch draft.projection (63 rows)"]

    # 64 + 6: the call behind the full chunk on the plan the load made, the call behind the part of 6 tokens on one resolved here
    prompt = torch.randint(0, 272, (70,), generator=torch.Generator().manual_seed(7))
    written, served = _calls_of_the_drafter(session), []
    call = session._draft_call

    def which_plan(name, index, *operands):
        served.append((int(operands[0].shape[0]), session._written))
        return call(name, index, *operands)

    session._draft_call = which_plan
    session.prefill([prompt])
    part = session.write_plans[5]
    assert written == [(0, 63), (64, 5)] and list(session.write_plans) == [63, 5] and asked == [(63, {}), (5, {})]
    assert seen[2:] == [("first use", 1, 5)] and (part.tokens, part.first_used) == (5, True), "a part of another size: its first use where it is fed"
    assert session.write_plan(5) is part and session.write_plan(63) is full and session._write_kinds() == [(full, 63), (part, 5)]
    # the six calls behind each pass are on the plan of that call; the pass of the drafter in front of the second part is on the drafter's
    assert served == [(63, full)] * 6 + [(1, None)] * 15 + [(5, part)] * 6 and session._written is None
    assert session.state.position == 70 and session.prompt_record.parts == [(0, 64), (64, 6)]

    on_steps = _routed(prefill="decode-step")
    on_steps.load()
    assert on_steps.write_model is None and on_steps.write_plans == {} and on_steps._write_kinds() == []
    assert on_steps._first_used()[-2:] == [on_steps.draft_first_plan, on_steps.draft_plan]


def test_a_session_that_does_not_make_the_drafters_call_behind_a_pass_refuses_to_plan_it():
    """``Session.write_plan`` is the plan of a call that a session with a drafter on route ``prompt-pass`` makes.  A session
    without a drafter, on either route, and a session with a drafter on route ``decode-step`` make no such call:
    asked for its plan they refuse by name -- a ``ValueError`` that says which of the two the session lacks -- and
    keep nothing of the call, no plan of it and none among the plans that make their first use.  Unrefused, the
    plan handed back would be one of the session's own model at those rows, held as a plan of the call."""
    from model_samples import Session, TextIO

    model = _model()
    common = dict(sequences=1, stack="reference", device="cpu", capacity=100)
    no_drafter, on_steps = "this session has no drafter$", "this session feeds its prompt on route decode-step$"
    sessions = [
        (Session(model, TextIO.synthetic(model.geometry.vocab), **common), no_drafter),
        (Session(model, TextIO.synthetic(model.geometry.vocab), prefill=ROUTE, **common), no_drafter),
        (_routed(model, prefill="decode-step"), on_steps),
    ]
    for session, lacks in sessions:
        first_used = list(session._first_used())
        for rows in (1, 5, 63):
            with pytest.raises(ValueError, match="^the drafter's call behind a prompt pass is made by a session with a drafter on route prompt-pass: " + lacks):
                session.write_plan(rows)
        assert session.write_model is None and session.write_plans == {} and session._write_kinds() == []
        held = session._first_used()
        assert len(held) == len(first_used) and all(plan is before for plan, before in zip(held, first_used)), "no plan more makes a first use"
    assert [session.prefill_route for session, _ in sessions] == ["decode-step", ROUTE, "decode-step"]
    assert [session.drafter is None for session, _ in sessions] == [True, True, False]

    makes_it = _routed(model, pass_rows=64)  # ... and the session that makes the call plans it at any of its sizes
    assert makes_it.write_plan(5).tokens == 5 and list(makes_it.write_plans) == [63, 5]


def test_the_drafters_call_behind_a_pass_is_served_by_its_own_plan_at_the_row_counts_of_a_pass():
    """The rows of the drafter's call behind a pass do not say which plan serves it.  Behind a part of the tokens of a verify
    step and one the call has the rows of that step, at which the first pass behind a verify step is served by the
    drafter's plan of those rows; behind a part of two tokens it has one row, at which every other pass is served by
    the drafter's plan of one row.  The call names its plan where it is made, and the call log says so: every block
    here states the plan it is of as what served it.  64 + 7 at 5 draft tokens -- a call of 63 rows, the pass of the
    drafter in front of the second part, a call of 6 rows -- and 64 + 2: a call of 63 rows, that pass, a call of one
    row.  No block of the drafter's own plans is counted as called by the call behind a pass."""
    from model_samples.qwen_dense import wiring

    write, body = [block for block, _ in wiring.DRAFT_WRITE], [block for block, _ in wiring.DRAFT_BODY]

    def named(plan, name):
        for block in plan.values():
            block.serving = lambda name=name: (name, ())

    def logged(tokens):
        session = _routed(draft_tokens=5, pass_rows=64)
        resolve = session._resolve

        def by_name(rows, model=None, *rest, **more):
            plan = resolve(rows, model, *rest, **more)
            if model is session.write_model:
                named(plan, f"the call behind a pass, {rows} rows")
            return plan

        session._resolve = by_name
        session.load()
        named(session.draft_plan, "a pass at one row")
        named(session.draft_first_plan, "the first pass behind a verify step")
        assert session.tokens == 6 and session.draft_first_plan is not session.draft_plan
        session._call_log = []
        session.prefill([torch.randint(0, 272, (tokens,), generator=torch.Generator().manual_seed(7))])
        log, session._call_log = session._call_log, None
        assert all(call.layer == 0 and call.form == () for call in log)
        return session, [(call.block, call.rows, call.instance) for call in log]

    session, log = logged(64 + 7)
    assert log == (
        [(block, 63, "the call behind a pass, 63 rows") for block in write]
        + [(block, 1, "a pass at one row") for block in body]
        + [(block, 6, "the call behind a pass, 6 rows") for block in write]
    ), "a call of the rows of a verify step: on the plan of the call, not on the plan of the first pass behind a verify step"
    assert list(session.write_plans) == [63, 6] and session.draft_called == set(body), "the pass in front of the second part, and no call behind a pass"
    session, log = logged(64 + 2)
    assert log == (
        [(block, 63, "the call behind a pass, 63 rows") for block in write]
        + [(block, 1, "a pass at one row") for block in body]
        + [(block, 1, "the call behind a pass, 1 rows") for block in write]
    ), "a call of one row: on the plan of the call, not on the drafter's plan of one row"
    assert list(session.write_plans) == [63, 1]
    session, log = logged(7)
    assert (
        log == [(block, 6, "the call behind a pass, 6 rows") for block in write] and session.draft_called == set()
    ), "one pass, one call, no pass of the drafter"


# ---------------------------------------------------------------------- a session without a drafter
@pytest.mark.parametrize("sequences", [2, 4, 16])
def test_a_session_without_a_drafter_makes_no_tensor_in_front_of_a_pass(sequences, monkeypatch):
    """A session WITHOUT a drafter feeds a part of two tokens or more as one prompt pass and nothing in front of it.  The
    kernel check of a traced pass (``tie_out.pass_kernel_check``) feeds one part through ``Session._feed_parts`` under
    the profiler and holds every launch to the block call it stands in front of: the first is the embedding, whose
    row declares one kernel.  At two sequences or more the first token of every sequence of a chunk is a view that is
    not one block of memory, and a copy of it is a launch on a device -- made in front of the pass, a launch the
    embedding's row does not declare.  Only a session with a drafter has a use for that row of ids (the drafter's
    pass in front of a part).  So between the entry of the loop and the first block call of the pass every tensor
    operation hands back a view of what it was handed: held here by the operations themselves, on the host, with the
    part fed as the kernel check feeds it -- and the detector is run against the copy it is for."""
    from torch.utils._python_dispatch import TorchDispatchMode

    from model_samples import Session, TextIO

    class Made(TorchDispatchMode):
        """Every tensor an operation hands back that stands in no memory it was handed, while ``open``."""

        def __init__(self):
            super().__init__()
            self.open, self.made = True, []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            if self.open:
                handed = {t.untyped_storage().data_ptr() for t in (*args, *(kwargs or {}).values()) if isinstance(t, torch.Tensor)}
                results = out if isinstance(out, (tuple, list)) else (out,)
                self.made += [tuple(t.shape) for t in results if isinstance(t, torch.Tensor) and t.untyped_storage().data_ptr() not in handed]
            return out

    model = _model()
    session = Session(model, TextIO.synthetic(model.geometry.vocab), sequences=sequences, stack="reference", device="cpu", capacity=80, prefill=ROUTE)
    session.load()
    prompt = torch.randint(0, model.geometry.vocab, (sequences, 70), generator=torch.Generator().manual_seed(7), dtype=torch.int32)
    tokens = 64
    ids = prompt[:, :tokens].contiguous()  # the first part of a prompt, as the kernel check hands it over
    session.pass_plan(tokens)  # the first use of the plan of this size comes before the traced window
    seen, called, pass_call = Made(), [], session._pass_call

    def first_call_closes(name, layer, *operands):
        seen.open = False
        called.append(name)
        return pass_call(name, layer, *operands)

    monkeypatch.setattr(session, "_pass_call", first_call_closes)
    with seen:
        session._feed_parts(ids, [(0, tokens)], python=True)
    assert called[0] == "embedding" and session.state.position == tokens and session.prompt_record.parts == [(0, tokens)], "the part ran as one pass"
    assert seen.made == [], f"{sequences} sequences: in front of the first block call of the pass the loop made tensors of the shapes {seen.made}"
    with Made() as control:  # what the detector is for: the first token of every sequence is no view of one block of memory
        ids[:, 0].contiguous()
    assert control.made == [(sequences,)], control.made


# ---------------------------------------------------------------------- a wrong loop for each thing the drafter is handed
def _no_call_behind_a_pass(session, monkeypatch):
    monkeypatch.setattr(session, "_write", lambda normed, ids, position, tokens: None)


def _every_row_with_its_own_token(session, monkeypatch):
    def write(normed, ids, position, tokens):
        rows = normed.unflatten(0, (session.sequences, tokens))[:, :-1].reshape(-1, normed.shape[1])
        own = ids.view(session.sequences, tokens)[:, :-1].reshape(-1)  # the token of the row itself, not the one that follows it
        session.drafter.write(session._draft_call, session.draft_weights, session.state.draft, rows, own, position)

    monkeypatch.setattr(session, "_write", write)


def _zero_rows(session, monkeypatch):
    write = session._write
    monkeypatch.setattr(session, "_write", lambda normed, ids, position, tokens: write(torch.zeros_like(normed), ids, position, tokens))


def _no_pass_in_front_of_a_part(session, monkeypatch):
    monkeypatch.setattr(session, "_fill", lambda ids: None)


def _the_row_in_front_read_behind_the_pass(session, monkeypatch):
    """The drafter's pass in front of a prompt pass is made behind it, on the buffer the row stood in."""
    fill, run_pass, feed, late = session._fill, session._pass, session._feed, []

    def later(ids):
        state = session.state
        if state.hidden is not None:
            late.append((state.hidden, ids, state.position - 1))

    def then(ids, tokens):
        out = run_pass(ids, tokens)
        for hidden, first, position in late:
            session.drafter.body(session._draft_call, session.draft_weights, session.state.draft, hidden, first, position)
        del late[:]
        return out

    def a_step(ids):  # a part of one token keeps its order
        fill(ids)
        out = feed(ids)
        del late[:]
        return out

    monkeypatch.setattr(session, "_fill", later)
    monkeypatch.setattr(session, "_pass", then)
    monkeypatch.setattr(session, "_feed", a_step)


def _the_first_row_of_a_pass_handed_over(session, monkeypatch):
    """A pass leaves on the state the final-norm row of its first token in place of its last."""
    prompt_pass = session.model.prompt_pass

    def wrong(call, weights, state, ids, tokens, every_row=False):
        out = prompt_pass(call, weights, state, ids, tokens, True)
        state.pass_hidden.copy_(out[2].unflatten(0, (state.sequences, tokens))[:, 0])
        return out if every_row else out[:2]

    monkeypatch.setattr(session.model, "prompt_pass", wrong)


def _the_cache_write_left_out(session, monkeypatch):
    write, call = session.drafter.write, session._draft_call

    def five(name, index, *operands):
        return None if name == "draft.attention.prepare" else call(name, index, *operands)

    monkeypatch.setattr(session.drafter, "write", lambda _, weights, cache, hidden, ids, position: write(five, weights, cache, hidden, ids, position))


def _the_norm_of_the_other_call_site(session, monkeypatch):
    """The norm in front of the in-projection is handed the weight and the site of the norm in front of the MLP."""
    write, call, weights = session.drafter.write, session._draft_call, session.draft_weights

    def other(name, index, *operands):
        if name == "draft.norm_quantize":
            operands = (operands[0], None, weights.post_norm, operands[3], "mlp")
        return call(name, index, *operands)

    monkeypatch.setattr(session.drafter, "write", lambda _, w, cache, hidden, ids, position: write(other, w, cache, hidden, ids, position))


def _a_write_over_the_last_position(session, monkeypatch):
    """The call behind a pass is made over every row of the part: the last one with a token that does not follow it."""

    def write(normed, ids, position, tokens):
        following = torch.roll(ids.view(session.sequences, tokens), -1, 1).reshape(-1)
        session.drafter.write(session._draft_call, session.draft_weights, session.state.draft, normed, following, position)

    monkeypatch.setattr(session, "_write", write)


ONE_PASS, TWO_PASSES, PASS_AND_STEP = "70 tokens in one pass", "64 + 6", "64 + a part of one token"
WRONG_LOOPS = {
    # name -> (the defect, the cases whose line `drafter cache, prompt` it fails, the cases whose line `last rows` it fails)
    "no call of the drafter behind a pass": (_no_call_behind_a_pass, (ONE_PASS, TWO_PASSES, PASS_AND_STEP), ()),
    "every row with its own token": (_every_row_with_its_own_token, (ONE_PASS, TWO_PASSES, PASS_AND_STEP), ()),
    "zero rows in place of the final-norm rows": (_zero_rows, (ONE_PASS, TWO_PASSES, PASS_AND_STEP), ()),
    "no pass of the drafter in front of a part": (_no_pass_in_front_of_a_part, (TWO_PASSES, PASS_AND_STEP), ()),
    "the row in front of a pass read behind it": (_the_row_in_front_read_behind_the_pass, (TWO_PASSES,), ()),
    "the first row of a pass handed over": (_the_first_row_of_a_pass_handed_over, (TWO_PASSES, PASS_AND_STEP), (ONE_PASS, TWO_PASSES)),
    "the cache write left out": (_the_cache_write_left_out, (ONE_PASS, TWO_PASSES, PASS_AND_STEP), ()),
    "the norm of the other call site": (_the_norm_of_the_other_call_site, (ONE_PASS, TWO_PASSES, PASS_AND_STEP), ()),
    "a write over the last prompt position": (_a_write_over_the_last_position, (ONE_PASS, TWO_PASSES), ()),
}


@pytest.fixture(scope="module")
def three_cases(helper_layer):
    """The sessions of three cases, built once for the wrong loops below: a comparison leaves both of its sessions reset."""
    return {name: _case(name) for name in (ONE_PASS, TWO_PASSES, PASS_AND_STEP)}


@pytest.mark.parametrize("defect", list(WRONG_LOOPS))
def test_a_wrong_loop_fails_the_line_of_what_the_drafter_was_handed(three_cases, monkeypatch, defect):
    """One defect of the routed session per thing its drafter is handed for a prompt, over a prompt in one pass, in two
    passes and in a pass and a part of one token.  No call behind a pass, the tokens one position off, zero rows, the
    cache write left out, the norm of the other call site: the line ``drafter cache, prompt`` fails wherever a pass
    ran.  No pass in front of a part, the row in front read behind the pass that overwrote it: it fails where a part
    has one in front -- the second only in front of a pass.  The first row of a pass handed over in place of its
    last: ``last rows`` where the last part is a pass, the drafter's cache where a part follows one.  The model's
    other lines print what they printed, and a proposal reads the whole cache: where one of the two lines fails, the
    proposals differ in a step and the cache at the end differs, and no other line does.  A write over the last
    prompt position: the cache line alone, by the zeros behind the prompt, where the last part is a pass -- the first
    pass of the first step writes that position again, so no step sees it.  Every defect leaves with its context: a
    case it does not reach passes every line."""
    from model_samples import tie_out

    plant, cache_fails, row_fails = WRONG_LOOPS[defect]
    for name, built in three_cases.items():
        with monkeypatch.context() as planted:
            plant(built.routed, planted)
            checks = tie_out.drafted_prompt_checks(built.routed, built.decode, built.calls, NEW, built.stream)
        expected = (["last rows"] if name in row_fails else []) + (["drafter cache, prompt"] if name in cache_fails else [])
        failing = _failing(checks)
        assert checks.ok is not bool(expected), (defect, name, checks.lines)
        if defect == "a write over the last prompt position":  # the first pass of the first step writes that position again: no step sees it
            assert failing == expected, (defect, name, checks.lines)
            if expected:
                assert f"WRITTEN behind the prompt, at position {built.asked - 1} on route prompt-pass" in _line(checks, "drafter cache, prompt")
        else:
            assert failing == [*expected, *(["draft proposals", "drafter cache, end"] if expected else [])], (defect, name, checks.lines)


@pytest.mark.parametrize("behind", [0, 3, "the last position of the cache"])
@pytest.mark.parametrize("side", ["routed", "decode"])
def test_a_row_written_behind_the_prompt_fails_the_line_of_the_drafters_cache_wherever_it_lands(three_cases, monkeypatch, side, behind):
    """The drafter's cache behind a prompt holds the positions in front of the last prompt position and zeros from there on:
    the pass over the last prompt position is the first pass of the first step.  One value written behind the prompt
    -- at the last prompt position, further on, at the end of the cache -- on either side fails the line, which names
    the position and the route; the model's lines hold."""
    from model_samples import tie_out

    built = three_cases[ONE_PASS]
    session = getattr(built, side)
    position = session.capacity - 1 if isinstance(behind, str) else built.asked - 1 + behind
    prefill = session.prefill

    def wrote(prompts):
        out = prefill(prompts)
        session.state.draft.v[:, :, position, 0] = 1.0
        return out

    monkeypatch.setattr(session, "prefill", wrote)
    checks = tie_out.drafted_prompt_checks(built.routed, built.decode, built.calls, NEW, built.stream)
    route = "prompt-pass" if side == "routed" else "decode-step"
    assert not checks.ok and "drafter cache, prompt" in _failing(checks) and not set(_failing(checks)) & set(MODEL_LINES)
    assert f"the drafter's cache was WRITTEN behind the prompt, at position {position} on route {route}    FAIL" in _line(checks, "drafter cache, prompt")


#: name -> (what a state hands the comparison in place of what its layers stand on, the first layer that leaves something out of,
#: whether the line also fails where BOTH sides hand that)
STATES_NOT_HANDED_OVER = {
    "no layer": (lambda layers: [], 0, True),
    "layers of no tensor": (lambda layers: [() for _ in layers], 0, True),
    "the last layer left out": (lambda layers: layers[:-1], 2, True),
    # handed alike by both sides this is a layer of one tensor, and the comparison holds what it is handed
    "one tensor of the two of a layer": (lambda layers: [layers[0], layers[1][:1], *layers[2:]], 1, False),
}


@pytest.mark.parametrize("left_out", list(STATES_NOT_HANDED_OVER))
def test_a_state_one_side_does_not_hand_over_fails_the_line_of_the_model_state(three_cases, monkeypatch, left_out):
    """The line ``model state`` holds what every layer stands on behind the prompt, tensor against tensor.  A layer, or a
    tensor of a layer, that one side does not hand the comparison is held to nothing: the line fails by the name of
    the first such layer, on either side -- and so does a layer of the model of which neither side hands a tensor.
    The plant is in what the comparison is handed, not in what the sessions ran: every other line holds."""
    from model_samples import tie_out

    built = three_cases[ONE_PASS]
    handed, first, on_both = STATES_NOT_HANDED_OVER[left_out]

    def plant(session, planted):
        fresh = session._fresh_state

        def state_of_the_run():
            state = fresh()
            standing = state.standing
            state.standing = lambda: handed(standing())
            return state

        planted.setattr(session, "_fresh_state", state_of_the_run)

    for sessions in [(built.routed,), (built.decode,), *([(built.routed, built.decode)] if on_both else [])]:
        with monkeypatch.context() as planted:
            for session in sessions:
                plant(session, planted)
            checks = tie_out.drafted_prompt_checks(built.routed, built.decode, built.calls, NEW, built.stream)
        for session in sessions:
            session.reset()  # a state of the session's own again
        assert not checks.ok and _failing(checks) == ["model state"], (left_out, len(sessions), checks.lines)
        assert f"are not of one shape at layer {first}    FAIL" in _line(checks, "model state"), (left_out, len(sessions), checks.lines)


# ---------------------------------------------------------------------- what the route refuses, and what it serves
def test_what_the_route_refuses_of_a_session_with_draft_tokens_where_it_is_built():
    """A session with draft tokens and a drafter is built on the route.  Still refused where the session is built, each by
    name: draft tokens without a drafter (the caller's drafted tokens are not fed behind passes), a session of several
    tokens per sequence that has no draft tokens, a drafter at several sequences, a drafter without draft tokens."""
    from model_samples import Session, TextIO, loop
    from model_samples.qwen_dense import QwenDenseDrafter

    model = _model()
    text = TextIO.synthetic(model.geometry.vocab)
    common = dict(stack="reference", device="cpu", capacity=80, prefill=ROUTE)
    served = Session(model, text, draft_tokens=3, drafter=QwenDenseDrafter.seeded(model), **common)
    assert (served.prefill_route, served.tokens, served.pass_chunk) == (ROUTE, 4, 8192)
    refused = {
        "draft tokens without a drafter": (
            dict(draft_tokens=3),
            loop.RouteRefused,
            r"route prompt-pass feeds the prompt of a session with draft tokens where the session has a drafter \(drafter=\).*"
            "a session whose caller drafts feeds its prompt on route decode-step",
        ),
        "several tokens per sequence": (dict(tokens=4), loop.RouteRefused, "a session of 4 tokens per sequence feeds no prompt"),
        "a drafter at several sequences": (
            dict(sequences=2, draft_tokens=3, drafter=QwenDenseDrafter.seeded(model)),
            ValueError,
            "a session with a drafter serves one sequence: one request, as the drafter rows are for; got sequences=2",
        ),
        "a drafter without draft tokens": (dict(drafter=QwenDenseDrafter.seeded(model)), ValueError, "drafter= needs draft_tokens="),
    }
    for what, (more, error, sentence) in refused.items():
        with pytest.raises(error, match=sentence):
            Session(model, text, **common, **more)
    assert issubclass(loop.RouteRefused, ValueError)


def _routed(model=None, **more):
    """A session with a drafter on the route, not yet planned."""
    from model_samples import Session, TextIO
    from model_samples.qwen_dense import QwenDenseDrafter

    model = _model() if model is None else model
    common = dict(sequences=1, stack="reference", device="cpu", capacity=100, prefill=ROUTE, draft_tokens=3)
    return Session(model, TextIO.synthetic(model.geometry.vocab), drafter=QwenDenseDrafter.seeded(model), **{**common, **more})


def _on_the_route(drafted):
    """A session on the route whose full chunk is 64 tokens, not yet planned: with a drafter, or without one."""
    from model_samples import Session, TextIO

    if drafted:
        return _routed(pass_rows=64)
    model = _model()
    return Session(model, TextIO.synthetic(model.geometry.vocab), sequences=1, stack="reference", device="cpu", capacity=100, prefill=ROUTE, pass_rows=64)


def test_the_route_serves_a_session_with_a_drafter_whose_pass_runs_a_kernel_row():
    """The pass of a session with a drafter runs on the rows of its table, as the pass of a session without one does: a row
    whose band against the reference is not ``same`` -- here the recurrence of a linear-attention layer on a stand-in
    for the public operation, selected by its key -- is the row of the full chunk's plan where the plans are resolved.
    The drafter's call behind that pass keeps its chains, and so do the plans no override named.  A name no table
    holds is refused with the blocks of the three tables."""
    from model_samples import loop

    assert _routed().resolve() is not None
    with _the_operation_is(_recurrence()):
        session = _routed(overrides={BLOCK: KEY})
        assert session.resolve() is not None
        with pytest.raises(
            ValueError, match=r"--provider no\.block=\.\.\.: no such block; .*; blocks of the drafter: .*; blocks of a prompt pass alone: .*" + re.escape(BLOCK)
        ):
            _routed(overrides={"no.block": KEY}).resolve()
    plan = session.pass_plans[session.pass_chunk]
    assert session.pass_chunk == 8192 and loop.off_reference(plan) == [BLOCK] and (plan.rows[BLOCK].key, plan.rows[BLOCK].band) == (KEY, "gdn_prompt_op")
    assert not loop.off_reference(session.write_plans[8191]), "the drafter's call behind that pass: reference chains alone"
    assert not loop.off_reference(session.prefill_plan) and not loop.off_reference(session.draft_plan), "an override of a pass names no other plan"


def test_the_route_serves_a_session_with_a_drafter_whose_decode_step_and_whose_drafter_run_provider_rows(monkeypatch):
    """The decode step of a part of one token and the drafter's passes run on the rows of their tables on the route, as on
    route ``decode-step``.  Provider rows in the prompt's decode step -- stand-ins that run the reference's arithmetic
    with a band of their own -- are resolved; so is a kernel row in the drafter's passes -- the gate on a stand-in for
    its entry, on the stated facts of the class the row names --, and it is the row the same session resolves on
    route ``decode-step``.  The drafter's call behind a pass keeps its chains in both.  (What each then runs, and at
    which rows: ``test_model_samples_prompt_draft_checks.py``.)"""
    from dataclasses import replace

    import cudnn

    from model_samples import Session, TextIO, blocks, loop
    from model_samples.providers import fe
    from model_samples.weights import quantize_fp8_per_row

    # provider rows in the decode step of a part of one token
    session = _routed()
    donor = Session(session.model, TextIO.synthetic(272), sequences=1, stack="reference", device="cpu", capacity=100)
    _on_provider_rows(donor)
    session.prefill_plan = donor.plan
    assert session.resolve() is not None and session.prefill_plan is donor.plan and loop.off_reference(session.prefill_plan)
    assert not loop.off_reference(session.write_plans[8191])

    # a kernel row in the drafter's passes: the gate on a stand-in for its entry, on the stated facts of the class the row names
    class Gate:
        def __init__(self, device, width, *, pdl=None, pdl_release=None):
            self.width = width

        def compile(self, rows=None):
            pass

        def __call__(self, attn, gate, codes=None, scales=None):
            q = quantize_fp8_per_row((attn.double() * torch.sigmoid(gate.double())).float().to(torch.bfloat16))
            codes.view(torch.uint8).copy_(q.codes)
            scales.view(-1).copy_(q.scale)
            return codes, scales

    monkeypatch.setattr(cudnn, "AttentionGateRowQuantDecode", Gate, raising=False)
    monkeypatch.setattr(fe, "_ENTRIES", {})
    monkeypatch.setattr(fe.EntryBlock, "first_use_devices", ("cpu",))
    resolve = Session._resolve

    def one_kernel_row(self, tokens, model=None, overrides=None, stack=None, **more):
        if model is None or model is not self.drafter:
            return resolve(self, tokens, model, overrides, stack, **more)
        table = dict(self.drafter.provider_table)
        kernel, *chains = table["draft.gate_quantize"]
        table["draft.gate_quantize"] = [replace(kernel, widths=()), *chains]
        options = {"device": "cpu", "reference_precision": self.reference_precision}
        facts = blocks.DeviceFacts((10, 0), "stated device", 148)
        return blocks.plan(table, self.drafter.regimes, facts, self.sequences, tokens, stack or "fe-entries", overrides, model=self.drafter, options=options)

    monkeypatch.setattr(Session, "_resolve", one_kernel_row)
    session, on_steps = _routed(), _routed(prefill="decode-step")
    assert session.resolve() is not None and on_steps.resolve() is not None
    for plan, other in ((session.draft_plan, on_steps.draft_plan), (session.draft_first_plan, on_steps.draft_first_plan)):
        assert loop.off_reference(plan) == ["draft.gate_quantize"] and plan.rows["draft.gate_quantize"].key == other.rows["draft.gate_quantize"].key
    assert not loop.off_reference(session.write_plans[8191]), "the drafter's call behind a pass: reference chains alone"


def test_the_route_serves_a_session_with_a_drafter_by_its_plans_whatever_its_stack_is_called():
    """What the route holds to chains is read from the plans of the drafter's call, not from the name of the stack: a
    session whose every plan is reference chains is served under another stack's name too."""
    session = _routed()
    session.resolve()
    session.stack = "native"  # the name alone: the plans stay the chains they were resolved to
    session._route_held()  # no RouteRefused


def test_the_route_serves_a_part_whose_pass_runs_a_kernel_row():
    """The plan of a part of another size than the full chunk is resolved where the prompt is fed.  Where it has a row that
    is not a reference chain -- here a stand-in for the public operation at a part of six tokens, while the full chunk
    keeps its chain -- the part is fed on that row: the operation is called once a linear-attention layer, at the
    part's shape; the drafter's call behind the part runs on its chains; the prompt stands as it was fed."""
    from model_samples import loop

    session = _routed(pass_rows=64)
    session.load()
    resolve = session._resolve

    def a_kernel_row_at_six_tokens(tokens, model=None, overrides=None, stack=None, **more):
        if model is session.pass_model and tokens == 6:
            return resolve(tokens, model, {**(overrides or {}), BLOCK: KEY}, stack, **more)
        return resolve(tokens, model, overrides, stack, **more)

    session._resolve = a_kernel_row_at_six_tokens
    prompt = torch.randint(0, 272, (70,), generator=torch.Generator().manual_seed(7))
    calls = []
    with _the_operation_is(_recurrence(calls)):
        assert session.read(session.prefill([prompt]))
    plan, record = session.pass_plans[6], session.prompt_record
    assert loop.off_reference(plan) == [BLOCK] and plan.rows[BLOCK].key == KEY and not loop.off_reference(session.pass_plans[64])
    assert [tuple(call["q"].shape) for call in calls] == [(6, 1, 8)] * 2, "one call a linear-attention layer, at the part's shape"
    assert session.state.position == 70 and record.parts == [(0, 64), (64, 6)]
    assert list(session.write_plans) == [63, 5] and not any(loop.off_reference(call) for call in session.write_plans.values())


def test_the_memory_sentence_of_a_session_with_a_drafter_on_the_route_counts_the_rows_a_pass_hands_over(monkeypatch):
    """A pass of a session with a drafter hands over the final-norm rows of all its rows, and the session holds them to the
    end of the drafter's call behind the pass.  The memory sentence counts them for the largest pass the session can
    feed -- a full chunk, or as many tokens as it has positions --: the family's arithmetic, two bytes a row and
    column, 83,886,080 bytes (80 MiB) for the pass of 8,192 rows at the published width.  Through the sentence, on
    stated facts of a GPU and at the published widths: a session with a drafter on the route needs, beyond the same
    session on decode steps, the record of its parts, the working memory of one pass and those rows; a session
    without a drafter on the route counts none.  And the tensor a pass hands over is that many bytes at the tiny
    widths, read by the drafter's call without a copy."""
    from model_samples import Session, TextIO, blocks, loop
    from model_samples.qwen_dense import QwenDense, QwenDenseDrafter

    full = QwenDense()
    g = full.geometry
    assert full.pass_rows_bytes(1, 8192) == 2 * 8192 * 5120 == 83_886_080 == 80 << 20, "the largest pass at the published width: 80 MiB"
    assert full.pass_rows_bytes(4, 256) == full.pass_rows_bytes(1, 1024) == 2 * 1024 * g.hidden and full.pass_rows_bytes(1, 2) == 4 * g.hidden

    monkeypatch.setattr(blocks.DeviceFacts, "probe", classmethod(lambda cls, device: cls((10, 0), "stated device", 148, 0, 200 << 30)))
    text = TextIO.synthetic(g.vocab)
    needs, sessions = {}, {}
    for capacity in (8192 + 64, 600):
        for route in loop.PREFILL_ROUTES:
            for drafted in (True, False):
                asked = []
                monkeypatch.setattr(blocks.Plan, "memory", lambda self, need, *more, asked=asked: asked.append(need) or "sentence")
                more = dict(draft_tokens=5, drafter=QwenDenseDrafter.seeded(full, rows=65536)) if drafted else {}
                session = Session(full, text, sequences=1, stack="reference", device="cuda:0", capacity=capacity, prefill=route, **more)
                assert session.plan_table().splitlines()[-1].strip() == "sentence"
                needs[capacity, route, drafted], sessions[capacity, route, drafted] = asked[0], session
    for capacity, tokens in ((8192 + 64, 8192), (600, 600)):  # the largest pass the session can feed: a full chunk, or its positions
        routed, plain = sessions[capacity, ROUTE, True], sessions[capacity, ROUTE, False]
        rows = 2 * tokens * 5120
        assert (routed.pass_chunk, routed._pass_rows_bytes(), plain._pass_rows_bytes()) == (8192, rows, 0)
        assert sessions[capacity, "decode-step", True]._pass_rows_bytes() == 0 == sessions[capacity, "decode-step", True]._pass_bytes()
        record = full.prompt_record_bytes(1, routed.prompt_record_rows())
        assert needs[capacity, ROUTE, True] - needs[capacity, "decode-step", True] == routed._pass_bytes() == record + full.pass_bytes(1, tokens) + rows
        assert needs[capacity, ROUTE, False] - needs[capacity, "decode-step", False] == plain._pass_bytes() == record + full.pass_bytes(1, tokens)
    assert sessions[8192 + 64, ROUTE, True]._pass_rows_bytes() == 83_886_080

    # the tensor that is handed over, at the tiny widths: the final-norm rows of every row of the pass, bf16, which the call reads in place
    session = _routed(pass_rows=64)
    session.load()
    handed, write, of_drafter = [], session._write, session.drafter.write

    def a_write(normed, ids, position, tokens):
        handed.append((normed, tokens))
        return write(normed, ids, position, tokens)

    def the_call(call, weights, cache, hidden, ids, position):
        handed.append(hidden)
        return of_drafter(call, weights, cache, hidden, ids, position)

    session._write, session.drafter.write = a_write, the_call
    session.prefill([torch.randint(0, 272, (70,), generator=torch.Generator().manual_seed(7))])
    assert [entry[1] for entry in handed[::2]] == [64, 6]
    for (normed, tokens), hidden in zip(handed[::2], handed[1::2]):
        assert normed.dtype == torch.bfloat16 and tuple(normed.shape) == (tokens, 64) and tuple(hidden.shape) == (tokens - 1, 64)
        assert normed.numel() * normed.element_size() == session.model.pass_rows_bytes(1, tokens) == 2 * tokens * 64
        assert hidden.data_ptr() == normed.data_ptr(), "the rows of the call are a view of the rows the pass handed over: no second buffer"
    assert session._pass_rows_bytes() == session.model.pass_rows_bytes(1, 64) == 2 * 64 * 64


def test_the_route_refuses_a_drafters_call_behind_a_pass_whose_plan_has_a_row_off_its_chain():
    """The plan of the drafter's call behind a pass is the one plan of such a session that the route holds to reference chains:
    it writes the drafter's cache, and no band is declared for that cache.  A row of it whose band against the
    reference is not ``same`` is a ``RouteRefused`` that names the block, the call by the tokens of its pass, and the
    row, and says what lifts it -- where the plans are resolved for the call behind a full chunk, and in front of the first
    block call of ``prefill`` for a part of another size, where nothing ran and the session kept nothing of the
    call.  The table of the call has no such row: here one stands in it under the chain's own key."""
    from dataclasses import replace

    from model_samples import loop

    session = _routed(pass_rows=64)
    table = dict(session.write_model.provider_table)
    (chain,) = table["draft.projection"]
    session.write_model.provider_table = {**table, "draft.projection": [replace(chain, band="bf16_rounding_row", fallback="")]}
    with pytest.raises(loop.RouteRefused) as error:
        session.resolve()
    assert str(error.value) == (
        "route prompt-pass writes the drafter's cache behind a prompt pass on reference chains, and no band is declared for that cache: draft.projection "
        "of the drafter's call behind a prompt pass of 64 tokens per sequence is served by torch_ref.linear, which is none.  The route takes a kernel "
        "row of that call once a band is declared for the cache it writes; until then such a session feeds its prompt on route decode-step"
    )

    # a row for calls of up to 8 rows: the session resolves and loads, and the part of 6 tokens is refused where it is fed
    session = _routed(pass_rows=64)
    few = replace(chain, band="bf16_rounding_row", fallback="", rows=(1, 8), serves="rows 1-8")
    session.write_model.provider_table = {**table, "draft.projection": [few, chain]}
    session.load()
    prompt = torch.randint(0, 272, (70,), generator=torch.Generator().manual_seed(7))
    calls = session._calls
    with pytest.raises(
        loop.RouteRefused, match="draft.projection of the drafter's call behind a prompt pass of 6 tokens per sequence is served by torch_ref.linear"
    ):
        session.prefill([prompt])
    record = session.prompt_record
    assert session._calls == calls and session.state.position == 0 and not session.state.draft.k.any()
    assert record.prompt is None and record.calls == [] and record.parts == [] and list(session.write_plans) == [63]
    assert session.read(session.prefill([prompt[:64]])), "a prompt of whole chunks is fed: the plan of its call is reference chains"
    assert session.state.position == 64 and record.parts == [(0, 64)]
    assert type(session.write_model).provider_table == table and table["draft.projection"] == [chain], "the family's table is as it was"


def test_a_session_whose_route_is_refused_holds_no_plan_of_the_drafters_call_behind_a_pass():
    """A lookup of the plan of the drafter's call behind a pass is no way around the route's refusal.  Where the plan of
    the call behind a full chunk has a row off its chain, ``resolve`` is a ``RouteRefused`` and the session holds no
    plan of the call: every later lookup -- of that size, twice, and of a part's -- is the same refusal by name,
    and so is asking for the plans of the call the session resolved.  A row off its chain in another plan of the
    prompt -- here in the pass of a full chunk -- is no refusal of the route, which asks the plan of the call alone:
    ``resolve`` returns, and the plan of the call is kept with the plan of the pass and handed out by every lookup."""
    from dataclasses import replace

    from model_samples import loop

    session = _routed(pass_rows=64)
    table = dict(session.write_model.provider_table)
    (chain,) = table["draft.projection"]
    session.write_model.provider_table = {**table, "draft.projection": [replace(chain, band="bf16_rounding_row", fallback="")]}
    with pytest.raises(loop.RouteRefused) as refused:
        session.resolve()
    said = str(refused.value)
    assert "draft.projection of the drafter's call behind a prompt pass of 64 tokens per sequence is served by torch_ref.linear" in said
    assert session.write_plans == {}
    for rows in (63, 63, 5):
        with pytest.raises(loop.RouteRefused) as again:
            session.write_plan(rows)
        assert str(again.value) == said and session.write_plans == {}, f"a lookup at {rows} rows behind the refusal"
    with pytest.raises(loop.RouteRefused) as again:
        session._write_kinds()
    assert str(again.value) == said and session.write_plans == {}
    assert type(session.write_model).provider_table == table, "the family's table is as it was"

    # a row off its chain in the pass of a full chunk, the call's own plan on its chains: the route holds, and both plans are kept
    session = _routed(pass_rows=64)
    of_pass = dict(session.pass_model.provider_table)
    norm = of_pass["add_norm_quantize"][-1]  # the block's chain: its last row, below the kernel rows a class and a stack have for the block
    assert norm.key == "torch_ref.add_norm_quantize" and norm.band == "same", "the row this case takes off its chain is the chain's"
    session.pass_model.provider_table = {**of_pass, "add_norm_quantize": [replace(norm, band="bf16_rounding_row", fallback="")]}
    assert session.resolve() is not None and list(session.pass_plans) == [64] and list(session.write_plans) == [63]
    assert loop.off_reference(session.pass_plans[64]) and not loop.off_reference(session.write_plans[63])
    kept = session.write_plans[63]
    for rows in (63, 63):
        assert session.write_plan(rows) is kept and list(session.write_plans) == [63], f"a lookup at {rows} rows behind the route's check"
    assert type(session.pass_model).provider_table == of_pass, "the family's table is as it was"


def test_a_plan_of_the_drafters_call_behind_a_pass_is_kept_once_it_made_its_first_use():
    """The plan of the drafter's call behind a part of another size than the full chunk is kept once it was asked and has
    made its first use.  Where a block of it declines its first use -- a stand-in for an entry that declines what
    its adapter built -- the lookup raises and the session holds the full chunk's plan alone; the next lookup of
    that size resolves the plan again and raises again, so no plan is handed out that has not made its first use.
    A plan of that size with a row off its chain is refused at every lookup alike.  With nothing declining, the
    size is planned once, makes its first use and is the plan of every later lookup."""
    from dataclasses import replace

    from model_samples import loop

    session = _routed(pass_rows=64)
    resolve, asked, seen = session._resolve, [], []

    def a_part_declines(tokens, model=None, overrides=None, *rest, **more):
        if model is not session.write_model or tokens != 5:
            return resolve(tokens, model, overrides, *rest, **more)
        asked.append(tokens)
        with _a_block_declines_its_first_use(seen):
            return resolve(tokens, model, overrides, *rest, **more)

    session._resolve = a_part_declines
    session.load()
    full = session.write_plans[63]
    for lookups in (1, 2):
        with pytest.raises(ValueError, match="the stand-in entry declines its first use at 1 x 5 rows"):
            session.write_plan(5)
        assert list(session.write_plans) == [63] and asked == [5] * lookups and seen == [(1, 5)] * lookups, "resolved again, asked again, not kept"
    session._resolve = resolve
    part = session.write_plan(5)
    again = session.write_plan(5)
    assert part.first_used and again is part and list(session.write_plans) == [63, 5] and session.write_plans[63] is full

    # a row off its chain at the rows of a part: refused at every lookup, and nothing of that size is kept
    session = _routed(pass_rows=64)
    table = dict(session.write_model.provider_table)
    (chain,) = table["draft.projection"]
    few = replace(chain, band="bf16_rounding_row", fallback="", rows=(1, 8), serves="rows 1-8")
    session.write_model.provider_table = {**table, "draft.projection": [few, chain]}
    session.load()
    for _ in range(2):
        with pytest.raises(
            loop.RouteRefused, match="draft.projection of the drafter's call behind a prompt pass of 6 tokens per sequence is served by torch_ref.linear"
        ):
            session.write_plan(5)
        assert list(session.write_plans) == [63]
    served = session.write_plan(20)
    assert served.first_used and list(session.write_plans) == [63, 20], "a size the row does not serve is planned on the chain"


def test_a_session_whose_route_is_refused_holds_no_plan_of_a_prompt_pass():
    """The same on the pass's side.  Where the route is refused -- the plan of the drafter's call behind a full chunk has
    a row off its chain -- ``resolve`` is a ``RouteRefused`` and the session holds no plan of a pass, though the plan
    of the pass is reference chains itself: every later lookup -- of the full chunk's size, twice, and of a part's
    -- is the same refusal by name, and so is a lookup of the plan of the drafter's call.  Of a session with a
    drafter, a plan of a pass is kept once the route holds.  A row off its chain in the plan of the pass itself is no
    refusal of the route, which asks the plan of the call alone: ``resolve`` returns and keeps that plan, and every
    lookup of the full chunk's size hands out a plan with that row."""
    from dataclasses import replace

    from model_samples import loop

    # the call of the drafter refused, the pass's own plan on its chains: no plan of a pass is kept in front of the route's checks
    session = _routed(pass_rows=64)
    table = dict(session.write_model.provider_table)
    (chain,) = table["draft.projection"]
    session.write_model.provider_table = {**table, "draft.projection": [replace(chain, band="bf16_rounding_row", fallback="")]}
    with pytest.raises(
        loop.RouteRefused, match="draft.projection of the drafter's call behind a prompt pass of 64 tokens per sequence is served by "
    ) as refused:
        session.resolve()
    said = str(refused.value)
    assert session.pass_plans == {} and session.write_plans == {}
    for tokens in (64, 64, 6):
        with pytest.raises(loop.RouteRefused) as again:
            session.pass_plan(tokens)
        assert str(again.value) == said and session.pass_plans == {}, f"a lookup at {tokens} tokens behind the refusal"
    with pytest.raises(loop.RouteRefused) as again:
        session.write_plan(63)
    assert str(again.value) == said and session.pass_plans == {} and session.write_plans == {}
    assert type(session.write_model).provider_table == table, "the family's table is as it was"

    # a row off its chain in the pass of a full chunk: the route asks nothing of it, and the plan is kept where the plans are resolved
    session = _routed(pass_rows=64)
    of_pass = dict(session.pass_model.provider_table)
    norm = of_pass["add_norm_quantize"][-1]  # the block's chain: its last row, below the kernel rows a class and a stack have for the block
    assert norm.key == "torch_ref.add_norm_quantize" and norm.band == "same", "the row this case takes off its chain is the chain's"
    session.pass_model.provider_table = {**of_pass, "add_norm_quantize": [replace(norm, band="bf16_rounding_row", fallback="")]}
    assert session.resolve() is not None and list(session.pass_plans) == [64] and list(session.write_plans) == [63]
    kept = session.pass_plans[64]
    assert loop.off_reference(kept) and not loop.off_reference(session.write_plans[63])
    for _ in range(2):
        assert session.pass_plan(64) is kept and list(session.pass_plans) == [64], "a lookup of the full chunk's size behind the route's check"
    assert type(session.pass_model).provider_table == of_pass, "the family's table is as it was"


@pytest.mark.parametrize("drafted", [True, False], ids=["a session with a drafter", "a session without one"])
def test_a_plan_of_a_prompt_pass_is_kept_once_it_made_its_first_use(drafted):
    """The plan of a pass of another size than the full chunk is kept once it was asked and has made its first use, in a
    session with a drafter and in one without.  Where a block of it declines its first use -- a stand-in for an
    entry that declines what its adapter built -- the lookup raises and the session holds the full chunk's plan
    alone; the next lookup of that size resolves the plan again and raises again, so no plan is handed out that has
    not made its first use.  With nothing declining, the size is planned once, makes its first use and is the plan
    of every later lookup, and a prompt of a full chunk and that part is fed."""
    session = _on_the_route(drafted)
    resolve, asked, seen = session._resolve, [], []

    def a_part_declines(tokens, model=None, overrides=None, *rest, **more):
        if model is not session.pass_model or tokens != 6:
            return resolve(tokens, model, overrides, *rest, **more)
        asked.append(tokens)
        with _a_block_declines_its_first_use(seen, key="torch_ref.add_norm_quantize"):
            return resolve(tokens, model, overrides, *rest, **more)

    session._resolve = a_part_declines
    session.load()
    full = session.pass_plans[64]
    for lookups in (1, 2):
        with pytest.raises(ValueError, match="the stand-in entry declines its first use at 1 x 6 rows"):
            session.pass_plan(6)
        assert list(session.pass_plans) == [64] and asked == [6] * lookups and seen == [(1, 6)] * lookups, "resolved again, asked again, not kept"
    session._resolve = resolve
    part = session.pass_plan(6)
    again = session.pass_plan(6)
    assert part.first_used and again is part and list(session.pass_plans) == [64, 6] and session.pass_plans[64] is full
    session.prefill([torch.randint(0, 272, (70,), generator=torch.Generator().manual_seed(7))])
    assert session.prompt_record.parts == [(0, 64), (64, 6)] and session.state.position == 70 and list(session.pass_plans) == [64, 6]


def _a_block_of_the_pass_is_watched(session, declines=False):
    """Every plan of a pass that ``session`` -- not yet planned -- resolves serves one block with a stand-in: one that records
    every first use and every compile it is asked for or, with ``declines``, one whose first use declines.  Handed
    back: ``built``, the plans of a pass the session resolved, in order; ``kept``, the plan of a full chunk the
    session held each time ``resolve`` returned; ``seen``, what the stand-in was asked for."""
    resolve, plans = session._resolve, session.resolve
    watch = SimpleNamespace(built=[], kept=[], seen=[])
    stand_in = _a_block_declines_its_first_use if declines else _a_block_compiles

    def a_plan(tokens, model=None, overrides=None, *rest, **more):
        if model is not session.pass_model:
            return resolve(tokens, model, overrides, *rest, **more)
        with stand_in(watch.seen, key="torch_ref.add_norm_quantize"):
            watch.built.append(resolve(tokens, model, overrides, *rest, **more))
        return watch.built[-1]

    def the_plans():
        plan = plans()
        watch.kept.append(session.pass_plans[session.pass_chunk])
        return plan

    session._resolve, session.resolve = a_plan, the_plans
    return watch


@pytest.mark.parametrize("drafted", [True, False], ids=["a session with a drafter", "a session without one"])
def test_a_lookup_of_the_full_chunks_plan_on_a_session_not_yet_planned_hands_back_the_plan_the_session_kept(drafted):
    """The plan of a pass of a full chunk is built once, also where a lookup of it is the first thing a session is asked.
    The lookup finds no plan, has the session's plans resolved, and hands back the plan ``resolve`` kept: it builds no
    second plan of that size and makes no first use.  The first use is made once, by the table and, in a session
    loaded without one, by the load: the table makes it behind the memory sentence, where a run that does not fit
    has built nothing.  Here a block of the pass is a stand-in that records every first use and every compile it
    is asked for."""
    for with_a_table in (True, False):
        session = _on_the_route(drafted)
        watch = _a_block_of_the_pass_is_watched(session)
        full = session.pass_plan(64)
        again = session.pass_plan(64)
        assert len(watch.built) == 1 and full is watch.built[0] and full is watch.kept[0], "built once: the lookup hands back the plan resolve kept"
        assert again is full and watch.seen == [] and not full.first_used and list(session.pass_plans) == [64], "no lookup makes a first use"
        if with_a_table:
            session.plan_table()
            assert watch.seen == [("first use", 1, 64)] and full.first_used, "the first use: the table's"
        session.load()
        assert watch.seen == [("first use", 1, 64), ("compile", 1, 64)] and full.first_used, "one first use: the load's where no table made it"
        behind = session.pass_plan(64)
        assert behind is full and len(watch.built) == 1 and all(plan is full for plan in watch.kept)


@pytest.mark.parametrize("drafted", [True, False], ids=["a session with a drafter", "a session without one"])
def test_a_declined_first_use_of_the_full_chunks_plan_is_raised_by_the_table_or_the_load_and_by_no_lookup(drafted):
    """A block of the pass of a full chunk declines its first use -- a stand-in for an entry that declines what its adapter
    built.  A lookup of that plan on a session not yet planned makes no first use, so it does not raise: it and the
    next lookup hand back the one plan the session keeps.  The decline is raised where the first use is made, by the
    table or by the load, at every call of either, and each asks one first use of the one plan.  A lookup that built
    a second plan and made its first use would raise the decline once and hand back, at the next lookup of the same
    size, the plan ``resolve`` kept, which made no first use."""
    for first_use_by in ("plan_table", "load"):
        session = _on_the_route(drafted)
        watch = _a_block_of_the_pass_is_watched(session, declines=True)
        full = session.pass_plan(64)
        again = session.pass_plan(64)
        assert again is full and full is watch.kept[0] and len(watch.built) == 1, "two lookups, one plan: the one resolve kept"
        assert watch.seen == [] and not full.first_used, "no lookup asked for a first use"
        for calls in (1, 2):
            with pytest.raises(ValueError, match="the stand-in entry declines its first use at 1 x 64 rows"):
                getattr(session, first_use_by)()
            behind = session.pass_plan(64)  # no first use is asked here: the count below is the table's or the load's alone
            assert watch.seen == [(1, 64)] * calls and len(watch.built) == 1 and not full.first_used, f"{first_use_by}: asked at every call, of the one plan"
            assert behind is full, "a lookup behind the decline hands back the one plan"


def test_the_route_serves_a_session_whose_drafters_cache_is_a_pool_of_pages():
    """Where a block of the drafter's passes asks for a cache in pages, the session on the route is built with that pool,
    as the same session on route ``decode-step`` is: the layout is not asked where the plans are resolved.  The
    pool has the position and slot rows of the two row counts of a step; the call behind a pass has the rows of a
    part and writes through the accessors of the cache, so the positions of the prompt but the last are written and
    none behind them.  A paged cache of the MODEL is its own plans' matter on either route, and both may be paged."""
    from model_samples.state import KvCache, PagedKvCache

    session = _routed()
    _paged_drafter_cache(session)
    session.load()
    cache = session.state.draft
    assert isinstance(cache, PagedKvCache) and (cache.page, cache.tokens, cache.table.tokens, cache.table.first_token().tokens) == (PAGE, 4, 4, 1)
    assert session._paged(drafter=True) == {"page": PAGE, "max_model_len": 100} and cache.table.blocks is not None
    assert isinstance(session.state.layers[1], KvCache) and session.cache_page() is None, "the model's state is its own plans'"
    prompt = torch.randint(0, 272, (70,), generator=torch.Generator().manual_seed(7))
    written = _calls_of_the_drafter(session)
    session.prefill([prompt])
    assert written == [(0, 69)] and session.state.position == 70
    keys = cache.keys(100, torch.bfloat16)
    assert bool(keys[:, :, :69].float().abs().sum(-1).ne(0).all()) and not keys[:, :, 69:].any(), "the prompt's positions but the last, across a page border"
    on_steps = _routed(prefill="decode-step")
    _paged_drafter_cache(on_steps)
    on_steps.load()
    assert isinstance(on_steps.state.draft, PagedKvCache)
    paged = _routed()
    _paged_model_cache(paged)
    paged.load()
    assert isinstance(paged.state.layers[1], PagedKvCache) and isinstance(paged.state.draft, KvCache)
    both = _routed()
    with _a_block_asks_for_a_page():
        both.resolve()
    both.load()
    assert isinstance(both.state.layers[1], PagedKvCache) and isinstance(both.state.draft, PagedKvCache)
    assert both.state.draft.pool is not both.state.layers[1].pool and both.state.draft.table is not both.state.table


# ---------------------------------------------------------------------- the comparison: what it refuses, what it reports
def test_what_the_comparison_refuses(three_cases):
    """Each refusal of ``tie_out.drafted_prompt_checks`` is a ``ValueError`` that names what is asked, in front of the first
    reset: the sessions stand where they stood."""
    from model_samples import Session, TextIO, tie_out
    from model_samples.qwen_dense import QwenDenseDrafter

    built = three_cases[ONE_PASS]
    routed, decode, plain, calls, stream = built.routed, built.decode, built.plain, built.calls, built.stream
    model = routed.model
    text = TextIO.synthetic(model.geometry.vocab)
    common = dict(sequences=1, stack="reference", device="cpu", capacity=built.asked + NEW + 3)
    other_load = Session(model, text, draft_tokens=3, drafter=QwenDenseDrafter.seeded(model), **common)
    other_load.load()
    two_drafts = Session(model, text, share=plain, draft_tokens=2, drafter=QwenDenseDrafter.seeded(model), **common)
    callers = Session(model, text, share=plain, draft_tokens=3, **common)
    short = Session(model, text, share=plain, draft_tokens=3, drafter=QwenDenseDrafter.seeded(model), **{**common, "capacity": built.asked + NEW + 1})
    few = Session(model, text, share=plain, draft_tokens=3, drafter=QwenDenseDrafter.seeded(model), record_steps=NEW - 2, **common)
    for session in (two_drafts, callers, short, few):
        session.load()
    for session in (routed, decode):
        session.prefill([built.prompt[:9]])
    refused = {
        "two sessions on route decode-step": ((decode, decode, calls, NEW), "compares a session on route prompt-pass with a session on route decode-step"),
        "two sessions on the route": ((routed, routed, calls, NEW), "compares a session on route prompt-pass with a session on route decode-step"),
        "a session whose caller drafts": (
            (routed, callers, calls, NEW),
            "draft_tokens=3 on route prompt-pass and draft_tokens=3 without a drafter on route decode-step",
        ),
        "two draft-token counts": ((routed, two_drafts, calls, NEW), "draft_tokens=3 on route prompt-pass and draft_tokens=2 on route decode-step"),
        "two loads": ((routed, other_load, calls, NEW), r"two sessions of the same sequences on one load \(share=\), both loaded"),
        "one new token": ((routed, decode, calls, 1), "new is the new tokens of each run, the prompt's first among them, from 2; got 1"),
        "a count that is no whole number": ((routed, decode, calls, True), "from 2; got True"),
        "a run past the capacity": (
            (routed, short, calls, NEW),
            f"up to position {built.asked + NEW + 1}; the session on route decode-step was built for {built.asked + NEW + 1} positions per sequence",
        ),
        "a record that keeps too few steps": (
            (routed, few, calls, NEW),
            rf"takes up to {NEW - 1} steps and the session on route decode-step keeps {NEW - 2} \(record_steps\)",
        ),
        "a stream too short for the schedule": ((routed, decode, calls, NEW, stream[:-1]), f"need a stream of {NEW + 2} tokens; this one has {NEW + 1}"),
    }
    for what, (arguments, sentence) in refused.items():
        with pytest.raises(ValueError, match=sentence):
            tie_out.drafted_prompt_checks(*arguments)
        assert routed.state.position == 9 and decode.state.position == 9, what
    routed.reset(fresh=True)
    decode.reset(fresh=True)


def _a_call_that_ends_at_the_rows_of_a_page(session, monkeypatch):
    """The call behind a pass is made over the rows of the first page of the part and no further: a buffer that ends below the
    rows of a larger pass.  A pass of up to a page is called for as it was."""
    write = session._write

    def cut(normed, ids, position, tokens):
        kept = min(tokens, PAGE)
        rows = normed.unflatten(0, (session.sequences, tokens))[:, :kept].reshape(-1, normed.shape[1])
        write(rows, ids.view(session.sequences, tokens)[:, :kept].reshape(-1), position, kept)

    monkeypatch.setattr(session, "_write", cut)


def _the_rows_a_pass_hands_on_are_zero(session, monkeypatch):
    """Every final-norm row a pass hands on is zero: the rows the drafter's call behind it is made on, and its last row, which
    the drafter's next pass reads from the state.  Wrong alike at every size of a pass."""
    prompt_pass = session.model.prompt_pass

    def wrong(call, weights, state, ids, tokens, every_row=False):
        out = prompt_pass(call, weights, state, ids, tokens, True)
        state.pass_hidden.zero_()
        return (out[0], out[1], torch.zeros_like(out[2])) if every_row else out[:2]

    monkeypatch.setattr(session.model, "prompt_pass", wrong)


def test_what_the_comparison_against_smaller_passes_sees_and_what_it_leaves_to_the_decode_steps(three_cases, monkeypatch):
    """A prompt of 70 tokens as one pass against passes of 64 rows, and the passes of 64 rows against decode steps, with one
    defect at a time in BOTH sessions on the route -- where a session's own code would have it.

    * A call of the drafter that ends below its rows: only the larger pass has rows beyond the cut, so the comparison
      against smaller passes fails the line of the drafter's cache (and the proposals and the cache at the end with
      it), and the comparison of the smaller passes against decode steps passes every line.
    * Zero rows in place of the final-norm rows in the call behind a pass: the last position of a smaller pass is
      written by the drafter's pass in front of the next part and not by the call, so the comparison against smaller
      passes fails the line too.
    * Zero rows wherever a pass hands its rows on, to the call and to the state: the two sizes agree on the wrong
      cache and every line of the comparison against smaller passes prints PASS -- the comparison against decode
      steps fails the last rows and the drafter's cache.

    A write over the last prompt position on the side of the smaller passes fails the line with the name of that
    side."""
    from model_samples import tie_out

    built = three_cases[TWO_PASSES]
    whole, smaller, arguments = _beside(built, None), built.routed, (built.calls, NEW, built.stream)
    of_the_drafter = ["drafter cache, prompt", "draft proposals", "drafter cache, end"]
    _all_pass(tie_out.drafted_prompt_checks(whole, smaller, *arguments))
    with monkeypatch.context() as planted:
        for session in (whole, smaller):
            _a_call_that_ends_at_the_rows_of_a_page(session, planted)
        sizes = tie_out.drafted_prompt_checks(whole, smaller, *arguments)
        steps = tie_out.drafted_prompt_checks(smaller, built.decode, *arguments)
    assert not sizes.ok and _failing(sizes) == of_the_drafter, sizes.lines
    _all_pass(steps)
    with monkeypatch.context() as planted:
        for session in (whole, smaller):
            _zero_rows(session, planted)
        sizes = tie_out.drafted_prompt_checks(whole, smaller, *arguments)
    assert not sizes.ok and _failing(sizes) == of_the_drafter, sizes.lines
    with monkeypatch.context() as planted:
        _the_rows_a_pass_hands_on_are_zero(whole, planted)  # the model of both sessions
        sizes = tie_out.drafted_prompt_checks(whole, smaller, *arguments)
        steps = tie_out.drafted_prompt_checks(smaller, built.decode, *arguments)
    _all_pass(sizes)
    assert not steps.ok and _failing(steps) == ["last rows", *of_the_drafter], steps.lines
    with monkeypatch.context() as planted:
        _a_write_over_the_last_position(smaller, planted)
        sizes = tie_out.drafted_prompt_checks(whole, smaller, *arguments)
    assert not sizes.ok and _failing(sizes) == ["drafter cache, prompt"], sizes.lines
    assert "WRITTEN behind the prompt, at position 69 on route prompt-pass in smaller passes    FAIL" in _line(sizes, "drafter cache, prompt")


def test_what_the_comparison_refuses_of_a_second_session_on_the_route(three_cases):
    """With a session on the route on its other side the comparison holds larger passes to SMALLER ones.  Refused, each a
    ``ValueError`` that names what is asked, in front of the first reset: a second session whose passes are larger, or
    of the same rows; a prompt the route's rule cuts into the same parts for both, where a pass would be held to
    itself; and, with the name of the side, two draft-token counts, a run past the capacity, a record that keeps too
    few steps."""
    from model_samples import Session, TextIO, tie_out
    from model_samples.qwen_dense import QwenDenseDrafter

    built = three_cases[TWO_PASSES]
    smaller, plain, calls = built.routed, built.plain, built.calls
    whole, alike = _beside(built, None), _beside(built, 64)
    model = smaller.model
    text = TextIO.synthetic(model.geometry.vocab)
    common = dict(sequences=1, stack="reference", device="cpu", capacity=built.asked + NEW + 3, prefill=ROUTE, pass_rows=64)
    two_drafts = Session(model, text, share=plain, draft_tokens=2, drafter=QwenDenseDrafter.seeded(model), **common)
    short = Session(model, text, share=plain, draft_tokens=3, drafter=QwenDenseDrafter.seeded(model), **{**common, "capacity": built.asked + NEW + 1})
    few = Session(model, text, share=plain, draft_tokens=3, drafter=QwenDenseDrafter.seeded(model), record_steps=NEW - 2, **common)
    for session in (two_drafts, short, few):
        session.load()
    for session in (whole, smaller):
        session.prefill([built.prompt[:9]])
    not_smaller = r"or with one on route prompt-pass that feeds SMALLER passes \(build that one with a smaller pass_rows=\)"
    refused = {
        "a second session whose passes are larger": ((smaller, whole, calls, NEW), not_smaller),
        "a second session of the same rows": ((smaller, alike, calls, NEW), not_smaller),
        "a prompt both feed in the same parts": (
            (whole, smaller, [[built.prompt[:60]]], NEW),
            "a prompt of 60 tokens is fed as 60 tokens by both sessions, so a pass would be held to itself",
        ),
        "two draft-token counts": (
            (whole, two_drafts, calls, NEW),
            "draft_tokens=3 on route prompt-pass and draft_tokens=2 on route prompt-pass in smaller passes",
        ),
        "a run past the capacity": (
            (whole, short, calls, NEW),
            f"the session on route prompt-pass in smaller passes was built for {built.asked + NEW + 1} positions per sequence",
        ),
        "a record that keeps too few steps": (
            (whole, few, calls, NEW),
            rf"the session on route prompt-pass in smaller passes keeps {NEW - 2} \(record_steps\)",
        ),
    }
    for what, (arguments, sentence) in refused.items():
        with pytest.raises(ValueError, match=sentence):
            tie_out.drafted_prompt_checks(*arguments)
        assert whole.state.position == 9 and smaller.state.position == 9, what
    whole.reset(fresh=True)
    smaller.reset(fresh=True)


def test_the_lines_of_the_comparison_are_reported_where_a_side_ran_a_kernel_row(monkeypatch):
    """What the comparison gates byte for byte is read from the plans the two sessions resolved.  With the decode step of the
    prompt of the session on route ``decode-step`` on provider rows -- stand-ins that run the reference's arithmetic
    under another type, with a band of their own -- every line but the integer lines is REPORTED with the block and
    never prints PASS, though the bytes are equal; ``judged`` counts the two integer lines.  A defect of the routed
    side is then reported as a difference and fails nothing -- but a write behind the prompt, which fails on every
    stack."""
    from model_samples import Session, TextIO, tie_out

    kinds, pieces, drafted, pass_rows, _ = CASES[TWO_PASSES]

    def on_provider_rows(decode, routed):
        donor = Session(decode.model, TextIO.synthetic(272), sequences=1, stack="reference", device="cpu", capacity=decode.capacity)
        _on_provider_rows(donor)
        decode.prefill_plan = donor.plan

    built = _sessions(kinds, pieces, drafted, pass_rows, prepare=on_provider_rows)
    assert built.decode.step_kernels() and not built.routed.step_kernels()
    checks = tie_out.drafted_prompt_checks(built.routed, built.decode, built.calls, NEW, built.stream)
    said = _verdicts(checks)
    assert checks.ok and checks.judged == 2 and said["parts"] == said["position"] == "PASS"
    assert all(verdict == "REPORTED" for name, verdict in said.items() if name not in ("parts", "position")), checks.lines
    reason = "of the prompt's decode step of the session on route decode-step is not a reference chain)    REPORTED"
    for name in ("model state", "last rows", "first new token", "drafter cache, end"):
        assert "byte-identical" in _line(checks, name) and _line(checks, name).endswith(reason), _line(checks, name)
    cache = _line(checks, "drafter cache, prompt")
    assert "byte-identical (not gated: " in cache and cache.endswith("; every position from 69 on holds the zeros of a reset cache    REPORTED")
    for name in (*STEP_LINES, "draft proposals", "acceptance"):
        assert _line(checks, name).endswith(reason), _line(checks, name)
    with monkeypatch.context() as planted:
        _no_call_behind_a_pass(built.routed, planted)
        wrong = tie_out.drafted_prompt_checks(built.routed, built.decode, built.calls, NEW, built.stream)
    assert wrong.ok and "differ at a key (not gated: " in _line(wrong, "drafter cache, prompt") and _verdicts(wrong)["drafter cache, prompt"] == "REPORTED"
    with monkeypatch.context() as planted:
        _a_write_over_the_last_position(built.routed, planted)
        wrong = tie_out.drafted_prompt_checks(built.routed, built.decode, built.calls, NEW, built.stream)
    assert (
        not wrong.ok
        and _failing(wrong) == ["drafter cache, prompt"]
        and "WRITTEN behind the prompt, at position 69 on route prompt-pass" in "\n".join(wrong.lines)
    )
