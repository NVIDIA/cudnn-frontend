# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-only tests of a RUN with draft tokens whose prompt is fed in prompt passes (``samples/models``): the program's
``--prompt-route prompt-pass --draft-tokens N`` and what such a run holds in its own verdict.

``test_model_samples_prompt_drafts.py`` holds the session: what it calls for a prompt, and the comparison of the two
routes.  Here is what stands on it:

* the checks of a run on a session that fed its prompt in passes: every line of ``tie_out.speculative_checks`` -- both
  replays feed the prompt again by the route, in the parts the run recorded, and the drafter's passes are written out
  a second time at the launch shapes of the route --, over prompts in one pass, in several parts, with a part of one
  token at the end, at the start and in the middle, in several calls, and on a pool of pages of the drafter;
  ``tie_out.run_checks`` on the same runs; a check that feeds the prompt of such a run through decode steps fails by
  name, on the line that holds the run's own record; a pair of sessions on two routes is refused;
* the two checks of the route with draft tokens: the pass check (``tie_out.pass_checks``), whose decode steps are those
  of a session with the run's draft tokens, and the draft check (``tie_out.draft_pass_checks``), the draft tokens
  behind the passes against draft tokens behind decode steps of the run's own stack -- what it gates, what it bounds,
  what it reports where a block is off its chain, what it refuses; a run whose drafter is not called behind a pass
  fails both checks by name;
* what the route serves of a session with a drafter that it refused before, each on a stand-in for a kernel row: a kernel
  row of a pass, which the checks of the run judge in its band; the row a pass takes by default -- that of a session
  without draft tokens, row for row at the published widths --, on which a run is held with its gate values and
  every entry is handed what it is handed on a state of one token per sequence; the decode step of a part of one
  token on the rows of the prompt's decode step; a kernel row of the drafter's passes, called at the two row counts
  of a step and at no other -- and what a pass is handed on a state of several tokens per sequence: the rows of its
  plan and the operands of every block call are those of a state of one token per sequence, the stride of the
  history view apart;
* the program: the flag with draft tokens, its lines, its two checks in the verdict, the route's refusal as one error
  line, a planted defect that fails the verdict, the traced pass, the performance mode on the route and the line
  behind the load.

No GPU, no weights on disk, no profiler."""

import dataclasses
import importlib
import json
import re
import sys
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("cudnn")

# the helpers of the modules beside this one (the directory of a test module is on ``sys.path`` while it is collected): the cases and
# the sessions of the comparison of the two routes, the stand-in for the operation a kernel row of a pass calls, those for the three
# entries of the row a pass takes by default, a decode step on provider rows, and the program on the CPU
from test_model_samples_prompt_drafts import (  # noqa: E402
    CASES,
    NEW,
    PAGE,
    ROUTE,
    _all_pass,
    _case,
    _failing,
    _model,
    _no_call_behind_a_pass,
    _paged_drafter_cache,
    _paged_model_cache,
    _routed,
    _sessions,
    _verdicts,
)
from test_model_samples_prompt_layer import GATES  # noqa: E402
from test_model_samples_prompt_layer import KEY as ENTRIES  # noqa: E402
from test_model_samples_prompt_layer import _conv, _gate_line, _kept, _next_value, _norm, _the_entries_are  # noqa: E402
from test_model_samples_prompt_op import BLOCK, KEY, _recurrence, _the_operation_is  # noqa: E402
from test_model_samples_prompt_route import MODELS, REFERENCE, ROUTED, _run, _sample_on_the_cpu, _starting  # noqa: E402

pytestmark = [pytest.mark.L0, pytest.mark.cpu_only_test]

GIB = 1 << 30
#: the lines of the comparison of a run with decode steps of the same tokens, in the order it prints them
SPECULATIVE_LINES = ["tokens", "kept state", "position", "prompt", "recorded", "bytes", "rejected rows", "drafter cache", "draft proposals", "acceptance"]
#: the lines of the comparison of the two routes (``tie_out.prompt_checks``)
PASS_LINES = ["parts", "position", "recurrent state", "history", "attention cache", "last rows", "first new token"]
#: the cases of ``test_model_samples_prompt_drafts.py`` a run is made of here: one pass, parts on either side of a page, a part of one
#: token at the end, at the start and in the middle, a prompt in several calls, a call of the drafter of the rows of a verify step and of one
RUNS = [
    "70 tokens in one pass",
    "64 + 6",
    "64 + a part of one token",
    "two calls of 40 and 30",
    "64 + 64 + a part of one token",
    "a first call of one token",
    "a call of one token in the middle",
    "7 tokens: a drafter call of the rows of a verify step",
    "64 + 2: a second drafter call of one row",
]
ONE_CALL = ["70 tokens in one pass", "64 + 6", "64 + a part of one token", "64 + 64 + a part of one token"]


@pytest.fixture(scope="module", autouse=True)
def helper_layer():
    """``samples/models`` on ``sys.path`` for this module only: the path, every ``model_samples`` module, ``serving_options``
    and the program's two modules beside it (``run_options``, ``run_report``) leave with it."""
    sys.path.insert(0, str(MODELS))
    yield
    sys.path.remove(str(MODELS))
    for name in [n for n in sys.modules if n in ("model_samples", "serving_options", "run_options", "run_report") or n.startswith("model_samples.")]:
        del sys.modules[name]


def _ran(built, new=NEW):
    """The run of the sample's loop on the routed session of ``built``, from a fresh state: the prompt in its calls, then steps
    of speculative decoding until ``new`` new tokens stand, the drafted tokens of every step scheduled from the plain
    run's tokens to keep 0, 1, .., the draft tokens of a step in turn.  -> ``(the counts the steps were scheduled to
    keep, the new tokens)``."""
    from model_samples import sampling, tie_out

    session, drafted = built.routed, built.drafted
    session.reset(fresh=True)
    for call in built.calls:
        first = session.prefill(call)
    produced, scheduled, vocab = session.read(first), [], session.model.geometry.vocab
    while len(produced) < new:
        scheduled.append(len(scheduled) % (drafted + 1))
        force = torch.tensor([tie_out.forced_drafts(built.stream[len(produced) :], scheduled[-1], drafted, vocab)], dtype=torch.int32)
        ((window, greedy),) = session.read(session.speculate(force))
        kept = sampling.accepted(window, greedy)
        session.accept(kept)
        produced += greedy[: kept + 1]
    return scheduled, produced


def _named(checks):
    """Line name -> line, for every line of a check behind its first that is no line under another."""
    return {line[2:20].strip(): line for line in checks.lines[1:] if line.startswith("  ") and not line.startswith("    ")}


def _behind_the_head(checks):
    """The lines of a check of a run behind the one line that says what was held: the comparison it made, as that comparison
    printed it."""
    return SimpleNamespace(lines=checks.lines[1:], ok=checks.ok, judged=checks.judged)


# ---------------------------------------------------------------------- the checks of a run
@pytest.mark.parametrize("name", RUNS)
def test_every_line_of_the_speculative_check_holds_on_a_run_fed_in_prompt_passes(name):
    """A run with draft tokens on route ``prompt-pass`` on the reference stack, then ``tie_out.speculative_checks`` with a plain
    session on the route beside it: every line is gated and passes.  Both replays fed the prompt by the route, in the
    parts the run recorded -- the first line names them --; ``prompt`` holds the row of every part on both sides,
    ``recorded`` holds the run's own rows of its parts and of its steps against the replay and says that the replay
    fed those parts, and the drafter's cache and proposals are held against the passes written out a second time at
    the launch shapes of the route.  Both sessions are left reset, and the session keeps its records."""
    from model_samples import loop, tie_out

    built = _case(name, plain_route=ROUTE)
    scheduled, produced = _ran(built)
    session, parts, steps = built.routed, built.parts, len(scheduled)
    assert session.prompt_record.parts == parts and len(produced) >= NEW
    checks = tie_out.speculative_checks(session, built.plain, scheduled)
    said = _named(checks)
    assert checks.ok and list(said) == SPECULATIVE_LINES, checks.text()
    assert all(line.endswith("    PASS") for line in said.values()), checks.text()
    fed = loop.parts_text(parts)
    assert f"{steps} speculative steps behind a prompt of {built.asked} tokens fed as {fed}; " in checks.lines[0]
    assert f"ids and logits of the rows of {len(parts)} of {len(parts)} parts of the prompt byte-equal" in said["prompt"]
    rows = len(parts) + steps
    assert (
        f"ids and logits of {rows} of {rows} rows the session recorded of its own run ({len(parts)} of the parts of its prompt, {steps} verify steps) "
        f"are this replay's bytes; this replay fed the parts the run recorded ({fed})"
    ) in said["recorded"]
    end = built.asked + sum(count + 1 for count in scheduled)
    assert f"{built.asked} prompt tokens + the kept ones = {end}; the session's own run ended there" in said["position"]
    assert (
        f"{steps} of {steps} steps kept the count they were scheduled to keep; every count from 0 to {built.drafted} was kept at least once"
        in said["acceptance"]
    )
    assert f"after the passes of {steps} of {steps} steps the drafter's cache up to the last kept position is the bytes of the passes" in said["drafter cache"]
    assert session.state.position == 0 and built.plain.state.position == 0, "both sessions are left reset"
    assert session.record.count == steps and session.prompt_record.parts == parts, "the session keeps the records of its run"


@pytest.mark.parametrize("name", ["64 + 6", "64 + a part of one token"])
def test_the_speculative_check_holds_a_run_on_a_pool_of_pages_of_the_drafter(name):
    """The same run with the drafter's cache a pool of pages: the passes written out a second time write a pool of their own
    through its accessors -- the call behind a pass at the rows of a part, which the tables of a pool have no rows
    for -- and every line passes."""
    from model_samples import tie_out
    from model_samples.state import PagedKvCache

    built = _case(name, plain_route=ROUTE, prepare=lambda decode, routed: _paged_drafter_cache(routed))
    scheduled, _ = _ran(built)
    assert isinstance(built.routed.state.draft, PagedKvCache) and built.routed.cache_page(drafter=True) == PAGE
    checks = tie_out.speculative_checks(built.routed, built.plain, scheduled)
    said = _named(checks)
    assert checks.ok and list(said) == SPECULATIVE_LINES and all(line.endswith("    PASS") for line in said.values()), checks.text()


@pytest.mark.parametrize("name", ["70 tokens in one pass", "64 + a part of one token", "two calls of 40 and 30"])
def test_the_checks_of_a_run_replay_a_prompt_fed_in_prompt_passes_by_the_route(name):
    """``tie_out.run_checks`` on a run with draft tokens on the route: the replay feeds the prompt again in the run's parts, as the
    run fed it, and the reference stack feeds the same parts -- a session with the run's draft tokens and no drafter, the
    one such session the route serves.  The first line names the verify steps and the parts; ``replay`` holds ids,
    logits and the drafter's proposals; the ``tokens`` line holds the row of every part and every row of every verify
    step; no line of the prompt's decode steps is printed, and the line under ``tokens`` says that no pass is held to
    decode steps here."""
    from model_samples import loop, tie_out

    built = _case(name, plain_route=ROUTE)
    scheduled, _ = _ran(built)
    session, parts = built.routed, built.parts
    checks = tie_out.run_checks(session, prompt_tokens=built.asked)
    assert checks.ok, checks.text()
    kept = ", ".join(str(count) for count in scheduled)
    assert checks.lines[0] == (
        f"checks (1 sequence x {built.drafted + 1} tokens per sequence, {len(scheduled)} verify steps; tokens kept behind the first: {kept}; "
        f"behind a prompt of {built.asked} tokens fed as {loop.parts_text(parts)})"
    )
    assert "  replay            ids, logits and the drafter's proposals byte-identical on a second run from a fresh state    PASS" in checks.lines
    judged = [line for line in checks.lines if line.startswith("  blocks  ")]
    assert judged == ["  blocks            the verify steps: no provider block to judge: every block of this run is the reference chain itself    REPORTED"]
    rows = len(parts) + len(scheduled) * (built.drafted + 1)
    tokens = next(line for line in checks.lines if line.startswith("  tokens  "))
    assert tokens.startswith(f"  tokens            {rows} of {rows} greedy tokens equal to the reference stack's; ") and tokens.endswith("    PASS"), tokens
    assert f"    {tie_out.PASSES_NOT_HELD}" in checks.lines and not any("the prompt's decode steps" in line for line in checks.lines)
    assert session.state.position == 0 and session.pass_tap is None and session.draft_tap is None and session.rows_tap is None


@pytest.mark.parametrize("name", ["70 tokens in one pass", "64 + a part of one token"])
def test_a_check_that_feeds_the_prompt_of_a_routed_run_through_decode_steps_fails_by_name(name, monkeypatch):
    """The checks of a run read the route of the session they are handed.  With that read answered wrongly -- the route's name
    is another word while a check runs, so the check feeds the prompt of a routed run through decode steps, as it did
    before the route had draft tokens -- the run fails by name: ``speculative_checks`` on the line ``recorded``, which
    holds the rows the session recorded of its own run against the replay, and no other; ``run_checks`` on the line
    ``replay``.  The same run under the route's own name passes both."""
    from model_samples import tie_out

    built = _case(name, plain_route=ROUTE)
    scheduled, _ = _ran(built)
    with monkeypatch.context() as planted:
        planted.setattr(tie_out, "PROMPT_PASS", "a route of another name")
        wrong = tie_out.speculative_checks(built.routed, built.plain, scheduled)
    assert not wrong.ok and [name for name, line in _named(wrong).items() if line.endswith("    FAIL")] == ["recorded"], wrong.text()
    assert " steps the session recorded of its own run (" in _named(wrong)["recorded"], "the line of a prompt fed through decode steps"
    scheduled, _ = _ran(built)
    with monkeypatch.context() as planted:
        planted.setattr(tie_out, "PROMPT_PASS", "a route of another name")
        wrong = tie_out.run_checks(built.routed, prompt_tokens=built.asked)
    assert not wrong.ok and _named(wrong)["replay"].endswith("    FAIL"), wrong.text()
    assert "behind a prompt of" in wrong.lines[0] and "fed as" not in wrong.lines[0]
    scheduled, _ = _ran(built)
    assert tie_out.speculative_checks(built.routed, built.plain, scheduled).ok, "the route's own name: the run it was"
    scheduled, _ = _ran(built)
    assert tie_out.run_checks(built.routed, prompt_tokens=built.asked).ok


def test_both_replays_of_the_speculative_check_feed_the_parts_the_run_recorded():
    """The two replays of ``tie_out.speculative_checks`` on a routed run, by the calls they make of the session: the first
    feeds the parts of the run one by one, the second feeds them in one call.  On reference chains a second replay
    through decode steps leaves the bytes the route leaves, so no line of the check sees it: the calls do."""
    from model_samples import tie_out

    built = _case("64 + 6", plain_route=ROUTE)
    scheduled, _ = _ran(built)
    session, parts = built.routed, [tuple(part) for part in built.parts]
    fed, feed = [], session._feed_parts
    session._feed_parts = lambda ids, of, **more: fed.append([tuple(part) for part in of]) or feed(ids, of, **more)
    try:
        checks = tie_out.speculative_checks(session, built.plain, scheduled)
    finally:
        del session._feed_parts
    assert checks.ok, checks.text()
    assert fed == [[part] for part in parts] + [parts], fed


def test_the_speculative_check_refuses_a_pair_of_sessions_on_two_routes():
    """``speculative_checks`` feeds both of its sessions by the route of the one with draft tokens.  A session on route
    ``prompt-pass`` beside a session of one token per sequence on route ``decode-step`` -- which has no pass to feed -- is a
    ``ValueError`` that names both routes and the comparisons of the two routes, in front of the first reset."""
    from model_samples import tie_out

    built = _case("70 tokens in one pass")  # the plain session on route decode-step
    scheduled, _ = _ran(built)
    position = built.routed.state.position
    assert tie_out.OTHER_ROUTE.format(mine=ROUTE, theirs="decode-step") == (
        "speculative_checks feeds the prompt of both sessions by the route of the session with draft tokens, in the parts its run fed: that session "
        "is on route prompt-pass and the session of one token per sequence on route decode-step (tie_out.drafted_prompt_checks and "
        "tie_out.prompt_checks are the comparisons of the two routes)"
    )
    with pytest.raises(ValueError, match=re.escape(tie_out.OTHER_ROUTE.format(mine=ROUTE, theirs="decode-step"))):
        tie_out.speculative_checks(built.routed, built.plain, scheduled)
    assert built.routed.state.position == position == built.asked + sum(count + 1 for count in scheduled), "refused in front of the first reset"


# ---------------------------------------------------------------------- the two checks of the route with draft tokens
def test_the_pass_check_holds_the_passes_of_a_session_with_draft_tokens(monkeypatch):
    """``tie_out.pass_checks`` on a session with draft tokens: the decode steps it holds the passes against are those of a
    session of the reference stack with the same draft tokens and no drafter, on route ``decode-step`` -- token 0 of a
    state of the run's layout --, and the seven lines are gated byte for byte.  The bound holds the first tokens as
    a prompt of their own.  What the comparison behind it refuses of two sessions: two counts of draft tokens, by
    name, and a session built with ``tokens=``, which feeds no prompt."""
    from model_samples import Session, TextIO, tie_out

    built = _case("64 + a part of one token")
    session, made = built.routed, []
    compare = tie_out.prompt_checks
    monkeypatch.setattr(tie_out, "prompt_checks", lambda routed, decode, prompts: (made.append(decode), compare(routed, decode, prompts))[1])
    checks = tie_out.pass_checks(session, [built.prompt])
    (decode,) = made
    assert (decode.prefill_route, decode.stack, decode.draft_tokens, decode.tokens, decode.drafter) == ("decode-step", "reference", 5, 6, None)
    assert decode.weights is session.weights and decode.state is not session.state
    assert checks.ok and checks.judged == 7, checks.text()
    assert checks.lines[:2] == [
        "pass check (the whole prompt of 65 tokens; the passes of stack reference against decode steps of the reference stack)",
        "prompt passes against decode steps (1 sequence, a prompt of 65 tokens fed as 64 tokens + 1 decode step; 3 layers)",
    ]
    said = {line[2:20].strip(): line for line in checks.lines[2:]}
    assert list(said) == PASS_LINES and all(line.endswith("    PASS") for line in said.values()), checks.text()
    assert "the pass's state stands at 65, the decode steps' at 65, behind 65 tokens" in said["position"]
    bounded = tie_out.pass_checks(session, [built.prompt], max_tokens=10)
    assert bounded.ok and bounded.judged == 7 and bounded.lines[0].startswith("pass check (the first 10 of 65 prompt tokens, fed as a prompt of their own; ")
    assert session.state.position == 0

    monkeypatch.undo()
    model, text = session.model, TextIO.synthetic(session.model.geometry.vocab)
    common = dict(sequences=1, stack="reference", device="cpu", capacity=session.capacity, share=session, record_steps=65)
    refused = {
        "two counts of draft tokens": (
            dict(draft_tokens=3),
            "prompt_checks compares two sessions built with the same draft_tokens=, whose states are of one layout; got draft_tokens=5 on route "
            "prompt-pass and draft_tokens=3 on route decode-step",
        ),
        "a session without draft tokens": (
            dict(),
            "got draft_tokens=5 on route prompt-pass and draft_tokens=None on route decode-step",
        ),
        "a session built with tokens=": (
            dict(tokens=6),
            r"prompt_checks compares with a session that feeds its prompt through decode steps, one token per sequence a step; this one is built with "
            r"tokens=6 \(6 tokens per sequence a step\): it feeds no prompt through decode steps",
        ),
    }
    session.prefill([built.prompt[:9]])
    for what, (more, sentence) in refused.items():
        other = Session(model, text, **common, **more)
        other.load()
        with pytest.raises(ValueError, match=sentence):
            tie_out.prompt_checks(session, other, [built.prompt])
        assert session.state.position == 9, what
    session.reset(fresh=True)


@pytest.mark.parametrize("name", ONE_CALL)
def test_the_draft_check_holds_the_draft_tokens_of_a_run_against_decode_steps_of_its_own_stack(name, monkeypatch):
    """``tie_out.draft_pass_checks`` on the session of a run: it builds, on the run's load, the session the same run builds on the
    default route -- the run's stack, its draft tokens, its drafter with the weights the run loaded, a state and a
    drafter's cache of its own -- and holds the draft tokens behind the passes against the draft tokens behind that
    session's decode steps: every line of the comparison of the two routes, gated on the reference stack, under one
    line that says what was held.  With the plain run's tokens the steps are scheduled; without them they run on the
    drafter's own proposals.  The session is left reset."""
    from model_samples import tie_out

    built = _case(name, plain_route=ROUTE)
    session, made = built.routed, []
    compare = tie_out.drafted_prompt_checks
    monkeypatch.setattr(tie_out, "drafted_prompt_checks", lambda routed, decode, *more: (made.append(decode), compare(routed, decode, *more))[1])
    checks = tie_out.draft_pass_checks(session, [built.prompt], NEW, stream=built.stream)
    (decode,) = made
    assert decode is not built.decode and (decode.prefill_route, decode.stack, decode.draft_tokens) == ("decode-step", "reference", built.drafted)
    assert (decode.capacity, decode.sequences, decode.overrides) == (session.capacity, 1, {})
    assert decode.drafter is session.drafter and decode.weights is session.weights and decode.draft_weights is session.draft_weights
    assert decode.state is not session.state and decode.state.draft is not session.state.draft, "a state and a drafter's cache of its own"
    assert checks.lines[0] == (
        f"draft check (the whole prompt of {built.asked} tokens, then {NEW} new tokens; draft tokens behind the passes of stack reference against "
        "draft tokens behind its decode steps)"
    )
    assert (
        checks.lines[1].startswith(
            f"draft tokens behind prompt passes against draft tokens behind decode steps (1 sequence, a prompt of {built.asked} tokens fed as "
        )
        and f"; {built.drafted} draft tokens a step, {NEW} new tokens in " in checks.lines[1]
        and " steps scheduled to keep 0, 1, .. in turn; " in checks.lines[1]
    )
    _all_pass(_behind_the_head(checks))
    own = tie_out.draft_pass_checks(session, [built.prompt], NEW)
    assert "on the drafter's own proposals" in own.lines[1]
    _all_pass(_behind_the_head(own), scheduled=False)
    assert session.state.position == 0 and len(made) == 2 and made[1] is not made[0], "a session of its own for every call"


def test_what_the_draft_check_bounds_and_what_it_refuses(monkeypatch):
    """The other side of the draft check costs a decode step and a pass of the drafter per held prompt token, so a run bounds it:
    the first tokens of the prompt are then fed as a prompt of their own, the line names both counts, and the steps run
    on the drafter's own proposals -- no plain run stands behind those tokens.  The new tokens are those the capacity
    and the record of the run's session hold, and the line names that count too.  Where fewer than two fit, nothing
    is fed: one line says so, reported, and nothing is judged.  A session that is not one with a drafter on the route
    is refused by name."""
    from model_samples import tie_out

    built = _case("64 + 6", plain_route=ROUTE)
    session = built.routed
    bounded = tie_out.draft_pass_checks(session, [built.prompt], NEW, max_tokens=10, stream=built.stream)
    assert bounded.lines[0] == (
        f"draft check (the first 10 of 70 prompt tokens, fed as a prompt of their own, then {NEW} new tokens; draft tokens behind the passes of stack "
        "reference against draft tokens behind its decode steps)"
    )
    assert "a prompt of 10 tokens fed as 10 tokens; " in bounded.lines[1] and "on the drafter's own proposals" in bounded.lines[1]
    _all_pass(_behind_the_head(bounded), scheduled=False)
    whole = tie_out.draft_pass_checks(session, [built.prompt], NEW, max_tokens=500, stream=built.stream)
    assert whole.lines[0].startswith("draft check (the whole prompt of 70 tokens, then ") and "scheduled to keep" in whole.lines[1]
    more = tie_out.draft_pass_checks(session, [built.prompt], NEW + 40, stream=built.stream)
    fit = int(more.lines[0].split(", then ", 1)[1].split(" of ", 1)[0])
    assert f", then {fit} of {NEW + 40} new tokens, which the capacity and the record of the run's session hold; " in more.lines[0] and NEW <= fit < NEW + 40
    assert more.ok and f"{fit} new tokens in " in more.lines[1]
    for count in (0, 1):
        none = tie_out.draft_pass_checks(session, [built.prompt], count)
        assert none.ok and none.judged == 0 and len(none.lines) == 2
        assert none.lines[1] == "  steps             fewer than two new tokens fit behind the held prompt: no step was run and none is held    REPORTED"
    assert session.state.position == 0
    for other, lacks in ((built.decode, "feeds its prompt on route decode-step"), (built.plain, "has no drafter")):
        with pytest.raises(
            ValueError, match=f"^draft_pass_checks holds the draft tokens of a session with a drafter on route prompt-pass; this session {lacks}$"
        ):
            tie_out.draft_pass_checks(other, [built.prompt], NEW)


def test_a_run_whose_drafter_is_not_called_behind_a_pass_fails_both_checks_by_name(monkeypatch):
    """A wrong loop under the checks of a run: the session makes no call of its drafter behind a pass, in its run and in every
    replay.  The comparison of the run with decode steps of the same tokens feeds both sides by the route, and still
    sees it: the passes written out a second time make the call, so the drafter's cache and its proposals fail.  The
    draft check holds the passes against decode steps: the drafter's cache behind the prompt fails, and with it the
    proposals and the cache at the end.  The model's lines of both checks hold."""
    from model_samples import tie_out

    built = _case("64 + 6", plain_route=ROUTE)
    _no_call_behind_a_pass(built.routed, monkeypatch)
    scheduled, _ = _ran(built)
    wrong = tie_out.speculative_checks(built.routed, built.plain, scheduled)
    failed = [name for name, line in _named(wrong).items() if line.endswith("    FAIL")]
    assert not wrong.ok and failed == ["drafter cache", "draft proposals"], wrong.text()
    wrong = tie_out.draft_pass_checks(built.routed, [built.prompt], NEW, stream=built.stream)
    assert not wrong.ok and _failing(_behind_the_head(wrong)) == ["drafter cache, prompt", "draft proposals", "drafter cache, end"], wrong.text()


# ---------------------------------------------------------------------- what the route serves of a session with a drafter
def _rows(plan):
    """The rows of a plan: the label of every block and the key of the row that serves it, with its band."""
    return [(label, row.key, row.band) for label, _, _, row, _ in plan.parts()]


def test_the_checks_of_a_run_with_a_drafter_judge_a_kernel_row_of_its_passes():
    """A session with a drafter whose passes run a kernel row -- the recurrence of a linear-attention layer on a stand-in for the
    public operation -- is served by the route, and its run is held as a run without a drafter is: ``run_checks`` judges
    the row in its band at every call of the passes it feeds again, and a defect of the operation fails that line and
    the run; the pass check judges it against the reference chain and holds the hand-over.  The draft check gates its
    integer lines and reports every byte line with the block that is off its chain: the bytes are equal here, where
    the stand-in runs the chain's arithmetic.  The session the draft check builds feeds decode steps, and is not
    handed the override of a block that a pass alone has."""
    from model_samples import loop, tie_out

    kinds, pieces, drafted, pass_rows, parts = CASES["64 + 6"]

    def run(spoil=None):
        calls = []
        with _the_operation_is(_recurrence(calls, spoil=spoil)):
            built = _sessions(kinds, pieces, drafted, pass_rows, plain_route=ROUTE, overrides={BLOCK: KEY})
            scheduled, _ = _ran(built)
            made = len(calls)
            assert built.routed.prompt_record.parts == parts
            checks = tie_out.run_checks(built.routed, prompt_tokens=built.asked)
        return built, scheduled, made, checks

    built, scheduled, made, checks = run()
    session = built.routed
    assert loop.off_reference(session.pass_plans[64]) == [BLOCK] and session.pass_plans[64].rows[BLOCK].band == "gdn_prompt_op"
    assert made == 4, "the operation: one call a pass and linear-attention layer"
    assert checks.ok and checks.judged == 1, checks.text()
    of_passes = [line for line in checks.lines if line.startswith("  blocks  ") and "the prompt's passes: " in line]
    assert of_passes == [
        "  blocks            the prompt's passes: 1 of 1 provider blocks inside their bands against the fp64-accumulated reference, teacher-forced    PASS"
    ]
    assert sum(line.startswith(f"    {BLOCK} ") and line.endswith("[band: gdn_prompt_op]  PASS") for line in checks.lines) == 1, checks.text()
    assert f"    {tie_out.PASSES_NOT_HELD}" in checks.lines

    with _the_operation_is(_recurrence()):
        held = tie_out.pass_checks(session, [built.prompt])
        made = []
        compare = tie_out.drafted_prompt_checks
        tie_out.drafted_prompt_checks = lambda routed, decode, *more: (made.append(decode), compare(routed, decode, *more))[1]
        try:
            drafts = tie_out.draft_pass_checks(session, [built.prompt], NEW, stream=built.stream)
        finally:
            tie_out.drafted_prompt_checks = compare
    said = _named(held)
    assert held.ok and said["blocks of a pass"].endswith("    PASS") and said["hand-over"].endswith("    PASS"), held.text()
    assert session.overrides == {BLOCK: KEY} and made[0].overrides == {}, "no block of a session that feeds decode steps"
    verdicts = _verdicts(_behind_the_head(drafts))
    assert drafts.ok and drafts.judged == 2 and verdicts["parts"] == verdicts["position"] == "PASS", drafts.text()
    assert all(verdict == "REPORTED" for name, verdict in verdicts.items() if name not in ("parts", "position")), drafts.text()
    reason = f"(not gated: {BLOCK} of a prompt pass of 64 tokens of the session on route prompt-pass is not a reference chain)"
    for line in drafts.lines[4:7]:  # the model's state, the last rows, the first new token
        assert "byte-identical " + reason in line, line

    _, _, _, wrong = run(lambda rows, pool, slots: (pool[1].mul_(1.1), rows)[1])  # the state of the one sequence a tenth off
    assert not wrong.ok and any(line.startswith(f"    {BLOCK} ") and line.endswith("[band: gdn_prompt_op]  FAIL") for line in wrong.lines), wrong.text()


# ---------------------------------------------------------------------- the row a pass takes by default, with draft tokens
def _the_passes_are_planned_for_a_provider_stack(monkeypatch):
    """From here on every session but the reference of a run's checks plans its prompt passes as the stack ``fe-entries``
    plans them: the rows of the table in the table's order, with the session's own overrides.  A plan asked for on a
    named stack -- the reference chains a check holds a pass to -- and every plan that is not of a prompt pass are
    resolved as they were."""
    from model_samples import Session

    resolve = Session._resolve

    def for_a_provider_stack(self, tokens, model=None, overrides=None, stack=None, **more):
        of_a_run = model is not None and model is self.pass_model and stack is None and self.on_demand is None
        return resolve(self, tokens, model, overrides, "fe-entries" if of_a_run else stack, **more)

    monkeypatch.setattr(Session, "_resolve", for_a_provider_stack)


def test_a_run_with_a_drafter_takes_the_row_a_pass_takes_by_default_and_is_held_on_it(monkeypatch):
    """Draft tokens take no part in the choice of a row of a prompt pass.  At the published widths, on the stated facts of a
    device of compute capability 10.0, 10.3 or 10.7 and in every provider stack, the plan of the full pass of a session with a
    drafter on the route is, row for row, that of a session without draft tokens: a linear-attention layer on the
    first row of its block -- the conv, the recurrence and the gated norm on their entries and the gate values on
    the bf16 multiply of a graph, band ``gdn_prompt_entries`` --; the drafter's call behind that pass keeps its
    chains, and nothing is refused.  On a class that row does not name, both sessions are on the chain.

    Then a run on the row below it, of the same three entries: the tiny model, a stand-in for each of them, the passes planned as a provider
    stack plans them, no override.  On token 0 of a state of four tokens per sequence every entry is handed operands
    of the shapes, strides and dtypes it is handed on a state of one -- the conv its history as a block of the call's
    own, value for value, the operation a pool of the shape of a pool of one token.  The run is held as a run without
    a drafter is: every line of the comparison with decode steps of the same tokens; in ``run_checks`` the row in its
    band at every call of the passes fed again, and its gate values byte for byte; in the pass check both, and the
    hand-over; in the draft check the integer lines, every other line reported with the block that is off its chain.
    The checks leave no tensor of a pass behind.  One gate value moved to the bf16 value next to it fails the line of
    the gate values in the run's checks and in the pass check, and with it the run."""
    from model_samples import Session, TextIO, blocks, loop, tie_out
    from model_samples.qwen_dense import QwenDense, QwenDenseDrafter, configs

    # the plans, at the published widths: the rows of the family's table as they are
    full = QwenDense()
    text = TextIO.synthetic(full.geometry.vocab)
    on_gates, on_entries = (GATES, "gdn_prompt_entries"), (ENTRIES, "gdn_prompt_entries")  # the first row of the block names 10.0 alone
    for cc, served in (((10, 0), on_gates), ((10, 3), on_entries), ((10, 7), on_entries), ((10, 1), None)):
        with monkeypatch.context() as stated:
            stated.setattr(blocks.DeviceFacts, "probe", classmethod(lambda cls, device, cc=cc: cls(cc, "stated device", 148, 0, 200 << 30)))
            for stack in configs.PROVIDER_STACKS:
                common = dict(sequences=1, stack=stack, device="cuda:0", capacity=8192 + 64, prefill=ROUTE)
                plain = Session(full, text, **common)
                session = Session(full, text, draft_tokens=5, drafter=QwenDenseDrafter.seeded(full, rows=65536), **common)
                assert plain.resolve() is not None and session.resolve() is not None, "served: no row of the pass is refused"
                of_pass = session.pass_plans[8192]
                assert _rows(of_pass) == _rows(plain.pass_plans[8192]), (stack, cc)
                row = of_pass.rows[BLOCK]
                assert ((row.key, row.band) == served) if served else (row.band == "same"), (stack, cc, row.key)
                assert not loop.off_reference(session.write_plans[8191]), "the drafter's call behind that pass: reference chains alone"

    # a run on that row
    kinds, pieces, drafted, pass_rows, parts = CASES["64 + 6"]
    _the_passes_are_planned_for_a_provider_stack(monkeypatch)

    def run(gates=None):
        handed = [], [], []  # the operands of every call of the conv, of the operation and of the gated norm
        entries = dict(conv=_conv(handed[0], chain_rounding=True), operation=_recurrence(handed[1]), norm=_norm(handed[2]), gates=gates)
        with _the_operation_is(_recurrence()), _the_entries_are(**entries):  # both kernel rows of the block serve: the first is taken
            built = _sessions(kinds, pieces, drafted, pass_rows, plain_route=ROUTE)
            session = built.routed
            common = dict(sequences=1, stack="reference", device="cpu", capacity=session.capacity, prefill=ROUTE, pass_rows=pass_rows)
            one = Session(session.model, session.text, share=built.plain, **common)  # the session without draft tokens that feeds the same parts
            one.load()
            fed = {}
            for side in (one, session):  # the same prompt from a fresh state: a state of one token per sequence, and of four
                for calls in handed:
                    calls.clear()
                side.reset(fresh=True)
                side.prefill([built.prompt])
                fed[side] = [list(calls) for calls in handed]
            scheduled, _ = _ran(built)
            assert session.prompt_record.parts == parts
            against = tie_out.speculative_checks(session, built.plain, scheduled)
            checks = tie_out.run_checks(session, prompt_tokens=built.asked)
            held = tie_out.pass_checks(session, [built.prompt])
            drafts = tie_out.draft_pass_checks(session, [built.prompt], NEW, stream=built.stream)
            assert _kept(session) == [], "no check leaves a tensor of the rows of a pass with the block"
        return SimpleNamespace(built=built, session=session, fed=(fed[one], fed[session]), against=against, checks=checks, held=held, drafts=drafts)

    ran = run()
    session, built = ran.session, ran.built
    assert (session.tokens, session.overrides, built.plain.overrides) == (drafted + 1, {}, {}), "no override: the rows a plan takes by itself"
    for side in (session, built.plain):
        for tokens, plan in side.pass_plans.items():
            assert [rows for rows in _rows(plan) if rows[2] != "same"] == [(BLOCK, ENTRIES, "gdn_prompt_entries")], (tokens, _rows(plan))
    assert sorted(session.pass_plans) == [6, 64] and not any(loop.off_reference(call) for call in session.write_plans.values())

    # what the three entries are handed: on a state of four tokens per sequence, what they are handed on a state of one
    of_one, of_several = ran.fed
    assert [len(calls) for calls in of_several] == [4, 4, 4], "one call of each entry a pass and linear-attention layer"
    for mine, theirs in zip(of_several, of_one):
        assert [_handed(tuple(call.items()), []) for call in mine] == [_handed(tuple(call.items()), []) for call in theirs]
    for mine, theirs in zip(of_several[0], of_one[0]):  # the conv: the history of token 0 as a block of the call's own
        assert mine["initial_states"].is_contiguous() and torch.equal(mine["initial_states"], theirs["initial_states"]) and torch.equal(mine["x"], theirs["x"])
    for mine in of_several[1]:  # the operation: the first slots of the session's pool, in the shape of a pool of one token
        assert tuple(mine["initial_state"].shape) == (2, 2, 8, 8) and mine["initial_state"].is_contiguous() and mine["state_indices"].tolist() == [1]

    # the checks of the run
    said = _named(ran.against)
    assert ran.against.ok and list(said) == SPECULATIVE_LINES and all(line.endswith("    PASS") for line in said.values()), ran.against.text()
    checks = ran.checks
    assert checks.ok, checks.text()
    of_passes = [line for line in checks.lines if line.startswith("  blocks  ") and "the prompt's passes: " in line]
    assert of_passes == [
        "  blocks            the prompt's passes: 1 of 1 provider blocks inside their bands against the fp64-accumulated reference, teacher-forced    PASS"
    ]
    assert sum(line.startswith(f"    {BLOCK} ") and line.endswith("[band: gdn_prompt_entries]  PASS") for line in checks.lines) == 1, checks.text()
    values = ": 560 values compared byte for byte, 0 differ    PASS"  # beta and alpha of two value heads, of the 70 rows of a layer, in two layers
    gate = _gate_line(checks)
    assert gate.startswith(f"  gate values       the prompt's passes: {BLOCK}: the beta / alpha logits of 4 calls, ") and gate.endswith(values), gate
    said = _named(ran.held)
    assert ran.held.ok and all(said[name].endswith("    PASS") for name in [*PASS_LINES, "blocks of a pass", "gate values", "hand-over"]), ran.held.text()
    assert said["gate values"].startswith(f"  gate values       {BLOCK}: the beta / alpha logits of 4 calls, ") and said["gate values"].endswith(values)
    drafts = ran.drafts
    verdicts = _verdicts(_behind_the_head(drafts))
    assert drafts.ok and drafts.judged == 2 and verdicts["parts"] == verdicts["position"] == "PASS", drafts.text()
    assert all(verdict == "REPORTED" for name, verdict in verdicts.items() if name not in ("parts", "position")), drafts.text()
    reason = f"(not gated: {BLOCK} of a prompt pass of 64 tokens of the session on route prompt-pass is not a reference chain)"
    for line in drafts.lines[4:7]:  # the model's state, the last rows, the first new token
        assert "byte-identical " + reason in line, line

    # one gate value moved to the bf16 value next to it, in every call
    wrong = run(_next_value)
    for failed in (wrong.checks, wrong.held):
        assert not failed.ok and _gate_line(failed).endswith(" differ    FAIL") and ", 0 differ" not in _gate_line(failed), failed.text()
    assert sum(line.startswith(f"    {BLOCK} ") and line.endswith("[band: gdn_prompt_entries]  PASS") for line in wrong.checks.lines) == 1, "the band holds"


def _the_decode_step_is_on_provider_rows(monkeypatch):
    """From here on every session plans the decode step of its model -- one token per sequence -- on provider rows: a plan of the
    model's table for a stated device of compute capability 10.0 whose providers are stand-ins that run the reference's
    own arithmetic under another type.  The plan names kernels and a library over copies, with their bands; its bytes
    are the reference chain's on any host.  Every other plan is resolved as it was."""
    from model_samples import Session, blocks
    from model_samples.providers import factories, torch_ref

    class Step(torch_ref.GdnDecodeStep):
        pass

    class Multiply(torch_ref.Linear):
        def __call__(self, qx, weight, site=""):  # the in-projection is handed its call site; a multiply over a copy ignores it
            return super().__call__(qx, weight)

    class GateUp(torch_ref.GateUp):
        pass

    stand_ins = {"fe.gdn_decode_fused": Step, "cublas.bf16_dequantized": Multiply, "cublas.bf16_dequantized+torch_ref.silu_mul_quantize": GateUp}
    resolve = Session._resolve

    def on_rows(self, tokens, model=None, overrides=None, stack=None, **more):
        if model is not None or tokens != 1:
            return resolve(self, tokens, model, overrides, stack, **more)
        model, facts = self.model, blocks.DeviceFacts((10, 0), "stated device", 148, 0, 0)
        options = {"reference_precision": self.reference_precision, "device": "cpu"}
        return blocks.plan(model.provider_table, model.regimes, facts, self.sequences, model=model, options=options, factories=dict(factories(), **stand_ins))

    monkeypatch.setattr(Session, "_resolve", on_rows)


def test_a_part_of_one_token_is_the_decode_step_of_the_prompt_on_the_rows_of_that_step(monkeypatch):
    """The decode step of a part of one token of a session with a drafter on the route is the decode step of the prompt of the
    same session on route ``decode-step``: resolved by the same call, to the same rows.  With those rows provider rows
    -- stand-ins for a stated device -- the session on the route resolves, where it was refused before, and its plan of
    that step names the rows the session on route ``decode-step`` runs for every prompt token.  The part of one token
    is then ONE step on that plan, and the comparison of the two routes reports its byte lines with the block: both
    sides ran rows that are no reference chain."""
    from model_samples import loop, tie_out

    kinds, pieces, drafted, pass_rows, parts = CASES["64 + a part of one token"]
    _the_decode_step_is_on_provider_rows(monkeypatch)
    built = _sessions(kinds, pieces, drafted, pass_rows)
    routed, decode = built.routed, built.decode
    off = loop.off_reference(routed.prefill_plan)
    assert "linear_attention.step" in off and len(off) > 1, "the stand-ins: a kernel and a library over copies"
    assert _rows(routed.prefill_plan) == _rows(decode.prefill_plan) == _rows(built.plain.plan) and routed.prefill_plan is not decode.prefill_plan
    assert not loop.off_reference(routed.plan) and not loop.off_reference(routed.pass_plans[64]), "the verify step and the passes: chains"
    ran, run = [], routed._run
    monkeypatch.setattr(routed, "_run", lambda plan, tokens, ids: (ran.append((plan, tokens)), run(plan, tokens, ids))[1])
    for call in built.calls:
        routed.prefill(call)
    assert routed.prompt_record.parts == parts == [(0, 64), (64, 1)]
    assert [(plan is routed.prefill_plan, tokens) for plan, tokens in ran] == [
        (True, 1)
    ], "the part of one token: one step on the plan of the prompt's decode step"
    routed.reset(fresh=True)
    checks = tie_out.drafted_prompt_checks(routed, decode, built.calls, NEW, built.stream)
    said = _verdicts(checks)
    assert checks.ok and checks.judged == 2 and said["parts"] == said["position"] == "PASS", checks.lines
    assert all(verdict == "REPORTED" for name, verdict in said.items() if name not in ("parts", "position")), checks.lines
    assert "byte-identical (not gated: " in checks.lines[3] and " is not a reference chain)" in checks.lines[3], checks.lines[3]


def test_a_kernel_row_of_the_drafters_passes_is_called_at_the_two_row_counts_of_a_step_and_at_no_other():
    """A session with a drafter on the route whose drafter's table has a row that is no reference chain -- here the projection's,
    under a band of its own -- resolves, where it was refused before.  The drafter's table serves two row counts: one
    row per sequence and the rows of a verify step.  On the route the blocks of the drafter's own plans are called at
    those two counts and at no other, whatever the parts of the prompt are: the pass in front of every part but the
    first at one row, the passes of a step at one row and at the rows of the step.  The call behind a pass -- of 63, of
    6 and of 1 row here, the last two the row counts of the drafter's own plans -- runs on the plan of that call,
    which is reference chains alone.  Read from the call log, every block stating the plan it is of."""
    from model_samples import loop
    from model_samples.qwen_dense import wiring

    write, body = [block for block, _ in wiring.DRAFT_WRITE], [block for block, _ in wiring.DRAFT_BODY]
    one, first = "a pass at one row", "the first pass behind a verify step"

    def named(plan, name):
        for block in plan.values():
            block.serving = lambda name=name: (name, ())

    session = _routed(draft_tokens=5, pass_rows=64)
    table = dict(session.drafter.provider_table)
    *kernels, chain = table["draft.projection"]
    assert chain.band == "same" and chain.fallback
    session.drafter.provider_table = {**table, "draft.projection": [*kernels, dataclasses.replace(chain, band="bf16_rounding_row", fallback="")]}
    resolve = session._resolve

    def by_name(rows, model=None, *rest, **more):
        plan = resolve(rows, model, *rest, **more)
        if model is session.write_model:
            named(plan, f"the call behind a pass, {rows} rows")
        return plan

    session._resolve = by_name
    session.load()
    assert loop.off_reference(session.draft_plan) == ["draft.projection"] == loop.off_reference(session.draft_first_plan)
    assert not loop.off_reference(session.write_plans[63]), "the call behind a pass: chains alone"
    named(session.draft_plan, one)
    named(session.draft_first_plan, first)
    prompt = torch.randint(0, 272, (64 + 7 + 2,), generator=torch.Generator().manual_seed(7))
    session._call_log = []
    session.prefill([prompt[:71]])  # 64 + 7: a call of 63 rows, the pass in front of the second part, a call of 6 rows -- the rows of a verify step
    session.prefill([prompt[71:]])  # 2 more: the pass in front of the part, a call of one row
    behind_prompt = len(session._call_log)
    for _ in range(3):  # three steps on the drafter's own proposals
        session.read(session.speculate())
        session.accept(0)
    log, session._call_log = [(call.block, call.rows, call.instance) for call in session._call_log if call.block.startswith("draft.")], None
    of_prompt = (
        [(block, 63, "the call behind a pass, 63 rows") for block in write]
        + [(block, 1, one) for block in body]
        + [(block, 6, "the call behind a pass, 6 rows") for block in write]
        + [(block, 1, one) for block in body]
        + [(block, 1, "the call behind a pass, 1 rows") for block in write]
    )
    assert log[: len(of_prompt)] == of_prompt and len(of_prompt) <= behind_prompt
    own = {(rows, plan) for _, rows, plan in log if plan in (one, first)}
    assert own == {(1, one), (6, first)}, "the drafter's own plans: at one row and at the rows of a step, and at no other count"
    counted = {plan: sum(1 for block, _, served in log if block == "draft.projection" and served == plan) for plan in (one, first)}
    a_pass = sum(block == "draft.projection" for block in body)
    # the first step behind the prompt opens with a pass at one row; the two behind a verify step with one at the rows of a step
    assert counted[first] == 2 * a_pass and counted[one] > 3 * a_pass, "the row that is no chain was called, in the passes of the prompt and of the steps"
    assert {plan for _, rows, plan in log if rows not in (1, 6)} == {"the call behind a pass, 63 rows"}
    assert type(session.drafter).provider_table == table, "the family's table is as it was"


def _handed(value, history):
    """What a block call is handed, as data: of a tensor its shape, its strides and its dtype; of a state object its tokens per
    sequence and the same of its tensors -- the strides of a history view go to ``history``, which a state of several
    tokens keeps at the pool's; of anything else its value or its type."""
    from model_samples.state import KvCache, PagedKvCache, RecurrentSlots

    if isinstance(value, torch.Tensor):
        return ("tensor", tuple(value.shape), tuple(value.stride()), str(value.dtype))
    if isinstance(value, RecurrentSlots):
        history.append(tuple(value.conv_storage.stride()))
        return ("recurrent slots", value.tokens, _handed(value.state, history), tuple(value.conv_storage.shape), str(value.conv_storage.dtype))
    if isinstance(value, PagedKvCache):
        table = value.table
        tables = [_handed(held, history) for held in (table.slots, table.positions, table.blocks, table.lengths)]
        return ("pool of pages", value.tokens, value.pages, value.tabled, _handed(value.pool, history), table.tokens, *tables)
    if isinstance(value, KvCache):
        return ("cache", value.tokens, _handed(value.k, history), _handed(value.v, history))
    if isinstance(value, (bool, int, float, str, type(None))):
        return value
    if isinstance(value, (tuple, list)):
        return tuple(_handed(item, history) for item in value)
    return type(value).__name__


def _a_pass_as_it_is_handed(drafted, paged, prompt):
    """A session on the route whose passes run the stand-in for the operation, with ``drafted`` draft tokens and a drafter or --
    ``None`` -- without, fed ``prompt`` in passes of 64 rows.  -> the session, the rows of its plans of a pass, what
    every block call of its passes was handed (``_handed``), the strides of the history views among it, and the
    operands of every call of the operation."""
    from model_samples import Session, TextIO
    from model_samples.qwen_dense import QwenDenseDrafter

    calls, handed, history = [], [], []
    with _the_operation_is(_recurrence(calls)):
        model = _model()
        more = {} if drafted is None else dict(draft_tokens=drafted, drafter=QwenDenseDrafter.seeded(model))
        common = dict(sequences=1, stack="reference", device="cpu", capacity=160, prefill=ROUTE, pass_rows=64, overrides={BLOCK: KEY})
        session = Session(model, TextIO.synthetic(model.geometry.vocab), **common, **more)
        if paged:
            _paged_model_cache(session)
        session.load()

        def recorded(name, layer, block, operands):
            handed.append((name, layer, tuple(_handed(operand, history) for operand in operands)))
            return block(*operands)

        session.pass_tap = recorded
        ids = session.prefill([prompt])
        session.pass_tap = None
    plans = {tokens: _rows(plan) for tokens, plan in session.pass_plans.items()}
    return SimpleNamespace(session=session, plans=plans, handed=handed, history=history, calls=calls, ids=ids)


@pytest.mark.parametrize("paged", [False, True], ids=["one buffer per sequence", "the attention cache in pages"])
@pytest.mark.parametrize("drafted", [1, 3, 5])
def test_a_pass_on_a_state_of_several_tokens_per_sequence_is_handed_what_a_pass_on_a_state_of_one_is(drafted, paged):
    """A prompt pass of a session with draft tokens runs on token 0 of a state of several tokens per sequence.  Against the same
    pass of a session without draft tokens, on the same prompt and the same seeded weights, at 1, 3 and 5 draft tokens:
    the plans of the pass are the same rows -- the kernel row of the recurrence among them, on a stand-in for the
    operation --; every block call of every pass is handed operands of the same shapes, strides and dtypes, the state
    objects in their form of one token per sequence; the operation is handed the same operands, value for value, its
    state pool a view of the first slots of the session's that has the shape and the strides of a pool of one token;
    and the pass hands on the same bytes -- the ids, the logits, the final-norm row, what every layer stands on.  ONE
    thing differs, and is said here: the history view of a linear-attention layer keeps the slot stride of its pool,
    the columns of the state's tokens and two, where a state of one token has three; no block is handed it as one
    block of memory.  The slots and the columns of the later tokens are not written."""
    from model_samples.state import KvCache, PagedKvCache, RecurrentSlots

    prompt = torch.randint(0, 272, (64 + 64 + 2,), generator=torch.Generator().manual_seed(7))
    one, several = _a_pass_as_it_is_handed(None, paged, prompt), _a_pass_as_it_is_handed(drafted, paged, prompt)
    tokens = drafted + 1
    assert (one.session.tokens, several.session.tokens) == (1, tokens) and several.session.prompt_record.parts == [(0, 64), (64, 64), (128, 2)]
    # the plans of a pass: the same rows, the kernel row among them
    assert several.plans == one.plans and sorted(several.plans) == [2, 64] and all((BLOCK, KEY, "gdn_prompt_op") in rows for rows in several.plans.values())
    # what every block call is handed: the same, call for call
    assert len(several.handed) == len(one.handed) == 3 * several.session.pass_model.calls_per_pass()
    assert several.handed == one.handed, [(mine[:2], mine, theirs) for mine, theirs in zip(several.handed, one.handed) if mine != theirs][:2]
    states = [operand for _, _, operands in several.handed for operand in operands if isinstance(operand, tuple) and operand[:1] == ("recurrent slots",)]
    assert states and all(state[1] == 1 and state[2][1] == (2, 2, 8, 8) for state in states), "token 0: the null slot and the slot of the sequence"
    caches = [
        operand for _, _, operands in several.handed for operand in operands if isinstance(operand, tuple) and operand[:1] in (("cache",), ("pool of pages",))
    ]
    assert caches and all(cache[0] == ("pool of pages" if paged else "cache") and cache[1] == 1 for cache in caches), "the attention cache at one token"
    # the one difference: the history view keeps the slot stride of its pool
    channels = several.session.state.layers[0].conv_storage.shape[2]
    assert set(one.history) == {(3 * channels, channels, 1)} and set(several.history) == {((tokens + 2) * channels, channels, 1)}
    assert len(several.history) == len(one.history) == len(states)
    # the operation: the same operands, value for value, and a state pool of the shape and the strides of a pool of one token
    assert len(several.calls) == len(one.calls) == 6, "one call a pass and linear-attention layer"
    for mine, theirs in zip(several.calls, one.calls):
        assert set(mine) == set(theirs)
        for name, value in mine.items():
            if not isinstance(value, torch.Tensor):
                assert value == theirs[name], name
                continue
            assert (value.shape, value.stride(), value.dtype) == (theirs[name].shape, theirs[name].stride(), theirs[name].dtype), name
            if name != "initial_state":  # the pool is written in place by every later call: its shape here, its bytes below
                assert torch.equal(value, theirs[name]), name
        assert mine["initial_state"].shape == (2, 2, 8, 8) and mine["initial_state"].is_contiguous() and mine["state_indices"].tolist() == [1]
    # what the pass hands on: the same bytes
    mine, theirs = several.session, one.session
    assert torch.equal(several.ids, one.ids) and mine.state.position == theirs.state.position == 130
    for name in ("inputs", "outputs", "logits"):
        assert torch.equal(getattr(mine.prompt_record, name)[:3], getattr(theirs.prompt_record, name)[:3]), name
    assert torch.equal(mine.state.hidden, theirs.state.hidden), "the final-norm row of the last prompt token"
    for layer, (whole, plain) in enumerate(zip(mine.state.layers, theirs.state.layers)):
        if isinstance(whole, RecurrentSlots):
            first = whole.first_token()
            assert first.state.data_ptr() == whole.state.data_ptr() and tuple(whole.state.shape) == (tokens + 1, 2, 8, 8)
            assert torch.equal(first.state, plain.state) and torch.equal(first.conv_storage, plain.conv_storage), layer
            assert not whole.state[2:].any() and not whole.conv_storage[:, 3:].any(), "the slots and the columns of the later tokens: not written"
        else:
            assert isinstance(whole, PagedKvCache if paged else KvCache) and type(plain) is type(whole)
            assert torch.equal(whole.keys(130, torch.bfloat16), plain.keys(130, torch.bfloat16)), layer
            assert torch.equal(whole.values(130, torch.bfloat16), plain.values(130, torch.bfloat16)), layer


# ---------------------------------------------------------------------- the program
def test_the_program_takes_the_route_with_draft_tokens_and_holds_its_two_checks_in_its_verdict(monkeypatch, capsys):
    """``main()`` on the CPU, the seeded run on the reference stack with ``--prompt-route prompt-pass --draft-tokens 3``.  The run
    says before the load how its prompt is fed and what the drafter does with it, prints the table of the drafter's call
    behind a pass under the drafter's and the table of a pass, names the route on the first-token line of its report,
    holds itself against decode steps of the same tokens behind the same passes and against the reference -- both fed
    by the route --, and then holds what those cannot see: the pass check and the draft check, every gated line of
    both, counted into its last line.  The same run on the default route prints none of that and produces the same
    tokens.  ``--pass-check-tokens`` bounds both checks."""
    from model_samples import loop

    built = []
    sample = _sample_on_the_cpu(monkeypatch, built=built)
    assert sample._arguments([*ROUTED, "--draft-tokens", "3"]).drafting and sample._arguments([*ROUTED, "--draft-tokens", "3"]).prompt_route == ROUTE
    code, lines = _run(sample, capsys, [*REFERENCE, *ROUTED, "--draft-tokens", "3"])
    assert code == 0 and lines[-1] == "[02] RAN reference stack (no provider checked)", "\n".join(lines[-40:])
    assert [options["prefill"] for options in built] == [ROUTE, ROUTE] and [options.get("draft_tokens") for options in built] == [None, 3]
    fed = "the drafter called once behind every pass and for one pass in front of every part but the first"
    assert (
        f"[02] prompt of 26 tokens in prompt passes (--prompt-route prompt-pass) as 26 tokens, {fed}, before the first token; every block of a pass "
        "is a reference chain: no prefill kernel; then every step is 3 draft passes and one verify step of 4 tokens, and keeps 1 to 4 of them"
    ) in lines
    (decoding,) = _starting(lines, "[02] decoding: ")
    assert decoding.startswith(f"[02] decoding: 26 prompt tokens in prompt passes (26 tokens), {fed}, then 32 new tokens in steps of 3 draft passes and one ")
    for said in (loop.PART_ROWS, loop.DRAFTER_PASS_ROWS.format(calls=18), loop.DRAFTER_WRITE_ROWS.format(calls=6, rows=8191)):
        assert lines.count(said) == 1, said
    assert lines.index(loop.PART_ROWS) < lines.index(loop.DRAFTER_PASS_ROWS.format(calls=18)) < lines.index(loop.DRAFTER_WRITE_ROWS.format(calls=6, rows=8191))
    assert len(_starting(lines, "the prompt of this session goes through prompt passes of up to 8,192 tokens per sequence")) == 2, "of both sessions"
    assert loop.PROMPT_ROWS not in lines and loop.DRAFTER_ROWS.format(calls=18) not in lines
    (first,) = _starting(lines, "first token ")
    assert f"prefill route: prompt pass, 26 tokens as 26 tokens, {fed}; not a time to first token of record" in first
    (announced,) = _starting(lines, "[02] checks on every step: ")
    assert announced.startswith(
        "[02] checks on every step: the run against decode steps of the same tokens behind the same prompt passes (tokens, kept state, "
    )
    (against,) = _starting(lines, "speculative against decode (")
    assert " speculative steps behind a prompt of 26 tokens fed as 26 tokens; " in against
    (checks,) = _starting(lines, "checks (1 sequence x 4 tokens per sequence, ")
    assert checks.endswith("; behind a prompt of 26 tokens fed as 26 tokens)")
    assert _starting(lines, "[02] pass check: ") == [
        "[02] pass check: the prompt's passes against decode steps of the reference stack, a decode step per held prompt token (the whole prompt of 26 "
        "tokens); then the draft check: the draft tokens behind the passes against draft tokens behind decode steps of this stack, a decode step and a "
        "pass of the drafter per held prompt token"
    ]
    assert "pass check (the whole prompt of 26 tokens; the passes of stack reference against decode steps of the reference stack)" in lines
    start = lines.index("prompt passes against decode steps (1 sequence, a prompt of 26 tokens fed as 26 tokens; 3 layers)")
    assert [line[2:20].strip() for line in lines[start + 1 : start + 8]] == PASS_LINES and all(
        line.endswith("    PASS") for line in lines[start + 1 : start + 8]
    )
    head = "draft check (the whole prompt of 26 tokens, then 32 new tokens; draft tokens behind the passes of stack reference against draft tokens behind its decode steps)"
    at = lines.index(head)
    assert lines[at + 1].startswith(
        "draft tokens behind prompt passes against draft tokens behind decode steps (1 sequence, a prompt of 26 tokens fed as 26 tokens; 3 draft tokens "
        "a step, 32 new tokens in "
    ) and lines[at + 1].endswith(" steps scheduled to keep 0, 1, .. in turn; 3 layers)")
    _all_pass(SimpleNamespace(lines=lines[at + 1 : at + 15], ok=True, judged=12))
    assert start < at < len(lines) - 14 and not any(line.endswith("    FAIL") for line in lines)
    hashed = _starting(lines, "[02] seeded weights: the output is not language; ids hash ")
    assert len(hashed) == 1

    # the two checks, bounded
    code, bounded = _run(sample, capsys, [*REFERENCE, *ROUTED, "--draft-tokens", "3", "--pass-check-tokens", "8"])
    assert code == 0 and bounded[-1] == "[02] RAN reference stack (no provider checked)", "\n".join(bounded[-40:])
    assert any(line.startswith("pass check (the first 8 of 26 prompt tokens, fed as a prompt of their own; ") for line in bounded)
    assert any(line.startswith("draft check (the first 8 of 26 prompt tokens, fed as a prompt of their own, then ") for line in bounded)
    assert _starting(bounded, "[02] seeded weights: the output is not language; ids hash ") == hashed

    # the default route: the run it was, and the same tokens
    built.clear()
    code, plain = _run(sample, capsys, [*REFERENCE, "--draft-tokens", "3"])
    assert code == 0 and plain[-1] == "[02] RAN reference stack (no provider checked)"
    assert [options["prefill"] for options in built] == ["decode-step", "decode-step"]
    assert (
        "[02] prompt of 26 tokens = 26 decode steps and 25 passes of the drafter before the first token; then every step is 3 draft passes and one "
        + ("verify step of 4 tokens, and keeps 1 to 4 of them")
        in plain
    )
    assert not [line for line in plain if "pass check" in line or "draft check" in line or "prompt pass" in line], "a default run names no pass"
    assert loop.PROMPT_ROWS in plain and loop.DRAFTER_ROWS.format(calls=18) in plain
    assert _starting(plain, "[02] seeded weights: the output is not language; ids hash ") == hashed, "the same tokens by either route"


def _planted_sessions(monkeypatch, plant):
    """From here on the program's session with a drafter is handed to ``plant`` where it is built."""
    model_samples = importlib.import_module("model_samples")
    on_the_cpu = model_samples.Session

    def session(model, text, **options):
        made = on_the_cpu(model, text, **options)
        if options.get("drafter") is not None:
            plant(made)
        return made

    monkeypatch.setattr(model_samples, "Session", session)


def test_a_run_whose_drafter_is_not_called_behind_a_pass_fails_its_own_verdict(monkeypatch, capsys):
    """A wrong loop under the program: the session of the run makes no call of its drafter behind a pass.  The run ends in
    ``[02] FAIL`` with exit code 1.  What fails is named: the drafter's cache and its proposals in the comparison with
    decode steps of the same tokens -- which feeds both sides by the route and holds the passes written out a second
    time --, and in the draft check the drafter's cache behind the prompt, the proposals and the cache at the end.
    The pass check, which holds the model's side, passes every line."""
    sample = _sample_on_the_cpu(monkeypatch)
    _planted_sessions(monkeypatch, lambda session: setattr(session, "_write", lambda normed, ids, position, tokens: None))
    code, lines = _run(sample, capsys, [*REFERENCE, *ROUTED, "--draft-tokens", "3"])
    assert code == 1 and lines[-1] == "[02] FAIL", "\n".join(lines[-30:])
    failed = [line[2:26].strip() if line.startswith("  drafter cache, ") else line[2:20].strip() for line in lines if line.endswith("    FAIL")]
    assert failed == ["drafter cache", "draft proposals", "drafter cache, prompt", "draft proposals", "drafter cache, end"], failed
    start = lines.index("prompt passes against decode steps (1 sequence, a prompt of 26 tokens fed as 26 tokens; 3 layers)")
    assert all(line.endswith("    PASS") for line in lines[start + 1 : start + 8]), "the model's side holds"


@pytest.mark.parametrize("check", ["pass_checks", "draft_pass_checks"])
def test_a_check_of_the_route_that_does_not_hold_alone_fails_the_verdict_of_the_run(check, monkeypatch, capsys):
    """What counts the two checks of the route into the verdict: a run every other check of which holds, and whose pass check
    -- or whose draft check -- answers that it did not hold, ends in ``[02] FAIL`` with exit code 1.  No line of the run
    says FAIL: the verdict alone carries it."""
    from model_samples import tie_out

    sample = _sample_on_the_cpu(monkeypatch)
    held = getattr(tie_out, check)

    def not_held(*arguments, **more):
        checks = held(*arguments, **more)
        assert checks.ok, checks.text()
        return dataclasses.replace(checks, ok=False)

    monkeypatch.setattr(tie_out, check, not_held)
    code, lines = _run(sample, capsys, [*REFERENCE, *ROUTED, "--draft-tokens", "3"])
    assert code == 1 and lines[-1] == "[02] FAIL", "\n".join(lines[-30:])
    assert not any(line.endswith("    FAIL") for line in lines), "every line of every check held"


def test_what_the_route_refuses_of_a_run_with_draft_tokens_is_one_error_line_before_the_load(monkeypatch, capsys):
    """What route ``prompt-pass`` still refuses of a session with a drafter is refused where its plans are resolved, and the
    program prints the session's sentence under the flag as ``[02] ERROR``, exit code 1, before a table and before a
    load: here a row of the drafter's call behind a pass that is no reference chain, planted in the table of that call.
    The sentence names the block, the call and the row, and says what the route takes instead.  Several sequences with
    draft tokens stay a usage error of the run, on either route."""
    from model_samples import loop

    def a_row_off_its_chain(session):
        table = dict(session.write_model.provider_table)
        (chain,) = table["draft.projection"]
        session.write_model.provider_table = {**table, "draft.projection": [dataclasses.replace(chain, band="bf16_rounding_row", fallback="")]}

    sample = _sample_on_the_cpu(monkeypatch, loads=False)
    with monkeypatch.context() as planted:
        _planted_sessions(planted, a_row_off_its_chain)
        code, lines = _run(sample, capsys, [*REFERENCE, *ROUTED, "--draft-tokens", "3"])
    assert code == 1 and lines[-1] == (
        "[02] ERROR --prompt-route prompt-pass: route prompt-pass writes the drafter's cache behind a prompt pass on reference chains, and no band is "
        "declared for that cache: draft.projection of the drafter's call behind a prompt pass of 8,192 tokens per sequence is served by "
        "torch_ref.linear, which is none.  The route takes a kernel row of that call once a band is declared for the cache it writes; until then such "
        "a session feeds its prompt on route decode-step"
    ), lines[-1]
    assert not any(line.startswith("served by ") for line in lines), "refused in front of the tables"
    for route in (ROUTED, []):
        code, lines = _run(sample, capsys, [*REFERENCE, *route, "--draft-tokens", "3", "--sequences", "2"])
        assert code == 1 and lines[-1] == f"[02] ERROR --sequences 2: {loop.ONE_SEQUENCE}", lines[-1]


def test_the_traced_pass_of_a_session_with_a_drafter_feeds_its_prompt_by_the_route(monkeypatch):
    """``Session.trace`` on a session with a drafter that fed its prompt in passes: in front of the traced window the prompt is fed
    again from a zero state by the route, in the parts the run recorded and launched from Python -- the drafter's pass
    in front of every part but the first, its one call behind every pass, a part of one token as the decode step of
    the prompt.  On the host the profiler's window is declined behind that; the session then stands where its run
    left it, with its records, and its report says why there is no traced pass."""
    built = _case("64 + a part of one token", plain_route=ROUTE)
    scheduled, _ = _ran(built)
    session = built.routed
    state, record, prompt_record, position = session.state, session.record, session.prompt_record, session.state.position
    fed, events = [], []
    feed, write, fill, step = session._feed_parts, session._write, session._fill, session._feed
    monkeypatch.setattr(
        session, "_feed_parts", lambda ids, parts, python=False: (fed.append((tuple(ids.shape), list(parts), python)), feed(ids, parts, python))[1]
    )
    monkeypatch.setattr(session, "_write", lambda normed, ids, at, tokens: (events.append(("call", at, tokens - 1)), write(normed, ids, at, tokens))[1])
    monkeypatch.setattr(session, "_fill", lambda ids: (events.append(("pass", session.state.position)), fill(ids))[1])
    monkeypatch.setattr(session, "_feed", lambda ids: (events.append(("step", session.state.position)), step(ids))[1])
    session.new_report()
    session.trace(4)
    assert fed == [((1, 65), [(0, 64), (64, 1)], True)], "the prompt, by the route, in the run's parts, launched from Python"
    assert events == [
        ("pass", 0),
        ("call", 0, 63),
        ("step", 64),
        ("pass", 64),
    ], "nothing in front of position 0; the call behind the pass; the pass in front of the step"
    assert session.state is state and session.record is record and session.prompt_record is prompt_record and session.state.position == position
    assert record.count == len(scheduled) and prompt_record.parts == [(0, 64), (64, 1)]
    assert session.report().trace is None and session.report().trace_missing


def _performance_mode(monkeypatch, tmp_path, name, drafted=3, steps=12, requests=2, warmup=4):
    """One run of the performance mode with draft tokens behind a checked request on a session on route ``prompt-pass``, on the
    CPU: ``(outcome, the lines it said, the session, the report file's path)``.  The checked request is made here as
    the program makes it, with the loop of the mode.  ``name``: a case of ``CASES``, or such a case written out."""
    from model_samples import Environment, blocks, perf, perf_draft, sampling, tie_out

    kinds, pieces, _, pass_rows, _ = CASES[name] if isinstance(name, str) else name
    built = _sessions(kinds, pieces, drafted, pass_rows, new=steps + 1, plain_route=ROUTE)
    session, vocab = built.routed, built.routed.model.geometry.vocab
    table = [[tie_out.forced_drafts(built.stream[done:], count, drafted, vocab) for count in range(drafted + 1)] for done in range(1, steps + 1)]
    forced = torch.tensor(table, dtype=torch.int32)
    checked = perf_draft.request(session, built.prompt, steps + 1, sampling.accepted, forced, "checked")
    said = []
    outcome = perf_draft.run(
        session,
        built.prompt,
        (checked.ids, checked.kept),
        perf.Protocol(warmup, steps, requests),
        sampling.accepted,
        lambda *lines, **more: said.extend("\n".join(lines).splitlines() if lines else [""]),
        name="qwen_dense, reduced model",
        facts=blocks.DeviceFacts((10, 0), "stated device", 148, 180 * GIB, 80 * GIB),
        environment=Environment("1.36.0", "1.36.0", True, "0123456789ab", "2.13.0", "4.8.0"),
        report=str(tmp_path / "report.json"),
        held=True,
        judged=0,
        forced=forced,
        traced_steps=4,
        real=False,
        source="the seeded prompt",
    )
    return outcome, said, session, tmp_path / "report.json"


def test_the_performance_mode_with_draft_tokens_names_the_route_and_what_fed_the_prompt(monkeypatch, tmp_path):
    """The performance mode with draft tokens on a session on route ``prompt-pass``: every request feeds its prompt in passes, the
    drafter called once behind each.  The line before the load names the parts and what the drafter does; the screen
    says what the checked request was held against, and its line of the time to first token names the route, the
    parts, what served the blocks of a pass and of the drafter's call, and that it is no time to first token of
    record; the file holds the route, the parts, the counts of passes, decode steps, passes of the drafter and calls
    of the drafter, and the definition of that time on the route; the record class is ``orientation`` with the two
    reasons of the route.  No line is wider than the report; a file without the route's fields reads as a run on the
    default route."""
    from model_samples import perf, perf_draft

    said = perf_draft.line(perf.Protocol(16, 64, 2), 5, 65, None, [(0, 64), (64, 1)])
    assert said == (
        "performance mode with 5 draft tokens: one checked request and its checks, one warm-up request of up to 17 new tokens, 2 timed requests "
        "of 65 new tokens each, one traced request and the kernel check on its first steps; a prompt of 65 tokens is fed as 64 tokens + 1 decode step "
        "in front of each (route prompt-pass), the drafter called once behind every pass and for one pass in front of every part but the first; "
        "every step is launched from Python"
    )
    assert perf_draft.line(perf.Protocol(16, 64, 2), 5, 65).count("65 decode steps in front of each") == 1, "the default route: the line it was"

    outcome, lines, session, report = _performance_mode(monkeypatch, tmp_path, "64 + a part of one token")
    assert outcome.passed and outcome.unwritten == "", lines[-30:]
    data = json.loads(report.read_text())
    prompt = data["protocol"]["prompt"]
    assert (prompt["tokens"], prompt["route"], prompt["parts"], prompt["passes"], prompt["decode_steps"]) == (65, ROUTE, "64 tokens + 1 decode step", 1, 1)
    assert (prompt["drafter_passes"], prompt["drafter_calls"]) == (1, 1), "the pass in front of the second part, the call behind the pass"
    assert prompt["pass_blocks"]["kernels"] == [] and prompt["pass_blocks"]["copies"] == [] and "linear_attention.prompt" in prompt["pass_blocks"]["chains"]
    assert prompt["drafter_call_fallbacks"] == ["draft.pre_fc_norm", "draft.projection", "draft.norm_quantize", "draft.attention.prepare"]
    assert data["schema"] == perf_draft.SCHEMA and data["record"]["class"] == "orientation" and data["record"]["performance_claim_eligible"] is False
    reasons = data["record"]["reasons"]
    assert reasons[-2:] == [perf.PASS_FALLBACK_ROWS, perf_draft.WRITE_FALLBACK_ROWS], reasons
    assert perf_draft.WRITE_FALLBACK_ROWS == "blocks of the drafter's call behind a prompt pass on fallback rows"
    first = data["statistics"]["time_to_first_token"]
    assert first["definition"] == perf_draft.FIRST_TOKEN_ROUTED != perf_draft.DEFINITIONS["time_to_first_token"][1] and first["value"] > 0
    assert "a prompt pass and one call of the drafter behind it, or the decode step of a part of one token" in perf_draft.FIRST_TOKEN_ROUTED
    screen = lines[lines.index("cuDNN Frontend model sample: decode performance report with 3 draft tokens") :]
    assert perf_draft.screen(data) == screen and all(len(line) <= perf.WIDTH for line in screen), [line for line in screen if len(line) > perf.WIDTH]
    told = " ".join(" ".join(screen).split())
    assert (
        "checks the checked request, against decode steps of the same tokens behind the same prompt passes, with its pass check and its draft check, "
        "and against the reference: PASS"
    ) in told
    assert (
        " ms for a 65-token prompt (route prompt-pass: 1 pass and 1 decode step, 64 tokens + 1 decode step, the drafter called once behind every pass; "
        "every block of a pass is a reference chain: no prefill kernel; a reference chain serves 4 blocks of the drafter's call; not a time to first "
        "token of record)"
    ) in told, told
    # a file of a run on the default route, written before the route had draft tokens: no field of the route
    older = json.loads(report.read_text())
    for key in ("route", "passes", "decode_steps", "parts", "pass_blocks", "drafter_passes", "drafter_calls", "drafter_call_fallbacks"):
        del older["protocol"]["prompt"][key]
    as_default = " ".join(" ".join(perf_draft.screen(older)).split())
    assert " ms for a 65-token prompt (65 decode steps, each but the first behind one pass of the drafter)" in as_default
    assert "the checked request, against decode steps of the same tokens and against the reference: PASS" in as_default
    # what the reasons are made of: one for the blocks of the passes, one for the blocks of the call, none where a kernel serves every block
    chains = {"kernels": [], "copies": [], "chains": ["attention.prompt"]}
    assert perf_draft.passes_reasons(chains, ["draft.projection"]) == [perf.PASS_FALLBACK_ROWS, perf_draft.WRITE_FALLBACK_ROWS]
    assert perf_draft.passes_reasons({"kernels": ["attention.prompt"], "copies": [], "chains": []}, []) == [] == perf_draft.passes_reasons(None, [])
    # ... and one for a block of a pass on an interim row: a kernel row, so the reason of the fallback rows is not its reason
    stood_in = {"kernels": ["attention.prompt", "mlp.gate_up"], "copies": [], "chains": [], "interim": ["mlp.gate_up"]}
    assert perf_draft.passes_reasons(stood_in, []) == [perf.PASS_INTERIM_ROWS]
    every = [perf.PASS_FALLBACK_ROWS, perf.PASS_INTERIM_ROWS, perf_draft.WRITE_FALLBACK_ROWS]
    assert perf_draft.passes_reasons({**stood_in, "chains": ["mlp.down"]}, ["draft.projection"]) == every
    # the screen is the file's: with a kernel under every block of the pass and of the call, the line keeps its last words while a row is an interim row
    on_kernels = json.loads(report.read_text())
    on_kernels["protocol"]["prompt"].update(pass_blocks=stood_in, drafter_call_fallbacks=[])
    as_interim = " ".join(" ".join(perf_draft.screen(on_kernels)).split())
    served = "of a pass a kernel serves attention.prompt, mlp.gate_up"
    assert f"the drafter called once behind every pass; {served}; of them on an interim row: mlp.gate_up; not a time to first token of record)" in as_interim
    on_kernels["protocol"]["prompt"]["pass_blocks"] = {kind: labels for kind, labels in stood_in.items() if kind != "interim"}
    assert f"the drafter called once behind every pass; {served})" in " ".join(" ".join(perf_draft.screen(on_kernels)).split())
    assert perf_draft.write_fallbacks(session, [(0, 1)]) == [] and perf_draft.write_fallbacks(session, [(0, 64), (64, 64)]) == prompt["drafter_call_fallbacks"]


def test_the_interim_reason_of_the_mode_with_draft_tokens_needs_a_pass_that_ran(monkeypatch, tmp_path):
    """The performance mode with draft tokens on a session on route ``prompt-pass`` whose passes have a kernel row under every
    block and, above 64 tokens, an interim row under one of them -- planted here: ``loop.served_by`` reads every plan
    of a pass so, the full chunk's with the row.  A prompt of one token is a decode step: no pass, and no call of the
    drafter behind one.  The file's ``pass_blocks`` are the three lists of the full chunk -- what a pass would run on
    -- without ``interim``, the class has no reason of the route, and the line of the time to first token ends behind
    the kernels.  A prompt of 64 tokens is one pass that ran, and not on that row: no list and no reason of an interim
    row either -- the reason is of the pass that ran, never of the full chunk's plan --, and the line has its last
    words for the drafter's call alone.  A prompt of 65 tokens is one pass on that row: the file lists the block
    (``pass_blocks.interim``), the class has the reason of the interim row in front of the one of the drafter's call,
    and the line names the block and ends in ``not a time to first token of record`` -- for the interim row alone
    too, with a kernel under every block of the call."""
    from model_samples import loop, perf, perf_draft

    served_by, planted = loop.served_by, {}

    def stood_in(plan):
        """The lists of ``plan`` read as a kernel row under every block of it; above 64 tokens the second of them an interim row."""
        labels = [label for kind in ("kernels", "copies", "chains") for label in served_by(plan)[kind]]
        planted[plan.tokens] = {"kernels": labels, "copies": [], "chains": [], **({"interim": labels[1:2]} if plan.tokens > 64 else {})}
        return planted[plan.tokens]

    def told(data):
        """The screen of a file as one line: the line of the time to first token stands in it whole, the next line's label behind it."""
        return " ".join(" ".join(perf_draft.screen(data)).split())

    monkeypatch.setattr(loop, "served_by", stood_in)
    short_pass, one_pass = "64 tokens: a drafter call of 63 rows", "65 tokens: a drafter call of 64 rows"
    one_token = (CASES[one_pass][0], (1,), CASES[one_pass][2], None, [(0, 1)])  # the same layers and draft tokens behind a prompt of one token
    ran, every = {}, [perf.PASS_FALLBACK_ROWS, perf.PASS_INTERIM_ROWS, perf_draft.WRITE_FALLBACK_ROWS]
    for name, case in (("one_token", one_token), ("short_pass", short_pass), ("one_pass", one_pass)):
        (tmp_path / name).mkdir()
        outcome, lines, _, report = _performance_mode(monkeypatch, tmp_path / name, case)
        assert outcome.passed and outcome.unwritten == "", lines[-30:]
        ran[name] = json.loads(report.read_text())
        assert perf_draft.screen(ran[name]) == lines[lines.index("cuDNN Frontend model sample: decode performance report with 3 draft tokens") :]
    chunk = max(planted)  # the tokens of a full chunk: the plan a prompt without a pass has its three lists from
    kernels = planted[chunk]["kernels"]
    assert len(kernels) >= 3 and all(found["kernels"] == kernels for found in planted.values()), "every plan of a pass names the same blocks"
    assert 64 in planted and [tokens for tokens in sorted(planted) if "interim" in planted[tokens]] == [65, chunk], "the row: above 64 tokens alone"
    served, caveat = f"the drafter called once behind every pass; of a pass a kernel serves {', '.join(kernels)}", "; not a time to first token of record)"
    of_the_call = "; a reference chain serves 4 blocks of the drafter's call"

    # one token: a decode step, no pass, no call of the drafter -- the three lists of the full chunk, no interim row, none of the route's reasons
    prompt, reasons = ran["one_token"]["protocol"]["prompt"], ran["one_token"]["record"]["reasons"]
    assert (prompt["tokens"], prompt["passes"], prompt["decode_steps"], prompt["parts"]) == (1, 0, 1, "1 decode step")
    assert (prompt["drafter_calls"], prompt["drafter_call_fallbacks"]) == (0, [])
    assert prompt["pass_blocks"] == {"kernels": kernels, "copies": [], "chains": []}, "what a pass would run on, without the interim row no request ran on"
    assert not set(every) & set(reasons) and perf_draft.passes_reasons(prompt["pass_blocks"], []) == [], reasons
    assert f" ms for a 1-token prompt (route prompt-pass: 1 decode step, {served}) plain decode " in told(ran["one_token"]), told(ran["one_token"])
    assert "interim" not in told(ran["one_token"]) and caveat not in told(ran["one_token"])

    # 64 tokens: one pass, which ran, and not on the interim row the full chunk's plan has -- the lists of that pass: no interim row, no reason of one,
    # and the last words are there for the drafter's call alone
    prompt, reasons = ran["short_pass"]["protocol"]["prompt"], ran["short_pass"]["record"]["reasons"]
    assert (prompt["tokens"], prompt["passes"], prompt["decode_steps"], prompt["parts"]) == (64, 1, 0, "64 tokens")
    assert prompt["pass_blocks"] == {"kernels": kernels, "copies": [], "chains": []}, "the lists of the pass that ran, not the full chunk's"
    assert reasons[-1] == every[2] and not set(every[:2]) & set(reasons) and len(prompt["drafter_call_fallbacks"]) == 4, reasons
    named = f" ms for a 64-token prompt (route prompt-pass: 1 pass, 64 tokens, {served}"
    assert f"{named}{of_the_call}{caveat} plain decode " in told(ran["short_pass"]) and "interim" not in told(ran["short_pass"]), told(ran["short_pass"])
    ran["short_pass"]["protocol"]["prompt"]["drafter_call_fallbacks"] = []  # the screen is the file's: a kernel under every block of the call
    assert f"{named}) plain decode " in told(ran["short_pass"]), "no interim row in the pass that ran: no last words"

    # 65 tokens: one pass, on the interim row -- the file lists the block, the class has the reason, the line names the block and keeps its last words
    prompt, reasons = ran["one_pass"]["protocol"]["prompt"], ran["one_pass"]["record"]["reasons"]
    assert (prompt["tokens"], prompt["passes"], prompt["decode_steps"], prompt["parts"]) == (65, 1, 0, "65 tokens")
    assert prompt["pass_blocks"] == {"kernels": kernels, "copies": [], "chains": [], "interim": kernels[1:2]}
    assert reasons[-2:] == every[1:] and every[0] not in reasons and len(prompt["drafter_call_fallbacks"]) == 4, reasons
    named = f" ms for a 65-token prompt (route prompt-pass: 1 pass, 65 tokens, {served}; of them on an interim row: {kernels[1]}"
    assert f"{named}{of_the_call}{caveat} plain decode " in told(ran["one_pass"]), told(ran["one_pass"])
    ran["one_pass"]["protocol"]["prompt"]["drafter_call_fallbacks"] = []  # the screen is the file's: a kernel under every block of the call
    assert f"{named}{caveat} plain decode " in told(ran["one_pass"]), "the interim row alone keeps the last words"


def test_the_line_behind_the_load_says_what_the_route_launches_from_python():
    """The line a run with draft tokens prints behind its load, of a session that recorded its verify step: on route
    ``prompt-pass`` the drafter's pass that is launched from Python stands in front of every part of the prompt but the
    first, and the prompt's passes and the drafter's call behind each are launched from Python whatever is recorded;
    the step the session records for its prompt is the decode step of a part of one token.  On the default route the
    line is the one it was."""
    import run_report

    def text(words):
        return SimpleNamespace(text=lambda: words)

    drafter = SimpleNamespace(calls_per_pass=lambda: 18, body_calls=lambda: 15, write_calls=lambda: 6)
    recorded = dict(recorded=text("verify step recorded"), drafter=drafter, draft_tokens=5, draft_reason="the reason")
    both = dict(recorded_draft=text("passes recorded"), recorded_draft_first=text("first pass recorded"))
    none = dict(recorded_draft=None, recorded_draft_first=None)
    front = "in front of every part of the prompt but the first, the prompt's passes and the drafter's call of 6 block calls behind each of them"
    routed = SimpleNamespace(prefill_route=ROUTE, recorded_prompt=None, prompt_reason="why", **recorded, **both)
    assert run_report._draft_launch_line(routed, "native") == (
        "verify step recorded; the decode step of a part of one token of the prompt is launched from Python: why; passes recorded; first pass recorded; "
        f"launched from Python: one pass of the drafter of 15 block calls {front}, and no block call of a step (--no-capture launches every block of "
        "every step from Python)"
    )
    routed = SimpleNamespace(prefill_route=ROUTE, recorded_prompt=text("prompt step recorded"), prompt_reason="", **recorded, **none)
    assert run_report._draft_launch_line(routed, "native") == (
        "verify step recorded; prompt step recorded; launched from Python: the drafter's passes -- 5 of 18 block calls each in front of every verify "
        f"step (90 block calls a step) and one of 15 {front} (--no-capture launches every block of every step from Python); the drafter's passes are "
        "not recorded: the reason"
    )
    default = SimpleNamespace(prefill_route="decode-step", recorded_prompt=None, prompt_reason="why", **recorded, **both)
    assert run_report._draft_launch_line(default, "native") == (
        "verify step recorded; the prompt's decode steps are launched from Python: why; passes recorded; first pass recorded; launched from Python: "
        "one pass of the drafter of 15 block calls in front of every prompt token but the first, and no block call of a step (--no-capture launches "
        "every block of every step from Python)"
    )
