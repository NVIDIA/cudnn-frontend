# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-only tests of the largest prompt pass of the model sample (``samples/models``): a pass has up to 8,192 rows, so a
prompt of one sequence of 8,192 tokens is ONE pass (``Session(prefill="prompt-pass")``).

A pass of that size is held in two forms, both exact on the reference stack:

* against the decode steps of its tokens (``tie_out.prompt_checks``) -- the form every pass of up to 1,024 rows is held
  in, here once at 8,192 rows on the small geometry of these tests, where 8,192 decode steps are affordable;
* against the same prompt fed in smaller passes (``tie_out.pass_size_checks``): one pass of 8,192 rows against eight
  passes of 1,024 rows, byte for byte on every line.  It is the form a pass is held in where the decode steps of its
  tokens cost too much -- the published layers --, and it sees what depends on the size of a pass.

The cells, one per path at ``L0`` and the other sizes at ``L1``:

* the rows of a pass, the tokens per sequence they leave for 1 to 128 sequences, the parts of a long prompt, and a
  session built for smaller passes (``Session(pass_rows=)``);
* one pass of 8,192 rows of one sequence against 8,192 decode steps (``L0``): the one cell that sees an error both
  sizes share beyond 1,024 rows;
* one pass of 8,192 rows against eight passes of 1,024 rows, with the decode steps behind the prompt and the
  first-token line: four sequences of 2,048 tokens (``L0``); one sequence of 8,192 tokens, which is the cell the GPU
  tests run, and the other splits (``L1``);
* a pass that is wrong at the larger size alone fails the line that sees it and no other; an error both sizes share is
  what the first form sees; a record that does not end with the prompt fails the line of the first new token;
* a row written behind the prompt fails the cache line between a paged and a plain cache, wherever it lands;
* where a block of a pass, or a part of one token, runs on a kernel the byte lines are reported, never passed, and
  that is read from the plans of the two sessions, not from the names of their stacks, both ways;
* the checks of a run build their reference session for the rows of a pass the run was built with;
* what is refused: 8,193 rows at one sequence and at several, more than 128 sequences, a ``pass_rows`` that is no
  number of rows, a comparison of two sizes that are not two sizes or that would feed the same parts;
* the memory arithmetic of a pass of 8,192 rows, of a session with fewer positions and of two sessions of one run, and
  the memory sentence of the GPU cell of that pass on stated facts of a GPU of 16 GiB: let through, and declined by name.

No GPU, no weights on disk, no profiler."""

import dataclasses
import re

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("cudnn")

# the helpers of the prompt-pass cells beside this module (the directory of a test module is on ``sys.path`` while it is collected):
# the tiny model, the stand-in that asks for a paged cache, the prompts, the readers of a comparison's lines, two wrong loops --
# and ``helper_layer``, the fixture that puts ``samples/models`` on ``sys.path`` for a module, here for this one
from test_model_samples_prompt import (  # noqa: E402, F401
    FA,
    GATED_ROWS,
    LA,
    PAGE,
    REFERENCE_ROWS,
    ROUTE,
    _a_block_asks_for_a_page,
    _cell_id,
    _history_of_the_wrong_rows,
    _line,
    _not_handed_over,
    _on_provider_rows,
    _prompts,
    _same,
    _tiny_model,
    _verdicts,
    helper_layer,
)

KINDS = (LA, FA)  # the layers of the tiny model of this module: one of each kind
ROWS = 8192  # of a pass at most
BYTE_LINES = ["recurrent state", "history", "attention cache", "last rows", "first new token"]


def _sessions(sequences, capacity, rows=None, smaller_rows=GATED_ROWS, paged=False, more=None, smaller_more=None, kernels=None):
    """Three sessions of the tiny model on one load, the reference stack on the CPU: one feeds its prompt through decode
    steps, one in prompt passes of the family's size (of ``rows`` rows at most where given), one in passes of
    ``smaller_rows`` rows at most (``None``: no third session).  ``paged``: the attention caches of the sessions of the
    route are paged, with their tables; the first one's stays plain -- with ``"larger"`` or ``"smaller"`` that session's
    alone is paged.  ``more`` / ``smaller_more``: further arguments of the second / the third (another stack,
    overrides, another capacity).  ``kernels``: ``"larger"`` or ``"smaller"``, the session whose decode step is put on
    provider rows (``_on_provider_rows``).  -> ``(decode, larger, smaller)``, loaded."""
    from model_samples import Session, TextIO

    model = _tiny_model(KINDS)
    text = TextIO.synthetic(model.geometry.vocab)
    common = dict(sequences=sequences, stack="reference", device="cpu", capacity=capacity)
    decode = Session(model, text, **common)
    larger = Session(model, text, share=decode, prefill=ROUTE, **{**common, **({} if rows is None else {"pass_rows": rows}), **(more or {})})
    smaller = None if smaller_rows is None else Session(model, text, share=decode, prefill=ROUTE, pass_rows=smaller_rows, **{**common, **(smaller_more or {})})
    routed = {"larger": larger} if smaller is None else {"larger": larger, "smaller": smaller}
    if kernels is not None:
        _on_provider_rows(routed[kernels])
    if paged:
        with _a_block_asks_for_a_page():
            for session in routed.values() if paged is True else [routed[paged]]:
                session.resolve()
    decode.plan_table(list(routed.values()))
    for session in (decode, *routed.values()):
        session.load()
    return decode, larger, smaller


def _failing(checks):
    return [name for name, verdict in _verdicts(checks).items() if verdict == "FAIL"]


# ---------------------------------------------------------------------- the rows of a pass
@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_the_rows_of_a_pass_and_the_parts_of_a_long_prompt():
    """A pass has 8,192 rows at most -- sequences x tokens per sequence -- in whole pages of the attention cache: 8,192
    tokens at one sequence, 4,096 at two, 2,048 at four, 512 at sixteen, one page at 128, and no pass above 128
    sequences.  A prompt of 8,192 tokens of one sequence is one part; one token more is that pass and a decode step.
    A session built with ``pass_rows`` feeds in smaller passes by the same rule; the family's number stays what it
    is, and ``pass_rows`` is a whole number of rows from one page to it, on route ``prompt-pass`` alone."""
    from model_samples import Session, TextIO, loop
    from model_samples.qwen_dense import QwenDense, configs

    full = QwenDense()
    passes = full.pass_model()
    assert (configs.PASS_ROWS, configs.ATTENTION_PAGE, passes.max_rows, passes.page) == (ROWS, PAGE, ROWS, PAGE)
    assert [passes.chunk(n) for n in (1, 2, 3, 4, 8, 16, 127, 128, 129)] == [8192, 4096, 2688, 2048, 1024, 512, 64, 64, 0]
    assert all(n * passes.chunk(n) <= ROWS and passes.chunk(n) % PAGE == 0 for n in range(1, 200))
    row = configs.PROMPT_PROVIDERS["linear_attention.prompt"][-1]  # the chain: the last row of its block
    assert (row.key, row.rows, row.serves) == ("torch_ref.gdn_prompt", (1, ROWS), "up to 8,192 rows")
    above = configs.PROMPT_PROVIDERS["linear_attention.prompt"][:-1]  # ... and the kernel rows above it take the same number
    assert [row.key for row in above] == [
        "fe.gated_delta_net+fe.causal_conv1d+fe.gated_norm_quant_prefill+fe.batch_invariant_matmul_bf16",
        "fe.gated_delta_net+fe.causal_conv1d+fe.gated_norm_quant_prefill+torch_ref.gdn_gates",
        "fe.gated_delta_net+torch_ref.gdn_chains",
    ] and all(row.rows == (2, ROWS) and row.serves.startswith("2 to 8,192 rows") for row in above)

    # the parts of a long prompt: full chunks from a page border on, then what is left
    assert loop.prompt_chunks(0, 8192, 8192, PAGE) == [(0, 8192)]
    assert loop.prompt_chunks(0, 8193, 8192, PAGE) == [(0, 8192), (8192, 1)]
    assert loop.prompt_chunks(0, 8194, 8192, PAGE) == [(0, 8192), (8192, 2)]
    assert loop.prompt_chunks(0, 20000, 8192, PAGE) == [(0, 8192), (8192, 8192), (16384, 3616)]
    assert loop.prompt_chunks(100, 8192, 8192, PAGE) == [(100, 28), (128, 8164)]
    assert loop.prompt_chunks(0, 8192, 4096, PAGE) == [(0, 4096), (4096, 4096)]

    # a session: the family's rows, or fewer where it was built for fewer
    tiny = _tiny_model(KINDS)
    text = TextIO.synthetic(tiny.geometry.vocab)
    common = dict(stack="reference", device="cpu", capacity=80, prefill=ROUTE)
    assert [Session(tiny, text, sequences=n, **common).pass_chunk for n in (1, 2, 4, 16, 128)] == [8192, 4096, 2048, 512, 64]
    assert [Session(tiny, text, sequences=n, pass_rows=GATED_ROWS, **common).pass_chunk for n in (1, 4, 16)] == [1024, 256, 64]
    assert [Session(tiny, text, sequences=1, pass_rows=n, **common).pass_chunk for n in (64, 127, 128, 8191, 8192)] == [64, 64, 128, 8128, 8192]
    session = Session(tiny, text, sequences=1, pass_rows=GATED_ROWS, **common)
    assert (session.pass_model.max_rows, tiny.pass_model().max_rows, configs.PASS_ROWS) == (GATED_ROWS, ROWS, ROWS), "a view of its own: the family's stays"
    small = tiny.pass_model(GATED_ROWS)
    assert [small.chunk(n) for n in (1, 2, 16, 17)] == [1024, 512, 64, 0] and small.model is tiny

    # pass_rows is a whole number of rows from one page to the family's, on the route alone, and leaves a page for every sequence
    for wrong in (0, -64, 63, 8193, 16384, True, 1024.0, "1024"):
        with pytest.raises(ValueError, match="at most and one page of 64 positions at least: pass_rows is a whole number from 64 to 8,192; got "):
            Session(tiny, text, sequences=1, pass_rows=wrong, **common)
    with pytest.raises(
        ValueError, match="pass_rows is the rows of a prompt pass at most: it comes with route prompt-pass; got pass_rows=1024 on route decode-step"
    ):
        Session(tiny, text, sequences=1, stack="reference", device="cpu", capacity=80, pass_rows=GATED_ROWS)
    with pytest.raises(
        ValueError, match=r"at 8,192 rows a pass at most: it serves 1 to 128 sequences; got sequences=129 \(route decode-step feeds any number\)"
    ):
        Session(tiny, text, sequences=129, **common)
    with pytest.raises(ValueError, match="at 1,024 rows a pass at most: it serves 1 to 16 sequences; got sequences=17"):
        Session(tiny, text, sequences=17, pass_rows=GATED_ROWS, **common)
    with pytest.raises(ValueError, match="at 64 rows a pass at most: it serves 1 sequence; got sequences=2"):
        Session(tiny, text, sequences=2, pass_rows=PAGE, **common)


# ---------------------------------------------------------------------- the first form at 8,192 rows
@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_one_pass_of_8192_rows_leaves_what_8192_decode_steps_leave():
    """The form every pass of up to 1,024 rows is held in, once at the largest pass: a prompt of 8,192 tokens of one
    sequence fed as ONE pass of 8,192 rows against the same prompt fed through 8,192 decode steps, two sessions of
    the reference stack on one load, the pass on a paged attention cache.  All seven lines are byte for byte: the
    positions beyond 1,024 -- the pages, the rotary angles, the history, the recurrent state -- are what 8,192 decode
    steps leave."""
    from model_samples import tie_out

    decode, larger, _ = _sessions(1, ROWS + 4, smaller_rows=None, paged=True)
    assert (larger.pass_chunk, type(larger.state.layers[1]).__name__, type(decode.state.layers[1]).__name__) == (ROWS, "PagedKvCache", "KvCache")
    checks = tie_out.prompt_checks(larger, decode, _prompts(1, ROWS, seed=ROWS))
    assert checks.ok and checks.judged == 7 and set(_verdicts(checks).values()) == {"PASS"}, checks.text()
    assert checks.lines[0] == "prompt passes against decode steps (1 sequence, a prompt of 8192 tokens fed as 8,192 tokens; 2 layers)"
    assert "the pass's state stands at 8192, the decode steps' at 8192, behind 8192 tokens" in _line(checks, "position")
    assert "the rows of positions 0 to 8191 of 1 attention layer, and every row behind them, byte-identical" in _line(checks, "attention cache")


# ---------------------------------------------------------------------- the second form: against smaller passes
CELLS = [
    # sequences, tokens, a paged cache, the rows of the smaller passes, the parts of the larger and of the smaller side
    (4, 2048, False, 1024, "2,048 tokens against 8 x 256 tokens"),
]
MORE_CELLS = [
    (1, 8192, True, 1024, "8,192 tokens against 8 x 1,024 tokens"),  # the cell the GPU tests run at L0, at the published widths
    (2, 4096, True, 1024, "4,096 tokens against 8 x 512 tokens"),
    (16, 512, False, 1024, "512 tokens against 8 x 64 tokens"),
    (1, 8192, False, 64, "8,192 tokens against 128 x 64 tokens"),
    (1, 8193, True, 1024, "8,192 tokens + 1 decode step against 8 x 1,024 tokens + 1 decode step"),
    (1, 8200, False, 4096, "8,192 + 8 tokens against 2 x 4,096 + 8 tokens"),
]


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("sequences, tokens, paged, smaller_rows, fed", CELLS, ids=_cell_id)
def test_one_pass_of_8192_rows_leaves_what_smaller_passes_leave(sequences, tokens, paged, smaller_rows, fed):
    """A prompt fed as one pass of 8,192 rows against the same prompt fed in eight passes of an eighth of its rows, two
    sessions of the route on one load: four sequences of 2,048 tokens on a plain cache.  Every line is byte for byte
    and gated: the position, the recurrent states, the history, the attention caches, the final-norm rows, and the
    ids and logits behind every part end the two sides share -- the last one, behind the prompt.  Three decode steps
    behind the prompt choose the same ids from the same logits, and the first-token line names the one pass."""
    _the_steps_behind_a_pass_and_smaller_passes(sequences, tokens, paged, smaller_rows, fed)


@pytest.mark.cpu_only_test
@pytest.mark.L1
@pytest.mark.parametrize("sequences, tokens, paged, smaller_rows, fed", MORE_CELLS[:1], ids=_cell_id)
def test_one_pass_of_one_sequence_of_8192_tokens_leaves_what_smaller_passes_leave(sequences, tokens, paged, smaller_rows, fed):
    """The same comparison and the same steps behind it for ONE sequence of 8,192 tokens on a paged cache: the cell the GPU
    tests run on a device.  On the host the pass of that sequence is held at ``L0`` against its decode steps, which
    sees what this form sees and an error both sizes share as well."""
    _the_steps_behind_a_pass_and_smaller_passes(sequences, tokens, paged, smaller_rows, fed)


def _the_steps_behind_a_pass_and_smaller_passes(sequences, tokens, paged, smaller_rows, fed):
    larger, smaller = _a_pass_against_smaller_passes(sequences, tokens, paged, smaller_rows, fed)
    prompts = _prompts(sequences, tokens, seed=tokens)
    ids, other = larger.prefill(prompts), smaller.prefill(prompts)
    assert larger.prompt_record.parts == [(0, tokens)] and larger.prompt_record.count == 1
    assert smaller.prompt_record.parts == [(index * (tokens // 8), tokens // 8) for index in range(8)]
    line = larger.report().text().splitlines()[1]
    assert f"prefill route: prompt pass, {tokens} tokens as {tokens:,} tokens; not a time to first token of record (" in line
    for step in range(3):
        ids, other = larger.step(ids), smaller.step(other)
        assert larger.read(ids) == smaller.read(other)
        assert _same(larger.record.logits[step], smaller.record.logits[step])
    assert larger.state.position == smaller.state.position == tokens + 3
    assert all(_same(x, y) for layer, other_layer in zip(larger.state.standing(), smaller.state.standing()) for x, y in zip(layer, other_layer))


@pytest.mark.cpu_only_test
@pytest.mark.L1
@pytest.mark.parametrize("sequences, tokens, paged, smaller_rows, fed", MORE_CELLS[1:], ids=_cell_id)
def test_a_large_pass_leaves_what_smaller_passes_leave_at_other_sizes(sequences, tokens, paged, smaller_rows, fed):
    """The sweep behind the cells above: two sequences of 4,096 tokens and sixteen of 512, one pass against 128 passes of one
    page, a prompt one token longer than a pass (a pass and a decode step on either side), and a prompt whose last
    part is a pass of eight tokens against two passes of 4,096 rows."""
    _a_pass_against_smaller_passes(sequences, tokens, paged, smaller_rows, fed)


def _a_pass_against_smaller_passes(sequences, tokens, paged, smaller_rows, fed):
    from model_samples import tie_out

    _, larger, smaller = _sessions(sequences, tokens + 4, smaller_rows=smaller_rows, paged=paged)
    assert larger.pass_chunk * sequences == ROWS and smaller.pass_chunk * sequences == smaller_rows
    assert type(larger.state.layers[1]).__name__ == type(smaller.state.layers[1]).__name__ == ("PagedKvCache" if paged else "KvCache")
    checks = tie_out.pass_size_checks(larger, smaller, _prompts(sequences, tokens, seed=tokens))
    assert checks.ok and checks.judged == 7 and set(_verdicts(checks).values()) == {"PASS"}, checks.text()
    assert checks.lines[0] == (
        f"prompt passes against smaller prompt passes ({sequences} sequence{'s' if sequences > 1 else ''}, a prompt of {tokens} tokens fed as {fed}; "
        "2 layers)"
    )
    assert all("byte-identical    PASS" in _line(checks, name) for name in BYTE_LINES), checks.text()
    assert f"at up to {larger.pass_chunk:,} and up to {smaller.pass_chunk:,} tokens per sequence a pass, from host integers" in _line(checks, "parts")
    assert (larger.state.position, smaller.state.position, larger.prompt_record.count, smaller.prompt_record.count) == (0, 0, 0, 0), "both left reset"
    return larger, smaller


# ---------------------------------------------------------------------- a pass that is wrong at the larger size
def _rows_past_a_buffer(state, before):
    for layer in state.layers:
        if not hasattr(layer, "conv_storage"):
            layer.k[:, :, 2 * PAGE :] = 0  # a buffer of the pass ended at 128 rows: the rows behind it never reached the cache
            layer.v[:, :, 2 * PAGE :] = 0


WRONG_AT_SIZE = {
    "the recurrent state is not handed over": (_not_handed_over, "recurrent state"),
    "the position is not moved": (lambda state, before: setattr(state, "position", 0), "position"),
    "the history of the wrong rows": (_history_of_the_wrong_rows, "history"),
    "the rows past a buffer are missing": (_rows_past_a_buffer, "attention cache"),
    "the final-norm rows of another token": (lambda state, before: state.pass_hidden.copy_(state.pass_hidden.roll(1, dims=1)), "last rows"),
}


def _wrong_above(prompt_pass, rows, spoil):
    """``prompt_pass`` with a defect in every pass of more than ``rows`` rows: ``spoil(state, the layers' tensors before)``."""

    def wrong(self, call, weights, state, ids, tokens):
        before = [tuple(t.clone() for t in layer.tensors()) for layer in state.layers]
        out = prompt_pass(self, call, weights, state, ids, tokens)
        if ids.numel() > rows:
            spoil(state, before)
        return out

    return wrong


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("defect", list(WRONG_AT_SIZE))
def test_a_pass_that_is_wrong_at_the_larger_size_fails_the_line_that_sees_it(monkeypatch, defect):
    """A pass that is right up to 64 rows and leaves one thing wrong above them -- what a limit that was not lifted with the
    rows of a pass looks like --, on a prompt of 200 tokens fed as one pass against four smaller ones: the recurrent
    states not handed over, the position not moved, the history of the wrong rows, the rows behind a buffer's end
    missing from the cache, the final-norm rows of another token.  The comparison of the two sizes fails -- on the
    line of that item, and on no other line."""
    from model_samples import tie_out
    from model_samples.qwen_dense import QwenDense

    spoil, failing = WRONG_AT_SIZE[defect]
    _, larger, smaller = _sessions(1, 210, rows=256, smaller_rows=PAGE)
    prompts = _prompts(1, 200)
    right = tie_out.pass_size_checks(larger, smaller, prompts)
    assert right.ok and right.lines[0].endswith("a prompt of 200 tokens fed as 200 tokens against 3 x 64 + 8 tokens; 2 layers)"), right.text()
    monkeypatch.setattr(QwenDense, "prompt_pass", _wrong_above(QwenDense.prompt_pass, PAGE, spoil))
    checks = tie_out.pass_size_checks(larger, smaller, prompts)
    verdicts = _verdicts(checks)
    assert not checks.ok and _failing(checks) == [failing], checks.text()
    assert all(verdict == "PASS" for name, verdict in verdicts.items() if name != failing), checks.text()


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize(
    "paged, smaller_more, held",
    [("larger", None, (4 * PAGE, 210)), ("smaller", None, (210, 4 * PAGE)), ("larger", {"capacity": 300}, (4 * PAGE, 300))],
    ids=["larger-paged", "smaller-paged", "plain-longer"],
)
def test_a_row_written_behind_the_prompt_fails_the_cache_line_of_two_sizes_between_caches_of_two_layouts(monkeypatch, paged, smaller_more, held):
    """The two sessions of this comparison may keep their attention caches in two layouts, a paged one and a plain one,
    and the line says "every row behind them" there too: it is the cache line of ``prompt_checks``, which both
    comparisons share.  Every position both caches hold is read position by position, and what one of them holds
    past the end of the other is held to the zeros of a reset state.  A row a larger pass writes behind a prompt of 200
    tokens fails the attention-cache line, and no other, wherever it lands: at the first position behind the prompt,
    at the last one both hold, and at the first and the last of what one cache alone holds.  That is so with the cache
    of the larger passes paged, with the cache of the smaller passes paged, and with a plain cache that holds more
    positions than the paged one (``held``: the positions the two hold).  A write at the prompt's last position
    fails the line as a row of the prompt."""
    from model_samples import tie_out
    from model_samples.qwen_dense import QwenDense

    _, larger, smaller = _sessions(1, 210, rows=256, smaller_rows=PAGE, paged=paged, smaller_more=smaller_more)
    prompts = _prompts(1, 200)
    assert tie_out.pass_size_checks(larger, smaller, prompts).ok
    mine, theirs = larger.state.layers[1], smaller.state.layers[1]
    positions = tuple(cache.pages * cache.page if hasattr(cache, "pool") else cache.k.shape[2] for cache in (mine, theirs))
    assert type(mine) is not type(theirs) and positions == held, "a paged cache and a plain one"
    both, longest = min(held), max(held)
    prompt_pass = QwenDense.prompt_pass

    def writes_at(position):
        def spoil(state, before):
            row = torch.full((1, 2, 8), 0.5, dtype=torch.bfloat16)  # one key row and one value row of the sequence
            # into the cache that holds the position: that of the larger passes, and behind its end that of the smaller ones, reset by then
            (state if position < held[0] else smaller.state).layers[1].write(position, row, row)

        return spoil

    behind, past = "layer 1 (a row behind the prompt)", "layer 1 (a row behind the prompt, past the end of the other cache)"
    for position, where in ((199, "layer 1"), (200, behind), (both - 1, behind), (both, past), (longest - 1, past)):
        monkeypatch.setattr(QwenDense, "prompt_pass", _wrong_above(prompt_pass, PAGE, writes_at(position)))
        made = tie_out.pass_size_checks(larger, smaller, prompts)
        monkeypatch.setattr(QwenDense, "prompt_pass", prompt_pass)
        assert not made.ok and _failing(made) == ["attention cache"], (position, made.text())
        assert _line(made, "attention cache").endswith(f"and every row behind them, differ at {where}    FAIL"), (position, made.text())
    assert tie_out.pass_size_checks(larger, smaller, prompts).ok


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_a_row_of_a_part_that_is_wrong_at_the_larger_size_fails_the_first_new_token(monkeypatch):
    """Two sequences of 200 tokens, one pass against four.  A larger pass that hands back the logits of another sequence, or
    ids the head did not choose, leaves everything behind the prompt right: ``first new token`` -- the ids ``prefill``
    returned, the ids the state keeps and the row of every part end both sides share -- is the only line that sees
    it.  A prompt whose larger passes end where no smaller pass ends but behind the prompt shares that one row."""
    from model_samples import tie_out
    from model_samples.qwen_dense import QwenDense

    _, larger, smaller = _sessions(2, 210, rows=512, smaller_rows=2 * PAGE)
    prompts = _prompts(2, 200)
    prompt_pass = QwenDense.prompt_pass

    def other_logits(self, call, weights, state, ids, tokens):
        next_ids, logits = prompt_pass(self, call, weights, state, ids, tokens)
        return (next_ids, logits.roll(1, dims=0)) if tokens > PAGE else (next_ids, logits)

    def other_ids(self, call, weights, state, ids, tokens):
        next_ids, logits = prompt_pass(self, call, weights, state, ids, tokens)
        return (next_ids + 1, logits) if tokens > PAGE else (next_ids, logits)

    for wrong, where in ((other_logits, "the logits behind the part that ends at position 199"), (other_ids, "the ids prefill returned")):
        monkeypatch.setattr(QwenDense, "prompt_pass", wrong)
        checks = tie_out.pass_size_checks(larger, smaller, prompts)
        assert not checks.ok and _failing(checks) == ["first new token"], checks.text()
        assert _line(checks, "first new token").endswith(f"differ at {where}    FAIL"), checks.text()
    monkeypatch.setattr(QwenDense, "prompt_pass", prompt_pass)
    checks = tie_out.pass_size_checks(larger, smaller, prompts)
    assert checks.ok and "the row of every part end both sides share, 1 of 1 (" in _line(checks, "first new token"), checks.text()

    # two calls of 30 and 170 tokens: the larger side's parts end at 63 and 199, the smaller side's at 63, 127, 191 and 199
    calls = [[prompt[:30] for prompt in prompts], [prompt[30:] for prompt in prompts]]
    checks = tie_out.pass_size_checks(larger, smaller, calls)
    assert checks.ok and checks.lines[0].endswith("fed as 30 + 34 + 136 tokens against 30 + 34 + 2 x 64 + 8 tokens; 2 layers)"), checks.text()
    assert "the parts of both sides are those of the route's rule for 2 calls, at up to 256 and up to 64 tokens" in _line(checks, "parts")
    assert "the row of every part end both sides share, 3 of 3 (" in _line(checks, "first new token"), checks.text()


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_a_record_that_does_not_end_with_the_prompt_fails_the_first_new_token(monkeypatch):
    """The row behind the prompt -- the first new token -- is the row of the last part of either side.  A larger side whose
    record keeps the part in front of it alone, on a prompt of 300 tokens fed as 256 + 44 against 4 x 64 + 44: the
    one part end the two records still share is in front of the prompt's end, so ``first new token`` would compare
    a row that is not the first new token's.  The line fails and says where either record ends; ``parts`` fails too,
    since the record's parts are no longer those of the rule; the lines of the state hold."""
    from model_samples import loop, tie_out

    _, larger, smaller = _sessions(1, 310, rows=256, smaller_rows=PAGE)
    prompts = _prompts(1, 300, seed=3)
    feed = loop.Session._feed_parts

    def last_part_not_kept(self, ids, parts, python=False):
        next_ids = feed(self, ids, parts, python)
        if self is larger:
            self.prompt_record.parts.pop()
        return next_ids

    monkeypatch.setattr(loop.Session, "_feed_parts", last_part_not_kept)
    checks = tie_out.pass_size_checks(larger, smaller, prompts)
    assert not checks.ok and _failing(checks) == ["parts", "first new token"], checks.text()
    assert checks.lines[0].endswith("a prompt of 300 tokens fed as 256 tokens against 4 x 64 + 44 tokens; 2 layers)"), checks.lines[0]
    assert _line(checks, "first new token").endswith(
        "the row behind the prompt is not a row of both sides: the parts of the larger passes end behind 256 tokens, those of the smaller ones behind "
        "300, the prompt has 300    FAIL"
    ), checks.text()
    monkeypatch.setattr(loop.Session, "_feed_parts", feed)
    checks = tie_out.pass_size_checks(larger, smaller, prompts)
    assert checks.ok and "the row of every part end both sides share, 2 of 2 (" in _line(checks, "first new token"), checks.text()


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_an_error_both_sizes_share_is_what_the_decode_steps_see(monkeypatch):
    """What the comparison of two sizes cannot see: a pass that is wrong in the same way at every size.  A pass that leaves
    the final-norm row of the token in front of its last one does so at 200 rows and at 8, so the two sizes agree
    byte for byte -- and the comparison against decode steps at the smaller size fails ``last rows``.  That is why a
    pass of up to 1,024 rows stays held to the decode steps of its tokens, and a larger pass to passes of that size."""
    from model_samples import tie_out
    from model_samples.qwen_dense import QwenDense

    decode, larger, smaller = _sessions(1, 210, rows=256, smaller_rows=PAGE)
    prompts = _prompts(1, 200)
    spoil = WRONG_AT_SIZE["the final-norm rows of another token"][0]
    monkeypatch.setattr(QwenDense, "prompt_pass", _wrong_above(QwenDense.prompt_pass, 0, spoil))
    sizes = tie_out.pass_size_checks(larger, smaller, prompts)
    assert sizes.ok and set(_verdicts(sizes).values()) == {"PASS"}, sizes.text()
    steps = tie_out.prompt_checks(smaller, decode, prompts)
    assert not steps.ok and _failing(steps) == ["last rows"], steps.text()


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_a_border_of_the_larger_passes_off_by_one_fails_the_parts_line(monkeypatch):
    """A larger side that cuts a prompt of 300 tokens at 255 where its rule has 256.  On the reference stack every part
    leaves the bytes of its tokens, so no byte line can see it: the ``parts`` line holds the parts of either side
    against the rule written out a second time, and fails alone."""
    from model_samples import loop, tie_out

    _, larger, smaller = _sessions(1, 310, rows=256, smaller_rows=PAGE)
    prompts = _prompts(1, 300, seed=3)
    cut = loop.prompt_chunks
    monkeypatch.setattr(
        loop, "prompt_chunks", lambda position, tokens, chunk, page: [(0, 255), (255, 45)] if chunk == 256 else cut(position, tokens, chunk, page)
    )
    checks = tie_out.pass_size_checks(larger, smaller, prompts)
    assert not checks.ok and _failing(checks) == ["parts"] and "fed as 255 + 45 tokens against 4 x 64 + 44 tokens" in checks.lines[0], checks.text()
    monkeypatch.setattr(loop, "prompt_chunks", cut)
    assert tie_out.pass_size_checks(larger, smaller, prompts).ok


# ---------------------------------------------------------------------- where a pass runs on kernels
@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_the_byte_lines_are_reported_where_a_pass_runs_on_a_kernel(monkeypatch):
    """The byte lines are gated where both sides ran reference chains alone, read from the rows of their pass plans.  With a
    block of a pass on a kernel no band is declared here for the distance between two pass sizes: every byte line is
    ``REPORTED`` with the block and its key -- equal bytes included, a finite distance included -- and never prints
    ``PASS``; a value that is not finite fails its line.  The integer lines stay gated.  (A row of the plans of a
    session of the reference stack is given a kernel's key behind the load.)"""
    from model_samples import tie_out
    from model_samples.qwen_dense import QwenDense

    _, larger, smaller = _sessions(1, 210, rows=256, smaller_rows=PAGE)
    prompts = _prompts(1, 200)
    assert tie_out.pass_size_checks(larger, smaller, prompts).judged == 7  # also: the plans of the parts of this prompt exist
    for plan in larger.pass_plans.values():
        monkeypatch.setitem(plan.rows, "linear_attention.prompt", dataclasses.replace(plan.rows["linear_attention.prompt"], key="cudnn.gdn.prompt"))
    reason = "linear_attention.prompt of a pass runs on cudnn.gdn.prompt"
    checks = tie_out.pass_size_checks(larger, smaller, prompts)
    verdicts = _verdicts(checks)
    assert checks.ok and checks.judged == 2 and (verdicts["parts"], verdicts["position"]) == ("PASS", "PASS"), checks.text()
    assert [verdicts[name] for name in BYTE_LINES] == ["REPORTED"] * 5, "a line that cannot fail on a finite value never prints PASS"
    assert all(f"byte-identical (not gated: {reason})" in _line(checks, name) for name in BYTE_LINES), checks.text()

    prompt_pass = QwenDense.prompt_pass

    def planted(spoil):
        monkeypatch.setattr(QwenDense, "prompt_pass", _wrong_above(prompt_pass, PAGE, lambda state, before: spoil(state)))
        made = tie_out.pass_size_checks(larger, smaller, prompts)
        monkeypatch.setattr(QwenDense, "prompt_pass", prompt_pass)
        return made, _verdicts(made)

    off, verdicts = planted(lambda state: state.pass_hidden.add_(0.25))
    assert off.ok and off.judged == 2 and verdicts["last rows"] == "REPORTED", off.text()
    assert "the final-norm row of every sequence differ (largest distance 0.2" in _line(off, "last rows") and f"; {reason})" in _line(off, "last rows")

    def nan_in_the_state(state):
        state.layers[0].state[1, 0, 0, 0] = float("nan")

    def infinite_last_row(state):
        state.pass_hidden[0, 3] = float("inf")

    for spoil, failing in ((nan_in_the_state, "recurrent state"), (infinite_last_row, "last rows")):
        astray, verdicts = planted(spoil)
        assert not astray.ok and _failing(astray) == [failing] and "hold a value that is not finite" in _line(astray, failing), astray.text()


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_the_byte_lines_are_reported_where_a_part_of_one_token_is_a_decode_step_on_kernels():
    """Every block of a pass of these sessions is a reference chain, so a session of a provider stack whose prompt goes
    through passes alone is held byte for byte: seven gated lines.  A part of one token is a decode step of the
    session's own stack: with one on either side the byte lines are reported, and the reason is on the line.  (The
    decode step of the smaller side is on provider rows served by stand-ins that run the reference's own arithmetic:
    its plan names kernels, the bytes are equal on any host.)"""
    from model_samples import tie_out

    _, larger, smaller = _sessions(1, 210, rows=256, smaller_rows=PAGE, smaller_more={"stack": "fe-cublas"}, kernels="smaller")
    assert smaller.step_kernels() and larger.step_kernels() == []
    checks = tie_out.pass_size_checks(larger, smaller, _prompts(1, 200))
    assert checks.ok and checks.judged == 7 and set(_verdicts(checks).values()) == {"PASS"}, checks.text()
    mixed = tie_out.pass_size_checks(larger, smaller, _prompts(1, 193))  # the smaller side: three passes of a page and one token
    verdicts = _verdicts(mixed)
    assert mixed.ok and mixed.judged == 2 and (verdicts["parts"], verdicts["position"]) == ("PASS", "PASS"), mixed.text()
    assert mixed.lines[0].endswith("fed as 193 tokens against 3 x 64 tokens + 1 decode step; 2 layers)"), mixed.lines[0]
    assert [verdicts[name] for name in BYTE_LINES] == ["REPORTED"] * 5
    assert all("byte-identical (not gated: a part of one token is a decode step on kernels)" in _line(mixed, name) for name in BYTE_LINES)


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_the_byte_gate_of_a_part_of_one_token_is_read_from_its_plan_and_not_from_the_name_of_the_stack(monkeypatch):
    """What gates the byte lines where a side fed a part of one token is what that decode step ran on by its plan
    (``Session.step_kernels``), never the name of a stack.  Two sessions of a provider stack whose overrides put every
    block of the decode step on its reference row run reference chains alone: all seven lines are gated, and a larger
    pass that leaves its final-norm rows a little off fails ``last rows`` instead of being reported.  The other way
    round, a session named for the reference stack whose decode step is on provider rows is not gated byte for byte:
    its lines are ``REPORTED``, never ``PASS``."""
    from model_samples import blocks, tie_out
    from model_samples.qwen_dense import QwenDense

    prompts = _prompts(1, 193)  # the smaller side: three passes of a page and one token
    on_reference_rows = {"stack": "fe-cublas", "overrides": blocks.parse_overrides(list(REFERENCE_ROWS))}
    _, larger, smaller = _sessions(1, 210, rows=256, smaller_rows=PAGE, more=on_reference_rows, smaller_more=on_reference_rows)
    assert (larger.stack, smaller.stack) == ("fe-cublas", "fe-cublas") and larger.step_kernels() == smaller.step_kernels() == []
    checks = tie_out.pass_size_checks(larger, smaller, prompts)
    assert checks.ok and checks.judged == 7 and set(_verdicts(checks).values()) == {"PASS"}, checks.text()
    assert checks.lines[0].endswith("fed as 193 tokens against 3 x 64 tokens + 1 decode step; 2 layers)"), checks.lines[0]
    prompt_pass = QwenDense.prompt_pass
    monkeypatch.setattr(QwenDense, "prompt_pass", _wrong_above(prompt_pass, PAGE, lambda state, before: state.pass_hidden.add_(0.25)))
    wrong = tie_out.pass_size_checks(larger, smaller, prompts)
    monkeypatch.setattr(QwenDense, "prompt_pass", prompt_pass)
    assert not wrong.ok and _failing(wrong) == ["last rows"], wrong.text()

    _, larger, smaller = _sessions(1, 210, rows=256, smaller_rows=PAGE, kernels="smaller")
    assert (larger.stack, smaller.stack) == ("reference", "reference") and len(smaller.step_kernels()) == 6
    named = tie_out.pass_size_checks(larger, smaller, prompts)
    verdicts = _verdicts(named)
    assert named.ok and named.judged == 2 and [verdicts[name] for name in BYTE_LINES] == ["REPORTED"] * 5, named.text()
    assert all("byte-identical (not gated: a part of one token is a decode step on kernels)" in _line(named, name) for name in BYTE_LINES)


# ---------------------------------------------------------------------- the checks of a run built for smaller passes
@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_the_checks_of_a_run_build_their_reference_session_for_the_rows_of_the_run(monkeypatch):
    """``tie_out.run_checks`` on a run of a session built for passes of 128 rows: a prompt of 200 tokens fed as 128 + 72 and
    four decode steps.  The reference session the checks build is on the route and built for the same rows of a pass
    -- its chunk, the rows of its prompt record and the working memory it counts for a pass are the run's, not those
    of the family's 8,192 rows.  Both replays feed the run's recorded parts."""
    from model_samples import loop, tie_out

    _, session, _ = _sessions(1, 212, rows=2 * PAGE, smaller_rows=None)
    ids = session.prefill(_prompts(1, 200))
    for _ in range(4):
        ids = session.step(ids)
    sized = (session.pass_rows, session.pass_chunk, session.prompt_record_rows(), session._pass_work_bytes())
    assert sized[:3] == (2 * PAGE, 2 * PAGE, 3) and session.prompt_record.parts == [(0, 128), (128, 72)]
    fed, feed = [], loop.Session._feed_parts
    monkeypatch.setattr(
        loop.Session, "_feed_parts", lambda self, ids, parts, python=False: fed.append((self, list(parts), python)) or feed(self, ids, parts, python)
    )
    checks = tie_out.run_checks(session, prompt_tokens=200)
    assert checks.ok and checks.lines[0] == "checks (1 sequence, 4 steps: 4 decode; behind a prompt of 200 tokens fed as 128 + 72 tokens)", checks.text()
    assert [(parts, python) for _, parts, python in fed] == [([(0, 128), (128, 72)], True)] * 2, "the run's replay and the reference stack's"
    reference = fed[1][0]
    assert reference is not session and (reference.stack, reference.prefill_route) == ("reference", ROUTE)
    assert (reference.pass_rows, reference.pass_chunk, reference.prompt_record_rows(), reference._pass_work_bytes()) == sized
    assert reference.pass_model.max_rows == 2 * PAGE and reference.model.pass_model().max_rows == ROWS, "a view of its own: the family's stays"


# ---------------------------------------------------------------------- what is refused
@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_what_is_refused_beyond_8192_rows():
    """Each refusal is a ``ValueError`` that names what is asked, in front of the first block call.  The pass itself
    (``QwenDense.prompt_pass``): 8,193 rows at one sequence, and one token per sequence too many at 2, 16 and 128
    sequences.  A plan of a pass of more rows declines by name.  ``prefill``: a prompt of 8,192 tokens past the
    capacity of its session.  The comparison of two sizes: a session that feeds decode steps, sessions that do not
    share a load, a second side whose passes are not the smaller ones, and a prompt both sides would feed in the same
    parts -- 70 tokens, in one call and in two, where the smaller passes have 1,024 rows: it would hold a pass to
    itself and print seven lines that hold nothing."""
    from model_samples import Session, TextIO, tie_out
    from model_samples.blocks import DeviceFacts, plan
    from model_samples.qwen_dense import configs
    from model_samples.state import DecodeState

    model = _tiny_model(KINDS)
    text = TextIO.synthetic(model.geometry.vocab)
    decode, larger, _ = _sessions(1, 80, smaller_rows=None)
    made = []

    def call(*arguments):
        made.append(arguments)
        raise AssertionError("a refused pass calls no block")

    for sequences, tokens in ((1, 8193), (2, 4097), (16, 513), (128, 65)):
        state = DecodeState(model.geometry.layer_kinds, sequences, 16, model.state_shapes(), "cpu")
        sentence = f"a prompt pass has 8,192 rows at most; {sequences} sequence{'s' if sequences > 1 else ''} x {tokens} tokens per sequence are {sequences * tokens:,}"
        with pytest.raises(ValueError, match=sentence):
            model.prompt_pass(call, larger.weights, state, torch.zeros(sequences * tokens, dtype=torch.int32), tokens)
        assert made == [] and state.position == 0 and state.pass_hidden is None, (sequences, tokens)

    # the plan of a pass: its rows end at 8,192, and a pass of more declines in front of the load
    passes = model.pass_model()
    table = configs.PROMPT_PROVIDERS
    assert plan(table, passes.regimes, DeviceFacts((10, 0)), 1, ROWS, "native", model=passes) is not None
    for sequences, tokens in ((1, 8193), (2, 4097), (128, 65)):
        with pytest.raises(NotImplementedError):
            plan(table, passes.regimes, DeviceFacts((10, 0)), sequences, tokens, "native", model=passes)

    # a prompt past the capacity: nothing is fed
    with pytest.raises(ValueError, match="the session was built for 80 positions per sequence; build it with a larger capacity"):
        larger.prefill(_prompts(1, ROWS))
    assert larger.state.position == 0 and larger.prompt_record.prompt is None

    # the comparison of two sizes
    decode, larger, smaller = _sessions(1, 80)
    prompts = _prompts(1, 70)
    with pytest.raises(ValueError, match="pass_size_checks compares two sessions on route prompt-pass"):
        tie_out.pass_size_checks(larger, decode, prompts)
    alone = Session(model, text, sequences=1, stack="reference", device="cpu", capacity=80, prefill=ROUTE, pass_rows=GATED_ROWS)
    with pytest.raises(ValueError, match=r"pass_size_checks compares two sessions of the same sequences on one load \(share=\), both loaded"):
        tie_out.pass_size_checks(larger, alone, prompts)
    for first, second in ((smaller, larger), (larger, larger)):
        with pytest.raises(ValueError, match="pass_size_checks holds the passes of a session to SMALLER passes: the first feeds up to "):
            tie_out.pass_size_checks(first, second, prompts)
    for calls, fed in ((prompts, "70 tokens"), ([[prompt[:30] for prompt in prompts], [prompt[30:] for prompt in prompts]], "30 + 34 + 6 tokens")):
        with pytest.raises(
            ValueError, match=f"a prompt of 70 tokens per sequence is fed as {re.escape(fed)} by both sessions, so a pass would be held to itself"
        ):
            tie_out.pass_size_checks(larger, smaller, calls)
    assert larger.prompt_record.prompt is None and smaller.prompt_record.prompt is None, "nothing was fed"
    assert (decode.state.position, larger.state.position, smaller.state.position) == (0, 0, 0), "refused in front of the first call"


# ---------------------------------------------------------------------- the memory of a pass of 8,192 rows
@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_the_memory_arithmetic_of_a_pass_of_8192_rows(monkeypatch):
    """The allowance of a pass on reference chains (``QwenDense.pass_bytes``) counts the widest reference multiply at the
    larger of its two moments.  At 1,024 rows that is the MLP down's weight chunk in its loop, about 1.2 GiB; from
    about 1,700 rows on the last line of the gate / up is more: the sums, their scaled copy and the bf16 result
    beside the operand, about 7.3 GiB at 8,192 rows where the loop's terms alone give 5.3 GiB.  It grows with the
    rows, is one number for 8,192 rows however they split into sequences, and the need of a run of one sequence
    carries it with a record of three rows at a context of 8,449 positions.  A session counts the largest pass it
    can feed -- one of 2,051 positions a pass of 2,051 rows, about 1.8 GiB -- and a run of several sessions counts
    ONE pass, the largest: they feed one after the other."""
    import model_samples
    from model_samples import blocks, loop
    from model_samples.qwen_dense import QwenDense

    full = QwenDense()
    g = full.geometry
    assert (g.hidden, g.mlp) == (5120, 17408)
    GiB = float(1 << 30)

    def moments(rows):
        gate_up = (8 * 8192 * g.hidden + 8 * rows * 8192 + 16 * rows * g.mlp + 10 * rows * g.hidden, 10 * rows * g.hidden + 36 * rows * g.mlp)
        down = (8 * g.hidden * g.mlp + 8 * rows * g.hidden + 8 * rows * g.hidden + 10 * rows * g.mlp, 10 * rows * g.mlp + 18 * rows * g.hidden)
        return gate_up, down, 20 * rows * g.hidden + 5 * rows * g.mlp

    gate_up, down, held = moments(ROWS)
    assert gate_up[1] > gate_up[0] and gate_up[1] > max(down), "at 8,192 rows: the last line of the gate / up"
    assert full.pass_bytes(1, 8192) == int(1.1 * (gate_up[1] + held))
    assert 7.2 < full.pass_bytes(1, 8192) / GiB < 7.35 and 5.2 < 1.1 * (max(gate_up[0], down[0]) + held) / GiB < 5.3
    assert full.pass_bytes(1, 8192) == full.pass_bytes(2, 4096) == full.pass_bytes(4, 2048) == full.pass_bytes(16, 512) == full.pass_bytes(128, 64)
    gate_up, down, held = moments(GATED_ROWS)
    assert down[0] > max(down[1], *gate_up) and full.pass_bytes(1, 1024) == int(1.1 * (down[0] + held)), "at 1,024 rows: the down's weight chunk"
    assert 1.1 < full.pass_bytes(1, 1024) / GiB < 1.3
    crossing = next(rows for rows in range(PAGE, ROWS + 1, PAGE) if moments(rows)[0][1] > moments(rows)[1][0])
    assert 1600 < crossing <= 1728, "the rows from which the last line of the gate / up is the most"
    sizes = [full.pass_bytes(1, rows) for rows in (2, 64, 1024, 1664, 1728, 2048, 4096, 8192)]
    assert sizes == sorted(sizes) and len(set(sizes)) == len(sizes)

    # through the sentence, on stated facts of a GPU: one sequence, a context an 8,192-token prompt and 256 new tokens fit in
    monkeypatch.setattr(blocks.DeviceFacts, "probe", classmethod(lambda cls, device: cls((10, 0), "stated device", 148, 0, 200 << 30)))
    text = model_samples.TextIO.synthetic(g.vocab)
    needs, sessions = {}, {}
    for route in loop.PREFILL_ROUTES:
        asked = []
        monkeypatch.setattr(blocks.Plan, "memory", lambda self, need, *more, asked=asked: asked.append(need) or "sentence")
        session = model_samples.Session(full, text, sequences=1, stack="reference", device="cuda:0", capacity=8449, prefill=route)
        assert session.plan_table().splitlines()[-1].strip() == "sentence"
        needs[route], sessions[route] = asked[0], session
    routed = sessions[ROUTE]
    assert (routed.pass_chunk, routed.prompt_record_rows()) == (ROWS, 3)
    assert needs[ROUTE] - needs["decode-step"] == routed._pass_bytes() == full.prompt_record_bytes(1, 3) + full.pass_bytes(1, ROWS)
    assert "prompt passes of up to 8,192 tokens per sequence" in routed.plan_table() and "1 sequence x 8192 tokens per sequence" in routed.plan_table()

    # a session of fewer positions than a full chunk: the largest pass it can feed has as many rows as it has positions
    stated = dict(sequences=1, stack="reference", device="cuda:0")
    short = model_samples.Session(full, text, capacity=2051, prefill=ROUTE, **stated)
    assert short.pass_chunk == ROWS and short._pass_work_bytes() == full.pass_bytes(1, 2051) and 1.7 < short._pass_work_bytes() / GiB < 1.9
    assert short._pass_bytes() == full.prompt_record_bytes(1, 2) + full.pass_bytes(1, 2051)
    # two sessions of the route on one load, one built for passes of 1,024 rows: the record of each, and ONE pass -- the largest
    asked = []
    monkeypatch.setattr(blocks.Plan, "memory", lambda self, need, *more: asked.append(need) or "sentence")
    for route in ({"prefill": ROUTE}, {}):
        first = model_samples.Session(full, text, capacity=8449, **route, **stated)
        sized = {"pass_rows": GATED_ROWS} if route else {}
        second = model_samples.Session(full, text, capacity=8449, share=first, **route, **sized, **stated)
        first.plan_table([second])
        if route:
            passes = (first._pass_work_bytes(), second._pass_work_bytes())
            records = first._pass_record_bytes() + second._pass_record_bytes()
    assert passes == (full.pass_bytes(1, ROWS), full.pass_bytes(1, GATED_ROWS)) and records == full.prompt_record_bytes(1, 3) + full.prompt_record_bytes(1, 10)
    assert asked[0] - asked[1] == records + max(passes), "not the sum of the two passes"


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_the_memory_sentence_of_the_largest_pass_on_a_gpu_of_16_gib(monkeypatch):
    """The run of the GPU cell of the largest pass -- two layers of the published widths, one sequence of 8,192 tokens as ONE
    pass and, in a second session on the same load, as eight passes of 1,024 rows -- through the memory sentence, on stated
    facts of a GPU of 16 GiB.  The sentence asks for about 11.1 GiB.  With the GPU to itself the run is let through.
    Where other processes hold part of the GPU, so that less is free than the run needs, it is declined before anything is
    loaded, by a ``NotImplementedError`` that names the stack, the need, what is free and what to do; on a GPU that has
    less in total the sentence says so, and does not ask for memory to be freed.  The sentence reads what is free when the
    run is planned and nothing later: a reading that two runs planned side by side share lets both through, which is why
    the GPU cells of this pass take the GPU alone."""
    import model_samples
    from model_samples import blocks
    from model_samples.qwen_dense import QwenDense

    GiB = 1 << 30
    model = QwenDense.reduced()
    text = model_samples.TextIO.synthetic(model.geometry.vocab)
    stated = [16 * GiB, 15 * GiB]  # the GPU in total, and what is free on it when the run is planned
    monkeypatch.setattr(blocks.DeviceFacts, "probe", classmethod(lambda cls, device: cls((12, 0), "stated device", 84, *stated)))

    def planned():
        common = dict(sequences=1, stack="reference", device="cuda:0", capacity=ROWS + 14)
        session = model_samples.Session(model, text, prefill=ROUTE, **common)
        smaller = model_samples.Session(model, text, share=session, prefill=ROUTE, pass_rows=GATED_ROWS, **common)
        try:
            return session.plan_table([smaller]).splitlines()[-1].strip(), session, smaller
        except NotImplementedError as declined:
            assert session.weights is None and smaller.weights is None, "declined before anything is loaded"
            return str(declined), session, smaller

    need = "needs about 11.1 GiB on this GPU for 1 and 1 sequences, one count after the other"
    sentence, session, smaller = planned()
    assert sentence == f"this stack {need}; 15.0 GiB are free", "the GPU to itself: beside the contexts of idle workers the run fits"
    assert (session.pass_chunk, smaller.pass_chunk) == (ROWS, GATED_ROWS) and session._pass_work_bytes() == model.pass_bytes(1, ROWS)
    assert 7.2 < session._pass_work_bytes() / GiB < 7.35, "of the need, the working memory of ONE pass of 8,192 rows"
    fix = "free memory on this GPU, or select another one with CUDA_VISIBLE_DEVICES"
    stated[1] = 11 * GiB  # another process holds 5 GiB: just below the need
    assert planned()[0] == f"stack reference {need}; 11.0 GiB are free: {fix}"
    stated[1] = GiB // 2  # what two other runs leave once they have allocated
    assert planned()[0] == f"stack reference {need}; 0.5 GiB are free: {fix}"
    stated[:] = [8 * GiB, 8 * GiB - (GiB >> 6)]  # a GPU that has less in total than the run needs
    assert planned()[0] == f"stack reference {need}; this GPU has 8.0 GiB in total: the run does not fit on it (CUDA_VISIBLE_DEVICES selects another GPU)"
