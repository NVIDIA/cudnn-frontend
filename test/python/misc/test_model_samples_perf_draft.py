# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-only tests of the performance mode of a run with draft tokens (``samples/models/model_samples/perf_draft.py``,
``run.py --perf --draft-tokens N``).

* A request: the prompt, the first new token, then steps of speculative decoding with nothing but the loop inside -- per
  step one ``speculate``, ONE host read, the host's count and ``accept`` -- and where every stamp stands.
* The statistics, on requests written out here: the rate is formed from the time per new token, never from a step.
* The mode: the warm-up and the timed requests come first, the traced request and the first profiler pass behind the
  last timed one; a run says that its steps are launched from Python, calls itself ``orientation`` for it, and prints
  no rate for a reduced model; the file is strict JSON of the mode's own schema with a definition beside every number.
* A timed request that does not give the checked request's tokens: no rate, and the run fails.
* The flags: ``--perf`` with draft tokens is the mode, and what does not apply beside it is refused by its sentence.

The sessions run the seeded tiny model and its seeded drafter on the reference stack, on the CPU.  No GPU, no weights."""

import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

pytestmark = [pytest.mark.L0, pytest.mark.cpu_only_test]

MODELS = Path(__file__).resolve().parents[3] / "samples" / "models"
GIB = 2**30


@pytest.fixture(scope="module", autouse=True)
def helper_layer():
    """``samples/models`` on ``sys.path`` for this module only: the path and every ``model_samples`` module leave with it."""
    sys.path.insert(0, str(MODELS))
    yield
    sys.path.remove(str(MODELS))
    for name in [n for n in sys.modules if n == "model_samples" or n.startswith("model_samples.")]:
        del sys.modules[name]


def _tiny_model(reduced=True):
    from model_samples.qwen_dense import Geometry, QwenDense

    geometry = Geometry(
        layer_kinds=("linear_attention", "full_attention"),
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
    return QwenDense(geometry, reductions=("tiny geometry",) if reduced else ())


def _session(drafted=3, limit=13, prompt=4, reduced=True):
    """A session with a seeded drafter on the reference stack, on the CPU, loaded; the prompt; the plain run's tokens; and
    the table of the scheduled drafts as a seeded run builds it before its first step: ``[new tokens so far - 1, count]``
    -> the drafted tokens of a step that keeps ``count`` of them."""
    from model_samples import Session, TextIO, tie_out
    from model_samples.qwen_dense import QwenDenseDrafter

    model = _tiny_model(reduced)
    text = TextIO.synthetic(model.geometry.vocab)
    common = dict(sequences=1, stack="reference", device="cpu", capacity=prompt + limit + drafted)
    plain = Session(model, text, **common)
    session = Session(model, text, share=plain, draft_tokens=drafted, drafter=QwenDenseDrafter.seeded(model), **common)
    plain.plan_table([session])
    plain.load()
    session.load()
    generator = torch.Generator().manual_seed(1)
    ids = torch.randint(0, model.geometry.vocab, (prompt,), generator=generator)
    step = plain.prefill([ids])
    stream = plain.read(step)
    for _ in range(limit + drafted - 2):
        step = plain.step(step)
        stream += plain.read(step)
    plain.reset(fresh=True)
    vocab = model.geometry.vocab
    table = [[tie_out.forced_drafts(stream[done:], count, drafted, vocab) for count in range(drafted + 1)] for done in range(1, limit)]
    return session, ids, stream, torch.tensor(table, dtype=torch.int32)


class _Clock:
    """A clock that counts its readings: reading ``n`` is ``n`` seconds, so a stamp says where it was taken."""

    def __init__(self, events):
        self.events, self.readings = events, 0

    def __call__(self):
        self.readings += 1
        self.events.append(("clock", self.readings))
        return float(self.readings)


def _logged(monkeypatch, session, events):
    """The four calls of the loop write their name into ``events``."""
    for name in ("prefill", "speculate", "read", "accept"):
        real = getattr(session, name)

        def call(*args, _real=real, _name=name, **more):
            events.append((_name,))
            return _real(*args, **more)

        monkeypatch.setattr(session, name, call)


def test_a_request_is_the_prompt_the_first_token_and_steps_of_one_host_read_each(monkeypatch):
    """One request of the mode, on a clock that counts.  It is the prompt and the read of the first new token, then per
    step the launch stamp, ``speculate``, the ONE host read, the host's count of the kept tokens, ``accept`` and the token
    stamp -- and nothing else.  With the drafts of a seeded run scheduled the tokens are the plain run's and the steps
    keep 0, 1, .., the count of draft tokens in turn; the tokens a last step yields behind the request's count are not
    emitted.  The figures of a request follow from its stamps alone."""
    from model_samples import perf_draft, sampling

    session, prompt, stream, forced = _session(drafted=3, limit=13)
    events = []
    _logged(monkeypatch, session, events)
    made = perf_draft.request(session, prompt, 13, sampling.accepted, forced, clock=_Clock(events))
    assert made.kind == "timed" and made.ids == stream[:13], "the plain run's tokens: every emitted token is the model's own"
    assert made.kept == [0, 1, 2, 3, 0, 1], "the schedule: 0 to 3 drafted tokens kept in turn"
    assert sum(count + 1 for count in made.kept) == 13 - 1 + 1, "the last step yields one token more than the request holds"
    step = [("clock",), ("speculate",), ("read",), ("accept",), ("clock",)]
    assert [event[:1] for event in events] == [("clock",), ("prefill",), ("read",), ("clock",)] + step * len(made.kept)
    assert (
        (made.t_request, made.t_first) == (1.0, 2.0) and made.t_launch == [3.0, 5.0, 7.0, 9.0, 11.0, 13.0] and made.t_token == [4.0, 6.0, 8.0, 10.0, 12.0, 14.0]
    )
    assert made.steps_ms() == [2000.0] * 6, "between the host reads of two consecutive steps; the first one from the first new token's"
    assert made.time_per_output_token_ms() == (14.0 - 2.0) * 1e3 / 12, "(last step on the host - first new token on the host) / (new tokens - 1)"
    assert made.time_to_first_token_ms() == 1000.0 and len(made.ids_digest()) == 64

    # the drafter's own proposals (a run on a checkpoint): nothing is forced, and what a step keeps is what the comparison says
    session.reset(fresh=False, recorded=False)
    own = perf_draft.request(session, prompt, 6, sampling.accepted, None, "warm-up")
    assert own.kind == "warm-up" and own.ids == stream[:6] and all(0 <= count <= 3 for count in own.kept), "greedy verification: the plain run's tokens again"
    # a request of one new token has no step
    session.reset(fresh=False, recorded=False)
    one = perf_draft.request(session, prompt, 1, sampling.accepted, forced)
    assert one.ids == stream[:1] and one.kept == [] and one.t_launch == [] and one.steps_ms() == []


def _made(kind, first, tokens, kept, request=0.0):
    """A request written out: the stamp of its first new token, of the host read of every step, and what each step kept."""
    from model_samples import perf_draft

    ids = list(range(1 + sum(count + 1 for count in kept)))
    return perf_draft.Request(kind, request, first, [t - 0.001 for t in tokens], list(tokens), ids, list(kept))


def test_the_rate_is_formed_from_the_time_per_new_token_and_never_from_a_step():
    """The statistics of two requests written out.  Each has 10 new tokens behind its first in 4 steps: the one over 80 ms,
    8 ms per new token, the other over 120 ms, 12 ms.  The run's value is the median over its requests, 10 ms: the rate
    is 100 tokens/s, not the 40 the median step of 25 ms would give.  The spread is the requests'; the steps, the tokens
    a step yields and the kept counts are pooled; every entry carries its definition and its unit, and a run that prints
    no rate carries the reason in its place."""
    from model_samples import perf_draft

    first = _made("timed", 1.000, [1.020, 1.040, 1.060, 1.080], [1, 2, 3, 0], request=0.5)  # 4 steps, 2 + 3 + 4 + 1 = 10 tokens behind the first
    second = _made("timed", 2.000, [2.030, 2.060, 2.090, 2.120], [1, 2, 3, 0], request=1.6)
    assert first.time_per_output_token_ms() == pytest.approx(8.0) and second.time_per_output_token_ms() == pytest.approx(12.0)
    stats = perf_draft.statistics_of([first, second], 3, "")
    assert set(stats) == set(perf_draft.DEFINITIONS) and all(stats[key]["definition"] == perf_draft.DEFINITIONS[key][1] for key in stats)
    assert all(stats[key]["unit"] == perf_draft.DEFINITIONS[key][0] for key in stats)
    tpot, rate = stats["time_per_output_token"], stats["decode_rate"]
    assert (
        tpot["value"] == pytest.approx(10.0)
        and tpot["n"] == 2
        and tpot["per_request"] == pytest.approx([8.0, 12.0])
        and tpot["spread_percent"] == pytest.approx(40.0)
    )
    assert rate["value"] == pytest.approx(100.0) and rate["reason"] is None and rate["draft_tokens"] == 3 and rate["unit"] == "tokens/s"
    assert stats["step"]["median"] == pytest.approx(25.0) and stats["step"]["n"] == 8, "the steps of both requests, pooled: four of 20 ms, four of 30 ms"
    assert 1e3 / stats["step"]["median"] == pytest.approx(40.0), "a step yields one to four tokens: its reciprocal is not the rate"
    assert stats["tokens_per_step"]["value"] == pytest.approx(2.5) and stats["kept_per_step"]["value"] == pytest.approx(1.5)
    assert stats["kept_per_step"]["counts"] == {"0": 2, "1": 2, "2": 2, "3": 2} and stats["kept_per_step"]["of"] == 3
    assert stats["time_to_first_token"]["value"] == pytest.approx(450.0) and stats["time_to_first_token"]["per_request"] == pytest.approx([500.0, 400.0])
    silent = perf_draft.statistics_of([first, second], 3, "not printed: a reason")
    assert silent["decode_rate"]["value"] is None and silent["decode_rate"]["reason"] == "not printed: a reason"
    assert silent["time_per_output_token"]["value"] == pytest.approx(10.0), "the times stay in the file"


def _mode(monkeypatch, tmp_path, drafted=3, steps=12, requests=2, warmup=4, reduced=True, scheduled=True, accepted=None, name="report.json", **more):
    """One run of the mode behind a checked request, on the CPU: ``(outcome, the lines it said, the events of the session,
    the report file's path)``.  The checked request is made here as the program makes it, with the loop of the mode.
    ``more``: further arguments of the mode's ``run``; ``said=`` is the list that takes the lines."""
    from model_samples import Environment, blocks, perf, perf_draft, sampling

    session, prompt, stream, forced = _session(drafted, steps + 1, reduced=reduced)
    forced = forced if scheduled else None
    checked = perf_draft.request(session, prompt, steps + 1, sampling.accepted, forced, "checked")
    events, said = [], more.pop("said", [])
    real_reset, real_trace, real_request = session.reset, session.trace, perf_draft.request

    def reset(fresh=True, recorded=True):
        events.append(("reset", fresh, recorded))
        return real_reset(fresh=fresh, recorded=recorded)

    def trace(steps_traced, records=None):
        events.append(("trace", steps_traced))
        return real_trace(steps_traced, records)

    def request(*args, **more):
        made = real_request(*args, **more)
        events.append((made.kind, len(made.ids)))
        return made

    monkeypatch.setattr(session, "reset", reset)
    monkeypatch.setattr(session, "trace", trace)
    monkeypatch.setattr(perf_draft, "request", request)
    facts = blocks.DeviceFacts((10, 0), "stated device", 148, 180 * GIB, 80 * GIB)
    environment = Environment("1.36.0", "1.36.0", True, "0123456789ab", "2.13.0", "4.8.0")
    report = tmp_path / name
    outcome = perf_draft.run(
        session,
        prompt,
        (checked.ids, checked.kept),
        perf.Protocol(warmup, steps, requests),
        sampling.accepted if accepted is None else accepted,
        lambda *lines, **more: said.extend("\n".join(lines).splitlines() if lines else [""]),
        name="qwen_dense, reduced model" if reduced else "a-checkpoint",
        facts=facts,
        environment=environment,
        report=str(report),
        held=True,
        judged=0,
        forced=forced,
        traced_steps=4,
        real=not reduced,
        source="the seeded prompt",
        **more,
    )
    return outcome, said, events, report


def test_no_profiler_before_the_last_timed_request_and_the_run_says_its_steps_are_launched_from_python(monkeypatch, tmp_path):
    """The mode on the seeded tiny model, 3 draft tokens.  Its order: the state zeroed in place and nothing recorded, the
    warm-up request, every timed request behind a zeroing of its own; then -- behind the last timed request -- the state
    zeroed with the recorder on, the traced request and the one profiler pass.  The screen says that every step is
    launched from Python, on a line of its own and as a reason of the record class, which is ``orientation``; a reduced
    model prints no rate and says why; no line is wider than 110 characters.  The file is the screen's data."""
    from model_samples import perf, perf_draft

    outcome, said, events, report = _mode(monkeypatch, tmp_path)
    assert events == [
        ("reset", False, False),
        ("warm-up", 5),
        ("reset", False, False),
        ("timed", 13),
        ("reset", False, False),
        ("timed", 13),
        ("reset", False, True),
        ("traced", 13),
        ("trace", 4),
    ], "the profiler's one pass is the last thing the session does: no timed request stands behind it"
    assert outcome.passed and outcome.unwritten == "" and outcome.unobserved == "the traced pass kept no launch records"
    assert said[0] == (
        "[02] performance mode: a warm-up request, 2 timed requests of 13 new tokens, then a traced request and the kernel check on its first "
        "steps; the report follows"
    )
    start = said.index("cuDNN Frontend model sample: decode performance report with 3 draft tokens")
    screen = said[start:]
    assert all(len(line) <= perf.WIDTH for line in screen), [line for line in screen if len(line) > perf.WIDTH]
    assert screen[1].startswith("record class          orientation, not a number of record: reduced model;")
    record = " ".join(line.strip() for line in screen[1 : screen.index(next(line for line in screen if line.startswith("launch path")))])
    assert "; launched from Python;" in record and "; kernels not observed;" in record, record
    path = screen.index(next(line for line in screen if line.startswith("launch path")))
    told = " ".join(" ".join(screen[path : screen.index(next(line for line in screen if line.startswith("scope ")))]).split())
    assert told == "launch path " + perf_draft.FROM_PYTHON and "no figure of this report is a controlled figure" in told
    assert "model       qwen_dense, reduced model, 2 layers | 1 sequence | greedy verification of the drafted tokens" in screen
    assert "protocol    warm-up 5 new tokens | timed 13 new tokens x 2 requests, end token ignored" in screen
    assert "            launched from Python, not captured" in screen
    assert "checks      the checked request, against decode steps of the same tokens and against the reference: PASS" in screen
    assert "            timed requests give the checked request's tokens and kept counts: PASS" in screen
    assert "            kernels, traced steps: NOT OBSERVED (the traced pass kept no launch records)" in screen
    assert perf_draft.SCHEDULED == "not printed for a reduced model: its acceptance is scheduled, not measured"
    assert "decode rate           " + perf_draft.SCHEDULED in screen
    assert not any("tokens/s" in line for line in screen), "a reduced model prints no rate"
    assert any(line.startswith(" " * 22 + "step-to-step interval: reduced model: median ") for line in screen)
    assert " " * 22 + "new tokens per step: 2.00 (1.17 of 3 drafted tokens kept, scheduled)" in screen, "12 new tokens behind the first in 6 steps"
    first = next(line for line in screen if line.startswith("time to first token"))
    assert first.startswith("time to first token   reduced model: ") and "ms for a 4-token prompt" in first
    assert "plain decode          not run by this mode: --perf without draft tokens reports it, in a run of its own" in screen
    assert screen[-1] == "report file           report.json (every number, its definition, the protocol, the environment)"
    assert not any("speed-up" in line or "baseline" in line for line in screen)

    # the file: strict JSON, the mode's schema, a definition beside every statistic, no path of this machine
    written = report.read_text()
    data = json.loads(written, parse_constant=lambda name: pytest.fail(f"the file holds {name}"))
    assert data == json.loads(json.dumps(outcome.data)) and perf_draft.screen(data) == screen, "the screen is rendered from the file's data and nothing else"
    assert data["schema"] == perf_draft.SCHEMA == "model-sample-performance-draft/2" and data["kind"] == "run" and data["report_file"] == "report.json"
    assert "benchmark_card" in data and data["benchmark_card"] is None, "a run without a benchmark card says so in its file: a run of what was typed"
    assert str(tmp_path) not in written and os.sep + "home" + os.sep not in written
    assert data["record"] == {"class": "orientation", "reasons": data["record"]["reasons"], "timing_role": "orientation", "performance_claim_eligible": False}
    assert data["record"]["reasons"][:2] == ["reduced model", "fallback rows present"] or data["record"]["reasons"][:2] == [
        "reduced model",
        "launched from Python",
    ]
    protocol = data["protocol"]
    assert (protocol["draft_tokens"], protocol["new_tokens"], protocol["timed_requests"], protocol["warmup_new_tokens"]) == (3, 13, 2, 5)
    assert (protocol["launch_path"], protocol["launch_path_note"], protocol["acceptance"]) == ("python", perf_draft.FROM_PYTHON, "scheduled")
    assert protocol["stop_rule"] == "forced", "sessions that were not told to keep the end tokens out: the end token ignored, as the screen line says"
    # a file of this schema that holds no such field is rendered as a run that ignored the end token: the same screen
    before = json.loads(written)
    del before["protocol"]["stop_rule"]
    assert perf_draft.screen(before) == screen, "a file without protocol.stop_rule is rendered, with the words of a run that ignored the end token"
    assert protocol["prompt"]["tokens"] == 4 and protocol["prompt"]["source"] == "the seeded prompt" and len(protocol["prompt"]["ids_sha256"]) == 64
    assert set(data["statistics"]) == set(perf_draft.DEFINITIONS) and all(entry["definition"] and entry["unit"] for entry in data["statistics"].values())
    assert data["statistics"]["decode_rate"]["value"] is None and data["statistics"]["decode_rate"]["reason"] == perf_draft.SCHEDULED
    assert data["statistics"]["time_per_output_token"]["value"] > 0 and data["statistics"]["kept_per_step"]["counts"] == {"0": 4, "1": 4, "2": 2, "3": 2}
    kinds = [made["kind"] for made in data["requests"]]
    assert kinds == ["warm-up", "timed", "timed", "traced"] and all(made["t_request_s"] == 0.0 for made in data["requests"])
    timed = data["requests"][1]
    assert timed["kept"] == [0, 1, 2, 3, 0, 1] and timed["new_tokens"] == 13 and len(timed["t_token_s"]) == len(timed["t_launch_s"]) == 6
    assert all(launch < token for launch, token in zip(timed["t_launch_s"], timed["t_token_s"])) and timed["t_first_s"] < timed["t_launch_s"][0]
    assert len({made["ids_sha256"] for made in data["requests"][1:]}) == 1 and data["model"]["reduced"] and data["model"]["reductions"] == ["tiny geometry"]
    assert data["model"]["drafter_served_by"]["draft.token_choice"] == "torch.argmax+lookup" and data["environment"]["stack"] == "reference"
    # a report file is never written over: the same name again leaves the file as it is and says so
    again, said_again, _, _ = _mode(monkeypatch, tmp_path)
    assert again.unwritten.startswith("--perf-report report.json: ") and report.read_text() == written
    assert said_again[-1].startswith("report file           not written: --perf-report report.json: ")
    # a file of another schema is not this mode's
    with pytest.raises(
        ValueError, match=r"^a report file of schema 'model-sample-performance/5' is not read by this version of the performance mode with draft"
    ):
        perf_draft.screen({"schema": "model-sample-performance/5"})
    # nor is this mode's own file of the version before, which cannot say whether its run was the cell of a benchmark card
    before = {key: value for key, value in data.items() if key != "benchmark_card"}
    with pytest.raises(
        ValueError, match=r"^a report file of schema 'model-sample-performance-draft/1' is not read by this version .* 'model-sample-performance-draft/2'$"
    ):
        perf_draft.screen({**before, "schema": "model-sample-performance-draft/1"})


def test_a_report_with_draft_tokens_of_the_schema_before_is_refused_whichever_rule_of_a_forced_count_it_names(monkeypatch, tmp_path):
    """The schema before this one, ``model-sample-performance-draft/1``, was written by runs that ignored the end token
    -- without ``protocol.stop_rule``, then with the value ``forced`` -- and by runs that kept the end tokens out of the
    model's token choice.  This version reads none of the three: the name decides, and ``perf_draft.screen`` says so in
    one sentence on one line that names both schemas, whatever the file says of the rule.  This version's own file is
    rendered with the words of the rule it names, and one that holds no such field as a run that ignored the end
    token."""
    from model_samples import perf, perf_draft

    outcome, _, _, report = _mode(monkeypatch, tmp_path)
    data = json.loads(report.read_text())
    assert outcome.passed and data["schema"] == perf_draft.SCHEMA == "model-sample-performance-draft/2" and data["protocol"]["stop_rule"] == "forced"
    refusal = "a report file of schema 'model-sample-performance-draft/1' is not read by this version of the performance mode with draft tokens, "
    refusal += "which writes 'model-sample-performance-draft/2'"
    line = "protocol    warm-up 5 new tokens | timed 13 new tokens x 2 requests, {}"
    for rule, words in (
        (None, "end token ignored"),
        ("forced", "end token ignored"),
        ("forced, end tokens kept out of the token choice", "end tokens kept out"),
    ):
        file = json.loads(json.dumps(data))
        if rule is None:
            del file["protocol"]["stop_rule"]
        else:
            file["protocol"]["stop_rule"] = rule
        assert line.format(words) in perf_draft.screen(file), rule
        assert rule is None or perf.STOP_WORDS[rule] == words
        before = {key: value for key, value in file.items() if key != "benchmark_card"}  # the same run as the schema before wrote it
        before["schema"] = "model-sample-performance-draft/1"
        with pytest.raises(ValueError) as said:  # a KeyError is not one: it would pass through and fail the test
            perf_draft.screen(before)
        assert str(said.value) == refusal and "\n" not in str(said.value), rule


def test_a_model_that_is_not_reduced_prints_its_rate_and_still_calls_itself_orientation(monkeypatch, tmp_path):
    """The same run where the model is not a reduced one and nothing is scheduled: the drafter's own proposals, the kept
    counts measured.  The rate is printed -- under ``(orientation)``, the tokens per second formed from the time per new
    token -- and the record class is still ``orientation``: its first reason is not the model, and ``launched from
    Python`` is among them whatever else holds."""
    from model_samples import perf_draft

    outcome, said, events, report = _mode(monkeypatch, tmp_path, reduced=False, scheduled=False)
    assert outcome.passed, said[-30:]
    data = json.loads(report.read_text())
    assert data["record"]["class"] == "orientation" and "reduced model" not in data["record"]["reasons"] and "launched from Python" in data["record"]["reasons"]
    assert data["record"]["performance_claim_eligible"] is False and data["protocol"]["acceptance"] == "measured"
    rate, tpot = data["statistics"]["decode_rate"], data["statistics"]["time_per_output_token"]
    assert rate["reason"] is None and rate["value"] == pytest.approx(1e3 / tpot["value"])
    screen = said[said.index("cuDNN Frontend model sample: decode performance report with 3 draft tokens") :]
    at = next(index for index, line in enumerate(screen) if line.startswith("decode rate (orientation)   "))
    line = " ".join(" ".join(screen[at : at + 2]).split())  # the bracket moves to a line of its own where both do not fit one
    assert f"decode rate (orientation) {rate['value']:.1f} tokens/s with 3 draft tokens ({tpot['value']:.3f} ms per token; 2 requests within " in line, line
    assert any(line.strip().endswith("drafted tokens kept, measured)") for line in screen)
    assert not any("reduced model" in line for line in screen)
    assert perf_draft.screen(data) == screen
    # no plain run is made beside a checkpoint's run, so no token of this run is held against one: the report says so
    at = next(index for index, line in enumerate(screen) if line.startswith("plain decode   "))
    told = " ".join(" ".join(screen[at : at + 2]).split())
    assert told == "plain decode " + perf_draft.PLAIN + perf_draft.PLAIN_TOKENS == "plain decode " + data["plain_decode"], told
    assert told.endswith("in a run of its own, and the tokens of the two runs are not compared: on a checkpoint they may differ")
    # the text of the checked request of a checkpoint: nothing of it before the report; behind the report's last line one line
    # that says where it goes, and then the text, once
    import serving_options

    lines, written = [], []

    class Out:
        def write(self, text):
            written.append((len(lines), text))

        def flush(self):
            pass

    sink = serving_options.TextSink(streamed=False, stream=Out())
    _mode(monkeypatch, tmp_path, reduced=False, scheduled=False, name="text.json", said=lines, sink=sink, text="the text of the checked request")
    assert lines[-2].startswith("report file           text.json ")
    assert lines[-1] == "text out              the 13 new tokens of the checked request: goes to stdout after this report"
    assert written == [(len(lines), "the text of the checked request\n")], "once, behind the last line of the report"


def test_the_mode_calls_a_run_controlled_only_where_no_block_call_of_a_step_was_launched_from_python(monkeypatch, tmp_path):
    """What the mode calls its run is what the run observed, by a count.  The run of this module's session launches every
    step from Python: its requests count the block calls of their steps (``Request.from_python``, from
    ``Session.python_calls``), the file holds them, the launch path is ``python`` and the class ``orientation``.  The
    same data with the observation of a run whose steps were two replays -- no block call from Python, nothing
    written behind the second step, the drafter's own proposals verified, every condition of the plain mode met --
    renders the screen of a controlled run: the record class without a reason, the launch path in its captured
    sentence, the rate without ``(orientation)``.  One reason back, and it is an orientation figure again.  The
    captured sentence says what the time between two host reads holds: two replays and one host read, and -- where
    the timed requests verified scheduled tokens -- the copy of those tokens, which no recorded sequence holds."""
    from model_samples import perf, perf_draft

    outcome, said, events, report = _mode(monkeypatch, tmp_path, reduced=False, scheduled=False)
    data = json.loads(report.read_text())
    observed = data["protocol"]["from_python"]
    steps = [len(made["kept"]) for made in data["requests"][1:3]]
    assert observed["late_writes"] == [0, 0] and observed["block_calls"] == [count * (3 * 18 + 21) for count in steps], observed
    assert data["protocol"]["launch_path"] == "python" and data["protocol"]["launch_path_note"] == perf_draft.FROM_PYTHON
    assert data["record"]["class"] == "orientation" and "launched from Python" in data["record"]["reasons"]
    captured = json.loads(json.dumps(data))
    captured["record"] = {"class": perf.CONTROLLED, "reasons": [], "timing_role": "orientation", "performance_claim_eligible": False}
    captured["protocol"].update(launch_path="captured", launch_path_note=perf_draft.CAPTURED, from_python={"block_calls": [0, 0], "late_writes": [0, 0]})
    screen = perf_draft.screen(captured)
    assert all(len(line) <= perf.WIDTH for line in screen), [line for line in screen if len(line) > perf.WIDTH]
    assert screen[1] == "record class          controlled run in one process; a number of record is the median of 3 such runs"
    path = screen.index(next(line for line in screen if line.startswith("launch path")))
    told = " ".join(" ".join(screen[path : screen.index(next(line for line in screen if line.startswith("scope ")))]).split())
    assert told == "launch path " + perf_draft.CAPTURED and "no block call of a step was launched from Python" in told
    assert told.endswith(": the time between two host reads holds two replays and one host read")
    assert "            both parts of a step replayed, no block call from Python" in screen
    assert any(line.startswith("decode rate   ") for line in screen) and not any("(orientation)" in line for line in screen)
    captured["record"] = {**captured["record"], "class": "orientation", "reasons": [perf_draft.FORCED]}
    scheduled = perf_draft.CAPTURED + ", and the copy of the scheduled tokens into the window, launched from Python between the two replays"
    captured["protocol"]["launch_path_note"] = scheduled
    screen = perf_draft.screen(captured)
    assert all(len(line) <= perf.WIDTH for line in screen), [line for line in screen if len(line) > perf.WIDTH]
    record = " ".join(" ".join(screen[1 : screen.index(next(line for line in screen if line.startswith("launch path")))]).split())
    assert record == "record class orientation, not a number of record: scheduled tokens verified in the place of the drafter's proposals"
    path = screen.index(next(line for line in screen if line.startswith("launch path")))
    told = " ".join(" ".join(screen[path : screen.index(next(line for line in screen if line.startswith("scope ")))]).split())
    assert told == "launch path " + scheduled == "launch path " + perf_draft.CAPTURED + perf_draft.SCHEDULED_COPY
    assert any(line.startswith("decode rate (orientation)   ") for line in screen)
    # before the load the mode says what its session decided, and no more: no step recorded, its verify step alone, its drafter's passes too
    before = [perf_draft.line(perf.Protocol(1, 2, 1), 3, 4, recorded) for recorded in (None, False, True)]
    assert before[0] == perf_draft.line(perf.Protocol(1, 2, 1), 3, 4) and before[0].endswith("; every step is launched from Python")
    assert before[1].endswith("; a step is the drafter's passes launched from Python and one replay of the verify step, where this installation records it")
    assert before[2].endswith("; a step is two replays, of the drafter's passes and of the verify step, where this installation records them")


def test_one_block_call_of_a_step_from_python_ends_the_captured_launch_path_of_a_recording_session():
    """The launch path is formed from the count the timed requests observed, not from what the session recorded.  A
    session that recorded its verify step and whose timed requests launched no block call of a step from Python is
    ``captured``; the same session with block calls in ONE of its timed requests is ``python``, with their sum in the
    sentence and as a reason, beside the session's own reason for them; so is a run without a timed request, which
    observed nothing; and a session that recorded no step says that every step is launched from Python."""
    from types import SimpleNamespace

    from model_samples import perf_draft

    session = SimpleNamespace(recorded=object(), draft_reason="a block of the drafter's plan is on a row a recorded sequence cannot hold")
    replayed, partly = _made("timed", 1.000, [1.020, 1.040], [1, 2]), _made("timed", 2.000, [2.030, 2.060], [1, 2])
    partly.from_python = 1872
    assert perf_draft.launch_path(session, [replayed, replayed], forced=False) == ("captured", perf_draft.CAPTURED, [])
    path, note, reasons = perf_draft.launch_path(session, [replayed, partly], forced=False)
    assert path == "python" and reasons == ["launched from Python: 1,872 block calls of the steps of the timed requests"]
    assert note == perf_draft.PARTLY.format(calls="1,872", why=session.draft_reason) and note.startswith("1,872 block calls of the steps of the timed ")
    assert "(a block of the drafter's plan is on a row a recorded sequence cannot hold); the verify step is one replay" in note
    scheduled = perf_draft.launch_path(session, [partly, partly], forced=True)
    assert scheduled[0] == "python" and scheduled[2] == ["launched from Python: 3,744 block calls of the steps of the timed requests", perf_draft.FORCED]
    assert perf_draft.launch_path(session, [], forced=False)[0] == "python", "a run without a timed request observed no step"
    unrecorded = SimpleNamespace(recorded=None, draft_reason="")
    assert perf_draft.launch_path(unrecorded, [replayed], forced=False) == ("python", perf_draft.FROM_PYTHON, ["launched from Python"])


def test_a_timed_request_that_does_not_give_the_checked_requests_tokens_prints_no_rate(monkeypatch, tmp_path):
    """A defect planted in the host's count of the kept tokens of ONE step of the second timed request (it keeps one
    drafted token too many, so the request emits a token the model did not choose): the mode's own check names the
    request, the run does not pass, no rate is printed, and the reason is a reason of the record class.  The same defect
    in the traced request is named as the traced request's."""
    from model_samples import sampling

    def planted(at):
        calls = []

        def accepted(window, greedy):
            calls.append(1)
            kept = sampling.accepted(window, greedy)
            return kept + 1 if len(calls) == at and kept < 3 else kept

        return accepted

    # the warm-up request makes 3 steps (5 new tokens), a timed request 6: call 11 is the second step of the second timed request
    outcome, said, events, report = _mode(monkeypatch, tmp_path, reduced=False, accepted=planted(3 + 6 + 2))
    assert not outcome.passed
    data = json.loads(report.read_text())
    assert data["checks"]["timed_requests"] in ("FAIL (request 2, tokens)", "FAIL (request 2, kept counts)"), data["checks"]
    assert data["statistics"]["decode_rate"] == {
        **data["statistics"]["decode_rate"],
        "value": None,
        "reason": "not printed: the timed requests did not compute the checked request's tokens",
    }
    assert "a check did not hold" in data["record"]["reasons"]
    screen = said[said.index("cuDNN Frontend model sample: decode performance report with 3 draft tokens") :]
    assert any(line.strip().startswith("timed requests give the checked request's tokens and kept counts: FAIL (request 2, ") for line in screen)
    assert not any("tokens/s" in line for line in screen)
    assert "decode rate           not printed: the timed requests did not compute the checked request's tokens" in screen
    # the control: the same run without the defect passes and prints its rate
    clean, said_clean, _, _ = _mode(monkeypatch, tmp_path, reduced=False, name="clean.json")
    assert clean.passed and any("tokens/s" in line for line in said_clean)
    # the traced request: 3 + 6 + 6 steps are in front of it
    late, said_late, _, late_report = _mode(monkeypatch, tmp_path, reduced=False, accepted=planted(3 + 6 + 6 + 2), name="late.json")
    assert not late.passed and json.loads(late_report.read_text())["checks"]["timed_requests"].startswith("FAIL (traced request, ")
    assert "decode rate           not printed: the traced request did not compute the checked request's tokens" in said_late


def test_a_run_of_a_benchmark_card_with_draft_tokens_times_every_prompt_of_the_cell_once_a_round(monkeypatch, tmp_path):
    """The mode on the cell of a benchmark card with 3 draft tokens, three prompts, two rounds, the drafter's own proposals
    (as on a checkpoint).  The warm-up and the traced request are the first prompt's; a round is one timed request of
    every prompt, each behind a zeroing of its own.  The file's ``benchmark_card`` section names the card and the cell by
    their digests -- the draft tokens and the digest of their list in the protocol -- and holds per prompt the ids
    digest as run, the stop read from its new ids, and per round the span from the first new token to the last and the
    steps it took: tokens a step AND ms a step, which the count of new tokens alone does not give.  The cell's statistic
    is formed from those spans, the rate from it.  The new tokens of a timed request are those of its own prompt: three
    prompts make three lists, and with the cell's prompts in another order every list follows its prompt.  A prompt
    whose rounds made other tokens fails the run's second statement, and the rate with it; so does one whose rounds made
    the same tokens and kept other counts, by that reason.  The observation of the GPU and the launch path are formed
    over every timed request of the cell, not the first prompt's alone."""
    import hashlib
    import statistics

    import benchmark_card
    from model_samples import observe, perf, perf_draft, sampling

    first = torch.randint(0, 272, (4,), generator=torch.Generator().manual_seed(1))  # the prompt of this module's session
    others = [torch.tensor([7, 8, 9]), torch.tensor([200, 100])]
    listed = json.dumps(list(range(0, 272, 2))).encode()
    cell = {"prompts": ["p0", "p1", "p2"], "new_tokens": 13, "sampling": "greedy", "draft_tokens": 3, "statistic": "sum_of_spans"}
    cell["draft_list"] = {"file": "list.json", "sha256": hashlib.sha256(listed).hexdigest()}
    prompts = {f"p{index}": {"messages": [{"role": "user", "content": f"prompt {index}"}]} for index in range(3)}

    def run(directory, order=(0, 1, 2), **more):
        """The mode on the card written into ``directory``, the cell's prompts in ``order`` (the first one is the session's),
        the cell resolved and told its prompts as the program does."""
        directory.mkdir()
        (directory / "list.json").write_bytes(listed)
        held = {**cell, "prompts": [f"p{place}" for place in order]}
        (directory / "card.json").write_text(
            json.dumps({"format": "model-sample-benchmark-card/1", "name": "made-up", "prompts": prompts, "cells": {"drafted": held}})
        )
        resolved = benchmark_card.resolve(str(directory / "card.json"), "drafted")
        made = [[first, *others][place] for place in order]
        for index, ids in enumerate(made):
            resolved.ran(index, ids.tolist(), {})
        section = lambda rounds, missing: resolved.timed_result(rounds, (271,), missing)
        return _mode(monkeypatch, directory, reduced=False, scheduled=False, further=made[1:], card=section, **more)

    observed, section_of, paths, launch_path = [], observe.Observer.section, [], perf_draft.launch_path
    monkeypatch.setattr(observe.Observer, "section", lambda self, requests: observed.append(list(requests)) or section_of(self, requests))
    monkeypatch.setattr(perf_draft, "launch_path", lambda session, timed, forced: paths.append(list(timed)) or launch_path(session, timed, forced))
    outcome, said, events, report = run(tmp_path / "card")
    monkeypatch.setattr(observe.Observer, "section", section_of)
    monkeypatch.setattr(perf_draft, "launch_path", launch_path)
    # the observation of the GPU is cut over every request behind the sampler's start, in the order they ran, and the launch path is counted
    # over every timed request: two rounds of three prompts, not the two requests of the first prompt
    (bounds,), (counted,) = observed, paths
    assert [kind for kind, _, _ in bounds] == ["warm-up", *["timed"] * 6, "traced"] and [start for _, start, _ in bounds] == sorted(s for _, s, _ in bounds)
    assert [made.kind for made in counted] == ["timed"] * 6 and len({id(made) for made in counted}) == 6
    timed = [("reset", False, False), ("timed", 13)]
    assert events == [("reset", False, False), ("warm-up", 5)] + timed * 6 + [("reset", False, True), ("traced", 13), ("trace", 4)], "two rounds of three"
    written = report.read_text()
    data = json.loads(written, parse_constant=lambda name: pytest.fail(f"the file holds {name}"))
    assert outcome.passed and data == json.loads(json.dumps(outcome.data)) and str(tmp_path) not in written
    assert [made["kind"] for made in data["requests"]] == ["warm-up", "timed", "timed", "traced"], "the requests section is the first prompt's"
    block = data["benchmark_card"]
    assert (block["file"], block["card"], block["cell"], block["rounds"]) == ("card.json", "made-up", "drafted", 2)
    assert block["card_sha256"] == hashlib.sha256((tmp_path / "card" / "card.json").read_bytes()).hexdigest() and len(block["cell_sha256"]) == 64
    assert block["protocol"] == {
        "new_tokens": 13,
        "intervals": 12,
        "sampling": "greedy",
        "draft_tokens": 3,
        "draft_list_sha256": cell["draft_list"]["sha256"],
        "statistic": "sum_of_spans",
        "concurrency": 1,
    }
    assert (block["protocol"]["draft_tokens"], block["protocol"]["new_tokens"]) == (data["protocol"]["draft_tokens"], data["protocol"]["new_tokens"])
    assert [(prompt["id"], prompt["tokens"]) for prompt in block["prompts"]] == [("p0", 4), ("p1", 3), ("p2", 2)]
    for prompt, ids in zip(block["prompts"], [first, *others]):
        assert prompt["ids_sha256"] == hashlib.sha256(b"".join(int(token).to_bytes(4, "little") for token in ids)).hexdigest()
        assert (prompt["stop"]["new_ids"], prompt["intervals"], prompt["rounds_agree"]) == (13, 12, True) and len(prompt["span_ms"]) == 2
        steps = prompt["steps"]
        assert steps[0] == steps[1] and 3 <= steps[0] <= 12, "a step yields one to four tokens"
        assert prompt["tokens_per_step"] == 12 / steps[0] and prompt["ms_per_token"] == statistics.median(span / 12 for span in prompt["span_ms"])
        assert prompt["ms_per_step"] == statistics.median(span / steps[0] for span in prompt["span_ms"])
        assert prompt["ms_per_step"] == pytest.approx(prompt["ms_per_token"] * prompt["tokens_per_step"]), "a step's time is its tokens' time"
    head = block["prompts"][0]
    assert head["ids_sha256"] == data["protocol"]["prompt"]["ids_sha256"] and head["stop"]["new_ids_sha256"] == data["checks"]["new_tokens_sha256"]
    assert head["steps"] == [len(made["kept"]) for made in data["requests"][1:3]]
    for span, made in zip(head["span_ms"], data["requests"][1:3]):  # the first prompt's spans are those of the run's own timed requests
        assert span == pytest.approx((made["t_token_s"][-1] - made["t_first_s"]) * 1e3, abs=1e-6)
    value = sum(statistics.median(prompt["span_ms"]) for prompt in block["prompts"]) / 36
    assert list(block["statistics"]) == ["sum_of_spans"] and block["time_per_output_token_ms"] == pytest.approx(value)
    assert block["tokens_per_second"] == pytest.approx(1000 / value) and block["reason"] is None and block["every_request_made_the_cells_new_tokens"]
    screen = perf_draft.screen(data)
    at = next(index for index, line in enumerate(screen) if line.startswith("benchmark card  "))
    lines = " ".join(" ".join(screen[at:-2]).split())
    assert lines.startswith(f"benchmark card card.json, cell drafted: card sha256 {block['card_sha256'][:12]}, cell sha256 {block['cell_sha256'][:12]} "), lines
    assert f"3 prompts x 2 rounds of 13 new tokens: sum_of_spans {value:.3f} ms per token ({1000 / value:.1f} tokens/s)" in lines
    assert all(len(line) <= perf.WIDTH for line in screen) and screen == said[said.index(screen[0]) :][: len(screen)]

    # the new tokens of a timed request are its own prompt's: three lists, and in another order of the cell each follows its prompt
    tokens = [prompt["stop"]["new_ids_sha256"] for prompt in block["prompts"]]
    assert len(set(tokens)) == 3, "three prompts, three lists of new tokens"
    _, _, _, swapped_report = run(tmp_path / "swapped", order=(0, 2, 1))
    swapped = json.loads(swapped_report.read_text())["benchmark_card"]
    assert [prompt["id"] for prompt in swapped["prompts"]] == ["p0", "p2", "p1"] and swapped["cell_sha256"] != block[
        "cell_sha256"
    ], "another order: another cell"
    assert [prompt["stop"]["new_ids_sha256"] for prompt in swapped["prompts"]] == [tokens[0], tokens[2], tokens[1]]
    assert [prompt["ids_sha256"] for prompt in swapped["prompts"]] == [block["prompts"][place]["ids_sha256"] for place in (0, 2, 1)]

    # the first step of the second prompt's second round keeps another count than the comparison gave: its rounds are not one request
    warm, own, second, third = len(data["requests"][0]["kept"]), head["steps"][0], block["prompts"][1]["steps"][0], block["prompts"][2]["steps"][0]
    calls = []

    def planted(window, greedy):
        calls.append(1)
        kept = sampling.accepted(window, greedy)
        return (kept + 1) % 4 if len(calls) == warm + (own + second + third) + own + 1 else kept

    failed, said_failed, _, failed_report = run(tmp_path / "differs", accepted=planted)
    checks = json.loads(failed_report.read_text())
    assert not failed.passed and checks["checks"]["timed_requests"] == "FAIL (prompt 2 of the cell, its rounds)"
    reason = "not printed: the timed requests of one prompt did not compute one list of tokens"
    assert checks["statistics"]["decode_rate"]["reason"] == reason and f"decode rate           {reason}" in said_failed
    section = checks["benchmark_card"]
    assert (section["tokens_per_second"], section["reason"]) == (None, reason) and not any("tokens/s" in line for line in said_failed)
    one, two, three = section["prompts"]
    assert not two["rounds_agree"] or two["steps"][0] != two["steps"][1], "other tokens, or the same tokens in other steps"
    assert one["rounds_agree"] and three["rounds_agree"] and one["steps"] == [own, own] and three["steps"] == [third, third]

    # a step of the third prompt's second round keeps FEWER drafted tokens than the comparison gave: the tokens are the same, in one step
    # more -- its rounds made one list of tokens and kept two lists of counts, and the statement fails by that reason
    del calls[:]
    before = warm + (own + second + third) + own + second  # the calls in front of that request: the warm-up, round one, two prompts of round two
    lowered = []

    def fewer(window, greedy):
        calls.append(1)
        kept = sampling.accepted(window, greedy)
        if before < len(calls) <= before + third and kept and not lowered:
            lowered.append(len(calls))
            return kept - 1
        return kept

    slower, said_slower, _, slower_report = run(tmp_path / "fewer", accepted=fewer)
    checks = json.loads(slower_report.read_text())
    assert lowered, "a step of that request kept a drafted token"
    assert not slower.passed and checks["checks"]["timed_requests"] == "FAIL (prompt 3 of the cell, its rounds, kept counts)"
    reason = "not printed: the timed requests of one prompt did not keep one list of counts"
    assert checks["statistics"]["decode_rate"]["reason"] == reason and f"decode rate           {reason}" in said_slower
    section = checks["benchmark_card"]
    assert [prompt["rounds_agree"] for prompt in section["prompts"]] == [True, True, True], "one list of tokens per prompt: the counts alone differ"
    assert section["prompts"][2]["steps"] == [third, third + 1] and (section["tokens_per_second"], section["reason"]) == (None, reason)


def _sample_script(monkeypatch):
    """The sample's program as a module, for its own functions; what loading it changes in the process leaves with the test."""
    monkeypatch.setattr(sys, "path", list(sys.path))  # the program puts its folder, samples/models, on the path
    monkeypatch.setenv("KINETO_LOG_LEVEL", os.environ.get("KINETO_LOG_LEVEL", "6"))  # and sets a default for the profiler's log level
    spec = importlib.util.spec_from_file_location("model_sample_run_perf_draft", MODELS / "run.py")
    sample = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sample)
    return sample


def test_the_flags_of_the_mode_with_draft_tokens(monkeypatch, capsys):
    """``--perf`` beside ``--draft-tokens N`` (or a client's object) is the performance mode at that count: the mode's
    counts take their defaults, a request is the first new token and ``--perf-steps`` new tokens behind it, and the
    kernels are checked.  A flag of the mode without ``--perf``, and what does not apply beside it, is a usage error by
    its own sentence -- exit code 2, nothing on standard output."""
    sample = _sample_script(monkeypatch)
    args = sample._arguments(["--draft-tokens", "3", "--perf"])
    assert (args.drafting, args.draft_tokens, args.perf, args.check_kernels) == (True, 3, True, True)
    assert (args.perf_warmup, args.perf_steps, args.perf_requests, args.force_tokens) == (32, 256, 3, 257)
    args = sample._arguments(
        ["--draft-tokens", "5", "--perf", "--perf-steps", "64", "--perf-warmup", "16", "--perf-requests", "2", "--perf-clock-lock", "2000"]
    )
    assert (args.perf_warmup, args.perf_steps, args.perf_requests, args.force_tokens, args.perf_clock_lock) == (16, 64, 2, 65, 2000)
    config = '{"method": "mtp", "num_speculative_tokens": 1, "use_local_argmax_reduction": true}'
    assert sample._arguments(["--speculative-config", config, "--perf", "--perf-report", "one.json"]).perf_report == "one.json"
    assert not sample._arguments(["--draft-tokens", "3"]).perf, "without --perf it is the ordinary run with draft tokens"
    monkeypatch.setattr(sys, "argv", ["run.py"])  # the program's name in a usage error is its file's
    fixed = "--perf produces a fixed count: the first new token and --perf-steps new tokens behind it, none of them an end token; "
    for arguments, sentence in (
        (["--draft-tokens", "5", "--perf-steps", "8"], "--perf-steps: a flag of the performance mode; it needs --perf"),
        (
            ["--draft-tokens", "5", "--perf-warmup", "2", "--perf-report", "r.json"],
            "--perf-warmup, --perf-report: a flag of the performance mode; it needs --perf",
        ),
        (["--draft-tokens", "5", "--perf-clock-lock", "2000"], "--perf-clock-lock: a flag of the performance mode; it needs --perf"),
        (
            ["--draft-tokens", "5", "--perf", "--perf-trace-records", "100"],
            "--perf-trace-records: not with draft tokens; the traced request of such a run is held to its first recorded steps",
        ),
        (
            ["--draft-tokens", "5", "--perf", "--stack", "reference"],
            "--perf times a provider stack and holds it against the reference; --stack reference has no provider to time",
        ),
        (["--draft-tokens", "5", "--perf", "--force-tokens", "40"], fixed + "--force-tokens does not apply beside it"),
        (["--draft-tokens", "5", "--perf", "--max-tokens", "40"], fixed + "--max-tokens does not apply beside it"),
        (["--draft-tokens", "5", "--perf", "--prompt", "a", "--prompt", "b"], "--perf times one prompt; 2 were given (--prompt, --messages)"),
        (["--draft-tokens", "5", "--perf", "--perf-steps", "1"], "--perf-warmup and --perf-requests take positive integers, --perf-steps an integer from 2"),
        (["--draft-tokens", "5", "--perf", "--perf-requests", "0"], "--perf-warmup and --perf-requests take positive integers, --perf-steps an integer from 2"),
        (["--draft-tokens", "5", "--perf", "--perf-clock-lock", "0"], "--perf-clock-lock takes the declared SM clock in MHz, a positive integer"),
        (
            ["--draft-tokens", "5", "--perf", "--dump-census", "c.json"],
            "--dump-census: not with draft tokens; a plain run writes the launch records of a decode step",
        ),
    ):
        capsys.readouterr()
        with pytest.raises(SystemExit) as stop:
            sample._arguments(arguments)
        out, err = capsys.readouterr()
        assert stop.value.code == 2 and out == "" and err.startswith("usage: run.py ") and err.endswith(f"run.py: error: {sentence}\n"), (arguments, err[-400:])


def test_the_line_before_the_load_is_a_rule_and_counts():
    """What a run of the mode says before it loads anything: the requests it will make and their counts -- no time."""
    from model_samples import perf, perf_draft

    said = perf_draft.line(perf.Protocol(16, 64, 2), 5, 14)
    assert said == (
        "performance mode with 5 draft tokens: one checked request and its checks, one warm-up request of up to 17 new tokens, 2 timed requests "
        "of 65 new tokens each, one traced request and the kernel check on its first steps; a prompt of 14 tokens is 14 decode steps in front of "
        "each, every one but the first behind one pass of the drafter; every step is launched from Python"
    )
    assert perf_draft.line(perf.Protocol(1, 2, 1), 1, 3).startswith(
        "performance mode with 1 draft token: "
    ) and " 1 timed request of 3 new " in perf_draft.line(perf.Protocol(1, 2, 1), 1, 3)
    assert " ms" not in said and "tokens/s" not in said
