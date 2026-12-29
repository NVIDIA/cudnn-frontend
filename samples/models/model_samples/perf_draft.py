# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The performance mode of a model sample for a run with draft tokens: timed requests of the loop of speculative decoding,
the decode rate at one count of draft tokens, a report on the screen and a report file of its own schema.

A **step** of such a run is the drafter's passes, one verify step of the model and ONE host read; it keeps the drafted
tokens the model would have chosen itself and one more, so a step yields between one new token and one more than the
count of draft tokens.  A **timed request** is one prompt from a zero state, its first new token, then steps until the
request holds the mode's count of new tokens (the program's sessions keep the end tokens out of the model's token
choice: none of its tokens is one; ``protocol.stop_rule``, the value of the plain mode's report.  The drafter's
proposals are not touched: one may be an end token, and no step keeps it).  The program makes the checked request first --
the request of an ordinary run with draft tokens, with every check of such a run but the kernel check, and no profiler
pass -- and then hands the session to ``run``, which makes, in this order:

1. a **warm-up request** and the **timed requests**, each from the state zeroed in place -- the device synchronised
   behind the zeroing, outside every statistic -- with nothing but the loop inside: no recorder, no call log, no
   profiler, no text.  A child process samples the GPU beside them (``observe``);
2. the **traced request**: the request once more with the recorder on, then its first steps under the profiler
   (``Session.trace``) -- the first profiler pass of the process, behind the last timed request -- and the kernel
   check on them (``tie_out.kernel_check``);
3. the **checks after**: every timed request and the traced request produced the checked request's token ids and kept
   the same count at every step; the stored weights still hold the bytes of their load;
4. the report: one data structure, written as the report file and rendered as the screen (``screen``).

**Stamps**, on the clock of the plain mode (``timing.now``): ``t_request`` when the request is handed to the session;
``t_first`` when the first new token is on the host; per step ``t_launch`` just before the first launch call of its first
draft pass and ``t_token`` when its pair is on the host.  Between two host reads are the launch calls of the passes and
of the verify step, their kernels, the one host read and the host's count of the kept tokens.

**The decode rate** of a request is its new tokens behind the first, divided by the time from the host read of the first
new token to the host read of its last step; the run's rate is formed from the median of that time per token over the
timed requests.  It is the rate of ONE count of draft tokens under the mode's own conditions: one sequence, greedy
verification, the prompt of the run.  A run of the reduced seeded model prints no rate: its acceptance is scheduled,
not measured.

**What a run may call itself.**  The mode states what it observed, by a count: the block calls the session launched
from Python between the host read of a timed request's first new token and its last host read
(``Session.python_calls``).  Where the session records its verify step and its drafter's passes, a step is two replays
and that count is 0; the launch path is then ``captured``, and the record class is ``controlled`` where every other
condition holds too -- the timed requests verify the drafter's own proposals, the one writer outside the recordings
wrote in front of the first two steps of a request and nowhere else, and the conditions of the plain mode
(``perf.record_class``).  Timed requests that verify scheduled tokens copy them into the window in every step, from
Python and between the two replays: no block call, so the count stays 0, and the sentence of the launch path names
the copy.  Any block call of a step launched from Python -- the drafter's passes on a plan that cannot
be recorded, every step of a session that records none -- leaves the time between two host reads with the
interpreter's path between those launches: the mode says so on its screen and in its file, with the count, and its
record class is ``orientation`` with that reason.  A report holds no speed-up, no baseline, no plain rate and no
figure of another GPU class.
With a checkpoint it says that the tokens of its run are not compared with a plain run's: the verify step and the
decode step may launch other kernels for a block, so on a checkpoint the two runs' tokens may differ, and the rate
is the rate of this run's tokens.

**A run of a benchmark card** (``run(further=..., card=...)``; the program's ``--benchmark-card``).  The checked request,
the warm-up request and the traced request are the first prompt of the card's cell, and so is every statistic above;
the timed requests go in **rounds** -- every prompt of the cell once, in the cell's order, each from the state zeroed
in place -- and the checks after also hold that the rounds of a prompt behind the first made one list of ids and kept
one list of counts.  The file's ``benchmark_card`` section is made by the caller from the span, the steps and the new
ids of every timed request; a run without a card writes ``null`` there.

**On route ``prompt-pass``** the requests feed their prompt as the run does: in prompt passes, the drafter called once
behind every pass and for one pass in front of every part but the first.  The line before the load, the screen
and the file name the route, the parts and what served the blocks of the passes (``protocol.prompt``), and the
definition of the time to first token is the route's.  While a block of a pass or of the drafter's call behind
it is on a fallback row -- the call runs on reference chains alone -- or a block of a pass is on an interim row,
that time is no figure of record: the
record class is ``orientation`` with the reasons (``passes_reasons``), and the screen says so beside the time.
"""

from __future__ import annotations

import gc
import hashlib
import os
import platform
import statistics
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple

from . import observe, perf, tie_out
from .loop import PROMPT_PASS, fed_counts, fed_text, parts_text, pass_blocks_text, pass_fallbacks, pass_interim
from .timing import now

SCHEMA = "model-sample-performance-draft/2"
#: why no figure of this mode is a controlled figure yet: said on the screen, in the file and as a reason of the record class
FROM_PYTHON = (
    "every step is launched from Python -- the drafter's passes and the verify step are not one recorded launch sequence -- so the time "
    "between two host reads holds the interpreter's path between the launches: no figure of this report is a controlled figure"
)
#: ... where the verify step is replayed and block calls of the steps are launched from Python all the same: the drafter's passes
PARTLY = (
    "{calls} block calls of the steps of the timed requests were launched from Python ({why}); the verify step is one replay.  The time "
    "between two host reads holds the interpreter's path between those launches: no figure of this report is a controlled figure"
)
#: ... and where no block call of a step was: every step of the timed requests was two replays
CAPTURED = (
    "every step of the timed requests is two replays -- the drafter's passes and the verify step, one recorded launch sequence each -- and "
    "no block call of a step was launched from Python: the time between two host reads holds two replays and one host read"
)
#: ... and what a step of such a run holds beside them where it verifies scheduled tokens: a launch that neither sequence holds
SCHEDULED_COPY = ", and the copy of the scheduled tokens into the window, launched from Python between the two replays"
#: reasons of class ``orientation`` that are this mode's own: the timed requests verified scheduled tokens; the writer wrote late
FORCED = "scheduled tokens verified in the place of the drafter's proposals"
LATE = "the writer outside the recordings wrote behind the second step of a timed request ({count} writes)"
NOT_COMPUTED = "the timed requests did not compute the checked request's tokens"
NOT_THE_PLAN = "the kernels of the traced steps are not the plan's"
SCHEDULED = "not printed for a reduced model: its acceptance is scheduled, not measured"
#: what the report says of a plain run: none is made here, and with a checkpoint no token of this run is held against one
PLAIN = "not run by this mode: --perf without draft tokens reports it, in a run of its own"
PLAIN_TOKENS = ", and the tokens of the two runs are not compared: on a checkpoint they may differ"
CLOCK = perf.CLOCK
#: what the program asks the mode for before the load: the mode's counts, the report file's default name, the observer
Protocol, default_report_name, Observer = perf.Protocol, perf.default_report_name, observe.Observer

DEFINITIONS = {
    "decode_rate": (
        "tokens/s",
        "1000 / time_per_output_token: the new tokens of one sequence per second at this count of draft tokens, every token verified by the model",
    ),
    "time_per_output_token": (
        "ms",
        "(host read of the last step - host read of the first new token) / (new tokens - 1) of a timed request; the value is the median over the "
        "timed requests",
    ),
    "step": ("ms", "the time between the host reads of two consecutive steps of a timed request: the draft passes, one verify step, one host read"),
    "tokens_per_step": (
        "tokens",
        "the new tokens of a timed request behind its first, divided by its steps: a step yields the drafted tokens it kept and one more, and what "
        "the last step yields behind the request's count is not emitted",
    ),
    "kept_per_step": ("tokens", "the drafted tokens a step of a timed request kept, of the run's count of draft tokens"),
    "time_to_first_token": (
        "ms",
        "from the request handed to the session to the first new token on the host: the copy of the ids, the prompt's decode steps -- each but "
        "the first behind one pass of the drafter -- and the first host read; the median over the timed requests",
    ),
}


#: the definition of the time to first token of a run on route ``prompt-pass``, in the place of the one above
FIRST_TOKEN_ROUTED = (
    "from the request handed to the session to the first new token on the host: the copy of the ids, the parts of the prompt -- a prompt "
    "pass and one call of the drafter behind it, or the decode step of a part of one token, every part but the first behind one pass of the "
    "drafter -- and the first host read; the median over the timed requests"
)
#: the reason of class ``orientation`` of a run with draft tokens on route ``prompt-pass`` while a block of the drafter's call behind
#: a pass is on a fallback row -- a reference chain: every block of it, while the call's table holds chains alone --, beside
#: ``perf.PASS_FALLBACK_ROWS`` for the blocks of the pass itself
WRITE_FALLBACK_ROWS = "blocks of the drafter's call behind a prompt pass on fallback rows"


def write_fallbacks(session, parts: Sequence[tuple]) -> List[str]:
    """The blocks of the drafter's call behind the prompt passes among ``parts`` that a fallback row serves, read from the plan
    of the call of every pass that was fed (``Session.write_plan`` at the rows of the part but the last); ``[]`` without a pass."""
    found = {}
    for tokens in dict.fromkeys(tokens for _, tokens in parts if tokens > 1):
        for label, _, _, row, _ in session.write_plan(tokens - 1).parts():
            if row.fallback:
                found[label] = None
    return list(found)


def passes_reasons(blocks, written: Sequence[str]) -> List[str]:
    """The ``passes`` condition of ``perf.record_class`` for a run with draft tokens: ``blocks`` the blocks of its passes by
    what served them (``Session.fed_blocks``; ``None`` on route ``decode-step``), ``written`` the blocks of the drafter's
    call behind them on a fallback row (``write_fallbacks``).  One reason for each of the two that has such a block, and
    the plain mode's for a block of a pass that ran on an interim row (``perf.interim_reason``: none for a prompt of one
    token, a decode step, which ran no pass); none once a kernel row that is no interim serves every block of both, and
    on route ``decode-step``."""
    reasons = [perf.passes_reason(blocks), perf.interim_reason(blocks), WRITE_FALLBACK_ROWS if written else ""]
    return [reason for reason in reasons if reason]


#: what a step of the mode will be, by what the session decided before its load (``line``)
STEPS = {
    None: "every step is launched from Python",
    False: "a step is the drafter's passes launched from Python and one replay of the verify step, where this installation records it",
    True: "a step is two replays, of the drafter's passes and of the verify step, where this installation records them",
}


def line(protocol: perf.Protocol, drafted: int, prompt_tokens: int, recorded: Optional[bool] = None, parts: Sequence[tuple] = ()) -> str:
    """What a run of the mode will do, said before the load: a rule and counts, never a time.  ``recorded``: what the
    session decided before its load -- ``None``: it records no step (another stack, ``--no-capture``, a plan a recorded
    sequence cannot hold); ``False``: its verify step, and not its drafter's passes; ``True``: both.  What the session
    then recorded is said behind the load, and what the timed requests launched from Python in the report.  ``parts``: on
    route ``prompt-pass`` the parts the prompt of every request is fed in (``Session.prompt_parts``)."""
    each = f"{protocol.requests} timed request{'s' if protocol.requests != 1 else ''} of {protocol.steps + 1} new tokens each"
    fed = f"{prompt_tokens} decode steps in front of each, every one but the first behind one pass of the drafter"
    if parts:
        fed = (
            f"fed as {parts_text(parts)} in front of each (route {PROMPT_PASS}), the drafter called once behind every pass and for one pass in "
            "front of every part but the first"
        )
    return (
        f"performance mode with {drafted} draft token{'s' if drafted != 1 else ''}: one checked request and its checks, one warm-up request of up to "
        f"{protocol.warmup + 1} new tokens, {each}, one traced request and the kernel check on its first steps; a prompt of {prompt_tokens} tokens is "
        f"{fed}; " + STEPS[recorded]
    )


@dataclass
class Request:
    """The stamps of one request, the new tokens it emitted and the drafted tokens every step kept."""

    kind: str  # "warm-up" | "timed" | "traced"
    t_request: float = 0.0
    t_first: float = 0.0
    t_launch: List[float] = field(default_factory=list)
    t_token: List[float] = field(default_factory=list)
    ids: List[int] = field(default_factory=list)
    kept: List[int] = field(default_factory=list)
    #: the block calls the session launched from Python between the host read of the first new token and the last host read
    from_python: int = 0
    #: the writes of the one writer outside the recordings behind the second step of the request
    late: int = 0

    def steps_ms(self) -> List[float]:
        """The time between the host reads of two consecutive steps, one per step."""
        reads = [self.t_first, *self.t_token]
        return [(after - before) * 1e3 for before, after in zip(reads, reads[1:])]

    def time_per_output_token_ms(self) -> float:
        """(last step on the host - first new token on the host) / (new tokens - 1)."""
        return (self.t_token[-1] - self.t_first) * 1e3 / (len(self.ids) - 1)

    def time_to_first_token_ms(self) -> float:
        return (self.t_first - self.t_request) * 1e3

    def ids_digest(self) -> str:
        return hashlib.sha256(perf.id_bytes(self.ids)).hexdigest()


def request(session, prompt, limit: int, accepted: Callable, forced=None, kind: str = "timed", clock: Callable[[], float] = now) -> Request:
    """One request of ``limit`` new tokens on ``session`` from where it stands (a zero state): the prompt, the first new
    token, then steps of speculative decoding with nothing but the loop inside.  ``accepted(window, greedy)`` is the host's
    count of the drafted tokens a step keeps (``sampling.accepted``); ``forced`` ``[new tokens so far - 1, scheduled
    count]`` -> the drafted tokens of a scheduled step, on the device before the request (the seeded run's schedule: a
    step then verifies them in the place of the drafter's proposals, and keeps 0 to the count of draft tokens in turn)."""
    made, drafted = Request(kind), session.draft_tokens
    made.t_request = clock()
    made.ids += session.read(session.prefill([prompt]))[:1]
    made.t_first = clock()
    python = session.python_calls  # one host integer, read here and behind the last step: nothing is counted inside the loop
    while len(made.ids) < limit:
        force = None if forced is None else forced[len(made.ids) - 1, len(made.kept) % (drafted + 1)].view(1, drafted)
        made.t_launch.append(clock())
        ((window, greedy),) = session.read(session.speculate(force))  # the drafter's passes, one verify step; the ONE host read of the step
        kept = accepted(window, greedy)  # host arithmetic on the pair
        session.accept(kept)  # nothing is launched or copied
        made.t_token.append(clock())
        made.kept.append(int(kept))
        made.ids += greedy[: kept + 1][: limit - len(made.ids)]  # the tokens behind the mode's count are not emitted
    made.from_python = session.python_calls - python
    made.late = sum(1 for _, step, _ in session.handed if step > 1)
    return made


def launch_path(session, timed: Sequence[Request], forced: bool) -> Tuple[str, str, List[str]]:
    """``(path, note, reasons)`` of a run, from what its timed requests observed.  ``path`` is ``"captured"`` where no block
    call of a step of a timed request was launched from Python -- every step was two replays -- and ``"python"``
    otherwise; ``note`` is the sentence of the screen and the file -- of a captured path with the copy of the scheduled
    tokens, where the timed requests verified those (``forced``); ``reasons`` are this mode's own reasons of class
    ``orientation``, none where the path is captured, the timed requests verified the drafter's own proposals
    (``forced``: they did not) and the writer outside the recordings wrote in front of the first two steps alone."""
    calls, late = sum(made.from_python for made in timed), sum(made.late for made in timed)
    if session.recorded is None:  # no step is recorded: the whole step is launched from Python
        return "python", FROM_PYTHON, ["launched from Python"]
    reasons = [FORCED] if forced else []
    reasons += [LATE.format(count=late)] if late else []
    if calls or not timed:
        why = session.draft_reason or "a check asked for Python between the blocks of a step"
        return (
            "python",
            PARTLY.format(calls=f"{calls:,}", why=why),
            [f"launched from Python: {calls:,} block calls of the steps of the timed requests", *reasons],
        )
    return "captured", CAPTURED + (SCHEDULED_COPY if forced else ""), reasons


def _entry(key: str, **values) -> dict:
    unit, definition = DEFINITIONS[key]
    return {"definition": definition, "unit": unit, **values}


def statistics_of(timed: Sequence[Request], drafted: int, rate_missing: str, routed: bool = False) -> dict:
    """The entries of the file's ``statistics`` section, each with its definition.  ``rate_missing``: why the run prints no
    decode rate (``""``: it prints one).  ``routed``: the requests fed their prompt on route ``prompt-pass``, and the time
    to first token carries that route's definition (``FIRST_TOKEN_ROUTED``)."""
    per_token = [made.time_per_output_token_ms() for made in timed]
    value = statistics.median(per_token)
    spread = (max(per_token) - min(per_token)) / value * 100 if value else 0.0
    steps = [interval for made in timed for interval in made.steps_ms()]
    kept = [count for made in timed for count in made.kept]
    yielded = [(len(made.ids) - 1) / len(made.kept) for made in timed]
    first = [made.time_to_first_token_ms() for made in timed]
    rate = {"value": None, "reason": rate_missing} if rate_missing else {"value": 1e3 / value, "reason": None}
    return {
        "decode_rate": _entry("decode_rate", draft_tokens=drafted, **rate),
        "time_per_output_token": _entry("time_per_output_token", value=value, n=len(per_token), spread_percent=spread, per_request=per_token),
        "step": _entry("step", **perf.summary(steps)),
        "tokens_per_step": _entry("tokens_per_step", value=statistics.fmean(yielded), per_request=yielded),
        "kept_per_step": _entry("kept_per_step", value=statistics.fmean(kept), of=drafted, counts={str(n): kept.count(n) for n in range(drafted + 1)}),
        "time_to_first_token": {
            **_entry("time_to_first_token", value=statistics.median(first), per_request=first),
            **({"definition": FIRST_TOKEN_ROUTED} if routed else {}),
        },
    }


def screen(data: dict, unwritten: str = "") -> List[str]:
    """The screen of a run, rendered from the data the report file holds and from nothing else: at most ``perf.WIDTH``
    characters a line.  Every time of a reduced model carries ``reduced model:``, and such a run prints no rate.
    ``unwritten``: why the run could not write that file.  ``ValueError`` for the data of a file of another schema.  A
    file of this schema without ``protocol.stop_rule`` was written before the field existed, by a run that ignored the
    end token: its protocol line says so."""
    found = data.get("schema") if isinstance(data, dict) else None
    if found != SCHEMA:
        raise ValueError(f"a report file of schema {found!r} is not read by this version of the performance mode with draft tokens, which writes {SCHEMA!r}")
    wrapped, packed = perf.wrapped, perf.packed
    model, gpu, protocol, stats, record = data["model"], data["environment"]["gpu"], data["protocol"], data["statistics"], data["record"]
    drafted = protocol["draft_tokens"]
    prefix = "reduced model: " if model["reduced"] else ""
    lines = [f"cuDNN Frontend model sample: decode performance report with {drafted} draft token{'s' if drafted != 1 else ''}"]
    if record["class"] == perf.CONTROLLED:
        lines += ["record class          controlled run in one process; a number of record is the median of 3 such runs"]
    else:
        first, *more = record["reasons"]
        lines += packed("record class", [f"{record['class']}, not a number of record: {first}", *more], joint="; ", hang=";")
    lines += wrapped("launch path", protocol["launch_path_note"])
    lines += ["scope       the loop of speculative decoding of one process: no request queue, no scheduler, no network"]
    lines += packed("model", [f"{model['name']}, {model['layers']} layers", "1 sequence", model["decoding"]], 12)
    lines += wrapped("drafter", f"{model['drafter']}; {model['draft_vocabulary']}", 12)
    seen = f"other compute processes: {observe.others_text(data['observation'])}"
    lines += packed("GPU", [f"{gpu['name']}, compute capability {gpu['compute_capability']}, {gpu['sm_count']} SMs", seen], 12)
    lines += packed("", [f"clocks observed: {observe.clocks_text(data['observation'])}", observe.host_text(data["observation"])], 12)
    stop = perf.STOP_WORDS[protocol.get("stop_rule", perf.IGNORED)]  # a file from before the field: a run that ignored the end token
    timed = f"timed {protocol['new_tokens']} new tokens x {protocol['timed_requests']} requests, {stop}"
    captured = protocol["launch_path"] == "captured"
    path = "both parts of a step replayed, no block call from Python" if captured else "launched from Python, not captured"
    lines += packed("protocol", [f"warm-up {protocol['warmup_new_tokens']} new tokens", timed, path], 12)
    checks = data["checks"]
    routed = protocol["prompt"].get("route") == PROMPT_PASS  # a file of a run on the default route may hold no route
    against = "against decode steps of the same tokens"
    if routed:  # ... whose verdict holds the two checks of the route too
        against += " behind the same prompt passes, with its pass check and its draft check,"
    lines += wrapped("checks", f"the checked request, {against} and against the reference: {checks['checked_request']}", 12)
    second = f"timed requests give the checked request's tokens and kept counts: {checks['timed_requests']}"
    lines += packed("", [second, f"kernels, traced steps: {checks['kernels']}"], 12) + [""]
    rate, tpot = stats["decode_rate"], stats["time_per_output_token"]
    if rate["value"] is None:
        lines += wrapped("decode rate", rate["reason"])
    else:  # an orientation figure wherever a condition of a controlled run was not observed: a block call of a step from Python, first
        requests = f"{tpot['n']} request{'s' if tpot['n'] != 1 else ''} within {tpot['spread_percent']:.1f} %"
        value = f"{rate['value']:.1f}  tokens/s with {drafted} draft token{'s' if drafted != 1 else ''}"
        label = "decode rate (orientation)" if record["class"] == perf.ORIENTATION else "decode rate"
        lines += packed(label, [value, f"({tpot['value']:.3f} ms per token; {requests})"], 28, "   ")
    step, yielded, kept = stats["step"], stats["tokens_per_step"], stats["kept_per_step"]
    lines += [" " * 22 + f"step-to-step interval: {prefix}median {step['median']:.3f}, p90 {step['p90']:.3f}, p99 {step['p99']:.3f} ms"]
    how = "scheduled" if model["reduced"] else "measured"
    lines += [" " * 22 + f"new tokens per step: {yielded['value']:.2f} ({kept['value']:.2f} of {kept['of']} drafted tokens kept, {how})"]
    prompt = protocol["prompt"]["tokens"]
    route = f"({prompt} decode steps, each but the first behind one pass of the drafter)"
    if routed:  # the route, how many passes, the parts, what served the blocks of those passes and of the drafter's call behind them
        fed_as, blocks, written = protocol["prompt"]["parts"], protocol["prompt"]["pass_blocks"], protocol["prompt"]["drafter_call_fallbacks"]
        fed = fed_text(protocol["prompt"]["passes"], protocol["prompt"]["decode_steps"])
        route = f"(route {PROMPT_PASS}: {fed if fed == fed_as else f'{fed}, {fed_as}'}, the drafter called once behind every pass; {pass_blocks_text(blocks)}"
        if written:  # while the call runs on reference chains
            route += f"; a reference chain serves {len(written)} block{'s' if len(written) != 1 else ''} of the drafter's call"
        route += "; not a time to first token of record)" if pass_fallbacks(blocks) or pass_interim(blocks) or written else ")"
    lines += wrapped("time to first token", f"{prefix}{stats['time_to_first_token']['value']:.1f}  ms for a {prompt}-token prompt {route}")
    lines += wrapped("plain decode", data["plain_decode"])
    lines += perf.card_lines(data["benchmark_card"])
    if unwritten:
        return lines + [""] + wrapped("report file", f"not written: {unwritten}")
    return lines + [""] + packed("report file", [data["report_file"], "(every number, its definition, the protocol, the environment)"], joint=" ")


@dataclass
class Outcome:
    """What ``run`` hands back to the program: whether every check of the mode held, why the kernels were not observed
    (``""``: they were), what could not be written, and the data of the report."""

    passed: bool
    unobserved: str = ""
    unwritten: str = ""
    data: Optional[dict] = None


def run(
    session,
    prompt,
    checked: Tuple[Sequence[int], Sequence[int]],
    protocol: perf.Protocol,
    accepted: Callable,
    say: Callable[..., None],
    *,
    name: str,
    facts,
    environment,
    report: str,
    held: bool,
    judged: int,
    forced=None,
    traced_steps: int = 16,
    tag: str = "[02]",
    real: bool = True,
    source: str = "",
    observer: Optional[observe.Observer] = None,
    sink=None,
    text: Optional[str] = None,
    further: Sequence = (),
    card: Optional[Callable[[list, str], dict]] = None,
) -> Outcome:
    """The mode behind the checked request of a run with draft tokens, on its loaded session (the module docstring has the
    phases).  ``prompt`` is the prompt's ids; ``checked`` the new tokens of the checked request and the count every step
    of it kept; ``protocol`` the mode's counts (its steps are the new tokens of a request behind the first); ``accepted``
    the host's count of the kept tokens of a step; ``say`` prints a line of the run; ``held`` and ``judged`` are the
    verdict of the checked request's checks and the provider blocks they judged; ``forced`` the schedule of a seeded
    run; ``traced_steps`` the steps of the traced pass.  ``sink`` takes ``text``, the text of the checked request of a
    checkpoint, once, behind the report: nothing of it is written before the checks and the report (a seeded run has
    no language and hands none).  A run of a benchmark card: ``further`` are the ids of the cell's prompts behind the
    first, each timed once a round, and ``card(rounds, rate_missing)`` makes the file's ``benchmark_card`` section
    (``rounds[round][prompt]``: ``{"span_ms", "steps", "new_ids"}`` of one timed request); without it the section is
    ``None``."""
    import torch

    model, device, stages, drafted = session.model, session.device, session.stages, session.draft_tokens
    cuda = device.type == "cuda"
    watch = observe.Observer(device) if observer is None else observer
    ids, kept = [int(token) for token in checked[0]], [int(count) for count in checked[1]]
    limit = protocol.steps + 1  # a request: the first new token and the mode's count behind it

    def zeroed(recorded: bool = False) -> None:
        with stages.stage("zeroing the state"):
            session.reset(fresh=False, recorded=recorded)

    say(
        f"{tag} performance mode: a warm-up request, {protocol.requests} timed request{'s' if protocol.requests != 1 else ''} of {limit} new tokens, then "
        "a traced request and the kernel check on its first steps; the report follows",
        flush=True,
    )
    zeroed()
    gc.collect()  # the reference sessions of the checks, with their states
    if cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    watch.read("before the warm-up request")
    watch.start()  # a child process, which this process does not touch again before the traced request has ended
    requests = []
    with stages.stage("the warm-up request"):
        requests.append(request(session, prompt, min(protocol.warmup + 1, limit), accepted, forced, "warm-up"))
    others: List[List[Request]] = []  # of a run of a benchmark card: per round, the timed requests of the cell's prompts behind the first
    for _ in range(protocol.requests):
        zeroed()
        with stages.stage("the timed requests"):
            requests.append(request(session, prompt, limit, accepted, forced))
        others.append([])
        for other in further:  # a round is every prompt of the cell once
            zeroed()
            with stages.stage("the timed requests"):
                others[-1].append(request(session, other, limit, accepted))
    timed = requests[1:]
    peak = torch.cuda.max_memory_reserved(device) if cuda else None
    watch.read("behind the last timed request")

    # the traced request: the recorder on, then the first profiler pass of the process and the kernel check
    zeroed(recorded=True)
    with stages.stage("the traced request"):
        traced = request(session, prompt, limit, accepted, forced, "traced")
        session.trace(traced_steps)
    requests.append(traced)
    watch.stop()
    sampled = sorted([*requests, *(made for round_ in others for made in round_)], key=lambda made: made.t_request)  # every request behind the sampler's start
    watched = watch.section([(made.kind, made.t_request, made.t_token[-1] if made.t_token else made.t_first) for made in sampled])

    with stages.stage("the checks after"):
        same, missing = perf.PASS, ""
        for number, made in enumerate([*timed, traced], 1):
            who = f"request {number}" if made.kind == "timed" else "traced request"
            if (made.ids != ids or made.kept != kept) and same == perf.PASS:
                what = "tokens" if made.ids != ids else "kept counts"
                same, missing = f"FAIL ({who}, {what})", NOT_COMPUTED if made.kind == "timed" else NOT_COMPUTED.replace("timed requests", who)
        for index in range(len(further)):  # of a benchmark card: the rounds of a prompt behind the first made one list of ids and of kept counts
            rounds = [round_[index] for round_ in others]
            if any(made.ids != rounds[0].ids for made in rounds[1:]) and same == perf.PASS:
                same, missing = f"FAIL (prompt {index + 2} of the cell, its rounds)", "the timed requests of one prompt did not compute one list of tokens"
            if any(made.kept != rounds[0].kept for made in rounds[1:]) and same == perf.PASS:  # the same tokens, kept in other steps
                same, missing = (
                    f"FAIL (prompt {index + 2} of the cell, its rounds, kept counts)",
                    "the timed requests of one prompt did not keep one list of counts",
                )
        changed = tie_out.changed_weights(session.weights)
        if changed and same == perf.PASS:
            same, missing = f"FAIL (stored weights: {', '.join(changed)})", "a stored weight no longer holds the bytes of its load"
        status, unobserved, kernel_lines = tie_out.kernel_check(session)
    say("\n".join(kernel_lines))
    passed = held and same == perf.PASS and status != perf.FAIL
    differences = getattr(session.traced, "differences", 0)
    kinds = f"{differences} kind{'s' if differences != 1 else ''} of difference"
    third = {perf.PASS: perf.PASS, perf.FAIL: f"FAIL ({kinds}: the kernels lines above name them)"}.get(status, f"{perf.NOT_OBSERVED} ({unobserved})")
    failed = "a check did not hold" if not passed else ("kernels not observed" if status == perf.NOT_OBSERVED else "")
    failed = failed or ("" if judged else "no provider block was judged")
    reduced = bool(getattr(model, "reductions", ()))
    rate_missing = f"not printed: {missing}" if same != perf.PASS else (f"not printed: {NOT_THE_PLAN}" if status == perf.FAIL else "")
    rate_missing = rate_missing or ("" if held else "not printed: a check of the checked request did not hold") or (SCHEDULED if reduced else "")
    # on route prompt-pass: the parts every request fed its prompt in, what served the blocks of those passes, and the blocks of the
    # drafter's call behind them that a fallback row serves -- read from the plans of the parts that were fed
    routed = session.prefill_route == PROMPT_PASS
    parts = session.prompt_parts(int(prompt.numel())) if routed else []
    pass_blocks = session.fed_blocks(parts) if routed else None
    written = write_fallbacks(session, parts) if routed else []
    plans = [session.plan, session.prefill_plan, session.draft_plan, session.draft_first_plan]
    fallback = any(row.fallback for plan in plans if plan is not None for _, _, _, row, _ in plan.parts())
    path, note, own = launch_path(session, [*timed, *(made for round_ in others for made in round_)], forced is not None)
    kind, reasons = perf.record_class(
        reduced, fallback, not own, failed, observe.others_reason(watched), observe.clock_reasons(watched), passes_reasons(pass_blocks, written)
    )
    if own:  # in the place of the plain mode's one reason: what this run launched from Python, with its count, and the mode's own conditions
        at = reasons.index("launched from Python")
        reasons[at : at + 1] = own
    env = environment
    frontend = {"version": env.cudnn_version, "distribution": env.distribution_version, "editable": env.editable, "source_hash": env.source_hash}
    gpu = {"name": facts.name, "compute_capability": f"{facts.cc[0]}.{facts.cc[1]}", "sm_count": facts.sm_count, "memory_gib": facts.total_bytes / perf.GIB}
    raw = []
    for made in requests:
        stamps = {"t_first_s": made.t_first - made.t_request, "t_launch_s": [t - made.t_request for t in made.t_launch]}
        stamps["t_token_s"] = [t - made.t_request for t in made.t_token]
        raw.append({"kind": made.kind, "t_request_s": 0.0, **stamps, "kept": made.kept, "new_tokens": len(made.ids), "ids_sha256": made.ids_digest()})
    section = None  # of a run of a benchmark card: the cell, the prompts as run, the stop read from the ids, the spans and the cell's statistics
    if card is not None:
        spans = [[first, *rest] for first, rest in zip(timed, others)]  # per round: the cell's prompts in order
        timings = [[{"span_ms": (made.t_token[-1] - made.t_first) * 1e3, "steps": len(made.kept), "new_ids": made.ids} for made in round_] for round_ in spans]
        section = card(timings, rate_missing)
    data = {
        "schema": SCHEMA,
        "kind": "run",
        "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "report_file": os.path.basename(os.path.normpath(report)),
        # the class is what this run observed of itself; the role and the claim are not this run's to change: a number of record is
        # the median of several controlled runs, read by whoever reports it
        "record": {"class": kind, "reasons": reasons, "timing_role": perf.ORIENTATION, "performance_claim_eligible": False},
        "model": {
            "name": name,
            "layers": len(model.geometry.layer_kinds),
            "sequences": 1,
            "decoding": "greedy verification of the drafted tokens",
            "reduced": reduced,
            "reductions": list(getattr(model, "reductions", ())),
            "drafter": f"{session.drafter.name}, {session.drafter.calls_per_pass()} block calls a pass",
            "draft_vocabulary": session.drafter.vocabulary.text(),
            "drafter_served_by": {label: row.key for label, _, _, row, _ in session.draft_plan.parts()},
        },
        "environment": {
            "gpu": gpu,
            "python": platform.python_version(),
            "pytorch": env.torch_version,
            "pytorch_cuda": torch.version.cuda,
            "cudnn_frontend": frontend,
            "cute_dsl": env.dsl_version or None,
            "driver": watch.driver(),
            "stack": session.stack,
        },
        "protocol": {
            "draft_tokens": drafted,
            "warmup_new_tokens": len(requests[0].ids),
            "new_tokens": limit,
            "timed_requests": protocol.requests,
            "stop_rule": perf.KEPT_OUT if session.end_tokens_out else perf.IGNORED,  # of the forced count, as the plain mode's report says it
            "traced_steps": len(session.traced.steps or []) if session.traced is not None else 0,
            "launch_path": path,
            "launch_path_note": note,
            "from_python": {"block_calls": [made.from_python for made in timed], "late_writes": [made.late for made in timed]},
            "acceptance": "scheduled" if forced is not None else "measured",
            "clock": CLOCK,
            "in_a_request": watch.in_a_request(),
            "prompt": {
                "tokens": int(prompt.numel()),
                "source": source,
                "ids_sha256": hashlib.sha256(perf.id_bytes(prompt.tolist())).hexdigest(),
                "route": session.prefill_route,
                "passes": fed_counts(parts)[0] if routed else 0,  # the prompt passes that feed the prompt of a request: none on route decode-step
                "decode_steps": fed_counts(parts)[1] if routed else int(prompt.numel()),  # and the decode steps: every token on route decode-step
                "parts": parts_text(parts) if routed else None,  # of a prompt fed in prompt passes: a part of two tokens or more is one pass
                "pass_blocks": pass_blocks,  # ... the blocks of its passes by what served them (kernels, copies, chains; interim where a pass ran on one)
                # the drafter over the prompt: its passes -- in front of every prompt token but the first, on route prompt-pass in front of
                # every part but the first -- and, on that route, its calls behind the passes with their blocks on a fallback row
                "drafter_passes": (len(parts) if routed else int(prompt.numel())) - 1,
                "drafter_calls": fed_counts(parts)[0] if routed else 0,
                "drafter_call_fallbacks": written if routed else None,
            },
        },
        "benchmark_card": section,  # None: a run without a card, a run of what was typed
        "checks": {
            "checked_request": perf.PASS if held else "FAIL (the lines of the checks above name it)",
            "provider_blocks_judged": judged,
            "timed_requests": same,
            "kernels": third,
            "new_tokens_sha256": hashlib.sha256(perf.id_bytes(ids)).hexdigest(),
        },
        "statistics": statistics_of(timed, drafted, rate_missing, routed),
        # a seeded run's ids are held to the plain run's of its process (the program's ``ids`` line); a checkpoint's run makes no plain run
        "plain_decode": PLAIN + (PLAIN_TOKENS if real else ""),
        "memory": {"peak_reserved_gib": None if peak is None else peak / perf.GIB},
        "observation": watched,
        "requests": raw,
    }
    unwritten = perf.write_report(report, data)
    say()
    say("\n".join(screen(data, unwritten)))
    if sink is not None and text is not None:  # the text of the checked request: once, behind the report
        say("\n".join(perf.wrapped("text out", f"the {len(ids)} new tokens of the checked request: {sink.reported(text)}")), flush=True)
        sink.write(text + "\n")
    return Outcome(passed, unobserved if status == perf.NOT_OBSERVED else "", unwritten, data)
