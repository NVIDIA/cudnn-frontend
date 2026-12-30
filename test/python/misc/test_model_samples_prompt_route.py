# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-only tests of the prompt route of the model sample's program (``samples/models/run.py --prompt-route``): a run that
feeds its prompt in prompt passes instead of one decode step per prompt token, and what holds such a run.

* the flag: its two routes, the default, its ``--help`` text, and what it refuses, each by its sentence;
* the pass check (``tie_out.pass_checks``): the passes of a run against decode steps of the reference stack, on the
  whole prompt or on its first tokens, what it holds on a stack other than the reference stack, its stated limit,
  and the flag that sets how many prompt tokens a run holds (``--pass-check-tokens``);
* the verdict: a run on the route counts its pass check into its own last line, on the reference stack too -- a pass
  that leaves one thing wrong fails the line of that item, and the run ends in ``[00] FAIL``;
* wrong routes, each failing for the reason it names: a run that does not take the route it was asked for, a default
  run that takes the other one, a routed run that feeds its prompt in other parts than the route's rule, and a pass
  check whose decode side is fed by the route;
* the sentences: what a run says of its prompt before the load and beside its first-token time follows the plan of
  the pass -- what a kernel serves, what a library call over a copy, what a reference chain -- and so does the class
  of its record; the performance mode names the route in its protocol line and judges timed positions.

No GPU, no weights on disk, no profiler."""

import dataclasses
import importlib
import importlib.util
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("cudnn")

MODELS = Path(__file__).resolve().parents[3] / "samples" / "models"
GIB = 1 << 30
LA, FA = "linear_attention", "full_attention"
PAGE = 64  # positions of a page of the attention cache: a chunk of a pass is whole pages
ROUTE = "prompt-pass"
GATED_ROWS = 1024  # the rows of a pass in the cells that pin how sixteen sequences are cut: one page of 64 tokens each
REFERENCE = ["--stack", "reference"]
ROUTED = ["--prompt-route", ROUTE]
#: the lines of the comparison of the two routes, in the order a run prints them
LINES = ("parts", "position", "recurrent state", "history", "attention cache", "last rows", "first new token")


@pytest.fixture(scope="module", autouse=True)
def helper_layer():
    """``samples/models`` on ``sys.path`` for this module only: the path, every ``model_samples`` module, ``serving_options``
    and the program's two modules beside it (``run_options``, ``run_report``) leave with it."""
    sys.path.insert(0, str(MODELS))
    yield
    sys.path.remove(str(MODELS))
    for name in [n for n in sys.modules if n in ("model_samples", "serving_options", "run_options", "run_report") or n.startswith("model_samples.")]:
        del sys.modules[name]


def _tiny_model(kinds=(LA, FA, LA)):
    from model_samples.qwen_dense import Geometry, QwenDense

    geometry = Geometry(
        layer_kinds=kinds,
        hidden=64,
        vocab=272,
        mlp=96,
        la_key_heads=1,
        la_value_heads=2,
        la_head_dim=8,
        attn_heads=4,
        attn_kv_heads=2,
        attn_head_dim=8,
        rotary_dim=4,
    )
    return QwenDense(geometry, reductions=("tiny geometry",))


# The test modules of this area are self-contained -- none imports another, each carries its tiny model and its helpers -- so the two
# below are this module's copies of the ones in test_model_samples_prompt.py.
#: overrides that put every block of a decode step of a provider stack on its reference row
REFERENCE_ROWS = (
    "projection.fp8.in=torch_ref.linear",
    "linear_attention.step=torch_ref.gdn_decode_step",
    "projection.fp8.out=torch_ref.linear",
    "mlp.gate_up=torch_ref.linear+torch_ref.silu_mul_quantize",
    "mlp.down=torch_ref.linear",
    "output_head=torch_ref.linear",
)


def _on_provider_rows(session):
    """The decode step of ``session`` -- not yet planned -- on provider rows: a plan of the model's table for a stated device
    whose providers are stand-ins that run the reference's own arithmetic under another type.  Its plan names kernels and
    a library over copies; its bytes are the reference chain's on any host."""
    from model_samples import blocks
    from model_samples.providers import factories, torch_ref

    class Step(torch_ref.GdnDecodeStep):
        pass

    class Multiply(torch_ref.Linear):
        def __call__(self, qx, weight, site=""):  # the in-projection is handed its call site; a multiply over a copy ignores it
            return super().__call__(qx, weight)

    class GateUp(torch_ref.GateUp):
        pass

    stand_ins = {"fe.gdn_decode_fused": Step, "cublas.bf16_dequantized": Multiply, "cublas.bf16_dequantized+torch_ref.silu_mul_quantize": GateUp}
    model = session.model
    facts = blocks.DeviceFacts((10, 0), "stated device", 148, 0, 0)
    options = {"reference_precision": session.reference_precision, "device": "cpu"}
    session.plan = blocks.plan(
        model.provider_table, model.regimes, facts, session.sequences, model=model, options=options, factories=dict(factories(), **stand_ins)
    )


def _routed(sequences, capacity, stack="reference", kernels=False, **more):
    """A session of the tiny model on route ``prompt-pass`` on the CPU, loaded: of the reference stack, or of ``stack``.
    ``kernels``: its decode step is on provider rows (``_on_provider_rows``); its passes stay on reference chains
    alone: on the CPU no kernel row of a pass serves."""
    from model_samples import Session, TextIO

    model = _tiny_model()
    session = Session(model, TextIO.synthetic(model.geometry.vocab), sequences=sequences, stack=stack, device="cpu", capacity=capacity, prefill=ROUTE, **more)
    if kernels:
        _on_provider_rows(session)
    session.plan_table()
    session.load()
    return session


def _prompts(sequences, tokens, seed=1, vocab=272):
    generator = torch.Generator().manual_seed(seed)
    return [torch.randint(0, vocab, (tokens,), generator=generator) for _ in range(sequences)]


def _verdicts(lines):
    """Line name -> the verdict the line ends in, for the seven lines of a comparison of the two routes among ``lines``."""
    found = {}
    for line in lines:
        name = line[2:20].strip()
        if line.startswith("  ") and not line.startswith("    ") and name in LINES:
            found[name] = line.rsplit("    ", 1)[-1]
    return found


def _sample_script(monkeypatch):
    """The sample's program as a module, for its own functions; what loading it changes in the process leaves with the test."""
    monkeypatch.setattr(sys, "path", list(sys.path))  # the program puts its folder, samples/models, on the path
    monkeypatch.setenv("KINETO_LOG_LEVEL", os.environ.get("KINETO_LOG_LEVEL", "6"))  # and sets a default for the profiler's log level
    spec = importlib.util.spec_from_file_location("model_sample_run_prompt_route", MODELS / "run.py")
    sample = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sample)
    return sample


def _sample_on_the_cpu(monkeypatch, loads=True, built=None):
    """The sample's program as a module whose runs stay on the CPU: stated device facts (compute capability 10.0), the tiny
    geometry in the place of the reduced model, every session on the CPU, and the environment check answered.  With
    ``loads`` false a load is an ``AssertionError``.  ``built`` takes the options of every session the program
    builds."""
    from model_samples import blocks
    from model_samples.qwen_dense import QwenDense

    model_samples = importlib.import_module("model_samples")  # the package as an object: its names are patched below
    real_session = model_samples.Session

    def session(model, text, **options):
        if built is not None:
            built.append(dict(options))
        return real_session(model, text, **dict(options, device="cpu"))

    def no_load(self):
        raise AssertionError("reached a load")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device=None: (80 * GIB, 180 * GIB))
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device=None: 0)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda device=None: 0)
    monkeypatch.setattr(blocks.DeviceFacts, "probe", classmethod(lambda cls, device: cls((10, 0), "stated device", 148, 180 * GIB, 80 * GIB)))
    monkeypatch.setattr(model_samples, "check_environment", lambda: model_samples.Environment("1.34.0", "1.34.0", True, "0123456789ab", "2.13.0", "4.8.0"))
    if not loads:
        monkeypatch.setattr(real_session, "load", no_load)
    monkeypatch.setattr(model_samples, "Session", session)
    monkeypatch.setattr(QwenDense, "reduced", classmethod(lambda cls, layers=None: _tiny_model()))
    return _sample_script(monkeypatch)


def _run(sample, capsys, arguments):
    """One run of the program's ``main``: ``(exit code, the lines of the run)``.  A seeded run writes no text."""
    capsys.readouterr()
    code = sample.main(list(arguments))
    captured = capsys.readouterr()
    assert captured.out == "", "a seeded run writes nothing to standard output"
    return code, captured.err.splitlines()


def _starting(lines, start):
    return [line for line in lines if line.startswith(start)]


# ---------------------------------------------------------------------- the flag
def _the_copies_of_the_route(monkeypatch):
    """What the help text says of the bf16 copies a run on the route keeps beside what its stack holds, with the 27B model:
    its sentences, their figures counted here as the memory sentence counts them -- the published geometry, the plans
    of a session on each route on stated device facts, per stack and GPU class -- and rounded to the GiB.  A row of a
    pass that takes a block off its chain, or puts one back, changes these figures and so the text."""
    from model_samples import Session, TextIO, blocks
    from model_samples.qwen_dense import QwenDense

    full, classes = QwenDense(), ((10, 0), (10, 3), (10, 7))
    text = TextIO.synthetic(full.geometry.vocab)
    monkeypatch.setattr(blocks.Plan, "memory", lambda self, need, *more: "sentence")

    def more(stack, cc):
        monkeypatch.setattr(blocks.DeviceFacts, "probe", classmethod(lambda cls, device: cls(cc, "stated device", 148, 0, 200 << 30)))
        held = []
        for route in (ROUTE, "decode-step"):
            session = Session(full, text, sequences=1, stack=stack, device="cuda:0", capacity=600, prefill=route)
            session.plan_table()
            held.append(full.memory_bytes(1, 600, **session._kept(), **session._paged()))
        return (held[0] - held[1]) / (1 << 30)

    counted = {(stack, cc): more(stack, cc) for stack in ("native", "fe-entries", "fe-cublas") for cc in (*classes, (10, 1))}
    for stack in ("native", "fe-entries"):
        assert counted[stack, (10, 0)] == counted[stack, (10, 7)], "one figure for the two classes the rows of a pass name"
        for cc in ((10, 3), (10, 1)):  # a class they do not name: every block of a pass on its chain
            assert counted[stack, (10, 0)] < counted[stack, cc], "fewer where more blocks of a pass have rows"
    assert not any(counted["fe-cublas", cc] for cc in classes), "the stack that holds a copy of every weight keeps none more"
    native, entries = (tuple(round(counted[stack, cc]) for cc in ((10, 0), (10, 3))) for stack in ("native", "fe-entries"))
    return (
        f"with the 27B checkpoint about {native[0]} GiB more on the stack native on compute capability 10.0 and 10.7 and about {native[1]} GiB on 10.3",
        f"on the stack fe-entries about {entries[0]} GiB and about {entries[1]} GiB",
        "none on the stack fe-cublas, which holds a copy of every weight",
    )


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_the_flag_names_two_routes_and_the_default_feeds_decode_steps(monkeypatch, capsys):
    """``--prompt-route``: the routes are the helper layer's, the default is ``decode-step`` -- a run that does not name the
    flag is the run it always was -- and the ``--help`` text says what the other route is, what serves a pass, what a
    run on it holds, the bf16 copies it keeps per stack and GPU class as the memory sentence counts them, and what it
    is not for.  A route that is not one of the two is a usage error that names what was
    asked.  The route with draft tokens is taken: what it does not serve of such a run is the session's to refuse."""
    import run_options
    from model_samples import loop

    sample = _sample_script(monkeypatch)
    assert run_options.PROMPT_ROUTES == loop.PREFILL_ROUTES and run_options.PROMPT_PASS == loop.PROMPT_PASS == ROUTE
    assert sample.PROMPT_ROUTES is run_options.PROMPT_ROUTES, "a name of the program's flags is a name of the program"
    assert sample._arguments([]).prompt_route == "decode-step" and sample._arguments(["--model", "DIR"]).prompt_route == "decode-step"
    assert sample._arguments(ROUTED).prompt_route == ROUTE and sample._arguments(["--prompt-route", "decode-step"]).prompt_route == "decode-step"

    def usage(arguments):
        with pytest.raises(SystemExit) as stop:
            sample._arguments(arguments)
        assert stop.value.code == 2
        return capsys.readouterr().err.splitlines()[-1].split(": error: ", 1)[1]

    assert "argument --prompt-route: invalid choice: 'chunks'" in usage(["--prompt-route", "chunks"])
    drafted = sample._arguments([*ROUTED, "--draft-tokens", "2"])
    assert drafted.drafting and drafted.prompt_route == ROUTE, "the route with draft tokens: taken"
    assert sample._arguments([*ROUTED, "--speculative-config", '{"method": "mtp", "num_speculative_tokens": 2}']).prompt_route == ROUTE
    assert sample._arguments(["--prompt-route", "decode-step", "--draft-tokens", "2"]).drafting, "the default route, named: the run with draft tokens"
    # how many prompt tokens the pass check of a run holds: unset (the program's rule), a count from 2, or all of them -- with the route alone
    assert sample._arguments(ROUTED).pass_check_tokens is None and sample._arguments([]).pass_check_tokens is None
    assert sample._arguments([*ROUTED, "--pass-check-tokens", "130"]).pass_check_tokens == 130
    assert sample._arguments([*ROUTED, "--pass-check-tokens", "all"]).pass_check_tokens == "all"
    needs = "--pass-check-tokens bounds the pass check, which a run on route prompt-pass makes; it needs --prompt-route prompt-pass"
    assert usage(["--pass-check-tokens", "all"]) == needs and usage(["--prompt-route", "decode-step", "--pass-check-tokens", "64"]) == needs
    for count in ("1", "0", "-3", "2.5", "many", ""):
        assert usage([*ROUTED, "--pass-check-tokens", count]) == f"--pass-check-tokens {count}: all, or a whole number from 2 (a pass has two tokens or more)"

    with pytest.raises(SystemExit) as stop:
        sample._arguments(["--help"])
    text = "".join(capsys.readouterr().out.split())  # the help text is wrapped, at hyphens too: held without its white space
    assert stop.value.code == 0 and "--prompt-route{decode-step,prompt-pass}" in text
    for sentence in (
        "decode-step (default): one decode step per prompt token.",
        "prompt-pass: prompt passes over chunks of every sequence, each block of a pass a reference chain but where a kernel row of the printed "
        "table of a pass serves it, on compute capability 10.0 and 10.7 (which blocks: by the stack, the sequence count and the rows of the pass): the "
        "route states no speed",
        "its tokens can differ from the default route's on a provider stack",
        "the run holds its passes against decode steps of the reference stack in its last line (--pass-check-tokens)",
        'see "The prompt pass" in samples/models/qwen_dense/README.md.',
        "With draft tokens the drafter is called once behind every pass, on reference chains, and the run also holds its draft tokens against those "
        "behind decode steps of its own stack: gated on reference chains, reported where a block runs on a kernel",
        "--pass-check-tokens N|all",
        "the prompt tokens the pass check holds, the first N (from 2) or all of them (default: the whole prompt of the seeded run, the first 64 prompt "
        "tokens with --model); the check costs a decode step of the reference stack per held token and sequence; with draft tokens the draft check "
        "holds the same tokens, at a decode step of the run's own stack and a pass of the drafter per held token",
        "unless --prompt-route prompt-pass feeds it in prompt passes",
        "A run on that route keeps a bf16 copy of every weight a reference chain of a pass multiplies on beside what its stack holds",
        *_the_copies_of_the_route(monkeypatch),
    ):
        assert "".join(sentence.split()) in text, sentence
    assert (MODELS / "qwen_dense" / "README.md").read_text().count("\n## The prompt pass\n") == 1, "the section the help text points at"
    assert sample.PASS_CHECKED_TOKENS == run_options.PASS_CHECKED_TOKENS == 64 == PAGE, "the count the help text names is the program's"
    # the rows of a pass and the sequences the route serves are the model's limits: the help text and the program's own words name no number of them
    from model_samples.qwen_dense import configs

    limits = (f"{configs.PASS_ROWS:,}", f"1 to {configs.PASS_ROWS // configs.ATTENTION_PAGE} sequences")
    assert not any("".join(limit.split()) in text for limit in limits), "a limit of a pass written into the help text"
    # ... nor a count of the blocks of a pass that have a kernel row above their chain: the table of a pass holds them, and has more than the two
    # the text once counted
    with_kernel_rows = [block for block, rows in configs.PROMPT_PROVIDERS.items() if any(row.band != "same" and not row.fallback for row in rows)]
    assert len(with_kernel_rows) > 2 and "areferencechainbuttwo" not in text, with_kernel_rows


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_what_the_route_does_not_serve_is_an_error_line_before_the_plan(monkeypatch, capsys):
    """One sequence more than the route serves -- a page of every sequence no longer fits the rows of a pass: the session's
    own sentence, as ``[00] ERROR`` with the flag in front, exit code 1, before anything is planned or loaded -- no
    table, no traceback.  The count is the model's limits', not a number of this test."""
    from model_samples.qwen_dense import configs

    most = configs.PASS_ROWS // configs.ATTENTION_PAGE  # the sequences a pass of one page each has rows for
    sample = _sample_on_the_cpu(monkeypatch, loads=False)
    code, lines = _run(sample, capsys, [*REFERENCE, *ROUTED, "--sequences", str(most + 1)])
    page = f"route prompt-pass feeds a prompt in whole pages of {configs.ATTENTION_PAGE} positions"
    assert code == 1 and lines[-1].startswith(f"[00] ERROR --prompt-route prompt-pass: {page}"), lines[-1]
    assert lines[-1].endswith(f"it serves 1 to {most} sequences; got sequences={most + 1} (route decode-step feeds any number)"), lines[-1]
    assert not any(line.startswith("served by ") for line in lines), "refused in front of the plan"
    # a count the route serves beside one it does not: the first refusal ends the run, before a load
    code, lines = _run(sample, capsys, [*REFERENCE, *ROUTED, "--sequences", f"{most},{2 * most}"])
    assert code == 1 and f"got sequences={2 * most}" in lines[-1] and not any(line.startswith("served by ") for line in lines)


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_only_a_refusal_of_the_route_is_printed_under_the_flag(monkeypatch, capsys):
    """What route ``prompt-pass`` does not serve is refused by a type of its own (``loop.RouteRefused``, a ``ValueError``), and
    that is what the program prints as ``[00] ERROR --prompt-route prompt-pass: ...``.  Another ``ValueError`` of the
    session's constructor is no limit of the route and is not printed as one: with the flag it leaves the program
    as it does without."""
    from model_samples import Session, TextIO, loop
    from model_samples.qwen_dense import configs

    model = _tiny_model()
    text = TextIO.synthetic(model.geometry.vocab)
    most = configs.PASS_ROWS // configs.ATTENTION_PAGE
    assert issubclass(loop.RouteRefused, ValueError)
    with pytest.raises(loop.RouteRefused, match=f"^route prompt-pass feeds a prompt in whole pages .* got sequences={most + 1} "):
        Session(model, text, sequences=most + 1, stack="reference", device="cpu", capacity=80, prefill=ROUTE)
    with pytest.raises(ValueError) as other:
        Session(model, text, sequences=1, stack="reference", device="cpu", capacity=80, prefill="chunks")
    assert not isinstance(other.value, loop.RouteRefused), "a route that does not exist is no limit of route prompt-pass"

    sample = _sample_on_the_cpu(monkeypatch, loads=False)
    model_samples = importlib.import_module("model_samples")

    def refuses(model, text, **options):
        raise ValueError("a session that cannot be built, for a reason of its own")

    monkeypatch.setattr(model_samples, "Session", refuses)
    for arguments in (ROUTED, []):
        capsys.readouterr()
        with pytest.raises(ValueError, match="^a session that cannot be built, for a reason of its own$"):
            sample.main([*REFERENCE, *arguments])
        assert "ERROR --prompt-route" not in capsys.readouterr().err, "not printed as a refusal of the route"


# ---------------------------------------------------------------------- the pass check
@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_the_pass_check_holds_the_passes_of_a_run_against_decode_steps_of_the_reference_stack():
    """``tie_out.pass_checks`` on a loaded session of the route: it builds the session of decode steps itself, on the
    session's load, and hands back the seven lines of the comparison under one line that says what was held.  The
    whole prompt; its first tokens, fed as a prompt of their own, where a bound is given; a prompt of one token, which
    has no pass; a session of the other route, refused by name.  The session is left reset."""
    from model_samples import Session, TextIO, tie_out

    session = _routed(2, 80)
    prompts = _prompts(2, 70)
    checks = tie_out.pass_checks(session, prompts)
    assert checks.ok and checks.judged == 7 and _verdicts(checks.lines) == dict.fromkeys(LINES, "PASS"), checks.text()
    assert checks.lines[0] == "pass check (the whole prompt of 70 tokens; the passes of stack reference against decode steps of the reference stack)"
    assert checks.lines[1] == "prompt passes against decode steps (2 sequences, a prompt of 70 tokens fed as 70 tokens; 3 layers)"
    assert len(checks.lines) == 9 and session.uncopied_weights() == (), "the load of a session of the route keeps every copy a decode step reads"
    assert (session.state.position, session.record.count, session.prompt_record.count) == (0, 0, 0), "the check leaves the session reset"

    bounded = tie_out.pass_checks(session, prompts, max_tokens=64)
    assert bounded.ok and bounded.judged == 7, bounded.text()
    assert bounded.lines[0].startswith("pass check (the first 64 of 70 prompt tokens, fed as a prompt of their own; the passes of stack reference ")
    assert bounded.lines[1] == "prompt passes against decode steps (2 sequences, a prompt of 64 tokens fed as 64 tokens; 3 layers)"
    assert tie_out.pass_checks(session, prompts, max_tokens=200).lines[0].startswith("pass check (the whole prompt of 70 tokens; "), "a bound past the prompt"

    one = tie_out.pass_checks(session, _prompts(2, 1))
    assert one.ok and one.judged == 0 and len(one.lines) == 2, one.text()
    assert one.lines[0] == "pass check (the whole prompt of 1 token; the passes of stack reference against decode steps of the reference stack)"
    assert one.lines[1] == "  passes            a prompt of one token is a decode step: no pass was fed and none is held    REPORTED"
    assert session.state.position == 0 and session.prompt_record.prompt is None, "nothing was fed"

    model = _tiny_model()
    decode = Session(model, TextIO.synthetic(model.geometry.vocab), sequences=2, stack="reference", device="cpu", capacity=80)
    with pytest.raises(
        ValueError, match="pass_checks holds the prompt passes of a session on route prompt-pass; this session feeds its prompt on route decode-step"
    ):
        tie_out.pass_checks(decode, prompts)


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_the_pass_check_of_a_provider_stack_gates_every_byte_line(monkeypatch):
    """Where the decode step of the session is on kernels -- by its plan, not by the name of its stack -- a part of one token
    is a decode step on kernels, and behind such a step the comparison of the two routes gates no byte.  The pass
    check then holds the prompt without that token: the passes alone, every line gated -- never ``REPORTED`` -- and
    the line says which token was left to the ``tokens`` line of the run's checks.  A pass that leaves a row a little off
    fails its line there.  Where the step runs reference chains alone the token stays in: on the reference stack,
    and on a provider stack whose overrides put every block of the step on its reference row.  (The provider rows
    are served by stand-ins that run the reference's own arithmetic.)"""
    from model_samples import blocks, tie_out
    from model_samples.qwen_dense import QwenDense

    native = _routed(16, 70, stack="fe-cublas", kernels=True, pass_rows=GATED_ROWS)
    assert len(native.step_kernels()) == 6 and native.pass_blocks()["kernels"] == native.pass_blocks()["copies"] == []
    prompts = _prompts(16, 65)
    checks = tie_out.pass_checks(native, prompts)
    assert checks.ok and checks.judged == 7 and _verdicts(checks.lines) == dict.fromkeys(LINES, "PASS"), checks.text()
    assert checks.lines[0] == (
        "pass check (the whole prompt of 65 tokens, without token 64: a part of one token, a decode step of stack fe-cublas that the tokens line of the "
        "run's checks holds; the passes of stack fe-cublas against decode steps of the reference stack)"
    )
    # the words of that line are the ones a run announces the check with, and the rule of the last part is the route's own parts
    assert tie_out.pass_held(native, 65) == (64, checks.lines[0][len("pass check (") :].split("; the passes of stack ", 1)[0])
    assert tie_out.pass_held(native, 65, 64) == (64, "the first 64 of 65 prompt tokens, fed as a prompt of their own"), "a bound on a page border drops nothing"
    assert tie_out.pass_held(native, 130, 65)[0] == 64 and tie_out.pass_held(native, 1) == (1, "the whole prompt of 1 token")
    assert checks.lines[1] == "prompt passes against decode steps (16 sequences, a prompt of 64 tokens fed as 64 tokens; 3 layers)"
    assert not any(line.endswith("REPORTED") for line in checks.lines), "a line that cannot fail on a finite value is not what the verdict counts"

    prompt_pass = QwenDense.prompt_pass

    def a_little_off(self, call, weights, state, ids, tokens):
        out = prompt_pass(self, call, weights, state, ids, tokens)
        state.pass_hidden.add_(0.25)
        return out

    monkeypatch.setattr(QwenDense, "prompt_pass", a_little_off)
    wrong = tie_out.pass_checks(native, prompts)
    monkeypatch.setattr(QwenDense, "prompt_pass", prompt_pass)
    assert not wrong.ok and [name for name, verdict in _verdicts(wrong.lines).items() if verdict == "FAIL"] == ["last rows"], wrong.text()

    reference_rows = blocks.parse_overrides(list(REFERENCE_ROWS))
    for session in (_routed(16, 70, pass_rows=GATED_ROWS), _routed(16, 70, stack="fe-cublas", overrides=reference_rows, pass_rows=GATED_ROWS)):
        assert session.step_kernels() == []
        whole = tie_out.pass_checks(session, prompts)
        assert whole.ok and whole.judged == 7 and _verdicts(whole.lines) == dict.fromkeys(LINES, "PASS"), whole.text()
        assert whole.lines[0].startswith(f"pass check (the whole prompt of 65 tokens; the passes of stack {session.stack} ")
        assert whole.lines[1].endswith("a prompt of 65 tokens fed as 64 tokens + 1 decode step; 3 layers)")


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_the_bound_of_the_pass_check_is_a_stated_limit(monkeypatch):
    """What a bounded pass check does not see, pinned as that.  Sixteen sequences of 130 tokens are two passes of 64 tokens
    and one of two; a pass that is wrong from the second part on -- here: the final-norm rows of another token --
    leaves the first 64 tokens as they should be.  Held on its first 64 tokens the check passes, and its first line
    says that it held 64 of 130; held whole it fails the line of the item.  (Passes of ``GATED_ROWS`` rows.)"""
    from model_samples import tie_out
    from model_samples.qwen_dense import QwenDense

    session = _routed(16, 140, pass_rows=GATED_ROWS)
    prompts = _prompts(16, 130)
    prompt_pass = QwenDense.prompt_pass

    def wrong_behind_the_first_page(self, call, weights, state, ids, tokens):
        out = prompt_pass(self, call, weights, state, ids, tokens)
        if state.position > PAGE:
            state.pass_hidden.copy_(state.pass_hidden.roll(1, dims=1))
        return out

    monkeypatch.setattr(QwenDense, "prompt_pass", wrong_behind_the_first_page)
    bounded = tie_out.pass_checks(session, prompts, max_tokens=64)
    assert bounded.ok and bounded.lines[0].startswith("pass check (the first 64 of 130 prompt tokens, fed as a prompt of their own; "), bounded.text()
    whole = tie_out.pass_checks(session, prompts)
    assert not whole.ok and [name for name, verdict in _verdicts(whole.lines).items() if verdict == "FAIL"] == ["last rows"], whole.text()
    assert whole.lines[1].endswith("a prompt of 130 tokens fed as 2 x 64 + 2 tokens; 3 layers)")


# ---------------------------------------------------------------------- the verdict of a run
@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_a_run_on_the_route_counts_its_pass_check_into_its_own_verdict(monkeypatch, capsys):
    """``main()`` on the CPU, the seeded run on the reference stack at one and at two sequences.  On the route every count says
    that its prompt goes through prompt passes and in which parts, prints the table of a pass under the table of its
    step, names the route on the first-token line of its report, and holds its passes against decode steps of the
    reference stack -- the whole prompt, all seven lines gated -- before its last line.  The same run without the
    flag prints none of that and produces the same tokens."""
    built = []
    sample = _sample_on_the_cpu(monkeypatch, built=built)
    code, lines = _run(sample, capsys, [*REFERENCE, *ROUTED, "--sequences", "1,2"])
    assert code == 0 and lines[-1] == "[00] RAN reference stack (no provider checked)", "\n".join(lines[-40:])
    assert [options["prefill"] for options in built] == [ROUTE, ROUTE] and [options["sequences"] for options in built] == [1, 2]
    decoding = _starting(lines, "[00] decoding: ")
    tokens = int(decoding[0].split("[00] decoding: ", 1)[1].split(" ", 1)[0])
    assert tokens >= 2 and len(decoding) == 2, "the seeded prompt is a pass"
    assert all(
        line.startswith(f"[00] decoding: {tokens} prompt tokens in prompt passes ({tokens} tokens), then 32 new tokens and a traced pass; ")
        for line in decoding
    )
    assert len(_starting(lines, "the prompt of this session goes through prompt passes of up to ")) == 2, "the table of a pass, per count"
    first = _starting(lines, "first token ")
    assert len(first) == 2 and all(
        f"prefill route: prompt pass, {tokens} tokens as {tokens} tokens; not a time to first token of record" in line for line in first
    )
    said = _starting(lines, "[00] pass check: ")
    assert (
        said
        == [
            "[00] pass check: the prompt's passes against decode steps of the reference stack, a decode step per held prompt token "
            f"(the whole prompt of {tokens} tokens)"
        ]
        * 2
    )
    heads = _starting(lines, "pass check (")
    assert heads == [f"pass check (the whole prompt of {tokens} tokens; the passes of stack reference against decode steps of the reference stack)"] * 2
    compared = _starting(lines, "prompt passes against decode steps (")
    assert compared == [
        f"prompt passes against decode steps (1 sequence, a prompt of {tokens} tokens fed as {tokens} tokens; 3 layers)",
        f"prompt passes against decode steps (2 sequences, a prompt of {tokens} tokens fed as {tokens} tokens; 3 layers)",
    ]
    for start in (lines.index(compared[0]), lines.index(compared[1])):
        assert _verdicts(lines[start + 1 : start + 8]) == dict.fromkeys(LINES, "PASS"), "\n".join(lines[start : start + 8])
    assert lines.index(heads[1]) < len(lines) - 8 and not any(line.endswith("    FAIL") for line in lines)
    hashed = _starting(lines, "[00] seeded weights: the output is not language; ids hash ")

    built.clear()
    code, plain = _run(sample, capsys, [*REFERENCE, "--sequences", "1,2"])
    assert code == 0 and plain[-1] == "[00] RAN reference stack (no provider checked)"
    assert [options["prefill"] for options in built] == ["decode-step", "decode-step"]
    assert all(f"[00] decoding: {tokens} prompt tokens through the decode step, then 32 new tokens" in line for line in _starting(plain, "[00] decoding: "))
    assert not [line for line in plain if "pass check" in line or "prompt passes" in line or "prompt pass" in line], "a default run names no pass"
    assert all(f"prefill route: decode step, {tokens} tokens x one step" in line for line in _starting(plain, "first token "))
    assert _starting(plain, "[00] seeded weights: the output is not language; ids hash ") == hashed, "the same tokens by either route"


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_the_flag_sets_how_many_prompt_tokens_the_pass_check_of_a_run_holds(monkeypatch, capsys):
    """``--pass-check-tokens`` under ``main()``, the seeded run on the reference stack.  Without the flag the seeded run holds its
    whole prompt; ``all`` and a count past the prompt hold the same; a smaller count holds the first tokens, fed as a
    prompt of their own.  The line that announces the check and the check's own first line say it in the same
    words, both counts named."""
    sample = _sample_on_the_cpu(monkeypatch)

    def held(arguments):
        code, lines = _run(sample, capsys, [*REFERENCE, *ROUTED, "--sequences", "2", *arguments])
        assert code == 0 and lines[-1] == "[00] RAN reference stack (no provider checked)", "\n".join(lines[-12:])
        said, heads = _starting(lines, "[00] pass check: "), _starting(lines, "pass check (")
        assert len(said) == len(heads) == 1
        words = heads[0][len("pass check (") :].split("; the passes of stack ", 1)[0]
        assert said[0] == f"[00] pass check: the prompt's passes against decode steps of the reference stack, a decode step per held prompt token ({words})"
        tokens = int(_starting(lines, "[00] decoding: ")[0].split("[00] decoding: ", 1)[1].split(" ", 1)[0])
        return tokens, words, _starting(lines, "prompt passes against decode steps (")[0]

    tokens, words, compared = held([])
    whole = f"the whole prompt of {tokens} tokens"
    assert (
        tokens > 9
        and words == whole
        and compared == f"prompt passes against decode steps (2 sequences, a prompt of {tokens} tokens fed as {tokens} tokens; 3 layers)"
    )
    assert held(["--pass-check-tokens", "all"])[1:] == (whole, compared) and held(["--pass-check-tokens", str(tokens + 40)])[1:] == (whole, compared)
    _, words, compared = held(["--pass-check-tokens", "8"])
    assert words == f"the first 8 of {tokens} prompt tokens, fed as a prompt of their own"
    assert compared == "prompt passes against decode steps (2 sequences, a prompt of 8 tokens fed as 8 tokens; 3 layers)"


def _not_handed_over(state, before):
    for layer, kept in zip(state.layers, before):
        if hasattr(layer, "conv_storage"):
            layer.state.copy_(kept[0])  # the pass ran on the pool and its recurrent states were not written back


def _history_of_the_wrong_rows(state, before):
    for layer in state.layers:
        if hasattr(layer, "conv_storage"):
            layer.conv_storage[:, :3] = layer.conv_storage[:, :3].roll(1, dims=1)  # the three taps, of rows one off


def _first_rows_missing(state, before):
    for layer in state.layers:
        if not hasattr(layer, "conv_storage"):
            layer.k[:, :, :2] = 0  # the rows of the prompt's first positions were never inserted
            layer.v[:, :, :2] = 0


#: a pass that leaves one thing wrong -> the line of the pass check that sees it
WRONG_PASSES = {
    "the recurrent state is not handed over": (_not_handed_over, "recurrent state"),
    "the position is not moved": (lambda state, before: setattr(state, "position", 0), "position"),
    "the history of the wrong rows": (_history_of_the_wrong_rows, "history"),
    "rows of the prompt are missing from the cache": (_first_rows_missing, "attention cache"),
    "the final-norm rows of another token": (lambda state, before: state.pass_hidden.copy_(state.pass_hidden.roll(1, dims=1)), "last rows"),
    "the chosen ids are not kept": (lambda state, before: setattr(state, "greedy", None), "first new token"),
}


def _planted(monkeypatch, defect):
    """Plant ``defect`` in every prompt pass of the family: the pass runs, then one item of what it leaves is spoiled."""
    from model_samples.qwen_dense import QwenDense

    spoil, failing = WRONG_PASSES[defect]
    prompt_pass = QwenDense.prompt_pass

    def wrong(self, call, weights, state, ids, tokens):
        before = [tuple(t.clone() for t in layer.tensors()) for layer in state.layers]
        out = prompt_pass(self, call, weights, state, ids, tokens)
        spoil(state, before)
        return out

    monkeypatch.setattr(QwenDense, "prompt_pass", wrong)
    return failing


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("defect", list(WRONG_PASSES))
def test_a_planted_pass_defect_fails_the_runs_own_verdict(monkeypatch, capsys, defect):
    """A pass that leaves one thing wrong, planted under ``main()``: the recurrent states not handed over, the position not
    moved, the history of the wrong rows, rows of the prompt missing from the cache, the final-norm rows of another
    token.  The run's own last line is ``[00] FAIL`` and its exit code 1, on the reference stack -- where a plain run
    checks nothing else -- and the line that fails is the line of that item, under the pass check.  A defect that
    leaves the loop running (every one but the position) fails no other line; the same run without the defect ends
    as it should."""
    sample = _sample_on_the_cpu(monkeypatch)
    arguments = [*REFERENCE, *ROUTED, "--sequences", "2"]
    code, lines = _run(sample, capsys, arguments)
    assert code == 0 and lines[-1] == "[00] RAN reference stack (no provider checked)", "the run without the defect"
    with monkeypatch.context() as patched:
        failing = _planted(patched, defect)
        if failing == "position":  # the loop of the run cannot go on from a position that never moved: the check itself is what is held here
            from model_samples import tie_out

            checks = tie_out.pass_checks(_routed(2, 80), _prompts(2, 70))
            assert not checks.ok and _verdicts(checks.lines)["position"] == "FAIL", checks.text()
            return
        code, lines = _run(sample, capsys, arguments)
    assert code == 1 and lines[-1] == "[00] FAIL", "\n".join(lines[-14:])
    start = next(index for index, line in enumerate(lines) if line.startswith("prompt passes against decode steps ("))
    verdicts = _verdicts(lines[start + 1 : start + 8])
    assert verdicts[failing] == "FAIL" and [name for name, verdict in verdicts.items() if verdict == "FAIL"] == [failing], "\n".join(lines[start : start + 8])
    assert sum(line.endswith("    FAIL") for line in lines) == 1, "one line fails: the one that names the item"


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_a_pass_that_keeps_no_chosen_ids_fails_the_line_of_the_first_new_token():
    """A pass that leaves the state without the ids it chose: the comparison does not stop on the missing tensor, it fails
    the line that compares it -- ``first new token``, by the name of what is missing -- and every other line is
    judged as without the defect."""
    from model_samples import tie_out
    from model_samples.qwen_dense import QwenDense

    session, prompts = _routed(2, 80), _prompts(2, 70)
    prompt_pass = QwenDense.prompt_pass

    def wrong(self, call, weights, state, ids, tokens):
        out = prompt_pass(self, call, weights, state, ids, tokens)
        state.greedy = None
        return out

    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(QwenDense, "prompt_pass", wrong)
        checks = tie_out.pass_checks(session, prompts)
    verdicts = _verdicts(checks.lines)
    assert not checks.ok and [name for name, verdict in verdicts.items() if verdict == "FAIL"] == ["first new token"], checks.text()
    assert verdicts == {**dict.fromkeys(LINES, "PASS"), "first new token": "FAIL"}, checks.text()
    assert _starting(checks.lines, "  first new token ")[0].endswith(" differ at the ids the state keeps    FAIL"), checks.text()
    assert tie_out.pass_checks(session, prompts).ok, "the same session without the defect"


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_the_same_value_that_is_not_finite_on_both_sides_fails_its_line_on_the_reference_stack():
    """Equal bytes are no pass where they hold a value that is not finite.  The same NaN or infinity behind the prompt in
    what the passes leave and in what the decode steps leave, both on the reference stack, fails the line that
    compares that tensor -- the states (recurrent state), the taps (history), the cache rows (attention cache), the
    final-norm rows (last rows), the logits behind a part (first new token) -- by its name, and no other line."""
    from model_samples import tie_out
    from model_samples.qwen_dense import QwenDense

    session, prompts, tokens = _routed(2, 80), _prompts(2, 70), 70
    clean = tie_out.pass_checks(session, prompts)
    assert clean.ok and clean.judged == 7 and _verdicts(clean.lines) == dict.fromkeys(LINES, "PASS"), clean.text()
    methods = {"step": QwenDense.step, "prompt_pass": QwenDense.prompt_pass}

    def nan_in_the_state(state, out):
        state.layers[0].state[1, 0, 0, 0] = float("nan")

    def nan_in_a_tap(state, out):
        state.layers[0].conv_storage[1, 0, 0] = float("nan")

    def nan_in_the_cache(state, out):
        state.layers[1].k[0, 0, 5, 0] = float("nan")

    def infinite_last_row(state, out):
        state.hidden[1, 3] = float("inf")

    def nan_in_the_logits(state, out):
        out[1][0, 0] = float("nan")

    def spoiled(method, spoil):
        def wrong(self, call, weights, state, ids, *rest):
            out = method(self, call, weights, state, ids, *rest)
            if state.position == tokens:  # behind the prompt, on either route: nothing is computed from the planted value
                spoil(state, out)
            return out

        return wrong

    for spoil, failing, where in (
        (nan_in_the_state, "recurrent state", " at layer 0"),
        (nan_in_a_tap, "history", " at layer 0"),
        (nan_in_the_cache, "attention cache", " at layer 1"),
        (infinite_last_row, "last rows", ""),
        (nan_in_the_logits, "first new token", f" at the logits behind part 0 (positions 0 to {tokens - 1})"),
    ):
        with pytest.MonkeyPatch.context() as patched:
            for name, method in methods.items():
                patched.setattr(QwenDense, name, spoiled(method, spoil))
            made = tie_out.pass_checks(session, prompts)
        verdicts = _verdicts(made.lines)
        assert not made.ok and [name for name, verdict in verdicts.items() if verdict == "FAIL"] == [failing], f"{failing}\n{made.text()}"
        assert _starting(made.lines, f"  {failing} ")[0].endswith(f" hold a value that is not finite{where}    FAIL"), made.text()
    assert tie_out.pass_checks(session, prompts).ok, "the same session without a planted value"


# ---------------------------------------------------------------------- wrong routes
def _route_of_a_run(lines, calls):
    """What a run did with its prompt, read off its own lines and the calls of a pass it made: the route its ``decoding``
    line announces, the route the first-token line of its report states, and whether it made a pass and checked one.
    ``AssertionError``, by the name of what disagrees, where these are not one route."""
    announced = ROUTE if " prompt tokens in prompt passes (" in _starting(lines, "[00] decoding: ")[0] else "decode-step"
    reported = ROUTE if "prefill route: prompt pass, " in _starting(lines, "first token ")[0] else "decode-step"
    checked = bool(_starting(lines, "pass check ("))
    assert announced == reported, f"the run announced route {announced} and its report states route {reported}"
    assert (len(calls) > 0) == (reported == ROUTE), f"the report states route {reported} and the run made {len(calls)} prompt passes"
    assert checked == (reported == ROUTE), f"a run on route {reported} {'made' if checked else 'made no'} pass check"
    return reported


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_a_run_that_takes_another_route_than_it_was_asked_for_fails_by_name(monkeypatch, capsys):
    """Wrong routes under ``main()``, each failing for the reason it names.  A run reads its route off its session: with the
    flag it makes prompt passes, says so twice and checks them; without it it makes none.  A program that drops the
    flag on the way to its session feeds decode steps under ``--prompt-route prompt-pass``, and one that forces the
    route feeds passes in a default run: each is read as the route it took, which is not the one it was asked for."""
    from model_samples.qwen_dense import QwenDense

    calls, prompt_pass = [], QwenDense.prompt_pass

    def counted(self, call, weights, state, ids, tokens):
        calls.append(tokens)
        return prompt_pass(self, call, weights, state, ids, tokens)

    monkeypatch.setattr(QwenDense, "prompt_pass", counted)
    sample = _sample_on_the_cpu(monkeypatch)

    def route(arguments):
        calls.clear()
        code, lines = _run(sample, capsys, [*REFERENCE, "--sequences", "1", *arguments])
        assert code == 0, "\n".join(lines[-12:])
        return _route_of_a_run(lines, calls)

    assert route(ROUTED) == ROUTE and route([]) == "decode-step" and route(["--prompt-route", "decode-step"]) == "decode-step"

    model_samples = importlib.import_module("model_samples")
    session = model_samples.Session
    # the flag dropped on the way to the session: decode steps under --prompt-route prompt-pass
    with monkeypatch.context() as patched:
        patched.setattr(model_samples, "Session", lambda model, text, **options: session(model, text, **dict(options, prefill="decode-step")))
        assert route(ROUTED) == "decode-step", "what this harness reads off a run that was asked for the route and did not take it"
    # the route forced: prompt passes in a default run
    with monkeypatch.context() as patched:
        patched.setattr(model_samples, "Session", lambda model, text, **options: session(model, text, **dict(options, prefill=ROUTE)))
        assert route([]) == ROUTE, "and off a default run that took it"


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_a_routed_run_that_feeds_other_parts_than_the_rule_fails_its_parts_line(monkeypatch, capsys):
    """A session of the route whose prompt is cut into other parts than the route's rule -- here every token a part of its
    own, so the prompt goes through decode steps under the name of the route.  On the reference stack every part
    leaves the bytes of its tokens: no byte line can see it.  The ``parts`` line of the pass check holds the parts
    against the rule written out a second time, fails alone, and the run ends in ``[00] FAIL``."""
    from model_samples import loop

    sample = _sample_on_the_cpu(monkeypatch)
    monkeypatch.setattr(loop.Session, "prompt_record_rows", lambda self: 64)  # rows for a part per token
    monkeypatch.setattr(loop, "prompt_chunks", lambda position, tokens, chunk, page: [(position + index, 1) for index in range(tokens)])
    code, lines = _run(sample, capsys, [*REFERENCE, *ROUTED, "--sequences", "2"])
    assert code == 1 and lines[-1] == "[00] FAIL", "\n".join(lines[-14:])
    start = next(index for index, line in enumerate(lines) if line.startswith("prompt passes against decode steps ("))
    verdicts = _verdicts(lines[start + 1 : start + 8])
    assert [name for name, verdict in verdicts.items() if verdict == "FAIL"] == ["parts"], "\n".join(lines[start : start + 8])
    assert " decode steps; 3 layers)" in lines[start], "the first line of the comparison names what the prompt was fed as"


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_a_pass_check_whose_decode_side_is_fed_by_the_route_is_refused(monkeypatch):
    """The blind spot the pass check is there for: a comparison whose other side feeds the prompt by the route as well holds a
    pass against itself.  A pass check that builds its second session on route ``prompt-pass`` is refused by the
    comparison, by name, in front of the first call."""
    from model_samples import tie_out

    session = _routed(2, 80)
    built = tie_out.Session
    monkeypatch.setattr(tie_out, "Session", lambda *arguments, **options: built(*arguments, **dict(options, prefill=ROUTE)))
    with pytest.raises(ValueError, match="prompt_checks compares a session on route prompt-pass with a session on route decode-step"):
        tie_out.pass_checks(session, _prompts(2, 70))
    assert session.state.position == 0 and session.prompt_record.prompt is None, "refused in front of the first call"


# ---------------------------------------------------------------------- the sentences
@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_what_a_run_says_of_a_prefill_kernel_follows_the_plan_of_the_pass(monkeypatch):
    """The first-token line before the load, by route, and where its words about a prefill kernel come from.  On route
    ``decode-step`` it counts decode steps and says that this route has no prefill kernel.  On route ``prompt-pass`` it
    names the parts of every prompt and what serves the blocks of a pass, read from the plan of the pass
    (``Session.pass_blocks``): in this test's session, of the reference stack, every block a reference chain.  A row
    of a pass that leaves its chain changes
    the sentence without a change of it -- and not what the sentence is for: one kernel row beside chains, or a
    library call over a copy, leaves blocks of the pass on fallback rows, and the class of the run's record stays
    ``orientation`` until the last of them is gone.  So it does while a kernel row of the pass is an interim row
    (``ProviderRow.interim``): the sentence names that block, and the class has a reason of its own for it."""
    import serving_options
    from model_samples import loop, perf
    from model_samples.qwen_dense import configs

    line = serving_options.first_token_line([("the default prompt", 58), ("--prompt 2", 1300)])
    assert line == (
        "first token: a prompt goes through the decode step, one step per prompt token (--prompt-route decode-step, the default: no prefill kernel on "
        "this route): 58 decode steps before the first new token of the default prompt, as long as 58 new tokens take; 1,300 of --prompt 2. "
        "No text is written until then; the first token line of the report has the time"
    )
    session = _routed(1, 80)
    plan = session.pass_plans[session.pass_chunk]
    labels = [part[0] for part in plan.parts() if part[3].fallback]  # the blocks of a pass a kernel is planned for: each on its reference chain
    chains = session.pass_blocks()
    assert chains == {"kernels": [], "copies": [], "chains": labels} and len(labels) >= 3 and loop.pass_fallbacks(chains) == labels
    assert loop.pass_blocks_text(chains) == "every block of a pass is a reference chain: no prefill kernel"
    chunk = session.pass_chunk  # of one sequence: the most rows a pass of this model takes, in whole pages -- the model's limit, no number of this test
    assert chunk == configs.ATTENTION_PAGE * (configs.PASS_ROWS // configs.ATTENTION_PAGE) and session.pass_model.page == configs.ATTENTION_PAGE
    lengths = (58, chunk + 276, chunk + 1, 8 * chunk)
    chunks = [loop.prompt_chunks(0, tokens, chunk, configs.ATTENTION_PAGE) for tokens in lengths]
    parts = [loop.parts_text(of) for of in chunks]
    assert parts == ["58 tokens", f"{chunk:,} + 276 tokens", f"{chunk:,} tokens + 1 decode step", f"8 x {chunk:,} tokens"]
    # how many passes and decode steps fed a prompt: what a first-token line of the performance mode says in front of the parts
    assert [loop.fed_counts(of) for of in chunks] == [(1, 0), (2, 0), (1, 1), (8, 0)]
    assert [loop.fed_text(*loop.fed_counts(of)) for of in chunks] == ["1 pass", "2 passes", "1 pass and 1 decode step", "8 passes"]
    assert loop.fed_text(*loop.fed_counts(loop.prompt_chunks(0, 1, chunk, configs.ATTENTION_PAGE))) == "1 decode step"
    routed = serving_options.first_token_line(
        [("the default prompt", 58, parts[0]), ("--prompt 2", lengths[1], parts[1]), ("--prompt 3", lengths[2], parts[2])],
        loop.pass_blocks_text(chains),
    )
    assert routed == (
        "first token: a prompt goes through prompt passes (--prompt-route prompt-pass), a part of two tokens or more as one pass: 58 tokens of the "
        f"default prompt as 58 tokens; {lengths[1]:,} of --prompt 2 as {chunk:,} + 276 tokens; {lengths[2]:,} of --prompt 3 as {chunk:,} tokens + 1 decode "
        "step; every block of a pass is a reference chain: no prefill kernel. No text is written until then; the first token line of the report has the time"
    )
    # a session on route decode-step has no pass: no blocks of one, no parts, no table
    decode = _decode_session()
    assert decode.pass_blocks() is None and loop.pass_fallbacks(None) == [] and decode.prompt_parts(70) == [] and decode.pass_table() == ""
    assert session.prompt_parts(lengths[2]) == chunks[2] and session.pass_table().startswith("the prompt of this session goes through prompt passes of up to ")
    # a row of a pass that leaves its chain: the same code names, block by block, what serves it -- a kernel, a library call over a
    # copy of the weights, a reference chain -- and which blocks are still on a fallback row: while there is one, a time is no figure of record
    first, second, rest = labels[0], labels[1], labels[2:]
    a_kernel, a_copy = dict(fallback="", band="gdn_step"), dict(fallback="bf16 copy of 8-bit weights", band="bf16_rounding")
    kernel = SimpleNamespace(provider="cuDNN FE")  # what serves such a row instead of its chain
    parts = plan.parts()

    def served(rows):
        """The blocks of the pass where the rows of ``rows`` (label -> the fields of its row) serve their blocks."""
        changed = [(*part[:3], dataclasses.replace(part[3], **rows[part[0]]), kernel) if part[0] in rows else part for part in parts]
        monkeypatch.setattr(plan, "parts", lambda: changed, raising=False)
        return session.pass_blocks()

    one = served({first: a_kernel})
    assert one == {"kernels": [first], "copies": [], "chains": [second, *rest]} and loop.pass_fallbacks(one) == [
        second,
        *rest,
    ], "one kernel row, the rest chains"
    assert loop.pass_blocks_text(one) == f"of a pass a kernel serves {first}; a reference chain serves {', '.join([second, *rest])}"
    copy = served({first: a_copy})
    assert (
        copy == {"kernels": [], "copies": [first], "chains": [second, *rest]} and loop.pass_fallbacks(copy) == labels
    ), "a library call over a copy is no kernel"
    said = (
        f"of a pass no kernel serves a block; a library call over a copy of the weights serves {first}; a reference chain serves {', '.join([second, *rest])}"
    )
    assert loop.pass_blocks_text(copy) == said
    mixed = served({first: a_kernel, second: a_copy})
    assert mixed == {"kernels": [first], "copies": [second], "chains": rest} and loop.pass_fallbacks(mixed) == [second, *rest]
    said = f"of a pass a kernel serves {first}; a library call over a copy of the weights serves {second}; a reference chain serves {', '.join(rest)}"
    assert loop.pass_blocks_text(mixed) == said
    every = served(dict.fromkeys(labels, a_kernel))
    assert (
        every == {"kernels": labels, "copies": [], "chains": []} and loop.pass_fallbacks(every) == []
    ), "a kernel row for every block: no fallback row is left"
    assert loop.pass_blocks_text(every) == f"of a pass a kernel serves {', '.join(labels)}"
    assert loop.pass_interim(every) == loop.pass_interim(chains) == loop.pass_interim(None) == [], "no row of these plans is an interim row"
    # a kernel row for every block, one of them an INTERIM row: a kernel row like the others in what serves the block, named once more behind
    # them -- no block is on a fallback row, and the time is still no figure of record
    an_interim = dict(a_kernel, interim=True)
    stood_in = served({**dict.fromkeys(labels, a_kernel), second: an_interim})
    assert stood_in == {"kernels": labels, "copies": [], "chains": [], "interim": [second]}
    assert loop.pass_fallbacks(stood_in) == [] and loop.pass_interim(stood_in) == [second]
    assert loop.pass_blocks_text(stood_in) == f"of a pass a kernel serves {', '.join(labels)}; of them on an interim row: {second}"
    # ... by the attribute of the row alone: what the interim row of the family's table says it serves, on a row without the attribute, marks nothing
    worded = served({**dict.fromkeys(labels, a_kernel), second: dict(a_kernel, serves=configs.GATE_UP_INTERIM_ROW.serves)})
    assert configs.GATE_UP_INTERIM_ROW.interim and worded == every and loop.pass_interim(worded) == []
    # ... beside chains both are said; and the attribute on a fallback row marks no kernel
    beside = served({first: an_interim})
    assert beside == {"kernels": [first], "copies": [], "chains": [second, *rest], "interim": [first]}
    assert loop.pass_blocks_text(beside) == (
        f"of a pass a kernel serves {first}; of them on an interim row: {first}; a reference chain serves {', '.join([second, *rest])}"
    )
    assert served({first: dict(a_copy, interim=True)}) == copy, "a library call over a copy is a fallback row, whatever else its row carries"
    # the class of a run's record follows the same blocks: orientation, by a reason of its own, until the last block of a pass leaves its fallback
    # row -- and by another one while a kernel row of the pass is an interim row
    fallback, interim = perf.PASS_FALLBACK_ROWS, perf.PASS_INTERIM_ROWS
    assert interim == "blocks of a prompt pass on interim rows" != fallback
    of_class = ((chains, [fallback]), (one, [fallback]), (copy, [fallback]), (every, []), (None, []), (stood_in, [interim]), (beside, [fallback, interim]))
    for blocks, reasons in of_class:
        of_passes = (perf.passes_reason(blocks), perf.interim_reason(blocks))
        assert perf.record_class(False, False, True, "", "", (), of_passes)[1] == reasons, blocks


def _decode_session():
    from model_samples import Session, TextIO

    model = _tiny_model()
    return Session(model, TextIO.synthetic(model.geometry.vocab), sequences=1, stack="reference", device="cpu", capacity=16)


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_the_performance_mode_names_the_route_and_judges_timed_positions():
    """The pieces of the performance mode that follow the route.  The protocol line counts the decode steps of the stack: on
    route ``prompt-pass`` a pass is none of them, a part of one token is one, and the line names the parts.  The
    judged positions of a request whose prompt is fed in passes are timed positions -- no position of the prompt is
    a decode step of it.  One definition of the time to first token names both routes and no kernel.  The record
    class of a run with a block of a pass on a fallback row is ``orientation``, by a reason of its own."""
    from model_samples import loop, perf

    protocol = perf.Protocol(warmup=4, steps=8, requests=2)
    plain = protocol.line(58)
    assert plain.startswith("performance mode: at most 392 decode steps of this stack in all: ") and (5 * (58 + 8) + 58 + 4) == 392
    assert "; a prompt of 58 tokens is 58 decode steps in front of each; the reference's own passes are not counted" in plain
    routed = protocol.line(58, False, loop.prompt_chunks(0, 58, _routed(1, 80).pass_chunk, PAGE))
    assert routed.startswith("performance mode: at most 44 decode steps of this stack in all: ") and 5 * 8 + 4 == 44
    assert "; a prompt of 58 tokens is fed as 58 tokens in front of each (route prompt-pass: a pass is no decode step); the reference's" in routed
    one_more = protocol.line(65, False, loop.prompt_chunks(0, 65, 64, PAGE))
    assert one_more.startswith("performance mode: at most 50 decode steps of this stack in all: ") and 5 * (1 + 8) + 1 + 4 == 50
    assert "a prompt of 65 tokens is fed as 64 tokens + 1 decode step in front of each" in one_more

    assert [position for position, _ in perf.judged_positions(58, 256, PAGE)] == [*range(16), 63, 64, 312, 313]
    judged = perf.judged_positions(58, 256, PAGE, routed=True)
    assert [position for position, _ in judged] == [*range(58, 74), 312, 313], "the first timed positions, the page boundary among them, the last two"
    assert judged[0][1] == "one of the first 16 timed positions" and judged[-1][1] == "one of the last two timed positions"
    assert [position for position, _ in perf.judged_positions(20, 256, PAGE, routed=True)] == [*range(20, 36), 63, 64, 274, 275]
    assert all(position >= 58 for position, _ in judged), "no position of the prompt is a decode step of a request on the route"

    unit, definition = perf.DEFINITIONS["time_to_first_token"]
    assert unit == "ms" and "prefill kernel" not in definition
    assert (
        "the prompt on the run's route (decode-step: one decode step per prompt token; prompt-pass: prompt passes, a part of one token as a decode step)"
        in definition
    )
    assert definition.startswith("Per timed request: from the request being handed to the text path to the first new token's ids on the host -- ")
    assert (
        "Every timed request feeds its whole prompt on a state zeroed in front of it: nothing of an earlier request's prompt is kept (no prefix cache)."
        in definition
    )
    assert perf.record_class(False, False, True, "", "", ()) == (perf.CONTROLLED, [])
    assert perf.record_class(False, False, True, "", "", (), perf.PASS_FALLBACK_ROWS) == (perf.ORIENTATION, ["blocks of a prompt pass on fallback rows"])
