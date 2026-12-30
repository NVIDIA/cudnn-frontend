# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-only tests of the kernel row of a prompt pass of the model sample (``samples/models``): the recurrence of a
linear-attention layer over a whole pass in ONE call of cuDNN Frontend's public operation
(``cudnn.linear_attention.gated_delta_net``) in its default form, between the reference chain's own conv, beta / alpha
projection and gated norm (provider key ``fe.gated_delta_net+torch_ref.gdn_chains``).

A stand-in for the operation runs here: the reference recurrence, token by token, on the operands the adapter hands the
operation.  With it the adapter leaves the bytes of the reference chain, so these tests hold everything of the row but
the operation's own arithmetic -- which the GPU cells of ``test/python/linear_attention/frost`` judge in its band:

* the row: where it is selected and where the chain below it serves; its band, its key and its factory;
* the call: a whole pass in one call, the operands in the operation's layout, the layer's pool in place through the
  slots of the sequences, the default form -- no plan name, no batch-invariant form; the one form field of the row;
* what the adapter declines, and how the operation's own declines are named before the load and in a pass;
* the band of the row (``tie_out``: ``gdn_prompt_op``), with a defect of the operation for each thing it gates, and a
  defect of the block behind the operation -- the codes it returns -- which the ratio of the rows cannot see;
* the checks of a pass with the row: the held pass and its seven byte lines, the block line, the hand-over line; the
  run's own checks; one defect per line;
* the kernel check of a traced pass on written-out launch records: every call's kernels by name, the engine's kernels
  in the calls of the operation and nowhere else; how often it searches the patterns for a kernel name, counted; and
  the last line of a run of the program whose traced pass was not observed;
* an override that names a block only a pass has; the decode step's chain as four functions.

No GPU, no weights on disk, no profiler."""

import contextlib
import dataclasses
import math
import sys
import uuid
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
cudnn = pytest.importorskip("cudnn")

pytestmark = [pytest.mark.L0, pytest.mark.cpu_only_test]

MODELS = Path(__file__).resolve().parents[3] / "samples" / "models"
LA, FA = "linear_attention", "full_attention"
ROUTE = "prompt-pass"
BLOCK = "linear_attention.prompt"
KEY = "fe.gated_delta_net+torch_ref.gdn_chains"
ENTRIES = "fe.gated_delta_net+fe.causal_conv1d+fe.gated_norm_quant_prefill+torch_ref.gdn_gates"  # the row above it
# ... and the first row of the block, with the gate values on a multiply of cuDNN Frontend as well: the default of a pass where it serves
GATES = "fe.gated_delta_net+fe.causal_conv1d+fe.gated_norm_quant_prefill+fe.batch_invariant_matmul_bf16"
CHAIN = "torch_ref.gdn_prompt"
BYTE_LINES = ["recurrent state", "history", "attention cache", "last rows", "first new token"]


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


def _recurrence(calls=None, spoil=None, acc=torch.float64):
    """A stand-in for the public operation: the reference recurrence (``torch_ref.gdn_recurrence``) token by token on the
    operands it is handed, in place on the pool at ``state_indices``.  ``calls`` is handed the arguments of every call;
    ``spoil(rows, pool, slot_ids)`` changes what the call returns or leaves."""

    def operation(q, k, v, g, beta, cu_seqlens, **named):
        from model_samples.providers import torch_ref

        if calls is not None:
            calls.append(dict(named, q=q, k=k, v=v, g=g, beta=beta, cu_seqlens=cu_seqlens))
        pool, slot_ids = named["initial_state"], named["state_indices"]
        lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
        sequences, tokens = len(lengths), lengths[0]
        assert lengths == [tokens] * sequences and named["output_final_state"]
        p = SimpleNamespace(key_heads=q.shape[1], value_heads=v.shape[1], head_dim=q.shape[2], a_log=named["a_log"], dt_bias=named["dt_bias"])
        c = torch.cat([q.flatten(1), k.flatten(1), v.flatten(1)], dim=1).to(acc).unflatten(0, (sequences, tokens))
        ba = torch.cat([beta, g], dim=1).to(acc).unflatten(0, (sequences, tokens))
        rows = [torch_ref.gdn_recurrence(c[:, t], ba[:, t], slot_ids, p, SimpleNamespace(state=pool), acc) for t in range(tokens)]
        rows = torch.stack(rows, dim=1).flatten(0, 1)
        if spoil is not None:
            rows = spoil(rows, pool, slot_ids)
        return rows, pool

    return operation


@contextlib.contextmanager
def _the_operation_is(operation, form=(), unmet=False, gate=None, codes=None):
    """Inside: the row of the operation serves every GPU class and the tiny model's head counts, in the form ``form``; its
    adapter calls ``operation`` in place of the installed one and asks nothing of the installation; a plan on the CPU
    makes its first use.  A session selects the row by its key (``overrides``), whatever its stack.  ``gate(z)`` and
    ``codes(codes)`` plant a defect of the block itself, behind the operation: the gate rows its gated norm reads, and
    the codes it returns."""
    from model_samples import providers
    from model_samples.providers import fe
    from model_samples.qwen_dense import configs

    rows, registry = configs.PROMPT_PROVIDERS[BLOCK], providers.factories
    at = next(index for index, row in enumerate(rows) if row.key == KEY)  # the row of the operation, wherever it stands in its block
    declared = rows[at]

    class OnAStandIn(fe.GatedDeltaNetPromptBlock):
        first_use_devices = ("cpu",)

        def _operation(self):
            return operation

        def _installed(self):
            return None

        def _unmet(self):
            return unmet

        def __call__(self, x, z, hidden, slot_ids, params, slots, tokens):
            out = super().__call__(x, z if gate is None else gate(z), hidden, slot_ids, params, slots, tokens)
            return out if codes is None else type(out)(codes(out.codes.clone()), out.scale)

    rows[at] = dataclasses.replace(declared, classes=("any",), widths=(), form=tuple(form))
    providers.factories = lambda: dict(registry(), **{KEY: OnAStandIn})
    try:
        yield OnAStandIn
    finally:
        rows[at] = declared
        providers.factories = registry


def _on_provider_rows(session):
    """The decode step of ``session`` -- not yet planned -- on provider rows, as ``test_model_samples_prompt.py`` plants it:
    a plan of the model's table for a stated device whose providers are stand-ins that run the reference's own
    arithmetic under another type.  Its plan names kernels and a library over copies, with their bands; its bytes are
    the reference chain's on any host."""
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


def _pair(sequences, capacity, stack="fe-cublas", kernels=False, layers=None, **more):
    """Two sessions of the tiny model on one load, on the CPU: one feeds its prompt through decode steps of the reference
    stack, the other in prompt passes whose linear-attention layers run on the row of the operation.  A session of the
    reference stack stands in for one of a provider stack: the name of its stack is changed behind the load
    (``stack``) -- the name alone, which no check reads: the hook of a checked pass and the byte gate are given by
    the plans, and the plan of its decode step stays the reference chains'.  ``kernels``: the decode step of the second session is put on provider rows
    (``_on_provider_rows``), which is what the byte gate of a comparison reads.  ``layers``: the tiny widths with that
    many layers, the last ones of the published order.  -> ``(decode, passes)``, loaded; to be used inside
    ``_the_operation_is``, whose stand-in the row calls."""
    from model_samples import Session, TextIO
    from model_samples.qwen_dense import Geometry

    model = _tiny_model() if layers is None else _tiny_model(Geometry().layer_kinds[-layers:])
    text = TextIO.synthetic(model.geometry.vocab)
    common = dict(sequences=sequences, stack="reference", device="cpu", capacity=capacity)
    decode = Session(model, text, **common)
    passes = Session(model, text, share=decode, prefill=ROUTE, overrides={BLOCK: KEY}, **common, **more)
    if kernels:
        _on_provider_rows(passes)
    decode.plan_table([passes])
    decode.load()
    passes.load()
    passes.stack = stack
    return decode, passes


def _two_sizes(sequences, capacity, rows, smaller_rows):
    """Three sessions of the tiny model on one load, on the CPU: one feeds its prompt through decode steps of the reference
    stack, two in prompt passes whose linear-attention layers run on the row of the operation, built for passes of
    ``rows`` and of ``smaller_rows`` rows at most.  -> ``(decode, larger, smaller)``, loaded; to be used inside
    ``_the_operation_is``, whose stand-in the row calls."""
    from model_samples import Session, TextIO

    model = _tiny_model()
    text = TextIO.synthetic(model.geometry.vocab)
    common = dict(sequences=sequences, stack="reference", device="cpu", capacity=capacity)
    decode = Session(model, text, **common)

    def routed(size):
        return Session(model, text, share=decode, prefill=ROUTE, overrides={BLOCK: KEY}, pass_rows=size, **common)

    larger, smaller = routed(rows), routed(smaller_rows)
    decode.plan_table([larger, smaller])
    for session in (decode, larger, smaller):
        session.load()
    return decode, larger, smaller


def _prompts(sequences, tokens, seed=1, vocab=272):
    generator = torch.Generator().manual_seed(seed)
    return [torch.randint(0, vocab, (tokens,), generator=generator) for _ in range(sequences)]


def _same(a, b) -> bool:
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def _line(checks, name):
    return next((line for line in checks.lines if line.startswith(f"  {name} ")), "")


def _verdicts(checks):
    """Line name -> the verdict the line ends in, for every line of a comparison behind its first."""
    return {line[2:20].strip(): line.rsplit("    ", 1)[-1] for line in checks.lines[1:] if line.startswith("  ") and not line.startswith("    ")}


# ---------------------------------------------------------------------- the row
def test_the_row_of_the_operation_and_where_it_serves():
    """The third row of a pass's linear-attention block is the operation's between the chain's functions: compute
    capability 10.0, 10.3 and 10.7 -- the classes the row names --, the three provider stacks, a pass of two tokens per sequence or
    more at up to ``PASS_ROWS`` rows, the published head counts, the default form -- no field -- and the band
    ``gdn_prompt_op``.  A plan takes the first row that serves: where a row above serves -- the two that also run
    the conv and the gated norm on entries -- a pass is on that row, and on this one by an override of the block.
    Everywhere else the chain below it serves: another GPU class, a 10.x class the row does not name included, the reference
    stack, another head count; and an override of the block puts a pass back on the chain where the row would serve.
    The key is in the closed list with its factory and its entry text; it is no row of a step."""
    from model_samples import blocks, providers, tie_out
    from model_samples.blocks import DeviceFacts
    from model_samples.providers import fe, torch_ref
    from model_samples.qwen_dense import QwenDense, configs

    rows = configs.PROMPT_PROVIDERS[BLOCK]
    first, above, row, chain = (
        rows[0],
        rows[1],
        rows[2],
        rows[-1],
    )  # above it: the rows that also run the conv and the gated norm on entries, the first of them the default of a pass where it serves
    assert (first.key, above.key) == (GATES, ENTRIES)
    assert (row.key, chain.key) == (KEY, CHAIN) and chain.band == "same" and chain.stacks == configs.EVERY and len(rows) == 4
    assert row.classes == above.classes == ("cc10.0", "cc10.3", "cc10.7") and row.stacks == configs.PROVIDER_STACKS and "reference" not in row.stacks
    assert first.classes == ("cc10.0",), "the first row names the one class its bf16 multiply of the gate values has run on in a pass"
    # the row's ceiling is the configuration's, never a number of the row
    assert (row.sequences, row.tokens, row.rows) == ((1, None), (2, None), (2, configs.PASS_ROWS))
    assert row.serves == f"2 to {configs.PASS_ROWS:,} rows, two tokens per sequence or more, where the row above does not serve"
    assert row.form == () and row.sites == () and row.batch_invariant == (), "the default form: no field, and no class on which it is batch-invariant"
    assert row.widths == (("la_key_heads", 16), ("la_value_heads", 48), ("la_head_dim", 128))
    assert row.band == "gdn_prompt_op" and row.band in tie_out.BANDS and row.fallback == "" and row.measured == () and row.ci is True
    assert KEY in providers.KEYS and providers.factories()[KEY] is fe.GatedDeltaNetPromptBlock
    assert providers.ENTRY_NAMES[KEY] == (
        "cudnn.linear_attention.gated_delta_net between torch_ref.gdn_conv, torch_ref.gdn_gates and torch_ref.gdn_norm_quantize"
    )
    assert not any(r.key == KEY for step_rows in configs.PROVIDERS.values() for r in step_rows), "no row of a step"
    assert fe.GDN_OP_ARGUMENTS == {"PLAN": "plan_name"}, "the one field a row may name"
    block = fe.GatedDeltaNetPromptBlock
    assert [(k.id, k.origin, k.relation) for k in block.kernels][0] == ("gdn_forward", "cuDNN FE", "engine")
    assert block.kernels[1:] == torch_ref.GdnPrompt.kernels and block.state_args == torch_ref.GdnPrompt.state_args == (5,)
    assert block.captures is False and block.compiles is True

    published, tiny = QwenDense().pass_model(), _tiny_model().pass_model()

    def selected(cc, sequences, tokens, stack, key=None, model=published):
        return blocks.select_row(BLOCK, rows, DeviceFacts(cc), sequences, tokens, stack, key, model).key

    for stack in configs.PROVIDER_STACKS:
        full = published.chunk  # the tokens per sequence of the longest pass, by the configuration
        for sequences, tokens in ((1, full(1)), (16, full(16)), (4, full(4)), (1, 2), (3, 7)):
            for cc in ((10, 0), (10, 3), (10, 7)):
                assert selected(cc, sequences, tokens, stack, key=KEY) == KEY, (stack, cc, sequences, tokens)
            assert selected((10, 0), sequences, tokens, stack) == GATES, "the default of a pass is the first row of the block, where that row serves"
            for cc in ((10, 3), (10, 7)):
                assert selected(cc, sequences, tokens, stack) == ENTRIES, "on a class the first row does not name: the row below it"
        for cc in ((8, 0), (9, 0), (10, 1), (10, 2), (12, 0), (12, 1)):
            assert selected(cc, 4, 256, stack) == CHAIN, "another GPU class, one the row does not name: the chain"
        assert selected((10, 0), 4, 256, stack, model=tiny) == CHAIN, "another head count: the chain"
        assert selected((10, 0), 4, 256, stack, key=CHAIN) == CHAIN, "an override of the block: the chain"
    assert selected((10, 0), 4, 256, "reference") == CHAIN
    for cc in ((12, 0), (10, 1)):
        with pytest.raises(NotImplementedError, match=rf"serves compute capability 10\.0 or 10\.3 or 10\.7; this device is {cc[0]}\.{cc[1]}"):
            selected(cc, 4, 256, "native", key=KEY)
    with pytest.raises(NotImplementedError, match="serves la_key_heads 16, la_value_heads 48, la_head_dim 128; this model has"):
        selected((10, 0), 4, 256, "native", key=KEY, model=tiny)
    # the README's table of a pass names the row where it serves a full pass, and the chain where it does not
    calls = published.calls_text()
    of_pass = dict(table=configs.PROMPT_PROVIDERS, titles=configs.PROMPT_BLOCK_TITLES, per="pass (64 layers)", tokens=64, tokens_of=published.tokens_of)
    served = configs.readme_table(calls, "native", (10, 0), **of_pass)  # ... which is the first row of the block: the table is the default's
    lines = {key: f"| linear-attention layer over the tokens of a pass | 48 | `{key}` | {providers.ENTRY_NAMES[key]} |" for key in (GATES, ENTRIES)}
    assert lines[GATES] in served
    below = served.replace(lines[GATES], lines[ENTRIES])  # the other two classes the rows name: that table with the block on its second row
    assert all(configs.readme_table(calls, "native", cc, **of_pass) == below for cc in ((10, 3), (10, 7))), "the first row names compute capability 10.0 alone"
    for stack, cc in (("native", (12, 0)), ("native", (10, 1)), ("reference", (10, 7))):
        assert f"| linear-attention layer over the tokens of a pass | 48 | `{CHAIN}` | " in configs.readme_table(calls, stack, cc, **of_pass)


# ---------------------------------------------------------------------- the call
def test_a_pass_is_one_call_of_the_operation_in_its_default_form():
    """A prompt of 70 tokens for two sequences through one pass of the tiny model (linear attention, attention, linear
    attention): each linear-attention layer calls the operation once, with every token of both sequences.  The
    operands are the operation's: queries and keys ``[rows, key heads, width]``, values ``[rows, value heads, width]``,
    the alpha logits as ``g`` and the beta logits as ``beta`` ``[rows, value heads]``, all bf16 and contiguous, rows
    sequence by sequence under ``cu_seqlens`` (int32, tokens per sequence); the layer's own pool, in place, at the slots
    of the sequences; the final state asked for; queries and keys normalised and the gates formed in the kernel, the
    decay from the layer's ``A_log`` and ``dt_bias``.  The default form: no ``plan_name`` and no ``batch_invariant`` is
    passed.  With the reference recurrence in the operation's place the pass leaves, byte for byte, what the same
    tokens leave as decode steps: the operands and the chains around the call are the reference chain's."""
    calls = []
    with _the_operation_is(_recurrence(calls)):
        decode, passes = _pair(2, 80)
        assert passes.pass_plans[passes.pass_chunk].rows[BLOCK].key == KEY and passes.plan.overridden == ()
        prompts = _prompts(2, 70)
        mine, theirs = passes.prefill(prompts), decode.prefill(prompts)
    assert len(calls) == 2, "one call a linear-attention layer"
    state = passes.state
    for call, layer in zip(calls, (0, 2)):
        assert (call["q"].shape, call["k"].shape, call["v"].shape) == ((140, 1, 8), (140, 1, 8), (140, 2, 8))
        assert (call["g"].shape, call["beta"].shape) == ((140, 2), (140, 2))
        assert all(call[name].dtype == torch.bfloat16 and call[name].is_contiguous() for name in ("q", "k", "v", "g", "beta"))
        assert call["cu_seqlens"].dtype == torch.int32 and call["cu_seqlens"].tolist() == [0, 70, 140]
        assert call["initial_state"] is state.layers[layer].state, "the layer's pool itself: updated in place"
        assert call["state_indices"].dtype == torch.int32 and call["state_indices"].tolist() == [1, 2]
        assert call["output_final_state"] is True and call["use_qk_l2norm_in_kernel"] is True and call["use_beta_sigmoid_in_kernel"] is True
        assert call["safe_gate"] is True and call["a_log"].shape == (2,) and call["dt_bias"].shape == (2,)
        assert "plan_name" not in call and "batch_invariant" not in call, "the default form"
        assert set(call) == {
            "q",
            "k",
            "v",
            "g",
            "beta",
            "cu_seqlens",
            "initial_state",
            "state_indices",
            "output_final_state",
            "use_qk_l2norm_in_kernel",
            "use_beta_sigmoid_in_kernel",
            "safe_gate",
            "a_log",
            "dt_bias",
        }, "nothing else that selects a launch"
    assert _same(mine, theirs) and state.position == decode.state.position == 70
    for layer in (0, 2):
        assert _same(state.layers[layer].state, decode.state.layers[layer].state), "the recurrent state, the null slot included"
        assert _same(state.layers[layer].conv_storage, decode.state.layers[layer].conv_storage), "the conv history"
    assert _same(state.hidden, decode.state.hidden)
    assert _same(passes.prompt_record.logits[0], decode.record.logits[69])


def test_a_prompt_in_several_parts_calls_the_operation_once_a_part_and_layer():
    """Sixteen sequences of 130 tokens in a session built for passes of 1,024 rows at most: two passes of 64 tokens and one
    of two, the smallest a pass has.  Every part is one call a layer, on the pool the part before left; what stands
    behind the prompt is what decode steps leave."""
    calls = []
    with _the_operation_is(_recurrence(calls)):
        decode, passes = _pair(16, 140, pass_rows=1024)
        prompts = _prompts(16, 130, seed=4)
        mine, theirs = passes.prefill(prompts), decode.prefill(prompts)
    assert [call["cu_seqlens"][1].item() for call in calls] == [64, 64, 64, 64, 2, 2]
    assert all(call["q"].shape[0] == 16 * call["cu_seqlens"][1].item() and call["state_indices"].tolist() == list(range(1, 17)) for call in calls)
    assert _same(mine, theirs) and all(_same(passes.state.layers[i].state, decode.state.layers[i].state) for i in (0, 2))


def test_the_one_form_field_of_the_row_is_the_operations_plan_name():
    """A row that names ``PLAN`` passes it as the operation's ``plan_name`` in every call, and nothing else; a row that
    names another field is a wrong table: a ``ValueError`` by the field, before the load."""
    from model_samples import Session, TextIO, census

    calls = []
    with _the_operation_is(_recurrence(calls), form=(("PLAN", "a_plan_of_the_operation"),)):
        decode, passes = _pair(2, 20)
        passes.prefill(_prompts(2, 9))
        table = census.table(passes.pass_plans[passes.pass_chunk])
    assert len(calls) == 2 and all(call["plan_name"] == "a_plan_of_the_operation" for call in calls) and "batch_invariant" not in calls[0]
    assert "[PLAN a_plan_of_the_operation]" in table, "the form is printed in the kernel table of the pass"
    model = _tiny_model()
    with _the_operation_is(_recurrence(), form=(("TILE", 64),)):
        session = Session(model, TextIO.synthetic(272), sequences=2, stack="reference", device="cpu", capacity=20, prefill=ROUTE, overrides={BLOCK: KEY})
        with pytest.raises(ValueError, match=rf"provider row {KEY.replace('+', '.')}: its form names TILE; this adapter passes PLAN to"):
            session.resolve()


# ---------------------------------------------------------------------- declines
def test_what_the_adapter_declines_and_how_the_operations_declines_are_named(monkeypatch):
    """Before the load: a pass of one token per sequence is no pass (a part of one is a decode step); an installation
    whose operation takes no state pool, or whose CuTe DSL is below the floor of the fused step, is a SKIP by name.  At
    its first use the operation plans its call: its typed decline -- an engine's ``NotImplementedError`` or the
    graph's own "not supported" -- is a SKIP in the operation's words where the installation lacks what the engine
    needs, or where the row names a plan and the operation takes the same operands without it; and an ERROR
    otherwise, a row that names a plan included: then the operands are this adapter's.  In a pass nothing skips: a
    decline there is a ``RuntimeError`` that names the operation."""
    import importlib.metadata as metadata

    from model_samples.blocks import DeviceFacts
    from model_samples.providers import fe
    from model_samples.qwen_dense import configs

    row = next(row for row in configs.PROMPT_PROVIDERS[BLOCK] if row.key == KEY)
    model = _tiny_model().pass_model()
    facts = DeviceFacts((10, 0), "a stated device", 148, 2**34, 2**34)

    def built(cls=fe.GatedDeltaNetPromptBlock, form=()):
        return cls(dataclasses.replace(row, form=tuple(form)), model, facts, {"device": "cpu", "reference_precision": "fp64"})

    block = built()
    assert block.entry.startswith("cudnn.linear_attention.gated_delta_net between ")
    with pytest.raises(NotImplementedError, match="serves a prompt pass of two tokens per sequence or more; a part of one is a decode step"):
        block.check_support(4, 1)
    monkeypatch.setattr(fe.GatedDeltaNetPromptBlock, "_operation", lambda self: None)
    with pytest.raises(NotImplementedError, match=r"whose cudnn.linear_attention.gated_delta_net takes a state pool \(state_indices\)"):
        block.check_support(4, 64)
    monkeypatch.undo()
    from cudnn.linear_attention.ops import gated_delta_net

    assert block._operation() is gated_delta_net, "the public operation of the installed package"
    installed = metadata.version
    monkeypatch.setattr(metadata, "version", lambda name: "4.7.9" if name == "nvidia-cutlass-dsl" else installed(name))
    with pytest.raises(NotImplementedError, match=r"needs nvidia-cutlass-dsl >= 4\.8\.0; this is 4\.7\.9$"):
        block.check_support(4, 64)
    monkeypatch.undo()
    assert cudnn.cudnnGraphNotSupportedError in block._declines() and NotImplementedError in block._declines()

    def declining(error):
        def operation(*operands, **named):
            raise error

        return operation

    for error in (NotImplementedError("no engine admits this call"), cudnn.cudnnGraphNotSupportedError("no plan of that name")):
        # the installation lacks what the engine needs: a SKIP in the operation's words
        with _the_operation_is(declining(error), unmet=True) as standing:
            with pytest.raises(NotImplementedError, match=f"cudnn.linear_attention.gated_delta_net declines this installation at its first use: {error}"):
                built(standing).first_use(2, 8)
        with _the_operation_is(declining(error)) as standing:
            # nothing the adapter can name: the operands are its own, an ERROR
            with pytest.raises(ValueError, match=f"declined the operands this adapter built for its first use: {error}"):
                built(standing).first_use(2, 8)
            # ... also for a row that names a plan: the operation declines the same operands in its default form too
            with pytest.raises(ValueError, match=f"declined the operands this adapter built for its first use: {error}"):
                built(standing, form=(("PLAN", "gone"),)).first_use(2, 8)
            # in a pass nothing skips
            with pytest.raises(RuntimeError, match=f"cudnn.linear_attention.gated_delta_net declined the operands of this pass: {error}"):
                built(standing)(*built(standing)._scratch(2, 8))
    # the row names a plan the operation does not offer, and the operation takes the operands in its default form: a SKIP
    # that names what the row passes
    served = _recurrence()

    def no_such_plan(*operands, **named):
        if "plan_name" in named:
            raise cudnn.cudnnGraphNotSupportedError(f"no {named['plan_name']} plan for this graph")
        return served(*operands, **named)

    with _the_operation_is(no_such_plan) as standing:
        with pytest.raises(NotImplementedError, match=r"declines what the row passes at its first use \(PLAN='gone'\): no gone plan for this graph"):
            built(standing, form=(("PLAN", "gone"),)).first_use(2, 8)
        built(standing).first_use(2, 8)  # the default row on the same installation: served
    # an error that is no decline is the operation's own, unchanged
    with _the_operation_is(declining(TypeError("q must be bf16"))) as standing:
        with pytest.raises(TypeError, match="q must be bf16"):
            built(standing).first_use(2, 8)
    # a plan on stated facts launches nothing: no first use without a device of the run
    with _the_operation_is(declining(AssertionError("called"))) as standing:
        standing(row, model, DeviceFacts((10, 0)), {"device": "cpu"}).first_use(2, 8)
        standing(row, model, facts, {}).first_use(2, 8)
    calls = []
    with _the_operation_is(_recurrence(calls)) as standing:
        built(standing).first_use(3, 5)
    assert len(calls) == 1 and calls[0]["q"].shape == (15, 1, 8) and calls[0]["cu_seqlens"].tolist() == [0, 5, 10, 15], "one call at the pass's shape"


# ---------------------------------------------------------------------- the band
DEFECTS = {
    # name -> (what the stand-in operation does to its result, what of the block's line says so)
    "rows of one sequence a twentieth off": (lambda rows, pool, slots: torch.cat([rows[:70] * 1.05, rows[70:]]), "rows in front of the gated norm: rms ratio "),
    "a row that is not finite": (lambda rows, pool, slots: rows.index_fill(0, torch.tensor([3]), float("nan")), "NON-FINITE VALUES"),
    "the state of one sequence a tenth off": (lambda rows, pool, slots: (pool[2].mul_(1.1), rows)[1], "state in the slots of the sequences: rms ratio "),
    "a write to the null slot": (lambda rows, pool, slots: (pool[0].add_(1.0), rows)[1], "every other slot WRITTEN"),
}


@pytest.mark.parametrize("defect", sorted(DEFECTS))
def test_a_defect_of_the_operation_fails_the_band_of_its_row(defect):
    """``gdn_prompt_op``: the rows the operation returns and the state it leaves in the slots of the call's sequences, each
    under the operation's own band against the reference chain from the same state; every value finite; every other
    slot of the pool untouched.  A stand-in with one defect fails the block's line -- and with it ``blocks of a pass``
    -- by what it did, while the seven lines of the held pass above it still pass byte for byte: the chain's result
    goes on behind every call."""
    from model_samples import tie_out

    spoil, said = DEFECTS[defect]
    with _the_operation_is(_recurrence(spoil=spoil)):
        decode, passes = _pair(2, 80)
        checks = tie_out.prompt_checks(passes, decode, _prompts(2, 70))
    verdicts = _verdicts(checks)
    assert not checks.ok and verdicts["blocks of a pass"] == "FAIL" and checks.judged == 7, checks.text()
    assert [verdicts[name] for name in ("parts", "position", *BYTE_LINES)] == ["PASS"] * 7, "the held pass is a pass of chains"
    judged = next(line for line in checks.lines if line.startswith(f"    {BLOCK} "))
    assert judged.endswith("[band: gdn_prompt_op]  FAIL") and said in judged, judged


def test_the_band_holds_a_distance_inside_it_and_judges_against_the_chains_slots():
    """A stand-in whose rows are a hundredth off is inside the band: its line passes and prints the ratio.  The band is a
    ratio at the worst call, and what is not a number is outside; a block whose twin keeps neither the rows nor the
    slots of its call cannot be judged in it."""
    from model_samples import tie_out

    with _the_operation_is(_recurrence(spoil=lambda rows, pool, slots: rows * 1.01)):
        decode, passes = _pair(2, 80)
        checks = tie_out.prompt_checks(passes, decode, _prompts(2, 70))
    judged = next(line for line in checks.lines if line.startswith(f"    {BLOCK} "))
    assert judged.endswith("[band: gdn_prompt_op]  PASS") and _verdicts(checks)["blocks of a pass"] == "PASS", checks.text()
    ratio = float(judged.split("rows in front of the gated norm: rms ratio ", 1)[1].split(" ", 1)[0])
    assert 5e-3 < ratio < 1.5e-2 and tie_out.GDN_OP_BAND == 2e-2, "the operation's own band for bf16 operands"
    assert "2e-2" in tie_out.BANDS["gdn_prompt_op"].replace("0.02", "2e-2") and "bitwise" in tie_out.BANDS["gdn_prompt_op"]
    stats = tie_out.BlockStats("gdn_prompt_op")
    with pytest.raises(ValueError, match="the block's twin keeps neither"):
        tie_out.BlockTap._judge(stats, (), (), [()], [()], 0, SimpleNamespace())
    # the ratio of the worst call stays: a later call that is exact does not clear it, and a NaN is outside for good
    rows, codes = torch.ones(4, 2, 8), torch.zeros(4, 16, dtype=torch.uint8)
    pool, conv = torch.ones(3, 2, 8, 8), torch.zeros(3, 3, 32)
    twin = SimpleNamespace(slot_ids=torch.tensor([1, 2], dtype=torch.int32), codes_of=lambda rows: codes)
    with pytest.raises(ValueError, match="the block's twin keeps neither"):  # a chain that cannot make the codes of handed rows
        tie_out.BlockTap._judge(stats, (rows, codes), (rows, codes), [(pool, conv)], [(pool, conv)], 0, SimpleNamespace(slot_ids=twin.slot_ids))
    tie_out.BlockTap._judge(stats, (rows * 1.5, codes), (rows, codes), [(pool, conv)], [(pool, conv)], 0, twin)
    assert not stats.ok and abs(stats.rows_rms - 0.5) < 1e-6
    tie_out.BlockTap._judge(stats, (rows, codes), (rows, codes), [(pool, conv)], [(pool, conv)], 0, twin)
    assert not stats.ok and abs(stats.rows_rms - 0.5) < 1e-6
    # one value head of one sequence wrong, one row wrong: the ratio of the call stays inside the band and the line still passes -- what
    # an average hides is printed beside it, with its place, and gates nothing
    stats = tie_out.BlockStats("gdn_prompt_op")
    many, many_codes = torch.ones(64, 2, 8), torch.zeros(64, 16, dtype=torch.uint8)
    one_cell = many.clone()
    one_cell[32:, 1] *= 1.03  # sequence 1, value head 1: every row of it
    one_cell[5] *= 1.08  # ... and row 5, of sequence 0
    wide = SimpleNamespace(slot_ids=twin.slot_ids, codes_of=lambda rows: many_codes)
    tie_out.BlockTap._judge(stats, (one_cell, many_codes), (many, many_codes), [(pool, conv)], [(pool, conv)], 3, wide)
    assert stats.ok and stats.rows_rms < tie_out.GDN_OP_BAND < stats.cell_rows_rms[0] < stats.row_rms[0], stats.line()
    assert abs(stats.cell_rows_rms[0] - 0.03) < 1e-6 and stats.cell_rows_rms[1] == "layer 3, sequence 1, value head 1"
    assert abs(stats.row_rms[0] - 0.08) < 1e-6 and stats.row_rms[1] == "layer 3, row 5" and stats.cell_state_rms[0] == 0.0
    assert "; the largest ratio of one (sequence, value head): rows 3.00e-02 (layer 3, sequence 1, value head 1), state 0.00e+00 (" in stats.line()
    assert stats.line().endswith("; of one row: 8.00e-02 (layer 3, row 5) (printed, not gated)")
    # the codes the block returns are the chain's of the block's own rows, byte for byte: one other byte is outside
    stats = tie_out.BlockStats("gdn_prompt_op")
    other = codes.clone()
    other[2, 7] = 1
    tie_out.BlockTap._judge(stats, (rows, other), (rows, codes), [(pool, conv)], [(pool, conv)], 0, twin)
    assert not stats.ok and stats.not_of_out == 1 and stats.rows_rms == 0.0
    assert "; the codes behind the gated norm NOT THE CHAIN'S OF THE BLOCK'S OWN ROWS in 1 bytes; " in stats.line()
    # ... and they are judged on the block's rows, not against the chain's own codes: rows inside the band give other codes, which pass
    stats = tie_out.BlockStats("gdn_prompt_op")
    tie_out.BlockTap._judge(
        stats, (rows * 1.01, other), (rows, codes), [(pool, conv)], [(pool, conv)], 0, SimpleNamespace(slot_ids=twin.slot_ids, codes_of=lambda r: other)
    )
    assert stats.ok and stats.not_of_out == 0 and stats.equal_bytes == codes.numel() - 1
    stats = tie_out.BlockStats("gdn_prompt_op")
    tie_out.BlockTap._judge(stats, (rows, codes), (rows, codes), [(pool, conv)], [(pool, conv + 1)], 0, twin)
    assert not stats.ok and "conv history DIFFERS" in stats.line()
    stats = tie_out.BlockStats("gdn_prompt_op")
    tie_out.BlockTap._judge(stats, (rows, codes), (rows, codes), [(pool * float("nan"), conv)], [(pool, conv)], 0, twin)
    assert not stats.ok and not stats.finite and math.isnan(stats.state_rms)


# ---------------------------------------------------------------------- the checks of a pass
def test_the_checks_of_a_pass_with_the_row():
    """``tie_out.prompt_checks`` on a session whose passes run the row.  The seven lines are of a held pass: the kernel row
    is called at every layer and judged from the chain's own state, the chain's result goes on, so every byte line
    is gated against decode steps of the reference stack and passes.  Three things follow them: ``blocks of a pass``
    with the block's line and the band's text; ``hand-over`` -- the same prompt as the run feeds it, the row's own
    result going on: the ids behind every part, the logits by the rule of a run's token line, the distance of the
    recurrent states, printed --; and no kernel line unless asked for.  With a part of one token the byte lines are
    gated by the plan of the session's decode step, never by the name of its stack: gated where that step runs
    reference chains, reported where it is on provider rows.  The same session under the name of the reference
    stack prints the same lines: the row is its plan's, and the hook is given by the plan."""
    from model_samples import tie_out

    calls = []
    with _the_operation_is(_recurrence(calls)):
        decode, passes = _pair(2, 140)
        prompts = _prompts(2, 128, seed=5)
        checks = tie_out.prompt_checks(passes, decode, prompts)
        assert len(calls) == 2 + 2, "the held pass and the pass as the run makes it: one call a layer each"
        verdicts = _verdicts(checks)
        assert checks.ok and checks.judged == 7 and (checks.kernels, checks.unobserved) == ("", ""), checks.text()
        assert list(verdicts) == ["parts", "position", *BYTE_LINES, "blocks of a pass", "hand-over"]
        assert set(verdicts.values()) == {"PASS"} and all("byte-identical    PASS" in _line(checks, name) for name in BYTE_LINES)
        assert _line(checks, "blocks of a pass") == (
            "  blocks of a pass  1 of 1 kernel row of the passes inside their bands against the fp64-accumulated reference chain, every call from the "
            "chain's own state (the lines above are of that held pass)    PASS"
        )
        judged = [line for line in checks.lines if line.startswith(f"    {BLOCK} ")]
        assert len(judged) == 1 and judged[0].split()[1:3] == ["2", "calls"] and judged[0].endswith("[band: gdn_prompt_op]  PASS")
        assert "rms ratio 0.00e+00 at the worst call; state in the slots of the sequences: rms ratio 0.00e+00" in judged[0]
        assert (
            "every other slot untouched; conv history equal; the codes behind the gated norm the chain's of the block's own rows, byte for byte; 100.000% of "
            "8-bit bytes equal to the chain's own codes (printed, not gated); the largest ratio of one (sequence, value head): rows 0.00e+00 (layer 0, "
            "sequence 0, value head 0), state 0.00e+00 (layer 0, sequence 0, value head 0); of one row: 0.00e+00 (layer 0, row 0) (printed, not gated)"
        ) in judged[0]
        assert f"    band gdn_prompt_op: {tie_out.BANDS['gdn_prompt_op']}" in checks.lines
        handed = _line(checks, "hand-over")
        assert "the ids behind 1 of 1 parts equal; " in handed and "recurrent states: rms ratio 0.00e+00 at the worst layer" in handed
        assert "printed and not gated: no band is declared for it (the state a kernel row leaves is judged in the band of its block, above)" in handed
        assert (passes.state.position, decode.state.position, passes.pass_tap) == (0, 0, None), "both sessions reset, the hook taken off"
        # a prompt in parts, the last of them a decode step of the session's own.  What gates the byte lines is the plan of that step and
        # not the name of the stack (``Session.step_kernels``): this session's step runs reference chains, so the lines stay gated
        in_two = [[prompt[:127] for prompt in prompts], [prompt[127:] for prompt in prompts]]
        mixed = tie_out.prompt_checks(passes, decode, in_two)
        verdicts = _verdicts(mixed)
        assert passes.stack == "fe-cublas" and passes.step_kernels() == []
        assert mixed.ok and mixed.judged == 7 and [verdicts[name] for name in BYTE_LINES] == ["PASS"] * 5, mixed.text()
        assert verdicts["blocks of a pass"] == "PASS" and "the ids behind 2 of 2 parts equal; " in _line(mixed, "hand-over")
        # ... and with that decode step on provider rows the byte lines are reported, the row still judged
        steps, on_rows = _pair(2, 140, kernels=True)
        assert len(on_rows.step_kernels()) == 6 and steps.step_kernels() == []
        mixed = tie_out.prompt_checks(on_rows, steps, in_two)
        verdicts = _verdicts(mixed)
        assert mixed.ok and mixed.judged == 2 and [verdicts[name] for name in BYTE_LINES] == ["REPORTED"] * 5, mixed.text()
        assert all("(not gated: a part of one token is a decode step on kernels)" in _line(mixed, name) for name in BYTE_LINES)
        assert verdicts["blocks of a pass"] == "PASS" and "the ids behind 2 of 2 parts equal; " in _line(mixed, "hand-over")
        # ... while a prompt of that session that goes through passes alone is gated: all seven lines, the row judged beside them
        whole = tie_out.prompt_checks(on_rows, steps, prompts)
        assert whole.ok and whole.judged == 7 and set(_verdicts(whole).values()) == {"PASS"}, whole.text()
        # the same session under the name of the reference stack: the row is still its plan's, so the pass is held and the row judged
        passes.stack = "reference"
        named = tie_out.prompt_checks(passes, decode, prompts)
        assert named.ok and named.text() == checks.text(), named.text()


def test_the_hook_of_a_held_pass_is_given_by_the_plan_and_not_by_the_name_of_the_stack():
    """Which pass is fed under the hook is read from its plan -- the row that serves each block call -- and never from the
    name of the session's stack.  A session whose passes run the row prints the same lines under the name of a
    provider stack and under the name ``reference``: with one row a sixty-fourth larger, inside the band, both pass
    with the row judged.  (Without the hook such a pass is held to decode steps on the row's own results, and a
    distance inside the band fails the byte lines.)"""
    from model_samples import tie_out

    def inside(rows, pool, slots):  # the first row of every call a sixty-fourth larger: far inside the band of a call
        rows = rows.clone()
        rows[0] = rows[0] * (1.0 + 1.0 / 64.0)
        return rows

    texts = {}
    for name in ("fe-cublas", "reference"):
        with _the_operation_is(_recurrence(spoil=inside)):
            decode, passes = _pair(2, 80, stack=name)
            checks = tie_out.prompt_checks(passes, decode, _prompts(2, 70))
        verdicts = _verdicts(checks)
        assert passes.stack == name and checks.ok and checks.judged == 7, checks.text()
        assert list(verdicts) == ["parts", "position", *BYTE_LINES, "blocks of a pass", "hand-over"] and set(verdicts.values()) == {"PASS"}
        judged = next(line for line in checks.lines if line.startswith(f"    {BLOCK} "))
        ratio = float(judged.split("rows in front of the gated norm: rms ratio ", 1)[1].split(" ", 1)[0])
        assert 0.0 < ratio < tie_out.GDN_OP_BAND and judged.endswith("[band: gdn_prompt_op]  PASS"), judged
        texts[name] = checks.text()
    assert texts["fe-cublas"] == texts["reference"]


def test_the_checks_of_a_run_judge_the_row_whatever_the_stack_is_called():
    """The passes a run's checks feed again run under the hook by their plan too: a row that writes the null slot of the pool
    fails the block's line, and the run, under the name of a provider stack and under the name ``reference``.  (Without
    the hook nothing judges the row there: both sides of the run's checks feed the same passes.)"""
    from model_samples import tie_out

    def run(name, spoil=None, steps=4, tokens=70):
        with _the_operation_is(_recurrence(spoil=spoil)):
            _, session = _pair(2, tokens + steps + 2, stack=name)
            ids = session.prefill(_prompts(2, tokens))
            for _ in range(steps):
                ids = session.step(ids)
            return tie_out.run_checks(session, prompt_tokens=tokens)

    null_slot = DEFECTS["a write to the null slot"][0]
    for name in ("fe-cublas", "reference"):
        exact, wrong = run(name), run(name, null_slot)
        assert exact.ok and sum(line.startswith(f"    {BLOCK} ") and line.endswith("[band: gdn_prompt_op]  PASS") for line in exact.lines) == 1, exact.text()
        failed = [line for line in wrong.lines if line.startswith(f"    {BLOCK} ") and line.endswith("[band: gdn_prompt_op]  FAIL")]
        assert not wrong.ok and len(failed) == 1 and "every other slot WRITTEN" in failed[0], wrong.text()


BLOCK_DEFECTS = {
    # name -> a defect of the block behind the operation (``_the_operation_is``): the operation itself is exact
    "the gate rows one row late": dict(gate=lambda z: torch.roll(z, 1, 0)),
    "one row of codes another row's": dict(codes=lambda codes: codes.index_copy_(0, torch.tensor([3]), codes[4:5].clone())),
}


@pytest.mark.parametrize("defect", sorted(BLOCK_DEFECTS))
def test_a_block_that_returns_other_codes_than_the_chains_of_its_rows_fails_its_line(defect):
    """What the block RETURNS is the codes behind its gated norm.  With an exact operation the rows and the state are the
    chain's -- both ratios zero -- and a block whose gated norm reads the gate rows one row late, or which returns one
    row of another row's codes, still fails its line: the codes are held byte for byte to the chain's of the block's
    own rows.  In ``prompt_checks`` the seven lines of the held pass still pass; in the checks of a run the same
    defect fails the ``blocks`` line of the passes fed again."""
    from model_samples import tie_out

    with _the_operation_is(_recurrence(), **BLOCK_DEFECTS[defect]):
        decode, passes = _pair(2, 80)
        checks = tie_out.prompt_checks(passes, decode, _prompts(2, 70))
        ids = passes.prefill(_prompts(2, 70))
        for _ in range(4):
            ids = passes.step(ids)
        own = tie_out.run_checks(passes, prompt_tokens=70)
    verdicts = _verdicts(checks)
    assert not checks.ok and verdicts["blocks of a pass"] == "FAIL" and checks.judged == 7, checks.text()
    assert [verdicts[name] for name in ("parts", "position", *BYTE_LINES)] == ["PASS"] * 7, "the held pass is a pass of chains"
    for lines in (checks.lines, own.lines):
        judged = next(line for line in lines if line.startswith(f"    {BLOCK} "))
        assert (
            judged.endswith("[band: gdn_prompt_op]  FAIL") and "; the codes behind the gated norm NOT THE CHAIN'S OF THE BLOCK'S OWN ROWS in " in judged
        ), judged
        assert "rows in front of the gated norm: rms ratio 0.00e+00 at the worst call; state in the slots of the sequences: rms ratio 0.00e+00" in judged
    of_passes = [line for line in own.lines if line.startswith("  blocks  ") and "the prompt's passes: " in line]
    assert not own.ok and len(of_passes) == 1 and of_passes[0].endswith("    FAIL"), own.text()


def test_the_hand_over_line_is_the_pass_as_the_run_makes_it():
    """The hand-over line is another feed of the same prompt: the row's own results go on, where the held pass goes on with
    the chain's.  A stand-in that is exact in the held pass -- its first call a layer -- and returns the last row
    negated and scaled when the run feeds the prompt fails ``hand-over`` alone, by the logits behind the prompt:
    ``blocks of a pass`` and the seven byte lines pass, and the checks fail.  The same defect in every call fails
    both lines: the band of the block sees it first."""
    from model_samples import tie_out

    def spoiled(rows):  # the rows of the last token of the last sequence, negated and scaled: far outside every band
        rows = rows.clone()
        rows[-1] = -4.0 * rows[-1]
        return rows

    def as_the_run_feeds_it(held_calls):
        seen = []

        def spoil(rows, pool, slots):
            seen.append(len(seen))
            return rows if len(seen) <= held_calls else spoiled(rows)

        return spoil

    def lines(spoil):
        with _the_operation_is(_recurrence(spoil=spoil)):
            decode, passes = _pair(2, 80)
            checks = tie_out.prompt_checks(passes, decode, _prompts(2, 70))
        verdicts = _verdicts(checks)
        assert not checks.ok and [verdicts[name] for name in ("parts", "position", *BYTE_LINES)] == ["PASS"] * 7, checks.text()
        return verdicts, _line(checks, "hand-over")

    # the held pass of the tiny model makes two calls of the operation, one a linear-attention layer: exact; the run's feed is not
    verdicts, handed = lines(as_the_run_feeds_it(2))
    assert (verdicts["blocks of a pass"], verdicts["hand-over"]) == ("PASS", "FAIL"), handed
    distance = float(handed.split("largest logit distance ", 1)[1].split(" = ", 1)[1].split(" bf16 units", 1)[0])
    assert distance > tie_out.LOGITS_FACTOR * 4.0, f"the logits behind the prompt are outside the family's band of 4 units: {handed}"
    # the same defect in every call: both lines
    verdicts, handed = lines(lambda rows, pool, slots: spoiled(rows))
    assert (verdicts["blocks of a pass"], verdicts["hand-over"]) == ("FAIL", "FAIL"), handed


def test_a_pass_with_the_row_is_held_at_two_sizes():
    """``tie_out.pass_size_checks`` on two sessions whose passes run the row, built for passes of 256 and of 64 rows: the form
    in which the largest pass is held.  Both sides are fed under the hook with the chain's results going on, so the
    seven lines are of held passes and stay gated byte for byte, and the row is called, and judged, at every layer
    of every pass of both sizes: ``blocks of a pass`` has a line per side with the block's line under it, and
    the band's text once.  ``hand-over`` is the larger pass once more as the run feeds it, against the smaller
    passes as they are held.  A row that is wrong above 64 rows a call -- in the larger pass alone -- fails the
    larger side's block line and no byte line; a row that is wrong only when the run feeds the prompt fails
    ``hand-over`` alone."""
    from model_samples import tie_out

    def sides(checks):
        return [line for line in checks.lines if line.startswith("  blocks of a pass  ")], [line for line in checks.lines if line.startswith(f"    {BLOCK} ")]

    calls, prompts = [], _prompts(1, 200)
    with _the_operation_is(_recurrence(calls)):
        _, larger, smaller = _two_sizes(1, 210, 256, 64)
        checks = tie_out.pass_size_checks(larger, smaller, prompts)
        assert checks.lines[0].endswith("fed as 200 tokens against 3 x 64 + 8 tokens; 3 layers)"), checks.lines[0]
        assert len(calls) == 2 + 4 * 2 + 2, "one call a layer and pass: the held pass of 200 tokens, four held smaller passes, the pass as the run makes it"
        verdicts = _verdicts(checks)
        assert checks.ok and checks.judged == 7 and set(verdicts.values()) == {"PASS"}, checks.text()
        assert list(verdicts) == ["parts", "position", *BYTE_LINES, "blocks of a pass", "hand-over"]
        assert all("byte-identical    PASS" in _line(checks, name) for name in BYTE_LINES), checks.text()
        of_sides, judged = sides(checks)
        assert [line.split(" inside their bands ")[0] for line in of_sides] == [
            "  blocks of a pass  1 of 1 kernel row of the passes of up to 256 tokens per sequence",
            "  blocks of a pass  1 of 1 kernel row of the passes of up to 64 tokens per sequence",
        ], checks.text()
        assert all(line.endswith("every call from the chain's own state (the lines above are of those held passes)    PASS") for line in of_sides)
        assert [line.split()[1:3] for line in judged] == [["2", "calls"], ["8", "calls"]] and all(
            line.endswith("[band: gdn_prompt_op]  PASS") for line in judged
        )
        assert checks.lines.count(f"    band gdn_prompt_op: {tie_out.BANDS['gdn_prompt_op']}") == 1
        handed = _line(checks, "hand-over")
        assert "against the smaller passes as they are held above: the ids behind 1 of 1 part ends both sides share equal; " in handed, handed
        assert handed.endswith("; attention caches: every row behind the prompt byte-identical to the smaller passes'    PASS"), handed
        assert (larger.state.position, smaller.state.position, larger.pass_tap, smaller.pass_tap) == (0, 0, None, None), "both reset, the hooks taken off"

    # wrong above 64 rows a call: the larger pass alone, in the held feed and in the run's
    def above_a_page(rows, pool, slots):
        return rows * 1.05 if rows.shape[0] > 64 else rows

    with _the_operation_is(_recurrence(spoil=above_a_page)):
        _, larger, smaller = _two_sizes(1, 210, 256, 64)
        wrong = tie_out.pass_size_checks(larger, smaller, prompts)
        verdicts = _verdicts(wrong)
        assert not wrong.ok and wrong.judged == 7 and [verdicts[name] for name in ("parts", "position", *BYTE_LINES)] == ["PASS"] * 7, wrong.text()
        of_sides, judged = sides(wrong)
        assert [line.rsplit("    ", 1)[-1] for line in of_sides] == ["FAIL", "PASS"], wrong.text()
        assert judged[0].endswith("[band: gdn_prompt_op]  FAIL") and judged[1].endswith("[band: gdn_prompt_op]  PASS"), wrong.text()

    # exact in every held pass -- two calls of the larger side, eight of the smaller -- and wrong when the run feeds the prompt
    seen = []

    def as_the_run_feeds_it(rows, pool, slots):
        seen.append(rows.shape[0])
        if len(seen) <= 2 + 4 * 2:
            return rows
        rows = rows.clone()
        rows[-1] = -4.0 * rows[-1]
        return rows

    with _the_operation_is(_recurrence(spoil=as_the_run_feeds_it)):
        _, larger, smaller = _two_sizes(1, 210, 256, 64)
        wrong = tie_out.pass_size_checks(larger, smaller, prompts)
        verdicts = _verdicts(wrong)
        assert not wrong.ok and [name for name, verdict in verdicts.items() if verdict == "FAIL"] == ["hand-over"], wrong.text()
        assert [line.rsplit("    ", 1)[-1] for line in sides(wrong)[0]] == ["PASS", "PASS"], wrong.text()


def test_the_pass_check_of_a_run_holds_the_row():
    """``tie_out.pass_checks``, the check a run on the route makes for its own verdict, on a session whose passes run the row:
    under its first line the seven lines of a held pass, all gated, then ``blocks of a pass`` and ``hand-over``.  A
    row that writes the null slot of the pool fails the block's line and the check, which is the run's verdict."""
    from model_samples import tie_out

    with _the_operation_is(_recurrence()):
        _, passes = _pair(2, 80)
        checks = tie_out.pass_checks(passes, _prompts(2, 70))
        assert checks.lines[0] == "pass check (the whole prompt of 70 tokens; the passes of stack fe-cublas against decode steps of the reference stack)"
        verdicts = _verdicts(checks)
        assert checks.ok and checks.judged == 7 and set(verdicts.values()) == {"PASS"}, checks.text()
        assert list(verdicts) == ["parts", "position", *BYTE_LINES, "blocks of a pass", "hand-over"]
    with _the_operation_is(_recurrence(spoil=DEFECTS["a write to the null slot"][0])):
        _, passes = _pair(2, 80)
        wrong = tie_out.pass_checks(passes, _prompts(2, 70))
        verdicts = _verdicts(wrong)
        assert not wrong.ok and verdicts["blocks of a pass"] == "FAIL" and [verdicts[name] for name in BYTE_LINES] == ["PASS"] * 5, wrong.text()
        assert any(line.startswith(f"    {BLOCK} ") and "every other slot WRITTEN" in line for line in wrong.lines), wrong.text()


def test_a_row_written_behind_the_prompt_when_the_run_feeds_it_fails_the_hand_over_line(monkeypatch):
    """The hand-over line holds the attention caches behind the prompt too.  The held pass and the feed of the hand-over line
    are two feeds of one prompt, and the seven lines read the first alone.  A pass that writes a key and a value row
    behind the prompt only when the run feeds it -- no hook on the session -- passes the seven lines and ``blocks of a
    pass`` and fails ``hand-over``, which names the layer, and the checks: at the first position behind the prompt
    and at the last one the cache holds.  Without the write the line says that every row behind the prompt is the
    decode steps'."""
    from model_samples import tie_out
    from model_samples.qwen_dense import QwenDense

    prompt_pass = QwenDense.prompt_pass

    def writes_at(position):
        def wrong(self, call, weights, state, ids, tokens):
            out = prompt_pass(self, call, weights, state, ids, tokens)
            if passes.pass_tap is None:  # the feed of the hand-over line: the prompt as the run feeds it
                row = torch.full((2, 2, 8), 0.5, dtype=torch.bfloat16)  # one key row and one value row of every sequence
                passes.state.layers[1].write(position, row, row)
            return out

        return wrong

    with _the_operation_is(_recurrence()):
        decode, passes = _pair(2, 80)
        prompts = _prompts(2, 70)
        for position in (70, 79):
            monkeypatch.setattr(QwenDense, "prompt_pass", writes_at(position))
            made = tie_out.prompt_checks(passes, decode, prompts)
            monkeypatch.setattr(QwenDense, "prompt_pass", prompt_pass)
            assert not made.ok and [name for name, verdict in _verdicts(made).items() if verdict == "FAIL"] == ["hand-over"], (position, made.text())
            assert "; attention caches: WRITTEN behind the prompt at layer 1 (a row behind the prompt)" in _line(made, "hand-over"), (position, made.text())
        clean = tie_out.prompt_checks(passes, decode, prompts)
        assert clean.ok and set(_verdicts(clean).values()) == {"PASS"}, clean.text()
        assert _line(clean, "hand-over").endswith("; attention caches: every row behind the prompt byte-identical to the decode steps'    PASS"), clean.text()


def _handed_over(layers, spoil=None, prompt_pass=None):
    """The checks of one prompt of 24 tokens in one pass, one sequence, on the tiny widths with ``layers`` layers.  ``spoil``
    changes what the stand-in of the operation returns; ``prompt_pass(passes)`` gives what replaces the family's pass
    while the checks run.  -> ``(the checks, the hand-over line, the names of the lines that fail)``."""
    from model_samples import tie_out
    from model_samples.qwen_dense import QwenDense

    own = QwenDense.prompt_pass
    with _the_operation_is(_recurrence(spoil=spoil)):
        decode, passes = _pair(1, 32, layers=layers)
        if prompt_pass is not None:
            QwenDense.prompt_pass = prompt_pass(passes)
        try:
            checks = tie_out.prompt_checks(passes, decode, _prompts(1, 24))
        finally:
            QwenDense.prompt_pass = own
    return checks, _line(checks, "hand-over"), [name for name, verdict in _verdicts(checks).items() if verdict == "FAIL"]


def _units(line):
    """The logits distance a line of the token check prints, in bf16 units."""
    return float(line.split("largest logit distance ", 1)[1].split(" = ", 1)[1].split(" bf16 units", 1)[0])


@pytest.mark.parametrize("layers", [4, 8, 9])
def test_the_hand_over_line_holds_the_band_up_to_the_validated_depth_and_reports_the_distance_above(layers):
    """The band of the logits behind the prompt is a gate as deep as it is validated (``configs.LOGITS_BAND_VALIDATED_LAYERS``).
    A stand-in that is exact in the held pass -- one call a linear-attention layer -- and returns the last row negated
    and scaled when the run feeds the prompt puts those logits many units from the decode steps' and leaves the greedy
    token what it was.  Up to the validated depth ``hand-over`` fails on that distance, alone, and so do the checks;
    with one layer more the line prints the distance beside the band as REPORTED -- never PASS -- and the checks hold.
    A pass that returns another token than the decode steps' fails the line and the checks at every depth, with
    logits that are the decode steps' bytes."""
    from model_samples.qwen_dense import Geometry, QwenDense, configs

    depth = configs.LOGITS_BAND_VALIDATED_LAYERS
    gated = layers <= depth
    reason = "" if gated else f"; a gate up to {depth} layers: at {layers} layers the distance is reported and the greedy tokens stay gated"
    held_calls = Geometry().layer_kinds[-layers:].count(LA)

    def as_the_run_feeds_it():
        seen = []

        def spoil(rows, pool, slots):
            seen.append(len(seen))
            if len(seen) > held_calls:  # the feed of the hand-over line
                rows = rows.clone()
                rows[-1] = -4.0 * rows[-1]
            return rows

        return spoil

    def another_token(passes):
        prompt_pass = QwenDense.prompt_pass

        def wrong(self, call, weights, state, ids, tokens):
            next_ids, logits = prompt_pass(self, call, weights, state, ids, tokens)
            if passes.pass_tap is None:  # the feed of the hand-over line: the prompt as the run feeds it
                next_ids = (next_ids + 1) % 272
            return next_ids, logits

        return wrong

    equal = "the ids behind 1 of 1 parts equal; 1 of 1 decidable greedy tokens equal to the reference; 0 near-ties"
    clean, line, failing = _handed_over(layers)
    assert clean.ok and not failing and equal in line and "largest logit distance 0 = 0.00 bf16 units" in line, clean.text()
    assert f"declared{reason}]; recurrent states: " in line and line.endswith("    PASS" if gated else "    REPORTED"), line

    far, line, failing = _handed_over(layers, spoil=as_the_run_feeds_it())
    assert equal in line and _units(line) > 2 * configs.LOGITS_BAND_UNITS, f"far outside the band of 4 units, the token the decode steps': {line}"
    assert f"declared{reason}]; recurrent states: " in line, line
    if gated:
        assert not far.ok and failing == ["hand-over"], far.text()
    else:
        assert far.ok and not failing and line.endswith("    REPORTED") and "PASS" not in line, far.text()

    wrong, line, failing = _handed_over(layers, prompt_pass=another_token)
    assert not wrong.ok and failing == ["hand-over"], wrong.text()
    assert "the ids behind 0 of 1 parts equal; 0 of 1 decidable greedy tokens equal to the reference; 0 near-ties" in line, line
    assert "largest logit distance 0 = 0.00 bf16 units" in line and f"declared{reason}]; recurrent states: " in line, line


def test_what_the_hand_over_line_gates_above_the_validated_depth():
    """Above the validated depth the distance of the logits is the one thing ``hand-over`` no longer holds.  A logit that is
    not finite and a cache row written behind the prompt fail the line and the checks there as they do below it."""
    from model_samples.qwen_dense import Geometry, QwenDense, configs

    layers = configs.LOGITS_BAND_VALIDATED_LAYERS + 1
    attention = Geometry().layer_kinds[-layers:].index(FA)

    def changed(change):
        def of(passes):
            prompt_pass = QwenDense.prompt_pass

            def wrong(self, call, weights, state, ids, tokens):
                next_ids, logits = prompt_pass(self, call, weights, state, ids, tokens)
                return (next_ids, change(passes, logits)) if passes.pass_tap is None else (next_ids, logits)

            return wrong

        return of

    def not_finite(passes, logits):
        logits = logits.clone()
        logits[-1, 3] = float("nan")
        return logits

    def written(passes, logits):
        row = torch.full((1, 2, 8), 0.5, dtype=torch.bfloat16)  # one key row and one value row behind the prompt
        passes.state.layers[attention].write(24, row, row)
        return logits

    checks, line, failing = _handed_over(layers, prompt_pass=changed(not_finite))
    assert not checks.ok and failing == ["hand-over"] and "; NON-FINITE LOGITS; recurrent states: " in line, checks.text()
    checks, line, failing = _handed_over(layers, prompt_pass=changed(written))
    assert not checks.ok and failing == ["hand-over"], checks.text()
    assert f"; attention caches: WRITTEN behind the prompt at layer {attention} (a row behind the prompt)" in line, line
    assert "1 of 1 decidable greedy tokens equal to the reference" in line and "largest logit distance 0 = 0.00 bf16 units" in line, line


def test_a_recurrent_state_that_is_not_finite_fails_the_hand_over_line_above_the_validated_depth():
    """Finite recurrent states are a gate of ``hand-over`` that stands on no band.  A pass that leaves one value that is not
    finite in the state of a linear-attention layer when the run feeds the prompt fails the line and the checks with one
    layer more than the logits band is validated at (``configs.LOGITS_BAND_VALIDATED_LAYERS``), as it does at that
    depth -- where the id and the logits behind the prompt are the decode steps' and no cache row is written.  The
    value is planted in the first linear-attention layer and in the last one, each alone: the gate reads the state of
    every such layer."""
    from model_samples.qwen_dense import Geometry, QwenDense, configs

    depth = configs.LOGITS_BAND_VALIDATED_LAYERS

    def not_finite(layer):
        def of(passes):
            prompt_pass = QwenDense.prompt_pass

            def wrong(self, call, weights, state, ids, tokens):
                out = prompt_pass(self, call, weights, state, ids, tokens)
                if passes.pass_tap is None:  # the feed of the hand-over line: the prompt as the run feeds it
                    slots = state.slot_ids.long()
                    rows = state.layers[layer].state[slots]
                    rows.flatten(1)[0, 0] = float("nan")  # one value of the sequence's state
                    state.layers[layer].state[slots] = rows
                return out

            return wrong

        return of

    for layers in (depth, depth + 1):
        recurrent = [index for index, kind in enumerate(Geometry().layer_kinds[-layers:]) if kind == LA]
        assert len(recurrent) > 1, f"{layers} layers: the first and the last linear-attention layer are one layer"
        for layer in (recurrent[0], recurrent[-1]):
            checks, line, failing = _handed_over(layers, prompt_pass=not_finite(layer))
            assert not checks.ok and failing == ["hand-over"] and line.endswith("    FAIL"), f"{layers} layers, the state of layer {layer}:\n{checks.text()}"
            assert "; NON-FINITE STATE; attention caches: every row behind the prompt byte-identical to the decode steps'" in line, line
            assert "the ids behind 1 of 1 parts equal; 1 of 1 decidable greedy tokens equal to the reference; 0 near-ties" in line, line
            assert "largest logit distance 0 = 0.00 bf16 units" in line, line


def test_the_checks_of_a_run_judge_the_row_in_the_passes_they_feed_again():
    """``tie_out.run_checks`` on a run whose passes run the row: the passes it feeds again run under the hook with the
    row's own result going on, and the row is judged at every call, on ``blocks`` lines of the passes behind those
    of the steps; with several sequences a line says that one sequence alone is not run.  A defect of the operation
    fails that line and the run.  A run whose passes are chains prints none of it."""
    from model_samples import tie_out

    def run(operation, sequences=2, tokens=70, steps=4):
        with _the_operation_is(operation):
            _, session = _pair(sequences, tokens + steps + 2)
            ids = session.prefill(_prompts(sequences, tokens))
            for _ in range(steps):
                ids = session.step(ids)
            return tie_out.run_checks(session, prompt_tokens=tokens), session

    checks, session = run(_recurrence())
    assert checks.ok and checks.judged == 1, checks.text()
    of_passes = [line for line in checks.lines if line.startswith("  blocks  ") and "the prompt's passes: " in line]
    assert of_passes == [
        "  blocks            the prompt's passes: 1 of 1 provider blocks inside their bands against the fp64-accumulated reference, teacher-forced    PASS"
    ]
    assert sum(line.startswith(f"    {BLOCK} ") and line.endswith("[band: gdn_prompt_op]  PASS") for line in checks.lines) == 1
    assert f"    band gdn_prompt_op: {tie_out.BANDS['gdn_prompt_op']}" in checks.lines
    assert f"    the prompt's passes: one sequence alone is not run ({BLOCK}: its row names no class on which it is batch-invariant)" in checks.lines
    assert f"    {tie_out.PASSES_NOT_HELD}" in checks.lines and session.pass_tap is None and session.state.position == 0
    wrong, _ = run(_recurrence(spoil=DEFECTS["the state of one sequence a tenth off"][0]))
    assert not wrong.ok and any(line.startswith(f"    {BLOCK} ") and line.endswith("[band: gdn_prompt_op]  FAIL") for line in wrong.lines), wrong.text()
    assert _verdicts(wrong)["replay"] == "PASS", "the run is what it was: the row alone fails"
    # the same run on chains: as before
    with _the_operation_is(_recurrence()):
        _, session = _pair(2, 80)
        session.overrides.clear()
    from model_samples import Session, TextIO

    model = _tiny_model()
    plain = Session(model, TextIO.synthetic(272), sequences=2, stack="reference", device="cpu", capacity=80, prefill=ROUTE)
    plain.load()
    ids = plain.prefill(_prompts(2, 70))
    for _ in range(4):
        ids = plain.step(ids)
    plain.stack = "fe-cublas"
    checks = tie_out.run_checks(plain, prompt_tokens=70)
    assert checks.ok and not any("the prompt's passes: " in line and line.startswith("  blocks  ") for line in checks.lines), checks.text()


def _no_call_of_a_pass_reaches_the_hook(session):
    """The session's call of a block of a pass makes the call as it does and hands none to the hook of a checked pass: a feed
    whose kernel rows are called, and judged nowhere."""
    call = session._pass_call

    def unhooked(name, layer, *operands):
        hook, session.pass_tap = session.pass_tap, None
        try:
            return call(name, layer, *operands)
        finally:
            session.pass_tap = hook

    session._pass_call = unhooked


def test_a_kernel_row_of_a_pass_of_which_no_call_was_judged_fails_the_check_that_fed_the_pass():
    """A check that feeds the passes of a session under its hook owes a judged call to every block a pass calls on a kernel
    row of its plan; what the plans serve and what the hook judged are read apart.  A feed whose calls never reach
    the hook has no row judged and prints no line of one: each of the three checks -- of a run, of a pass, of a pass
    at two sizes -- fails on a line that names the block, and on no other.  At two sizes it is the line of the side
    whose calls did not reach the hook; the other side's holds.  A model whose passes call no attention layer owes
    nothing for the row its plan keeps for one."""
    from model_samples import tie_out

    owed = f"no call of {BLOCK} was judged against its twin, and the plan of a pass serves it on a kernel row    FAIL"

    def failing(checks):
        return [line for line in checks.lines if line.endswith("    FAIL")]

    with _the_operation_is(_recurrence()):
        _, session = _pair(2, 76)
        ids = session.prefill(_prompts(2, 70))
        for _ in range(4):
            ids = session.step(ids)
        _no_call_of_a_pass_reaches_the_hook(session)
        run = tie_out.run_checks(session, prompt_tokens=70)
        assert not run.ok and run.judged == 0 and failing(run) == [f"  blocks            the prompt's passes: {owed}"], run.text()

        _, passes = _pair(2, 80)
        _no_call_of_a_pass_reaches_the_hook(passes)
        held = tie_out.pass_checks(passes, _prompts(2, 70))
        assert not held.ok and failing(held) == [f"  blocks of a pass  {owed}"], held.text()
        assert list(_verdicts(held)) == ["parts", "position", *BYTE_LINES, "blocks of a pass"], held.text()

        _, larger, smaller = _two_sizes(1, 210, 256, 64)
        _no_call_of_a_pass_reaches_the_hook(larger)
        sized = tie_out.pass_size_checks(larger, smaller, _prompts(1, 200))
        assert not sized.ok and failing(sized) == [f"  blocks of a pass  the passes of up to 256 tokens per sequence: {owed}"], sized.text()
        of_sides = [line for line in sized.lines if line.startswith("  blocks of a pass  ")]
        of_smaller = "  blocks of a pass  1 of 1 kernel row of the passes of up to 64 tokens per sequence"
        assert len(of_sides) == 2 and of_sides[1].startswith(of_smaller), sized.text()

        # attention layers alone: the plan of a pass keeps the row for a block that no pass of this model calls, and owes nothing for it
        from model_samples import Session, TextIO, loop

        common = dict(sequences=2, stack="reference", device="cpu", capacity=80)
        alone = Session(_tiny_model((FA, FA)), TextIO.synthetic(272), prefill=ROUTE, overrides={BLOCK: KEY}, **common)
        alone.load()
        assert loop.off_reference(alone.pass_plan(70)) == [BLOCK] and BLOCK not in {block for block, _ in alone.pass_model.wiring()}
        checks = tie_out.pass_checks(alone, _prompts(2, 70))
        assert checks.ok and list(_verdicts(checks)) == ["parts", "position", *BYTE_LINES], checks.text()


def test_a_kernel_row_of_the_smaller_passes_of_which_no_call_was_judged_fails_the_line_of_its_side():
    """The comparison of a prompt's passes at two sizes owes a judged call to the kernel rows of both sides, each by the
    plans of its own passes.  Where the calls of the smaller passes never reach the hook, the comparison fails on the
    line of that side, by the block's name and the size of its passes, and on no other; the line of the larger passes
    holds."""
    from model_samples import tie_out

    owed = f"no call of {BLOCK} was judged against its twin, and the plan of a pass serves it on a kernel row    FAIL"
    with _the_operation_is(_recurrence()):
        _, larger, smaller = _two_sizes(1, 210, 256, 64)
        _no_call_of_a_pass_reaches_the_hook(smaller)
        sized = tie_out.pass_size_checks(larger, smaller, _prompts(1, 200))
    failing = [line for line in sized.lines if line.endswith("    FAIL")]
    assert not sized.ok and failing == [f"  blocks of a pass  the passes of up to 64 tokens per sequence: {owed}"], sized.text()
    of_sides = [line for line in sized.lines if line.startswith("  blocks of a pass  ")]
    of_larger = "  blocks of a pass  1 of 1 kernel row of the passes of up to 256 tokens per sequence"
    assert len(of_sides) == 2 and of_sides[1].startswith(of_larger) and of_sides[1].endswith("    PASS"), sized.text()


def test_a_judged_call_of_one_kernel_row_does_not_pay_for_another():
    """What a checked feed owes is counted block by block.  On a plan of a pass with two kernel rows a judged call of one
    block does not pay for the other: the text names the block without one, alone.  With no call judged it names both,
    and with a call of each it is empty.  A row the plan keeps for a block that no pass calls is owed nothing in any
    of them."""
    from model_samples import tie_out

    rows = {"embedding": "same", "first": "bf16_rounding", "second": "gdn_prompt_op", "kept and never called": "attention_block_extend"}
    session = SimpleNamespace(
        pass_model=SimpleNamespace(wiring=lambda: (("embedding", -1), ("first", 0), ("second", 0), ("first", 1))),
        pass_plans={64: SimpleNamespace(rows={name: SimpleNamespace(band=band) for name, band in rows.items()})},
    )

    def unjudged(*judged):
        held = SimpleNamespace(stats={name: tie_out.BlockStats(rows[name], calls=1) for name in judged})
        return tie_out._unjudged(session, [(0, 64), (64, 64)], held)

    served = "was judged against its twin, and the plan of a pass serves"
    assert unjudged("first", "second") == ""
    assert unjudged("first") == f"no call of second {served} it on a kernel row"
    assert unjudged("second") == f"no call of first {served} it on a kernel row"
    assert unjudged() == f"no call of first, second {served} them on a kernel row"


# ---------------------------------------------------------------------- the kernel check of a pass
ENGINE = "cudnn_kernel_cutlass_frost_gdn_prefill_bf16_h16x48_d128"
AROUND = "cudnn_kernel_cutlass_frost_state_snapshot"
CHAIN_KERNEL = "void at::native::(anonymous namespace)::elementwise_kernel<at::native::mul>(int)"
GATHER = "void at::native::(anonymous namespace)::indexSelectLargeIndex<float, int>(int)"


def _records(census, sites, engine=(ENGINE, ENGINE, AROUND), sized=True, change=None):
    """Launch records of one traced pass over ``sites``, written out: every call launches kernels of its block -- the lookup
    its gather, a chain PyTorch's kernels, the operation's block its chain's and the engine's ``engine`` -- and is ended
    by the host read of the check; ``change(index, site, records)`` alters the records of one call."""
    records, clock = [], [0.0]

    def launch(name, kind="kernel", size=None):
        clock[0] += 1.0
        return census.Launch(name, kind, clock[0], clock[0] + 0.5, bytes=size)

    for index, site in enumerate(sites):
        if site.block == "embedding":
            call = [launch(GATHER)]
        elif site.block == BLOCK:
            call = [launch(CHAIN_KERNEL), *[launch(name) for name in engine], launch(CHAIN_KERNEL)]
        else:
            call = [launch(CHAIN_KERNEL), launch(CHAIN_KERNEL)]
        if change is not None:
            call = change(index, site, call, launch)
        records += [*call, launch(f"{census.HOST_READ} (Device -> Pageable)", census.COPY, census.CALL_MARK_BYTES if sized else None)]
    return records


def test_the_kernel_check_of_a_traced_pass_on_written_out_records():
    """``census.TracedPass``: the records of one traced pass, cut into its block calls at the check's own host reads, each
    call held to the census entries of its block.  A pass whose calls launch their own kernels passes, and the
    engine's kernels of every call of the operation are named and counted on lines of their own, never gated.  It
    fails by the call's name: a call of the operation without a kernel of its engine; a kernel of the engine in a
    call of a chain; a kernel no pattern names.  A host read of the operation's own stays in its call where the
    records carry sizes; where they do not, every read ends a call, the calls are no longer those of the pass, and
    nothing was observed -- said, not passed.  What the pass itself launches behind its last block call -- the copy
    of the last row of every sequence into the state, a kernel of PyTorch's at several sequences -- is held to
    PyTorch's families and counted on the first line: a kernel of cuDNN Frontend there, or one no pattern names,
    fails.  The first line counts a call of the operation by the kernels of its engine, as the verdict does."""
    from model_samples import census

    with _the_operation_is(_recurrence()):
        _, passes = _pair(2, 80)
        plan = passes.pass_plans[passes.pass_chunk]
        sites = census.expected(plan, passes.pass_model)
    assert len(sites) == passes.pass_model.calls_per_pass() and [site.block for site in sites].count(BLOCK) == 2
    assert census.RELATIONS == ("exact", "fallback", "host", "engine") and census.ENGINE_AROUND == "cudnn_fe"
    assert census.canonical(census.Launch(ENGINE, "kernel", 0.0, 1.0)) == "gdn_forward"
    assert census.canonical(census.Launch("cudnn_kernel_cutlass_frost_gdn_decode_fused_x", "kernel", 0.0, 1.0)) == "gdn_decode_fused"
    assert census.canonical(census.Launch("cudnn_kernel_cutlass_frost_gdn_verify_fused_x", "kernel", 0.0, 1.0)) == "gdn_verify_fused"
    assert census.canonical(census.Launch(AROUND, "kernel", 0.0, 1.0)) == "cudnn_fe"

    traced = census.TracedPass.of(sites, _records(census, sites))
    status, sentences = traced.judge()
    assert (status, sentences) == (census.PASS, []), sentences
    launches = sum(1 if site.block == "embedding" else 5 if site.block == BLOCK else 2 for site in sites)
    assert traced.summary() == (
        f"of a prompt pass: {len(sites)} block calls with {launches} launches, each call's held to the row of its block by name; 2 of 2 calls of an "
        "operation with an engine of its own launched its kernels"
    )
    assert traced.details() == [
        f"{BLOCK} (layers 0, 2): cudnn.linear_attention.gated_delta_net launched 3 kernels of cuDNN Frontend a call (printed, not gated)",
        f"  2 x {ENGINE!r}",
        f"  1 x {AROUND!r}",
    ]
    calls, rest, sized = census.split_calls(_records(census, sites))
    assert (len(calls), rest, sized) == (len(sites), [], True) and not any(r.name.startswith(census.HOST_READ) for call in calls for r in call)

    first = next(index for index, site in enumerate(sites) if site.block == BLOCK)
    chain = next(index for index, site in enumerate(sites) if site.block == "add_norm_quantize")

    def judged(change, **more):
        return census.TracedPass.of(sites, _records(census, sites, change=change, **more)).judge()

    # the operation's call launched its chains alone
    status, sentences = judged(lambda index, site, call, launch: [r for r in call if r.name == CHAIN_KERNEL] if index == first else call)
    assert (
        status == census.FAIL and len(sentences) == 1 and sentences[0].startswith(f"{sites[first].name}: no kernel of cudnn.linear_attention.gated_delta_net ")
    )
    # ... or a kernel of cuDNN Frontend that is not its engine's: the first line counts the call as the verdict does
    around = lambda index, site, call, launch: [r for r in call if r.name != ENGINE] if index == first else call  # noqa: E731
    lone = census.TracedPass.of(sites, _records(census, sites, change=around))
    status, sentences = lone.judge()
    assert status == census.FAIL and len(sentences) == 1 and "(gdn_forward: none among 3 launches)" in sentences[0], sentences
    assert lone.summary().endswith("; 1 of 2 calls of an operation with an engine of its own launched its kernels") and lone.launched(first) == {AROUND: 1}
    assert lone.engine_launches(first) == 0 and traced.engine_launches(first) == 2
    # a kernel of the engine in a call of a chain
    status, sentences = judged(lambda index, site, call, launch: [*call, launch(ENGINE)] if index == chain else call)
    assert status == census.FAIL and sentences == [f"{sites[chain].name}: launched gdn_forward ({ENGINE!r}), which the row of its block does not declare"]
    # a kernel no pattern names
    status, sentences = judged(lambda index, site, call, launch: [*call, launch("a_kernel_of_no_family")] if index == first else call)
    assert status == census.FAIL and sentences == [f"{sites[first].name}: launched a kernel that no pattern names: 'a_kernel_of_no_family'"]
    # the fused decode step's kernel is not the operation's
    status, sentences = judged(lambda index, site, call, launch: [*call, launch("cudnn_kernel_cutlass_frost_gdn_decode_fused_x")] if index == first else call)
    assert status == census.FAIL and "launched gdn_decode_fused" in sentences[0]

    # a host read of the operation's own: in its call where the records carry sizes
    def reads(index, site, call, launch):
        return [*call, launch(f"{census.HOST_READ} (Device -> Pageable)", census.COPY, 12)] if index == first else call

    assert judged(reads)[0] == census.PASS
    unsized = census.TracedPass.of(sites, _records(census, sites, sized=False, change=reads))
    assert unsized.judge() == (census.NOT_OBSERVED, []) and unsized.summary() == (
        f"of a prompt pass not observed: the records show {len(sites) + 1} ended block calls for the {len(sites)} calls of a pass (the records carry no copy "
        "sizes: every host read was taken as the end of a call)"
    )
    assert census.TracedPass.of(sites, [], "the profiler failed").summary() == "of a prompt pass not observed: the profiler failed"

    # behind the last block call: the pass's own copy of the last rows
    def behind(*names, kind="kernel"):
        records = _records(census, sites)
        at = records[-1].end
        return census.TracedPass.of(sites, records + [census.Launch(name, kind, at + 1.0 + i, at + 1.5 + i) for i, name in enumerate(names)])

    own = behind(CHAIN_KERNEL)
    assert own.judge() == (census.PASS, []) and len(own.tail) == 1
    assert own.summary() == traced.summary() + "; 1 launch of the pass's own behind its last call, held to PyTorch's families"
    assert own.details() == traced.details()
    copied = behind("Memcpy DtoD (Device -> Device)", kind=census.COPY)
    assert copied.judge() == (census.PASS, []) and copied.summary() == traced.summary(), "a copy is no launch"
    status, sentences = behind(CHAIN_KERNEL, ENGINE).judge()
    assert status == census.FAIL and sentences == [f"behind the last block call: launched gdn_forward ({ENGINE!r}), which is no block's and not PyTorch's"]
    status, sentences = behind("a_kernel_of_no_family").judge()
    assert status == census.FAIL and sentences == ["behind the last block call: launched a kernel that no pattern names: 'a_kernel_of_no_family'"]
    assert census.TracedPass.of(sites, []).missing == "the profiler recorded no kernel activity on this GPU"
    # the table of a plan says how the row's kernels are checked
    assert "by name, at least one a call: the operation's own plan, printed" in census.table(plan)


class _Counted:
    """A stand-in for one pattern of ``census.FAMILIES``: it searches as the pattern does and keeps every name it is asked."""

    def __init__(self, pattern, asked):
        self.pattern, self.asked = pattern, asked

    def search(self, name):
        self.asked.append(name)
        return self.pattern.search(name)


def test_the_kernel_check_of_a_traced_pass_searches_the_patterns_once_a_kernel_name(monkeypatch):
    """``census.canonical`` under ``census.TracedPass``: the id of a kernel is a function of its name, and a traced pass
    repeats a few names over all its launches -- its chains launch token by token.  So the check of a pass searches the
    patterns of ``census.FAMILIES`` once for every distinct kernel name, up to the first pattern that names it, however
    many records carry the name and however often the verdict, the first line and the detail lines ask for its id; no
    pattern is asked about a copy.  Counted on stand-ins for the patterns, never timed.  The names are this call's
    own, so that no answer kept for an earlier call stands for them; the verdict and the lines of the check are held
    beside the count."""
    from model_samples import census

    with _the_operation_is(_recurrence()):
        _, passes = _pair(2, 80)
        sites = census.expected(passes.pass_plans[passes.pass_chunk], passes.pass_model)
    own = uuid.uuid4().hex  # behind what a pattern reads of a name
    names = {name: f"{name}_{own}" for name in (ENGINE, AROUND, CHAIN_KERNEL, GATHER)}
    tokens = 256

    def token_by_token(index, site, call, launch):  # the lookup is one launch a pass: an exact kernel of its row
        return [launch(names[record.name]) for _ in range(1 if site.block == "embedding" else tokens) for record in call]

    records = _records(census, sites, change=token_by_token)
    patterns, asked = census.FAMILIES, []
    once = {name: next(place for place, (_, pattern) in enumerate(patterns, 1) if pattern.search(name)) for name in names.values()}
    assert len(once) == 4 and max(once.values()) > 1, "four names, not all of them named by the first pattern"
    monkeypatch.setattr(census, "FAMILIES", tuple((kernel_id, _Counted(pattern, asked)) for kernel_id, pattern in patterns))
    traced = census.TracedPass.of(sites, records)
    status, sentences = traced.judge()
    summary, details = traced.summary(), traced.details()
    launches = sum(1 if site.block == "embedding" else tokens * (5 if site.block == BLOCK else 2) for site in sites)
    assert len(records) == launches + len(sites), "every launch a record, and the host read behind every call"
    assert Counter(asked) == once, (
        f"{len(asked):,} pattern searches for the {launches:,} launches of a pass that repeats {len(once)} kernel names; "
        f"{sum(once.values())} search every name once, up to the first pattern that names it"
    )
    assert (status, sentences) == (census.PASS, []), sentences
    assert summary == (
        f"of a prompt pass: {len(sites)} block calls with {launches} launches, each call's held to the row of its block by name; 2 of 2 calls of an "
        "operation with an engine of its own launched its kernels"
    )
    assert details == [
        f"{BLOCK} (layers 0, 2): cudnn.linear_attention.gated_delta_net launched {3 * tokens} kernels of cuDNN Frontend a call (printed, not gated)",
        f"  {2 * tokens} x {names[ENGINE]!r}",
        f"  {tokens} x {names[AROUND]!r}",
    ]
    # a second check of the same records asks no pattern again, and says the same
    again = census.TracedPass.of(sites, records)
    assert (again.judge(), again.summary(), again.details()) == ((status, sentences), summary, details) and Counter(asked) == once


def test_the_id_of_a_record_is_the_first_patterns_whatever_was_asked_before_it():
    """``census.canonical`` keeps one answer per kernel name, and that answer is the definition's, read out for the record
    alone: a copy by its kind or by the name of a replayed copy node, else the id of the first pattern of
    ``census.FAMILIES`` that names the kernel, else none.  Held on records asked one behind the other in three
    orders: names that agree in their head and differ in their id, a name and its cut, a long name and a twin that
    differs behind its 250th character, a name in another case, a name with a blank in front of it and one with a blank
    behind it, and every name as a kernel record and as a copy record -- a kept answer of one must never stand for the
    other."""
    from model_samples import census

    def read_out(record):
        if record.kind == census.COPY or census.COPY_NODE.match(record.name):
            return census.COPY
        return next((kernel_id for kernel_id, pattern in census.FAMILIES if pattern.search(record.name)), "")

    late = "void some_library::strided_kernel<" + "unsigned long, " * 16 + "cublasGemvParamsEx<int> >(int)"
    names = [
        ENGINE,
        ENGINE[:-1],
        ENGINE.upper(),
        f" {ENGINE}",
        f"{ENGINE} ",
        AROUND,
        "cudnn_kernel_cutlass_frost_gdn_decode_fused_x",
        "cudnn_kernel_cutlass_frost_gdn_decode_fuse",
        "cudnn_kernel_cutlass_frost_gdn_verify_fused_x",
        CHAIN_KERNEL,
        CHAIN_KERNEL.replace("at::native::", "at::natives::"),
        GATHER,
        GATHER.replace("LargeIndex", "HugeIndex"),
        late,
        late.replace("cublasGemv", "cubicGemv"),
        "nvjet_sm100_tst_64x8_64x16_2x1_v_bz_TNT",
        "NVJET_SM100_TST_64X8_64X16_2X1_V_BZ_TNT",
        "nvjet_sm100_qqtst_64x8_128x16_4x1_v_bz_TNT",
        "memcpy32_post",
        "memcpy32_posted",
        f"{census.HOST_READ} (Device -> Pageable)",
        "a_kernel_of_no_family",
        "",
    ]
    assert len(late) > 250 and len(set(names)) == len(names)
    kinds = ("kernel", census.COPY)
    asked = [census.Launch(name, kind, 0.0, 1.0) for name in names for kind in kinds]
    asked += [census.Launch(name, kind, 0.0, 1.0) for name in reversed(names) for kind in reversed(kinds)]
    for order in (asked, asked[::-1], asked):
        assert [census.canonical(record) for record in order] == [read_out(record) for record in order]
    of_kernels = {name: read_out(census.Launch(name, "kernel", 0.0, 1.0)) for name in names}
    assert [of_kernels[name] for name in names] == [
        "gdn_forward",
        "gdn_forward",
        "",
        "",
        "gdn_forward",
        "cudnn_fe",
        "gdn_decode_fused",
        "gdn_forward",
        "gdn_verify_fused",
        "pytorch",
        "",
        "embedding_gather",
        "pytorch",
        "cublas",
        "",
        "cublas",
        "cublas",
        "cublaslt_fp8_gemm",
        census.COPY,
        "",
        "",
        "",
        "",
    ], "what the definition reads out of these names as kernel records: the comparison above is not one of empty answers"
    assert {read_out(census.Launch(name, census.COPY, 0.0, 1.0)) for name in names} == {census.COPY}


def test_the_kernel_check_traces_one_pass_with_a_host_read_behind_every_call(monkeypatch):
    """``tie_out.pass_kernel_check``: from a fresh state the first part of the kept prompt is fed once under the profiler,
    every block call ended by the check's own host read -- as many reads as a pass has calls, so the records can be
    cut into them --, and the session is left reset with its hook taken off.  Without records nothing was observed,
    and the line says why; a prompt whose first part is a decode step has no pass to trace.  ``prompt_checks`` makes
    the check when asked and hands on what was observed; a failure fails it.  Of a part with more rows x layers than
    ``TRACED_PASS_ROW_LAYERS`` the first tokens are traced, and the line names both counts.  (A stand-in for the
    profiler runs the pass and writes the records.)"""
    from model_samples import census, tie_out

    with _the_operation_is(_recurrence()):
        decode, passes = _pair(16, 140, pass_rows=1024)  # passes of 64 tokens per sequence, then one of two
        prompts = _prompts(16, 130, seed=2)
        sites = census.expected(passes.pass_plans[64], passes.pass_model)
        marks, seen = [], {}
        read = tie_out._CallMarks.__call__

        def counted(self, name, layer, block, operands):
            marks.append((name, layer, int(self.mark.numel())))
            return read(self, name, layer, block, operands)

        def profiler(records):
            def stand_in(step, count, device=None, records_=None, **more):
                assert count == 1
                step(0)
                seen["position"], seen["parts"] = passes.state.position, list(passes.prompt_record.parts)
                more["records"].extend(records(sites))
                return None, "a stand-in ran the pass"

            return lambda step, count, device=None, records=None, **more: stand_in(step, count, device, records=records, **more)

        monkeypatch.setattr(tie_out._CallMarks, "__call__", counted)
        monkeypatch.setattr(tie_out, "trace_steps", profiler(lambda sites: _records(census, sites)))
        passes.prefill(prompts)
        status, why, lines = tie_out.pass_kernel_check(passes)
        assert (status, why) == (census.PASS, ""), lines
        assert lines[0].startswith("  kernels, a pass   of a prompt pass: ") and lines[0].endswith(" (16 x 64 tokens)    PASS")
        assert f"    {BLOCK} (layers 0, 2): cudnn.linear_attention.gated_delta_net launched 3 kernels of cuDNN Frontend a call (printed, not gated)" in lines
        assert seen == {"position": 64, "parts": [(0, 64)]}, "one pass: the first part of the prompt, from position 0"
        assert [(name, layer) for name, layer, _ in marks] == [(site.block, site.layer) for site in sites], "a host read behind every call of the wiring"
        assert {size for _, _, size in marks} == {census.CALL_MARK_BYTES} and census.CALL_MARK_BYTES == 7
        assert (passes.state.position, passes.pass_tap, passes.prompt_record.count) == (0, None, 0)
        # no records: not observed, with the profiler's reason
        monkeypatch.setattr(tie_out, "trace_steps", profiler(lambda sites: []))
        passes.prefill(prompts)
        status, why, lines = tie_out.pass_kernel_check(passes)
        assert (status, why) == (census.NOT_OBSERVED, "a stand-in ran the pass")
        assert lines == ["  kernels, a pass   of a prompt pass not observed: a stand-in ran the pass (16 x 64 tokens)    NOT OBSERVED"]
        # a prompt of one token is a decode step: no pass
        status, why, lines = tie_out.pass_kernel_check(passes, torch.zeros((16, 1), dtype=torch.int32), [(0, 1)])
        assert status == census.NOT_OBSERVED and why == "the first part of the prompt is no pass at position 0" and lines[0].endswith("    NOT OBSERVED")
        # the comparison of the two routes makes the check when asked
        monkeypatch.setattr(tie_out, "trace_steps", profiler(lambda sites: _records(census, sites)))
        checks = tie_out.prompt_checks(passes, decode, prompts, kernels=True)
        assert checks.ok and (checks.kernels, checks.unobserved) == (census.PASS, "") and _verdicts(checks)["kernels, a pass"] == "PASS", checks.text()
        monkeypatch.setattr(tie_out, "trace_steps", profiler(lambda sites: _records(census, sites, engine=())))
        failed = tie_out.prompt_checks(passes, decode, prompts, kernels=True)
        assert not failed.ok and failed.kernels == census.FAIL and _verdicts(failed)["kernels, a pass"] == "FAIL", failed.text()
        assert sum(line.startswith("    kernels of a pass: ") and "no kernel of cudnn.linear_attention.gated_delta_net" in line for line in failed.lines) == 2
        # a part too long to trace: its first tokens, as a pass of their own from position 0, and the line names both counts
        layers = len(passes.model.geometry.layer_kinds)
        monkeypatch.setattr(tie_out, "trace_steps", profiler(lambda sites: _records(census, sites)))
        monkeypatch.setattr(tie_out, "TRACED_PASS_ROW_LAYERS", 16 * layers * 8)
        passes.prefill(prompts)
        status, why, lines = tie_out.pass_kernel_check(passes)
        assert (status, why) == (census.PASS, ""), lines
        assert lines[0].endswith(f" (16 x 8 tokens, the first of the 64 of the part: a traced pass has {16 * layers * 8:,} rows x layers at most)    PASS")
        assert seen == {"position": 8, "parts": [(0, 8)]}, "the first eight tokens, one pass from position 0"
        monkeypatch.setattr(tie_out, "TRACED_PASS_ROW_LAYERS", 16 * layers * 64)  # a part of the bound's own size is traced whole
        passes.prefill(prompts)
        assert tie_out.pass_kernel_check(passes)[2][0].endswith(" (16 x 64 tokens)    PASS")


#: overrides that put every block of a decode step of a provider stack on its reference row: this module's copy of the list in
#: test_model_samples_prompt_route.py
REFERENCE_ROWS = (
    "projection.fp8.in=torch_ref.linear",
    "linear_attention.step=torch_ref.gdn_decode_step",
    "projection.fp8.out=torch_ref.linear",
    "mlp.gate_up=torch_ref.linear+torch_ref.silu_mul_quantize",
    "mlp.down=torch_ref.linear",
    "output_head=torch_ref.linear",
)


def _sample_on_the_cpu(monkeypatch, built):
    """The sample's program as a module whose runs stay on the CPU, as ``test_model_samples_prompt_route.py`` builds it: stated
    device facts (compute capability 10.0), the tiny geometry in the place of the reduced model, every session on the
    CPU, and the environment check answered.  ``built`` takes every session the program builds.  The path and the
    environment default the program sets leave with the test, its modules with this module (``helper_layer``)."""
    import importlib
    import importlib.util
    import os

    from model_samples import blocks
    from model_samples.qwen_dense import QwenDense

    model_samples = importlib.import_module("model_samples")  # the package as an object: its names are patched below
    real_session, gib = model_samples.Session, 1 << 30

    def session(model, text, **options):
        built.append(real_session(model, text, **dict(options, device="cpu")))
        return built[-1]

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device=None: (80 * gib, 180 * gib))
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device=None: 0)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda device=None: 0)
    monkeypatch.setattr(blocks.DeviceFacts, "probe", classmethod(lambda cls, device: cls((10, 0), "stated device", 148, 180 * gib, 80 * gib)))
    monkeypatch.setattr(model_samples, "check_environment", lambda: model_samples.Environment("1.34.0", "1.34.0", True, "0123456789ab", "2.13.0", "4.8.0"))
    monkeypatch.setattr(model_samples, "Session", session)
    monkeypatch.setattr(QwenDense, "reduced", classmethod(lambda cls, layers=None: _tiny_model()))
    monkeypatch.setattr(sys, "path", list(sys.path))  # the program puts its folder, samples/models, on the path
    monkeypatch.setenv("KINETO_LOG_LEVEL", os.environ.get("KINETO_LOG_LEVEL", "6"))  # and sets a default for the profiler's log level
    spec = importlib.util.spec_from_file_location("model_sample_run_prompt_op", MODELS / "run.py")
    sample = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sample)
    return sample


def test_a_run_whose_traced_pass_was_not_observed_ends_in_ran_and_never_in_pass(monkeypatch, capsys):
    """``main()`` on the CPU, to its last line: a run on the route that checks its kernels, its passes on the row of the
    operation, its decode steps on reference chains.  Such a run makes two traces: its traced steps, and one pass
    traced on its own (``kernels, a pass``).  With both observed it ends in ``[00] PASS``.  Where the records of the
    traced pass come without the host reads that end its block calls -- the traced steps observed as before, their
    ``kernels`` line still PASS -- the line ``kernels, a pass`` says NOT OBSERVED with the reason, and the run ends
    as a run whose traced steps were not observed does: ``[00] RAN <stack> stack (kernels not observed: <reason>)``
    with that reason and exit code 0, never ``PASS``.  (Stand-ins for the profiler run the steps and the pass and
    write the records: of a step the gather of its lookup and the host read that ends it, which is what the plan of
    a step on reference chains holds by name.)"""
    from model_samples import census, loop, tie_out

    built, marks = [], [True]

    def traced_steps(step, count, device=None, records=None, tail=0):
        for index in range(count + tail):
            step(index)
            records.append(census.Launch(GATHER, "kernel", float(index), index + 0.25))
            records.append(census.Launch(f"{census.HOST_READ} (Device -> Pageable)", census.COPY, index + 0.5, index + 0.75, bytes=4))
        return None, ""

    def traced_pass(step, count, device=None, records=None, **more):
        step(0)
        session = built[-1]  # the run's: the pass it has just fed stands at the count of its tokens
        written = _records(census, census.expected(session.pass_plan(session.state.position), session.pass_model))
        records.extend(record for record in written if marks[0] or not record.name.startswith(census.HOST_READ))
        return None, ""

    arguments = ["--stack", "fe-cublas", "--check-kernels", "--prompt-route", ROUTE, "--sequences", "1", "--force-tokens", "4"]
    for row in (f"{BLOCK}={KEY}", *REFERENCE_ROWS):
        arguments += ["--provider", row]

    def run():
        capsys.readouterr()
        code = sample.main(list(arguments))
        lines = capsys.readouterr().err.splitlines()
        of_steps, of_pass = ([line for line in lines if line.startswith(start)] for start in ("  kernels           ", "  kernels, a pass   "))
        assert len(of_steps) == len(of_pass) == 1, "\n".join(lines[-30:])
        return code, lines, of_steps[0], of_pass[0]

    with _the_operation_is(_recurrence()):
        sample = _sample_on_the_cpu(monkeypatch, built)
        monkeypatch.setattr(loop, "trace_steps", traced_steps)
        monkeypatch.setattr(tie_out, "trace_steps", traced_pass)
        code, lines, of_steps, of_pass = run()
        assert of_steps.startswith("  kernels           3 traced steps: 1 launches per step; 1 on exact rows, ") and of_steps.endswith("    PASS"), of_steps
        assert of_pass.startswith("  kernels, a pass   of a prompt pass: ") and of_pass.endswith("    PASS"), of_pass
        assert (code, lines[-1]) == (0, "[00] PASS"), "\n".join(lines[-12:])
        # the same run, the records of its traced pass without the reads that end the block calls of the pass
        marks[0] = False
        code, lines, steps_again, of_pass = run()
        assert steps_again == of_steps, "the traced steps are observed, and hold, as before"
        said = "  kernels, a pass   of a prompt pass not observed: "
        assert of_pass.startswith(said) and of_pass.endswith("    NOT OBSERVED"), of_pass
        reason = of_pass[len(said) :].rsplit(" (1 x ", 1)[0]
        assert reason.startswith("the records show 0 ended block calls for the ") and " calls of a pass" in reason, reason
        assert (code, lines[-1]) == (0, f"[00] RAN fe-cublas stack (kernels not observed: {reason})"), "\n".join([of_steps, of_pass, *lines[-2:]])
        assert "[00] PASS" not in lines and not any(line.endswith("    FAIL") for line in lines), "its other checks held: the run is reported, not passed"


# ---------------------------------------------------------------------- overrides, and the chain as four functions
def test_an_override_of_a_block_only_a_pass_has_selects_its_row_in_the_passes():
    """An override that names a block of a pass's table alone -- the recurrence of a layer over a pass -- selects its row
    in every pass of the session and is no override of its steps; an override of a block of a step is the step's, as
    it was, and selects no row of a pass.  A session without passes has no such block, and a key that is no row of
    the block is refused by name."""
    from model_samples import Session, TextIO

    model = _tiny_model()
    common = dict(sequences=2, stack="reference", device="cpu", capacity=40)
    step_key = "torch_ref.add_norm_quantize"
    session = Session(model, TextIO.synthetic(272), prefill=ROUTE, overrides={BLOCK: CHAIN, "add_norm_quantize": step_key}, **common)
    assert session._overrides() == {"add_norm_quantize": step_key} and session._overrides(of_pass=True) == {BLOCK: CHAIN}
    plan = session.resolve()
    assert plan.overridden == ("add_norm_quantize",) and session.pass_plans[session.pass_chunk].overridden == (BLOCK,)
    assert session.pass_plan(7).overridden == (BLOCK,) and session.pass_plan(7).rows[BLOCK].key == CHAIN, "a pass of another size: the same row"
    assert session.reference_pass_plan(7).overridden == () and session.reference_pass_plan(7) is session.reference_pass_plan(7)
    with pytest.raises(ValueError, match=rf"--provider {BLOCK}=\.\.\.: no such block"):
        Session(model, TextIO.synthetic(272), overrides={BLOCK: CHAIN}, **common).resolve()
    with pytest.raises(ValueError, match=rf"--provider {BLOCK}=torch_ref.linear: not a declared row of this block"):
        Session(model, TextIO.synthetic(272), prefill=ROUTE, overrides={BLOCK: "torch_ref.linear"}, **common).resolve()
    with pytest.raises(NotImplementedError, match=r"serves compute capability 10\.0 or 10\.3 or 10\.7; this device is 0\.0"):
        Session(model, TextIO.synthetic(272), prefill=ROUTE, overrides={BLOCK: KEY}, **common).resolve()


def _one_function_step(x, z, hidden, slot_ids, p, slots, eps, acc):
    """The decode step's chain written out a second time, as one function: what ``torch_ref.gdn_decode_step`` composes
    from its four functions."""
    import torch.nn.functional as F

    from model_samples.providers.torch_ref import _e4m3

    BF16 = torch.bfloat16
    rows, D, NV, NK = x.shape[0], p.head_dim, p.value_heads, p.key_heads
    K0, V0 = NK * D, 2 * NK * D
    idx = slot_ids.long()
    taps = slots.conv[idx].float()
    cw = p.conv_weight.float()
    conv = (taps * cw[:, : taps.shape[-1]]).to(BF16).to(acc).sum(-1) + (x.float() * cw[:, -1]).to(BF16).to(acc)
    c = F.silu(conv).to(BF16).to(acc)
    history = slots.conv_storage
    for tap in range(history.shape[1] - 1):
        history[idx, tap] = history[idx, tap + 1]
    history[idx, -1] = x
    ba = (hidden.to(acc) @ p.ba_weight.to(acc).T).to(BF16).to(acc)
    av = ba[:, NV:] + p.dt_bias.to(acc)
    soft = torch.where(av <= 20, torch.log1p(torch.exp(av.clamp(max=20))), av)
    decay = torch.exp(-torch.exp(p.a_log.to(acc)) * soft)
    beta = torch.sigmoid(ba[:, :NV])
    q, k, v = c[:, :K0].view(rows, NK, D), c[:, K0:V0].view(rows, NK, D), c[:, V0:].view(rows, NV, D)
    q = (q * (D**-0.5 / torch.sqrt(q.square().sum(-1, keepdim=True) + 1e-6))).repeat_interleave(NV // NK, dim=1)
    k = (k / torch.sqrt(k.square().sum(-1, keepdim=True) + 1e-6)).repeat_interleave(NV // NK, dim=1)
    S = slots.state[idx].to(acc) * decay[:, :, None, None]
    inner = (v - torch.einsum("bhij,bhj->bhi", S, k)) * beta[:, :, None]
    S = S + inner[:, :, :, None] * k[:, :, None, :]
    slots.state[idx] = S.float()
    o = torch.einsum("bhij,bhj->bhi", S, q).float().to(BF16).to(acc)
    inv = torch.rsqrt(o.square().mean(-1, keepdim=True) + eps)
    gate = z.to(acc)
    out = (((o * inv) * p.norm_weight.to(acc)) * (gate / (1 + torch.exp(-gate)))).to(BF16)
    return _e4m3(out.float() / p.out_scale.float()).reshape(rows, NV * D)


@pytest.mark.parametrize("acc", [torch.float64, torch.float32])
def test_the_decode_steps_chain_is_its_four_functions_in_order(acc):
    """``torch_ref.gdn_decode_step`` is the conv, the beta / alpha projection, the recurrence and the gated norm + quantise
    in that order: over drawn rows and four steps on one pool it leaves the codes, the state and the history of the
    chain written out as one function, byte for byte, in both accumulation precisions; and it hands the rows in front
    of its gated norm to a caller that asks for them, without another byte."""
    from model_samples.providers import torch_ref
    from model_samples.providers.fe import GatedDeltaNetPromptBlock
    from model_samples.blocks import DeviceFacts
    from model_samples.qwen_dense import configs

    model = _tiny_model().pass_model()
    row = next(row for row in configs.PROMPT_PROVIDERS[BLOCK] if row.key == KEY)
    block = GatedDeltaNetPromptBlock(row, model, DeviceFacts((10, 0)), {"device": "cpu"})
    generator = torch.Generator().manual_seed(11)
    sequences, steps = 3, 4
    x, z, hidden, slot_ids, params, slots, _ = block._scratch(sequences, 1)
    for tensor in (params.conv_weight, params.ba_weight, params.norm_weight, params.dt_bias):
        tensor.copy_(torch.randn(tensor.shape, generator=generator).to(tensor.dtype))
    params.a_log.copy_(torch.randn(params.a_log.shape, generator=generator) * 0.5)
    mine = slots
    theirs = type(slots)(slots.state.clone(), slots.conv_storage.clone())
    kept: list = []
    for step in range(steps):
        x, z, hidden = (torch.randn(t.shape, generator=generator).to(torch.bfloat16) for t in (x, z, hidden))
        codes = torch_ref.gdn_decode_step(x, z, hidden, slot_ids, params, mine, 1e-6, acc, kept if step % 2 else None).codes
        assert _same(codes, _one_function_step(x, z, hidden, slot_ids, params, theirs, 1e-6, acc)), step
        assert _same(mine.state, theirs.state) and _same(mine.conv_storage, theirs.conv_storage), step
    assert len(kept) == 2 and all(rows.shape == (3, 2, 8) and rows.dtype == torch.bfloat16 for rows in kept)
    assert float(mine.state[1:].abs().max()) > 0 and not bool(mine.state[0].any()), "the steps moved the state of the sequences, never the null slot"
