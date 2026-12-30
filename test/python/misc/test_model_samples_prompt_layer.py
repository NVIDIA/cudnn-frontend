# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-only tests of the row of a prompt pass of the model sample (``samples/models``) that runs three parts of a
linear-attention layer on entries of cuDNN Frontend, each ONE call a layer for the whole pass: the causal conv
(``cudnn.ops.causal_conv1d``), the recurrence (``cudnn.linear_attention.gated_delta_net``) and the gated RMSNorm with
the static 8-bit quantisation (``cudnn.GatedNormQuantPrefill``); the beta / alpha projection has no entry and stays
the reference chain's function, one call a layer for the rows of the pass as well (provider key
``fe.gated_delta_net+fe.causal_conv1d+fe.gated_norm_quant_prefill+torch_ref.gdn_gates``).

Stand-ins for the three entries run here, each the reference's arithmetic at its entry's rounding points on the operands
the adapter hands it: the conv with one rounding, the recurrence token by token, the gated norm in the accumulation
precision with the codes of the static rule.  So these tests hold everything of the row but the entries' own
arithmetic -- which the GPU cells of ``test/python/linear_attention/frost`` judge in the band of the row:

* the row: the second row of its block, above the row of the recurrence alone, taken where the row above it does not serve; its band, key, factory, kernels;
* the calls: one call of each entry a layer and pass, the operands in each entry's layout, the history written back;
* the gate values: one call of the chain's function a layer and pass, counted; in the checks of a pass a line of
  bytes of its own against the chain's calls token by token, seen failing on planted differences;
* the band of the row (``tie_out``: ``gdn_prompt_entries``): every part against the chain on the operands its entry
  was handed, with one defect for each thing it gates;
* the checks of a pass with the row: the held pass and its seven byte lines, the block's line;
* what the adapter declines, and how a decline of an entry is named by that entry;
* the kernel check of a traced pass on written-out launch records: the kernels of the three entries by name;
* the row above it (``...+fe.batch_invariant_matmul_bf16``), the default of a pass where it serves: the same three
  entries with the gate values from ONE call of the bf16 multiply of a graph the sample builds, and the queries, keys
  and values handed to the recurrence as columns of the conv's rows where they stand; its line ``gate values`` in the
  band of that multiply, seen passing one bf16 unit off and failing two units off, on a NaN and on an inf;
* that row's other operands where they stand: the alpha and beta logits as columns of the multiply's rows,
  ``cu_seqlens`` made once and kept, the history read and written as one slice of the session's pool by the conv's
  keyword ``final_states_out`` -- with the bytes of the call that gathers and scatters, in every slot and column of a
  state of one token per sequence and of one of several; nothing of the slot ids is read, cast or used as an index;
  the signatures of the installed entries are read once a process; and a row that names a form the operation
  declines is a SKIP at its first use;
* a plan that is dropped: the block of that row, its multiply and the rows it keeps are freed by reference count.

No GPU, no weights on disk, no profiler."""

import collections
import contextlib
import dataclasses
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
cudnn = pytest.importorskip("cudnn")

pytestmark = [pytest.mark.L0, pytest.mark.cpu_only_test]

MODELS = Path(__file__).resolve().parents[3] / "samples" / "models"
LA, FA = "linear_attention", "full_attention"
BLOCK = "linear_attention.prompt"
KEY = "fe.gated_delta_net+fe.causal_conv1d+fe.gated_norm_quant_prefill+torch_ref.gdn_gates"
GATES = "fe.gated_delta_net+fe.causal_conv1d+fe.gated_norm_quant_prefill+fe.batch_invariant_matmul_bf16"  # the row above it: the gate values on a kernel
RECURRENCE = "fe.gated_delta_net+torch_ref.gdn_chains"
CHAIN = "torch_ref.gdn_prompt"
BYTE_LINES = ["recurrent state", "history", "attention cache", "last rows", "first new token"]
CONV, OPERATION, NORM = "cudnn.ops.causal_conv1d", "cudnn.linear_attention.gated_delta_net", "cudnn.GatedNormQuantPrefill"


@pytest.fixture(scope="module", autouse=True)
def helper_layer():
    """``samples/models`` on ``sys.path`` for this module only: the path and every ``model_samples`` module leave with it."""
    sys.path.insert(0, str(MODELS))
    yield
    sys.path.remove(str(MODELS))
    for name in [n for n in sys.modules if n == "model_samples" or n.startswith("model_samples.")]:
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


def _byte_span(tensor):
    """The bytes a possibly strided view addresses, first to last, as the conv's operation counts them."""
    begin = tensor.data_ptr()
    return begin, begin + (sum((size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride())) + 1) * tensor.element_size()


def _share_memory(a, b) -> bool:
    (a_begin, a_end), (b_begin, b_end) = _byte_span(a), _byte_span(b)
    return a_begin < b_end and b_begin < a_end


def _conv(calls=None, spoil=None, acc=torch.float64, chain_rounding=False, in_place=True):
    """A stand-in for ``cudnn.ops.causal_conv1d``: the conv with one rounding (``torch_ref.gdn_conv_rows``) on the operands
    it is handed -- ``x`` ``[sequences, channels, tokens]``, the history ``[sequences, channels, taps]`` -- and the
    history behind the call.  ``spoil(out, history)`` changes what the call returns.  With ``chain_rounding`` every
    product is rounded as the chain rounds it: the conv's rows are then the chain's bytes, and with the other two
    stand-ins a pass on the row computes what a pass of chains computes.

    With ``in_place`` the stand-in takes the conv's keyword ``final_states_out``, as the installed conv does: a tensor
    of the history's shape that shares no memory with an operand (the conv's own rule, a ``ValueError``), into which
    the history behind the call is copied and which the call then returns for it.  Without, it is the conv of a
    package that has no such keyword."""

    def run(x, weight, bias, activation, initial_states, return_final_states, final_states_out):
        from model_samples.providers import torch_ref

        if calls is not None:
            calls.append(
                dict(
                    x=x,
                    weight=weight,
                    bias=bias,
                    activation=activation,
                    initial_states=initial_states,
                    return_final_states=return_final_states,
                    final_states_out=final_states_out,
                )
            )
        if final_states_out is not None:
            if tuple(final_states_out.shape) != tuple(initial_states.shape):
                raise ValueError(f"final_states_out must have shape {tuple(initial_states.shape)}, got {tuple(final_states_out.shape)}")
            for name, operand in (("x", x), ("weight", weight), ("initial_states", initial_states)):
                if _share_memory(final_states_out, operand):
                    raise ValueError(f"final_states_out must not share memory with {name}")
        sequences, _, tokens = x.shape
        rows = torch_ref.gdn_conv_rows(x.transpose(1, 2).flatten(0, 1), initial_states, SimpleNamespace(conv_weight=weight), tokens, acc, chain_rounding)
        out = rows.unflatten(0, (sequences, tokens)).transpose(1, 2).contiguous()
        history = torch.cat((initial_states, x), dim=2)[:, :, -initial_states.shape[2] :].contiguous()
        if spoil is not None:
            out, history = spoil(out, history)
        if final_states_out is not None:
            final_states_out.copy_(history)
            history = final_states_out
        return out, history

    if in_place:

        def operation(x, weight, bias, activation, *, initial_states, return_final_states, final_states_out=None):
            return run(x, weight, bias, activation, initial_states, return_final_states, final_states_out)

    else:

        def operation(x, weight, bias, activation, *, initial_states, return_final_states):
            return run(x, weight, bias, activation, initial_states, return_final_states, None)

    return operation


def _recurrence(calls=None, spoil=None, acc=torch.float64):
    """A stand-in for the public gated delta-rule operation: the reference recurrence token by token on the operands it is
    handed, in place on the pool at ``state_indices``.  ``spoil(rows, pool, slot_ids)`` changes what the call returns
    or leaves."""

    def operation(q, k, v, g, beta, cu_seqlens, **named):
        from model_samples.providers import torch_ref

        if calls is not None:
            calls.append(dict(named, q=q, k=k, v=v, g=g, beta=beta, cu_seqlens=cu_seqlens))
        pool, slot_ids = named["initial_state"], named["state_indices"]
        lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
        sequences, tokens = len(lengths), lengths[0]
        p = SimpleNamespace(key_heads=q.shape[1], value_heads=v.shape[1], head_dim=q.shape[2], a_log=named["a_log"], dt_bias=named["dt_bias"])
        c = torch.cat([q.flatten(1), k.flatten(1), v.flatten(1)], dim=1).to(acc).unflatten(0, (sequences, tokens))
        ba = torch.cat([beta, g], dim=1).to(acc).unflatten(0, (sequences, tokens))
        rows = [torch_ref.gdn_recurrence(c[:, t], ba[:, t], slot_ids, p, SimpleNamespace(state=pool), acc) for t in range(tokens)]
        rows = torch.stack(rows, dim=1).flatten(0, 1)
        return (rows if spoil is None else spoil(rows, pool, slot_ids)), pool

    return operation


def _norm(calls=None, spoil=None, acc=torch.float64):
    """A stand-in for ``cudnn.GatedNormQuantPrefill``, as a factory by ``eps``: the chain's gated norm in ``acc`` rounded
    to bf16 into ``out``, and the codes of the static rule on those rows (``weights.quantize_fp8``) into ``codes``.
    ``spoil(out, codes)`` changes what the call wrote, in place: ``codes`` there is the uint8 view."""

    def entry_for(eps):
        def entry(o, z, weight, scale, codes, out):
            from model_samples.weights import quantize_fp8

            if calls is not None:
                calls.append(dict(o=o, z=z, weight=weight, scale=scale, codes=codes, out=out))
            a = o.to(acc)
            gate = z.to(acc).reshape(a.shape)
            inv = torch.rsqrt(a.square().mean(-1, keepdim=True) + eps)
            out.copy_((((a * inv) * weight.to(acc)) * (gate / (1 + torch.exp(-gate)))).to(torch.bfloat16).flatten(1))
            codes.view(torch.uint8).copy_(quantize_fp8(out, float(scale)).codes)
            if spoil is not None:
                spoil(out, codes.view(torch.uint8))
            return out, codes

        return entry

    return entry_for


class _Multiply:
    """A stand-in for the bf16 multiply of a graph the sample builds (``fe_graph.MatmulBf16Graph``): the reference multiply
    on the operands it is handed, accumulated in ``acc`` and rounded once to bf16 -- in fp64 the chain's bytes on this
    host.  ``spoil(out)`` changes what a call returns, in place.  It keeps the graphs a plan had it build (``built``:
    rows, out features, in features) and, in ``calls``, what every call was handed."""

    entry = "cudnn.pygraph matmul of bf16 operands, numerical note BATCH_INVARIANT"

    def __init__(self, calls=None, spoil=None, acc=torch.float64):
        self.calls, self.spoil, self.acc, self.built = calls, spoil, acc, []

    def first_use(self, device, rows, n, k, owner):
        self.built.append((rows, n, k))

    def __call__(self, activation, weight):
        if self.calls is not None:
            self.calls.append(dict(activation=activation, weight=weight))
        out = (activation.to(self.acc) @ weight.to(self.acc).T).to(torch.bfloat16)
        if self.spoil is not None:
            self.spoil(out)
        return out


@contextlib.contextmanager
def _the_entries_are(conv=None, operation=None, norm=None, gates=None, key=KEY, multiply=None):
    """Inside: the row of the three entries serves every GPU class and the tiny model's head counts; its adapter calls the
    stand-ins in place of the installed entries and asks nothing of the installation; a plan on the CPU makes its
    first use.  A session selects the row by its key (``overrides``).  ``gates(values)`` changes the gate values the
    adapter made for a call, in place: what its one call of the chain's function returned, ``[rows, 2 V]`` bf16.
    ``key``: the row that is so served -- this one, or the row above it (``GATES``), whose adapter then makes its gate
    values with ``multiply`` (``_Multiply``) in place of the graph's."""
    from model_samples import providers
    from model_samples.providers import fe
    from model_samples.qwen_dense import configs

    rows, registry = configs.PROMPT_PROVIDERS[BLOCK], providers.factories
    at = next(index for index, row in enumerate(rows) if row.key == key)
    declared = rows[at]
    conv, operation, norm = conv or _conv(), operation or _recurrence(), norm or _norm()
    assert issubclass(registry()[key], fe.GdnPromptEntriesBlock), key

    class OnStandIns(registry()[key]):
        first_use_devices = ("cpu",)

        def _causal_conv(self):
            return conv

        def _operation(self):
            return operation

        def _norm(self, device, heads):
            return norm(self.eps)

        def _gate_values(self, hidden, p):
            made = super()._gate_values(hidden, p)
            if gates is not None:
                gates(made)
            return made

        def _gates(self):
            return multiply

        def _installed(self):
            return None

        def _unmet(self):
            return False

    rows[at] = dataclasses.replace(declared, classes=("any",), widths=())
    providers.factories = lambda: dict(registry(), **{key: OnStandIns})
    try:
        yield OnStandIns
    finally:
        rows[at] = declared
        providers.factories = registry


def _pair(sequences, capacity, key=KEY, precision="fp64"):
    """Two sessions of the tiny model on one load, on the CPU: one feeds its prompt through decode steps of the reference
    stack, the other in prompt passes whose linear-attention layers run on the row ``key``.  ``precision`` is the
    accumulation of their reference blocks.  -> ``(decode, passes)``, loaded; to be used inside ``_the_entries_are``."""
    from model_samples import Session, TextIO

    model = _tiny_model()
    text = TextIO.synthetic(model.geometry.vocab)
    common = dict(sequences=sequences, stack="reference", device="cpu", capacity=capacity, reference_precision=precision)
    decode = Session(model, text, **common)
    passes = Session(model, text, share=decode, prefill="prompt-pass", overrides={BLOCK: key}, **common)
    decode.plan_table([passes])
    decode.load()
    passes.load()
    return decode, passes


def _prompts(sequences, tokens, seed=1, vocab=272):
    generator = torch.Generator().manual_seed(seed)
    return [torch.randint(0, vocab, (tokens,), generator=generator) for _ in range(sequences)]


def _same(a, b) -> bool:
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def _verdicts(checks):
    """Line name -> the verdict the line ends in, for every line of a comparison behind its first."""
    return {line[2:20].strip(): line.rsplit("    ", 1)[-1] for line in checks.lines[1:] if line.startswith("  ") and not line.startswith("    ")}


def _judged(checks):
    return next(line for line in checks.lines if line.startswith(f"    {BLOCK} "))


# ---------------------------------------------------------------------- the row
def test_the_row_of_the_entries_and_where_it_serves():
    """The row is the second row of its block, below the row that also makes the gate values with a kernel and above the
    row of the recurrence alone and the chain: a plan takes the first row that serves, so a pass is on it where the
    row above does not serve and it does -- another hidden width than that row names --, and elsewhere by an override
    of the block alone.  It claims what the row below it claims -- compute capability
    10.0, the three provider stacks, two tokens per sequence or more at up to ``PASS_ROWS`` rows, the published head
    counts -- and the conv's four taps; its band is ``gdn_prompt_entries``.  Its key is in the closed list with its
    factory and its entry text, which names the part that has no entry; it is no row of a step."""
    from model_samples import blocks, providers, tie_out
    from model_samples.blocks import DeviceFacts
    from model_samples.providers import fe, torch_ref
    from model_samples.qwen_dense import QwenDense, configs

    rows = configs.PROMPT_PROVIDERS[BLOCK]
    assert [row.key for row in rows] == [GATES, KEY, RECURRENCE, CHAIN], "below the row of the kernel's gate values, above the recurrence alone and the chain"
    _, row, below, _ = rows
    assert (row.classes, row.stacks, row.sequences, row.tokens, row.rows) == (below.classes, below.stacks, below.sequences, below.tokens, below.rows)
    assert row.rows == (2, configs.PASS_ROWS), "the row's ceiling is the configuration's, never a number of the row"
    assert row.serves == f"2 to {configs.PASS_ROWS:,} rows, two tokens per sequence or more, where the row above does not serve"
    assert below.serves == row.serves
    assert row.widths == (*below.widths, ("la_conv_width", 4)) and row.form == () and row.sites == () and row.batch_invariant == ()
    assert row.band == "gdn_prompt_entries" and row.band in tie_out.BANDS and row.fallback == "" and row.measured == ()
    assert KEY in providers.KEYS and providers.factories()[KEY] is fe.GdnPromptEntriesBlock
    assert providers.ENTRY_NAMES[KEY] == (
        "cudnn.ops.causal_conv1d, cudnn.linear_attention.gated_delta_net and cudnn.GatedNormQuantPrefill, one call each for the pass, with "
        "torch_ref.gdn_gates in front of the recurrence (one call for the pass as well under fp64 accumulation)"
    )
    assert not any(r.key == KEY for step_rows in configs.PROVIDERS.values() for r in step_rows), "no row of a step"
    block = fe.GdnPromptEntriesBlock
    assert issubclass(block, fe.GatedDeltaNetPromptBlock) and block.state_args == (5,) and block.per_row == (0, 1, 2)
    assert [(k.id, k.origin, k.relation, k.launches) for k in block.kernels][:3] == [
        ("causal_conv1d", "cuDNN FE", "engine", None),
        ("gdn_forward", "cuDNN FE", "engine", None),
        ("gated_norm_quant_prefill", "cuDNN FE", "exact", 1),
    ]
    assert block.kernels[3:] == torch_ref.GdnPrompt.kernels, "around the entries: the chain's families (the beta / alpha projection, the adapter's copies)"
    # the bands of the three parts are their entries' own, named with where they come from
    assert (tie_out.CONV_OP_ATOL, tie_out.CONV_OP_RTOL, tie_out.GDN_OP_BAND) == (3e-2, 3e-2, 2e-2)
    for said in ("0.03 + 0.03 x |reference|", "under 0.02", "within one bf16 unit, row by row", "bitwise those of the static rule"):
        assert said in tie_out.BANDS["gdn_prompt_entries"], said

    published, tiny = QwenDense().pass_model(), _tiny_model().pass_model()
    # the published head counts at another hidden width: the row above names the width of the weight its multiply reads, this row none
    narrower = QwenDense(dataclasses.replace(QwenDense().geometry, hidden=4096), reductions=("another hidden width",)).pass_model()

    def selected(cc, sequences, tokens, stack, key=None, model=published):
        return blocks.select_row(BLOCK, rows, DeviceFacts(cc), sequences, tokens, stack, key, model).key

    for stack in configs.PROVIDER_STACKS:
        assert selected((10, 0), 1, published.chunk(1), stack) == GATES and selected((10, 0), 4, 2, stack) == GATES, "the default of a pass is the row above"
        assert selected((10, 0), 4, 256, stack, model=narrower) == KEY, "where the row above does not serve and this one does: this row, by the table"
        assert selected((10, 0), 1, published.chunk(1), stack, key=KEY) == KEY and selected((10, 0), 4, 2, stack, key=KEY) == KEY
        assert selected((10, 0), 1, published.chunk(1), stack, key=RECURRENCE) == RECURRENCE, "an override of the block: the row below"
        assert selected((10, 0), 1, published.chunk(1), stack, key=CHAIN) == CHAIN, "an override of the block: the chain"
        assert selected((10, 7), 4, 256, stack) == CHAIN, "another GPU class, one the row has not run on: the chain"
        with pytest.raises(NotImplementedError, match=r"serves compute capability 10\.0; this device is 10\.7"):
            selected((10, 7), 4, 256, stack, key=KEY)
    with pytest.raises(NotImplementedError, match="serves la_key_heads 16, la_value_heads 48, la_head_dim 128, la_conv_width 4; this model has"):
        selected((10, 0), 4, 256, "native", key=KEY, model=tiny)
    assert (
        selected((10, 0), 4, 256, "reference") == CHAIN and selected((10, 0), 4, 256, "native", model=tiny) == CHAIN
    ), "the reference stack, another head count"
    # the README's table of a pass is the default's at the published widths: the row above
    of_pass = dict(table=configs.PROMPT_PROVIDERS, titles=configs.PROMPT_BLOCK_TITLES, per="pass (64 layers)", tokens=64)
    assert f"| 48 | `{GATES}` | {providers.ENTRY_NAMES[GATES]} |" in configs.readme_table(published.calls_text(), "native", (10, 0), **of_pass)


# ---------------------------------------------------------------------- the calls
def test_a_pass_is_one_call_of_each_entry_a_layer():
    """A prompt of 70 tokens for two sequences through one pass of the tiny model (linear attention, attention, linear
    attention): each linear-attention layer calls each of the three entries once, with every token of both sequences.
    The conv is handed ``[sequences, channels, tokens]`` over a contiguous ``[sequences, tokens, channels]`` block of
    its own, the layer's weight, no bias, ``"silu"`` and the history of the sequences' slots, and is asked for the
    history behind the call, which the adapter writes back: the slots then hold what the chain leaves, byte for byte.
    The norm is handed the rows the recurrence returned, the gate rows, the norm weight as stored, the scale as one
    fp32 element and buffers of the call for the codes (the 8-bit float type) and the bf16 rows."""
    from model_samples.qwen_dense import configs

    convs, operations, norms = [], [], []
    with _the_entries_are(_conv(convs), _recurrence(operations), _norm(norms)):
        decode, passes = _pair(2, 80)
        prompts = _prompts(2, 70)
        passes.prefill(prompts)
        assert passes.pass_plan(70).rows[BLOCK].key == KEY and passes.pass_plan(70).rows[BLOCK].band == "gdn_prompt_entries"
    with _the_entries_are():  # the chain's own pass, for the history it leaves
        _, chain = _pair(2, 80, key=CHAIN)
        chain.prefill(prompts)
    assert (len(convs), len(operations), len(norms)) == (2, 2, 2), "one call of each entry a linear-attention layer"
    g = passes.model.geometry
    channels, width = (2 * g.la_key_heads + g.la_value_heads) * g.la_head_dim, g.la_value_heads * g.la_head_dim
    for call in convs:
        x, history = call["x"], call["initial_states"]
        assert x.shape == (2, channels, 70) and x.dtype == torch.bfloat16 and x.transpose(1, 2).is_contiguous()
        assert call["weight"].shape == (channels, g.la_conv_width) and call["weight"].is_contiguous()
        assert call["bias"] is None and call["activation"] == "silu" and call["return_final_states"] is True
        assert history.shape == (2, channels, g.la_conv_width - 1) and history.is_contiguous() and history.dtype == torch.bfloat16
    for call, fed in zip(norms, operations):
        assert call["o"].shape == (140, g.la_value_heads, g.la_head_dim) and call["o"].dtype == torch.bfloat16 and call["o"].is_contiguous()
        assert call["z"].shape[0] == 140 and call["z"].dtype == torch.bfloat16
        assert call["weight"].shape == (g.la_head_dim,) and call["scale"].shape == (1,) and call["scale"].dtype == torch.float32
        assert call["codes"].shape == call["out"].shape == (140, width)
        assert call["codes"].dtype == torch.float8_e4m3fn and call["out"].dtype == torch.bfloat16
        assert fed["q"].shape == (140, g.la_key_heads, g.la_head_dim) and fed["output_final_state"] is True
    layers = [i for i, kind in enumerate(g.layer_kinds) if kind == LA]
    # the history behind the pass: the last columns of what the conv was handed, per sequence in its slot -- and so, at the first layer, whose
    # rows are the chain's, the history the chain leaves, byte for byte
    for i, call in zip(layers, convs):
        fed = torch.cat((call["initial_states"], call["x"]), dim=2)[:, :, 1 - g.la_conv_width :].transpose(1, 2)
        assert _same(passes.state.layers[i].conv_storage[1:], fed), f"layer {i}"
    assert _same(passes.state.layers[layers[0]].conv_storage, chain.state.layers[layers[0]].conv_storage)
    assert [row.key for row in configs.PROMPT_PROVIDERS[BLOCK]] == [GATES, KEY, RECURRENCE, CHAIN], "the table is as it was"


# ---------------------------------------------------------------------- what a call keeps
KEPT = ("conv", "normed", "gate_values")  # what the block hands the check of a pass beside its rows and codes: tensors of the rows of a pass


def _kept(session, sizes=None):
    """``(tokens per sequence, name)`` of every tensor of ``KEPT`` that the block of a plan of ``session`` holds: the plans
    of the pass sizes it has met (``sizes``: of those alone)."""
    plans = session.pass_plans if sizes is None else {tokens: session.pass_plans[tokens] for tokens in sizes}
    return sorted((tokens, name) for tokens, plan in plans.items() for name in KEPT if getattr(plan[BLOCK], name) is not None)


def test_a_plain_pass_keeps_none_of_what_the_check_of_a_pass_compares():
    """A session keeps the plan of every pass size it has met, with its blocks, across resets, and the block of the row
    hands the check of a pass three tensors of the rows of a call -- the conv's rows, the gated norm's rows, the gate
    values.  A pass that no check compares keeps none of them: prompts of 3, 5 and 7 tokens for two sequences, a reset
    behind each, leave three plans of the row whose blocks hold none of the three -- of the pass, or of the call on
    scratch operands that a plan's first use makes.  What the recurrence last returned (``rows``) is not one of the
    three: it stays with the block, and this test does not hold it."""
    sizes = (3, 5, 7)
    with _the_entries_are():
        decode, passes = _pair(2, 80)
        for tokens in sizes:
            passes.prefill(_prompts(2, tokens))
            passes.reset()
        assert all(passes.pass_plans[tokens].rows[BLOCK].key == KEY for tokens in sizes)
        assert len({id(passes.pass_plans[tokens][BLOCK]) for tokens in sizes}) == 3, "a block of its own a plan"
        assert _kept(passes, sizes) == [], "a plain pass keeps tensors of its rows for a comparison that nothing makes"


def test_a_checked_pass_is_handed_every_part_and_keeps_none_behind_the_comparison(monkeypatch):
    """The check of a pass has the block keep the three for the call it judges: every comparison is handed the rows, the
    codes, the conv's rows, the gated norm's rows and the gate values, and the lines of the block and of the gate
    values pass with their counts.  Behind the comparison the blocks hold none -- also where an entry declined the
    call the check was judging, or the comparison itself raised --, and a plain pass behind the check keeps none."""
    from model_samples import tie_out

    handed = []
    with _the_entries_are() as entries:
        real = entries.compared

        def recorded(self, out):
            parts = real(self, out)
            handed.append(tuple(part is not None for part in parts))
            return parts

        monkeypatch.setattr(entries, "compared", recorded)
        decode, passes = _pair(2, 80)
        checks = tie_out.prompt_checks(passes, decode, _prompts(2, 7))
        verdicts = _verdicts(checks)
        assert verdicts["blocks of a pass"] == verdicts["gate values"] == "PASS" and "112 values compared byte for byte, 0 differ" in _gate_line(checks)
        assert handed and set(handed) == {(True,) * 5}, f"every part of the row, in every comparison: {handed}"
        assert _kept(passes) == [], "behind the comparison the block has released what it compared"
        passes.reset()
        passes.prefill(_prompts(2, 5))
        assert _kept(passes) == [], "a plain pass behind a checked one"

    declines = []

    def norm(eps):
        entry = _norm()(eps)

        def declining(*operands):
            if declines:
                raise NotImplementedError("no route for these operands")
            return entry(*operands)

        return declining

    with _the_entries_are(norm=norm):  # the last entry of a call: the conv's rows and the gate values are made by then
        decode, passes = _pair(2, 80)
        passes.pass_plan(7)  # the plan's first use, a call on scratch operands, in front of the decline
        declines.append(True)
        with pytest.raises(RuntimeError, match=r"^cudnn\.GatedNormQuantPrefill declined the operands of this pass: no route for these operands$"):
            tie_out.prompt_checks(passes, decode, _prompts(2, 7))
        assert _kept(passes) == [], "a call that an entry declined under the check leaves nothing either"

    def raising(*operands, **named):
        raise ArithmeticError("planted: the comparison of the call does not end")

    with _the_entries_are():  # the block's call has ended and kept the three when the comparison raises
        decode, passes = _pair(2, 80)
        monkeypatch.setattr(tie_out.BlockTap, "_judge", staticmethod(raising))
        with pytest.raises(ArithmeticError, match="^planted: the comparison of the call does not end$"):
            tie_out.prompt_checks(passes, decode, _prompts(2, 7))
        assert _kept(passes) == [], "a comparison that raised leaves nothing either"


# ---------------------------------------------------------------------- the gate values
def test_a_pass_makes_the_gate_values_of_a_layer_in_one_call(monkeypatch):
    """A plain pass of 70 tokens for two sequences -- no check beside it -- calls the reference function of the beta /
    alpha projection (``torch_ref.gdn_gates``) ONCE a linear-attention layer, with every row of the pass, where the
    chain calls it once a token.  What that call returns is what the recurrence is handed: the beta logits first,
    then the alpha logits, rounded to bf16."""
    from model_samples.providers import torch_ref

    real, made, operations = torch_ref.gdn_gates, [], []

    def counted(hidden, p, acc):
        out = real(hidden, p, acc)
        made.append((hidden, out))
        return out

    with _the_entries_are(operation=_recurrence(operations)):
        decode, passes = _pair(2, 80)
        made.clear(), operations.clear()  # the plan's first use is a call of the block on scratch operands: not of the pass
        monkeypatch.setattr(torch_ref, "gdn_gates", counted)
        passes.prefill(_prompts(2, 70))
    g = passes.model.geometry
    heads = g.la_value_heads
    assert len(made) == 2, f"one call of the gate function a linear-attention layer of a pass, not one a token: {len(made)} calls"
    assert len(operations) == 2
    for (hidden, out), fed in zip(made, operations):
        assert hidden.shape == (140, g.hidden) and out.shape == (140, 2 * heads), "every row of the pass, sequence by sequence"
        assert _same(fed["beta"], out[:, :heads].to(torch.bfloat16)) and _same(fed["g"], out[:, heads:].to(torch.bfloat16))


def test_under_fp32_accumulation_a_pass_keeps_the_chains_calls_of_the_gate_function(monkeypatch, request):
    """One call over the rows of a pass gives the chain's bytes where the sums are fp64.  In fp32 the multiply sums a row's
    products to another bf16 value at another row count for a few values in ten thousand, so a run that accumulates in
    fp32 keeps the chain's calls: the same pass of 70 tokens for two sequences calls the function once a token and
    layer, one row a sequence, and hands the recurrence those values in the pass's row order -- the bytes the chain's
    call of the same rows rounds, where the pass leaves that rounding to one call a group of tokens.  The checks of such
    a pass say on the line of the gate values how the values were made, and hold them byte for byte all the same."""
    from model_samples import tie_out
    from model_samples.providers import torch_ref

    matmul = torch.backends.cuda.matmul
    if hasattr(matmul, "fp32_precision"):
        # a session of this precision sets it for the process: put back behind the test, by assignment.  The backend serves the
        # name through its accessors and keeps no attribute of that name, so a patch that restores by deleting cannot undo it
        request.addfinalizer(lambda kept=matmul.fp32_precision: setattr(matmul, "fp32_precision", kept))
    real, made, operations = torch_ref.gdn_gates, [], []

    def counted(hidden, p, acc, **how):  # ``how``: the pass leaves the function's rounding to one call a group of tokens
        made.append((hidden, real(hidden, p, acc), acc))  # what the chain's call of these rows returns, rounded as the chain rounds it
        return real(hidden, p, acc, **how)

    with _the_entries_are(operation=_recurrence(operations, acc=torch.float32)):
        decode, passes = _pair(2, 80, precision="ieee-fp32")
        made.clear(), operations.clear()  # the plan's first use is a call of the block on scratch operands: not of the pass
        with monkeypatch.context() as patched:
            patched.setattr(torch_ref, "gdn_gates", counted)
            passes.prefill(_prompts(2, 70))
        calls, fed = list(made), list(operations)
        passes.reset(fresh=True)
        checks = tie_out.prompt_checks(passes, decode, _prompts(2, 70))
    g = passes.model.geometry
    heads = g.la_value_heads
    assert len(calls) == 2 * 70, f"the chain's calls: one a token and linear-attention layer, not one a layer: {len(calls)} calls"
    assert all(hidden.shape == (2, g.hidden) and out.shape == (2, 2 * heads) and acc == torch.float32 for hidden, out, acc in calls)
    assert len(fed) == 2
    for layer, operands in enumerate(fed):
        of_layer = torch.stack([out for _, out, _ in calls[70 * layer : 70 * (layer + 1)]], dim=1).flatten(0, 1).to(torch.bfloat16)
        assert _same(operands["beta"], of_layer[:, :heads]) and _same(operands["g"], of_layer[:, heads:]), "sequence by sequence, in the pass's row order"
    assert _gate_line(checks) == (
        f"  gate values       {BLOCK}: the beta / alpha logits of 2 calls, each call's from the chain's function token by token as well (under this "
        "accumulation ONE call over the rows of a pass gives other bytes), against that function token by token at the decode step's shapes "
        "(ieee-fp32-accumulated): 1,120 values compared byte for byte, 0 differ    PASS"
    )


def _gate_line(checks):
    return next(line for line in checks.lines if line.startswith("  gate values  "))


def test_the_checks_of_a_pass_hold_the_gate_values_to_the_chains_byte_for_byte():
    """``tie_out.prompt_checks`` on a session whose passes run the row prints a line of its own, ``gate values``, behind
    the line of the block: the values the adapter made in one call a layer against the chain's -- the same function
    token by token at the decode step's shapes, which the twin keeps of the same call --, element for element, with
    the count of values compared: two calls of 140 rows and four logits a row here.  It is a line of bytes: no band
    stands behind it, and the band of the row says nothing of the gate values."""
    from model_samples import tie_out

    with _the_entries_are(conv=_conv(chain_rounding=True)):  # every part the chain's bytes: the pass as the run feeds it is the chain's too
        decode, passes = _pair(2, 80)
        checks = tie_out.prompt_checks(passes, decode, _prompts(2, 70))
    verdicts = _verdicts(checks)
    assert checks.ok and set(verdicts.values()) == {"PASS"} and checks.judged == 7, checks.text()
    names = list(verdicts)
    assert names == ["parts", "position", *BYTE_LINES, "blocks of a pass", "gate values", "hand-over"], names
    assert _gate_line(checks) == (
        f"  gate values       {BLOCK}: the beta / alpha logits of 2 calls, each call's from ONE call of the chain's function over the rows of its "
        "pass, against that function token by token at the decode step's shapes (fp64-accumulated): 1,120 values compared byte for byte, 0 differ    PASS"
    )
    assert "gate values" not in tie_out.BANDS["gdn_prompt_entries"], "a line of bytes of its own: the band of the row is as it was"


def _next_value(values):
    """One gate value moved to the bf16 value next to it, in place: one unit of its last bit."""
    values.view(torch.int16)[3, 1] += 1


def _exchanged_rows(values):
    """The gate values of two rows of a call exchanged, in place: a token's values at the token beside it."""
    values[[5, 6]] = values[[6, 5]]


def _halves_exchanged(values):
    """The beta and the alpha logits of every row exchanged, in place."""
    half = values.shape[1] // 2
    values.copy_(torch.cat((values[:, half:], values[:, :half]), dim=1))


#: a planted difference -> (what it does to the values of a call, the count of differing values the line must name -- a number, or the least
#: of them --, the verdicts of the two lines around it where they are pinned: ``blocks of a pass`` and ``hand-over``)
PLANTED = {
    "one value the bf16 value next to it": (_next_value, 2, ("PASS", "PASS")),
    "two rows exchanged": (_exchanged_rows, 16, None),
    "the beta and the alpha logits exchanged": (_halves_exchanged, (1_000,), ("FAIL", "FAIL")),
    "a value that is not a number": (lambda values: values[0, 0].fill_(float("nan")), 2, None),
}


@pytest.mark.parametrize("planted", sorted(PLANTED))
def test_a_planted_difference_of_the_gate_values_fails_their_line(planted):
    """The line ``gate values`` is seen failing.  The pass under it computes the chain's bytes in every part and passes
    every line -- the test above -- until a difference is planted in what the adapter's one call of the gate function
    returned: the line then fails by the count of values that differ, and the checks fail with it, while the seven
    lines of the held pass still pass (the chain's result goes on behind every call).  ONE value moved by one unit
    of its last bit, in every call, fails this line ALONE: the recurrence it feeds stays inside the operation's band
    and the logits inside theirs, so the line of the block and the hand-over pass -- the reason the gate values are
    held by their bytes."""
    import re

    from model_samples import tie_out

    spoil, differ, around = PLANTED[planted]
    with _the_entries_are(conv=_conv(chain_rounding=True), gates=spoil):
        decode, passes = _pair(2, 80)
        checks = tie_out.prompt_checks(passes, decode, _prompts(2, 70))
    verdicts = _verdicts(checks)
    assert not checks.ok and verdicts["gate values"] == "FAIL" and checks.judged == 7, checks.text()
    assert [verdicts[name] for name in ("parts", "position", *BYTE_LINES)] == ["PASS"] * 7, "the held pass is a pass of chains"
    line = _gate_line(checks)
    said = re.search(r": 1,120 values compared byte for byte, ([\d,]+) differ(; NON-FINITE VALUES)?    FAIL$", line)
    assert said, line
    counted = int(said.group(1).replace(",", ""))
    assert counted >= differ[0] if isinstance(differ, tuple) else counted == differ, line
    assert bool(said.group(2)) == (planted == "a value that is not a number"), line
    if around is not None:
        assert (verdicts["blocks of a pass"], verdicts["hand-over"]) == around, checks.text()


#: what a call hands the check of a pass in place of the 56 gate values it made (14 rows of four logits; the twin's chain keeps as many
#: of the call) -> (what is handed, the values the line counts of the two calls of the pass)
OTHER_COUNT = {
    "none": (lambda made: made[:0], 0),
    "fewer": (lambda made: made[:-1], 104),
    "more": (lambda made: torch.cat((made, made[:1])), 120),
}


@pytest.mark.parametrize("handed", sorted(OTHER_COUNT))
def test_gate_values_of_another_count_than_the_chains_fail_their_line(handed, monkeypatch):
    """The line ``gate values`` fails where a call hands the check gate values of another count than the chain made
    of the same call: fewer, more -- and none at all, which leaves nothing to compare and nothing that differs, so
    a count of what was handed alone reads it as a row that makes no gate values in one call.  The pass is the
    chain's in every byte here, so the line fails ALONE, by the count of the chain's values, and the checks with it."""
    from model_samples import tie_out

    cut, counted = OTHER_COUNT[handed]
    with _the_entries_are(conv=_conv(chain_rounding=True)) as entries:
        real = entries.compared

        def other_count(self, out):
            *parts, made = real(self, out)
            return (*parts, cut(made))

        monkeypatch.setattr(entries, "compared", other_count)
        decode, passes = _pair(2, 80)
        checks = tie_out.prompt_checks(passes, decode, _prompts(2, 7))
    verdicts = _verdicts(checks)
    assert not checks.ok and verdicts.get("gate values") == "FAIL", checks.text()
    assert {verdict for name, verdict in verdicts.items() if name != "gate values"} == {"PASS"}, checks.text()
    said = f": {counted:,} values compared byte for byte, {counted:,} differ; THE CHAIN MADE 112 VALUES OF ANOTHER SHAPE OR DTYPE    FAIL"
    assert _gate_line(checks).endswith(said), _gate_line(checks)


def test_the_twin_keeps_the_chains_gate_values_token_by_token(monkeypatch):
    """What the line compares with: the twin calls the chain's function once a token, with one row a sequence -- the
    decode step's shapes --, and keeps what those calls returned in the pass's row order, rounded to bf16."""
    from model_samples.providers import torch_ref

    with _the_entries_are():
        decode, passes = _pair(2, 80)
        block = passes.pass_plan(8)[BLOCK]
        twin = block.twin(passes.reference_pass_plan(8)[BLOCK])
    operands = block._scratch(2, 8)
    x, z, hidden, slot_ids, params, slots, tokens = operands
    generator = torch.Generator().manual_seed(5)
    for tensor in (x, z, hidden, params.conv_weight, params.ba_weight, slots.state[1:], slots.conv_storage[1:]):
        tensor.copy_(torch.randn(tensor.shape, generator=generator).to(tensor.dtype))
    # one gate value a cast through fp32 rounds the other way: 1 + 2**-8 + 2**-30 stands above the midpoint of two bf16 values by less
    # than half an fp32 unit (the beta logit of the first value head, in the first row of the pass)
    hidden[0].zero_()
    hidden[0, :3] = torch.tensor([1.0, 2.0**-8, 2.0**-30]).to(hidden.dtype)
    params.ba_weight[0].zero_()
    params.ba_weight[0, :3] = 1.0
    real, handed = torch_ref.gdn_gates, []

    def counted(rows, p, acc):
        handed.append(tuple(rows.shape))
        return real(rows, p, acc)

    monkeypatch.setattr(torch_ref, "gdn_gates", counted)
    block.conv = None
    twin(*operands)
    width = hidden.shape[1]
    assert handed.count((2, width)) == 2 * 8 and set(handed) == {(2, width)}, "the forced recurrence and the chain itself: one call a token each"
    monkeypatch.setattr(torch_ref, "gdn_gates", real)
    by_token = torch.stack([real(hidden.unflatten(0, (2, 8))[:, t], params, twin.acc) for t in range(8)], dim=1).flatten(0, 1).to(torch.bfloat16)
    assert twin.gate_values.shape == (16, 2 * params.value_heads) and twin.gate_values.dtype == torch.bfloat16 and _same(twin.gate_values, by_token)
    assert twin.acc != torch.float64 or twin.gate_values[0, 0].item() == 1.0078125, "the kept value is rounded once: a cast through fp32 gives 1.0"
    assert _same(block._gate_values(hidden, params), twin.gate_values), "one call over the rows of the pass: the same bytes on this host"


# ---------------------------------------------------------------------- the band and the checks of a pass
def test_the_checks_of_a_pass_with_the_row():
    """``tie_out.prompt_checks`` on a session whose passes run the row.  The seven lines are of a held pass -- the chain's
    result goes on behind every call, so they hold byte for byte although the conv's bytes are not the chain's --, and
    the block's line judges every part in its own entry's band, on the operands that entry was handed: the conv with
    one rounding is not the chain's conv in every byte, and the recurrence behind it is still at a ratio of zero,
    because it is held to the chain's recurrence on the block's own conv rows.  What the parts add up to against the
    chain's own rows is printed beside it and gates nothing."""
    from model_samples import tie_out

    with _the_entries_are():
        decode, passes = _pair(2, 80)
        checks = tie_out.prompt_checks(passes, decode, _prompts(2, 70))
    verdicts = _verdicts(checks)
    assert [verdicts[name] for name in ("parts", "position", *BYTE_LINES)] == ["PASS"] * 7 and checks.judged == 7, checks.text()
    assert verdicts["blocks of a pass"] == "PASS", checks.text()
    judged = _judged(checks)
    assert judged.endswith("[band: gdn_prompt_entries]  PASS"), judged
    assert int(judged.split()[1]) == 2, "one judged call a linear-attention layer"
    for said in (
        "conv: 0 of ",
        "; conv history equal; rows in front of the gated norm: rms ratio 0.00e+00 at the worst call; state in the slots of the sequences: rms ratio 0.00e+00 ",
        "(both against the chain's recurrence on the block's own conv rows); every other slot untouched; gated norm: 0 of ",
        "; the codes the static rule's of the entry's own rows, byte for byte; ",
        "; against the chain's own rows: rms ratio ",
    ):
        assert said in judged, (said, judged)
    stats = next(iter(checks.passes[0].stats.values())) if hasattr(checks, "passes") else None
    assert stats is None or stats.conv_elements > 0


def _off(tensor, at, by):
    tensor.view(-1)[at] = tensor.view(-1)[at] + by
    return tensor


DEFECTS = {
    "a conv element outside the conv's band": (
        dict(conv=lambda out, history: (_off(out, 5, 1.0), history)),
        "conv: 2 of 8,960 elements outside the conv's band",
    ),
    "a history that is not the chain's": (dict(conv=lambda out, history: (out, _off(history, 2, 1.0))), "conv history DIFFERS"),
    "rows of the recurrence a tenth off": (dict(operation=lambda rows, pool, slots: rows * 1.1), "rows in front of the gated norm: rms ratio 1.0"),
    "the state of one sequence a tenth off": (dict(operation=lambda rows, pool, slots: (pool[2].mul_(1.1), rows)[1]), "every other slot untouched"),
    "a write to the null slot": (dict(operation=lambda rows, pool, slots: (pool[0].add_(1.0), rows)[1]), "every other slot WRITTEN"),
    "a normed element three units off": (dict(norm=lambda out, codes: out.view(-1)[7:8].mul_(1.03)), "gated norm: 2 of 4,480 elements beyond one bf16 unit"),
    "a code that is not the rule's": (
        dict(norm=lambda out, codes: codes.view(-1)[3:4].bitwise_xor_(1)),
        "NOT THE STATIC RULE'S OF THE ENTRY'S OWN ROWS in 2 bytes",
    ),
    "a normed row that is not finite": (dict(norm=lambda out, codes: out[3].fill_(float("nan"))), "NON-FINITE VALUES"),
}


@pytest.mark.parametrize("defect", sorted(DEFECTS))
def test_a_defect_of_an_entry_fails_the_band_of_the_row(defect):
    """``gdn_prompt_entries``: a stand-in with one defect fails the block's line -- and with it ``blocks of a pass`` -- by
    what it did, while the seven lines of the held pass above it still pass byte for byte: the chain's result goes on
    behind every call.  One defect for each thing the band gates: a conv element, the history, the rows and the state
    of the recurrence, a slot of no sequence, a normed element, a code, a value that is not finite."""
    from model_samples import tie_out

    spoils, said = DEFECTS[defect]
    made = dict(conv=_conv, operation=_recurrence, norm=_norm)
    with _the_entries_are(**{part: made[part](spoil=spoil) for part, spoil in spoils.items()}):
        decode, passes = _pair(2, 80)
        checks = tie_out.prompt_checks(passes, decode, _prompts(2, 70))
    verdicts = _verdicts(checks)
    assert not checks.ok and verdicts["blocks of a pass"] == "FAIL" and checks.judged == 7, checks.text()
    assert [verdicts[name] for name in ("parts", "position", *BYTE_LINES)] == ["PASS"] * 7, "the held pass is a pass of chains"
    judged = _judged(checks)
    assert judged.endswith("[band: gdn_prompt_entries]  FAIL") and said in judged, judged


def test_the_band_judges_every_part_on_the_operands_its_entry_was_handed():
    """The judge of the band on written-out tensors.  A conv inside its band but not the reference's bytes passes, and
    the recurrence is held to the rows the twin made of the BLOCK'S conv rows (``forced_rows``), not to the chain's
    own rows -- those give the printed ratio.  The codes are held to the static rule on the bf16 rows the entry
    wrote, not to the chain's codes.  A twin that keeps no part at its entry's rounding points cannot judge the band."""
    from model_samples import tie_out
    from model_samples.weights import quantize_fp8

    stats = tie_out.BlockStats("gdn_prompt_entries")
    with pytest.raises(ValueError, match="the block's twin keeps none"):
        tie_out.BlockTap._judge(stats, (), (), [()], [()], 0, SimpleNamespace(slot_ids=None))
    rows = torch.ones(4, 2, 8, dtype=torch.bfloat16)
    conv_rows = torch.full((4, 32), 2.0, dtype=torch.bfloat16)
    normed = torch.full((4, 16), 0.5, dtype=torch.bfloat16)
    codes = quantize_fp8(normed, 0.25).codes
    pool, history = torch.ones(3, 2, 8, 8), torch.zeros(3, 3, 32, dtype=torch.bfloat16)
    gates = torch.arange(16, dtype=torch.float32).view(4, 4).to(torch.bfloat16)

    def twin(**changed):
        kept = dict(
            slot_ids=torch.tensor([1, 2], dtype=torch.int32),
            conv_rows=conv_rows,
            chain_conv=conv_rows,
            forced_rows=rows,
            forced_state=pool[1:],
            gate_values=gates,
            params=SimpleNamespace(out_scale_value=0.25),
            normed_of=lambda r: normed,
            codes_of=lambda r: codes,
        )
        return SimpleNamespace(**dict(kept, **changed))

    def judge(out, ref=(rows, codes), state=(pool, history), ref_state=(pool, history), **changed):
        stats = tie_out.BlockStats("gdn_prompt_entries")
        tie_out.BlockTap._judge(stats, (*out, gates) if len(out) == 4 else out, ref, [state], [ref_state], 3, twin(**changed))
        return stats

    exact = judge((rows, codes, conv_rows, normed))
    assert exact.ok and exact.conv_elements == 128 and exact.conv_outside == 0 and exact.outside == 0 and exact.not_of_out == 0
    # the gate values: counted byte for byte against the twin's, for a line of their own -- the band's verdict does not read them
    assert (exact.gate_values, exact.gate_values_differ, exact.gate_values_finite) == (16, 0, True)
    one_off = gates.clone()
    one_off.view(torch.int16)[2, 1] += 1
    moved = judge((rows, codes, conv_rows, normed, one_off))
    assert moved.ok and (moved.gate_values, moved.gate_values_differ) == (16, 1) and "gate values" not in moved.line()
    assert tie_out._gate_value_lines({"a block": exact}, "fp64")[0] and not tie_out._gate_value_lines({"a block": moved}, "fp64")[0]
    assert tie_out._gate_value_lines({"a block": tie_out.BlockStats("gdn_prompt_op")}, "fp64") == (True, []), "a row that makes none in one call: no line"
    other_shape = judge((rows, codes, conv_rows, normed, gates[:3]))
    assert (other_shape.gate_values, other_shape.gate_values_differ) == (12, 12), "values of another shape all differ"
    not_finite = judge((rows, codes, conv_rows, normed, gates), gate_values=gates * float("inf"))
    assert not not_finite.gate_values_finite and not tie_out._gate_value_lines({"a block": not_finite}, "fp64")[0]
    # a row whose adapter names a kernel's band for its gate values (``gate_values_band``): the same counts, and the values held within one
    # bf16 unit of the chain's -- one unit off passes, two units off, a NaN and an inf fail; a row that names none is held by its bytes, as above
    kernel = SimpleNamespace(gate_values_band="bf16_rounding")
    near_gate = judge((rows, codes, conv_rows, normed, one_off), block=kernel)
    assert (near_gate.gate_values, near_gate.gate_values_banded, near_gate.gate_values_banded_differ, near_gate.gate_values_outside) == (16, 16, 1, 0)
    assert near_gate.gate_values_units == 1.0 and tie_out._gate_value_lines({"a block": near_gate}, "fp64")[0], "one bf16 unit off: inside the band"
    two_off = gates.clone()
    two_off.view(torch.int16)[2, 1] += 2
    far_gate = judge((rows, codes, conv_rows, normed, two_off), block=kernel)
    assert (far_gate.gate_values_banded_differ, far_gate.gate_values_outside, far_gate.gate_values_units) == (1, 1, 2.0)
    assert not tie_out._gate_value_lines({"a block": far_gate}, "fp64")[0], "two bf16 units off: outside the band"
    for value in (float("nan"), float("inf")):
        unreal = gates.clone()
        unreal[1, 2] = value
        of_unreal = judge((rows, codes, conv_rows, normed, unreal), block=kernel)
        assert of_unreal.gate_values_outside == 1 and not of_unreal.gate_values_finite, value
        assert not tie_out._gate_value_lines({"a block": of_unreal}, "fp64")[0], value
    same_bytes = judge((rows, codes, conv_rows, normed, gates), block=kernel)
    assert (same_bytes.gate_values_banded, same_bytes.gate_values_banded_differ, same_bytes.gate_values_outside, same_bytes.gate_values_units) == (
        16,
        0,
        0,
        0.0,
    )
    assert (moved.gate_values_banded, moved.gate_values_outside) == (0, 0), "a row on the chain's function: no value is held in a band"
    with pytest.raises(ValueError, match="held byte for byte or in a kernel's band \\(bitwise, bf16_rounding\\); its adapter names 'bf16_unit'"):
        judge((rows, codes, conv_rows, normed, gates), block=SimpleNamespace(gate_values_band="bf16_unit"))
    # values of another count than the chain's 16 -- none at all included -- fail the line by the chain's count, whatever was counted of them
    for handed, counted in ((gates[:0], 0), (gates[:3], 12), (torch.cat((gates, gates[:1])), 20)):
        unlike = judge((rows, codes, conv_rows, normed, handed))
        assert not tie_out._gate_value_lines({"a block": unlike}, "fp64")[0], f"{counted} values handed where the chain made 16"
        assert unlike.ok and (unlike.gate_values, unlike.gate_values_differ, unlike.gate_values_unmatched) == (counted, counted, 16)
    assert exact.gate_values_unmatched == moved.gate_values_unmatched == not_finite.gate_values_unmatched == 0, "values of the chain's shape"
    for handed, kept in (((rows, codes, conv_rows, normed), gates), ((rows, codes, conv_rows, normed, gates), None)):
        with pytest.raises(ValueError, match="hands the check its rows, codes, conv rows, gated norm's rows and gate values"):
            tie_out.BlockTap._judge(
                tie_out.BlockStats("gdn_prompt_entries"), handed, (rows, codes), [(pool, history)], [(pool, history)], 3, twin(gate_values=kept)
            )
    # the conv: inside its band, another byte than the reference's -- and the chain's own conv is a printed share
    near = judge((rows, codes, conv_rows * 1.02, normed), chain_conv=conv_rows * 1.5)
    assert near.ok and near.conv_twin_equal == 0 and near.conv_chain_equal == 0 and 1.0 < near.conv_units < 8.0, near.line()
    far = judge((rows, codes, conv_rows * 1.05, normed))  # 0.1 from 2.0, where the band is 0.03 + 0.03 x 2.0
    assert not far.ok and far.conv_outside == 128 and "conv: 128 of 128 elements outside the conv's band" in far.line()
    # the recurrence: against the forced rows, whatever the chain's own rows are
    held = judge((rows, codes, conv_rows, normed), ref=(rows * 3.0, codes))
    assert held.ok and held.rows_rms == 0.0 and abs(held.chain_rows_rms - 2.0 / 3.0) < 1e-6
    assert "; against the chain's own rows: rms ratio 6.67e-01, state 0.00e+00 (printed, not gated); " in held.line()
    off = judge((rows * 1.5, codes, conv_rows, normed), normed_of=lambda r: normed)
    assert not off.ok and abs(off.rows_rms - 0.5) < 1e-6
    state_off = judge((rows, codes, conv_rows, normed), forced_state=pool[1:] * 2.0)
    assert not state_off.ok and abs(state_off.state_rms - 0.5) < 1e-6
    # the gated norm: one bf16 unit from the chain's of the block's own rows
    one_unit = normed.clone()
    one_unit[0, 0] = 0.5 + 2.0**-8  # the next bf16 value above 0.5
    assert judge((rows, quantize_fp8(one_unit, 0.25).codes, conv_rows, one_unit)).ok
    three = normed.clone()
    three[0, 0] = 0.5 + 3 * 2.0**-8
    beyond = judge((rows, quantize_fp8(three, 0.25).codes, conv_rows, three))
    assert not beyond.ok and beyond.outside == 1 and beyond.other_value == 1 and abs(beyond.worst_units - 3.0) < 1e-6
    # the codes: the static rule's of the entry's own rows -- the chain's codes of the same rows are a printed share
    other = codes.clone()
    other[1, 1] ^= 1
    wrong = judge((rows, other, conv_rows, normed))
    assert not wrong.ok and wrong.not_of_out == 1 and "NOT THE STATIC RULE'S OF THE ENTRY'S OWN ROWS in 1 bytes" in wrong.line()
    apart = judge((rows, codes, conv_rows, normed), codes_of=lambda r: other, ref=(rows, other))
    assert apart.ok and apart.own_equal_bytes == apart.equal_bytes == codes.numel() - 1
    # the pool and the history
    assert not judge((rows, codes, conv_rows, normed), ref_state=(pool, history + 1)).ok
    written = pool.clone()
    written[0] += 1.0
    assert not judge((rows, codes, conv_rows, normed), state=(written, history)).null_equal
    # the figures of the worst call stay, and what is not a number is outside
    nan = judge((rows, codes, conv_rows * float("nan"), normed))
    assert not nan.ok and not nan.finite and nan.conv_outside == 128
    assert exact.line().endswith("(printed, not gated)") and "layer 3" in exact.line()


def test_the_twin_keeps_every_part_and_leaves_the_chains_bytes():
    """``torch_ref.GdnPromptEntries``: its call returns the reference chain's codes and leaves the chain's state and
    history -- a held pass goes on as a pass of chains --, and it keeps the conv with one rounding, the chain's own
    conv, and the chain's recurrence on handed conv rows from the state the call started from, on a pool of its own.
    The conv with one rounding is the chain's conv wherever no product of a tap needed a rounding."""
    from model_samples.providers import torch_ref

    with _the_entries_are():
        decode, passes = _pair(2, 80)
        plan = passes.pass_plan(8)
        reference = passes.reference_pass_plan(8)[BLOCK]
        block = plan[BLOCK]
        twin, chain = block.twin(reference), reference
    assert type(twin) is torch_ref.GdnPromptEntries and twin.block is block and isinstance(chain, torch_ref.GdnPrompt)
    operands = block._scratch(2, 8)
    x, z, hidden, slot_ids, params, slots, tokens = operands
    generator = torch.Generator().manual_seed(3)
    for tensor in (x, z, hidden, params.conv_weight, params.ba_weight, slots.state[1:], slots.conv_storage[1:]):
        tensor.copy_(torch.randn(tensor.shape, generator=generator).to(tensor.dtype))
    before = [t.clone() for t in slots.tensors()]
    expected = chain(*operands)
    after = [t.clone() for t in slots.tensors()]
    for t, b in zip(slots.tensors(), before):
        t.copy_(b)
    block.conv = None  # no conv of the block's own: the twin's recurrence is fed its own conv rows
    out = twin(*operands)
    assert _same(out.codes, expected.codes) and all(_same(t, a) for t, a in zip(slots.tensors(), after)), "the chain's bytes"
    rows = 2 * 8
    assert twin.conv_rows.shape == twin.chain_conv.shape == (rows, x.shape[1]) and twin.forced_rows.shape == twin.rows.shape
    assert twin.forced_state.shape == slots.state[1:].shape and twin.conv_rows.dtype == torch.bfloat16
    # the chain's own conv, vectorised over the pass, is the conv the chain made token by token: its recurrence on it gives the chain's rows
    for t, b in zip(slots.tensors(), before):
        t.copy_(b)
    block.conv = twin.chain_conv
    twin(*operands)
    assert _same(twin.forced_rows, twin.rows) and _same(twin.forced_state, slots.state[1:]), "the chain's recurrence on the chain's conv rows"
    assert twin.normed_of(twin.rows).shape == (rows, z[0].numel()) and twin.normed_of(twin.rows).dtype == torch.bfloat16
    # one rounding against a rounding of every product: equal where the products are exact in bf16, and close everywhere
    assert float((twin.conv_rows.float() - twin.chain_conv.float()).abs().max()) < 0.25
    # two channels with the same taps, three tokens: token t reads its three history columns and its own row, weight column 3 on its own row
    small = SimpleNamespace(conv_weight=torch.tensor([[1.0, 2.0, 0.5, 4.0]] * 2, dtype=torch.bfloat16))
    token_rows = torch.tensor([[1.0, 1.0], [2.0, 2.0], [-3.0, -3.0]], dtype=torch.bfloat16)
    history = torch.tensor([[[0.5, -1.0, 2.0]] * 2], dtype=torch.bfloat16)
    one, each = (torch_ref.gdn_conv_rows(token_rows, history, small, 3, torch.float64, tap_rounding=flag) for flag in (False, True))
    sums = torch.tensor([0.5 - 2.0 + 1.0 + 4.0, -1.0 + 4.0 + 0.5 + 8.0, 2.0 + 2.0 + 1.0 - 12.0], dtype=torch.float64)
    assert _same(one, each) and _same(one, torch.nn.functional.silu(sums).to(torch.bfloat16).view(3, 1).repeat(1, 2))


# ---------------------------------------------------------------------- declines
def test_what_the_adapter_declines_and_how_an_entrys_decline_is_named():
    """Before the load the adapter declines a part of one token (a decode step) and an installation without one of the
    entries, each a ``NotImplementedError`` -- a SKIP -- that names what is missing.  In a pass, a typed decline of an
    entry is raised as the answer of THAT entry: the conv's, the operation's or the norm's."""
    from model_samples.blocks import DeviceFacts
    from model_samples.providers import fe
    from model_samples.qwen_dense import configs

    row = next(row for row in configs.PROMPT_PROVIDERS[BLOCK] if row.key == KEY)
    model = _tiny_model()
    block = fe.GdnPromptEntriesBlock(row, model, DeviceFacts((10, 0)), {"device": "cpu"})
    with pytest.raises(NotImplementedError, match="serves a prompt pass of two tokens per sequence or more"):
        block.check_support(1, 1)

    class Without(fe.GdnPromptEntriesBlock):
        missing = "conv"

        def _operation(self):
            return _recurrence()

        def _causal_conv(self):
            return None if self.missing == "conv" else _conv()

        def _norm_entry(self):
            return None if self.missing == "norm" else object

    lacking = Without(row, model, DeviceFacts((10, 0)), {"device": "cpu"})
    with pytest.raises(NotImplementedError, match=r"needs nvidia-cudnn-frontend with cudnn\.ops\.causal_conv1d with a history \(initial_states\); this is "):
        lacking._installed()
    lacking.missing = "norm"
    with pytest.raises(NotImplementedError, match=r"needs nvidia-cudnn-frontend with cudnn\.GatedNormQuantPrefill; this is "):
        lacking._installed()

    def declining(*args, **kwargs):
        raise NotImplementedError("no route for these operands")

    for part, name in (("conv", CONV), ("operation", OPERATION), ("norm", NORM)):
        stand_in = (lambda eps: declining) if part == "norm" else declining
        with _the_entries_are(**{part: stand_in}) as cls:
            served = cls(row, model, DeviceFacts((10, 0)), {"device": "cpu"})
            with pytest.raises(RuntimeError, match=rf"^{name} declined the operands of this pass: no route for these operands$".replace(".", r"\.")) as raised:
                served(*served._scratch(2, 4))
            assert isinstance(raised.value.__cause__, NotImplementedError) and served._declining() == name


# ---------------------------------------------------------------------- the kernel check of a pass
CONV_KERNEL = "kernel_cutlass__causal_conv1d_bulk_vec8_fwd_kernel_x"
CONV_KERNEL_SCALAR = "kernel_cutlass__causal_conv1d_bulk_fwd_kernel_x"
ENGINE = "cudnn_kernel_cutlass_frost_gdn_prefill_bf16_h16x48_d128"
NORM_KERNEL = "cudnn_kernel_cutlass_frost_gated_norm_quant_prefill_h48x128_bf16_e4m3_static_x"
CHAIN_KERNEL = "void at::native::(anonymous namespace)::elementwise_kernel<at::native::mul>(int)"
GATHER = "void at::native::(anonymous namespace)::indexSelectLargeIndex<float, int>(int)"


def _records(census, sites, change=None):
    """Launch records of one traced pass over ``sites``, written out: every call launches kernels of its block and is ended by
    the host read of the check; ``change(index, site, records, launch)`` alters the records of one call."""
    records, clock = [], [0.0]

    def launch(name, kind="kernel", size=None):
        clock[0] += 1.0
        return census.Launch(name, kind, clock[0], clock[0] + 0.5, bytes=size)

    for index, site in enumerate(sites):
        if site.block == "embedding":
            call = [launch(GATHER)]
        elif site.block == BLOCK:
            call = [launch(CONV_KERNEL), launch(CHAIN_KERNEL), launch(ENGINE), launch(ENGINE), launch(NORM_KERNEL)]
        else:
            call = [launch(CHAIN_KERNEL), launch(CHAIN_KERNEL)]
        if change is not None:
            call = change(index, site, call, launch)
        records += [*call, launch(f"{census.HOST_READ} (Device -> Pageable)", census.COPY, census.CALL_MARK_BYTES)]
    return records


def test_the_kernel_check_of_a_traced_pass_names_the_kernels_of_the_three_entries():
    """``census.TracedPass`` on a pass whose linear-attention calls run the row: the conv's and the recurrence's kernels are
    their operations' own choice -- at least one of each a call, named and counted on lines of their own, never gated
    --, and the norm's entry is one launch a call, held to that count.  A call fails by its name: without a kernel of
    the conv, with two launches of the norm or none, or with a kernel of the conv in a call of a chain."""
    from model_samples import census

    with _the_entries_are():
        _, passes = _pair(2, 80)
        plan = passes.pass_plans[passes.pass_chunk]
        sites = census.expected(plan, passes.pass_model)
        table = census.table(plan)
    assert [site.block for site in sites].count(BLOCK) == 2
    names = {CONV_KERNEL: "causal_conv1d", CONV_KERNEL_SCALAR: "causal_conv1d", ENGINE: "gdn_forward", NORM_KERNEL: "gated_norm_quant_prefill"}
    for name, kernel_id in names.items():
        assert census.canonical(census.Launch(name, "kernel", 0.0, 1.0)) == kernel_id, name
    assert census.ENGINE_AROUND == "cudnn_fe", "the conv's kernels are accepted in the calls of a row that declares them, and nowhere else"
    traced = census.TracedPass.of(sites, _records(census, sites))
    assert traced.judge() == (census.PASS, []), traced.judge()
    assert traced.summary().endswith("; 2 of 2 calls of an operation with an engine of its own launched its kernels")
    assert traced.details() == [
        f"{BLOCK} (layers 0, 2): its 2 operations with an engine of their own launched 3 kernels of cuDNN Frontend a call (printed, not gated)",
        f"  2 x {ENGINE!r}",
        f"  1 x {CONV_KERNEL!r}",
    ]
    first = next(index for index, site in enumerate(sites) if site.block == BLOCK)
    chain = next(index for index, site in enumerate(sites) if site.block == "add_norm_quantize")

    def judged(change):
        return census.TracedPass.of(sites, _records(census, sites, change=change)).judge()

    status, sentences = judged(lambda index, site, call, launch: [r for r in call if r.name != CONV_KERNEL] if index == first else call)
    assert status == census.FAIL and len(sentences) == 1 and "(causal_conv1d: none among 4 launches)" in sentences[0], sentences
    status, sentences = judged(lambda index, site, call, launch: [*call, launch(NORM_KERNEL)] if index == first else call)
    assert status == census.FAIL and sentences == [f"{sites[first].name}: 2 launches of gated_norm_quant_prefill where a call makes 1"]
    status, sentences = judged(lambda index, site, call, launch: [r for r in call if r.name != NORM_KERNEL] if index == first else call)
    assert status == census.FAIL and sentences == [f"{sites[first].name}: 0 launches of gated_norm_quant_prefill where a call makes 1"]
    status, sentences = judged(lambda index, site, call, launch: [*call, launch(CONV_KERNEL)] if index == chain else call)
    assert status == census.FAIL and sentences == [
        f"{sites[chain].name}: launched causal_conv1d ({CONV_KERNEL!r}), which the row of its block does not declare"
    ]
    status, sentences = judged(lambda index, site, call, launch: [launch(CONV_KERNEL_SCALAR) if r.name == CONV_KERNEL else r for r in call])
    assert status == census.PASS, "which of its two forward kernels the conv launches is its own choice"
    # the table of a plan says how the row's kernels are checked
    assert "name; its operations by name, at least one a call: their own plans, printed" in table
    assert "causal_conv1d, gdn_forward, gated_norm_quant_prefill, " in table


def test_the_first_line_of_the_kernel_check_counts_a_call_by_every_operation_with_an_engine():
    """The first line of the kernel check counts the calls of a row as the verdict judges them: a call of a row with two
    operations that have engines of their own is among those that launched their kernels where a kernel of EACH was
    launched.  A call without a kernel of the conv -- or without one of the recurrence -- fails the check by its name,
    and the line counts one call of two: the other operation's kernels in that call do not count it in."""
    from model_samples import census

    with _the_entries_are():
        _, passes = _pair(2, 80)
        sites = census.expected(passes.pass_plans[passes.pass_chunk], passes.pass_model)
    first = next(index for index, site in enumerate(sites) if site.block == BLOCK)
    line = "calls of an operation with an engine of its own launched its kernels"
    whole = census.TracedPass.of(sites, _records(census, sites))
    assert whole.judge() == (census.PASS, []) and whole.summary().endswith(f"; 2 of 2 {line}")
    for missing, kernel_id, others in ((CONV_KERNEL, "causal_conv1d", 2), (ENGINE, "gdn_forward", 1)):

        def without(index, site, call, launch, missing=missing):
            return [r for r in call if r.name != missing] if index == first else call

        traced = census.TracedPass.of(sites, _records(census, sites, change=without))
        status, sentences = traced.judge()
        assert status == census.FAIL and len(sentences) == 1 and f"({kernel_id}: none among {others + 2} launches)" in sentences[0], sentences
        assert traced.engine_launches(first) == others, "the other operation's kernels were launched in that call"
        assert traced.summary().endswith(f"; 1 of 2 {line}"), f"the verdict fails the call for {kernel_id}; the first line says: {traced.summary()}"
        assert not traced.engines_launched(first)
    assert all(whole.engines_launched(index) for index, site in enumerate(sites) if site.block == BLOCK)


# ---------------------------------------------------------------------- the row with the gate values on the bf16 multiply
def test_the_row_of_the_multiplys_gate_values_and_where_it_serves():
    """The first row of the block: the three entries of the row below it and, for the beta / alpha projection, the bf16
    multiply of a graph the sample builds under the numerical note ``BATCH_INVARIANT`` -- no multiply of a library is
    left in a call.  It claims what the row below it claims and the hidden width of the weight its multiply reads; the
    band of the row is the one of the row below (``gdn_prompt_entries``), and its adapter names the band its gate
    values are held in.  Where it does not serve -- another GPU class, another width -- the block is on a row below
    it by the table, which every run prints: nothing is chosen at run time."""
    from model_samples import blocks, providers, tie_out
    from model_samples.blocks import DeviceFacts
    from model_samples.providers import PYTORCH_CHAIN, fe, fe_graph
    from model_samples.qwen_dense import QwenDense, configs

    rows = configs.PROMPT_PROVIDERS[BLOCK]
    row, below = rows[0], rows[1]
    assert (row.key, below.key) == (GATES, KEY)
    assert (row.classes, row.stacks, row.sequences, row.tokens) == (("cc10.0",), configs.PROVIDER_STACKS, (1, None), (2, None))
    assert row.rows == (2, configs.PASS_ROWS), "the row's ceiling is the configuration's, never a number of the row"
    assert row.serves == f"2 to {configs.PASS_ROWS:,} rows, two tokens per sequence or more"
    assert row.widths == (("hidden", 5120), *below.widths), "the widths of the row below and the in features of the weight the multiply reads"
    assert row.band == below.band == "gdn_prompt_entries" and row.form == () and row.sites == () and row.batch_invariant == () and row.fallback == ""
    assert GATES in providers.KEYS and providers.factories()[GATES] is fe_graph.GdnPromptGraphGatesBlock
    assert providers.ENTRY_NAMES[GATES] == (
        "cudnn.ops.causal_conv1d, cudnn.linear_attention.gated_delta_net and cudnn.GatedNormQuantPrefill, one call each for the pass, with "
        "the beta / alpha projection on a cudnn.pygraph matmul of bf16 operands, numerical note BATCH_INVARIANT, one call for the pass as well"
    )
    assert not any(r.key == GATES for step_rows in configs.PROVIDERS.values() for r in step_rows), "no row of a step"
    block = fe_graph.GdnPromptGraphGatesBlock
    assert issubclass(block, fe.GdnPromptEntriesBlock) and block.state_args == (5,) and block.per_row == (0, 1, 2)
    assert [(k.id, k.origin, k.relation, k.launches) for k in block.kernels][:4] == [
        ("causal_conv1d", "cuDNN FE", "engine", None),
        ("gdn_forward", "cuDNN FE", "engine", None),
        ("gated_norm_quant_prefill", "cuDNN FE", "exact", 1),
        ("batch_invariant_gemm", "cuDNN FE", "engine", None),
    ]
    assert tuple(block.kernels[4:]) == tuple(PYTORCH_CHAIN), "around them PyTorch's own launches, and no multiply of a library"
    # what holds the gate values of each of the two rows: the name of a band the sample already has, one of the two the line knows
    assert (block.gate_values_band, fe.GdnPromptEntriesBlock.gate_values_band) == ("bf16_rounding", "bitwise")
    assert tie_out.GATE_VALUE_BANDS == ("bitwise", "bf16_rounding") and all(name in tie_out.BANDS for name in tie_out.GATE_VALUE_BANDS)
    assert fe_graph.BF16_BAND == "bf16_rounding" and tie_out.BANDS["bf16_rounding"] == "finite and within one bf16 rounding"
    assert _Multiply.entry == fe_graph.MatmulBf16Graph.entry

    published = QwenDense().pass_model()

    def selected(cc, stack, key=None, model=published):
        return blocks.select_row(BLOCK, rows, DeviceFacts(cc), 4, 256, stack, key, model).key

    for stack in configs.PROVIDER_STACKS:
        assert selected((10, 0), stack) == GATES and selected((10, 0), stack, key=KEY) == KEY, "the default; the row below by an override"
        for cc in ((9, 0), (10, 3), (10, 7), (12, 0)):  # a class the row does not name: the block is where the rows below it put it
            without = blocks.select_row(BLOCK, rows[1:], DeviceFacts(cc), 4, 256, stack, None, published).key
            assert selected(cc, stack) == without != GATES, f"compute capability {cc}: the row moves nothing there"
            with pytest.raises(NotImplementedError, match=rf"serves compute capability 10\.0; this device is {cc[0]}\.{cc[1]}"):
                selected(cc, stack, key=GATES)
        assert selected((9, 0), stack) == selected((12, 0), stack) == CHAIN, "a class no row above the chain names"
    assert selected((10, 0), "reference") == CHAIN
    with pytest.raises(NotImplementedError, match="serves hidden 5120, la_key_heads 16, la_value_heads 48, la_head_dim 128, la_conv_width 4; this model has"):
        selected((10, 0), "native", key=GATES, model=_tiny_model().pass_model())


@pytest.mark.parametrize("precision", ["fp64", "ieee-fp32"])
def test_a_pass_on_the_row_makes_the_gate_values_of_a_layer_in_one_call_of_the_bf16_multiply(precision, monkeypatch, request):
    """A plain pass of 70 tokens for two sequences on the row calls the bf16 multiply ONCE a linear-attention layer, with
    every row of the pass -- the normed rows as one contiguous bf16 block and the stored bf16 weight, each where it
    stands -- and hands the recurrence what that call returned: the beta logits first, then the alpha logits.  The
    chain's function is not called at all, whatever precision the reference accumulates in: the values are the
    kernel's."""
    from model_samples.providers import torch_ref

    matmul = torch.backends.cuda.matmul
    if precision != "fp64" and hasattr(matmul, "fp32_precision"):  # a session of this precision sets it for the process: put back by assignment
        request.addfinalizer(lambda kept=matmul.fp32_precision: setattr(matmul, "fp32_precision", kept))
    acc = torch.float64 if precision == "fp64" else torch.float32
    real, chain_calls, made, operations = torch_ref.gdn_gates, [], [], []

    def counted(*operands, **how):
        chain_calls.append(tuple(operands[0].shape))
        return real(*operands, **how)

    with _the_entries_are(operation=_recurrence(operations, acc=acc), key=GATES, multiply=_Multiply(made)):
        decode, passes = _pair(2, 80, key=GATES, precision=precision)
        made.clear(), operations.clear()  # the plan's first use is a call of the block on scratch operands: not of the pass
        with monkeypatch.context() as patched:
            patched.setattr(torch_ref, "gdn_gates", counted)
            passes.prefill(_prompts(2, 70))
        assert passes.pass_plan(70).rows[BLOCK].key == GATES and passes.pass_plan(70).rows[BLOCK].band == "gdn_prompt_entries"
    g = passes.model.geometry
    heads = g.la_value_heads
    assert chain_calls == [], f"a pass on this row makes no call of the chain's function: {len(chain_calls)} calls"
    assert len(made) == 2 and len(operations) == 2, "one call of the multiply a linear-attention layer of a pass"
    for call, fed in zip(made, operations):
        activation, weight = call["activation"], call["weight"]
        assert activation.shape == (140, g.hidden) and activation.dtype == torch.bfloat16 and activation.is_contiguous(), "every row of the pass"
        assert weight.shape == (2 * heads, g.hidden) and weight.dtype == torch.bfloat16 and weight.is_contiguous(), "the weight as it is stored"
        out = (activation.double() @ weight.double().T).to(torch.bfloat16)
        assert _same(fed["beta"], out[:, :heads]) and _same(fed["g"], out[:, heads:])


def test_the_recurrence_reads_q_k_and_v_as_columns_of_the_convs_rows_on_the_row_of_the_multiply():
    """The same pass on both rows of the entries.  The row below hands the recurrence three contiguous copies of the
    queries, keys and values; this row hands it three views of the ONE block the conv returned -- its rows at the
    conv's pitch, the three column ranges where they stand -- and copies nothing.  The operation states that it reads
    a column slice of a wider per-token buffer whose token pitch and column offset are multiples of 16 bytes: both are
    at the published widths and at this model's.  What the recurrence is handed is the same value for value, and
    the two passes leave the same state and history in every linear-attention layer, byte for byte."""
    from model_samples.qwen_dense import QwenDense

    handed, sessions = {}, {}
    for key in (GATES, KEY):
        operations = []
        with _the_entries_are(operation=_recurrence(operations), key=key, multiply=_Multiply()):
            decode, passes = _pair(2, 80, key=key)
            operations.clear()  # the plan's first use is a call of the block on scratch operands: not of the pass
            passes.prefill(_prompts(2, 70))
        handed[key], sessions[key] = operations, passes
    g = sessions[GATES].model.geometry
    dim, keys = g.la_head_dim, g.la_key_heads * g.la_head_dim
    channels = (2 * g.la_key_heads + g.la_value_heads) * dim
    assert len(handed[GATES]) == len(handed[KEY]) == 2
    for fed in handed[GATES]:
        q, k, v = fed["q"], fed["k"], fed["v"]
        assert q.shape == k.shape == (140, g.la_key_heads, dim) and v.shape == (140, g.la_value_heads, dim)
        assert len({each.untyped_storage().data_ptr() for each in (q, k, v)}) == 1, "one block under all three: the conv's rows"
        assert [each.stride() for each in (q, k, v)] == [(channels, dim, 1)] * 3, "a row of an operand is a row of the conv: the conv's pitch"
        assert [each.storage_offset() - q.storage_offset() for each in (q, k, v)] == [0, keys, 2 * keys], "the three column ranges where they stand"
        assert not any(each.is_contiguous() for each in (q, k, v)), "views: none is a block of its own"
    for fed in handed[KEY]:
        q, k, v = fed["q"], fed["k"], fed["v"]
        assert all(each.is_contiguous() for each in (q, k, v)) and len({each.untyped_storage().data_ptr() for each in (q, k, v)}) == 3, "three copies"
    for mine, theirs in zip(handed[GATES], handed[KEY]):
        assert all(_same(mine[name], theirs[name]) for name in ("q", "k", "v", "g", "beta")), "the same operands, value for value"
    layers = [i for i, kind in enumerate(g.layer_kinds) if kind == LA]
    for i in layers:
        mine, theirs = sessions[GATES].state.layers[i], sessions[KEY].state.layers[i]
        assert all(_same(a, b) for a, b in zip(mine.tensors(), theirs.tensors())), f"layer {i}: the state and the history behind the pass"
    # the operation's statement of a column slice: the token pitch and the column offsets in bytes, multiples of 16
    for geometry in (QwenDense().geometry, g):
        pitch = (2 * geometry.la_key_heads + geometry.la_value_heads) * geometry.la_head_dim * 2  # bf16: two bytes a value
        offsets = (geometry.la_key_heads * geometry.la_head_dim * 2, 2 * geometry.la_key_heads * geometry.la_head_dim * 2)
        assert pitch % 16 == 0 and all(offset % 16 == 0 for offset in offsets), (pitch, offsets)
    full = QwenDense().geometry
    assert ((2 * full.la_key_heads + full.la_value_heads) * full.la_head_dim * 2, full.la_key_heads * full.la_head_dim * 2) == (20480, 4096)


def test_a_plan_on_a_device_has_the_multiply_build_its_graph_before_the_blocks_first_call():
    """While a run is planned on a device the adapter has the multiply build the graph of the plan's rows and of the
    weight's shape -- 2 V out features, the hidden width in -- and then makes the block's own first use: a call on
    scratch operands, which reaches the multiply at those rows.  A call never builds, so the graph is there first.
    A plan on stated device facts builds nothing and calls nothing."""
    from model_samples.blocks import DeviceFacts
    from model_samples.qwen_dense import configs

    order = []

    class Ordered(_Multiply):
        def first_use(self, device, rows, n, k, owner):
            order.append(("build", str(device), rows, n, k))

        def __call__(self, activation, weight):
            order.append(("call", *activation.shape))
            return super().__call__(activation, weight)

    row = next(row for row in configs.PROMPT_PROVIDERS[BLOCK] if row.key == GATES)
    model = _tiny_model()
    g = model.geometry
    with _the_entries_are(key=GATES, multiply=Ordered()) as cls:
        cls(row, model, DeviceFacts((10, 0)), {"device": "cpu"}).first_use(2, 70)
        assert order == [], "stated device facts: nothing is built and nothing launched"
        cls(row, model, dataclasses.replace(DeviceFacts((10, 0)), total_bytes=1 << 30), {"device": "cpu"}).first_use(2, 70)
    assert order == [("build", "cpu", 140, 2 * g.la_value_heads, g.hidden), ("call", 140, g.hidden)], order


def _toward_zero(steps):
    """-> a change of the values of a call, in place: the value of the largest magnitude moved ``steps`` bf16 values toward
    zero.  A bf16 unit of the band is the step at the larger magnitude of the two values, never below 2**-8 of the
    call's largest: at that value a step is one unit."""

    def spoil(values):
        if bool(values.any()):  # not the zero rows of a plan's first use
            values.view(torch.int16).view(-1)[values.float().abs().argmax()] -= steps

    return spoil


def _first_is(value):
    def spoil(values):
        values[0, 0] = value

    return spoil


#: what is planted in the values the multiply returned for a call -> (the change, the verdict of the line, the values outside the band and
#: those of another byte than the chain's in the two calls of the pass, what the line says of the largest distance)
IN_THE_BAND = {
    "the multiply's own values": (None, "PASS", 0, 0, lambda units: units == "0"),
    "one value one bf16 unit off": (_toward_zero(1), "PASS", 0, 2, lambda units: 0.0 < float(units) <= 1.0),
    "one value two bf16 units off": (_toward_zero(2), "FAIL", 2, 2, lambda units: 1.0 < float(units) <= 2.0),
    "a value that is not a number": (_first_is(float("nan")), "FAIL", 2, 2, lambda units: units == "nan"),
    "a value that is infinite": (_first_is(float("inf")), "FAIL", 2, 2, lambda units: units == "inf"),
}


@pytest.mark.parametrize("planted", sorted(IN_THE_BAND))
def test_the_gate_values_of_the_multiply_are_held_in_its_band_and_the_band_bites(planted):
    """The line ``gate values`` of a pass on the row holds the kernel's values to the chain's, token by token, in the band
    of every multiply that rounds once (``bf16_rounding``): each value finite and within one bf16 unit.  The stand-in
    multiply sums in fp64, so its values are the chain's bytes and the line passes with nothing outside the band
    and no other byte.  Then one value of each call is moved: ONE unit off still passes -- that is the band, and the
    line prints the two values of another byte --; TWO units off fails by the count outside the band; a NaN and an
    inf fail by that count and by name.  The seven lines of the held pass pass in every cell: the chain's result goes
    on behind every call."""
    import re

    from model_samples import tie_out

    spoil, verdict, outside, differ, distance = IN_THE_BAND[planted]
    with _the_entries_are(conv=_conv(chain_rounding=True), key=GATES, multiply=_Multiply(spoil=spoil)):
        decode, passes = _pair(2, 80, key=GATES)
        checks = tie_out.prompt_checks(passes, decode, _prompts(2, 70))
    verdicts = _verdicts(checks)
    assert list(verdicts) == ["parts", "position", *BYTE_LINES, "blocks of a pass", "gate values", "hand-over"] and checks.judged == 7, checks.text()
    assert [verdicts[name] for name in ("parts", "position", *BYTE_LINES)] == ["PASS"] * 7, "the held pass is a pass of chains"
    line = _gate_line(checks)
    assert line.startswith(
        f"  gate values       {BLOCK}: the beta / alpha logits of 2 calls, each call's from ONE call of cuDNN Frontend's bf16 multiply over the rows of its "
        "pass (fp32 sums, one rounding), against the chain's function token by token at the decode step's shapes (fp64-accumulated): 1,120 values "
        "compared in the band bf16_rounding (finite and within one bf16 rounding), "
    ), line
    said = re.search(
        r"\), ([\d,]+) outside it; ([\d,]+) are another byte than the chain's, the largest distance (\S+) bf16 units(; NON-FINITE VALUES)?    (PASS|FAIL)$",
        line,
    )
    assert said and "byte for byte" not in line, line
    assert (said.group(5), int(said.group(1)), int(said.group(2))) == (verdict, outside, differ) and distance(said.group(3)), line
    assert bool(said.group(4)) == (planted in ("a value that is not a number", "a value that is infinite")), line
    assert verdicts["gate values"] == verdict and checks.ok == (verdict == "PASS"), checks.text()
    if planted == "the multiply's own values":
        assert line.endswith("0 outside it; 0 are another byte than the chain's, the largest distance 0 bf16 units    PASS"), line


def test_one_bf16_unit_fails_the_line_of_the_row_whose_gate_values_are_the_chains_function():
    """The other side of the same change: on the row below, whose gate values are one call of the chain's own function,
    the line is a line of bytes as it was -- the value that passes the band of the kernel's row above fails here, by
    the count of values that differ.  One line changed its rule, for the row whose values a kernel makes."""
    import re

    from model_samples import tie_out

    with _the_entries_are(conv=_conv(chain_rounding=True), gates=_toward_zero(1)):
        decode, passes = _pair(2, 80)
        checks = tie_out.prompt_checks(passes, decode, _prompts(2, 70))
    verdicts = _verdicts(checks)
    assert not checks.ok and verdicts["gate values"] == "FAIL", checks.text()
    assert re.search(r": 1,120 values compared byte for byte, 2 differ    FAIL$", _gate_line(checks)) and "bf16_rounding" not in _gate_line(checks)


def test_a_decline_of_the_multiply_is_named_by_the_multiply():
    """In a pass, a typed decline of the bf16 multiply is raised as the answer of the multiply, by its own name -- as
    a decline of each of the three entries is by that entry's."""
    from model_samples.blocks import DeviceFacts
    from model_samples.qwen_dense import configs

    class Declining(_Multiply):
        def __call__(self, activation, weight):
            raise NotImplementedError("no plan for these operands")

    row = next(row for row in configs.PROMPT_PROVIDERS[BLOCK] if row.key == GATES)
    with _the_entries_are(key=GATES, multiply=Declining()) as cls:
        served = cls(row, _tiny_model(), DeviceFacts((10, 0)), {"device": "cpu"})
        said = r"^cudnn\.pygraph matmul of bf16 operands, numerical note BATCH_INVARIANT declined the operands of this pass: no plan for these operands$"
        with pytest.raises(RuntimeError, match=said) as raised:
            served(*served._scratch(2, 4))
        assert isinstance(raised.value.__cause__, NotImplementedError) and served._declining() == _Multiply.entry


def _graph_package():
    """A stand-in for the installed package as far as the adapter's own multiply reads it (``fe_graph.MatmulBf16Graph``): a
    graph that is planned on the engine the row is held to and executes the reference multiply on the tensors it is
    handed.  ``handed`` keeps the shape of the rows of every execute."""
    from model_samples.providers import fe_graph

    package = SimpleNamespace(
        __version__="a stand-in",
        data_type=SimpleNamespace(FLOAT="FLOAT", BFLOAT16="BFLOAT16"),
        numerical_note=SimpleNamespace(BATCH_INVARIANT="BATCH_INVARIANT"),
        cudnnGraphNotSupportedError=type("NotSupported", (Exception,), {}),
        handed=[],
    )

    class Product:
        def set_output(self, flag):
            return self

        def set_data_type(self, kind):
            return self

    class Graph:
        selected_engine = SimpleNamespace(name=fe_graph.ENGINE)

        def __init__(self, **kinds):
            self.out = Product()

        def tensor(self, name, dim, stride, data_type):
            return name

        def matmul(self, A, B):
            return self.out

        def select_numeric_notes(self, notes):
            return None

        def build(self):
            return None

        def get_workspace_size(self):
            return 0

        def execute(self, pack, workspace):
            package.handed.append(tuple(pack["activation"].shape))
            pack[self.out].copy_((pack["activation"].double() @ pack["weight"].double()).to(torch.bfloat16))

    package.pygraph = Graph
    return package


def test_a_block_of_the_row_is_held_to_the_rows_of_its_plan_where_the_graph_of_another_plan_exists(monkeypatch):
    """The graphs of the bf16 multiply are a cache of the process, which outlives the block that built them.  The
    multiply of a block serves the rows the block's plan was checked for (``check_support``) and no other count: a
    block of the plan of another pass, and one no plan checked, called at the rows of a graph ANOTHER block's plan
    built, are a ``ValueError`` of the multiply that names both counts -- as a block at its own rows is whose graph
    no first use built.  None of them launches the graph or builds one."""
    from model_samples.blocks import DeviceFacts
    from model_samples.providers import fe_graph
    from model_samples.qwen_dense import configs

    package = _graph_package()

    class OnAStandIn(fe_graph.MatmulBf16Graph):
        def _cudnn(self):
            return package

        def _on(self, device):
            return contextlib.nullcontext()

    monkeypatch.setattr(fe_graph, "_BF16_GRAPHS", {})  # the cache of the process: this cell starts with none and leaves none
    row = next(row for row in configs.PROMPT_PROVIDERS[BLOCK] if row.key == GATES)
    model = _tiny_model()
    shape = (2 * model.geometry.la_value_heads, model.geometry.hidden)
    stated, on_a_device = DeviceFacts((10, 0)), dataclasses.replace(DeviceFacts((10, 0)), total_bytes=1 << 30)
    with _the_entries_are(key=GATES) as cls:

        class WithItsMultiply(cls):  # the stand-ins of the three entries; the multiply is the adapter's own, on the stand-in package
            def _gates(self):
                if self._multiply is None:
                    self._multiply = OnAStandIn()
                return self._multiply

        def block(facts, plan=None):
            made = WithItsMultiply(row, model, facts, {"device": "cpu"})
            if plan is not None:
                made.check_support(*plan)
                made.first_use(*plan)
            return made

        builder = block(on_a_device, plan=(2, 70))  # the plan of a pass of 140 rows builds the graph of 140 rows and calls it once
        assert list(fe_graph._BF16_GRAPHS) == [("cpu", 140, *shape)] and package.handed == [(140, shape[1])]
        builder(*builder._scratch(2, 70))
        assert package.handed == [(140, shape[1])] * 2, "a call at the rows of its own plan is served"
        said = "is one graph per row count, built with the plan of its pass; this multiply is of the plan of {} and is called with {} rows x weight "
        other = block(stated, plan=(2, 4))  # the plan of a pass of 8 rows on stated device facts: nothing built
        with pytest.raises(ValueError, match=said.format("a pass of 8 rows", 140)):
            other(*other._scratch(2, 70))  # the graph of 140 rows is in the process: it is another plan's
        unchecked = block(on_a_device)
        with pytest.raises(ValueError, match=said.format("no pass", 140)):
            unchecked(*unchecked._scratch(2, 70))
        with pytest.raises(ValueError, match=said.format("a pass of 8 rows", 8)):
            other(*other._scratch(2, 4))  # its own rows: no first use built that graph, and a call builds none
        assert package.handed == [(140, shape[1])] * 2 and list(fe_graph._BF16_GRAPHS) == [("cpu", 140, *shape)], "no refused call launched or built a graph"


def test_a_dropped_plan_frees_the_block_of_the_row_and_the_rows_it_keeps_without_a_cyclic_collection(monkeypatch):
    """A plan owns its blocks; the block of this row owns its bf16 multiply and keeps the rows its recurrence last
    returned until a later call replaces them (``release`` leaves them) -- ``[rows, V, D]`` bf16 on the device of the
    pass.  Nothing the block owns refers back to it, so a plan that is dropped frees the block, its multiply and
    those rows by reference count: with the interpreter's cyclic collector off, a weak reference to each is dead as
    soon as the plan is gone.  The block here makes its multiply itself, as it does in a run, on a stand-in package."""
    import gc
    import weakref

    from model_samples import blocks
    from model_samples.providers import fe_graph
    from model_samples.qwen_dense import configs

    package = _graph_package()

    class OnAStandIn(fe_graph.MatmulBf16Graph):
        def _cudnn(self):
            return package

        def _on(self, device):
            return contextlib.nullcontext()

    monkeypatch.setattr(fe_graph, "_BF16_GRAPHS", {})  # the cache of the process: this cell starts with none and leaves none
    monkeypatch.setattr(fe_graph, "MatmulBf16Graph", OnAStandIn)  # what the adapter's own ``_gates`` makes
    row = next(row for row in configs.PROMPT_PROVIDERS[BLOCK] if row.key == GATES)
    facts = dataclasses.replace(blocks.DeviceFacts((10, 0)), total_bytes=1 << 30)
    with _the_entries_are(key=GATES) as cls:

        class WithItsMultiply(cls):  # the stand-ins of the three entries; the multiply is made and kept by the adapter's own statement
            _gates = fe_graph.GdnPromptGraphGatesBlock._gates

        made = WithItsMultiply(row, _tiny_model(), facts, {"device": "cpu"})
        made.check_support(2, 70)
        plan = blocks.Plan({BLOCK: made}, {BLOCK: row}, {}, facts, 2, 70, "reference", None, "this cell")
        plan.first_use()  # the graph of the plan's rows, then the block's call on scratch operands: it keeps what the recurrence returned
        assert type(made._multiply) is OnAStandIn and package.handed == [(140, made.model.geometry.hidden)] and made.rows is not None
        held = {"the block": weakref.ref(made), "its multiply": weakref.ref(made._multiply), "the rows it keeps": weakref.ref(made.rows)}
        del made
        collecting = gc.isenabled()
        gc.disable()  # held until the references are read: no collection of the interpreter can free a cycle in between
        try:
            del plan
            alive = [name for name, reference in held.items() if reference() is not None]
        finally:
            if collecting:
                gc.enable()
    assert not alive, f"alive behind the plan with no cyclic collection made: {alive}"


def _every_value_one_step(values):
    """A change of the values of a call, in place: every value that is not zero moved ONE bf16 value, up and down in
    turn -- each of them inside the band of the row whose values a kernel makes."""
    bits = values.view(torch.int16).view(-1)
    bits += torch.where(torch.arange(bits.numel()) % 2 == 0, 1, -1).to(torch.int16) * (values.view(-1) != 0).to(torch.int16)


def test_the_recurrence_of_the_row_of_the_multiply_is_judged_on_the_gate_values_it_was_handed():
    """Every part of the row is judged on the operands its entry was handed.  The recurrence of this row is handed the
    KERNEL's gate values, so the chain's recurrence its two ratios are taken against is fed those values, as it is
    fed the block's own conv rows: with every gate value of a call one bf16 value off -- inside the band of the line
    ``gate values``, which counts every one of them against the chain's OWN values -- the ratios of the recurrence
    are what they are with the multiply's own values.  The 2e-2 of that line is the operation's band on its own
    operands and takes up no difference of the gate values; what the moved values add up to behind the block is the
    hand-over's to judge, and it does."""
    import re

    from model_samples import tie_out

    def run(spoil):
        with _the_entries_are(conv=_conv(chain_rounding=True), key=GATES, multiply=_Multiply(spoil=spoil)):
            decode, passes = _pair(2, 80, key=GATES)
            checks = tie_out.prompt_checks(passes, decode, _prompts(2, 70))
        judged = _judged(checks)
        return checks, re.findall(r"rms ratio ([0-9.e+-]+)", judged)[:2], judged.rsplit("  ", 1)[-1]

    clean, own, verdict = run(None)
    assert clean.ok and verdict == "PASS" and len(own) == 2, clean.text()
    moved, ratios, verdict = run(_every_value_one_step)
    line = _gate_line(moved)
    assert line.endswith("0 outside it; 1,120 are another byte than the chain's, the largest distance 1 bf16 units    PASS"), line
    assert (ratios, verdict) == (own, "PASS"), f"the recurrence's ratios moved with the gate values: {own} -> {ratios}"
    verdicts = _verdicts(moved)
    assert verdicts["blocks of a pass"] == "PASS" and verdicts["hand-over"] == "FAIL" and not moved.ok, moved.text()


GEMM_KERNEL = "cudnn_kernel_cutlass_kernel_cudnngemmbatch_invariant_quantizedkernelBlockGemm_object_at__TiledMMA_ThrLayoutVMNK21111000_PermutationMNK____"
SCALED_GEMM_KERNEL = GEMM_KERNEL.replace("kernelBlockGemm_", "kernelScaledBlockGemm_")


def test_the_kernel_check_of_a_traced_pass_holds_a_call_of_the_row_to_a_kernel_of_its_multiply():
    """``census.TracedPass`` on a pass whose linear-attention calls run the row of the multiply: the row declares three
    operations with an engine of their own -- the conv, the recurrence and the multiply -- and a call is held to at
    least one kernel of each, by name.  The kernel of the bf16 multiply is its engine's by its name, as the kernel
    of the multiply on scaled 8-bit operands is.  A call without it fails by the call's name and the engine's; and
    on the row below, which declares no such engine, the same kernel in a call fails that call: which row made the
    gate values of a pass is in its launch records."""
    from model_samples import census

    plans = {}
    for key in (GATES, KEY):
        with _the_entries_are(key=key, multiply=_Multiply()):
            _, passes = _pair(2, 80, key=key)
            plans[key] = census.expected(passes.pass_plans[passes.pass_chunk], passes.pass_model)
    for name in (GEMM_KERNEL, SCALED_GEMM_KERNEL):
        assert census.canonical(census.Launch(name, "kernel", 0.0, 1.0)) == "batch_invariant_gemm", name
    assert census.canonical(census.Launch(GEMM_KERNEL.replace("kernelBlockGemm_", "kernelOtherGemm_"), "kernel", 0.0, 1.0)) != "batch_invariant_gemm"

    def with_the_multiply(index, site, call, launch):
        return [call[0], launch(GEMM_KERNEL), *call[1:]] if site.block == BLOCK else call

    sites = plans[GATES]
    engines = [kernel.id for kernel in next(site for site in sites if site.block == BLOCK).kernels if kernel.relation == "engine"]
    assert engines == ["causal_conv1d", "gdn_forward", "batch_invariant_gemm"]
    traced = census.TracedPass.of(sites, _records(census, sites, change=with_the_multiply))
    assert traced.judge() == (census.PASS, []), traced.judge()
    assert traced.summary().endswith("; 2 of 2 calls of an operation with an engine of its own launched its kernels")
    assert traced.details()[0] == (
        f"{BLOCK} (layers 0, 2): its 3 operations with an engine of their own launched 4 kernels of cuDNN Frontend a call (printed, not gated)"
    )
    assert any(each.startswith("  1 x 'cudnn_kernel_cutlass_kernel_cudnngemmbatch_invariant_quantizedkernelBlockGemm_") for each in traced.details())
    without = census.TracedPass.of(sites, _records(census, sites))  # the records of a pass on the row below: no kernel of the multiply
    status, sentences = without.judge()
    assert status == census.FAIL and len(sentences) == 2 and all("(batch_invariant_gemm: none among 5 launches)" in each for each in sentences), sentences
    assert without.summary().endswith("; 0 of 2 calls of an operation with an engine of its own launched its kernels")
    below = plans[KEY]
    status, sentences = census.TracedPass.of(below, _records(census, below, change=with_the_multiply)).judge()
    assert status == census.FAIL and len(sentences) == 2, sentences
    assert all("launched batch_invariant_gemm (" in each and each.endswith(", which the row of its block does not declare") for each in sentences), sentences


# ---------------------------------------------------------------------- the row of the multiply: every operand of a call where it stands
STATES = {"one token a sequence": 1, "several tokens a sequence": 6}  # the tokens per sequence of a state: a plain run, a run with draft tokens


def _watched(tensor):
    """``tensor`` as one that keeps the name of every function of torch it -- or anything made of it -- is handed to: a
    cast, an index, a comparison, a read of a value on the host (``item``, ``tolist``, ``cpu``, ``numpy``), and the
    read of an attribute, by the attribute's name (``.shape``: a fact the host holds, no read of a value).  ->
    ``(the tensor, the names so far)``."""
    seen = []

    class Watched(torch.Tensor):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            name = getattr(func, "__name__", str(func))
            seen.append(f".{getattr(func.__self__, '__name__', '?')}" if name == "__get__" else name)
            return super().__torch_function__(func, types, args, kwargs)

    return tensor.as_subclass(Watched), seen


def _seeded_state(tokens, sequences=3, seed=7):
    """A state of the tiny model as a session makes it (``state.DecodeState``) at ``tokens`` tokens per sequence, on the
    CPU, with seeded values in every slot and column of the pools of its linear-attention layers -- the null slot and
    the columns of the later tokens included --, so that a byte a call must not write shows when it is written.  ->
    ``(model, state, the index of its first linear-attention layer)``."""
    from model_samples.state import DecodeState

    model = _tiny_model()
    state = DecodeState(model.geometry.layer_kinds, sequences, 80, model.state_shapes(), "cpu", tokens)
    generator = torch.Generator().manual_seed(seed)
    for layer, kind in zip(state.layers, model.geometry.layer_kinds):
        if kind == LA:
            layer.state.copy_(torch.randn(layer.state.shape, generator=generator))
            layer.conv_storage.copy_(torch.randn(layer.conv_storage.shape, generator=generator).to(torch.bfloat16))
    return model, state, model.geometry.layer_kinds.index(LA)


def _seeded_call(block, sequences, tokens, seed):
    """The operands of a call of ``block`` in the layout the wiring hands it -- its own scratch operands -- with seeded values
    in the rows of the pass and in every weight.  -> ``(x, z, hidden, params)``."""
    x, z, hidden, _, params, _, _ = block._scratch(sequences, tokens)
    generator = torch.Generator().manual_seed(seed)
    spreads = ((x, 1.0), (z, 1.0), (hidden, 1.0), (params.conv_weight, 0.3), (params.a_log, 0.5), (params.dt_bias, 0.5), (params.norm_weight, 0.5))
    for tensor, spread in (*spreads, (params.ba_weight, 0.1)):
        tensor.copy_((torch.randn(tensor.shape, generator=generator) * spread).to(tensor.dtype))
    return x, z, hidden, params


def _row(key):
    from model_samples.qwen_dense import configs

    return next(row for row in configs.PROMPT_PROVIDERS[BLOCK] if row.key == key)


def test_a_state_says_the_slots_of_its_sequences_twice():
    """Where a state makes the slot ids of its sequences it says the same slots a second time, as host integers
    (``state.SequenceSlots``): the tensor, the first slot and the count.  The pool of every linear-attention layer
    carries that pair, and so does the view of token 0 a prompt pass is handed on a state of several tokens per
    sequence.  A pool answers for the tensor the state made -- by its identity, with the range of its slots -- and
    for no other tensor, an equal one included: nothing reads a value to find out.  The pair also keeps how often
    the tensor had been written in place where it was made, a count the host holds: the tensor and the integers
    are made from the same two numbers (``SequenceSlots.made``), and a pool answers only while that count stands."""
    from model_samples.state import RecurrentSlots, SequenceSlots, writes_of

    for tokens in sorted(STATES.values()):
        model, state, _ = _seeded_state(tokens)
        said = state.sequence_slots
        assert said.ids is state.slot_ids and (said.first, said.count) == (1, 3)
        assert state.slot_ids.tolist() == list(range(said.first, said.first + said.count)), "the integers are the tensor's values"
        assert said.written is not None and said.written == writes_of(state.slot_ids) == state.slot_ids._version, "as the state made it"
        handed = state.layers if tokens == 1 else state.prompt_layers()
        pools = [layer for layer, kind in zip(handed, model.geometry.layer_kinds) if kind == LA]
        assert len(pools) == 2
        for pool in pools:
            assert pool.sequence_slots is said and pool.slot_range(state.slot_ids) == (1, 4)
            assert pool.slot_range(state.slot_ids.clone()) is None, "an equal tensor is another tensor: its slots are known by its values alone"
    assert RecurrentSlots(torch.zeros(1), torch.zeros(1)).slot_range(state.slot_ids) is None, "a pool no state made carries no range"
    made = SequenceSlots.made(3, 4, "cpu")
    assert made.ids.tolist() == [3, 4, 5, 6] and made.ids.dtype == torch.int32 and (made.first, made.count, made.written) == (3, 4, made.ids._version)
    pool = RecurrentSlots(torch.zeros(1), torch.zeros(1), sequence_slots=made)
    assert pool.slot_range(made.ids) == (3, 7)
    by_hand = RecurrentSlots(torch.zeros(1), torch.zeros(1), sequence_slots=SequenceSlots(made.ids, 3, 4))
    assert by_hand.slot_range(made.ids) is None, "a pair without the count of writes is never taken as a range"
    for name, write in {
        "a write of the tensor": lambda ids: ids.add_(0),
        "a write through a view of it": lambda ids: ids[:1].fill_(3),
    }.items():
        fresh = SequenceSlots.made(3, 4, "cpu")
        carried = RecurrentSlots(torch.zeros(1), torch.zeros(1), sequence_slots=fresh)
        assert carried.slot_range(fresh.ids) == (3, 7)
        write(fresh.ids)  # the values are as they were: what the pool sees is the count
        assert fresh.ids.tolist() == [3, 4, 5, 6] and writes_of(fresh.ids) == fresh.written + 1, name
        assert carried.slot_range(fresh.ids) is None, f"{name}: the tensor is no longer as the pair was made"
    assert pool.slot_range(made.ids) == (3, 7), "a read moves no count"
    with torch.inference_mode():
        uncounted = SequenceSlots.made(1, 2, "cpu")  # PyTorch keeps no count for a tensor made in inference mode
    assert uncounted.written is None and writes_of(uncounted.ids) is None
    assert RecurrentSlots(torch.zeros(1), torch.zeros(1), sequence_slots=uncounted).slot_range(uncounted.ids) is None


def test_a_pass_on_the_row_of_the_multiply_reads_and_writes_the_history_in_the_sessions_pool():
    """The same pass of a session on both rows of the entries.  The row below gathers the history of the sequences'
    slots, hands the conv a copy and scatters what the conv returns.  This row is handed the session's slot ids with
    the pools that carry the same slots as integers, and hands the conv the pool itself to write into: ONE slice of
    it, the slots of the pass, in the conv's layout -- with a contiguous copy of that slice as the initial state,
    which shares no memory with the pool.  The two passes leave the same state and the same history in every slot of
    every linear-attention layer, the null slot included, byte for byte."""
    handed, sessions = {}, {}
    for key in (GATES, KEY):
        convs = []
        with _the_entries_are(conv=_conv(convs), key=key, multiply=_Multiply()):
            _, passes = _pair(2, 80, key=key)
            convs.clear()  # the plan's first use is a call of the block on scratch operands: not of the pass
            passes.prefill(_prompts(2, 70))
        handed[key], sessions[key] = convs, passes
    assert sessions[GATES].pass_plan(70)[BLOCK].history_by == "pool" and sessions[KEY].pass_plan(70)[BLOCK].history_by == "index", "each block says its way"
    g = sessions[GATES].model.geometry
    taps, channels = g.la_conv_width - 1, (2 * g.la_key_heads + g.la_value_heads) * g.la_head_dim
    layers = [i for i, kind in enumerate(g.layer_kinds) if kind == LA]
    assert len(handed[GATES]) == len(handed[KEY]) == len(layers) == 2
    for i, call in zip(layers, handed[GATES]):
        pool, written, initial = sessions[GATES].state.layers[i].conv_storage, call["final_states_out"], call["initial_states"]
        assert written is not None and written.untyped_storage().data_ptr() == pool.untyped_storage().data_ptr(), "the session's own pool"
        assert written.shape == (2, channels, taps) and written.stride() == (taps * channels, 1, channels), "the conv's layout over the pool's rows"
        assert written.storage_offset() == taps * channels, "from the slot of the first sequence: slot 1, behind the null slot"
        assert initial.shape == written.shape and initial.is_contiguous() and not _share_memory(initial, pool), "a block of the call's own"
    assert all(call["final_states_out"] is None for call in handed[KEY]), "the row below is handed the history back and scatters it"
    for i in layers:
        mine, theirs = sessions[GATES].state.layers[i], sessions[KEY].state.layers[i]
        assert all(_same(a, b) for a, b in zip(mine.tensors(), theirs.tensors())), f"layer {i}: the state and the history behind the pass"
        assert mine.conv_storage[1:].abs().sum() > 0 and mine.conv_storage[0].abs().sum() == 0, "the pass moved the history; the null slot is as it was"


@pytest.mark.parametrize("kind", sorted(STATES))
def test_a_call_of_the_row_of_the_multiply_leaves_the_bytes_of_the_call_that_gathers_and_scatters(kind):
    """Two calls in a row of the block of the row on a state as a session makes it -- of one token per sequence, and
    of several, where a prompt pass is handed the view of token 0, whose history keeps the pool's slot pitch --, the
    second on the history the first left.  Once with the installed conv's keyword ``final_states_out`` (the history
    read and written as one slice of the pool) and once on a conv without it (the cast of the slot ids, the gather
    and the scatter, as the row below makes them).  Both leave the same codes, the same rows of the recurrence, the
    same state pool and the same history pool, byte for byte, in every slot and column: the null slot and, on a state
    of several tokens, the columns and the state slots of the later tokens are as they were."""
    from model_samples.blocks import DeviceFacts

    tokens_a_sequence, sequences, tokens = STATES[kind], 3, 5
    arms = {}
    for arm, in_place in (("pool", True), ("index", False)):
        convs, operations = [], []
        model, state, first = _seeded_state(tokens_a_sequence, sequences)
        handed = (state.layers if tokens_a_sequence == 1 else state.prompt_layers())[first]
        before = [each.clone() for each in state.layers[first].tensors()]
        with _the_entries_are(conv=_conv(convs, in_place=in_place), operation=_recurrence(operations), key=GATES, multiply=_Multiply()) as cls:
            block, outs = cls(_row(GATES), model, DeviceFacts((10, 0)), {"device": "cpu"}), []
            for call in range(2):
                x, z, hidden, params = _seeded_call(block, sequences, tokens, seed=11 + call)
                out = block(x, z, hidden, state.slot_ids, params, handed, tokens)
                outs.append((out.codes.clone(), block.rows.clone()))
        arms[arm] = SimpleNamespace(convs=convs, operations=operations, outs=outs, pools=state.layers[first], before=before)
    pool, index = arms["pool"], arms["index"]
    g = model.geometry
    taps, channels = g.la_conv_width - 1, (2 * g.la_key_heads + g.la_value_heads) * g.la_head_dim
    pitch = (taps + tokens_a_sequence - 1) * channels  # a slot of the history pool, in values
    assert pool.pools.conv_storage.shape == (sequences + 1, taps + tokens_a_sequence - 1, channels)
    for call in pool.convs:
        written, initial = call["final_states_out"], call["initial_states"]
        assert written.untyped_storage().data_ptr() == pool.pools.conv_storage.untyped_storage().data_ptr()
        assert written.shape == (sequences, channels, taps) and written.stride() == (pitch, 1, channels) and written.storage_offset() == pitch
        assert initial.is_contiguous() and not _share_memory(initial, pool.pools.conv_storage)
    assert len(pool.convs) == len(index.convs) == 2 and all(call["final_states_out"] is None for call in index.convs)
    for mine, theirs in zip(pool.outs, index.outs):
        assert _same(mine[0], theirs[0]) and _same(mine[1], theirs[1]), "the codes and the rows of the recurrence"
    assert not _same(pool.outs[0][0], pool.outs[1][0]), "two calls of their own rows"
    assert _same(pool.pools.state, index.pools.state), "the state pool, every slot"
    assert _same(pool.pools.conv_storage, index.pools.conv_storage), "the history pool, every slot and column"
    state_before, history_before = pool.before
    history = pool.pools.conv_storage
    last = pool.convs[-1]  # the history behind the second call: the last columns of what the conv was handed
    assert _same(history[1:, :taps], torch.cat((last["initial_states"], last["x"]), dim=2)[:, :, -taps:].transpose(1, 2))
    assert not _same(history[1:, :taps], history_before[1:, :taps]) and not _same(pool.pools.state[1 : sequences + 1], state_before[1 : sequences + 1])
    assert _same(history[0], history_before[0]) and _same(pool.pools.state[0], state_before[0]), "the null slot of both pools"
    assert _same(history[:, taps:], history_before[:, taps:]), "the columns of the later tokens"
    assert _same(pool.pools.state[sequences + 1 :], state_before[sequences + 1 :]), "the state slots of the later tokens"
    assert (history.shape[1] - taps, pool.pools.state.shape[0] - sequences - 1) == (tokens_a_sequence - 1, sequences * (tokens_a_sequence - 1))


def test_a_call_of_the_row_of_the_multiply_reads_nothing_of_the_slot_ids():
    """The slot ids of a call are a tensor on the device.  A call of the row hands them to the recurrence, which reads
    them in its kernel, and reads three facts the host holds: how many there are (the tensor's shape), whether
    PyTorch counts its in-place writes, and that count.  It does nothing else with them: no cast, no use as an
    index, no comparison, no read of a value on the host -- seen on a tensor that keeps the name of every function
    it is handed to, which the row below fills with its cast, its gather and its scatter.  Where the row cannot take
    the slots as a slice -- a pool that carries no range, a range of another count than the sequences of the pass,
    an equal tensor that is not the state's own, a pair without a count of writes, the state's tensor written in
    place behind the pair, a conv without ``final_states_out`` -- it makes the call of the row below, and leaves the
    same history and the same codes.  The bytes do not say which way a call took, so the block does
    (``history_by``): ``"pool"`` behind the slice, ``"index"`` behind every other way and on the row below."""
    from model_samples.blocks import DeviceFacts
    from model_samples.state import SequenceSlots

    sequences, tokens = 3, 5

    def untouched(q, k, v, g, beta, cu_seqlens, **named):  # an operation that reads none of its operands: what is seen of the slot ids is the adapter's
        return torch.zeros((q.shape[0], v.shape[1], v.shape[2]), dtype=torch.bfloat16), named["initial_state"]

    def written_behind_the_pair(ids):
        said = SequenceSlots(ids, 1, sequences, ids._version)
        ids.add_(0)  # an in-place write that leaves the values: all the pool can see of it is the count
        return said

    def call(key, said=lambda ids: SequenceSlots(ids, 1, sequences, ids._version), in_place=True):
        model, state, first = _seeded_state(1, sequences)
        ids, seen = _watched(state.slot_ids)
        slots = dataclasses.replace(state.layers[first], sequence_slots=said(ids))
        with _the_entries_are(conv=_conv(in_place=in_place), operation=untouched, key=key, multiply=_Multiply()) as cls:
            block = cls(_row(key), model, DeviceFacts((10, 0)), {"device": "cpu"})
            assert block.history_by is None, "no call yet"
            x, z, hidden, params = _seeded_call(block, sequences, tokens, seed=5)
            seen.clear()  # what this cell did to build the operands is not the call's
            out = block(x, z, hidden, ids, params, slots, tokens)
        return SimpleNamespace(seen=list(seen), history=slots.conv_storage.clone(), codes=out.codes.clone(), by=block.history_by)

    wired = call(GATES)
    # held by name, not by order or count: which names a PyTorch hands the watch for a read is its own.  The three facts
    # are read, and every other name the tensor kept is the read of an attribute -- no function of torch was handed
    # the slot ids, so no cast, no index, no comparison and no read of a value on the host
    facts = {".shape", "is_inference", "._version"}
    assert facts <= set(wired.seen), f"the row did not read the three facts the host holds of the slot ids: {wired.seen}"
    assert all(name in facts or name.startswith(".") for name in wired.seen), f"the row read, cast or indexed with the slot ids: {wired.seen}"
    assert wired.by == "pool"
    below = call(KEY)
    assert below.seen[:2] == [".shape", "long"] and "__getitem__" in below.seen and "__setitem__" in below.seen, below.seen
    assert below.by == "index"
    others = {
        "a pool that carries no range": call(GATES, said=lambda ids: None),
        "a range of another count than the sequences of the pass": call(GATES, said=lambda ids: SequenceSlots(ids, 1, sequences - 1, ids._version)),
        "an equal tensor that is not the state's own": call(GATES, said=lambda ids: SequenceSlots(ids.clone(), 1, sequences, ids._version)),
        "a pair without a count of writes": call(GATES, said=lambda ids: SequenceSlots(ids, 1, sequences)),
        "the state's tensor written in place behind the pair": call(GATES, said=written_behind_the_pair),
        "a conv without final_states_out": call(GATES, in_place=False),
    }
    for name, other in others.items():
        assert "long" in other.seen and "__getitem__" in other.seen and "__setitem__" in other.seen, f"{name}: {other.seen}"
        assert other.by == "index", f"{name}: the block says its call took the history by {other.by!r}"
        assert _same(other.history, wired.history) and _same(other.codes, wired.codes), name
    assert _same(below.history, wired.history), "the history is the conv's alone: the same on the row below"
    # the watch itself: every read of a value on the host, a cast and a comparison leave a name
    probe, names = _watched(torch.arange(1, 4, dtype=torch.int32))
    reads = {
        "item": lambda: probe.item() if probe.numel() == 1 else probe.sum().item(),
        "tolist": probe.tolist,
        "cpu": probe.cpu,
        "numpy": probe.numpy,
        "a comparison as a truth": lambda: bool((probe == 1).any()),
        "long": probe.long,
        "len": lambda: len(probe),
    }
    for name, read in reads.items():
        names.clear()
        read()
        assert names and ".shape" not in names, f"{name} of a watched tensor left no name of its own: {names}"
    names.clear()
    assert probe.shape == (3,) and names == [".shape"]


def test_slot_ids_written_in_place_are_read_by_their_values_again():
    """The range a pool carries is true of the state's tensor as the state made it.  A tensor written in place behind
    that -- here the slots of three sequences in the reverse order -- names its slots by its values alone: the block
    of the row then indexes with it, as on a conv without ``final_states_out``, and leaves that call's bytes -- the
    codes, the rows of the recurrence, the state pool and the history pool, in every slot.  Taken as the slice the
    state made, the history of a sequence would be read from and written to another sequence's slot than the one
    its state lives in: other bytes, and no error."""
    from model_samples.blocks import DeviceFacts

    sequences, tokens = 3, 5

    def arm(in_place, reverse):
        convs = []
        model, state, first = _seeded_state(1, sequences)
        if reverse:
            state.slot_ids.copy_(torch.arange(sequences, 0, -1, dtype=torch.int32))  # the same object, other values
        with _the_entries_are(conv=_conv(convs, in_place=in_place), operation=_recurrence(), key=GATES, multiply=_Multiply()) as cls:
            block, outs = cls(_row(GATES), model, DeviceFacts((10, 0)), {"device": "cpu"}), []
            for call in range(2):
                x, z, hidden, params = _seeded_call(block, sequences, tokens, seed=11 + call)
                out = block(x, z, hidden, state.slot_ids, params, state.layers[first], tokens)
                outs.append((out.codes.clone(), block.rows.clone()))
        return SimpleNamespace(convs=convs, outs=outs, pools=state.layers[first], range=state.layers[first].slot_range(state.slot_ids), by=block.history_by)

    written, indexed, as_made = arm(True, True), arm(False, True), arm(True, False)
    for mine, theirs in zip(written.outs, indexed.outs):
        assert _same(mine[0], theirs[0]) and _same(mine[1], theirs[1]), "the codes and the rows of the recurrence of the call that indexes"
    assert _same(written.pools.state, indexed.pools.state), "the state pool, every slot"
    assert _same(written.pools.conv_storage, indexed.pools.conv_storage), "the history pool, every slot and column"
    assert written.range is None and all(call["final_states_out"] is None for call in written.convs), "no slice of the pool for a tensor that was written"
    assert written.by == "index" and as_made.by == "pool" and as_made.range == (1, sequences + 1)
    assert all(call["final_states_out"] is not None for call in as_made.convs)
    # the values matter: the same rows on the slots in the state's own order leave another history pool
    assert not _same(written.pools.conv_storage, as_made.pools.conv_storage) and not _same(written.pools.state, as_made.pools.state)


def _writes_of_the_adapter(call):
    """``call()`` under a mode of PyTorch that sees every operation it dispatches.  Kept are the operations that WRITE
    values -- one that returns a tensor on memory none of its operands has (a copy, a cast, a gather, a fill, an
    ``arange``), other than an allocation left unwritten, or one that writes into an operand -- and that a statement of
    the adapter issued (``providers/fe.py``, ``providers/fe_graph.py``): on a device each is a launch of PyTorch's.
    What a stand-in of an entry does inside itself is the entry's, not the adapter's.  -> ``[(operation, the adapter's
    function)]`` in call order."""
    from torch.utils._python_dispatch import TorchDispatchMode

    seen, library = [], str(Path(torch.__file__).resolve().parent)

    def blocks(values):
        found = set()
        for value in values:
            if isinstance(value, torch.Tensor):
                found.add(value.untyped_storage()._cdata)
            elif isinstance(value, (list, tuple)):
                found |= blocks(value)
        return found

    class Writes(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            name = func._schema.name.split("::")[-1]
            fresh = blocks((out,)) - blocks((*args, *(kwargs or {}).values()))
            if func._schema.is_mutable or (fresh and not name.startswith(("empty", "new_empty"))):
                frame = sys._getframe(1)
                while frame is not None and str(Path(frame.f_code.co_filename).resolve()).startswith(library):
                    frame = frame.f_back  # PyTorch's own Python in front of the statement that asked
                file = Path(frame.f_code.co_filename)
                if file.parent.name == "providers" and file.name in ("fe.py", "fe_graph.py"):
                    seen.append((name, frame.f_code.co_name))
            return out

    with Writes():
        call()
    return seen


@pytest.mark.parametrize("kind", sorted(STATES))
def test_a_call_of_the_row_of_the_multiply_writes_values_in_two_statements_of_its_own(kind):
    """The launches of PyTorch's a call of the row makes with its OWN statements, counted on the host as the operations
    that write values: two -- the copy of the rows of the pass and the copy of the history that is the conv's initial
    state, both in front of the conv --, and one more at a block's first call for a pass size, which makes
    ``cu_seqlens``.  The same call with the three statements of the block it extends makes eight: the cast of the
    slot ids, the copy of the rows, the gather, the copy of the gathered history, the scatter, the two copies of the
    logits and ``cu_seqlens``.  Six fewer.  Where the row cannot take the history as a slice it makes five in its conv
    statement, the three of the cast, the gather and the scatter back.  The conv stand-in returns its rows in
    channel-last storage here, as the installed conv does, so the block's view of them is no copy; what the conv
    operation launches inside itself is not counted here."""
    from model_samples.blocks import DeviceFacts
    from model_samples.providers import fe

    tokens_a_sequence, sequences, tokens = STATES[kind], 3, 5

    def channel_last(out, history):  # [sequences, channels, tokens] over rows stored token by token, as the installed conv returns them
        return out.transpose(1, 2).contiguous().transpose(1, 2), history

    def counts(statements_of=None, in_place=True):
        model, state, first = _seeded_state(tokens_a_sequence, sequences)
        handed = (state.layers if tokens_a_sequence == 1 else state.prompt_layers())[first]
        with _the_entries_are(conv=_conv(spoil=channel_last, in_place=in_place), operation=_recurrence(), key=GATES, multiply=_Multiply()) as cls:
            if statements_of is not None:
                cls = type("WithTheStatementsBelow", (cls,), {name: getattr(statements_of, name) for name in ("_conv_rows", "_gate_operands", "_cu_seqlens")})
            block, made = cls(_row(GATES), model, DeviceFacts((10, 0)), {"device": "cpu"}), []
            for call in range(2):  # the first call of a block for a pass size, then a later one
                x, z, hidden, params = _seeded_call(block, sequences, tokens, seed=11 + call)
                made.append(_writes_of_the_adapter(lambda: block(x, z, hidden, state.slot_ids, params, handed, tokens)))
        return [collections.Counter(function for _, function in writes) for writes in made], made, block.history_by

    (first, later), made, by = counts()
    assert by == "pool"
    assert later == {"_conv_rows": 2}, f"a call of the row writes values in two statements of its own: {made[1]}"
    assert first == {"_conv_rows": 2, "_cu_seqlens": 1}, f"and makes cu_seqlens at its first call for a pass size: {made[0]}"
    (first, later), made, by = counts(statements_of=fe.GdnPromptEntriesBlock)
    assert by == "index"
    assert first == later == {"_conv_rows": 5, "_gate_operands": 2, "_cu_seqlens": 1}, f"the statements of the block it extends: {made[1]}"
    (first, later), made, by = counts(in_place=False)
    assert by == "index"
    assert later == {"_conv_rows": 5}, f"a conv without final_states_out: the cast, the gather and the scatter are back: {made[1]}"


def test_the_row_of_the_multiply_makes_cu_seqlens_once_and_hands_the_logits_where_the_multiply_wrote_them(monkeypatch):
    """A call of the row hands the recurrence the alpha and beta logits as the two column ranges of the ONE block the
    multiply returned -- the row below hands it two contiguous copies -- and ``cu_seqlens`` as a tensor it made at
    its first call for a pass of that size and kept: a later call of that size makes none, a pass of another size has
    its own.  The row below makes one in every call.  The operation states that its operands may be strided views;
    the 16-byte sentence behind that one is about the rank-3 operands the kernels move through TMA, which the logits
    are not.  A row of the logits is 192 bytes at the published 48 value heads, the alpha logits at byte 96."""
    from model_samples.blocks import DeviceFacts
    from model_samples.qwen_dense import QwenDense

    sequences = 3
    made, arange = [], torch.arange

    def counted(*args, **kwargs):
        made.append(Path(sys._getframe(1).f_code.co_filename).name)  # the file of the statement that makes the tensor
        return arange(*args, **kwargs)

    class Kept(_Multiply):
        def __call__(self, activation, weight):
            self.out = super().__call__(activation, weight)
            return self.out

    def calls(key, sizes):
        operations, multiply, counts = [], Kept(), []
        model, state, first = _seeded_state(1, sequences)
        with _the_entries_are(operation=_recurrence(operations), key=key, multiply=multiply) as cls:
            block = cls(_row(key), model, DeviceFacts((10, 0)), {"device": "cpu"})
            for tokens in sizes:
                x, z, hidden, params = _seeded_call(block, sequences, tokens, seed=tokens)
                with monkeypatch.context() as patched:
                    patched.setattr(torch, "arange", counted)
                    made.clear()
                    block(x, z, hidden, state.slot_ids, params, state.layers[first], tokens)
                    counts.append([name for name in made if name in ("fe.py", "fe_graph.py")])
                operations[-1]["multiplied"] = getattr(multiply, "out", None)  # the row below has no multiply
        return operations, counts, model.geometry

    mine, counts, g = calls(GATES, (5, 5, 4, 5))
    assert counts == [["fe.py"], [], ["fe.py"], []], f"one at the first call of a pass size, none at a later one: {counts}"
    assert mine[0]["cu_seqlens"] is mine[1]["cu_seqlens"] is mine[3]["cu_seqlens"] and mine[2]["cu_seqlens"] is not mine[0]["cu_seqlens"]
    assert [fed["cu_seqlens"].tolist() for fed in mine[1:3]] == [[0, 5, 10, 15], [0, 4, 8, 12]] and mine[0]["cu_seqlens"].dtype == torch.int32
    heads = g.la_value_heads
    for fed in mine:
        alpha, beta, block = fed["g"], fed["beta"], fed["multiplied"]
        assert alpha.shape == beta.shape == (block.shape[0], heads) and block.shape[1] == 2 * heads
        assert alpha.untyped_storage().data_ptr() == beta.untyped_storage().data_ptr() == block.untyped_storage().data_ptr(), "the multiply's block"
        assert alpha.stride() == beta.stride() == (2 * heads, 1), "a row of an operand is a row of the multiply"
        assert (beta.storage_offset(), alpha.storage_offset()) == (0, heads), "the beta logits first, the alpha logits behind them"
        assert not alpha.is_contiguous() and not beta.is_contiguous(), "views: neither is a block of its own"
        assert _same(beta, block[:, :heads]) and _same(alpha, block[:, heads:])
    theirs, counts, _ = calls(KEY, (5, 5))
    assert counts == [["fe.py"], ["fe.py"]], f"the row below makes one in every call: {counts}"
    assert theirs[0]["cu_seqlens"] is not theirs[1]["cu_seqlens"] and theirs[0]["cu_seqlens"].tolist() == [0, 5, 10, 15]
    for fed in theirs:
        assert fed["g"].is_contiguous() and fed["beta"].is_contiguous() and fed["g"].untyped_storage().data_ptr() != fed["beta"].untyped_storage().data_ptr()
    published = QwenDense().geometry.la_value_heads
    assert (4 * published, 2 * published) == (192, 96) and 4 * published % 16 == 0 and 2 * published % 16 == 0, "the pitch and the offset in bytes"


def test_the_row_of_the_multiply_reads_the_signatures_of_the_installed_entries_once_a_process(monkeypatch):
    """The adapter finds the recurrence and the conv of the installed package by their signatures.  The row below
    reads them in every call of a block.  This row reads each ONCE a process, whatever the number of its blocks and
    of their calls, and reads once more whether the conv takes ``final_states_out`` -- which the conv of this package
    does, so a pass on this package is the call with the history in the session's pool."""
    import inspect

    from cudnn.linear_attention import gated_delta_net
    from cudnn.ops import causal_conv1d
    from model_samples.blocks import DeviceFacts
    from model_samples.providers import fe, fe_graph

    model, facts, entries = _tiny_model(), DeviceFacts((10, 0)), (gated_delta_net, causal_conv1d)
    monkeypatch.setattr(fe_graph, "_READ_ONCE", {})  # what the process has read so far: this cell starts with nothing and leaves nothing
    read, signature = [], inspect.signature

    def counted(subject, *args, **kwargs):
        if subject in entries:
            read.append(subject)
        return signature(subject, *args, **kwargs)

    monkeypatch.setattr(inspect, "signature", counted)
    below = fe.GdnPromptEntriesBlock(_row(KEY), model, facts, {"device": "cpu"})
    assert [(below._operation(), below._causal_conv()) for _ in range(3)] == [entries] * 3
    assert read == list(entries) * 3, "the row below: a read of each in every call"
    read.clear()
    blocks = [fe_graph.GdnPromptGraphGatesBlock(_row(GATES), model, facts, {"device": "cpu"}) for _ in range(2)]
    assert [(block._operation(), block._causal_conv()) for block in blocks for _ in range(3)] == [entries] * 6
    assert read == list(entries), f"this row: one read of each a process, {len(read)} made"
    assert [fe_graph._takes(causal_conv1d, "final_states_out") for _ in range(3)] == [True] * 3 and read == [*entries, causal_conv1d]
    assert fe_graph._takes(causal_conv1d, "no_such_keyword") is False


def test_a_row_of_the_multiply_whose_form_the_operation_declines_is_a_skip_at_its_first_use(monkeypatch):
    """A row of the block may name the operation's plan (``PLAN``).  Where the operation declines that name at the
    plan's first use and takes the same operands in its default form, the adapter says a ``NotImplementedError`` --
    a SKIP: the operation declines what the row passes -- and the plan takes the row below.  It finds that out with a
    second block of the row without the form, and that block is one of the plan of the same pass: its multiply serves
    the plan's rows on the graph the first use built.  A block of no plan is refused by the multiply, and the
    question would end in that ``ValueError``, an ERROR of the run, in place of the SKIP."""
    from model_samples.blocks import DeviceFacts
    from model_samples.providers import fe_graph

    package = _graph_package()

    class OnAStandIn(fe_graph.MatmulBf16Graph):
        def _cudnn(self):
            return package

        def _on(self, device):
            return contextlib.nullcontext()

    monkeypatch.setattr(fe_graph, "_BF16_GRAPHS", {})  # the cache of the process: this cell starts with none and leaves none
    recurrence, asked = _recurrence(), []

    def operation(q, k, v, g, beta, cu_seqlens, **named):
        asked.append(named.get("plan_name"))
        if named.get("plan_name") is not None:
            raise NotImplementedError(f"no plan {named['plan_name']!r} for these operands")
        return recurrence(q, k, v, g, beta, cu_seqlens, **named)

    row = dataclasses.replace(_row(GATES), form=(("PLAN", "not_here"),))
    model = _tiny_model()
    with _the_entries_are(operation=operation, key=GATES) as cls:

        class WithItsMultiply(cls):  # the stand-ins of the three entries; the multiply is the adapter's own, on the stand-in package
            def _gates(self):
                if self._multiply is None:
                    self._multiply = OnAStandIn()
                return self._multiply

        block = WithItsMultiply(row, model, dataclasses.replace(DeviceFacts((10, 0)), total_bytes=1 << 30), {"device": "cpu"})
        block.check_support(2, 70)
        with pytest.raises(
            NotImplementedError, match=r"declines what the row passes at its first use \(PLAN='not_here'\): no plan 'not_here' for these operands$"
        ):
            block.first_use(2, 70)
    assert asked == ["not_here", None], "the row's form, declined; then the same operands without it, served"
    assert package.handed == [(140, model.geometry.hidden)] * 2, "both calls reached the multiply at the rows of the plan"
