# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-only tests of the attention layers of a prompt pass on ``cudnn.GatedAttentionBlockFwd`` in the model sample
(``samples/models``): what the sample holds around the block's call, without a GPU.

The block multiplies on the merged 8-bit in-projection in its own band order -- the queries of every head, the gates,
the keys, the values -- where the checkpoint has ``[q | gate]`` per query head.  A load keeps ONE stored form of a
weight, so a run whose prompt pass has the block keeps that weight in the band order, and the decode steps of the run
multiply on it as it is kept:

* the band order is built by the block's own helper, states its way back to the checkpoint's order and is held to it;
* rows written on such a weight carry its order, and the readers of an in-projection's rows follow what the rows say;
* a load keeps the band order for the weights of one call site, beside the other forms of the run;
* a block of a whole layer asks a session for the stored weights it is handed; decode steps on the band order leave the
  bytes decode steps on the checkpoint's order leave; two blocks that need two row orders of one weight are a wrong
  table.

The row of the block and what holds its call:

* the attention layer of a pass has the block's rows for the stacks, the class, the sequence counts and the tokens the
  block has run at, and the reference chain behind them; the adapter states its eight launches, the family of what
  it prepares for a call, and its entry;
* the block's twin is the layer's reference chain kept stage by stage: its branch and its cache rows are the chain's;
* a call is held to its band -- one planted defect per gated item, the printed items never gated; the smallest
  cosine of one row of a call is printed with its layer, sequence and position, and names a zeroed row;
* a checked pass of a session whose block a kernel serves (a stand-in kernel: the chain with one rounding moved) is a
  held pass: the block is judged against its twin on the operands and the state of the call, the twin's results go
  on, and the byte lines of the comparison stay gated; the same prompt as the run feeds it is handed over, and its
  ids behind the prompt are held to the decode steps' byte for byte (``next token``): ids that differ fail the
  comparison; a row the held pass keeps behind the prompt, or a row a judged call wrote that is no longer as the
  pass went on with it, fails the line of the attention cache -- where that line is reported too; a key or value
  row the block made wrongly, wrote and read fails the block's line by its cosine against the chain's;
* what the adapter hands the block, on a block that records its calls: the form of the row, and per call the
  operands, the rows of the state's tables and the scales of the layer it is called for, at two attention layers;
  the declaration a plan makes is the one the first pass calls, in the layout of the session's state;
* the kernels of a traced pass are held call by call to the rows of its plan, the block's eight per attention layer
  by name, count, order and place -- nothing between them -- beside the operation that serves the linear-attention
  layers, on constructed launch records with one planted defect per rule.

No GPU, no weights on disk, no profiler."""

import contextlib
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("cudnn")

pytestmark = pytest.mark.L0

MODELS = Path(__file__).resolve().parents[3] / "samples" / "models"
LA, FA = "linear_attention", "full_attention"
ROUTE = "prompt-pass"
IN_AT_ATTENTION, OUT_AT_ATTENTION = "projection.fp8.in at full_attention.qkv", "projection.fp8.out at full_attention.out"
OTHER_PLAN = "the weights of this session were loaded for another plan (plan every session of a run before the first load: Session.plan_table)"


@pytest.fixture(scope="module", autouse=True)
def helper_layer():
    """``samples/models`` on ``sys.path`` for this module only: the path and every ``model_samples`` module leave with it."""
    sys.path.insert(0, str(MODELS))
    yield
    sys.path.remove(str(MODELS))
    for name in [n for n in sys.modules if n == "model_samples" or n.startswith("model_samples.")]:
        del sys.modules[name]


def _tiny_model(kinds=(LA, FA, LA)):
    """A tiny model whose attention widths the block's geometry accepts: every band of the in-projection's rows is a whole
    number of 64 columns (4 query heads and 2 key / value heads of 32)."""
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
        attn_head_dim=32,
        rotary_dim=8,
    )
    return QwenDense(geometry, reductions=("tiny geometry",))


def _bits(tensor):
    return tensor.contiguous().view(torch.uint8)


def _same(a, b) -> bool:
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(_bits(a), _bits(b))


def _merged(model, seed=3, scale=0.01):
    """A merged 8-bit in-projection of an attention layer of ``model``, in the checkpoint's row order."""
    from model_samples.weights import quantize_fp8

    g = model.geometry
    generator = torch.Generator().manual_seed(seed)
    raw = torch.randn(2 * (g.attn_heads + g.attn_kv_heads) * g.attn_head_dim, g.hidden, generator=generator) * g.hidden**-0.5
    return quantize_fp8(raw.to(torch.bfloat16), scale)


@contextlib.contextmanager
def _served_by(**stand_ins):
    """Inside: a plan that is resolved serves the block of each provider key (``.`` written ``__``) with the class
    ``stand_ins[key](served)`` makes of the class that serves it."""
    from model_samples import providers

    registry = providers.factories
    made = {key.replace("__", "."): make(registry()[key.replace("__", ".")]) for key, make in stand_ins.items()}
    providers.factories = lambda: dict(registry(), **made)
    try:
        yield made
    finally:
        providers.factories = registry


# ---------------------------------------------------------------------- the band order
@pytest.mark.cpu_only_test
def test_the_band_order_is_the_blocks_own_and_states_its_way_back():
    """The band order of an attention layer's merged in-projection is what the block's helper returns for the code bytes
    (``cudnn.gated_attention_block.qkvg_from_vllm``): the same bytes row by row, the same one scale.  The weight states
    its way back: read in the checkpoint's order it is the merged weight byte for byte, with its checksum, and its
    bf16 copy is the copy of the merged weight.  A weight with a scale per row is not the block's operand."""
    from cudnn.gated_attention_block import qkvg_from_vllm
    from model_samples.providers import fe
    from model_samples.weights import BandOrderWeight, ScaledTensor, dequantize, stored_checksum

    model = _tiny_model()
    g = model.geometry
    H, HK, D = g.attn_heads, g.attn_kv_heads, g.attn_head_dim
    merged = _merged(model)
    band = fe.attention_band_order(merged, model)
    assert type(band) is BandOrderWeight and band.scale == merged.scale and band.codes.dtype == torch.uint8 and band.codes.shape == merged.codes.shape
    zeros = torch.zeros(D, dtype=torch.bfloat16)
    helper, _, _ = qkvg_from_vllm(merged.codes.view(torch.float8_e4m3fn), zeros, zeros, fe.attention_block_geometry(model))
    assert _same(band.codes, helper.view(torch.uint8)), "the layout is the helper's, nothing of the sample's"
    assert not _same(band.codes, merged.codes), "a control: the two orders differ"
    # the four bands, from the checkpoint's rows: head h has its query rows at [2 h D, 2 h D + D) and its gate rows behind them
    for head in range(H):
        rows = merged.codes[2 * head * D : 2 * (head + 1) * D]
        assert _same(band.codes[head * D : (head + 1) * D], rows[:D]) and _same(band.codes[H * D + head * D : H * D + (head + 1) * D], rows[D:])
    assert _same(band.codes[2 * H * D :], merged.codes[2 * H * D :]) and band.codes.shape[0] == 2 * (H + HK) * D
    back = band.row_major()
    assert type(back) is ScaledTensor and _same(back.codes, merged.codes) and stored_checksum(back) == stored_checksum(merged)
    assert stored_checksum(band) != stored_checksum(merged), "the checksum is of the bytes the block multiplies on"
    assert _same(dequantize(band).data, dequantize(merged).data), "a bf16 copy is in the checkpoint's row order either way"
    kept = band.clone()
    assert type(kept) is BandOrderWeight and kept.back is band.back and _same(kept.codes, band.codes) and kept.codes is not band.codes
    with pytest.raises(
        ValueError,
        match=r"^cudnn.GatedAttentionBlockFwd multiplies on the merged 8-bit in-projection with its one scale; this weight has one scale per weight row$",
    ):
        fe.attention_band_order(ScaledTensor(merged.codes, torch.ones(merged.codes.shape[0])), model)
    with pytest.raises(ValueError, match=r"this weight has Tensor$"):
        fe.attention_band_order(merged.codes, model)


@pytest.mark.cpu_only_test
def test_the_readers_of_in_projection_rows_follow_the_order_the_rows_carry():
    """Rows a multiply wrote on a weight in band order carry that order (``weights.BandOrderRows``), and a slice of them
    does.  ``providers.attention_rows`` hands a reader the same four operands -- plain views, nothing copied -- from such
    rows and from the rows of the same multiply in the checkpoint's order; the two reference chains of the preparation
    (the reference stack's, and the one at the kernel's rounding points) then return and write the same bytes for
    both.  A control: the banded rows read as if they were in the checkpoint's order are other operands."""
    from model_samples.providers import AttentionParams, attention_rows, fe, torch_ref
    from model_samples.state import KvCache
    from model_samples.weights import BandOrderRows

    model = _tiny_model()
    g = model.geometry
    H, HK, D = g.attn_heads, g.attn_kv_heads, g.attn_head_dim
    merged = _merged(model)
    band = fe.attention_band_order(merged, model)
    generator = torch.Generator().manual_seed(11)
    x = torch.randn(6, g.hidden, generator=generator)
    plain = (x @ merged.codes.view(torch.float8_e4m3fn).float().T * merged.scale).to(torch.bfloat16)
    made = (x @ band.codes.view(torch.float8_e4m3fn).float().T * band.scale).to(torch.bfloat16)
    banded = band.written(made)
    assert type(banded) is BandOrderRows and banded.data_ptr() == made.data_ptr() and banded.back is band.back, "the same tensor under the type"
    assert type(banded[2:5]) is BandOrderRows and type(banded.unflatten(0, (-1, 2))[:, 1]) is BandOrderRows, "a slice of such rows is one"
    assert type(banded.row_major()) is torch.Tensor and _same(banded.row_major(), plain)
    with pytest.raises(
        ValueError, match=r"^these rows are a slice of what a multiply returned: the way back to the checkpoint's order is kept by the tensor it returned$"
    ):
        banded[2:5].row_major()

    for rows, other in ((banded, plain), (banded[2:5], plain[2:5])):
        mine, theirs = attention_rows(rows, H, HK, D), attention_rows(other, H, HK, D)
        assert [tuple(t.shape) for t in mine] == [(rows.shape[0], H, D)] * 2 + [(rows.shape[0], HK, D)] * 2
        assert all(type(t) is torch.Tensor and _same(a, b) for t, a, b in zip(mine, mine, theirs))
        first, last = rows.as_subclass(torch.Tensor).data_ptr(), rows.as_subclass(torch.Tensor).data_ptr() + rows.numel() * 2
        assert all(first <= t.data_ptr() < last for t in mine), "views of the rows: nothing is copied"
    wrong = attention_rows(banded.as_subclass(torch.Tensor), H, HK, D)
    assert not _same(wrong[0], attention_rows(plain, H, HK, D)[0]), "the control: without the type the columns are read in the other order"

    params = AttentionParams(
        H, HK, D, g.rotary_dim, g.rope_theta, torch.randn(D, generator=generator).to(torch.bfloat16) * 0.1, torch.zeros(D, dtype=torch.bfloat16)
    )

    def cache():
        zeros = torch.zeros((6, HK, 16, D), dtype=torch.bfloat16)
        return KvCache(zeros.clone(), zeros.clone())

    left, right = cache(), cache()
    mine = torch_ref.attention_prepare(banded, left, 3, params, 1.0e-6, torch.float64)
    theirs = torch_ref.attention_prepare(plain, right, 3, params, 1.0e-6, torch.float64)
    assert all(_same(a, b) for a, b in zip(mine, theirs)) and _same(left.k, right.k) and _same(left.v, right.v) and bool(left.k.any())
    left, right = cache(), cache()
    mine = torch_ref.attention_prepare_rounded(banded, left, 3, 1, params, 1.0e-6)
    theirs = torch_ref.attention_prepare_rounded(plain, right, 3, 1, params, 1.0e-6)
    assert all(_same(a, b) for a, b in zip(mine[:2], theirs[:2])) and _same(left.k, right.k) and _same(left.v, right.v)
    assert _same(mine[2].k, theirs[2].k) and _same(mine[2].v, theirs[2].v)


# ---------------------------------------------------------------------- the load
@pytest.mark.cpu_only_test
def test_a_load_keeps_the_band_order_for_one_call_site():
    """``load(layouts=)`` takes a layout for the weights of one call site (``<block> at <call site>``): the in-projection of
    every attention layer is then kept in that layout -- the one stored form of it -- while the in-projection of a
    linear-attention layer stays as the checkpoint has it, and every bf16 copy is the copy of a load without layouts,
    in the checkpoint's row order.  The weights say what was laid out, under the name the layout came with.  A layout
    for a weight the load was not asked to keep, two layouts of one weight, and a layout whose way back does not hold
    the checkpoint's bytes are each a ``ValueError`` that names the weight."""
    from model_samples.providers import fe
    from model_samples.timing import Stages
    from model_samples.weights import BandOrderWeight, Checkpoint, ScaledTensor

    model = _tiny_model()
    layout = lambda merged: fe.attention_band_order(merged, model)  # noqa: E731

    def load(**kept):
        return model.load(Checkpoint.synthetic(model, 0), "cpu", Stages(sync=lambda: None), **kept)

    plain = load(stored=(IN_AT_ATTENTION,))
    banded = load(stored=(IN_AT_ATTENTION,), layouts={IN_AT_ATTENTION: layout})
    assert plain.laid_out == () and banded.laid_out == (IN_AT_ATTENTION,) and banded.stored == (IN_AT_ATTENTION,)
    for kind, a, b in zip(model.geometry.layer_kinds, plain.layers, banded.layers):
        assert _same(a.in_proj.data, b.in_proj.data), "the bf16 copy: the checkpoint's row order"
        if kind == FA:
            assert type(a.in_proj.stored) is ScaledTensor and type(b.in_proj.stored) is BandOrderWeight
            assert _same(b.in_proj.stored.row_major().codes, a.in_proj.stored.codes) and not _same(b.in_proj.stored.codes, a.in_proj.stored.codes)
        else:
            assert a.in_proj.stored is None and b.in_proj.stored is None, "another call site: no stored form was asked for"
    by_block = load(stored=("projection.fp8.in",), layouts={IN_AT_ATTENTION: layout})
    assert [type(layer.in_proj.stored).__name__ for layer in by_block.layers] == ["ScaledTensor", "BandOrderWeight", "ScaledTensor"]

    with pytest.raises(ValueError, match=rf"^a load was handed a layout of the stored weights of {IN_AT_ATTENTION}, and was not asked to keep them$"):
        load(layouts={IN_AT_ATTENTION: layout})
    with pytest.raises(ValueError, match=rf"^a load was handed a layout of the stored weights of {IN_AT_ATTENTION}, and was not asked to keep them$"):
        load(stored=("projection.fp8.in at linear_attention.qkvz",), layouts={IN_AT_ATTENTION: layout})
    with pytest.raises(
        ValueError, match=rf"^a load was handed two layouts of the stored weights of {IN_AT_ATTENTION}: one of the block's every call, one of this call site's$"
    ):
        load(stored=("projection.fp8.in",), layouts={"projection.fp8.in": lambda merged: merged, IN_AT_ATTENTION: layout})

    def keys_and_values_swapped(merged):
        made = layout(merged)
        g = model.geometry
        keys = 2 * g.attn_heads * g.attn_head_dim
        width = g.attn_kv_heads * g.attn_head_dim
        made.codes[keys : keys + width], made.codes[keys + width :] = made.codes[keys + width :].clone(), made.codes[keys : keys + width].clone()
        return made

    said = (
        r"^the layout of the stored weight of projection.fp8.in \(layer 1\) does not hold the bytes of the checkpoint's tensor: BandOrderWeight, "
        r"read back in the checkpoint's order, is another weight than the one it was made from$"
    )
    with pytest.raises(ValueError, match=said):
        load(stored=(IN_AT_ATTENTION,), layouts={IN_AT_ATTENTION: keys_and_values_swapped})


# ---------------------------------------------------------------------- the session
def _asks_for_its_operands(model, layout=True):
    """A stand-in for the block of an attention layer of a pass: the reference chain under another type, which says what the
    adapter of the block says -- that it multiplies on the stored in-projection of an attention layer in the band order
    and on its stored out-projection as the checkpoint has it."""
    from model_samples.providers import fe

    def make(served):
        class AsksForItsOperands(served):
            stored_operands = {IN_AT_ATTENTION: (lambda merged: fe.attention_band_order(merged, model)) if layout else None, OUT_AT_ATTENTION: None}

        return AsksForItsOperands

    return make


def _on_the_kept_order(seen):
    """A stand-in for the in-projection of a decode step: the reference multiply on the stored codes in the row order the
    load kept them -- what a kernel on the codes does -- wherever the load kept a band order, and the reference chain
    elsewhere.  ``seen`` counts the calls on a band order."""
    from model_samples.weights import BandOrderRows, BandOrderWeight, Dequantized

    def make(served):
        class OnTheKeptOrder(served):
            any_row_order = True

            def __call__(self, qx, weight, site=""):
                stored = getattr(weight, "stored", None)
                if not isinstance(stored, BandOrderWeight):
                    return super().__call__(qx, weight, site)
                seen.append(site)
                as_kept = Dequantized(stored.codes.view(torch.float8_e4m3fn).to(torch.bfloat16), stored.scale)
                return stored.written(super().__call__(qx, as_kept, site))

            def compared(self, out):
                return out.row_major() if isinstance(out, BandOrderRows) else out

        return OnTheKeptOrder

    return make


def _pair(model, sequences, capacity, session=None, **stand_ins):
    """Two sessions of the reference stack on one load, on the CPU: one feeds its prompt through decode steps, the other in
    prompt passes; the plans of both are resolved with ``stand_ins`` in place.  ``session``: further keywords of both
    sessions.  -> ``(decode, passes)``, loaded."""
    from model_samples import Session, TextIO

    text = TextIO.synthetic(model.geometry.vocab)
    common = dict(sequences=sequences, stack="reference", device="cpu", capacity=capacity, **(session or {}))
    decode = Session(model, text, **common)
    passes = Session(model, text, share=decode, prefill=ROUTE, **common)
    with _served_by(**stand_ins):
        decode.plan_table([passes])
    decode.load()
    passes.load()
    return decode, passes


def _prompts(sequences, tokens, seed=1, vocab=272):
    generator = torch.Generator().manual_seed(seed)
    return [torch.randint(0, vocab, (tokens,), generator=generator) for _ in range(sequences)]


def _fed(session, prompts, steps=3):
    """A session behind ``prompts`` and ``steps`` decode steps: the ids of every step, their logits, and what the next
    step starts from."""
    ids = session.prefill(prompts)
    chosen = [session.read(ids)]
    for _ in range(steps):
        ids = session.step(ids)
        chosen.append(session.read(ids))
    return SimpleNamespace(ids=chosen, logits=[logits.clone() for logits in session.record.logits[: session.record.count]], standing=session.state.standing())


def _named(checks):
    """The lines of a comparison by their names, in their order: every line that does not stand under another."""
    return {line[2:20].strip(): line for line in checks.lines[1:] if not line.startswith("    ")}


def _block_rows(checks):
    """The lines of the attention layer's kernel row under the lines **blocks of a pass** of a comparison, in their order."""
    return [line for line in checks.lines if line.startswith("    attention.prompt ")]


def _on_kernels(decode):
    """``decode`` says that a block of its decode step is on a kernel (``Session.step_kernels``), as a provider stack does:
    the byte lines of a comparison with it are then reported, never gated."""
    decode.step_kernels = lambda: ["attention.core"]
    return decode


@pytest.mark.cpu_only_test
def test_a_block_of_a_whole_layer_asks_for_the_stored_weights_it_is_handed():
    """A block whose call takes the weights of a whole layer names the stored weights it multiplies on, by call site, each
    with its layout (``Block.stored_operands``).  The load of the run then keeps those weights on their stored format
    -- the in-projection of an attention layer in the band order, its out-projection as the checkpoint has it --
    beside their bf16 copies, and no other weight on a stored format.  The decode steps of both sessions multiply the
    in-projection on the kept order, their rows carry it to the preparation, and every id, every logit and the state
    behind the last step are, byte for byte, those of the same run on a load in the checkpoint's order."""
    from model_samples.weights import BandOrderWeight, ScaledTensor

    model, seen = _tiny_model(), []
    prompts = _prompts(2, 70)
    plain_decode, plain_passes = _pair(model, 2, 80)
    assert plain_decode.stored_weights() == () and plain_decode.stored_layouts() == {} and plain_decode.weights.laid_out == ()
    decode, passes = _pair(model, 2, 80, torch_ref__attention_prompt=_asks_for_its_operands(model), torch_ref__linear=_on_the_kept_order(seen))
    assert decode.stored_weights() == (IN_AT_ATTENTION, OUT_AT_ATTENTION) and decode.uncopied_weights() == ()
    assert decode.stored_weights(own=True) == () and passes.stored_weights(own=True) == (IN_AT_ATTENTION, OUT_AT_ATTENTION)
    assert list(decode.stored_layouts()) == [IN_AT_ATTENTION] and decode.weights.laid_out == (IN_AT_ATTENTION,)
    assert decode.weights is passes.weights and decode.weights.stored == (IN_AT_ATTENTION, OUT_AT_ATTENTION)
    for kind, layer, other in zip(model.geometry.layer_kinds, decode.weights.layers, plain_decode.weights.layers):
        assert _same(layer.in_proj.data, other.in_proj.data) and _same(layer.out_proj.data, other.out_proj.data), "the copies stay, in the checkpoint's order"
        forms = (type(layer.in_proj.stored), type(layer.out_proj.stored))
        assert forms == ((BandOrderWeight, ScaledTensor) if kind == FA else (type(None), type(None)))

    theirs = [_fed(plain_decode, prompts), _fed(plain_passes, prompts)]
    seen.clear()  # what the two loads launched before their first step
    mine = [_fed(decode, prompts), _fed(passes, prompts)]
    # the decode session: one call per token and per attention layer; the session of the route: one per decode step behind its pass
    assert seen == ["full_attention.qkv"] * (70 + 3 + 3), "the in-projection of the attention layer multiplied on the band order, and no other"
    for a, b in zip(mine, theirs):
        assert a.ids == b.ids and len(a.logits) == len(b.logits) and all(_same(x, y) for x, y in zip(a.logits, b.logits))
        assert all(_same(x, y) for layer, other in zip(a.standing, b.standing) for x, y in zip(layer, other))
    assert mine[0].ids == mine[1].ids, "and the pass leaves what the decode steps leave"


@pytest.mark.cpu_only_test
def test_two_row_orders_of_one_weight_are_a_wrong_table():
    """A load keeps one stored form of a weight.  Where a block of a whole layer asks for the band order of an in-projection
    and the block of that weight in another plan of the run multiplies on the checkpoint's row order alone -- it says
    ``stored_weights`` and not that it takes any row order -- the run ends in front of its load, with both blocks
    named.  A session that runs on weights loaded without the layout, or without the stored format, is told so before
    its first call."""
    from model_samples import Session, TextIO

    model = _tiny_model()

    def fixed_order(served):
        class OnTheCheckpointOrder(served):
            stored_weights = True

        return OnTheCheckpointOrder

    text = TextIO.synthetic(model.geometry.vocab)
    common = dict(sequences=1, stack="reference", device="cpu", capacity=16)
    decode = Session(model, text, **common)
    passes = Session(model, text, share=decode, prefill=ROUTE, **common)
    said = (
        rf"^the provider table is wrong: two plans of this run multiply on two layouts of the stored weight of {IN_AT_ATTENTION} "
        r"\(AsksForItsOperands, OnTheCheckpointOrder\); a load keeps one$"
    )
    with _served_by(torch_ref__attention_prompt=_asks_for_its_operands(model), torch_ref__linear=fixed_order):
        with pytest.raises(ValueError, match=said):
            decode.plan_table([passes])

    # a load made for a plan without the block: the session of the route finds neither the stored format nor the layout
    decode = Session(model, text, **common)
    decode.plan_table()
    decode.load()
    late = Session(model, text, share=decode, prefill=ROUTE, **common)
    with _served_by(torch_ref__attention_prompt=_asks_for_its_operands(model)):
        late.resolve()
    with pytest.raises(ValueError) as missing:
        late.load()
    assert (
        str(missing.value)
        == f"torch_ref.attention_prompt multiplies on the stored format of the weight of {IN_AT_ATTENTION}, and the load kept none: {OTHER_PLAN}"
    )
    decode.weights.stored = (IN_AT_ATTENTION, OUT_AT_ATTENTION)  # a load that kept the stored formats as the checkpoint has them
    with pytest.raises(ValueError) as unordered:
        late.load()
    assert str(unordered.value) == (
        f"torch_ref.attention_prompt multiplies on the stored weight of {IN_AT_ATTENTION} in its own row order, and the load kept it in the checkpoint's: {OTHER_PLAN}"
    )


# ---------------------------------------------------------------------- the block's rows and its adapter, on stated facts
BLOCK_KEY, CHAIN_KEY, BLOCK_ENTRY = "fe.gated_attention_block_extend", "torch_ref.attention_prompt", "cudnn.GatedAttentionBlockFwd"
BAND = "attention_block_extend"
#: how the line of the attention layer's kernel row ends under the line ``blocks of a pass`` of a comparison
HELD, OUTSIDE = f"  [band: {BAND}]  PASS", f"  [band: {BAND}]  FAIL"


@pytest.mark.cpu_only_test
def test_the_attention_layer_of_a_pass_has_the_blocks_rows_where_the_block_has_run():
    """The attention layer of a prompt pass has two rows of ``cudnn.GatedAttentionBlockFwd`` in front of its reference chain:
    one sequence at 2 tokens to the rows of a pass and four sequences at 2 to a quarter of them each (``PASS_ROWS`` of
    the family's configuration; no length is written here), on compute capability 10.0, 10.3 and 10.7 -- each class by
    its name, never as ``cc10.x`` --, in the two stacks whose rows are kernels on the stored formats, at the published
    widths.  Every other shape, class, stack and width resolves to the chain.  The adapter says on stated facts what a plan and a load read from it: the entry, its
    kernels as census entries (eight launches a call, each held by the head of its name, in front of the pattern
    that catches a kernel no entry names), the stored weights of the layer it multiplies on, the pool of pages and
    the tables it reads, that a pass is not recorded, and its twin: the layer's chain kept stage by stage."""
    from model_samples import census, providers, tie_out
    from model_samples.blocks import DeviceFacts, plan
    from model_samples.providers import fe, torch_ref
    from model_samples.qwen_dense import QwenDense, configs

    table = configs.PROMPT_PROVIDERS
    one, four, chain = table["attention.prompt"]
    assert (one.key, four.key, chain.key) == (BLOCK_KEY, BLOCK_KEY, CHAIN_KEY)
    assert providers.ENTRY_NAMES[BLOCK_KEY] == BLOCK_ENTRY and providers.factories()[BLOCK_KEY] is fe.GatedAttentionExtendBlock
    assert BAND in tie_out.BANDS and "0.999" in tie_out.BANDS[BAND] and "0.02" in tie_out.BANDS[BAND]
    assert configs.BLOCK_WIDTHS == (("hidden", 5120), ("attn_heads", 24), ("attn_kv_heads", 4), ("attn_head_dim", 256), ("rotary_dim", 64))
    longest = {1: configs.PASS_ROWS, 4: configs.PASS_ROWS // 4}  # a full pass at either sequence count
    for row, sequences, tokens in ((one, 1, longest[1]), (four, 4, longest[4])):
        assert (row.classes, row.stacks, row.band, row.fallback, row.widths) == (
            ("cc10.0", "cc10.3", "cc10.7"),
            ("native", "fe-entries"),
            BAND,
            "",
            configs.BLOCK_WIDTHS,
        )
        assert (
            row.serves_run(sequences, 2)
            and row.serves_run(sequences, tokens)
            and not row.serves_run(sequences, 1)
            and not row.serves_run(sequences, tokens + 1)
        )
        assert (
            not row.serves_run(sequences + 1, 2)
            and all(row.serves_class(cc) for cc in ((10, 0), (10, 3), (10, 7)))
            and not any(row.serves_class(cc) for cc in ((10, 1), (12, 0), (8, 0)))
        )
        assert row.serves.startswith(f"{sequences} sequence{'s' if sequences > 1 else ''} x 2-{tokens:,} tokens, ")

    def served(cc, sequences, tokens, stack, model=None):
        passes = (model or QwenDense()).pass_model()
        resolved = plan(table, passes.regimes, DeviceFacts(cc), sequences, tokens, stack, model=passes, source=passes.table_source)
        return resolved.rows["attention.prompt"].key, resolved["attention.prompt"]

    for stack in ("native", "fe-entries"):
        for cc in ((10, 0), (10, 3), (10, 7)):  # the three classes the rows name: the block on each, at the same shapes
            for sequences, tokens in ((1, 2), (1, 64), (1, 65), (1, longest[1]), (4, 2), (4, 65), (4, longest[4])):
                key, block = served(cc, sequences, tokens, stack)
                assert key == BLOCK_KEY and type(block) is fe.GatedAttentionExtendBlock, (stack, cc, sequences, tokens)
        for cc, sequences, tokens in (
            ((10, 0), 2, 64),
            ((10, 0), 8, 128),
            ((10, 0), 16, 64),
            ((10, 3), 2, 64),
            ((10, 7), 16, 64),
            ((10, 1), 1, 65),
            ((12, 0), 4, 64),
            ((8, 0), 1, 65),
        ):
            assert served(cc, sequences, tokens, stack)[0] == CHAIN_KEY, (stack, cc, sequences, tokens)
    assert all(served((10, 0), 1, 65, stack)[0] == CHAIN_KEY for stack in ("reference", "fe-cublas"))
    assert served((10, 0), 1, 65, "native", QwenDense.reduced())[0] == BLOCK_KEY, "the published widths at fewer layers"
    assert served((10, 0), 1, 65, "native", _tiny_model())[0] == CHAIN_KEY, "other widths: the chain"

    _, block = served((10, 0), 4, longest[4], "native")
    assert (block.entry, block.provider, block.compiles, block.captures) == (BLOCK_ENTRY, "cuDNN FE", True, False)
    assert (block.cache_page, block.attended_tables, block.state_args, block.stored_weights) == (64, True, (5,), False)
    assert list(block.stored_operands) == [IN_AT_ATTENTION, OUT_AT_ATTENTION] and block.stored_operands[OUT_AT_ATTENTION] is None
    assert callable(block.stored_operands[IN_AT_ATTENTION]), "the in-projection in the band order, the out-projection as the checkpoint has it"
    launched = [
        "attention_block_fp8_matmul",
        "attention_block_qk_norm_rope",
        "attention_block_cache_write",
        "attention_block_attention_setup",
        "attention_block_attention",
        "attention_block_gate",
        "attention_block_quantize_fp8",
    ]
    exact = [k for k in block.kernels if k.relation == "exact"]
    assert [k.id for k in exact] == [*launched, "attention_block_fp8_matmul"], "in launch order: the multiply's kernel first and last"
    assert all(k.launches == 1 for k in exact)
    assert all((k.origin, k.relation, k.shape) == ("cuDNN FE", "exact", "") for k in exact), "held by name: the block states no launch shape"
    ids = [family for family, _ in census.FAMILIES]
    assert all(ids.index(k.id) < ids.index("cudnn_fe") for k in exact), "in front of the pattern of a kernel that no entry names"
    # ... and beside the eight what the adapter itself launches for a call, in front of them: PyTorch's own, as a family
    assert block.kernels[:8] == tuple(exact) and block.kernels[8:] == providers.PYTORCH_CHAIN
    assert [(k.id, k.origin, k.relation, k.launches) for k in providers.PYTORCH_CHAIN] == [("pytorch", "PyTorch", "fallback", None)]
    assert block.launch_facts(longest[1]) is None and block.serving() == (BLOCK_ENTRY, ())
    block.first_use(4, longest[4])
    assert not fe._BLOCKS, "a plan on stated facts declares nothing"
    with pytest.raises(ValueError, match=r"claims a call of 1 token per sequence; the block's EXTEND form starts at 2$"):
        block.check_support(4, 1)
    twin = block.twin(None)
    assert type(twin) is torch_ref.AttentionPromptStages and block.twin(None) is twin and twin.state_args == (5,)
    assert twin.entry == "torch_ref.attention_prompt with its stages" and twin.terms is None


@pytest.mark.cpu_only_test
def test_a_merge_rule_that_keeps_a_scale_per_weight_row_leaves_the_attention_layer_on_its_chain(monkeypatch):
    """The block multiplies on the merged in-projection of an attention layer with its ONE scale, and its rows say so
    (``one_scale``).  A session whose merge rule keeps one scale per weight row (``merge_rule="own_scale"``, with the
    step's in-projection on another row, as such a session names it) is planned on the layer's reference chain: the
    table names the block in the chain's row, the load is asked for no layout of that weight, and the weight the
    family's loader merges under that rule -- three stored tensors, three scales -- is kept as it was merged.  Under
    the default rule the same session has the block's row, and the layout its plan returns lays the weight merged
    under that rule out in the band order, whose way back is the merged codes.  The block's row by name declines the
    rule it does not take, with the rule to load with.  Stated device facts, the published widths, no load: the
    layouts are applied as the family's loader applies them, to weights ``merge_scaled`` made."""
    from dataclasses import replace

    from model_samples import Session, TextIO, blocks
    from model_samples.providers import fe
    from model_samples.qwen_dense import QwenDense, configs
    from model_samples.weights import BandOrderWeight, ScaledTensor, merge_scaled, quantize_fp8

    monkeypatch.setattr(blocks.DeviceFacts, "probe", classmethod(lambda cls, device: cls((10, 0), "stated device", 148, 0, 200 << 30)))
    monkeypatch.setattr(blocks.Plan, "memory", lambda self, need, *more: "sentence")
    monkeypatch.setattr(blocks.Plan, "first_use", lambda self: None)
    full = QwenDense()
    text, g = TextIO.synthetic(full.geometry.vocab), full.geometry
    generator = torch.Generator().manual_seed(7)

    def stored(rows, scale):  # one stored tensor of the layer's in-projection, at a scale of its own
        return quantize_fp8((torch.randn(rows, g.hidden, generator=generator) * g.hidden**-0.5).to(torch.bfloat16), scale)

    queries, keys = 2 * g.attn_heads * g.attn_head_dim, g.attn_kv_heads * g.attn_head_dim
    parts = [stored(queries, 0.01), stored(keys, 0.02), stored(keys, 0.005)]  # the queries with their gates, the keys, the values

    def planned(merge_rule, **overrides):
        named = {"projection.fp8.in": "cublas.bf16_dequantized", **overrides}
        session = Session(full, text, sequences=1, stack="fe-entries", device="cuda:0", capacity=600, prefill=ROUTE, overrides=named, merge_rule=merge_rule)
        return session, session.plan_table()

    def kept(session, merge_rule):
        """``(merged, kept)``: the layer's in-projection as the family's loader merges it, and as it keeps it -- in the
        layout the plans of the session ask for, where they ask for one."""
        merged = merge_scaled(parts, merge_rule)
        layout = session.stored_layouts().get(IN_AT_ATTENTION)
        return merged, merged if layout is None else layout(merged)

    def line_of(table):
        return next(line for line in table.splitlines() if line.split()[:1] == ["attention.prompt"])

    chain_reason = "fallback: reference chain, its preparation and core token by token"
    # the default rule: one scale, the block's row, and the band order of what the loader merged
    session, table = planned("largest_scale")
    chunk = session.pass_plans[session.pass_chunk]
    assert chunk.rows["attention.prompt"].key == BLOCK_KEY and chunk.declined == {} and BLOCK_ENTRY in line_of(table)
    # the load keeps the stored in-projection -- under the block's name, where the graph of a full pass multiplies on the codes of its
    # every call -- and the layout of the attention layers' call site is the block's band order
    assert IN_AT_ATTENTION.split(" at ")[0] in session.stored_weights() and IN_AT_ATTENTION in session.stored_layouts()
    merged, banded = kept(session, "largest_scale")
    assert isinstance(merged, ScaledTensor) and merged.scale == 0.02, "re-quantised at the largest scale of its parts"
    assert isinstance(banded, BandOrderWeight) and banded.scale == merged.scale and not _same(banded.codes, merged.codes)
    assert _same(banded.row_major().codes, merged.codes), "the band order holds the bytes the loader merged"

    # one scale per weight row: the chain, by the row's own word, and nothing of the weight is laid out
    session, table = planned("own_scale")
    merged, as_kept = kept(session, "own_scale")
    assert as_kept is merged and merged.scale.shape == (queries + 2 * keys,), "kept as merged: one scale per weight row"
    assert torch.equal(merged.scale, torch.cat([torch.full((len(part.codes),), part.scale) for part in parts])), "every part's own scale"
    assert _same(merged.codes, torch.cat([part.codes for part in parts])), "... and every part's own codes"
    chunk = session.pass_plans[session.pass_chunk]
    reason = f"{BLOCK_ENTRY} takes one scale per weight; the merge rule 'own_scale' keeps one per weight row"
    # ... and the plan passes over the graph's rows of the two projections of a linear-attention layer for the same reason, in their entry's words
    graph = blocks.entry_name("fe.batch_invariant_matmul_fp8")
    passed_over = {block: reason.replace(BLOCK_ENTRY, graph) for block in ("projection.fp8.in", "projection.fp8.out")}
    assert chunk.rows["attention.prompt"].key == CHAIN_KEY and chunk.declined == {"attention.prompt": reason, **passed_over}
    assert line_of(table).endswith(f"{chain_reason} ({reason})") and BLOCK_ENTRY not in line_of(table).split("fallback: ")[0]
    assert IN_AT_ATTENTION not in session.stored_weights() and OUT_AT_ATTENTION not in session.stored_weights()
    assert session.pass_plan(33).rows["attention.prompt"].key == CHAIN_KEY, "a part of the prompt: the chain as well"
    with pytest.raises(ValueError, match=r"with its one scale; this weight has one scale per weight row$"):
        fe.attention_band_order(merged, full)  # what the row is passed over for
    with pytest.raises(NotImplementedError, match=rf'^{re.escape(reason)}: load with the merge rule "largest_scale", or select another declared row'):
        planned("own_scale", **{"attention.prompt": BLOCK_KEY})  # the row that was asked for: its decline is the answer
    session, table = planned("own_scale", **{"attention.prompt": CHAIN_KEY})
    by_name = session.pass_plans[session.pass_chunk]
    assert by_name.declined == passed_over and line_of(table).endswith(chain_reason), "the chain by name: no row of the block was passed over"

    # the rows alone: what a row multiplies on with one scale is data of the table, asked of the family per call site
    one, four, chain = configs.PROMPT_PROVIDERS["attention.prompt"]
    passes, facts = full.pass_model(), blocks.DeviceFacts((10, 0))
    assert one.one_scale == four.one_scale == ("full_attention.qkv",) and chain.one_scale == ()

    def selected(merge_rule, key=None):
        return blocks.select_row("attention.prompt", [one, four, chain], facts, 4, 64, "native", key, passes, merge_rule).key

    assert (selected("largest_scale"), selected("own_scale"), selected("own_scale", CHAIN_KEY)) == (BLOCK_KEY, CHAIN_KEY, CHAIN_KEY)
    with pytest.raises(NotImplementedError, match=rf"^{re.escape(reason)}: "):
        selected("own_scale", BLOCK_KEY)
    assert all(row.serves_merge(model, "largest_scale") for row in (one, four, chain) for model in (full, passes, None))
    assert not any(row.serves_merge(model, "own_scale") for row in (one, four) for model in (full, passes, None))
    assert chain.serves_merge(passes, "own_scale") and chain.serves_merge(None, "own_scale"), "a row that names no weight serves every rule"
    out = replace(one, one_scale=("full_attention.out",))  # one stored tensor: one scale under every rule, where the family says so
    assert out.serves_merge(full, "own_scale") and not out.serves_merge(None, "own_scale"), "a model that does not say is asked for the default rule"


@pytest.mark.cpu_only_test
def test_the_twin_of_the_block_is_the_layers_chain_kept_stage_by_stage():
    """The twin the block is judged with is the reference chain of the layer with what it forms on the way: its branch and
    what it leaves in the cache are the chain's, byte for byte, and it keeps the gated attention output before its
    8-bit cast, the code bytes of that cast -- the static quantisation of the gated output at the scale it keeps --
    and the position, the tokens and the sequences of the call."""
    from model_samples.providers import torch_ref
    from model_samples.state import DecodeState
    from model_samples.weights import quantize_fp8

    decode, _ = _pair(_tiny_model(), 3, 40)
    model, weights = decode.model, decode.weights
    kinds, eps, acc = model.geometry.layer_kinds, model.norm_eps, torch.float64
    sequences, tokens, start = 3, 5, 2
    generator = torch.Generator().manual_seed(11)
    w = weights.layers[1]
    hidden = (torch.randn(sequences * tokens, model.geometry.hidden, generator=generator) * 0.5).to(torch.bfloat16)
    q = torch_ref.quantize(hidden.float(), w.in_quant)
    chain, staged = (DecodeState(kinds, sequences, 40, model.state_shapes(), "cpu") for _ in range(2))
    branch = torch_ref.attention_prompt(q, w.in_proj, w.attn, w.out_quant, w.out_proj, chain.layers[1], start, tokens, eps, acc)
    kept, terms = torch_ref.attention_prompt_stages(q, w.in_proj, w.attn, w.out_quant, w.out_proj, staged.layers[1], start, tokens, eps, acc)
    assert _same(kept, branch) and bool(branch.float().abs().sum() > 0)
    assert all(_same(a, b) for a, b in zip(chain.layers[1].tensors(), staged.layers[1].tensors())) and bool(chain.layers[1].tensors()[0].any())
    g = model.geometry
    assert tuple(terms.gated.shape) == (sequences * tokens, g.attn_heads * g.attn_head_dim) and terms.gated.dtype == torch.bfloat16
    assert (terms.position, terms.tokens, terms.sequences, terms.scale) == (start, tokens, sequences, float(w.out_quant.scale))
    assert terms.codes.dtype == torch.uint8 and _same(terms.codes, quantize_fp8(terms.gated, terms.scale).codes)


# ---------------------------------------------------------------------- the band of a call of the block
def _a_call(sequences=4, tokens=3, position=62, seed=5):
    """One call of a block of a whole attention layer and its twin's, as the tie-out is handed them: outputs that agree with
    the chain inside every bar of the band, on a pool of two pages per sequence or more whose rows at the call's
    positions (they cross a page border) both wrote -- the block's every element within a hundredth of the chain's:
    its own bytes, inside the cosine of a row.  -> a namespace of the judge's arguments."""
    from model_samples.weights import quantize_fp8

    generator = torch.Generator().manual_seed(seed)
    rows, heads, width, page, scale = sequences * tokens, 2, 4, 64, 0.05
    pages = max(2, -(-(position + tokens) // page))

    def bf16(*shape, amplitude=1.0):
        return ((torch.rand(*shape, generator=generator) * 2 - 1) * amplitude).to(torch.bfloat16)

    ref_gated = bf16(rows, 16)
    ref_gated[0, :3] = torch.tensor([2.5, -3.0, 2.0], dtype=torch.bfloat16)  # from the scope's magnitude on: printed, never gated
    gated = (ref_gated.float() + (torch.rand(rows, 16, generator=generator) - 0.5) * 0.01).to(torch.bfloat16)
    ref_branch = bf16(rows, 10)
    branch = (ref_branch.float() * 1.001).to(torch.bfloat16)
    ref_pool = bf16(sequences * pages, heads, page, 2 * width)
    pool = ref_pool.clone()
    at = [(s * pages + (position + t) // page, (position + t) % page) for s in range(sequences) for t in range(tokens)]
    index = torch.tensor(at)
    near = 1 + (torch.rand(rows, heads, 2 * width, generator=generator) - 0.5) * 0.02
    pool[index[:, 0], :, index[:, 1]] = (ref_pool[index[:, 0], :, index[:, 1]].float() * near).to(torch.bfloat16)  # the block's rows: its own bytes
    written = pool[index[:, 0], :, index[:, 1]]
    terms = SimpleNamespace(gated=ref_gated, codes=quantize_fp8(ref_gated, scale).codes, position=position, tokens=tokens, sequences=sequences, scale=scale)
    return SimpleNamespace(
        out=[branch, gated, quantize_fp8(gated, scale).codes, written[..., :width].clone(), written[..., width:].clone()],
        ref=[ref_branch, ref_gated, terms.codes],
        pool=pool,
        ref_pool=ref_pool,
        twin=SimpleNamespace(terms=terms),
        index=index,
    )


def _judged(call):
    from model_samples import tie_out

    stats = tie_out.BlockStats(BAND)
    stats.calls = 1
    tie_out.BlockTap._judge(stats, tuple(call.out), tuple(call.ref), [(call.pool,)], [(call.ref_pool,)], 0, call.twin)
    return stats


@pytest.mark.cpu_only_test
def test_a_call_of_the_block_is_held_to_its_band():
    """The band of the block against the layer's chain, item by item (``attention_block_extend``).  A call inside every bar
    passes, and its line says what was gated and what was printed.  Each gated item fails alone: the cosine of a
    sequence's branch rows, the cosine of its gated output, the cosine of one key row and of one value row the call
    wrote against the chain's row -- a row the block wrote AND read, so the pool holds what its attention read --, a
    pool row at the call's positions that is not the row the block's attention read, a byte of the pool outside
    those rows, an 8-bit operand that is not the cast of the block's own gated output, a value that is not finite.
    What is printed gates nothing: a gated element farther than 0.02 from the chain's -- counted below magnitude 2
    and from it on --, and the bytes of the block's key and value rows and of its codes against the chain's.  The
    gates are the same at every shape."""
    from model_samples import tie_out
    from model_samples.weights import quantize_fp8

    assert (tie_out.BLOCK_COSINE, tie_out.BLOCK_ABSOLUTE, tie_out.BLOCK_SCOPE) == (0.999, 2e-2, 2.0)
    held = _judged(_a_call())
    assert held.ok and held.finite and held.pool_equal and held.state_equal and held.cast_equal and held.inside_over == 0
    assert held.cosine > 0.999 and held.gated_cosine > 0.999 and 0 < held.worst_units <= 0.011 and (held.beyond, held.beyond_over) == (3, 0)
    assert held.elements == 12 * 16 - 3 and held.keys_outside > 0 and held.other_value > 0, "the block's rows are its own bytes: printed"
    assert held.key_units > 1 and held.value_units > 1 and f"(at most {held.key_units:.2f} bf16 units away)" in held.line()
    assert 0.999 < held.key_cosine < 1 and 0.999 < held.value_cosine < 1, "and inside the cosine of a row against the chain's: gated"
    line = held.line()
    assert (
        line.startswith("branch cosine >= 1.000000, gated output cosine >= 0.9999")
        and f", key row cosine >= {held.key_cosine:.6f}, value row cosine >= {held.value_cosine:.6f}; 189 gated elements below magnitude 2, " in line
        and "; 189 gated elements below magnitude 2, 0 of them beyond 0.02, largest distance 0.0" in line
    )
    assert f"a cosine above {tie_out.BLOCK_COSINE:g} against the chain's row" in tie_out.BANDS[BAND], "the bar of the rows is the band's one cosine"
    assert (
        "; 3 from that magnitude on, 0 of them beyond 0.02, largest 0.0" in line
        and " (printed, not gated); the pool rows of a call those its attention read; " in line
    )
    assert "the rest of the pool untouched; the 8-bit operand the cast of the gated output; against the chain " in line and line.endswith(
        "another byte (printed, not gated)"
    )
    assert f"against {tie_out.BLOCK_ABSOLUTE:g}" in tie_out.BANDS[BAND] and "gates nothing" in tie_out.BANDS[BAND]

    def failed(change, **shape):
        call = _a_call(**shape)
        change(call)
        return _judged(call)

    def far_branch(call):  # one sequence's rows turned away from the chain's
        call.out[0][3:6] = -call.out[0][3:6]

    def far_gated(call):  # the rows of the last sequence turned around
        call.out[1][-3:] = call.out[1][-3:].flip(1)
        call.out[2] = quantize_fp8(call.out[1], call.twin.terms.scale).codes

    def far_element(call):  # below the scope's magnitude, farther than the bar
        call.out[1][4, 7] = (call.ref[1][4, 7].float() + 0.03).to(torch.bfloat16)
        call.out[2] = quantize_fp8(call.out[1], call.twin.terms.scale).codes

    def far_large_element(call):  # the chain's magnitude is 2.5 there
        call.out[1][0, 0] = (call.ref[1][0, 0].float() + 0.06).to(torch.bfloat16)
        call.out[2] = quantize_fp8(call.out[1], call.twin.terms.scale).codes

    def far_key_row(call):  # a key row the block made wrongly, wrote and read: the pool holds what the attention read
        page, row = call.index[5]
        call.out[3][5, 1] = -call.out[3][5, 1]
        call.pool[page, 1, row, : call.out[3].shape[-1]] = call.out[3][5, 1]

    def far_value_row(call):  # zeros
        page, row = call.index[0]
        call.out[4][0, 0] = 0
        call.pool[page, 0, row, call.out[3].shape[-1] :] = 0

    def other_key_row(call):  # the pool holds another row than the attention read
        call.out[3][5, 1, 2] = -call.out[3][5, 1, 2] - 1

    def other_value_row(call):
        call.out[4][0, 0, 0] = -call.out[4][0, 0, 0] - 1

    def written_elsewhere(call):  # a row of no position of the call
        call.pool[1, 0, 7, 3] += 1

    def other_cast(call):
        call.out[2][2, 5] ^= 1

    def not_finite(call):
        call.out[0][1, 1] = float("inf")

    for change, flags in (
        (far_branch, ["cosine"]),
        (far_gated, ["gated_cosine"]),
        (far_key_row, ["key_cosine"]),
        (far_value_row, ["value_cosine"]),
        (other_key_row, ["pool_equal"]),
        (other_value_row, ["pool_equal"]),
        (written_elsewhere, ["state_equal"]),
        (other_cast, ["cast_equal"]),
        (not_finite, None),  # a value that is not finite spoils the cosine of its rows as well
    ):
        stats = failed(change)
        assert not stats.ok, change.__name__
        bars = {"cosine": stats.cosine > 0.999, "gated_cosine": stats.gated_cosine > 0.999}
        bars.update(key_cosine=stats.key_cosine > 0.999, value_cosine=stats.value_cosine > 0.999)
        bars.update(pool_equal=stats.pool_equal, state_equal=stats.state_equal, cast_equal=stats.cast_equal, finite=stats.finite)
        assert not stats.finite if flags is None else [name for name, fine in bars.items() if not fine] == flags, change.__name__
    assert "NOT THOSE ITS ATTENTION READ" in failed(other_key_row).line() and "the rest of the pool WRITTEN" in failed(written_elsewhere).line()
    assert "NOT THE CAST OF THE GATED OUTPUT" in failed(other_cast).line()
    wrong_row = failed(far_key_row)
    assert wrong_row.pool_equal and ", key row cosine >= -1.000000, " in wrong_row.line() and "those its attention read" in wrong_row.line()
    assert ", value row cosine >= 0.000000; " in failed(far_value_row).line(), "a row of zeros is at cosine 0"

    # one far element moves no cosine: printed with its count, below the scope's magnitude and from it on, and gating nothing
    printed = failed(far_large_element)
    assert printed.ok and (printed.beyond, printed.beyond_over) == (3, 1) and printed.beyond_worst > 0.02 and printed.worst_units <= 0.011
    printed = failed(far_element)
    assert printed.ok and printed.inside_over == 1 and printed.worst_units > 0.02 and (printed.beyond, printed.beyond_over) == (3, 0)
    assert (
        f"; 189 gated elements below magnitude 2, 1 of them beyond 0.02, largest distance {printed.worst_units:.6f}; 3 from that magnitude on, "
        in printed.line()
    )
    # the gates are the same at every shape (two sequences; 600 tokens)
    for shape in (dict(sequences=2), dict(sequences=1, tokens=600, position=0)):
        assert failed(far_element, **shape).ok and failed(far_element, **shape).inside_over == 1, shape
        assert not failed(far_branch, **shape).ok and not failed(other_cast, **shape).ok, shape
        assert not failed(far_key_row, **shape).ok and not failed(far_value_row, **shape).ok, shape
    # a twin that keeps no stages is a wrong table, never a pass
    call = _a_call()
    call.twin = SimpleNamespace()
    with pytest.raises(
        ValueError,
        match=r"^the band attention_block_extend is judged against the layer's reference chain kept stage by stage: the block's twin keeps no stages$",
    ):
        _judged(call)
    # other outputs than the five: nothing can be compared, and the call fails
    call = _a_call()
    call.out = call.out[:3]
    assert not _judged(call).ok


@pytest.mark.cpu_only_test
def test_the_smallest_cosine_of_one_row_of_a_call_is_printed_with_its_row():
    """The gated cosines of the band are taken over all rows of a sequence at once, so one wrong row of a long call stays
    inside them: the last row of a branch of 2,000 rows, zeroed -- the row the first new token is made from -- leaves
    the cosine of its sequence above the bar and the call inside its band.  The band prints, under the block's line,
    the smallest cosine of ONE row of a call against the chain's row, of the gated output and of the branch, each with
    its layer, sequence and position: the zeroed row is named there, at cosine 0.  The line gates nothing -- no bar is
    declared for one row -- and a comparison prints it between the block's line and the band; what such a row costs
    the first new token is held on the line of the hand-over, by the family's logits band."""
    from model_samples import tie_out
    from model_samples.weights import quantize_fp8

    place = r"layer (\d+), sequence (\d+), position (\d+)"
    said = re.compile(
        rf"rows: the smallest cosine of one row against the chain's row: gated output (\S+) at {place}; branch (\S+) at {place} \(printed, not gated\)"
    )

    def rows(stats):
        found = said.fullmatch(stats.rows_line()).groups()
        return float(found[0]), tuple(int(n) for n in found[1:4]), float(found[4]), tuple(int(n) for n in found[5:])

    # a call inside every bar: both smallest rows are near the chain's, each at a row of the call (4 sequences, positions 62 to 64)
    held = _judged(_a_call())
    gated, gated_at, branch, branch_at = rows(held)
    assert held.ok and 0.999 < gated <= 1 and 0.999 < branch <= 1, held.rows_line()
    assert all(layer == 0 and sequence in range(4) and position in (62, 63, 64) for layer, sequence, position in (gated_at, branch_at))
    assert tie_out.BlockStats("bf16_rounding").rows_line() == "", "the line of this band alone"
    assert "nor does the smallest cosine of one row of the gated output and of the branch, printed under the line" in tie_out.BANDS[BAND]

    # the last row of a long call, zeroed: the cosine of the sequence does not see it, the printed line names it
    call = _a_call(sequences=1, tokens=2000, position=0)
    call.out[0][-1] = 0
    long = _judged(call)
    assert long.ok and long.cosine > 0.999, "one row of 2,000: inside the gated cosine of its sequence"
    assert "; branch 0.000000 at layer 0, sequence 0, position 1999 (printed, not gated)" in long.rows_line(), long.rows_line()
    assert rows(long)[0] > 0.999, "the gated output's rows are untouched"
    # a row of the gated output, of the third sequence of a call that starts off a page border: named by sequence and position
    call = _a_call()
    call.out[1][7] = 0  # 3 tokens a sequence from position 62: row 7 is sequence 2, position 63
    call.out[2] = quantize_fp8(call.out[1], call.twin.terms.scale).codes
    short = _judged(call)
    assert not short.ok and short.gated_cosine < 0.999, "one row of three: the gated cosine of its sequence fails"
    assert ": gated output 0.000000 at layer 0, sequence 2, position 63; branch " in short.rows_line(), short.rows_line()
    # over several calls the smallest stays, and a row that is not a number is the smallest of all
    stats = tie_out.BlockStats(BAND)
    for layer, change in ((3, None), (5, lambda call: call.out[0].__setitem__(4, 0)), (7, None)):
        call = _a_call()
        if change is not None:
            change(call)
        tie_out.BlockTap._judge(stats, tuple(call.out), tuple(call.ref), [(call.pool,)], [(call.ref_pool,)], layer, call.twin)
    assert "; branch 0.000000 at layer 5, sequence 1, position 63 (printed, not gated)" in stats.rows_line(), stats.rows_line()
    call = _a_call()
    call.ref[0][2, 0] = float("nan")
    tie_out.BlockTap._judge(stats, tuple(call.out), tuple(call.ref), [(call.pool,)], [(call.ref_pool,)], 9, call.twin)
    assert "; branch nan at layer 9, sequence 0, position 64 (printed, not gated)" in stats.rows_line(), stats.rows_line()

    # a comparison prints the line under the block's own and above the band; on a zeroed last row of 400 the block's line still passes
    model = _tiny_model()

    def last_row_zeroed(branch):
        branch = branch.clone()
        branch[-1] = 0
        return branch

    with _routed_pair(model, 1, 410, last_row_zeroed) as (decode, passes):
        checks = tie_out.prompt_checks(passes, decode, _prompts(1, 400))
    at = next(index for index, line in enumerate(checks.lines) if line.startswith("    attention.prompt "))
    block, printed, band = checks.lines[at : at + 3]
    assert band == f"    band {BAND}: {tie_out.BANDS[BAND]}" and checks.lines.count(band) == 1
    assert printed.startswith("      rows: the smallest cosine of one row against the chain's row: gated output 1.000000 at layer 1, sequence 0, position ")
    assert printed.endswith("; branch 0.000000 at layer 1, sequence 0, position 399 (printed, not gated)"), printed
    assert block.endswith(HELD), "printed, not gated: the cosine of the sequence's 400 rows is above the bar"
    # ... and what that row costs the first new token is held where the run's own feed is: its logits leave the family's band
    lines = _named(checks)
    assert not checks.ok and [name for name, line in lines.items() if line.endswith("    FAIL")] == ["hand-over"], checks.text()
    distance = re.search(
        r"; largest logit distance \S+ = ([0-9.]+) bf16 units of the largest logit  \[band: 4 units = 0\.125, declared\]; ", lines["hand-over"]
    )
    assert distance and float(distance.group(1)) > 4, lines["hand-over"]
    assert lines["next token"].endswith("    PASS") and lines["first new token"].endswith("byte-identical    PASS"), "the ids hold, and the held pass"
    assert float(re.search(r"branch cosine >= ([0-9.]+), ", block).group(1)) < 0.99999, "and it is not the cosine of an untouched branch"


# ---------------------------------------------------------------------- a checked pass
def _a_kernel_of_the_layer(model, spoil=None, marked=None, wrote=None):
    """A stand-in for the block of an attention layer of a pass: the layer's chain under another type that says what the
    adapter of the block says -- the stored weights it multiplies on, the pool of pages and the tables it reads, its
    twin (the chain kept stage by stage) -- and hands the tie-out the five tensors the adapter hands it: the branch,
    the gated output, its codes, and the key and value rows of the call's positions as the pool holds them.
    ``spoil(branch)`` changes the branch it returns.  ``marked``: a list; the stand-in then leaves one value element of
    the first row it wrote one bf16 place off the chain's -- rows that are its own, bit for bit -- and adds, per
    call, ``(position, the pool as the call found it, the pool as it left it)``.  ``wrote(pool, at, width)`` changes the
    pool behind the chain's write and in front of the rows the stand-in says its attention read -- ``at``: the page and
    the row of that page of every row of the call, in the call's order; ``width``: of a key -- so a row it changes is
    one the kernel made wrongly, wrote AND read."""
    from model_samples.providers import fe, torch_ref

    def make(served):
        class ServedByAKernel(served):
            stored_operands = {IN_AT_ATTENTION: lambda merged: fe.attention_band_order(merged, model), OUT_AT_ATTENTION: None}
            cache_page = 64
            attended_tables = True
            _stages = None
            _last = None

            def twin(self, reference):
                if self._stages is None:
                    self._stages = torch_ref.AttentionPromptStages(self.row, self.model, self.facts, self.options)
                return self._stages

            def __call__(self, q, in_proj, params, out_quant, out_proj, cache, position, tokens):
                found = cache.tensors()[0].clone() if marked is not None else None
                out, terms = torch_ref.attention_prompt_stages(q, in_proj, params, out_quant, out_proj, cache, position, tokens, self.eps, self.acc)
                pool, width = cache.tensors()[0], self.model.geometry.attn_head_dim
                pages = pool.shape[0] // terms.sequences
                if marked is not None:
                    pool[position // 64, 0, position % 64, -1:].view(torch.int16).bitwise_xor_(1)
                    marked.append((position, found, pool.clone()))
                at = torch.tensor([(s * pages + (position + t) // 64, (position + t) % 64) for s in range(terms.sequences) for t in range(tokens)])
                if wrote is not None:
                    wrote(pool, at, width)
                read = pool[at[:, 0], :, at[:, 1]]
                self._last = (terms.gated, terms.codes, read[..., :width].clone(), read[..., width:].clone())
                return out if spoil is None else spoil(out)

            def compared(self, out):
                return (out, *self._last)

        return ServedByAKernel

    return make


@contextlib.contextmanager
def _routed_pair(model, sequences, capacity, spoil=None, marked=None, wrote=None):
    """Inside: ``_pair`` with the attention layer of a pass served by the stand-in of the block, on a row under the block's
    band, as the block's own rows carry it.  The stand-in stays in place for the plans a pass resolves at its first
    use (a chunk of another size than the full one)."""
    import dataclasses

    from model_samples.qwen_dense import configs

    table, rows = configs.PROMPT_PROVIDERS, configs.PROMPT_PROVIDERS["attention.prompt"]
    table["attention.prompt"] = [dataclasses.replace(rows[-1], band=BAND)]
    try:
        with _served_by(torch_ref__attention_prompt=_a_kernel_of_the_layer(model, spoil, marked, wrote)):
            yield _pair(model, sequences, capacity)
    finally:
        table["attention.prompt"] = rows


@pytest.mark.cpu_only_test
def test_a_checked_pass_holds_a_block_that_a_kernel_serves_to_its_twin(monkeypatch):
    """A comparison of the two routes hands every call of a pass to a hook of its own (``Session.pass_tap``).  A block that
    is the reference chain runs as it is; a block on a kernel row runs, then its twin from the same state, and is
    judged by the band of its row, call by call -- and the held pass goes on with the TWIN's results, so the seven
    lines of the comparison keep their gate, byte for byte.  Three kinds of line follow: the kernel rows of the
    passes inside their bands, with a line per block; the same prompt fed as the run feeds it, the block's own
    results going on -- the cache its next call finds is then the one it left, bit for bit, never the twin's; and
    the ids of that feed against the decode steps', exactly.  A block outside its band fails the comparison by its
    own line, ids that are not the decode steps' fail it by theirs; a comparison without such a block has none of
    the three."""
    from model_samples import tie_out
    from model_samples.qwen_dense import QwenDense

    model = _tiny_model()
    prompts = _prompts(2, 70)
    byte_lines = ("recurrent state", "history", "attention cache", "last rows", "first new token")
    # a prompt in two calls: parts of 40, 24 and 6 tokens per sequence -> three passes, one call of the block each (one attention layer)
    calls = [[p[:40] for p in prompts], [p[40:] for p in prompts]]
    with _routed_pair(model, 2, 80) as (decode, passes):
        assert passes.pass_tap is None
        checks = tie_out.prompt_checks(passes, decode, calls)
        assert passes.pass_tap is None, "the hook is the comparison's alone"
        # a run goes on with the block's own results: the run behind it is the decode steps' run
        assert _fed(passes, prompts).ids == _fed(decode, prompts).ids
    lines = _named(checks)
    assert checks.ok and list(lines) == ["parts", "position", *byte_lines, "blocks of a pass", "hand-over", "next token"]
    assert checks.lines[0] == "prompt passes against decode steps (2 sequences, a prompt of 70 tokens fed as 40 + 24 + 6 tokens; 3 layers)"
    for name in byte_lines:  # the held pass went on with the chain's results: gated, byte for byte
        assert lines[name].endswith("byte-identical    PASS"), lines[name]
    assert lines["blocks of a pass"] == (
        "  blocks of a pass  1 of 1 kernel row of the passes inside their bands against the fp64-accumulated reference chain, every call from the "
        "chain's own state (the lines above are of that held pass)    PASS"
    )
    assert lines["hand-over"].startswith(
        "  hand-over         the same prompt as the run feeds it, the kernel rows' own results going on, against the decode steps: the ids behind "
        "3 of 3 parts equal; "
    )
    assert lines["next token"] == "  next token        the ids behind the prompt and behind each of its 3 parts are those of the decode steps    PASS"
    (block,) = _block_rows(checks)
    cosines = "branch cosine >= 1.000000, gated output cosine >= 1.000000, key row cosine >= 1.000000, value row cosine >= 1.000000; "
    assert re.match(r"    attention\.prompt +3 calls  " + re.escape(cosines), block), block
    assert " gated elements below magnitude 2, 0 of them beyond 0.02, largest distance 0.000000; " in block
    same_bytes = "against the chain 0.000% of the key elements (at most 0.00 bf16 units away), 0.000% of the value elements (at most 0.00) and 0.000% of the 8-bit codes another byte"
    assert same_bytes in block and block.endswith(HELD)
    assert checks.lines.count(f"    band {BAND}: {tie_out.BANDS[BAND]}") == 1 and checks.judged == 8, "the seven lines of the held pass and the ids"
    rows = r"      rows: the smallest cosine of one row against the chain's row: gated output 1\.000000 at layer 1, sequence [01], position \d+; "
    under = checks.lines[checks.lines.index(block) + 1]
    assert re.fullmatch(rows + r"branch 1\.000000 at layer 1, sequence [01], position \d+ \(printed, not gated\)", under), under

    # a block outside its band: its line fails, and with it the comparison -- the held pass went on with the chain's, its lines hold
    def turned(branch):
        return -branch

    with _routed_pair(model, 2, 80, turned) as (decode, passes):
        checks = tie_out.prompt_checks(passes, decode, calls)
    lines, (block,) = _named(checks), _block_rows(checks)
    assert not checks.ok and block.endswith(OUTSIDE) and "branch cosine >= -1.000000" in block
    assert lines["blocks of a pass"].endswith("    FAIL") and lines["blocks of a pass"].startswith("  blocks of a pass  0 of 1 kernel row of the passes ")
    assert all(lines[name].endswith("byte-identical    PASS") for name in byte_lines), checks.text()

    # ids that are not the decode steps': the line of the ids fails, and with it the comparison -- the block's line holds
    prompt_pass = QwenDense.prompt_pass

    def other_ids(self, call, weights, state, ids, tokens):
        next_ids, logits = prompt_pass(self, call, weights, state, ids, tokens)
        return next_ids + 1, logits  # ids the head did not choose

    with _routed_pair(model, 2, 80) as (decode, passes):
        monkeypatch.setattr(QwenDense, "prompt_pass", other_ids)
        checks = tie_out.prompt_checks(passes, decode, calls)
        monkeypatch.setattr(QwenDense, "prompt_pass", prompt_pass)
    lines, (block,) = _named(checks), _block_rows(checks)
    differ = "  next token        the ids behind the prompt and behind each of its 3 parts differ at the ids prefill returned    FAIL"
    assert not checks.ok and lines["next token"] == differ and block.endswith(HELD), checks.text()
    assert lines["first new token"].endswith(" differ at the ids prefill returned    FAIL"), "the held pass returned them too: its own line fails as well"

    # the held pass goes on with the TWIN's cache, the run's feed with the BLOCK's: a block whose rows are not the chain's, bit for
    # bit, finds at its next call of the held pass the chain's rows -- what it wrote is gone -- and at its next call of the feed the
    # run makes the pool it left
    marked = []
    with _routed_pair(model, 2, 80, marked=marked) as (decode, passes):
        checks = tie_out.prompt_checks(passes, decode, calls)
    (block,) = _block_rows(checks)
    assert block.endswith(HELD) and "the pool rows of a call those its attention read; the rest of the pool untouched; " in block
    assert " of the value elements (at most 1.00) and " in block, "the block's rows are one bf16 place off the chain's"
    assert ", key row cosine >= 1.000000, value row cosine >= 1.000000; " in block, "and inside the cosine of a row: its own bytes pass"
    assert [position for position, _, _ in marked] == [
        0,
        40,
        64,
        0,
        40,
        64,
    ], "two feeds of the prompt, three calls of the block each: the held pass, then the run's"
    assert all(not _same(found, left) for _, found, left in marked)
    held, run = marked[:3], marked[3:]
    for (_, _, left), (_, found, _) in zip(held, held[1:]):  # the one element the stand-in moved is the chain's again: the twin's rows stand
        assert int((_bits(found) != _bits(left)).sum()) == 1, "the held pass goes on with what the chain wrote"
    assert all(_same(found, left) for (_, _, left), (_, found, _) in zip(run, run[1:])), "each call of the run's feed finds the pool the call before it left"
    assert not run[0][1].any(), "the run's feed starts from a fresh state"

    # without such a block: the lines of the comparison as they were, every one gated on the reference stack
    decode, passes = _pair(model, 2, 80)
    checks = tie_out.prompt_checks(passes, decode, calls)
    assert checks.ok and checks.judged == 7 and list(_named(checks)) == ["parts", "position", *byte_lines], checks.text()
    assert all(line.endswith("    PASS") for line in checks.lines[1:])


@pytest.mark.cpu_only_test
def test_a_checked_pass_on_a_kernel_still_holds_the_bytes_of_its_cache_that_no_rounding_moves(monkeypatch):
    """The held pass of a comparison goes on with the chain's results, so against decode steps on reference chains the line
    of the attention cache is gated byte for byte: a pass that writes a row behind the prompt -- inside the other
    cache's capacity, at its end, past it, in the last row of the last page -- fails it by that row, and one that
    leaves another row at a position of the prompt fails it there.  Against decode steps on kernels the line is
    reported -- no band is declared for that distance -- and it still fails on the bytes of the pass's own cache
    that no rounding moves: a row behind the prompt is the zeros of the reset state, wherever it lies, and a row of
    a judged call's positions is what the pass went on with there -- behind the last pass, and in a prompt of three
    passes behind the second, at a row of the first.  The block's own line holds in every case -- each call was
    inside its band, the row was written behind it -- and the ids are the decode steps'.  Without such a row the
    line passes on reference decode steps and is reported, never ``PASS``, on kernels."""
    from model_samples import tie_out
    from model_samples.qwen_dense import QwenDense

    model = _tiny_model()
    g = model.geometry
    prompts = _prompts(2, 70)
    prompt_pass = QwenDense.prompt_pass
    cache = "  attention cache   the rows of positions 0 to 69 of 1 attention layer, and every row behind them, "
    behind_the_prompt = cache + "differ at layer 1 (a row behind the prompt)    FAIL"
    past_the_other = cache + "differ at layer 1 (a row behind the prompt, past the end of the other cache)    FAIL"
    of_the_prompt = cache + "differ at layer 1    FAIL"
    as_it_went_on = cache + "differ at layer 1 (a row a pass wrote, no longer as its call left it)    FAIL"

    def checked(calls, position, behind_pass=None, kernels=False):
        """The comparison of ``calls`` with a pass that writes a row at ``position`` behind itself (``behind_pass``: only
        behind the pass of that number, counted over the two feeds of the comparison; ``kernels``: against decode
        steps that say they run on kernels) -> its lines by name, the block's line, and the checks."""
        passes_run = []

        def writes_a_row(self, call, weights, state, ids, tokens):
            out = prompt_pass(self, call, weights, state, ids, tokens)
            passes_run.append(tokens)
            if position is not None and behind_pass in (None, len(passes_run)):
                row = torch.full((2, g.attn_kv_heads, g.attn_head_dim), 0.5, dtype=torch.bfloat16)
                state.layers[1].write(position, row, row)
            return out

        with _routed_pair(model, 2, 80) as (decode, passes):
            if kernels:
                _on_kernels(decode)
            monkeypatch.setattr(QwenDense, "prompt_pass", writes_a_row)
            checks = tie_out.prompt_checks(passes, decode, calls)
            monkeypatch.setattr(QwenDense, "prompt_pass", prompt_pass)
            held = (type(passes.state.layers[1]).__name__, type(decode.state.layers[1]).__name__)
        assert held == ("PagedKvCache", "KvCache"), "the pass's cache is a pool of two pages of 64, the decode steps' a plain one of 80 positions"
        (block,) = _block_rows(checks)
        return _named(checks), block, checks

    lines, block, checks = checked(prompts, None)
    assert checks.ok and checks.judged == 8 and lines["attention cache"] == cache + "byte-identical    PASS"
    lines, block, checks = checked(prompts, None, kernels=True)
    assert checks.ok and checks.judged == 3, "the parts, the position and the ids: no byte line is gated against decode steps on kernels"
    assert lines["attention cache"] == cache + "byte-identical (not gated: the decode steps run on kernels)    REPORTED"
    # a row behind the prompt: against reference decode steps by the byte the two caches differ in, against kernels by the zeros of the reset state
    for position, on_chains in ((70, behind_the_prompt), (79, behind_the_prompt), (80, past_the_other), (127, past_the_other)):
        for kernels, wanted in ((False, on_chains), (True, behind_the_prompt)):
            lines, block, checks = checked(prompts, position, kernels=kernels)
            assert not checks.ok and lines["attention cache"] == wanted, (position, kernels, lines["attention cache"])
            assert block.endswith(HELD) and lines["next token"].endswith("    PASS"), (position, kernels)
            assert "the rest of the pool untouched" in block, "the row was written behind the block's call"
            assert " attention caches: WRITTEN behind the prompt at layer 1 (a row behind the prompt" in lines["hand-over"], "the run's own feed wrote it too"
    # a row of the prompt: the last one, behind the one pass
    for kernels, wanted in ((False, of_the_prompt), (True, as_it_went_on)):
        lines, block, checks = checked(prompts, 69, kernels=kernels)
        assert not checks.ok and lines["attention cache"] == wanted, (kernels, lines["attention cache"])
        assert block.endswith(HELD) and lines["next token"].endswith("    PASS")
    # a prompt in two calls, three passes (40, 24 and 6 tokens): a row of the first pass, written behind the second
    calls = [[p[:40] for p in prompts], [p[40:] for p in prompts]]
    lines, block, checks = checked(calls, None, kernels=True)
    assert checks.ok and lines["attention cache"].endswith("    REPORTED") and " 3 calls  " in block
    for kernels, wanted in ((False, of_the_prompt), (True, as_it_went_on)):
        lines, block, checks = checked(calls, 10, behind_pass=2, kernels=kernels)
        assert not checks.ok and lines["attention cache"] == wanted, (kernels, lines["attention cache"])
        assert block.endswith(HELD) and " 3 calls  " in block
    # and a row behind the prompt that the first pass wrote: the passes behind it leave it, and the line fails by it
    for kernels, wanted in ((False, past_the_other), (True, behind_the_prompt)):
        lines, block, checks = checked(calls, 100, behind_pass=1, kernels=kernels)
        assert not checks.ok and lines["attention cache"] == wanted, (kernels, lines["attention cache"])


@pytest.mark.cpu_only_test
def test_a_checked_pass_holds_every_byte_of_the_rows_its_block_wrote_and_keeps_them_once(monkeypatch):
    """The rows a judged call wrote are held byte for byte at the end of the prompt, also where the call left a byte as it
    found it: a call writes zero bytes over the zeros of the reset state, and such a byte, moved behind the pass,
    fails the line of the attention cache like every other byte of the row -- against reference decode steps by the
    line's own bytes, against decode steps on kernels, where the line is reported, by the rows the hook kept.  What
    the hook keeps for that is one copy of the rows of each call's positions -- the prompt's rows once per attention
    layer, formed by index from host integers -- and no copy of the pool: a checked prompt costs its own rows,
    whatever the session's capacity."""
    from model_samples import tie_out
    from model_samples.qwen_dense import QwenDense

    model = _tiny_model()
    g = model.geometry
    prompts = _prompts(2, 70)
    calls = [[p[:40] for p in prompts], [p[40:] for p in prompts]]  # passes of 40, 24 and 6 tokens per sequence
    prompt_pass = QwenDense.prompt_pass
    taps = []

    class Kept(tie_out.PassTap):
        def __init__(self, *arguments):
            super().__init__(*arguments)
            taps.append(self)

    monkeypatch.setattr(tie_out, "PassTap", Kept)
    cache = "  attention cache   the rows of positions 0 to 69 of 1 attention layer, and every row behind them, "

    def checked(move, kernels=False):
        """The comparison of ``calls`` with a held pass that, behind its last part, moves one byte of the pool (``move(pool)``);
        ``kernels``: against decode steps that say they run on kernels."""
        seen = []

        def moves_a_byte(self, call, weights, state, ids, tokens):
            out = prompt_pass(self, call, weights, state, ids, tokens)
            seen.append(tokens)
            if move is not None and len(seen) == 3:  # the third pass of the comparison's first feed: the held one
                move(state.layers[1].tensors()[0])
            return out

        with _routed_pair(model, 2, 200) as (decode, passes):
            if kernels:
                _on_kernels(decode)
            monkeypatch.setattr(QwenDense, "prompt_pass", moves_a_byte)
            checks = tie_out.prompt_checks(passes, decode, calls)
            monkeypatch.setattr(QwenDense, "prompt_pass", prompt_pass)
            pool = tuple(passes.state.layers[1].tensors()[0].shape)
        (block,) = _block_rows(checks)
        return _named(checks), block, checks, pool

    # nothing moved: the line holds, and the hook kept the rows of the three calls once -- 2 x (40 + 24 + 6) rows of the pool
    lines, _, checks, pool = checked(None)
    assert checks.ok and lines["attention cache"] == cache + "byte-identical    PASS"
    assert len(taps) == 1 and taps[-1].forced == "reference", "one hook a comparison: the held pass's"
    row = (g.attn_kv_heads, 2 * g.attn_head_dim)
    kept = [(layer, number, tuple(index.shape), tuple(rows.shape)) for layer, _, number, index, rows in taps[-1].wrote]
    assert kept == [(1, 0, (2 * tokens, 2), (2 * tokens, *row)) for tokens in (40, 24, 6)], kept
    assert pool == (2 * 4, g.attn_kv_heads, 64, 2 * g.attn_head_dim), "a pool of four pages a sequence: 200 positions"
    held = sum(rows.numel() for *_, rows in taps[-1].wrote)
    assert held == 2 * 70 * row[0] * row[1] and 3 * held < pool[0] * pool[1] * pool[2] * pool[3], "the prompt's rows once, far less than the pool"
    assert all(isinstance(t, torch.Tensor) and t.numel() <= held for entry in taps[-1].wrote for t in entry[3:]), "no copy of the pool is kept"
    lines, _, checks, _ = checked(None, kernels=True)
    assert checks.ok and lines["attention cache"] == cache + "byte-identical (not gated: the decode steps run on kernels)    REPORTED"

    # a byte the call wrote with the value it found: a zero byte of a row of the prompt (the pool starts as zeros)
    found = []

    def a_zero_byte(pool):
        page = pool[0].view(torch.uint8)  # the first page of sequence 0: its positions 0 to 63, every one a row of the prompt
        zeros = (page == 0).nonzero()
        found.append(int(zeros.shape[0]))
        if zeros.shape[0]:
            head, row, byte = (int(n) for n in zeros[0])
            page[head, row, byte] = 1

    for kernels, wanted in ((False, "differ at layer 1    FAIL"), (True, "differ at layer 1 (a row a pass wrote, no longer as its call left it)    FAIL")):
        lines, block, checks, _ = checked(a_zero_byte, kernels)
        assert found and found[-1] > 0, "the call left at least one byte of those rows as the reset state had it"
        assert not checks.ok and lines["attention cache"] == cache + wanted, (kernels, lines["attention cache"])
        assert block.endswith(HELD) and lines["next token"].endswith("    PASS"), "each call was inside its band; the byte moved behind it"
    # a pass that goes on with the block's own results is judged call by call and keeps no rows: no line of such a feed reads them
    with _routed_pair(model, 2, 200) as (decode, passes):
        tap = tie_out.PassTap(passes, passes.reference_pass_plan, "provider")
        passes.pass_tap = tap
        try:
            passes.prefill(prompts)
        finally:
            passes.pass_tap = None
    assert (tap.stats["attention.prompt"].calls, tap.stats["attention.prompt"].ok, tap.wrote) == (1, True, [])


CACHE_ROWS = "  cache rows        the prompt's passes: "


def _a_checked_run(model, monkeypatch, calls, moved=None, behind=40, steps=3, served=True):
    """A run on route ``prompt-pass`` -- ``calls`` fed, then ``steps`` decode steps -- and its checks (``tie_out.run_checks``),
    the attention layer of a pass on the stand-in of the block (``served``).  ``moved``: the feeds of the run's
    session whose pass of ``behind`` tokens per sequence leaves, behind its last call, one key element of a row of
    the prompt (layer 1, sequence 0, position 9) one bf16 place off what the call wrote -- ``"every"``: the run's
    own feed and the one its checks make (a defect of the pass); ``"checks"``: the feed of the checks alone.  The
    passes of the reference stack's own session are never touched.  -> ``(the checks, their lines by name, the
    passes the run's session made)``."""
    from model_samples import tie_out
    from model_samples.qwen_dense import QwenDense

    prompt_pass = QwenDense.prompt_pass
    made = []

    def moves_a_row(self, call, weights, state, ids, tokens):
        out = prompt_pass(self, call, weights, state, ids, tokens)
        if state is passes.state:  # a pass of the run's session, not of the reference stack's
            made.append(tokens)
            if tokens == behind and (moved == "every" or (moved == "checks" and made.count(behind) == 2)):
                state.layers[1].tensors()[0][0, 0, 9, 1:2].view(torch.int16).bitwise_xor_(1)
        return out

    with _routed_pair(model, 2, 200) if served else contextlib.nullcontext(_pair(model, 2, 200)) as (_, passes):
        monkeypatch.setattr(QwenDense, "prompt_pass", moves_a_row)
        try:
            for call in calls:
                ids = passes.prefill(call)
            for _ in range(steps):
                ids = passes.step(ids)
            checks = tie_out.run_checks(passes, prompt_tokens=0)
        finally:
            monkeypatch.setattr(QwenDense, "prompt_pass", prompt_pass)
    return checks, _named(checks), made


@pytest.mark.cpu_only_test
def test_the_checks_of_a_run_hold_every_byte_of_the_cache_rows_its_passes_wrote(monkeypatch):
    """The checks of a run feed its passes again with the block's own results going on, as the run's do, and judge every call
    of the block at its call.  The rows a judged call wrote into the pool are kept once and read again behind the
    prompt, on a line of their own, ``cache rows``.  A pass that leaves one element of a row of the prompt one bf16
    place off what its call wrote -- in every feed of the session, so the replay repeats it, every call is judged
    in front of it and the tokens stay inside their band -- fails that line and the run, by the layer; no other line
    of the run fails.  So does the same change in the passes of the checks alone, and one behind the last pass of
    the prompt.  A run whose passes are chains prints no such line, and the line counts in no ``judged``."""
    model = _tiny_model()
    prompts = _prompts(2, 70)
    calls = [[p[:40] for p in prompts], [p[40:] for p in prompts]]  # passes of 40, 24 and 6 tokens per sequence
    held = CACHE_ROWS + (
        "every row a judged call wrote into the cache of its layer is, behind the prompt, byte for byte what the call left there "
        "(140 pool rows of 1 attention layer)    PASS"
    )
    gone = CACHE_ROWS + "a row a pass wrote is no longer as its call left it, at layer 1 (140 pool rows of 1 attention layer read behind the prompt)    FAIL"

    def failed(lines):
        return [name for name, line in lines.items() if line.endswith("    FAIL")]

    # nothing moved: the line holds, behind the lines of the block in the passes fed again and in front of the tokens
    clean, lines, made = _a_checked_run(model, monkeypatch, calls)
    assert made == [40, 24, 6, 40, 24, 6], "two feeds of the session: the run's, then the one its checks make"
    assert clean.ok and lines["cache rows"] == held and not failed(lines), clean.text()
    of_passes = [line for line in clean.lines if line.startswith("  blocks            the prompt's passes: ")]
    assert len(of_passes) == 1 and of_passes[0].endswith("    PASS"), clean.text()
    at = clean.lines.index(held)
    assert clean.lines.index(of_passes[0]) < at < clean.lines.index(lines["tokens"]), clean.text()
    assert any(line.startswith("    attention.prompt ") and "    3 calls  " in line and line.endswith(HELD) for line in clean.lines[:at]), clean.text()

    # a row of the prompt moved behind a pass of every feed: every call was judged in front of it and the replay repeats it
    for behind in (40, 6):  # behind the first pass of the prompt, and behind its last
        wrong, lines, made = _a_checked_run(model, monkeypatch, calls, "every", behind)
        assert made == [40, 24, 6, 40, 24, 6]
        assert not wrong.ok and failed(lines) == ["cache rows"] and lines["cache rows"] == gone, (behind, wrong.text())
        assert [line for line in wrong.lines if line.startswith("    attention.prompt ")] == [
            line for line in clean.lines if line.startswith("    attention.prompt ")
        ], "each call was inside its band, to the digit: the row moved behind it"
        assert wrong.judged == clean.judged, "the line is no judged block"

    # ... and behind a pass of the checks' feed alone: the line fails by its name there too
    wrong, lines, _ = _a_checked_run(model, monkeypatch, calls, "checks")
    assert not wrong.ok and lines["cache rows"] == gone, wrong.text()

    # passes of chains alone: no call wrote a pool under the hook, and no such line is printed
    plain, lines, made = _a_checked_run(model, monkeypatch, calls, served=False)
    assert plain.ok and made == [40, 24, 6, 40, 24, 6] and "cache rows" not in lines, plain.text()
    assert not any("the prompt's passes: " in line and line.startswith(("  blocks  ", "  cache rows  ")) for line in plain.lines), plain.text()


def _a_key_row_of_zeros(pool, at, width):
    page, row = at[3]
    pool[page, :, row, :width] = 0


def _a_value_row_of_zeros(pool, at, width):  # of the last sequence, under the second key / value head alone
    page, row = at[-2]
    pool[page, 1, row, width:] = 0


def _key_rows_one_position_on(pool, at, width):  # an index that is off by one: every key row of the call is its neighbour's
    pool[at[:, 0], :, at[:, 1], :width] = pool[at[:, 0], :, at[:, 1], :width].roll(1, 0)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "wrote, which",
    [
        (_a_key_row_of_zeros, ", key row cosine >= 0.000000, value row cosine >= 1.000000; "),
        (_a_value_row_of_zeros, ", key row cosine >= 1.000000, value row cosine >= 0.000000; "),
        (_key_rows_one_position_on, ", key row cosine >= -"),
    ],
    ids=["a key row of zeros", "a value row of zeros", "every key row its neighbour's"],
)
def test_a_checked_pass_holds_the_cache_rows_its_block_wrote_to_the_chains_rows(wrote, which):
    """A row of the cache that the block made wrongly, wrote AND read.  The pool then holds what the block's attention
    read, bit for bit, so the bitwise hold of the block's line says nothing about it, and the held pass goes on with
    the chain's rows, so the line of the attention cache does not see it either -- while every decode step behind a
    run's pass reads that row.  The block's line therefore holds every key row and every value row a call wrote --
    one position of one key / value head -- to the chain's row at the cosine bar of the band.  A key row of zeros,
    a value row of zeros under one head, and the key rows of a call each at its neighbour's position fail the
    comparison by the block's line alone, and the line says which of the two cosines; the ids and the other lines
    stand as they stood.  Rows that are the block's own bytes and inside that bar pass: the stand-in one bf16 place
    off the chain's, in the test of the twin above."""
    from model_samples import tie_out

    model = _tiny_model()
    prompts = _prompts(2, 70)  # one pass of 70 tokens per sequence: one call of the block, 140 rows

    def checked(wrote):
        with _routed_pair(model, 2, 80, wrote=wrote) as (decode, passes):
            checks = tie_out.prompt_checks(passes, decode, prompts)
        (block,) = _block_rows(checks)
        return _named(checks), block, checks

    lines, clean, checks = checked(None)
    assert checks.ok and checks.judged == 8 and clean.endswith(HELD), checks.text()
    lines, block, checks = checked(wrote)
    assert not checks.ok and block.endswith(OUTSIDE), checks.text()
    assert [name for name, line in lines.items() if line.endswith("    FAIL")] == ["blocks of a pass"], checks.text()
    on = "branch cosine >= 1.000000, gated output cosine >= 1.000000"
    head = r"    attention\.prompt +1 calls  " + re.escape(on)
    assert re.match(head + re.escape(", key row cosine >= 1.000000, value row cosine >= 1.000000; "), clean) and re.match(head + re.escape(which), block), block
    assert "the pool rows of a call those its attention read; the rest of the pool untouched; " in block, "the pool holds what the attention read"
    assert lines["attention cache"].endswith("byte-identical    PASS"), "the held pass went on with the chain's rows"
    assert lines["next token"].endswith("    PASS"), "the stand-in's outputs are the chain's: no id moves"


@pytest.mark.cpu_only_test
def test_the_comparison_of_two_pass_sizes_holds_the_cache_rows_of_a_side_to_the_chains_rows():
    """The same row under the comparison of two pass sizes (``tie_out.pass_size_checks``), where both sides run the block: a
    key row of zeros that the larger pass made, wrote and read fails the line of its side; the line of the smaller
    passes, whose rows are the chain's, holds."""
    from model_samples import tie_out

    def of_the_larger_pass(pool, at, width):
        if len(at) == 200:
            _a_key_row_of_zeros(pool, at, width)

    with _routed_sizes(_tiny_model(), 210, 256, 64, wrote=of_the_larger_pass) as (larger, smaller):
        checks = tie_out.pass_size_checks(larger, smaller, _prompts(1, 200))
    sides = [line for line in checks.lines[1:] if line.startswith("  blocks of a pass  ")]
    blocks = _block_rows(checks)
    assert not checks.ok and len(blocks) == len(sides) == 2 and blocks[0].endswith(OUTSIDE) and blocks[1].endswith(HELD), checks.text()
    assert sides[0].endswith("    FAIL") and " of the passes of up to 256 tokens per sequence inside their bands " in sides[0]
    assert sides[1].endswith("    PASS") and " of the passes of up to 64 tokens per sequence inside their bands " in sides[1]
    assert " 1 calls  " in blocks[0] and ", key row cosine >= 0.000000, value row cosine >= 1.000000; " in blocks[0]
    assert " 4 calls  " in blocks[1] and ", key row cosine >= 1.000000, value row cosine >= 1.000000; " in blocks[1]


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "stage, which",
    [
        (0, "  branch cosine >= nan, gated output cosine >= 1.000000, key row cosine >= 1.000000, value row cosine >= 1.000000; "),
        (1, "  branch cosine >= 1.000000, gated output cosine >= nan, key row cosine >= 1.000000, value row cosine >= 1.000000; "),
    ],
    ids=["the chain's branch", "the chain's gated output"],
)
def test_a_checked_pass_fails_a_block_whose_chain_holds_a_value_that_is_not_a_number(monkeypatch, stage, which):
    """A value of the CHAIN that is not a number.  The block's own outputs are held finite; the chain's are what they are
    compared with.  One NaN in the branch, or in the gated output, that the twin hands the tie-out for the second of
    two sequences makes the cosine of that sequence a NaN: its rows were compared with nothing.  The smallest cosine
    of the call is then a NaN, never the cosine of the other sequence, so the comparison fails by the block's line
    alone: the line prints ``nan`` for that cosine and says nothing of the block's own values, the line under it
    names the row, and the ids and the other lines stand as they stood."""
    from model_samples import tie_out
    from model_samples.providers import torch_ref

    model = _tiny_model()
    prompts = _prompts(2, 70)  # one pass of 70 tokens per sequence: one call of the block, 140 rows
    compared = torch_ref.AttentionPromptStages.compared

    def with_a_nan(self, out):  # what the twin hands the tie-out: the last row is a row of the second sequence
        stages = [tensor.clone() for tensor in compared(self, out)]
        stages[stage][-1, 0] = float("nan")
        return tuple(stages)

    def checked():
        with _routed_pair(model, 2, 80) as (decode, passes):
            checks = tie_out.prompt_checks(passes, decode, prompts)
        (block,) = _block_rows(checks)
        return _named(checks), block, checks

    lines, block, checks = checked()
    assert checks.ok and block.endswith(HELD), checks.text()
    monkeypatch.setattr(torch_ref.AttentionPromptStages, "compared", with_a_nan)
    lines, block, checks = checked()
    assert not checks.ok and block.endswith(OUTSIDE), checks.text()
    assert [name for name, line in lines.items() if line.endswith("    FAIL")] == ["blocks of a pass"], checks.text()
    assert which in block and "NON-FINITE VALUES" not in block, block
    rows = next(line for line in checks.lines if line.startswith("      rows: "))
    assert f"{('branch', 'gated output')[stage]} nan at layer 1, sequence 1, position 69" in rows, rows
    assert lines["next token"].endswith("    PASS"), "the stand-in's outputs are the chain's: no id moves"


# ---------------------------------------------------------------------- what the adapter hands the block
@pytest.mark.cpu_only_test
def test_a_pass_on_a_kernel_still_hands_over_what_the_layers_in_front_of_its_block_keep(monkeypatch):
    """The held pass of a comparison goes on with the chain's results, so the lines of the recurrent state and of the
    history are gated byte for byte in EVERY layer -- in front of the first block a kernel serves and behind it.  A
    pass that leaves the states as they were in front of it -- every layer's, the first layer's alone, or the last
    layer's alone -- fails ``recurrent state`` at the first such layer; a tap that is not the decode steps' fails
    ``history`` at its layer; the block's line and the ids hold in each case.  A pass that keeps no chosen ids fails
    ``first new token`` and ``next token`` by the name of what is missing, and stops nothing.  Against decode steps
    on kernels no band is declared for the distance of a state: the same defects are printed with their distance
    and fail nothing -- what this comparison does not hold there, pinned here."""
    from model_samples import tie_out
    from model_samples.qwen_dense import QwenDense

    model = _tiny_model()  # a linear-attention layer, the attention layer, a linear-attention layer
    prompts = _prompts(2, 70)
    prompt_pass = QwenDense.prompt_pass

    def checked(defect, kernels=False):
        """The comparison with ``defect(state, the states in front of the pass)`` applied behind every pass (``kernels``: against
        decode steps that say they run on kernels) -> its lines by name, the block's line, and the checks."""

        def wrong(self, call, weights, state, ids, tokens):
            before = [layer.state.clone() if hasattr(layer, "conv_storage") else None for layer in state.layers]
            out = prompt_pass(self, call, weights, state, ids, tokens)
            defect(state, before)
            return out

        with _routed_pair(model, 2, 80) as (decode, passes):
            if kernels:
                _on_kernels(decode)
            monkeypatch.setattr(QwenDense, "prompt_pass", wrong)
            checks = tie_out.prompt_checks(passes, decode, prompts)
            monkeypatch.setattr(QwenDense, "prompt_pass", prompt_pass)
        (block,) = _block_rows(checks)
        return _named(checks), block, checks

    def no_state(layers):
        def defect(state, before):
            for layer in layers:
                state.layers[layer].state.copy_(before[layer])

        return defect

    def a_tap(layer):
        def defect(state, before):
            state.layers[layer].conv_storage[1, 0, 0] = 0.5

        return defect

    def no_ids(state, before):
        state.greedy = None

    held = "byte-identical    PASS"
    lines, block, checks = checked(lambda state, before: None)
    assert checks.ok and checks.judged == 8 and lines["recurrent state"].endswith(held) and lines["history"].endswith(held), checks.text()
    # the states: every layer's, the first layer's alone, and the layer's behind the block -- the first such layer fails the line
    states = "  recurrent state   the states of 2 linear-attention layers, the null slot included, differ at layer {}    FAIL"
    for layers in ((0, 2), (0,), (2,)):
        lines, block, checks = checked(no_state(layers))
        assert not checks.ok and lines["recurrent state"] == states.format(layers[0]), checks.text()
        assert lines["history"].endswith(held) and lines["next token"].endswith("    PASS") and block.endswith(HELD), checks.text()
    for layer in (0, 2):
        lines, block, checks = checked(a_tap(layer))
        assert (
            not checks.ok and lines["history"] == f"  history           the three history taps of every sequence differ at layer {layer}    FAIL"
        ), checks.text()
        assert lines["recurrent state"].endswith(held) and block.endswith(HELD), checks.text()
    # ids one side does not hold: both lines that read them fail by that name, and the comparison goes to its end
    lines, block, checks = checked(no_ids)
    assert not checks.ok and lines["first new token"].endswith(" differ at the ids the state keeps    FAIL"), checks.text()
    assert lines["next token"] == "  next token        the ids behind the prompt and behind each of its 1 part differ at the ids the state keeps    FAIL"
    assert block.endswith(HELD) and [name for name, line in lines.items() if line.endswith("    FAIL")] == ["first new token", "next token"]

    # against decode steps on kernels: printed with the distance, never gated -- no band is declared for what a kernel's rounding leaves there
    reported = "byte-identical (not gated: the decode steps run on kernels)    REPORTED"
    lines, block, checks = checked(lambda state, before: None, kernels=True)
    assert checks.ok and checks.judged == 3 and lines["recurrent state"].endswith(reported) and lines["history"].endswith(reported), checks.text()
    for layer in (0, 2):
        lines, block, checks = checked(no_state((layer,)), kernels=True)
        printed = lines["recurrent state"]
        assert checks.ok and checks.judged == 3, checks.text()
        assert printed.startswith(
            f"  recurrent state   the states of 2 linear-attention layers, the null slot included, differ at layer {layer} (largest distance "
        ), printed
        assert printed.endswith("; the decode steps run on kernels)    REPORTED"), printed
        lines, block, checks = checked(a_tap(layer), kernels=True)
        assert checks.ok and lines["history"].startswith(
            f"  history           the three history taps of every sequence differ at layer {layer} (largest distance "
        )
        assert lines["history"].endswith("; the decode steps run on kernels)    REPORTED"), lines["history"]
    assert not hasattr(tie_out, "_in_front"), "no layer is counted as in front of a block: a held pass is gated in every layer"


@contextlib.contextmanager
def _routed_sizes(model, capacity, rows, smaller_rows, spoil=None, served=True, wrote=None):
    """Inside: two sessions of the route on one load, one sequence, the reference stack on the CPU: the first feeds passes of
    ``rows`` rows at most, the second of ``smaller_rows``.  The attention layer of every pass of both is served by the
    stand-in of the block, as in ``_routed_pair``; with ``served=False`` by its reference chain.  ``wrote``: the stand-in's
    hook on the rows a call wrote (``wrote`` of ``_a_kernel_of_the_layer``).  -> ``(larger, smaller)``, loaded."""
    import dataclasses

    from model_samples import Session, TextIO
    from model_samples.qwen_dense import configs

    table, kept = configs.PROMPT_PROVIDERS, configs.PROMPT_PROVIDERS["attention.prompt"]
    text = TextIO.synthetic(model.geometry.vocab)
    common = dict(sequences=1, stack="reference", device="cpu", capacity=capacity, prefill=ROUTE)
    if served:
        table["attention.prompt"] = [dataclasses.replace(kept[-1], band=BAND)]
    try:
        with _served_by(**({"torch_ref__attention_prompt": _a_kernel_of_the_layer(model, spoil, wrote=wrote)} if served else {})):
            larger = Session(model, text, pass_rows=rows, **common)
            smaller = Session(model, text, share=larger, pass_rows=smaller_rows, **common)
            larger.plan_table([smaller])
            larger.load()
            smaller.load()
            yield larger, smaller
    finally:
        table["attention.prompt"] = kept


@pytest.mark.cpu_only_test
def test_a_pass_on_a_kernel_is_held_to_smaller_passes_by_its_ids_and_by_the_line_of_its_block(monkeypatch):
    """The comparison of two pass sizes (``tie_out.pass_size_checks``) with the attention layer of every pass on a kernel,
    on both sides.  Both sides are held passes -- the chain's results go on -- so the seven lines keep their gate,
    byte for byte; a block of a pass states its bar on a line of its own, per side, and the comparison gates those
    lines; the larger passes are then fed once more as a run feeds them, and the ids ``prefill`` returned, the ids
    the state keeps and the ids at every part end both sides share are those of the smaller passes.  A block
    outside its band fails the comparison by the line of its side; ids that are not the smaller passes' fail it by
    theirs; a byte of a row the larger pass wrote, moved behind the pass, fails the line of the attention cache.
    Without such a block the comparison has none of those lines and gates its seven."""
    from model_samples import tie_out
    from model_samples.qwen_dense import QwenDense

    model = _tiny_model()
    prompts = _prompts(1, 200)  # one pass of 200 tokens against three passes of a page and one of 8 tokens
    byte_lines = ("recurrent state", "history", "attention cache", "last rows", "first new token")
    prompt_pass = QwenDense.prompt_pass

    def compared(spoil=None, behind=None, served=True, feed=None):
        """The names of the comparison's lines, its lines by name, the lines of the block (the larger passes', the smaller
        ones'); ``behind(state, out)`` runs behind the larger pass and returns what the pass returns -- in both feeds
        of the larger passes, or in the one of that number alone (``feed``: 1 the held pass, 2 the run's own)."""
        larger_passes = []

        def changed(self, call, weights, state, ids, tokens):
            out = prompt_pass(self, call, weights, state, ids, tokens)
            if tokens != 200:
                return out
            larger_passes.append(tokens)
            return behind(state, out) if behind is not None and feed in (None, len(larger_passes)) else out

        with _routed_sizes(model, 210, 256, 64, spoil, served) as (larger, smaller):
            monkeypatch.setattr(QwenDense, "prompt_pass", changed)
            checks = tie_out.pass_size_checks(larger, smaller, prompts)
            monkeypatch.setattr(QwenDense, "prompt_pass", prompt_pass)
            assert larger.pass_tap is None and smaller.pass_tap is None, "the hooks are the comparison's alone"
            assert (larger.state.position, smaller.state.position) == (0, 0), "both left reset"
        named = [(line[2:20].strip(), line) for line in checks.lines[1:] if not line.startswith("    ")]
        return checks, [name for name, _ in named], dict(named), _block_rows(checks)

    checks, names, lines, blocks = compared()
    assert checks.lines[0] == (
        "prompt passes against smaller prompt passes (1 sequence, a prompt of 200 tokens fed as 200 tokens against 3 x 64 + 8 tokens; 3 layers)"
    )
    assert names == ["parts", "position", *byte_lines, "blocks of a pass", "blocks of a pass", "hand-over", "next token"], names
    assert checks.ok and checks.judged == 8, "the seven lines of the held passes and the ids"
    for name in byte_lines:
        assert lines[name].endswith("byte-identical    PASS"), lines[name]
    ids = "  next token        the ids behind the prompt and behind every part end both sides share, 1 of 1, {}    {}"
    assert lines["next token"] == ids.format("are those of the smaller passes", "PASS")
    cosines = "branch cosine >= 1.000000, gated output cosine >= 1.000000, key row cosine >= 1.000000, value row cosine >= 1.000000; "
    assert re.match(r"    attention\.prompt +1 calls  " + re.escape(cosines), blocks[0]), blocks[0]
    assert re.match(r"    attention\.prompt +4 calls  " + re.escape(cosines), blocks[1]), blocks[1]
    assert all(line.endswith(HELD) and "the rest of the pool untouched" in line for line in blocks)
    sides = [line for line in checks.lines if line.startswith("  blocks of a pass  ")]
    assert " of the passes of up to 256 tokens per sequence inside their bands " in sides[0] and " of up to 64 tokens per sequence inside " in sides[1]
    assert all("(the lines above are of those held passes)    PASS" in line for line in sides)
    assert checks.lines.count(f"    band {BAND}: {tie_out.BANDS[BAND]}") == 1, "the band's text once, behind the lines of both sides"

    # the block of the larger pass outside its band (its branch turned around): its line fails, the smaller passes' line holds
    checks, _, lines, blocks = compared(spoil=lambda branch: -branch if branch.shape[0] == 200 else branch)
    assert not checks.ok and blocks[0].endswith(OUTSIDE) and "branch cosine >= -1.000000" in blocks[0] and blocks[1].endswith(HELD), checks.text()
    assert all(lines[name].endswith("byte-identical    PASS") for name in byte_lines), "the held passes went on with the chain's results"
    # ... and of a smaller pass
    checks, _, lines, blocks = compared(spoil=lambda branch: -branch if branch.shape[0] == 8 else branch)
    assert not checks.ok and blocks[0].endswith(HELD) and blocks[1].endswith(OUTSIDE) and " 4 calls  " in blocks[1], checks.text()

    # ids that are not the smaller passes', of the larger passes as a run feeds them: the line of the ids fails, both blocks hold
    checks, _, lines, blocks = compared(behind=lambda state, out: (out[0] + 1, out[1]), feed=2)
    assert not checks.ok and lines["next token"] == ids.format("differ at the ids prefill returned", "FAIL"), checks.text()
    assert all(line.endswith(HELD) for line in blocks) and lines["first new token"].endswith("byte-identical    PASS")
    # ... and of the held pass too: its own line fails by them, and nothing is handed over against rows that are not the prompt's
    checks, names, lines, blocks = compared(behind=lambda state, out: (out[0] + 1, out[1]))
    assert not checks.ok and lines["first new token"].endswith(" differ at the ids prefill returned    FAIL"), checks.text()
    assert lines["hand-over"].startswith("  hand-over         not fed: the line `first new token` above failed") and "next token" not in names

    # a byte of a row the larger held pass wrote, moved behind the pass -- a zero byte
    def a_zero_byte(state, out):
        page = state.layers[1].tensors()[0][0].view(torch.uint8)  # the first page: positions 0 to 63, every one a row of the prompt
        head, row, byte = (int(n) for n in (page == 0).nonzero()[0])
        page[head, row, byte] = 1
        return out

    checks, _, lines, blocks = compared(behind=a_zero_byte, feed=1)
    moved = "  attention cache   the rows of positions 0 to 199 of 1 attention layer, and every row behind them, differ at layer 1    FAIL"
    assert not checks.ok and lines["attention cache"] == moved, lines["attention cache"]
    assert all(line.endswith(HELD) for line in blocks) and lines["next token"].endswith("    PASS"), "each call was inside its band; the byte moved behind it"

    # without such a block: the seven lines, every one gated byte for byte
    checks, names, lines, blocks = compared(served=False)
    assert checks.ok and checks.judged == 7 and names == ["parts", "position", *byte_lines] and not blocks, checks.text()
    assert all(lines[name].endswith("byte-identical    PASS") for name in byte_lines)


class _RecordedBlock:
    """A stand-in for ``cudnn.GatedAttentionBlockFwd`` that launches nothing.  It keeps how it was declared and how often it
    was compiled and, of every call, copies of the operands and tables it was handed, the address and shape of the two
    halves of the pool, and the four scales it holds at that call -- the declaration's, or those of the last
    ``update_quant_scales``."""

    def __init__(self, *samples, **declared):
        self.samples, self.declared, self.compiled, self.calls = samples, declared, 0, []
        for name in ("thd", "cu_seqlens", "kv_source", "paged_kv_page_size", "quant"):
            setattr(self, name, declared[name])

    def check_support(self):
        return None

    def compile(self):
        self.compiled += 1

    def get_workspace_size(self):
        return 64

    def update_quant_scales(self, spec):
        self.quant = spec

    def execute(self, *operands, **tables):
        spec = self.quant
        self.calls.append(
            SimpleNamespace(
                operands=[tensor.clone() for tensor in operands],
                tables={name: tensor.clone() for name, tensor in tables.items() if name not in ("k_cache", "v_cache")},
                pools=tuple((tables[name].data_ptr(), tuple(tables[name].shape)) for name in ("k_cache", "v_cache")),
                scales=(spec.descale_h, spec.descale_w_qkvg, spec.descale_w_o, spec.scale_o),
            )
        )


def _on_a_recorded_block(seen):
    """A stand-in for the adapter of the block: the adapter itself as a plan on a real device has it -- it declares the block
    while the run is planned and launches it at the load -- on the installation as it is.  A call is the adapter's own,
    on the recorded block, and then the layer's chain, so the pass goes on.  ``seen`` gets, per call, what the adapter
    was handed and what it handed the block."""
    import dataclasses

    def make(served):
        class OnARecordedBlock(served):
            first_use_devices = ("cpu",)

            def __init__(self, row, model, facts, options):
                super().__init__(row, model, dataclasses.replace(facts, total_bytes=1), options)

            def _check_package(self):
                return None  # the installed packages are not this test's

            def __call__(self, q, in_proj, params, out_quant, out_proj, cache, position, tokens):
                super().__call__(q, in_proj, params, out_quant, out_proj, cache, position, tokens)
                seen.append(
                    SimpleNamespace(
                        adapter=self, declared=self._last.block, call=self._last.block.calls[-1], q=q, cache=cache, position=position, tokens=tokens
                    )
                )
                return self.twin(None)(q, in_proj, params, out_quant, out_proj, cache, position, tokens)

        return OnARecordedBlock

    return make


@contextlib.contextmanager
def _adapter_pair(monkeypatch, model, sequences, capacity, seen, **session):
    """Inside: ``_pair`` with the attention layer of a pass served by the adapter of the block on a recorded block
    (``_on_a_recorded_block``), on the block's own row -- its form and its band -- for every class, stack, shape and
    width, and with no declaration of an earlier test.  -> ``(decode, passes, the declarations of the process)``."""
    import dataclasses

    import cudnn.gated_attention_block as package
    from model_samples.providers import fe
    from model_samples.qwen_dense import configs

    table, rows = configs.PROMPT_PROVIDERS, configs.PROMPT_PROVIDERS["attention.prompt"]
    everywhere = dataclasses.replace(rows[0], classes=("any",), sequences=(1, None), tokens=(2, None), stack=configs.EVERY, widths=())
    table["attention.prompt"] = [everywhere, rows[-1]]
    monkeypatch.setattr(package, "GatedAttentionBlockFwd", _RecordedBlock)
    monkeypatch.setattr(fe, "_BLOCKS", {})
    try:
        with _served_by(fe__gated_attention_block_extend=_on_a_recorded_block(seen)):
            yield (*_pair(model, sequences, capacity, session=session), fe._BLOCKS)
    finally:
        table["attention.prompt"] = rows


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("sequences", [1, 2])
def test_the_adapter_hands_the_block_the_rows_and_the_parameters_of_the_layer_it_is_called_for(monkeypatch, sequences):
    """What the adapter hands ``cudnn.GatedAttentionBlockFwd``, held without a GPU on a block that records its calls: a model
    with two attention layers, a prompt in two calls -- passes of 40, 24 and 6 tokens per sequence, at positions 0, 40
    and 64 -- at one sequence and at two.  The block is declared in the form its row names, once per chunk size, and
    every call is handed, by this test's own arithmetic on host integers and on the weights of the load: the 8-bit
    operand; the stored codes of THAT layer's two projections, the in-projection in the band order; that layer's two
    norm weights as ``1 + w``; the cos / sin rows of the state's table at the call's positions, their halves side by
    side; the slots of those positions in the sequence's own pages, the page table, the positions every sequence
    holds behind the chunk and the row starts; the two halves of that layer's pool; and it holds that layer's four
    scales when it is called.  A layer never runs on the parameters of the other one, a token never on the rotary
    row of its neighbour: no band holds either, so both are held here, byte for byte."""
    from model_samples.providers import fe
    from model_samples.qwen_dense import configs

    model, capacity, seen = _tiny_model((FA, LA, FA)), 140, []
    g, page = model.geometry, 64
    pages = -(-capacity // page)  # a sequence's own pages; the page-table row holds the run's maximum length, here the capacity
    width = -(-pages // 4) * 4
    prompts = _prompts(sequences, 70)
    with _adapter_pair(monkeypatch, model, sequences, capacity, seen) as (decode, passes, declarations):
        assert [key[3:5] for key in declarations] == [(sequences, passes.pass_chunk)], "the plan declared the full chunk"
        for call in ([p[:40] for p in prompts], [p[40:] for p in prompts]):
            passes.prefill(call)
        layers, state, cos_sin = passes.weights.layers, passes.state, passes.state.table.cos_sin
        attention = [index for index, kind in enumerate(g.layer_kinds) if kind == FA]
        assert attention == [0, 2] and [(one.position, one.tokens) for one in seen] == [(0, 40), (0, 40), (40, 24), (40, 24), (64, 6), (64, 6)]
        # two layers that differ in every parameter the block is handed: the test can tell them apart
        first, second = (layers[index] for index in attention)
        assert not _same(first.in_proj.stored.codes, second.in_proj.stored.codes) and not _same(first.out_proj.stored.codes, second.out_proj.stored.codes)
        assert not _same(first.attn.q_norm, second.attn.q_norm) and not _same(first.attn.k_norm, second.attn.k_norm)
        assert first.in_proj.stored.scale != second.in_proj.stored.scale and first.out_proj.stored.scale != second.out_proj.stored.scale
        half = cos_sin.shape[1] // 2
        assert not _same(cos_sin[0], cos_sin[1]) and cos_sin.shape == (capacity, g.rotary_dim)
        for number, one in enumerate(seen):
            layer, position, tokens = attention[number % 2], one.position, one.tokens
            weights, rows, handed = layers[layer], sequences * tokens, one.call
            h, w_in, q_norm, k_norm, cos, sin, w_out, out, workspace = handed.operands
            assert h.dtype == w_in.dtype == w_out.dtype == torch.float8_e4m3fn and _same(h.view(torch.uint8), one.q.codes.view(torch.uint8))
            assert _same(w_in.view(torch.uint8), weights.in_proj.stored.codes.view(torch.uint8)), (number, "the in-projection of the layer, in the band order")
            assert _same(w_out.view(torch.uint8), weights.out_proj.stored.codes.view(torch.uint8)), (number, "the out-projection of the layer")
            assert _same(q_norm, (1.0 + weights.attn.q_norm.float()).to(torch.bfloat16)) and _same(
                k_norm, (1.0 + weights.attn.k_norm.float()).to(torch.bfloat16)
            ), number
            at = [position + token for _ in range(sequences) for token in range(tokens)]  # the rows stand sequence by sequence
            assert _same(cos, torch.cat([cos_sin[at, :half], cos_sin[at, :half]], dim=1)) and _same(
                sin, torch.cat([cos_sin[at, half:], cos_sin[at, half:]], dim=1)
            ), number
            assert out.shape == (rows, g.hidden) and out.dtype == torch.bfloat16 and workspace.shape == (64,)
            slots = [sequence * pages * page + position + token for sequence in range(sequences) for token in range(tokens)]
            assert handed.tables["slot_mapping"].tolist() == slots and handed.tables["slot_mapping"].dtype == torch.int64
            assert handed.tables["block_table"].tolist() == [
                [sequence * pages + min(column, pages - 1) for column in range(width)] for sequence in range(sequences)
            ]
            assert handed.tables["kv_lens"].tolist() == [position + tokens] * sequences and handed.tables["kv_lens"].dtype == torch.int32
            assert handed.tables["seq_lens"].tolist() == [sequence * tokens for sequence in range(sequences + 1)]
            pool = state.layers[layer].pool
            in_bytes = g.attn_head_dim * pool.element_size()
            shape = (sequences * pages, g.attn_kv_heads, page, g.attn_head_dim)
            assert handed.pools == ((pool.data_ptr(), shape), (pool.data_ptr() + in_bytes, shape)), (number, "the two halves of the layer's own pool")
            reciprocal = float(torch.ones(1, dtype=torch.float32) / torch.tensor([float(weights.out_quant.scale)], dtype=torch.float32))
            scales = (float(one.q.scale), float(weights.in_proj.stored.scale), float(weights.out_proj.stored.scale), reciprocal)
            assert handed.scales == scales, (number, "the four scales of the layer, in effect at the call")
            # the declaration that was called: the form of the row and the shape of the call, on the state's pool and page table
            declared = one.declared.declared
            assert {name: declared[name] for name in ("thd", "cu_seqlens", "kv_source", "paged_kv_page_size")} == dict(configs.BLOCK_FORM[:4])
            assert declared["quant"].attention_dtype == torch.bfloat16 and dict(configs.BLOCK_FORM)["quant"] == "bf16_attention"
            assert (declared["num_sequences"], declared["max_seq_len"], declared["token_capacity"]) == (sequences, rows, rows)
            assert tuple(declared["sample_k_cache"].shape) == tuple(declared["sample_v_cache"].shape) == shape
            assert tuple(declared["sample_block_table"].shape) == (sequences, width)
            geometry = one.declared.samples[8]
            assert (geometry.d_model, geometry.h_q, geometry.h_kv, geometry.d_head, geometry.rope_dim) == (
                g.hidden,
                g.attn_heads,
                g.attn_kv_heads,
                g.attn_head_dim,
                g.rotary_dim,
            )
            assert one.adapter.serving() == (BLOCK_ENTRY, configs.BLOCK_FORM), "as the declaration that was called states it"
        # one declaration per chunk size, compiled once, shared by the two layers: the scales are written, the block is not declared anew
        assert [key[3:5] for key in declarations] == [(sequences, tokens) for tokens in (passes.pass_chunk, 40, 24, 6)]
        assert all(made.block.compiled == 1 for made in declarations.values())
        assert [len(made.block.calls) for made in declarations.values()] == [0, 2, 2, 2], "the full chunk is longer than the state: never launched"
        assert all(key[0] == ("cpu", None) and key[1] == configs.BLOCK_FORM for key in declarations)


@pytest.mark.cpu_only_test
def test_the_form_of_the_block_is_the_rows_and_its_declarations_are_kept_by_device_ordinal(monkeypatch):
    """The row of the block names the form the block is called in, under the block's own names, and the adapter passes
    exactly those: a row that names another field, leaves one to the block's default, names another page than the
    session's cache is built in, or a precision the block's spec has no constructor for, is a wrong table, named
    while the run is planned.  The declarations of a process are kept by device ordinal: ``cuda`` is the current
    device's."""
    import dataclasses

    from model_samples.blocks import DeviceFacts
    from model_samples.providers import fe
    from model_samples.qwen_dense import QwenDense, configs

    row = configs.PROMPT_PROVIDERS["attention.prompt"][0]
    assert (
        row.form
        == configs.BLOCK_FORM
        == (("thd", True), ("cu_seqlens", True), ("kv_source", "paged"), ("paged_kv_page_size", configs.ATTENTION_PAGE), ("quant", "bf16_attention"))
    )
    assert tuple(name for name, _ in row.form) == fe.BLOCK_ARGUMENTS and configs.PROMPT_PROVIDERS["attention.prompt"][1].form == row.form
    passes = QwenDense().pass_model()

    def adapter(form):
        return fe.GatedAttentionExtendBlock(dataclasses.replace(row, form=form), passes, DeviceFacts((10, 0)), {})

    assert adapter(row.form)._arguments() == dict(row.form)
    wrong = (
        (
            (*row.form, ("use_pdl", True)),
            r"its form names use_pdl; this adapter passes thd, cu_seqlens, kv_source, paged_kv_page_size, quant to cudnn\.GatedAttentionBlockFwd",
        ),
        (row.form[:2], r"its form does not name kv_source, paged_kv_page_size, quant; this adapter passes "),
        (
            (*row.form[:3], ("paged_kv_page_size", 32), row.form[4]),
            r"its form says paged_kv_page_size 32; this adapter has the session build its attention cache in pages of 64 positions$",
        ),
    )
    for form, sentence in wrong:
        with pytest.raises(ValueError, match=r"^provider row fe\.gated_attention_block_extend: " + sentence):
            adapter(form).check_support(1, 64)
    with pytest.raises(ValueError, match=r"its form says quant 'fp4_attention', which is no constructor of the block's QuantSpec$"):
        adapter((*row.form[:4], ("quant", "fp4_attention")))._quant((1.0, 1.0, 1.0, 1.0))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    assert fe._ordinal("cuda") == fe._ordinal("cuda:1") == fe._ordinal(torch.device("cuda", 1)) == ("cuda", 1)
    assert fe._ordinal("cuda:0") == ("cuda", 0) and fe._ordinal("cpu") == ("cpu", None)


@pytest.mark.cpu_only_test
def test_the_declaration_a_plan_makes_is_the_one_the_first_pass_calls(monkeypatch):
    """A plan declares the block for the full chunk on scratch operands in the layout the session's state will have: the
    pages of the session's CAPACITY and the page-table row of the run's MAXIMUM LENGTH.  With a maximum length that
    needs more pages than the capacity, the first pass of a full chunk finds the declaration the plan made and
    compiled -- one declaration, compiled once, never a second one inside the first pass.  The launch of the load
    stays inside the scratch pool and its page table, and is left out where the full chunk is longer than the pages
    a sequence owns: no pass calls that declaration, and its slots and lengths would lie past the pool."""
    from model_samples.qwen_dense import configs

    model, seen = _tiny_model(), []
    g, page = model.geometry, 64
    many = configs.PASS_ROWS // page  # the most sequences a pass serves: a full chunk of one page
    # 100 positions are two pages; a maximum length of 400 is seven
    with _adapter_pair(monkeypatch, model, many, 100, seen, max_model_len=400) as (decode, passes, declarations):
        assert (passes.pass_chunk, passes.capacity, passes.max_model_len, passes.state.pages) == (64, 100, 400, 2)
        assert len(declarations) == 1
        (made,) = declarations.values()
        declared, scratch = made.block.declared, made.block.calls
        assert made.block.compiled == 1 and len(scratch) == 1, "declared and compiled by the plan, launched once by the load"
        assert tuple(declared["sample_k_cache"].shape) == (many * 2, g.attn_kv_heads, page, g.attn_head_dim) and tuple(
            declared["sample_block_table"].shape
        ) == (
            many,
            8,
        )
        assert int(scratch[0].tables["slot_mapping"].max()) < many * 2 * page and int(scratch[0].tables["kv_lens"].max()) <= 2 * page
        assert int(scratch[0].tables["block_table"].max()) < many * 2 and not seen
        passes.prefill(_prompts(many, 64))
        assert (
            len(seen) == 1 and seen[0].declared is made.block and len(declarations) == 1 and made.block.compiled == 1
        ), "the first pass calls the plan's declaration"
        pool, blocks = passes.state.layers[1].pool, passes.state.table.first_token().blocks[:many]
        assert tuple(pool.shape[:3]) == tuple(declared["sample_k_cache"].shape[:3]) and tuple(blocks.shape) == tuple(declared["sample_block_table"].shape)
    # a full chunk longer than the pages a sequence owns (one sequence: the rows of a pass): declared and compiled, never launched
    seen = []
    with _adapter_pair(monkeypatch, model, 1, 100, seen) as (decode, passes, declarations):
        (made,) = declarations.values()
        assert passes.pass_chunk > passes.state.pages * page and made.block.compiled == 1 and made.block.calls == []


@pytest.mark.cpu_only_test
def test_the_sessions_of_two_launch_streams_never_share_a_declaration(monkeypatch):
    """A declaration of the block holds what its launches write: its workspace, at several sequences the buffers of the
    rows of a call, and the scales of the layer it was last called for.  The declarations of a process are therefore
    kept by launch stream too -- PyTorch's current stream on the device where the block is declared and called, none
    off CUDA.  Two sessions of one geometry on two streams, which nothing orders, have a declaration each for every
    shape, with nothing mutable in common, and each is called on its own; on ONE stream the sessions share the
    declaration its first plan made, compiled once.  Held on a block that records its calls, the stream named by
    this test."""
    from model_samples.providers import fe

    asked = []

    def current_stream(device=None):
        asked.append(device)
        return SimpleNamespace(cuda_stream=0x5EED)

    monkeypatch.setattr(torch.cuda, "current_stream", current_stream)
    assert fe._stream("cpu") is None and fe._stream(torch.device("cpu")) is None and not asked, "off CUDA nothing is launched: no stream is asked for"
    assert fe._stream("cuda:1") == 0x5EED and asked == [torch.device("cuda", 1)], "the current stream of that device, by its handle"

    now = SimpleNamespace(stream=11)
    monkeypatch.setattr(fe, "_stream", lambda device: now.stream)
    model, sequences, capacity, seen = _tiny_model(), 2, 140, []
    with _adapter_pair(monkeypatch, model, sequences, capacity, seen) as (_, first, declarations):
        chunk = first.pass_chunk
        assert [(key[3:5], key[-1]) for key in declarations] == [((sequences, chunk), 11)], "planned and loaded on one stream"
        now.stream = 22
        _, second = _pair(model, sequences, capacity)  # the same geometry, planned and loaded on another stream
        assert [(key[3:5], key[-1]) for key in declarations] == [((sequences, chunk), 11), ((sequences, chunk), 22)]
        assert len({key[:-1] for key in declarations}) == 1, "one device, form, shape and layout: the stream alone tells the two apart"
        now.stream = 11
        first.prefill(_prompts(sequences, 40))
        now.stream = 22
        second.prefill(_prompts(sequences, 40, seed=2))
        assert [(key[3:5], key[-1]) for key in declarations][2:] == [((sequences, 40), 11), ((sequences, 40), 22)]
        full_first, full_second, on_first, on_second = declarations.values()
        assert [one.declared for one in seen] == [on_first.block, on_second.block], "each session was served by the declaration of its stream"
        assert [len(made.block.calls) for made in declarations.values()] == [0, 0, 1, 1] and all(made.block.compiled == 1 for made in declarations.values())
        for mine, theirs in ((full_first, full_second), (on_first, on_second)):
            assert mine.block is not theirs.block and mine.workspace is not theirs.workspace
            assert all(a is not b and a.data_ptr() != b.data_ptr() for a, b in zip((mine.cos, mine.sin, mine.slots), (theirs.cos, theirs.sin, theirs.slots)))
        assert on_first.scales is not None and on_second.scales is not None, "each holds the scales its own call wrote"
        # one stream: a third session finds the declarations of the first, and a call of it is theirs
        now.stream = 11
        _, third = _pair(model, sequences, capacity)
        third.prefill(_prompts(sequences, 40, seed=3))
        assert len(declarations) == 4 and seen[-1].declared is on_first.block and len(on_first.block.calls) == 2 and len(on_second.block.calls) == 1
        assert all(made.block.compiled == 1 for made in declarations.values()), "found, never declared anew"


# ---------------------------------------------------------------------- the kernels of a prompt's passes
#: the eight launches of one call of the block, as a trace of a pass on compute capability 10.0 names them (the head of each name)
BLOCK_LAUNCHES = (
    "cudnn_kernel_cutlass_frost_sm100_matmul_128x256x128_128x256x32_cluster2x1_2ctamma__i64div16___TensorMapswizzleTensorMapSwizzles128b_3_dtypeclass",
    "cudnn_kernel_cutlass_frost_qk_norm_rope_tma_tensorptrbf16gmemalign16o242562561_tensorptrbf16_gmem_align16_o_2561_tensorptrbf16_gmem_align16_o_2561",
    "cudnn_kernel_cutlass_frost_cache_write_tensorptrbf16gmemalign16o42562561_tensorptrbf16_gmem_align16_o_42562561_tensorptrbf16gmemalign16o464256i64i64i641",
    "cudnn_kernel_cutlass_build_thd_meta_o_descs_kernel_tensorptrbf16gmemalign16o1256i64i64i641_TensorMapswizzleTensorMapSwizzles128b_3_dtypeclass",
    "cudnn_kernel_cutlass__kernel_TensorMapswizzleTensorMapSwizzles128b_3_dtypeclass_cutlassbase_dsltypingBFloat16_tma_formatTensorMapDataFormatDEFAULT",
    "cudnn_kernel_cutlass_frost_elementwise_gate_tensorptrbf16gmemalign16o242562561_tensorptrbf16_gmem_align16_o_242562561_tensorptrbf16gmemalign16o242562561",
    "cudnn_kernel_cutlass_frost_quantize_fp8_tensorptrbf16gmemalign16o242562561_tensorptrf8E4M3FNgmemalign16o242562561_tensorptrf32_gmem_o_11_None_None",
    "cudnn_kernel_cutlass_frost_sm100_matmul_128x256x128_128x256x32_cluster2x1_2ctamma__i64div16___TensorMapswizzleTensorMapSwizzles128b_3_dtypeclass",
)
CHAIN_KERNEL = (
    "void at::native::vectorized_elementwise_kernel<4, at::native::BinaryFunctor<float, float, float, at::native::binary_internal::MulFunctor<float> > >"
)
GATHER_KERNEL = "void at::native::(anonymous namespace)::indexSelectLargeIndex<float, int, unsigned int, 2, 2, -2, true>"  # a constructed name of the family
HOST_READ = "Memcpy DtoH (Device -> Pageable)"
ENGINE_KERNEL = "cudnn_kernel_cutlass_frost_gdn_prefill_bf16_h16x48_d128"  # a kernel of the engine of the operation that serves the recurrence of a pass
LIBRARY_KERNEL = "nvjet_sm100_qqtst_64x8_128x16_4x1_v_bz_TNT"  # the library's 8-bit multiply of an out-projection of a pass, by a name of its family


#: the kernels of the block that the block's own modules define: the family the census gives the stage, and the head of
#: the kernel's symbol -- the prefix every kernel of the package is given, ``_kernel_cutlass_``, the kernel function
BLOCK_KERNEL_HEADS = (
    ("attention_block_qk_norm_rope", "cudnn_kernel_cutlass_frost_qk_norm_rope_tma_"),
    ("attention_block_cache_write", "cudnn_kernel_cutlass_frost_cache_write_"),
    ("attention_block_gate", "cudnn_kernel_cutlass_frost_elementwise_gate_"),
    ("attention_block_quantize_fp8", "cudnn_kernel_cutlass_frost_quantize_fp8_"),
)


@pytest.mark.cpu_only_test
def test_the_census_names_the_blocks_own_kernels_as_their_modules_name_them():
    """The block states no kernel symbols, so the census holds each of its stages by the head of its kernel's name, and
    the kernel check of a pass runs only on a GPU the block serves.  This holds the heads on any host, on launch
    records: a symbol that starts with the head of a stage's kernel is in the family the census gives the stage, and
    that head is the head of the launch this module's traces use for the stage.  How a kernel's module spells its
    symbol is not read here: the repository's source checker keeps the word ``cutlass`` in every kernel symbol of
    the package (``scripts/check_python_invariants.py``, rule ``cutlass-symbol``), and the names a device launches
    are held by the kernel check of a pass."""
    from model_samples import census
    from model_samples.census import Launch

    def family_of(name):
        return census.canonical(Launch(name, "kernel", 0.0, 0.5))

    launches = {family_of(name): name for name in BLOCK_LAUNCHES}
    for family, head in BLOCK_KERNEL_HEADS:
        read, held = family_of(head + "tensorptrbf16"), launches.get(family, "")
        assert read == family, f"a symbol that starts with {head} is read by the census as {read!r}, not as {family}"
        assert held.startswith(head), f"the launch of {family} in this module's traces does not start with {head}: {held!r}"


def _traced(sites, change=None):
    """The launch records of one traced pass over ``sites``, as a trace holds them: per call the kernels of its block -- the
    lookup's gather; the block's eight under their own names, in their order, behind a kernel of PyTorch's (what the
    adapter prepares for a call); the library's multiply, once, where the row of a projection names it; a kernel of the
    operation's engine between two of its chains'; a kernel of every family a chain declares -- and behind every call
    the host read of the check.  ``change(calls)`` edits the names of the calls before the records are made: a list
    of names per call, a name that starts with ``Mem`` a copy."""
    from model_samples import census
    from model_samples.census import Launch

    calls = []
    for site in sites:
        exact = [kernel for kernel in site.kernels if kernel.relation == "exact"]
        if site.block == "embedding":
            calls.append([GATHER_KERNEL])
        elif exact and site.entry != BLOCK_ENTRY:  # a row of the decode step in a pass: the one kernel its library launches for a call
            assert [kernel.id for kernel in exact] == ["cublaslt_fp8_gemm"], f"{site.name}: an exact row this module's traces have no launch for"
            calls.append([LIBRARY_KERNEL])
        elif exact:
            calls.append([CHAIN_KERNEL, *BLOCK_LAUNCHES])
        elif any(kernel.relation == "engine" for kernel in site.kernels):
            calls.append([CHAIN_KERNEL, ENGINE_KERNEL, CHAIN_KERNEL])
        else:
            calls.append([CHAIN_KERNEL for _ in site.kernels])
    if change is not None:
        change(calls)
    records, at = [], 0.0
    for names in calls:
        for name in names:
            records.append(Launch(name, "copy" if name.startswith("Mem") else "kernel", at, at + 0.5, bytes=64 if name.startswith("Mem") else None))
            at += 1.0
        records.append(Launch(HOST_READ, "copy", at, at + 0.5, bytes=census.CALL_MARK_BYTES))
        at += 1.0
    return records


@pytest.mark.cpu_only_test
def test_the_kernels_of_a_pass_are_held_to_its_plan_with_the_blocks_eight_per_attention_layer():
    """The kernel check of a prompt pass holds the launch records of every block call to the row of its block
    (``census.TracedPass``).  On compute capability 10.0 a pass of 63 rows over the published layers has three kernel
    rows on the stack ``native``: 16 calls of the block -- eight launches each, under the block's own names, in the
    block's order, with nothing between them, behind what the adapter prepares for the call --, 48 calls of the
    operation that serves the recurrence, each with a kernel of its engine, and 48 calls of the out-projection of a
    linear-attention layer, each one launch of the library's 8-bit multiply (the in-projection on its chain, by
    name); the lookup's gather; and the kernels of the chains around them.  (The norm's row of a pass is put on its
    chain here too: the kernels of its calls are held in the norm's own host module.)
    The names of a trace on that class are the block's census entries.  A call of the block with a kernel missing,
    with a launch or a copy between two of its eight, with its kernels in another order, with the multiply launched
    once, a kernel no pattern names, one of its eight under a symbol of the package that no family of the block
    holds, or a kernel of another library, fails by its own sentence -- and so does a kernel of either row in a
    call of the other.  Without kernel activity records the check is NOT OBSERVED, never a pass."""
    from model_samples import Session, census, tie_out
    from model_samples.blocks import DeviceFacts, plan
    from model_samples.qwen_dense import QwenDense, configs

    ids = [family for family, pattern in ((next(family for family, pattern in census.FAMILIES if pattern.search(name)), None) for name in BLOCK_LAUNCHES)]
    wanted = [
        "attention_block_fp8_matmul",
        "attention_block_qk_norm_rope",
        "attention_block_cache_write",
        "attention_block_attention_setup",
        "attention_block_attention",
        "attention_block_gate",
        "attention_block_quantize_fp8",
    ]
    assert ids == [*wanted, "attention_block_fp8_matmul"], "every launch of a call is a census entry of the block, by the head of its name"
    assert census.canonical(census.Launch(ENGINE_KERNEL, "kernel", 0.0, 0.5)) == "gdn_forward"

    model = QwenDense()
    passes = model.pass_model()
    # the rows this test is written on: by itself a pass of 63 rows runs the MLP's down multiply and the head on the decode step's kernel rows too,
    # and the entry of the head's quantise states its launches from a device; they are selected on their chains by name (their own tests hold them)
    on_chains = {"mlp.down": "torch_ref.linear", "output_head.quantize": "torch_ref.quantize", "output_head": "torch_ref.linear"}
    # ... and so are the in-projection, which a pass of 63 rows runs on a graph the sample builds, and the MLP's gate / up, which it runs on its
    # entry; 63 rows are the last of the library's row of the out-projection: from 64 the graph serves it too
    on_chains.update({block: configs.PROMPT_PROVIDERS[block][-1].key for block in ("projection.fp8.in", "mlp.gate_up")})
    # the norm of a pass on its chain for this test: its row is not this module's, and the launch facts of its row are read from the built entry
    on_chains["add_norm_quantize"] = "torch_ref.add_norm_quantize"
    # ... and the recurrence on the row of the operation alone: by itself a pass takes the row of the three entries (the tests of that row hold it)
    written_on = {"linear_attention.prompt": "fe.gated_delta_net+torch_ref.gdn_chains", **on_chains}
    resolved = plan(configs.PROMPT_PROVIDERS, passes.regimes, DeviceFacts((10, 0)), 1, 63, "native", written_on, model=passes, source=passes.table_source)
    sites = census.expected(resolved, passes, 63)
    on_block = [site for site in sites if site.block == "attention.prompt"]
    on_op = [site for site in sites if site.block == "linear_attention.prompt"]
    assert len(sites) == 421 and len(on_block) == 16 and all(site.entry == BLOCK_ENTRY and site.facts is None and not site.wrong for site in on_block)
    assert len(on_op) == 48 and all([kernel.relation for kernel in site.kernels] == ["engine", "fallback", "fallback"] for site in on_op)
    assert all([kernel.relation for kernel in site.kernels] == ["exact"] * 8 + ["fallback"] for site in on_block)
    # ... and the out-projection of a linear-attention layer on the library's row of the stack: one exact kernel a call, beside the row's family
    on_library = [site for site in sites if site.block == "projection.fp8.out"]
    assert len(on_library) == 48 and all([kernel.id for kernel in site.kernels] == ["cublaslt_fp8_gemm", "cublas"] for site in on_library)
    assert all([kernel.relation for kernel in site.kernels] == ["exact", "fallback"] and site.entry != BLOCK_ENTRY for site in on_library)
    assert census.canonical(census.Launch(LIBRARY_KERNEL, "kernel", 0.0, 0.5)) == "cublaslt_fp8_gemm"

    def checked(change=None):
        traced = census.TracedPass.of(sites, _traced(sites, change))
        return traced, *traced.judge()

    held, status, sentences = checked()
    assert (status, sentences) == (census.PASS, []), sentences
    # here every chain launches one kernel per family it declares: 308 chains, 177 of them with a multiply (two families) -- the 356 and 225
    # of a pass of chains less the 48 calls of the out-projection, whose chain is a multiply
    on_a_row = ("attention.prompt", "linear_attention.prompt", "projection.fp8.out", "embedding")
    chains = [site for site in sites if site.block not in on_a_row]
    assert (len(chains), sum(len(site.kernels) for site in chains)) == (356 - 48, 356 - 48 + 225 - 48)
    launches = 1 + 16 * 9 + 48 * 3 + 48 + 308 + 177
    assert launches == 822 and held.summary() == (
        f"of a prompt pass: 421 block calls with {launches} launches, each call's held to the row of its block by name; the exact kernels of 16 calls "
        "of several held in the order of their row, with nothing between them; 48 of 48 calls of an operation with an engine of its own launched its "
        "kernels"
    )
    first = next(index for index, site in enumerate(sites) if site.block == "attention.prompt")
    op = next(index for index, site in enumerate(sites) if site.block == "linear_attention.prompt")
    assert (sites[first].name, sites[op].name) == ("attention.prompt (layer 3)", "linear_attention.prompt (layer 0)")
    at = 1  # where the eight of a call of the block start: behind the one kernel its adapter launched for it

    def missing_one(calls):  # the first call's attention is not launched
        del calls[first][at + 4]

    def one_between(calls):  # a kernel of PyTorch's between the cache write and the attention's setup of the first call
        calls[first].insert(at + 3, CHAIN_KERNEL)

    def a_copy_between(calls):  # ... and a copy there
        calls[first].insert(at + 3, "Memcpy DtoD (Device -> Device)")

    def swapped(calls):  # the gate in front of the attention
        calls[first][at + 4], calls[first][at + 5] = calls[first][at + 5], calls[first][at + 4]

    def one_multiply(calls):  # the out-projection is not launched: the multiply's kernel once where the row names it twice
        del calls[first][at + 7]

    def unnamed(calls):
        calls[first].insert(0, "cudnn_kernel_frost_some_other_stage_0")

    def renamed(calls):  # the first call's cache write under another symbol of the package
        calls[first][at + 2] = "cudnn_kernel_cutlass_frost_some_other_stage_0"

    def a_multiply_of_a_library(calls):  # in front of the eight: the row declares PyTorch's own there, and nothing else
        calls[first].insert(0, "void cublasGemmKernel<float>(int)")

    def of_the_engine(calls):  # a kernel of the operation's engine in a call of the block
        calls[first].insert(0, ENGINE_KERNEL)

    def of_the_block(calls):  # ... and a kernel of the block in a call of the operation
        calls[op].append(BLOCK_LAUNCHES[0])

    block, recurrence = sites[first].name, sites[op].name
    between = "between the exact launches of the call: nothing may stand between them"
    for change, wanted_sentences in (
        (missing_one, [f"{block}: 0 launches of attention_block_attention where a call makes 1"]),
        (one_between, [f"{block}: a launch of pytorch ('{CHAIN_KERNEL[:48]}"]),
        (a_copy_between, [f"{block}: a copy ('Memcpy DtoD (Device -> Device)') {between}"]),
        (swapped, [f"{block}: the exact launches of the call are not in the order of its row: launch 5 of 8 is attention_block_gate "]),
        (one_multiply, [f"{block}: 1 launches of attention_block_fp8_matmul where a call makes 2"]),
        (unnamed, [f"{block}: launched a kernel that no pattern names: 'cudnn_kernel_frost_some_other_stage_0'"]),
        (
            renamed,
            [
                f"{block}: launched cudnn_fe ('cudnn_kernel_cutlass_frost_some_other_stage_0'), which the row of its block does not declare",
                f"{block}: 0 launches of attention_block_cache_write where a call makes 1",
            ],
        ),
        (a_multiply_of_a_library, [f"{block}: launched cublas ('void cublasGemmKernel<float>(int)'), which the row of its block does not declare"]),
        (of_the_engine, [f"{block}: launched gdn_forward ({ENGINE_KERNEL!r}), which the row of its block does not declare"]),
        (of_the_block, [f"{recurrence}: launched attention_block_fp8_matmul ("]),
    ):
        _, status, sentences = checked(change)
        assert status == census.FAIL and len(sentences) == len(wanted_sentences), (change.__name__, sentences)
        assert all(sentence.startswith(wanted) for sentence, wanted in zip(sentences, wanted_sentences)), (change.__name__, sentences)
        assert sentences[0].endswith(between) or change not in (one_between, a_copy_between), sentences
    unobserved = census.TracedPass.of(sites, [], "this PyTorch build records no kernel activity")
    assert unobserved.judge() == (census.NOT_OBSERVED, [])
    assert unobserved.summary() == "of a prompt pass not observed: this PyTorch build records no kernel activity"

    # on a session: the first pass of the route's own prompt, traced from a zero state; the CPU has no kernel activity records
    tiny = _tiny_model()
    decode, routed = _pair(tiny, 2, 80)
    prompts = _prompts(2, 70)
    routed.prefill(prompts)
    status, why, lines = tie_out.pass_kernel_check(routed)
    assert status == census.NOT_OBSERVED and why and len(lines) == 1
    assert lines[0] == f"  kernels, a pass   of a prompt pass not observed: {why} (2 x 70 tokens)    NOT OBSERVED"
    assert routed.state.position == 0 and routed.prompt_record.prompt is None and routed.pass_tap is None, "the session is left reset"
    assert not hasattr(Session, "trace_prompt"), "one traced pass a check: the whole prompt is not traced"
