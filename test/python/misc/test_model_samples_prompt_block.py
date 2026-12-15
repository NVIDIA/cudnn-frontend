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

No GPU, no weights on disk, no profiler."""

import contextlib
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


def _pair(model, sequences, capacity, **stand_ins):
    """Two sessions of the reference stack on one load, on the CPU: one feeds its prompt through decode steps, the other in
    prompt passes; the plans of both are resolved with ``stand_ins`` in place.  -> ``(decode, passes)``, loaded."""
    from model_samples import Session, TextIO

    text = TextIO.synthetic(model.geometry.vocab)
    common = dict(sequences=sequences, stack="reference", device="cpu", capacity=capacity)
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
