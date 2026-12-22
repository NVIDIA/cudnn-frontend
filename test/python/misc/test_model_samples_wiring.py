# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-only tests of the wiring file of the dense Qwen 3.5 architecture (``samples/models/model_samples/qwen_dense/wiring.py``):
the block calls of every pass, in order, and the same order as data.

The functions of the file run here on recording stand-ins for the blocks.  A stand-in computes nothing: it hands back
fresh tensors, as many as the block has results, and keeps the call with its operands.

* The calls -- block, layer or pass, call site, order -- against the lists of the file (``step_calls``, ``pass_calls``,
  ``STEP_LAYER``, ``PROMPT_LAYER``, ``DRAFT_BODY``, ``DRAFT_HEAD``, ``DRAFT_WRITE``) and against what the model, its
  prompt pass and the drafter hand a plan and the kernel check (``wiring()``, ``sites()``, ``calls()``), for layer
  orders from one layer of either kind to the published 64.
* The operand flow, written here from the architecture: which result feeds which call, by identity, and where a function
  takes a view, that it is a view of the result it is taken from.
* What a function of the file does with a tensor.  Every tensor of a run is of a class that notes each torch function
  applied to it inside the function under test and raises for anything but a row count, a view and the one ``stack`` of
  a step's proposals: a value read back to the host and a branch on one (``item``, ``tolist``, ``cpu``, a truth value, a
  comparison) raise.  A view is held to stand in the memory of the tensor it is taken from: an index that is a list of
  host integers gathers a copy, and raises.  A layer's state is an object whose every attribute raises: it is handed on,
  not looked into.
* What stays in the classes: ``QwenDense.step``, ``QwenDense.prompt_pass`` and the drafter's ``body``, ``propose``,
  ``draft`` and ``write`` make the calls of the wiring functions on the views of the state they name, refuse in front
  of the first call, and keep the state's books behind the last one.

No GPU, no weights, no checkpoint."""

import collections
import contextlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

pytestmark = [pytest.mark.L0, pytest.mark.cpu_only_test]

MODELS = Path(__file__).resolve().parents[3] / "samples" / "models"
LA, FA = "linear_attention", "full_attention"
#: the layer orders a step is run over; ``"published"`` stands for the published model's own
ORDERS = ((LA,), (FA,), (LA, FA), (FA, LA), (LA, LA, LA, FA), (FA, LA, LA, LA, FA), "published")
#: what a function of the wiring file applies to a tensor: its row count and a view of it; and, in ``draft`` alone, the
#: one ``stack`` that puts the proposals of a step's passes side by side
VIEWS = ("shape.__get__", "__getitem__", "unflatten")
ALLOWED = (*VIEWS, "stack")
#: the blocks that hand back several results, and how many
RESULTS = {"add_norm_quantize": 3, "attention.prepare": 2, "draft.norm_quantize": 3, "draft.attention.prepare": 2, "draft.final_norm": 3}
#: the blocks whose last operand is their call site
SITED = ("add_norm_quantize", "projection.fp8.in", "projection.fp8.out", "draft.projection", "draft.norm_quantize")

Call = collections.namedtuple("Call", "block layer operands results")
_WATCH = {"on": False, "applied": []}


@pytest.fixture(scope="module", autouse=True)
def helper_layer():
    """``samples/models`` on ``sys.path`` for this module only: the path and every ``model_samples`` module leave with it."""
    sys.path.insert(0, str(MODELS))
    yield
    sys.path.remove(str(MODELS))
    for name in [n for n in sys.modules if n == "model_samples" or n.startswith("model_samples.")]:
        del sys.modules[name]


# ---------------------------------------------------------------------- the stand-ins
class Rows(torch.Tensor):
    """A tensor of a run on stand-in blocks.  While the watch is on -- inside the function under test, outside the stand-in
    blocks -- every torch function applied to one is noted, and one outside ``ALLOWED`` raises; so does an index that is
    itself a tensor, which is a copy chosen by values, and an index or an ``unflatten`` whose result does not stand in
    the memory of the tensor it is taken from: an index that is a list of host integers or of booleans gathers a copy."""

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        if not _WATCH["on"]:
            return super().__torch_function__(func, types, args, kwargs or {})
        owner = getattr(func, "__self__", None)  # of a property's getter, the property: ``Tensor.shape.__get__``
        name = getattr(func, "__name__", repr(func))
        name = f"{owner.__name__}.__get__" if name == "__get__" and owner is not None else name
        _WATCH["applied"].append(name)
        if name not in ALLOWED:
            raise AssertionError(f"the wiring applied {name} to a tensor: it reads a row count, takes a view and stacks the proposals of a step")
        if name == "__getitem__" and any(isinstance(part, torch.Tensor) for part in (args[1] if isinstance(args[1], tuple) else (args[1],))):
            raise AssertionError("the wiring applied __getitem__ with a tensor as the index: a copy chosen by values, not a view")
        result = super().__torch_function__(func, types, args, kwargs or {})
        if name in ("__getitem__", "unflatten"):
            with _watch(False):
                if not _is_view(result, args[0]):
                    raise AssertionError(f"the wiring applied {name} and was handed a copy: an index that is a list gathers, it takes no view")
        return result


@contextlib.contextmanager
def _watch(on=True):
    """The watch over ``Rows``: on while a function under test runs, off while a stand-in block or the test looks at one."""
    was, _WATCH["on"] = _WATCH["on"], on
    try:
        yield
    finally:
        _WATCH["on"] = was


def _run(function, *arguments):
    """``function(*arguments)`` under the watch -> what it returned and the torch functions it applied to a tensor, in order."""
    del _WATCH["applied"][:]
    with _watch():
        returned = function(*arguments)
    return returned, tuple(_WATCH["applied"])


def _tensor(*shape, dtype=torch.float32):
    """A weight or an operand of a run: a ``Rows`` of its own."""
    return torch.zeros(shape or (1,), dtype=dtype).as_subclass(Rows)


def _ids(rows):
    return _tensor(rows, dtype=torch.int32)


class Handed:
    """An operand a wiring function hands on without looking into it: every attribute of it raises, and so do its truth
    value and a comparison with it."""

    def __init__(self, label):
        self.__dict__["label"] = label

    def __repr__(self):
        return f"<{self.__dict__['label']}>"

    def __getattr__(self, name):
        raise AssertionError(f"the wiring looked into {self!r}: .{name}")

    def __bool__(self):
        raise AssertionError(f"the wiring branched on {self!r}")

    def __eq__(self, other):
        raise AssertionError(f"the wiring compared {self!r}")

    __hash__ = object.__hash__


class Blocks:
    """Recording stand-ins for the blocks of a pass.  A call hands back fresh ``Rows`` -- one tensor, or a tuple of as many
    as the block has results (``RESULTS``) -- and is kept in ``calls`` with its operands and what it handed back.  A
    result has the rows of the ids the pass embedded (of the rows a head was handed) and four columns, or what
    ``columns`` says for a (block, layer); element ``e`` of the result of call ``n`` holds ``1000 n + e``, so a view is
    read by its values.  A token choice hands back one id per row, or ``ids`` of them."""

    def __init__(self, columns=None, ids=None):
        self.calls, self.columns, self.ids, self.rows = [], columns or {}, ids, 0

    def _fresh(self, *shape, dtype=torch.float32):
        count = 1
        for extent in shape:
            count *= extent
        return (torch.arange(count, dtype=dtype).reshape(shape) + 1000 * len(self.calls)).as_subclass(Rows)

    def __call__(self, block, layer, *operands):
        with _watch(False):  # a block is not the wiring: it reads what it likes
            if block in ("embedding", "draft.embedding", "draft.head.quantize", "output_head.quantize"):
                self.rows = operands[0].shape[0]
            if block in ("token_choice", "draft.token_choice"):
                results = self._fresh(self.rows if self.ids is None else self.ids, dtype=torch.int32)
            elif block in RESULTS:
                results = tuple(self._fresh(self.rows, 4) for _ in range(RESULTS[block]))
            else:
                results = self._fresh(self.rows, self.columns.get((block, layer), 4))
            self.calls.append(Call(block, layer, operands, results))
            return results


def _same(handed, expected, what):
    """The operands of a call are the expected objects themselves; a call site, a position and ``None`` by value."""
    assert len(handed) == len(expected), f"{what}: {len(handed)} operands"
    for place, (got, want) in enumerate(zip(handed, expected)):
        if isinstance(want, (str, int, type(None))):
            assert isinstance(got, type(want)) and got == want, f"{what}: operand {place} is {got!r}, not {want!r}"
        else:
            assert got is want, f"{what}: operand {place} is not the object it is handed from"


def _is_view(view, owner):
    """Whether ``view`` stands in the memory of ``owner``: nothing was copied for it."""
    return view.untyped_storage().data_ptr() == owner.untyped_storage().data_ptr()


def _tiny_model():
    from model_samples.qwen_dense import Geometry, QwenDense

    geometry = Geometry(
        layer_kinds=(LA, FA),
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


def _kinds(order):
    from model_samples.qwen_dense import QwenDense

    return QwenDense().geometry.layer_kinds if order == "published" else order


def _order_id(order):
    return order if isinstance(order, str) else "-".join("la" if kind == LA else "fa" for kind in order)


def _weights(kinds):
    """Stand-in weights of a model of ``kinds``, in the classes a load fills: every tensor a ``Rows`` of its own, every
    quantisation an object of its own, and per layer the operands of its kind.  -> the weights and, for ``Blocks``, the
    columns of every linear-attention layer's in-projection row (the wiring takes its two views by them)."""
    from model_samples.providers import AttentionParams, GdnParams, Quant
    from model_samples.qwen_dense.model import LayerWeights, Weights

    layers, columns = [], {}
    for i, kind in enumerate(kinds):
        gdn = attn = out_quant = None
        if kind == LA:
            gdn = GdnParams(1, 2, 3, _tensor(), _tensor(), _tensor(), _tensor(), _tensor(), _tensor())
            columns[("projection.fp8.in", i)] = gdn.qkv_channels + gdn.value_heads * gdn.head_dim
        else:
            attn, out_quant = AttentionParams(2, 1, 8, 4, 1.0e4, _tensor(), _tensor()), Quant("fp8", 0.5 + i)
        layers.append(
            LayerWeights(
                kind=kind,
                input_norm=_tensor(),
                in_quant=Quant("fp8", 1.0 + i),
                in_proj=_tensor(),
                out_proj=_tensor(),
                post_norm=_tensor(),
                mlp_quant=Quant("nvfp4", 2.0 + i),
                gate_up=_tensor(),
                down_quant=Quant("nvfp4", 3.0 + i),
                down=_tensor(),
                gdn=gdn,
                attn=attn,
                out_quant=out_quant,
            )
        )
    return Weights(embedding=_tensor(), layers=layers, final_norm=_tensor(), head_quant=Quant("nvfp4", 0.25), head=_tensor()), columns


def _step(kinds, rows=3):
    """One ``wiring.step`` over layers of ``kinds`` on stand-in blocks: what it was handed, what it made and returned."""
    from model_samples.qwen_dense import wiring

    weights, columns = _weights(kinds)
    blocks = Blocks(columns)
    states = [Handed(f"the state of layer {i}") for i in range(len(kinds))]
    slots, ids, position = _ids(rows), _ids(rows), 7
    returned, applied = _run(wiring.step, blocks, weights, states, slots, position, ids)
    return SimpleNamespace(blocks=blocks, weights=weights, states=states, slots=slots, ids=ids, position=position, returned=returned, applied=applied)


def _hold_step(calls, weights, states, slots, position, ids):
    """The calls of one step, in order: what each is handed, from the architecture.  -> what the step's last three blocks
    made: the chosen ids, the logits and the final-norm rows."""
    calls = iter(calls)

    def made(block, layer):
        call = next(calls)
        assert (call.block, call.layer) == (block, layer)
        return call

    embedding = made("embedding", -1)
    _same(embedding.operands, (ids, weights.embedding), "the embedding")
    branch, residual = embedding.results, None  # the first norm has no residual stream to add to
    for i, w in enumerate(weights.layers):
        at = f"layer {i} ({w.kind})"
        norm = made("add_norm_quantize", i)
        _same(norm.operands, (branch, residual, w.input_norm, w.in_quant, w.kind + (".first" if i == 0 else "")), f"{at}, the input norm")
        row = made("projection.fp8.in", i)
        site = "linear_attention.qkvz" if w.kind == LA else "full_attention.qkv"
        _same(row.operands, (norm.results[0], w.in_proj, site), f"{at}, the in-projection")
        if w.kind == LA:
            mixer = made("linear_attention.step", i)
            x, z = mixer.operands[:2]
            _same(mixer.operands[2:], (norm.results[1], slots, w.gdn, states[i]), f"{at}, the linear-attention step")
            # the two operands the step reads of the in-projection's row: its first columns, and the rest per value head
            split, heads, width = w.gdn.qkv_channels, w.gdn.value_heads, w.gdn.head_dim
            assert _is_view(x, row.results) and _is_view(z, row.results), f"{at}: two views of the row, nothing copied"
            assert torch.equal(x, row.results[:, :split]) and torch.equal(z, row.results[:, split:].reshape(-1, heads, width)), at
            mixed = mixer.results
        else:
            prepare = made("attention.prepare", i)
            _same(prepare.operands, (row.results, states[i], position, w.attn), f"{at}, the preparation")
            core = made("attention.core", i)
            _same(core.operands, (prepare.results[0], states[i], position), f"{at}, the core")
            gate = made("attention.gate_quantize", i)
            _same(gate.operands, (core.results, prepare.results[1], w.out_quant), f"{at}, the gate")
            mixed = gate.results
        out = made("projection.fp8.out", i)
        _same(out.operands, (mixed, w.out_proj, w.kind + ".out"), f"{at}, the out-projection")
        post = made("add_norm_quantize", i)
        _same(post.operands, (out.results, norm.results[2], w.post_norm, w.mlp_quant, "mlp"), f"{at}, the norm in front of the MLP")
        gate_up = made("mlp.gate_up", i)
        _same(gate_up.operands, (post.results[0], w.gate_up, w.down_quant), f"{at}, the MLP's gate and up")
        down = made("mlp.down", i)
        _same(down.operands, (gate_up.results, w.down), f"{at}, the MLP's down")
        branch, residual = down.results, post.results[2]
    last = made("add_norm_quantize", len(weights.layers))
    _same(last.operands, (branch, residual, weights.final_norm, None, "output_head"), "the last norm: no quantisation")
    codes = made("output_head.quantize", -1)
    _same(codes.operands, (last.results[1], weights.head_quant), "the head's quantisation")
    logits = made("output_head", -1)
    _same(logits.operands, (codes.results, weights.head), "the output head")
    choice = made("token_choice", -1)
    _same(choice.operands, (logits.results,), "the token choice")
    assert next(calls, None) is None, "no call behind the token choice"
    return choice.results, logits.results, last.results[1]


def _pass(kinds, sequences=3, tokens=4):
    """One ``wiring.prompt_pass`` over layers of ``kinds`` on stand-in blocks, ``tokens`` tokens of ``sequences`` sequences:
    what it was handed, what it made and returned."""
    from model_samples.qwen_dense import wiring

    weights, columns = _weights(kinds)
    blocks = Blocks(columns)
    states = [Handed(f"the state of layer {i}") for i in range(len(kinds))]
    slots, ids, position = _ids(sequences), _ids(sequences * tokens), 7
    returned, applied = _run(wiring.prompt_pass, blocks, weights, states, slots, position, ids, tokens)
    return SimpleNamespace(
        blocks=blocks, weights=weights, states=states, slots=slots, ids=ids, position=position, tokens=tokens, returned=returned, applied=applied
    )


def _hold_prompt(calls, weights, states, slots, position, ids, tokens):
    """The calls of one prompt pass, in order: what each is handed, from the architecture.  -> what the pass's last three
    blocks made and its final-norm rows: the chosen ids, the logits, the rows of every token."""
    calls = iter(calls)

    def made(block, layer):
        call = next(calls)
        assert (call.block, call.layer) == (block, layer)
        return call

    embedding = made("embedding", -1)
    _same(embedding.operands, (ids, weights.embedding), "the embedding")
    branch, residual = embedding.results, None  # the first norm has no residual stream to add to
    for i, w in enumerate(weights.layers):
        at = f"layer {i} ({w.kind})"
        norm = made("add_norm_quantize", i)
        _same(norm.operands, (branch, residual, w.input_norm, w.in_quant, w.kind + (".first" if i == 0 else "")), f"{at}, the input norm")
        if w.kind == LA:  # the two projections around one block for the tokens of the pass, on the slots of the sequences
            row = made("projection.fp8.in", i)
            _same(row.operands, (norm.results[0], w.in_proj, "linear_attention.qkvz"), f"{at}, the in-projection")
            mixer = made("linear_attention.prompt", i)
            x, z = mixer.operands[:2]
            _same(mixer.operands[2:], (norm.results[1], slots, w.gdn, states[i], tokens), f"{at}, the linear-attention block of a pass")
            split, heads, width = w.gdn.qkv_channels, w.gdn.value_heads, w.gdn.head_dim
            assert _is_view(x, row.results) and _is_view(z, row.results), f"{at}: two views of the row, nothing copied"
            assert torch.equal(x, row.results[:, :split]) and torch.equal(z, row.results[:, split:].reshape(-1, heads, width)), at
            out = made("projection.fp8.out", i)
            _same(out.operands, (mixer.results, w.out_proj, "linear_attention.out"), f"{at}, the out-projection")
            mixed = out.results
        else:  # one block from the layer's 8-bit operand to its branch, on its cache from the pass's position on
            block = made("attention.prompt", i)
            _same(block.operands, (norm.results[0], w.in_proj, w.attn, w.out_quant, w.out_proj, states[i], position, tokens), f"{at}, the attention block")
            mixed = block.results
        post = made("add_norm_quantize", i)
        _same(post.operands, (mixed, norm.results[2], w.post_norm, w.mlp_quant, "mlp"), f"{at}, the norm in front of the MLP")
        gate_up = made("mlp.gate_up", i)
        _same(gate_up.operands, (post.results[0], w.gate_up, w.down_quant), f"{at}, the MLP's gate and up")
        down = made("mlp.down", i)
        _same(down.operands, (gate_up.results, w.down), f"{at}, the MLP's down")
        branch, residual = down.results, post.results[2]
    last = made("add_norm_quantize", len(weights.layers))
    _same(last.operands, (branch, residual, weights.final_norm, None, "output_head"), "the last norm: no quantisation")
    # the head: on the last row of every sequence alone, a view of the final-norm rows
    codes = made("output_head.quantize", -1)
    rows, normed = codes.operands[0], last.results[1]
    sequences = normed.shape[0] // tokens
    assert _is_view(rows, normed) and tuple(rows.shape) == (sequences, normed.shape[1]), "the row select copies nothing"
    assert torch.equal(rows, normed.reshape(sequences, tokens, -1)[:, -1]), "of the final-norm rows, the last of every sequence"
    _same(codes.operands[1:], (weights.head_quant,), "the head's quantisation")
    logits = made("output_head", -1)
    _same(logits.operands, (codes.results, weights.head), "the output head")
    choice = made("token_choice", -1)
    _same(choice.operands, (logits.results,), "the token choice")
    assert next(calls, None) is None, "no call behind the token choice"
    return choice.results, logits.results, normed


def _drafter_weights():
    """Stand-in weights of a drafter: every tensor a ``Rows`` of its own, and the copies a pass multiplies on by name."""
    from model_samples.providers import Quant

    plain = ("embedding", "pre_fc_norm_embedding", "pre_fc_norm_hidden", "input_norm", "q_norm", "k_norm", "post_norm", "final_norm", "head_ids")
    copies = {name: SimpleNamespace(name=name) for name in ("fc", "qkv", "o", "gate_up", "down", "head")}
    return SimpleNamespace(head_quant=Quant("nvfp4", 0.5), copies=copies, **{name: _tensor() for name in plain})


def _cache(sequences, capacity=32):
    from model_samples.state import KvCache

    return KvCache(_tensor(sequences, 1, capacity, 2, dtype=torch.bfloat16), _tensor(sequences, 1, capacity, 2, dtype=torch.bfloat16))


def _hold_pass(calls, weights, cache, params, hidden, ids, position, index):
    """The fifteen calls of the body of draft pass ``index``, read off ``calls``: what each is handed.  -> its final-norm rows."""
    from model_samples.providers import ROW_QUANT

    def made(block):
        call = next(calls)
        assert (call.block, call.layer) == (block, index)
        return call

    at, copies = f"pass {index}", weights.copies
    embedding = made("draft.embedding")
    _same(embedding.operands, (ids, weights.embedding), f"{at}, the embedding")
    joint = made("draft.pre_fc_norm")
    _same(joint.operands, (embedding.results, hidden, weights.pre_fc_norm_embedding, weights.pre_fc_norm_hidden, ROW_QUANT), f"{at}, the two norms")
    stream = made("draft.projection")
    _same(stream.operands, (joint.results, copies["fc"], "fc"), f"{at}, the first multiply")
    first = made("draft.norm_quantize")
    _same(first.operands, (stream.results, None, weights.input_norm, ROW_QUANT, "input"), f"{at}: the first multiply's rows are the stream, no add")
    qkv = made("draft.projection")
    _same(qkv.operands, (first.results[0], copies["qkv"], "qkv"), f"{at}, the in-projection")
    # the attention blocks: the drafter's cache as a view of this pass's rows per sequence, at the pass's position
    prepare = made("draft.attention.prepare")
    view = prepare.operands[1]
    _same(prepare.operands, (qkv.results, view, position, params), f"{at}, the preparation")
    assert view is not cache and view.k is cache.k and view.v is cache.v and view.tokens == hidden.shape[0] // cache.k.shape[0], at
    core = made("draft.attention.core")
    _same(core.operands, (prepare.results[0], view, position), f"{at}, the core")
    gate = made("draft.gate_quantize")
    _same(gate.operands, (core.results, prepare.results[1], ROW_QUANT), f"{at}, the gate")
    out = made("draft.projection")
    _same(out.operands, (gate.results, copies["o"], "o"), f"{at}, the out-projection")
    second = made("draft.norm_quantize")
    _same(second.operands, (out.results, first.results[2], weights.post_norm, ROW_QUANT, "mlp"), f"{at}, the norm in front of the MLP")
    gate_up = made("draft.projection")
    _same(gate_up.operands, (second.results[0], copies["gate_up"], "gate_up"), f"{at}, the MLP's gate and up")
    product = made("draft.silu_mul")
    _same(product.operands, (gate_up.results,), f"{at}, SiLU x up")
    codes = made("draft.activation_quantize")
    _same(codes.operands, (product.results, ROW_QUANT), f"{at}, the product's quantisation")
    down = made("draft.projection")
    _same(down.operands, (codes.results, copies["down"], "down"), f"{at}, the MLP's down")
    last = made("draft.final_norm")
    _same(last.operands, (down.results, second.results[2], weights.final_norm, None), f"{at}, the last norm: no quantisation")
    return last.results[1]


def _hold_write(calls, weights, cache, params, hidden, ids, position):
    """The six calls of the drafter's cache write behind a prompt pass, read off ``calls``: what each is handed, under pass
    0, to the preparation that writes the cache -- and no call behind it."""
    from model_samples.providers import ROW_QUANT

    def made(block):
        call = next(calls)
        assert (call.block, call.layer) == (block, 0)
        return call

    copies = weights.copies
    embedding = made("draft.embedding")
    _same(embedding.operands, (ids, weights.embedding), "the embedding of the tokens that follow the rows")
    joint = made("draft.pre_fc_norm")
    _same(joint.operands, (embedding.results, hidden, weights.pre_fc_norm_embedding, weights.pre_fc_norm_hidden, ROW_QUANT), "the two norms")
    stream = made("draft.projection")
    _same(stream.operands, (joint.results, copies["fc"], "fc"), "the first multiply")
    first = made("draft.norm_quantize")
    _same(first.operands, (stream.results, None, weights.input_norm, ROW_QUANT, "input"), "the first multiply's rows are the stream, no add")
    qkv = made("draft.projection")
    _same(qkv.operands, (first.results[0], copies["qkv"], "qkv"), "the in-projection")
    prepare = made("draft.attention.prepare")
    view = prepare.operands[1]
    _same(prepare.operands, (qkv.results, view, position, params), "the preparation, which writes the cache")
    assert view is not cache and view.k is cache.k and view.v is cache.v and view.tokens == hidden.shape[0] // cache.k.shape[0]
    assert next(calls, None) is None, "no call behind the write of the cache: a prompt position has no proposal"


def _hold_head(calls, weights, index):
    """The three calls of the head of draft pass ``index``, read off ``calls``.  -> the rows it was handed and the ids it chose."""

    def made(block):
        call = next(calls)
        assert (call.block, call.layer) == (block, index)
        return call

    codes = made("draft.head.quantize")
    rows = codes.operands[0]
    _same(codes.operands, (rows, weights.head_quant), f"pass {index}, the head's quantisation")
    logits = made("draft.head")
    _same(logits.operands, (codes.results, weights.copies["head"]), f"pass {index}, the head")
    choice = made("draft.token_choice")
    _same(choice.operands, (logits.results, weights.head_ids), f"pass {index}, the token choice")
    return rows, choice.results


def _hold_draft(calls, weights, cache, params, hidden, ids, position, kept, passes, drafts):
    """The calls of the ``passes`` passes of one step, in order: pass 0 on what the step hands over, of its rows the row
    ``kept`` of every sequence to its head; pass ``j`` on the row and the proposal of pass ``j - 1``, at ``position + kept
    + j``; and ``drafts``, the proposals side by side."""
    calls = iter(calls)
    sequences = cache.k.shape[0]
    tokens = hidden.shape[0] // sequences
    made = _hold_pass(calls, weights, cache, params, hidden, ids, position, 0)
    row, proposal = _hold_head(calls, weights, 0)
    assert _is_view(row, made) and tuple(row.shape) == (sequences, made.shape[1]), "the row select copies nothing"
    assert torch.equal(row, made.reshape(sequences, tokens, -1)[:, kept]), f"of pass 0's rows, the row {kept} of every sequence"
    proposals = [proposal]
    for j in range(1, passes):
        made = _hold_pass(calls, weights, cache, params, row, proposals[-1], position + kept + j, j)
        row, proposal = _hold_head(calls, weights, j)
        assert row is made, f"pass {j}: its one row per sequence goes to its head as it is"
        proposals.append(proposal)
    assert next(calls, None) is None, "no call behind the last pass"
    assert drafts.dtype == torch.int32 and tuple(drafts.shape) == (sequences, passes)
    assert all(torch.equal(drafts[:, j], proposals[j]) for j in range(passes)), "one column per pass, in order"


# ---------------------------------------------------------------------- a decode step and a verify step
@pytest.mark.parametrize("order", ORDERS, ids=_order_id)
def test_the_calls_of_a_step_are_the_lists_of_the_file(order):
    """``wiring.step`` on stand-in blocks, for layer orders from one layer of either kind to the published 64: the calls it
    makes -- block and layer, in order -- are ``step_calls`` of the order and the model's ``wiring()``; a layer's calls
    are ``STEP_LAYER`` of its kind; the call site each norm and projection is handed is the model's ``sites()``; and
    every block is called as often as the model's table of calls says."""
    from model_samples.qwen_dense import Geometry, QwenDense, wiring

    kinds = _kinds(order)
    model = QwenDense(Geometry(layer_kinds=kinds))
    run = _step(kinds)
    made = [(call.block, call.layer) for call in run.blocks.calls]
    assert made == list(wiring.step_calls(kinds)) == list(model.wiring())
    for i, kind in enumerate(kinds):
        assert tuple(block for block, layer in made if layer == i) == wiring.STEP_LAYER[kind], f"layer {i} ({kind})"
    outside = [("embedding", -1), ("add_norm_quantize", len(kinds)), ("output_head.quantize", -1), ("output_head", -1), ("token_choice", -1)]
    assert [(block, layer) for block, layer in made if not 0 <= layer < len(kinds)] == outside
    assert tuple(call.operands[-1] if call.block in SITED else "" for call in run.blocks.calls) == model.sites()
    norm_sites = {call.operands[-1].removesuffix(wiring.FIRST) for call in run.blocks.calls if call.block == "add_norm_quantize"}
    assert norm_sites == set(wiring.NORM_SITES) - ({LA, FA} - set(kinds)), "the norm's sites: the kinds of the order, the MLP, the output head"
    counted = collections.Counter(block for block, _ in made)
    assert counted == {block: sum(counts) for block, counts in model.calls().items() if sum(counts)} and len(made) == model.calls_per_step()
    if order == "published":  # three linear-attention layers and one attention layer, sixteen times: 7 and 9 calls a layer
        assert kinds == (LA, LA, LA, FA) * 16 and len(made) == 1 + 48 * 7 + 16 * 9 + 4


@pytest.mark.parametrize("order", ORDERS, ids=_order_id)
def test_every_call_of_a_step_is_handed_what_the_calls_before_it_made(order):
    """The operand flow of ``wiring.step``, for the same layer orders: the embedded rows are the first branch; every layer
    adds the branch of the layer in front into the residual stream, multiplies its normed rows, mixes them -- a
    linear-attention layer on two views of its in-projection's row, the normed rows, the step's slots and its state; an
    attention layer through preparation, core and gate on its state at the step's position -- and writes the next
    branch behind its MLP; the last norm, the head and the token choice follow, and the step returns what they made.
    Nothing is read back and nothing is branched on: the tensors of the run raise for either."""
    kinds = _kinds(order)
    run = _step(kinds)
    made = _hold_step(run.blocks.calls, run.weights, run.states, run.slots, run.position, run.ids)
    assert len(run.returned) == 3 and all(got is want for got, want in zip(run.returned, made)), "the ids, the logits, the final-norm rows"
    assert set(run.applied) <= set(VIEWS), "a step reads row counts and takes views: it stacks nothing"
    if LA in kinds:  # the watch was on while the wiring took the two views of a row
        assert {"__getitem__", "unflatten"} <= set(run.applied)


def test_a_layer_kind_outside_the_two_is_listed_as_an_attention_layer():
    """A layer kind that is neither of the two: ``step_calls`` and the model's ``wiring()`` list its layer with the calls of
    an attention layer, the branch ``layer`` takes for a layer that is not a linear-attention layer."""
    from model_samples.qwen_dense import Geometry, QwenDense, wiring

    kinds = (LA, "another kind", FA)
    listed = wiring.step_calls(kinds)
    assert listed == wiring.step_calls((LA, FA, FA)) == QwenDense(Geometry(layer_kinds=kinds)).wiring()
    assert tuple(block for block, layer in listed if layer == 1) == wiring.STEP_LAYER[FA]


# ---------------------------------------------------------------------- a prompt pass
@pytest.mark.parametrize("order", ORDERS, ids=_order_id)
def test_the_calls_of_a_prompt_pass_are_the_lists_of_the_file(order):
    """``wiring.prompt_pass`` on stand-in blocks, for the same layer orders: the calls it makes -- block and layer, in order
    -- are ``pass_calls`` of the order (the layers of a pass, ``PROMPT_LAYER``) and the ``wiring()`` of the model's
    prompt pass; a linear-attention layer is seven calls, an attention layer five; the call sites are a step's names;
    and every block is called as often as the pass's table of calls says.  The step's own list is what it was."""
    from model_samples.qwen_dense import Geometry, QwenDense, wiring

    kinds = _kinds(order)
    model = QwenDense(Geometry(layer_kinds=kinds))
    passes = model.pass_model()
    run = _pass(kinds)
    made = [(call.block, call.layer) for call in run.blocks.calls]
    assert made == list(wiring.pass_calls(kinds)) == list(passes.wiring())
    assert wiring.step_calls(kinds) == model.wiring() != passes.wiring(), "the step's own list"
    for i, kind in enumerate(kinds):
        assert tuple(block for block, layer in made if layer == i) == wiring.PROMPT_LAYER[kind], f"layer {i} ({kind})"
    assert set(wiring.PROMPT_LAYER) == {LA, FA} and (len(wiring.PROMPT_LAYER[LA]), len(wiring.PROMPT_LAYER[FA])) == (7, 5)
    outside = [("embedding", -1), ("add_norm_quantize", len(kinds)), ("output_head.quantize", -1), ("output_head", -1), ("token_choice", -1)]
    assert [(block, layer) for block, layer in made if not 0 <= layer < len(kinds)] == outside
    assert tuple(call.operands[-1] if call.block in SITED else "" for call in run.blocks.calls) == passes.sites()
    counted = collections.Counter(block for block, _ in made)
    assert counted == {block: sum(counts) for block, counts in passes.calls().items() if sum(counts)} and len(made) == passes.calls_per_pass()
    assert passes.rows(3, 4) == tuple(3 if block.startswith(("output_head", "token_choice")) else 12 for block, _ in made)
    if order == "published":  # three linear-attention layers and one attention layer, sixteen times: 7 and 5 calls a layer
        assert len(made) == 1 + 48 * 7 + 16 * 5 + 4 == 421


@pytest.mark.parametrize("order", ORDERS, ids=_order_id)
def test_every_call_of_a_prompt_pass_is_handed_what_the_calls_before_it_made(order):
    """The operand flow of ``wiring.prompt_pass``, for the same layer orders and for passes of one and of several sequences:
    the embedded rows of all tokens are the first branch; a linear-attention layer multiplies its normed rows, hands
    two views of that row, the normed rows, the slots of the SEQUENCES, its state and the tokens of the pass to one
    block, and multiplies what that made; an attention layer hands its 8-bit rows, both of its weights, its state, the
    pass's position and its tokens to one block, whose result is the layer's branch; the MLP follows as in a step.
    The head is handed the last row of every sequence -- a view of the final-norm rows -- and the pass returns the
    chosen ids, the logits and the final-norm rows of every token.  Nothing is read back and nothing is branched
    on."""
    kinds = _kinds(order)
    for sequences, tokens in ((3, 4), (1, 2), (2, 1)) if order != "published" else ((3, 4),):
        run = _pass(kinds, sequences, tokens)
        made = _hold_prompt(run.blocks.calls, run.weights, run.states, run.slots, run.position, run.ids, tokens)
        assert len(run.returned) == 3 and all(got is want for got, want in zip(run.returned, made)), "the ids, the logits, the final-norm rows"
        assert tuple(run.returned[0].shape) == (sequences,) and tuple(run.returned[2].shape) == (sequences * tokens, 4)
        assert {"__getitem__", "unflatten"} <= set(run.applied) <= set(VIEWS), "a pass reads row counts and takes views: it stacks nothing"


# ---------------------------------------------------------------------- the drafter
def test_the_calls_of_a_draft_pass_are_the_lists_of_the_file():
    """``wiring.draft_pass`` and ``wiring.draft_head`` on stand-in blocks: their calls -- block, call site, order -- are
    ``DRAFT_BODY`` and ``DRAFT_HEAD``, each under the number of the pass (0 where none is handed over); the two lists are
    the drafter's ``wiring()``, ``sites()`` and ``calls()``; and what each call is handed is the flow of one pass."""
    from model_samples.qwen_dense import QwenDenseDrafter, wiring

    def sited(calls):
        return tuple((call.block, call.operands[-1] if call.block in SITED else "") for call in calls)

    weights, cache, params = _drafter_weights(), _cache(2), Handed("the operands of the drafter's attention layer")
    for index in (None, 3):
        number = () if index is None else (index,)
        blocks, hidden, ids = Blocks(), _tensor(6, 4, dtype=torch.bfloat16), _ids(6)
        normed, applied = _run(wiring.draft_pass, blocks, weights, cache, params, hidden, ids, 5, *number)
        assert sited(blocks.calls) == wiring.DRAFT_BODY and set(applied) == {"shape.__get__"}, "a row count is all a pass reads of a tensor"
        assert normed is _hold_pass(iter(blocks.calls), weights, cache, params, hidden, ids, 5, index or 0)
        blocks, rows = Blocks(), _tensor(2, 4, dtype=torch.bfloat16)
        proposal, applied = _run(wiring.draft_head, blocks, weights, rows, *number)
        assert sited(blocks.calls) == wiring.DRAFT_HEAD and applied == ()
        handed, chosen = _hold_head(iter(blocks.calls), weights, index or 0)
        assert handed is rows and proposal is chosen
    one_pass = wiring.DRAFT_BODY + wiring.DRAFT_HEAD
    drafter = QwenDenseDrafter.seeded(_tiny_model(), seed=5)
    assert drafter.wiring() == tuple((block, 0) for block, _ in one_pass) and drafter.sites() == tuple(site for _, site in one_pass)
    assert drafter.calls() == collections.Counter(block for block, _ in one_pass) and drafter.calls_per_pass() == len(one_pass) == 18


def test_every_pass_of_a_draft_step_is_handed_the_pass_before_it():
    """``wiring.draft`` on stand-in blocks, for one to three sequences, one to four rows per sequence, every kept row and
    one to five passes: its calls are the two lists once per pass, under the pass's number; pass 0 reads what the step
    hands over, and of its rows the row ``kept`` of every sequence -- a view -- goes to its head and on to pass 1; pass
    ``j`` reads the row and the proposal of pass ``j - 1`` at ``position + kept + j``; every pass is handed the same
    attention operands and the drafter's cache as a view of its own rows per sequence; and the step returns the
    proposals side by side.  Nothing is read back and nothing is branched on."""
    from model_samples.qwen_dense import wiring

    one_pass = wiring.DRAFT_BODY + wiring.DRAFT_HEAD
    for sequences, tokens, passes in ((1, 1, 1), (1, 4, 5), (2, 3, 4), (3, 2, 2), (2, 1, 3)):
        for kept in range(tokens):
            blocks, weights, cache, params = Blocks(), _drafter_weights(), _cache(sequences), Handed("the operands of the drafter's attention layer")
            hidden, ids, position = _tensor(sequences * tokens, 4, dtype=torch.bfloat16), _ids(sequences * tokens), 4
            drafts, applied = _run(wiring.draft, blocks, weights, cache, params, hidden, ids, position, kept, passes)
            assert [(call.block, call.layer) for call in blocks.calls] == [(block, j) for j in range(passes) for block, _ in one_pass]
            _hold_draft(blocks.calls, weights, cache, params, hidden, ids, position, kept, passes, drafts)
            assert set(applied) == set(ALLOWED) and applied.count("stack") == 1, "row counts, the row select of pass 0 and the one stack of the proposals"
            assert not cache.k.any() and cache.tokens == 1, "the cache handed in keeps its own count"


def test_the_calls_of_a_draft_write_are_the_calls_of_a_draft_pass_up_to_its_cache_write():
    """``wiring.draft_write`` on stand-in blocks, for one and two sequences and one to five rows per sequence: its calls --
    block, call site, order -- are ``DRAFT_WRITE``, which is ``DRAFT_BODY`` from its first call to the one that writes
    the cache, six calls and the drafter's ``write_calls()``; each is handed what ``wiring.draft_pass`` hands the same
    call of pass 0 -- the tokens' embedding, the rows it is handed, the two multiplies and the norm between them, the
    cache as a view of the call's own rows per sequence at the call's position; and it hands nothing back.  A row
    count is all it reads of a tensor."""
    from model_samples.qwen_dense import QwenDenseDrafter, wiring

    def sited(calls):
        return tuple((call.block, call.operands[-1] if call.block in SITED else "") for call in calls)

    written = wiring.DRAFT_BODY.index(("draft.attention.prepare", ""))
    assert wiring.DRAFT_WRITE == wiring.DRAFT_BODY[: written + 1] and len(wiring.DRAFT_WRITE) == 6
    assert wiring.DRAFT_BODY.count(("draft.attention.prepare", "")) == 1, "one call of a pass writes the cache"
    assert QwenDenseDrafter.seeded(_tiny_model(), seed=5).write_calls() == 6
    weights, params = _drafter_weights(), Handed("the operands of the drafter's attention layer")
    for sequences, tokens in ((1, 1), (1, 5), (2, 3)):
        cache, blocks = _cache(sequences), Blocks()
        hidden, ids = _tensor(sequences * tokens, 4, dtype=torch.bfloat16), _ids(sequences * tokens)
        returned, applied = _run(wiring.draft_write, blocks, weights, cache, params, hidden, ids, 5)
        assert returned is None and set(applied) == {"shape.__get__"}
        assert sited(blocks.calls) == wiring.DRAFT_WRITE
        _hold_write(iter(blocks.calls), weights, cache, params, hidden, ids, 5)
        whole = Blocks()
        wiring.draft_pass(whole, weights, cache, params, hidden, ids, 5)
        assert sited(whole.calls)[: written + 1] == sited(blocks.calls), "the calls a pass makes up to its cache write"
        assert not cache.k.any() and cache.tokens == 1, "the cache handed in keeps its own count"


# ---------------------------------------------------------------------- what the stand-ins catch
def test_the_tensors_of_a_run_raise_for_a_read_back_and_a_branch():
    """The class the tensors of these runs are of.  Under the watch a row count, a view and a ``stack`` go through and are
    noted; a value read back to the host, a branch on one, a comparison, an index that is a tensor, an index that is a
    list of host integers or of booleans (a gather: a copy, no view), an operator and a copy raise.  Off the watch -- in
    a stand-in block, in the test -- the same functions run.  And an operand that is handed on raises when it is looked
    into."""
    tensor = torch.arange(6, dtype=torch.float32).reshape(2, 3).as_subclass(Rows)
    goes = {
        "a row count": lambda t: t.shape[0],
        "a slice": lambda t: t[:, 1:],
        "a row by a host integer": lambda t: t[1],
        "unflatten": lambda t: t.unflatten(1, (3, 1)),
        "stack": lambda t: torch.stack([t, t], dim=1),
    }
    raises = {
        "item": lambda t: t[0, 0].item(),
        "tolist": lambda t: t.tolist(),
        "cpu": lambda t: t.cpu(),
        "a truth value": lambda t: bool(t[0, 0]),
        "a branch": lambda t: 1 if t[0, 0] else 0,
        "int": lambda t: int(t[0, 0]),
        "float": lambda t: float(t[0, 0]),
        "an index into a host list": lambda t: [5, 6, 7][t[0, 1].long()],
        "a comparison": lambda t: t == 0,
        "any": lambda t: t.any(),
        "the largest": lambda t: t.argmax(),
        "iteration": lambda t: list(t),
        "an index that is a tensor": lambda t: t[torch.tensor([0])],
        "an index that is a list of rows": lambda t: t[[0, 1]],
        "an index that is a list of columns": lambda t: t[:, [0, 2]],
        "an index that is a list of booleans": lambda t: t[[True, False]],
        "an operator": lambda t: t + 1,
        "a copy": lambda t: t.clone(),
        "another dtype": lambda t: t.to(torch.float64),
    }
    for what, function in goes.items():
        _, applied = _run(function, tensor)
        assert applied and set(applied) <= set(ALLOWED), what
    for what, function in raises.items():
        with pytest.raises(AssertionError, match="^the wiring applied "):
            _run(function, tensor)
        assert not _WATCH["on"], "the watch ends with the run"
        function(tensor)  # off the watch nothing raises
    state = Handed("the state of a layer")
    for what, function in {"an attribute": lambda s: s.tokens, "a truth value": lambda s: bool(s), "a comparison": lambda s: s == 0}.items():
        with pytest.raises(AssertionError, match="^the wiring "):
            function(state)


# ---------------------------------------------------------------------- what stays in the classes
def test_the_models_step_hands_the_wiring_the_views_of_its_state():
    """``QwenDense.step`` on stand-in blocks and a state on the CPU: its calls are the calls of ``wiring.step``, with the
    same flow.  The decode step of a prompt on a state of several tokens is handed the plain slot ids and the token-0
    views of the state, and moves the position; the verify step is handed the state's slot table and its layers, and is
    counted; a state of one token is handed its layers and its slot ids.  Each leaves the final-norm rows and the
    chosen ids on the state by reference.  A count the state does not serve, and a decode step behind a verify step,
    are refused in front of the first call."""
    from model_samples.state import DecodeState

    model = _tiny_model()
    kinds = model.geometry.layer_kinds
    weights, columns = _weights(kinds)

    def step(state, rows, *tokens):
        blocks, ids = Blocks(columns), _ids(rows)
        (next_ids, logits), applied = _run(model.step, blocks, weights, state, ids, *tokens)
        assert set(applied) <= set(VIEWS)
        return blocks.calls, ids, next_ids, logits

    def hold(run, state, layers, slots, position):
        calls, ids, next_ids, logits = run
        assert [(call.block, call.layer) for call in calls] == list(model.wiring())
        chosen, made, normed = _hold_step(calls, weights, layers, slots, position, ids)
        assert next_ids is chosen and logits is made and state.greedy is chosen and state.hidden is normed

    state = DecodeState(kinds, 2, 16, model.state_shapes(), "cpu", tokens=3)
    assert all(first is not whole for first, whole in zip(state.decode_layers, state.layers)), "token 0 of a layer is a view of its own"
    hold(step(state, 2, 1), state, state.decode_layers, state.slot_ids, 0)
    assert (state.position, state.verify_steps) == (1, 0)
    hold(step(state, 6), state, state.layers, state.slots, 1)
    assert (state.position, state.verify_steps) == (1, 1), "the kept count moves the position, not the step"

    refused = Blocks(columns)
    # a decode step behind a verify step; a count that is neither the state's nor one
    for tokens, sentence in ((1, "in front of its first verify step"), (2, "tokens=2")):
        with pytest.raises(ValueError, match=sentence):
            model.step(refused, weights, state, _ids(2 * tokens), tokens)
    assert refused.calls == [] and (state.position, state.verify_steps) == (1, 1)

    plain = DecodeState(kinds, 2, 16, model.state_shapes(), "cpu")
    for position in (0, 1):
        hold(step(plain, 2), plain, plain.layers, plain.slot_ids, position)
        assert (plain.position, plain.verify_steps) == (position + 1, 0)


def test_the_models_prompt_pass_hands_the_wiring_the_layers_of_token_0_and_moves_the_state():
    """``QwenDense.prompt_pass`` on stand-in blocks and a state on the CPU: its calls are the calls of ``wiring.prompt_pass``,
    with the same flow, on the state's layers, the slot ids of the sequences and the position the state stands at.
    Behind the last call it keeps the state's books: the position moved on by the tokens of the pass; the chosen ids
    by reference; and the final-norm row of the last token of every sequence in a buffer of the state's own, written
    by one copy -- the same buffer for every pass.  A state of several tokens per sequence is handed the token-0
    views of its layers, in front of its first verify step.  (The wiring's own functions are held under the watch in
    the tests above; the class reads the shape of the ids and makes that one copy.)"""
    from model_samples.state import DecodeState

    model = _tiny_model()
    kinds = model.geometry.layer_kinds
    weights, columns = _weights(kinds)

    def run(state, tokens):
        blocks, ids = Blocks(columns), _ids(state.sequences * tokens)
        next_ids, logits = model.prompt_pass(blocks, weights, state, ids, tokens)
        return blocks.calls, ids, next_ids, logits

    def hold(made, state, layers, position, tokens):
        calls, ids, next_ids, logits = made
        assert [(call.block, call.layer) for call in calls] == list(model.pass_model().wiring())
        chosen, logit_rows, normed = _hold_prompt(calls, weights, layers, state.slot_ids, position, ids, tokens)
        assert next_ids is chosen and logits is logit_rows and state.greedy is chosen
        last = normed.reshape(state.sequences, tokens, -1)[:, -1]
        assert state.hidden is state.pass_hidden and torch.equal(state.hidden, last) and not _is_view(state.hidden, normed), "one copy, one row per sequence"
        assert (state.position, state.verify_steps) == (position + tokens, 0)

    plain = DecodeState(kinds, 2, 16, model.state_shapes(), "cpu")
    assert plain.pass_hidden is None
    hold(run(plain, 5), plain, plain.layers, 0, 5)
    buffer = plain.pass_hidden
    hold(run(plain, 3), plain, plain.layers, 5, 3)
    assert plain.pass_hidden is buffer and tuple(buffer.shape) == (2, 4), "every pass writes the state's one buffer"
    several = DecodeState(kinds, 2, 16, model.state_shapes(), "cpu", tokens=3)
    hold(run(several, 4), several, several.decode_layers, 0, 4)
    assert all(first is not whole for first, whole in zip(several.decode_layers, several.layers))


def test_the_models_prompt_pass_hands_back_the_final_norm_rows_of_every_row_where_asked():
    """``QwenDense.prompt_pass(every_row=True)`` on stand-in blocks: a third result, the final-norm rows of every row of the
    pass as ``wiring.prompt_pass`` made them -- the tensor itself, no copy and no buffer of the state --, beside the
    two results and the books of a pass that was not asked.  The state's one row per sequence is a copy of the last
    row of every sequence of it, so the rows of a pass stay what they were while the next pass writes the state."""
    from model_samples.state import DecodeState

    model = _tiny_model()
    kinds = model.geometry.layer_kinds
    weights, columns = _weights(kinds)
    state = DecodeState(kinds, 2, 16, model.state_shapes(), "cpu")
    kept = []
    for position, tokens in ((0, 5), (5, 2), (7, 3)):
        blocks, ids = Blocks(columns), _ids(2 * tokens)
        returned = model.prompt_pass(blocks, weights, state, ids, tokens, every_row=True)
        assert len(returned) == 3
        chosen, logit_rows, normed = _hold_prompt(blocks.calls, weights, state.layers, state.slot_ids, position, ids, tokens)
        assert returned[0] is chosen and returned[1] is logit_rows and returned[2] is normed, "the wiring's own three results"
        assert tuple(normed.shape) == (2 * tokens, 4) and state.hidden is state.pass_hidden and not _is_view(state.hidden, normed)
        assert torch.equal(state.hidden, normed.reshape(2, tokens, -1)[:, -1]) and state.position == position + tokens
        kept.append((normed, normed.clone()))
    assert all(torch.equal(rows, copy) for rows, copy in kept), "a later pass wrote the state's buffer, not the rows of an earlier one"
    blocks = Blocks(columns)
    assert len(model.prompt_pass(blocks, weights, state, _ids(4), 2)) == 2, "two results where the rows are not asked for"


def test_the_drafters_write_refuses_in_front_of_the_first_call_and_calls_the_wiring():
    """``QwenDenseDrafter.write`` on stand-in blocks: its calls are the six of ``wiring.draft_write``, with the same flow and
    the attention operands of the drafter's widths and the load's two norm weights; it hands nothing back.  What it
    cannot take is refused in front of the first call, in the sentences of ``body``: rows that are not a whole number
    per sequence, ids that are not one per row, a call that would write past the cache, a load without its copies.
    A pool of pages is taken at the rows of a part, which its tables hold no rows for: the call hands its last block
    the pool at that count (``for_write``), where a pass at the same rows is refused by the cache."""
    from model_samples.qwen_dense import QwenDenseDrafter
    from model_samples.state import PagedKvCache

    drafter = QwenDenseDrafter.seeded(_tiny_model(), seed=5)
    g = drafter.geometry
    weights, cache = _drafter_weights(), _cache(2, capacity=16)
    hidden, ids = _tensor(6, 4, dtype=torch.bfloat16), _ids(6)
    blocks = Blocks()
    returned, _ = _run(drafter.write, blocks, weights, cache, hidden, ids, 4)
    assert returned is None and len(blocks.calls) == drafter.write_calls() == 6
    params = blocks.calls[-1].operands[3]
    assert (params.heads, params.kv_heads, params.head_dim, params.rotary_dim, params.rope_theta) == (
        g.attn_heads,
        g.attn_kv_heads,
        g.attn_head_dim,
        g.rotary_dim,
        g.rope_theta,
    )
    assert params.q_norm is weights.q_norm and params.k_norm is weights.k_norm
    _hold_write(iter(blocks.calls), weights, cache, params, hidden, ids, 4)

    refused = Blocks()
    writes = {
        "rows": ((hidden[:5], ids[:5], 4), "rows per sequence"),
        "ids": ((hidden, ids[:5], 4), "one id per row"),
        "a position in front of the cache": ((hidden, ids, -1), "this pass writes"),
        "a position behind the cache": ((hidden, ids, 14), "this pass writes"),
    }
    for what, (arguments, sentence) in writes.items():
        with pytest.raises(ValueError, match=sentence):
            drafter.write(refused, weights, cache, *arguments)
        assert refused.calls == [], what
    without = SimpleNamespace(**{**vars(weights), "copies": None})
    with pytest.raises(ValueError, match="copies=True") as error:
        drafter.write(refused, without, cache, hidden, ids, 4)
    with pytest.raises(ValueError, match="copies=True") as of_body:
        drafter.body(refused, without, cache, hidden, ids, 4)
    assert str(error.value) == str(of_body.value) and refused.calls == [], "a load without its copies: the body's sentence, and no block ran"
    # a pool of pages has the tables of a step's two row counts.  The call writes through the accessors of the cache and takes
    # the pool at the rows of a part without them: the same six calls, the last handed that pool at 3 positions per
    # sequence.  A pass, whose blocks may read the tables, is refused at those rows by the cache, in front of its first call
    pool = drafter.state(2, 16, "cpu", tokens=4, page=8)
    assert isinstance(pool, PagedKvCache)
    paged = Blocks()
    returned, _ = _run(drafter.write, paged, weights, pool, hidden, ids, 4)
    assert returned is None and [call.block for call in paged.calls] == [call.block for call in blocks.calls]
    view = paged.calls[-1].operands[1]
    assert isinstance(view, PagedKvCache) and view is not pool and (view.pool is pool.pool, view.table is pool.table) == (True, True)
    assert (view.tokens, view.tabled, pool.tokens, pool.tabled) == (3, False, 4, True)
    with pytest.raises(ValueError, match="of passes of 4 tokens per sequence and of 1; a pass of 3 was handed it"):
        drafter.body(refused, weights, pool, hidden, ids, 4)
    assert refused.calls == []


def test_the_drafters_passes_refuse_in_front_of_the_first_call_and_call_the_wiring():
    """``QwenDenseDrafter.draft``, ``body`` and ``propose`` on stand-in blocks: their calls are the calls of ``wiring.draft``,
    ``wiring.draft_pass`` and ``wiring.draft_head``, with the same flow, and the attention operands they hand over are
    built from the drafter's geometry and the two norm weights of the load -- one object for the passes of a step.
    What a pass or a step cannot take is refused in front of the first call: a refused step ran no block, and a load
    without its copies is the same sentence from all three.  A later pass of a step is handed the pass before it as it
    is: the step is checked once, in front of its first call."""
    from model_samples.qwen_dense import QwenDenseDrafter

    drafter = QwenDenseDrafter.seeded(_tiny_model(), seed=5)
    g = drafter.geometry
    weights, cache = _drafter_weights(), _cache(2, capacity=16)
    hidden, ids, rows = _tensor(6, 4, dtype=torch.bfloat16), _ids(6), _tensor(2, 4, dtype=torch.bfloat16)

    def attention_operands(calls):
        """The attention operands the passes of ``calls`` were handed: one object, of the drafter's widths and the load's norms."""
        handed = [call.operands[3] for call in calls if call.block == "draft.attention.prepare"]
        assert all(params is handed[0] for params in handed), "one set of attention operands for the passes of a step"
        params = handed[0]
        widths = (params.heads, params.kv_heads, params.head_dim, params.rotary_dim, params.rope_theta)
        assert widths == (g.attn_heads, g.attn_kv_heads, g.attn_head_dim, g.rotary_dim, g.rope_theta)
        assert params.q_norm is weights.q_norm and params.k_norm is weights.k_norm
        return params

    blocks = Blocks()
    drafts, _ = _run(drafter.draft, blocks, weights, cache, hidden, ids, 4, 1, 4)
    assert len(blocks.calls) == 4 * drafter.calls_per_pass()
    _hold_draft(blocks.calls, weights, cache, attention_operands(blocks.calls), hidden, ids, 4, 1, 4, drafts)

    blocks = Blocks()
    normed, _ = _run(drafter.body, blocks, weights, cache, hidden, ids, 4, 2)
    assert len(blocks.calls) == 15 and normed is _hold_pass(iter(blocks.calls), weights, cache, attention_operands(blocks.calls), hidden, ids, 4, 2)
    blocks = Blocks()
    proposal, _ = _run(drafter.propose, blocks, weights, rows, 2)
    handed, chosen = _hold_head(iter(blocks.calls), weights, 2)
    assert len(blocks.calls) == 3 and handed is rows and proposal is chosen

    # what is refused, each in front of the first call
    refused = Blocks()
    steps = {  # the step's arguments and a token of the sentence
        "a kept row behind the last": ((hidden, ids, 4, 3, 4), "kept=3"),
        "a kept row in front of the first": ((hidden, ids, 4, -1, 4), "kept=-1"),
        "a kept count that is no whole number": ((hidden, ids, 4, True, 4), "kept=True"),
        "no pass": ((hidden, ids, 4, 1, 0), "passes=0"),
        "later passes behind the cache": ((hidden, ids, 12, 1, 4), "the passes of this step write"),
        "rows that are not a whole number per sequence": ((hidden[:5], ids[:5], 4, 1, 4), "rows per sequence"),
        "ids that are not one per row": ((hidden, ids[:5], 4, 1, 4), "one id per row"),
        "a first pass behind the cache": ((hidden, ids, 14, 1, 1), "this pass writes"),
    }
    for what, (arguments, sentence) in steps.items():
        with pytest.raises(ValueError, match=sentence):
            drafter.draft(refused, weights, cache, *arguments)
        assert refused.calls == [], what
    bodies = {
        "rows": ((hidden[:5], ids[:5], 4), "rows per sequence"),
        "ids": ((hidden, ids[:5], 4), "one id per row"),
        "a position behind the cache": ((hidden, ids, 14), "this pass writes"),
    }
    for what, (arguments, sentence) in bodies.items():
        with pytest.raises(ValueError, match=sentence):
            drafter.body(refused, weights, cache, *arguments)
        assert refused.calls == [], what
    without = SimpleNamespace(**{**vars(weights), "copies": None})
    sentences = set()
    for refuse in (
        lambda: drafter.draft(refused, without, cache, hidden, ids, 4, 1, 4),
        lambda: drafter.body(refused, without, cache, hidden, ids, 4),
        lambda: drafter.propose(refused, without, rows),
    ):
        with pytest.raises(ValueError, match="copies=True") as error:
            refuse()
        sentences.add(str(error.value))
    assert len(sentences) == 1 and refused.calls == [], "a load without its copies: one sentence, and no block ran"

    # a later pass is not checked a second time: three ids for two sequences are handed on as the token choice made them
    blocks = Blocks(ids=3)
    drafts, _ = _run(drafter.draft, blocks, weights, cache, hidden, ids, 4, 1, 4)
    assert [(call.block, call.layer) for call in blocks.calls] == [(block, j) for j in range(4) for block, _ in drafter.wiring()]
    chosen = [call.results for call in blocks.calls if call.block == "draft.token_choice"]
    embedded = [call.operands[0] for call in blocks.calls if call.block == "draft.embedding"]
    assert embedded[0] is ids and all(embedded[j] is chosen[j - 1] for j in range(1, 4)) and tuple(drafts.shape) == (3, 4)


def test_the_call_sites_and_the_pass_lists_have_one_definition():
    """One definition: the four call-site constants ``model`` holds and the two pass lists ``drafter`` holds are the wiring
    file's own objects, and the sites of the two projections are the ones a stored weight is looked up by."""
    from model_samples.qwen_dense import drafter, model, wiring

    assert model.NORM_SITES is wiring.NORM_SITES and model.FIRST is wiring.FIRST
    assert model.IN_PROJECTION_SITES is wiring.IN_PROJECTION_SITES and model.OUT_PROJECTION_SITES is wiring.OUT_PROJECTION_SITES
    assert model.WEIGHT_SITES == {"projection.fp8.in": wiring.IN_PROJECTION_SITES, "projection.fp8.out": wiring.OUT_PROJECTION_SITES}
    assert drafter.BODY is wiring.DRAFT_BODY and drafter.HEAD is wiring.DRAFT_HEAD
    assert set(wiring.STEP_LAYER) == set(wiring.IN_PROJECTION_SITES) == set(wiring.OUT_PROJECTION_SITES) == {LA, FA}
