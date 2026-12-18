# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``GatedAttentionBlockFwd.stage_views``: the stage outputs of a call as named views of the caller's workspace.

The accessor is judged through the public surface only: the views it returns, the workspace, the operands of the call and the pools.
One step is not: a COLD call empties the package's item-size memo around the call, which is what the first call of a process finds.

* Host cells (declared blocks, any device): the declarations whose stages are not handed out decline by name; the argument rows are
  typed, a byte buffer BORROWED at an odd address among them (storage offset 0; judged by its address, which is all the cell
  inspects); on the paged serving forms -- EXTEND and DECODE, bf16 / f16 and the FP8-projection + bf16-attention mode -- the key
  set, the shapes, dtypes and strides, and ALIASING: every view lies in the workspace, a write through one view changes exactly that
  view's bytes of the workspace, reads back through a second call of the accessor and shows through no other key; the byte the views
  end at is the size row's boundary, and a second buffer gets its own views; a cold call makes no tensor, on any device.
* Device cells, on a compiled block of each form (bf16 and the mode, on every served part; 16-bit CONTENTS are judged on bf16, the f16
  form by its layout in the host cells): the accessor, called cold, neither synchronises nor allocates; the same form and aliasing
  pins on the block's own workspace; then what the views hold behind a call --

  - ``"q"`` and ``"gate"``: the projection of the call's own tokens, recomputed in torch from the operands (the oracles' arithmetic), the
    Q band normed and rotated -- cos > 0.999, the suite's bar for a stage against its reference;
  - ``"k"`` and ``"v"``: BITWISE the pool rows the call wrote through at ``slot_mapping``;
  - ``"gated"``: its out projection, recomputed in torch, is the call's ``out`` (cos > 0.999); under the mode ``"gated_quantized"`` is
    BITWISE the e4m3 cast of ``"gated"`` at ``scale_o`` and ITS dequantized out projection is ``out``;
  - a second call on the same workspace: the views taken before the first call show the second call's values.

The declarations and the serving state are the serving suites' own (``test_block_serving_extend.py`` / ``test_block_serving_decode.py``:
their harness, their packings, their bars), so the cells run the forms those suites validate -- declared without a fusion of the
projection or the gate, the chain the accessor serves, so every served part runs the same declaration.
"""

import os
import sys
from unittest import mock

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from cudnn.frost.buffers import cutedsl_requirement_error

pytestmark = pytest.mark.L0

# Below FROST's CuTe DSL floor the block's stages cannot import their kernels: the module skips as a whole there (the sibling block
# modules' convention).
requirement_error = cutedsl_requirement_error("the gated attention block's stage-view tests")
if requirement_error:
    pytest.skip(requirement_error, allow_module_level=True)

requires_dense_part = pytest.mark.requires_dense_part  # the registered marker (conftest.py): every served part of DENSE_SERVING_CCS

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from cudnn.gated_attention_block import api as _api  # noqa: E402  (the item-size memo a cold call finds empty)
from gated_block_reference import dequant_e4m3, qk_norm_rope_reference, quant_e4m3  # noqa: E402
from test_block_serving_decode import _LENS, _case, _make_block as _declare_decode, _mode_declaration  # noqa: E402
from test_block_serving_extend import (  # noqa: E402
    _DEV,
    _MATRIX_PACKING,
    _SECOND_PACKING,
    _SMALL_D256,
    _bits,
    _declare_dense_sparse_paged,
    _declare_extend,
    _harness,
    _make_block as _declare_dense,
    _make_packed_block,
    _PACKED_LENS,
    _rows_at,
    requires_fp8_proj_bf16_attention_part,
)

_BF16_KEYS = ("q", "gate", "k", "v", "gated")
_MODE_KEYS = _BF16_KEYS + ("gated_quantized",)
# The device cells' forms: the 16-bit chain and the mode.
_FORMS = [
    pytest.param("bf16", id="bf16"),
    pytest.param("mode", id="fp8_proj_bf16_attention", marks=requires_fp8_proj_bf16_attention_part),
]
# The DECODE suite's compiled case declares both fusions unless told otherwise; the views are stated without them.
_UNFUSED = dict(fuse_norm_rope=False, fuse_gate=False)
# The served forms as DECLARED blocks, with whether the form is the mode (the host cells' "declare, mode" rows).
_SERVED_FORMS = [
    pytest.param(lambda: _declare_extend(4, 512, max_kv_len=512)[0], False, id="extend_bf16"),
    pytest.param(lambda: _declare_extend(4, 512, max_kv_len=512, dtype=torch.float16)[0], False, id="extend_f16"),
    pytest.param(lambda: _declare_extend(4, 512, max_kv_len=512, quant=True)[0], True, id="extend_fp8_proj_bf16_attention"),
    pytest.param(lambda: _declare_decode(6, 4, 2)[0], False, id="decode_bf16"),
    pytest.param(lambda: _mode_declaration(6, 4, 2), True, id="decode_fp8_proj_bf16_attention"),
]


def _cos(a, b):
    return torch.nn.functional.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item()


def _raw(x):
    """The bit patterns of a tensor or view (uint8 for e4m3, int16 for the 16-bit dtypes): fills, row selections and bitwise comparisons
    run on integers, whatever the dtype of the stage."""
    return x.view(torch.uint8 if x.element_size() == 1 else torch.int16)


# ---------------------------------------------------------------------------
# Host cells: declared blocks, any device
# ---------------------------------------------------------------------------


@pytest.mark.host_only_test
@pytest.mark.parametrize(
    "declare, knob",
    [
        pytest.param(lambda: _declare_dense(_SMALL_D256, 2, 256)[0], "kv_source", id="dense_self"),
        pytest.param(lambda: _make_packed_block(_SMALL_D256, _PACKED_LENS)[0], "kv_source", id="packed_self"),
        pytest.param(lambda: _declare_dense(_SMALL_D256, 2, 256, paged_kv_page_size=16)[0], "kv_source", id="dense_self_write_through"),
        pytest.param(_declare_dense_sparse_paged, "QsaSpec", id="sparse_paged"),
        pytest.param(lambda: _declare_extend(4, 512, max_kv_len=512, inplace_qkv=False)[0], "inplace_qkv", id="extend_out_of_place"),
        pytest.param(lambda: _declare_decode(6, 4, 2, inplace_qkv=False)[0], "inplace_qkv", id="decode_out_of_place"),
        pytest.param(lambda: _declare_extend(4, 512, max_kv_len=512, fuse_norm_rope=True)[0], "fuse_norm_rope", id="extend_fused_projection"),
        pytest.param(lambda: _declare_extend(4, 512, max_kv_len=512, fuse_gate=True)[0], "fuse_gate", id="extend_fused_gate"),
        # 8 token rows: a row count at which the block lowers the fork to the unfused chain -- the decline reads the declaration
        pytest.param(lambda: _declare_decode(6, 4, 2, fuse_norm_rope=True)[0], "fuse_norm_rope", id="decode_fused_projection"),
        pytest.param(lambda: _declare_decode(6, 4, 2, fuse_gate=True)[0], "fuse_gate", id="decode_fused_gate"),
    ],
)
def test_a_declaration_whose_stages_are_not_handed_out_declines_by_name(declare, knob):
    """Every declaration the accessor does not serve is a typed ``NotImplementedError`` that names the knob which decides it -- never
    an empty dict, never views of buffers the call did not write -- and it is raised whatever the workspace argument is."""
    blk = declare()
    for workspace in (torch.zeros(16, dtype=torch.uint8, device=_DEV), None):
        with pytest.raises(NotImplementedError, match=knob):
            blk.stage_views(workspace)


@pytest.mark.parametrize("declare", [lambda: _declare_extend(4, 512, max_kv_len=512)[0], lambda: _declare_decode(6, 4, 2)[0]], ids=["extend", "decode"])
def test_the_workspace_argument_rows_are_typed(declare):
    """On a served declaration a workspace that is not a 1-D contiguous uint8 tensor on the block's device, or starts at a byte the
    activation dtype cannot be viewed at, is a ``ValueError`` naming the argument; nothing is returned for it.  Every row is shown on a
    buffer large enough for the views (the size row has its own pin, at its boundary), beside the two controls that are served."""
    blk = declare()
    big = torch.zeros(1 << 24, dtype=torch.uint8, device=_DEV)
    assert blk.stage_views(big) and blk.stage_views(big[2:])  # the controls: the buffer, and a slice of it at an even byte
    rows = {
        "another dtype": big.view(torch.int8),
        "every second byte (not contiguous)": big[::2],
        "two dimensions, [N, 2]": big.view(-1, 2),
        "two dimensions, [N, 1]": big.view(-1, 1),
        "two dimensions, [1, N]": big.view(1, -1),
        "an odd first byte": big[1:],
        "a list": [0] * 64,
        "None": None,
    }
    if _DEV == "cuda":
        rows["a host buffer for a device block"] = torch.zeros(1 << 24, dtype=torch.uint8)
    for what, workspace in rows.items():
        with pytest.raises(ValueError, match="workspace"):
            blk.stage_views(workspace)
            pytest.fail(f"stage_views served a workspace that is {what}")


def _extent(view):
    """The first byte of ``view`` and the byte behind its last element, as addresses."""
    first = view.data_ptr()
    return first, first + (sum((n - 1) * s for n, s in zip(view.shape, view.stride())) + 1) * view.element_size()


def _borrowed(n):
    """Two 1-D contiguous uint8 tensors of ``n`` bytes on ``_DEV`` that BORROW the bytes of one owner, from its byte 1 and from its
    byte 2 on (host: ``torch.frombuffer``; device: the CUDA array interface).  Each one's storage starts at its own first byte, so its
    ``storage_offset()`` is 0 wherever it lies, and one of the two lies at an odd address.  Returns ``(odd, even, owner)``; the owner
    keeps the bytes alive."""
    if _DEV == "cuda":
        owner = torch.zeros(n + 2, dtype=torch.uint8, device=_DEV)
        at = lambda first: dict(shape=(n,), typestr="|u1", data=(owner.data_ptr() + first, False), version=2)  # noqa: E731
        made = [torch.as_tensor(type("_Bytes", (), {"__cuda_array_interface__": at(first)})(), device=_DEV) for first in (1, 2)]
    else:
        owner = bytearray(n + 2)
        made = [torch.frombuffer(owner, dtype=torch.uint8, count=n, offset=first) for first in (1, 2)]
    odd, even = sorted(made, key=lambda buf: buf.data_ptr() % 2, reverse=True)
    return odd, even, owner


@pytest.mark.parametrize("declare", [lambda: _declare_extend(4, 512, max_kv_len=512)[0], lambda: _declare_decode(6, 4, 2)[0]], ids=["extend", "decode"])
def test_a_borrowed_workspace_is_judged_by_its_address(declare):
    """The 16-bit views need an even ADDRESS, and a byte buffer that borrows its memory is contiguous at storage offset 0 wherever that
    memory lies: borrowed at an odd address it is the typed ``ValueError`` naming the argument; borrowed one byte further it is served,
    every view at a multiple of its item size inside the buffer.  The storage-offset row stays beside the address row: the odd buffer
    from its byte 1 on lies at an even address but at an odd byte of its storage, where torch cannot retype it -- typed as well.
    Only addresses are inspected: no byte of a borrowed buffer is read or written."""
    blk = declare()
    size = blk.act_dtype.itemsize
    odd, even, owner = _borrowed(1 << 24)  # large enough for the views: the row under test is the one that raises
    for buf in (odd, even):
        assert buf.dim() == 1 and buf.dtype == torch.uint8 and buf.is_contiguous() and buf.storage_offset() == 0 and buf.device == blk.device
    assert odd.data_ptr() % size and not even.data_ptr() % size and not odd[1:].data_ptr() % size
    lo = even.data_ptr()
    at = {key: (_extent(view)[0] - lo, _extent(view)[1] - lo, view.data_ptr() % view.element_size()) for key, view in blk.stage_views(even).items()}
    inside = all(0 <= first and last <= even.numel() and not rest for first, last, rest in at.values())
    assert at and inside, f"the views of the buffer borrowed at an even address, as (first byte, end, address modulo the item size): {at}"
    rows = {"borrowed at an odd address (storage offset 0)": odd, "at an even address but an odd byte of its storage": odd[1:]}
    for what, workspace in rows.items():
        with pytest.raises(ValueError, match="workspace"):
            blk.stage_views(workspace)
            pytest.fail(f"stage_views served a workspace that is {what}")
    del owner


def _assert_form_and_aliasing(blk, ws, views, mode):
    """The key set, shapes, dtypes and strides of ``views`` for ``blk``; every view ALIASES ``ws`` -- it lies inside the buffer and a
    write through it changes exactly its bytes there, so no key is a copy; the write reads back through a second call of the accessor and
    shows through no other key, so no two keys share a byte.  Leaves ``ws`` zeroed."""
    g, t, act = blk.geom, blk.batch * blk.seq_len, blk.act_dtype
    assert tuple(views) == (_MODE_KEYS if mode else _BF16_KEYS)
    wide, narrow = (t, g.h_q, g.d_head), (t, g.h_kv, g.d_head)
    band, rows = (g.n_qkvg, g.d_head, 1), (g.h_q * g.d_head, g.d_head, 1)  # a column band of the slab (its token stride); a contiguous slot
    want = {"q": (wide, act, band), "gate": (wide, act, band), "k": (narrow, act, band), "v": (narrow, act, band), "gated": (wide, act, rows)}
    if mode:
        want["gated_quantized"] = (wide, torch.float8_e4m3fn, rows)
    assert {key: (tuple(view.shape), view.dtype, tuple(view.stride())) for key, view in views.items()} == want
    lo, hi = ws.data_ptr(), ws.data_ptr() + ws.numel()
    ws.zero_()
    for key, view in views.items():
        (first, last), size = _extent(view), view.numel() * view.element_size()
        ones = 255 if view.element_size() == 1 else -1  # every bit of the view set
        _raw(view).fill_(ones)
        written = int(torch.count_nonzero(ws))
        assert lo <= first and last <= hi and written == size, (
            f"{key!r} does not alias the workspace: it spans bytes [{first - lo}, {last - lo}) of the {ws.numel()}-byte buffer and a write "
            f"through it changed {written} bytes there (its own {size} expected)"
        )
        wrong = []
        for other, twin in blk.stage_views(ws).items():
            read = _raw(twin)
            if not (bool((read == ones).all()) if other == key else not bool(torch.count_nonzero(read))):
                wrong.append(other)
        assert not wrong, f"a write through {key!r} reads back wrong through {wrong}: two keys share bytes, or a second call hands out another buffer"
        ws.zero_()


@pytest.mark.host_only_test
@pytest.mark.parametrize("declare, mode", _SERVED_FORMS)
def test_the_views_of_a_declared_block_alias_the_workspace(declare, mode):
    """The layout is a fact of the declaration: on a DECLARED block of each served form the accessor hands out the form's keys --
    ``"gated_quantized"`` under ``QuantSpec.bf16_attention`` and on no 16-bit declaration (absent, not ``None``) -- as views of the
    caller's buffer, disjoint from one another.  The byte the views end at is the size row's boundary: a SECOND buffer of exactly that
    many bytes is served with views of its own (nothing of the first buffer is handed out again, or written), and one byte less is
    the typed ``ValueError``."""
    blk = declare()
    ws = torch.zeros(1 << 24, dtype=torch.uint8, device=_DEV)  # a declared block states no workspace size: any buffer past the views' end
    views = blk.stage_views(ws)
    _assert_form_and_aliasing(blk, ws, views, mode)
    need = max(_extent(view)[1] for view in views.values()) - ws.data_ptr()
    exact = torch.zeros(need, dtype=torch.uint8, device=_DEV)
    _assert_form_and_aliasing(blk, exact, blk.stage_views(exact), mode)
    assert not torch.count_nonzero(ws), "a write through the second buffer's views landed in the first buffer"
    with pytest.raises(ValueError, match="workspace"):
        blk.stage_views(exact[: need - 1])


class _TensorsMade(TorchDispatchMode):
    """Every tensor the torch operations run under this mode return, with the operation's name."""

    def __init__(self):
        super().__init__()
        self.made = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        self.made += [(str(func), x) for x in (out if isinstance(out, (tuple, list)) else (out,)) if isinstance(x, torch.Tensor)]
        return out


def _cold_views(blk, ws):
    """``blk.stage_views(ws)`` as the FIRST call of a process finds the package: its item-size memo empty (emptied around the call and
    put back behind it).  Returns the views and, as ``"<operation> -> <dtype> on <device>"``, every tensor an operation of the call
    returned that does not live in ``ws``'s storage: an allocation, on whatever device."""
    home = ws.untyped_storage().data_ptr()
    with mock.patch.dict(_api._ITEMSIZE, clear=True), _TensorsMade() as ops:
        views = blk.stage_views(ws)
    return views, [f"{name} -> {x.dtype} on {x.device}" for name, x in ops.made if x.untyped_storage().data_ptr() != home]


@pytest.mark.host_only_test
@pytest.mark.parametrize("declare, mode", _SERVED_FORMS)
def test_a_cold_first_call_makes_no_tensor(declare, mode):
    """The accessor allocates nothing on its FIRST call either, on any device: with the package's item-size memo empty -- what a
    declared block finds when nothing ran before it -- every torch operation of the call returns a view of the caller's buffer.  (A
    scratch tensor made to ask a dtype for its item size would land on the default device, which a caller may have set to the GPU.)"""
    blk = declare()
    ws = torch.zeros(1 << 24, dtype=torch.uint8, device=_DEV)
    views, strays = _cold_views(blk, ws)
    assert tuple(views) == (_MODE_KEYS if mode else _BF16_KEYS)
    assert not strays, f"a cold stage_views call made tensors that are not views of the workspace: {strays}"


# ---------------------------------------------------------------------------
# Device cells: the views of a compiled block, before and behind its calls
# ---------------------------------------------------------------------------


def _views_without_a_sync_or_an_allocation(blk, ws):
    """``blk.stage_views(ws)`` on the device, under the accessor's own promise: the call does not synchronise with the device (sync
    debug mode ``error`` around it) and allocates nothing there (the allocator's count of allocations is the same behind it) -- nor
    on any other device: the call is a COLD one, and no operation of it returns a tensor outside the workspace (:func:`_cold_views`)."""
    before = torch.cuda.memory_stats()["allocation.all.allocated"]
    mode = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        views, strays = _cold_views(blk, ws)
    finally:
        torch.cuda.set_sync_debug_mode(mode)
    made = torch.cuda.memory_stats()["allocation.all.allocated"] - before
    assert made == 0, f"stage_views made {made} device allocation(s): its views are not views only"
    assert not strays, f"a cold stage_views call made tensors that are not views of the workspace: {strays}"
    return views


def _assert_views_hold_the_call(views, *, geom, h, w_qkvg, w_q_norm, cos, sin, w_o, out, slot, k_cache, v_cache, page, rows, scales, label):
    """What the views hold behind ONE call, from its operands alone (the module docstring's list); every key that is off is named in
    the one failure.  ``h`` / ``cos`` / ``sin`` / ``out`` are the call's ``[T, .]`` token rows, ``slot`` its ``[T]`` slot mapping,
    ``rows`` the ``[T]`` mask of the rows attention served (a padded entry's rows are not judged), ``scales`` the mode's static scales
    (``None`` on a 16-bit form)."""
    hq, d, act = geom.h_q, geom.d_head, views["gated"].dtype
    if scales is None:
        h_f, w_f, w_o_f = h.float(), w_qkvg.float(), w_o.float()
    else:
        h_f, w_f, w_o_f = dequant_e4m3(h, 1.0 / scales["s_h"]), dequant_e4m3(w_qkvg, 1.0 / scales["s_wq"]), dequant_e4m3(w_o, 1.0 / scales["s_wo"])
    proj = (h_f @ w_f.t()).to(act)  # stage (1) as the oracles compute it: Q | GATE | K | V columns, one rounding
    q_ref, _ = qk_norm_rope_reference(proj[:, : hq * d].reshape(1, -1, hq, d), w_q_norm, cos[None], sin[None], geom.rope_dim, geom.qk_norm_eps)
    gate_ref = proj[:, hq * d : 2 * hq * d].reshape(-1, hq, d)
    c_q, c_g = _cos(views["q"][rows], q_ref[0][rows]), _cos(views["gate"][rows], gate_ref[rows])
    live = slot >= 0
    k_same = torch.equal(_bits(_rows_at(k_cache, slot, page)), _bits(views["k"][live]))
    v_same = torch.equal(_bits(_rows_at(v_cache, slot, page)), _bits(views["v"][live]))
    n = int(rows.sum())
    cast_same = None
    if scales is None:
        out_ref = views["gated"][rows].float().reshape(n, hq * d) @ w_o_f.t()
    else:
        cast_same = torch.equal(_raw(views["gated_quantized"])[rows], _raw(quant_e4m3(views["gated"][rows], scales["scale_o"])))
        out_ref = dequant_e4m3(views["gated_quantized"], 1.0 / scales["scale_o"])[rows].reshape(n, hq * d) @ w_o_f.t()
    c_o = _cos(out[rows], out_ref)
    print(
        f"{label}: q cos {c_q:.6f}, gate cos {c_g:.6f}, K pool rows bitwise {k_same}, V pool rows bitwise {v_same}, "
        f"gated_quantized bitwise the cast {cast_same}, out from the out projection's input cos {c_o:.6f} ({n} rows)"
    )
    stage = '"gated"' if scales is None else '"gated_quantized"'
    off = [
        what
        for what, holds in (
            (f'"q" is not the normed and rotated Q of the call (cos {c_q:.6f})', c_q > 0.999),
            (f'"gate" is not the GATE band of the call (cos {c_g:.6f})', c_g > 0.999),
            ('"k" is not the K rows the call wrote through to the pool', k_same),
            ('"v" is not the V rows the call wrote through to the pool', v_same),
            ('"gated_quantized" is not the e4m3 cast of "gated" at scale_o', cast_same is not False),
            (f"the out projection of {stage} is not the call's out (cos {c_o:.6f})", c_o > 0.999),
        )
        if not holds
    ]
    assert not off, f"{label}: " + "; ".join(off)


def _assert_every_view_moved(views, first, rows, label):
    """The second call really ran other values through every stage: no view still equals its snapshot ``first`` of the first call on
    ``rows`` (without this the second call's pins could hold on the first call's bytes)."""
    still = [key for key, view in views.items() if torch.equal(_raw(view)[rows], first[key])]
    assert not still, f"{label}: {still} still show the first call behind the second"


def _extend_call(hz, rec):
    """The operands of the EXTEND step ``rec`` the harness just ran, as :func:`_assert_views_hold_the_call` takes them."""
    w = hz.inp
    return dict(
        geom=hz.ref_geom,
        h=w["h"],
        w_qkvg=w["w_qkvg"],
        w_q_norm=w["w_q_norm"],
        cos=w["cos"],
        sin=w["sin"],
        w_o=w["w_o"],
        out=rec["out"],
        slot=hz.slot,
        k_cache=hz.k_cache,
        v_cache=hz.v_cache,
        page=hz.page,
        rows=torch.arange(hz.t_max, device="cuda") < rec["t_live"],
        scales=hz.scales,
    )


@requires_dense_part
@pytest.mark.parametrize("form", _FORMS)
def test_extend_stage_views_alias_the_workspace_and_hold_the_stages_of_each_pass(form):
    """The EXTEND form (a prompt pass): the views of a compiled block -- taken without a sync or an allocation; form and aliasing on the
    block's own workspace -- then two passes on that workspace, the second the next chunk of the same sequences: the views taken BEFORE
    the first pass hold the stages of each pass behind it, within the suite's own bars on ``out`` and the pools (the harness's ``check``)."""
    hz = _harness(4, 512, max_kv_len=512, page=16, layout="hnd", seed=12, **(dict(quant=True) if form == "mode" else {}))
    ws = hz.ws[: hz.blk.get_workspace_size()]  # the size the block reports holds every view
    views = _views_without_a_sync_or_an_allocation(hz.blk, ws)
    _assert_form_and_aliasing(hz.blk, ws, views, form == "mode")
    rec = hz.step(_MATRIX_PACKING["q_lens"], prefix_lens=_MATRIX_PACKING["prefix_lens"], prefill="reference")
    hz.check(rec, label="stage views, pass 1")
    _assert_views_hold_the_call(views, label="EXTEND pass 1", **_extend_call(hz, rec))
    rows = torch.arange(hz.t_max, device="cuda") < min(rec["t_live"], sum(_SECOND_PACKING["q_lens"]))
    first = {key: _raw(view)[rows].clone() for key, view in views.items()}
    rec2 = hz.step(_SECOND_PACKING["q_lens"], prefill="keep")
    hz.check(rec2, label="stage views, pass 2")
    _assert_views_hold_the_call(views, label="EXTEND pass 2", **_extend_call(hz, rec2))
    _assert_every_view_moved(views, first, rows, "EXTEND pass 2")


def _decode_call(case, h, out):
    """The operands of a DECODE step of ``case`` on the token inputs ``h`` (the case's own RoPE rows, slots and pools)."""
    t = case.blk.batch * case.blk.seq_len
    return dict(
        geom=case.ref_geom,
        h=h.reshape(t, -1),
        w_qkvg=case.w["w_qkvg"],
        w_q_norm=case.w["w_q_norm"],
        cos=case.cos.reshape(t, -1),
        sin=case.sin.reshape(t, -1),
        w_o=case.w["w_o"],
        out=out.reshape(t, -1),
        slot=case.slot_mapping,
        k_cache=case.k_cache,
        v_cache=case.v_cache,
        page=case.page,
        rows=case.live.repeat_interleave(case.s_q),
        scales=case.scales,
    )


@requires_dense_part
@pytest.mark.parametrize("form", _FORMS)
def test_decode_stage_views_alias_the_workspace_and_hold_the_stages_of_each_step(form):
    """The DECODE form (a dense ``[B, S_q]`` step over the pools, a padded entry among the sequences): the views of a compiled block --
    taken without a sync or an allocation; form and aliasing on the block's own workspace -- then two steps on that workspace, the second
    on other token inputs: the views taken BEFORE the first step hold the stages of each step behind it; the first step is the suite's
    own cell (``check_against_oracle``)."""
    case = _case(("stage_views", form), 6, 2, _LENS, blk_kw=_UNFUSED, **({"quant": True} if form == "mode" else {}))
    ws = case.ws[: case.blk.get_workspace_size()]  # the size the block reports holds every view
    views = _views_without_a_sync_or_an_allocation(case.blk, ws)
    _assert_form_and_aliasing(case.blk, ws, views, form == "mode")
    out = case.run()
    case.check_against_oracle(what="stage views, step 1")
    _assert_views_hold_the_call(views, label="DECODE step 1", **_decode_call(case, case.h, out))
    rows = case.live.repeat_interleave(case.s_q)
    first = {key: _raw(view)[rows].clone() for key, view in views.items()}
    # the step's token rows in the other order, moved as bit patterns (the mode's rows are e4m3 codes): other values in every stage
    h_next = torch.flip(_raw(case.h), dims=[1]).contiguous().view(case.h.dtype)
    out_next = torch.empty_like(case.out)
    case.execute(h=h_next, out=out_next)
    torch.cuda.synchronize()
    _assert_views_hold_the_call(views, label="DECODE step 2", **_decode_call(case, h_next, out_next))
    _assert_every_view_moved(views, first, rows, "DECODE step 2")
