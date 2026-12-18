# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The gated RMSNorm + quantize prefill step (``cudnn.norm.frost.GatedNormQuantPrefill``): one launch that normalizes the
attention output of a linear-attention layer per head of 128 under the norm weight, gates it with ``SiLU(z)``, rounds it once to
bf16 and quantizes that with ONE static scale to E4M3, at prompt row counts.

HOST cells (no device of the served class is needed): the config's plan and its two empty audit tables, the typed declines of
the constructor and of every operand, the order of a launch behind a pending allocation on stand-ins, the compute-capability and
CuTe DSL gates, the launch facts against the configuration arithmetic, the export and the import boundary, the host references
on constructed rows whose bytes are stated as literals, and the kernel's rendering for every claimed target (no synchronization
object, the sum of squares from explicitly rounded products, the order of the head tree, the rounding chain).

DEVICE cells (a compute capability 10.x part; skipped elsewhere, which is a coverage gap and never a pass): every byte of ``out``
and of the codes against the fused decode step on the same operands (its own thread-block policies, two values of ``eps``, every
finite bf16 gate value, eight further draws, and its rows tiled to prompt row counts up to the ceiling); every code byte against
the static rule on the step's own ``out`` at 1 .. 1024 rows; rows decided on the host by construction, with literal bytes, at
other head magnitudes and at the smallest ``eps``; heads decided by the association of the sum of squares; a NaN or an infinity
touching only its own head; the operands as served (both row
shapes, rows of wider slabs, taller outputs, a 0-d scale); output ownership; one compile for every row count; CUDA-graph
replay; the warm path; a declined warm call; and the launch facts against the profiler's record of a launch.
"""

import json
import math
import re
import subprocess
import sys
import textwrap
from contextlib import contextmanager
from dataclasses import asdict, replace

import pytest

torch = pytest.importorskip("torch")
cudnn = pytest.importorskip("cudnn")

from gated_norm_quant_prefill_utils import (  # noqa: E402  (the operand builders, the references, the device gate)
    BF16,
    CODES_FILL,
    E4M3,
    EPS,
    EPS_BITS,
    FP32,
    HEAD_DIM,
    HEADS,
    I16,
    OUT_FILL,
    QUANT,
    U8,
    FP64,
    GATE,
    WIDTH,
    _device_or_skip,
    as_bytes,
    assert_static_codes,
    decided_out,
    decode_step,
    decode_twin,
    every_finite_bf16,
    exact_operands,
    fresh_outputs,
    head_sum,
    make_entry,
    make_operands,
    run,
    signs_of,
    static_codes,
    tree_heads,
)
from norm_pair_quant_utils import kept_token_rows, rows_of_a_slab  # noqa: E402

from cudnn.norm.frost import gated_norm_quant_prefill as entry  # noqa: E402
from cudnn.norm.frost.kernel import gated_norm_quant_prefill_config as kcfg  # noqa: E402
from init_order_schedules import on_device, spans_of, stand_ins  # noqa: E402
from launch_records import assert_facts_equal_the_launch  # noqa: E402

pytestmark = [pytest.mark.L0]

MAX_ROWS = kcfg.MAX_ROWS
SYMBOL = "cudnn_kernel_cutlass_frost_gated_norm_quant_prefill_"
INPUTS = ("o", "z", "weight", "scale")
OUTPUTS = ("codes", "out")
#: structurally valid head counts the entry does not serve: one warp, the steps around the served count, the limit
UNSERVED_HEADS = (2, 16, 32, 46, 50, kcfg.MAX_HEADS)
THREADS = HEADS * 16


def _cfg(bf16=True, heads=HEADS, eps=EPS):
    return entry.make_cfg(heads, eps, bf16=bf16, quant=QUANT)


def _e4m3(*shape):
    return torch.zeros(*shape, dtype=U8).view(E4M3)


def _host_operands(rows=3, bf16=True, extra_rows=0):
    """Served CPU operands of ``rows`` rows by name: the four inputs, caller-owned ``codes`` and (``bf16``) ``out``."""
    ops = dict(o=torch.zeros(rows, WIDTH, dtype=BF16), z=torch.zeros(rows, WIDTH, dtype=BF16), weight=torch.zeros(HEAD_DIM, dtype=BF16))
    ops.update(scale=torch.ones(1, dtype=FP32), codes=_e4m3(rows + extra_rows, WIDTH))
    if bf16:
        ops["out"] = torch.zeros(rows + extra_rows, WIDTH, dtype=BF16)
    return ops


def _call(ops):
    """The operands of a call in order: the four inputs, ``codes``, ``out`` (``None`` when absent)."""
    return ops["o"], ops["z"], ops["weight"], ops["scale"], ops.get("codes"), ops.get("out")


def _bind(ops, **kw):
    return entry.check_binding(_cfg("out" in ops), *_call(ops), **kw)


def _check(ops, **kw):
    return entry.check_support(_cfg("out" in ops), *_call(ops), **kw)


def _at_offset(dtype, shape, offset):
    """A contiguous CPU tensor of ``shape`` whose first byte sits ``offset`` BYTES past a 16-byte aligned address."""
    n = 1
    for d in shape:
        n *= d
    size = torch.empty(0, dtype=dtype).element_size()
    raw = bytearray(n * size + 64)
    base = torch.frombuffer(raw, dtype=U8).data_ptr()
    t = torch.frombuffer(raw, dtype=U8, count=n * size, offset=(-base) % 16 + offset).view(dtype).view(*shape)
    assert t.data_ptr() % 16 == offset and t.is_contiguous()
    return t


# ---------------------------------------------------------------------------------------------------------------------------
# host-only: the config and the constructor
# ---------------------------------------------------------------------------------------------------------------------------
@pytest.mark.host_only_test
def test_config_plan_and_the_two_empty_tables():
    """The plan of the served form: 48 heads of 128 = 6144 elements a row, a half-warp per head, one thread block of 768 threads
    per row, no shared memory -- and the two audit tables, both empty: the kernel holds no barrier and no shared-memory buffer."""
    for bf16 in (False, True):
        cfg = _cfg(bf16)
        assert (cfg.HEADS, cfg.WIDTH, cfg.THREADS, cfg.WARPS, cfg.SMEM_BYTES) == (HEADS, WIDTH, THREADS, THREADS // 32, 0)
        assert kcfg.smem_table(cfg) == () and kcfg.barrier_ledger(cfg) == {}
        assert kcfg.validate_cfg(cfg) is cfg
    assert (kcfg.VEC, kcfg.HEAD_DIM, kcfg.HEAD_LANES, kcfg.MAX_HEADS, kcfg.SERVED_HEADS, MAX_ROWS) == (8, 128, 16, 64, (48,), 16384)
    assert str(_cfg(False)) == f"h48x128_e4m3_static_eps{EPS_BITS:08x}" and str(_cfg(True)) == f"h48x128_bf16_e4m3_static_eps{EPS_BITS:08x}"
    with pytest.raises(TypeError, match="cfg must be a gated_norm_quant_prefill_config.Cfg"):
        kcfg.validate_cfg(dict(HEADS=48))


@pytest.mark.host_only_test
@pytest.mark.parametrize("heads", ("48", 48.0, True, None))
def test_declines_a_head_count_that_is_not_an_int(heads):
    with pytest.raises(TypeError, match="heads must be an int"):
        make_entry("cpu", heads=heads)


@pytest.mark.host_only_test
@pytest.mark.parametrize("heads", (0, 1, -2, 3, 47, 66, 4096))
def test_declines_a_head_count_outside_the_structure(heads):
    with pytest.raises(ValueError, match=r"heads must be an even number in 2 \.\. 64"):
        make_entry("cpu", heads=heads)


@pytest.mark.host_only_test
@pytest.mark.parametrize("heads", UNSERVED_HEADS)
def test_declines_an_unserved_head_count_by_name(heads):
    with pytest.raises(NotImplementedError, match=rf"serves heads 48 .*got heads {heads}$"):
        make_entry("cpu", heads=heads)


@pytest.mark.host_only_test
@pytest.mark.parametrize("eps", (0.0, -1e-6, float("inf"), float("nan"), 1e-50, 1e39, "1e-6", None, True, 10**400))
def test_declines_an_eps_that_is_not_a_finite_positive_float(eps):
    with pytest.raises(ValueError, match="eps must be a finite positive float"):
        make_entry("cpu", eps=eps)


@pytest.mark.host_only_test
def test_eps_enters_the_form_as_its_fp32_value():
    """The symbol's form text names the fp32 bits of ``eps`` (the constant the kernel adds); the compile key keeps the caller's
    float: two values that round to one fp32 value are two keys of one kernel text."""
    near = 1e-6 * (1 + 1e-12)
    a, b = make_entry("cpu", eps=EPS), make_entry("cpu", eps=near)
    assert str(a.cfg) == str(b.cfg) and str(a.cfg).endswith(f"eps{EPS_BITS:08x}") and a.key() != b.key()
    assert str(make_entry("cpu", eps=1e-5).cfg).endswith("eps3727c5ac") and make_entry("cpu", eps=1).cfg.EPS == 1.0


@pytest.mark.host_only_test
def test_form_keywords_are_required_and_validated_by_name():
    """``bf16`` and ``quant`` are required keywords.  ``bf16`` is a bool; ``quant`` names the quantization: the one served word,
    the words of the family the step does not serve (by name, with the function that has a form without codes), and anything
    else as a value error."""
    with pytest.raises(TypeError):
        entry.GatedNormQuantPrefill("cpu", HEADS, EPS)
    with pytest.raises(TypeError):
        entry.GatedNormQuantPrefill("cpu", HEADS, EPS, bf16=True)
    positional = ["cpu", HEADS, EPS, True, QUANT]  # the two options are keyword-only
    with pytest.raises(TypeError):
        entry.GatedNormQuantPrefill(*positional)
    for bad in (1, 0, None, "yes"):
        with pytest.raises(TypeError, match="bf16 must be a bool"):
            entry.GatedNormQuantPrefill("cpu", HEADS, EPS, bf16=bad, quant=QUANT)
    with pytest.raises(NotImplementedError, match=r"no bf16-only form \(quant=None\).*cudnn\.ops\.gated_rmsnorm_forward"):
        entry.GatedNormQuantPrefill("cpu", HEADS, EPS, bf16=True, quant=None)
    for unserved in ("nvfp4", "e4m3_row"):
        with pytest.raises(NotImplementedError, match=rf"serves quant=\"e4m3_static\".*got quant='{unserved}'"):
            entry.GatedNormQuantPrefill("cpu", HEADS, EPS, bf16=False, quant=unserved)
    for bad in ("e5m2", "E4M3_STATIC", "", 3, ("e4m3_static",)):
        with pytest.raises(ValueError, match='quant must be "e4m3_static"'):
            entry.GatedNormQuantPrefill("cpu", HEADS, EPS, bf16=False, quant=bad)
    for bf16 in (False, True):
        k = entry.GatedNormQuantPrefill("cpu", HEADS, EPS, bf16=bf16, quant=QUANT)
        assert k.cfg == kcfg.Cfg(HEADS, EPS, bf16, QUANT) and k.device == torch.device("cpu") and not k.compiled


# ---------------------------------------------------------------------------------------------------------------------------
# host-only: the operands
# ---------------------------------------------------------------------------------------------------------------------------
@pytest.mark.host_only_test
def test_served_operands_pass_the_host_checks():
    """What the entry serves, on the host: every row count band, both forms, taller outputs, both row shapes of every slab,
    ``o`` / ``z`` as the rows of a wider slab or as one token of every sequence, one tensor as ``o`` and ``z``, ONE row of a slab
    of any row stride, a 0-d scale, and every operand at the smallest alignment its accesses need."""
    for rows in (1, 3, MAX_ROWS):
        for bf16 in (False, True):
            for extra in (0, 5):
                for cc in ((10, 0), (10, 3), (10, 7)):
                    assert _check(_host_operands(rows, bf16, extra), device_cc=cc) == rows
    ops = _host_operands()
    headed = {name: ops[name].view(3, HEADS, HEAD_DIM) for name in ("o", "z", "codes", "out")}
    for names in (("o",), ("z",), ("codes", "out"), ("o", "z", "codes", "out")):
        assert _check(dict(ops, **{name: headed[name] for name in names}), device_cc=(10, 0)) == 3, names
    slab, kept = rows_of_a_slab(ops["o"], "cpu"), kept_token_rows(ops["z"], "cpu")
    assert slab.stride(0) == WIDTH + 24 and kept.stride(0) == 3 * WIDTH
    for slabs in (dict(o=slab), dict(z=slab), dict(o=slab, z=kept), dict(o=kept.view(3, HEADS, HEAD_DIM))):
        assert _check(dict(ops, **slabs), device_cc=(10, 0)) == 3, sorted(slabs)
    assert _check(dict(ops, z=ops["o"]), device_cc=(10, 0)) == 3, "one tensor as o and z"
    odd = torch.zeros(4, WIDTH + 3, dtype=BF16)[:1, :WIDTH]
    assert _check(dict(_host_operands(1), o=odd, z=odd), device_cc=(10, 0)) == 1, "one row has no row stride"
    assert _check(dict(ops, scale=torch.tensor(0.5)), device_cc=(10, 0)) == 3, "a 0-d scale"
    least = dict(
        o=_at_offset(BF16, (3, WIDTH), 0),
        z=_at_offset(BF16, (3, WIDTH), 0),
        weight=_at_offset(BF16, (HEAD_DIM,), 0),
        scale=_at_offset(FP32, (1,), 4),
        codes=_at_offset(E4M3, (3, WIDTH), 8),
        out=_at_offset(BF16, (3, WIDTH), 0),
    )
    assert _check(least, device_cc=(10, 0)) == 3


@pytest.mark.host_only_test
def test_the_output_set_follows_the_form():
    """``codes`` is the caller's buffer in every form; ``out`` is required by the form that writes it and declined by the form
    that does not (a tensor passed there would stay unwritten)."""
    with_out, codes_only = _host_operands(bf16=True), _host_operands(bf16=False)
    with pytest.raises(ValueError, match="codes is required"):
        entry.check_binding(_cfg(False), *_call(dict(codes_only, codes=None)))
    with pytest.raises(ValueError, match="out is required by the form bf16=True"):
        entry.check_binding(_cfg(True), *_call(codes_only))
    with pytest.raises(ValueError, match="out is not written by the form bf16=False"):
        entry.check_binding(_cfg(False), *_call(with_out))
    k = make_entry("cpu", bf16=True)
    with pytest.raises(ValueError, match="out is required"):
        k(*_call(codes_only)[:5])
    with pytest.raises(TypeError):
        k(*_call(codes_only)[:4])
    assert not k.compiled


def _mutations():
    """name -> (the operands that replace served ones, the exception type, the message pattern)."""
    ops = _host_operands()
    tall = torch.zeros(1, WIDTH, dtype=BF16).expand(MAX_ROWS + 1, WIDTH)
    shape = r"\[rows, 48, 128\] or \[rows, 6144\]"
    return {
        "o is not a tensor": (dict(o=[0.0]), TypeError, "o must be a torch.Tensor, got list"),
        "scale is a float": (dict(scale=0.02), TypeError, "scale must be a torch.Tensor, got float"),
        "codes is not a tensor": (dict(codes=3), TypeError, "codes must be a torch.Tensor"),
        "o is fp32": (dict(o=ops["o"].float()), TypeError, "o must be torch.bfloat16"),
        "z is fp16": (dict(z=ops["z"].half()), TypeError, "z must be torch.bfloat16"),
        "weight is fp32": (dict(weight=ops["weight"].float()), TypeError, "weight must be torch.bfloat16"),
        "scale is bf16": (dict(scale=ops["scale"].to(BF16)), TypeError, "scale must be torch.float32"),
        "codes is uint8": (dict(codes=ops["codes"].view(U8)), TypeError, "codes must be torch.float8_e4m3fn"),
        "codes is e5m2": (dict(codes=ops["codes"].view(torch.float8_e5m2)), TypeError, "codes must be torch.float8_e4m3fn"),
        "out is fp32": (dict(out=ops["out"].float()), TypeError, "out must be torch.bfloat16"),
        "o has another head width": (dict(o=torch.zeros(3, 96, 64, dtype=BF16)), ValueError, f"o must be {shape}.*the head width is not an argument"),
        "o has another head count": (dict(o=torch.zeros(3, 32, HEAD_DIM, dtype=BF16)), ValueError, f"o must be {shape}"),
        "o is one flat row": (dict(o=torch.zeros(WIDTH, dtype=BF16)), ValueError, f"o must be {shape}"),
        "o has four axes": (dict(o=torch.zeros(1, 3, HEADS, HEAD_DIM, dtype=BF16)), ValueError, f"o must be {shape}"),
        "no row": (dict(o=ops["o"][:0], z=ops["z"][:0]), ValueError, "o must be .* with at least one row"),
        "z has fewer rows": (dict(z=ops["z"][:2]), ValueError, r"z must be \[3, 48, 128\] or \[3, 6144\], the rows of o"),
        "z has more rows": (dict(z=torch.zeros(4, WIDTH, dtype=BF16)), ValueError, r"z must be \[3, 48, 128\] or \[3, 6144\], the rows of o"),
        "z has another width": (dict(z=torch.zeros(3, WIDTH // 2, dtype=BF16)), ValueError, r"z must be \[3, 48, 128\]"),
        "too many rows": (dict(o=tall, z=tall), NotImplementedError, f"at most {MAX_ROWS} rows per call.*got {MAX_ROWS + 1}"),
        "a weight per row element": (dict(weight=torch.zeros(WIDTH, dtype=BF16)), ValueError, r"weight must be \[128\]"),
        "a two-axis weight": (dict(weight=torch.zeros(1, HEAD_DIM, dtype=BF16)), ValueError, r"weight must be \[128\]"),
        "two scales": (dict(scale=torch.ones(2)), ValueError, "scale must be one fp32 element"),
        "a scale per row": (dict(scale=torch.ones(1, 1)), ValueError, "scale must be one fp32 element"),
        "codes has fewer rows": (dict(codes=_e4m3(2, WIDTH)), ValueError, r"codes must be \[>= 3, 48, 128\] or \[>= 3, 6144\]"),
        "codes has another width": (dict(codes=_e4m3(3, WIDTH + 8)), ValueError, r"codes must be \[>= 3, 48, 128\]"),
        "out has fewer rows": (dict(out=torch.zeros(2, WIDTH, dtype=BF16)), ValueError, r"out must be \[>= 3, 48, 128\] or \[>= 3, 6144\]"),
        "o skips elements": (dict(o=torch.zeros(3, 2 * WIDTH, dtype=BF16)[:, ::2]), NotImplementedError, "needs every row of o contiguous"),
        "z heads are apart": (dict(z=torch.zeros(3, HEADS, 2 * HEAD_DIM, dtype=BF16)[:, :, :HEAD_DIM]), NotImplementedError, "needs every row of z contiguous"),
        "o rows are not whole vectors": (
            dict(o=torch.zeros(3, WIDTH + 4, dtype=BF16)[:, :WIDTH]),
            ValueError,
            rf"o stride\[0\] = {WIDTH + 4} elements must be a multiple of 8 and at least {WIDTH}",
        ),
        "z rows overlap": (dict(z=torch.zeros(WIDTH + 16, dtype=BF16).unfold(0, WIDTH, 8)), ValueError, r"z stride\[0\] = 8 elements must be"),
        "o is one row repeated": (dict(o=torch.zeros(1, WIDTH, dtype=BF16).expand(3, WIDTH)), ValueError, r"o stride\[0\] = 0 elements must be"),
        "weight skips elements": (dict(weight=torch.zeros(2 * HEAD_DIM, dtype=BF16)[::2]), NotImplementedError, "needs weight contiguous"),
        "codes skips elements": (dict(codes=_e4m3(3, 2 * WIDTH)[:, ::2]), NotImplementedError, "needs codes contiguous"),
        "out is the rows of a wider slab": (dict(out=torch.zeros(3, WIDTH + 8, dtype=BF16)[:, :WIDTH]), NotImplementedError, "needs out contiguous"),
        "o is misaligned": (dict(o=_at_offset(BF16, (3, WIDTH), 8)), ValueError, "o must start at a 16-byte aligned address for its 128-bit loads"),
        "z is misaligned": (dict(z=_at_offset(BF16, (3, WIDTH), 8)), ValueError, "z must start at a 16-byte aligned address"),
        "weight is misaligned": (dict(weight=_at_offset(BF16, (HEAD_DIM,), 8)), ValueError, "weight must start at a 16-byte aligned address"),
        "scale is misaligned": (dict(scale=_at_offset(FP32, (1,), 2)), ValueError, "scale must start at a 4-byte aligned address for its 32-bit load"),
        "codes is misaligned": (dict(codes=_at_offset(E4M3, (3, WIDTH), 4)), ValueError, "codes must start at a 8-byte aligned address for its 64-bit stores"),
        "out is misaligned": (dict(out=_at_offset(BF16, (3, WIDTH), 8)), ValueError, "out must start at a 16-byte aligned address for its 128-bit stores"),
    }


@pytest.mark.host_only_test
@pytest.mark.parametrize("name", sorted(_mutations()))
def test_typed_declines_name_the_operand(name):
    """Every decline of an operand: its type, on the binding check, on the support check and on a call of an entry -- in front
    of the compile and the launch."""
    changed, error, pattern = _mutations()[name]
    ops = dict(_host_operands(), **changed)
    with pytest.raises(error, match=pattern):
        _bind(ops)
    with pytest.raises(error, match=pattern):
        _check(ops, device_cc=(10, 0))
    k = make_entry("cpu", bf16=True)
    with pytest.raises(error, match=pattern):
        k(*_call(ops))
    assert not k.compiled, "declined in front of the compile and the launch"


@pytest.mark.host_only_test
@pytest.mark.parametrize("name", INPUTS + OUTPUTS)
def test_declines_a_view_whose_lazy_negative_bit_is_set(name):
    """A launch reads and writes the bytes at an operand's address, and the values of a view with torch's lazy negative bit are
    the NEGATION of those bytes.  Every operand declines the view by name, in front of the compile and the launch; the tensor of
    the same address, shape, strides and dtype without the bit is served, and so is the view resolved to a tensor of its own."""
    ops = _host_operands()
    plain = ops[name]
    lazy = torch._neg_view(plain)
    assert (
        lazy.is_neg()
        and not plain.is_neg()
        and (lazy.data_ptr(), lazy.dtype, lazy.shape, lazy.stride()) == (plain.data_ptr(), plain.dtype, plain.shape, plain.stride())
    )
    assert _bind(ops) == 3, "the same bytes without the bit"
    if plain.dtype != E4M3:  # torch does not negate E4M3: a view of it with the bit cannot even be read back
        plain.fill_(1.0)
        assert torch.equal(lazy.float(), -plain.float()), "the view's values are the negation of the stored ones"
        assert _bind(dict(ops, **{name: lazy.resolve_neg()})) == 3, "the view resolved to a tensor of its own"
    declined = dict(ops, **{name: lazy})
    pattern = f"needs {name} without the lazy negative bit"
    with pytest.raises(NotImplementedError, match=pattern):
        _bind(declined)
    with pytest.raises(NotImplementedError, match=pattern):
        _check(declined, device_cc=(10, 0))
    k = make_entry("cpu", bf16=True)
    with pytest.raises(NotImplementedError, match=pattern):
        k(*_call(declined))
    assert not k.compiled
    with pytest.raises(NotImplementedError, match="CUDA devices only"):  # the checks passed: the next gate is the device's
        k(*_call(ops))


@pytest.mark.host_only_test
def test_declines_a_written_operand_that_overlaps_another_operand():
    """An output may share no byte it writes with any other operand: the two outputs with each other, and each with every
    input.  The rows of a taller output past the call's rows are not written and may share bytes; an input that is the rows of a
    wider slab counts with the bounds of its view, so an output laid between two of its rows is declined."""
    ops = _host_operands()
    raw = torch.zeros(8 * WIDTH * 2, dtype=U8)
    codes = raw[: 8 * WIDTH].view(E4M3).reshape(8, WIDTH)
    out_live = raw[2 * WIDTH : 8 * WIDTH].view(BF16).reshape(3, WIDTH)
    out_past = raw[4 * WIDTH : 10 * WIDTH].view(BF16).reshape(3, WIDTH)
    assert _bind(dict(ops, codes=codes, out=out_past)) == 3, "the rows past the call's are not written"
    with pytest.raises(ValueError, match="codes must not overlap out"):
        _bind(dict(ops, codes=codes, out=out_live))
    for name in ("o", "z"):
        with pytest.raises(ValueError, match=f"out must not overlap {name}$"):
            _bind(dict(ops, out=ops[name]))
        as_codes = ops[name].view(U8).reshape(-1)[: 3 * WIDTH].view(E4M3).reshape(3, WIDTH)
        with pytest.raises(ValueError, match=f"codes must not overlap {name}$"):
            _bind(dict(ops, codes=as_codes))
    weight_in_out = ops["out"].reshape(-1)[:HEAD_DIM]
    with pytest.raises(ValueError, match="out must not overlap weight$"):
        _bind(dict(ops, weight=weight_in_out))
    scale_in_codes = ops["codes"].view(U8).reshape(-1)[8:12].view(FP32)
    with pytest.raises(ValueError, match="codes must not overlap scale$"):
        _bind(dict(ops, scale=scale_in_codes))
    slab = torch.zeros(3, WIDTH + 3 * WIDTH // 2, dtype=BF16)
    between = slab[0, WIDTH:].view(U8).view(E4M3).reshape(3, WIDTH)  # the padding between rows 0 and 1 of the slab
    with pytest.raises(ValueError, match="codes must not overlap o$"):
        _bind(dict(ops, o=slab[:, :WIDTH], codes=between))
    k = make_entry("cpu", bf16=True)
    with pytest.raises(ValueError, match="out must not overlap o$"):
        k(*_call(dict(ops, out=ops["o"])))
    assert not k.compiled


@pytest.mark.host_only_test
def test_binding_check_requires_every_operand_on_the_given_device():
    ops = _host_operands()
    assert _bind(ops, device="cpu") == 3
    with pytest.raises(ValueError, match=r"every operand must live on one device, the entry's \(cuda:1\); o is on cpu"):
        _bind(ops, device="cuda:1")
    with pytest.raises(ValueError, match="the entry's"):
        make_entry("cuda:1", bf16=True)(*_call(ops))


@pytest.mark.host_only_test
def test_row_count_declines_by_type():
    k = make_entry("cpu")
    for call in (k.compile, k.cfg_for):
        with pytest.raises(TypeError, match="rows must be an int"):
            call("3")
        with pytest.raises(TypeError, match="rows must be an int"):
            call(True)
        with pytest.raises(ValueError, match="rows must be at least 1"):
            call(0)
        with pytest.raises(NotImplementedError, match=f"at most {MAX_ROWS} rows per call"):
            call(MAX_ROWS + 1)
    assert k.cfg_for(1) is k.cfg and k.cfg_for(MAX_ROWS) is k.cfg and not k.compiled


# ---------------------------------------------------------------------------------------------------------------------------
# host-only: the launch step on stand-ins (the order behind a pending allocation, the device scope)
# ---------------------------------------------------------------------------------------------------------------------------
@pytest.mark.host_only_test
@pytest.mark.parametrize("bf16", (False, True))
def test_a_call_orders_its_launch_behind_a_pending_record_over_what_it_writes(monkeypatch, bf16):
    """The entry owns no output, and a caller may pass another entry's buffer: IN FRONT of the launch and on the LAUNCH stream,
    a call is ordered behind a pending record over the bytes of an output it writes, and behind none over an operand it only
    reads or over the rows of a taller output past the call's; without a record nothing but the launch happens.  On stand-ins,
    with the launch intercepted (no device)."""
    s = stand_ins(monkeypatch)
    k = make_entry("cpu", bf16=bf16)
    k.compiled[k.key()] = lambda *args: s.calls.append(("launch", int(args[-1])))
    ops = _host_operands(3, bf16, extra_rows=2)

    def ordering_of_a_call(spans=None):
        k._pending.clear()
        event = s.Event(False)
        if spans is not None:
            k._pending[0] = (event, 7, spans)
        s.calls.clear()
        k(*_call(ops))
        return [c for c in s.calls if c[0] in ("wait_event", "launch")], [("wait_event", 100, event), ("launch", 100)]

    for name in OUTPUTS[: 1 + bf16]:
        got, ordered = ordering_of_a_call(spans_of((ops[name],)))
        assert got == ordered, f"a record over the passed {name}"
        past = ops[name][3:]
        assert ordering_of_a_call(spans_of((past,)))[0] == [("launch", 100)], f"the rows of {name} past the call's are not written"
    for name in INPUTS:
        assert ordering_of_a_call(spans_of((ops[name],)))[0] == [("launch", 100)], f"{name} is only read"
    assert ordering_of_a_call()[0] == [("launch", 100)] and s.calls == [("launch", 100)], "without a record: the launch alone"


@pytest.mark.host_only_test
def test_compile_and_launch_run_under_the_entrys_device(monkeypatch):
    """The device is implicit state like the stream: the trace-compile, and a call's whole launch step -- the launch stream, the
    order behind a pending allocation, the launch -- run inside the scope of the ENTRY's device and leave it again.  On
    stand-ins, with the compile and the launch intercepted (no device): an entry for a CUDA ordinal nobody made current."""
    cute = pytest.importorskip("cutlass.cute")
    s = stand_ins(monkeypatch)
    dev = torch.device("cuda", 5)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (10, 0))
    monkeypatch.setattr(entry, "_dsl_error", lambda cc: None)

    @contextmanager
    def scope(device):
        s.calls.append(("scope in", device))
        try:
            yield
        finally:
            s.calls.append(("scope out", device))

    monkeypatch.setattr(entry, "device_context", scope)
    monkeypatch.setattr(cute, "compile", lambda *args, **kwargs: s.calls.append(("compile",)) or (lambda *launch: s.calls.append(("launch",))))
    k = make_entry(dev, bf16=True)
    operands = on_device(dev, *_call(_host_operands()))
    steps = ("scope in", "compile", "wait_event", "launch", "scope out")
    k.compile()
    assert [c for c in s.calls if c[0] in steps] == [("scope in", dev), ("compile",), ("scope out", dev)]
    s.calls.clear()
    assert k(*operands) == (operands[5], operands[4]), "the call returns (out, codes) as given"
    assert [c[0] for c in s.calls if c[0] in steps] == ["scope in", "launch", "scope out"]
    k._pending[0] = (s.Event(False), 7, spans_of((operands[4],)))
    s.calls.clear()
    k(*operands)
    assert [c[0] for c in s.calls if c[0] in steps] == ["scope in", "wait_event", "launch", "scope out"]
    assert {c[1] for c in s.calls if c[0] in ("scope in", "scope out")} == {dev}


# ---------------------------------------------------------------------------------------------------------------------------
# host-only: the compute-capability gate, the compile key, the launch facts
# ---------------------------------------------------------------------------------------------------------------------------
@pytest.mark.host_only_test
def test_declines_an_unserved_compute_capability_by_name():
    ops = _host_operands()
    for cc in ((9, 0), (9, 9), (8, 0), (8, 9), (12, 0), (12, 1), (11, 0)):
        with pytest.raises(NotImplementedError, match=rf"compute capability 10\.x.*this device is {cc[0]}\.{cc[1]}"):
            _check(ops, device_cc=cc)
        assert not entry.cc_supported(cc)
    assert all(entry.cc_supported(cc) for cc in ((10, 0), (10, 3), (10, 7), (10, 9))) and not entry.cc_supported(None)


@pytest.mark.host_only_test
def test_declines_cpu_operands_when_no_capability_is_given():
    with pytest.raises(NotImplementedError, match="CUDA tensors only"):
        _check(_host_operands())


@pytest.mark.host_only_test
def test_compile_declines_an_unserved_part_on_the_entrys_own_path(monkeypatch):
    """The capability decline a CALLER reaches: an entry's calls run the binding checks, and the part is gated in ``compile()``.
    On MODELLED part facts (an entry for ``cuda:0`` with the device's compute capability patched: no device is touched)
    ``compile()``, ``compile(rows)`` and the first call on an unserved part are the typed decline by name, in front of the DSL
    gates, and nothing is compiled.  A served capability passes this gate and reaches the next one (the DSL, modelled as
    missing)."""
    from cudnn.frost import buffers

    inputs = _call(_host_operands())
    for cc in ((12, 0), (12, 1), (9, 0), (8, 0)):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None, cc=cc: cc)
        k = make_entry("cuda:0", bf16=True)
        text = rf"compute capability 10\.x.*this device is {cc[0]}\.{cc[1]}"
        for rows in (None, 3):
            with pytest.raises(NotImplementedError, match=text):
                k.compile(rows)
        with monkeypatch.context() as bound:  # the first call compiles: with the binding checks stood in for, it reaches the same gate
            bound.setattr(entry, "check_binding", lambda *args, **kwargs: 3)
            with pytest.raises(NotImplementedError, match=text):
                k(*inputs)
        assert not k.compiled, "a declined compile builds nothing"
    monkeypatch.setattr(buffers, "_DSL_STATE", (False, None))
    for cc in ((10, 0), (10, 3), (10, 7)):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None, cc=cc: cc)
        k = make_entry("cuda:0")
        with pytest.raises(NotImplementedError, match="the CuTe DSL is not installed"):
            k.compile()
        assert not k.compiled


@pytest.mark.host_only_test
def test_compile_key_is_plan_time_only():
    """The key is the config alone: no row count, no operand, no stride.  Two entries of one form share it; the other form, the
    other ``eps`` have their own."""
    k = make_entry("cpu")
    assert k.key() == (k.cfg,) == make_entry("cpu").key() and all(k.cfg_for(rows) is k.cfg for rows in (1, 300, MAX_ROWS))
    assert len({make_entry("cpu", bf16=False).key(), make_entry("cpu", bf16=True).key(), make_entry("cpu", eps=1e-5).key()}) == 3
    assert not hasattr(k, "buffers") and not hasattr(k, "outputs"), "the entry owns no output"


@pytest.mark.host_only_test
@pytest.mark.parametrize("bf16", (False, True))
def test_launch_facts_equal_the_configuration_arithmetic_at_every_row_count(bf16):
    """One thread block per row, 768 threads, no shared memory -- on every device and on an entry built without one -- and the
    form is the config's fields; before a compile the entry names no symbol."""
    k = make_entry("cpu", bf16=bf16)
    for rows in (1, 2, 17, 148, 1024, MAX_ROWS):
        shape = k.launch_shape_for(rows)
        assert shape == ((rows, 1, 1), (THREADS, 1, 1), 0) and (shape.grid, shape.block, shape.shared_memory) == ((rows, 1, 1), (THREADS, 1, 1), 0)
        assert k.form_for(rows) == asdict(k.cfg) == dict(HEADS=HEADS, EPS=EPS, BF16_OUT=bf16, QUANT=QUANT)
        assert k.kernel_symbols_for(rows) == ()


@pytest.mark.host_only_test
def test_launch_facts_are_plain_fresh_and_decline_an_unserved_row_count():
    k = make_entry("cpu")
    form = k.form_for(3)
    form["HEADS"] = 0
    assert k.form_for(3)["HEADS"] == HEADS and all(type(v) in (int, float, bool, str) for v in k.form_for(3).values())
    for fact in (k.kernel_symbols_for, k.form_for, k.launch_shape_for):
        for bad in ("3", 3.0, None, True):
            with pytest.raises(ValueError, match="rows must be an int"):
                fact(bad)
        with pytest.raises(ValueError, match="rows must be at least 1"):
            fact(0)
        with pytest.raises(NotImplementedError, match=f"at most {MAX_ROWS} rows"):
            fact(MAX_ROWS + 1)


class _CompiledStandIn:
    """What the entry keeps per compile key, as far as the launch facts read it: a compiled DSL host function carries
    ``kernel_info``, keyed by the symbols of the kernels it launches."""

    def __init__(self, *symbols):
        self.kernel_info = {symbol: {} for symbol in symbols}


@pytest.mark.host_only_test
def test_kernel_symbol_is_that_of_the_compiled_form_at_every_row_count():
    k = make_entry("cpu")
    assert k.kernel_symbols_for(1) == () == k.kernel_symbols_for(MAX_ROWS)
    k.compiled[(replace(k.cfg, BF16_OUT=True),)] = _CompiledStandIn(SYMBOL + "other_0")
    assert k.kernel_symbols_for(1) == (), "a form the entry does not run is not named"
    k.compiled[k.key()] = _CompiledStandIn(SYMBOL + "A_0")
    assert all(k.kernel_symbols_for(rows) == (SYMBOL + "A_0",) for rows in (1, 2, 160, MAX_ROWS))
    k.compiled[k.key()] = object()
    with pytest.raises(NotImplementedError, match="does not expose the kernel symbols"):
        k.kernel_symbols_for(1)


@pytest.mark.host_only_test
def test_launch_arguments_are_the_addresses_and_the_row_strides_in_bytes():
    """The kernel's runtime arguments in launch order; the address of ``out`` is 0 on the form that does not write it."""
    ops = _host_operands(5)
    o, z = rows_of_a_slab(ops["o"], "cpu", extra=8), kept_token_rows(ops["z"], "cpu").view(5, HEADS, HEAD_DIM)
    got = entry.launch_arguments(_cfg(True), 5, o, z, ops["weight"], ops["scale"], ops["codes"], ops["out"])
    want = (o.data_ptr(), 2 * (WIDTH + 8), z.data_ptr(), 2 * 3 * WIDTH, ops["weight"].data_ptr(), ops["scale"].data_ptr(), ops["codes"].data_ptr())
    assert got == want + (ops["out"].data_ptr(), 5) and all(type(v) is int for v in got)
    assert entry.launch_arguments(_cfg(False), 5, o, z, ops["weight"], ops["scale"], ops["codes"]) == want + (0, 5)


# ---------------------------------------------------------------------------------------------------------------------------
# host-only: the DSL gates (installed -> version floor -> the part's target -> the compiler that assembles it)
# ---------------------------------------------------------------------------------------------------------------------------
@pytest.mark.host_only_test
def test_declines_a_dsl_below_the_floor_by_version(monkeypatch):
    from cudnn.frost import buffers

    monkeypatch.setattr(buffers, "_DSL_STATE", (True, ("nvidia-cutlass-dsl", "4.7.1")))
    for msg in (entry._dsl_version_error(), entry._dsl_error((10, 3)), entry._dsl_error((10, 7))):
        assert "nvidia-cutlass-dsl >= 4.8.0" in msg and "found 4.7.1" in msg
    monkeypatch.setattr(buffers, "_DSL_STATE", (True, ("nvidia-cutlass-dsl", "4.8.0")))
    assert entry._dsl_version_error() is None


@pytest.mark.host_only_test
def test_declines_a_missing_dsl(monkeypatch):
    from cudnn.frost import buffers

    monkeypatch.setattr(buffers, "_DSL_STATE", (False, None))
    for msg in (entry._dsl_version_error(), entry._dsl_error((10, 3))):
        assert "nvidia-cutlass-dsl >= 4.8.0" in msg and "not installed" in msg


@pytest.mark.host_only_test
def test_declines_a_dsl_without_the_parts_target_by_name(monkeypatch):
    """A version floor does not guarantee the part's target: with the version gate passed and a DSL whose target list lacks
    ``sm_107a`` cc 10.7 is declined naming the target, cc 10.0 / 10.3 are admitted.  The version gate runs first: the target probe
    (the first gate that imports the DSL) is never reached under a too-old DSL."""
    from cudnn.frost import buffers

    monkeypatch.setattr(buffers, "_DSL_STATE", (True, ("nvidia-cutlass-dsl", "4.8.0")))
    monkeypatch.setattr(buffers, "_cutedsl_has_sm107", lambda: False)
    msg = entry._dsl_error((10, 7))
    assert msg is not None and "sm_107a" in msg and msg.startswith(entry.NAME)
    assert entry._dsl_target_error((10, 3)) is None and entry._dsl_target_error((10, 0)) is None
    monkeypatch.setattr(buffers, "_DSL_STATE", (True, ("nvidia-cutlass-dsl", "4.7.0")))

    def unreachable():
        raise AssertionError("the target probe ran although the version gate declined")

    monkeypatch.setattr(buffers, "_cutedsl_has_sm107", unreachable)
    assert "found 4.7.0" in entry._dsl_error((10, 7))


@pytest.mark.host_only_test
def test_declines_a_compiler_that_rejects_the_parts_target(monkeypatch):
    """cc 10.7 under a DSL whose compiler is the CUDA 12 toolchain flavour: declined BEFORE JIT, naming the compiler found and the
    one required.  cc 10.0 / 10.3 are served by both flavours.  The seam is this entry's own module."""
    from cudnn.frost import buffers

    monkeypatch.setattr(buffers, "_DSL_STATE", (True, ("nvidia-cutlass-dsl", "4.8.0")))
    monkeypatch.setattr(buffers, "_cutedsl_has_sm107", lambda: True)
    monkeypatch.setattr(entry, "dsl_compiler_cuda_version", lambda: (12, 9))
    msg = entry._dsl_error((10, 7))
    assert msg is not None and "compute capability 10.7" in msg and "CUDA 12.9" in msg and "cu13" in msg
    assert entry._dsl_error((10, 3)) is None and entry._dsl_error((10, 0)) is None
    for served in ((13, 4), (13, 6), (14, 0)):
        monkeypatch.setattr(entry, "dsl_compiler_cuda_version", lambda v=served: v)
        assert entry._dsl_error((10, 7)) is None
    monkeypatch.setattr(entry, "dsl_compiler_cuda_version", lambda: (13, 3))
    assert "CUDA 13.3" in entry._dsl_error((10, 7))
    monkeypatch.setattr(entry, "dsl_compiler_cuda_version", lambda: None)
    assert entry._dsl_error((10, 7)) is None, "a DSL build that reports no compiler is not declined by the compiler gate"


@pytest.mark.host_only_test
def test_a_dsl_that_reports_no_compiler_reaches_the_compile(monkeypatch):
    """A DSL build that exports no compiler version (``cutlass.base_dsl.version_info`` without ``CUDA_VERSION``): the entry's
    seam answers ``None`` -- never the import's own error -- and the compiler gate declines nothing, on cc 10.7 as elsewhere."""
    import types

    pytest.importorskip("cutlass.base_dsl")
    from cudnn.frost import buffers

    monkeypatch.setattr(buffers, "_DSL_STATE", (True, ("nvidia-cutlass-dsl", "4.8.0")))
    monkeypatch.setattr(buffers, "_cutedsl_has_sm107", lambda: True)
    monkeypatch.setitem(sys.modules, "cutlass.base_dsl.version_info", types.ModuleType("cutlass.base_dsl.version_info"))
    assert entry.dsl_compiler_cuda_version() is None
    assert all(entry._dsl_compiler_error(cc) is None and entry._dsl_error(cc) is None for cc in ((10, 0), (10, 3), (10, 7)))


# ---------------------------------------------------------------------------------------------------------------------------
# host-only: the export and the import boundary
# ---------------------------------------------------------------------------------------------------------------------------
@pytest.mark.host_only_test
def test_family_export_resolves_to_the_entry():
    import importlib

    frost = importlib.import_module("cudnn.norm.frost")
    assert frost.GatedNormQuantPrefill is entry.GatedNormQuantPrefill and "GatedNormQuantPrefill" in frost.__all__
    assert entry.NAME == kcfg.NAME and set(entry.__all__) >= {"GatedNormQuantPrefill", "check_binding", "check_support", "cc_supported", "make_cfg"}


@pytest.mark.host_only_test
def test_top_level_export_resolves_to_the_entry():
    """``cudnn.GatedNormQuantPrefill`` is the family's class, reached lazily: a row of the package's lazy table with its install
    hint, and not a name ``import *`` loads."""
    assert cudnn.GatedNormQuantPrefill is entry.GatedNormQuantPrefill
    assert cudnn._LAZY_OPTIONAL_IMPORTS["GatedNormQuantPrefill"] == (".norm.frost.gated_norm_quant_prefill", "GatedNormQuantPrefill")
    assert "GatedNormQuantPrefill" in cudnn._OPTIONAL_DEPENDENCY_INSTALL_HINTS and "GatedNormQuantPrefill" not in cudnn.__all__


@pytest.mark.host_only_test
def test_constructing_an_entry_imports_neither_the_dsl_nor_the_kernel():
    """The lazy boundary, in fresh interpreters: what a statement imports is a DELTA against an empty interpreter.  Importing
    cudnn loads none of the family's modules; the family package, the config module and the host entry load neither torch nor
    the CuTe DSL nor the kernel module; constructing an entry on a host device (which resolves its device with torch) and
    running its declines -- of the constructor, of a call's operands, of the row count and of the device -- still loads neither
    the DSL nor the kernel module."""

    def modules(code):
        probe = code + "\nimport json, sys; print('@@' + json.dumps(sorted(sys.modules)))"
        out = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=True).stdout
        return set(json.loads(next(ln for ln in out.splitlines() if ln.startswith("@@"))[2:]))

    def added(code):
        return modules(code) - modules("")

    def unwanted(names):
        return sorted(m for m in names if m.split(".")[0] in ("torch", "cutlass", "jax") or m.endswith("gated_norm_quant_prefill_f16"))

    by_cudnn = added("import cudnn")
    assert not unwanted(by_cudnn) and not [m for m in by_cudnn if m.startswith("cudnn.norm.frost")], sorted(by_cudnn)
    family = "cudnn.norm.frost, cudnn.norm.frost.kernel.gated_norm_quant_prefill_config, cudnn.norm.frost.gated_norm_quant_prefill"
    assert not unwanted(added(f"import {family}"))
    construct = textwrap.dedent(f"""
        from cudnn.norm.frost import GatedNormQuantPrefill
        declined = (ValueError, TypeError, NotImplementedError)
        form = dict(heads={HEADS}, eps={EPS!r}, bf16=True, quant={QUANT!r})
        k = GatedNormQuantPrefill('cpu', **form)
        for bad in (dict(heads=12), dict(heads=32), dict(heads='x'), dict(eps=0.0), dict(bf16=1), dict(quant='nvfp4'), dict(quant=None)):
            try:
                GatedNormQuantPrefill('cpu', **dict(form, **bad))
            except declined:
                pass
            else:
                raise SystemExit('a construction decline did not raise')
        import torch
        slab, weight = torch.zeros(2, {WIDTH}, dtype=torch.bfloat16), torch.zeros({HEAD_DIM}, dtype=torch.bfloat16)
        scale, codes = torch.ones(1), torch.empty(2, {WIDTH}, dtype=torch.float8_e4m3fn)
        out = torch.zeros(2, {WIDTH}, dtype=torch.bfloat16)
        calls = (
            lambda: k(slab, slab, weight.float(), scale, codes, out),
            lambda: k(slab, slab[:1], weight, scale, codes, out),
            lambda: k(slab, slab, weight, scale, codes),
            lambda: k(slab, slab, weight, scale, codes, out),
            lambda: k.compile(),
            lambda: k.compile({MAX_ROWS + 1}),
            lambda: k.launch_shape_for(0),
        )
        for call in calls:
            try:
                call()
            except declined:
                pass
            else:
                raise SystemExit('a decline did not raise')
        """)
    assert not [m for m in added(construct) if m.split(".")[0] == "cutlass" or m.endswith("gated_norm_quant_prefill_f16")]


# ---------------------------------------------------------------------------------------------------------------------------
# host-only: the references (the static rule; rows whose bytes are decided by construction, stated as literals)
# ---------------------------------------------------------------------------------------------------------------------------
#: column -> (the bf16 target ``out`` is placed on, its code byte under scale 0.25 for a positive / a negative sign): an exact
#: code, the saturation (480 and exactly 448), a tie to the even code from below and from above, the smallest code, a tie to
#: zero, one; column 8 is a zero of the gate (a signed zero)
PLACED = {
    0: (30.0, 0x6F),
    1: (120.0, 0x7E),
    2: (0.265625, 0x38),
    3: (0.296875, 0x3A),
    4: (2.0**-11, 0x01),
    5: (2.0**-12, 0x00),
    6: (112.0, 0x7E),
    7: (0.25, 0x38),
}
ZERO_COLUMN = 8


def _constructed(rows, device="cpu", amplitude=None, eps=EPS, fill=1.5):
    """Operands whose ``out`` is decided on the host, the decided ``out`` and its code bytes: the columns of ``PLACED`` on their
    targets, column 8 a zero of the gate, every other column on ``fill`` (1.5: the code of 6).  ``amplitude``: the magnitude of
    ``o`` in each row (one per row) instead of 1; ``eps``: the entry's."""
    targets = torch.full((HEAD_DIM,), fill, dtype=torch.float64)
    for column, (target, _) in PLACED.items():
        targets[column] = target
    operands = exact_operands(targets, signs_of(rows, seed=rows), device, scale=0.25, zero_columns=(ZERO_COLUMN,), amplitude=amplitude)
    want_out = decided_out(operands, eps)
    return operands, want_out, static_codes(want_out, operands[3])


#: the exponents e of rows of heads +-2**e at the default eps: far below sqrt(eps) (the head normalizes against eps), around
#: it, and up to the largest magnitude whose sum of squares is finite.  These rows fill with 1.0: 1.5 over the root of the
#: default eps is 1500, half-way between two bf16 values, which no host arithmetic decides
MAGNITUDES = (-56, -20, -10, 20, 56, 60)
#: at the smallest eps the entry accepts (the smallest subnormal fp32): a head of zeros (the root's operand is eps itself),
#: squares that underflow to zero, a subnormal mean, an ordinary head
SMALLEST_EPS = 2.0**-149
AT_SMALLEST_EPS = (None, -80, -64, 3)


def _amplitudes(exponents):
    return torch.tensor([0.0 if e is None else 2.0**e for e in exponents], dtype=FP64)


@pytest.mark.host_only_test
def test_constructed_rows_have_the_stated_bytes_on_the_host():
    """The references against literals: in a row of positive signs the placed columns carry the stated code bytes and the zero
    of the gate the code 0x00; in a row of negative signs the same codes with the sign bit (a negative zero is 0x80); the value
    1.5 is the code of 6 (0x4C); and the builder refuses a target that is not decided."""
    operands, want_out, want_codes = _constructed(3)
    out = want_out.view(3, HEADS, HEAD_DIM)
    codes = want_codes.view(3, HEADS, HEAD_DIM)
    for column, (target, code) in PLACED.items():
        assert bool((out[0, :, column] == target).all()) and bool((out[1, :, column] == -target).all()), column
        assert bool((codes[0, :, column] == code).all()) and bool((codes[1, :, column] == (code | 0x80)).all()), column
    assert bool((out[:, :, ZERO_COLUMN] == 0).all()) and bool((codes[0, :, ZERO_COLUMN] == 0x00).all()) and bool((codes[1, :, ZERO_COLUMN] == 0x80).all())
    assert bool((out[0, :, 9:] == 1.5).all()) and bool((codes[0, :, 9:] == 0x4C).all()) and bool((codes[1, :, 9:] == 0xCC).all())
    signs = operands[0].view(3, HEADS, HEAD_DIM).float()[2]
    assert bool((codes[2, :, 9:] == torch.where(signs[:, 9:] < 0, 0xCC, 0x4C)).all()), "a seeded row: the sign of o is the code's sign bit"
    midway = (1 - 2.0**-9) ** -2 - 1  # an eps that puts every y* of the target 1 half-way between two bf16 values
    with pytest.raises(AssertionError, match="not decided on the host"):
        decided_out(exact_operands(torch.ones(HEAD_DIM, dtype=torch.float64), signs_of(1)), eps=midway)


@pytest.mark.host_only_test
def test_rows_of_other_magnitudes_are_decided_on_the_host():
    """The builder at other magnitudes of ``o``, against literals: a head far below ``sqrt(eps)`` normalizes against ``eps``
    (``2**-56 / sqrt(eps)`` times the target), a head far above it is the target itself; at the smallest ``eps`` a head of
    zeros is zeros, a head whose squares underflow is ``2**-80 / sqrt(eps)`` times the target and a head whose mean is
    subnormal is the target.  The fill of 1.5 is refused where the head normalizes against the default ``eps``."""
    _, out, _ = _constructed(len(MAGNITUDES), amplitude=_amplitudes(MAGNITUDES), fill=1.0)
    out = out.view(len(MAGNITUDES), HEADS, HEAD_DIM).to(FP64)
    assert bool((out[0, :, 9:] == 1000 * 2.0**-56).all()) and bool((out[5, :, 9:].abs() == 1.0).all()) and bool((out[3, :, 0].abs() == 30.0).all())
    _, out, codes = _constructed(len(AT_SMALLEST_EPS), amplitude=_amplitudes(AT_SMALLEST_EPS), eps=SMALLEST_EPS, fill=1.0)
    out, codes = out.view(-1, HEADS, HEAD_DIM), codes.view(-1, HEADS, HEAD_DIM)
    assert not bool((out[0].view(I16) & 0x7FFF).any()) and bool((codes[0] == 0x00).all()), "a head of +0 is +0"
    assert bool((out[1, :, 9:].to(FP64).abs() == 181 * 2.0**-13).all()), "2**-5.5 rounded to bf16"
    assert bool((out[2, :, 9:].to(FP64).abs() == 1.0).all()) and bool((out[3, :, 9:].to(FP64).abs() == 1.0).all())
    with pytest.raises(AssertionError, match="not decided on the host"):
        _constructed(1, amplitude=_amplitudes((-56,)))


@pytest.mark.host_only_test
def test_tree_heads_tell_the_associations_of_the_sum_apart_on_the_host():
    """The constructed heads against a host replay of three associations of the sum of squares (IEEE fp32): the documented tree,
    a thread that adds its eight squares one after another, and the lanes paired at the offsets 8, 4, 2, 1.  ``x`` overflows
    under the documented tree and under the other lane order and stays the largest finite value when a thread adds one after
    another; ``z`` overflows unless the lanes pair in the other order; ``y`` is finite in all three."""
    inf, top = float("inf"), float(torch.finfo(FP32).max)
    heads = tree_heads()
    sums = {name: (head_sum(head), head_sum(head, sequential=True), head_sum(head, offsets=(8, 4, 2, 1))) for name, head in heads.items()}
    assert sums == dict(x=(inf, top, inf), y=(top, top, top), z=(inf, inf, top)), sums
    assert all(bool((head.to(BF16).to(FP64) == head).all()) for head in heads.values()), "every element is a bf16 value"
    assert {name: int((head != 0).sum()) for name, head in heads.items()} == dict(x=9, y=9, z=21)


# ---------------------------------------------------------------------------------------------------------------------------
# host-only: the rendering (what synchronizes -- nothing; what the bytes are made of)
# ---------------------------------------------------------------------------------------------------------------------------
_RENDER_PROBE = textwrap.dedent("""
    import os, sys
    dump, arch = sys.argv[1], sys.argv[2]
    os.environ["CUTE_DSL_DUMP_DIR"] = dump  # read once, at the first cutlass import
    os.environ["CUTE_DSL_KEEP"] = "ptx,cubin"
    os.environ["CUTE_DSL_ARCH"] = arch  # unconditional: an inherited value would render another target
    os.environ["CUDNN_FRONTEND_DISABLE_COMPILED_CACHE"] = "1"
    import cutlass
    import cutlass.cute as cute
    from cutlass.base_dsl.version_info import CUDA_VERSION
    from cutlass.cute.runtime import make_fake_stream
    from cudnn.norm.frost import gated_norm_quant_prefill as entry
    from cudnn.norm.frost.kernel import gated_norm_quant_prefill_f16 as mod

    print("COMPILER", int(CUDA_VERSION.major), int(CUDA_VERSION.minor))
    for spec in sys.argv[3:]:
        before = set(os.listdir(dump))
        heads, eps, bf16 = spec.split("|")
        cfg = entry.make_cfg(int(heads), float(eps), bf16=bf16 == "True", quant="e4m3_static")
        args = [cutlass.Int64(0)] * len(mod.OPERANDS) + [cutlass.Int32(1)]  # the argument types the entry compiles with
        try:
            cute.compile(mod.launch, cfg, *args, make_fake_stream())
        except Exception as error:  # a target the installed compiler flavour does not assemble: reported, the caller decides
            print("REJECTED", spec, type(error).__name__, " ".join(str(error).split())[:400])
            continue
        for name in sorted(set(os.listdir(dump)) - before):
            print("KEPT", spec, name)
    print("COMPILED", arch)
    """)

_UNSERVED = "Unsupported GPU architecture"  # the DSL's message when its compiler flavour has no such target


def _spec(bf16):
    return "|".join(str(v) for v in (HEADS, repr(EPS), bf16))


def _render(tmp_path, arch, specs):
    """Run the probe for ``arch`` in a fresh process (the DSL reads its dump settings once, at the first import); returns the
    compiler's ``(major, minor)``, ``{spec: {suffix: path}}`` and ``{spec: rejection text}``.  The trace-compile has its own
    budget, 900 seconds for the process: a cold first import of the DSL is setup time, never a kernel's."""
    probe = tmp_path / "render_probe.py"  # a FILE, not ``python -c``: the DSL preprocessor re-reads a kernel's source through inspect
    probe.write_text(_RENDER_PROBE)
    dump = tmp_path / "dump"
    dump.mkdir()
    proc = subprocess.run([sys.executable, str(probe), str(dump), arch, *specs], capture_output=True, text=True, timeout=900)
    assert proc.returncode == 0, f"trace-compile for {arch} failed:\n{proc.stdout[-2000:]}\n{proc.stderr[-3000:]}"
    lines = proc.stdout.splitlines()
    assert f"COMPILED {arch}" in lines, proc.stdout[-2000:]
    compiler = tuple(int(v) for v in next(ln for ln in lines if ln.startswith("COMPILER")).split()[1:3])
    kept, rejected = {}, {}
    for ln in lines:
        if ln.startswith("KEPT "):
            _, spec, name = ln.split(" ", 2)
            kept.setdefault(spec, {})[name.rsplit(".", 1)[-1]] = str(dump / name)
        if ln.startswith("REJECTED "):
            _, spec, text = ln.split(" ", 2)
            rejected[spec] = text
    return compiler, kept, rejected


@pytest.mark.host_only_test
@pytest.mark.host_only(100)
@pytest.mark.parametrize("arch, cc", (("sm_100a", (10, 0)), ("sm_103a", (10, 3)), ("sm_107a", (10, 7))))
def test_rendering_has_no_synchronization_and_the_stated_rounding_chain(arch, cc, tmp_path):
    """The kernel compiles for every claimed target under the installed DSL, in both forms, with the properties its text
    states, by presence, absence and order.  SYNCHRONIZATION: none -- no thread-block barrier, no mbarrier, no asynchronous
    copy, no atomic, no dependent-launch control, no shared memory.  THE HEAD TREE: every float product in front of the first
    lane exchange is an explicitly rounded one (a product a compiler may not fuse into the additions of the tree: the sum of
    squares is products rounded once, then additions), and the exchanges are butterflies inside a half-warp with the offsets
    1, 2, 4, 8 in that order -- the association of the sum.  THE ROUNDING CHAIN: ``eps`` as its fp32 bits, the approximate
    reciprocal root and no other root, the reciprocal of the scale as a correctly rounded division with the numerator 1.0 and
    no approximate reciprocal or division, every exchange in front of the first division of the gate (a division's slow path
    is taken per lane: an exchange behind it could miss lanes), every rounding to bf16 in front of every E4M3 convert (the codes are formed from the
    rounded output), and the saturating nearest E4M3 convert alone.  THE FORMS: the symbol carries the form's text; the form
    with ``out`` stores 128-bit vectors and the form without stores none, and the two texts differ in nothing but that store and
    its address.  A target the installed compiler flavour does not assemble is the entry's own typed decline, and the cell says
    so instead of passing."""
    compiler, kept, rejected = _render(tmp_path, arch, [_spec(bf16) for bf16 in (False, True)])
    if rejected:
        assert all(_UNSERVED in text for text in rejected.values()) and cc == (10, 7) and compiler < entry.SM107_MIN_COMPILER, rejected
        pytest.skip(f"the installed DSL compiles with CUDA {compiler[0]}.{compiler[1]}, which does not assemble {arch}: the entry declines it by name")
    arithmetic = {}
    for bf16 in (False, True):
        cfg = _cfg(bf16)
        what = f"{arch} bf16={bf16} (compiler CUDA {compiler[0]}.{compiler[1]})"
        with open(kept[_spec(bf16)]["ptx"]) as text:
            ptx = text.read()
        assert f".entry {SYMBOL}{cfg}_" in ptx, f"{what}: the symbol carries the form"
        lines = [ln.strip() for ln in re.sub(r"//[^\n]*", "", ptx[ptx.index(".entry") :]).splitlines() if ln.strip()]
        has = lambda needle: any(needle in ln for ln in lines)  # noqa: E731
        absent = (
            "bar.sync",
            "barrier",
            "mbarrier",
            "cp.async",
            "tcgen05",
            "atom.",
            "griddepcontrol",
            ".shared",
            "membar",
            "rcp.approx",
            "div.full",
            "div.approx",
        )
        absent += ("rsqrt.approx.ftz", "e5m2")
        present = ("mul.rn.f32", "rsqrt.approx.f32", f"0f{EPS_BITS:08X}", "div.rn.f32", "cvt.rn.bf16x2.f32", "cvt.rn.satfinite.e4m3x2.f32", "st.global.v2.b32")
        assert not [needle for needle in absent if has(needle)], f"{what}: {[needle for needle in absent if has(needle)]} in the rendering"
        assert not [needle for needle in present if not has(needle)], f"{what}: no {[needle for needle in present if not has(needle)]} in the rendering"
        assert not [ln for ln in lines if ln.startswith("sqrt.")], f"{what}: a root besides the approximate reciprocal root"
        exchanges = [(i, ln) for i, ln in enumerate(lines) if "shfl." in ln]
        offsets = [int(re.search(r"shfl\.sync\.bfly\.b32\s+[^,]+,[^,]+,\s*(\d+)\s*,", ln).group(1)) for _, ln in exchanges]
        assert offsets == [1, 2, 4, 8], f"{what}: the exchanges between lanes of the head tree are {offsets}"
        gate_divisions = [i for i, ln in enumerate(lines) if re.match(r"div\.rn\.f32\s+\S+,\s*(?!0f3F800000\b)\S", ln)]
        assert gate_divisions and exchanges[-1][0] < gate_divisions[0], f"{what}: an exchange between lanes stands behind a division of the gate"
        ahead = lines[: exchanges[0][0]]
        fused_or_plain = [ln for ln in ahead if ln.startswith(("fma.", "mul.f32"))]
        assert not fused_or_plain, f"{what}: a product in front of the tree that is not explicitly rounded: {fused_or_plain[:3]}"
        assert any(re.match(r"div\.rn\.f32\s+\S+,\s*0f3F800000\s*,", ln) for ln in lines), f"{what}: the reciprocal of the scale is not 1 / scale"
        to_bf16 = [i for i, ln in enumerate(lines) if "cvt.rn.bf16x2.f32" in ln]
        to_e4m3 = [i for i, ln in enumerate(lines) if "cvt." in ln and "e4m3" in ln]
        assert all("cvt.rn.satfinite.e4m3x2.f32" in lines[i] for i in to_e4m3) and max(to_bf16) < min(
            to_e4m3
        ), f"{what}: a code is formed in front of a rounding to bf16"
        assert has("st.global.v4.b32") == bf16, f"{what}: the 128-bit store of out"
        arithmetic[bf16] = [re.sub(r"%\w+", "%", ln) for ln in lines if "shfl." in ln or re.search(r"\b(fma|mul|add|div|rsqrt|ex2|neg|cvt)\.[a-z0-9.]*f32", ln)]
    assert arithmetic[False] and arithmetic[False] == arithmetic[True], f"{arch}: the two forms differ in their float arithmetic"


# ---------------------------------------------------------------------------------------------------------------------------
# device: the bytes
# ---------------------------------------------------------------------------------------------------------------------------
def _both_forms(dev, operands, eps=EPS):
    """One launch of each form into fresh sentinel-filled outputs: ``({"codes", "out"} of the form with out, {"codes"})`` as
    integers, after the codes of the two forms were compared."""
    full = as_bytes(run(make_entry(dev, bf16=True, eps=eps), operands))
    codes_only = as_bytes(run(make_entry(dev, bf16=False, eps=eps), operands))
    torch.cuda.synchronize()
    assert torch.equal(full["codes"], codes_only["codes"]), "the codes of the two forms differ"
    return full, codes_only


def _assert_same(got, want, label):
    for name, t in want.items():
        bad = int((got[name].reshape(t.shape) != t).sum())
        assert bad == 0, f"{label}: {bad} of {t.numel()} elements of {name} differ"


@pytest.mark.parametrize(
    "rows, form, eps",
    [(1, None, EPS), (3, None, EPS), (58, None, EPS), (65, None, EPS), (1, "one-cta", EPS), (1, "pair", EPS), (3, None, 1e-5)],
    ids=str,
)
def test_bytes_are_those_of_the_fused_decode_step(rows, form, eps):
    """THE CONTRACT.  The fused decode step, in its debug form, on seeded operands: the attention output it normalized is this
    step's ``o``; its gate operand (the rows of a wider slab), its norm weight and its scale are this step's.  Every byte of
    ``out`` and every code byte equal the decode step's, in both forms of this step: at the row counts where the decode step
    picks its two-thread-blocks-per-head form (1 row on a part with an SM per block) and its one-block forms, with each
    thread-block policy forced at 1 row, and at a second ``eps``."""
    dev = _device_or_skip()
    operands, want, pair = decode_twin(dev, rows, seed=11 * rows + 1, eps=eps, form=form)
    if form is not None:
        assert pair == (form == "pair"), "the decode step did not run the thread-block policy the cell names"
    assert operands[1].stride(0) > WIDTH or rows == 1, "the gate operand is served as the rows of the wider slab"
    full, _ = _both_forms(dev, operands, eps)
    _assert_same(full, want, f"rows {rows}, decode form {form or ('pair' if pair else 'one block per head')}, eps {eps}")
    assert_static_codes({"out": full["out"].view(BF16), "codes": full["codes"]}, operands[3], f"rows {rows}")


def test_bytes_are_those_of_the_fused_decode_step_over_eight_draws():
    """The contract over a larger sample: eight further draws of 65 rows (about 3.2 million elements of ``out`` and as many
    codes), one decode entry and one entry of each form.  The comparison holds the last bits of the product chain, the root and
    the gate over its sample, not by construction: a change of one last bit shows in a few elements per million."""
    dev = _device_or_skip()
    step, with_out, codes_only = decode_step(dev), make_entry(dev, bf16=True), make_entry(dev, bf16=False)
    for draw in range(8):
        operands, want, _ = decode_twin(dev, 65, seed=1000 + draw, step=step)
        _assert_same(as_bytes(run(with_out, operands)), want, f"65 rows, draw {draw}")
        _assert_same(as_bytes(run(codes_only, operands)), {"codes": want["codes"]}, f"65 rows, draw {draw}, the form without out")


@pytest.mark.parametrize("rows", (1024, 2051, MAX_ROWS))
def test_tiled_prompt_rows_are_the_decode_steps_bytes(rows):
    """Prompt row counts against the decode step without a reference of that size: the 65 rows of one decode launch tiled to
    1024, 2051 and the ceiling.  Row ``i`` writes the decode step's bytes of row ``i % 65``, in both forms."""
    dev = _device_or_skip()
    (o, z, weight, scale), want, _ = decode_twin(dev, 65, seed=4242)
    index = torch.arange(rows, device=dev) % 65
    full, _ = _both_forms(dev, (o[index], z.reshape(65, WIDTH)[index], weight, scale))
    _assert_same(full, {name: t[index] for name, t in want.items()}, f"{rows} rows tiled from 65")


def test_bytes_are_those_of_the_fused_decode_step_for_every_finite_gate_value():
    """The gate holds an approximate exponential: EVERY finite bf16 value of ``z`` -- both zeros, the subnormals, the values
    whose exponential overflows or underflows -- gives the decode step's bytes (11 rows hold the 65280 patterns)."""
    dev = _device_or_skip()
    z = every_finite_bf16(11)
    operands, want, _ = decode_twin(dev, 11, seed=77, z=z)
    assert torch.equal(operands[1].contiguous().view(I16).cpu(), z.view(I16)), "the gate operand holds the patterns"
    full, _ = _both_forms(dev, operands)
    _assert_same(full, want, "every finite gate value")


@pytest.mark.parametrize("kind", ("random", "structured"))
@pytest.mark.parametrize("rows", (1, 2, 17, 300, 1024))
def test_codes_are_the_static_rule_on_the_rounded_output(rows, kind):
    """Every code byte is the static rule on the bf16 ``out`` the same launch wrote -- one correctly rounded reciprocal of the
    scale, one product, the nearest E4M3 value with ties to the even code -- and the codes of the form without ``out`` are the
    same bytes.  The structured rows keep their decided outputs: a head of zeros, of values whose sum of squares overflows and a
    gate of zeros or of the largest negative magnitude are signed zeros."""
    dev = _device_or_skip()
    operands = make_operands(rows, dev, seed=40 + rows, kind=kind)
    full, _ = _both_forms(dev, operands)
    assert_static_codes({"out": full["out"].view(BF16), "codes": full["codes"]}, operands[3], f"rows {rows} {kind}")
    if kind == "structured":
        out = full["out"].view(rows, HEADS, HEAD_DIM)
        zero_heads = {0: (0,), 1: (1,), 3: (3,), 6: (5, 6)}  # row % 8 -> the heads whose output is signed zeros (the builder's structured rows)
        for r in range(rows):
            for head in zero_heads.get(r % 8, ()):
                assert not bool((out[r, head] & 0x7FFF).any()), f"row {r} head {head}: a signed zero is expected"


@pytest.mark.parametrize("rows", (1, 2, 9))
def test_constructed_rows_are_decided_on_the_host(rows):
    """Rows whose ``out`` is decided on the host -- heads of +-1 under a gate of exactly 32, the weight placing ``out`` on chosen
    bf16 values -- and their codes: exact codes, the saturation at 448, ties to the even code from both sides, the smallest
    code, a tie to zero, signed zeros of the gate.  Every byte of both outputs."""
    dev = _device_or_skip()
    operands, want_out, want_codes = _constructed(rows, dev)
    full, _ = _both_forms(dev, operands)
    _assert_same({name: t.cpu() for name, t in full.items()}, dict(out=want_out.view(I16), codes=want_codes), f"constructed rows {rows}")


@pytest.mark.parametrize("eps, exponents", ((EPS, MAGNITUDES), (SMALLEST_EPS, AT_SMALLEST_EPS)), ids=("magnitudes", "smallest-eps"))
def test_rows_of_other_magnitudes_are_decided_on_the_device(eps, exponents):
    """The constructed rows at other magnitudes of ``o``, every byte of both outputs.  At the default ``eps``: heads of
    ``+-2**e`` from far below ``sqrt(eps)`` to the largest magnitude whose sum of squares is finite.  At the smallest ``eps``
    the entry accepts, a subnormal: a head of zeros (the root's operand is ``eps`` itself), a head whose squares underflow to
    zero, a head whose mean is subnormal, and an ordinary head."""
    dev = _device_or_skip()
    operands, want_out, want_codes = _constructed(len(exponents), dev, amplitude=_amplitudes(exponents), eps=eps, fill=1.0)
    full, _ = _both_forms(dev, operands, eps)
    _assert_same({name: t.cpu() for name, t in full.items()}, dict(out=want_out.view(I16), codes=want_codes), f"heads of 2**{exponents} at eps {eps}")


def test_the_association_of_a_heads_sum_decides_constructed_heads():
    """THE TREE, exactly and without the decode step.  Three constructed heads among random ones (``tree_heads``): ``x`` and
    ``z`` are signed zeros with zero codes and ``y`` keeps its nine values -- which a thread adding its eight squares one after
    another (``x``) or lanes paired in another order (``z``) would turn around.  Each at an even and an odd head of a warp and
    at the first or the last head of the row; the gate of these heads is exactly 32 and every weight is nonzero."""
    dev = _device_or_skip()
    rows = 3
    o, z, weight, scale = make_operands(rows, "cpu", seed=31)
    assert bool((weight != 0).all())
    places = dict(x=((0, 4), (1, 7), (2, HEADS - 1)), y=((0, 5), (1, 8), (2, HEADS - 2)), z=((0, 6), (1, 9), (2, 0)))
    for name, head in tree_heads().items():
        for row, at in places[name]:
            o.view(rows, HEADS, HEAD_DIM)[row, at] = head.to(BF16)
            z.view(rows, HEADS, HEAD_DIM)[row, at] = GATE
    full, _ = _both_forms(dev, tuple(t.to(dev) for t in (o, z, weight, scale)))
    out, codes = full["out"].view(rows, HEADS, HEAD_DIM), full["codes"].view(rows, HEADS, HEAD_DIM)
    nonzero = {name: [int((out[row, at] & 0x7FFF).ne(0).sum()) for row, at in where] for name, where in places.items()}
    assert nonzero == dict(x=[0, 0, 0], y=[9, 9, 9], z=[0, 0, 0]), f"nonzero elements of out per constructed head: {nonzero}"
    assert not any(bool((codes[row, at] & 0x7F).any()) for name in "xz" for row, at in places[name]), "a head of zeros has zero codes"
    assert bool(torch.isfinite(full["out"].view(BF16).float()).all())


def test_a_nan_or_an_infinity_touches_only_its_own_head():
    """A head of ``o`` that holds a NaN has a NaN in every ``out``; a head that holds an infinity has a NaN at that element and
    signed zeros at its other elements (the root of an infinite sum is zero); every other head of the row and every other row
    keeps its bytes.  A non-finite ``z`` touches its own element alone."""
    dev = _device_or_skip()
    rows = 5
    o, z, weight, scale = make_operands(rows, dev, seed=3)
    base, _ = _both_forms(dev, (o, z, weight, scale))
    for value, (row, head, column) in zip((float("nan"), float("inf"), -float("inf")), ((0, 0, 0), (2, 17, 127), (4, 47, 64))):
        changed = o.clone()
        changed.view(rows, HEADS, HEAD_DIM)[row, head, column] = value
        got, _ = _both_forms(dev, (changed, z, weight, scale))
        keep = torch.ones(rows, HEADS, dtype=torch.bool, device=dev)
        keep[row, head] = False
        for name in ("out", "codes"):
            a, b = got[name].view(rows, HEADS, HEAD_DIM), base[name].view(rows, HEADS, HEAD_DIM)
            assert torch.equal(a[keep], b[keep]), f"{value} in o[{row}, {head}, {column}]: a byte of {name} outside the head moved"
        own = got["out"].view(BF16).view(rows, HEADS, HEAD_DIM)[row, head].float()
        beside = torch.arange(HEAD_DIM, device=dev) != column
        assert bool(torch.isnan(own[column])), f"{value} in o[{row}, {head}, {column}]: the element's out is not a NaN"
        if math.isnan(value):
            assert bool(torch.isnan(own).all()), "a NaN in o: an out of its head is not a NaN"
        else:
            assert bool((own[beside] == 0).all()), f"{value} in o[{row}, {head}, {column}]: the head's other elements are not signed zeros"
    changed = z.clone()
    changed.view(rows, HEADS, HEAD_DIM)[1, 5, 9] = float("nan")
    got, _ = _both_forms(dev, (o, changed, weight, scale))
    keep = torch.ones(rows, HEADS, HEAD_DIM, dtype=torch.bool, device=dev)
    keep[1, 5, 9] = False
    for name in ("out", "codes"):
        assert torch.equal(
            got[name].view(rows, HEADS, HEAD_DIM)[keep], base[name].view(rows, HEADS, HEAD_DIM)[keep]
        ), f"a NaN in z moved another element of {name}"
    assert bool(torch.isnan(got["out"].view(BF16).view(rows, HEADS, HEAD_DIM)[1, 5, 9].float()))


def test_operands_bind_as_served():
    """The operands as a prompt pass holds them: either row shape of every slab, ``o`` as the rows of a wider slab and ``z`` as
    one token of every sequence (the row strides are launch arguments), a 0-d scale, and outputs taller than the call -- every
    form writes the bytes of the plain call, and the rows of a taller output past the call's keep their sentinel."""
    dev = _device_or_skip()
    rows = 7
    o, z, weight, scale = make_operands(rows, "cpu", seed=21, kind="structured")
    plain = (o.to(dev), z.to(dev), weight.to(dev), scale.to(dev))
    want, _ = _both_forms(dev, plain)
    k = make_entry(dev, bf16=True)
    served = {
        "headed slabs": (plain[0].view(rows, HEADS, HEAD_DIM), plain[1].view(rows, HEADS, HEAD_DIM), plain[2], plain[3]),
        "o in a wider slab, z one token of a sequence": (rows_of_a_slab(o, dev), kept_token_rows(z, dev), plain[2], plain[3]),
        "z in a wider slab, headed": (plain[0], rows_of_a_slab(z, dev, extra=8).view(rows, HEADS, HEAD_DIM), plain[2], plain[3]),
        "a 0-d scale": (plain[0], plain[1], plain[2], plain[3].reshape(())),
    }
    for what, operands in served.items():
        _assert_same(as_bytes(run(k, operands)), want, what)
    outs = fresh_outputs(rows, dev, True, extra=3)
    headed = dict(codes=outs["codes"].view(rows + 3, HEADS, HEAD_DIM), out=outs["out"].view(rows + 3, HEADS, HEAD_DIM))
    k(*plain, **headed)
    torch.cuda.synchronize()
    got = as_bytes(outs)
    _assert_same({name: t[:rows] for name, t in got.items()}, want, "taller headed outputs")
    assert bool((got["codes"][rows:] == CODES_FILL).all()) and bool((got["out"][rows:] == OUT_FILL).all())
    assert len(k.compiled) == 1, "every binding above is a launch of one compiled kernel"


def test_output_ownership():
    """The entry owns no output and allocates none: a call returns ``(out, codes)`` as the caller's tensors (``out`` is ``None``
    on the form without it), writes exactly the call's rows, and leaves the inputs' bytes as they were."""
    dev = _device_or_skip()
    rows = 4
    operands = make_operands(rows, dev, seed=8)
    before = [t.clone() for t in operands]
    for bf16 in (False, True):
        k = make_entry(dev, bf16=bf16)
        outs = fresh_outputs(rows, dev, bf16, extra=2)
        allocated = None
        for _ in range(2):
            got_out, got_codes = k(*operands, **outs)
            torch.cuda.synchronize()
            assert got_codes is outs["codes"] and got_out is outs.get("out")
            now = torch.cuda.memory_stats(dev)["allocation.all.allocated"]
            assert allocated in (None, now), "a second call allocated device memory"
            allocated = now
        got = as_bytes(outs)
        assert bool((got["codes"][:rows] != CODES_FILL).any()) and bool((got["codes"][rows:] == CODES_FILL).all())
    for t, was in zip(operands, before):
        assert torch.equal(t.view(I16) if t.dtype == BF16 else t, was.view(I16) if was.dtype == BF16 else was), "an input was modified"


def test_one_compile_serves_every_row_count_and_binds_no_operand(monkeypatch):
    """``compile()`` needs no operand and allocates nothing; behind it every row count and every row stride is a launch of the
    ONE compiled kernel (a second trace-compile would raise here), and a row's bytes do not depend on the call it is in."""
    dev = _device_or_skip()
    import cutlass.cute as cute

    k = make_entry(dev, bf16=True)
    allocated = torch.cuda.memory_stats(dev)["allocation.all.allocated"]
    k.compile()
    assert len(k.compiled) == 1 and torch.cuda.memory_stats(dev)["allocation.all.allocated"] == allocated, "compile() allocates nothing"

    def forbidden(*args, **kwargs):
        raise AssertionError("a second trace-compile")

    monkeypatch.setattr(cute, "compile", forbidden)
    k.compile()
    k.compile(3)
    o, z, weight, scale = make_operands(2048, "cpu", seed=70)
    whole = as_bytes(run(k, (o.to(dev), z.to(dev), weight.to(dev), scale.to(dev))))
    torch.cuda.synchronize()
    start = 0
    for rows in (1, 8, 17, 297, 1024):
        part = (rows_of_a_slab(o[start : start + rows], dev), kept_token_rows(z[start : start + rows], dev), weight.to(dev), scale.to(dev))
        _assert_same(as_bytes(run(k, part)), {name: t[start : start + rows] for name, t in whole.items()}, f"one compile, rows {rows} from row {start}")
        start += rows
    assert len(k.compiled) == 1 and len(k.kernel_symbols_for(1)) == 1


def test_compile_declines_a_dsl_below_the_floor_before_the_kernel_is_built(monkeypatch):
    dev = _device_or_skip()
    from cudnn.frost import buffers

    monkeypatch.setattr(buffers, "_DSL_STATE", (True, ("nvidia-cutlass-dsl", "4.7.1")))
    k = make_entry(dev)
    with pytest.raises(NotImplementedError, match="found 4.7.1"):
        k.compile()
    with pytest.raises(NotImplementedError, match="found 4.7.1"):
        run(k, make_operands(1, dev))
    assert not k.compiled


def test_graph_capture_replays_bitwise_with_eager():
    """Launches of both forms captured into one CUDA graph after ``compile()``: the replay is bitwise the eager run, and after
    the operands change IN PLACE the replay is bitwise a fresh eager run on the new values (every operand is a launch
    argument: the graph holds addresses, never values)."""
    dev = _device_or_skip()
    rows = 6
    entries = [make_entry(dev, bf16=bf16) for bf16 in (True, False, True)]
    for k in entries:
        k.compile(rows)
    sets = [make_operands(rows, dev, seed=100 + i, kind="structured" if i == 1 else "random") for i in range(len(entries))]
    outs = [fresh_outputs(rows, dev, k.cfg.BF16_OUT) for k in entries]

    def eager():
        results = [{name: t.clone() for name, t in as_bytes(run(k, operands)).items()} for k, operands in zip(entries, sets)]
        torch.cuda.synchronize()
        return results

    want = eager()
    graph = torch.cuda.CUDAGraph()

    def replay():
        for o in outs:
            for t in as_bytes(o).values():
                t.fill_(0x55)
        graph.replay()
        torch.cuda.synchronize()
        return [as_bytes(o) for o in outs]

    try:
        with torch.cuda.graph(graph):
            for k, operands, o in zip(entries, sets, outs):
                k(*operands, **o)
        for _ in range(3):
            for got, ref in zip(replay(), want):
                _assert_same(got, ref, "graph replay bitwise with eager")
        for i, operands in enumerate(sets):  # new values in the same storage
            for t, fresh in zip(operands, make_operands(rows, dev, seed=500 + i)):
                t.copy_(fresh)
        got_all = [{n: t.clone() for n, t in got.items()} for got in replay()]
        for got, ref in zip(got_all, eager()):
            _assert_same(got, ref, "the replay reads the operands' current values")
    finally:
        graph.reset()


def test_warm_call_allocates_nothing_and_never_synchronizes():
    """The warm path: three calls of each form allocate no device memory, and a call under ``set_sync_debug_mode('error')``
    raises nothing (no device read reaches the host: ``scale`` is never read there)."""
    dev = _device_or_skip()
    rows = 8
    operands = make_operands(rows, dev, seed=81)
    for bf16 in (False, True):
        k = make_entry(dev, bf16=bf16)
        want = {name: t.clone() for name, t in as_bytes(run(k, operands)).items()}
        mine = fresh_outputs(rows, dev, bf16)
        k(*operands, **mine)
        torch.cuda.synchronize()
        allocated = torch.cuda.memory_stats(dev)["allocation.all.allocated"]
        previous = torch.cuda.get_sync_debug_mode()
        torch.cuda.set_sync_debug_mode("error")
        try:
            for _ in range(3):
                k(*operands, **mine)
        finally:
            torch.cuda.set_sync_debug_mode(previous)
        torch.cuda.synchronize()
        assert torch.cuda.memory_stats(dev)["allocation.all.allocated"] == allocated, "a warm call allocated device memory"
        _assert_same(as_bytes(mine), want, "the warm calls' bytes")


def test_warm_entry_rejects_a_bad_binding_before_the_compiled_kernel_is_looked_up():
    """A declined call launches nothing: behind a warm entry every decline of an operand leaves the sentinel bytes of the passed
    outputs, and the entry serves the next call as before."""
    dev = _device_or_skip()
    k = make_entry(dev, bf16=True)
    o, z, weight, scale = operands = make_operands(2, dev)
    want = {name: t.clone() for name, t in as_bytes(run(k, operands)).items()}
    sentinel = fresh_outputs(2, dev, True)
    with pytest.raises(TypeError, match="step: o must be torch.bfloat16"):
        k(o.float(), z, weight, scale, **sentinel)
    with pytest.raises(ValueError, match="every operand must live on one device"):
        k(o, z.cpu(), weight, scale, **sentinel)
    with pytest.raises(ValueError, match=r"step: z must be \[2, 48, 128\] or \[2, 6144\], the rows of o"):
        k(o, z[:1], weight, scale, **sentinel)
    with pytest.raises(ValueError, match="weight must be"):
        k(o, z, weight[:64].contiguous(), scale, **sentinel)
    with pytest.raises(TypeError, match="codes must be torch.float8_e4m3fn"):
        k(*operands, codes=sentinel["codes"].view(U8), out=sentinel["out"])
    with pytest.raises(ValueError, match="out is required"):
        k(*operands, codes=sentinel["codes"])
    with pytest.raises(ValueError, match="at least one row"):
        k(o[:0], z[:0], weight, scale, **sentinel)
    with pytest.raises(NotImplementedError, match=f"at most {MAX_ROWS} rows"):
        tall = torch.zeros(1, WIDTH, dtype=BF16, device=dev).expand(MAX_ROWS + 1, WIDTH)
        k(tall, tall, weight, scale, **sentinel)
    with pytest.raises(NotImplementedError, match="needs weight without the lazy negative bit"):
        k(o, z, torch._neg_view(weight), scale, **sentinel)
    with pytest.raises(ValueError, match="out must not overlap o$"):
        k(o, z, weight, scale, codes=sentinel["codes"], out=o)
    torch.cuda.synchronize()
    got = as_bytes(sentinel)
    assert bool((got["codes"] == CODES_FILL).all()) and bool((got["out"] == OUT_FILL).all()), "a declined warm call wrote an output"
    _assert_same(as_bytes(run(k, operands)), want, "the entry after the declines")


@pytest.mark.parametrize("bf16", (False, True))
@pytest.mark.parametrize("rows", (1, 6, 300))
def test_launch_facts_equal_the_profilers_record_of_a_launch(rows, bf16):
    """One call is ONE kernel launch whose profiler record equals the entry's launch facts: the kernel's name is the entry's
    symbol of the compiled form -- which carries the form's text directly behind the kernel's name -- and grid, block and shared
    memory are the launch shape (one thread block per row, 768 threads, no shared memory).  Before the first compile the entry
    names no symbol."""
    dev = _device_or_skip()
    k = make_entry(dev, bf16=bf16)
    assert k.kernel_symbols_for(rows) == (), "nothing is compiled yet"
    operands = make_operands(rows, dev, seed=95)
    outs = fresh_outputs(rows, dev, bf16)
    record = assert_facts_equal_the_launch(k, lambda: k(*operands, **outs), rows)
    head = SYMBOL + str(k.cfg)
    assert record.name.startswith(head + "_") and len(head) <= 100, record.name
    assert k.kernel_symbols_for(rows) == (record.name,) == k.kernel_symbols_for(MAX_ROWS), "one compiled kernel answers every row count"
    assert k.form_for(rows) == asdict(k.cfg) and k.launch_shape_for(rows) == ((rows, 1, 1), (THREADS, 1, 1), 0)
