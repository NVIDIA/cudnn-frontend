# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The norm pair + quantize decode step (``cudnn.norm.frost.NormPairQuantDecode``): one launch that normalizes two bf16 slabs
(two RMSNorms, each under its own weight) and quantizes their outputs side by side to E4M3 under ONE scale per row.

HOST cells (no device of the served class is needed): the config's plan and its two audit tables, the typed declines of the
constructor and of every operand, the launch-knob opt-out, the order of a launch behind an entry-owned allocation on stand-ins,
the compute-capability and CuTe DSL gates, the launch facts against the configuration arithmetic, the export and the import
boundary, the host references on constructed rows whose bytes are stated as literals, and the kernel's rendering for every
claimed target (what synchronizes and in which order, where the dependent-launch wait and release sit, which instructions form
the rounding chain).

DEVICE cells (a compute capability 10.x part; skipped elsewhere, which is a coverage gap and never a pass): every byte of the codes
and every bit of the scales against the composition the step replaces -- each half through the public RMSNorm decode step, then
the per-row FP8 rule on the two outputs side by side -- at 1 .. 1024 rows; rows decided on the host by construction; ONE scale
over both halves; rows that hold a NaN or an infinity (only their own row is affected); the operands as served (weight shapes,
rows of wider slabs, one tensor as both halves, taller outputs); output ownership; the launch arms (bit-neutral; the wait behind
a predecessor that released early; the release beside a dependent); one compile for every row count; CUDA-graph replay; the warm
path; the order behind a pending allocation on another stream; and the launch facts against the profiler's record of a launch.
"""

import itertools
import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
from contextlib import contextmanager
from dataclasses import asdict, replace

import pytest

torch = pytest.importorskip("torch")
cudnn = pytest.importorskip("cudnn")

from norm_pair_quant_utils import (  # noqa: E402  (the launch arms, the operand builders, the references, the device gate)
    BF16,
    E4M3,
    EPS,
    EPS_BITS,
    FLOOR_BITS,
    FP32,
    GAINS_A,
    GAINS_B,
    HIDDEN,
    LAUNCH_ARM_IDS,
    LAUNCH_ARMS,
    ODD_MAXIMA,
    PLACED_A,
    PLACED_B,
    U8,
    WIDTH,
    _device_or_skip,
    assert_bytes,
    assert_composition,
    constructed_rows,
    e4m3_encode,
    e4m3_values,
    exact_operands,
    exact_signs,
    exact_targets,
    f32,
    kept_token_rows,
    make_entry,
    make_operands,
    quantize_rows,
    row_scales,
    rows_of_a_slab,
)

from cudnn.frost import init_order  # noqa: E402
from cudnn.norm.frost import norm_pair_quant_decode as entry  # noqa: E402
from cudnn.norm.frost.kernel import norm_pair_quant_decode_config as kcfg  # noqa: E402
from init_order_schedules import (  # noqa: E402, F401  (settled_records is a fixture)
    deterministic_fill,
    host_allocations,
    on_device,
    park,
    pooled,
    previous_owner,
    settled_records,
    spans_of,
    stand_ins,
    warm_fills,
)
from launch_records import assert_facts_equal_the_launch  # noqa: E402

pytestmark = [pytest.mark.L0]

MAX_ROWS = kcfg.MAX_ROWS
SYMBOL = "cudnn_kernel_cutlass_frost_norm_pair_quant_"
#: structurally valid widths of a half the entry does not serve: one warp, the next steps around the served width, the limit
UNSERVED_HIDDEN = (256, 512, 4096, 4864, 5376, kcfg.MAX_HIDDEN)
INPUTS = ("a", "b", "weight_a", "weight_b")


def _cfg(arm=(None, None), hidden=HIDDEN, eps=EPS):
    return entry.make_cfg(hidden, eps, pdl=arm[0], pdl_release=arm[1])


# ---------------------------------------------------------------------------------------------------------------------------
# host-only: the plan, the audit tables, the launch knobs
# ---------------------------------------------------------------------------------------------------------------------------
@pytest.mark.host_only_test
def test_served_form_and_its_plan():
    """The served form: 640 threads in 20 full warps, 10240 codes per row, 240 bytes of shared memory; the launch arm's word; the
    form text the kernel symbol carries; at most three thread blocks per SM, so the row ceiling crosses a scheduling wave on every
    served part."""
    cfg = _cfg()
    assert kcfg.SERVED_HIDDEN == (HIDDEN,) and (cfg.THREADS, cfg.WARPS, cfg.WIDTH, cfg.SMEM_BYTES) == (640, 20, 10240, 240)
    assert cfg.CTAS_PER_SM == 3 and MAX_ROWS > cfg.CTAS_PER_SM * 212
    assert [_cfg(arm).LAUNCH_ARM for arm in LAUNCH_ARMS] == ["plain", "wait", "release_wait"]
    assert str(cfg) == f"h{HIDDEN}_plain_eps{EPS_BITS:08x}" and kcfg.eps_bits(EPS) == EPS_BITS
    assert len(SYMBOL + str(_cfg((True, None)))) <= 100, "the form is readable inside the first 100 characters of the symbol"


@pytest.mark.host_only_test
def test_shared_memory_table_and_barrier_ledger():
    """The two tables a reader audits, as data.  TWO shared-memory arrays, one per block reduction: two fp32 slots per warp for
    the pair of row sums and one for the row maximum, together the kernel's shared memory, none refilled inside a launch.  TWO
    issues of the thread-block barrier, one per reduction, each issued once by every thread that takes part in it (the two
    counts are equal)."""
    cfg = _cfg()
    table = kcfg.smem_table(cfg)
    assert [(row["name"], row["elements"], row["bytes"], row["offset"]) for row in table] == [("warp_sums", 40, 160, 0), ("warp_maxima", 20, 80, 160)]
    assert len(kcfg.REDUCTIONS) == len(table) == 2
    for row, reduction in zip(table, kcfg.REDUCTIONS):
        assert (row["dtype"], row["lane_stride_bytes"], row["refilled"]) == ("float32", 4, False)
        assert reduction in row["writers"] and reduction in row["readers"], "each array belongs to one reduction"
    assert table[-1]["offset"] + table[-1]["bytes"] == cfg.SMEM_BYTES == 240
    ledger = kcfg.barrier_ledger(cfg)
    assert list(ledger) == [f"the thread-block barrier of {reduction}" for reduction in kcfg.REDUCTIONS]
    assert all(site == dict(participants=640, issuing_lanes=640) for site in ledger.values())


@pytest.mark.host_only_test
@pytest.mark.parametrize("hidden", (HIDDEN,) + UNSERVED_HIDDEN)
def test_hidden_decides_a_plan_of_full_warps(hidden):
    """Whatever the structurally valid width of a half: full warps, at most 1024 threads, every thread owns eight elements of
    each half, three fp32 slots per warp (two for the pair of sums, one for the maximum) in two arrays that each start at a
    multiple of the allocation alignment behind their predecessor -- so the shared memory is the END of the last array, which
    is more than the words where a warp count leaves a gap between the arrays -- and the thread-block bound fits an SM's threads."""
    cfg = kcfg.validate_cfg(kcfg.Cfg(HIDDEN=hidden, EPS=EPS))
    assert cfg.THREADS * kcfg.VEC == hidden and cfg.THREADS % kcfg.WARP == 0 and 1 <= cfg.WARPS <= 32 and cfg.WIDTH == 2 * hidden
    table, end = kcfg.smem_table(cfg), 0
    assert [row["elements"] for row in table] == [2 * cfg.WARPS, cfg.WARPS] and all(row["bytes"] == 4 * row["elements"] for row in table)
    for row in table:
        assert row["offset"] % kcfg.SLOT_ALIGN_BYTES == 0 and end <= row["offset"] < end + kcfg.SLOT_ALIGN_BYTES, "aligned, behind its predecessor"
        end = row["offset"] + row["bytes"]
    assert cfg.SMEM_BYTES == end == {256: 20, 512: 24, 4096: 192, 4864: 236, 5120: 240, 5376: 260, 8192: 384}[hidden]
    assert 1 <= cfg.CTAS_PER_SM and cfg.CTAS_PER_SM * cfg.THREADS <= kcfg.SM_THREADS
    assert all(site["participants"] == site["issuing_lanes"] == cfg.THREADS for site in kcfg.barrier_ledger(cfg).values())


@pytest.mark.host_only_test
@pytest.mark.parametrize("hidden", (4, 0, -256, 8, 100, HIDDEN + 1, HIDDEN + 8, kcfg.MAX_HIDDEN + 256))
def test_declines_a_hidden_outside_the_structure(hidden):
    with pytest.raises(ValueError, match=r"hidden must be a multiple of 256 in 256 \.\. 8192"):
        make_entry("cpu", hidden=hidden)


@pytest.mark.host_only_test
@pytest.mark.parametrize("hidden", (float(HIDDEN), str(HIDDEN), None, True))
def test_declines_a_hidden_that_is_not_an_int(hidden):
    with pytest.raises(TypeError, match="hidden must be an int"):
        make_entry("cpu", hidden=hidden)


@pytest.mark.host_only_test
@pytest.mark.parametrize("hidden", UNSERVED_HIDDEN)
def test_declines_a_structurally_valid_hidden_it_does_not_serve(hidden):
    with pytest.raises(NotImplementedError, match=rf"serves hidden {HIDDEN} \(validated\); got hidden {hidden}"):
        make_entry("cpu", hidden=hidden)


_EPS_DECLINED = (0.0, -1e-6, float("inf"), float("nan"), 1e-50, 1e39, 10**400, -(10**400), "1e-6", None, True, [1e-6])


@pytest.mark.host_only_test
@pytest.mark.parametrize("eps", _EPS_DECLINED, ids=lambda eps: repr(eps)[:12])
def test_declines_an_eps_that_is_not_a_finite_positive_float(eps):
    """``eps`` is the kernel's fp32 constant: zero, a negative, a non-finite value, a value whose fp32 value is zero or
    infinite, an ``int`` past the range of a ``float`` (of either sign), and a value of another type are declined by name
    (never converted, and never with the conversion's own exception)."""
    with pytest.raises(ValueError, match="eps must be a finite positive float"):
        make_entry("cpu", eps=eps)
    with pytest.raises(ValueError, match="eps must be a finite positive float"):
        kcfg.validate_cfg(kcfg.Cfg(HIDDEN=HIDDEN, EPS=eps))


@pytest.mark.host_only_test
def test_eps_enters_the_form_as_its_fp32_value():
    """An ``int`` is served; two values that round to one fp32 constant are unequal compile keys of one form text (one kernel
    symbol); another fp32 constant is another form text."""
    assert make_entry("cpu", eps=1).cfg.EPS == 1.0 and type(make_entry("cpu", eps=1).cfg.EPS) is float
    near = EPS * (1 + 1e-12)
    assert _cfg(eps=near) != _cfg() and str(_cfg(eps=near)) == str(_cfg())
    assert str(_cfg(eps=1e-5)) != str(_cfg()) and str(_cfg(eps=1e-5)).endswith(f"eps{kcfg.eps_bits(1e-5):08x}")


@pytest.mark.host_only_test
def test_launch_knobs_validate_by_name():
    """``pdl`` ``None`` is off; ``pdl_release`` ``None`` follows ``pdl``; the release needs the wait; a knob is a ``bool`` or
    ``None``.  The form text names the width of a half, the launch arm and the bits of ``eps``, one text per arm."""
    arms = {(None, None): (False, False), (False, None): (False, False), (True, None): (True, True), (True, True): (True, True), (True, False): (True, False)}
    for (pdl, release), (wait, released) in arms.items():
        cfg = _cfg((pdl, release))
        assert (cfg.PDL, cfg.PDL_RELEASE) == (wait, released) and make_entry("cpu", (pdl, release)).cfg == cfg
    assert {str(_cfg(arm)) for arm in LAUNCH_ARMS} == {f"h{HIDDEN}_{arm}_eps{EPS_BITS:08x}" for arm in ("plain", "wait", "release_wait")}
    for pdl in (None, False):
        with pytest.raises(ValueError, match="pdl_release releases dependents in front of this launch's own wait and needs pdl=True"):
            make_entry("cpu", (pdl, True))
    for bad in (1, 0, "yes", 1.0):
        with pytest.raises(TypeError, match="pdl must be a bool or None"):
            make_entry("cpu", (bad, None))
        with pytest.raises(TypeError, match="pdl_release must be a bool or None"):
            make_entry("cpu", (True, bad))
    with pytest.raises(TypeError, match="cfg must be"):
        kcfg.validate_cfg(dict(HIDDEN=HIDDEN, EPS=EPS))
    with pytest.raises(TypeError, match="pdl must be a bool"):
        kcfg.validate_cfg(kcfg.Cfg(HIDDEN=HIDDEN, EPS=EPS, PDL=1, PDL_RELEASE=False))
    with pytest.raises(ValueError, match="pdl_release"):
        kcfg.validate_cfg(kcfg.Cfg(HIDDEN=HIDDEN, EPS=EPS, PDL=False, PDL_RELEASE=True))


@pytest.mark.host_only_test
def test_opt_out_overrides_an_explicit_knob(monkeypatch):
    """``CUDNN_FRONTEND_DISABLE_PDL=1`` reaches this entry, explicit knobs included: the config of ``pdl=True, pdl_release=True``
    IS the plain one, so the plain kernel is the one compiled and launched.  A call is accepted or declined the same way with
    and without the switch: ``pdl_release=True`` alone and a knob of another type are still declined by name."""
    from cudnn.frost import pdl

    monkeypatch.setattr(pdl, "_SEEN", set())
    monkeypatch.setenv(pdl.ENV_DISABLE, "1")
    plain = kcfg.Cfg(HIDDEN=HIDDEN, EPS=EPS)
    assert entry.make_cfg(HIDDEN, EPS, pdl=True, pdl_release=True) == plain and entry.make_cfg(HIDDEN, EPS, pdl=True) == plain
    k = make_entry("cpu", (True, None))
    assert k.cfg == plain and str(k.cfg) == f"h{HIDDEN}_plain_eps{EPS_BITS:08x}" and k.form_for(1) == asdict(plain)
    with pytest.raises(ValueError, match="pdl_release releases dependents in front of this launch's own wait and needs pdl=True"):
        entry.make_cfg(HIDDEN, EPS, pdl_release=True)
    with pytest.raises(TypeError, match="pdl must be a bool or None"):
        entry.make_cfg(HIDDEN, EPS, pdl=1)


# ---------------------------------------------------------------------------------------------------------------------------
# host-only: the typed declines of a call (CPU tensors; nothing is compiled or launched)
# ---------------------------------------------------------------------------------------------------------------------------
def _e4m3(*shape):
    return torch.zeros(*shape, dtype=U8).view(E4M3)


def _host_operands(rows=3, own=True, extra_rows=0):
    """Served CPU operands of ``rows`` rows: the four inputs and (``own``) caller-owned ``codes`` and ``scales``."""
    ops = dict(
        a=torch.zeros(rows, HIDDEN, dtype=BF16),
        b=torch.zeros(rows, HIDDEN, dtype=BF16),
        weight_a=torch.zeros(HIDDEN, dtype=BF16),
        weight_b=torch.zeros(HIDDEN, dtype=BF16),
    )
    if own:
        ops["codes"] = _e4m3(rows + extra_rows, WIDTH)
        ops["scales"] = torch.zeros(rows + extra_rows, 1, dtype=FP32)
    return ops


def _call(ops):
    """The operands of a call in order: the four inputs, then the outputs that are present (``None`` otherwise)."""
    return ops["a"], ops["b"], ops["weight_a"], ops["weight_b"], ops.get("codes"), ops.get("scales")


def _check(ops, **kw):
    return entry.check_support(_cfg(), *_call(ops), **kw)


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


@pytest.mark.host_only_test
def test_served_operands_pass_the_host_checks():
    """What the entry serves, on the host: every row count band, caller-owned or entry-owned outputs, taller outputs, both
    weight shapes, either half or both as the rows of a wider slab (a row stride that is whole 16-byte vectors) or as one token
    of every sequence, one tensor as both halves, a repeated row (stride 0), ONE row of a slab of any row stride, and every
    operand at the smallest alignment its accesses need."""
    for rows in (1, 3, MAX_ROWS):
        for own in (True, False):
            for extra in (0, 5):
                for cc in ((10, 0), (10, 3), (10, 7)):
                    assert _check(_host_operands(rows, own, extra), device_cc=cc) == rows
    ops = _host_operands()
    assert _check(dict(ops, weight_a=ops["weight_a"].reshape(1, HIDDEN), weight_b=ops["weight_b"].reshape(1, HIDDEN)), device_cc=(10, 0)) == 3
    slab, kept = rows_of_a_slab(ops["a"], "cpu"), kept_token_rows(ops["b"], "cpu")
    assert slab.stride(0) == HIDDEN + 24 and kept.stride(0) == 3 * HIDDEN
    for halves in (dict(a=slab), dict(b=slab), dict(a=slab, b=kept), dict(b=kept)):
        assert _check(dict(ops, **halves), device_cc=(10, 0)) == 3, sorted(halves)
    assert _check(dict(ops, b=ops["a"]), device_cc=(10, 0)) == 3, "one tensor as both halves"
    assert _check(dict(ops, a=torch.zeros(1, HIDDEN, dtype=BF16).expand(3, HIDDEN)), device_cc=(10, 0)) == 3, "a repeated row"
    odd = torch.zeros(4, HIDDEN + 3, dtype=BF16)[:1, :HIDDEN]
    assert _check(dict(_host_operands(1), a=odd, b=odd), device_cc=(10, 0)) == 1, "one row has no row stride"
    least = dict(
        a=_at_offset(BF16, (3, HIDDEN), 0),
        b=_at_offset(BF16, (3, HIDDEN), 0),
        weight_a=_at_offset(BF16, (HIDDEN,), 0),
        weight_b=_at_offset(BF16, (HIDDEN,), 0),
        codes=_at_offset(E4M3, (3, WIDTH), 8),
        scales=_at_offset(FP32, (3, 1), 4),
    )
    assert _check(least, device_cc=(10, 0)) == 3
    assert entry.check_binding(_cfg((True, None)), *_call(_host_operands(own=False))) == 3


def _mutations():
    """``{name: (operands, exception type, message pattern)}``: ONE change per decline of a call."""
    base = _host_operands()
    wide = torch.zeros(3, 2 * HIDDEN, dtype=BF16)
    off_vector = torch.zeros(3, HIDDEN + 4, dtype=BF16)[:, :HIDDEN]
    raw = torch.zeros(2 * 3 * WIDTH + 64, dtype=U8)  # ONE byte buffer under an input and an output
    half_on_raw = raw[: 3 * HIDDEN * 2].view(BF16).reshape(3, HIDDEN)
    weight_on_raw = raw[: HIDDEN * 2].view(BF16)
    codes_on_raw = raw[1024 : 1024 + 3 * WIDTH].view(E4M3).reshape(3, WIDTH)
    scales_on_raw = raw[64:76].view(FP32).reshape(3, 1)
    a_shape, b_shape = rf"step: a must be \[rows, {HIDDEN}\]", rf"step: b must be \[3, {HIDDEN}\], the rows of a"
    weight_shape = rf"must be \[{HIDDEN}\] or \[1, {HIDDEN}\]"
    codes_shape, scales_shape = rf"codes must be \[>= 3, {WIDTH}\]", r"scales must be \[>= 3, 1\]"
    return {
        "a-missing": (dict(base, a=None), TypeError, "step: a must be a torch.Tensor"),
        "a-not-a-tensor": (dict(base, a=[[0.0] * HIDDEN]), TypeError, "step: a must be a torch.Tensor"),
        "b-not-a-tensor": (dict(base, b=bytearray(8)), TypeError, "step: b must be a torch.Tensor"),
        "weight_a-not-a-tensor": (dict(base, weight_a=1.0), TypeError, "weight_a must be a torch.Tensor"),
        "weight_b-missing": (dict(base, weight_b=None), TypeError, "weight_b must be a torch.Tensor"),
        "codes-not-a-tensor": (dict(base, codes=bytearray(8)), TypeError, "codes must be a torch.Tensor"),
        "scales-not-a-tensor": (dict(base, scales=1.0), TypeError, "scales must be a torch.Tensor"),
        "a-fp32": (dict(base, a=base["a"].float()), TypeError, "step: a must be torch.bfloat16"),
        "a-fp16": (dict(base, a=base["a"].half()), TypeError, "step: a must be torch.bfloat16"),
        "b-fp32": (dict(base, b=base["b"].float()), TypeError, "step: b must be torch.bfloat16"),
        "weight_a-fp32": (dict(base, weight_a=base["weight_a"].float()), TypeError, "weight_a must be torch.bfloat16"),
        "weight_b-fp16": (dict(base, weight_b=base["weight_b"].half()), TypeError, "weight_b must be torch.bfloat16"),
        "codes-uint8": (dict(base, codes=base["codes"].view(U8)), TypeError, "codes must be torch.float8_e4m3fn"),
        "codes-e5m2": (dict(base, codes=base["codes"].view(torch.float8_e5m2)), TypeError, "codes must be torch.float8_e4m3fn"),
        "scales-fp64": (dict(base, scales=base["scales"].double()), TypeError, "scales must be torch.float32"),
        "scales-bf16": (dict(base, scales=base["scales"].to(BF16)), TypeError, "scales must be torch.float32"),
        "a-1d": (dict(base, a=base["a"].reshape(-1)), ValueError, a_shape),
        "a-3d": (dict(base, a=base["a"].reshape(1, 3, HIDDEN)), ValueError, a_shape),
        "a-other-width": (dict(base, a=torch.zeros(3, 4096, dtype=BF16)), ValueError, a_shape),
        "zero-rows": (dict(base, a=base["a"][:0], b=base["b"][:0]), ValueError, "at least one row"),
        "b-other-row-count": (dict(base, b=torch.zeros(2, HIDDEN, dtype=BF16)), ValueError, b_shape),
        "b-other-width": (dict(base, b=torch.zeros(3, 4096, dtype=BF16)), ValueError, b_shape),
        "b-1d": (dict(base, b=base["b"].reshape(-1)), ValueError, b_shape),
        "rows-above-the-ceiling": (_host_operands(MAX_ROWS + 1, own=False), NotImplementedError, f"at most {MAX_ROWS} rows per call; got {MAX_ROWS + 1}"),
        "weight_a-other-width": (dict(base, weight_a=torch.zeros(4096, dtype=BF16)), ValueError, "weight_a " + weight_shape),
        "weight_a-3d": (dict(base, weight_a=torch.zeros(1, 1, HIDDEN, dtype=BF16)), ValueError, "weight_a " + weight_shape),
        "weight_b-two-rows": (dict(base, weight_b=torch.zeros(2, HIDDEN, dtype=BF16)), ValueError, "weight_b " + weight_shape),
        "codes-too-few-rows": (dict(base, codes=base["codes"][:2]), ValueError, codes_shape),
        "codes-one-half-wide": (dict(base, codes=_e4m3(3, HIDDEN)), ValueError, codes_shape),
        "codes-1d": (dict(base, codes=base["codes"].reshape(-1)), ValueError, codes_shape),
        "scales-too-few-rows": (dict(base, scales=base["scales"][:2]), ValueError, scales_shape),
        "scales-1d": (dict(base, scales=base["scales"].reshape(-1)), ValueError, scales_shape),
        "scales-two-columns": (dict(base, scales=torch.zeros(3, 2, dtype=FP32)), ValueError, scales_shape),
        "a-last-axis-strided": (dict(base, a=wide[:, ::2]), NotImplementedError, r"needs a contiguous along its last axis.*got strides \(10240, 2\)"),
        "b-last-axis-strided": (dict(base, b=wide[:, ::2]), NotImplementedError, r"needs b contiguous along its last axis.*got strides \(10240, 2\)"),
        "a-row-stride-not-whole-vectors": (dict(base, a=off_vector), ValueError, r"step: a stride\[0\] = 5124 elements must be a multiple of 8"),
        "b-row-stride-not-whole-vectors": (dict(base, b=off_vector), ValueError, r"step: b stride\[0\] = 5124 elements must be a multiple of 8"),
        "weight_a-not-contiguous": (
            dict(base, weight_a=torch.zeros(2 * HIDDEN, dtype=BF16)[::2]),
            NotImplementedError,
            r"needs weight_a contiguous.*got strides \(2,\)",
        ),
        "weight_b-not-contiguous": (
            dict(base, weight_b=torch.zeros(2 * HIDDEN, dtype=BF16)[::2]),
            NotImplementedError,
            r"needs weight_b contiguous.*got strides \(2,\)",
        ),
        "codes-not-contiguous": (dict(base, codes=_e4m3(3, 2 * WIDTH)[:, ::2]), NotImplementedError, r"needs codes contiguous.*got strides"),
        "scales-not-contiguous": (dict(base, scales=torch.zeros(3, 2, dtype=FP32)[:, ::2]), NotImplementedError, r"needs scales contiguous.*got strides"),
        "a-misaligned": (dict(base, a=_at_offset(BF16, (3, HIDDEN), 8)), ValueError, "step: a must start at a 16-byte aligned address"),
        "b-misaligned": (dict(base, b=_at_offset(BF16, (3, HIDDEN), 8)), ValueError, "step: b must start at a 16-byte aligned address"),
        "weight_a-misaligned": (dict(base, weight_a=_at_offset(BF16, (HIDDEN,), 8)), ValueError, "weight_a must start at a 16-byte aligned address"),
        "weight_b-misaligned": (dict(base, weight_b=_at_offset(BF16, (HIDDEN,), 4)), ValueError, "weight_b must start at a 16-byte aligned address"),
        "codes-misaligned": (dict(base, codes=_at_offset(E4M3, (3, WIDTH), 4)), ValueError, "codes must start at a 8-byte aligned address"),
        "scales-misaligned": (dict(base, scales=_at_offset(FP32, (3, 1), 2)), ValueError, "scales must start at a 4-byte aligned address"),
        "codes-overlaps-a": (dict(base, a=half_on_raw, codes=codes_on_raw), ValueError, "codes must not overlap a$"),
        "codes-overlaps-b": (dict(base, b=half_on_raw, codes=codes_on_raw), ValueError, "codes must not overlap b$"),
        "codes-overlaps-weight_a": (dict(base, weight_a=weight_on_raw, codes=codes_on_raw), ValueError, "codes must not overlap weight_a"),
        "codes-overlaps-weight_b": (dict(base, weight_b=weight_on_raw, codes=codes_on_raw), ValueError, "codes must not overlap weight_b"),
        "scales-overlaps-a": (dict(base, a=half_on_raw, scales=scales_on_raw), ValueError, "scales must not overlap a$"),
        "scales-overlaps-b": (dict(base, b=half_on_raw, scales=scales_on_raw), ValueError, "scales must not overlap b$"),
        "scales-overlaps-weight_a": (dict(base, weight_a=weight_on_raw, scales=scales_on_raw), ValueError, "scales must not overlap weight_a"),
        "scales-overlaps-weight_b": (dict(base, weight_b=weight_on_raw, scales=scales_on_raw), ValueError, "scales must not overlap weight_b"),
        "scales-overlaps-codes": (
            dict(base, codes=raw[: 3 * WIDTH].view(E4M3).reshape(3, WIDTH), scales=raw[WIDTH : WIDTH + 12].view(FP32).reshape(3, 1)),
            ValueError,
            "codes must not overlap scales",
        ),
    }


@pytest.mark.host_only_test
@pytest.mark.parametrize("name", sorted(_mutations()))
def test_typed_declines_name_the_operand(name):
    """One mutation per decline: the type, and a message that names the operand.  Every decline is raised by host metadata
    arithmetic, before any DSL import, compile or launch."""
    ops, error, pattern = _mutations()[name]
    with pytest.raises(error, match=pattern):
        _check(ops, device_cc=(10, 0))
    with pytest.raises(error, match=pattern):
        entry.check_binding(_cfg(), *_call(ops))


@pytest.mark.host_only_test
@pytest.mark.parametrize("name", INPUTS + entry.OUTPUT_SLOTS)
def test_declines_a_view_whose_lazy_negative_bit_is_set(name):
    """A launch reads and writes the bytes at an operand's address, and the values of a view with torch's lazy negative bit are
    the NEGATION of those bytes: the kernel would read the opposite sign of such an input (a weight stored as ``+1`` whose view
    reads ``-1`` would multiply by 2 where the caller's tensor says 0), and the caller would read the opposite sign of what the
    launch stored into such an output.  Every operand declines the view by name, in front of the compile, the allocation and the
    launch; the tensor of the same address, shape, strides and dtype without the bit is served, and so is the view resolved to a
    tensor of its own.  ``scales`` is the view a public operation returns -- ``.imag`` of a conjugated complex tensor, contiguous
    at one row; no complex dtype has bf16 or E4M3 parts, so the other operands take the bit from the view operation behind it."""
    rows = 1 if name == "scales" else 3
    ops = _host_operands(rows)
    if name == "scales":
        z = torch.ones((1, 1), dtype=torch.complex64)
        plain, lazy = torch.view_as_real(z)[..., 1], z.conj().imag
    else:
        plain = ops[name]
        lazy = torch._neg_view(plain)
    assert lazy.is_neg() and not lazy.is_conj() and not plain.is_neg() and lazy.is_contiguous()
    assert (lazy.data_ptr(), lazy.dtype, lazy.shape, lazy.stride()) == (plain.data_ptr(), plain.dtype, plain.shape, plain.stride())
    served, declined = dict(ops, **{name: plain}), dict(ops, **{name: lazy})
    assert entry.check_binding(_cfg(), *_call(served)) == rows and _check(served, device_cc=(10, 0)) == rows, "the same bytes without the bit"
    if plain.dtype != E4M3:  # torch does not negate E4M3: a view of it with the bit cannot even be read back
        plain.fill_(1.0)
        assert torch.equal(lazy.float(), -plain.float()), "the view's values are the negation of the stored ones"
        resolved = lazy.resolve_neg()
        assert not resolved.is_neg() and entry.check_binding(_cfg(), *_call(dict(ops, **{name: resolved}))) == rows, "the view resolved to a tensor of its own"
    pattern = f"needs {name} without the lazy negative bit"
    with pytest.raises(NotImplementedError, match=pattern):
        entry.check_binding(_cfg(), *_call(declined))
    with pytest.raises(NotImplementedError, match=pattern):
        _check(declined, device_cc=(10, 0))
    k = make_entry("cpu")
    with pytest.raises(NotImplementedError, match=pattern):
        k(*_call(declined))
    assert not k.compiled and not k.buffers, "declined in front of the compile, the allocation and the launch"
    with pytest.raises(NotImplementedError, match="CUDA devices only"):  # the checks passed: the next gate is the device's
        k(*_call(served))


@pytest.mark.host_only_test
def test_only_the_live_rows_of_an_output_count_as_written():
    """The overlap rule follows what a launch touches: the rows of a taller output past the call's rows may share bytes with
    another operand; its live rows may not.  A half that is the rows of a wider slab counts with the bounds of its view: an
    output laid between two of its rows is declined."""
    raw = torch.zeros(8 * WIDTH, dtype=U8)
    codes = raw.view(E4M3).reshape(8, WIDTH)
    scales_past = raw[5 * WIDTH : 5 * WIDTH + 12].view(FP32).reshape(3, 1)
    scales_live = raw[2 * WIDTH : 2 * WIDTH + 12].view(FP32).reshape(3, 1)
    inputs = _call(_host_operands(own=False))[:4]
    assert entry.check_binding(_cfg(), *inputs, codes, scales_past) == 3
    with pytest.raises(ValueError, match="codes must not overlap scales"):
        entry.check_binding(_cfg(), *inputs, codes, scales_live)
    slab = torch.zeros(3, HIDDEN + 24, dtype=BF16)
    between = slab[1, HIDDEN : HIDDEN + 6].view(FP32).reshape(3, 1)  # the padding columns behind row 1 of the slab
    with pytest.raises(ValueError, match="scales must not overlap b$"):
        entry.check_binding(_cfg(), inputs[0], slab[:, :HIDDEN], inputs[2], inputs[3], _e4m3(3, WIDTH), between)


@pytest.mark.host_only_test
def test_operands_that_only_touch_are_served():
    """The overlap rule is one of half-open byte ranges: an output that starts at the byte where another operand ends shares no
    byte with it.  ``a``, ``codes`` and ``scales`` laid back to back in ONE buffer bind; the same ``scales`` moved one row down
    into the live codes is declined."""
    rows = 3
    raw = torch.zeros(rows * HIDDEN * 2 + rows * WIDTH + 4 * rows, dtype=U8)
    a = raw[: rows * HIDDEN * 2].view(BF16).reshape(rows, HIDDEN)
    codes = raw[rows * HIDDEN * 2 : rows * HIDDEN * 2 + rows * WIDTH].view(E4M3).reshape(rows, WIDTH)
    scales = raw[rows * HIDDEN * 2 + rows * WIDTH :].view(FP32).reshape(rows, 1)
    assert a.data_ptr() + 2 * a.numel() == codes.data_ptr() and codes.data_ptr() + codes.numel() == scales.data_ptr()
    ops = _host_operands(own=False)
    assert entry.check_binding(_cfg(), a, ops["b"], ops["weight_a"], ops["weight_b"], codes, scales) == rows
    inside = raw[rows * HIDDEN * 2 + rows * WIDTH - 4 : rows * HIDDEN * 2 + rows * WIDTH + 8].view(FP32).reshape(rows, 1)
    with pytest.raises(ValueError, match="must not overlap"):
        entry.check_binding(_cfg(), a, ops["b"], ops["weight_a"], ops["weight_b"], codes, inside)


@pytest.mark.host_only_test
def test_binding_check_requires_every_operand_on_the_given_device():
    ops = _host_operands()
    with pytest.raises(ValueError, match="every operand must live on one device, the entry's.*a is on cpu"):
        entry.check_binding(_cfg(), *_call(ops)[:4], device=torch.device("cuda", 0))
    with pytest.raises(ValueError, match="every operand must live on one device, a's.*scales is on meta"):
        entry.check_binding(_cfg(), *_call(ops)[:5], torch.zeros(3, 1, device="meta"))  # no device given: the operands share a's
    with pytest.raises(ValueError, match="every operand must live on one device, a's.*weight_b is on meta"):
        entry.check_binding(_cfg(), ops["a"], ops["b"], ops["weight_a"], torch.zeros(HIDDEN, dtype=BF16, device="meta"))
    assert entry.check_binding(_cfg(), *_call(ops), device="cpu") == 3


@pytest.mark.host_only_test
def test_declines_an_operand_that_overlaps_an_entry_owned_output():
    """An output the call does not pass is the entry's own buffer of the row count, and a tensor an earlier call returned can come
    back as an operand: a ``scales`` laid inside the entry-owned ``codes``, and the entry-owned ``codes`` coming back as the
    half ``a``, are declined by name BEFORE the compile and the launch; with both outputs passed the same binding is checked like
    any other.  A CPU entry: nothing compiles."""
    k = make_entry("cpu")
    inputs = _call(_host_operands(own=False))[:4]
    owned = k.outputs(3)
    assert tuple(owned["codes"].shape) == (3, WIDTH) and owned["codes"].dtype == E4M3
    assert tuple(owned["scales"].shape) == (3, 1) and owned["scales"].dtype == FP32
    assert owned is not k.outputs(3) and owned["codes"] is k.outputs(3)["codes"], "a copy of the entry's table, the same tensors"
    inside_codes = owned["codes"].view(U8).reshape(-1)[WIDTH : WIDTH + 12].view(FP32).reshape(3, 1)
    with pytest.raises(ValueError, match="the entry-owned codes must not overlap scales.*pass a caller-owned output"):
        k(*inputs, scales=inside_codes)
    with pytest.raises(ValueError, match="codes must not overlap scales"):
        k(*inputs, owned["codes"], inside_codes)
    fed_back = owned["codes"].view(U8).reshape(-1).view(BF16).reshape(3, HIDDEN)  # the codes a call returned, as the half a
    with pytest.raises(ValueError, match="the entry-owned codes must not overlap a .*pass a caller-owned output"):
        k(fed_back, *inputs[1:])
    with pytest.raises(NotImplementedError, match="CUDA devices only"):  # the checks passed: the next gate is the device's
        k(*inputs)
    assert not k.compiled


@pytest.mark.host_only_test
def test_compile_and_outputs_decline_a_bad_row_count():
    k = make_entry("cpu")
    for method in (k.compile, k.outputs):
        for rows in (1.0, "1", True):
            with pytest.raises(TypeError, match="rows must be an int"):
                method(rows)
        for rows in (0, -3):
            with pytest.raises(ValueError, match="rows must be at least 1"):
                method(rows)
        with pytest.raises(NotImplementedError, match=f"at most {MAX_ROWS} rows per call; got {MAX_ROWS + 1}"):
            method(MAX_ROWS + 1)
    with pytest.raises(TypeError, match="rows must be an int"):
        k.outputs(None)
    for rows in (None, 3):
        with pytest.raises(NotImplementedError, match="CUDA devices only"):
            k.compile(rows)
    assert not k.compiled and not k.buffers, "a declined compile allocates nothing"


# ---------------------------------------------------------------------------------------------------------------------------
# host-only: the order of a launch behind an entry-owned allocation (cudnn.frost.init_order), on stand-ins
# ---------------------------------------------------------------------------------------------------------------------------
@pytest.mark.host_only_test
def test_the_entry_owned_pair_is_recorded_before_a_launch_can_find_it(monkeypatch):
    """The record of a pair's allocation, on stand-ins (no device): both tensors are allocated and only THEN one event is
    recorded on the stream that is current at that moment, with the whole byte range of each, BEFORE the entry holds the pair.
    A second ``outputs`` of the row count allocates and records nothing; another row count is another record.  The records are
    the device's, one object for every entry.  What a launch is ordered by is the live rows of its resolved outputs."""
    s = stand_ins(monkeypatch)
    dev = torch.device("cuda", 5)
    host_allocations(monkeypatch, dev, s.calls)
    k = make_entry(dev)
    assert k._pending is init_order.pending_of(dev) and make_entry(dev, (True, None))._pending is k._pending
    held, real = [], init_order.record
    monkeypatch.setattr(init_order, "record", lambda pending, tensors: (held.append(dict(k.buffers)), real(pending, tensors)))
    pair = k.outputs(3)
    assert s.calls == [("empty", (3, WIDTH)), ("empty", (3, 1)), ("enter", dev), ("record", 100), ("leave", dev)]
    assert held == [{}], "the record is made before the entry holds the pair"
    ((_, handle, spans),) = k._pending.values()
    assert handle == 100 and spans == spans_of(pair.values())
    s.calls.clear()
    assert k.outputs(3)["codes"] is pair["codes"] and not s.calls and len(k._pending) == 1, "allocated and recorded once"
    k.outputs(5)
    assert [c[0] for c in s.calls] == ["empty", "empty", "enter", "record", "leave"] and len(k._pending) == 2
    codes, scales = _e4m3(9, WIDTH), torch.zeros(9, 1, dtype=FP32)
    assert k._launch_writes(3, dict(codes=codes, scales=scales)) == (
        (codes.data_ptr(), codes.data_ptr() + 3 * WIDTH),
        (scales.data_ptr(), scales.data_ptr() + 12),
    )


@pytest.mark.host_only_test
def test_a_call_orders_its_launch_behind_a_pending_record_over_the_outputs_it_writes(monkeypatch):
    """The wiring, on stand-ins with the launch intercepted (no device): IN FRONT of the launch and on the LAUNCH stream, a call
    is ordered behind a pending record over the bytes of an output it writes -- passed, or the entry's own -- and behind none
    over an operand it only reads (the two halves, the two weights); without a record nothing but the launch happens."""
    s = stand_ins(monkeypatch)
    k = make_entry("cpu")
    k.compiled[k.key()] = lambda *args: s.calls.append(("launch", int(args[-1])))
    ops = _host_operands()
    inputs = _call(ops)[:4]

    def ordering_of_a_call(over=None, **outs):
        k._pending.clear()
        event = s.Event(False)
        if over is not None:
            k._pending[0] = (event, 7, spans_of((over,)))
        s.calls.clear()
        k(*inputs, **outs)
        return [c for c in s.calls if c[0] in ("wait_event", "launch")], [("wait_event", 100, event), ("launch", 100)]

    for name in ("codes", "scales"):
        got, ordered = ordering_of_a_call(ops[name], codes=ops["codes"], scales=ops["scales"])
        assert got == ordered, f"a record over the passed {name}"
        got, ordered = ordering_of_a_call(k.outputs(3)[name])
        assert got == ordered, f"a record over the entry-owned {name}"
        got, ordered = ordering_of_a_call(k.outputs(3)[name], **{name: k.outputs(3)[name]})
        assert got == ordered, f"a record over the entry-owned {name} passed back"
    for name in INPUTS:
        assert ordering_of_a_call(ops[name])[0] == [("launch", 100)], f"{name} is only read"
    assert ordering_of_a_call()[0] == [("launch", 100)] and s.calls == [("launch", 100)], "without a record: the launch alone"


@pytest.mark.host_only_test
def test_a_declined_call_compile_or_outputs_allocates_nothing_and_leaves_no_record(monkeypatch):
    """A decline touches nothing, on stand-ins (no device).  Whatever declines a call or a ``compile(rows)`` that would use an
    entry-owned pair -- a part the kernel does not serve, a DSL gate, a binding check, the row count, a host device -- runs IN
    FRONT of the pair's allocation: the entry holds no pair, nothing was allocated and the device has no record.  A
    ``compile(rows)`` that is not declined allocates the pair of that row count and records it; ``compile()`` allocates nothing."""
    from cudnn.frost import buffers

    s = stand_ins(monkeypatch)
    dev, part = torch.device("cuda", 5), [(10, 0)]
    host_allocations(monkeypatch, dev, s.calls)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: part[0])
    plain = _call(_host_operands(own=False))[:4]
    served = on_device(dev, *plain)
    tall = on_device(dev, torch.zeros(MAX_ROWS + 1, HIDDEN, dtype=BF16), torch.zeros(MAX_ROWS + 1, HIDDEN, dtype=BF16), *plain[2:])
    fp32 = on_device(dev, plain[0], torch.zeros(3, HIDDEN), *plain[2:])
    missing, old = (False, None), (True, ("nvidia-cutlass-dsl", "4.7.1"))
    declines = (  # what declines: the entry's device, the part, the DSL state, the operands, the decline
        ("a part the kernel does not serve", dev, (8, 0), missing, served, NotImplementedError, r"this device is 8\.0"),
        ("another line's part", dev, (12, 0), missing, served, NotImplementedError, r"this device is 12\.0"),
        ("a missing DSL", dev, (10, 0), missing, served, NotImplementedError, "the CuTe DSL is not installed"),
        ("a DSL below the floor", dev, (10, 3), old, served, NotImplementedError, r"found 4\.7\.1"),
        ("the row count", dev, (10, 0), missing, tall, NotImplementedError, f"at most {MAX_ROWS} rows"),
        ("a dtype", dev, (10, 0), missing, fp32, TypeError, "step: b must be torch.bfloat16"),
        ("a host device", "cpu", (10, 0), missing, plain, NotImplementedError, "CUDA devices only"),
    )
    for what, device, cc, dsl, operands, error, match in declines:
        part[0] = cc
        monkeypatch.setattr(buffers, "_DSL_STATE", dsl)
        k = make_entry(device)
        s.calls.clear()
        with pytest.raises(error, match=match):
            k(*operands)
        assert not k.buffers and not k.compiled and not s.calls and not init_order.pending_of(dev), f"a call declined by {what} allocated or recorded"
        if what not in ("the row count", "a dtype"):  # those two are declines of a call's operands
            with pytest.raises(error, match=match):
                k.compile(3)
            assert not k.buffers and not k.compiled and not s.calls and not init_order.pending_of(dev), f"a compile declined by {what} allocated or recorded"
    k = make_entry(dev)
    with pytest.raises(NotImplementedError, match=f"at most {MAX_ROWS} rows"):
        k.outputs(MAX_ROWS + 1)
    assert not k.buffers and not s.calls and not k._pending, "an outputs declined by the row count allocated or recorded"
    k.compiled[k.key()] = None  # a compiled entry: no gate is asked again
    k.compile()
    assert not k.buffers and not s.calls and not k._pending, "a compile without a row count allocates nothing"
    k.compile(3)
    assert [c[0] for c in s.calls] == ["empty", "empty", "enter", "record", "leave"] and len(k._pending) == 1 and set(k.buffers) == {3}


@pytest.mark.host_only_test
def test_compile_and_launch_run_under_the_entrys_device(monkeypatch):
    """The device is implicit state like the stream: the trace-compile, and a call's whole launch step -- the entry-owned pair, the
    launch stream, the order behind a pending allocation, the launch -- run inside the scope of the ENTRY's device and leave it
    again.  On stand-ins, with the compile and the launch intercepted (no device): an entry for a CUDA ordinal nobody made
    current."""
    cute = pytest.importorskip("cutlass.cute")
    s = stand_ins(monkeypatch)
    dev = torch.device("cuda", 5)
    host_allocations(monkeypatch, dev, s.calls)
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
    k = make_entry(dev)
    operands = on_device(dev, *_call(_host_operands(own=False))[:4])
    steps = ("scope in", "compile", "empty", "wait_event", "launch", "scope out")
    k.compile()
    assert [c for c in s.calls if c[0] in steps] == [("scope in", dev), ("compile",), ("scope out", dev)]
    s.calls.clear()
    k(*operands)
    assert [c[0] for c in s.calls if c[0] in steps] == ["scope in", "empty", "empty", "wait_event", "launch", "scope out"]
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
    """The capability decline a CALLER reaches: an entry's calls run the binding checks, and the part is gated in ``compile()``.  On
    MODELLED part facts (an entry for ``cuda:0`` with the device's compute capability patched: no device is touched)
    ``compile()``, ``compile(rows)`` and the first call on an unserved part are the typed decline by name, in front of the DSL
    gates, and nothing is compiled or allocated.  A served capability passes this gate and reaches the next one (the DSL,
    modelled as missing)."""
    from cudnn.frost import buffers

    inputs = _call(_host_operands(own=False))[:4]
    for cc in ((12, 0), (12, 1), (9, 0), (8, 0)):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None, cc=cc: cc)
        k = make_entry("cuda:0")
        text = rf"compute capability 10\.x.*this device is {cc[0]}\.{cc[1]}"
        for rows in (None, 3):
            with pytest.raises(NotImplementedError, match=text):
                k.compile(rows)
        with monkeypatch.context() as bound:  # the first call compiles: with the binding checks stood in for, it reaches the same gate
            bound.setattr(entry, "check_binding", lambda *args, **kwargs: 3)
            with pytest.raises(NotImplementedError, match=text):
                k(*inputs)
        assert not k.compiled and not k.buffers, "a declined compile builds and allocates nothing"
    monkeypatch.setattr(buffers, "_DSL_STATE", (False, None))
    for cc in ((10, 0), (10, 3), (10, 7)):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None, cc=cc: cc)
        k = make_entry("cuda:0")
        with pytest.raises(NotImplementedError, match="the CuTe DSL is not installed"):
            k.compile()
        assert not k.compiled and not k.buffers


@pytest.mark.host_only_test
def test_compile_key_is_plan_time_only():
    """One key per entry whatever the row count; it changes with each field of the config."""
    k = make_entry("cpu", (True, None))
    assert k.key() == (k.cfg,) and all(k.cfg_for(rows) is k.cfg for rows in (1, 17, MAX_ROWS))
    keys = {k.key()}
    for change in (dict(PDL_RELEASE=False), dict(PDL=False, PDL_RELEASE=False), dict(HIDDEN=4096), dict(EPS=1e-5)):
        keys.add((replace(k.cfg, **change),))
    assert len(keys) == 5
    with pytest.raises(NotImplementedError, match=f"at most {MAX_ROWS} rows"):
        k.cfg_for(MAX_ROWS + 1)


@pytest.mark.host_only_test
@pytest.mark.parametrize("arm, arm_id", list(zip(LAUNCH_ARMS, LAUNCH_ARM_IDS)), ids=LAUNCH_ARM_IDS)
def test_launch_facts_equal_the_configuration_arithmetic_at_every_row_count(arm, arm_id):
    """EVERY served row count, 1 .. 1024, per launch arm: one thread block per row, the config's threads and shared memory; the
    form is the config's fields -- nothing else, because the compile key is the config alone."""
    k = make_entry("cpu", arm)
    want_form = asdict(k.cfg)
    assert want_form == dict(HIDDEN=HIDDEN, EPS=EPS, PDL=bool(arm[0]), PDL_RELEASE=arm_id == "release-wait")
    for rows in range(1, MAX_ROWS + 1):
        shape = k.launch_shape_for(rows)
        assert shape == ((rows, 1, 1), (640, 1, 1), 240), (rows, shape)
        assert all(type(v) is int for v in (*shape.grid, *shape.block, shape.shared_memory)), shape
        assert k.form_for(rows) == want_form, rows
    assert k.kernel_symbols_for(1) == () == k.kernel_symbols_for(MAX_ROWS), "nothing is compiled: no symbol"


@pytest.mark.host_only_test
def test_launch_facts_are_plain_fresh_and_decline_an_unserved_row_count():
    k = make_entry("cpu", (True, None))
    form = k.form_for(7)
    assert json.loads(json.dumps(form)) == form and type(form) is dict
    form["HIDDEN"] = "edited"
    assert k.form_for(7)["HIDDEN"] == HIDDEN and k.cfg.HIDDEN == HIDDEN
    for fact in (k.kernel_symbols_for, k.form_for, k.launch_shape_for):
        for rows in (0, -1):
            with pytest.raises(ValueError, match="rows must be at least 1"):
                fact(rows)
        with pytest.raises(NotImplementedError, match=f"at most {MAX_ROWS} rows per call; got {MAX_ROWS + 1}"):
            fact(MAX_ROWS + 1)
        for rows in (1.0, "1", None, True):
            with pytest.raises(ValueError, match="rows must be an int"):
                fact(rows)
        fact(MAX_ROWS)


class _CompiledStandIn:
    """What the entry keeps per compile key, as far as the launch facts read it: a compiled DSL host function carries
    ``kernel_info``, keyed by the symbols of the kernels it launches."""

    def __init__(self, *symbols):
        self.kernel_info = {symbol: {} for symbol in symbols}


@pytest.mark.host_only_test
def test_kernel_symbol_is_that_of_the_compiled_form_at_every_row_count():
    k = make_entry("cpu")
    assert k.kernel_symbols_for(1) == () == k.kernel_symbols_for(MAX_ROWS)
    k.compiled[(replace(k.cfg, PDL=True),)] = _CompiledStandIn(SYMBOL + "other_0")
    assert k.kernel_symbols_for(1) == (), "a form the entry does not run is not named"
    k.compiled[k.key()] = _CompiledStandIn(SYMBOL + "A_0")
    assert all(k.kernel_symbols_for(rows) == (SYMBOL + "A_0",) for rows in (1, 2, 160, MAX_ROWS))
    k.compiled[k.key()] = object()
    with pytest.raises(NotImplementedError, match="does not expose the kernel symbols"):
        k.kernel_symbols_for(1)


@pytest.mark.host_only_test
def test_launch_arguments_are_the_addresses_and_the_row_strides_in_bytes():
    ops = _host_operands(5)
    a, b = rows_of_a_slab(ops["a"], "cpu", extra=8), kept_token_rows(ops["b"], "cpu")
    got = entry.launch_arguments(_cfg(), 5, a, b, ops["weight_a"], ops["weight_b"], ops["codes"], ops["scales"])
    want = (a.data_ptr(), 2 * (HIDDEN + 8), b.data_ptr(), 2 * 3 * HIDDEN, ops["weight_a"].data_ptr(), ops["weight_b"].data_ptr())
    assert got == want + (ops["codes"].data_ptr(), ops["scales"].data_ptr(), 5) and all(type(v) is int for v in got)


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


# ---------------------------------------------------------------------------------------------------------------------------
# host-only: the export and the import boundary
# ---------------------------------------------------------------------------------------------------------------------------
@pytest.mark.host_only_test
def test_family_export_resolves_to_the_entry():
    import importlib

    frost = importlib.import_module("cudnn.norm.frost")
    assert frost.NormPairQuantDecode is entry.NormPairQuantDecode and "NormPairQuantDecode" in frost.__all__
    assert entry.NAME == kcfg.NAME and set(entry.__all__) >= {"NormPairQuantDecode", "check_binding", "check_support", "cc_supported", "make_cfg"}
    with pytest.raises(AttributeError):
        frost.NoSuchName


@pytest.mark.host_only_test
def test_top_level_export_resolves_to_the_entry():
    """``cudnn.NormPairQuantDecode`` is the family's class, reached lazily: a row of the package's lazy table with its install
    hint, and not a name ``import *`` loads."""
    assert cudnn.NormPairQuantDecode is entry.NormPairQuantDecode
    assert cudnn._LAZY_OPTIONAL_IMPORTS["NormPairQuantDecode"] == (".norm.frost.norm_pair_quant_decode", "NormPairQuantDecode")
    assert "NormPairQuantDecode" in cudnn._OPTIONAL_DEPENDENCY_INSTALL_HINTS and "NormPairQuantDecode" not in cudnn.__all__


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
        return sorted(m for m in names if m.split(".")[0] in ("torch", "cutlass", "jax") or m.endswith("norm_pair_quant_decode_f16"))

    by_cudnn = added("import cudnn")
    assert not unwanted(by_cudnn) and not [m for m in by_cudnn if m.startswith("cudnn.norm.frost")], sorted(by_cudnn)
    family = "cudnn.norm.frost, cudnn.norm.frost.kernel.norm_pair_quant_decode_config, cudnn.norm.frost.norm_pair_quant_decode"
    assert not unwanted(added(f"import {family}"))
    construct = textwrap.dedent(f"""
        from cudnn.norm.frost import NormPairQuantDecode
        declined = (ValueError, TypeError, NotImplementedError)
        k = NormPairQuantDecode('cpu', {HIDDEN}, {EPS!r}, pdl=True)
        for bad in (dict(hidden=12), dict(hidden=4096), dict(hidden='x'), dict(eps=0.0), dict(pdl_release=True), dict(pdl=1)):
            try:
                NormPairQuantDecode('cpu', **dict(dict(hidden={HIDDEN}, eps={EPS!r}), **bad))
            except declined:
                pass
            else:
                raise SystemExit('a construction decline did not raise')
        import torch
        half, weight = torch.zeros(2, {HIDDEN}, dtype=torch.bfloat16), torch.zeros({HIDDEN}, dtype=torch.bfloat16)
        calls = (
            lambda: k(half, half, weight, weight.float()),
            lambda: k(half, half[:1], weight, weight),
            lambda: k(half, half, weight, weight),
            lambda: k.compile(),
            lambda: k.outputs({MAX_ROWS + 1}),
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
    assert not [m for m in added(construct) if m.split(".")[0] == "cutlass" or m.endswith("norm_pair_quant_decode_f16")]


# ---------------------------------------------------------------------------------------------------------------------------
# host-only: the references (the per-row rule's parts; rows whose bytes are decided by construction, stated as literals)
# ---------------------------------------------------------------------------------------------------------------------------
@pytest.mark.host_only_test
def test_row_rule_encoder_is_the_format():
    """The rule's own parts, on the host: its E4M3 table is the format's (every code decodes to its table value in torch's E4M3
    dtype), its encoder inverts the table, sends every exact midpoint to the even code and agrees with torch's own conversion
    on a spread of values of both signs, and its divisions are the fp32 quotients of the host (where a division is IEEE)."""
    values = e4m3_values()
    decoded = torch.arange(0x7F, dtype=U8).view(E4M3).to(FP32).to(torch.float64)
    assert torch.equal(decoded, values) and float(values[-1]) == 448.0 and bool((values[1:] > values[:-1]).all())
    assert torch.equal(e4m3_encode(values.to(FP32)), torch.arange(0x7F, dtype=U8))
    assert torch.equal(e4m3_encode(-values.to(FP32)), torch.arange(0x7F, dtype=U8) | 0x80)
    ties = ((values[1:] + values[:-1]) / 2).to(FP32)  # every exact midpoint of two neighbouring codes: to the even one
    assert torch.equal(e4m3_encode(ties) % 2, torch.zeros(len(ties), dtype=U8)) and bool((e4m3_encode(ties) - torch.arange(len(ties)) <= 1).all())
    spread = torch.cat([ties, -ties, torch.randn(1 << 16, generator=torch.Generator().manual_seed(3)) * torch.logspace(-4, 3, 1 << 16)])
    assert torch.equal(e4m3_encode(spread), spread.to(E4M3).view(U8)), "the encoder against torch's own E4M3 conversion on the host"
    amax = torch.logspace(-12, 8, 4096, base=2.0).to(BF16).to(FP32)
    scale, inv = row_scales(amax)
    assert torch.equal(scale, torch.maximum(amax / 448.0, f32(FLOOR_BITS))) and torch.equal(inv, 1.0 / scale)


#: the E4M3 codes of the values of the row "ties" under its row scale 0.5, stated as literals: the saturated code at the row
#: maximum, exact ties (to the EVEN code), values on the grid, subnormal codes, signed zeros
_TIES_CODES_A = {0: 0x7E, 1: 0x7E, 2: 0xFC}  # 224 (the maximum); 216 -> the tie of 416 and 448; -200 -> the tie of 384 and 416
_TIES_CODES_PLACED_A = (0x38, 0x39, 0x38, 0x3A, 0xB8, 0x04, 0x01, 0x00)
_TIES_CODES_PLACED_B = (0x80, 0x02, 0x00, 0x00, 0x80, 0x40, 0xC0, 0x3C)


def _zero_codes(row_is_alternating=True, negative=False):
    """The codes of a constructed row away from the values it holds: the signed zero of each column -- ``0x00`` at an even and
    ``0x80`` at an odd column behind the zero gain, ``0x00`` at a gain column that holds a zero."""
    if not row_is_alternating:
        return torch.full((WIDTH,), 0x80 if negative else 0x00, dtype=U8)
    half = torch.where(torch.arange(HIDDEN) % 2 == 0, 0x00, 0x80).to(U8)
    codes = torch.cat([half, half])
    codes[list(GAINS_A)] = 0x00
    codes[[HIDDEN + c for c in GAINS_B]] = 0x00
    return codes


def _constructed_literals(names):
    """``{row name: (scale bits or None, codes uint8 [2 x hidden])}`` of the constructed rows, written out: what each row's
    bytes ARE.  ``None`` for a scale that is not a literal here (above the floor, not a power of two)."""
    one_half, last_a, first_b, last_b = 0x3F000000, HIDDEN - 1, HIDDEN, WIDTH - 1

    def with_codes(placed):
        codes = _zero_codes()
        for column, code in placed.items():
            codes[column] = code
        return codes

    ties = dict(_TIES_CODES_A)
    ties.update({PLACED_A + i: code for i, code in enumerate(_TIES_CODES_PLACED_A)})
    ties.update({HIDDEN + PLACED_B + i: code for i, code in enumerate(_TIES_CODES_PLACED_B)})
    ties[last_b] = 0xFE
    literals = {
        "a zero row": (FLOOR_BITS, _zero_codes(False)),
        "a row of negative zeros": (FLOOR_BITS, _zero_codes(False, negative=True)),
        "a row maximum below the knee": (FLOOR_BITS, with_codes({PLACED_A: 0x7E})),
        "a row maximum at the knee": (FLOOR_BITS, with_codes({PLACED_A: 0x7E})),
        "a row maximum above the knee": (None, with_codes({PLACED_A: 0x7E})),
        "a negative row maximum at the knee, in b": (FLOOR_BITS, with_codes({HIDDEN + PLACED_B: 0xFE})),
        "one value in the first column of a": (one_half, with_codes({0: 0x7E})),
        "one value in the last column of a": (one_half, with_codes({last_a: 0xFE})),
        "one value in the first column of b": (one_half, with_codes({first_b: 0xFE})),
        "one value in the last column of b": (one_half, with_codes({last_b: 0x7E})),
        "ties": (one_half, with_codes(ties)),
    }
    for value in ODD_MAXIMA:  # the element that holds the row maximum has the largest code, whatever the scale
        literals[f"a row maximum of {value!r}"] = (None, with_codes({PLACED_A: 0x7E}))
    assert sorted(literals) == sorted(names)
    return literals


@pytest.mark.host_only_test
def test_constructed_rows_have_the_stated_bytes_on_the_host():
    """The rows decided by construction, on the host: the per-row rule applied to their decided values gives the bytes written
    out in ``_constructed_literals`` -- a zero row and a row of negative zeros (the floor scale; the codes of the signed zeros),
    the floor on both sides of its knee and in either half, ONE value in the first / the last column of either half (the scale
    of a row maximum of 224 is exactly 0.5; every other code of the row is a signed zero), a row that holds exact rounding ties,
    values on the grid, subnormal codes and signed zeros in BOTH halves under the one scale, and row maxima whose scale is not a
    power of two: the element that holds the maximum has the largest code, and for some of them the product exceeds 448 before
    the clamp (the clamp is what makes that code the largest finite one)."""
    _, _, _, _, y, names = constructed_rows()
    codes, scales = quantize_rows(y)
    bits = scales.view(torch.int32).reshape(-1)
    for row, (name, (want_bits, want_codes)) in enumerate((name, _constructed_literals(names)[name]) for name in names):
        got_bits = int(bits[row]) & 0xFFFFFFFF
        assert want_bits is None or got_bits == want_bits, f"{name}: the scale is 0x{got_bits:08x}"
        assert want_bits is not None or got_bits > FLOOR_BITS, f"{name}: the scale is not above the floor"
        differ = (codes[row] != want_codes).nonzero().reshape(-1).tolist()
        assert not differ, f"{name}: codes differ at columns {differ[:8]}: {[hex(int(codes[row, c])) for c in differ[:8]]}"
    amax = y.float().abs().amax(dim=1)
    scale, inv = row_scales(amax)
    product = (amax.double() * inv.double()).float()
    odd = [names.index(f"a row maximum of {value!r}") for value in ODD_MAXIMA]
    assert int((product[odd] > 448.0).sum()) >= 1, "no constructed row exercises the clamp"


def _exact_cases():
    """``{name: (targets of a, targets of b)}`` of the exact construction: the row maximum 224 (the row scale is exactly 0.5) in
    ``b`` with a half ``a`` whose own maximum is 6, and the other way round.  The half with the maximum also holds exact ties and
    values on the grid under that scale; both hold a stretch of zero targets."""
    peak = exact_targets(224.0, (216.0, 200.0, 0.5, 0.5625, 0.53125, 0.59375, 96.0, 12.0))
    small = exact_targets(6.0, (0.75, 3.0, 0.5, 1.5, 2.5))
    return {"the row maximum in b": (small, peak), "the row maximum in a": (peak, small)}


@pytest.mark.host_only_test
def test_reference_forms_one_scale_over_both_halves():
    """The exact construction on the host: ``y`` is the signed targets; the row scale is that of the half that holds the row
    maximum (0.5, exactly), the codes of the OTHER half are formed with it, and they are not the codes that half has under a
    scale of its own -- which is why two launches of a per-row form are not this step."""
    for name, (targets_a, targets_b) in _exact_cases().items():
        _, _, _, _, y = exact_operands(targets_a, targets_b, exact_signs(4, 1), exact_signs(4, 2))
        assert torch.equal(y[:, :HIDDEN].float().abs(), targets_a.expand(4, HIDDEN)) and torch.equal(y[:, HIDDEN:].float().abs(), targets_b.expand(4, HIDDEN))
        codes, scales = quantize_rows(y)
        assert bool((scales.view(torch.int32) == 0x3F000000).all()), name
        small = slice(0, HIDDEN) if name.endswith("in b") else slice(HIDDEN, WIDTH)
        peak = slice(HIDDEN, WIDTH) if name.endswith("in b") else slice(0, HIDDEN)
        own_codes, own_scales = quantize_rows(y[:, small])
        assert bool((own_scales != scales).all()) and bool((own_codes != codes[:, small]).any(dim=1).all()), f"{name}: the other half alone"
        peak_codes, peak_scales = quantize_rows(y[:, peak])
        assert torch.equal(peak_scales, scales) and torch.equal(peak_codes, codes[:, peak]), f"{name}: the half that holds the maximum"
        assert bool((codes[:, small][:, 5] & 0x7F == 0x40).all()), "a target of 1.0 under the row scale 0.5 is the code of 2"


# ---------------------------------------------------------------------------------------------------------------------------
# host-only: the kernel's rendering for every claimed target (a trace-compile in a fresh process; nothing is launched)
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
    from cudnn.norm.frost import norm_pair_quant_decode as entry
    from cudnn.norm.frost.kernel import norm_pair_quant_decode_f16 as mod

    print("COMPILER", int(CUDA_VERSION.major), int(CUDA_VERSION.minor))
    for spec in sys.argv[3:]:
        before = set(os.listdir(dump))
        hidden, eps, pdl, release = spec.split("|")
        cfg = entry.make_cfg(int(hidden), float(eps), pdl=None if pdl == "None" else pdl == "True", pdl_release=None if release == "None" else release == "True")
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
#: the kernel's parameters in order (``kernel.norm_pair_quant_decode_f16.OPERANDS``): position -> the operand an address is formed from
_ADDRESS_PARAMETERS = {0: "a", 2: "b", 4: "weight_a", 5: "weight_b", 6: "codes", 7: "scales"}


def _spec(arm):
    return "|".join(str(v) for v in (HIDDEN, repr(EPS), arm[0], arm[1]))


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


def _sass(cubin):
    """The disassembly (lines) of a cubin by the first ``nvdisasm`` (``$CUDA_PATH/bin``, then ``PATH``) that decodes it, or None."""
    candidates = [os.path.join(os.environ["CUDA_PATH"], "bin", "nvdisasm")] if os.environ.get("CUDA_PATH") else []
    candidates.append(shutil.which("nvdisasm"))
    for tool in dict.fromkeys(c for c in candidates if c and os.path.isfile(c) and os.access(c, os.X_OK)):
        try:
            proc = subprocess.run([tool, "-c", cubin], capture_output=True, text=True, timeout=120)
        except (OSError, subprocess.SubprocessError):
            continue
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.splitlines()
    return None


def _without_pdl_blocks(text):
    """A rendering from its entry on, with the symbol normalized and without its ``griddepcontrol`` inline blocks (the three
    lines of each)."""
    lines, keep, i = re.sub(SYMBOL + r"\w+", "ENTRY", text[text.index(".entry") :]).splitlines(), [], 0
    while i < len(lines):
        if "// begin inline asm" in lines[i] and i + 2 < len(lines) and "griddepcontrol" in lines[i + 1]:
            i += 3
            continue
        keep.append(lines[i])
        i += 1
    return "\n".join(keep)


def _global_accesses(lines):
    """``[(line index, "ld" | "st", operand name)]`` of a rendering's global loads and stores in text order.  Each access's address
    register is traced back to the kernel parameter it was formed from -- the parameter's own register, an ``add.s64`` of an
    offset to it, or a ``mad.lo.s64`` whose addend it is -- in one forward pass over the text; ``None`` for an address that does
    not trace to an address operand (the caller fails on it)."""
    origin, found = {}, []
    for i, ln in enumerate(lines):
        param = re.match(r"\s*ld\.param\.b64\s+(%rd\d+), \[\w+_param_(\d+)\];", ln)
        if param:
            if int(param.group(2)) in _ADDRESS_PARAMETERS:
                origin[param.group(1)] = _ADDRESS_PARAMETERS[int(param.group(2))]
            continue
        formed = re.match(r"\s*(add\.s64|mad\.lo\.s64)\s+(%rd\d+), (.+);", ln)
        if formed:
            sources = [s.strip() for s in formed.group(3).split(",")]
            sources = sources if formed.group(1) == "add.s64" else sources[-1:]  # the addend of a multiply-add
            names = [origin[s] for s in sources if s in origin]
            origin.pop(formed.group(2), None)
            if len(names) == 1:
                origin[formed.group(2)] = names[0]
            continue
        access = re.match(r"\s*(ld|st)\.global\.\S+\s.*\[(%rd\d+)(?:\+\d+)?\]", ln)
        if access:
            found.append((i, access.group(1), origin.get(access.group(2))))
    return found


def _unread_slot_loads(sass):
    """The shared-memory loads of a disassembly whose destination register is not READ in front of the next thread-block barrier,
    in address order (the kernel's branches around its slot accesses are forward).  A load left unread across a barrier is the
    shape that returns a later fill once anything rewrites the buffer behind that barrier, and the compiler is free to move a
    read there: what holds it in front is a data dependence of something stored before the barrier, never the source order."""
    code = [re.sub(r"/\*.*?\*/", "", ln).strip().rstrip(";").strip() for ln in sass]
    code = [re.sub(r"^@!?P\d+\s+", "", ln) for ln in code if re.match(r"(@!?P\d+\s+)?[A-Z]", ln)]
    unread = []
    for i, ln in enumerate(code):
        load = re.match(r"LDS\S*\s+(R\d+),", ln)
        if not load:
            continue
        register = re.compile(rf"\b{load.group(1)}\b")
        for later in code[i + 1 :]:
            opcode, _, rest = later.partition(" ")
            if opcode.startswith("BAR.SYNC"):
                unread.append(ln)
                break
            operands = [operand.strip() for operand in rest.split(",")]
            written = 0 if opcode.startswith(("ST", "BRA", "CALL")) else 2 if opcode.startswith("SHFL") else 1  # the leading destinations
            if any(register.search(operand) for operand in operands[written:]):
                break  # read in front of the barrier
            if any(register.search(operand) for operand in operands[:written]):
                unread.append(ln)  # overwritten before any read
                break
    return unread


def _slot_offset(operands):
    """The byte offset of a slot access inside the kernel's shared memory, from the operands of its ``st.shared`` / ``ld.shared``."""
    return int(re.search(r"\[%r\d+(?:\+(\d+))?\]", operands).group(1) or 0)


@pytest.mark.host_only_test
@pytest.mark.host_only(100)
@pytest.mark.parametrize("arch, cc", (("sm_100a", (10, 0)), ("sm_103a", (10, 3)), ("sm_107a", (10, 7))))
def test_rendering_synchronizes_twice_and_waits_before_every_row_access(arch, cc, tmp_path):
    """The kernel compiles for every claimed target under the installed DSL, in every launch arm, with the properties its text
    states.  SYNCHRONIZATION: the thread-block barriers of the config's ledger and no other synchronization object (no
    mbarrier, no asynchronous copy, no tensor memory, no atomic); in text order each barrier has the slot stores of ITS array in
    front of it and the slot loads of that array behind it -- both row sums around the first, the row maximum around the second
    -- at the byte offsets of the config's shared-memory table, so no word is written twice in a launch.  THE ROUNDING CHAIN, the
    instructions that are the bytes, by presence and absence: fused multiply-adds and no value multiplied by itself outside one
    (the sums of squares, never a separate multiply and add), the means as correctly rounded divisions by 5120 with ``eps`` as
    its fp32 bits, the approximate reciprocal root and no other root, the rounding to bf16 (the rounding of record), the scale
    and its reciprocal as correctly rounded divisions (the reciprocal's numerator the immediate 1.0), the floor as its bit
    pattern, the clamp and the saturating two-element E4M3 convert; no approximate division or reciprocal.  THE
    LAUNCH ARMS: under ``pdl`` the wait sits in the kernel's entry block with the two weights' loads as the ONLY global accesses in
    front of it -- the loads of ``a`` and ``b`` and every store follow it; under ``pdl_release`` the release is in front of every
    global access and of the wait; neither in the plain arm; and the three arms differ ONLY in those control instructions (the
    launch knobs move no arithmetic).  Where a disassembler of the toolkit decodes the image: the same order of slot stores,
    barriers and slot loads, EVERY slot load read in front of the next barrier, no local-memory access (nothing is spilled), the
    wait and the release as the arm says.  A target the installed compiler flavour does not assemble is the entry's own typed
    decline, and the cell says so instead of passing."""
    compiler, kept, rejected = _render(tmp_path, arch, [_spec(arm) for arm in LAUNCH_ARMS])
    if rejected:
        assert all(_UNSERVED in text for text in rejected.values()) and cc == (10, 7) and compiler < entry.SM107_MIN_COMPILER, rejected
        pytest.skip(f"the installed DSL compiles with CUDA {compiler[0]}.{compiler[1]}, which does not assemble {arch}: the entry declines it by name")
    bodies = {}
    for arm, arm_id in zip(LAUNCH_ARMS, LAUNCH_ARM_IDS):
        cfg = _cfg(arm)
        what = f"{arch} {arm_id} (compiler CUDA {compiler[0]}.{compiler[1]})"
        with open(kept[_spec(arm)]["ptx"]) as text:
            ptx = text.read()
        lines = re.sub(r"//[^\n]*", "", ptx[ptx.index(".entry") :]).splitlines()
        count = lambda needle: sum(1 for ln in lines if needle in ln)  # noqa: E731
        absent = ("mbarrier", "cp.async", "tcgen05", "atom.", "rcp.approx", "div.full", "div.approx", "rsqrt.approx.ftz")
        present = ("fma.rn.f32", "rsqrt.approx.f32", "0f45A00000", f"0f{EPS_BITS:08X}", "div.rn.f32", "cvt.rn.bf16.f32", "cvt.rn.satfinite.e4m3x2.f32")
        present += ("min.xorsign.abs.f32",)
        assert not [needle for needle in absent if count(needle)], f"{what}: {[needle for needle in absent if count(needle)]} in the rendering"
        assert not [needle for needle in present if not count(needle)], f"{what}: no {[needle for needle in present if not count(needle)]} in the rendering"
        assert (
            bool(count("griddepcontrol.wait")) == cfg.PDL and bool(count("griddepcontrol.launch_dependents")) == cfg.PDL_RELEASE
        ), f"{what}: the arm's control"
        assert all(root == "rsqrt.approx.f32" for ln in lines for root in re.findall(r"\b\w*sqrt[\w.]*", ln)), f"{what}: another root"
        assert not any(re.match(r"\s*mul\.\S+\s+%r\d+, (%r\d+), \1;", ln) for ln in lines), f"{what}: a square outside a fused multiply-add"
        assert any("div.rn.f32" in ln and "0f3F800000," in ln for ln in lines), f"{what}: the reciprocal's immediate numerator"
        assert any(f"{FLOOR_BITS}" in ln or f"{FLOOR_BITS:08X}" in ln.upper() for ln in lines), f"{what}: the floor as its bits"
        assert f".reqntid {cfg.THREADS}, 1, 1" in ptx and len(re.findall(r"^\s*\.param", ptx, re.M)) == len(_ADDRESS_PARAMETERS) + 2, what
        symbol = re.search(r"\.entry\s+(\w+)", ptx).group(1)
        assert symbol.startswith(SYMBOL + str(cfg) + "_") and len(SYMBOL + str(cfg)) <= 100, f"{what}: the symbol {symbol[:120]}"
        # the order of the synchronization: per reduction its array's slot stores, the barrier, its slot loads -- at the table's offsets
        sync = [(m.group(1), m.group(2)) for ln in lines for m in [re.match(r"\s*(?:@%p\d+\s+)?(st\.shared|ld\.shared|bar\.sync)\S*\s+(.*);", ln)] if m]
        table = kcfg.smem_table(cfg)
        assert len(table) == len(kcfg.barrier_ledger(cfg)), "one slot array per barrier of the ledger"
        want = []
        for row in table:
            words = sorted(row["offset"] + 4 * cfg.WARPS * word for word in range(row["elements"] // cfg.WARPS))
            want += [("st.shared", words), ("bar.sync", 1), ("ld.shared", words)]
        got = []  # runs of one kind: the byte offsets of a run of slot accesses (in any order inside the run), the length of a run of barriers
        for kind, run in itertools.groupby(sync, key=lambda event: event[0]):
            run = list(run)
            got.append((kind, len(run) if kind == "bar.sync" else sorted(_slot_offset(operands) for _, operands in run)))
        assert got == want, f"{what}: the slot stores, barriers and slot loads are {got}, the config's tables say {want}"
        # the launch arm: where the wait and the release sit among the global accesses
        accesses = _global_accesses(lines)
        assert all(name is not None for _, _, name in accesses), f"{what}: a global access whose address does not trace to an operand: {accesses}"
        assert sorted((kind, name) for _, kind, name in accesses) == sorted(
            [("ld", "a"), ("ld", "b"), ("ld", "weight_a"), ("ld", "weight_b"), ("st", "codes"), ("st", "codes"), ("st", "scales")]
        ), f"{what}: the global accesses are {accesses}"
        wait = next((i for i, ln in enumerate(lines) if "griddepcontrol.wait" in ln), None)
        release = next((i for i, ln in enumerate(lines) if "griddepcontrol.launch_dependents" in ln), None)
        if wait is not None:
            head = lines[lines.index("{") + 1 : wait]
            assert not any(re.match(r"\s*(\$\w+:|(@!?%p\d+\s+)?bra\b|call\b|ret\b)", ln) for ln in head), f"{what}: the wait is not in the kernel's entry block"
            before = sorted((kind, name) for i, kind, name in accesses if i < wait)
            assert before == [("ld", "weight_a"), ("ld", "weight_b")], f"{what}: the global accesses in front of the wait are {before}"
        if release is not None:
            assert release < wait and release < min(i for i, _, _ in accesses), f"{what}: the release is not in front of the wait and of every global access"
        bodies[arm_id] = _without_pdl_blocks(ptx)
        sass = _sass(kept[_spec(arm)]["cubin"])
        if sass is not None:
            n = lambda needle: sum(1 for ln in sass if needle in ln)  # noqa: E731
            order = [kind for ln in sass for kind in ("STS", "BAR.SYNC", "LDS") if re.search(rf"\s{re.escape(kind)}\S*\s", ln)]
            assert order == [{"st.shared": "STS", "bar.sync": "BAR.SYNC", "ld.shared": "LDS"}[kind] for kind, _ in sync], f"{what}: {order} in the SASS"
            assert not _unread_slot_loads(sass), f"{what}: slot loads left unread across a thread-block barrier: {_unread_slot_loads(sass)}"
            assert not any(re.search(r"\b(?:STL|LDL)\b", ln) for ln in sass), f"{what}: a local-memory access"
            assert bool(n("ACQBULK")) == cfg.PDL and bool(n("PREEXIT")) == cfg.PDL_RELEASE, f"{what}: the wait and the release in the SASS"
            if cfg.PDL:  # the compiled order: no more than the weights' loads, the wait, then the rows' loads and every store
                acq = next(i for i, ln in enumerate(sass) if "ACQBULK" in ln)
                assert sum("LDG" in ln for ln in sass[:acq]) <= 2 <= sum("LDG" in ln for ln in sass[acq:]), f"{what}: the loads around the wait in the SASS"
                assert not any("STG" in ln for ln in sass[:acq]), f"{what}: a global store in front of the wait in the SASS"
                assert not any(re.match(r"\s*\.L_x_\d+:", ln) or " BRA " in ln for ln in sass[:acq]), f"{what}: the wait is not in the entry block of the SASS"
            if cfg.PDL_RELEASE:
                pre = next(i for i, ln in enumerate(sass) if "PREEXIT" in ln)
                assert not any("LDG" in ln or "STG" in ln or "ACQBULK" in ln for ln in sass[:pre]), f"{what}: an access in front of the release in the SASS"
    for arm_id in LAUNCH_ARM_IDS[1:]:
        assert bodies[arm_id] == bodies["plain"], f"{arch}: the {arm_id} arm changes more than its control instructions"


# ---------------------------------------------------------------------------------------------------------------------------
# device: the bytes
# ---------------------------------------------------------------------------------------------------------------------------
_ENTRIES = {}


def _entry(dev, arm=(None, None)):
    """One compiled entry per (device, launch arm) for the cells that only launch."""
    key = (str(dev), arm)
    if key not in _ENTRIES:
        _ENTRIES[key] = make_entry(dev, arm)
    return _ENTRIES[key]


def _outs(rows, dev, extra=0, codes_fill=0xA5, scales_fill=-7.0):
    """Fresh caller-owned outputs of ``rows + extra`` rows, sentinel-filled."""
    return dict(
        codes=torch.full((rows + extra, WIDTH), codes_fill, dtype=U8, device=dev).view(E4M3),
        scales=torch.full((rows + extra, 1), scales_fill, dtype=FP32, device=dev),
    )


def _snap(k, operands):
    """One launch on ``operands`` (``a, b, weight_a, weight_b``) into fresh caller-owned buffers: ``{"codes": uint8, "scales":
    fp32}`` clones."""
    outs = _outs(operands[0].shape[0], operands[0].device)
    k(*operands, **outs)
    torch.cuda.synchronize()
    return dict(codes=outs["codes"].view(U8).clone(), scales=outs["scales"].clone())


def _assert_same(got, want, label):
    for name in ("codes", "scales"):
        a, b = got[name].contiguous().view(U8).reshape(-1), want[name].contiguous().view(U8).reshape(-1)
        assert a.shape == b.shape, f"{label}: {name} is {tuple(got[name].shape)}, want {tuple(want[name].shape)}"
        differing = int((a != b).sum())
        assert differing == 0, f"{label}: {differing} of {a.numel()} bytes of {name} differ"


def _assert_untouched(outs, rows, label, codes_fill=0xA5, scales_fill=-7.0):
    assert bool((outs["codes"][rows:].view(U8) == codes_fill).all()), f"{label}: a code byte past the call's rows was written"
    assert bool((outs["scales"][rows:] == scales_fill).all()), f"{label}: a scale past the call's rows was written"


@pytest.mark.parametrize("kind", ("random", "structured"))
@pytest.mark.parametrize("rows", (1, 2, 8, 300, MAX_ROWS))
def test_bytes_are_the_row_rule_on_the_two_norms_side_by_side(rows, kind):
    """THE CELL OF RECORD, bitwise and without a bracket: the codes and the scales equal the per-row FP8 rule applied on the host
    to the outputs of the public RMSNorm decode step (``cudnn.AddNormQuantDecode`` in its form ``add=False, bf16=True,
    quant=None``) on each half, side by side -- the composition this step replaces.  Random rows and structured ones (zero rows,
    negative zeros, a half whose squares underflow, a half whose sum of squares overflows, one value in the first / the last
    column of either half, one row in both halves), into outputs one row taller than the call (the row past the call keeps its
    sentinel).  A difference is a finding in this kernel's chain, never a tolerance."""
    dev = _device_or_skip()
    operands = make_operands(rows, dev, seed=11 * rows + (kind == "structured"), kind=kind)
    outs = _outs(rows, dev, extra=1)
    codes, scales = _entry(dev)(*operands, **outs)
    torch.cuda.synchronize()
    assert codes is outs["codes"] and scales is outs["scales"]
    assert_composition(codes, scales, operands, label=f"{kind} rows {rows}")
    _assert_untouched(outs, rows, f"{kind} rows {rows}")


@pytest.mark.parametrize("rows", (1, 8, 300))
def test_exact_construction_is_decided_on_the_host(rows):
    """No device twin: on rows of +-1 under weights ``target - 1`` each half's normalized values are the signed targets, so the
    codes and the scales are the per-row rule on the host, bitwise -- with the row maximum in ``b`` and with it in ``a``."""
    dev = _device_or_skip()
    for name, (targets_a, targets_b) in _exact_cases().items():
        *operands, y = exact_operands(targets_a, targets_b, exact_signs(rows, 10 + rows), exact_signs(rows, 20 + rows), dev)
        got = _snap(_entry(dev), operands)
        assert_bytes(got["codes"], got["scales"], *quantize_rows(y), label=f"the exact construction, {name}, rows {rows}")


def test_one_scale_per_row_over_both_halves():
    """ONE scale per row: a row maximum in ``b`` sets the scale of ``a``'s codes, and the other way round.  The scale is the rule's
    on both halves side by side, and the codes of the half WITHOUT the maximum are not the codes that half has under a scale of
    its own (the host statement of ``test_reference_forms_one_scale_over_both_halves``, here on the device's bytes)."""
    dev = _device_or_skip()
    rows = 6
    for name, (targets_a, targets_b) in _exact_cases().items():
        *operands, y = exact_operands(targets_a, targets_b, exact_signs(rows, 3), exact_signs(rows, 4), dev)
        got = _snap(_entry(dev), operands)
        assert_bytes(got["codes"], got["scales"], *quantize_rows(y), label=f"one scale, {name}")
        small = slice(0, HIDDEN) if name.endswith("in b") else slice(HIDDEN, WIDTH)
        own_codes, own_scales = quantize_rows(y[:, small])
        assert bool((got["scales"].cpu() != own_scales).all()), f"{name}: the row scale equals the other half's own scale"
        assert bool((got["codes"].cpu()[:, small] != own_codes).any(dim=1).all()), f"{name}: the other half's codes are those of its own scale"


def test_rows_decided_by_construction():
    """The constructed rows on the device: every byte equals the host's (``test_constructed_rows_have_the_stated_bytes_on_the_host``
    states them as literals) -- zero rows and negative zeros at the floor scale, the floor on both sides of its knee, one value
    in the first / the last column of either half, exact ties and subnormal codes in both halves under one scale, and the
    largest code at every row maximum, the clamp included -- also with each row between a row of tiny and a row of huge values
    (a row's sums and its maximum never cross into a neighbour)."""
    dev = _device_or_skip()
    a, b, weight_a, weight_b, y, names = constructed_rows(dev)
    want_codes, want_scales = quantize_rows(y)
    got = _snap(_entry(dev), (a, b, weight_a, weight_b))
    assert_bytes(got["codes"], got["scales"], want_codes, want_scales, label="the constructed rows")
    literals = _constructed_literals(names)
    codes = got["codes"].cpu()
    for row, name in enumerate(names):
        assert torch.equal(codes[row], literals[name][1]), f"{name}: the device's codes are not the stated literals"
    tiny, huge = torch.full((HIDDEN,), 2.0**-40, dtype=BF16, device=dev), torch.full((HIDDEN,), 3.0e38, dtype=BF16, device=dev)
    between_a = torch.stack([row for r in range(len(names)) for row in (tiny, a[r], huge)])
    between_b = torch.stack([row for r in range(len(names)) for row in (huge, b[r], tiny)])
    mixed = _snap(_entry(dev), (between_a, between_b, weight_a, weight_b))
    middle = list(range(1, 3 * len(names), 3))
    _assert_same({name: t[middle] for name, t in mixed.items()}, got, "each constructed row between a tiny and a huge row")


def test_nan_and_infinity_rows_touch_only_their_row():
    """A row whose halves hold a NaN or an infinity leaves its OWN codes and scale unspecified.  Every other row of the call
    writes the bytes it writes without such a neighbour.  What the affected rows hold is one line of the run's "measured"
    section, never an assertion."""
    dev = _device_or_skip()
    import frost_routing

    k = _entry(dev)
    rows = 9
    a, b, weight_a, weight_b = make_operands(rows, seed=41, kind="random")
    dirty_a, dirty_b = a.clone(), b.clone()
    affected = {2: ("one NaN in a", dirty_a, float("nan")), 4: ("+inf in b", dirty_b, float("inf")), 6: ("-inf in a", dirty_a, float("-inf"))}
    for row, (_, half, value) in affected.items():
        half[row, 777 + row] = value
    dirty_b[8] = float("nan")
    affected[8] = ("a row of NaN in b", dirty_b, float("nan"))
    got = _snap(k, tuple(t.to(dev) for t in (dirty_a, dirty_b, weight_a, weight_b)))
    want = _snap(k, tuple(t.to(dev) for t in (a, b, weight_a, weight_b)))
    others = [r for r in range(rows) if r not in affected]
    _assert_same({n: t[others] for n, t in got.items()}, {n: t[others] for n, t in want.items()}, "the rows beside a non-finite row")
    seen = []
    for row, (what, _, _) in affected.items():
        bits = int(got["scales"].view(torch.int32)[row, 0]) & 0xFFFFFFFF
        codes = sorted(set(got["codes"][row].tolist()))
        seen.append(f"{what}: scale bits 0x{bits:08x}, {len(codes)} distinct codes {[hex(c) for c in codes[:6]]}")
    frost_routing.measured("norm pair + quantize decode step, rows with a NaN or an infinity (reported, not asserted)", "; ".join(seen))


def test_operands_bind_as_served():
    """The operand forms the entry serves write the bytes of the plain contiguous call on the same values: both weight shapes;
    ``a``, ``b`` or both as the rows of a WIDER slab (the columns between two rows hold huge values that no row may read); ``b``
    as one token of every sequence of a ``[rows, tokens, hidden]`` slab; ONE tensor as both halves; and outputs taller than the
    call at the smallest alignment their stores need (``codes`` at an address that is 8 and not 16 bytes aligned, ``scales`` at
    one that is 4 and not 8) with every byte outside the call's rows untouched."""
    dev = _device_or_skip()
    k = _entry(dev)
    rows = 5
    a, b, weight_a, weight_b = make_operands(rows, seed=31, kind="structured")
    plain = tuple(t.to(dev) for t in (a, b, weight_a, weight_b))
    want = _snap(k, plain)
    assert_composition(want["codes"], want["scales"], plain, label="the contiguous call")
    two_d = (plain[2].reshape(1, HIDDEN), plain[3].reshape(1, HIDDEN))
    variants = {
        "weights [1, hidden]": (plain[0], plain[1], *two_d),
        "a as the rows of a wider slab": (rows_of_a_slab(a, dev), *plain[1:]),
        "b as the rows of a wider slab": (plain[0], rows_of_a_slab(b, dev), *plain[2:]),
        "both as the rows of wider slabs": (rows_of_a_slab(a, dev), rows_of_a_slab(b, dev, extra=40), *plain[2:]),
        "b as one token of every sequence": (plain[0], kept_token_rows(b, dev), *plain[2:]),
    }
    for what, operands in variants.items():
        _assert_same(_snap(k, operands), want, what)
    _assert_same(_snap(k, (plain[0], plain[0], *plain[2:])), _snap(k, (plain[0], plain[0].clone(), *plain[2:])), "one tensor as both halves")
    extra = 2
    raw_codes = torch.full(((rows + extra) * WIDTH + 64,), 0xA5, dtype=U8, device=dev)
    raw_scales = torch.full((4 * (rows + extra) + 64,), 0xA5, dtype=U8, device=dev)
    codes = raw_codes[8 : 8 + (rows + extra) * WIDTH].view(E4M3).reshape(rows + extra, WIDTH)
    scales = raw_scales[4 : 4 + 4 * (rows + extra)].view(FP32).reshape(rows + extra, 1)
    assert codes.data_ptr() % 16 == 8 and scales.data_ptr() % 8 == 4
    got_codes, got_scales = k(*plain, codes, scales)
    torch.cuda.synchronize()
    assert got_codes is codes and got_scales is scales
    _assert_same(dict(codes=codes[:rows], scales=scales[:rows]), want, "taller outputs at the smallest alignment")
    assert bool((raw_codes[:8] == 0xA5).all()) and bool((raw_codes[8 + rows * WIDTH :] == 0xA5).all()), "a code byte outside the call's rows"
    assert bool((raw_scales[:4] == 0xA5).all()) and bool((raw_scales[4 + 4 * rows :] == 0xA5).all()), "a scale byte outside the call's rows"


# ---------------------------------------------------------------------------------------------------------------------------
# device: ownership, the launch arms, the compile, capture, the warm path
# ---------------------------------------------------------------------------------------------------------------------------
def test_output_ownership_per_output():
    """An output the caller passes is returned as given; one it does not pass is the entry's own of that row count -- each slot
    alone.  The entry-owned pair has the call's rows; another row count has another pair; a taller caller-owned output keeps
    its rows past the call."""
    dev = _device_or_skip()
    k = make_entry(dev)
    rows = 5
    operands = make_operands(rows, dev, seed=51)
    want = _snap(k, operands)
    codes, scales = k(*operands)
    torch.cuda.synchronize()
    owned = k.outputs(rows)
    assert codes is owned["codes"] and scales is owned["scales"] and tuple(codes.shape) == (rows, WIDTH) and tuple(scales.shape) == (rows, 1)
    assert codes.dtype == E4M3 and scales.dtype == FP32
    _assert_same(dict(codes=codes, scales=scales), want, "entry-owned outputs")
    mine = _outs(rows, dev, extra=3)
    got_codes, got_scales = k(*operands, codes=mine["codes"])
    torch.cuda.synchronize()
    assert got_codes is mine["codes"] and got_scales is owned["scales"]
    _assert_same(dict(codes=got_codes[:rows], scales=got_scales), want, "caller-owned codes, entry-owned scales")
    owned["codes"].view(U8).fill_(0)
    got_codes, got_scales = k(*operands, scales=mine["scales"])
    torch.cuda.synchronize()
    assert got_codes is owned["codes"] and got_scales is mine["scales"]
    _assert_same(dict(codes=got_codes, scales=got_scales[:rows]), want, "entry-owned codes, caller-owned scales")
    _assert_untouched(mine, rows, "a taller caller-owned output")
    two = tuple(t[:2] for t in operands[:2]) + operands[2:]
    assert k(*two)[0] is k.outputs(2)["codes"] and k.outputs(2)["codes"] is not owned["codes"] and set(k.buffers) == {2, rows}
    torch.cuda.synchronize()


@pytest.mark.parametrize("rows", (1, 17, MAX_ROWS))
def test_bit_neutral_arms_write_the_default_bytes(rows):
    """The wait arm and the release + wait arm write the bytes of the plain arm (an idle stream: the wait returns at once)."""
    dev = _device_or_skip()
    operands = make_operands(rows, dev, seed=60 + rows, kind="structured")
    want = _snap(_entry(dev), operands)
    for arm, arm_id in zip(LAUNCH_ARMS[1:], LAUNCH_ARM_IDS[1:]):
        _assert_same(_snap(_entry(dev, arm), operands), want, f"{arm_id} rows {rows}")


def test_release_overlaps_a_dependent_without_changing_bytes():
    """The release with a dependent on the stream: the step built with ``pdl=True`` (release + wait) followed by launches that
    carry the programmatic-stream-serialization attribute, wait, and copy the step's ``codes`` and ``scales``
    (``pdl_dependent_copy.DependentCopy``).  The dependent may start while the step runs; its wait holds its reads.  Eager and
    captured in a CUDA graph, at 2 and 32 rows: the copied bytes are those of the plain step."""
    dev = _device_or_skip()
    from pdl_dependent_copy import DependentCopy

    copy = DependentCopy(dev)
    k = make_entry(dev, (True, None))
    assert k.cfg.PDL and k.cfg.PDL_RELEASE
    for rows in (2, 32):
        operands = make_operands(rows, dev, seed=61 + rows)
        want = _snap(_entry(dev), operands)
        k.compile(rows)
        copies = dict(codes=torch.zeros(rows, WIDTH, dtype=U8, device=dev), scales=torch.zeros(rows, 1, dtype=FP32, device=dev))

        def chain():
            codes, scales = k(*operands)
            copy(codes, copies["codes"])
            copy(scales, copies["scales"])

        chain()  # eager (also compiles the dependent)
        torch.cuda.synchronize()
        _assert_same(copies, want, f"eager chain rows {rows}")
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph):
                chain()
            for _ in range(3):
                for t in (*copies.values(), *k.outputs(rows).values()):  # the step's own outputs too: the replay must rewrite them
                    t.view(U8).fill_(0x33)
                graph.replay()
                torch.cuda.synchronize()
                _assert_same(copies, want, f"captured chain rows {rows}")
        finally:
            graph.reset()  # a test-owned graph is reset before the cell ends, also when it fails


#: the rows of the slab the early-releasing writer walks in the two cells below: as many bytes as its passes need to outlast the
#: start of a dependent launch (the slab of the other row steps' cells, at this step's width of a half)
_WRITER_ROWS = 1006


@pytest.mark.parametrize("written", ("a", "b"))
def test_wait_holds_every_read_behind_a_predecessor_that_released_early(written):
    """The POSITION of the dependent-launch wait, on a device, for each half.  The stream predecessor is a launch that releases
    its dependents as its FIRST statement and only then writes the half ``written`` (``pdl_dependent_copy.EarlyReleaseWriter``:
    one thread block walks the slab in many passes, of which only the last leaves the written values).  The step's kernel
    therefore STARTS while that half holds other bytes, and its wait is the only thing that holds its reads.

    The positive control comes first: a dependent WITHOUT a wait copies the slab's last row behind the same writer and must read
    other bytes than the written ones, launched eagerly and replayed from a CUDA graph.  Only behind that observation does a
    pass of the step show anything; where the early start does not reproduce at all, the cell SKIPS (a coverage gap, not a
    pass), and either outcome is one line of the run's "measured" section.

    Then the step, in the wait and the release + wait arm, eager and captured: codes and scales are bitwise those of the plain
    step on the written values.  A kernel that read a row of the half in front of its wait fails here.  The eager launches are
    WARM ones: the first launch of a freshly compiled kernel has been observed to wait for the work in flight and would show
    nothing."""
    dev = _device_or_skip()
    import frost_routing
    from pdl_dependent_copy import DependentCopy, EarlyReleaseWriter

    rows = _WRITER_ROWS
    new = make_operands(rows, dev, seed=67)
    stale = make_operands(rows, dev, seed=68)
    position = INPUTS.index(written)
    slab = stale[position].clone()
    operands = tuple(slab if i == position else t for i, t in enumerate(new))
    writer, unwaited = EarlyReleaseWriter(dev), DependentCopy(dev, wait=False)
    seen = torch.zeros(HIDDEN, dtype=BF16, device=dev)

    def control():
        writer(new[position], slab)
        unwaited(slab[-1], seen)  # no wait: it reads whatever the last row holds when it starts

    def early_starts(run):
        """How many of four runs of the control read other bytes than the written ones (the dependent started in front of the write)."""
        count = 0
        for _ in range(4):
            slab.copy_(stale[position])
            seen.view(torch.int16).fill_(0)
            torch.cuda.synchronize()  # an idle stream: the writer is the dependent's only predecessor in flight
            run()
            torch.cuda.synchronize()
            assert torch.equal(slab.view(torch.int16), new[position].view(torch.int16)), "the writer leaves the written bytes"
            count += int(not torch.equal(seen.view(torch.int16), new[position][-1].view(torch.int16)))
        return count

    control()  # compiles both launches
    torch.cuda.synchronize()
    eager = early_starts(control)
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            control()
        captured = early_starts(graph.replay)
    finally:
        graph.reset()
    key = f"norm pair + quantize decode step, the wait behind an early-releasing predecessor that writes {written}"
    seen_text = f"the control (a dependent without a wait) read other bytes than the written ones in {eager} of 4 eager launches and {captured} of 4 replays"
    if eager + captured == 0:
        frost_routing.measured(key, f"NOT COMPARED: {seen_text} -- the early start did not reproduce on this device")
        pytest.skip(f"{seen_text}: the early start did not reproduce on this device (a coverage gap, not a pass)")
    want = _snap(_entry(dev), new)
    compared, differing = 0, []
    for arm, arm_id in zip(LAUNCH_ARMS[1:], LAUNCH_ARM_IDS[1:]):
        k = _entry(dev, arm)
        k.compile()
        outs = _outs(rows, dev)

        def chain():
            writer(new[position], slab)  # releases at its entry, then writes the half
            k(*operands, **outs)  # may start at once; every read of the half is behind its wait

        def restore():
            slab.copy_(stale[position])
            outs["codes"].view(U8).fill_(0xA5)
            outs["scales"].fill_(-7.0)
            torch.cuda.synchronize()  # an idle stream: the writer is the step's only predecessor in flight

        def compare(label):
            nonlocal compared
            torch.cuda.synchronize()
            compared += 1
            try:
                _assert_same(outs, want, f"{arm_id}, {label}")
            except AssertionError as err:
                differing.append(str(err))

        restore()
        chain()  # the kernel's first launch cannot start early (the docstring): warm-up only
        for _ in range(2):
            restore()
            chain()
            compare("eager")
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph):
                chain()
            for _ in range(2):
                restore()
                graph.replay()
                compare("captured")
        finally:
            graph.reset()
    text = f"{compared - len(differing)} of {compared} launches of the step equal the plain step; {seen_text}"
    frost_routing.measured(key, ("COMPARED, equal: " if not differing else "FAILED: ") + text)
    assert not differing, f"behind the early-releasing writer {len(differing)} of {compared} launches differ from the plain step:\n" + "\n".join(differing)


def test_release_reaches_a_dependent_while_the_predecessor_still_runs():
    """``pdl=True`` is a fact of the LAUNCH as well as of the kernel: the launch carries the programmatic-stream-serialization
    attribute, so the step starts when its stream predecessor releases, and the step's own release -- its first statement -- lets
    ITS dependent start while that predecessor still runs.  On a device: a predecessor that releases first and only then writes a
    slab (``pdl_dependent_copy.EarlyReleaseWriter``), the release + wait step on other operands, then a dependent WITHOUT a
    wait that copies the slab's last row.  That copy reads other bytes than the written ones only when the step started before
    the predecessor finished and released in front of its own wait; behind a step launched without the attribute it starts
    after the predecessor and reads the written bytes every time.

    The positive control comes first (the same copy directly behind the writer); where the early start does not reproduce at
    all the cell SKIPS -- a coverage gap, not a pass.  Eager launches are warm ones, and the chain is also replayed from a CUDA
    graph.  The step's own bytes are those of the plain step throughout."""
    dev = _device_or_skip()
    import frost_routing
    from pdl_dependent_copy import DependentCopy, EarlyReleaseWriter

    new = make_operands(_WRITER_ROWS, dev, seed=77)[0]
    stale = make_operands(_WRITER_ROWS, dev, seed=78)[0]
    slab = stale.clone()
    operands = make_operands(8, dev, seed=79)  # the step's own operands: nobody writes them
    want = _snap(_entry(dev), operands)
    writer, unwaited = EarlyReleaseWriter(dev), DependentCopy(dev, wait=False)
    seen = torch.zeros(HIDDEN, dtype=BF16, device=dev)
    k = _entry(dev, (True, None))
    k.compile()
    outs = _outs(8, dev)

    def control():
        writer(new, slab)
        unwaited(slab[-1], seen)  # no wait: it reads whatever the last row holds when it starts

    def chain():
        writer(new, slab)  # releases at its entry, then writes the slab
        k(*operands, **outs)  # starts at that release, releases as its first statement, then waits for the writer
        unwaited(slab[-1], seen)  # the STEP's dependent: it starts at the step's release

    def early_starts(run, runs=4):
        """How many runs copied other bytes than the written ones (the copy started in front of the writer's last pass)."""
        count = 0
        for _ in range(runs):
            slab.copy_(stale)
            seen.view(torch.int16).fill_(0)
            torch.cuda.synchronize()  # an idle stream: the writer is the only work in flight
            run()
            torch.cuda.synchronize()
            assert torch.equal(slab.view(torch.int16), new.view(torch.int16)), "the writer leaves the written bytes"
            count += int(not torch.equal(seen.view(torch.int16), new[-1].view(torch.int16)))
        return count

    def eager_and_captured(run):
        run()  # compiles on first use; the first launch of a compiled kernel does not start early
        torch.cuda.synchronize()
        eager = early_starts(run)
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph):
                run()
            captured = early_starts(graph.replay)
        finally:
            graph.reset()
        return eager, captured

    key = "norm pair + quantize decode step, the release in front of the wait reaches a dependent"
    controls = eager_and_captured(control)
    if sum(controls) == 0:
        frost_routing.measured(key, "NOT COMPARED: the control (a dependent without a wait behind the writer) never started early on this device")
        pytest.skip("the early start did not reproduce on this device (a coverage gap, not a pass)")
    through = eager_and_captured(chain)
    torch.cuda.synchronize()
    _assert_same(outs, want, "the step between the writer and the dependent")
    text = f"behind the step the dependent started early in {through[0]} of 4 eager launches and {through[1]} of 4 replays"
    text += f"; the control in {controls[0]} and {controls[1]}"
    frost_routing.measured(key, ("COMPARED: " if sum(through) else "FAILED: ") + text)
    assert sum(through) > 0, f"the step's release never reached its dependent while the predecessor ran ({text})"


def test_one_compile_serves_every_row_count_and_binds_no_operand(monkeypatch):
    """``compile()`` needs no operand and allocates no output; behind it every row count, every row stride and every output is a
    launch of the ONE compiled kernel (a second trace-compile would raise here)."""
    dev = _device_or_skip()
    import cutlass.cute as cute

    k = make_entry(dev, (True, None))
    k.compile()
    assert len(k.compiled) == 1 and not k.buffers, "compile() allocates no output"
    _entry(dev).compile()  # the plain entry the bytes are compared with compiles before the compile is forbidden

    def forbidden(*args, **kwargs):
        raise AssertionError("a second trace-compile")

    monkeypatch.setattr(cute, "compile", forbidden)
    k.compile()
    k.compile(3)
    assert set(k.buffers) == {3}
    for rows in (1, 8, 17, 297, MAX_ROWS):
        a, b, weight_a, weight_b = make_operands(rows, seed=70 + rows)
        operands = (rows_of_a_slab(a, dev), kept_token_rows(b, dev), weight_a.to(dev), weight_b.to(dev))
        _assert_same(_snap(k, operands), _snap(_entry(dev), (a.to(dev), b.to(dev), *operands[2:])), f"one compile, rows {rows}")
    assert len(k.compiled) == 1 and len(k.kernel_symbols_for(1)) == 1


def test_compile_declines_a_dsl_below_the_floor_before_the_kernel_is_built(monkeypatch):
    dev = _device_or_skip()
    from cudnn.frost import buffers

    monkeypatch.setattr(buffers, "_DSL_STATE", (True, ("nvidia-cutlass-dsl", "4.7.1")))
    k = make_entry(dev)
    with pytest.raises(NotImplementedError, match="found 4.7.1"):
        k.compile()
    with pytest.raises(NotImplementedError, match="found 4.7.1"):
        k(*make_operands(1, dev))
    assert not k.compiled and not k.buffers


def test_graph_capture_replays_bitwise_with_eager():
    """Several launches captured into one CUDA graph after ``compile(rows)``: the replay is bitwise the eager run, and after the
    operands change IN PLACE the replay is bitwise a fresh eager run on the new values (every operand is a launch argument: the
    graph holds addresses, never values)."""
    dev = _device_or_skip()
    rows = 6
    arms = ((True, None), (True, False), (True, None), (None, None))
    entries = [_entry(dev, arm) for arm in arms]
    for k in entries:
        k.compile(rows)
    sets = [make_operands(rows, dev, seed=100 + i, kind="structured" if i == 1 else "random") for i in range(len(arms))]
    outs = [_outs(rows, dev) for _ in arms]

    def eager():
        return [_snap(k, operands) for k, operands in zip(entries, sets)]

    want = eager()
    graph = torch.cuda.CUDAGraph()

    def replay():
        for o in outs:
            o["codes"].view(U8).fill_(0x55)
            o["scales"].fill_(0.0)
        graph.replay()
        torch.cuda.synchronize()
        return outs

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
    """The warm path: with caller-owned outputs and with entry-owned outputs of a row count that was already called, three calls
    allocate no device memory, and a call under ``set_sync_debug_mode('error')`` raises nothing (no device read reaches the
    host)."""
    dev = _device_or_skip()
    rows = 8
    k = make_entry(dev, (True, None))
    operands = make_operands(rows, dev, seed=81)
    mine = _outs(rows, dev)
    want = _snap(k, operands)
    k(*operands, **mine)
    k(*operands)
    torch.cuda.synchronize()
    k(*operands)  # the call that sees the pair's allocation complete drops its record
    torch.cuda.synchronize()
    allocated = torch.cuda.memory_stats(dev)["allocation.all.allocated"]
    previous = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        for _ in range(3):
            k(*operands, **mine)
            k(*operands)
    finally:
        torch.cuda.set_sync_debug_mode(previous)
    torch.cuda.synchronize()
    assert torch.cuda.memory_stats(dev)["allocation.all.allocated"] == allocated, "a warm call allocated device memory"
    _assert_same(mine, want, "the warm calls' bytes")
    _assert_same(k.outputs(rows), want, "the warm calls' entry-owned bytes")


# The allocation of an entry-owned pair is stream work of the stream that allocated it (``cudnn.frost.init_order``): the entry
# does not initialize the pair, but torch fills it under deterministic algorithms and a recycled block can carry a queued write.
# The cells below warm an entry with CALLER-OWNED outputs (it has no pair yet), park a side stream behind a delay kernel, let
# ``outputs(rows)`` / ``compile(rows)`` allocate the pair on it and launch from the original stream while that work is still
# queued (``init_order_schedules`` says what every such cell must do).
def _warm_entry_without_a_pair(dev, rows, seed, arm=(None, None)):
    """``(entry, operands, want)``: the entry of launch arm ``arm`` warmed by a real launch into caller-owned outputs, whose bytes
    -- held to the composition -- are ``want``."""
    k = make_entry(dev, arm)
    operands = make_operands(rows, dev, seed=seed)
    want = _snap(k, operands)
    assert_composition(want["codes"], want["scales"], operands, label=f"rows {rows}: caller-owned outputs")
    assert not k.buffers, "the warm-up allocated an entry-owned pair"
    warm_fills(dev, E4M3, U8, FP32)
    return k, operands, want


def _pair_blocks(dev, rows):
    return [torch.empty(rows, WIDTH, dtype=U8, device=dev), torch.empty(rows, 1, dtype=FP32, device=dev)]


def _park_the_pairs_allocation(dev, k, rows, fill, allocate=None):
    """``outputs(rows)`` (or ``allocate()``) on a side stream parked behind a delay, with stream work queued on the pair's blocks:
    the event that is pending while that work is."""
    recycled = []

    def work():
        if fill.startswith("a previous owner"):
            recycled.append(previous_owner(lambda: torch.empty(rows, WIDTH, dtype=U8, device=dev), 0xEE))
            k.outputs(rows) if allocate is None else allocate()
        else:
            with deterministic_fill():
                k.outputs(rows) if allocate is None else allocate()

    marker = park(pooled(dev, lambda: _pair_blocks(dev, rows)), work)
    if recycled and k.outputs(rows)["codes"].data_ptr() != recycled[0]:
        pytest.skip("the allocator did not hand the freed block to the entry: the schedule shows nothing")
    return marker


@pytest.mark.usefixtures("settled_records")
@pytest.mark.parametrize("outputs_reach_the_call", ("by default", "the pair passed back", "the codes passed back"))
@pytest.mark.parametrize("fill", ("the fill torch adds under deterministic algorithms", "a previous owner's fill of a recycled block"))
def test_warm_launch_waits_for_what_the_allocating_stream_still_owes_the_entry_owned_pair(fill, outputs_reach_the_call):
    """The launch that writes the entry-owned pair -- by default, or as the tensors ``outputs(rows)`` returned, passed back -- is
    ordered behind the stream work queued on the pair's blocks although the host does not wait; unordered, that work lands on
    the kernel's bytes."""
    dev = _device_or_skip()
    rows = 7
    k, operands, want = _warm_entry_without_a_pair(dev, rows, 131)
    pending = _park_the_pairs_allocation(dev, k, rows, fill)
    pair = k.outputs(rows)
    if outputs_reach_the_call == "by default":
        codes, scales = k(*operands)
    elif outputs_reach_the_call == "the pair passed back":
        codes, scales = k(*operands, pair["codes"], pair["scales"])
    else:
        codes, scales = k(*operands, codes=pair["codes"])
    assert not pending.query(), "the call did not overlap the pending work (or it waited on the host)"
    torch.cuda.synchronize()
    assert codes is pair["codes"] and scales is pair["scales"]
    _assert_same(dict(codes=codes, scales=scales), want, f"the entry-owned pair behind {fill}, {outputs_reach_the_call}")


@pytest.mark.usefixtures("settled_records")
def test_pair_allocated_by_compile_is_ordered_like_one_allocated_by_outputs():
    """The entry's OTHER allocating route: ``compile(rows)`` on the parked side stream (under deterministic algorithms), then a
    call by default on the original stream.  The entry is the release + wait arm: a launch that carries the
    programmatic-stream-serialization attribute is ordered behind the pending work like a plain one."""
    dev = _device_or_skip()
    rows = 7
    k, operands, want = _warm_entry_without_a_pair(dev, rows, 136, arm=(True, None))
    pending = _park_the_pairs_allocation(dev, k, rows, "the fill torch adds under deterministic algorithms", allocate=lambda: k.compile(rows))
    assert set(k.buffers) == {rows}, "compile(rows) did not allocate the pair"
    codes, scales = k(*operands)
    assert not pending.query(), "the call did not overlap the pending work (or it waited on the host)"
    torch.cuda.synchronize()
    _assert_same(dict(codes=codes, scales=scales), want, "the pair allocated by compile on another stream")


@pytest.mark.usefixtures("settled_records")
def test_warm_call_does_nothing_for_an_allocation_whose_stream_work_is_complete(monkeypatch):
    """A record is dropped by the first call that sees its event complete -- one with caller-owned outputs too -- and then the
    warm path is what it was: calls with the entry-owned pair and with caller-owned outputs allocate no device memory, raise
    nothing under ``set_sync_debug_mode('error')``, read or wait for no event and no stream, and do not enter the ordering step."""
    dev = _device_or_skip()
    rows = 8
    k, operands, want = _warm_entry_without_a_pair(dev, rows, 135)
    pending = _park_the_pairs_allocation(dev, k, rows, "the fill torch adds under deterministic algorithms")
    codes, scales = k(*operands)
    assert not pending.query(), "the call did not overlap the pending work (or it waited on the host)"
    torch.cuda.synchronize()
    _assert_same(dict(codes=codes, scales=scales), want, "the call that met the pending fill")
    mine = _outs(rows, dev)
    k(*operands, **mine)  # caller-owned outputs: the call writes no entry-owned byte and still drops what is complete
    assert not k._pending, "a complete record was kept by a call that does not write its allocation"
    touched = []
    monkeypatch.setattr(init_order, "order_behind", lambda *a, **kw: touched.append("the ordering step"))
    for name in ("query", "synchronize", "wait"):
        monkeypatch.setattr(torch.cuda.Event, name, lambda *a, _name=name, **kw: touched.append(f"Event.{_name}"))
    for name in ("wait_event", "wait_stream", "synchronize"):
        monkeypatch.setattr(torch.cuda.Stream, name, lambda *a, _name=name, **kw: touched.append(f"Stream.{_name}"))
    allocated = torch.cuda.memory_stats(dev)["allocation.all.allocated"]
    previous = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        for _ in range(3):
            k(*operands)
            k(*operands, **mine)
    finally:
        torch.cuda.set_sync_debug_mode(previous)
    monkeypatch.undo()
    torch.cuda.synchronize()
    assert not touched, f"a warm call behind a complete allocation touched {sorted(set(touched))}"
    assert torch.cuda.memory_stats(dev)["allocation.all.allocated"] == allocated, "a warm call allocated device memory"
    _assert_same(dict(codes=codes, scales=scales), want, "the warm calls' entry-owned bytes")
    _assert_same(mine, want, "the warm calls' caller-owned bytes")


def test_warm_entry_rejects_a_bad_binding_before_the_compiled_kernel_is_looked_up():
    """A declined call launches nothing: behind a warm entry every decline of an operand leaves the sentinel bytes of the passed
    outputs, and the entry serves the next call as before."""
    dev = _device_or_skip()
    k = make_entry(dev)
    a, b, weight_a, weight_b = operands = make_operands(2, dev)
    want = _snap(k, operands)
    sentinel = _outs(2, dev, codes_fill=0x77, scales_fill=-3.0)
    with pytest.raises(TypeError, match="step: a must be torch.bfloat16"):
        k(a.float(), b, weight_a, weight_b, **sentinel)
    with pytest.raises(ValueError, match="every operand must live on one device"):
        k(a, b.cpu(), weight_a, weight_b, **sentinel)
    with pytest.raises(ValueError, match=r"step: b must be \[2, 5120\], the rows of a"):
        k(a, b[:1], weight_a, weight_b, **sentinel)
    with pytest.raises(ValueError, match="weight_b must be"):
        k(a, b, weight_a, weight_b[:4096].contiguous(), **sentinel)
    with pytest.raises(TypeError, match="codes must be torch.float8_e4m3fn"):
        k(*operands, codes=sentinel["codes"].view(U8), scales=sentinel["scales"])
    with pytest.raises(ValueError, match="at least one row"):
        k(a[:0], b[:0], weight_a, weight_b, **sentinel)
    with pytest.raises(NotImplementedError, match=f"at most {MAX_ROWS} rows"):
        tall = torch.zeros(1, HIDDEN, dtype=BF16, device=dev).expand(MAX_ROWS + 1, HIDDEN)
        k(tall, tall, weight_a, weight_b, **sentinel)
    z = torch.ones((1, 1), device=dev, dtype=torch.complex64)  # its ``.conj().imag``: a contiguous fp32 view with the lazy negative bit
    with pytest.raises(NotImplementedError, match="needs scales without the lazy negative bit"):
        k(a[:1], b[:1], weight_a, weight_b, codes=sentinel["codes"], scales=z.conj().imag)
    with pytest.raises(NotImplementedError, match="needs weight_a without the lazy negative bit"):
        k(a, b, torch._neg_view(weight_a), weight_b, **sentinel)
    torch.cuda.synchronize()
    assert torch.view_as_real(z).flatten().tolist() == [1.0, 0.0], "a declined warm call wrote the storage under the view"
    _assert_untouched(sentinel, 0, "a declined warm call", codes_fill=0x77, scales_fill=-3.0)
    _assert_same(_snap(k, operands), want, "the entry after the declines")


def test_entry_on_another_device_launches_there_and_keeps_the_callers_device_current():
    """The device is implicit state exactly like the stream: an entry built for a device that is NOT the caller's current one
    compiles and launches there, returns that device's bytes, and leaves the caller's current device as it was."""
    _device_or_skip()
    if torch.cuda.device_count() < 2:
        pytest.skip("two CUDA devices are required")
    other = torch.device("cuda", (torch.cuda.current_device() + 1) % torch.cuda.device_count())
    cc = torch.cuda.get_device_capability(other)
    if not entry.cc_supported(cc) or entry._dsl_error(cc) is not None:
        pytest.skip(f"the second device (cc {cc[0]}.{cc[1]}) is not served")
    current = torch.cuda.current_device()
    k = make_entry(other)
    *operands, y = exact_operands(*_exact_cases()["the row maximum in b"], exact_signs(3, 91), exact_signs(3, 92), other)
    codes, scales = k(*operands)
    torch.cuda.synchronize(other)
    assert torch.cuda.current_device() == current and codes.device == other and scales.device == other
    assert_bytes(codes, scales, *quantize_rows(y), label="an entry on a non-current device")


@pytest.mark.parametrize("arm, arm_id", list(zip(LAUNCH_ARMS, LAUNCH_ARM_IDS)), ids=LAUNCH_ARM_IDS)
@pytest.mark.parametrize("rows", (1, 6, 300))
def test_launch_facts_equal_the_profilers_record_of_a_launch(rows, arm, arm_id):
    """One call is ONE kernel launch whose profiler record equals the entry's launch facts: the kernel's name is the entry's
    symbol of the compiled form -- which carries the form's text directly behind the kernel's name -- and grid, block and shared
    memory are the launch shape (one thread block per row, 640 threads, 240 bytes).  Before the first compile the entry names
    no symbol."""
    dev = _device_or_skip()
    k = make_entry(dev, arm)
    assert k.kernel_symbols_for(rows) == (), "nothing is compiled yet"
    operands = make_operands(rows, dev, seed=95)
    outs = _outs(rows, dev)
    record = assert_facts_equal_the_launch(k, lambda: k(*operands, **outs), rows)
    head = SYMBOL + str(k.cfg)
    assert record.name.startswith(head + "_") and len(head) <= 100, record.name
    assert k.kernel_symbols_for(rows) == (record.name,) == k.kernel_symbols_for(MAX_ROWS), "one compiled kernel answers every row count"
    assert k.form_for(rows) == asdict(k.cfg) and k.launch_shape_for(rows) == ((rows, 1, 1), (640, 1, 1), 240)


def test_thread_blocks_per_sm_bound_holds_on_this_part():
    """``CTAS_PER_SM`` bounds the thread blocks of the entry's form that one SM holds on every served part: this part's thread
    limit fits at least one and never more than the bound.  A part whose SM holds fewer threads holds fewer blocks, and the
    compiled kernel's registers can bind before either."""
    dev = _device_or_skip()
    cfg = _cfg()
    limit = torch.cuda.get_device_properties(dev).max_threads_per_multi_processor
    fit = limit // cfg.THREADS
    assert 1 <= fit <= cfg.CTAS_PER_SM, f"{fit} thread blocks of {cfg.THREADS} threads fit this part's {limit} threads per SM; the bound is {cfg.CTAS_PER_SM}"
