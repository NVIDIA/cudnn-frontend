# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The attention gate + row quantize decode step (``cudnn.AttentionGateRowQuantDecode``): one launch that gates every row of a bf16
slab with the sigmoid of a second slab and quantizes the gated row to E4M3 under its own scale, the row maximum over 448 with a
floor.

HOST cells (no device of the served class is needed): the width's structure and the thread plan it decides, the typed declines of
the constructor and of every operand, the order of a launch behind an entry-owned allocation on stand-ins, the compute-capability
and CuTe DSL gates, the launch facts against the configuration arithmetic, the exports and the import boundary, the reference's
own parts, its declared zones and what it refuses (a wrong chain at any gate of the rows that hold one gate each), and the
kernel's rendering for every claimed target (what synchronizes and that every thread reaches it, where the dependent-launch
wait and release sit, which statement feeds which along the rounding chain).

DEVICE cells (a compute capability 10.x part; skipped elsewhere, which is a coverage gap and never a pass): the codes and the
scales against the reference of ``gate_quant_utils`` (the existence form: every code is the code of a bf16 neighbour of the exact
gated value under the row's stored scale, the true nearest wherever it is decided, and the scale is the rule's scale of such
values) -- random, adversarial and structured rows at 1 .. 160 rows, every gate pattern in rows of consecutive patterns (which
see a gated value down to about ``2**-19`` of its row's largest: the gates from -17 up), every gate from -8 down to the last one
above the overflow of the exponential in a row of its OWN (each row's scale and codes are the chain's at that one gate), rows
whose bytes are stated here as literals (zero rows, the floor on both sides of its knee, exact rounding ties, the saturated
codes, a maximum in the first and in the last column, gates that pass, halve and switch off), every gate at and below the
overflow of the exponential and the one beside it, the two sides of each change of regime, a recorded pair on which the chain
leaves the true nearest -- rows of wider slabs and a
repeated row, rows that hold a NaN or an infinity (only their own row is affected), output ownership, the launch arms
(bit-neutral; the wait behind a predecessor that released early; the release beside a dependent), one compile for every row
count, CUDA-graph replay, the warm path, the order behind a pending allocation on another stream, and the launch facts against
the profiler's record of a launch.
"""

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

from gate_quant_utils import (  # noqa: E402  (the launch arms, the operand builders, the reference, the device gate)
    MARGIN_ULP32,
    ROW_FLOOR_BITS,
    ROW_KNEE_PATTERN,
    ROW_LAUNCH_ARM_IDS,
    ROW_LAUNCH_ARMS,
    ROW_WIDTH,
    _bits,
    _row_device_or_skip,
    assert_row_bitwise,
    assert_row_reference,
    bf16_from_patterns,
    e4m3_encode,
    e4m3_values,
    fp64_bracket,
    make_row_entry,
    make_row_operands,
    row_margin,
    row_members,
    row_quantize,
    row_scales,
    rows_off_the_row_reference,
)

from cudnn.attention_gate.frost import gate_row_quant_decode as entry  # noqa: E402
from cudnn.attention_gate.frost.kernel import gate_row_quant_decode_config as kcfg  # noqa: E402
from cudnn.frost import init_order, pdl  # noqa: E402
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

BF16, U8, E4M3, FP32 = torch.bfloat16, torch.uint8, torch.float8_e4m3fn, torch.float32
WIDTH = ROW_WIDTH
VEC = kcfg.VEC
MAX_ROWS = kcfg.MAX_ROWS
LAUNCH_ARMS, LAUNCH_ARM_IDS = ROW_LAUNCH_ARMS, ROW_LAUNCH_ARM_IDS
SYMBOL = "cudnn_kernel_cutlass_frost_attention_gate_row_quant_"
MEASURED = "attention gate + row quantize decode step"
#: fp32(448), the largest E4M3 magnitude: the divisor of a row's scale and the limit of the clamp
CLAMP_BITS = 0x43E00000
#: structurally valid widths the entry does not serve: one warp, two sizes below the served one, the next step above it, the limit
UNSERVED_WIDTHS = (256, 2048, 4096, 6400, kcfg.MAX_WIDTH)
#: bf16 gate patterns the cells name: the last gate whose sigmoid is a normal fp32 value and the first whose sigmoid is a subnormal;
#: the last gate in front of the overflow of the base-2 exponential and the first behind it; the infinities
GATE_M87, GATE_M87_5, GATE_M88_5, GATE_M89, GATE_NEG_INF, GATE_POS_INF = 0xC2AE, 0xC2AF, 0xC2B1, 0xC2B2, 0xFF80, 0x7F80
#: the first gate (-8.0) of the rows that hold ONE gate each; they run down to ``GATE_M88_5`` (434 patterns)
GATE_M8 = 0xC100
#: bf16 attn patterns the two zone cells share: +-1, +-448, the largest finite magnitude of both signs, the two zeros
ZONE_ATTN = (0x3F80, 0xBF80, 0x43E0, 0xC3E0, 0x7F7F, 0xFF7F, 0x0000, 0x8000)


def _cfg(arm=(None, None), width=WIDTH):
    return entry.make_cfg(width, pdl=arm[0], pdl_release=arm[1])


def _patterns(*values):
    return bf16_from_patterns(torch.tensor(values, dtype=torch.int64))


def _one_gate_rows(first=GATE_M8, last=GATE_M88_5):
    """``(attn, gate)`` on the host: one row per bf16 gate pattern ``first .. last``, the gate CONSTANT along its row, and
    ``attn = bf16(k (1 + exp(-gate)))`` with ``|k|`` drawn in [0.5, 1.25) and a drawn sign (the largest finite bf16 where that
    is larger).  Every gated value is then ordinary -- near ``k`` -- however small the gate's sigmoid is, so a row's scale and
    every one of its codes come from the chain at that ONE gate."""
    patterns = torch.arange(first, last + 1, dtype=torch.int64)
    gate = bf16_from_patterns(patterns).reshape(-1, 1).expand(-1, WIDTH).contiguous()
    gen = torch.Generator(device="cpu").manual_seed(88)
    k = 0.5 + 0.75 * torch.rand(len(patterns), WIDTH, generator=gen, dtype=torch.float64)
    k = torch.where(torch.rand(len(patterns), WIDTH, generator=gen) < 0.5, -k, k)
    largest = float(_patterns(0x7F7F).float())
    return (k * (1.0 + torch.exp(-gate.double()))).clamp(-largest, largest).float().to(BF16), gate


# ---------------------------------------------------------------------------------------------------------------------------
# host-only: the width's structure, the thread plan, the launch knobs
# ---------------------------------------------------------------------------------------------------------------------------
@pytest.mark.host_only_test
@pytest.mark.parametrize("width", (WIDTH,) + UNSERVED_WIDTHS)
def test_width_decides_full_warps_and_one_barrier_of_every_thread(width):
    """Whatever the structurally valid width: one vector per thread, full warps, at most 1024 threads, one fp32 word of shared
    memory per warp, and the kernel's ONE synchronization object counts exactly the threads of the block."""
    cfg = kcfg.validate_cfg(kcfg.Cfg(WIDTH=width, PDL=False, PDL_RELEASE=False))
    assert cfg.THREADS * VEC == width and cfg.THREADS == kcfg.WARP * cfg.WARPS and 1 <= cfg.WARPS <= 32
    assert cfg.SMEM_BYTES == 4 * cfg.WARPS and 1 <= cfg.CTAS_PER_SM and cfg.CTAS_PER_SM * cfg.THREADS <= kcfg.SM_THREADS
    assert list(kcfg.barrier_ledger(cfg).values()) == [cfg.THREADS], "one thread-block barrier, issued once by every thread"
    (buffer,) = kcfg.smem_table(cfg)
    assert buffer["elems"] == cfg.WARPS and buffer["refilled_in_a_launch"] is False


@pytest.mark.host_only_test
def test_served_width_and_its_plan():
    cfg = _cfg()
    assert kcfg.SERVED_WIDTH == (WIDTH,) and MAX_ROWS == 160
    assert (cfg.THREADS, cfg.WARPS, cfg.SMEM_BYTES, cfg.CTAS_PER_SM) == (768, 24, 96, 2)
    assert make_row_entry("cpu").launch_shape_for(MAX_ROWS) == ((MAX_ROWS, 1, 1), (768, 1, 1), 96), "the barrier's count is the launch's block"


@pytest.mark.host_only_test
@pytest.mark.parametrize("width", (8, 0, -256, 128, 300, WIDTH + 8, WIDTH + 128, kcfg.MAX_WIDTH + 256))
def test_declines_a_width_outside_the_structure(width):
    with pytest.raises(ValueError, match="width must be a multiple of 256"):
        make_row_entry("cpu", width=width)


@pytest.mark.host_only_test
@pytest.mark.parametrize("width", (float(WIDTH), str(WIDTH), None, True))
def test_declines_a_width_that_is_not_an_int(width):
    with pytest.raises(TypeError, match="width must be an int"):
        make_row_entry("cpu", width=width)


@pytest.mark.host_only_test
@pytest.mark.parametrize("width", UNSERVED_WIDTHS)
def test_declines_a_structurally_valid_width_it_does_not_serve(width):
    with pytest.raises(NotImplementedError, match=f"serves width {WIDTH}.*got width {width}"):
        make_row_entry("cpu", width=width)


@pytest.mark.host_only_test
def test_launch_knobs_validate_by_name():
    """``pdl`` ``None`` is off; ``pdl_release`` ``None`` follows ``pdl``; the release needs the wait; a knob is a ``bool`` or
    ``None``.  The form text names the width and the launch arm, one text per arm."""
    arms = {(None, None): (False, False), (False, None): (False, False), (True, None): (True, True), (True, True): (True, True), (True, False): (True, False)}
    for (knob, release), (wait, released) in arms.items():
        cfg = _cfg((knob, release))
        assert (cfg.PDL, cfg.PDL_RELEASE) == (wait, released) and make_row_entry("cpu", (knob, release)).cfg == cfg
    assert {str(_cfg(arm)) for arm in LAUNCH_ARMS} == {f"w{WIDTH}_plain", f"w{WIDTH}_wait", f"w{WIDTH}_release_wait"}
    for knob in (None, False):
        with pytest.raises(ValueError, match="pdl_release.*needs pdl=True"):
            make_row_entry("cpu", (knob, True))
    for bad in (1, 0, "yes", 1.0):
        with pytest.raises(TypeError, match="pdl must be a bool or None"):
            make_row_entry("cpu", (bad, None))
        with pytest.raises(TypeError, match="pdl_release must be a bool or None"):
            make_row_entry("cpu", (True, bad))
    with pytest.raises(TypeError, match="cfg must be"):
        kcfg.validate_cfg(dict(WIDTH=WIDTH))
    with pytest.raises(TypeError, match="pdl must be a bool"):
        kcfg.validate_cfg(kcfg.Cfg(WIDTH=WIDTH, PDL=1, PDL_RELEASE=False))
    with pytest.raises(ValueError, match="pdl_release"):
        kcfg.validate_cfg(kcfg.Cfg(WIDTH=WIDTH, PDL=False, PDL_RELEASE=True))


@pytest.mark.host_only_test
def test_opt_out_overrides_an_explicit_knob(monkeypatch):
    """Under the process-wide opt-out of programmatic dependent launch an explicit ``pdl=True, pdl_release=True`` is the plain
    arm; the release without the wait is still the constructor's decline."""
    monkeypatch.setattr(pdl, "_SEEN", set())
    monkeypatch.setenv(pdl.ENV_DISABLE, "1")
    cfg = entry.make_cfg(WIDTH, pdl=True, pdl_release=True)
    assert (cfg.PDL, cfg.PDL_RELEASE) == (False, False) and str(cfg) == f"w{WIDTH}_plain"
    assert make_row_entry("cpu", (True, None)).cfg == cfg
    with pytest.raises(ValueError, match="pdl_release"):
        entry.make_cfg(WIDTH, pdl_release=True)


# ---------------------------------------------------------------------------------------------------------------------------
# host-only: the typed declines of a call (CPU tensors; nothing is compiled or launched)
# ---------------------------------------------------------------------------------------------------------------------------
def _e4m3(*shape):
    return torch.zeros(*shape, dtype=U8).view(E4M3)


def _host_operands(rows=3, own=True, extra_rows=0):
    """Served CPU operands of ``rows`` rows: ``attn``, ``gate`` and (``own``) caller-owned ``codes`` and ``scales``."""
    ops = dict(attn=torch.zeros(rows, WIDTH, dtype=BF16), gate=torch.zeros(rows, WIDTH, dtype=BF16))
    if own:
        ops["codes"] = _e4m3(rows + extra_rows, WIDTH)
        ops["scales"] = torch.zeros(rows + extra_rows, 1, dtype=FP32)
    return ops


def _check(ops, **kw):
    return entry.check_support(_cfg(), ops["attn"], ops["gate"], ops.get("codes"), ops.get("scales"), **kw)


def _bind(ops, **kw):
    return entry.check_binding(_cfg(), ops["attn"], ops["gate"], ops.get("codes"), ops.get("scales"), **kw)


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
    """What the entry serves, on the host: the row counts 1 .. 160, caller-owned or entry-owned outputs, taller outputs, ``attn``
    and ``gate`` as the rows of two wider slabs with DIFFERENT row strides (each whole 16-byte vectors), a repeated row (stride
    0), ONE row of a slab of any row stride, ONE tensor bound as both inputs (they are only read), and every operand at the
    smallest alignment its accesses need."""
    for rows in (1, 3, MAX_ROWS):
        for own in (True, False):
            for extra in (0, 5):
                for cc in ((10, 0), (10, 3), (10, 7)):
                    assert _check(_host_operands(rows, own, extra), device_cc=cc) == rows
    ops = _host_operands()
    attn_slab, gate_slab = torch.zeros(3, WIDTH + 24, dtype=BF16), torch.zeros(3, WIDTH + 8, dtype=BF16)
    strided = dict(ops, attn=attn_slab[:, :WIDTH], gate=gate_slab[:, :WIDTH])
    assert _check(strided, device_cc=(10, 0)) == 3 and (strided["attn"].stride(0), strided["gate"].stride(0)) == (WIDTH + 24, WIDTH + 8)
    one = torch.zeros(1, WIDTH, dtype=BF16)
    assert _check(dict(ops, attn=one.expand(3, WIDTH)), device_cc=(10, 0)) == 3, "a repeated attn row"
    assert _check(dict(ops, gate=one.expand(3, WIDTH)), device_cc=(10, 0)) == 3, "a repeated gate row"
    odd = torch.zeros(4, WIDTH + 3, dtype=BF16)[:1, :WIDTH]
    assert _check(dict(_host_operands(1), attn=odd, gate=odd), device_cc=(10, 0)) == 1, "one row has no row stride; one tensor may be both inputs"
    least = dict(
        attn=_at_offset(BF16, (3, WIDTH), 0), gate=_at_offset(BF16, (3, WIDTH), 0), codes=_at_offset(E4M3, (3, WIDTH), 8), scales=_at_offset(FP32, (3, 1), 4)
    )
    assert _check(least, device_cc=(10, 0)) == 3
    assert entry.check_binding(_cfg((True, None)), ops["attn"], ops["gate"]) == 3


def _mutations():
    """``{name: (operands, exception type, message pattern)}``: ONE change per decline of a call."""
    base = _host_operands()
    wide = torch.zeros(3, 2 * WIDTH, dtype=BF16)
    raw = torch.zeros(3 * WIDTH * 2 + 3 * WIDTH + 64, dtype=U8)  # ONE byte buffer under an input, codes and scales
    on_raw = raw[: 3 * WIDTH * 2].view(BF16).reshape(3, WIDTH)
    codes_on_raw = raw[1024 : 1024 + 3 * WIDTH].view(E4M3).reshape(3, WIDTH)
    scales_on_raw = raw[64:76].view(FP32).reshape(3, 1)
    table = {
        "codes-not-a-tensor": (dict(base, codes=bytearray(8)), TypeError, "codes must be a torch.Tensor"),
        "scales-not-a-tensor": (dict(base, scales=1.0), TypeError, "scales must be a torch.Tensor"),
        "codes-uint8": (dict(base, codes=base["codes"].view(U8)), TypeError, "codes must be torch.float8_e4m3fn"),
        "codes-e5m2": (dict(base, codes=base["codes"].view(torch.float8_e5m2)), TypeError, "codes must be torch.float8_e4m3fn"),
        "scales-fp64": (dict(base, scales=base["scales"].double()), TypeError, "scales must be torch.float32"),
        "scales-bf16": (dict(base, scales=base["scales"].to(BF16)), TypeError, "scales must be torch.float32"),
        "scales-an-e4m3-block-scale-buffer": (dict(base, scales=_e4m3(3, 1)), TypeError, "scales must be torch.float32"),
        "zero-rows": (dict(base, attn=base["attn"][:0], gate=base["gate"][:0]), ValueError, "at least one row"),
        "gate-one-row-more": (dict(base, gate=torch.zeros(4, WIDTH, dtype=BF16)), ValueError, r"gate must be \[3, 6144\] \(attn's row count\)"),
        "gate-one-row-fewer": (dict(base, gate=base["gate"][:2]), ValueError, r"gate must be \[3, 6144\] \(attn's row count\)"),
        "rows-above-the-ceiling": (_host_operands(MAX_ROWS + 1, own=False), NotImplementedError, f"at most {MAX_ROWS} rows per call; got {MAX_ROWS + 1}"),
        "codes-too-few-rows": (dict(base, codes=base["codes"][:2]), ValueError, "codes must be"),
        "codes-other-width": (dict(base, codes=_e4m3(3, WIDTH // 2)), ValueError, "codes must be"),
        "codes-1d": (dict(base, codes=base["codes"].reshape(-1)), ValueError, "codes must be"),
        "scales-too-few-rows": (dict(base, scales=base["scales"][:2]), ValueError, "scales must be"),
        "scales-1d": (dict(base, scales=base["scales"].reshape(-1)), ValueError, "scales must be"),
        "scales-a-0d-static-scale": (dict(base, scales=torch.tensor(1.0)), ValueError, "scales must be"),
        "scales-a-one-element-static-scale": (dict(base, scales=torch.ones(1)), ValueError, "scales must be"),
        "scales-two-columns": (dict(base, scales=torch.zeros(3, 2, dtype=FP32)), ValueError, "scales must be"),
        "codes-not-contiguous": (dict(base, codes=_e4m3(3, 2 * WIDTH)[:, ::2]), NotImplementedError, "codes contiguous"),
        "scales-not-contiguous": (dict(base, scales=torch.zeros(3, 2, dtype=FP32)[:, ::2]), NotImplementedError, "scales contiguous"),
        "codes-misaligned": (dict(base, codes=_at_offset(E4M3, (3, WIDTH), 4)), ValueError, "codes must start at a 8-byte aligned address"),
        "scales-misaligned": (dict(base, scales=_at_offset(FP32, (3, 1), 2)), ValueError, "scales must start at a 4-byte aligned address"),
        "scales-overlaps-codes": (
            dict(base, codes=raw[: 3 * WIDTH].view(E4M3).reshape(3, WIDTH), scales=raw[2 * WIDTH : 2 * WIDTH + 12].view(FP32).reshape(3, 1)),
            ValueError,
            "codes must not overlap scales",
        ),
    }
    for name in ("attn", "gate"):  # the two inputs decline alike, each by its own name
        table.update(
            {
                f"{name}-missing": (dict(base, **{name: None}), TypeError, f"{name} must be a torch.Tensor"),
                f"{name}-not-a-tensor": (dict(base, **{name: [[0.0] * WIDTH]}), TypeError, f"{name} must be a torch.Tensor"),
                f"{name}-fp32": (dict(base, **{name: base[name].float()}), TypeError, f"{name} must be torch.bfloat16"),
                f"{name}-fp16": (dict(base, **{name: base[name].half()}), TypeError, f"{name} must be torch.bfloat16"),
                f"{name}-1d": (dict(base, **{name: base[name].reshape(-1)}), ValueError, f"{name} must be"),
                f"{name}-3d": (dict(base, **{name: base[name].reshape(1, 3, WIDTH)}), ValueError, f"{name} must be"),
                f"{name}-other-width": (dict(base, **{name: torch.zeros(3, 2048, dtype=BF16)}), ValueError, f"{name} must be"),
                f"{name}-last-axis-strided": (dict(base, **{name: wide[:, ::2]}), NotImplementedError, f"{name} contiguous along its last axis"),
                f"{name}-row-stride-not-whole-vectors": (
                    dict(base, **{name: torch.zeros(3, WIDTH + 4, dtype=BF16)[:, :WIDTH]}),
                    ValueError,
                    rf"{name} stride\[0\]",
                ),
                f"{name}-misaligned": (dict(base, **{name: _at_offset(BF16, (3, WIDTH), 8)}), ValueError, f"{name} must start at a 16-byte aligned address"),
                f"codes-overlaps-{name}": (dict(base, codes=codes_on_raw, **{name: on_raw}), ValueError, f"codes must not overlap {name}"),
                f"scales-overlaps-{name}": (dict(base, scales=scales_on_raw, **{name: on_raw}), ValueError, f"scales must not overlap {name}"),
            }
        )
    return table


@pytest.mark.host_only_test
@pytest.mark.parametrize("name", sorted(_mutations()))
def test_typed_declines_name_the_operand(name):
    """One mutation per decline: the type, and a message that names the operand.  Every decline is raised by host metadata
    arithmetic, before any DSL import, compile or launch."""
    ops, error, pattern = _mutations()[name]
    with pytest.raises(error, match=pattern):
        _check(ops, device_cc=(10, 0))
    with pytest.raises(error, match=pattern):
        _bind(ops)


@pytest.mark.host_only_test
@pytest.mark.parametrize("name", entry.INPUT_SLOTS + entry.OUTPUT_SLOTS)
def test_declines_a_view_whose_lazy_negative_bit_is_set(name):
    """A launch reads and writes the bytes at an operand's address, and the values of a view with torch's lazy negative bit are
    the NEGATION of those bytes: the kernel would read the opposite sign of such an input, and the caller would read the
    opposite sign of what the launch stored into such an output.  Every operand declines the view by name, in front of the
    compile, the allocation and the launch; the tensor of the same address, shape, strides and dtype without the bit is
    served, and so is the view resolved to a tensor of its own.  ``scales`` is the view a public operation returns -- ``.imag``
    of a conjugated complex tensor, contiguous at one row; no complex dtype has bf16 or E4M3 parts, so the other operands take
    the bit from the view operation behind it."""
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
    assert _bind(served) == rows and _check(served, device_cc=(10, 0)) == rows, "the same bytes without the bit"
    if plain.dtype != E4M3:  # torch does not negate E4M3: a view of it with the bit cannot even be read back
        plain.fill_(0.5)
        assert torch.equal(lazy.float(), -plain.float()), "the view's values are the negation of the stored ones"
        resolved = lazy.resolve_neg()
        assert not resolved.is_neg() and _bind(dict(ops, **{name: resolved})) == rows, "the view resolved to a tensor of its own"
    pattern = f"needs {name} without the lazy negative bit"
    with pytest.raises(NotImplementedError, match=pattern):
        _bind(declined)
    with pytest.raises(NotImplementedError, match=pattern):
        _check(declined, device_cc=(10, 0))
    k = make_row_entry("cpu")
    with pytest.raises(NotImplementedError, match=pattern):
        k(**declined)
    assert not k.compiled and not k.buffers, "declined in front of the compile, the allocation and the launch"
    with pytest.raises(NotImplementedError, match="CUDA devices only"):  # the checks passed: the next gate is the device's
        k(**served)


@pytest.mark.host_only_test
def test_only_the_live_rows_of_an_output_count_as_written():
    """The overlap rule follows what a launch touches: the rows of a taller output past the call's rows may share bytes with
    another operand; its live rows may not."""
    raw = torch.zeros(8 * WIDTH, dtype=U8)
    codes = raw.view(E4M3).reshape(8, WIDTH)
    scales_past = raw[5 * WIDTH : 5 * WIDTH + 12].view(FP32).reshape(3, 1)
    scales_live = raw[2 * WIDTH : 2 * WIDTH + 12].view(FP32).reshape(3, 1)
    ops = _host_operands(own=False)
    assert _bind(dict(ops, codes=codes, scales=scales_past)) == 3
    with pytest.raises(ValueError, match="must not overlap"):
        _bind(dict(ops, codes=codes, scales=scales_live))


@pytest.mark.host_only_test
def test_operands_that_only_touch_are_served():
    """The overlap rule is one of half-open byte ranges: an output that starts at the byte where another operand ends shares no
    byte with it.  ``attn``, ``gate``, ``codes`` and ``scales`` laid back to back in ONE buffer bind; the same ``scales`` moved
    one row down into the live codes is declined."""
    rows = 3
    slab, row_codes = rows * WIDTH * 2, rows * WIDTH
    raw = torch.zeros(2 * slab + row_codes + 4 * rows, dtype=U8)
    attn = raw[:slab].view(BF16).reshape(rows, WIDTH)
    gate = raw[slab : 2 * slab].view(BF16).reshape(rows, WIDTH)
    codes = raw[2 * slab : 2 * slab + row_codes].view(E4M3).reshape(rows, WIDTH)
    scales = raw[2 * slab + row_codes :].view(FP32).reshape(rows, 1)
    assert gate.data_ptr() + slab == codes.data_ptr() and codes.data_ptr() + codes.numel() == scales.data_ptr()
    assert entry.check_binding(_cfg(), attn, gate, codes, scales) == rows
    inside = raw[2 * slab + row_codes - 4 : 2 * slab + row_codes + 8].view(FP32).reshape(rows, 1)
    with pytest.raises(ValueError, match="must not overlap"):
        entry.check_binding(_cfg(), attn, gate, codes, inside)


@pytest.mark.host_only_test
def test_binding_check_requires_every_operand_on_the_given_device():
    ops = _host_operands()
    with pytest.raises(ValueError, match="every operand must live on one device, the entry's.*attn is on cpu"):
        _bind(ops, device=torch.device("cuda", 0))
    with pytest.raises(ValueError, match="every operand must live on one device, attn's.*gate is on meta"):
        _bind(dict(ops, gate=torch.zeros(3, WIDTH, dtype=BF16, device="meta")))  # no device given: the operands share attn's
    with pytest.raises(ValueError, match="every operand must live on one device.*scales is on meta"):
        _bind(dict(ops, scales=torch.zeros(3, 1, device="meta")))
    assert _bind(ops, device="cpu") == 3


@pytest.mark.host_only_test
def test_declines_an_operand_that_overlaps_an_entry_owned_output():
    """An output the call does not pass is the entry's own buffer of the row count, and a tensor an earlier call returned can come
    back as an operand: a ``scales`` laid inside the entry-owned ``codes``, or a ``gate`` read from them, is declined by name
    BEFORE the compile and the launch; with both outputs passed the same binding is checked like any other.  A CPU entry:
    nothing compiles."""
    k = make_row_entry("cpu")
    ops = _host_operands(own=False)
    owned = k.outputs(3)
    assert tuple(owned["codes"].shape) == (3, WIDTH) and owned["codes"].dtype == E4M3
    assert tuple(owned["scales"].shape) == (3, 1) and owned["scales"].dtype == FP32
    assert owned is not k.outputs(3) and owned["codes"] is k.outputs(3)["codes"], "a copy of the entry's table, the same tensors"
    owned_bytes = owned["codes"].view(U8).reshape(-1)
    inside_codes = owned_bytes[4 * WIDTH // 2 : 4 * WIDTH // 2 + 12].view(FP32).reshape(3, 1)
    with pytest.raises(ValueError, match="the entry-owned codes must not overlap scales.*pass a caller-owned output"):
        k(ops["attn"], ops["gate"], scales=inside_codes)
    gate_from_codes = owned_bytes[: 2 * WIDTH].view(BF16).reshape(1, WIDTH).expand(3, WIDTH)  # one returned row read as every gate row
    with pytest.raises(ValueError, match="the entry-owned codes must not overlap gate.*pass a caller-owned output"):
        k(ops["attn"], gate_from_codes)
    with pytest.raises(ValueError, match="codes must not overlap scales"):
        k(ops["attn"], ops["gate"], owned["codes"], inside_codes)
    with pytest.raises(NotImplementedError, match="CUDA devices only"):  # the checks passed: the next gate is the device's
        k(ops["attn"], ops["gate"])
    assert not k.compiled


@pytest.mark.host_only_test
def test_compile_and_outputs_decline_a_bad_row_count():
    k = make_row_entry("cpu")
    for method in (k.compile, k.outputs):
        for rows in (1.0, "1", True):
            with pytest.raises(TypeError, match="rows must be an int"):
                method(rows)
        for rows in (0, -3):
            with pytest.raises(ValueError, match="rows must be at least 1"):
                method(rows)
        with pytest.raises(NotImplementedError, match=f"at most {MAX_ROWS} rows"):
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
    k = make_row_entry(dev)
    assert k._pending is init_order.pending_of(dev) and make_row_entry(dev, (True, None))._pending is k._pending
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
    over ``attn`` or ``gate``, which it only reads; without a record nothing but the launch happens."""
    s = stand_ins(monkeypatch)
    k = make_row_entry("cpu")
    k.compiled[k.key()] = lambda *args: s.calls.append(("launch", int(args[-1])))
    ops = _host_operands()

    def ordering_of_a_call(over=None, **outs):
        k._pending.clear()
        event = s.Event(False)
        if over is not None:
            k._pending[0] = (event, 7, spans_of((over,)))
        s.calls.clear()
        k(ops["attn"], ops["gate"], **outs)
        return [c for c in s.calls if c[0] in ("wait_event", "launch")], [("wait_event", 100, event), ("launch", 100)]

    for name in ("codes", "scales"):
        got, ordered = ordering_of_a_call(ops[name], codes=ops["codes"], scales=ops["scales"])
        assert got == ordered, f"a record over the passed {name}"
        got, ordered = ordering_of_a_call(k.outputs(3)[name])
        assert got == ordered, f"a record over the entry-owned {name}"
        got, ordered = ordering_of_a_call(k.outputs(3)[name], **{name: k.outputs(3)[name]})
        assert got == ordered, f"a record over the entry-owned {name} passed back"
    for name in ("attn", "gate"):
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
    plain = _host_operands(own=False)
    served = on_device(dev, plain["attn"], plain["gate"])
    tall = on_device(dev, torch.zeros(MAX_ROWS + 1, WIDTH, dtype=BF16), torch.zeros(MAX_ROWS + 1, WIDTH, dtype=BF16))
    fp32_gate = on_device(dev, plain["attn"], torch.zeros(3, WIDTH))
    missing, old = (False, None), (True, ("nvidia-cutlass-dsl", "4.7.1"))
    declines = (  # what declines: the entry's device, the part, the DSL state, (attn, gate), the decline
        ("a part the kernel does not serve", dev, (8, 0), missing, served, NotImplementedError, r"this device is 8\.0"),
        ("another line's part", dev, (12, 0), missing, served, NotImplementedError, r"this device is 12\.0"),
        ("a missing DSL", dev, (10, 0), missing, served, NotImplementedError, "the CuTe DSL is not installed"),
        ("a DSL below the floor", dev, (10, 3), old, served, NotImplementedError, r"found 4\.7\.1"),
        ("the row count", dev, (10, 0), missing, tall, NotImplementedError, f"at most {MAX_ROWS} rows"),
        ("a dtype", dev, (10, 0), missing, fp32_gate, TypeError, "gate must be torch.bfloat16"),
        ("a host device", "cpu", (10, 0), missing, (plain["attn"], plain["gate"]), NotImplementedError, "CUDA devices only"),
    )
    for what, device, cc, dsl, operands, error, match in declines:
        part[0] = cc
        monkeypatch.setattr(buffers, "_DSL_STATE", dsl)
        k = make_row_entry(device)
        s.calls.clear()
        with pytest.raises(error, match=match):
            k(*operands)
        assert not k.buffers and not k.compiled and not s.calls and not init_order.pending_of(dev), f"a call declined by {what} allocated or recorded"
        if what not in ("the row count", "a dtype"):  # those two are declines of a call's operands
            with pytest.raises(error, match=match):
                k.compile(3)
            assert not k.buffers and not k.compiled and not s.calls and not init_order.pending_of(dev), f"a compile declined by {what} allocated or recorded"
    k = make_row_entry(dev)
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
    k = make_row_entry(dev)
    plain = _host_operands(own=False)
    attn, gate = on_device(dev, plain["attn"], plain["gate"])
    steps = ("scope in", "compile", "empty", "wait_event", "launch", "scope out")
    k.compile()
    assert [c for c in s.calls if c[0] in steps] == [("scope in", dev), ("compile",), ("scope out", dev)]
    s.calls.clear()
    k(attn, gate)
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

    ops = _host_operands(own=False)
    for cc in ((12, 0), (12, 1), (9, 0), (8, 0)):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None, cc=cc: cc)
        k = make_row_entry("cuda:0")
        text = rf"compute capability 10\.x.*this device is {cc[0]}\.{cc[1]}"
        for rows in (None, 3):
            with pytest.raises(NotImplementedError, match=text):
                k.compile(rows)
        with monkeypatch.context() as bound:  # the first call compiles: with the binding checks stood in for, it reaches the same gate
            bound.setattr(entry, "check_binding", lambda *args, **kwargs: 3)
            with pytest.raises(NotImplementedError, match=text):
                k(ops["attn"], ops["gate"])
        assert not k.compiled and not k.buffers, "a declined compile builds and allocates nothing"
    monkeypatch.setattr(buffers, "_DSL_STATE", (False, None))
    for cc in ((10, 0), (10, 3), (10, 7)):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None, cc=cc: cc)
        k = make_row_entry("cuda:0")
        with pytest.raises(NotImplementedError, match="the CuTe DSL is not installed"):
            k.compile()
        assert not k.compiled and not k.buffers


@pytest.mark.host_only_test
def test_compile_key_is_plan_time_only():
    """One key per entry whatever the row count; it changes with each field of the config."""
    k = make_row_entry("cpu", (True, None))
    assert k.key() == (k.cfg,) and all(k.cfg_for(rows) is k.cfg for rows in (1, 17, MAX_ROWS))
    keys = {k.key()}
    for change in (dict(PDL_RELEASE=False), dict(PDL=False, PDL_RELEASE=False), dict(WIDTH=2048)):
        keys.add((replace(k.cfg, **change),))
    assert len(keys) == 4
    with pytest.raises(NotImplementedError, match=f"at most {MAX_ROWS} rows"):
        k.cfg_for(MAX_ROWS + 1)


@pytest.mark.host_only_test
@pytest.mark.parametrize("arm, arm_id", list(zip(LAUNCH_ARMS, LAUNCH_ARM_IDS)), ids=LAUNCH_ARM_IDS)
def test_launch_facts_equal_the_configuration_arithmetic_at_every_row_count(arm, arm_id):
    """EVERY served row count, 1 .. 160, per launch arm: one thread block per row, the config's threads and shared memory; the
    form is the config's fields -- nothing else, because the compile key is the config alone."""
    k = make_row_entry("cpu", arm)
    want_form = asdict(k.cfg)
    assert want_form == dict(WIDTH=WIDTH, PDL=bool(arm[0]), PDL_RELEASE=arm_id == "release-wait")
    for rows in range(1, MAX_ROWS + 1):
        shape = k.launch_shape_for(rows)
        assert shape == ((rows, 1, 1), (k.cfg.THREADS, 1, 1), k.cfg.SMEM_BYTES), (rows, shape)
        assert all(type(v) is int for v in (*shape.grid, *shape.block, shape.shared_memory)), shape
        assert k.form_for(rows) == want_form, rows
    assert k.kernel_symbols_for(1) == () == k.kernel_symbols_for(MAX_ROWS), "nothing is compiled: no symbol"


@pytest.mark.host_only_test
def test_launch_facts_are_plain_fresh_and_decline_an_unserved_row_count():
    k = make_row_entry("cpu", (True, None))
    form = k.form_for(7)
    assert json.loads(json.dumps(form)) == form and type(form) is dict
    form["WIDTH"] = "edited"
    assert k.form_for(7)["WIDTH"] == WIDTH and k.cfg.WIDTH == WIDTH
    for fact in (k.kernel_symbols_for, k.form_for, k.launch_shape_for):
        for rows in (0, -1):
            with pytest.raises(ValueError, match="rows must be at least 1"):
                fact(rows)
        with pytest.raises(NotImplementedError, match=f"at most {MAX_ROWS} rows"):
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
    k = make_row_entry("cpu")
    assert k.kernel_symbols_for(1) == () == k.kernel_symbols_for(MAX_ROWS)
    k.compiled[(replace(k.cfg, PDL=True),)] = _CompiledStandIn(SYMBOL + "other_0")
    assert k.kernel_symbols_for(1) == (), "a form the entry does not run is not named"
    k.compiled[k.key()] = _CompiledStandIn(SYMBOL + "A_0")
    assert all(k.kernel_symbols_for(rows) == (SYMBOL + "A_0",) for rows in (1, 2, 8, MAX_ROWS))
    k.compiled[k.key()] = object()
    with pytest.raises(NotImplementedError, match="does not expose the kernel symbols"):
        k.kernel_symbols_for(1)


@pytest.mark.host_only_test
def test_launch_arguments_are_the_addresses_and_each_inputs_row_stride_in_bytes():
    ops = _host_operands(5)
    attn = torch.zeros(5, WIDTH + 8, dtype=BF16)[:, :WIDTH]
    gate = torch.zeros(5, WIDTH + 40, dtype=BF16)[:, :WIDTH]
    got = entry.launch_arguments(_cfg(), 5, attn, gate, ops["codes"], ops["scales"])
    want = (attn.data_ptr(), 2 * (WIDTH + 8), gate.data_ptr(), 2 * (WIDTH + 40), ops["codes"].data_ptr(), ops["scales"].data_ptr(), 5)
    assert got == want and all(type(v) is int for v in got)


# ---------------------------------------------------------------------------------------------------------------------------
# host-only: the DSL gates (installed -> version floor -> the part's target -> the compiler that assembles it)
# ---------------------------------------------------------------------------------------------------------------------------
_DSL_OLD, _DSL_FLOOR = (True, ("nvidia-cutlass-dsl", "4.7.1")), (True, ("nvidia-cutlass-dsl", "4.8.0"))
#: ``{case: (DSL state, the DSL's target list holds sm_107a, the DSL's compiler, the parts asked, what the decline names)}``; None: served
_DSL_GATES = {
    "a-missing-dsl": ((False, None), True, (13, 4), ((10, 0), (10, 3), (10, 7)), ("nvidia-cutlass-dsl >= 4.8.0", "not installed")),
    "a-dsl-below-the-floor": (_DSL_OLD, None, (13, 4), ((10, 3), (10, 7)), ("nvidia-cutlass-dsl >= 4.8.0", "found 4.7.1")),
    "a-dsl-without-the-parts-target": (_DSL_FLOOR, False, (13, 4), ((10, 7),), ("sm_107a",)),
    "the-other-parts-of-that-dsl": (_DSL_FLOOR, False, (13, 4), ((10, 0), (10, 3)), None),
    "a-compiler-that-rejects-the-parts-target": (_DSL_FLOOR, True, (12, 9), ((10, 7),), ("compute capability 10.7", "CUDA 12.9", "cu13")),
    "a-compiler-one-minor-below": (_DSL_FLOOR, True, (13, 3), ((10, 7),), ("CUDA 13.3",)),
    "the-other-parts-of-that-compiler": (_DSL_FLOOR, True, (12, 9), ((10, 0), (10, 3)), None),
    "the-floor-and-the-first-compiler": (_DSL_FLOOR, True, (13, 4), ((10, 0), (10, 3), (10, 7)), None),
    "a-later-compiler": (_DSL_FLOOR, True, (14, 0), ((10, 7),), None),
}


@pytest.mark.host_only_test
@pytest.mark.parametrize("case", sorted(_DSL_GATES))
def test_dsl_gates_decline_by_name_in_order(case, monkeypatch):
    """The gates of the installed CuTe DSL, in their order: installed, the version floor, the part's target, the compiler that
    assembles it -- each decline names what was found and what is required, and starts with the step's name.  The version gate
    runs first: under a DSL below the floor the target probe (the first gate that imports the DSL) is never reached."""
    from cudnn.frost import buffers

    state, has_sm107, compiler, parts, names = _DSL_GATES[case]

    def target_probe():
        if has_sm107 is None:
            raise AssertionError("the target probe ran although the version gate declined")
        return has_sm107

    monkeypatch.setattr(buffers, "_DSL_STATE", state)
    monkeypatch.setattr(buffers, "_cutedsl_has_sm107", target_probe)
    monkeypatch.setattr(entry, "dsl_compiler_cuda_version", lambda: compiler)
    for cc in parts:
        msg = entry._dsl_error(cc)
        if names is None:
            assert msg is None, (cc, msg)
        else:
            assert msg is not None and all(name in msg for name in names) and msg.startswith(entry.NAME), (cc, msg)


# ---------------------------------------------------------------------------------------------------------------------------
# host-only: exports and the import boundary
# ---------------------------------------------------------------------------------------------------------------------------
@pytest.mark.host_only_test
def test_family_exports_resolve_to_the_entry():
    import importlib

    family, frost = importlib.import_module("cudnn.attention_gate"), importlib.import_module("cudnn.attention_gate.frost")
    assert family.AttentionGateRowQuantDecode is entry.AttentionGateRowQuantDecode and frost.AttentionGateRowQuantDecode is entry.AttentionGateRowQuantDecode
    assert family.AttentionGateQuantDecode is not entry.AttentionGateRowQuantDecode, "the family's two classes are two entries"
    wanted = {"AttentionGateRowQuantDecode", "check_binding", "check_support", "cc_supported", "launch_arguments", "make_cfg"}
    assert entry.NAME == kcfg.NAME and set(entry.__all__) >= wanted
    for module in (family, frost):
        with pytest.raises(AttributeError):
            module.NoSuchName


@pytest.mark.host_only_test
def test_cudnn_level_export_resolves_to_the_entry():
    assert cudnn.AttentionGateRowQuantDecode is entry.AttentionGateRowQuantDecode
    assert "AttentionGateRowQuantDecode" in cudnn._LAZY_OPTIONAL_IMPORTS and "AttentionGateRowQuantDecode" in cudnn._OPTIONAL_DEPENDENCY_INSTALL_HINTS


@pytest.mark.host_only_test
def test_constructing_an_entry_imports_neither_the_dsl_nor_the_kernel():
    """The lazy boundary, in fresh interpreters: what a statement imports is a DELTA against an empty interpreter.  Importing
    cudnn loads none of the family's modules; the family packages, the config module and the host entry load neither torch nor
    the CuTe DSL nor the kernel module; constructing an entry (which resolves its device with torch) and running its
    construction declines still loads neither the DSL nor the kernel module."""

    def modules(code):
        probe = code + "\nimport json, sys; print('@@' + json.dumps(sorted(sys.modules)))"
        out = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=True).stdout
        return set(json.loads(next(ln for ln in out.splitlines() if ln.startswith("@@"))[2:]))

    def added(code):
        return modules(code) - modules("")

    def unwanted(names):
        return sorted(m for m in names if m.split(".")[0] in ("torch", "cutlass", "jax") or m.endswith("gate_row_quant_decode_f16"))

    by_cudnn = added("import cudnn")
    assert not unwanted(by_cudnn) and not [m for m in by_cudnn if m.startswith("cudnn.attention_gate")], sorted(by_cudnn)
    family = "cudnn.attention_gate, cudnn.attention_gate.frost, cudnn.attention_gate.frost.kernel.gate_row_quant_decode_config, cudnn.attention_gate.frost.gate_row_quant_decode"
    assert not unwanted(added(f"import {family}"))
    construct = (
        "from cudnn.attention_gate import AttentionGateRowQuantDecode as Entry\n"
        f"k = Entry('cpu', {WIDTH}, pdl=True)\n"
        "for bad in (dict(width=12), dict(width=2048), dict(width='x'), dict(width=%d, pdl_release=True)):\n"
        "    try:\n"
        "        Entry('cpu', **bad)\n"
        "    except (ValueError, TypeError, NotImplementedError):\n"
        "        pass\n"
        "    else:\n"
        "        raise SystemExit('a construction decline did not raise')\n" % WIDTH
    )
    assert not [m for m in added(construct) if m.split(".")[0] == "cutlass" or m.endswith("gate_row_quant_decode_f16")]


# ---------------------------------------------------------------------------------------------------------------------------
# host-only: the reference's own parts, its declared zones, and what separates it from the family's other class
# ---------------------------------------------------------------------------------------------------------------------------
@pytest.mark.host_only_test
def test_reference_encoder_is_the_format():
    """The reference's own parts, on the host: its E4M3 table is the format's (every code decodes to its table value in torch's
    E4M3 dtype), its encoder inverts the table, sends every exact midpoint to the even code and agrees with torch's own
    conversion on a spread of values of both signs, and its divisions are the correctly rounded fp32 ones for every finite bf16
    row maximum (the fp32 quotient of torch on the host, where a division is IEEE)."""
    values = e4m3_values()
    decoded = torch.arange(0x7F, dtype=U8).view(E4M3).to(FP32).to(torch.float64)
    assert torch.equal(decoded, values) and float(values[-1]) == 448.0 and bool((values[1:] > values[:-1]).all())
    assert torch.equal(e4m3_encode(values.to(FP32)), torch.arange(0x7F, dtype=U8))
    assert torch.equal(e4m3_encode(-values.to(FP32)), torch.arange(0x7F, dtype=U8) | 0x80)
    assert e4m3_encode(torch.tensor([1e30, -1e30, float("inf")])).tolist() == [0x7E, 0xFE, 0x7E]
    ties = ((values[1:] + values[:-1]) / 2).to(FP32)  # every exact midpoint of two neighbouring codes: to the even one
    assert torch.equal(e4m3_encode(ties) % 2, torch.zeros(len(ties), dtype=U8)) and bool((e4m3_encode(ties) - torch.arange(len(ties)) <= 1).all())
    spread = torch.cat([ties, -ties, torch.randn(1 << 16, generator=torch.Generator().manual_seed(3)) * torch.logspace(-4, 3, 1 << 16)])
    assert torch.equal(e4m3_encode(spread), spread.to(E4M3).view(U8)), "the encoder against torch's own E4M3 conversion on the host"
    amax = bf16_from_patterns(torch.arange(0x7F80)).to(FP32)  # every finite bf16 magnitude
    scale, inv = row_scales(amax)
    floor = torch.tensor(ROW_FLOOR_BITS, dtype=torch.int32).view(FP32)
    assert torch.equal(scale, torch.maximum(amax / 448.0, floor)) and torch.equal(inv, 1.0 / scale)
    assert int((scale.view(torch.int32) == ROW_FLOOR_BITS).sum()) == ROW_KNEE_PATTERN + 1, "the floor holds for every magnitude up to the knee and for no other"


@pytest.mark.host_only_test
def test_reference_zones_are_the_declared_ones():
    """The three zones of the gated value as the reference states them, on the host, written out as numbers.  The margin is
    ``2 (|g| + 5)`` fp32 units, with ``|a| x 2**-148`` more at the three gates whose sigmoid is an fp32 subnormal (-87.5, -88,
    -88.5): 2 units at ``a = 1``.  At and below the gate -89 (15,566 of the 65,280 finite bf16 gates, and ``-inf``) the gated
    value is EXACTLY the zero of ``attn``'s sign, a decided value; one gate above, at -88.5, it is not zero: at ``a = 1`` it is
    decided and it is the bf16 subnormal ``0x0028``, between ``0x0027`` and ``0x0028``.  From 16.75 up the gate passes ``attn``."""
    one = _patterns(0x3F80)
    for pattern, margin in ((0x0000, 10.0), (0x4186, 43.5), (GATE_M87, 184.0), (GATE_M87_5, 187.0), (0xC2B0, 188.0), (GATE_M88_5, 189.0)):
        gate = _patterns(pattern)
        assert float(row_margin(one, gate, fp64_bracket(one, gate)[0])) == margin, hex(pattern)
    assert (
        float(row_margin(_patterns(0x4000), _patterns(GATE_M88_5), fp64_bracket(_patterns(0x4000), _patterns(GATE_M88_5))[0])) == 191.0
    ), "the term grows with |a|"
    finite = torch.arange(0x10000)
    finite = finite[(finite & 0x7FFF) < 0x7F80]
    gates = bf16_from_patterns(finite)
    for sign in (1.0, -1.0):
        attn = torch.full((len(finite),), sign).to(BF16)
        t, _, _, nearest, _ = fp64_bracket(attn, gates)
        zero = t == 0
        assert torch.equal(zero, gates.float() <= -89.0) and int(zero.sum()) == 15566, "zone 3 is every gate at or below -89"
        assert torch.equal(_bits(nearest)[zero], torch.full((15566,), 0x0000 if sign > 0 else 0x8000, dtype=torch.int32)), "the zero of attn's sign"
        assert bool(row_members(attn, gates)[3][zero].all()), "a decided value"
    for pattern, zero in ((GATE_NEG_INF, True), (GATE_M89, True), (GATE_M88_5, False)):
        t, v, other, nearest, _ = fp64_bracket(one, _patterns(pattern))
        assert (float(t) == 0.0) == zero and bool(row_members(one, _patterns(pattern))[3]), hex(pattern)
        if not zero:
            assert int(_bits(nearest)) == 0x0028 and {int(_bits(v)), int(_bits(other))} == {0x0027, 0x0028}
    for pattern in (0x4186, 0x42AE, 0x42AF, 0x7F7F, GATE_POS_INF):
        attn = _patterns(0x3F80, 0xC3E0, 0x7F7F, 0x0001)
        nearest = fp64_bracket(attn, _patterns(pattern).expand(4))[3]
        assert torch.equal(_bits(nearest), _bits(attn)) and bool(row_members(attn, _patterns(pattern).expand(4))[3].all()), hex(pattern)


#: recorded ``(attn, gate, true nearest, the chain's value)`` bf16 patterns: pairs on which the fp32 rounding of the exponent
#: ``g x fp32(-log2 e)`` alone moves the gated value ACROSS the midpoint of its bf16 bracket, although the exact product lies more
#: than the other class's margin on the true nearest's side.  The first pair (gate -73, both signs of attn) holds the largest
#: distances: the exact product 29.1 fp32 units on one side, the chain's value 12.6 units on the other, and the documented error of
#: the two approximate instructions is at most 6.1 units there.
_OFF_THE_NEAREST = ((0x739C, 0xC292, 0x3EFA, 0x3EFB), (0xF39C, 0xC292, 0xBEFA, 0xBEFB), (0x6BDD, 0xC279, 0x3EFC, 0x3EFD))


@pytest.mark.host_only_test
def test_the_other_gate_class_reference_is_not_this_class_reference_on_recorded_pairs():
    """The family's two classes are two functions, and neither's reference serves the other.  ``AttentionGateQuantDecode`` is the
    QUOTIENT through the precise exponential: its reference holds the true nearest bf16 wherever the gated value lies more than
    2.5 fp32 units from a midpoint.  This class is the PRODUCT through ``2^(g x fp32(-log2 e))``, and the fp32 rounding of that
    exponent is a relative error of the sigmoid that grows with ``|g|`` -- which is why this class's margin does.  On the recorded
    pairs, in exact host arithmetic with every fp32 step of the chain spelled: the chain's value is the bf16 neighbour that is
    NOT the true nearest; the quotient form is the true nearest; the other class's rule refuses the chain's value (more than 2.5
    units from the midpoint) and this class's reference admits both neighbours (inside ``2 (|g| + 5)``)."""
    attn, gate, nearest, chain = (_patterns(*column) for column in zip(*_OFF_THE_NEAREST))
    c = torch.tensor(kcfg.NEG_LOG2E_BITS - (1 << 32), dtype=torch.int32).view(FP32)
    exponent = (gate.float() * c).double()  # the chain's one inexact step in front of the exponential: an fp32 product
    stand_in = (attn.double() / (1.0 + torch.exp2(exponent))).float().to(BF16)
    quotient = (attn.float() / (1.0 + torch.exp(-gate.float()))).to(BF16)
    t, v, other, true_nearest, margin = fp64_bracket(attn, gate)
    assert torch.equal(_bits(true_nearest), _bits(nearest)) and torch.equal(_bits(quotient), _bits(nearest)), "the quotient form is the true nearest"
    assert torch.equal(_bits(stand_in), _bits(chain)) and not bool((_bits(chain) == _bits(nearest)).any()), "the chain's value is the other neighbour"
    assert bool((margin > MARGIN_ULP32).all()), "the other class's rule decides these pairs for the true nearest: it refuses the chain's value"
    first, second, _, decided = row_members(attn, gate)
    assert not bool(decided.any()) and bool(((_bits(first) == _bits(chain)) | (_bits(second) == _bits(chain))).all()), "this class admits both neighbours"


@pytest.mark.host_only_test
def test_reference_refuses_a_wrong_chain_at_every_gate_of_the_rows_of_one_gate():
    """What the device cell of the rows that hold ONE gate each can see, shown on the host with the step's output emulated by
    the per-row rule.  Emulated from the true nearest gated values, every row is held to the reference.  With one defect
    planted in the gated value the reference refuses EVERY row, that is, at every gate from -8 down to -88.5: a chain that
    gates the row off (the zero of ``attn``'s sign), and the smallest wrong value there is (the next bf16 value up in
    magnitude, on every decided element).  In a row of mixed gates neither defect changes a byte once the element's gated
    value is below about ``2**-19`` of the row's largest (its code is that of a zero either way), which is why those rows
    exist."""
    attn, gate = _one_gate_rows()
    assert attn.shape == (GATE_M88_5 - GATE_M8 + 1, WIDTH) and bool(torch.isfinite(attn.float()).all())
    _, _, nearest, decided = row_members(attn, gate)
    assert not bool(rows_off_the_row_reference(*row_quantize(nearest), attn, gate).any()), "the true nearest values are held"
    planted = {
        "gated off": torch.copysign(torch.zeros(()), attn.float()).to(BF16),
        "one bf16 value up on the decided elements": torch.where(decided, bf16_from_patterns(_bits(nearest) + 1), nearest),
    }
    for what, y in planted.items():
        admitted = ~rows_off_the_row_reference(*row_quantize(y), attn, gate)
        assert not bool(admitted.any()), f"{what}: admitted at {int(admitted.sum())} gates, first at gate {float(gate[admitted][0, 0])!r}"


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
    from cudnn.attention_gate.frost import gate_row_quant_decode as entry
    from cudnn.attention_gate.frost.kernel import gate_row_quant_decode_f16 as mod

    print("COMPILER", int(CUDA_VERSION.major), int(CUDA_VERSION.minor))
    for spec in sys.argv[3:]:
        before = set(os.listdir(dump))
        width, pdl, release = spec.split("|")
        cfg = entry.make_cfg(int(width), pdl=None if pdl == "None" else pdl == "True", pdl_release=None if release == "None" else release == "True")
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


def _spec(arm):
    return "|".join(str(v) for v in (WIDTH, arm[0], arm[1]))


def _render(tmp_path, arch, specs):
    """Run the probe for ``arch`` in a fresh process (the DSL reads its dump settings once, at the first import); returns the
    compiler's ``(major, minor)``, ``{spec: {suffix: path}}`` and ``{spec: rejection text}``."""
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


def _nvdisasm_candidates():
    candidates = [os.path.join(os.environ["CUDA_PATH"], "bin", "nvdisasm")] if os.environ.get("CUDA_PATH") else []
    candidates.append(shutil.which("nvdisasm"))
    return list(dict.fromkeys(c for c in candidates if c and os.path.isfile(c) and os.access(c, os.X_OK)))


def _sass(cubin):
    """The disassembly of a cubin by the first ``nvdisasm`` (``$CUDA_PATH/bin``, then ``PATH``) that decodes it, or None."""
    for tool in _nvdisasm_candidates():
        try:
            proc = subprocess.run([tool, "-c", cubin], capture_output=True, text=True, timeout=120)
        except (OSError, subprocess.SubprocessError):
            continue
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout
    return None


def _first(body, token):
    found = re.search(re.escape(token), body)
    return None if found is None else found.start()


def _ptx_defs(body):
    """``{register: [(opcode, operands, position)]}`` over the statements of a rendering that write a register.  The DSL emits
    one statement per value; a register written by two statements joins two paths, and a walk ends there."""
    defs, at = {}, 0
    for statement in body.split(";"):
        found = re.match(r"(?:\s|[{}]|[$\w.]+:)*(?:@!?%\w+\s+)?([a-z][\w.]*)\s+(%\w+)\s*,\s*(.*)$", statement, re.S)
        if found:
            defs.setdefault(found.group(2), []).append((found.group(1), [word.strip() for word in found.group(3).split(",")], at))
        at += len(statement) + 1
    return defs


def _ptx_root(defs, value):
    """The register or the literal a value comes from, through register copies."""
    seen = set()
    while value not in seen and len(defs.get(value, ())) == 1:
        seen.add(value)
        op, operands, _ = defs[value][0]
        if not op.startswith("mov.") or len(operands) != 1:
            break
        value = operands[0]
    return value


def _ptx_bits(defs, value):
    """The 32-bit pattern a value is the literal of, directly or through register copies; None for anything else."""
    root = _ptx_root(defs, value)
    return int(root[2:], 16) if re.fullmatch(r"0[xXfF][0-9A-Fa-f]{1,8}", root) else None


def _ptx_made(defs, value, family):
    """``(operands, position)`` of the ONE statement that makes ``value`` (through copies) when its opcode is of ``family``."""
    made = defs.get(_ptx_root(defs, value), ())
    return (made[0][1], made[0][2]) if len(made) == 1 and re.fullmatch(family, made[0][0]) else (None, None)


def _sigmoid_chain(defs, rounded):
    """The registers ``(exponential, quotient)`` of the element chain behind a value that is rounded to bf16 -- an element times
    ``div.full.f32(1, 1 + ex2.approx.f32(gate x c))`` under the two stated constants -- or None for any other origin."""
    for factor in _ptx_made(defs, rounded, r"mul(\.rn)?\.f32")[0] or ():
        quotient, _ = _ptx_made(defs, factor, r"div\.full\.f32")
        if quotient is None or _ptx_bits(defs, quotient[0]) != kcfg.ONE_BITS:
            continue
        terms, _ = _ptx_made(defs, quotient[1], r"add(\.rn)?\.f32")
        for k, term in enumerate(terms or ()):
            argument, _ = _ptx_made(defs, term, r"ex2\.approx\.f32")
            if argument is None or len(terms) != 2 or _ptx_bits(defs, terms[1 - k]) != kcfg.ONE_BITS:
                continue
            scaled, _ = _ptx_made(defs, argument[0], r"mul(\.rn)?\.f32")
            if scaled and kcfg.NEG_LOG2E_BITS in [_ptx_bits(defs, word) for word in scaled]:
                return _ptx_root(defs, term), _ptx_root(defs, factor)
    return None


def _scale_chain(defs, stored, barrier):
    """The register of the correctly rounded ``amax / 448`` when ``stored`` is ``max(amax / 448, floor)`` of a warp-collective
    maximum taken behind the barrier at ``barrier`` (the row maximum), else None."""
    terms, _ = _ptx_made(defs, stored, r"max\.f32")
    for k, term in enumerate(terms or ()):
        quotient, _ = _ptx_made(defs, term, r"div\.rn\.f32")
        if quotient is None or len(terms) != 2 or _ptx_bits(defs, quotient[1]) != CLAMP_BITS or _ptx_bits(defs, terms[1 - k]) != ROW_FLOOR_BITS:
            continue
        maximum, at = _ptx_made(defs, quotient[0], r"redux\.sync\.max\.f32")
        if maximum is not None and at > barrier:
            return _ptx_root(defs, term)
    return None


@pytest.mark.host_only_test
@pytest.mark.host_only(100)
@pytest.mark.parametrize("arch, cc", (("sm_100a", (10, 0)), ("sm_103a", (10, 3)), ("sm_107a", (10, 7))))
def test_rendering_synchronizes_once_and_waits_before_every_global_access(arch, cc, tmp_path):
    """The kernel compiles for every claimed target under the installed DSL, in every launch arm, with the properties its text
    states.  Synchronization: the thread-block barriers of the rendering are the rows of the kernel's barrier ledger (one), with
    every slot store in front of the barrier and every slot load behind it (a store behind it would refill the slot array, a
    load in front of it would read a word its writer has not synchronized), reached by every thread exactly once (no exit, call
    or trap in front of it, no branch around it and none back in front of it), and no other synchronization object (no
    mbarrier, no asynchronous copy, no tensor memory, no atomic).  Dependent launch: under ``pdl`` the wait in front of EVERY
    global load and store, under ``pdl_release`` the release in front of the wait, neither in the plain arm.  The rounding
    chain, read as which statement feeds which and never as a number of statements: every value that is rounded to bf16 is an
    element times ``div.full.f32(1, 1 + ex2.approx.f32(gate x c))`` under the two stated constants, each with an exponential
    and a quotient of its own, and no such instruction stands outside an element's chain (no flush-to-zero exponential, no
    approximate reciprocal, no hyperbolic tangent either); the stored scale is ``max(amax / 448, floor)`` through the correctly
    rounded division of a warp-collective maximum taken behind the barrier; every clamped value is one of those bf16 values
    (each of them exactly once) times the correctly rounded reciprocal of THAT stored scale, clamped to 448; no other correctly
    rounded division exists.  Where a disassembler of the toolkit decodes the image: no local-memory access (nothing is
    spilled).  A target the installed compiler flavour does not assemble is the entry's own typed decline, and the cell says so
    instead of passing."""
    compiler, kept, rejected = _render(tmp_path, arch, [_spec(arm) for arm in LAUNCH_ARMS])
    if rejected:
        assert all(_UNSERVED in text for text in rejected.values()) and cc == (10, 7) and compiler < entry.SM107_MIN_COMPILER, rejected
        pytest.skip(f"the installed DSL compiles with CUDA {compiler[0]}.{compiler[1]}, which does not assemble {arch}: the entry declines it by name")
    for arm, arm_id in zip(LAUNCH_ARMS, LAUNCH_ARM_IDS):
        cfg = _cfg(arm)
        what = f"{arch} {arm_id}"
        with open(kept[_spec(arm)]["ptx"]) as text:
            ptx = text.read()
        body = re.sub(r"//[^\n]*", "", ptx[ptx.index(".entry") :])
        upper = body.upper()
        barrier = [m.start() for m in re.finditer(r"\bbar\.sync\b", body)]
        stores, loads = ([m.start() for m in re.finditer(rf"\b{op}\.shared\b", body)] for op in ("st", "ld"))
        ledger = kcfg.barrier_ledger(cfg)
        assert barrier and len(barrier) == len(ledger), f"{what}: {len(barrier)} thread-block barriers in the rendering, the kernel's ledger holds {ledger}"
        in_order = stores and loads and max(stores) < barrier[0] and barrier[-1] < min(loads)
        assert in_order, f"{what}: a slot store behind the barrier, or a slot load in front of it"
        # every thread issues the barrier exactly once: nothing leaves the kernel in front of it, a branch in front of it lands
        # in front of it or on it, and no branch behind it leads back (a thread short of the barrier's count parks the block)
        labels = {m.group(1): m.start() for m in re.finditer(r"^\s*([$\w.]+):", body, re.M)}
        branches = [(m.start(), m.group(1)) for m in re.finditer(r"\bbra(?:\.uni)?\s+([$\w.]+)\s*;", body)]
        assert all(target in labels for _, target in branches), f"{what}: a branch to a label outside the kernel body"
        assert not re.search(r"\b(?:ret|exit|trap|call)\b", body[: barrier[0]]), f"{what}: a thread can leave the kernel in front of the barrier"
        around = [target for at, target in branches if (at < barrier[0]) != (labels[target] <= barrier[0])]
        assert not around, f"{what}: a branch around the barrier, or back in front of it ({around})"
        for absent in ("mbarrier", "cp.async", "tcgen05", "atom.", "ex2.approx.ftz", "rcp.approx", "div.approx", "tanh", "sqrt"):
            assert absent not in body, f"{what}: {absent}"
        # the rounding chain as WHICH STATEMENT FEEDS WHICH (never a number of statements): a wrong feed is a wrong byte
        defs = _ptx_defs(body)
        rounded = [word for m in re.finditer(r"\bcvt\.rn\.bf16x2\.f32\s+%\w+\s*,\s*(%\w+)\s*,\s*(%\w+)\s*;", body) for word in m.groups()]
        chains = [_sigmoid_chain(defs, value) for value in rounded]
        assert rounded and all(chains), f"{what}: a value rounded to bf16 is not an element times div.full.f32(1, 1 + ex2.approx.f32(gate x c))"
        for k, op in enumerate(("ex2.approx.f32", "div.full.f32")):
            own = {chain[k] for chain in chains}
            assert len(own) == len(rounded), f"{what}: two rounded values share one {op}"
            assert {m.group(1) for m in re.finditer(rf"\b{re.escape(op)}\s+(%\w+)", body)} == own, f"{what}: a {op} outside an element's chain"
        assert f"{kcfg.NEG_LOG2E_BITS:08X}" in upper and f"{kcfg.ONE_BITS:08X}" in upper, f"{what}: the sigmoid's two constants"
        stored = {_ptx_root(defs, m.group(1)) for m in re.finditer(r"\bst\.global\.f32\s+\[[^\]]*\]\s*,\s*(%\w+)\s*;", body)}
        quotients = {_scale_chain(defs, value, barrier[-1]) for value in stored}
        assert stored and all(quotients), f"{what}: the stored scale is not max(div.rn.f32(row maximum, 448), floor) of a maximum taken behind the barrier"
        clamped = [m.groups() for m in re.finditer(r"\bmin\.xorsign\.abs\.f32\s+%\w+\s*,\s*(%\w+)\s*,\s*(%\w+)\s*;", body)]
        assert clamped and "cvt.rn.satfinite.e4m3x2.f32" in body, f"{what}: the clamp and the saturating convert"
        packed = {m.group(1) for m in re.finditer(r"\bcvt\.rn\.bf16x2\.f32\s+(%\w+)", body)}
        halves = r"mov\.b32\s+\{\s*l\s*,\s*h\s*\}\s*,\s*(%\w+)\s*;\s*mov\.b32\s+(%\w+)\s*,\s*\{\s*0\s*,\s*l\s*\}\s*;\s*mov\.b32\s+(%\w+)\s*,\s*\{\s*0\s*,\s*h\s*\}\s*;"
        widened = {half for m in re.finditer(halves, body) if m.group(1) in packed for half in m.groups()[1:]}  # the bf16 values, exact in fp32
        reciprocals, coded = set(), []
        for value, limit in clamped:
            factors, _ = _ptx_made(defs, value, r"mul(\.rn)?\.f32")
            made = [(word, _ptx_made(defs, word, r"div\.rn\.f32")[0]) for word in factors or ()]
            made = [(word, operands) for word, operands in made if operands and _ptx_bits(defs, operands[0]) == kcfg.ONE_BITS]
            assert len(made) == 1 and {_ptx_root(defs, made[0][1][1])} == stored, f"{what}: a code that is not a product with div.rn.f32(1, the stored scale)"
            assert _ptx_bits(defs, limit) == CLAMP_BITS, f"{what}: a clamp to another limit than 448"
            reciprocals.add(_ptx_root(defs, made[0][0]))
            coded += [_ptx_root(defs, word) for word in factors if word != made[0][0]]
        once = set(coded) == widened and len(set(coded)) == len(clamped)
        assert once, f"{what}: the codes are not one per value rounded to bf16 ({sorted(set(coded) ^ widened)})"
        assert {m.group(1) for m in re.finditer(r"\bdiv\.rn\.f32\s+(%\w+)", body)} == quotients | reciprocals, f"{what}: a div.rn.f32 outside the scale's chain"
        assert f"{ROW_FLOOR_BITS:08X}" in upper, f"{what}: the floor of the scale"
        assert f".reqntid {cfg.THREADS}" in body and re.search(r"\.entry\s+(\w+)", ptx).group(1).startswith(SYMBOL + str(cfg) + "_"), what
        wait, release = _first(body, "griddepcontrol.wait"), _first(body, "griddepcontrol.launch_dependents")
        accesses = [m.start() for m in re.finditer(r"\b(?:ld|st)\.global\b", body)]
        assert accesses, what
        assert (wait is not None) == cfg.PDL and (release is not None) == cfg.PDL_RELEASE, f"{what}: the arm's control instructions"
        if cfg.PDL:
            assert wait < min(accesses), f"{what}: a global access in front of the wait"
        if cfg.PDL_RELEASE:
            assert release < wait, f"{what}: the release behind the wait"
        sass = _sass(kept[_spec(arm)]["cubin"])
        if sass is not None:
            assert not re.search(r"\b(?:STL|LDL)\b", sass), f"{what}: a local-memory access"


# ---------------------------------------------------------------------------------------------------------------------------
# device: the bytes
# ---------------------------------------------------------------------------------------------------------------------------
_ENTRIES = {}
_COUNTS = {}


def _entry(dev, arm=(None, None)):
    """One compiled entry per (device, launch arm) for the cells that only launch."""
    key = (str(dev), arm)
    if key not in _ENTRIES:
        _ENTRIES[key] = make_row_entry(dev, arm)
    return _ENTRIES[key]


def _outs(rows, dev, extra=0, codes_fill=0xA5, scales_fill=-7.0):
    """Fresh caller-owned outputs of ``rows + extra`` rows, sentinel-filled."""
    return dict(
        codes=torch.full((rows + extra, WIDTH), codes_fill, dtype=U8, device=dev).view(E4M3),
        scales=torch.full((rows + extra, 1), scales_fill, dtype=FP32, device=dev),
    )


def _snap(k, attn, gate):
    """One launch into fresh caller-owned buffers: ``{"codes": uint8, "scales": fp32}`` clones."""
    outs = _outs(attn.shape[0], attn.device)
    k(attn, gate, **outs)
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


def _report(label, counts):
    """What a reference cell counted, as one line of the run's "measured" section (reported, never asserted)."""
    import frost_routing

    bitwise, rows, off, undecided = (counts[name] for name in ("rows_bitwise", "rows", "off_nearest", "undecided"))
    _COUNTS[label] = f"{label}: {bitwise} of {rows} rows bitwise the rule of the true nearest, {off} codes off it, {undecided} elements undecided"
    frost_routing.measured(f"{MEASURED}, the reference's counts (reported, not asserted)", "; ".join(_COUNTS.values()))


def _held_to_the_reference(got, attn, gate, label):
    """The existence form on one launch's bytes; a row whose elements are all decided is then bitwise the rule of its true
    nearest values (the helper's own count says so, and the cell asserts it)."""
    counts = assert_row_reference(got["codes"], got["scales"], attn, gate, label=label)
    undecided_rows = int((~row_members(attn, gate)[3]).any(dim=1).sum())
    assert counts["rows_bitwise"] >= counts["rows"] - undecided_rows, f"{label}: a row decided throughout is not bitwise the rule ({counts})"
    _report(label, counts)
    return counts


@pytest.mark.parametrize("kind", ("random", "adversarial", "structured"))
@pytest.mark.parametrize("rows", (1, 2, 8, MAX_ROWS))
def test_matches_the_reference(rows, kind):
    """The codes and the scales against the reference, into outputs one row taller than the call (the row past the call keeps
    its sentinel).  Random rows, rows that open with every pair of the suite's special values, and structured rows (a zero row,
    a row of negative zeros, a row under the floor scale, a dominant element in the last and in the first column, a row gated
    off, a row of two values under a passing gate, a row under a gate of 0)."""
    dev = _row_device_or_skip()
    attn, gate = make_row_operands(rows, dev, seed=11 * rows + len(kind), kind=kind)
    outs = _outs(rows, dev, extra=1)
    codes, scales = _entry(dev)(attn, gate, **outs)
    torch.cuda.synchronize()
    assert codes is outs["codes"] and scales is outs["scales"]
    _held_to_the_reference(outs, attn, gate, f"{kind} rows {rows}")
    _assert_untouched(outs, rows, f"{kind} rows {rows}")


def test_every_gate_pattern_meets_the_reference():
    """EVERY bf16 gate that is not a NaN -- the 65,280 finite patterns and both infinities -- in ONE call of 154 rows: eleven rows
    hold the patterns once, in order, and the call repeats them under fourteen ``attn`` fills (+-1, +-448, the largest finite
    magnitude of both signs, a tiny value, the smallest subnormal of both signs, and five random draws of growing magnitude).
    Every pattern is launched and held to the reference; what the bytes SHOW of the chain at a pattern is less.  A row holds
    6,144 consecutive patterns, its scale comes from its largest gated value, and an element is seen in its code only while its
    gated value is above about ``2**-19`` of that: these rows see the chain at the gates from -17 up.  A more negative gate
    beside milder ones has the code of a zero whatever the chain computes there; those gates have rows of their own in the
    cell below (-8 down to the overflow of the exponential) and in the zone cell (the overflow and everything past it)."""
    dev = _row_device_or_skip()
    patterns = torch.arange(0x10000, dtype=torch.int64)
    patterns = patterns[(patterns & 0x7FFF) <= 0x7F80]
    block = (len(patterns) + WIDTH - 1) // WIDTH
    gates = bf16_from_patterns(torch.cat([patterns, patterns[: block * WIDTH - len(patterns)]])).reshape(block, WIDTH)
    gen = torch.Generator(device="cpu").manual_seed(77)
    fills = [_patterns(p).expand(block, WIDTH) for p in (0x3F80, 0xBF80, 0x43E0, 0xC3E0, 0x7F7F, 0xFF7F, 0x0380, 0x0001, 0x8001)]
    fills += [(torch.randn(block, WIDTH, generator=gen) * magnitude).to(BF16) for magnitude in (1.0, 2.0**-20, 2.0**40, 2.0**100, 2.0**120)]
    attn, gate = torch.cat(fills).contiguous().to(dev), gates.repeat(len(fills), 1).contiguous().to(dev)
    assert attn.shape[0] == 154 <= MAX_ROWS
    _held_to_the_reference(_snap(_entry(dev), attn, gate), attn, gate, "every gate pattern")


def test_every_gate_from_minus_8_down_to_the_overflow_in_a_row_of_its_own():
    """One row per bf16 gate from -8.0 (``0xC100``) down to -88.5 (``0xC2B1``, the last gate above the overflow of the
    exponential): the gate is constant along its row and ``attn`` is near ``k (1 + exp(-gate))``, so the row's gated values are
    ordinary and of one size, and its scale and ALL of its codes are the chain's at that one gate.  434 rows in three calls.
    Each call is held to the reference, which refuses a wrong chain at every one of these rows (the host cell
    ``test_reference_refuses_a_wrong_chain_at_every_gate_of_the_rows_of_one_gate``); and, stated without the reference, no code
    is that of a zero and no scale is the floor -- nothing is gated off above the overflow."""
    dev = _row_device_or_skip()
    attn, gate = _one_gate_rows()
    k = _entry(dev)
    for call, (a, g) in enumerate(zip(attn.split(MAX_ROWS), gate.split(MAX_ROWS))):
        label = f"one gate per row from {float(g[0, 0])!r} down, call {call}"
        a, g = a.to(dev), g.to(dev)
        got = _snap(k, a, g)
        _held_to_the_reference(got, a, g, label)
        gated_off = ((got["codes"] & 0x7F) == 0).any(dim=1) | (got["scales"].view(torch.int32).reshape(-1) <= ROW_FLOOR_BITS)
        assert not bool(gated_off.any()), f"{label}: a zero code or the floor scale at gate {float(g[gated_off][0, 0])!r}"


#: E4M3 codes of exact values under scale 1 (a row maximum of 448), stated as literals: the saturated codes, values on the grid,
#: exact rounding ties (to the EVEN code), the subnormal codes, signed zeros
_LITERAL_CODES = (
    (448.0, 0x7E),
    (-448.0, 0xFE),
    (432.0, 0x7E),  # the tie of 416 (0x7D) and 448 (0x7E)
    (400.0, 0x7C),  # the tie of 384 (0x7C) and 416 (0x7D)
    (-400.0, 0xFC),
    (1.0, 0x38),
    (1.125, 0x39),
    (1.0625, 0x38),  # the tie of 1 (0x38) and 1.125 (0x39)
    (1.1875, 0x3A),  # the tie of 1.125 (0x39) and 1.25 (0x3A)
    (-1.0625, 0xB8),
    (2.0**-9, 0x01),  # the smallest subnormal code
    (2.0**-10, 0x00),  # the tie of 0 and 2**-9
    (-(2.0**-10), 0x80),  # a negative value that rounds to zero keeps its sign
    (1.5 * 2.0**-9, 0x02),  # the tie of 2**-9 (0x01) and 2**-8 (0x02)
    (2.0**-11, 0x00),
    (0.0, 0x00),
    (-0.0, 0x80),
)


def test_rows_whose_bytes_are_stated_as_literals():
    """Rows whose gated value is exact, with bytes written out here, not computed.  Under a gate that passes ``attn`` (40, and
    ``+inf``): a zero row and a row of negative zeros (the floor scale; the codes of the signed zeros); the floor on both sides
    of its knee; a row under scale 1 that holds exact rounding ties (to the even code), the saturated codes, the subnormal codes
    and signed zeros; a row whose maximum is its LAST element and one whose maximum is its first; the largest finite magnitude
    between two rows of tiny values (a row's maximum never crosses into a neighbour).  Under a gate of 0 the same bytes from
    twice the values (the gate halves).  Under a gate far below the overflow of the exponential, a row of huge values: the
    codes of the zeros of ``attn``'s signs under the floor scale.  The whole call is also held to the reference."""
    dev = _row_device_or_skip()
    attn = torch.zeros(14, WIDTH, dtype=BF16)
    gate = torch.full((14, WIDTH), 40.0, dtype=BF16)
    attn[1] = -0.0
    below, knee, above = (_patterns(p) for p in (ROW_KNEE_PATTERN - 1, ROW_KNEE_PATTERN, ROW_KNEE_PATTERN + 1))
    attn[2, 5], attn[3, 5], attn[4, 5] = below, knee, above
    attn[2, 9] = 2.0**-10  # half the knee, under the floor scale
    values = torch.tensor([v for v, _ in _LITERAL_CODES]).to(BF16)
    assert torch.equal(values.float(), torch.tensor([v for v, _ in _LITERAL_CODES])), "every literal is a bf16 value"
    count = len(values)
    attn[5, 100 : 100 + count] = values
    attn[5, WIDTH - count :] = values  # the same values in the row's last vectors
    attn[6, 100 : 100 + count] = (values.float() * 2.0).to(BF16)  # a gate of 0 halves them: the bytes of row 5
    gate[6] = 0.0
    below_448 = values[2:]  # without the two values that hold the maximum themselves
    attn[7, WIDTH - 1] = -448.0  # the row's ONLY maximum is its last element
    attn[7, : len(below_448)] = below_448
    attn[8, 0] = 448.0  # the row's ONLY maximum is its first element
    attn[8, WIDTH - len(below_448) :] = below_448
    attn[9] = 2.0**-40  # a row of tiny values ...
    attn[10] = _patterns(0x7F7F)  # ... beside a row of the largest finite magnitude
    attn[11] = 2.0**-40
    attn[12, ::2], attn[12, 1::2] = 448.0, -448.0
    gate[12] = float("inf")
    attn[13, ::2], attn[13, 1::2] = 3.0e38, -3.0e38  # gated off: only the signs are left
    gate[13] = -104.0
    attn, gate = attn.to(dev), gate.to(dev)
    got = _snap(_entry(dev), attn, gate)
    _held_to_the_reference(got, attn, gate, "the literal rows")
    codes, scales = got["codes"].cpu(), got["scales"].view(torch.int32).cpu().reshape(-1)
    one = 0x3F800000
    assert int(scales[0]) == ROW_FLOOR_BITS and bool((codes[0] == 0x00).all()), "a zero row"
    assert int(scales[1]) == ROW_FLOOR_BITS and bool((codes[1] == 0x80).all()), "a row of negative zeros"
    assert int(scales[2]) == ROW_FLOOR_BITS and int(scales[3]) == ROW_FLOOR_BITS, "the floor up to its knee"
    assert int(scales[4]) > ROW_FLOOR_BITS and [int(codes[r, 5]) for r in (2, 3, 4)] == [0x7E] * 3, "around the knee"
    assert int(codes[2, 9]) == 0x76, "under the floor scale half the knee is the code of 224"
    want = torch.tensor([c for _, c in _LITERAL_CODES], dtype=U8)
    assert int(scales[5]) == one and torch.equal(codes[5, 100 : 100 + count], want) and torch.equal(codes[5, WIDTH - count :], want)
    assert int(scales[6]) == one and torch.equal(codes[6, 100 : 100 + count], want), "a gate of 0 halves"
    assert int(scales[7]) == one and int(codes[7, WIDTH - 1]) == 0xFE and torch.equal(codes[7, : count - 2], want[2:]), "a maximum in the last column"
    assert int(scales[8]) == one and int(codes[8, 0]) == 0x7E and torch.equal(codes[8, WIDTH - count + 2 :], want[2:]), "a maximum in the first column"
    assert int(scales[9]) == ROW_FLOOR_BITS and int(scales[11]) == ROW_FLOOR_BITS and bool((codes[10] == 0x7E).all()), "tiny rows beside the largest row"
    assert int(scales[10]) == int(row_scales(_patterns(0x7F7F).float())[0].view(torch.int32)), "the scale of the largest finite magnitude"
    assert int(scales[12]) == one and bool((codes[12, ::2] == 0x7E).all()) and bool((codes[12, 1::2] == 0xFE).all()), "a gate of +inf passes"
    assert int(scales[13]) == ROW_FLOOR_BITS and bool((codes[13, ::2] == 0x00).all()) and bool((codes[13, 1::2] == 0x80).all()), "a row gated off"


def _zone_rows(gate_patterns):
    """``(attn, gate)`` on the host: one row per pattern of ``ZONE_ATTN``, every element that value, under the gates
    ``gate_patterns`` cycled along the row."""
    attn = torch.stack([_patterns(p).expand(WIDTH) for p in ZONE_ATTN]).contiguous()
    gate = _patterns(*gate_patterns).repeat(WIDTH // len(gate_patterns) + 1)[:WIDTH].expand(len(ZONE_ATTN), WIDTH).contiguous()
    return attn, gate


def test_a_gate_at_or_below_minus_89_writes_the_zero_of_attns_sign():
    """The gate -89.0 (the bf16 pattern ``0xC2B2``, the first gate at which the base-2 exponential overflows fp32) and ``-inf``,
    alternating along the row, under ``attn`` = +-1, +-448, the largest finite magnitude of both signs and the two zeros: EVERY
    gated value is exactly the zero of ``attn``'s sign -- the code ``0x00`` / ``0x80`` -- and each row has the floor scale.  Two
    more rows mix such elements with three ordinary ones (``attn`` 2, -2, 2 under a gate of 40, in the first column, the middle
    and the last): the row's scale is that of a maximum of 2 alone, whatever the magnitude of the elements gated off.  Six more
    rows hold EVERY bf16 gate at and below -89 (15,567 patterns down to ``-inf``, three rows) under the largest finite ``attn``
    of each sign -- large enough that a sigmoid of a single subnormal unit would still reach a code -- and are zero rows too.
    An exact statement, not one through the bracket of the exact product (which is not zero there)."""
    dev = _row_device_or_skip()
    attn, gate = _zone_rows((GATE_M89, GATE_NEG_INF))
    mixed_attn = torch.stack([_patterns(0x7F7F).expand(WIDTH), _patterns(0xC3E0).expand(WIDTH)]).contiguous()
    mixed_gate = gate[:2].clone()
    ordinary = (0, WIDTH // 2, WIDTH - 1)
    for row in range(2):
        for column, value in zip(ordinary, (2.0, -2.0, 2.0)):
            mixed_attn[row, column], mixed_gate[row, column] = value, 40.0
    below = torch.arange(GATE_M89, GATE_NEG_INF + 1, dtype=torch.int64)
    below_rows = (len(below) + WIDTH - 1) // WIDTH
    below_gate = bf16_from_patterns(torch.cat([below, below[: below_rows * WIDTH - len(below)]])).reshape(below_rows, WIDTH)
    below_attn = torch.cat([_patterns(p).expand(below_rows, WIDTH) for p in (0x7F7F, 0xFF7F)])
    attn, gate = torch.cat([attn, mixed_attn, below_attn]).to(dev), torch.cat([gate, mixed_gate, below_gate, below_gate]).to(dev)
    got = _snap(_entry(dev), attn, gate)
    _held_to_the_reference(got, attn, gate, "the gate -89 and -inf")
    codes, scales = got["codes"].cpu(), got["scales"].view(torch.int32).cpu().reshape(-1)
    for row, pattern in enumerate(ZONE_ATTN):
        zero = 0x80 if pattern & 0x8000 else 0x00
        assert bool((codes[row] == zero).all()) and int(scales[row]) == ROW_FLOOR_BITS, f"attn 0x{pattern:04X}: every code 0x{zero:02x} under the floor scale"
    two = int(row_scales(torch.tensor([2.0]))[0].view(torch.int32))
    off = torch.ones(WIDTH, dtype=torch.bool)
    off[list(ordinary)] = False
    for row, zero in ((len(ZONE_ATTN), 0x00), (len(ZONE_ATTN) + 1, 0x80)):
        assert int(scales[row]) == two, "the scale of the ordinary elements alone"
        assert [int(codes[row, c]) for c in ordinary] == [0x7E, 0xFE, 0x7E] and bool((codes[row][off] == zero).all()), "the elements gated off add nothing"
    first = len(ZONE_ATTN) + 2
    for rows, zero in ((slice(first, first + below_rows), 0x00), (slice(first + below_rows, first + 2 * below_rows), 0x80)):
        assert bool((codes[rows] == zero).all()) and bool((scales[rows] == ROW_FLOOR_BITS).all()), f"every gate at and below -89: every code 0x{zero:02x}"


def test_the_gate_beside_the_overflow_is_not_gated_off():
    """The gate -88.5 (the bf16 pattern ``0xC2B1``, ONE bf16 gate above the overflow of the exponential) under the ``attn``
    values of the cell above, and under ``2**110``: the sigmoid is an fp32 subnormal, NOT zero.  The rows of the largest finite
    magnitude hold a gated value near 1.25: every code is that of +-448 and the scale is above the floor; under ``2**110`` the
    gated value is below the floor's knee and its code is not zero.  Together with the cell above this pins the boundary between
    two neighbouring bf16 gates: a chain that gates off one gate early fails here, one that overflows one gate late fails
    there."""
    dev = _row_device_or_skip()
    attn, gate = _zone_rows((GATE_M88_5,))
    attn = torch.cat([attn, torch.full((1, WIDTH), 2.0**110).to(BF16)])
    gate = torch.cat([gate, gate[:1]])
    attn, gate = attn.to(dev), gate.to(dev)
    got = _snap(_entry(dev), attn, gate)
    _held_to_the_reference(got, attn, gate, "the gate -88.5")
    codes, scales = got["codes"].cpu(), got["scales"].view(torch.int32).cpu().reshape(-1)
    for row, pattern in enumerate(ZONE_ATTN):
        if pattern & 0x7FFF == 0x7F7F:
            assert (
                bool((codes[row] == (0xFE if pattern & 0x8000 else 0x7E)).all()) and int(scales[row]) > ROW_FLOOR_BITS
            ), f"attn 0x{pattern:04X} is not gated off"
    assert int(scales[-1]) == ROW_FLOOR_BITS and bool(((codes[-1] & 0x7F) != 0).all()), "a gated value below the knee, not zero"


def test_the_two_sides_of_each_change_of_regime():
    """Gate pairs on the two sides of each change of the chain's regime, as bf16 patterns, one row each.  -87.0 / -87.5: the
    sigmoid a normal fp32 value against a subnormal one (the margin gains its absolute term), under ``attn`` large enough that
    the gated values are ordinary.  +87.0 / +87.5: the exponential a normal value against a subnormal one -- the gate passes
    ``attn`` at both.  16.5 / 16.75: ``1 + e`` rounds to exactly 1 from 16.75 up, so the row at 16.75 is bitwise the rule of
    ``attn`` and the row at 16.5 is held to the reference."""
    dev = _row_device_or_skip()
    pairs = (GATE_M87, GATE_M87_5, 0x42AE, 0x42AF, 0x4184, 0x4186)
    gen = torch.Generator(device="cpu").manual_seed(87)
    attn = torch.randn(len(pairs), WIDTH, generator=gen)
    attn[:2] *= 2.0**120
    attn = attn.to(BF16)
    gate = torch.stack([_patterns(p).expand(WIDTH) for p in pairs]).contiguous()
    attn, gate = attn.to(dev), gate.to(dev)
    got = _snap(_entry(dev), attn, gate)
    _held_to_the_reference(got, attn, gate, "the two sides of each change of regime")
    passing = [2, 3, 5]
    assert_row_bitwise(got["codes"][passing], got["scales"][passing], attn[passing], label="a gate that passes attn")


def test_recorded_pairs_follow_the_chain_and_not_the_true_nearest():
    """The recorded pair of the host cell above at the gate -73, both signs, one row each (every element the pair, so the row's
    scale is the scale of its gated value and names it).  The exact product lies 29 fp32 units from the midpoint of its bf16
    bracket on the true nearest's side; the fp32 rounding of the chain's exponent moves the chain's value 12.6 units to the
    OTHER side, and the documented error of its two approximate instructions (at most 6.1 units here) cannot bring it back.
    The stored scale is therefore the scale of the bf16 neighbour that is NOT the true nearest -- bytes the reference of the
    family's other class (the quotient: the true nearest beyond 2.5 units) refuses, and this class's reference admits."""
    dev = _row_device_or_skip()
    pairs = [pair for pair in _OFF_THE_NEAREST if pair[1] == 0xC292]
    attn = torch.stack([_patterns(a).expand(WIDTH) for a, _, _, _ in pairs]).contiguous().to(dev)
    gate = torch.stack([_patterns(g).expand(WIDTH) for _, g, _, _ in pairs]).contiguous().to(dev)
    got = _snap(_entry(dev), attn, gate)
    _held_to_the_reference(got, attn, gate, "the recorded pairs")
    chain = _patterns(*(c for _, _, _, c in pairs)).reshape(-1, 1).expand(-1, WIDTH)
    assert_row_bitwise(got["codes"], got["scales"], chain, label="the chain's value, not the true nearest")


def test_rows_of_wider_slabs_one_tensor_as_both_inputs_and_a_repeated_row():
    """``attn`` and ``gate`` bind as the rows of two WIDER slabs with different row strides (each whole 16-byte vectors): the
    columns between two rows hold huge values that no row may read.  The outputs bind at the smallest alignment their stores
    need: ``codes`` at an address that is 8 and not 16 bytes aligned, ``scales`` at one that is 4 and not 8.  ONE tensor binds
    as both inputs.  An input binds as ONE row repeated (stride 0): every row writes that row's bytes."""
    dev = _row_device_or_skip()
    k = _entry(dev)
    rows = 5
    clean_attn, clean_gate = make_row_operands(rows, seed=31, kind="structured")
    attn_slab, gate_slab = torch.full((rows, WIDTH + 24), 3.0e38, dtype=BF16), torch.full((rows, WIDTH + 8), 3.0e38, dtype=BF16)
    attn_slab[:, :WIDTH], gate_slab[:, :WIDTH] = clean_attn, clean_gate
    attn, gate = attn_slab.to(dev)[:, :WIDTH], gate_slab.to(dev)[:, :WIDTH]
    assert not attn.is_contiguous() and (attn.stride(0), gate.stride(0)) == (WIDTH + 24, WIDTH + 8)
    raw_codes = torch.full((rows * WIDTH + 64,), 0xA5, dtype=U8, device=dev)
    raw_scales = torch.full((4 * rows + 64,), 0xA5, dtype=U8, device=dev)
    codes = raw_codes[8 : 8 + rows * WIDTH].view(E4M3).reshape(rows, WIDTH)
    scales = raw_scales[4 : 4 + 4 * rows].view(FP32).reshape(rows, 1)
    assert codes.data_ptr() % 16 == 8 and scales.data_ptr() % 8 == 4
    k(attn, gate, codes, scales)
    torch.cuda.synchronize()
    _assert_same(dict(codes=codes, scales=scales), _snap(k, clean_attn.to(dev), clean_gate.to(dev)), "the rows of two wider slabs")
    assert bool((raw_codes[:8] == 0xA5).all()) and bool((raw_codes[8 + rows * WIDTH :] == 0xA5).all()), "a code byte outside the operand"
    assert bool((raw_scales[:4] == 0xA5).all()) and bool((raw_scales[4 + 4 * rows :] == 0xA5).all()), "a scale byte outside the operand"
    both = clean_attn.to(dev)
    _held_to_the_reference(_snap(k, both, both), both, both, "one tensor as both inputs")
    one_attn, one_gate = make_row_operands(1, dev, seed=32)
    alone = _snap(k, one_attn, one_gate)
    repeated = _snap(k, one_attn.expand(rows, WIDTH), one_gate.expand(rows, WIDTH))
    _assert_same(repeated, {name: t.expand(rows, -1) for name, t in alone.items()}, "a repeated row")


def test_nan_and_infinity_rows_touch_only_their_row():
    """A row that holds a NaN or an infinity in ``attn``, or a NaN in ``gate``, leaves its OWN codes and scale unspecified.
    Every other row of the call writes the bytes it writes without such a neighbour.  What the affected rows hold is one line
    of the run's "measured" section, never an assertion."""
    dev = _row_device_or_skip()
    import frost_routing

    k = _entry(dev)
    rows = 11
    clean_attn, clean_gate = make_row_operands(rows, seed=41, kind="structured")
    attn, gate = clean_attn.clone(), clean_gate.clone()
    affected = {
        2: ("one NaN in attn", attn, float("nan")),
        4: ("+inf in attn", attn, float("inf")),
        6: ("-inf in attn", attn, float("-inf")),
        8: ("one NaN in gate", gate, float("nan")),
        10: ("a row of NaN in attn", attn, float("nan")),
    }
    for row, (what, operand, value) in affected.items():
        if what.startswith("a row"):
            operand[row] = value
        else:
            operand[row, 777 + row] = value
    got = _snap(k, attn.to(dev), gate.to(dev))
    want = _snap(k, clean_attn.to(dev), clean_gate.to(dev))
    others = [r for r in range(rows) if r not in affected]
    _assert_same({n: t[others] for n, t in got.items()}, {n: t[others] for n, t in want.items()}, "the rows beside a non-finite row")
    seen = []
    for row, (what, _, _) in affected.items():
        bits = int(got["scales"].view(torch.int32)[row, 0]) & 0xFFFFFFFF
        codes = sorted(set(got["codes"][row].tolist()))
        seen.append(f"{what}: scale bits 0x{bits:08x}, {len(codes)} distinct codes {[hex(c) for c in codes[:6]]}")
    frost_routing.measured(f"{MEASURED}, rows with a NaN or an infinity (reported, not asserted)", "; ".join(seen))


# ---------------------------------------------------------------------------------------------------------------------------
# device: ownership, the launch arms, the compile, capture, the warm path
# ---------------------------------------------------------------------------------------------------------------------------
def test_output_ownership_per_output():
    """An output the caller passes is returned as given; one it does not pass is the entry's own of that row count -- each slot
    alone.  The entry-owned pair has the call's rows; another row count has another pair; a taller caller-owned output keeps
    its rows past the call."""
    dev = _row_device_or_skip()
    k = make_row_entry(dev)
    rows = 5
    attn, gate = make_row_operands(rows, dev, seed=51)
    want = _snap(k, attn, gate)
    codes, scales = k(attn, gate)
    torch.cuda.synchronize()
    owned = k.outputs(rows)
    assert codes is owned["codes"] and scales is owned["scales"] and tuple(codes.shape) == (rows, WIDTH) and tuple(scales.shape) == (rows, 1)
    assert codes.dtype == E4M3 and scales.dtype == FP32
    _assert_same(dict(codes=codes, scales=scales), want, "entry-owned outputs")
    mine = _outs(rows, dev, extra=3)
    got_codes, got_scales = k(attn, gate, codes=mine["codes"])
    torch.cuda.synchronize()
    assert got_codes is mine["codes"] and got_scales is owned["scales"]
    _assert_same(dict(codes=got_codes[:rows], scales=got_scales), want, "caller-owned codes, entry-owned scales")
    owned["codes"].view(U8).fill_(0)
    got_codes, got_scales = k(attn, gate, scales=mine["scales"])
    torch.cuda.synchronize()
    assert got_codes is owned["codes"] and got_scales is mine["scales"]
    _assert_same(dict(codes=got_codes, scales=got_scales[:rows]), want, "entry-owned codes, caller-owned scales")
    _assert_untouched(mine, rows, "a taller caller-owned output")
    assert k(attn[:2], gate[:2])[0] is k.outputs(2)["codes"] and k.outputs(2)["codes"] is not owned["codes"] and set(k.buffers) == {2, rows}
    torch.cuda.synchronize()


@pytest.mark.parametrize("rows", (1, 17, MAX_ROWS))
def test_bit_neutral_arms_write_the_default_bytes(rows):
    """The wait arm and the release + wait arm write the bytes of the plain arm (an idle stream: the wait returns at once)."""
    dev = _row_device_or_skip()
    attn, gate = make_row_operands(rows, dev, seed=60 + rows, kind="structured")
    want = _snap(_entry(dev), attn, gate)
    for arm, arm_id in zip(LAUNCH_ARMS[1:], LAUNCH_ARM_IDS[1:]):
        _assert_same(_snap(_entry(dev, arm), attn, gate), want, f"{arm_id} rows {rows}")


def test_release_overlaps_a_dependent_without_changing_bytes():
    """The release with a dependent on the stream: the step built with ``pdl=True`` (release + wait) followed by launches that
    carry the programmatic-stream-serialization attribute, wait, and copy the step's ``codes`` and ``scales``
    (``pdl_dependent_copy.DependentCopy``).  The dependent may start while the step runs; its wait holds its reads.  Eager and
    captured in a CUDA graph, at 2 and 32 rows: the copied bytes are those of the plain step."""
    dev = _row_device_or_skip()
    from pdl_dependent_copy import DependentCopy

    copy = DependentCopy(dev)
    k = make_row_entry(dev, (True, None))
    assert k.cfg.PDL and k.cfg.PDL_RELEASE
    for rows in (2, 32):
        attn, gate = make_row_operands(rows, dev, seed=61 + rows)
        want = _snap(_entry(dev), attn, gate)
        k.compile(rows)
        copies = dict(codes=torch.zeros(rows, WIDTH, dtype=U8, device=dev), scales=torch.zeros(rows, 1, dtype=FP32, device=dev))

        def chain():
            codes, scales = k(attn, gate)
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


#: the passes of the early-releasing writer over an operand of the row ceiling: long against the start of a dependent
_WRITER_PASSES = 40


@pytest.mark.parametrize("written", ("attn", "gate"))
def test_wait_holds_every_read_behind_a_predecessor_that_released_early(written):
    """The POSITION of the dependent-launch wait, on a device, for each input.  The stream predecessor is a launch that releases
    its dependents as its FIRST statement and only then writes the input (``pdl_dependent_copy.EarlyReleaseWriter``: one thread
    block walks the slab in many passes, of which only the last leaves the written values).  The step's kernel therefore STARTS
    while that input holds other bytes, and its wait is the only thing that holds its reads.

    The positive control comes first: a dependent WITHOUT a wait copies the slab's last row behind the same writer and must read
    other bytes than the written ones, launched eagerly and replayed from a CUDA graph.  Only behind that observation does a
    pass of the step show anything; where the early start does not reproduce at all, the cell SKIPS (a coverage gap, not a
    pass), and either outcome is one line of the run's "measured" section.

    Then the step, in the wait and the release + wait arm, eager and captured: codes and scales are bitwise those of the plain
    step on the written values.  A kernel that read a row in front of its wait fails here.  The eager launches are WARM ones: the
    first launch of a freshly compiled kernel has been observed to wait for the work in flight and would show nothing."""
    dev = _row_device_or_skip()
    import frost_routing
    from pdl_dependent_copy import DependentCopy, EarlyReleaseWriter

    rows = MAX_ROWS
    index = ("attn", "gate").index(written)
    new = make_row_operands(rows, dev, seed=67)
    stale = make_row_operands(rows, dev, seed=68)[index]
    operands = list(new)
    operands[index] = slab = stale.clone()  # the operand the writer fills; the other one holds its values throughout
    writer, unwaited = EarlyReleaseWriter(dev, _WRITER_PASSES), DependentCopy(dev, wait=False)
    seen = torch.zeros(WIDTH, dtype=BF16, device=dev)

    def control():
        writer(new[index], slab)
        unwaited(slab[-1], seen)  # no wait: it reads whatever the last row holds when it starts

    def early_starts(run):
        """How many of four runs of the control read other bytes than the written ones (the dependent started in front of the write)."""
        count = 0
        for _ in range(4):
            slab.copy_(stale)
            seen.view(torch.int16).fill_(0)
            torch.cuda.synchronize()  # an idle stream: the writer is the dependent's only predecessor in flight
            run()
            torch.cuda.synchronize()
            assert torch.equal(slab.view(torch.int16), new[index].view(torch.int16)), "the writer leaves the written bytes"
            count += int(not torch.equal(seen.view(torch.int16), new[index][-1].view(torch.int16)))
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
    key = f"{MEASURED}, the wait behind a predecessor that writes {written} after its release"
    seen_text = f"the control (a dependent without a wait) read other bytes than the written ones in {eager} of 4 eager launches and {captured} of 4 replays"
    if eager + captured == 0:
        frost_routing.measured(key, f"NOT COMPARED: {seen_text} -- the early start did not reproduce on this device")
        pytest.skip(f"{seen_text}: the early start did not reproduce on this device (a coverage gap, not a pass)")
    want = _snap(_entry(dev), *new)
    compared, differing = 0, []
    for arm, arm_id in zip(LAUNCH_ARMS[1:], LAUNCH_ARM_IDS[1:]):
        k = _entry(dev, arm)
        k.compile()
        outs = _outs(rows, dev)

        def chain():
            writer(new[index], slab)  # releases at its entry, then writes the input
            k(*operands, **outs)  # may start at once; every read of the input is behind its wait

        def restore():
            slab.copy_(stale)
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
    dev = _row_device_or_skip()
    import frost_routing
    from pdl_dependent_copy import DependentCopy, EarlyReleaseWriter

    rows = MAX_ROWS
    new = make_row_operands(rows, dev, seed=77)[0]
    stale = make_row_operands(rows, dev, seed=78)[0]
    slab = stale.clone()
    attn, gate = make_row_operands(8, dev, seed=79)  # the step's own operands: nobody writes them
    want = _snap(_entry(dev), attn, gate)
    writer, unwaited = EarlyReleaseWriter(dev, _WRITER_PASSES), DependentCopy(dev, wait=False)
    seen = torch.zeros(WIDTH, dtype=BF16, device=dev)
    k = _entry(dev, (True, None))
    k.compile()
    outs = _outs(8, dev)

    def control():
        writer(new, slab)
        unwaited(slab[-1], seen)  # no wait: it reads whatever the last row holds when it starts

    def chain():
        writer(new, slab)  # releases at its entry, then writes the slab
        k(attn, gate, **outs)  # starts at that release, releases as its first statement, then waits for the writer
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

    key = f"{MEASURED}, the release in front of the wait reaches a dependent"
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
    dev = _row_device_or_skip()
    import cutlass.cute as cute

    k = make_row_entry(dev, (True, None))
    k.compile()
    assert len(k.compiled) == 1 and not k.buffers, "compile() allocates no output"

    def forbidden(*args, **kwargs):
        raise AssertionError("a second trace-compile")

    monkeypatch.setattr(cute, "compile", forbidden)
    k.compile()
    k.compile(3)
    assert set(k.buffers) == {3}
    for rows in (1, 2, 3, 17, MAX_ROWS - 1, MAX_ROWS):
        attn, gate = make_row_operands(rows, dev, seed=70 + rows)
        _held_to_the_reference(_snap(k, attn, gate), attn, gate, f"one compile, rows {rows}")
    assert len(k.compiled) == 1 and len(k.kernel_symbols_for(1)) == 1


def test_compile_declines_a_dsl_below_the_floor_before_the_kernel_is_built(monkeypatch):
    dev = _row_device_or_skip()
    from cudnn.frost import buffers

    monkeypatch.setattr(buffers, "_DSL_STATE", (True, ("nvidia-cutlass-dsl", "4.7.1")))
    k = make_row_entry(dev)
    with pytest.raises(NotImplementedError, match="found 4.7.1"):
        k.compile()
    with pytest.raises(NotImplementedError, match="found 4.7.1"):
        k(*make_row_operands(1, dev))
    assert not k.compiled and not k.buffers


def test_graph_capture_replays_bitwise_with_eager():
    """Several launches captured into one CUDA graph after ``compile(rows)``: the replay is bitwise the eager run, and after the
    operands change IN PLACE the replay is bitwise a fresh eager run on the new values (every operand is a launch argument: the
    graph holds addresses, never values)."""
    dev = _row_device_or_skip()
    rows = 6
    arms = ((True, None), (True, False), (True, None), (None, None))
    entries = [_entry(dev, arm) for arm in arms]
    for k in entries:
        k.compile(rows)
    operands = [make_row_operands(rows, dev, seed=100 + i, kind="structured" if i == 1 else "random") for i in range(len(arms))]
    outs = [_outs(rows, dev) for _ in arms]

    def eager():
        return [_snap(k, attn, gate) for k, (attn, gate) in zip(entries, operands)]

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
            for k, (attn, gate), o in zip(entries, operands, outs):
                k(attn, gate, **o)
        for _ in range(3):
            for got, ref in zip(replay(), want):
                _assert_same(got, ref, "graph replay bitwise with eager")
        for i, (attn, gate) in enumerate(operands):  # new values in the same storage
            new_attn, new_gate = make_row_operands(rows, dev, seed=500 + i)
            attn.copy_(new_attn)
            gate.copy_(new_gate)
        got_all = [{n: t.clone() for n, t in got.items()} for got in replay()]
        for got, ref in zip(got_all, eager()):
            _assert_same(got, ref, "the replay reads the operands' current values")
    finally:
        graph.reset()


def test_warm_call_allocates_nothing_and_never_synchronizes():
    """The warm path: with caller-owned outputs and with entry-owned outputs of a row count that was already called, three calls
    allocate no device memory, and a call under ``set_sync_debug_mode('error')`` raises nothing (no device read reaches the
    host)."""
    dev = _row_device_or_skip()
    rows = 8
    k = make_row_entry(dev, (True, None))
    attn, gate = make_row_operands(rows, dev, seed=81)
    mine = _outs(rows, dev)
    want = _snap(k, attn, gate)
    k(attn, gate, **mine)
    k(attn, gate)
    torch.cuda.synchronize()
    k(attn, gate)  # the call that sees the pair's allocation complete drops its record
    torch.cuda.synchronize()
    allocated = torch.cuda.memory_stats(dev)["allocation.all.allocated"]
    previous = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        for _ in range(3):
            k(attn, gate, **mine)
            k(attn, gate)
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
    """``(entry, attn, gate, want)``: the entry of launch arm ``arm`` warmed by a real launch into caller-owned outputs, whose
    bytes -- held to the reference -- are ``want``."""
    k = make_row_entry(dev, arm)
    attn, gate = make_row_operands(rows, dev, seed=seed)
    want = _snap(k, attn, gate)
    assert_row_reference(want["codes"], want["scales"], attn, gate, label=f"rows {rows}: caller-owned outputs")
    assert not k.buffers, "the warm-up allocated an entry-owned pair"
    warm_fills(dev, E4M3, U8, FP32)
    return k, attn, gate, want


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
@pytest.mark.parametrize("outputs_reach_the_call", ("by default", "the codes passed back"))
@pytest.mark.parametrize("fill", ("the fill torch adds under deterministic algorithms", "a previous owner's fill of a recycled block"))
def test_warm_launch_waits_for_what_the_allocating_stream_still_owes_the_entry_owned_pair(fill, outputs_reach_the_call):
    """The launch that writes the entry-owned pair -- by default, or with a tensor ``outputs(rows)`` returned passed back -- is
    ordered behind the stream work queued on the pair's blocks although the host does not wait; unordered, that work lands on
    the kernel's bytes."""
    dev = _row_device_or_skip()
    rows = 7
    k, attn, gate, want = _warm_entry_without_a_pair(dev, rows, 131)
    pending = _park_the_pairs_allocation(dev, k, rows, fill)
    pair = k.outputs(rows)
    if outputs_reach_the_call == "by default":
        codes, scales = k(attn, gate)
    else:
        codes, scales = k(attn, gate, codes=pair["codes"])
    assert not pending.query(), "the call did not overlap the pending work (or it waited on the host)"
    torch.cuda.synchronize()
    assert codes is pair["codes"] and scales is pair["scales"]
    _assert_same(dict(codes=codes, scales=scales), want, f"the entry-owned pair behind {fill}, {outputs_reach_the_call}")


@pytest.mark.usefixtures("settled_records")
def test_pair_allocated_by_compile_is_ordered_like_one_allocated_by_outputs():
    """The entry's OTHER allocating route: ``compile(rows)`` on the parked side stream (under deterministic algorithms), then a
    call by default on the original stream.  The entry is the release + wait arm: a launch that carries the
    programmatic-stream-serialization attribute is ordered behind the pending work like a plain one."""
    dev = _row_device_or_skip()
    rows = 7
    k, attn, gate, want = _warm_entry_without_a_pair(dev, rows, 136, arm=(True, None))
    pending = _park_the_pairs_allocation(dev, k, rows, "the fill torch adds under deterministic algorithms", allocate=lambda: k.compile(rows))
    assert set(k.buffers) == {rows}, "compile(rows) did not allocate the pair"
    codes, scales = k(attn, gate)
    assert not pending.query(), "the call did not overlap the pending work (or it waited on the host)"
    torch.cuda.synchronize()
    _assert_same(dict(codes=codes, scales=scales), want, "the pair allocated by compile on another stream")


@pytest.mark.usefixtures("settled_records")
def test_warm_call_does_nothing_for_an_allocation_whose_stream_work_is_complete(monkeypatch):
    """A record is dropped by the first call that sees its event complete -- one with caller-owned outputs too -- and then the
    warm path is what it was: calls with the entry-owned pair and with caller-owned outputs allocate no device memory, raise
    nothing under ``set_sync_debug_mode('error')``, read or wait for no event and no stream, and do not enter the ordering step."""
    dev = _row_device_or_skip()
    rows = 8
    k, attn, gate, want = _warm_entry_without_a_pair(dev, rows, 135)
    pending = _park_the_pairs_allocation(dev, k, rows, "the fill torch adds under deterministic algorithms")
    codes, scales = k(attn, gate)
    assert not pending.query(), "the call did not overlap the pending work (or it waited on the host)"
    torch.cuda.synchronize()
    _assert_same(dict(codes=codes, scales=scales), want, "the call that met the pending fill")
    mine = _outs(rows, dev)
    k(attn, gate, **mine)  # caller-owned outputs: the call writes no entry-owned byte and still drops what is complete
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
            k(attn, gate)
            k(attn, gate, **mine)
    finally:
        torch.cuda.set_sync_debug_mode(previous)
    monkeypatch.undo()
    torch.cuda.synchronize()
    assert not touched, f"a warm call behind a complete allocation touched {sorted(set(touched))}"
    assert torch.cuda.memory_stats(dev)["allocation.all.allocated"] == allocated, "a warm call allocated device memory"
    _assert_same(dict(codes=codes, scales=scales), want, "the warm calls' entry-owned bytes")
    _assert_same(mine, want, "the warm calls' caller-owned bytes")


def test_warm_entry_rejects_a_bad_binding_before_the_compiled_kernel_is_looked_up():
    dev = _row_device_or_skip()
    k = make_row_entry(dev)
    attn, gate = make_row_operands(2, dev)
    want = _snap(k, attn, gate)
    sentinel = _outs(2, dev, codes_fill=0x77, scales_fill=-3.0)
    with pytest.raises(TypeError, match="attn must be torch.bfloat16"):
        k(attn.float(), gate, **sentinel)
    with pytest.raises(TypeError, match="gate must be torch.bfloat16"):
        k(attn, gate.float(), **sentinel)
    with pytest.raises(ValueError, match="every operand must live on one device"):
        k(attn, gate.cpu(), **sentinel)
    with pytest.raises(ValueError, match="attn must be"):
        k(attn[:, :2048].contiguous(), gate, **sentinel)
    with pytest.raises(ValueError, match="gate must be"):
        k(attn, gate[:1], **sentinel)
    with pytest.raises(TypeError, match="codes must be torch.float8_e4m3fn"):
        k(attn, gate, codes=sentinel["codes"].view(U8), scales=sentinel["scales"])
    with pytest.raises(ValueError, match="scales must be"):
        k(attn, gate, codes=sentinel["codes"], scales=torch.ones(1, device=dev))
    with pytest.raises(ValueError, match="at least one row"):
        k(attn[:0], gate[:0], **sentinel)
    with pytest.raises(NotImplementedError, match=f"at most {MAX_ROWS} rows"):
        tall = torch.zeros(1, WIDTH, dtype=BF16, device=dev).expand(MAX_ROWS + 1, WIDTH)
        k(tall, tall, **sentinel)
    z = torch.ones((1, 1), device=dev, dtype=torch.complex64)  # its ``.conj().imag``: a contiguous fp32 view with the lazy negative bit
    with pytest.raises(NotImplementedError, match="needs scales without the lazy negative bit"):
        k(attn[:1], gate[:1], codes=sentinel["codes"], scales=z.conj().imag)
    with pytest.raises(NotImplementedError, match="needs attn without the lazy negative bit"):
        k(torch._neg_view(attn), gate, **sentinel)
    torch.cuda.synchronize()
    assert torch.view_as_real(z).flatten().tolist() == [1.0, 0.0], "a declined warm call wrote the storage under the view"
    _assert_untouched(sentinel, 0, "a declined warm call", codes_fill=0x77, scales_fill=-3.0)
    _assert_same(_snap(k, attn, gate), want, "the entry after the declines")


def test_entry_on_another_device_launches_there_and_keeps_the_callers_device_current():
    """The device is implicit state exactly like the stream: an entry built for a device that is NOT the caller's current one
    compiles and launches there, returns that device's bytes, and leaves the caller's current device as it was."""
    _row_device_or_skip()
    if torch.cuda.device_count() < 2:
        pytest.skip("two CUDA devices are required")
    other = torch.device("cuda", (torch.cuda.current_device() + 1) % torch.cuda.device_count())
    cc = torch.cuda.get_device_capability(other)
    if not entry.cc_supported(cc) or entry._dsl_error(cc) is not None:
        pytest.skip(f"the second device (cc {cc[0]}.{cc[1]}) is not served")
    current = torch.cuda.current_device()
    k = make_row_entry(other)
    attn, gate = make_row_operands(3, other, seed=91)
    codes, scales = k(attn, gate)
    torch.cuda.synchronize(other)
    assert torch.cuda.current_device() == current and codes.device == other and scales.device == other
    assert_row_reference(codes, scales, attn, gate, label="an entry on a non-current device")


@pytest.mark.parametrize("arm, arm_id", list(zip(LAUNCH_ARMS, LAUNCH_ARM_IDS)), ids=LAUNCH_ARM_IDS)
@pytest.mark.parametrize("rows", (1, 6, MAX_ROWS))
def test_launch_facts_equal_the_profilers_record_of_a_launch(rows, arm, arm_id):
    """One call is ONE kernel launch whose profiler record equals the entry's launch facts: the kernel's name is the entry's
    symbol of the compiled form -- which carries the form's text directly behind the kernel's name -- and grid, block and shared
    memory are the launch shape.  Before the first compile the entry names no symbol."""
    dev = _row_device_or_skip()
    k = make_row_entry(dev, arm)
    assert k.kernel_symbols_for(rows) == (), "nothing is compiled yet"
    attn, gate = make_row_operands(rows, dev, seed=95)
    outs = _outs(rows, dev)
    record = assert_facts_equal_the_launch(k, lambda: k(attn, gate, **outs), rows)
    head = SYMBOL + str(k.cfg)
    assert record.name.startswith(head + "_") and len(head) <= 100, record.name
    assert k.kernel_symbols_for(rows) == (record.name,) == k.kernel_symbols_for(MAX_ROWS), "one compiled kernel answers every row count"
    assert k.form_for(rows) == asdict(k.cfg)


def test_thread_blocks_per_sm_bound_holds_on_this_part():
    """``CTAS_PER_SM`` bounds the thread blocks of the entry's form that one SM holds on every served part: this part's thread
    limit fits at least one and never more than the bound.  A part whose SM holds fewer threads holds fewer blocks, and the
    compiled kernel's registers can bind before either."""
    dev = _row_device_or_skip()
    cfg = _cfg()
    limit = torch.cuda.get_device_properties(dev).max_threads_per_multi_processor
    fit = limit // cfg.THREADS
    assert 1 <= fit <= cfg.CTAS_PER_SM, f"{fit} thread blocks of {cfg.THREADS} threads fit this part's {limit} threads per SM; the bound is {cfg.CTAS_PER_SM}"
